#!/usr/bin/env python3
"""Tests for GPTQ artifact injection into Flint MLX shards."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file
except ImportError:  # pragma: no cover - depends on the host
    np = None
    torch = None
    load_file = None
    save_file = None

TOOLS = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "inject_flint_mlx_mxfp4", TOOLS / "inject_flint_mlx_mxfp4.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

GROUP = 32
EXPERTS = 2
HIDDEN = 64
INTER = 32
SHARD = "model-00001-of-00001.safetensors"


class FakeReader:
    def __init__(self, names):
        self.names = set(names)

    def has(self, name):
        return name in self.names


def _codes(out: int, columns: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    return generator.integers(0, 16, size=(out, columns), dtype=np.uint8)


def _nibbles(q: np.ndarray) -> np.ndarray:
    return (q[..., 0::2] | (q[..., 1::2] << 4)).astype(np.uint8)


def _quant_keys():
    """Return the (name, out, columns) list the fixture quantizes."""
    keys = []
    for expert in range(EXPERTS):
        for proj in ("gate_proj", "up_proj"):
            keys.append((f"model.layers.0.mlp.experts.{expert}.{proj}", INTER, HIDDEN))
        keys.append((f"model.layers.0.mlp.experts.{expert}.down_proj", HIDDEN, INTER))
    for proj in ("gate_proj", "up_proj"):
        keys.append((f"model.layers.0.mlp.shared_expert.{proj}", INTER, HIDDEN))
    keys.append(("model.layers.0.mlp.shared_expert.down_proj", HIDDEN, INTER))
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        keys.append((f"model.layers.0.self_attn.{proj}", HIDDEN, HIDDEN))
    return keys


def _write_base(path: Path) -> None:
    """Write a one-layer, two-expert MXFP4 MLX model directory."""
    tensors: dict[str, torch.Tensor] = {}
    for name, out, columns in _quant_keys():
        words = columns // 8
        groups = columns // GROUP
        if ".experts." in name:
            continue
        tensors[f"{name}.weight"] = torch.zeros((out, words), dtype=torch.uint32)
        tensors[f"{name}.scales"] = torch.zeros((out, groups), dtype=torch.uint8)
    for proj, out, columns in (("gate_proj", INTER, HIDDEN), ("up_proj", INTER, HIDDEN)):
        tensors[f"model.layers.0.mlp.switch_mlp.{proj}.weight"] = torch.zeros(
            (EXPERTS, out, columns // 8), dtype=torch.uint32
        )
        tensors[f"model.layers.0.mlp.switch_mlp.{proj}.scales"] = torch.zeros(
            (EXPERTS, out, columns // GROUP), dtype=torch.uint8
        )
    tensors["model.layers.0.mlp.switch_mlp.down_proj.weight"] = torch.zeros(
        (EXPERTS, HIDDEN, INTER // 8), dtype=torch.uint32
    )
    tensors["model.layers.0.mlp.switch_mlp.down_proj.scales"] = torch.zeros(
        (EXPERTS, HIDDEN, INTER // GROUP), dtype=torch.uint8
    )
    tensors["model.layers.0.mlp.gate.weight"] = torch.zeros((EXPERTS, HIDDEN), dtype=torch.bfloat16)
    tensors["model.layers.0.input_layernorm.weight"] = torch.zeros(HIDDEN, dtype=torch.bfloat16)
    tensors["model.layers.0.post_attention_layernorm.weight"] = torch.zeros(
        HIDDEN, dtype=torch.bfloat16
    )
    path.mkdir(parents=True)
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "flint",
                "num_experts": EXPERTS,
                "num_hidden_layers": 1,
                "hidden_size": HIDDEN,
                "intermediate_size": INTER,
                "quantization": {"mode": "mxfp4", "bits": 4, "group_size": GROUP},
            }
        ),
        encoding="utf-8",
    )
    save_file(tensors, str(path / SHARD), metadata={"format": "mlx"})
    (path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {key: SHARD for key in tensors},
            }
        ),
        encoding="utf-8",
    )


def _write_calibration(path: Path, extra: str | None = None) -> None:
    """Write a Stage-A artifact directory matching the fixture base model."""
    path.mkdir(parents=True)
    blob: dict[str, torch.Tensor] = {}
    info: dict[str, dict] = {}
    for index, (name, out, columns) in enumerate(_quant_keys()):
        q = _codes(out, columns, seed=100 + index)
        scales = np.full((out, columns // GROUP), 7, dtype=np.uint8)
        full = f"{name}.weight"
        blob[f"{full}.q"] = torch.from_numpy(_nibbles(q))
        blob[f"{full}.scales"] = torch.from_numpy(scales)
        info[full] = {
            "bits": 4,
            "group_size": GROUP,
            "mode": "mxfp4",
            "q_packed": "nibble",
            "has_biases": False,
            "file": "layer_0000.safetensors",
        }
    if extra is not None:
        name = "model.layers.0.self_attn.unused_proj.weight"
        q = _codes(HIDDEN, HIDDEN, seed=999)
        blob[f"{name}.q"] = torch.from_numpy(_nibbles(q))
        blob[f"{name}.scales"] = torch.from_numpy(
            np.full((HIDDEN, HIDDEN // GROUP), 7, dtype=np.uint8)
        )
        info[name] = {
            "bits": 4,
            "group_size": GROUP,
            "mode": "mxfp4",
            "q_packed": "nibble",
            "has_biases": False,
            "file": "layer_0000.safetensors",
        }
    save_file(blob, str(path / "layer_0000.safetensors"))
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "model": "fixture",
                "algorithm": "safe-scale-search",
                "mode": "mxfp4",
                "bits": 4,
                "group_size": GROUP,
                "storage_dtype": "bfloat16",
                "nsamples": 256,
                "seqlen": 2048,
                "dataset": "fixture",
                "calibration_tokens": "fixture.npy",
                "calibration_tokens_sha256": "0" * 64,
                "layers_attr": "model.layers",
                "checkpoint_model_prefix": "model.layers",
                "artifact_layers_prefix": "model.layers",
                "tensors": info,
                "layers_done": [0],
            }
        ),
        encoding="utf-8",
    )


@unittest.skipIf(torch is None, "torch and safetensors are required")
class InjectFlintMlxMxfp4Test(unittest.TestCase):
    def test_expert_artifact_renames_fused_key(self) -> None:
        self.assertEqual(
            MODULE.expert_artifact("model.layers.2.mlp.switch_mlp.gate_proj.weight", 7),
            "model.layers.2.mlp.experts.7.gate_proj.weight",
        )

    def test_plan_accepts_complete_expert_artifacts(self) -> None:
        key = "model.layers.2.mlp.switch_mlp.gate_proj.weight"
        names = [MODULE.expert_artifact(key, expert) for expert in range(2)]
        weights = {
            key: torch.zeros((2, 8, 2), dtype=torch.uint32),
            "model.layers.2.mlp.switch_mlp.gate_proj.scales": torch.zeros(
                (2, 8, 4), dtype=torch.uint8
            ),
        }
        injectable, rtn = MODULE.injection_plan(weights, FakeReader(names))
        self.assertEqual(injectable, [key])
        self.assertEqual(rtn, [])

    def test_plan_rejects_partial_expert_artifacts(self) -> None:
        key = "model.layers.2.mlp.switch_mlp.gate_proj.weight"
        weights = {
            key: torch.zeros((2, 8, 2), dtype=torch.uint32),
            "model.layers.2.mlp.switch_mlp.gate_proj.scales": torch.zeros(
                (2, 8, 4), dtype=torch.uint8
            ),
        }
        with self.assertRaisesRegex(ValueError, "only part"):
            MODULE.injection_plan(weights, FakeReader([MODULE.expert_artifact(key, 0)]))


class InjectFlintMlxMxfp4LayerSelectionTest(unittest.TestCase):
    def test_parse_layers_accepts_integers_and_ranges(self) -> None:
        self.assertEqual(MODULE.parse_layers("3,25-27,48"), {3, 25, 26, 27, 48})

    def test_parse_layers_rejects_backwards_ranges(self) -> None:
        with self.assertRaisesRegex(ValueError, "backwards"):
            MODULE.parse_layers("9-3")

    def test_parse_layers_rejects_empty_selection(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            MODULE.parse_layers(" , ")

    def test_layer_of_extracts_the_decoder_index(self) -> None:
        self.assertEqual(MODULE.layer_of("model.layers.25.mlp.gate.weight"), 25)
        self.assertIsNone(MODULE.layer_of("model.embed_tokens.weight"))


@unittest.skipIf(torch is None, "torch and safetensors are required")
class InjectFlintMlxMxfp4IntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base = self.root / "base"
        self.calib = self.root / "calib"
        _write_base(self.base)
        _write_calibration(self.calib)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _expected(self, name: str, out: int, columns: int, seed: int) -> np.ndarray:
        from mlx_gptq.packing import pack_q

        q = _codes(out, columns, seed=seed)
        return pack_q(q, 4)

    def test_inject_replaces_expert_codes_and_scales(self) -> None:
        output = self.root / "out"
        receipt = MODULE.inject(self.base, self.calib, output)
        self.assertEqual(receipt["injected_tensors"], 10)
        weights = load_file(str(output / SHARD))
        gate = "model.layers.0.mlp.switch_mlp.gate_proj.weight"
        for expert in range(EXPERTS):
            name = f"model.layers.0.mlp.experts.{expert}.gate_proj"
            index = _quant_keys().index((name, INTER, HIDDEN))
            expected = self._expected(name, INTER, HIDDEN, seed=100 + index)
            actual = weights[gate][expert].numpy()
            self.assertTrue(np.array_equal(actual, expected))
        scales = weights["model.layers.0.mlp.switch_mlp.gate_proj.scales"].numpy()
        self.assertEqual(scales.dtype, np.uint8)
        self.assertTrue((scales == 7).all())

    def test_inject_preserves_router_and_norms(self) -> None:
        output = self.root / "out"
        MODULE.inject(self.base, self.calib, output)
        before = load_file(str(self.base / SHARD))
        after = load_file(str(output / SHARD))
        for key in (
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
        ):
            self.assertTrue(torch.equal(before[key], after[key]))
            self.assertEqual(after[key].dtype, torch.bfloat16)

    def test_inject_matches_canonical_stage_b(self) -> None:
        from mlx_gptq.artifacts import ArtifactReader
        from mlx_gptq.pack import inject as canonical_inject

        output = self.root / "out"
        MODULE.inject(self.base, self.calib, output)
        canonical = self.root / "canonical"
        canonical.mkdir()
        for item in self.base.iterdir():
            canonical.joinpath(item.name).write_bytes(item.read_bytes())
        canonical_inject(str(canonical), ArtifactReader(str(self.calib)))
        mine = load_file(str(output / SHARD))
        theirs = load_file(str(canonical / SHARD))
        self.assertEqual(set(mine), set(theirs))
        for key in mine:
            self.assertTrue(torch.equal(mine[key], theirs[key]), key)

    def test_inject_rejects_unused_artifacts(self) -> None:
        _write_calibration(self.root / "calib_extra", extra="model.layers.0.self_attn.unused_proj")
        with self.assertRaisesRegex(ValueError, "were not consumed"):
            MODULE.inject(self.base, self.root / "calib_extra", self.root / "out")

    def test_inject_rejects_existing_output(self) -> None:
        output = self.root / "out"
        output.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            MODULE.inject(self.base, self.calib, output)

    def test_inject_rejects_wrong_expert_count(self) -> None:
        config = json.loads((self.base / "config.json").read_text(encoding="utf-8"))
        config["num_experts"] = 256
        (self.base / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "declares 256 experts"):
            MODULE.inject(self.base, self.calib, self.root / "out")

    def test_partial_inject_matches_full_inject_for_selected_layer(self) -> None:
        full = MODULE.inject(self.base, self.calib, self.root / "out-full")
        partial = MODULE.inject(self.base, self.calib, self.root / "out-partial", layers={0})
        self.assertEqual(full["injected_tensors"], partial["injected_tensors"])
        self.assertEqual(partial["skipped_outside_layers"], [])
        before = load_file(str(self.root / "out-full" / SHARD))
        after = load_file(str(self.root / "out-partial" / SHARD))
        for key in before:
            self.assertTrue(torch.equal(before[key], after[key]), key)

    def test_partial_inject_rejects_selection_without_artifacts(self) -> None:
        with self.assertRaisesRegex(ValueError, "matched no calibration artifacts"):
            MODULE.inject(self.base, self.calib, self.root / "out", layers={9})

    def test_inject_rejects_expert_count_override(self) -> None:
        with self.assertRaisesRegex(ValueError, "must carry 224 experts"):
            MODULE.inject(self.base, self.calib, self.root / "out", 224)


if __name__ == "__main__":
    unittest.main()
