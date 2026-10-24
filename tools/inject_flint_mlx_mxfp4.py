#!/usr/bin/env python3
"""Inject GPTQ-MXFP4 artifacts into a physical pruned Flint MLX model."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file
except ImportError:  # pragma: no cover - depends on the host
    np = None
    torch = None
    load_file = None
    save_file = None

MODEL_WEIGHT = ".weight"
SCALES = ".scales"
BIASES = ".biases"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expert_artifact(key: str, expert: int) -> str:
    if ".switch_mlp." not in key:
        raise ValueError(f"not a switch_mlp tensor: {key}")
    return key.replace(".switch_mlp.", f".experts.{expert}.")


def injection_plan(weights: dict[str, torch.Tensor], reader: Any) -> tuple[list[str], list[str]]:
    injectable = []
    rtn = []
    for key, tensor in weights.items():
        if not key.endswith(MODEL_WEIGHT):
            continue
        base = key[: -len(MODEL_WEIGHT)]
        if f"{base}{SCALES}" not in weights:
            continue
        if ".switch_mlp." in key and tensor.ndim == 3:
            artifacts = [expert_artifact(key, expert) for expert in range(tensor.shape[0])]
            if all(reader.has(name) for name in artifacts):
                injectable.append(key)
            elif any(reader.has(name) for name in artifacts):
                missing = [name for name in artifacts if not reader.has(name)][0]
                raise ValueError(f"{key}: only part of the experts have artifacts: {missing}")
            else:
                rtn.append(key)
        elif reader.has(key):
            injectable.append(key)
        else:
            rtn.append(key)
    return injectable, rtn


def load_artifacts(reader: Any, names: list[str], bits: int) -> tuple[np.ndarray, np.ndarray]:
    from mlx_gptq.packing import pack_q

    if np is None:
        raise RuntimeError("numpy is required to load calibration artifacts")
    qs, scales = [], []
    for name in names:
        q, scale, bias, info = reader.get(name)
        if info["bits"] != bits or info.get("mode") != "mxfp4":
            raise ValueError(
                f"{name}: artifact is {info.get('mode')}/{info['bits']}b, expected mxfp4/{bits}b"
            )
        if info["group_size"] != 32:
            raise ValueError(f"{name}: artifact group size is not 32")
        if bias is not None:
            raise ValueError(f"{name}: MXFP4 artifact unexpectedly has biases")
        qs.append(q.numpy())
        scales.append(scale.numpy())
    codes = np.stack(qs) if len(qs) > 1 else qs[0]
    factors = np.stack(scales) if len(scales) > 1 else scales[0]
    return pack_q(codes, bits), factors


def parse_layers(spec: str) -> set[int]:
    """Parse a comma-separated list of integers and inclusive ranges."""
    layers: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, _, high = part.partition("-")
            start, end = int(low), int(high)
            if start > end:
                raise ValueError(f"layer range runs backwards: {part}")
            layers.update(range(start, end + 1))
        else:
            layers.add(int(part))
    if not layers:
        raise ValueError("layer selection is empty")
    return layers


def layer_of(key: str) -> int | None:
    marker = ".layers."
    if marker not in key:
        return None
    tail = key.split(marker, 1)[1]
    digits = tail.split(".", 1)[0]
    return int(digits) if digits.isdigit() else None


def physical_experts(weights: dict[str, torch.Tensor]) -> int | None:
    for key, tensor in weights.items():
        if key.endswith(MODEL_WEIGHT) and ".switch_mlp." in key and tensor.ndim == 3:
            return int(tensor.shape[0])
    return None


def inject(
    base_model: Path,
    calibration: Path,
    output: Path,
    expected_experts: int | None = None,
    layers: set[int] | None = None,
) -> dict[str, Any]:
    from mlx_gptq.artifacts import ArtifactReader

    if torch is None or load_file is None or save_file is None:
        raise RuntimeError("torch and safetensors are required to inject")
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    config = json.loads((base_model / "config.json").read_text(encoding="utf-8"))
    declared = config.get("num_experts")
    if declared is None:
        raise ValueError("base model config must declare num_experts")
    if expected_experts is not None and int(declared) != expected_experts:
        raise ValueError(
            f"base model must carry {expected_experts} experts, config declares {declared}"
        )
    qcfg = config.get("quantization") or {}
    if qcfg.get("mode") != "mxfp4" or qcfg.get("bits") != 4:
        raise ValueError("base model quantization must be MXFP4 4-bit")
    if qcfg.get("group_size") != 32:
        raise ValueError("base model MXFP4 group size must be 32")
    reader = ArtifactReader(str(calibration))
    if reader.manifest.get("mode") != "mxfp4" or reader.manifest.get("bits") != 4:
        raise ValueError("calibration artifacts must be MXFP4 4-bit")
    output.mkdir(parents=True)
    index_name = "model.safetensors.index.json"
    for path in base_model.iterdir():
        if path.is_file() and not path.name.endswith(".safetensors"):
            shutil.copy2(path, output / path.name)
    index = json.loads((base_model / index_name).read_text(encoding="utf-8"))
    shard_names = sorted(set(index["weight_map"].values()))
    used = set()
    injected = 0
    rtn = []
    shard_rows = []
    physical = None
    skipped: list[str] = []
    for shard_name in shard_names:
        weights = load_file(str(base_model / shard_name), device="cpu")
        found = physical_experts(weights)
        if found is not None:
            if physical is None:
                physical = found
            elif physical != found:
                raise ValueError(f"{shard_name}: holds {found} experts, earlier {physical}")
            if found != int(declared):
                raise ValueError(
                    f"base model config declares {declared} experts but {shard_name} holds {found}"
                )
        plan, kept = injection_plan(weights, reader)
        if layers is not None:
            inside = [key for key in plan if layer_of(key) in layers]
            skipped.extend(key for key in plan if key not in inside)
            plan = inside
        rtn.extend(kept)
        for key in plan:
            base = key[: -len(MODEL_WEIGHT)]
            if ".switch_mlp." in key and weights[key].ndim == 3:
                names = [expert_artifact(key, expert) for expert in range(weights[key].shape[0])]
            else:
                names = [key]
            words, scales = load_artifacts(reader, names, int(qcfg["bits"]))
            if tuple(words.shape) != tuple(weights[key].shape):
                raise ValueError(
                    f"{key}: packed shape {words.shape} != base shape {tuple(weights[key].shape)}"
                )
            if tuple(scales.shape) != tuple(weights[base + SCALES].shape):
                raise ValueError(f"{key}: scale shape mismatch")
            weights[key] = torch.from_numpy(words).to(weights[key].dtype)
            weights[base + SCALES] = torch.from_numpy(scales).to(weights[base + SCALES].dtype)
            used.update(names)
            injected += 1
        destination = output / shard_name
        save_file(weights, str(destination), metadata={"format": "mlx"})
        shard_rows.append(
            {
                "name": shard_name,
                "bytes": destination.stat().st_size,
                "sha256": sha256(destination),
            }
        )
        del weights
    if physical is None:
        raise ValueError("base model holds no fused expert tensors")
    relevant = set(reader.tensors)
    if layers is not None:
        relevant = {name for name in reader.tensors if layer_of(name) in layers}
        if not relevant:
            raise ValueError(f"layer selection matched no calibration artifacts: {sorted(layers)}")
    unused = sorted(relevant - used)
    if unused:
        raise ValueError(f"{len(unused)} calibration artifacts were not consumed: {unused[0]}")
    receipt = {
        "schema": "strata-flint-mlx-gptq-injection-v1",
        "base_model": str(base_model),
        "calibration": str(calibration),
        "calibration_manifest_sha256": sha256(calibration / "manifest.json"),
        "base_manifest_sha256": (
            sha256(base_model / "artifact-manifest.json")
            if (base_model / "artifact-manifest.json").exists()
            else None
        ),
        "experts": int(declared),
        "mode": "mxfp4",
        "bits": 4,
        "group_size": 32,
        "injected_tensors": injected,
        "rtn_kept": rtn,
        "skipped_outside_layers": skipped,
        "unused_artifacts": 0,
        "shards": shard_rows,
        "payload_bytes": sum(row["bytes"] for row in shard_rows),
        "non_claims": [
            "This replaces quantized weights only; it does not rerun expert pruning.",
            "Quality and task success must be measured on the resulting artifact.",
        ],
    }
    (output / "injection.receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-model", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--experts", type=int, default=None)
    parser.add_argument(
        "--layers",
        default=None,
        help="comma-separated layers or ranges; only these layers are injected",
    )
    args = parser.parse_args()
    selected = parse_layers(args.layers) if args.layers else None
    result = inject(args.base_model, args.calibration, args.output, args.experts, selected)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
