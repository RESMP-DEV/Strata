from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "terminal" / "tools" / "qwen4_vision_hf_to_gguf.py"
TOOL_SPEC = importlib.util.spec_from_file_location("qwen4_vision_hf_to_gguf", TOOL)
assert TOOL_SPEC is not None and TOOL_SPEC.loader is not None
converter = importlib.util.module_from_spec(TOOL_SPEC)
sys.modules[TOOL_SPEC.name] = converter
TOOL_SPEC.loader.exec_module(converter)

CONFIG: dict[str, Any] = {
    "model_type": "qwen4_moe_vision",
    "depth": 2,
    "hidden_size": 8,
    "intermediate_size": 16,
    "out_hidden_size": 12,
    "num_heads": 2,
    "patch_size": 2,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "num_position_embeddings": 4,
    "in_channels": 3,
    "deepstack_visual_indexes": [],
}

VALUE_U32 = 4
VALUE_I32 = 5
VALUE_F32 = 6
VALUE_BOOL = 7
VALUE_STRING = 8
VALUE_ARRAY = 9


def bf16_bytes(values: list[float]) -> bytes:
    return b"".join(
        struct.pack("<I", struct.unpack("<I", struct.pack("<f", value))[0])[2:] for value in values
    )


def values_for(name: str, shape: list[int]) -> list[float]:
    count = math.prod(shape)
    seed_bytes = hashlib.sha256(name.encode("utf-8")).digest()
    seed = int.from_bytes(seed_bytes[:4], "little") % 65521 + 1
    return [(seed * (index + 3) % 251 - 125) / 13 for index in range(count)]


def widen_bf16(raw: bytes) -> bytes:
    floats = bytearray(len(raw) * 2)
    floats[2::4] = raw[0::2]
    floats[3::4] = raw[1::2]
    return bytes(floats)


def tensor_entry(name: str, begin: int, shape: list[int]) -> tuple[dict[str, Any], bytes]:
    raw = bf16_bytes(values_for(name, shape))
    return {"dtype": "BF16", "shape": shape, "data_offsets": [begin, begin + len(raw)]}, raw


def all_tensors() -> dict[str, list[int]]:
    hidden = CONFIG["hidden_size"]
    result = {
        "model.visual.patch_embed.proj.weight": [
            hidden,
            3,
            2,
            CONFIG["patch_size"],
            CONFIG["patch_size"],
        ],
        "model.visual.patch_embed.proj.bias": [hidden],
        "model.visual.pos_embed.weight": [CONFIG["num_position_embeddings"], hidden],
        "model.visual.merger.norm.weight": [hidden],
        "model.visual.merger.norm.bias": [hidden],
        "model.visual.merger.linear_fc1.weight": [hidden * 4, hidden * 4],
        "model.visual.merger.linear_fc1.bias": [hidden * 4],
        "model.visual.merger.linear_fc2.weight": [CONFIG["out_hidden_size"], hidden * 4],
        "model.visual.merger.linear_fc2.bias": [CONFIG["out_hidden_size"]],
    }
    for block in range(CONFIG["depth"]):
        prefix = f"model.visual.blocks.{block}."
        result.update(
            {
                f"{prefix}norm1.weight": [hidden],
                f"{prefix}norm1.bias": [hidden],
                f"{prefix}norm2.weight": [hidden],
                f"{prefix}norm2.bias": [hidden],
                f"{prefix}attn.qkv.weight": [3 * hidden, hidden],
                f"{prefix}attn.qkv.bias": [3 * hidden],
                f"{prefix}attn.proj.weight": [hidden, hidden],
                f"{prefix}attn.proj.bias": [hidden],
                f"{prefix}mlp.linear_fc1.weight": [CONFIG["intermediate_size"], hidden],
                f"{prefix}mlp.linear_fc1.bias": [CONFIG["intermediate_size"]],
                f"{prefix}mlp.linear_fc2.weight": [hidden, CONFIG["intermediate_size"]],
                f"{prefix}mlp.linear_fc2.bias": [hidden],
            }
        )
    return result


def build_base(root: Path) -> None:
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"vision_config": CONFIG}))
    names = list(all_tensors())
    groups = [names[:17], names[17:]]
    weight_map = {}
    headers = {}
    for shard_index, group in enumerate(groups):
        shard = f"model-{shard_index + 1:05d}.safetensors"
        header: dict[str, Any] = {}
        data = bytearray()
        for name in group:
            entry, raw = tensor_entry(name, len(data), all_tensors()[name])
            header[name] = entry
            data.extend(raw)
            weight_map[name] = shard
        header["__metadata__"] = {"format": "pt"}
        encoded = json.dumps(header, separators=(",", ":")).encode()
        (root / shard).write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
        headers[shard] = bytes(data)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"format": "pt"}, "weight_map": weight_map})
    )


def run_cli(hf_dir: Path, out: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOL), "--hf-dir", str(hf_dir), "--out", str(out), "--json"],
        check=False,
        text=True,
        capture_output=True,
    )


def read_gguf(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any], int, bytes]:
    raw = path.read_bytes()
    assert raw[:4] == b"GGUF"
    _version, tensor_count, kv_count = struct.unpack_from("<IQQ", raw, 4)
    pos = 24

    def string() -> str:
        nonlocal pos
        length = struct.unpack_from("<Q", raw, pos)[0]
        pos += 8
        value = raw[pos : pos + length].decode()
        pos += length
        return value

    kvs: dict[str, Any] = {}
    scalar_sizes = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}
    for _ in range(kv_count):
        key = string()
        value_type = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        if value_type == VALUE_STRING:
            kvs[key] = string()
        elif value_type == VALUE_ARRAY:
            element_type, count = struct.unpack_from("<IQ", raw, pos)
            pos += 12
            if element_type == VALUE_STRING:
                kvs[key] = [string() for _ in range(count)]
            else:
                size = scalar_sizes[element_type]
                values = []
                for _index in range(count):
                    chunk = raw[pos : pos + size]
                    pos += size
                    if element_type == VALUE_BOOL:
                        values.append(bool(chunk[0]))
                    elif element_type == VALUE_F32:
                        values.extend(struct.unpack("<f", chunk))
                    else:
                        values.extend(
                            struct.unpack("<i" if element_type == VALUE_I32 else "<I", chunk)
                        )
                kvs[key] = values
        else:
            size = scalar_sizes[value_type]
            chunk = raw[pos : pos + size]
            pos += size
            if value_type == VALUE_BOOL:
                kvs[key] = bool(chunk[0])
            elif value_type == VALUE_F32:
                kvs[key] = struct.unpack("<f", chunk)[0]
            elif value_type in (VALUE_I32, VALUE_U32):
                kvs[key] = struct.unpack("<i" if value_type == VALUE_I32 else "<I", chunk)[0]
            else:
                raise AssertionError(f"test parser cannot handle value type {value_type}")
    tensors = []
    for _ in range(tensor_count):
        name = string()
        dimensions = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        ne = list(struct.unpack_from(f"<{dimensions}Q", raw, pos))
        pos += dimensions * 8
        ggml_type, offset = struct.unpack_from("<IQ", raw, pos)
        pos += 12
        tensors.append({"name": name, "ne": ne, "ggml_type": ggml_type, "offset": offset})
    data_start = (pos + 31) // 32 * 32
    return tensors, kvs, data_start, raw


class Qwen4VisionHfToGgufTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = tempfile.TemporaryDirectory()
        self.root = Path(self.context.name)
        self.hf = self.root / "hf"
        self.out = self.root / "mmproj.gguf"
        build_base(self.hf)

    def tearDown(self) -> None:
        self.context.cleanup()

    def test_positive_conversion_and_binary_contract(self) -> None:
        process = run_cli(self.hf, self.out)
        self.assertEqual(process.returncode, 0, process.stderr)
        payload = json.loads(process.stdout)
        self.assertEqual(payload["hf_tensor_count"], 33)
        self.assertEqual(payload["tensor_count"], 34)
        self.assertEqual(payload["sha256"], hashlib.sha256(self.out.read_bytes()).hexdigest())
        self.assertEqual(payload["out"], str(self.out))
        self.assertEqual(payload["vision_config"], CONFIG)
        tensors, kvs, data_start, raw = read_gguf(self.out)
        self.assertEqual(len(kvs), 25)
        self.assertEqual(kvs["general.architecture"], "clip")
        self.assertEqual(kvs["general.type"], "mmproj")
        self.assertEqual(kvs["general.sampling.top_k"], 20)
        self.assertEqual(
            kvs["general.sampling.top_p"], struct.unpack("<f", struct.pack("<f", 0.95))[0]
        )
        self.assertEqual(kvs["general.sampling.temp"], 1.0)
        self.assertEqual(kvs["general.name"], "Qwen4-35B-A3B-Vision")
        self.assertEqual(kvs["general.size_label"], "447M")
        self.assertEqual(kvs["general.license"], "apache-2.0")
        self.assertEqual(kvs["general.file_type"], 32)
        self.assertTrue(kvs["clip.has_vision_encoder"])
        self.assertEqual(kvs["clip.vision.projection_dim"], 12)
        self.assertEqual(kvs["clip.vision.image_size"], 4)
        self.assertEqual(kvs["clip.vision.patch_size"], 2)
        self.assertEqual(kvs["clip.vision.embedding_length"], 8)
        self.assertEqual(kvs["clip.vision.feed_forward_length"], 16)
        self.assertEqual(kvs["clip.vision.block_count"], 2)
        self.assertEqual(kvs["clip.vision.attention.head_count"], 2)
        self.assertEqual(kvs["clip.vision.image_mean"], [0.5, 0.5, 0.5])
        self.assertEqual(kvs["clip.vision.image_std"], [0.5, 0.5, 0.5])
        self.assertEqual(kvs["clip.projector_type"], "qwen3vl_merger")
        self.assertTrue(kvs["clip.use_gelu"])
        self.assertEqual(kvs["clip.vision.spatial_merge_size"], 2)
        self.assertEqual(
            kvs["clip.vision.attention.layer_norm_epsilon"],
            struct.unpack("<f", struct.pack("<f", 1e-6))[0],
        )
        self.assertEqual(kvs["clip.vision.is_deepstack_layers"], [False, False])
        self.assertEqual(kvs["general.quantization_version"], 2)
        by_name = {item["name"]: item for item in tensors}
        self.assertEqual(
            list(by_name),
            [
                "v.patch_embd.weight",
                "v.patch_embd.weight.1",
                "v.patch_embd.bias",
                "v.position_embd.weight",
            ]
            + [
                name
                for block in range(2)
                for name in (
                    f"v.blk.{block}.ln1.weight",
                    f"v.blk.{block}.ln1.bias",
                    f"v.blk.{block}.ln2.weight",
                    f"v.blk.{block}.ln2.bias",
                    f"v.blk.{block}.attn_qkv.weight",
                    f"v.blk.{block}.attn_qkv.bias",
                    f"v.blk.{block}.attn_out.weight",
                    f"v.blk.{block}.attn_out.bias",
                    f"v.blk.{block}.ffn_up.weight",
                    f"v.blk.{block}.ffn_up.bias",
                    f"v.blk.{block}.ffn_down.weight",
                    f"v.blk.{block}.ffn_down.bias",
                )
            ]
            + [
                "v.post_ln.weight",
                "v.post_ln.bias",
                "mm.0.weight",
                "mm.0.bias",
                "mm.2.weight",
                "mm.2.bias",
            ],
        )
        hidden = 8
        patch_raw = bf16_bytes(
            values_for("model.visual.patch_embed.proj.weight", [hidden, 3, 2, 2, 2])
        )
        channels = 3
        temporal = 2
        patch = 2
        expected_patch = [
            bytearray(hidden * channels * patch * patch * 4) for _tap in range(temporal)
        ]
        for w in range(hidden):
            for c in range(channels):
                for t in range(temporal):
                    for py in range(patch):
                        for px in range(patch):
                            src_index = (
                                w * channels * temporal * patch * patch
                                + c * temporal * patch * patch
                                + t * patch * patch
                                + py * patch
                                + px
                            )
                            element = patch_raw[src_index * 2 : src_index * 2 + 2]
                            dst_index = (
                                w * channels * patch * patch + c * patch * patch + py * patch + px
                            )
                            dst_begin = dst_index * 4
                            expected_patch[t][dst_begin : dst_begin + 4] = b"\0\0" + element
        for tap in range(2):
            self.assertEqual(
                by_name[f"v.patch_embd.weight{'.1' if tap else ''}"]["ne"], [2, 2, 3, 8]
            )
            self.assertEqual(by_name[f"v.patch_embd.weight{'.1' if tap else ''}"]["ggml_type"], 0)
            begin = data_start + by_name[f"v.patch_embd.weight{'.1' if tap else ''}"]["offset"]
            self.assertEqual(
                raw[begin : begin + len(expected_patch[tap])], bytes(expected_patch[tap])
            )
        self.assertEqual(by_name["v.patch_embd.bias"]["ne"], [8])
        self.assertEqual(by_name["v.position_embd.weight"]["ne"], [8, 4])
        self.assertEqual(by_name["v.blk.0.attn_qkv.weight"]["ne"], [8, 24])
        self.assertEqual(by_name["v.blk.0.attn_qkv.weight"]["ggml_type"], 30)
        self.assertEqual(by_name["v.blk.0.attn_qkv.bias"]["ne"], [24])
        self.assertEqual(by_name["v.blk.0.attn_out.bias"]["ne"], [8])
        self.assertEqual(by_name["v.blk.0.ffn_up.weight"]["ne"], [8, 16])
        self.assertEqual(by_name["v.blk.0.ffn_up.bias"]["ne"], [16])
        self.assertEqual(by_name["v.blk.0.ffn_down.weight"]["ne"], [16, 8])
        self.assertEqual(by_name["v.blk.0.ffn_down.bias"]["ne"], [8])
        self.assertEqual(by_name["mm.0.weight"]["ne"], [32, 32])
        self.assertEqual(by_name["mm.0.bias"]["ne"], [32])
        self.assertEqual(by_name["mm.2.weight"]["ne"], [32, 12])
        self.assertEqual(by_name["mm.2.bias"]["ne"], [12])
        hf_source = {
            "v.blk.0.ln1.weight": "model.visual.blocks.0.norm1.weight",
            "v.blk.0.ln2.weight": "model.visual.blocks.0.norm2.weight",
            "v.blk.0.attn_qkv.weight": "model.visual.blocks.0.attn.qkv.weight",
            "mm.0.weight": "model.visual.merger.linear_fc1.weight",
            "mm.2.weight": "model.visual.merger.linear_fc2.weight",
        }
        for output_name, source_name in hf_source.items():
            shape = all_tensors()[source_name]
            expected_raw = bf16_bytes(values_for(source_name, shape))
            expected = (
                widen_bf16(expected_raw)
                if output_name.endswith(("ln1.weight", "ln2.weight"))
                else expected_raw
            )
            begin = data_start + by_name[output_name]["offset"]
            self.assertEqual(raw[begin : begin + len(expected)], expected)
        self.assertNotEqual(
            bf16_bytes(values_for("model.visual.blocks.0.norm1.weight", [hidden])),
            bf16_bytes(values_for("model.visual.blocks.0.norm2.weight", [hidden])),
        )
        self.assertNotIn(self.out.with_name(self.out.name + ".part").exists(), [True])

    def assert_rejected(self, process: subprocess.CompletedProcess[str]) -> None:
        self.assertNotEqual(process.returncode, 0)
        self.assertFalse(self.out.exists())
        self.assertFalse(self.out.with_name(self.out.name + ".part").exists())

    def test_missing_shard(self) -> None:
        (self.hf / "model-00002.safetensors").unlink()
        self.assert_rejected(run_cli(self.hf, self.out))

    def test_missing_expected_tensor(self) -> None:
        target = "model.visual.blocks.1.attn.qkv.weight"
        for path in self.hf.glob("*.safetensors"):
            prefix = path.read_bytes()[:8]
            header = json.loads(path.read_bytes()[8 : 8 + struct.unpack("<Q", prefix)[0]])
            if target in header:
                del header[target]
                encoded = json.dumps(header, separators=(",", ":")).encode()
                path.write_bytes(
                    struct.pack("<Q", len(encoded))
                    + encoded
                    + path.read_bytes()[8 + struct.unpack("<Q", prefix)[0] :]
                )
        self.assert_rejected(run_cli(self.hf, self.out))

    def test_unexpected_tensor(self) -> None:
        target = "model.visual.foo.weight"
        shard = self.hf / "model-00001.safetensors"
        prefix = shard.read_bytes()[:8]
        header = json.loads(shard.read_bytes()[8 : 8 + struct.unpack("<Q", prefix)[0]])
        entry, _raw = tensor_entry(target, 0, [8])
        header[target] = entry
        index = json.loads((self.hf / "model.safetensors.index.json").read_text())
        index["weight_map"][target] = shard.name
        (self.hf / "model.safetensors.index.json").write_text(json.dumps(index))
        encoded = json.dumps(header, separators=(",", ":")).encode()
        shard.write_bytes(
            struct.pack("<Q", len(encoded))
            + encoded
            + shard.read_bytes()[8 + struct.unpack("<Q", prefix)[0] :]
        )
        self.assert_rejected(run_cli(self.hf, self.out))

    def test_non_bf16(self) -> None:
        target = "model.visual.patch_embed.proj.weight"
        shard = self.hf / "model-00001.safetensors"
        prefix = shard.read_bytes()[:8]
        header = json.loads(shard.read_bytes()[8 : 8 + struct.unpack("<Q", prefix)[0]])
        header[target]["dtype"] = "F16"
        encoded = json.dumps(header, separators=(",", ":")).encode()
        shard.write_bytes(
            struct.pack("<Q", len(encoded))
            + encoded
            + shard.read_bytes()[8 + struct.unpack("<Q", prefix)[0] :]
        )
        self.assert_rejected(run_cli(self.hf, self.out))

    def test_wrong_shape(self) -> None:
        target = "model.visual.merger.linear_fc1.weight"
        index = json.loads((self.hf / "model.safetensors.index.json").read_text())
        shard = self.hf / index["weight_map"][target]
        prefix = shard.read_bytes()[:8]
        header = json.loads(shard.read_bytes()[8 : 8 + struct.unpack("<Q", prefix)[0]])
        header[target]["shape"] = [32, 8]
        encoded = json.dumps(header, separators=(",", ":")).encode()
        shard.write_bytes(
            struct.pack("<Q", len(encoded))
            + encoded
            + shard.read_bytes()[8 + struct.unpack("<Q", prefix)[0] :]
        )
        self.assert_rejected(run_cli(self.hf, self.out))

    def test_missing_config_key(self) -> None:
        config = dict(CONFIG)
        del config["depth"]
        (self.hf / "config.json").write_text(json.dumps({"vision_config": config}))
        self.assert_rejected(run_cli(self.hf, self.out))

    def test_invalid_temporal_patch_size(self) -> None:
        config = dict(CONFIG)
        config["temporal_patch_size"] = 3
        (self.hf / "config.json").write_text(json.dumps({"vision_config": config}))
        self.assert_rejected(run_cli(self.hf, self.out))

    def test_duplicate_tensor_in_index(self) -> None:
        target = "model.visual.patch_embed.proj.weight"
        index = json.loads((self.hf / "model.safetensors.index.json").read_text())
        index["weight_map"][target] = "model-00002.safetensors"
        shard = self.hf / "model-00002.safetensors"
        prefix = shard.read_bytes()[:8]
        header = json.loads(shard.read_bytes()[8 : 8 + struct.unpack("<Q", prefix)[0]])
        entry, _raw = tensor_entry(target, 0, all_tensors()[target])
        header[target] = entry
        encoded = json.dumps(header, separators=(",", ":")).encode()
        shard.write_bytes(
            struct.pack("<Q", len(encoded))
            + encoded
            + shard.read_bytes()[8 + struct.unpack("<Q", prefix)[0] :]
        )
        (self.hf / "model.safetensors.index.json").write_text(json.dumps(index))
        self.assert_rejected(run_cli(self.hf, self.out))

    def test_missing_vision_config(self) -> None:
        (self.hf / "config.json").write_text(json.dumps({}))
        self.assert_rejected(run_cli(self.hf, self.out))

    def test_vision_config_not_object(self) -> None:
        (self.hf / "config.json").write_text(json.dumps({"vision_config": []}))
        self.assert_rejected(run_cli(self.hf, self.out))

    def test_duplicate_deepstack_index(self) -> None:
        config = dict(CONFIG)
        config["deepstack_visual_indexes"] = [1, 1]
        (self.hf / "config.json").write_text(json.dumps({"vision_config": config}))
        self.assert_rejected(run_cli(self.hf, self.out))

    def test_duplicate_json_key_in_index(self) -> None:
        (self.hf / "model.safetensors.index.json").write_text(
            '{"metadata": {}, "weight_map": {}, "weight_map": {}}'
        )
        self.assert_rejected(run_cli(self.hf, self.out))

    def test_nonexistent_out_parent(self) -> None:
        self.assert_rejected(run_cli(self.hf, self.root / "missing-dir" / "mmproj.gguf"))


if __name__ == "__main__":
    unittest.main()
