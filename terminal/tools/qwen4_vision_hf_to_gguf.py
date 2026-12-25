from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import struct
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO, Final, TypedDict

GGUF_MAGIC: Final = b"GGUF"
GGUF_VERSION: Final = 3
GGUF_VALUE_U8: Final = 0
GGUF_VALUE_I8: Final = 1
GGUF_VALUE_U16: Final = 2
GGUF_VALUE_I16: Final = 3
GGUF_VALUE_U32: Final = 4
GGUF_VALUE_I32: Final = 5
GGUF_VALUE_F32: Final = 6
GGUF_VALUE_BOOL: Final = 7
GGUF_VALUE_STRING: Final = 8
GGUF_VALUE_ARRAY: Final = 9
GGUF_VALUE_U64: Final = 10
GGUF_VALUE_I64: Final = 11
GGML_F32: Final = 0
GGML_BF16: Final = 30
GGUF_ALIGNMENT: Final = 32
HF_PREFIX: Final = "model.visual."


class ConversionError(Exception):
    """A required HF file, tensor, configuration value, or binary contract is invalid."""


class _VisionConfig(TypedDict):
    depth: int
    hidden_size: int
    intermediate_size: int
    out_hidden_size: int
    num_heads: int
    patch_size: int
    spatial_merge_size: int
    temporal_patch_size: int
    num_position_embeddings: int
    in_channels: int
    deepstack_visual_indexes: list[bool]


class _GgufWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle: BinaryIO = path.open("wb")
        self.hasher = hashlib.sha256()
        self.offset = 0

    def write(self, data: bytes) -> None:
        self.handle.write(data)
        self.hasher.update(data)
        self.offset += len(data)

    def u8(self, value: int) -> None:
        self.write(struct.pack("<B", value))

    def u32(self, value: int) -> None:
        self.write(struct.pack("<I", value))

    def u64(self, value: int) -> None:
        self.write(struct.pack("<Q", value))

    def i32(self, value: int) -> None:
        self.write(struct.pack("<i", value))

    def f32(self, value: float) -> None:
        self.write(struct.pack("<f", value))

    def string(self, value: str) -> None:
        encoded = value.encode("utf-8")
        self.u64(len(encoded))
        self.write(encoded)

    def value(self, value_type: int, value: Any, element_type: int | None = None) -> None:
        self.u32(value_type)
        if value_type == GGUF_VALUE_STRING:
            self.string(value)
        elif value_type == GGUF_VALUE_ARRAY:
            if element_type is None:
                raise ConversionError("array metadata needs an element type")
            self.u32(element_type)
            self.u64(len(value))
            for item in value:
                if element_type == GGUF_VALUE_STRING:
                    self.string(item)
                elif element_type == GGUF_VALUE_BOOL:
                    self.u8(bool(item))
                elif element_type == GGUF_VALUE_F32:
                    self.f32(float(item))
                elif element_type == GGUF_VALUE_U32:
                    self.u32(int(item))
                else:
                    raise ConversionError(f"unsupported metadata array element type {element_type}")
        elif value_type == GGUF_VALUE_BOOL:
            self.u8(bool(value))
        elif value_type == GGUF_VALUE_U8:
            self.u8(int(value))
        elif value_type == GGUF_VALUE_I8:
            self.write(struct.pack("<b", int(value)))
        elif value_type in (GGUF_VALUE_U16, GGUF_VALUE_I16):
            self.write(struct.pack("<H" if value_type == GGUF_VALUE_U16 else "<h", int(value)))
        elif value_type == GGUF_VALUE_U32:
            self.u32(int(value))
        elif value_type == GGUF_VALUE_I32:
            self.i32(int(value))
        elif value_type == GGUF_VALUE_F32:
            self.f32(float(value))
        elif value_type in (GGUF_VALUE_U64, GGUF_VALUE_I64):
            self.write(struct.pack("<Q" if value_type == GGUF_VALUE_U64 else "<q", int(value)))
        else:
            raise ConversionError(f"unsupported metadata value type {value_type}")

    def close(self) -> None:
        self.handle.close()


def _pack_tensor_info(name: str, ne: list[int], ggml_type: int, offset: int) -> bytes:
    chunks = [
        struct.pack("<Q", len(name.encode("utf-8"))),
        name.encode("utf-8"),
        struct.pack("<I", len(ne)),
    ]
    chunks.extend(struct.pack("<Q", dimension) for dimension in ne)
    chunks.append(struct.pack("<IQ", ggml_type, offset))
    return b"".join(chunks)


def widen_bf16_to_f32(raw: bytes) -> bytes:
    out = bytearray(len(raw) * 2)
    out[2::4] = raw[0::2]
    out[3::4] = raw[1::2]
    return bytes(out)


def _strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConversionError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _positive_int(config: dict[str, Any], key: str) -> int:
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConversionError(f"vision_config.{key} must be a positive integer, got {value!r}")
    return value


def _validate_vision_config(config: dict[str, Any]) -> _VisionConfig:
    if not isinstance(config, dict):
        raise ConversionError("vision_config must be an object")
    required = (
        "depth",
        "hidden_size",
        "intermediate_size",
        "out_hidden_size",
        "num_heads",
        "patch_size",
        "spatial_merge_size",
        "temporal_patch_size",
        "num_position_embeddings",
        "in_channels",
        "deepstack_visual_indexes",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ConversionError(f"vision_config is missing required fields: {', '.join(missing)}")
    values = {key: _positive_int(config, key) for key in required[:-1]}
    depth = values["depth"]
    hidden = values["hidden_size"]
    heads = values["num_heads"]
    positions = values["num_position_embeddings"]
    if values["temporal_patch_size"] != 2:
        raise ConversionError(
            f"vision_config.temporal_patch_size must be 2, got {values['temporal_patch_size']}"
        )
    if values["in_channels"] != 3:
        raise ConversionError(f"vision_config.in_channels must be 3, got {values['in_channels']}")
    if values["spatial_merge_size"] != 2:
        raise ConversionError(
            f"vision_config.spatial_merge_size must be 2, got {values['spatial_merge_size']}"
        )
    if hidden % heads:
        raise ConversionError(
            f"vision_config.hidden_size {hidden} is not divisible by num_heads {heads}"
        )
    side = round(math.sqrt(positions))
    if side * side != positions:
        raise ConversionError(
            f"vision_config.num_position_embeddings {positions} is not a perfect square"
        )
    deepstack = config["deepstack_visual_indexes"]
    if not isinstance(deepstack, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0 or value >= depth
        for value in deepstack
    ):
        raise ConversionError("vision_config.deepstack_visual_indexes must be valid layer indexes")
    if len(set(deepstack)) != len(deepstack):
        raise ConversionError("vision_config.deepstack_visual_indexes must not contain duplicates")
    return {
        "depth": depth,
        "hidden_size": hidden,
        "intermediate_size": values["intermediate_size"],
        "out_hidden_size": values["out_hidden_size"],
        "num_heads": heads,
        "patch_size": values["patch_size"],
        "spatial_merge_size": values["spatial_merge_size"],
        "temporal_patch_size": values["temporal_patch_size"],
        "num_position_embeddings": positions,
        "in_channels": values["in_channels"],
        "deepstack_visual_indexes": [index in set(deepstack) for index in range(depth)],
    }


def _load_index(hf_dir: Path) -> tuple[dict[str, tuple[Path, dict[str, Any]]], set[Path]]:
    index_path = hf_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise ConversionError(f"missing model.safetensors.index.json at {index_path}")
    try:
        index = json.loads(
            index_path.read_text(encoding="utf-8"), object_pairs_hook=_strict_json_object
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ConversionError(f"cannot read {index_path}: {exc}") from exc
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ConversionError("model.safetensors.index.json has no valid weight_map")
    located: dict[str, tuple[Path, dict[str, Any]]] = {}
    shard_paths: set[Path] = set()
    seen: set[str] = set()
    for name, shard_name in weight_map.items():
        if not name.startswith(HF_PREFIX):
            continue
        if name in seen:
            raise ConversionError(f"duplicate tensor {name} in the index")
        seen.add(name)
        if not isinstance(shard_name, str):
            raise ConversionError(f"index entry {name} does not name a shard")
        shard_path = hf_dir / shard_name
        located[name] = (shard_path, {})
        shard_paths.add(shard_path)
    if not located:
        raise ConversionError(f"the index has no {HF_PREFIX}* tensors")
    return located, shard_paths


def _safetensors_header(shard: Path) -> tuple[int, dict[str, Any]]:
    try:
        with shard.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ConversionError(f"shard {shard} has no 8-byte safetensors header length")
            header_len = struct.unpack("<Q", prefix)[0]
            raw_header = handle.read(header_len)
    except OSError as exc:
        raise ConversionError(f"missing or unreadable shard {shard}: {exc}") from exc
    if len(raw_header) != header_len:
        raise ConversionError(f"shard {shard} has a truncated safetensors header")
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConversionError(f"invalid safetensors JSON header in {shard}: {exc}") from exc
    if not isinstance(header, dict):
        raise ConversionError(f"invalid safetensors header in {shard}")
    return header_len, header


def _entry_for(name: str, shard: Path, header: dict[str, Any], header_len: int) -> dict[str, Any]:
    entry = header.get(name)
    if not isinstance(entry, dict):
        raise ConversionError(f"tensor {name} is missing from shard header {shard}")
    dtype = entry.get("dtype")
    shape = entry.get("shape")
    if dtype != "BF16":
        raise ConversionError(f"tensor {name} in {shard} has dtype {dtype!r}, expected BF16")
    if not isinstance(shape, list) or any(
        isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in shape
    ):
        raise ConversionError(f"tensor {name} in {shard} has invalid shape {shape!r}")
    data_offsets = entry.get("data_offsets")
    if not isinstance(data_offsets, list) or len(data_offsets) != 2:
        raise ConversionError(f"tensor {name} in {shard} has invalid data_offsets")
    begin, end = data_offsets
    if not all(isinstance(value, int) and value >= 0 for value in (begin, end)) or end < begin:
        raise ConversionError(f"tensor {name} in {shard} has invalid data_offsets {data_offsets}")
    element_count = math.prod(shape)
    if end - begin != element_count * 2:
        raise ConversionError(
            f"tensor {name} byte length {end - begin} in {shard} does not match "
            f"{element_count} BF16 elements"
        )
    try:
        file_size = shard.stat().st_size
    except OSError as exc:
        raise ConversionError(f"cannot stat shard {shard}: {exc}") from exc
    data_start = 8 + header_len
    absolute_begin = data_start + begin
    absolute_end = data_start + end
    if absolute_end > file_size:
        raise ConversionError(
            f"tensor {name} data bounds [{absolute_begin}, {absolute_end}) exceed shard "
            f"{shard} size {file_size}"
        )
    return {
        "dtype": dtype,
        "shape": shape,
        "data_start": data_start,
        "begin": begin,
        "end": end,
    }


def _validate_shapes(name: str, shape: list[int], vc: _VisionConfig) -> None:
    hidden = vc["hidden_size"]
    intermediate = vc["intermediate_size"]
    output = vc["out_hidden_size"]
    patch = vc["patch_size"]
    merge = vc["spatial_merge_size"]
    positions = vc["num_position_embeddings"]
    merger_hidden = hidden * merge * merge
    expected: dict[str, list[int]] = {
        f"{HF_PREFIX}patch_embed.proj.weight": [hidden, 3, 2, patch, patch],
        f"{HF_PREFIX}patch_embed.proj.bias": [hidden],
        f"{HF_PREFIX}pos_embed.weight": [positions, hidden],
        f"{HF_PREFIX}merger.norm.weight": [hidden],
        f"{HF_PREFIX}merger.norm.bias": [hidden],
        f"{HF_PREFIX}merger.linear_fc1.weight": [merger_hidden, hidden * merge * merge],
        f"{HF_PREFIX}merger.linear_fc1.bias": [merger_hidden],
        f"{HF_PREFIX}merger.linear_fc2.weight": [output, merger_hidden],
        f"{HF_PREFIX}merger.linear_fc2.bias": [output],
    }
    for block in range(vc["depth"]):
        prefix = f"{HF_PREFIX}blocks.{block}."
        expected.update(
            {
                f"{prefix}norm1.weight": [hidden],
                f"{prefix}norm1.bias": [hidden],
                f"{prefix}norm2.weight": [hidden],
                f"{prefix}norm2.bias": [hidden],
                f"{prefix}attn.qkv.weight": [3 * hidden, hidden],
                f"{prefix}attn.qkv.bias": [3 * hidden],
                f"{prefix}attn.proj.weight": [hidden, hidden],
                f"{prefix}attn.proj.bias": [hidden],
                f"{prefix}mlp.linear_fc1.weight": [intermediate, hidden],
                f"{prefix}mlp.linear_fc1.bias": [intermediate],
                f"{prefix}mlp.linear_fc2.weight": [hidden, intermediate],
                f"{prefix}mlp.linear_fc2.bias": [hidden],
            }
        )
    if name not in expected:
        raise ConversionError(f"unexpected model.visual tensor {name}")
    if shape != expected[name]:
        raise ConversionError(f"tensor {name} has shape {shape}, expected {expected[name]}")


def _expected_names(vc: _VisionConfig) -> set[str]:
    names = {
        f"{HF_PREFIX}patch_embed.proj.weight",
        f"{HF_PREFIX}patch_embed.proj.bias",
        f"{HF_PREFIX}pos_embed.weight",
        f"{HF_PREFIX}merger.norm.weight",
        f"{HF_PREFIX}merger.norm.bias",
        f"{HF_PREFIX}merger.linear_fc1.weight",
        f"{HF_PREFIX}merger.linear_fc1.bias",
        f"{HF_PREFIX}merger.linear_fc2.weight",
        f"{HF_PREFIX}merger.linear_fc2.bias",
    }
    for block in range(vc["depth"]):
        prefix = f"{HF_PREFIX}blocks.{block}."
        names.update(
            {
                f"{prefix}norm1.weight",
                f"{prefix}norm1.bias",
                f"{prefix}norm2.weight",
                f"{prefix}norm2.bias",
                f"{prefix}attn.qkv.weight",
                f"{prefix}attn.qkv.bias",
                f"{prefix}attn.proj.weight",
                f"{prefix}attn.proj.bias",
                f"{prefix}mlp.linear_fc1.weight",
                f"{prefix}mlp.linear_fc1.bias",
                f"{prefix}mlp.linear_fc2.weight",
                f"{prefix}mlp.linear_fc2.bias",
            }
        )
    return names


def _read_tensor(shard_path: Path, entry: dict[str, Any]) -> bytes:
    try:
        with shard_path.open("rb") as handle:
            handle.seek(entry["data_start"] + entry["begin"])
            raw = handle.read(entry["end"] - entry["begin"])
    except OSError as exc:
        raise ConversionError(f"cannot read tensor data from {shard_path}: {exc}") from exc
    if len(raw) != entry["end"] - entry["begin"]:
        raise ConversionError(f"tensor data in {shard_path} was truncated")
    return raw


def _metadata(vc: _VisionConfig) -> list[tuple[str, int, Any, int | None]]:
    image_size = round(math.sqrt(vc["num_position_embeddings"])) * vc["patch_size"]
    return [
        ("general.architecture", GGUF_VALUE_STRING, "clip", None),
        ("general.type", GGUF_VALUE_STRING, "mmproj", None),
        ("general.sampling.top_k", GGUF_VALUE_I32, 20, None),
        ("general.sampling.top_p", GGUF_VALUE_F32, 0.95, None),
        ("general.sampling.temp", GGUF_VALUE_F32, 1.0, None),
        ("general.name", GGUF_VALUE_STRING, "Qwen4-35B-A3B-Vision", None),
        ("general.size_label", GGUF_VALUE_STRING, "447M", None),
        ("general.license", GGUF_VALUE_STRING, "apache-2.0", None),
        ("general.file_type", GGUF_VALUE_U32, 32, None),
        ("clip.has_vision_encoder", GGUF_VALUE_BOOL, True, None),
        ("clip.vision.projection_dim", GGUF_VALUE_U32, vc["out_hidden_size"], None),
        ("clip.vision.image_size", GGUF_VALUE_U32, image_size, None),
        ("clip.vision.patch_size", GGUF_VALUE_U32, vc["patch_size"], None),
        ("clip.vision.embedding_length", GGUF_VALUE_U32, vc["hidden_size"], None),
        ("clip.vision.feed_forward_length", GGUF_VALUE_U32, vc["intermediate_size"], None),
        ("clip.vision.block_count", GGUF_VALUE_U32, vc["depth"], None),
        ("clip.vision.attention.head_count", GGUF_VALUE_U32, vc["num_heads"], None),
        ("clip.vision.image_mean", GGUF_VALUE_ARRAY, [0.5, 0.5, 0.5], GGUF_VALUE_F32),
        ("clip.vision.image_std", GGUF_VALUE_ARRAY, [0.5, 0.5, 0.5], GGUF_VALUE_F32),
        ("clip.projector_type", GGUF_VALUE_STRING, "qwen3vl_merger", None),
        ("clip.use_gelu", GGUF_VALUE_BOOL, True, None),
        ("clip.vision.spatial_merge_size", GGUF_VALUE_U32, vc["spatial_merge_size"], None),
        ("clip.vision.attention.layer_norm_epsilon", GGUF_VALUE_F32, 1e-6, None),
        (
            "clip.vision.is_deepstack_layers",
            GGUF_VALUE_ARRAY,
            vc["deepstack_visual_indexes"],
            GGUF_VALUE_BOOL,
        ),
        ("general.quantization_version", GGUF_VALUE_U32, 2, None),
    ]


def _tensor_plans(
    located: dict[str, tuple[Path, dict[str, Any]]], vc: _VisionConfig
) -> Iterator[tuple[str, list[int], int, bytes]]:
    def raw(name: str) -> bytes:
        shard_path, _ = located[name]
        return _read_tensor(shard_path, located_entry[name])

    located_entry = {}
    for name, (shard_path, entry) in located.items():
        located_entry[name] = entry
        del shard_path

    patch = vc["patch_size"]
    channels = 3
    hidden = vc["hidden_size"]
    raw_patch = raw(f"{HF_PREFIX}patch_embed.proj.weight")
    plane = patch * patch * 2
    if len(raw_patch) != hidden * channels * 2 * plane:
        raise ConversionError(
            f"patch_embed.proj.weight byte length {len(raw_patch)} does not match "
            f"{hidden * channels * 2 * plane}"
        )
    tap0 = bytearray(hidden * channels * plane)
    tap1 = bytearray(hidden * channels * plane)
    for idx in range(hidden * channels):
        src = idx * 2 * plane
        dst = idx * plane
        tap0[dst : dst + plane] = raw_patch[src : src + plane]
        tap1[dst : dst + plane] = raw_patch[src + plane : src + 2 * plane]
    yield (
        "v.patch_embd.weight",
        [patch, patch, channels, hidden],
        GGML_F32,
        widen_bf16_to_f32(bytes(tap0)),
    )
    yield (
        "v.patch_embd.weight.1",
        [patch, patch, channels, hidden],
        GGML_F32,
        widen_bf16_to_f32(bytes(tap1)),
    )
    yield (
        "v.patch_embd.bias",
        [hidden],
        GGML_F32,
        widen_bf16_to_f32(raw(f"{HF_PREFIX}patch_embed.proj.bias")),
    )
    yield (
        "v.position_embd.weight",
        [hidden, vc["num_position_embeddings"]],
        GGML_F32,
        widen_bf16_to_f32(raw(f"{HF_PREFIX}pos_embed.weight")),
    )
    for block in range(vc["depth"]):
        prefix = f"{HF_PREFIX}blocks.{block}."
        out = f"v.blk.{block}."
        for source_name, output_name in (("norm1", "ln1"), ("norm2", "ln2")):
            yield (
                f"{out}{output_name}.weight",
                [hidden],
                GGML_F32,
                widen_bf16_to_f32(raw(f"{prefix}{source_name}.weight")),
            )
            yield (
                f"{out}{output_name}.bias",
                [hidden],
                GGML_F32,
                widen_bf16_to_f32(raw(f"{prefix}{source_name}.bias")),
            )
        for source_name, output_name, shape in (
            ("attn.qkv", "attn_qkv", [hidden, 3 * hidden]),
            ("attn.proj", "attn_out", [hidden, hidden]),
            ("mlp.linear_fc1", "ffn_up", [hidden, vc["intermediate_size"]]),
            ("mlp.linear_fc2", "ffn_down", [vc["intermediate_size"], hidden]),
        ):
            yield (
                f"{out}{output_name}.weight",
                shape,
                GGML_BF16,
                raw(f"{prefix}{source_name}.weight"),
            )
            yield (
                f"{out}{output_name}.bias",
                [shape[1]],
                GGML_F32,
                widen_bf16_to_f32(raw(f"{prefix}{source_name}.bias")),
            )
    yield (
        "v.post_ln.weight",
        [hidden],
        GGML_F32,
        widen_bf16_to_f32(raw(f"{HF_PREFIX}merger.norm.weight")),
    )
    yield (
        "v.post_ln.bias",
        [hidden],
        GGML_F32,
        widen_bf16_to_f32(raw(f"{HF_PREFIX}merger.norm.bias")),
    )
    merger_hidden = hidden * vc["spatial_merge_size"] ** 2
    yield (
        "mm.0.weight",
        [merger_hidden, merger_hidden],
        GGML_BF16,
        raw(f"{HF_PREFIX}merger.linear_fc1.weight"),
    )
    yield (
        "mm.0.bias",
        [merger_hidden],
        GGML_F32,
        widen_bf16_to_f32(raw(f"{HF_PREFIX}merger.linear_fc1.bias")),
    )
    yield (
        "mm.2.weight",
        [merger_hidden, vc["out_hidden_size"]],
        GGML_BF16,
        raw(f"{HF_PREFIX}merger.linear_fc2.weight"),
    )
    yield (
        "mm.2.bias",
        [vc["out_hidden_size"]],
        GGML_F32,
        widen_bf16_to_f32(raw(f"{HF_PREFIX}merger.linear_fc2.bias")),
    )


def convert(hf_dir: Path, out: Path) -> dict[str, Any]:
    config_path = hf_dir / "config.json"
    if not config_path.is_file():
        raise ConversionError(f"missing config.json at {config_path}")
    try:
        raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConversionError(f"cannot read {config_path}: {exc}") from exc
    if not isinstance(raw_config, dict):
        raise ConversionError("config.json must contain an object")
    vision_config = raw_config.get("vision_config")
    if not isinstance(vision_config, dict):
        raise ConversionError("config.json must contain a vision_config object")
    vc = _validate_vision_config(vision_config)
    located, shard_paths = _load_index(hf_dir)
    expected = _expected_names(vc)
    if set(located) != expected:
        missing = sorted(expected - set(located))
        unexpected = sorted(set(located) - expected)
        if missing:
            raise ConversionError(f"missing expected model.visual tensors: {', '.join(missing)}")
        raise ConversionError(f"unexpected model.visual tensors: {', '.join(unexpected)}")
    headers: dict[Path, tuple[int, dict[str, Any]]] = {}
    for shard in sorted(shard_paths):
        header_len, header = _safetensors_header(shard)
        for name in header:
            if name.startswith(HF_PREFIX) and name in located and located[name][0] != shard:
                raise ConversionError(f"duplicate tensor {name} appears in {shard}")
        headers[shard] = (header_len, header)
    for name, (shard_path, _) in located.items():
        header_len, header = headers[shard_path]
        entry = _entry_for(name, shard_path, header, header_len)
        _validate_shapes(name, entry["shape"], vc)
        located[name] = (shard_path, entry)

    try:
        part = out.with_name(out.name + ".part")
        writer = _GgufWriter(part)
    except OSError as exc:
        raise ConversionError(f"cannot create {part}: {exc}") from exc
    try:
        plans = list(_tensor_plans(located, vc))
        metadata = _metadata(vc)
        header = bytearray(GGUF_MAGIC)
        header.extend(struct.pack("<IQQ", GGUF_VERSION, len(plans), len(metadata)))
        for key, value_type, value, element_type in metadata:
            encoded_key = key.encode("utf-8")
            header.extend(struct.pack("<Q", len(encoded_key)))
            header.extend(encoded_key)
            header.extend(struct.pack("<I", value_type))
            if value_type == GGUF_VALUE_STRING:
                encoded = value.encode("utf-8")
                header.extend(struct.pack("<Q", len(encoded)))
                header.extend(encoded)
            elif value_type == GGUF_VALUE_ARRAY:
                if element_type is None:
                    raise ConversionError("array metadata needs an element type")
                header.extend(struct.pack("<IQ", element_type, len(value)))
                for item in value:
                    if element_type == GGUF_VALUE_BOOL:
                        header.append(bool(item))
                    elif element_type == GGUF_VALUE_F32:
                        header.extend(struct.pack("<f", float(item)))
                    else:
                        raise ConversionError(
                            f"unsupported metadata array element type {element_type}"
                        )
            elif value_type == GGUF_VALUE_BOOL:
                header.append(bool(value))
            elif value_type == GGUF_VALUE_I32:
                header.extend(struct.pack("<i", int(value)))
            elif value_type == GGUF_VALUE_U32:
                header.extend(struct.pack("<I", int(value)))
            elif value_type == GGUF_VALUE_F32:
                header.extend(struct.pack("<f", float(value)))
            else:
                raise ConversionError(f"unsupported metadata value type {value_type}")
        alignment = GGUF_ALIGNMENT
        offset = 0
        tensor_infos = []
        for name, ne, ggml_type, data in plans:
            offset = (offset + alignment - 1) // alignment * alignment
            tensor_infos.append(_pack_tensor_info(name, ne, ggml_type, offset))
            offset += len(data)
        header.extend(b"".join(tensor_infos))
        data_start = (len(header) + alignment - 1) // alignment * alignment
        header.extend(b"\0" * (data_start - len(header)))
        writer.write(bytes(header))
        offset = 0
        for _name, _ne, _ggml_type, data in plans:
            aligned = (offset + alignment - 1) // alignment * alignment
            writer.write(b"\0" * (aligned - offset))
            writer.write(data)
            offset = aligned + len(data)
        writer.close()
        try:
            os.replace(part, out)
        except OSError as exc:
            raise ConversionError(f"cannot replace {out} with {part}: {exc}") from exc
    except BaseException:
        with contextlib.suppress(OSError):
            writer.close()
        with contextlib.suppress(OSError):
            part.unlink(missing_ok=True)
        raise
    return {
        "out": str(out),
        "tensor_count": len(plans),
        "hf_tensor_count": len(located),
        "bytes_written": out.stat().st_size,
        "sha256": writer.hasher.hexdigest(),
        "vision_config": raw_config["vision_config"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert Qwen4 HF vision tensors to an mmproj GGUF file"
    )
    parser.add_argument("--hf-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = convert(Path(args.hf_dir), Path(args.out))
    except ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, separators=(",", ":")))
    else:
        print(
            f"wrote {result['out']}: {result['tensor_count']} tensors, "
            f"{result['bytes_written']} bytes, sha256={result['sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
