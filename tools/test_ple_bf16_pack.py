#!/usr/bin/env python3
"""Host-safe tests for the BF16 PLE GGUF packer.

    python3 tools/test_ple_bf16_pack.py

The checkpoint is synthetic: a few small BF16 shards with values that are not all representable in
bf16 (0.1 is not), so a packer that re-derived the values instead of copying the bytes would fail.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import struct
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("ple_bf16_pack", TOOLS / "ple_bf16_pack.py")
assert SPEC is not None and SPEC.loader is not None
PACK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACK)

READER_SPEC = importlib.util.spec_from_file_location("gguf_reader", TOOLS / "gguf_reader.py")
assert READER_SPEC is not None and READER_SPEC.loader is not None
READER = importlib.util.module_from_spec(READER_SPEC)
READER_SPEC.loader.exec_module(READER)

PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
RECEIPT = re.compile(
    r"ple-bf16: shards=(\d+) rows=(\d+) dim=(\d+) row_bytes=(\d+) output_bytes=(\d+)"
)


def bf16_bytes(values):
    """A bf16 is the top 16 bits of a float32, so widening is exact and narrowing truncates."""
    out = bytearray()
    for value in values:
        (bits,) = struct.unpack("<I", struct.pack("<f", value))
        out += struct.pack("<H", bits >> 16)
    return bytes(out)


def write_safetensors(path: Path, tensors: dict[str, tuple[bytes, str, list[int]]]) -> None:
    header = {}
    offset = 0
    for name, (payload, dtype, shape) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((8 - (len(raw) % 8)) % 8)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)
        for payload, _, _ in tensors.values():
            handle.write(payload)


def build_checkpoint(root: Path, shards: dict[int, tuple[int, int]]) -> tuple[bytes, list[bytes]]:
    """Write a checkpoint whose n-gram shards are `shards` (index -> (rows, dim)).

    Two shards share one file, the way the real checkpoint keeps 12 of them in one safetensors file.
    Returns the concatenated row bytes and the per-shard payloads.
    """
    dim = next(iter(shards.values()))[1]
    payloads = {}
    for index in sorted(shards):
        rows, shard_dim = shards[index]
        values = []
        for row in range(rows):
            values.extend([1.0 + row, -2.5, 0.1, 3.0][:shard_dim])
        payloads[index] = bf16_bytes(values)

    files: dict[str, dict[str, tuple[bytes, str, list[int]]]] = {
        "a.safetensors": {},
        "b.safetensors": {},
    }
    weight_map = {}
    for index in sorted(shards):
        rows, shard_dim = shards[index]
        name = f"{PREFIX}.shard_{index}.weight"
        target = "a.safetensors" if index % 2 == 0 else "b.safetensors"
        files[target][name] = (payloads[index], "BF16", [rows, shard_dim])
        weight_map[name] = target
    for target, tensors in files.items():
        if tensors:
            write_safetensors(root / target, tensors)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    assert dim
    return b"".join(payloads[i] for i in sorted(payloads)), [payloads[i] for i in sorted(payloads)]


class PleBf16PackTest(unittest.TestCase):
    def test_packed_gguf_carries_every_row_byte_for_byte(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shards = {0: (2, 4), 1: (3, 4), 2: (1, 4)}
            rows, payloads = build_checkpoint(root, shards)
            out = root / "ple-bf16.gguf"

            self.assertEqual(PACK.main(["--model", str(root), "--output", str(out)]), 0)
            self.assertTrue(out.exists())

            gguf = READER.GGUFFile(out)
            self.assertEqual(gguf.version, 3)
            self.assertEqual(gguf.metadata["general.architecture"], "strata-ple")
            self.assertEqual(gguf.metadata["strata.ple.format"], "bf16")
            self.assertEqual(len(gguf.tensors), 1)

            tensor = gguf.tensors[0]
            self.assertEqual(tensor.name, "per_layer_token_embd.weight")
            self.assertEqual(tensor.type_id, 30)
            self.assertEqual(tensor.type_name, "BF16")
            self.assertEqual(tensor.shape, [4, 6])  # ne0 = the fast axis, 4 values a row
            self.assertEqual(tensor.offset, 0)
            self.assertEqual(gguf.data_start % 32, 0)

            with out.open("rb") as handle:
                handle.seek(gguf.data_start)
                packed = handle.read(len(rows))
            self.assertEqual(len(packed), len(rows))
            self.assertEqual(out.stat().st_size, gguf.data_start + len(rows))

            # Row for row, not blob for blob: every shard's rows land in the order written.
            packed_rows = [packed[i * 8 : (i + 1) * 8] for i in range(len(packed) // 8)]
            expected_rows = [rows[i * 8 : (i + 1) * 8] for i in range(len(rows) // 8)]
            self.assertEqual(packed_rows, expected_rows)
            self.assertEqual(b"".join(packed_rows), b"".join(payloads))

    def test_dry_run_prints_the_receipt_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shards = {0: (2, 4), 1: (3, 4)}
            rows, _ = build_checkpoint(root, shards)
            out = root / "ple-bf16.gguf"

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                self.assertEqual(
                    PACK.main(["--model", str(root), "--output", str(out), "--dry-run"]), 0
                )
            printed = buffer.getvalue()

            match = RECEIPT.search(printed)
            self.assertIsNotNone(match, printed)
            shards_n, rows_n, dim_n, row_bytes_n, out_bytes_n = (int(g) for g in match.groups())
            self.assertEqual(shards_n, 2)
            self.assertEqual(rows_n, 5)
            self.assertEqual(dim_n, 4)
            self.assertEqual(row_bytes_n, 8)
            self.assertIn("dry run", printed)
            self.assertFalse(out.exists())
            self.assertFalse(list(root.glob("*.part")))

            # The receipt's size is the size the real write produces: header + rows.
            head = PACK.build_header(root, rows_n, dim_n)
            self.assertEqual(out_bytes_n, len(head) + rows_n * row_bytes_n)

    def test_non_bf16_shard_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            name = f"{PREFIX}.shard_0.weight"
            write_safetensors(
                root / "a.safetensors",
                {name: (b"\x00" * 16, "F32", [4, 1])},
            )
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {name: "a.safetensors"}})
            )
            with self.assertRaises(SystemExit):
                PACK.main(["--model", str(root), "--output", str(root / "out.gguf")])

    def test_gapped_shard_numbers_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            build_checkpoint(root, {0: (1, 4), 2: (1, 4)})
            with self.assertRaises(SystemExit):
                PACK.main(["--model", str(root), "--output", str(root / "out.gguf")])

    def test_missing_shards_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
            with self.assertRaises(SystemExit):
                PACK.main(["--model", str(root), "--output", str(root / "out.gguf")])


if __name__ == "__main__":
    unittest.main()
