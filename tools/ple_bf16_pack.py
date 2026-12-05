"""tools/ple_bf16_pack.py - the PLE n-gram table exactly as Qwen shipped it (BF16), as a GGUF.

    python tools/ple_bf16_pack.py --model <checkpoint dir> --output <ple-bf16.gguf> [--dry-run]

Qwen4-35B-A3B's checkpoint stores the table as 128 shards `...ngram_embedding.shard_{k}.weight` of
[1250028, 128] BF16: 160,003,584 rows of 128 values, 256 B a row, 40.96 GB.  The engine already
reads a BF16 PLE tensor (include/strata/kernels/ngram.hpp: PLE_ROW_BYTES_BF16 = PLE_HEAD_DIM * 2,
which is 256 B for the 35B geometry, and src/kernels/ngram.cpp decodes it with bf16_dequant_row), so
this file is the artifact the CUDA/HIP and Arc paths both stream from disk, table never resident.

The output is a one-tensor GGUF: `per_layer_token_embd.weight`, ne = [128, 160003584], type BF16
(ggml type 30), with `strata.ple.format` = "bf16".  ne0 = 128 is the fast axis, which is the shard's
own row layout, so the bytes are copied straight out of the safetensors files in shard order -
nothing is decoded, rounded or scaled - and memory stays flat.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import struct
import sys

GGUF_TYPE_STRING = 8
GGML_TYPE_BF16 = 30
ALIGN = 32
CHUNK = 64 << 20
TENSOR_NAME = "per_layer_token_embd.weight"
SHARD_MARKER = ".ngram_embedding.shard_"


@dataclasses.dataclass(frozen=True)
class Shard:
    """One n-gram shard: where its rows live and how big they are."""

    path: pathlib.Path
    offset: int  # absolute byte offset of the tensor's first row in the file
    rows: int
    dim: int
    nbytes: int  # rows * dim * 2


def safetensors_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def gguf_string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_string(key, val):
    return gguf_string(key) + struct.pack("<I", GGUF_TYPE_STRING) + gguf_string(val)


def collect_shards(model):
    """Return the n-gram shards in shard order, refusing a layout the table cannot be built from."""
    index = model / "model.safetensors.index.json"
    wmap = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    shards = {}
    for name in wmap:
        if SHARD_MARKER in name and name.endswith(".weight"):
            shards[int(name.rsplit(".shard_", 1)[1].split(".")[0])] = name
    if not shards:
        sys.exit(f"no ngram_embedding shards in {model}")
    if sorted(shards) != list(range(len(shards))):
        sys.exit(f"the n-gram shards are not numbered 0..{len(shards) - 1} without gaps")

    parts, dim = [], None
    for k in range(len(shards)):
        name = shards[k]
        path = model / wmap[name]
        hdr, base = safetensors_header(path)
        t = hdr[name]
        if t["dtype"] != "BF16" or len(t["shape"]) != 2:
            sys.exit(f"{name} is {t['dtype']} {t['shape']}, not a 2-D BF16 tensor")
        rows, this_dim = t["shape"]
        nbytes = t["data_offsets"][1] - t["data_offsets"][0]
        if nbytes != rows * this_dim * 2:
            sys.exit(f"{name}: {nbytes} B of data does not match its shape")
        if dim is None:
            dim = this_dim
        elif this_dim != dim:
            sys.exit(f"{name}: {this_dim} values a row, the table has {dim}")
        parts.append(Shard(path, base + t["data_offsets"][0], rows, this_dim, nbytes))
    return parts


def build_header(model, rows, dim):
    """The GGUF v3 header of the one-tensor table: ne = [dim, rows], BF16, offset 0."""
    kvs = [
        kv_string("general.architecture", "strata-ple"),
        kv_string("general.name", "PLE n-gram table, BF16 as shipped"),
        kv_string("strata.ple.format", "bf16"),
        kv_string("strata.ple.source", model.name),
    ]
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs)) + b"".join(kvs)
    head += gguf_string(TENSOR_NAME) + struct.pack("<I", 2) + struct.pack("<QQ", dim, rows)
    head += struct.pack("<I", GGML_TYPE_BF16) + struct.pack("<Q", 0)
    head += b"\0" * ((-len(head)) % ALIGN)
    return head


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--model", required=True, help="the checkpoint directory (model.safetensors.index.json)"
    )
    ap.add_argument("--output", "--out", dest="output", required=True, help="the GGUF to write")
    ap.add_argument("--dry-run", action="store_true", help="print the receipt and write nothing")
    a = ap.parse_args(argv)
    model, out = pathlib.Path(a.model), pathlib.Path(a.output)

    parts = collect_shards(model)
    rows = sum(p.rows for p in parts)
    dim = parts[0].dim
    row_bytes = dim * 2
    head = build_header(model, rows, dim)
    out_bytes = len(head) + rows * row_bytes
    print(
        f"ple-bf16: shards={len(parts)} rows={rows} dim={dim} row_bytes={row_bytes} "
        f"output_bytes={out_bytes} ({out_bytes / 1e9:.2f} GB)",
        flush=True,
    )
    if a.dry_run:
        print("dry run: nothing written")
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    written = 0
    with open(tmp, "wb") as w:
        w.write(head)
        for i, p in enumerate(parts):
            with open(p.path, "rb") as f:
                f.seek(p.offset)
                left = p.nbytes
                while left:
                    b = f.read(min(CHUNK, left))
                    if not b:
                        sys.exit(f"short read in {p.path}")
                    w.write(b)
                    left -= len(b)
            written += p.nbytes
            if i % 16 == 15 or i == len(parts) - 1:
                print(f"  {i + 1:3d}/{len(parts)} shards, {written / 1e9:.1f} GB", flush=True)
    if tmp.stat().st_size != out_bytes:
        sys.exit(f"size check failed: {tmp.stat().st_size} != {out_bytes}")
    tmp.replace(out)
    print(f"wrote {out} ({rows} rows x {dim} BF16, {out_bytes} B, header {len(head)} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
