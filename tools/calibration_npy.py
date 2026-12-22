#!/usr/bin/env python3
"""Convert Strata raw calibration token streams into exact ``.npy`` matrices.

The W4A16 recipe on the compute host loads its calibration matrix with
``numpy.load(path, mmap_mode="r")`` and verifies a declared SHA-256, so this
tool writes the ``.npy`` container by hand: no numpy import is required on the
control host, and the emitted bytes are reproducible from the raw token stream
alone.  The raw stream is never retokenized, resampled, or reordered.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

RAW_FORMAT = "strata-rco-tokens-v1"
NPY_FORMAT = "strata-calibration-npy-v1"
NPY_MAGIC = b"\x93NUMPY"
NPY_VERSION = b"\x01\x00"
DTYPE_DESCR = "<i4"


class CalibrationError(ValueError):
    """Raised when a calibration stream or output matrix violates its contract."""


def require_distinct_paths(path: Path, other: Path, *, role: str) -> None:
    """Refuse two argument paths that name one file, through any alias.

    A shared path would let one write truncate or replace the other before its
    hash is recorded.  Symlinks are caught by resolving both paths; hard links
    are caught by comparing file identity once both files exist.
    """
    try:
        same_file = path.resolve() == other.resolve() or os.path.samefile(path, other)
    except OSError:
        # At least one path does not exist yet, so only the resolved names apply.
        same_file = path.resolve() == other.resolve()
    except RuntimeError as error:
        # A self-referencing symlink cannot be resolved; report it as a refused
        # path instead of a traceback.
        raise CalibrationError(f"--{role} path cannot be resolved: {error}") from error
    if same_file:
        raise CalibrationError(f"--{role} {path} and {other} name one file; use distinct paths")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_raw_tokens(path: Path) -> list[int]:
    """Read a Strata raw token stream (little-endian unsigned int32)."""
    data = path.read_bytes()
    if len(data) % 4 != 0:
        raise CalibrationError(f"{path}: raw stream length {len(data)} is not a multiple of 4")
    values = array.array("i")
    values.frombytes(data)
    if values.itemsize != 4:
        raise CalibrationError(f"{path}: expected 4-byte tokens, got {values.itemsize}")
    if sys.byteorder != "little":
        values.byteswap()
    if any(value < 0 for value in values):
        raise CalibrationError(f"{path}: raw stream contains negative token IDs")
    return list(values)


def npy_header(shape: tuple[int, int]) -> bytes:
    header = (
        "{'descr': '" + DTYPE_DESCR + "', 'fortran_order': False, "
        "'shape': (" + str(shape[0]) + ", " + str(shape[1]) + "), }"
    )
    prefix = len(NPY_MAGIC) + 2 + 2
    padding = 64 - ((prefix + len(header) + 1) % 64)
    header = header + " " * padding + "\n"
    return NPY_MAGIC + NPY_VERSION + len(header).to_bytes(2, "little") + header.encode("latin1")


def write_npy_int32(path: Path, tokens: list[int], shape: tuple[int, int]) -> None:
    """Write a C-order little-endian int32 ``.npy`` matrix."""
    expected = shape[0] * shape[1]
    if len(tokens) != expected:
        raise CalibrationError(
            f"token count {len(tokens)} does not match shape {shape[0]}x{shape[1]}"
        )
    values = array.array("i", tokens)
    if values.itemsize != 4:
        raise CalibrationError(f"expected 4-byte tokens, got {values.itemsize}")
    if sys.byteorder != "little":
        values.byteswap()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(npy_header(shape))
        handle.write(values.tobytes())


def read_npy_matrix(path: Path) -> tuple[tuple[int, int], list[int]]:
    """Parse a ``.npy`` file written by this tool and return shape and tokens."""
    with path.open("rb") as handle:
        magic = handle.read(6)
        if magic != NPY_MAGIC:
            raise CalibrationError(f"{path}: not a .npy file")
        version = handle.read(2)
        if version != NPY_VERSION:
            raise CalibrationError(f"{path}: unsupported .npy version {version!r}")
        header_length = int.from_bytes(handle.read(2), "little")
        header = handle.read(header_length).decode("latin1")
        if f"'{DTYPE_DESCR}'" not in header:
            raise CalibrationError(f"{path}: expected dtype {DTYPE_DESCR}, got {header!r}")
        shape_text = header.split("'shape':", 1)[1].split(")", 1)[0]
        dimensions = [int(part) for part in shape_text.replace("(", "").split(",") if part.strip()]
        if len(dimensions) != 2:
            raise CalibrationError(f"{path}: expected a 2-D matrix, got {dimensions}")
        values = array.array("i")
        values.frombytes(handle.read())
        if values.itemsize != 4:
            raise CalibrationError(f"{path}: expected 4-byte tokens, got {values.itemsize}")
        if sys.byteorder != "little":
            values.byteswap()
        return (dimensions[0], dimensions[1]), list(values)


def validate_source_receipt(
    path: Path | None,
    *,
    raw_sha256: str,
    sequences: int,
    sequence_length: int,
) -> dict[str, Any] | None:
    """Return a validated source receipt, or None when none was supplied."""
    if path is None:
        return None
    source = json.loads(path.read_text(encoding="utf-8"))
    if source.get("format") != RAW_FORMAT:
        observed_format = source.get("format")
        raise CalibrationError(
            f"{path}: expected source format {RAW_FORMAT}, got {observed_format!r}"
        )
    declared = source.get("raw_output_sha256")
    if declared != raw_sha256:
        raise CalibrationError(f"{path}: raw stream SHA-256 {declared} != observed {raw_sha256}")
    try:
        source_sequences = int(source.get("sequences", -1))
        source_sequence_length = int(source.get("sequence_length", -1))
    except (TypeError, ValueError, OverflowError) as error:
        raise CalibrationError(
            f"{path}: source receipt sequences and sequence_length must be integers"
        ) from error
    if source_sequences != sequences or source_sequence_length != sequence_length:
        raise CalibrationError(f"{path}: sequence geometry mismatch")
    return source


def build_matrix(
    raw_path: Path,
    output_path: Path,
    *,
    sequences: int,
    sequence_length: int,
    split: str,
    dataset: str,
    source_receipt: Path | None = None,
) -> dict[str, Any]:
    if sequences <= 0 or sequence_length <= 0:
        raise CalibrationError("sequences and sequence_length must be positive")
    require_distinct_paths(output_path, raw_path, role="output")
    if source_receipt is not None:
        require_distinct_paths(output_path, source_receipt, role="output")
    tokens = read_raw_tokens(raw_path)
    expected = sequences * sequence_length
    if len(tokens) != expected:
        raise CalibrationError(
            f"{raw_path}: expected {expected} tokens for {sequences}x{sequence_length}, "
            f"got {len(tokens)}"
        )
    # The receipt is checked before the matrix is written, so a refused run
    # leaves an existing output matrix untouched.
    source = validate_source_receipt(
        source_receipt,
        raw_sha256=sha256_file(raw_path),
        sequences=sequences,
        sequence_length=sequence_length,
    )
    write_npy_int32(output_path, tokens, (sequences, sequence_length))
    shape, roundtrip = read_npy_matrix(output_path)
    if shape != (sequences, sequence_length):
        raise CalibrationError(f"{output_path}: round-trip shape {shape} mismatch")
    if roundtrip != tokens:
        raise CalibrationError(f"{output_path}: round-trip token mismatch")
    receipt: dict[str, Any] = {
        "format": NPY_FORMAT,
        "split": split,
        "dataset": dataset,
        "source": {
            "path": str(raw_path),
            "sha256": sha256_file(raw_path),
            "bytes": raw_path.stat().st_size,
            "tokens": len(tokens),
        },
        "output": {
            "path": str(output_path),
            "sha256": sha256_file(output_path),
            "bytes": output_path.stat().st_size,
            "dtype": "int32",
            "shape": [sequences, sequence_length],
        },
        "token_ids": {
            "min": min(tokens),
            "max": max(tokens),
        },
        "non_claims": [
            "No tokenizer ran; the token stream was copied byte-for-byte from the "
            "recorded raw stream.",
            "No model forward, quantization, calibration, or measurement ran.",
        ],
    }
    if source is not None:
        receipt["source"]["receipt"] = str(source_receipt)
        receipt["source"]["receipt_sha256"] = sha256_file(source_receipt)
        receipt["source"]["dataset_name"] = source.get("dataset_name")
        receipt["source"]["tokenizer"] = source.get("tokenizer")
        receipt["source"]["tokenizer_revision"] = source.get("tokenizer_revision")
    return receipt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sequences", required=True, type=int)
    parser.add_argument("--sequence-length", required=True, type=int)
    parser.add_argument("--split", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--source-receipt", type=Path)
    parser.add_argument("--receipt", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.receipt is not None:
            require_distinct_paths(args.receipt, args.raw, role="receipt")
            require_distinct_paths(args.receipt, args.output, role="receipt")
            if args.source_receipt is not None:
                require_distinct_paths(args.receipt, args.source_receipt, role="receipt")
        if args.source_receipt is not None:
            require_distinct_paths(args.source_receipt, args.raw, role="source-receipt")
            require_distinct_paths(args.source_receipt, args.output, role="source-receipt")
        receipt = build_matrix(
            args.raw,
            args.output,
            sequences=args.sequences,
            sequence_length=args.sequence_length,
            split=args.split,
            dataset=args.dataset,
            source_receipt=args.source_receipt,
        )
    except (CalibrationError, OSError, json.JSONDecodeError) as error:
        print(json.dumps({"format": NPY_FORMAT, "passed": False, "error": str(error)}))
        return 2
    payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
