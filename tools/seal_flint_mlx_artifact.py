#!/usr/bin/env python3
"""Seal an MLX model directory with SHA256SUMS and an artifact manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

SUMS_NAME = "SHA256SUMS"
MANIFEST_NAME = "artifact-manifest.json"
SKIP = {SUMS_NAME, MANIFEST_NAME}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect(model: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(model.iterdir()):
        if not path.is_file() or path.name in SKIP:
            continue
        rows.append({"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    return rows


def write_sums(model: Path, rows: list[dict[str, Any]]) -> Path:
    target = model / SUMS_NAME
    target.write_text(
        "".join(f"{row['sha256']}  {row['path']}\n" for row in rows), encoding="utf-8"
    )
    return target


def seal(
    model: Path,
    manifest_path: Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not model.is_dir():
        raise ValueError(f"model directory does not exist: {model}")
    rows = collect(model)
    if not rows:
        raise ValueError(f"model directory holds no sealable files: {model}")
    sums = write_sums(model, rows)
    manifest = {
        "schema": "strata-flint-mlx-artifact-v1",
        "model": model.name,
        "files": rows,
        "parameter_bytes": sum(row["bytes"] for row in rows),
        "file_count": len(rows),
        "sha256sums_sha256": sha256(sums),
    }
    if metadata:
        manifest.update(metadata)
    target = manifest_path or (model / MANIFEST_NAME)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify(model: Path) -> dict[str, Any]:
    """Re-read the sealed sums and re-hash every listed file."""
    sums = model / SUMS_NAME
    if not sums.exists():
        raise ValueError(f"missing {sums}")
    failures = []
    checked = 0
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        path = model / name
        if not path.exists():
            failures.append({"path": name, "error": "missing"})
            continue
        actual = sha256(path)
        if actual != digest:
            failures.append({"path": name, "error": f"hash {actual} != {digest}"})
        checked += 1
    return {"checked": checked, "failures": failures, "ok": not failures}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    metadata = None
    if args.metadata:
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    manifest = seal(args.model, args.manifest, metadata)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if args.verify:
        result = verify(args.model)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["ok"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
