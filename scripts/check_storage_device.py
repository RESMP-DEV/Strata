#!/usr/bin/env python3
"""Refuse any storage measurement that does not name the physical device it ran on.

Contract: `python3 scripts/check_storage_device.py` exits 0 when every storage claim in the tree
either predates the guard or cites a manifest device in a `strata_storage_measurement`
declaration, and exits 1 with one `FAIL storage-device: <path>:<line> <rule> ...` line per
violation.

Replaces the hand-rolled pattern of writing a tok/s number into an evidence file with no record of
which drive produced it, which is how the same n-gram table came to be described as "on the root
NVMe" in one receipt and "on a rotational disk" in another.

Worked example:
    python3 scripts/check_storage_device.py        # exit 0
Anti-pattern this check exists to stop:
    tok_s = 4059.5                                 # no device, so NVMe and HDD look identical

Rules:
  D1  a logical unit states a storage metric and names a medium, with no declaration in its section
  D2  the declaration's device_key is not in the manifest
  D3  the device_key resolves to a device whose identity is not established
  D4  media_class or rotational disagrees with the manifest entry
  D6  the manifest itself is malformed or asserts an unprobed specific media class
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

import resident_budget as rb
import storage_device as sd

ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = ("evidence", "docs")
SKIP_DIRS = {".git", "build", ".worktrees", ".sindexer", "__pycache__", ".ruff_cache"}
BASELINE_PATH = ROOT / "scripts" / "storage_device_baseline.json"
BASELINE_SCHEMA = "strata-storage-device-baseline-v1"


@dataclass(frozen=True)
class Violation:
    path: Path
    line: int
    code: str
    detail: str
    digest: str = ""


def _baseline() -> set[str]:
    try:
        raw = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    if raw.get("schema") != BASELINE_SCHEMA:
        return set()
    return set(raw.get("entries") or {})


def digest(path: Path, rule: str, unit: str) -> str:
    """Stable identity of one violation: where it is, which rule, and what it says."""
    try:
        rel = path.relative_to(ROOT).as_posix()
    except ValueError:
        rel = path.name
    return hashlib.sha256(f"{rel}\x00{rule}\x00{unit}".encode()).hexdigest()


def _iter_files() -> list[Path]:
    files: list[Path] = []
    for name in SCAN_ROOTS:
        root = ROOT / name
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in {".json", ".md", ".txt", ".svg"}:
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            files.append(path)
    return files


def _undeclared(path: Path, text: str) -> list[Violation]:
    """D1: a logical unit states a storage metric and names a medium, undeclared in its section."""
    known = _baseline()
    out: list[Violation] = []
    for line, unit in rb.logical_units(text, path):
        if not sd.is_storage_claim(unit):
            continue
        if rb.declarations_in_section(text, path, line):
            continue
        if any(sd.DECLARATION_KEY in node for node in sd._walk({})):
            continue
        if _declaration_in_section(text, path, line):
            continue
        unit_digest = digest(path, "D1", unit)
        if unit_digest in known:
            continue
        out.append(
            Violation(
                path=path,
                line=line,
                code="D1",
                detail=(
                    "this unit states a storage metric and names a medium with no "
                    f"{sd.DECLARATION_KEY} declaration in its section; cite a device_key from "
                    f"{sd.MANIFEST_PATH.name} so NVMe, HDD and TLC are distinguishable"
                ),
                digest=unit_digest,
            )
        )
    return out


def _declaration_in_section(text: str, path: Path, line: int) -> bool:
    start, end = rb.section_bounds(text, line)
    if path.suffix == ".json":
        return bool(sd.find_declarations(text, path))
    return any(start <= where <= end for where, _decl in sd.find_declarations(text, path))


def _declaration_checks(path: Path, text: str) -> list[Violation]:
    """D2-D4 for every declaration in the artifact."""
    out: list[Violation] = []
    for line, decl in sd.find_declarations(text, path):
        for error in sd.declaration_errors(decl):
            out.append(Violation(path=path, line=line, code=error.split(" ", 1)[0], detail=error))
    return out


def _manifest_checks() -> list[Violation]:
    """D6: the manifest itself is well formed."""
    doc = sd.manifest()
    if not doc:
        return [
            Violation(
                path=sd.MANIFEST_PATH,
                line=1,
                code="D6",
                detail=f"the manifest {sd.MANIFEST_PATH.name} is missing or unreadable",
            )
        ]
    return [
        Violation(path=sd.MANIFEST_PATH, line=1, code=error.split(" ", 1)[0], detail=error)
        for error in sd.manifest_errors(doc)
    ]


def check_all() -> list[Violation]:
    """Every new violation in the tree, sorted by path then line."""
    violations: list[Violation] = []
    violations.extend(_manifest_checks())
    for path in _iter_files():
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        violations.extend(_undeclared(path, text))
        violations.extend(_declaration_checks(path, text))
    return sorted(violations, key=lambda v: (str(v.path), v.line, v.code))


def main() -> int:
    violations = check_all()
    if not violations:
        print("PASS storage-device: every storage claim names a manifest device")
        return 0
    for violation in violations:
        rel = violation.path.relative_to(ROOT)
        print(f"FAIL storage-device: {rel}:{violation.line} {violation.code} {violation.detail}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
