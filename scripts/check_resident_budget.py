#!/usr/bin/env python3
"""Refuse any residency budget that counts the streamed n-gram table as device-resident weight.

Contract: `python3 scripts/check_resident_budget.py` exits 0 when every artifact that names the
PLE n-gram table either predates the guard or carries a machine-checkable
`strata_resident_budget` declaration, and every declaration is internally consistent. It exits 1
with one `FAIL resident-budget: <path>:<line> <rule> ...` line per violation.

Replaces the hand-rolled pattern of writing a fresh GiB total for this model in a new evidence
file and quietly summing a streamed table into it, which has now happened repeatedly.

Worked example:
    python3 scripts/check_resident_budget.py        # exit 0
Anti-pattern this check exists to stop:
    total_gib = expert_gib + ngram_gib              # streamed table summed into a VRAM figure

Rules:
  D1  a non-grandfathered artifact names the n-gram table with no declaration
  D2  a streamed tensor appears in a declaration's `resident_terms`
  D3  `resident_total_bytes` is not the sum of its own `resident_terms`
  D4  `total_bytes` is not resident_total_bytes plus the streamed terms
  D5  the declaration names the table but omits it from `streamed_terms`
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

ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = ("evidence", "docs")
SKIP_DIRS = {".git", "build", ".worktrees", ".sindexer", "__pycache__", ".ruff_cache"}

#: Historical mentions are exempt ONLY by their exact content digest. A new paragraph, table row
#: or JSON field anywhere in the tree produces a new digest and must declare its terms. There is
#: deliberately no flag that regenerates this file: an agent must not be able to rubber-stamp a
#: violation. Regenerate it only by hand, in review, with the reason recorded in the work log.
BASELINE_PATH = ROOT / "scripts" / "resident_budget_baseline.json"
BASELINE_SCHEMA = "strata-resident-budget-baseline-v1"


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
    rel = path.relative_to(ROOT).as_posix() if _is_in_tree(path) else path.name
    payload = f"{rel}\x00{rule}\x00{unit}".encode()
    return hashlib.sha256(payload).hexdigest()


def _is_in_tree(path: Path) -> bool:
    try:
        path.relative_to(ROOT)
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class Violation:
    path: Path
    line: int
    code: str
    detail: str
    digest: str = ""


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
    """D1: a logical unit names the table without a declaration in its own section.

    A unit whose digest is in the frozen baseline is historical and is suppressed here, so every
    caller sees the same answer.
    """
    out: list[Violation] = []
    known = _baseline()
    for line, unit in rb.logical_units(text, path):
        if not rb.mentions_streamed(unit):
            continue
        if rb.declarations_in_section(text, path, line):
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
                    "this paragraph names the n-gram table with no "
                    f"{rb.DECLARATION_KEY} declaration in its own section; declare "
                    "resident_terms and streamed_terms so the total can be checked "
                    "(the table is streamed per src/kernels/ngram.cpp:243-330)"
                ),
                digest=unit_digest,
            )
        )
    return out


def _declaration_checks(path: Path, text: str) -> list[Violation]:
    """D2-D5 for every declaration, grandfathered or not."""
    out: list[Violation] = []
    for line, decl in rb.find_declarations(text, path):
        for error in rb.declaration_errors(decl):
            out.append(Violation(path=path, line=line, code=error.split(" ", 1)[0], detail=error))
    return out


def check_all() -> list[Violation]:
    """Every new violation in the tree, sorted by path then line.

    A violation whose digest is in the frozen baseline is historical and is suppressed. Editing
    the wording of a historical unit changes its digest, so it reappears and must be declared or
    re-baselined in review.
    """
    violations: list[Violation] = []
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
        print("PASS resident-budget: no residency budget counts the streamed n-gram table")
        return 0
    for violation in violations:
        rel = violation.path.relative_to(ROOT)
        print(f"FAIL resident-budget: {rel}:{violation.line} {violation.code} {violation.detail}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
