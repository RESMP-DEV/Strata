#!/usr/bin/env python3
"""Refuse an artifact placement on a rotational device that the policy does not allow.

Contract: `python3 scripts/check_artifact_placement.py` exits 0 when no unit under `evidence/`
or `docs/` names a concrete path that resolves to a rotational device for an artifact class
the policy does not permit there, and exits 1 with one
`FAIL artifact-placement: <path>:<line> <rule> ...` line per violation.

`--config <path>` (repeatable) additionally checks a serving config's `args` array, which is
the authoritative statement of what a lane actually opens. That is the mode that catches a
lane quietly pointed back at the HDD.

Worked example:
    python3 scripts/check_artifact_placement.py
    python3 scripts/check_artifact_placement.py \
        --config /home/kearm/strata-scratch/qwen4-35b/server.json

Anti-pattern this check exists to stop:
    offload_folder = offload_folder or "/mnt/resmp-24tb/rco-offload"
    # GPU scratch on a rotational HDD

Rules:
  P1  a unit places an artifact class on a rotational device the policy does not allow,
      and its own section carries no strata_artifact_placement declaration for that pair
  P2  the policy allow table names a device_key that is not in the manifest
  P3  the policy allow table names a device whose identity is not established
  P4  a declaration is malformed, names an unknown device or class, or claims a pair the
      policy does not allow
  P5  the policy itself is malformed
  P6  a default value in a maintained tool or script places an artifact on a rotational device
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

import artifact_placement as ap  # noqa: E402
import resident_budget as rb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = ("evidence", "docs")
SKIP_DIRS = {".git", "build", ".worktrees", ".sindexer", "__pycache__", ".ruff_cache"}
SUFFIXES = {".json", ".md", ".txt", ".svg"}
CODE_ROOTS = ("tools", "scripts")
CODE_SUFFIXES = {".py", ".sh"}
# The guard's own docstrings quote the anti-pattern verbatim, so they must not scan themselves.
CODE_SELF = {
    "scripts/artifact_placement.py",
    "scripts/check_artifact_placement.py",
    # The colocated test names slow-device paths on purpose, as fixtures.
    "scripts/tests/test_check_artifact_placement.py",
}
# A path literal used as a default: `x = "/mnt/..."` or `x = x or "/mnt/..."`.
_DEFAULT_PATH = re.compile(r"""(?:=|\bor\b)\s*["'](/[^"']+)["']""")
BASELINE_PATH = ROOT / "scripts" / "artifact_placement_baseline.json"
BASELINE_SCHEMA = "strata-artifact-placement-baseline-v1"
UNIT_RULE = "P1"
_FENCE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL)


@dataclass(frozen=True)
class Violation:
    path: Path
    line: int
    code: str
    detail: str
    digest: str = ""


def _baseline() -> set[str]:
    """Frozen digests of units that already violated the guard when it was introduced.

    Called on every pass, never cached in a module constant, so a test can monkeypatch it.
    A missing file, corrupt JSON, or a wrong schema yields an empty set, which makes every
    historical unit re-fire: the guard fails loudly rather than silently passing.
    """
    try:
        raw = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    if raw.get("schema") != BASELINE_SCHEMA:
        return set()
    return set(raw.get("entries") or {})


def digest(path: Path, rule: str, unit: str) -> str:
    """Stable identity of one unit violation: where it is, which rule, and what it says."""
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
            if not path.is_file() or path.suffix not in SUFFIXES:
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            files.append(path)
    return files


def find_declarations(text: str, path: Path) -> list[tuple[int, dict]]:
    """Every `strata_artifact_placement` object in an artifact, as (1-based line, object).

    Keyed to this guard's own declaration key only: a neighbouring `strata_resident_budget`
    or `strata_storage_measurement` block must never suppress a placement violation.
    """
    out: list[tuple[int, dict]] = []
    if path.suffix == ".json":
        try:
            tree = json.loads(text)
        except json.JSONDecodeError:
            return out
        for node in rb._walk(tree):
            if isinstance(node, dict) and ap.DECLARATION_KEY in node:
                value = node[ap.DECLARATION_KEY]
                if isinstance(value, dict):
                    out.append((1, value))
        return out
    for match in _FENCE.finditer(text):
        block = match.group(1)
        if ap.DECLARATION_KEY not in block:
            continue
        try:
            tree = json.loads(block)
        except json.JSONDecodeError:
            continue
        line = text.count("\n", 0, match.start(1)) + 1
        for node in rb._walk(tree):
            if isinstance(node, dict) and ap.DECLARATION_KEY in node:
                value = node[ap.DECLARATION_KEY]
                if isinstance(value, dict):
                    out.append((line, value))
    return out


def _declarations_in_section(text: str, path: Path, line: int) -> list[dict]:
    """Declarations whose own line falls inside the section containing `line`."""
    start, end = rb.section_bounds(text, line)
    if path.suffix == ".json":
        return [decl for _line, decl in find_declarations(text, path)]
    return [decl for where, decl in find_declarations(text, path) if start <= where <= end]


def _undeclared(path: Path, text: str, host: str | None = None) -> list[Violation]:
    """P1: a unit places a disallowed class on a rotational device, undeclared in its section."""
    known = _baseline()
    out: list[Violation] = []
    for line, unit in rb.logical_units(text, path):
        if not ap.is_placement_claim(unit, host=host):
            continue
        declarations = _declarations_in_section(text, path, line)
        for raw, key, cls in ap.placements_in(unit, host=host):
            if not ap.is_guarded(key, host=host) or ap.allowed(key, cls):
                continue
            if any(
                d.get("device_key") == key and d.get("artifact_class") == cls for d in declarations
            ):
                continue
            unit_digest = digest(path, UNIT_RULE, unit)
            if unit_digest in known:
                continue
            out.append(
                Violation(
                    path=path,
                    line=line,
                    code=UNIT_RULE,
                    detail=(
                        f"places {cls} on rotational device {key} at {raw}; the policy allows "
                        f"only {ap.policy().get('allow', {}).get(key, [])} there"
                    ),
                    digest=unit_digest,
                )
            )
            break
    return out


def _config_violations(path: Path, doc: dict, host: str | None = None) -> list[Violation]:
    """P1 for a serving config: its `args` array is what the lane actually opens."""
    out: list[Violation] = []
    for raw, key, cls in ap.config_placements(doc, host=host):
        if not key:
            out.append(
                Violation(
                    path=path,
                    line=1,
                    code=UNIT_RULE,
                    detail=f"{cls} path {raw} resolves to no manifest device",
                )
            )
            continue
        if not ap.is_guarded(key, host=host) or ap.allowed(key, cls):
            continue
        out.append(
            Violation(
                path=path,
                line=1,
                code=UNIT_RULE,
                detail=(
                    f"config places {cls} on rotational device {key} at {raw}; the policy allows "
                    f"only {ap.policy().get('allow', {}).get(key, [])} there"
                ),
            )
        )
    return out


def check_all(host: str | None = None) -> list[Violation]:
    """Every violation in the tree, sorted by (path, line, code)."""
    out: list[Violation] = []
    for path in _iter_files():
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        out.extend(_undeclared(path, text, host))
    for path in _code_files():
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        out.extend(_code_defaults(path, text, host))
    for error in ap.policy_errors():
        code, _, detail = error.partition(" ")
        out.append(Violation(path=ap.POLICY_PATH, line=1, code=code, detail=detail))
    return sorted(out, key=lambda v: (str(v.path), v.line, v.code))


def _code_files() -> list[Path]:
    files: list[Path] = []
    for name in CODE_ROOTS:
        root = ROOT / name
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in CODE_SUFFIXES:
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.relative_to(ROOT).as_posix() in CODE_SELF:
                continue
            files.append(path)
    return files


def _code_defaults(path: Path, text: str, host: str | None = None) -> list[Violation]:
    """P6: a default in a maintained tool or script places an artifact on a rotational device."""
    known = _baseline()
    out: list[Violation] = []
    for offset, line in enumerate(text.splitlines(), start=1):
        for match in _DEFAULT_PATH.finditer(line):
            raw = match.group(1)
            key, length = ap.resolve_device(raw, host=host)
            if key is None or length == 0 or not ap.is_guarded(key, host=host):
                continue
            # A bare mount root names a device, not an artifact on it.
            if len(ap._norm(raw)) <= length + 1:
                continue
            cls = ap.classify_path(raw)
            if ap.allowed(key, cls):
                continue
            unit = " ".join(line.split())
            unit_digest = digest(path, "P6", unit)
            if unit_digest in known:
                continue
            out.append(
                Violation(
                    path=path,
                    line=offset,
                    code="P6",
                    detail=(
                        f"default places {cls} on rotational device {key} at {raw}; the policy "
                        f"allows only {ap.policy().get('allow', {}).get(key, [])} there"
                    ),
                    digest=unit_digest,
                )
            )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Refuse unjustified artifact placement on a guarded device."
    )
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        metavar="PATH",
        help="also check this serving config's args array (repeatable)",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="target host key in the device manifest (default: manifest default_host)",
    )
    args = parser.parse_args(argv)

    violations = check_all(host=args.host)
    for raw in args.config:
        path = Path(raw)
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"FAIL artifact-placement: {path}:1 P1 config cannot be read: {exc}")
            violations.append(
                Violation(path=path, line=1, code=UNIT_RULE, detail="unreadable config")
            )
            continue
        cfg_host = doc.get("host")
        if args.host and cfg_host and args.host != cfg_host:
            violations.append(
                Violation(
                    path=path,
                    line=1,
                    code=UNIT_RULE,
                    detail=(
                        f"config declares host {cfg_host!r}, which disagrees with "
                        f"--host {args.host!r}"
                    ),
                )
            )
            continue
        violations.extend(_config_violations(path, doc, host=args.host))

    if not violations:
        print(
            "PASS artifact-placement: no artifact sits on a guarded device without a policy reason"
        )
        return 0
    for v in sorted(violations, key=lambda x: (str(x.path), x.line, x.code)):
        try:
            rel = v.path.relative_to(ROOT)
        except ValueError:
            rel = v.path
        print(f"FAIL artifact-placement: {rel}:{v.line} {v.code} {v.detail}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
