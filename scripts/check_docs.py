#!/usr/bin/env python3
"""Validate the README reference split and documentation index."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
INDEX = ROOT / "docs" / "README.md"
MAX_README_LINES = 140
FORBIDDEN_PARALLEL_AUTHORITIES = (
    "docs/ROADMAP.md",
    "docs/STATUS.md",
    "docs/reference/PROJECT_STATUS.md",
)

#: Directories under the repository root that are scanned for documentation references.
SCAN_ROOTS = (
    "bench",
    "cmake",
    "data",
    "include",
    "plugins",
    "ref",
    "scripts",
    "serve",
    "src",
    "sycl",
    "tests",
    "tools",
)
#: Root level files that are scanned for documentation references.
SCAN_FILES = (
    "CMakeLists.txt",
    "Dockerfile",
    "chat.py",
    "docker-entrypoint.sh",
    "justfile",
    "requirements.txt",
    "setup.py",
    "setup.sh",
    "update.sh",
    "SETUP.bat",
    "START-HERE.bat",
    "UPDATE.bat",
)
#: File suffixes that carry prose or source text and are therefore scanned.
SCAN_SUFFIXES = frozenset(
    {
        ".bat",
        ".c",
        ".cc",
        ".cmake",
        ".cpp",
        ".cu",
        ".cuh",
        ".cxx",
        ".h",
        ".hh",
        ".hpp",
        ".hxx",
        ".inc",
        ".in",
        ".json",
        ".ps1",
        ".py",
        ".sh",
        ".toml",
        ".txt",
        ".yaml",
        ".yml",
    }
)
#: Directories whose content never carries a normative repository citation.
SKIP_DIRS = frozenset(
    {
        ".git",
        ".ruff_cache",
        ".sindexer",
        ".venv",
        ".worktrees",
        "__pycache__",
        "build",
        "evidence",
        "third_party",
    }
)
#: This checker and its own test file cite missing documents on purpose, as fixtures.
EXCLUDED_FILES = frozenset(
    {
        "scripts/check_docs.py",
        "scripts/tests/test_check_docs.py",
    }
)
#: Documents that are named in the source but were never written. Each entry is a known debt
#: that stays visible through the reference count printed by the check.
ALLOWED_MISSING_DOCS = (
    "docs/activation-contract.md",
    "docs/capture-format.md",
    "docs/EXPERTDEC.md",
    "docs/kv-streaming-design.md",
    "docs/native-mmvq.md",
    "docs/pack-format.md",
    "docs/q2_0-contract.md",
    "docs/QSAROWS.md",
    "docs/QUANTS.md",
    "docs/sampling.md",
    "docs/semantics.md",
)
#: Names that other checks assert must never exist. A citation of one of them is a guard
#: against a parallel authority, not a reference to a contract.
GUARDED_ABSENT_DOCS = FORBIDDEN_PARALLEL_AUTHORITIES
#: A plain text citation of a document under docs/, not a markdown link.
DOC_REFERENCE = re.compile(r"docs/[A-Za-z0-9_./-]+\.md")


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def _local_targets(path: Path) -> list[str]:
    return [target for target, _fragment in _local_references(path)]


def _local_references(path: Path) -> list[tuple[str, str]]:
    text = path.read_text(encoding="utf-8")
    references = []
    for value in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text):
        target, separator, fragment = value.partition("#")
        references.append((target if separator else target, fragment if separator else ""))
    references.extend(
        (target, "")
        for target in re.findall(r"<(?:a|img)\b[^>]*?(?:href|src)=\"([^\"#]+)(?:#[^\"]*)?\"", text)
    )
    return [
        reference
        for reference in references
        if reference[0] and not re.match(r"^[a-z][a-z0-9+.-]*:", reference[0])
    ]


def _heading_slugs(path: Path) -> set[str]:
    slugs: set[str] = set()
    seen: dict[str, int] = {}
    for heading in re.findall(r"^#{1,6}\s+(.+?)\s*$", path.read_text(encoding="utf-8"), re.M):
        slug = re.sub(r"[^\w\s-]", "", heading.lower(), flags=re.UNICODE)
        slug = re.sub(r"\s", "-", slug)
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        slugs.add(slug if count == 0 else f"{slug}-{count}")
    return set(slugs)


def _links_resolve() -> CheckResult:
    missing: list[str] = []
    for path in (README, INDEX):
        if not path.is_file():
            missing.append(str(path.relative_to(ROOT)))
            continue
        for target, fragment in _local_references(path):
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                missing.append(f"{path.relative_to(ROOT)} -> {target}")
            elif fragment and resolved.suffix == ".md" and fragment not in _heading_slugs(resolved):
                missing.append(f"{path.relative_to(ROOT)} -> {target}#{fragment}")
    return CheckResult(
        "docs-links",
        not missing,
        "README and index links resolve" if not missing else f"missing: {', '.join(missing)}",
    )


def _index_covers_docs() -> CheckResult:
    if not INDEX.is_file():
        return CheckResult("docs-index-coverage", False, "docs/README.md is absent")
    docs_root = ROOT / "docs"
    expected = {
        path.relative_to(docs_root).as_posix() for path in docs_root.rglob("*.md") if path != INDEX
    }
    indexed: list[str] = []
    for target in _local_targets(INDEX):
        resolved = (INDEX.parent / target).resolve()
        try:
            relative = resolved.relative_to(docs_root).as_posix()
        except ValueError:
            continue
        if resolved.suffix == ".md":
            indexed.append(relative)
    duplicates = sorted(name for name in set(indexed) if indexed.count(name) != 1)
    missing = sorted(expected - set(indexed))
    extra = sorted(set(indexed) - expected)
    if duplicates:
        missing.extend(f"{name} (duplicate)" for name in duplicates)
    missing.extend(extra)
    return CheckResult(
        "docs-index-coverage",
        not missing,
        f"{len(expected)} nested documents are indexed exactly once"
        if not missing
        else f"not indexed: {', '.join(missing)}",
    )


def _readme_contract() -> CheckResult:
    if not README.is_file():
        return CheckResult("readme-reference-split", False, "README.md is absent")
    lines = README.read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    required = (
        "docs/README.md",
        "docs/architecture.md#project-status-and-governance",
    )
    missing = [link for link in required if f"]({link})" not in text]
    problems = [f"missing link {link}" for link in missing]
    if len(lines) > MAX_README_LINES:
        problems.append(f"{len(lines)} lines exceeds {MAX_README_LINES}")
    status_marker = "## Project status and governance"
    if status_marker not in text:
        problems.append("missing README status heading")
    else:
        status_section = text.split(status_marker, 1)[-1].split("##", 1)[0]
        status_rows = status_section.count("\n| ") - 1
        if status_rows > 6:
            problems.append(f"README status table has {status_rows} rows; keep it compact")
    return CheckResult(
        "readme-reference-split",
        not problems,
        f"compact {len(lines)}-line entry page routes status and reference detail"
        if not problems
        else "; ".join(problems),
    )


def _authority_contract() -> CheckResult:
    parallel = [path for path in FORBIDDEN_PARALLEL_AUTHORITIES if (ROOT / path).exists()]
    return CheckResult(
        "docs-authorities",
        not parallel,
        "README and architecture retain their status/plan authorities"
        if not parallel
        else f"parallel authority: {', '.join(parallel)}",
    )


@dataclass(frozen=True)
class DocsReferenceViolation:
    """One broken documentation reference, named by location, rule and detail."""

    location: str
    rule: str
    detail: str


def _scan_files() -> list[Path]:
    """Every text file the reference scan reads, in a stable order."""
    candidates: list[tuple[Path, bool]] = []
    for name in SCAN_ROOTS:
        root = ROOT / name
        if root.is_dir():
            candidates.extend((path, False) for path in root.rglob("*") if path.is_file())
    for name in SCAN_FILES:
        candidates.append((ROOT / name, True))
    files: list[Path] = []
    for path, explicit in candidates:
        if not explicit and path.suffix not in SCAN_SUFFIXES and path.name != "CMakeLists.txt":
            continue
        try:
            relative = path.relative_to(ROOT).as_posix()
        except ValueError:
            continue
        parts = relative.split("/")
        if any(part in SKIP_DIRS for part in parts):
            continue
        if relative in EXCLUDED_FILES:
            continue
        files.append(path)
    return sorted(files, key=lambda path: path.as_posix())


def _references(path: Path) -> list[tuple[int, str]]:
    """Every plain text citation of a document under docs/, with its line number."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    found: list[tuple[int, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        for match in DOC_REFERENCE.findall(line):
            found.append((number, match))
    return found


def _docs_references() -> tuple[list[DocsReferenceViolation], dict[str, int]]:
    """Check every documentation citation against the tree.

    A cited document that does not exist is a violation unless its exact path is allowed.
    An allowed path that now exists, or that nothing cites any more, is a violation too, so the
    allowlist cannot accumulate entries that no longer describe the tree.
    """
    violations: list[DocsReferenceViolation] = []
    counts: dict[str, int] = {name: 0 for name in ALLOWED_MISSING_DOCS}
    cited_files: dict[str, set[str]] = {name: set() for name in ALLOWED_MISSING_DOCS}
    for path in _scan_files():
        relative = path.relative_to(ROOT).as_posix()
        for number, target in _references(path):
            if target in GUARDED_ABSENT_DOCS:
                continue
            if target in ALLOWED_MISSING_DOCS:
                if relative not in cited_files[target]:
                    cited_files[target].add(relative)
                continue
            if (ROOT / target).exists():
                continue
            violations.append(
                DocsReferenceViolation(
                    location=f"{relative}:{number}",
                    rule="R1 dangling-reference",
                    detail=f"referenced document {target} does not exist",
                )
            )
    for name in ALLOWED_MISSING_DOCS:
        counts[name] = len(cited_files[name])
        if (ROOT / name).exists():
            violations.append(
                DocsReferenceViolation(
                    location=name,
                    rule="R2 allowlist-entry-resolved",
                    detail=f"allowed document {name} exists on disk; remove the allowlist entry",
                )
            )
        elif counts[name] == 0:
            violations.append(
                DocsReferenceViolation(
                    location=name,
                    rule="R3 allowlist-entry-unused",
                    detail=f"allowed document {name} is no longer referenced; remove the entry",
                )
            )
    return violations, counts


def check_all() -> list[CheckResult]:
    return [_readme_contract(), _authority_contract(), _index_covers_docs(), _links_resolve()]


def main() -> int:
    if str(Path(__file__).parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).parent))
    failed = False
    for result in check_all():
        print(f"{'PASS' if result.passed else 'FAIL'} {result.name}: {result.detail}")
        failed = failed or not result.passed
    violations, counts = _docs_references()
    if violations:
        for violation in violations:
            print(f"FAIL docs-references: {violation.location} {violation.rule} {violation.detail}")
        print(f"FAIL docs-references: {len(violations)} violation(s)")
        failed = True
    else:
        summary = ", ".join(f"{name} ({counts[name]} citing file(s))" for name in sorted(counts))
        print(f"PASS docs-references: {summary}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
