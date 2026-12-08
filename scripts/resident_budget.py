#!/usr/bin/env python3
"""The one authority for which Qwen4-35B tensors are device-resident and which are streamed.

CONTRACT: any byte budget for this model is a sum over `resident_terms` only. The PLE n-gram
table is read from its GGUF one row at a time and is never a device-resident weight, so it
belongs in `streamed_terms` and never in a resident total.

Replaces the hand-rolled pattern of writing a fresh GiB total in a new evidence file and
quietly summing a streamed table into it.

Worked example:
    from resident_budget import is_resident, STREAMED_TENSORS
    assert not is_resident("per_layer_token_embd.weight")
    assert is_resident("blk.0.ffn_gate_exps.weight")

Anti-pattern this module exists to stop:
    total_gib = expert_gib + ngram_gib      # sums a streamed table into a VRAM figure
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: Tensors the engine streams rather than holds. Deliberately spelled out and NOT matched by
#: bare "ple" or "engram", because the per-block PLE tensors at blk.1 ARE resident.
STREAMED_TENSORS: tuple[str, ...] = (
    "per_layer_token_embd",
    "per_layer_token_embd.weight",
)

#: Prose aliases that unambiguously mean the streamed table.
STREAMED_ALIASES: tuple[str, ...] = (
    "per_layer_token_embd",
    "n-gram table",
    "ngram table",
    "engram table",
    "ple table",
)

#: Words that mark a number as a residency claim rather than a file size.
RESIDENCY_WORDS: tuple[str, ...] = (
    "resident",
    "residency",
    "vram",
    "gpu-resident",
    "device-resident",
    "on the card",
    "fits on one card",
    "fits across two cards",
)

#: The machine-readable declaration key. Distinct from the engine's own `resident_budget`,
#: which is a host-RAM expert budget in src/program/generate.cpp and means something else.
DECLARATION_KEY = "strata_resident_budget"

_SIZE_TOKEN = re.compile(r"\b(\d+(?:\.\d+)?)\s*(GiB|GB|MiB|MB|B)\b", re.IGNORECASE)


def normalize(name: str) -> str:
    """Lowercase and strip a trailing `: <type>` so allocation lines classify cleanly."""
    text = name.strip().lower()
    return text.rsplit(":", 1)[0].strip() if ":" in text else text


def is_resident(name: str) -> bool:
    """True when `name` is a device-resident tensor, False when it is streamed."""
    low = normalize(name)
    return not any(alias in low for alias in STREAMED_TENSORS)


def mentions_streamed(text: str) -> bool:
    """True when `text` names the streamed table in any of its prose forms."""
    low = text.lower()
    return any(alias in low for alias in STREAMED_ALIASES)


def mentions_residency(text: str) -> bool:
    """True when `text` attaches a residency meaning to a number."""
    low = text.lower()
    return any(word in low for word in RESIDENCY_WORDS)


def size_tokens(text: str) -> list[str]:
    """Every `12.3 GiB`-shaped token in `text`, as written."""
    return [f"{num} {unit}" for num, unit in _SIZE_TOKEN.findall(text)]


def _as_int(value: object) -> int | None:
    """Coerce a byte count to int. Floats and numeric strings are accepted only when exact."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        try:
            return int(value.replace(",", "").strip())
        except ValueError:
            return None
    return None


def declaration_errors(decl: dict) -> list[str]:
    """Validate one `strata_resident_budget` declaration. Empty list means clean.

    Rules, in the order they are reported:
      D2  a streamed tensor appears in `resident_terms`
      D3  `resident_total_bytes` is not the sum of its own `resident_terms`
      D4  `total_bytes` is not resident_total_bytes plus the streamed terms
      D5  the declaration names the table but omits it from `streamed_terms`
    """
    errors: list[str] = []
    resident = decl.get("resident_terms") or []
    streamed = decl.get("streamed_terms") or []
    if not isinstance(resident, list) or not isinstance(streamed, list):
        return [f"{DECLARATION_KEY}: resident_terms and streamed_terms must be lists"]
    for term in resident:
        if not isinstance(term, dict):
            errors.append(f"{DECLARATION_KEY}: a resident term is not an object: {term!r}")
            continue
        name = str(term.get("name", ""))
        if not is_resident(name):
            errors.append(
                f"D2 n-gram table {name} is in resident_terms; the PLE table is read from its "
                "GGUF by row and is never a device-resident weight "
                "(src/kernels/ngram.cpp:243-330, include/strata/kernels/ngram.hpp:8-10, "
                "tools/iq_pack.py:65)"
            )
    declared_resident = _as_int(decl.get("resident_total_bytes"))
    if declared_resident is None:
        errors.append(
            "D3 resident_total_bytes is missing or not an integer; a budget must state its "
            "resident total as a whole number of bytes"
        )
    else:
        summed = sum(_as_int(t.get("bytes")) or 0 for t in resident if isinstance(t, dict))
        if declared_resident != summed:
            errors.append(
                f"D3 resident_total_bytes {declared_resident} does not equal the sum of "
                f"resident_terms {summed}; a budget total must be the sum of its own resident terms"
            )
    declared_total = _as_int(decl.get("total_bytes"))
    if declared_total is None:
        errors.append(
            "D4 total_bytes is missing or not an integer; a budget must state its total as a "
            "whole number of bytes"
        )
    elif declared_resident is not None:
        streamed_bytes = sum(_as_int(t.get("bytes")) or 0 for t in streamed if isinstance(t, dict))
        expected = declared_resident + streamed_bytes
        if declared_total != expected:
            errors.append(
                f"D4 total_bytes {declared_total} does not equal resident_total_bytes "
                f"{declared_resident} + streamed_terms {streamed_bytes} = {expected}"
            )
    named = [str(t.get("name", "")) for t in resident + streamed if isinstance(t, dict)]
    if any(not is_resident(n) for n in named) and not streamed:
        errors.append(
            "D5 the declaration names the n-gram table but does not classify it in streamed_terms"
        )
    return errors


def find_declarations(text: str, path: Path) -> list[tuple[int, dict]]:
    """Every declaration in `text`, as (1-based line, object).

    In `.json` the declaration is a key anywhere in the tree. In `.md` it is a fenced ```json
    block containing the key.
    """
    found: list[tuple[int, dict]] = []
    if path.suffix == ".json":
        try:
            tree = json.loads(text)
        except json.JSONDecodeError:
            return found
        for obj in _walk(tree):
            if isinstance(obj, dict) and DECLARATION_KEY in obj:
                decl = obj[DECLARATION_KEY]
                if isinstance(decl, dict):
                    found.append((1, decl))
        return found
    fence = re.compile(r"```json\s*\n(.*?)```", re.DOTALL)
    for match in fence.finditer(text):
        block = match.group(1)
        if DECLARATION_KEY not in block:
            continue
        try:
            tree = json.loads(block)
        except json.JSONDecodeError:
            continue
        line = text.count("\n", 0, match.start(1)) + 1
        for obj in _walk(tree):
            if isinstance(obj, dict) and DECLARATION_KEY in obj:
                decl = obj[DECLARATION_KEY]
                if isinstance(decl, dict):
                    found.append((line, decl))
    return found


_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def _normalize(text: str) -> str:
    """Collapse whitespace so a line re-wrap does not change a unit's digest."""
    return " ".join(text.split())


def logical_units(text: str, path: Path) -> list[tuple[int, str]]:
    """Split an artifact into the units D1 reasons about, as (1-based line, normalized text).

    A `.json` file is one unit. Markdown splits into fenced code blocks, table rows, bullet items
    and paragraphs, so an unrelated edit to one bullet cannot change another bullet's digest.
    """
    if path.suffix == ".json":
        return [(1, _normalize(text))]
    units: list[tuple[int, str]] = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if stripped.startswith("```"):
            start = index
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                index += 1
            index += 1
            units.append((start + 1, _normalize("\n".join(lines[start:index]))))
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            units.append((index + 1, _normalize(stripped)))
            index += 1
            continue
        if _BULLET.match(line) or _HEADING.match(line):
            units.append((index + 1, _normalize(stripped)))
            index += 1
            continue
        start = index
        block = [line]
        index += 1
        while (
            index < len(lines)
            and lines[index].strip()
            and not lines[index].strip().startswith("```")
        ):
            block.append(lines[index])
            index += 1
        units.append((start + 1, _normalize(" ".join(block))))
    return units


def section_bounds(text: str, line: int) -> tuple[int, int]:
    """The (start, end) 1-based line span of the heading section containing `line`.

    A declaration only covers the section it lives in, so one declaration at the top of an
    append-only work log cannot exempt every later entry.
    """
    lines = text.splitlines()
    start = 1
    end = len(lines)
    for offset, row in enumerate(lines, start=1):
        if offset >= line:
            break
        if _HEADING.match(row):
            start = offset
    for offset in range(line, len(lines) + 1):
        if offset > line and _HEADING.match(lines[offset - 1]):
            end = offset - 1
            break
    return (start, end)


def declarations_in_section(text: str, path: Path, line: int) -> list[dict]:
    """Declarations whose own line falls inside the section containing `line`."""
    start, end = section_bounds(text, line)
    if path.suffix == ".json":
        return [decl for _line, decl in find_declarations(text, path)]
    return [decl for where, decl in find_declarations(text, path) if start <= where <= end]


def _walk(node: object) -> list[object]:
    out: list[object] = []
    if isinstance(node, dict):
        out.append(node)
        for value in node.values():
            out.extend(_walk(value))
    elif isinstance(node, list):
        for value in node:
            out.extend(_walk(value))
    return out


if __name__ == "__main__":
    raise SystemExit(f"{Path(__file__).name} is a library; run scripts/check_resident_budget.py")
