#!/usr/bin/env python3
"""Host-side preflight for a Strata run config that turns on the KV cold tier.

Contract: `python3 scripts/check_kv_tier_config.py <config.json> ...` validates one or
more Strata run configs (a JSON object with an "args" list) or the engine arguments
given with `--args`. It exits 0 when every config satisfies the rules below, and 1
with one `FAIL kv-tier-config: <path>:<rule> <message>` line per violation. `--json`
prints the same verdict as a JSON report, and `--self-test` runs the built-in
contract cases.

Why R2 exists: the engine only keeps the VRAM reserve it was given. With
`--vram-reserve-mib` absent, the auto-sizing path shrinks the reserve to fit
`--expert-cache auto` (down to 300 MiB, src/program/generate.cpp:6237-6254), so the
expert cache absorbed the VRAM the resident window freed and a 24 GB card ended a
run with 401 MiB free. An explicit reserve pins that headroom, so the number the
operator chose is the number the engine keeps. A tier config with no explicit
reserve has no stated headroom at all, which is how the 401 MiB run happened.

Rules:
  R1  `--kv-tier` needs `--kv-resident` of at least 20480 cells
  R2  `--kv-tier` needs an explicit `--vram-reserve-mib` of at least 512 MiB
  R3  the tier path is absolute, a dedicated subdirectory, not `/` or a mount root,
      and carries no `..`
  R4  `--kv-tier-l1` is at least 1 when it is present
  R5  `--kv-tier` with `--batch` above 0 or with a layer split is an error
  R6  a duplicated engine flag in the args is an error

Replaces the hand-rolled pattern of reading a run config's flags by eye and
discovering the missing reserve, the shared tier directory, or the batched path
only when the engine refuses the run.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "strata-kv-tier-config-v1"

#: The engine's own floor for the resident window (src/program/generate.cpp:863).
MIN_KV_RESIDENT_CELLS = 20480
#: The headroom the tier keeps free on the card.
MIN_VRAM_RESERVE_MIB = 512
#: The L1 cache holds at least one group per layer.
MIN_KV_TIER_L1 = 1

#: Engine flags that take a value. The parser needs to know these to find a flag's
#: value; a flag it does not know is read as a switch and its value is ignored.
VALUE_FLAGS = frozenset(
    {
        "--batch",
        "--control-vector",
        "--control-vector-layer-range",
        "--control-vector-scaled",
        "--cvec-dir",
        "--eos-ids",
        "--expert-cache",
        "--expert-cache-device1",
        "--expert-profile",
        "--kv",
        "--kv-resident",
        "--kv-tier",
        "--kv-tier-l1",
        "--layer-split",
        "--max-context",
        "--max-new",
        "--mtp",
        "--native",
        "--native-dense-gguf",
        "--pack",
        "--peer-device",
        "--pipeline-windows",
        "--ple-gguf",
        "--prefill",
        "--prompt-cache",
        "--pcie-frac",
        "--seed",
        "--short-read",
        "--slots",
        "--spec",
        "--split-device",
        "--tokens-file",
        "--vram-reserve-mib",
    }
)

#: The engine's own repeatable flags: it appends to a vector, so a second
#: occurrence is not a duplicate (src/program/generate.cpp:2534, 2722-2723).
REPEATABLE_FLAGS = frozenset({"--control-vector", "--control-vector-scaled", "--native-dense-gguf"})


@dataclass(frozen=True)
class Violation:
    """One rule breach in one config."""

    config: str
    rule: str
    message: str

    def line(self) -> str:
        return f"FAIL kv-tier-config: {self.config}:{self.rule} {self.message}"

    def as_json(self) -> dict[str, str]:
        return {"config": self.config, "rule": self.rule, "message": self.message}


@dataclass(frozen=True)
class ConfigReport:
    """The verdict for one config."""

    path: str
    source: str
    arg_count: int
    kv_tier: bool
    violations: tuple[Violation, ...]


def parse_args(tokens: list[str]) -> list[tuple[str, str | None]]:
    """Split the engine args into (flag, value) pairs. A flag's value is None when it is missing."""
    pairs: list[tuple[str, str | None]] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("--"):
            value: str | None = None
            if token in VALUE_FLAGS and index + 1 < len(tokens):
                candidate = tokens[index + 1]
                if not candidate.startswith("--"):
                    value = candidate
                    index += 1
            pairs.append((token, value))
        index += 1
    return pairs


def _values(pairs: list[tuple[str, str | None]], flag: str) -> list[str | None]:
    return [value for name, value in pairs if name == flag]


def _number(pairs: list[tuple[str, str | None]], flag: str) -> tuple[bool, int | None, str | None]:
    """The flag's last value as (present, number, raw). The number is None when it is not one."""
    values = _values(pairs, flag)
    if not values:
        return False, None, None
    raw = values[-1]
    if raw is None:
        return True, None, None
    try:
        return True, int(raw.strip()), raw
    except ValueError:
        return True, None, raw


def _has_tier(pairs: list[tuple[str, str | None]]) -> bool:
    return any(name == "--kv-tier" for name, _ in pairs)


def _mount_roots() -> set[str]:
    """The mount points this host records, so a mount root is recognized without a shell."""
    roots: set[str] = set()
    try:
        text = Path("/etc/fstab").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return roots
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.split()
        if len(fields) >= 2:
            roots.add(fields[1].rstrip("/") or "/")
    return roots


def path_problems(raw: str, mount_roots: set[str] | None = None) -> list[str]:
    """Every reason the tier path is not a dedicated subdirectory of a mounted filesystem."""
    if not raw:
        return ["the tier path is empty"]
    if not raw.startswith("/"):
        return [f"the tier path {raw!r} is not absolute"]
    problems: list[str] = []
    parts = [part for part in raw.split("/") if part]
    if ".." in parts:
        problems.append(f"the tier path {raw!r} contains '..'")
    if not parts:
        problems.append("the tier path is the filesystem root")
    elif len(parts) < 2:
        problems.append(
            f"the tier path {raw!r} is a top-level directory, not a dedicated subdirectory"
        )
    roots = _mount_roots() if mount_roots is None else set(mount_roots)
    normalized = raw.rstrip("/") or "/"
    if normalized in roots or os.path.ismount(normalized):
        problems.append(
            f"the tier path {raw!r} is a mount point; the tier needs its own subdirectory under it"
        )
    return problems


def rule_r1(pairs: list[tuple[str, str | None]], label: str) -> list[Violation]:
    """R1: the tier publishes a layer's host copy, so the layer must be streamed."""
    if not _has_tier(pairs):
        return []
    present, number, raw = _number(pairs, "--kv-resident")
    if not present:
        return [
            Violation(
                label,
                "R1",
                f"--kv-tier needs --kv-resident of at least {MIN_KV_RESIDENT_CELLS} cells: "
                "the tier publishes a layer's host copy, and only a streamed layer has one",
            )
        ]
    if number is None:
        return [Violation(label, "R1", f"--kv-resident {raw!r} is not a number of cells")]
    if number < MIN_KV_RESIDENT_CELLS:
        return [
            Violation(
                label,
                "R1",
                f"--kv-resident is {number} cells; the engine's floor for a streamed layer is "
                f"{MIN_KV_RESIDENT_CELLS} cells",
            )
        ]
    return []


def rule_r2(pairs: list[tuple[str, str | None]], label: str) -> list[Violation]:
    """R2: the reserve must be stated, so the headroom on the card is the operator's choice."""
    if not _has_tier(pairs):
        return []
    present, number, raw = _number(pairs, "--vram-reserve-mib")
    if not present:
        return [
            Violation(
                label,
                "R2",
                f"--kv-tier needs an explicit --vram-reserve-mib of at least "
                f"{MIN_VRAM_RESERVE_MIB} MiB: without the flag the engine shrinks its "
                "reserve to fit --expert-cache auto (src/program/generate.cpp:6237-6254)",
            )
        ]
    if number is None:
        return [Violation(label, "R2", f"--vram-reserve-mib {raw!r} is not a number of MiB")]
    if number < MIN_VRAM_RESERVE_MIB:
        return [
            Violation(
                label,
                "R2",
                f"--vram-reserve-mib is {number} MiB; the tier needs at least "
                f"{MIN_VRAM_RESERVE_MIB} MiB of headroom on the card",
            )
        ]
    return []


def rule_r3(
    pairs: list[tuple[str, str | None]], label: str, mount_roots: set[str] | None = None
) -> list[Violation]:
    """R3: the tier owns one dedicated subdirectory, never a shared mount point."""
    values = _values(pairs, "--kv-tier")
    if not values:
        return []
    raw = values[-1] or ""
    return [Violation(label, "R3", problem) for problem in path_problems(raw, mount_roots)]


def rule_r4(pairs: list[tuple[str, str | None]], label: str) -> list[Violation]:
    """R4: the L1 cache holds at least one group per layer."""
    present, number, raw = _number(pairs, "--kv-tier-l1")
    if not present:
        return []
    if number is None:
        return [Violation(label, "R4", f"--kv-tier-l1 {raw!r} is not a number of groups")]
    if number < MIN_KV_TIER_L1:
        return [
            Violation(
                label,
                "R4",
                f"--kv-tier-l1 is {number}; the L1 cache needs at least "
                f"{MIN_KV_TIER_L1} group per layer",
            )
        ]
    return []


def rule_r5(pairs: list[tuple[str, str | None]], label: str) -> list[Violation]:
    """R5: the tier's stage-scoped coordinators are not wired for the batched or split path."""
    if not _has_tier(pairs):
        return []
    problems: list[str] = []
    present, number, _raw = _number(pairs, "--batch")
    if present and number is not None and number > 0:
        problems.append(
            f"--kv-tier refuses --batch {number}: the tier's stage and slot-scoped "
            "coordinators are not wired for the batched path (src/program/generate.cpp:3132-3137)"
        )
    split = _values(pairs, "--layer-split")
    if split and split[-1]:
        problems.append(
            f"--kv-tier refuses a layer split (--layer-split {split[-1]}): the tier's "
            "stage and slot-scoped coordinators are not wired for the split path "
            "(src/program/generate.cpp:3132-3137)"
        )
    return [Violation(label, "R5", problem) for problem in problems]


def rule_r6(pairs: list[tuple[str, str | None]], label: str) -> list[Violation]:
    """R6: the engine keeps the last value of a repeated flag, so a repeat is a mistake."""
    counts = Counter(flag for flag, _ in pairs)
    problems: list[str] = []
    for flag in sorted(counts):
        count = counts[flag]
        if count > 1 and flag not in REPEATABLE_FLAGS:
            problems.append(f"{flag} appears {count} times; the engine keeps the last value")
    return [Violation(label, "R6", problem) for problem in problems]


def check_args(args: list[str], label: str, mount_roots: set[str] | None = None) -> list[Violation]:
    """Every rule breach in one config's engine args, in rule order."""
    pairs = parse_args(args)
    violations: list[Violation] = []
    violations.extend(rule_r1(pairs, label))
    violations.extend(rule_r2(pairs, label))
    violations.extend(rule_r3(pairs, label, mount_roots))
    violations.extend(rule_r4(pairs, label))
    violations.extend(rule_r5(pairs, label))
    violations.extend(rule_r6(pairs, label))
    return violations


#: A tier config that satisfies every rule.
BASE_FLAGS: dict[str, str | None] = {
    "--pack": "/models/pack",
    "--native": "/models/qwen3.8-flash-next.gguf",
    "--expert-cache": "auto",
    "--kv": "int8",
    "--kv-resident": "32768",
    "--kv-tier": "/mnt/optane/strata-kv-tier",
    "--kv-tier-l1": "2",
    "--vram-reserve-mib": "700",
    "--max-context": "131072",
}


def _args(changes: dict[str, str | None] | None = None) -> list[str]:
    """The valid args with the named flags changed; a None value drops the flag."""
    flags = dict(BASE_FLAGS)
    if changes:
        flags.update(changes)
    args: list[str] = []
    for name, value in flags.items():
        if value is None:
            continue
        args.append(name)
        args.append(str(value))
    return args


#: The engine lines each message cites. A cite that drifts points the operator at code that is
#: not there anymore, so the built-in cases check the cites as well as the rules.
CITE_CASES: tuple[tuple[str, list[str], str, str], ...] = (
    (
        "R2-reserve-cite",
        _args({"--vram-reserve-mib": None}),
        "R2",
        "src/program/generate.cpp:6237-6254",
    ),
    ("R5-batch-cite", [*_args(), "--batch", "4"], "R5", "src/program/generate.cpp:3132-3137"),
    (
        "R5-layer-split-cite",
        [*_args(), "--layer-split", "24,36"],
        "R5",
        "src/program/generate.cpp:3132-3137",
    ),
)


def _self_test_cases() -> list[tuple[str, list[str], set[str], set[str] | None]]:
    """(name, engine args, expected rules, mount roots) for the built-in contract cases."""
    return [
        ("valid", _args(), set(), None),
        ("R1-missing-resident", _args({"--kv-resident": None}), {"R1"}, None),
        ("R1-small-resident", _args({"--kv-resident": "8192"}), {"R1"}, None),
        ("R2-missing-reserve", _args({"--vram-reserve-mib": None}), {"R2"}, None),
        ("R2-small-reserve", _args({"--vram-reserve-mib": "256"}), {"R2"}, None),
        ("R3-relative-path", _args({"--kv-tier": "kv-tier"}), {"R3"}, None),
        ("R3-root-path", _args({"--kv-tier": "/"}), {"R3"}, None),
        ("R3-parent-path", _args({"--kv-tier": "/mnt/optane/../strata-kv-tier"}), {"R3"}, None),
        ("R3-mount-root", _args({"--kv-tier": "/mnt/optane"}), {"R3"}, {"/mnt/optane"}),
        ("R4-empty-l1", _args({"--kv-tier-l1": "0"}), {"R4"}, None),
        ("R5-batch", [*_args(), "--batch", "4"], {"R5"}, None),
        ("R5-layer-split", [*_args(), "--layer-split", "24,36"], {"R5"}, None),
        ("R6-duplicate-flag", [*_args(), "--max-context", "65536"], {"R6"}, None),
    ]


def self_test() -> list[tuple[str, bool, str]]:
    """Run the built-in contract cases: (name, passed, detail) for each."""
    results: list[tuple[str, bool, str]] = []
    for name, args, expected, mount_roots in _self_test_cases():
        found = {violation.rule for violation in check_args(args, name, mount_roots)}
        passed = found == expected
        detail = (
            f"expected {sorted(expected) if expected else 'no violation'}, "
            f"found {sorted(found) if found else 'no violation'}"
        )
        results.append((name, passed, detail))
    for name, args, rule, cite in CITE_CASES:
        messages = [
            violation.message for violation in check_args(args, name) if violation.rule == rule
        ]
        passed = bool(messages) and all(cite in message for message in messages)
        detail = (
            f"the {rule} message cites {cite}"
            if passed
            else f"the {rule} message does not cite {cite}"
        )
        results.append((name, passed, detail))
    return results


def load_args(path: Path) -> list[str]:
    """The engine args of one Strata run config: a JSON object with an "args" list."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    args = raw.get("args") if isinstance(raw, dict) else raw
    if not isinstance(args, list):
        raise ValueError('the config has no "args" list')
    return [str(item) for item in args]


def label_for(path: Path) -> str:
    """The config's name in a message: its path in the repository when it has one."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def report_json(
    reports: list[ConfigReport],
    violations: list[Violation],
    cases: list[tuple[str, bool, str]] | None = None,
) -> dict[str, Any]:
    """The machine-readable verdict."""
    return {
        "schema": SCHEMA,
        "passed": not violations,
        "checked": len(reports),
        "self_test": [
            {"name": name, "passed": passed, "detail": detail}
            for name, passed, detail in cases or []
        ],
        "configs": [
            {
                "path": report.path,
                "source": report.source,
                "arg_count": report.arg_count,
                "kv_tier": report.kv_tier,
                "violations": len(report.violations),
            }
            for report in reports
        ],
        "violations": [violation.as_json() for violation in violations],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate the KV cold tier's settings in a Strata run config.",
    )
    parser.add_argument(
        "configs",
        nargs="*",
        type=Path,
        help='Strata run config JSON files (a JSON object with an "args" list)',
    )
    parser.add_argument(
        "--args",
        dest="arg_sets",
        action="append",
        default=[],
        metavar="ARGS",
        help="engine arguments to check, as one shell-quoted string",
    )
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--self-test", action="store_true", help="run the built-in contract cases")
    args = parser.parse_args(argv)

    reports: list[ConfigReport] = []
    violations: list[Violation] = []
    cases: list[tuple[str, bool, str]] = []

    if args.self_test or not (args.configs or args.arg_sets):
        cases = self_test()
        for name, passed, detail in cases:
            print(f"{'PASS' if passed else 'FAIL'} kv-tier-config: self-test {name}: {detail}")
        if not all(passed for _, passed, _ in cases):
            return 1
        if not args.configs and not args.arg_sets:
            print("PASS kv-tier-config: the built-in contract cases pass")
            return 0

    for path in args.configs:
        label = label_for(path)
        try:
            engine_args = load_args(path)
        except (OSError, ValueError) as error:
            violation = Violation(label, "input", f"the config could not be read: {error}")
            violations.append(violation)
            reports.append(ConfigReport(label, "config", 0, False, (violation,)))
            continue
        found = check_args(engine_args, label)
        violations.extend(found)
        reports.append(
            ConfigReport(
                label, "config", len(engine_args), "--kv-tier" in engine_args, tuple(found)
            )
        )

    for index, raw in enumerate(args.arg_sets, start=1):
        label = f"--args[{index}]" if len(args.arg_sets) > 1 else "--args"
        engine_args = shlex.split(raw)
        found = check_args(engine_args, label)
        violations.extend(found)
        reports.append(
            ConfigReport(label, "args", len(engine_args), "--kv-tier" in engine_args, tuple(found))
        )

    if args.json:
        print(json.dumps(report_json(reports, violations, cases), indent=2))
    elif violations:
        for violation in violations:
            print(violation.line())
    else:
        print(f"PASS kv-tier-config: {len(reports)} config(s) satisfy the KV tier rules")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
