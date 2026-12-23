#!/usr/bin/env python3
"""Build and run the disaggregated KV coordinator's host-safe contract checks.

Every test the CMakeLists registers for the KV tier is named here, in the build
list and in the ctest filter: a test that is registered but not named is never
built and never run, so the gate would pass without it. `kv_coordinator_wait_test`
was the one that was missing: CMakeLists.txt:301 registers it and CMakeLists.txt:303
adds it to ctest, but this script named neither, so the bounded-wait contract was
never checked. The filter is the list of these tests, not a prefix: a filter that
matches more than the list would let an unrelated test stand in for a missing one.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "kv-coordinator-check"


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=ROOT, check=False, text=True)


def main() -> int:
    cmake = shutil.which("cmake")
    if cmake is None:
        print("FAIL kv-coordinator: cmake is required")
        return 1
    generator = ["-G", "Ninja"] if shutil.which("ninja") is not None else []
    commands = (
        [
            cmake,
            "-S",
            str(ROOT / "engine"),
            "-B",
            str(BUILD),
            *generator,
            "-DSTRATA_BUILD_TESTS=ON",
        ],
        [
            cmake,
            "--build",
            str(BUILD),
            "--target",
            "kv_coordinator_test",
            "kv_coordinator_wait_test",
            "kv_tier_session_test",
            "kv_file_store_test",
            "kv_tier_graph_test",
            "kv_read_batch_test",
            "kv_tier_hooks_test",
            "kv_mooncake_store_test",
            "kv_placement_test",
            "kv_failure_injection_test",
        ],
        [
            "ctest",
            "--test-dir",
            str(BUILD),
            "-R",
            "^(kv_coordinator_test|kv_coordinator_wait_test|kv_tier_session_test|kv_file_store_test|kv_tier_graph_test"
            "|kv_read_batch_test|kv_tier_hooks_test|kv_mooncake_store_test"
            "|kv_placement_test|kv_failure_injection_test)$",
            "--output-on-failure",
        ],
    )
    for command in commands:
        completed = run(command)
        print(
            f"{'PASS' if completed.returncode == 0 else 'FAIL'} kv-coordinator: {' '.join(command)}"
        )
        if completed.returncode != 0:
            return completed.returncode
    return 0


def quick_commands() -> tuple[str, ...]:
    return (
        "cmake --build build/kv-coordinator-check --target kv_coordinator_test"
        " kv_tier_session_test kv_file_store_test kv_tier_graph_test kv_read_batch_test"
        " kv_tier_hooks_test kv_mooncake_store_test kv_placement_test kv_failure_injection_test",
        "python3 scripts/check_kv_coordinator.py",
    )


if __name__ == "__main__":
    raise SystemExit(main())
