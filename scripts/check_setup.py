#!/usr/bin/env python3
"""Run the deterministic setup regressions used by the common quality gate."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELECTED_SETUP_TESTS = (
    "test_setup_amd.py",
    "test_setup_configs.py",
    "test_setup_hotfix_tag.py",
    "test_setup_rope.py",
    "test_setup_sycl.py",
    "test_standard_imatrix.py",
    "test_exact_copy_recipe.py",
    "test_strix_watch.py",
)
#: Deferred during v0.2.38 reconciliation (recorded in docs/architecture.md):
#: - test_setup_config.py: invokes metal/setup_mac.py inside a synthetic temp repo on macOS.
#: - test_setup_deterministic_iq.py, test_setup_exact_copy.py, test_setup_token_imatrix.py:
#:   optional llama.cpp research patches remain in ff52ede3c:setup.py until ported to
#:   terminal/setup.py.


def _test_dir_for(module: str) -> str:
    if (ROOT / "terminal" / "tools" / module).exists():
        return "terminal/tools"
    return "tools"


def run_setup_modules() -> list[tuple[str, int]]:
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    terminal_dir = str(ROOT / "terminal")
    env["PYTHONPATH"] = f"{terminal_dir}:{existing_pp}" if existing_pp else terminal_dir
    results: list[tuple[str, int]] = []
    for module in SELECTED_SETUP_TESTS:
        start_dir = _test_dir_for(module)
        command = [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            start_dir,
            "-p",
            module,
            "-q",
        ]
        completed = subprocess.run(command, cwd=ROOT, env=env, check=False, text=True)
        results.append((module, completed.returncode))
    return results


def main() -> int:
    results = run_setup_modules()
    for module, code in results:
        print(f"{'PASS' if code == 0 else 'FAIL'} {module}: exit {code}")
    return 0 if all(code == 0 for _, code in results) else 1


def quick_commands() -> tuple[str, ...]:
    """Commands contributors can copy for this focused setup domain."""
    return (
        *(f"python3 tools/{module}" for module in SELECTED_SETUP_TESTS),
        "python3 scripts/check_setup.py",
    )


if __name__ == "__main__":
    raise SystemExit(main())
