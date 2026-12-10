#!/usr/bin/env python3
"""Colocated tests for the measurement receipt gate: every rule must fail loudly."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_measurement_receipt as cmr  # noqa: E402

SCRIPT = SCRIPTS / "check_measurement_receipt.py"


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


class SelfTestTest(unittest.TestCase):
    def test_the_built_in_cases_pass(self) -> None:
        completed = _run("--self-test")
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_every_case_is_reported(self) -> None:
        cases = cmr._cases()
        self.assertTrue(cases)
        for name, passed, _detail in cases:
            with self.subTest(case=name):
                self.assertTrue(passed, f"{name} failed: {_detail}")


class ReceiptModeTest(unittest.TestCase):
    def test_a_complete_receipt_is_accepted(self) -> None:
        control, _treatment = cmr.recorded_pair()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "control.json"
            path.write_text(json.dumps(control), encoding="utf-8")
            completed = _run("--receipt", str(path))
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_an_incomplete_receipt_is_refused_and_names_the_field(self) -> None:
        control, _treatment = cmr.recorded_pair()
        incomplete = dict(control)
        del incomplete["engine_sha256"]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "incomplete.json"
            path.write_text(json.dumps(incomplete), encoding="utf-8")
            completed = _run("--receipt", str(path))
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("engine_sha256", completed.stdout)


class SweepTest(unittest.TestCase):
    def test_the_sweep_leaves_a_legacy_receipt_untouched(self) -> None:
        checked, failures = cmr._sweep()
        self.assertEqual(failures, [])
        for entry in checked:
            with self.subTest(path=entry["path"]):
                self.assertEqual(entry["problems"], [])

    def test_the_sweep_does_not_judge_a_legacy_receipt(self) -> None:
        legacy = cmr.ROOT / "evidence" / "measurement-validity-2026-12-10.json"
        document = json.loads(legacy.read_text(encoding="utf-8"))
        self.assertNotEqual(document.get("schema"), cmr.SCHEMA)
        checked, _failures = cmr._sweep()
        self.assertNotIn(legacy.name, [entry["path"] for entry in checked])

    def test_the_sweep_exits_zero_over_the_tracked_receipts(self) -> None:
        completed = _run()
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == "__main__":
    unittest.main()
