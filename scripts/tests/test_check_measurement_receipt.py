#!/usr/bin/env python3
"""Colocated tests for the measurement receipt gate: every rule must fail loudly."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_negative_dispersion_and_non_finite_metric_are_refused_by_cli(self) -> None:
        control, _treatment = cmr.recorded_pair()
        bad = dict(control, dispersion_value=-1.0, metric_value=0.0)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.json"
            path.write_text(json.dumps(bad), encoding="utf-8")
            completed = _run("--receipt", str(path))
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("dispersion_value", completed.stdout)
        self.assertIn("metric_value", completed.stdout)

    def test_pair_and_verdict_rules_are_enforced_by_gate_helpers(self) -> None:
        control, treatment = cmr.recorded_pair()
        mismatched = dict(treatment, concurrency=64, host_pcie_gen=3)
        pair = cmr.verify_pair(control, mismatched)
        self.assertFalse(pair["ok"])
        self.assertTrue(any("concurrency" in p for p in pair["problems"]))
        self.assertTrue(any("host_pcie_gen" in p for p in pair["problems"]))

        se_value = 0.32072 / (25**0.5)
        se_c = dict(
            control,
            dispersion_statistic="standard_error",
            dispersion_n=25,
            dispersion_value=se_value,
        )
        se_t = dict(
            treatment,
            dispersion_statistic="standard_error",
            dispersion_n=25,
            dispersion_value=se_value,
        )
        verdict = cmr.compute_verdict(se_c, se_t, "paired")
        self.assertFalse(verdict["ok"])
        self.assertAlmostEqual(verdict["bar"], 0.37034, places=5)

        unknown = cmr.compute_verdict(control, treatment, "typo")
        self.assertFalse(unknown["ok"])
        self.assertIsNone(unknown["verdict"])
        self.assertTrue(any("method" in p and "typo" in p for p in unknown["problems"]))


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

    def test_the_sweep_checks_v1_receipts_and_skips_legacy_in_temp_dir(self) -> None:
        control, _treatment = cmr.recorded_pair()
        invalid = dict(control)
        del invalid["engine_sha256"]
        invalid["dispersion_value"] = -1.0
        legacy = {
            "schema": "strata/evidence/v1",
            "recorded_at": "2026-12-10T10:46:39Z",
            "note": "legacy receipt without v1 measurement schema",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "valid.json").write_text(json.dumps(control), encoding="utf-8")
            (root / "invalid.json").write_text(json.dumps(invalid), encoding="utf-8")
            (root / "legacy.json").write_text(json.dumps(legacy), encoding="utf-8")
            with mock.patch.object(cmr, "EVIDENCE", root):
                checked, failures = cmr._sweep()
        checked_by_name = {entry["path"]: entry for entry in checked}
        self.assertEqual(set(checked_by_name), {"valid.json", "invalid.json"})
        self.assertNotIn("legacy.json", checked_by_name)
        self.assertEqual(checked_by_name["valid.json"]["problems"], [])
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["path"], "invalid.json")
        failure_text = " ".join(failures[0]["problems"])
        self.assertIn("engine_sha256", failure_text)
        self.assertIn("dispersion_value", failure_text)


if __name__ == "__main__":
    unittest.main()
