#!/usr/bin/env python3
"""Host-safe tests for the measurement receipt validator and its pair checker."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "measurement_receipt", TOOLS / "measurement_receipt.py"
)
assert SPEC is not None and SPEC.loader is not None
RECEIPT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RECEIPT)

SCRIPT = TOOLS / "measurement_receipt.py"


class SchemaTest(unittest.TestCase):
    """The receipt schema: complete or refused, with every problem named."""

    def test_a_complete_receipt_has_no_problem(self) -> None:
        control, _treatment = RECEIPT.recorded_pair()
        self.assertEqual(RECEIPT.validate_receipt(control), [])

    def test_every_missing_field_is_named(self) -> None:
        control, _treatment = RECEIPT.recorded_pair()
        removed = ("engine_sha256", "clock_pstate", "non_claims")
        incomplete = {key: value for key, value in control.items() if key not in removed}
        problems = RECEIPT.validate_receipt(incomplete)
        self.assertEqual(len(problems), len(removed))
        for field in removed:
            self.assertTrue(
                any(field in problem for problem in problems),
                f"{field} is not named in {problems}",
            )

    def test_every_ill_typed_field_is_named(self) -> None:
        control, _treatment = RECEIPT.recorded_pair()
        ill_typed = dict(control)
        ill_typed["reps"] = "three"
        ill_typed["thermal_gpu_c"] = "warm"
        problems = RECEIPT.validate_receipt(ill_typed)
        self.assertEqual(len(problems), 2)
        for field in ("reps", "thermal_gpu_c"):
            self.assertTrue(
                any(field in problem for problem in problems),
                f"{field} is not named in {problems}",
            )

    def test_a_range_without_a_derived_standard_deviation_is_refused(self) -> None:
        control, _treatment = RECEIPT.recorded_pair()
        ranged = dict(control)
        ranged["dispersion_statistic"] = "range"
        ranged["dispersion_value"] = 0.746
        problems = RECEIPT.validate_receipt(ranged)
        self.assertTrue(
            any("range" in problem for problem in problems),
            f"a range without a derived standard deviation was accepted: {problems}",
        )

    def test_a_range_labelled_as_a_noise_band_is_refused(self) -> None:
        control, _treatment = RECEIPT.recorded_pair()
        banded = dict(control)
        banded["dispersion_statistic"] = "range"
        banded["dispersion_value"] = 0.746
        banded["dispersion_sd"] = 0.32072
        banded["noise_band"] = 0.746
        banded["noise_band_source"] = "range"
        problems = RECEIPT.validate_receipt(banded)
        self.assertTrue(
            any("noise band" in problem for problem in problems),
            f"a range accepted as a noise band: {problems}",
        )

    def test_the_recorded_sd_values_reproduce_from_the_recorded_ranges(self) -> None:
        self.assertAlmostEqual(RECEIPT.sd_from_range(0.746, 5), 0.32072, places=5)
        self.assertAlmostEqual(RECEIPT.sd_from_range(0.746, 3), 0.44064, places=5)

    def test_an_unrecorded_d2_constant_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            RECEIPT.sd_from_range(0.746, 4)


class PairTest(unittest.TestCase):
    """The paired-run rule."""

    def test_a_valid_pair_verifies(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        result = RECEIPT.verify_pair(control, treatment)
        self.assertTrue(result["ok"], result["problems"])
        self.assertEqual(result["control_id"], "kv-arms-control-2026-12-10")

    def test_a_mismatched_digest_is_refused_with_both_values(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        mismatched = dict(treatment)
        mismatched["engine_sha256"] = "0" * 64
        result = RECEIPT.verify_pair(control, mismatched)
        self.assertFalse(result["ok"])
        self.assertTrue(any("engine_sha256" in problem for problem in result["problems"]))

    def test_a_mismatched_clock_is_refused(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        mismatched = dict(treatment)
        mismatched["clock_sm_mhz"] = 2100
        result = RECEIPT.verify_pair(control, mismatched)
        self.assertFalse(result["ok"])
        self.assertTrue(any("clock_sm_mhz" in problem for problem in result["problems"]))

    def test_a_missing_control_receipt_id_is_refused(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        orphaned = dict(treatment)
        orphaned["control_receipt_id"] = "another-control"
        result = RECEIPT.verify_pair(control, orphaned)
        self.assertFalse(result["ok"])
        self.assertTrue(any("control_receipt_id" in problem for problem in result["problems"]))

    def test_a_non_alternating_arm_order_is_refused(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        ordered_control = dict(control)
        ordered_control["arm_order"] = ["control", "control"]
        ordered_treatment = dict(treatment)
        ordered_treatment["arm_order"] = ["control", "control"]
        result = RECEIPT.verify_pair(ordered_control, ordered_treatment)
        self.assertFalse(result["ok"])
        self.assertTrue(any("alternate" in problem for problem in result["problems"]))

    def test_a_different_session_is_refused(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        elsewhere = dict(treatment)
        elsewhere["session_id"] = "another-session"
        result = RECEIPT.verify_pair(control, elsewhere)
        self.assertFalse(result["ok"])
        self.assertTrue(any("session_id" in problem for problem in result["problems"]))


class VerdictTest(unittest.TestCase):
    """The dispersion rule and the resolvability verdict."""

    def test_the_recorded_delta_is_not_resolvable_at_three_reps(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        verdict = RECEIPT.compute_verdict(control, treatment, "paired")
        self.assertFalse(verdict["ok"])
        self.assertEqual(verdict["verdict"], "not resolvable at 3 reps")

    def test_the_recorded_delta_is_0_266_ms_per_token(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        verdict = RECEIPT.compute_verdict(control, treatment, "paired")
        self.assertAlmostEqual(abs(verdict["delta"]), 0.266, places=6)

    def test_the_paired_bar_reproduces_the_recorded_two_se(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        verdict = RECEIPT.compute_verdict(control, treatment, "paired")
        self.assertAlmostEqual(verdict["bar"], 0.37034, places=5)

    def test_the_unpaired_bar_reproduces_the_recorded_two_se(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        verdict = RECEIPT.compute_verdict(control, treatment, "unpaired")
        # The corpus records 2 SE 0.52374 unpaired; the last recorded digit
        # differs because the recorded SD 0.32072 is itself rounded.
        self.assertAlmostEqual(verdict["bar"], 0.52374, places=4)

    def test_a_delta_above_the_bar_is_resolvable(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        louder = dict(treatment)
        louder["metric_value"] = 8.0
        verdict = RECEIPT.compute_verdict(control, louder, "paired")
        self.assertTrue(verdict["ok"], verdict["verdict"])
        self.assertEqual(verdict["verdict"], "resolvable at 3 reps")

    def test_an_unpaired_pair_is_refused_by_the_verdict(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        mismatched = dict(treatment)
        mismatched["engine_sha256"] = "0" * 64
        verdict = RECEIPT.compute_verdict(control, mismatched, "paired")
        self.assertFalse(verdict["ok"])
        self.assertIsNone(verdict["verdict"])


class DigestTest(unittest.TestCase):
    """The digest of a file comes from the repository's one hashing implementation."""

    def test_the_digest_comes_from_the_optimizer_gate_hasher(self) -> None:
        gate = RECEIPT._optimizer_gate()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "artifact.bin"
            path.write_bytes(b"strata measurement artifact\n")
            self.assertEqual(RECEIPT.file_digest(path), gate._sha256(path))
            self.assertEqual(
                RECEIPT.file_digest(path),
                hashlib.sha256(b"strata measurement artifact\n").hexdigest(),
            )

    def test_the_optimizer_gate_hasher_is_the_one_called(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "artifact.bin"
            path.write_bytes(b"strata measurement artifact\n")
            original = RECEIPT._GATE._sha256
            calls: list[Path] = []

            def spy(target: Path) -> str:
                calls.append(target)
                return original(target)

            RECEIPT._GATE._sha256 = spy
            try:
                RECEIPT.file_digest(path)
            finally:
                RECEIPT._GATE._sha256 = original
        self.assertEqual(calls, [path])


class CommandLineTest(unittest.TestCase):
    """The command line refuses what the library refuses."""

    def _run(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *arguments],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_validate_accepts_a_complete_receipt(self) -> None:
        control, _treatment = RECEIPT.recorded_pair()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "control.json"
            path.write_text(json.dumps(control), encoding="utf-8")
            completed = self._run("validate", "--receipt", str(path))
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_validate_names_every_missing_field(self) -> None:
        control, _treatment = RECEIPT.recorded_pair()
        removed = ("engine_sha256", "clock_pstate", "non_claims")
        incomplete = {key: value for key, value in control.items() if key not in removed}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "incomplete.json"
            path.write_text(json.dumps(incomplete), encoding="utf-8")
            completed = self._run("validate", "--receipt", str(path))
        self.assertNotEqual(completed.returncode, 0)
        for field in removed:
            self.assertIn(field, completed.stdout)

    def test_the_verdict_command_prints_the_not_resolvable_line(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            control_path = root / "control.json"
            treatment_path = root / "treatment.json"
            control_path.write_text(json.dumps(control), encoding="utf-8")
            treatment_path.write_text(json.dumps(treatment), encoding="utf-8")
            completed = self._run(
                "verdict", "--control", str(control_path), "--treatment", str(treatment_path)
            )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("not resolvable at 3 reps", completed.stdout)


if __name__ == "__main__":
    unittest.main()
