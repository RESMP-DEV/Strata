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

    def test_non_finite_numbers_are_refused(self) -> None:
        control, _treatment = RECEIPT.recorded_pair()
        for field, bad_value in (
            ("metric_value", float("nan")),
            ("dispersion_value", float("inf")),
            ("thermal_gpu_c", float("-inf")),
        ):
            with self.subTest(field=field, bad_value=bad_value):
                broken = dict(control)
                broken[field] = bad_value
                problems = RECEIPT.validate_receipt(broken)
                self.assertTrue(
                    any(field in problem for problem in problems),
                    f"{field}={bad_value!r} was not refused: {problems}",
                )

    def test_negative_or_zero_dispersion_is_refused_and_never_resolvable(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        for bad_value in (0.0, -1.0):
            with self.subTest(dispersion_value=bad_value):
                broken_c = dict(control, dispersion_value=bad_value)
                broken_t = dict(
                    treatment, dispersion_value=bad_value, metric_value=control["metric_value"]
                )
                problems = RECEIPT.validate_receipt(broken_c)
                self.assertTrue(
                    any(
                        "dispersion_value" in problem and repr(bad_value) in problem
                        for problem in problems
                    ),
                    f"dispersion_value={bad_value!r} was not refused: {problems}",
                )
                verdict = RECEIPT.compute_verdict(broken_c, broken_t, "paired")
                self.assertFalse(verdict["ok"])
                self.assertIsNone(verdict["verdict"])

    def test_negative_dispersion_mean_is_refused(self) -> None:
        control, _treatment = RECEIPT.recorded_pair()
        for bad_mean in (-10.0, 0.0):
            with self.subTest(dispersion_mean=bad_mean):
                broken = dict(control)
                broken["dispersion_statistic"] = "coefficient_of_variation"
                broken["dispersion_value"] = 0.03547
                broken["dispersion_mean"] = bad_mean
                problems = RECEIPT.validate_receipt(broken)
                self.assertTrue(
                    any(
                        "dispersion_mean" in problem and repr(bad_mean) in problem
                        for problem in problems
                    ),
                    f"dispersion_mean={bad_mean!r} was not refused: {problems}",
                )

    def test_non_positive_metric_value_is_refused_for_positive_metrics_only(self) -> None:
        control, _treatment = RECEIPT.recorded_pair()
        for metric_name, bad_value in (("decode_ms_tok", 0.0), ("output_tok_s", -5.0)):
            with self.subTest(metric_name=metric_name, bad_value=bad_value):
                broken = dict(control, metric_name=metric_name, metric_value=bad_value)
                problems = RECEIPT.validate_receipt(broken)
                self.assertTrue(
                    any(
                        "metric_value" in problem and repr(bad_value) in problem
                        for problem in problems
                    ),
                    f"{metric_name}={bad_value!r} was not refused: {problems}",
                )
        zero_goodput = dict(
            control, metric_name="goodput", metric_unit="fraction", metric_value=0.0
        )
        self.assertEqual(RECEIPT.validate_receipt(zero_goodput), [])
        neg_nll = dict(
            control, metric_name="mean_nll_delta", metric_unit="nats", metric_value=-0.002
        )
        self.assertEqual(RECEIPT.validate_receipt(neg_nll), [])

    def test_range_dispersion_sd_must_match_sd_from_range_and_recorded_d2(self) -> None:
        control, _treatment = RECEIPT.recorded_pair()
        mismatched_sd = dict(
            control,
            dispersion_statistic="range",
            dispersion_value=0.746,
            dispersion_n=5,
            dispersion_sd=0.01,
        )
        problems = RECEIPT.validate_receipt(mismatched_sd)
        self.assertTrue(
            any("dispersion_sd" in problem and "0.01" in problem for problem in problems),
            f"mismatched dispersion_sd was accepted: {problems}",
        )
        unrecorded_n = dict(
            control,
            dispersion_statistic="range",
            dispersion_value=0.746,
            dispersion_n=4,
            dispersion_sd=0.35,
        )
        problems_n = RECEIPT.validate_receipt(unrecorded_n)
        self.assertTrue(
            any("dispersion_n" in problem and "4" in problem for problem in problems_n),
            f"unrecorded d2 n=4 was accepted: {problems_n}",
        )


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

    def test_workload_and_rig_mismatches_are_refused(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        mismatches = (
            ("prompt_shape", "long-context"),
            ("prompt_tokens", 32768),
            ("completion_tokens", 256),
            ("concurrency", 64),
            ("warmup", 0),
            ("host_pcie_gen", 3),
            ("host_pcie_width", 8),
        )
        for field, other_value in mismatches:
            with self.subTest(field=field):
                diverged = dict(treatment, **{field: other_value})
                result = RECEIPT.verify_pair(control, diverged)
                self.assertFalse(result["ok"], f"{field} mismatch was accepted")
                self.assertTrue(
                    any(field in problem for problem in result["problems"]),
                    f"{field} not named in {result['problems']}",
                )

    def test_a_receipt_paired_with_itself_is_refused(self) -> None:
        control, _treatment = RECEIPT.recorded_pair()
        result = RECEIPT.verify_pair(control, dict(control))
        self.assertFalse(result["ok"])
        self.assertTrue(any("receipt_id" in problem for problem in result["problems"]))

    def test_empty_receipt_id_or_session_id_is_refused(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        for field in ("receipt_id", "session_id"):
            for bad in ("", "   "):
                with self.subTest(field=field, bad=bad):
                    broken = dict(treatment, **{field: bad})
                    result = RECEIPT.verify_pair(control, broken)
                    self.assertFalse(result["ok"])
                    self.assertTrue(any(field in problem for problem in result["problems"]))

    def test_arm_order_length_must_match_arm_rep_counts(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        short_order = ["control", "treatment", "control", "treatment"]
        c_short = dict(control, arm_order=short_order)
        t_short = dict(treatment, arm_order=short_order)
        result = RECEIPT.verify_pair(c_short, t_short)
        self.assertFalse(result["ok"])
        self.assertTrue(any("arm_order" in problem for problem in result["problems"]))

    def test_ill_typed_pairing_inputs_never_raise(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        bad_cases = (
            (dict(control, arm_order=123), treatment, "arm_order"),
            (control, dict(treatment, arm_order=None), "arm_order"),
            (dict(control, arm_order="ct"), dict(treatment, arm_order="ct"), "arm_order"),
            (
                dict(control, arm_order=[["control"]]),
                dict(treatment, arm_order=[["control"]]),
                "arm_order",
            ),
            (dict(control, receipt_id=42), treatment, "receipt_id"),
            (control, dict(treatment, session_id=99), "session_id"),
            (None, treatment, "JSON object"),
        )
        for bad_c, bad_t, expected_token in bad_cases:
            with self.subTest(expected=expected_token):
                result = RECEIPT.verify_pair(bad_c, bad_t)
                self.assertFalse(result["ok"])
                self.assertTrue(
                    any(expected_token in problem for problem in result["problems"]),
                    f"{expected_token!r} missing from {result['problems']}",
                )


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

    def test_standard_error_is_rescaled_to_comparison_reps(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        se_value = 0.32072 / (25**0.5)
        se_control = dict(
            control,
            dispersion_statistic="standard_error",
            dispersion_n=25,
            dispersion_value=se_value,
        )
        se_treatment = dict(
            treatment,
            dispersion_statistic="standard_error",
            dispersion_n=25,
            dispersion_value=se_value,
        )
        verdict = RECEIPT.compute_verdict(se_control, se_treatment, "paired")
        self.assertFalse(verdict["ok"])
        self.assertEqual(verdict["verdict"], "not resolvable at 3 reps")
        self.assertAlmostEqual(verdict["bar"], 0.37034, places=5)

    def test_unpaired_bar_uses_welch_form_for_unequal_sd_arms(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        # Corpus two-lane vs fast-card SDs from evidence/measurement-validity-2026-12-10.json:579
        c_arm = dict(
            control,
            metric_name="tok_s_total",
            metric_unit="tok/s",
            metric_value=98.4,
            dispersion_value=3.4904,
            dispersion_n=3,
        )
        t_arm = dict(
            treatment,
            metric_name="tok_s_total",
            metric_unit="tok/s",
            metric_value=94.4,
            dispersion_value=3.3485,
            dispersion_n=3,
        )
        verdict = RECEIPT.compute_verdict(c_arm, t_arm, "unpaired")
        self.assertFalse(verdict["ok"])
        self.assertAlmostEqual(verdict["bar"], 5.58514, places=4)

    def test_unknown_method_is_refused_by_compute_verdict(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        verdict = RECEIPT.compute_verdict(control, treatment, "typo")
        self.assertFalse(verdict["ok"])
        self.assertIsNone(verdict["verdict"])
        self.assertTrue(
            any("method" in problem and "typo" in problem for problem in verdict["problems"]),
            f"unknown method was not properly named in {verdict['problems']}",
        )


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

    def test_the_verdict_command_refuses_an_unknown_method(self) -> None:
        control, treatment = RECEIPT.recorded_pair()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            control_path = root / "control.json"
            treatment_path = root / "treatment.json"
            control_path.write_text(json.dumps(control), encoding="utf-8")
            treatment_path.write_text(json.dumps(treatment), encoding="utf-8")
            completed = self._run(
                "verdict",
                "--control",
                str(control_path),
                "--treatment",
                str(treatment_path),
                "--method",
                "typo",
            )
        self.assertNotEqual(completed.returncode, 0)


if __name__ == "__main__":
    unittest.main()
