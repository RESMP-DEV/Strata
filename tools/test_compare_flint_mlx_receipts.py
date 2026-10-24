#!/usr/bin/env python3
"""Tests for the paired MLX Flint receipt comparison."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover - depends on the host
    np = None

TOOLS = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "compare_flint_mlx_receipts", TOOLS / "compare_flint_mlx_receipts.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _receipt(model: str, nll: list[float], top1: list[float]) -> dict:
    return {
        "model": model,
        "per_window_nll": nll,
        "per_window_top1": top1,
        "model_parameter_bytes_after": 100,
        "tokens_sha256": "abc",
    }


class CompareFlintMlxReceiptsTest(unittest.TestCase):
    def test_summarize_computes_mean_and_perplexity(self) -> None:
        summary = MODULE.summarize(_receipt("m", [1.0, 2.0], [0.5, 0.25]))
        self.assertEqual(summary["windows"], 2)
        self.assertEqual(summary["mean_nll_nats"], 1.5)
        self.assertAlmostEqual(summary["perplexity"], 4.4816890703380645)
        self.assertEqual(summary["top1_accuracy"], 0.375)

    def test_load_receipt_rejects_missing_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps({"model": "m"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lacks per_window_nll"):
                MODULE.load_receipt(path)

    def test_load_receipt_rejects_mismatched_window_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(
                json.dumps({"per_window_nll": [1.0, 2.0], "per_window_top1": [0.5]}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "window counts differ"):
                MODULE.load_receipt(path)

    @unittest.skipIf(np is None, "numpy is required for the paired bootstrap")
    def test_paired_bootstrap_reports_delta_and_interval(self) -> None:
        result = MODULE.paired_bootstrap([1.0, 1.0, 1.0], [1.5, 1.5, 1.5], 1000, 7)
        self.assertAlmostEqual(result["mean_delta_nats"], 0.5)
        self.assertEqual(result["delta_nats_ci95"], [0.5, 0.5])
        self.assertTrue(result["delta_significant_at_95"])

    @unittest.skipIf(np is None, "numpy is required for the paired bootstrap")
    def test_paired_bootstrap_marks_zero_delta_as_insignificant(self) -> None:
        result = MODULE.paired_bootstrap([1.0, 2.0], [1.0, 2.0], 1000, 7)
        self.assertEqual(result["mean_delta_nats"], 0.0)
        self.assertFalse(result["delta_significant_at_95"])

    @unittest.skipIf(np is None, "numpy is required for the paired bootstrap")
    def test_paired_bootstrap_rejects_shape_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "different window counts"):
            MODULE.paired_bootstrap([1.0], [1.0, 2.0], 100, 7)

    @unittest.skipIf(np is None, "numpy is required for the paired bootstrap")
    def test_compare_detects_shared_token_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.json"
            cand = Path(tmp) / "cand.json"
            base.write_text(json.dumps(_receipt("b", [1.0, 1.1], [0.5, 0.6])), encoding="utf-8")
            cand.write_text(json.dumps(_receipt("c", [1.2, 1.3], [0.5, 0.6])), encoding="utf-8")
            result = MODULE.compare(base, cand, 500, 11)
            self.assertTrue(result["inputs"]["same_token_file"])
            self.assertAlmostEqual(result["paired"]["mean_delta_nats"], 0.2)
            self.assertEqual(result["candidate"]["windows"], 2)


if __name__ == "__main__":
    unittest.main()
