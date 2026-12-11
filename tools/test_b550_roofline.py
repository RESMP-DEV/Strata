#!/usr/bin/env python3
"""Unit and CLI tests for tools/b550_roofline.py."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
FIXTURE_PATH = TOOLS / "fixtures" / "b550_roofline_2026-12-11.json"
SCRIPT = TOOLS / "b550_roofline.py"

SPEC = importlib.util.spec_from_file_location("b550_roofline", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
ROOFLINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ROOFLINE)


def _load_fixture() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _by_name(items: list[dict[str, Any]], name: str) -> dict[str, Any]:
    for item in items:
        if item["name"] == name:
            return item
    raise KeyError(name)


def _run_cli(input_path: Path, *, as_json: bool = False) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(SCRIPT), "estimate", "--input", str(input_path)]
    if as_json:
        cmd.append("--json")
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


class RooflineEstimatorTest(unittest.TestCase):
    """Tests for prefill_link, decode_floor, clock_fit, contention, serial_lane, and CLI."""

    def setUp(self) -> None:
        self.fixture = _load_fixture()

    def test_a_prefill_link_values(self) -> None:
        h2d = self.fixture["hardware"]["h2d_GBps"]
        prefill = self.fixture["prefill_points"]

        # The receive figures are one-second dmon means over the card's busy seconds; bytes per
        # token is that mean over the measured prefill rate, so the link rate is host-to-device
        # bandwidth over bytes per token.
        a_pt = _by_name(prefill, "A-alone-boost-pre-a")
        a_res = ROOFLINE.prefill_link(a_pt, h2d["A"])
        self.assertAlmostEqual(a_res["link_rate_tok_s"], 1583.57, places=2)
        self.assertAlmostEqual(a_res["link_ratio"], 0.99500, places=5)
        self.assertAlmostEqual(
            a_res["link_rate_tok_s"],
            h2d["A"] * 1000.0 / (a_pt["pcie_rx_MB_s_busy"] / a_pt["prefill_tok_s"]),
            places=6,
        )

        b_pt = _by_name(prefill, "B-alone-boost-pre-a")
        b_res = ROOFLINE.prefill_link(b_pt, h2d["B"])
        self.assertAlmostEqual(b_res["link_rate_tok_s"], 9590.65, places=2)
        self.assertAlmostEqual(b_res["link_ratio"], 0.54138, places=5)

        # The chipset card's prefill does not follow the SM clock: 1005 MHz to boost stays on the
        # link rate.
        self.assertAlmostEqual(
            ROOFLINE.prefill_link(_by_name(prefill, "A-both-f1005-pre"), h2d["A"])["link_ratio"],
            0.98509,
            places=5,
        )

    def test_b_decode_floor_values(self) -> None:
        # Exact arithmetic from the recorded geometry at a 518-token context:
        # experts 40*8*1966822 = 629,383,040; dense.bin 2,340,326,912; GDN state 131,727,360;
        # KV 518 cells * 576 B * 10 QSA layers = 2,983,680;
        # indexer (518 // 4 + 1) pooled keys * 512 B * 10 layers = 665,600; total 3,105,086,592 B.
        geom = self.fixture["geometry"]
        vram = self.fixture["hardware"]["vram_triad_GBps"]
        # The cell's measured hit rate is 0.992; the exact-arithmetic check below uses every routed
        # expert in VRAM.
        a_dec = dict(_by_name(self.fixture["decode_points"], "A-alone-boost-dec-a"), hit_rate=1.0)

        res = ROOFLINE.decode_floor(a_dec, geom, vram)
        self.assertEqual(a_dec["context_tokens"], 518)
        self.assertEqual(res["bytes_per_token"], 3105086592.0)
        self.assertAlmostEqual(res["floor_ms"], 3.50343, places=5)
        self.assertAlmostEqual(res["achieved_fraction"], 3.50343 / a_dec["decode_ms_tok"], places=4)

        # Beyond the selection window KV stops growing but the indexer keeps scanning the context.
        long_dec = dict(a_dec, context_tokens=4102)
        long_res = ROOFLINE.decode_floor(long_dec, geom, vram)
        self.assertEqual(long_res["context_cells"], 2051.0)
        self.assertEqual(
            long_res["bytes_per_token"] - res["bytes_per_token"],
            (2051 - 518) * 576 * 10 + (4102 // 4 - 518 // 4) * 512 * 10,
        )

        # The expert term follows the hit rate and the PCIe share; the rest does not.
        half = dict(a_dec, hit_rate=0.5)
        self.assertEqual(
            ROOFLINE.decode_floor(half, geom, vram)["bytes_per_token"],
            res["bytes_per_token"] - 629383040 / 2,
        )

    def test_c_clock_fit_card_a_and_b(self) -> None:
        decode = self.fixture["decode_points"]

        a_alone = ROOFLINE.clock_fit(
            [_by_name(decode, f"A-alone-f{clk}-dec") for clk in (1005, 1425, 1905)],
            ref_clock_mhz=1905,
        )
        self.assertAlmostEqual(a_alone["a_ms"], 5.9269, places=4)
        self.assertAlmostEqual(a_alone["b_ms_mhz"], 6278.2, places=1)
        self.assertAlmostEqual(a_alone["compute_share"], 0.3573, places=4)

        b_alone = ROOFLINE.clock_fit(
            [_by_name(decode, f"B-alone-f{clk}-dec") for clk in (1005, 1425, 1905)],
            ref_clock_mhz=1905,
        )
        self.assertAlmostEqual(b_alone["a_ms"], 5.5811, places=4)
        self.assertAlmostEqual(b_alone["b_ms_mhz"], 6232.9, places=1)
        self.assertAlmostEqual(b_alone["compute_share"], 0.3696, places=4)

        a_pts = [
            _by_name(decode, "A-both-f1005-dec"),
            _by_name(decode, "A-both-f1425-dec"),
            _by_name(decode, "A-both-f1905-dec"),
            _by_name(decode, "A-both-f1905-dec-repeat"),
        ]
        a_fit = ROOFLINE.clock_fit(a_pts, ref_clock_mhz=1905)
        self.assertAlmostEqual(a_fit["a_ms"], 9.5286, places=4)
        self.assertAlmostEqual(a_fit["b_ms_mhz"], 12386.2, places=1)
        self.assertAlmostEqual(a_fit["compute_share"], 0.4056, places=4)
        self.assertEqual(len(a_fit["residuals"]), 4)

        b_pts = [
            _by_name(decode, "B-both-f1005-dec"),
            _by_name(decode, "B-both-f1425-dec"),
            _by_name(decode, "B-both-f1905-dec"),
            _by_name(decode, "B-both-f1905-dec-repeat"),
        ]
        b_fit = ROOFLINE.clock_fit(b_pts, ref_clock_mhz=1905)
        self.assertAlmostEqual(b_fit["a_ms"], 11.3839, places=4)
        self.assertAlmostEqual(b_fit["b_ms_mhz"], 11927.8, places=1)
        self.assertAlmostEqual(b_fit["compute_share"], 0.3548, places=4)
        self.assertEqual(len(b_fit["residuals"]), 4)

    def test_d_synthetic_clock_fit_recovery(self) -> None:
        true_a = 7.25
        true_b = 14500.0
        clocks = [900, 1200, 1500, 1800, 2100]
        synth = [
            {
                "name": f"synth-{clk}",
                "sm_clock_mhz": clk,
                "decode_ms_tok": true_a + true_b / clk,
            }
            for clk in clocks
        ]
        # Null clock points must be excluded from the fit.
        synth.append({"name": "synth-boost", "sm_clock_mhz": None, "decode_ms_tok": 999.0})

        fit = ROOFLINE.clock_fit(synth, ref_clock_mhz=1800)
        self.assertEqual(fit["n_points"], len(clocks))
        self.assertAlmostEqual(fit["a_ms"], true_a, delta=1e-9)
        self.assertAlmostEqual(fit["b_ms_mhz"], true_b, delta=1e-9)
        for res in fit["residuals"]:
            self.assertAlmostEqual(res["residual_ms"], 0.0, delta=1e-9)
        self.assertAlmostEqual(
            ROOFLINE.predict_clock_ms(fit, 1500),
            true_a + true_b / 1500.0,
            delta=1e-9,
        )

    def test_e_contention_ratio(self) -> None:
        decode = self.fixture["decode_points"]
        a_idle = _by_name(decode, "A-alone2-boost-dec")
        a_busy = _by_name(decode, "A-both-boost-dec")
        res = ROOFLINE.contention(a_idle, a_busy)
        self.assertAlmostEqual(res["ratio"], 1.7685, places=4)

        # With lane B's host thread moved off the shared core the same pair is level.
        moved = ROOFLINE.contention(a_idle, _by_name(decode, "A-bothBhostmoved-boost-dec"))
        self.assertAlmostEqual(moved["ratio"], 1.0143, places=4)

        # A locked clock or a different host-thread placement is not a comparable pair.
        with self.assertRaises(ROOFLINE.RooflineError):
            ROOFLINE.contention(a_idle, _by_name(decode, "A-both-f1905-dec"))
        with self.assertRaises(ROOFLINE.RooflineError):
            ROOFLINE.contention(a_idle, _by_name(decode, "B-both-boost-dec"))

    def test_f_fixture_validates_and_cli_succeeds(self) -> None:
        validated = ROOFLINE.validate_input(self.fixture)
        self.assertEqual(len(validated["prefill_points"]), 21)
        self.assertEqual(len(validated["decode_points"]), 42)
        self.assertEqual(len(validated["concurrency_points"]), 4)

        text_proc = _run_cli(FIXTURE_PATH, as_json=False)
        self.assertEqual(text_proc.returncode, 0, text_proc.stderr)
        self.assertIn("1. prefill_link:", text_proc.stdout)
        self.assertIn("1583.57", text_proc.stdout)

        json_proc = _run_cli(FIXTURE_PATH, as_json=True)
        self.assertEqual(json_proc.returncode, 0, json_proc.stderr)
        payload = json.loads(json_proc.stdout)
        self.assertEqual(len(payload["prefill_link"]), 21)
        self.assertEqual(len(payload["decode_floor"]), 42)
        # (card, other lane): A and B, each alone and with both lanes busy.
        self.assertEqual(len(payload["clock_fit"]), 4)
        # The launch placement, the runtime isolation and the systemd CPU partition each contribute
        # idle/busy pairs for both cards.
        self.assertEqual(len(payload["contention"]), 45)
        self.assertEqual(len(payload["serial_lane"]), 12)
        fits = {(f["card"], f["other_lane"]): f for f in payload["clock_fit"]}
        self.assertAlmostEqual(fits[("A", "idle")]["a_ms"], 5.9269, places=4)

    def test_g_validation_failures_raise_and_exit_nonzero(self) -> None:
        cases: list[tuple[str, Any]] = []

        unknown_top = copy.deepcopy(self.fixture)
        unknown_top["unexpected_field"] = 123
        cases.append(("unknown top key", unknown_top))

        unknown_pt = copy.deepcopy(self.fixture)
        unknown_pt["decode_points"][0]["extra_metric"] = 1.0
        cases.append(("unknown point key", unknown_pt))

        negative_num = copy.deepcopy(self.fixture)
        negative_num["decode_points"][0]["decode_ms_tok"] = -1.0
        cases.append(("negative decode_ms_tok", negative_num))

        non_numeric = copy.deepcopy(self.fixture)
        non_numeric["hardware"]["vram_triad_GBps"] = "fast"
        cases.append(("non-numeric value", non_numeric))

        bool_numeric = copy.deepcopy(self.fixture)
        bool_numeric["geometry"]["layers"] = True
        cases.append(("boolean treated as numeric", bool_numeric))

        missing_key = copy.deepcopy(self.fixture)
        del missing_key["geometry"]["kv_context_cap"]
        cases.append(("missing required key", missing_key))

        bad_pcie = copy.deepcopy(self.fixture)
        bad_pcie["prefill_points"][0]["pcie_MB_per_prefill_token"] = 2.500
        cases.append(("inconsistent pcie_MB_per_prefill_token", bad_pcie))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for idx, (label, doc) in enumerate(cases):
                with self.subTest(case=label):
                    with self.assertRaises(ROOFLINE.RooflineError):
                        ROOFLINE.validate_input(doc)
                    bad_path = tmp / f"bad_{idx}.json"
                    bad_path.write_text(json.dumps(doc), encoding="utf-8")
                    proc = _run_cli(bad_path)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertTrue(proc.stderr.strip())

    def test_h_native_dense_bytes_lower_bound_and_cap(self) -> None:
        geom = copy.deepcopy(self.fixture["geometry"])
        vram = self.fixture["hardware"]["vram_triad_GBps"]
        a_dec = _by_name(self.fixture["decode_points"], "A-alone-boost-dec-a")

        null_res = ROOFLINE.decode_floor(a_dec, geom, vram)
        self.assertTrue(null_res["lower_bound"])

        geom_with_native = copy.deepcopy(geom)
        geom_with_native["native_dense_bytes"] = 1000
        exact_res = ROOFLINE.decode_floor(a_dec, geom_with_native, vram)
        self.assertFalse(exact_res["lower_bound"])
        self.assertEqual(exact_res["bytes_per_token"], null_res["bytes_per_token"] + 1000)

        long_pt = copy.deepcopy(a_dec)
        long_pt["context_tokens"] = 8192
        capped_res = ROOFLINE.decode_floor(long_pt, geom, vram)
        self.assertEqual(capped_res["context_cells"], geom["kv_context_cap"])

    def test_serial_lane_and_clock_fit_minimum(self) -> None:
        res = ROOFLINE.serial_lane(8.9, self.fixture["concurrency_points"])
        self.assertAlmostEqual(res["serial_ceiling_tok_s"], 1000.0 / 8.9, places=6)
        self.assertEqual(len(res["concurrency_points"]), 4)
        for row in res["concurrency_points"]:
            self.assertAlmostEqual(row["serial_ceiling_tok_s"], 1000.0 / 8.9, places=6)

        with self.assertRaises(ROOFLINE.RooflineError):
            ROOFLINE.clock_fit(
                [
                    {"name": "p1", "sm_clock_mhz": 1905, "decode_ms_tok": 16.1},
                    {"name": "p2", "sm_clock_mhz": 1905, "decode_ms_tok": 16.0},
                ]
            )


if __name__ == "__main__":
    unittest.main()
