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
        self.assertEqual(len(validated["prefill_points"]), 25)
        self.assertEqual(len(validated["decode_points"]), 66)
        self.assertEqual(len(validated["concurrency_points"]), 8)

        text_proc = _run_cli(FIXTURE_PATH, as_json=False)
        self.assertEqual(text_proc.returncode, 0, text_proc.stderr)
        self.assertIn("1. prefill_link:", text_proc.stdout)
        self.assertIn("1583.57", text_proc.stdout)

        json_proc = _run_cli(FIXTURE_PATH, as_json=True)
        self.assertEqual(json_proc.returncode, 0, json_proc.stderr)
        payload = json.loads(json_proc.stdout)
        self.assertEqual(len(payload["prefill_link"]), 25)
        self.assertEqual(len(payload["decode_floor"]), 66)
        # (card, other lane): A and B, each alone and with both lanes busy.
        self.assertEqual(len(payload["clock_fit"]), 4)
        # The launch placement, the runtime isolation and the systemd CPU partition each contribute
        # idle/busy pairs for both cards.
        self.assertEqual(len(payload["contention"]), 117)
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
        self.assertEqual(len(res["concurrency_points"]), 8)
        for row in res["concurrency_points"]:
            self.assertAlmostEqual(row["serial_ceiling_tok_s"], 1000.0 / 8.9, places=6)

        with self.assertRaises(ROOFLINE.RooflineError):
            ROOFLINE.clock_fit(
                [
                    {"name": "p1", "sm_clock_mhz": 1905, "decode_ms_tok": 16.1},
                    {"name": "p2", "sm_clock_mhz": 1905, "decode_ms_tok": 16.0},
                ]
            )

    def test_i_synthetic_two_axis_fit_recovery(self) -> None:
        true_a = 1.25
        true_b = 6000.0
        true_c = 50000.0
        grid = [
            (1005.0, 10251.0),
            (1425.0, 10251.0),
            (1905.0, 10251.0),
            (1905.0, 5001.0),
            (1905.0, 810.0),
        ]
        synth: list[dict[str, Any]] = [
            {
                "name": f"synth-dec-{int(sm)}-{int(mem)}",
                "sm_clock_mhz": sm,
                "mem_clock_mhz": mem,
                "decode_ms_tok": true_a + true_b / sm + true_c / mem,
            }
            for sm, mem in grid
        ]
        # Points missing either clock must be excluded and counted.
        synth.append(
            {
                "name": "synth-boost-sm",
                "sm_clock_mhz": None,
                "mem_clock_mhz": 10251.0,
                "decode_ms_tok": 999.0,
            }
        )
        synth.append(
            {
                "name": "synth-null-mem",
                "sm_clock_mhz": 1905.0,
                "mem_clock_mhz": None,
                "decode_ms_tok": 999.0,
            }
        )

        fit = ROOFLINE.two_axis_fit(synth)
        self.assertEqual(fit["n_points"], len(grid))
        self.assertEqual(fit["excluded_points"], 2)
        self.assertEqual(fit["ref_sm_mhz"], 1905.0)
        self.assertEqual(fit["ref_mem_mhz"], 10251.0)
        self.assertAlmostEqual(fit["a_ms"], true_a, delta=1e-9)
        self.assertAlmostEqual(fit["b_ms_mhz"], true_b, delta=1e-9)
        self.assertAlmostEqual(fit["c_ms_mhz"], true_c, delta=1e-9)
        expected_total = true_a + true_b / 1905.0 + true_c / 10251.0
        self.assertAlmostEqual(fit["ref_model_ms"], expected_total, delta=1e-9)
        self.assertAlmostEqual(fit["fixed_ms"], true_a, delta=1e-9)
        self.assertAlmostEqual(fit["sm_scaled_ms"], true_b / 1905.0, delta=1e-9)
        self.assertAlmostEqual(fit["mem_scaled_ms"], true_c / 10251.0, delta=1e-9)
        self.assertAlmostEqual(
            fit["fixed_share"] + fit["sm_share"] + fit["mem_share"], 1.0, delta=1e-9
        )
        for res in fit["residuals"]:
            self.assertAlmostEqual(res["residual_ms"], 0.0, delta=1e-9)

        # Synthetic prefill points (ms per prompt = 1000 * prompt_tokens / prefill_tok_s).
        pre_a = -200.0
        pre_b = 3_000_000.0
        pre_c = 15_000_000.0
        prompt_tokens = 14489
        pre_pts = [
            {
                "name": f"synth-pre-{int(sm)}-{int(mem)}",
                "sm_clock_mhz": sm,
                "mem_clock_mhz": mem,
                "prompt_tokens": prompt_tokens,
                "prefill_tok_s": 1000.0 * prompt_tokens / (pre_a + pre_b / sm + pre_c / mem),
            }
            for sm, mem in grid
        ]
        pre_fit = ROOFLINE.two_axis_fit(pre_pts, ref_sm_mhz=1425.0, ref_mem_mhz=5001.0)
        self.assertAlmostEqual(pre_fit["a_ms"], pre_a, delta=1e-9)
        self.assertAlmostEqual(pre_fit["b_ms_mhz"], pre_b, delta=abs(pre_b) * 1e-9)
        self.assertAlmostEqual(pre_fit["c_ms_mhz"], pre_c, delta=abs(pre_c) * 1e-9)
        self.assertEqual(pre_fit["ref_sm_mhz"], 1425.0)
        self.assertEqual(pre_fit["ref_mem_mhz"], 5001.0)
        for res in pre_fit["residuals"]:
            self.assertAlmostEqual(res["residual_ms"], 0.0, delta=1e-9)

    def test_j_two_axis_fit_errors(self) -> None:
        # Fewer than 3 qualifying points raises RooflineError.
        with self.assertRaises(ROOFLINE.RooflineError):
            ROOFLINE.two_axis_fit(
                [
                    {
                        "name": "p1",
                        "sm_clock_mhz": 1005.0,
                        "mem_clock_mhz": 10251.0,
                        "decode_ms_tok": 12.0,
                    },
                    {
                        "name": "p2",
                        "sm_clock_mhz": 1905.0,
                        "mem_clock_mhz": 5001.0,
                        "decode_ms_tok": 14.0,
                    },
                    {
                        "name": "p3",
                        "sm_clock_mhz": None,
                        "mem_clock_mhz": 810.0,
                        "decode_ms_tok": 77.0,
                    },
                ]
            )

        # Constant memory clock (rank 2 normal equations) raises RooflineError.
        with self.assertRaises(ROOFLINE.RooflineError):
            ROOFLINE.two_axis_fit(
                [
                    {
                        "name": "p1",
                        "sm_clock_mhz": 1005.0,
                        "mem_clock_mhz": 10251.0,
                        "decode_ms_tok": 12.0,
                    },
                    {
                        "name": "p2",
                        "sm_clock_mhz": 1425.0,
                        "mem_clock_mhz": 10251.0,
                        "decode_ms_tok": 10.3,
                    },
                    {
                        "name": "p3",
                        "sm_clock_mhz": 1905.0,
                        "mem_clock_mhz": 10251.0,
                        "decode_ms_tok": 9.2,
                    },
                ]
            )

        # Constant SM clock raises RooflineError.
        with self.assertRaises(ROOFLINE.RooflineError):
            ROOFLINE.two_axis_fit(
                [
                    {
                        "name": "p1",
                        "sm_clock_mhz": 1905.0,
                        "mem_clock_mhz": 10251.0,
                        "decode_ms_tok": 9.2,
                    },
                    {
                        "name": "p2",
                        "sm_clock_mhz": 1905.0,
                        "mem_clock_mhz": 5001.0,
                        "decode_ms_tok": 15.0,
                    },
                    {
                        "name": "p3",
                        "sm_clock_mhz": 1905.0,
                        "mem_clock_mhz": 810.0,
                        "decode_ms_tok": 77.5,
                    },
                ]
            )

        # Non-positive reference clock raises RooflineError.
        with self.assertRaises(ROOFLINE.RooflineError):
            ROOFLINE.two_axis_fit(
                [
                    {
                        "name": "p1",
                        "sm_clock_mhz": 1005.0,
                        "mem_clock_mhz": 10251.0,
                        "decode_ms_tok": 12.0,
                    },
                    {
                        "name": "p2",
                        "sm_clock_mhz": 1425.0,
                        "mem_clock_mhz": 10251.0,
                        "decode_ms_tok": 10.3,
                    },
                    {
                        "name": "p3",
                        "sm_clock_mhz": 1905.0,
                        "mem_clock_mhz": 5001.0,
                        "decode_ms_tok": 15.0,
                    },
                ],
                ref_sm_mhz=0.0,
            )

    def test_k_two_axis_fit_fixture_and_report_section(self) -> None:
        a_dec = [
            p for p in self.fixture["decode_points"] if p.get("fit_two_axis") and p["card"] == "A"
        ]
        b_dec = [
            p for p in self.fixture["decode_points"] if p.get("fit_two_axis") and p["card"] == "B"
        ]
        b_pre = [
            p for p in self.fixture["prefill_points"] if p.get("fit_two_axis") and p["card"] == "B"
        ]
        self.assertEqual(len(a_dec), 7)
        self.assertEqual(len(b_dec), 7)
        self.assertEqual(len(b_pre), 6)

        # The cells whose SM clock was not locked carry the mean clock they ran at, so the fit
        # uses every fit point and reproduces the parent's least-squares result.
        a_fit = ROOFLINE.two_axis_fit(a_dec, ref_sm_mhz=1905.0, ref_mem_mhz=10251.0)
        self.assertEqual(a_fit["n_points"], 7)
        self.assertEqual(a_fit["excluded_points"], 0)
        self.assertAlmostEqual(a_fit["a_ms"], -0.334, delta=0.001)
        self.assertAlmostEqual(a_fit["b_ms_mhz"], 6678.4, delta=0.1)
        self.assertAlmostEqual(a_fit["c_ms_mhz"], 60469.9, delta=0.1)
        self.assertAlmostEqual(a_fit["ref_model_ms"], 9.071, delta=0.001)
        self.assertAlmostEqual(a_fit["sm_scaled_ms"], 3.506, delta=0.001)
        self.assertAlmostEqual(a_fit["mem_scaled_ms"], 5.899, delta=0.001)
        self.assertLessEqual(max(abs(r["residual_ms"]) for r in a_fit["residuals"]), 0.18)

        b_fit = ROOFLINE.two_axis_fit(b_dec, ref_sm_mhz=1905.0, ref_mem_mhz=10251.0)
        self.assertAlmostEqual(b_fit["a_ms"], -0.834, delta=0.001)
        self.assertAlmostEqual(b_fit["b_ms_mhz"], 6749.3, delta=0.1)
        self.assertAlmostEqual(b_fit["c_ms_mhz"], 60965.1, delta=0.1)
        self.assertAlmostEqual(b_fit["ref_model_ms"], 8.656, delta=0.001)
        self.assertLessEqual(max(abs(r["residual_ms"]) for r in b_fit["residuals"]), 0.25)

        pre_fit = ROOFLINE.two_axis_fit(b_pre, ref_sm_mhz=1905.0, ref_mem_mhz=10251.0)
        self.assertAlmostEqual(pre_fit["a_ms"], -274.174, delta=0.01)
        self.assertAlmostEqual(pre_fit["b_ms_mhz"], 3144505.3, delta=1.0)
        self.assertAlmostEqual(pre_fit["c_ms_mhz"], 15052929.8, delta=1.0)
        self.assertAlmostEqual(pre_fit["ref_model_ms"], 2844.9, delta=0.1)
        self.assertLessEqual(max(abs(r["residual_ms"]) for r in pre_fit["residuals"]), 27.1)

        text_proc = _run_cli(FIXTURE_PATH, as_json=False)
        self.assertEqual(text_proc.returncode, 0, text_proc.stderr)
        self.assertIn("6. two_axis_fit (t = a + b / f_sm + c / f_mem):", text_proc.stdout)
        self.assertIn("not independent", text_proc.stdout)

        json_proc = _run_cli(FIXTURE_PATH, as_json=True)
        self.assertEqual(json_proc.returncode, 0, json_proc.stderr)
        payload = json.loads(json_proc.stdout)
        self.assertEqual(len(payload["two_axis_fit"]), 3)
        # The six joint clock cells were held out of both fits: the additive model over-predicts
        # each by 7.9 to 11.4 percent, so the two scaled terms are not additive.
        self.assertEqual(len(payload["two_axis_check"]), 6)
        by_name = {c["name"]: c for c in payload["two_axis_check"]}
        self.assertAlmostEqual(by_name["A-joint1425-5001-dec"]["predicted_ms"], 16.444, delta=0.01)
        self.assertAlmostEqual(by_name["A-joint1425-5001-dec"]["residual_ms"], -1.563, delta=0.01)
        self.assertAlmostEqual(
            by_name["B-joint1905-5001-dec"]["residual_fraction"], -0.1144, delta=0.001
        )
        self.assertTrue(all(c["residual_ms"] < 0 for c in payload["two_axis_check"]))
        self.assertIn("Held-out decode cells", text_proc.stdout)
        by_group = {(row["card"], row["mode"]): row for row in payload["two_axis_fit"]}
        self.assertEqual(by_group[("A", "decode")]["excluded_points"], 0)
        self.assertEqual(by_group[("B", "decode")]["excluded_points"], 0)
        self.assertEqual(by_group[("B", "prefill")]["excluded_points"], 0)

        # Verify the fitted report path via estimate_all + format_report when both clocks are
        # present.
        doc = copy.deepcopy(self.fixture)
        report = ROOFLINE.estimate_all(doc, ref_sm_mhz=1425.0, ref_mem_mhz=5001.0)
        rep_by_group = {(row["card"], row["mode"]): row for row in report["two_axis_fit"]}
        a_fit = rep_by_group[("A", "decode")]
        self.assertEqual(a_fit["status"], "ok")
        self.assertEqual(a_fit["n_points"], 7)
        self.assertEqual(a_fit["excluded_points"], 0)
        self.assertEqual(a_fit["ref_sm_mhz"], 1425.0)
        self.assertEqual(a_fit["ref_mem_mhz"], 5001.0)
        formatted = ROOFLINE.format_report(report)
        self.assertIn("ref 1425/5001MHz:", formatted)
        self.assertIn("A-mem5001-dec (sm=1967MHz, mem=5001MHz):", formatted)


if __name__ == "__main__":
    unittest.main()
