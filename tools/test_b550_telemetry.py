#!/usr/bin/env python3
"""Host-safe unit tests for tools/b550_telemetry.py using recorded text fixtures."""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import math
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

try:
    from tools import b550_telemetry, measurement_receipt
except ImportError:  # invoked directly as `python3 tools/test_b550_telemetry.py`
    import b550_telemetry  # type: ignore[no-redef]
    import measurement_receipt  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve().parent / "b550_telemetry.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "b550_telemetry"


class _MetricsHandler(http.server.BaseHTTPRequestHandler):
    """Loopback handler serving the recorded Prometheus /metrics fixture."""

    payload: bytes = b""
    json_payload: bytes | None = None
    seen_accepts: list[str] = []

    def do_GET(self) -> None:  # noqa: N802
        path, _, query = self.path.partition("?")
        if path != "/metrics":
            self.send_response(404)
            self.end_headers()
            return
        accept = self.headers.get("Accept", "")
        self.seen_accepts.append(accept)
        if (
            self.json_payload is not None
            and "format=prometheus" not in query
            and "text/plain" not in accept
        ):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(self.json_payload)))
            self.end_headers()
            self.wfile.write(self.json_payload)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()
        self.wfile.write(self.payload)

    def log_message(self, format: str, *args: object) -> None:
        return


LIVE_PROMETHEUS_EXCERPT = """\
# HELP vllm:num_requests_running Requests reading their prompt or generating.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="qwen4-35b-a3b-strata"} 3
# HELP vllm:num_requests_waiting Requests waiting for their turn.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{model_name="qwen4-35b-a3b-strata"} 5
# HELP vllm:request_success_total Finished requests that did not fail.
# TYPE vllm:request_success_total counter
vllm:request_success_total{model_name="qwen4-35b-a3b-strata"} 19
# HELP vllm:prompt_tokens_total Prompt tokens of the finished requests.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{model_name="qwen4-35b-a3b-strata"} 14200
# HELP vllm:generation_tokens_total Generated tokens.
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{model_name="qwen4-35b-a3b-strata"} 4864
# HELP vllm:time_to_first_token_seconds Time to the first token.
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{model_name="qwen4-35b-a3b-strata",le="0.05"} 2
vllm:time_to_first_token_seconds_bucket{model_name="qwen4-35b-a3b-strata",le="0.25"} 14
vllm:time_to_first_token_seconds_bucket{model_name="qwen4-35b-a3b-strata",le="+Inf"} 19
vllm:time_to_first_token_seconds_sum{model_name="qwen4-35b-a3b-strata"} 3.42
vllm:time_to_first_token_seconds_count{model_name="qwen4-35b-a3b-strata"} 19
"""

LIVE_JSON_METRICS_EXCERPT: dict[str, object] = {
    "conversation_cache": {"slots": 1, "reused_tokens": 120, "prompt_tokens": 14200},
    "engine": {"model": "qwen4-35b-a3b-strata", "max_context": 32768, "images": False},
    "hardware": {"gpu_util": 82.0, "gpu_mem_used": 23584 * 1024 * 1024},
    "hardware_static": {"gpu_name": "NVIDIA GeForce RTX 3090 Ti"},
    "history": {"t": [1765400000.0, 1765400001.0], "gpu_util": [80.0, 82.0]},
    "live": {
        "state": "generating",
        "queued": 5,
        "phase": "decode",
        "elapsed_s": 1.4,
        "tok_s": 41.2,
        "tok_s_mean": 39.8,
        "prefill_tok_s_mean": 912.5,
    },
    "requests": [
        {
            "time": 1765400020.0,
            "duration_s": 4.2,
            "finish": "stop",
            "prompt_tokens": 640,
            "reused": 0,
            "output_tokens": 256,
            "prompt_total": 640,
            "prompt_read": 640,
            "prompt_ms": 510.0,
            "decode_ms": 3690.0,
        },
        {
            "time": 1765400010.0,
            "duration_s": 3.8,
            "finish": "stop",
            "prompt_tokens": 512,
            "reused": 64,
            "output_tokens": 200,
            "prompt_total": 512,
            "prompt_read": 448,
            "prompt_ms": 420.0,
            "decode_ms": 3380.0,
        },
        {
            "time": 1765400000.0,
            "duration_s": 3.1,
            "finish": "stop",
            "prompt_tokens": 256,
            "reused": 0,
            "output_tokens": 128,
            "prompt_total": 256,
            "prompt_read": 256,
            "prompt_ms": 210.0,
            "decode_ms": 2890.0,
        },
    ],
    "requests_kept": 3,
    "time": 1765400025.5,
    "totals": {
        "requests": 20,
        "prompt_tokens": 14200,
        "output_tokens": 4864,
        "prompt_ms": 11400.0,
        "decode_ms": 98500.0,
        "refused": 4,
        "succeeded": 19,
        "failed": 1,
    },
}


class _AuthenticatedLaneHandler(http.server.BaseHTTPRequestHandler):
    """Fake local lane enforcing Authorization: Bearer <key> on Prometheus and JSON /metrics."""

    expected_key: str = ""
    prometheus_payload: bytes = b""
    json_payload: bytes = b"{}"
    seen_requests: list[tuple[str, str, str]] = []

    def do_GET(self) -> None:  # noqa: N802
        path, _, query = self.path.partition("?")
        if path != "/metrics":
            self.send_response(404)
            self.end_headers()
            return
        auth = self.headers.get("Authorization", "")
        accept = self.headers.get("Accept", "")
        self.seen_requests.append((self.path, auth, accept))
        if auth != f"Bearer {self.expected_key}":
            body = json.dumps({"error": {"type": "authentication_error"}}).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if "format=prometheus" in query or "text/plain" in accept:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(self.prometheus_payload)))
            self.end_headers()
            self.wfile.write(self.prometheus_payload)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.json_payload)))
        self.end_headers()
        self.wfile.write(self.json_payload)

    def log_message(self, format: str, *args: object) -> None:
        return


class B550TelemetryTest(unittest.TestCase):
    """Tests for snapshot, sample, receipt, and CLI failure modes."""

    def test_module_imports_from_worktree(self) -> None:
        self.assertEqual(Path(b550_telemetry.__file__).resolve(), SCRIPT.resolve())

    def test_parse_recorded_nvidia_smi_fixture_into_snapshot_gpu_block(self) -> None:
        raw_csv = (FIXTURES / "nvidia_smi.csv").read_text(encoding="utf-8")
        parsed = b550_telemetry.parse_nvidia_smi_csv(raw_csv)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["index"], 0)
        self.assertEqual(parsed[1]["index"], 1)
        self.assertEqual(parsed[0]["name"], "NVIDIA GeForce RTX 3090 Ti")
        self.assertEqual(parsed[0]["pci_bus_id"], "00000000:04:00.0")
        self.assertEqual(parsed[0]["pcie_gen_current"], 1)
        self.assertEqual(parsed[0]["pcie_width_current"], 4)
        self.assertEqual(parsed[0]["driver_version"], "595.58.03")
        self.assertEqual(parsed[0]["memory_used_mib"], 23584)
        self.assertEqual(parsed[0]["memory_total_mib"], 24564)
        self.assertEqual(parsed[0]["temperature_c"], 45.0)
        self.assertAlmostEqual(parsed[0]["power_draw_w"], 16.06)
        self.assertEqual(parsed[0]["clocks_sm_mhz"], 210)
        self.assertEqual(parsed[0]["clocks_mem_mhz"], 405)
        self.assertEqual(parsed[0]["pstate"], "P8")
        self.assertEqual(parsed[0]["throttle_reasons"], ["GpuIdle"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            engine_path = tmp / "strata"
            model_path = tmp / "Qwen4-35B-A3B-UD-Q4_K_M.gguf"
            flags_path = tmp / "flags.json"
            machine_id_path = tmp / "machine-id"
            engine_path.write_bytes(b"strata-engine-bytes")
            model_path.write_bytes(b"gguf-model-bytes")
            flags_path.write_text(
                json.dumps({"ctx_size": 32768, "quantization": "UD-Q4_K_M"}),
                encoding="utf-8",
            )
            machine_id_path.write_text("0123456789abcdef0123456789abcdef\n", encoding="utf-8")

            # Live 16-column snapshot output includes pcie.link.gen.max and pcie.link.width.max.
            live_csv = (
                "0, NVIDIA GeForce RTX 3090 Ti, 00000000:04:00.0, 1, 4, 4, 16, 595.58.03, "
                "23584 MiB, 24564 MiB, 45, 16.06 W, 210 MHz, 405 MHz, P8, 0x0000000000000001\n"
                "1, NVIDIA GeForce RTX 3090 Ti, 00000000:07:00.0, 1, 4, 4, 8, 595.58.03, "
                "1200 MiB, 24564 MiB, 42, 18.50 W, 1905 MHz, 10251 MHz, P0, 0x0000000000000000\n"
            )

            def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
                return subprocess.CompletedProcess(cmd, 0, stdout=live_csv, stderr="")

            snap = b550_telemetry.build_snapshot(
                artifact_paths=[engine_path, model_path],
                flags_json=flags_path,
                label="test-snap",
                gpu_index=1,
                runner=fake_runner,
                machine_id_path=machine_id_path,
            )

            self.assertEqual(snap["host_gpu_model"], "NVIDIA GeForce RTX 3090 Ti")
            self.assertEqual(snap["host_driver_version"], "595.58.03")
            self.assertEqual(snap["host_pcie_gen"], 1)
            self.assertEqual(snap["host_pcie_width"], 4)
            self.assertEqual(snap["clock_sm_mhz"], 1905)
            self.assertEqual(snap["clock_mem_mhz"], 10251)
            self.assertEqual(snap["clock_pstate"], "P0")
            self.assertEqual(snap["gpus"][0]["pcie_gen_max"], 4)
            self.assertEqual(snap["gpus"][0]["pcie_width_max"], 16)
            self.assertEqual(snap["gpus"][1]["pcie_width_max"], 8)
            self.assertEqual(snap["thermal_throttle_reasons"], [])
            self.assertEqual(
                snap["host_machine_id_sha256"],
                hashlib.sha256(machine_id_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(snap["flags"], {"ctx_size": 32768, "quantization": "UD-Q4_K_M"})
            by_role = {art["role"]: art for art in snap["artifacts"]}
            self.assertEqual(set(by_role), {"engine", "model"})
            self.assertEqual(
                by_role["engine"]["sha256"],
                hashlib.sha256(b"strata-engine-bytes").hexdigest(),
            )
            self.assertEqual(by_role["engine"]["bytes"], len(b"strata-engine-bytes"))
            self.assertEqual(
                by_role["model"]["sha256"],
                hashlib.sha256(b"gguf-model-bytes").hexdigest(),
            )

    def test_parse_prometheus_fixture_into_sampler_fields(self) -> None:
        prom_text = (FIXTURES / "metrics_prometheus.txt").read_text(encoding="utf-8")
        parsed = b550_telemetry.parse_prometheus_metrics(prom_text)
        self.assertEqual(parsed["queued"], 2)
        self.assertEqual(parsed["running"], 1)
        self.assertEqual(parsed["refused_total"], 1)
        self.assertEqual(parsed["requests_total"], 13)
        self.assertIsNone(parsed["inflight"])

        _MetricsHandler.payload = prom_text.encode("utf-8")
        _MetricsHandler.json_payload = json.dumps({"totals": {"refused": 1}}).encode("utf-8")
        _MetricsHandler.seen_accepts = []
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MetricsHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        seen_cmds: list[list[str]] = []
        sample_csv = (
            "0, 78 %, 23584 MiB, 1905 MHz, 10251 MHz, 64, 285.40 W, 0x0000000000000000\n"
            "1, 2 %, 1200 MiB, 210 MHz, 405 MHz, 43, 16.50 W, 0x0000000000000001\n"
        )

        def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            seen_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout=sample_csv, stderr="")

        try:
            rows = b550_telemetry.run_sampler(
                port=port,
                interval=0.05,
                duration=0.0,
                runner=fake_runner,
            )
        finally:
            _MetricsHandler.json_payload = None
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertEqual(len(rows), 1)
        self.assertEqual(len(seen_cmds), 1)
        self.assertNotIn("-i", seen_cmds[0])
        self.assertEqual(_MetricsHandler.seen_accepts, ["text/plain", "application/json"])
        row = rows[0]
        self.assertIsInstance(row["t"], float)
        self.assertEqual(row["queued"], 2)
        self.assertIsNone(row["inflight"])
        self.assertEqual(row["running"], 1)
        self.assertEqual(row["refused_total"], 1)
        self.assertEqual(row["requests_total"], 13)
        self.assertEqual(len(row["gpu"]), 2)
        self.assertEqual(
            row["gpu"][0],
            {
                "util": 78.0,
                "mem_used_mib": 23584,
                "sm_mhz": 1905,
                "mem_mhz": 10251,
                "temp_c": 64.0,
                "power_w": 285.4,
                "throttle": [],
            },
        )
        self.assertEqual(row["gpu"][1]["throttle"], ["GpuIdle"])

    def test_sample_standard_deviation_of_known_list(self) -> None:
        self.assertAlmostEqual(
            b550_telemetry.sample_stdev([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]),
            math.sqrt(32.0 / 7.0),
            places=12,
        )
        self.assertAlmostEqual(b550_telemetry.sample_stdev([10.0, 12.0, 14.0]), 2.0, places=12)
        with self.assertRaises(ValueError):
            b550_telemetry.sample_stdev([42.0])

    def test_receipt_from_fixtures_validates_and_empty_samples_is_refused(self) -> None:
        snap_path = FIXTURES / "snapshot.json"
        arm_path = FIXTURES / "arm.json"
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            for metric, expected_unit in (
                ("ttft_ms", "ms"),
                ("decode_ms_tok", "ms/token"),
                ("total_ms", "ms"),
            ):
                out_path = tmp / f"receipt-{metric}.json"
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPT),
                        "receipt",
                        "--snapshot",
                        str(snap_path),
                        "--arm",
                        str(arm_path),
                        "--metric",
                        metric,
                        "--out",
                        str(out_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertIn("PASS", proc.stdout)
                self.assertTrue(out_path.is_file())
                receipt = json.loads(out_path.read_text(encoding="utf-8"))
                self.assertEqual(measurement_receipt.validate_receipt(receipt), [])
                self.assertEqual(receipt["metric_name"], metric)
                self.assertEqual(receipt["metric_unit"], expected_unit)
                self.assertEqual(receipt["dispersion_statistic"], "standard_deviation")
                self.assertEqual(receipt["dispersion_n"], 4)

            non_claims_path = tmp / "non_claims.json"
            non_claims_path.write_text(
                json.dumps(["clocks were unlocked in this fixture"]),
                encoding="utf-8",
            )
            opt_out = tmp / "receipt-options.json"
            opt_proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "receipt",
                    "--snapshot",
                    str(snap_path),
                    "--arm",
                    str(arm_path),
                    "--metric",
                    "ttft_ms",
                    "--control-id",
                    "ctrl-001",
                    "--non-claims-file",
                    str(non_claims_path),
                    "--prompt-shape",
                    "chat-12x256",
                    "--operator",
                    "kearm",
                    "--source-revision",
                    "abc1234",
                    "--source-dirty",
                    "true",
                    "--out",
                    str(opt_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(opt_proc.returncode, 0, opt_proc.stdout + opt_proc.stderr)
            opt_receipt = json.loads(opt_out.read_text(encoding="utf-8"))
            self.assertEqual(measurement_receipt.validate_receipt(opt_receipt), [])
            self.assertEqual(opt_receipt["control_receipt_id"], "ctrl-001")
            self.assertEqual(opt_receipt["non_claims"], ["clocks were unlocked in this fixture"])
            self.assertEqual(opt_receipt["prompt_shape"], "chat-12x256")
            self.assertEqual(opt_receipt["operator"], "kearm")
            self.assertEqual(opt_receipt["source_revision"], "abc1234")
            self.assertIs(opt_receipt["source_dirty"], True)

            empty_arm = json.loads(arm_path.read_text(encoding="utf-8"))
            empty_arm["samples"] = 0
            empty_arm["ttft_ms"] = []
            empty_arm_path = tmp / "empty_arm.json"
            empty_arm_path.write_text(json.dumps(empty_arm), encoding="utf-8")
            refused_out = tmp / "should_not_exist.json"
            refused = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "receipt",
                    "--snapshot",
                    str(snap_path),
                    "--arm",
                    str(empty_arm_path),
                    "--metric",
                    "ttft_ms",
                    "--out",
                    str(refused_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(refused.returncode, 0)
            self.assertFalse(refused_out.exists())
            for field in ("reps", "dispersion_n", "metric_value", "dispersion_value"):
                self.assertIn(field, refused.stdout)

    def test_snapshot_missing_nvidia_smi_exits_nonzero_with_command_named(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "snap.json"

            def missing_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
                raise FileNotFoundError("No such file or directory: 'nvidia-smi'")

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc = b550_telemetry.main(
                    ["snapshot", "--out", str(out_path)],
                    runner=missing_runner,
                )
            err_text = stderr_buf.getvalue()
            self.assertNotEqual(rc, 0)
            self.assertFalse(out_path.exists())
            self.assertIn("nvidia-smi", err_text)
            self.assertIn("No such file or directory", err_text)

            def failing_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
                return subprocess.CompletedProcess(
                    cmd,
                    9,
                    stdout="",
                    stderr="NVIDIA-SMI has failed because driver is not loaded",
                )

            stderr_buf2 = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf2):
                rc2 = b550_telemetry.main(
                    ["snapshot", "--out", str(out_path)],
                    runner=failing_runner,
                )
            err_text2 = stderr_buf2.getvalue()
            self.assertNotEqual(rc2, 0)
            self.assertIn("nvidia-smi", err_text2)
            self.assertIn("driver is not loaded", err_text2)

    def test_help_opens_with_contract_example_and_replaced_pattern(self) -> None:
        cmds = (
            ["--help"],
            ["snapshot", "--help"],
            ["sample", "--help"],
            ["requests", "--help"],
            ["receipt", "--help"],
        )
        for args in cmds:
            with self.subTest(args=args):
                proc = subprocess.run(
                    [sys.executable, str(SCRIPT), *args],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("Worked example:", proc.stdout)
                self.assertIn("Replaces:", proc.stdout)
                if args in (["--help"], ["sample", "--help"], ["requests", "--help"]):
                    self.assertIn("--key-file", proc.stdout)

    def test_sample_sends_bearer_maps_live_metrics_and_hides_key(self) -> None:
        live_parsed = b550_telemetry.parse_prometheus_metrics(LIVE_PROMETHEUS_EXCERPT)
        self.assertEqual(live_parsed["queued"], 5)
        self.assertEqual(live_parsed["running"], 3)
        self.assertEqual(live_parsed["requests_total"], 19)
        self.assertIsNone(live_parsed["refused_total"])
        self.assertIsNone(live_parsed["inflight"])

        secret = "strata-live-secret-token-xyz-987654"
        _AuthenticatedLaneHandler.expected_key = secret
        _AuthenticatedLaneHandler.prometheus_payload = LIVE_PROMETHEUS_EXCERPT.encode("utf-8")
        _AuthenticatedLaneHandler.json_payload = json.dumps(LIVE_JSON_METRICS_EXCERPT).encode(
            "utf-8"
        )
        _AuthenticatedLaneHandler.seen_requests = []

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AuthenticatedLaneHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        sample_csv = "0, 82 %, 23584 MiB, 1905 MHz, 10251 MHz, 66, 290.10 W, 0x0000000000000000\n"

        def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 0, stdout=sample_csv, stderr="")

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                key_path = tmp / "server.json"
                out_path = tmp / "samples.json"
                key_path.write_text(json.dumps({"api_key": secret}), encoding="utf-8")

                stdout_buf = io.StringIO()
                stderr_buf = io.StringIO()
                with (
                    contextlib.redirect_stdout(stdout_buf),
                    contextlib.redirect_stderr(stderr_buf),
                ):
                    rc = b550_telemetry.main(
                        [
                            "sample",
                            "--port",
                            str(port),
                            "--key-file",
                            str(key_path),
                            "--interval",
                            "0.02",
                            "--duration",
                            "0.05",
                            "--out",
                            str(out_path),
                        ],
                        runner=fake_runner,
                    )

                self.assertEqual(rc, 0, stderr_buf.getvalue())
                self.assertTrue(out_path.is_file())
                out_text = out_path.read_text(encoding="utf-8")
                self.assertNotIn(secret, out_text)
                self.assertNotIn(secret, stdout_buf.getvalue())
                self.assertNotIn(secret, stderr_buf.getvalue())

                err_lower = stderr_buf.getvalue().lower()
                self.assertIn("in-flight", err_lower)
                self.assertEqual(err_lower.count("in-flight"), 1)

                rows = json.loads(out_text)
                self.assertGreaterEqual(len(rows), 2)
                for row in rows:
                    self.assertEqual(row["queued"], 5)
                    self.assertEqual(row["running"], 3)
                    self.assertEqual(row["requests_total"], 19)
                    self.assertEqual(row["refused_total"], 4)
                    self.assertIsNone(row["inflight"])

                self.assertGreaterEqual(len(_AuthenticatedLaneHandler.seen_requests), 2 * len(rows))
                for _req_path, auth_hdr, _accept in _AuthenticatedLaneHandler.seen_requests:
                    self.assertEqual(auth_hdr, f"Bearer {secret}")
                seen_paths = [
                    req_path for req_path, _, _ in _AuthenticatedLaneHandler.seen_requests
                ]
                self.assertTrue(any("format=prometheus" in p for p in seen_paths))
                self.assertTrue(any("format=prometheus" not in p for p in seen_paths))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_sample_and_requests_401_exit_nonzero_naming_key_file(self) -> None:
        _AuthenticatedLaneHandler.expected_key = "real-server-key"
        _AuthenticatedLaneHandler.prometheus_payload = LIVE_PROMETHEUS_EXCERPT.encode("utf-8")
        _AuthenticatedLaneHandler.json_payload = json.dumps(LIVE_JSON_METRICS_EXCERPT).encode(
            "utf-8"
        )
        _AuthenticatedLaneHandler.seen_requests = []

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AuthenticatedLaneHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                wrong_key = "wrong-secret-key"
                key_path = tmp / "server.json"
                key_path.write_text(json.dumps({"api_key": wrong_key}), encoding="utf-8")
                sample_out = tmp / "sample_401.json"
                req_out = tmp / "req_401.json"

                err_sample = io.StringIO()
                with contextlib.redirect_stderr(err_sample):
                    rc_sample = b550_telemetry.main(
                        [
                            "sample",
                            "--port",
                            str(port),
                            "--key-file",
                            str(key_path),
                            "--interval",
                            "0.05",
                            "--duration",
                            "0.0",
                            "--out",
                            str(sample_out),
                        ]
                    )
                self.assertNotEqual(rc_sample, 0)
                self.assertFalse(sample_out.exists())
                self.assertIn("--key-file", err_sample.getvalue())
                self.assertIn("401", err_sample.getvalue())
                self.assertNotIn(wrong_key, err_sample.getvalue())

                err_req = io.StringIO()
                with contextlib.redirect_stderr(err_req):
                    rc_req = b550_telemetry.main(
                        [
                            "requests",
                            "--port",
                            str(port),
                            "--key-file",
                            str(key_path),
                            "--since",
                            "1765400000",
                            "--out",
                            str(req_out),
                        ]
                    )
                self.assertNotEqual(rc_req, 0)
                self.assertFalse(req_out.exists())
                self.assertIn("--key-file", err_req.getvalue())
                self.assertIn("401", err_req.getvalue())
                self.assertNotIn(wrong_key, err_req.getvalue())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_missing_or_incomplete_key_file_exits_nonzero_and_names_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            missing_key_file = tmp / "missing_server.json"
            no_api_key_file = tmp / "no_api_key.json"
            no_api_key_file.write_text(json.dumps({"host": "127.0.0.1"}), encoding="utf-8")
            out_file = tmp / "out.json"

            for subcmd_args in (
                [
                    "sample",
                    "--port",
                    "18081",
                    "--interval",
                    "0.1",
                    "--duration",
                    "0",
                    "--out",
                    str(out_file),
                ],
                ["requests", "--port", "18081", "--since", "1765400000", "--out", str(out_file)],
            ):
                for bad_path in (missing_key_file, no_api_key_file):
                    with self.subTest(cmd=subcmd_args[0], key_file=bad_path.name):
                        err_buf = io.StringIO()
                        with contextlib.redirect_stderr(err_buf):
                            rc = b550_telemetry.main([*subcmd_args, "--key-file", str(bad_path)])
                        self.assertNotEqual(rc, 0)
                        self.assertIn("--key-file", err_buf.getvalue())
                        self.assertIn(str(bad_path), err_buf.getvalue())

    def test_requests_filters_since_bound_omits_history_and_hides_key(self) -> None:
        secret = "requests-secret-key-abc-123"
        _AuthenticatedLaneHandler.expected_key = secret
        _AuthenticatedLaneHandler.prometheus_payload = b""
        _AuthenticatedLaneHandler.json_payload = json.dumps(LIVE_JSON_METRICS_EXCERPT).encode(
            "utf-8"
        )
        _AuthenticatedLaneHandler.seen_requests = []

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AuthenticatedLaneHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                key_path = tmp / "server.json"
                out_path = tmp / "requests.json"
                key_path.write_text(json.dumps({"api_key": secret}), encoding="utf-8")

                stdout_buf = io.StringIO()
                stderr_buf = io.StringIO()
                with (
                    contextlib.redirect_stdout(stdout_buf),
                    contextlib.redirect_stderr(stderr_buf),
                ):
                    rc = b550_telemetry.main(
                        [
                            "requests",
                            "--port",
                            str(port),
                            "--key-file",
                            str(key_path),
                            "--since",
                            "1765400010.0",
                            "--out",
                            str(out_path),
                        ]
                    )

                self.assertEqual(rc, 0, stderr_buf.getvalue())
                self.assertTrue(out_path.is_file())
                raw_out = out_path.read_text(encoding="utf-8")
                self.assertNotIn(secret, raw_out)
                self.assertNotIn(secret, stdout_buf.getvalue())
                self.assertNotIn(secret, stderr_buf.getvalue())

                doc = json.loads(raw_out)
                self.assertEqual(
                    set(doc.keys()),
                    {
                        "since",
                        "requests",
                        "totals",
                        "live",
                        "engine",
                        "hardware",
                        "hardware_static",
                    },
                )
                self.assertNotIn("history", doc)
                self.assertEqual(doc["since"], 1765400010.0)
                self.assertEqual(
                    [rec["time"] for rec in doc["requests"]],
                    [1765400010.0, 1765400020.0],
                )
                self.assertEqual(doc["totals"], LIVE_JSON_METRICS_EXCERPT["totals"])
                self.assertEqual(doc["live"], LIVE_JSON_METRICS_EXCERPT["live"])
                self.assertEqual(doc["engine"], LIVE_JSON_METRICS_EXCERPT["engine"])
                self.assertEqual(doc["hardware"], LIVE_JSON_METRICS_EXCERPT["hardware"])
                self.assertEqual(
                    doc["hardware_static"], LIVE_JSON_METRICS_EXCERPT["hardware_static"]
                )
                self.assertEqual(
                    _AuthenticatedLaneHandler.seen_requests[0][1],
                    f"Bearer {secret}",
                )
                self.assertIn("requests=all", _AuthenticatedLaneHandler.seen_requests[0][0])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
