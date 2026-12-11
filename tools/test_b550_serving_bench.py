#!/usr/bin/env python3
"""Unit tests for tools/b550_serving_bench.py arm results and outcome classification."""

from __future__ import annotations

import contextlib
import http.client
import http.server
import io
import json
import math
import re
import socket
import tempfile
import threading
import time
import unittest
import unittest.mock
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tools import b550_serving_bench as bench

EXPECTED_ARM_KEYS = frozenset(
    {
        "schema",
        "label",
        "port",
        "lane",
        "concurrency",
        "prompt_repeat",
        "warmup",
        "max_tokens",
        "nonce",
        "samples",
        "ttft_ms",
        "decode_ms_tok",
        "total_ms",
        "requests",
        "refused_429_ms",
        "retry_after_s",
        "cell_seconds",
        "output_tok_s",
        "itl_p99_ms",
        "metrics_before",
        "metrics_after",
        "metrics_delta",
        "prompt_tokens_mean",
        "completion_tokens_mean",
    }
)
EXPECTED_REQUEST_KEYS = frozenset(
    {
        "ok",
        "refused_429",
        "other_status",
        "transport_error",
        "timed",
        "warmup",
    }
)


def setUpModule() -> None:
    """Record the imported module path so test output proves the worktree is under test."""
    print(f"module_under_test={bench.__file__}")


class _LoopbackLaneServer:
    """Minimal stdlib loopback HTTP server on port 0 for serving-bench tests."""

    def __init__(
        self,
        responder: Callable[[int, str, _LoopbackLaneServer], tuple[int, dict[str, str], bytes]],
        *,
        serve_metrics: bool = True,
        tokens: int = 4,
        prompt_tokens: int = 80,
        token_delay_s: float = 0.002,
        required_key: str | None = None,
        require_auth_on_post: bool = True,
    ) -> None:
        self.responder = responder
        self.serve_metrics = serve_metrics
        self.tokens = tokens
        self.prompt_tokens = prompt_tokens
        self.token_delay_s = token_delay_s
        self.required_key = required_key
        self.require_auth_on_post = require_auth_on_post
        self.lock = threading.Lock()
        self.post_count = 0
        self.in_flight = 0
        self.in_flight_max = 0
        self.metrics_auth_headers: list[str | None] = []
        self.rows: list[dict[str, Any]] = []
        self.totals: dict[str, Any] = {
            "requests": 0,
            "prompt_tokens": 0,
            "reused": 0,
            "output_tokens": 0,
            "prompt_ms": 0.0,
            "decode_ms": 0.0,
            "drafts_offered": 0,
            "drafts_accepted": 0,
        }
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._server.daemon_threads = True
        self.port: int = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop and close the loopback server."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)

    def sse_chunks(self) -> list[bytes]:
        """Build a valid SSE response stream."""
        chunks: list[bytes] = []

        def enc(obj: dict[str, Any]) -> bytes:
            return b"data: " + json.dumps(obj).encode("utf-8") + b"\n\n"

        chunks.append(
            enc({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
        )
        for tok_i in range(self.tokens):
            chunks.append(enc({"choices": [{"index": 0, "delta": {"content": f" t{tok_i}"}}]}))
        chunks.append(
            enc(
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": self.prompt_tokens,
                        "completion_tokens": self.tokens,
                        "total_tokens": self.prompt_tokens + self.tokens,
                    },
                }
            )
        )
        chunks.append(b"data: [DONE]\n\n")
        return chunks

    def _make_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        lane = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                del args

            def _check_bearer(self) -> bool:
                if lane.required_key is None:
                    return True
                auth = self.headers.get("Authorization", "")
                given = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
                if given == lane.required_key:
                    return True
                err = json.dumps(
                    {
                        "error": {
                            "type": "authentication_error",
                            "message": "missing or wrong API key",
                        }
                    }
                ).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err)
                self.wfile.flush()
                return False

            def do_GET(self) -> None:  # noqa: N802
                if not lane.serve_metrics or not self.path.startswith("/metrics"):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                with lane.lock:
                    lane.metrics_auth_headers.append(self.headers.get("Authorization"))
                if not self._check_bearer():
                    return
                with lane.lock:
                    payload = {
                        "engine": {"model": bench.MODEL},
                        "live": {
                            "state": "idle",
                            "queued": 0,
                            "replicas": [{"id": 0}, {"id": 1}],
                        },
                        "requests": list(reversed(lane.rows)),
                        "totals": dict(lane.totals),
                        "time": time.time(),
                    }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(length) or b"{}"
                if lane.require_auth_on_post and not self._check_bearer():
                    return
                body = json.loads(raw_body.decode("utf-8"))
                prompt = ""
                messages = body.get("messages") or []
                if messages and isinstance(messages[0], dict):
                    prompt = str(messages[0].get("content") or "")
                match = re.search(r"-i(\d+):", prompt)
                req_idx = int(match.group(1)) if match else -1
                with lane.lock:
                    lane.post_count += 1
                status, headers, error_body = lane.responder(req_idx, prompt, lane)
                if status == -1:
                    # Drop the connection before writing a status line to simulate transport_error.
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.connection.close()
                    return
                if status != 200:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(error_body)))
                    for hdr_key, hdr_val in headers.items():
                        self.send_header(hdr_key, hdr_val)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(error_body)
                    self.wfile.flush()
                    return

                with lane.lock:
                    lane.in_flight += 1
                    lane.in_flight_max = max(lane.in_flight_max, lane.in_flight)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for chunk in lane.sse_chunks():
                        time.sleep(lane.token_delay_s)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                finally:
                    with lane.lock:
                        lane.in_flight -= 1
                        lane.rows.append(
                            {
                                "time": time.time(),
                                "hit_rate": 0.85,
                                "pcie_share": 0.15,
                                "output_tokens": lane.tokens,
                            }
                        )
                        lane.totals["requests"] += 1
                        lane.totals["output_tokens"] += lane.tokens
                        lane.totals["prompt_tokens"] += lane.prompt_tokens

        return Handler


def _write_key_file(tmp: Path, api_key: str = "test-key") -> Path:
    key_path = tmp / "server.json"
    key_path.write_text(json.dumps({"api_key": api_key}), encoding="utf-8")
    return key_path


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = bench.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class ServingBenchArmResultTests(unittest.TestCase):
    """Tests for --arm-out and request outcome classification."""

    def test_mixed_served_and_refused_cell_counts_and_lists(self) -> None:
        """A cell with served and 429-refused requests emits accurate counts and ordered lists."""
        plan = {
            0: (200, {}, b""),
            1: (200, {}, b""),
            2: (
                429,
                {"Retry-After": "2"},
                b'{"error":{"type":"queue_full","message":"queue is full"}}',
            ),
            3: (200, {}, b""),
            4: (
                429,
                {"Retry-After": "5"},
                b'{"error":{"type":"queue_full","message":"queue is full"}}',
            ),
            5: (200, {}, b""),
        }

        def responder(
            req_idx: int, _prompt: str, _lane: _LoopbackLaneServer
        ) -> tuple[int, dict[str, str], bytes]:
            return plan[req_idx]

        server = _LoopbackLaneServer(responder, tokens=4, prompt_tokens=80)
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                key_path = _write_key_file(tmp)
                arm_dir = tmp / "arms"
                report_path = tmp / "report.json"
                started = time.perf_counter()
                _run_cli(
                    [
                        "--port",
                        str(server.port),
                        "--key-file",
                        str(key_path),
                        "--concurrency",
                        "2",
                        "--prompt-repeat",
                        "3",
                        "--reps",
                        "5",
                        "--warmup",
                        "1",
                        "--max-tokens",
                        "16",
                        "--label",
                        "mixed",
                        "--nonce",
                        "n-mix",
                        "--json-out",
                        str(report_path),
                        "--arm-out",
                        str(arm_dir),
                    ]
                )
                elapsed_wall = time.perf_counter() - started
                # Must not retry or sleep for Retry-After (2s + 5s would take > 7s).
                self.assertLess(elapsed_wall, 1.5)
                self.assertEqual(server.post_count, 6)

                arm_path = arm_dir / "mixed-c2-r3.json"
                self.assertTrue(arm_path.exists())
                arm = json.loads(arm_path.read_text(encoding="utf-8"))
                self.assertEqual(set(arm), EXPECTED_ARM_KEYS)
                self.assertEqual(set(arm["requests"]), EXPECTED_REQUEST_KEYS)
                self.assertEqual(arm["schema"], "strata-b550-arm-result-v1")
                self.assertEqual(arm["label"], "mixed")
                self.assertEqual(arm["port"], server.port)
                self.assertIsNone(arm["lane"])
                self.assertEqual(arm["concurrency"], 2)
                self.assertEqual(arm["prompt_repeat"], 3)
                self.assertEqual(arm["warmup"], 1)
                self.assertEqual(arm["max_tokens"], 16)
                self.assertEqual(arm["nonce"], "n-mix")
                self.assertEqual(
                    arm["requests"],
                    {
                        "ok": 3,
                        "refused_429": 2,
                        "other_status": {},
                        "transport_error": 0,
                        "timed": 5,
                        "warmup": 1,
                    },
                )
                self.assertEqual(arm["samples"], 3)
                self.assertEqual(len(arm["ttft_ms"]), 3)
                self.assertEqual(len(arm["decode_ms_tok"]), 3)
                self.assertEqual(len(arm["total_ms"]), 3)
                for ttft, dec, total in zip(
                    arm["ttft_ms"], arm["decode_ms_tok"], arm["total_ms"], strict=True
                ):
                    self.assertGreater(ttft, 0.0)
                    self.assertGreater(total, ttft)
                    self.assertTrue(math.isclose(dec, (total - ttft) / 4.0, rel_tol=1e-9))
                self.assertEqual(len(arm["refused_429_ms"]), 2)
                for refused_ms in arm["refused_429_ms"]:
                    self.assertGreater(refused_ms, 0.0)
                self.assertEqual(arm["retry_after_s"], [2.0, 5.0])
                self.assertGreater(arm["cell_seconds"], 0.0)
                self.assertGreater(arm["output_tok_s"], 0.0)
                self.assertIsNotNone(arm["itl_p99_ms"])
                self.assertEqual(arm["prompt_tokens_mean"], 80.0)
                self.assertEqual(arm["completion_tokens_mean"], 4.0)
                self.assertTrue(arm["metrics_before"]["available"])
                self.assertTrue(arm["metrics_after"]["available"])
                self.assertTrue(arm["metrics_delta"]["available"])

                report = json.loads(report_path.read_text(encoding="utf-8"))
                cell = report["cells"][0]
                self.assertEqual(cell["requests"], 5)
                self.assertEqual(cell["requests_ok"], 3)
                self.assertEqual(cell["errors"], 2)
                self.assertEqual(cell["ttft_ms"]["count"], 3)
                self.assertEqual(cell["itl_ms"]["count"], 9)
                self.assertEqual(cell["completion_token_source"], "engine_usage")
                self.assertAlmostEqual(cell["goodput"], 3.0 / 5.0)
        finally:
            server.close()

    def test_queue_bound_concurrent_refusals(self) -> None:
        """Concurrent requests above a server queue bound get 429s without retrying."""
        gate = threading.Lock()
        active = 0

        def responder(
            _req_idx: int, _prompt: str, _lane: _LoopbackLaneServer
        ) -> tuple[int, dict[str, str], bytes]:
            nonlocal active
            with gate:
                if active >= 1:
                    return (
                        429,
                        {"Retry-After": "1"},
                        b'{"error":{"type":"queue_full","message":"full"}}',
                    )
                active += 1
            return (200, {}, b"")

        class BoundServer(_LoopbackLaneServer):
            def _make_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
                base_handler = super()._make_handler()

                class Wrapped(base_handler):  # type: ignore[valid-type, misc]
                    def do_POST(self) -> None:  # noqa: N802
                        nonlocal active
                        was_200 = False
                        orig_send = self.send_response

                        def spy_send(code: int, message: str | None = None) -> None:
                            nonlocal was_200
                            if code == 200:
                                was_200 = True
                            orig_send(code, message)

                        self.send_response = spy_send  # type: ignore[method-assign]
                        try:
                            super().do_POST()
                        finally:
                            if was_200:
                                with gate:
                                    active -= 1

                return Wrapped

        server = BoundServer(responder, tokens=3, token_delay_s=0.025)
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                key_path = _write_key_file(tmp)
                arm_dir = tmp / "arms"
                _run_cli(
                    [
                        "--port",
                        str(server.port),
                        "--key-file",
                        str(key_path),
                        "--concurrency",
                        "3",
                        "--prompt-repeat",
                        "2",
                        "--reps",
                        "6",
                        "--warmup",
                        "0",
                        "--label",
                        "bound",
                        "--arm-out",
                        str(arm_dir),
                    ]
                )
                self.assertEqual(server.post_count, 6)
                arm = json.loads((arm_dir / "bound-c3-r2.json").read_text(encoding="utf-8"))
                req = arm["requests"]
                self.assertGreaterEqual(req["ok"], 1)
                self.assertGreaterEqual(req["refused_429"], 1)
                self.assertEqual(req["ok"] + req["refused_429"], 6)
                self.assertEqual(arm["samples"], req["ok"])
                self.assertEqual(len(arm["refused_429_ms"]), req["refused_429"])
                self.assertEqual(arm["retry_after_s"], [1.0] * req["refused_429"])
        finally:
            server.close()

    def test_503_counted_under_other_status(self) -> None:
        """HTTP 503 and other non-200/non-429 statuses are counted under other_status."""
        plan = {
            0: (200, {}, b""),
            1: (503, {}, b'{"error":{"message":"unavailable"}}'),
            2: (503, {}, b'{"error":{"message":"unavailable"}}'),
            3: (500, {}, b'{"error":{"message":"internal"}}'),
        }

        server = _LoopbackLaneServer(lambda idx, _p, _l: plan[idx], tokens=3)
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                key_path = _write_key_file(tmp)
                arm_dir = tmp / "arms"
                _run_cli(
                    [
                        "--port",
                        str(server.port),
                        "--key-file",
                        str(key_path),
                        "--concurrency",
                        "1",
                        "--prompt-repeat",
                        "2",
                        "--reps",
                        "4",
                        "--warmup",
                        "0",
                        "--label",
                        "err503",
                        "--arm-out",
                        str(arm_dir),
                    ]
                )
                arm = json.loads((arm_dir / "err503-c1-r2.json").read_text(encoding="utf-8"))
                self.assertEqual(
                    arm["requests"],
                    {
                        "ok": 1,
                        "refused_429": 0,
                        "other_status": {"503": 2, "500": 1},
                        "transport_error": 0,
                        "timed": 4,
                        "warmup": 0,
                    },
                )
                self.assertEqual(arm["samples"], 1)
                self.assertEqual(arm["refused_429_ms"], [])
                self.assertEqual(arm["retry_after_s"], [])
        finally:
            server.close()

    def test_refused_without_retry_after_leaves_retry_after_s_shorter(self) -> None:
        """A 429 without Retry-After appears in refused_429_ms but not retry_after_s."""
        plan = {
            0: (429, {"Retry-After": "4"}, b'{"error":{"type":"queue_full"}}'),
            1: (429, {}, b'{"error":{"type":"queue_full"}}'),
            2: (429, {"Retry-After": "1.5"}, b'{"error":{"type":"queue_full"}}'),
        }

        server = _LoopbackLaneServer(lambda idx, _p, _l: plan[idx])
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                key_path = _write_key_file(tmp)
                arm_dir = tmp / "arms"
                _run_cli(
                    [
                        "--port",
                        str(server.port),
                        "--key-file",
                        str(key_path),
                        "--concurrency",
                        "1",
                        "--prompt-repeat",
                        "2",
                        "--reps",
                        "3",
                        "--warmup",
                        "0",
                        "--label",
                        "no-ra",
                        "--arm-out",
                        str(arm_dir),
                    ]
                )
                arm = json.loads((arm_dir / "no-ra-c1-r2.json").read_text(encoding="utf-8"))
                self.assertEqual(arm["requests"]["refused_429"], 3)
                self.assertEqual(len(arm["refused_429_ms"]), 3)
                self.assertEqual(arm["retry_after_s"], [4.0, 1.5])
                self.assertLess(len(arm["retry_after_s"]), len(arm["refused_429_ms"]))
        finally:
            server.close()

    def test_all_refused_and_transport_error_contract_keys_and_nulls(self) -> None:
        """All contract keys are present, with null where values could not be measured."""
        plan = {
            0: (429, {"Retry-After": "2"}, b'{"error":{"type":"queue_full"}}'),
            1: (-1, {}, b""),
            2: (429, {}, b'{"error":{"type":"queue_full"}}'),
        }

        server = _LoopbackLaneServer(lambda idx, _p, _l: plan[idx], serve_metrics=False)
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                key_path = _write_key_file(tmp)
                arm_dir = tmp / "arms"
                _run_cli(
                    [
                        "--port",
                        str(server.port),
                        "--key-file",
                        str(key_path),
                        "--concurrency",
                        "1",
                        "--prompt-repeat",
                        "2",
                        "--reps",
                        "3",
                        "--warmup",
                        "0",
                        "--label",
                        "nulls",
                        "--lane",
                        "qwen4-lane0",
                        "--arm-out",
                        str(arm_dir),
                    ]
                )
                arm = json.loads((arm_dir / "nulls-c1-r2.json").read_text(encoding="utf-8"))
                self.assertEqual(set(arm), EXPECTED_ARM_KEYS)
                self.assertEqual(set(arm["requests"]), EXPECTED_REQUEST_KEYS)
                self.assertEqual(arm["lane"], "qwen4-lane0")
                self.assertEqual(arm["samples"], 0)
                self.assertEqual(arm["ttft_ms"], [])
                self.assertEqual(arm["decode_ms_tok"], [])
                self.assertEqual(arm["total_ms"], [])
                self.assertEqual(
                    arm["requests"],
                    {
                        "ok": 0,
                        "refused_429": 2,
                        "other_status": {},
                        "transport_error": 1,
                        "timed": 3,
                        "warmup": 0,
                    },
                )
                self.assertEqual(len(arm["refused_429_ms"]), 2)
                self.assertEqual(arm["retry_after_s"], [2.0])
                self.assertGreater(arm["cell_seconds"], 0.0)
                self.assertEqual(arm["output_tok_s"], 0.0)
                self.assertIsNone(arm["itl_p99_ms"])
                self.assertIsNone(arm["prompt_tokens_mean"])
                self.assertIsNone(arm["completion_tokens_mean"])
                self.assertFalse(arm["metrics_before"]["available"])
                self.assertFalse(arm["metrics_after"]["available"])
                self.assertFalse(arm["metrics_delta"]["available"])
        finally:
            server.close()

    def test_non_200_non_raising_response_does_not_parse_as_sse(self) -> None:
        """A non-raising 429 response is rejected from status before SSE parsing."""

        class NonRaising429:
            status = 429
            headers = http.client.HTTPMessage()

            def __init__(self) -> None:
                self.headers["Retry-After"] = "3"

            def getcode(self) -> int:
                return self.status

            def read(self) -> bytes:
                return b'{"error":{"type":"queue_full"}}'

            def readline(self) -> bytes:
                raise AssertionError("SSE stream parser must not read a non-200 response")

            def __enter__(self) -> NonRaising429:
                return self

            def __exit__(self, *args: Any) -> None:
                pass

        with unittest.mock.patch("urllib.request.urlopen", return_value=NonRaising429()):
            sample = bench.measure_request(
                "http://127.0.0.1:18081/v1/chat/completions",
                "k",
                bench.build_body("hello", 8),
                5.0,
                0,
            )
        self.assertFalse(sample.ok)
        self.assertEqual(sample.http_status, 429)
        self.assertEqual(sample.error_kind, "refused_429")
        self.assertEqual(sample.retry_after_s, 3.0)
        self.assertIsNone(sample.ttft_ms)
        self.assertEqual(sample.itl_ms, [])
        self.assertIsNone(sample.completion_tokens)

    def test_preexisting_outputs_unchanged_without_refusals(self) -> None:
        """For a cell with no refusals, the JSON report matches the unmodified tool's output."""
        server = _LoopbackLaneServer(
            lambda _idx, _p, _l: (200, {}, b""),
            tokens=4,
            prompt_tokens=64,
        )
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                key_path = _write_key_file(tmp)
                report_path = tmp / "report.json"
                arm_dir = tmp / "arms"
                code, _out, _err = _run_cli(
                    [
                        "--port",
                        str(server.port),
                        "--key-file",
                        str(key_path),
                        "--concurrency",
                        "1",
                        "--prompt-repeat",
                        "2",
                        "--reps",
                        "3",
                        "--warmup",
                        "1",
                        "--timeout",
                        "15",
                        "--max-tokens",
                        "12",
                        "--label",
                        "baseline",
                        "--nonce",
                        "fixed-nonce",
                        "--slo-ttft-ms",
                        "2000",
                        "--slo-itl-p99-ms",
                        "50",
                        "--json-out",
                        str(report_path),
                        "--arm-out",
                        str(arm_dir),
                    ]
                )
                self.assertEqual(code, 0)
                report = json.loads(report_path.read_text(encoding="utf-8"))

                expected_prompts = [bench.build_prompt(2, "fixed-nonce", idx) for idx in range(4)]
                expected_shas = [bench.sha_prefix(p) for p in expected_prompts]
                expected_top = {
                    "schema": "strata-b550-serving-bench-v1",
                    "label": "baseline",
                    "host": "127.0.0.1",
                    "port": server.port,
                    "model": "qwen4-35b-a3b-strata",
                    "api_key_sha_prefix": bench.sha_prefix("test-key"),
                    "nonce": "fixed-nonce",
                    "reps": 3,
                    "warmup": 1,
                    "timeout_s": 15.0,
                    "max_tokens": 12,
                    "slo": {"ttft_ms": 2000.0, "itl_p99_ms": 50.0},
                    "definitions": bench.METRIC_DEFINITIONS,
                }
                self.assertEqual(set(report), set(bench.REPORT_KEYS))
                for key, expected_val in expected_top.items():
                    self.assertEqual(report[key], expected_val)

                self.assertEqual(len(report["cells"]), 1)
                cell = report["cells"][0]
                self.assertEqual(set(cell), set(bench.CELL_KEYS))

                expected_cell_exact = {
                    "label": "baseline",
                    "concurrency": 1,
                    "prompt_repeat": 2,
                    "prompt_tokens": 64,
                    "prompt_tokens_source": "engine_usage",
                    "prompt_chars": len(bench.build_prompt(2, "fixed-nonce", 0)),
                    "requests": 3,
                    "requests_ok": 3,
                    "errors": 0,
                    "warmup_requests": 1,
                    "warmup_errors": 0,
                    "prompts_sent": 4,
                    "unique_prompts": 4,
                    "in_flight_max": 1,
                    "warmup_in_flight_max": 1,
                    "output_tokens_total": 12,
                    "slo_pass": 3,
                    "slo_fail": 0,
                    "goodput": 1.0,
                    "completion_token_source": "engine_usage",
                    "metrics_delta": {
                        "available": True,
                        "replicas": 0,
                        "rows_added": 4,
                        "hit_rate_mean_new_rows": 0.85,
                        "pcie_share_mean_new_rows": 0.15,
                        "totals": {
                            "requests": 4,
                            "prompt_tokens": 256,
                            "reused": 0,
                            "output_tokens": 16,
                            "prompt_ms": 0.0,
                            "decode_ms": 0.0,
                            "drafts_offered": 0,
                            "drafts_accepted": 0,
                        },
                    },
                }
                for key, expected_val in expected_cell_exact.items():
                    self.assertEqual(cell[key], expected_val)

                self.assertEqual(cell["ttft_ms"]["count"], 3)
                self.assertEqual(cell["itl_ms"]["count"], 9)
                self.assertAlmostEqual(
                    cell["output_tok_s"],
                    cell["output_tokens_total"] / cell["elapsed_s"],
                )
                self.assertAlmostEqual(cell["request_rate"], 3.0 / cell["elapsed_s"])

                for offset, detail in enumerate(cell["request_detail"]):
                    self.assertEqual(set(detail), set(bench.REQUEST_KEYS))
                    self.assertEqual(detail["index"], offset + 1)
                    self.assertTrue(detail["ok"])
                    self.assertIsNone(detail["error_kind"])
                    self.assertIsNone(detail["error"])
                    self.assertEqual(detail["http_status"], 200)
                    self.assertEqual(detail["completion_tokens"], 4)
                    self.assertEqual(detail["completion_token_source"], "engine_usage")
                    self.assertEqual(detail["prompt_tokens"], 64)
                    self.assertEqual(detail["total_tokens"], 68)
                    self.assertEqual(detail["content_chunks"], 4)
                    self.assertEqual(detail["prompt_sha_prefix"], expected_shas[offset + 1])
                    self.assertEqual(len(detail["itl_ms"]), 3)

                arm = json.loads((arm_dir / "baseline-c1-r2.json").read_text(encoding="utf-8"))
                self.assertEqual(
                    arm["requests"],
                    {
                        "ok": 3,
                        "refused_429": 0,
                        "other_status": {},
                        "transport_error": 0,
                        "timed": 3,
                        "warmup": 1,
                    },
                )
        finally:
            server.close()

    def test_metrics_delta_available_when_keyed_lane_receives_bearer(self) -> None:
        """A lane requiring Bearer on /metrics yields an available delta without leaking key."""
        secret = "strata-secret-lane-key-987654"
        server = _LoopbackLaneServer(
            lambda _idx, _p, _l: (200, {}, b""),
            tokens=4,
            prompt_tokens=64,
            required_key=secret,
        )
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                key_path = _write_key_file(tmp, api_key=secret)
                report_path = tmp / "report.json"
                arm_dir = tmp / "arms"
                code, _out, _err = _run_cli(
                    [
                        "--port",
                        str(server.port),
                        "--key-file",
                        str(key_path),
                        "--concurrency",
                        "1",
                        "--prompt-repeat",
                        "2",
                        "--reps",
                        "2",
                        "--warmup",
                        "1",
                        "--label",
                        "keyed",
                        "--nonce",
                        "n-keyed",
                        "--json-out",
                        str(report_path),
                        "--arm-out",
                        str(arm_dir),
                    ]
                )
                self.assertEqual(code, 0)
                self.assertEqual(
                    server.metrics_auth_headers,
                    [f"Bearer {secret}", f"Bearer {secret}"],
                )

                report_text = report_path.read_text(encoding="utf-8")
                arm_text = (arm_dir / "keyed-c1-r2.json").read_text(encoding="utf-8")
                self.assertNotIn(secret, report_text)
                self.assertNotIn(secret, arm_text)

                report = json.loads(report_text)
                self.assertEqual(report["api_key_sha_prefix"], bench.sha_prefix(secret))
                cell = report["cells"][0]
                self.assertTrue(cell["metrics_before"]["available"])
                self.assertTrue(cell["metrics_after"]["available"])
                self.assertTrue(cell["metrics_delta"]["available"])
                self.assertEqual(cell["metrics_delta"]["totals"]["requests"], 3)

                arm = json.loads(arm_text)
                self.assertTrue(arm["metrics_before"]["available"])
                self.assertTrue(arm["metrics_after"]["available"])
                self.assertTrue(arm["metrics_delta"]["available"])
                self.assertEqual(arm["metrics_delta"]["totals"]["requests"], 3)
        finally:
            server.close()

    def test_metrics_delta_unavailable_without_key_names_key_file(self) -> None:
        """Without a key, no Authorization header is sent and 401 delta names --key-file."""
        secret = "strata-secret-lane-key-987654"
        server = _LoopbackLaneServer(
            lambda _idx, _p, _l: (200, {}, b""),
            tokens=4,
            prompt_tokens=64,
            required_key=secret,
            require_auth_on_post=False,
        )
        try:
            capture = bench.fetch_metrics(server.port)
            self.assertFalse(capture["available"])
            self.assertIn("401", capture["reason"])
            self.assertIn("--key-file", capture["reason"])
            self.assertNotIn(secret, capture["reason"])

            with tempfile.TemporaryDirectory() as tmp_dir:
                arm_dir = Path(tmp_dir) / "arms"
                cell = bench.run_cell(
                    f"http://127.0.0.1:{server.port}/v1/chat/completions",
                    "",
                    server.port,
                    label="nokey",
                    concurrency=1,
                    prompt_repeat=2,
                    reps=2,
                    warmup=0,
                    first_index=0,
                    timeout=10.0,
                    max_tokens=8,
                    nonce="n-nokey",
                    slo_ttft_ms=2000.0,
                    slo_itl_p99_ms=50.0,
                    arm_out=arm_dir,
                )
                self.assertEqual(server.metrics_auth_headers, [None, None, None])
                self.assertFalse(cell["metrics_delta"]["available"])
                self.assertIn("401", cell["metrics_delta"]["reason"])
                self.assertIn("--key-file", cell["metrics_delta"]["reason"])

                arm_text = (arm_dir / "nokey-c1-r2.json").read_text(encoding="utf-8")
                self.assertNotIn(secret, arm_text)
                arm = json.loads(arm_text)
                self.assertFalse(arm["metrics_delta"]["available"])
                self.assertIn("--key-file", arm["metrics_delta"]["reason"])
        finally:
            server.close()

    def test_metrics_delta_unavailable_when_key_rejected_omits_key(self) -> None:
        """A rejected key reports 401 naming --key-file and keeps the key out of outputs."""
        real_secret = "real-lane-secret-111111"
        wrong_secret = "wrong-lane-secret-222222"
        server = _LoopbackLaneServer(
            lambda _idx, _p, _l: (200, {}, b""),
            tokens=4,
            prompt_tokens=64,
            required_key=real_secret,
            require_auth_on_post=False,
        )
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                key_path = _write_key_file(tmp, api_key=wrong_secret)
                report_path = tmp / "report.json"
                arm_dir = tmp / "arms"
                code, _out, _err = _run_cli(
                    [
                        "--port",
                        str(server.port),
                        "--key-file",
                        str(key_path),
                        "--concurrency",
                        "1",
                        "--prompt-repeat",
                        "2",
                        "--reps",
                        "2",
                        "--warmup",
                        "0",
                        "--label",
                        "wrongkey",
                        "--nonce",
                        "n-wrong",
                        "--json-out",
                        str(report_path),
                        "--arm-out",
                        str(arm_dir),
                    ]
                )
                self.assertEqual(code, 0)
                self.assertEqual(
                    server.metrics_auth_headers,
                    [f"Bearer {wrong_secret}", f"Bearer {wrong_secret}"],
                )
                report_text = report_path.read_text(encoding="utf-8")
                arm_text = (arm_dir / "wrongkey-c1-r2.json").read_text(encoding="utf-8")
                self.assertNotIn(wrong_secret, report_text)
                self.assertNotIn(wrong_secret, arm_text)
                self.assertNotIn(real_secret, report_text)
                self.assertNotIn(real_secret, arm_text)

                report = json.loads(report_text)
                self.assertEqual(report["api_key_sha_prefix"], bench.sha_prefix(wrong_secret))
                cell = report["cells"][0]
                self.assertFalse(cell["metrics_delta"]["available"])
                self.assertIn("401", cell["metrics_delta"]["reason"])
                self.assertIn("--key-file", cell["metrics_delta"]["reason"])

                arm = json.loads(arm_text)
                self.assertFalse(arm["metrics_delta"]["available"])
                self.assertIn("--key-file", arm["metrics_delta"]["reason"])
        finally:
            server.close()


if __name__ == "__main__":
    unittest.main()
