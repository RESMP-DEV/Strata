from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socket import socket
from typing import Any, ClassVar

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "strata_telemetry_pull.py"
TOOL_SPEC = importlib.util.spec_from_file_location("strata_telemetry_pull", TOOL)
assert TOOL_SPEC is not None and TOOL_SPEC.loader is not None
telemetry_pull = importlib.util.module_from_spec(TOOL_SPEC)
sys.modules[TOOL_SPEC.name] = telemetry_pull
TOOL_SPEC.loader.exec_module(telemetry_pull)


def base_metrics() -> dict[str, Any]:
    return {
        "engine": {"expert_slots": 10240, "experts": 10240, "vram_free_mib": 4096},
        "config": {
            "max_context": 131072,
            "answer_room": False,
            "reasoning_budget_tokens": 0,
            "reasoning_entropy_stop": True,
            "dev_mode": False,
        },
        "totals": {
            "failed": 0,
            "refused": 0,
            "finish_reasons": {},
            "drafts_offered": 100,
            "drafts_accepted": 80,
            "entropy_stops": {"converged": 1, "loop": 0, "wandering": 0},
        },
        "conversation_cache": {
            "prompt_tokens": 10000,
            "reused_tokens": 8000,
            "evictions": 0,
        },
        "requests": [
            {
                "prompt_tokens": 4000,
                "reused": 3900,
                "entropy_stop": {"last": 0.01, "mean": 0.02},
            }
        ],
    }


HEALTH: dict[str, object] = {"loaded": True}
STATUS: dict[str, object] = {"loaded": True}
PROMETHEUS = """# HELP strata:vram_free_mib free VRAM
# TYPE strata:vram_free_mib gauge
strata:vram_free_mib 4096
# HELP strata:expert_slots_resident resident experts
# TYPE strata:expert_slots_resident gauge
strata:expert_slots_resident 10240
# HELP strata:outcomes_total outcomes
# TYPE strata:outcomes_total counter
strata:outcomes_total{outcome="ok"} 10
# HELP strata:finish_reasons_total finish reasons
# TYPE strata:finish_reasons_total counter
strata:finish_reasons_total{reason="stop"} 10
"""


def make_handler(payload: dict[str, Any]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body: dict[str, Any] | str
            if self.path == "/health":
                body = HEALTH
            elif self.path == "/v1/status":
                body = STATUS
            elif self.path == "/metrics":
                body = payload
            elif self.path == "/metrics/prometheus":
                body = PROMETHEUS
            else:
                self.send_error(404)
                return
            encoded = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    return Handler


def make_server(payload: dict[str, Any]) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", 0), make_handler(payload))


def run_tool(
    endpoint: str,
    output: Path,
    extra: list[str],
) -> tuple[int, dict[str, Any], list[str]]:
    command = [
        sys.executable,
        str(TOOL),
        "--endpoints",
        endpoint,
        "--timeout",
        "1",
        "--json",
        "--state-file",
        str(output / "state.json"),
        "--jsonl",
        str(output / "wire.jsonl"),
        *extra,
    ]
    process = subprocess.run(command, check=False, capture_output=True, text=True)
    return process.returncode, json.loads(process.stdout), command


def finding_checks(summary: dict[str, Any]) -> set[tuple[str, str]]:
    return {
        (finding["check"], finding["status"])
        for lane in summary["lanes"]
        for finding in lane["findings"]
    }


class TelemetryPullTestCase(unittest.TestCase):
    CLI_INVALID_ARGUMENTS: ClassVar[list[list[str]]] = [
        ["--endpoints", "http://a,,http://b"],
        ["--endpoints", ""],
        ["--endpoints", "ftp://example.invalid"],
        ["--endpoints", "http://a,http://a"],
        ["--endpoints", "http://127.0.0.1:1", "--timeout", "0"],
        ["--endpoints", "http://127.0.0.1:1", "--timeout", "-1"],
        ["--endpoints", "http://127.0.0.1:1", "--min-context", "-1"],
        ["--endpoints", "http://127.0.0.1:1", "--min-draft-accept", "-0.1"],
        ["--endpoints", "http://127.0.0.1:1", "--min-draft-accept", "1.5"],
    ]
    NEGATIVE_CONTROLS: ClassVar[list[tuple[Any, str, str]]] = [
        (
            lambda payload: payload["engine"].update(expert_slots=5000),
            "expert_residency",
            "fail",
        ),
        (
            lambda payload: payload["config"].update(max_context=16384),
            "config_drift",
            "fail",
        ),
        (
            lambda payload: payload["config"].update(reasoning_budget_tokens=256),
            "config_drift",
            "fail",
        ),
        (
            lambda payload: payload["config"].update(answer_room=True),
            "config_drift",
            "fail",
        ),
        (
            lambda payload: (
                payload["conversation_cache"].update(
                    prompt_tokens=4000,
                    reused_tokens=0,
                )
                or payload["requests"][0].update(reused=0)
            ),
            "prompt_cache_evictions",
            "warn",
        ),
        (
            lambda payload: payload["totals"].update(drafts_accepted=5),
            "mtp_draft_acceptance",
            "warn",
        ),
    ]

    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self._tmp_path = Path(self._temporary_directory.name)
        self._servers: list[ThreadingHTTPServer] = []
        self._threads: list[threading.Thread] = []

    def tearDown(self) -> None:
        for server, thread in zip(self._servers, self._threads, strict=True):
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
        self._temporary_directory.cleanup()

    def lane_factory(self, payload: dict[str, Any]) -> str:
        server = make_server(payload)
        self._servers.append(server)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self._threads.append(thread)
        return f"http://127.0.0.1:{server.server_port}"

    def assert_cli_rejects(self, argv: list[str]) -> None:
        with self.subTest(argv=argv):
            process = subprocess.run(
                [sys.executable, str(TOOL), *argv],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(process.returncode, 2)

    def assert_negative_control(
        self,
        mutation: Any,
        check: str,
        expected_status: str,
    ) -> None:
        with self.subTest(check=check, expected_status=expected_status):
            payload = base_metrics()
            mutation(payload)
            endpoint = self.lane_factory(payload)
            code, summary, _ = run_tool(
                endpoint,
                self._tmp_path,
                ["--strict", "--fail-on-warn"],
            )
            self.assertEqual(code, 1)
            self.assertIn((check, expected_status), finding_checks(summary))

    def assert_healthy_lane(self, full_schema: bool) -> None:
        with self.subTest(full_schema=full_schema):
            payload = base_metrics()
            if not full_schema:
                del payload["config"]
                del payload["totals"]["finish_reasons"]
            endpoint = self.lane_factory(payload)
            code, summary, _ = run_tool(endpoint, self._tmp_path, ["--strict"])
            self.assertEqual(code, 0)
            self.assertIs(summary["ok"], True)
            expected_lane_status = "pass" if full_schema else "unknown"
            self.assertEqual(summary["lanes"][0]["status"], expected_lane_status)
            self.assertTrue((self._tmp_path / "state.json").is_file())
            state = json.loads((self._tmp_path / "state.json").read_text())
            self.assertIs(state["ok"], True)
            self.assertTrue(state["command"])
            self.assertEqual(state["exit_code"], 0)
            self.assertEqual(state["payload"]["schema_version"], 1)
            jsonl_path = self._tmp_path / "wire.jsonl"
            envelope = json.loads(jsonl_path.read_text())
            self.assertEqual(envelope["kind"], "metric")
            self.assertIsInstance(envelope["seq"], int)
            self.assertIsInstance(envelope["ts_unix_ns"], int)
            self.assertEqual(envelope["fields"]["endpoint"], endpoint)
            if shutil.which("canary-wire"):
                rules_path = self._tmp_path / "rules.json"
                rules_path.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "rules": [
                                {
                                    "id": "seq_present",
                                    "field": "seq",
                                    "topic_prefix": "strata.telemetry.pull",
                                    "gte": 0,
                                    "severity": "warn",
                                }
                            ],
                        }
                    )
                )
                replay = subprocess.run(
                    [
                        "canary-wire",
                        "replay",
                        "--rules",
                        str(rules_path),
                        "--input",
                        str(jsonl_path),
                        "--state-out",
                        str(self._tmp_path / "wire-state.json"),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(replay.returncode, 0, replay.stderr)
                wire_state = json.loads((self._tmp_path / "wire-state.json").read_text())
                self.assertEqual(wire_state["envelopes_seen"], 1)
            self.assertEqual(state["command"][0], "strata_telemetry_pull.py")
            self.assertEqual(
                state["command"][1:],
                [
                    "--endpoints",
                    endpoint,
                    "--timeout",
                    "1",
                    "--json",
                    "--state-file",
                    str(self._tmp_path / "state.json"),
                    "--jsonl",
                    str(self._tmp_path / "wire.jsonl"),
                    "--strict",
                ],
            )

    def test_cli_usage_is_invalid(self) -> None:
        process = subprocess.run(
            [sys.executable, str(TOOL), "--endpoints", "not-a-url"],
            check=False,
            capture_output=True,
        )
        self.assertEqual(process.returncode, 2)

    def test_unreachable_lane_fails(self) -> None:
        with socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        code, summary, _ = run_tool(f"http://127.0.0.1:{port}", self._tmp_path, ["--strict"])
        self.assertEqual(code, 1)
        self.assertIn(("endpoint_error", "fail"), finding_checks(summary))

    def test_truncation_warn_and_fail_on_warn(self) -> None:
        payload = base_metrics()
        payload["totals"]["finish_reasons"] = {"length": 1, "stop": 1}
        payload["totals"]["failed"] = 1
        endpoint = self.lane_factory(payload)
        code, summary, _ = run_tool(endpoint, self._tmp_path, ["--strict"])
        self.assertEqual(code, 0)
        self.assertIn(("truncations_and_errors", "warn"), finding_checks(summary))
        code, summary, _ = run_tool(
            endpoint,
            self._tmp_path,
            ["--strict", "--fail-on-warn"],
        )
        self.assertEqual(code, 1)
        self.assertIn(("truncations_and_errors", "warn"), finding_checks(summary))

    def test_normal_finish_reasons_do_not_trigger_truncation_warn(self) -> None:
        payload = base_metrics()
        payload["totals"]["finish_reasons"] = {"stop": 10, "tool_calls": 2, "length": 0}
        endpoint = self.lane_factory(payload)
        code, summary, _ = run_tool(
            endpoint,
            self._tmp_path,
            ["--strict", "--fail-on-warn"],
        )
        self.assertEqual(code, 0)
        self.assertIn(("truncations_and_errors", "pass"), finding_checks(summary))

    def test_lane_metadata_is_captured(self) -> None:
        payload = base_metrics()
        lane = {
            "id": "lane-a",
            "role": "serve",
            "host": "b550",
            "gpu": "RTX 3090 Ti",
            "intended_clients": ["canary"],
            "warm_prefix": "warm",
            "notes": "primary lane",
        }
        HEALTH["lane"] = lane
        STATUS["lane"] = lane
        payload["lane"] = lane
        try:
            endpoint = self.lane_factory(payload)
            code, summary, _ = run_tool(endpoint, self._tmp_path, ["--strict"])
        finally:
            del HEALTH["lane"]
            del STATUS["lane"]
        self.assertEqual(code, 0)
        lane_report = summary["lanes"][0]
        self.assertEqual(lane_report["lane"], lane)
        state = json.loads((self._tmp_path / "state.json").read_text())
        self.assertEqual(state["payload"]["lanes"][0]["lane"], lane)
        envelope = json.loads((self._tmp_path / "wire.jsonl").read_text())
        self.assertEqual(
            envelope["tags"], {"service": "strata", "lane_id": "lane-a", "lane_role": "serve"}
        )

    def test_lane_metadata_is_absent_when_not_configured(self) -> None:
        payload = base_metrics()
        endpoint = self.lane_factory(payload)
        code, summary, _ = run_tool(endpoint, self._tmp_path, ["--strict"])
        self.assertEqual(code, 0)
        self.assertNotIn("lane", summary["lanes"][0])
        state = json.loads((self._tmp_path / "state.json").read_text())
        self.assertNotIn("lane", state["payload"]["lanes"][0])
        envelope = json.loads((self._tmp_path / "wire.jsonl").read_text())
        self.assertEqual(envelope["tags"], {"service": "strata"})

    def test_full_track1_contract(self) -> None:
        values, errors = telemetry_pull.parse_prometheus(PROMETHEUS)
        self.assertEqual(errors, [])
        self.assertEqual(values["strata:vram_free_mib"]["strata:vram_free_mib"], 4096)
        self.assertEqual(
            values["strata:outcomes_total"],
            {'strata:outcomes_total{outcome="ok"}': 10.0},
        )

    def test_prometheus_labels_spaces_and_timestamp(self) -> None:
        values, errors = telemetry_pull.parse_prometheus(
            'strata:finish_reasons_total{reason="long stop"} 10 1700000000000\n'
        )
        self.assertEqual(errors, [])
        self.assertEqual(
            values["strata:finish_reasons_total"][
                'strata:finish_reasons_total{reason="long stop"}'
            ],
            10.0,
        )

    def test_prometheus_escaped_labels(self) -> None:
        values, errors = telemetry_pull.parse_prometheus(
            'strata:outcomes_total{path="a\\"b\\\\c\\nd"} 3\n'
        )
        self.assertEqual(errors, [])
        series = list(values["strata:outcomes_total"])
        self.assertEqual(len(series), 1)
        self.assertEqual(values["strata:outcomes_total"][series[0]], 3.0)

    def test_jsonl_failure_does_not_leave_ok_state(self) -> None:
        jsonl_path = self._tmp_path / "wire.jsonl"
        jsonl_path.mkdir()
        process = subprocess.run(
            [
                sys.executable,
                str(TOOL),
                "--endpoints",
                "http://127.0.0.1:1",
                "--timeout",
                "1",
                "--state-file",
                str(self._tmp_path / "state.json"),
                "--jsonl",
                str(jsonl_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(process.returncode, 1)
        state = json.loads((self._tmp_path / "state.json").read_text())
        self.assertIs(state["ok"], False)
        self.assertEqual(state["exit_code"], 1)
        self.assertIsNotNone(state["error"])

    def test_fail_on_warn_without_strict_fails_on_warn(self) -> None:
        payload = base_metrics()
        payload["totals"]["finish_reasons"] = {"length": 1}
        endpoint = self.lane_factory(payload)
        code, summary, _ = run_tool(endpoint, self._tmp_path, ["--fail-on-warn"])
        self.assertEqual(code, 1)
        self.assertIn(("truncations_and_errors", "warn"), finding_checks(summary))

    def test_empty_conversation_cache_is_unknown(self) -> None:
        payload = base_metrics()
        payload["conversation_cache"] = {}
        endpoint = self.lane_factory(payload)
        code, summary, _ = run_tool(endpoint, self._tmp_path, [])
        self.assertEqual(code, 0)
        self.assertIn(("prompt_cache_evictions", "unknown"), finding_checks(summary))

    def test_missing_error_counters_are_unknown(self) -> None:
        payload = base_metrics()
        del payload["totals"]["failed"]
        del payload["totals"]["refused"]
        endpoint = self.lane_factory(payload)
        code, summary, _ = run_tool(endpoint, self._tmp_path, [])
        self.assertEqual(code, 0)
        self.assertIn(("truncations_and_errors", "unknown"), finding_checks(summary))

    def test_nan_counters_are_unknown(self) -> None:
        payload = base_metrics()
        payload["totals"]["failed"] = float("nan")
        payload["totals"]["refused"] = float("inf")
        endpoint = self.lane_factory(payload)
        code, summary, _ = run_tool(endpoint, self._tmp_path, [])
        self.assertEqual(code, 0)
        self.assertIn(("truncations_and_errors", "unknown"), finding_checks(summary))

    def test_large_prompt_with_missing_reuse_is_unknown(self) -> None:
        payload = base_metrics()
        del payload["requests"][0]["reused"]
        endpoint = self.lane_factory(payload)
        code, summary, _ = run_tool(endpoint, self._tmp_path, [])
        self.assertEqual(code, 0)
        self.assertIn(("prompt_cache_evictions", "unknown"), finding_checks(summary))


def make_cli_validation_test(argv: list[str]):
    def test(self: TelemetryPullTestCase) -> None:
        self.assert_cli_rejects(argv)

    test.__doc__ = f"Reject invalid CLI arguments: {argv!r}."
    return test


def make_negative_control_test(case: tuple[Any, str, str]):
    mutation, check, expected_status = case

    def test(self: TelemetryPullTestCase) -> None:
        self.assert_negative_control(mutation, check, expected_status)

    test.__doc__ = f"Control {check} remains {expected_status}."
    return test


def make_healthy_lane_test(full_schema: bool):
    def test(self: TelemetryPullTestCase) -> None:
        self.assert_healthy_lane(full_schema)

    test.__doc__ = f"Accept a {'full' if full_schema else 'partial'} healthy lane."
    return test


for index, arguments in enumerate(TelemetryPullTestCase.CLI_INVALID_ARGUMENTS):
    setattr(
        TelemetryPullTestCase,
        f"test_cli_validation_rejects_bad_inputs_{index}",
        make_cli_validation_test(arguments),
    )
for index, control in enumerate(TelemetryPullTestCase.NEGATIVE_CONTROLS):
    setattr(
        TelemetryPullTestCase,
        f"test_negative_control_{index}",
        make_negative_control_test(control),
    )
for full_schema in (True, False):
    setattr(
        TelemetryPullTestCase,
        f"test_healthy_lane_full_schema_{str(full_schema).lower()}",
        make_healthy_lane_test(full_schema),
    )
