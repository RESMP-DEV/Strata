from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socket import socket
from typing import Any

import pytest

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


HEALTH = {"loaded": True}
STATUS = {"loaded": True}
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
            encoded = (
                body.encode() if isinstance(body, str) else json.dumps(body).encode()
            )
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


@pytest.fixture()
def lane_factory() -> Iterator[Any]:
    servers: list[ThreadingHTTPServer] = []
    threads: list[threading.Thread] = []

    def create(payload: dict[str, Any]) -> str:
        server = make_server(payload)
        servers.append(server)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        threads.append(thread)
        return f"http://127.0.0.1:{server.server_port}"

    yield create
    for server, thread in zip(servers, threads, strict=True):
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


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


def test_cli_usage_is_invalid() -> None:
    process = subprocess.run(
        [sys.executable, str(TOOL), "--endpoints", "not-a-url"],
        check=False,
        capture_output=True,
    )
    assert process.returncode == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["--endpoints", "http://a,,http://b"],
        ["--endpoints", ""],
        ["--endpoints", "ftp://example.invalid"],
        ["--endpoints", "http://a,http://a"],
        ["--endpoints", "http://127.0.0.1:1", "--timeout", "0"],
        ["--endpoints", "http://127.0.0.1:1", "--timeout", "-1"],
        ["--endpoints", "http://127.0.0.1:1", "--min-context", "-1"],
        ["--endpoints", "http://127.0.0.1:1", "--min-draft-accept", "-0.1"],
        ["--endpoints", "http://127.0.0.1:1", "--min-draft-accept", "1.5"],
    ],
)
def test_cli_validation_rejects_bad_inputs(argv: list[str]) -> None:
    process = subprocess.run(
        [sys.executable, str(TOOL), *argv],
        check=False,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 2


def test_unreachable_lane_fails(tmp_path: Path) -> None:
    with socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    code, summary, _ = run_tool(f"http://127.0.0.1:{port}", tmp_path, ["--strict"])
    assert code == 1
    assert ("endpoint_error", "fail") in finding_checks(summary)


@pytest.mark.parametrize(
    ("mutation", "check", "expected_status"),
    [
        (lambda p: p["engine"].update(expert_slots=5000), "expert_residency", "fail"),
        (
            lambda p: p["config"].update(max_context=16384),
            "config_drift",
            "fail",
        ),
        (
            lambda p: p["config"].update(reasoning_budget_tokens=256),
            "config_drift",
            "fail",
        ),
        (lambda p: p["config"].update(answer_room=True), "config_drift", "fail"),
        (
            lambda p: p["conversation_cache"].update(
                prompt_tokens=4000,
                reused_tokens=0,
            )
            or p["requests"][0].update(reused=0),
            "prompt_cache_evictions",
            "warn",
        ),
        (
            lambda p: p["totals"].update(drafts_accepted=5),
            "mtp_draft_acceptance",
            "warn",
        ),
    ],
)
def test_negative_controls(
    tmp_path: Path,
    lane_factory: Any,
    mutation: Any,
    check: str,
    expected_status: str,
) -> None:
    payload = base_metrics()
    mutation(payload)
    endpoint = lane_factory(payload)
    code, summary, _ = run_tool(endpoint, tmp_path, ["--strict", "--fail-on-warn"])
    assert code == 1
    assert (check, expected_status) in finding_checks(summary)


@pytest.mark.parametrize("full_schema", [True, False])
def test_healthy_lane(
    tmp_path: Path,
    lane_factory: Any,
    full_schema: bool,
) -> None:
    payload = base_metrics()
    if not full_schema:
        del payload["config"]
        del payload["totals"]["finish_reasons"]
    endpoint = lane_factory(payload)
    code, summary, command = run_tool(endpoint, tmp_path, ["--strict"])
    assert code == 0
    assert summary["ok"] is True
    expected_lane_status = "pass" if full_schema else "unknown"
    assert summary["lanes"][0]["status"] == expected_lane_status
    assert (tmp_path / "state.json").is_file()
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["ok"] is True
    assert state["command"]
    assert state["exit_code"] == 0
    assert state["payload"]["schema_version"] == 1
    jsonl_path = tmp_path / "wire.jsonl"
    envelope = json.loads(jsonl_path.read_text())
    assert envelope["kind"] == "metric"
    assert isinstance(envelope["seq"], int)
    assert isinstance(envelope["ts_unix_ns"], int)
    assert envelope["fields"]["endpoint"] == endpoint
    if shutil.which("canary-wire"):
        rules_path = tmp_path / "rules.json"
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
                str(tmp_path / "wire-state.json"),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert replay.returncode == 0, replay.stderr
        assert json.loads((tmp_path / "wire-state.json").read_text())[
            "envelopes_seen"
        ] == 1
    assert state["command"][0] == "strata_telemetry_pull.py"
    assert state["command"][1:] == [
        "--endpoints",
        endpoint,
        "--timeout",
        "1",
        "--json",
        "--state-file",
        str(tmp_path / "state.json"),
        "--jsonl",
        str(tmp_path / "wire.jsonl"),
        "--strict",
    ]


def test_truncation_warn_and_fail_on_warn(
    tmp_path: Path,
    lane_factory: Any,
) -> None:
    payload = base_metrics()
    payload["totals"]["finish_reasons"] = {"length": 1, "stop": 1}
    payload["totals"]["failed"] = 1
    endpoint = lane_factory(payload)
    code, summary, _ = run_tool(endpoint, tmp_path, ["--strict"])
    assert code == 0
    assert ("truncations_and_errors", "warn") in finding_checks(summary)
    code, summary, _ = run_tool(
        endpoint,
        tmp_path,
        ["--strict", "--fail-on-warn"],
    )
    assert code == 1
    assert ("truncations_and_errors", "warn") in finding_checks(summary)


def test_full_track1_contract() -> None:
    values, errors = telemetry_pull.parse_prometheus(PROMETHEUS)
    assert errors == []
    assert values["strata:vram_free_mib"]["strata:vram_free_mib"] == 4096
    assert values["strata:outcomes_total"] == {
        'strata:outcomes_total{outcome="ok"}': 10.0
    }


def test_prometheus_labels_spaces_and_timestamp() -> None:
    values, errors = telemetry_pull.parse_prometheus(
        'strata:finish_reasons_total{reason="long stop"} 10 1700000000000\n'
    )
    assert errors == []
    assert values["strata:finish_reasons_total"][
        'strata:finish_reasons_total{reason="long stop"}'
    ] == 10.0


def test_prometheus_escaped_labels() -> None:
    values, errors = telemetry_pull.parse_prometheus(
        'strata:outcomes_total{path="a\\"b\\\\c\\nd"} 3\n'
    )
    assert errors == []
    series = list(values["strata:outcomes_total"])
    assert len(series) == 1
    assert values["strata:outcomes_total"][series[0]] == 3.0


def test_jsonl_failure_does_not_leave_ok_state(tmp_path: Path) -> None:
    jsonl_dir = tmp_path / "wire.jsonl"
    jsonl_dir.mkdir()
    process = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--endpoints",
            "http://127.0.0.1:1",
            "--timeout",
            "1",
            "--state-file",
            str(tmp_path / "state.json"),
            "--jsonl",
            str(jsonl_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 1
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["ok"] is False
    assert state["exit_code"] == 1
    assert state["error"] is not None


def test_fail_on_warn_without_strict_fails_on_warn(
    tmp_path: Path,
    lane_factory: Any,
) -> None:
    payload = base_metrics()
    payload["totals"]["finish_reasons"] = {"length": 1}
    endpoint = lane_factory(payload)
    code, summary, _ = run_tool(endpoint, tmp_path, ["--fail-on-warn"])
    assert code == 1
    assert ("truncations_and_errors", "warn") in finding_checks(summary)


def test_empty_conversation_cache_is_unknown(
    tmp_path: Path,
    lane_factory: Any,
) -> None:
    payload = base_metrics()
    payload["conversation_cache"] = {}
    endpoint = lane_factory(payload)
    code, summary, _ = run_tool(endpoint, tmp_path, [])
    assert code == 0
    assert ("prompt_cache_evictions", "unknown") in finding_checks(summary)


def test_missing_error_counters_are_unknown(
    tmp_path: Path,
    lane_factory: Any,
) -> None:
    payload = base_metrics()
    del payload["totals"]["failed"]
    del payload["totals"]["refused"]
    endpoint = lane_factory(payload)
    code, summary, _ = run_tool(endpoint, tmp_path, [])
    assert code == 0
    assert ("truncations_and_errors", "unknown") in finding_checks(summary)


def test_nan_counters_are_unknown(tmp_path: Path, lane_factory: Any) -> None:
    payload = base_metrics()
    payload["totals"]["failed"] = float("nan")
    payload["totals"]["refused"] = float("inf")
    endpoint = lane_factory(payload)
    code, summary, _ = run_tool(endpoint, tmp_path, [])
    assert code == 0
    assert ("truncations_and_errors", "unknown") in finding_checks(summary)


def test_large_prompt_with_missing_reuse_is_unknown(
    tmp_path: Path,
    lane_factory: Any,
) -> None:
    payload = base_metrics()
    del payload["requests"][0]["reused"]
    endpoint = lane_factory(payload)
    code, summary, _ = run_tool(endpoint, tmp_path, [])
    assert code == 0
    assert ("prompt_cache_evictions", "unknown") in finding_checks(summary)
