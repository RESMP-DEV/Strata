#!/usr/bin/env python3
"""Pull deterministic health and drift telemetry from Strata lanes.

Two output contracts are intentionally different:

* ``--state-file`` writes the ``telemetry-watch`` atomic snapshot shape
  ``{command, exit_code, ok, error, payload}`` (not the ``canary-wire``
  state schema).  It is a process receipt for ``harness-canary
  config_assert``.
* ``--jsonl`` appends envelopes that must conform to
  ``canary-wire schema envelope`` (``WireEnvelope``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import socket
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

SCHEMA_VERSION = 1
DEFAULT_ENDPOINTS = "http://127.0.0.1:18081,http://127.0.0.1:18082"
ENDPOINT_PATHS = ("/health", "/v1/status", "/metrics", "/metrics/prometheus")
WIRE_SCHEMA_VERSION = 1
EXPECTED_PROMETHEUS_METRICS = (
    "strata:finish_reasons_total",
    "strata:outcomes_total",
    "strata:expert_slots_resident",
    "strata:vram_free_mib",
)
LARGE_PROMPT_TOKENS = 3000


@dataclass(frozen=True)
class Args:
    endpoints: str
    state_file: Path | None
    jsonl: Path | None
    timeout: float
    min_context: int
    min_draft_accept: float
    fail_on_warn: bool
    strict: bool
    json: bool


class Finding:
    __slots__ = ("check", "details", "message", "status")

    def __init__(
        self,
        check: str,
        status: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.check = check
        self.status = status
        self.message = message
        self.details = details if details is not None else {}

    def as_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "status": self.status,
            "message": self.message,
            "details": self.details,
        }


def parse_args(argv: Sequence[str] | None = None) -> Args:
    parser = argparse.ArgumentParser(
        description=(
            "Pull Strata lane telemetry. --state-file writes the "
            "telemetry-watch snapshot {command, exit_code, ok, error, payload}; "
            "--jsonl appends canary-wire envelope records."
        )
    )
    parser.add_argument(
        "--endpoints",
        default=DEFAULT_ENDPOINTS,
        help="comma-separated lane base URLs (http/https, no empty segments)",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        help="atomic telemetry-watch snapshot {command, exit_code, ok, error, payload}",
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        help="append WireEnvelope JSONL records (canary-wire envelope schema)",
    )
    parser.add_argument("--timeout", type=float, default=5.0, help="HTTP timeout seconds")
    parser.add_argument("--min-context", type=int, default=131072)
    parser.add_argument("--min-draft-accept", type=float, default=0.30)
    parser.add_argument("--fail-on-warn", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--json", action="store_true")
    ns = parser.parse_args(argv)
    raw_segments = ns.endpoints.split(",")
    if any(not segment.strip() for segment in raw_segments):
        parser.error("--endpoints contains an empty segment")
    urls = [segment.strip() for segment in raw_segments]
    if len(urls) != len(set(urls)):
        parser.error("--endpoints contains duplicate URLs")
    if not urls:
        parser.error("--endpoints must contain at least one URL")
    for url in urls:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            parser.error(f"invalid endpoint URL: {url}")
    if not math.isfinite(ns.timeout) or ns.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if ns.min_context <= 0:
        parser.error("--min-context must be positive")
    if not math.isfinite(ns.min_draft_accept) or not 0.0 <= ns.min_draft_accept <= 1.0:
        parser.error("--min-draft-accept must be between 0 and 1")
    return Args(
        endpoints=ns.endpoints,
        state_file=ns.state_file,
        jsonl=ns.jsonl,
        timeout=ns.timeout,
        min_context=ns.min_context,
        min_draft_accept=ns.min_draft_accept,
        fail_on_warn=ns.fail_on_warn,
        strict=ns.strict,
        json=ns.json,
    )


def endpoint_list(raw: str) -> list[str]:
    return [segment.strip() for segment in raw.split(",")]


def fetch_text(url: str, timeout: float) -> str:
    request = Request(url, headers={"Accept": "*/*"})
    with urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise OSError(f"HTTP {response.status}")
        return response.read().decode("utf-8")


def _parse_labels(text: str, start: int) -> tuple[dict[str, str], int] | None:
    """Parse Prometheus labels beginning at ``text[start] == '{'``."""

    labels: dict[str, str] = {}
    index = start + 1
    length = len(text)
    while index < length:
        while index < length and text[index].isspace():
            index += 1
        if index < length and text[index] == "}":
            return labels, index + 1
        name_start = index
        while index < length and (text[index].isalnum() or text[index] in "_:"):
            index += 1
        name = text[name_start:index]
        while index < length and text[index].isspace():
            index += 1
        if not name or index >= length or text[index] != "=":
            return None
        index += 1
        while index < length and text[index].isspace():
            index += 1
        if index >= length or text[index] != '"':
            return None
        index += 1
        value_chars: list[str] = []
        while index < length:
            char = text[index]
            if char == "\\":
                index += 1
                if index >= length:
                    return None
                escape = text[index]
                value_chars.append(
                    {"n": "\n", "t": "\t", "\\": "\\", '"': '"'}.get(escape, "\\" + escape)
                )
                index += 1
                continue
            if char == '"':
                index += 1
                break
            value_chars.append(char)
            index += 1
        else:
            return None
        labels[name] = "".join(value_chars)
        while index < length and text[index].isspace():
            index += 1
        if index < length and text[index] == ",":
            index += 1
            continue
        if index < length and text[index] == "}":
            return labels, index + 1
        return None
    return None


def parse_prometheus(text: str) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Parse Prometheus exposition text.

    Returns metric family values plus labeled series values and a list of
    malformed-line errors. Optional trailing sample timestamps are parsed as
    timestamps, not values.
    """

    result: dict[str, dict[str, float]] = {}
    errors: list[str] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parsed = _parse_sample(line)
        if parsed is None:
            errors.append(f"line {line_number}: malformed sample")
            continue
        metric, labels, value, timestamp = parsed
        del timestamp
        series_key = metric + (
            "{" + ",".join(f'{k}="{v}"' for k, v in labels.items()) + "}" if labels else ""
        )
        result.setdefault(metric, {})[series_key] = value
    return result, errors


def _parse_sample(
    line: str,
) -> tuple[str, dict[str, str], float, int | None] | None:
    index = 0
    length = len(line)
    while index < length and (line[index].isalnum() or line[index] in "_:"):
        index += 1
    metric = line[:index]
    if not metric:
        return None
    labels: dict[str, str] = {}
    if index < length and line[index] == "{":
        parsed_labels = _parse_labels(line, index)
        if parsed_labels is None:
            return None
        labels, index = parsed_labels
    if index >= length or not line[index].isspace():
        return None
    remainder = line[index:].split()
    if not 1 <= len(remainder) <= 2:
        return None
    try:
        value = float(remainder[0])
    except ValueError:
        return None  # fallback-allowed: caller logs malformed value in errors[]
    if not math.isfinite(value):
        return None
    timestamp: int | None = None
    if len(remainder) == 2:
        try:
            timestamp = int(remainder[1])
        except ValueError:
            return None  # fallback-allowed: caller logs malformed timestamp in errors[]
    return metric, labels, value, timestamp


def number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return numeric


def add(
    findings: list[Finding],
    check: str,
    status: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> None:
    findings.append(Finding(check, status, message, details))


def evaluate_lane(
    endpoint: str,
    timeout: float,
    min_context: int,
    min_draft_accept: float,
    fail_on_warn: bool,
) -> dict[str, Any]:
    base = endpoint.rstrip("/")
    payloads: dict[str, Any] = {}
    findings: list[Finding] = []
    for path in ENDPOINT_PATHS:
        try:
            text = fetch_text(base + path, timeout)
        except (OSError, URLError, TimeoutError) as exc:
            payloads[path] = None
            findings.append(
                Finding(
                    "endpoint_error",
                    "fail",
                    f"{base + path} request failed",
                    {"error": str(exc)},
                )
            )
            continue
        if path == "/metrics/prometheus":
            payloads[path] = text
        else:
            try:
                payloads[path] = json.loads(text)
            except json.JSONDecodeError as exc:
                payloads[path] = None
                findings.append(
                    Finding(
                        "invalid_json",
                        "fail",
                        f"{base + path} returned invalid JSON",
                        {"error": str(exc)},
                    )
                )

    health = payloads.get("/health")
    metrics = payloads.get("/metrics")
    prometheus = payloads.get("/metrics/prometheus")
    lane = next(
        (
            payload.get("lane")
            for payload in payloads.values()
            if isinstance(payload, dict)
            and isinstance(payload.get("lane"), dict)
            and payload["lane"]
        ),
        None,
    )
    if isinstance(prometheus, str):
        prom_values, prom_errors = parse_prometheus(prometheus)
    else:
        prom_values, prom_errors = {}, []

    if not isinstance(health, dict):
        add(findings, "lane_reachable", "fail", f"{endpoint} /health is unavailable")
        add(
            findings,
            "model_loaded",
            "unknown",
            "model loaded state is unavailable because /health is missing or invalid",
            {"health_type": type(health).__name__},
        )
    else:
        loaded = health.get("loaded") is True
        add(
            findings,
            "lane_reachable",
            "pass" if loaded else "fail",
            "lane responded and model is loaded"
            if loaded
            else f"{endpoint} model loaded is not true",
            {"loaded": health.get("loaded")},
        )
        add(findings, "model_loaded", "pass" if loaded else "fail", "see lane_reachable")

    engine = metrics.get("engine") if isinstance(metrics, dict) else None
    if not isinstance(engine, dict):
        add(
            findings,
            "expert_residency",
            "unknown",
            "metrics.engine is missing",
        )
    else:
        slots = number(engine.get("expert_slots"))
        experts = number(engine.get("experts"))
        if slots is None or experts is None or experts <= 0:
            status = "unknown"
            message = "expert counts are missing"
        elif slots < experts:
            status = "fail"
            message = "resident expert slots are below configured experts"
        else:
            status = "pass"
            message = "expert residency is complete"
        add(
            findings,
            "expert_residency",
            status,
            message,
            {"expert_slots": slots, "experts": experts},
        )

    config = metrics.get("config") if isinstance(metrics, dict) else None
    if not isinstance(config, dict):
        add(
            findings,
            "config_drift",
            "unknown",
            "config is missing (pre-Track-1 lane)",
            {"required_fields": ["max_context", "answer_room", "reasoning_budget_tokens"]},
        )
    else:
        max_context = number(config.get("max_context"))
        budget = number(config.get("reasoning_budget_tokens"))
        answer_room = config.get("answer_room")
        missing = [
            key
            for key, value in (
                ("max_context", max_context),
                ("reasoning_budget_tokens", budget),
                ("answer_room", answer_room),
            )
            if value is None
        ]
        violations = []
        if max_context is not None and max_context < min_context:
            violations.append("max_context")
        if budget is not None and budget > 0:
            violations.append("reasoning_budget_tokens")
        if answer_room is True:
            violations.append("answer_room")
        if violations:
            status = "fail"
            message = "config drift detected"
        elif missing:
            status = "unknown"
            message = "config fields are missing"
        else:
            status = "pass"
            message = "configuration matches policy"
        add(
            findings,
            "config_drift",
            status,
            message,
            {
                "missing_fields": missing,
                "violations": violations,
                "config": config,
                "min_context": min_context,
            },
        )

    totals = metrics.get("totals") if isinstance(metrics, dict) else None
    if not isinstance(totals, dict):
        add(findings, "truncations_and_errors", "unknown", "totals are missing")
    else:
        failed = number(totals.get("failed"))
        refused = number(totals.get("refused"))
        finish_reasons = totals.get("finish_reasons")
        non_normal_reasons: dict[str, float] = {}
        if isinstance(finish_reasons, dict):
            for reason, raw_val in finish_reasons.items():
                val = number(raw_val)
                if (
                    str(reason) not in {"stop", "tool_calls", "eos"}
                    and val is not None
                    and val > 0
                ):
                    non_normal_reasons[str(reason)] = val
        elif isinstance(finish_reasons, list):
            for item in finish_reasons:
                if str(item) not in {"stop", "tool_calls", "eos"}:
                    non_normal_reasons[str(item)] = 1.0
        count = len(non_normal_reasons) if isinstance(finish_reasons, (dict, list)) else None
        violation = (
            (failed is not None and failed > 0)
            or (refused is not None and refused > 0)
            or bool(non_normal_reasons)
        )
        if failed is None or refused is None:
            status = "unknown"
            message = "error counters are missing or non-numeric"
        elif violation:
            status = "warn"
            message = "request failures or truncations observed"
        else:
            status = "pass"
            message = "no request failures or truncations observed"
        add(
            findings,
            "truncations_and_errors",
            status,
            message,
            {
                "failed": failed,
                "refused": refused,
                "finish_reasons": finish_reasons,
                "finish_reason_count": count,
                "treated_as_fail": fail_on_warn,
            },
        )

    cache = (
        metrics.get("conversation_cache")
        if isinstance(metrics, dict) and isinstance(metrics.get("conversation_cache"), dict)
        else None
    )
    requests = (
        metrics.get("requests")
        if isinstance(metrics, dict) and isinstance(metrics.get("requests"), list)
        else []
    )
    prompt_total = number(cache.get("prompt_tokens")) if cache else None
    reused_total = number(cache.get("reused_tokens")) if cache else None
    evictions = number(cache.get("evictions")) if cache else None
    cached_ratio = None
    if prompt_total is not None and prompt_total > 0 and reused_total is not None:
        cached_ratio = reused_total / prompt_total
    cache_countable = cache is not None and any(
        value is not None for value in (prompt_total, reused_total, evictions)
    )
    add(
        findings,
        "prompt_cache_evictions",
        "unknown" if not cache_countable else "pass",
        "conversation cache counters are missing"
        if not cache_countable
        else "cache counters collected",
        {"cached_ratio": cached_ratio, "evictions": evictions},
    )
    latest_large = None
    for request in reversed(requests):
        if not isinstance(request, dict):
            continue
        tokens = number(request.get("prompt_tokens"))
        if tokens is not None and tokens >= LARGE_PROMPT_TOKENS:
            latest_large = request
            break
    if latest_large is not None:
        reused = number(latest_large.get("reused"))
        if reused is None:
            add(
                findings,
                "prompt_cache_evictions",
                "unknown",
                "latest large prompt has missing or invalid reuse data",
                {
                    "prompt_tokens": latest_large.get("prompt_tokens"),
                    "reused": latest_large.get("reused"),
                },
            )
        elif reused == 0:
            add(
                findings,
                "prompt_cache_evictions",
                "warn",
                "latest large prompt had no cache reuse",
                {"prompt_tokens": latest_large.get("prompt_tokens"), "reused": 0},
            )

    drafts_offered = number(totals.get("drafts_offered")) if totals else None
    drafts_accepted = number(totals.get("drafts_accepted")) if totals else None
    acceptance = None
    if drafts_offered is not None and drafts_accepted is not None and drafts_offered > 0:
        acceptance = drafts_accepted / drafts_offered
    status = "unknown" if acceptance is None else "pass"
    violations: list[str] = []
    if (
        acceptance is not None
        and drafts_offered is not None
        and drafts_offered >= 50
        and acceptance < min_draft_accept
    ):
        violations.append("acceptance_below_minimum")
    if (
        drafts_accepted is not None
        and drafts_offered is not None
        and drafts_offered > 0
        and drafts_accepted > drafts_offered
    ):
        violations.append("accepted_exceeds_offered")
    if violations:
        status = "warn"
    add(
        findings,
        "mtp_draft_acceptance",
        status,
        "draft acceptance collected" if acceptance is not None else "draft counters missing",
        {
            "drafts_accepted": drafts_accepted,
            "drafts_offered": drafts_offered,
            "acceptance": acceptance,
            "min_draft_accept": min_draft_accept,
            "violations": violations,
        },
    )

    entropy = totals.get("entropy_stops") if totals else None
    latest_entropy = None
    for request in reversed(requests):
        if isinstance(request, dict) and isinstance(request.get("entropy_stop"), dict):
            latest_entropy = request["entropy_stop"]
            break
    if not isinstance(entropy, dict):
        add(findings, "entropy_stops", "unknown", "entropy_stops are missing")
    else:
        add(
            findings,
            "entropy_stops",
            "pass",
            "entropy stop counters collected",
            {
                "converged": entropy.get("converged"),
                "loop": entropy.get("loop"),
                "wandering": entropy.get("wandering"),
                "latest_h_bits": latest_entropy.get("last") if latest_entropy else None,
                "latest_mean_h_bits": latest_entropy.get("mean") if latest_entropy else None,
            },
        )

    if not prom_values:
        add(
            findings,
            "prometheus_contract",
            "unknown",
            "Prometheus metrics are missing or empty",
            {"errors": prom_errors},
        )
    else:
        missing = [name for name in EXPECTED_PROMETHEUS_METRICS if name not in prom_values]
        present = {
            name: prom_values.get(name, {})
            for name in EXPECTED_PROMETHEUS_METRICS
            if name in prom_values
        }
        if prom_errors:
            status = "warn"
            message = "Prometheus text contains malformed samples"
        elif missing:
            status = "warn" if len(missing) < len(EXPECTED_PROMETHEUS_METRICS) else "unknown"
            message = "expected Prometheus metrics are missing"
        else:
            status = "pass"
            message = "Prometheus text parsed"
        add(
            findings,
            "prometheus_contract",
            status,
            message,
            {
                "expected_metrics_present": present,
                "expected_metrics_missing": missing,
                "all_metrics": sorted(prom_values),
                "errors": prom_errors,
            },
        )

    statuses = {finding.status for finding in findings}
    if "fail" in statuses:
        lane_status = "fail"
    elif "warn" in statuses:
        lane_status = "warn"
    elif "unknown" in statuses:
        lane_status = "unknown"
    else:
        lane_status = "pass"
    report = {
        "endpoint": endpoint,
        "status": lane_status,
        "findings": [finding.as_dict() for finding in findings],
        "payloads": payloads,
    }
    if lane is not None:
        report["lane"] = lane
    return report


def worst_status(lanes: Sequence[Mapping[str, Any]]) -> str:
    values = {str(lane.get("status")) for lane in lanes}
    for status in ("fail", "warn", "unknown", "pass"):
        if status in values:
            return status
    return "unknown"


def atomic_write(path: Path, payload: Mapping[str, Any]) -> None:
    parent = path.parent if str(path.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=parent, prefix=path.name + ".", delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, separators=(",", ":"), sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        directory_fd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            with contextlib.suppress(FileNotFoundError):
                temporary.unlink()


def next_sequence(path: Path) -> int:
    if not path.exists():
        return 1
    last_seq = 0
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                envelope = json.loads(line)
            except json.JSONDecodeError:
                break
            seq = envelope.get("seq")
            if isinstance(seq, int):
                last_seq = max(last_seq, seq)
    return last_seq + 1


def append_envelopes(
    path: Path,
    lanes: Sequence[Mapping[str, Any]],
    seq_start: int,
) -> None:
    host = socket.gethostname()
    timestamp_ns = time.time_ns()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for offset, lane in enumerate(lanes):
            tags = {"service": "strata"}
            lane_meta = lane.get("lane")
            if isinstance(lane_meta, dict):
                lane_id = lane_meta.get("id")
                lane_role = lane_meta.get("role")
                if isinstance(lane_id, str):
                    tags["lane_id"] = lane_id
                if isinstance(lane_role, str):
                    tags["lane_role"] = lane_role
            envelope = {
                "host": host,
                "kind": "metric",
                "producer": "strata-telemetry-pull",
                "schema_version": WIRE_SCHEMA_VERSION,
                "seq": seq_start + offset,
                "topic": "strata.telemetry.pull",
                "ts_unix_ns": timestamp_ns,
                "fields": {
                    "endpoint": lane.get("endpoint"),
                    "status": lane.get("status"),
                    "findings": lane.get("findings", []),
                },
                "tags": tags,
            }
            handle.write(json.dumps(envelope, separators=(",", ":"), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def run(args: Args) -> tuple[int, dict[str, Any]]:
    lanes = []
    for endpoint in endpoint_list(args.endpoints):
        lanes.append(
            evaluate_lane(
                endpoint,
                args.timeout,
                args.min_context,
                args.min_draft_accept,
                args.fail_on_warn,
            )
        )
    status = worst_status(lanes)
    has_fail = status == "fail"
    has_warn = status == "warn"
    ok = not has_fail and not (args.fail_on_warn and has_warn)
    counts = {
        finding_status: sum(
            finding["status"] == finding_status
            for lane in lanes
            for finding in lane["findings"]
        )
        for finding_status in ("pass", "unknown", "warn", "fail")
    }
    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "endpoints": endpoint_list(args.endpoints),
        "status": status,
        "ok": ok,
        "counts": counts,
        "lanes": lanes,
    }
    state = {
        "command": [str(Path(sys.argv[0]).name), *sys.argv[1:]],
        "exit_code": 0 if ok else 1,
        "ok": ok,
        "error": None,
        "payload": summary,
    }
    if args.jsonl is not None:
        try:
            append_envelopes(args.jsonl, lanes, next_sequence(args.jsonl))
        except OSError as exc:
            state = {
                "command": [str(Path(sys.argv[0]).name), *sys.argv[1:]],
                "exit_code": 1,
                "ok": False,
                "error": f"failed to append JSONL envelopes: {exc}",
                "payload": summary,
            }
    if args.state_file is not None:
        atomic_write(args.state_file, state)
    return 0 if state["ok"] else 1, summary


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    exit_code, summary = run(args)
    if args.json:
        print(json.dumps(summary, separators=(",", ":"), sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
