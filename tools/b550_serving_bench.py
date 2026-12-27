#!/usr/bin/env python3
"""Closed-loop serving benchmark for a Strata Qwen4-35B-A3B lane on the B550 host.

The single-request harness (tools/b550_hillclimb.py) measures one request at concurrency 1
with a fixed prompt and reports a median millisecond per output token. That cannot measure
serving: at concurrency 1 a top-8 MoE activates 8 experts per layer with zero contention,
while at C=2 to 4 the union of the active experts per step grows toward 8*C, the expert cache
misses more, and the bottleneck moves to those misses over PCIe. This harness therefore
sweeps concurrency and prompt length and reports the tail, not a median.

What is measured
================
* TTFT: the milliseconds from sending the request to reading the first content delta off the
  socket. The role chunk the server sends straight away carries no content and says nothing
  about the engine's speed, so it does not start the clock.
* ITL (inter-token latency): the interval between successive content deltas. The interval
  from the send to the first delta is the TTFT and is NOT an ITL sample; a request with one
  content delta therefore has no ITL sample at all.
* Cell ITL percentiles: the pool of every ITL sample of every timed request in the cell.
* Cell goodput: the fraction of the cell's timed requests that met BOTH SLO thresholds,
  that is TTFT <= --slo-ttft-ms and the request's own ITL p99 <= --slo-itl-p99-ms. A failed
  request has no TTFT and never passes; a request with no ITL sample has nothing to violate
  and passes the ITL condition. The denominator is every timed request of the cell, so a
  failing request lowers the goodput.
* Output tokens per second: the cell's completion tokens (the engine's usage figure when it
  sends one, otherwise the number of content deltas) divided by the cell's timed seconds.
* Request rate: the cell's timed requests divided by the cell's timed seconds.

Every request carries its own prompt (the nonce and the request index in front of the
repeated context), so the engine's prefix cache cannot serve a repeated prefix and the
prefill each request pays for is the one the cell is measuring. The cell records how many
distinct prompts it sent.

The client clock is time.perf_counter() read at the moment a line leaves the socket, so
every timestamp is a client-side arrival time. If the server coalesces several SSE events
into one write the client sees them arrive together, and the reported ITL says so: this
measures what the client experienced, not what the engine did between events.

The cell also captures GET /metrics before and after the cell and records the deltas
(replica count, the expert-cache hit rate, the share of the routed experts that came over
PCIe, and the server's totals). The capture spans the whole cell, warmup included. A lane
that does not serve /metrics is not a failure: the capture is recorded as unavailable with
the reason.

Run commands
============
Copy the file to the GPU host and run it there, against a lane that is already listening:

    scp tools/b550_serving_bench.py b550-zt:/tmp/b550_serving_bench.py

    ssh b550-zt 'python3 /tmp/b550_serving_bench.py --port 18081 \
        --key-file /home/kearm/strata-scratch/qwen4-35b/server.json \
        --concurrency 1,2,4 --prompt-repeat 12,100 --reps 8 --warmup 2 \
        --label b550-sweep --json-out /tmp/b550-sweep.json'

The JSON report goes to stdout when --json-out is absent and is always written to the
--json-out path when it is given; the compact human line of every cell goes to stderr, so
`... 2>cells.txt | jq .cells[0]` reads one and the machine report the other.

Self test (no GPU host needed; it runs the whole path against a fake loopback server):

    python3 tools/b550_serving_bench.py --selftest

Exit codes: 0 every timed request succeeded, 1 at least one request or cell failed,
2 a usage or key-file error.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import hashlib
import http.client
import http.server
import io
import json
import math
import re
import secrets
import statistics
import sys
import tempfile
import threading
import time
import unittest.mock
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

HOST = "127.0.0.1"
MODEL = "qwen4-35b-a3b-strata"
ENDPOINT_PATH = "/v1/chat/completions"
METRICS_PATH = "/metrics"
SCHEMA = "strata-b550-serving-bench-v1"
ARM_RESULT_SCHEMA = "strata-b550-arm-result-v1"

DEFAULT_SLO_TTFT_MS = 2000.0
DEFAULT_SLO_ITL_P99_MS = 50.0
DEFAULT_TIMEOUT_S = 300.0
DEFAULT_MAX_TOKENS = 256
DEFAULT_REPS = 8
DEFAULT_WARMUP = 2
METRICS_TIMEOUT_S = 5.0
ERROR_BODY_LIMIT = 2000
KEY_SHA_PREFIX_LEN = 12

TOTAL_KEYS = (
    "requests",
    "prompt_tokens",
    "reused",
    "output_tokens",
    "prompt_ms",
    "decode_ms",
    "drafts_offered",
    "drafts_accepted",
)

REPORT_KEYS = (
    "schema",
    "label",
    "generated_at",
    "host",
    "port",
    "model",
    "api_key_sha_prefix",
    "nonce",
    "reps",
    "warmup",
    "timeout_s",
    "max_tokens",
    "slo",
    "definitions",
    "cells",
)

CELL_KEYS = (
    "label",
    "concurrency",
    "prompt_repeat",
    "prompt_tokens",
    "prompt_tokens_source",
    "prompt_chars",
    "timestamp",
    "started_at",
    "ended_at",
    "elapsed_s",
    "requests",
    "requests_ok",
    "errors",
    "warmup_requests",
    "warmup_errors",
    "prompts_sent",
    "unique_prompts",
    "in_flight_max",
    "warmup_in_flight_max",
    "ttft_ms",
    "itl_ms",
    "output_tokens_total",
    "output_tok_s",
    "request_rate",
    "slo_pass",
    "slo_fail",
    "goodput",
    "completion_token_source",
    "metrics_before",
    "metrics_after",
    "metrics_delta",
    "request_detail",
)

REQUEST_KEYS = (
    "index",
    "ok",
    "error_kind",
    "error",
    "http_status",
    "ttft_ms",
    "itl_ms",
    "itl_p50_ms",
    "itl_p99_ms",
    "wall_ms",
    "completion_tokens",
    "completion_token_source",
    "prompt_tokens",
    "total_tokens",
    "content_chunks",
    "prompt_sha_prefix",
    "served_model",
    "engine_timings",
    "usage",
)

ARM_RESULT_KEYS = (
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
)

ARM_REQUEST_COUNT_KEYS = (
    "ok",
    "refused_429",
    "other_status",
    "transport_error",
    "timed",
    "warmup",
)

CONTROL_SENTENCE = (
    "The Strata serving lane is a local inference host that keeps a mixture-of-experts model "
    "resident on a consumer graphics card and answers chat completions over a loopback HTTP API. "
)
CONTROL_TASK = (
    "Using that context, write a detailed engineering note of at least 300 words describing how "
    "the serving host is organised, how requests are scheduled across the resident expert cache, "
    "and which measurement levers matter for decode speed. Do not stop early; write the full note."
)

METRIC_DEFINITIONS = {
    "ttft_ms": "milliseconds from the request send to the first content delta read off the socket",
    "itl_ms": "the gap between successive content deltas; the send-to-first-delta gap is the TTFT "
    "and is not an ITL sample",
    "itl_percentiles": "the pool of every ITL sample of every timed request in the cell",
    "goodput": "the fraction of the cell's timed requests that met both SLO thresholds (TTFT at or "
    "under slo_ttft_ms and the request's own ITL p99 at or under slo_itl_p99_ms); a failed request "
    "never passes and is still in the denominator",
    "output_tok_s": "the cell's completion tokens divided by the cell's timed elapsed seconds",
    "request_rate": "the cell's timed requests divided by the cell's timed elapsed seconds",
    "in_flight_max": "the highest number of requests the client had open at the same time in the "
    "cell's timed phase",
    "metrics_delta": "the change of the server's /metrics over the whole cell, warmup included",
}


@dataclasses.dataclass
class RequestSample:
    """One request's client-side measurements."""

    index: int
    ok: bool = False
    error_kind: str | None = None
    error: str | None = None
    http_status: int | None = None
    ttft_ms: float | None = None
    itl_ms: list[float] = dataclasses.field(default_factory=list)
    wall_ms: float | None = None
    completion_tokens: int | None = None
    completion_token_source: str | None = None
    prompt_tokens: int | None = None
    total_tokens: int | None = None
    content_chunks: int = 0
    prompt_sha_prefix: str | None = None
    served_model: str | None = None
    engine_timings: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None
    retry_after_s: float | None = None


def build_prompt(repeat: int, nonce: str, index: int) -> str:
    """The control prompt of one request: the nonce and the request index in front of the
    repeated context, then the task.

    The nonce and the index lead the prompt on purpose. The engine's prompt cache keys on a
    prefix, so a shared prefix would let every request after the first skip the prefill the
    first one paid for, and the cell would measure the cache instead of the server.
    """
    return f"{nonce}-i{index}: " + CONTROL_SENTENCE * repeat + CONTROL_TASK


def build_body(prompt: str, max_tokens: int) -> dict[str, Any]:
    """The request body: a streamed, greedy chat completion with thinking off and usage."""
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def sha_prefix(text: str) -> str:
    """A short, stable digest of a text, so two runs can be compared without the text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:KEY_SHA_PREFIX_LEN]


def read_api_key(path: str) -> tuple[str, str]:
    """The lane's key from its server config, and a sha256 prefix of it (the key is never
    printed)."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    try:
        config = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    key = config.get("api_key")
    if isinstance(key, list):  # a lane may carry several valid keys
        key = key[0] if key else None
    if not isinstance(key, str) or not key:
        raise ValueError(f'{path} has no "api_key" string')
    return key, sha_prefix(key)


def parse_int_list(raw: str, flag: str) -> list[int]:
    """Parse a comma-separated list of positive integers."""
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"{flag} needs at least one value")
    values: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as exc:
            raise ValueError(f"{flag} has a non-integer value: {part!r}") from exc
        if value < 1:
            raise ValueError(f"{flag} values must be at least 1 (got {value})")
        values.append(value)
    return values


def percentile(samples: Sequence[float], quantile: float) -> float | None:
    """The quantile of `samples` (quantile in [0,1]) by linear interpolation between the two
    nearest ranks, the rule numpy's default 'linear' method uses.

    The rank position is `quantile * (n - 1)`; the two neighbouring order statistics are mixed
    by the fractional part. An empty sample has no quantile.
    """
    if not samples:
        return None
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    position = quantile * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(samples: Sequence[float]) -> dict[str, float | int | None]:
    """The distribution of one sample series: the count, the mean, the extremes and the
    p50, p95 and p99."""
    if not samples:
        return {
            "count": 0,
            "mean": None,
            "min": None,
            "max": None,
            "p50": None,
            "p95": None,
            "p99": None,
        }
    ordered = sorted(samples)
    return {
        "count": len(ordered),
        "mean": statistics.fmean(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "p50": percentile(ordered, 0.50),
        "p95": percentile(ordered, 0.95),
        "p99": percentile(ordered, 0.99),
    }


def inter_token_intervals(timestamps: Sequence[float]) -> list[float]:
    """The gaps between successive content arrivals.

    The first arrival is the TTFT and is not an interval: the list holds the gap between
    token 1 and token 2, token 2 and token 3, and so on. One arrival gives no interval.
    """
    return [later - earlier for earlier, later in zip(timestamps, timestamps[1:], strict=False)]


def _extract_prompt(body: dict[str, Any]) -> str | None:
    """The user prompt string of a chat completion body, if it has one."""
    messages = body.get("messages")
    if isinstance(messages, list) and messages:
        first = messages[0]
        if isinstance(first, dict) and isinstance(first.get("content"), str):
            return first["content"]
    return None


def _utc_now() -> str:
    """The current UTC time as an ISO-8601 string."""
    stamp = datetime.datetime.now(datetime.timezone.utc)
    return stamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_retry_after(headers: Any) -> float | None:
    """Parse a numeric Retry-After header in seconds, or return None."""
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def measure_request(
    url: str,
    key: str,
    body: dict[str, Any],
    timeout: float,
    index: int,
) -> RequestSample:
    """Issue one streamed chat completion and time it from the client side.

    The record carries the time to the first content delta (TTFT), every gap between
    successive content deltas (the ITL samples), the total wall time, the completion token
    count (the engine's usage figure when it sends one, otherwise the number of content
    deltas the client saw) and the usage chunk itself.

    On failure `ok` is False and `error_kind` names the kind: refused_429 (HTTP 429),
    unauthorized (HTTP 401), http_error (any other non-200 status), timeout,
    connection_error, stream_error (an error object inside the stream) or
    protocol_error (a malformed chunk).
    """
    sample = RequestSample(index=index)
    prompt_text = _extract_prompt(body)
    if prompt_text is not None:
        sample.prompt_sha_prefix = sha_prefix(prompt_text)
    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Authorization": "Bearer " + key,
        },
    )
    arrivals: list[float] = []
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", None)
            if status is None and hasattr(response, "getcode"):
                status = response.getcode()
            sample.http_status = status
            if status != 200:
                if status == 429:
                    sample.error_kind = "refused_429"
                    sample.retry_after_s = _parse_retry_after(getattr(response, "headers", None))
                elif status == 401:
                    sample.error_kind = "unauthorized"
                else:
                    sample.error_kind = "http_error"
                body_text = ""
                if hasattr(response, "read"):
                    with contextlib.suppress(OSError, ValueError):
                        body_text = response.read().decode("utf-8", "replace")[:ERROR_BODY_LIMIT]
                sample.error = f"HTTP {status}: {body_text}"
            else:
                _read_stream(response, sample, arrivals)
                if sample.error_kind is None:
                    sample.ok = True
    except urllib.error.HTTPError as exc:  # an HTTPError is an URLError: catch it first
        sample.http_status = exc.code
        if exc.code == 429:
            sample.error_kind = "refused_429"
            sample.retry_after_s = _parse_retry_after(getattr(exc, "headers", None))
        elif exc.code == 401:
            sample.error_kind = "unauthorized"
        else:
            sample.error_kind = "http_error"
        sample.error = f"HTTP {exc.code}: {_read_error_body(exc)}"
        with contextlib.suppress(Exception):
            exc.close()
    except TimeoutError:
        sample.error_kind = "timeout"
        sample.error = f"the request did not finish within {timeout:g}s"
    except urllib.error.URLError as exc:
        reason = exc.reason
        sample.error_kind = "timeout" if isinstance(reason, TimeoutError) else "connection_error"
        sample.error = str(reason)
    except (http.client.HTTPException, OSError) as exc:
        sample.error_kind = "connection_error"
        sample.error = str(exc) or type(exc).__name__
    ended = time.perf_counter()
    sample.wall_ms = (ended - started) * 1000.0
    if sample.http_status == 200:
        if arrivals:
            sample.ttft_ms = (arrivals[0] - started) * 1000.0
            sample.itl_ms = [value * 1000.0 for value in inter_token_intervals(arrivals)]
        sample.content_chunks = len(arrivals)
        if sample.ok or sample.content_chunks > 0 or sample.usage is not None:
            _apply_usage(sample)
    return sample


def _read_stream(response: Any, sample: RequestSample, arrivals: list[float]) -> None:
    """Read the SSE stream, timestamping every content delta as it arrives.

    A content delta is the first thing the engine says about the answer. The role chunk the
    server sends straight away carries no content, so it neither starts the clock nor ends
    the stream.
    """
    while True:
        raw = response.readline()
        if not raw:
            break
        arrived = time.perf_counter()
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue  # an SSE comment (a keep-alive) or a blank line
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except ValueError:
            sample.error_kind = "protocol_error"
            sample.error = "malformed SSE chunk: " + data[:200]
            break
        if not isinstance(chunk, dict):
            continue
        if chunk.get("model"):
            sample.served_model = str(chunk["model"])
        if chunk.get("error"):
            sample.error_kind = "stream_error"
            sample.error = json.dumps(chunk["error"])[:ERROR_BODY_LIMIT]
            break
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                continue
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if not piece:
                continue  # the role chunk carries no content yet
            arrivals.append(arrived)
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            sample.usage = usage
        timings = chunk.get("timings") or chunk.get("server_timings")
        if isinstance(timings, dict):
            sample.engine_timings = timings


def _apply_usage(sample: RequestSample) -> None:
    """Take the completion token count from the engine's usage chunk, or fall back to the
    number of content deltas the client saw."""
    usage = sample.usage or {}
    completion = usage.get("completion_tokens")
    if isinstance(completion, int) and not isinstance(completion, bool) and completion >= 0:
        sample.completion_tokens = completion
        sample.completion_token_source = "engine_usage"
    else:
        sample.completion_tokens = sample.content_chunks
        sample.completion_token_source = "content_chunks"
    prompt_tokens = usage.get("prompt_tokens")
    if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
        sample.prompt_tokens = prompt_tokens
    total = usage.get("total_tokens")
    if isinstance(total, int) and not isinstance(total, bool):
        sample.total_tokens = total


def _read_error_body(exc: urllib.error.HTTPError) -> str:
    """The error body of a failed request, trimmed."""
    try:
        return exc.read().decode("utf-8", "replace")[:ERROR_BODY_LIMIT]
    except (OSError, ValueError):
        return ""


def run_closed_loop(
    url: str,
    key: str,
    *,
    total: int,
    concurrency: int,
    timeout: float,
    max_tokens: int,
    prompt_repeat: int,
    nonce: str,
    first_index: int,
) -> tuple[list[RequestSample], int]:
    """Run `total` requests with exactly `concurrency` of them in flight at any moment.

    Each worker thread owns one slot: it issues its next request as soon as the previous one
    completes, so the offered load never drops below the concurrency level while the phase
    runs. The requests are handed out from a shared counter, so every request gets its own
    index and therefore its own prompt.

    Returns the samples in request-index order and the highest number of requests the client
    had open at the same time.
    """
    samples: list[RequestSample] = []
    samples_lock = threading.Lock()
    counter_lock = threading.Lock()
    state_lock = threading.Lock()
    next_index = first_index
    in_flight = 0
    in_flight_max = 0

    def worker() -> None:
        nonlocal next_index, in_flight, in_flight_max
        while True:
            with counter_lock:
                if next_index >= first_index + total:
                    return
                index = next_index
                next_index += 1
            body = build_body(build_prompt(prompt_repeat, nonce, index), max_tokens)
            with state_lock:
                in_flight += 1
                in_flight_max = max(in_flight_max, in_flight)
            try:
                sample = measure_request(url, key, body, timeout, index)
            finally:
                with state_lock:
                    in_flight -= 1
            with samples_lock:
                samples.append(sample)

    workers = [
        threading.Thread(target=worker, name=f"bench-{slot}", daemon=True)
        for slot in range(concurrency)
    ]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()
    samples.sort(key=lambda sample: sample.index)
    return samples, in_flight_max


def slo_pass(sample: RequestSample, slo_ttft_ms: float, slo_itl_p99_ms: float) -> bool:
    """Whether one request met both SLO thresholds.

    The TTFT must be at or under the threshold. The ITL condition uses the request's own ITL
    p99: it must be at or under the threshold, and a request with no ITL sample at all (one
    content delta) has nothing to violate, so it holds. A failed request has no TTFT and
    never passes.
    """
    if sample.ttft_ms is None or sample.ttft_ms > slo_ttft_ms:
        return False
    itl_p99 = percentile(sample.itl_ms, 0.99)
    return itl_p99 is None or itl_p99 <= slo_itl_p99_ms


def _metrics_http_error_reason(status: int, key: str | None) -> str:
    """Format the unavailability reason for a non-200 /metrics HTTP status."""
    if status == 401:
        detail = "the key from --key-file was rejected" if key else "--key-file was absent"
        return f"http 401: lane requires a key and {detail}"
    return f"http {status}"


def fetch_metrics(
    port: int,
    timeout: float = METRICS_TIMEOUT_S,
    key: str | None = None,
) -> dict[str, Any]:
    """GET /metrics from the lane and summarise it. It never raises and never fails a cell.

    The lane's /metrics answers JSON with the engine's state, the per-request history (each
    row carries the expert-cache hit rate and the share of the routed experts that came over
    PCIe) and the totals. A lane that does not serve /metrics is recorded as unavailable
    with the reason. When `key` is given, it is sent as a Bearer credential.
    """
    url = f"http://{HOST}:{port}{METRICS_PATH}"
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", None)
            if status is None and hasattr(response, "getcode"):
                status = response.getcode()
            if status is not None and status != 200:
                return {
                    "available": False,
                    "reason": _metrics_http_error_reason(status, key),
                    "captured_at": _utc_now(),
                }
            raw = response.read()
    except urllib.error.HTTPError as exc:
        code = exc.code
        with contextlib.suppress(Exception):
            exc.close()
        return {
            "available": False,
            "reason": _metrics_http_error_reason(code, key),
            "captured_at": _utc_now(),
        }
    except OSError as exc:
        return {"available": False, "reason": str(exc), "captured_at": _utc_now()}
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        return {"available": False, "reason": f"not JSON: {exc}", "captured_at": _utc_now()}
    if not isinstance(payload, dict):
        return {"available": False, "reason": "not a JSON object", "captured_at": _utc_now()}
    return {
        "available": True,
        "summary": _metrics_summary(payload),
        "rows": payload.get("requests") if isinstance(payload.get("requests"), list) else [],
        "captured_at": _utc_now(),
    }


def _numeric_column(rows: Sequence[Any], key: str) -> list[float]:
    """The numeric values of one column of the request history, newest row first."""
    values: list[float] = []
    for row in rows:
        if isinstance(row, dict):
            value = row.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.append(float(value))
    return values


def _metrics_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """The parts of /metrics the benchmark reports: the replica count, the expert-cache hit
    rate, the share of the routed experts that came over PCIe, and the totals."""
    live = payload.get("live")
    live = live if isinstance(live, dict) else {}
    replicas = live.get("replicas")
    parallel = live.get("parallel")
    if isinstance(replicas, list):
        replica_count: int | None = len(replicas)
    elif isinstance(parallel, int) and not isinstance(parallel, bool):
        replica_count = int(parallel)
    else:
        replica_count = None
    rows = payload.get("requests")
    rows = rows if isinstance(rows, list) else []
    hit_rates = _numeric_column(rows, "hit_rate")
    pcie_shares = _numeric_column(rows, "pcie_share")
    totals = payload.get("totals")
    totals = totals if isinstance(totals, dict) else {}
    return {
        "replicas": replica_count,
        "hit_rate_newest": hit_rates[0] if hit_rates else None,
        "hit_rate_mean": statistics.fmean(hit_rates) if hit_rates else None,
        "pcie_share_newest": pcie_shares[0] if pcie_shares else None,
        "pcie_share_mean": statistics.fmean(pcie_shares) if pcie_shares else None,
        "totals": {key: totals.get(key) for key in TOTAL_KEYS},
        "rows": len(rows),
    }


def metrics_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """The change between the two /metrics captures of a cell.

    The totals delta is the exact difference of the server's counters. The replica count
    delta is the difference of the counts. The expert-cache columns are averaged over the
    history rows the cell added; the history is newest first, so the new rows are the ones
    the after capture holds and the before capture did not.
    """
    if not (before.get("available") and after.get("available")):
        reason = before.get("reason") or after.get("reason") or "a capture was unavailable"
        return {"available": False, "reason": reason}
    before_summary = before["summary"]
    after_summary = after["summary"]
    totals_delta: dict[str, Any] = {}
    for key in TOTAL_KEYS:
        old = before_summary["totals"].get(key)
        new = after_summary["totals"].get(key)
        if isinstance(old, (int, float)) and isinstance(new, (int, float)):
            totals_delta[key] = new - old
        else:
            totals_delta[key] = None
    return {
        "available": True,
        "replicas": _delta(before_summary.get("replicas"), after_summary.get("replicas")),
        "rows_added": max(0, after_summary["rows"] - before_summary["rows"]),
        "hit_rate_mean_new_rows": _mean_of_new_rows(after, before, "hit_rate"),
        "pcie_share_mean_new_rows": _mean_of_new_rows(after, before, "pcie_share"),
        "totals": totals_delta,
    }


def _delta(old: Any, new: Any) -> int | float | None:
    """The difference of two numbers, or None when either is not a number."""
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return new - old
    return None


def _mean_of_new_rows(after: dict[str, Any], before: dict[str, Any], key: str) -> float | None:
    """The mean of one expert-cache column over the history rows the cell added."""
    rows = after.get("rows")
    if not isinstance(rows, list):
        return None
    old_rows = before.get("rows")
    old_rows = old_rows if isinstance(old_rows, list) else []
    new_rows = rows[: max(0, len(rows) - len(old_rows))]
    values = _numeric_column(new_rows, key)
    return statistics.fmean(values) if values else None


def classify_request_outcome(sample: RequestSample) -> tuple[str, str | None]:
    """Classify one timed request into exactly one outcome class.

    Returns (outcome_class, status_code_key) where outcome_class is one of
    'ok', 'refused_429', 'other_status', or 'transport_error'.
    """
    if sample.ok:
        return "ok", None
    if sample.http_status == 429:
        return "refused_429", None
    if sample.http_status is not None and sample.http_status != 200:
        return "other_status", str(sample.http_status)
    return "transport_error", None


def _sample_decode_ms_tok(sample: RequestSample) -> float | None:
    """Client-side decode ms per completion token for one completed request."""
    if not (sample.ok and sample.ttft_ms is not None and sample.wall_ms is not None):
        return None
    tokens = sample.completion_tokens
    if tokens is None:
        if sample.content_chunks > 0:
            tokens = sample.content_chunks
        elif sample.itl_ms:
            tokens = len(sample.itl_ms) + 1
    if tokens is None or tokens <= 0:
        return None
    return max(0.0, sample.wall_ms - sample.ttft_ms) / tokens


def arm_result_path(
    arm_out: Path | str,
    label: str,
    concurrency: int,
    prompt_repeat: int,
) -> Path:
    """The output path for one concurrency cell's arm-result JSON."""
    return Path(arm_out) / f"{label}-c{concurrency}-r{prompt_repeat}.json"


def build_arm_result(
    samples: Sequence[RequestSample],
    *,
    elapsed: float,
    warmup_count: int,
    label: str,
    port: int,
    lane: str | None,
    concurrency: int,
    prompt_repeat: int,
    max_tokens: int,
    nonce: str,
    metrics_before: dict[str, Any],
    metrics_after: dict[str, Any],
    metrics_delta_obj: dict[str, Any],
) -> dict[str, Any]:
    """Build one strata-b550-arm-result-v1 record for a concurrency cell."""
    ok_count = 0
    refused_429_count = 0
    other_status: dict[str, int] = {}
    transport_error_count = 0

    ttft_list: list[float] = []
    decode_list: list[float] = []
    total_list: list[float] = []
    refused_429_ms: list[float] = []
    retry_after_s: list[float] = []
    itl_pool: list[float] = []
    prompt_tokens_list: list[int] = []
    completion_tokens_list: list[int] = []
    output_tokens = 0

    for sample in samples:
        outcome, code = classify_request_outcome(sample)
        if outcome == "ok":
            ok_count += 1
            decode_val = _sample_decode_ms_tok(sample)
            if sample.ttft_ms is not None and sample.wall_ms is not None and decode_val is not None:
                ttft_list.append(sample.ttft_ms)
                decode_list.append(decode_val)
                total_list.append(sample.wall_ms)
            itl_pool.extend(sample.itl_ms)
            if sample.prompt_tokens is not None:
                prompt_tokens_list.append(sample.prompt_tokens)
            if sample.completion_tokens is not None:
                completion_tokens_list.append(sample.completion_tokens)
                output_tokens += sample.completion_tokens
        elif outcome == "refused_429":
            refused_429_count += 1
            if sample.wall_ms is not None:
                refused_429_ms.append(sample.wall_ms)
            if sample.retry_after_s is not None:
                retry_after_s.append(sample.retry_after_s)
        elif outcome == "other_status" and code is not None:
            other_status[code] = other_status.get(code, 0) + 1
        else:
            transport_error_count += 1

    return {
        "schema": ARM_RESULT_SCHEMA,
        "label": label,
        "port": port,
        "lane": lane,
        "concurrency": concurrency,
        "prompt_repeat": prompt_repeat,
        "warmup": warmup_count,
        "max_tokens": max_tokens,
        "nonce": nonce,
        "samples": len(ttft_list),
        "ttft_ms": ttft_list,
        "decode_ms_tok": decode_list,
        "total_ms": total_list,
        "requests": {
            "ok": ok_count,
            "refused_429": refused_429_count,
            "other_status": other_status,
            "transport_error": transport_error_count,
            "timed": len(samples),
            "warmup": warmup_count,
        },
        "refused_429_ms": refused_429_ms,
        "retry_after_s": retry_after_s,
        "cell_seconds": elapsed,
        "output_tok_s": output_tokens / elapsed if elapsed > 0 else 0.0,
        "itl_p99_ms": percentile(itl_pool, 0.99),
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "metrics_delta": metrics_delta_obj,
        "prompt_tokens_mean": (
            statistics.fmean(prompt_tokens_list) if prompt_tokens_list else None
        ),
        "completion_tokens_mean": (
            statistics.fmean(completion_tokens_list) if completion_tokens_list else None
        ),
    }


def run_cell(
    url: str,
    key: str,
    port: int,
    *,
    label: str,
    concurrency: int,
    prompt_repeat: int,
    reps: int,
    warmup: int,
    first_index: int,
    timeout: float,
    max_tokens: int,
    nonce: str,
    slo_ttft_ms: float,
    slo_itl_p99_ms: float,
    lane: str | None = None,
    arm_out: Path | str | None = None,
) -> dict[str, Any]:
    """Run one (concurrency, prompt_repeat) cell and aggregate it.

    The warmup requests run untimed at the same concurrency, then the timed requests run with
    exactly `concurrency` of them in flight. The cell returns the aggregate, the per-request
    detail and the /metrics captures around it.

    `first_index` is the run-wide request index the cell starts at, so the prompts of one
    cell cannot repeat a prompt another cell already sent.
    """
    before = fetch_metrics(port, key=key)
    warmup_samples: list[RequestSample] = []
    warmup_in_flight_max = 0
    if warmup > 0:
        warmup_samples, warmup_in_flight_max = run_closed_loop(
            url,
            key,
            total=warmup,
            concurrency=concurrency,
            timeout=timeout,
            max_tokens=max_tokens,
            prompt_repeat=prompt_repeat,
            nonce=nonce,
            first_index=first_index,
        )
    started_at = _utc_now()
    started = time.perf_counter()
    samples, in_flight_max = run_closed_loop(
        url,
        key,
        total=reps,
        concurrency=concurrency,
        timeout=timeout,
        max_tokens=max_tokens,
        prompt_repeat=prompt_repeat,
        nonce=nonce,
        first_index=first_index + len(warmup_samples),
    )
    elapsed = time.perf_counter() - started
    ended_at = _utc_now()
    after = fetch_metrics(port, key=key)

    cell = aggregate_cell(
        samples,
        elapsed=elapsed,
        in_flight_max=in_flight_max,
        warmup_samples=warmup_samples,
        warmup_in_flight_max=warmup_in_flight_max,
        label=label,
        concurrency=concurrency,
        prompt_repeat=prompt_repeat,
        nonce=nonce,
        slo_ttft_ms=slo_ttft_ms,
        slo_itl_p99_ms=slo_itl_p99_ms,
    )
    cell["timestamp"] = started_at
    cell["started_at"] = started_at
    cell["ended_at"] = ended_at
    cell["metrics_before"] = _public_capture(before)
    cell["metrics_after"] = _public_capture(after)
    cell["metrics_delta"] = metrics_delta(before, after)

    if arm_out is not None:
        arm_result = build_arm_result(
            samples,
            elapsed=elapsed,
            warmup_count=len(warmup_samples),
            label=label,
            port=port,
            lane=lane,
            concurrency=concurrency,
            prompt_repeat=prompt_repeat,
            max_tokens=max_tokens,
            nonce=nonce,
            metrics_before=cell["metrics_before"],
            metrics_after=cell["metrics_after"],
            metrics_delta_obj=cell["metrics_delta"],
        )
        out_path = arm_result_path(arm_out, label, concurrency, prompt_repeat)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(arm_result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return cell


def _public_capture(capture: dict[str, Any]) -> dict[str, Any]:
    """One /metrics capture without the private row list the delta uses."""
    return {key: value for key, value in capture.items() if key != "rows"}


def aggregate_cell(
    samples: Sequence[RequestSample],
    *,
    elapsed: float,
    in_flight_max: int,
    warmup_samples: Sequence[RequestSample],
    warmup_in_flight_max: int,
    label: str,
    concurrency: int,
    prompt_repeat: int,
    nonce: str,
    slo_ttft_ms: float,
    slo_itl_p99_ms: float,
) -> dict[str, Any]:
    """Aggregate one cell's timed requests into the reported metrics."""
    ttft_samples = [sample.ttft_ms for sample in samples if sample.ttft_ms is not None]
    itl_samples = [value for sample in samples for value in sample.itl_ms]
    errors = [sample for sample in samples if not sample.ok]
    passes = [sample for sample in samples if slo_pass(sample, slo_ttft_ms, slo_itl_p99_ms)]
    output_tokens = sum(sample.completion_tokens or 0 for sample in samples)
    prompt_token_values = [
        sample.prompt_tokens for sample in samples if sample.prompt_tokens is not None
    ]
    sources = {
        sample.completion_token_source for sample in samples if sample.completion_token_source
    }
    prompts = [sample.prompt_sha_prefix for sample in warmup_samples]
    prompts += [sample.prompt_sha_prefix for sample in samples]
    prompts = [value for value in prompts if value is not None]
    return {
        "label": label,
        "concurrency": concurrency,
        "prompt_repeat": prompt_repeat,
        "prompt_tokens": (
            int(round(statistics.median(prompt_token_values))) if prompt_token_values else None
        ),
        "prompt_tokens_source": "engine_usage" if prompt_token_values else "unavailable",
        "prompt_chars": len(build_prompt(prompt_repeat, nonce, 0)),
        "timestamp": "",
        "started_at": "",
        "ended_at": "",
        "elapsed_s": elapsed,
        "requests": len(samples),
        "requests_ok": len(samples) - len(errors),
        "errors": len(errors),
        "warmup_requests": len(warmup_samples),
        "warmup_errors": len([sample for sample in warmup_samples if not sample.ok]),
        "prompts_sent": len(prompts),
        "unique_prompts": len(set(prompts)),
        "in_flight_max": in_flight_max,
        "warmup_in_flight_max": warmup_in_flight_max,
        "ttft_ms": summarize(ttft_samples),
        "itl_ms": summarize(itl_samples),
        "output_tokens_total": output_tokens,
        "output_tok_s": output_tokens / elapsed if elapsed > 0 else None,
        "request_rate": len(samples) / elapsed if elapsed > 0 else None,
        "slo_pass": len(passes),
        "slo_fail": len(samples) - len(passes),
        "goodput": len(passes) / len(samples) if samples else None,
        "completion_token_source": sorted(sources)[0] if sources else None,
        "metrics_before": {},
        "metrics_after": {},
        "metrics_delta": {},
        "request_detail": [sample_to_json(sample) for sample in samples],
    }


def sample_to_json(sample: RequestSample) -> dict[str, Any]:
    """One request's record as it goes into the JSON report."""
    return {
        "index": sample.index,
        "ok": sample.ok,
        "error_kind": sample.error_kind,
        "error": sample.error,
        "http_status": sample.http_status,
        "ttft_ms": sample.ttft_ms,
        "itl_ms": [round(value, 3) for value in sample.itl_ms],
        "itl_p50_ms": percentile(sample.itl_ms, 0.50),
        "itl_p99_ms": percentile(sample.itl_ms, 0.99),
        "wall_ms": sample.wall_ms,
        "completion_tokens": sample.completion_tokens,
        "completion_token_source": sample.completion_token_source,
        "prompt_tokens": sample.prompt_tokens,
        "total_tokens": sample.total_tokens,
        "content_chunks": sample.content_chunks,
        "prompt_sha_prefix": sample.prompt_sha_prefix,
        "served_model": sample.served_model,
        "engine_timings": sample.engine_timings,
        "usage": sample.usage,
    }


def format_cell_line(cell: dict[str, Any]) -> str:
    """One compact line for one cell: the load level, the tail latencies, the throughput and
    the SLO goodput."""
    ttft = cell["ttft_ms"]
    itl = cell["itl_ms"]
    delta = cell.get("metrics_delta") or {}
    after = cell.get("metrics_after") or {}
    summary = after.get("summary") or {}

    def value(raw: Any, digits: int = 1) -> str:
        return "n/a" if raw is None else f"{raw:.{digits}f}"

    return (
        f"cell {cell['label']} c={cell['concurrency']} repeat={cell['prompt_repeat']} "
        f"ptok={value(cell['prompt_tokens'], 0)} "
        f"ok={cell['requests_ok']}/{cell['requests']} "
        f"ttft p50/p95/p99={value(ttft['p50'])}/{value(ttft['p95'])}/{value(ttft['p99'])}ms "
        f"itl p50/p95/p99={value(itl['p50'])}/{value(itl['p95'])}/{value(itl['p99'])}ms "
        f"tok/s={value(cell['output_tok_s'])} req/s={value(cell['request_rate'], 2)} "
        f"goodput={value(cell['goodput'], 3)} ({cell['slo_pass']}/{cell['requests']}) "
        f"inflight_max={cell['in_flight_max']} "
        f"hit={value(delta.get('hit_rate_mean_new_rows'), 3)} "
        f"pcie={value(delta.get('pcie_share_mean_new_rows'), 3)} "
        f"replicas={value(summary.get('replicas'), 0)}"
    )


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(
        prog="b550_serving_bench.py",
        description="Closed-loop serving benchmark for a Strata lane: TTFT and ITL percentiles "
        "and SLO goodput across concurrency levels and prompt lengths.",
    )
    parser.add_argument("--port", type=int, help="the lane's TCP port")
    parser.add_argument(
        "--key-file", help="the lane's server config JSON; its api_key is read from there"
    )
    parser.add_argument(
        "--concurrency", default="1,2,4", help="comma-separated concurrency levels (default: 1,2,4)"
    )
    parser.add_argument(
        "--prompt-repeat",
        default="12,100,400",
        help="comma-separated prompt repeat counts (default: 12,100,400)",
    )
    parser.add_argument(
        "--reps", type=int, default=DEFAULT_REPS, help="timed requests per cell (default: 8)"
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help="untimed requests before each cell (default: 2)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help="the socket timeout of one request in seconds (default: 300)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="max_tokens per request (default: 256)",
    )
    parser.add_argument("--label", default="", help="a label for the run, copied into every cell")
    parser.add_argument(
        "--nonce", default=None, help="the prompt nonce; a unique one is made when it is absent"
    )
    parser.add_argument(
        "--slo-ttft-ms",
        type=float,
        default=DEFAULT_SLO_TTFT_MS,
        help="the TTFT threshold of the SLO in milliseconds (default: 2000)",
    )
    parser.add_argument(
        "--slo-itl-p99-ms",
        type=float,
        default=DEFAULT_SLO_ITL_P99_MS,
        help="the per-request ITL p99 threshold of the SLO in milliseconds (default: 50)",
    )
    parser.add_argument("--json-out", help="write the JSON report to this path")
    parser.add_argument(
        "--arm-out",
        metavar="DIR",
        help="write one strata-b550-arm-result-v1 JSON file per cell into DIR",
    )
    parser.add_argument(
        "--lane",
        default=None,
        help="optional lane name recorded in each arm-result file",
    )
    parser.add_argument(
        "--selftest", action="store_true", help="run the self test against a fake loopback server"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """The command line entry point."""
    args = build_parser().parse_args(argv)
    if args.selftest:
        return selftest()
    try:
        concurrency_levels = parse_int_list(args.concurrency, "--concurrency")
        prompt_repeats = parse_int_list(args.prompt_repeat, "--prompt-repeat")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.port is None:
        print("error: --port is required", file=sys.stderr)
        return 2
    if not args.key_file:
        print("error: --key-file is required", file=sys.stderr)
        return 2
    if args.reps < 1:
        print("error: --reps must be at least 1", file=sys.stderr)
        return 2
    if args.warmup < 0:
        print("error: --warmup cannot be negative", file=sys.stderr)
        return 2
    if args.timeout <= 0:
        print("error: --timeout must be positive", file=sys.stderr)
        return 2
    try:
        key, key_sha = read_api_key(args.key_file)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    arm_out: Path | None = None
    if args.arm_out is not None:
        arm_out = Path(args.arm_out)
        try:
            arm_out.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(
                f"error: cannot create --arm-out directory {args.arm_out}: {exc}",
                file=sys.stderr,
            )
            return 2
    nonce = args.nonce or f"sb-{secrets.token_hex(4)}"
    url = f"http://{HOST}:{args.port}{ENDPOINT_PATH}"
    cells: list[dict[str, Any]] = []
    next_index = 0
    for concurrency in concurrency_levels:
        for prompt_repeat in prompt_repeats:
            try:
                cell = run_cell(
                    url,
                    key,
                    args.port,
                    label=args.label,
                    concurrency=concurrency,
                    prompt_repeat=prompt_repeat,
                    reps=args.reps,
                    warmup=args.warmup,
                    first_index=next_index,
                    timeout=args.timeout,
                    max_tokens=args.max_tokens,
                    nonce=nonce,
                    slo_ttft_ms=args.slo_ttft_ms,
                    slo_itl_p99_ms=args.slo_itl_p99_ms,
                    lane=args.lane,
                    arm_out=arm_out,
                )
            except OSError as exc:
                print(
                    f"error: cannot write arm result under {args.arm_out}: {exc}",
                    file=sys.stderr,
                )
                return 2
            cells.append(cell)
            next_index += args.warmup + args.reps
            print(format_cell_line(cell), file=sys.stderr, flush=True)
    report = {
        "schema": SCHEMA,
        "label": args.label,
        "generated_at": _utc_now(),
        "host": HOST,
        "port": args.port,
        "model": MODEL,
        "api_key_sha_prefix": key_sha,
        "nonce": nonce,
        "reps": args.reps,
        "warmup": args.warmup,
        "timeout_s": args.timeout,
        "max_tokens": args.max_tokens,
        "slo": {"ttft_ms": args.slo_ttft_ms, "itl_p99_ms": args.slo_itl_p99_ms},
        "definitions": METRIC_DEFINITIONS,
        "cells": cells,
    }
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.json_out:
        try:
            Path(args.json_out).write_text(payload, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write {args.json_out}: {exc}", file=sys.stderr)
            return 2
        print(f"json report written to {args.json_out}", file=sys.stderr)
    else:
        sys.stdout.write(payload)
    failed = [cell for cell in cells if cell["errors"] or not cell["requests"]]
    return 1 if failed else 0


class _FakeLane:
    """The fake lane the self test runs against.

    It streams the SSE shape the real lane streams, counts the requests it has open at the
    same time (so the closed loop can be proved rather than assumed), records every prompt
    it was given (so the prompt uniqueness can be checked) and serves a /metrics document
    with the expert-cache columns the benchmark reports.

    It has two transports: a real loopback HTTP server on a thread, and an in-process
    urlopen replacement that hands the same lines to the same parser. A host that forbids
    listening sockets gets the second one; the measured path is the same either way.
    """

    def __init__(
        self,
        *,
        tokens: int = 6,
        token_gap: float = 0.005,
        pre_delay: float = 0.02,
        max_in_flight: int | None = None,
        retry_after: str | None = "1",
        scripted_outcomes: Sequence[tuple[int, str | None]] | None = None,
        scripted_by_index: dict[int, tuple[int, str | None]] | None = None,
    ) -> None:
        self.tokens = tokens
        self.token_gap = token_gap
        self.pre_delay = pre_delay
        self.max_in_flight = max_in_flight
        self.retry_after = retry_after
        self._scripted_outcomes = list(scripted_outcomes) if scripted_outcomes is not None else None
        self._scripted_by_index = dict(scripted_by_index) if scripted_by_index is not None else None
        self.lock = threading.Lock()
        self.prompts: list[str] = []
        self.in_flight = 0
        self.in_flight_max = 0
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
        self.server: http.server.ThreadingHTTPServer | None = None

    def stream_lines(self) -> list[tuple[float, bytes]]:
        """The lines of one SSE response, each with the pause that precedes it."""
        lines: list[tuple[float, bytes]] = []

        def add(delay: float, obj: dict[str, Any]) -> None:
            lines.append((delay, b"data: " + json.dumps(obj).encode("utf-8") + b"\n"))
            lines.append((0.0, b"\n"))

        add(0.0, {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
        for index in range(self.tokens):
            add(
                self.pre_delay if index == 0 else self.token_gap,
                {"choices": [{"index": 0, "delta": {"content": f" tok{index}"}}]},
            )
        add(
            self.token_gap,
            {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": self.tokens,
                    "total_tokens": 100 + self.tokens,
                },
            },
        )
        lines.append((0.0, b"data: [DONE]\n"))
        lines.append((0.0, b"\n"))
        return lines

    def metrics_payload(self) -> dict[str, Any]:
        """The /metrics document the fake lane serves."""
        with self.lock:
            return {
                "engine": {"model": MODEL},
                "live": {"state": "idle", "queued": 0, "replicas": [{"id": 0}, {"id": 1}]},
                "requests": list(reversed(self.rows)),
                "totals": dict(self.totals),
                "time": time.time(),
            }

    def begin_request(self, prompt: str) -> tuple[int, str | None]:
        """Classify and track one incoming request, returning (status, retry_after)."""
        with self.lock:
            self.prompts.append(prompt)
            outcome: tuple[int, str | None] = (200, None)
            if self._scripted_by_index is not None:
                match = re.search(r"-i(\d+):", prompt)
                if match:
                    idx = int(match.group(1))
                    if idx in self._scripted_by_index:
                        outcome = self._scripted_by_index[idx]
            elif self._scripted_outcomes:
                outcome = self._scripted_outcomes.pop(0)
            elif self.max_in_flight is not None and self.in_flight >= self.max_in_flight:
                outcome = (429, self.retry_after)
            if outcome[0] == 200:
                self.in_flight += 1
                self.in_flight_max = max(self.in_flight_max, self.in_flight)
            return outcome

    def error_body(self, status: int) -> bytes:
        """JSON error body for a non-200 response."""
        if status == 429:
            payload = {"error": {"type": "queue_full", "message": "the engine's queue is full"}}
        else:
            payload = {"error": {"type": "server_error", "message": f"HTTP {status}"}}
        return json.dumps(payload).encode("utf-8")

    def finish_request(self) -> None:
        """Count one request as closed and add its history row."""
        with self.lock:
            self.in_flight -= 1
            self.rows.append(
                {
                    "time": time.time(),
                    "hit_rate": 0.9,
                    "pcie_share": 0.1,
                    "output_tokens": self.tokens,
                }
            )
            self.totals["requests"] += 1
            self.totals["output_tokens"] += self.tokens
            self.totals["prompt_tokens"] += 100

    def start_server(self) -> int | None:
        """Start the loopback server and return its port, or None when this host forbids
        listening sockets."""
        try:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), self.handler())
        except OSError as exc:
            print(f"note: this host forbids listening sockets ({exc}); the in-process path is used")
            return None
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.server = server
        return server.server_address[1]

    def close(self) -> None:
        """Stop the loopback server."""
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    def handler(self) -> type:
        """The HTTP handler of the loopback server."""
        lane = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass  # the self test keeps its output clean

            def do_POST(self) -> None:  # noqa: N802 - the name http.server uses
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    body = {}
                status, retry_after = lane.begin_request(_extract_prompt(body) or "")
                if status != 200:
                    raw = lane.error_body(status)
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    if retry_after is not None:
                        self.send_header("Retry-After", retry_after)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    self.wfile.flush()
                    return
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for delay, line in lane.stream_lines():
                        if delay:
                            time.sleep(delay)
                        self.wfile.write(line)
                        self.wfile.flush()
                finally:
                    lane.finish_request()

            def do_GET(self) -> None:  # noqa: N802 - the name http.server uses
                if not self.path.startswith(METRICS_PATH):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                raw = json.dumps(lane.metrics_payload()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        return Handler

    def fake_urlopen(self, request: Any, timeout: Any = None) -> Any:
        """The in-process transport: it answers the same requests the loopback server does.

        The client measures the same thing either way: the lines arrive with the same pauses
        and the request stays open until the stream ends.
        """
        del timeout
        url = str(getattr(request, "full_url", ""))
        if url.endswith(METRICS_PATH):
            return _FakeResponse([(0.0, json.dumps(self.metrics_payload()).encode("utf-8"))], None)
        body = json.loads((getattr(request, "data", None) or b"{}").decode("utf-8"))
        status, retry_after = self.begin_request(_extract_prompt(body) or "")
        if status != 200:
            headers = http.client.HTTPMessage()
            headers["Content-Type"] = "application/json"
            if retry_after is not None:
                headers["Retry-After"] = retry_after
            raise urllib.error.HTTPError(
                url,
                status,
                "error",
                headers,
                io.BytesIO(self.error_body(status)),
            )
        return _FakeResponse(self.stream_lines(), self)


class _FakeResponse:
    """The stand-in for the loopback server's response: it hands the client the same lines,
    with the same pauses, that the server writes."""

    def __init__(
        self,
        lines: list[tuple[float, bytes]],
        lane: _FakeLane | None,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self.headers = http.client.HTTPMessage()
        for key, value in (headers or {}).items():
            self.headers[key] = value
        self._lines = list(lines)
        self._lane = lane
        self._finished = False

    def getcode(self) -> int:
        """The HTTP status, as http.client's response offers it."""
        return self.status

    def read(self) -> bytes:
        """The whole body at once, for the /metrics capture."""
        return b"".join(line for _, line in self._lines)

    def readline(self) -> bytes:
        """The next line of the stream, after the pause that precedes it."""
        if not self._lines:
            self._finish()
            return b""
        delay, line = self._lines.pop(0)
        if delay:
            time.sleep(delay)
        return line

    def _finish(self) -> None:
        if self._lane is not None and not self._finished:
            self._finished = True
            self._lane.finish_request()

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        self._finish()


def _close(actual: float | None, expected: float, tolerance: float = 1e-9) -> bool:
    """Whether two floats are equal within a tolerance."""
    if actual is None:
        return False
    return math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance)


def selftest() -> int:
    """Run the whole path against a fake loopback server and check the numbers.

    The self test proves four things: the percentile rule and the ITL intervals are the ones
    the report claims, the closed loop really keeps N requests in flight, the goodput
    fraction is the SLO pass count over the request count, and the JSON shape is stable.
    """
    failures: list[str] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        if condition:
            print(f"ok   {name}")
        else:
            failures.append(f"{name}: {detail}")
            print(f"FAIL {name}: {detail}")

    check(
        "the percentile rule interpolates between the two nearest ranks",
        _close(percentile([1.0, 2.0, 3.0, 4.0], 0.50), 2.5)
        and _close(percentile([1.0, 2.0, 3.0, 4.0], 0.95), 3.85)
        and _close(percentile([1.0, 2.0, 3.0, 4.0], 0.99), 3.97)
        and percentile([], 0.5) is None
        and percentile([7.0], 0.99) == 7.0,
        repr([percentile([1.0, 2.0, 3.0, 4.0], q) for q in (0.5, 0.95, 0.99)]),
    )
    intervals = inter_token_intervals([0.0, 0.010, 0.030, 0.060, 0.100])
    check(
        "the ITL samples are the gaps between successive content arrivals",
        len(intervals) == 4
        and all(
            _close(actual, expected, 1e-6)
            for actual, expected in zip(intervals, [0.010, 0.020, 0.030, 0.040], strict=False)
        )
        and inter_token_intervals([0.0]) == [],
        repr(intervals),
    )
    ttft = summarize([100.0, 200.0, 300.0, 400.0])
    itl = summarize([10.0, 20.0, 30.0, 40.0])
    check(
        "the TTFT and ITL percentiles come from the synthetic samples",
        _close(ttft["p50"], 250.0)
        and _close(ttft["p95"], 385.0)
        and _close(ttft["p99"], 397.0)
        and ttft["count"] == 4
        and _close(itl["p50"], 25.0)
        and _close(itl["p95"], 38.5)
        and _close(itl["p99"], 39.7)
        and itl["count"] == 4,
        repr((ttft, itl)),
    )
    synthetic = [
        RequestSample(index=0, ok=True, ttft_ms=100.0, itl_ms=[10.0]),
        RequestSample(index=1, ok=True, ttft_ms=2500.0, itl_ms=[10.0]),
        RequestSample(index=2, ok=True, ttft_ms=100.0, itl_ms=[80.0]),
        RequestSample(index=3, ok=True, ttft_ms=100.0, itl_ms=[10.0]),
        RequestSample(index=4, ok=True, ttft_ms=100.0, itl_ms=[]),
        RequestSample(index=5, ok=False, error_kind="http_error"),
    ]
    passes = [sample for sample in synthetic if slo_pass(sample, 2000.0, 50.0)]
    check(
        "the goodput fraction is the SLO pass count over the request count",
        len(passes) == 3
        and [sample.index for sample in passes] == [0, 3, 4]
        and len(passes) / len(synthetic) == 0.5,
        repr([sample.index for sample in passes]),
    )

    lane = _FakeLane()
    transport: Any = None
    try:
        port = lane.start_server()
        if port is not None:
            try:
                with urllib.request.urlopen(
                    f"http://{HOST}:{port}{METRICS_PATH}", timeout=5
                ) as probe:
                    probe.read()
                print(f"note: the loopback server is on 127.0.0.1:{port}")
            except OSError as exc:
                print(
                    f"note: the loopback server is not reachable ({exc}); the in-process "
                    "path is used"
                )
                lane.close()
                port = None
        if port is None:
            transport = unittest.mock.patch("urllib.request.urlopen", side_effect=lane.fake_urlopen)
            transport.start()
            port = 18081
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            key_path = tmp / "server.json"
            key_path.write_text(json.dumps({"api_key": "selftest-key"}), encoding="utf-8")
            report_path = tmp / "report.json"
            argv = [
                "--port",
                str(port),
                "--key-file",
                str(key_path),
                "--concurrency",
                "1,2,4",
                "--prompt-repeat",
                "2",
                "--reps",
                "4",
                "--warmup",
                "1",
                "--timeout",
                "30",
                "--max-tokens",
                "6",
                "--label",
                "selftest",
                "--json-out",
                str(report_path),
            ]
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                exit_code = main(argv)
            check("the CLI run against the fake lane exits 0", exit_code == 0, str(exit_code))
            report = json.loads(report_path.read_text(encoding="utf-8"))
            check(
                "the report holds the three cells of the sweep",
                len(report["cells"]) == 3
                and [cell["concurrency"] for cell in report["cells"]] == [1, 2, 4]
                and all(cell["prompt_repeat"] == 2 for cell in report["cells"]),
                repr([cell["concurrency"] for cell in report["cells"]]),
            )
            check(
                "the top level JSON shape is stable",
                set(report) == set(REPORT_KEYS),
                repr(sorted(set(report) ^ set(REPORT_KEYS))),
            )
            check(
                "the cell JSON shape is stable",
                all(set(cell) == set(CELL_KEYS) for cell in report["cells"]),
                repr([sorted(set(cell) ^ set(CELL_KEYS)) for cell in report["cells"]]),
            )
            check(
                "the request JSON shape is stable",
                all(
                    set(detail) == set(REQUEST_KEYS)
                    for cell in report["cells"]
                    for detail in cell["request_detail"]
                ),
                repr(
                    [
                        sorted(set(detail) ^ set(REQUEST_KEYS))
                        for cell in report["cells"]
                        for detail in cell["request_detail"]
                    ]
                ),
            )
            check(
                "every timed request succeeded and carried its own timings",
                all(
                    cell["requests"] == 4 and cell["errors"] == 0 and cell["requests_ok"] == 4
                    for cell in report["cells"]
                )
                and all(
                    detail["ttft_ms"] is not None
                    and detail["wall_ms"] is not None
                    and detail["itl_ms"]
                    for cell in report["cells"]
                    for detail in cell["request_detail"]
                ),
                repr([(cell["requests"], cell["errors"]) for cell in report["cells"]]),
            )
            check(
                "the completion token count comes from the engine's usage chunk",
                all(
                    detail["completion_tokens"] == 6
                    and detail["completion_token_source"] == "engine_usage"
                    and detail["prompt_tokens"] == 100
                    for cell in report["cells"]
                    for detail in cell["request_detail"]
                ),
                repr(
                    [
                        detail["completion_tokens"]
                        for cell in report["cells"]
                        for detail in cell["request_detail"]
                    ][:8]
                ),
            )
            check(
                "the closed loop keeps the concurrency level in flight",
                all(cell["in_flight_max"] == cell["concurrency"] for cell in report["cells"]),
                repr([(cell["concurrency"], cell["in_flight_max"]) for cell in report["cells"]]),
            )
            check(
                "the fake lane saw the requests overlap",
                lane.in_flight_max == 4,
                str(lane.in_flight_max),
            )
            check(
                "every request carried its own prompt",
                len(lane.prompts) == len(set(lane.prompts)) and len(lane.prompts) == 3 * (4 + 1),
                f"{len(lane.prompts)} prompts, {len(set(lane.prompts))} distinct",
            )
            check(
                "every cell records one distinct prompt per request",
                all(
                    cell["prompts_sent"] == 5 and cell["unique_prompts"] == 5
                    for cell in report["cells"]
                ),
                repr([(cell["prompts_sent"], cell["unique_prompts"]) for cell in report["cells"]]),
            )
            check(
                "the /metrics capture holds the replica count and the expert-cache columns",
                all(
                    cell["metrics_delta"].get("available") is True
                    and cell["metrics_delta"].get("replicas") == 0
                    and _close(cell["metrics_delta"].get("hit_rate_mean_new_rows"), 0.9)
                    and _close(cell["metrics_delta"].get("pcie_share_mean_new_rows"), 0.1)
                    and cell["metrics_delta"]["totals"]["requests"] == 5
                    for cell in report["cells"]
                ),
                repr([cell["metrics_delta"] for cell in report["cells"]][:1]),
            )
            check(
                "the goodput of the cells matches their SLO pass counts",
                all(
                    _close(cell["goodput"], cell["slo_pass"] / cell["requests"])
                    for cell in report["cells"]
                ),
                repr(
                    [
                        (cell["goodput"], cell["slo_pass"], cell["requests"])
                        for cell in report["cells"]
                    ]
                ),
            )
            stdout2 = io.StringIO()
            with contextlib.redirect_stdout(stdout2), contextlib.redirect_stderr(io.StringIO()):
                main([arg for arg in argv if arg not in ("--json-out", str(report_path))])
            check(
                "the report goes to stdout when --json-out is absent",
                set(json.loads(stdout2.getvalue())) == set(REPORT_KEYS),
                stdout2.getvalue()[:120],
            )
    finally:
        if transport is not None:
            transport.stop()
        lane.close()

    lane_429 = _FakeLane(
        scripted_by_index={
            0: (200, None),
            1: (200, None),
            2: (429, "2"),
            3: (200, None),
            4: (429, "3"),
        }
    )
    transport_429: Any = None
    try:
        port_429 = lane_429.start_server()
        if port_429 is not None:
            try:
                with urllib.request.urlopen(
                    f"http://{HOST}:{port_429}{METRICS_PATH}", timeout=5
                ) as probe:
                    probe.read()
            except OSError:
                lane_429.close()
                port_429 = None
        if port_429 is None:
            transport_429 = unittest.mock.patch(
                "urllib.request.urlopen", side_effect=lane_429.fake_urlopen
            )
            transport_429.start()
            port_429 = 18082
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            key_path = tmp / "server.json"
            key_path.write_text(json.dumps({"api_key": "selftest-key"}), encoding="utf-8")
            arm_dir = tmp / "arms"
            report_path = tmp / "report429.json"
            argv_429 = [
                "--port",
                str(port_429),
                "--key-file",
                str(key_path),
                "--concurrency",
                "2",
                "--prompt-repeat",
                "2",
                "--reps",
                "4",
                "--warmup",
                "1",
                "--timeout",
                "30",
                "--max-tokens",
                "6",
                "--label",
                "selftest-429",
                "--json-out",
                str(report_path),
                "--arm-out",
                str(arm_dir),
            ]
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                main(argv_429)
            arm_file = arm_dir / "selftest-429-c2-r2.json"
            check("the --arm-out file is written for the cell", arm_file.exists(), str(arm_file))
            arm = json.loads(arm_file.read_text(encoding="utf-8"))
            check(
                "the arm result has the exact schema and keys",
                arm.get("schema") == ARM_RESULT_SCHEMA
                and set(arm) == set(ARM_RESULT_KEYS)
                and set(arm["requests"]) == set(ARM_REQUEST_COUNT_KEYS),
                repr(sorted(set(arm) ^ set(ARM_RESULT_KEYS))),
            )
            check(
                "the arm result counts ok and 429 refusals accurately",
                arm["requests"]
                == {
                    "ok": 2,
                    "refused_429": 2,
                    "other_status": {},
                    "transport_error": 0,
                    "timed": 4,
                    "warmup": 1,
                }
                and arm["samples"] == 2
                and len(arm["ttft_ms"]) == 2
                and len(arm["decode_ms_tok"]) == 2
                and len(arm["total_ms"]) == 2
                and len(arm["refused_429_ms"]) == 2
                and arm["retry_after_s"] == [2.0, 3.0],
                repr((arm["requests"], arm["samples"], arm["retry_after_s"])),
            )
            check(
                "the arm result computes token means and ITL p99 from ok samples",
                _close(arm["prompt_tokens_mean"], 100.0)
                and _close(arm["completion_tokens_mean"], 6.0)
                and arm["itl_p99_ms"] is not None
                and arm["cell_seconds"] > 0
                and arm["output_tok_s"] > 0,
                repr(
                    (
                        arm["prompt_tokens_mean"],
                        arm["completion_tokens_mean"],
                        arm["itl_p99_ms"],
                        arm["output_tok_s"],
                    )
                ),
            )
    finally:
        if transport_429 is not None:
            transport_429.stop()
        lane_429.close()
    if failures:
        print(f"\n{len(failures)} self test check(s) failed")
        return 1
    print("\nself test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
