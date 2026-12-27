#!/usr/bin/env python3
"""Measure the live Strata Qwen4-35B-A3B serving lanes on the B550 host.

The harness is standard library only (no third-party imports) and runs ON the GPU host, so
the parent can copy one file over ssh and sweep it.  It only reads a lane and writes the
files named by --json-out and --capture-output: it never restarts, reconfigures, or stops a
service, and it never prints the API key (only a sha256 prefix of it).

Deploy and run on B550 (the ZeroTier alias `b550-zt` is the reliable lane, `B550` the LAN one):

    scp tools/b550_hillclimb.py b550-zt:/tmp/b550_hillclimb.py

    ssh b550-zt 'python3 /tmp/b550_hillclimb.py --port 18081 \
        --key-file /home/kearm/strata-scratch/qwen4-35b/server.json \
        --reps 3 --label laneA-baseline --nonce cmp1 \
        --json-out /tmp/laneA-baseline.json --capture-output /tmp/laneA-output.json'

    ssh b550-zt 'python3 /tmp/b550_hillclimb.py --port 18082 \
        --key-file /home/kearm/strata-scratch/qwen4-35b/server-b.json \
        --reps 3 --label laneB-baseline --nonce cmp1 \
        --json-out /tmp/laneB-baseline.json --capture-output /tmp/laneB-output.json'

Lane A is 127.0.0.1:18081 (GPU0) and lane B is 127.0.0.1:18082 (GPU1); each --key-file is
that lane's own server config, whose "api_key" the harness reads.  Without --json-out the
report goes to stdout and the human-readable lines go to stderr, so `... | jq .` works.
Pass `--nonce TEXT` to prepend TEXT plus a per-rep unique suffix so the engine cannot reuse
its prompt prefix cache across reps (using the same TEXT on both lanes keeps prompts aligned).
Pass `--capture-output PATH` to write each rep's streamed text to a deterministic JSON file
with no lane-specific metadata so two lanes can be diffed byte for byte.

Self test (no GPU host needed; it fabricates the SSE stream on a loopback server and asserts
the timing math, the token counting, the nonce uniqueness, the captured output parity and the
failure kinds; a host that forbids listening sockets falls back to the same fabricated stream
fed to the same parser in process):

    python3 tools/b550_hillclimb.py --selftest

Exit codes: 0 every rep passed, 1 a rep failed, 2 a usage or key-file error.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import socket
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

HOST = "127.0.0.1"
MODEL = "qwen4-35b-a3b-strata"
ENDPOINT_PATH = "/v1/chat/completions"
SCHEMA = "strata-b550-hillclimb-v1"
CAPTURE_SCHEMA = "strata-b550-hillclimb-capture-v1"

KEY_SHA_PREFIX_LEN = 12
ERROR_BODY_LIMIT = 2000

CONTROL_SENTENCE = (
    "The Strata serving lane is a local inference host that keeps a mixture-of-experts model "
    "resident on a consumer graphics card and answers chat completions over a loopback HTTP API. "
)
CONTROL_TASK = (
    "Using that context, write a detailed engineering note of at least 400 words describing how "
    "the serving host is organised, how requests are scheduled across the resident expert cache, "
    "and which measurement levers matter for decode speed. Do not stop early; write the full note."
)


def build_prompt(
    repeat: int,
    nonce: str | None = None,
    *,
    phase: str = "measured",
    rep_index: int = 0,
    request_index: int | None = None,
) -> str:
    """The control prompt: optional nonce prefix, context sentence `repeat` times, then task."""
    body = CONTROL_SENTENCE * repeat + CONTROL_TASK
    if nonce is None:
        return body
    suffix = f"-{phase}-rep{rep_index}"
    if request_index is not None:
        suffix += f"-req{request_index}"
    return f"{nonce}{suffix}: {body}"


def build_body(prompt: str, max_tokens: int) -> dict[str, Any]:
    """The control request body: a streamed, greedy chat completion with thinking off."""
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def read_api_key(path: str) -> tuple[str, str]:
    """The lane's key from a JSON config, and a sha256 prefix of it (the key is never printed)."""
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
    if isinstance(key, list):                      # a lane may carry several valid keys
        key = key[0] if key else None
    if not isinstance(key, str) or not key:
        raise ValueError(f'{path} has no "api_key" string')
    return key, hashlib.sha256(key.encode("utf-8")).hexdigest()[:KEY_SHA_PREFIX_LEN]


def sha_prefix(text: str) -> str:
    """A short, stable digest of a text, so two runs can be compared without the text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:KEY_SHA_PREFIX_LEN]


def parse_prompt_repeats(raw: str) -> list[int]:
    """Parse a comma-separated list of positive prompt repeat counts."""
    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(f"invalid --prompt-repeats list: {raw!r}")
    repeats: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise ValueError(f"invalid integer in --prompt-repeats: {part!r}") from exc
        if val < 1:
            raise ValueError(f"--prompt-repeats values must be at least 1 (got {val})")
        repeats.append(val)
    return repeats


def load_compare_sweeps(path: str) -> tuple[str | None, dict[int, dict[str, Any]]]:
    """Load a companion JSON report for cold-vs-warm sweep comparison."""
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read --compare-json {path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"--compare-json {path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"--compare-json {path} does not hold a JSON object")
    nonce = data.get("nonce")
    by_repeat: dict[int, dict[str, Any]] = {}
    sweeps = data.get("sweeps")
    if isinstance(sweeps, list) and sweeps:
        for entry in sweeps:
            if isinstance(entry, dict) and isinstance(entry.get("prompt_repeat"), int):
                by_repeat[entry["prompt_repeat"]] = entry
    elif isinstance(data.get("prompt_repeat"), int):
        by_repeat[data["prompt_repeat"]] = data
    return nonce if isinstance(nonce, str) else None, by_repeat


def _extract_prompt(body: dict[str, Any]) -> str | None:
    """The user prompt string from a chat completion request body, if present."""
    messages = body.get("messages")
    if isinstance(messages, list) and messages:
        first = messages[0]
        if isinstance(first, dict) and isinstance(first.get("content"), str):
            return first["content"]
    return None


def _blank_record() -> dict[str, Any]:
    """One request's record, before anything has been measured."""
    return {
        "ok": False,
        "http_status": None,
        "error_kind": None,
        "error": None,
        "error_body": None,
        "served_model": None,
        "prompt_sha256_prefix": None,
        "output_sha256_prefix": None,
        "ttft_ms": None,
        "wall_ms": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "completion_token_source": None,
        "content_chunks": 0,
        "content_chars": 0,
        "ms_per_token_total": None,
        "ms_per_token_decode": None,
        "tok_s_total": None,
        "tok_s_decode": None,
        "engine_predicted_per_second": None,
    }


def measure_request(
    url: str,
    key: str,
    body: dict[str, Any],
    timeout: float,
    *,
    text_out: list[str] | None = None,
) -> dict[str, Any]:
    """One streamed chat completion, measured.

    The record carries the time to first token (the first chunk with real content, not the
    role chunk the server sends immediately), the total wall time, the completion token count
    (the usage chunk when the server sends one, otherwise the number of content deltas), and
    the engine's own rate when the response carries `timings.predicted_per_second`.

    On failure `ok` is False and `error_kind` says which kind of failure it was:
    unauthorized (HTTP 401), http_error (any other status), connection_error, timeout,
    stream_error (an error object inside the stream), protocol_error (a malformed chunk) or
    empty_stream (a 200 that carried neither content nor usage).
    """
    record = _blank_record()
    prompt_text = _extract_prompt(body)
    if prompt_text is not None:
        record["prompt_sha256_prefix"] = sha_prefix(prompt_text)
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
    started = time.perf_counter()
    first_token: float | None = None
    usage: dict[str, Any] | None = None
    parts: list[str] = []
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            record["http_status"] = getattr(response, "status", None) or response.getcode()
            first_token, usage = _read_sse(response, record, parts_out=parts)
    except urllib.error.HTTPError as exc:          # an HTTPError is an URLError too: catch it first
        record["http_status"] = exc.code
        record["error_kind"], record["error"] = _classify(exc)
        record["error_body"] = _read_error_body(exc)
    except OSError as exc:
        record["error_kind"], record["error"] = _classify(exc)
    finally:
        if text_out is not None:
            text_out.append("".join(parts))
    ended = time.perf_counter()
    _finish(record, started, ended, first_token, usage)
    return record


def _read_sse(
    lines: Iterable[bytes],
    record: dict[str, Any],
    *,
    parts_out: list[str] | None = None,
) -> tuple[float | None, dict[str, Any] | None]:
    """Read an SSE stream into the record; returns the first-token clock and the usage chunk.

    The first token is the first chunk that carries content: the server sends a role chunk
    immediately, and that chunk says nothing about how long the engine took.
    """
    first_token: float | None = None
    usage: dict[str, Any] | None = None
    parts: list[str] = []
    try:
        for raw in lines:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue                      # an SSE comment (a keep-alive) or a blank line
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                record["error_kind"] = "protocol_error"
                record["error"] = "malformed SSE chunk: " + data[:200]
                break
            if not isinstance(chunk, dict):
                continue
            if chunk.get("model"):
                record["served_model"] = chunk["model"]
            if chunk.get("error"):
                record["error_kind"] = "stream_error"
                record["error"] = json.dumps(chunk["error"])[:ERROR_BODY_LIMIT]
                break
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if not piece:
                    continue                  # the role chunk carries no content yet
                if first_token is None:
                    first_token = time.perf_counter()
                record["content_chunks"] += 1
                record["content_chars"] += len(piece)
                parts.append(piece)
                if parts_out is not None:
                    parts_out.append(piece)
            if chunk.get("usage"):
                usage = chunk["usage"]
            timings = chunk.get("timings") or chunk.get("server_timings")
            if timings and timings.get("predicted_per_second") is not None:
                record["engine_predicted_per_second"] = timings["predicted_per_second"]
    finally:
        if parts:
            record["output_sha256_prefix"] = sha_prefix("".join(parts))
    return first_token, usage


def _finish(
    record: dict[str, Any],
    started: float,
    ended: float,
    first_token: float | None,
    usage: dict[str, Any] | None,
) -> None:
    """The derived metrics: the wall time, the ttft, the token counts and the rates."""
    record["wall_ms"] = round((ended - started) * 1000.0, 3)
    if first_token is not None:
        record["ttft_ms"] = round((first_token - started) * 1000.0, 3)
    if usage is not None:
        record["prompt_tokens"] = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if isinstance(completion, int):
            record["completion_tokens"] = completion
            record["completion_token_source"] = "usage_chunk"
    if record["completion_tokens"] is None and record["content_chunks"]:
        record["completion_tokens"] = record["content_chunks"]
        record["completion_token_source"] = "delta_count"
    tokens = record["completion_tokens"] or 0
    wall_ms = record["wall_ms"]
    if tokens > 0 and wall_ms:
        record["ms_per_token_total"] = round(wall_ms / tokens, 4)
        record["tok_s_total"] = round(tokens / (wall_ms / 1000.0), 3)
    if tokens > 0 and record["ttft_ms"] is not None:
        decode_ms = wall_ms - record["ttft_ms"]
        if decode_ms > 0:
            record["ms_per_token_decode"] = round(decode_ms / tokens, 4)
            record["tok_s_decode"] = round(tokens / (decode_ms / 1000.0), 3)
    record["ok"] = record["error_kind"] is None and (
        record["content_chunks"] > 0 or usage is not None
    )
    if not record["ok"] and record["error_kind"] is None:
        record["error_kind"] = "empty_stream"
        record["error"] = "the stream carried no content and no usage chunk"


def _classify(exc: BaseException) -> tuple[str, str]:
    """Which kind of failure an exception is, and the message that goes with it."""
    if isinstance(exc, urllib.error.HTTPError):          # an HTTPError is an URLError too
        kind = "unauthorized" if exc.code == 401 else "http_error"
        return kind, f"HTTP {exc.code} {exc.reason}"
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return "timeout", f"the lane did not answer in time ({reason})"
        return "connection_error", f"{type(reason).__name__}: {reason}"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "timeout", f"the lane did not answer in time ({exc})"
    return "connection_error", f"{type(exc).__name__}: {exc}"


def _read_error_body(exc: urllib.error.HTTPError) -> str:
    """The server's error body, so a failure can be read rather than guessed at."""
    try:
        return exc.read().decode("utf-8", "replace")[:ERROR_BODY_LIMIT]
    except Exception:                             # noqa: BLE001 - the body is best effort
        return ""


def run_round(
    url: str,
    key: str,
    body: dict[str, Any],
    concurrency: int,
    timeout: float,
    *,
    bodies: list[dict[str, Any]] | None = None,
    texts_out: list[str] | None = None,
) -> dict[str, Any]:
    """One round: `concurrency` requests at the same time, each recorded on its own."""
    if bodies is not None and len(bodies) != concurrency:
        raise ValueError("bodies length must match concurrency")
    results: list[dict[str, Any] | None] = [None] * concurrency
    captured: list[str] = [""] * concurrency

    def worker(index: int) -> None:
        req_body = bodies[index] if bodies is not None else body
        try:
            req_text: list[str] = []
            results[index] = measure_request(url, key, req_body, timeout, text_out=req_text)
            if req_text:
                captured[index] = req_text[0]
        except Exception as exc:                  # noqa: BLE001 - one bad thread must not lose the rest
            record = _blank_record()
            prompt_text = _extract_prompt(req_body)
            if prompt_text is not None:
                record["prompt_sha256_prefix"] = sha_prefix(prompt_text)
            record["error_kind"] = "harness_error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            results[index] = record

    started = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    ended = time.perf_counter()
    requests = [record for record in results if record is not None]
    if texts_out is not None:
        texts_out.extend(captured)
    burst_ms = (ended - started) * 1000.0
    total_tokens = sum(record["completion_tokens"] or 0 for record in requests)
    return {
        "concurrency": concurrency,
        "burst_wall_ms": round(burst_ms, 3),
        "total_completion_tokens": total_tokens,
        "aggregate_tok_s": round(total_tokens / (burst_ms / 1000.0), 3) if burst_ms > 0 else None,
        "prompt_sha256_prefix": requests[0].get("prompt_sha256_prefix") if requests else None,
        "ok": bool(requests) and all(record["ok"] for record in requests),
        "requests": requests,
    }


METRIC_FIELDS = (
    "ttft_ms",
    "wall_ms",
    "prompt_tokens",
    "completion_tokens",
    "ms_per_token_total",
    "ms_per_token_decode",
    "tok_s_total",
    "tok_s_decode",
    "engine_predicted_per_second",
)


def _spread(values: list[float]) -> dict[str, Any]:
    """The median, the extremes and their spread for one metric."""
    if not values:
        return {"median": None, "min": None, "max": None, "spread": None, "n": 0}
    return {
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "spread": round(max(values) - min(values), 4),
        "n": len(values),
    }


def summarize(reps: list[dict[str, Any]]) -> dict[str, Any]:
    """The medians and the min/max spread over the measured reps (the warm-up is left out)."""
    requests = [record for rep in reps for record in rep["requests"]]
    summary = {
        field: _spread(
            [
                record[field]
                for record in requests
                if isinstance(record.get(field), (int, float))
                and not isinstance(record.get(field), bool)
            ]
        )
        for field in METRIC_FIELDS
    }
    summary["aggregate_tok_s"] = _spread(
        [rep["aggregate_tok_s"] for rep in reps if rep.get("aggregate_tok_s") is not None]
    )
    return summary


def build_report(
    *,
    label: str,
    port: int,
    prompt: str,
    key_prefix: str,
    reps: list[dict[str, Any]],
    warmups: list[dict[str, Any]],
    max_tokens: int,
    prompt_repeat: int,
    timeout: float,
    concurrency: int,
    nonce: str | None = None,
    capture_output: str | None = None,
    prompt_repeats: list[int] | None = None,
    sweeps: list[dict[str, Any]] | None = None,
    two_tier: dict[str, Any] | None = None,
    ports: list[int] | None = None,
    endpoints: list[str] | None = None,
) -> dict[str, Any]:
    """The one JSON object the harness writes: what was asked, what came back, what it means."""
    failures = _collect_failures(warmups, reps)
    served = sorted(
        {
            record["served_model"]
            for rep in reps + warmups
            for record in rep["requests"]
            if record.get("served_model")
        }
    )
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "label": label,
        "host": HOST,
        "port": port,
        "model": MODEL,
        "served_models": served,
        "endpoint": f"http://{HOST}:{port}{ENDPOINT_PATH}",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "timestamp_unix": round(time.time(), 3),
        "api_key_sha256_prefix": key_prefix,
        "prompt_sha256_prefix": sha_prefix(prompt),
        "prompt_chars": len(prompt),
        "prompt_repeat": prompt_repeat,
        "nonce": nonce,
        "capture_output": capture_output,
        "max_tokens": max_tokens,
        "timeout_s": timeout,
        "concurrency": concurrency,
        "reps_requested": len(reps),
        "warmup_rounds": len(warmups),
        "ok": not failures,
        "error_count": len(failures),
        "failures": failures,
        "warmup": warmups,
        "reps": reps,
        "summary": summarize(reps),
    }
    if sweeps is not None:
        report["prompt_repeats"] = prompt_repeats
        report["sweeps"] = sweeps
    if two_tier is not None:
        if ports is not None:
            report["ports"] = ports
        if endpoints is not None:
            report["endpoints"] = endpoints
        report["two_tier"] = two_tier
    return report


def _collect_failures(
    warmups: list[dict[str, Any]], reps: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Collect all failed request entries across warmup and measured rounds."""
    failures: list[dict[str, Any]] = []
    for phase, rounds in (("warmup", warmups), ("measured", reps)):
        for round_index, rep in enumerate(rounds):
            for request_index, record in enumerate(rep["requests"]):
                if record["ok"]:
                    continue
                entry: dict[str, Any] = {
                    "phase": phase,
                    "rep": round_index,
                    "request": request_index,
                    "error_kind": record["error_kind"],
                    "http_status": record["http_status"],
                    "error": record["error"],
                    "error_body": record["error_body"],
                }
                if "prompt_repeat" in rep:
                    entry["prompt_repeat"] = rep["prompt_repeat"]
                if "tier" in rep:
                    entry["tier"] = rep["tier"]
                failures.append(entry)
    return failures


def _ok_ttft_values(rounds: list[dict[str, Any]]) -> list[float]:
    """Return valid numeric TTFT values from successful requests in `rounds`."""
    values: list[float] = []
    for rep in rounds:
        for req in rep["requests"]:
            val = req.get("ttft_ms")
            if req.get("ok") and isinstance(val, (int, float)) and not isinstance(val, bool):
                values.append(float(val))
    return values


def _round_ttft_ms(rep: dict[str, Any]) -> float | None:
    """Median valid TTFT across successful requests in a single round."""
    vals = _ok_ttft_values([rep])
    if not vals:
        return None
    return round(statistics.median(vals), 4)


def _compute_cold_warm(
    *,
    warmups: list[dict[str, Any]],
    reps: list[dict[str, Any]],
    summary: dict[str, Any],
    nonce: str | None,
    paired_warm_summary: dict[str, Any] | None = None,
    compare_entry: dict[str, Any] | None = None,
    compare_nonce: str | None = None,
) -> dict[str, Any]:
    """Compute cold-minus-warm TTFT delta for a sweep point."""
    measured_med = summary["ttft_ms"]["median"]
    warmup0_ttft = _round_ttft_ms(warmups[0]) if warmups else None
    warmup_minus_measured = (
        round(warmup0_ttft - measured_med, 3)
        if warmup0_ttft is not None and measured_med is not None
        else None
    )
    cold_ttft: float | None = None
    warm_ttft: float | None = None
    delta: float | None = None
    source: str | None = None

    if paired_warm_summary is not None:
        warm_ttft = paired_warm_summary["ttft_ms"]["median"]
        cold_ttft = measured_med
        source = "nonce_paired_vs_cached"
        if cold_ttft is not None and warm_ttft is not None:
            delta = round(cold_ttft - warm_ttft, 3)
    elif compare_entry is not None:
        other_med = (compare_entry.get("summary") or {}).get("ttft_ms", {}).get("median")
        if nonce is not None and compare_nonce is None:
            cold_ttft, warm_ttft, source = measured_med, other_med, "nonce_vs_compare_json"
        elif nonce is None and compare_nonce is not None:
            cold_ttft, warm_ttft, source = other_med, measured_med, "compare_json_nonce_vs_cached"
        else:
            cold_ttft, warm_ttft, source = measured_med, other_med, "run_vs_compare_json"
        if cold_ttft is not None and warm_ttft is not None:
            delta = round(cold_ttft - warm_ttft, 3)
    elif nonce is None:
        if warmups:
            cold_ttft, warm_ttft = warmup0_ttft, measured_med
            delta = warmup_minus_measured
            source = "warmup_vs_measured" if delta is not None else None
        elif len(reps) >= 2:
            cold_ttft = _round_ttft_ms(reps[0])
            rest_vals = _ok_ttft_values(reps[1:])
            warm_ttft = round(statistics.median(rest_vals), 4) if rest_vals else None
            if cold_ttft is not None and warm_ttft is not None:
                delta = round(cold_ttft - warm_ttft, 3)
                source = "rep0_vs_rest"
        elif reps:
            cold_ttft = _round_ttft_ms(reps[0])
    else:
        cold_ttft = measured_med
        source = "nonce_uncached_only"

    return {
        "cold_ttft_ms": cold_ttft,
        "warm_ttft_ms": warm_ttft,
        "cold_minus_warm_ttft_ms": delta,
        "cold_warm_source": source,
        "warmup_minus_measured_ttft_ms": warmup_minus_measured,
    }


def build_capture_report(
    *,
    nonce: str | None,
    prompt_repeat: int,
    max_tokens: int,
    concurrency: int,
    warmups: list[dict[str, Any]],
    reps: list[dict[str, Any]],
    warmup_texts: list[list[str]],
    rep_texts: list[list[str]],
    prompt_repeats: list[int] | None = None,
    two_tier_capture: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic JSON artifact of streamed outputs, for byte-for-byte lane comparison."""

    def round_entry(rep: dict[str, Any], texts: list[str]) -> dict[str, Any]:
        req_entries = []
        for req_index, record in enumerate(rep["requests"]):
            text = texts[req_index] if req_index < len(texts) else ""
            req_entries.append(
                {
                    "index": req_index,
                    "ok": record["ok"],
                    "error_kind": record["error_kind"],
                    "prompt_sha256_prefix": record.get("prompt_sha256_prefix"),
                    "output_sha256_prefix": record.get("output_sha256_prefix"),
                    "text": text,
                }
            )
        entry: dict[str, Any] = {
            "index": rep["index"],
            "prompt_sha256_prefix": rep.get("prompt_sha256_prefix"),
            "requests": req_entries,
        }
        if len(req_entries) == 1:
            entry["output_sha256_prefix"] = req_entries[0]["output_sha256_prefix"]
            entry["text"] = req_entries[0]["text"]
        if "prompt_repeat" in rep:
            entry["prompt_repeat"] = rep["prompt_repeat"]
        if "tier" in rep:
            entry["tier"] = rep["tier"]
        return entry

    capture: dict[str, Any] = {
        "schema": CAPTURE_SCHEMA,
        "nonce": nonce,
        "model": MODEL,
        "prompt_repeat": prompt_repeat,
        "max_tokens": max_tokens,
        "concurrency": concurrency,
        "warmup_rounds": len(warmups),
        "reps_requested": len(reps),
        "warmup": [round_entry(warmups[i], warmup_texts[i]) for i in range(len(warmups))],
        "reps": [round_entry(reps[i], rep_texts[i]) for i in range(len(reps))],
    }
    if prompt_repeats is not None:
        capture["prompt_repeats"] = prompt_repeats
    if two_tier_capture is not None:
        capture["two_tier"] = two_tier_capture
    return capture


def _fmt(value: Any, digits: int = 2) -> str:
    """A number for a log line, or `n/a` when the metric was not measured."""
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _request_line(request_index: int, record: dict[str, Any]) -> str:
    """One compact line per request."""
    if not record["ok"]:
        status = f" HTTP {record['http_status']}" if record["http_status"] else ""
        body = f" body={record['error_body']!r}" if record.get("error_body") else ""
        return (
            f"  req {request_index} | FAIL | {record['error_kind']}{status}"
            f" | {record['error']}{body}"
        )
    return (
        f"  req {request_index} | ok | ttft {_fmt(record['ttft_ms'])} ms"
        f" | wall {_fmt(record['wall_ms'])} ms"
        f" | tok {record['completion_tokens']} | {_fmt(record['ms_per_token_total'], 3)} ms/tok"
        f" | {_fmt(record['ms_per_token_decode'], 3)} ms/tok-dec"
        f" | {_fmt(record['tok_s_total'], 1)} tok/s"
        f" | engine {_fmt(record['engine_predicted_per_second'], 1)} tok/s"
    )


def print_rep(stream: Any, phase: str, rep: dict[str, Any]) -> None:
    """The rep's line(s): one per request, plus the round's aggregate when it batched."""
    requests = rep["requests"]
    if len(requests) == 1:
        record = requests[0]
        if record["ok"]:
            print(
                f"rep {rep['index']} [{phase}] | ok | ttft {_fmt(record['ttft_ms'])} ms"
                f" | wall {_fmt(record['wall_ms'])} ms | tok {record['completion_tokens']}"
                f" | {_fmt(record['ms_per_token_total'], 3)} ms/tok"
                f" | {_fmt(record['ms_per_token_decode'], 3)} ms/tok-dec"
                f" | {_fmt(record['tok_s_total'], 1)} tok/s"
                f" | engine {_fmt(record['engine_predicted_per_second'], 1)} tok/s",
                file=stream,
            )
        else:
            status = f" HTTP {record['http_status']}" if record["http_status"] else ""
            body = f" body={record['error_body']!r}" if record.get("error_body") else ""
            print(
                f"rep {rep['index']} [{phase}] | FAIL | {record['error_kind']}{status}"
                f" | {record['error']}{body}",
                file=stream,
            )
        return
    for request_index, record in enumerate(requests):
        print(_request_line(request_index, record), file=stream)
    print(
        f"rep {rep['index']} [{phase}] | batch x{rep['concurrency']}"
        f" | burst {_fmt(rep['burst_wall_ms'])} ms | tok {rep['total_completion_tokens']}"
        f" | aggregate {_fmt(rep['aggregate_tok_s'], 1)} tok/s",
        file=stream,
    )


def print_summary(stream: Any, report: dict[str, Any]) -> None:
    """One line with the medians and the min/max spread of every metric."""
    summary = report["summary"]

    def part(field: str, digits: int = 2) -> str:
        entry = summary.get(field) or {}
        if not entry.get("n"):
            return f"{field} n/a"
        return (
            f"{field} {_fmt(entry['median'], digits)}"
            f" [{_fmt(entry['min'], digits)}-{_fmt(entry['max'], digits)}]"
        )

    print(
        f"summary | {report['label'] or 'unlabelled'} | port {report['port']}"
        f" | reps {report['reps_requested']} | concurrency {report['concurrency']}"
        f" | {part('ttft_ms')} | {part('wall_ms')} | {part('completion_tokens', 0)}"
        f" | {part('ms_per_token_total', 3)} | {part('ms_per_token_decode', 3)}"
        f" | {part('tok_s_total', 1)} | {part('engine_predicted_per_second', 1)}"
        f" | {part('aggregate_tok_s', 1)} | ok {report['ok']} | errors {report['error_count']}",
        file=stream,
    )


def print_sweep_summary(stream: Any, sweeps: list[dict[str, Any]]) -> None:
    """Print one summary line per prompt-repeat sweep entry."""
    for entry in sweeps:
        summary = entry["summary"]
        ttft = summary["ttft_ms"]["median"]
        tok_s = summary["tok_s_total"]["median"]
        delta = entry.get("cold_minus_warm_ttft_ms")
        print(
            f"sweep repeat={entry['prompt_repeat']} | chars {entry['prompt_chars']}"
            f" | ttft_med {_fmt(ttft)} ms | cold_warm_delta {_fmt(delta)} ms"
            f" | tok_s_med {_fmt(tok_s, 1)} | ok {entry['ok']}",
            file=stream,
        )


def print_two_tier_summary(stream: Any, two_tier: dict[str, Any]) -> None:
    """Print a compact summary of the concurrent two-tier run."""
    t1 = two_tier["tier1"]
    t2 = two_tier["tier2"]
    tp = two_tier["throughput_tok_s"]
    imb = two_tier["imbalance"]
    print(
        f"two_tier | wall {_fmt(two_tier['concurrent_wall_ms'])} ms"
        f" | tier1 port {t1['port']} tok/s {_fmt(tp['tier1_effective'], 1)}"
        f" ttft_p50 {_fmt(t1['ttft_p50_ms'])} ttft_max {_fmt(t1['ttft_max_ms'])}"
        f" | tier2 port {t2['port']} tok/s {_fmt(tp['tier2_effective'], 1)}"
        f" ttft_p50 {_fmt(t2['ttft_p50_ms'])} ttft_max {_fmt(t2['ttft_max_ms'])}"
        f" | combined {_fmt(tp['combined_effective'], 1)} tok/s"
        f" | tput_ratio {_fmt(imb['throughput_ratio_tier1_over_tier2'], 3)}"
        f" | skew {_fmt(imb['throughput_skew_index'], 3)}",
        file=stream,
    )


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    """Return rounded num / den, or None when inputs are missing or non-positive."""
    if num is None or den is None or den <= 0:
        return None
    return round(num / den, 4)


def _asym_ratio(first: float | None, second: float | None) -> float | None:
    """Return rounded max(first, second) / min(first, second), or None."""
    if first is None or second is None or min(first, second) <= 0:
        return None
    return round(max(first, second) / min(first, second), 4)


def _build_round_bodies(
    prompt_repeat: int,
    max_tokens: int,
    concurrency: int,
    nonce: str | None,
    phase: str,
    rep_index: int,
) -> list[dict[str, Any]]:
    """Construct request bodies for one round at `prompt_repeat`."""
    if nonce is None:
        base_body = build_body(build_prompt(prompt_repeat), max_tokens)
        return [base_body] * concurrency
    if concurrency == 1:
        round_prompt = build_prompt(prompt_repeat, nonce, phase=phase, rep_index=rep_index)
        return [build_body(round_prompt, max_tokens)]
    return [
        build_body(
            build_prompt(
                prompt_repeat,
                nonce,
                phase=phase,
                rep_index=rep_index,
                request_index=req_index,
            ),
            max_tokens,
        )
        for req_index in range(concurrency)
    ]


def _run_repeat_once(
    *,
    url: str,
    key: str,
    prompt_repeat: int,
    max_tokens: int,
    concurrency: int,
    warmup_rounds: int,
    measured_rounds: int,
    timeout: float,
    nonce: str | None,
    human: Any,
    print_lock: threading.Lock | None = None,
    tag: str | None = None,
    tag_prompt_repeat: bool = False,
    barrier: threading.Barrier | None = None,
) -> dict[str, Any]:
    """Execute warmup + measured rounds for a single prompt_repeat on one lane."""
    warmups: list[dict[str, Any]] = []
    warmup_texts: list[list[str]] = []
    phase_prefix = f"{tag} " if tag else ""

    def emit_rep(phase_label: str, rep_obj: dict[str, Any]) -> None:
        if print_lock is None:
            print_rep(human, phase_label, rep_obj)
        else:
            with print_lock:
                print_rep(human, phase_label, rep_obj)

    for index in range(max(0, warmup_rounds)):
        texts: list[str] = []
        bodies = _build_round_bodies(
            prompt_repeat, max_tokens, concurrency, nonce, "warmup", index
        )
        rep = run_round(
            url, key, bodies[0], concurrency, timeout, bodies=bodies, texts_out=texts
        )
        rep["index"] = index
        if tag_prompt_repeat:
            rep["prompt_repeat"] = prompt_repeat
        if tag is not None:
            rep["tier"] = tag
        warmups.append(rep)
        warmup_texts.append(texts)
        emit_rep(f"{phase_prefix}warmup", rep)

    if barrier is not None:
        with contextlib.suppress(threading.BrokenBarrierError):
            barrier.wait()

    measured_started = time.perf_counter()
    reps: list[dict[str, Any]] = []
    rep_texts: list[list[str]] = []
    for index in range(measured_rounds):
        texts = []
        bodies = _build_round_bodies(
            prompt_repeat, max_tokens, concurrency, nonce, "measured", index
        )
        rep = run_round(
            url, key, bodies[0], concurrency, timeout, bodies=bodies, texts_out=texts
        )
        rep["index"] = index
        if tag_prompt_repeat:
            rep["prompt_repeat"] = prompt_repeat
        if tag is not None:
            rep["tier"] = tag
        reps.append(rep)
        rep_texts.append(texts)
        emit_rep(f"{phase_prefix}measured", rep)
    measured_ended = time.perf_counter()

    return {
        "warmups": warmups,
        "reps": reps,
        "warmup_texts": warmup_texts,
        "rep_texts": rep_texts,
        "measured_started": measured_started,
        "measured_ended": measured_ended,
    }


def _run_lane_sweeps(
    *,
    url: str,
    key: str,
    repeat_list: list[int],
    max_tokens: int,
    concurrency: int,
    warmup_rounds: int,
    measured_rounds: int,
    timeout: float,
    nonce: str | None,
    pair_cold_warm: bool,
    compare_nonce: str | None,
    compare_sweeps: dict[int, dict[str, Any]],
    human: Any,
    print_lock: threading.Lock | None = None,
    tag: str | None = None,
    tag_prompt_repeat: bool = False,
    barrier: threading.Barrier | None = None,
) -> dict[str, Any]:
    """Run one or more prompt_repeats on a lane, returning sweeps and flattened rounds."""
    all_warmups: list[dict[str, Any]] = []
    all_reps: list[dict[str, Any]] = []
    all_warmup_texts: list[list[str]] = []
    all_rep_texts: list[list[str]] = []
    sweeps: list[dict[str, Any]] = []
    measured_started: float | None = None
    measured_ended: float | None = None

    for idx, repeat in enumerate(repeat_list):
        base_prompt = build_prompt(repeat)
        sweep_barrier = barrier if idx == 0 else None
        if pair_cold_warm:
            warm_run = _run_repeat_once(
                url=url,
                key=key,
                prompt_repeat=repeat,
                max_tokens=max_tokens,
                concurrency=concurrency,
                warmup_rounds=max(1, warmup_rounds),
                measured_rounds=measured_rounds,
                timeout=timeout,
                nonce=None,
                human=human,
                print_lock=print_lock,
                tag=f"{tag}-warm" if tag else "warm",
                tag_prompt_repeat=tag_prompt_repeat,
                barrier=sweep_barrier,
            )
            cold_nonce = nonce if nonce is not None else "pair-cold"
            cold_run = _run_repeat_once(
                url=url,
                key=key,
                prompt_repeat=repeat,
                max_tokens=max_tokens,
                concurrency=concurrency,
                warmup_rounds=warmup_rounds,
                measured_rounds=measured_rounds,
                timeout=timeout,
                nonce=cold_nonce,
                human=human,
                print_lock=print_lock,
                tag=f"{tag}-cold" if tag else "cold",
                tag_prompt_repeat=tag_prompt_repeat,
                barrier=None,
            )
            if measured_started is None:
                measured_started = warm_run["measured_started"]
            measured_ended = cold_run["measured_ended"]
            warm_summary = summarize(warm_run["reps"])
            cold_summary = summarize(cold_run["reps"])
            warm_failures = _collect_failures(warm_run["warmups"], warm_run["reps"])
            cold_failures = _collect_failures(cold_run["warmups"], cold_run["reps"])
            sweep_failures = warm_failures + cold_failures
            cold_warm = _compute_cold_warm(
                warmups=cold_run["warmups"],
                reps=cold_run["reps"],
                summary=cold_summary,
                nonce=cold_nonce,
                paired_warm_summary=warm_summary,
            )
            all_warmups.extend(cold_run["warmups"])
            all_reps.extend(cold_run["reps"])
            all_warmup_texts.extend(cold_run["warmup_texts"])
            all_rep_texts.extend(cold_run["rep_texts"])
            sweeps.append(
                {
                    "prompt_repeat": repeat,
                    "prompt_chars": len(base_prompt),
                    "prompt_sha256_prefix": sha_prefix(base_prompt),
                    "ok": not sweep_failures,
                    "error_count": len(sweep_failures),
                    "failures": sweep_failures,
                    "warmup": cold_run["warmups"],
                    "reps": cold_run["reps"],
                    "summary": cold_summary,
                    "warm_warmup": warm_run["warmups"],
                    "warm_reps": warm_run["reps"],
                    "warm_summary": warm_summary,
                    **cold_warm,
                }
            )
        else:
            run = _run_repeat_once(
                url=url,
                key=key,
                prompt_repeat=repeat,
                max_tokens=max_tokens,
                concurrency=concurrency,
                warmup_rounds=warmup_rounds,
                measured_rounds=measured_rounds,
                timeout=timeout,
                nonce=nonce,
                human=human,
                print_lock=print_lock,
                tag=f"{tag} r={repeat}" if tag and tag_prompt_repeat else tag,
                tag_prompt_repeat=tag_prompt_repeat,
                barrier=sweep_barrier,
            )
            if measured_started is None:
                measured_started = run["measured_started"]
            measured_ended = run["measured_ended"]
            sweep_summary = summarize(run["reps"])
            sweep_failures = _collect_failures(run["warmups"], run["reps"])
            cold_warm = _compute_cold_warm(
                warmups=run["warmups"],
                reps=run["reps"],
                summary=sweep_summary,
                nonce=nonce,
                compare_entry=compare_sweeps.get(repeat),
                compare_nonce=compare_nonce,
            )
            all_warmups.extend(run["warmups"])
            all_reps.extend(run["reps"])
            all_warmup_texts.extend(run["warmup_texts"])
            all_rep_texts.extend(run["rep_texts"])
            sweeps.append(
                {
                    "prompt_repeat": repeat,
                    "prompt_chars": len(base_prompt),
                    "prompt_sha256_prefix": sha_prefix(base_prompt),
                    "ok": not sweep_failures,
                    "error_count": len(sweep_failures),
                    "failures": sweep_failures,
                    "warmup": run["warmups"],
                    "reps": run["reps"],
                    "summary": sweep_summary,
                    **cold_warm,
                }
            )

    return {
        "warmups": all_warmups,
        "reps": all_reps,
        "warmup_texts": all_warmup_texts,
        "rep_texts": all_rep_texts,
        "sweeps": sweeps,
        "measured_started": measured_started or 0.0,
        "measured_ended": measured_ended or 0.0,
    }


def build_two_tier_section(
    *,
    tier1_port: int,
    tier1_url: str,
    tier1_key_prefix: str,
    tier1_repeats: list[int],
    tier1_result: dict[str, Any],
    tier2_port: int,
    tier2_url: str,
    tier2_key_prefix: str,
    tier2_repeats: list[int],
    tier2_result: dict[str, Any],
    concurrent_wall_ms: float,
) -> dict[str, Any]:
    """Build the `two_tier` report section from concurrent Tier 1 and Tier 2 results."""

    def lane_block(
        *,
        role: str,
        port: int,
        url: str,
        key_prefix: str,
        repeat_list: list[int],
        res: dict[str, Any],
    ) -> dict[str, Any]:
        reps = res["reps"]
        warmups = res["warmups"]
        summary = summarize(reps)
        failures = _collect_failures(warmups, reps)
        ttfts = _ok_ttft_values(reps)
        ttft_p50 = round(statistics.median(ttfts), 4) if ttfts else None
        ttft_max = round(max(ttfts), 4) if ttfts else None
        wall_ms = round((res["measured_ended"] - res["measured_started"]) * 1000.0, 3)
        total_tokens = sum(rep["total_completion_tokens"] for rep in reps)
        any_ok = any(rep["ok"] for rep in reps)
        eff_tok_s = (
            round(total_tokens / (wall_ms / 1000.0), 3)
            if wall_ms > 0 and total_tokens > 0 and any_ok
            else None
        )
        base_prompt = build_prompt(repeat_list[0])
        block: dict[str, Any] = {
            "role": role,
            "port": port,
            "endpoint": url,
            "api_key_sha256_prefix": key_prefix,
            "prompt_repeat": repeat_list[0],
            "prompt_chars": len(base_prompt),
            "prompt_sha256_prefix": sha_prefix(base_prompt),
            "ok": not failures,
            "error_count": len(failures),
            "failures": failures,
            "lane_wall_ms": wall_ms,
            "total_completion_tokens": total_tokens,
            "effective_tok_s": eff_tok_s,
            "ttft_p50_ms": ttft_p50,
            "ttft_max_ms": ttft_max,
            "tok_s_total_median": summary["tok_s_total"]["median"],
            "tok_s_decode_median": summary["tok_s_decode"]["median"],
            "aggregate_tok_s_median": summary["aggregate_tok_s"]["median"],
            "warmup": warmups,
            "reps": reps,
            "summary": summary,
        }
        if len(repeat_list) > 1:
            block["prompt_repeats"] = repeat_list
            block["sweeps"] = res["sweeps"]
        return block

    t1 = lane_block(
        role="fast_link_prefill",
        port=tier1_port,
        url=tier1_url,
        key_prefix=tier1_key_prefix,
        repeat_list=tier1_repeats,
        res=tier1_result,
    )
    t2 = lane_block(
        role="slow_link_decode",
        port=tier2_port,
        url=tier2_url,
        key_prefix=tier2_key_prefix,
        repeat_list=tier2_repeats,
        res=tier2_result,
    )
    all_ttfts = _ok_ttft_values(tier1_result["reps"] + tier2_result["reps"])
    t1_tokens = t1["total_completion_tokens"]
    t2_tokens = t2["total_completion_tokens"]
    total_tokens = t1_tokens + t2_tokens
    combined_eff = (
        round(total_tokens / (concurrent_wall_ms / 1000.0), 3)
        if concurrent_wall_ms > 0 and total_tokens > 0 and (t1["ok"] or t2["ok"])
        else None
    )
    t1_eff = t1["effective_tok_s"]
    t2_eff = t2["effective_tok_s"]
    skew_idx = (
        round(abs(t1_eff - t2_eff) / max(t1_eff, t2_eff), 4)
        if t1_eff is not None and t2_eff is not None and max(t1_eff, t2_eff) > 0
        else None
    )
    return {
        "mode": "dual_lane_concurrent",
        "concurrent_wall_ms": round(concurrent_wall_ms, 3),
        "tier1": t1,
        "tier2": t2,
        "ttft_p50_ms": {
            "tier1": t1["ttft_p50_ms"],
            "tier2": t2["ttft_p50_ms"],
            "combined": round(statistics.median(all_ttfts), 4) if all_ttfts else None,
        },
        "ttft_max_ms": {
            "tier1": t1["ttft_max_ms"],
            "tier2": t2["ttft_max_ms"],
            "combined": round(max(all_ttfts), 4) if all_ttfts else None,
        },
        "throughput_tok_s": {
            "tier1_effective": t1_eff,
            "tier2_effective": t2_eff,
            "tier1_median": t1["tok_s_total_median"],
            "tier2_median": t2["tok_s_total_median"],
            "tier1_decode_median": t1["tok_s_decode_median"],
            "tier2_decode_median": t2["tok_s_decode_median"],
            "combined_effective": combined_eff,
            "combined_completion_tokens": total_tokens,
        },
        "imbalance": {
            "throughput_ratio_tier1_over_tier2": _safe_ratio(t1_eff, t2_eff),
            "throughput_ratio_max_over_min": _asym_ratio(t1_eff, t2_eff),
            "median_tok_s_ratio_tier1_over_tier2": _safe_ratio(
                t1["tok_s_total_median"], t2["tok_s_total_median"]
            ),
            "decode_tok_s_ratio_tier1_over_tier2": _safe_ratio(
                t1["tok_s_decode_median"], t2["tok_s_decode_median"]
            ),
            "ttft_p50_ratio_tier2_over_tier1": _safe_ratio(t2["ttft_p50_ms"], t1["ttft_p50_ms"]),
            "ttft_max_ratio_tier2_over_tier1": _safe_ratio(t2["ttft_max_ms"], t1["ttft_max_ms"]),
            "wall_ms_ratio": _asym_ratio(t1["lane_wall_ms"], t2["lane_wall_ms"]),
            "wall_skew_ms": round(abs(t1["lane_wall_ms"] - t2["lane_wall_ms"]), 3),
            "token_share_tier1": round(t1_tokens / total_tokens, 4) if total_tokens > 0 else None,
            "token_share_tier2": round(t2_tokens / total_tokens, 4) if total_tokens > 0 else None,
            "throughput_skew_index": skew_idx,
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line of the sweep."""
    parser = argparse.ArgumentParser(
        prog="b550_hillclimb.py",
        description="Measure a live Strata serving lane on the B550 host (standard library only).",
        epilog="Exit codes: 0 every rep passed, 1 a rep failed, 2 a usage or key-file error.",
    )
    parser.add_argument(
        "--port",
        type=int,
        help="the lane's port on 127.0.0.1 (18081 = lane A on GPU0, 18082 = lane B on GPU1)",
    )
    parser.add_argument(
        "--key-file",
        help="the lane's JSON server config; its \"api_key\" is the key the harness sends",
    )
    parser.add_argument(
        "--tier1-port",
        type=int,
        help="Tier 1 fast-link / prefill lane port on 127.0.0.1 for concurrent dual-lane mode",
    )
    parser.add_argument(
        "--tier1-key-file",
        help="Tier 1 lane JSON server config containing \"api_key\"",
    )
    parser.add_argument(
        "--tier2-port",
        type=int,
        help="Tier 2 slow-link / decode lane port on 127.0.0.1 for concurrent dual-lane mode",
    )
    parser.add_argument(
        "--tier2-key-file",
        help="Tier 2 lane JSON server config containing \"api_key\"",
    )
    parser.add_argument("--reps", type=int, default=3, help="the measured rounds (default 3)")
    parser.add_argument("--max-tokens", type=int, default=256, help="completion cap (default 256)")
    parser.add_argument(
        "--prompt-repeat",
        type=int,
        default=12,
        help="how often the control context sentence is repeated (default 12, 500 prompt tokens)",
    )
    parser.add_argument(
        "--prompt-repeats",
        metavar="LIST",
        default=None,
        help="comma-separated prompt repeat counts to sweep in one run (e.g. 12,100,400)",
    )
    parser.add_argument(
        "--tier1-prompt-repeat",
        type=int,
        default=None,
        help="prompt repeat count for Tier 1 in dual-lane mode (defaults to --prompt-repeat)",
    )
    parser.add_argument(
        "--tier2-prompt-repeat",
        type=int,
        default=None,
        help="prompt repeat count for Tier 2 in dual-lane mode (defaults to --prompt-repeat)",
    )
    parser.add_argument(
        "--pair-cold-warm",
        action="store_true",
        help="run both cached (warm) and --nonce uncached (cold) arms for cold-minus-warm TTFT",
    )
    parser.add_argument(
        "--compare-json",
        metavar="PATH",
        default=None,
        help="companion JSON report to compute cold-minus-warm TTFT delta across --prompt-repeats",
    )
    parser.add_argument("--label", default="", help="the name of this point in the sweep")
    parser.add_argument(
        "--json-out",
        help="write the report here (default: stdout; the human lines then go to stderr)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="warm-up rounds before the measured ones, one request each at the default "
        "concurrency (0 disables; warm-up rounds are measured but left out of the medians)",
    )
    parser.add_argument("--timeout", type=float, default=300, help="per-request timeout in seconds")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="how many requests a round sends at the same time (default 1)",
    )
    parser.add_argument(
        "--nonce",
        metavar="TEXT",
        default=None,
        help="prepend TEXT plus a per-rep unique suffix to each prompt so the prefix cache "
        "cannot be reused across reps",
    )
    parser.add_argument(
        "--capture-output",
        metavar="PATH",
        default=None,
        help="write every rep's streamed completion text to this JSON file for lane comparison",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="prove the harness against a loopback SSE server and exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the sweep and write the one report."""
    args = parse_args(argv)
    if args.selftest:
        return selftest()
    two_tier_vals = (
        args.tier1_port,
        args.tier1_key_file,
        args.tier2_port,
        args.tier2_key_file,
    )
    is_two_tier = any(val is not None for val in two_tier_vals)
    if is_two_tier:
        if not all(val is not None for val in two_tier_vals):
            print(
                "error: --tier1-port, --tier1-key-file, --tier2-port, and --tier2-key-file "
                "are all required in two-tier mode",
                file=sys.stderr,
            )
            return 2
        if args.port is not None or args.key_file is not None:
            print(
                "error: cannot combine --port/--key-file with --tier1-*/--tier2-*",
                file=sys.stderr,
            )
            return 2
    else:
        if args.tier1_prompt_repeat is not None or args.tier2_prompt_repeat is not None:
            print(
                "error: --tier1-prompt-repeat/--tier2-prompt-repeat require two-tier mode",
                file=sys.stderr,
            )
            return 2
        if args.port is None or not args.key_file:
            print("error: --port and --key-file are required (or run --selftest)", file=sys.stderr)
            return 2
    if args.reps < 1:
        print("error: --reps must be at least 1", file=sys.stderr)
        return 2
    if args.concurrency < 1:
        print("error: --concurrency must be at least 1", file=sys.stderr)
        return 2
    if args.max_tokens < 1:
        print("error: --max-tokens must be at least 1", file=sys.stderr)
        return 2
    if args.prompt_repeat < 1:
        print("error: --prompt-repeat must be at least 1", file=sys.stderr)
        return 2
    if args.tier1_prompt_repeat is not None and args.tier1_prompt_repeat < 1:
        print("error: --tier1-prompt-repeat must be at least 1", file=sys.stderr)
        return 2
    if args.tier2_prompt_repeat is not None and args.tier2_prompt_repeat < 1:
        print("error: --tier2-prompt-repeat must be at least 1", file=sys.stderr)
        return 2
    prompt_repeats_list: list[int] | None = None
    if args.prompt_repeats is not None:
        try:
            prompt_repeats_list = parse_prompt_repeats(args.prompt_repeats)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    compare_nonce: str | None = None
    compare_sweeps: dict[int, dict[str, Any]] = {}
    if args.compare_json is not None:
        try:
            compare_nonce, compare_sweeps = load_compare_sweeps(args.compare_json)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.capture_output and Path(args.capture_output).is_dir():
        print(
            f"error: --capture-output points to a directory: {args.capture_output}",
            file=sys.stderr,
        )
        return 2
    human = sys.stdout if args.json_out else sys.stderr
    nonce_note = f" | nonce {args.nonce!r}" if args.nonce is not None else ""

    if is_two_tier:
        try:
            t1_key, t1_key_prefix = read_api_key(args.tier1_key_file)
            t2_key, t2_key_prefix = read_api_key(args.tier2_key_file)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        default_repeats = prompt_repeats_list or [args.prompt_repeat]
        t1_repeats = (
            [args.tier1_prompt_repeat]
            if args.tier1_prompt_repeat is not None
            else default_repeats
        )
        t2_repeats = (
            [args.tier2_prompt_repeat]
            if args.tier2_prompt_repeat is not None
            else default_repeats
        )
        t1_url = f"http://{HOST}:{args.tier1_port}{ENDPOINT_PATH}"
        t2_url = f"http://{HOST}:{args.tier2_port}{ENDPOINT_PATH}"
        print(
            f"two-tier | tier1 {t1_url} repeat={t1_repeats} key {t1_key_prefix}"
            f" | tier2 {t2_url} repeat={t2_repeats} key {t2_key_prefix}"
            f"{nonce_note} | {args.reps} reps x {args.concurrency} | max_tokens {args.max_tokens}",
            file=human,
        )
        print_lock = threading.Lock()
        barrier = threading.Barrier(2)
        lane_results: dict[str, dict[str, Any]] = {}
        lane_errors: list[tuple[str, BaseException]] = []

        def run_tier_worker(
            tier_name: str, url: str, key: str, repeat_list: list[int]
        ) -> None:
            try:
                lane_results[tier_name] = _run_lane_sweeps(
                    url=url,
                    key=key,
                    repeat_list=repeat_list,
                    max_tokens=args.max_tokens,
                    concurrency=args.concurrency,
                    warmup_rounds=args.warmup,
                    measured_rounds=args.reps,
                    timeout=args.timeout,
                    nonce=args.nonce,
                    pair_cold_warm=args.pair_cold_warm,
                    compare_nonce=compare_nonce,
                    compare_sweeps=compare_sweeps,
                    human=human,
                    print_lock=print_lock,
                    tag=tier_name,
                    tag_prompt_repeat=len(repeat_list) > 1,
                    barrier=barrier,
                )
            except BaseException as exc:  # noqa: BLE001 - capture worker failures
                barrier.abort()
                lane_errors.append((tier_name, exc))

        thread1 = threading.Thread(
            target=run_tier_worker,
            args=("tier1", t1_url, t1_key, t1_repeats),
            daemon=True,
        )
        thread2 = threading.Thread(
            target=run_tier_worker,
            args=("tier2", t2_url, t2_key, t2_repeats),
            daemon=True,
        )
        thread1.start()
        thread2.start()
        thread1.join()
        thread2.join()
        if lane_errors:
            tier_name, exc = lane_errors[0]
            print(f"error: {tier_name} worker failed: {exc}", file=sys.stderr)
            return 1
        t1_res = lane_results["tier1"]
        t2_res = lane_results["tier2"]
        concurrent_started = min(t1_res["measured_started"], t2_res["measured_started"])
        concurrent_ended = max(t1_res["measured_ended"], t2_res["measured_ended"])
        concurrent_wall_ms = max(0.0, (concurrent_ended - concurrent_started) * 1000.0)
        two_tier = build_two_tier_section(
            tier1_port=args.tier1_port,
            tier1_url=t1_url,
            tier1_key_prefix=t1_key_prefix,
            tier1_repeats=t1_repeats,
            tier1_result=t1_res,
            tier2_port=args.tier2_port,
            tier2_url=t2_url,
            tier2_key_prefix=t2_key_prefix,
            tier2_repeats=t2_repeats,
            tier2_result=t2_res,
            concurrent_wall_ms=concurrent_wall_ms,
        )
        warmups = t1_res["warmups"] + t2_res["warmups"]
        reps = t1_res["reps"] + t2_res["reps"]
        warmup_texts = t1_res["warmup_texts"] + t2_res["warmup_texts"]
        rep_texts = t1_res["rep_texts"] + t2_res["rep_texts"]
        base_prompt = build_prompt(t1_repeats[0])
        report = build_report(
            label=args.label,
            port=args.tier1_port,
            prompt=base_prompt,
            key_prefix=t1_key_prefix,
            reps=reps,
            warmups=warmups,
            max_tokens=args.max_tokens,
            prompt_repeat=t1_repeats[0],
            timeout=args.timeout,
            concurrency=args.concurrency,
            nonce=args.nonce,
            capture_output=args.capture_output,
            two_tier=two_tier,
            ports=[args.tier1_port, args.tier2_port],
            endpoints=[t1_url, t2_url],
        )
        print_summary(human, report)
        print_two_tier_summary(human, two_tier)
        two_tier_capture: dict[str, Any] | None = {
            "tier1": build_capture_report(
                nonce=args.nonce,
                prompt_repeat=t1_repeats[0],
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
                warmups=t1_res["warmups"],
                reps=t1_res["reps"],
                warmup_texts=t1_res["warmup_texts"],
                rep_texts=t1_res["rep_texts"],
                prompt_repeats=t1_repeats if len(t1_repeats) > 1 else None,
            ),
            "tier2": build_capture_report(
                nonce=args.nonce,
                prompt_repeat=t2_repeats[0],
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
                warmups=t2_res["warmups"],
                reps=t2_res["reps"],
                warmup_texts=t2_res["warmup_texts"],
                rep_texts=t2_res["rep_texts"],
                prompt_repeats=t2_repeats if len(t2_repeats) > 1 else None,
            ),
        }
        prompt_repeat_for_capture = t1_repeats[0]
        capture_repeats = prompt_repeats_list
    else:
        try:
            key, key_prefix = read_api_key(args.key_file)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        repeat_list = prompt_repeats_list or [args.prompt_repeat]
        base_prompt = build_prompt(repeat_list[0])
        url = f"http://{HOST}:{args.port}{ENDPOINT_PATH}"
        repeat_note = (
            f" | repeats {','.join(str(r) for r in prompt_repeats_list)}"
            if prompt_repeats_list is not None
            else ""
        )
        print(
            f"lane {url} | key sha256 {key_prefix} | prompt sha256 {sha_prefix(base_prompt)}"
            f"{nonce_note}{repeat_note} | {args.reps} reps x {args.concurrency}"
            f" | max_tokens {args.max_tokens}",
            file=human,
        )
        lane_res = _run_lane_sweeps(
            url=url,
            key=key,
            repeat_list=repeat_list,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            warmup_rounds=args.warmup,
            measured_rounds=args.reps,
            timeout=args.timeout,
            nonce=args.nonce,
            pair_cold_warm=args.pair_cold_warm,
            compare_nonce=compare_nonce,
            compare_sweeps=compare_sweeps,
            human=human,
            tag_prompt_repeat=prompt_repeats_list is not None,
        )
        warmups = lane_res["warmups"]
        reps = lane_res["reps"]
        warmup_texts = lane_res["warmup_texts"]
        rep_texts = lane_res["rep_texts"]
        sweeps_out = lane_res["sweeps"] if prompt_repeats_list is not None else None
        report = build_report(
            label=args.label,
            port=args.port,
            prompt=base_prompt,
            key_prefix=key_prefix,
            reps=reps,
            warmups=warmups,
            max_tokens=args.max_tokens,
            prompt_repeat=repeat_list[0],
            timeout=args.timeout,
            concurrency=args.concurrency,
            nonce=args.nonce,
            capture_output=args.capture_output,
            prompt_repeats=prompt_repeats_list,
            sweeps=sweeps_out,
        )
        if prompt_repeats_list is None and (args.pair_cold_warm or args.compare_json is not None):
            sweep0 = lane_res["sweeps"][0]
            for key_name in (
                "cold_ttft_ms",
                "warm_ttft_ms",
                "cold_minus_warm_ttft_ms",
                "cold_warm_source",
            ):
                report[key_name] = sweep0[key_name]
        print_summary(human, report)
        if sweeps_out is not None:
            print_sweep_summary(human, sweeps_out)
        two_tier_capture = None
        prompt_repeat_for_capture = repeat_list[0]
        capture_repeats = prompt_repeats_list
    payload = json.dumps(report, indent=2) + "\n"
    if args.json_out:
        try:
            Path(args.json_out).write_text(payload, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write {args.json_out}: {exc}", file=sys.stderr)
            return 2
        print(f"report written to {args.json_out}", file=human)
    if args.capture_output:
        capture = build_capture_report(
            nonce=args.nonce,
            prompt_repeat=prompt_repeat_for_capture,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            warmups=warmups,
            reps=reps,
            warmup_texts=warmup_texts,
            rep_texts=rep_texts,
            prompt_repeats=capture_repeats,
            two_tier_capture=two_tier_capture,
        )
        capture_payload = json.dumps(capture, indent=2, ensure_ascii=False) + "\n"
        try:
            Path(args.capture_output).write_text(capture_payload, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write {args.capture_output}: {exc}", file=sys.stderr)
            return 2
        print(f"captured output written to {args.capture_output}", file=human)
    if not args.json_out:
        sys.stdout.write(payload)
    return 0 if report["ok"] else 1


SELFTEST_TOKENS = 8
SELFTEST_PRE_DELAY = 0.05
SELFTEST_TOKEN_GAP = 0.004
SELFTEST_ENGINE_RATE = 123.4


def _fabricated_sse(body: dict[str, Any]) -> Iterator[bytes]:
    """The SSE bytes the lane sends, fabricated locally with the same pauses.

    This is the stream the loopback server serves; it is also what the in-process
    transport feeds to the parser when the host forbids listening sockets.
    """
    model = body.get("model") or ""

    def chunk(obj: dict[str, Any]) -> bytes:
        return b"data: " + json.dumps(obj).encode("utf-8") + b"\n\n"

    yield chunk(
        {
            "id": "selftest",
            "object": "chat.completion.chunk",
            "model": MODEL,
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
            ],
        }
    )
    if model == "selftest-empty":
        yield b"data: [DONE]\n\n"
        return
    if model == "selftest-error":
        yield chunk({"error": {"message": "engine exploded", "type": "server_error"}})
        yield b"data: [DONE]\n\n"
        return
    time.sleep(SELFTEST_PRE_DELAY)
    prompt_text = _extract_prompt(body) or ""
    echo_tag = prompt_text.split(":", 1)[0] if prompt_text.startswith("cmp-echo-") else None
    for index in range(SELFTEST_TOKENS):
        token_text = f" {echo_tag}" if index == 0 and echo_tag is not None else f" token{index}"
        yield chunk(
            {
                "id": "selftest",
                "object": "chat.completion.chunk",
                "model": MODEL,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": token_text},
                        "finish_reason": None,
                    }
                ],
            }
        )
        time.sleep(SELFTEST_TOKEN_GAP)
    final = {
        "id": "selftest",
        "object": "chat.completion.chunk",
        "model": MODEL,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    if model != "selftest-no-usage":
        final["usage"] = {
            "prompt_tokens": 500,
            "completion_tokens": SELFTEST_TOKENS,
            "total_tokens": 500 + SELFTEST_TOKENS,
        }
        final["timings"] = {
            "predicted_n": SELFTEST_TOKENS,
            "predicted_ms": 64.0,
            "predicted_per_second": SELFTEST_ENGINE_RATE,
        }
    yield chunk(final)
    yield b"data: [DONE]\n\n"


def _offline_request(
    body: dict[str, Any], *, text_out: list[str] | None = None
) -> dict[str, Any]:
    """The same measurement without a socket: the fabricated stream feeds the same parser."""
    record = _blank_record()
    prompt_text = _extract_prompt(body)
    if prompt_text is not None:
        record["prompt_sha256_prefix"] = sha_prefix(prompt_text)
    parts: list[str] = []
    started = time.perf_counter()
    first_token, usage = _read_sse(_fabricated_sse(body), record, parts_out=parts)
    ended = time.perf_counter()
    if text_out is not None:
        text_out.append("".join(parts))
    _finish(record, started, ended, first_token, usage)
    return record


def selftest() -> int:
    """Prove the harness against a fabricated SSE stream on a loopback server (no GPU host).

    It checks the timing math, the token counting (the usage chunk and the delta fallback),
    the nonce uniqueness, the captured output parity, the failure kinds (401, timeout, an
    error chunk in the stream, a closed port) and the report's median and spread math.
    """
    import http.server
    import io
    import tempfile
    import unittest.mock
    from email import message_from_bytes

    key = "selftest-key"
    tier2_key = "selftest-tier2-key"
    tokens = SELFTEST_TOKENS
    pre_delay = SELFTEST_PRE_DELAY
    engine_rate = SELFTEST_ENGINE_RATE
    failures: list[str] = []
    seen_lock = threading.Lock()
    seen_prompts: list[str] = []

    def iter_sse(
        payload_obj: dict[str, Any],
        *,
        extra_pre_delay: float = 0.0,
        extra_token_gap: float = 0.0,
    ) -> Iterator[bytes]:
        for idx, chunk_bytes in enumerate(_fabricated_sse(payload_obj)):
            if idx == 1 and extra_pre_delay > 0:
                time.sleep(extra_pre_delay)
            yield chunk_bytes
            if 1 <= idx <= tokens and extra_token_gap > 0:
                time.sleep(extra_token_gap)

    def make_handler(
        expected_key: str, *, extra_pre: float = 0.0, extra_gap: float = 0.0
    ) -> type:
        class LaneHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass  # the self test keeps its output clean

            def do_POST(self) -> None:  # noqa: N802 - the name http.server uses
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    body = {}
                if self.headers.get("Authorization") != "Bearer " + expected_key:
                    payload = json.dumps({"error": {"message": "invalid api key"}}).encode("utf-8")
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                model = body.get("model") or ""
                if model == "selftest-timeout":
                    time.sleep(5.0)  # longer than the timeout the test uses
                    return
                prompt_text = _extract_prompt(body)
                if prompt_text is not None:
                    with seen_lock:
                        seen_prompts.append(prompt_text)
                cold_delay = (
                    0.025 if prompt_text and prompt_text.startswith("selftest-cold-") else 0.0
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for line in iter_sse(
                    body,
                    extra_pre_delay=extra_pre + cold_delay,
                    extra_token_gap=extra_gap,
                ):
                    self.wfile.write(line)
                    self.wfile.flush()

        return LaneHandler

    Handler = make_handler(key)
    Tier2Handler = make_handler(tier2_key, extra_pre=0.03, extra_gap=0.004)

    def check(name: str, condition: bool, detail: str = "") -> None:
        if condition:
            print(f"ok   {name}")
        else:
            failures.append(f"{name}: {detail}")
            print(f"FAIL {name}: {detail}")

    server = None
    server2 = None
    port = 0
    port2 = 0
    url = ""
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server2 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Tier2Handler)
    except OSError as exc:
        print(f"note: this host forbids listening sockets ({exc}); the in-process path is used")
    if server is not None:
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        url = f"http://{HOST}:{port}{ENDPOINT_PATH}"
        print(f"note: the loopback server is on {url}")
    if server2 is not None:
        server2.daemon_threads = True
        threading.Thread(target=server2.serve_forever, daemon=True).start()
        port2 = server2.server_address[1]
    body = build_body("selftest prompt", 32)

    def request(model: str, request_key: str, timeout: float) -> dict[str, Any]:
        """One request against the fabricated stream, over the socket when the host allows one."""
        payload = dict(body)
        payload["model"] = model
        if server is not None:
            return measure_request(url, request_key, payload, timeout)
        return _offline_request(payload)

    def http_bytes(payload: dict[str, Any], request_key: str) -> bytes:
        """The bytes the fake server writes for one request, without any socket."""
        raw = json.dumps(payload).encode("utf-8")
        handler = Handler.__new__(Handler)
        handler.rfile = io.BytesIO(raw)
        handler.wfile = io.BytesIO()
        handler.command = "POST"
        handler.path = ENDPOINT_PATH
        handler.request_version = "HTTP/1.1"
        handler.requestline = f"POST {ENDPOINT_PATH} HTTP/1.1"
        handler.close_connection = False
        handler.headers = message_from_bytes(
            f"Content-Length: {len(raw)}\r\nAuthorization: Bearer {request_key}\r\n\r\n".encode()
        )
        handler.do_POST()
        return handler.wfile.getvalue()

    try:
        raw = http_bytes(dict(body), key)
        check(
            "the HTTP response is a 200 with the event stream content type",
            raw.startswith(b"HTTP/1.1 200 OK\r\n") and b"Content-Type: text/event-stream" in raw,
            repr(raw[:120]),
        )
        check(
            "the response body is SSE data lines and the done marker",
            b"data: " in raw and raw.endswith(b"data: [DONE]\n\n"),
            repr(raw[-60:]),
        )
        denied = http_bytes(dict(body), "the-wrong-key")
        check(
            "a refused key answers 401 with the error body",
            denied.startswith(b"HTTP/1.1 401 Unauthorized\r\n")
            and b"invalid api key" in denied,
            repr(denied[:160]),
        )
        record = request(MODEL, key, 10.0)
        check("a streamed completion succeeds", record["ok"], repr(record["error"]))
        if server is not None:
            check(
                "the HTTP status is 200",
                record["http_status"] == 200,
                str(record["http_status"]),
            )
        check(
            "the usage chunk gives the completion tokens",
            record["completion_tokens"] == tokens
            and record["completion_token_source"] == "usage_chunk",
            f"{record['completion_tokens']} / {record['completion_token_source']}",
        )
        check(
            "the content deltas are counted",
            record["content_chunks"] == tokens,
            str(record["content_chunks"]),
        )
        check(
            "the prompt tokens come from the usage chunk",
            record["prompt_tokens"] == 500,
            str(record["prompt_tokens"]),
        )
        check(
            "the engine's own rate is captured",
            record["engine_predicted_per_second"] == engine_rate,
            str(record["engine_predicted_per_second"]),
        )
        check(
            "the served model is recorded",
            record["served_model"] == MODEL,
            str(record["served_model"]),
        )
        check(
            "the first token waits for the engine",
            record["ttft_ms"] >= pre_delay * 1000 * 0.8,
            f"{record['ttft_ms']} ms",
        )
        check(
            "the first token comes before the end",
            0 < record["ttft_ms"] < record["wall_ms"],
            f"{record['ttft_ms']} / {record['wall_ms']}",
        )
        expected_total = record["wall_ms"] / tokens
        check(
            "ms per token is the wall time over the tokens",
            abs(record["ms_per_token_total"] - expected_total) < 1e-3,
            f"{record['ms_per_token_total']} vs {expected_total}",
        )
        expected_decode = (record["wall_ms"] - record["ttft_ms"]) / tokens
        check(
            "ms per decode token leaves the first token out",
            abs(record["ms_per_token_decode"] - expected_decode) < 1e-3,
            f"{record['ms_per_token_decode']} vs {expected_decode}",
        )
        check(
            "the decode rate is the inverse of the decode ms per token",
            abs(record["tok_s_decode"] - 1000.0 / record["ms_per_token_decode"]) < 0.05,
            str(record["tok_s_decode"]),
        )
        check(
            "the total rate is the inverse of the total ms per token",
            abs(record["tok_s_total"] - 1000.0 / record["ms_per_token_total"]) < 0.05,
            str(record["tok_s_total"]),
        )

        record = request("selftest-no-usage", key, 10.0)
        check(
            "without a usage chunk the deltas give the token count",
            record["completion_tokens"] == tokens
            and record["completion_token_source"] == "delta_count",
            f"{record['completion_tokens']} / {record['completion_token_source']}",
        )

        record = request("selftest-error", key, 10.0)
        check(
            "an error chunk inside the stream fails the request",
            record["error_kind"] == "stream_error",
            f"{record['error_kind']} / {record['error']}",
        )

        record = request("selftest-empty", key, 10.0)
        check(
            "a stream with neither content nor usage is an empty stream",
            record["error_kind"] == "empty_stream" and not record["ok"],
            f"{record['error_kind']} / {record['error']}",
        )

        if server is not None:
            record = request(MODEL, "the-wrong-key", 10.0)
            check(
                "a wrong key is a 401 and not a connection error",
                record["error_kind"] == "unauthorized" and record["http_status"] == 401,
                f"{record['error_kind']} / {record['http_status']}",
            )
            check(
                "the 401 body is reported",
                "invalid api key" in (record["error_body"] or ""),
                repr(record["error_body"]),
            )
            record = request("selftest-timeout", key, 0.5)
            check(
                "a lane that does not answer in time is a timeout",
                record["error_kind"] == "timeout",
                f"{record['error_kind']} / {record['error']}",
            )
        else:
            denied = urllib.error.HTTPError(
                url or "http://127.0.0.1/",
                401,
                "Unauthorized",
                {},
                io.BytesIO(b'{"error": {"message": "invalid api key"}}'),
            )
            kind, message = _classify(denied)
            check(
                "a 401 is classified as unauthorized",
                kind == "unauthorized" and "401" in message,
                f"{kind} / {message}",
            )
            check(
                "the 401 body is reported",
                "invalid api key" in _read_error_body(denied),
                repr(_read_error_body(denied)),
            )
            kind, message = _classify(urllib.error.URLError(ConnectionRefusedError(111, "refused")))
            check(
                "a refused connection is a connection error",
                kind == "connection_error",
                f"{kind} / {message}",
            )
            kind, message = _classify(urllib.error.URLError(TimeoutError("timed out")))
            check("a timed-out connection is a timeout", kind == "timeout", f"{kind} / {message}")
            kind, message = _classify(socket.timeout("timed out"))  # noqa: UP041 - a 3.9 socket timeout
            check("a raw socket timeout is a timeout", kind == "timeout", f"{kind} / {message}")

        def one_round(index: int) -> dict[str, Any]:
            """One measured round, over the socket when the host allows one."""
            if server is not None:
                rep = run_round(url, key, body, 1, 10.0)
            else:
                record = _offline_request(body)
                rep = {
                    "concurrency": 1,
                    "burst_wall_ms": record["wall_ms"],
                    "total_completion_tokens": record["completion_tokens"] or 0,
                    "aggregate_tok_s": record["tok_s_total"],
                    "prompt_sha256_prefix": record.get("prompt_sha256_prefix"),
                    "ok": record["ok"],
                    "requests": [record],
                }
            rep["index"] = index
            return rep

        prompt = build_prompt(12)
        rounds = [one_round(index) for index in range(3)]
        warm = one_round(0)
        report = build_report(
            label="selftest",
            port=port,
            prompt=prompt,
            key_prefix=sha_prefix(key),
            reps=rounds,
            warmups=[warm],
            max_tokens=32,
            prompt_repeat=12,
            timeout=10.0,
            concurrency=1,
        )
        ttfts = sorted(rep["requests"][0]["ttft_ms"] for rep in rounds)
        check(
            "the summary median is the median of the reps",
            abs(report["summary"]["ttft_ms"]["median"] - statistics.median(ttfts)) < 1e-3,
            f"{report['summary']['ttft_ms']['median']} vs {statistics.median(ttfts)}",
        )
        check(
            "the warm-up round is left out of the medians",
            report["summary"]["ttft_ms"]["n"] == 3,
            str(report["summary"]["ttft_ms"]["n"]),
        )
        walls = [rep["requests"][0]["wall_ms"] for rep in rounds]
        check(
            "the spread is the max minus the min",
            abs(report["summary"]["wall_ms"]["spread"] - (max(walls) - min(walls))) < 1e-3,
            str(report["summary"]["wall_ms"]["spread"]),
        )
        check(
            "the report names the label, the port and the reps",
            report["label"] == "selftest" and report["port"] == port and len(report["reps"]) == 3,
            f"{report['label']} / {report['port']} / {len(report['reps'])}",
        )
        check(
            "the report carries the prompt hash and the timestamp",
            report["prompt_sha256_prefix"] == sha_prefix(prompt)
            and report["timestamp"].endswith("Z"),
            f"{report['prompt_sha256_prefix']} / {report['timestamp']}",
        )
        check("the report never carries the key", key not in json.dumps(report), "the key leaked")
        check(
            "the report is JSON serialisable",
            json.loads(json.dumps(report))["schema"] == SCHEMA,
            SCHEMA,
        )

        base_prompt = build_prompt(12)
        nonce_prompts = [
            base_prompt,
            build_prompt(12, "selftest-nonce", phase="warmup", rep_index=0),
            build_prompt(12, "selftest-nonce", phase="measured", rep_index=0),
            build_prompt(12, "selftest-nonce", phase="measured", rep_index=1),
            build_prompt(12, "selftest-nonce", phase="measured", rep_index=0, request_index=1),
        ]
        check(
            "a nonce changes the prompt across warmup, reps and concurrent requests",
            len(set(nonce_prompts)) == len(nonce_prompts)
            and len({sha_prefix(p) for p in nonce_prompts}) == len(nonce_prompts)
            and all(p.startswith("selftest-nonce") and p.endswith(base_prompt)
                    for p in nonce_prompts[1:]),
            str([sha_prefix(p) for p in nonce_prompts]),
        )
        expected_plain = "".join(f" token{i}" for i in range(tokens))
        offline_texts: list[str] = []
        offline_rec = _offline_request(build_body(nonce_prompts[2], 32), text_out=offline_texts)
        check(
            "offline request captures the exact streamed text and hash",
            offline_texts == [expected_plain]
            and offline_rec["output_sha256_prefix"] == sha_prefix(expected_plain)
            and offline_rec["prompt_sha256_prefix"] == sha_prefix(nonce_prompts[2]),
            repr(offline_texts),
        )

        class _FakeSSEResponse:
            def __init__(
                self,
                payload_obj: dict[str, Any],
                *,
                extra_pre_delay: float = 0.0,
                extra_token_gap: float = 0.0,
            ) -> None:
                self.status = 200
                self._chunks = iter_sse(
                    payload_obj,
                    extra_pre_delay=extra_pre_delay,
                    extra_token_gap=extra_token_gap,
                )

            def getcode(self) -> int:
                return self.status

            def __iter__(self) -> Iterator[bytes]:
                for chunk_bytes in self._chunks:
                    yield from chunk_bytes.splitlines(keepends=True)

            def __enter__(self) -> _FakeSSEResponse:
                return self

            def __exit__(self, *args: Any) -> None:
                pass

        cli_port = port if server is not None else 18081
        tier2_cli_port = port2 if server2 is not None else 18082

        def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeSSEResponse:
            del timeout
            parsed_port = urllib.parse.urlparse(req.full_url).port
            expected = tier2_key if parsed_port == tier2_cli_port else key
            if req.get_header("Authorization") != "Bearer " + expected:
                raise urllib.error.HTTPError(
                    req.full_url,
                    401,
                    "Unauthorized",
                    {},
                    io.BytesIO(b'{"error": {"message": "invalid api key"}}'),
                )
            payload_obj = json.loads((req.data or b"{}").decode("utf-8"))
            prompt_text = _extract_prompt(payload_obj)
            if prompt_text is not None:
                with seen_lock:
                    seen_prompts.append(prompt_text)
            cold_delay = (
                0.025 if prompt_text and prompt_text.startswith("selftest-cold-") else 0.0
            )
            if parsed_port == tier2_cli_port:
                return _FakeSSEResponse(
                    payload_obj,
                    extra_pre_delay=0.03 + cold_delay,
                    extra_token_gap=0.004,
                )
            return _FakeSSEResponse(payload_obj, extra_pre_delay=cold_delay)

        transport_ctx: Any = (
            contextlib.nullcontext()
            if server is not None
            else unittest.mock.patch("urllib.request.urlopen", side_effect=fake_urlopen)
        )
        with transport_ctx, tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            key_path = tmp / "server.json"
            key_path.write_text(json.dumps({"api_key": key}), encoding="utf-8")
            tier2_key_path = tmp / "server-b.json"
            tier2_key_path.write_text(json.dumps({"api_key": tier2_key}), encoding="utf-8")
            rep_a_path = tmp / "laneA-report.json"
            cap_a_path = tmp / "laneA-capture.json"
            rep_b_path = tmp / "laneB-report.json"
            cap_b_path = tmp / "laneB-capture.json"

            with seen_lock:
                seen_prompts.clear()

            def run_quiet(argv: list[str]) -> tuple[int, str]:
                out = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                    return main(argv), out.getvalue()

            exit_a, _ = run_quiet(
                [
                    "--port",
                    str(cli_port),
                    "--key-file",
                    str(key_path),
                    "--reps",
                    "3",
                    "--warmup",
                    "1",
                    "--nonce",
                    "cmp-echo",
                    "--label",
                    "lane-a",
                    "--json-out",
                    str(rep_a_path),
                    "--capture-output",
                    str(cap_a_path),
                ]
            )
            with seen_lock:
                wire_a = list(seen_prompts)
            check("CLI run with --nonce and --capture-output exits 0", exit_a == 0, str(exit_a))
            check(
                "server receives unique prompts on every warmup and measured rep",
                len(wire_a) == 4
                and len(set(wire_a)) == 4
                and all(p.startswith("cmp-echo-") and p.endswith(base_prompt) for p in wire_a),
                str(len(wire_a)),
            )
            rep_a = json.loads(rep_a_path.read_text(encoding="utf-8"))
            rep_hashes = [rep_a["warmup"][0]["prompt_sha256_prefix"]] + [
                r["prompt_sha256_prefix"] for r in rep_a["reps"]
            ]
            check(
                "JSON report records distinct per-rep prompt sha256 prefixes",
                rep_a["nonce"] == "cmp-echo"
                and rep_a["capture_output"] == str(cap_a_path)
                and len(set(rep_hashes)) == 4
                and rep_hashes == [sha_prefix(p) for p in wire_a],
                str(rep_hashes),
            )
            cap_a = json.loads(cap_a_path.read_text(encoding="utf-8"))
            expected_a = [
                f" {p.split(':', 1)[0]}" + "".join(f" token{i}" for i in range(1, tokens))
                for p in wire_a
            ]
            captured_a = [cap_a["warmup"][0]["text"]] + [r["text"] for r in cap_a["reps"]]
            captured_reqs_a = [cap_a["warmup"][0]["requests"][0]["text"]] + [
                r["requests"][0]["text"] for r in cap_a["reps"]
            ]
            check(
                "captured output matches the fake server stream for every rep",
                cap_a["schema"] == CAPTURE_SCHEMA
                and len(set(captured_a)) == 4
                and captured_a == expected_a
                and captured_reqs_a == expected_a,
                repr(captured_a),
            )
            exit_b, _ = run_quiet(
                [
                    "--port",
                    str(cli_port),
                    "--key-file",
                    str(key_path),
                    "--reps",
                    "3",
                    "--warmup",
                    "1",
                    "--nonce",
                    "cmp-echo",
                    "--label",
                    "lane-b",
                    "--json-out",
                    str(rep_b_path),
                    "--capture-output",
                    str(cap_b_path),
                ]
            )
            check(
                "two runs with same --nonce write byte-for-byte identical capture files",
                exit_b == 0 and cap_a_path.read_bytes() == cap_b_path.read_bytes(),
                f"exit={exit_b}",
            )
            conc_rep = tmp / "conc-report.json"
            conc_cap = tmp / "conc-capture.json"
            with seen_lock:
                seen_prompts.clear()
            exit_c, _ = run_quiet(
                [
                    "--port",
                    str(cli_port),
                    "--key-file",
                    str(key_path),
                    "--reps",
                    "1",
                    "--warmup",
                    "0",
                    "--concurrency",
                    "2",
                    "--nonce",
                    "cmp-echo",
                    "--json-out",
                    str(conc_rep),
                    "--capture-output",
                    str(conc_cap),
                ]
            )
            conc_cap_data = json.loads(conc_cap.read_text(encoding="utf-8"))
            conc_reqs = conc_cap_data["reps"][0]["requests"]
            check(
                "concurrent requests with --nonce get distinct prompts and captured texts",
                exit_c == 0
                and len(conc_reqs) == 2
                and conc_reqs[0]["prompt_sha256_prefix"]
                != conc_reqs[1]["prompt_sha256_prefix"]
                and conc_reqs[0]["text"] != conc_reqs[1]["text"],
                repr(conc_reqs),
            )
            exit_d, stdout_d = run_quiet(
                [
                    "--port",
                    str(cli_port),
                    "--key-file",
                    str(key_path),
                    "--reps",
                    "2",
                    "--warmup",
                    "0",
                ]
            )
            rep_d = json.loads(stdout_d)
            check(
                "default run without --nonce or --capture-output preserves stdout JSON",
                exit_d == 0
                and rep_d["nonce"] is None
                and rep_d["capture_output"] is None
                and rep_d["reps"][0]["prompt_sha256_prefix"] == sha_prefix(base_prompt)
                and rep_d["reps"][1]["prompt_sha256_prefix"] == sha_prefix(base_prompt),
                str(rep_d.get("nonce")),
            )

            sweep_warm_path = tmp / "sweep-warm.json"
            exit_sw, _ = run_quiet(
                [
                    "--port",
                    str(cli_port),
                    "--key-file",
                    str(key_path),
                    "--prompt-repeats",
                    "12,30",
                    "--reps",
                    "2",
                    "--warmup",
                    "1",
                    "--json-out",
                    str(sweep_warm_path),
                ]
            )
            rep_sw = json.loads(sweep_warm_path.read_text(encoding="utf-8"))
            sweeps_w = rep_sw.get("sweeps") or []
            check(
                "--prompt-repeats sweeps each prompt length and records sweeps[]",
                exit_sw == 0
                and rep_sw.get("prompt_repeats") == [12, 30]
                and len(sweeps_w) == 2
                and sweeps_w[0]["prompt_repeat"] == 12
                and sweeps_w[1]["prompt_repeat"] == 30
                and sweeps_w[1]["prompt_chars"] > sweeps_w[0]["prompt_chars"]
                and all(s["summary"]["ttft_ms"]["n"] == 2 for s in sweeps_w)
                and all(s["cold_minus_warm_ttft_ms"] is not None for s in sweeps_w),
                repr([s.get("prompt_repeat") for s in sweeps_w]),
            )

            sweep_pair_path = tmp / "sweep-pair.json"
            exit_sp, _ = run_quiet(
                [
                    "--port",
                    str(cli_port),
                    "--key-file",
                    str(key_path),
                    "--prompt-repeats",
                    "12,30",
                    "--nonce",
                    "selftest-cold",
                    "--pair-cold-warm",
                    "--reps",
                    "2",
                    "--warmup",
                    "1",
                    "--json-out",
                    str(sweep_pair_path),
                ]
            )
            rep_sp = json.loads(sweep_pair_path.read_text(encoding="utf-8"))
            sweeps_p = rep_sp.get("sweeps") or []
            check(
                "--prompt-repeats with --nonce and --pair-cold-warm records positive TTFT delta",
                exit_sp == 0
                and len(sweeps_p) == 2
                and all(s["cold_warm_source"] == "nonce_paired_vs_cached" for s in sweeps_p)
                and all(
                    (s["cold_minus_warm_ttft_ms"] or 0.0) > 10.0
                    and s["warm_summary"]["ttft_ms"]["n"] == 2
                    for s in sweeps_p
                ),
                repr([
                    (s.get("cold_minus_warm_ttft_ms"), s.get("cold_warm_source"))
                    for s in sweeps_p
                ]),
            )

            sweep_cmp_path = tmp / "sweep-cmp.json"
            exit_sc, _ = run_quiet(
                [
                    "--port",
                    str(cli_port),
                    "--key-file",
                    str(key_path),
                    "--prompt-repeats",
                    "12,30",
                    "--nonce",
                    "selftest-cold",
                    "--compare-json",
                    str(sweep_warm_path),
                    "--reps",
                    "2",
                    "--warmup",
                    "1",
                    "--json-out",
                    str(sweep_cmp_path),
                ]
            )
            rep_sc = json.loads(sweep_cmp_path.read_text(encoding="utf-8"))
            sweeps_c = rep_sc.get("sweeps") or []
            check(
                "--prompt-repeats with --nonce and --compare-json computes cold-minus-warm delta",
                exit_sc == 0
                and len(sweeps_c) == 2
                and all(s["cold_warm_source"] == "nonce_vs_compare_json" for s in sweeps_c)
                and all((s["cold_minus_warm_ttft_ms"] or 0.0) > 10.0 for s in sweeps_c),
                repr([
                    (s.get("cold_minus_warm_ttft_ms"), s.get("cold_warm_source"))
                    for s in sweeps_c
                ]),
            )

            exit_bad_sw, _ = run_quiet(
                [
                    "--port",
                    str(cli_port),
                    "--key-file",
                    str(key_path),
                    "--prompt-repeats",
                    "12,0",
                ]
            )
            check(
                "invalid --prompt-repeats returns exit code 2",
                exit_bad_sw == 2,
                str(exit_bad_sw),
            )

            two_tier_path = tmp / "two-tier.json"
            exit_tt, _ = run_quiet(
                [
                    "--tier1-port",
                    str(cli_port),
                    "--tier1-key-file",
                    str(key_path),
                    "--tier2-port",
                    str(tier2_cli_port),
                    "--tier2-key-file",
                    str(tier2_key_path),
                    "--tier1-prompt-repeat",
                    "40",
                    "--tier2-prompt-repeat",
                    "12",
                    "--reps",
                    "2",
                    "--warmup",
                    "1",
                    "--label",
                    "selftest-two-tier",
                    "--json-out",
                    str(two_tier_path),
                ]
            )
            rep_tt_raw = two_tier_path.read_text(encoding="utf-8")
            rep_tt = json.loads(rep_tt_raw)
            tt = rep_tt.get("two_tier") or {}
            t1 = tt.get("tier1") or {}
            t2 = tt.get("tier2") or {}
            imb = tt.get("imbalance") or {}
            tp = tt.get("throughput_tok_s") or {}
            wall_sum = t1.get("lane_wall_ms", 0.0) + t2.get("lane_wall_ms", 0.0)
            check(
                "two-tier dual-lane mode runs concurrently and writes two_tier{}",
                exit_tt == 0
                and tt.get("mode") == "dual_lane_concurrent"
                and t1.get("port") == cli_port
                and t2.get("port") == tier2_cli_port
                and t1.get("prompt_repeat") == 40
                and t2.get("prompt_repeat") == 12
                and t1.get("prompt_chars", 0) > t2.get("prompt_chars", 0)
                and tt["concurrent_wall_ms"] < wall_sum * 0.9,
                repr(
                    {
                        "exit": exit_tt,
                        "wall": tt.get("concurrent_wall_ms"),
                        "t1": t1.get("lane_wall_ms"),
                        "t2": t2.get("lane_wall_ms"),
                    }
                ),
            )
            check(
                "two_tier records asymmetric throughput, TTFT p50/max, and tier imbalance",
                (tp.get("tier1_effective") or 0) > (tp.get("tier2_effective") or 0)
                and (tp.get("combined_effective") or 0) > (tp.get("tier1_effective") or 0)
                and (tt["ttft_p50_ms"]["tier2"] or 0) > (tt["ttft_p50_ms"]["tier1"] or 0)
                and (tt["ttft_max_ms"]["combined"] or 0) >= (tt["ttft_p50_ms"]["combined"] or 0)
                and (imb.get("throughput_ratio_tier1_over_tier2") or 0) > 1.0
                and (imb.get("ttft_p50_ratio_tier2_over_tier1") or 0) > 1.0
                and 0.0 < (imb.get("throughput_skew_index") or 0) < 1.0,
                repr({"tp": tp, "ttft_p50": tt.get("ttft_p50_ms"), "imb": imb}),
            )
            check(
                "two-tier report never leaks either API key",
                key not in rep_tt_raw and tier2_key not in rep_tt_raw,
                "API key leaked in two-tier JSON",
            )

            exit_bad_tt, _ = run_quiet(
                [
                    "--tier1-port",
                    str(cli_port),
                    "--tier1-key-file",
                    str(key_path),
                    "--tier2-port",
                    str(tier2_cli_port),
                ]
            )
            check(
                "incomplete two-tier arguments return exit code 2",
                exit_bad_tt == 2,
                str(exit_bad_tt),
            )
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if server2 is not None:
            server2.shutdown()
            server2.server_close()

    if server is not None:
        record = measure_request(url, key, body, 5.0)
        check(
            "a closed port is a connection error and not a timeout",
            record["error_kind"] == "connection_error",
            f"{record['error_kind']} / {record['error']}",
        )
    print(f"selftest: {len(failures)} failure(s)")
    for failure in failures:
        print(f"  {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
