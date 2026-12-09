#!/usr/bin/env python3
"""Measure the live Strata Qwen4-35B-A3B serving lanes on the B550 host.

The harness is standard library only (no third-party imports) and runs ON the GPU host, so
the parent can copy one file over ssh and sweep it.  It only reads a lane and writes the
file named by --json-out: it never restarts, reconfigures, or stops a service, and it never
prints the API key (only a sha256 prefix of it).

Deploy and run on B550 (the ZeroTier alias `b550-zt` is the reliable lane, `B550` the LAN one):

    scp tools/b550_hillclimb.py b550-zt:/tmp/b550_hillclimb.py

    ssh b550-zt 'python3 /tmp/b550_hillclimb.py --port 18081 \
        --key-file /home/kearm/strata-scratch/qwen4-35b/server.json \
        --reps 3 --label laneA-baseline --json-out /tmp/laneA-baseline.json'

    ssh b550-zt 'python3 /tmp/b550_hillclimb.py --port 18082 \
        --key-file /home/kearm/strata-scratch/qwen4-35b/server-b.json \
        --reps 3 --label laneB-baseline --json-out /tmp/laneB-baseline.json'

Lane A is 127.0.0.1:18081 (GPU0) and lane B is 127.0.0.1:18082 (GPU1); each --key-file is
that lane's own server config, whose "api_key" the harness reads.  Without --json-out the
report goes to stdout and the human-readable lines go to stderr, so `... | jq .` works.

Self test (no GPU host needed; it fabricates the SSE stream on a loopback server and asserts
the timing math, the token counting and the failure kinds; a host that forbids listening
sockets falls back to the same fabricated stream fed to the same parser in process):

    python3 tools/b550_hillclimb.py --selftest

Exit codes: 0 every rep passed, 1 a rep failed, 2 a usage or key-file error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

HOST = "127.0.0.1"
MODEL = "qwen4-35b-a3b-strata"
ENDPOINT_PATH = "/v1/chat/completions"
SCHEMA = "strata-b550-hillclimb-v1"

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


def build_prompt(repeat: int) -> str:
    """The control prompt: the context sentence `repeat` times, then the task sentence."""
    return CONTROL_SENTENCE * repeat + CONTROL_TASK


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


def _blank_record() -> dict[str, Any]:
    """One request's record, before anything has been measured."""
    return {
        "ok": False,
        "http_status": None,
        "error_kind": None,
        "error": None,
        "error_body": None,
        "served_model": None,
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
    url: str, key: str, body: dict[str, Any], timeout: float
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
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            record["http_status"] = getattr(response, "status", None) or response.getcode()
            first_token, usage = _read_sse(response, record)
    except urllib.error.HTTPError as exc:          # an HTTPError is an URLError too: catch it first
        record["http_status"] = exc.code
        record["error_kind"], record["error"] = _classify(exc)
        record["error_body"] = _read_error_body(exc)
    except OSError as exc:
        record["error_kind"], record["error"] = _classify(exc)
    ended = time.perf_counter()
    _finish(record, started, ended, first_token, usage)
    return record


def _read_sse(
    lines: Iterable[bytes], record: dict[str, Any]
) -> tuple[float | None, dict[str, Any] | None]:
    """Read an SSE stream into the record; returns the first-token clock and the usage chunk.

    The first token is the first chunk that carries content: the server sends a role chunk
    immediately, and that chunk says nothing about how long the engine took.
    """
    first_token: float | None = None
    usage: dict[str, Any] | None = None
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue                          # an SSE comment (a keep-alive) or a blank line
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
                continue                      # the role chunk carries no content yet
            if first_token is None:
                first_token = time.perf_counter()
            record["content_chunks"] += 1
            record["content_chars"] += len(piece)
        if chunk.get("usage"):
            usage = chunk["usage"]
        timings = chunk.get("timings") or chunk.get("server_timings")
        if timings and timings.get("predicted_per_second") is not None:
            record["engine_predicted_per_second"] = timings["predicted_per_second"]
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
    url: str, key: str, body: dict[str, Any], concurrency: int, timeout: float
) -> dict[str, Any]:
    """One round: `concurrency` requests at the same time, each recorded on its own."""
    results: list[dict[str, Any] | None] = [None] * concurrency

    def worker(index: int) -> None:
        try:
            results[index] = measure_request(url, key, body, timeout)
        except Exception as exc:                  # noqa: BLE001 - one bad thread must not lose the rest
            record = _blank_record()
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
    burst_ms = (ended - started) * 1000.0
    total_tokens = sum(record["completion_tokens"] or 0 for record in requests)
    return {
        "concurrency": concurrency,
        "burst_wall_ms": round(burst_ms, 3),
        "total_completion_tokens": total_tokens,
        "aggregate_tok_s": round(total_tokens / (burst_ms / 1000.0), 3) if burst_ms > 0 else None,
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
) -> dict[str, Any]:
    """The one JSON object the harness writes: what was asked, what came back, what it means."""
    failures = []
    for phase, rounds in (("warmup", warmups), ("measured", reps)):
        for round_index, rep in enumerate(rounds):
            for request_index, record in enumerate(rep["requests"]):
                if record["ok"]:
                    continue
                failures.append(
                    {
                        "phase": phase,
                        "rep": round_index,
                        "request": request_index,
                        "error_kind": record["error_kind"],
                        "http_status": record["http_status"],
                        "error": record["error"],
                        "error_body": record["error_body"],
                    }
                )
    served = sorted(
        {
            record["served_model"]
            for rep in reps + warmups
            for record in rep["requests"]
            if record.get("served_model")
        }
    )
    return {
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
    parser.add_argument("--reps", type=int, default=3, help="the measured rounds (default 3)")
    parser.add_argument("--max-tokens", type=int, default=256, help="completion cap (default 256)")
    parser.add_argument(
        "--prompt-repeat",
        type=int,
        default=12,
        help="how often the control context sentence is repeated (default 12, 500 prompt tokens)",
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
    try:
        key, key_prefix = read_api_key(args.key_file)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    prompt = build_prompt(args.prompt_repeat)
    body = build_body(prompt, args.max_tokens)
    url = f"http://{HOST}:{args.port}{ENDPOINT_PATH}"
    human = sys.stdout if args.json_out else sys.stderr
    print(
        f"lane {url} | key sha256 {key_prefix} | prompt sha256 {sha_prefix(prompt)}"
        f" | {args.reps} reps x {args.concurrency} | max_tokens {args.max_tokens}",
        file=human,
    )
    warmups: list[dict[str, Any]] = []
    for index in range(max(0, args.warmup)):
        rep = run_round(url, key, body, args.concurrency, args.timeout)
        rep["index"] = index
        warmups.append(rep)
        print_rep(human, "warmup", rep)
    reps: list[dict[str, Any]] = []
    for index in range(args.reps):
        rep = run_round(url, key, body, args.concurrency, args.timeout)
        rep["index"] = index
        reps.append(rep)
        print_rep(human, "measured", rep)
    report = build_report(
        label=args.label,
        port=args.port,
        prompt=prompt,
        key_prefix=key_prefix,
        reps=reps,
        warmups=warmups,
        max_tokens=args.max_tokens,
        prompt_repeat=args.prompt_repeat,
        timeout=args.timeout,
        concurrency=args.concurrency,
    )
    print_summary(human, report)
    payload = json.dumps(report, indent=2) + "\n"
    if args.json_out:
        try:
            Path(args.json_out).write_text(payload, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write {args.json_out}: {exc}", file=sys.stderr)
            return 2
        print(f"report written to {args.json_out}", file=human)
    else:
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
    for index in range(SELFTEST_TOKENS):
        yield chunk(
            {
                "id": "selftest",
                "object": "chat.completion.chunk",
                "model": MODEL,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": f" token{index}"},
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


def _offline_request(body: dict[str, Any]) -> dict[str, Any]:
    """The same measurement without a socket: the fabricated stream feeds the same parser."""
    record = _blank_record()
    started = time.perf_counter()
    first_token, usage = _read_sse(_fabricated_sse(body), record)
    ended = time.perf_counter()
    _finish(record, started, ended, first_token, usage)
    return record


def selftest() -> int:
    """Prove the harness against a fabricated SSE stream on a loopback server (no GPU host).

    It checks the timing math, the token counting (the usage chunk and the delta fallback),
    the failure kinds (401, timeout, an error chunk in the stream, a closed port) and the
    report's median and spread math.
    """
    import http.server
    import io
    from email import message_from_bytes

    key = "selftest-key"
    tokens = SELFTEST_TOKENS
    pre_delay = SELFTEST_PRE_DELAY
    engine_rate = SELFTEST_ENGINE_RATE
    failures: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass                                     # the self test keeps its output clean

        def do_POST(self) -> None:                 # noqa: N802 - the name http.server uses
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                body = {}
            if self.headers.get("Authorization") != "Bearer " + key:
                payload = json.dumps({"error": {"message": "invalid api key"}}).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            model = body.get("model") or ""
            if model == "selftest-timeout":
                time.sleep(5.0)                      # longer than the timeout the test uses
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for line in _fabricated_sse(body):      # the same bytes the in-process path parses
                self.wfile.write(line)
                self.wfile.flush()

    def check(name: str, condition: bool, detail: str = "") -> None:
        if condition:
            print(f"ok   {name}")
        else:
            failures.append(f"{name}: {detail}")
            print(f"FAIL {name}: {detail}")

    server = None
    port = 0
    url = ""
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    except OSError as exc:
        print(f"note: this host forbids listening sockets ({exc}); the in-process path is used")
    if server is not None:
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        url = f"http://{HOST}:{port}{ENDPOINT_PATH}"
        print(f"note: the loopback server is on {url}")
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
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()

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
