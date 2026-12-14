#!/usr/bin/env python3
"""Shared harness for the Strata load benchmarks.

One streaming chat completion against a running server, returned as the raw
measurements (pieces, usage, timings, error) so each benchmark shapes its own
record, plus the percentile and median every summary uses. Nothing here picks a
shape or a lane: that stays with the benchmark.
"""

from __future__ import annotations

import json
import statistics
import time
import urllib.request
from typing import Any


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def streamed_chat(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    timeout: float,
    reasoning_effort: str,
    prefix_messages: int | None,
) -> dict[str, Any]:
    """Stream one OpenAI chat request and keep its pieces, usage, timings and error."""
    body: dict[str, Any] = {
        "model": model,
        "stream": True,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if prefix_messages:
        body["strata_prefix"] = {"messages": prefix_messages}
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first_token = None
    pieces: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    error = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    event = json.loads(payload)
                except ValueError:
                    continue
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if piece:
                        pieces.append(piece)
                        if first_token is None:
                            first_token = time.perf_counter() - started
                if event.get("usage"):
                    usage = event["usage"]
                if event.get("timings"):
                    timings = event["timings"]
    except Exception as exc:  # noqa: BLE001 - a load driver reports every request failure
        error = f"{type(exc).__name__}: {exc}"
    return {
        "wall_s": time.perf_counter() - started,
        "first_token_s": first_token,
        "pieces": pieces,
        "usage": usage,
        "timings": timings,
        "error": error,
    }
