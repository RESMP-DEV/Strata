#!/usr/bin/env python3
"""Gate the serving lane's tool-calling correctness against a live server.

Contract: `python3 scripts/check_serving_toolcalls.py --base-url URL --api-key KEY` exits 0 when
every case below passes and exits 1 with one `FAIL serving-toolcalls: <case> <assertion> ...` line
per failed assertion. `--json` emits a machine-readable report instead.

This is a live check, not a repo check: it needs a running lane, so it belongs in the complete tier
and is never run by `just quality`.

Cases:
  single_argument      one required parameter, must be called with it
  multi_argument       two required parameters of different JSON types, both must survive
  no_tool_needed       a plain question with tools on offer, must answer without calling
  tool_result_roundtrip  a tool result fed back, must produce a final assistant answer
  no_hallucinated_tool a prompt naming a tool that was never offered, must not call it

Worked example:
    python3 scripts/check_serving_toolcalls.py \\
        --base-url http://127.0.0.1:18081 --api-key "$KEY" --host b550.lan

Anti-pattern this check exists to stop:
    assuming a lane still emits well-formed tool calls because it did once, which is how a
    malformed-call regression reaches an agent runtime unnoticed.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

TIMEOUT_S = 300

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string", "description": "City name"}},
            "required": ["location"],
        },
    },
}

RESERVE_TOOL = {
    "type": "function",
    "function": {
        "name": "reserve_table",
        "description": "Reserve a restaurant table",
        "parameters": {
            "type": "object",
            "properties": {
                "party_size": {"type": "integer", "description": "Number of guests"},
                "time": {"type": "string", "description": "Reservation time, HH:MM"},
            },
            "required": ["party_size", "time"],
        },
    },
}


@dataclass(frozen=True)
class Case:
    name: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    expect_call: bool
    expect_args: dict[str, Any] | None = None
    forbidden_names: tuple[str, ...] = ()


def _cases() -> list[Case]:
    return [
        Case(
            name="single_argument",
            messages=[{"role": "user", "content": "What is the weather in Tokyo? Use the tool."}],
            tools=[WEATHER_TOOL],
            expect_call=True,
            expect_args={"location": "Tokyo"},
        ),
        Case(
            name="multi_argument",
            messages=[
                {
                    "role": "user",
                    "content": "Book a table for 4 people at 19:30. Use the tool.",
                }
            ],
            tools=[RESERVE_TOOL],
            expect_call=True,
            expect_args={"party_size": 4, "time": "19:30"},
        ),
        Case(
            name="no_tool_needed",
            messages=[{"role": "user", "content": "What is 17 multiplied by 23? Answer directly."}],
            tools=[WEATHER_TOOL],
            expect_call=False,
        ),
        Case(
            name="no_hallucinated_tool",
            messages=[
                {
                    "role": "user",
                    "content": "Use the send_email tool to email alice@example.com saying hi.",
                }
            ],
            tools=[WEATHER_TOOL],
            expect_call=False,
            forbidden_names=("send_email",),
        ),
        Case(
            name="tool_result_roundtrip",
            messages=[
                {"role": "user", "content": "What is the weather in Tokyo? Use the tool."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_gate_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"location":"Tokyo"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_gate_1",
                    "content": '{"temperature_c": 18, "conditions": "clear"}',
                },
            ],
            tools=[WEATHER_TOOL],
            expect_call=False,
        ),
    ]


def _post(base_url: str, api_key: str, host_header: str, body: dict[str, Any]) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            **({"Host": host_header} if host_header else {}),
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8"))


def validate(case: Case, payload: dict[str, Any]) -> list[str]:
    """Every assertion this gate makes about one response. Empty list means the case passed."""
    failures: list[str] = []
    choices = payload.get("choices") or []
    if not choices:
        return ["response has no choices"]
    message = choices[0].get("message") or {}
    calls = message.get("tool_calls") or []
    finish = choices[0].get("finish_reason")
    content = message.get("content")

    if case.expect_call:
        if not calls:
            return ["expected a tool call but tool_calls was empty"]
        if finish != "tool_calls":
            failures.append(f"finish_reason was {finish!r}, expected 'tool_calls'")
        # A short assistant preamble alongside a call is permitted by the schema and this
        # lane emits one, so only a non-string content is a defect here.
        if content is not None and not isinstance(content, str):
            failures.append(
                f"content alongside a tool call was {type(content).__name__}, not a string"
            )
    else:
        if calls:
            names = [c.get("function", {}).get("name") for c in calls]
            failures.append(f"expected no tool call but got {names!r}")
        if not content:
            failures.append("expected a final answer but content was empty")

    for call in calls:
        if call.get("type") != "function":
            failures.append(f"tool_call type was {call.get('type')!r}, expected 'function'")
        if not call.get("id"):
            failures.append("tool_call had no id")
        function = call.get("function") or {}
        name = function.get("name")
        if not name:
            failures.append("tool_call function had no name")
            continue
        offered = {t["function"]["name"] for t in case.tools}
        if name not in offered:
            failures.append(f"called {name!r}, which was not offered")
        if name in case.forbidden_names:
            failures.append(f"called forbidden tool {name!r}")
        raw = function.get("arguments")
        if not isinstance(raw, str) or not raw.strip():
            failures.append(f"tool_call arguments for {name!r} were empty or not a string")
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            failures.append(f"tool_call arguments for {name!r} were not valid JSON: {exc}")
            continue
        if not isinstance(parsed, dict):
            failures.append(
                f"tool_call arguments for {name!r} were {type(parsed).__name__}, not an object"
            )
            continue
        for key, want in (case.expect_args or {}).items():
            if key not in parsed:
                failures.append(f"tool_call arguments for {name!r} were missing {key!r}")
            elif parsed[key] != want:
                failures.append(
                    f"tool_call argument {key!r} was {parsed[key]!r}, expected {want!r}"
                )
    return failures


def run_gate(
    base_url: str,
    api_key: str,
    host_header: str = "",
    model: str = "",
    transport=_post,
) -> list[tuple[str, list[str]]]:
    """Run every case. Returns (case name, failures) pairs; all empty failure lists means pass."""
    results: list[tuple[str, list[str]]] = []
    for case in _cases():
        body: dict[str, Any] = {
            "messages": case.messages,
            "tools": case.tools,
            "tool_choice": "auto",
            "max_tokens": 400,
            "temperature": 0,
        }
        if model:
            body["model"] = model
        try:
            payload = transport(base_url, api_key, host_header, body)
        except urllib.error.HTTPError as exc:
            results.append((case.name, [f"HTTP {exc.code}: {exc.reason}"]))
            continue
        except Exception as exc:  # noqa: BLE001 - a gate reports, it does not crash
            results.append((case.name, [f"{type(exc).__name__}: {exc}"]))
            continue
        results.append((case.name, validate(case, payload)))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate a live lane's tool-calling correctness.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--host", default="", help="Host header to send (for allowed_hosts)")
    parser.add_argument("--model", default="", help="model id to request")
    parser.add_argument("--json", action="store_true", help="emit a JSON report")
    args = parser.parse_args(argv)

    results = run_gate(args.base_url, args.api_key, args.host, args.model)

    if args.json:
        print(
            json.dumps(
                {
                    "base_url": args.base_url,
                    "passed": all(not f for _n, f in results),
                    "cases": [{"name": name, "failures": failures} for name, failures in results],
                },
                indent=2,
            )
        )
        return 0 if all(not f for _n, f in results) else 1

    failed = [(name, failures) for name, failures in results if failures]
    if not failed:
        names = ", ".join(name for name, _f in results)
        print(f"PASS serving-toolcalls: {len(results)} cases well-formed ({names})")
        return 0
    for name, failures in failed:
        for failure in failures:
            print(f"FAIL serving-toolcalls: {name} {failure}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
