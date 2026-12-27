#!/usr/bin/env python3
"""Verify Strata's mathematical reasoning intervention on example prompts.

Bare-minimum calibration and safety probe to run whenever enabling or tuning
`reasoning_entropy_stop`. Executes a fixed set of example prompts (including a
dictation/copy-edit false-positive control plus `standard`, `idea`, and `word`
profiles) against a live Strata OpenAI-compatible server, verifies zero
synthetic wrap-up string injection, and writes a JSON receipt.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORBIDDEN_INJECTED_STRINGS: tuple[str, ...] = (
    "I have thought about this long enough; time to give my answer.",
    "No thinking needed.",
)


@dataclass(frozen=True)
class ExamplePrompt:
    name: str
    role: str
    user_prompt: str
    reasoning_entropy_stop: dict[str, Any]
    max_tokens: int = 512
    expected_substring: str | None = None


DEFAULT_EXAMPLE_PROMPTS: tuple[ExamplePrompt, ...] = (
    ExamplePrompt(
        name="false_positive_control_dictation",
        role="false_positive_control",
        user_prompt=(
            "Clean up the punctuation and capitalization of this dictated sentence "
            "without changing its meaning or dropping any clause: "
            '"i am going to point out that we need to verify the build on b550 '
            'before we merge the branch because the mac host does not compile cuda"'
        ),
        reasoning_entropy_stop={"profile": "standard"},
        max_tokens=1024,
        expected_substring="b550",
    ),
    ExamplePrompt(
        name="standard_reasoning",
        role="profile_standard",
        user_prompt=(
            "A cache holds 64 MiB and each entry is 256 KiB. If 25% of entries "
            "are pinned, how many unpinned entries remain? Answer concisely."
        ),
        reasoning_entropy_stop={"profile": "standard"},
        max_tokens=2048,
        expected_substring="192",
    ),
    ExamplePrompt(
        name="idea_coarse_reasoning",
        role="profile_idea",
        user_prompt=(
            "In two sentences, explain the core idea behind penalizing dithering "
            "marker logits instead of injecting a closing string into reasoning."
        ),
        reasoning_entropy_stop={"profile": "idea"},
        max_tokens=1024,
    ),
    ExamplePrompt(
        name="word_fine_reasoning",
        role="profile_word",
        user_prompt=(
            "Check every word in this sentence for typos and return the corrected "
            'sentence only: "Teh quick brwon fox jmups over the lazi dog."'
        ),
        reasoning_entropy_stop={"profile": "word"},
        max_tokens=1024,
        expected_substring="quick",
    ),
)


def check_response_for_injection(content: str, reasoning: str) -> list[str]:
    """Return any forbidden injected strings found in content or reasoning."""
    combined = f"{reasoning}\n{content}"
    return [s for s in FORBIDDEN_INJECTED_STRINGS if s in combined]


def evaluate_probe_result(
    example: ExamplePrompt,
    response_json: dict[str, Any],
    elapsed_ms: float,
) -> dict[str, Any]:
    """Validate one completion response against safety and control checks."""
    choices = response_json.get("choices") or []
    if not choices:
        return {
            "name": example.name,
            "role": example.role,
            "passed": False,
            "errors": ["missing choices in completion response"],
            "elapsed_ms": round(elapsed_ms, 1),
        }
    choice = choices[0]
    message = choice.get("message") or {}
    content = str(message.get("content") or "")
    reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "")
    finish_reason = str(choice.get("finish_reason") or "")
    errors: list[str] = []

    injected = check_response_for_injection(content, reasoning)
    if injected:
        errors.append(f"forbidden injected string detected: {injected!r}")
    if not content.strip():
        errors.append("empty assistant content (possible premature reasoning cut)")
    if finish_reason == "hold":
        errors.append("unexpected finish_reason='hold' leaked to client")
    if example.expected_substring and example.expected_substring.lower() not in content.lower():
        errors.append(f"expected substring {example.expected_substring!r} missing from content")

    usage = response_json.get("usage") or {}
    return {
        "name": example.name,
        "role": example.role,
        "profile": example.reasoning_entropy_stop.get("profile"),
        "passed": not errors,
        "errors": errors,
        "finish_reason": finish_reason,
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
        "content_preview": content[:240],
        "usage": usage,
        "elapsed_ms": round(elapsed_ms, 1),
    }


def post_chat_completion(
    base_url: str,
    model: str,
    example: ExamplePrompt,
    timeout_s: float,
    api_key: str | None = None,
) -> tuple[dict[str, Any], float]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": example.user_prompt}],
        "max_tokens": example.max_tokens,
        "reasoning_entropy_stop": example.reasoning_entropy_stop,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, (time.monotonic() - t0) * 1000.0


def check_zero_temperature_rejected(
    base_url: str,
    model: str,
    timeout_s: float,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Negative control: temperature=0 must be rejected with HTTP 400."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with ok."}],
        "max_tokens": 32,
        "temperature": 0,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", 200)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            return {
                "name": "reject_zero_temperature",
                "role": "zero_temperature_control",
                "profile": None,
                "passed": False,
                "errors": [f"expected HTTP 400 for temperature=0, got HTTP {status}"],
                "elapsed_ms": round(elapsed_ms, 1),
            }
    except urllib.error.HTTPError as exc:
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        detail = exc.read().decode("utf-8", errors="replace")
        passed = exc.code == 400 and "temperature" in detail.lower()
        errors = (
            []
            if passed
            else [f"expected HTTP 400 mentioning temperature, got {exc.code}: {detail[:160]}"]
        )
        return {
            "name": "reject_zero_temperature",
            "role": "zero_temperature_control",
            "profile": None,
            "passed": passed,
            "errors": errors,
            "finish_reason": f"http_{exc.code}",
            "content_chars": 0,
            "reasoning_chars": 0,
            "elapsed_ms": round(elapsed_ms, 1),
        }
    except (urllib.error.URLError, TimeoutError) as exc:
        return {
            "name": "reject_zero_temperature",
            "role": "zero_temperature_control",
            "profile": None,
            "passed": False,
            "errors": [f"request failed: {exc}"],
        }


def run_suite(
    *,
    base_url: str,
    model: str,
    timeout_s: float = 120.0,
    api_key: str | None = None,
    examples: tuple[ExamplePrompt, ...] = DEFAULT_EXAMPLE_PROMPTS,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = [
        check_zero_temperature_rejected(base_url, model, timeout_s, api_key=api_key)
    ]
    for example in examples:
        try:
            body, elapsed_ms = post_chat_completion(
                base_url, model, example, timeout_s, api_key=api_key
            )
            results.append(evaluate_probe_result(example, body, elapsed_ms))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            results.append(
                {
                    "name": example.name,
                    "role": example.role,
                    "profile": example.reasoning_entropy_stop.get("profile"),
                    "passed": False,
                    "errors": [f"request failed: {exc}"],
                }
            )
    passed = all(r["passed"] for r in results)
    return {
        "ok": passed,
        "base_url": base_url,
        "model": model,
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run bare-minimum example prompts (false-positive control + "
            "standard/idea/word profiles) against a Strata server to verify "
            "mathematical reasoning intervention and zero string injection."
        )
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:18081",
        help="Strata OpenAI-compatible server base URL.",
    )
    parser.add_argument(
        "--model",
        default="default",
        help="Model name to pass in /v1/chat/completions.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer API key.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write JSON receipt.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON report to stdout.",
    )
    args = parser.parse_args(argv)

    report = run_suite(
        base_url=args.base_url,
        model=args.model,
        timeout_s=args.timeout,
        api_key=args.api_key,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for row in report["results"]:
            status = "PASS" if row["passed"] else "FAIL"
            detail = (
                "; ".join(row["errors"])
                if row["errors"]
                else (
                    f"finish={row.get('finish_reason')} "
                    f"content={row.get('content_chars')}c "
                    f"reasoning={row.get('reasoning_chars')}c "
                    f"{row.get('elapsed_ms')}ms"
                )
            )
            print(f"[{status}] {row['name']} ({row['role']}): {detail}")
        print(f"Summary: {report['passed']}/{report['total']} passed (ok={report['ok']})")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
