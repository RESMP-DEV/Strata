"""Unit tests for scripts/verify_reasoning_intervention.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "verify_reasoning_intervention.py"
SPEC = importlib.util.spec_from_file_location("verify_reasoning_intervention", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)


def test_default_suite_includes_false_positive_control_and_profiles() -> None:
    roles = {e.role for e in MOD.DEFAULT_EXAMPLE_PROMPTS}
    profiles = {e.reasoning_entropy_stop.get("profile") for e in MOD.DEFAULT_EXAMPLE_PROMPTS}
    assert "false_positive_control" in roles
    assert {"standard", "idea", "word"}.issubset(profiles)


def test_evaluate_probe_result_passes_clean_response() -> None:
    example = MOD.DEFAULT_EXAMPLE_PROMPTS[0]
    resp = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "reasoning_content": "Check punctuation and keep b550.",
                    "content": (
                        "I am going to point out that we need to verify the "
                        "build on b550 before we merge the branch."
                    ),
                },
            }
        ],
        "usage": {"prompt_tokens": 30, "completion_tokens": 25},
    }
    row = MOD.evaluate_probe_result(example, resp, elapsed_ms=123.4)
    assert row["passed"] is True
    assert row["errors"] == []


def test_evaluate_probe_result_rejects_injected_wrap_up_string() -> None:
    example = MOD.DEFAULT_EXAMPLE_PROMPTS[0]
    resp = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "reasoning_content": (
                        "Thinking...\n\nI have thought about this long enough; "
                        "time to give my answer."
                    ),
                    "content": "Verify the build on b550.",
                },
            }
        ],
    }
    row = MOD.evaluate_probe_result(example, resp, elapsed_ms=50.0)
    assert row["passed"] is False
    assert any("forbidden injected string" in e for e in row["errors"])


def test_evaluate_probe_result_rejects_hold_finish_and_empty_content() -> None:
    example = MOD.DEFAULT_EXAMPLE_PROMPTS[2]
    resp = {
        "choices": [
            {
                "finish_reason": "hold",
                "message": {
                    "reasoning_content": "Still thinking...",
                    "content": "",
                },
            }
        ],
    }
    row = MOD.evaluate_probe_result(example, resp, elapsed_ms=50.0)
    assert row["passed"] is False
    assert any("empty assistant content" in e for e in row["errors"])
    assert any("finish_reason='hold'" in e for e in row["errors"])


def test_zero_temperature_control_passes_on_http_400(monkeypatch) -> None:
    import io
    import urllib.error
    from email.message import Message

    def fake_urlopen(req, timeout=0):
        raise urllib.error.HTTPError(
            req.full_url,
            400,
            "Bad Request",
            hdrs=Message(),
            fp=io.BytesIO(b'{"error":{"message":"temperature: must be > 0"}}'),
        )

    monkeypatch.setattr(MOD.urllib.request, "urlopen", fake_urlopen)
    row = MOD.check_zero_temperature_rejected("http://127.0.0.1:18081", "default", 5.0)
    assert row["passed"] is True
    assert row["errors"] == []
