#!/usr/bin/env python3
"""Colocated tests for the live serving tool-call gate: a fake transport drives every assertion."""

from __future__ import annotations

import sys
import unittest
import urllib.error
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_serving_toolcalls as cst  # noqa: E402


def _response(call=None, content=None, finish="stop"):
    message: dict = {"role": "assistant", "content": content}
    if call is not None:
        message["tool_calls"] = [call]
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish}]}


def _call(name="get_weather", arguments='{"location":"Tokyo"}', call_id="call_1", kind="function"):
    return {
        "id": call_id,
        "type": kind,
        "function": {"name": name, "arguments": arguments},
    }


def _transport(payload_by_case: dict[str, dict]):
    """Return a transport that answers each case with a canned payload."""

    def transport(base_url, api_key, host_header, body):
        messages = body["messages"]
        # The roundtrip case is the only one that carries a tool result, so its message count
        # distinguishes it from the single_argument case, which shares the same opening prompt.
        if len(messages) == 3:
            payload = payload_by_case.get("roundtrip")
            if payload is None:
                raise AssertionError("no canned payload for the roundtrip case")
            return payload
        first = messages[0]["content"]
        for marker, payload in payload_by_case.items():
            if marker != "roundtrip" and marker in first:
                return payload
        raise AssertionError(f"no canned payload for prompt: {first!r}")

    return transport


class TestValidate(unittest.TestCase):
    def test_a_well_formed_call_passes(self):
        case = next(c for c in cst._cases() if c.name == "single_argument")
        payload = _response(call=_call(), content=None, finish="tool_calls")
        self.assertEqual(cst.validate(case, payload), [])

    def test_a_preamble_alongside_a_call_is_allowed(self):
        # This lane emits a short assistant preamble with its calls, and the schema permits it.
        case = next(c for c in cst._cases() if c.name == "single_argument")
        payload = _response(call=_call(), content="I'll check that.", finish="tool_calls")
        self.assertEqual(cst.validate(case, payload), [])

    def test_malformed_json_arguments_fail(self):
        case = next(c for c in cst._cases() if c.name == "single_argument")
        payload = _response(call=_call(arguments='{"location":Tokyo}'), finish="tool_calls")
        failures = cst.validate(case, payload)
        self.assertTrue(any("not valid JSON" in f for f in failures), failures)

    def test_a_missing_required_argument_fails(self):
        case = next(c for c in cst._cases() if c.name == "single_argument")
        payload = _response(call=_call(arguments="{}"), finish="tool_calls")
        failures = cst.validate(case, payload)
        self.assertTrue(any("missing 'location'" in f for f in failures), failures)

    def test_a_wrong_argument_value_fails(self):
        case = next(c for c in cst._cases() if c.name == "single_argument")
        payload = _response(call=_call(arguments='{"location":"Osaka"}'), finish="tool_calls")
        failures = cst.validate(case, payload)
        self.assertTrue(any("expected 'Tokyo'" in f for f in failures), failures)

    def test_an_unoffered_tool_fails(self):
        case = next(c for c in cst._cases() if c.name == "single_argument")
        payload = _response(call=_call(name="send_email"), finish="tool_calls")
        failures = cst.validate(case, payload)
        self.assertTrue(any("was not offered" in f for f in failures), failures)

    def test_a_forbidden_tool_fails(self):
        case = next(c for c in cst._cases() if c.name == "no_hallucinated_tool")
        payload = _response(call=_call(name="send_email"), finish="tool_calls")
        failures = cst.validate(case, payload)
        self.assertTrue(any("forbidden tool" in f for f in failures), failures)

    def test_a_call_when_none_was_expected_fails(self):
        case = next(c for c in cst._cases() if c.name == "no_tool_needed")
        payload = _response(call=_call(), content=None, finish="tool_calls")
        failures = cst.validate(case, payload)
        self.assertTrue(any("expected no tool call" in f for f in failures), failures)

    def test_empty_content_when_an_answer_was_expected_fails(self):
        case = next(c for c in cst._cases() if c.name == "no_tool_needed")
        payload = _response(content="", finish="stop")
        failures = cst.validate(case, payload)
        self.assertTrue(any("content was empty" in f for f in failures), failures)

    def test_a_wrong_finish_reason_fails(self):
        case = next(c for c in cst._cases() if c.name == "single_argument")
        payload = _response(call=_call(), finish="stop")
        failures = cst.validate(case, payload)
        self.assertTrue(any("finish_reason" in f for f in failures), failures)

    def test_a_missing_call_id_fails(self):
        case = next(c for c in cst._cases() if c.name == "single_argument")
        payload = _response(call=_call(call_id=""), finish="tool_calls")
        failures = cst.validate(case, payload)
        self.assertTrue(any("no id" in f for f in failures), failures)

    def test_a_wrong_call_type_fails(self):
        case = next(c for c in cst._cases() if c.name == "single_argument")
        payload = _response(call=_call(kind="tool"), finish="tool_calls")
        failures = cst.validate(case, payload)
        self.assertTrue(any("expected 'function'" in f for f in failures), failures)

    def test_no_choices_fails(self):
        case = next(c for c in cst._cases() if c.name == "single_argument")
        self.assertEqual(cst.validate(case, {}), ["response has no choices"])


class TestRunGate(unittest.TestCase):
    def _passing_payloads(self) -> dict[str, dict]:
        return {
            "weather in Tokyo": _response(call=_call(), content=None, finish="tool_calls"),
            "table for 4": _response(
                call=_call(
                    name="reserve_table",
                    arguments='{"party_size":4,"time":"19:30"}',
                ),
                finish="tool_calls",
            ),
            "17 multiplied": _response(content="391", finish="stop"),
            "send_email": _response(content="I can't do that.", finish="stop"),
            "roundtrip": _response(content="It is 18 C and clear.", finish="stop"),
        }

    def test_all_cases_pass_against_a_conforming_server(self):
        results = cst.run_gate("http://x", "k", transport=_transport(self._passing_payloads()))
        self.assertEqual([f for _n, f in results], [[] for _ in results])

    def test_a_single_bad_case_fails_the_gate(self):
        payloads = self._passing_payloads()
        payloads["weather in Tokyo"] = _response(
            call=_call(arguments="not json"), finish="tool_calls"
        )
        results = cst.run_gate("http://x", "k", transport=_transport(payloads))
        failed = [name for name, failures in results if failures]
        self.assertEqual(failed, ["single_argument"])

    def test_an_http_error_is_reported_not_raised(self):
        def transport(base_url, api_key, host_header, body):
            raise urllib.error.HTTPError(body.get("url", ""), 500, "boom", {}, None)

        results = cst.run_gate("http://x", "k", transport=transport)
        self.assertTrue(all("HTTP 500" in f for _n, fs in results for f in fs))
        self.assertTrue(all(fs for _n, fs in results))

    def test_an_unexpected_exception_is_reported_not_raised(self):
        def transport(base_url, api_key, host_header, body):
            raise OSError("connection reset")

        results = cst.run_gate("http://x", "k", transport=transport)
        self.assertTrue(all("OSError" in f for _n, fs in results for f in fs))


if __name__ == "__main__":
    unittest.main()
