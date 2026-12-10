"""Whole-request deadline tests (STRATA_REQUEST_DEADLINE_S).

The deadline is opt-in and off by default (0): with it unset or 0, no timer is armed,
no extra check runs, and healthy requests finish as before.  When set above zero, a
request still running past the bound ends through its existing cancel path and gives
back both its queue slot and its batch slot.

    python -m unittest serve.test_request_deadline -v
"""

from __future__ import annotations

import contextlib
import importlib.util
import itertools
import json
import os
import queue
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from types import ModuleType
from unittest import mock

from serve import server as serve_server

ROOT = Path(serve_server.__file__).resolve().parents[1]
_NAMES = itertools.count()


def load_server(env: dict[str, str]) -> ModuleType:
    """Load a fresh copy of serve/server.py with `env` applied for import-time bounds."""
    path = Path(serve_server.__file__).resolve()
    spec = importlib.util.spec_from_file_location(f"serve_server_deadline_{next(_NAMES)}", path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, env, clear=False):
        if "STRATA_REQUEST_DEADLINE_S" not in env:
            os.environ.pop("STRATA_REQUEST_DEADLINE_S", None)
        if "STRATA_MAX_QUEUE_DEPTH" not in env:
            os.environ.pop("STRATA_MAX_QUEUE_DEPTH", None)
        spec.loader.exec_module(module)
    return module


class _Server:
    """Minimal server stub required by BaseHTTPRequestHandler."""

    server_address = ("127.0.0.1", 0)


class _Request:
    """One HTTP request sent through the real handler over a socket pair."""

    def __init__(self, module: ModuleType, svc: object, raw: bytes) -> None:
        self.client, server_side = socket.socketpair()
        self.errors: list[BaseException] = []
        self.done = threading.Event()
        handler = module.make_handler(svc)
        self.client.sendall(raw)

        def run() -> None:
            try:
                handler(server_side, ("127.0.0.1", 12345), _Server())
            except BaseException as exc:
                self.errors.append(exc)
            finally:
                self.done.set()
                with contextlib.suppress(OSError):
                    server_side.close()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def read(self, timeout: float = 10.0) -> bytes:
        """Read all bytes until the server closes the connection."""
        out, end = b"", time.monotonic() + timeout
        self.client.settimeout(0.25)
        while time.monotonic() < end:
            try:
                piece = self.client.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                break
            if not piece:
                break
            out += piece
        return out

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.client.close()


def request_bytes(body: dict, path: str) -> bytes:
    """Encode a JSON POST request."""
    raw = json.dumps(body).encode()
    head = (
        f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(raw)}\r\n\r\n"
    ).encode()
    return head + raw


def parse_sse(raw: bytes) -> list[tuple[str | None, dict | str]]:
    """Parse raw HTTP SSE response bytes into (event_name, payload) pairs."""
    body = raw.split(b"\r\n\r\n", 1)[1].decode("utf-8")
    items: list[tuple[str | None, dict | str]] = []
    for block in body.split("\n\n"):
        lines = [line for line in block.splitlines() if line and not line.startswith(":")]
        if not lines:
            continue
        event_name: str | None = None
        data_parts: list[str] = []
        for line in lines:
            if line.startswith("event: "):
                event_name = line[7:]
            elif line.startswith("data: "):
                data_parts.append(line[6:])
        if not data_parts:
            continue
        payload = "\n".join(data_parts)
        if payload == "[DONE]":
            items.append((event_name, payload))
        else:
            items.append((event_name, json.loads(payload)))
    return items


class _StalledFakeEngine:
    """Fake engine matching ResidentEngine/MockEngine that blocks until cancelled."""

    def __init__(self, max_context: int = 4096) -> None:
        self.max_context = max_context
        self.info: dict = {}
        self.last: dict = {}
        self.calls = 0

    def alive(self) -> bool:
        return True

    def generate(
        self,
        ids: list[int],
        max_new: int,
        sampling: dict,
        cancel: threading.Event,
        embeddings: object = None,
    ):
        self.calls += 1
        while not cancel.wait(0.05):
            yield None


class _TrickleFakeEngine:
    """Fake engine that keeps yielding a token slowly so stall bounds never fire."""

    def __init__(self, tok: object, interval_s: float = 0.05, max_context: int = 4096) -> None:
        self.max_context = max_context
        self.info: dict = {}
        self.last: dict = {}
        self.interval_s = interval_s
        self.token = tok.encode("x", parse_special=False)[0]

    def alive(self) -> bool:
        return True

    def generate(
        self,
        ids: list[int],
        max_new: int,
        sampling: dict,
        cancel: threading.Event,
        embeddings: object = None,
    ):
        for _ in range(max_new):
            if cancel.wait(self.interval_s):
                return
            yield self.token


def make_batched_engine(module: ModuleType, slots: int = 2) -> object:
    """Create an in-process StrataEngine on `module` whose batch slots handle BSTOP."""

    class _FakeBatchedEngine(module.StrataEngine):
        def __init__(self) -> None:
            super().__init__("missing-executable", [], lazy=True)
            self.max_context = 4096
            self.batch = slots
            self.slot_gs = 0
            self.slot_busy = [False] * slots
            self.slot_held = [[] for _ in range(slots)]
            self.slot_live = [None] * slots
            self.slot_used = [0.0] * slots
            self.slot_order = list(range(slots))
            self.slot_group = {b: 0 for b in range(slots)}
            self.slot_q = [queue.Queue() for _ in range(slots)]
            self.slot_claims: set[int] = set()
            self.slot_releasing: set[int] = set()
            self._orphan_seen: dict[int, float] = {}
            self.slot_cv = threading.Condition()
            self.waiting = 0
            self.admitting = 0
            self.wait_lens: list[list] = []
            self.ctl_epoch = 0
            self.ctl = threading.Lock()
            self.lines = queue.Queue()
            self.gen = 1
            self.up = True
            self._yielded = None
            self._ctl_erred = False
            self.info = {"slot_cache": 0}
            self.last = {}
            self.active_slots: list[int] = []
            self.bstop_seen: list[int] = []

        def alive(self) -> bool:
            return self.up

        def exit_code(self) -> int | None:
            return None

        def _send(self, text: str) -> None:
            if text.startswith("BGEN "):
                parts = text.split()
                slot = int(parts[1])
                self.active_slots.append(slot)
                self.lines.put("T 120")
                self.lines.put("DONE 1 10 1.0 1.0 stop")
                self.lines.put(f"BADM {slot} 1")
            elif text.startswith("BSTOP "):
                slot = int(text.split()[1])
                self.bstop_seen.append(slot)
                self.slot_q[slot].put(f"BDONE {slot} 1 cancel 1.0")
            elif text.startswith("GEN "):
                self.lines.put("T 120")
                self.lines.put("DONE 1 10 1.0 1.0 cancel")
            elif text == "STOP":
                self.lines.put("DONE 0 10 1.0 0.0 cancel")

    return _FakeBatchedEngine()


def make_service(module: ModuleType, engine: object) -> object:
    """Create a Service backed by `engine` and the repo chat template."""
    tok = module.ByteTokenizer()
    template = module.ChatTemplate(ROOT / "serve" / "chat_template.jinja")
    return module.Service(engine, tok, template)


class DeadlineEnvTests(unittest.TestCase):
    """STRATA_REQUEST_DEADLINE_S environment parsing and default behavior."""

    def test_off_by_default_and_parses_env(self) -> None:
        self.assertIsNone(load_server({}).REQUEST_DEADLINE_S)
        self.assertIsNone(load_server({"STRATA_REQUEST_DEADLINE_S": "0"}).REQUEST_DEADLINE_S)
        self.assertIsNone(load_server({"STRATA_REQUEST_DEADLINE_S": "-2"}).REQUEST_DEADLINE_S)
        self.assertIsNone(load_server({"STRATA_REQUEST_DEADLINE_S": "bad"}).REQUEST_DEADLINE_S)
        self.assertEqual(load_server({"STRATA_REQUEST_DEADLINE_S": "1.5"}).REQUEST_DEADLINE_S, 1.5)

    def test_default_off_arms_no_timer_and_completes_slow_request(self) -> None:
        for env in ({}, {"STRATA_REQUEST_DEADLINE_S": "0"}):
            with self.subTest(env=env):
                module = load_server(env)
                tok = module.ByteTokenizer()
                engine = module.MockEngine(tok, "slow answer", max_context=4096, delay_s=0.04)
                svc = make_service(module, engine)
                body = {
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "none",
                }
                timer_patch = mock.patch.object(
                    module.threading,
                    "Timer",
                    wraps=threading.Timer,
                )
                with timer_patch as timer_cls:
                    req = _Request(module, svc, request_bytes(body, "/v1/chat/completions"))
                    self.addCleanup(req.close)
                    raw = req.read()
                timer_cls.assert_not_called()
                self.assertEqual(req.errors, [])
                answer = json.loads(raw.split(b"\r\n\r\n", 1)[1])
                self.assertEqual(answer["choices"][0]["message"]["content"], "slow answer")
                self.assertEqual(answer["choices"][0]["finish_reason"], "stop")


class DeadlineEnforcementTests(unittest.TestCase):
    """With STRATA_REQUEST_DEADLINE_S > 0, stalled or endlessly trickling requests are cancelled."""

    def _run_http(
        self,
        module: ModuleType,
        svc: object,
        path: str,
        body: dict,
    ) -> tuple[int, bytes]:
        httpd = module.serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
        )
        try:
            resp = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as err:
            resp = err
        with resp:
            return resp.status, resp.read()

    def test_never_finishing_engine_ends_at_deadline_on_all_routes(self) -> None:
        module = load_server({"STRATA_REQUEST_DEADLINE_S": "0.25"})
        cases = (
            (
                "openai_stream",
                "/v1/chat/completions",
                {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            ),
            (
                "openai_nonstream",
                "/v1/chat/completions",
                {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": False},
            ),
            (
                "anthropic_stream",
                "/v1/messages",
                {
                    "model": "m",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            ),
            (
                "anthropic_nonstream",
                "/v1/messages",
                {
                    "model": "m",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
            ),
            (
                "responses_stream",
                "/v1/responses",
                {"model": "m", "input": "hi", "stream": True},
            ),
            (
                "responses_nonstream",
                "/v1/responses",
                {"model": "m", "input": "hi", "stream": False},
            ),
        )
        for name, path, body in cases:
            with self.subTest(case=name):
                svc = make_service(module, _StalledFakeEngine())
                timer_patch = mock.patch.object(
                    module.threading,
                    "Timer",
                    wraps=threading.Timer,
                )
                with timer_patch as timer_cls:
                    started = time.monotonic()
                    req = _Request(module, svc, request_bytes(body, path))
                    self.addCleanup(req.close)
                    raw = req.read(timeout=5.0)
                    elapsed = time.monotonic() - started
                timer_cls.assert_not_called()
                self.assertEqual(req.errors, [])
                self.assertTrue(req.done.wait(2.0))
                self.assertGreaterEqual(elapsed, 0.2)
                self.assertLess(elapsed, 3.0)
                self.assertEqual(svc.history[-1]["finish"], "cancel")

                if name == "openai_stream":
                    events = parse_sse(raw)
                    self.assertEqual(events[-1][1], "[DONE]")
                    self.assertEqual(events[-2][1]["choices"][0]["finish_reason"], "stop")
                elif name == "openai_nonstream":
                    payload = json.loads(raw.split(b"\r\n\r\n", 1)[1])
                    self.assertEqual(payload["choices"][0]["finish_reason"], "stop")
                elif name == "anthropic_stream":
                    events = parse_sse(raw)
                    self.assertEqual(events[-1][0], "message_stop")
                    delta = next(p for kind, p in events if kind == "message_delta")
                    self.assertEqual(delta["delta"]["stop_reason"], "end_turn")
                elif name == "anthropic_nonstream":
                    payload = json.loads(raw.split(b"\r\n\r\n", 1)[1])
                    self.assertEqual(payload["stop_reason"], "end_turn")
                elif name == "responses_stream":
                    events = parse_sse(raw)
                    kinds = [kind for kind, _ in events]
                    self.assertIn("response.created", kinds)
                    self.assertIn("response.in_progress", kinds)
                    self.assertNotIn("response.completed", kinds)
                elif name == "responses_nonstream":
                    payload = json.loads(raw.split(b"\r\n\r\n", 1)[1])
                    self.assertEqual(payload["status"], "in_progress")

    def test_trickling_stream_ends_at_deadline(self) -> None:
        module = load_server({"STRATA_REQUEST_DEADLINE_S": "0.25"})
        tok = module.ByteTokenizer()
        svc = make_service(module, _TrickleFakeEngine(tok, interval_s=0.05))
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 500,
            "reasoning_effort": "none",
            "stream": True,
        }
        started = time.monotonic()
        status, raw = self._run_http(module, svc, "/v1/chat/completions", body)
        elapsed = time.monotonic() - started
        self.assertEqual(status, 200)
        self.assertGreaterEqual(elapsed, 0.2)
        self.assertLess(elapsed, 3.0)
        self.assertIn(b"data: [DONE]", raw)
        self.assertEqual(svc.history[-1]["finish"], "cancel")

    def test_fast_request_before_deadline_is_byte_identical_to_deadline_off(self) -> None:
        off_mod = load_server({})
        on_mod = load_server({"STRATA_REQUEST_DEADLINE_S": "10"})

        routes = (
            (
                "/v1/chat/completions",
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "none",
                },
            ),
            (
                "/v1/chat/completions",
                {
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "none",
                    "stream": True,
                },
            ),
            (
                "/v1/messages",
                {
                    "model": "m",
                    "max_tokens": 32,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            ),
            (
                "/v1/messages",
                {
                    "model": "m",
                    "max_tokens": 32,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            ),
            (
                "/v1/responses",
                {"model": "m", "input": "hi", "reasoning": {"effort": "none"}},
            ),
            (
                "/v1/responses",
                {"model": "m", "input": "hi", "reasoning": {"effort": "none"}, "stream": True},
            ),
        )

        fixed_uuid = uuid.UUID("12345678-1234-5678-1234-567812345678")
        for path, body in routes:
            with self.subTest(path=path, stream=body.get("stream", False)):
                outputs: list[bytes] = []
                for mod in (off_mod, on_mod):
                    tok = mod.ByteTokenizer()
                    svc = make_service(mod, mod.MockEngine(tok, "hello", max_context=4096))
                    with (
                        mock.patch.object(mod.uuid, "uuid4", return_value=fixed_uuid),
                        mock.patch.object(mod.time, "time", return_value=1700000000.0),
                    ):
                        req = _Request(mod, svc, request_bytes(body, path))
                        self.addCleanup(req.close)
                        outputs.append(req.read(timeout=5.0))
                        self.assertEqual(req.errors, [])
                self.assertEqual(outputs[1], outputs[0])


class DeadlineSlotReleaseTests(unittest.TestCase):
    """Queue and batch slots are given back when the deadline cancels a request."""

    def test_queue_slot_released_after_deadline_on_active_and_queued_requests(self) -> None:
        module = load_server({"STRATA_REQUEST_DEADLINE_S": "0.25", "STRATA_MAX_QUEUE_DEPTH": "1"})
        svc = make_service(module, _StalledFakeEngine())
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True}

        svc.fifo.acquire()
        held = True
        try:
            queued_req = _Request(module, svc, request_bytes(body, "/v1/chat/completions"))
            self.addCleanup(queued_req.close)
            deadline = time.monotonic() + 3.0
            while svc.status.get("queued", 0) != 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(svc.status.get("queued"), 1)
            raw = queued_req.read(timeout=5.0)
            self.assertTrue(queued_req.done.wait(2.0))
            self.assertIn(b"data: [DONE]", raw)
            self.assertEqual(svc.status.get("queued"), 0)
        finally:
            if held:
                svc.fifo.release()

        stalled_req = _Request(module, svc, request_bytes(body, "/v1/chat/completions"))
        self.addCleanup(stalled_req.close)
        raw2 = stalled_req.read(timeout=5.0)
        self.assertTrue(stalled_req.done.wait(2.0))
        self.assertIn(b"data: [DONE]", raw2)
        self.assertEqual(svc.status.get("queued"), 0)
        self.assertFalse(svc.status.get("busy"))

    def test_batch_slot_released_when_deadline_ends_slot_decoding(self) -> None:
        module = load_server({"STRATA_REQUEST_DEADLINE_S": "0.25"})
        engine = make_batched_engine(module, slots=2)
        svc = make_service(module, engine)

        # Keep slot 0 busy so the incoming request is admitted into slot 1 rather than solo GEN.
        engine.slot_busy[0] = True
        engine.slot_claims.add(0)

        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
            "stream": True,
        }
        req = _Request(module, svc, request_bytes(body, "/v1/chat/completions"))
        self.addCleanup(req.close)
        raw = req.read(timeout=5.0)
        self.assertTrue(req.done.wait(2.0))
        self.assertEqual(req.errors, [])
        self.assertIn(b"data: [DONE]", raw)
        self.assertEqual(engine.active_slots, [1])
        self.assertEqual(engine.bstop_seen, [1])
        self.assertFalse(
            engine.slot_busy[1],
            "batch slot must be freed when deadline cancels request",
        )
        self.assertNotIn(1, engine.slot_claims)
        self.assertEqual(svc.live_reqs, {})
        self.assertEqual(svc.status.get("queued"), 0)
        self.assertFalse(svc.status.get("busy"))


if __name__ == "__main__":
    unittest.main()
