"""serve/test_request_deadline.py - the whole-request deadline (STRATA_REQUEST_DEADLINE_S, #1608).

The deadline is opt-in and off by default: with it unset or 0, no timer is armed, no extra check runs, and healthy
requests finish as before.  When set above zero, a request still running past the bound ends through its existing
cancel path and gives back its queue and batch slots.

    python -m unittest serve.test_request_deadline -v
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import os
import socket
import sys
import threading
import time
import unittest
import uuid
from pathlib import Path
from types import ModuleType
from unittest import mock

from serve import server as serve_server
from serve.frontend import ChatTemplate

ROOT = Path(serve_server.__file__).resolve().parents[1]
_NAMES = itertools.count()


def load_server(env: dict[str, str]) -> ModuleType:
    """Load a fresh copy of serve/server.py with `env` applied for import-time bounds."""
    path = Path(serve_server.__file__).resolve()
    spec = importlib.util.spec_from_file_location(f"serve_server_deadline_{next(_NAMES)}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    with mock.patch.dict(os.environ, env, clear=False):
        if "STRATA_REQUEST_DEADLINE_S" not in env:
            os.environ.pop("STRATA_REQUEST_DEADLINE_S", None)
        spec.loader.exec_module(module)
    return module


class _Server:
    server_address = ("127.0.0.1", 0)


class _StalledFakeEngine:
    """An engine that never answers until its cancel event is set (a request that makes no progress)."""

    def __init__(self, max_context: int = 4096) -> None:
        self.max_context = max_context
        self.info: dict = {}
        self.last: dict = {}

    def alive(self) -> bool:
        return True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        cancel.wait(30)
        return
        yield  # pragma: no cover - a generator that never yields


def make_service(module: ModuleType, engine) -> object:
    tok = module.ByteTokenizer()
    template = module.ChatTemplate(ROOT / "serve" / "chat_template.jinja")
    return module.Service(engine, tok, template)


def request_bytes(body: dict | None = None, path: str = "/v1/chat/completions") -> bytes:
    raw = json.dumps(body or {"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
    head = (f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\n\r\n").encode()
    return head + raw


class _Request:
    """One HTTP request through the real handler over a socket pair."""

    def __init__(self, module: ModuleType, svc, raw: bytes) -> None:
        self.client, server_side = socket.socketpair()
        self.errors: list[BaseException] = []
        self.done = threading.Event()
        handler = module.make_handler(svc)
        self.client.sendall(raw)

        def run():
            try:
                handler(server_side, ("127.0.0.1", 12345), _Server())
            except BaseException as exc:
                self.errors.append(exc)
            finally:
                self.done.set()
                try:
                    server_side.close()
                except OSError:
                    pass

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def read(self, timeout: float = 10.0) -> bytes:
        out, end = b"", time.monotonic() + timeout
        self.client.settimeout(1.0)
        while time.monotonic() < end:
            try:
                piece = self.client.recv(65536)
            except socket.timeout:
                continue
            if not piece:
                break
            out += piece
        return out

    def close(self):
        try:
            self.client.close()
        except OSError:
            pass


class DeadlineEnvTests(unittest.TestCase):
    def test_off_by_default_and_parses_env(self):
        self.assertIsNone(load_server({}).REQUEST_DEADLINE_S)
        self.assertIsNone(load_server({"STRATA_REQUEST_DEADLINE_S": "0"}).REQUEST_DEADLINE_S)
        self.assertIsNone(load_server({"STRATA_REQUEST_DEADLINE_S": "-2"}).REQUEST_DEADLINE_S)
        self.assertIsNone(load_server({"STRATA_REQUEST_DEADLINE_S": "bad"}).REQUEST_DEADLINE_S)
        self.assertEqual(load_server({"STRATA_REQUEST_DEADLINE_S": "1.5"}).REQUEST_DEADLINE_S, 1.5)

    def test_default_off_arms_no_timer(self):
        module = load_server({})
        tok = module.ByteTokenizer()
        svc = make_service(module, module.MockEngine(tok, "hello", max_context=4096))
        request = _Request(module, svc, request_bytes())
        self.addCleanup(request.close)
        raw = request.read()
        self.assertTrue(request.done.wait(5.0))
        self.assertEqual(request.errors, [])
        self.assertIn(b"200 OK", raw)
        self.assertIn(b'"content"', raw)


class _BrokenFakeEngine(_StalledFakeEngine):
    """An engine whose generation fails after the request started."""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        raise ValueError("the engine failed")
        yield  # pragma: no cover


class OutcomeCounters(unittest.TestCase):
    """The turn's outcome counters the Prometheus metrics read (#1608)."""

    def test_a_finished_request_counts_as_succeeded(self):
        module = load_server({})
        tok = module.ByteTokenizer()
        svc = make_service(module, module.MockEngine(tok, "hello", max_context=4096))
        request = _Request(module, svc, request_bytes({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                                       "reasoning_effort": "none"}))
        self.addCleanup(request.close)
        request.read()
        self.assertTrue(request.done.wait(5.0))
        self.assertEqual(svc.totals["succeeded"], 1)
        self.assertEqual(svc.totals["failed"], 0)

    def test_a_failed_generation_counts_as_failed(self):
        module = load_server({})
        svc = make_service(module, _BrokenFakeEngine())
        request = _Request(module, svc, request_bytes({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                                       "reasoning_effort": "none"}))
        self.addCleanup(request.close)
        raw = request.read()
        self.assertTrue(request.done.wait(5.0))
        self.assertIn(b"400", raw.split(b"\r\n", 1)[0])
        self.assertEqual(svc.totals["failed"], 1)
        self.assertEqual(svc.totals["succeeded"], 0)


class DeadlineEnforcementTests(unittest.TestCase):
    def test_a_request_that_never_finishes_ends_at_the_deadline(self):
        module = load_server({"STRATA_REQUEST_DEADLINE_S": "0.25"})
        svc = make_service(module, _StalledFakeEngine())
        started = time.monotonic()
        request = _Request(module, svc, request_bytes({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                                       "reasoning_effort": "none"}))
        self.addCleanup(request.close)
        raw = request.read(timeout=10.0)
        elapsed = time.monotonic() - started
        self.assertTrue(request.done.wait(2.0))
        self.assertEqual(request.errors, [])
        self.assertGreaterEqual(elapsed, 0.2, "the deadline must be waited for")
        self.assertLess(elapsed, 8.0, "the request must end at the deadline")
        self.assertIn(b"200 OK", raw)
        self.assertEqual(svc.history[-1]["finish"], "cancel", "the request ends through its cancel path")

    def test_a_fast_request_is_byte_identical_with_the_deadline_on(self):
        off_mod = load_server({})
        on_mod = load_server({"STRATA_REQUEST_DEADLINE_S": "10"})
        outputs = []
        fixed_uuid = uuid.UUID("12345678-1234-5678-1234-567812345678")
        for mod in (off_mod, on_mod):
            tok = mod.ByteTokenizer()
            svc = make_service(mod, mod.MockEngine(tok, "hello", max_context=4096))
            with (mock.patch.object(mod.uuid, "uuid4", return_value=fixed_uuid),
                  mock.patch.object(mod.time, "time", return_value=1700000000.0)):
                request = _Request(mod, svc, request_bytes({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                                            "reasoning_effort": "none"}))
                self.addCleanup(request.close)
                outputs.append(request.read(timeout=5.0))
                self.assertEqual(request.errors, [])
        self.assertEqual(outputs[1], outputs[0])


if __name__ == "__main__":
    unittest.main()
