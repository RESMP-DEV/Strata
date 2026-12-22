"""Bounded drain on SIGTERM tests (STRATA_DRAIN_S).

With STRATA_DRAIN_S unset or 0 (the default), SIGTERM takes the existing immediate
shutdown path.  When STRATA_DRAIN_S > 0, SIGTERM stops admitting new requests
(answering 503 like an engine that is starting or stopping), waits up to that many
seconds for in-flight requests to finish, and then runs the existing closers and
cache drop.  A second SIGTERM or SIGINT during the drain exits at once.

    /Users/kearm/Strata/.venv/bin/python -m unittest serve.test_sigterm_drain -v
"""

from __future__ import annotations

import contextlib
import http.client
import importlib.util
import itertools
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

from serve import server as serve_server
from serve.frontend import ChatTemplate

ROOT = Path(serve_server.__file__).resolve().parents[1]
_NAMES = itertools.count()

_HARNESS_SCRIPT = """
import os
import signal
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))

from serve import cache_drop, server

orig_mock = server.MockEngine
orig_serve = server.serve
orig_signal = signal.signal
orig_drop = cache_drop.drop_after_exit

delay_s = float(os.environ.get("TEST_TOKEN_DELAY_S", "0"))
token_count = int(os.environ.get("TEST_TOKEN_COUNT", "10"))
with_proc = os.environ.get("TEST_WITH_PROC", "0") == "1"
real_proc_model = os.environ.get("TEST_REAL_PROC_MODEL", "")
close_delay_s = float(os.environ.get("TEST_CLOSE_DELAY_S", "0"))
sig_in_begin_drain = os.environ.get("TEST_SIGNAL_IN_BEGIN_DRAIN", "")
sig_in_cache_drop = os.environ.get("TEST_SIGNAL_IN_CACHE_DROP", "")

if real_proc_model and not hasattr(os, "posix_fadvise"):
    os.posix_fadvise = lambda fd, offset, length, advice: None


class FakeProc:
    def kill(self) -> None:
        print("EVENT:proc_kill", flush=True)


class ResidentFakeEngine(server.StrataEngine):
    def __init__(self, tok, script, max_context=4096, delay_s=0.0):
        words = " ".join(f"w{i}" for i in range(token_count))
        self.reply = orig_mock(tok, words, max_context=max_context, delay_s=delay_s)
        self.max_context = max_context
        self.info = {}
        self.last = {}
        self.loaded = True
        self.starts = 0
        self.closes = 0
        self.unloaded = False
        self.progress = None
        self.generate_calls = 0
        self.model_path = real_proc_model or None
        if real_proc_model:
            import subprocess as _sub
            self.proc = _sub.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                stdin=_sub.PIPE,
                stdout=_sub.PIPE,
            )
        else:
            self.proc = FakeProc() if with_proc else None

    def alive(self) -> bool:
        return self.loaded

    def exit_code(self):
        return None

    def restart(self) -> None:
        self.loaded = True
        self.starts += 1
        self.unloaded = False

    def close(self) -> None:
        print("EVENT:engine_close_enter", flush=True)
        if close_delay_s > 0:
            import time as _time
            _time.sleep(close_delay_s)
        self.loaded = False
        self.closes += 1
        print("EVENT:engine_close", flush=True)

    def unload(self) -> None:
        self.close()
        self.unloaded = True

    def generate(self, *args, **kwargs):
        self.generate_calls += 1
        print(f"EVENT:generate:{self.generate_calls}", flush=True)
        yield from self.reply.generate(*args, **kwargs)


def make_engine(tok, script, max_context=32768, **_kw):
    return ResidentFakeEngine(tok, script, max_context=4096, delay_s=delay_s)


def wrapped_serve(svc, host="127.0.0.1", port=8095):
    httpd = orig_serve(svc, host=host, port=port)
    orig_shutdown = httpd.shutdown

    def wrapped_shutdown() -> None:
        print("EVENT:httpd_shutdown", flush=True)
        orig_shutdown()

    httpd.shutdown = wrapped_shutdown
    print(f"EVENT:port:{httpd.server_address[1]}", flush=True)
    return httpd


def wrapped_signal(sig, handler):
    res = orig_signal(sig, handler)
    if sig == signal.SIGTERM:
        print("EVENT:sigterm_armed", flush=True)
    return res


def wrapped_drop(engine):
    if sig_in_cache_drop:
        sig = getattr(signal, sig_in_cache_drop)
        if not getattr(wrapped_drop, "_fired", False):
            wrapped_drop._fired = True
            os.kill(os.getpid(), sig)
    print("EVENT:cache_drop", flush=True)
    poll_val = engine.proc.poll() if getattr(engine, "proc", None) is not None else None
    n = orig_drop(engine)
    print(f"EVENT:cache_drop_result:{n}:poll={poll_val}", flush=True)
    return n


orig_begin_drain = server.Service.begin_drain


def wrapped_begin_drain(self):
    orig_begin_drain(self)
    if sig_in_begin_drain:
        os.kill(os.getpid(), getattr(signal, sig_in_begin_drain))


server.MockEngine = make_engine
server.serve = wrapped_serve
signal.signal = wrapped_signal
cache_drop.drop_after_exit = wrapped_drop
server.Service.begin_drain = wrapped_begin_drain

sys.argv = ["serve.server", "--engine", "mock", "--host", "127.0.0.1", "--port", "0"]
sys.exit(server.main())
"""


def load_server(env: dict[str, str]) -> ModuleType:
    """Load a fresh copy of serve/server.py with `env` applied for import-time bounds."""
    path = Path(serve_server.__file__).resolve()
    spec = importlib.util.spec_from_file_location(f"serve_server_drain_{next(_NAMES)}", path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, env, clear=False):
        if "STRATA_DRAIN_S" not in env:
            os.environ.pop("STRATA_DRAIN_S", None)
        spec.loader.exec_module(module)
    return module


class _ServerProcess:
    """Manage a real serve.server subprocess on a loopback port with captured event output."""

    def __init__(self, env: dict[str, str]) -> None:
        proc_env = {**os.environ, **env, "PYTHONUNBUFFERED": "1"}
        if "STRATA_DRAIN_S" not in env:
            proc_env.pop("STRATA_DRAIN_S", None)
        self.events: list[str] = []
        self._cond = threading.Condition()
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _HARNESS_SCRIPT, str(ROOT)],
            cwd=str(ROOT),
            env=proc_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        self.port = self._wait_port()
        self.wait_event("EVENT:sigterm_armed")

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            text = line.rstrip("\r\n")
            with self._cond:
                self.events.append(text)
                self._cond.notify_all()

    def _wait_port(self, timeout: float = 10.0) -> int:
        deadline = time.monotonic() + timeout
        with self._cond:
            while time.monotonic() < deadline:
                for line in self.events:
                    if line.startswith("EVENT:port:"):
                        return int(line.split(":", 2)[2])
                if self.proc.poll() is not None:
                    raise AssertionError(
                        f"server exited early ({self.proc.returncode}): {self.events}"
                    )
                self._cond.wait(timeout=0.1)
        raise AssertionError(f"server did not report port: {self.events}")

    def wait_event(self, prefix: str, timeout: float = 10.0) -> str:
        """Wait for a stdout line starting with `prefix`."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while time.monotonic() < deadline:
                for line in self.events:
                    if line.startswith(prefix):
                        return line
                if self.proc.poll() is not None:
                    raise AssertionError(f"server exited before {prefix!r}: {self.events}")
                self._cond.wait(timeout=0.1)
        raise AssertionError(f"timed out waiting for {prefix!r}: {self.events}")

    def wait_substring(self, needle: str, timeout: float = 10.0) -> str:
        """Wait for a stdout line containing `needle`."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while time.monotonic() < deadline:
                for line in self.events:
                    if needle in line:
                        return line
                if self.proc.poll() is not None:
                    raise AssertionError(f"server exited before {needle!r}: {self.events}")
                self._cond.wait(timeout=0.1)
        raise AssertionError(f"timed out waiting for {needle!r}: {self.events}")

    def cleanup(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        self._reader.join(timeout=2)
        if self.proc.stdout is not None:
            self.proc.stdout.close()


class _StreamClient:
    """Open an SSE stream against a loopback port and read chunks incrementally."""

    def __init__(self, port: int) -> None:
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        body = json.dumps(
            {
                "model": "mock",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 128,
                "reasoning_effort": "none",
                "stream": True,
            }
        )
        self.conn.request(
            "POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"}
        )
        self.resp = self.conn.getresponse()
        self.first_line = threading.Event()
        self.done_reading = threading.Event()
        self.lines: list[str] = []
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        try:
            while True:
                raw = self.resp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                self.lines.append(line)
                if line.startswith("data: "):
                    self.first_line.set()
        except BaseException as exc:
            self.error = exc
        finally:
            self.done_reading.set()

    def wait_started(self, timeout: float = 10.0) -> None:
        if not self.first_line.wait(timeout):
            raise AssertionError(
                f"stream did not emit first SSE chunk "
                f"(status={self.resp.status}, lines={self.lines})"
            )

    def collected_text(self) -> str:
        parts: list[str] = []
        for line in self.lines:
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            payload = json.loads(line[6:])
            delta = payload["choices"][0]["delta"]
            parts.append(delta.get("content") or "")
        return "".join(parts)

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.conn.close()


def _post_json(port: int, path: str, body: dict) -> tuple[int, dict[str, str], dict]:
    """Send a JSON POST to `127.0.0.1:port` and return (status, lower_headers, parsed_body)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(
            "POST",
            path,
            body=json.dumps(body),
            headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, json.loads(raw)
    finally:
        conn.close()


class DrainEnvTests(unittest.TestCase):
    """STRATA_DRAIN_S uses _timeout_env and defaults to 0 (off)."""

    def test_drain_env_parsing_and_default_off(self) -> None:
        self.assertIsNone(load_server({}).DRAIN_S)
        for off in ("", "0", "-1", "not-a-number"):
            with self.subTest(off=off):
                self.assertIsNone(load_server({"STRATA_DRAIN_S": off}).DRAIN_S)
        self.assertEqual(load_server({"STRATA_DRAIN_S": "2.5"}).DRAIN_S, 2.5)


class SigtermDrainTests(unittest.TestCase):
    """End-to-end loopback and signal tests for bounded SIGTERM drain."""

    def _start(self, env: dict[str, str]) -> _ServerProcess:
        srv = _ServerProcess(env)
        self.addCleanup(srv.cleanup)
        return srv

    def test_drain_off_cuts_inflight_stream_immediately(self) -> None:
        for env in ({}, {"STRATA_DRAIN_S": "0"}):
            with self.subTest(env=env):
                srv = self._start({**env, "TEST_TOKEN_DELAY_S": "0.5", "TEST_TOKEN_COUNT": "20"})
                client = _StreamClient(srv.port)
                self.addCleanup(client.close)
                client.wait_started()

                t0 = time.monotonic()
                srv.proc.send_signal(signal.SIGTERM)
                rc = srv.proc.wait(timeout=5)
                elapsed = time.monotonic() - t0

                self.assertEqual(rc, 0)
                self.assertLess(elapsed, 3.0)
                self.assertTrue(client.done_reading.wait(5))
                self.assertNotIn("data: [DONE]", client.lines)
                self.assertIn("EVENT:httpd_shutdown", srv.events)
                self.assertIn("EVENT:engine_close", srv.events)
                self.assertIn("EVENT:cache_drop", srv.events)

    def test_drain_on_completes_inflight_stream_then_exits(self) -> None:
        srv = self._start(
            {"STRATA_DRAIN_S": "5", "TEST_TOKEN_DELAY_S": "0.04", "TEST_TOKEN_COUNT": "12"}
        )
        client = _StreamClient(srv.port)
        self.addCleanup(client.close)
        client.wait_started()

        srv.proc.send_signal(signal.SIGTERM)
        self.assertTrue(client.done_reading.wait(10))
        rc = srv.proc.wait(timeout=5)

        self.assertEqual(rc, 0)
        self.assertIn("data: [DONE]", client.lines)
        expected = " ".join(f"w{i}" for i in range(12))
        self.assertEqual(client.collected_text(), expected)
        idx_shut = srv.events.index("EVENT:httpd_shutdown")
        idx_close = srv.events.index("EVENT:engine_close")
        idx_drop = srv.events.index("EVENT:cache_drop")
        self.assertLess(idx_shut, idx_close)
        self.assertLess(idx_close, idx_drop)

    def test_stream_longer_than_bound_is_cut_and_server_exits(self) -> None:
        srv = self._start(
            {"STRATA_DRAIN_S": "0.7", "TEST_TOKEN_DELAY_S": "0.3", "TEST_TOKEN_COUNT": "40"}
        )
        client = _StreamClient(srv.port)
        self.addCleanup(client.close)
        client.wait_started()

        t0 = time.monotonic()
        srv.proc.send_signal(signal.SIGTERM)
        rc = srv.proc.wait(timeout=5)
        elapsed = time.monotonic() - t0

        self.assertEqual(rc, 0)
        self.assertGreaterEqual(elapsed, 0.65)
        self.assertLess(elapsed, 3.0)
        self.assertTrue(client.done_reading.wait(5))
        self.assertNotIn("data: [DONE]", client.lines)
        self.assertIn("EVENT:httpd_shutdown", srv.events)
        self.assertIn("EVENT:engine_close", srv.events)
        self.assertIn("EVENT:cache_drop", srv.events)

    def test_second_signal_during_drain_exits_at_once(self) -> None:
        for second_sig in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(second_sig=second_sig.name):
                srv = self._start(
                    {
                        "STRATA_DRAIN_S": "10",
                        "TEST_TOKEN_DELAY_S": "0.5",
                        "TEST_TOKEN_COUNT": "30",
                        "TEST_WITH_PROC": "1",
                    }
                )
                client = _StreamClient(srv.port)
                self.addCleanup(client.close)
                client.wait_started()

                srv.proc.send_signal(signal.SIGTERM)
                srv.wait_substring("draining for up to")

                t0 = time.monotonic()
                srv.proc.send_signal(second_sig)
                rc = srv.proc.wait(timeout=5)
                elapsed = time.monotonic() - t0

                self.assertEqual(rc, 0)
                self.assertLess(elapsed, 3.0)
                self.assertTrue(client.done_reading.wait(5))
                self.assertNotIn("data: [DONE]", client.lines)
                self.assertIn("EVENT:proc_kill", srv.events)
                self.assertIn("EVENT:httpd_shutdown", srv.events)
                self.assertIn("EVENT:engine_close", srv.events)
                self.assertIn("EVENT:cache_drop", srv.events)

    def test_request_after_sigterm_is_refused_and_never_reaches_engine(self) -> None:
        srv = self._start(
            {"STRATA_DRAIN_S": "5", "TEST_TOKEN_DELAY_S": "0.12", "TEST_TOKEN_COUNT": "10"}
        )
        client = _StreamClient(srv.port)
        self.addCleanup(client.close)
        client.wait_started()

        srv.proc.send_signal(signal.SIGTERM)
        srv.wait_substring("draining for up to")

        routes = (
            (
                "/v1/chat/completions",
                {
                    "model": "mock",
                    "messages": [{"role": "user", "content": "new"}],
                    "max_tokens": 16,
                },
                "openai",
            ),
            (
                "/v1/messages",
                {
                    "model": "mock",
                    "messages": [{"role": "user", "content": "new"}],
                    "max_tokens": 16,
                },
                "anthropic",
            ),
            (
                "/v1/responses",
                {"model": "mock", "input": "new", "max_output_tokens": 16},
                "responses",
            ),
        )
        for path, body, kind in routes:
            with self.subTest(path=path):
                status, headers, payload = _post_json(srv.port, path, body)
                self.assertEqual(status, 503)
                self.assertNotIn("retry-after", headers)
                if kind == "responses":
                    self.assertEqual(payload["error"]["type"], "server_error")
                    self.assertEqual(payload["error"]["code"], "server_error")
                else:
                    self.assertEqual(payload["error"]["type"], "server_error")

        self.assertTrue(client.done_reading.wait(10))
        self.assertIn("data: [DONE]", client.lines)
        self.assertEqual(srv.proc.wait(timeout=5), 0)
        gen_events = [line for line in srv.events if line.startswith("EVENT:generate:")]
        self.assertEqual(gen_events, ["EVENT:generate:1"])

    def test_drain_without_inflight_request_does_not_delay_exit(self) -> None:
        srv = self._start({"STRATA_DRAIN_S": "10"})
        t0 = time.monotonic()
        srv.proc.send_signal(signal.SIGTERM)
        rc = srv.proc.wait(timeout=5)
        elapsed = time.monotonic() - t0

        self.assertEqual(rc, 0)
        self.assertLess(elapsed, 3.0)
        self.assertIn("EVENT:httpd_shutdown", srv.events)
        self.assertIn("EVENT:engine_close", srv.events)
        self.assertIn("EVENT:cache_drop", srv.events)

    def test_sigint_then_sigterm_during_close_completes_all_closers_and_cache_drop(self) -> None:
        srv = self._start(
            {"STRATA_DRAIN_S": "5", "TEST_WITH_PROC": "1", "TEST_CLOSE_DELAY_S": "2.0"}
        )
        srv.proc.send_signal(signal.SIGINT)
        srv.wait_event("EVENT:engine_close_enter")
        srv.proc.send_signal(signal.SIGTERM)
        rc = srv.proc.wait(timeout=5)

        self.assertEqual(rc, 0)
        self.assertIn("EVENT:proc_kill", srv.events)
        self.assertIn("EVENT:httpd_shutdown", srv.events)
        self.assertIn("EVENT:cache_drop", srv.events)
        self.assertIn("[strata] stopped", srv.events)

    def test_second_signal_between_begin_drain_and_wait_runs_closers(self) -> None:
        for sig_name in ("SIGTERM", "SIGINT"):
            with self.subTest(sig=sig_name):
                srv = self._start(
                    {
                        "STRATA_DRAIN_S": "5",
                        "TEST_WITH_PROC": "1",
                        "TEST_SIGNAL_IN_BEGIN_DRAIN": sig_name,
                    }
                )
                srv.proc.send_signal(signal.SIGTERM)
                rc = srv.proc.wait(timeout=5)

                self.assertEqual(rc, 0)
                self.assertIn("EVENT:proc_kill", srv.events)
                self.assertIn("EVENT:httpd_shutdown", srv.events)
                self.assertIn("EVENT:engine_close", srv.events)
                self.assertIn("EVENT:cache_drop", srv.events)
                self.assertIn("[strata] stopped", srv.events)

    def test_signal_during_cache_drop_does_not_escape_or_skip_drop(self) -> None:
        srv = self._start(
            {"STRATA_DRAIN_S": "5", "TEST_WITH_PROC": "1", "TEST_SIGNAL_IN_CACHE_DROP": "SIGTERM"}
        )
        srv.proc.send_signal(signal.SIGTERM)
        rc = srv.proc.wait(timeout=5)

        self.assertEqual(rc, 0)
        self.assertIn("EVENT:cache_drop", srv.events)
        self.assertIn("[strata] stopped", srv.events)

    def test_drain_unset_sigterm_takes_previous_path(self) -> None:
        srv = self._start({"TEST_TOKEN_DELAY_S": "0.5", "TEST_TOKEN_COUNT": "20"})
        client = _StreamClient(srv.port)
        self.addCleanup(client.close)
        client.wait_started()

        t0 = time.monotonic()
        srv.proc.send_signal(signal.SIGTERM)
        rc = srv.proc.wait(timeout=5)
        elapsed = time.monotonic() - t0

        self.assertEqual(rc, 0)
        self.assertLess(elapsed, 3.0)
        self.assertTrue(client.done_reading.wait(5))
        self.assertNotIn("data: [DONE]", client.lines)
        self.assertIn("[strata] stopping (Ctrl+C again to end the engine at once) ...", srv.events)
        self.assertFalse(any("draining for up to" in line for line in srv.events))
        self.assertIn("EVENT:httpd_shutdown", srv.events)
        self.assertIn("EVENT:engine_close", srv.events)
        self.assertIn("EVENT:cache_drop", srv.events)


class InFlightMcpAndInStreamErrorTests(unittest.TestCase):
    """MCP round-2 re-queue survives drain and mid-stream refusals stay in-stream."""

    def _raw_post(self, port: int, path: str, body: dict) -> bytes:
        payload = json.dumps(body).encode()
        with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
            sock.sendall(
                f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
                f"anthropic-version: 2023-06-01\r\nConnection: close\r\n\r\n".encode()
                + payload
            )
            parts: list[bytes] = []
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                parts.append(chunk)
        return b"".join(parts)

    def test_mcp_round2_completes_after_drain_starts_and_new_request_is_refused(self) -> None:
        tok = serve_server.ByteTokenizer()
        scripts = [
            "</think>\n\n<tool_call>\n<function=srv__echo>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
            "</think>\n\ndone after mcp",
        ]
        eng = serve_server.MockEngine(tok, scripts, max_context=8192)
        svc = serve_server.Service(eng, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))

        class _FakeHub:
            settings = {"max_rounds": 4}

            def wait(self, _s: float) -> None:
                pass

            def template_tools(self, exclude=None) -> list[dict]:
                return [
                    {"name": "srv__echo", "description": "echo", "parameters": {"type": "object"}}
                ]

            def routes(self) -> dict:
                return {"srv__echo": (type("S", (), {"name": "srv"})(), "echo")}

            def call(self, _name: str, _args: dict, _cancel) -> dict:
                svc.begin_drain()
                return {"ok": True, "text": "tool-ok", "chars": 7, "truncated": False, "ms": 1}

        svc.mcp = _FakeHub()
        httpd = serve_server.serve(svc, host="127.0.0.1", port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        port = httpd.server_address[1]

        raw = self._raw_post(
            port,
            "/v1/chat/completions",
            {
                "model": "mock",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": True,
                "strata_mcp": True,
                "max_tokens": 256,
            },
        )
        self.assertEqual(raw.count(b"HTTP/1.0 "), 1)
        self.assertTrue(raw.startswith(b"HTTP/1.0 200 "))
        self.assertNotIn(b"HTTP/1.0 503", raw)
        self.assertIn(b"data: [DONE]", raw)
        text = "".join(
            json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
            for line in raw.decode("utf-8").splitlines()
            if line.startswith("data: {")
        )
        self.assertEqual(text, "done after mcp")
        self.assertEqual(svc.status["queued"], 0)
        self.assertEqual(svc.in_flight, 0)

        status, _, payload = _post_json(
            port,
            "/v1/chat/completions",
            {"model": "mock", "messages": [{"role": "user", "content": "new"}], "max_tokens": 16},
        )
        self.assertEqual(status, 503)
        self.assertEqual(payload["error"]["type"], "server_error")

    def test_midstream_refusal_emits_route_error_event_without_second_status_line(self) -> None:
        tok = serve_server.ByteTokenizer()

        class _MidStreamRefuseEngine(serve_server.MockEngine):
            def generate(self, ids, max_new, sampling, cancel):
                yield tok.encode("ok")[0]
                raise serve_server.EngineStarting("the server is stopping; try again shortly")

        eng = _MidStreamRefuseEngine(tok, "</think>\n\nhi", max_context=8192)
        svc = serve_server.Service(eng, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        httpd = serve_server.serve(svc, host="127.0.0.1", port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        port = httpd.server_address[1]

        cases = (
            (
                "/v1/chat/completions",
                {
                    "model": "mock",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                    "max_tokens": 32,
                },
                b"data: [DONE]",
                b'"type": "server_error"',
            ),
            (
                "/v1/responses",
                {"model": "mock", "input": "hi", "stream": True, "max_output_tokens": 32},
                b"event: response.failed",
                b'"code": "server_error"',
            ),
            (
                "/v1/messages",
                {
                    "model": "mock",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                    "max_tokens": 32,
                },
                b"event: error",
                b'"type": "api_error"',
            ),
        )
        for path, body, marker, err_marker in cases:
            with self.subTest(path=path):
                raw = self._raw_post(port, path, body)
                self.assertEqual(raw.count(b"HTTP/1.0 "), 1)
                self.assertTrue(raw.startswith(b"HTTP/1.0 200 "))
                self.assertIn(marker, raw)
                self.assertIn(err_marker, raw)


class SlotActionAndLoadDrainTests(unittest.TestCase):
    """Slot actions and load endpoints count as in-flight and refuse new work during drain."""

    def test_inflight_slot_action_waits_for_drain_and_new_slot_and_load_are_refused(self) -> None:
        tok = serve_server.ByteTokenizer()
        started = threading.Event()
        release = threading.Event()

        class _SlotEngine(serve_server.MockEngine):
            def __init__(self) -> None:
                super().__init__(tok, "</think>\n\nhi", max_context=8192)
                self.up = True
                self.restarts = 0

            def alive(self) -> bool:
                return self.up

            def restart(self) -> None:
                self.restarts += 1
                self.up = True

            def session_file(self, action: str, path: str) -> dict:
                if action == "save":
                    started.set()
                    release.wait(10)
                    Path(path).write_bytes(b"session")
                return {"tokens": 4, "bytes": 7, "ms": 10}

        with tempfile.TemporaryDirectory() as tmp:
            eng = _SlotEngine()
            svc = serve_server.Service(
                eng, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja")
            )
            svc.slot_save_path = tmp
            httpd = serve_server.serve(svc, host="127.0.0.1", port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            port = httpd.server_address[1]

            result: list[tuple[int, dict[str, str], dict]] = []

            def do_save() -> None:
                result.append(_post_json(port, "/slots/0?action=save", {"filename": "a.bin"}))

            self.addCleanup(release.set)
            t = threading.Thread(target=do_save)
            t.start()
            self.addCleanup(t.join, 5)
            self.assertTrue(started.wait(10))
            self.assertEqual(svc.in_flight, 1)

            svc.begin_drain()
            self.assertFalse(svc.wait_drain(0.15))

            for path, body in (
                ("/slots/0?action=save", {"filename": "b.bin"}),
                ("/slots/0?action=restore", {"filename": "a.bin"}),
                ("/v1/load", {"model": svc.model}),
                ("/load", {}),
            ):
                with self.subTest(path=path):
                    eng.up = False
                    status, headers, payload = _post_json(port, path, body)
                    self.assertEqual(status, 503)
                    self.assertNotIn("retry-after", headers)
                    self.assertEqual(payload["error"]["type"], "server_error")
                    self.assertEqual(eng.restarts, 0)
            eng.up = True

            release.set()
            t.join(10)
            self.assertEqual(result[0][0], 200)
            self.assertTrue(svc.wait_drain(1.0))
            self.assertEqual(svc.in_flight, 0)

    def test_force_kill_reaps_real_proc_before_cache_drop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "model.gguf"
            model_file.write_bytes(b"x" * 4096)
            srv = _ServerProcess(
                {
                    "STRATA_DRAIN_S": "5",
                    "STRATA_DROP_CACHE_ON_EXIT": "1",
                    "TEST_CLOSE_DELAY_S": "2.0",
                    "TEST_REAL_PROC_MODEL": str(model_file),
                }
            )
            self.addCleanup(srv.cleanup)
            srv.proc.send_signal(signal.SIGINT)
            srv.wait_event("EVENT:engine_close_enter")
            srv.proc.send_signal(signal.SIGINT)
            rc = srv.proc.wait(timeout=5)

            self.assertEqual(rc, 0)
            drop_line = srv.wait_event("EVENT:cache_drop_result:")
            self.assertTrue(drop_line.startswith("EVENT:cache_drop_result:1:poll=-"), drop_line)

    def test_responses_503_has_no_retry_after_while_other_routes_keep_theirs(self) -> None:
        tok = serve_server.ByteTokenizer()
        eng = serve_server.MockEngine(tok, "</think>\n\nhi", max_context=8192)
        svc = serve_server.Service(eng, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))

        def busy_load(*_a, **_kw) -> None:
            raise serve_server.GpuBusy("busy", retry_after=15)

        svc.load = busy_load
        httpd = serve_server.serve(svc, host="127.0.0.1", port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        port = httpd.server_address[1]

        status, headers, payload = _post_json(
            port, "/v1/responses", {"model": "mock", "input": "hi"}
        )
        self.assertEqual(status, 503)
        self.assertNotIn("retry-after", headers)
        self.assertEqual(payload["error"]["code"], "server_error")

        for path, body in (
            (
                "/v1/chat/completions",
                {"model": "mock", "messages": [{"role": "user", "content": "hi"}]},
            ),
            (
                "/v1/messages",
                {
                    "model": "mock",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 16,
                },
            ),
            ("/load", {}),
        ):
            with self.subTest(path=path):
                s2, h2, _ = _post_json(port, path, body)
                self.assertEqual(s2, 503)
                self.assertEqual(h2.get("retry-after"), "15")

    def test_stream_refused_after_first_byte_via_do_post_never_writes_second_status_line(
        self,
    ) -> None:
        tok = serve_server.ByteTokenizer()
        eng = serve_server.MockEngine(tok, "</think>\n\nhi", max_context=8192)
        svc = serve_server.Service(eng, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        svc.codex_thread_titles = True
        httpd = serve_server.serve(svc, host="127.0.0.1", port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        port = httpd.server_address[1]

        def failing_events(_req, _model):
            yield {"type": "response.created", "response": {"id": "r1"}}
            raise serve_server.EngineStarting("stopping")

        with mock.patch.object(serve_server.responses_api, "thread_title_events", failing_events):
            payload = json.dumps({"model": "mock", "input": "hi", "stream": True}).encode()
            with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
                sock.sendall(
                    f"POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                    f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
                    f"Connection: close\r\n\r\n".encode()
                    + payload
                )
                chunks: list[bytes] = []
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    chunks.append(chunk)
        raw = b"".join(chunks)
        self.assertEqual(raw.count(b"HTTP/1.0 "), 1)
        self.assertTrue(raw.startswith(b"HTTP/1.0 200 "))
        self.assertNotIn(b"HTTP/1.0 503", raw)


if __name__ == "__main__":
    unittest.main()
