"""serve/test_lockup_bounds.py - the bounds that keep a stalled client, a wedged engine, a dead request thread and a
hung build from pinning a thread or a console for good (#1608).

The HTTP part runs the real handler over a socket pair, so it needs no listening socket: the client side sends the
request and (in the stalled case) never reads, which is exactly a client that stopped reading.

    python -m unittest serve.test_lockup_bounds -v
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, ClientGone, EngineBusy, MockEngine, ModelBusy,  # noqa: E402
                          Service, StrataEngine)

ROOT = Path(__file__).resolve().parents[1]


class _SendAll:
    """The writer the handler uses (socketserver writes straight to the socket)."""

    def __init__(self, sock):
        self.sock = sock

    def write(self, data):
        self.sock.sendall(data)
        return len(data)

    def flush(self):
        pass


class _Server:
    """What the handler needs of the server it belongs to."""

    server_address = ("127.0.0.1", 0)


def request_bytes(body: dict | None = None, path: str = "/v1/chat/completions") -> bytes:
    raw = json.dumps(body or {"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
    head = (f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\n\r\n").encode()
    return head + raw


class _Request:
    """One HTTP request through the real handler over a socket pair.

    sndbuf: the server side's send buffer (small: the client's writes then block once it is full, which is a
    client that stopped reading).  The client side is never read by the test unless the test reads it.
    """

    def __init__(self, svc, raw: bytes, sndbuf: int | None = None):
        self.client, server_side = socket.socketpair()
        if sndbuf:
            server_side.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, sndbuf)
        self.errors: list[BaseException] = []
        self.done = threading.Event()
        handler = server.make_handler(svc)
        self.client.sendall(raw)

        def run():
            try:
                handler(server_side, ("127.0.0.1", 12345), _Server())
            except BaseException as e:                    # the handler's own failure is the test's business
                self.errors.append(e)
            finally:
                self.done.set()
                try:
                    server_side.close()
                except OSError:
                    pass

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def read(self, timeout: float = 30.0) -> bytes:
        """Everything the server sent, until it closed the connection."""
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


def engine_without_process() -> StrataEngine:
    """A StrataEngine with the admission state of a started one and no process (as in serve/test_admit_order.py)."""
    e = StrataEngine("missing-executable", [], lazy=True)
    e.batch = 2
    e.slot_busy = [False] * 2
    e.slot_claims, e.slot_releasing, e._orphan_seen = set(), set(), {}
    e.slot_cv = threading.Condition()
    e.waiting, e.admitting, e.wait_lens, e.ctl_epoch = 0, 0, [], 0
    e.ctl = threading.Lock()
    e.gen = 1
    e.up = True
    e.alive = lambda: e.up
    return e


def load_setup():
    """setup.py as a module (it is a script: its main() is behind the __main__ guard)."""
    spec = importlib.util.spec_from_file_location("strata_setup_for_tests", ROOT / "setup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WriteBound(unittest.TestCase):
    """#1608: the response phase is bounded per write: a client that stopped reading cannot pin the thread."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "x" * 1000, max_context=4096), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def test_a_write_to_a_client_that_stopped_reading_times_out(self):
        client, server_side = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(server_side.close)
        server_side.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        writer = server.IdleWriter(_SendAll(server_side), server_side)
        with mock.patch.object(server, "WRITE_IDLE_S", 0.5):
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                for _ in range(1000):
                    writer.write(b"x" * 4096)
            elapsed = time.monotonic() - started
        self.assertLess(elapsed, 15, "the write must give up at the bound, not wait for good")

    def test_a_healthy_client_is_never_held_up(self):
        client, server_side = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(server_side.close)
        stop = threading.Event()

        def drain():
            while not stop.is_set():
                try:
                    if not client.recv(65536):
                        return
                except OSError:
                    return

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        self.addCleanup(stop.set)
        writer = server.IdleWriter(_SendAll(server_side), server_side)
        with mock.patch.object(server, "WRITE_IDLE_S", 0.5):
            for _ in range(20):
                writer.write(b"x" * 4096)
            time.sleep(1.5)                     # an SSE stream is idle between tokens: no write, no timer
            writer.write(b"x" * 4096)           # ... and the next write still goes through

    def test_a_healthy_request_answers_unchanged(self):
        request = _Request(self.svc, request_bytes())
        self.addCleanup(request.close)
        response = request.read()
        self.assertEqual(request.errors, [])
        self.assertIn(b"200 OK", response)
        self.assertIn(b'"content"', response)

    def test_a_silent_client_does_not_block_the_next_request(self):
        streamed = request_bytes({"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True})
        with mock.patch.object(server, "WRITE_IDLE_S", 0.5):
            silent = _Request(self.svc, streamed, sndbuf=4096)
            self.addCleanup(silent.close)
            self.assertTrue(silent.done.wait(60), "the stalled request must end, not wait for good")
            nxt = _Request(self.svc, request_bytes())
            self.addCleanup(nxt.close)
            response = nxt.read()
        self.assertEqual(silent.errors, [])
        self.assertIn(b"200 OK", response)
        self.assertIn(b'"content"', response)

    def test_without_the_bound_the_silent_client_still_blocks(self):
        streamed = request_bytes({"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True})
        with mock.patch.object(server, "WRITE_IDLE_S", 3600):
            silent = _Request(self.svc, streamed, sndbuf=4096)
            self.addCleanup(silent.close)
            time.sleep(3)
            self.assertFalse(silent.done.is_set(), "without the bound the stalled client must still block")
        silent.close()                          # the peer is gone: the blocked write ends
        self.assertTrue(silent.done.wait(30))


class TurnBound(unittest.TestCase):
    """#1608: the engine's turn (the FIFO) is bounded: a turn that never frees up ends the request loudly."""

    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def test_a_turn_that_never_frees_up_fails_within_its_bound(self):
        self.svc.fifo.acquire()
        self.addCleanup(self.svc.fifo.release)
        with mock.patch.object(server, "FIFO_WAIT_S", 0.5):
            started = time.monotonic()
            with self.assertRaises(ModelBusy) as caught:
                with self.svc._turn():
                    pass
            elapsed = time.monotonic() - started
        self.assertIn("did not free up", str(caught.exception))
        self.assertLess(elapsed, 15, "the wait must give up at the bound, not wait for good")

    def test_a_client_that_leaves_while_waiting_gives_the_place_up(self):
        self.svc.fifo.acquire()
        self.addCleanup(self.svc.fifo.release)
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(ClientGone):
            with self.svc._turn(cancel):
                pass

    def test_a_healthy_turn_takes_the_engine_and_gives_it_back(self):
        with self.svc._turn():
            self.assertTrue(self.svc.fifo.locked())
        self.assertFalse(self.svc.fifo.locked())


class QueueBound(unittest.TestCase):
    """#1608: the engine's line queues are bounded: a dead reader cannot let them grow without limit."""

    def test_the_engine_queues_are_bounded(self):
        q = server.engine_queue()
        self.assertEqual(q.maxsize, server.ENGINE_QUEUE_MAX)
        self.assertGreater(q.maxsize, 0)

    def test_a_started_engine_uses_the_bounded_queues(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "fake_engine.py"
            script.write_text(f"#!{sys.executable}\n"
                              "import sys\n"
                              "print('INFO batch_slots=2', flush=True)\n"
                              "print('READY 4096 stop', flush=True)\n"
                              "for line in sys.stdin:\n"
                              "    pass\n", encoding="utf-8")
            script.chmod(0o700)
            engine = StrataEngine(str(script), ["--batch", "2"])
            try:
                self.assertEqual(engine.lines.maxsize, server.ENGINE_QUEUE_MAX)
                self.assertEqual(len(engine.slot_q), 2)
                for q in engine.slot_q:
                    self.assertEqual(q.maxsize, server.ENGINE_QUEUE_MAX)
            finally:
                engine.close()

    def test_a_full_queue_applies_backpressure_and_reports_the_overflow(self):
        q = server.engine_queue()
        for i in range(q.maxsize):
            q.put_nowait(f"line {i}")
        started = time.monotonic()
        self.assertFalse(server.queue_put(q, "one more", 0.2))
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(q.qsize(), q.maxsize, "the queue must not grow past its bound")
        q.get_nowait()                          # a reader takes one line: there is room again
        self.assertTrue(server.queue_put(q, "now there is room", 0.2))

    def test_the_overflow_says_so_and_ends_the_engine(self):
        engine = StrataEngine("missing-executable", [], lazy=True)
        ended = []

        class _Proc:
            def terminate(self):
                ended.append(True)

        engine.proc = _Proc()
        with mock.patch("builtins.print"):
            engine._overflow(server.engine_queue())
        self.assertIn("queue stayed full", engine.overflow)
        self.assertEqual(ended, [True])


class ControlBound(unittest.TestCase):
    """#1608: the wait for the engine's control lines is bounded: a request that waits for good ends loudly."""

    def test_a_request_that_waits_for_the_control_lines_fails_within_its_bound(self):
        engine = engine_without_process()
        engine.ctl.acquire()
        self.addCleanup(engine.ctl.release)
        with mock.patch.object(server, "CONTROL_WAIT_S", 0.5):
            gen = engine._take_control(threading.Event(), 100)
            started = time.monotonic()
            with self.assertRaises(EngineBusy) as caught:
                while True:
                    next(gen)
            elapsed = time.monotonic() - started
        self.assertIn("did not free up", str(caught.exception))
        self.assertLess(elapsed, 15, "the wait must give up at the bound, not wait for good")
        self.assertEqual(engine.waiting, 0, "the waiter must give its place up")

    def test_a_healthy_wait_takes_the_control_lines(self):
        engine = engine_without_process()
        gen = engine._take_control(threading.Event(), 100)
        result = None
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            result = stop.value
        self.assertTrue(result)


class BuildBound(unittest.TestCase):
    """#1608: the build is bounded and says that it is alive: a wedged compiler cannot hang the console."""

    @classmethod
    def setUpClass(cls):
        cls.setup = load_setup()

    def test_a_wedged_build_is_ended_and_reported(self):
        with mock.patch.object(self.setup, "BUILD_BEAT_S", 0.2):
            with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
                started = time.monotonic()
                with self.assertRaises(SystemExit):
                    self.setup.run([sys.executable, "-c", "import time; time.sleep(60)"],
                                   timeout=1, label="the engine build")
                elapsed = time.monotonic() - started
            printed = out.getvalue()
        self.assertLess(elapsed, 30, "the build must be ended at its bound, not hang")
        self.assertIn("did not finish in 1 s", printed)
        self.assertIn("still the engine build", printed)

    def test_a_healthy_build_still_runs(self):
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            result = self.setup.run([sys.executable, "-c", "print('built')"], timeout=60, label="the engine build")
        self.assertEqual(result.returncode, 0)

    def test_the_build_bound_is_overridable_by_the_environment(self):
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("STRATA_BUILD_TIMEOUT_S", None)
            self.assertEqual(load_setup().BUILD_TIMEOUT_S, 3600.0)
        with mock.patch.dict(os.environ, {"STRATA_BUILD_TIMEOUT_S": "1234"}):
            self.assertEqual(load_setup().BUILD_TIMEOUT_S, 1234.0)


if __name__ == "__main__":
    unittest.main()
