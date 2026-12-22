"""The single turn's queue bound: a full queue refuses at once with 429 and Retry-After instead of parking a request.

Unbounded queueing was the old behaviour and stays the default (STRATA_MAX_QUEUE_DEPTH unset or 0).  The first tests
pin the bound's semantics without a socket: the admission helper is called directly on a Service whose engine is a
stub, so a full queue is a number in self.status, not a real stall.

The HTTP tests run the real handler over a socket pair, so they need no listening socket: a stream must refuse a full
queue with a 429 and a Retry-After BEFORE the first SSE byte, never a 200 whose body carries a second HTTP status
line, and the queue depth must be back where it was afterwards.
"""

import contextlib
import io
import json
import socket
import tempfile
import threading
import time
import unittest
from unittest import mock

from serve import server as serve_server
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.test_server import ByteTokenizer, MockEngine, ROOT, ANSWER


def make_service(depth_bound: int) -> tuple[serve_server.Service, mock._patch]:
    tok = ByteTokenizer()
    patcher = mock.patch.object(serve_server, "MAX_QUEUE_DEPTH", depth_bound)
    patcher.start()
    template = ChatTemplate(Path(ROOT) / "serve" / "chat_template.jinja")
    svc = serve_server.Service(MockEngine(tok, ANSWER, max_context=16384), tok, template)
    return svc, patcher


class QueueBound(unittest.TestCase):
    def setUp(self):
        self.svc, self.patcher = make_service(4)
        self.addCleanup(self.patcher.stop)

    def test_a_queue_below_the_bound_is_admitted(self):
        self.svc.status["queued"] = 3
        self.svc._queue_admit()
        self.assertEqual(self.svc.status["queued"], 4)

    def test_a_queue_at_the_bound_is_refused_with_retry_after(self):
        self.svc.status["queued"] = 4
        with self.assertRaises(serve_server.QueueFull) as caught:
            self.svc._queue_admit()
        self.assertGreater(caught.exception.retry_after, 0)
        self.assertEqual(self.svc.status["queued"], 4, "a refused request must not be counted as waiting")

    def test_the_message_names_the_depth_and_the_bound(self):
        self.svc.status["queued"] = 4
        with self.assertRaises(serve_server.QueueFull) as caught:
            self.svc._queue_admit()
        text = str(caught.exception)
        self.assertIn("4 waiting", text)
        self.assertIn("bound is 4", text)

    def test_no_bound_means_no_refusal(self):
        self.patcher.stop()
        patcher = mock.patch.object(serve_server, "MAX_QUEUE_DEPTH", 0)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.svc.status["queued"] = 10_000
        self.svc._queue_admit()
        self.assertEqual(self.svc.status["queued"], 10_001)

    def test_metrics_reports_the_queue_depth(self):
        self.svc.status["queued"] = 2
        body = self.svc.metrics()
        self.assertEqual(body["live"]["queued"], 2)

    def test_a_refused_admission_is_counted_and_shown_in_the_metrics(self):
        self.svc.status["queued"] = 4
        with self.assertRaises(serve_server.QueueFull):
            self.svc._queue_admit()
        self.assertEqual(self.svc.totals["refused"], 1)
        totals = self.svc.metrics()["totals"]
        self.assertEqual(totals["refused"], 1, "the JSON metrics carry the refusals")
        self.assertEqual(totals["requests"], 0, "a refused request never reached the turn")

    def test_the_refusal_is_logged_once_per_burst(self):
        self.svc.status["queued"] = 4
        with contextlib.redirect_stdout(io.StringIO()) as out:
            for _ in range(3):
                with self.assertRaises(serve_server.QueueFull):
                    self.svc._queue_admit()
        lines = [l for l in out.getvalue().splitlines() if "the queue is full" in l]
        self.assertEqual(len(lines), 1, "one line per burst, not one per refused request")
        self.assertIn("4 waiting", lines[0])
        self.assertIn("the bound is 4", lines[0])
        self.svc._last_refusal_log = time.time() - serve_server.QUEUE_REFUSAL_LOG_INTERVAL_S - 1
        with contextlib.redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(serve_server.QueueFull):
                self.svc._queue_admit()
        lines = [l for l in out.getvalue().splitlines() if "the queue is full" in l]
        self.assertEqual(len(lines), 1, "the next burst is said again")
        self.assertEqual(self.svc.totals["refused"], 4, "every refusal is counted, whatever the log says")


class _Server:
    """What the handler needs of the server it belongs to."""

    server_address = ("127.0.0.1", 0)


class _Request:
    """One HTTP request through the real handler over a socket pair (no listening socket).

    The handler is the real one, so the answer is the real one: a status line, the real headers and the real body.
    """

    def __init__(self, svc, raw: bytes):
        self.client, server_side = socket.socketpair()
        self.errors: list[BaseException] = []
        self.done = threading.Event()
        handler = serve_server.make_handler(svc)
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


def request_bytes(body: dict, path: str = "/v1/chat/completions") -> bytes:
    raw = json.dumps(body).encode()
    head = (f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\n\r\n").encode()
    return head + raw


def status_and_headers(response: bytes) -> tuple[int, dict[str, str]]:
    """The status code and the headers of a raw HTTP answer."""
    head = response.split(b"\r\n\r\n", 1)[0].decode("latin-1")
    lines = head.split("\r\n")
    status = int(lines[0].split(" ")[1])
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()
    return status, headers


STREAM = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True}


class QueueBoundOverHttp(unittest.TestCase):
    """A stream refuses a full queue with a 429 and a Retry-After before the first SSE byte.

    The engine's turn is held by the test, so the first request waits in the queue and the second one is refused.
    """

    def setUp(self):
        tok = ByteTokenizer()
        self.patcher = mock.patch.object(serve_server, "MAX_QUEUE_DEPTH", 1)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        template = ChatTemplate(Path(ROOT) / "serve" / "chat_template.jinja")
        self.svc = serve_server.Service(MockEngine(tok, "ok", max_context=16384), tok, template)
        self.holds_turn = False

    def hold_turn(self):
        """Keep the engine's turn, so the next request waits in the queue."""
        self.svc.fifo.acquire()
        self.holds_turn = True
        self.addCleanup(self.free_turn)

    def free_turn(self):
        """Give the engine's turn back (once: the test may give it back earlier)."""
        if self.holds_turn:
            self.holds_turn = False
            try:
                self.svc.fifo.release()
            except RuntimeError:
                pass

    def wait_for_depth(self, depth: int, timeout: float = 30.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.svc.status.get("queued") == depth:
                return
            time.sleep(0.05)
        self.fail(f"the queue depth never reached {depth} (it is {self.svc.status.get('queued')})")

    def test_a_stream_at_the_bound_is_refused_with_retry_after(self):
        self.hold_turn()
        waiting = _Request(self.svc, request_bytes(STREAM))
        self.addCleanup(waiting.close)
        self.wait_for_depth(1)
        refused = _Request(self.svc, request_bytes(STREAM))
        self.addCleanup(refused.close)
        response = refused.read()
        self.assertEqual(refused.errors, [])
        status, headers = status_and_headers(response)
        self.assertEqual(status, 429)
        self.assertIn("retry-after", headers)
        self.assertGreater(int(headers["retry-after"]), 0)
        self.assertNotIn(b"text/event-stream", response, "no SSE byte may be written before the refusal")
        self.assertNotIn(b"data: ", response)
        self.assertIn(b"queue_full", response)

    def test_a_stream_below_the_bound_is_accepted(self):
        request = _Request(self.svc, request_bytes(STREAM))
        self.addCleanup(request.close)
        response = request.read()
        self.assertEqual(request.errors, [])
        status, headers = status_and_headers(response)
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("content-type"), "text/event-stream")
        self.assertIn(b"data: ", response)
        self.assertIn(b"data: [DONE]", response)

    def test_the_queue_depth_returns_to_zero_after_a_refused_stream(self):
        self.hold_turn()
        waiting = _Request(self.svc, request_bytes(STREAM))
        self.addCleanup(waiting.close)
        self.wait_for_depth(1)
        refused = _Request(self.svc, request_bytes(STREAM))
        self.addCleanup(refused.close)
        self.assertEqual(status_and_headers(refused.read())[0], 429)
        self.assertEqual(self.svc.status["queued"], 1, "the refused stream must not take a queue slot")
        self.free_turn()                                # the waiting request gets the turn and ends
        self.assertTrue(waiting.done.wait(60), "the waiting request must end")
        waiting.read()
        self.assertEqual(self.svc.status["queued"], 0, "the queue depth must be back to zero")

    def test_the_queue_depth_returns_to_zero_after_a_normal_stream(self):
        request = _Request(self.svc, request_bytes(STREAM))
        self.addCleanup(request.close)
        self.assertEqual(status_and_headers(request.read())[0], 200)
        self.assertEqual(self.svc.status["queued"], 0, "the queue depth must be back to zero")

    def test_the_slots_route_refuses_with_retry_after(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.svc.slot_save_path = tmp
            self.svc.engine.session_file = lambda action, path: {"tokens": 0, "bytes": 0, "ms": 0}
            self.svc.status["queued"] = 1                # the queue is at its bound
            request = _Request(self.svc, request_bytes({"filename": "s.bin"}, "/slots/0?action=save"))
            self.addCleanup(request.close)
            response = request.read()
        self.assertEqual(request.errors, [])
        status, headers = status_and_headers(response)
        self.assertEqual(status, 429)
        self.assertIn("retry-after", headers)
        self.assertGreater(int(headers["retry-after"]), 0)


if __name__ == "__main__":
    unittest.main()
