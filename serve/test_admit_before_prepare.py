"""The queue slot is taken before the prompt work: one request, one slot, on every text route.

The bound comes from STRATA_MAX_QUEUE_DEPTH alone: the server module is loaded with that
variable set, so the test never patches a constant, and the module the rest of the suite
uses keeps its own setting.

Each of the three text routes (OpenAI chat, /v1/responses, Anthropic) is asked in both modes:
  - with the queue at its bound the answer is a 429 with a Retry-After and a body of type
    queue_full, and prepare never runs: the prompt work must not happen for a request that
    is going to be refused;
  - with room in the queue prepare runs exactly once and the answer is the one the route
    always gave.

The queue depth must be back where it was after every way out: the answer, the refusal, a
client that went away and a failure in prepare.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from types import ModuleType

from serve.frontend import ChatTemplate

ROOT = Path(__file__).resolve().parents[1]
SERVER_PY = Path(__file__).resolve().parent / "server.py"
ANSWER = "the answer"
MOCK_SAYS = "</think>\n\n" + ANSWER


def load_server(bound: int) -> ModuleType:
    """The server module with STRATA_MAX_QUEUE_DEPTH set to `bound`.

    A second copy of the module, so the bound of that copy comes from the environment alone
    and the module the rest of the suite uses is left exactly as it was.
    """
    os.environ["STRATA_MAX_QUEUE_DEPTH"] = str(bound)
    try:
        spec = importlib.util.spec_from_file_location(f"serve_server_bound_{bound}", SERVER_PY)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        os.environ.pop("STRATA_MAX_QUEUE_DEPTH", None)


class _Server:
    """What the handler needs of the server it belongs to."""

    server_address = ("127.0.0.1", 0)


class _Request:
    """One HTTP request through the real handler over a socket pair (no listening socket)."""

    def __init__(self, server: ModuleType, svc, raw: bytes):
        self.client, server_side = socket.socketpair()
        self.errors: list[BaseException] = []
        self.done = threading.Event()
        handler = server.make_handler(svc)
        self.client.sendall(raw)

        def run():
            try:
                handler(server_side, ("127.0.0.1", 12345), _Server())
            except BaseException as e:  # the handler's own failure is the test's business
                self.errors.append(e)
            finally:
                self.done.set()
                with contextlib.suppress(OSError):
                    server_side.close()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def _recv(self) -> bytes | None:
        """What came in: b"" at the end of the connection, None while it is quiet."""
        try:
            return self.client.recv(65536)
        except TimeoutError:
            return None
        except OSError:
            return b""

    def read(self, timeout: float = 30.0) -> bytes:
        """The whole answer: the headers and the body the Content-Length names."""
        out, end = b"", time.monotonic() + timeout
        self.client.settimeout(0.5)
        while b"\r\n\r\n" not in out and time.monotonic() < end:
            piece = self._recv()
            if piece is None:
                continue
            if not piece:
                break
            out += piece
        head, _, rest = out.partition(b"\r\n\r\n")
        length = None
        for line in head.split(b"\r\n")[1:]:
            name, _, value = line.partition(b":")
            if name.strip().lower() == b"content-length":
                length = int(value.strip())
        while length is None or len(rest) < length:
            if time.monotonic() >= end:
                break
            piece = self._recv()
            if piece is None:
                continue
            if not piece:
                break
            rest += piece
        return head + b"\r\n\r\n" + rest

    def close(self):
        with contextlib.suppress(OSError):
            self.client.close()


def request_bytes(body: dict, path: str) -> bytes:
    raw = json.dumps(body).encode()
    head = (
        f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(raw)}\r\n\r\n"
    ).encode()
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


def body_of(response: bytes) -> dict:
    """The JSON body of a raw HTTP answer."""
    return json.loads(response.split(b"\r\n\r\n", 1)[1])


def answer_of(route: str, body: dict) -> str:
    """The text the route answered with."""
    if route == "openai":
        return body["choices"][0]["message"]["content"] or ""
    if route == "anthropic":
        return "".join(
            part.get("text", "") for part in body["content"] if part.get("type") == "text"
        )
    return "".join(
        part.get("text", "")
        for item in body["output"]
        if item.get("type") == "message"
        for part in item.get("content", [])
    )


class Load:
    """The service's load, counted and observed."""

    def __init__(self, svc):
        self.calls = 0
        self.queue_states: list[dict | None] = []
        self.admit_calls_inside = 0
        self.depths_after: list[int] = []
        self._svc = svc
        self._original = svc.load
        svc.load = self

    def reset(self) -> None:
        """A clean slate for the next request."""
        self.calls = 0
        self.queue_states.clear()
        self.admit_calls_inside = 0
        self.depths_after.clear()

    def __call__(self, *args, **kwargs):
        self.calls += 1
        qs = kwargs.get("queue_state", args[0] if args else None)
        self.queue_states.append(qs)
        orig_admit = self._svc._queue_admit
        counted = [0]

        def tracked_admit():
            counted[0] += 1
            return orig_admit()

        self._svc._queue_admit = tracked_admit
        try:
            return self._original(*args, **kwargs)
        finally:
            self._svc._queue_admit = orig_admit
            self.admit_calls_inside += counted[0]
            self.depths_after.append(self._svc.status["queued"])


class Prepare:
    """The service's prepare, counted: it can hold the request and it can fail."""

    def __init__(self, svc):
        self.calls = 0
        self.hold: threading.Event | None = None
        self.error: BaseException | None = None
        self.last_cancel: threading.Event | None = None
        self._original = svc.prepare
        svc.prepare = self

    def reset(self) -> None:
        """A clean slate for the next request."""
        self.calls = 0
        self.hold = None
        self.error = None
        self.last_cancel = None

    def __call__(self, *args, **kwargs):
        self.calls += 1
        self.last_cancel = kwargs.get("cancel")
        if self.hold is not None:
            self.hold.wait(30)
        if self.error is not None:
            raise self.error
        return self._original(*args, **kwargs)


ROUTES = (
    # name, path, the request body, what ends the stream
    (
        "openai",
        "/v1/chat/completions",
        {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        b"data: [DONE]",
    ),
    ("responses", "/v1/responses", {"model": "m", "input": "hi"}, b"event: response.completed"),
    (
        "anthropic",
        "/v1/messages",
        {"model": "m", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]},
        b"event: message_stop",
    ),
)


class AdmitBeforePrepare(unittest.TestCase):
    """One request takes exactly one queue slot, and it takes it before the prompt work."""

    BOUND = 1

    @classmethod
    def setUpClass(cls):
        cls.server = load_server(cls.BOUND)
        cls.template = ChatTemplate(ROOT / "serve" / "chat_template.jinja")

    def setUp(self):
        tok = self.server.ByteTokenizer()
        engine = self.server.MockEngine(tok, MOCK_SAYS, max_context=16384)
        self.svc = self.server.Service(engine, tok, self.template)
        self.load = Load(self.svc)
        self.prepare = Prepare(self.svc)

    def _unloaded_engine(self, on_restart=None):
        """A MockEngine that starts unloaded so Service.load() takes the load path."""
        tok = self.svc.tok
        base_cls = self.server.MockEngine

        class UnloadedMockEngine(base_cls):
            def __init__(self):
                super().__init__(tok, MOCK_SAYS, max_context=16384)
                self.up = False
                self.unloaded = True
                self.restarts = 0

            def alive(self) -> bool:
                return self.up

            def restart(self) -> None:
                self.restarts += 1
                if on_restart is not None:
                    on_restart()
                self.up = True
                self.unloaded = False

        return UnloadedMockEngine()

    def post(self, route: str, stream: bool) -> _Request:
        path = next(r[1] for r in ROUTES if r[0] == route)
        body = {**next(r[2] for r in ROUTES if r[0] == route), "stream": stream}
        request = _Request(self.server, self.svc, request_bytes(body, path))
        self.addCleanup(request.close)
        return request

    def wait_for(self, predicate, timeout: float = 30.0) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return
            time.sleep(0.05)
        self.fail("the server never got there")

    def test_a_full_queue_refuses_every_route_in_both_modes_without_preparing(self):
        for route, _, _, _ in ROUTES:
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    self.load.reset()
                    self.prepare.reset()
                    self.svc.status["queued"] = self.BOUND  # the queue is at its bound
                    request = self.post(route, stream)
                    response = request.read()
                    self.assertTrue(request.done.wait(30), "the request must end")
                    status, headers = status_and_headers(response)
                    self.assertEqual(status, 429)
                    self.assertGreater(int(headers["retry-after"]), 0)
                    err = body_of(response)["error"]
                    if route == "responses":
                        self.assertEqual(err["type"], "server_error")
                        self.assertEqual(err["code"], "queue_full")
                    else:
                        self.assertEqual(err["type"], "queue_full")
                    self.assertEqual(
                        self.load.calls, 0, "a refused request must not start or wait for load"
                    )
                    self.assertEqual(
                        self.prepare.calls, 0, "a refused request must not do the prompt work"
                    )
                    self.assertEqual(
                        self.svc.status["queued"],
                        self.BOUND,
                        "a refused request must not take a queue slot",
                    )

    def _assert_room_load_and_depth(self, route: str, stream: bool) -> None:
        depths_at_restart: list[int] = []
        depths_at_prepare: list[int] = []
        self.svc = self.server.Service(
            self._unloaded_engine(
                on_restart=lambda: depths_at_restart.append(self.svc.status["queued"])
            ),
            self.server.ByteTokenizer(),
            self.template,
        )
        self.load = Load(self.svc)
        orig_prepare = self.svc.prepare

        def tracked_prepare(*args, **kwargs):
            depths_at_prepare.append(self.svc.status["queued"])
            return orig_prepare(*args, **kwargs)

        self.svc.prepare = tracked_prepare
        admit_calls = [0]
        orig_admit = self.svc._queue_admit

        def counted_admit():
            admit_calls[0] += 1
            return orig_admit()

        self.svc._queue_admit = counted_admit
        request = self.post(route, stream)
        response = request.read()
        self.assertTrue(request.done.wait(30), "the request must end")
        status, _ = status_and_headers(response)
        self.assertEqual(status, 200)
        self.assertEqual(self.load.calls, 1)
        self.assertIsNotNone(self.load.queue_states[0])
        self.assertEqual(self.load.admit_calls_inside, 0)
        self.assertEqual(admit_calls[0], 1)
        self.assertEqual(depths_at_restart, [1])
        self.assertEqual(self.load.depths_after, [1])
        self.assertEqual(depths_at_prepare, [1])
        self.assertEqual(self.svc.status["queued"], 0)

    def test_with_room_load_uses_the_handlers_slot_and_admits_nothing_itself(self):
        for route, _, _, _ in ROUTES:
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    self._assert_room_load_and_depth(route, stream)

    def test_with_room_depth_returns_to_nonzero_start_after_request(self):
        server2 = load_server(2)
        tok = server2.ByteTokenizer()

        def run_one(path: str, body: dict, stream: bool) -> None:
            depths_during_load: list[int] = []

            class Unloaded(server2.MockEngine):
                def __init__(self):
                    super().__init__(tok, MOCK_SAYS, max_context=16384)
                    self.up = False
                    self.unloaded = True

                def alive(self) -> bool:
                    return self.up

                def restart(self) -> None:
                    depths_during_load.append(svc.status["queued"])
                    self.up = True
                    self.unloaded = False

            svc = server2.Service(Unloaded(), tok, self.template)
            svc.status["queued"] = 1
            request = _Request(server2, svc, request_bytes({**body, "stream": stream}, path))
            self.addCleanup(request.close)
            response = request.read()
            self.assertTrue(request.done.wait(30), "the request must end")
            self.assertEqual(status_and_headers(response)[0], 200)
            self.assertEqual(depths_during_load, [2])
            self.assertEqual(svc.status["queued"], 1)

        for route, path, body, _ in ROUTES:
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    run_one(path, body, stream)

    def test_a_failure_in_load_gives_the_slot_back(self):
        gpu_busy = self.server.GpuBusy

        def fail_restart():
            raise gpu_busy("gpu busy", retry_after=5)

        for route, _, _, _ in ROUTES:
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    self.svc = self.server.Service(
                        self._unloaded_engine(on_restart=fail_restart),
                        self.server.ByteTokenizer(),
                        self.template,
                    )
                    request = self.post(route, stream)
                    response = request.read()
                    self.assertTrue(request.done.wait(30), "the request must end")
                    self.assertEqual(status_and_headers(response)[0], 503)
                    self.assertEqual(self.svc.status["queued"], 0)

    def test_post_load_with_no_caller_slot_still_admits_and_releases(self):
        depths_at_restart: list[int] = []
        self.svc = self.server.Service(
            self._unloaded_engine(
                on_restart=lambda: depths_at_restart.append(self.svc.status["queued"])
            ),
            self.server.ByteTokenizer(),
            self.template,
        )
        self.load = Load(self.svc)
        self.svc.fifo.acquire()
        try:
            raw = (
                b"POST /load HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
            )
            request = _Request(self.server, self.svc, raw)
            self.addCleanup(request.close)
            self.wait_for(lambda: self.svc.status["queued"] == 1)
            self.assertEqual(self.load.calls, 1)
            self.assertIsNone(self.load.queue_states[0])
        finally:
            self.svc.fifo.release()
        response = request.read()
        self.assertTrue(request.done.wait(30), "the request must end")
        self.assertEqual(status_and_headers(response)[0], 200)
        self.assertEqual(body_of(response)["status"], "loaded")
        self.assertEqual(self.load.admit_calls_inside, 1)
        self.assertEqual(depths_at_restart, [0])
        self.assertEqual(self.svc.status["queued"], 0)

        # At a full bound, svc.load() with no caller slot still refuses via QueueFull.
        self.svc.engine.up = False
        self.svc.status["queued"] = self.BOUND
        with self.assertRaises(self.server.QueueFull):
            self.svc.load()
        self.assertEqual(self.svc.status["queued"], self.BOUND)

    def test_with_room_every_route_prepares_once_and_answers(self):
        for route, _, _, end_of_stream in ROUTES:
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    self.prepare.reset()
                    request = self.post(route, stream)
                    response = request.read()
                    self.assertTrue(request.done.wait(30), "the request must end")
                    status, headers = status_and_headers(response)
                    self.assertEqual(status, 200)
                    self.assertEqual(self.prepare.calls, 1, "the prompt work runs exactly once")
                    if stream:
                        self.assertEqual(headers.get("content-type"), "text/event-stream")
                        self.assertIn(end_of_stream, response)
                    else:
                        self.assertIn("application/json", headers.get("content-type", ""))
                        self.assertEqual(answer_of(route, body_of(response)), ANSWER)
                    self.assertEqual(
                        self.svc.status["queued"], 0, "the slot is given back after the answer"
                    )

    def test_the_depth_is_back_after_a_failure_in_prepare(self):
        for route, _, _, _ in ROUTES:
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    self.prepare.reset()
                    self.prepare.error = RuntimeError("prepare failed")
                    request = self.post(route, stream)
                    self.assertTrue(request.done.wait(30), "the request must end")
                    request.read()
                    self.assertEqual(self.prepare.calls, 1)
                    self.assertEqual(
                        self.svc.status["queued"], 0, "a failure in prepare gives the slot back"
                    )

    def test_the_depth_is_back_after_the_client_goes_away(self):
        for route, _, _, _ in ROUTES:
            for stream in (False, True):
                with self.subTest(route=route, stream=stream):
                    self.prepare.reset()
                    self.prepare.hold = threading.Event()
                    request = self.post(route, stream)
                    self.wait_for(lambda: self.prepare.calls == 1)
                    request.close()  # the client hangs up while prepare runs
                    self.wait_for(
                        lambda: (
                            self.prepare.last_cancel is not None
                            and self.prepare.last_cancel.is_set()
                        )
                    )
                    self.prepare.hold.set()  # and prepare goes on
                    self.assertTrue(request.done.wait(30), "the request must end")
                    self.assertEqual(
                        self.svc.status["queued"], 0, "a client that went away gives the slot back"
                    )

    def _run_mcp_round2_at_full_queue(self, *, drain: bool) -> tuple[bytes, object]:
        tok = self.server.ByteTokenizer()
        scripts = [
            "</think>\n\n<tool_call>\n<function=srv__echo>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>",
            MOCK_SAYS,
        ]
        eng = self.server.MockEngine(tok, scripts, max_context=16384)
        svc = self.server.Service(eng, tok, self.template)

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
                # Another request now occupies the single queue slot before round 2 starts.
                svc.status["queued"] = self.bound
                if drain:
                    svc.begin_drain()
                return {"ok": True, "text": "tool-ok", "chars": 7, "truncated": False, "ms": 1}

        hub = _FakeHub()
        hub.bound = self.BOUND
        svc.mcp = hub
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "strata_mcp": True,
            "max_tokens": 256,
        }
        request = _Request(self.server, svc, request_bytes(body, "/v1/chat/completions"))
        self.addCleanup(request.close)
        response = request.read()
        self.assertTrue(request.done.wait(30), "the request must end")
        self.assertEqual(request.errors, [])
        return response, svc

    def test_mcp_round2_at_full_queue_is_refused_when_not_draining(self):
        response, svc = self._run_mcp_round2_at_full_queue(drain=False)
        self.assertIn(b'"type": "queue_full"', response)
        self.assertIn(b"data: [DONE]", response)
        self.assertNotIn(ANSWER.encode(), response)
        self.assertEqual(svc.totals["refused"], 1)
        self.assertEqual(svc.status["queued"], self.BOUND)
        self.assertEqual(svc.in_flight, 0)

    def test_mcp_round2_at_full_queue_completes_when_draining(self):
        response, svc = self._run_mcp_round2_at_full_queue(drain=True)
        self.assertNotIn(b'"type": "queue_full"', response)
        self.assertIn(b"data: [DONE]", response)
        text = "".join(
            json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
            for line in response.decode("utf-8").splitlines()
            if line.startswith("data: {")
        )
        self.assertEqual(text, ANSWER)
        self.assertEqual(svc.totals["refused"], 0)
        self.assertEqual(svc.status["queued"], self.BOUND)
        self.assertEqual(svc.in_flight, 0)


if __name__ == "__main__":
    unittest.main()
