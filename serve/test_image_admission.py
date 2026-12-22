"""Image generation jobs obey STRATA_MAX_QUEUE_DEPTH and hold one queue slot.

The bound comes from STRATA_MAX_QUEUE_DEPTH alone: the server module is loaded with that
variable set, so the test never patches MAX_QUEUE_DEPTH.

An image job at a full bound is refused with HTTP 429, a Retry-After header and a body of
type queue_full, without starting sd-cli.  With room, the job takes one queue slot while
waiting for the GPU turn, runs once, and returns the queue depth to where it started after
completion, refusal, cancellation and failure.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

from serve import images as images_api
from serve.frontend import ChatTemplate

ROOT = Path(__file__).resolve().parents[1]
SERVER_PY = Path(__file__).resolve().parent / "server.py"
FAKE = ROOT / "serve" / "fixtures" / "fake_sd_cli.py"
REAL_ARGS = images_api.sd_cli_args


def fake_args(cfg: dict, job: dict, out: str) -> list[str]:
    """Run the stand-in sd-cli script through the current Python interpreter."""
    return [sys.executable, str(FAKE), *REAL_ARGS(cfg, job, out)[1:]]


def load_server(bound: int) -> ModuleType:
    """Load serve/server.py with STRATA_MAX_QUEUE_DEPTH set to `bound`."""
    os.environ["STRATA_MAX_QUEUE_DEPTH"] = str(bound)
    try:
        spec = importlib.util.spec_from_file_location(f"serve_server_img_bound_{bound}", SERVER_PY)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        os.environ.pop("STRATA_MAX_QUEUE_DEPTH", None)


def image_cfg(directory: Path, **extra) -> dict:
    files = {}
    for key in ("diffusion_model", "vae", "llm"):
        path = directory / f"{key}.bin"
        path.write_bytes(b"x" * 1024)
        files[key] = str(path)
    return {
        "exe": str(FAKE),
        "backend": "vulkan",
        "quant": "Q8_0",
        "args": ["--diffusion-fa"],
        "out_dir": str(directory / "out"),
        **files,
        **extra,
    }


class _Server:
    server_address = ("127.0.0.1", 0)


class _Request:
    """One HTTP request through the real handler over a socket pair."""

    def __init__(self, server: ModuleType, svc, raw: bytes):
        self.client, server_side = socket.socketpair()
        self.errors: list[BaseException] = []
        self.done = threading.Event()
        handler = server.make_handler(svc)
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

    def _recv(self) -> bytes | None:
        try:
            return self.client.recv(65536)
        except TimeoutError:
            return None
        except OSError:
            return b""

    def read(self, timeout: float = 30.0) -> bytes:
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

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.client.close()


def request_bytes(body: dict, path: str = "/v1/images/generations") -> bytes:
    raw = json.dumps(body).encode()
    head = (
        f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(raw)}\r\n\r\n"
    ).encode()
    return head + raw


def status_and_headers(response: bytes) -> tuple[int, dict[str, str]]:
    head = response.split(b"\r\n\r\n", 1)[0].decode("latin-1")
    lines = head.split("\r\n")
    status = int(lines[0].split(" ")[1])
    headers: dict[str, str] = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()
    return status, headers


def body_of(response: bytes) -> dict:
    return json.loads(response.split(b"\r\n\r\n", 1)[1])


@mock.patch.object(images_api, "sd_cli_args", fake_args)
class ImageAdmission(unittest.TestCase):
    """Image requests obey STRATA_MAX_QUEUE_DEPTH and give their slot back once."""

    BOUND = 1

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = load_server(cls.BOUND)
        cls.template = ChatTemplate(ROOT / "serve" / "chat_template.jinja")

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tok = self.server.ByteTokenizer()
        engine = self.server.MockEngine(tok, "</think>\n\nok", max_context=16384)
        self.svc = self.server.Service(engine, tok, self.template)
        self.svc.images = images_api.ImageGen(image_cfg(Path(self.tmp.name)))
        self.run_calls = 0
        orig_run = self.svc.images.run

        def counted_run(job: dict, cancel: threading.Event | None = None):
            self.run_calls += 1
            return orig_run(job, cancel)

        self.svc.images.run = counted_run

    def post_image(self, prompt: str = "a red fox") -> _Request:
        request = _Request(self.server, self.svc, request_bytes({"prompt": prompt}))
        self.addCleanup(request.close)
        return request

    def wait_for(self, predicate, timeout: float = 30.0) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return
            time.sleep(0.05)
        self.fail("the server never reached the expected state")

    def test_a_full_queue_refuses_image_job_with_retry_after_and_does_not_start(self) -> None:
        self.svc.status["queued"] = self.BOUND
        request = self.post_image()
        response = request.read()
        self.assertTrue(request.done.wait(30), "the request must end")
        self.assertEqual(request.errors, [])
        status, headers = status_and_headers(response)
        self.assertEqual(status, 429)
        self.assertGreater(int(headers["retry-after"]), 0)
        self.assertEqual(body_of(response)["error"]["type"], "queue_full")
        self.assertEqual(self.run_calls, 0, "a refused image job must not start")
        self.assertEqual(self.svc.status["queued"], self.BOUND)
        self.assertEqual(self.svc.totals["refused"], 1)

    def test_with_room_image_job_counts_one_and_returns_depth_after_success_and_refusal(
        self,
    ) -> None:
        self.svc.fifo.acquire()
        released = False
        try:
            waiting = self.post_image("first")
            self.wait_for(lambda: self.svc.status["queued"] == 1)
            self.assertEqual(self.run_calls, 0)

            refused = self.post_image("second")
            refused_resp = refused.read()
            self.assertTrue(refused.done.wait(30))
            status, headers = status_and_headers(refused_resp)
            self.assertEqual(status, 429)
            self.assertGreater(int(headers["retry-after"]), 0)
            self.assertEqual(body_of(refused_resp)["error"]["type"], "queue_full")
            self.assertEqual(self.run_calls, 0)
            self.assertEqual(self.svc.status["queued"], 1)

            self.svc.fifo.release()
            released = True
            ok_resp = waiting.read()
            self.assertTrue(waiting.done.wait(30))
            self.assertEqual(waiting.errors, [])
            self.assertEqual(status_and_headers(ok_resp)[0], 200)
            self.assertEqual(self.run_calls, 1)
            self.assertEqual(self.svc.status["queued"], 0)
        finally:
            if not released:
                self.svc.fifo.release()

    def test_depth_returns_to_nonzero_start_after_image_job(self) -> None:
        server2 = load_server(2)
        tok = server2.ByteTokenizer()
        svc = server2.Service(
            server2.MockEngine(tok, "</think>\n\nok", max_context=16384), tok, self.template
        )
        svc.images = images_api.ImageGen(image_cfg(Path(self.tmp.name)))
        svc.status["queued"] = 1
        svc.fifo.acquire()
        released = False
        try:
            req = _Request(server2, svc, request_bytes({"prompt": "a hill"}))
            self.addCleanup(req.close)
            self.wait_for(lambda: svc.status["queued"] == 2)
            svc.fifo.release()
            released = True
            resp = req.read()
            self.assertTrue(req.done.wait(30))
            self.assertEqual(status_and_headers(resp)[0], 200)
            self.assertEqual(svc.status["queued"], 1)
        finally:
            if not released:
                svc.fifo.release()

    def test_depth_returns_to_start_after_job_failure_and_exception(self) -> None:
        with mock.patch.dict(os.environ, {"FAKE_SD_FAIL": "1"}):
            request = self.post_image()
            response = request.read()
            self.assertTrue(request.done.wait(30))
        self.assertEqual(status_and_headers(response)[0], 500)
        self.assertEqual(self.run_calls, 1)
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertFalse(self.svc.status["busy"])
        self.assertFalse(self.svc.fifo.locked())

        with (
            self.assertRaises(RuntimeError),
            images_api.gpu_turn(self.svc, self.svc.images, {"width": 512, "height": 512}),
        ):
            raise RuntimeError("boom")
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertFalse(self.svc.status["busy"])
        self.assertFalse(self.svc.fifo.locked())

    def test_depth_returns_to_start_after_client_cancels_while_queued(self) -> None:
        self.svc.fifo.acquire()
        try:
            request = self.post_image()
            self.wait_for(lambda: self.svc.status["queued"] == 1)
            request.close()
            self.assertTrue(request.done.wait(30), "the cancelled request must end")
            self.assertEqual(self.run_calls, 0)
            self.assertEqual(self.svc.status["queued"], 0)
        finally:
            self.svc.fifo.release()

    def test_gpu_turn_translates_queue_full_directly(self) -> None:
        self.svc.status["queued"] = self.BOUND
        with (
            self.assertRaises(images_api.ImageQueueFull) as caught,
            images_api.gpu_turn(self.svc, self.svc.images, {"width": 512, "height": 512}),
        ):
            pass
        self.assertGreater(caught.exception.retry_after, 0)
        self.assertEqual(self.svc.status["queued"], self.BOUND)

    def test_gpu_turn_translates_queue_full_for_service_subclass(self) -> None:
        class SubService(self.server.Service):
            pass

        tok = self.server.ByteTokenizer()
        sub_svc = SubService(
            self.server.MockEngine(tok, "</think>\n\nok", max_context=16384), tok, self.template
        )
        sub_svc.images = self.svc.images
        sub_svc.status["queued"] = self.BOUND
        with (
            self.assertRaises(images_api.ImageQueueFull) as caught,
            images_api.gpu_turn(sub_svc, sub_svc.images, {"width": 512, "height": 512}),
        ):
            pass
        self.assertGreater(caught.exception.retry_after, 0)
        self.assertEqual(sub_svc.status["queued"], self.BOUND)

        # _client_gone also resolves ClientGone from the Service base module.
        self.assertIsInstance(images_api._client_gone(sub_svc), self.server.ClientGone)

    def test_inflight_image_job_waits_for_drain_and_new_image_job_is_refused(self) -> None:
        started = threading.Event()
        release = threading.Event()
        orig_run = self.svc.images.run

        def blocked_run(job: dict, cancel: threading.Event | None = None):
            started.set()
            release.wait(10)
            return orig_run(job, cancel)

        self.svc.images.run = blocked_run
        self.addCleanup(release.set)
        inflight = self.post_image("in-flight")
        self.assertTrue(started.wait(10))
        self.assertEqual(self.svc.in_flight, 1)

        self.svc.begin_drain()
        self.assertFalse(self.svc.wait_drain(0.15))

        refused = self.post_image("after-drain")
        refused_resp = refused.read()
        self.assertTrue(refused.done.wait(10))
        status, headers = status_and_headers(refused_resp)
        self.assertEqual(status, 503)
        self.assertNotIn("retry-after", headers)
        self.assertEqual(body_of(refused_resp)["error"]["type"], "server_error")

        release.set()
        ok_resp = inflight.read()
        self.assertTrue(inflight.done.wait(10))
        self.assertEqual(status_and_headers(ok_resp)[0], 200)
        self.assertEqual(self.run_calls, 1)
        self.assertTrue(self.svc.wait_drain(1.0))
        self.assertEqual(self.svc.in_flight, 0)


if __name__ == "__main__":
    unittest.main()
