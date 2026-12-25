"""serve/test_image_admission.py - the image route's queue admission before its prepare (#1608).

/v1/images/generations takes the same bounded inference admission as the text routes, before the job is parsed
(prepared): a full admission answers 429 at once instead of preparing a job that cannot run.

    python -m unittest serve.test_image_admission -v
"""
from __future__ import annotations

import json
import socket
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from serve import images as images_api
from serve import server as serve_server
from serve.frontend import ChatTemplate

ROOT = Path(serve_server.__file__).resolve().parents[1]


class _Server:
    server_address = ("127.0.0.1", 0)


def _request(module, svc, raw: bytes):
    class R:
        pass
    r = R()
    r.client, server_side = socket.socketpair()
    r.errors = []
    r.done = threading.Event()
    handler = module.make_handler(svc)
    r.client.sendall(raw)

    def run():
        try:
            handler(server_side, ("127.0.0.1", 12345), _Server())
        except BaseException as exc:
            r.errors.append(exc)
        finally:
            r.done.set()
            try:
                server_side.close()
            except OSError:
                pass

    threading.Thread(target=run, daemon=True).start()

    def read(timeout=10.0):
        out, end = b"", time.monotonic() + timeout
        r.client.settimeout(1.0)
        while time.monotonic() < end:
            try:
                piece = r.client.recv(65536)
            except socket.timeout:
                continue
            if not piece:
                break
            out += piece
        return out
    r.read = read
    return r


def request_bytes(body: dict) -> bytes:
    raw = json.dumps(body).encode()
    return (f"POST /v1/images/generations HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(raw)}\r\n\r\n").encode() + raw


def make_service():
    tok = serve_server.ByteTokenizer()
    template = ChatTemplate(ROOT / "serve" / "chat_template.jinja")
    return serve_server.Service(serve_server.MockEngine(tok, "ok", max_context=16384), tok, template)


class ImageAdmission(unittest.TestCase):
    def test_a_full_admission_refuses_before_the_job_is_prepared(self):
        svc = make_service()
        svc.max_queue = 0
        with svc.status_lock:
            svc.admission_reserved = 1                  # the one allowed call is taken
        with mock.patch.object(images_api, "parse_request") as prepare:
            request = _request(serve_server, svc, request_bytes({"prompt": "a red fox"}))
            raw = request.read()
        self.assertTrue(request.done.wait(5.0))
        self.assertEqual(request.errors, [])
        self.assertIn(b"429", raw.split(b"\r\n", 1)[0])
        prepare.assert_not_called()
        self.assertEqual(svc.totals.get("refused"), 1, "the refused request is counted")
        self.assertEqual(svc.admission_rejected, 1)

    def test_with_room_the_job_is_prepared_and_run(self):
        svc = make_service()
        svc.max_queue = 0
        svc.images = types.SimpleNamespace(cfg={})
        sentinel = ValueError("prepared")
        with mock.patch.object(images_api, "parse_request", side_effect=sentinel) as prepare:
            request = _request(serve_server, svc, request_bytes({"prompt": "a red fox"}))
            raw = request.read()
        self.assertTrue(request.done.wait(5.0))
        self.assertIn(b"400", raw.split(b"\r\n", 1)[0], "the prepared job's own error answers 400")
        prepare.assert_called_once()
        with svc.status_lock:
            self.assertEqual(svc.admission_reserved, 0, "the reservation is given back")


if __name__ == "__main__":
    unittest.main()
