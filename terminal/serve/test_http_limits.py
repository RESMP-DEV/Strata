"""serve/test_http_limits.py - HTTP connection-limit and socket-read-timeout bounds (#1608).

Both bounds are opt-in: with the environment unset the server behaves exactly as before (the handler keeps its
STRATA_PEER_STALL_S read bound and the connection count is unbounded).

  STRATA_HTTP_TIMEOUT_S        the handler's socket read timeout (0 = off: STRATA_PEER_STALL_S, the default)
  STRATA_HTTP_MAX_CONNECTIONS  the connections served at once (0 = unbounded, the default)

The bounds are read from the environment while the module loads, so the tests import a fresh copy of
serve/server.py with the environment they want and assert about that copy.  The connections run through the real
Server over a socket pair, so no listening socket is needed.

    python -m unittest serve.test_http_limits -v
"""
from __future__ import annotations

import importlib.util
import itertools
import os
import socket
import time
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

from serve import server as serve_server

BOUND_ENV = ("STRATA_HTTP_TIMEOUT_S", "STRATA_HTTP_MAX_CONNECTIONS", "STRATA_HTTP_BACKLOG",
             "STRATA_FIFO_WAIT_S", "STRATA_CONTROL_WAIT_S")
ROOT = Path(serve_server.__file__).resolve().parents[1]
_NAMES = itertools.count()


def load_server(env: dict[str, str]) -> ModuleType:
    """A fresh copy of serve/server.py, imported with these environment variables in place."""
    path = Path(serve_server.__file__).resolve()
    spec = importlib.util.spec_from_file_location(f"serve_server_bounds_{next(_NAMES)}", path)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(os.environ, env, clear=False):
        for name in BOUND_ENV:
            if name not in env:
                os.environ.pop(name, None)
        spec.loader.exec_module(module)
    return module


def make_service(module: ModuleType):
    tok = module.ByteTokenizer()
    template = module.ChatTemplate(ROOT / "serve" / "chat_template.jinja")
    return module.Service(module.MockEngine(tok, "ok", max_context=16384), tok, template)


class _Connection:
    """One client connection over a socket pair, served by the real Server."""

    def __init__(self, server, addr=("127.0.0.1", 12345)):
        self.client, self.server_side = socket.socketpair()
        server.process_request(self.server_side, addr)

    def send(self, raw: bytes):
        self.client.sendall(raw)

    def read_until_close(self, timeout: float = 10.0) -> tuple[bytes, bool]:
        """Everything the server sent until it closed the connection, and whether it closed it."""
        out, end = b"", time.monotonic() + timeout
        self.client.settimeout(0.25)
        while time.monotonic() < end:
            try:
                piece = self.client.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                return out, True
            if not piece:
                return out, True
            out += piece
        return out, False

    def close(self):
        try:
            self.client.close()
        except OSError:
            pass


class Defaults(unittest.TestCase):
    def test_the_defaults_are_the_upstream_behaviour(self):
        module = load_server({})
        self.assertIsNone(module.HTTP_TIMEOUT_S, "0 = off: the handler keeps STRATA_PEER_STALL_S")
        self.assertEqual(module.HTTP_MAX_CONNECTIONS, 0, "0 = unbounded connections, the old behaviour")
        self.assertEqual(module.HTTP_BACKLOG, 256, "the HTTP layer's own default backlog")
        self.assertIsNone(module.FIFO_WAIT_S)
        self.assertIsNone(module.CONTROL_WAIT_S)
        self.assertEqual(module.StrataEngine.CONTROL_WAIT_S, 300.0, "the engine's own class default")
        self.assertEqual(module.make_handler(make_service(module)).timeout, module.PEER_STALL_S)

    def test_the_timeout_can_be_changed_by_the_environment(self):
        module = load_server({"STRATA_HTTP_TIMEOUT_S": "5"})
        self.assertEqual(module.HTTP_TIMEOUT_S, 5.0)
        self.assertEqual(module.make_handler(make_service(module)).timeout, 5.0)

    def test_the_timeout_can_be_turned_off_by_the_environment(self):
        module = load_server({"STRATA_HTTP_TIMEOUT_S": "0"})
        self.assertIsNone(module.HTTP_TIMEOUT_S)
        self.assertEqual(module.make_handler(make_service(module)).timeout, module.PEER_STALL_S)

    def test_the_connection_cap_and_backlog_are_read_from_the_environment(self):
        module = load_server({"STRATA_HTTP_MAX_CONNECTIONS": "2", "STRATA_HTTP_BACKLOG": "64"})
        self.assertEqual(module.HTTP_MAX_CONNECTIONS, 2)
        self.assertEqual(module.HTTP_BACKLOG, 64)
        self.assertEqual(module.Server.max_connections, 2)

    def test_fifo_and_control_waits_can_be_overridden(self):
        module = load_server({"STRATA_FIFO_WAIT_S": "0.2", "STRATA_CONTROL_WAIT_S": "7"})
        self.assertEqual(module.FIFO_WAIT_S, 0.2)
        self.assertEqual(module.CONTROL_WAIT_S, 7.0)
        self.assertEqual(module.StrataEngine.CONTROL_WAIT_S, 7.0)


class SocketReadTimeout(unittest.TestCase):
    def test_a_client_that_says_nothing_is_disconnected_after_the_timeout(self):
        module = load_server({"STRATA_HTTP_TIMEOUT_S": "0.5"})
        server = module.Server(("127.0.0.1", 0), module.make_handler(make_service(module)),
                               bind_and_activate=False)
        self.addCleanup(server.server_close)
        connection = _Connection(server)
        self.addCleanup(connection.close)

        started = time.monotonic()
        answer, closed = connection.read_until_close(10.0)
        elapsed = time.monotonic() - started

        self.assertTrue(closed, "the server must close a connection that says nothing")
        self.assertEqual(answer, b"", "a timed out connection is closed, not answered")
        self.assertGreaterEqual(elapsed, 0.4, "the connection must wait for the timeout, not be dropped at once")
        self.assertLess(elapsed, 5.0, "the timeout must end the connection")


class ConnectionLimit(unittest.TestCase):
    def test_a_connection_above_the_cap_is_closed_at_once(self):
        module = load_server({"STRATA_HTTP_MAX_CONNECTIONS": "1", "STRATA_HTTP_TIMEOUT_S": "30"})
        server = module.Server(("127.0.0.1", 0), module.make_handler(make_service(module)),
                               bind_and_activate=False)
        self.addCleanup(server.server_close)
        first = _Connection(server)
        self.addCleanup(first.close)
        first.send(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n")   # headers never finish: it holds the cap

        started = time.monotonic()
        refused = _Connection(server)
        self.addCleanup(refused.close)
        answer, closed = refused.read_until_close(10.0)
        elapsed = time.monotonic() - started
        self.assertTrue(closed, "a connection above the cap is refused, not queued")
        self.assertEqual(answer, b"")
        self.assertLess(elapsed, 2.0, "the refusal is at once")

    def test_without_a_cap_the_second_connection_is_served(self):
        module = load_server({"STRATA_HTTP_TIMEOUT_S": "0.5"})
        server = module.Server(("127.0.0.1", 0), module.make_handler(make_service(module)),
                               bind_and_activate=False)
        self.addCleanup(server.server_close)
        first = _Connection(server)
        self.addCleanup(first.close)
        second = _Connection(server)
        self.addCleanup(second.close)
        # both silent connections end by the read timeout, not by a refusal: neither is closed before it
        a, closed_a = first.read_until_close(10.0)
        b, closed_b = second.read_until_close(10.0)
        self.assertTrue(closed_a and closed_b)
        self.assertEqual((a, b), (b"", b""))


if __name__ == "__main__":
    unittest.main()
