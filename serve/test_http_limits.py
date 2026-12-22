"""HTTP connection-limit and socket-read-timeout tests.

The server had no bound on the number of connections and no bound on a socket read: a client that opened a
connection and then said nothing held a request thread for good, and a burst of clients grew the thread pool
without bound.  Two opt-in bounds close both, and both default to the old behaviour:

  STRATA_HTTP_TIMEOUT_S        the socket's read timeout (30 s by default, 0 = off): a client that connects and
                               says nothing is disconnected instead of holding the request thread.
  STRATA_HTTP_MAX_CONNECTIONS  the connections served at once (0 = unbounded, the old behaviour): a connection
                               above the cap is closed at once instead of starting another request thread.

The bounds are read from the environment while the module loads, so the tests import a fresh copy of serve/server.py
with the environment they want and assert about that copy.  The connections run through the real Server over a
socket pair, so no listening socket is needed: the server is built with bind_and_activate=False and the connections
are handed to Server.process_request the way the accept loop hands them over.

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

BOUND_ENV = ("STRATA_HTTP_TIMEOUT_S", "STRATA_HTTP_MAX_CONNECTIONS")
ROOT = Path(serve_server.__file__).resolve().parents[1]
_NAMES = itertools.count()


def load_server(env: dict[str, str]) -> ModuleType:
    """A fresh copy of serve/server.py, imported with these environment variables in place.

    The bounds are read from the environment while the module loads, so the environment has to be in place for the
    import itself.  A name that is not in `env` is removed for the import, so a bound that is not asked for is
    really unset rather than inherited from the shell.  The copy is not registered in sys.modules: the test holds
    it directly.
    """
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
    """A Service with a stub engine: the handler needs one, and no model is needed to answer a 404."""
    tok = module.ByteTokenizer()
    template = module.ChatTemplate(ROOT / "serve" / "chat_template.jinja")
    return module.Service(module.MockEngine(tok, "ok", max_context=16384), tok, template)


class _Connection:
    """One client connection over a socket pair, served by the real Server.

    The server side is handed to Server.process_request exactly as the accept loop hands over an accepted socket,
    so the handler, the request thread and the connection cap are the real ones.
    """

    def __init__(self, server, addr=("127.0.0.1", 12345)):
        self.client, self.server_side = socket.socketpair()
        server.process_request(self.server_side, addr)

    def send(self, raw: bytes):
        self.client.sendall(raw)

    def read_until_close(self, timeout: float = 10.0) -> tuple[bytes, bool]:
        """Everything the server sent until it closed the connection, and whether it closed it.

        A closed connection is the refusal and the read timeout alike: no answer, the socket closed.  A reset counts
        as closed too (the client never sees an answer either way).
        """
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


class SocketReadTimeout(unittest.TestCase):
    """The socket's read timeout: a client that connects and says nothing is disconnected, not waited for."""

    def test_the_default_timeout_is_30_seconds(self):
        module = load_server({})
        self.assertEqual(module.HTTP_TIMEOUT_S, 30.0)
        self.assertEqual(module.make_handler(make_service(module)).timeout, 30.0)

    def test_the_timeout_can_be_changed_by_the_environment(self):
        module = load_server({"STRATA_HTTP_TIMEOUT_S": "5"})
        self.assertEqual(module.HTTP_TIMEOUT_S, 5.0)
        self.assertEqual(module.make_handler(make_service(module)).timeout, 5.0)

    def test_the_timeout_can_be_turned_off_by_the_environment(self):
        module = load_server({"STRATA_HTTP_TIMEOUT_S": "0"})
        self.assertEqual(module.HTTP_TIMEOUT_S, 0.0)
        self.assertIsNone(module.make_handler(make_service(module)).timeout,
                          "0 means off: the handler waits for the client for ever, as before")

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

    def test_a_turned_off_timeout_leaves_the_connection_open(self):
        module = load_server({"STRATA_HTTP_TIMEOUT_S": "0"})
        server = module.Server(("127.0.0.1", 0), module.make_handler(make_service(module)),
                               bind_and_activate=False)
        self.addCleanup(server.server_close)
        connection = _Connection(server)
        self.addCleanup(connection.close)

        answer, closed = connection.read_until_close(1.0)

        self.assertFalse(closed, "a timeout that is off must not close the connection")
        self.assertEqual(answer, b"")


class ConnectionCap(unittest.TestCase):
    """The connection cap: a connection above the cap is closed at once, and the slot comes back."""

    def server_with(self, module: ModuleType):
        server = module.Server(("127.0.0.1", 0), module.make_handler(make_service(module)),
                               bind_and_activate=False)
        self.addCleanup(server.server_close)
        return server

    def wait_for_a_free_slot(self, server, timeout: float = 10.0):
        """The slot a connection held is free again when the request thread that served it has ended."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if server._conn_sem.acquire(blocking=False):
                server._conn_sem.release()
                return
            time.sleep(0.02)
        self.fail("the connection slot was never given back")

    def test_the_cap_is_unbounded_by_default(self):
        module = load_server({})
        self.assertEqual(module.HTTP_MAX_CONNECTIONS, 0)
        server = self.server_with(module)
        self.assertIsNone(server._conn_sem, "no cap means no counter")

    def test_the_cap_comes_from_the_environment(self):
        module = load_server({"STRATA_HTTP_MAX_CONNECTIONS": "1"})
        self.assertEqual(module.HTTP_MAX_CONNECTIONS, 1)
        server = self.server_with(module)
        self.assertIsNotNone(server._conn_sem)

    def test_a_second_connection_is_refused_while_the_first_is_open(self):
        module = load_server({"STRATA_HTTP_MAX_CONNECTIONS": "1"})
        server = self.server_with(module)

        first = _Connection(server)                  # opens and stays open: the client says nothing
        self.addCleanup(first.close)
        second = _Connection(server)
        self.addCleanup(second.close)

        answer, closed = second.read_until_close(5.0)
        self.assertTrue(closed, "a refused connection is closed at once")
        self.assertEqual(answer, b"", "a refused connection is not answered")
        self.assertFalse(answer.startswith(b"HTTP/"), "no HTTP answer may reach a refused connection")

    def test_a_connection_is_accepted_after_the_first_one_closes(self):
        module = load_server({"STRATA_HTTP_MAX_CONNECTIONS": "1"})
        server = self.server_with(module)

        first = _Connection(server)
        self.addCleanup(first.close)
        first.close()                                # the client hangs up: the request thread ends, the slot is free
        self.wait_for_a_free_slot(server)

        third = _Connection(server)
        self.addCleanup(third.close)
        third.send(b"GET /no-such-path HTTP/1.0\r\n\r\n")
        answer, closed = third.read_until_close(10.0)
        self.assertTrue(closed, "the server closes the answered connection")
        self.assertTrue(answer.startswith(b"HTTP/1.0 404"), answer)

    def test_an_unbounded_server_serves_two_connections_at_once(self):
        module = load_server({})
        server = self.server_with(module)

        first = _Connection(server)
        self.addCleanup(first.close)
        second = _Connection(server)
        self.addCleanup(second.close)
        second.send(b"GET /no-such-path HTTP/1.0\r\n\r\n")

        answer, _ = second.read_until_close(10.0)
        self.assertTrue(answer.startswith(b"HTTP/1.0 404"), answer)


if __name__ == "__main__":
    unittest.main()
