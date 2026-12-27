"""serve/test_lockup_bounds.py - the response write's idle bound (#1608).

The response phase is bounded per write, not per response: an SSE stream is idle between tokens by design, so a
total deadline would end healthy streams.  One write may wait STRATA_WRITE_IDLE_S for the client to read it; a
client that stopped reading fills the socket buffer, the write blocks and the timeout ends it - a client
disconnect, not a server error.  The bound is opt-in (0 = off, the default: STRATA_STREAM_WRITE_TIMEOUT_S already
bounds an SSE stream's writes).

    python -m unittest serve.test_lockup_bounds -v
"""
from __future__ import annotations

import socket
import threading
import time
import unittest
from unittest import mock

from serve import server as serve_server


class _SendAll:
    """The writer the handler uses (socketserver writes straight to the socket)."""

    def __init__(self, sock):
        self.sock = sock

    def write(self, data):
        self.sock.sendall(data)
        return len(data)

    def flush(self):
        pass


class WriteBound(unittest.TestCase):
    def test_the_bound_is_off_by_default(self):
        self.assertIsNone(serve_server.WRITE_IDLE_S)
        with mock.patch.dict("os.environ", {"STRATA_WRITE_IDLE_S": "0.5"}):
            import importlib.util
            from pathlib import Path
            spec = importlib.util.spec_from_file_location("serve_server_write_idle", Path(serve_server.__file__))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.assertEqual(module.WRITE_IDLE_S, 0.5)

    def test_a_write_to_a_client_that_stopped_reading_times_out(self):
        client, server_side = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(server_side.close)
        server_side.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        writer = serve_server.IdleWriter(_SendAll(server_side), server_side)
        with mock.patch.object(serve_server, "WRITE_IDLE_S", 0.5):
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
        writer = serve_server.IdleWriter(_SendAll(server_side), server_side)
        with mock.patch.object(serve_server, "WRITE_IDLE_S", 0.5):
            for _ in range(20):
                writer.write(b"x" * 4096)
            time.sleep(1.5)                     # an SSE stream is idle between tokens: no write, no timer
            writer.write(b"x" * 4096)           # ... and the next write still goes through

    def test_the_wrapper_passes_the_other_writer_methods_through(self):
        client, server_side = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(server_side.close)
        inner = _SendAll(server_side)
        writer = serve_server.IdleWriter(inner, server_side)
        self.assertIs(writer.sock, inner.sock)


if __name__ == "__main__":
    unittest.main()
