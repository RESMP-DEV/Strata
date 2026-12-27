"""serve/test_queue_bound.py - the engine's line and slot queues are bounded (#1608).

A request thread that died (its reader is gone) must not let the engine's output queues grow without limit: the
queue is bounded, the producer waits for room (backpressure), and a queue that stays full ends the engine out loud
instead of waiting for good.

    python -m unittest serve.test_queue_bound -v
"""
from __future__ import annotations

import queue
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import server as serve_server
from serve.server import StrataEngine, engine_queue, queue_put


class BoundedQueue(unittest.TestCase):
    def test_engine_queue_is_bounded_by_the_knob(self):
        q = engine_queue()
        self.assertIsInstance(q, queue.Queue)
        self.assertEqual(q.maxsize, serve_server.ENGINE_QUEUE_MAX)
        with mock.patch.object(serve_server, "ENGINE_QUEUE_MAX", 3):
            self.assertEqual(engine_queue().maxsize, 3)

    def test_a_full_queue_refuses_at_once_without_a_wait(self):
        q = queue.Queue(maxsize=1)
        self.assertTrue(queue_put(q, "line", None))
        self.assertFalse(queue_put(q, "line2", None), "no wait asked: a full queue is refused at once")
        self.assertFalse(queue_put(q, "line2", 0))

    def test_backpressure_waits_for_room(self):
        q = queue.Queue(maxsize=1)
        self.assertTrue(queue_put(q, "line", 5))
        got = []

        def drain():
            got.append(q.get())

        t = threading.Thread(target=drain, daemon=True)
        t.start()
        self.assertTrue(queue_put(q, "line2", 5), "the producer waits for the reader to take a line")
        t.join(5)
        self.assertEqual(got, ["line"])

    def test_backpressure_gives_up_when_the_reader_is_gone(self):
        q = queue.Queue(maxsize=1)
        self.assertTrue(queue_put(q, "line", None))
        started = time.monotonic()
        self.assertFalse(queue_put(q, "line2", 0.2))
        self.assertLess(time.monotonic() - started, 5.0)
        self.assertGreaterEqual(time.monotonic() - started, 0.15)


class EngineQueues(unittest.TestCase):
    def test_the_engine_builds_its_queues_with_the_bounded_factory(self):
        # the constructor's queue lines are the contract: a lazy engine returns before them, so the source is read
        import inspect
        src = inspect.getsource(StrataEngine.__init__)
        self.assertIn("self.lines: queue.Queue = engine_queue()", src)
        self.assertIn("self.slot_q = [engine_queue() for _ in range(self.batch)]", src)
        self.assertNotIn("self.lines: queue.Queue = queue.Queue()", src)

    def test_overflow_is_said_once_and_ends_the_engine(self):
        engine = StrataEngine("missing-executable", [], lazy=True)
        engine.lines = engine_queue()          # the lazy constructor returns before its queues are made
        ended = []
        engine.proc = mock.Mock()
        engine.proc.terminate.side_effect = lambda: ended.append(True)
        engine._overflow(engine.lines)
        first = engine.overflow
        engine._overflow(engine.lines)
        self.assertEqual(engine.overflow, first, "the reason is recorded once")
        self.assertIn("reader is gone", engine.overflow)
        self.assertGreaterEqual(len(ended), 1, "the engine is ended")


if __name__ == "__main__":
    unittest.main()
