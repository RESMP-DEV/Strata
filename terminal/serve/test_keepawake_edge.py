"""serve/test_keepawake_edge.py - the keep-awake hold is edge-triggered (#1608, from 3d7b80a34).

A request that starts and ends inside the daemon thread's scheduling latency moves the count 0 -> 1 -> 0 without
ever being seen by a level-triggered poller, so the machine could sleep through it.  Each edge is queued instead,
and the loop drains them in order.

    python -m unittest serve.test_keepawake_edge -v
"""
from __future__ import annotations

import threading
import time
import unittest

from serve.keepawake import ES_CONTINUOUS, ES_SYSTEM_REQUIRED, KeepAwake

ON = ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def wait_for(cond, t=3.0):
    end = time.time() + t
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, flags):
        self.calls.append(flags)
        return 0


class EdgeTriggered(unittest.TestCase):
    def test_an_unseen_request_still_produces_both_edges(self):
        rec = Recorder()
        ka = KeepAwake(rec)
        ka._start = lambda: None               # the daemon thread is not scheduled yet
        ka.acquire()                           # 0 -> 1 ...
        ka.release()                           # ... -> 0, all before any poll
        self.assertEqual(ka._pending, [True, False], "each edge is queued, not polled")
        threading.Thread(target=ka._loop, daemon=True).start()
        self.assertTrue(wait_for(lambda: rec.calls[:2] == [ON, ES_CONTINUOUS]),
                        "the queued hold is applied, then released, in order")
        ka.close()

    def test_concurrent_requests_queue_one_hold_and_one_release(self):
        rec = Recorder()
        ka = KeepAwake(rec)
        ka._start = lambda: None
        ka.acquire()
        ka.acquire()
        ka.release()
        self.assertEqual(ka._pending, [True], "a second request adds no edge: the hold is already on")
        ka.release()
        self.assertEqual(ka._pending, [True, False])
        threading.Thread(target=ka._loop, daemon=True).start()
        self.assertTrue(wait_for(lambda: rec.calls[:2] == [ON, ES_CONTINUOUS]))
        ka.close()


if __name__ == "__main__":
    unittest.main()
