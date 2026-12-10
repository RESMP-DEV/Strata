"""The single turn's queue bound: a full queue refuses at once with 429 and Retry-After instead of parking a request.

Unbounded queueing was the old behaviour and stays the default (STRATA_MAX_QUEUE_DEPTH unset or 0).  These tests
pin the bound's semantics without a socket: the admission helper is called directly on a Service whose engine is a
stub, so a full queue is a number in self.status, not a real stall.
"""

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


if __name__ == "__main__":
    unittest.main()
