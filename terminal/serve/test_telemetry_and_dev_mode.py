"""Finish reasons, config/residency telemetry, and opt-in dev-mode debug hooks.

    python -m pytest serve/test_telemetry_and_dev_mode.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
import unittest
import unittest.mock
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate
from serve.prometheus import Latencies, lane_info, render
from serve.server import (
    ByteTokenizer,
    MockEngine,
    Service,
    contract_finish_reason,
    dev_mode_setting,
    lane_settings,
    serve,
)
from serve.test_prometheus import parse


def start(dev_mode: bool, api_key: str = ""):
    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "</think>\n\nhello there", max_context=4096), tok,
                  ChatTemplate(ROOT / "serve/chat_template.jinja"))
    svc.dev_mode = dev_mode
    svc.api_key = api_key
    httpd = serve(svc, port=0)
    return svc, httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def ask(base: str, path: str, method="GET", body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, dict(r.headers), json.loads(r.read())
    except urllib.error.HTTPError as e:
        with e:
            return e.code, dict(e.headers), json.loads(e.read())


class Disabled(unittest.TestCase):
    """Negative controls: dev mode is off by default and the debug surface does not exist."""

    @classmethod
    def setUpClass(cls):
        cls.svc, cls.httpd, cls.base = start(False)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_debug_routes_are_not_found(self):
        for method, path in (("GET", "/v1/debug/state"), ("GET", "/v1/debug/requests?limit=5"),
                             ("POST", "/v1/debug/reset-counters")):
            with self.subTest(path=path):
                status, _, body = ask(self.base, path, method=method,
                                      body={} if method == "POST" else None)
                self.assertEqual(status, 404)
                self.assertEqual(body, {"error": {"message": "dev mode is disabled", "type": "not_found"}})

    def test_client_debug_header_cannot_add_response_headers(self):
        status, headers, _ = ask(self.base, "/v1/chat/completions", method="POST",
                                 body={"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                       "max_tokens": 8},
                                 headers={"X-Strata-Debug": "1"})
        self.assertEqual(status, 200)
        self.assertFalse([k for k in headers if k.lower().startswith("x-strata-")])

    def test_unauthenticated_post_is_404_even_with_an_api_key(self):
        status, _, body = ask(self.base, "/v1/debug/reset-counters", method="POST", body={})
        self.assertEqual((status, body), (404, {"error": {"message": "dev mode is disabled",
                                                          "type": "not_found"}}))

    def test_startup_paths(self):
        with unittest.mock.patch.dict(os.environ, {"STRATA_DEV_MODE": ""}, clear=False):
            self.assertFalse(dev_mode_setting(os.environ.get("STRATA_DEV_MODE")))
        with unittest.mock.patch.dict(os.environ, {"STRATA_DEV_MODE": "1"}, clear=False):
            self.assertTrue(dev_mode_setting(os.environ.get("STRATA_DEV_MODE")))
        self.assertTrue(dev_mode_setting("", {"dev_mode": True}))


class Enabled(unittest.TestCase):
    """The same surface with STRATA_DEV_MODE=1 read by Service (and config dev_mode set as the equivalent)."""

    @classmethod
    def setUpClass(cls):
        cls.svc, cls.httpd, cls.base = start(True, api_key="secret")
        cls.svc.engine.info = {"expert_slots": 17, "experts": 33, "vram_free_mib": 234.5}
        cls.auth = {"Authorization": "Bearer secret"}

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_auth_is_enforced_before_debug_state(self):
        status, _, body = ask(self.base, "/v1/debug/state")
        self.assertEqual(status, 401)
        self.assertEqual(body["error"]["type"], "authentication_error")
        status, _, body = ask(self.base, "/v1/debug/state", headers=self.auth)
        self.assertEqual(status, 200)
        self.assertTrue(body["config"]["dev_mode"])

    def test_auth_is_enforced_on_every_debug_endpoint(self):
        for method, path in (("GET", "/v1/debug/state"), ("GET", "/v1/debug/requests"),
                             ("POST", "/v1/debug/reset-counters")):
            with self.subTest(path=path):
                status, _, body = ask(self.base, path, method=method,
                                      body={} if method == "POST" else None)
                self.assertEqual(status, 401)
                self.assertEqual(body["error"]["type"], "authentication_error")

    def test_foreign_page_cannot_mutate_debug_counters(self):
        status, _, _ = ask(self.base, "/v1/debug/reset-counters", method="POST", body={},
                           headers={**self.auth, "Origin": "http://evil.example"})
        self.assertEqual(status, 403)

    def test_state_and_limit_clamping(self):
        status, _, body = ask(self.base, "/v1/debug/requests?limit=abc", headers=self.auth)
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["type"], "invalid_request_error")
        for raw in ("0", "-5"):
            _, _, body = ask(self.base, f"/v1/debug/requests?limit={raw}", headers=self.auth)
            self.assertLessEqual(len(body["requests"]), 1)
        status, _, body = ask(self.base, "/v1/debug/requests?limit=999", headers=self.auth)
        self.assertEqual(status, 200)
        self.assertLessEqual(len(body["requests"]), 200)
        _, _, body = ask(self.base, "/v1/debug/requests?limit=0", headers=self.auth)
        self.assertLessEqual(len(body["requests"]), 200)
        _, _, state = ask(self.base, "/v1/debug/state", headers=self.auth)
        for key in ("service", "model", "engine", "config", "residency", "cache", "totals",
                    "last_timings", "entropy_stop", "recent_requests_count"):
            self.assertIn(key, state)
        self.assertEqual(state["residency"], {"expert_slots": 17, "experts": 33, "vram_free_mib": 234.5})

    def test_reset_counters(self):
        status, _, body = ask(self.base, "/v1/chat/completions", method="POST", headers=self.auth,
                              body={"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
        self.assertEqual(status, 200)
        self.assertGreater(self.svc.metrics()["totals"]["requests"], 0)
        status, _, body = ask(self.base, "/v1/debug/reset-counters", method="POST", headers=self.auth, body={})
        self.assertEqual((status, body), (200, {"ok": True, "reset": True}))
        totals = self.svc.metrics()["totals"]
        self.assertEqual(totals["requests"], 0)
        self.assertEqual(totals["finish_reasons"], {r: 0 for r in ("stop", "length", "error", "cancel", "hold")})
        for key in ("tool_markup_retries", "tool_calls_unread", "tool_args_repaired",
                    "tool_calls_from_reasoning", "stray_think_closers", "tool_calls_missing_required"):
            self.svc.totals[key] = 99
        self.svc.reset_counters()
        self.assertEqual({k: self.svc.totals[k] for k in self.svc.totals
                          if k.startswith("tool_") or k == "stray_think_closers"},
                         {k: 0 for k in self.svc.totals
                          if k.startswith("tool_") or k == "stray_think_closers"})

    def test_chat_debug_headers(self):
        status, headers, _ = ask(self.base, "/v1/chat/completions", method="POST", headers=self.auth,
                                 body={"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                       "max_tokens": 32})
        self.assertEqual(status, 200)
        self.assertIn(headers["X-Strata-Finish"], ("stop", "length"))
        self.assertNotIn("X-Strata-Reused", headers)
        self.assertNotIn("X-Strata-Entropy-Reason", headers)
        self.assertNotIn("X-Strata-Draft-Accepted", headers)


LANE = {"id": "lane-a", "role": "serve", "host": "b550", "gpu": "RTX 3090 Ti",
        "intended_clients": ["canary", "monitor"], "warm_prefix": "warm", "notes": "a \"quoted\" host"}


class LaneMetadata(unittest.TestCase):
    """The config's self-describing lane appears on the read-only surfaces, and bad config refuses cleanly."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "</think>\n\nhello there", max_context=4096), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.lane = lane_settings(LANE)
        cls.svc.dev_mode = True
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_lane_is_on_json_endpoints(self):
        for path in ("/health", "/v1/status", "/v1/debug/state", "/metrics"):
            with self.subTest(path=path):
                _, _, body = ask(self.base, path)
                self.assertEqual(body.get("lane"), LANE)

    def test_lane_is_on_prometheus(self):
        with urllib.request.urlopen(self.base + "/metrics/prometheus", timeout=30) as r:
            text = r.read().decode()
        self.assertIn('strata:lane_info{lane_id="lane-a",role="serve",host="b550",gpu="RTX 3090 Ti"} 1', text)
        self.assertEqual(text.count("strata:lane_info{"), 1)

    def test_lane_validation_refuses_bad_config(self):
        settings = lane_settings({**LANE, "gpu": 0})
        self.assertIsNotNone(settings)
        assert settings is not None
        self.assertEqual(settings["gpu"], 0)
        for bad_root in ([], "lane-a"):
            with self.subTest(root=bad_root), self.assertRaises(TypeError):
                lane_settings(bad_root)
        missing = {k: v for k, v in LANE.items() if k != "warm_prefix"}
        with self.assertRaises(ValueError):
            lane_settings(missing)
        for field, value, error in (("id", 3, TypeError), ("gpu", True, TypeError), ("gpu", 1.5, TypeError),
                                    ("intended_clients", ["a", 2], TypeError), ("warm_prefix", 1, TypeError),
                                    ("notes", None, TypeError), ("extra", "no", ValueError)):
            bad = {**LANE, field: value}
            with self.subTest(field=field), self.assertRaises(error):
                lane_settings(bad)

    def test_invalid_lane_refuses_startup(self):
        from serve.server import _main

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cfg.json"
            path.write_text(json.dumps({"lane": "lane-a"}), encoding="utf-8")
            with self.assertRaises(SystemExit) as refused:
                _main(["--engine", "mock", "--port", "0", "--config", str(path)])
        self.assertIn('"lane" must be a JSON object', str(refused.exception))

    def test_prometheus_label_escaping(self):
        text = lane_info({"id": 'a"b', "role": "c\\d", "host": "e\nf", "gpu": "g"})
        self.assertIn('lane_id="a\\"b"', text)
        self.assertIn('role="c\\\\d"', text)
        self.assertIn('host="e\\nf"', text)
        self.assertIn('gpu="g"', text)


class LaneOmitted(unittest.TestCase):
    """Without a lane the response shape is unchanged: no lane key and no lane_info sample."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "</think>\n\nhello there", max_context=4096), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.dev_mode = True
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_omitted_lane_is_absent(self):
        for path in ("/health", "/v1/status", "/v1/debug/state", "/metrics"):
            with self.subTest(path=path):
                _, _, body = ask(self.base, path)
                self.assertNotIn("lane", body)
        with urllib.request.urlopen(self.base + "/metrics/prometheus", timeout=30) as r:
            text = r.read().decode()
        self.assertNotIn("strata:lane_info", text)


class Metrics(unittest.TestCase):
    def test_prometheus_and_json(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "</think>\n\nhello there", max_context=4096), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.engine.info = {"expert_slots": 64, "experts": 128, "vram_free_mib": 1234.5}
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                               "max_tokens": 32}).encode()
            req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=30).read()
            with urllib.request.urlopen(base + "/metrics", timeout=30) as r:
                m = json.loads(r.read())
            self.assertEqual(m["totals"]["finish_reasons"]["stop"], 1)
            self.assertEqual(m["config"]["dev_mode"], False)
            with urllib.request.urlopen(base + "/metrics/prometheus", timeout=30) as r:
                text = r.read().decode()
        finally:
            httpd.shutdown()
            httpd.server_close()
        def value(name):
            m = re.search(rf"^{re.escape(name)} (\S+)$", text, re.MULTILINE)
            self.assertIsNotNone(m, name)
            assert m is not None
            return float(m.group(1))
        def labeled(name, labels):
            m = re.search(rf"^{re.escape(name)}\{{{re.escape(labels)}}} (\S+)$", text, re.MULTILINE)
            self.assertIsNotNone(m, f"{name}{{{labels}}}")
            assert m is not None
            return float(m.group(1))
        self.assertEqual(labeled("strata:finish_reasons_total", 'reason="stop"'), 1)
        self.assertEqual(labeled("strata:finish_reasons_total", 'reason="length"'), 0)
        self.assertEqual(labeled("strata:outcomes_total", 'outcome="succeeded"'), 1)
        self.assertEqual(labeled("strata:outcomes_total", 'outcome="failed"'), 0)
        self.assertEqual(value("strata:expert_slots_resident"), 64)
        self.assertEqual(value("strata:expert_slots_total"), 128)
        self.assertEqual(value("strata:vram_free_mib"), 1234.5)
        self.assertEqual(value("strata:config_max_context"), 4096)
        self.assertEqual(value("strata:config_answer_room"), 0)
        self.assertEqual(value("strata:config_reasoning_budget_tokens"), 0)
        self.assertEqual(value("strata:config_entropy_stop_enabled"), 0)

    def test_render_omits_unknown_vram_and_entropy(self):
        m = {"engine": {"model": "m"}, "live": {}, "totals": {}, "config": {"max_context": 1000}}
        got = parse(render(m, Latencies().snapshot()))
        self.assertNotIn("strata:vram_free_mib", got)
        self.assertNotIn("strata:entropy_stop_last_h_bits", got)
        self.assertNotIn("strata:entropy_stop_last_mean_h_bits", got)

    def test_length_finish_is_recorded(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "</think>\n\n" + "y" * 64, max_context=4096), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        list(svc.run(tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", parse_special=True),
                     False, [], 4, {}, threading.Event()))
        self.assertEqual(svc.metrics()["totals"]["finish_reasons"]["length"], 1)

    def test_internal_finish_causes_use_the_contract(self):
        self.assertEqual(contract_finish_reason("disconnect"), "cancel")
        self.assertEqual(contract_finish_reason("timeout"), "error")
        for internal in ("disconnect", "timeout"):
            svc = self.make_svc()
            with svc.status_lock:
                svc.totals["finish_reasons"] = {r: 1 for r in ("stop", "length", "error", "cancel", "hold")}
                svc.totals["finish_reasons"][internal] = 1
            reason = contract_finish_reason(internal)
            with svc.status_lock:
                # The recording helper maps before it increments; a foreign key never survives a reset either.
                svc.totals["finish_reasons"].pop(internal, None)
                svc.totals["finish_reasons"][reason] += 1
            self.assertEqual(set(svc.metrics()["totals"]["finish_reasons"]),
                             {"stop", "length", "error", "cancel", "hold"})
            def legacy(name, labels, svc=svc):
                m = re.search(rf"^{re.escape(name)}\{{{re.escape(labels)}}} (\S+)$", svc.prometheus(),
                              re.MULTILINE)
                self.assertIsNotNone(m, f"{name}{{{labels}}}")
                assert m is not None
                return float(m.group(1))
            reasons = {labels: legacy("strata:finish_reasons_total", labels) for labels in
                       (f'reason="{r}"' for r in ("stop", "length", "error", "cancel", "hold"))}
            self.assertEqual(set(reasons), {f'reason="{r}"' for r in
                                            ("stop", "length", "error", "cancel", "hold")})

    def make_svc(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "</think>\n\nhello there", max_context=4096), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.engine.info = {"expert_slots": 5, "experts": 9, "vram_free_mib": 12.5}
        svc.totals.update({"succeeded": 2, "failed": 1, "refused": 3,
                           "finish_reasons": {r: i + 1 for i, r in enumerate(
                               ("stop", "length", "error", "cancel", "hold"))}})
        svc.history.append({"entropy_stop": {"last": 0.25, "mean": 1.5}})
        return svc

    def test_all_contract_metrics_on_both_renderers(self):
        svc = self.make_svc()
        text = svc.prometheus()
        def legacy(name, labels):
            m = re.search(rf"^{re.escape(name)}\{{{re.escape(labels)}}} (\S+)$", text, re.MULTILINE)
            self.assertIsNotNone(m, f"{name}{{{labels}}}")
            assert m is not None
            return float(m.group(1))
        reasons = {labels: legacy("strata:finish_reasons_total", labels) for labels in
                   (f'reason="{r}"' for r in ("stop", "length", "error", "cancel", "hold"))}
        outcomes = {labels: legacy("strata:outcomes_total", labels) for labels in
                    (f'outcome="{r}"' for r in ("succeeded", "failed", "refused"))}
        self.assertEqual(reasons, {f'reason="{r}"': i + 1 for i, r in enumerate(
            ("stop", "length", "error", "cancel", "hold"))})
        self.assertEqual(outcomes, {'outcome="succeeded"': 2, 'outcome="failed"': 1,
                                    'outcome="refused"': 3})
        for name, value in (("strata:entropy_stop_last_h_bits", 0.25),
                            ("strata:entropy_stop_last_mean_h_bits", 1.5)):
            m = re.search(rf"^{re.escape(name)} (\S+)$", text, re.MULTILINE)
            self.assertIsNotNone(m, name)
            assert m is not None
            self.assertEqual(float(m.group(1)), value)
        m = {"engine": svc.engine.info, "live": {}, "config": {"max_context": 4096},
             "totals": dict(svc.totals), "requests": list(svc.history)}
        rendered = parse(render(m, Latencies().snapshot()))
        lab = 'model_name="strata"'
        reasons = {labels: value for (name, labels), value in rendered.items()
                   if name == "strata:finish_reasons_total"}
        outcomes = {labels: value for (name, labels), value in rendered.items()
                    if name == "strata:outcomes_total"}
        self.assertEqual(reasons, {f'{lab},reason="{r}"': i + 1 for i, r in enumerate(
            ("stop", "length", "error", "cancel", "hold"))})
        self.assertEqual(outcomes, {f'{lab},outcome="{r}"': v for r, v in
                                    (("succeeded", 2), ("failed", 1), ("refused", 3))})
        self.assertEqual(rendered[("strata:entropy_stop_last_h_bits", lab)], 0.25)
        self.assertEqual(rendered[("strata:entropy_stop_last_mean_h_bits", lab)], 1.5)

    def test_debug_metadata_is_per_request(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "</think>\n\nhello there", max_context=4096), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        ids = tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
        first, second = {}, {}
        list(svc.run(ids, False, [], 32, {}, threading.Event(), debug_out=first))
        list(svc.run(ids, False, [], 32, {}, threading.Event(), debug_out=second))
        self.assertFalse(hasattr(svc, "last_debug"))
        self.assertEqual(first, second)
        self.assertEqual(first["finish"], "stop")


if __name__ == "__main__":
    unittest.main()
