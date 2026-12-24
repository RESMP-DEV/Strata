"""Shannon-entropy early stop (reasoning_entropy_stop) on the server side: no synthetic
answer-room budget by default, the GEN wire keys, the clean </think> wrap-up when the engine
says "hold", and DONE / BDONE telemetry.

    python -m pytest serve/test_reasoning_entropy_stop.py
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate, Event  # noqa: E402, RUF100
from serve.server import (  # noqa: E402, RUF100
    ENT_STOP_DEFAULTS,
    ENT_STOP_KEY,
    HOLD_KEY,
    ByteTokenizer,
    Service,
    StrataEngine,
    entropy_stop_settings,
)
from serve.server_parts.http_api import CARD_PENALTIES, model_card_sampling  # noqa: E402, RUF100


class ThinkTokenizer(ByteTokenizer):
    """The byte tokenizer with <think> / </think> as one token each, like Qwen4's tokenizer."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    ALWAYS = ("<think>", "</think>")


class EntropyEngine:
    """Writes THOUGHT then ends with "hold" while the entropy stop fires; then it answers."""
    inkling_engine = False
    batch = 0
    can_hold = False
    can_hold_batch = False
    max_context = 65536
    split_engine = False              # a test turns this on to pin the split-engine key boundary

    def __init__(self, tok, thought="Let me think about two plus two. ", answer="The answer is 4.",
                 reason="converged", telemetry=True):
        thought = thought if thought is not None else "Let me think about two plus two. "
        self.tok, self.thought, self.answer = tok, thought, answer
        self.reason, self.telemetry = reason, telemetry
        self.samples: list[dict] = []
        self.wrap = tok.encode(REASONING_WRAP_UP(), parse_special=True)
        self.end = tok.encode("<|im_end|>", parse_special=True)
        self.last: dict = {}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        ids = list(ids)
        self.samples.append(dict(sampling or {}))
        row = {"prompt": len(ids), "sent": 0, "finish": "length"}
        if ids[-len(self.wrap):] == self.wrap:
            out = self.tok.encode(self.answer, parse_special=True) + self.end
            finish = "stop"
        else:
            out = self.tok.encode(self.thought, parse_special=True)
            finish = "hold" if self.telemetry else "length"
        for t in out:
            if row["sent"] >= max_new:
                break
            if cancel.is_set():
                return
            row["sent"] += 1
            if t in self.end:
                finish = "stop"
                self.last = dict(row)
                yield t
                return
            yield t
        if finish == "hold":
            self.last = {**row, "finish": finish, "prompt_ms": 0.0, "decode_ms": 1.0,
                         "generated": row["sent"],
                         "reused": 0, "drafts_offered": 0, "drafts_accepted": 0,
                         "entropy_stop": {"reason": self.reason, "tokens": row["sent"], "mean": 0.5,
                                          "last": 0.2, "repeat": 0.1}}
        else:
            self.last = {**row, "finish": finish}


def REASONING_WRAP_UP():
    """Qwen4's own wrap-up text, as set_family("qwen4") gives the service."""
    from serve import qwen4_dialect
    return qwen4_dialect.REASONING_WRAP_UP


def bare_strata_engine() -> StrataEngine:
    """A StrataEngine without starting a process, for parsing DONE / BDONE lines in isolation."""
    engine = object.__new__(StrataEngine)
    engine.last = {}
    return engine


class EntropyStopCase(unittest.TestCase):
    PROMPT = "<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n"

    def start(self, thought=None, reason="converged", telemetry=True):
        self.tok = ThinkTokenizer()
        self.engine = EntropyEngine(self.tok, thought=thought, reason=reason, telemetry=telemetry)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.set_family("qwen4")
        self.svc.reasoning_entropy_stop = dict(ENT_STOP_DEFAULTS)
        return self.svc

    def run_request(self, max_new=4000, **sampling):
        ids = self.tok.encode(self.PROMPT, parse_special=True)
        content, done = "", None
        for kind, payload in self.svc.run(ids, True, [], max_new, sampling, threading.Event()):
            if kind == "event" and isinstance(payload, Event) and payload.kind == "content":
                content += payload.text or ""
            elif kind == "done" and isinstance(payload, dict):
                done = payload
        return content, done


class DefaultsAndParsing(EntropyStopCase):
    def test_answer_room_is_off_by_default(self):
        self.start(thought="word " * 300, telemetry=False)
        self.svc.reasoning_entropy_stop = None              # negative control: not entropy stop
        self.assertFalse(self.svc.answer_room)
        content, done = self.run_request(max_new=2048, reasoning_budget_tokens=0)
        self.assertEqual(content, "")               # negative control: no hidden budget rescues it
        self.assertEqual(done["finish"], "length")
        self.assertEqual(len(self.engine.samples), 1)   # no synthetic budget, hold pass, wrap-up
        self.assertNotIn(HOLD_KEY, self.engine.samples[0])
        self.assertNotIn(ENT_STOP_KEY, self.engine.samples[0])  # request left entropy stop off

    def test_settings_validation_and_request_override(self):
        self.assertEqual(entropy_stop_settings(True), ENT_STOP_DEFAULTS)
        self.assertIsNone(entropy_stop_settings(False))
        self.assertIsNone(entropy_stop_settings(None))
        self.assertEqual(entropy_stop_settings({"enabled": False}), None)
        want = {"converge_bits": 0.75, "converge_window": 8, "min_tokens": 20,
                "wandering_bits": 4.0, "wandering_window": 30, "repeat_threshold": 0.2}
        self.assertEqual(entropy_stop_settings(want), want)
        bad = (("converge_bits", "0.5"), ("converge_bits", 17.0), ("converge_window", 0),
               ("wandering_window", 4097), ("min_tokens", -1), ("min_tokens", 1.5),
               ("wandering_bits", "3"), ("wandering_bits", -0.1), ("repeat_threshold", 1.1),
               ("unknown", 1), ("enabled", 1))
        for key, value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                entropy_stop_settings({key: value})
        self.start()
        self.assertIsNone(self.svc.entropy_stop_for({"reasoning_entropy_stop": False}))
        got = self.svc.entropy_stop_for({"reasoning_entropy_stop": {"converge_bits": 0.75}})
        self.assertEqual(got, {**ENT_STOP_DEFAULTS, "converge_bits": 0.75})
        with self.assertRaises(ValueError):
            self.svc.entropy_stop_for({"reasoning_entropy_stop": {"converge_bits": 99}})


class WireAndHold(EntropyStopCase):
    def test_gen_wire_keys(self):
        sampling = {ENT_STOP_KEY: {**ENT_STOP_DEFAULTS, "close_token_id": 7}}
        keys = StrataEngine.sampling_keys(sampling)
        self.assertIn(" ent_stop=1:7", keys)
        self.assertIn(" ent_cb=0.5", keys)
        self.assertIn(" ent_cw=4", keys)
        self.assertIn(" ent_min=12", keys)
        self.assertIn(" ent_wb=3.5", keys)
        self.assertIn(" ent_ww=20", keys)
        self.assertIn(" ent_rep=0.15", keys)
        plain = StrataEngine.sampling_keys({ENT_STOP_KEY: dict(ENT_STOP_DEFAULTS)})
        self.assertEqual(plain.split()[:2], ["ent_stop=1", "ent_cb=0.5"])
        self.assertNotIn(" ent_", StrataEngine.sampling_keys(sampling, split=True))

    def test_hold_is_wrapped_up_and_telemetry_is_reported(self):
        for reason in ("converged", "loop", "wandering"):
            with self.subTest(reason=reason):
                self.start(reason=reason)
                content, done = self.run_request(max_new=4000, reasoning_entropy_stop=True)
                self.assertEqual(content, "The answer is 4.")
                self.assertEqual(done["finish"], "stop")
                self.assertEqual(len(self.engine.samples), 2)
                # the post-</think> answer pass must not re-arm entropy stop
                self.assertNotIn(ENT_STOP_KEY, self.engine.samples[1])
                ent = self.engine.samples[0].get(ENT_STOP_KEY) or {}
                self.assertEqual(ent.get("close_token_id"),
                                 self.tok.encode("</think>", parse_special=True)[0])
                self.assertEqual(ent.get("converge_bits"), 0.5)
                counters = {"converged": int(reason == "converged"), "loop": int(reason == "loop"),
                            "wandering": int(reason == "wandering")}
                self.assertEqual(self.svc.metrics()["totals"]["entropy_stops"], counters)
                self.assertEqual(self.svc.v1_status()["entropy_stop"]["reason"], reason)
                timings = self.svc.v1_status()["last_timings"]["entropy_stop"]
                self.assertEqual(timings["reason"], reason)
                counters = self.svc.metrics()["totals"]["entropy_stops"]
                self.assertEqual(counters[reason], 1)
                self.assertEqual(self.svc.v1_status()["entropy_stop"]["reason"], reason)

    def test_thinking_off_and_split_engine_skip_the_keys(self):
        self.start()
        ids = self.tok.encode(self.PROMPT, parse_special=True)
        req = {"reasoning_entropy_stop": True}
        for _kind, _ in self.svc.run(ids, False, [], 100, req, threading.Event()):
            pass
        self.assertNotIn(ENT_STOP_KEY, self.engine.samples[0])
        self.engine.samples.clear()
        self.engine.split_engine = True
        for _kind, _ in self.svc.run(ids, True, [], 100, req, threading.Event()):
            pass
        self.assertNotIn(ENT_STOP_KEY, self.engine.samples[0])

    def test_engine_done_and_bdone_telemetry_parsing(self):
        e = bare_strata_engine()
        line = ("DONE 10 100 1.0 2.0 hold 1 2 3 4 5 6 7 8.0 9 10 11 12 13 14 15 "
                "ent_reason=converged ent_tokens=12 ent_mean=0.5 ent_last=0.2 ent_rep=0.1")
        StrataEngine._parse_done(e, line)
        self.assertEqual(e.last["entropy_stop"], {"reason": "converged", "tokens": 12, "mean": 0.5,
                                                  "last": 0.2, "repeat": 0.1})
        e.last = {"prompt_ms": 1.0}
        StrataEngine._apply_bdone(e, ["BDONE", "0", "10", "hold", "1.0", "ent_reason=loop",
                                  "ent_tokens=5", "ent_mean=0.6", "ent_last=0.3", "ent_rep=0.2"])
        self.assertEqual(e.last["entropy_stop"], {"reason": "loop", "tokens": 5, "mean": 0.6,
                                                  "last": 0.3, "repeat": 0.2})
        self.assertEqual(e.last["finish"], "hold")

    def test_non_finite_telemetry_is_dropped(self):
        e = bare_strata_engine()
        StrataEngine._parse_done(e, "DONE 10 100 1.0 2.0 hold 1 2 3 4 5 6 7 8.0 9 10 11 "
                                    "12 13 14 15 ent_reason=converged ent_tokens=12 "
                                    "ent_mean=nan ent_last=inf ent_rep=nan")
        self.assertEqual(e.last["entropy_stop"], {"reason": "converged", "tokens": 12})
        e.last = {"prompt_ms": 1.0}
        StrataEngine._apply_bdone(e, ["BDONE", "0", "10", "hold", "1.0", "ent_reason=loop",
                                  "ent_tokens=5", "ent_mean=-inf", "ent_last=nan", "ent_rep=inf"])
        self.assertEqual(e.last["entropy_stop"], {"reason": "loop", "tokens": 5})
        json.dumps(e.last, allow_nan=False)   # what /v1/status would send stays strict-JSON finite

    def test_request_true_inherits_configured_thresholds(self):
        self.start()
        configured = {**ENT_STOP_DEFAULTS, "converge_bits": 0.75, "min_tokens": 30}
        self.svc.reasoning_entropy_stop = dict(configured)
        self.assertEqual(self.svc.entropy_stop_for({"reasoning_entropy_stop": True}), configured)
        _, done = self.run_request(reasoning_entropy_stop=True)
        self.assertEqual(done["finish"], "stop")
        ent = self.engine.samples[0].get(ENT_STOP_KEY) or {}
        self.assertEqual((ent.get("converge_bits"), ent.get("min_tokens")), (0.75, 30))

    def test_metrics_report_entropy_stops(self):
        self.start(reason="wandering")
        _, done = self.run_request(reasoning_entropy_stop=True)
        self.assertEqual(done["finish"], "stop")
        metrics = self.svc.metrics()
        self.assertEqual(metrics["totals"]["entropy_stops"],
                         {"converged": 0, "loop": 0, "wandering": 1})
        text = self.svc.prometheus()
        self.assertIn('strata:entropy_stops_total{reason="wandering"} 1', text)
        self.assertNotIn(" nan", text)        # the Prometheus text stays finite too
        self.assertNotIn(" inf", text)

    def test_thinking_sampling_is_the_model_card(self):
        card = model_card_sampling("qwen4exp_q4_lite", True)
        self.assertEqual((card.get("temperature"), card.get("top_p"), card.get("top_k")),
                         (1.0, 0.95, 20))
        # the card leaves these off on purpose: the engine's own values are min_p 0, presence 0 and
        # repetition penalty 1, and no layer may invent another default on a thinking request
        for key, off in (("min_p", 0.0), ("presence_penalty", 0.0), ("repetition_penalty", 1.0)):
            self.assertIn(card.get(key, off), (off, off))
        self.assertEqual(model_card_sampling("qwen4exp_q4_lite", True, greedy=True),
                         {k: v for k, v in card.items() if k not in CARD_PENALTIES})


if __name__ == "__main__":
    unittest.main()
