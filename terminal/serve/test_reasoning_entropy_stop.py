"""Mathematical reasoning entropy stop (``reasoning_entropy_stop``): settings parity,
GEN wire keys, natural ``</think>`` completion, zero synthetic wrap-up injection,
and DONE / BDONE telemetry.

    python -m pytest serve/test_reasoning_entropy_stop.py
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import qwen4_dialect  # noqa: E402, RUF100
from serve.frontend import ChatTemplate, Event  # noqa: E402, RUF100
from serve.server import (  # noqa: E402, RUF100
    ENT_STOP_DEFAULTS,
    ENT_STOP_KEY,
    ENT_STOP_PROFILES,
    ByteTokenizer,
    Service,
    StrataEngine,
    entropy_stop_settings,
)
from serve.server_parts.base import REASONING_CLOSE  # noqa: E402
from serve.server_parts.http_api import CARD_PENALTIES, model_card_sampling  # noqa: E402, RUF100

INTERVENTION_SOURCE = Path("/Users/kearm/fp4-agent-dominance/training/thinking_intervention.py")
SERVER_SOURCE = ROOT / "serve/server.py"
FORBIDDEN_WRAP_TEXTS = (qwen4_dialect.REASONING_WRAP_UP, REASONING_CLOSE, "wrap-up",
                        "I have thought about this long enough", "time to give my answer")


class ThinkTokenizer(ByteTokenizer):
    """The byte tokenizer with <think> / </think> as one token each, like Qwen4's tokenizer."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    ALWAYS = ("<think>", "</think>")


class EntropyEngine:
    """Writes thinking, closes it naturally with </think>, then answers; the finish is hold
    when entropy-stop telemetry is enabled, as the mathematical intervention contract sends it."""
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
        self.prompts: list[list[int]] = []
        self.end = tok.encode("<|im_end|>", parse_special=True)
        self.last: dict = {}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        ids = list(ids)
        self.prompts.append(ids)
        self.samples.append(dict(sampling or {}))
        row = {"prompt": len(ids), "sent": 0, "finish": "length"}
        close = self.tok.encode("</think>", parse_special=True)
        out = (self.tok.encode(self.thought, parse_special=True) + close
               + self.tok.encode(self.answer, parse_special=True) + self.end)
        finish = "hold" if self.telemetry else "stop"
        for t in out:
            if row["sent"] >= max_new:
                break
            if cancel.is_set():
                return
            row["sent"] += 1
            if t in self.end:
                finish = "hold" if self.telemetry else "stop"
                self.last = {**row, "prompt_ms": 0.0, "decode_ms": 1.0,
                             "entropy_stop": {"reason": self.reason, "tokens": row["sent"],
                                              "mean": 0.5, "last": 0.2, "repeat": 0.1,
                                              "penalty": 0.25}} if self.telemetry else dict(row)
                yield t
                return
            yield t
        if finish == "hold":
            self.last = {**row, "finish": finish, "prompt_ms": 0.0, "decode_ms": 1.0,
                         "generated": row["sent"],
                         "reused": 0, "drafts_offered": 0, "drafts_accepted": 0,
                         "entropy_stop": {"reason": self.reason, "tokens": row["sent"], "mean": 0.5,
                                          "last": 0.2, "repeat": 0.1, "penalty": 0.25}}
        else:
            self.last = {**row, "finish": finish}


def bare_strata_engine() -> StrataEngine:
    """A StrataEngine without starting a process, for parsing DONE / BDONE lines in isolation."""
    engine = object.__new__(StrataEngine)
    engine.last = {}
    return engine


def intervention_defaults():
    """The reference mathematical intervention defaults, or None when its source is absent."""
    if not INTERVENTION_SOURCE.is_file():
        return None
    spec = importlib.util.spec_from_file_location("strata_thinking_intervention", INTERVENTION_SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    config = module.ThinkingInterventionConfig(marker_token_ids=(1,))
    return {"lambda_max": config.lambda_max, "min_think_tokens": config.min_think_tokens,
            "ramp_tokens": config.ramp_tokens, "entropy_threshold": config.entropy_threshold,
            "entropy_gamma": config.entropy_gamma, "tool_error_backoff": config.tool_error_backoff,
            "loop_ngram": config.loop_ngram, "loop_repeat_threshold": config.loop_repeat_threshold}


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
    def test_defaults_match_the_mathematical_intervention(self):
        want = intervention_defaults()
        if want is not None:
            for key, value in want.items():
                self.assertEqual(ENT_STOP_DEFAULTS[key], value, key)
        else:
            self.assertEqual({key: ENT_STOP_DEFAULTS[key] for key in (
                "lambda_max", "min_think_tokens", "ramp_tokens", "entropy_threshold",
                "entropy_gamma", "tool_error_backoff", "loop_ngram", "loop_repeat_threshold")},
                {"lambda_max": 2.0, "min_think_tokens": 128, "ramp_tokens": 128,
                 "entropy_threshold": 0.35, "entropy_gamma": 1.0, "tool_error_backoff": 0.5,
                 "loop_ngram": 8, "loop_repeat_threshold": 0.15})
        self.assertEqual(ENT_STOP_DEFAULTS["marker_token_ids"], [])
        self.assertEqual(entropy_stop_settings(True), ENT_STOP_DEFAULTS)
        self.assertEqual(ENT_STOP_PROFILES["standard"], {})
        self.assertEqual(ENT_STOP_PROFILES["idea"],
                         {"min_think_tokens": 64, "ramp_tokens": 64,
                          "entropy_threshold": 0.30, "lambda_max": 2.5})
        self.assertEqual(ENT_STOP_PROFILES["word"],
                         {"min_think_tokens": 256, "ramp_tokens": 256,
                          "entropy_threshold": 0.45, "lambda_max": 1.5})
        for profile, preset in ENT_STOP_PROFILES.items():
            got = entropy_stop_settings({"profile": profile})
            assert got is not None
            self.assertEqual(got, {**ENT_STOP_DEFAULTS, **preset, "profile": profile})
            self.assertEqual(got["profile"], profile)
            self.assertEqual(got["tool_error"], False)

    def test_settings_validation_aliases_and_request_override(self):
        self.assertIsNone(entropy_stop_settings(False))
        self.assertIsNone(entropy_stop_settings(None))
        self.assertIsNone(entropy_stop_settings({"enabled": False}))
        want = {"lambda_max": 2.5, "min_think_tokens": 20, "ramp_tokens": 10,
                "entropy_threshold": 0.4, "entropy_gamma": 0.5, "tool_error_backoff": 0.75,
                "loop_ngram": 6, "loop_repeat_threshold": 0.2, "marker_token_ids": [7, 11],
                "converge_bits": 0.75, "converge_window": 8,
                "wandering_bits": 4.0, "wandering_window": 30}
        got = entropy_stop_settings(want)
        self.assertEqual(got, {**ENT_STOP_DEFAULTS, **want})
        def _req(val):
            res = entropy_stop_settings(val)
            assert res is not None
            return res
        self.assertEqual(_req({"min_tokens": 20})["min_think_tokens"], 20)
        self.assertEqual(_req({"min_think_tokens": 20})["min_think_tokens"], 20)
        self.assertEqual(_req({"repeat_threshold": 0.2})["loop_repeat_threshold"], 0.2)
        self.assertEqual(_req({"loop_repeat_threshold": 0.2})["loop_repeat_threshold"], 0.2)
        self.assertEqual(_req({"min_tokens": 20, "min_think_tokens": 20})["min_think_tokens"], 20)
        self.assertEqual(
            _req({"repeat_threshold": 0.2, "loop_repeat_threshold": 0.2})["loop_repeat_threshold"],
            0.2,
        )
        self.assertEqual(_req({"tool_error": True})["tool_error"], True)
        bad = (("lambda_max", 0.0), ("lambda_max", -1.0), ("lambda_max", "2"),
               ("min_think_tokens", True), ("min_think_tokens", -1), ("min_think_tokens", 1.5),
               ("ramp_tokens", True), ("ramp_tokens", -1),
               ("entropy_threshold", -0.1), ("entropy_threshold", 1.1),
               ("entropy_gamma", -0.1), ("tool_error_backoff", 0.0), ("tool_error_backoff", 1.1),
               ("loop_ngram", 0), ("loop_ngram", True),
               ("loop_repeat_threshold", -0.1), ("loop_repeat_threshold", 1.1),
               ("marker_token_ids", -1), ("marker_token_ids", [0, -1]),
               ("marker_token_ids", [0, True]), ("marker_token_ids", [0, 1.5]),
               ("tool_error", 1), ("tool_error", "true"), ("tool_error", None),
               ("profile", "coarse"), ("profile", 1), ("profile", []),
               ("mode", "coarse"),
               ("unknown", 1), ("enabled", 1))
        for key, value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                entropy_stop_settings({key: value})
        self.start()
        self.assertIsNone(self.svc.entropy_stop_for({"reasoning_entropy_stop": False}))
        got = self.svc.entropy_stop_for({"reasoning_entropy_stop": {"lambda_max": 2.5}})
        self.assertEqual(got, {**ENT_STOP_DEFAULTS, "lambda_max": 2.5})
        got = self.svc.entropy_stop_for({"reasoning_entropy_stop": {"min_tokens": 31}})
        assert got is not None
        self.assertEqual(got["min_think_tokens"], 31)
        got = self.svc.entropy_stop_for({"reasoning_entropy_stop": {"repeat_threshold": 0.22}})
        assert got is not None
        self.assertEqual(got["loop_repeat_threshold"], 0.22)
        with self.assertRaises(ValueError):
            self.svc.entropy_stop_for({"reasoning_entropy_stop": {"lambda_max": 0.0}})

    def test_profile_switch_preserves_configured_markers(self):
        self.start()
        self.svc.reasoning_entropy_stop = {**ENT_STOP_DEFAULTS, "marker_token_ids": [7, 11]}
        got = self.svc.entropy_stop_for({"reasoning_entropy_stop": {"profile": "idea"}})
        assert got is not None
        self.assertEqual(got["profile"], "idea")
        self.assertEqual(got["marker_token_ids"], [7, 11])
        got = self.svc.entropy_stop_for(
            {"reasoning_entropy_stop": {"profile": "word", "lambda_max": 1.25,
                                        "marker_token_ids": []}})
        assert got is not None
        self.assertEqual(got["profile"], "word")
        self.assertEqual(got["lambda_max"], 1.25)
        self.assertEqual(got["marker_token_ids"], [])

    def test_conflicting_legacy_aliases_are_rejected(self):
        with self.assertRaises(ValueError):
            entropy_stop_settings({"min_tokens": 10, "min_think_tokens": 20})
        with self.assertRaises(ValueError):
            entropy_stop_settings({"repeat_threshold": 0.1, "loop_repeat_threshold": 0.2})

    def test_profile_aliases_and_unknown_names_validate(self):
        with self.assertRaises(ValueError):
            entropy_stop_settings({"profile": "idea", "mode": "word"})
        with self.assertRaises(ValueError):
            entropy_stop_settings({"mode": "unknown"})
        got = entropy_stop_settings({"profile": "idea", "mode": "idea"})
        assert got is not None
        self.assertEqual(got["profile"], "idea")


class WireAndHold(EntropyStopCase):
    def test_gen_wire_keys(self):
        sampling = {ENT_STOP_KEY: {**ENT_STOP_DEFAULTS, "close_token_id": 7, "marker_token_ids": [7, 11]}}
        keys = StrataEngine.sampling_keys(sampling)
        self.assertIn(" ent_stop=1:7", keys)
        self.assertIn(" ent_lambda=2.0", keys)
        self.assertIn(" ent_min=128", keys)
        self.assertIn(" ent_ramp=128", keys)
        self.assertIn(" ent_eth=0.35", keys)
        self.assertIn(" ent_gamma=1.0", keys)
        self.assertIn(" ent_tback=0.5", keys)
        self.assertIn(" ent_lngram=8", keys)
        self.assertIn(" ent_rep=0.15", keys)
        self.assertIn(" ent_terr=0", keys)
        self.assertIn(" ent_markers=7,11", keys)
        self.assertIn(" ent_cb=0.5", keys)
        self.assertIn(" ent_cw=0", keys)
        self.assertIn(" ent_wb=3.5", keys)
        self.assertIn(" ent_ww=0", keys)
        self.assertNotIn(" ent_markers", StrataEngine.sampling_keys({ENT_STOP_KEY: dict(ENT_STOP_DEFAULTS)}))
        self.assertNotIn(" ent_", StrataEngine.sampling_keys(sampling, split=True))
        flagged = {ENT_STOP_KEY: {**ENT_STOP_DEFAULTS, "tool_error": True}}
        self.assertIn(" ent_terr=1", StrataEngine.sampling_keys(flagged))

    def test_hold_completes_naturally_and_telemetry_is_reported(self):
        for reason in ("converged", "loop", "wandering"):
            with self.subTest(reason=reason):
                self.start(reason=reason)
                content, done = self.run_request(max_new=4000, reasoning_entropy_stop=True)
                self.assertEqual(content, "The answer is 4.")
                self.assertEqual(done["finish"], "stop")
                self.assertEqual(len(self.engine.samples), 1)   # hold is not turned into a wrap-up pass
                ent = self.engine.samples[0].get(ENT_STOP_KEY) or {}
                self.assertEqual(ent.get("close_token_id"),
                                 self.tok.encode("</think>", parse_special=True)[0])
                self.assertEqual(ent.get("lambda_max"), 2.0)
                counters = {"converged": 0, "loop": 0, "wandering": 0}
                counters[reason] = 1
                self.assertEqual(self.svc.metrics()["totals"]["entropy_stops"], counters)
                self.assertEqual(self.svc.v1_status()["entropy_stop"]["reason"], reason)
                self.assertEqual(self.svc.v1_status()["last_timings"]["entropy_stop"]["reason"], reason)

    def test_hold_never_injects_a_wrap_up(self):
        self.start()
        content, _ = self.run_request(max_new=4000, reasoning_entropy_stop=True)
        prompt = self.tok.decode(self.engine.prompts[0])
        self.assertEqual(len(self.engine.samples), 1)
        for needle in FORBIDDEN_WRAP_TEXTS:
            self.assertNotIn(needle, prompt)
            self.assertNotIn(needle, content)
        self.assertNotIn("</think>\n\n", prompt)    # no token was appended after the request prompt
        source = SERVER_SOURCE.read_text()
        self.assertNotIn("ent_wrap", source)
        run_source = inspect.getsource(Service.run)
        self.assertNotIn("reasoning_entropy_stop): wrapping up the thinking", run_source)
        for line in run_source.splitlines():
            if "ent_stop" in line or "hold" in line:
                self.assertNotIn("wrap = True", line)
                self.assertNotIn("_force_think_end = True", line)

    def test_no_entropy_stop_condition_injects_a_wrap_up(self):
        tree = ast.parse(SERVER_SOURCE.read_text())

        def forbidden_assignment(node):
            if not isinstance(node, ast.Assign):
                return False
            forced = isinstance(node.value, ast.Constant) and node.value.value is True
            for target in node.targets:
                name = isinstance(target, ast.Name) and target.id in ("wrap", "ent_wrap")
                attribute = (isinstance(target, ast.Attribute)
                             and target.attr == "_force_think_end")
                if (name or attribute) and forced:
                    return True
            return False

        for node in ast.walk(tree):
            if not isinstance(node, ast.If):
                continue
            names = {item.id for item in ast.walk(node.test)
                     if isinstance(item, ast.Name)}
            if "ent_stop" not in names:
                continue
            with self.subTest(condition=ast.unparse(node.test), line=node.lineno):
                self.assertFalse(any(forbidden_assignment(item) for item in ast.walk(node)))

    def test_requests_switch_profiles_and_overrides_on_one_service(self):
        self.start()

        def run_and_check(value, expected):
            got = self.svc.entropy_stop_for({"reasoning_entropy_stop": dict(value)})
            self.assertEqual(got, expected)
            self.engine.samples.clear()
            self.engine.prompts.clear()
            content, done = self.run_request(max_new=4000, reasoning_entropy_stop=dict(value))
            self.assertEqual(content, "The answer is 4.")
            self.assertEqual(done["finish"], "stop")
            self.assertEqual(len(self.engine.samples), 1)
            ent = self.engine.samples[0].get(ENT_STOP_KEY) or {}
            self.assertEqual({key: ent[key] for key in expected}, expected)
            self.assertEqual(ent.get("close_token_id"),
                             self.tok.encode("</think>", parse_special=True)[0])
            wire = StrataEngine.sampling_keys({ENT_STOP_KEY: ent})
            self.assertIn(" ent_stop=1", wire)
            for key in ("ent_lambda", "ent_min", "ent_ramp", "ent_eth", "ent_gamma",
                        "ent_tback", "ent_lngram", "ent_rep", "ent_terr"):
                self.assertIn(f" {key}=", wire)
            prompt = self.tok.decode(self.engine.prompts[-1])
            for needle in FORBIDDEN_WRAP_TEXTS:
                self.assertNotIn(needle, prompt)
                self.assertNotIn(needle, content)

        run_and_check({"profile": "standard"}, dict(ENT_STOP_DEFAULTS))
        run_and_check({"profile": "idea"},
                      {**ENT_STOP_DEFAULTS, **ENT_STOP_PROFILES["idea"], "profile": "idea"})
        run_and_check({"mode": "word"},
                      {**ENT_STOP_DEFAULTS, **ENT_STOP_PROFILES["word"], "profile": "word"})
        run_and_check({"profile": "idea", "lambda_max": 3.0, "min_think_tokens": 70},
                      {**ENT_STOP_DEFAULTS, **ENT_STOP_PROFILES["idea"], "profile": "idea",
                       "lambda_max": 3.0, "min_think_tokens": 70})
        run_and_check({"lambda_max": 2.8, "min_think_tokens": 77},
                      {**ENT_STOP_DEFAULTS, "lambda_max": 2.8, "min_think_tokens": 77})
        run_and_check({"tool_error": True},
                      {**ENT_STOP_DEFAULTS, "tool_error": True})
        run_and_check({"profile": "idea"},
                      {**ENT_STOP_DEFAULTS, **ENT_STOP_PROFILES["idea"], "profile": "idea"})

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
                "ent_reason=converged ent_tokens=12 ent_mean=0.5 ent_last=0.2 "
                "ent_rep=0.1 ent_penalty=0.25")
        StrataEngine._parse_done(e, line)
        self.assertEqual(e.last["entropy_stop"], {"reason": "converged", "tokens": 12, "mean": 0.5,
                                                  "last": 0.2, "repeat": 0.1, "penalty": 0.25})
        e.last = {"prompt_ms": 1.0}
        StrataEngine._apply_bdone(e, ["BDONE", "0", "10", "hold", "1.0", "ent_reason=loop",
                                  "ent_tokens=5", "ent_mean=0.6", "ent_last=0.3",
                                  "ent_rep=0.2", "ent_penalty=0.4"])
        self.assertEqual(e.last["entropy_stop"], {"reason": "loop", "tokens": 5, "mean": 0.6,
                                                  "last": 0.3, "repeat": 0.2, "penalty": 0.4})
        self.assertEqual(e.last["finish"], "hold")

    def test_non_finite_telemetry_is_dropped(self):
        e = bare_strata_engine()
        StrataEngine._parse_done(e, "DONE 10 100 1.0 2.0 hold 1 2 3 4 5 6 7 8.0 9 10 11 "
                                    "12 13 14 15 ent_reason=converged ent_tokens=12 "
                                    "ent_mean=nan ent_last=inf ent_rep=nan ent_penalty=inf")
        self.assertEqual(e.last["entropy_stop"], {"reason": "converged", "tokens": 12})
        e.last = {"prompt_ms": 1.0}
        StrataEngine._apply_bdone(e, ["BDONE", "0", "10", "hold", "1.0", "ent_reason=loop",
                                  "ent_tokens=5", "ent_mean=-inf", "ent_last=nan",
                                  "ent_rep=inf", "ent_penalty=nan"])
        self.assertEqual(e.last["entropy_stop"], {"reason": "loop", "tokens": 5})
        json.dumps(e.last, allow_nan=False)   # what /v1/status would send stays strict-JSON finite

    def test_request_true_inherits_configured_thresholds(self):
        self.start()
        configured = {**ENT_STOP_DEFAULTS, "converge_bits": 0.75, "min_think_tokens": 30}
        self.svc.reasoning_entropy_stop = dict(configured)
        self.assertEqual(self.svc.entropy_stop_for({"reasoning_entropy_stop": True}), configured)
        _, done = self.run_request(reasoning_entropy_stop=True)
        self.assertEqual(done["finish"], "stop")
        ent = self.engine.samples[0].get(ENT_STOP_KEY) or {}
        self.assertEqual((ent.get("converge_bits"), ent.get("min_think_tokens")), (0.75, 30))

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
