// tests/core/reasoning_entropy_stop_test.cpp - the opt-in reasoning early stop's rules, on the host (no GPU).
//
// GEN ent_stop=1[:<id>] (reasoning_entropy_stop.hpp): the three triggers (the 8-gram loop, the entropy
// convergence and the wandering), their priority, the ring's wraparound past 512 tokens, the natural end id
// and the negative controls.  The same header the engine's decode loops call.

#include <cstdio>
#include <string>

#include "strata/core/reasoning_entropy_stop.hpp"
#include "strata/core/serve_stop_bound.hpp"

using strata::core::EntropyStopConfig;
using strata::core::EntropyStopReason;
using strata::core::EntropyStopState;
using strata::core::InterventionTelemetry;
using strata::core::apply_thinking_intervention_to_bias;
using strata::core::compute_intervention_penalty;
using strata::core::detect_repetition_loop;
using strata::core::parse_ent_stop_value;
using strata::core::parse_marker_token_ids;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    } else {
        std::printf("ok %s\n", what);
    }
}

void near(float got, double want, const char* what) {
    check(std::abs((double) got - want) < 1e-5, what);
}

EntropyStopState enabled(float rep = 0.15f) {
    EntropyStopConfig c;
    c.enabled = true;
    c.repeat_threshold = rep;
    return EntropyStopState(c);
}

}  // namespace

int main() {
    {   // GEN ent_stop=1 and ent_stop=1:<id> parse; anything else leaves the stop off
        long long id = -2;
        check(parse_ent_stop_value("1", &id) && id == -1, "ent_stop=1 parses without an end id");
        check(parse_ent_stop_value("1:42", &id) && id == 42, "ent_stop=1:42 parses the end id");
        check(!parse_ent_stop_value("1:", &id), "ent_stop=1: without an id is malformed");
        check(!parse_ent_stop_value("0", &id), "ent_stop=0 is malformed");
        check(!parse_ent_stop_value("12", &id), "ent_stop=12 is malformed");
        check(!parse_ent_stop_value("1:-3", &id), "a negative end id is malformed");
        check(!parse_ent_stop_value("1:2147483648", &id) && id == -1,
              "an end id past int32_t is malformed");
        check(!parse_ent_stop_value("1:18446744073709551616", &id) && id == -1,
              "an end id past long long is malformed");
    }
    {   // the intervention is a no-op outside thinking
        EntropyStopConfig c;
        c.vocab_size = 16;
        const InterventionTelemetry t = compute_intervention_penalty(c, 2.0f, 16, false, 1000);
        check(!t.applied && t.penalty == 0.0f && std::string(t.reason) == "outside_think",
              "outside_think never applies a penalty");
        EntropyStopState s{c};
        s.cfg.enabled = true;
        s.cfg.end_token_id = 7;
        check(!s.observe(7, 2.0f) && std::string(s.last_telemetry.reason) == "outside_think",
              "the natural end id leaves the intervention off");
    }
    {   // the thinking budget gates at exactly 128 tokens
        EntropyStopConfig c;
        c.vocab_size = 16;
        check(!compute_intervention_penalty(c, 2.0f, 16, true, 127).applied &&
                  std::string(compute_intervention_penalty(c, 2.0f, 16, true, 127).reason) == "below_min_think",
              "127 think tokens are below the minimum");
        const InterventionTelemetry t = compute_intervention_penalty(c, 2.0f, 16, true, 128);
        check(!t.applied && std::string(t.reason) == "zero_penalty",
              "128 think tokens are allowed but the ramp has not started");
    }
    {   // the entropy gate uses h / log2(vocab), not raw bits
        EntropyStopConfig c;
        c.vocab_size = 16;
        check(!compute_intervention_penalty(c, 1.4f, 16, true, 200).applied &&
                  std::string(compute_intervention_penalty(c, 1.4f, 16, true, 200).reason) == "below_entropy_gate",
              "h_norm = 0.35 is below the strict gate");
        check(compute_intervention_penalty(c, 1.5f, 16, true, 200).applied,
              "h_norm = 0.375 passes the gate");
        check(!compute_intervention_penalty(c, 2.0f, 1, true, 200).applied &&
                  std::string(compute_intervention_penalty(c, 2.0f, 1, true, 200).reason) == "invalid_vocab",
              "vocab_size <= 1 is invalid");
    }
    {   // the exact ramp progression, with h_norm fixed at 0.5
        EntropyStopConfig c;
        c.vocab_size = 16;
        near(compute_intervention_penalty(c, 2.0f, 16, true, 128).penalty, 0.0, "ramp 0/128 is no penalty");
        near(compute_intervention_penalty(c, 2.0f, 16, true, 192).penalty, 0.5,
             "ramp 1/2 gives lambda * 0.5 * 0.5");
        near(compute_intervention_penalty(c, 2.0f, 16, true, 256).penalty, 1.0, "ramp 1.0 gives lambda * h_norm");
        near(compute_intervention_penalty(c, 2.0f, 16, true, 400).penalty, 1.0, "the ramp saturates");
        c.ramp_tokens = 0;
        near(compute_intervention_penalty(c, 2.0f, 16, true, 128).penalty, 1.0,
             "ramp_tokens = 0 gives lambda * h_norm");
    }
    {   // tool errors back off; gamma squares the normalized entropy; both bounds clamp
        EntropyStopConfig c;
        c.vocab_size = 16;
        near(compute_intervention_penalty(c, 2.0f, 16, true, 192, true).penalty, 0.25,
             "tool_error_backoff halves the ramped penalty");
        c.entropy_gamma = 2.0f;
        near(compute_intervention_penalty(c, 2.0f, 16, true, 192).penalty, 0.25,
             "gamma = 2 squares h_norm");
        near(compute_intervention_penalty(c, 100.0f, 16, true, 256).penalty, 2.0,
             "a penalty above lambda_max clamps down");
        c.entropy_gamma = 1.0f;
        c.entropy_threshold = -1.0f;   // exercise the post-clamp zero branch directly
        check(compute_intervention_penalty(c, 0.0f, 16, true, 192).penalty == 0.0f &&
                  std::string(compute_intervention_penalty(c, 0.0f, 16, true, 192).reason) == "zero_penalty",
              "a penalty clamped to zero is not applied");
    }
    {   // the bias delta touches only marker ids and is absolute, not cumulative
        EntropyStopConfig c;
        c.marker_token_ids = {1, 4};
        c.vocab_size = 16;
        std::vector<float> bias = {0.25f, 1.0f, 0.5f, -2.0f, 1.0f};
        const InterventionTelemetry t = apply_thinking_intervention_to_bias(c, 2.0f, 16, true, 192, bias);
        check(t.applied && std::string(t.reason) == "marker_penalty", "the bias call reports marker_penalty");
        check(bias[0] == 0.25f && bias[2] == 0.5f && bias[3] == -2.0f, "non-marker biases are untouched");
        near(bias[1], 0.5, "marker 1 loses the full penalty");
        near(bias[4], 0.5, "marker 4 loses the full penalty");
        const InterventionTelemetry off = apply_thinking_intervention_to_bias(c, 1.0f, 16, true, 192, bias);
        check(!off.applied && bias[1] == 0.5f && bias[4] == 0.5f,
              "a gated row leaves the bias as it was");
    }
    {   // telemetry parity: normalized_entropy is filled even on the early gates
        EntropyStopConfig c;
        c.vocab_size = 16;
        const InterventionTelemetry out = compute_intervention_penalty(c, 2.0f, 16, false, 1000);
        check(std::string(out.reason) == "outside_think", "outside_think keeps its reason");
        near(out.normalized_entropy, 0.5, "outside_think still reports h / log2(vocab)");
        const InterventionTelemetry low = compute_intervention_penalty(c, 1.4f, 16, true, 127);
        check(std::string(low.reason) == "below_min_think", "below_min_think keeps its reason");
        near(low.normalized_entropy, 0.35, "below_min_think still reports h / log2(vocab)");
        const InterventionTelemetry none = compute_intervention_penalty(c, 2.0f, 1, true, 1000);
        check(std::string(none.reason) == "invalid_vocab" && none.normalized_entropy == 0.0f,
              "an invalid vocabulary cannot normalize");
    }
    {   // an empty base_bias (the client sent no logit_bias) still applies the markers
        EntropyStopConfig c;
        c.enabled = true;
        c.marker_token_ids = {2, 5};
        c.vocab_size = 16;
        c.min_tokens = c.min_think_tokens = 1;
        c.ramp_tokens = 0;
        EntropyStopState s{c};   // base_bias stays empty until the wiring zero-fills it
        check(!s.observe(3, 2.0f) && s.last_telemetry.applied,
              "the penalty is computed without a base bias");
        std::vector<float> effective((size_t) s.cfg.vocab_size, 0.0f);
        const InterventionTelemetry t = apply_thinking_intervention_to_bias(
            s.cfg, s.last_telemetry.entropy_bits, s.cfg.vocab_size, true, s.tokens_in_reasoning,
            effective, s.tool_error);
        check(t.applied && std::string(t.reason) == "marker_penalty",
              "a zero-filled base applies the markers");
        near(effective[2], -1.0, "marker 2 loses the full penalty on the zero base");
        near(effective[5], -1.0, "marker 5 loses the full penalty on the zero base");
        check(effective[0] == 0.0f && effective[15] == 0.0f, "non-marker entries stay zero");
        EntropyStopConfig miss = c;
        miss.marker_token_ids = {16};
        const InterventionTelemetry none = apply_thinking_intervention_to_bias(miss, 2.0f, 16, true, 4, effective);
        check(!none.applied, "no adjusted marker is never reported as applied");
    }
    {   // ent_terr's tool_error flows into the state and backs its penalty off
        EntropyStopConfig base;
        base.enabled = true;
        base.vocab_size = 16;
        base.min_tokens = base.min_think_tokens = 1;
        base.ramp_tokens = 0;
        EntropyStopState clean{base};
        (void) clean.observe(3, 2.0f);
        near(clean.last_penalty, 1.0, "without tool_error the full ramped penalty applies");
        base.tool_error = true;
        EntropyStopState errored{base};
        check(errored.tool_error, "the state carries the config's tool_error");
        (void) errored.observe(3, 2.0f);
        near(errored.last_penalty, 0.5, "tool_error backs the state's penalty off");
    }
    {   // repetition detection is independent of entropy and mirrors the reference rate
        std::vector<int32_t> loop(32, 5);
        check(detect_repetition_loop(loop, 8, 0.15f), "a verbatim loop is detected at zero entropy");
        std::vector<int32_t> distinct;
        for (int i = 0; i < 64; ++i) distinct.push_back(i);
        check(!detect_repetition_loop(distinct, 8, 0.15f), "distinct windows never loop");
        check(!detect_repetition_loop(std::vector<int32_t>(7, 1), 8, 0.15f), "too few tokens cannot loop");
        check(!detect_repetition_loop(loop, 0, 0.15f), "ngram <= 0 is invalid and does not loop");
        EntropyStopState s = enabled();
        s.cfg.vocab_size = 16;
        s.cfg.converge_bits = -1.0f;   // keep the zero-entropy rows away from Converged
        s.cfg.min_tokens = 1000;
        bool hit = false;
        for (int i = 0; i < 16 && !hit; ++i) hit = s.observe(5, 0.0f);
        check(hit && s.reason == EntropyStopReason::Loop, "the state loops at zero entropy");
    }
    {   // exact Python parity: every occurrence of a repeated n-gram counts
        const std::vector<int32_t> three{7, 8, 7, 8, 7, 8, 9};
        check(detect_repetition_loop(three, 2, 0.8f),
              "(7,8) x3 and (8,7) x2 count 5 of 6 windows = 0.833 >= 0.8");
        check(!detect_repetition_loop(three, 2, 0.9f), "0.833 stays under a 0.9 floor");
        check(detect_repetition_loop(std::vector<int32_t>(3, 1), 1, 1.0f),
              "an n-gram seen 3 times contributes 3 and reaches a 1.0 floor");
    }
    {   // cfg.loop_ngram is the state's window, not a hardcoded 8
        EntropyStopState s8 = enabled();
        bool hit = false;
        for (int i = 0; i < 16 && !hit; ++i) hit = s8.observe(i % 8, 1.0f);
        check(!hit, "a 16-token 8-cycle stays under the default 0.15 rate");
        EntropyStopConfig c4;
        c4.enabled = true;
        c4.repeat_threshold = 0.15f;
        c4.loop_ngram = 4;
        EntropyStopState s4{c4};
        for (int i = 0; i < 8 && !hit; ++i) hit = s4.observe(i % 4, 1.0f);
        check(hit && s4.reason == EntropyStopReason::Loop, "loop_ngram = 4 loops at its first repeated window");
        near(s4.last_repeat_rate, 0.2, "the 4-gram rate divides by the 4-gram window count");
        s4.reindex_ngrams();
        near(s4.ngram_repeat_rate(), 0.2, "a rebuild over the same ring gives the same rate");
    }
    {   // the telemetry and penalty stats track applied rows
        EntropyStopState s = enabled();
        s.cfg.vocab_size = 16;
        s.cfg.min_tokens = s.cfg.min_think_tokens = 1;
        s.cfg.ramp_tokens = 0;   // the first budgeted token applies the full h-scaled penalty
        check(!s.observe(3, 2.0f) && s.last_telemetry.applied &&
                  std::string(s.last_telemetry.reason) == "marker_penalty",
              "an applied row carries marker telemetry");
        near(s.last_penalty, 1.0, "the state records the last penalty");
        near(s.max_penalty, 1.0, "the state records the max penalty");
        check(s.applied_count == 1 && std::abs(s.penalty_sum - 1.0) < 1e-5,
              "the state counts applied rows and sums their penalties");
    }
    {   // ent_markers parses strict non-negative CSV
        std::vector<int32_t> ids{9};
        check(parse_marker_token_ids("", &ids) && ids.empty(), "an empty marker list clears");
        check(parse_marker_token_ids("1,2,2147483647", &ids) && ids.size() == 3 && ids[2] == 2147483647,
              "valid marker ids parse");
        check(parse_marker_token_ids("0", &ids) && ids.size() == 1 && ids[0] == 0, "token 0 is valid");
        check(!parse_marker_token_ids("1,-2", &ids), "a negative marker id is malformed");
        check(!parse_marker_token_ids("2147483648", &ids), "a marker id past int32_t is malformed");
        check(!parse_marker_token_ids("1,,2", &ids), "an empty list element is malformed");
        check(!parse_marker_token_ids("1,2,", &ids), "a trailing comma is malformed");
        check(!parse_marker_token_ids("x", &ids), "a non-numeric marker id is malformed");
        check(!parse_marker_token_ids("1,2", nullptr), "a null output pointer is malformed");
    }
    {   // default config keeps legacy hold-stop windows off so mathematical logit penalty runs in-band
        EntropyStopState s = enabled();
        s.cfg.vocab_size = 256;
        s.cfg.marker_token_ids = {1};
        bool hit = false;
        for (int i = 0; i < 200; ++i) hit = hit || s.observe(1000 + i, 0.1f);
        check(!hit && s.reason == EntropyStopReason::None,
              "default config does not hard-stop on low entropy");
        for (int i = 0; i < 40; ++i) hit = hit || s.observe(2000 + i, 5.0f);
        check(!hit && s.reason == EntropyStopReason::None,
              "default config does not hard-stop on high entropy while applying marker penalty");
        check(s.applied_count > 0 && s.last_penalty > 0.0f,
              "default config applies mathematical marker penalty in-band");
    }
    {   // opt-in convergence: four low rows in a row, no earlier than ent_min tokens
        EntropyStopState s = enabled();
        s.cfg.converge_bits = 0.5f;
        s.cfg.converge_window = 4;
        s.cfg.min_tokens = 12;
        bool hit = false;
        for (int i = 0; i < 8; ++i) hit = s.observe(i, 4.0f);
        check(!hit, "eight high rows do not converge");
        for (int i = 0; i < 3; ++i) hit = s.observe(100 + i, 0.4f);
        check(!hit, "three low rows before ent_min do not converge");
        hit = s.observe(200, 0.4f);
        check(hit && s.reason == EntropyStopReason::Converged && s.tokens_in_reasoning == 12,
              "the fourth low row at ent_min converges");
    }
    {   // a low row before ent_min never converges, however low it is
        EntropyStopState s = enabled();
        s.cfg.converge_bits = 0.5f;
        s.cfg.converge_window = 1;
        s.cfg.min_tokens = 12;
        check(!s.observe(1, 0.0f) && s.reason == EntropyStopReason::None,
              "one low row under ent_min does not converge");
    }
    {   // wandering: a long run of high rows
        EntropyStopState s = enabled();
        s.cfg.wandering_bits = 3.5f;
        s.cfg.wandering_window = 20;
        s.cfg.min_tokens = 12;
        bool hit = false;
        for (int i = 0; i < 19; ++i) hit = s.observe(i, 4.0f);
        check(!hit, "nineteen high rows do not wander yet");
        hit = s.observe(20, 4.0f);
        check(hit && s.reason == EntropyStopReason::Wandering, "the twentieth high row wanders");
    }
    {   // the 8-gram loop: a repeating window crosses the repeat rate
        EntropyStopState s = enabled();
        bool hit = false;
        for (int i = 0; i < 16; ++i) hit = s.observe(i % 8, 1.0f);
        check(!hit, "one repetition is not a loop yet");
        for (int i = 16; i < 24 && !hit; ++i) hit = s.observe(i % 8, 1.0f);
        check(hit && s.reason == EntropyStopReason::Loop, "the second repetition loops");
    }
    {   // priority: a window that is a repeat, low AND high at once reports the loop
        EntropyStopState s = enabled(0.10f);
        s.cfg.converge_bits = 2.0f;
        s.cfg.converge_window = 16;
        s.cfg.min_tokens = 16;
        s.cfg.wandering_bits = 1.0f;
        s.cfg.wandering_window = 16;
        bool hit = false;
        for (int i = 0; i < 16; ++i) hit = s.observe(i % 8, 1.5f);
        check(hit && s.reason == EntropyStopReason::Loop,
              "the loop outranks convergence and wandering");
    }
    {   // the ring wraps past 512 tokens and a loop that starts inside it still fires
        EntropyStopState s = enabled(0.001f);
        s.cfg.converge_bits = 0.0f;
        s.cfg.wandering_bits = 6.0f;
        bool hit = false;
        for (int i = 0; i < 600 && !hit; ++i) hit = s.observe(i, 5.0f);
        check(!hit, "600 distinct tokens never loop");
        check(s.tokens.size() <= 512, "the ring stays bounded past 512 tokens");
        const int32_t head = s.tokens[s.tokens.size() - 8];
        for (int k = 0; k < 8 && !hit; ++k) hit = s.observe(head + k, 5.0f);
        check(hit && s.reason == EntropyStopReason::Loop, "a loop after the wraparound fires");
    }
    {   // the natural end id ends the reasoning: the stop stops observing from there
        EntropyStopState s = enabled();
        s.cfg.end_token_id = 77;
        s.cfg.converge_bits = 0.5f;
        s.cfg.converge_window = 1;
        s.cfg.min_tokens = 1;
        check(!s.observe(1, 4.0f), "a reasoning token does not end it");
        check(!s.observe(77, 0.0f), "the end id itself does not stop");
        check(s.finished_reasoning, "the end id marks the reasoning finished");
        check(!s.observe(2, 0.0f) && s.tokens_in_reasoning == 1,
              "a token after the end id is not observed");
    }
    {   // the negative controls
        EntropyStopState off;
        bool hit = false;
        for (int i = 0; i < 64; ++i) hit = off.observe(i, 0.0f);
        check(!hit && off.reason == EntropyStopReason::None, "a disabled config never triggers");

        EntropyStopState s = enabled();
        s.cfg.converge_bits = 0.5f;
        s.cfg.converge_window = 3;
        s.cfg.min_tokens = 3;
        check(!s.observe(1, 0.4f) && !s.observe(2, 0.4f), "two low rows do not converge");
        check(!s.observe(3, 4.0f), "a non-matching row resets the streak");
        check(!s.observe(4, 0.4f) && !s.observe(5, 0.4f), "a rebuilt streak under the window does not converge");
        check(s.reason == EntropyStopReason::None, "no premature trigger across the reset");
        check(s.observe(6, 0.4f) && s.reason == EntropyStopReason::Converged,
              "the third low row of a full streak converges");
    }
    {   // the DONE/BDONE telemetry suffix: empty when disabled, the fields when enabled
        EntropyStopState off;
        check(strata::core::entropy_stop_suffix(off).empty(), "a disabled request emits no suffix");
        EntropyStopState on = enabled();
        (void) on.observe(9, 2.0f);
        const std::string sfx = strata::core::entropy_stop_suffix(on);
        check(sfx.rfind(" ent_reason=", 0) == 0 && sfx.find(" ent_tokens=1 ") != std::string::npos &&
                  sfx.find(" ent_mean=") != std::string::npos && sfx.find(" ent_last=") != std::string::npos &&
                  sfx.find(" ent_rep=") != std::string::npos,
              "the suffix carries the reason, the count and the entropy fields");
    }

    std::printf(failures == 0 ? "ALL PASS\n" : "%d FAILURE(S)\n", failures);
    return failures == 0 ? 0 : 1;
}
