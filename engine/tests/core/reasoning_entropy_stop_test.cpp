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
using strata::core::parse_ent_stop_value;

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
    {   // convergence: four low rows in a row, no earlier than ent_min tokens
        EntropyStopState s = enabled();
        s.cfg.converge_bits = 0.5f;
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
