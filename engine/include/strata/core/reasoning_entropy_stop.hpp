#pragma once
// include/strata/core/reasoning_entropy_stop.hpp - opt-in reasoning early stop.
//
// While a model reasons, the per-token Shannon entropy of its own next-token
// distribution (core/entropy.hpp) falls as it settles on a conclusion, rises
// when it loses the thread, and an 8-token n-gram that repeats is the shape of
// a loop.  This is the request's state for those three tests: opt-in
// (GEN ent_stop=1[:end_id]), off the default path, and a pure host structure
// so the rules can be unit-tested without an engine.
//
// The row's entropy is computed where the logits live: on the device beside
// the #879 guard's scan for a verify window (core/verify.cpp), or from the
// read-back logits in the plain per-token loop.  Only committed tokens are
// observed: a speculative draft row the verdict rejected is never fed here.
//
// `end_token_id`: the id the server names (ent_stop=1:<id>).  The moment the
// model emits it naturally the reasoning is over and the stop never fires
// again, so the final answer's tokens cannot trip it.

#include <atomic>
#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <unordered_set>
#include <vector>

namespace strata::core {

enum class EntropyStopReason { None, Loop, Converged, Wandering };

inline const char* to_cstr(EntropyStopReason r) {
    switch (r) {
        case EntropyStopReason::Loop: return "loop";
        case EntropyStopReason::Converged: return "converged";
        case EntropyStopReason::Wandering: return "wandering";
        case EntropyStopReason::None: break;
    }
    return "none";
}

struct EntropyStopConfig {
    bool enabled = false;
    int32_t end_token_id = -1;      ///< ent_stop=1:<id>: the id that ends the reasoning
    float converge_bits = 0.50f;    ///< ent_cb: legacy hold-stop low-entropy threshold (off when converge_window == 0)
    int converge_window = 0;        ///< ent_cw: 0 disables hard-stop hold so mathematical logit intervention runs in-band
    int min_tokens = 128;           ///< ent_min: synced with min_think_tokens
    float wandering_bits = 3.50f;   ///< ent_wb: legacy hold-stop high-entropy threshold (off when wandering_window == 0)
    int wandering_window = 0;       ///< ent_ww: 0 disables hard-stop hold so mathematical logit intervention runs in-band
    float repeat_threshold = 0.15f; ///< ent_rep: 8-gram duplicate rate before Loop
    // GEN ent_* thinking intervention: a bounded logit-level penalty on marker
    // tokens, scaled by normalized entropy.  No string is injected anywhere.
    float lambda_max = 2.0f;        ///< ent_lambda
    int min_think_tokens = 128;     ///< ent_min
    int ramp_tokens = 128;          ///< ent_ramp
    float entropy_threshold = 0.35f; ///< ent_eth
    float entropy_gamma = 1.0f;     ///< ent_gamma
    float tool_error_backoff = 0.5f; ///< ent_tback
    bool tool_error = false;        ///< ent_terr: the last tool call errored (the penalty backs off)
    int loop_ngram = 8;             ///< ent_lngram
    float loop_repeat_threshold = 0.15f; ///< ent_rep
    std::vector<int32_t> marker_token_ids; ///< ent_markers
    int32_t vocab_size = 0;         ///< set from n_vocab before decode
};

struct InterventionTelemetry {
    float entropy_bits = 0.0f;
    float normalized_entropy = 0.0f;
    float penalty = 0.0f;
    bool applied = false;
    const char* reason = "none";
};

/// GEN ent_markers=<csv>: non-negative int32 ids, comma-separated.  An empty
/// string clears; anything malformed leaves `out` untouched and returns false.
inline bool parse_marker_token_ids(const char* value, std::vector<int32_t>* out) {
    if (out == nullptr) return false;
    if (value == nullptr) return false;
    if (value[0] == '\0') {
        out->clear();
        return true;
    }
    std::vector<int32_t> parsed;
    const char* p = value;
    for (;;) {
        char* e = nullptr;
        errno = 0;
        const long long id = std::strtoll(p, &e, 10);
        if (e == p || errno == ERANGE || id < 0 || id > std::numeric_limits<int32_t>::max())
            return false;
        parsed.push_back((int32_t) id);
        if (*e == '\0') break;
        if (*e != ',') return false;
        p = e + 1;
        if (*p == '\0') return false;   // a trailing comma is malformed
    }
    *out = std::move(parsed);
    return true;
}

/// The exact `thinking_intervention.py` penalty math (host mirror).  It never
/// injects text; the caller subtracts `penalty` from marker logits only.
inline InterventionTelemetry compute_intervention_penalty(const EntropyStopConfig& cfg,
                                                          float entropy_bits, int32_t vocab_size,
                                                          bool in_think, int think_tokens,
                                                          bool tool_error = false) {
    InterventionTelemetry tel;
    tel.entropy_bits = entropy_bits;
    // `thinking_intervention.py` computes h_norm before any gate, so the
    // telemetry carries it on the outside_think / below_min_think rows too.
    const double h_norm = vocab_size > 1
        ? (double) entropy_bits / std::log2((double) vocab_size)
        : 0.0;
    if (vocab_size > 1) tel.normalized_entropy = (float) h_norm;
    if (!in_think) {
        tel.reason = "outside_think";
        return tel;
    }
    if (think_tokens < cfg.min_think_tokens) {
        tel.reason = "below_min_think";
        return tel;
    }
    if (vocab_size <= 1) {
        tel.reason = "invalid_vocab";
        return tel;
    }
    if (h_norm <= (double) cfg.entropy_threshold) {
        tel.reason = "below_entropy_gate";
        return tel;
    }
    const double ramp = cfg.ramp_tokens > 0
        ? std::min(1.0, (double) (think_tokens - cfg.min_think_tokens) / (double) cfg.ramp_tokens)
        : 1.0;
    double penalty = (double) cfg.lambda_max * std::pow(h_norm, (double) cfg.entropy_gamma) * ramp;
    if (tool_error) penalty *= (double) cfg.tool_error_backoff;
    penalty = std::min((double) cfg.lambda_max, std::max(0.0, penalty));
    if (penalty <= 0.0) {
        tel.reason = "zero_penalty";
        return tel;
    }
    tel.penalty = (float) penalty;
    tel.applied = true;
    tel.reason = "marker_penalty";
    return tel;
}

/// Compute the penalty and subtract it, in place, from every in-range marker
/// bias/logit.  All other entries are untouched.
inline InterventionTelemetry apply_thinking_intervention_to_bias(const EntropyStopConfig& cfg,
                                                                 float entropy_bits,
                                                                 int32_t vocab_size, bool in_think,
                                                                 int think_tokens,
                                                                 std::vector<float>& logit_bias,
                                                                 bool tool_error = false) {
    InterventionTelemetry tel =
        compute_intervention_penalty(cfg, entropy_bits, vocab_size, in_think, think_tokens, tool_error);
    if (tel.applied) {
        size_t adjusted = 0;
        for (const int32_t id : cfg.marker_token_ids)
            if (id >= 0 && (size_t) id < logit_bias.size()) {
                logit_bias[(size_t) id] -= tel.penalty;
                ++adjusted;
            }
        if (adjusted == 0) tel.applied = false;   // nothing was actually adjusted
    }
    return tel;
}

/// The reference repetition detector (`thinking_intervention.py`): the rate of
/// n-gram occurrences that belong to a slice seen more than once, over exact
/// token slices (no hashing), independent of entropy.
inline bool detect_repetition_loop(const std::vector<int32_t>& tokens, int ngram = 8,
                                   float threshold = 0.15f) {
    if (ngram <= 0 || (int) tokens.size() < ngram) return false;
    std::map<std::vector<int32_t>, int> counts;
    int repeats = 0;
    const int total = (int) tokens.size() - ngram + 1;
    for (int i = 0; i < total; ++i) {
        ++counts[std::vector<int32_t>(tokens.begin() + i, tokens.begin() + i + ngram)];
    }
    for (const auto& c : counts)
        if (c.second > 1) repeats += c.second;
    return total > 0 && (float) ((double) repeats / (double) total) >= threshold;
}

struct EntropyStopState {
    EntropyStopConfig cfg;
    int tokens_in_reasoning = 0;
    int low_streak = 0;
    int high_streak = 0;
    double entropy_sum = 0.0;
    float last_h_bits = 0.0f;
    float last_repeat_rate = 0.0f;
    bool finished_reasoning = false;
    EntropyStopReason reason = EntropyStopReason::None;
    // The marker-penalty evidence for this request (the wire suffix stays the
    // early-stop fields; these are read by tests and the decode loops).
    bool tool_error = false;
    float last_penalty = 0.0f;
    float max_penalty = 0.0f;
    double penalty_sum = 0.0;
    int applied_count = 0;
    InterventionTelemetry last_telemetry;
    // The decode wiring's identity for the marker bias: the last penalty it
    // pushed (0 before anything was pushed) and the request's untouched bias.
    float pushed_penalty = 0.0f;
    std::vector<float> base_bias;
    // The n-gram (cfg.loop_ngram, default 8) bookkeeping behind last_repeat_rate: one hash a window, kept current as
    // the ring grows (the duplicate windows are counted once, not re-scanned per token).
    std::unordered_set<std::uint64_t> seen;
    int dup_windows = 0;

    // The tokens the tests look at.  Bounded: the reasoning may run for
    // thousands of tokens, and an 8-gram repeat only needs a short past.
    // When it outgrows 512, the oldest 256 go.
    std::vector<int32_t> tokens;

    EntropyStopState() = default;
    explicit EntropyStopState(const EntropyStopConfig& c) : cfg(c), tool_error(c.tool_error) {}

    float mean_entropy() const {
        return tokens_in_reasoning > 0 ? (float) (entropy_sum / (double) tokens_in_reasoning) : 0.0f;
    }

    /// The bookkeeping over the ring's current n-grams, rebuilt when the ring wrapped.
    void reindex_ngrams() {
        seen.clear();
        dup_windows = 0;
        const int g = cfg.loop_ngram;
        if (g <= 0) return;
        const int n = (int) tokens.size();
        for (int end = g; end <= n; ++end)
            if (!seen.insert(ngram_hash(tokens, end, g)).second) ++dup_windows;
    }

    /// FNV-1a over the `ngram` tokens ending at `end` (exclusive).
    static std::uint64_t ngram_hash(const std::vector<int32_t>& t, int end, int ngram = 8) {
        std::uint64_t h = 1469598103934665603ull;
        for (int k = end - ngram; k < end; ++k) {
            h ^= (std::uint64_t) (std::uint32_t) t[(size_t) k];
            h *= 1099511628211ull;
        }
        return h;
    }

    /// The n-gram duplicate rate over the ring: 0 before 2*ngram tokens
    /// (no n-gram can repeat), else duplicate windows / (n - ngram + 1).
    float ngram_repeat_rate() const {
        const int g = cfg.loop_ngram;
        const int n = (int) tokens.size();
        if (g <= 0 || n < 2 * g) return 0.0f;
        return (float) ((double) dup_windows / (double) (n - g + 1));
    }

    /// One committed token and its row's entropy in bits.  True iff a stop
    /// fired (and `reason` says which).  The marker penalty is bookkeeping, not
    /// a stop: the decode loop turns the latest telemetry into a base-bias
    /// delta and never lets it accumulate or inject any token.
    bool observe(int32_t token_id, float h_bits) {
        if (!cfg.enabled || finished_reasoning || reason != EntropyStopReason::None) return false;
        if (cfg.end_token_id >= 0 && token_id == cfg.end_token_id) {
            finished_reasoning = true;   // the model ended the reasoning itself
            last_telemetry = InterventionTelemetry{};
            last_telemetry.entropy_bits = h_bits;
            last_telemetry.reason = "outside_think";
            return false;
        }
        tokens.push_back(token_id);
        if (tokens.size() > 512) {
            tokens.erase(tokens.begin(), tokens.begin() + 256);   // the ring wrapped: the index is rebuilt over what is left
            reindex_ngrams();
        } else if (cfg.loop_ngram > 0 && (int) tokens.size() >= cfg.loop_ngram) {
            if (!seen.insert(ngram_hash(tokens, (int) tokens.size(), cfg.loop_ngram)).second) ++dup_windows;
        }
        ++tokens_in_reasoning;
        entropy_sum += (double) h_bits;
        last_h_bits = h_bits;
        low_streak = h_bits <= cfg.converge_bits ? low_streak + 1 : 0;
        high_streak = h_bits >= cfg.wandering_bits ? high_streak + 1 : 0;
        last_repeat_rate = ngram_repeat_rate();
        if (cfg.repeat_threshold > 0.0f && last_repeat_rate >= cfg.repeat_threshold)
            reason = EntropyStopReason::Loop;   // (1) a loop is the strongest evidence
        else if (cfg.converge_window > 0 && tokens_in_reasoning >= cfg.min_tokens && low_streak >= cfg.converge_window)
            reason = EntropyStopReason::Converged;
        else if (cfg.wandering_window > 0 && high_streak >= cfg.wandering_window)
            reason = EntropyStopReason::Wandering;
        last_telemetry = compute_intervention_penalty(cfg, h_bits, cfg.vocab_size, true,
                                                      tokens_in_reasoning, tool_error);
        last_penalty = last_telemetry.penalty;
        if (last_telemetry.applied) {
            ++applied_count;
            penalty_sum += (double) last_penalty;
            max_penalty = std::max(max_penalty, last_penalty);
        }
        return reason != EntropyStopReason::None;
    }
};

/// GEN ent_stop=<value>: "1" enables the stop; "1:<id>" also names the id that
/// ends the reasoning.  Anything else is malformed and leaves the stop off.
inline bool parse_ent_stop_value(const char* value, long long* end_token_id) {
    if (end_token_id != nullptr) *end_token_id = -1;
    if (value == nullptr || value[0] != '1') return false;
    if (value[1] == '\0') return true;
    if (value[1] != ':') return false;
    char* e = nullptr;
    errno = 0;
    const long long id = std::strtoll(value + 2, &e, 10);
    if (e == value + 2 || e == nullptr || *e != '\0' || errno == ERANGE ||
        id < 0 || id > std::numeric_limits<int32_t>::max()) return false;
    if (end_token_id != nullptr) *end_token_id = id;
    return true;
}

// The device bridge, defined in core/verify.cpp: the mapped host rows the last
// window's device scan (logits_entropy_rows) wrote, one float a row at 4-float
// stride.  `verifier` is the Verifier the window ran on; `row` its row.
void set_entropy_stop_device_active(bool on);
void entropy_stop_device_begin();
void entropy_stop_device_end();
bool verify_entropy_row_bits(const void* verifier, int row, float* out_bits);

/// A live GEN request's stop owns one scan lease.  Transfer it to a BGEN slot;
/// otherwise destruction releases it on every request exit (including ERR/continue).
class EntropyStopDeviceLease {
public:
    explicit EntropyStopDeviceLease(const EntropyStopConfig& cfg) {
        if (cfg.enabled) {
            entropy_stop_device_begin();
            held_ = true;
        }
    }
    ~EntropyStopDeviceLease() { release(); }
    EntropyStopDeviceLease(const EntropyStopDeviceLease&) = delete;
    EntropyStopDeviceLease& operator=(const EntropyStopDeviceLease&) = delete;
    void release() {
        if (held_) {
            entropy_stop_device_end();
            held_ = false;
        }
    }
private:
    bool held_ = false;
};

}  // namespace strata::core
