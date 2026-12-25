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
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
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
    float converge_bits = 0.50f;    ///< ent_cb: a row at or below this is "low"
    int converge_window = 4;        ///< ent_cw: low rows in a row before Converged
    int min_tokens = 12;            ///< ent_min: no Converged before this many tokens
    float wandering_bits = 3.50f;   ///< ent_wb: a row at or above this is "high"
    int wandering_window = 20;      ///< ent_ww: high rows in a row before Wandering
    float repeat_threshold = 0.15f; ///< ent_rep: 8-gram duplicate rate before Loop
};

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
    // The 8-gram bookkeeping behind last_repeat_rate: one hash a window, kept current as
    // the ring grows (the duplicate windows are counted once, not re-scanned per token).
    std::unordered_set<std::uint64_t> seen;
    int dup_windows = 0;

    // The tokens the tests look at.  Bounded: the reasoning may run for
    // thousands of tokens, and an 8-gram repeat only needs a short past.
    // When it outgrows 512, the oldest 256 go.
    std::vector<int32_t> tokens;

    EntropyStopState() = default;
    explicit EntropyStopState(const EntropyStopConfig& c) : cfg(c) {}

    float mean_entropy() const {
        return tokens_in_reasoning > 0 ? (float) (entropy_sum / (double) tokens_in_reasoning) : 0.0f;
    }

    /// The bookkeeping over the ring's current 8-grams, rebuilt when the ring wrapped.
    void reindex_ngrams() {
        seen.clear();
        dup_windows = 0;
        const int n = (int) tokens.size();
        for (int end = 8; end <= n; ++end)
            if (!seen.insert(ngram_hash(tokens, end)).second) ++dup_windows;
    }

    /// FNV-1a over the 8 tokens ending at `end` (exclusive).
    static std::uint64_t ngram_hash(const std::vector<int32_t>& t, int end) {
        std::uint64_t h = 1469598103934665603ull;
        for (int k = end - 8; k < end; ++k) {
            h ^= (std::uint64_t) (std::uint32_t) t[(size_t) k];
            h *= 1099511628211ull;
        }
        return h;
    }

    /// The 8-token n-gram duplicate rate over the ring: 0 before 16 tokens
    /// (no 8-gram can repeat), else duplicate windows / (n - 7).
    float ngram_repeat_rate() const {
        const int n = (int) tokens.size();
        if (n < 16) return 0.0f;
        return (float) ((double) dup_windows / (double) (n - 7));
    }

    /// One committed token and its row's entropy in bits.  True iff a stop
    /// fired (and `reason` says which).
    bool observe(int32_t token_id, float h_bits) {
        if (!cfg.enabled || finished_reasoning || reason != EntropyStopReason::None) return false;
        if (cfg.end_token_id >= 0 && token_id == cfg.end_token_id) {
            finished_reasoning = true;   // the model ended the reasoning itself
            return false;
        }
        tokens.push_back(token_id);
        if (tokens.size() > 512) {
            tokens.erase(tokens.begin(), tokens.begin() + 256);   // the ring wrapped: the index is rebuilt over what is left
            reindex_ngrams();
        } else if ((int) tokens.size() >= 8) {
            if (!seen.insert(ngram_hash(tokens, (int) tokens.size())).second) ++dup_windows;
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
