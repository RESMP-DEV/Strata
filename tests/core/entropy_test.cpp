// tests/core/entropy_test.cpp - the per-token entropy of a distribution, against analytic values.
//
// The engine writes these numbers per token (STRATA_ENTROPY), so the pure function behind them is checked here
// with the values a textbook gives: the uniform row (H = log2 V), a point mass (H = 0), a two-outcome row
// (p = 1/4, 3/4) and a skewed row (p = 1/(1+e), 1/(1+e^-1)).
#include "strata/core/entropy.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {
int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "entropy_test: FAIL %s\n", what);
        ++failures;
    }
}

/// An absolute tolerance (for the rows whose expected value is 0).
void near(double got, double want, double tol, const char* what) {
    if (!(std::fabs(got - want) <= tol)) {
        std::fprintf(stderr, "entropy_test: FAIL %s: got %.12g, want %.12g (tol %.3g)\n", what, got, want, tol);
        ++failures;
    }
}

/// A relative tolerance.  The row's logits are floats, so a row built from log(3) carries the rounding of that
/// log (the probabilities move by ~4e-9): the tolerance has to hold it.
void near_rel(double got, double want, double tol, const char* what) {
    if (!(std::fabs(got - want) <= tol * std::fabs(want))) {
        std::fprintf(stderr, "entropy_test: FAIL %s: got %.12g, want %.12g (rel tol %.3g)\n", what, got, want, tol);
        ++failures;
    }
}

constexpr std::size_t kVocab = 248320;   // the 35B family's vocabulary
constexpr double kLog2V = 17.92184093707449;
}  // namespace

int main() {
    using strata::core::branching_factor;
    using strata::core::entropy_stats;
    using strata::core::normalized_entropy_bits;
    using strata::core::shannon_entropy_bits;
    using strata::core::top1_probability;

    // 1. the uniform row over the whole vocabulary: H = log2(V) bits, the normalized form 1, the branching factor V
    std::vector<float> uniform((size_t) kVocab, 0.0f);
    const strata::core::EntropyStats u = entropy_stats(uniform.data(), uniform.size());
    near_rel(u.h_bits, kLog2V, 1e-11, "uniform H = log2(V)");
    near_rel(u.h_norm, 1.0, 1e-11, "uniform H_norm = 1");
    near_rel(u.branching, (double) kVocab, 1e-9, "uniform branching = V");
    near_rel(u.p_top1, 1.0 / (double) kVocab, 1e-12, "uniform p_top1 = 1/V");
    near_rel(shannon_entropy_bits(uniform.data(), uniform.size()), kLog2V, 1e-11, "uniform shannon_entropy_bits");
    near_rel(normalized_entropy_bits(uniform.data(), uniform.size()), 1.0, 1e-11, "uniform normalized_entropy_bits");
    near_rel(top1_probability(uniform.data(), uniform.size()), 1.0 / (double) kVocab, 1e-12, "uniform top1_probability");

    // 2. a point mass: H = 0, the branching factor 1, p_top1 = 1
    std::vector<float> onehot((size_t) kVocab, -1e30f);
    onehot[0] = 0.0f;
    const strata::core::EntropyStats o = entropy_stats(onehot.data(), onehot.size());
    near(o.h_bits, 0.0, 0.0, "one-hot H = 0");
    near(o.h_norm, 0.0, 0.0, "one-hot H_norm = 0");
    near(o.branching, 1.0, 1e-12, "one-hot branching = 1");
    near(o.p_top1, 1.0, 1e-12, "one-hot p_top1 = 1");
    // a one-hot row written with -inf (a banned token) gives the same distribution
    std::vector<float> onehot_inf((size_t) kVocab, -INFINITY);
    onehot_inf[7] = 0.0f;
    near(entropy_stats(onehot_inf.data(), onehot_inf.size()).h_bits, 0.0, 0.0, "one-hot (-inf) H = 0");

    // 3. two outcomes with p = (1/4, 3/4): H = -(1/4 log2 1/4 + 3/4 log2 3/4) = 0.8112781244591328 bits
    const std::vector<float> two = {0.0f, (float) std::log(3.0)};
    const strata::core::EntropyStats t = entropy_stats(two.data(), two.size());
    near_rel(t.h_bits, 0.8112781244591328, 1e-7, "two-outcome H");
    near_rel(t.h_norm, 0.8112781244591328, 1e-7, "two-outcome H_norm (log2 2 = 1)");
    near_rel(t.branching, 1.7547653506033232, 1e-7, "two-outcome branching = 2^H");
    near_rel(t.p_top1, 0.75, 1e-7, "two-outcome p_top1 = 3/4");
    near_rel(branching_factor(0.8112781244591328), 1.7547653506033232, 1e-12, "branching_factor(0.811278...)");
    near_rel(branching_factor(kLog2V), (double) kVocab, 1e-12, "branching_factor(log2 V) = V");

    // 4. a skewed row: p = (0.7310585786300049, 0.2689414213699951), H = 0.8399415379831693 bits
    const std::vector<float> skew = {0.0f, -1.0f};
    const strata::core::EntropyStats s = entropy_stats(skew.data(), skew.size());
    near_rel(s.h_bits, 0.8399415379831693, 1e-12, "skewed H");
    near_rel(s.p_top1, 0.7310585786300049, 1e-12, "skewed p_top1");
    check(s.h_norm > 0.0 && s.h_norm < 1.0, "skewed H_norm is in (0, 1)");

    // 5. the normalized form is in [0, 1] for every row, and the row's entropy does not depend on a shift
    check(o.h_norm >= 0.0 && o.h_norm <= 1.0, "one-hot H_norm in [0, 1]");
    check(t.h_norm >= 0.0 && t.h_norm <= 1.0, "two-outcome H_norm in [0, 1]");
    check(u.h_norm >= 0.0 && u.h_norm <= 1.0, "uniform H_norm in [0, 1]");
    std::vector<float> shifted = skew;
    for (float& v : shifted) v += 1024.0f;   // a power of two: the shift is exact in float
    near_rel(entropy_stats(shifted.data(), shifted.size()).h_bits, 0.8399415379831693, 1e-12, "the shift does not move H");

    // 6. a banned token carries no mass: the row without it gives the same distribution
    const std::vector<float> two_banned = {0.0f, (float) std::log(3.0), -INFINITY};
    near_rel(entropy_stats(two_banned.data(), two_banned.size()).h_bits, 0.8112781244591328, 1e-7, "a banned token adds no mass");

    // 7. the edges: one token, no token, and a row without a finite entry
    const std::vector<float> single = {1.25f};
    const strata::core::EntropyStats one = entropy_stats(single.data(), single.size());
    near(one.h_bits, 0.0, 0.0, "a one-token row has H = 0");
    near(one.h_norm, 0.0, 0.0, "a one-token row has H_norm = 0");
    near(one.p_top1, 1.0, 1e-12, "a one-token row has p_top1 = 1");
    near(entropy_stats(nullptr, 0).h_bits, 0.0, 0.0, "an empty row has H = 0");
    near(entropy_stats(two.data(), 0).h_bits, 0.0, 0.0, "a row of length 0 has H = 0");
    const std::vector<float> all_banned = {-INFINITY, -INFINITY};
    near(entropy_stats(all_banned.data(), all_banned.size()).h_bits, 0.0, 0.0, "a row without a finite entry has H = 0");
    near(entropy_stats(all_banned.data(), all_banned.size()).p_top1, 0.0, 0.0, "a row without a finite entry has p_top1 = 0");

    if (failures != 0) {
        std::fprintf(stderr, "entropy_test: %d check(s) failed\n", failures);
        return 1;
    }
    std::puts("entropy_test: passed (uniform, point mass, two-outcome, skewed, banned tokens, edges)");
    return 0;
}
