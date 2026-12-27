#pragma once
// include/strata/core/entropy.hpp - the per-token Shannon entropy of a model's own distribution.
//
// The distribution is the model's, not the sampling policy's: the raw logits row, softmaxed at temperature 1,
// before any penalty, top-k, top-p or min-p cut.  Four numbers come out of one row:
//
//   H          -sum_i p_i log2 p_i, in bits per token (0 for a point mass, log2(V) for the uniform row);
//   H_norm     H / log2(V): 1 for the uniform distribution over V tokens, 0 for a point mass;
//   branching  2^H: the effective number of equally likely outcomes (the perplexity of the row);
//   p_top1     the probability of the most likely token.
//
// Entropy alone cannot tell a committed token from a repeated one: a flat row and a sharp row can have the same
// H once the vocabulary changes, so the branching factor and p_top1 travel with it.
//
// The functions are pure and host-only (cmath and the standard library, no CUDA, no engine dependency), so the
// numbers can be checked against analytic values in a unit test.

#include <cmath>
#include <cstddef>

namespace strata::core {

/// The entropy of one distribution, in the four forms a trace writes.
struct EntropyStats {
    double h_bits = 0.0;      ///< H = -sum_i p_i log2 p_i, in bits per token.
    double h_norm = 0.0;      ///< H / log2(n): 1 for the uniform distribution over n tokens, 0 for a point mass.
    double branching = 1.0;   ///< 2^H: the effective number of equally likely outcomes.
    double p_top1 = 0.0;      ///< The probability of the most likely token.
};

namespace detail {
/// The softmax denominator of a logits row: the sum of exp(x - max) over its finite entries.  `max_logit` gets the
/// largest finite entry (0 when the row has none).  A non-finite entry carries no probability mass: a banned token
/// (-inf) is excluded from the distribution and a NaN is treated the same way.
inline double softmax_sum(const float* logits, std::size_t n, double& max_logit) {
    max_logit = 0.0;
    std::size_t finite = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = (double) logits[i];
        if (!std::isfinite(x)) continue;
        ++finite;
        if (finite == 1 || x > max_logit) max_logit = x;
    }
    if (finite == 0) return 0.0;
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = (double) logits[i];
        if (!std::isfinite(x)) continue;
        sum += std::exp(x - max_logit);
    }
    return sum;
}
}  // namespace detail

/// The entropy of the row's distribution in all four forms.  The row is read three times (the largest logit, the
/// softmax denominator, the sum of p_i log2 p_i): every term is taken from log2 p_i = (x_i - max - log S) / ln 2,
/// so no term is ever formed from a rounded probability.
inline EntropyStats entropy_stats(const float* logits, std::size_t n) {
    EntropyStats s;
    if (logits == nullptr || n == 0) return s;
    double mx = 0.0;
    const double sum = detail::softmax_sum(logits, n, mx);
    if (!(sum > 0.0)) return s;   // no finite entry: the row has no distribution
    const double ln2 = 0.69314718055994530942;
    const double log_sum = std::log(sum);
    const double inv = 1.0 / sum;
    double h = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = (double) logits[i];
        if (!std::isfinite(x)) continue;
        const double p = std::exp(x - mx) * inv;
        if (!(p > 0.0)) continue;
        h -= p * ((x - mx) - log_sum) / ln2;   // log2 p_i
    }
    s.h_bits = h > 0.0 ? h : 0.0;
    s.h_norm = n > 1 ? s.h_bits / (std::log((double) n) / ln2) : 0.0;
    s.branching = std::exp2(s.h_bits);
    s.p_top1 = inv;   // the most likely token: exp(max - logsumexp) = 1 / S
    return s;
}

/// The Shannon entropy of the row's distribution, in bits per token.
inline double shannon_entropy_bits(const float* logits, std::size_t n) { return entropy_stats(logits, n).h_bits; }

/// The Shannon entropy of the row's distribution, normalized by log2(n): 1 for the uniform row, 0 for a point mass.
inline double normalized_entropy_bits(const float* logits, std::size_t n) { return entropy_stats(logits, n).h_norm; }

/// The probability of the row's most likely token.
inline double top1_probability(const float* logits, std::size_t n) { return entropy_stats(logits, n).p_top1; }

/// The effective branching factor 2^H of an entropy given in bits: the number of equally likely outcomes that
/// carry the same uncertainty.
inline double branching_factor(double h_bits) { return std::exp2(h_bits); }

}  // namespace strata::core
