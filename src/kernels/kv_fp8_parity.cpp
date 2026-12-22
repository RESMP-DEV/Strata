// src/kernels/kv_fp8_parity.cpp - E4M3fn / E5M2 software codec and emulated FP8 KV parity + microbench.
//
// Host path (always compiled, no GPU required):
//   1. Exhaustive 256-entry LUT check for E4M3fn (`e4m3_to_f32`, `e4m3_to_f16`, `f32_to_e4m3`, all 65,536
//      `e4m3x2_to_h2` pairs, subnormals, 0x7F/0xFF NaN, RNE ties, saturation, and `ngram.cpp` parity);
//   2. Exhaustive 256-entry LUT check for E5M2 (`e5m2_to_f16` bit-shift, `e5m2_to_f32`, `f32_to_e5m2`, all
//      65,536 `e5m2x2_to_h2` pairs, subnormals, Inf/NaN, RNE single-step no-double-rounding);
//   3. Emulated FP8 KV quantize/dequantize error vs FP16 reference on synthetic Q/K/V vectors, including
//      outlier spikes comparing `kKvFp8` (E4M3fn + per-64 FP16 scale) vs `kKvInt8`.
//
// CUDA path (when compiled with STRATA_ENABLE_CUDA):
//   4. Scattered `kv_append_fp8_step`, `kv_append_fp8_steps`, `kv_append_fp8`, and `kv_gather_fp8_step`
//      bitwise against the host reference over a non-identity page table;
//   5. `qsa_decode_attn_step`, `qsa_decode_attn_batch`, and `qsa_prompt_attn_batch` parity vs FP32 reference;
//   6. `--bench`: L2-busting 32K context decode-shaped gather + attention bandwidth/latency benchmark.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/fp8_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa.hpp"

#ifdef STRATA_ENABLE_CUDA
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

float f32_from_bits(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float ref_e4m3_ldexp(int x, bool& is_nan) {
    const int s = (x >> 7) & 1;
    const int e = (x >> 3) & 15;
    const int m = x & 7;
    if (e == 15 && m == 7) {
        is_nan = true;
        return s ? -std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::quiet_NaN();
    }
    is_nan = false;
    const float mag = (e == 0) ? std::ldexp((float) m / 8.0f, -6) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
    return s ? -mag : mag;
}

float ref_e5m2_ldexp(int x, bool& is_nan, bool& is_inf) {
    const int s = (x >> 7) & 1;
    const int e = (x >> 2) & 31;
    const int m = x & 3;
    is_nan = false;
    is_inf = false;
    if (e == 31) {
        if (m == 0) {
            is_inf = true;
            return s ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
        }
        is_nan = true;
        return s ? -std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::quiet_NaN();
    }
    const float mag = (e == 0) ? std::ldexp((float) m / 4.0f, -14) : std::ldexp(1.0f + (float) m / 4.0f, e - 15);
    return s ? -mag : mag;
}

void test_e4m3_codec() {
    int bad = 0;
    for (int x = 0; x < 256; ++x) {
        bool is_nan = false;
        const float want = ref_e4m3_ldexp(x, is_nan);
        const float got = k::e4m3_to_f32((uint8_t) x);
        const uint16_t h16 = k::e4m3_to_f16((uint8_t) x);
        const float from_h16 = k::f32_from_f16(h16);
        if (is_nan) {
            if (!std::isnan(got) || (f32_bits(got) >> 31) != (uint32_t) (x >> 7)) ++bad;
            if ((h16 & 0x7FFFu) <= 0x7C00u || (h16 >> 15) != (uint32_t) (x >> 7)) ++bad;
        } else {
            if (f32_bits(got) != f32_bits(want)) ++bad;
            if (f32_bits(from_h16) != f32_bits(want)) ++bad;
            if (k::f32_to_e4m3(want) != (uint8_t) x) ++bad;
            if (k::f16_to_e4m3(h16) != (uint8_t) x) ++bad;
        }
        // Exact bitwise match with ngram.cpp's former Fp8Table rule (NaN -> signed 0)
        const float ngram_got = (x & 0x7Fu) == 0x7Fu ? ((x & 0x80u) ? -0.0f : 0.0f) : got;
        const float ngram_want = is_nan ? ((x & 0x80u) ? -0.0f : 0.0f) : want;
        if (f32_bits(ngram_got) != f32_bits(ngram_want)) ++bad;
    }
    for (uint32_t pair = 0; pair <= 0xFFFFu; ++pair) {
        const uint32_t got = k::e4m3x2_to_h2(pair);
        const uint32_t want = (uint32_t) k::e4m3_to_f16((uint8_t) (pair & 0xFFu)) |
                              ((uint32_t) k::e4m3_to_f16((uint8_t) (pair >> 8)) << 16);
        if (got != want) { ++bad; break; }
    }
    struct Case { float in; uint8_t want; const char* why; };
    const Case cases[] = {
        {0.0f, 0x00, "+0"},
        {-0.0f, 0x80, "-0"},
        {std::ldexp(1.0f, -10), 0x00, "subnormal tie-to-even -> 0"},
        {std::ldexp(1.0f, -10) * 1.0001f, 0x01, "just above 2^-10 -> min subnormal"},
        {std::ldexp(1.5f, -9), 0x02, "subnormal tie-to-even 1.5*2^-9 -> 2*2^-9"},
        {std::ldexp(2.5f, -9), 0x02, "subnormal tie-to-even 2.5*2^-9 -> 2*2^-9"},
        {std::ldexp(3.5f, -9), 0x04, "subnormal tie-to-even 3.5*2^-9 -> 4*2^-9"},
        {std::ldexp(7.5f, -9), 0x08, "subnormal carry to normal e=1,m=0"},
        {1.0625f, 0x38, "normal tie-to-even 1.0625 -> 1.0"},
        {1.1875f, 0x3A, "normal tie-to-even 1.1875 -> 1.25"},
        {432.0f, 0x7E, "tie-to-even 432 -> 448"},
        {448.0f, 0x7E, "max finite +448"},
        {-448.0f, 0xFE, "max finite -448"},
        {464.0f, 0x7E, "tie-to-even 464 -> 448 (a finite value never becomes NaN)"},
        {480.0f, 0x7E, "finite overflow 480 saturates to 448"},
        {1e30f, 0x7E, "above the grid saturates to +448"},
        {-1e30f, 0xFE, "above the grid, negative saturates to -448"},
        {1e-10f, 0x00, "+underflow -> +0"},
        {-1e-10f, 0x80, "-underflow -> -0"},
        {std::numeric_limits<float>::infinity(), 0x7F, "+inf -> +NaN"},
        {-std::numeric_limits<float>::infinity(), 0xFF, "-inf -> -NaN"},
        {std::numeric_limits<float>::quiet_NaN(), 0x7F, "+NaN -> 0x7F"},
        {f32_from_bits(0xFFC00001u), 0xFF, "-NaN -> 0xFF"},
    };
    for (const auto& c : cases) {
        const uint8_t got = k::f32_to_e4m3(c.in);
        if (got != c.want) {
            std::fprintf(stderr, "FAIL E4M3 case '%s': got 0x%02x want 0x%02x\n", c.why, got, c.want);
            ++bad;
        }
    }
    if (bad) ++g_fail;
    std::printf("  E4M3fn exhaustive 256-entry + 65536-pair + RNE/saturation: %s (%d failures)\n",
                bad ? "FAILED" : "OK", bad);
}

void test_e5m2_codec() {
    int bad = 0;
    for (int x = 0; x < 256; ++x) {
        bool is_nan = false, is_inf = false;
        const float want = ref_e5m2_ldexp(x, is_nan, is_inf);
        const uint16_t h16 = k::e5m2_to_f16((uint8_t) x);
        const float got = k::e5m2_to_f32((uint8_t) x);
        if (h16 != (uint16_t) (x << 8)) ++bad;
        if (is_nan) {
            if (!std::isnan(got) || (f32_bits(got) >> 31) != (uint32_t) (x >> 7)) ++bad;
            const uint8_t back = k::f32_to_e5m2(got);
            if ((back & 0x7Cu) != 0x7Cu || (back & 0x03u) == 0 || (back >> 7) != (x >> 7)) ++bad;
        } else {
            if (f32_bits(got) != f32_bits(want)) ++bad;
            if (k::f32_to_e5m2(want) != (uint8_t) x) ++bad;
            if (k::f16_to_e5m2(h16) != (uint8_t) x) ++bad;
        }
    }
    for (uint32_t pair = 0; pair <= 0xFFFFu; ++pair) {
        const uint32_t got = k::e5m2x2_to_h2(pair);
        const uint32_t want = (uint32_t) k::e5m2_to_f16((uint8_t) (pair & 0xFFu)) |
                              ((uint32_t) k::e5m2_to_f16((uint8_t) (pair >> 8)) << 16);
        if (got != want) { ++bad; break; }
    }
    struct Case { float in; uint8_t want; const char* why; };
    const Case cases[] = {
        {0.0f, 0x00, "+0"},
        {-0.0f, 0x80, "-0"},
        {std::ldexp(1.0f, -17), 0x00, "subnormal tie-to-even -> 0"},
        {std::ldexp(1.0f, -17) * 1.0001f, 0x01, "just above 2^-17 -> min subnormal"},
        {std::ldexp(1.5f, -16), 0x02, "subnormal tie-to-even 1.5*2^-16 -> 2*2^-16"},
        {std::ldexp(2.5f, -16), 0x02, "subnormal tie-to-even 2.5*2^-16 -> 2*2^-16"},
        {std::ldexp(3.5f, -16), 0x04, "subnormal carry to normal e=1,m=0"},
        {1.375f - std::ldexp(1.0f, -12), 0x3D, "no double rounding: 1.375 - 2^-12 -> 1.25 (0x3D)"},
        {1.375f, 0x3E, "normal tie-to-even 1.375 -> 1.5"},
        {57344.0f, 0x7B, "max finite +57344"},
        {61440.0f, 0x7C, "tie-to-even overflow 61440 -> +inf"},
        {1e30f, 0x7C, "finite overflow 1e30 -> +inf"},
        {-1e30f, 0xFC, "finite overflow -1e30 -> -inf"},
        {std::numeric_limits<float>::infinity(), 0x7C, "+inf -> 0x7C"},
        {-std::numeric_limits<float>::infinity(), 0xFC, "-inf -> 0xFC"},
        {std::numeric_limits<float>::quiet_NaN(), 0x7E, "+NaN -> 0x7E"},
        {f32_from_bits(0xFFC00001u), 0xFE, "-NaN -> 0xFE"},
    };
    for (const auto& c : cases) {
        const uint8_t got = k::f32_to_e5m2(c.in);
        if (got != c.want) {
            std::fprintf(stderr, "FAIL E5M2 case '%s': got 0x%02x want 0x%02x\n", c.why, got, c.want);
            ++bad;
        }
    }
    if (bad) ++g_fail;
    std::printf("  E5M2 exhaustive 256-entry + 65536-pair + RNE/no-double-round: %s (%d failures)\n",
                bad ? "FAILED" : "OK", bad);
}

void host_quant_fp8(const float* x64, uint8_t* codes64, uint16_t& sbits) {
    float amax = 0.0f;
    for (int t = 0; t < k::KV_FP8_GROUP; ++t) amax = std::fmax(amax, std::fabs(x64[t]));
    const float raw = amax / k::kE4M3Max;
    sbits = k::f16_from_f32(raw > 65504.0f ? 65504.0f : raw);
    const float sf = k::f32_from_f16(sbits);
    for (int t = 0; t < k::KV_FP8_GROUP; ++t) {
        codes64[t] = (sf > 0.0f && std::isfinite(sf)) ? k::f32_to_e4m3(x64[t] / sf) : 0;
    }
}

void host_quant_q8(const float* x64, int8_t* codes64, uint16_t& sbits) {
    float amax = 0.0f;
    for (int t = 0; t < k::KV_Q8_GROUP; ++t) amax = std::fmax(amax, std::fabs(x64[t]));
    sbits = k::f16_from_f32(amax / 127.0f);
    const float sf = k::f32_from_f16(sbits);
    for (int t = 0; t < k::KV_Q8_GROUP; ++t) {
        int q = (sf > 0.0f) ? (int) std::nearbyint(x64[t] / sf) : 0;
        codes64[t] = (int8_t) std::clamp(q, -127, 127);
    }
}

void test_host_kv_fp8_error_and_outliers() {
    const k::QsaShapes s = k::qsa_real_shapes();
    const uint64_t bpc = k::kv_fp8_bytes_per_cell(s);
    const uint64_t expected_bpc = (uint64_t) s.n_head_kv * s.head_dim * 2 +
                                  (uint64_t) s.n_head_kv * (s.head_dim / 64) * 4;
    if (bpc != expected_bpc) {
        std::fprintf(stderr, "FAIL kv_fp8_bytes_per_cell: got %llu want %llu\n",
                     (unsigned long long) bpc, (unsigned long long) expected_bpc);
        ++g_fail;
    }

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Normal / small / large / zero groups vs FP16 reference
    double max_rel_norm = 0.0;
    for (int grp = 0; grp < 256; ++grp) {
        float x[64];
        const float amp = (grp % 7 == 0) ? 1e-3f : (grp % 11 == 0 ? 40.0f : 1.0f);
        for (int t = 0; t < 64; ++t) x[t] = (grp == 0) ? 0.0f : nd(rng) * amp;
        uint8_t codes[64];
        uint16_t sb = 0;
        host_quant_fp8(x, codes, sb);
        const float sf = k::f32_from_f16(sb);
        double e2 = 0.0, r2 = 0.0;
        for (int t = 0; t < 64; ++t) {
            const uint16_t h_ref = k::f16_from_f32(x[t]);
            const uint16_t h_got = k::f16_from_f32(k::e4m3_to_f32(codes[t]) * sf);
            const float f_ref = k::f32_from_f16(h_ref);
            const float f_got = k::f32_from_f16(h_got);
            if (!std::isfinite(f_got)) { ++g_fail; }
            const double d = (double) f_got - (double) f_ref;
            e2 += d * d;
            r2 += (double) f_ref * (double) f_ref;
        }
        if (r2 > 0.0) max_rel_norm = std::max(max_rel_norm, std::sqrt(e2 / r2));
    }
    if (!(max_rel_norm < 0.06)) {
        std::fprintf(stderr, "FAIL normal group FP8 rel RMSE too large: %.4f\n", max_rel_norm);
        ++g_fail;
    }

    // Outlier spike comparison: 63 small values ~0.1 + 1 spike = 100.0 (where INT8 zeroes small values)
    double fp8_body_e2 = 0.0, int8_body_e2 = 0.0, body_r2 = 0.0;
    double fp8_total_e2 = 0.0, int8_total_e2 = 0.0, total_r2 = 0.0;
    for (int grp = 0; grp < 128; ++grp) {
        float x[64];
        for (int t = 0; t < 64; ++t) x[t] = nd(rng) * 0.1f;
        const int spike_idx = (int) (rng() % 64);
        x[spike_idx] = (grp & 1) ? -100.0f : 100.0f;
        uint8_t fp8_c[64]; uint16_t fp8_sb = 0;
        int8_t q8_c[64];   uint16_t q8_sb = 0;
        host_quant_fp8(x, fp8_c, fp8_sb);
        host_quant_q8(x, q8_c, q8_sb);
        const float fp8_sf = k::f32_from_f16(fp8_sb);
        const float q8_sf = k::f32_from_f16(q8_sb);
        for (int t = 0; t < 64; ++t) {
            const float f_ref = k::f32_from_f16(k::f16_from_f32(x[t]));
            const float f_fp8 = k::f32_from_f16(k::f16_from_f32(k::e4m3_to_f32(fp8_c[t]) * fp8_sf));
            const float f_q8 = k::f32_from_f16(k::f16_from_f32((float) q8_c[t] * q8_sf));
            const double dfp8 = (double) f_fp8 - (double) f_ref;
            const double dq8 = (double) f_q8 - (double) f_ref;
            fp8_total_e2 += dfp8 * dfp8;
            int8_total_e2 += dq8 * dq8;
            total_r2 += (double) f_ref * (double) f_ref;
            if (t != spike_idx) {
                fp8_body_e2 += dfp8 * dfp8;
                int8_body_e2 += dq8 * dq8;
                body_r2 += (double) f_ref * (double) f_ref;
            }
        }
    }
    const double fp8_body_rel = std::sqrt(fp8_body_e2 / body_r2);
    const double int8_body_rel = std::sqrt(int8_body_e2 / body_r2);
    const double fp8_tot_rel = std::sqrt(fp8_total_e2 / total_r2);
    const double int8_tot_rel = std::sqrt(int8_total_e2 / total_r2);
    if (!(fp8_body_rel < int8_body_rel * 0.25)) {
        std::fprintf(stderr, "FAIL outlier spike: FP8 body rel RMSE %.4f not < 0.25 * INT8 %.4f\n",
                     fp8_body_rel, int8_body_rel);
        ++g_fail;
    }
    std::printf("  Host KV-FP8 (%llu B/cell): normal max rel RMSE %.4f; outlier-spike non-spike rel RMSE FP8=%.4f vs INT8=%.4f (total FP8=%.4f vs INT8=%.4f)\n",
                (unsigned long long) bpc, max_rel_norm, fp8_body_rel, int8_body_rel, fp8_tot_rel, int8_tot_rel);
}

#ifdef STRATA_ENABLE_CUDA
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

std::vector<float> host_attention_fp32(const float* q, const float* k_deq, const float* v_deq,
                                       const int32_t* ids, int n_ids, const k::QsaShapes& s) {
    const int H = (int) s.n_head, HKV = (int) s.n_head_kv, D = (int) s.head_dim, G = H / HKV;
    const float scale = 1.0f / std::sqrt((float) D);
    std::vector<float> out((size_t) H * D, 0.0f);
    for (int h = 0; h < H; ++h) {
        const int kvh = h / G;
        std::vector<float> sc((size_t) n_ids);
        float mx = -INFINITY;
        for (int j = 0; j < n_ids; ++j) {
            const float* kr = k_deq + ((size_t) ids[j] * HKV + kvh) * D;
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += q[(size_t) h * D + d] * kr[d];
            sc[j] = dot * scale;
            mx = std::fmax(mx, sc[j]);
        }
        float l = 0.0f;
        for (int j = 0; j < n_ids; ++j) { sc[j] = std::exp(sc[j] - mx); l += sc[j]; }
        for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int j = 0; j < n_ids; ++j) {
                const float* vr = v_deq + ((size_t) ids[j] * HKV + kvh) * D;
                acc += sc[j] * vr[d];
            }
            out[(size_t) h * D + d] = l > 0.0f ? acc / l : 0.0f;
        }
    }
    return out;
}

int bench_cuda() {
    k::QsaShapes s = k::qsa_real_shapes();
    const int H = (int) s.n_head_kv, NH = (int) s.n_head, D = (int) s.head_dim, P = (int) s.page_size;
    const int G = D / k::KV_FP8_GROUP;
    const int ctx = 32768, pages = ctx / P;
    const long long rows = (long long) pages * H * P;
    const int max_ids = (int) k::qsa_selection_width(ctx, s);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> kf((size_t) rows * D), vf((size_t) rows * D);
    std::vector<int8_t> kq((size_t) rows * D), vq((size_t) rows * D);
    std::vector<uint16_t> ks((size_t) rows * G), vs((size_t) rows * G);
    for (size_t i = 0; i < kf.size(); ++i) {
        uint8_t b = (uint8_t) (rng() & 0xFF);
        if ((b & 0x7Fu) == 0x7Fu) b = (uint8_t) ((b & 0x80u) | 0x7Eu);   // valid finite E4M3fn codes
        kf[i] = b;
        kq[i] = (int8_t) b;
    }
    for (size_t i = 0; i < vf.size(); ++i) {
        uint8_t b = (uint8_t) (rng() & 0xFF);
        if ((b & 0x7Fu) == 0x7Fu) b = (uint8_t) ((b & 0x80u) | 0x7Eu);
        vf[i] = b;
        vq[i] = (int8_t) b;
    }
    for (auto& x : ks) x = (uint16_t) (0x3000 | (rng() & 0x3FF));
    for (auto& x : vs) x = (uint16_t) (0x3000 | (rng() & 0x3FF));
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = i;
    std::shuffle(table.begin(), table.end(), rng);
    std::vector<int32_t> ids(max_ids);
    for (auto& x : ids) x = (int32_t) (rng() % ctx);
    std::sort(ids.begin(), ids.end());

    uint8_t* d_kf = dalloc<uint8_t>(kf.size()); ck(cudaMemcpy(d_kf, kf.data(), kf.size(), cudaMemcpyHostToDevice), "up");
    uint8_t* d_vf = dalloc<uint8_t>(vf.size()); ck(cudaMemcpy(d_vf, vf.data(), vf.size(), cudaMemcpyHostToDevice), "up");
    int8_t* d_kq = dalloc<int8_t>(kq.size());   ck(cudaMemcpy(d_kq, kq.data(), kq.size(), cudaMemcpyHostToDevice), "up");
    int8_t* d_vq = dalloc<int8_t>(vq.size());   ck(cudaMemcpy(d_vq, vq.data(), vq.size(), cudaMemcpyHostToDevice), "up");
    uint16_t* d_ks = dalloc<uint16_t>(ks.size()); ck(cudaMemcpy(d_ks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice), "up");
    uint16_t* d_vs = dalloc<uint16_t>(vs.size()); ck(cudaMemcpy(d_vs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice), "up");
    int32_t* d_table = dalloc<int32_t>(pages); ck(cudaMemcpy(d_table, table.data(), pages * 4, cudaMemcpyHostToDevice), "up");
    int32_t* d_ids = dalloc<int32_t>(max_ids); ck(cudaMemcpy(d_ids, ids.data(), max_ids * 4, cudaMemcpyHostToDevice), "up");
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);
    int32_t hstep[k::kStepCount] = {ctx - 1, ctx, ctx / P, max_ids};
    ck(cudaMemcpy(d_step, hstep, sizeof hstep, cudaMemcpyHostToDevice), "up");
    uint16_t* kscr = dalloc<uint16_t>((size_t) max_ids * H * D);
    uint16_t* vscr = dalloc<uint16_t>((size_t) max_ids * H * D);
    std::vector<float> hq((size_t) NH * D);
    for (auto& x : hq) x = nd(rng);
    float* d_q = dalloc<float>(hq.size()); ck(cudaMemcpy(d_q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "up");
    float* d_attn = dalloc<float>((size_t) NH * D);
    float* d_ascr = dalloc<float>(k::qsa_decode_attn_scratch_floats(max_ids, s));

    k::QsaAttnPools fp8_pools{};
    fp8_pools.k_fp8 = d_kf; fp8_pools.v_fp8 = d_vf;
    fp8_pools.k_scale = d_ks; fp8_pools.v_scale = d_vs; fp8_pools.page_table = d_table;
    k::QsaAttnPools q8_pools{};
    q8_pools.k_q = d_kq; q8_pools.v_q = d_vq;
    q8_pools.k_scale = d_ks; q8_pools.v_scale = d_vs; q8_pools.page_table = d_table;

    for (int i = 0; i < 5; ++i) {
        k::kv_gather_fp8_step(d_kf, d_vf, d_ks, d_vs, d_table, d_ids, d_step, max_ids, s, kscr, vscr, nullptr);
        k::kv_gather_q8_step(d_kq, d_vq, d_ks, d_vs, d_table, d_ids, d_step, max_ids, s, kscr, vscr, nullptr);
        k::qsa_decode_attn_batch(d_q, fp8_pools, d_ids, d_step, max_ids, s, d_ascr, d_attn, 1, nullptr);
        k::qsa_decode_attn_batch(d_q, q8_pools, d_ids, d_step, max_ids, s, d_ascr, d_attn, 1, nullptr);
    }
    ck(cudaDeviceSynchronize(), "warmup");

    const int reps = 200;
    auto time_fn = [&](auto fn) -> float {
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int r = 0; r < reps; ++r) fn();
        cudaEventRecord(e1); ck(cudaEventSynchronize(e1), "time");
        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        return ms * 1000.0f / reps;
    };
    const float us_g_fp8 = time_fn([&] { k::kv_gather_fp8_step(d_kf, d_vf, d_ks, d_vs, d_table, d_ids, d_step, max_ids, s, kscr, vscr, nullptr); });
    const float us_g_q8  = time_fn([&] { k::kv_gather_q8_step(d_kq, d_vq, d_ks, d_vs, d_table, d_ids, d_step, max_ids, s, kscr, vscr, nullptr); });
    const float us_a_fp8 = time_fn([&] { k::qsa_decode_attn_batch(d_q, fp8_pools, d_ids, d_step, max_ids, s, d_ascr, d_attn, 1, nullptr); });
    const float us_a_q8  = time_fn([&] { k::qsa_decode_attn_batch(d_q, q8_pools, d_ids, d_step, max_ids, s, d_ascr, d_attn, 1, nullptr); });

    const double g_bytes = (double) max_ids * H * D * 2 + (double) max_ids * H * G * 2 * 2 + (double) max_ids * H * D * 2 * 2;
    const double a_bytes = (double) max_ids * H * D * 2 + (double) max_ids * H * G * 2 * 2;
    std::printf("kv_fp8_parity --bench (%d ids, 32K pool):\n", max_ids);
    std::printf("  kv_gather_fp8: %.1f us/call, %.1f GB/s (vs kv_gather_q8: %.1f us, %.1f GB/s)\n",
                us_g_fp8, g_bytes / (us_g_fp8 * 1e-6) / 1e9, us_g_q8, g_bytes / (us_g_q8 * 1e-6) / 1e9);
    std::printf("  decode_attn_fp8: %.1f us/call, %.1f GB/s KV read (vs int8: %.1f us, %.1f GB/s)\n",
                us_a_fp8, a_bytes / (us_a_fp8 * 1e-6) / 1e9, us_a_q8, a_bytes / (us_a_q8 * 1e-6) / 1e9);
    return 0;
}

void test_cuda_kv_fp8() {
    k::QsaShapes s = k::qsa_real_shapes();
    s.page_size = 64;
    const int H = (int) s.n_head_kv, NH = (int) s.n_head, D = (int) s.head_dim, P = (int) s.page_size;
    const int G = D / k::KV_FP8_GROUP;
    const int pages = 8, cells = pages * P;
    std::mt19937 rng(17);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 5 + 3) % pages;
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * 4, cudaMemcpyHostToDevice), "table");

    uint8_t *kf = dalloc<uint8_t>((size_t) cells * H * D), *vf = dalloc<uint8_t>((size_t) cells * H * D);
    uint16_t *ks = dalloc<uint16_t>((size_t) cells * H * G), *vs = dalloc<uint16_t>((size_t) cells * H * G);
    uint16_t *kp = dalloc<uint16_t>((size_t) cells * H * D), *vp = dalloc<uint16_t>((size_t) cells * H * D);
    float *kcur = dalloc<float>(H * D), *vcur = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);

    std::vector<std::vector<float>> hk(cells), hv(cells);
    std::vector<float> k_deq((size_t) cells * H * D, 0.0f), v_deq((size_t) cells * H * D, 0.0f);
    std::vector<int> positions(cells);
    for (int i = 0; i < cells; ++i) positions[i] = i;
    std::shuffle(positions.begin(), positions.end(), rng);
    const int n_fill = cells - 37;
    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        std::vector<float> kv(H * D), vv(H * D);
        const float scale = (n % 7 == 0) ? 1e-3f : (n % 11 == 0 ? 40.0f : 1.0f);
        for (auto& x : kv) x = nd(rng) * scale;
        for (auto& x : vv) x = nd(rng) * scale;
        if (n % 13 == 0) std::fill(kv.begin(), kv.begin() + 64, 0.0f);
        if (n % 17 == 0) kv[3] = 95.0f;   // outlier spike inside a unit-variance group
        hk[pos] = kv; hv[pos] = vv;
        int32_t hstep[k::kStepCount] = {pos, pos + 1, 0, 0};
        ck(cudaMemcpy(step, hstep, sizeof hstep, cudaMemcpyHostToDevice), "step");
        ck(cudaMemcpy(kcur, kv.data(), kv.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vcur, vv.data(), vv.size() * 4, cudaMemcpyHostToDevice), "v");
        k::kv_append_fp8_step(kf, vf, ks, vs, d_table, step, kcur, vcur, s, nullptr);
        k::kv_append_step(kp, vp, d_table, step, kcur, vcur, s, nullptr);
        ck(cudaDeviceSynchronize(), "append");
    }

    // 1. Check codes and scales bitwise vs host reference
    std::vector<uint8_t> hkf((size_t) cells * H * D), hvf(hkf.size());
    std::vector<uint16_t> hks((size_t) cells * H * G), hvs(hks.size());
    ck(cudaMemcpy(hkf.data(), kf, hkf.size(), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(hvf.data(), vf, hvf.size(), cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(hks.data(), ks, hks.size() * 2, cudaMemcpyDeviceToHost), "d2h");
    ck(cudaMemcpy(hvs.data(), vs, hvs.size() * 2, cudaMemcpyDeviceToHost), "d2h");
    long bad_codes = 0;
    for (int n = 0; n < n_fill; ++n) {
        const int pos = positions[n];
        for (int kvsel = 0; kvsel < 2; ++kvsel)
            for (int h = 0; h < H; ++h)
                for (int g = 0; g < G; ++g) {
                    const float* x = (kvsel ? hv[pos] : hk[pos]).data() + h * D + g * 64;
                    uint8_t ref_c[64]; uint16_t sb = 0;
                    host_quant_fp8(x, ref_c, sb);
                    const float sf = k::f32_from_f16(sb);
                    const long long row = ((long long) table[pos / P] * H + h) * P + pos % P;
                    if ((kvsel ? hvs : hks)[row * G + g] != sb) ++bad_codes;
                    for (int t = 0; t < 64; ++t) {
                        if ((kvsel ? hvf : hkf)[row * D + g * 64 + t] != ref_c[t]) ++bad_codes;
                        (kvsel ? v_deq : k_deq)[((size_t) pos * H + h) * D + g * 64 + t] = k::e4m3_to_f32(ref_c[t]) * sf;
                    }
                }
    }
    if (bad_codes) { std::fprintf(stderr, "FAIL: %ld FP8 codes/scales differ from host\n", bad_codes); ++g_fail; }

    // 1b. Check batched kv_append_fp8_steps and prefill kv_append_fp8 match single-step bitwise
    {
        const int n_tok = 4;
        uint8_t *kf2 = dalloc<uint8_t>((size_t) cells * H * D), *vf2 = dalloc<uint8_t>((size_t) cells * H * D);
        uint16_t *ks2 = dalloc<uint16_t>((size_t) cells * H * G), *vs2 = dalloc<uint16_t>((size_t) cells * H * G);
        uint8_t *kf3 = dalloc<uint8_t>((size_t) cells * H * D), *vf3 = dalloc<uint8_t>((size_t) cells * H * D);
        uint16_t *ks3 = dalloc<uint16_t>((size_t) cells * H * G), *vs3 = dalloc<uint16_t>((size_t) cells * H * G);
        std::vector<float> bk((size_t) n_tok * H * D), bv((size_t) n_tok * H * D);
        std::vector<int32_t> bstep((size_t) n_tok * k::kStepCount, 0);
        for (int t = 0; t < n_tok; ++t) {
            for (int i = 0; i < H * D; ++i) { bk[t * H * D + i] = nd(rng); bv[t * H * D + i] = nd(rng); }
            k::qsa_step_fill(bstep.data() + t * k::kStepCount, t + 10, s);
        }
        float *d_bk = dalloc<float>(bk.size()), *d_bv = dalloc<float>(bv.size());
        int32_t *d_bs = dalloc<int32_t>(bstep.size());
        ck(cudaMemcpy(d_bk, bk.data(), bk.size() * 4, cudaMemcpyHostToDevice), "bk");
        ck(cudaMemcpy(d_bv, bv.data(), bv.size() * 4, cudaMemcpyHostToDevice), "bv");
        ck(cudaMemcpy(d_bs, bstep.data(), bstep.size() * 4, cudaMemcpyHostToDevice), "bs");
        for (int t = 0; t < n_tok; ++t)
            k::kv_append_fp8_step(kf2, vf2, ks2, vs2, d_table, d_bs + t * k::kStepCount,
                                  d_bk + t * H * D, d_bv + t * H * D, s, nullptr);
        k::kv_append_fp8_steps(kf3, vf3, ks3, vs3, d_table, d_bs, k::kStepCount, d_bk, d_bv, H * D, n_tok, s, nullptr, nullptr);
        ck(cudaDeviceSynchronize(), "steps");
        std::vector<uint8_t> a2(hkf.size()), a3(hkf.size());
        ck(cudaMemcpy(a2.data(), kf2, a2.size(), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(a3.data(), kf3, a3.size(), cudaMemcpyDeviceToHost), "d2h");
        if (a2 != a3) { std::fprintf(stderr, "FAIL: kv_append_fp8_steps != kv_append_fp8_step\n"); ++g_fail; }
        ck(cudaMemset(kf3, 0, (size_t) cells * H * D), "zero");
        ck(cudaMemset(vf3, 0, (size_t) cells * H * D), "zero");
        ck(cudaMemset(ks3, 0, (size_t) cells * H * G * 2), "zero");
        ck(cudaMemset(vs3, 0, (size_t) cells * H * G * 2), "zero");
        k::kv_append_fp8(d_bk, d_bv, n_tok, 10, d_table, kf3, vf3, ks3, vs3, s, nullptr);
        ck(cudaDeviceSynchronize(), "prefill");
        ck(cudaMemcpy(a3.data(), kf3, a3.size(), cudaMemcpyDeviceToHost), "d2h");
        if (a2 != a3) { std::fprintf(stderr, "FAIL: kv_append_fp8 prefill != kv_append_fp8_step\n"); ++g_fail; }
        cudaFree(kf2); cudaFree(vf2); cudaFree(ks2); cudaFree(vs2);
        cudaFree(kf3); cudaFree(vf3); cudaFree(ks3); cudaFree(vs3);
        cudaFree(d_bk); cudaFree(d_bv); cudaFree(d_bs);
    }

    // 2. Gather bitwise parity + decode/prompt attention parity vs FP32 reference
    const int max_ids = 200;
    int32_t* d_ids = dalloc<int32_t>(max_ids);
    uint16_t *k8 = dalloc<uint16_t>((size_t) max_ids * H * D), *v8 = dalloc<uint16_t>((size_t) max_ids * H * D);
    float* d_q = dalloc<float>((size_t) NH * D);
    float* d_scr = dalloc<float>(k::qsa_decode_attn_scratch_floats(max_ids, s));
    float* d_out_dec = dalloc<float>((size_t) NH * D);
    float* d_out_bat = dalloc<float>((size_t) NH * D);
    float* d_out_pa  = dalloc<float>((size_t) NH * D);
    k::QsaAttnPools fp8_pools{};
    fp8_pools.k_fp8 = kf; fp8_pools.v_fp8 = vf; fp8_pools.k_scale = ks; fp8_pools.v_scale = vs; fp8_pools.page_table = d_table;

    double worst_dec_rel = 0.0, worst_pa_rel = 0.0;
    for (int trial = 0; trial < 10; ++trial) {
        const int n_ids = 32 + (int) (rng() % (max_ids - 32));
        std::vector<int32_t> ids(n_ids);
        for (auto& id : ids) id = positions[rng() % n_fill];
        std::sort(ids.begin(), ids.end());
        ck(cudaMemcpy(d_ids, ids.data(), n_ids * 4, cudaMemcpyHostToDevice), "ids");
        int32_t hstep[k::kStepCount] = {0, 0, 0, n_ids};
        ck(cudaMemcpy(step, hstep, sizeof hstep, cudaMemcpyHostToDevice), "step");
        k::kv_gather_fp8_step(kf, vf, ks, vs, d_table, d_ids, step, max_ids, s, k8, v8, nullptr);
        ck(cudaDeviceSynchronize(), "gather");
        std::vector<uint16_t> ag((size_t) n_ids * H * D), bg(ag.size());
        ck(cudaMemcpy(ag.data(), k8, ag.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(bg.data(), v8, bg.size() * 2, cudaMemcpyDeviceToHost), "d2h");
        for (int j = 0; j < n_ids; ++j)
            for (int h = 0; h < H; ++h) {
                const long long row = ((long long) table[ids[j] / P] * H + h) * P + ids[j] % P;
                for (int d = 0; d < D; ++d) {
                    const size_t o = ((size_t) j * H + h) * D + d;
                    const float sfk = k::f32_from_f16(hks[row * G + d / 64]);
                    const float sfv = k::f32_from_f16(hvs[row * G + d / 64]);
                    if (ag[o] != k::f16_from_f32(k::e4m3_to_f32(hkf[row * D + d]) * sfk)) ++g_fail;
                    if (bg[o] != k::f16_from_f32(k::e4m3_to_f32(hvf[row * D + d]) * sfv)) ++g_fail;
                }
            }

        std::vector<float> hq((size_t) NH * D);
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(d_q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        k::qsa_decode_attn_step(d_q, fp8_pools, d_ids, step, max_ids, s, d_scr, d_out_dec, nullptr);
        k::qsa_decode_attn_batch(d_q, fp8_pools, d_ids, step, max_ids, s, d_scr, d_out_bat, 1, nullptr);
        const bool ran_pa = k::qsa_prompt_attn_batch(d_q, fp8_pools, d_ids, step, max_ids, s, d_out_pa, 1, nullptr);
        ck(cudaDeviceSynchronize(), "attn");

        std::vector<float> out_dec(hq.size()), out_bat(hq.size()), out_pa(hq.size());
        ck(cudaMemcpy(out_dec.data(), d_out_dec, out_dec.size() * 4, cudaMemcpyDeviceToHost), "dec");
        ck(cudaMemcpy(out_bat.data(), d_out_bat, out_bat.size() * 4, cudaMemcpyDeviceToHost), "bat");
        if (out_dec != out_bat) { std::fprintf(stderr, "FAIL: decode step != decode batch\n"); ++g_fail; }

        const std::vector<float> ref = host_attention_fp32(hq.data(), k_deq.data(), v_deq.data(), ids.data(), n_ids, s);
        double e2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = (double) out_dec[i] - (double) ref[i];
            e2 += d * d; r2 += (double) ref[i] * (double) ref[i];
        }
        worst_dec_rel = std::max(worst_dec_rel, std::sqrt(e2 / (r2 > 0.0 ? r2 : 1.0)));

        if (ran_pa) {
            ck(cudaMemcpy(out_pa.data(), d_out_pa, out_pa.size() * 4, cudaMemcpyDeviceToHost), "pa");
            double pe2 = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = (double) out_pa[i] - (double) ref[i];
                pe2 += d * d;
            }
            worst_pa_rel = std::max(worst_pa_rel, std::sqrt(pe2 / (r2 > 0.0 ? r2 : 1.0)));
        }
    }
    if (!(worst_dec_rel < 1e-4)) {
        std::fprintf(stderr, "FAIL: decode FP8 attention vs FP32 ref rel RMSE %.6f\n", worst_dec_rel);
        ++g_fail;
    }
    if (!(worst_pa_rel < 1e-3)) {
        std::fprintf(stderr, "FAIL: prompt FP8 attention vs FP32 ref rel RMSE %.6f\n", worst_pa_rel);
        ++g_fail;
    }
    std::printf("  CUDA KV-FP8 append/gather/attention parity: %s (decode rel=%.2e, prompt rel=%.2e)\n",
                g_fail ? "FAILED" : "OK", worst_dec_rel, worst_pa_rel);
}
#endif  // STRATA_ENABLE_CUDA

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
#ifdef STRATA_ENABLE_CUDA
            return bench_cuda();
#else
            std::printf("kv_fp8_parity --bench: CUDA is disabled in this host-only build\n");
            return 0;
#endif
        }
    }
    std::printf("kv_fp8_parity:\n");
    test_e4m3_codec();
    test_e5m2_codec();
    test_host_kv_fp8_error_and_outliers();
#ifdef STRATA_ENABLE_CUDA
    test_cuda_kv_fp8();
#endif
    std::printf("kv_fp8_parity: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}
