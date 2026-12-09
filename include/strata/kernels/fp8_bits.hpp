// include/strata/kernels/fp8_bits.hpp - IEEE/OCP E4M3fn and E5M2 software codecs, written out, as bits.
//
// Ampere (sm_86) has no hardware FP8 tensor cores or FP8 conversion instructions (`cvt.*.e4m3x2` is sm_89+),
// so FP8 KV and weight tiles are decoded in software on CUDA cores / __half2 registers before arithmetic.
// Mirrors `include/strata/kernels/f16_bits.hpp`: pure `__host__ __device__` bit helpers, round-to-nearest-even
// encode, and exact bit-for-bit decode on both host and device.
//
// E4M3fn (1-4-3, bias 7, finite + NaN, no Inf):
//   * 0x7F (+NaN) and 0xFF (-NaN) are the only NaN bit patterns (`e == 15 && m == 7`).
//   * `e == 15 && m == 0..6` are finite values up to +/-448.0 (`0x7E` / `0xFE`).
//   * subnormals (`e == 0, m != 0`) are `m * 2^-9` (`0x01` = 2^-9 .. `0x07` = 7 * 2^-9); `0x00`/`0x80` are +/-0.0.
//   * `f32_to_e4m3` uses round-to-nearest-even on that grid, and SATURATES finite overflow: every finite |x| above
//     the largest code rounds or clamps to 448.0 (`0x7E`/`0xFE`).  Only an f32 Inf or NaN input maps to the NaN slot
//     `0x7F`/`0xFF`.  A KV cache must never turn a finite K or V into NaN, so the codec deliberately differs from
//     OCP/PyTorch `float8_e4m3fn`, which maps |x| >= 464 to NaN.
//   * A KV group scaled by `fp16(max|x| / 448)` normally stays below 449 anyway (the fp16 scale's half-ulp), so the
//     saturation path is a safety net for a scale that rounds down, not the common case.
//
// E5M2 (1-5-2, bias 15, IEEE Inf + NaN):
//   * Exponent bias 15 matches FP16, so E5M2 is the top 8 bits of FP16 (`e5m2_to_f16(x) == (uint16_t)x << 8`).
//   * `0x7C` / `0xFC` are +/-inf; `e == 31, m != 0` are NaNs; max finite `0x7B`/`0xFB` = +/-57344.0.
//   * `f32_to_e5m2` rounds directly from f32 bits (single RNE step, avoiding f32->f16->e5m2 double rounding).
#pragma once

#include "strata/kernels/f16_bits.hpp"

#include <cstdint>
#include <cstring>

namespace strata::kernels {

inline constexpr float kE4M3Max = 448.0f;
inline constexpr float kE5M2Max = 57344.0f;

/// Exact E4M3fn byte -> IEEE FP16 bits (every finite E4M3fn value is exact in FP16, including subnormals).
STRATA_HD inline uint16_t e4m3_to_f16(uint8_t x) {
    const uint16_t s = (uint16_t) ((x & 0x80u) << 8);
    const uint32_t mag = x & 0x7Fu;
    if (mag == 0x7Fu) return (uint16_t) (s | 0x7E00u);
    if (mag < 0x08u) {
        if (mag == 0u) return s;
        uint32_t mm = mag;
        int sh = 0;
        if ((mm & 4u) == 0u) { mm <<= 1; ++sh; }
        if ((mm & 4u) == 0u) { mm <<= 1; ++sh; }
        return (uint16_t) (s | ((uint32_t) (8 - sh) << 10) | ((mm & 3u) << 8));
    }
    return (uint16_t) (s | ((mag << 7) + 0x2000u));
}

/// Two packed E4M3fn bytes (low byte in low 16 bits, high byte in high 16 bits) -> packed FP16x2 bits (`__half2`).
STRATA_HD inline uint32_t e4m3x2_to_h2(uint32_t x) {
    return (uint32_t) e4m3_to_f16((uint8_t) (x & 0xFFu)) |
           ((uint32_t) e4m3_to_f16((uint8_t) ((x >> 8) & 0xFFu)) << 16);
}

/// Exact E4M3fn byte -> f32. No rounding, no exceptions.
STRATA_HD inline float e4m3_to_f32(uint8_t x) {
    const uint32_t s = (uint32_t) (x & 0x80u) << 24;
    const uint32_t mag = x & 0x7Fu;
    uint32_t out;
    if (mag == 0x7Fu) {
        out = s | 0x7FC00000u;
    } else if (mag < 0x08u) {
        if (mag == 0u) {
            out = s;
        } else {
            uint32_t mm = mag;
            int sh = 0;
            if ((mm & 4u) == 0u) { mm <<= 1; ++sh; }
            if ((mm & 4u) == 0u) { mm <<= 1; ++sh; }
            out = s | ((uint32_t) (120 - sh) << 23) | ((mm & 3u) << 21);
        }
    } else {
        out = s | (((mag >> 3) + 120u) << 23) | ((mag & 7u) << 20);
    }
    float f;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&f, &out, 4);
#else
    std::memcpy(&f, &out, 4);
#endif
    return f;
}

/// Round-to-nearest-even f32 -> E4M3fn byte.
///
/// The grid has NO value above 448.0 (`e == 15, m == 6`), and `e == 15, m == 7` is the NaN slot, so the
/// rounding lands there: |x| in [448, 464) -> 448.0 (`0x7E`), |x| >= 464 -> `0x7F` (NaN), exactly as the OCP
/// `float8_e4m3fn` conversion does (PyTorch's `float8_e4m3fn` likewise maps an overflow to NaN, because the
/// format has no infinity).  An f32 Inf or NaN maps to `0x7F` too.
STRATA_HD inline uint8_t f32_to_e4m3(float f) {
    uint32_t x;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&x, &f, 4);
#else
    std::memcpy(&x, &f, 4);
#endif
    const uint8_t sign = (uint8_t) ((x >> 24) & 0x80u);
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    const uint32_t man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) return (uint8_t) (sign | 0x7Fu);   // Inf / NaN -> the NaN slot
    const int e = (int) rawexp - 127;                        // the f32's unbiased exponent
    uint32_t code;
    if (e >= -6) {                                           // the fp8 normal range (the smallest normal is 2^-6)
        const int ef = e + 7;                                // the fp8 exponent field
        if (ef > 15) return (uint8_t) (sign | 0x7Eu);         // finite overflow saturates to 448.0
        uint32_t q = man >> 20;                               // the 3-bit mantissa
        const uint32_t rem = man & 0xFFFFFu;
        if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) ++q;
        uint32_t field = (uint32_t) ef;
        if (q == 8u) {                                       // the mantissa carried into the exponent
            q = 0;
            ++field;
        }
        if (field > 15u) return (uint8_t) (sign | 0x7Eu);     // finite overflow saturates to 448.0
        if (field == 15u && q == 7u) return (uint8_t) (sign | 0x7Eu);   // 480.0 clamps to 448.0, not NaN
        code = field * 8u + q;
    } else {                                                 // the fp8 subnormal range: m * 2^-9
        if (e < -10) return sign;                            // below half the smallest subnormal -> zero
        const uint64_t sig = (1ull << 23) | man;              // the implicit leading 1 included
        const uint32_t sh = (uint32_t) (14 - e);              // the drop to 3 bits (e <= -7 -> sh >= 21)
        uint64_t q = sig >> sh;
        const uint64_t rem = sig & ((1ull << sh) - 1ull);
        const uint64_t half = 1ull << (sh - 1u);
        if (rem > half || (rem == half && (q & 1ull))) ++q;
        code = q >= 8ull ? 8u : (uint32_t) q;                 // 8 is the smallest normal (2^-6)
    }
    return (uint8_t) (sign | code);
}

STRATA_HD inline uint8_t f16_to_e4m3(uint16_t h) { return f32_to_e4m3(f32_from_f16(h)); }

/// Exact E5M2 byte -> IEEE FP16 bits (bias 15 matches FP16: fast bit-shift).
STRATA_HD inline uint16_t e5m2_to_f16(uint8_t x) { return (uint16_t) ((uint16_t) x << 8); }

/// Two packed E5M2 bytes -> packed FP16x2 bits (`__half2`, pure bit-shift/mask).
STRATA_HD inline uint32_t e5m2x2_to_h2(uint32_t x) {
    return ((x & 0xFF00u) << 16) | ((x & 0x00FFu) << 8);
}

/// Exact E5M2 byte -> f32.
STRATA_HD inline float e5m2_to_f32(uint8_t x) { return f32_from_f16(e5m2_to_f16(x)); }

/// Round-to-nearest-even f32 -> E5M2 byte (single-step rounding directly from f32 bits).
STRATA_HD inline uint8_t f32_to_e5m2(float f) {
    uint32_t x;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&x, &f, 4);
#else
    std::memcpy(&x, &f, 4);
#endif
    const uint8_t sign = (uint8_t) ((x >> 24) & 0x80u);
    const uint32_t rawexp = (x >> 23) & 0xFFu;
    const uint32_t man = x & 0x7FFFFFu;
    if (rawexp == 0xFFu) return (uint8_t) (sign | (man ? 0x7Eu : 0x7Cu));   // NaN / Inf
    const int e = (int) rawexp - 127;
    uint32_t code;
    if (e >= -14) {                                          // the fp8 normal range (the smallest normal is 2^-14)
        const int ef = e + 15;                               // the fp8 exponent field (bias 15, like FP16)
        if (ef >= 31) return (uint8_t) (sign | 0x7Cu);        // |x| >= 65536: Inf
        uint32_t q = man >> 21;                               // the 2-bit mantissa
        const uint32_t rem = man & 0x1FFFFFu;
        if (rem > 0x100000u || (rem == 0x100000u && (q & 1u))) ++q;
        uint32_t field = (uint32_t) ef;
        if (q == 4u) {                                       // the mantissa carried into the exponent
            q = 0;
            ++field;
        }
        if (field >= 31u) return (uint8_t) (sign | 0x7Cu);   // the carry left the grid: Inf
        code = field * 4u + q;
    } else {                                                 // the fp8 subnormal range: m * 2^-16
        if (e < -17) return sign;                            // below half the smallest subnormal -> zero
        const uint64_t sig = (1ull << 23) | man;
        const uint32_t sh = (uint32_t) (7 - e);               // the drop to 2 bits (e <= -15 -> sh >= 22)
        uint64_t q = sig >> sh;
        const uint64_t rem = sig & ((1ull << sh) - 1ull);
        const uint64_t half = 1ull << (sh - 1u);
        if (rem > half || (rem == half && (q & 1ull))) ++q;
        code = q >= 4ull ? 4u : (uint32_t) q;                 // 4 is the smallest normal (2^-14)
    }
    return (uint8_t) (sign | code);
}

STRATA_HD inline uint8_t f16_to_e5m2(uint16_t h) { return f32_to_e5m2(f32_from_f16(h)); }

}  // namespace strata::kernels
