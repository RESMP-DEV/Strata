// include/strata/kernels/fp8_bits.hpp - IEEE E5M2 software codec, written out, as bits.
//
// E5M2 (1-5-2, bias 15, IEEE Inf + NaN) is the half of the old fork's fp8_bits.hpp that upstream does not already
// own: E4M3fn lives in `strata/kernels/kv_fp8.hpp` (kv_fp8_to_f32 / kv_fp8_from_f32) and the expert codecs, so it is
// deliberately NOT duplicated here.  Porting only the E5M2 half keeps one E4M3 authority in the tree.
//
//   * Exponent bias 15 matches FP16, so E5M2 is the top 8 bits of FP16 (`e5m2_to_f16(x) == (uint16_t)x << 8`).
//   * `0x7C` / `0xFC` are +/-inf; `e == 31, m != 0` are NaNs; max finite `0x7B`/`0xFB` = +/-57344.0.
//   * `f32_to_e5m2` rounds directly from f32 bits (single RNE step, avoiding f32->f16->e5m2 double rounding).
//
// Mirrors `include/strata/kernels/f16_bits.hpp`: pure `__host__ __device__` bit helpers, round-to-nearest-even
// encode, and exact bit-for-bit decode on both host and device.  Ampere (sm_86) has no hardware FP8 conversion
// instructions, so the codec is plain integer / float arithmetic.
#pragma once

#include "strata/kernels/f16_bits.hpp"

#include <cstdint>
#include <cstring>

namespace strata::kernels {

inline constexpr float kE5M2Max = 57344.0f;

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
