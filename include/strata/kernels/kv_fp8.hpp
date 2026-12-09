// include/strata/kernels/kv_fp8.hpp - software-emulated FP8 (E4M3fn) KV storage for QSA layers (`--kv fp8`).
//
// Ampere (sm_86) has no hardware FP8 tensor cores, so K and V are stored as IEEE/OCP E4M3fn codes (1 B/elem)
// with one FP16 scale per 64 values (per cell, per KV head) and decoded in software via `fp8_bits.hpp`:
//     scale = fp16(max|x| / 448),  code = f32_to_e4m3(x / scale),  x' = fp16(e4m3_to_f32(code) * scale)
// Per layer and token at Qwen3.8-Flash-Next geometry (2 KV heads x 256 values x (K, V) = 1,024 values):
//     1,024 B E4M3fn codes + 32 B FP16 scales = 1,056 B/cell (4,224 B per 4-cell block), vs 2,048 B in FP16
// (~1.94x reduction vs FP16, same footprint as `kv_q8.hpp` while preserving ~2.3e5 intra-group dynamic range for
// outlier spikes via E4M3fn's 4-bit exponent).
//
// Layout mirrors `kv_q8.hpp` so byte strides and paged/streamed copies drop in cleanly:
//     codes  [page][kv_head][page_size][head_dim]       (uint8_t E4M3fn)
//     scales [page][kv_head][page_size][head_dim / 64]  (uint16_t FP16)
#pragma once

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

inline constexpr int KV_FP8_GROUP = 64;

/// Bytes per cell (one token, one layer): K and V E4M3fn codes plus per-64 FP16 scales (1,056 B at 2x256).
inline uint64_t kv_fp8_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * s.head_dim * 2 + (uint64_t) s.n_head_kv * (s.head_dim / KV_FP8_GROUP) * 2 * 2;
}

/// Append n_tok cells (S26 STRATA_LFUSE): token j reads step + j * step_stride, kcur/vcur + j * cur_stride.
void kv_append_fp8_steps(uint8_t* k_fp8, uint8_t* v_fp8, uint16_t* k_scale, uint16_t* v_scale,
                         const int32_t* page_table, const int32_t* step, int step_stride, const float* kcur,
                         const float* vcur, int cur_stride, int n_tok, const QsaShapes& s, void* stream,
                         const KvHostPools* host);

/// Append the single cell at step[kStepPos] (graph-capturable). Mirrors to `host` when present.
void kv_append_fp8_step(uint8_t* k_fp8, uint8_t* v_fp8, uint16_t* k_scale, uint16_t* v_scale,
                        const int32_t* page_table, const int32_t* step, const float* kcur, const float* vcur,
                        const QsaShapes& s, void* stream, const KvHostPools* host = nullptr);

/// Prompt path: T consecutive cells from pos0, K/V [T, n_head_kv, head_dim]; writes resident VRAM pages plus
/// optional `host` and `stage` (identity-layout staging pool for streamed sessions).
void kv_append_fp8(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table,
                   uint8_t* k_fp8, uint8_t* v_fp8, uint16_t* k_scale, uint16_t* v_scale, const QsaShapes& s,
                   void* stream, const KvHostPools* host = nullptr, const KvHostPools* stage = nullptr);

/// Gather step[kStepWidth] cells named by `ids` into FP16 scratch `[id][kv_head][head_dim]`.
void kv_gather_fp8_step(const uint8_t* k_fp8, const uint8_t* v_fp8, const uint16_t* k_scale,
                        const uint16_t* v_scale, const int32_t* page_table, const int32_t* ids, const int32_t* step,
                        int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

}  // namespace strata::kernels
