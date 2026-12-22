// src/kernels/cuda/kv_fp8.cu - see include/strata/kernels/kv_fp8.hpp.
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/fp8_bits.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_fp8: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim % KV_FP8_GROUP != 0 || s.n_head_kv <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "kv_fp8: %s: head_dim %lld must be a multiple of %d\n", what, (long long) s.head_dim,
                     KV_FP8_GROUP);
        std::exit(1);
    }
}

__device__ __forceinline__ void quantize_group_e4m3(float x, int t, uint8_t& out_q, uint16_t& out_sbits) {
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float warp_max[2];
    if ((t & 31) == 0) warp_max[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const float raw = amax / kE4M3Max;
    const uint16_t sbits = f16_from_f32(raw > 65504.0f ? 65504.0f : raw);
    const float sf = f32_from_f16(sbits);
    uint8_t q = 0;
    if (sf > 0.0f && (sbits & 0x7C00u) < 0x7C00u) q = f32_to_e4m3(x / sf);
    out_q = q;
    out_sbits = sbits;
}

// One block = one 64-value group of one KV head of K (blockIdx.z = 0) or V (1); 64 threads, one value each.
template <bool MULTI = false>
__global__ void kv_append_fp8_kernel(uint8_t* __restrict__ k_fp8, uint8_t* __restrict__ v_fp8,
                                     uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale,
                                     const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                     const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                                     int head_dim, int page_size, KvHostPools host, int step_stride = 0,
                                     int cur_stride = 0) {
    if constexpr (MULTI) {
        const int j = blockIdx.z >> 1;
        step += (size_t) j * step_stride; kcur += (size_t) j * cur_stride; vcur += (size_t) j * cur_stride;
    }
    const long long pos = (long long) __ldg(step + kStepPos);
    const int h = blockIdx.x, g = blockIdx.y, t = threadIdx.x;
    const bool is_v = MULTI ? (blockIdx.z & 1) == 1 : blockIdx.z == 1;
    const int groups = head_dim / KV_FP8_GROUP;
    const float x = (is_v ? vcur : kcur)[h * head_dim + g * KV_FP8_GROUP + t];
    uint8_t q = 0;
    uint16_t sbits = 0;
    quantize_group_e4m3(x, t, q, sbits);
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? v_fp8 : k_fp8)[row * head_dim + g * KV_FP8_GROUP + t] = q;
        if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
    }
    if (host.k_fp8 != nullptr) {
        const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? host.v_fp8 : host.k_fp8)[row * head_dim + g * KV_FP8_GROUP + t] = q;
        if (t == 0) (is_v ? host.v_scale : host.k_scale)[row * groups + g] = sbits;
    }
}

// Prompt path: grid = (T, kv_heads, 2 * groups), block = 64 threads.
__global__ void kv_append_fp8_prefill_kernel(const float* __restrict__ K, const float* __restrict__ V, int64_t pos0,
                                             const int32_t* __restrict__ table, uint8_t* __restrict__ k_fp8,
                                             uint8_t* __restrict__ v_fp8, uint16_t* __restrict__ k_scale,
                                             uint16_t* __restrict__ v_scale, int kv_heads, int head_dim, int page_size,
                                             KvHostPools host, KvHostPools stage) {
    const int64_t tok = (int64_t) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int g = (int) (blockIdx.z >> 1);
    const bool is_v = (blockIdx.z & 1) != 0;
    const int t = threadIdx.x;
    const int groups = head_dim / KV_FP8_GROUP;
    const int d = g * KV_FP8_GROUP + t;
    const float x = (is_v ? V : K)[(tok * kv_heads + h) * head_dim + d];
    uint8_t q = 0;
    uint16_t sbits = 0;
    quantize_group_e4m3(x, t, q, sbits);
    const int64_t pos = pos0 + tok;
    const int64_t page = (int64_t) table[pos / page_size];
    if (page >= 0) {
        const int64_t row = (page * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? v_fp8 : k_fp8)[row * head_dim + d] = q;
        if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = sbits;
    }
    const int64_t row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (host.k_fp8 != nullptr) {
        (is_v ? host.v_fp8 : host.k_fp8)[row_id * head_dim + d] = q;
        if (t == 0) (is_v ? host.v_scale : host.k_scale)[row_id * groups + g] = sbits;
    }
    if (stage.k_fp8 != nullptr) {
        (is_v ? stage.v_fp8 : stage.k_fp8)[row_id * head_dim + d] = q;
        if (t == 0) (is_v ? stage.v_scale : stage.k_scale)[row_id * groups + g] = sbits;
    }
}

// One thread = 4 consecutive E4M3fn values of one cell and head, matching kv_gather_q8_kernel.
__global__ void kv_gather_fp8_kernel(const uint8_t* __restrict__ k_fp8, const uint8_t* __restrict__ v_fp8,
                                     const uint16_t* __restrict__ k_scale, const uint16_t* __restrict__ v_scale,
                                     const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                     const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                     uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int per = head_dim / 4;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const int rem = (int) (i % (kv_heads * (long long) per));
    const int h = rem / per, q4 = rem - h * per;
    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
    const int d = q4 * 4;
    const int groups = head_dim / KV_FP8_GROUP;
    const float ks = f32_from_f16(k_scale[row * groups + d / KV_FP8_GROUP]);
    const float vs = f32_from_f16(v_scale[row * groups + d / KV_FP8_GROUP]);
    const uchar4 kc = reinterpret_cast<const uchar4*>(k_fp8 + row * head_dim)[q4];
    const uchar4 vc = reinterpret_cast<const uchar4*>(v_fp8 + row * head_dim)[q4];
    ushort4 ko, vo;
    ko.x = f16_from_f32(e4m3_to_f32(kc.x) * ks); ko.y = f16_from_f32(e4m3_to_f32(kc.y) * ks);
    ko.z = f16_from_f32(e4m3_to_f32(kc.z) * ks); ko.w = f16_from_f32(e4m3_to_f32(kc.w) * ks);
    vo.x = f16_from_f32(e4m3_to_f32(vc.x) * vs); vo.y = f16_from_f32(e4m3_to_f32(vc.y) * vs);
    vo.z = f16_from_f32(e4m3_to_f32(vc.z) * vs); vo.w = f16_from_f32(e4m3_to_f32(vc.w) * vs);
    const long long dst = (id * kv_heads + h) * (long long) per + q4;
    reinterpret_cast<ushort4*>(k_scratch)[dst] = ko;
    reinterpret_cast<ushort4*>(v_scratch)[dst] = vo;
}

}  // namespace

void kv_append_fp8_step(uint8_t* k_fp8, uint8_t* v_fp8, uint16_t* k_scale, uint16_t* v_scale,
                        const int32_t* page_table, const int32_t* step, const float* kcur, const float* vcur,
                        const QsaShapes& s, void* stream, const KvHostPools* host) {
    validate(s, "kv_append_fp8");
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_FP8_GROUP), 2);
    kv_append_fp8_kernel<<<grid, KV_FP8_GROUP, 0, (cudaStream_t) stream>>>(
        k_fp8, v_fp8, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_fp8 launch");
}

void kv_append_fp8_steps(uint8_t* k_fp8, uint8_t* v_fp8, uint16_t* k_scale, uint16_t* v_scale,
                         const int32_t* page_table, const int32_t* step, int step_stride, const float* kcur,
                         const float* vcur, int cur_stride, int n_tok, const QsaShapes& s, void* stream,
                         const KvHostPools* host) {
    validate(s, "kv_append_fp8 (steps)");
    if (n_tok < 1) return;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_FP8_GROUP), (unsigned) (2 * n_tok));
    kv_append_fp8_kernel<true><<<grid, KV_FP8_GROUP, 0, (cudaStream_t) stream>>>(
        k_fp8, v_fp8, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{}, step_stride, cur_stride);
    check("kv_append_fp8 (steps) launch");
}

void kv_append_fp8(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table,
                   uint8_t* k_fp8, uint8_t* v_fp8, uint16_t* k_scale, uint16_t* v_scale, const QsaShapes& s,
                   void* stream, const KvHostPools* host, const KvHostPools* stage) {
    validate(s, "kv_append_fp8 (prefill)");
    if (T <= 0) return;
    const int groups = (int) (s.head_dim / KV_FP8_GROUP);
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (2 * groups));
    kv_append_fp8_prefill_kernel<<<grid, KV_FP8_GROUP, 0, (cudaStream_t) stream>>>(
        K, V, pos0, page_table, k_fp8, v_fp8, k_scale, v_scale, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{}, stage ? *stage : KvHostPools{});
    check("kv_append_fp8 (prefill) launch");
}

void kv_gather_fp8_step(const uint8_t* k_fp8, const uint8_t* v_fp8, const uint16_t* k_scale,
                        const uint16_t* v_scale, const int32_t* page_table, const int32_t* ids, const int32_t* step,
                        int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather_fp8");
    if (max_ids <= 0) return;
    const long long total = max_ids * s.n_head_kv * (s.head_dim / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256);
    kv_gather_fp8_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        k_fp8, v_fp8, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        k_scratch, v_scratch);
    check("kv_gather_fp8 launch");
}

}  // namespace strata::kernels
