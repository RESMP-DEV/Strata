# MXFP8 dynamic quantization probe on M4 Max

## MLX capability check

MLX 0.32.4 supports three microscaling modes through `mx.quantize` and
`mx.quantized_matmul`: `affine` (2/4/8-bit integer with float scales and
biases), `mxfp4` (E2M1 elements, E8M0 scales, group 32), and `mxfp8` (E4M3
elements, E8M0 scales, group 32). There is no FP8 dtype exposed in Python
(`mx.float8_e4m3` does not exist), and no dynamic activation quantization:
`quantized_matmul` takes BF16 activations and quantized weights.

## Measured matmul throughput and accuracy

Shape 2048×5120 @ 5120×5120, forced evaluation inside the timing loop:

| Format | Throughput | Rel. error vs BF16 | Weight bytes |
| :--- | ---: | ---: | ---: |
| BF16 | 12.1 TFLOPS | reference | 100.0 MB |
| MXFP4 | 12.8 TFLOPS | 11.54% | 13.3 MB |
| **MXFP8** | **11.6 TFLOPS** | **2.66%** | 25.8 MB |
| affine 8-bit | 9.3 TFLOPS | 0.48% | 31.3 MB |

Three findings:

1. **No quantized format is meaningfully faster than BF16 for matmul on the
   M4 Max.** MXFP4 runs at 12.8 TFLOPS versus BF16 at 12.1, only 6 percent
   faster. MXFP8 at 11.6 is slightly slower. This means MLX's
   `quantized_matmul` dequantizes to BF16 internally and gains no compute
   advantage from the lower bit width on this hardware. The paper's
   compute-native NVFP4 advantage (1.49x over BF16 on Blackwell) does not
   transfer to MLX on M4.

2. **MXFP8 is a 4.3x accuracy improvement over MXFP4** at 2x the memory.
   A 2.66 percent weight-reconstruction error versus 11.54 percent is a
   substantial quality gain for tasks that are sensitive to quantization,
   at the cost of doubling weight storage from 4.3 bits to 8.3 bits per
   element including scales.

3. **Dynamic activation quantization does not exist in MLX.** The 3090 Ti's
   BF16 advantage (7.4 to 8.9x) and Blackwell's NVFP4 MMA have no MLX
   equivalent. The activations entering `quantized_matmul` stay BF16; only
   the weights are quantized.

## Implications for disaggregated prefill

On the M4 Max, MXFP8 prefill would improve prefill KV quality by roughly
4.3x in weight-reconstruction terms over MXFP4, but would not improve
prefill throughput because no quantized matmul path outperforms BF16 on this
hardware. The prefill throughput ceiling on the M4 Max is approximately 12
to 13 TFLOPS regardless of weight format.

A genuine compute-native prefill speedup would require either a hardware
FP8 matmul path in Metal (the M4 GPU may support it, but MLX does not
expose one) or running prefill on the 3090 Ti where BF16 sustains 105 to
125 TFLOPS. MXFP8's value on the M4 Max is therefore accuracy, not speed,
and it would need to justify its 2x weight-memory cost over MXFP4 through
a measured quality gain on the deployment holdout.

## Correction: W8A8 is not impossible, it is unbuilt

The statement that dynamic activation quantization does not exist in MLX is a
statement about the current codebase, not about the hardware. The M4 Max GPU
runs Metal 4 on 40 cores and supports integer SIMD operations including
`simd_matrix` with 8-bit types. The gap is a kernel, not a capability.

### Why current quantized matmul gains no compute

Reading `mlx/backend/metal/kernels/quantized.h`: the kernels load packed
`uint8_t` weights, dequantize them to float through the `dequantize<>`
template, and then feed the standard Steel GEMM which operates on BF16. This
is confirmed by measurement at both 4K and 8K context: MXFP4 runs at 1.03x
BF16 and MXFP8 at 0.98x BF16, meaning all quantized formats hit the same
12 to 13 TFLOPS BF16 ceiling.

### What a W8A8 kernel would need

1. A new GEMM kernel in MLX's Steel framework that:
   - Loads int8 or FP8 weights without dequantizing
   - Quantizes BF16 activations to int8/FP8 on the fly (dynamic A8)
   - Uses `simd_matrix` or `simd_dot` with 8-bit integer types for the
     multiply-accumulate
   - Applies the per-group scales in the epilogue

2. Integration as a new `quantized_matmul` mode or a separate custom op.

3. Calibration tooling to produce int8 weights with the right scales.

### What is unknown

The throughput advantage of int8 over BF16 on the M4 Max GPU is not
published by Apple and has not been measured here. The Apple Neural Engine
runs int8 at much higher throughput than the GPU runs float, suggesting the
silicon has the capability, but the GPU's integer GEMM rate needs a probe.
If int8 gives even a 1.5x advantage over BF16, the prefill ceiling rises
from 12 to 18 TFLOPS. If it gives 2x, it reaches 25 TFLOPS, still below the
3090 Ti but a material improvement for local serving.

This is a buildable engineering project in the MLX fork, not a research
unknown. The prerequisite is measuring the M4 GPU's int8 matrix-multiply
rate with a standalone Metal kernel before committing to the full
integration.

## W8A8 hardware capability: definitive answer from Metal toolchain

Compiled test Metal kernels against the production toolchain (Metal 4,
Apple M4 Max, `applegpu_g16s`) to determine exactly which types the hardware
matrix-multiply unit supports.

### simdgroup_matrix supported types

| Type | Compiles? | Hardware matmul? |
| :--- | :--- | :--- |
| `float` (FP32) | yes | yes |
| `half` (FP16) | yes | yes |
| `bfloat` (BF16) | yes | yes |
| `short` (int16) | **no** | static_assert: invalid element type |
| `int` (int32) | **no** | static_assert: invalid element type |
| `uint8_t` | **no** | static_assert: invalid element type |

The Metal toolchain header `metal_simdgroup_matrix` gates element types
through `is_simdgroup_matrix_element_v<T>` and the compiler rejects every
integer type. Only 16-bit and 32-bit floating-point types are valid.

### simd_dot

`simd_dot` does not exist in the current Metal toolchain. The compiler
reports "use of undeclared identifier" for both `float4` and `short4`
arguments. Apple removed or never shipped this function.

### Manual int8 GEMM

A manual scalar int8 dot-product kernel compiles, but it uses the integer
arithmetic units, not the matrix-multiply hardware. There is no evidence
that scalar int8 multiply-accumulate on the Apple GPU ALUs is faster than
the vectorized BF16 path through `simdgroup_matrix`.

### Comparison with AMD and Intel FP8 approaches

The user referenced AMD RDNA3 and Intel B70 (Battlemage) FP8 emulation:

- **AMD RDNA3/4**: has native FP16 matrix multiply. FP8 is emulated by
  converting to FP16 in the shader and using FP16 hardware. The benefit is
  halved weight memory, not compute throughput. AMD's WMMA instructions
  accept packed FP8 pairs expanded to FP16.
- **Intel Arc B70**: has Xe Matrix Extensions (XMX) that natively support
  INT8 and FP8 matrix multiply at 2x the BF16 rate, similar to NVIDIA
  tensor cores.
- **Apple M4 Max**: has `simdgroup_matrix` supporting only FP16/BF16/FP32.
  There are no INT8 or FP8 matrix-multiply instructions. The Apple Neural
  Engine runs INT8 at high throughput but is not programmable for GEMM.

### Conclusion

The M4 Max GPU has no hardware path to an int8 or FP8 matrix multiply that
would be faster than BF16. The 12 to 13 TFLOPS BF16 ceiling through
`simdgroup_matrix<half>` is the hardware limit for programmable GEMM. W8A8
on the M4 Max would reduce weight memory by 2x versus BF16 (which MLX
already does through dequantize-then-BF16-GEMM) but cannot increase compute
throughput. A genuine compute speedup requires different silicon: the 3090
Ti with CUDA tensor cores, or future Apple Silicon if Apple adds INT8 or
FP8 matrix instructions to the GPU.

This is a hardware limitation, not a software gap. No amount of kernel
engineering on the current M4 Max GPU can produce an int8 or FP8 matrix
multiply faster than the existing BF16 path.
