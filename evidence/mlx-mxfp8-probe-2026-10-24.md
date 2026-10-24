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
