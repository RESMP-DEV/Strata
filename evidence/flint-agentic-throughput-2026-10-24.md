# Flint agentic serving throughput, 2026-10-24

## Realistic workload benchmark

Resident mixed-224 MXFP4 service, 24,000-character shared system prompt
(5,720 tokens), eight different user turns, 96 output tokens each.

### Sequential agentic loop

| Turn | Elapsed | Cached tokens | Note |
| ---: | ---: | ---: | :--- |
| 0 | 52.273 s | 0 / 5,720 | cold service: shader compile plus full prefill |
| 1 | 1.176 s | 5,709 / 5,720 | prefix cache hit |
| 2 | 1.176 s | 5,709 / 5,719 | prefix cache hit |
| 3 | 1.171 s | 5,709 / 5,720 | prefix cache hit |
| 4 | 1.167 s | 5,709 / 5,721 | prefix cache hit |
| 5 | 1.162 s | 5,709 / 5,719 | prefix cache hit |
| 6 | 1.163 s | 5,709 / 5,719 | prefix cache hit |
| 7 | 1.180 s | 5,709 / 5,723 | prefix cache hit |

Steady state is **1.17 seconds per full agentic turn** including 96 generated
tokens, a 45x reduction from the cold turn. The cache hit rate is 99.8
percent of prompt tokens.

A new session with the same system prompt and a different first turn also
hits: 1.180 s with 5,709 of 5,719 tokens cached.

### Concurrent bursts, all sharing the system prompt

| Concurrency | Wall | Aggregate output | Cached |
| ---: | ---: | ---: | ---: |
| 2 | 1.451 s | 132.3 tok/s | 5,709 each |
| 4 | 2.089 s | 183.9 tok/s | 5,709 each |
| 8 | 4.216 s | 182.2 tok/s | 5,709 each |

Aggregate output saturates near 184 tok/s at concurrency 4; the incremental
concurrency-8 stream adds wall time rather than throughput, so four is the
practical decode concurrency for this service configuration.

## Prefill throughput at the real prompt size

In-process, identical harness, the MXFP4 service resident throughout:

| Model | Tokens | Cold | Warm | Warm tok/s |
| :--- | ---: | ---: | ---: | ---: |
| BF16 | 5,720 | 59.02 s | 12.80 s | 447 |
| BF16 | 8,192 | 8.41 s | 7.86 s | 1,042 |
| MXFP4 | 5,720 | 4.73 s | 4.96 s | 1,154 |
| MXFP4 | 8,192 | 9.06 s | 9.46 s | 866 |

BF16's low resident footprint (251 MiB, mmap paging only active experts)
comes at the cost of macOS evicting its clean file-backed pages while the
19 GB MXFP4 service stays resident, so BF16 keeps re-reading from NVMe. At
the 5,720-token system prompt BF16 prefill is 2.6x slower than MXFP4; at
8,192 tokens BF16 is 1.2x faster as prefill becomes compute-bound.

## Interpretation

The prefix cache repair, not BF16 prefill, is the dominant serving win: the
45x steady-state reduction comes from reusing 5,709 of 5,720 prompt tokens.
The cold prefill is paid once per system prompt, and the disaggregated BF16
prefiller would make that once-cost 12.8 seconds instead of 5.0 seconds
while the quality effect is within noise. The paper's disaggregation gains
are largest for 1-to-2-bit decoders where a prefiller recovers accuracy; at
our 4-bit MXFP4 decode the headroom is small.

For the current deployment the recommendation is: keep mixed-224 MXFP4 for
both phases, rely on the repaired prefix cache, and revisit a separate
prefiller only if decode moves below 4 bits.

Non-claims: single host, one prompt corpus, eight sequential turns and three
burst sizes; no task-quality benchmark; the 52-second cold turn includes
first-request server overhead beyond raw prefill.

## BF16 tensor throughput: 3090 Ti versus M4 Max

B550 reachable on LAN (ZeroTier still down). GPU 0 is idle, GPU 1 is VFIO
guest-owned. Raw BF16 matmul, identical shapes, PyTorch CUDA on the 3090 Ti
and MLX on the M4 Max:

**Corrected after fixing the MLX benchmark.** The initial M4 Max numbers
(261-290 TFLOPS) were wrong by roughly 20x because `mx.eval(c)` was called
after the timing loop, so 19 of 20 lazy operations were never evaluated.
With `mx.eval(c)` inside the loop:

| Shape (M×K×N) | 3090 Ti | M4 Max | 3090 Ti advantage |
| :--- | ---: | ---: | ---: |
| 2048×5120×5120 | 109.4 TFLOPS | 13.8 TFLOPS | 7.9x |
| 5720×2048×5120 | 104.7 TFLOPS | 14.1 TFLOPS | 7.4x |
| 8192×2048×17408 | 121.6 TFLOPS | 14.4 TFLOPS | 8.4x |
| 4096×5120×5120 | 125.0 TFLOPS | 14.1 TFLOPS | 8.9x |

The 3090 Ti is **7.4 to 8.9 times faster** for BF16 matmul. This is
consistent with the hardware: the Ampere GA102 tensor cores deliver roughly
125 TFLOPS BF16 at good utilization, while the M4 Max GPU sustains about
14 TFLOPS BF16. The user's hypothesis was correct; the earlier contrary
claim was a benchmark bug.

This also explains why GPTQ calibration runs on B550 rather than locally,
and why BF16 prefill on the M4 Max was slower than expected: the M4 Max has
roughly one-eighth the BF16 compute of the 3090 Ti. The earlier end-to-end
prefill measurements (mixed-224 MXFP4 at 1,154 tok/s, BF16 at 447 tok/s at
5,720 tokens) remain valid because those went through the model forward
where evaluation is forced by the KV cache state.
