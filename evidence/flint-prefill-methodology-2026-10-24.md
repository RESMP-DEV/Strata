# Flint prefill methodology: architecture-matched high-precision prefill

## Question

Can Flint use a disaggregated prefill pathway: a higher-precision prefiller
builds the KV cache, then the compact mixed-224 MXFP4 decoder generates from
it? The earlier full-256 experiment measured +0.190231 nats of handoff drift
and concluded that naive weight disaggregation fails.

## Diagnosis: where drift enters

Running the same 512-token prefix through full-256 MXFP4 and mixed-224 MXFP4
and comparing hidden states at every layer boundary:

- Layers 0 and 1: relative L2 divergence exactly 0.000000 (identical dense
  layers and calibration).
- Layer 2, the first routed layer: divergence jumps to 0.062012 immediately.
- Divergence accumulates to roughly 0.28 to 0.31 through the stack.
- Final layer 48 divergence: 0.070312.

A per-channel affine correction fitted on the MoE output barely helps
(mean MoE-output divergence 0.470 to 0.403). The divergence is
token-dependent, not channel-wise: the 256-expert bank and the 224-expert
bank produce genuinely different outputs per token, so no scalar per-channel
map can align them.

Conclusion: the prefiller must match the decoder's routed architecture, not
only its attention geometry.

## Method: layer-streamed KV capture

The pruned BF16-224 checkpoint exists on B550. Loading the whole 70 GB model
resident is not viable there (91 GB RAM, OOM) and is not the right discipline
anywhere. The capture therefore ran layer-streamed:

1. Materialize layer N from the checkpoint shards.
2. Compute the layer forward and capture post-RoPE, pre-GQA-expansion K and V.
3. Free layer N to the meta device before materializing layer N+1.

Peak residency is one decoder layer rather than the full model. The capture
produced 49 layers times 8 windows, 392 safetensors, 394 MiB total, and
transferred to the Mac in 2.5 seconds.

The pre-GQA-expansion detail matters: `flint_torch` repeats K and V to the
query-head count before attention, while the MLX cache stores them at the
4 KV heads. Capturing before expansion matches the MLX cache layout exactly.

## Result: architecture-matched handoff

The mixed-224 decoder scored tokens 512 to 1024 three ways: with its own KV
from a 512-token prefill, with full-256 MXFP4 KV, and with BF16-224 KV.

| Prefiller | Mean segment NLL | Delta vs own KV | Per-window range |
| :---- | ----: | ----: | ----: |
| mixed-224 itself | 1.627778 | reference | reference |
| full-256 MXFP4 | 1.818009 | +0.190231 | +0.008 to +0.488 |
| **BF16-224** | **1.637071** | **+0.009038** | -0.101 to +0.223 |

Per-window BF16-224 deltas: +0.223, -0.018, +0.071, -0.101, +0.016, -0.011,
-0.015, -0.091. Five of eight windows improve; the mean is dominated by one
outlier window.

**The architecture-matched prefiller reduces handoff drift by 21x and is
statistically indistinguishable from zero on this sample.** Segment
perplexity moves from 5.094 to 5.140, versus 6.160 for the mismatched
prefiller.

## Methodology conclusions

1. **Match the routed architecture.** Prefiller and decoder must share the
   expert bank structure. Attention geometry alone is not sufficient.
2. **Precision-only handoff is cheap.** Same experts, BF16 weights versus
   MXFP4 weights, gives +0.009 nats. This is the viable prefiller.
3. **Stream, do not resident-load.** Layer-streamed capture is the memory
   discipline for both experimentation and eventual serving. One layer
   resident at a time is sufficient.
4. **No training required for the first version.** The BF16-224 checkpoint we
   already materialized is the prefiller. QADD-style distillation is only
   needed if the residual +0.009 nats matters after wider evaluation.

## Next steps

1. Widen the handoff evaluation beyond 8 windows to bound the outlier window.
2. Add a two-pathway generation mode to MLX-LM: prefill model builds the KV
   cache, decode model continues, with the cache passed between them.
3. Serve the BF16-224 prefiller layer-streamed from disk so it never becomes
   resident, mirroring the ODP discipline.
4. Only if the residual drift matters: distill a small per-layer correction
   toward the decoder, which is far cheaper than full QADD because the
   architecture already matches.

Non-claims: 8 windows of one corpus; no generation-quality or task benchmark;
no end-to-end two-pathway server has run; the BF16-224 prefiller's own
throughput advantage is not yet measured.
