# Disaggregated prefill study and Flint serving hardening

## Flint serving hardening

`flint224_mxfp4_service.sh` gained three hardening changes:

1. `--prompt-cache-bytes 8GB` bounds KV cache memory. Previously only the
   entry count was bounded, and the live log had already reached 6.22 GB.
2. `--idle-warmup-seconds 600` removes the first-token stall after idle.
3. The `status` verb now reports model list, resident RSS, and the latest
   prompt-cache lines instead of raw launchctl output alone.

`shellcheck -S warning` passes. After restart, the chat prefix-cache repair
still holds: a divergent user turn over a 5,709-token shared system prompt
reuses 5,709 of 5,716 tokens in 0.351 s.

## Prefiller artifact status

`ISTA-DASLab/Qwen3.8-27B-NVFP4-prefiller` holds four decoder-paired variants
(IQ1_S, IQ1_M, IQ2_XXS, IQ2_S), 64 GGUF blocks each, 51.15 GiB total. The
IQ2_S variant was selected for staging. 39 of 64 blocks (8.0 GiB of
12.8 GiB) are stored at
`/Users/kearm/models/Qwen3.8-27B-NVFP4-prefiller`; the remaining transfers
stalled when the Hub's large-file endpoint began timing out while the API
stayed reachable. The same `hf download` command resumes and completes the
set later.

Block format, decoded directly from the GGUF headers:

- One transformer layer per block, `general.architecture = odp`,
  `odp.layer = 0`, seven tensors.
- `q`, `z`, `out`, `gate`, `up`, `down` are GGUF type 40 (NVFP4) with the
  expected shapes for hidden size 5120.
- `ba` stays BF16 and is shared with the decoder, matching the gated-DeltaNet
  state parameters.
- Per-projection FP32 global scales and activation scales ride in KV metadata
  as `odp.scale.<name>` and `odp.act_scale.<name>`.

Hardware constraint: the released runtime requires Blackwell block-scaled
FP4 MMA (`120a`/`121a` PTX) through a CUDA llama.cpp fork. The M4 Max is
Metal-only and B550's RTX 3090 Ti is Ampere sm_86, so this checkpoint cannot
be served here as shipped. This is a hardware blocker, not a format blocker.

## Paper and method

Panferov, Kleinegger, Priyadarshi, Blankevoort, and Alistarh, "Disaggregated
Quantization: Specializing LLM Prefill and Decode," arXiv:2609.26333.

Three levels:

1. **Format disaggregation**: shared weights, compute-native NVFP4 prefill and
   weight-only decode; removes decode activation quantization at no storage
   cost.
2. **Full disaggregation**: separate compute-native prefill weights and
   compact decode weights; recovers low-bit accuracy at the cost of a second
   checkpoint.
3. **Offloaded disaggregated prefill**: streams prefill blocks from SSD
   through reusable ring buffers carved from temporarily unused decode
   weights, keeping accuracy with no added device weight residency.

Training is QADD: quantization-aware distillation where the SFT token mask
selects the phase-specific linear pathway and identifies response targets;
gradients reach the prefill pathway through the representations the decoder
consumes, in one forward-backward pass. Reported on Qwen3.8-27B with the
released IQ1_S decoder, the NVFP4 prefiller lifts MMLU-Pro from 29.04% to
61.54% and MMMU-Pro from 24.39% to 59.65%, and ODP cuts 8K TTFT from
12.27 s to 6.90 s.

## Viability measurement on our stack

The core question for an MLX port is whether two good checkpoints can share a
KV handoff without retraining. Measured directly: the full-256 MXFP4 artifact
prefilled 512 tokens, then the mixed-224 artifact scored the remaining 512
targets using that cache, against the mixed-224 artifact scoring the same
segment with its own cache. Eight agentic windows.

| Metric | Own cache | Cross-checkpoint handoff |
| :---- | ----: | ----: |
| Mean segment NLL | 1.627778 | 1.818009 |
| Segment perplexity | 5.0925 | 6.1596 |
| Mean delta | reference | **+0.190231 nats** |
| Per-window delta | reference | +0.007880 to +0.488257 |

Both artifacts are individually strong, yet the handoff is a large regression.
This reproduces the paper's central claim on our own models: phase-disaggregated
weights require distillation toward a common response objective. Swapping
prefill and decode checkpoints without QADD-style training is not viable.

## MLX implementation plan

1. **Train, then serve.** Freeze the mixed-224 decoder and train an MXFP4
   prefiller on B550 with a QADD-style objective: distill the representations
   the decoder consumes (per-layer hidden states and KV) so the handoff
   distribution matches. The measured +0.190-nat drift is the target metric.
2. **Two-pathway serving.** Extend MLX-LM generation with an optional
   prefill model that builds the KV cache and hands it to the decode model.
   Both must share attention geometry; the Flint pair already does.
3. **SSD streaming.** Store the prefiller as per-layer safetensors and
   double-buffer: load layer N+1 while computing layer N. At roughly 200 MiB
   per layer and NVMe read bandwidth on this machine, streaming should hide
   under compute for prompts beyond a few thousand tokens, matching the
   paper's amortization result.
4. **Format mapping.** NVFP4 (E2M1, FP8 E4M3 microscales, group 16) has no
   native MLX path. For study, convert to MXFP4 (E2M1, E8M0 scales, group
   32), which is a lossy requantization but executes today. A native NVFP4
   dequantize kernel is possible later for correctness work.
5. **Success gate.** Ship only if the disaggregated pair matches the pure
   mixed-224 artifact's holdout NLL within noise and reduces long-prompt
   TTFT; otherwise keep the single-pathway model.

Non-claims: the Flint service hardening was smoke-tested, not load-tested;
the prefiller staging is incomplete; the handoff measurement covers eight
windows of one corpus; and no QADD training has run.
