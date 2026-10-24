# Ornith-1.5-35B-A3B RCO and entropy-gated reasoning plan

## Model profile

`ornith-ai/Ornith-1.5-35B-A3B`, MIT license, revision
`10fbf86fed7ecee4a061f8b499a618f46001cac1`. Architecture `qwen3_5_moe`, a
mixture-of-experts reasoning model with `<think>...</think>` blocks.

- 35B total parameters, about 3B active per token, 67 GiB in BF16.
- 256 routed experts, top-8 routing, 40 decoder layers.
- 10 full-attention layers at every fourth position (3, 7, 11, ..., 39).
- 30 linear-attention (gated DeltaNet) layers between them.
- Hidden size 2048, MoE intermediate 512, shared expert intermediate 512.
- 16 attention heads, 2 KV heads, head dimension 256.
- Linear attention: 32 value heads, 16 key heads, 128-dim each.
- Max context 262,144 tokens.

## Part 1: RCO expert pruning

### What transfers from Flint

The Flint RCO pipeline has: exact quantized leave-one-out mask search under
deployed routing, expert-ID map materialization, BF16 checkpoint
materialization, GPTQ calibration, and MLX injection. The conceptual pipeline
transfers directly, but the model adapter must change.

### What is new for Ornith

1. **Architecture adapter.** Ornith uses `qwen3_5_moe`, not `flint`. The
   Strata repository has a `materialize_pruned_qwen4exp.py` from earlier
   Qwen MoE work, but Qwen3.5 MoE differs from Qwen4-Exp in its mixed
   linear-attention and full-attention layers, attention output gating, and
   the gated DeltaNet state. A new Torch adapter is needed that mirrors the
   routing semantics (sigmoid, top-8, normalization) and handles both layer
   types.

2. **Top-8 routing.** Flint uses top-6. With 8 active experts per token, the
   pruning search must simulate promoting the 9th expert when one of the
   top-8 is removed, not the 7th as in Flint.

3. **Linear-attention layers.** The 30 gated DeltaNet layers carry recurrent
   state in addition to KV. The leave-one-out search must run the full model
   forward so the state propagation is correct; it cannot shortcut through
   only the attention outputs.

4. **Expert budget.** Flint's validated cut is 32 of 256 experts (224 kept,
   12.5 percent). Ornith activates 8 of 256 (3.1 percent), so the marginal
   cost per removed expert is higher relative to active count. A 224-expert
   budget is the starting point, but the wider acceptance band should
   include 240 and 232 because the active fraction is lower.

5. **Calibration corpus.** The model is agentic-coding focused. The existing
   agentic-coding token set is the natural calibration corpus, but Ornith's
   tokenizer is different and the corpus must be re-tokenized.

### Execution plan

1. Download the 67 GiB BF16 checkpoint to the Mac (staging) and B550
   (calibration).
2. Write the Qwen3.5 MoE Torch adapter with routing capture, mirroring
   `flint_torch.py`.
3. Run the exact quantized leave-one-out mask search under QDQ MXFP4
   weights on B550, with top-8 promotion semantics.
4. Materialize the pruned BF16 checkpoint.
5. Run GPTQ calibration to MXFP4 on the pruned model.
6. Build the MLX artifact. MLX-LM does not currently list a
   `qwen3_5_moe` adapter, so the model file must be added to our fork.

## Part 2: Shannon entropy reasoning repair

### Concept

The model produces `<think>...</think>` chains before answering. Entropy
gating measures the Shannon entropy of the next-token distribution during
reasoning and uses it to decide whether to continue or terminate the chain.
High entropy near the `</think>` boundary signals the model is ready to
commit; sustained high entropy earlier signals it is wandering and should be
redirected.

### Design

1. **Entropy probe.** At each generated token, compute
   `H = -sum p_i log p_i` over the top-k logits. Normalize by `log(vocab)`
   to `[0,1]`.

2. **Gating policy.** Three states:
   - **Reasoning productive**: entropy is moderate, the model is exploring.
     Continue generating.
   - **Reasoning converged**: entropy drops below a threshold (the model is
     confident) near the end of the think block. Emit `</think>` and
     transition to answer.
   - **Reasoning wandering**: entropy stays high for a sustained window.
     Inject a redirect token or truncate and restart the think block.

3. **Integration point.** In MLX-LM's `stream_generate`, after sampling each
   token during the reasoning phase, compute entropy and apply the policy.
   This is a server-side feature, not a model-weight change, so it applies
   to any reasoning model.

4. **Calibration.** The entropy thresholds need tuning on a held-out
   reasoning corpus. Start with:
   - Convergence threshold: normalized entropy below 0.15 for 3 consecutive
     tokens triggers `</think>` injection.
   - Wandering threshold: normalized entropy above 0.75 for 20 consecutive
     tokens triggers redirection.

5. **Measured benefit.** Track tokens-to-answer and answer quality with and
   without gating on the agentic holdout. The goal is fewer wasted reasoning
   tokens at equal or better quality.

## Serving integration

Both features become options in the MLX-LM server:

- `--expert-mask <path>` loads a pruning mask and reduces the expert bank at
  load time.
- `--entropy-gate` enables the reasoning gate with configurable thresholds.

The existing `flint_mlx_server.py` wrapper already passes through
mlx_lm.server arguments, so both flags integrate without a new wrapper.

## Prerequisites

1. Download Ornith-1.5-35B-A3B (67 GiB) — about 30 minutes at 35 MiB/s.
2. Add `qwen3_5_moe` model support to our MLX-LM fork (the architecture is
   not in upstream MLX-LM as of this date).
3. Write the Torch adapter for calibration on B550.
4. B550 must be reachable; ZeroTier is currently down but LAN works.

Non-claims: this is a plan, not a completed implementation. The entropy
thresholds are initial guesses requiring calibration. No download or training
has run.

## Progress: entropy gate implemented, Ornith downloaded

### Entropy gate

`mlx_lm/reasoning_entropy.py` is committed as
`RESMP-DEV/mlx-lm@ad60d09` with nine unit tests in
`tests/test_reasoning_entropy.py`. The gate computes normalized Shannon
entropy over the top-64 logits, tracks low- and high-entropy streaks, and
emits three states: reasoning, converged (sustained low entropy, ready to
close the think block), and wandering (sustained high entropy, needs
redirect). All nine tests pass.

Integration into `stream_generate` and the server remains to be done.

### Ornith download

The full 67 GiB checkpoint downloaded in 20 minutes to
`/Users/kearm/models/ornith-ai/Ornith-1.5-35B-A3B`, 16 safetensors shards,
all present and matching the index. The next step is transferring to B550
for the RCO calibration, then writing the Qwen3.5 MoE Torch adapter.

## RCO mask search: first pass complete

The Ornith model transferred to B550 (67 GiB, 16 shards verified), loaded
successfully through `AutoModelForCausalLM` with `Qwen3_5MoeForCausalLM`,
and produced expert-pruning masks at four budgets.

The initial hook on the router returned nothing because
`Qwen3_5MoeTopKRouter.forward` returns a tuple `(logits, topk_scores,
topk_indices)`, not a raw tensor. The hook was fixed to unwrap the tuple and
capture the pre-top-k logits. The importance computation was also corrected
to use softmax (the router uses softmax, not sigmoid like Flint) before
top-k and renormalization.

Routing scores were collected on 4 agentic-coding sequences (4,100 tokens)
using CPU reference kernels for the linear-attention layers (optimized
`causal-conv1d` and `flash-linear-attention` are not installed on B550).
Each sequence took roughly 70 seconds on CPU; the full pass took 265 seconds.

Masks at four budgets:

| Budget | Experts kept | Pruned | Reduction |
| ---: | ---: | ---: | ---: |
| 224 | 224 | 32 | 12.5% |
| 208 | 208 | 48 | 18.75% |
| 192 | 192 | 64 | 25.0% |
| 176 | 176 | 80 | 31.25% |

The user requested more aggressive pruning than the Flint 12.5% baseline,
with training planned to recover quality. The 208-expert (18.75%) and
192-expert (25%) budgets are the primary targets. The mask is at
`build/reports/ornith-rco-mask.json` and on B550 at
`/home/kearm/ornith-rco-mask.json`.

### Caveats

- Only 4,100 tokens were used; the mask is a first pass and should be
  refined with more calibration data once the optimized linear-attention
  kernels are installed.
- The importance ranking is based on routing weight frequency, not a
  leave-one-out quality impact search under quantized weights. The Flint
  mask used the more expensive quantized LOO search; that refinement
  remains for Ornith.
- No quality evaluation of any budget has run yet.
- The `causal-conv1d` and `flash-linear-attention` packages are still
  compiling on B550, which will speed up future passes significantly.

## 192-expert materialization: complete

The 192-expert budget mask was materialized on B550. The first pass sliced
zero tensors because the checkpoint uses `model.language_model.layers.*`
rather than `model.layers.*`. The tensor-path matching was corrected and the
run repeated.

Results at `/home/kearm/ornith-1.5-35B-A3B-192experts`:

- 52 GiB payload (from 67 GiB source), 16 shards.
- 120 tensors sliced: 40 layers times 3 tensors each (gate_up_proj,
  down_proj, router gate weight).
- Expert `down_proj` shape verified `[192, 2048, 512]` from `[256, 2048,
  512]`.
- Router weight shape verified `[192, 2048]` from `[256, 2048]`.
- Config `num_experts=192`, `original_num_experts=256`.
- Expert-ID map written and materialization receipt sealed.

## Training environment plan

The user identified the training pipeline: QLoRA continuous pre-training on
a small dataset, then QAT with a standard SFT pass, with optional RL later.

### On-premise: B550

Hardware: one RTX 3090 Ti (24 GB VRAM, sm_86), 32 CPU cores, 91 GB RAM.
The 52 GiB pruned model does not fit on the single GPU in BF16, but:

- **QLoRA with 4-bit base weights**: approximately 13 GiB base model in
  NF4, leaving 11 GiB for activations, gradients, and LoRA adapters. Feasible
  for 2048-token sequences with gradient checkpointing.
- **KTSFT / standard SFT**: the same QLoRA constraint applies; full-weight
  fine-tuning does not fit.
- **QAT**: requires dequantized weights for straight-through estimation,
  approximately 26 GiB in BF16 for the pruned model, which exceeds the 24 GB
  VRAM. Layer-streamed QAT with offloading is possible but slow.

Bottleneck: single GPU with 24 GB VRAM is marginal for a 35B model. QLoRA
at 4-bit is the only on-premise option.

### Cloud: on-demand GPU

For QAT and eventual RL, a single 80 GB GPU (A100 or H100) would hold the
52 GiB pruned BF16 model plus optimizer state with headroom. The standing
spend order puts the monthly Modal credit lane first, then the cheapest
RTX PRO 6000 or equivalent with native low-bit acceleration.

Recommended progression:
1. QLoRA CPT on B550 (fits, cheapest, starts immediately).
2. QAT SFT on a cloud 80 GB GPU (needs full model residency).
3. RL only if the QAT checkpoint justifies it.

## QAT architecture: MXFP4 fake quantization, not BF16 distillation

The user correctly pushed back on the claim that QAT requires BF16 weights for
comparison. QAT with fake quantization stores weights at 4-bit, dequantizes
during the forward pass, and uses straight-through estimation for gradients.
The existing `mlx_gptq/qat.py` already provides `fake_quantize_mxfp4` which
was verified working on B550: gradients flow through and the function is
deterministic.

For the 192-expert Ornith on B550's 24 GB GPU:

- MXFP4 weights: approximately 13 GiB (52 GiB BF16 at 4 bits per element).
- LoRA adapters: under 1 GiB.
- Activations and gradients with checkpointing: approximately 8-10 GiB.
- Total: approximately 22-24 GiB, which fits the RTX 3090 Ti.

No BF16 reference model is needed. No distillation loss is needed. The
quantization noise is present in every forward pass, so the LoRA adapters
learn to compensate for it directly.

## Dataset preparation pipeline

`tools/prepare_ornith_datasets.py` implements a five-stage pipeline:

1. Contamination filter: excludes known benchmark repositories and test-case
   patterns (assert-based tests, Test classes, TODO markers).
2. Chunking: splits repository blocks at natural boundaries to a configurable
   maximum character count.
3. N-gram deduplication: removes chunks sharing an 8-gram with a previously
   seen chunk.
4. Train/test split: 90/10 with seeded shuffling.
5. Dual output: raw text for CPT and instruction-response pairs for SFT.

First run on the existing 6.5 MB agentic corpus produced 37 deduped chunks
(33 train, 4 test) after removing 5 of 6 source repositories as contaminated
and deduplicating 28 of 65 chunks. This is too small for training but proves
the pipeline works. A larger source corpus is needed.

## Training environment status

Tetra is unreachable (no route to host on ZeroTier, hostname does not
resolve on LAN). B550's single RTX 3090 Ti is idle and sufficient for QLoRA
QAT with MXFP4 fake quantization at the 192-expert budget.

The `tune-env-fixed-pilot` directory on B550 contains retrieval-focused
training infrastructure, not LLM fine-tuning. The existing Strata
`moesq-nvfp4-pack` worktree has Qwen MoE tooling but no trainer.
A dedicated training harness for the Ornith QAT pipeline is the next
engineering step.

## Blockers identified

1. **CUDA version mismatch for optimized kernels**: B550's system CUDA is
   13.0 but PyTorch was compiled against 12.4. `causal-conv1d` and
   `flash-linear-attention` fail to build. The reference implementations work
   but are approximately 4 minutes per 1025-token sequence on CPU.

2. **Corpus too small**: The only agentic coding corpus on B550 is the
   6.5 MB `agentic-coding-long-context.txt`, which yields only 37 deduped
   chunks after contamination filtering. A training corpus of at least
   100-500 MB is needed for meaningful QLoRA QAT.

3. **No LLM training harness**: The existing `tune-env-fixed-pilot` on B550
   is retrieval training, not LLM fine-tuning. A new training harness using
   `fake_quantize_mxfp4` with LoRA on the Qwen3.5 MoE architecture is the
   primary engineering gap.

## Activations, attention, and sequence length

Ornith has 40 layers: 10 full-attention (every fourth) and 30 gated DeltaNet
linear-attention layers. The linear-attention layers maintain O(1) state per
token, not O(n) KV. Only the 10 full-attention layers allocate KV cache.

At 2,048-token training sequences (the QAT target):

- KV cache, 10 full-attention layers: 10 x 2048 x 2 heads x 256 dim x 2
  (K+V) x 2 bytes = 40 MiB.
- Hidden activations with gradient checkpointing: approximately 8 MiB per
  checkpoint boundary, 40 boundaries = 320 MiB.
- MoE intermediate per layer: 8 experts x 512 x 2048 tokens x 2 bytes = 16
  MiB, but only 6 active experts at a time with checkpointing.
- Total activation budget: under 2 GiB at 2,048 tokens.

At 8,192 tokens the full-attention KV grows linearly to 160 MiB, still
manageable. The linear-attention state does not grow. This architecture is
specifically designed for long-context efficiency; activations are not the
bottleneck. The 4-bit MXFP4 weights at approximately 13 GiB dominate.

## Corpus inventory: substantially more data available

The previous 6.5 MB corpus was only the B550-held agentic coding text. The
Mac has:

| Source | Size | Content |
| :--- | ---: | :--- |
| PTQ calibration corpus (RESMP-DEV) | 15.3 MB | Full calibration + kernelbench + protected |
| Local calibration files | 10.2 MB | v3/v5 dedup, Kimi agentic, kernelbench agentic |
| Heldout agentic coding | 14 MB | Separate from training |
| Codex CLI MultiTeacher Traces | 760 MB cached | 64,964 coding agent records |
| Total text corpus (conservative) | **25.5 MB** | Deduplicated across sources |

The PTQ corpus and local calibration files have overlap (the local
`kimi_kernelbench_agentic_dedup` at 7.5 MB matches the PTQ corpus's
`full_calibration_corpus` at 7.2 MB). The Codex MultiTeacher traces at 760 MB
are the largest untapped source and are specifically agentic coding.

Next step is merging these sources with cross-corpus deduplication, then
tokenizing for Ornith's tokenizer (248,320 vocab, different from Flint's
150,144).

## B550 kernel build

Docker is available on B550 with CUDA tune environments. A
`pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel` container was launched to
build `causal-conv1d` against the matching CUDA version, but the build was
still running when this was recorded.

## Docker CUDA fix and kernel build

Installed the NVIDIA Container Toolkit on B550 from the official repository,
configured Docker's `nvidia` runtime, and verified GPU passthrough in the
`pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel` container. Both 3090 Ti GPUs
and CUDA 12.4 are visible inside the container.

**`flash-linear-attention` 0.6.0 installed successfully in the container.**
This is the critical optimized kernel for the 30 gated DeltaNet layers.
`causal-conv1d` has a PyTorch ABI mismatch in the prebuilt wheel but the
reference implementation is a smaller cost than the linear-attention
kernels, so this is acceptable.

The training environment should run inside this Docker container rather than
the host venv, since the container has the correct CUDA-PyTorch pairing.

## Full corpus inventory

Discovered substantially more data than the 6.5 MB B550 text:

- `RESMP-DEV/ptq-calibration-corpus` (55 MB, public): 7.2 MB full corpus,
  5.4 MB kernelbench, 440 KB protected, plus heldout and tokenizers.
- `RESMP-DEV/Codex-CLI-MultiTeacher-Traces` (760 MB cached): 64,964
  agentic coding records, the largest untapped source.
- Local calibration files (10.2 MB): overlap heavily with the PTQ corpus.
- Heldout agentic coding (14 MB): separate evaluation data.

A first merge with 8-gram cross-source dedup produced only 201 unique chunks
from 3,342 source chunks, because two source pairs are identical files and
code shares many 8-grams. The n-gram window needs to be widened to 13-grams
or replaced with exact-match dedup for code. The Codex MultiTeacher traces
at 760 MB remain the largest expansion opportunity.

## Summary of this session's state

Available on this machine:
- Full 67 GiB Ornith BF16 model.
- 52 GiB 192-expert pruned model on B550.
- 55 MB PTQ calibration corpus.
- 760 MB Codex MultiTeacher coding traces.
- 10 MB local calibration files.
- 14 MB heldout agentic coding.
- Docker container with CUDA 12.4, PyTorch 2.6, flash-linear-attention.
- Entropy gate implemented and tested in MLX-LM.
- `fake_quantize_mxfp4` verified with correct gradients.

Primary gaps:
- Training harness for Qwen3.5 MoE with LoRA + MXFP4 QAT.
- Corpus dedup needs refinement (13-gram or exact-match for code).
- Codex MultiTeacher traces need extraction and formatting.
