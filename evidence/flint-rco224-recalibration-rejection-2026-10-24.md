# Flint RCO-224 post-pruning GPTQ recalibration, rejection, and release seal

## Question

The 224-expert mask is validated: the sliced artifact holds perplexity parity
with the full 256-expert MXFP4 model. The remaining question was whether
rerunning GPTQ calibration on the materialized 224-expert BF16 checkpoint
improves the deployed artifact.

## Stage-A calibration on B550

The pruned BF16 source is `/home/kearm/flint-qdq-224-bf16` (32,222 tensors,
70,102,064,704 bytes, 224 experts per routed layer). Its expert-ID map SHA-256
is `d65ae9356b20534c786f2998c7977f33a414b76f97f19ae707f53cb75bb670a4`.

Calibration ran with `mlx_gptq.calibrate` in MXFP4 mode, 4-bit E2M1 elements,
group size 32, E8M0 scales, safe-scale search, 256 calibration windows of
2,048 tokens, seed 17, calibration token SHA-256
`240415002e578a293c92f81af897d34279f2dee04e5c48b233a6d3205a143f77`. The
finished manifest holds 31,927 tensors: 31,584 routed-expert tensors plus 343
non-expert linear tensors. `mlx_gptq.validate_artifacts` reported
`status: verified`, 31,927 tensors, and zero failures.

Batch provenance is mixed: layers 0-1 used batch 4 after a coexistence OOM,
layers 2-48 used batch 1. A later batch-4 probe through layer 2 produced
byte-identical q/scales to the batch-1 run, so batch size does not explain the
result.

The artifact directory transferred to the Mac in 89 seconds. All 54 files
matched SHA-256 between B550 and the Mac.

## Injection

`tools/inject_flint_mlx_mxfp4.py` injected the recalibrated q/scales into a
fresh MLX artifact: 484 tensors injected, zero tensors left as RTN, and zero
unused calibration artifacts. The router, shared expert inputs, and dense
layer 0-1 weights stayed byte-identical where the activations are identical.

The injector carries ten unit tests, including a tiny-fixture integration test
that checks packed codes, scale dtype, router preservation, unused-artifact
rejection, expert-count guards, and tensor-for-tensor parity against the
canonical `mlx_gptq.pack.inject` Stage-B packer. The fixture caught and fixed
a real bug before the 18 GB run: single-expert 2D tensors were being stacked
with a spurious leading axis.

A full canonical rebuild with `mlx_gptq.pack.inject` injected the same 484
tensors and reproduced the recalibrated artifact's mean NLL, perplexity, and
top-1 exactly. The injector is therefore exonerated; the measured difference
comes from the calibration itself.

## Holdout result

All evaluations used the physical artifact, no runtime mask, 32 agentic-coding
windows of 1,024 transitions, and token file SHA-256
`46e9feb829efe1a88c637f964843959913a4ad294681186a2744c5eb3da50aa4`.
Paired deltas are candidate minus baseline over whole-window means, 10,000
bootstrap resamples, seed 173.

| Variant | PPL | Mean NLL | Top-1 |
| :---- | ----: | ----: | ----: |
| Full 256 MXFP4 | 6.207109 | 1.825695 | 66.891% |
| Release 224, full-model GPTQ | 6.206095 | 1.825532 | 66.675% |
| Hybrid: new experts only | 6.389420 | 1.854643 | 66.586% |
| Hybrid: new non-experts only | 6.418111 | 1.859124 | 66.479% |
| Recalibrated 224 | 6.659809 | 1.896091 | 66.202% |

- Release 224 versus full 256: paired NLL delta -0.000163, 95% CI
  [-0.049701, +0.044620], not significant.
- Recalibrated 224 versus release 224: paired NLL delta +0.070559, 95% CI
  [+0.039346, +0.108662], significant.
- Recalibrated experts only: +0.029112, CI [+0.012870, +0.046732], significant.
- Recalibrated non-experts only: +0.033592, CI [+0.014966, +0.053574],
  significant.

A control re-run of the release artifact reproduced its stored perplexity
exactly (6.2060948161381635), so the evaluation environment is stable.

## Diagnosis evidence

Layers 0 and 1 are dense and precede every MoE layer. Their recalibrated
codes are bit-identical to the release artifact's codes. At layer 2, the first
MoE layer, q/k/v codes remain identical while `o_proj` and shared-expert codes
diverge. Both halves of the recalibration degrade quality independently and by
similar amounts, which is the signature of a systematic activation mismatch
from the first routed layer onward rather than a packing or naming error.

Router weights at layers 2, 20, and 48 are byte-identical between the pruned
BF16 source and both MLX artifacts, the expert-ID maps match row-for-row
across all 47 routed layers, and the routing configuration fields match
exactly. Calibration settings, token file, algorithm, clip, damping, and seed
also match the original full-model run.

The precise root cause inside the materialized-model activation path is not
fully isolated. The rejection is therefore stated for this materialization and
calibration stack, not for all post-pruning recalibration.

## Decision

Post-pruning GPTQ recalibration is rejected. The release keeps the validated
full-model GPTQ calibration that the sliced 224 artifact already carries.

The release artifact is
`/Users/kearm/models/RecursiveSI-Flint-40B-A2.5B-MLX-GPTQ-MXFP4-224`. Its
model card now credits RCO (Helcig and Alistarh), GPTQ (Frantar, Ashkboos,
Hoefler, and Alistarh), Recursive Flint at revision
`2a247be0c0aec895ccb0ac7ca92229ec6df37288`, MLX and MLX-LM, and the OCP MX
format. The card states plainly that the pruning is an RCO-adapted budgeted
objective with exact quantized leave-one-out selection, not the stock
projected Gumbel straight-through optimizer.

The directory carries `CITATION.cff`, `THIRD_PARTY_NOTICES.md`, and
`recalibration-experiment.receipt.json`. `artifact-manifest.json` records the
quality numbers, the rejection, the serving endpoint, and per-file SHA-256.
`shasum -a 256 -c SHA256SUMS` passed for all 19 files.

## Serving validation

The resident service `dev.resmp.flint224-mxfp4` at `http://127.0.0.1:8084`
still serves the release artifact. Live checks passed for health, model
listing, a non-stream chat completion returning `SERVICE_OK` with
`finish_reason: stop`, SSE streaming with 82 events and a `[DONE]` terminator,
twenty top logprobs per emitted token, and a four-request concurrent burst in
0.86 seconds. These are functional smokes, not throughput claims.

## Publication

The first release was published as
[RESMP-DEV/Flint-40B-A2.5B-RCO-224-MLX-GPTQ-MXFP4](https://huggingface.co/RESMP-DEV/Flint-40B-A2.5B-RCO-224-MLX-GPTQ-MXFP4)
at commit `3946881277321da077df0b34d88c5303007adb70`. The repository was
created private first; the org's private storage limit rejected the initial
commit, so the repository was made public before the payload commit, which is
the intended final visibility.

After the mixed-calibration finding, the same repository was updated to the
better artifact at commit `601404dbe64975692423b9058e1feba7f40e61b9`. Xet
content-addressing reused the unchanged chunks from the first release, so the
update transferred about 4.92 GB in 24.5 minutes. All 21 released files were
verified by content hash: the LFS payloads through their Xet OIDs and the
small files by download and SHA-256. The publication receipts are
`build/reports/flint/hf-publication-rco224-receipt.json` and
`build/reports/flint/hf-publication-rco224-mixed-receipt.json`.

## Non-claims

- No task-level agentic benchmark was run.
- The holdout is one agentic-coding corpus; the CI bounds window sampling
  noise, not corpus bias.
- The recalibration rejection is specific to this materialization and
  calibration stack.
- No QLoRA, CPT, or SFT has run.

## Follow-up: the regression is layer-local, and a mixed calibration is better

The blanket rejection above is correct for whole-model recalibration, but it
is not the whole story. Block bisection of the same holdout shows the damage
is concentrated in the early and middle MoE layers while a late band improves.

| Recalibrated block | PPL | Paired NLL delta vs sliced 224 | 95% CI | Significant |
| :---- | ----: | ----: | ----: | :---- |
| Layers 2-12 | 6.405000 | +0.031547 | [+0.011517, +0.055056] | yes, worse |
| Layers 13-24 | 6.541808 | +0.052682 | [+0.032362, +0.074386] | yes, worse |
| Layers 25-36 | 6.041248 | -0.026921 | [-0.039068, -0.015124] | yes, better |
| Layers 37-48 | 6.269345 | +0.010140 | [+0.003301, +0.018619] | yes, worse |

Layer 2 alone is neutral (PPL 6.202759, delta -0.000538, not significant), so
the first routed layer is not the problem; the damage accumulates through the
early and middle stack.

The layers 25-36 gain replicates independently in both halves of the window
set. Windows 0-15 improve from mean NLL 1.772393 to 1.750897 (-0.021496) and
windows 16-31 improve from 1.878671 to 1.846324 (-0.032347).

`tools/inject_flint_mlx_mxfp4.py` gained a `--layers` selection so a partial
injection is a first-class operation rather than a hand-swapped hybrid. The
feature carries tests for range parsing, backwards-range rejection, empty
selection, layer extraction, full-injection equivalence, and rejection when a
selection matches no artifacts. The production run injected 120 tensors,
intentionally skipped 364 tensors outside the band, and consumed every
relevant calibration artifact. Its measured PPL, mean NLL, and top-1 match the
hybrid exactly.

The resulting artifact is
`/Users/kearm/models/RecursiveSI-Flint-40B-A2.5B-RCO-224-MIXED-MLX-GPTQ-MXFP4`:

| Model | PPL | Mean NLL | Top-1 |
| :---- | ----: | ----: | ----: |
| Full 256 MXFP4 | 6.207109 | 1.825695 | 66.891% |
| Sliced 224, full-model calibration | 6.206095 | 1.825532 | 66.675% |
| Mixed 224, layers 25-36 recalibrated | 6.041248 | 1.798611 | 67.035% |
| Full post-pruning recalibration | 6.659809 | 1.896091 | 66.202% |

Selection caveat: the 25-36 band was chosen by bisection on this 32-window
holdout and then checked on both of its halves. It was not selected on a fully
disjoint corpus, so the band is a measured engineering decision for this
holdout rather than a general law. The artifact's model card and
`mixed-calibration.receipt.json` both state this limitation.

The resident `dev.resmp.flint224-mxfp4` service was repointed to the mixed
artifact and revalidated live: health, model listing, a `SERVICE_OK`
completion with `finish_reason: stop`, SSE streaming with 81 events and a
`[DONE]` terminator, twenty top logprobs per emitted token, and a four-request
concurrent burst in 0.878 seconds. The launcher change is one `MODEL` line in
`/Users/kearm/mlx-stack/scripts/flint224_mxfp4_service.sh`.
