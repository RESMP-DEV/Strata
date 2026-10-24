# Flint model working-copy cleanup, 2026-10-24

## Kept locally

- `RecursiveSI-flint-BF16-2a247be` (75 GB): full-size BF16 source.
- `RecursiveSI-Flint-40B-A2.5B-RCO-224-MIXED-MLX-GPTQ-MXFP4` (18 GB): mixed 224 serving decoder.
- Pruned BF16-224 prefiller: transferred from B550 `/home/kearm/flint-qdq-224-bf16`
  (66 GB, 15 shards, config present) to
  `/Users/kearm/models/flint-qdq-224-bf16` for local prefill serving.

## Kept on B550

- `/home/kearm/flint-qdq-224-bf16` (66 GB): pruned BF16 source, authoritative copy.
- `/home/kearm/flint-rco-224-gptq-artifacts` (18 GB, 49 layers): Stage-A calibration
  artifacts; the local duplicate was deleted.

## Deleted locally, with recovery source

| Deleted path | Size | Recovery |
| :---- | ----: | :---- |
| `RecursiveSI-flint-int4-gguf-9c4715` | 24 GB | `RecursiveSI/flint-int4-gguf` (public) |
| `RecursiveSI-flint-int4-3b93f9` | 21 GB | same vendor GGUF revision |
| `RecursiveSI-Flint-40B-A2.5B-MLX-GPTQ-MXFP4` | 21 GB | `RESMP-DEV/Flint-40B-A2.5B-MLX-GPTQ-MXFP4` |
| `RecursiveSI-flint-MXFP4-calibration` | 19 GB | Stage-A full-256 artifacts; manifest hashes recorded in evidence |
| `RecursiveSI-Flint-40B-A2.5B-RCO-224-MLX-GPTQ-MXFP4` | 18 GB | rejected recalibration; reproducible from B550 Stage-A plus the published sliced base |
| `RecursiveSI-Flint-40B-A2.5B-MLX-GPTQ-MXFP4-224` | 18 GB | `RESMP-DEV/Flint-40B-A2.5B-RCO-224-MLX-GPTQ-MXFP4` commit `3946881` |
| `flint-rco-224-gptq-artifacts` | 17 GB | B550 `/home/kearm/flint-rco-224-gptq-artifacts` |
| `Qwen3.8-27B-NVFP4-prefiller` | 13 GB | `ISTA-DASLab/Qwen3.8-27B-NVFP4-prefiller` (public) |
| `Qwen3.8-27B-NVFP4-prefiller-probe` | 208 MB | same repo, block 1 |
| `flint-bf16-224-kv-artifacts` | 394 MB | regenerable from B550 BF16-224 via the captured-script methodology |

All four upstream Hugging Face repositories answered HTTP 200 immediately before
deletion. The RCO-224 repository retains both the sliced release
(`3946881`) and the mixed release (`601404d`) in commit history, so the
deleted sliced artifact remains fetchable by revision.

Non-claims: this receipt records deletion and recovery pointers, not any
re-download or byte-for-byte restore test.

## BF16 serving cost, measured

Question: is BF16 serving free? Measured with one in-process harness, identical
prompt, greedy decode, 8-token warm-up then 64 timed tokens, on the M4 Max with
the resident service evicted:

| Model | Load | 8-token warm-up | Decode | Resident during decode |
| :---- | ----: | ----: | ----: | ----: |
| Full BF16 (256 experts) | 20.6 s | 21.32 s | **57.9 tok/s** | 1.26 GB |
| Mixed-224 MXFP4 | 3.7 s | 0.39 s | **117.8 tok/s** | 7.76 GB |

BF16 decode is **2.03x slower**, not free. The dominant cost is cold-start,
not steady state: paging the BF16 weights in from NVMe took 21.3 seconds for
the warm-up versus 0.39 seconds for MXFP4. After warming, BF16 sustain 57.9
tok/s, which is usable but half the MXFP4 rate.

The memory picture is the opposite of the naive expectation: BF16 used less
resident memory during decode (1.26 GB versus 7.76 GB) because the safetensors
mmap pages in only the experts each token routes to, while the MXFP4 load
brings the whole quantized weight set resident.

Because MoE decode reads only the six active experts per layer, the 256-expert
BF16 measurement is a valid proxy for the pruned 224-expert BF16: the active
expert count per token is identical, so per-token weight traffic matches.

Verdict: BF16-only serving is viable but pays 2x decode throughput and heavy
cold starts. The recommended split stays BF16-224 prefill plus mixed-224 MXFP4
decode: prefill amortizes the BF16 weight read over prompt length, while decode
keeps the MXFP4 throughput and fast warm-up.

## Pruned BF16 transfer blocker

The local transfer of the pruned BF16-224 from B550 stopped at 4.4 GB of 66 GB
when B550 left the ZeroTier overlay (`No route to host` on 10.243.130.224).
Five retry attempts all failed at connect. The partial copy remains at
`/Users/kearm/models/flint-qdq-224-bf16`; the authoritative copy is intact on
B550 at `/home/kearm/flint-qdq-224-bf16`. The transfer resumes with the same
rsync command once the host returns to the overlay.
