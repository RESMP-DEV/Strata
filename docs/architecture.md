# Strata architecture and plan

This is the single implementation plan and decision record for the RESMP-DEV
Strata checkout. Technical references under `docs/` retain their specialized
procedures and measurements; this file owns how those concerns fit together.
README owns current product status. Nothing here makes an unmeasured hardware
claim.

## Product philosophy

Correctness first: a quantization, routing, cache, or installer optimization is
not accepted because it is clever, but because its outputs and failure paths are
correct on the affected backend. Measured performance comes second: changes that
claim speed need a same-day control on named hardware. Usability comes third,
but it is a requirement for the supported default path: setup, start, app
connection, and recovery must remain operations an ordinary PC owner can
complete. A default stays predictable unless evidence recorded below changes it.

The current product scope is inherited from the upstream Strata code at
`fb58e0d`: local Qwen3.8-Flash-Next inference on supported NVIDIA, AMD, and
experimental Intel hardware, with the local API, web app, installer, and
specialized backend documentation already present. The 2026-10-09 governance
change did not modify runtime behavior.

## Ownership boundaries

| Concern | Owner | Current position | Decision gate |
| --- | --- | --- | --- |
| Agent contract | `AGENTS.md` | Canonical instructions; `CLAUDE.md` symlinks to it | Keep one instruction authority and a passing structural check |
| Product status and entry point | `README.md` | README owns compact user-facing status and links this file's detailed implementation/exercise matrix; architecture owns the decisions and evidence record | Update only with a receipt or live command evidence; the README table must stay compact and link here |
| Architecture and decisions | `docs/architecture.md` | Stable ownership/open-choice front matter plus append-only work log | A lasting decision needs claim, evidence, revision, and non-claims |
| Procedure and checks | `CONTRIBUTING.md` | Host-safe common gate plus affected-backend matrix | Expand only after a command is runnable and scoped |
| Engine | `src/`, `include/`, `CMakeLists.txt` | CUDA and HIP are primary; SYCL remains separately qualified | Compile every backend touched; measure behavior on real hardware |
| Accelerator plugin seam | `include/strata/runtime/`, `src/runtime/`, `plugins/` | Backend-neutral ABI v1, reference CPU plugin, probe, and external OpenVINO/NPU router plugin; no default engine call site | An accelerator becomes a routing candidate only after real-operation parity, explicit opt-in configuration, failure tests, and same-day transfer/latency accounting |
| Quantization calibration | `tools/standard_imatrix.py`, opt-in llama.cpp token patch | Pins the RESMP-DEV Qwen3.8 `[256,2048]` token view and preserves its selected windows; the public mradermacher matrix remains a separate dated input | A standard-calibrated artifact needs deterministic quantization plus quality and same-day throughput/memory controls |
| DeepSeek V4.1 quantization and port | exact 1017 tensor-taxonomy gate, geometry contract, and deterministic CPU candidate-selection reference are implemented host-side; RESMP-owned converter/quantizer remains to be built, with Lucebox commit `5ada2a5` as a read-only semantic reference | External prequantized artifacts, including Lucebox ROCMFP files, are research inputs only; runnable Strata artifacts must be produced and hashed by an RESMP-owned pipeline from a pinned source checkpoint | Require exact pack inversion, deterministic conversion, backend parity, DSpark parity, quality controls, and same-day memory/throughput evidence before an executable path is claimed |
| Installer | `setup.py`, shell and Windows launchers | Existing installer tests cover many choices without downloads | Run affected setup tests and a platform-appropriate smoke test |
| Local API and web app | `serve/` | OpenAI-, Anthropic-, and Responses-compatible surfaces are implemented in the inherited tree | Exercise the changed protocol and lifecycle boundary |
| Verification state | `build/reports/`, `evidence/` | Generated receipts are transient; durable evidence is tracked | Receipts must bind revision, dirty state, scope, commands, and non-claims |
| Remote hardware | SSH aliases `B550`/`compute` and `strix` | B550 owns bounded heavy-CUDA execution; Strix owns bounded heterogeneous NVIDIA/NPU/CPU validation | The main machine remains authoritative; select remotes by alias and verify identity live |
| Strix host watcher | deployed `strata-watch.service`, source `tools/strix_watch.py` | Persistent PSI/disk/SSH/journald sampling is enabled on Strix even when interactive SSH is unavailable | A hardware failure claim requires watcher evidence plus live SMART/controller/journal state |
| Flash-Next phase-specialized prefiller | [prefiller architecture](PREFILLER.md), planner `tools/prefiller_plan.py` | The 27B checkpoint/paper are templates only; a host-only planner binds exact Flash-Next dense and hot-expert MXFP4 sizes to deployed pack metadata, with no trainer or runtime path | Training and runtime promotion require real routing traces, phase-masked QADD controls, state-handoff parity, opt-in engine integration, and many-agent mixed-hit serving evidence |

## Current quantization surface

The setup labels describe whole releases, not always one on-disk GGUF type. A
model file commonly mixes gate/up and down formats by tensor and layer.

| Setup choice | Effective expert storage | Current boundary |
| --- | --- | --- |
| `Q2_0` | Strata GSQ-RCO 2-bit blocks in the canonical pack | Fastest normal path; `tools/strata_pack.py` owns the relayout and exact inverse checks |
| `IQ2_XS` | Native mixed i-quant blocks, around 2 bits overall | Preserved in raw GGUF form by `tools/iq_pack.py`; the label does not mean every tensor is IQ2_XS |
| `IQ3_XXS` | Native mixed i-quant blocks, around 3 bits overall | Slower CPU work per token than the 2-bit packs |
| `IQ3_S` | Native mixed i-quant blocks, around 3.5 bits overall | Best-quality normal setup choice; the published full-model comparison belongs to upstream evidence |
| Coder `IQ1_M` | Half the routed experts, stored in mixed IQ2/IQ3/IQ4-like forms | The historical name is misleading: this is not a globally 1-bit pack |
| `UD-Q4_K_XL` | Mixed Q4_K/Q5_K gate-up with Q5_1/Q8_0 down paths | Experimental, NVIDIA-only in setup, and may stream experts from SSD under RAM pressure |
| `UD-IQ4_XS` | IQ3_S-style gate/up with IQ4_NL and Q8_0 down paths | Regular setup choice; still uses an expert RAM budget on smaller systems |

The CPU path has ggml-backed native rows for the mixed formats plus Strata
AVX2/AVX-VNNI kernels for Q2_0, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_XS, Q4_K, Q5_1,
and Q8_0. IQ1_M and the remaining K-quants stay on the ggml-cpu dot. The Strix Core Ultra
9 275HX has AVX2 and AVX-VNNI but no AVX-512 or AMX, so its relevant fast path
is the AVX2/AVX-VNNI family, not the AVX-512 kernels.

`tools/quantscope.py` and `tools/gguf_reader.py` can identify additional GGUF
types such as IQ1_S, TQ1_0, TQ2_0, MXFP4, and NVFP4. Recognition is not
execution support; the normal engine and setup choices above remain the
executable set. An NVFP4 research fork is referenced by inherited benchmarks
but is not a current setup path.

The first implementation seam for substantially smaller routed experts is
experimental, not a default-path replacement: add the pack type in
`tools/strata_pack.py` with an exact inverse, preserve mixed native slices in
`tools/iq_pack.py`, then extend CPU dispatch in
`include/strata/kernels/cpu/native_expert.hpp`,
`src/kernels/cpu/native_expert.cpp`, and `src/kernels/cpu/iq_avx2*.cpp`, plus
the corresponding CUDA/HIP implementations under `src/kernels/` and
`src/prefill/`. Acceptance starts with the existing parity binaries
(`iq_avx2_parity`, `q2_bitplane_parity`, and backend parity), then adds bounded
reference differences and a real-model output comparison. A proposal that uses
the NPU must separately prove a representative expert-shaped operation through
Level Zero/OpenVINO before any Strata routing claim.
Calibration-source identities, exact-token handling, and resume behavior are in
[calibration](CALIBRATION.md).

## Open choices

| Topic | Current position | Decision gate |
| --- | --- | --- |
| Common quality mode | `just quality` checks host-safe structure, README/docs navigation, selected regressions, the plugin ABI, dependency-free DeepSeek host contracts, the trace-derived REAP and prefiller-planner tests | Add a check only with a test and an explicit non-claim |
| Full setup matrix | Existing full discovery is not accepted as a gate on macOS Python 3.14 because native build and upstream-release cases fail | A dedicated setup change runs its named modules and the affected platform smoke test |
| Backend acceptance | No local backend build is claimed on this Mac | Require named compiler/driver/backend evidence on the target host |
| Eight-GB NVIDIA runtime | Documentation and setup accept an 8 GB NVIDIA card as slow; an sm_120 engine built and launched on the Strix laptop | Require a real model run and same-day performance measurement before claiming usable throughput |
| Strix Intel NPU integration | llama.cpp's whole qwen4exp IQ graph fails on unsupported IQ matmuls plus an NPU layout mismatch, but the explicit Strata plugin ABI now runs a representative one-token `2560x512` router on `Intel(R) AI Boost` through OpenVINO, translating BF16 ABI tensors to F16 because this driver rejects BF16 inference precision; the model engine does not load the plugin | Integration requires explicit opt-in CLI/config, real-model parity and failure tests, plus same-day CPU/CUDA/NPU latency and transfer accounting |
| Strix heterogeneous routing | NVIDIA dGPU, Intel NPU, and CPU are independently visible; Strata currently routes only its existing CUDA/CPU paths | A routing proposal needs per-part correctness, scheduling, and same-day throughput/latency controls before it can replace a default |
| iMatrix low-bit routed experts | The cross-host IQ2_XS difference is isolated to the derived-weight square-root expression before codebook selection; `STRATA_DETERMINISTIC_IQ=1` applies the validated double-precision expression to downloaded llama.cpp source while the default pinned path stays unchanged; an exact-token path now consumes the RESMP-DEV standard `[256,2048]` Qwen view | A full standard-calibrated patched rerun, perplexity/output quality, and same-day throughput/memory controls remain required before replacing a normal quantization choice |
| DeepSeek V4.1 backend order | CUDA/CPU extraction on B550 is the initial implementation path; Lucebox HIP is reference-only | A HIP-first path is justified only if an AMD target becomes primary or an unmodified Lucebox oracle is required; either way, named AMD hardware and parity evidence are mandatory |
| DeepSeek V4.1 artifact source | Start from the pinned official 1017 checkpoint already transferring to B550, then quantize through an RESMP-owned tool | Do not promote the Lucebox ROCMFP artifact as a Strata runtime dependency; a different source or borrowed quantized artifact needs an explicit dated architecture decision |
| Speculative-head/QAT direction | The native one-layer Qwen MTP is the immediate executable QAT lane; a DSpark-style rank-256 Markov plus confidence head over the promoted DFlash2 G3 full head is the next research architecture | A candidate needs exact target-controlled parity and improved paired live acceptance before integration; ordinary KL, offline replay, compression, or throughput alone is not acceptance |
| GSQ/RCO expert-pruned Qwen variant | The IST-DASLab Coder release (256 of 512 experts per layer, 3.5 bpw retained, 1.89 bpw effective) is registered in `setup.py` as the `coder` family at pinned revision `5348543e` and consumes `--n-expert 256` in `tools/make_profile.py`; a Strata-owned prune, heal, quantize, verify variant is unbuilt except for the host-safe input/runtime preflight, `tools/reap_mask_from_traces.py`, and the tiny Qwen4-Exp/RCO CPU plus Modal-L4 compatibility probes. GSQ and RCO are Apache-2.0 tools, not upstreams, so consuming them does not touch the no-upstream rule | A candidate needs a confirmed GSQ or self-written Flash-Next wrapper, a REAP-from-trace control arm, held-out KL and a heal-over-unhealed delta, bit-exact `strata-pack verify`, and a same-day runtime control against the vendor artifact on named hardware |
| Flash-Next pruning prototype | Use the current vendor Coder GGUF only as a measured as-is control while designing a Strata-owned 256/288/384-expert higher-capacity artifact; the first full-model runtime sweep and 48-layer decode routing trace are recorded in [pruning](PRUNING.md) | Promote only with current shard hashes, representative prompt+decode traces, held-out quality, exact pack inversion, and same-day full-model controls |
| Flash-Next auxiliary prefiller | Target is a Qwen3.8-Flash-Next prompt-state model trained against the frozen served low-bit decoder; MXFP4 is acceptable and the dense 27B NVFP4 artifact is reference-only. The metadata planner and architecture are implemented host-side, and opt-in literal batched `Prefill::run` STRP v2 capture is implemented and exercised on B550; training, artifact generation, and runtime swapping remain unbuilt | Start with dense/shared adapters plus measured prompt-and-decode hot experts; require phase-masked QADD, GDN/QSA/PLE handoff parity, default-path byte identity when disabled, and many-agent mixed-hit controls before any runtime or quality claim |
| Disaggregated KV tier | Target design is [KV disaggregation](KV_DISAGGREGATION.md): a coordinator owns L0 VRAM, L1 pinned host slots, L2 local fast NVMe groups (B550's HPE P4800X), and optional L3 shared storage through one `KvBlockStore` ABI. The current `--kv-disk` prototype is quarantined experimental code, not serving-path acceptance | Phase A must move append/read hooks into the actual verify path and support all KV formats; live acceptance requires zero argmax mismatches, mean NLL within `1e-4`, nonzero forced cold reads/evictions, then 600K and 800K matched controls |
| Performance defaults | Preserve upstream defaults byte-identically; two default changes are open and both stay gated: the health endpoint keeps answering 200 until the liveness versus readiness contract is decided, and the single `--layer-split` deployment default is promoted on its own paired proof, decoupled from the multi-GPU KV-tier and elastic-KV rewrite | Same-day matched control and exact-output/failure-path evidence |
| Public artifact policy | Private RESMP-DEV mirror; no GitHub Actions or upstream push | Explicit current-task authorization for anything outward-facing |

## Contracts to preserve

- `AGENTS.md` is the only agent instruction file, and `CLAUDE.md` is its
  relative symlink.
- No GitHub Actions workflow may be authored or enabled; verification is local
  with durable receipts.
- A common green gate never substitutes for compiling and testing every backend
  touched by an engine file.
- New features are opt-in, and defaults remain byte-identical until a measured
  architecture decision changes them.
- A future model port does not become a runtime dependency on somebody else's
  prequantized artifact: Strata's executable pack must be generated by an
  RESMP-owned quantizer with an exact inverse and recorded source hash.
- Documentation distinguishes measured values from hypotheses and names the
  hardware, model, revision, workload, and limits.
- The local server is loopback by default; wider exposure requires an API key
  and explicit user intent.
- Receipts bind evidence to revision and scope, state dirty provenance, and say
  what they do not prove.

## Project status and governance

This is the detailed implementation/exercise matrix behind the compact README
entry status. Claims remain bound to the linked evidence and do not transfer to
later revisions.

| Area | Current status |
| --- | --- |
| Engine, installer, local API, web app | Implemented and documented by the inherited upstream code at `fb58e0d`; not rebuilt or measured locally by the governance change on 2026-10-09 |
| Local project governance | Lapis-style authority structure in place: [AGENTS.md](../AGENTS.md), [architecture](architecture.md), [CONTRIBUTING.md](../CONTRIBUTING.md), and [stand-up evidence](../evidence/project-standup.json) |
| Common verification | `just quality` runs on this macOS host; it does not claim a CUDA, HIP, or SYCL build |
| Strix hardware evidence | An 8 GB RTX 5070 engine build launched; the Intel NPU also passed an external, opt-in one-token router probe through the new plugin ABI. Neither is a Strata model-run or speed claim. See [accelerator evidence](../evidence/accelerator-plugin-router-probe.json) |
| DeepSeek V4.1 port preparation | Exact 1017 checkpoint metadata taxonomy, model geometry, and deterministic CPU candidate selection are implemented and exercised host-side on both this machine and the B550 compute host. B550 also built the regular Qwen engine and passed its AVX2 parity targets; its DeepSeek-specific AVX2 ceiling is measured but no DeepSeek pack or backend exists. See [first host contracts](../evidence/deepseek-v41-first-host-contracts.json), [B550 bring-up](../evidence/deepseek-v41-b550-bringup.json), and [AVX2 ceiling](../evidence/deepseek-v41-b550-avx2-ceiling.json) |
| Qwen B550 storage placement | The HDD source store sustains 202 MiB/s sequential reads but only 106 MiB/s for Strata-sized random expert-slot misses; the root NVMe is 10.8x faster at queue depth 1 and 18.3x at depth 8. Stage runnable Qwen packs on NVMe scratch. See [storage baseline](../evidence/qwen-b550-storage-read-baseline.json) |
| Qwen B550 calibrated IQ2_XS execution | The staged split GGUF now has a shard-aware pack, the model loaded and executed on both cards and through the two-GPU server, and the missing Q2_0 MTP drafter was fetched, verified, packed, and exercised. First observations put two GPUs around 1.9x GPU 1 alone; with the embedding replicas stopped, all 24,576 experts fit resident and a five-request short-prompt control reached 227.4 tok/s median decode. Broader performance and quality remain unclaimed. See [B550 baseline](../evidence/qwen-b550-iq2xs-bringup-and-mtp-baseline.json) and [clean control](../evidence/qwen-b550-full-vram-clean-control.json) |
| Speculative-head/QAT target research | The next high-upside research head is DSpark-style DFlash2 (rank-256 Markov plus calibrated confidence), while the already-running native Qwen MTP is the first practical QAT lane. No QAT backend or trained artifact is claimed yet. See [head research](../evidence/qwen-dspark-mtp-qat-target-research.json) |
| DSpark2 Qwen 27B parameter plan | The local 11,273-cycle DFlash2 corpus, prior G2/G3 searches, official DeepSpec defaults, and a live B550 smoke define a staged block-7 Markov/confidence training plan. Existing top-64 captures cannot train the official TV/confidence loss unchanged. See [parameter evidence](../evidence/dspark2-qwen27b-training-parameters.json) |
| DSpark2-Qwen full-logit distillation | The MLX DFlash2 prediction-head template now captures full-vocab F32 logits and trains DSpark-weighted hybrid loss (CE 0.1 / TV 0.9) with an MXFP4 QAT path. Prime RTX 6000 Ada is the selected lane: a real A100 80GB control was 1.53x slower and 2.51x costlier per step. This trains the Qwen3.8-27B prototype, not Flash-Next, and no candidate is promoted or live-accepted. See [cloud training state](../evidence/dspark2-qwen-cloud-training-state.json) and [GPU selection](../evidence/dspark2-gpu-provider-selection.json) |
| Qwen B550 concurrency and embedding tiers | Strata serves concurrent agent requests via `--batch` slots; measured on one short coding-prompt family over 3 rounds, MTP activity inside concurrent batch slots is unconfirmed. On this launch-bound workload concurrency buys latency fairness, not aggregate throughput (two-GPU full-residency: 149.6/126.3/158.1 tok/s aggregate at C=1/2/4; per-request 199.8 to 49.7). CPU-only embedding of the small Qwen3-0.6B is reasonable for light use (0.020 s single-request, faster than the 0.081 s GPU round-trip) but 4.7x slower on bulk (38.8 vs 183.1 items/s); the sindexer MXFP4 Jina embedder is CUDA-only, not a CPU path. See [concurrency evidence](../evidence/qwen-b550-concurrency-fallback.json) |
| Strix MXFP4 embedding tier | The sindexer Jina MXFP4 embedder runs on Strix's RTX 5070 Laptop (SM120): the Triton MXFP4 kernel executes there, and the 1536-dim output matches the B550 reference at cosine 0.9999. It is the low-latency 1536-dimensional MXFP4 tier (0.036 s single-request versus 0.081 s on B550) but far weaker on bulk (15.9 versus 183.1 items/s). It runs standalone on :1236 and is not in the sindexer routing path; the NPU path is untested. See [Strix tier evidence](../evidence/qwen-strix-mxfp4-embed-tier.json) |
| B550 layer-split topology | B550's GPU0 is chipset-attached at Gen3 x4 (2.9 GB/s) while GPU1 is CPU-root Gen4 x16 (25.4 GB/s). On a verified-clean GPU, an explicit `--layer-split 30` with the fast card first measured 236.0 to 243.6 tok/s decode against the auto control's 226.9 to 227.3 (about 4 to 7%), and 165.9 versus 151.8 tok/s prompt. Reversing card order alone gains about 1%, and `STRATA_SPLIT_MISS_MS` does not move the placement. No deployed configuration was changed. See [topology evidence](../evidence/qwen-b550-layer-split-topology.json) |
| B550 two-request serving policy | C=2 batch slots lose aggregate throughput even with topology-aware groups: 127.0 versus 142.7 tok/s at C=1, and split-30 falls to 106.3. Independent per-GPU servers and a shared CPU arena are worse. For the measured exact short-prompt shape, queue serially on split-30: ten requests reached 222.5 tok/s aggregate and about 252.6 tok/s per request; varied-prompt serial C=2 and longer prompts remain unmeasured. No deployed routing tier was changed. See [queueing evidence](../evidence/qwen-b550-c2-queue-topology.json) |
| B550 long-session serving | At 256K context with KV streaming (32,768 hot cells per QSA layer in VRAM, the engine's measured 1.80 GiB pinned host allocation, against a 3.09 GiB full-context payload upper bound), a 112,626-token real-source prompt prefilled in 27.743 s (4059.5 tok/s) and decoded at 117.1 tok/s with a 99.5% expert-cache hit rate and 92% of KV reads from VRAM. RAM is not the constraint: `--ple-io ram` was 2.5x slower to prefill and 1.9x slower to decode than direct SSD reads on this 91 GiB host. See [long-session evidence](../evidence/qwen-b550-longrun-256k.json) |
| B550 fast-NVMe KV sessions | Native session files can park and restore whole long conversations on the P4800X: a real 112,626-token state became a 1.956 GB file in 1.463 s and restored into a restarted single-GPU process in 2.232 s. This is explicit session parking, not live per-token NVMe paging; layer-split, peer-device, and batch modes remain incompatible, and Mooncake is reserved for a future multi-host shared pool. See [session-store evidence](../evidence/qwen-b550-optane-session-store.json) |
| Disaggregated KV tier | The opt-in `--kv-tier` path owns per-layer stores, per-layer selections, explicit background store operations, a Mooncake-style shared pool reference, and restore into the engine host copy consumed by `kv_stream_resolve`. On B550 it now runs against a real model on the designated 750 GB device: a matched control with the tier off and on produced bit-identical output and a mean NLL delta of exactly 0.0 over 8,191 scored positions, with 756,560 real cold reads, 794,873 engine host restores and zero checksum errors. The tier was about 14.8x slower on the prompt read for that workload, the full pinned host allocation remains resident, and no RAM or speed benefit is claimed. See [KV disaggregation](KV_DISAGGREGATION.md), [cold-tier evidence](../evidence/b550-optane-cold-kv-2026-10-20.json), and [sm86 build evidence](../evidence/b550-sm86-build-2026-10-20.json) |
| DeepInfer portable scheduling intake | The fetch-only DeepInfer audit at `774ce244` ranked confidence-scheduled variable-length MTP, zero-overhead scheduling, incremental metadata assembly, and sync guards above model-specific Engram/Hopper/Ascend work. The first host-only confidence/varlen draft-row planner is implemented and passes focused tests on macOS and in the B550 sm_86 tree; it is not wired into runtime MTP and claims no speedup. See [audit evidence](../evidence/deepinfer-portable-optimizations-2026-10-20.json) and [implementation evidence](../evidence/deepinfer-confidence-varlen-2026-10-20.json) |
| Flash-Next auxiliary prefiller | The 27B NVFP4 checkpoint and paper are templates only. A host-only planner now binds the deployed Flash-Next pack metadata, accepts 256/288/384/512 physical expert packs through validated explicit physical-to-source maps (with identity only for a complete 512-slot pack), selects dense prompt-state tensors plus per-layer hot experts in parallel physical/source namespaces, and consumes legacy or batched-prefill STRP v2 routing traces. A real 13,963-position literal prefill trace gives 64 experts/layer 60.8184% aggregate router-weight coverage and 256 experts/layer 94.0132%. No trainer, runtime prefiller, or quality/speed effect is claimed. See [architecture](PREFILLER.md), [planning evidence](../evidence/flash-next-prefiller-plan-2026-10-20.json), and [runtime acceptance](../evidence/prefill-routing-v2-runtime-2026-10-21.json) |
| Flash-Next pruning baseline | A real-source 13.96K-token B550 sweep measured 3,355.9 tok/s median cold prompt reads and 99.9211% decode expert-cache hits; a held 13,943-token prefix cut median fresh-read time from 4,159.5 ms to 192 ms. A clean-main refresh at `66067e30` measured 3,491.6 tok/s steady cold prompt reads and about 216 ms for a 47-token shared-prefix fresh read. A 48-layer decode trace shows 64 retained experts/layer cover 92.08% of routed activations in-sample. The current vendor Coder prototype is 9.7% faster on cold prompt reads and uses an 8.81 GiB smaller arena, but is 13.6% slower on the primed concurrent-4 shared-prefix burst; those Coder deltas are against the same-day 2026-10-20 control, not the clean-main refresh. See [pruning](PRUNING.md), [full-model evidence](../evidence/flash-next-agent-runtime-stats-2026-10-20.json), [clean-main evidence](../evidence/flash-next-current-main-runtime-2026-10-21.json), and [Coder evidence](../evidence/coder-current-runtime-stats-2026-10-20.json) |
| Flash-Next prompt routing diagnostic | The 2026-10-20 forced-short-read B550 capture recorded 14,020 prompt positions per layer with unit activations; 64 experts/layer covered 55.61% and 256 covered 92.31%. Its direct normal-prefill negative control exposed the missing literal seam at that revision. The opt-in STRP v2 seam and real literal capture now close that diagnostic gap without changing the default path. See [prompt-routing evidence](../evidence/flash-next-prompt-routing-2026-10-20.json) and [runtime acceptance](../evidence/prefill-routing-v2-runtime-2026-10-21.json) |
| Pruning/quantization publication prep | A model-card and artifact-file contract now defines the future private Hugging Face release: provenance, hashes, licenses, physical/source pruning map, quantization allocation, evaluation, and runtime evidence are mandatory before promotion. No pruned or custom-quantized artifact exists yet. See [model cards](MODEL_CARDS.md) |

## Work log

### Project stand-up, 2026-10-09

Converted the clean checkout from a minimal upstream agent note to the Lapis
style without changing runtime code: added the instruction, architecture,
procedure, status, receipt, and `just` authorities; added tested structural and
setup check domains; added ignore rules for local worktrees and semantic-index
state. Baseline `fb58e0d` was clean. Full setup discovery was probed before the
change and failed on this macOS Python 3.14 host (418 tests: 2 failures, 4
errors, 1 skip), so the common gate uses six deterministic setup modules and
explicitly does not claim the full installer matrix. Final validation is linked
from [project stand-up evidence](../evidence/project-standup.json).

The receipt runner was also tested as code. A focused startup-failure test
found that receipt invalidation was outside the guarded region, so an
interruption at startup could leave no failure receipt. Invalidation now happens
inside the guarded region, a startup failure writes a failing receipt, and
publication atomically replaces even a symlinked final path. The focused
contract result is recorded in
[unlink safety evidence](../evidence/unlink-safety-check.json).

### Strix VRAM boundary, 2026-10-09

The SSH host `strix` is a ROG Strix G16 G615LP at 192.168.1.182 (although its
reported hostname remains `compute`) with an 8 GB RTX 5070 Laptop GPU, 91 GB
RAM, CUDA 13.4, and driver 595.91.07. `setup.py --check` accepts it while
warning that most experts stay on the CPU. Source review confirms that a
supported single GPU has no hard 12 GB gate; 12 GB is the documented
performance recommendation. The separate 8 GB requirement applies to a card
sharing a model, and `SPLIT_PROMPT_VRAM_GB = 12` is only a split-stage prompt
buffer recommendation. The engine built 135/135 for sm_120 and its binary
launched `--help`, but no real-model inference was measured. Full evidence and
side effects are in [Strix VRAM boundary evidence](../evidence/strix-vram-boundary.json).

### Remote access, Intel NPU/CPU, and quantization inventory, 2026-10-09

The two SSH execution aliases were verified live and are now contractual in
`AGENTS.md`: `B550`/`compute` at 192.168.1.171 is the dual-RTX-3090-Ti heavy
GPU host, while `strix` at 192.168.1.182 is the heterogeneous validation host.
Both report hostname `compute`, so aliases, not hostnames, select them. The
main machine remains the authority.

On Strix, the Arrow Lake NPU was already bound to `intel_vpu` at PCI
`8086:ad1d` with `/dev/accel/accel0`, but a plain SSH session was outside the
seat-based udev ACL. Intel's signed v1.38.0 Ubuntu 26.04 user-space stack and
Level Zero loader 1.32.0 were installed after archive SHA-256 and per-package
GPG verification, and `kearm` was added to the documented `render` group. A
fresh SSH session can open the device read/write. OpenVINO 2026.3.1 in an
isolated Python 3.12 environment enumerates CPU, the NVIDIA dGPU, and
`Intel(R) AI Boost`, and a small elementwise graph compiled and executed on the
NPU with the expected output. The host currently booted the February 2026
firmware even though the August 2026 package is installed on disk; no reboot
was forced. Its CPU has AVX2 and AVX-VNNI, but no AVX-512 or AMX. The source
inventory and research gates above were derived from `setup.py`, the pack
tools, and CPU/GPU format dispatch. Full commands, package identities,
signatures, side effects, and non-claims are in
[Strix accelerator access evidence](../evidence/strix-accelerator-access.json).

### iMatrix expert mix and llama.cpp NPU boundary, 2026-10-09

A pinned public iMatrix for this exact model (319 chunks of 512 tokens, 902
tensor entries, and per-expert coverage for all but 0.33% of expert rows) was
used to requantize the routed experts of the 98.4 GB IQ4_XS source. Gate and
up experts became IQ2_XS; down experts became Q2_0 because their 640-value
inner dimension is not a whole IQ2_S block. Every non-target tensor kept its
source type. The result is 66,649,935,616 bytes (llama.cpp reports 63,551.82
MiB of quantized model data, 3.01 BPW), and its 48 gate, 48 up, and 48 down
expert tensors passed exact type checks. The standalone GGUF retains F32
routers because llama.cpp hard-skips `ffn_gate_inp` before manual overrides;
the Strata pack then converts all 96 router tensors to exact BF16. The pack
maps 34,603,008,000 bytes of native experts.

The experimental artifact was transferred to Strix with matching SHA-256 and
loaded by engine 0.1.41 with the shipped expert profile. The engine loaded
32.23 GiB of experts at 18.26 GiB/s, selected 2,233 expert-cache slots on the
8 GB RTX 5070, completed a three-token prompt, and emitted greedy token 198.
That one-token run measured 24.78 tokens/s decode and 5.47 tokens/s prefill,
but it does not establish general throughput or quality.

The same full quantization was then rerun on Strix from a hash-verified local
copy of the IQ4_XS source. It passed in 1,713.87 seconds with 29,314,752 KiB
peak RSS, kept the same size and every target tensor type, and loaded through
the same pack. It produced a different whole-file SHA-256 and greedy token
(220 rather than 198), so parallel IQ quantization is not currently
byte-reproducible across the two hosts. The Strix-native run measured 25.88
tokens/s decode and 6.66 tokens/s prefill for its one-token prompt.

llama.cpp's pinned `ggml-openvino` backend is present even though Strata does
not link it. Forced to NPU, it executes a tiny F32 llama model and produces
the same text as CPU. On the real qwen4exp artifact it assigns all layers to
OPENVINO0 but reports thousands of unsupported IQ4_XS/IQ4_NL MUL_MAT and
IQ2_XS/Q2_0 MUL_MAT_ID operations, leaves most weights CPU-mapped, splits the
graph 660 ways, and finally fails in Intel's NPU infer request with input
shape `[1,1,3,2560]` where the compiled graph expects `[1,3,1,2560]`. Thus
the obstacle is not that NPUs cannot run graphs in general; this specific
llama.cpp/OpenVINO path does not run the target quantized qwen4exp graph
correctly. Full hashes, sampled reconstruction errors, commands, timings,
and non-claims are in
[IQ2/iMatrix and NPU evidence](../evidence/iq2-imatrix-npu-experiment.json).

### IQ2_XS reproducibility and accelerator plugin seam, 2026-10-10

The whole-artifact and per-tensor comparison isolated the previous cross-host
difference to IQ2_XS gate/up tensors; every Q2_0 `ffn_down_exps` tensor matched.
With bit-identical layer-0 gate-expert-0 input and iMatrix data, both hosts were
internally repeatable but produced different IQ2_XS bytes. Equal block variances
and unequal derived `w = qw * sqrtf(sigma2 + x*x)` bit patterns place the root
cause in host single-precision square-root/contraction arithmetic before codebook
selection. Promoting that add, square, and square root to double precision while
compiling the quantizer with `-ffp-contract=off` made Apple Clang and Strix GCC
produce the same 640-row expert bytes,
`e5b46bc8dbee76ad6c6975755436c77ee55be859b9d08f2d4fa9a4c0c19ffe2a`. Setup now
applies this only when `STRATA_DETERMINISTIC_IQ=1`, refuses a moved upstream
expression, and leaves the default third-party path unchanged. Full quantization
and quality controls were not rerun. Full hashes and non-claims are in
[IQ2 reproducibility evidence](../evidence/iq2-xs-reproducibility.json).

K-Transformers at `6160538c81fc1d2cbc1952302a6d4b77a8adcd2e` informed the seam
shape without being imported: its archived YAML optimizer imports an explicit
replacement class for each matched module, while current KT-Kernel validates a
method name and maps it to a specific Python wrapper/backend. Strata's analogous
first boundary is a C ABI for one router operation. The loader/reference test
passed on macOS and Linux, and an OpenVINO plugin compiled on Strix. The first
NPU attempt exposed two real contracts: this driver accepts F16/I8 inference
precision but rejects BF16, and its compiler requires a static one-token shape
rather than an unbounded dynamic token dimension. The BF16-to-F16 plugin then
passed a representative `2560x512`, one-token router probe with max absolute
error `4.5975e-09`; execution was `25.189 ms`, correctness evidence rather than
a performance claim. No model-generation path loads a plugin yet. Commands and
outputs are in
[accelerator plugin evidence](../evidence/accelerator-plugin-router-probe.json).
Operational build and probe instructions live in
[accelerator plugins](ACCELERATOR_PLUGINS.md).

### Standard calibration corpus and exact-token iMatrix, 2026-10-11

The earlier 3.01-BPW experiment consumed a public mradermacher matrix generated
from `imatrix-training-full-3` (319 chunks of 512 tokens), not the RESMP-DEV
standard corpus. The standard current Qwen3.8 view is
`RESMP-DEV/ptq-calibration-corpus@6ef2bbf...`, tokenized by the pinned
Qwen3.8-27B tokenizer and represented as 256 seeded, disjoint windows of 2,048
IDs (524,288 tokens). Its token and merge tables match Flash-Next; the GGUF's
extra tokenizer rows are explicit padding.

Because raw-text `-f` would retokenize a contiguous stream and lose the
standard view's selected windows, `STRATA_TOKEN_IMATRIX=1` now adds an opt-in
`llama-imatrix --token-file` input for nonnegative little-endian int32 IDs.
The helper downloads and hash-verifies the view, exports
`calibration_256x2048.i32`, validates the target tokenizer, builds the patched
tool, checkpoints every ten chunks, and resumes from
`imatrix.chunk_count`. Disabling the gate restores the pinned llama.cpp source.

A real full run over the IQ4_XS Flash-Next GGUF completed all 256 standard
windows on the Apple-silicon main machine. The resulting importance matrix is
cached as
`~/.cache/strata-quant/standard-imatrix/Qwen3.8-Flash-Next.standard-256x2048.imatrix.gguf`,
SHA-256 `92c6a742027b569907a2ce3cd2bf12b3ae5ea037c86105ef7ba4ae244a43fc89`,
with 902 count tensors and 144 routed-expert tensors. Thirty-three expert
count rows remain zero. Strix was intended for this run, but SSH key exchange
repeatedly reset and its NVIDIA NVML reported a driver/library mismatch, so no
remote execution or reboot was claimed. Full identities, commands, checkpoint
hashes, and non-claims are in
[standard calibration evidence](../evidence/standard-calibration-token-imatrix.json);
operational details are in [calibration](CALIBRATION.md).

### Strix I/O failure and persistent host watcher, 2026-10-13

Strix returned after a manual reboot, but a fresh hash of its 92 GB IQ4_XS
source advanced an approximately 43 GiB read, failed with `Input/output error`,
and the prior boot ended abruptly. The host came back about two and a half
minutes later; journald reported both system and user journals corrupted or
uncleanly shut down. The persisted prior-boot kernel log contains no NVMe or
EXT4 error before the cutoff.

A root `strata-watch.service` is now installed and enabled on Strix. It samples
PSI, NVMe counters, process/SSH state, service transitions, NVIDIA procfs, and
filtered journald messages every 20 seconds, writes a one-minute heartbeat, and
bounds event storage to 30 days or 512 MiB. It survived the observed reboot.
Its first design called `nvidia-smi`, which entered an uninterruptible state and
blocked past an eight-second timeout; the final watcher never invokes that
command.

SMART is available and currently passes: the CT4000T700SSD3 reports critical
warning 0, 100% spare, 3% endurance used, 46 C, zero media errors, and zero
error-log entries. Historical short and extended self-tests passed. This means
the drive health counters are clean, not that the Linux I/O path is healthy.
The failing source file was not retried and no Strix calibration run was
started. Full sequence and SMART values are in
[Strix I/O watcher evidence](../evidence/strix-io-watch.json); inspection
commands are in [Strix watcher](STRIX_WATCH.md).

### Direct-read stress reproduced the Strix wedge, 2026-10-13

After the clean SMART snapshot, a bounded 1 GiB direct read around the previous
42 GiB boundary passed. A detached transient systemd service then began two
sequential passes over the 98.4 GB source GGUF, using 1 GiB aligned direct-read
checkpoints, per-chunk hashes, and a 180-second chunk timeout. The first 29 GiB
completed at roughly one GiB per three seconds with zero recorded errors, zero
D-state processes, zero measured I/O pressure, and zero inflight NVMe commands
at the last retrieved sample.

Soon after that sample, SSH began resetting every pre-auth connection while
ICMP and TCP port 22 continued answering. The condition persisted for more
than eleven minutes. This reproduces a host/storage access wedge under the
read workload, but the final checkpoint and kernel evidence remain on Strix
until console or SSH recovery. No write test was run and the source remains
quarantined. Details are in
[direct-read stress evidence](../evidence/strix-direct-read-stress.json).

### Raw NVMe test identified the thermal pathway, 2026-10-13

After recovery, the watcher was extended to record nonblocking NVMe/board
temperatures and battery/AC state. A 64 GiB raw `/dev/nvme0n1` direct-read test
then bypassed ext4 and the source GGUF entirely. It completed at least 60 GiB,
but the physical signature was clear: NVMe temperature rose from 26.85 °C to
85.85 °C, per-GiB time increased from 3 to 12 seconds, full I/O PSI rose to
54.35%, and SSH then reproduced its pre-auth reset. The drive's warning and
critical thresholds are 87 °C and 89 °C.

SMART has remained clean with zero media errors and zero controller error-log
entries. The leading diagnosis is therefore sustained-read thermal
throttling/controller or platform protection, not GGUF/ext4 damage or SSH load.
Insufficient Gen5-SSD cooling/contact or a platform power response remains the
likely physical cause. Details are in
[raw NVMe thermal evidence](../evidence/strix-raw-nvme-thermal-reset.json).

### Desktop-size NVMe heatsink removed the thermal boundary, 2026-10-13

A desktop-size heatsink was then installed on the T700 while leaving the
platform profile at `balanced`. The same detached 64 GiB raw `/dev/nvme0n1`
direct-read protocol completed all 64 checkpoints in 109 seconds. Every chunk
took the recorded one-second interval, all SHA-256 values were present, and no
checkpoint returned nonzero. Watcher samples peaked at 40.85 °C, full I/O PSI
peaked at 0.69%, and both D-state and NVMe inflight counts stayed zero. SMART
remained clean and the warning-priority kernel window was empty.

Compared with the failing run, peak observed NVMe temperature fell by 45.00 °C,
throughput improved from 3-12 seconds per GiB to one second per GiB, and the
host no longer reset. This makes inadequate NVMe cooling/contact/airflow the
dominant physical cause of the immediate wedge. The exact firmware, controller,
or EC protection action remains unobserved. Details are in
[heatsink mitigation evidence](../evidence/strix-heatsink-mitigation.json).

### Strix source GGUF requalified, 2026-10-13

After the raw-drive mitigation result, the previously quarantined
98,421,788,160-byte IQ4_XS source GGUF was read twice with its normal detached
checkpoint protocol. Both passes covered the same 92 logical offsets, including
the 711,282,176-byte EOF chunk; all exit codes were zero, stderr stayed empty,
and every cross-pass hash matched. The watcher sampled a 49.85 °C NVMe peak
with at most one D-state process and zero inflight commands at its sample
boundaries. A detached full-file hash then produced the pinned SHA-256
`ea9b7537389918d69bcf3ea1fb5693d427ae82278dd67f415fa9383858b51efb` in
141.13 seconds. SMART remained clean. This requalifies the source bytes and
read path for quantization work; it makes no model-quality claim. Details are in
[source requalification evidence](../evidence/strix-source-gguf-requalified.json).

### Strix ZeroTier upload-path diagnosis, 2026-10-13

After the storage boundary was fixed, three Mac-to-Strix bulk attempts over the
direct ZeroTier path timed out while Strix stayed on the same boot, cool, and
without D-state processes. A disk-free `/dev/zero` to `/dev/null` reproduction
failed identically. A 64 KiB/s SSH stream completed for 40 seconds, while 128
and 256 KiB/s streams timed out. Packet capture showed successful SSH
authentication, about 334 KiB of in-order stream data accepted by Strix, then a
retransmission/SACK storm. The encrypted UDP path was asymmetric: the selected
forward flow used one NAT endpoint pair and ACKs returned through another.
ZeroTier's selected IPv4 endpoints changed during the incident and Strix
subsequently probed nine endpoint combinations.

The leading diagnosis is rate-sensitive NAT/path renegotiation or packet-rate
policing on the Mac-to-Strix IPv4 path, not Strix storage or sshd. The exact
actor remains unknown. The same 579,789,056-byte standard iMatrix transferred
successfully and hash-verified in 86 seconds through the B550 jump and
B550-to-Strix LAN. Sustained main-machine uploads to Strix therefore use that
relay until the direct path is repaired. Details are in
[ZeroTier path evidence](../evidence/strix-zerotier-upload-path-instability.json).

### Deterministic standard-calibrated IQ2_XS artifact, 2026-10-13

After the source and matrix were hash-verified on Strix, a complete 1,224-entry
anchored COPY recipe quantized 96 gate/up expert tensors to deterministic IQ2_XS
and 48 down tensors to Q2_0 while preserving every other tensor type. The full
run finished in 27:48.85 with 24 threads and 29.33 GiB peak RSS. It produced
66,649,935,712 bytes with SHA-256
`f88ddbabfe3a7c307c4685ae524efddcceada6e5b427d0d5aa574a53a767cc08`; all 1,224
tensor names and shapes matched, exactly the 144 intended type conversions
occurred, and SMART stayed clean. The standard matrix adds GGUF metadata, making
this file 96 bytes larger than the old public-matrix artifact despite identical
tensor contracts.

The tracked `STRATA_EXACT_COPY` and `STRATA_DETERMINIC_IQ` gates rebuilt the
quantizer and repeated the dry-run contract exactly. `iq_pack.py --compat-bf16`
then produced the 1.38-GiB dense arena and tokenizer. The real engine loaded
32.23 GiB of experts at 6.93 GiB/s, selected 2,233 cache slots, and generated
token 157 at 26.33 tok/s decode and 6.83 tok/s prefill. A same-boot control on
the prior public-matrix artifact used the same engine and prompt, generated the
same token, and measured 24.96 tok/s decode and 5.45 tok/s prefill. This is a
one-token execution gate, not a quality or general-performance claim. Full
commands, hashes, pack identities, and non-claims are in
[deterministic standard IQ2_XS evidence](../evidence/standard-iq2xs-deterministic.json).

### Hugging Face upload preparation and storage gate, 2026-10-15

The deterministic artifact is a static per-tensor requantization, not runtime
dynamic quantization. A private Hugging Face destination was created as
`Kearm/Qwen3.8-Flash-Next-IQ2_XS-Standard-iMatrix`; its model card and manifest
were uploaded and round-trip verified at commit
`fd601ac4fe7f860980872f090f4f075299a49ce1`. The Hub rejected the single
62.08-GiB object because this account's individual-file limit is 50 GB. The
artifact was therefore split with llama.cpp into a 39.97-GiB, 344-tensor shard
and a 26.68-GiB, 880-tensor shard. Both shard hashes are recorded, and all
1,224 tensor payloads survived merge verification without mismatch.

The shard LFS upload then stopped before transferring bytes: the Hub returned
403, `Private storage limit reached for user Kearm`. The Hugging Face token
stayed on the main machine. Increasing Kearm private storage or explicitly
selecting another private destination is the remaining action; a public upload
is not permitted. Details are in
[Hugging Face upload evidence](../evidence/huggingface-standard-iq2xs-upload.json).

### Public RESMP-DEV publication, 2026-10-16

The user then made the destination policy explicit: future model uploads go to
the RESMP-DEV Hugging Face organization, and this research artifact was
explicitly authorized as public. The better-named public repository is
[RESMP-DEV/Qwen3.8-Flash-Next-IQ2_XS-Q2_0-Standard-iMatrix-GGUF](https://huggingface.co/RESMP-DEV/Qwen3.8-Flash-Next-IQ2_XS-Q2_0-Standard-iMatrix-GGUF).
Its model card follows the organization's existing GGUF format and states the
essential boundary: this is a static, compounded IQ4_XS-to-IQ2_XS/Q2_0 research
requantization, not runtime dynamic quantization or a quality-equivalent BF16
conversion, and only a one-token execution gate has run.

The main machine issued short-lived multipart LFS actions while Strix uploaded
2,000 presigned parts and persisted every ETag; no Hugging Face token was placed
on Strix. Both 1,000-part shards completed, and the final public LFS pointers
were verified with HTTP 206 logical ranges and linked SHA-256 etags. The
obsolete metadata-only personal destination was deleted after confirming it
contained no shards. Details and cleanup are in
[publication evidence](../evidence/huggingface-standard-iq2xs-publication.json).

### Public naming clarification, 2026-10-17

The word `Standard` in the first public repository name meant the internal
RESMP-DEV calibration standard, not a generic or default GGUF quantization.
That was confusing to external users. The repository and files were renamed to
make the actual meaning explicit:
[RESMP-DEV/Qwen3.8-Flash-Next-IQ2_XS-Q2_0-iMatrix-Calibrated-256x2048-GGUF](https://huggingface.co/RESMP-DEV/Qwen3.8-Flash-Next-IQ2_XS-Q2_0-iMatrix-Calibrated-256x2048-GGUF).
The old repository URL redirects. Both LFS shard OIDs and byte counts are
unchanged; this was a naming and model-card clarification only. Details are in
[naming evidence](../evidence/huggingface-imatrix-naming-clarification.json).

### Strix M.2 retainer part research, 2026-10-17

The unusable Strix bay uses ASUS's 2025 ROG tool-less rotating cam SSD latch:
official G635/G615 service documentation calls component 25 an `SSD latch`,
says to rotate the latch knobs counterclockwise and clockwise, and shows the
same left/right mechanism for G615LP and G615LW. The only separately cataloged
ASUS SSD lock latch found is `13NR0L80P10011`, listed by ASUS US for $0.08 but
temporarily out of stock with a 4 to 9 week lead time. It is not yet a
confirmed exact fit: this machine reports a G615LP board while its chassis
serial resolves as G615LW, and Asus-Parts rejects that SKU for G615LW. A
physical macro comparison, molded part number, or ASUS fitment confirmation
remains required before purchase. IPC lists the candidate at €28.90 including
VAT on an eight-week request basis; no order or seller inquiry was made. Full
manual hashes, seller snapshots, and non-claims are in
[M.2 retainer evidence](../evidence/strix-m2-retainer-part-research.json).

### DeepSeek-V4.1-Flash portability audit, 2026-10-18

DeepSeek-V4.1-Flash is `deepseek_v41`, a 40-layer, 5120-hidden MoE with 384 routed
experts per layer activating 6 plus one shared expert, FP8 dense weights with FP4
experts, CSA2 sparse attention over a 128-token sliding window plus compressed latent
KV, a 1M-token YaRN context, a DeepSeek-ViT vision tower, two Engram n-gram memory
tables of about 384M rows each, and 3 MTP layers plus a DSpark speculative block. The
published checkpoint is 510,286,023,000 bytes across 48 shards at revision
`314113f8a7dadb388215396ba5fbee2c610a04d6`.

Strata's loader refuses anything whose `general.architecture` is not `qwen4exp`, and
its `ModelGeometry` is the Qwen model itself: 48 layers, hidden 2560, 512 experts,
hc 4 with hc_lr 320, GDN plus QSA attention families, and Qwen-shaped tensor names.
The reusable surface is the runtime shell: the server and web app, the installer's
host detection and download logic, the expert tiering design, the GGUF split reader
and dequantizers, the accelerator plugin ABI, speculative acceptance policy, the
sampler, and the platform and memory tiers. The part that would have to be written is
the whole model core: geometry and layout checks, the `sqrtsoftplus` plus `noaux_tc`
top-6 router, CSA2 attention and its hierarchical indexer, FP4 and FP8 decode paths,
KV quantisation, Engram hashing and lookup, the DSpark and 3-layer MTP drafter, and the
DeepSeek-ViT encoder. This is a second model family, not a port.

On the Strix box the model does not fit: 91.4 GiB RAM and 8 GiB VRAM against roughly
475 GiB of weights, with the routed experts alone at about 253 GiB at the shipped FP4
and the Engram tables at about 183 GiB at FP8. Community GGUF ports exist but require a
patched llama.cpp, so they are not the artifact Strata reads. No weights were
downloaded, no code was changed for this audit, and no Strata backend was built. Full
compatibility matrix, measured coupling counts, scale arithmetic, and non-claims are in
[DeepSeek-V4.1-Flash portability audit](../evidence/deepseek-v41-flash-portability-audit.json).

### DeepSeek-V4.1-Flash engine landscape and B550 probe, 2026-10-18

A live probe of B550 found both RTX 3090 Ti cards idle at 0% GPU utilization with 84 GiB
RAM available and 20 TiB free on `/mnt/weights`, but no GPU-enabled llama.cpp build, no
torch, no vLLM, and no SGLang. The distro llama.cpp 8681 package carries no `deepseek_v41`
token at all, so it cannot serve this model. An unrelated transfer of
`deepseek-ai/DeepSeek-V4.1-Flash-1017` at revision `1bae0e1088993b9b82de08f59de5be5a34e42170`
(48 shards, 510,311,045,295 bytes) was already running there under another owner and was
left untouched; no model was started and no download was started, resumed, or cancelled.

Three read-only research sweeps then mapped the engine landscape. DeepSeek's own
`inference/` tree is a readable PyTorch plus TileLang reference implementation, not a
production engine: it implements CSA2-style compressed sparse attention, Engram, the
DSpark forward pass, FP8 dense weights, FP4 routed experts, and vision, but omits the
DSpark speculative loop, any expert or SSD tiering, and the 1M-token context its shipped
runner defaults to 64K interactive. The production path is FlashMLA, DeepGEMM,
TileKernels, and DeepSelect, all of which now require Blackwell-class NVIDIA or Ascend and
have dropped Hopper. Among general frameworks, vLLM ships native V4.1 support in v0.30.0
with Engram pinned-host offload on by default; SGLang has it on main and first tag
v0.5.21; TensorRT-LLM has it on main only; ik_llama.cpp has a merged `deepseek41` GGUF
arch with a `-dple` file-backed sparse-table option; FreeToken streams the two Engram
tables from NVMe; and ROCm ATOM runs it natively on MI355. Transformers has no
`deepseek_v41` at all.

Several community engines do what Strata does, which is the useful part of this survey.
JigSawPT's llama.cpp fork measures a VRAM 18 GiB, pinned RAM 72 GiB, NVMe tier on one
RTX 5090 at 5.12 tok/s cold and 21.27 tok/s resident. Lucebox places routed experts on a
first GPU, a second GPU, then SSD. antirez's DwarfStar exposes `--ssd-streaming` with
Engram always disk-mapped and targets Apple Metal. sybil-solutions mirrors experts from
VRAM to pinned RAM with disk Engram on a single RTX 3090. None of them is byte-compatible
with Strata's `qwen4exp` loader or documents the FP4 E2M1 plus UE8M0 contract Strata needs,
so the reusable value is the design, not the code. Full host state, worker receipts,
served-route evidence, engine classifications, and non-claims are in
[engine landscape evidence](../evidence/deepseek-v41-flash-engine-landscape.json).

### Lucebox V4.1 baseline fetched, 2026-10-18

The selected DeepSeek-V4.1-Flash architecture baseline is Lucebox at
`5ada2a526a88f2982e0e9a1c86b36e123ee7cada`, fetched read-only under
`build/engines/lucebox-src`. It is Apache-2.0 and has the closest public
implementation to Strata's intended design: a native `deepseek41` loader,
CSA2 shared compressed caches and indexer, Engram, DSpark speculative
decoding, paged serving, router bias and protected experts, and explicit
primary-GPU/secondary-GPU/SSD expert ownership with an `O_DIRECT` streamed
slot cache. The Block-Sparse-Attention and CUTLASS submodule commits are also
pinned and their push URLs are disabled. All three Git object stores passed
`git fsck`; the DSpark converter passed Python syntax compilation. No model
weights or LFS image payloads were downloaded.

The matching October 1017 artifacts are metadata-pinned separately. The
recommended streaming target is 382,700,617,728 bytes, the exact three-stage
DSpark MXFP4/Q8 head is 7,965,746,848 bytes with SHA-256
`02468aa72b7233d50696682817b66ea661ebf387a0b6beecf6954febd8680b1e`, and its
metadata explicitly binds that head to engine commit
`5ada2a526a88f2982e0e9a1c86b36e123ee7cada`. The existing B550
source-checkpoint transfer already contains the three safetensors shards from
which this head can be regenerated, so duplicating the 7.4-GiB sidecar before
storage is settled would be premature.

This is an architecture baseline, not a B550 runtime. Lucebox's V4.1 path is
HIP-only and its documentation refuses CUDA V4.1 builds after an sm_121
candidate-selection mismatch. B550 has two sm_86 RTX 3090 Ti cards and no HIP
backend, so running this baseline there would require a port plus parity
evidence. No B550 restart, Optane change, engine build, or model run was made.
Full licensing, submodule provenance, artifact metadata, checks, and
non-claims are in
[Lucebox baseline evidence](../evidence/deepseek-v41-lucebox-baseline.json).

### DeepSeek V4.1 own-quantization and backend order, 2026-10-18

The DeepSeek track now has an explicit artifact rule: external prequantized files,
including Lucebox ROCMFP, are references rather than runtime dependencies. A
runnable Strata artifact must come from an RESMP-owned deterministic quantizer,
start from a pinned source checkpoint, record its calibration identity and tensor
manifest, and prove exact inversion or bounded reconstruction plus CPU/CUDA
parity before it enters the engine. The preferred initial source is the official
V4.1-Flash-1017 checkpoint at revision `1bae0e1088993b9b82de08f59de5be5a34e42170`
already transferring to B550.

The initial implementation order is CUDA and CPU extraction, not HIP-first.
B550 has two sm_86 RTX 3090 Ti cards and Strix has an NVIDIA CUDA device; neither
provides an AMD acceptance target. Lucebox's V4.1 HIP path is useful as a semantic
oracle, but its CUDA refusal is a specific candidate-selection qualification
failure, not evidence that CUDA cannot implement DeepSeek V4.1. A HIP-first path
would also pull in AMD-specific ROCMFP expert formats and conflict with the
own-quantization rule. HIP becomes appropriate only if an AMD target becomes
primary or an unmodified Lucebox oracle is temporarily required.

The portable work is the `deepseek41` tensor contract, CSA2 cache sharing and
hierarchical candidate selection, Engram hashing, DSpark capture/rollback/verify
semantics, expert ownership, protected experts, router bias, and streaming
scheduling. The graph, pack format, quantizer, CUDA kernels, placement planner,
and DSpark integration must be Strata-owned. The first correctness boundary is a
CPU candidate-selection reference that extends past 16,384 compressed rows,
followed by a CUDA implementation that passes it away from near ties. No format,
converter, kernel, or model execution was implemented by this decision. Details
and non-claims are in
[own-quantization and backend-order evidence](../evidence/deepseek-v41-own-quantization-and-backend-order.json).

### DeepSeek V4.1 implementation kickoff, 2026-10-18

The first build cycle is split into three disjoint host-safe slices so the new
model family can enter Strata without importing Lucebox's runtime or ROCMFP
artifact:

| Slice | Writer path | File ownership | First acceptance |
| --- | --- | --- | --- |
| Checkpoint manifest gate | `.worktrees/deepseek-manifest` | `scripts/check_deepseek.py`, `scripts/tests/test_check_deepseek.py`, `data/deepseek_v41_manifest.json` | Python unit tests plus `just quality`; no checkpoint download |
| Geometry contract | `.worktrees/deepseek-geometry` | `include/strata/deepseek/geometry.hpp`, `src/deepseek/geometry_test.cpp`, minimal CMake test target | Host C++ test and `just quality` |
| Candidate-selection reference | `.worktrees/deepseek-candidates` | `include/strata/deepseek/candidate_select.hpp`, `src/deepseek/candidate_select_test.cpp`, minimal CMake test target | Host C++ tests for newest-block pinning, block top-k, restricted row top-k, ties, and visibility beyond 16,384 rows |

The parent checkout remains the build owner and integration point. Writers must
not modify `scripts/strata.py` or the top-level CMake target list; the parent
will integrate their disjoint targets after reviewing diffs and receipts. The
manifest slice may encode the already-pinned 1017 shape contract but must treat
the 510-GiB checkpoint as an external input, never download it, and emit a
refusal with missing or extra tensor families. The geometry slice defines only
the model contract, not an executable engine claim. The candidate slice is the
first CUDA-blocking correctness primitive and must use deterministic tie
behavior. No worker may start a model run, alter B550, or touch the in-progress
checkpoint transfer.

### DeepSeek V4.1 first host contracts, 2026-10-18

The three worker slices are now integrated in the parent checkout. The exact
1017 manifest gate compiles 114 tensor-pattern families, 96,085 indexed tensor
names, 94,464 routed-expert tensor entries, 48 shards, unpadded layer and
expert indices, and the 510,286,023,000-byte index total. Missing or unknown
tensor families are hard failures. The same gate passed against the official
revision `1bae0e1088993b9b82de08f59de5be5a34e42170` `config.json` and
`model.safetensors.index.json` metadata already fetched under `/tmp`; it did
not open a shard or download weights.

`strata::deepseek_v41` now owns the host geometry contract (40 backbone
layers, three DSpark-tail stages, the exact compress/KV/index/Engram sets, and
DSpark/candidate-selection dimensions) plus the deterministic two-stage CPU
candidate-selection reference. Selection pins the newest block, orders block
ties by block ID, restricts row top-k to selected blocks, resolves row ties by
row ID, returns ascending rows, reports near-tie diagnostics, and exercises
more than 16,384 visible rows. It is a correctness primitive, not a CUDA
kernel or engine path.

The common gate now runs `scripts/check_deepseek_contracts.py`, which checks
the manifest and configures only the dependency-free CMake project in
`src/deepseek`. An initial attempt to place these targets behind an option in
the top-level engine CMake file was rejected after configuration reached the
unrelated llama.cpp `FetchContent`; the standalone project now configures and
runs without fetching or compiling CUDA, HIP, or SYCL. Full commands, worker
integration evidence, sanitizer results, and non-claims are in
[first host-contracts evidence](../evidence/deepseek-v41-first-host-contracts.json).

### DeepSeek V4.1 B550 host bring-up, 2026-10-18

The pinned `7f882ef` contract revision was transferred to B550 as a Git bundle
and checked out at `/home/kearm/strata-deepseek-v41`, with the push URL pointed
at a non-repository path and verified by reading the remote config back. B550 is
therefore an execution host for this work, not a source authority. The transfer
did not use remote Git credentials and did not touch the already-active DeepSeek,
Qwen, or Fable transfers, the running tmux sessions, or the GPU jobs owned by the
indexing and distillation services.

B550 answered at `192.168.1.171` with two RTX 3090 Ti cards, and reports the
hostname `b550` today where an earlier probe recorded `compute`; `AGENTS.md` now
states that hostnames drift and selection stays by alias and address. GPU 0 was
held at 99% by the indexing and distillation services, so this validation stayed
CPU-only. GCC 15.2 and CMake 4.2.3 configured the dependency-free project, built
both contract tests, and passed CTest 2/2, with a separate command asserting that
no dependency directory was created. The deterministic candidate-selection
reference passed direct optimized and AddressSanitizer/UndefinedBehaviorSanitizer
runs. All eight build inputs, including both compiled test sources and the
standalone CMake file, matched the main-machine SHA-256 digests, and all 15
official 1017 metadata checks passed after copying only `config.json` and
`model.safetensors.index.json` from the pinned revision to the host. Commands,
per-check timings, digests, and non-claims are in
[B550 bring-up evidence](../evidence/deepseek-v41-b550-bringup.json).

### B550 Qwen AVX2 ceiling and DeepSeek CPU boundary, 2026-10-18

B550's live CPU ceiling is AVX2 with FMA3 and F16C, with no AVX-512. The
regular Strata Qwen engine was therefore built there at revision `83f67c4` for
both sm_86 cards with CUDA 12.4 and the portable AVX2 CPU baseline. The build
used the pinned llama.cpp tree `3cf0325`, supplied from the main machine after
the default GitHub FetchContent clone stalled behind four active transfers. All
145 build steps completed and linked the 62 MB `strata` engine.

The existing AVX2 kernels are already wired and passed on B550: router BF16 dot
parity, the i-quant expert-row parity suite, Q8_K activation quantization, and
the opt-in Q2 bitplane check. CTest passed 3/3. The CUDA device selftest also
passed without a model: the busy GPU 0 correctly refused its default plan, while
the idle GPU 1 reported 18.9 GiB free and marked that plan as fitting. The Qwen
model itself remains unavailable as a runnable Strata artifact because the
active source transfer is only 17 of 131 safetensors shards and no GGUF pack or
PLE table exists on the host.

A DeepSeek-specific AVX2 kernel is not the next useful CPU boundary. At the real
40,000-row candidate geometry, compiling the current reference for AVX2 improved
one call by only about 9% (2.019 ms to 1.831 ms, identical checksums). Stage
two costs about 2.000 ms because it fully sorts 16,384 candidate rows to keep
512; the vectorizable 40,000-row block-maximum scan costs only 0.035 ms. The
format-independent opportunity is bounded top-k/partial ordering, not an AVX2
scan rewrite. More importantly, no RESMP-owned DeepSeek pack layout exists yet,
so there is no weight-row layout for an AVX2 expert kernel to target. Full
commands, measurements, GPU occupancy, and non-claims are in
[B550 AVX2 ceiling evidence](../evidence/deepseek-v41-b550-avx2-ceiling.json).

### Qwen B550 HDD versus NVMe scratch decision, 2026-10-18

B550's `/mnt/weights` is a 21.8-TB rotational ext4 device and the root is a
3.6-TB NVMe with 2.1 TiB free. A completed 3,200,016,032-byte Qwen shard was
used as the storage substrate for bounded fio O_DIRECT reads while the Qwen
transfer remained active. Sequential HDD throughput was healthy at 202 MiB/s;
NVMe was 2.48 GiB/s. The runtime-relevant pattern is different: a
Strata-sized 1,382,400-byte expert-slot read averaged 12.37 ms on HDD versus
1.14 ms on NVMe at queue depth 1, and 66.55 ms versus 3.64 ms at queue depth
8. NVMe was 10.8x faster for the depth-1 expert pattern and 18.3x faster at
depth 8.

The decision is therefore split by path. The HDD remains appropriate for the
long source-checkpoint transfer and could stream a mostly sequential preload
without disaster. A runnable Qwen GGUF pack should be staged to NVMe scratch
before decode: at the measured mixed copy rate, a 70-GiB pack costs about six
minutes and a 125-GiB pack about eleven. A separate 953.9-GB NVMe exists but
is unmounted and contains foreign FAT/NTFS partitions, so the safe current
scratch target is the already-mounted root NVMe; the smaller drive must not be
formatted without a separate identity and data decision. Full measurements,
conditions, and non-claims are in
[Qwen B550 storage evidence](../evidence/qwen-b550-storage-read-baseline.json).

### Qwen B550 one-versus-two-GPU optimization plan, 2026-10-18

B550's two RTX 3090 Ti cards have no NVLink and report a `PHB` topology. GPU 0
hangs off the B550 chipset with an effective Gen3 x4 maximum; GPU 1 is on the
CPU root with Gen4 x16. Both embedding replicas remain resident. This makes
Strata's native layer split, helper expert
cache, adaptive CPU/GPU expert tier, PCIe share, and pipeline windows more
relevant than a K-Transformers-style tensor-parallel port. The local
K-Transformers checkout at `c6a9ee3` contributes only Qwen/DeepSeek registry
entries on top of upstream; no K-Transformers code is imported by Strata. Its
useful concepts, hotness-aware GPU experts and a CPU/GPU MoE split, already
have native Strata counterparts.

The source checkpoint is not itself runnable, but the RESMP-owned calibrated
IQ2_XS/Q2_0 artifact already exists on Strix and in the public RESMP-DEV
repository at revision `d802333`; both local shard hashes were rechecked on
2026-10-18. It is the first benchmark candidate, with the same external
GSQ-RCO artifact available as a control. Every benchmark must use identical
hashes, prompts, context, KV mode, speculative depth, expert profile, NVMe
staging path, and engine binary. Measure each single GPU separately, then
layer-split auto in both card orders and a bounded manual split sweep, then the
helper-expert alternative.
Only after choosing the best placements should `--adapt-async`, pipeline
windows, fused prefill, short-prompt helper sharing, and batch groups be added
and compared separately. A close community 2x3090 Qwen IQ3_S report suggests a
hypothesis around 135-145 decode tok/s and 1.8K-2.3K prefill tok/s, but it is
not a B550 measurement. The complete protocol, topology, K-Transformers audit,
and non-claims are in
[Qwen B550 multi-GPU plan](../evidence/qwen-b550-multigpu-optimization-plan.json).

### Calibrated IQ2_XS staging and fixed B550 slot topology, 2026-10-19

Strix holds the verified calibrated artifact but was unreachable over LAN,
ZeroTier, mDNS, and the local relay; five Wake-on-LAN packets to its pinned
wired MAC did not restore SSH. The exact public RESMP-DEV revision
`d80233332687dd87fe3a41292b7d500c966dbb63` is therefore being staged directly
on B550 by the maintained HFD CLI, bounded to aria2 x4 and one concurrent file.
The detached job writes status under
`/home/kearm/strata-scratch/qwen-iq2xs-calibrated/` and must finish both full
verification and the two pinned SHA-256 checks before the artifact is accepted.

The ASUS TUF GAMING B550-PLUS WIFI II documentation confirms the live PCI
result is fixed wiring, not a missing BIOS setting. PCIEX16_1 is the CPU Gen4
x16 slot and offers only a Hyper M.2 `PCIe RAID Mode`, while PCIEX16_2 is a
chipset slot documented as Gen3 x4/x1. There is no x8/x8 two-GPU bifurcation
mode. Swapping cards or forcing link generations cannot turn PCIEX16_2 into
Gen3 x8 or route CPU lanes to it. Full evidence is in
[B550 staging and PCIe evidence](../evidence/b550-iq2xs-staging-and-pcie-bifurcation.json).

### Calibrated IQ2_XS artifact staged on B550, 2026-10-19

Strix returned with the expected machine ID before the fallback HFD transfer
completed. A direct Strix-to-B550 rsync measured 112-118 MiB/s, so the bounded
public-HFD job was stopped and its partial file retained as the delta basis.
The 66,649,935,904-byte GGUF shard set completed in nine minutes. Both shard
digests match the public RESMP-DEV release, and the stale `.aria2` marker was
removed only after those hashes passed. The 1.50 GB prepared pack also copied
directly, and `dense.bin`, `index.txt`, `native_experts.txt`,
`conversions.json`, and `compat-bf16.json` match their deterministic-artifact
hashes. The complete benchmark input now lives under
`/home/kearm/strata-scratch/qwen-iq2xs-calibrated/` on root NVMe with 1.9 TiB
still free. No model has been loaded or benchmarked yet. Full transfer and hash
evidence is in
[direct staging completion evidence](../evidence/b550-iq2xs-direct-staging-complete.json).

### Qwen B550 split-pack, MTP, and first one-versus-two-GPU run, 2026-10-19

The staged prepared pack was valid for the original unsharded GGUF but not for
the published split files: its expert offsets were absolute offsets in the
unsplit tensor stream, and the PLE table lives in shard 1. A new
`pack-split/` was generated without changing expert bytes. The generator
emitted native-expert table v4, including layer 13's per-role cross-shard
columns; `dense.bin` and every tokenizer file stayed byte-identical. The
original pack remains untouched as provenance.

The verbless one-shot engine then loaded 32.23 GiB of experts and executed on
both physical cards. With the same prompt, profile, 2,233 slots, and greedy
sampling, B550 produced different one-token argmaxes across runs (157, 487,
and 220), so a one-token match is no longer treated as cross-host correctness
parity. A PLE-shard check, the 2.9 GB/s chipset-link probe, and the 25.0 GB/s
CPU-root-link probe identify the physical cards despite the engine's remapped
`CUDA0` label.

The missing Qwen MTP runtime was reconstructed from the pinned BF16 checkpoint
using only its 31 range-requested tensors (5.214 GB), with all pinned
SHA-256 checks passing. The Q2_0 GGUF and runtime layout are now local NVMe
artifacts. On a 25-token prompt and 94-token completion, two-GPU auto split
with MTP held 22,207 experts and observed warm decode rates of 200.6 and
208.7 tok/s. GPU 0 alone held 11,360 experts at 82.1 and 92.9 tok/s; GPU 1
alone held 9,934 at 98.5 and 116.7 tok/s. GPU 1's Gen4 x16 link outweighs its
smaller cache. Adding pipeline windows 2 traded 234 resident experts for warm
runs of 219.1 and 214.2 tok/s, a directional gain that needs repeated
interleaving before promotion.

These are first bring-up and optimization observations, not release claims.
The one-token result does not prove generation quality, and the short warm
coding prompt does not establish long-context or multi-client performance.
All task-owned model services were stopped; the unrelated embedding replicas
remain resident and untouched. Full commands, hashes, occupancy, timings, and
non-claims are in
[Qwen B550 baseline](../evidence/qwen-b550-iq2xs-bringup-and-mtp-baseline.json).

### Speculative-head and QAT direction, 2026-10-19

Research across the pinned DeepSeek-V4.1-Flash checkpoint, the DSpark and
DeepSpec releases, current acceptance-loss papers, and the local DFlash2
campaign separates the immediate production lane from the next research
architecture. DeepSeek-V4.1-Flash does not use a DeepSeek-V3-style joint MTP
module. Its 2,401 `mtp.*` tensors are a 7.388-GiB DSpark stack: three
DeepSeek-V4 blocks, target layers 37-39, a five-token block, 128 routed
experts with three active, a rank-256 Markov head, and a scalar confidence
head. DSpark reports 16-18% longer accepted blocks than DFlash and 27-31%
longer than EAGLE-3 in matched open experiments, and 60-85% faster per-user
generation than MTP-1 in DeepSeek's production serving system.

For Strata, the native one-layer Qwen4Exp MTP remains the first practical QAT
target because it is already executable, shares the target tokenizer and LM
head, and produced 69-71 accepted drafts from 71-72 offered on the short B550
coding probe. The higher-upside research lane is not more selector-only
distillation: it is a DSpark-style rank-256 Markov head and calibrated
confidence head over the promoted DFlash2 generation-3 full head. Public
DSpark Qwen3 checkpoints are references, not Flash-Next-compatible weights;
their target feature seam and vocabulary differ.

The first training pass should freeze the calibrated target, capture
anchor-bounded pre-LM-head hidden states and exact loss mass, and compare
acceptance-directed EAL/LK objectives against KL and DSpark's weighted
0.1 CE plus 0.9 TV objective. A DSpark-style student also trains its
confidence head with weight 1.0 and position decay gamma 4. Deployment
quantization follows a BF16 candidate that already wins live acceptance. The
existing MXFP4 GPTQ path is post-training quantization, not QAT; true
fake-quant/straight-through QAT is justified only if the quantized BF16
candidate loses exact parity or paired acceptance. Promotion always requires
exact target-controlled parity, paired held-out and corpus acceptance, and a
same-day throughput/occupancy receipt. Full sources, local DFlash2 limits,
and non-claims are in
[speculative-head research](../evidence/qwen-dspark-mtp-qat-target-research.json).

### DSpark2 Qwen3.8-27B training parameters, 2026-10-19

The local Qwen3.8-27B environment is the correct place to develop DSpark2
before attempting a Flash-Next target adapter. It already has the promoted
generation-3 DFlash2 head, a 127-prompt / 11,273-cycle combined corpus, the
excluded 25-prompt Fable live gate, and a working CUDA trainer. This is a
training prototype, not a Flash-Next drop-in: the 27B target has 64 layers and
hidden size 5,120, while Flash-Next has 48 hybrid QSA/GDN/PLE layers and
hidden size 2,560.

The existing captures cannot train official DSpark unchanged. They preserve
target top-64 IDs/values and the greedy token, while DeepSpec's TV/L1 and
confidence objectives require aligned full-vocabulary target logits. A block-7
full-logit re-capture over the current combined corpus is projected at about
41 GiB, comfortably within B550 NVMe capacity. The existing corpus is highly
skewed to four- and five-position blocks, so block-7 data must be captured
rather than padded.

The staged parameters are: retain the promoted G3 five-layer head and target
layers 5/19/33/47/61; add Markov rank 256 and a scalar confidence head; use
block size 7; train new heads first for three epochs at about 3e-5 with
official loss weights CE 0.1, TV/L1 0.9, confidence BCE 1.0, and position decay
gamma 4; then jointly train rank-8/alpha-16 LoRA at about 1e-6 for two epochs.
The new heads use zero weight decay and 4 percent warmup; the joint stage uses
the measured G3 weight decay around 1e-4. A one-epoch EAL/LK or on-policy
error-replay arm follows only after a supervised winner. Official DeepSpec's
from-scratch 6e-4, batch-512, ten-epoch recipe is a reference, not a local
default: its corpus is much larger and prior local proxy metrics repeatedly
failed to predict live acceptance.

A bounded live smoke on free GPU 0 validated the current trainer: 512
stratified cycles, rank 8, LR 1e-6, 488 steps, 11.66 seconds training time,
11,041 MiB peak GPU memory, and exit 0. Full DSpark TV/full-logit training is
not included in that timing. Full corpus, prior-search, official-config,
resource, and non-claim details are in
[DSpark2 parameter evidence](../evidence/dspark2-qwen27b-training-parameters.json).

### Qwen B550 explicit-hugepage decision, 2026-10-19

	The current calibrated IQ2_XS/Q2_0 two-GPU MTP server was run with a
	runtime-only pool of 16,512 explicit 2 MiB pages and with
	`STRATA_NO_LARGEPAGES=1`. The arms alternated across four server starts. The
	default arm reported `hugetlb 2 MB pages`; the control reported 4 KiB pages.
	Each arm contributed eight warm requests after a discarded cold request.

	Warm decode was effectively tied and slightly favored 4 KiB pages: the
	medians were 217.1 tok/s for hugetlb and 217.45 tok/s for the control. Warm
	prompt medians were 136.45 and 135.8 tok/s. Every warm request accepted 71
	of 72 drafts, and all response content matched one SHA-256. Hugetlb did
	reduce the 32.23 GiB expert-load phase from a median 47.5 seconds to 40
	seconds in alternating rounds.

	The page pool was released after the test. Persisting it is not justified for
	this fully resident workload because the only measured win is startup/load
	time while a permanent pool would remove about 32 GiB from general memory.
	Revisit explicit pages for a startup-sensitive resident service or after a
	measured host-expert/cache-miss-heavy workload wins. Full protocol, cleanup,
	and non-claims are in
[Qwen B550 hugepage A/B](../evidence/qwen-b550-iq2xs-hugepage-ab.json).
	The operator procedure for temporary allocation, boot-time persistence, and
	deliberate un-persistence lives in
	[troubleshooting](TROUBLESHOOTING.md#linux-allocate-explicit-2-mi-huge-pages-only-after-a-measured-reason).
	It deliberately keeps server shutdown from releasing the pool: page ownership
	is a host decision, not a model-lifecycle side effect.

### DSpark2-Qwen full-logit distillation on the Prime cloud lane, 2026-10-19

The MLX DFlash2 prediction-head work is now the distillation template. The
draft model emits hidden states and deliberately owns no LM head; the frozen
target head is supplied externally (MLX `TargetOps.logits_from_hidden`, trainer
`--lm-head`). Full-logit capture stores `target_logits` F32 `[5, 248320]` per
cycle, which is exactly the aligned full-vocabulary signal the DSpark TV and
confidence objectives need, replacing the earlier top-64-only limitation. The
trainer branch reached `5f47153`, adding configurable selector/CE/TV weights, a
`--selection-metric auto` guard, an MXFP4 QAT fake-quant path with
straight-through gradients, and a training fingerprint (model + capture SHA-256
plus hyperparameters) bound into checkpoints and receipts. Twenty focused tests
pass locally, including the MXFP4 straight-through gradient and the aligned
full-vocab distribution loss.

Work moved to the Prime cloud lane (RTX 6000 Ada 48 GB) because Modal's free
credits are effectively exhausted. The user's own `dflash-lr-ext` session is
running the DSpark-weighted hybrid sweep there (ce 0.1 / tv 0.9, rank 8, alpha
16, seed 73) on a frozen 4,096-cycle full-logit corpus; that job was preserved
and never stopped. A Codex-armed watcher for a redundant weights-1.0 baseline
on the incoming 12,000-cycle slice was killed to avoid contending for the single
GPU; it created no training directory and left the transfer running.

Measured LR trend on the frozen corpus is monotonic through 4e-6: validation CE
7.152 at 5e-7, 7.137 at 1e-6, 7.069 at 2e-6, and 6.615 at 4e-6 (3,818 steps,
~280-300 s each), so the DSpark2-Qwen rank-8 LR floor is at or above 4e-6,
materially higher than the earlier selector-only ~1e-6 regime, and the upward
sweep is still open. A Codex MXFP4 QAT smoke (hybrid, rank 8, 128-cycle pilot)
exited 0 at 13.4 GiB peak and 164 s for 99 steps, about 11x the BF16
full-replay cost, which fixes QAT as a winner-only step rather than a sweep
default. This all trains the Qwen3.8-27B prototype (hidden 5120 / 64 layers),
not Flash-Next (hidden 2560 / 48 layers); no Flash-Next DSpark2 training, no
promotion, and no live-acceptance gate ran this turn. Full state, commands, and
non-claims are in
[DSpark2-Qwen cloud training state](../evidence/dspark2-qwen-cloud-training-state.json).

The B550 explicit-hugepage A/B is reviewed and stands: hugetlb cut the 32.23 GiB
load median from 47.5 s to 40 s but left warm decode tied at ~217 tok/s with
identical 71/72 acceptance, so `vm.nr_hugepages` stays 0 and page ownership
remains an operator action. The Optane driver work is out of scope; no B550 or
Strix GPU was probed, launched, or benchmarked this turn.

### GSQ/RCO pruned Qwen variant and prune-heal-quantize-verify order, 2026-10-19

The IST-DASLab Coder release was inspected live and pins the method this track would
reproduce: 512 routed experts per layer across 48 layers with 10 active per token, 256
of 512 retained (12,288 of 24,576), retained weights at 3.5 bpw for an effective
1.89 bpw over the original 176.9B parameters. Shard 1 is 29.6 GB and must be resident;
shard 2 is the 28.8 GB per-layer n-gram table at IQ4_NL, neither pruned nor searched,
and may be served from disk. The vendor's own framing is that the resident working set
of a 176.9B-parameter model fits a single 32 GB accelerator, which makes one V100 SXM2
the natural first runtime target and two P100 16 GB cards the layer-split control.
SWE-bench Verified 79.20 against a BF16 base of 82.80 (95.7% retained) and LiveCodeBench
v6 87.43 unchanged are vendor numbers at xhigh reasoning effort, not reproduced here.

Two Apache-2.0 tools implement the method. GSQ (arXiv 2604.18556) is post-training scalar
quantization: GPTQ second-order initialization, then Gumbel-Softmax refinement of
per-coordinate grid assignments and per-group scales under Lion with a cosine schedule,
per-layer shards offloaded to a meta device so models larger than VRAM quantize, and a
reassembled HF checkpoint. It stays in a symmetric group-wise scalar format compatible
with GGUF K-Quant deployment. RCO (arXiv 2605.00649) does the selection: it optimizes the
KL divergence of the whole pruned model jointly across layers on a Riemannian budget
manifold, with tangent projection, retraction by binary search on a monotone cost map, and
vector transport, so the budget holds to floating-point noise. `rco_search_prune.py` emits
`mask.pt`, `run_build_checkpoint.py` materializes the pruned checkpoint, and `src/unfuse.py`
splits fused 3D MoE experts. GSQ's listed wrappers cover Qwen3.5/3.6-MoE but not
Qwen3.8-Flash-Next, so wrapper support for its hybrid QSA/GDN/PLE layers is unconfirmed and
is the first gate.

On RCO versus a REAP-style heuristic: with compute available RCO is the stronger selection
method, because a top-k importance ranking is a per-layer proxy with no joint search while
RCO optimizes the full-model KL under exact per-layer budgets, and the authors report it
matching or exceeding EvoPress/EvoESAP at 3-16x lower wall-clock. Two qualifications keep
this from being unconditional. GGUF stores one expert count for the whole model, so a global
budget cannot exploit per-layer sensitivity anyway; RCO still wins on joint loss, but the
margin over a good per-layer heuristic is a measurement, not a certainty. More importantly,
method and calibration are independent axes, and calibration is our real lever: the vendor
calibrated on a generic code, agentic, vision, and spatial mixture and explicitly invited
feedback on capabilities absent from it, while we already record activated experts per layer
and position on our own agent traffic through `--dump-routing`. The decision is therefore to
run RCO as the primary arm and a REAP-style top-k-from-trace selection as a nearly free
control, and to accept RCO only if it beats that control on our held-out acceptance rather
than on vendor scores.

The stage order is prune in BF16, heal in BF16, quantize once at the end, then verify
bit-exactly. Healing a quantized artifact and re-quantizing discards most of the adaptation,
because the re-rounding removes what the heal moved. QLoRA CPT restores nothing that pruning
deleted; those parameter blocks are gone, and attempting to recover them would be
antithetical to the release's premise. What a short heal run adapts is the router
redistributing load across a 256-expert pool and the retained and shared weights compensating
for lost specialization, which is plausibly what lies behind the vendor's 2026-10-17 update
raising SWE-bench Verified from 75.60 to 79.20 with looping reduced, though they do not
attribute it to a healing run. The n-gram table stays frozen throughout, as it is a lookup
rather than a matmul weight and the vendor excludes it from both search and quantization.

Local position: we hold the RESMP-owned source at `~/models/Qwen3.8-Flash-Next-BF16`
(335 GiB, 131 shards), which is the base any re-pruning or re-quantization starts from, so
the own-artifact contract is satisfiable without depending on a borrowed quantized file. The
deployment half is already owned and is the correctness-critical half: `tools/strata_pack.py`
builds and verifies under the rule that `decode(pack) == dequant_ggml(source)` bit for bit,
canonicalized over 757,139,840 blocks; `tools/iq_pack.py`, `tools/quantscope.py`,
`tools/standard_imatrix.py` with its pinned `256x2048` calibration corpus,
`tools/make_profile.py` with `--n-expert 256`, and `tools/bench_eviction.py` complete the
pack, profile, and policy-replay machinery. The LoRA infrastructure exists but targets
Qwen3.8-27B (hidden 5120, 64 layers) rather than Flash-Next (hidden 2560, 48 hybrid layers),
and the existing MXFP4 QAT fake-quant path with straight-through gradients measured about
11x the BF16 full-replay cost, so QAT stays a winner-only step and is justified only if the
GSQ BF16 candidate loses exact parity or paired live acceptance. GSQ, RCO, peft, and unsloth
are not cloned locally.

Sequencing is Qwen first, then DeepSeek. Qwen is executable against artifacts we already
hold and validates the methodology on one 32 GB card. DeepSeek V4.1 Flash remains
contracts-only in Strata, with manifest, geometry, and candidate-selection references but no
runnable pack, quantizer, or CUDA backend, and its 763B scale with 189.13 GiB of Engram
tables in mixed FP8 and packed MXFP4 storage makes it a distinct and larger undertaking
rather than a parallel one. The same prune, heal, quantize, verify shape transfers once a
backend exists.

No component was built, no repo cloned, no model downloaded, pruned, healed, quantized,
packed, or run this turn. GSQ's Flash-Next wrapper support is unconfirmed, and the stage
costs are not estimated beyond the vendor's RCO efficiency claim. Full pinned facts, the
local inventory, the stage gates, and the non-claims are in
[GSQ/RCO prune-heal-quantize plan](../evidence/gsq-rco-prune-heal-quantize-plan.json).


### GSQ/RCO compression preflight, 2026-10-19

The first implemented slice is metadata-only: `scripts/check_compression.py` validates
the local Flash-Next BF16 source, its exact 48-layer/512-expert/10-active geometry,
the 48 gate plus 48 fused gate-up plus 48 fused-down expert tensors, the 128 PLE
n-gram shards, shard completeness, the pinned GSQ/RCO clones, and a Transformers
runtime new enough for `qwen4_exp`. Focused tests cover checkpoint mutations, the
runtime boundary, and tool revision/entrypoint checks. The check never opens a
safetensors payload, downloads a model, imports torch, or claims a compression run.

The live preflight passed against the complete local source at
`~/models/Qwen3.8-Flash-Next-BF16` (131 shards, 1,658 index tensors, no transfer
markers). It also pinned an important runtime boundary: Transformers 5.7.0, the
version declared by RCO, rejects `qwen4_exp`, while 5.20.2 loads
`Qwen4ExpConfig` and `Qwen4ExpTextConfig` and maps `qwen4_exp_text` to
`Qwen4ExpForCausalLM`. Transformers' Qwen4-Exp implementation inherits from the
Qwen3.5-MoE classes that GSQ already wraps, including the conditional
`text_config`, language-model layer prefix, hybrid linear/full layers, shared
expert, and fused 3D routed experts. A GPU environment must therefore override
RCO's declared 5.7 pin with at least the 5.16 support family (5.20.2 verified for
config loading). A later tiny-model probe then validated RCO's router hook and
physical fused-expert materializer on CPU, as recorded below. GSQ's PLE-aware
layer movement remains unvalidated.

Full commands, exact counts, the 5.7-versus-5.20 result, and non-claims are in
[compression preflight evidence](../evidence/gsq-rco-compression-preflight.json).
No model object, RCO search, GSQ run, heal, quantization, pack, or inference was
executed in this slice.


### Trace-derived REAP pruning control, 2026-10-19

The cheap control arm for the GSQ/RCO track is implemented. `tools/reap_mask_from_traces.py`
consumes the engine's exact `--dump-routing` record format (`int32 layer`, `int32 k`,
`int32 expert ids`, `float32 router weights`), ranks each layer by true router weight or
activation count, resolves ties by ascending original expert ID, and keeps an exact budget
(default 256 of 512). Sparse layers are filled deterministically and fill IDs are reported
separately. The JSON mask records every trace path and SHA-256; an optional Strata profile
is written through the existing profile format and read back in tests. Serve-mode records,
whose multi-token dispatcher emits zero weights as unit activations, are handled explicitly.

Five focused tests cover weighted tie behavior, zero-weight serve records, exact sparse fills,
CLI/profile round trip, and malformed-trace rejection. The test is wired into `just quality`
as the `compression-tools` domain. No routing trace currently exists in this checkout, so no
real mask was generated; the tool prepares for trace capture and is a heuristic control, not
RCO's joint full-model KL search. Full contract, checks, and non-claims are in
[REAP trace-control evidence](../evidence/reap-trace-control.json).


### Tiny Qwen4-Exp RCO compatibility probe, 2026-10-19

`tools/validate_qwen4exp_rco.py` instantiates a tiny random
`Qwen4ExpForCausalLM` under Transformers 5.20.2, imports the pinned RCO tree, and
exercises the two model-specific boundaries that blocked a real pruning run.
RCO reads the expected `(2,4,2)` MoE geometry; `Qwen4ExpTextTopKRouter` supplies
the three-value logits/scores/indices signature RCO consumes; the fused
`Qwen4ExpTextExperts` layout executes through RCO's STE wrapper; and RCO's
checkpoint materializer physically shrinks router plus fused gate-up/down tensors
from four experts to three before another finite forward.

This ran on CPU with a tiny random model, not the 360 GB target checkpoint. It
removes the structural Qwen4Exp/RCO adapter objection and justifies moving to a
real GPU model-load/calibration boundary, but it does not validate full-model KL,
calibration data, PLE-aware GSQ layer movement, quantization, packing, or output
quality. Evidence is in
[tiny Qwen4-Exp RCO probe](../evidence/qwen4exp-rco-tiny-probe.json).


### Modal L4 Qwen4-Exp/RCO smoke, 2026-10-19

`tools/modal_qwen4exp_rco_probe.py` runs the tiny validator on one Modal NVIDIA
L4 with Python 3.12, Torch `2.14.1+cu130`, Transformers `5.20.2`, and RCO pinned
at `9a1e09c`. The CUDA probe passed the same geometry, router triple, STE fused
expert forward, finite output, physical expert shrink, and finite shrunk output
contracts as the CPU probe. The observed Modal metered total moved from $21.38
to $21.58 while billed cost remained $0.00; the $0.20 delta includes the initial
git-less image-build failure and the successful retry. Result and log are retained
under ignored `build/compression-cloud/`, with the durable record in
[Modal L4 probe evidence](../evidence/qwen4exp-rco-modal-l4.json).

This advances runtime compatibility only. It does not load Flash-Next weights,
run RCO calibration or full-model KL, train a heal adapter, quantize, pack, or
measure performance, and it does not size the eventual multi-GPU search.

### Qwen B550 full-VRAM clean MTP control, 2026-10-19

With explicit authorization, the two resident B550 Jina embedding replicas were
stopped cleanly. The pinned Qwen IQ2_XS/Q2_0 two-GPU MTP configuration then fit
all 24,576 profiled experts in VRAM, 12,288 per card, loaded 32.23 GiB at
1.07 GiB/s, and retained 3,649 MiB free with everything loaded. On the exact
prior short coding prompt, one discarded warm-up and five measured requests
produced median prompt and decode throughput of 151.5 and 227.4 tok/s; every
request completed 94 tokens, offered 78 MTP drafts, accepted 66, and returned
one output-content SHA-256. The clean median is 4.96 percent above the prior
two-sample mean with roughly 22k experts resident, but the arms were not
interleaved, so this is an observational control rather than a causal service
benchmark.

The task-owned server was stopped afterward and both GPUs returned to idle.
The embedding units remain intentionally stopped, so their owner must restart
them before sindexer depends on ports 1236 and 1237. Strix was probed read-only
as a fallback and is online with an idle RTX 5070 and accessible NPU device
node. Full state and non-claims are in
[full-VRAM clean control](../evidence/qwen-b550-full-vram-clean-control.json).

The stopped embedding units were restored immediately after the first
post-merge `sindexer update` exposed the dependency with nginx 502 responses.
Both replicas returned the expected Jina model on ports 1236 and 1237, the Mac
tunnel route recovered, and the index-update retry completed with 337 chunks
created across 4 files. The transient initial 502s were not diagnosed beyond
that restore-and-success boundary.

### DSpark2-Qwen GPU provider selection, 2026-10-19

The full-logit lane stays on Prime Intellect, with one RTX 6000 Ada 48 GB as
the preferred card when stocked. A real Prime A100 80 GB control ran the same
DFlash2 G3 model, immutable teacher-logit capture, trainer revision, rank, and
hybrid CE/TV objective. It completed 99 steps in 11.459 s
(`0.115748 s/step`) and peaked at 9.428 GiB allocated. The authoritative
17,500-cycle Ada receipt is 16,587 steps in 1252.894 s (`0.075535 s/step`)
with 9.670 GiB peak allocation. At the observed prices, A100 is 1.53x slower
per step and 2.51x more expensive per step. Memory is not the constraint:
trainer allocations stayed below 10 GiB, while observed GPU telemetry peaked at
9.77 GiB on Ada and 10.12 GiB on A100. A 48 GB card has ample capacity, and
80 GB plus multi-GPU bandwidth does not help this sequential batch-1 workload.

Prime also remains the best provider lane after account probing: Modal has no
remaining credit headroom and higher comparable-GPU rates, RunPod has a zero
balance, GMI is inference-oriented, Vast requires elevated 2FA, and Lambda has
no token. The task-owned A100 pod was terminated after receipt harvest and
billed $0.5393. A later inventory query listed no Ada; inventory is transient,
so an unmeasured H100, H200, or RTX 5090 substitute is not authorized by this
decision. Full measurements and non-claims are in
[GPU provider selection](../evidence/dspark2-gpu-provider-selection.json).

### B550 concurrency fallback tier and CPU-embedding capability, 2026-10-19

Three questions were answered by live measurement, not documentation. First, can
Strata serve concurrent requests as an agent-tool fallback tier? The engine does
support it: `--batch N` slots with `--batch-groups auto` across a layer split,
`--batch-mtp` (one MTP proposal per slot) on a single GPU, and
`concurrency.serving` on `/v1/status`. But on this launch-bound,
expert-streaming workload concurrency buys latency fairness, not aggregate
throughput. The two-GPU full-residency config (24,576/24,576 experts, 3,491 MiB
free) measured aggregate decode 149.6 tok/s at C=1, 126.3 at C=2, and 158.1 at
C=4; per-request median fell 199.8 to 49.7 tok/s across that range, likely because each
verify window carries one token of every active slot (a hypothesis consistent with
`docs/BATCHING.md`; no profile isolated the cause). Those are two different
denominators and must not be read as one number: the aggregate figure is total
completion tokens divided by total request wall time across the whole round set
(so it includes prompt time for every request, not decode only, despite the
driver reporting it as a decode rate), while the per-request figure is the median
of each request's own engine-reported decode rate. The 227.4 tok/s figure quoted
elsewhere for B550 is a different experiment: the full-VRAM clean MTP control
from the previous entry, a two-GPU run with no batch slots. A single-GPU
`--batch-mtp` config (13,236 experts resident, rest streaming) measured 111.4 /
99.0 / 106.0 tok/s aggregate at C=1/2/4. So several concurrent agent requests can
be served without any one waiting for a whole answer, but total tokens/sec stays
flat: the two-GPU solo path (~200 tok/s) remains the fastest single stream, and
batch slots trade per-request speed for fairness. Whether MTP drafts run inside
batch slots is unconfirmed; the batch-slot timing path reports `draft_n=0` and
does not populate the per-request draft counters, which is not proof that
speculation is off.

Second, is CPU-only embedding reasonable? Two distinct embedders run on B550. The
sindexer live collection (`jina1536-mxfp4-v1`, 1536-dim) is served by the CUDA
Jina MXFP4 embedder on ports 1236/1237 behind nginx 1238; a separate always-on
CPU embedder (llama.cpp `Qwen3-Embedding-0.6B-Q8_0`, 1024-dim, 16 threads) runs
on port 1235 and is bound to a different collection, so the two are not
drop-in interchangeable without a reindex. Measured, the CPU Qwen embedder has
lower single-request latency (0.020 s versus 0.081 s through the GPU balancer)
but is about 4.7x slower on bulk throughput (GPU 183.1 versus CPU 38.8 items/s on a
batch of 32; GPU/CPU = 4.72). CPU-only embedding of the small model is therefore reasonable for
interactive or light use, not for large reindex sweeps.

Third, is the MXFP4 embedder CPU-capable, and could it move to Strix? As shipped
it is CUDA-only: `cuda_embed_server.py` raises if `torch.cuda.is_available()` is
false and runs the Triton `matmul_ogs` MXFP4 kernel on `cuda:0`. There is no CPU
execution path for the MXFP4 Jina build; the CPU embedder is the separate Qwen
model. Strix has an RTX 5070 Laptop (8 GB, CUDA) and an Intel Arrow Lake NPU
(`/dev/accel/accel0`, `render` group). The MXFP4 Jina embedder could in principle
run on the Strix RTX 5070 if VRAM and Triton MXFP4 support SM120 (Blackwell
laptop); the NPU path is a separate, unverified question. Strix was probed
read-only this turn; no embedder was deployed there and no SM120 MXFP4 execution
was tested.

During the run an unrelated fleet defect surfaced and was worked around. After a
benchmark restart the GPU embedding units crash-looped because
`kernels.get_kernel('kernels-community/gpt-oss-triton-kernels')` could not verify
publisher trust: the stored HF token at `~/.cache/huggingface/token` (dated Oct 6)
is invalid, and the org-overview trust endpoint returns 401 with the token but 200
anonymously. A reversible systemd drop-in
(`/etc/systemd/system/sindexer-embed-gpu@.service.d/hf-anon-trust.conf`,
`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`) makes the trust check anonymous and loads the
cached kernel; the credential file was not modified or deleted. Both units were
verified active, the 1238 balancer round-trips a real 1536-dim embedding, and
sindexer update/search succeed end-to-end. The invalid token itself still needs
the user's `hf auth login --force`; the drop-in is a workaround to remove once a
valid token is set. Full measurements, hashes, and non-claims are in
[concurrency and embedding evidence](../evidence/qwen-b550-concurrency-fallback.json).

### Strix MXFP4 embedding tier, 2026-10-19

The question was whether the sindexer Jina MXFP4 embedder is built for
acceleration on Strix, and whether it could host there. Both are answered yes on
the CUDA path, by measurement rather than by version reading. The Triton MXFP4
`matmul_ogs` kernel from `kernels-community/gpt-oss-triton-kernels` compiles and
runs on the RTX 5070 Laptop's SM120 silicon (compute capability 12.0): a direct
probe with packed E2M1 weights and E8M0 scales returned
`MXFP4_MATMUL_OK shape (8, 64) dtype torch.bfloat16 finite True`. The unmodified
`cuda_embed_server.py` then served
`jina-code-embeddings-1.5b-block-gptq-mxfp4-32k` on Strix, returning 1536-dim
embeddings that agree with the B550 RTX 3090 Ti reference at cosine 0.99990560
and 0.99990414 on two code inputs (max absolute element difference 1.241e-3 and
2.521e-3; the residual is likely MXFP4 kernel ordering between Ampere and
Blackwell, a hypothesis no ablation isolates).

Strix's environment needed one alignment to the proven B550 combination:
`transformers` 5.20.2 there requires `kernels` >= 0.17.2, a different package
layout without `kernels.utils`, so Strix was pinned to the B550-proven
`transformers` 5.17.0 with `kernels` 0.16.0 in an isolated probe environment
(`/home/kearm/.probe-mxfp4-sm120`). Strix also carries the same invalid Hugging
Face token as B550 (`hf auth whoami` reports "Invalid user token"), so the
embedder runs with `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` and the publisher-trust
check runs anonymously; the credential file was not modified.

That yields three embedding tiers with different characters. The B550 RTX 3090 Ti
MXFP4 path (1536-dim) is the bulk tier at 0.081 s single-request and 183.1
items/s on a batch of 32. The Strix RTX 5070 Laptop MXFP4 path (1536-dim, the
same model) is the interactive tier at 0.036 s single-request, 2.25x lower
latency than the B550 GPU path, though far lower on bulk at 15.9 items/s. The
always-on B550 CPU embedder (llama.cpp `Qwen3-Embedding-0.6B-Q8_0`, 1024-dim,
16 threads) is fastest per request at 0.020 s and reaches 38.8 items/s on bulk,
but it is a different model and dimensionality, so it is not a drop-in for the
1536-dim collection without a reindex. Strix can therefore host the exact
production embedding model, which the CPU tier cannot.

The Strix embedder runs standalone on `127.0.0.1:1236`; it was not put into the
sindexer routing path, no nginx balancer or tunnel was created, and the Intel
NPU path was not exercised. The model (1.1 GB) and the server module were
placed on Strix, the model by a B550 to Mac to Strix relay because this Mac's
`rsync` is openrsync 2.6.9 and cannot do remote-to-remote copies. Full
measurements and non-claims are in
[Strix MXFP4 embedding tier](../evidence/qwen-strix-mxfp4-embed-tier.json).

### B550 layer-split topology optimization, 2026-10-20

B550's two cards are not symmetric on the host bus, and the difference is
larger than the card order. The PCI tree puts GPU0 (`00000000:04:00.0`, bus 04) behind the
AMD 500-series chipset at Gen3 x4, 2.9 GB/s host-to-device as the engine probes
it, while GPU1 (`00000000:08:00.0`, bus 08) is CPU-root at Gen4 x16, 25.4 GB/s. The engine's
auto placement search already scales each stage's miss cost by its probed link
(x6.96 against x1.00 here), so the question was whether an explicit placement
beats the search on this asymmetric pair.

On a GPU verified clean (a pre-flight guard aborts if any foreign process holds
VRAM) and with the embedding replicas stopped for the window, five arms of the
pinned workload ran: the auto control, the same with the fast card first, an
explicit split of 30 layers with the fast card first, and the miss-cost constant
raised to 600 and to 2000. The explicit split-30 configuration was the winner.
Decode measured 236.0 tok/s median against the control's 226.9, and 243.6
against 227.3 when the arms were re-run with the control last, with prompt
throughput 165.9 against 151.8 tok/s, a 9.29% gain. The control is stable at
226.9 and 227.3 across the two orderings, and the control's expert prefill was
still 6.1 s when it ran last, so the gain is not a warm-page-cache artifact.
Reversing the card order alone changes little (230.1 to 229.3, about 1%),
because the auto search already reaches K=24 with 100% of the profiled pairs
resident, and raising `STRATA_SPLIT_MISS_MS` leaves the placement decision
unchanged, so that constant is not a live lever on this rig.

The mechanism is a hypothesis, not an isolated proof: giving the Gen4 x16 card
30 of 48 layers moves layer work and the expert-miss stream onto the fast link,
and it also changes the per-card cache sizing (14,499 slots and 599 MiB free
against 12,288 slots and 3,649 MiB) and the draft window (67 to 68 accepted of
79 to 80, against 66 of 78). The recommendation is to run `--gpu 1,0` with an
explicit `--layer-split 30` on this rig; nothing in the deployed configuration
was changed, and the result is specific to this model, this engine revision, and
this short-prompt workload.

One measurement hazard is worth recording because it nearly produced the wrong
conclusion. An earlier pass of the same arms measured 50 to 73 tok/s and
placement logs showing only 2.99 GiB free against the control's 20.04 GiB. The
cause was another session's live Ming ASR teacher transcription, which held
about 17.5 GB on each card; the 17,459 MiB difference in free VRAM matches that
footprint exactly. That job was not stopped. It was allowed to finish on its own
(500 of 500 on both arms), and the arms were re-run on a verified-clean GPU with
a guard that aborts on any foreign VRAM holder. Full measurements, the
contamination record, and non-claims are in
[layer-split topology evidence](../evidence/qwen-b550-layer-split-topology.json).

### B550 two-request queueing decision, 2026-10-20

The C=2 penalty is real in the built-in batch path. With the topology-aware
default (`--batch-groups auto`, two groups of one slot), aggregate throughput
fell from 142.66 tok/s at C=1 to 127.02 at C=2 and per-request decode fell from
176.6 to 75.65 tok/s. Making the two slots share one pipeline group was worse
(102.17 tok/s), and the split-30 placement that wins solo regressed to 106.29
tok/s at C=2. The default grouping is therefore already the best built-in
topology-aware batch mode.

Two process-level alternatives were also measured and rejected. Serving an
independent single-GPU model on each card reached only 109.11 tok/s because each
copy held just 13.7k of 24.6k experts and the two arenas drove the host to 71
GiB RAM plus swap. Sharing the 32.23 GiB CPU expert arena through
`--shared-expert-arena` removed the duplicate backing store and passed the pack
hash check, but measured 104.79 tok/s; duplicate RAM was not the primary
bottleneck.

For the measured exact short-prompt shape, the better topology-aware policy is to
avoid batch slots and queue serially on the two-GPU split-30 solo/MTP path. An
exact repeated binary-search pair completed ten requests at 222.53 aggregate
tok/s with 252.6 tok/s median decode; one request returned in about 0.42-0.44 s
and its queued peer in about 0.83-0.88 s. The same varied-prompt driver that
showed the C=2 batch loss measured split-30 C=1 at 137.49 tok/s against
106.29 tok/s for split-30 C=2, but it did not measure two varied requests queued
serially, so it is not a serial-C=2 control. The measured recommendation is
limited to the exact short-prompt shape; a varied-prompt serial C=2 control and
longer prompts remain open. Batch slots remain the fairness mode when avoiding
queue wait across more conversations matters more than aggregate latency. A
future engine improvement would need topology-aware batch MTP across a layer
split; the current `--batch-mtp` implementation is explicitly one-GPU-only.

The refreshed Hugging Face credential was copied from the Mac to B550 and Strix
with mode 0600. Both report `user=Kearm`; B550's anonymous-token drop-in was
removed, both embedding units restarted, and both the B550 balancer and Strix
standalone embedder return 1536-dim vectors. During the shared-arena run B550's
Realtek `enp7s0` link also dropped for 52 seconds and returned. The kernel log
shows the NIC link transition and no OOM, GPU reset, or panic; the experiment
had completed and its restore trap cleaned up. That NIC flap is an operational
hazard, not a diagnosed or repaired cause. Full measurements and non-claims are
in [two-request queueing evidence](../evidence/qwen-b550-c2-queue-topology.json).

### B550 long-session serving at 256K context, 2026-10-20

The short-prompt measurements elsewhere in this log do not cover the workload
that matters most: an extremely long coding session that prefills a large
context once and then decodes against it. That case was measured directly on
B550, with the pinned Qwen IQ2_XS/Q2_0 model, the two-GPU split-30 placement,
`--max-context 262144`, `--kv int8` and `--kv-resident 32768`. The prompt was
112,626 tokens of real C++/CUDA engine source (34 files) followed by a review
question, generated 128 tokens at temperature 0.

The KV cache is handled by splitting it between VRAM and pinned host RAM. There
are 12 QSA layers (every fourth of 48) and 1,056 bytes per cell in INT8, which
is 12,672 bytes or 12.375 KiB of KV payload per token, so the whole
262,144-cell table is 3.09 GiB of payload. With 32,768 hot cells per layer kept
in VRAM, the engine reported "32768 of 262144 cells per QSA layer in VRAM, the
K/V in 1.80 GiB of pinned RAM", and 92.14 percent of 740,474 KV block reads
were served from VRAM. The engine's 1.80 GiB is its measured host allocation
for the streamed representation, not the 3.09 GiB payload arithmetic, which
does not model page granularity or the resident-cell representation; host
planning should reserve at least the measured 1.80 GiB and treat 3.09 GiB as
the upper bound. The result was a 27.743 s prefill (4059.5 tok/s) and 128
tokens at 117.1 tok/s, with a 99.5 percent decode expert-cache hit rate.

On the question of whether the host's RAM is being used: it should not be, for
this workload. B550 has 91 GiB with about 85 GiB available while idle, the KV
needs 1.80 GiB of it, and the expert arena needs about 32 GiB. RAM is not the
constraint. Using more of it actively hurt: `--ple-io ram` locked the 28.8 GiB
n-gram table in 18.2 s and then prefilled 2.52x slower (1609.2 against 4059.5
tok/s) and decoded 1.89x slower (61.9 against 117.1 tok/s) than `--ple-io
direct`. Locking that much RAM evicts the page cache that the arena and the
table are read through, so a 2.5 GiB NVMe with a warm file cache beats a
91 GiB RAM table on this host. The community 2x Titan RTX run that uses
`--ple-io ram` had 125 GiB, so its choice is not portable to B550's 91 GiB.

What the numbers say is that KV and RAM are not where the time goes at long
context. Decode at 117.1 tok/s, with a 99.5 percent expert-cache hit rate and
92 percent of KV reads hitting VRAM, is bounded by the launch-bound per-layer
pipeline and by the MTP drafter's 61 accepted drafts of 87 offered. The next
optimization target is the decode pipeline, not memory. Full measurements,
including the explicit hugepage state and what was not measured, are in
[long-session evidence](../evidence/qwen-b550-longrun-256k.json).

### Cold KV disk tier, native packs, and Optane operations, 2026-10-20

An earlier revision of this record treated Optane as a parking-only destination
and proposed a canonical Q2_0 pack for the cold tier. Both assumptions were
wrong and are corrected here.

First, the staged artifact is enough. The IQ2_XS pack's `--spec T` requirement is
an EXPERT-path requirement, not a KV-path one: a native (IQ) pack serves its
experts from the GGUF and decodes through verify windows, and those windows
resolve the MAIN QSA layers' K/V through `qsa_kv_resolve` (verify.cpp:1231,1244),
which is exactly the state the pager owns. An earlier revision refused `--spec`
with `--kv-disk` on the reasoning that a native pack "needs the MTP ring", which
conflated the verify window with the drafter. The drafter's own state is a ring
over its last window, sized by that window rather than by the context, so the
ring is still refused while `--spec` is allowed.

Second, the pager has an explicit durability position. The disk granule is 32
blocks = 135,168 B = 33 x 4 KiB exactly, because a single 4,224 B block is 128 B
past a 4 KiB boundary and could never be an aligned direct transfer. A group's
payload is written whole and its valid bit only after, and every read verifies a
CRC over the payload and refuses the group rather than returning torn bytes.
That tolerance ends at the filesystem: exFAT has no journal, so the mount's
unmount discipline, not the pager, protects the directory. Five unclean
unmounts were observed in one session on this host and the volume then surveyed
clean (`fsck.exfat -n`: 21 directories, 101 files). The operating rules are
`docs/OPTANE_KV_TIER.md`.

Two defects were found by the pager's own tests rather than by a model run, and
both are recorded because the second would have produced plausible wrong
answers: `scatter_block` did not skip the first block's byte run, so a write and
its read agreed on the same wrong offset and a torn payload passed undetected;
and the loader recomputed the file layout instead of adopting the header's own
values, so a corrupt header was reported as a configuration mismatch. The header
checksum is now verified on open, and the header's `payload_offset` is the one
source of truth for the reader and the writer.

Nothing here is a measured decode result. The engine builds on B550 and the
pager's unit tests pass there, but the cold tier has NOT yet been compared
against the RAM path on real text, and no throughput, latency, or context
figure for it is claimed.

### B550 Optane session parking and the Mooncake boundary, 2026-10-20

Strata already has two distinct KV placement mechanisms, and only one of them is
a disk tier. During live inference, `--kv-resident` keeps hot QSA cells in VRAM
but the authoritative streamed K/V is device-mapped pinned host RAM; the
resolver copies misses from that RAM pool, not from NVMe. Disk session files are
the second mechanism: an explicit save serializes the running state, deepest
checkpoint, every authoritative QSA layer's K/V, and draft K/V, and an explicit
restore reads that file into a new engine process.

The Optane path was exercised with a single RTX 3090 Ti because session files
currently reject `--layer-split`, `--peer-device`, and `--batch`. On the HPE
OEM Intel 750 GB Optane partition (`ET000750KWJTF`, SMART passed with zero
media/data-integrity errors), a 112,626-token real-source conversation at
256K context became a 1,956,182,716-byte file in 1,462.9 ms. After the engine
was stopped and restarted, restore returned all 112,626 tokens and exactly the
same byte count in 2,231.6 ms; the engine attributed 2,114.9 ms to read plus
validation. Effective end-to-end rates were 1.245 GiB/s save and 0.816 GiB/s
restore, including the exFAT path, flush/rename, hashes, and validation. This
proves native whole-session parking on Optane, not live per-token paging.

The measured file is 17,368.84 bytes per token including running state,
checkpoints, and draft K/V. With the 669 GiB available before the run, that
shape represents about 367 identical 112,626-token sessions; a linear 256K
projection is about 4.55 GB, but that projection was not measured. The current
B550 has no capacity pressure that justifies moving the live authoritative KV:
one single-GPU 256K engine reported 3.09 GiB pinned KV and the host has 91 GiB
RAM. Many simultaneously resident sessions, not one long coding session, would
be the reason to add a native pager.

Mooncake is therefore not a B550 dependency. Its Transfer Engine provides
segments and asynchronous batch transfers across DRAM, accelerator memory, and
NVMe-oF; Store adds a distributed object pool, placement Master, replication,
and local SSD/NVMe tiers. Those facilities do not understand Strata's QSA block
layout, model/config fingerprints, residency tables, or validation protocol.
Bringing in Mooncake now would add a control plane without solving the
engine-side pager. The correct sequence is native session files first, a
Strata-native asynchronous block pager if local multi-session RAM pressure is
measured, and Mooncake only when a second inference host needs a shared or
replicated KV pool. Full measurements and non-claims are in
[Optane session evidence](../evidence/qwen-b550-optane-session-store.json).

### Disaggregated KV target architecture supersedes the prototype decisions, 2026-10-20

The conclusions above about a bespoke pager and a multi-host-only Mooncake
boundary are historical observations, not the current architecture. The target
is now [KV disaggregation](KV_DISAGGREGATION.md): one coordinator owns L0 VRAM,
L1 pinned host slots, L2 local Optane/NVMe groups, and optional L3 shared
storage through a common `KvBlockStore` ABI. Mooncake is not rejected because
it lacks QSA semantics; the Strata adapter supplies the block key, geometry,
epoch, and validation, while the store treats payloads as opaque bytes.

Four corrections to the experimental iteration are binding:

1. The serving path is authoritative. `verify.cpp` appends QSA K/V directly
   with `kv_append_q8_steps`/`kv_append_q8_step` and resolves through
   `qsa_kv_resolve`; hooks in `qsa_layer` alone cannot serve the model. The
   existing prototype is therefore quarantined until its append/read boundary
   moves into verify and shares one coordinator with the token path.
2. KV format is an input, not an architecture decision. FP16, INT8, Q4_0, and
   K8V4 all have format-specific aligned group sizes; the first INT8-only
   implementation was a control-compatibility shortcut, not a constraint.
3. The MTP drafter ring is separate bounded state and can coexist with the
   main-layer tier. It must not be managed as if it were a full-context QSA
   pool, but its presence is not a reason to refuse `--mtp` or `--spec`.
4. The observed 5.20-versus-14.25 perplexity comparison is void: the cold arm
   truncated attention to the small host cache and did not exercise paging.
   It is retained only as a failure example, not as a measurement.

Phase A must establish the coordinator and actual serving-path hooks; Phase B
must pass a matched live-model NLL control with forced cold reads and
evictions; Phases C-E add asynchronous I/O, shared storage, and placement
optimization. No current implementation satisfies those gates.

### Upstream v0.1.45 performance intake, 2026-10-20

The implementation base is now isolated from both the quarantined pager and
upstream's 0.2.0 release tree. `upstream-v0.1.45-engine` imported the coherent
`v0.1.45` runtime/tests/server tree and sibling SM86 stack through
`2725c23f`; `feature/kv-disaggregation-v0145` carries the disaggregation
architecture on that base. A source comparison proves the engine tree is the
upstream SM86 tree plus the owned accelerator-plugin ABI and DeepSeek host
contracts, not a partial hand merge.

Post-`v0.1.45` performance intake is selective. The host-aware prefill planner
is the first candidate, followed by a measured CPU-pool planner and opt-in
expert-I/O mechanics. The Linux expert-tier default flip stays out. Split
overlap, prefill pipelining, and concurrent prompt reads stay off until the KV
coordinator owns per-stage/per-slot state and B550's serial queueing policy is
retested. The isolated opt-in batch/stage telemetry patch (`79d8ea06`) was
imported because those controls need per-window and per-stage evidence; it is
disabled unless `STRATA_BATCH_TELEMETRY=1`. The latest app/serve iterations are
packaging, protocol, monitor, browser, picture-reader, or release changes
rather than B550 engine performance inputs. Full commit clusters, controls, and
the B550 reachability blocker are recorded in
[upstream intake evidence](../evidence/upstream-v0145-performance-intake.json).

### Disaggregated KV coordinator, Phase A slice, 2026-10-20

The merged v0.1.45 base changes one premise of the disaggregated KV plan. The
imported engine already implements the L0 and L1 tiers for a streamed QSA
layer: the authoritative K/V is in pinned, device-mapped host memory, VRAM
holds a bounded pool of page slots, and `kv_stream_resolve` makes the selected
blocks resident with a device-side CLOCK sweep before the attention runs. The
coordinator therefore does not reimplement residency. It owns the store, the
epoch rules, the readiness contract, and the counters that prove a cold read
happened. The device map stays the L0/L1 mechanism, and the group-to-page
relationship must be documented and tested so the two granularities cannot
drift.

The first slice is now implemented on `feature/kv-coordinator-v2`: the
`KvBlockStore` ABI with an in-memory reference store, the block identity with
epoch rules, and the `KvTierCoordinator` state machine, with nine host contract
cases. The contract that is enforced today is: a whole group is published as
one store put, a partial group is never published, the open tail is pinned and
never evicted, a rewind advances the epoch so the old bytes are unreachable, a
reset invalidates the store's groups, a checksum mismatch is a refusal rather
than a zero fill, and two coordinators with different stage or slot scopes
never share state.

Two defects were found by those tests rather than by a model run. The
quarantined prototype indexed its completion bitmap by the block inside its
group, so two groups of the same layer shared a flag; the new coordinator
indexes by the block itself. And a cold-read counter that moved only on success
could not prove a foreground cold read when the read was refused, so the
counter now moves when the read is issued and a separate counter records the
refusals.

The coordinator is not wired into the engine yet. The serving append, selection,
and resolve boundaries in `verify.cpp` are unchanged, and no KV byte has moved
between tiers. The host gate now includes the coordinator's contract test.
Full commands and non-claims are in
[phase A evidence](../evidence/kv-coordinator-phase-a.json).

### Disaggregated KV coordinator: Phase A build-out, 2026-10-20

The Phase A slice is now implemented on `feature/kv-coordinator-v2`, on top of
the merged v0.1.45 base. It adds the `KvBlockStore` ABI with an in-memory
reference store, the block identity with epoch rules, the `KvTierCoordinator`
state machine, the session that owns one coordinator per layer, the L2 local
file store, and the serving-path hooks behind an opt-in switch.

The switch is `--kv-tier <path>` with `--kv-tier-l1 <groups>`; it needs
`--kv-resident`, because a cold tier publishes the layer's host copy and only
a streamed layer has one. With the tier off, the serving path costs one branch
per window and nothing else.

The hooks are at the places the serving path really moves K/V: `verify.cpp`'s
`kv_append_*` calls and its `qsa_kv_resolve` calls. The append hook reads the
window's first position from the host-mapped step buffer, because the device
`step_` buffer cannot be read from the host. The resolve hook maps the
selection's cells to their blocks, deduplicates the groups, and makes each
group ready before the attention runs.

The L2 store writes whole groups. A group's payload is durable before its
valid marker is committed, the header is the only source of truth for the
layout, a group of another geometry, format, layer, or epoch is absent rather
than misread, and a partial read is refused, because a whole-group checksum
cannot verify it.

Four defects were found by the contract tests rather than by a model run. The
quarantined prototype indexed its completion bitmap by the block inside its
group, so two groups of the same layer shared a flag. A cold-read counter that
moved only on success could not prove a foreground cold read when the read was
refused, so the counter now moves when the read is issued and a separate
counter records the refusals. A file store that mixed the layer and the group
into its file index grew the file without bound, so the store holds one layer
and refuses a key of another. And a group checksum that covers the whole group
cannot verify a partial read, so the store refuses partial reads outright.

The hooks have never run against a model. The CUDA build, the identity gate,
the matched NLL control, the forced cold reads, and the 600K and 800K gates are
all outstanding, and the cold tier's benefit is unmeasured. B550 was
unreachable on both the LAN and ZeroTier paths for the whole session, so no
hardware acceptance gate ran. Full commands and non-claims are in
[phase A evidence](../evidence/kv-coordinator-phase-a.json).

### Disaggregated KV tiers: shared store and placement policy, 2026-10-20

Two more pieces of the disaggregated KV architecture are now implemented on
`feature/kv-coordinator-v2`, alongside the coordinator, the L2 file store, the
read batch, the serving-path hooks, and the graph-split proof.

The L3 shared store keeps the semantic boundary in the right place. Strata owns
the key, the geometry, the format, the layer, the group, the epoch, the
checksum, and the quota; the transport carries opaque bytes under a key it does
not parse. The epoch is part of the object key, so a rewind's bytes are a
different object and can never be served as current data. A real Mooncake client
implements the narrow transport interface, and the in-process transport is the
reference for what that interface must provide. The adapter's contract is
testable before a second host exists, which is the point: the shared tier must
not need a second machine to be correct.

The placement policy ships with the matched control a promotion needs: the same
workload, the same cache size, and the same access pattern with only the policy
differing. CLOCK is the baseline, because the engine's own device residency map
uses it and matching it keeps the cold tier comparable with the tier the engine
already has. A policy that does not beat CLOCK in that control is not promoted.
A control that a policy wins against itself is a broken control, and the
contract test refuses that case outright.

The repository gate now runs seven contract suites for the KV tiers: the
coordinator, the session, the file store, the graph split, the read batch, the
shared store, and the placement policy.

None of this has run against a model. The CUDA build, the identity gate, the
matched NLL control, the forced cold reads, and the 600K and 800K gates are all
outstanding, and the cold tier's benefit is unmeasured. B550 stayed unreachable
on both the LAN and the ZeroTier path for the whole session: the Mac's own LAN
moved to a different subnet, so the 192.168.1.0/24 home network is unreachable
from here, and the B550's ZeroTier node appeared once as a relay peer and then
left the peer list again. A persistent watcher with both lanes is running and
will capture the host's uptime, its boot window, the previous boot's kernel
errors, the Optane mount, the SMART state, and the GPU state on the first
successful login. Full commands and non-claims are in
[phase A evidence](../evidence/kv-coordinator-phase-a.json).

### Disaggregated KV tiers merged, and the hardware gate still open, 2026-10-20

The disaggregated KV work is merged. PR #10 brought in the v0.1.45 engine base
and the upstream intake ledger, and PR #11 brought in the coordinator, the store
ABI, the L2 file store, the L3 shared store, the read batch, the placement
policy, the serving-path hooks, the graph-split proof, the failure-injection
suite, and the live-model acceptance gate. The merged main is `b6927556`.

CodeRabbit reviewed PR #11 and posted thirteen actionable findings. All
thirteen were repaired and answered with the repair evidence, and its re-review
posted no new findings. The findings were real, and the most serious were that
the tier hooks ran inside the captured graph rather than at a host boundary, and
that the resolve hook read a device-resident selection from the host. The cold
read sent the checksum of the L1 slot rather than the checksum of the group it
published, so every shared-store cold read failed; the regression test for that
one fails on the old code and passes on the new. The file store's group
directory held only 102 entries, far below what the 600K target needs.

Six OpenCodeReview profiles ran against the PR and none posted a finding, for
infrastructure reasons: two failed with agent errors and three have been
looping on a checkpoint fingerprint mismatch with empty attempt logs. Under the
review policy these are `deferred/skipped-unavailable`: not approvals, not
waivers, and not merge gates.

The hardware gate is still open. The B550 did not come back after the reboot.
The main machine's own LAN moved to a different subnet, so the home network
that holds the B550 and the Strix is unreachable from here, and the B550's
ZeroTier node appeared three times as a relay peer and never carried traffic.
A persistent watcher with both lanes is running and will capture the host's
uptime, its boot window, the previous boot's kernel errors, the Optane mount,
the SMART state, and the GPU state on the first successful login. That capture
is what will answer what happened in the previous session's IO errors.

Until the host answers, the following remain unrun and unclaimed: the CUDA
sm86 build, the SM86 identity gate, the matched NLL control, the forced cold
reads, the 600K and 800K scale gates, and any measurement of the cold tier's
benefit. Full evidence is in
[phase A evidence](../evidence/kv-coordinator-phase-a.json) and
[B550 reachability evidence](../evidence/b550-reachability-2026-10-20.json).

### Cold KV tier corrections, engine-host restore, and the B550 acceptance harness, 2026-10-20

The merged disaggregated KV tier had four defects that no host test could see,
because the hooks had never run against a model. A parent audit of the merged
code found all four, and an independent read-only worker confirmed the two
serving-boundary ones from its own trace of the same files.

The commit boundary addressed only the stage's first QSA ordinal, so a layer
split served one layer's cold tier and left the rest untouched. The session
opened exactly one file store, whose identity was layer 0, and then created a
coordinator for every layer that asked for one, so a non-primary layer's
publish was refused by the store's own identity check. The selection matrix
was one buffer shared by every layer, so each layer's top-k overwrote the
previous layer's selection, and the resolve hook read one row of a multi-row
window's selection. The store's path was used as a file prefix, which put the
per-layer files beside the tier directory instead of inside it, outside the
mode-0700 directory the operations procedure requires.

The corrections are: one fixed-layout file per QSA layer inside the tier
directory, a per-layer selection matrix indexed by layer and window row, a
commit boundary that covers every QSA ordinal the session owns, and a resolve
that reads every row of the window's selection. The layer-split and batch
modes are refused explicitly, because the coordinator's key must carry a stage
and a slot, and the singleton session has neither. The session's identity is a
random per-process value, so two engines cannot alias each other's object
keys in one store.

The largest finding was that the tier's own bytes never reached the engine.
The engine's attention reads the pinned host copy through `kv_stream_resolve`,
inside the captured graph, and the coordinator's L1 was a parallel copy that
nothing consumed: the tier was write-only. The resolve hook now scatters each
ready cold group back into the engine's exact per-run host layout, in the
same run order the append used, and counts the restores as
`engine_host_restores`. That counter is the difference between a tier that
publishes bytes and a tier the attention actually reads, and the B550 harness
now refuses a cold arm that reports zero restores.

Two more corrections came from the workers. The shared store's quota was
per-store accounting with a hard refusal, which is not a pool; it is now a
pool-wide admission with bounded LRU eviction across every layer store, one
immutable object per key, and a counter for the evictions the admission
caused, which is the Master-side role the architecture assigns to it. The
asynchronous slice is now a real implementation rather than declarations: one
serialized worker owns the store I/O, a read owns its L1 slot until its
completion is consumed, a put owns an immutable snapshot of the group rather
than the evictable slot, and a canceled operation never installs bytes.

A bounded acceptance harness is now in the repository at
`scripts/b550_acceptance.py`. It verifies the host, the two RTX 3090 Ti cards,
and the designated 750 GB device by live model and serial, builds the CUDA
engine for sm_86, runs the identity gate, runs the matched cold control with
the tier off and on, and compares prompt tokens, output tokens, argmax values,
and mean NLL. It fails closed: a cold arm without real counters, without
nonzero cold reads, without nonzero L1 evictions, without a complete
graph-split window, or without an engine host restore is a failed receipt, and
the receipt is written either way.

B550 was unreachable for the whole session. The main machine's LAN moved to
192.168.12.0/24, so the home network is unreachable, and the host's ZeroTier
node was absent from the peer table. One wake-on-LAN packet was sent to the
known NIC address and a bounded watcher polled both lanes without a login. The
repository's own watcher had a defect that made it exit before its first
probe: it stamped its log lines with GNU `date -Is`, which macOS rejects, and
it now uses a portable format.

What remains unclaimed is unchanged and now larger. The CUDA sm86 build, the
identity gate, the matched NLL control, the forced cold reads, the 600K and
800K gates, and any measurement of the cold tier's benefit are all unrun. The
engine's pinned host allocation is not reduced by this work: the tier's
restore path repopulates the copy the attention reads, and evicting a group
from the tier's L1 does not yet free the engine's pinned host bytes. The
Optane-class naming of the 750 GB device is also unverified: the recorded
identity is `HPE OEM Intel ET000750KWJTF`, and no live SMART read in this
session confirmed whether the device is 3D XPoint. Full commands and
non-claims are in
[implementation evidence](../evidence/kv-b550-implementation-2026-10-20.json).

### CodeRabbit review repairs for the B550 cold tier, 2026-10-20

CodeRabbit reviewed PR #12 at `8a30e3d2` and posted nine actionable
findings. All nine were repaired together at `7db98a56`.

The critical finding was a compile defect: the per-process session identity
constructed `std::random_device` temporaries instead of calling the device, so
`generate.cpp` could not compile. The expression now calls one device twice and
reserves zero. The review also found that the commit boundary copied the
per-layer selection matrix with `last_t_` as its stride while the device layout
uses `max_t_`; `cudaMemcpy2D` now copies each layer's active rows with the
correct source and destination strides. Cold restoration stops at
`geometry.blocks`, so an unaligned final group cannot restore 32 blocks into a
shorter pinned allocation.

The asynchronous operations now reserve distinct L1 slots for distinct batch
groups, release a reservation on failure or cancellation, preserve an explicit
read completion until it is waited on (or recognize a flush-installed group as
ready), and flush a publication before the host boundary reports success. The
B550 harness asks `lsblk` for `TYPE` and parses the `sha256sum` path marker;
both defects had been hidden by hand-built unit-test JSON and single-space hash
fixtures. The durable identity receipt now states the device model and serial
in the same order as the recorded receipt and code.

Validation at `7db98a56`: `just quality` passed, all eight KV contract suites
passed, all thirteen harness unit tests passed, Ruff format and lint passed,
and every touched host KV translation unit compiled with warnings enabled. No
CUDA backend or model ran. The separate one-hour async worker timed out with a
hanging partial implementation and was not integrated. Full evidence is in
[review repair evidence](../evidence/kv-b550-review-repairs-2026-10-20.json).

### B550 and Strix identity rediscovery, 2026-10-20

The fixed-IP rule is now operational rather than aspirational. A read-only
network worker rediscovered both hosts from current ARP/NDP, router DNS, SSH
banners, and exact host-key fingerprints; it rejected alternate overlay
addresses whose keys did not match. Parent logins then succeeded over both Mac
links, Wi-Fi `en0` and USB 2.5GbE `en13`, and verified B550 machine-id
`27e232eefb5743a48455b58e0fb997a0` and Strix machine-id
`b71b3a116ec74b7a8797f38a0af8168a`. Both targets currently route through their
wired interfaces; their Wi-Fi interfaces are down. The current IPv4 answers are
observations in the receipt, never identities for a later run. Full evidence is
in [network rediscovery](../evidence/b550-strix-network-rediscovery-2026-10-20.json).

The B550 acceptance harness also stopped carrying historical addresses. Its
`--address` is now required and documented as live-discovered, ZeroTier is
optional, lane probes that answer on another lane are evidence rather than an
automatic aggregate failure, and remote arguments are shell-quoted so CMake
values with spaces cannot be split. The Optane check now requires the requested
mount endpoint rather than accepting the root filesystem that `findmnt -T`
falls back to when the tier is unmounted. A local pinned llama.cpp checkout can
be verified and supplied to avoid a redundant fetch. These repairs, plus the
missing `bench/gdn_chunk_bench.cpp` source restored from the already-fetched
commit that introduced it, made current main configurable on B550.

Live re-identification found the designated 750 GB device at `/dev/nvme0n1`
this boot, not the prior `/dev/nvme1n1`. SMART passed with 0% used and zero
media/data-integrity errors, the exFAT survey was clean, and the data partition
was mounted at `/mnt/optane` with `noatime` and `errors=continue`. At merged
revision `f286891c`, B550 configured and built the sm_86 engine, `strata-device`
passed its selftest and enumerated both RTX 3090 Ti cards, and the new
confidence test passed in the same backend tree. The aggregate build receipt
still fails closed because two unrelated `rust-indexer` Python processes hold
1,446 MiB and 1,400 MiB CUDA contexts; they were not signalled or restarted.
Therefore no model, NLL identity, cold-read, 600K, or 800K gate ran. Full
commands and the deliberate failure are in
[sm86 build evidence](../evidence/b550-sm86-build-2026-10-20.json).

### DeepInfer portable scheduling intake, 2026-10-20

The fetch-only DeepInfer clone is pinned at
`774ce244b87cc0eb8d4b94ab9f5de2ab22049f01`, with its push URL disabled and no
submodules initialized. The portable mechanisms are confidence-scheduled
variable-length MTP, one-step CPU/GPU overlap, incremental token/metadata
assembly, launch-phase sync guards, budgeted prefill/decode scheduling, and
copy-on-write state. DeepEP/RDMA buffers, SM100/Hopper kernels, Ascend kernels,
cluster load balancing, and the model-specific Engram tables are not Strata
ports for the current Qwen path. The complete ranked map and non-claims are in
[DeepInfer audit evidence](../evidence/deepinfer-portable-optimizations-2026-10-20.json).

The first safe slice is implemented at merge `f286891c`:
`plan_confidence_varlen` is a host-only policy that gives every slot its golden
row, ranks cumulative conditional-confidence prefixes under a global row
budget, honors per-slot maxima and zero-confidence cutoffs, preserves stable
slot/position ties, and emits contiguous row counts and offsets. It has no CLI,
session, drafter, verifier, or GPU-kernel caller. The focused test passed in the
parent macOS build and the B550 sm_86 tree, and `just quality` passed after
integration. This establishes a planning contract only; it is not exercised
runtime MTP and makes no acceptance or performance claim. Full evidence is in
[confidence varlen evidence](../evidence/deepinfer-confidence-varlen-2026-10-20.json).

### Optane cold-KV control on B550, and the indexing move to Strix, 2026-10-20

The cold tier has now run against a model. The blocker before this session was
not the tier: it was that the S-indexer's Jina MXFP4 embedding service held
both of B550's RTX 3090 Ti cards, and the acceptance harness refuses to measure
a model on a contended card. The service moved to the Strix laptop's RTX 5070
instead, which freed B550's GPUs and made the hardware gate possible.

The migration is a straight move of the same service, not a reimplementation.
Strix already had the byte-identical model weights and server source, and a
previously validated SM120 Python environment. The new systemd unit
`/etc/systemd/system/sindexer-embed-gpu.service` runs the same
`cuda_embed_server:app` on Strix's loopback port 1236, and the local consumer
endpoint `127.0.0.1:1236` is unchanged. The two B550 units
`sindexer-embed-gpu@0.service` and `sindexer-embed-gpu@1.service` are disabled
and stopped, and the now-dead nginx balancer on B550's port 1238 is retired.
B550's unrelated CPU embedding service was left alone. The measured embedding
parity is a cosine similarity of 0.999916 over 1,536 dimensions.

The purpose of the move is not indexing speed. Indexing speed is not a problem
at this concurrency and is not an optimization target: the service answers a
small number of embedding requests for the code index, and a single request is
about 32 ms on Strix against about 86 ms on B550's balancer, with neither a
bottleneck. A single-concurrency comparison of the two hosts is expected to be
slower on the split arrangement, because the pieces now live in different
places for the use case. The move exists to free B550's two GPUs for model
work, and the use case it serves is many agents accessing one served model with
a mix of cache hits and cache misses that the KV tier can be optimized against.

The Strix unit was not proven to survive a reboot of that host, and no indexer
throughput was measured. The full receipt is
[the indexing migration evidence](../evidence/indexing-migration-to-strix-2026-10-20.json).

Getting there needed the identity rule to be repaired first. The host's
addresses are not stable, and macOS's resolver could not resolve the
router-served `.lan` names at all, even though the router's DNS server answered
them. The SSH aliases now resolve through the live gateway at connection time
and keep their host-key checks, and the acceptance harness compares the
address the alias actually reaches rather than the string it is configured
with. A fixed LAN address is never an identity.

The matched cold control passed on the hardware. The same engine, the same
model, the same 8,192-token real-source prompt, the same fixed seed, and the
same Optane device, with the tier off and then on, produced the same 16 output
token ids, the same 8,191 scored positions, a mean NLL delta of exactly 0.0 and
a maximum absolute log-probability delta of exactly 0.0. The cold arm's
counters are the proof that the tier was in the serving path: 24,660
graph-split windows with 24,660 selection, readiness and resolve phases and
zero split violations, 794,873 engine host restores, 756,560 L2 reads covering
102,262,702,080 bytes, 756,560 L1 evictions, and zero read failures and zero
checksum errors.

The result is not a speed claim, and the numbers point the other way. The
prompt read took 1,086,512.9 ms with the tier against 73,222.8 ms without it,
about 14.8x slower, and the decode took 7,049.2 ms against 243.3 ms, about 29x
slower. The cause is visible in the counters: with 8 L1 groups per layer and 768
published groups, 756,560 of 794,873 group reads missed the cache and came from
the device, and every one of them waited for the readiness phase. The tier
traded a device read for host memory on every selection. The engine's pinned
host allocation is still not reduced, because the restore path repopulates the
copy the attention reads. The 600K and 800K scale gates did not run, and the
8,192-token prompt is far shorter than the 262,144-cell context, so the tier's
behaviour at a long context is not covered.

The gate also found a real defect, which is the kind only a hardware run
exposes. The coordinator published each group with an FNV-1a checksum while the
file store verified with its own CRC-32, so every group read back from a store
was refused with a checksum mismatch: the cold read could never succeed. The
tiers now share one checksum function, and the file-store test pins that the
file store, the shared store and the coordinator agree.

Two harness defects were repaired along the way, both found by running it. A
512-token prompt took the batched prefill path, which neither writes the
teacher-forced log-probabilities the control compares nor runs the tier's
hooks, so the harness now owns `--short-read` and a longer real-source prompt
keeps the measurement on the verify-window path. And exFAT cannot express a
0700 directory: the mode is synthesized from the mount's `dmask`, so the gate
now checks the achievable property, that other users cannot write the tier,
instead of a mode the filesystem cannot hold.

The sm86 identity gate is still open. With the sm86 performance stack on and
off, the teacher-forced log-probabilities are bit-identical over 511 scored
positions, but one generated token differs at position 11, because the two arms
take different expert-arithmetic paths. That is a separate claim from the cold
control, and it did not pass. The full receipt, including the counters and the
non-claims, is [the cold-tier evidence](../evidence/b550-optane-cold-kv-2026-10-20.json).

### Closing the LAN exposures found by the indexing move, 2026-10-20

Two exposures turned up while the embedding service moved, and both are now
closed.

The first was a stray read-only SSH forward on the main machine's
`127.0.0.1:12399`, created by an audit worker that could not kill it from its
own sandbox. It is gone.

The second mattered more: B550's deployed Milvus compose file published four
ports (19530, 9091, 9000, 9001) on `0.0.0.0` and on IPv6, and set the
object store's credentials to the image's default `minioadmin`. Any host on
the LAN could reach the vector store and the object store with published
default credentials. Nothing depended on it: the stack had no established
connections, the parent's indexer uses its own local OrbStack Milvus with 40
collections and 1,281,865 rows, and the stack's own data is 19 MB in total.

The compose file now binds all four ports to loopback, moves the standalone
health port to 19091, and takes the object-store credentials from an untracked
`.env` with mode 0600. The three containers were recreated and are healthy, the
volumes are unchanged, and a request to `192.168.1.171:19530` from the main
machine no longer connects. The old file is kept beside it as
`milvus-compose.yml.pre-loopback-20261020`. The parent's own Milvus and its
data were not touched, and no B550 service other than the two retired
embedding units and this stack's containers was stopped. The receipt is
[the exposure-closure evidence](../evidence/b550-lan-exposure-closure-2026-10-20.json).

### Flash-Next prefiller direction corrected, 2026-10-20

The Qwen3.8-27B NVFP4 release and disaggregated-quantization paper are now
canonical templates, not runtime model families. The target is an auxiliary
Qwen3.8-Flash-Next prompt-state model trained against the frozen low-bit
decoder: prompt positions construct GDN, QSA and PLE state with auxiliary
weights, then response positions continue unchanged on the deployed decoder.
The first host-only planner selects 684 dense/shared state tensors and a
per-layer hot-expert set, estimates MXFP4 bytes from deployed metadata, binds
inputs by hash, and refuses the 27B checkpoint as a decoder.

Focused planner tests and lint passed. Against read-only metadata from the
real B550 split pack, the 64-expert profile-rank plan is 9.238 GiB MXFP4:
1.767 GiB dense plus 7.471 GiB routed experts. Its coverage is null because
the shipped profile records ranking only. No trace was captured, no model or
trainer ran, and no runtime or quality effect is claimed. Full evidence is in
[prefiller planning](../evidence/flash-next-prefiller-plan-2026-10-20.json).

### README reference split, 2026-10-20

The English README is now a compact 124-line product entry page. Its long dated
status matrix remains in this architecture authority under `Project status and
governance`, and a new `docs/README.md` index groups the existing specialized
documents by start-up, serving, hardware, memory/KV, quantization and research
use. This does not create a second roadmap or status authority: README routes to
the architecture matrix, while the index only routes to operational detail.

The repository now checks that the README stays at or below 140 lines, its
status table remains compact, every nested documentation page is represented in
the index exactly once, and local targets plus Markdown heading anchors in the
README and index resolve. Each localized README received an index route without
rewriting its translated body. Full commands and results
are in [README split evidence](../evidence/readme-reference-split-2026-10-20.json).

### Full-model runtime baseline for pruning, 2026-10-20

The full calibrated Flash-Next decoder ran a real-source 13.96K-token agent-like
sweep on B550 with four concurrent clients serialized by the split-30 FIFO.
Unique cold prompts read at a median 3,355.9 tok/s; a held 13,943-token prefix
reduced the median fresh read from 4,159.5 ms to 192 ms. Decode aggregate
expert-cache hits were 99.9211%, leaving 402 misses whose stall time was not
attributed separately. The sweep therefore cannot identify decode's bottleneck;
pruning must prove footprint, cold-agent, startup, concurrency, miss-latency, or
quality-adjusted value.

A separate single-GPU serve trace captured all 48 layers with 25 verify-window
records per layer. In that decode-only activation trace, 64 retained experts per
layer covered 92.08%, 96 covered 98.27%, and 128 covered 99.68%. The planner now
distinguishes routed-activation coverage from router-weight coverage and records
per-layer trace counts.

The current vendor Coder revision then ran as a separate hashed scratch
artifact with a remapped current profile. It was 9.7% faster on cold prompt
reads and loaded an 8.81 GiB smaller expert arena, but was 13.6% slower on the
primed concurrent-4 shared-prefix burst. No literal batched prompt-prefill
routing capture existed at that point. Full evidence and non-claims are in [runtime statistics](../evidence/flash-next-agent-runtime-stats-2026-10-20.json)
and [Coder statistics](../evidence/coder-current-runtime-stats-2026-10-20.json);
the two-lane plan is [pruning](PRUNING.md).

### Forced-window prompt routing diagnostic, 2026-10-20

A fresh single-request serve run forced a 14,020-token real-source chat prompt
through verify windows with `--short-read 16384` and `--dump-routing`. The
trace has exactly 14,020 records per layer, all 48 layers, top-10 routing, and
zero weight payloads interpreted as unit activations. It touched 23,813 of
24,576 layer/expert pairs; 64 experts per layer covered only 55.61% of prompt
activations and 256 covered 92.31%. The exact top-64 mask selected from the
earlier decode trace covered only 14.80% when applied to this prompt.

A direct one-shot negative control then ran 13,963 prompt tokens through the
normal batched path. Its routing file contained only the 48 final-generation
window records, proving that the existing host callback does not observe
batched prompt positions. The forced-window result is therefore a prompt
activation diagnostic, not literal `Prefill::run` coverage and not a timing
claim. Full evidence and the compressed raw trace are in
[prompt routing](../evidence/flash-next-prompt-routing-2026-10-20.json).

### Prefiller physical expert IDs made explicit, 2026-10-21

The host-only prefiller planner now separates physical pack slots from the
512-expert source universe. Native layouts may declare 256, 288, 384, or 512
physical experts per layer. Pruned packs require a
`strata-expert-id-map-v1` JSON sidecar with one fully validated per-layer
physical-to-source row; omitting the sidecar is valid only for 512 slots, where
the mapping is exactly identity. Profile IDs are treated as physical IDs and
translated through that map. Trace IDs declare either the physical domain or
the 512-wide source domain; source-domain evidence may contain pruned experts,
which cannot be selected but remain in the coverage denominator.

Plans keep source IDs in `selected_ids` and add parallel
`selected_physical_ids` and physical fill lists. The manifest binds both the
sidecar file and canonical mapping contents by SHA-256, and its size accounting
separates selected physical experts, the complete physical pack, and the full
source universe. Focused tests cover all supported counts, sidecar corruption,
missing-map failure, profile translation, both trace domains, and size
accounting. This remains metadata-only: no pruned model payload was built or
opened, no routing trace from a real pruned runtime existed in this checkout,
and no trainer, runtime, quality, or speed effect is claimed.

### Batched-prefill STRP trace intake, 2026-10-21

The planner now auto-detects the legacy one-position routing format and the new
batched-prefill STRP v1 wire format. STRP requires the 40-byte little-endian
header with magic `0x50525453`, version 1, prefill phase 1, no flags, 48
layers, top-k 10, 24-byte record headers, and zero reserved fields. Each
24-byte record carries layer, k, starting position, token count, and a reserved
field; token-major IDs and true float32 weights follow. The reader validates
geometry, positions, counts, payload lengths, finite nonnegative weights,
per-position expert uniqueness, all 48 layers, equal per-layer position counts,
and absence of overlap within each layer. Legacy and STRP files cannot be mixed
in one invocation.

Every STRP chunk is expanded to its individual routed positions before exact
rational scoring. Consequently `trace_records` and
`trace_records_per_layer` count positions rather than serialized chunks, and
the manifest records the detected format. The tests use synthetic binary
fixtures; this checkout still contains no real batched-prefill STRP capture,
model run, trainer, runtime integration, or measured routing result.

### Repaired STRP v2 request namespaces, 2026-10-21

Batched-prefill STRP intake moved from the transient v1 layout to the repaired
v2 contract. The header remains 40 bytes, but version is 2 and
`record_header_bytes` is 32. Each record adds a nonzero little-endian
`uint64 request_id` after the reserved field; token-major expert IDs and true
float32 router weights follow. Request ID zero is reserved and rejected.

Position overlap is grouped by `(request_id, layer)`: two requests may route
the same positions, but overlapping ranges for one request and layer are
rejected. Each request must cover all 48 layers, while aggregate per-layer
position counts remain the manifest's `trace_records` semantics. Synthetic
tests cover two requests sharing positions, reserved and partial request IDs,
and same-request overlap rejection. No real STRP file was present; no model,
trainer, runtime integration, or routing-quality result is claimed.

### Literal STRP v2 runtime acceptance, 2026-10-21

The preceding v1 and v2 intake entries describe intermediate synthetic states
and are superseded by the final contract and runtime files. Request ID 0 is
valid and means a one-shot capture; only serve capture ordinals start at 1.

The patched SM86 engine and exact base control were rebuilt on B550 from
revision 82dd8231 with the combined routing patch. CUDA builds passed
`routing_trace_test`, `strata_prefill`, and `strata`; the acceptance build used
the host-toolchain workaround `-L/usr/lib/gcc/x86_64-linux-gnu/15` because
nvcc otherwise placed GCC 13's older libstdc++ ahead of GCC 15. The ROCm
container compiled the same three targets for gfx1100 and its routing test
passed, but no AMD GPU model run is claimed. Combined-diff review then closed
two runtime-boundary issues before final rebuild: `VRAM` is refused while
routing capture is active, and HIP refuses `--kv-tier` because its verify
commit/resolve hooks are intentionally excluded.

A real one-shot CUDA capture recorded 13,963 literal `Prefill::run` positions
per layer, 96 chunk records, 670,224 routed layer-positions, request ID 0, and
true router weights. The final planner reproduced coverage of 44.4605%,
60.8184%, 71.1568%, 78.4784%, 88.2075%, and 94.0132% at 32, 64, 96, 128,
192, and 256 retained experts per layer. A two-request serve capture assigned
request IDs 1 and 2 and recorded 14,009 positions per layer for each request;
a split-30 capture recorded one request while its log placed layers 0-29 on
CUDA0 and 30-47 on CUDA1. All three traces had zero invalid IDs, non-finite
weights, or nonpositive weights.

With the capture flag absent, patched and exact-base runs produced the same
output tokens and identical window-hash and final-residual SHA-256 digests for
this one workload. This exact control does not establish speed, overhead,
model quality, pruning quality, or a trained prefiller. Full machine, GPU,
engine, model, command/log-path, artifact, and hash bindings are in
[runtime acceptance](../evidence/prefill-routing-v2-runtime-2026-10-21.json);
the durable compressed one-shot raw trace is retained beside it.

### Clean-main pre-pruning baseline and model-card contract, 2026-10-21

### Pruning arithmetic and the 4-bit kernel cost, 2026-10-21

The vendor parent example, the Coder artifact, removes 256 of the 512 routed
experts in each of the 48 layers: 12,288 of 24,576 routed experts, exactly 50%,
with the 3.3307 bpw retained experts and a 1.89 bpw effective width over the
original transformer. The n-gram shard is not pruned. The physical-expert
sidecar contract accepts 256, 288, 384, or 512 slots per layer, so 256 of 512
is the most aggressive budget the current pack format carries.

Two low-bit paths on one base were then measured rather than assumed.
Qwen3.8-27B at base revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` was
benchmarked on one B550 RTX 3090 Ti from the same 40 KB source document with
thinking disabled and prefix caching off. The 3.00 bpw GSQ-RCO IQ3_XXS
artifact decoded at 50.06 tok/s against the 4-bit MXFP4A16 artifact's 13.47
tok/s on the 13,9xx-token cold prompt, about 3.7x faster, while MXFP4
prefilled about 7% faster; MXFP4 is 1.79x larger on disk and needs 20.8 GiB of
VRAM against 10.9 GiB.

That pair is not a controlled comparison and the architecture does not treat it
as one. The arms differ in allocation policy (one uniform scheme on every
Linear against RCO's per-tensor choice from a twelve-type pool), in target
precision, in file size, in serving engine, and in weight container, so the
decode gap cannot be assigned to any of them and in particular does not
compare calibration recipes. The earlier framing of the pair as a
calibration comparison was wrong and is retracted in the receipt.

The decision that matters for a pruned Flash-Next artifact is a controlled
one: the same base, the same target precision class, the same engine, and the
same weight container, with only the per-tensor allocation changed. That
comparison is still open. An MXFP4 expert path still needs a converter and a
Flash-Next MXFP4 expert kernel, and Flash-Next decode speed under either
format is unmeasured.

The comparison mixes the calibration recipe with the serving stack and uses a
4-bit arm against a 3-bit arm on Qwen3.8-27B, not Flash-Next. It measured no
quality, and no pruned, healed, or custom-quantized Flash-Next artifact exists
yet. Full artifact hashes, commands, and boundaries are in
[quantization comparison evidence](../evidence/qwen27b-mxfp4-vs-imatrix-cuda-2026-10-21.json);
the pruning arithmetic and the model-card contract are in
[pruning](PRUNING.md) and [model cards](MODEL_CARDS.md).

The full calibrated decoder remains a well-running pre-pruning control. A clean
Git-bundle checkout of merged `main` at `66067e30` built CUDA engine SHA-256
`51b5ab09ffc75044532ff4bee83a555ac8ff10b02f98fc7b3dc3a8c34a3e7f73` and passed
`routing_trace_test`. The split-30 server then ran the real 40 KB source
workload with no routing capture and no KV tier. After first-request warm-up,
four unique-cold requests read 13,983 prompt tokens each at a median 3,491.6
tok/s and decoded at 140.2 tok/s. Three shared-prefix hits reused 13,943 tokens
and read 47 new tokens each in about 216 ms, decoding at a median 153.7 tok/s.
The first post-load request is retained separately because low free VRAM and
verify-window capture warm-up made it unrepresentative.

`docs/MODEL_CARDS.md` now defines the private artifact structure and all
promotion gates for a future pruned/quantized release. The template is not an
artifact claim: no heal, custom quantization, quality gate, or trained
prefiller has run. Full machine, model, source, workload, and raw-evidence
hashes are in [current-main runtime evidence](../evidence/flash-next-current-main-runtime-2026-10-21.json);
raw request rows are retained in the [durable sweep](../evidence/flash-next-current-main-runtime-sweep-2026-10-21.json).

### DeepSeek-V4.1 RCO preflight and budget planner, 2026-10-22

The first local DeepSeek RCO support is deliberately metadata-first. Stock RCO
9a1e09c cannot load `deepseek_v41`: Transformers has no merged mapping, the
expert counts live in a nested `text_config`, the checkpoint names experts
`layers.N.ffn.experts.E.w1/w2/w3`, and the routed payloads are packed FP4 plus
F8_E8M0 scales. A pinned read-only copy of the closed, unmerged Transformers
PR #48721 head `62d7ebd7` now supplies the model semantics for a local adapter:
it exposes `num_local_experts`, returns `(logits, weights, indices)` from the
router, uses fused expert tensors, and adds an unscaled `shared_experts` output.

`tools/deepseek_rco_plan.py` classifies all 96,085 names in the pinned 1017
index against the checked-in manifest and derives exact budgets with no default
50% target. The primary comparator to the Qwen own-Coder mask is slot fraction:
Qwen retains 288/512, so DeepSeek retains 216/384 and removes 168 experts per
backbone layer (43.75%). The sensitivity lanes are 172/173 retained experts from
Qwen's 288/10 retained-per-active ratio and 160 retained experts when removing
the same 224 slots per layer as Qwen. Matching the Qwen artifact's 32,204,390,400
routed-expert bytes would leave only 42 DeepSeek experts per layer; that is an
observational capacity lane, not a quality recommendation. The three DSpark
stages stay intact initially because drafter acceptance is a separate gate.

The planner uses the pinned shard-header scale shapes rather than assuming
32x32-block scales: each routed expert occupies 18,800,640 bytes. The 216-expert
backbone lane therefore retains 162,437,529,600 routed-expert bytes, and the
preserved DSpark stages add 7,219,445,760 bytes.

`tools/deepseek_rco_adapter.py` resolves nested V4.1 configuration counts and
wraps the pinned model's MoE block while preserving `image_mask`, the router
tuple, fused expert dispatch, and the additive shared expert. A tiny CPU model
proved an all-ones survival mask bit-exactly preserves baseline logits, a zero
mask leaves only the shared-expert path, and wrapper restoration returns the
original forward. This is not an end-to-end stock-RCO run and makes no claim
about the released 510GB checkpoint.

The DeepSeek geometry contract also corrected its expert-stack count. The
pinned index has 40 backbone layers and three `mtp.*` DSpark stages, each with
128 routed experts plus one shared expert: 15,787 stacks, not the prior 16,939
that double-counted the DSpark tail and omitted its shared stacks. The Qwen
text-only materializer likewise now clears inherited MTP configuration when it
omits MTP tensors. Full evidence, upstream pins, commands, and non-claims are in
[DeepSeek RCO preflight](../evidence/deepseek-v41-rco-preflight-2026-10-22.json).

### RCO review hardening, 2026-10-22

PR review repaired the contracts around the first DeepSeek preflight and the
stacked Qwen own-Coder tools without expanding their runtime claims. The
DeepSeek planner now rounds signed exact ratios half-away-from-zero and reports
per-layer and 40-layer routed-expert byte totals under distinct names. DSpark's
per-token total includes its three routed experts plus its shared expert. The
Qwen token builder rejects non-positive limits and makes tokenizer remote code
an explicit opt-in. The own-Coder planner validates the declared source expert
count and binds generated commands to the actual mask destinations; the
materializer validates tokenizer files before dry-run or shard streaming,
rejects unexpected source expert dimensions, and its round-trip test now checks
non-identity, layer-varying source rows. The trace control's seed-and-trace
metric no longer counts trace-scored fills as seed support. Follow-up review
hardening added observed-type diagnostics to token export, fixed-position
substitution for the calibration-control quantization command, survival-mask
finite/range checks, and router-index tensor, dtype, shape, and bounds checks
before expert lookup.

A read-only trace of pinned stock RCO also fixed the next integration boundary:
stock `search.prune.optimize` must use the DeepSeek adapter's `install_wrappers`
through a process-local replacement, is CUDA-only because it allocates search
state directly on `cuda:0`, and its hard-mask evaluation still assumes a
softmax router rather than V4.1's `sqrtsoftplus` scores and correction biases.
No stock integration search has passed yet.

Parent acceptance ran all 78 modified-area system tests, the 20 pinned
Torch/Transformers adapter tests, all seven Torch/safetensors materializer
tests, both DeepSeek C++ contract builds and test binaries, Ruff, format,
whitespace, and `just quality` (20/20). These checks do not run stock RCO on
the released model or establish pruning quality. Full commands and boundaries
are in
[RCO review-repair evidence](../evidence/deepseek-v41-rco-review-repairs-2026-10-22.json).

### Header verifier provenance and adapter guards, 2026-10-23

The header-only DeepSeek verifier is now tracked at
`tools/verify_deepseek_v41_headers.py`. A B550 rerun used script SHA-256
`d6c932b64befa61d402574881d9444ecff8255b7d4f0e2a766494ef1f7c2115c`, read only
each 8-byte prefix and JSON header, and matched every verification field in the
original 48-shard receipt. The receipt now also states that each file contains
an 8-byte little-endian header-length prefix before JSON and data; that prefix,
not unexplained padding, accounts for the additional 384 bytes across 48
shards. The adapter likewise now rejects an empty or malformed parameter
iterator during device resolution and rejects a router whose forward signature
cannot be inspected. This still does not read tensor payloads, execute the
checkpoint, or claim loader compatibility.
The same round also validates every reference-cache dtype, shape, finite value,
loss-mask range, and exact batch shape before installing any wrapper, and the
Coder planner rejects own/parent mask destinations that collide with each other
or would overwrite either input document before either output is written.
Older OpenCodeReview threads were repaired in the same pass: the DeepSeek
geometry comment now separates the 40 backbone layers from the three DSpark
stages, tokenizer output must be a mapping with array-like `input_ids`, and
Coder byte budgets use exact rational arithmetic before decimal renderings.

### Own-Coder calibrated quantization, 2026-10-23

The completed 256×2048 own-data iMatrix fed a real six-shard llama.cpp
quantization on B550. The first planner command exposed a methodology bug:
with global type `COPY`, this llama.cpp build ignores manual tensor overrides.
The repaired path uses a quantized `IQ3_S` default plus a complete anchored
1,224-row recipe, restoring every non-target tensor to BF16/F32 while
selecting 96 gate/up expert tensors as `IQ3_S`, 48 down-expert tensors as
`IQ4_NL`, and the 95.37-GiB PLE table as `IQ4_NL`. `--keep-split` preserves
the six-shard Strata input layout.

The corrected dry run projected and the real run produced exactly
67,635.47 MiB at 4.57 BPW, or 70,931,955,648 bytes. All 1,224 output tensor
types matched the recipe, the six SHA-256 hashes are recorded, and both GPUs
were idle after the 32m13s CPU run. This is a calibrated GGUF artifact, not
GSQ or RCO optimization, and no pack, quality, or runtime claim follows. Full
methodology, hashes, checks, and boundaries are in
[own-Coder calibrated quantization evidence](../evidence/qwen-own-coder-calibrated-quantization-2026-10-23.json).

### DeepSeek stock-RCO tiny integration, 2026-10-22

The adapter then crossed the first real stock-RCO execution boundary on B550
GPU1. With stock RCO pinned at `9a1e09c` and Transformers pinned at
`62d7ebd7`, an in-memory one-layer, two-expert, top-1 V4.1 model supplied the
only test substitutions: model, tokenizer, and one eight-token calibration
tensor. Stock RCO resolved `(1,2,1)`, built the reference cache, replaced its
process-local wrapper installer with the DeepSeek adapter, passed its gradient
sanity check (`4/4` nonzero gradients), completed one Gumbel-STE step, and
wrote a boolean `(1,2)` mask pruning exactly one expert. The wrapper was
restored afterward.

This advances only the structural integration. Stock final hard-mask
evaluation still uses its softmax-router assumption rather than V4.1's
`sqrtsoftplus` scores and correction biases, so its KL is not yet a
deployment-faithful DeepSeek evaluation.

A follow-up at `80c8932d` added an adapter-faithful
`evaluate_with_mask`: it converts RCO's prune mask to survival semantics, zeros
pruned routing weights without renormalizing survivors, keeps stock next-token
and token-mask normalization, and restores wrappers. The B550 rerun left stock
reference construction and optimization intact, replaced only wrapper
installation and final evaluation process-locally, and reported KL
`0.000207462` while producing the same one-expert mask. No released checkpoint
was opened and no quality or runtime claim follows. Full machine, pins,
substitutions, artifacts, hashes, and non-claims are in
[stock-RCO tiny integration evidence](../evidence/deepseek-v41-rco-stock-tiny-2026-10-22.json).

### DeepSeek RCO materialization planning, 2026-10-22

`tools/deepseek_rco_materialization_plan.py` now turns a strict
`strata-deepseek-rco-mask-v1` selection and the two checkpoint metadata files
into a complete metadata-only action plan. It accepts explicit files rather
than a checkpoint directory, validates the pinned 96,085-tensor index and 48
shard names, preserves MTP/DSpark, expands every pruned expert to its six
routed tensors, and marks the 120 backbone router tensors as axis-zero row
slices rather than pass-through copies. Target headers, offsets, and file
sizes remain explicitly `requires_streaming_header`.

For the primary 216-of-384 lane against the actual pinned B550
`config.json` and `model.safetensors.index.json`, the planner enumerates
40,320 omitted routed tensors, 55,645 copies, and 120 router slices for
55,765 target tensors. Its routed arithmetic remains 162,437,529,600 retained
backbone bytes, 126,340,300,800 omitted backbone bytes, and 7,219,445,760
preserved MTP bytes. The synthetic full-inventory suite, dependency proof,
Ruff, and `just quality` pass; no shard was opened. Full hashes and non-claims
are in
[materialization planning evidence](../evidence/deepseek-v41-rco-materialization-plan-2026-10-22.json).

### OpenCodeReview hardening, 2026-10-23

OpenCodeReview persisted seven findings against `d02d9008` even though both its
initial and resumed range runs eventually aborted without writing final JSON.
The repairs normalize the two evidence keys, type the command manifest as an
argv list plus shell rendering, build and validate control quantization argv
without positional splicing, thread already-parsed masks through the manifest,
derive Qwen layer counts from the shared constant, and make empty quantization
tokens explicitly mean a pruned expert in both allocation parsers. The aborted
reviewer state is recorded as unavailable-for-completion, not as an approval.
Full session IDs, worker receipts, commands, and limits are in
[RCO review-repair evidence](../evidence/deepseek-v41-rco-review-repairs-2026-10-22.json).

A follow-up header-only pass then opened each of the 48 pinned safetensors
files, read its 8-byte prefix and JSON header, and refused to read any tensor
payload. All 96,085 names matched the index, every offset interval was exact
and non-overlapping, every routed dtype/shape matched the pinned contract, and
the 48 file sizes sum to the declared 510,286,023,000 data bytes. The 94,464
routed tensors comprise exactly 31,488 each of `I8 [2304,2560]` and
`F8_E8M0 [2304,160]`, plus 15,744 each of `I8 [5120,1152]` and
`F8_E8M0 [5120,72]`. This verifies the source header geometry but still does
not execute or materialize the model. Full shard rows and failures are in
[header verification evidence](../evidence/deepseek-v41-rco-header-verification-2026-10-23.json).

### PR review follow-up, 2026-10-23

The second PR review round hardened evidence provenance and test semantics
without expanding runtime scope. Machine identity in the stock-tiny receipt is
now a SHA-256 digest, header evidence names its verifier script hash and the
role of its source revision, and its filename matches its UTC timestamp. The
Qwen materializer accounts every copied tensor in one explicit branch, token
export errors report both observed type and value repr, and loss-mask tests now
use a nonzero prune mask so the source column, token normalization, and scored
column are individually observable. The DeepSeek adapter rejects empty, ragged,
misaligned, or non-tensor reference caches before installing wrappers and uses
each batch's exact reference entry. Metadata-only planning now proves in a
fresh subprocess that it imports neither `torch` nor `safetensors`.

Parent acceptance ran the combined 61-test system suite (30 executed and 31
Torch-dependent adapter tests skipped), the 33-test pinned Torch adapter suite,
the seven-test materializer suite, Ruff, formatting, whitespace, and
`just quality`; all passed. These checks still do not execute or materialize
the released DeepSeek checkpoint and do not establish pruning quality. Full
findings, worker receipts, commands, and non-claims are in the
updated [RCO review-repair evidence](../evidence/deepseek-v41-rco-review-repairs-2026-10-22.json).

### Router-slice payload arithmetic, 2026-10-23

A follow-up integrated the verified header geometry into the planner itself.
Each of the 40 backbone tuples is a BF16 `[384,5120]` gate weight plus two F32
`[384]` biases: 157,409,280 source bytes become 88,542,720 target bytes at 216
retained rows, a 68,866,560-byte delta. The exact 216-lane target tensor payload
is therefore 383,876,855,640 bytes, while new safetensors headers, offsets,
padding, shard boundaries, and final file sizes remain explicitly deferred. This
is payload arithmetic, not proof that a materializer wrote or a loader read those
bytes. The updated receipt is in
[materialization planning evidence](../evidence/deepseek-v41-rco-materialization-plan-2026-10-22.json).

### Own-Coder quantization review repairs, 2026-10-23

CodeRabbit's review of the complete quantization recipe found one command-generation
bug and one recipe-integrity gap: the exact parent-byte ratio was still a
`Fraction`, which made the generated manifest fail JSON encoding, and split-sibling
reading trusted filenames without checking every shard's `split.no`,
`split.count`, and `split.tensors.count` identity. The planner now serializes the
ratio while retaining exact byte arithmetic, and the recipe generator refuses a
mixture of split families or a combined tensor count that disagrees with shard
metadata.

The same repair round makes the malformed DeepSeek reference-cache test execute all
five intended validation branches under the pinned Torch/Transformers environment,
changes the header verifier to report an absent indexed shard as structured failure
output rather than an uncaught traceback, and removes workstation paths from durable
receipts without changing artifact hashes. Host-safe tests, the 36-test Torch
adapter suite, Ruff, whitespace, and `just quality` passed; no optimizer, payload,
pack, model load, quality, or runtime gate ran. Details are in
[own-Coder review-repair evidence](../evidence/qwen-own-coder-review-repairs-2026-10-23.json).

The follow-up live B550 probe found the full 336G, 131-shard `qwen4_exp` source and
the completed quantized artifact, but only GPU0 is available to NVIDIA: GPU1 and its
audio function are intentionally bound to VFIO and owned by the running
`win11-gaming` domain. An attempted Strata CCR restoration therefore failed before
model load because the service expects GPU1 first; the restart loop was stopped and
the VM boundary was preserved. This is a resource-ownership blocker, not evidence
that GPU1 failed. Full commands and non-claims are in
[B550 GPU1 VFIO boundary evidence](../evidence/b550-gpu1-vfio-service-boundary-2026-10-23.json).

A final OpenCodeReview sweep repaired three code findings that CodeRabbit's latest
success did not supersede: the reference-only mixed Coder allocation now refuses to
emit quantization arguments, REAP seed allocations accept any expert projection and
any non-hard-coded budget, and safetensors interval validation reports every gap or
overlap. Historical receipt hashes were also separated into tracked, pinned,
reproduced, and superseded categories. The 98-test host-safe planning suite and the
36-test pinned Torch adapter suite passed; no optimizer or payload was run. Details
are in
[OpenCodeReview repair evidence](../evidence/open-code-review-code-repairs-2026-10-23.json).

### GSQ/RCO upstream and fork topology, 2026-10-23

Both pinned upstream default branches are unchanged: RCO remains at `9a1e09c` and GSQ
at `03fc164`. GSQ has one open external PR reducing Gumbel-backward peak memory and two
unmerged branches for custom reasoning/JSONL calibration and dense Qwen3.5 MLP tensor
sharding; none adds the Flash-Next/Qwen4Exp wrapper or release GGUF exporter. Upstream
issue #9 confirms that the public release pipeline omits candidate generation, byte-cost
serialization, RCO configuration, and mixed GGUF assembly, so the existing vendor
GSQ-RCO GGUF method cannot be reproduced exactly from public main alone.

The private standalone snapshots remain at `RESMP-DEV/RCO` and `RESMP-DEV/GSQ`. True
fork links now also exist at public `RESMP-DEV/RCO-fork` and `RESMP-DEV/GSQ-fork`,
with Actions disabled and all current upstream branches present. Local tool-tree
upstream remotes are fetch-only, while the owned fork remotes are named `resmp`. No
optimizer ran and no upstream patch was applied. Full evidence is in
[GSQ/RCO upstream fork evidence](../evidence/gsq-rco-upstream-forks-2026-10-23.json).

### Reproducible DeepSeek RCO adapter injection, 2026-10-23

`tools/rco_adapter_runner.py` now loads the exact pinned stock RCO tree read-only and,
for DeepSeek V4.1, replaces the four topology-sensitive functions in the in-process
`search.prune` module with the Strata adapter: geometry resolution, wrapper
installation/removal, and hard-mask KL evaluation. It restores the originals and module
state afterward, refuses any revision other than `9a1e09c`, disables bytecode writes,
and records hashes proving the pinned files were unchanged. An explicit `qwen4exp` mode
is a stock pass-through. Dependency-light tests cover injection, forwarding, failure
cleanup, and revision refusal; the full pinned Torch environment covers real import and
restoration. No model or optimizer ran. Full evidence is in
[RCO adapter-runner evidence](../evidence/rco-adapter-runner-2026-10-23.json).

### Quant-aware optimizer boundaries and GPU gate, 2026-10-23

RCO does have a separate quantization-aware search: `rco_search_quant.py` interpolates
pre-quantized WeightStore candidates, optimizes a budget-constrained assignment by
projected Gumbel-softmax, and scores CE/KL. That makes it conceptually closer to the
served low-bit artifact than an iMatrix-only PTQ decision, but it still needs a cached
high-bit reference as the teacher and cannot run usefully until every deployable
candidate, exact byte-cost model, exporter, and resource plan exists. Nominal bit labels
are not sufficient for Strata's mixed GGUF/IQuant layout.

Qwen4Exp already fits stock RCO's pruning wrapper and fused-expert materializer, subject
to a streaming adapter runner. GSQ is the opposite boundary: its name dispatch would
select the wrong Qwen3-MoE wrapper, and a real Qwen4Exp wrapper must cover
`model.language_model` movement, per-expert 3D quantization, PLE/ngram shards,
hyper-connection width, hybrid attention, non-target preservation, and a target output
contract. DeepSeek reuses the token builder, topology adapter, tensor classifier, and
header geometry, but still needs adapter injection, faithful router statistics, a
streaming materializer, calibration identity, and wrappers/exporters.

`tools/optimizer_gate.py` now defines six fail-closed stages for Qwen4Exp and DeepSeek
RCO pruning, RCO quant-aware assignment, and GSQ. Planning always reports
`gpu_allowed=false`; a ready manifest must name every required artifact, SHA-256, and
verification argv, and the gate hashes each file and runs each host verification command
before reporting green. The gate is wired into the common quality suite. It does not
invoke an optimizer and does not claim optimizer quality. Full findings and worker
receipts are in
[quant-aware optimizer boundary evidence](../evidence/quant-aware-optimizer-boundaries-2026-10-23.json).

### Exact W4 candidate and oracle planning, 2026-10-23

`tools/quant_candidate_plan.py` turns a provenance manifest into a blocked measurement
plan for exactly one W4A16 and one W4A4 arm. Each arm requires four-bit weights, the
matching activation label, a hashed local JSON cost artifact, and exact per-tensor byte
rows; nominal 4-bit arithmetic cannot masquerade as deployment cost. The input must
also bind distinct calibration and held-out token streams and a BF16 full-log-prob or
compact top-k reference cache to both splits. The output keeps `gpu_allowed=false` and
defers execution to the optimizer readiness gate. No candidate, oracle, model payload,
benchmark, or GPU ran. Full evidence is in
[quant candidate planner evidence](../evidence/quant-candidate-oracle-planner-2026-10-23.json).

### Consolidated quant-aware fork integration, 2026-10-23

The first implementation tranche is now merged across four RESMP-DEV PRs. Strata gained the exact
W4A16/W4A4/BF16-oracle provenance planner and the reproducible DeepSeek RCO adapter-injection
runner. The owned GSQ fork gained config-first Qwen4Exp dispatch and accelerator/meta placement
with explicit fail-closed quantization boundaries. The owned RCO fork gained a dry-run
per-expert WeightStore planner that requires exact W4 byte-cost coverage. Combined Strata main
passes the common quality gate, and the fork tests pass in their pinned host environments. This
remains infrastructure only: no candidate artifact, reference cache, optimizer run, W4
measurement, CUDA work, or quality/runtime claim was produced. The parent-level PR and validation
inventory is in
[quant-aware fork integration evidence](../evidence/quant-aware-fork-integration-2026-10-23.json).

### RCO measurement readiness, 2026-10-23

A live readiness check refused to start the full Flash-Next quant-aware RCO measurement. B550 GPU0 was
owned by the active Flint pipeline and GPU1 remained assigned to the Windows VM; Strix also had an
active MXFP4 probe. More importantly, GPU availability was not the deciding blocker: the Qwen4Exp
WeightStore candidate generator, W4A4 Flash-Next artifact, and BF16 calibration/held-out oracle caches
are all absent. The only local W4A16 model is the Qwen3.8-27B MXFP4A16 artifact, not a Flash-Next RCO
candidate. The earlier 13.47 tok/s W4A16 and 50.06 tok/s vendor GSQ-RCO numbers remain separate,
non-controlled Qwen3.8-27B runtime measurements and are not promoted to RCO measurement results. No
process was killed and no GPU measurement ran. Full inventory and commands are in
[RCO measurement readiness evidence](../evidence/rco-measurement-readiness-2026-10-23.json).

### W4A16 own-Coder lane: machinery, exact cost, and the remaining resource wall, 2026-10-23

The DeepSeek lane stays parked. This entry records the W4A16 work for the 288-expert
own-Coder Flash-Next model: what is now proven, what the exact deployment cost is, and
which blockers remain before a full run can start.

`tools/quant_candidate_plan.py` now accepts an explicit `candidate_mode` of
`w4a16-only`. A manifest that declares it must carry exactly one W4A16 arm, and the
emitted plan states that a single-arm plan is a deployable artifact lane and not RCO
multi-candidate optimization. The default two-arm W4A16 plus W4A4 contract is unchanged,
and both modes still report `gpu_allowed=false`.

`tools/calibration_npy.py` converts the recorded raw int32 token streams into the exact
`256x2048` and `64x2048` int32 matrices the W4A16 recipe loads, without a tokenizer and
without numpy on the control host. On B550 the matrices load with `numpy.load` and match
the original torch tensors element for element, and the two split hashes differ.

The Qwen4Exp MoE path was probed live and two earlier blockers were refuted.
llmcompressor 0.14.0 with transformers 5.17.0 recognizes `Qwen4ExpTextExperts` as a
fused-expert module; the earlier negative result came from probing an uninitialized
instance. Transformers 5.17.0 does ship `qwen4_exp`. Linearization, GPTQ MXFP4A16, and
repack all run on a tiny random model on CPU and on GPU with the real layer types,
including PLE and linear attention, with fused, linearized, and repacked logits identical
to the fused reference.

No released llmcompressor carries the compressed-expert repack: 0.14.0 and 0.14.0.1 fuse
only `weight_*` qparams and cannot carry `weight_packed`, while upstream `main` implements
it in `src/llmcompressor/modeling/moe/pack_helpers.py`. `tools/qwen4exp_moe_repack.py`
therefore performs that fusion at the file level, so it never needs the whole model in
RAM, and `tools/verify_fused_moe_artifact.py` proves the result by decompressing both
layouts through compressed-tensors and comparing them exactly. compressed-tensors 0.19.0
cannot decompress 3D fused packed tensors directly, so the verifier slices per expert.

`tools/w4a16_cost_model.py` derives the exact MXFP4A16 deployment bytes from the real
module geometry on the meta device: 820 quantized tensors, 48 fused expert stacks, and
38,015,481,600 bytes, which is 35.4 GiB, of which 36,097,228,800 bytes are the routed
experts.

Three blockers remain, and none of them is GPU availability. The checkpoint is 231.09 GiB
while the host has 91 GiB of RAM, so the stock llmcompressor sequential pipeline cannot run
here and a layer-streaming runner is required. PLE is 95.43 GiB of BF16 n-gram embedding
and is not a Linear target, so a W4A16 artifact that keeps PLE in BF16 is about 133 GiB
and cannot be served from 48 GiB of VRAM, which forces an explicit decision to quantize
PLE or to gather it on the CPU. Finally, the fused expert layout is proven equivalent but
not yet proven loadable by an inference engine. No full-model quantization, oracle cache,
quality measurement, or benchmark ran. The receipts are
[W4A16 calibration inputs](../evidence/w4a16-calibration-inputs-2026-10-23.json),
[Qwen4Exp MoE machinery](../evidence/qwen4exp-moe-machinery-2026-10-23.json),
[W4A16 cost model](../evidence/w4a16-cost-model-2026-10-23.json), and
[W4A16 resource plan](../evidence/w4a16-resource-plan-2026-10-23.json).

### First real-weight W4A16 layer, 2026-10-23

A streaming partial load made the real checkpoint usable on a host that cannot hold it.
`tools/qwen4exp_partial_load.py` built the configured model on the meta device, kept only
layer 0, and copied 29 tensors (5,540,726,208 bytes) from five safetensors shards in 4.985
seconds, with no parameters left on meta and nothing missing.

GPTQ then ran on real layer-0 weights with the real calibration matrix. A whole-decoder-
layer sequential target ran out of memory on the second subgraph, which reproduced the
coarse-target problem the earlier readiness receipt predicted. Targeting
`Qwen4ExpTextGatedDeltaNet`, `Qwen4ExpTextAttention`, and the linearized
`ExpertMLPWithGate` class with eight experts per subgraph completed on GPU0 in 23.387
seconds for two calibration sequences, and produced a compressed-tensors
`mxfp4-pack-quantized` artifact.

`tools/qwen4exp_moe_repack.py` fused that artifact and
`tools/verify_fused_moe_artifact.py` compared all 288 experts and 576 tensors after MXFP4
decompression with exact equality. The fused layer-0 artifact is 3,340,325,470 bytes, of
which 752,025,600 bytes are the expert tensors, which matches the independent cost model
to the byte. GPTQ also reported errors of 50955.06 and 1296712.75 on the two
hyper-connection mix weights against 0.06 on a normal module, so whether those weights
belong in the ignore list is an open measured decision for the full run. Only layer 0 ran,
calibration used two sequences rather than 256, and no oracle, quality metric, serving
test, or benchmark exists yet. The receipt is
[W4A16 real layer 0](../evidence/w4a16-real-layer0-2026-10-23.json).

### Layer-scope quantization-aware RCO measurement, 2026-10-23

With the machinery proven, the first measured quantization-aware RCO pass ran on real
layer-0 weights. `tools/qwen4exp_quant_aware_rco.py` captured the exact inputs the model
passes to layer 0, built 4-, 3-, and 2-bit group-32 RTN candidates, measured each expert
individually against the BF16 layer output, and selected a byte-budgeted mixed assignment
by marginal error reduction per marginal byte.

All 288 experts were measured in 27.17 seconds. The default budget of 2,457,600 bytes per
expert, the midpoint between all-W3 and all-W4, produced 13 experts at 2 bits, 118 at 3
bits, and 157 at 4 bits, for 707,788,800 bytes total. On one held-out sequence the
assembled layer error was 0.02926, against 0.05580 for all-W3, 0.02382 for all-W4, and
0.15643 for all-W2. That is a 47.6 percent reduction against all-W3 at 88.9 percent of the
all-W4 byte cost, and it remains 22.9 percent worse than all-W4.

The measurement also shows that calibration error per individual expert understates
held-out error by roughly an order of magnitude, because calibration quantizes one expert
at a time while the controls quantize all 288 at once. This is a layer-0 reconstruction
result: it is not end-to-end logits, and it used one calibration and one held-out sequence
with RTN candidates rather than GPTQ or the stock RCO optimizer. The receipt is
[quantization-aware RCO layer 0](../evidence/quant-aware-rco-layer0-2026-10-23.json).

### PLE streamed from disk, and quant-aware RCO across layer types, 2026-10-23

The layer-0 result was limited by the 95.43 GiB BF16 PLE table, which cannot sit in B550's
91 GiB of RAM. The engine already solves this with `--ple-io direct`, unbuffered row reads
and a bounded row cache. `tools/qwen4exp_ple_stream.py` gives the Python measurement path
the same property: the 320,001,536 by 160 table is addressed as row ranges across the 128
safetensors shards, gathered with `os.pread` on demand, held in a bounded row cache, and
memoized per token batch.

With PLE streamed, layer 1 loads in 8.59 GB resident instead of 104 GB, and the full
288-expert quant-aware RCO sweep ran through the real PLE path. Layer 1 served 28.6 million
row requests from 39,200 distinct rows with 12.2 MB of disk reads; memoizing the gathered
output cut PLE gather time from 61.9 seconds to 0.747 seconds with identical errors. Layer 2
then ran as the first full-attention layer.

The mixed assignment holds across layer types at 707,788,800 bytes, 88.9 percent of the
all-W4 cost. Layer 1 reached 0.01107 held-out error against 0.01905 all-W3 and 0.00808
all-W4; layer 2 reached 0.01845 against 0.03505 and 0.01498. That is roughly 42 to 47
percent below all-W3 and 23 to 37 percent above all-W4. Each layer used one calibration and
one held-out sequence with RTN candidates, so this remains layer-scope reconstruction, not
end-to-end quality, and the reader is a Python measurement path rather than the engine's C++
reader. The receipt is
[quant-aware RCO with streamed PLE](../evidence/quant-aware-rco-ple-stream-2026-10-23.json).

### Holo4 MXFP4 W4A16 quant-aware RCO on Strix, 2026-10-23

The removed `tools/holo4_mxfp4_quant_aware_rco.py` extended the layer-scope RCO measurement to
Holo4's fused-expert MoE block with the serving shape held at W4A16: MXFP4 E2M1
expert weights with one E8M0 power-of-two scale per 32 weights, BF16 activations,
and every non-expert module in BF16. The fake quantizer, after correcting its E8M0 exponent to the smallest power of two that keeps a block maximum within E2M1's 6, matched MLX 0.32.4's
`mxfp4` quantize/dequantize exactly on random 2x32 blocks and a real 1024x2048 expert tensor, so the error measurement
uses the intended number format rather than a generic int4 approximation.

The real layer-0 package is exported by the `omni-use` repository: embeddings,
decoder layer 0, and the final norm from the pinned Holo4 BF16 checkpoint, 20
tensors and 2,702,527,008 bytes, hash `d2be790e`. Strix has only an 8 GB SM120
GPU and 5.3 GB of it is owned by the resident embedding service, so the pilot ran
on the 24-thread CPU with 91 GiB of host RAM. No service was stopped.

On 128 calibration and 128 held-out tokens, all 256 experts were quantized to
W4A16. Removing 16 of the 64 lowest-router-mass candidates (6.25 percent of the
layer) held held-out MoE-block error to 0.07252 over the W4A16 base, versus
0.16228 for router-mass-only and 0.15253 for random. Removing 64 of all 256
experts (25 percent sparsity) gave 0.22758 for impact pruning, 0.38711 for
router-only, and 0.36089 for random, saving 106,954,752 bytes in the layer. The
W4A16 MoE-block error was 0.09733 against BF16, so weight quantization dominates
this layer sample; the impact arm removed more router mass than the router-only
arm and still produced the lowest error.

The measured Strix curve has a knee between 5 and 10 percent expert removal:
held-out MoE-block error is 0.05445 at 5 percent, 0.07619 at 7.5 percent, and
0.13114 at 10 percent, then 0.13788, 0.14752, 0.17718, and 0.22758 at 12.5, 15,
20, and 25 percent. The measured low-side point is 7.5 percent (19 of 256
experts per layer). Under the amortized multi-cycle training direction, the
first production recovery arm is 15 percent (38 of 256), with 10 percent as the
rollback and 20 percent as the next stage after a successful cycle. Expert pruning leaves top-k 8 unchanged, so the gain is
checkpoint and VRAM footprint, not active-expert FLOPs. The intended repair is
QLoRA CPT on the BF16 non-expert modules and routers with the MXFP4 experts
frozen, followed by GRPO on deterministic app-state reward.

This is layer-scope reconstruction, not full-model RCO, vLLM serving, or Ampere
kernel evidence. A full MXFP4A16 artifact and a SM86 serving probe that records
the selected W4A16 kernel remain the promotion gates. The receipt was removed
with the tool in `e8b7db7a1`.

Retired 2026-12-14: Holo4 is outdated for our use cases. The MXFP4 W4A16 lane
is gone, its tool and evidence with it, and the two QDQ consumers no longer
carry the MXFP4 4-bit candidate. Every width now uses the int group-32 RTN path,
so nothing in this repository imports the removed module.

### Full-depth quantization-aware RCO allocation, 2026-10-23

The allocation now covers all 48 layers. `tools/qwen4exp_chunked_rco.py` materializes
three layers at a time, runs one real forward per chunk to capture each layer's inputs and
BF16 reference, carries the boundary hidden state into the next chunk through a pre-hook,
and keeps absolute layer indices with parameter-free placeholders so checkpoint names keep
matching. RCO is a one-for-one expert replacement: all 288 experts per layer stay, and no
REAP mask or expert removal is produced.

The first attempt selected widths from weight-space error alone. That failed as a
quantization-aware signal: mean Spearman correlation against sampled per-expert output
error was -0.003 over 144 samples, and the 48-layer mean assembled error was 0.044624.
Weighting the same error by the square root of each expert's routed token count, which is
free to compute from the captured input, cut the mean assembled error to 0.027626.

Over 13,824 experts the allocation chose 23 at 2 bits, 6,866 at 3 bits, and 6,935 at 4
bits, for 33,973,862,400 expert bytes, 88.9 percent of all-W4. Mean assembled layer error
was 0.027626 against 0.062173 for all-W3, 0.026193 for all-W4, and 0.18182 for all-W2.
Every layer beat all-W3; no layer beat all-W4. Linear-attention layers averaged 0.028113
and full-attention layers 0.026162. The sweep took 329 seconds on GPU0 while an unrelated
Flint job held 2.7 GiB, and the Windows VM was left running because GPU1 was not needed.

The own-Coder mapping is recorded as `strata-expert-width-allocation-v1`, widths aligned to
the existing 288-expert order, with candidate GGML types per width. The current own-Coder
packer applies one recipe width to every expert, so per-expert packing is the implementation
step this allocation now feeds. This is still one 512-token calibration sequence, per-layer
BF16-input reconstruction, a measured proxy for per-expert selection, and no end-to-end
logits or served throughput. The receipts are
[full-depth allocation](../evidence/rco-full-depth-allocation-2026-10-23.json) and
[expert width allocation](../evidence/rco-expert-width-allocation-2026-10-23.json).

### QDQ selection chosen for the own-Coder RCO allocation, 2026-10-23

Three selection methodologies were compared on real weights at the MoE block, where expert
quantization actually acts, using the same 2,457,600-byte-per-expert budget. Weight-space
error scored 0.10883 mean assembled block error, router-weighted error 0.08738, and direct
QDQ impact 0.08445, where QDQ quantizes one expert (MXFP4 E2M1 with an E8M0 scale per 32
for the 4-bit candidate, int group-32 RTN for 3 and 2 bits) and measures the block output
against BF16. On the first six layers at the decoder-layer level QDQ beat router-weighted
error on every layer, 0.018399 against 0.022428.

Direct QDQ impact is therefore the chosen methodology, and it won at full depth. The
48-layer allocation chose 3,069 experts at 2 bits, 1,526 at 3 bits, and 9,229 at 4 bits,
for 33,511,833,600 expert bytes, 87.68 percent of all-W4. Mean assembled layer error was
0.026311 against 0.062173 for all-W3, 0.026193 for all-W4, and 0.18182 for all-W2: 57.68
percent better than all-W3 and 0.45 percent worse than all-W4. Every layer beat all-W3 and
none beat all-W4. Linear-attention layers averaged 0.026538 and full-attention layers
0.025631. The sweep took 770.643 seconds on GPU0.

This supersedes the router-weighted allocation. The 4-bit candidate uses the true W4A16
number format; 3 and 2 bits remain int RTN proxies for IQ3_S and IQ2_S, so exact IQ QDQ
needs the llama.cpp quantizers per tensor. RCO remains one-for-one with no expert removal,
and the own-Coder packer still needs per-expert width support. The receipts are
[QDQ methodology decision](../evidence/qdq-method-selection-2026-10-23.json) and
[QDQ expert width allocation](../evidence/rco-expert-width-allocation-qdq-2026-10-23.json).

### IQ3 QDQ choice and the Strata-servable allocation, 2026-10-23

Serving through Strata means GGML IQ expert types, so the 2-bit arm is dropped and the
3-bit arm has to be a real IQ3 format. `tools/ggml/iq_qdq.c` builds a small shared
library against the pinned llama.cpp tree (`3cf0325`) that exposes the reference
quantize/dequantize functions for IQ3_S, IQ3_XXS, IQ4_NL, and IQ4_XS, driven from Python
through `tools/iq3_qdq.py`.

On layers 0, 1, and 3 with 16 experts per role, gate/up IQ3_S measured 0.170541 mean
weight error at 1,408,000 bytes against IQ3_XXS at 0.217886 and 1,254,400 bytes, so IQ3_S
is 21.7 percent better for 12.2 percent more bytes and is the chosen 3-bit format. The down
projection cannot use a 256-block type because its in_features is 640, so both arms keep
IQ4_NL for down, matching the existing own-Coder recipe. IQ4_XS beat IQ4_NL for gate/up on
both error and bytes (0.079044 versus 0.08071), so it is the 4-bit gate/up type.

The Strata allocation therefore has two role-based arms: 3 is IQ3_S plus IQ4_NL at
2,329,600 bytes per expert, and 4 is IQ4_XS plus IQ4_NL at 2,662,400 bytes. Mapping the
measured QDQ ranking (2 and 3 to arm 3, 4 to arm 4) gives 4,595 experts on arm 3 and 9,229
on arm 4, 35,275,801,600 expert bytes, 95.85 percent of an all-arm-4 layout, with no 2-bit
arm. The reference IQ3 quantizer costs about a second per expert tensor, so the ranking is
reused from the measured MXFP4 QDQ sweep rather than re-measured per expert; the arms and
their bytes are the exact Strata types. Re-measuring every expert with IQ3 and packing the
artifact remain open. The receipts are
[IQ3 QDQ selection](../evidence/iq3-qdq-selection-2026-10-23.json) and
[Strata IQ allocation](../evidence/rco-expert-width-allocation-strata-iq-2026-10-23.json).

### Servable IQ arm decision and the per-expert engine boundary, 2026-10-23

The engine's native expert pack stores one gate/up type, one down type, and one blob size per
layer (`ExpertLayout` in `include/strata/kernels/cpu/expert_layout.hpp`). Per-expert widths are
therefore not representable today; supporting them would require a `native_experts.txt` format
bump and changes in the arena, VRAM tier, CPU pool, and GPU window.

To decide whether that engine change is worth it, the three servable uniform arms and the
per-expert reference were measured on real layers 0, 1, and 2 through the pinned llama.cpp
reference quantizers: IQ3_S, IQ3_XXS, and IQ4_XS gate/up, each with IQ4_NL down. On MoE-block
output, IQ3_XXS and IQ3_S are effectively tied (0.07881 versus 0.07805) while IQ3_XXS stores
6.6 percent fewer bytes. IQ4_XS plus IQ4_NL is 40.06 percent lower error than arm 3 for 14.29
percent more bytes. The per-expert reference is only 1.10 percent worse than uniform IQ4_XS
while saving 5.3 percent, so it does not justify changing the engine layout on this evidence.

This supersedes the earlier weight-space-only choice of IQ3_S: real MoE output makes IQ3_XXS
the better 3-bit value lane, while IQ4_XS plus IQ4_NL is the recommended own-Coder arm. The
reference IQ quantizers are CPU-bound, so the bridge now quantizes independent rows across CPU
workers: 0.926 experts per second serially and 6.419 with 16 workers, a 6.93x speedup. The
Windows VM was shut off and GPU1 rebound to nvidia for this measurement; GPU0 remained shared
with an unrelated Flint job. No packed artifact or engine run exists yet. The receipt is
[IQ arm serving decision](../evidence/iq-arm-serving-decision-2026-10-23.json).

### First own-Coder IQ4_XS plus IQ4_NL artifact, 2026-10-23

The measured serving arm is now a real GGUF artifact. The 288-expert BF16 checkpoint was
quantized from its six-shard GGUF with the full 256-chunk AlphaHENG iMatrix, leaving the
output and dense tensors in source precision while selecting IQ4_XS for every layer's gate and
up experts, IQ4_NL for every down expert, and IQ4_NL for the 95.4-GiB PLE table.

The unpatched B550 llama.cpp build ignored per-tensor overrides under `COPY`, so the first
attempt was stopped before completion and its partial files removed. The Mac build carries
`STRATA_EXACT_COPY_PATCH`, which applies tensor overrides in copy mode; with four threads, a
2-GiB row buffer, and Metal disabled, the full quantization completed in 44.2 minutes and
reported 72,022.97 MiB at 4.87 BPW.

Verification reads all six shards and checks every expert tensor: all 48 layers use IQ4_XS
gate/up and IQ4_NL down. Expert bytes are exactly 36,805,017,600 (34.277 GiB), matching the
arm plan; PLE is 26.822 GiB of IQ4_NL and other tensors total 9.235 GiB. The artifact is
70.33 GiB across six shards, and every shard SHA-256 is recorded. This proves artifact
creation and type/byte identity, not quality: no end-to-end logits, held-out KL, Strata engine
load, or runtime benchmark has run. The receipt is
[own-Coder IQ4_XS+IQ4_NL artifact](../evidence/own-coder-iq4xs-iq4nl-artifact-2026-10-23.json).

### Own-Coder native pack and source-precision B550 serving, 2026-10-23

The six-shard artifact now has exact SHA-256 parity on B550. `tools/iq_pack.py --compat-bf16`
built a 9.17-GiB dense native pack totaling 9,855,368,198 bytes: 1,079 dense-index rows, a
v4 per-role expert manifest for 48 layers, and 97 conversions of which only
`blk.1.ple_conv1d.weight` rounds (BF16 to F16, maximum absolute error `2.98e-08`). Every
manifest row names 288 experts, IQ4_XS gate/up, IQ4_NL down, and exactly
36,805,017,600 expert bytes.

The first engine attempts exposed a real contract boundary rather than an artifact defect:
`--native` assumed MMVQ-quantized dense projections and output, while this artifact keeps
those tensors in source precision. The engine now keeps canonical BF16/F32 dense rows, the
BF16 PLE key, and the BF16 output head when no native MMVQ replacement exists; native-pack
prefill, verification, and the shared-expert window use resident BF16 GEMMs rather than
borrowing weights from another quantized checkpoint. The verifier passes each projection's
current F32 input and row stride, including the GDN and attention output projections.

On the recorded B550 machine, an SM86 build with those changes loaded the 34.28-GiB expert
arena, opened the 320,001,536-row IQ4_NL PLE table from shard 2 with direct I/O, filled 5,772
VRAM expert slots from a neutral all-pair STRP profile, and generated eight greedy tokens with
exit 0 on physical GPU1. The corrected observed run produced tokens `227 50223 5188 5188
5188 5188 5188 5188` at 18.79 tok/s decode and 16.96 tok/s prefill, with a 56.41 percent
expert-cache hit rate. An earlier exit-0 run before the verifier input-pointer repair is
superseded and is not acceptance evidence. An identical repeat command reproduced all eight
token IDs at 19.66 tok/s decode. Both GPUs returned to idle afterward. The receipt is
[own-Coder B550 pack and smoke](../evidence/own-coder-iq4xs-iq4nl-b550-pack-and-smoke-2026-10-23.json).

### Own-Coder held-out perplexity and warm throughput, 2026-10-23

The pinned llama.cpp perplexity tool now accepts the exact-token format already used by the
own-Coder token pipeline. On held-out AlphaHENG Claude Code validation sequence 0 (2,048
token IDs, distinct from the calibration stream), context 1,024, and two non-overlapping
chunks, the source-preserving IQ4_XS+IQ4_NL artifact measured PPL `2.3960 +/- 0.15989`.
Its own-288 BF16 source measured `2.4526 +/- 0.16817` with the same tokens, chunks, thread
count, and both 3090 Ti cards. The quantized file is 2.31 percent lower, well inside the
reported uncertainty; this is a sanity check, not evidence of improved quality.

The warm Strata throughput run used both GPUs, layer split auto, INT8 KV, direct PLE I/O,
the neutral all-pair expert profile, prompt cache off, and no MTP. An attempted MTP server
loaded 11,105 resident experts but exited because the existing draft layer requires a native
quantized head; no foreign head was substituted. The working server kept 11,507 of 13,824
experts resident (83.24 percent). After one discarded short warm-up, the five repeated short
requests had medians of 85.4 engine-reported decode tok/s, 325.6 prompt tok/s, and 77.3
end-to-end streaming tok/s.

The 4K arm used the first 4,000 real tokens from Strata's Python tools corpus and produced
4,027 server prompt tokens after template processing. Across five fresh-prompt requests,
median prompt throughput was 2,234.7 tok/s and decode was 95.8 tok/s; the last four warm
requests median was 2,235.45 prompt tok/s. Every request accepted all 62 suffix drafts, the
first request hit 99.4 percent of routed experts, and the four repeats hit 100 percent.
These repeated identical prompts overstate suffix-draft and cache behavior for varied user
traffic. The full commands, placement controls, raw logs, and non-claims are in
[own-Coder perplexity and throughput](../evidence/own-coder-perplexity-and-throughput-2026-10-23.json).

### Wrong 27B prefiller rollback, 2026-10-24

The short-lived dense Qwen3.8-27B NVFP4 lane selected the wrong model family and
has been withdrawn. CCR source commit `d952f22` reverts the route, the live
policy returned to SHA-256
`d7fa0faaa87cd5b78291eeca7ef5bdded88e4070caa121dddd68fd051ce35ca8`, all four
listeners restarted healthy, and the Mac model copies plus dedicated credential
were removed. The four exact B550 model/service paths were then removed through
the authenticated Strix jump; port 18098 closed and both GPUs returned to 1 MiB.
The intended follow-on concept is the equivalent disaggregated prefill artifact
for the Flash-Next family, not this dense 27B release. See
[Qwen27B NVFP4 rollback](../evidence/qwen27b-nvfp4-prefiller-rollback-2026-10-24.json).
### Native-pack logits collection, 2026-10-21

The native Flash-Next path now has an opt-in teacher-row collector. `--dump-native-logits PATH` emits the
same two-int32-headed float32 format as `--dump-logits`, but takes rows from the speculative verifier. It
keeps only rows `0..accepted` (bounded by `--max-new`) and omits rejected drafts, because a rejected draft
can condition later rows on a token the target did not commit. `PATH.windows.tsv` records the round,
position, window row, input token, argmax, and accepted-draft count needed to align the bank without
embedding private prompt text in the repository.

The first real private subset came from train896 prompt `fable-coding-0067`, capped to 512 pinned qwen35
tokens. On Strix's RTX 5070 Laptop GPU, beside the resident embedding service, the dedicated SM120 build
collected 512 accepted-context rows over the full 248,320-entry vocabulary in 22.04 seconds. The file is
508,559,368 bytes; all values are finite, every binary argmax matches the sidecar, positions run contiguously
from 511 through 1022, and each input token after the prompt-final row is the prior target argmax. The
embedding service on `127.0.0.1:1236` remained resident. The complete hashes and non-claims are in
[native logits evidence](../evidence/flash-next-native-logit-collector-2026-10-21.json).

This establishes collection plumbing only. These are Flash-Next logits, not inputs for the existing
Qwen3.8-27B DFlash2 head, and no Flash-Next-specific QAT trainer or live acceptance gate has run.

The collection boundary moved one step closer to the executable target on the same day. The verifier now
also exposes `--dump-native-residual PATH`, required alongside the logits dump, and writes the accepted
10,240-float final residual row for every aligned teacher row. The Qwen4Exp MTP cell is two-ahead: residual
row `i` plus the token at `i+1` trains against verifier logits row `i+1`, not row `i`. The first aligned
private bank contains 512 rows and 511 such pairs, with all logits and residuals finite and the same
contiguous 511..1022 input chain. Hashes and the non-claims are in
[native MTP residual evidence](../evidence/flash-next-native-mtp-residual-capture-2026-10-21.json).
No MTP weights were trained or modified.

When consolidating the collector into main on 2026-10-24, the two measurement receipts were kept as
dated observations rather than rewritten. The first receipt is the superseded standalone logits run;
the second is the canonical paired logits/residual run and its hashes must be compared only within
that run. The source-to-replay mapping, the meaning of the first run's dirty source snapshot, and the
boundary between historical artifact validation and the current host guard are recorded in
[native collector consolidation provenance](../evidence/native-collector-consolidation-provenance-2026-10-24.json).

### Lock scope and formatter, 2026-12-14

The cleanup desk's lock now reads `bench/results/` as historical evidence: the
scripts of recorded benchmark runs keep their lint, format and duplicate
findings as records, with the reason in `cleanup-desk.json`, so the lock fails
on a first-party regression instead of being permanently red on frozen runs.
The five first-party files the formatter reported are formatted (`chat.py`,
`bench/bench_vs_llama.py`, `docs/media/make_figures.py`, `ref/load.py`,
`sycl/setup_intel.py`), and the lock's ceilings follow the measured tree. The
repository's own gate is unchanged and green.

## 2026-12-07 - Layer-wise weight streaming rules for oversized checkpoints

The Qwen4-35B-A3B RCO search does not fit resident on B550: 105.8 GiB BF16 against
2x 23.55 GiB VRAM and 91 GiB RAM pushed the host to 88.9 GiB resident with 7.3 GiB of
swap and wedged it. Streaming keeps one 1.6 GiB decoder layer resident on the GPU plus
the 38 GiB PLE n-gram table in host RAM, about 43 GiB total, with the remaining weights
in page cache. Four rules are load-bearing and none of them are obvious from the
accelerate or transformers documentation.

Stream on a single GPU. Alternating layers across cuda:0 and cuda:1 asserts inside the
attention indexer (`prepare_compression_groups` -> `window.scatter_add_` ->
`IndexKernelUtils.cu:241`, vectorized scatter index out of bounds). The identical
1024-token input streamed onto cuda:0 alone produced finite logits with max_abs 22.875,
against 22.75 for the fully resident path, so the difference is the device alternation
and not the streamed weights. Multi-GPU streaming must prove the indexer path before it
is trusted.

Stream from the checkpoint rather than from accelerate's disk offload. A device map with
"disk" entries left the offload directory empty under both a hand-built map and
`device_map="auto"` with a disk budget, so 36 disk-mapped layers carried no weights and
the forward fed garbage into the router. The working implementation reads each layer's
tensors from the safetensors mmap in a pre-forward hook and frees them in a post-forward
hook. Replace the Parameter object rather than assigning onto a meta parameter, which
raises "variable and tensor have incompatible tensor type", and move args and kwargs
recursively because `position_embeddings` is a tuple of tensors.

Guard every tensor before the forward, not only the ones being loaded. Refuse to run if
any streamed weight is non-finite, shape-mismatched against the module, or still on
meta, and walk every parameter and buffer in the layer. A plumbing failure must raise a
Python error: a CUDA device-side assert corrupts the context and can take the host down,
which is what the first streaming attempt did.

Disable swap for streaming runs and do not combine streaming with gradient
checkpointing. Streaming 62 GiB per forward through page cache filled all 8 GiB of swap
while RAM reported only 39 GiB used, which is the thrash path that presents as a wedge.
Gradient checkpointing recomputes the inner forward and bypasses module hooks, so the
weights would be empty on the backward replay.

The implementation lives in the RCO tooling (`qwen4moe_rco_prune.py`), not in the Strata
engine. Strata itself is unchanged by this work, but any future Strata-side layer
streaming must follow the same rules.

The footguns above are recorded as machine-readable data in
[layerwise streaming footguns](../evidence/layerwise-streaming-footguns-2026-12-07.json),
with the measured numbers from the streaming run. The three stalled kernel
experiments from 2026-12-04 (`agent/qwen4-35b-w66`, `w67`, `w69`) were consolidated
rather than deleted: their uncommitted diffs are preserved as
[w66](../evidence/qwen4-35b-w66-uncommitted-2026-12-07.patch),
[w67](../evidence/qwen4-35b-w67-uncommitted-2026-12-07.patch), and
[w69](../evidence/qwen4-35b-w69-uncommitted-2026-12-07.patch), and their worktrees
were removed. Their branches remain, each with no commits ahead of main. The
`qwen4-35b-disagg` worktree is still active and was left untouched.

## 2026-12-07 - Gradient checkpointing with streamed weights and the MoE expert loop

Getting gradients through the streamed path exposed a real incompatibility between
`torch.utils.checkpoint` and RCO's `MoEPruneWrapper` expert loop, plus two reentrant
specifics. The findings are recorded as machine-readable data in
[checkpoint MoE incompatibility](../evidence/qwen4-35b-checkpoint-moe-incompatibility-2026-12-07.json).

The non-reentrant checkpoint cannot be combined with the MoE expert loop. The loop runs
once per expert that received at least one token, so it saves a data-dependent number of
tensors; a single token flipping between experts changes the saved-tensor count, and the
forward-against-recompute comparison fails. It fails two different ways depending on the
flags: the default settings report `Recomputed values for the following tensors have
different metadata`, and `early_stop=False` reports `trying to save more tensors during
recomputation than during the original forward pass`. Passing `determinism_check="none"`
is not a fix: it silences the comparison and lets a misaligned recompute through, which
then fails inside the autograd engine with an unrelated-looking shape error. Use
`use_reentrant=True`, which builds the backward graph entirely from the recomputation and
performs no saved-tensor bookkeeping, so forward and recompute cannot disagree.

Reentrant checkpoint then needs two accommodations of its own. It requires at least one
input tensor that requires grad, and RCO freezes every weight (`prune.py:
model.requires_grad_(False)`), so the first streamed layer's input carries none; force a
grad-requiring detached clone on floating positional inputs only, since the gradient that
matters flows through the STE masks inside the MoE blocks rather than through that clone.
It also accepts positional inputs only and rejects keyword arguments, while the Qwen4
decoder layer passes `position_embeddings`, `attention_mask`, `conv_mask`, `cache`,
`ple_input_ids` and `output_router_logits` as kwargs; bind those through the closure so
checkpoint only ever sees positional args.

Finally, reentrant runs its first forward under `no_grad`, which makes the Qwen4
compressed-state cache create a view in no-grad mode and then mutate it in place during
the grad-enabled recompute, raising `A view was created in no_grad mode and is being
modified inplace with grad mode enabled`. The KL loss needs no generation, so pass
`use_cache=False` on every forward; the cache path is guarded by `if cache is not None`
and the mutation disappears entirely.

The same pass fixed two unrelated defects. The per-forward weight re-read left up to 62
GiB of clean page cache behind on every pass because nothing asked the kernel to drop it,
so the shards a layer read are now released with `posix_fadvise(POSIX_FADV_DONTNEED)`
after the layer's forward, with one `safe_open` handle per distinct shard instead of one
per parameter; `buff/cache` held at 14.9 GiB instead of climbing toward 62 GiB, with RAM
stable at 48.2 GiB and swap 0. And the driver never forwarded
`--calibration-seq-length` even though RCO truncates each sequence to it
(`src/data.py:218-219`, default 2048), so the effective length was always RCO's default;
the flag is now forwarded only when set, keeping the default path byte-identical.

Measured on the B550 with `CUDA_VISIBLE_DEVICES=1`, single visible GPU: routing frequency
ran at 67.4 s per 1024-token iteration on GPU1 against 89.8 s on GPU0, because GPU1 is
16 GT/s PCIe x16 at 25.62 GB/s pinned host-to-device while GPU0 is 2.5 GT/s PCIe x4 at
2.92 GB/s. Pinning one visible GPU also keeps the model off the second card entirely,
which matters because the deployed 595.99.02 driver runs with `NVreg_Bar1P2PMode=2`
forced on a machine with no NVLink bridge and an x4/x16 asymmetry between the cards.

## 2026-12-07 - The 20-step RCO search and the late-layer pruning lever

The full 20-step search ran to completion on B550 GPU1 in 15,952.5 s and produced
`qwen4-35b-a3b-rco-mask-25pct-20step.pt`, a `torch.bool` mask of shape 40x256 marking
2560 of 10240 experts pruned. Results are recorded as machine-readable data in
[checkpoint MoE incompatibility](../evidence/qwen4-35b-checkpoint-moe-incompatibility-2026-12-07.json)
under `search_result_20step`.

The headline is convergence, not a quality win. The evaluated search KL fell from 0.1987
at 4 steps to 0.0546 at 20 steps, a 3.6x improvement, against a frequency-uniform
baseline of 0.0451. So the non-uniform mask is within 21 percent of uniform frequency
pruning but does not beat it on this calibration set. Only 3251 of 10240 experts were
decided and 7 were hard-pruned at the final step, so the run is converging rather than
converged; a longer run could still move the allocation. The reusable result is the
shape of the allocation, not a victory over uniform pruning.

That shape is the lever. The 20-step allocation concentrates pruning in the late stack:
every layer from 29 to 39 is pruned 81 to 97 of 256, while layers 2, 8, 14 and 18 are
protected at 31 to 40. The per-layer range widened from 42 to 94 at 4 steps to 31 to 97
at 20 steps, and the protected set moved from nothing-below-42 to four layers at or
under 40. In other words the optimizer's answer to "where can this model lose a quarter
of its experts cheapest" is "the late layers, and almost none of the early ones". The
4-step run had instead concentrated on layers 19 to 21 and 24, which the longer run
abandoned.

The measured cost of the run is worth recording for planning: 14,346 s of the 15,952 s
total was the 20 optimization steps, about 717 s per step at 2 Gumbel samples, on GPU1
at 16 GT/s PCIe x16. Routing frequency ran at 67 to 70 s per 1024-token iteration on
GPU1 against 89.8 s on GPU0, which is 2.5 GT/s PCIe x4. Host RAM held at 48 to 50 GiB
with swap 0 and `buff/cache` bounded near 25 GiB throughout, so the page-cache release
held for a four-and-a-half-hour run and the host never approached a wedge.

## 2026-12-08 - What non-uniform pruning actually buys, and the FlashNext RCO record

The operator's question was whether non-uniform, RCO-style pruning plus training afterwards
beats uniform pruning, and whether the shape is worth pursuing before committing to a
training run. The arithmetic is recorded in
[pruning shape math and FlashNext recovery](../evidence/qwen4-35b-pruning-shape-math-and-flashnext-recovery-2026-12-08.json)
and the answer is narrower than the intuition.

At the same 25 percent sparsity, uniform and non-uniform pruning save identical memory and
identical compute. Pruning 2,560 of 10,240 experts at 6.15 MiB each frees 15.38 GiB of BF16,
which is 14.5 percent of the 105.84 GiB checkpoint and 25 percent of the routed-expert block;
the 38.15 GiB PLE n-gram table and the 6.19 GiB dense weights are untouched, so pruning only
touches 58.1 percent of the checkpoint and the rest is fixed cost. Per-token compute does not
change at all: pruning removes experts from the candidate pool, not from the top-k selection,
so each token still routes to 8 surviving experts and active parameters stay at 25.79 M. The
win is capacity and residency, never FLOPs.

Non-uniform changes where the memory is saved, not how much, and that is worth something
concrete. With the same 6,405-slot expert cache, coverage rises from 62.5 percent of experts
to 83.4 percent, and the late layers the optimizer chose to prune hardest become 94.7 to 100
percent resident while the protected early layers sit at 71 percent. Holding today's 62.5
percent coverage instead needs only 4,804 slots, freeing 2.94 GiB of VRAM. That is the real
argument for the shape.

Against that, the non-uniform mask costs 0.009538 KL more than frequency-uniform selection at
the same sparsity and the same memory, so the extra KL buys zero additional memory. Whether
recovery training flips that ordering is exactly what the math cannot answer, and it is the
experiment worth running. The obvious hybrid the numbers suggest, untested, is to take RCO's
per-layer allocation shape and choose which experts to drop by frequency within each layer,
which would pair the residency benefit of the shape with the KL advantage of frequency
selection.

On the FlashNext side, the record is healthier than feared but narrower than remembered.
There is no completed stock-RCO expert-pruning search on the full 512-expert FlashNext
checkpoint. What exists is a chain of compatibility probes, quantization-aware width
allocation on the already-pruned 288-expert own-Coder model, and downstream artifact
validation, all with surviving receipts. The 512-to-288 geometry is the own-Coder FlashNext
build: 48 layers, 512 original routed experts, 288 retained, 10 active, with
`tools/custom_coder_plan.py` able to emit stock RCO commands for it. The apparent December
rerun is not FlashNext at all but the two Qwen4-35B searches at 4 and 20 steps. Within the
older FlashNext lane there is one genuine rerun family, the router-weighted and direct-QDQ
full-depth allocations, and that was a deliberate methodology replacement in which QDQ
superseded router weighting, not an accidental duplicate.

What survives is the pinned RCO tree at `9a1e09c`, the `qwen4_exp` compatibility boundary
(RCO's old transformers 5.7 pin rejects it, 5.20.2 or newer was validated), the FlashNext
planning and materializer tools, the complete 48x288 allocations, and every artifact recipe
with its hashes and measured serving outcomes. What is gone is the FlashNext payload itself,
about 231 GB removed from B550 on 2026-12-05, along with the pruned 288 model, its GGUF
shards, native pack and expert profile. A future FlashNext RCO run reuses the method and the
recipes and rebuilds the data.

## 2026-12-08 - The published quantization landscape, and where it puts us

The operator's instinct was right: there is far more published Qwen4-35B-A3B quantization
work than we were using, and aggregating it costs no compute. The full landscape and the
budget arithmetic are recorded in
[published quant landscape and budget](../evidence/qwen4-35b-published-quant-landscape-and-budget-2026-12-08.json).

**IST-DASLab does have a Qwen4-35B-A3B GSQ-RCO release.** That is the single most useful
finding. `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` was created 2026-12-05 and carries four
non-uniform variants, IQ2_S at 2.75 bpw, Q2_K_XL at 3.00, IQ3_XXS at 3.25 and IQ3_S at 3.50,
each with a per-tensor allocation manifest over 911 tensors. On their own task suite IQ3_XXS
scores 100.2 percent of BF16, which they treat as benchmark variance rather than improvement.
So the non-uniform RCO allocation we were trying to search for ourselves already exists,
published, with an allocation manifest we can read instead of re-deriving. They publish no
mask, no imatrix and no calibration data, and their n-gram table is a separate file: 40.96 GB
at BF16, which is what all their benchmarks used, or 21.76 GB at Q8_0, which they explicitly
did not benchmark. That untested Q8_0 pairing is the one thing to verify before trusting the
attractive 37.3 GB deployment size.

**Unsloth's own ladder puts the knee at UD-Q4_K_XL.** Their measured KLD against BF16 barely
improves from UD-Q4_K_XL (0.050) up through UD-Q5_K_XL (0.045) to Q8_0 (0.043), and falls off
a cliff below IQ2_M (0.110). Their guidance is to start with UD-IQ4_XS on 24 GB devices. The
trunk sizes exclude the engram table, and our own current deployment confirms the split: our
35.18 GB UD-Q4_K_M is 23.66 GB trunk plus 11.52 GB engram at IQ4_NL.

**Several community builds were validated on exactly our hardware class.** Avesed's
INT4-W4A16 with an NVFP4 engram table runs 37.95 GB at 12.0 GiB per GPU and about 128 tok/s
on 2xRTX 3090. Tech2wild's W4A16 with FP8 PLE peaks at 22.4 GiB per GPU on the same pair.
chimingw's GPTQ-MIX48 reaches 96.41 percent top-1 at 13.51 GiB per GPU. quant-mand's SM86
build needs only 11.78 GiB per GPU at TP2 with decode 24 percent faster. Those are Ampere
SM86 numbers, the same class as our 3090 Ti cards, which removes the usual guesswork about
whether a Blackwell-targeted quant will behave on our boxes.

**An independent sensitivity study gives us the bit-allocation answer for free.** The dymoo
v3/v3.1 study found that single-layer probes mislead badly on this architecture: perturbing
L00 alone yields KL 0.051 while L39 yields 0.0008, a 64x spread caused by residual
perturbations cascading through 39 downstream discrete top-8 routers. True simultaneous
band calibration shows a clean inverted-U peaking in L20-29, which is 2.53x more sensitive
than L00-09. For bit allocation that means protect L20-29 and spend bits on L00-09. It also
disagrees with our pruning mask, which prunes late layers hardest, but pruning sensitivity
and bit-width sensitivity are different operations, so the disagreement is a question to
resolve rather than a contradiction.

The budget arithmetic then settles where we can actually work. On one B550 card only the
trunk can be resident and the engram table must go to host RAM, so the trunk must be about
19.5 GiB or less: Mia-AiLab EXL3-16GB, our own Strata Ultra, IST-DASLab IQ3_XXS, Unsloth
UD-IQ3_XXS and Mia-AiLab EXL3-24GB all fit, while Unsloth UD-IQ4_XS at 20.5 GB trunk sits
just over. Across both cards everything up to about 43 GiB fits, which covers UD-Q4_K_XL,
the Avesed build and IST-DASLab IQ3_S. Host RAM at 91 GiB is the reason we stream at all,
because the 105.84 GiB BF16 checkpoint does not fit, while everything from Q8_0 down does.
Tetra's four 96 GB cards hold anything including BF16 and run MXFP4 and NVFP4 natively rather
than emulated, but it is guest-owned, storage-tight and ephemeral, and needs the operator's
okay before use.

The practical conclusion is that B550's workable band is IQ3_XXS to IQ4_XS, and the
highest-value next step is not another search but verifying IST-DASLab IQ3_XXS against their
unbenchmarked Q8_0 n-gram table, because that combination would give us a published
non-uniform RCO allocation at 37.3 GB for about the bytes we already spend.

## 2026-12-08 — Which experts RCO actually removes, read from the literal plain text

The question was narrow: can we see which experts are pruned and which survive, and if we
cannot, how is inference supposed to run. The answer is yes, and the two artifact classes
answer it differently, so conflating them is what produced the earlier wrong claim that no
mask exists.

**The Qwen4 release prunes nothing.** ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF publishes four
`tensor-allocation/*.rco-allocation.txt` files of 924 lines each. Their own header reads
`# Tensor count: 911`, `# Format: <GGUF tensor name>: <GGML quantization/storage type>` and
`# Quant-type counts: BF16=78, F32=335, IQ1_M=2, IQ2_S=22, IQ2_XS=9, IQ2_XXS=11, IQ3_S=66,
IQ3_XXS=10, IQ4_XS=20, Q4_K=31, Q5_K=37, Q6_K=10, Q8_0=280`. Searching all four files for
`prune|mask|drop|keep|surviv|remov` returns zero matches. Every one of the 41 blocks
contributes all three expert tensors, and each expert tensor is a single 3D tensor covering
all 256 experts, typed as a unit. What RCO allocated here is bits per tensor, not experts.

**The allocation is per-tensor and therefore cannot vary inside a block.** That is a
structural fact, not an observation: GGUF carries one `ggml_type` per tensor, so a 3D expert
tensor has exactly one type for all 256 experts unless the release physically splits it.
The pooled block table is in `evidence/qwen4-35b-gsq-rco-allocation-block-table-2026-12-08.txt`.
Two invariants fall out of it. `ffn_gate_exps` and `ffn_up_exps` share a type in 41 of 41
blocks across all four variants, which matches our own fused `gate_up_proj` layout. And
gate/up versus down differ within the same block in 34 of 41 blocks at IQ2_S, falling to 15
of 41 at IQ3_S, so the allocator does treat the down projection as its own budget line. The
non-expert tensors move too: `attn_qkv_gate` is IQ4_XS in 18 blocks and Q5_K in 7 at IQ2_S,
and flips to Q5_K in 17 blocks at IQ3_S.

**The sibling release does prune, and it publishes the mask in plain text.**
`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` carries a 2,749,680-byte allocation file
against 39,445 bytes for the unpruned sibling, and its header says why: `# RCO per-tensor
GGUF allocation (expert-pruned release)`, `# Experts: 256 of 512 retained per layer, 48
layers (12288 of 24576 total)`, then `# Section 2, per expert: <GGUF tensor name>[<original
expert index>]: <GGML type>` with the note `A pruned expert carries the empty string. Indices
are those of the unpruned model, so the mask can be reapplied to the original weights.` A
literal pruned entry is `blk.47.ffn_down_exps.weight[507]: ` with nothing after the colon,
next to `blk.47.ffn_down_exps.weight[506]: IQ4_NL`. Parsed out, that file is exactly 1223
per-tensor lines plus 73,728 per-expert lines over 48 layers, with 256 unique pruned and 256
unique surviving original indices per layer, disjoint and jointly covering 0..511. The
extracted survivor sets are saved beside this evidence record.

**Our own mask is equally explicit, and Strata preserves it end to end.** The 20-step run on
B550 wrote `qwen4-35b-a3b-rco-mask-25pct-20step.pt` as a `torch.bool` tensor of shape
(40, 256) with 2,560 True and 7,680 False, and RCO's own contract is True = prune
(`src/search/prune.py:799`, `apply_hard_pruning_mask` at lines 297-305). The per-layer pruned
counts run 56, 50, 31, 61, ... up to 97 at layer 34, and the literal pruned expert IDs are
dumped in the working notes behind this entry. Strata's JSON mask contract is the inverse
form, `keep_ids` as a list of lists (`tools/custom_coder_plan.py:78-99`), and
`tools/materialize_pruned_qwen4exp.py:243-250` writes it into `expert-id-map.json` as
`physical_to_source`, which `tools/prefiller_plan.py:180-186` validates on read.

**Why inference does not need the original IDs.** The router is sliced along with the experts
(`run_build_checkpoint.py:521-532`, `p.data[kept_idx]`), so the checkpoint's physical expert
IDs are already dense and compacted; the vLLM patch states this outright at
`loaders/vllm_pruned_patch.py:72-74`. Our engine reads `expert_count` from GGUF
(`include/strata/core/family_layout.hpp:39-54`) and routes over that compacted space at
`src/core/layer.cpp:417-429`. Survivor identity is only needed to interpret a physical slot
back into a source expert, which is a planning concern, not a forward-pass concern.

**Non-claims.** The dymoo sensitivity JSONs were not printed verbatim; that pooling lane was
cancelled and stays open. The Qwen4 GGUF tensor-info header was not byte-parsed because the
multi-MiB CDN range read did not finish inside its bound; the per-tensor types come from the
published allocation files, which carry the same information as plain text. Nothing here says
GSQ or RCO cannot prune, only that this particular Qwen4 artifact does not. The claim that
RCO's remove-mode checkpoint loses survivor identity is scoped to `run_build_checkpoint.py`'s
remove mode, and Strata's materializer does not share that defect.

## 2026-12-08 — The RCO number as a lever on our own reduction, and what the Unsloth imatrix actually holds

The correction worth recording is that RCO's published allocation is not a catalogue entry, it is
an input to our own reduction, and the question is only how we work with it differently. Three
levers compose, and each is now measured rather than estimated.

**The byte budget, validated two ways.** Adopting the published IQ3_XXS expert allocation
verbatim costs 12,561,940,480 B (11.6992 GiB). Layering our own 25% mask on top gives
9,468,624,896 B (8.8183 GiB), a 2.8809 GiB saving. That is 24.62% of the expert pool rather
than 25%, because `blk.40` is the 30-tensor MTP head and sits outside our 40-row mask, so its
Q4_K bytes appear in the published denominator and in no numerator. The arithmetic is anchored:
recomputing all four variants reproduces their published measured bpw exactly (2.7505, 2.9999,
3.2490, 3.4983), and computed tensor bytes plus the 11,006,752-byte header equals the published
part-1 file size byte-for-byte in all four cases. Every block size was re-verified by compiling
`_Static_assert(sizeof(block_X) == N)` against `ggml-common.h` at `01d8eaa2`.

**The imatrix is per-expert, which changes what it can be used for.** The Unsloth
`imatrix_unsloth.gguf_file` is 389,173,984 B (371 MiB, LFS oid
`47db5944ed3727c94f750061785bdb5949f34e77e8e5ecc715f313d9e5e96694`), GGUF v3 with
`general.type = imatrix`, `chunk_count = 93`, `chunk_size = 4096`, a 12-entry
`stats_schema`, and 2,528 tensors. Those 2,528 are 632 entries times four statistics each,
`.in_sum2`, `.counts`, `.in_sum`, `.stats[12]`, and the 632 matches the
`quantize.imatrix.entries_count = 632` recorded on the Unsloth shard. For the expert tensors
the trailing dimension is the expert axis: `ffn_gate_exps.weight.in_sum2 [2048, 256]`,
`.counts [1, 256]`, `.in_sum [2048, 256]`, and `ffn_down_exps.weight.in_sum2 [512, 256]`. So
each of the 256 experts carries its own input-energy vector and its own token count, while every
non-expert tensor gets a single `[n_in]` vector and a scalar count. Coverage is 40 blocks,
`blk.0` to `blk.39`, with the MTP head absent, and the split is 30 GDN blocks carrying
`attn_qkv_gate` and `ssm_*` against 10 full-attention blocks carrying `attn_q/k/v/output` and
the indexer projections, which sums to the 40 decoder blocks of `block_count 41` minus
`n_mtp_layers 1`.

**That granularity has a hard consequence.** RCO's published map assigns one type to all 256
experts of a block. The imatrix is finer, per expert. But the native pack stores one gate/up type
and one down type per layer, so per-expert bit widths are not representable
(`tools/qwen4exp_iq_arm_measure.py:190` already records `"representable_in_current_pack": False`
for exactly this reason). The per-expert signal therefore cannot buy per-expert bits. What it can
buy is the pruning decision, since `.counts [1, 256]` is a per-expert routing frequency we
otherwise recompute with a forward pass, and the within-tensor importance weighting, since
`.in_sum2` is the Hessian diagonal that GPTQ act_order consumes. Those two are representable
because neither changes the tensor's type.

**The real combination hook, read from code.** RCO takes no imatrix at all: zero matches for
`imatrix` and `importance matrix` across the entire pinned tree. It computes a GPTQ Hessian
online at `src/quant/fast_obq.py:65-97`, accumulating `self.H.addmm_(input.T, input, beta=beta,
alpha=alpha)` at `:95` and deriving act_order from `diag(H)` at `:143-146`. An imatrix is
precisely a precomputed `X^T X`, so seeding `FastOBQ.H` at `:75-76` from the imatrix instead of
accumulating it would run RCO's bit-allocation search on Unsloth's calibration statistics with
no calibration forward passes at all. That is the concrete meaning of combining the two.

**Where we are deliberately different.** Our fused `gate_up_proj` is byte-neutral against their
published map because gate and up share a type in 41 of 41 blocks in all four variants, but
non-neutral for any map we derive ourselves, since a fused tensor forces one type onto twice the
elements and collapses their three per-block decisions to our two. Their `blk.40` MTP head costs
452,984,832 B (0.4219 GiB, 4.78% of the composed total) and our mask cannot express a decision
there. And the calibration differs outright: theirs is `fineweb_edu` at 256 samples, ours was
`calibration_256x1024.pt`, so only the budget transfers, never the per-block placement, because
ISTA publishes no calibration data, no imatrix and no mask.

**Two consumability facts that would otherwise cost a day.** RCO's own `--config` loader cannot
read the published allocation: `run_build_checkpoint.py:51-60` does `int(bw.strip())`, so
`int("IQ2_XXS")` raises `ValueError`, and its expert regex at `:38` expects per-expert HF names
rather than `blk.N.ffn_*_exps.weight`. And Strata cannot express most of that allocation today:
`tools/iq3_qdq.py:11-14` and `tools/ggml/iq_qdq.c:64-67` expose only IQ3_S, IQ3_XXS, IQ4_NL and
IQ4_XS, `src/kernels/cuda/iq_kernels.cu:2715-2722` excludes IQ1_S entirely, and `:646-654` make
IQ1_M gate/up-only. The IQ2_S variant is therefore unreachable; IQ3_XXS and IQ3_S are reachable
after clamping. Our own corpus slots in cleanly at `tools/qwen4moe_rco_prune.py:892 --calibration`,
which forwards to `--calibration-data`, and `src/data.py:217-219` routes a `.pt` of
`(1, seq_length)` int64 rows to the local-file branch that `tools/build_rco_tokens.py:215-217`
produces. That branch is `torch.load` of a `.pt`, not `.npy`, so `tools/calibration_npy.py`
output is not directly usable.

**The biggest lever is outside both of these.** The engram table `per_layer_token_embd.weight
[128, 160003584]` is 38.1478 GiB at BF16 and 10.7291 GiB at IQ4_NL, a 27.4187 GiB delta. It is
larger than the entire expert pool at IQ3_XXS, it is excluded from both our pruning decision and
our bit plan, and the Unsloth release already ships it at IQ4_NL. Composing the three reachable
levers puts the expert pool at 8.8183 GiB and the engram table at 10.7291 GiB, about 19.55 GiB
against roughly 99.6 GiB for BF16 throughout.

**Non-claims.** The imatrix header was parsed from a 1 MiB range read covering all 2,528 tensor
infos; the 371 MiB of statistic payloads were not downloaded, so no activation value was read.
No quantization, forward pass, build or test ran, and every byte figure is arithmetic over the
literal allocation files plus compiled block-size asserts. The 24.62% saving is computed at
IQ3_XXS prices. The claim that seeding `FastOBQ.H` from an imatrix would work is read from the
code shape, a `d_col x d_col` Hessian accumulated from `input.T @ input`, not from running it.
Whether our corpus yields a better per-block map than `fineweb_edu` is unmeasured.

## 2026-12-08 — Correction: the n-gram table is streamed, and the 19.55 GiB figure is withdrawn

The previous entry ended by composing "the expert pool at 8.8183 GiB and the engram table at
10.7291 GiB, about 19.55 GiB". That figure is wrong and is withdrawn. It summed a streamed table
into a VRAM number, and it dropped the 2.7613 GiB of non-expert tensors. The correct resident
figure for the IQ3_XXS allocation plus our 25% expert prune is **12,433,591,808 B (11.5797 GiB)**.

**The table is streamed, and the code says so in four places.** The default I/O mode is
`PleIo::Direct` (`include/strata/kernels/ngram.hpp:159`). Direct mode releases the mapping after
the header parse, and the comment is explicit: the mapping "is not kept, so no page of the table
can enter this process's working set or the file cache through it" (`src/kernels/ngram.cpp:327-331`).
Rows arrive through `PleReader`, which is documented as "never held in RAM: every row comes from an
unbuffered 4 KiB read" (`include/strata/ngram/ple_reader.hpp:3`), at most one page per row
(`:61`). The only resident state is a bounded row cache of 1,048,576 rows, "95 MB (IQ4_NL), ~160 MB
(FP8), ~335 MB (BF16)" (`include/strata/kernels/ngram.hpp:161-162`), with at most 256 reads in
flight (`:160`). Even `--ple-io ram` locks the table into **host** RAM, "28.8 GB IQ4_NL, 51.2 GB
FP8", never into VRAM (`:164-166`).

**So the residency split is now explicit.** Resident for IQ3_XXS: expert trunk `blk.0-39`
12,108,955,648 B, expert MTP `blk.40` 452,984,832 B, non-expert 2,964,966,912 B. Our 25% mask
removes 3,093,315,584 B (2.8809 GiB) of that, which is 19.92% of the resident total and 24.62% of
the expert pool. Composed: 12,433,591,808 B = 11.5797 GiB, which fits one 3090 Ti with 11.9703 GiB
of headroom. Across variants the composed resident figures are IQ2_S 10.0459 GiB, Q2_K_XL 10.8270,
IQ3_XXS 11.5797, IQ3_S 12.3741. The streamed table is separate and identical across variants:
40,960,917,504 B at BF16, 11,520,258,048 B at IQ4_NL.

**Per-token streaming cost, corrected for head count.** `PLE_N_HEADS = (NGRAM_SIZE - 1) *
HEADS_PER_NGRAM = 16`, which is 8 bigram-prefix heads plus 8 trigram heads flattened to 16 x 128 =
2048 = n_embd, and `ple_reader.hpp:3` states "A token needs 16 rows on 16 different pages". So the
per-token gather is 16 rows: 1,152 B at IQ4_NL against 4,096 B at BF16, a 3.5556x reduction. The
figure of 8 heads used in an earlier draft was the trigram half only.

**What quantizing the table buys, and what it does not.** It buys streaming bytes per lookup,
3.5556x fewer, and page-cache or `--ple-io ram` footprint, 38.1478 GiB down to 10.7291 GiB, a
27.4187 GiB saving against 91 GiB of host RAM. It buys no VRAM capacity at all. It also does not
change the binding constraint, which is SSD read latency at one 4 KiB page per row: the read count
per token stays 16 regardless of the table's bit width, and the reader carries a keep-alive
specifically because "some SSDs drop into a power state after ~250 ms without a command and stall
the next reads 50-150 ms" (`ple_reader.hpp:76-81`).

**A mechanical guard now enforces this, because prose had already failed.** `scripts/resident_budget.py`
is the single authority: `is_resident("per_layer_token_embd.weight")` is False, while the per-block
PLE tensors at `blk.1` correctly classify as resident, since only the n-gram table is streamed.
`scripts/check_resident_budget.py` runs inside `just quality` as the `resident-budget` entry and
enforces five rules: D1 a new artifact that names the table must carry a machine-readable
`strata_resident_budget` declaration, D2 a streamed tensor may not appear in `resident_terms`, D3
`resident_total_bytes` must be the sum of its own resident terms, D4 `total_bytes` must equal the
resident total plus the streamed terms, D5 a declaration that names the table must classify it in
`streamed_terms`. `scripts/tests/test_check_resident_budget.py` holds thirteen tests including the
negative proofs, and the guard was proven to fire by stripping the declaration from this entry's
own evidence file, which produced exactly one D1 violation. The thirty-one artifacts that predate
the guard are grandfathered for D1 only, so the gate could be introduced without rewriting history;
the blind spot is that new bad arithmetic appended to one of those files is not caught by D1.

**Non-claims.** No quantization, forward pass, build or hardware measurement ran; every figure is
arithmetic over the four literal allocation files, the Unsloth shard headers and `ggml-common.h`
block sizes. The streaming proof is read from source, not from a live run, and a runtime flag can
change the I/O mode. Whether `--ple-io ram` is worth 11.52 GiB of the 91 GiB host RAM is unmeasured.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight", "bytes": 11520258048}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953849856
  }
}
```

## 2026-12-09 — Measured SSD streaming: it is ideal on NVMe and wrong on rotational, and the guard now checks history by content

The previous entry said SSD read latency is the binding constraint and left `--ple-io ram` as an
open question. Our own records already answer it, with two head-to-heads on this host and
opposite winners, and the previous entry's framing was too simple.

**Head-to-head A, Flash-Next table, root NVMe.** `evidence/qwen-b550-longrun-256k.json:22-57`:
`--ple-io direct` prefilled 4,059.5 tok/s and decoded 117.1 tok/s; `--ple-io ram` spent 18.2 s
locking the 28.8 GiB table, then prefilled 2.52× slower at 1,609.2 tok/s and decoded 1.89× slower
at 61.9 tok/s. The stated cause is not read speed, it is eviction: locking 28.8 GiB on a 91 GiB
host "evicts the page cache the expert arena and the table themselves are read through"
(`:62`). The receipt's own limit is that it is one run each with a warm cache and "does not
establish the crossover point for other hosts, table sizes, or cold-cache starts" (`:117`).

**Head-to-head B, Qwen4-35B table, rotational disk.** `loc-infra/evidence/2026-12-03-qwen4-35b-b550-eval.md:388-397`:
on the same host and the same 10,026-token request, `--ple-io ram` prefilled 4,578.9 tok/s and
decoded 116.8 tok/s against the direct baseline's 3,653.9 and 29.2, which is 25% faster prefill and
4× faster decode, because it "removes the rotational-disk random reads from the token path".

**So the rule is the medium and the table's size against free RAM, not a property of streaming.**
Streaming is right when the table sits on an NVMe-class SSD and locking it would evict the page
cache the rest of the model is read through. It is wrong on a rotational disk, where the engine
already warns that direct reads "can stall a prompt for minutes (#605)" and where `setup.py:5655-5662`
switches to `--ple-io ram` on its own. Our two records do not reconcile themselves: the same
loc-infra file recommends making `--ple-io ram` the default for this host at `:399` and calls it "a
measured pessimization on this host" at `:421`. The 11.5 GiB Qwen4-35B table on the root NVMe has
no head-to-head at all, so for that specific combination the question is still open.

**The expert arena is a separate axis and behaves the opposite way.** On the expert path residency
wins monotonically: `docs/UNSLOTH_Q4.md:160-163` measures 5.1-5.2 tok/s at a 24 GiB budget against
7-8.5 tok/s at 40 GiB, with SSD reads per verify round falling from 2.2 GB to 1.1 GB. That is
`--resident-budget-gib`, a host-RAM expert budget, and it is unrelated to the n-gram table.

**The guard no longer trusts whole files.** `scripts/check_resident_budget.py` replaced the
31-path `GRANDFATHERED` frozenset with a frozen per-violation content baseline at
`scripts/resident_budget_baseline.json`, 63 entries keyed by `sha256(path, "D1", normalized unit)`.
A historical unit is exempt only while its exact text still hashes to a recorded digest, so an
unrelated edit elsewhere in the same file changes nothing while a reworded or newly appended
paragraph produces a new digest and must declare its terms. There is deliberately no flag that
regenerates the baseline: an agent must not be able to rubber-stamp a violation. Units are split
into fenced blocks, table rows, bullet items and paragraphs, and whitespace is normalized, so a
line re-wrap does not change a digest.

**A second blind spot closed.** `rb.find_declarations(text, path)` used to accept a declaration
anywhere in a file, so one declaration at the top of this append-only work log would have exempted
every future entry. Declarations are now scoped to their enclosing heading section via
`section_bounds` and `declarations_in_section`, so a new `## ` section needs its own declaration.

**A third closed.** `declaration_errors` guarded D3 and D4 on `isinstance(value, int)`, which
silently skipped validation for floats, bools and numeric strings. `_as_int` now coerces exact
numeric strings, rejects floats that are not whole numbers, rejects bools outright, and reports a
missing total as D3 or D4 rather than skipping it.

**Honest limits.** A paragraph appended *inside* an already-declared section is still not caught,
because the section-level declaration covers it; a new `## ` section is caught, which is the normal
append-only case. Alias evasion still passes: a total that calls it "the 10.73 GiB shard-2 table"
uses none of the five watched aliases. A declaration can name streamed bytes under a euphemism and
pass D2. Artifacts outside `evidence/` and `docs/` are not scanned. And the `311 -> 1,575 us per
token` figure at `include/strata/kernels/ngram.hpp:154` cites a bench directory that exists in
neither the tree nor git history, so it is a comment without a receipt.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight", "bytes": 11520258048}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953849856
  }
}
```

## 2026-12-08 - The KV cold tier on lane A: the absent-group fix, the stated VRAM reserve, and what the store did not see

**The failure.** On B550 lane A (GPU 0, RTX 3090 Ti), with Qwen4-35B-A3B Q4_K_M,
`--max-context 1048576` and `--kv q4_0`, a run with `--kv-tier` and the default
`--vram-reserve-mib` of 700 ended with 401 MiB of VRAM free. A short request returned HTTP
400 with the body `kv file store: the group is absent`; a longer request returned HTTP 503 and
the engine exited. The tier-off run at the same default reserve ended with 404 MiB free, so
the reserve problem was a card problem and not a tier problem.

**The mechanism behind the reserve.** The reserve defaults to 700
(`src/program/generate.cpp:650`) and the engine also tracks whether it was stated at all
(`o.vram_reserve_given`, `src/program/generate.cpp:2601`). When it is not stated and
`--expert-cache auto` does not fit, the auto-sizing path lowers the reserve until the cache
fits, down to 300 MiB (`kSmallReserveMib`, `src/program/generate.cpp:6090`; the shrink at
`6093-6107`). The headroom a streamed layer frees is handed to expert slots, so the run ends
with far less free VRAM than the default reserve names. An explicit reserve pins the number.
Arithmetic over the measured rows: 896 - 700 = 196 MiB of extra reserve bought
599 - 401 = 198 MiB of free VRAM at load, and 832 - 700 = 132 MiB bought 533 - 401 = 132 MiB.
The gap between the load figure and the post-request figure is the request's own transient
use, 599 - 522 = 77 MiB at the 896 MiB reserve.

**The crash cause and the code fix.** The store's `the group is absent` message
(`src/core/kv_file_store.cpp:308`) is not a failure: an absent group was never published, so
there is nothing to read back and nothing to refuse. The coordinator already modeled that
(`kv_error_is_absent_group`, `include/strata/core/kv_coordinator.hpp:178-181`;
`KvTierCoordinator::load_group` returning `KvReadOutcome::kAbsent` and counting
`l2_cold_misses`, `src/core/kv_coordinator.cpp:400-412`), but the serving hook called the
boolean read and failed the whole window on it. The hook now treats an absent group as a cold
miss, clears the error, scatters nothing and continues on the engine's pinned host copy
(`src/core/kv_tier_hooks.cpp:234-246`). The absence is structural, not exceptional: the
prompt path writes K/V outside the tier hooks, so the first decode resolve names a group the
store never saw. The second fix is the session identity, which was a random draw per process
and therefore made every process a different session that truncated and rewrote the store; it
is now an FNV-1a hash over the stable tuple, the store path, the model's K/V geometry and the
K/V format (`src/program/generate.cpp:5254-5269`,
`include/strata/core/kv_coordinator.hpp:56-88`). `l2_cold_misses` is the new counter that
records "the tier had nothing to give" and it is printed in the tier's report line
(`src/core/kv_tier_session.cpp:172-184`). The third fix is the preflight,
`scripts/check_kv_tier_config.py`, which exits 0 when every rule holds and 1 with one
`FAIL kv-tier-config: <path>:<rule> <message>` line per violation: R1 `--kv-resident` of at
least 20480 cells with the tier on, R2 an explicit `--vram-reserve-mib` of at least 512 MiB,
R3 an absolute dedicated tier subdirectory with no `..` and no mount root, R4
`--kv-tier-l1` of at least 1 when present, R5 no `--batch` above 0 and no layer split, and
R6 no duplicated engine flag. `python3 scripts/check_kv_tier_config.py --self-test` exits 0
with 13 contract cases passing. R2's floor is 512 MiB and lane A needed 896 MiB, so the rule
catches the missing reserve and does not pick the reserve for a card.

**The measured trade-off.**

| Run | `--vram-reserve-mib` | `--kv-tier` | Free VRAM (MiB) | Request | Result |
| --- | ---: | --- | ---: | --- | --- |
| before | 700 (default, unstated) | on | 401 | short | HTTP 400, `kv file store: the group is absent` |
| before | 700 (default, unstated) | on | 401 | longer | HTTP 503, the engine exited |
| before | 700 (default, unstated) | off | 404 | not run | the reserve fix applies with the tier off too |
| after | 896 | on | 599 at load, 522 after the worst request | 2052 tokens | HTTP 200 in 2.94 s |
| after | 896 | on | as above | 20052 tokens | HTTP 200 in 9.58 s |
| after | 896 | on | as above | repeat of the 20052-token request | 20047 of 20052 tokens reused in 0.36 s, no warning |
| after | 832 | on | 455 to 533 after the requests | the same requests | the engine warned |

The trade is VRAM for headroom: an explicit reserve of 896 MiB cost about 196 MiB of
allocatable VRAM against the unstated default and left 599 MiB free at load, with the worst
request leaving 522 MiB and no warning. At 832 MiB the reserve was 64 MiB cheaper and the
engine warned.

**What the store saw, and what it did not.** The L2 store ended with 10 files of 156 B each:
headers, no payload. The resident window holds 32K tokens and the longest request was 20052
tokens, so nothing was evicted out of the window and nothing was published. The tier did not
engage on this lane. The 0.36 s repeat is the server's prompt cache: the response's
`prompt_tokens_details.cached_tokens` reports 20047 of 20052, and the engine's prompt line
reports `20047 reused + 5 read in 41 ms`. The **warm prefill handoff**, `--role
prefill|decode`, is a separate mechanism that this lane test did not exercise. Its own
acceptance receipt, `build/reports/disagg-acceptance/receipt.json` on B550, passed on
2026-12-05: 66321276 bytes restored, restore 82.1 ms, 19 of 19 prompt tokens reused, and
time to first token 56.3 ms against a 736.4 ms control. The tier is a device-level store of
K/V that the resident window dropped; the handoff is a process-level prefill-to-decode
handoff. The 0.36 s belongs to neither.

**The residency split is the measurable win.** With the L2 store empty, the same lane and
the same 896 MiB reserve still measured `--kv-resident 32768` faster than the tier-off
config: at 3052 tokens, cold prefill 2791 ms at 1093.4 tok/s against 4234 ms at 720.8 tok/s,
and warm decode 117.8 against 99.0 tok/s; at 20052 tokens, cold prefill 9196 ms at 2180.5
tok/s against 13225 ms at 1516.2 tok/s, and warm decode 109.4 against 90.9 tok/s. The expert
hit rate rose with the larger cache (92.9/97.7 against 93.9/92.9 at 3052, and 93.1/97.6
against 69.9/88.4 at 20052). The benefit is the K/V allocation moving to 5.63 GiB of pinned
host RAM so the expert cache can grow, not the cold tier's L2 reads.

**Revision and dirty state.** The three code fixes and the preflight script are uncommitted
in the working tree at revision `f51f4551fb`; this entry records them as they stand on disk,
not as a shipped revision. The documentation change itself was verified with
`python3 scripts/check_docs.py` (exit 0) and `git diff --check` (exit 0).

**Non-claims.** No tier hit rate and no tier-resumed time to first token: the store never
held a group, so the L2 path is unmeasured under a real cold read on this lane, and the
56.3 ms time to first token belongs to the handoff. No lane B change: nothing here was run,
changed, or measured on lane B. The role split is uncommitted on B550, so the handoff is
cited by its acceptance receipt and not by a revision. The warning at the 832 MiB reserve is
not attributed to a specific message, because the engine's own LOW branch needs under 256
MiB free (the 256 MiB threshold at `src/program/generate.cpp:10798`, the LOW message at
`src/program/generate.cpp:10814-10816`). The 503 and the engine exit are not attributed to
one mechanism: the record shows a longer request failing on a run with 401 MiB
free and the engine exiting, and it does not separate the absent-group refusal from the
exhausted headroom. The remote commands' shell exit codes were not captured; the record
carries HTTP statuses instead.

## 2026-12-09 — Which drive the n-gram table actually sits on, and a manifest so it is never ambiguous again

The question was "did we put it on the Optane drive or the NAND flash drive?" The answer is
neither, so the name is not the device, and the reason it was hard to answer is the defect this
entry closes.

**There is no true Optane on this host.** The part branded "P4800X" is a write-intensive TLC flash
SSD: model `ET000750KWJTF`, serial `PHKS826300DP750BGN`, IEEE OUI `0x5cd2e4 (Intel Corporate)`,
capacity 750,156,374,016 bytes, and its own recorded media line reads "Triple-Level Cell flash, not
3D XPoint" (`evidence/b550-p4800x-device-identity-2026-10-20.json:7-15`,
`docs/OPTANE_KV_TIER.md:13-27`). The name collides with Intel's 3D XPoint Optane DC 4800X family.
It holds only Strata's KV and session tier at `/mnt/optane/strata-sessions`; **no model artifact
sits on it.**

**The two head-to-heads ran on different devices, and neither was the P4800X.**

| head-to-head | device | model | serial | rotational |
|---|---|---|---|---|
| A, FlashNext `--ple-io direct` vs `ram` | root NVMe `/dev/nvme0n1p2` at that timestamp | `CT4000P3PSSD8` | `2429E8BBB72E` | no |
| B, Qwen4-35B `--ple-io direct` vs `ram` | `/dev/sda1`, mounted `/mnt/resmp-24tb` | `ST24000DM001-3Y7103` | `ZXA0LXNV` | **yes** |

A is proved by `evidence/qwen-b550-longrun-256k.json:118`, "the host's root NVMe was used as-is".
B is proved as to medium class by `loc-infra/evidence/2026-12-03-qwen4-35b-b550-eval.md:397`,
"removes the rotational-disk random reads from the token path"; the device itself is an inference
from `:31`, which stages the model "into the B550 HF cache on `/mnt/resmp-24tb`", plus the mount
table. No receipt names a serial, which is precisely the gap.

**The 24 TB is a USB-attached rotational disk.** `lsblk` reports the bridge identity, model
"Sabrent Disk Dev" with bridge serial `0000V2993TP6`, and the drive behind it is
`ST24000DM001-3Y7103` with serial `ZXA0LXNV`, ROTA 1. That is the medium the currently served
Qwen4-35B UD-Q4_K_M shard 2 streams from: 11,520,258,048 B of `per_layer_token_embd.weight`, read
as 16 unbuffered 4 KiB pages per token, from a rotational disk behind a USB bridge. At the measured
204 IOPS and 4.9 ms per random 4 KiB read for that device, that is the pathological case the engine
warns about at `docs/DETAILS.md:1521` and `setup.py:5655-5662`, and it is why `--ple-io ram` won
head-to-head B by 4× on decode.

**A units correction while here.** The FlashNext table is 320,001,536 rows × 90 B = 28,800,138,240 B
= **28.80 GB = 26.82 GiB**. Several receipts write "28.8 GiB", a GB/GiB slip. The 35B table is
11.52 GB = 10.73 GiB.

**A manifest now makes the device a required field.** `scripts/storage_device_manifest.json` holds
one entry per physical block device, keyed by a stable name rather than a `/dev` path, because the
enumeration is not stable: the P4800X was `/dev/nvme1n1` before the 2026-10-20 reboot and
`/dev/nvme0n1` after it, with the root NVMe moving the other way
(`evidence/b550-p4800x-device-identity-2026-10-20.json:46`). Each entry carries model, vendor,
serial, capacity, interface, `media_class`, `rotational`, observed mounts and device nodes, plus a
`retired_names` list. The fourth entry, `b550-usb-enclosure` (`J9X101N`), is deliberately recorded
as `identity.status: unestablished` because `lsblk` reports no serial for it.

`scripts/storage_device.py` is the library and `scripts/check_storage_device.py` the check, wired
into `just quality` as the `storage-device` entry. Six rules: D1 a unit that states a storage metric
and names a medium must carry a `strata_storage_measurement` declaration in its own section; D2 the
`device_key` must exist in the manifest; D3 it must resolve to an established identity; D4
`media_class` and `rotational` must agree with the manifest; D5 a device must not be called by a
retired name, which is what catches "the Optane drive"; D6 the manifest itself must be well formed.
The detector was calibrated against the live corpus in four passes rather than asserted: the final
rule set finds 40 historical units across 19 files, of which 2 are GPU-bound records where a storage
word appears incidentally, both carried by a frozen 40-entry content-digest baseline at
`scripts/storage_device_baseline.json`. Residual false-positive rate on the existing corpus is
therefore 2 files in 130, and every future failure is a genuine new claim that named no device.

**Non-claims.** No live probe of B550 storage was taken in this turn; the worker's sandbox denied
every socket, so the device table is assembled from recorded captures dated 2026-10-18, 2026-10-20
and 2026-11-20, and the P4800X's present presence is unverified because the 2026-11-20 partial
capture does not list it. The `--ple-gguf` pointer value for the Qwen4-35B serving run is not
recorded anywhere, so which file that run actually streamed is inferred, not proved. The detector's
2-file residual is measured, not zero. A claim that states a metric without naming any medium, or
that names a device by a euphemism absent from `retired_names`, still passes.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight", "bytes": 11520258048}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953849856
  },
  "strata_storage_measurement": {
    "device_key": "b550-hdd-24tb",
    "media_class": "hdd-rotational",
    "rotational": true,
    "metric": "random_4k_read_iops",
    "pattern": "fio random 4 KiB, queue depth 1, direct_io",
    "role": "the medium the currently served 35B shard-2 table streams from"
  }
}
```


## 2026-12-09 (correction) — Live B550 verification proves ET000750KWJTF is 3D XPoint Intel Optane DC P4800X, superseding the 2026-10-20 reseller-listing misattribution

The 2026-10-20 device-identity note (`evidence/b550-p4800x-device-identity-2026-10-20.json`) and
the preceding entry's "no true Optane on this host" claim are **false and superseded**. The
preceding entry's findings about where prior model runs staged their shards remain unaffected
(FlashNext on `b550-root-nvme-4tb` `CT4000P3PSSD8`, Qwen4-35B on `b550-hdd-24tb`
`ST24000DM001-3Y7103`, and no model artifact on `/mnt/optane`), but B550's `/mnt/optane` device
**is** genuine 3D XPoint Optane.

**Live silicon identity and physical discriminator (`ssh b550-zt`, 2026-12-08).**

- `lspci -nn` on B550 reports `05:00.0 Non-Volatile memory controller [0108]: Intel Corporation NVMe Datacenter SSD [Optane] [8086:2701]` with `Subsystem: Hewlett Packard Enterprise Device [1590:025c]`. Sysfs confirms `/sys/class/nvme/nvme0` is `ET000750KWJTF`, serial `PHKS826300DP750BGN`, firmware `4ICSHPK3`, `vendor=0x8086`, `device=0x2701`, single 18.00 W power state (no APST), `write_cache=write-through`, and `smartctl -x` reports `1%` used after `1.50 PB` written and `52,336` power-on hours.
- Side-by-side 4 KiB `O_DIRECT` `fio` (`libaio`, 256 MiB temporary scratch file, 5 s) cleanly splits 3D XPoint from the B550 root NAND NVMe (`CT4000P3PSSD8`, PCI `c0a9:5421`, `/`):
  - **QD1 4 KiB random read**: `ET000750KWJTF` (`b550-p4800x-750g`) measured **59,363 IOPS, 13.22 us mean, 12.99 us p50, 18.56 us p99, 44.29 us p99.99** versus `CT4000P3PSSD8` (`b550-root-nvme-4tb`) at **16,463 IOPS, 56.85 us mean, 56.58 us p50, 59.65 us p99, 667.65 us p99.99** (4.35x faster p50, 15.1x lower p99.99).
  - **QD1 4 KiB random write**: `ET000750KWJTF` measured **14.80 us mean / 14.40 us p50** (symmetric with read on write-through 3D XPoint).
  - **QD16 70/30 mixed random read/write**: `ET000750KWJTF` held symmetric **93.32 / 93.30 us** mean read/write latency with **104.96 us p99 / 150.53 us p99.99** versus `CT4000P3PSSD8` at **246.78 us p99 / 2,211.84 us p99.99** (14.7x lower read tail under concurrent write).

**How the falsehood entered the tree.** On 2026-10-20 (commit `1f77eaa65`, rollout `01a159ac:6438-6535`), `nvme id-ctrl` failed (`nvme: command not found`), `smartctl -x` printed no media field, and the agent never ran `lspci -nn` or a QD1 4 KiB `fio` probe. Instead it fetched a single third-party reseller listing (`servertechcentral.com`) that auto-filled "Triple-Level Cell" and "10 DWPD", recorded it as "two independent reseller listings", and wrote "not 3D XPoint". On 2026-12-08, a second agent without B550 network access laundered that stale JSON into a `"verified"` receipt claim and added `"Optane"` and `"3D XPoint"` to `retired_names` in `scripts/storage_device_manifest.json`.

**Mechanical prevention added to the storage-device guard.** `scripts/storage_device_manifest.json` now separates block-device `identity` from empirical `media_identity` (`status: measured | unverified`). `scripts/storage_device.py` rule D6 rejects: (1) any specific solid-state `media_class` (`3d-xpoint`, `flash-tlc`, `flash-mlc`, `flash-qlc`) or non-empty `retired_names` without `media_identity.status == "measured"` backed by `primary_id`, `evidence`, and a numeric QD1 4 KiB random-read latency discriminator; (2) mislabeling Intel Optane PCI IDs (`8086:2700`/`2701`/`2702`) as non-`3d-xpoint`; and (3) retiring `"Optane"` or `"3D XPoint"` unless the measured QD1 4 KiB random-read latency is >= 30 us. `b550-p4800x-750g` is corrected to `3d-xpoint`, `b550-root-nvme-4tb` to honest `flash-3d-nand` (since TLC vs QLC was not split by an SLC-exhaustion test), and `b550-usb-enclosure` to `unknown` / `unverified`. Full live probe evidence is in `evidence/b550-p4800x-optane-live-verification-2026-12-08.json`.

```json
{
  "strata_storage_measurement": {
    "device_key": "b550-p4800x-750g",
    "media_class": "3d-xpoint",
    "rotational": false,
    "metric": "qd1_4k_randread_latency_us",
    "pattern": "fio --bs=4k --direct=1 --ioengine=libaio --iodepth=1 --rw=randread",
    "role": "live 3D XPoint vs NAND media-class discriminator on B550"
  }
}
```

## 2026-12-09 — Qwen4-35B moved off the rotational USB HDD onto the Optane, and the media class was established by probe rather than by listing

The user was looking at the drive and it is an Optane. It is. The claim that it was not came from a
reseller listing, not from a probe, and it was wrong. This entry records the live probe, the
migration, and the amendment of the records that carried the falsehood.

**Live silicon identity.** `lspci -nn` on B550 reports `05:00.0 Non-Volatile memory controller
[0108]: Intel Corporation NVMe Datacenter SSD [Optane] [8086:2701]`. Sysfs agrees:
`/sys/class/nvme/nvme0` is `ET000750KWJTF`, serial `PHKS826300DP750BGN`, firmware `4ICSHPK3`,
`vendor=0x8086`, `device=0x2701`. `smartctl -i /dev/nvme0` reports PCI vendor `0x8086`, vendor
subsystem `0x1590`, IEEE OUI `0x5cd2e4 (Intel Corporate)`, NVMe version `<1.2`, a single supported
power state at 18.00 W with no APST, SMART health PASSED, Critical Warning `0x00` and Available
Spare 100%.

**The physical discriminator, run side by side on this host.** QD1 4 KiB `O_DIRECT` random read,
`fio --ioengine=libaio --iodepth=1 --bs=4k --rw=randread --direct=1`:

| device | PCI id | mean | p50 | p99 | IOPS |
|---|---|---|---|---|---|
| `ET000750KWJTF` on `/mnt/optane` | `8086:2701` | **13.27 us** | 12.99 | 18.82 | **59,094** |
| `CT4000P3PSSD8` on `/` | `c0a9:5421` | 57.73 us | 57.60 | 60.16 | 16,204 |
| `ST24000DM001-3Y7103` on `/mnt/resmp-24tb` | USB | 3,676.72 us | 3,260.42 | 9,371.65 | 271 |

13.27 us sits in the 3D XPoint range of 10-15 us, and the same host's NAND measured 57.73 us on the
identical probe, so the classes are physically separated rather than asserted. A concurrent
agent's independent probe on the same host with the same flags measured 59,363 IOPS / 13.22 us
mean / 12.99 us p50 for the Optane and 16,463 IOPS / 56.85 us mean for the NAND
(`evidence/b550-p4800x-optane-live-verification-2026-12-08.json`).

**Where the falsehood came from, now on the record.** The 2026-10-20 device-identity note
(`evidence/b550-p4800x-device-identity-2026-10-20.json:27`) took the media from "two independent
reseller listings for the same SKU give TLC, 10 DWPD, 575K/580K IOPS"; it never ran `lspci -nn` or
a latency probe, and it wrote "not 3D XPoint". A later agent without B550 socket access read that
stale JSON, promoted it into a verified receipt claim, and codified "Optane" and "3D XPoint" into
`retired_names` in the storage manifest, which is what turned a bad listing into a load-bearing
rule. Three tracked records still asserted the falsehood and are now amended in place with the
original wording retained and marked retracted: the device-identity note, the cold-KV receipt and
the KV implementation receipt. The manifest itself, the `media_identity` schema and the D6
guard that refuses a media class without a measured discriminator were corrected in commit
`c01d21823` by the concurrent agent.

**The move.** Qwen4-35B was serving from `/mnt/resmp-24tb`, which is a rotational USB-attached
drive. Both serving shards were copied to `/mnt/optane/models/Qwen4-35B-A3B/`: the trunk
`--native` shard at 23,664,328,800 B and the `--ple-gguf` PLE n-gram table shard at
11,520,258,240 B. Each copy was verified by sha256 against its source, with the source and
destination hashes equal: `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76` for
the trunk and `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` for the table.
`server.json` and `server-b.json` were repointed with the originals kept as
`*.pre-optane-move`, and both lanes were restarted.

**Proof that the new path is what is serving.** The engine's own start line reads
`[strata] 2026-12-08 00:55:02 engine started: ... --native /mnt/optane/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --ple-gguf /mnt/optane/models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf ...`.
Both lanes report `active` with `NRestarts=0` and `ExecMainStatus=0`, `/health` returns 200 with
`loaded: true` on 18081 and 18082, and a real chat completion returned `PONG` at 199.1 tok/s
prefill and 78.2 tok/s decode. The two HDD blobs were then deleted, and the lane answered `PONG`
again, so the serving path no longer depends on the HDD at all.

**Non-claims.** No controlled A/B of decode throughput between the HDD and Optane placements was
run; the rates above are single samples on the Optane placement. The `--ple-io ram` setting was
not changed, so whether direct reads from a 13 us Optane beat locking the table into host RAM is
still an open measurement. The offline artifacts, the 106 GB BF16 source, the 76 GB MXFP4 build
and the 2.3 GB scratch directory, were still being copied when this entry was written, and they
are not yet removed from the HDD.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight", "bytes": 11520258240}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953850048
  },
  "strata_storage_measurement": {
    "device_key": "b550-p4800x-750g",
    "media_class": "3d-xpoint",
    "rotational": false,
    "metric": "qd1_4k_randread_latency_us",
    "pattern": "fio --ioengine=libaio --iodepth=1 --bs=4k --rw=randread --direct=1",
    "role": "the medium Qwen4-35B now serves from"
  }
}
```

## 2026-12-09 (corrections and measurement) — `--ple-io direct` is a throughput wash on the Optane and releases the pinned n-gram table; five record defects corrected

This entry retracts two now-false placement claims, corrects five record defects found by a read-only
audit, and closes the open `--ple-io` measurement that the previous entry named.

**Retraction of the "no model artifact on `/mnt/optane`" clauses.** The 2026-12-09 correction entry
above states that its findings "remain unaffected (FlashNext on `b550-root-nvme-4tb` `CT4000P3PSSD8`,
Qwen4-35B on `b550-hdd-24tb` `ST24000DM001-3Y7103`, and no model artifact on `/mnt/optane`)". The
last clause is **false and superseded**: Qwen4-35B now serves from `/mnt/optane/models/Qwen4-35B-A3B/`
on `b550-p4800x-750g`, and the offline BF16 and MXFP4 copies were moved there too. The earlier entry's
"no model artifact sits on it" is superseded by the same fact. Those two clauses were written before
the move and were never explicitly retracted; they are now.

**The `--ple-io` A/B (the open measurement from the previous entry).** Both lanes were restarted with
`--ple-io direct` and compared against their previous `--ple-io ram` setting on an identical
4,378-token prompt with 128 generated tokens, three samples each on lane B, no prefix reuse.

| Measure | `ram` (mmap + mlock) | `direct` (unbuffered pread) |
| --- | --- | --- |
| engine PLE probe | n/a (table locked) | lane B `331705 rows/s`, lane A `348489 rows/s` |
| prefill, 4,378 tok | 3951.9 tok/s | 4132.1 tok/s |
| decode, 128 tok | 132.5 tok/s | 121.7 tok/s (130.9 excluding one cold first sample) |
| engine RSS | 31.84 GiB | 21.21 GiB |
| host `Mlocked` | 11258644 kB | 8388 kB |
| host `MemAvailable` | 35 GiB | 46 GiB |

The engine's own threshold for "slow" is `kSlowRowsPerS = 15000.0` (`src/program/generate.cpp`), and it
printed `(fine)` for both lanes, so the n-gram reads are no longer on the critical path at all. On the
rotational HDD the same probe measured `469 rows/s`; the move to 3D XPoint is a ~700x change in the
table's random-read rate, which is exactly why `--ple-io ram` was needed before and is not now.
Throughput is a wash inside run-to-run noise, and the real difference is memory: `direct` releases
10.6 GiB of pinned resident set per lane and turns the 11.52 GiB table from unevictable into ordinary
reclaimable page cache. The decode column is noisy because the first sample after each restart is cold
(expert cache empty); excluding it, direct is within 1.2% of ram. Both lanes answer `391` to 17 x 23
after the switch, so the change is not correctness-visible. Both lanes now run `--ple-io direct`.

**Five record defects corrected (audit C1-C5).**
- C1: `evidence/b550-p4800x-optane-live-verification-2026-12-08.json` listed a
  `...attribution-2026-12-08.json#no_true_optane` anchor under `supersedes` that no longer existed; the
  anchor was dropped and the citation now names the file.
- C2: three non-claims in `evidence/qwen4-35b-storage-device-attribution-2026-12-08.json` asserted that
  no live probe had been taken, that the P4800X was unverified, and that the `--ple-gguf` pointer was
  unrecorded. All three were false as of the live probe; they are now marked `[SUPERSEDED 2026-12-08: ...]`
  with the original text retained.
- C3: five places called the root NAND `CT4000P3PSSD8` "TLC". The manifest records it as `flash-3d-nand`
  with "TLC vs QLC not empirically split by SLC-exhaustion test", so a specific NAND media class was
  being asserted without a discriminator. They now read "3D NAND NVMe (TLC vs QLC not empirically split)".
- C5: `scripts/storage_device_manifest.json` cited `loc-infra/inventory/verified.yaml:253-262` and
  `:264-276`. Those line numbers resolve only against loc-infra's **uncommitted** working tree, and the
  `b550-nvme-vm-images` entry does not exist at loc-infra HEAD at all. The first citation now names the
  entry (`#resmp-24tb-media`, present at both HEAD and the working tree); the second was dropped in
  favour of the in-repo live-verification receipt.

**Also fixed.** `evidence/qwen4-35b-optane-move-2026-12-08.json` said the PLE table locks in 18.2 s; on
the Optane the engine reports `PLE table locked in RAM (--ple-io ram) in 0.7 s`. The 18.2 s figure was
the HDD, not the table.

**Non-claims.** This A/B is three samples per setting on one lane plus a cold-sample caveat, not a
controlled many-run benchmark; it is sufficient to show the two settings are within noise and that the
probe clears the engine's threshold by 22x, and it is not a decode-throughput benchmark. No claim is
made about prefill/decode disaggregation, two-GPU tensor parallelism, or RCO quality. The `direct`
setting keeps the table out of the process working set but does not stop the OS page cache from holding
it; the measured `MemAvailable` gain reflects the released mlock, not a guaranteed eviction.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight, the n-gram table read with --ple-io direct", "bytes": 11520258240}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953850048
  },
  "strata_storage_measurement": {
    "device_key": "b550-p4800x-750g",
    "media_class": "3d-xpoint",
    "rotational": false,
    "metric": "qd1_4k_randread_latency_us",
    "pattern": "fio --ioengine=libaio --iodepth=1 --bs=4k --rw=randread --direct=1",
    "role": "the medium Qwen4-35B serves from, whose direct-read probe cleared the engine threshold at 331705 and 348489 rows/s"
  }
}
```

## 2026-12-09 — HDD duplicates of Qwen4-35B removed after independent full-tree verification

The three remaining Qwen4-35B trees on the rotational USB HDD `/mnt/resmp-24tb` (`/dev/sda1`, 21.8 T,
`ROTA=1`) were deleted after a read-only worker verified each against its Optane counterpart by
per-file sha256 over the whole tree.

| HDD tree | bytes | files | verdict | Optane counterpart |
| --- | --- | --- | --- | --- |
| `hf-weights/Qwen_Qwen4-35B-A3B` | 113,675,754,241 | 168 | `EXACT_MATCH` (empty diff, tree digest `0d707acd…`) | `/mnt/optane/hf-weights/Qwen_Qwen4-35B-A3B` |
| `qwen4-35b-a3b-mxfp4` | 81,298,611,563 | 80 | `EXACT_MATCH` (empty diff, tree digest `a78d63fd…`) | `/mnt/optane/builds/qwen4-35b-a3b-mxfp4` |
| `archives/b550-ssd-2026-10-26/home/strata-scratch/qwen4-35b.pre-optane-move` | 2,374,968,046 | 524 | `MISMATCH`, 2 of 524 files | `/mnt/optane/strata-scratch/qwen4-35b` |

Total reclaimed: 197,349,333,850 B apparent (183.78 GiB), 197,351,751,680 B allocated.

The only mismatch was the two live-appending service logs, `engine.log` (821,799 B, sha256
`0f68067c…`) and `engine-b.log` (325,239 B, sha256 `ae38255e…`), where the HDD side was the frozen
pre-move snapshot and the Optane side is the live tree the running lanes append to. Both were copied
to `/mnt/optane/strata-scratch/qwen4-35b/pre-optane-move-logs-2026-12-08/` before deletion, so the
inverse of this step is a copy back.

The two serving GGUF shards were moved rather than copied, so they exist only on the Optane and match
the recorded references exactly: trunk `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76`
(23,664,328,800 B) and PLE table `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`
(11,520,258,240 B).

**Pre-deletion open-file check.** Immediately before the delete, each of the three candidate paths
returned `fds=0 maps=0` across `/proc/[0-9]*/fd`, `/proc/[0-9]*/map_files` and `/proc/[0-9]*/maps` under
`sudo`, and both lane engines returned `grep -c resmp-24tb /proc/<pid>/maps` = 0. A fleet-wide count of
25 handles on `/mnt/resmp-24tb` was all `transmission-daemon` (PID 2078) holding unrelated torrent
media under `torrents/downloads/`, none of it inside a candidate tree; the count is reported here so a
later reader does not mistake it for a model handle.

**Post-deletion check.** `/home/kearm/strata-scratch/qwen4-35b` still resolves to
`/mnt/optane/strata-scratch/qwen4-35b`; both units report `active` with `NRestarts=0`; both lanes answer
`391` to 17 x 23 with `finish_reason: stop`; `/mnt/resmp-24tb` is at 7.4 T used of 22 T.

**Non-claims.** The pre-deletion fd sweep ran as user `kearm` for the unprivileged pass and under
`sudo` for the path-precise pass; fds belonging to other users' processes are only covered by the
`sudo` pass, which is the one that returned zero. The deletion frees space on the HDD but does not
change what the lanes serve, because they were already reading from the Optane.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight, the n-gram table read with --ple-io direct", "bytes": 11520258240}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953850048
  },
  "strata_storage_measurement": {
    "device_key": "b550-hdd-24tb",
    "media_class": "hdd-rotational",
    "rotational": true,
    "metric": "qd1_4k_randread_latency_us",
    "pattern": "fio --ioengine=libaio --iodepth=1 --bs=4k --rw=randread --direct=1",
    "role": "the rotational USB HDD the Qwen4-35B duplicates were deleted from"
  }
}
```

## 2026-12-09 — `--ple-io direct` holds at 75K context, and the RCO 25 percent search does not beat frequency-ranked pruning

**Long-context validation of the `direct` switch.** A single 75,660-token prompt on lane A
(`--ple-io direct`) read in 41,212 ms (1835.9 tok/s) and generated 32 tokens in 391 ms (81.8 tok/s),
with the decode expert cache at 85.3 percent (10118 hits / 11863 lookups). No stall and no watchdog
trip: the setting that reads the n-gram table from the Optane instead of locking it is safe at the
context lengths these lanes exist to serve. This is the risk that mattered, because the engine's own
warning text ties `--ple-io direct` to prompts that "can stall ... for minutes" on slow media; that
warning was calibrated on rotational media and does not describe a 331k rows/s probe.

**The RCO 25 percent search finished, and the frequency baseline won.** Both metric files are on the
Optane scratch at `/mnt/optane/strata-scratch/qwen4-35b/`.

| run | `freq_baseline.kl` | `search.kl` | `n_pruned` | wall time |
| --- | --- | --- | --- | --- |
| 4 Gumbel steps | 0.0451 | 0.1987 | 2560 | 3753 s |
| 20 Gumbel steps | 0.0451 | 0.0546 | 2560 | 15952 s |

Lower KL is better, and in both runs the learned mask is worse than simply ranking experts by routing
frequency and pruning the tail: 4.4x worse at 4 steps, 1.21x worse at 20 steps. The search therefore did
not pay for its 4.4 hours at this budget. The configuration was deliberately narrow, so this is a
statement about that configuration and not about RCO in general: 4 calibration samples, 2 Gumbel
samples, `kl_topk=20`, `entropy_reg=0.0`, `router_init=False`, `per_layer_budget=False`.

**What this means for the shrink lever.** At 25 percent sparsity, with no recovery training, the lever
to reach for is the frequency-ranked mask, not the learned one. That is consistent with the expectation
that non-uniform pruning pays off only with training afterwards: the search is exploring a mask space
whose objective is dominated by the routing prior, and without a recovery step it converges toward that
prior from the wrong side.

**Non-claims.** The KL figures are read from the two metric artifacts, not re-derived, and the artifacts
do not record a per-layer breakdown here. No claim is made about RCO at other sparsities, about other
calibration sizes, or about pruning quality after recovery training, none of which were measured. The
long-context figure is one sample on one lane, not a sweep over context lengths.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight, the n-gram table read with --ple-io direct", "bytes": 11520258240}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953850048
  },
  "strata_storage_measurement": {
    "device_key": "b550-p4800x-750g",
    "media_class": "3d-xpoint",
    "rotational": false,
    "metric": "qd1_4k_randread_latency_us",
    "pattern": "fio --ioengine=libaio --iodepth=1 --bs=4k --rw=randread --direct=1",
    "role": "the medium Qwen4-35B serves from, validated at 75660 prompt tokens with --ple-io direct"
  }
}
```

## 2026-12-09 — Correction: the 0.7 s PLE lock is a page-cache number, not an Optane capability

The previous entry said "on the Optane the engine reports `PLE table locked in RAM (--ple-io ram) in
0.7 s`", which reads as a statement about the device. It is not, and the record should not imply that it
is.

**Why 0.7 s cannot be a device read.** 11,520,258,240 B in 0.7 s implies 16.46 GB/s. Measured on that
same Optane with `fio` (`--bs=1M --rw=read --direct=1 --ioengine=libaio`, 20 s time-based, 1 GiB
scratch): 2383 MiB/s (2.50 GB/s) at QD16 and 1897 MiB/s (1.99 GB/s) at QD1. The implied figure exceeds
the device's measured sequential bandwidth by 6.6x, so the pages must already have been resident.
`mlock` pins pages that are already in the page cache; it does not read them off the device.

**The same operation spans about 100x on the same device.** Every lock line in both engine logs:

| run start | device | lock |
| --- | --- | --- |
| 2026-12-06 21:27:45 | `/mnt/resmp-24tb` | 77.8 s |
| 2026-12-06 21:41:11 | `/mnt/resmp-24tb` | 80.5 s |
| 2026-12-06 22:04:40 | `/mnt/resmp-24tb` | 66.2 s |
| 2026-12-07 05:57:19 | `/mnt/resmp-24tb` | 62.9 s |
| 2026-12-07 19:07:51 | `/mnt/resmp-24tb` | 0.9 s |
| 2026-12-07 21:41:16 | `/mnt/resmp-24tb` | 2.9 s |
| 2026-12-07 21:46:53 | `/mnt/resmp-24tb` | 1.0 s |
| 2026-12-07 21:49:38 | `/mnt/resmp-24tb` | 0.8 s |
| 2026-12-07 22:40:35 | `/mnt/resmp-24tb` | 0.8 s |
| 2026-12-07 22:43:25 | `/mnt/resmp-24tb` | 0.8 s |
| 2026-12-07 22:50:32 | `/mnt/resmp-24tb` | 0.8 s |
| 2026-12-08 00:50:33 | `/mnt/resmp-24tb` | 5.3 s |
| 2026-12-08 00:55:02 | `/mnt/optane` | 0.7 s |
| 2026-12-08 00:55:03 | `/mnt/optane` | 1.1 s |
| 2026-12-08 01:12:33 | `/mnt/optane` | 0.7 s |
| 2026-12-08 01:12:33 | `/mnt/optane` | 1.1 s |

On the HDD the identical operation ranged from 0.8 s warm to 80.5 s cold. Lock time is a cache-state
metric, not a device metric, and setting a warm Optane lock against a cold HDD lock is not a
comparison. The previous entry's "the 18.2 s figure was the HDD, not the table" was directionally right
and still wrong in the same way: 18.2 s is a cold number and 0.7 s is a warm one.

**The Optane has never been measured cold.** Both Optane runs followed the copy that put the table
there, so both were warm. There is no cold-lock figure for the Optane in this record, and none is
needed, because both lanes now run `--ple-io direct`, which does not lock the table at all.

**Where the Optane is measured to be strong, and where it is not.** Strong: QD1 4 KiB random read at
13.27 us mean and 59,094 IOPS, against 57.73 us on the root NAND and 3,676.72 us on the HDD; and the
engine's own PLE direct read probe at 331,705 and 348,489 rows/s against 469 rows/s on the HDD, a 707x
change. That is the 4 KiB random regime a 160-million-row table lookup lives in, and it is the regime
that decided the `direct` switch. Not strong: sequential throughput at 2.50 GB/s QD16, which a modern
NAND NVMe beats. The defensible conclusion is the narrow one, that this device matches the table's
access pattern well, not that it is a fast drive in general.

**Non-claims.** The cold-lock figure for the Optane is unknown, not zero. The fio numbers are one
20-second sample per queue depth on a scratch file, not a sweep. No claim is made about Optane write
endurance, mixed random read/write behaviour, or behaviour under the sustained load of a real
deployment.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight, the n-gram table read with --ple-io direct", "bytes": 11520258240}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953850048
  },
  "strata_storage_measurement": {
    "device_key": "b550-p4800x-750g",
    "media_class": "3d-xpoint",
    "rotational": false,
    "metric": "qd1_4k_randread_latency_us",
    "pattern": "fio --ioengine=libaio --iodepth=1 --bs=4k --rw=randread --direct=1",
    "role": "the medium Qwen4-35B serves from; its strength is the 4 KiB random regime, not sequential throughput"
  }
}
```

## 2026-12-09 — Artifact-placement guard: the HDD may only hold what the policy says it may

Artifacts kept landing on the rotational HDD with no reason to be there. The 35B served from it, the
MXFP4 build was staged on it, and a calibration default pointed at it. Each of those was a separate
mistake made by a different agent, and none of them was caught, because nothing compared where things
were against where they were allowed to be.

**What the guard is.** `scripts/check_artifact_placement.py` plus `scripts/artifact_placement.py` and
a declarative policy at `scripts/artifact_placement_policy.json`. The policy names which artifact
classes each device may hold:

```json
{"allow": {"b550-hdd-24tb": ["media", "cold-archive", "logs"]}}
```

A placement violates the guard when it names a concrete absolute path that resolves to a **rotational**
device and the path's artifact class is not in that device's allow list. Only rotational devices are
enforced: a placement on a non-rotational device never violates the policy. Slow is read from the
manifest's `rotational` flag, never from a hardcoded latency number.

**How a path becomes a device.** Longest-prefix match over the union of each device's `mounts` and its
path-like `aliases`, with a mount winning a tie in length. The root NVMe mounts `/`, which matches every
absolute path, so the alias stage must still be consulted whenever it yields a strictly longer match:
otherwise `/mnt/weights/...` would resolve to the root NVMe and every HDD placement would silently
pass. That case is a regression test.

**Rules.** P1 a unit places a disallowed class on a rotational device, undeclared in its own section;
P2 the policy names a device_key absent from the manifest; P3 an allow row on a device whose identity is
not established; P4 a malformed or disallowed declaration; P5 a malformed policy; P6 a default value in
a maintained tool or script that places an artifact on a rotational device.

**Proof it catches the actual mistake.** Against the two real B550 serving configs: the current Optane
config returns `PASS` and exit 0; the pre-move config returns exit 1 with two violations, one per shard,
naming `/mnt/resmp-24tb/cold-storage/.../Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` and
`...-00002-of-00002.gguf` as `serving-model` on `b550-hdd-24tb`. The guard would have refused the
original deployment at the moment it was configured.

**The default it caught on introduction.** `tools/qwen4moe_rco_prune.py:824` defaulted accelerate's
offload folder to `/mnt/resmp-24tb/rco-offload`, a GPU job's scratch on a rotational USB drive. It was
latent, because it only fires under `--stream-layers` with a non-`single` device map, and the observed
40 GB offload file actually went to `/home/kearm/strata-scratch/rco-offload` on the root NVMe. The
default now points there. P6 exists because the prose scan over `evidence/` and `docs/` cannot see a
Python default, and the highest-risk placement in the tree was a Python default.

**Baseline.** `scripts/artifact_placement_baseline.json` freezes four units that already described a
rotational placement before the guard existed: three dated 2026-10-18 evidence files and the
`qwen4-35b-optane-move` record. Suppression is by the sha256 of each unit's own normalized text, so
rewording one re-fires it, and there is deliberately no regeneration flag.

**What it deliberately does not do.** It is not a word list: the storage guard's retired prose ban both
let a new euphemism through and made a wrong claim load-bearing, and that machinery is gone. It does not
grandfather whole files or exempt by date. And the guard's own two modules plus its colocated test are
excluded from the P6 scan, because their docstrings and fixtures quote slow-device paths on purpose.

**Known limitation, left in place on purpose.** `scripts/storage_device_manifest.json` still lists
`/mnt/weights` as an alias of `b550-hdd-24tb`, but on B550 today `/mnt/weights` is an empty unmounted
directory on the root NVMe (`findmnt` returns nothing). The alias is stale. It is left because a stale
alias makes the guard fail *safe*: a path under `/mnt/weights/` resolves to the HDD and trips a loud
false positive, rather than resolving to the fast root NVMe and passing silently.

**Non-claims.** The guard reasons over path strings and the manifest; it does not stat the filesystem,
so a path that resolves to the HDD in the manifest but is a symlink to the Optane is not detected.
P6's default detection is a regex over assignment forms and will not catch every possible spelling of
a default. The `--config` mode must be pointed at a serving config explicitly; it is not wired into the
lane restart path. Nothing here checks a running process's open files.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight, the n-gram table read with --ple-io direct", "bytes": 11520258240}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953850048
  },
  "strata_storage_measurement": {
    "device_key": "b550-hdd-24tb",
    "media_class": "hdd-rotational",
    "rotational": true,
    "metric": "qd1_4k_randread_latency_us",
    "pattern": "fio --ioengine=libaio --iodepth=1 --bs=4k --rw=randread --direct=1",
    "role": "the rotational device the artifact-placement guard restricts to media, cold archives, and logs"
  }
}
```

## 2026-12-09 — Placement guard made host-generic, Tetra's devices recorded but enforced nowhere

**There is no Tetra guard.** The only cataloged host guard is `b550-host-guard`, a collision guard for
an exclusive host claim plus an arbiter device lease (`loc-infra/scripts/b550_host_guard.py`), not a
storage guard. The Tetra artifacts that do exist are a CCR routing cordon
(`ccr-rust/evidence/glm54-tetra-cordon-20261123.md`), a prepared SSH tunnel
(`ccr-rust/scripts/tetra_vllm_tunnel.sh`), intersite session support, and training runbooks. So
"relate this to the Tetra guard" resolves to: make the placement guard able to speak about Tetra, and
be honest that nothing is enforced there yet.

**Host selection is now mandatory, not cosmetic.** B550 and Tetra both mount a device at
`/mnt/optane`, so a bare path cannot be resolved to a device without knowing which host it is on. The
manifest went to `strata-storage-device-manifest-v2` with a `hosts` map, a `default_host`, and a
per-device `host`. `_devices()` filters by host, and an unknown host yields an empty table rather than
silently falling through to another host's devices:

| path | host `b550` | host `tetra` |
| --- | --- | --- |
| `/mnt/optane/models/x.gguf` | `b550-p4800x-750g` | `tetra-optane-900p-480g` |
| `/data/ds.bin` | `b550-root-nvme-4tb` (via `/`) | `tetra-data-wd-sn8100-4tb` |
| `/mnt/resmp-24tb/torrents/x` | `b550-hdd-24tb` | `tetra-root-samsung-9100-1tb` (via `/`) |

**Optane management.** `rotational` alone cannot express that the B550 Optane's placement is
restricted, because 3D XPoint is not rotational. The manifest now carries `placement_enforced: true`
on `b550-p4800x-750g`, and `is_guarded()` returns true for a device that is either rotational or
placement-enforced. That is the honest encoding of "the Optane is for latency-sensitive serving, not
bulk cold storage": its allow list is `serving-model`, `inference-cache`, `training-scratch`, and
`logs`, so an archive or media tree landing on it is refused.

**Tetra is present and enforced nowhere.** Six devices were added from the 2026-11-13 and 2026-11-21
guest-owned receipts: `tetra-data-wd-sn8100-4tb` at `/data`, `tetra-scratch-samsung-9100-1tb` at
`/scratch`, `tetra-root-samsung-9100-1tb` at `/`, `tetra-home-crucial-p310-4tb` at `/home` and
`/mnt/crucial`, `tetra-optane-900p-480g` at `/mnt/optane`, and `tetra-sata-wd-blue-sa510-2tb` at
`/mnt/sata-bulk`. All six carry `identity.status: "unestablished"` and
`media_identity.status: "unverified"`, none has a policy row, and `is_guarded()` is false for every one.
Tetra is Elliot's guest-owned machine and was deliberately never promoted into authoritative inventory,
so this records what was observed without inventing authority.

**What is unmeasured on Tetra.** No Tetra device has a recorded QD1 4 KiB random-read latency, a PCI
vendor:device or subsystem ID, an exact `capacity_bytes`, a ROTA flag, a current mount snapshot, or an
enumeration-stability result. The only 900P performance line anywhere is a generic architecture note
with no measurement date, and the measured 12.99 us belongs to the B550 P4800X. The 900P was also
unmounted on 2026-10-17 and 2026-11-13 and mounted at `/mnt/optane` on 2026-11-21, so its mount state
is dated, not proven current.

**The gate before any Tetra rule is enforced.** An owner-authorized session needs `lsblk` with `ROTA`,
`findmnt`, `lspci -nn` against each NVMe BDF, `blockdev --getsize64`, `nvme id-ctrl`, `smartctl -x`, and
a QD1 4 KiB direct `fio` discriminator per device. Until then the policy has no Tetra row, and
`policy_errors` refuses one: an allow row on an unestablished device is a P3 error.

**Non-claims.** Nothing about Tetra is enforced, so a bad placement on Tetra is not caught today. The
Tetra device facts are dated observations from another agent's receipts, not a live probe by this one.
The B550 Optane allow list was derived from the paths that actually appear under `/mnt/optane` in this
tree, so a legitimate new class of Optane content would be refused until it is classified. The
`--config` mode is still not wired into the lane restart path.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight, the n-gram table read with --ple-io direct", "bytes": 11520258240}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953850048
  },
  "strata_storage_measurement": {
    "device_key": "b550-p4800x-750g",
    "media_class": "3d-xpoint",
    "rotational": false,
    "metric": "qd1_4k_randread_latency_us",
    "pattern": "fio --ioengine=libaio --iodepth=1 --bs=4k --rw=randread --direct=1",
    "role": "the device whose placement is now enforced for latency-sensitive serving only"
  }
}
```

## 2026-12-09 — Correction: the Tetra SSD permission record exists, and the Optane baseline was wrong

Two corrections to the previous entry, both material.

**The permission record exists and the prior "no authority" claim was wrong.** The record is
`rdma-flash/evidence/2026-12-07-tetra-optane-guard-and-probe.md`, dated 2026-12-07, and
`rdma-flash/inventory/targets.yaml`. The receipt records that "`kearm` already has
`(ALL) NOPASSWD: ALL` sudo on `tetra` (plus groups `sudo`, `docker`, `infatoshi`, `video`, `render`),
superseding the earlier 2026-11-13 non-sudo guest receipt", and pins the device exactly: PCI
`0000:11:00.0`, vendor `0x8086`, device `0x2700`, model `INTEL SSDPED1D480GAH`, serial
`PHMB833200C5480JGN`, firmware `E201HPS2`. `targets.yaml` registers `tetra-optane-900p` as
`role: primary-deployment-target` with `allowed_tiers_without_destructive_auth: [read-only, fs-scratch]`
and `destructive_access_authorized: false`, and enumerates the other four NVMe drives as
`protected_drives_do_not_touch`. The earlier conclusion that nothing was authorized came from reading
only the superseded 2026-11-13 record.

**A live probe on 2026-12-08 confirmed the record and corrected it further.** `sudo -n -l` returned
`(ALL) NOPASSWD: ALL`, matching the receipt. `lsblk`, `lspci -nn`, `smartctl -i`, and `blkid` matched
the pinned identity byte for byte. Two things the record did not say: the Optane's ext4 filesystem is
labelled `optane` with partition label **`optane-models`**, and it is **currently unmounted with no
`/etc/fstab` entry**, so the device is provisioned for models but not wired in.

**The prior chart compared Optane to a rotational USB HDD, which flattered it.** The correct baseline
is NAND SSD. Measured on Tetra, QD1 4 KiB `O_DIRECT` randread against the raw device, read-only:

| Device | Model | mean | p50 | IOPS | Optane advantage |
| --- | --- | ---: | ---: | ---: | ---: |
| `nvme4n1` | Intel Optane 900P 480GB | 8.32 us | 8.03 us | 107,384 | — |
| `nvme2n1` | Samsung 9100 PRO 1TB (`/`) | 31.03 us | 8.10 us | 31,102 | 3.73x |
| `nvme1n1` | Samsung 9100 PRO 1TB (`/scratch`) | 52.19 us | 62.72 us | 18,664 | 6.27x |
| `nvme0n1` | WD_BLACK SN8100 4TB (`/data`) | 78.17 us | 89.60 us | 12,625 | 9.39x |
| `nvme3n1` | Crucial P310 4TB (`/home`) | 127.14 us | 132.10 us | 7,780 | 15.28x |
| `sda` | WD Blue SA510 2TB SATA | 179.74 us | 173.06 us | 5,490 | 21.60x |

The honest number is **3.7x to 21.6x depending on which SSD**, not the 277x the HDD comparison implied.
On B550 the same comparison is Optane P4800X 13.22 us against root NAND `CT4000P3SSD8` 56.85 us, or
4.30x. `nvme2n1`'s p50 is bimodal at 8.10 us against a 31.03 us mean, so its mean and IOPS are the
representative figures and the manifest records that caveat.

**Manifest updated to the measured state.** All six Tetra devices moved from
`identity.status: "unestablished"` / `media_identity.status: "unverified"` to `established` /
`measured`, with exact `capacity_bytes`, PCI vendor:device IDs, and a numeric QD1 4 KiB discriminator
from the live probe. The Tetra Optane now carries `placement_enforced: true` and measures in the 3D
XPoint range at p50 8.03 us, well under the manifest's 35 us bar for that class.

**The policy still carries no Tetra row, by choice rather than by gate.** The gate no longer blocks
one: an allow row for `tetra-optane-900p-480g` now validates clean. It is absent because
`destructive_access_authorized` is `false` in `targets.yaml`, so read-only and `fs-scratch` are
authorized and writing model shards to the drive is not. The row is one decision away, not one probe
away.

**Non-claims.** The Tetra measurements ran while the host was busy (load average about 26, GPU 2
holding 76 GB), so they are conservative rather than best-case. Raw-device `fio` was read-only
`--rw=randread`; nothing was written, mounted, unmounted, or partitioned. The `fs-scratch` tier is
recorded policy, not something this turn exercised. No verbatim owner-grant sentence exists in local
records; the authorization trail is the entitlement plus the repo's own gate text, and a literal quote
would live in Elliot's DMs or on Tetra itself.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight, the n-gram table read with --ple-io direct", "bytes": 11520258240}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953850048
  },
  "strata_storage_measurement": {
    "device_key": "tetra-optane-900p-480g",
    "media_class": "3d-xpoint",
    "rotational": false,
    "metric": "qd1_4k_randread_latency_us",
    "pattern": "fio --ioengine=libaio --iodepth=1 --bs=4k --rw=randread --direct=1",
    "role": "the Tetra primary deployment target, measured at p50 8.03 us and 107,384 IOPS"
  }
}
```

## 2026-12-09 — The PLE path is not the bottleneck: a five-way parameter sweep moves nothing

The open question after moving the n-gram table to the Optane was whether the PLE reader's own knobs
still had headroom. They do not. A five-condition sweep on B550, one fixed 1,086-token prompt, GPU 1,
`--ple-io direct --spec 4 --prefill auto --kv q4_0 --max-context 32768`, `strata --stats`:

| Condition | ms/token | row-cache hits | SSD reads | read p50 | read p99 | blocked total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (cache 1,048,576 / inflight 256) | 12.094 | 1.8% | 5,184 | 61 us | 1,496 us | 15.159 ms |
| cache 4,194,304 | 12.097 | 1.8% | 5,184 | 61 us | 472 us | 13.953 ms |
| cache off | 12.080 | 0.0% | 5,592 | 63 us | 447 us | 13.180 ms |
| inflight 64 | 12.072 | 1.8% | 5,184 | 61 us | 145 us | 13.312 ms |
| inflight 1,024 | 12.104 | 1.8% | 5,184 | 61 us | 874 us | 14.603 ms |

**Decode throughput is flat: 12.072 to 12.104 ms/token, a 0.27% spread.** No PLE knob moves it.

**The row cache is provably useless at this workload.** It holds 5,176 rows of its 1,048,576 capacity,
0.49% full, at a 1.8% hit rate. Quadrupling it to 4,194,304 changed nothing at all: the same 5,176 rows,
the same 1.8% hits, the same 5,184 reads. Turning it off cost only 408 extra reads out of 22,288 row
requests, so the whole cache buys 1.8% of reads and 0.5% of its own capacity. There is nothing to tune
because there is nothing to cache: 22,288 requests collapse to 5,184 unique reads, and the working set
is tiny relative to the table.

**PLE blocking is negligible.** 13.2 to 15.2 ms total across a run of about 1,393 tokens, against
12.09 ms/token of decode, so PLE reads are about **0.08% of wall clock**. That is the cleanest
confirmation that the `direct` switch on the Optane was right: the table is not on the critical path
at all.

**The p99 spread is noise, not a finding.** 1,496, 472, 447, 145, and 874 us across the five runs is
non-monotonic in `--ple-inflight`, so it is run-to-run variation rather than an effect. The one
attractive number, 145 us at inflight 64, is not reproducible evidence and should not be promoted to a
recommendation.

**Where the 12 ms/token actually goes.** Neither I/O path is the cost:

- `the CPU expert pool 0.193 ms/token over 40 layers` is **1.6%** of the 12.094 ms/token.
- `R4 expert-cache hits 16590 of 16640 = 0.9970`, so the expert cache is **99.70%** effective.
- `pool phases wait-park 0.000 drain 0.111 re-park 0.000 ms/token`, so the pool is not stalling on
  synchronisation either.

PLE and the expert pool together account for about **1.7%** of decode. The remaining 98% is elsewhere,
in GPU compute and attention, which is where any further work would have to look. This also explains
why the earlier `--ple-io` A/B was a wash: the setting was never on the critical path.

**Non-claims.** One prompt, one GPU, five single runs each, so the ms/token figures carry run-to-run
noise of the same order as the 0.27% spread and no confidence interval is claimed. The p99 numbers are
single-run samples and explicitly not evidence of an inflight effect. The 12 ms/token here is
`generate` mode, not the 130 tok/s of the serving lanes, because the settings differ; the sweep
compares conditions to each other, not to the served rate. Nothing here measures attention or GPU
kernel cost, so the 98% is located only by subtraction.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight, the n-gram table read with --ple-io direct", "bytes": 11520258240}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953850048
  },
  "strata_storage_measurement": {
    "device_key": "b550-p4800x-750g",
    "media_class": "3d-xpoint",
    "rotational": false,
    "metric": "qd1_4k_randread_latency_us",
    "pattern": "fio --ioengine=libaio --iodepth=1 --bs=4k --rw=randread --direct=1",
    "role": "the medium the PLE table streams from, measured to be 0.08 percent of decode wall clock"
  }
}
```

## 2026-12-09 — Serving tool-call gate: the lanes are well-formed, and now something checks it

Nothing verified that the lanes still emit well-formed tool calls. A malformed-call regression would
have reached an agent runtime unnoticed, because the only evidence was a manual probe that had once
passed.

**The gate.** `scripts/check_serving_toolcalls.py` runs five cases against a live lane and exits 1
with one `FAIL serving-toolcalls: <case> <assertion>` line per failed assertion:

| Case | Asserts |
| --- | --- |
| `single_argument` | a call is made, `finish_reason` is `tool_calls`, the name is offered, `arguments` is valid JSON carrying `location` |
| `multi_argument` | two required parameters of different JSON types both survive, so `party_size` stays an integer and `time` a string |
| `no_tool_needed` | a plain arithmetic question with tools on offer answers without calling |
| `no_hallucinated_tool` | a prompt naming `send_email`, which was never offered, does not call it |
| `tool_result_roundtrip` | a tool result fed back produces a final assistant answer, not another call |

Every call is checked for a non-empty `id`, `type == "function"`, a name in the offered set, and
`arguments` that parse as a JSON object. The transport is injectable, so the assertions are unit-tested
against canned payloads without a server: 17 colocated tests cover the passing path, malformed JSON,
a missing required argument, a wrong argument value, an unoffered tool, a forbidden tool, a call when
none was expected, empty content, a wrong `finish_reason`, a missing id, a wrong call type, and HTTP
and transport errors being reported rather than raised.

**Live result on B550: both lanes pass 5 of 5** on ports 18081 and 18082.

```
PASS serving-toolcalls: 5 cases well-formed (single_argument, multi_argument, no_tool_needed,
no_hallucinated_tool, tool_result_roundtrip)
```

**One finding, and a correction to my own first assertion.** The lane emits a short assistant preamble
alongside its tool calls: for the reservation prompt, `content` was `"I'll book that table for you
now."` with `reasoning_content` carrying the thinking trace, while `tool_calls[0].function.arguments`
was exactly `{"party_size":4,"time":"19:30"}` with both required parameters correctly typed. The OpenAI
schema permits content alongside `tool_calls`, so my first draft's "content must be null" rule was
over-strict and wrong; the gate now allows a string preamble and fails only on a non-string. A runtime
that assumes content is null when a call is present would still trip on this lane, which is worth
knowing before wiring one up.

**Where it runs.** This is a live check, not a repo check: it needs a running lane, so it is not part
of `just quality` and never will be. It is registered in `check_structure.py` so the files are tracked,
and it is invoked explicitly:

```sh
python3 scripts/check_serving_toolcalls.py \
    --base-url http://127.0.0.1:18081 --api-key "$KEY" --host b550.lan
```

**Non-claims.** Five cases on two lanes, run once each, so this is a correctness gate and not a
reliability measurement; it says nothing about how often a call is well-formed under load or across a
long conversation. The gate asserts structural well-formedness, not that the chosen tool or argument is
semantically right for the request. `reasoning_content` is not asserted at all. The `--host` header is
needed only because the lanes restrict `allowed_hosts`.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight, the n-gram table read with --ple-io direct", "bytes": 11520258240}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953850048
  },
  "strata_storage_measurement": {
    "device_key": "b550-p4800x-750g",
    "media_class": "3d-xpoint",
    "rotational": false,
    "metric": "qd1_4k_randread_latency_us",
    "pattern": "fio --ioengine=libaio --iodepth=1 --bs=4k --rw=randread --direct=1",
    "role": "the medium the gate served against, both lanes reading the n-gram table from it"
  }
}
```

## 2026-12-09 — The serve suite is in the quality gate, and keepawake was level-triggered

Two gaps closed, and the second turned out to be a production bug rather than a test problem.

**The serve suite now runs in `just quality`.** It never had: the dispatcher's own scope said "it does not
start the server", and every check under `scripts/` asserted repo structure or storage placement. The
suite also could not have run if it had been wired in, because `jinja2` and `regex` are declared in
`requirements.txt` and `setup.py` installs them into `.venv`, and this checkout had no `.venv`. That is
how 350 serve tests sat erroring on import without anyone noticing.

`serve-tests` is now the 26th check. It runs `.venv/bin/python -m unittest discover -s serve -p
'test_*.py' -t .`, and a missing `.venv` is a **failed check with a command to fix it**, never a silent
pass. A `just serve-tests` target exposes it directly. The dispatcher also prints `FAIL <check>: <detail>`
for any non-zero check now, because the `run_logged` checks only landed in the receipt and a failure
there was invisible on the console.

**The keepawake failure was a production bug.** `KeepAwake._loop` was level-triggered: it waited on
`(self._count > 0) == held` and then read `self._count > 0`. A request that starts and ends inside the
daemon thread's scheduling latency moves the count `0 -> 1 -> 0` without the thread ever seeing it, so
the hold call never happened and the machine was never held awake for that request. The test asserts
exactly that the hold was set, so it failed 9 times in 12 cold runs. On Windows with `prevent_sleep`
this is a request the machine can sleep through.

The fix queues edges instead of polling a level. `__init__` gains `self._pending`, `_loop` waits until
there is something pending and then drains the queue in order applying each transition, `acquire`
appends `True` when the count reaches 1, and `release` appends `False` when it reaches 0. The exit
`ES_CONTINUOUS` is applied through the same `_apply` helper, which swallows errors as before.

**Measured:** 12 of 12 module runs clean against an 8-of-12-failing cold baseline, and the full suite
goes from 848 tests with 1 failure to 848 tests with 0.

**Non-claims.** The fix is verified on macOS and Linux; `prevent_sleep` only takes effect on Windows, so
the production path is fixed by construction and by the shared `_loop` logic, not by a Windows run. The
suite takes about 300 s, so `just quality` now costs about 5 minutes where it cost 25 seconds; that is
the price of the gate actually running. `.venv` is gitignored and is not reproduced by a fresh checkout
without the two commands the failure message names.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight, the n-gram table read with --ple-io direct", "bytes": 11520258240}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953850048
  },
  "strata_storage_measurement": {
    "device_key": "b550-p4800x-750g",
    "media_class": "3d-xpoint",
    "rotational": false,
    "metric": "qd1_4k_randread_latency_us",
    "pattern": "fio --ioengine=libaio --iodepth=1 --bs=4k --rw=randread --direct=1",
    "role": "the medium the lanes serve from while the gate runs against them"
  }
}
```

## 2026-12-09 — B550 hill-climb: the incumbent flags are a local optimum, GPU0 is wired for x4, and the request-path waits are bounded

Three results from one campaign on the live Qwen4-35B-A3B lanes: the serving flags are already at a
local optimum, GPU0's PCIe link is structurally x4, and the engine's request-path waits no longer hang
when a driver, device, or storage path never answers.

**The control.** A same-day measurement with `tools/b550_hillclimb.py` (a stdlib-only harness added
here, with a `--selftest` that proves the timing math). Lane A (GPU0, port 18081) decodes at a median
8.80 ms/token (110.9 tok/s, TTFT 57.6 ms) on 500 prompt and 256 completion tokens, 5 reps after 2
warm-ups. Lane B (GPU1, port 18082) decodes at 8.45 ms/token (118.42 tok/s). Two concurrent requests
on lane A do not batch: they serialize with no error and no aggregate gain (112.01 vs 112.76 tok/s),
which is what `--batch` being off predicts.

**The hill-climb.** Six arms, one flag each, every arm a fresh engine on 127.0.0.1:18085 carrying the
production arguments plus one delta, measured 3 reps after 1 warm-up. A control arm run through the
identical path (5 reps after 3 warm-ups) reproduced the production number within 0.3% (8.821 vs 8.796
ms/token), so the arms are comparable and the deltas are the flags, not the restart.

| Arm | Decode ms/token | tok/s | Against control |
| --- | --- | --- | --- |
| control, same path | 8.821 | 110.6 | — |
| `--spec 8` | 9.034 | 108.0 | 2.4% slower |
| `--suffix-draft 6` | 9.016 | 108.2 | 2.2% slower |
| `--ple-io ram` | 9.041 | 107.9 | 2.5% slower |
| `--prefill auto:16384` | 9.082 | 107.4 | 3.0% slower |
| `--batch 2` | 12.361 | 78.6 | 40% slower single-stream |
| `--expert-cache-per-layer 64` | did not start | — | — |

Every single-flag move regresses, so the incumbent configuration is a local optimum for this decode
workload. The prefill arm is inconclusive rather than negative: with a 14,467-token prompt the measured
TTFT was 71.8 ms (control) against 70.3 ms (`auto:16384`), because the warm-up rep already populated the
prompt cache, so the measured reps reused a prefilled prefix. A prefill claim needs a unique prompt per
rep, which this harness does not yet do.

**The hardware finding.** GPU0 is not on equal footing with GPU1, and it is not a software defect. The
path to GPU0 is `00:01.2 -> 02:00.2 -> 03:00.0 -> 04:00.0`, and the upstream port at `02:00.2` advertises
`LnkCap: Speed 8GT/s, Width x4`: the whole downstream path is capped at PCIe Gen3 x4. GPU1 at `08:00.0`
advertises `16GT/s, Width x16` and reaches Gen4 x16 under load. The engine's own startup probe measures
the consequence: lane A reports `2.9 GB/s host->device (pcie_frac 0.08)` on every one of its five
recorded startups, against 26.2 GB/s (`0.55`) on lane B. Lane A's decode is only 5% slower because its
expert cache hit rate is high (69.9-98.0% across the logged windows, against 96.0-98.7% on lane B), so
most expert lookups never cross the link. Fixing this needs the card in a CPU x16 slot; no kernel or
driver setting can widen `02:00.2`.

**The lockup fixes.** A read-only audit traced ten unbounded waits; five are in the engine and are
fixed here. `JobThread::wait` span `while (!idle()) yield` (generate.cpp:1755); the CUDA event waits
called `cudaEventSynchronize` with no deadline at four sites, three of them unchecked;
`StageThreads::run` waited on `pending_ == 0` with no deadline while assuming a stage cannot throw; the
direct-file read took the unbounded branch whenever a caller passed `-1`, which the PLE reader did at
three sites; and `kv_coordinator.cpp:747` waited on a condition variable with neither a predicate nor a
deadline. Each now has a deadline and a defined failure path, and the success path is unchanged: only
the never-returning path changes, from a hang to a reported error. The knobs are
`STRATA_LOCKUP_TIMEOUT_MS` and `STRATA_IO_TIMEOUT_MS`, both defaulting to 180000 ms on the repository's
own 180-second direct-read chunk deadline.

The server and installer side is bounded too, in the same commit series: the response write carries an
idle bound that fires only when a client stops reading (`STRATA_WRITE_IDLE_S`, 120 s, on the 90 s
engine stall bound), the engine turn and the control lines have deadlines, the engine queues are
bounded with backpressure, and the installer build gets a timeout plus a still-building heartbeat.

**The build break this exposed.** `generate.cpp` did not compile under `STRATA_ENABLE_CUDA` at
`3d7b80a34`: `native_dump_guard::collides` and `::accepted_rows` were called unqualified while the
header declares them in `strata::program`. `just quality` cannot see a break like this because it never
compiles the engine, and the two errors reproduce at the pre-merge commit, so this was pre-existing. It
is fixed by qualifying the two call sites.

**The gate.** `just quality` exits 0 on the merged tree: 26 of 26 checks pass, including the 865-test
serve suite. An earlier run on the merge commit failed one check on
`test_queue_wait_and_loading_are_attributed_separately`; that test fails at `3d7b80a34` in module scope
and passes on the merged tree, so it is an order-dependent flake that the merge happened to fix, not a
regression.

**Measured on the hardware that matters.** The fixed engine builds under the production toolchain
(Ninja, nvcc, g++-13, `-DSTRATA_GEOMETRY_QWEN4_35B`, sm_86) and its three new tests pass there:
`direct_file_timeout_test` (an unbounded wait returned after 400 ms with 0 completions, and the
completion path still delivers in 1 ms), `kv_coordinator_wait_test` (a silent store ended the wait after
400 ms, an answering store in 0 ms), and `lockup_bounds_test` (a wedged job, stage, and CUDA event each
returned in 300 ms). Deployed to lane A, the fixed engine decodes at 8.794 ms/token (110.9 tok/s)
against 8.796 ms/token before the change: the bounds cost nothing on the success path.

**Qwen4-35B-A3B against the other engines.** The phrase means `Qwen/Qwen4-35B-A3B` (~35B total, ~3.8B
active, 256 routed experts, top-8, 1M context), not Qwen3.5-35B-A3B and not the `qwen4_exp`
Flash-Next checkpoint that a naive `qwen4` grep credits. Strata already implements the hard parts:
256x8 routing (`src/core/layer.cpp:419`, `src/core/mtp.cpp:1110`), the GDN plus QSA hybrid at 3:1 with
`full_attention_interval` 4 (`include/strata/core/geometry.hpp:79`), hyper-connections, PLE n-gram with
seven table formats, and the expert residency tiers. What it lacks, ranked by user-visible impact on
one GPU plus system RAM: an expert disk-offload tier below the host-resident one, an MTP drafter derived
for the 256x8 geometry rather than Flash-Next's 512x10, a native multimodal ViT, and FP8 trunk weights.
FP8 KV cache is not in that list: `kKvFp8` is 4 and the software-emulated FP8 E4M3fn path exists
(`include/strata/kernels/kv_stream.hpp:48-51`).
llama.cpp merged the model (PR 33626) with GDN, QSA, PLE, and MTP complete and a three-tier MoE cache;
SGLang has Paged Experts and merged the `qwen4_moe` mapping; vLLM merged the architecture but has no
expert paging; MLX-LM is a draft PR; KTransformers has no Qwen4 architecture at all.

## 2026-12-09 — The two 3090 Ti cards are identical; their slots are not

The earlier note said the x4 path "needs the card in a CPU x16 slot" without naming the board. The board
is an **ASUS TUF GAMING B550-PLUS WIFI II**, BIOS 3636, with an AMD Ryzen 9 5900XT, and the firmware
itself answers the question in `dmidecode -t slot`:

- `PCIEX16_1`, bus `0000:00:03.1`, **Data Bus Width 16x or x16**, In Use: GPU1.
- `PCIEX16_2`, bus `0000:03:00.0`, **Data Bus Width 4x or x4**, In Use: GPU0.

`PCIEX16_2` is mechanically a long x16 slot and electrically a **x4 Gen3** slot fed by the B550 chipset.
ASUS's own spec page and manual E22526 say the same: the chipset slot is "PCIe 3.0 x16 slot (supports
x4 mode)", and the x16 CPU slot is the only Gen4 one. The live tree agrees with the firmware table:
GPU0 sits behind `00:01.2 -> 02:00.2 -> 03:00.0 -> 04:00.0`, where `02:00.2` is the AMD 500-Series
chipset switch upstream port and `03:00.0` its downstream port, both `LnkCap 8GT/s, Width x4`, while
GPU1 hangs directly off the CPU root port `00:03.1` at `16GT/s, Width x16`.

**The cards are the same hardware.** Both report `NVIDIA GeForce RTX 3090 Ti`, device id `0x220310DE`,
VBIOS `94.02.A0.00.01`, board part `900-1G136-2505-RF2`, GPU part `2203-350-A1`, and the standard LNKCAP
register reads identically (`0x0000293f`) on both; only the serial and the system Board ID differ. The
speed difference lspci prints for `04:00.0` lives in LNKCAP2, the list of supported speeds, not in the
card's own capability: sysfs reports `max_link_speed 16.0 GT/s` and `max_link_width 16` for both.

**Nothing is broken.** No AER, retrain, badTLP, or Xid entries in the kernel log, no replay counters,
and `LnkCtl` shows ASPM disabled on every bridge and both endpoints. The 2.5 GT/s that both cards show
while idle is the P8 downclock; GPU1 shows it too. The negotiated link on GPU0's path is the minimum of
every hop, and two of those hops are x4 Gen3, including the CPU-to-chipset uplink at `00:01.2`, which
runs `8GT/s, Width x4` on a port capable of `16GT/s, Width x8`.

**Consequences.** The ninefold host-bandwidth deficit on GPU0 is currently masked because the expert
cache hit rate is high, so most expert lookups never cross the link; it will bite first on a cold
expert cache, a larger model, or a prefill-heavy workload. No software command can widen the link:
the lane count is board wiring and switch-port capability, so a retrain or an ASPM change buys nothing.
The only fix is physical, moving GPU0 into `PCIEX16_1`, which means swapping cards, because this board
has exactly one Gen4 x16 slot. Neither M.2 interferes: `M.2_1` (CPU) does not share with `PCIEX16_1`,
and `M.2_2` (the Optane) shares only with the disabled SATA6G_56.

## 2026-12-09 — Tested both B550 3090 Ti cards directly and checked the BIOS: silicon matches, only PCIe differs, and no firmware setting can raise it

Before any hardware exchange (all PCIe slots on the board are filled: CPU x16 holds GPU1, chipset
x4 holds GPU0, the x1 slots are physically too small and electrically x1), we tested both cards
directly with standalone CUDA programs and audited the ASUS TUF GAMING B550-PLUS WIFI II firmware.

**Independent hardware tests (not Strata).** Both cards are identical in compute, VRAM speed, and
memory integrity; only the PCIe bus differs, measured with `tools/pcie_bandwidth_probe.cu` and two
standalone CUDA kernels compiled on B550 (`nvcc` 12.4, `sm_86`, `g++-13`):

| Metric | GPU0 (`04:00.0`, chipset `PCIEX16_2`) | GPU1 (`08:00.0`, CPU `PCIEX16_1`) | Ratio / diff |
| --- | --- | --- | --- |
| Pinned H2D (256 MiB, best / median) | 2.869 / 2.862 GB/s | 26.245 / 26.209 GB/s | 9.15x H2D |
| Pinned D2H (256 MiB, best / median) | 3.270 / 3.269 GB/s | 26.394 / 26.393 GB/s | 8.07x D2H |
| Small H2D latency (64 KiB, avg) | 30.7 us | 7.4 us | 4.15x |
| Device VRAM triad (256M floats, best / med) | 886.3 / 883.7 GB/s | 886.1 / 884.6 GB/s | <0.1% |
| cuBLAS 2048x2048 SGEMM (3 runs) + 256 MiB mem | `b161b8471666a325` x3, match=1 | `b161b8471666a325` x3, match=1 | bit-identical |

**Effect on Strata (same engine binary, cold and uncached).** A warm cached prefix hides the link
gap; cold and uncached requests expose it cleanly:

- Engine startup expert-cache prefill (6300 slots, 11.54 GiB): **4.3 s (2,861 MB/s) on GPU0 vs 0.5 s (24,419 MB/s) on GPU1**.
- Cold start, 499 prompt tokens (1st request, cold expert cache): TTFT **1,888 ms on GPU0 vs 661 ms on GPU1 (2.86x)**, decode 11.00 vs 9.40 ms/token.
- Cold start, 14,467 prompt tokens: TTFT **9,201 ms on GPU0 vs 2,963 ms on GPU1 (3.11x)**, decode 10.94 vs 9.81 ms/token.
- Warm expert cache, uncached prefix (`tools/b550_hillclimb.py --nonce`): TTFT **1,178 ms on GPU0 vs 441 ms on GPU1 (2.67x)**, decode 9.06 vs 8.57 ms/token.

**Why greedy outputs differed across cards and across restarts on GPU1.** Two fresh engine restarts on
GPU0 produced bit-identical greedy outputs across every rep (`31c35aaae700`, `6ce70cfe4e76`,
`5d53fc7036e0`). Two fresh restarts on GPU1 diverged because Strata's live `PCIe share` tuner adapts
`pcie_frac` from `0.55 -> 0.30 -> 0.25` mid-request on CPU timing jitter (`61 us` vs `52 us`),
whereas GPU0 starts at `pcie_frac 0.08` and keeps a static split; shifting missed experts between CPU
and GPU changes floating-point rounding and flips near-tie greedy tokens. The cuBLAS and VRAM checks
prove GPU1 itself is deterministic. A bonus test (`--vram-reserve-mib 960` vs `896` on GPU0) removed
the `< 512 MiB free` driver-paging warning (0 vs 1 warnings).

**BIOS 3636 audit.** Reading ASUS manual E22526, BIOS manual E16863, and the BIOS 3636 capsule shows no
firmware option can raise `PCIEX16_2` above Gen3 x4: `SB Link Mode` and `PCIEX16_2 Mode` select only
Gen1-Gen3, `PCIEX16_2 4X-1X Switch` chooses only x1 vs x4, `PCIEX16_1 Bandwidth` bifurcates only the
CPU slot, `Above 4G` / `Resize BAR` only affect MMIO decoding, and `PCI Express Settings` ("Target
Link Speed") is hidden in BIOS 3636. On AM4 B550, the 4 CPU-to-chipset uplink lanes are dedicated
Gen3 x4 by silicon and board wiring. With `PCIEX1_1..3` empty, `PCIEX16_2` already receives all
four wired lanes (`M.2_2` shares only with disabled `SATA6G_56`).

## 2026-12-09 — Two-tier GPU design, measured: one engine across both cards wins, two engines do not, and P2P is a silent no-op here

The user asked for the tooling and Strata itself to be designed for a two-tiered GPU system as a first step,
plus emulated FP8. Four things were built and measured on B550.

**The fabric, measured with `tools/pcie_bandwidth_probe.cu`.** The probe now reports per-device D2D VRAM
bandwidth, ordered-pair P2P capability and bandwidth with readback verification, unidirectional host-staged
GPU-to-GPU bandwidth, and simultaneous bidirectional staged bandwidth. On this pair:

| Path | Result |
| --- | --- |
| Tier-2 GPU0 H2D / D2H (256 MiB) | 2.87 / 3.27 GB/s |
| Tier-1 GPU1 H2D / D2H | 26.25 / 26.39 GB/s |
| On-device VRAM (both cards) | 886 GB/s triad, D2D 411-420 GB/s at 32 MiB |
| P2P `cudaMemcpyPeer`, both directions | returns `cudaSuccess` and **moves nothing** |
| Host-staged GPU0 to GPU1 / GPU1 to GPU0 | 2.91 / 2.59 GB/s |
| Bidirectional host-staged aggregate | 4.37 GB/s |

The P2P result is not a probe artefact. An independent 64 MiB check wrote a pattern on one card, enabled peer
access both ways (`cudaSuccess`), called `cudaMemcpyPeer` (`cudaSuccess`), synchronized (`cudaSuccess`), and
read back (`cudaSuccess`): the destination still held its `0xEE` fill in both directions, while a host-staged
copy of the same buffer verified exactly. This is the failure `src/core/peer_experts.cpp` already documented
for host-bridge pairs, and it is why P2P is now **off by default** (`STRATA_PEER_P2P=1` opts in,
`STRATA_PEER_NO_P2P=1` still forces it off).

**Two engines do not scale; one engine across both cards does.** With `--nonce` prompts so no prefix cache is
reused, 3 reps after 1 warm-up, equal 500-token prompts:

| Shape | Throughput | TTFT p50 | Decode |
| --- | --- | --- | --- |
| Tier 1 alone (GPU1, port 18082) | 98.4 tok/s | 421.8 ms | 8.51 ms/token |
| Tier 2 alone (GPU0, port 18081) | 76.5 tok/s | 1,078.9 ms | 8.86 ms/token |
| Both engines concurrently | 94.4 tok/s combined | 600.9 / 1,291.6 ms | ~17.3 ms/token |
| One engine, layer split over both | **109.1 tok/s total, 131.0 engine** | 400.3 ms | **7.60 ms/token** |

Two independent engines contended for host-side resources and delivered *less* aggregate throughput than the
fast tier alone (94.4 against 98.4). One engine spanning both cards beat both: 131.0 engine tok/s against 117.0
and 112.5 for the single-GPU lanes, with 100% of the experts resident (CUDA1 layers 20-39 plus the head with a
5,120-slot expert cache, CUDA0 layers 0-19). On a 14,467-token prompt the same engine held 125.9 engine tok/s
decode with a 2.17 s TTFT.

**The engine now states the asymmetry instead of assuming uniform cards.** `ordered_gpus` ranks by SMs times
clock and VRAM only, so two identical 3090 Ti cards hit the 5% tie band and the Gen3 x4 card could be ordered
first; it now breaks that tie on probed PCIe link capability, with `STRATA_GPU_TIER_SORT=0` and
`"tier_order": "explicit"` as opt-outs. Peer experts no longer hardcode device 0, so `--peer-device 0` works
with `STRATA_PRIMARY_DEVICE=1`. Prompt expert streaming onto a helper or peer is capped to zero when the
primary link is at least 4x wider, and `PcieAuto` may use a floor down to 0.04 for asymmetric splits. The new
startup line on the real host reads:

```
strata generate: [two-tier] Tier-1 CUDA1 26.3 GB/s vs Tier-2 CUDA0 2.9 GB/s, ratio 9.2x, helper streaming disabled on slow tier
```

**Emulated FP8 on Ampere.** sm_86 has no FP8 tensor cores or `cvt.*.e4m3x2`, so `include/strata/kernels/fp8_bits.hpp`
decodes E4M3fn and E5M2 in software on CUDA cores. E4M3 saturates finite overflow to 448 so a finite K or V can
never become NaN; only an Inf/NaN input reaches the NaN slot. `kKvFp8` (`--kv fp8`) stores 1 byte per element
with an FP16 scale per 64: 1,056 B per cell, about 1.94x smaller than FP16 and the same footprint as int8 while
keeping E4M3fn's wide dynamic range. Measured on B550: the exhaustive 256-entry tables and 65,536 encode pairs
pass, host KV quantization gives outlier-spike non-spike relative RMSE 0.0267 for FP8 against 1.0000 for int8,
and CUDA append, gather and attention parity pass at 2.26e-06 decode and 1.76e-06 prompt relative error. The cost
is real but small where it sits: `kv_gather_fp8` 15.7 us (405.9 GB/s) against `kv_gather_q8` 11.8 us (537.6), and
`decode_attn_fp8` 48.5 us against int8 35.2 us, which is under 0.3% of an 8.8 ms decode step.

**What this says the two-tier design should be.** Do not run one engine per tier. Run one engine across both
cards, put the head and the expert cache on the fast-link card, keep the slow card on lower layers, and never
route helper streaming or P2P across the tiers. The remaining lever is the one the layer-split search already
flags: it called K=20 against K=13 a NEAR TIE at 18.6 ms per decode window, so the split point is worth a
measured sweep rather than the prediction.

## 2026-12-09 — Expert residency versus layer split, measured: on this fabric the split wins by 15 percent and residency trails a single GPU

The question was whether a KTransformers-style per-expert residency with load balancing beats layer split for this
workload. It does not on this host, and the reason is arithmetic rather than taste.

**The measurement.** Same binary, same model, same nonce-unique prompts, 3 reps after 1 warm-up, both live lanes
stopped so each arm had both cards:

| Shape | Short prompt TTFT | Decode | Engine tok/s | 14.5k prompt TTFT | Engine tok/s |
| --- | --- | --- | --- | --- | --- |
| Peer residency, fast card primary | 532.3 ms | 8.99 ms/token | 110.8 | 2,829 ms | 107.7 |
| Peer residency, slow card primary | 2,527.7 ms | 8.98 ms/token | 110.9 | 9,239 ms | 108.3 |
| Layer split | 404.0 ms | **7.62 ms/token** | **130.7** | 2,176 ms | **126.8** |
| Single GPU (controls) | 421.8 / 1,078.9 ms | 8.51 / 8.86 ms/token | 117.0 / 112.5 | — | — |

Residency reached 100% expert residency across both cards, 6,321 slots (11.54 GiB) on the primary and 3,919 (7.22 GiB)
on the peer, with a 100.0% decode hit rate. It still lost to layer split on both decode and TTFT, and it lost to a
single GPU as well (110.8 against 117.0 engine tok/s).

**Why, in bytes per token.** Layer split pays one activation hand-off per decode window: 8 rows x 10,244 floats x 4 B
= 327,808 B per window, or **40 KiB per token**, and no expert bytes at all, because each stage's experts sit in that
stage's VRAM. Per-expert residency pays per layer, per token: the activation block plus the peer's result rows twice
(peer to host, host to primary) because P2P moves nothing here. At the default `STRATA_PEER_HOT` share of 0.45 that is
**2.58 MiB per token, 66x the split's traffic**, and on a 2.9 GB/s staged link it consumes roughly 4.2 ms of every
window. The arithmetic and the measurement agree: residency costs about 1.4 ms per token more than the split, which
is the 15% decode gap.

**Where the user's instinct is right.** Load balancing is the dominant lever, just not the per-expert kind here.
Putting the primary on the slow card cost **4.7x TTFT** (532 against 2,528 ms) with identical decode, so the
placement rule "fast link owns the primary role" is worth more than any residency policy. And on a single card the
hot-expert ranking is what lets 11.54 GiB of cache cover the working set at a 99.7% hit rate; that is the load
balancing that actually pays on this machine. Residency would also win if the fabric were fast, because the per-token
peer round trip is cheap over NVLink or a real x16/x16 pair; the binding constraint on B550 is the 2.6-2.9 GB/s
host-staged tier boundary, not the idea.

**Why residency currently has more issues, not fewer.** The helper-cache path rejects this model outright:
`src/core/remote_experts.cpp:261` refuses `k != 10` and `src/core/remote_expert_opt.cu:14` hardcodes `K = 10`, so
`--expert-cache-device1/2/3` and `--remote-expert-opt` are Flash-Next only. The peer tier does accept K=8, but it has
no placement policy (`PeerExperts::open` takes none, `src/core/peer_experts.cpp:140-231`), its adaptive swaps only take
victims from its own residency (`src/core/peer_experts.cpp:370`), and the HIP build still gates on `peer_device >= 1`
while CUDA uses `peer_device != primary_device`. Making residency the default path needs runtime-K generalization, a
placement argument, a measured primary-to-peer rebalance, and a per-token reduce on the peer tier; even then the
per-token reduce is 655,360 B per token, still 16x the split.

## 2026-12-09 — Optuna sweep, NVLink, and the DRAM question: the sweep found noise, the cards do have NVLink, and DRAM is not the decode lever

Three questions, three measured answers.

**The Optuna sweep found noise, not a knob.** `tools/b550_optuna_sweep.py` swept nine knobs over 12 trials
on GPU0 with lane B left serving: expert cache slots, VRAM reserve, spec window and threshold, suffix drafts,
PLE io mode, prefill chunk, `pcie-frac`, and KV resident. Trial 0 reported 8.0504 ms/token against a
production baseline of 8.857, a 9% apparent win, and the TPE sampler preferred it. Re-measuring that exact
configuration with 5 reps after 2 warm-ups gave **8.912 ms/token, 111.8 engine tok/s**, which is the baseline
within 0.6%, not a 9% gain. The per-trial values spread 8.05 to 9.63, about 20%, for configurations whose real
differences are a few percent, so a single rep per trial cannot rank them. The conclusion is the same one the
six-arm sweep reached: **the production configuration is already at the local optimum for this knob set**, and
a sweep that can see a real difference needs repeated measurements per trial, which multiplies sweep time by
the rep count. The driver persists every trial to SQLite and a JSONL log, so a later sweep with reps continues
the same study rather than starting over.

**The RTX 3090 Ti does have NVLink.** NVIDIA's 30-series spec table lists `NVIDIA NVLink (SLI-Ready) | Yes` for
both the 3090 Ti and the 3090, and marks the same row `-` for the 3080 and 3080 Ti
(https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti/). Launch reviews put the
third-generation link at 112.5 GB/s
(https://www.tweaktown.com/reviews/10074/msi-geforce-rtx-3090-ti-suprim/index.html). The live driver agrees:
`nvidia-smi nvlink -s` on these cards reports `all links are inactive`, while an Ada laptop GPU reports
`Device does not have or support Nvlink`. So the user's plan is sound and my earlier assumption was wrong. What
is missing is hardware, not capability: no NVLink bridge is installed, and the ASUS TUF card is 3.2 slots wide
against the spacing of the two occupied x16 slots, so bridge fit has to be confirmed physically before buying.
It also does not fix the other problem: `cudaMemcpyPeer` returning success while moving nothing is GeForce
peer-access policy, not the chipset, which is why a patched driver is the only way to get direct PCIe P2P here,
and even then the chipset slot caps it near 3 GB/s.

**NVLink would invert the residency ranking.** The measured gap is 1.4 ms/token (8.99 against 7.62) and the
arithmetic says why: residency moves 2.58 MiB per token and pays the staged link twice, 1.87 ms/token at
2.9 GB/s, while the split pays 0.014 ms/token. At NVLink-class bandwidth the residency round trip falls to
0.05-0.10 ms/token, which removes essentially the whole fabric term and puts residency at parity or better.
The remaining costs NVLink does not remove are the 655,360 B per token peer reduce and per-layer
synchronization, so the win is real but not unbounded.

**DRAM is not a decode lever on this host.** The accounting reconciles exactly: MemTotal 96,404,180 kB is
free pages 937,309 plus anon 10,996,778 plus file 9,574,568 plus reclaimable slab 1,833,682 plus unreclaimable
240,324 plus 2,073,536 of page tables, kernel stacks and percpu. Of the 41.95 GiB of anonymous memory,
**40.88 GiB is two duplicate 18.77 GiB expert arenas**, one per lane. The 45 GiB of MemAvailable is entirely
reclaimable page cache, and the arenas are THP-backed anonymous memory rather than mlock'd (`VmPin` and
`VmLck` are 0, system `Unevictable` is 8 MiB). VRAM is the real limit at 96% used on both cards. One correction
to an earlier note: swap exists (`/swap.img`, 8 GiB, 44 KiB used), so this host is not swapless.

What DRAM can and cannot do here, per knob: `--kv-tier`, `--kv-tier-l1` and `--kv-resident` are the only decode
levers, and only indirectly, by freeing VRAM for expert-cache slots. `--ple-io ram` caps at the 0.08% that PLE
reads already cost. `--shared-expert-arena FILE` is the one genuine DRAM win, letting both lanes share a single
arena and freeing 18.77 GiB, but it buys DRAM, not VRAM, so it does nothing for decode. A warm page cache for
shard1 matters for prefill and cold start, because a restart now pays a 22 GiB Optane read, and
`--prompt-cache` with `--conversation-cache-mib` helps the same phase. Every one of those knobs is parsed once
at startup and applied at init, so each needs that lane's engine restarted. The only no-restart actions are
page-cache state and the per-admission memory guard, which re-reads MemAvailable on each admit and only bites
once `--conversation-cache-mib` is above zero.

## 2026-12-10 — Correction: the first Optuna sweep was misconfigured, and the KV cache is a real DRAM lever

Two errors in the previous entry, both corrected here.

**The first sweep was random search, and I called it a sweep.** It ran 12 trials against optuna's default
`n_startup_trials=10`, so ten trials were drawn at random and the TPE model only ever saw two points; each trial
was also measured with a single rep. Its 8.0504 ms/token "best" re-measured at 8.912 over five reps against an
8.857 baseline, which is noise, and the correct conclusion was not "the knobs are exhausted" but "the experiment
could not see anything". The driver is fixed: `--startup-trials` is explicit, a sweep too small for TPE to leave
random sampling is refused, each trial takes a `--reps-per-trial` median, and the base configuration is measured
first so the study records `baseline_median` and `baseline_spread` and a trial only counts as an improvement below
that floor. The corrected run, 12 trials with 4 random and 8 model-based, 3 reps per trial, produced **0 of 12
trials below the noise floor**: base decode 9.0416 ms/token with a spread of 0.746, so a trial had to reach 8.2956
to count and the best model-based trial reached 8.3775. That is the honest result, and it is stronger than the
earlier one: with a measured noise floor the knob set shows no configuration that beats the incumbent beyond
noise, which is what a 4% noise band over 3-rep medians can resolve.

**"DRAM is not a decode lever" was wrong, and the KV cache is why.** The KV pool at `--max-context 1048576 --kv
q4_0` is not 7.14 MiB per 1,024 cells as an earlier note said; it is **5.625 MiB per 1,024 cells**, from 576 B per
cell per QSA layer (`include/strata/kernels/kv_q4.hpp:33-38`, `src/core/layer.cpp:786`) across 10 QSA layers, which
is **5.625 GiB of VRAM per card** at full context. The card's own accounting corroborates it: 23.99 GiB total minus
12.42 GiB free is 11.57 GiB of weights and state, and 11.57 minus 5.625 leaves 5.95 GiB against the 6.19 GiB of
dense BF16 weights. At the earlier 7.14 figure only 4.43 GiB would remain, which does not reconcile.

`--kv-resident` moves that pool into pinned host RAM and the freed VRAM goes to expert slots. Measured on one card:

| Arm | Expert cache | Decode | Engine tok/s | TTFT |
| --- | --- | --- | --- | --- |
| baseline, all KV in VRAM | 6,300 slots, 11.54 GiB | 9.057 ms/token | 110.0 | 1,147.8 ms |
| `--kv-resident 20480` | **9,305 slots, 17.05 GiB** | 8.883 ms/token | 112.1 | 1,059.6 ms |
| `--kv-resident 65536` | 9,171 slots, 16.81 GiB | 8.793 ms/token | 113.3 | 1,064.7 ms |
| `--kv-grow` | **9,306 slots, 17.05 GiB** | **8.791 ms/token** | **113.3** | **767.8 ms** |
| `--kv-resident 20480 --kv-grow` | 9,305 slots, 17.05 GiB | 8.883 ms/token | 112.2 | 1,054.1 ms |

Freeing 5.515 GiB buys 3,011 slots by the engine's own bytes-per-slot figure, and the measured count is 9,305
against a predicted 9,311: one card goes from 61.5% to **90.9% of the 10,240 profiled experts resident**, without
a second GPU. Decode improves 2.9% and TTFT improves 8%, and `--kv-grow`, which touches only 120 MiB of KV VRAM at a
4k session, improves TTFT 33% because the expert cache is carved before the context grows.

The DRAM cost is bounded and affordable: `--kv-resident` pins the whole K/V, 5.625 GiB per lane, which is 12.5% of
the 45.08 GiB MemAvailable; `--kv-grow` costs zero host RAM for the K/V. So the corrected statement is the opposite
of the earlier one: **DRAM is a decode lever here, and the KV cache is the lever**, because VRAM at 96% is the
binding constraint and KV is the largest block that can leave.

## 2026-12-10 — Diagnosis: the sweep was not a serving benchmark, and the numbers were arbitrary

A judgment-tier review of the sweep methodology (Antigravity Gemini 4 Neon, conversation
`17f94e67-c078-47fe-bc5e-76905260e561`) found eight defects. They are recorded here because each one
invalidates a conclusion this file previously stated as measured.

**1. The objective was wrong.** Optimizing median ms per output token at concurrency 1 ignores TTFT, p95/p99
inter-token latency, queueing, prefill-decode interference, and goodput. A configuration that trims 0.2 ms off
concurrency-1 median decode can produce severe p99 ITL stalls at long context, or collapse throughput at
concurrency 2 to 4 when batched speculative tokens inflate the active MoE expert union and saturate PCIe.

**2. The workload was degenerate.** A 500-token prompt on a 1,048,576-context server never exercises the knobs
being swept: prefill chunking at 8,192 or 16,384 is dead code at 500 tokens, and `kv_resident` from 20,480 to
131,072 is 27x to 173x larger than the workload, so KV streaming never occurs and the knob acts as an
unacknowledged VRAM tax. Repeating one identical prompt at temperature 0 also artificially heats a narrow expert
subset and measures that prompt's n-gram repetition rather than traffic entropy.

**3. Concurrency 1 cannot measure load balancing.** At C=1 a 256-expert top-8 MoE activates 8 experts per layer
per step with zero queuing and zero prefill-versus-decode interference. At C=2 to 4 the union of active experts
expands toward 8*C, and the bottleneck moves from GDDR6X bandwidth to expert-cache misses over PCIe. Every
conclusion about load balancing drawn at C=1 is invalid under load.

**4. The bounds were arbitrary and the coupling was ignored.** On a card at 96% VRAM, `expert_cache`,
`kv_resident` and `vram_reserve_mib` obey a hard conservation sum. Sweeping them independently with round numbers
physically excluded the optimum: `expert_cache` was capped at 7,168 and `kv_resident` floored at 20,480, which
blocked exactly the regime the single-flag test found (6,300 to 9,305 slots).

**5. The budget was underpowered.** Twelve trials across nine mixed dimensions is 1.33 samples per dimension,
which cannot estimate main effects let alone interactions. Treating 0 of 12 winners as evidence that tuning fails
is a Type II error from undersampling an unpruned space.

**6. The noise arithmetic was invalid.** Three baseline runs gave 9.0416 ms/token with a 0.746 spread, which is an
8.25% full range mislabeled as a "4 percent noise band". Subtracting the whole range to get an 8.2956 threshold
demanded an 8.25% improvement and therefore rejected the real 2.9% win (9.057 to 8.791). Worse, an 8.25% spread
on a deterministic temperature-0 single-prompt benchmark is not a noise floor; it is evidence of an uncontrolled
rig: boost-clock droop on a 450 W card, cold versus warm expert cache across three reps after a restart,
prompt-cache leakage, or host and PCIe interference.

**7. "Load balancing" was never defined.** The nine knobs mixed VRAM partitioning, host and PCIe data placement,
speculative decoding, and prefill scheduling into one flat sweep, so opposing effects cancelled and no result
could be attributed to any mechanism.

**8. There was no telemetry and no clamping check.** Trials restarted the engine and recorded a scalar, without
logging realized expert slots, expert-cache hit rate, PCIe stall time, KV spill rate, or OOM and clamping events.
A flag that was silently clamped at 96% VRAM would have been invisible.

**What a serving sweep actually is.** A constrained multi-objective problem mapping the Pareto frontier between
request latency (TTFT and ITL tails) and serving capacity (throughput or goodput), driven by a realistic load
model over prompt-length, output-length and shared-prefix distributions, bounded by explicit SLO and VRAM
feasibility constraints, and distinguishing the concurrency-1 optimum from the loaded optimum because they
frequently disagree on a MoE.

**The protocol that should have run.** Stabilize the rig first: lock clocks and thermals, add a post-restart
warmup suite, control prompt-cache state, and get repeated steady-state runs under 1% coefficient of variation
rather than 8.25%. Then build an exact VRAM and PCIe budget from telemetry: bytes per expert slot, bytes per KV
token, the OOM-safe reserve floor, and re-parameterize so the expert cache always claims the remaining VRAM
instead of being swept as an independent dimension. Then profile: expert-cache hit rate versus slot count, active
expert union versus concurrency, PCIe stalls, and the context length where host-streamed KV overtakes the gain
from extra resident experts. Then OFAT screening across C=1 short, C=1 long and C=4 mixed to prune dead knobs.
Only then a 12 to 18 point deterministic factorial grid over the two or three surviving resource knobs, with a
separate speculative-decoding grid conditioned on concurrency.

**Optuna was the wrong tool here.** Each trial costs a full 35B MoE restart plus a multi-concurrency evaluation,
capping the practical budget at roughly 15 to 40 full evaluations, and Optuna's default `n_startup_trials=10`
spends 83% of a 12-trial budget on random search. The knobs are not an opaque black box: VRAM partitioning is a
1D conservation constraint that independent per-dimension sampling violates, `ple_io` is binary, the reserve is a
measured safety floor rather than an optimization target, and prefill chunk size is a monotone TTFT-versus-ITL
trade. A sampler only becomes defensible after the space is reduced to three to five genuinely continuous
interacting knobs, the constraint is encoded analytically, rig jitter is under 1% CV, and the budget is at least
50 to 100 trials.

**The single biggest change:** replace the single-request, 500-token, concurrency-1 median-decode microbenchmark
with a controlled multi-concurrency, multi-length serving benchmark measuring client-side p50/p95 TTFT, p50/p95
ITL and SLO goodput. Everything else depends on it: with the old benchmark the prefill knob was dead, KV streaming
was never stressed, speculative drafting was overfit to one static prompt, and MoE expert-union thrashing under
load was invisible.

## 2026-12-10 — The serving benchmark, and what it found that the microbenchmark hid

`tools/b550_serving_bench.py` is the benchmark the earlier work lacked: a closed-loop load generator that sweeps
concurrency and prompt length, records client-side TTFT and inter-token latency percentiles from the SSE read
timestamps, and reports SLO goodput. First run, three arms, concurrency 1, 2 and 4, 500-token and 14,479-token
prompts, 6 requests per cell after 2 warm-ups, lane B serving but idle:

| Arm | C | prompt tok | TTFT p50 ms | ITL p95 ms | output tok/s | goodput |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 1 | 510 | 1,141 | 10.1 | 74.7 | 1.00 |
| baseline | 1 | 14,479 | 9,123 | 9.7 | 22.3 | 0.00 |
| baseline | 4 | 511 | 9,313 | 10.2 | 77.0 | 0.17 |
| baseline | 4 | 14,479 | 37,756 | 9.9 | 22.3 | 0.00 |
| `--kv-resident 20480` | 1 | 14,479 | 6,243 | 9.7 | 29.8 | 0.00 |
| `--kv-resident 20480` | 4 | 14,479 | 27,740 | 9.6 | 29.8 | 0.00 |
| `--kv-grow` | 1 | 511 | 765 | 10.0 | 83.0 | 1.00 |
| `--kv-grow` | 1 | 14,480 | **5,046** | 9.4 | **34.9** | 0.00 |
| `--kv-grow` | 4 | 512 | 7,976 | 15.9 | 87.6 | 0.17 |
| `--kv-grow` | 4 | 14,480 | **23,417** | 9.2 | **32.4** | 0.00 |

**The KV win is real and it is a TTFT win, not a decode win.** At concurrency 1 with long prompts, `--kv-grow` cuts
TTFT from 9,123 to 5,046 ms (45%) and lifts output from 22.3 to 34.9 tok/s (57%). At concurrency 4 it cuts TTFT
from 37,756 to 23,417 ms (38%) and lifts output from 22.3 to 32.4 tok/s (45%). The earlier microbenchmark saw only
a 2.9% decode improvement because it measured steady-state decode at concurrency 1, where the freed VRAM has
almost nothing to do: the benefit is in prefill and in the queue that forms behind it. That is exactly the
substitution the judgment review predicted.

**Two things the benchmark exposed that were previously invisible.** First, short-prompt TTFT explodes with
concurrency: 1,141 ms at C=1 becomes 9,313 ms at C=4 for a 511-token prompt, an 8x increase, because the engine
does not batch and four prompts serialize behind one another. Throughput stays flat at about 75 tok/s across
C=1, 2 and 4, which is the signature of serialization rather than load scaling. Second, goodput collapses from
1.00 to 0.17 at concurrency 2 with the default SLO of 2,000 ms TTFT and 50 ms p99 ITL, so the interactive SLO is
already missed at two concurrent users on this host.

**One caveat on the goodput column.** Every long-prompt cell reads 0.00 because a 2,000 ms TTFT threshold is not
achievable for a 14,479-token prompt on this hardware at any concurrency; that is a benchmark-configuration
artefact, not a finding. SLOs have to be set per context class before goodput means anything, which the review
also said. The honest long-prompt comparison is the TTFT and throughput columns above.

**Remaining defects in the rig, per the review, still open.** Clocks and thermals are not locked, there is no
standardized post-restart warmup suite, prompt-cache state is controlled only by per-request nonces, and repeated
steady-state runs have not been shown to hold under 1% coefficient of variation. Those are prerequisites for any
further sweep, and until they are met a 2% difference is not interpretable.

## 2026-12-10 — Throughput versus concurrency, with clocks pinned: the work rate is flat, so the only lever is the single-stream rate

The objective here is throughput, and concurrency is how throughput is bought: if a server converts concurrency into
work, aggregate tokens per second rises with the number of requests in flight. This run measured that conversion
directly, with GPU clocks pinned at 1905 MHz SM and 10251 MHz memory on both cards (45 to 59 C under load, no
throttling), `inflight_max` verified equal to the requested concurrency, and `reps` scaled to `max(4, 2*C)` so every
worker completed at least two real rounds.

**Short prompts, 511 tokens:**

| Arm | C | TTFT p50 ms | TTFT p95 ms | ITL p95 ms | output tok/s | goodput |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 1 | 1,078 | 1,141 | 17.7 | 74.7 | 1.00 |
| baseline | 2 | 4,346 | 4,398 | 14.1 | 76.2 | 0.25 |
| baseline | 4 | 10,908 | 10,976 | 17.2 | 77.2 | 0.12 |
| baseline | 8 | 23,008 | 24,484 | 10.4 | 75.2 | 0.06 |
| `--kv-grow` | 1 | 774 | 782 | 16.8 | 85.2 | 1.00 |
| `--kv-grow` | 2 | 3,728 | 3,746 | 10.1 | 86.3 | 0.25 |
| `--kv-grow` | 4 | 9,922 | 9,964 | 9.4 | 83.5 | 0.12 |
| `--kv-grow` | 8 | 21,336 | 21,696 | 16.8 | 86.2 | 0.06 |

**Long prompts, 14,480 tokens:**

| Arm | C | TTFT p50 ms | TTFT p95 ms | output tok/s |
| --- | --- | --- | --- | --- |
| baseline | 1 | 9,038 | 9,038 | 22.4 |
| baseline | 2 | 20,503 | 20,532 | 22.3 |
| baseline | 4 | 43,340 | 43,441 | 22.3 |
| `--kv-grow` | 1 | 4,999 | 5,000 | 34.7 |
| `--kv-grow` | 2 | 12,334 | 12,338 | 34.9 |
| `--kv-grow` | 4 | 26,966 | 27,205 | 34.7 |

**The conversion is zero.** Output tok/s is flat across concurrency for both arms and both prompt lengths: baseline
holds 74.7 to 77.2 tok/s on short prompts and 22.3 to 22.4 on long ones from C=1 to C=8, and `--kv-grow` holds 83.5 to
86.3 and 34.7 to 34.9. Adding requests in flight does not add work; TTFT grows roughly linearly with C (1,078 to 4,346
to 10,908 to 23,008 ms for baseline short prompts, about 21x at C=8) while the aggregate rate does not move. That is
serialization, and it is the single most important fact about this engine's serving behaviour: concurrency buys no
throughput, so throughput can only be raised by making the single-stream path faster.

**KV residency raises the flat line.** `--kv-grow` lifts short-prompt throughput from 74.7 to 85.2 tok/s (+14%) and
long-prompt throughput from 22.4 to 34.7 tok/s (+55%), and lowers TTFT at every concurrency: 1,078 to 774 ms at C=1
short, 9,038 to 4,999 ms at C=1 long, 43,340 to 26,966 ms at C=4 long. Because TTFT scales with C, that reduction
compounds: at C=4 long prompts the baseline needs 43.3 s where `--kv-grow` needs 27.0 s.

**Why goodput collapses.** Goodput falls 1.00, 0.25, 0.12, 0.06 as C rises because the SLO fixes TTFT at 2,000 ms
while TTFT grows linearly with concurrency. On this engine an SLO on TTFT is really an SLO on concurrency, and the
maximum concurrency that meets a 2 s TTFT is C=1 for short prompts and C=0 for long ones at any arm.

**What this says about the sweep.** The knobs that matter are the ones that change the single-stream rate, and the
concurrency axis is not a dimension to optimize: it is the load you measure the single-stream rate under. That is why
the earlier nine-knob sweep could not find anything; it was searching a space whose only live axis is the single-stream
rate, and it was measuring it with one request at C=1 in a way that hid the prefill and queue effects that dominate.

## 2026-12-10 — Concurrency 24, 48 and 96: the server accepts it, throughput falls, and queueing is the whole story

The question was what happens at concurrency 24 and above, because tooling wants effectively unbounded concurrency.
Measured on one B550 card with clocks pinned at 1905 MHz, `inflight_max` verified equal to the requested
concurrency, 128 output tokens per request, one round per worker, no warm-up, and a 1,500 s per-request timeout:

| Arm | C | TTFT p50 s | TTFT p95 s | ITL p95 ms | output tok/s | goodput | errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 24 | 29.6 | 52.5 | 14.3 | 54.7 | 0.042 | 0 |
| baseline | 48 | 51.4 | 96.2 | 16.9 | 59.6 | 0.021 | 0 |
| baseline | 96 | 103.0 | 194.7 | 16.8 | 59.4 | 0.010 | 0 |
| `--kv-grow` | 24 | 23.3 | 42.6 | 13.2 | 67.0 | 0.042 | 0 |
| `--kv-grow` | 48 | 43.9 | 82.7 | 13.0 | 67.1 | 0.021 | 0 |
| `--kv-grow` | 96 | 89.4 | 169.6 | 13.1 | 68.1 | 0.010 | 0 |

**Nothing fails.** Every request at every concurrency completed with zero errors, so admission control never
rejected and nothing timed out. The server accepts the load; it just queues it.

**Throughput does not rise, it falls.** Baseline holds 54.7 to 59.6 tok/s across C=24 to 96, which is about 20%
below its own concurrency-1 rate of 74.7, and `--kv-grow` holds 67.0 to 68.1 against a concurrency-1 rate of 85.2,
also about 20% below. High concurrency is not free: the extra work of queueing, admission and prefill interference
costs roughly a fifth of the aggregate rate.

**Queueing is the entire user-visible cost.** ITL p95 stays at 13 to 17 ms all the way to C=96, so a request that has
started streaming is smooth. TTFT p50 grows linearly, 29.6 to 51.4 to 103.0 s for baseline and 23.3 to 43.9 to 89.4 s
for `--kv-grow`, and p95 roughly doubles the median. At C=96 the median request waits a minute and a half before its
first token.

**KV residency is worth 13 to 22 percent at these levels**, on both axes: throughput 54.7 to 67.0 at C=24 (+22%),
59.6 to 67.1 at C=48 (+13%), 59.4 to 68.1 at C=96 (+15%), and TTFT 21%, 15% and 13% lower respectively. The
absolute numbers are still far from interactive, but the direction is consistent and it is the only lever measured
that moves them.

**What this means for unbounded-concurrency tooling.** The engine will take as many requests as you throw at it
without erroring, which is dangerous rather than reassuring: nothing pushes back, so a caller can stack hundreds of
requests and every one of them will wait minutes. There is no admission backpressure at these levels and no
conversion of concurrency into throughput. If tooling needs many concurrent requests, the useful work is a
concurrency limit plus a queue on the client side, or a batching path in the engine, not more concurrency.


## 2026-12-10 — Bounded-queue backpressure: reject a full queue before the first SSE byte

Commit `5892e5a46` added the opt-in `STRATA_MAX_QUEUE_DEPTH` bound, with default `0` meaning unbounded.
Commit `19cb98658` fixed the streaming path so a full queue returns HTTP 429 with `Retry-After` before the first
SSE byte, and fixed the `/slots/` response's `Retry-After`. With the bound set to 8 and
`STRATA_QUEUE_RETRY_AFTER_S` left at its 1.0 s default, a full queue now refuses streaming requests with HTTP 429
and `Retry-After` before the first SSE byte. After the bursts, `live.queued` returned to 0 and the state was idle.
The nine requests that reached execution kept full decode speed; ITL medians stayed at 8.9 ms in the C=24 and
C=48 harness runs.

Measured on B550 with one RTX 3090 Ti (GPU0), engine `/home/kearm/strata-build-lockup/build/strata`, model
`qwen4-35b-a3b-strata` (Qwen4-35B-A3B UD-Q4_K_M), about 510 prompt tokens, 128 output tokens, no warm-up, and
unlocked clocks:

| Case | Result | max queued | elapsed s |
| --- | --- | ---: | ---: |
| pre-fix streaming C=24 | 15 HTTP 200 with in-stream error, 9 clean HTTP 200 | 8 | 11.507 |
| post-fix streaming C=24 | 15 HTTP 429, 9 clean HTTP 200 | 8 | 13.055 |
| post-fix streaming C=48 | 39 HTTP 429, 9 clean HTTP 200 | 8 | 11.748 |
| post-fix non-streaming C=48 | 39 HTTP 429, 9 clean HTTP 200 | 8 | 11.523 |

The benchmark harness reported `ok 9/24` at C=24, TTFT p50/p95/p99 of 9,720.0/17,297.0/17,990.0 ms, ITL
p50/p95/p99 of 8.9/13.5/18.0 ms, 59.7 tok/s, 1.24 req/s, goodput 0.042, and `inflight_max` 24. At C=48 it
reported `ok 9/48`, TTFT p50/p95/p99 of 8,869.9/16,321.3/16,970.9 ms, ITL p50/p95/p99 of 8.9/12.9/17.8 ms,
60.5 tok/s, 2.64 req/s, goodput 0.021, and `inflight_max` 48. A direct live probe returned status 429,
`Retry-After: 1`, `Content-Type: application/json`, and body
`{"error": {"type": "queue_full", "message": "the engine queue is full (8 waiting, the bound is 8); retry in 1 s"}}`.
After the bursts, `/metrics` reported `live.queued` 0 and an idle state; the server log had 0 tracebacks and does
not log the 429s.

The unbounded baseline in the preceding 2026-12-10 concurrency entry was measured with clocks pinned at 1905 MHz;
this bounded run used unlocked clocks, so the bounded-versus-unbounded comparison is not a same-clock control.
For reference, that baseline served C=24 24/24 with TTFT p50 29.6 s, p95 52.5 s, ITL p95 14.3 ms, and 54.7 tok/s,
and C=48 48/48 with TTFT p50 51.4 s, p95 96.2 s, ITL p95 16.9 ms, and 59.6 tok/s. Verification by the parent
passed `python3 -m py_compile` (exit 0), `serve.test_queue_bound` (10 tests OK, exit 0), the full serve suite
(882 tests, 0 failures, 11 skipped, exit 0), and `just quality` (exit 0). The default remains unbounded, bound 8
is a test setting rather than a production recommendation, and the fixed package was not deployed to production
lanes A and B; lane A still runs the older `strata-main` package, so the bound is not enabled there.

## 2026-12-10 — The B550 production deployment, the production-serving audit, and the conversation-cache experiment

**Lanes A and B now run the bounded-queue package.** Production lane A (port 18081) and lane B (port 18082) on
B550 serve from the deployment tree `/home/kearm/strata-deploy-20261210` through systemd drop-ins named
`10-queue-bound.conf`, which set `WorkingDirectory` to that tree and `STRATA_MAX_QUEUE_DEPTH=8`. The older
`/home/kearm/strata-main` tree is untouched. The deployment tree carries `serve/` plus `tools/strata_tokenizer.py`,
and both are needed: `serve/server.py:57-59` puts the tree root and its `tools/` directory on `sys.path`, and
`serve/server.py:3460` imports `strata_tokenizer` for the prompt encoder and `serve/server.py:7315` imports it in
`main()`, so a tree that carries only `serve/` cannot import it. The first canary crashed on that import, was rolled back, and was fixed by adding
`tools/strata_tokenizer.py` to the tree.

**Both lanes canaried at C=24 with the bound in place.** Each lane returned 15 HTTP 429 and 9 HTTP 200 with a
maximum queue depth of 8. That is the same shape as the bounded-queue measurement in the preceding entry, now
produced by the production package on the production lanes rather than by a test server.

**The observability counters are in place.** Commit `656ebeb42` counts the three outcomes separately: a refusal at
the queue bound increments `totals.refused`, a request that reached the turn increments `totals.succeeded` unless it
ended with an error, which increments `totals.failed`. `vllm:request_success_total` is now sourced from the success
count, with the older `requests` total as the fallback for a Service that predates the split
(`serve/prometheus.py:83-91`), so a request that failed no longer reads as a success. After the canary both lanes
report totals refused 15, succeeded 9, failed 0, and Prometheus reports `vllm:request_success_total` 9,
`strata:requests_refused_total` 15, `strata:requests_succeeded_total` 9 and `strata:requests_failed_total` 0. The
warm timer is active, and lane B reused 3,118 of 9,913 prompt tokens in its current window.

**The production-serving audit, read against the shipped source at `656ebeb42`.** The deployment closes the
admission gap of the preceding entry and nothing else: the bound is now on both production lanes, and the refusals
are visible as counters. The rest of the production surface is unchanged, and the gaps that remain are the ones the
audit found. Each row below is read from the shipped source, not from the deployment notes.

| Gap | What the code does | Anchor |
| --- | --- | --- |
| Queue bound | Deployed on both lanes (`STRATA_MAX_QUEUE_DEPTH=8`); it is the only admission control on the request path | `serve/server.py:3470-3487` |
| Connection cap | None: `ThreadingHTTPServer` gives one thread per connection, and the only accept-side bound is `request_queue_size` (256 by default, `STRATA_HTTP_BACKLOG`) | `serve/server.py:6665-6674` |
| Socket read timeout | None on the request body: `_body()` reads `Content-Length` bytes with no `settimeout`, unlike the control-body path (2 s) and the chunked path (deadline); the write side is bounded per write and the engine waits are bounded, but there is no whole-request deadline | `serve/server.py:5553-5568`, `serve/server.py:280-296` |
| `/health` | Always HTTP 200 and unauthenticated, answered before the auth gate; it reports `loaded`, but with no key it cannot gate a lane that is being drained | `serve/server.py:5829-5833` |
| Graceful drain | None: SIGTERM takes the server down; in-flight requests are not drained | `serve/server.py:7574-7588` |
| Prepare phase | Outside the bound: `prepare()` (tokenization, image fetch and encode) runs before `_queue_admit()`, so that work happens before the depth is checked | `serve/server.py:6339` against `serve/server.py:6353` |
| Parallel batch-slot wait | Outside the bound: a parallel request leaves the queue count before `generate_batched()` asks the engine for a slot; the wait ends in `GpuBusy` after `BGEN_REFUSALS_MAX` | `serve/server.py:4638`, `serve/server.py:2036`, `serve/server.py:1823-1827` |
| Cross-request prefix cache | None: the server keeps no shared, content-addressed prefix cache; reuse comes from the engine's own per-conversation prompt cache | `serve/server.py:3456-3465` |
| Batching | Off by default (one request at a time), and `PARALLEL_MAX = 8` caps the engine's batch window | `serve/server.py:2780`, `serve/server.py:851` |
| Metric names | `vllm:kv_cache_usage_perc` is the running request's share of the context window, not KV pool occupancy; `vllm:prefix_cache_queries_total` is the total prompt tokens and `vllm:prefix_cache_hits_total` the engine's reused count, not a shared cache's lookups and hits; `vllm:num_preemptions_total` is a hardcoded 0 because Strata does not preempt | `serve/prometheus.py:81-100` |

The last row matters for the dashboards that already read these names: `docs/monitoring/grafana-strata.json` plots
`rate(vllm:request_success_total{...})`, and a reader who takes the other two names at their upstream meaning will
read a request's context share as a KV pool figure and the engine's per-conversation reuse as a shared prefix
cache's hit rate. Both numbers are real; the names promise more than they carry.

**The comparison with the engines that solve this differently.** The table below is a mechanism comparison, not a
benchmark. Where a checkout was available on this machine the row was read from that source; where it was not, the
row is quoted from the upstream project's own documentation and is marked as such.

| Engine | Shared prefix cache | Admission on a token budget | Chunked prefill | KV-pressure preemption | Source |
| --- | --- | --- | --- | --- | --- |
| Strata (this engine) | None; reuse is per conversation inside the engine | Request count only (`STRATA_MAX_QUEUE_DEPTH`), and only after `prepare()` | No | No; the counter is a hardcoded 0 | `serve/server.py`, `serve/prometheus.py` (read locally) |
| vLLM | Yes, automatic prefix caching over hashed token blocks | Yes, a scheduler budget over tokens and blocks | Yes | Yes, with a real `num_preemptions` counter | `vllm-metal` checkout `f0812a6`: `docs/assets/architecture.svg` describes the upstream V1 scheduler, paged block manager with prefix caching, chunked prefill and continuous batching; `docs/dspark.md:57` names `--enable-prefix-caching` (read locally) |
| SGLang | Yes, the radix prefix cache | Yes, per-token scheduling budgets | Yes | Yes | Upstream project documentation, quoted; no checkout on this machine and the session has no network access |
| llama.cpp server | No shared cache: `--cache-reuse N` reuses a prompt from the same process's cache by KV shifting, and prompt caching must be on | Slot count (`-np`) and continuous batching (`-cb`), not a token budget | No | No | Upstream checkout `01d8eaa28`: `tools/server/README.md:174-175`, `tools/server/README.md:203`, `common/arg.cpp:2912-2918` (read locally) |
| KTransformers | None | None: no serving scheduler in the tree | No | No | Local checkout `c6a9ee3` (no server in the tree) and this repo's `docs/architecture.md:4785`, which records that KTransformers has no Qwen4 architecture at all (read locally) |
| TensorRT-LLM | Yes, prefix caching over the paged KV blocks | Yes, a scheduler over KV blocks | Yes | Yes | Upstream project documentation, quoted; no checkout on this machine and the session has no network access |

**The three mechanisms worth porting, ranked.** First, token-budget admission with chunked prefill: admit on prompt
tokens rather than on request count, because a bound of 8 requests says nothing about their sizes (a queue of eight
2,000-token prompts and a queue of eight 200-token prompts are the same bound and not the same work), and chunked
prefill keeps one long prompt from monopolizing the turn. vLLM and SGLang both ship this pair; llama.cpp server has
neither. Second, a shared content-addressed prefix cache: hash the token prefix and share the KV blocks across
requests and across conversations, so a common system prefix is paid once. vLLM's automatic prefix caching and
SGLang's radix cache are that mechanism; Strata's cache is per conversation, and the experiment below shows what
that costs when the prefix is shared across conversations. Third, KV-pressure preemption with a real counter: when
the KV pool is under pressure, preempt the least valuable request and recompute it later, and count the event, so
the dashboard shows pressure instead of a hardcoded 0.

**The conversation-cache experiment: the per-conversation cache does not give cross-conversation prefix reuse.**
Lane A ran with `--conversation-cache-mib 2048`. The metrics view reported `conversation_cache.enabled` true and
`parked` 0, and the three separate requests that shared a 580-token system prefix reported `requests_reused` 0 and
`cached_tokens` 0: the cache was enabled and it gave nothing back. TTFT was 1.507, 1.381 and 1.359 s with the cache
enabled against 1.025, 0.816 and 0.827 s without it, so the enabled arm was the slower one in all three requests.
The setting was therefore reverted to `server.json.pre-convcache-20261210`. The reason is in the engine's own
semantics: `--conversation-cache-mib` is a host-RAM budget for parked conversation checkpoints
(`src/program/generate.cpp:805-816`), keyed by conversation and requiring the prompt cache
(`src/program/generate.cpp:3062`), and the server's view of it counts the parked conversations and the reused
tokens (`serve/server.py:809-818`). Three requests with a shared prefix are three conversations, so nothing is
parked and nothing is reused: the shared-prefix win needs the shared, content-addressed cache described above, not
a bigger conversation budget.

Verification by the parent after the deployment and the observability patch passed 22 focused tests, the full serve
suite (888 tests, 0 failures, 11 skipped) and `just quality` (exit 0). This entry is the record of that deployment,
audit and experiment; the audit's code claims were read from the shipped source at `656ebeb42`, and the deployment,
canary, counter and latency numbers are the deploying session's measurements, which this recording session could
not re-probe because the host was not reachable from it. The recording session's own `just quality` run on the main
machine exited 1, with `serve-tests` erroring 279 of 737 tests on `PermissionError` while binding a socket and the
three C++ checks failing to compile because ccache cannot write its temporary files outside the workspace; both are
the sandbox's write and socket limits, not a change in this entry, which touches documentation and evidence only.

Non-claims. The bound of 8 is a measured test setting, not a universal recommendation, and the shipped default
remains unbounded (`STRATA_MAX_QUEUE_DEPTH` defaults to 0). Production lanes A and B now have the queue bound and
the observability counters, and they do not have the shared prefix cache, token-budget admission, KV-pressure
preemption, a draining health gate, or a connection cap. The comparison figures are quoted from the cited sources
and were not re-measured here; the SGLang and TensorRT-LLM rows are documentation-level claims from upstream
projects that were not reachable from this session. The deployment tree's tokenizer swap changes tokenization and
may change output. The conversation-cache experiment was one lane and one prompt shape. No claim is made about
other engines or models.

## 2026-12-10 — The segmented production-serving roadmap, the DeepSeek serving cues, and the HTTP-limit segment

This entry records three things that belong together. The first is the HTTP-limit segment, which closed two of the
gaps the production-serving audit in the preceding entry found. The second is the production-serving roadmap itself,
segmented into six workstreams that each carry a status, the gaps that remain under it, its dependencies, its
acceptance, its risk and its effort. The third is the set of DeepSeek serving cues, each with the source it was read
from, together with the two cues that are not cues and why. This entry changes documentation and evidence only; no
code, no configuration and no service were touched.

### The HTTP-limit segment

Commit `b3bd38d52` closed the connection-cap and socket-read-timeout rows of the audit table in the preceding entry.
Both bounds are read from the shipped source at that revision.

**The socket read timeout.** `STRATA_HTTP_TIMEOUT_S` defaults to 30 s and 0 means off
(`serve/server.py:288-293`). It is applied as `Handler.timeout` inside `make_handler`
(`serve/server.py:5495-5498`), and `StreamRequestHandler.setup` puts that value on the connection, so a client that
opens a connection and then says nothing is disconnected instead of holding a request thread for good.

**The connection cap.** `STRATA_HTTP_MAX_CONNECTIONS` defaults to 0, which is unbounded and is the old behaviour
(`serve/server.py:294-300`). The cap is a semaphore created in `Server.__init__` and taken in
`Server.process_request` (`serve/server.py:6694-6716`): a connection above the cap is shut down and closed at once
instead of being queued, so the client sees a closed connection and not a request that waits for a free slot. The
slot is released when the request thread ends (`serve/server.py:6724-6730`) and also when the thread never started
(`serve/server.py:6718-6722`), so the cap counts the connections being served and not the connections ever opened.

**The default runtime path is unchanged in the connection dimension and changed in the timeout dimension.**
Unbounded connections remain the default, so a lane that sets nothing behaves as it did. The 30 s timeout is new and
it is recorded as the behaviour change it is: before it, a client that connected and stayed silent held a request
thread until it went away; now that thread ends after 30 s. The connection cap is opt-in, and it is not enabled on
the production lanes.

**Verification.** The parent ran the new focused tests (10 tests OK), the full serve suite (898 tests, 0 failures,
11 skipped) and `just quality` (exit 0) after the change. This session re-ran the focused suite on the main machine
against the shipped tree: `.venv/bin/python -m unittest serve.test_http_limits` ran the 10 tests in 1.69 s and
reported OK. That covers the default, the environment overrides, the timeout, the cap and the slot release. It is a
host-side check of the shipped code and not a lane measurement.

**The lanes.** Both B550 lanes were restarted on the build, answered PONG, and an idle connection to lane A closed
after 30.0 s. Those are the deploying session's measurements. Outbound SSH is blocked in this recording session
(`ssh -o BatchMode=yes -o ConnectTimeout=8 B550 hostname` returned "Connection closed by UNKNOWN port 65535"), so
this entry could not re-probe the host and does not re-measure any of them.

### The production-serving roadmap, in six workstreams

The audit in the preceding entry found ten gaps on the shipped production surface. They are not ten independent
items: they fall into six workstreams, and the dependencies between them decide the order. Each workstream below
carries what is done now, what is still missing, what it waits on, the command or measurement that would close it,
the risk of doing it, and the effort it asks for. This is a plan. Nothing in it is implemented, and the statuses
describe the shipped source at `b3bd38d52`.

#### Workstream 1: the HTTP edge and the request lifecycle

**Status.** The connection cap and the socket read timeout are done (`b3bd38d52`) and are running on both B550
lanes, with the cap left off. The health readiness gate, the authentication on it, the graceful drain and the metric
names are not started.

**Gaps.** `/health` answers HTTP 200, unauthenticated, and it is answered before the auth gate
(`serve/server.py:5848-5850`), so it cannot tell a lane that is being drained from a lane that is ready. SIGTERM
raises `KeyboardInterrupt` and the server goes down with requests in flight; there is no drain
(`serve/server.py:7630-7638`). The metric names promise more than they carry: `vllm:kv_cache_usage_perc` is the
running request's share of the context window and not KV pool occupancy, `vllm:prefix_cache_queries_total` and
`vllm:prefix_cache_hits_total` are the prompt token count and the engine's per-conversation reuse and not a shared
cache's lookups and hits, and `vllm:num_preemptions_total` is a hardcoded 0 because Strata does not preempt
(`serve/prometheus.py:81-100`). The Grafana dashboard already reads the `vllm:` names
(`docs/monitoring/grafana-strata.json` plots `rate(vllm:request_success_total{...})`).

**Dependencies.** The drain needs to know when the queue is empty and the engine is idle, which is workstream 2's
semantics; the corrected metric names need the per-request counters of workstream 6.

**Acceptance.** `/health` returns 503 while the lane is loading or draining and 200 only when it is ready, and it
sits behind the same key as the other endpoints; SIGTERM stops accepting, lets the in-flight requests finish, and
then exits within a bounded wait; the `strata:` metric names carry the real values and the `vllm:` aliases are
either corrected or documented as aliases of them; the dashboard reads the corrected names.

**Risk.** Medium. A readiness gate that fails closed takes the lane out of the balancer while the engine is still
loading, and a drain that waits for a long SSE response must not wait for ever.

**Effort.** Small to medium: one endpoint, one signal handler and one metrics block.

#### Workstream 2: admission and queue semantics

**Status.** The queue bound (`STRATA_MAX_QUEUE_DEPTH`) and the refused, succeeded and failed counters are done
(`5892e5a46`, `19cb98658`, `656ebeb42`) and are running on both production lanes. Prepare-phase admission, the
parallel batch-slot wait, the whole-request deadline and token-budget admission are not started.

**Gaps.** `prepare()` runs before `_queue_admit()`, so tokenization, the tool round and the image fetch and encode
happen before the depth is checked (`serve/server.py:6358` against `serve/server.py:6372`; the responses path at
`serve/server.py:6495`). A parallel request leaves the queue count before `generate_batched()` asks the engine for a
slot, and that wait ends in `GpuBusy` after `BGEN_REFUSALS_MAX` (`serve/server.py:4601`,
`serve/server.py:1652`, `serve/server.py:1519`, `serve/server.py:1839-1840`), so the bound does not cover the wait
for a batch slot. There is no whole-request deadline, only per-write and engine-wait bounds. Admission is on request
count and not on tokens, so a queue of eight 2,000-token prompts and a queue of eight 200-token prompts are the same
bound and not the same work. There is no chunked prefill, so one long prompt can hold the turn.

**Dependencies.** The token budget needs the tokenizer and the model's context window, both already loaded at
admission time. Chunked prefill needs the engine's prefill path to accept chunks. The whole-request deadline sits
against workstream 1's socket bounds, and the two must not fight over the same connection.

**Acceptance.** Admission on prompt tokens with a bound that is stated in tokens, chunked prefill above a stated
prompt length, a request waiting for a batch slot counted as waiting, and a whole-request deadline that ends with a
clear error; each measured on B550 against the current bound of 8 with the same request shape and the same clocks.

**Risk.** High. Admission on tokens changes the refusal behaviour the production lanes are calibrated for, and a
deadline that is one second short truncates real work.

**Effort.** Large: it touches the request path, the engine's prefill path and the admission policy at once.

#### Workstream 3: KV and prefix reuse

**Status.** None of it is done. The engine holds a per-conversation prompt cache and the server keeps no shared
cache, and the experiment in the preceding entry measured what that costs: three separate requests sharing a
580-token system prefix reported `requests_reused` 0 and `cached_tokens` 0 with the cache enabled, and the enabled
arm was the slower one in all three requests.

**Gaps.** A shared, content-addressed prefix cache that hashes the token prefix and shares the KV blocks across
requests and conversations. The PLE n-gram table is already treated as a host-resident prefetched lookup rather than
a RAM-resident table, and that is the shape to carry to Engram. KV quantization after the rotary transform, with FP8
for the local or linear-attention state. KV-pressure preemption with a real counter. CSA2 cross-layer KV and index
reuse, which is a model architecture and not a serving change.

**Dependencies.** The shared cache needs content addressing over token prefixes and a block policy that does not
exist. Preemption needs a KV pool occupancy metric, which is workstream 1's metric names. The quantization-order and
CSA2 items belong to the DeepSeek model family and are gated by the own-quantization rule: an artifact must come
from an RESMP-owned deterministic quantizer over a pinned source checkpoint.

**Acceptance.** A matched control on B550 where three requests that share a prefix report nonzero reused tokens and
a lower TTFT than the per-conversation arm; a preemption counter that moves under a run that fills the KV window;
the PLE path left on direct reads, which measured faster than the RAM-resident arm on this host.

**Risk.** Medium to high. A shared cache that keys on the wrong boundary leaks state across conversations, and
preemption changes the latency of whatever it preempts.

**Effort.** Large.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight", "bytes": 11520258048}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953849856
  }
}
```

#### Workstream 4: speculative decoding

**Status.** The MTP path exists and the counters for offered and accepted draft tokens are exported
(`serve/prometheus.py:96-99`). The verification length is fixed, and nothing of the DSpark-style scheduling is
built.

**Gaps.** A confidence-scheduled verification length, where the number of tokens verified per step follows the
draft's confidence instead of a constant, with the schedule driven by the profiled throughput curves rather than by
the constant alone. An adaptive draft length. MTP telemetry: accepted length per step, accept rate, and the time the
drafting path costs, as counters a reader can graph.

**Dependencies.** The curves are the input to the policy, so telemetry comes first and the policy follows it. The
host-only confidence and variable-length draft-row planner is implemented and passes focused tests, but it is not
wired into the runtime MTP path (`evidence/deepinfer-confidence-varlen-2026-10-20.json`).

**Acceptance.** Telemetry exported and read on a live lane, then a length policy whose accepted-length profile is
recorded and whose decode rate is compared against the current fixed length on the same prompt set, the same model
and pinned clocks.

**Risk.** Medium. A confidence threshold that is mistuned accepts fewer tokens and pays the drafting cost anyway.

**Effort.** Medium.

#### Workstream 5: expert placement and tiering

**Status.** The engine has an expert cache, a slot count and a hot and cold split, and it measures its own hit rate
(99.70 percent on the five-way parameter sweep, 85.3 percent on the 75K-context run). There is no placement file,
no named owner per expert, and no redundant copy.

**Gaps.** Load-driven redundant-expert placement: the placement follows the measured load, and an expert that is hot
enough to be missed gets a second copy where the miss costs most. Explicit primary, secondary and stream ownership,
with a placement file the loader reads. A prefetch depth that is stated rather than implied. PLE and Engram host
offload, which is the DeepSeek-side form of the table tiering Strata already does for PLE.

**Dependencies.** The load signal comes from workstream 6's per-request metrics. The Engram half depends on the
model family. Strata's own measurement that the PLE path is not the bottleneck (a five-way parameter sweep moved
nothing) bounds how much this workstream can win on the served model.

**Acceptance.** A placement file the loader reads, a named owner and a redundancy count per expert, and a measured
expert-cache hit rate and decode rate against the current placement on the same lane and the same model.

**Risk.** Medium. A placement that is right for one prompt shape is wrong for the next, and a redundant copy costs
the VRAM the primary copy needed.

**Effort.** Large.

#### Workstream 6: scheduling and batching

**Status.** The server runs one request at a time by default, `PARALLEL_MAX = 8` caps the engine's batch window
(`serve/server.py:2794`), and the queue is a first-in first-out line with a depth bound. Aging fairness, per-request
metrics and a batching policy are not started.

**Gaps.** Aging fairness, so a request that has waited is not starved by newer arrivals. Per-request metrics, which
is what workstream 4's telemetry and workstream 5's load signal both need. A batching policy that is off by default
and never exceeds 8. Prefill and decode disaggregation, which stays a KV-tier design idea: `docs/KV_DISAGGREGATION.md`
is a target design and says so at the top, the device-level tier and the process-level `--role prefill|decode`
handoff are separate mechanisms with separate evidence, and the lane test did not exercise the handoff.

**Dependencies.** The fairness rule and the batching policy sit behind workstream 2's admission and deadline. The
measured result that concurrency buys no aggregate throughput bounds the whole workstream: output tok/s is flat
across C for both arms and both prompt lengths (`evidence/b550-throughput-vs-concurrency-2026-12-10.json`).

**Acceptance.** The wait distribution shows aging rather than first-come-first-served starvation; a batching policy
that is off by default, never exceeds 8, and is reported in the metrics; per-request counters on the lanes.

**Risk.** Medium. Fairness that is not visible in a metric cannot be told apart from fairness that is not there.

**Effort.** Medium to large.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight", "bytes": 11520258048}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953849856
  }
}
```

### The DeepSeek serving cues

The cues below are mechanisms the DeepSeek-V4.1 model and the engines that serve it use, and what each one would
mean for Strata if it were carried over. They are structural comparisons, not measured ports. The sources are named
per row because the rows differ in what they rest on: rows marked read were read in a local artifact, and rows marked
quoted come from upstream projects whose source or documentation was not reachable from this session.

| Cue | Source | What it would mean for Strata |
| --- | --- | --- |
| Confidence-scheduled verification length for the DSpark-style block | The pinned DeepSeek-V4.1 config (`data/deepseek_v41_manifest.json`: `dspark_block_size` 5, `num_nextn_predict_layers` 3), and the DeepInfer audit that ranked confidence-scheduled variable-length MTP above model-specific work (`evidence/deepinfer-portable-optimizations-2026-10-20.json`); the host-only planner is in `evidence/deepinfer-confidence-varlen-2026-10-20.json` | The number of tokens verified per step follows the draft's confidence instead of a constant, and the schedule is set from the measured throughput curves. Workstream 4 |
| The PLE n-gram table is a host-resident prefetched lookup, not a RAM-resident table | Read locally: `include/strata/ngram/ple_reader.hpp:3-8` (never held in RAM; every row comes from an unbuffered 4 KiB read), `include/strata/kernels/ngram.hpp:159-166` (direct I/O by default, a bounded 1,048,576-row cache, `--ple-io ram` locks the whole table into host RAM), `src/kernels/ngram.cpp:327-331` (direct mode releases the mapping), and the measured result that the RAM arm was 2.5x slower to prefill and 1.9x slower to decode than direct reads on the 91 GiB host | Engram and PLE are looked up, not held. The DeepSeek table gets the same posture the PLE table already has, and the RAM-resident variant is the one to avoid |
| The dense-fallback threshold is an explicit knob | Quoted from upstream DeepSeek sparse-attention reporting, which this session could not reach; the local shape contract already carries that kind of knob: `index_topk` 512, `candidate_blocks` 2048, `candidate_block_size` 8 and a candidate source layer (`include/strata/deepseek/geometry.hpp:71-80`), with `indexer_budget` and `indexer_compress_ratio` on the Qwen4 side (`tools/qwen4exp_moe_probe.py:51-55`) | Where the sparse path falls back to dense is a configured number, not a hardcoded branch |
| Load-driven redundant-expert placement | Read locally: Lucebox's router bias with protected experts and its explicit GPU, second-GPU and SSD expert ownership (`evidence/deepseek-v41-lucebox-baseline.json`), beside Strata's own expert cache (`include/strata/core/expert_cache.hpp`) | Placement follows the measured load, and an expert hot enough to be missed gets a second copy where the miss costs most. Workstream 5 |
| Quantize after RoPE for the KV, with FP8 for the local or linear-attention state | Quoted from upstream DeepSeek-V4.1 reporting for the quantization order; read locally for the layer mix it would apply to: 36 `linear_attention` and 12 `full_attention` layers (`scripts/check_compression.py:132`) | The stored cells are what the attention reads, and the local or linear-attention state carries FP8 |
| CSA2 cross-layer KV and index reuse | Read locally: the pinned config's `kv_source_layer_ids` [2, 8, 14, 20] and `index_source_layer_ids` [2, 8, 14, 20, 24, 28, 32, 36] (`data/deepseek_v41_manifest.json`), the geometry contract (`include/strata/deepseek/geometry.hpp`), and the recorded portable-work list, which names CSA2 cache sharing and hierarchical candidate selection | Future model architecture, not a serving change. Strata needs the second model family before any of it is testable |
| Lucebox's primary, secondary and stream expert ownership with an `O_DIRECT` streamed slot cache, paged serving and shared compressed caches | Read locally: the fetched Lucebox baseline at commit `5ada2a5` (`evidence/deepseek-v41-lucebox-baseline.json`), which records the explicit primary-GPU, secondary-GPU and SSD expert ownership, the `O_DIRECT` streamed slot cache, paged serving, router bias, protected experts, and the CSA2 shared compressed caches with their indexer | A named owner per expert and a stream that keeps its own cache: the shape of workstream 5 |
| vLLM: Engram CPU offload on by default with pinned host UVA tables | Read locally from the recorded landscape: `evidence/deepseek-v41-flash-engine-landscape.json`, `research_findings.mainstream_frameworks.vLLM.offload`, "Engram cpu_offload defaults on with pinned host UVA tables; /dev/shm DP sharing" | The host table is resident by default and the GPU holds the working set |
| SGLang: Engram host table opt-in, with HiCache and Mooncake | Read locally from the recorded landscape: the same file, `research_findings.mainstream_frameworks.SGLang.offload`, "Engram host table opt-in, HiCache, Mooncake; DSpark as the only draft path" | A second and a third tier for the same table, with the host tier opt-in |
| ik_llama.cpp: `-dple` keeps the PLE and Engram tables on file | Read locally from the recorded landscape: the same file, `research_findings.mainstream_frameworks.ik_llama.cpp.offload`, "-dple keeps PLE/Engram tables on file; upstream llama.cpp PR #25294 adds disk-streamed MoE experts", with three open bugs listed beside it | The table stays a file, which is the posture Strata's reader already takes |
| FreeToken streams the two Engram tables from NVMe | Read locally from the recorded landscape: the same file, `research_findings.mainstream_frameworks.FreeToken`, a purpose-built engine whose Engram tables stream from NVMe shards, with DSpark not served | Streaming shards, the same shape as the PLE reader |
| JigSawPT: VRAM 18 GiB to pinned RAM 72 GiB to NVMe, with an O_DIRECT variant | Read locally from the recorded landscape: the same file, `research_findings.niche_and_overfit_ports.closest_strata_analogues`, the llama.cpp fork at commit `8ce0968`, tag `dsv41-v1`. Its published figures (cold 5.12 tok/s, resident 21.27 tok/s on one RTX 5090) are third-party and were not re-measured | The three-tier ladder with pinned host memory in the middle is the one Strata's expert cache already resembles |
| sybil-solutions: experts mirrored from VRAM to pinned RAM, with disk Engram, on one RTX 3090 | Read locally from the recorded landscape: the same file, the EXL3 3090 offload at commit `2b60498`, tiering VRAM mirror to pinned all experts to disk Engram on an RTX 3090 24 GB with about 194 GiB of pinned DDR4 | Mirroring rather than moving: the hot copy stays in VRAM and the mirror answers the misses. The single-card shape is close to B550's 24 GiB cards |
| DwarfStar: `--ssd-streaming` with Engram always disk-mapped, targeting Apple Metal | Read locally from the recorded landscape: the same file, antirez's DwarfStar (ds4) at commit `fc80bd6`, with `--ssd-streaming` expert cache, Engram always disk-mapped and Apple Metal as the primary target | A disk-mapped table on the platform Strata's own toolchain already targets |

Every engine-landscape row above is a third-party reading of upstream source at the cited commit, recorded on
2026-10-18, with no engine built, started or benchmarked for that survey. The JigSawPT, sybil-solutions and
DwarfStar figures are published numbers, not measurements by this project.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight", "bytes": 11520258048}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953849856
  },
  "strata_storage_measurement": {
    "device_key": "b550-root-nvme-4tb",
    "media_class": "flash-3d-nand",
    "rotational": false,
    "metric": "streaming_medium_attribution",
    "pattern": "the medium named by the FreeToken and ik_llama.cpp cues; third-party reported, not measured in this section",
    "role": "the NVMe medium the streaming cues name"
  }
}
```

### The two cues that are not cues

**MLA is not a cue for Qwen4-35B-A3B.** The model Strata serves on the B550 lanes is Qwen4-35B-A3B, and its
attention is grouped-query attention: the model's own config gives 16 query heads over 2 KV heads
(`/Users/kearm/models/Qwen_Qwen4-35B-A3B-BF16/config.json`, `text_config.num_attention_heads` 16 and `num_key_value_heads` 2), the local geometry
contract uses the same shape (`tools/qwen4exp_moe_probe.py:46-47`), and the 30 linear-attention plus 10
full-attention layer mix is a hybrid of linear attention and QSA-style full attention
(`/Users/kearm/models/Qwen_Qwen4-35B-A3B-BF16/config.json`; the 36/12 mix at `scripts/check_compression.py:132`
belongs to the 48-layer artifact). The MLA-shaped config is DeepSeek-V4.1's, with one KV head and low-rank
query and output projections (`include/strata/deepseek/geometry.hpp:56-61`). So the MLA cue is recorded as a cue
for the DeepSeek model architecture, and it is not a cue for the served model.

**DP attention is not a cue either.** Data-parallel attention is a cluster-scale amortisation of an all-to-all: it
needs more than one machine to divide the attention heads across, and SGLang names the imbalance it leaves behind as
a problem that prefill and decode disaggregation solves. That row is quoted from upstream documentation; this session
had no network (`urllib` to `docs.sglang.ai` failed to resolve), so it is reported and was not read here. Strata's own
measurement points the other way: concurrency buys no aggregate throughput. Output tok/s is flat across C for both
arms and both prompt lengths, baseline 74.7 to 77.2 tok/s on short prompts and 22.3 to 22.4 tok/s on long prompts from
C=1 to C=8, and the kv_grow arm 83.5 to 86.3 and 34.7 to 34.9
(`evidence/b550-throughput-vs-concurrency-2026-12-10.json`); the C=24, C=48 and C=96 run recorded in the
concurrency entry accepted the requests and fell in throughput. On one host with one engine, the scheduling lever
is the single-stream rate, not a parallel attention layout. Prefill and decode disaggregation stays a KV-tier design
idea for the same reason: `docs/KV_DISAGGREGATION.md` is a target design and says so at the top, and the device-level
tier and the process-level `--role prefill|decode` handoff are separate mechanisms with separate evidence.

The commands behind this entry, their exit codes and the non-claims are in
[serving-segments evidence](../evidence/b550-serving-segments-2026-12-10.json).

Non-claims. The connection cap is opt-in and is not enabled on the B550 lanes. The 30 s socket read timeout is a
behaviour change: a client that connects and says nothing for 30 s is disconnected where it previously held a
request thread until it went away. The DeepSeek cues are structural comparisons, not measured ports. No DeepSeek
model was run and no DeepSeek artifact was built. The six workstreams are a plan, not an implementation claim, and
the statuses describe the shipped source at `b3bd38d52`. The lane measurements in this entry are the deploying
session's and were not re-probed here, because outbound SSH is blocked in this session. The upstream rows marked
quoted were not reachable from this session. No claim is made about other engines or models.

## 2026-12-10 — The Chinese serving cue map, the mFlashKV idea extraction, the queue taxonomy, the CSA2 and MLA backstop, and two corrections

This entry records five things that were answered or read in one session and that change what this project should
do next. The first is the queue taxonomy: what the DeepSeek serving queues actually are, and which of the queue
mechanisms found in the Chinese serving engines survive a single-host, single-engine port. The second is mFlashKV,
the MiniMax paper and the repository beside it, and a ranked extraction of its ideas. The third is the CSA2 and MLA
hard backstop, with the gate each one needs. The fourth is the correction to how Qwen4-35B-A3B's attention is
described. The fifth is two corrections to earlier text, one in this file and one in `docs/KV_DISAGGREGATION.md`.

This entry changes documentation and evidence only. No code, no configuration and no service were touched.

### The queue taxonomy: the DeepSeek queues are not a queue template

The question answered here was whether the DeepSeek serving queues are a user-facing queue template that a
single-host server copies to get its request queue right. They are not. They are cluster-scale placement and
dispatch mechanisms: they decide where a request's prefill and decode run, how experts are placed across devices,
and how tokens are routed between machines. A template is not what they are.

At Strata's scale they collapse to one FIFO with a bound plus optional batch slots, which is the shape the server
already has: `STRATA_MAX_QUEUE_DEPTH` bounds the queue (`serve/server.py:272`), `PARALLEL_MAX = 8` caps the
engine's batch window (`serve/server.py:2794`), and the ordering is first-in first-out. The cluster-scale
mechanisms have no single-host form to collapse into, because each of them needs more than one machine to divide
the work across.

Strata's own measurements point the same way from the other side. Output tok/s is flat across C for both arms and
both prompt lengths, baseline 74.7 to 77.2 tok/s on short prompts and 22.3 to 22.4 tok/s on long prompts from C=1
to C=8 (`evidence/b550-throughput-vs-concurrency-2026-12-10.json`), and the C=24, C=48 and C=96 run accepted the
requests and fell in throughput (`evidence/b550-high-concurrency-2026-12-10.json`). On one host with one engine the
scheduling lever is the single-stream rate, not a parallel attention layout.

So the useful question is not "which queue template" but "which mechanisms survive the port". The portable ones
are below, each with the source it was read from and what it would mean for Strata. The sources are upstream
projects whose documentation and source were not reachable from this session, so the rows are quoted rather than
read here, and none of them was built, started or benchmarked.

| Idea | Source | What it would mean for Strata |
| --- | --- | --- |
| Mechanism and policy are separate decisions | AIBrix | The engine exposes a mechanism and a separate policy chooses when to use it. Strata's batch window and queue bound become policy knobs rather than hardcoded behaviour. Workstream 6 |
| Prefill admission is separate from ordering | SGLang | Admission asks which requests may start; ordering asks which runs next. That is the split between workstream 2's admission and workstream 6's ordering, and it is why the two workstreams carry separate acceptance |
| Aging keeps a request from being starved | SGLang HRRN | The aging rule that workstream 6 names as a gap has a named upstream counterpart. Workstream 6 |
| Prefix-aware admission over complete blocks | SGLang LPM with the MindIE block rule | Admission accounts for the shared prefix and admits a block only when it is complete, which is the shape a Strata shared prefix cache needs. Workstream 3 |
| Delay instead of refusal | SGLang PrefillDelayer | A request that cannot start immediately waits instead of being refused, which is the difference workstream 2's deadline and the current depth bound draw. Workstream 2 |
| Reorder inside prefill instead of dropping | LMDeploy | The prefill path reorders rather than discards, so a full queue costs latency instead of a refusal. Workstream 2 |
| Periodic expert rebalancing | DeepSeek | Expert placement is rebalanced on a period rather than per request, which bounds the control-plane cost of workstream 5's placement policy. Workstream 5 |
| Locality-aware activation | ServerlessLLM | Activation follows data locality, which on a single host reduces to activating the lane that already holds the bytes. Workstreams 3 and 5 |
| CPU and device work overlap | xLLM | The host-side work for a step overlaps the device step, which is the shape the PLE and expert streaming paths already have to respect. Workstream 5 |
| An owner-agnostic Mooncake KV ABI | Mooncake, against Strata's existing boundary | The KV store interface does not care who owns the bytes. Strata already has this shape as the `KvBlockStore` ABI in `docs/KV_DISAGGREGATION.md` and in the Mooncake boundary entry above. Workstream 3 |

The queue ideas that are not portable are the cluster-scale ones: continuous batching beyond the measured result,
DeepSeek expert parallelism and data-parallel attention, AIBrix distributed KV, MindIE SplitFuse and data
parallelism, and ByteDance live migration. Each needs a second machine or a second engine to mean anything, and the
measured flat throughput curve says the payoff is not on this host.

Two absences are worth recording. Qwen, GLM, Kimi and MiniMax publish no proprietary scheduler in the sources
opened, so there is no fourth-party scheduling design to copy from them. SGLang and MindIE are not checked out
here, so their rows are read from their upstream documentation and not from their source.

### mFlashKV: what the paper is, and what to take from it

**Identity.** mFlashKV is MiniMax's paper arXiv 2612.09588, dated 2026-12-06. It is a 3T-parameter MiniMax-M4
co-design between HBM and SSD. The GitHub repository beside it is only the I/O link: CUDA on SM90+ with DOCA
GPUNetIO, and Ascend 950 with AIV. It is not the serving system, and the serving system is not in the repository.
That distinction governs everything below. The mechanisms can be read and the ideas can be extracted, but nothing in
that repository is a scheduler or a policy to port.

**Mechanisms.** The paper describes a trained two-layer lookahead that predicts the blocks a request will need, a
Softmax Pool that compresses the index to FP4, a 16-token block that equals one 4 KiB page, a global exact-LRU
pool, prefill-tail warming, and GPU-driven RDMA NVMe.

**Measured benefit.** The paper reports 1.5 to 1.8x Janus throughput and 48 to 52 percent lower time per output
token. Those are MiniMax-M4 single-model figures from an unrefereed paper that is three days old. They are recorded
as reported numbers and are not a target for this project.

**Ranked idea extraction.**

| Rank | Idea | Cost | Why, and what it would take |
| --- | --- | --- | --- |
| 1 | Softmax Pool for the QSA indexer | Low | Strata already pools one key per `idx_block` cells into an F32 buffer and scores blocks with a top-k, so an FP4-compressed pooled key is a change to the pooled representation and not a new mechanism. It is training-free to evaluate: pool, compress to FP4, score, and report the selection-flip rate against the F32 baseline. Workstream 3 |
| 2 | Global exact-LRU pool across layers and requests | Medium | One LRU over KV groups rather than one per layer. This is the policy `docs/KV_DISAGGREGATION.md` Gap 2 already describes; the paper's contribution is that the pool is global. Workstream 3 |
| 3 | Warm decode cache from the prefill tail selections | Medium | The selections the prefill already made become the decode cache's warm entries, so the first decode steps do not re-rank what the prefill just ranked. Workstream 3 |
| 4 | Page-aligned KV blocks | Low to medium | A 16-token block that equals one 4 KiB page. Strata's page is already one indexer block of 4 cells (`include/strata/kernels/qsa.hpp:117-119`), so this is a page-size alignment question against the storage page, not a new mechanism. Workstream 3 |
| 5 | Janus-style selection prefetch | Medium, bounded | Prefetch what the selection step names, bounded by a stated depth and a byte budget, because the read-ahead gap in `docs/KV_DISAGGREGATION.md` already names N and the byte budget as the two knobs to measure rather than guess. Workstream 3 |
| 6 | KV representation co-design | High, model-gated | The paper's largest gains come from a KV representation the model was trained for. A model-gated item, not a serving change, and it belongs with the backstop below |
| 7 | The GPU-driven NVMe library: do not port | Not applicable | It requires SM90+ or Ascend 950. The B550's 3090 Ti is SM86, so the library does not run on the host that would have to carry it |

### The CSA2 and MLA hard backstop

These two are decision records. They are not implementation claims, they are not current work, and neither can be
tested on the model this project serves today.

**CSA2, cross-layer KV and index reuse.** The figure is 890 B/token of global KV, about one quarter of V4-Flash and
about one eighth of the persistent form. It requires a model trained for it: the reuse is a property of the
trained weights and not of the serving code. The gate is a second model family, or a Qwen4 fine-tune carrying CSA2
weights. Until one of those exists, the CSA2 item in workstream 3's gap list stays a recorded decision.

**MLA, low-rank latent KV.** The figures are 93.3 percent KV reduction and 5.76x throughput, both from
DeepSeek-V2. Qwen4-35B-A3B is not an MLA model: it is grouped-query attention with 16 query heads over 2 KV heads,
read from the model's own config (`/Users/kearm/models/Qwen_Qwen4-35B-A3B-BF16/config.json`, `text_config.num_attention_heads` 16 and
`num_key_value_heads` 2). The gate is a model trained with MLA.

The MLA row also fixes the reading of the preceding entry. There, MLA was recorded as a cue for the DeepSeek
architecture and not a cue for the served model. That reading holds. What this entry adds is that both CSA2 and MLA
are hard backstops with explicit gates, so they are tracked as decisions with a gate rather than as open items in a
workstream.

### The Qwen4-35B-A3B attention correction

Qwen4-35B-A3B is already block-sparse with a learned pooled-key indexer. It is not full attention, and the
mFlashKV systems ideas therefore apply to it rather than being blocked by it.

The primary source is the model's own config, read locally at `/Users/kearm/models/Qwen_Qwen4-35B-A3B-BF16/config.json`: 16 query heads over 2 KV
heads, `head_dim` 256, `partial_rotary_factor` 0.25 which gives 64 rotated dimensions, an indexer with 4 query heads
and 1 shared key head, `indexer_head_dim` 128, `indexer_budget` 2048 tokens with `indexer_compress_ratio` 4 which
gives 512 blocks, `full_attention_interval` 4, and 40 layers of which 30 are `linear_attention` and 10 are
`full_attention`.

The Strata side is shipped, not proposed. `include/strata/kernels/qsa.hpp:94-95` records the indexer geometry
`idx_n_head 4, idx_dim 128, idx_block 4, idx_top_k 2048`, and `include/strata/kernels/qsa.hpp:111-119` sets the
Qwen4-35B shapes (16 query heads over 2 KV heads, head dim 256, 64 rotated dims, 4 indexer query heads, 128 index
dim, block 4, top-k 2048) with the page equal to one indexer block. `include/strata/core/geometry.hpp:45` carries
`idx_block = 4` and `include/strata/core/geometry.hpp:80` carries `n_layers = 40` for this geometry.
`include/strata/kernels/native_qsa_indexer.hpp:12-18` pins the F16 raw-key cache, the F32 pooling, one pooled key
per four cells and the spare slot. `include/strata/kernels/qsa_select.hpp:8-12` names the two kernels:
`qsa_block_scores`, one warp per query and block with FP32 scores, a relu per indexer head and a sum, and
`qsa_block_topk`, a four-pass radix select over the query's blocks.

So the block-sparse pooled-key indexer exists, Softmax Pool has a place to land, and the prefill-tail and prefetch
ideas have a selection step to hook into. The preceding entry now carries the served model's 30 linear plus 10 full
attention; the 36/12 mix at `scripts/check_compression.py:122-132` belongs to the 48-layer artifact and is kept
only as a distinction.

### The two corrections

**Correction 1, `docs/KV_DISAGGREGATION.md`.** The text said the group LRU policy "is the same shape as the
MFlashKV planner, applied to Strata's existing group rather than a new subsystem". It is withdrawn. The MFlashKV
repository ships wave-split block I/O over bounded-depth queue pairs and no planner, so there is no planner shape to
copy. The exact-LRU group policy is Strata's own design, informed by the paper's concept and not by that
repository's code, and the file now says so.

**Correction 2, this file, in the Qwen4-35B-A3B "what it lacks" list.** The text said "FP8 KV cache
(`include/strata/kernels/kv_stream.hpp:48` offers only F16, Int8, Q4, and Hybrid)". It is withdrawn. `kKvFp8` is 4
and the software-emulated FP8 E4M3fn path exists at `include/strata/kernels/kv_stream.hpp:48-51`, so FP8 KV comes
off the what-it-lacks list. The rest of the list is unchanged and stays: an expert disk-offload tier below the
host-resident one, an MTP drafter derived for the 256x8 geometry rather than Flash-Next's 512x10, a native
multimodal ViT, and FP8 trunk weights.

The commands behind this entry, their exit codes and the non-claims are in
[serving-cues evidence](../evidence/serving-cues-mflashkv-queue-csa2-2026-12-10.json).

Non-claims. No Strata code was changed, and this entry changes documentation and evidence only. No mFlashKV code
was run and no mFlashKV artifact was built. The local MFlashKV checkout and its bundled paper were read by the
parent, but the upstream network was not reachable from the documentation session (`urllib` to `arxiv.org` and to
`export.arxiv.org` both failed to resolve), so the arXiv metadata was not re-fetched and the figures are quoted
from the local paper and the brief. Those figures are MiniMax-M4 single-model results, they are unrefereed, and the paper is three days
old. The queue figures are quoted, not measured: the DeepSeek serving queues, the ten portable queue ideas and the
five not-portable ones were read from upstream documentation that this session could not reach, and no Chinese
serving engine was built, started or benchmarked. Qwen, GLM, Kimi and MiniMax publish no proprietary scheduler in
the sources opened, and SGLang and MindIE are not checked out here. CSA2 and MLA are hard backstops with gates, not
implemented features and not current work. The Qwen4-35B-A3B correction rests on the model's own config and on
Strata's shipped code, both read locally in this session.

## 2026-12-10 — Claims, vision, and owned quantization: the ranked backlog and the artifact facts

This entry records four answers that came out of one documentation pass over the serving surface, and it is
written to be read on its own. The first is the backlog: 42 deduplicated open serving claims plus 2 model-gated
backstops, MLA and CSA2, ranked below by value divided by risk, with the full inventory, the anchors and the
acceptance commands in the evidence receipt. The second is vision: Strata implements a vision path end to end,
from the engine's `GENI`/`SVE1` records through the `strata-vision` sidecar to the server's OpenAI `image_url`
and Anthropic image-block handling, but the deployed B550 lanes do not use it. Both lanes answer `/health` with
`"images": false`, the deployed root carries the `tools/vision/` sources but no built `strata-vision` binary and
no mmproj, and the artifact being served is the blind conversion rather than the engine. The third is owned
quantization: there is no RESMP-owned weight quantizer for any shipped format, every shipped quantized artifact
is produced by llama.cpp's quantizer using our calibration and our recipe, and no numeric quality threshold is
registered anywhere in the repository. The fourth is Neon's capability ranking, a judgment-tier re-ordering of
the same twelve items that agrees with the claims list on two of its twelve ranks, disagrees on two, adds one
item the inventory did not carry, and repeats one prior finding.

This entry changes documentation and evidence only. No code, no configuration and no service were touched.

### The ranked claims

The 42 open claims are deduplicated across `docs/architecture.md`, the serving-era receipts in `evidence/` and
the sixteen worker reports in `build/reports/production-serving-2026-12-10/`. The rank is value divided by risk
under the definitions in the claims report: value is user-visible impact times how much the item unblocks, and
risk is the chance of harm times the blast radius. The order is a judgment, not a measurement, and the effort
column uses the repository's own scale.

| Rank | ID | Claim | Status | Impact | Effort |
|---:|---|---|---|---|---|
| 1 | C01 | No shared, content-addressed prefix cache across requests/conversations; measured `requests_reused 0`, `cached_tokens 0`, and the cache-enabled arm slower on all 3 requests | proposed | med-high | large |
| 2 | C02 | `vllm:` metric names promise more than they carry; Grafana reads 19 of them; `num_preemptions_total` hardcoded 0 | proposed | low risk, operator-facing | small |
| 3 | C03 | Clocks/thermals not locked, no post-restart warmup suite, <1% CV unproven | proposed | gates every measurement | small-med |
| 4 | C04 | One 2 s TTFT SLO for all context classes; goodput reads 0.00 for long prompts | proposed | goodput column meaningless | trivial |
| 5 | C05 | Shipped defaults unbounded: `STRATA_MAX_QUEUE_DEPTH=0`, `STRATA_HTTP_MAX_CONNECTIONS=0`; cap off on lanes | implemented / decision open | default install unprotected | small |
| 6 | C06 | `/health` always 200, unauthenticated, answered before the auth gate | endpoint shipped, readiness proposed | balancer routes to dead lane | small-med |
| 7 | C07 | No graceful drain on SIGTERM; restart cuts in-flight streams | proposed | every restart truncates streams | small-med |
| 8 | C08 | `prepare()` runs before `_queue_admit()`; bound does not cover tokenization/tools/image fetch+encode | proposed | refused work still pays encode; image encode head-of-line blocks | med |
| 9 | C09 | No whole-request deadline; one wedged request can hold a slot for 900 s | proposed | full refusal at bound 8 | med |
| 10 | C10 | Every B550 lane number was single-sourced and un-re-probed | now live re-verified this turn | epistemic status of all lane claims | trivial |
| 11 | C11 | Deployed tree is a hand-patched staging root; missing `tools/` caused a live crash-loop; no reproducible manifest | proposed | repeat takes a lane down | small-med |
| 12 | C12 | Softmax Pool FP4-compressed pooled key for the QSA indexer | proposed | training-free to evaluate | low |

Ranks 13 through 42 are carried in the evidence receipt at
[claims, vision, and quantization evidence](../evidence/claims-vision-quantization-2026-12-10.json), one entry per
claim with its id, status, anchor, impact, risk, effort and acceptance command, and in the claims worker report at
`build/reports/production-serving-2026-12-10/claims.txt`, which carries the anchor and the acceptance command for
every one of them. The two backstops are gated decisions rather than open work and are not ranked: MLA needs a
model trained with MLA, and the served model is grouped-query attention with 16 query heads over 2 KV heads read
from the model's own config, while CSA2 needs a second model family or a Qwen4 fine-tune carrying CSA2 weights.

### Vision: implemented in Strata, absent from the deployed lanes

**The checkpoint facts.** The upstream BF16 snapshot at
`/Users/kearm/models/Qwen_Qwen4-35B-A3B-BF16` ships a complete Qwen3-VL-style ViT: 33 shards, 1,466 tensors, of
which 333 are `model.visual.*`, made of 27 blocks times 12 tensors, 6 merger tensors, 2 `patch_embed` tensors and
1 `pos_embed`, living in shards 11, 31, 32 and 33 of 33. Both MLX conversions ship none: the MXFP4 artifact has
1,262 tensors and 0 vision tensors, and the dense artifact has 1,906 tensors and 0. The three counts come from
the safetensors headers, not from the index, and the index agrees on the totals. All three `config.json` files
carry the same `vision_config` (depth 27, hidden size 1152, out hidden size 2048, patch size 16, spatial merge 2,
temporal patch 2, `num_position_embeddings` 2304, `deepstack_visual_indexes` empty), the architecture string
`Qwen4MoeForConditionalGeneration` and `image_token_id` 248056. The projector output width of 2048 equals the
engine's `n_embd` for this geometry, and the image pad token equals the hardcoded `kImagePad` in the engine, so
the width and token contracts already hold.

**The live B550 probe.** A read-only probe on `b550-zt` at 2026-12-10T08:13 to 08:14Z returned hostname `b550`;
`strata-qwen4.service` and `strata-qwen4-b.service` both `active`; both lanes answering `/health` with
`loaded: true`, `"images": false` and `api_key: true`; and both GPUs as RTX 3090 Ti with 24,564 MiB and distinct
UUIDs. The metrics grep returned no matching lines, so the queue counters are not live-verified by that probe.
The deployed root carries the `tools/vision/` sources but no built `strata-vision` binary and no mmproj. The
served artifact is the blind one, not the engine.

**The Strata path.** `src/program/generate.cpp` takes `--vision` (`src/program/generate.cpp:2789`), validates
`kImagePad = 248056` (`src/program/generate.cpp:11213`), reads `GENI` requests (`src/program/generate.cpp:12314`)
carrying `SVE1` embedding records whose width it checks against `g.n_embd`, and assigns the 2-D M-RoPE position
table. `tools/vision/strata_vision.cpp` is the resident mtmd-based encoder that produces those records.
`serve/server.py` holds the `Vision` class (`serve/server.py:2392`), accepts OpenAI `image_url` parts and
Anthropic image blocks, and appends `--vision` to the engine arguments when the configuration carries a
`"vision"` section (`serve/server.py:2770`). The path is exercised with synthetic embeddings
(`tools/conversation_cache_isolation.py`) and with mocked encoders (`serve/test_vision_busy.py`,
`serve/test_vision_elastic.py`, and the vision cases in `serve/test_server.py`), and it is measured only for
text-output invariance (`bench/results/2026-09-24-vision/vision.json`, `flag_identical: true`). No real image has
been encoded through `strata-vision` for this model, and no Qwen4-35B mmproj exists on this host.

**The minimal path to vision on the lanes.** Five steps, in order. A `qwen4exp` text GGUF of Qwen4-35B-A3B, which
the lanes already run. A QWEN3VL-projector mmproj of width 2048, either the asset Unsloth reportedly publishes
or one converted from the BF16 snapshot. A CUDA build of `strata-vision` on the target host. A `"vision"`
configuration section on the lanes. Then the tests: the unit tier, one image through `strata-vision` asserting
`READY 2048` and an `SVE1` record of width 2048, one `/v1/chat/completions` request carrying an `image_url`, and
a same-day text-only control for the encoder's VRAM cost. `setup.py` ships an mmproj only for the Flash-Next,
Swift, Coder and Unsloth families, and Qwen4-35B-A3B is not a `setup.py` family at all.

**The converter gap.** Self-conversion is the one step with a code blocker.
`third_party/llama.cpp/conversion/__init__.py:243-244,344` maps only `Qwen4ExpForCausalLM` and
`Qwen4ExpForConditionalGeneration`, so `get_model_class` raises
`NotImplementedError("Architecture 'Qwen4MoeForConditionalGeneration' not supported!")` for this checkpoint. The
fix is two map entries, and the right place to apply it is `setup.py`'s existing llama.cpp patch mechanism, since
`third_party/llama.cpp` is git-ignored and pinned. Everything else already lines up: the vision tensor names and
shapes match `Qwen3VLVisionModel`'s expectations, with `patch_embed` kt=2 and no deepstack tensors. Conversion
needs a host where torch imports, which here means B550, because local torch is blocked.

### Owned quantization: what exists, what is missing, the thresholds

**The split.** What the project owns today is the calibration identity (`tools/standard_imatrix.py`, which pins
the dataset revision, the matrix hash, the tokenizer revision and the token-file hash), the recipe and the pack
relayout (`tools/iq_pack.py` and `tools/strata_pack.py`, measured bit-exact over 757,139,840 blocks across 1,021
tensors), the dequantizer, and CPU and CUDA parity for the formats that already exist. What it does not own is
the block quantization for every shipped format, which is llama.cpp's; MXFP4, which has recognition only and no
kernel and no quantizer anywhere in `src/`, `include/` or `sycl/`; and any numeric quality gate.
`tools/optimizer_gate.py` names a `heldout_kl_gate` artifact and checks no value against it, and
`evidence/gsq-rco-prune-heal-quantize-plan.json` requires a "pre-registered threshold" that exists nowhere as a
number. The only owned block codec is Q2_0, and it has no shipped artifact and no model-quality measurement.

**The measured quality we own is small and is labelled as such.** One perplexity comparison over 1,024 scored
positions gives 2.3960 for the IQ4_XS plus IQ4_NL pack against 2.4526 for the BF16 source, a difference the
evidence itself calls "a not-garbage sanity check, not evidence of a true quality gain". The Strata pack KL
figures cover 36 prompts and 5,760 tokens, which the same evidence calls too small to rank against the community
ladder. The community anchors are transcribed rather than measured: UD-IQ4_XS at mean KL 0.063 and 93.9 percent
top-1, UD-IQ3_XXS at 0.067 to 0.080 and 93.4 to 92.8 percent, UD-IQ2_XXS at 0.198 and 88.0 percent, and NVFP4
W4A4 at 88.2 percent top-1.

**The missing documentation is a defect, not an oversight.** `docs/q2_0-contract.md`, `docs/pack-format.md` and
`docs/activation-contract.md` are referenced from 12 or more source locations, including
`tools/gguf_writer.py:14`, `tools/strata_pack.py:4`, `include/strata/artifact/dequant.hpp:8`,
`include/strata/kernels/quantize_act.hpp` and `src/core/layer.cpp:131`, and they never existed in git history.
The Q2_0 codec contract therefore lives only in a Python docstring and a C++ header comment. The gate does not
catch this because `scripts/check_docs.py` validates local links only inside `README.md` and `docs/README.md`.

**The thresholds below are proposed.** None of them is registered in the repository, and none of them is a gate
that any tool enforces today. The measurement floor matters as much as the numbers: KL below about 0.045 sits
inside this architecture's routing-flip floor and cannot discriminate, so no sub-0.045 gate may be written, and
every KL must be measured end to end on the full model, because single-layer probes on this model differ by 64
times between layer 0 and layer 39.

| Class | Metric | Proposed threshold | Anchor |
| --- | --- | --- | --- |
| W4 | Δlog-PPL against the BF16 source on the same held-out tokens, at least 4,096 scored positions | point at most +0.01, one-sided 95 percent CI upper bound at most +0.02 nats per token | our own IQ4_XS plus IQ4_NL Δlog-PPL of -0.0233, under-powered at 1,024 positions |
| W4 | Top-1 agreement, teacher-forced argmax against the BF16 source, at least 50,000 positions | at least 93.9 percent | community UD-IQ4_XS at 93.9 percent |
| W4 | End-to-end mean per-token KL against BF16 reference logits | at most 0.063, p99 at most 1.0, maximum reported | community UD-IQ4_XS at 0.063; our Q2_0 expert-set mean 0.063 with a maximum of 4.1 |
| W4 | Task accuracy panel over GSM8K, MMLU-Pro, HumanEval+ and AIME | mean recovery at least 95 percent of BF16, no task below 90 percent | ISTA-DASLab recovery of 95.3 to 100.2 percent |
| W3 | Δlog-PPL, top-1, mean KL | at most +0.03 with CI at most +0.05, at least 92.8 percent, at most 0.080 | community UD-IQ3_XXS at 0.067 to 0.080 and 93.4 to 92.8 percent |
| W2 | Δlog-PPL, top-1, mean KL | at most +0.08 with CI at most +0.12, at least 88.0 percent, at most 0.198 | community UD-IQ2_XXS at 0.198 and 88.0 percent |
| W4A4 activation class | End-to-end mean KL, top-1, Δlog-PPL | at most 0.12, at least 88.0 percent, at most +0.02 | community NVFP4 W4A4 at 88.2 percent top-1 |
| Owned format, reconstruction | Pack exactness | `decode(pack) == dequant_ggml(source)` bit for bit, every tensor, re-read from disk, zero violations | the existing rule, kept unchanged |
| Owned format, reconstruction | Relative RMS error of dequantized weights against the BF16 source, per tensor | at most 2.0 percent for W4, 3.5 percent for W3, 6.0 percent for W2 | proposed; format bounds |
| CPU and CUDA parity | Kernel output against the pinned ggml-cpu reference | at most 1e-6 relative on integer paths, at most 1e-3 on FP4 paths | existing activation agreement at 1.461e-06 |
| Calibration identity | Mandatory receipt fields | source revision and sha256, tokenizer revision and sha256, calibration dataset revision, sha256, shape and token count, held-out sha256 with window-disjoint calibration, quantizer binary sha256, recipe sha256, host, date | the pieces exist in `tools/standard_imatrix.py` and `tools/quant_candidate_plan.py`; the joint receipt does not |

Two of these gates must stay separate because they answer different questions. The pack-exactness gate says the
transport is faithful; the KL, perplexity and top-1 gate says the weights are good. Passing the first says
nothing about the second.

**The ranked campaign.**

| Rank | Item | Why now | Done when |
| ---: | --- | --- | --- |
| 1 | Write the three missing format contracts and a numeric threshold registry | the contracts are cited by 12 or more sources and never existed; the registry would give the repo a threshold to point at | contracts reconstructed from code and the xcheck measurements, registry versioned as `data/quant-quality-thresholds.json`, and `scripts/check_docs.py` extended to scan source comments for `docs/*.md` references |
| 2 | Add `tools/quant_quality_gate.py` | it fills the hole `optimizer_gate.py` names without filling | it refuses any receipt missing a bound identity, evaluates perplexity, top-1, KL and task accuracy against the registry, and returns PASS or FAIL with the failing metric printed |
| 3 | Build the RESMP-owned deterministic quantizer for one format | this is the literal meaning of "our own"; MXFP4 first because it is recognition-only today and sits in the modern 4-bit band, Q2_0 second because its codec is already owned | pinned checkpoint to per-tensor recipe to double-precision block quantization to a reconstruction receipt that passes the exact and bounded gates, with the quantizer binary sha256 recorded |
| 4 | Calibration and held-out split discipline | the current check is a file-hash inequality, not window-level disjointness | `tools/standard_imatrix.py` emits calibration and held-out streams with disjoint windows, both hashed and both bound into the quality receipt |
| 5 | End-to-end quality harness | every quality number the project owns is either 1,024 positions or 5,760 tokens | one tool runs the same held-out token file through the BF16 source and the quantized artifact on B550 and emits Δlog-PPL, top-1 agreement, mean, p99 and maximum KL, and task accuracy deltas at 50,000 positions or more |
| 6 | CPU and CUDA parity for the new format | parity must precede promotion rather than follow it | parity binaries following the existing pattern, with the Blackwell-only W4A4 caveat recorded as a packaging limit rather than a capability claim |
| 7 | Same-day performance control | a quality pass must not silently cost throughput | matched same-day VRAM, prompt tok/s and decode tok/s against the current control, with the hardware named |
| 8, later | Joint RCO and quantization search over the imatrix-seeded Hessian hook | a real design opportunity, but a research lane that needs items 3 to 5 to exist before a mask can be judged | only after items 3 to 5 |

### Neon's capability ranking

Neon is the judgment tier, not a measurement. The run was `20261210T080919-474a3d2e` on the `agy-neon-high`
lane, model `gemini-4-neon-high`, tier `frontier`, mode `agentic-ro`, conversation
`aef0afda-2a17-4085-a2d8-0e453c028e80`, duration 425,267 ms, status SUCCESS. The full report is
`build/reports/production-serving-2026-12-10/neon-ranking.txt`. The report contains no new hardware measurement;
the lane and GPU facts it cites are prior evidence, and its ordinal order is a judgment.

Neon's re-ranked top twelve, in its own order: (1) live B550 lane state and the hand-patched deploy root;
(2) `prepare()` before `_queue_admit()`, including the non-streaming and image-generation bypass; (3) the
connection cap being off plus no whole-body or whole-request deadline; (4) `/health` always answering 200 plus
no graceful drain; (5) the contending two-lane topology, with `--kv-grow` and `--batch` untested at concurrency
24 and above; (6) parallel batch-slot wait escaping the queue bound plus count-only admission; (7) misleading
`vllm:` metrics and missing per-request, queue-wait and MTP telemetry; (8) no shared content-addressed prefix
cache; (9) the unstabilized rig and the single-SLO goodput artifact; (10) the external repack dependency and
the missing owned quantizer and quality gate; (11) Qwen4-35B-A3B vision enablement; and (12) `just quality`
being blind to CUDA compile breaks, plus the K=8 and HIP parity defects.

**Where Neon disagrees with the claims list, explicitly.** It moved the lane-state and deploy-root item from
rank 10 to rank 1, arguing that it changes the epistemic status of every other claim. The live probe recorded
above partially retires that item: both services are active and both lanes are healthy, while the deploy-root
reproducibility and the binary-skew concerns remain open. It demoted the shared prefix cache from rank 1 to
rank 8, which follows from the measured flat-throughput curve: on a rig where concurrency buys no aggregate
throughput, the single-stream rate is the lever, and a shared prefix cache does not raise it. It added a
two-lane contention claim that the 42-item inventory did not carry: the two lanes together delivered 94.4 tok/s
against 98.4 tok/s for GPU1 alone, and one layer-split engine reached 109.1 tok/s in total, from
`evidence/b550-two-tier-and-emulated-fp8-2026-12-09.json`. It also repeated the prior P2P finding, that
`cudaMemcpyPeer` returns success while leaving the destination unchanged and that P2P is default-off, which is
a repetition of prior evidence rather than a new disagreement. **Where Neon agrees with the claims list**, its
ranks 2 and 3 match the independent read of C08 and C09. Where the two disagree, both orders are recorded here
and in the receipt, and the live probe is the tiebreaker for lane state only.

**Neon's stale-documentation findings**, folded into the corrections below: README, MODELS and HOW_IT_WORKS
still present the single-model 125B and 24,576-expert claim while the compiled and served geometry is
Qwen4-35B-A3B; the 36-linear and 12-full layer mix belongs to the 48-layer Flash-Next artifact and is already
distinguished from the served 30 and 10 at :5828, so it is not carried as a correction; the superseded 7.14 MiB
per 1K KV figure survives beside the corrected 5.625 MiB per 1024 cells;
`docs/KV_DISAGGREGATION.md` contradicts itself on whether the hooks have ever run; `docs/UNSLOTH_Q6.md` and
`docs/MODELS.md` each contain an internal contradiction; `docs/semantics.md` is a fourth dangling contract
reference; `docs/DETAILS.md` presents the `vllm:` metrics as vLLM-equivalent and omits the queue, timeout and
connection variables; `docs/architecture.md:5415` says "22 focused tests OK" while the worker report recorded
FAIL, but that verdict was the sandbox's loopback-bind denial and explicitly not a defect in the commit, so it is
a verification-state gap rather than a demonstrated false claim; `http-limits-verify.txt:24` cites the wrong
server line; the claims report overstates `--vision` as having no raw-pixel path; and the Optuna correction
mislabels an 8.25 percent spread as 4 percent.

### Corrections and non-claims

**Correction 1, C10 is no longer unknown.** The live probe on `b550-zt` at 2026-12-10T08:13 to 08:14Z returned
hostname `b550`; `strata-qwen4.service` and `strata-qwen4-b.service` both `active`; both lanes answering
`/health` with `loaded: true`, `"images": false` and `api_key: true`; and both GPUs as RTX 3090 Ti with 24,564
MiB and distinct UUIDs. The metrics grep returned no matching lines, so the queue counters are still not
live-verified by that probe, and the C10 row in the table above carries the status this turn's probe earned
rather than the "unknown" it was carrying before.

**Correction 2, the vision note is corrected rather than repeated.** "Qwen4-35B declares `vision_config` but
ships 0 vision tensors" is true of the two MLX conversions and false of the upstream BF16 checkpoint. The BF16
snapshot ships 333 vision tensors across 33 shards. The blind artifact is the MLX one, and the served lanes run
the blind one.

**Correction 3, the stale line about `--vision`.** The "what it lacks" list in this file names a native
multimodal ViT at `docs/architecture.md:4781`, repeated in the correction paragraph at `docs/architecture.md:5845`.
The claims report rendered that anchor as "`--vision` takes pre-computed embeddings only"; the string `--vision`
did not occur anywhere in this file before this entry was appended, so the paraphrase overstates the text while
the underlying point stands in a narrower form. The server accepts OpenAI `image_url` parts and Anthropic image
blocks and spawns `strata-vision`
(`serve/server.py:2392`, `serve/server.py:2770`), so the raw-pixel path exists in Strata. What is missing is the
mmproj and the encoder deployment on B550, not the server path. A native in-engine ViT, as opposed to the
`strata-vision` sidecar, is genuinely absent.

**Correction 4, the docs gate misses source-comment references.** Three missing format contracts are cited from
12 or more source files and pass `scripts/check_docs.py` because that script validates links only in `README.md`
and `docs/README.md`. `docs/semantics.md`, named by Neon, is a fourth reference of the same kind. A gate that
walks source comments for `docs/*.md` references would have caught all four.

A separate gate repair in the same pass added the missing `strata_resident_budget` and
`strata_storage_measurement` declarations to the pre-existing Workstream 3, DeepSeek-cues and 2026-12-10 segments
sections, and to `evidence/b550-serving-segments-2026-12-10.json`, so `just quality` exits 0. The figures are the
established budget and the manifest device attribution, not new measurements.

**Non-claims.** No model was downloaded or run, no image was encoded, no mmproj was built or loaded, and no
quantization was run. No Strata code was changed; this entry and the receipt beside it are documentation and
evidence only. No production service was restarted. The B550 facts above come from read-only SSH probes at
2026-12-10T08:13 to 08:14Z taken by the parent session; the documentation session that wrote this entry could not
reach the host, because `ssh b550-zt hostname` exited 255 with "Operation not permitted" and the LAN alias
`B550` exited 255 with "Connection closed by UNKNOWN port 65535", so those lane facts are quoted rather than
re-probed here. Neon's ranking is a judgment-tier read of the repository, not a measurement; its ordinal order
is a judgment and any number in it is not acceptance evidence. The quantization thresholds in this entry are
proposals, and no tool in the repository enforces them.

The commands behind this entry, their exit codes and the non-claims are in
[claims, vision, and quantization evidence](../evidence/claims-vision-quantization-2026-12-10.json).

## 2026-12-10 — mFlashKV versus Optane math: why the 14.8x slowdown was 95 percent software and what Optane revives

No Optane-versus-mFlashKV queue-depth, latency, or read-amplification math existed in Strata before this pass. Strata
had only run one 2026-10-20 exFAT `--kv-tier` cold control (`evidence/b550-optane-cold-kv-2026-10-20.json`) that
moved `102.26 GB` (`102,262,702,080` bytes) across `756,560` L2 reads (`1,348.3 us` amortized per read, `93.51 MB/s`
over total tier-on time or `94.12 MB/s` over prompt-on time) and recorded a `14.84x` prompt and `28.97x` decode
slowdown (`1,020.10 s` combined exposed delta). Live `fio --direct=1 --ioengine=libaio` probes on B550's XFS
`/mnt/optane` (`ET000750KWJTF`, `8086:2701`, PCI `0000:05:00.0`, `LnkSta 8GT/s x4`, 1% wear, `1.50 PB` written,
`52,385` power-on hours, `0` integrity errors) confirm that only **4.7%** (`63.64 us` / `1,348.3 us`, exact `4.72%`)
of that cold-KV stall was Optane device latency, while **95.3%** (`1,284.7 us` per read, exact `95.28%`) was exFAT,
buffered `KvFileStore::open` without `O_DIRECT` (`src/core/kv_file_store.cpp:134`), per-read `std::vector`
allocation, byte-by-byte CRC32, 32-iteration `read_block`/`scatter_block` copying into `QsaState::host`
(`src/core/kv_tier_hooks.cpp:262-269`), synchronous `read_group` blocking (`src/core/kv_tier_hooks.cpp:249`), and
`--kv-tier-l1 8` thrashing a `99.00 MiB` working set (`l2_write_bytes = 103,809,024 B`, `768` groups) into
**985.1x** (`985.104x`) read amplification (`95.18%` L1 miss rate). On 4 KiB QD1 random reads, B550's Optane measures
`12.99 us` p50 / `18.56 us` p99 (`58.8k-59.4k` IOPS), which is **2.49x faster p50** than mFlashKV's own local SSD
(`32.3 us` p50 / `37.1 us` p99, Table 1 of `MFlashKV-MiniMax.pdf`) and **5.05x faster p50** than mFlashKV's single
remote read (`65.6 us` p50 / `82.4 us` p99), while eliminating NAND garbage-collection tails (`18.56 us` p99 vs
`6,259 us` p99 on B550's 84%-full root NVMe).

**Live B550 Optane versus Root NVMe and mFlashKV SSD measurements (`2026-12-10`).** Host B550 holds `91 GiB` RAM
(`45 GiB MemAvailable`) and dual RTX 3090 Ti cards (`23,584/23,620 MiB` VRAM used at probe time out of `24,564 MiB`
per card). Optane `ET000750KWJTF` (`b550-p4800x-750g`) was probed on XFS `/mnt/optane` (3.8 GB shard file, `468 GiB`
free), and Root NVMe `CT4000P3PSSD8` (`b550-root-nvme-4tb`) on 84%-full ext4 `/` (545 MiB arrow file), with
`fio --direct=1 --ioengine=libaio` alongside mFlashKV paper Table 1 (`MFlashKV-MiniMax.pdf`, p. 7).

| Workload (`direct=1`) | Optane XFS (`ET000750KWJTF`) | Root NVMe 84%-full ext4 (`CT4000P3PSSD8`) | mFlashKV Table 1 SSD |
| --- | --- | --- | --- |
| 4 KiB `randread` QD1 | `58.8k-59.2k` IOPS, `230-231 MiB/s`, `13.37 us` mean (`12.99 us` p50, `18.56 us` p99, `40.70 us` p99.9, `73.9 us` max) | Latency pass: `483` IOPS (`2,061.89 us` mean, `6,259 us` p99, `8,143 us` max); clean sweep: `7,415` IOPS (`29.0 MiB/s`); clean-area 2026-12-08 baseline: `16.2k-16.5k` IOPS (`56.85-57.73 us` mean, `59.65-60.16 us` p99, `4,480.7 us` max) | Local `fio` QD1: `32.3 us` p50 / `37.1 us` p99; remote single: `65.6 us` p50 / `82.4 us` p99 |
| 4 KiB `randread` QD4 / QD8 | QD4 `166k` IOPS (`648 MiB/s`); QD8 `169k` IOPS (`659 MiB/s`) | QD4 `27.4k` IOPS (`107 MiB/s`); QD8 `48.9k` IOPS (`191 MiB/s`) | Not reported per QD |
| 4 KiB `randread` QD16 / QD32 | QD16 `169k` IOPS (`658 MiB/s`); QD32 `166k` IOPS (`649 MiB/s`) | QD16 `79.0k` IOPS (`309 MiB/s`); QD32 `115k` IOPS (`450 MiB/s`) | Remote 64-block batch: `137.0 us` p50 / `155.7 us` p99 (`2.14 us/block`); 8 SSDs QD128: `20.6 MIOPS` `fio` / `28.2 MIOPS` GPU |
| 128 KiB `randread` | QD1 `13.9k` IOPS (`1,737 MiB/s`); QD16 `20.1k` IOPS (`2,518 MiB/s`); QD32 `20.1k` IOPS (`2,518 MiB/s`) | Not re-run at 128 KiB | Not reported |
| 132 KiB `randread` (exact `135,168 B` INT8 group) | QD1 `13.5k` IOPS, `1,737 MiB/s` (`1,822 MB/s`), `63.64 us` mean, `92 us` p99, `130 us` max; QD4 `19.5k` IOPS, `2,519 MiB/s` (`2,642 MB/s`), `194.11 us` mean, `229 us` p99, `305 us` max; QD8/16/32 saturated at `19.5k` IOPS (`2,518-2,519 MiB/s`) | QD1 `790-1,536` IOPS (`102-198 MiB/s`), `1,255.33 us` mean, `5,669 us` p99, `84,907 us` max; QD4 `983-5,760` IOPS (`127-743 MiB/s`), `4,056.44 us` mean, `6,456 us` p99, `13,974 us` max; QD16 `10.8k` IOPS (`1,391 MiB/s`) | N/A (`4 KiB` blocks) |
| 1 MiB sequential `read` QD16 | `2,547` IOPS, `2,547 MiB/s` (`2,671 MB/s`) | `2,870` IOPS, `2,871 MiB/s` (`3,010 MB/s`), faster than Optane on bulk sequential | Host SSD `1/4` PCIe lane count vs GPU host interfaces |

**KV geometry, cold-KV decomposition, counterfactuals, and C=24+ restore math.** MiniMax-M4 in `MFlashKV-MiniMax.pdf`
has `66` offloaded layers with Shared-KV MQA (`256 B/tok/layer` FP8, `16` tokens/block = `4,096 B` / `4 KiB`),
touching `512 KiB/layer` (`33.0 MiB/step` before dedup) and moving `5.9-205.9 MB/step` across `32` SSDs at
`BS=10..128`. By contrast, Strata's served `Qwen4-35B-A3B` has `40` layers (`30` GDN linear layers with `0` KV
growth plus `10` QSA sparse attention layers at `full_attention_interval=4`), `2` KV heads, `head_dim=256`,
`page_size=4` tokens/block, and `idx_top_k=2,048` tokens (`512` blocks). From `src/core/kv_tier_hooks.cpp:25-49`
and `include/strata/kernels/kv_*.hpp`: FP16 is `2,048 B/tok`, `8,192 B` per 4-token block (`2.00 x 4K`),
`262,144 B` per 32-block group (`256 KiB`, `0 mod 4096`), `40.00 MiB` top-2048 across 10 layers; INT8 and FP8 are
`1,056 B/tok`, `4,224 B` per block (`1.031 x 4K`, unaligned), `135,168 B` per 32-block group (`132 KiB` =
`33 x 4,096 B`, `0 mod 4096`), `20.62 MiB` top-2048 across 10 layers (`10.31 GiB` per 1M-ctx slot); K8V4 is
`816 B/tok` (`512+16+288` from `kv_tier_hooks.cpp:30-33`, whereas `docs/OPTANE_KV_TIER.md:160` lists `1,104`),
`3,264 B` per block, `104,448 B` per 32-block group (`2048 mod 4096`, needing `64` blocks = `208,896 B` for 4K
alignment); and Q4_0 is `576 B/tok`, `2,304 B` per block, `73,728 B` per 32-block group (`72 KiB` = `18 x 4,096 B`,
or `36,864 B` for `16` blocks), `11.25 MiB` top-2048 across 10 layers (`5.625 GiB` per 1M-ctx slot, matching
`evidence/b550-optuna-and-kv-correction-2026-12-10.json`).

In the 2026-10-20 cold-KV control (`evidence/b550-optane-cold-kv-2026-10-20.json`), `l2_write_bytes = 103,809,024 B`
(`99.00 MiB` across `768` groups = `64` groups/layer across `12` Flash-Next QSA layers at `135,168 B/group`), while
L2 served `756,560` reads (`102,262,702,080 B` = `95.24 GiB`), with `l1_hits = 38,313` and
`engine_host_restores = 794,873`: a `4.82%` L1 hit rate, `95.18%` miss rate, and `985.104x` read amplification
caused by `--kv-tier-l1 8` against a 64-group/layer working set (sizing L1 to 64 groups across Qwen4-35B's 10 QSA
layers takes `82.50 MiB` total). Dividing the exposed delta `1,020.10 s` (`1,013.29 s` prompt + `6.81 s` decode) by
`756,560` reads yields `1,348.33 us/read`, of which Optane 132 KiB QD1 is `63.64 us` (`4.72%`) and software/exFAT is
`1,284.69 us` (`95.28%`). Holding the exact `756,560` reads fixed and fixing only `O_DIRECT`/zero-copy on XFS cuts
device read time to **48.15 s** at Optane QD1 / **38.80 s** at Optane QD4 (21x to 26x faster than `1,020.10 s`), vs
**769.64 to 949.73 s** on B550's root NAND. At mFlashKV's `93.8%` L1 hit rate (`49,282` misses across `794,873`
restores), device read time drops to **3.14 s** at Optane QD1 / **2.53 s** at Optane QD4 versus **50.13 to 61.87 s**
on root NAND. Inside Qwen4-35B's 4-layer inter-QSA decode window (`0.760 ms` at the measured `7.6043 ms/tok`
layer-split decode, `0.879 ms` at the measured `8.791 ms/tok` kv-grow decode), Optane QD4 (`19.5k` IOPS at
132 KiB, `166k` IOPS at 4 KiB) delivers **14.8 to 17.1 groups of 132 KiB** (`1.9K to 2.2K` tokens) or
**126 to 146 blocks of 4 KiB**, against **0.9 to 1.2 groups** on live root NAND. The earlier version of this
paragraph used `9.17`, `11.74` and `28.82 ms/tok`, which were throughput-derived (`1000/total` and
`1000/client-side output_tok_s`), not engine `decode_ms_tok`; the `14K` leg is withdrawn because no engine
decode time is recorded at `14K`.

At `C=24+` paused sessions, `--kv-resident` pins `5.625 GiB` (Q4_0) or `10.31 GiB` (INT8/FP8) per lane per 1M slot;
even at `128K` context, 24 paused sessions require `33.2 GB` INT8 KV alone (48 sessions = `66.4 GB`, or `47 to 94 GB`
as `1.956 GB` full 112K session files), exceeding B550's `45 GiB` free RAM. `/mnt/optane` has `468 GiB` free (`239`
full 112K session files). Restoring `14K` (`82.6 to 151.4 MB`) or `128K` (`0.755 to 1.384 GB`) QSA KV at Optane's
`2,642 MB/s` takes **31 to 57 ms** (`14K`) and **286 to 524 ms** (`128K`), compared with **3.6 to 7.2 s** (`14K`)
and **32.8 to 65.5 s** (`128K`) to recompute prefill at `2,000 to 4,000 tok/s` (63x to 125x faster; even the
unoptimized 2026-10-20 exFAT restore of `112,626` tokens in `evidence/qwen-b550-optane-session-store.json:52-57`
took `2.232 s` vs `41.233 s` prefill, `18.5x` faster).

**Parked items and mFlashKV ideas re-evaluated on Optane.**

Bucket A, revived or far more viable on Optane:

- `--kv-tier` cold KV tier (`P3`, `C31`, `C32`; `docs/KV_DISAGGREGATION.md:670-700` Gap 2 exact-LRU and Gap 3 `submit_read` prefetch; `evidence/claims-vision-quantization-2026-12-10.json:374-394`): the 2026-10-20 slowdown was `95.28%` software, exFAT, and `--kv-tier-l1 8` `985.1x` thrashing, not Optane (`13.37 us` 4K, `63.64 us` 132K, `2,519 MiB/s` at QD4+). Closing this requires `O_DIRECT` + `flock` in `src/core/kv_file_store.cpp:134`, zero-copy reads directly into paged slots without the `QsaState::host` scatter copy (`src/core/kv_tier_hooks.cpp:262-269`) so host RAM is actually saved, an L1 budget sized above the active working set, and `submit_read` prefetch across the `0.92-2.88 ms` 4-layer window.
- Shared content-addressed prefix and multi-session checkpoint pool at `C=24+` (`C01`, `P29`, `Gap 4`; `docs/architecture.md:5402-5413`, `docs/KV_DISAGGREGATION.md:701-712`, `evidence/claims-vision-quantization-2026-12-10.json:44-53`): B550's `45 GiB` free RAM overflows at `C=24..48` long sessions (`33.2 to 66.4 GB` INT8 KV alone, `47 to 94 GB` full session files), whereas `468 GiB` free Optane holds `239` full 112K sessions and restores `14K` to `128K` KV `63x to 125x` faster than recomputing prefill.
- Small-block 4 KiB / page-aligned KV and mFlashKV Ideas 2, 3, 4, 5 (`C33`, `C34`, `docs/architecture.md:5835-5841`, `evidence/claims-vision-quantization-2026-12-10.json:396-417`): Optane's `12.99 us` p50 / `18.56 us` p99 4 KiB QD1 read beats mFlashKV's local SSD (`32.3 / 37.1 us`) and eliminates NAND GC tails (`6,259 us` p99 on B550 root NVMe), making single-block reads and `21 to 40 MiB` prefill-tail warm-up (`8 to 16 ms` at `2.52 GiB/s`) viable without large-group read amplification (`Gap 2`, `Gap 3`).
- Preemption via pause/evict-to-Optane (`C23`, `evidence/claims-vision-quantization-2026-12-10.json:286-294`, `docs/architecture.md:5371,5398-5400`): once serving preemption is wired, evicting paused KV to Optane and restoring in `31 to 524 ms` avoids the `3.6 to 65.5 s` drop-and-reprefill penalty.
- PLE `--ple-io direct` (`C42`, `docs/architecture.md:3939-3960`, `evidence/claims-vision-quantization-2026-12-10.json:495-505`, already rescued by Optane's `707x` row-probe gain over the HDD to `331,705-348,489 rows/s`) and expert disk-offload below pinned RAM (`C39`, `docs/architecture.md:5839`, `evidence/claims-vision-quantization-2026-12-10.json:462-470`): at `99.1% to 99.5%` expert hit rate (`0.4 to 0.7` missed `1.32 MiB` slots/token), Optane adds `~0.26 ms/tok` vs `~1.2 to 1.7 ms/tok` on NAND, viable for future models exceeding `91 GiB` RAM even though current Qwen4-35B-A3B experts already fit in VRAM/RAM.

Bucket B, conditional on software fixes (not blocked by Optane):

- `--kv-tier` with `--batch` and `--layer-split` (`P6`, `P28`; `docs/KV_DISAGGREGATION.md:418,541-542`, `docs/OPTANE_KV_TIER.md:352`, `src/program/generate.cpp:3132`), requiring stage/slot-scoped coordinator wiring and keeping L2 DMA on CPU-root GPU1 (`26.2 GB/s` H2D, `evidence/b550-dual-3090ti-direct-card-tests-2026-12-09.json:21-22`) rather than chipset-attached GPU0 (`2.9 GB/s` H2D, `docs/architecture.md:147`).
- Cross-process store sharing (`Gap 1`, `C35`; `docs/KV_DISAGGREGATION.md:653-668,775-786`, `include/strata/core/kv_coordinator.hpp:70-88`, `evidence/claims-vision-quantization-2026-12-10.json:420-427`), requiring `model_id` and `system_prompt_hash` in `kv_tier_session_id` alongside `flock` and `O_DIRECT` in `src/core/kv_file_store.cpp:134`.

Bucket C, still parked regardless of Optane (hardware, model, or topology gated):

- mFlashKV Idea 7 (`mflashkv_target.ko`, `P17`, `docs/architecture.md:5843`, `/Users/kearm/Archives/upstream/MFlashKV/target/mflashkv_target.c:238`): requires `sm_90+` or Ascend 950 (B550 GPUs are `sm_86`), RoCEv2, and non-Intel PCI vendor IDs (`0x1e3b`, `0x144d`, `0x19e5`, excluding Intel `0x8086`).
- MLA (`B1`/`P15`), CSA2 (`B2`/`P16`), and mFlashKV Idea 6 KV co-design (`P18`; `docs/architecture.md:5842,5850-5858`, `evidence/claims-vision-quantization-2026-12-10.json:508-524`): gated by trained model weights (`Qwen4-35B-A3B` is GQA 16Q:2KV).
- DP attention (`P14`), multi-node P/D disaggregation (`P13`/`C37`), multi-host Mooncake (`P11`), cluster queue mechanisms (`P19`; `docs/architecture.md:5736-5747,5808-5811`), and bulk sequential storage on Optane (`1 MiB` QD16 root NAND `2,871 MiB/s` beats Optane `2,547 MiB/s`, `docs/architecture.md:4187-4189`).

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight", "bytes": 11520258048}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953849856
  },
  "storage_measurements": [
    {
      "strata_storage_measurement": {
        "device_key": "b550-p4800x-750g",
        "media_class": "3d-xpoint",
        "rotational": false,
        "metric": "fio_qd_latency_and_bw_4k_128k_132k_1m",
        "pattern": "fio --direct=1 --ioengine=libaio across 4k QD1..32, 128k QD1/16/32, 132k QD1..32, 1M seq QD16 on XFS /mnt/optane",
        "role": "live 2026-12-10 B550 Optane P4800X QD/block-size measurement for mFlashKV comparison"
      }
    },
    {
      "strata_storage_measurement": {
        "device_key": "b550-root-nvme-4tb",
        "media_class": "flash-3d-nand",
        "rotational": false,
        "metric": "fio_qd_latency_and_bw_4k_132k_1m",
        "pattern": "fio --direct=1 --ioengine=libaio across 4k QD1..32, 132k QD1/4/16, 1M seq QD16 on 84-percent-full ext4 /",
        "role": "live 2026-12-10 B550 root NAND NVMe control against Optane P4800X"
      }
    }
  ]
}
```

**Non-claims.** No Strata C++ code was changed or compiled, no production service was touched or restarted, and no
`--kv-tier` engine benchmark was executed on XFS in this pass. The live B550 hardware and `fio` numbers above were
collected by the parent session on 2026-12-10 (`build/reports/production-serving-2026-12-10/optane-mflashkv-synthesis.md`)
and combined arithmetically with the 2026-10-20 cold-KV control counters (`evidence/b550-optane-cold-kv-2026-10-20.json`)
and primary source/paper inspection (`src/core/kv_file_store.cpp`, `src/core/kv_tier_hooks.cpp`,
`MFlashKV-MiniMax.pdf`). The root NVMe 545 MiB arrow probe ran on an 84%-full ext4 filesystem experiencing live
fragmentation and GC variance (`790-1,536` IOPS at 132 KiB QD1, `483-7,415` IOPS at 4 KiB QD1), so both the
2026-12-08 clean-area baseline and today's 84%-full measurement are reported side by side.

The structured measurements, derivations, re-evaluation buckets, verification checks, and non-claims are recorded in
[b550 Optane versus mFlashKV math evidence](../evidence/b550-optane-mflashkv-math-2026-12-10.json).

## 2026-12-10 — Hardware-in-the-loop rebuilt, the VRAM and RAM ledger, Tetra's Optane 900P, and the adopt/conditional/discard triage

This entry answers four questions in order, then keeps the ledger, the rig, the storage comparison, the co-design and the
triage that answer them.

**First, VRAM and RAM are misallocated, not short.** Both RTX 3090 Ti cards are at **96.0% and 96.2% used**
(`23,584` and `23,620` of `24,564 MiB`), leaving `532 MiB` and `495 MiB` free. Each card pre-allocates a
**5.625 GiB KV pool** for a 1M-token context that is **72x** the measured `14,467`-token workload, and the pool is
the single largest block that could move: moving it to host RAM buys `3,011` expert slots and lifts residency from
`61.5%` to `90.9%`. At the same time, **40.74 GiB of the `47.22 GiB` RAM in use is two private copies of one
expert arena**, one per lane, and **neither is mlock'd** (`VmPin 0 kB`, `VmLck 0 kB` on both engines), so
the arena is pageable and evictable under pressure. The waste is duplication and pre-provisioning, not idleness.

**Second, the hardware-in-the-loop failure was protocol, not tooling.** An **8.25% full range** on a
`9.0416 ms/token` baseline was published as a "4 percent noise band", 10 of 12 Optuna trials were random startup
draws, every trial was measured with one rep, **no clock pinning exists anywhere in the tree** (a repo-wide search
for `lock-gpu-clocks`, `lock-memory-clocks`, `setpersistence`, `power-limit` and `fan-speed` across every
non-markdown file returns zero hits), and `just quality` cannot see a CUDA break because it never compiles the
engine. The fix is a four-gate protocol, not a new tuner.

**Third, Tetra's Optane 900P is the guest's store, not ours.** It measures **8.03 us QD1 4K p50 / 107,384 IOPS**
and has a proven **111.71 us** Optane-to-Blackwell-VRAM leg at `8,893.2 tok/s`. Its job is the guest's
DeepSeek-V4.1-Flash-1017 Engram table at `195.3 GiB` with 4 KiB packing. Strata's own footprint
(`23.95 GB` resident + streamed) fits **one 96 GiB card** and **Tetra's `246.72 GiB` RAM**, so Strata's
Qwen4-35B-A3B does not need it: the `91 GiB` RAM ceiling that made Optane load-bearing on B550 does not exist on
Tetra. mFlashKV's GPU-driven NVMe cannot transplant to Tetra either, and not for the reason it fails on B550:
Tetra's Blackwell cards pass the SM gate at `12.0`, but the module's PCI vendor allowlist rejects **Intel
`0x8086`** outright, there is no RDMA-capable NIC installed, and `insmod` on a guest-owned host is forbidden.

**Fourth, there is no new RCO.** Upstream `main` is still `9a1e09c` ("fix remove weight normalization",
2026-06-13), **byte-identical to our pin** across all 37 tracked files, with zero tags, zero releases and zero
pull requests. The paper alone advanced to **arXiv:2605.00649 v3** (2026-09-27), whose simultaneous-constraint
machinery, one `q x q` solve and a `q`-dimensional Newton retraction per step, is **not in the released code**: the
tree implements only the disjoint-group special case, and searches for `newton`, `slack`, `inequality`,
`num_budgets`, `multiple constraint` and `joint sparsity` across every upstream `.py`, `.sh` and `.md` return NONE.

**The VRAM and RAM ledger.**

The parent's read-only probe of the two live production lanes on 2026-12-10 about 09:30Z found more than "both
cards are nearly full". It found two different source trees, a PCIe asymmetry that puts the fast card alone, and a
pair of pageable arenas.

| Item | Lane A (port `18081`, pid 569757) | Lane B (port `18082`, pid 569990) |
| --- | --- | --- |
| Engine binary | `/home/kearm/strata-build-lockup/build/strata` | `/home/kearm/src/strata-port/build-qwen4-35b/strata` (a **different tree**) |
| `CUDA_VISIBLE_DEVICES` | `0`, PCI `0000:04:00.0`, **chipset Gen3 x4** | `1`, PCI `0000:08:00.0`, **CPU-root Gen4 x16** |
| VRAM used / free | `23,536 MiB` used, `532 MiB` free of `24,564 MiB` | `23,572 MiB` used, `495 MiB` free |
| Host RSS | `22,077,712 kB` (`21.05 GiB`): **20.27 GiB** private anonymous arena (`rw-p`, Pss `20.97 GiB`) + `0.33 GiB` shared mappings + heap | `22,295,124 kB` (`21.26 GiB`): **20.47 GiB** private anonymous arena (`rw-p`, Pss `21.17 GiB`) + `0.33 GiB` shared + heap |
| `VmPin` / `VmLck` | `0 kB` / `0 kB`, **nothing is locked** | `0 kB` / `0 kB` |
| Startup log | "experts loaded: 18.77 GiB at 6.68 GiB/s", "filling the GPU's expert cache (**6,300 experts, 11.54 GiB of VRAM**)" | "experts loaded: 18.77 GiB at 6.77 GiB/s", same 6,300 experts and 11.54 GiB |
| Expert hit rate | `96.9%` to `98.8%` at `121.9` to `126.9 tok/s` | `100.0%` on 1-token probes at `8.7k` to `14.2k tok/s` |
| Queue depth | `STRATA_MAX_QUEUE_DEPTH=8` | `STRATA_MAX_QUEUE_DEPTH=8` |

The host ledger reconciles exactly to `MemTotal 96,404,180 kB` (`91.94 GiB`): anon `41.95 GiB`
(`10,996,778` pages), file-backed page cache `36.52 GiB` (`9,574,568` pages), free `3.58 GiB`, reclaimable slab
`6.99 GiB`, unreclaimable slab `0.92 GiB`, and page tables, kernel stacks and percpu `1.98 GiB`. The overlay view
is `MemFree 4,543 MiB` against `MemAvailable 46,924 MiB` with `Cached 41,290,332 kB`, `AnonPages 43,787,748 kB`,
`SwapTotal 8,388,604 kB` of which `73 kB` is used, and `HugePages_Total 0`. The `18.77 GiB` arena is exactly the
full UD-Q4_K_M expert set, `10,240` experts x `1,966,822 B = 20,140,257,280 B`, and it is held twice.

What fills a card, per card, is a three-part split: the **11.54 GiB expert cache** (6,300 slots, `61.5%` of the
10,240 profiled experts), the **5.625 GiB KV pool** (`576 B` per cell per layer x 10 QSA layers at
`--max-context 1048576 --kv q4_0`), and a **~5.87 GiB residual** of dense trunk weights, session state, the CUDA
context, graphs and the reserve (`23,584 - 11,817 - 5,760 MiB`). The reserve is already over-subscribed before the
pool grows: `--vram-reserve-mib 896` asks for `896 MiB` while only `495` to `532 MiB` is actually free, and the
engine's own `--expert-cache auto` sizing (`src/program/generate.cpp:6199-6206`) expands the cache until the card is
full, with the reserve auto-shrinking toward `300 MiB` (`src/program/generate.cpp:6237-6254`).

The KV pool is sized for a context nobody runs. At `576 B` per cell per layer across 10 layers:

| Live context | KV payload needed | Pool allocated | Over-provision |
| --- | --- | --- | --- |
| `14,467` tok (measured workload) | `79.5 MiB` | `5,760 MiB` | **72x** |
| `32,768` tok | `180 MiB` | `5,760 MiB` | `32x` |
| `131,072` tok | `720 MiB` | `5,760 MiB` | `8x` |
| `262,144` tok | `1,440 MiB` | `5,760 MiB` | `4x` |
| `1,048,576` tok (the configured max) | `5,760 MiB` | `5,760 MiB` | `1x` |

The longest observed Qwen4-35B context on a lane is `75,660` tokens (`435.8 MiB` of KV), so roughly `5.3 GiB` per
card is committed to a context 13x beyond the longest observed one.

The three KV modes measured on one card, with the fifth arm from the same run, show what that `5.625 GiB` is worth:

| Arm | Expert slots | Expert cache | KV host RAM | Decode ms/token | Engine tok/s | TTFT | Residency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline, all KV in VRAM | 6,300 | `11.54 GiB` | `0` | `9.057` | `110.0` | `1,147.8 ms` | `61.5%` |
| `--kv-resident 20480` | **9,305** | `17.05 GiB` | `5.625 GiB` pinned | `8.883` | `112.1` | `1,059.6 ms` | **90.9%** |
| `--kv-resident 65536` | 9,171 | `16.81 GiB` | `5.625 GiB` pinned | `8.793` | `113.3` | `1,064.7 ms` | `90.9%` |
| `--kv-grow` | **9,306** | `17.05 GiB` | `0` | **8.791** | **113.3** | **767.8 ms** | `90.9%` |

Freeing `5.515 GiB` of VRAM buys **3,011** expert slots by the engine's own bytes-per-slot figure, `9,305` measured
against a predicted `9,311`; `--kv-grow` touches only about `120 MiB` of KV VRAM at a 4k session, which is why its
TTFT is `33%` better.

Two lanes against one engine is the shape that decides the deployment:

| Shape | Aggregate tok/s | Expert residency | Expert bytes on VRAM | Host arenas | Cross-card traffic |
| --- | --- | --- | --- | --- | --- |
| two single-GPU lanes | **94.4** (tier1 `50.8` + tier2 `47.2`; the fast card alone was `98.4`) | `61.5%` | `23.08 GiB` | 2 | none, but `2.58 MiB`/token for the peer-residency variant, 66x the split |
| one `--layer-split 30` engine | **109.13** (`131.0` engine tok/s, `7.6043 ms/token`, `400.3 ms` short TTFT) | **100%** | `18.76 GiB` | 1 | **40 KiB/token**, zero expert bytes |

The split already beat the duplication, and it is the only configuration that needs the weights once.

**The hardware-in-the-loop rebuilt.**

Seven surfaces already exist, four of them can produce a number, two can turn that number into a verdict, and only
one can produce a receipt. The 2026-12-10 failure was their *composition*, not one bug: each surface let through
one specific thing.

| # | Surface | What it measures | The gap it let through |
| --- | --- | --- | --- |
| A1 | `tools/b550_hillclimb.py` | per-lane TTFT, ms/token, tok/s, warm-versus-cold delta, byte-identical output capture | **no rig control**, so a 450 W boost droop lands inside the measurement; **no dispersion gate**, so an `8.25%` swing is reported as data; no SLO and no deploy identity |
| A2 | `tools/b550_optuna_sweep.py` | multi-objective TPE over 9 coupled knobs with a measured baseline noise floor | the spread statistic is a **full range**, `max - min` at `tools/b550_optuna_sweep.py:717`, applied as a one-sided threshold at `:609-610`; **10 of 12 trials were random startup**; one rep per trial; `--noise-floor-reps 0` silently disables the guard at `:725-729` |
| A3 | `tools/b550_serving_bench.py` | closed-loop concurrency x prompt length with goodput and a `/metrics` delta | **one global SLO pair** at `:98-99` applied to a 12-token chat and a 400-token prefill, which drives long-prompt goodput to `0.00`; the default concurrency axis `1,2,4` at `:924` never reaches saturation |
| A4 | `tools/optimizer_gate.py` | a 6-stage *planning* gate over artifact sha256 plus verification commands | **no serving stage** in `STAGE_REQUIREMENTS` at `:24-128`, so a B550 serving sweep cannot pass through the sha256-manifest gate at all |
| A5 | `tools/quant_candidate_plan.py` | a quantization provenance planner, explicitly not a benchmark | orthogonal to the serving HIL; it governs provenance, not the rig, the workload or deploy identity |
| A6 | `scripts/check_docs.py` | README and docs navigation | compiles nothing and measures nothing, which is expected and recorded for gate completeness |
| A7 | `scripts/strata.py quality` | the host-safe repository gate | **it never compiles the engine**, so a CUDA-only break cannot fail it; `just quality` is correctly host-safe, so the fix is to bind a CUDA compile *receipt*, not to require nvcc locally |

Four gates fix that, in order: H2 is invalid without H1, and H3 and H4 results are untrustworthy without H1 and H2.

| Gate | Owning file | Requirement | Acceptance command |
| --- | --- | --- | --- |
| **H1 rig** | `tools/b550_rig.py` (new), host-safe test `scripts/check_b550_rig.py` (new) | pin clocks, memory clocks, persistence and power limit and restore them on exit; record temperature before and after every cell and fail a throttled cell; script the post-restart warmup so a cold rep cannot enter the spread; then prove CV below 1% over 5 reps at C=1 | `python3 tools/b550_rig.py --host b550-zt --verify-repeatability --concurrency 1 --reps 5 --require-cv-pct 1.0` |
| **H2 screening** | `tools/b550_screening.py` (new); `tools/b550_optuna_sweep.py` gains `--require-grid-receipt` | OFAT at the engine's real minimum and maximum levels, then a deterministic 12 to 18 point grid over the coupled VRAM partition with the design matrix written into the receipt, and the tuner refuses to start without it | `python3 tools/b550_screening.py --mode grid --host b550-zt --points 12-18 --seed 0` |
| **H3 workload** | `tools/b550_serving_bench.py` (edit), `tools/kv_tier_acceptance.py` (edit), `scripts/b550_acceptance.py` (edit) | per-context-class SLOs bound to the `--prompt-repeat` band; the concurrency axis extended past `1,2,4` to include 8, 16, 24, 32 with `warmup_in_flight_max` and the `/metrics` delta required in every cell; a KV-tier promote/demote hysteresis arm | `python3 tools/b550_serving_bench.py --host b550-zt --concurrency 1,2,4,8,16,24,32 --prompt-repeat 12,100,400 --slo-profile tools/b550_slo_profiles.json` |
| **H4 build/deploy** | `scripts/b550_acceptance.py` (edit), `tools/optimizer_gate.py` (edit) adds `serving.b550` | the CUDA compile runs where nvcc exists and the host-safe binding is a check on the compile receipt and its sha256; a sha256 deploy manifest naming the engine binary, config and model artifacts; a rollback recording the previous binary's sha256 and the active config path | `python3 scripts/b550_acceptance.py --host b550-zt --stage build` then `python3 tools/optimizer_gate.py check --ready <serving-manifest>.json` |

The thresholds are all in-repo values rather than new numbers: the `5` in H1 is
`DEFAULT_NOISE_FLOOR_REPS = 5` (`tools/b550_optuna_sweep.py:140`); the `12-18` in H2 is corroborated by the
measured failure, 12 trials over 9 dimensions is 1.33 samples per dimension, a Type II error from undersampling;
the `1e-4` NLL tolerance and the 600K-then-800K scale ladder in H3 are pre-registered in
`tools/kv_tier_acceptance.py:12,31`; and `EXPECTED_GPU = "NVIDIA GeForce RTX 3090 Ti"`
(`scripts/b550_acceptance.py:28`) and the 900 s command timeout (`tools/optimizer_gate.py:253`) are the existing
H4 values. The per-context-class TTFT and ITL values are deliberately **not** proposed here: they must come from
the H1-measured baseline and not from an arbitrary number.

Six immediate fixes follow, two of which are worth naming in full.

- **S1** rejects a degenerate repetition budget before any trial starts, because `--noise-floor-reps 0` today
  silently disables the guard and sets `baseline_median = None` (`tools/b550_optuna_sweep.py:725-729`).
- **S2** replaces the full-range threshold with a CV-based floor. Recomputed from the recorded values rather than
  re-measured: with `baseline_median = 9.0416` and a 1% CV floor the threshold becomes
  **`9.0416 - 9.0416 * 0.01 = 8.9512`**, not the recorded `8.2956`. Both the recorded best model trial
  (`8.3775`) and the real `2.9%` win (`8.791`) clear the recomputed floor, so the recorded
  `trials_beating_noise_floor: 0` is an artifact of the `8.25%` range threshold rather than a result.
- **S3** makes the SLO class explicit in the bench and binds each cell to a class by its `--prompt-repeat` band.
- **S4** extends the concurrency axis past saturation and requires `warmup_in_flight_max` plus the `/metrics`
  delta in every cell.
- **S5** appends a correction field to the durable receipt that still carries the false "4 percent noise band"
  label, without rewriting the historical run.
- **S6** states in each tool's docstring what the tool does *not* guarantee, including that it does not pin clocks.

The load-bearing consequence of H1 is that the `8.25%` spread is not achievable noise on a controlled 450 W card.
Until H1 exists and passes, the 1% CV floor is unmeetable, which is exactly why the sweep could not distinguish a
rig artifact from a real effect.

**Tetra's Optane 900P, and what does not transplant.**

Tetra is guest-owned, its SSH probing needs operator permission, and the operator grant of 2026-12-08 covers
**that Optane drive only**. The other four NVMe BDFs are `protected_drives_do_not_touch`, a fail-closed four-tier
guard owns raw access, and the owner's question about the preserved trees is unanswered.

| Dimension | B550 (self-owned) | Tetra (guest-owned) |
| --- | --- | --- |
| RAM | `91 GiB` (`91.94 GiB` MemTotal) | `256 GiB` physical, **`246.72 GiB` OS-visible**, 8 DDR5-6400 RDIMM channels, SECDED ECC, EDAC-observable, `251-271 GiB/s` read bandwidth |
| GPUs | 2x RTX 3090 Ti, 24 GiB, **SM 8.6** | 4x RTX PRO 6000 Blackwell, `97,887 MiB` each, **SM 12.0**, Gen5 x16 |
| Optane | P4800X 750 GB (`ET000750KWJTF`), Gen3 x4, **behind the chipset**, sharing IOMMU group 15 with GPU0, NIC, SATA and Wi-Fi | 900P 480 GB (`SSDPED1D480GAH`), Gen3 x4, **CPU-direct root complex**, isolated IOMMU group, workstation AER, `447.13 GiB` usable at `0000:11:00.0` |
| Optane QD1 4K randread | `12.99 us` p50, `59,363` IOPS | **`8.03 us` p50 / `107,384` IOPS** raw, `7.71 us` on ext4 |
| Fast-NAND competition | one `56.58 us` root SSD plus a `4,895 us` HDD | **five** rivals: `8.10 us` bimodal 9100 PRO (mean `31.03 us`, `31,102` IOPS), `62.72 us` 9100 PRO, `89.60 us` SN8100, `132.10 us` P310, `173.06 us` SA510 |
| Optane to GPU | not measured; H2D is `2.87 GB/s` on the chipset card, `26.2 GB/s` on the CPU-root card | **`111.71 us` P50, `8,893.2` tok/s, `1,748.47 MB/s`**, clearing a 300 us deadline on 100% of 2,000 waves |
| RAM-overflow premise | real: 24 to 48 paused sessions need `33.2` to `66.4 GB` INT8 KV against `45 GiB` free | **absent**: `246.72 GiB` is visible, and the guest's workloads, not ours, define what fills it |

What fits better on Tetra, and why. The 4 KiB-versus-512 B packing decision was made *on this drive* and on Tetra
it is also a **capacity** decision, cutting the Engram table from `366.2 GiB` to `195.3 GiB` on a `447 GiB` drive
where B550's `698.6 GiB` has no such squeeze. The Optane-to-VRAM path reaches mFlashKV idea 7's goal by another
route and is unreachable on B550's SM 8.6. The anti-wedge discipline, the Arbiter lease, the EDAC and AER counters
and the dead-man's watchdog, was built for Tetra and is possible there because the Optane has an isolated IOMMU
group, whereas B550's Optane shares IOMMU group 15 with GPU0, the NIC, SATA and Wi-Fi, which is where the
2026-10-25 and 2026-11-24 wedges came from. Storage-tier ideas that depend on flat single-block latency, mFlashKV
ideas 2, 3, 4 and 5, become clean on a drive whose 4 KiB QD1 p50 is `7.71 us` with a `101.89 us` p99.999 at 70/30
QD16. And the guest's own DeepSeek-V4.1-Flash-1017 Engram table fits nowhere else.

What does not transplant, with the concrete reason:

- **mFlashKV idea 7, `mflashkv_target.ko`, GPU-driven RDMA NVMe.** Tetra fails for the *opposite* reason from
  B550: SM `12.0` passes the SM gate, but the module's PCI vendor allowlist (`0x1e3b`, `0x144d`, Huawei) rejects
  Intel `0x8086` outright at `mflashkv_target.c:238`, there is no RDMA-capable NIC installed, RoCEv2 plus DOCA
  GPUNetIO is required, and `insmod` on a guest-owned host is forbidden.
- **Strata's B550 serving stack.** The `/mnt/optane/models/Qwen4-35B-A3B/` placement, the two-3090-Ti layer-split
  ordering with the fast card first, the expert streaming rules that exist because of a `91 GiB` RAM ceiling, and
  the measured dual-GPU P2P behavior are all B550-specific.
- **The session-overflow and KV-tier premise.** "24+ paused sessions need `33.2` to `66.4 GB` INT8 KV, exceeding
  B550's 45 GiB free RAM" has no Tetra counterpart.
- **Any write outside the Optane**, raw unbind, format or repartition without satisfying the guard's
  `--confirm-destructive-bdf`, `--confirm-serial`, `--unmounted` and `--backup-receipt` requirements.
- **Bulk or cold storage on the Optane.** NAND wins sequential (`2,871` against `2,547 MiB/s` on B550), and the
  placement allow list is latency-sensitive classes only.
- **Reclaiming the drive** while the owner's question is unanswered: `130 GiB` of the owner's trees are preserved
  in place, with a same-host copy at `/scratch/optane-preserved-20261208`.
- **The rsync path.** The Tetra transfer rule is `tar` over SSH; the one rsync run exited `23` on 130,336
  root-owned files.

Unknown until probed under Tetra's rules, and therefore not claimed here: full-table (`195.3 GiB`) multi-stream
contention; `exp-04` raw BAR0 PCIe P2P; true GPUDirect Storage, since `nvidia_fs` is not loaded on Tetra's kernel
and `cuFile` ran in POSIX-compat mode at `1.83x` slower; sustained thermal, SMART and endurance behavior, with one
`133.5 s` window peaking at `76.38 °C` and no SMART baseline; the exact DIMM identity; the live state of the
guest's vLLM service; the current Optane free space and tree presence; long-horizon EDAC and AER drift; **whether
Strata's engine even builds and runs on Tetra**, since the build default is `CMAKE_CUDA_ARCHITECTURES 120` and no
Strata build, run or benchmark on Tetra is recorded; and whether any workload on Tetra needs `447 GiB` of fast
storage, which is the guest's decision.

The Optane's designated role is therefore narrow and already proven: **the fast, read-mostly, 4 KiB-packed Engram
and n-gram store for the guest's DeepSeek-V4.1-Flash-1017 workload, and nothing else**. Strata's own
Qwen4-35B-A3B footprint (`23.95 GB` resident plus streamed) fits one `96 GiB` Blackwell card and Tetra's
`246.72 GiB` of RAM, so the `91 GiB` RAM ceiling that made the B550 Optane load-bearing simply does not exist on
Tetra.

**Quantization co-design and the upstream state.**

ISTA-DASLab's GSQ-RCO release for Qwen4-35B-A3B publishes a **per-tensor, per-layer** allocation over `911`
tensors and prunes nothing. That shape is directly consumable by Strata's `ExpertLayout` v4, which stores one format
and one blob size per layer (`include/strata/kernels/cpu/expert_layout.hpp:35,39-41,99`) and whose packer writes one
line per layer (`tools/iq_pack.py:719-770`), rejecting gate-versus-up type disagreement at `:746` and disagreeing
router widths at `:733,:735`; the ISTA allocation has gate equal to up in `41` of `41` blocks and a uniform 256
experts per layer. **Per-expert** RCO cannot be represented: it would need per-expert format and byte-size tables
and a `native_experts.txt` bump beyond v4. The measured prize is **5.3% size for 1.10% quality**, which does not pay
for the engine change, so per-expert mixed bitwidth is an explicit no in the serving path.

The RCO Transformers pin blocks the target architecture: `RCO/requirements.txt:10` pins `transformers==5.7.0`,
which predates `qwen4_exp`, while Strata's own gate requires at least `5.16.0`
(`tools/validate_qwen4exp_rco.py:25,79-83`) and was validated only at `5.20.2` on a tiny random model on CPU and
on one Modal NVIDIA L4. Every RCO run against Qwen4 or Flash-Next therefore needs an out-of-tree pin override, and
no full-target RCO search has ever run in Strata.

The binding constraint on a quantized prefill is **KV compatibility, not bandwidth**. K is cached post-RoPE
(`src/program/generate.cpp:945`), the session config fingerprint covers the rope, the K/V format and the arithmetic
switches (`src/program/generate.cpp:9389-9391`), the cold-store group geometry is derived from the format
(`blocks_per_group = 4096 / gcd(block_bytes, 4096)`), five KV formats exist
(`include/strata/kernels/kv_stream.hpp:51`), there is no format-negotiation surface between a prefill role and a
decode role, and the GDN recurrent state, the largest prefiller payload, has **no quantized representation at
all**. The prefill/decode role split itself exists only as a host-local patch
(`evidence/qwen4-35b-role-split-uncommitted-2026-12-08.patch`, SHA-256 prefix `0fd8c4ad`) and conflicts with the
KV cold-tier fix.

The prefiller capacity multiplier is the format-by-hot-expert-count product, measured on the real B550 split pack:

| Experts per layer | Prefiller state at the measured format | Against the two-card `47.1 GiB` VRAM budget |
| --- | --- | --- |
| dense only | `1.767 GiB` | fits easily |
| 64 | `9.238 GiB` | fits |
| 128 | `16.708 GiB` | fits |
| 256 | `31.650 GiB` | fits |
| 512 | `61.533 GiB` | does not fit |

The same `256`-expert coverage costs `29.883 GiB` at MXFP4's `4.25 bpw`, about `22.9 GiB` at IQ3_XXS-class
`3.25 bpw` and about `19.3 GiB` at `2.75 bpw`: the difference between "fits on one card beside the decoder" and
"does not". And a quantized prefill buys **capacity, not throughput**, on this host: the `3.00 bpw` GSQ-RCO IQ3_XXS
artifact decoded at `50.06 tok/s` against the 4-bit MXFP4A16 artifact's `13.47 tok/s`, MXFP4 prefilled only about
`7%` faster while costing `1.79x` the disk and `1.9x` the VRAM, and output tok/s is flat across concurrency C for
both arms and both prompt lengths, so a capacity win must be spent on **state**.

On the upstream state: `IST-DASLab/RCO` `main` is still `9a1e09c` (`2026-06-13`), byte-identical to our pin across
all 37 tracked files, with zero tags, zero releases and zero pull requests, so the repository has been dormant for
about six months. The paper alone advanced to **arXiv:2605.00649 v3** (`2026-09-27`), which adds
simultaneous-constraint enforcement, one `q x q` solve and a `q`-dimensional Newton retraction per step, and
changes the abstract from "exact budget enforcement" to "the expected budget enforced exactly at every iterate". The
released tree implements only the disjoint-group special case (`project_gradient_per_layer`, `retraction_per_layer`,
`vector_transport_per_layer` in `src/manifold.py` plus `--per-layer-budget` in `rco_search_prune.py`), which covers
paper Appendix E.1 and **not** E.2. On HuggingFace, the Qwen4-35B-A3B GSQ-RCO card moved from our baseline
`44ffdcf7` to `5ad37d06` with a **README-only** diff that adds a "Strata Engine" section and an "LM Studio"
section, all 23 other tree entries keeping identical oids; the added Strata section links to the personal upstream
account `github.com/Niko1221/Strata` rather than the RESMP-DEV mirror. Our `setup.py` Coder pin `5348543e` is
**three commits stale**, because upstream replaced shard 1 of the IQ1_M build on 2026-10-19 (`d1d94679`,
`6e7d7948`, `bba88856`); the old revision still resolves, so installs are not broken. `IST-DASLab/GSQ` is unchanged
at `03fc16484` and went to v3 on 2026-11-10, accepted at NeurIPS 2026.

The asymmetric prefill/decode quantization work is now published upstream, and it is exactly our shape. The
Disaggregated Quantization arm, `arXiv:2609.26333` v1 (`2026-09-22`) with code at
`github.com/IST-DASLab/disaggregated-quantization` and prefiller weights at
`huggingface.co/ISTA-DASLab/Qwen3.8-27B-NVFP4-prefiller`, defines an `mxfp4pd` arm as "W4A4 prefill feeding W4A16
decode ... Both engines load the SAME weight files ... so the pair isolates where activation quantization is
applied". Recomputing the four recorded Kimi-K3 MMMU-Pro runs per arm (`1,730` items each) gives `mxfp4a16`
(W4A16 decode) `79.93%`, `mxfp4` (W4A4 in both phases) `79.18%` and `mxfp4pd` (W4A4 prefill to W4A16 decode)
`79.71%`, which reproduces the paper's own row and means the asymmetric split recovers **about 71% of the W4A4
accuracy penalty**, `0.53` of `0.75` points. The same repo's measured TTFT ladder shows the shape *and its limit*:

| Prompt tokens | Weight-only baseline | ODP | Speedup |
| --- | --- | --- | --- |
| `8,192` | `12,273.2 ms` | `6,902.1 ms` | `1.7782x` |
| `4,096` | `5,242.2 ms` | `3,795.2 ms` | `1.3813x` |
| `128` | `170.5 ms` | `3,041.1 ms` | **17.8x slower** |

The paper's own boundary statement is the constraint we must design for: "Separate prefill and decode instances hold
their own model weights and exchange a prompt KV cache, so decode must interpret representations produced by
prefill ... the interface between phases is instead the cache", with the limitation that in multi-turn use "cached
assistant tokens retain decode-produced KV entries, while rebuilding their cache through prefill can produce
different representations for the same token history. Robustness to this cache-policy dependence remains
untested."

Two upstream facts keep NVFP4 and MXFP4 where they belong. The Qwen3.8-27B NVFP4 prefiller was **withdrawn** for a
model-family mismatch, not a hardware reason (revert `d952f22`), because the 27B reference is dense with ordinary
transformer KV state while Flash-Next is a hybrid MoE, so NVFP4 stays out of Strata's setup path, and B550's
Ampere `sm_86` runs neither FP4 MMA nor FP8 tensor cores. MXFP4 in Strata is a **size policy, not a compute
format**: recognition only (`include/strata/artifact/gguf_reader.hpp:111,220`, `tools/gguf_reader.py:27,47`), with
no kernel and no quantizer in `src/`, `include/` or `sycl/`. The cheapest unsettled win in this space is Softmax
Pool FP4, because Strata already pools one key per `idx_block` cells into an F32 buffer and scores blocks with a
top-k, so FP4-compressing the pooled key is a change to the pooled representation rather than a new mechanism, and
it is training-free to evaluate. It has never been run.

**The triage.**

We cannot keep every idea, so the triage is the deliverable. Three tracks, every row carrying a file:line anchor
re-verified against the primary artifact.

Track 1, adopt now, software fixes executable directly, 18 rows:

| ID | Anchor | The concrete change |
| --- | --- | --- |
| T1-01 | `serve/server.py:6358` vs `:6372` | admit before prepare, take the queue slot before `svc.prepare()` |
| T1-02 | `serve/images.py:369-376` | route image jobs through `_queue_admit` so the depth bound covers every endpoint |
| T1-03 | `serve/server.py:5848-5852` | return 503 when the engine is not loaded |
| T1-04 | `serve/server.py:7633-7645` | bounded SIGTERM drain |
| T1-05 | `serve/server.py:280-296` | opt-in whole-request deadline, default off so the shipped path stays byte-identical |
| T1-06 | `src/core/kv_file_store.cpp:134` | `O_DIRECT` plus `flock` on the KV file store |
| T1-07 | `src/core/kv_tier_hooks.cpp:249,262-269` | scatter into the device slots and drop the `QsaState::host` mirror |
| T1-08 | `src/core/kv_coordinator.cpp:607` | wire `submit_read` as the prefetch path; today only unit tests call it |
| T1-09 | `include/strata/core/kv_coordinator.hpp:70-88` | extend `kv_tier_session_id` with model id and system-prompt hash and bump the store format |
| T1-10 | `src/core/remote_experts.cpp:261`, `src/core/remote_expert_opt.cu:14` | make K a runtime parameter; both hardcode `10` while the served model routes top-8 |
| T1-11 | `sycl/src/program/generate.cpp:1962,2357,3295,4915,9055` | adopt the CUDA peer predicate in the SYCL port |
| T1-12 | `third_party/llama.cpp/conversion/__init__.py:243-244,344` | add `Qwen4MoeForConditionalGeneration` to the converter maps |
| T1-13 | `src/program/generate.cpp:5360-5368` | make `--kv-grow` work under a layer split |
| T1-14 | `src/program/generate.cpp:6199-6206` | give the KV pool a declared VRAM claim first, then size the expert cache from what remains |
| T1-15 | `src/program/generate.cpp:6237-6254` | stop auto-shrinking an operator-set reserve toward the `300 MiB` floor |
| T1-16 | `docs/q2_0-contract.md`, `docs/pack-format.md`, `docs/activation-contract.md` | write the three missing contracts and add a dangling-reference check to `scripts/check_docs.py` |
| T1-17 | `src/program/generate.cpp:5779-5782` with `src/core/pinned.cu:410-476` | page-lock the expert arena in bounded slices; `VmPin` is `0 kB` today |
| T1-18 | `docs/architecture.md:4899-4903`, `evidence/b550-two-tier-and-emulated-fp8-2026-12-09.json` | make the single `--layer-split` engine the documented deployment default, `94.4` to `109.13 tok/s` |

Track 2, conditional, each with the gate that promotes it, 9 rows:

| ID | Idea | The gate that promotes it |
| --- | --- | --- |
| T2-01 | Optane-backed cold KV tier with exact LRU and selection prefetch | T1-06, T1-07, T1-08, a larger L1, then Optane media validation |
| T2-02 | cross-process KV store sharing | T1-09 identity and T1-06 exclusive writers first |
| T2-03 | `--kv-tier` with `--batch` and with a layer split | stage and slot coordinator keys, per-stage tier wiring, DMA placement on the CPU-root GPU, then the T1-13 `--kv-grow` unlock |
| T2-04 | runtime-K generalization and peer-tier placement policy | T1-10 runtime K and T1-11 predicate parity first |
| T2-05 | GPU-DMA expert residency out of the page-locked arena | T1-17 bounded-slice pinning first |
| T2-06 | small-block 4 KiB KV, global exact LRU, prefill-tail warm-up | T2-01 media path first |
| T2-07 | shared content-addressed prefix pool and multi-session checkpoint pool at C=24+ | T2-01 tier first |
| T2-08 | preemption by pause and evict-to-Optane | serving preemption wiring first |
| T2-09 | full quant-aware RCO W4A16 and W4A4 measurement | candidate generator and oracle builder, then a readiness recheck |

Track 3, explicit no, to prevent scope bloat, 4 rows:

| ID | Rejected option | The one-line reason |
| --- | --- | --- |
| T3-01 | the mFlashKV GPU-driven NVMe kernel, `mflashkv_target.ko` | requires sm_90+ or Ascend 950 while B550 cards are sm_86, RoCEv2, and non-Intel PCI vendor IDs, so Intel `0x8086` is excluded by hardware |
| T3-02 | MLA, CSA2 and trained-KV representation co-design for the served model | model-weight gated; Qwen4-35B-A3B is GQA 16Q:2KV, not MLA |
| T3-03 | per-expert mixed-bitwidth RCO in the serving path | saves 5.3% while losing 1.10% quality, and `ExpertLayout` stores one format and one blob size per layer |
| T3-04 | routing bulk sequential KV preload through the Optane tier | root NAND measures `2,871 MiB/s` against Optane at `2,547 MiB/s` on bulk sequential 1 MiB QD16 |

**The sequencing collision.** `--kv-grow` is refused when `multi_gpu` is set
(`src/program/generate.cpp:5361-5365`) and `--kv-tier` is refused with a layer split (`:3132-3137`), so **the fastest
measured deployment, one layer-split engine at `109.13 tok/s`, and the lever that frees the `5.625 GiB` KV pool
cannot both be in effect** until T2-03 lands. That is the single most important sequencing fact in this pass, and it
is why T1-13 and T2-03 have to be sequenced as one change rather than two.

**Two corrections to the parent's anchors.** The CUDA peer predicate is `peer_device != primary_device`, not
`peer_device >= 1` (`src/program/generate.cpp:3028` against the SYCL port), and the expert-slot figure is **3,011**,
not roughly 3,005: `docs/architecture.md:5068` states it, measured `9,305` against a predicted `9,311`. The parent
brief's figure looks like the same quantity rounded down.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight", "bytes": 11520258048}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953849856
  },
  "storage_measurements": [
    {
      "strata_storage_measurement": {
        "device_key": "b550-p4800x-750g",
        "media_class": "3d-xpoint",
        "rotational": false,
        "metric": "fio_qd_latency_and_bw_4k_128k_132k_1m",
        "pattern": "fio --direct=1 --ioengine=libaio across 4k QD1..32, 128k QD1/16/32, 132k QD1..32, 1M seq QD16 on XFS /mnt/optane",
        "role": "live 2026-12-10 B550 Optane P4800X QD and block-size measurement, and the device whose QD1 4K p50 of 12.99 us is quoted above as the B550 side of the Tetra comparison"
      }
    },
    {
      "strata_storage_measurement": {
        "device_key": "b550-root-nvme-4tb",
        "media_class": "flash-3d-nand",
        "rotational": false,
        "metric": "fio_qd_latency_and_bw_4k_132k_1m",
        "pattern": "fio --direct=1 --ioengine=libaio across 4k QD1..32, 132k QD1/4/16, 1M seq QD16 on 84-percent-full ext4 /",
        "role": "live 2026-12-10 B550 root NAND NVMe control against Optane P4800X, and the source of the 2,871 MiB/s bulk-sequential figure that keeps bulk traffic off the Optane tier"
      }
    },
    {
      "strata_storage_measurement": {
        "device_key": "tetra-optane-900p-480g",
        "media_class": "3d-xpoint",
        "rotational": false,
        "metric": "fio_qd_latency_and_bw_4k_512b_qd1_qd16_qd48_and_optane_to_vram_p50",
        "pattern": "io_uring with O_DIRECT under an exclusive Arbiter device:tetra-optane lease, raw and ext4 at 512 B and 4 KiB QD1, 4 KiB QD16 mixed 70/30, and Engram 4 KiB QD48, then the Optane to Blackwell VRAM leg with cudaHostAlloc plus cudaMemcpyAsync",
        "role": "recorded 2026-12-08 Tetra Optane 900P measurement, 8.03 us QD1 4K p50 and 107,384 IOPS with a 111.71 us P50 Optane-to-VRAM leg, quoted above as the guest's Engram store and not re-probed because Tetra is guest-owned and the grant covers that drive only"
      }
    }
  ]
}
```

**Non-claims.** No Strata C++ code was changed or compiled, no service was touched, no quantization or model run was
executed, and no model was downloaded. The B550 numbers are read-only `ssh b550-zt` probes from 2026-12-10 taken by
the parent session; they were not re-probed from this documentation worker. The Tetra numbers are quoted from local
records and were not re-probed, because the host is guest-owned and the operator grant covers that Optane drive
only. Upstream revisions were read from the GitHub and HuggingFace APIs, and every upstream accuracy, latency,
throughput and IOPS figure above is reported rather than measured. The `8.9512` replacement threshold is recomputed
arithmetic on the recorded `9.0416` baseline and the stated 1% CV requirement, not a re-measurement. `just quality`
was deliberately not run in this pass because it is slow; the parent runs it afterwards.

The full ledger, the gate definitions, the co-design gaps, the upstream state, the triage rows and the non-claims
are recorded in
[B550 HIL, Optane and co-design evidence](../evidence/b550-hil-optane-codesign-2026-12-10.json).

## 2026-12-10 — The measurement problem: four failure classes, the contradictions, and the receipt protocol

**Four failure classes.** The measurement corpus disagrees with itself for four structural reasons, and
every disagreement in the last audit resolves into one of them. **Mislabeled statistics:** the recorded
baseline spread `0.746` ms/token on a `9.0416` median is `8.251%`, and it was published as a "4 percent
noise band"; the real one-standard-deviation figure is `3.547%` (SD `0.32072`, from range over d2 with
n=5). **Non-comparable measurements presented as one family:** the KV win appears as `2.9%` engine
decode (`9.057 -> 8.791` ms/token), `+14%` client throughput (`74.7 -> 85.2` tok/s) and `-33%` TTFT
(`1147.8 -> 767.8` ms), across three different source revisions (`b80d18d2`, `6f45a17c`, `951857bd`),
three metric surfaces and three clock states. **Unresolvable deltas published as results:** with the
recorded `0.746` range and 3 reps per arm, no KV decode or tok/s delta exceeds 2 standard errors; the
largest, `0.266` ms/token (`2.94%`), is `0.83 SD`, and the null cross-session drift of the same baseline
is `0.200` ms/token (`2.26%`), which is 75% of the claimed effect. **Provenance gaps:** no published
number carries the binary's sha256, the resolved flags, the clock and thermal state, the per-rep values
or a paired control id; there is no NVTX anywhere in the engine, and every CUDA event in the serving
path is created with `cudaEventDisableTiming`, so "GPU wait", "queue time" and "engine time" are not
separable from any published latency.

**The contradictions.** Ten disagreements between the corpus and itself, with the root cause and the
canonical value each one resolves to.

| Quantity | Value A | Value B | Root cause | Corrected canonical value |
| --- | --- | --- | --- | --- |
| KV bytes per 1024 cells | `5.625 MiB` (`b550-optuna-and-kv-correction-2026-12-10.json:29-30`) | `7.14 MiB` (`qwen4-35b-published-quant-landscape-and-budget-2026-12-08.json:8`) | stale text (a budget field, not a measurement) | `5.625 MiB` = `576 B/cell/layer x 10 QSA layers`; `7.14` leaves only `4.43 GiB` against `6.19 GiB` of dense weights and does not reconcile |
| Expert slots | `6,300` baseline; `9,305` with kv-resident | `9,311` predicted; delta `3,005` vs `3,011` | predicted-vs-measured | `6,300 -> 9,305` measured; `9,311` predicted; delta `3,005` measured, `3,011` predicted |
| Expert arena | `18.77 GiB` payload; `40.88 GiB` pair | `20.267/20.468 GiB` live mappings; `39.13 GiB` | parsing error | `20.267` and `20.468 GiB` private `rw-p` mappings, pair `40.74 GiB`; `18.77 GiB` is the payload inside them |
| Noise band | `4 percent` | `8.25%` full range, SD `3.547%` | mislabeled statistic | `0.746/9.0416 = 8.251%`; SD `0.32072` (n=5) or `0.44064` (n=3); the 1% CV floor is `8.9512`, not `8.2956` |
| Decode throughput | `74.7-126.9 tok/s` across artifacts | — | different config / metric surface / binary / clocks | not one family: engine `decode_ms_tok`, client `output_tok_s` and total `tok_s` are three quantities |
| PLE rows/s | `469` | `331,705/348,489` | different device | `469` on the rotational USB HDD; `331,705/348,489` on Optane XFS |
| Pinned host allocation | `1.80 GiB` | `3.09 GiB`; `5.63 GiB` | different context and format | `1.80 GiB` at 256K INT8 streaming; `3.09 GiB` full-context payload arithmetic; `5.63 GiB` at 1M Q4_0 |
| Cold-KV slowdown | `14.84x` / `28.97x` | `1,348.3 us` per read, `63.64 us` device | single pair + aggregation | device latency is `4.72%` of the per-read cost, `95.28%` is exFAT/software/L1=8; the ratios are one pair with no interval |
| Focused tests | `22 focused tests OK` | `FAIL` | sandbox limitation, not a false claim | the worker's FAIL was its sandbox's `bind(2)` denial; a verification-state gap, not a contradiction |
| Tetra RAM channels | eight, EDAC-verified | stale "bandwidth inference" non-claim | stale text | eight channels, from guest-readable EDAC sysfs (16 active ranks, 16,384 MB each) |

**Root-cause histogram, each of the ten rows assigned exactly one dominant cause.** Different config 3,
mislabeled statistic 2, stale text 2, predicted-vs-measured 1, parsing error 1, different device 1. The
classes with zero dominant rows still carry weight as contributing causes: different model 2, aggregation
error 2, different binary 1. No unit error was found anywhere: `5.625 MiB` per 1024 cells times 1024 is
`5,760 MiB` = `5.625 GiB`, and all three pinned-allocation figures are GiB. The dominant class is
therefore not arithmetic error: it is presenting a number without the configuration that produced it,
which is why the same quantity appears with three values and all three are "correct".

**Two decision items the contradiction verification added.** The per-lane relief available from sharing
the expert arena is the full mapping (`20.27-20.47 GiB`), roughly `1.5-1.7 GiB` more than the `18.77 GiB`
payload figure implies, so a `--shared-expert-arena` plan sized on the payload under-states the win. And
the three pinned host figures (`1.80`, `3.09`, `5.625 GiB`) are not interchangeable: `1.80 GiB` is the
measured Flash-Next 256K INT8 reservation, `3.09 GiB` is the conservative arithmetic bound, and `5.625 GiB`
is Qwen4-35B-A3B Q4_0 at 1M, so every published host-memory plan must state model, KV format and context.
At `5.625 GiB` per lane per 1M slot, 24 paused 1M sessions need `135 GiB` against a `91 GiB` host, so the
C=24+ paused-session plan fails on this host in that shape.

**The comparability matrix.** Six families, each with the provenance fields it does not record, so no
family can be compared with any other or with itself across runs.

| Family | Missing provenance fields |
| --- | --- |
| A1 KV arms (`b550-optuna-and-kv-correction-2026-12-10.json`) | engine path and sha256, model and quantization label, which GPU, driver version, clock and thermal state, prompt tokens, per-rep values |
| A2 Concurrency sweep (three runs) | output tokens per request, warmup count, prompt tokens in the C=24/48/96 run, engine card count in the pinned sweep |
| A3 Two-tier and layer split | engine sha256, model name, driver version, clock state, and whether the single-card controls were re-measured or carried over from the other revision |
| A4 Bounded queue | resolved engine flags, driver version, clock state, rep count, and the unbounded baseline's prompt and output token counts |
| A5 Optane | `source_revision` on three of four artifacts, queue depth, block size, tier file size, and the volume fill state that the headline ratios silently mix |
| A6 PLE direct-vs-RAM | model sha, source revision, prompt length, rep count, and the whole provenance of arm B, whose primary artifact is outside this repository |

**B11, the hide-window correction.** The hide-window arithmetic had no source field for its three step
times. `9.17` has no source anywhere in the corpus; the measured layer-split decode is `7.6043` and
`7.6185` ms/token, `20.5%` and `20.3%` lower; and `11.74` and `28.82` are `1000/client-side
output_tok_s`, a different metric from engine `decode_ms_tok`.

**B13, the baseline drift.** The same configuration is `8.857` ms/token in the sweep and two-tier files,
`9.057` in the KV arms and `9.0416` in the sweep's noise floor. Against `8.857` the KV win is `0.75%`;
against `9.057` it is `2.94%`. The baseline drift of `2.25%` is the same order as the claimed `2.94%`
effect, so the headline sits inside its own unexplained drift.

**What must be withdrawn or downgraded.** Six load-bearing claims, each with the exact receipt field to
change and the wording level it must now carry.

| # | Claim as recorded | Exact receipt field to change | Required new wording level |
| --- | --- | --- | --- |
| 1 | "no configuration in this knob set beats the incumbent beyond measurement noise, which is what a 4 percent noise band over 3-rep medians can resolve" | `optuna_correction.corrected_run.verdict` | threshold artifact, not a result: `0 of 12` trials beat the range threshold `8.2956 = baseline_median - full range`, which sits 2.85 SE unpaired to 4.03 SE paired below the median; the band was 8.25%, not 4% |
| 2 | "Decode improves 2.9 percent" | `kv_correction.corrected` | keep the mechanism (residency `0.615 -> 0.909`, slots `6,300 -> 9,306`, KV pool `11.54 -> 17.05 GiB`), drop the percentage as a performance claim: the `2.94%` decode delta is not resolvable at 3 reps (`0.83 SD`) |
| 3 | "two independent engines contend and deliver less than the fast tier alone" | `twotier_scaling.both_engines_concurrent.verdict` | not resolvable at the recorded 3 reps (`94.4` vs `98.4` tok/s = `4.07%` against a 2 SE bar of `5.47-5.59`); the `109.13` layer-split comparison is resolvable and stands |
| 4 | cold-KV `14.84x` prompt and `28.97x` decode slowdown | `timing.prompt_slowdown_factor`, `timing.decode_slowdown_factor` | configuration-specific, single pair, no interval computable, imported-CV `+/-9.8%` on the ratio, arms differ in path and the order is not randomized; keep the correctness result (identical tokens, `0.0` NLL delta) |
| 5 | "TTFT scales linearly with concurrency, which is serialization" | `findings.ttft_scales_linearly_with_concurrency` | the linearity arithmetic stands (slope `3132.9` ms/C short, `11434` ms/C long, residuals `<= 3.96%`); queueing versus compute serialization is unresolved because no per-C engine concurrency, GPU busy fraction or queue-wait split is recorded |
| 6 | the goodput column as a finding | `findings.goodput_is_an_slo_on_concurrency` | not reproducible across receipts: `0.25` against `0.17` at the same nominal cell, a `47.1%` relative divergence |

**The protocol.** Five rules, each with its owning file and its acceptance command.

| Rule | Owning file | Acceptance command |
| --- | --- | --- |
| 1 Measurement receipt schema (binary and model digests, resolved flags, host, clocks, thermals, prompt, reps, dispersion, control id) | `tools/measurement_receipt.py` (new), refused into the gate by `scripts/check_measurement_receipt.py` | `python3 tools/measurement_receipt.py validate --receipt <r.json>` exits 0 on a complete receipt and non-zero naming every missing field |
| 2 Paired-run rule (same digest, flags, clock and thermal state, alternating order, one session, recorded control id) | `tools/measurement_receipt.py` | `python3 tools/measurement_receipt.py verify-pair --control <c.json> --treatment <t.json>` |
| 3 Dispersion rule (report CV or standard error with the rep count; below 2 SE the verdict is "not resolvable at N reps"; a full range is never a noise band) | `tools/measurement_receipt.py` | `python3 tools/measurement_receipt.py verdict --control <c.json> --treatment <t.json>` |
| 4 Provenance gate (a receipt missing a required field is refused, reusing the existing artifact-digest mechanism) | `tools/optimizer_gate.py` | `python3 tools/optimizer_gate.py check --ready <manifest>.json` |
| 5 Withdrawal rule (append a correction field; keep the original wording; record who and why) | the receipt's `corrections` block, with `docs/architecture.md` as the append-only work log | `python3 scripts/check_measurement_receipt.py --corrections <receipt.json>` |

**Minimum rep counts**, derived from the recorded spread rather than invented: KV decode needs **6 paired
or 12 unpaired** reps to resolve the claimed `0.266` ms/token; the two-lane ordering needs **6 per arm
(Welch)** or **7 per arm (pooled)**; the cold-KV ratio needs **4 pairs for +/-5%**, **10 pairs for
+/-3.1%** and **25 pairs for +/-2.0%** at the repo's own coefficient of variation.

**Two corrections to the previous entry.** **ARENA-PARSE:** the expert arena is a private `rw-p`
anonymous mapping of `20.267` GiB on lane A and `20.468` GiB on lane B, with Pss `20.97` and `21.17`
against Rss `21.05` and `21.26`, so the two copies total `40.74 GiB`; the earlier `39.13 GiB` came from
a smaps parsing error that read the inode field (`0`) as a `/dev/zero` pathname. **HIDE-WINDOW-INPUT:**
the sourced windows are `0.760` and `0.879` ms, taken from the measured engine decode of `7.6043` and
`8.791` ms/token, which at Optane QD4 is `14.8-17.1` groups of 132 KiB or `126-146` blocks of 4 KiB per
window, not `0.92/1.17/2.88` ms and `17.9-56.2` groups; the `14K` leg is withdrawn because no engine
decode time is recorded at 14K. Both corrections are appended as `corrections` fields in the affected
receipts rather than by rewriting history.

```json
{
  "strata_resident_budget": {
    "unit": "bytes",
    "resident_terms": [
      {"name": "non-expert tensors (788 of the 911 in shard 1)", "bytes": 2964966912},
      {"name": "expert pool blk.0-40 after the 25 percent prune", "bytes": 9468624896}
    ],
    "streamed_terms": [
      {"name": "per_layer_token_embd.weight", "bytes": 11520258048}
    ],
    "resident_total_bytes": 12433591808,
    "total_bytes": 23953849856
  },
  "storage_measurements": [
    {
      "strata_storage_measurement": {
        "device_key": "b550-p4800x-750g",
        "media_class": "3d-xpoint",
        "rotational": false,
        "metric": "fio_qd_latency_and_bw_4k_128k_132k_1m",
        "pattern": "fio --direct=1 --ioengine=libaio across 4k QD1..32, 128k QD1/16/32, 132k QD1..32, 1M seq QD16 on XFS /mnt/optane",
        "role": "the Optane device behind the hide-window group counts quoted in the HIDE-WINDOW-INPUT correction above and behind the QD4 device-latency term in the cold-KV withdrawal"
      }
    }
  ]
}
```

**Non-claims.** No Strata C++ code was changed or compiled, no service was started, stopped or restarted,
and no model or quantization was run. The only live probe was a read-only smaps and Pss read on
2026-12-10, taken by the parent session to resolve the arena contradiction; it was not re-probed from
this documentation worker. Every arithmetic result above is computed from numbers already recorded in
`evidence/`; no new performance measurement was taken and no host state was observed directly here. The
two corrections to the previous entry are appended as correction fields in the affected receipts rather
than by rewriting history.

The full table, the verdict list, the withdrawal list and the protocol are recorded in
[the measurement-validity receipt](../evidence/measurement-validity-2026-12-10.json).

## 2026-12-10 - Fix stratification: three items removed, the gates named, one candidate recovered

**The direct answer.** The proposed fix list was stratified into realistic increments and then cross-checked by
a frontier judgment model, and the cross-check changed the plan. Three items are wrong against source and leave
the plan: the SYCL peer predicate, the reserve auto-shrink guard, and GPU-DMA expert residency out of the
page-locked arena. Seven Track-1 items move behind explicit design gates: the health endpoint (`T1-03`), the KV-tier
host mirror (`T1-07`), the prefetch hook (`T1-08`), the session identity (`T1-09`), the converter class (`T1-12`),
the per-stage KV pool (`T1-13`, with `T2-03` merged into it), and the KV VRAM claim (`T1-14`). `P4`, `P5`, `T2-02`,
`T2-04`, `T2-06`, `T2-07` and `T2-08` are design-gated as well. One item moves ahead of a rewrite it was wrongly gated on: the
single `--layer-split` deployment default no longer waits for the multi-GPU KV-tier and elastic-KV rewrite. One
candidate was missing entirely and is now recorded: the batch-slot release ordering in the serving path. The
labels were re-read against source for the three refutations, the `T1-06` alignment anchor and the `R3` admit
sites; everything else stays a judgment-tier read of the repository.

**The labels.** One closed label set, every row with a primary anchor.

| Label | Items | Count |
| --- | --- | --- |
| `verified-in-source` | T1-01, T1-02, T1-04, T1-05, T1-06, T1-10, P1, P2, P3 | 9 |
| `blocked-on-design` | T1-03, T1-07, T1-08, T1-09, T1-12, T1-13, T1-14, T1-16, P4, P5, T2-02, T2-03, T2-04, T2-06, T2-07, T2-08 | 16 |
| `blocked-on-host` | T2-01, T2-09, T1-18 | 3 |
| `needs-probe` | T1-17 | 1 |
| `wrong` | T1-11, T1-15, T2-05 | 3 |

A 33rd row, `T1-19`, is labeled `needs-probe` by the parent: its anchors are read from source.

**The increments.** **A**, host-side with no GPU and no design decision: `T1-01`, `T1-02`, `T1-04`, `T1-05`,
`T1-06`, `T1-16a`, touching `serve/server.py`, `serve/images.py`, `src/core/kv_file_store.cpp` and
`scripts/check_docs.py`, checked by `just serve-tests`, `python3 scripts/check_kv_coordinator.py` as pure host
C++, and `python3 scripts/check_docs.py`. **B**, host-side but needs a decision: `T1-03`, `T1-14`, `T1-16b`,
where the decisions are the health liveness versus readiness contract, the KV VRAM claim source, and contract
ownership including `docs/semantics.md`. **C**, needs an accelerator build: `T1-10`, `T1-18b` with its paired
re-measurement, `T1-17` as a read-only probe, and the KV-tier C++ cluster `T1-07`, `T1-08` and `T1-09` once
their design gates clear. **D**, a format bump or a new mechanism: `T1-13` merged with `T2-03`, and `T1-12`
once a converter class is chosen.

**The reorder, and the moves that change what ships first.**

1. `T1-01`, `T1-02`, `T1-04` and `T1-05` move up, ahead of the B550 rig. The earlier plan blocked
   host-side Python serving fixes on B550 clock-pinning proof; they are checked by `just serve-tests` with no
   GPU time.
2. `T1-06` moves up and is uncoupled from `T1-09`. `payload_offset_` is already aligned up to 4096
   at `src/core/kv_file_store.cpp:185`, so `O_DIRECT` needs no format bump. It is still not a two-line change:
   the 156 byte header, the 40 byte group entry, the heap vector buffer and the K8V4 group size are unaligned,
   so Linux `O_DIRECT` needs buffered metadata and a fallback, and macOS cannot catch the `EINVAL` because it
   has no `O_DIRECT`.
3. `T1-16` splits: the dangling-reference scanner in `scripts/check_docs.py` needs no owner decision
   and moves to stage A, while authoring the four normative contracts stays in stage B.
4. `T1-18b` is uncoupled from `T1-13` and `T2-03` and moves into stage C, with an explicit
   non-claims note that the KV pool stays in VRAM until `T2-03` and `T1-13` land. This is the one item that
   moved ahead of a rewrite it was wrongly gated on.
5. `T1-17` becomes a read-only probe, because the mechanism already exists.
6. `P4` and `P5` move after `P1` to `P3`, and the `T1-18a` to `P1` edge is dropped, because `P1` is a
   standalone JSON validator and does not depend on the deploy manifest.
7. The withdrawals move after the `P5` schema decision, so appending corrections does not produce a
   fourth schema variant. This turn settled that by adopting one canonical nine-key schema.

**The corrections applied this turn.** Four withdrawals were specified and never applied to the original
receipts; they are now applied with one canonical schema.

| File | Correction id | What it withdraws |
| --- | --- | --- |
| `evidence/b550-optuna-and-kv-correction-2026-12-10.json` | `P0-OPTUNA-VERDICT` | the sweep verdict was a threshold artifact, not a result about the knobs |
| `evidence/b550-optuna-and-kv-correction-2026-12-10.json` | `P0-KV-DECODE-CLAIM` | the decode delta is inside the recorded dispersion, so the percentage is not a performance result |
| `evidence/b550-two-tier-and-emulated-fp8-2026-12-09.json` | `P0-TWO-LANE-ORDERING` | the two-lane ordering is not resolvable at the recorded reps; the layer-split comparison is resolvable and stands |
| `evidence/b550-optane-cold-kv-2026-10-20.json` | `P0-COLD-KV-RATIOS` | the ratios are one pair with no interval; the correctness result is kept |
| `evidence/qwen4-35b-published-quant-landscape-and-budget-2026-12-08.json` | `P0-KV-BUDGET-FIELD` | the per-1K-context budget figure was a stale field, not a measurement |

One more annotation was added to `evidence/b550-optane-mflashkv-math-2026-12-10.json`. The `HIDE-WINDOW-INPUT`
correction had already withdrawn the hide window, but three derived fields and one idea reason still stated the
withdrawn values with no pointer. The fields are now marked WITHDRAWN in place with the original strings kept,
and a `HIDE-WINDOW-RESIDUAL` correction entry records the change. The sourced windows are 0.760 to 0.879 ms,
which is 14.8 to 17.1 groups or 126 to 146 blocks per window.

**The runbooks, and why `R3` must be fixed before anything is executed.** Eight runbooks were drafted and the
judgment model found a defect in each. `R3` is the mandatory one: moving `_queue_admit()` before `prepare()`
while keeping the old call double-counts the queue depth at `serve/server.py:3501`, self-rejects with 429 at
`depth == MAX_QUEUE_DEPTH - 1` at `serve/server.py:3493`, and leaks a slot because `_queue_release` decrements
once at `serve/server.py:3513-3528`. `R3` must enumerate all six admit sites, not only the three route handlers:
`serve/server.py:3556` (`Service.slot_action`), `:3864` (`Service.load`), `:4601` (`Service._run`, only when
`queue_state` is None), `:6372`, `:6495` and `:6641`, and also the four direct decrements of
`self.status["queued"]` at `:3561`, `:3590`, `:3869` and `:3886`, which bypass `_queue_release`. It must release
in a `finally` block, pass `queue_state` into both the stream and the non-stream branch, and use
`STRATA_MAX_QUEUE_DEPTH` from `serve/server.py:272` rather than the internal `STRATA_ENGINE_QUEUE_MAX` from
`serve/server.py:313`. The other seven runbooks (`R1` receipt and gate, `R2` paired run and dispersion, `R4` health and drain, `R5`
`O_DIRECT` and zero-copy, `R6` prefetch and L1 sizing, `R7` deployment cutover, `R8` correction process) each
need edits: `R4` must gate on the liveness versus readiness decision, `R5` must handle the unaligned header,
group entry, vector buffer and K8V4 group, `R6` must use `submit_read` with `wait_read` at a real pre-attention
boundary and add the coordinator wait test to the host check script, and `R8` is settled on one canonical
corrections schema.

**The first PR set, as commands to run.** Every command below is a command to run, not a result.

1. PR 1, `P1` plus `P2` plus `P3`: `python3 -m unittest tools.test_measurement_receipt -v`, then
   `validate`, `verify-pair` and `verdict` on a complete receipt, a valid pair and a mismatched pair,
   then the repository gate `just quality`.
2. PR 2, `T1-01` plus `T1-02`: `.venv/bin/python -m unittest serve.test_queue_bound
   serve.test_images serve.test_responses -v`, then `just serve-tests`, then `just quality`.
3. PR 3, `T1-04` plus `T1-05`: `.venv/bin/python -m unittest serve.test_lifecycle
   serve.test_http_limits serve.test_lockup_bounds serve.test_server -v`, then `just serve-tests`, then `just
   quality`.
4. PR 4, `T1-06` plus the KV-check hygiene: `python3 scripts/check_kv_coordinator.py` as pure host
   C++, then `python3 scripts/check_kv_tier_config.py --self-test`, then `just quality`.
5. PR 5, `T1-16a`: `python3 scripts/check_docs.py`, then `python3 -m unittest discover -s
   scripts/tests -v`, then `just quality`.

One owner sign-off on the canonical corrections schema and the optimizer gate stage name then unlocks PR 6, `P4`
plus `P5` plus `T1-18a`, which also needs no host time.

**The one thing to stop doing.** Stop gating the single-engine `--layer-split` deployment default (`T1-18b`) on
the multi-GPU KV-tier and elastic-KV rewrite (`T1-13` plus `T2-03`). Single `--layer-split` already runs today
without `--kv-grow`, so tying its promotion to the `T1-06`, `T1-07`, `T1-08`, `T2-03` and `T1-13` chain holds
the fastest measured serving configuration behind a multi-subsystem C++ and CUDA redesign whose host-mirror,
prefetch-hook and per-stage pool boundaries are not designed. Ship `T1-18b` on its own 6 to 7 rep paired proof,
with a non-claims note that the KV pool release waits on `T2-03` and `T1-13`, and defer `T1-13` and `T2-01`
through `T2-09` until `P1` through `P5`, the rig and `T1-18b` have landed.

The full label table, the refutations with their verification commands, the reorder, the increments, the
corrections, the runbook fixes and the PR set are recorded in the
[fix-stratification receipt](../evidence/fix-stratification-2026-12-10.json).

**Non-claims.** No Strata C++ or Python source was changed or compiled, no build was run, no test suite was run,
no SSH was used, and no service was started, stopped or restarted. The state changes in this unit of work are this entry, the
fix-stratification receipt, the four corrections arrays in the Optuna and KV, two-tier, cold-KV and quant landscape
receipts, the withdrawal annotation plus one correction entry in the Optane math receipt, and the resident-budget
declaration in the quant landscape receipt (23.66 GB trunk resident, 11.52 GB engram streamed, 35.18 GB total,
transcribed from that file's own figures).
Every label except the rows the parent verified is a judgment-tier read of the repository, not a verified fact,
and the four worker reports are untrusted input used for item titles and detail only. The eight runbooks are
proposed processes, not executed ones, and every acceptance command quoted from them is a command to run.
`T1-19` is labeled `needs-probe`: its anchors are read from source and its effect at concurrency 24 and above is
unmeasured. The build synthesis table carried `T1-18` under `verified-in-source`, which was a transcription error
taken from the earlier triage table; the receipt follows the judgment report, which labels it `blocked-on-host`
because the default cutover needs a B550 re-measurement. The earlier triage table in this file labels the anchor
verified-in-source. `just quality` was deliberately not run in this pass because it writes
outside the owned paths; the parent runs it.

## 2026-12-10 - PR set 1: host-side docs scanner, measurement receipt, KV store, admission, deadline and drain

**The direct answer.** Six host-side items from PR set 1 landed on `main` across thirteen commits from
`b4fb46022` to `e4718c0a7`: the `docs-references` scanner, the `strata-measurement-receipt-v1` tooling and gate,
the KV file store writer lock and opt-in direct I/O, single-slot queue admission before `load()` and
`prepare()` across text and image routes, the opt-in whole-request deadline, and the opt-in bounded SIGTERM
drain, followed by five repair commits addressing 16 findings (12 defect, 3 risk, 1 nit) from a read-only
adversarial frontier review. All new runtime behaviors are opt-in and off by default, and `just quality` is
green on a clean tree at `e4718c0a7`. Each item is implemented and exercised by host tests, none is measured
on real hardware.

| Item | Commits | What changed | Default |
| --- | --- | --- | --- |
| Docs scanner (`T1-16a`) | `33f34ccc6`, `b559c28fa` | `scripts/check_docs.py` scans source and markdown for boundary-delimited `docs/<path>.md` citations, checks case-sensitive paths and heading anchors, and allowlists 12 cited absent documents (75 citing-file entries, 0 violations); tests in `scripts/tests/test_check_docs.py` (14 then 24 tests) | Always on in `check_docs.py` and `just quality` |
| Measurement receipt (`P1`-`P3`) | `f74b22090`, `6862e5cff`, `aa2b9f932` | `tools/measurement_receipt.py` implements `validate`, `verify-pair` and `verdict` (2-SE bar, Welch unpaired, `d2(3)=1.693`, `d2(5)=2.326`, no range noise bands); `scripts/check_measurement_receipt.py` sweeps `evidence/` for v1 receipts without judging legacy files; tests in `tools/test_measurement_receipt.py` (24 then 38) and `scripts/tests/test_check_measurement_receipt.py` (7 then 10) | Self-test wired into `just quality`; 0 tracked v1 receipts |
| KV file store (`T1-06`) | `28a26cddc`, `45ff3d9bc`, `db851713b` | Fixed 3 stale cites in `scripts/check_kv_tier_config.py` (24 tests) and added `kv_coordinator_wait_test` to `scripts/check_kv_coordinator.py`; `src/core/kv_file_store.cpp` takes a non-blocking exclusive `flock` at open, closes in destructor, is non-copyable, adds opt-in `STRATA_KV_STORE_DIRECT` for 4096-aligned payloads with buffered fallback, and guards `AlignedBuffer` and `EINTR`/short-transfer loops; tests in `src/core/kv_file_store_test.cpp` | `flock` on by default; `STRATA_KV_STORE_DIRECT` off by default |
| Queue admission (`T1-01`, `T1-02`) | `633a6c992`, `e4718c0a7` | OpenAI chat, `/v1/responses`, Anthropic and image jobs (`serve/images.py`) take 1 queue slot before `svc.load()` and `svc.prepare()` and release it once in `finally`; `Service.load(queue_state)` avoids double admit; full queue returns 429 + `Retry-After`; tests in `serve/test_admit_before_prepare.py` (10) and `serve/test_image_admission.py` (8) | Always on on text and image routes |
| Request deadline (`T1-05`) | `11848bba0`, `e4718c0a7` | `STRATA_REQUEST_DEADLINE_S` bounds text and image requests (including load wait) inside the existing `_watch_client` thread with no added thread or timer, returning 503 before the first byte on expiry with outcome `deadline`; tests in `serve/test_request_deadline.py` (7 then 12) | Off by default (`0`) |
| SIGTERM drain (`T1-04`) | `4e7624994`, `51f69fe0c`, `e4718c0a7` | `STRATA_DRAIN_S` refuses new inference/image/slot/load requests with 503, waits up to the bound for in-flight requests (allowing active-drain MCP round 2 to re-queue), guards started SSE streams, then runs `run_closers()`; a second signal exits at once with a 5 s reap bound; tests in `serve/test_sigterm_drain.py` (7 then 17) | Off by default (`0`) |

**Verification.** At `e4718c0a7` on a clean tree (`source_dirty` false), `just quality` exited 0 with
`aggregate_passed` true across 27 checks: `serve-tests` ran 945 tests, OK, 11 skipped, in 343.233 s;
`script-tests` ran 243 tests, OK; `kv-coordinator` built and ran 10 ctest tests including
`kv_file_store_test` and `kv_coordinator_wait_test`; `compression-tools` ran 199 tests, OK, 3 skipped
(including 38 in `tools.test_measurement_receipt`); and `measurement-receipt`, `docs-index`,
`resident-budget` and `storage-device` all exited 0. Earlier in the unit before the repairs, the whole serve
suite passed at 902 tests after `633a6c992` and 926 inside the gate at `4e7624994`, and the targeted
admission and image sets passed in 15 of 16 runs; the 1 unreproduced failure was traced to a test race that
was removed in `e4718c0a7`, after which the targeted set passed 8 consecutive runs.

**Decisions.** The parent enabled the KV store `flock` by default because it changes nothing for a single
writer, while keeping `STRATA_KV_STORE_DIRECT`, `STRATA_REQUEST_DEADLINE_S` and `STRATA_DRAIN_S` opt-in and
off by default so the default runtime path stays byte-identical. `/v1/responses` full-queue refusals keep
`error.type` `server_error` with `code` `queue_full` to match the existing route body. Deliberate edge and
error-case changes are recorded: taking the queue slot early counts a request in `status["queued"]` during
`load()` and `prepare()`; buffered store transfer loops retry `EINTR` and report zero-length transfers as
short read/write; started SSE streams block late second status lines; and a client disconnecting during load
wait releases its place instead of loading the engine for an absent reader. No design-gated item was
touched (`/health` status, optimizer gate stage, corrections schema, or `--layer-split` default). Because
the first worker lane corrupted output three times with raw tool-call markers on the serving step, serving
steps moved to the Google AI Ultra lane, and because sandboxed workers cannot write `.git`, every commit was
created by the parent from each worker worktree and cherry-picked onto `main`.

**What is not exercised.** The Linux `O_DIRECT` path in `src/core/kv_file_store.cpp` was compiled only as
inactive code because this macOS host has no `O_DIRECT`; the store `flock` was tested between two open
descriptors in one process rather than across two separate OS processes; no real engine binary, GPU, CUDA,
HIP, SYCL or B550 run occurred; and neither `STRATA_REQUEST_DEADLINE_S` nor `STRATA_DRAIN_S` was enabled on
a live production lane (nothing on the B550 lanes was changed or restarted).

**Open items.**

- Batch-slot release ordering (`T1-19`) remains unprobed.
- Enabling `STRATA_DRAIN_S` or `STRATA_REQUEST_DEADLINE_S` on the B550 lane units is a live service change
  that was not made, so both stay off in production until an operator sets them.
- `StrataEngine.close()` can take up to its three existing 20 s stages after the `STRATA_DRAIN_S` bound has
  passed.
- A slot save sent after a SIGTERM drain began is refused like any other new work, so a session that lived
  only in engine RAM and was not saved earlier is not saved.
- The anchor check in `scripts/check_docs.py` follows the common heading-slug rule and may need adjusting for
  an exotic heading.
- The second MCP round of a multi-round request is refused at a full queue when no drain is running, as it
  was before this unit.

The full commit list, verification results, worker run records, decisions and open items are recorded in
[the PR set 1 receipt](../evidence/pr-set-1-2026-12-10.json).

**Non-claims.** Each item is implemented and exercised by host tests, none is measured on real hardware. No
raw storage latency or throughput figure and no resident byte total is claimed here. `just quality` was not
re-run in this documentation pass because it writes outside the two owned paths. Legacy receipts in
`evidence/` were not migrated or re-judged by `scripts/check_measurement_receipt.py`. Pre-repair suite
counts (902, 926 and 15 of 16) are cited from parent session records rather than retained gate logs.

## 2026-12-10 - B550 relaunch on main's serving code: fast pre-prepare refusal and exact queue bound

**The direct answer.** Both B550 lanes (`strata-qwen4.service` on port 18081 as lane A and `strata-qwen4-b.service`
on port 18082 as lane B) relaunched from `/home/kearm/strata-deploy-20261211` on `main`'s serving code at
`70c1080ea` (`serve/server.py` sha256 `4377c270`, `serve/images.py` `b6afeb9f`), gate-green before restart with
59 tests passing (`OK`) across the five new serving test modules (`test_admit_before_prepare`,
`test_image_admission`, `test_request_deadline`, `test_sigterm_drain`, `test_queue_bound`) under the lane's
own host interpreter, and four new benchmark/telemetry commits (`09de377f2`..`9d9ff0b7e`) landed on `main`.
Measured on real hardware on lane A only (descriptive comparison, not a protocol verdict): refusal before any
prompt work is about nine to fourteen times faster to answer (`72.6` ms to `7.742` ms mean at `c24`; `172.147` ms
to `12.122` ms mean at `c48`), the `STRATA_MAX_QUEUE_DEPTH=8` bound is now exact (peak queued depth `7` plus `1`
running, admitting `8` per burst instead of `9`), and served throughput and decode time per token are unchanged
within the per-request spread (`76.25` vs `74.6` tok/s at `c8`; `38.53` vs `38.31` tok/s at `c8r100`; decode
`8.736`-`8.958` vs `8.803`-`9.023` ms/tok). No protocol verdict exists for this run because all 12
control-versus-treatment verdicts were refused by `tools/measurement_receipt.py` for missing pairing fields,
single-repetition cells, and a `46` C versus `43` C idle temperature difference.

| Cell | Arm | Served / timed | 429 count & refusal ms mean (min-max) | Throughput (tok/s) | TTFT mean / max (ms) | Decode mean (ms/tok) | Peak queued / running |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `c8` | old | `24 / 24` | `0` (`-`) | `76.25` | `20688.732` / `58286.339` | `8.931` | `7 / 1` |
| `c8` | new | `24 / 24` | `0` (`-`) | `74.6` | `20565.65` / `51045.241` | `8.988` | `7 / 1` |
| `c24` | old | `9 / 48` | `39`: `72.6` (`36.329`-`99.668`) | `77.3` | `14338.209` / `27565.874` | `8.737` | `8 / 1` |
| `c24` | new | `8 / 48` | `40`: `7.742` (`5.209`-`9.632`) | `77.71` | `12554.56` / `24046.11` | `8.803` | `7 / 1` |
| `c48` | old | `9 / 48` | `39`: `172.147` (`160.177`-`180.294`) | `76.92` | `14483.971` / `27728.055` | `8.736` | `8 / 1` |
| `c48` | new | `8 / 48` | `40`: `12.122` (`6.241`-`16.655`) | `77.39` | `12615.295` / `24150.024` | `8.845` | `7 / 1` |
| `c8r100` | old | `24 / 24` | `0` (`-`) | `38.53` | `43079.548` / `157132.012` | `8.958` | `7 / 1` |
| `c8r100` | new | `24 / 24` | `0` (`-`) | `38.31` | `43371.606` / `131431.943` | `9.023` | `7 / 1` |

Closed-loop loopback runs on lane A (`127.0.0.1:18081`, 2 warm-ups, max 256 output tokens; `c8`/`c24`/`c48`
about 516 prompt tokens, `c8r100` about 3687); every 429 refusal carried `Retry-After: 1.0` on both arms, and the
old code admitted 9 per burst because the running request was not counted against `STRATA_MAX_QUEUE_DEPTH=8`.

**GPU telemetry.** Across all cells on lane A, GPU 0 (`00000000:04:00.0`, PCIe Gen3 x4 idling at Gen1 x4,
driver `595.58.03`, kernel `7.0.0-44-generic`, identical engine binary `03e55b1d` and model/flag digests in both
snapshots) reached up to `2070` MHz SM clock, `340.92` W power, and `66` C, with at most `1` request running at
any time; after restart via `20-deploy-20261211.conf`, lane A loaded in `23.0` s (`NRestarts=0`).

**Protocol outcome.** `tools/b550_telemetry.py` built 24 `strata-measurement-receipt-v1` receipts (4 cells x 3
metrics x 2 arms), and all 24 validate with `tools/measurement_receipt.py validate`, while all 12
control-versus-treatment verdicts were refused for three reasons: (a) the generated receipts carry no pairing
fields (`session_id`, `arm_order`), which `verify-pair` requires; (b) `reps` in the schema means repetitions of a
whole measurement, whereas one serving cell gives 1 repetition whose per-request samples form a within-cell
distribution, leaving no cross-repetition dispersion to pair on; and (c) while both settled snapshots agree on
rig, artifacts, resolved flags, clock (`P8`, `210` MHz SM, `405` MHz memory) and PCIe (`Gen1 x4`), idle GPU 0
temperature was `46` C for control and `43` C for treatment, and `verify-pair` compares temperature exactly on a
host with no clock pinning.

**What this shows and does not show.** The old code in `/home/kearm/strata-deploy-20261210` (`serve/server.py`
sha256 `04a760a0`, running since 2026-12-09 23:12 PST) was not the accept-everything code from 2026-12-09; it
already enforced the queue bound from the 2026-12-10 deploy on the stream path after prompt preparation. Because
that lockup fix was already live, this relaunch measures only the remaining difference: refusing excess concurrency
before any prompt work and making the bound exact (`8` admitted rather than `9`). The non-stream, image
admission, request deadline, and SIGTERM drain paths are exercised by the 59 host tests before restart rather
than by this loopback load. Lane B restarted later in `13.0` s on the same deploy directory and `70c1080ea` hash
and served `8/8` smoke requests at `84.2` tok/s with `128` output tokens on its older 2026-12-07 engine binary
(`7bcaa452`).

**What was not done.** `STRATA_REQUEST_DEADLINE_S` and `STRATA_DRAIN_S` remain unset on both lanes; no clock
pinning was configured; lane B still runs its older engine binary (`7bcaa452`); both lanes still bind `0.0.0.0`
behind their API key unchanged; nothing was measured on lane B under load beyond the 8-request smoke; and the
benchmark's hit-rate delta is empty in cells with more than 12 finished requests because the JSON endpoint keeps
only the newest 12 unless asked for all.

The full deploy record, snapshot-derived rig and artifact digests, cell tables, GPU telemetry, refused-verdict
details, and tooling commit list are recorded in [the B550 relaunch receipt](../evidence/b550-relaunch-2026-12-11.json).

**Non-claims.** Measured on real hardware on lane A only; descriptive comparison, not a protocol verdict.
Control and treatment ran sequentially on the same lane, engine binary, and model artifacts with no clock
pinning, so treatment ran on a card that was already warm. The control arm ran before `d2bc4bb87`, so its
benchmark `/metrics` delta is unavailable (covered by the 1 Hz sampler and server request records). No raw
storage latency or throughput number for a storage device and no resident byte total is claimed here, and no
API key appears in this entry or the receipt.

## 2026-12-11 - B550 rooflines: prefill is the x4 link, decode is 39 percent VRAM floor and 36 percent clock-scaled, and two lanes share one host core

**What was measured.** Cells of one concurrent request against the two running lanes on `b550-zt` (host
machine-id prefix `27e232eefb57`, `AMD Ryzen 9 5900XT` 16 cores / 32 threads, driver `595.58.03`, kernel
`7.0.0-44-generic`): lane A (`strata-qwen4.service`, port `18081`, GPU `0`, PCIe Gen3 x4 behind the chipset)
and lane B (`strata-qwen4-b.service`, port `18082`, GPU `1`, PCIe Gen4 x16 on the CPU root). Each card ran a
`14,487`-token prefill cell and a `518`-token prompt, `256`-output-token decode cell (`3` timed requests after
`1` untimed warmup; `2` timed requests after `2` warmups in the first prefill run), each with one-second `dmon`
(power, memory-controller busy share, PCIe receive), link and clock telemetry, and per-thread CPU of the engine
process. A locked-clock sweep then stepped SM clocks (`1005`, `1425`, `1905` MHz) with memory fixed at
`10251` MHz, first with both lanes busy and then decode alone per lane, followed by one concurrent control and
one reversible thread-placement probe. Clocks and thread affinities were restored and verified; no lane was
restarted and no engine code changed.

**Prefill on the x4 card is the link.** Lane A prefill with the other lane idle (`A-alone-boost-pre-a`)
measured `1,575.7 tok/s` (`1,575.659 tok/s` in the receipt) with `2,854.667 MB/s` mean PCIe receive over its
busy seconds (`1.8117 MB` per prefill token). The recorded host-to-device probe for card A is `2.869 GB/s`, so
the link alone predicts `1,583.57 tok/s` and the card reaches `0.99500` of it (`0.995` in the receipt).
Locking the SM clock with both lanes busy does not move lane A prefill: `1,560.2 tok/s` at `1005 MHz`,
`1,569.8 tok/s` at `1425 MHz`, `1,572.8` and `1,572.4 tok/s` at `1905 MHz` twice, and `1,609.5 tok/s`
unlocked. Mean power over the busy seconds in `A-c1-prefill` was `199.259 W`. Lane B on the same prompt
(`B-alone-boost-pre-a`) measured `5,192.2 tok/s` (`5,192.202 tok/s` in the receipt) idle, `14,208.556 MB/s`
mean PCIe receive, and `2.7365 MB` per token, which the `26.245 GB/s` link would allow at `9,590.65 tok/s`
(`link_ratio=0.54138`), so B is not link-bound; with both lanes busy it followed the SM clock (`3,243.4`,
`4,092.2`, `4,766.2`, and `4,769.6 tok/s`, and `4,922.7 tok/s` unlocked). Bytes per prefill token ranged
`1.1428` to `2.7365 MB` on B with clock and condition, and `1.7029` to `1.8329 MB` on A. Consequence for the
two-tier design: on this prompt the x4 slot holds A at its PCIe link (`1,575.7` vs `5,192.2 tok/s` idle, a
`3.3x` prefill difference between two identical cards), and
no SM clock or power change recovers it; only fewer bytes per token or a wider slot does.

**Decode VRAM lower bound.** Per decoded token at full expert hit, the served geometry reads `629,383,040 B`
of experts (`40` layers x top-`8` x `1,966,822 B` mean per slot), `2,340,326,912 B` of `dense.bin`,
`131,727,360 B` of GDN state read and written, plus KV (`5,760 B` per cell across `10` QSA layers, capped at
`2,051` selection-window cells) and indexer (`5,120 B` per `4`-token block across `10` QSA layers):
`3,105,086,592 B` at a `518`-token context, which is `3.50343 ms` at the measured `886.3 GB/s` triad
bandwidth. An earlier working figure counted the experts alone (`0.71 ms`, which would have put decode `12x` above
its floor); `dense.bin` (`2,340,326,912 B`) is three quarters of the `3,105,086,592 B` total at `518`
tokens and the experts one fifth, so a token is `2.5x` above its byte floor (`8.920` against `3.503 ms`). At measured hit rates
in the unlocked alone cells, the estimator computes `achieved_fraction=0.39228` (`3.49917 ms` floor vs
`8.920 ms/token`, `112.1 tok/s`) on lane A (`A-alone2-boost-dec`, with `0.39196` at `8.922 ms/token` in
`A-alone-boost-dec-a`) and `achieved_fraction=0.40599` (`3.49561 ms` floor vs `8.610 ms/token`, `116.15 tok/s`)
on lane B (`B-alone2-boost-dec`, with `0.40345` at `8.659 ms/token` in `B-alone-boost-dec-a`). This floor is
a lower bound (`native_dense_bytes=null`): the quantized non-expert weights in VRAM are not counted because
their sizes exist only in the pack on the host.

**What the clock response separates.** With the other lane idle, decode took `12.185`, `10.303`, and
`9.241 ms/token` on A at `1005`, `1425`, and `1905` MHz, and `11.783`, `9.955`, and `8.853 ms/token` on B.
The least-squares line `t(f) = a + b / f` has residuals within `0.03 ms` (`-0.0296 ms` max magnitude on A,
`0.0001 ms` on B) and splits a token into a clock-independent part (`a = 5.9269 ms`, `b = 6278.2 ms*MHz` on A;
`a = 5.5811 ms`, `b = 6232.9 ms*MHz` on B) and a clock-scaled share at `1905 MHz` (`compute_share=0.3573` on
A, `0.3696` on B). Projected to the `2100 MHz` ceiling, the fit gives `8.916 ms/token` on A and
`8.549 ms/token` on B, close to the unlocked boost cells (`8.920` and `8.918 ms/token` on A; `8.610` and
`8.563 ms/token` on B), so the SM clock has little headroom left. The VRAM floor (`3.49706` to `3.50343 ms` on
A, `3.49561` to `3.49706 ms` on B) sits inside the clock-independent part (`a = 5.9269 ms` on A, `5.5811 ms`
on B), which is what a memory-bound term should do since memory clock was held at `10251 MHz`. After the
byte floor, `2.08` to `2.42 ms` per token (roughly a quarter) is neither byte traffic nor clock-scaled
work; it holds launch, polling, and small-kernel latency and is unattributed because the engine has no
kernel timing. Memory controllers were active `51.417` percent of busy seconds on A (`clk2-A-boost-dec`;
`57.655` and `56.033` percent in `A-c1-decode`/`2`) and `63.333` percent on B (`clk2-B-boost-dec`; `62.481`
percent in `B-c1-decode`); that is time active, not bandwidth. Steady PCIe receive during decode across the
`clk2-A-*` cells was `12.222` to `121.3 MB/s` (`0.109` to `1.121 MB` per token), so the `2.869 GB/s` x4 link
does not bound single-request decode.

**Two lanes decoding at once cost 1.7438x and 1.9704x per lane, and the cause is one shared core.**
Concurrent unlocked decode took `15.555 ms/token` (`64.29 tok/s`) on A (`clk2-A-cc-dec`) and
`16.965 ms/token` (`58.95 tok/s`) on B (`clk2-B-cc-dec`) against `8.920 ms/token` (`112.1 tok/s`) and
`8.610 ms/token` (`116.15 tok/s`) alone (contention ratios `1.7438x` on A and `1.9704x` on B in the
estimator; `1.7434x` to `1.7689x` on A and `1.9592x` to `2.0006x` on B across unlocked boost controls). Both
engines pin the layer loop (the host thread) to the first physical core by default (`--host-core first`,
`src/program/generate.cpp:1111` and `src/program/generate.cpp:3000`; `include/strata/kernels/cpu/pool.hpp:84-86`
and `include/strata/kernels/cpu/pool.hpp:145`). While decoding alone in the boost cells, the host thread of
each engine held `92.714` to `93.143` percent of one CPU on A (`96.643` percent in `clk2-A-f1905-dec`) and
`95.0` to `95.091` percent on B (`98.0` percent in `clk2-B-f1005-dec`); concurrently they held `50.136` percent
on A and `48.15` percent on B. Whole-process CPU (`proc_pct_mean`) was `1,288.727` to `1,328.786` percent in
the alone boost cells (`proc_pct_max` up to `1,603.0` percent in `clk2-A-f1905-dec`), which at a `0.989` to
`0.994` expert hit rate is attributed to pool threads waiting rather than expert work (inferred; no
per-thread work counter exists). Moving lane B's `7` threads from CPU `0` to
CPU `15` at runtime let lane A recover to `9.048 ms/token` (`1.0143x` vs `A-alone2-boost-dec`) but dropped
lane B to `15.136 ms/token` alone (`clk2-B-moved-alone-dec`), because CPU `15` carries a pool worker from each
lane and B's host thread got `55.889` percent mean (`71.0` percent max). All `44` lane B thread affinity masks
were restored and verified against their pre-probe masks. Lane B prefilling while lane A decodes cost A
`1.4427x` (`12.869 ms/token` vs `8.920 ms/token`) while B ran `4,273.9 tok/s` (`4,273.872 tok/s` in the
receipt).

**The serial-lane ceiling.** Output stayed `74.70` (`C1`), `76.25` (`C8`), `77.30` (`C24`), and
`76.92 tok/s` (`C48`) on lane A with `STRATA_MAX_QUEUE_DEPTH=8`. The lane's serial ceiling
(`1000 / decode_ms_tok`) is `112.11 tok/s` (`110.88` to `112.13 tok/s` across A alone boost baselines) on A
and `116.14 tok/s` (`115.49` to `116.78 tok/s` across B alone boost baselines) on B, so concurrency on one
lane only adds queueing. Concurrently, the two lanes delivered `64.29 tok/s` on A and `58.95 tok/s` on B
against `112.1 tok/s` and `116.15 tok/s` alone.

**What is estimable and what is not.** Tight: prefill on the x4 card (`link_ratio=0.99500` idle; `0.93335` to
`1.02826` across A prefill points) and the decode clock response (`residuals` within `0.03 ms` alone,
`predict_2100` `8.916` and `8.549 ms/token`). Bracketed: decode, as VRAM byte floor
(`achieved_fraction=0.39228` on A and `0.40599` on B in `alone2-boost`), clock-scaled share
(`compute_share=0.3573` on A and `0.3696` on B at `1905 MHz`), and the remaining unattributed
clock-independent latency. Not estimable from any record: achieved VRAM bandwidth during inference, kernel or
phase time, and the quantized non-expert bytes.

**Open choice recorded, not decided.** The worker pool takes no CPU list and places one worker on every
physical core, so no flag layout gives each lane's host thread a core free of the other lane's (or its own)
pool workers. A reserved-core list for the pool, or a per-lane partition of the pool's cores, is the candidate;
two-lane decode recovery without shared-core contention is inferred from the probe, not measured.

**Tool and receipt.** [tools/b550_roofline.py](../tools/b550_roofline.py) (stdlib only,
`estimate --input FILE [--json]`) computes the prefill link ratio, the VRAM decode floor, the inverse-clock
fit, the lane contention ratio, and the serial-lane ceiling from recorded points;
[tools/fixtures/b550_roofline_2026-12-11.json](../tools/fixtures/b550_roofline_2026-12-11.json) carries this
session's cells, [tools/test_b550_roofline.py](../tools/test_b550_roofline.py) pins the estimator to their
values, and the full receipt is recorded in
[the B550 rooflines receipt](../evidence/b550-rooflines-2026-12-11.json).

**Non-claims.** Descriptive cells, not randomised protocol verdicts: cells were not randomised, prompts differ
by nonce between cells, cards were not idle-temperature matched, and differences under `2` percent between
cells lie inside the repeat spread seen here. The decode floor is a lower bound because the quantized
non-expert weights in VRAM are not counted; the clock-independent term is not split between byte traffic and
launch, polling, or small-kernel latency; achieved VRAM bandwidth during inference and kernel/phase timing were
not measured. The shared-core result is one probe per placement with `3` timed requests per cell (`2` timed
requests in the first prefill run), showing the mechanism rather than a validated two-lane configuration.
Nothing here measures a higher power limit, NVLink, Optane, another quantization, a layer-split engine, or
a batched decode path, and no API key appears in this entry or the receipt.
## 2026-12-11 - B550 rooflines, second pass: a shared host core cost the second card half its throughput, and the fix is a CPU partition

**What this pass was.** The first pass ended with a measured cost for two lanes decoding at once (`1.74x` and `1.97x` per lane) whose cause was that both engines pin their layer-loop host thread to the first physical core. This pass tested the fix, added the memory clock as a second manipulation axis, and probed the power limit. The host rebooted in the middle of the first probe (`21:54` local): the kernel driver had moved to `595.112.07` while the userspace `libcuda` and `libnvidia-ml` on disk were still `595.58.03`, so `nvidia-smi` reported a driver and library version mismatch and both lane services exited `1` until `apt-get install --reinstall -y libnvidia-compute-595 nvidia-utils-595` put the matching files back (the same installed versions, nothing upgraded, nothing removed, no reboot). The lanes came back on their own.

**Isolation first, then a durable configuration.** Moving lane B's seven core-`0` threads to core `15` at runtime, with lane A keeping core `0` and all `88` masks recorded first and restored and verified afterwards, took concurrent decode to `9.370 ms/token` on A (`106.7 tok/s`) and `8.956` on B (`111.7 tok/s`) against `8.920` and `8.610` alone, with the host threads at `91.9` and `95.4` percent of a core instead of `50` and `48`. That is the mechanism, but it needs an agent holding the box. The durable form is a per-lane systemd CPU partition: lane A gets `CPUAffinity=0-7 16-23` with `STRATA_HOST_CORE=first` (host thread on core `0`, pool workers on cores `1-7`), lane B gets `CPUAffinity=8-15 24-31` with `STRATA_HOST_CORE=last` (host thread on core `15`, pool workers on cores `8-14`). With that in place and the lanes restarted once, concurrent decode measured `8.941 ms/token` on A (`111.8 tok/s`) and `8.616` on B (`116.1 tok/s`), with host threads at `95.9` and `95.3` percent: `227.9 tok/s` from the pair against `123.2` with the default placement and `228.3` for two independent lanes. Each lane's process also fell from about `1,400` to about `700` percent CPU, because the pool now has seven workers per lane instead of fifteen.

Two earlier attempts failed and are worth recording. `AllowedCPUs` in the same drop-ins restricted nothing: the cgroup's `cpuset.cpus` and `cpuset.cpus.effective` were empty, and the engine pins its pool workers by absolute core number, so lane B's pool took core `0`, where lane A's host thread sits. A partition that left the sibling CPU of a host core reachable by the other lane also failed: the host threads fell to `49` to `60` percent and decode to `13.5` to `17.5 ms/token`. The partition is the third form because the engine reads the CPUs it may use at startup and then pins its own threads inside that set. Rollback: remove `30-cpu-partition.conf` from `strata-qwen4.service.d` and `30-cpu-partition-b.conf` from `strata-qwen4-b.service.d`, `systemctl --user daemon-reload`, restart both units.

**Decode is memory-scaled as much as it is core-scaled.** Locking the memory clock with the SM clock free took decode from `8.920` to `15.077 ms/token` on A at `5001 MHz` and to `77.561` at `810 MHz`, and from `8.610` to `14.568` and `77.744` on B. Fitting `t = a + b / f_sm + c / f_mem` over the locked cells of both axes gives, at `1905 MHz` and `10251 MHz`, `9.071 ms` on A (`3.506 ms` SM-scaled, `5.899 ms` memory-scaled, largest residual `0.17 ms`) and `8.656 ms` on B (`3.543` and `5.947`, residual `0.24`). The memory-scaled part is larger than the VRAM byte floor of `3.503 ms`, which is what the `51` to `63` percent memory-controller activity measured earlier implies: the cards move their per-token bytes at roughly three fifths of the triad bandwidth. The two scaled terms overlap on the machine, so the split is a fit rather than two independent budgets.

**Prefill.** Card A's prefill is the link: `1,575.7 tok/s` with the other lane idle, `0.995` of what its `2.869 GB/s` can carry, unchanged by the SM clock (`1,560.2` to `1,572.8 tok/s` from `1005 MHz` to boost) and unchanged by the memory clock (`1,580.4 tok/s` at `5001 MHz`). Card B's prefill, with the other lane idle, is `5,161.6 tok/s` and follows both axes: `3,355.7 tok/s` at `1005 MHz`, `4,244.0` at `1425`, `5,045.1` at `1905`, and `3,334.9` at `5001 MHz` of memory clock; the inverse-clock fit puts `56.2` percent of its time in the clock-scaled term at `1905 MHz`, and the two-axis fit splits it `1,650.7 ms` SM-scaled against `1,468.4 ms` memory-scaled out of `2,844.9 ms`.

**Power.** Card B at a `350 W` limit of its `450 W`: decode unchanged at `8.584 ms/token`, prefill `5,003.0 tok/s` against `5,161.6`, mean power `311 W`. This workload does not press the card's power limit.

**Tool.** [tools/b550_roofline.py](../tools/b550_roofline.py) now fits both clock axes over the points its fixture marks for the fit, and its report carries the coefficients, the three parts of the model at a reference point and the per-point residuals.

**Non-claims.** The additive two-axis model charges a fixed term, an SM-scaled term and a memory-scaled term; on the machine the two scaled terms overlap, so the shares are not independent budgets. The CPU partition was measured with three timed requests per cell on one prompt shape and at concurrency one only; its cost at a low expert hit rate, where the CPU pool does real expert work, was not measured, and it halves each lane's pool workers from fifteen to seven. The driver repair reinstalled the two already-installed user-space packages at their installed versions and rebooted nothing. The memory-clock axis was measured at `5001` and `810 MHz` with the SM clock free and the SM axis separately, and the power limit was probed at one point on card B only. The host reboot during the first probe destroyed that probe's lane B cell, and its numbers were taken from the cells that completed.
## 2026-12-11 - B550 rooflines, third pass: the clock terms do not add, decode is flat in context, and the power and concurrency curves under the partition

**What this pass was.** Four things the second pass left open: whether the single-axis clock fits add when both clocks move, how decode depends on context length, a power-limit curve with more than one point, and concurrency above one request under the per-lane CPU partition. One access note: the ZeroTier overlay between the M4 and `b550` passed no traffic in either direction while both nodes reported the network OK and saw each other as direct LAN peers, so this pass ran over the LAN alias; the host's address, route and network file were intact and the cause was not diagnosed.

**The two clock terms do not add.** Locking both clocks at once, with the other lane idle, gave `16.956`, `14.881` and `13.619 ms/token` on A at `1005`, `1425` and `1905 MHz` with the memory clock at `5001 MHz`, against `18.403`, `16.444` and `15.263` from the additive model fitted on the single-axis cells: `7.9`, `9.5` and `10.8` percent under. Card B gave `16.645`, `14.283` and `13.194` against `18.072`, `16.092` and `14.899`: `7.9`, `11.2` and `11.4` percent under. With both clocks lowered a token takes `1.4` to `1.8 ms` less than the sum of the two separate effects, so the SM-scaled and memory-scaled terms share about `1.5 ms` per token. A combined-norm refit over every cell of a card did not remove the bias (its joint residuals stayed at `-0.6` to `-1.5 ms`), so the interaction is not a simple power norm. The practical reading: the single-axis fits are sensitivities, and the additive model over-predicts by about a tenth wherever both clocks are below their defaults.

**Decode is flat in context.** With `128` output tokens after prompts of about `4k`, `16k` and `32k` tokens, card A decoded at `9.014`, `9.189` and `8.979 ms/token`; card B at `8.635`, `8.546`, `8.395` and `9.128 ms/token` through `64k`. That is about `8 ns` per token of context on B and nothing measurable on A, which is what the byte model predicts: the KV read stops at the `2,051`-cell selection window and the indexer adds `1,280 B` per token of context. What changes with length is prefill per request, because each request carries a fixed cost: through time-to-first-token against prompt tokens, card A's marginal rate is `2,168 tok/s` after `2.24 s` per request, and card B's is `5,347 tok/s` with no measurable fixed cost (`4,046` to `5,425 tok/s` observed over `4k` to `64k`).

**The power curve.** Card B keeps its prefill within `1` percent of its `450 W` rate at a `400 W` cap (`5,123.6` against `5,161.6 tok/s`), loses `3` percent at `350 W`, `8` percent at `300 W` and `26` percent at `250 W` (`3,824.3 tok/s`, its clocks falling to about `1,000` to `1,500 MHz`). Its decode is unchanged to `300 W` (`8.704 ms/token`) and loses `5.6` percent at `250 W` (`9.087`). Card A, bound by its link, is insensitive at `300 W` (`8.983 ms/token` and `1,596.6 tok/s`).

**Concurrency under the partition.** With both lanes loaded at once, each lane held its full decode rate at every concurrency: `8.814` to `8.829 ms/token` on A and `8.553` to `8.595` on B from `4` to `24` requests offered per lane, with host threads at `94.3` to `98.8` percent. Median inter-token latency did not move with load (`8.9 ms` on A, `8.6` on B). Its `95th` percentile was `12.3` to `12.5 ms` on A and `9.3` to `9.4 ms` on B under load, inside the `9.4` to `12.3` and `9.1` to `9.8 ms` the single-request cells of the earlier passes showed, so no tail penalty beyond the single-request spread is established. What moved was time to first token (the benchmark's own linearly interpolated percentiles): `p50` `7.8 s` on A and `7.0 s` on B at `4` concurrent, `14.3 s` and `8.3 s` at `8`, with `p95` `32.4` and `25.9 s`. At `24` offered per lane with queue depth `8`, each lane admitted `8` and refused `16` within a median of `5.8 ms` on A and `5.6 ms` on B. Lane B alone at `8` concurrent gave `97.88 tok/s` against `96.39` while A also ran, its engine decode `8.557` against `8.583 ms/token`. The pair's combined output was `174.5 tok/s` at `4` each, `173.47` at `8` each and `174.21` at `24` offered each, against about `123` before the partition.

**Tool.** [tools/b550_roofline.py](../tools/b550_roofline.py) keeps a decode cell locked to another memory clock out of the one-axis fit and checks it against its card's two-axis fit instead, so its report names where the additive model fails; the fixture carries this pass's cells and the concurrency rows.

**Non-claims.** The joint points were taken at one memory clock (`5001 MHz`) and three SM clocks per card with the other lane idle; the interaction at other clock pairs is not measured. The context sweep used `128` output tokens per request and reached `64k` tokens on card B and `32k` on card A. The power curve is four points on card B and one on card A. The concurrency cells used one prompt shape and three to twelve timed requests per lane, and their output rate counts prefill time, so it is lower than the engine's decode rate. The ZeroTier fault is recorded as observed, not diagnosed.
## 2026-12-11 - Access to the B550: the ZeroTier overlay fails on the host's non-primary ports, the WAN is not the cause, and the record and monitor are in the tree

**The question.** The ZeroTier overlay to `b550` carried no traffic in either direction during the third roofline pass while the LAN path worked, and the LAN alias then flapped too. Is the overlay usable without the WAN's flapping, and what is actually failing? Everything below was measured read-only on both machines; no ZeroTier setting, controller assignment, kernel setting or SSH configuration was changed. The full record is [the ZeroTier overlay diagnosis](../evidence/b550-zerotier-overlay-diagnosis-2026-12-11.json).

**What is established.** The fault is not the LAN and not this Mac's ZeroTier as a whole: over 575 samples from `01:00:55Z` to `01:15:55Z` the LAN ping passed 562 times, another overlay member answered at `195.7 ms`, and `strix` stayed `DIRECT`. It is not loss of controller or planet contact either: the median age of the last controller message was `7.7 s` while the overlay was down and `9.6 s` while it was up. During the failure the two agents kept a direct path and exchanged keepalives on the LAN, yet no frame of the virtual network crossed in either direction; the B550's kernel neighbor entry for this Mac read `FAILED`, its overlay interface carried only its own unanswered ARP requests at one per second, and this Mac's ARP entry read `(incomplete)` in all 119 failing samples and resolved in all 456 passing samples. This Mac's kernel then flagged the route `REJECT`, which turns every send into `Host is down`.

**What the result follows.** The overlay was up on exactly one selected path and down on the others: up for all 456 samples in which this Mac's agent had selected `192.168.1.250/9993` (the B550's primary port on its macvlan address), down for 105 samples on `192.168.1.171/61682` and 12 on `192.168.1.171/55892` (its secondary and tertiary ports on the wired address). The selected path changed at `01:06:25Z` and `01:07:26Z`, and the overlay recovered at `01:07:32Z`. The WAN witness reported OK beside 114 of the 119 failing samples and partial beside 3 when each is joined to its nearest witness sample within 31 seconds, and OK beside 116 when none is left out, so in this record the WAN is at most a trigger.

**What makes the choice possible.** This Mac's agent runs with `defaultBondingPolicy` `active-backup` (a `home-bond` policy with `failoverInterval` 2000 bound to one other peer). The B550's agent listens on `192.168.1.171` and `192.168.1.250`, ports `9993`, `41467` and `56487`, and on its Docker and libvirt bridges, with port mapping and the TCP fallback relay enabled; it reported `tcpFallbackActive` true, had relayed contact with its controller (`151 ms`) and planet (`601 ms`), and has no `local.conf`.

**Inferred, not measured.** The active-backup selection treats the non-primary-port paths as alive because keepalives succeed on them, so it does not fail over, and the overlay stays down until something forces a new selection. The 61-second LAN drop the monitor caught (`01:06:20Z` to `01:07:21Z`, on `en0`, the Wi-Fi port) preceded the switch that restored it here. Whether it is the port or the address that makes a path dead is not separated, because both changed together.

**The LAN alias.** The `B550` alias resolves `b550.lan` through the router's DNS on every connection, so it depends on the Wi-Fi link and on that resolution.

**What to do next, in order.** First confirm the path rule on more episodes with [tools/zt_overlay_monitor.py](../tools/zt_overlay_monitor.py) (`monitor --seconds 3600`, then `analyze`). Second, separate the port from the address by capturing on the B550 on `enp7s0` and `mv0` separately during a failing episode and reading its own agent's path to this Mac. Third, as a reversible candidate fix that was not applied, bind the B550's agent to its primary port on the two LAN addresses, or disable its secondary and tertiary ports. Fourth, or instead, exempt the B550 from active-backup on this Mac. Until then the lanes that answered when tested are the LAN address with `HostKeyAlias B550` (no router DNS), `b550-jump` through `strix`, and `strix-zt`. The WAN's own flapping is a separate matter: `router-witness` holds no samples, and the B550's agent reports a surface address at `149.28.242.65` that is not the site's, although the host has no tunnel of its own.

**Non-claims.** The path rule was observed in one pair of episodes over fifteen minutes, from this Mac's agent's view only. Nothing here says why frames stop on those paths, and both candidate fixes are untested. A partial WAN verdict means the witness's Cloudflare reference failed while gateway, modem, DNS and two API endpoints passed. The raw monitor log and captures live under the ignored `build/reports/zerotier-20261211/`; the receipt carries their measured values.

### 2026-12-22: Upstream v0.2.38 reconciliation

Reconciled `upstream/main` (`dcdffb052`, v0.2.38) with the RESMP-DEV fork (`origin/main` `11049fdf7` and local `main` `e8b7db7a1`) on branch `feat/reconcile-upstream-v0238` in `.worktrees/reconcile-v0238`:

- **Commit 1 (`ff52ede3c`):** Unified `origin/main` and local `main`, keeping all 183 `evidence/` files (with the Holo4 retirement from `e8b7db7a1` and dangling-import cleanup from `ebc94eb26`) and unioning `scripts/check_structure.py`.
- **Commit 2 (`9d3aec457`):** Real two-parent merge adopting the upstream v0.2.38 layout (`engine/`, `terminal/serve/`, `terminal/tools/`, `terminal/setup.py`, `app/`), excluding all upstream `.github/workflows`, `.github/ci`, `.github/scripts`, `.github/CONTRIBUTING.md`, and `.github/SECURITY.md` (0 workflows), and preserving RESMP-DEV governance, `CLAUDE.md -> AGENTS.md`, 8 specialist docs, `evidence/`, `scripts/`, `plugins/`, `data/`, `.canary.json`, and unique `tools/`.
- **Commit 3 (`10ba8bc0d`):** Ported `STRATA_HOST_STDCXX` (`f52fc07ab`), auto-detected `cublasLt.h` MXFP8 (`VEC32_UE8M0`) support via `check_cxx_source_compiles` with `-DSTRATA_CUBLASLT_MXFP8=ON/OFF` override (fixing CUDA 13.2 `nvcc` + distro 12.4 `cublasLt.h` on B550), fixed `qsa_decode_attn.cu` `attn_chunk_kernel_pre75<1, 8, false, false, 16>` (`SWAP_XZ` for `STRATA_GEOMETRY=q4_lite`), ported `STRATA_IO_TIMEOUT_MS` / `STRATA_LOCKUP_TIMEOUT_MS` bounds, and ported `run_bounded` and optional llama patches to `terminal/setup.py`.
- **Commit 4 (`faef650d6`):** Ported Class B server hardening deltas and unit tests to `terminal/serve/` (`47 passed` under `pytest`).
- **Commit 5 (`570809c23`):** Ported opt-in Class B engine features into `engine/`: disaggregated KV tier (`kv_coordinator`, `kv_file_store`, `kv_mooncake_store`, `kv_placement`, `kv_read_batch`, `kv_tier_hooks`, `kv_tier_session`), accelerator plugin C ABI seam (`runtime/`), DeepSeek V4.1 host contracts (`deepseek/`), confidence-varlen planner (`spec/confidence_varlen.*`), `STRATA_ENTROPY` trace (`core/entropy.hpp`), STFH v1 MTP residual trace (`trace/mtp_features.hpp`), batched-prefill routing trace v2 (`routing/trace.hpp` using distinct magic `"SPF2"` `0x32465053u`, `static_assert != "STRP"`), and E5M2 half of `fp8_bits.hpp`. Retired obsolete Class C checks (`check_native_dump_guard.py`).
- **B550 upstream baseline receipt:** `evidence/b550-upstream-v0238-control-2026-12-22.json` (copied from `/Users/kearm/strata/build/reports/upstream-b550-test/receipt.json`; `Qwen4-35B-A3B-UD-Q4_K_M`, `-DSTRATA_GEOMETRY=q4_lite`, 116.4 tok/s stream decode / 111.7 tok/s throughput decode / 410.7 tok/s prefill on GPU 1, ~9.8 GiB co-resident VRAM).
- **B550 reconciled live test (`570809c23`):** `evidence/b550-reconciled-v0238-2026-12-22.json` (copied from `/Users/kearm/strata/build/reports/reconciled-b550-test/receipt.json`; built unmodified on CUDA 13.2 + GCC 15.2 in 432s; 28/28 Class B C++ tests passed; 117.9 tok/s decode / 439.2 tok/s prefill on GPU 1, 20771 MiB / 27 GiB RAM, `refused`/`succeeded`/`failed` outcome counters live in `/metrics`).
- **B550 `GSQ-RCO-IQ3_XXS` live benchmark (`570809c23`):** `evidence/b550-reconciled-v0238-rco-iq3xxs-2026-12-22.json` (copied from `/Users/kearm/strata/build/reports/reconciled-b550-rco-iq3xxs/receipt.json`; `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` `IQ3_XXS` @ `5b8788d17dd22efd7ba0b78c05ac2d02ce35a121`, SHA-256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`; cold start 12s, expert cache 5,554/10,240 = 54.2%, non-stream 240.4 prefill / 129.7 decode, stream TTFT 0.099s / 371.6 prefill / 169.4 decode, 143p/128g throughput 710.4 prefill / 158.4 decode at 92.7% hit in the same ~9.8 GiB co-resident VRAM on GPU 1).
- **Commit 6 (gate retargeting + B550 GCC 15 test fixes + Vision deadlock fix):** Retargeted `justfile`, `scripts/strata.py`, `scripts/check_*.py`, `scripts/tests/`, `docs/README.md`, and `README.md` to the v0.2.38 layout. Added `#include <cstring>` to `engine/src/core/kv_failure_injection_test.cpp` and registered `lockup_bounds_test` in `engine/CMakeLists.txt`. Fixed a self-deadlock in `terminal/serve/server.py` `Vision.encode()` calling `self.restart()` while holding non-reentrant `self.lock` (factored `_restart_locked()`; `test_vision_workdir.py` now 5/5 in 0.34s). Added hard `timeout` bounds to `run_logged()` in `scripts/strata.py`. Full `terminal/serve/` suite (`just serve-tests`) was observed at 3,127 passed / 75 skipped / 4 failed (`test_conversation_cache_budget.py`, `test_gpu_roles_server.py`, `test_stream_ownership.py` x2) plus 5 pre-existing Vision assertion mismatches (`test_vision_cpu_fallback.py` x2, `test_vision_elastic.py` x3); `just quality` runs the 52 Class B hardening + deadlock tests directly.
- **Deferred items:** Optional llama.cpp research patches (`STRATA_DETERMINISTIC_IQ`, `STRATA_EXACT_COPY`, `STRATA_TOKEN_IMATRIX`) remain in `ff52ede3c:setup.py` until ported to `terminal/setup.py`; `test_setup_config.py` invokes `metal/setup_mac.py` in a synthetic temp repo on macOS.
- **Non-claims:** Local macOS `just quality` does not compile CUDA kernels; the 2 tiny GCC 15 test fixes (`kv_failure_injection_test.cpp`, `lockup_bounds_test` CTest registration) were not re-run on B550 after commit `570809c23`.
