# Research and Evidence

<cite>
**Referenced Files in This Document**
- [README.md](file://README.md)
- [docs/README.md](file://docs/README.md)
- [docs/architecture.md](file://docs/architecture.md)
- [docs/HOW_IT_WORKS.md](file://docs/HOW_IT_WORKS.md)
- [docs/MODELS.md](file://docs/MODELS.md)
- [docs/DETAILS.md](file://docs/DETAILS.md)
- [docs/BATCHING.md](file://docs/BATCHING.md)
- [docs/BATCHED_DMA.md](file://docs/BATCHED_DMA.md)
- [docs/KV_DISAGGREGATION.md](file://docs/KV_DISAGGREGATION.md)
- [docs/OPTANE_KV_TIER.md](file://docs/OPTANE_KV_TIER.md)
- [docs/PREFILLER.md](file://docs/PREFILLER.md)
- [docs/PRUNING.md](file://docs/PRUNING.md)
- [docs/COMMUNITY_BENCHMARKS.md](file://docs/COMMUNITY_BENCHMARKS.md)
- [docs/RESEARCH_RUNS.md](file://docs/RESEARCH_RUNS.md)
- [bench/bench_vs_llama.py](file://bench/bench_vs_llama.py)
- [bench/gdn_chunk_bench.cpp](file://bench/gdn_chunk_bench.cpp)
- [tools/research_run.py](file://tools/research_run.py)
</cite>

## Table of Contents
1. [Introduction](#introduction)
2. [Project Structure](#project-structure)
3. [Core Components](#core-components)
4. [Architecture Overview](#architecture-overview)
5. [Detailed Component Analysis](#detailed-component-analysis)
6. [Dependency Analysis](#dependency-analysis)
7. [Performance Considerations](#performance-considerations)
8. [Troubleshooting Guide](#troubleshooting-guide)
9. [Conclusion](#conclusion)
10. [Appendices](#appendices)

## Introduction
This document synthesizes Strata’s technical foundation, append-only design decisions, research run results, community benchmarks, and experimental implementations into one evidence-oriented reference. It is not a standalone product manual: operational installation, hardware requirements, and user-facing behavior are owned by the repository README and documentation index, while this document focuses on architecture, performance methodology, MoE optimization strategies, batched DMA, tiered KV storage, pruning prototypes, and the validation boundaries around each claim.

The project currently targets local inference for Qwen3.8-Flash-Next on supported NVIDIA and AMD GPUs with experimental Intel support, using an inherited engine, installer, local API, web application, and specialized backend documentation. The single implementation plan and decision record live in `docs/architecture.md`, which also owns the append-only work log. Product status claims remain bounded by that file and by dated evidence rather than by general statements.

**Section sources**
- [README.md:1-124](file://README.md#L1-L124)
- [docs/README.md:1-88](file://docs/README.md#L1-L88)
- [docs/architecture.md:1-135](file://docs/architecture.md#L1-L135)

## Project Structure
Strata separates user-facing entry points, architectural decisions, measurement evidence, core C++/CUDA/HIP source, kernels, tools, server code, and platform-specific integration. For research and evidence purposes, the most relevant areas are:

| Area | Responsibility | Evidence or implementation anchor |
| --- | --- | --- |
| Product and governance entry point | Current status, ownership, and non-claims | [README.md](file://README.md), [docs/architecture.md](file://docs/architecture.md) |
| Documentation map | Routing between operational and technical references | [docs/README.md](file://docs/README.md) |
| Architecture and append-only decisions | Ownership boundaries, open choices, contracts, project status | [docs/architecture.md](file://docs/architecture.md) |
| Engine explanation | Plain-language model split across GPU, RAM, CPU, SSD | [docs/HOW_IT_WORKS.md](file://docs/HOW_IT_WORKS.md) |
| Model sizes, variants, and measured speed | Quantization surface, RAM fit, prompt/decode throughput tables | [docs/MODELS.md](file://docs/MODELS.md), [docs/DETAILS.md](file://docs/DETAILS.md) |
| Batch processing | Multi-request slots, fairness, pipeline grouping, exactness controls | [docs/BATCHING.md](file://docs/BATCHING.md) |
| Experimental transfer path | Batched DMA submission and parity tests | [docs/BATCHED_DMA.md](file://docs/BATCHED_DMA.md) |
| Tiered KV storage | L0–L3 coordinator, block store ABI, group sizing, durability rules | [docs/KV_DISAGGREGATION.md](file://docs/KV_DISAGGREGATION.md), [docs/OPTANE_KV_TIER.md](file://docs/OPTANE_KV_TIER.md) |
| Flash-Next prefiller | Phase-specialized auxiliary prefiller planner and capture format | [docs/PREFILLER.md](file://docs/PREFILLER.md) |
| Expert pruning | Prototype baselines, coverage ladders, custom decoder plans | [docs/PRUNING.md](file://docs/PRUNING.md) |
| Community benchmark method | Report template, required metadata, correctness checks | [docs/COMMUNITY_BENCHMARKS.md](file://docs/COMMUNITY_BENCHMARKS.md) |
| Long-document research runs | Conversation cache, pinned checkpoints, expert slot tradeoffs | [docs/RESEARCH_RUNS.md](file://docs/RESEARCH_RUNS.md) |

```mermaid
graph TB
    User["User or Application"] --> API["Local API / Web App"]
    API --> Server["Server Layer"]
    Server --> Engine["Inference Engine"]
    Engine --> GPU["GPU Experts and Attention"]
    Engine --> RAM["Host Experts and Pinned Memory"]
    Engine --> SSD["SSD Lookup Tables and Optional KV Tier"]
    Bench["Benchmarks and Tools"] --> Engine
    Docs["Documentation and Evidence"] --> Engine
```

**Diagram sources**
- [docs/HOW_IT_WORKS.md:1-77](file://docs/HOW_IT_WORKS.md#L1-L77)
- [docs/architecture.md:1-135](file://docs/architecture.md#L1-L135)

**Section sources**
- [docs/README.md:1-88](file://docs/README.md#L1-L88)
- [docs/architecture.md:1-135](file://docs/architecture.md#L1-L135)
- [docs/HOW_IT_WORKS.md:1-77](file://docs/HOW_IT_WORKS.md#L1-L77)

## Core Components
Strata’s technical foundation can be understood as a layered system built around a large routed Mixture-of-Experts transformer.

| Layer | What it does | Key evidence |
| --- | --- | --- |
| Model representation | 48 trunk layers, 36 GDN layers, 12 QSA layers, 512 routed experts per layer, top-10 routing, shared expert, PLE at layer 2, native 262,144-token context | [docs/PREFILLER.md](file://docs/PREFILLER.md) |
| Expert placement | Hot experts on GPU; all experts available in host memory or mapped from disk; SSD n-gram lookup table; adaptive swapping | [docs/HOW_IT_WORKS.md](file://docs/HOW_IT_WORKS.md), [docs/DETAILS.md](file://docs/DETAILS.md) |
| Speculative decoding | MTP draft layer guesses tokens; target decoder verifies them; optional prompt-lookup drafts | [docs/HOW_IT_WORKS.md](file://docs/HOW_IT_WORKS.md), [docs/DETAILS.md](file://docs/DETAILS.md) |
| Batch processing | Up to N conversation slots sharing verify windows; optional grouped MTP and multi-GPU pipeline | [docs/BATCHING.md](file://docs/BATCHING.md) |
| Host-device transfers | Normal per-expert copies plus experimental batched DMA submission | [docs/BATCHED_DMA.md](file://docs/BATCHED_DMA.md) |
| KV residency | VRAM hot window, pinned host cache, optional NVMe cold tier, optional shared store | [docs/KV_DISAGGREGATION.md](file://docs/KV_DISAGGREGATION.md), [docs/OPTANE_KV_TIER.md](file://docs/OPTANE_KV_TIER.md) |
| Auxiliary prefiller planning | Host-side planner binds dense and hot-expert MXFP4 sizes to deployed pack metadata without claiming runtime integration | [docs/PREFILLER.md](file://docs/PREFILLER.md) |
| Pruning prototype | Vendor Coder control, activation/routing coverage ladders, custom decoder candidate matrix | [docs/PRUNING.md](file://docs/PRUNING.md) |

The repository explicitly separates implemented behavior from planned or experimental behavior. For example, the current quantization surface lists executable setup choices such as Q2_0, IQ2_XS, IQ3_XXS, IQ3_S, Coder IQ1_M, UD-Q4_K_XL, and UD-IQ4_XS, while noting that NVFP4 research forks and future pruned artifacts are not current default paths.

**Section sources**
- [docs/PREFILLER.md:1-200](file://docs/PREFILLER.md#L1-L200)
- [docs/HOW_IT_WORKS.md:1-77](file://docs/HOW_IT_WORKS.md#L1-L77)
- [docs/DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)
- [docs/BATCHING.md:1-200](file://docs/BATCHING.md#L1-L200)
- [docs/BATCHED_DMA.md:1-114](file://docs/BATCHED_DMA.md#L1-L114)
- [docs/KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [docs/PRUNING.md:1-200](file://docs/PRUNING.md#L1-L200)

## Architecture Overview
Strata’s architecture centers on three responsibilities:

1. **Correctness-first execution:** Quantization, routing, caching, and installer changes must preserve outputs and failure paths before they are accepted as optimizations.
2. **Tiered resource use:** GPU, host RAM, CPU, and SSD are coordinated so that expensive experts stay near compute when possible, while derived state remains reconstructable.
3. **Evidence-bound claims:** Measured performance comes second to correctness but is still required for speed claims; defaults remain byte-identical until a documented architecture decision changes them.

```mermaid
flowchart TD
    Start(["Request Enters"]) --> CheckState["Check Prompt Cache and Conversation State"]
    CheckState --> Prefill{"Prefill Needed?"}
    Prefill -->|Yes| BatchPrefill["Batched Prefill or Chunked Read"]
    Prefill -->|No| Decode["Decode Verify Window"]
    BatchPrefill --> SelectExperts["Select Top-K Experts Per Position"]
    SelectExperts --> ExecuteHot["Execute Hot Experts on GPU"]
    SelectExperts --> ExecuteCold["Execute Cold Experts on CPU or SSD Path"]
    ExecuteHot --> MergeOutputs["Merge Outputs Across Experts"]
    ExecuteCold --> MergeOutputs
    MergeOutputs --> Drafting["MTP or Prompt-Lookup Drafting"]
    Drafting --> Verify["Target Decoder Verification"]
    Verify --> UpdateKV["Update KV Residency"]
    UpdateKV --> Output["Stream Token or Answer"]
```

**Diagram sources**
- [docs/HOW_IT_WORKS.md:1-77](file://docs/HOW_IT_WORKS.md#L1-L77)
- [docs/BATCHING.md:1-200](file://docs/BATCHING.md#L1-L200)
- [docs/KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)

The appendix-style architecture and governance section defines ownership boundaries, open choices, contracts to preserve, and project status. Notably, it states that nothing in the architecture file makes an unmeasured hardware claim, and that durable evidence must bind revision, scope, commands, and non-claims.

**Section sources**
- [docs/architecture.md:1-135](file://docs/architecture.md#L1-L135)

## Detailed Component Analysis

### Append-Only Design Log and Decision Record
The append-only policy is central to reproducibility. Decisions are recorded with a claim, evidence, revision, and explicit non-claims rather than being retroactively rewritten. This avoids silent drift between what users observe and what the documentation says.

Key decision properties include:

| Decision area | Policy | Why it matters |
| --- | --- | --- |
| Architecture file | Single implementation plan, ownership, choices, and work log | Keeps governance separate from specialized procedure pages |
| Product status | README owns compact status; architecture owns detailed matrix | Prevents one place from becoming stale or overclaiming |
| New features | Opt-in; defaults unchanged | Reduces regression risk |
| Remote hardware | Bounded execution identities and alias-based selection | Prevents uncontrolled remote usage |
| External artifacts | Prequantized files are research inputs unless produced by an RESMP-owned pipeline | Maintains provenance and hashability |
| Receipts | Bind evidence to revision, dirty state, scope, commands, and non-claims | Makes measurements auditable |

```mermaid
flowchart TD
    Change["Proposed Change"] --> Classify["Classify as Correctness, Performance, Usability, or Measurement"]
    Classify --> RequiredChecks["Required Checks Based on Area"]
    RequiredChecks --> Evidence["Record Durable Evidence"]
    Evidence --> NonClaims["Record Non-Claims Explicitly"]
    NonClaims --> Decision["Append Decision to Work Log"]
```

**Diagram sources**
- [docs/architecture.md:1-135](file://docs/architecture.md#L1-L135)

**Section sources**
- [docs/architecture.md:1-135](file://docs/architecture.md#L1-L135)

### Batched DMA Submission
Batched DMA is an experimental path that reduces host submission overhead for independent expert uploads. It uses CUDA 13.0+ `cudaMemcpyBatchAsync` when enabled, with a fallback to per-expert copies for older toolkits or unsupported cases.

Important characteristics:

| Aspect | Behavior |
| --- | --- |
| Enablement | `--pcie-mode dma` and `STRATA_DMA_BATCH=1` |
| Overlap hint | `STRATA_DMA_BATCH=2` sets CUDA 13.4 overlap preference; older builds behave like mode 1 |
| Constraints | Immutable pinned host sources; disjoint device destinations; existing stream ordering |
| Safety | A submission error fails the engine rather than signaling readiness for stale weights |
| Testing | Parity test matrix covers 0, 1, 4, 17, 64, 128, and 129 uploads across small, medium, and large upload sizes |
| Measured effect | Median submission latency fell sharply; total transfer time changed only slightly |
| Model-level claim | No generation-speed gain was established by the initial full-model screen |

```mermaid
sequenceDiagram
    participant Caller as "Verifier Group"
    participant DMA as "DMA Helper"
    participant Runtime as "CUDA Runtime"
    participant Device as "Device Memory"

    Caller->>DMA: "Submit independent expert uploads"
    alt "Batch size <= 128 and CUDA >= 13.0"
        DMA->>Runtime: "cudaMemcpyBatchAsync"
        Runtime->>Device: "Parallel or ordered copies"
        Runtime-->>DMA: "Event/callback signaling"
    else "Fallback"
        DMA->>Runtime: "Per-expert copy"
        Runtime->>Device: "Copy"
    end
    DMA-->>Caller: "Completion or failure"
```

**Diagram sources**
- [docs/BATCHED_DMA.md:1-114](file://docs/BATCHED_DMA.md#L1-L114)

**Section sources**
- [docs/BATCHED_DMA.md:1-114](file://docs/BATCHED_DMA.md#L1-L114)

### Tiered Storage Algorithms and KV Disaggregation
The KV disaggregation design proposes four tiers:

| Tier | Location | Role |
| --- | --- | --- |
| L0 | VRAM | Hot page slots and resident CLOCK resolver |
| L1 | Pinned host RAM | Bounded working set with logical keys, geometry epochs, residency state, and pin counts |
| L2 | Local fast NVMe | Immutable fixed-size groups with checksums and CRC verification |
| L3 | Optional shared store | Quota-bounded restore, asynchronous batching, object placement, replication, and pool access |

The tier coordinator owns placement, I/O, metadata, validation, and observability. It does not replace the hot VRAM window, nor does it allow partial or unavailable cold-tier data to silently become zero-filled KV. Groups are aligned to the selected KV format: FP16, INT8, Q4_0, and K8V4 each produce different blocks-per-group and group-byte sizes.

```mermaid
classDiagram
    class KvTierCoordinator {
        +session_id
        +stage
        +batch_slot
        +size_and_own_L1_slots()
        +issue_reads_and_writes()
        +maintain_readiness_and_pin_state()
        +update_device_side_tables()
        +publish_completed_groups()
        +invalidate_on_reset_or_restore()
        +export_counters_and_traces()
    }

    class KvBlockStore {
        +contains(key) bool
        +get(request, error) bool
        +put(request, error) bool
        +invalidate(key, error) bool
    }

    class KvReadBatch {
        +logical_blocks
        +target_L1_slots
        +event_stream_dependencies
        +priority
        +deadline
    }

    KvTierCoordinator --> KvBlockStore : "owns L2/L3 stores"
    KvTierCoordinator --> KvReadBatch : "produces batches"
```

**Diagram sources**
- [docs/KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)

The B550 fast-NVMe tier is operationally identified by model and serial rather than unstable `/dev/nvmeN` names. It is an HPE P4800X TLC SSD, not 3D XPoint, and its endurance budget must be respected. The pager tolerates damaged blocks through CRC refusal, but filesystem corruption can lose entire files, so clean unmounts and volume health checks are part of the procedure.

**Section sources**
- [docs/KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [docs/OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)

### MoE Optimization Strategies
MoE optimization in Strata spans expert placement, routing observation, speculative decoding, and pruning prototypes.

| Strategy | Purpose | Evidence boundary |
| --- | --- | --- |
| Adaptive expert cache | Keep frequently used experts on GPU; move others to RAM or mapped SSD | [docs/HOW_IT_WORKS.md](file://docs/HOW_IT_WORKS.md), [docs/DETAILS.md](file://docs/DETAILS.md) |
| Low-RAM mode | Map experts from disk when host RAM cannot hold all experts | [docs/DETAILS.md](file://docs/DETAILS.md) |
| KV streaming and formats | Stream KV cache from RAM and reduce KV memory footprint | [docs/DETAILS.md](file://docs/DETAILS.md) |
| MTP drafting | Use the model’s own draft layer to propose tokens | [docs/HOW_IT_WORKS.md](file://docs/HOW_IT_WORKS.md) |
| Prompt-lookup drafts | Reuse earlier text as drafts where acceptance justifies cost | [docs/HOW_IT_WORKS.md](file://docs/HOW_IT_WORKS.md) |
| Literal prefill routing capture | Record true router IDs and weights during batched prefill | [docs/PREFILLER.md](file://docs/PREFILLER.md) |
| Expert pruning | Measure vendor Coder control and plan Strata-owned pruned decoders | [docs/PRUNING.md](file://docs/PRUNING.md) |

Coverage evidence shows that decode-only traces overstate prompt activation coverage. For example, a retained-expert ladder reached 100% decode coverage at 192 and 256 experts per layer, but the same workload touched many more layer/expert pairs during prompt routing. This is why the pruning prototype requires held-out agent traces rather than a single decode trace.

```mermaid
flowchart TD
    Trace["Agent Routing Traces"] --> Coverage["Compute Activation Coverage"]
    Coverage --> PromptCoverage{"Prompt Coverage Matches Decode Coverage?"}
    PromptCoverage -->|No| ExpandTraces["Add Tool Calls, Long Prompts, Failures, Concurrency"]
    PromptCoverage -->|Yes| CandidatePlan["Evaluate Retained Expert Count"]
    ExpandTraces --> Coverage
    CandidatePlan --> QualityControl["Run Held-Out Quality and Throughput Controls"]
```

**Diagram sources**
- [docs/PRUNING.md:1-200](file://docs/PRUNING.md#L1-L200)
- [docs/PREFILLER.md:1-200](file://docs/PREFILLER.md#L1-L200)

**Section sources**
- [docs/HOW_IT_WORKS.md:1-77](file://docs/HOW_IT_WORKS.md#L1-L77)
- [docs/DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)
- [docs/PRUNING.md:1-200](file://docs/PRUNING.md#L1-L200)
- [docs/PREFILLER.md:1-200](file://docs/PREFILLER.md#L1-L200)

### Flash-Next Phase-Specialized Prefiller Planning
The phase-specialized prefiller is a future opt-in auxiliary prompt-phase set of weights trained against the frozen low-bit decoder. The current implemented piece is a host-only planner; training, GGUF artifact generation, and runtime integration are not claimed.

Key contract details:

| Element | Detail |
| --- | --- |
| Template models | ISTA-DASLab Qwen3.8-27B NVFP4 prefiller and the associated paper are templates, not dependencies |
| Phase handoff | Prompt positions construct GDN, QSA K/V/indexer, PLE history, and ordinary layer outputs; decode uses the frozen decoder |
| Shared parameters | Embeddings, output head, norms, routers, and PLE tables may be shared initially |
| Planner input | Pack metadata, expert ID mapping, and routing traces |
| Trace formats | Legacy serve-mode unit-weight traces and STRP v2 batched-prefill records with true float32 router weights |
| Validation | Schema, geometry, range, finiteness, duplicate, and completeness checks reject malformed traces |

```mermaid
sequenceDiagram
    participant Planner as "Prefiller Planner"
    participant Index as "Pack Index"
    participant Native as "Native Experts File"
    participant Map as "Expert ID Map"
    participant Trace as "Routing Trace"
    participant Manifest as "Prefiller Plan Manifest"

    Planner->>Index: "Read pack metadata"
    Planner->>Native: "Read expert layout"
    Planner->>Map: "Resolve physical-to-source mapping"
    Planner->>Trace: "Parse legacy or STRP v2 records"
    Planner->>Planner: "Validate geometry, ranges, duplicates, weights"
    Planner->>Manifest: "Write hot-expert manifest with coverage"
```

**Diagram sources**
- [docs/PREFILLER.md:1-200](file://docs/PREFILLER.md#L1-L200)

**Section sources**
- [docs/PREFILLER.md:1-200](file://docs/PREFILLER.md#L1-L200)

### Community Benchmarks and Methodology
Community benchmarks are encouraged as a way to validate performance across heterogeneous hardware. The repository provides both internal measurement examples and a standardized submission process.

Recommended report contents:

| Category | Required fields |
| --- | --- |
| Hardware | GPU model and VRAM, selected GPUs for multi-GPU runs, CPU, installed RAM, storage type, PCIe link speed, power limits, background workloads |
| Software | OS, Strata commit and engine version, driver and CUDA or ROCm version, release binary or source build, changed build options |
| Model | Exact repository and revision when available, quantization, GGUF filenames, vision encoder, custom packs, expert profiles, hashes or reproducible preparation steps |
| Settings | Launch command, context limit, KV type and streaming window, expert cache, low-RAM mode, prefill size, CPU workers, MTP, reasoning effort, sampling, calibration flags |
| Workload | Benchmark command or script, prompts, actual token counts, output cap, repetitions, cache state, timing boundaries |
| Results | Prompt throughput, decode throughput, time to first token, total latency, memory observations, failures, skipped cases |

Validation guidance includes measuring multiple runs, separating warm-up and loading, recording reused versus freshly processed tokens, avoiding divide-generated throughput, and attaching engine timing lines. Optional correctness checks include coding tasks, tool-call outcomes, image questions, and long-context needle recall via `tools/needle_bench.py`.

**Section sources**
- [docs/COMMUNITY_BENCHMARKS.md:1-178](file://docs/COMMUNITY_BENCHMARKS.md#L1-L178)

### Research Run Results and Experimental Findings
Research runs focus on long-document workflows, pinned checkpoints, expert-slot tradeoffs, and reproducibility constraints.

Representative findings:

| Experiment | Result | Interpretation |
| --- | --- | --- |
| Long document repeated questions | First question cold read took hundreds of seconds; subsequent questions were much faster with a pinned checkpoint | Conversation cache and pinned prefixes remove re-read cost |
| Expert slots vs KV blocks | Increasing expert slots improved decode; increasing KV resident blocks had little marginal value in the tested regime | VRAM allocation toward experts helped decode under those conditions |
| Reproducibility flag | `STRATA_IQ_MT_MIN=1` removes drafting-dependent rounding differences for IQ models | Greedy repeats become more stable across runs |
| Batched prefill routing | True router weights and positions were captured alongside layer and request metadata | Enables accurate hot-expert planning rather than unit-weight approximation |

The research-run script `tools/research_run.py` exercises a document and question list against a server with and without pinned prefix semantics, supporting controlled comparisons.

**Section sources**
- [docs/RESEARCH_RUNS.md:1-60](file://docs/RESEARCH_RUNS.md#L1-L60)
- [tools/research_run.py](file://tools/research_run.py)

## Dependency Analysis
Strata’s research-relevant dependencies can be divided into internal modules, external libraries, and external model artifacts.

| Dependency category | Examples | Boundary |
| --- | --- | --- |
| Internal source | `src/`, `include/strata/`, `serve/`, `tools/`, `bench/` | Owned implementation and tests |
| Platform backends | CUDA, HIP, SYCL | Backend-specific builds and evidence |
| Third-party libraries | llama.cpp/ggml parts | MIT license; limited to specific third-party areas |
| External models | Qwen3.8-Flash-Next, Swift 1.5, Unsloth variants, OrcaRouter | Separate licenses; not part of the repository itself |
| External prequantized artifacts | Lucebox or vendor Coder GGUFs | Research inputs only unless produced by an RESMP-owned pipeline |

```mermaid
graph LR
    Repo["Strata Repository"] --> Core["Engine, Kernels, Serve, Tools"]
    Repo --> Docs["Architecture, Procedures, Evidence"]
    Core --> CUDA["CUDA Backend"]
    Core --> HIP["HIP Backend"]
    Core --> SYCL["SYCL Backend"]
    Repo --> Models["External Model Artifacts"]
    Models --> License["Model Licenses"]
```

**Diagram sources**
- [docs/architecture.md:1-135](file://docs/architecture.md#L1-L135)
- [docs/HOW_IT_WORKS.md:1-77](file://docs/HOW_IT_WORKS.md#L1-L77)

**Section sources**
- [docs/architecture.md:1-135](file://docs/architecture.md#L1-L135)
- [docs/HOW_IT_WORKS.md:1-77](file://docs/HOW_IT_WORKS.md#L1-L77)

## Performance Considerations
Performance claims in Strata are deliberately scoped. The repository distinguishes between:

- **Measured values:** Numbers tied to named hardware, model, revision, workload, and limits.
- **Estimates:** Predictions that are not validated by the same-day control on named hardware.
- **Experimental paths:** Features such as batched DMA, auxiliary prefiller runtime, and KV disk tier that require additional validation before promotion.

Key measurement practices:

1. **Same-day controls:** Speed improvements require a matched control on the target hardware.
2. **Byte-identical defaults:** New features do not change defaults unless an architecture decision documents the change.
3. **Reproducible settings:** Calibration source identities, deterministic IQ behavior, prompt cache state, and expert-cache adaptation must be controlled when comparing versions.
4. **Separate metrics:** Prompt throughput, decode throughput, time to first token, total latency, and memory are distinct and should not be conflated.
5. **Failure accounting:** Cancelled, failed, or out-of-memory runs belong outside successful throughput summaries.

The internal benchmark suite includes Python and C++ benchmarks, while community reports provide external hardware validation. The repository also warns that certain environment variables and flags exist to improve reproducibility but may reduce speed.

**Section sources**
- [docs/architecture.md:1-135](file://docs/architecture.md#L1-L135)
- [docs/DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)
- [docs/COMMUNITY_BENCHMARKS.md:1-178](file://docs/COMMUNITY_BENCHMARKS.md#L1-L178)
- [bench/bench_vs_llama.py](file://bench/bench_vs_llama.py)
- [bench/gdn_chunk_bench.cpp](file://bench/gdn_chunk_bench.cpp)

## Troubleshooting Guide
For research and evidence work, troubleshooting should begin with environment identity and evidence hygiene.

| Problem area | Recommended check |
| --- | --- |
| Wrong remote or device | Confirm model, serial, mountpoint, SMART health, and filesystem state before running KV-tier experiments |
| Unreproducible IQ outputs | Use `STRATA_IQ_MT_MIN=1` and disable adaptive swaps, PCIe fraction computation, and prompt cache when comparing greedy runs |
| Slow prompt reads | Check chunk size, expert cache residency, KV streaming, and whether prompts are reused |
| Batch slowdowns | Ensure experts mostly fit in VRAM; otherwise batch slots buy waiting time, not per-request speed |
| Disk-tier corruption | Verify exFAT clean state, unmount sequence, and dedicated subdirectories |
| Missing community data | Follow the report template, attach per-run JSON/CSV, and separate successful runs from failures |

The repository’s main troubleshooting guide, installation documentation, and hardware-specific pages cover startup, memory, GPU, port, update, and driver issues. The fast-NVMe KV tier document adds operational diagnostics for device identity, mount options, unmount safety, filesystem integrity, concurrency, capacity, and health monitoring.

**Section sources**
- [docs/TROUBLESHOOTING.md](file://docs/TROUBLESHOOTING.md)
- [docs/INSTALL.md](file://docs/INSTALL.md)
- [docs/OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)
- [docs/BATCHING.md:1-200](file://docs/BATCHING.md#L1-L200)
- [docs/DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)

## Conclusion
Strata’s research and evidence base is strongest where it ties every performance claim to named hardware, pinned revisions, runnable commands, and explicit non-claims. Its append-only architecture log prevents silent drift between observed behavior and documented intent. The experimental components—batched DMA, phase-specialized prefiller planning, KV disaggregation, and expert pruning—are valuable research directions, but they are clearly separated from accepted serving paths.

For reproducibility, readers should prefer:

- Dated evidence directories and JSON receipts.
- Exact launch commands and configuration files.
- Separate prompt and decode measurements.
- Correctness checks alongside throughput numbers.
- Clear boundaries between implemented behavior, planned design, and experimental proof-of-concept results.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Appendix A: Representative Hardware and Reported Speeds
Reported speeds vary by GPU, CPU, RAM, model size, quantization, context length, and workload. The repository publishes representative RTX 5070 and AMD RX 9070 XT tables, with longer-context and multi-GPU results in the details and community benchmark folders.

| Hardware family | Example metric | Source |
| --- | --- | --- |
| RTX 5070 | Short-chat write, 128K context, and prompt read rates per model size | [docs/MODELS.md](file://docs/MODELS.md) |
| AMD RX 9070 XT | Same metric categories as above | [docs/MODELS.md](file://docs/MODELS.md) |
| Community multi-GPU systems | Titan RTX, Instinct MI50, Arc Pro B60, Quadro RTX 4000 | [docs/COMMUNITY_BENCHMARKS.md](file://docs/COMMUNITY_BENCHMARKS.md) |

**Section sources**
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [docs/COMMUNITY_BENCHMARKS.md:1-178](file://docs/COMMUNITY_BENCHMARKS.md#L1-L178)

### Appendix B: External References
Where applicable, Strata documentation cites external papers, upstream projects, and hardware specifications:

| Reference | Context |
| --- | --- |
| ISTA-DASLab Qwen3.8-27B NVFP4 prefiller | Template model for auxiliary prompt-phase weights |
| *Disaggregated Quantization: Specializing LLM Prefill and Decode* | Conceptual motivation for phase-specialized prefiller |
| NVIDIA NCCL copy-engine implementation | Conceptual reference for batched DMA idea |
| CUDA `cudaMemcpyBatchAsync` runtime API | Contract reference for batched DMA |
| HPE P4800X published specification | Device endurance and performance context for the fast NVMe KV tier |
| llama.cpp/ggml | Third-party library used by Strata |

These links appear in the batched DMA and prefiller documents and in the how-it-works credits. They are referenced as conceptual or operational context, not as endorsements of unrelated performance claims.

**Section sources**
- [docs/PREFILLER.md:1-200](file://docs/PREFILLER.md#L1-L200)
- [docs/BATCHED_DMA.md:1-114](file://docs/BATCHED_DMA.md#L1-L114)
- [docs/OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)
- [docs/HOW_IT_WORKS.md:1-77](file://docs/HOW_IT_WORKS.md#L1-L77)