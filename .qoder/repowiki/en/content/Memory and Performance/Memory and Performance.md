# Memory and Performance

<cite>
**Referenced Files in This Document**
- [architecture.md](file://docs/architecture.md)
- [DETAILS.md](file://docs/DETAILS.md)
- [OPTANE_KV_TIER.md](file://docs/OPTANE_KV_TIER.md)
- [KV_DISAGGREGATION.md](file://docs/KV_DISAGGREGATION.md)
- [KV_PREFETCH.md](file://docs/KV_PREFETCH.md)
- [DISJOINT_EXPERT_CACHE.md](file://docs/DISJOINT_EXPERT_CACHE.md)
- [VRAM_ELASTIC.md](file://docs/VRAM_ELASTIC.md)
- [BATCHING.md](file://docs/BATCHING.md)
- [MULTI_GPU.md](file://docs/MULTI_GPU.md)
- [PREFILLER.md](file://docs/PREFILLER.md)
- [PROMPT_CACHE_TAIL.md](file://docs/PROMPT_CACHE_TAIL.md)
- [server.py](file://serve/server.py)
- [generate.cpp](file://src/program/generate.cpp)
- [expert_cache.cpp](file://src/core/expert_cache.cpp)
- [kv_coordinator.cpp](file://src/core/kv_coordinator.cpp)
- [kv_tier_session.cpp](file://src/core/kv_tier_session.cpp)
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
This document explains Strata’s memory and performance model for tiered storage, KV cache optimization, expert caching, batching, concurrent request handling, profiling, and production monitoring. It focuses on how data moves between VRAM, RAM, Optane (operationally named), and SSD tiers under pressure, and how those mechanisms affect latency, throughput, and correctness.

At a high level:
- Model experts live primarily in host RAM or mapped storage and are promoted to per-GPU expert caches.
- KV state is streamed from pinned host RAM into a small VRAM window; long contexts can be persisted to a fast NVMe cold tier.
- Prefetching overlaps KV uploads with prefill computation.
- MoE expert routing benefits from disjoint GPU expert ownership and adaptive promotion controls.
- Batching and layer splits share compute across requests and GPUs while trading expert-cache capacity for concurrency.
- VRAM elasticity lets an application reserve GPU memory by unmapping the tail of the segmented expert cache.

**Section sources**
- [architecture.md:1-135](file://docs/architecture.md#L1-L135)
- [DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)

## Project Structure
Strata’s memory and performance behavior spans several layers:

| Layer | Responsibility | Relevant files |
|---|---|---|
| Documentation and design contracts | Tier definitions, limits, measured baselines, and operational procedures | [architecture.md](file://docs/architecture.md), [DETAILS.md](file://docs/DETAILS.md), [KV_DISAGGREGATION.md](file://docs/KV_DISAGGREGATION.md), [OPTANE_KV_TIER.md](file://docs/OPTANE_KV_TIER.md) |
| Engine runtime | Expert residency, VRAM elasticity, KV streaming, coordinator lifecycle | [expert_cache.cpp](file://src/core/expert_cache.cpp), [generate.cpp](file://src/program/generate.cpp), [kv_coordinator.cpp](file://src/core/kv_coordinator.cpp), [kv_tier_session.cpp](file://src/core/kv_tier_session.cpp) |
| Server and API | Elastic VRAM endpoint, status reporting, configuration wiring | [server.py](file://serve/server.py) |
| Optimization documentation | Prefetching, disjoint expert caches, batching, multi-GPU layer split, prompt-tail checkpoints | [KV_PREFETCH.md](file://docs/KV_PREFETCH.md), [DISJOINT_EXPERT_CACHE.md](file://docs/DISJOINT_EXPERT_CACHE.md), [BATCHING.md](file://docs/BATCHING.md), [MULTI_GPU.md](file://docs/MULTI_GPU.md), [PROMPT_CACHE_TAIL.md](file://docs/PROMPT_CACHE_TAIL.md) |
| Pre-fill planning | Flash-Next phase-specialized prefiller planner inputs and hot-expert planning | [PREFILLER.md](file://docs/PREFILLER.md) |

```mermaid
graph TB
    Client["Client"] --> Server["HTTP Server<br/>serve/server.py"]
    Server --> Engine["Model Engine<br/>src/program/generate.cpp"]
    Engine --> ExpertCache["Expert Cache<br/>src/core/expert_cache.cpp"]
    Engine --> KVTier["KV Tier Coordinator<br/>src/core/kv_coordinator.cpp"]
    KVTier --> L0["VRAM Hot Window"]
    KVTier --> L1["Pinned Host RAM"]
    KVTier --> L2["Fast NVMe Cold Tier"]
    ExpertCache --> RAM["Host RAM Experts"]
    ExpertCache --> CPU["CPU Fallback"]
```

**Diagram sources**
- [server.py](file://serve/server.py)
- [generate.cpp](file://src/program/generate.cpp)
- [expert_cache.cpp](file://src/core/expert_cache.cpp)
- [kv_coordinator.cpp](file://src/core/kv_coordinator.cpp)

**Section sources**
- [architecture.md:1-135](file://docs/architecture.md#L1-L135)
- [DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)

## Core Components
The memory system is composed of four interacting subsystems:

1. **Tiered KV cache**
   - L0 VRAM holds a bounded attention window.
   - L1 pinned host RAM holds a working set of KV blocks.
   - L2 local fast NVMe stores immutable groups with checksums.
   - L3 optional shared store is part of the same block-store abstraction.

2. **Expert cache**
   - Per-GPU resident expert slots backed by host RAM or mapped storage.
   - Adaptive eviction and promotion guided by profiles and heat.
   - Optional segmented VRAM arena for elasticity.

3. **Prefetch and streaming**
   - Streaming KV resolves blocks before attention runs.
   - Optional prefetch overlaps KV uploads with prefill computation.

4. **Concurrency and placement**
   - Batch slots share verify windows.
   - Layer-split multi-GPU pipelines tokens across cards.
   - Disjoint expert ownership avoids duplicate GPU expert slots.

Key operational properties:
- KV cold-tier groups are derived state protected by CRCs; filesystem-level durability depends on clean mounts and unmounts.
- Expert residency is dynamic; missing experts fall back to CPU unless resident in RAM or mapped.
- VRAM elasticity is opt-in and only affects the expert cache segment arena.

**Section sources**
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)
- [expert_cache.cpp:1-250](file://src/core/expert_cache.cpp#L1-L250)
- [kv_coordinator.cpp:1-250](file://src/core/kv_coordinator.cpp#L1-L250)

## Architecture Overview
Strata’s tiered memory architecture separates concerns between correctness, locality, and bandwidth:

```mermaid
flowchart TD
    Start(["Request Arrives"]) --> PromptPath["Prompt Path"]
    PromptPath --> KVResolve["KV Block Selection"]
    KVResolve --> L0Check{"Block in VRAM?"}
    L0Check -->|Yes| Attention["Attention Compute"]
    L0Check -->|No| L1Check{"Block in Pinned RAM?"}
    L1Check -->|Yes| StreamToVRAM["Stream Selected Blocks to VRAM"]
    L1Check -->|No| L2Read["Read Group from Fast NVMe"]
    L2Read --> ValidateCRC["Validate Group Checksum"]
    ValidateCRC --> LoadL1["Load into L1 Working Set"]
    LoadL1 --> StreamToVRAM
    StreamToVRAM --> Attention
    Attention --> AppendTail["Append KV Tail Block"]
    AppendTail --> PublishGroup["Publish Group when Complete"]
    PublishGroup --> Persist["Persist Immutable Group to L2"]
```

**Diagram sources**
- [kv_coordinator.cpp:1-250](file://src/core/kv_coordinator.cpp#L1-L250)
- [kv_tier_session.cpp:1-200](file://src/core/kv_tier_session.cpp#L1-L200)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)

The KV coordinator owns one session/stage/slot view, maintains L1 group slots, selects victims using CLOCK-like logic, pins the open tail, validates group payloads, and publishes completed groups. The file-based cold tier stores one fixed-layout file per QSA layer, grouped by immutable blocks.

**Section sources**
- [kv_coordinator.cpp:1-250](file://src/core/kv_coordinator.cpp#L1-L250)
- [kv_tier_session.cpp:1-200](file://src/core/kv_tier_session.cpp#L1-L200)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)

## Detailed Component Analysis

### VRAM → RAM → Optane/SSD Streaming and Memory Pressure
Under memory pressure, Strata keeps the smallest necessary KV window in VRAM and streams the rest from pinned host RAM. Long-context KV can then persist to a fast NVMe cold tier organized as immutable, checksummed groups.

Important behaviors:
- VRAM holds only the attention-accessible page slots; the authoritative KV lives in pinned host memory.
- The coordinator evicts least-recently-used unpinned L1 groups to make room.
- The open tail block remains pinned until the group is fully appended and published.
- A refused group due to checksum mismatch is treated as a performance event because the cold tier is derived state.
- Capacity is bounded both by the L1 group cache and by available device space.

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Reading : "select blocks"
    Reading --> InL1 : "resident in pinned RAM"
    Reading --> InL2 : "absent from L1"
    InL2 --> Loading : "read group from NVMe"
    Loading --> Validate : "compute checksum"
    Validate --> InL1 : "checksum OK"
    Validate --> Evict : "checksum mismatch"
    InL1 --> StreamToVRAM : "attention needs block"
    StreamToVRAM --> Computing : "run attention"
    Computing --> AppendTail : "write new KV block"
    AppendTail --> Published : "group complete"
    Published --> Idle
    Evict --> Idle
```

**Diagram sources**
- [kv_coordinator.cpp:1-250](file://src/core/kv_coordinator.cpp#L1-L250)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)

Operational guidance for the cold tier:
- Identify the NVMe device by model and serial rather than `/dev/nvmeN`.
- Mount read-write with `noatime` and dedicated per-consumer directories.
- Always sync before unmounting and check filesystem health after unclean shutdowns.
- Track both L1 cache pressure and device free space independently.

**Section sources**
- [kv_coordinator.cpp:1-250](file://src/core/kv_coordinator.cpp#L1-L250)
- [kv_tier_session.cpp:1-200](file://src/core/kv_tier_session.cpp#L1-L200)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)

### KV Cache Optimization: Prefetching, Eviction, and Persistence
KV optimization centers on three areas:

1. **Streaming and prefetching**
   - Streaming ensures only the attention’s active window stays resident in VRAM.
   - Prefetching starts the next attention layer’s upload on a separate stream while the current layer computes, overlapping I/O with compute.
   - The environment variable `STRATA_KV_PREFETCH=1` enables this overlap; it is off by default.

2. **Eviction policy**
   - L1 uses a CLOCK-style sweep over unpinned groups.
   - The open tail is pinned and cannot be evicted until its group is published.
   - Victim selection returns the oldest unpinned slot or a free slot if available.

3. **Persistence**
   - Groups are written atomically at the group boundary.
   - Validity bits and CRCs protect payload integrity.
   - The engine treats checksum failures as performance events rather than correctness errors because the cold tier is rebuildable from model and prompt state.

```mermaid
sequenceDiagram
    participant Prefill as "Prefill Stage"
    participant KV as "KV Coordinator"
    participant L1 as "Pinned RAM"
    participant L2 as "NVMe Cold Tier"
    participant GPU as "GPU Attention"

    Prefill->>KV: "Select next attention layer blocks"
    KV->>L1: "Check L1 residency"
    alt Block present
        L1-->>KV: "Block ready"
    else Block absent
        KV->>L2: "Asynchronous group read"
        L2-->>KV: "Checksummed group"
        KV->>L1: "Load into L1"
    end
    KV->>GPU: "Stream selected blocks to VRAM"
    GPU-->>KV: "Compute attention"
    Note over KV,GPU: "Optional prefetch begins next layer upload"
```

**Diagram sources**
- [KV_PREFETCH.md:1-57](file://docs/KV_PREFETCH.md#L1-L57)
- [kv_coordinator.cpp:1-250](file://src/core/kv_coordinator.cpp#L1-L250)
- [kv_tier_session.cpp:1-200](file://src/core/kv_tier_session.cpp#L1-L200)

**Section sources**
- [KV_PREFETCH.md:1-57](file://docs/KV_PREFETCH.md#L1-L57)
- [kv_coordinator.cpp:1-250](file://src/core/kv_coordinator.cpp#L1-L250)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)

### Expert Caching: Hot/Cold Separation and Disjoint Management
Experts are the dominant memory consumer in many quantized models. Strata separates:
- **Hot experts:** resident in each GPU’s expert cache.
- **Cold experts:** resident in host RAM or mapped storage and computed on the CPU path when missing.

Optimization levers include:
- Profile-guided initial ranking of expert pairs.
- Adaptive promotion and swap policies that balance resident experts, heat, and prior profile rank.
- Low-RAM modes that map experts from disk or keep a resident RAM copy for faster fallback.
- Disjoint expert management across helper and primary GPUs to avoid duplicate slots.

```mermaid
classDiagram
    class ExpertCache {
        +slots int64
        +ranked_pairs list
        +adaptive_promote(layer, expert) bool
        +evict_cold() void
        +segmented_vram_mib size_t
        +reserve_free_mib size_t
    }

    class HostPool {
        +mapped_experts string
        +resident_experts bytes
        +cpu_fallback(layer, expert) void
    }

    class HelperTier {
        +holds(layer, expert) bool
        +promote_candidates() list
    }

    ExpertCache --> HostPool : "falls back to"
    ExpertCache --> HelperTier : "avoids duplicates"
```

**Diagram sources**
- [expert_cache.cpp:1-250](file://src/core/expert_cache.cpp#L1-L250)
- [DISJOINT_EXPERT_CACHE.md:1-59](file://docs/DISJOINT_EXPERT_CACHE.md#L1-L59)
- [DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)

Disjoint expert cache behavior:
- The environment variable `STRATA_DISJOINT_ADAPT=1` prevents the adaptive primary cache from promoting experts already owned by the helper tier.
- Promotion candidates are checked against the helper’s own cache so later swaps remain consistent.
- Historical measurements reported meaningful throughput improvements and reduced generation time on two-GPU setups.

**Section sources**
- [expert_cache.cpp:1-250](file://src/core/expert_cache.cpp#L1-L250)
- [DISJOINT_EXPERT_CACHE.md:1-59](file://docs/DISJOINT_EXPERT_CACHE.md#L1-L59)
- [DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)

### Performance Tuning Parameters and Batching Strategies
Batching trades expert-cache capacity for concurrency:
- Each batch slot consumes session state and possibly pinned RAM for KV streaming.
- On small cards where most experts run on CPU, batching mainly reduces waiting time and can reduce per-request speed.
- On larger systems or layer splits, batching can increase total throughput by sharing dense weights, shared experts, heads, and routed experts across conversations.

Key parameters and effects:
- `parallel`, `--batch N`, or `--slots N`: number of concurrent decode slots.
- `--batch-groups G`: pipelines slots across layer-split stages.
- `--trim-stage-weights`: loads only each stage’s dense weights, freeing VRAM for expert caches.
- `--prefill N` and chunk boundaries: admissions and cooperative preemption occur at chunk boundaries.
- `--batch-mtp`: allows MTP draft verification per slot where supported.

```mermaid
flowchart TD
    Request["New Request"] --> SlotAvailable{"Free Batch Slot?"}
    SlotAvailable -->|Yes| Admit["Admit into Slot"]
    SlotAvailable -->|No| Queue["Wait in Server Queue"]
    Admit --> ChunkBoundary["Read Prompt Chunks"]
    ChunkBoundary --> DecodeWindow["Decode Verify Windows"]
    DecodeWindow --> SharedCompute["Share Dense Weights and Experts"]
    SharedCompute --> Finish["Return Tokens"]
    Finish --> ReleaseSlot["Release or Keep Slot as Conversation Cache"]
```

**Diagram sources**
- [BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)

Practical recommendations:
- Use batching when the expert cache still holds enough experts beside the slots.
- Prefer layer splitting when multiple GPUs can hold more experts collectively.
- Monitor `/metrics` and `GET /v1/status` for `live.slots`, `live.running`, and `concurrency.serving`.
- Keep exactness tests in mind: sampling and rounding differences can appear when batching changes expert grouping or PCIe fallback choices.

**Section sources**
- [BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)

### Concurrent Request Handling and Multi-GPU Placement
Strata supports single-GPU batching and multi-GPU layer splitting:
- Single GPU: requests wait in the server queue unless `parallel` is configured.
- Multi GPU: contiguous layer ranges are assigned to devices; tokens cross once per verify window through pinned RAM.
- Auto placement ranks candidate placements by expected expert-profile coverage and ties go to placements leaving the fullest card more room.

Additional considerations:
- The last stage runs the output head and draft layer.
- Each card keeps its own expert cache for its layers.
- Prompt chunks flow pipeline-style; later stages can read ahead while earlier stages process the next chunk.
- Optional prefill help lets an idle stage assist short prompts by computing streamed experts on the helper card’s MMQ path.

```mermaid
graph LR
    GPU0["GPU 0<br/>Layers 0..K-1"] --> GPU1["GPU 1<br/>Layers K..end"]
    GPU0 -->|"One token hand-off per window"| GPU1
    subgraph "Host RAM"
        Arena["Shared Expert Arena"]
        Buffers["Per-Stage Prompt Buffers"]
    end
    Arena --> GPU0
    Arena --> GPU1
    Buffers --> GPU0
    Buffers --> GPU1
```

**Diagram sources**
- [MULTI_GPU.md:1-277](file://docs/MULTI_GPU.md#L1-L277)

**Section sources**
- [MULTI_GPU.md:1-277](file://docs/MULTI_GPU.md#L1-L277)
- [BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)

### Profiling Tools, Bottleneck Identification, and Workload Patterns
Useful diagnostic signals include:

| Symptom | Likely Bottleneck | What to Inspect |
|---|---|---|
| High L1 misses and L2 reads | KV cold-tier pressure | KV tier counters, L1 group cache size, context length, KV format |
| Frequent checksum errors | Filesystem or dirty volume issues | SMART, filesystem health, mount options, unmount logs |
| Slow prefill but normal decode | KV upload serialization | `STRATA_KV_PREFETCH=1`, staging pool usage, long-context KV |
| Few experts in VRAM | Small card or excessive batch slots | Expert cache size, `--trim-stage-weights`, `parallel` count |
| Duplicate experts across GPUs | Helper and primary promotion conflict | `STRATA_DISJOINT_ADAPT=1` |
| VRAM contention with another program | Missing elasticity or wrong reserve | `POST /v1/vram`, `min_free_vram_mib` |
| Prompt latency spikes | Batch-slot admission or chunk-boundary preemption | Server queue metrics, chunk size, conversation parking |

Profiling guidance:
- Compare solo versus batched runs to separate compute saturation from scheduling overhead.
- Measure KV streaming and cold-tier access separately using KV tier counters.
- Use exactness flags when comparing outputs across configurations, especially around multi-token CPU kernels and PCIe fallback fractions.
- For Flash-Next MoE models, plan hot experts using trace-derived coverage rather than assuming all routed experts will fit.

**Section sources**
- [kv_tier_session.cpp:1-200](file://src/core/kv_tier_session.cpp#L1-L200)
- [KV_PREFETCH.md:1-57](file://docs/KV_PREFETCH.md#L1-L57)
- [DISJOINT_EXPERT_CACHE.md:1-59](file://docs/DISJOINT_EXPERT_CACHE.md#L1-L59)
- [BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)
- [PREFILLER.md:1-200](file://docs/PREFILLER.md#L1-L200)

### Memory Elasticity and Monitoring
VRAM elasticity is implemented as a segmented expert-cache arena using NVIDIA virtual memory management:
- Enabled through `--vram-elastic` and config field `vram_elastic`.
- Segment size defaults to 512 MiB and must be at least 64 MiB.
- Only the expert cache moves; dense weights, KV, MTP head, CUDA context, and prompt buffers stay resident.
- The HTTP endpoint `POST /v1/vram` shrinks or grows the cache to leave a requested amount of free VRAM.

API contract highlights:
- `reserve_mib = null` restores the reserve used at engine start.
- `reserve_mib = 0` intentionally leaves no extra VRAM free.
- Partial success can return 200; clients should compare `vram_free_mib` with `reserve_mib`.
- Busy or invalid states return 400 or 409; server failure or timeout returns 503.
- After a resize failure, unload and reload the model to restore trust in the cache table.

Monitoring:
- `GET /v1/status` includes a `vram` object with the last figures and an `elastic` flag.
- Production automation should record the requested reserve and validate the response status plus VRAM headroom.
- The engine disables elasticity automatically when not running as a serve engine, with layer split helpers, below minimum segment size, or on HIP.

```mermaid
sequenceDiagram
    participant Operator as "Operator"
    participant Server as "HTTP Server"
    participant Engine as "Engine"
    participant VMM as "CUDA Virtual Memory"

    Operator->>Server: "POST /v1/vram {reserve_mib}"
    Server->>Engine: "Apply reserve"
    Engine->>VMM: "Unmap or map expert segments"
    VMM-->>Engine: "Result"
    Engine-->>Server: "Status and VRAM metrics"
    Server-->>Operator: "JSON response"
```

**Diagram sources**
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [server.py](file://serve/server.py)
- [generate.cpp](file://src/program/generate.cpp)
- [expert_cache.cpp:1-250](file://src/core/expert_cache.cpp#L1-L250)

**Section sources**
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [expert_cache.cpp:1-250](file://src/core/expert_cache.cpp#L1-L250)
- [generate.cpp](file://src/program/generate.cpp)
- [server.py](file://serve/server.py)

## Dependency Analysis
The memory-performance subsystem has clear ownership boundaries:

```mermaid
graph TB
    Server["serve/server.py"] --> Generate["src/program/generate.cpp"]
    Generate --> ExpertCache["src/core/expert_cache.cpp"]
    Generate --> KVTierSession["src/core/kv_tier_session.cpp"]
    KVTierSession --> KVCoordinator["src/core/kv_coordinator.cpp"]
    KVCoordinator --> KVStores["KV Block Stores"]
    ExpertCache --> Profiles["Expert Profiles"]
    ExpertCache --> VMM["CUDA Virtual Memory"]
```

Coupling observations:
- The server exposes elastic VRAM control but delegates resizing to the engine.
- The KV tier session creates one coordinator per layer with a corresponding file-backed store.
- The coordinator implements L1 eviction and persistence semantics without duplicating VRAM page resolution.
- Expert elasticity depends on driver virtual memory support and is disabled on unsupported backends.

Potential circular dependencies are avoided by separating:
- Session-scoped KV state (`kv_tier_session`).
- Coordinator-scoped L1 and store interactions (`kv_coordinator`).
- Device-scoped expert residency (`expert_cache`).
- Process-scoped HTTP endpoints (`server.py`).

**Diagram sources**
- [server.py](file://serve/server.py)
- [generate.cpp](file://src/program/generate.cpp)
- [expert_cache.cpp:1-250](file://src/core/expert_cache.cpp#L1-L250)
- [kv_tier_session.cpp:1-200](file://src/core/kv_tier_session.cpp#L1-L200)
- [kv_coordinator.cpp:1-250](file://src/core/kv_coordinator.cpp#L1-L250)

**Section sources**
- [kv_tier_session.cpp:1-200](file://src/core/kv_tier_session.cpp#L1-L200)
- [kv_coordinator.cpp:1-250](file://src/core/kv_coordinator.cpp#L1-L250)
- [expert_cache.cpp:1-250](file://src/core/expert_cache.cpp#L1-L250)

## Performance Considerations
Recommended tuning strategy:

1. **Start with correct defaults**
   - Preserve byte-identical upstream defaults until evidence justifies changes.
   - Let setup choose low-RAM mode or resident experts based on available RAM and GPU capacity.

2. **Tune KV streaming first**
   - Enable KV streaming for long contexts to keep VRAM focused on the attention window.
   - Choose KV format based on quality and capacity trade-offs: INT8, Q4_0, or hybrid K8V4.

3. **Enable cold-tier KV carefully**
   - Ensure the NVMe device is correctly identified and mounted.
   - Size L1 groups and monitor L1 misses versus L2 reads.
   - Treat checksum errors as performance diagnostics, not silent corruption.

4. **Optimize expert residency**
   - Use profile-guided expert ranking.
   - Enable disjoint expert promotion on helper-primary GPU pairs.
   - Trim stage weights on layer splits to increase per-card expert capacity.

5. **Choose batching conservatively**
   - On small GPUs, prefer lower parallelism to keep experts in VRAM.
   - Use batching primarily to reduce waiting time when experts are mostly CPU-backed.
   - Validate exactness with controlled settings when comparing batch versus solo runs.

6. **Reserve VRAM for coexisting applications**
   - Configure `min_free_vram_mib` for model loading.
   - Use `POST /v1/vram` to shrink and grow the expert cache around external workloads.

7. **Profile systematically**
   - Separate prefill latency, KV streaming, expert fetches, and decode compute.
   - Use KV tier counters, server metrics, and model-specific benchmarks.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common problems and resolutions:

| Problem | Diagnosis | Resolution |
|---|---|---|
| KV cold-tier writes fail | Full device or dirty filesystem | Check device free space and filesystem health; ensure clean unmounts |
| KV reads return stale or corrupt data | Dirty exFAT volume or directory corruption | Run filesystem survey, repair only as operator action, and rerun measurements |
| Prefill stalls waiting for KV | Serial KV uploads on compute stream | Enable `STRATA_KV_PREFETCH=1` and verify staging pool usage |
| Expert cache too small | Too many batch slots or small GPU | Reduce `parallel`, enable `--trim-stage-weights`, or use layer split |
| Duplicate experts across GPUs | Helper and primary promotion overlap | Enable `STRATA_DISJOINT_ADAPT=1` |
| Another application needs VRAM | No elasticity or insufficient reserve | Use `POST /v1/vram` and tune `min_free_vram_mib` |
| Batch output drifts | Different expert grouping or PCIe fallback fraction | Use exactness flags and controlled comparison settings |
| Prompt latency increases under load | Cooperative preemption at chunk boundaries | Tune chunk size, batch decoding share, and conversation parking |

Key operational checks:
- For the cold tier: identify the device by serial, verify SMART health, confirm `noatime`, and check filesystem cleanliness.
- For VRAM elasticity: verify the response status, compare `vram_free_mib` with `reserve_mib`, and reload the model after resize failures.
- For KV correctness: monitor L1 hits, L1 misses, L2 reads, checksum errors, readiness waits, and graph-phase violations.

**Section sources**
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [kv_tier_session.cpp:1-200](file://src/core/kv_tier_session.cpp#L1-L200)
- [BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)

## Conclusion
Strata’s memory system is designed around tight locality and explicit tier boundaries:
- VRAM holds the minimal KV window required by attention.
- Pinned host RAM hosts the working set.
- Fast NVMe persists immutable, checksummed KV groups.
- Expert residency is adaptive, profile-driven, and optionally elastic.
- Prefetching, batching, and layer splitting overlap compute with I/O and share resources safely.

For production deployments, prioritize correctness and observability:
- Validate filesystem and device health for the cold tier.
- Monitor KV tier counters and server metrics.
- Tune batching and expert placement for the actual workload pattern.
- Use VRAM elasticity deliberately and verify responses programmatically.
- Keep exactness controls when comparing configurations that change expert grouping, PCIe fallback, or speculative decoding behavior.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Key Configuration and Environment Variables
| Setting | Purpose | Notes |
|---|---|---|
| `STRATA_KV_PREFETCH=1` | Overlap KV uploads with prefill computation | Off by default |
| `STRATA_DISJOINT_ADAPT=1` | Avoid duplicate expert promotion across helper and primary GPUs | Off by default |
| `--vram-elastic` | Enable segmented expert-cache VRAM elasticity | NVIDIA serve engine only |
| `vram_elastic` | Config equivalent of `--vram-elastic` | Requires `vram_segment_mib ≥ 64` |
| `min_free_vram_mib` | Reserve VRAM during model load | Controls load-time wait behavior |
| `parallel` or `--batch` | Number of concurrent batch slots | Trade expert-cache capacity for concurrency |
| `--batch-groups` | Pipeline batch slots across layer-split stages | Defaults vary by setup |
| `--prefill` | Prompt chunk size | Controls admission and preemption boundaries |
| `--prompt-cache-tail` | Save an extra checkpoint near prompt tail | Reduces branch reread gaps |

**Section sources**
- [KV_PREFETCH.md:1-57](file://docs/KV_PREFETCH.md#L1-L57)
- [DISJOINT_EXPERT_CACHE.md:1-59](file://docs/DISJOINT_EXPERT_CACHE.md#L1-L59)
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)
- [PROMPT_CACHE_TAIL.md:1-33](file://docs/PROMPT_CACHE_TAIL.md#L1-L33)