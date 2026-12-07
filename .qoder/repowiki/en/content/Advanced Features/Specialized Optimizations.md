# Specialized Optimizations

<cite>
**Referenced Files in This Document**   
- [STRIX_HALO.md](file://docs/STRIX_HALO.md)
- [VRAM_ELASTIC.md](file://docs/VRAM_ELASTIC.md)
- [KV_DISAGGREGATION.md](file://docs/KV_DISAGGREGATION.md)
- [OPTANE_KV_TIER.md](file://docs/OPTANE_KV_TIER.md)
- [MULTI_GPU.md](file://docs/MULTI_GPU.md)
- [DETAILS.md](file://docs/DETAILS.md)
- [arch_defaults.cpp](file://src/core/arch_defaults.cpp)
- [expert_cache.cpp](file://src/core/expert_cache.cpp)
- [kv_coordinator.cpp](file://src/core/kv_coordinator.cpp)
- [server.py](file://serve/server.py)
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
This document explains Strata’s specialized optimizations and advanced deployment features for heterogeneous, large-scale inference:

- **Strix Halo-specific optimizations**: hardware-aware defaults, unified memory behavior, AMD matrix-core prompt kernels, and environment-controlled fast paths.
- **VRAM elastic scaling**: NVIDIA-only segmented expert cache that reserves VRAM for other processes and grows back when space is available.
- **KV disaggregation patterns**: a target multi-tier KV architecture with hot VRAM, bounded pinned host RAM, and cold local or shared storage.
- **Tiered storage operations**: practical guidance for operating the fast NVMe KV tier on the B550 P4800X device.
- **Dynamic identity routing and heterogeneous deployments**: layer-split multi-GPU execution, per-card expert ownership, and optional prefill assistance across cards.
- **Migration strategies and compatibility**: moving between optimization modes, preserving numerical parity where required, and handling differences across GPU generations and driver capabilities.

## Project Structure
The specialized features are implemented across documentation, engine code, and the serving layer:

```mermaid
graph TB
    Docs["Documentation<br/>STRIX_HALO.md<br/>VRAM_ELASTIC.md<br/>KV_DISAGGREGATION.md<br/>OPTANE_KV_TIER.md<br/>MULTI_GPU.md<br/>DETAILS.md"]
    ArchDefaults["Arch Defaults<br/>src/core/arch_defaults.cpp"]
    ExpertCache["Expert Cache<br/>src/core/expert_cache.cpp"]
    KVTier["KV Tier Coordinator<br/>src/core/kv_coordinator.cpp"]
    Server["HTTP Server API<br/>serve/server.py"]

    Docs --> ArchDefaults
    Docs --> ExpertCache
    Docs --> KVTier
    Docs --> Server
    ArchDefaults --> ExpertCache
    ExpertCache --> Server
    KVTier --> Server
```

**Diagram sources**
- [STRIX_HALO.md:1-174](file://docs/STRIX_HALO.md#L1-L174)
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)
- [MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)
- [DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)
- [arch_defaults.cpp:1-85](file://src/core/arch_defaults.cpp#L1-L85)
- [expert_cache.cpp:1-260](file://src/core/expert_cache.cpp#L1-L260)
- [kv_coordinator.cpp:1-300](file://src/core/kv_coordinator.cpp#L1-L300)
- [server.py:1-300](file://serve/server.py#L1-L300)

**Section sources**
- [STRIX_HALO.md:1-174](file://docs/STRIX_HALO.md#L1-L174)
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)
- [MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)
- [DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)

## Core Components
Strata’s advanced features split into four main responsibilities:

| Component | Responsibility | Key Behavior |
|---|---|---|
| Architecture defaults | Select hardware-specific switches at startup | gfx1151 and gfx12 default paths; user environment variables override them |
| Expert cache | Allocate, track, and migrate experts between CPU, RAM, and VRAM | Supports single allocation, segmented VMM-backed allocation, and layered residency |
| KV coordinator | Manage multi-tier KV placement and lifecycle | Owns L1 admission, L2/L3 stores, group validation, and epoch safety |
| HTTP server | Expose control APIs and orchestrate engine state | VRAM reserve endpoint, model loading, status reporting, and request routing |

These components interact through documented contracts rather than direct coupling: the server controls the engine lifecycle, the engine owns memory and compute paths, and the KV subsystem exposes a block-store abstraction for cold tiers.

**Section sources**
- [arch_defaults.cpp:1-85](file://src/core/arch_defaults.cpp#L1-L85)
- [expert_cache.cpp:1-260](file://src/core/expert_cache.cpp#L1-L260)
- [kv_coordinator.cpp:1-300](file://src/core/kv_coordinator.cpp#L1-L300)
- [server.py:1-300](file://serve/server.py#L1-L300)

## Architecture Overview
At runtime, specialized optimizations form a layered system:

```mermaid
flowchart TD
    Client["Client Request"] --> ServerAPI["HTTP Server API<br/>serve/server.py"]
    ServerAPI --> Engine["Strata Engine"]
    Engine --> ArchDefaults["Hardware Defaults<br/>gfx1151 / gfx12"]
    Engine --> ExpertCache["Expert Cache<br/>segmented or unified"]
    Engine --> KVSystem["KV System"]
    KVSystem --> L0["L0 VRAM Hot Window"]
    KVSystem --> L1["L1 Pinned Host Cache"]
    KVSystem --> L2["L2 Local Fast NVMe"]
    KVSystem --> L3["L3 Shared Store"]
    ExpertCache --> VRAMElastic["VRAM Elastic Scaling"]
    ArchDefaults --> StrixOptimizations["Strix Halo Optimizations"]
```

**Diagram sources**
- [server.py:1-300](file://serve/server.py#L1-L300)
- [arch_defaults.cpp:1-85](file://src/core/arch_defaults.cpp#L1-L85)
- [expert_cache.cpp:1-260](file://src/core/expert_cache.cpp#L1-L260)
- [kv_coordinator.cpp:1-300](file://src/core/kv_coordinator.cpp#L1-L300)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)

## Detailed Component Analysis

### Strix Halo Hardware-Specific Optimizations
Strix Halo (Ryzen AI Max, gfx1151) uses the same HIP backend as other Radeon devices but applies specialized defaults because it has a unified memory pool shared by CPU and GPU. The engine detects the architecture and sets environment switches unless the user explicitly disables them with `STRATA_GFX1151_DEFAULTS=0`.

Key behaviors include:

- Unified memory detection adjusts free VRAM reporting by reading OS-available memory rather than only `MemFree`, with a configurable headroom via `STRATA_UMA_HEADROOM_GIB`.
- Prompt attention, block scorer, prompt GEMMs, and prompt experts can use WMMA kernels for supported gfx11 architectures.
- hipBLASLt tuning tables accelerate dense prompt shapes.
- Default switches improve prompt recurrence, hyper-connection projections, packed decode layouts, grouped decode experts, and shared-expert streaming.
- Faster path switches that change rounding are opt-in and gated by KL checks against the default path.

```mermaid
flowchart TD
    Start["Engine Startup"] --> DetectArch["Detect GCN Architecture"]
    DetectArch --> IsGfx1151{"gfx1151?"}
    IsGfx1151 -->|Yes| ApplyDefaults["Apply gfx1151 defaults<br/>unless STRATA_GFX1151_DEFAULTS=0"]
    IsGfx1151 -->|No| IsGfx12{"gfx12 RDNA4?"}
    IsGfx12 -->|Yes| ApplyGfx12["Apply gfx12 defaults<br/>limited to prompt half"]
    IsGfx12 -->|No| SkipDefaults["Use generic defaults"]
    ApplyDefaults --> UMAHeadroom["Adjust unified memory headroom"]
    ApplyGfx12 --> UMAHeadroom
    UMAHeadroom --> Ready["Run with optimized switches"]
```

**Diagram sources**
- [STRIX_HALO.md:1-174](file://docs/STRIX_HALO.md#L1-L174)
- [arch_defaults.cpp:1-85](file://src/core/arch_defaults.cpp#L1-L85)
- [expert_cache.cpp:1-260](file://src/core/expert_cache.cpp#L1-L260)

#### Migration Guidance for Optimization Modes
- Keep output byte-identical when running A/B tests by disabling non-default fast paths or by using explicit flags such as `STRATA_PF_FUSED=0`.
- Use KL-based validation before enabling faster but numerically different paths.
- For long prompts, enable longer-context switches cautiously and compare token outputs across configurations.
- When moving from a discrete NVIDIA card to a unified-memory APU, expect prompt reads and expert streaming behavior to differ because the entire expert set may reside in shared memory.

**Section sources**
- [STRIX_HALO.md:1-174](file://docs/STRIX_HALO.md#L1-L174)
- [arch_defaults.cpp:1-85](file://src/core/arch_defaults.cpp#L1-L85)

### VRAM Elastic Scaling
VRAM elastic scaling lets an operator reserve VRAM for another process by unmapping the tail segments of the expert cache. It is exposed as `POST /v1/vram` and backed by CUDA virtual memory management.

Operational contract:

| Aspect | Behavior |
|---|---|
| Activation | `--vram-elastic` plus segment size `vram_segment_mib`; default 512 MiB, minimum 64 MiB |
| Target platform | NVIDIA only; disabled on HIP, helper caches on other GPUs, layer splits, low-RAM mode, and peer-device paths |
| Shrink request | Unmaps trailing segments until the requested reserve is free, subject to a floor of 128 slots plus prompt-path buffers |
| Grow request | Maps additional segments while VRAM is available |
| Partial success | Returns 200 even if the exact reserve was not reached; operators must compare `vram_free_mib` with the requested reserve |
| Failure recovery | On internal resize failures, unload and reload the model to restore trust in the cache table |

```mermaid
sequenceDiagram
    participant Operator as "Operator"
    participant Server as "HTTP Server"
    participant Engine as "Strata Engine"
    participant Cache as "Expert Cache"

    Operator->>Server: POST /v1/vram {reserve_mib}
    Server->>Server: Validate origin, content type, payload
    Server->>Engine: VRAM command
    Engine->>Cache: shrink(keep_bytes)
    Cache-->>Engine: status + live slot count
    Engine-->>Server: reserve result
    Server-->>Operator: 200 with vram_free_mib

    Note over Operator,Server: If reserve cannot be met, check vram_free_mib and logs
```

**Diagram sources**
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [expert_cache.cpp:260-652](file://src/core/expert_cache.cpp#L260-L652)
- [server.py:1-300](file://serve/server.py#L1-L300)

#### Capacity Planning for Elastic Scaling
- Reserve enough VRAM so the remaining space fits the model’s dense weights, KV cache, MTP head, CUDA context, prompt buffers, and expert cache floor.
- Treat `vram_free_mib` as a snapshot taken after the call; concurrent allocations by other programs will not appear in it.
- Plan growth requests around expected workload phases: shrink during batch workloads, grow back when the inference node should reclaim expert cache capacity.

**Section sources**
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [expert_cache.cpp:260-652](file://src/core/expert_cache.cpp#L260-L652)

### KV Disaggregation Patterns
The KV disaggregation design targets extremely long agentic sessions with a hot KV window in VRAM, a bounded working set in pinned host RAM, and cold storage on fast local NVMe or a shared store.

Layer model:

| Tier | Role | Notes |
|---|---|---|
| L0 VRAM hot | Existing CLOCK-resident page slots | Does not duplicate the VRAM page table |
| L1 pinned host cache | Bounded working set | Group granularity, pin counts, sequence numbers, and graph-safe addresses |
| L2 local fast NVMe | Immutable fixed-size groups | Format-dependent group sizes |
| L3 shared store | Optional Mooncake-compatible transport | Quota-bounded, asynchronous, replicated, remote |

```mermaid
classDiagram
    class KvTierCoordinator {
        +scope
        +options
        +store
        +layer
        +epoch
        +find_group(layer, group) int
        +victim_slot(error) int
        +touch(slot) void
        +rewind(error) bool
        +reset(error) bool
        +append(layer, block, error) bool
        +write_block(layer, block, data, bytes, error) bool
        +read_block(layer, block, dst, bytes, error) bool
    }

    class KvBlockStore {
        <<interface>>
        +contains(key) bool
        +get(request, error) bool
        +put(request, error) bool
        +invalidate(key, error) bool
    }

    class KvMemoryStore {
        +reads
        +writes
        +contains(key) bool
        +get(request, error) bool
        +put(request, error) bool
        +invalidate(key, error) bool
    }

    KvTierCoordinator --> KvBlockStore : "uses"
    KvMemoryStore ..|> KvBlockStore : "implements"
```

**Diagram sources**
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [kv_coordinator.cpp:1-300](file://src/core/kv_coordinator.cpp#L1-L300)

#### Block Identity and Safety
A logical key identifies one immutable KV group:

| Field | Meaning |
|---|---|
| session_id | Session identity |
| geometry_id | KV geometry |
| format_id | KV numeric format |
| layer_ordinal | Layer index |
| group_index | Position within the KV stream |
| epoch | Rewind/reset generation |

Safety guarantees include:

- Groups are written atomically and validated by checksum.
- A refused group is treated as a performance event, not a wrong answer, because the tier is derived state.
- Epoch changes prevent old bytes from being reinterpreted after rewind or reset.
- The open tail block remains pinned until its final cell is appended.

**Section sources**
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [kv_coordinator.cpp:1-300](file://src/core/kv_coordinator.cpp#L1-L300)

### Tiered Storage Operations for the Fast NVMe KV Tier
The B550 fast NVMe KV tier runs on an HPE P4800X 750 GB NVMe Gen3 write-intensive TLC SSD. Although operationally called “Optane” in older repository text, this document treats it as a high-endurance TLC SSD with real DWPD limits.

Important operational rules:

- Identify the device by model and serial, not by `/dev/nvmeN`.
- Mount with `noatime` and dedicated subdirectories per consumer.
- Always unmount cleanly after `sync`; exFAT has no journal and dirty unmounts can corrupt directory structure.
- Check SMART health and filesystem cleanliness before trusting measurements.
- Track both coordinator L1 group cache capacity and device free space independently.

```mermaid
flowchart TD
    Identify["Identify device by model and serial"] --> Mount["Mount with noatime and dedicated directory"]
    Mount --> HealthCheck["Check SMART and filesystem health"]
    HealthCheck --> Workload["Run KV tier workload"]
    Workload --> Monitor["Monitor endurance, temperature, errors, free space"]
    Monitor --> CleanUnmount["sync then umount"]
    CleanUnmount --> Verify["Verify mount is gone and no new exFAT warnings"]
```

**Diagram sources**
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)

**Section sources**
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)

### Dynamic Identity Routing for Heterogeneous Hardware
Strata supports heterogeneous setups through layer-split multi-GPU execution. One model is partitioned across several NVIDIA cards so each card owns a contiguous range of layers and its own expert cache.

Key characteristics:

- Pipeline-style hand-off once per verify window, not tensor parallelism.
- No NVLink or peer-to-peer access is required.
- Each card loads only its own layers’ dense weights when explicitly configured.
- The last card also runs the output head and draft layer.
- Optional prefill help lets an idle card assist short prompts by computing streamed expert rows over mapped host memory.

```mermaid
flowchart LR
    Card0["GPU 0<br/>Layers 0..K-1"] --> Handoff["Pinned RAM handoff"]
    Handoff --> Card1["GPU 1<br/>Layers K..end"]
    Card1 --> Head["Output head and draft layer"]
```

**Diagram sources**
- [MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)

#### Compatibility Across Generations
- Recommended baseline is RTX 20 series or newer (compute capability 7.5+).
- Older Pascal/Volta cards can be admitted manually through experimental CUDA 12 paths.
- Mixed NVIDIA and AMD cards are not supported for layer splitting; AMD cards share a model among themselves through the HIP backend.
- Auto placement prefers newer generations first, and the last stage runs the head, draft layer, and verify.

**Section sources**
- [MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)

## Dependency Analysis
The advanced features depend on each other in controlled ways:

```mermaid
graph TB
    Runtime["Runtime and Driver"] --> CUDA["CUDA Virtual Memory Management"]
    Runtime --> ROCm["ROCm / HIP Backend"]
    Runtime --> PCIe["PCIe / Host Memory"]

    CUDA --> VRAMElastic["VRAM Elastic Scaling"]
    ROCm --> StrixHalo["Strix Halo Defaults"]
    PCIe --> MultiGPU["Layer Split Multi-GPU"]

    StrixHalo --> ArchDefaults["Architecture Defaults"]
    VRAMElastic --> ExpertCache["Segmented Expert Cache"]
    MultiGPU --> ExpertCache
    KVDisagg["KV Disaggregation"] --> KVTier["KV Coordinator"]
    KVTier --> Stores["Local / Shared KV Stores"]
```

**Diagram sources**
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [STRIX_HALO.md:1-174](file://docs/STRIX_HALO.md#L1-L174)
- [MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [arch_defaults.cpp:1-85](file://src/core/arch_defaults.cpp#L1-L85)
- [expert_cache.cpp:1-260](file://src/core/expert_cache.cpp#L1-L260)
- [kv_coordinator.cpp:1-300](file://src/core/kv_coordinator.cpp#L1-L300)

**Section sources**
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [STRIX_HALO.md:1-174](file://docs/STRIX_HALO.md#L1-L174)
- [MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)

## Performance Considerations
Recommended tuning areas:

| Area | Guidance |
|---|---|
| Strix Halo prompt processing | Use tuned hipBLASLt tables and enable measured defaults; keep shorter prompts on the default path when round-trip fidelity matters |
| Unified memory headroom | Tune `STRATA_UMA_HEADROOM_GIB` when the integrated GPU competes with the rest of the system |
| VRAM elasticity | Size `vram_segment_mib` so shrink/grow boundaries align with workload phases; avoid frequent oscillation |
| KV tier capacity | Size L1 groups and device partitions according to KV format; FP16, INT8, Q4_0, and K8V4 have different group sizes |
| Multi-GPU layout | Prefer the fastest card as the last stage; avoid adding much slower third cards unless they hold needed experts |
| Draft vocabulary | Choose a draft vocabulary subset appropriate for language mix and available VRAM |
| Speculative decoding | Enable coupled drafts and Gumbel-max sampling only after validating acceptance rates and output stability |

General profiling advice:

- Measure prompt tokens per second and output tokens per second separately.
- Compare warm and cold expert cache states.
- Distinguish between resident experts, mapped experts, and CPU-computed experts.
- Track KV streaming and cold KV reads as separate performance events.
- Run multiple interleaved pairs to reduce noise when sharing a machine.

**Section sources**
- [STRIX_HALO.md:1-174](file://docs/STRIX_HALO.md#L1-L174)
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)
- [MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)
- [DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)

## Troubleshooting Guide

### Strix Halo Build and Runtime Issues
- If prompt GEMMs fall back to plain hipBLAS, ensure the hipBLASLt tuning table is present and matches the architecture and library version.
- If unified memory reports too little free VRAM, adjust `STRATA_UMA_HEADROOM_GIB`.
- If a fast path changes answers unexpectedly, disable it with the corresponding switch or run without the fast configuration.

**Section sources**
- [STRIX_HALO.md:1-174](file://docs/STRIX_HALO.md#L1-L174)

### VRAM Elastic Scaling Errors
| Symptom | Likely Cause | Action |
|---|---|---|
| `--vram-elastic is off` | Not a serve engine, layer split, helper caches, small segment, or HIP | Disable elastic mode or move to a supported NVIDIA serve configuration |
| Missing virtual memory management | Driver or GPU does not expose VMM | Fall back to standard expert cache allocation |
| 400 from engine during resize | Batch slots decoding, outstanding prompt loan, or device error | Wait for completion or restart the affected phase |
| Partial reserve after shrink | Segment granularity leaves a shortfall | Compare `vram_free_mib` with requested reserve |
| Internal resize failure | Driver refused release or refilled slot failed | Unload and reload the model |

**Section sources**
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [expert_cache.cpp:260-652](file://src/core/expert_cache.cpp#L260-L652)

### KV Tier Health Problems
| Symptom | Likely Cause | Action |
|---|---|---|
| Dirty exFAT flag | Unclean unmount or killed process | Stop writes, sync, unmount, and run read-only filesystem check |
| Cold KV read becomes slow | L1 cache miss or disk pressure | Increase L1 group cache or monitor device free space |
| Checksum failure | Corrupt group payload | Treat as performance event; investigate device health |
| Directory missing | Filesystem corruption rather than payload corruption | Investigate mount integrity and SMART health |

**Section sources**
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)

### Multi-GPU Misconfiguration
| Symptom | Likely Cause | Action |
|---|---|---|
| Slow prompt on split | Cards ordered incorrectly or too many slow cards | Put the fastest card last; remove much slower cards |
| Experts not fitting | Dense weights duplicated across cards | Use explicit split points and `STRATA_STAGE_TRIM=1` where appropriate |
| Short prompts slowed | Per-card prompt buffer loans | Review split buffer settings and optional prefill help |
| Output differs slightly | Different expert residency or MMQ grouping | Use deterministic flags for reproducibility when needed |

**Section sources**
- [MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)

## Conclusion
Strata’s specialized optimizations are designed for heterogeneous hardware and long-running, memory-constrained workloads:

- Strix Halo defaults optimize AMD unified-memory and matrix-core behavior while keeping numerical safety explicit.
- VRAM elastic scaling provides operational control over VRAM reservation on NVIDIA systems.
- KV disaggregation separates hot, warm, and cold KV data behind a clear block-store contract.
- Tiered storage operations emphasize durability, device identification, and endurance budgeting.
- Layer-split multi-GPU execution enables dynamic identity routing across heterogeneous cards.

For production deployments, validate every fast path, measure both prompt and output throughput, plan capacity per tier, and migrate between optimization modes with parity checks rather than assuming identical rounding.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Configuration Quick Reference

| Feature | Primary Controls | Platform Notes |
|---|---|---|
| Strix Halo defaults | `STRATA_GFX1151_DEFAULTS`, `STRATA_HIPBLASLT_TUNING` | AMD HIP, gfx1151 |
| RDNA4 defaults | `STRATA_GFX12_DEFAULTS` | AMD HIP, gfx12 |
| Unified memory headroom | `STRATA_UMA_HEADROOM_GIB` | Integrated GPU Linux |
| VRAM elasticity | `--vram-elastic`, `vram_segment_mib`, `POST /v1/vram` | NVIDIA only |
| KV tier L1 cache | `--kv-tier-l1` | Depends on KV format |
| Multi-GPU split | `--gpus`, `--layer-split auto`, `STRATA_STAGE_TRIM=1` | NVIDIA recommended; AMD supports its own model sharing |
| Reproducible IQ output | `STRATA_IQ_MT_MIN=1`, draft vocab controls | May trade speed for parity |

**Section sources**
- [STRIX_HALO.md:1-174](file://docs/STRIX_HALO.md#L1-L174)
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)
- [MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)
- [DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)