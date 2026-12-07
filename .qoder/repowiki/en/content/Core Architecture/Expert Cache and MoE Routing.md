# Expert Cache and MoE Routing

<cite>
**Referenced Files in This Document**   
- [DISJOINT_EXPERT_CACHE.md](file://docs/DISJOINT_EXPERT_CACHE.md)
- [architecture.md](file://docs/architecture.md)
- [expert_cache.hpp](file://include/strata/core/expert_cache.hpp)
- [expert_cache.cpp](file://src/core/expert_cache.cpp)
- [remote_experts.hpp](file://include/strata/core/remote_experts.hpp)
- [remote_experts.cpp](file://src/core/remote_experts.cpp)
- [peer_experts.cpp](file://src/core/peer_experts.cpp)
- [expert_source.hpp](file://include/strata/core/expert_source.hpp)
- [expert_source.cpp](file://src/core/expert_source.cpp)
- [generate.cpp](file://src/program/generate.cpp)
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

## Introduction
This document explains Strata’s expert cache and Mixture-of-Experts routing for large routed models, including the 24,576-expert configuration referenced by the codebase. The system separates experts into fast-access tiers (VRAM-resident caches on one or more GPUs) and a slower storage tier (host RAM / file-backed source). Experts are selected per token by the model’s router; those not resident in VRAM are streamed from the storage tier while still participating in grouped compute where possible.

Key design goals:
- Keep hot experts in VRAM to avoid repeated CPU reads.
- Preserve correctness through strict residency mapping and slot verification.
- Support multiple GPU tiers (primary, helper, peer) without duplicating experts unnecessarily.
- Allow smaller systems to tune memory budgets through resident-RAM complement plans and elastic VRAM segments.
- Connect expert loading with session scheduling so data flows from storage to compute units with minimal blocking.

**Section sources**
- [architecture.md:1-135](file://docs/architecture.md#L1-L135)

## Project Structure
The expert cache and routing logic lives primarily under `include/strata/core` and `src/core`, with supporting planning and execution in `include/strata/prefill`, `src/prefill`, and the program entry points.

```mermaid
graph TB
    Session["Session Layer<br/>Scheduling & Token Path"] --> Dispatch["ExpertDispatch<br/>(expert_source.hpp)"]
    Dispatch --> PrimaryCache["Primary ExpertCache<br/>(VRAM tier)"]
    Dispatch --> SecondaryCache["PeerExperts<br/>(second GPU tier)"]
    Dispatch --> HelperCache["RemoteExperts<br/>(helper GPU tier)"]
    Dispatch --> Storage["FileExpertSource<br/>(storage tier)"]
    HelperCache --> HelperPrefill["RemotePrefillSource<br/>(prompt-path helper hit)"]
    Storage -->|blob / copy_blob| Compute["Grouped Expert Kernels"]
    PrimaryCache --> Compute
    SecondaryCache --> Compute
    HelperCache --> Compute
```

**Diagram sources**
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)
- [peer_experts.cpp:1-200](file://src/core/peer_experts.cpp#L1-L200)

**Section sources**
- [expert_source.hpp:1-200](file://include/strata/core/expert_source.hpp#L1-L200)
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)
- [peer_experts.cpp:1-200](file://src/core/peer_experts.cpp#L1-L200)

## Core Components
- **ExpertCache**: VRAM-resident expert slots, residency table `(layer, expert) -> slot`, admission policy, segmented VRAM elasticity, and byte-for-byte slot verification.
- **RemoteExperts**: A secondary CUDA device’s expert cache plus grouped compute path for experts that miss the primary tier.
- **PeerExperts**: An optional second-GPU tier using peer access when available, with its own cache and adaptive swap logic.
- **ExpertSource**: Abstract host-side expert pool adapter providing blob access, pinning hints, prefetching, warm hints, and PCIe sharing.
- **RemotePrefillSource**: Prompt-path wrapper that reuses helpers’ cached blobs instead of reading files again.
- **RouterLookahead / ForesightSwap**: Optional routing-aware prefetcher that predicts next-layer experts and warms pages or moves them toward VRAM ahead of time.
- **PcieModel**: Measured cost model used during planning to balance CPU vs PCIe expert work within a verify window.

**Section sources**
- [expert_cache.hpp:1-271](file://include/strata/core/expert_cache.hpp#L1-L271)
- [expert_cache.cpp:1-200](file://src/core/expert_cache.cpp#L1-L200)
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)
- [peer_experts.cpp:1-382](file://src/core/peer_experts.cpp#L1-L382)
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)

## Architecture Overview
Strata’s MoE pipeline is layered rather than monolithic:

1. **Routing**: Each layer’s router selects up to `k` experts per token. The geometry uses `n_expert_used` at runtime and can address an expert space as large as 24,576.
2. **Dispatch**: `ExpertDispatch` consults the primary VRAM cache first. It then checks optional secondary tiers (`PeerExperts`, `RemoteExperts`). Misses go through `ExpertSource`.
3. **Compute**: Grouped kernels consume either VRAM slot pointers or pinned/device-aliased blobs. Results are reduced back into the token rows.
4. **Storage**: File-backed experts are read lazily, optionally warmed, staged through pinned memory, and optionally DMA’d.
5. **Multi-GPU Tiers**: A helper GPU can hold a disjoint subset of experts; a peer GPU can hold another subset. A disjointness guard avoids promoting duplicates across helper and primary caches.

```mermaid
sequenceDiagram
    participant TokenPath as "Token Path"
    participant Dispatch as "ExpertDispatch"
    participant Primary as "Primary ExpertCache"
    participant Peer as "PeerExperts"
    participant Remote as "RemoteExperts"
    participant Source as "ExpertSource"
    participant Kernel as "Grouped Expert Kernel"

    TokenPath->>Dispatch: "layer, x, ids, k"
    Dispatch->>Primary: "slot_of(layer, expert)"
    alt Hot in primary
        Primary-->>Dispatch: "slot index"
        Dispatch->>Kernel: "grouped compute from VRAM slot"
    else Miss primary
        Dispatch->>Peer: "check resident"
        alt Hot in peer
            Peer-->>Dispatch: "resident row"
            Dispatch->>Kernel: "grouped compute on peer tier"
        else Miss peer
            Dispatch->>Remote: "begin(layer, ids, kind, primary_res)"
            alt Hot in remote
                Remote-->>Dispatch: "compute result"
            else Miss remote
                Dispatch->>Source: "blob / copy_blob"
                Source-->>Dispatch: "pinned/device alias"
                Dispatch->>Kernel: "PCIe or staged compute"
            end
        end
    end
    Kernel-->>TokenPath: "reduced expert output"
```

**Diagram sources**
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)
- [remote_experts.cpp:201-483](file://src/core/remote_experts.cpp#L201-L483)
- [peer_experts.cpp:201-382](file://src/core/peer_experts.cpp#L201-L382)
- [expert_cache.hpp:1-271](file://include/strata/core/expert_cache.hpp#L1-L271)

## Detailed Component Analysis

### Disjoint Expert Cache and Hot/Cold Separation
The expert cache maintains a residency table mapping each `(layer, expert)` pair to a VRAM slot or a sentinel value indicating it is not resident. Admission never evicts existing entries; instead, it hands out free slots until capacity is reached. This keeps the hit-rate measurement honest and lets tuning decide whether to grow the cache, reduce concurrency, or adjust profiles.

Hot/cold separation works as follows:
- **Hot**: Experts whose `(layer, expert)` maps to a valid slot. They are accessed directly by kernel pointers.
- **Cold**: Experts not in any VRAM tier. They are fetched from `ExpertSource`, optionally via pinned memory or device aliases, and may be grouped with other PCIe experts.

The header documents why the CPU expert pool was the bottleneck and why moving some experts to VRAM matters. It also records measured assumptions such as the number of experts, VRAM headroom, and per-layer locality, which justify grouping behavior.

```mermaid
flowchart TD
    Start(["Admit(layer, expert)"]) --> CheckResidency["Check residency_[(layer, expert)]"]
    CheckResidency --> IsResident{"Already resident?"}
    IsResident -->|Yes| ReturnSlot["Return slot index"]
    IsResident -->|No| CheckCapacity{"Free slot available?"}
    CheckCapacity -->|No| ReturnMiss["Return kNotResident"]
    CheckCapacity -->|Yes| AssignSlot["Assign next free or per-layer slot"]
    AssignSlot --> UpdateTable["Set residency_ = slot"]
    UpdateTable --> ReturnSlot
```

**Diagram sources**
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [expert_cache.cpp:201-571](file://src/core/expert_cache.cpp#L201-L571)

**Section sources**
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [expert_cache.cpp:201-571](file://src/core/expert_cache.cpp#L201-L571)

### Per-Layer Slot Allocation and Profile-Based Seeding
A global FIFO admission counter fills early layers disproportionately. To fix this, per-layer admission divides slots among layers so layer `l` can only use its assigned range. The default remains off for compatibility, but tests expose the layer slot range.

Startup seeding comes from an expert profile format:
- Header identifies version, layer count, expert count, ranked list length, and total slots.
- Ranked list contains `(layer, expert)` pairs ordered by frequency.
- Engine loads the profile before admission and can later save learned rankings based on resident set and run-time heat.

This prevents the first prompt from biasing the hot set and allows reproducible tuning across prompts.

```mermaid
flowchart TD
    LoadProfile["Load STRP profile<br/>(version, n_layers, n_expert, slots, ranked)"] --> Validate["Validate shape and ranges"]
    Validate --> SeedSlots["Pre-seed residency for ranked pairs"]
    SeedSlots --> RunTimeAdmission["Admit remaining hot pairs during run"]
    RunTimeAdmission --> SaveLearned["Optionally write learned ranking"]
```

**Diagram sources**
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [expert_cache.cpp:1-200](file://src/core/expert_cache.cpp#L1-L200)

**Section sources**
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [expert_cache.cpp:1-200](file://src/core/expert_cache.cpp#L1-L200)

### Multi-GPU Expert Tiers
Strata supports three kinds of GPU-based expert handling:

| Tier | Role | Key Behavior |
|---|---|---|
| Primary `ExpertCache` | Fastest tier on the main device | Residency table, admission, segmentation, verification |
| `PeerExperts` | Second GPU tier with optional peer access | Own cache, adaptive swaps, direct scatter when safe |
| `RemoteExperts` | Helper GPU tier | Separate stream, zero-copy staging, grouped compute, helper-to-host blob copies for prompt path |

The helper tier is explicitly excluded from being the primary device. It also has preflight checks, spin-scheduling options, and metrics for begin/wait times and returned bytes.

**Section sources**
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)
- [remote_experts.cpp:1-200](file://src/core/remote_experts.cpp#L1-L200)
- [remote_experts.cpp:201-483](file://src/core/remote_experts.cpp#L201-L483)
- [peer_experts.cpp:1-200](file://src/core/peer_experts.cpp#L1-L200)
- [peer_experts.cpp:201-382](file://src/core/peer_experts.cpp#L201-L382)

### Disjoint Expert Ownership Between Helper and Primary Caches
The disjoint expert cache documentation describes a concrete problem: on small multi-GPU systems, helper-owned experts can be promoted into the primary adaptive cache, causing both GPUs to store the same expert. The documented opt-in guard excludes helper-owned experts from primary promotion candidates and queries the helper’s cache dynamically.

This improves throughput under sustained requests by avoiding duplicate VRAM usage.

**Section sources**
- [DISJOINT_EXPERT_CACHE.md:1-59](file://docs/DISJOINT_EXPERT_CACHE.md#L1-L59)

### Expert Selection Algorithms and Routing Mechanisms
Expert selection happens in two stages:

1. **Router selection**: The model computes routing scores and picks top-`k` experts per token. The codebase references `n_expert_used`, meaning the effective expert width may be smaller than the maximum expert dimension, while the expert address space can reach 24,576.
2. **Tier dispatch**: For each selected expert, the dispatcher checks:
   - Primary VRAM cache.
   - Optional peer tier.
   - Optional helper tier.
   - Storage tier if all tiers miss.

The dispatch contract is explicit:
- The normalized activation buffer address must not change between layers.
- The pool does not apply router weights; reduction happens elsewhere.
- Geometry is fixed by the artifact, and mismatches are refused rather than silently mis-indexed.

```mermaid
flowchart TD
    Router["Router produces top-k experts per token"] --> KSelect{"Top-k experts"}
    KSelect --> PrimaryCheck["Primary cache lookup"]
    PrimaryCheck -->|Hit| UsePrimary["Use VRAM slot"]
    PrimaryCheck -->|Miss| PeerCheck["Peer tier check"]
    PeerCheck -->|Hit| UsePeer["Use peer resident row"]
    PeerCheck -->|Miss| RemoteCheck["Helper tier begin()"]
    RemoteCheck -->|Hot| UseRemote["Helper compute"]
    RemoteCheck -->|Miss| StorageFetch["ExpertSource fetch"]
    StorageFetch --> PcieOrStaged["PCIe / DMA / staged copy"]
    UsePrimary --> Combine["Reduce into token rows"]
    UsePeer --> Combine
    UseRemote --> Combine
    PcieOrStaged --> Combine
```

**Diagram sources**
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)
- [generate.cpp:3581-3581](file://src/program/generate.cpp#L3581-L3581)
- [generate.cpp:5919-5919](file://src/program/generate.cpp#L5919-L5919)
- [generate.cpp:6528-6528](file://src/program/generate.cpp#L6528-L6528)

**Section sources**
- [expert_source.hpp:1-200](file://include/strata/core/expert_source.hpp#L1-L200)
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)
- [generate.cpp:3581-3581](file://src/program/generate.cpp#L3581-L3581)
- [generate.cpp:5919-5919](file://src/program/generate.cpp#L5919-L5919)
- [generate.cpp:6528-6528](file://src/program/generate.cpp#L6528-L6528)

### Integration With Session Scheduling and Data Flow
The session layer publishes per-layer activations and routing decisions to `ExpertDispatch`. The dispatch object owns the pool, source, lookahead, and optional GPU tiers. Its comments describe how the cache is consulted and filled before compute begins, preserving a clean separation between measuring dispatch performance and measuring kernel performance.

Data flow from storage to compute:
- `ExpertSource::begin_layer` receives the current layer’s expert IDs.
- Prefetch/warm hints can start disk reads or page warming.
- Blob access returns pinned or device-aliased memory when available.
- Grouped kernels consume either VRAM slots or PCIe-staged blobs.
- Results are reduced back into the token rows.

```mermaid
sequenceDiagram
    participant Session as "Session Scheduler"
    participant Pool as "CPU ExpertPool"
    participant Dispatch as "ExpertDispatch"
    participant Source as "ExpertSource"
    participant Cache as "ExpertCache"
    participant Kernel as "Grouped Kernel"

    Session->>Dispatch: "publish layer l inputs"
    Dispatch->>Source: "begin_layer(l, ids, k)"
    Source->>Source: "prefetch / warm predicted experts"
    loop for each selected expert
        Dispatch->>Cache: "slot_of(l, e)"
        alt resident
            Cache-->>Dispatch: "device_slot"
        else not resident
            Dispatch->>Source: "blob / copy_blob"
            Source-->>Dispatch: "pinned/device alias"
        end
    end
    Dispatch->>Kernel: "run grouped expert compute"
    Kernel-->>Session: "reduced output"
```

**Diagram sources**
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)

**Section sources**
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)

### Quantization-Aware Expert Loading
The expert source handles quantized experts through layout-aware APIs:
- Native pack formats are detected and sized per layer.
- Blob parts can represent gate/up/down tensors stored separately.
- Quantization paths differ between native packs and legacy formats.
- Helpers and peers quantize activations (`Q8_1`, `Q8_0`) and select expert kernels accordingly.

Quantization-aware loading means the cache stores packed expert blobs exactly as needed by the target backend, while the storage layer can serve multipart GGUF slices without assembling unnecessary intermediate buffers.

**Section sources**
- [expert_source.hpp:1-200](file://include/strata/core/expert_source.hpp#L1-L200)
- [expert_source.cpp:1-200](file://src/core/expert_source.cpp#L1-L200)
- [remote_experts.cpp:201-483](file://src/core/remote_experts.cpp#L201-L483)
- [peer_experts.cpp:201-382](file://src/core/peer_experts.cpp#L201-L382)

### Memory Budget Management for Smaller Systems
Smaller systems cannot fit all experts or even a large primary cache. Strata provides several mechanisms:

- **VRAM budget check**: Before allocating the expert cache, the implementation reads device memory and refuses oversized allocations with a detailed error.
- **Segmented VRAM**: Opt-in segmented arenas let the engine shrink mapped segments and later grow them, returning VRAM to the driver while keeping slot addresses stable.
- **Resident RAM complement**: Experts absent from GPU tiers can be kept in a compact pinned RAM copy. The planner chooses how many tail slots to keep under a RAM budget.
- **NUMA-aware pinning**: On Linux, NUMA node free memory can lower the effective free figure so pinned registration does not assume globally free RAM exists locally.
- **Cgroup limits**: Resident budget clamping respects container memory limits and reclaimable inactive file cache.

These features allow a smaller machine to keep frequently routed experts closer to compute while streaming the rest.

**Section sources**
- [expert_cache.cpp:201-571](file://src/core/expert_cache.cpp#L201-L571)
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)
- [expert_source.cpp:1-200](file://src/core/expert_source.cpp#L1-L200)

### Throughput Optimization Relationships
Throughput depends on the interaction between routing, caching, PCIe transfer, and compute:

- **Profile-based seeding** reduces cold-start misses compared with compulsory-miss policies.
- **Per-layer admission** avoids filling only early-layer slots.
- **Grouped kernels** amortize overhead by processing multiple tokens and experts together.
- **PCIe balancing** uses a fitted cost model to decide how many misses should be computed over PCIe versus staying on CPU, minimizing the maximum of CPU and GPU time.
- **Foresight swapping and lookahead** predict next-layer experts and warm their pages or move them toward VRAM before they are needed.
- **Helper prompt-path reuse** avoids reading experts from disk when a helper already holds them.

```mermaid
flowchart TD
    Routing["Router top-k"] --> CacheHit["VRAM hit rate"]
    CacheHit --> Grouping["Grouped kernel efficiency"]
    CacheHit --> PCIeBalance["PCIe vs CPU balance"]
    PCIeBalance --> Throughput["Overall throughput"]
    Grouping --> Throughput
    Foresight["Foresight swap + lookahead"] --> CacheHit
    Foresight --> PCIeBalance
    HelperReuse["Helper prompt reuse"] --> PCIeBalance
```

**Diagram sources**
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)
- [expert_cache.cpp:1-200](file://src/core/expert_cache.cpp#L1-L200)
- [remote_experts.cpp:201-483](file://src/core/remote_experts.cpp#L201-L483)

**Section sources**
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)
- [expert_cache.cpp:1-200](file://src/core/expert_cache.cpp#L1-L200)
- [remote_experts.cpp:201-483](file://src/core/remote_experts.cpp#L201-L483)

## Dependency Analysis
The following diagram shows the main runtime dependencies between expert-related components.

```mermaid
graph LR
    Generate["Program Entry<br/>generate.cpp"] --> Dispatch["ExpertDispatch<br/>expert_source.hpp"]
    Dispatch --> ExpertCache["ExpertCache<br/>expert_cache.hpp/.cpp"]
    Dispatch --> PeerExperts["PeerExperts<br/>peer_experts.cpp"]
    Dispatch --> RemoteExperts["RemoteExperts<br/>remote_experts.hpp/.cpp"]
    Dispatch --> ExpertSource["ExpertSource<br/>expert_source.hpp/.cpp"]
    RemoteExperts --> RemotePrefillSource["RemotePrefillSource"]
    ExpertSource --> ForesightSwap["ForesightSwap"]
    ExpertSource --> RouterLookahead["RouterLookahead"]
```

**Diagram sources**
- [generate.cpp:3581-3581](file://src/program/generate.cpp#L3581-L3581)
- [generate.cpp:5919-5919](file://src/program/generate.cpp#L5919-L5919)
- [generate.cpp:6528-6528](file://src/program/generate.cpp#L6528-L6528)
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)
- [expert_cache.hpp:1-271](file://include/strata/core/expert_cache.hpp#L1-L271)
- [peer_experts.cpp:1-382](file://src/core/peer_experts.cpp#L1-L382)
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)

**Section sources**
- [generate.cpp:3581-3581](file://src/program/generate.cpp#L3581-L3581)
- [generate.cpp:5919-5919](file://src/program/generate.cpp#L5919-L5919)
- [generate.cpp:6528-6528](file://src/program/generate.cpp#L6528-L6528)
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)
- [expert_cache.hpp:1-271](file://include/strata/core/expert_cache.hpp#L1-L271)
- [peer_experts.cpp:1-382](file://src/core/peer_experts.cpp#L1-L382)
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)

## Performance Considerations
Tuning should focus on the trade-offs between expert residency, PCIe traffic, and compute saturation:

| Area | What to tune | Why it matters |
|---|---|---|
| Expert profile | Profile path, learned ranking save/load | Cold-start hit rate and reproducibility |
| VRAM cache size | `--expert-cache`, segmented cache settings | Controls hot expert coverage and VRAM pressure |
| Per-layer admission | Enable per-layer slot allocation | Prevents early-layer slot starvation |
| Helper/cache disjointness | `STRATA_DISJOINT_ADAPT=1` | Avoids duplicate expert slots across helper and primary caches |
| Peer tier | Device selection, reserve budget, max slots | Adds a second GPU tier for otherwise CPU-served experts |
| PCIe balance | Enable and collect PcieModel samples | Balances CPU and PCIe expert work per layer |
| Lookahead depth | `STRATA_IO_PREFETCH_DEPTH` | Warms next-layer experts earlier |
| Host memory budget | Resident RAM complement and cgroup limits | Keeps useful experts in pinned RAM on constrained systems |

Concrete examples of scenarios:

- **High-hit scenario**: A short conversation repeatedly routes the same few experts per layer. The profile seeds the cache, per-layer admission distributes slots, and grouped kernels process tokens efficiently.
- **Cold-start scenario**: A new prompt routes experts not yet seen. The profile helps common experts load quickly; uncommon experts stream from storage. Foresight lookahead may warm the next layer’s likely experts.
- **Memory-constrained scenario**: The primary cache allocates fewer slots, and the resident RAM complement keeps a compact copy of additional experts. PCIe mode falls back to mapped or staged reads.
- **Multi-GPU scenario**: Primary cache holds the hottest experts; peer and helper tiers hold subsets. The disjoint ownership guard avoids duplication across helper and primary caches.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and their diagnostics:

- **Expert cache allocation fails**: The implementation compares requested slots and blob size against device free memory, including UMA adjustments. The error message names requested slots, blob size, free VRAM, and total VRAM. Lower the cache size or free VRAM.
- **Profile mismatch**: The profile reader rejects version differences and shapes that do not match the model’s layer and expert counts. Rebuild the profile for the exact artifact.
- **Helper cannot be primary**: `RemoteExperts` rejects initializing a helper on the primary device. Choose a different CUDA device.
- **No room for peer or helper tiers**: Both secondary tiers check free memory, reserve margins, and maximum slots. Reduce tier sizes or free memory.
- **Wrong expert bytes**: The cache verifies slots against host blobs. If verification fails, the run reports a slot mismatch rather than continuing with plausible but wrong outputs.
- **Peer access appears enabled but data is wrong**: A test copy validates real peer behavior and disables direct peer access if the path is unreliable behind a host bridge.
- **Prompt-path helper cache read fails**: `RemotePrefillSource` warns once and falls back to the file source; hits copied before failure are complete, while failures cause retries from storage.

**Section sources**
- [expert_cache.cpp:201-571](file://src/core/expert_cache.cpp#L201-L571)
- [expert_cache.cpp:1-200](file://src/core/expert_cache.cpp#L1-L200)
- [remote_experts.cpp:1-200](file://src/core/remote_experts.cpp#L1-L200)
- [remote_experts.cpp:201-483](file://src/core/remote_experts.cpp#L201-L483)
- [peer_experts.cpp:1-200](file://src/core/peer_experts.cpp#L1-L200)
- [peer_experts.cpp:201-382](file://src/core/peer_experts.cpp#L201-L382)

## Conclusion
Strata’s expert cache and MoE routing form a layered system designed around correctness, measurable performance, and flexible hardware support. The primary VRAM cache holds hot experts, while peer and helper tiers expand capacity. Storage-tier experts are streamed lazily and may be warmed or partially cached in pinned RAM. Routing selects experts per token, and dispatch decides which tier computes each expert. Tuning focuses on profiles, cache sizing, per-layer admission, multi-GPU tier placement, PCIe balancing, and lookahead prefetching. The system explicitly guards against silent corruption, duplicate expert slots, and unsafe allocations, making it suitable for large routed models such as the 24,576-expert configuration referenced in the codebase.

[No sources needed since this section summarizes without analyzing specific files]