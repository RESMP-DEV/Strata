# Expert Caching Management

<cite>
**Referenced Files in This Document**   
- [expert_cache.hpp](file://include/strata/core/expert_cache.hpp)
- [expert_cache.cpp](file://src/core/expert_cache.cpp)
- [expert_source.hpp](file://include/strata/core/expert_source.hpp)
- [expert_source.cpp](file://src/core/expert_source.cpp)
- [remote_experts.hpp](file://include/strata/core/remote_experts.hpp)
- [remote_experts.cpp](file://src/core/remote_experts.cpp)
- [DISJOINT_EXPERT_CACHE.md](file://docs/DISJOINT_EXPERT_CACHE.md)
- [SECOND_GPU.md](file://docs/SECOND_GPU.md)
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
This document explains expert caching for Strata’s Mixture-of-Experts models. It covers:

- Hot/cold separation: frequently routed experts are placed in fast VRAM, while less active experts remain on slower tiers such as pinned RAM or mapped model files.
- Disjoint expert caches: multiple independent GPU-backed expert groups can be managed separately without duplicating the same expert across tiers.
- Routing-driven placement: per-token routing selects a small set of experts per layer; this drives which experts become hot and where they should live.
- Loading and unloading policies: profile-guided admission, per-layer slot ranges, adaptive swaps, exchange buffers, and optional VRAM elasticity.
- Configuration options: expert cache sizing, profile loading/saving, peer/helper tier selection, and elastic memory behavior.
- Profiling and tuning: how to measure expert utilization and tune cache configuration for specific architectures and workloads.

The goal is to keep the hottest experts in VRAM so that most token-level MoE computations stay on the GPU, while still supporting large expert sets that do not fit entirely into fast memory.

## Project Structure
Expert caching spans several layers:

- **Profile and admission**: expert profiles rank `(layer, expert)` pairs by historical routing frequency; these determine initial VRAM placement.
- **VRAM tier**: `ExpertCache` owns device slots, residency mapping, and per-layer admission.
- **Host/file tier**: `FileExpertSource` reads experts from packed GGUF shards or an experts.bin file, optionally pinning a compact complement in RAM.
- **Multi-GPU tiers**: `RemoteExperts` provides secondary CUDA devices with their own expert caches, coordinated through `RemotePrefillSource`.
- **Server integration**: `serve/server.py` wires up flags, learned profiles, elastic VRAM, helper/expert optimization, and peer-tier arguments.

```mermaid
graph TB
    subgraph "Primary GPU"
        EC["ExpertCache<br/>VRAM slots + residency"]
        FS["FileExpertSource<br/>mmap / RAM complement"]
        PE["PeerExperts (optional)"]
    end

    subgraph "Secondary GPUs"
        RE1["RemoteExperts #1"]
        RE2["RemoteExperts #2"]
        RE3["RemoteExperts #3"]
    end

    RPFS["RemotePrefillSource"]
    RLS["RouterLookahead<br/>routing-based prefetch/warm"]
    FSS["ForesightSwap<br/>adaptive swap space"]

    Client["Model request<br/>per-token routing"] --> RLS
    RLS --> FS
    RLS --> EC
    FS --> EC
    EC --> FS
    Client --> PE
    Client --> RE1
    Client --> RE2
    Client --> RE3
    RPFS --> RE1
    RPFS --> RE2
    RPFS --> RE3
    FS --> FSS
```

**Diagram sources**
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [expert_source.hpp:201-834](file://include/strata/core/expert_source.hpp#L201-L834)
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)
- [SECOND_GPU.md:1-173](file://docs/SECOND_GPU.md#L1-L173)

**Section sources**
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [expert_source.hpp:201-834](file://include/strata/core/expert_source.hpp#L201-L834)
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)
- [SECOND_GPU.md:1-173](file://docs/SECOND_GPU.md#L1-L173)

## Core Components
The expert caching system is built around four main responsibilities:

| Component | Responsibility | Key behaviors |
|---|---|---|
| `ExpertCache` | VRAM-resident expert storage | Allocates slots, maps `(layer, expert)` to slots, admits experts without eviction, supports per-layer admission, segmented VRAM shrink/grow, and slot verification. |
| `ExpertSource` | Host/file expert access | Reads experts from packed GGUF shards or experts.bin, exposes blob pointers, pins a compact RAM complement, manages prefetch/warm, and participates in adaptive swaps. |
| `RemoteExperts` | Secondary GPU expert tier | Owns its own `ExpertCache`, fills it from ranked experts excluding primary-held entries, computes rows off-CUDA0, and reports resident/computed metrics. |
| `RemotePrefillSource` | Helper-aware prompt path source | Wraps a fallback source and checks whether helpers already hold an expert, avoiding redundant file reads during prefill. |

Key design points:

- The VRAM tier does not implement eviction itself. Admission is measured and sized against observed routing, rather than enforcing an arbitrary replacement policy inside the cache.
- Profiles provide a stable ranking of `(layer, expert)` pairs based on historical routing frequency.
- Adaptive swapping moves experts between tiers during execution based on runtime usage patterns.
- Multi-GPU tiers are disjoint by design: each tier holds a distinct subset of experts.

**Section sources**
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [expert_source.hpp:201-834](file://include/strata/core/expert_source.hpp#L201-L834)
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)

## Architecture Overview
The hot/cold separation follows a layered strategy:

1. **Hot tier (VRAM)**: Experts selected by the profile or learned at runtime are copied into VRAM slots.
2. **Warm tier (pinned RAM complement)**: A compact host mirror holds experts absent from VRAM, allowing DMA reads and PCIe sharing when beneficial.
3. **Cold tier (mapped files)**: Experts are read directly from GGUF shards or experts.bin when neither VRAM nor the RAM complement has them.

Routing determines which experts are needed per token. Each layer routes a fixed number of experts, and the system tracks which `(layer, expert)` pairs are actually used. The hot tier tries to keep the most frequently used pairs resident.

```mermaid
flowchart TD
    Token["Token enters layer"] --> Router["Layer router selects top-k experts"]
    Router --> CheckVRAM["Check ExpertCache residency"]
    CheckVRAM -->|Hit| UseVRAM["Compute expert on GPU"]
    CheckVRAM -->|Miss| CheckRAM["Check FileExpertSource RAM complement"]
    CheckRAM -->|Hit| UseRAM["Read expert from pinned RAM"]
    CheckRAM -->|Miss| ReadFile["Read expert from mapped GGUF/experts.bin"]
    ReadFile --> FillVRAM["Admit expert into VRAM if capacity allows"]
    UseVRAM --> NextLayer["Next layer"]
    UseRAM --> NextLayer
    FillVRAM --> NextLayer
```

**Diagram sources**
- [expert_source.hpp:650-834](file://include/strata/core/expert_source.hpp#L650-L834)
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)

## Detailed Component Analysis

### ExpertCache: VRAM Slot Storage and Residency
`ExpertCache` is the core data structure for fast expert access. Its responsibilities include:

- **Slot allocation**: Uniform or sized slots backed by one device memory region.
- **Residency table**: A dense `[n_layers × n_expert]` array mapping each `(layer, expert)` pair to a slot index or a sentinel indicating “not resident.”
- **Admission**: Claims a free slot for a requested expert without evicting another expert.
- **Per-layer admission**: Divides slots into per-layer ranges to avoid filling only the first few layers’ positions.
- **Segmented VRAM**: Optional virtual-memory-managed segments allow shrinking and growing the expert cache at runtime.
- **Verification**: Copies a slot back to host memory and compares it byte-for-byte to ensure correctness.

Important properties:

- There is no automatic eviction in `ExpertCache::admit`; eviction policy is intentionally external because it is a measured question.
- Per-layer admission avoids the original global counter problem where early arrivals monopolized the first slots.
- Segmented mode enables elastic VRAM behavior under CUDA.

```mermaid
classDiagram
    class ExpertCache {
        +bool open(n_slots, n_layers, n_expert, blob_bytes, err)
        +bool open_sized(slot_bytes, n_layers, n_expert, err)
        +int32_t slot_of(layer, expert)
        +int32_t admit(layer, expert)
        +void replace(layer, old_expert, new_expert)
        +void set_per_layer_admission(on)
        +bool per_layer_admission()
        +void layer_slot_range(layer, lo, hi)
        +uint8_t* device_slot(slot)
        +bool fill_slot(slot, host_blob, stream, err, bytes)
        +bool fill_slot_blocking(slot, host_blob, err, bytes)
        +bool fill_slot_queued(slot, host_blob, err, bytes)
        +bool verify_slot(slot, host_blob, err, bytes)
        +bool shrink(keep_bytes, err)
        +bool grow(want_bytes, err)
        +int64_t slots()
        +int64_t full_slots()
        +int64_t resident()
        +double gib()
    }
```

**Diagram sources**
- [expert_cache.hpp:1-271](file://include/strata/core/expert_cache.hpp#L1-L271)

**Section sources**
- [expert_cache.hpp:1-271](file://include/strata/core/expert_cache.hpp#L1-L271)
- [expert_cache.cpp:450-807](file://src/core/expert_cache.cpp#L450-L807)

### FileExpertSource and Expert Source Contract
`ExpertSource` defines the contract for producing expert blobs. Implementations may come from:

- Packed GGUF shards in place (no separate large experts.bin).
- An explicit experts.bin file.
- A pinned RAM complement that mirrors experts absent from VRAM.
- Remote helper caches during prompt prefill.

Key behaviors:

- `blob(layer, expert)` returns the current expert bytes.
- `blob_stable(layer, expert)` returns a pointer valid across asynchronous operations.
- `pin_cache_complement(...)` builds a compact host mirror of experts not held by VRAM or additional GPU tiers.
- `prefetch`, `warm`, and `advise_pairs` support proactive loading and OS-level page hints.
- Resident RAM mode supports adaptive swaps through exchange buffers.

```mermaid
classDiagram
    class ExpertSource {
        <<interface>>
        +blob(layer, expert) uint8_t*
        +blob_stable(layer, expert) uint8_t*
        +blob_parts(layer, expert, out) int
        +note_async_read(blob, stream) void
        +reads() int64_t
        +pinned(layer, expert) bool
        +begin_layer(layer, ids, k) void
        +device_alias(layer, expert) uint8_t*
        +prefetch(layer, expert) void
        +release(layer, expert) uint64_t
        +pcie_layer(layer) bool
        +transient(layer, expert) bool
        +cached_share(samples) double
        +copy_blob(layer, expert, dst) bool
        +copy_blobs(layers, experts, dst, n) bool
        +prefetch(layer, experts, n) void
        +warm(layer, experts, n) void
        +warms() bool
        +advise_pairs(pairs, n) bool
    }
```

**Diagram sources**
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)
- [expert_source.hpp:650-834](file://include/strata/core/expert_source.hpp#L650-L834)

**Section sources**
- [expert_source.hpp:201-458](file://include/strata/core/expert_source.hpp#L201-L458)
- [expert_source.hpp:650-834](file://include/strata/core/expert_source.hpp#L650-L834)
- [expert_source.cpp:1-200](file://src/core/expert_source.cpp#L1-L200)

### RemoteExperts: Secondary GPU Expert Tiers
`RemoteExperts` provides independent expert caches on CUDA devices 1–3. It:

- Initializes a secondary device and validates that it is not the primary.
- Selects experts from the ranked list that are not already owned by the primary cache or claimed elsewhere.
- Opens its own `ExpertCache` and fills it from the `ExpertSource`.
- Computes expert rows for tokens routed to its owned experts.
- Reports resident count, computed rows, latency, and memory figures.

```mermaid
sequenceDiagram
    participant Engine as "Engine"
    participant Primary as "Primary ExpertCache"
    participant Remote as "RemoteExperts"
    participant Source as "ExpertSource"

    Engine->>Remote: open(device, slots, layers, experts, ranked, primary, source)
    Remote->>Remote: select unclaimed ranked pairs
    Remote->>Remote: open_sized/open ExpertCache
    loop For each selected pair
        Remote->>Remote: admit(layer, expert)
        Remote->>Source: blob(layer, expert)
        Remote->>Remote: fill_slot_blocking(slot, blob)
    end
    Remote-->>Engine: initialized
```

**Diagram sources**
- [remote_experts.cpp:1-200](file://src/core/remote_experts.cpp#L1-L200)
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)

**Section sources**
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)
- [remote_experts.cpp:1-200](file://src/core/remote_experts.cpp#L1-L200)

### Disjoint Expert Cache Design
The disjoint expert cache prevents duplicate expert slots across helper and primary GPUs. On systems with multiple small GPUs, helper experts initially start outside the primary cache. Without disjoint ownership, the adaptive primary cache could promote an expert already held by a helper, causing both cards to store the same expert.

The opt-in disjoint behavior:

- Leaves existing peer-tier checks and expert arithmetic unchanged.
- Prevents helper-owned experts from becoming primary promotion candidates.
- Queries helper caches live using `RemoteExperts::holds`, so later migrations are followed correctly.

Configuration:

- Set `STRATA_DISJOINT_ADJUST=1` before starting the engine.
- Disabled by default.

**Section sources**
- [DISJOINT_EXPERT_CACHE.md:1-59](file://docs/DISJOINT_EXPERT_CACHE.md#L1-L59)
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)

### Routing and Expert Utilization
Routing determines which experts are activated per token. The system uses:

- **Static expert profiles**: Ranked `(layer, expert)` pairs written by profiling tools and read at startup.
- **Learned profiles**: Runtime-adapted rankings saved and reused across runs.
- **Routing lookahead**: Predicts next-layer experts and warms the file tier ahead of time.
- **Foresight swap**: Optionally predicts experts beyond the immediate next layer and feeds them into swap spaces.

```mermaid
flowchart TD
    Start["Start run"] --> LoadProfile["Load expert profile"]
    LoadProfile --> RouteLayer["Route layer l"]
    RouteLayer --> SelectTopK["Select top-k experts"]
    SelectTopK --> CheckTier["Check VRAM/RAM/file tier"]
    CheckTier --> Compute["Compute experts"]
    Compute --> UpdateHeat["Update heat/ranking"]
    UpdateHeat --> NextLayer{"More layers?"}
    NextLayer -->|Yes| RouteLayer
    NextLayer -->|No| SaveProfile["Save learned profile"]
```

**Diagram sources**
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [expert_source.hpp:650-834](file://include/strata/core/expert_source.hpp#L650-L834)

**Section sources**
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [expert_source.hpp:650-834](file://include/strata/core/expert_source.hpp#L650-L834)

### Loading and Unloading Policies
Loading policy:

- Profile-based admission fills the VRAM tier with the highest-ranked `(layer, expert)` pairs.
- Per-layer admission divides slots evenly among layers to improve hit distribution.
- Secondary GPU tiers receive remaining ranked pairs not held by the primary.
- Prompt lending allows the tail of the VRAM arena to be borrowed for prompt paths while keeping those experts in RAM.

Unloading and migration policy:

- `ExpertCache` itself does not evict experts; it is intentionally capacity-limited rather than replacement-driven.
- Adaptive swapping moves experts between tiers using exchange buffers and compact resident copies.
- Elastic VRAM (`--vram-elastic`) allows shrinking and growing the expert cache by unmapping/mapping segments.
- Server-side control can reserve VRAM for other jobs and then restore it after the job completes.

```mermaid
flowchart TD
    Admission["Admit expert"] --> Capacity{"Slots available?"}
    Capacity -->|No| HoldRAM["Hold in RAM complement"]
    Capacity -->|Yes| PlaceVRAM["Place in VRAM slot"]
    PlaceVRAM --> Compute["Compute on GPU"]
    HoldRAM --> MaybePromote["Promote later if routing increases"]
    MaybePromote --> PlaceVRAM
    Compute --> Measure["Measure routing frequency"]
    Measure --> Adapt["Adaptive swap decision"]
    Adapt --> EvictCandidate["Identify cold expert"]
    EvictCandidate --> Exchange["Stage exchange buffer"]
    Exchange --> Commit["Commit swap"]
```

**Diagram sources**
- [expert_cache.cpp:450-807](file://src/core/expert_cache.cpp#L450-L807)
- [expert_source.hpp:650-834](file://include/strata/core/expert_source.hpp#L650-L834)

**Section sources**
- [expert_cache.cpp:450-807](file://src/core/expert_cache.cpp#L450-L807)
- [expert_source.hpp:650-834](file://include/strata/core/expert_source.hpp#L650-L834)

### Configuration Options
The following options control expert caching behavior:

| Option | Purpose | Notes |
|---|---|---|
| `--expert-cache auto` | Size the primary expert cache automatically | Default in many setups; leaves room for KV/state and image encoder. |
| `--expert-profile <path>` | Load a static expert profile | Must match model layout; replaces shipped profile when present. |
| `--expert-profile-save <path>` | Save learned profile | Can be periodic via `--expert-profile-save-every`. |
| `--expert-cache-device1..3` | Enable secondary GPU expert caches | Accepts numeric slot counts or `auto`. |
| `--remote-expert-opt` | Optimize helper expert caches | Reduces CPU activation quantization for helper-served rows. |
| `--peer-device N` | Enable peer adaptive expert cache on device N | Alternative to helper caches; incompatible with layer split and helper expert caches. |
| `--vram-elastic` | Enable segmented expert cache | Allows shrinking/growing VRAM at runtime. |
| `STRATA_DISJOINT_ADJUST=1` | Disable duplicate expert promotion to primary | Prevents primary promoting experts already held by helpers. |
| `--resident-experts` | Pin RAM complement of non-VRAM experts | Can be combined with budget controls and lend regions. |
| `--peer-reserve-mib M` | Reserve VRAM on peer device | Controls peer tier headroom. |
| `--peer-slots N` | Cap peer tier experts | `0` means as many as fit. |
| `--peer-prefill-rows N` | Control peer prompt prefill row share | `-1` is half of chunk × top-k. |

**Section sources**
- [SECOND_GPU.md:1-173](file://docs/SECOND_GPU.md#L1-L173)
- [server.py:2700-2730](file://serve/server.py#L2700-L2730)
- [server.py:3338-3371](file://serve/server.py#L3338-L3371)
- [server.py:3515-3520](file://serve/server.py#L3515-L3520)
- [server.py:6894-6900](file://serve/server.py#L6894-L6900)

## Dependency Analysis
The expert caching components have clear dependency relationships:

- `ExpertCache` depends on CUDA/VMM APIs and exposes residency queries.
- `FileExpertSource` depends on `ExpertCache` indirectly through complement planning and on platform I/O for GGUF/experts.bin access.
- `RemoteExperts` depends on `ExpertCache`, `ExpertSource`, and CUDA device management.
- `RemotePrefillSource` wraps an underlying `ExpertSource` and queries helper caches.
- The server layer translates configuration into engine arguments and monitors elastic VRAM behavior.

```mermaid
graph LR
    Server["serve/server.py"] --> Args["Engine arguments"]
    Args --> RemoteExperts["RemoteExperts"]
    Args --> ExpertCache["ExpertCache"]
    RemoteExperts --> ExpertCache
    RemoteExperts --> ExpertSource["ExpertSource"]
    ExpertSource --> FileI["GGUF/experts.bin I/O"]
    ExpertSource --> RAM["Pinned RAM complement"]
    ExpertCache --> VRAM["Device VRAM"]
```

**Diagram sources**
- [server.py:2700-2730](file://serve/server.py#L2700-L2730)
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)
- [expert_cache.hpp:1-271](file://include/strata/core/expert_cache.hpp#L1-L271)
- [expert_source.hpp:650-834](file://include/strata/core/expert_source.hpp#L650-L834)

**Section sources**
- [server.py:2700-2730](file://serve/server.py#L2700-L2730)
- [remote_experts.hpp:1-175](file://include/strata/core/remote_experts.hpp#L1-L175)
- [expert_cache.hpp:1-271](file://include/strata/core/expert_cache.hpp#L1-L271)
- [expert_source.hpp:650-834](file://include/strata/core/expert_source.hpp#L650-L834)

## Performance Considerations
Expert caching performance depends on several factors:

- **Hit rate**: Higher VRAM hit rates reduce PCIe traffic and CPU pool work.
- **Routing skew**: If routing concentrates on a small set of experts, per-layer admission improves distribution.
- **Profile quality**: A profile built from representative workloads improves initial placement.
- **Multi-GPU overhead**: Helper/expert tiers add synchronization; they help when compute offload outweighs transfer costs.
- **Elastic VRAM**: Shrinking the expert cache frees VRAM for other jobs but increases misses until growth restores capacity.
- **Complement size**: Pinned RAM reduces repeated disk reads but consumes host memory.

Recommendations:

- Use `--expert-profile` with a workload-specific profile when possible.
- Enable per-layer admission when routing is skewed across layers.
- Monitor expert cache hit rate and PCIe share reported by the server.
- Tune `--expert-cache-device1..3` or `--peer-device` based on actual per-request throughput, not VRAM use alone.
- Use `--vram-elastic` when integrating vision or other GPU-heavy tasks that need temporary VRAM.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and remedies:

| Symptom | Likely cause | Remedy |
|---|---|---|
| Expert cache fails to allocate VRAM | Not enough free VRAM after model load | Reduce `--expert-cache` or increase `--vram-reserve-mib`. |
| Low expert cache hit rate | Profile mismatch or routing skew | Regenerate profile for workload; enable per-layer admission. |
| Duplicate experts across primary and helper GPUs | Disjoint ownership disabled | Enable `STRATA_DISJOINT_ADJUST=1`. |
| Peer tier refuses to start | Missing expert profile or invalid device combination | Provide `--expert-profile`; avoid combining `--peer-device` with layer split or helper expert caches. |
| Elastic VRAM cannot shrink | Engine not started with `--vram-elastic` | Restart engine with elastic mode enabled. |
| Vision encoder competes with expert cache | Elastic encoder reserves VRAM | Allow `vram_elastic` and monitor expert cache metrics. |

**Section sources**
- [expert_cache.cpp:450-600](file://src/core/expert_cache.cpp#L450-L600)
- [DISJOINT_EXPERT_CACHE.md:1-59](file://docs/DISJOINT_EXPERT_CACHE.md#L1-L59)
- [SECOND_GPU.md:1-173](file://docs/SECOND_GPU.md#L1-L173)
- [server.py:3338-3371](file://serve/server.py#L3338-L3371)

## Conclusion
Strata’s expert caching system separates experts into hot VRAM, warm pinned RAM, and cold mapped files, guided by routing frequency and expert profiles. The VRAM tier focuses on fast storage and residency mapping without implementing a generic eviction policy; instead, placement, adaptation, and multi-tier coordination are handled by surrounding components. Disjoint expert caches prevent duplicate storage across primary and helper GPUs, while secondary tiers and peer devices expand capacity for larger MoE models. Configuration options allow tuning cache sizing, profile persistence, multi-GPU strategies, and elastic VRAM behavior. For best results, profile experts against representative workloads, monitor hit rates and PCIe shares, and adjust cache sizes and tier configurations according to the model architecture and workload type.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Appendix A: Expert Profile Format
The expert profile format contains:

- Magic marker.
- Version, number of layers, number of experts, total ranked pairs, and ranked pair count.
- Ranked `(layer, expert)` pairs.
- Rank table for each `(layer, expert)` entry.

This format ensures compatibility between profiling tools and the engine, and prevents applying a profile meant for a different model layout.

**Section sources**
- [expert_cache.cpp:1-200](file://src/core/expert_cache.cpp#L1-L200)

### Appendix B: Recommended Tuning Workflow
1. Run representative prompts for the target workload.
2. Save the learned expert profile.
3. Inspect expert cache hit rate and PCIe share.
4. Adjust `--expert-cache` and per-layer admission.
5. Add helper/expert or peer tiers if additional compute capacity is available.
6. Enable elastic VRAM when integrating vision or other temporary GPU workloads.
7. Repeat measurements and refine configuration.

[No sources needed since this section provides general guidance]