# Tiered Storage Architecture

<cite>
**Referenced Files in This Document**   
- [architecture.md](file://docs/architecture.md)
- [KV_DISAGGREGATION.md](file://docs/KV_DISAGGREGATION.md)
- [OPTANE_KV_TIER.md](file://docs/OPTANE_KV_TIER.md)
- [BATCHED_DMA.md](file://docs/BATCHED_DMA.md)
- [VRAM_ELASTIC.md](file://docs/VRAM_ELASTIC.md)
- [kv_coordinator.hpp](file://include/strata/core/kv_coordinator.hpp)
- [kv_coordinator.cpp](file://src/core/kv_coordinator.cpp)
- [kv_placement.hpp](file://include/strata/core/kv_placement.hpp)
- [kv_placement.cpp](file://src/core/kv_placement.cpp)
- [kv_tier_session.hpp](file://include/strata/core/kv_tier_session.hpp)
- [kv_tier_session.cpp](file://src/core/kv_tier_session.cpp)
- [dma_batch.hpp](file://include/strata/core/dma_batch.hpp)
- [expert_cache.hpp](file://include/strata/core/expert_cache.hpp)
- [expert_cache.cpp](file://src/core/expert_cache.cpp)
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
This document explains Strata’s tiered storage architecture that moves data across memory and storage tiers during inference. The design separates responsibilities for three major data families:

- **Model weights**: dense weights and routed expert parameters, with an opt-in VRAM-resident expert cache and segmented virtual-memory management.
- **KV cache entries**: a streamed L0 VRAM window, L1 pinned host slots, and an optional L2 local NVMe store, coordinated by a per-session, per-stage, per-slot coordinator.
- **Expert parameters**: ranked and learned admission into VRAM-backed expert slots, with no automatic eviction and a separate elastic VRAM resize path.

The system does not blindly migrate every tensor whenever memory is low. Instead, it uses explicit lifecycle methods, epoch-based correctness guarantees, bounded caches, checksummed immutable groups, and placement policies that are measured before promotion.

## Project Structure
The relevant implementation lives under `include/strata/core`, `src/core`, and `docs`:

| Area | Responsibility | Key files |
|---|---|---|
| KV disaggregation contract | Tier model, block keys, store ABI, coordinator state machine | [KV_DISAGGREGATION.md](file://docs/KV_DISAGGREGATION.md), [kv_coordinator.hpp](file://include/strata/core/kv_coordinator.hpp), [kv_coordinator.cpp](file://src/core/kv_coordinator.cpp) |
| KV session control | Cold-tier enablement, per-layer stores, graph-split proof, reporting | [kv_tier_session.hpp](file://include/strata/core/kv_tier_session.hpp), [kv_tier_session.cpp](file://src/core/kv_tier_session.cpp) |
| Placement policy | L1 victim selection and matched controls | [kv_placement.hpp](file://include/strata/core/kv_placement.hpp), [kv_placement.cpp](file://src/core/kv_placement.cpp) |
| DMA batching | Independent host-to-device blob copies, CUDA batch mode, fallback | [dma_batch.hpp](file://include/strata/core/dma_batch.hpp), [BATCHED_DMA.md](file://docs/BATCHED_DMA.md) |
| Expert cache | VRAM expert slots, residency table, profile ranking, elastic segments | [expert_cache.hpp](file://include/strata/core/expert_cache.hpp), [expert_cache.cpp](file://src/core/expert_cache.cpp), [VRAM_ELASTIC.md](file://docs/VRAM_ELASTIC.md) |
| Operational guidance | B550 fast NVMe KV tier, health checks, capacity accounting | [OPTANE_KV_TIER.md](file://docs/OPTANE_KV_TIER.md) |
| Overall scope | Ownership boundaries, open choices, current status | [architecture.md](file://docs/architecture.md) |

```mermaid
graph TB
    A["Inference Engine"] --> B["KV Stream<br/>L0 VRAM + L1 Pinned Host"]
    B --> C["KvTierCoordinator<br/>Session × Stage × Slot"]
    C --> D["KvBlockStore ABI"]
    D --> E["L2 Local Store<br/>Immutable Groups"]
    D --> F["L3 Shared Store<br/>Optional Transport"]
    A --> G["ExpertCache<br/>VRAM Expert Slots"]
    G --> H["CUDA Virtual Memory<br/>Elastic Segments"]
```

**Diagram sources**
- [kv_coordinator.hpp:200-426](file://include/strata/core/kv_coordinator.hpp#L200-L426)
- [kv_tier_session.hpp:1-117](file://include/strata/core/kv_tier_session.hpp#L1-L117)
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)

**Section sources**
- [architecture.md:1-135](file://docs/architecture.md#L1-L135)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)

## Core Components

### KvTierCoordinator
The coordinator is the only component allowed to move a logical KV group between tiers. It owns:

- A per-session, per-stage, per-batch-slot identity.
- An L1 cache of pinned host slots.
- A group completion bitmap.
- Published-key tracking and published-group checksums.
- Optional asynchronous I/O through a serialized worker thread.
- Counters for hits, misses, evictions, cold reads, write bytes, checksum errors, readiness waits, and async operations.

A group is immutable once published. Its validity marker is committed only after the full payload is durable, so partial writes never become readable.

**Section sources**
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_coordinator.cpp:1-200](file://src/core/kv_coordinator.cpp#L1-L200)

### KvTierSession
The session enables the cold tier, creates one fixed-layout file store per QSA layer, creates coordinators on first use, tracks graph-split phases, and reports counters. It is intentionally opt-in: when no store is configured, the session is inert and the engine’s existing streaming path is unchanged.

Key configuration fields include store path, session ID, layer compatibility field, L1 groups per layer, geometry and format IDs, blocks per group, block bytes, maximum groups, runs, and async I/O.

**Section sources**
- [kv_tier_session.hpp:1-117](file://include/strata/core/kv_tier_session.hpp#L1-L117)
- [kv_tier_session.cpp:1-200](file://src/core/kv_tier_session.cpp#L1-L200)

### ExpertCache
The expert cache allocates device memory for expert blobs and maintains a `(layer, expert) → slot` residency table. It supports:

- Uniform or sized slots.
- Profile-driven initial resident experts.
- Learned-profile ranking combining current residency, routing heat, and prior rank.
- Per-layer admission ranges.
- No automatic eviction; admission fills available slots without replacing residents.
- Elastic segment mapping via CUDA virtual memory management (NVIDIA-only).

**Section sources**
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [expert_cache.cpp:1-200](file://src/core/expert_cache.cpp#L1-L200)

### Batched DMA
Batched DMA submits independent host-to-device expert uploads as one copy operation rather than one per expert. It is experimental and primarily reduces host submission overhead; it is not presented as a general tokens-per-second improvement.

Modes are controlled by `STRATA_DMA_BATCH`:

| Mode | Behavior |
|---|---|
| 0 | One `cudaMemcpyAsync` per blob. |
| 1 | `cudaMemcpyBatchAsync` for groups of 2–128. |
| 2 | Same as 1, plus CUDA 13.4 overlap hint. |

Fallback paths retain per-expert copies for HIP, older CUDA, single uploads, groups larger than 128, and failed batch submissions.

**Section sources**
- [dma_batch.hpp:1-125](file://include/strata/core/dma_batch.hpp#L1-L125)
- [BATCHED_DMA.md:1-114](file://docs/BATCHED_DMA.md#L1-L114)

## Architecture Overview
Strata’s tiered storage has two cooperating subsystems:

1. **KV disaggregation**: streaming KV blocks across L0 VRAM, L1 pinned RAM, and L2 local storage.
2. **Expert placement**: moving expert parameters into VRAM based on profiling and runtime heat.

Both subsystems avoid unsafe automatic migration by using explicit lifecycles, epochs, bounds, and validation.

```mermaid
sequenceDiagram
    participant Engine as "Engine"
    participant Stream as "KV Stream"
    participant Coordinator as "KvTierCoordinator"
    participant Store as "KvBlockStore"
    participant Disk as "Local NVMe"

    Engine->>Stream: append(block)
    Stream->>Coordinator: append(layer, block)
    Coordinator->>Coordinator: allocate L1 slot<br/>pin tail group
    Stream->>Coordinator: write_block(data)
    Stream->>Coordinator: complete(block)
    Coordinator->>Coordinator: check group whole
    Coordinator->>Store: put(group, checksum)
    Store->>Disk: write immutable group
    Note over Coordinator,Disk: Group becomes evictable after durability
```

**Diagram sources**
- [kv_coordinator.hpp:200-426](file://include/strata/core/kv_coordinator.hpp#L200-L426)
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)

```mermaid
sequenceDiagram
    participant Resolver as "KV Resolver"
    participant Coordinator as "KvTierCoordinator"
    participant L1 as "Pinned Host Cache"
    participant Store as "KvBlockStore"

    Resolver->>Coordinator: read(layer, group)
    alt Group already in L1
        Coordinator->>L1: touch(slot)
        Coordinator-->>Resolver: ready
    else Group missing
        Coordinator->>Coordinator: find victim slot
        Coordinator->>Store: get(group, checksum)
        Store-->>Coordinator: payload or failure
        Coordinator->>L1: load payload
        Coordinator-->>Resolver: ready
    end
```

**Diagram sources**
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)

## Detailed Component Analysis

### KV Streaming and Migration Under Memory Pressure
The KV streaming path starts with the engine’s L0 VRAM page slots and L1 pinned host authoritative copy. The coordinator adds the L2 cold tier and enforces:

- One coordinator per session, stage, and batch slot.
- Immutable groups with a consistent checksum function.
- Epoch changes on rewind or reset so stale groups cannot be served.
- Open-tail pinning so the partially written tail group is never evicted.
- Whole-group publication after all blocks are complete.
- L1 eviction of unpinned groups when a new group must be admitted.

#### Data Movement Flow
```mermaid
flowchart TD
    Start["Append block"] --> AllocateSlot["Allocate or reuse L1 slot<br/>Pin tail group"]
    AllocateSlot --> WriteBlock["Copy block into slot"]
    WriteBlock --> Complete{"All blocks complete?"}
    Complete -->|No| WaitBlocks["Wait for remaining blocks"]
    Complete -->|Yes| CheckWhole["Check group integrity"]
    CheckWhole --> Publish["Write immutable group to store"]
    Publish --> Unpin["Unpin group<br/>Allow eviction"]
    Unpin --> End["Group is now cold"]
```

**Diagram sources**
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)

#### Alignment and Chunking
- A group contains a fixed number of blocks, defaulting to `kKvGroupBlocks = 32`.
- Block size comes from the selected KV format’s run layout.
- Group bytes equal block bytes multiplied by blocks per group.
- The local store treats each group as an immutable, checksummed unit.

#### Error Recovery
- Missing groups produce a store error rather than zero-filled data.
- Checksum mismatches are counted as checksum errors and refuse the group.
- Rewind invalidates published groups before advancing the epoch.
- Reset drains async completions, invalidates stored groups, rewinds, clears completion bits, and resets the epoch.

**Section sources**
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)

### Batched DMA for Expert Uploads
DMA batching targets independent expert uploads from pinned host memory to disjoint device destinations. It is not a general KV migration mechanism; KV movement goes through the coordinator and store ABI.

#### Submission Rules
- Sources must be immutable pinned host blobs.
- Destinations must be disjoint.
- Groups are limited to 2–128 uploads.
- Single uploads fall back to individual copies.
- A failed batch submission falls back to the loop path.
- Readiness is signaled only for uploads actually submitted.

#### Configuration and Modes
| Setting | Meaning |
|---|---|
| `STRATA_DMA_BATCH=0` | Individual `cudaMemcpyAsync` calls. |
| `STRATA_DMA_BATCH=1` | Batched `cudaMemcpyBatchAsync`. |
| `STRATA_DMA_BATCH=2` | Batched with CUDA 13.4 overlap hint. |
| HIP builds | Use individual copies. |
| Groups > 128 | Use individual copies. |

```mermaid
flowchart TD
    Start["Upload expert blobs"] --> CheckMode["Read STRATA_DMA_BATCH"]
    CheckMode --> SizeCheck{"n in [2..128]?"}
    SizeCheck -->|No| LoopPath["Per-expert cudaMemcpyAsync"]
    SizeCheck -->|Yes| ResolveAliases["Resolve device-visible aliases"]
    ResolveAliases --> BatchCall["cudaMemcpyBatchAsync"]
    BatchCall --> Success{"Batch succeeded?"}
    Success -->|Yes| Done["Return success"]
    Success -->|No| Fallback["Warn and use per-expert copies"]
```

**Diagram sources**
- [dma_batch.hpp:1-125](file://include/strata/core/dma_batch.hpp#L1-L125)

**Section sources**
- [dma_batch.hpp:1-125](file://include/strata/core/dma_batch.hpp#L1-L125)
- [BATCHED_DMA.md:1-114](file://docs/BATCHED_DMA.md#L1-L114)

### Expert Parameter Placement
Expert placement is driven by profiling and runtime heat rather than automatic migration under pressure.

- The default strategy admits experts until VRAM slots are filled.
- There is no automatic eviction in the expert cache.
- A frequency-ranked profile can preselect which experts are most likely to be resident.
- Learned profiles combine current residency, routing heat, and prior ranking.
- Per-layer admission prevents early slots from being consumed by only a few layers.

```mermaid
classDiagram
    class ExpertCache {
        +open(n_slots, n_layers, n_expert, blob_bytes) bool
        +open_sized(slot_bytes, n_layers, n_expert) bool
        +admit(layer, expert) int32_t
        +slot_of(layer, expert) int32_t
        +shrink(keep_bytes) bool
        +grow(want_bytes) bool
        +set_segment_bytes(seg_bytes) void
        +set_per_layer_admission(on) void
    }

    class PlacementPolicyState {
        -policy_ : KvPlacementPolicy
        -facts_ : map<int32_t, Entry>
        +admit(group, now, pinned) void
        +touch(group, now) void
        +victim() Decision
    }

    ExpertCache --> PlacementPolicyState : "uses for admission decisions"
```

**Diagram sources**
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [kv_placement.hpp:1-112](file://include/strata/core/kv_placement.hpp#L1-L112)

**Section sources**
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [expert_cache.cpp:1-200](file://src/core/expert_cache.cpp#L1-L200)
- [kv_placement.hpp:1-112](file://include/strata/core/kv_placement.hpp#L1-L112)
- [kv_placement.cpp:1-126](file://src/core/kv_placement.cpp#L1-L126)

### Tier Selection Algorithms
The KV coordinator’s L1 replacement uses a CLOCK-like least-recently-used approach over unpinned slots. The placement module also exposes alternative policies for measurement:

| Policy | Replacement rule | Notes |
|---|---|---|
| CLOCK | Least recently used unpinned group | Baseline matching the engine’s device residency behavior. |
| Frequency | Least frequently used unpinned group | Uses read count as primary key, recency as tiebreaker. |
| Scan | Full-scan LRU variant | Intended for controlled comparison. |

The placement control simulates a long attention workload: a mostly sequential scan over a working set plus a hot prefix at the end. Policies are promoted only if they beat CLOCK in a matched control.

```mermaid
flowchart TD
    Start["Need slot for new group"] --> HasFree{"Free slot exists?"}
    HasFree -->|Yes| Admit["Admit group"]
    HasFree -->|No| FindVictim["Scan unpinned entries"]
    FindVictim --> Policy{"CLOCK vs Frequency"}
    Policy -->|CLOCK| PickLRU["Pick least recent timestamp"]
    Policy -->|Frequency| PickLFU["Pick lowest read count"]
    PickLRU --> Evict["Evict victim"]
    PickLFU --> Evict
    Evict --> Admit
```

**Diagram sources**
- [kv_placement.cpp:1-126](file://src/core/kv_placement.cpp#L1-L126)
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)

**Section sources**
- [kv_placement.hpp:1-112](file://include/strata/core/kv_placement.hpp#L1-L112)
- [kv_placement.cpp:1-126](file://src/core/kv_placement.cpp#L1-L126)
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)

### Configuration Options

#### KV Tier Session
| Option | Default | Purpose |
|---|---:|---|
| `store_path` | Empty | Enables cold tier only when non-empty. |
| `session_id` | 0 | Identity shared by store and coordinators. |
| `l1_groups_per_layer` | 0 | Must be at least 1 when enabling the cold tier. |
| `geometry_id` | 0 | Required KV geometry fingerprint. |
| `format_id` | 0 | Required KV numeric-format fingerprint. |
| `blocks_per_group` | `kKvGroupBlocks` | Number of blocks per immutable group. |
| `block_bytes` | 0 | Format-derived block byte size. |
| `max_groups` | 0 | Zero refuses every write. |
| `runs` | Empty | Layout runs making up a block. |
| `async_io` | false | Opt-in Phase C background store worker. |

#### DMA Batch
| Option | Default | Purpose |
|---|---:|---|
| `STRATA_DMA_BATCH` | 0 | Controls batched expert upload behavior. |

#### Expert Cache Elastic VRAM
| Option | Default | Purpose |
|---|---:|---|
| `--vram-elastic` | Off | Enables segmented expert cache. |
| `vram_segment_mib` | 512 | Segment size for virtual-memory reservation. |
| `reserve_mib` | Server-start reserve | Target free VRAM for external programs. |
| `STRATA_UMA_HEADROOM_GIB` | 6 | UMA headroom subtracted from OS-available memory. |

**Section sources**
- [kv_tier_session.hpp:1-117](file://include/strata/core/kv_tier_session.hpp#L1-L117)
- [kv_tier_session.cpp:1-200](file://src/core/kv_tier_session.cpp#L1-L200)
- [dma_batch.hpp:1-125](file://include/strata/core/dma_batch.hpp#L1-L125)
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)

## Dependency Analysis
The main dependency relationships are:

```mermaid
graph LR
    A["Engine / Program"] --> B["KV Stream"]
    B --> C["KvTierSession"]
    C --> D["KvTierCoordinator"]
    D --> E["KvBlockStore"]
    E --> F["KvFileStore"]
    E --> G["Mooncake Transport"]
    A --> H["ExpertCache"]
    H --> I["CUDA VMM"]
    A --> J["DMA Batch Helper"]
```

**Diagram sources**
- [kv_tier_session.hpp:1-117](file://include/strata/core/kv_tier_session.hpp#L1-L117)
- [kv_coordinator.hpp:200-426](file://include/strata/core/kv_coordinator.hpp#L200-L426)
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [dma_batch.hpp:1-125](file://include/strata/core/dma_batch.hpp#L1-L125)

Coupling observations:

- `KvTierSession` owns coordinators and stores but delegates per-group placement and I/O to `KvTierCoordinator`.
- `KvTierCoordinator` depends only on the `KvBlockStore` ABI, not on a specific disk implementation.
- DMA batching is independent of KV tiering; it applies to expert uploads.
- Expert cache elasticity depends on NVIDIA virtual memory APIs and is disabled on HIP builds.
- Placement policy code is deliberately testable and GPU-neutral for controlled comparisons.

**Section sources**
- [kv_tier_session.cpp:1-200](file://src/core/kv_tier_session.cpp#L1-L200)
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)
- [expert_cache.cpp:1-200](file://src/core/expert_cache.cpp#L1-L200)

## Performance Considerations
- **KV L1 size**: Too small causes frequent L2 reads; too large may leave useful KV pages out of VRAM. Tune `l1_groups_per_layer` against observed `l1_hits`, `l1_misses`, `l2_reads`, and `l2_read_failures`.
- **Group size alignment**: KV formats have different blocks-per-group sizes. Misalignment increases page fragmentation and reduces storage efficiency.
- **NVMe endurance**: The operational B550 device is a write-intensive TLC SSD, not 3D XPoint. Avoid unnecessary rewrites and monitor SMART media/data integrity errors.
- **DMA batching benefit**: Batched DMA mainly reduces host submission overhead. Initial measurements show lower submission time but little change in total transfer time.
- **Expert cache elasticity**: Shrinking frees VRAM but forces CPU computation for missing experts; growing restores VRAM speed where the driver allows.
- **Asynchronous KV I/O**: Background I/O improves overlap but requires careful ownership of L1 pins and completion consumption.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide

### KV Tier Does Not Appear to Be Used
Check whether the cold tier is enabled and whether cold reads occurred:

1. Confirm `store_path` is non-empty.
2. Confirm `l1_groups_per_layer` is at least 1.
3. Confirm `geometry_id` and `format_id` are nonzero.
4. Inspect session report output for `l2_reads`, `l2_read_failures`, and `published_groups`.
5. Verify the KV directory contains expected layer files.

**Section sources**
- [kv_tier_session.cpp:1-200](file://src/core/kv_tier_session.cpp#L1-L200)

### Excessive L2 Read Failures
Likely causes:

- Dirty filesystem mount causing read-only behavior.
- Corrupted directory structure under exFAT.
- Stale or mismatched epoch.
- Checksum mismatch indicating corrupted or incompatible groups.

Operational checks include verifying the mounted device identity, SMART health, filesystem cleanliness, and directory ownership.

**Section sources**
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)

### High Submission Overhead with Many Experts
If many independent expert uploads dominate host CPU time:

1. Enable `STRATA_DMA_BATCH=1`.
2. On CUDA 13.4+, try mode 2 for the overlap hint.
3. Expect reduced submission latency, not necessarily higher token throughput.
4. Verify fallback behavior still works on HIP or older CUDA builds.

**Section sources**
- [BATCHED_DMA.md:1-114](file://docs/BATCHED_DMA.md#L1-L114)
- [dma_batch.hpp:1-125](file://include/strata/core/dma_batch.hpp#L1-L125)

### VRAM Reserve Is Not Met After Elastic Resize
Elastic resizing is advisory:

- Shrink stops at the expert-cache floor.
- Grow stops when the driver cannot back another segment.
- The API returns 200 even for partial success; compare `vram_free_mib` with `reserve_mib`.
- After server restart, the reserve is remembered in memory but not persisted to disk.

**Section sources**
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)

### Poor Expert Cache Hit Rate
Possible causes:

- Too few VRAM expert slots.
- Profile built for a different artifact or prompt distribution.
- Global arrival-order admission filling only early layers.
- Working set larger than the cached expert set.

Recommendations:

- Increase expert cache capacity.
- Regenerate the expert profile from representative traces.
- Use per-layer admission.
- Compare placement policies through the control harness before promoting them.

**Section sources**
- [expert_cache.hpp:1-200](file://include/strata/core/expert_cache.hpp#L1-L200)
- [kv_placement.hpp:1-112](file://include/strata/core/kv_placement.hpp#L1-L112)
- [kv_placement.cpp:1-126](file://src/core/kv_placement.cpp#L1-L126)

## Conclusion
Strata’s tiered storage architecture is conservative by design. It does not implement a generic “move anything anywhere” memory manager. Instead, it provides:

- A KV streaming path with L0 VRAM, L1 pinned host RAM, and an L2 immutable NVMe store.
- A coordinator that owns correctness, epochs, group integrity, and L1 eviction.
- A DMA helper that batches independent expert uploads while falling back safely.
- An expert cache that ranks and admits experts into VRAM without automatic eviction.
- Elastic VRAM management for NVIDIA devices to share GPU memory with other programs.

Tuning should start from the documented configuration options, then inspect counters and operational logs. Correctness gates—epochs, checksums, immutable groups, and bounded caches—are more important than raw bandwidth when diagnosing tiered-storage performance problems.