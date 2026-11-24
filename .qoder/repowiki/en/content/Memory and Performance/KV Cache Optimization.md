# KV Cache Optimization

<cite>
**Referenced Files in This Document**
- [KV_PREFETCH.md](file://docs/KV_PREFETCH.md)
- [OPTANE_KV_TIER.md](file://docs/OPTANE_KV_TIER.md)
- [KV_DISAGGREGATION.md](file://docs/KV_DISAGGREGATION.md)
- [kv_coordinator.hpp](file://include/strata/core/kv_coordinator.hpp)
- [kv_placement.hpp](file://include/strata/core/kv_placement.hpp)
- [kv_read_batch.hpp](file://include/strata/core/kv_read_batch.hpp)
- [kv_file_store.hpp](file://include/strata/core/kv_file_store.hpp)
- [kv_file_store.cpp](file://src/core/kv_file_store.cpp)
- [kv_coordinator.cpp](file://src/core/kv_coordinator.cpp)
- [kv_placement.cpp](file://src/core/kv_placement.cpp)
- [foresight_swap.hpp](file://include/strata/core/foresight_swap.hpp)
- [conversation_cache.hpp](file://include/strata/core/conversation_cache.hpp)
- [conversation_file.cpp](file://src/core/conversation_file.cpp)
- [check_kv_coordinator.py](file://scripts/check_kv_coordinator.py)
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
This document explains how Strata’s inference engine optimizes key-value cache behavior for long, streaming conversations. It focuses on:

- Prefetching strategies that anticipate the next token or attention selection and preload relevant context into faster memory tiers.
- Eviction policies for the in-host L1 KV cache, including CLOCK (LRU-style), frequency-based eviction, and a scan policy with full-cache awareness.
- Persistence mechanisms that allow conversation state, including KV pages, to survive process restarts through session files and a cold local KV file store.
- The relationship between context length, batch size, model geometry, and memory consumption across VRAM, pinned host memory, and disk.
- Configuration parameters for tuning prefetch depth, eviction thresholds, asynchronous I/O, cache partitioning, and tier capacity.
- Monitoring guidance for hit rates, cold reads, checksum failures, and cache thrashing, plus recommendations for different workload patterns such as sequential scanning, hot-prefix reuse, and speculative decoding.

The KV optimization is not a single module; it spans documentation, C++ coordinator logic, placement policies, read batching, file-backed storage, foresight swap for expert prefetched data, and persistent conversation snapshots.

## Project Structure
The KV cache optimization is implemented across several layers:

| Layer | Responsibility | Primary Sources |
|---|---|---|
| Architecture contract | Tier goals, block identity, stores, and lifecycle rules | [KV_DISAGGREGATION.md](file://docs/KV_DISAGGREGATION.md) |
| Coordinator | Per-session residency graph, L1 slots, async I/O, counters, and readiness | [kv_coordinator.hpp](file://include/strata/core/kv_coordinator.hpp), [kv_coordinator.cpp](file://src/core/kv_coordinator.cpp) |
| Placement policy | L1 admission and victim selection | [kv_placement.hpp](file://include/strata/core/kv_placement.hpp), [kv_placement.cpp](file://src/core/kv_placement.cpp) |
| Read batching | Group deduplication, priority, deadlines, and bytes accounting | [kv_read_batch.hpp](file://include/strata/core/kv_read_batch.hpp) |
| Cold storage | Immutable group layout, header validation, CRC, and per-group validity | [kv_file_store.hpp](file://include/strata/core/kv_file_store.hpp), [kv_file_store.cpp](file://src/core/kv_file_store.cpp) |
| Prefetch overlap | Streamed KV upload overlap with prefill computation | [KV_PREFETCH.md](file://docs/KV_PREFETCH.md) |
| Fast NVMe tier | Operational constraints, group sizing, health checks, and capacity budgets | [OPTANE_KV_TIER.md](file://docs/OPTANE_KV_TIER.md) |
| Foresight swap | Expert-level prefetch and swap space for speculative workloads | [foresight_swap.hpp](file://include/strata/core/foresight_swap.hpp) |
| Conversation persistence | Saved KV pages, checkpoint parking, and restore contracts | [conversation_cache.hpp](file://include/strata/core/conversation_cache.hpp), [conversation_file.cpp](file://src/core/conversation_file.cpp) |

```mermaid
graph TB
    Docs["Architecture Documentation<br/>KV_PREFETCH.md<br/>OPTANE_KV_TIER.md<br/>KV_DISAGGREGATION.md"]
    Coord["KvTierCoordinator<br/>Residency, eviction, async I/O"]
    Policy["Placement Policy<br/>CLOCK / Frequency / Scan"]
    Batch["KvReadBatch<br/>Deduplication and priority"]
    FileStore["KvFileStore<br/>Local immutable groups"]
    Swap["ForesightSwap<br/>Expert prefetch and swap"]
    Conv["Conversation Cache<br/>Saved KV and checkpoints"]

    Docs --> Coord
    Docs --> Policy
    Docs --> Batch
    Docs --> FileStore
    Docs --> Swap
    Docs --> Conv

    Coord --> Policy
    Coord --> Batch
    Coord --> FileStore
    Swap --> Coord
    Conv --> Coord
```

**Diagram sources**
- [KV_PREFETCH.md:1-57](file://docs/KV_PREFETCH.md#L1-L57)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_placement.hpp:1-112](file://include/strata/core/kv_placement.hpp#L1-L112)
- [kv_read_batch.hpp:1-88](file://include/strata/core/kv_read_batch.hpp#L1-L88)
- [kv_file_store.hpp:1-97](file://include/strata/core/kv_file_store.hpp#L1-L97)
- [foresight_swap.hpp:1-107](file://include/strata/core/foresight_swap.hpp#L1-L107)
- [conversation_cache.hpp:1-200](file://include/strata/core/conversation_cache.hpp#L1-L200)

**Section sources**
- [KV_PREFETCH.md:1-57](file://docs/KV_PREFETCH.md#L1-L57)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)

## Core Components
Strata’s KV optimization is centered on a small set of cohesive components rather than one monolithic cache.

### KvTierCoordinator
The coordinator owns the residency graph for one session, stage, and batch slot. Its responsibilities include:

- Managing pinned L1 slots for cached groups.
- Selecting victims using CLOCK semantics when L1 is full.
- Issuing synchronous or asynchronous reads/writes through `KvBlockStore`.
- Tracking epoch changes during rewind or reset so stale groups are never served.
- Exporting counters for L1 hits, misses, evictions, cold reads, write bytes, checksum errors, and async operation state.

Key implementation characteristics:

- L1 is an array of fixed-size slots sized by `l1_groups`; each slot holds one logical group at a time.
- The open tail group is pinned and cannot be evicted until completion.
- Asynchronous mode uses a worker thread, a queue of operations, and explicit completion states.
- A published group becomes evictable only after the store commit succeeds.

**Section sources**
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_coordinator.cpp:100-200](file://src/core/kv_coordinator.cpp#L100-L200)
- [kv_coordinator.cpp:500-858](file://src/core/kv_coordinator.cpp#L500-L858)

### Placement Policy
The placement policy decides which unpinned group should leave L1 when new groups must be admitted. The supported policies are:

| Policy | Behavior | Best For |
|---|---|---|
| CLOCK | Least recently used unpinned group | Baseline compatibility with the engine’s existing device residency map |
| Frequency | Least frequently used unpinned group | Workloads where some groups are repeatedly scanned while others are rarely reused |
| Scan | Full-pass LRU with scan-awareness | Policies that need complete visibility of cache state before deciding |

The policy interface exposes admit, touch, remove, victim, holds, and size operations. A matched control harness compares candidate policies against CLOCK under deterministic access patterns.

**Section sources**
- [kv_placement.hpp:1-112](file://include/strata/core/kv_placement.hpp#L1-L112)
- [kv_placement.cpp:1-126](file://src/core/kv_placement.cpp#L1-L126)

### KvReadBatch
A read batch is the unit of cold-tier I/O scheduling. It exists because a single token’s attention selection can name many blocks; issuing one request per block would create tiny I/Os that destroy throughput.

Important properties:

- Groups are deduplicated within a batch.
- Batches carry a kind: foreground, prefetch, or migration.
- Foreground batches may have deadlines and must not be starved by prefetch traffic.
- One batch belongs to exactly one layer.
- Requested count vs actual items shows how much deduplication saved.

**Section sources**
- [kv_read_batch.hpp:1-88](file://include/strata/core/kv_read_batch.hpp#L1-L88)

### KvFileStore
The L2 file store implements immutable groups over a local file. It validates:

- Header magic, version, and layout identity.
- Session, layer, geometry, format, and group size consistency.
- 16-byte aligned runs.
- Per-group validity and checksum.

On Windows, POSIX calls are unavailable, so the store refuses operations rather than silently falling back. This makes the feature opt-in and explicit.

**Section sources**
- [kv_file_store.hpp:1-97](file://include/strata/core/kv_file_store.hpp#L1-L97)
- [kv_file_store.cpp:1-200](file://src/core/kv_file_store.cpp#L1-L200)

### ForesightSwap
Foresight swap is an opt-in prefetch and swap mechanism for experts. It maintains per-layer, per-card slots that can hold recently missed experts or predicted experts from router look-ahead.

Key concepts:

- Slots are refilled on a copy stream.
- A slot is reusable only after enough finished verify windows pass.
- Environment variables control slots, budget, admission, depth, and verification.
- Predicted copies do not change routing authority; they only reduce future CPU fallback cost.

**Section sources**
- [foresight_swap.hpp:1-107](file://include/strata/core/foresight_swap.hpp#L1-L107)

### Conversation Cache and Persistence
Conversation persistence saves model state, KV pages, and checkpoints so a conversation can be restored later.

Key elements:

- `ConversationCheckpoint` carries token IDs, image keys, and running buffers.
- `ConversationKv` captures K/V page buffers, scales, pooled data, and geometry metadata.
- `SavedConversation` contains live state, checkpoints, and KV data.
- Session files use a little-endian format v1 with payload limits and geometry validation.
- Layer-split support splits checkpoints across stages but keeps restore contracts explicit.

**Section sources**
- [conversation_cache.hpp:1-200](file://include/strata/core/conversation_cache.hpp#L1-L200)
- [conversation_file.cpp:676-848](file://src/core/conversation_file.cpp#L676-L848)

## Architecture Overview
Strata’s KV cache follows a multi-tier design described in the disaggregated KV architecture document.

```mermaid
flowchart TD
    Start["Attention Selection"] --> Batch["KvReadBatch<br/>Deduplicate and prioritize"]
    Batch --> Coordinator["KvTierCoordinator"]
    Coordinator --> L1{"In L1?"}
    L1 -->|Yes| Hit["Return cached group<br/>Update CLOCK stamp"]
    L1 -->|No| Victim["Select victim<br/>CLOCK eviction"]
    Victim --> Async{"Async I/O enabled?"}
    Async -->|Yes| Submit["Submit read batch<br/>Worker thread"]
    Async -->|No| Load["Load group directly"]
    Submit --> Wait["Wait for completion"]
    Load --> Place["Place into L1 slot"]
    Wait --> Place
    Place --> Store["Optional L2/L3 store"]
    Store --> End["Group ready for attention"]
```

**Diagram sources**
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_coordinator.cpp:552-640](file://src/core/kv_coordinator.cpp#L552-L640)
- [kv_read_batch.hpp:1-88](file://include/strata/core/kv_read_batch.hpp#L1-L88)

At a higher level, the system separates concerns:

- The coordinator owns residency and eviction decisions.
- The placement policy provides a testable abstraction over victim selection.
- The read batch aggregates and prioritizes cold reads.
- The file store provides durable, validated, immutable groups.
- Foresight swap extends prefetch behavior beyond KV pages to expert data.
- Conversation persistence allows KV state to survive restarts.

```mermaid
graph TB
    subgraph "Hot Tier"
        VRAM["VRAM resident pages<br/>Existing CLOCK resolver"]
        L1["Pinned host L1 cache<br/>Bounded group slots"]
    end

    subgraph "Cold Tier"
        L2["Local immutable groups<br/>KvFileStore"]
        L3["Shared store<br/>Optional transport"]
    end

    Coordinator["KvTierCoordinator"] --> VRAM
    Coordinator --> L1
    Coordinator --> L2
    Coordinator --> L3
    Policy["Placement Policy"] --> Coordinator
    Batch["Read Batch"] --> Coordinator
```

**Diagram sources**
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)

## Detailed Component Analysis

### Prefetching Strategies
Prefetching appears in two related forms:

1. **KV prefill overlap**: Overlapping streamed KV uploads with prefill computation so the GPU is not idle waiting for attention layer prefixes.
2. **Expert foresight prefetch**: Using router look-ahead and miss history to copy experts into fast swap slots before they are needed.

#### KV Prefill Overlap
The KV prefetch optimization starts the next attention layer’s upload on a separate stream while the current layer continues computing. It reuses the staging pool and does not allocate another KV buffer.

Operational details:

- Enabled through `STRATA_KV_PREFETCH=1`.
- Uses a release event for the staging pool’s last reader.
- Uses a ready event to order the next attention consumer.
- Early returns drain pending copies before refilling borrowed expert slots.
- Relayout and destruction also drain the stream.

Historical results show prefill time improvements for long contexts, with no meaningful decode speedup. The copies still execute; they are overlapped, not eliminated.

```mermaid
sequenceDiagram
    participant Prefill as "Prefill Compute"
    participant Stream as "Copy Stream"
    participant Staging as "Staging Pool"
    participant Attention as "Next Attention Layer"

    Prefill->>Stream: Start next layer KV upload
    Stream->>Staging: Borrow staging buffer
    Prefill->>Prefill: Continue current layer compute
    Stream-->>Prefill: Upload completes
    Prefill->>Attention: Signal ready
    Attention->>Attention: Use prefetched KV prefix
```

**Diagram sources**
- [KV_PREFETCH.md:1-57](file://docs/KV_PREFETCH.md#L1-L57)

#### Expert Foresight Prefetch
Foresight swap adds a second dimension of anticipation:

- Misses are recorded per expert.
- Router look-ahead predicts experts for the next layer.
- Copies are issued to per-layer, per-card slots.
- A slot becomes usable after enough finished windows pass.
- Verification mode can compare copied data with its source.

Configuration variables include:

| Variable | Meaning | Default or Typical Value |
|---|---|---|
| `STRATA_FS_SLOTS` | Slots per layer and card | Opt-in via environment |
| `STRATA_FS_BUDGET` | Copies per card per finished window | 32 |
| `STRATA_FS_ADMIT` | Recent misses allowed before copying | 1 |
| `STRATA_FS_DEPTH` | Finished-window reuse threshold | 4 |
| `STRATA_FS_AHEAD` | Enable router look-ahead feeding slots | 1 when swap is on |
| `STRATA_FS_VERIFY` | Slow verification mode | Off by default |

**Section sources**
- [KV_PREFETCH.md:1-57](file://docs/KV_PREFETCH.md#L1-L57)
- [foresight_swap.hpp:1-107](file://include/strata/core/foresight_swap.hpp#L1-L107)

### Eviction Policies
Eviction occurs primarily in L1, the pinned host cache that holds immutable groups.

#### CLOCK Eviction
The coordinator’s default victim selection scans L1 slots and selects the least recently used unpinned slot. The open tail group is pinned and protected from eviction.

Complexity:

- Victim search is O(`l1_groups`).
- Touch updates a stamp counter.
- Slot lookup is linear over the fixed-size slot array.

Space complexity:

- One slot per configured L1 group.
- Each slot stores group, layer, epoch, stamp, and pin count.

#### Frequency-Based Eviction
The placement policy replaces recency with read count as the primary eviction key. Recency breaks ties. This favors keeping frequently accessed groups while allowing less-reused groups to leave L1.

Complexity:

- Victim search remains O(`cache_groups`).
- Touch increments a per-group read counter.
- Map lookup is logarithmic in number of tracked groups.

#### Scan Policy
The scan policy represents an LRU strategy with full-cache awareness. The interface supports a full pass over cache state, making it suitable for policies that need global visibility before choosing a victim.

#### When Eviction Is Used
Eviction is triggered when:

- A group must be loaded into L1 and no free slot exists.
- An asynchronous read needs a slot for the destination buffer.
- The placement policy determines the cache is too full to admit the incoming group.

```mermaid
flowchart TD
    NeedSlot["Need L1 slot"] --> Free{"Free slot available?"}
    Free -->|Yes| UseSlot["Use free slot"]
    Free -->|No| FindVictim["Scan unpinned slots"]
    FindVictim --> PinnedTail{"Is tail pinned?"}
    PinnedTail -->|Yes| Protect["Do not evict tail"]
    PinnedTail -->|No| Choose["Choose victim by policy"]
    Choose --> Clear["Clear old group"]
    Clear --> Place["Admit new group"]
    Place --> Update["Update stamps or counts"]
```

**Diagram sources**
- [kv_coordinator.cpp:146-170](file://src/core/kv_coordinator.cpp#L146-L170)
- [kv_placement.cpp:1-126](file://src/core/kv_placement.cpp#L1-L126)

**Section sources**
- [kv_coordinator.cpp:146-170](file://src/core/kv_coordinator.cpp#L146-L170)
- [kv_placement.hpp:1-112](file://include/strata/core/kv_placement.hpp#L1-L112)
- [kv_placement.cpp:1-126](file://src/core/kv_placement.cpp#L1-L126)

### Persistence Mechanisms
Persistence has two complementary roles:

1. **Session files**: Persist conversation state, checkpoints, and KV pages so a conversation can be restored after restart.
2. **Cold KV file store**: Persist immutable KV groups for the cold tier.

#### Session-Level Persistence
Session persistence includes:

- Model geometry and configuration identity.
- Live checkpoint state.
- Saved checkpoints.
- KV pages for main and draft layers.
- Layer-split stage images.
- Payload size limits and per-layer KV byte limits.

Restore validates:

- Geometry compatibility.
- Layer range compatibility.
- KV header counts and payload bounds.
- Little-endian format assumptions.

#### Cold KV File Store Persistence
The cold tier persists immutable groups:

- A fixed header identifies session, layer, geometry, format, and group size.
- Entries track validity, epoch, checksum, and write time.
- A group is written whole; validity is committed after durability.
- Reads reject absent, invalid, or mismatched checksum groups.
- Rewind and reset invalidate published keys so stale epochs cannot be served.

```mermaid
stateDiagram-v2
    [*] --> Appending
    Appending --> Published : "Group completed"
    Published --> Evictable : "Store commit succeeds"
    Evictable --> Loaded : "Read into L1"
    Loaded --> Evictable : "Tail released"
    Published --> Invalidated : "Rewind or reset"
    Invalidated --> [*]
```

**Diagram sources**
- [kv_coordinator.cpp:332-364](file://src/core/kv_coordinator.cpp#L332-L364)
- [kv_file_store.cpp:120-200](file://src/core/kv_file_store.cpp#L120-L200)

**Section sources**
- [conversation_cache.hpp:1-200](file://include/strata/core/conversation_cache.hpp#L1-L200)
- [conversation_file.cpp:676-848](file://src/core/conversation_file.cpp#L676-L848)
- [kv_file_store.hpp:1-97](file://include/strata/core/kv_file_store.hpp#L1-L97)
- [kv_file_store.cpp:1-200](file://src/core/kv_file_store.cpp#L1-L200)

### Context Length, Batch Size, and Memory Consumption
Memory usage depends on more than just context length.

Primary factors:

| Factor | Effect |
|---|---|
| Context length | Increases the number of KV cells and therefore total KV payload |
| Batch size | Increases concurrent active sessions, each with its own L1 slots and possibly pinned tails |
| Model geometry | Determines heads, head dimensions, pooled rows, and page sizes |
| KV format | Changes bytes per cell and bytes per group |
| L1 cache size | Controls how many groups stay in pinned host memory |
| Cold tier capacity | Bounds local disk storage for immutable groups |
| Layer split | Can multiply retained state across stages |

The cold tier documents example payloads across formats and context lengths, emphasizing that these are payload arithmetic figures, not measured allocations. The engine’s own pinned allocation differs from raw payload size.

For very long agentic sessions, the target envelope is hundreds of thousands of KV cells, with hot VRAM, bounded pinned host RAM, and a cold tail on fast NVMe or a shared store.

**Section sources**
- [OPTANE_KV_TIER.md:120-176](file://docs/OPTANE_KV_TIER.md#L120-L176)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [conversation_cache.hpp:120-200](file://include/strata/core/conversation_cache.hpp#L120-L200)

### Configuration Parameters
The following table summarizes observable configuration points for tuning KV cache behavior.

| Parameter or Setting | Scope | Purpose | Notes |
|---|---|---|---|
| `STRATA_KV_PREFETCH=1` | Prefill pipeline | Enable streamed KV upload overlap with prefill | Off by default |
| `STRATA_FS_SLOTS` | Foresight swap | Number of expert swap slots per layer and card | Opt-in |
| `STRATA_FS_BUDGET` | Foresight swap | Copies per card per finished window | Default 32 |
| `STRATA_FS_ADMIT` | Foresight swap | Admission threshold based on recent misses | Default 1 |
| `STRATA_FS_DEPTH` | Foresight swap | Finished-window reuse threshold | Default 4 |
| `STRATA_FS_AHEAD` | Foresight swap | Enable router look-ahead feeding | Default 1 when swap is on |
| `STRATA_FS_VERIFY` | Foresight swap | Slow correctness verification | Test mode |
| `--kv-resident` | Engine | Controls VRAM resident KV page slots | Existing hot tier mechanism |
| `--kv-tier-l1` | Cold tier | L1 group cache bound per QSA layer | Separate from device memory |
| `--kv-tier` | Cold tier | Path for cold KV disk tier | Derived state directory |
| `--pipeline-windows` | Foresight swap | Limits in-flight windows | Affects slot reuse timing |
| `l1_groups` | Coordinator | Number of L1 group slots | Configured via coordinator options |
| `async_io` | Coordinator | Enable background I/O worker | Requires workers |
| `async_workers` | Coordinator | Background worker thread count | Defaults to 1 when async is enabled |

**Section sources**
- [KV_PREFETCH.md:10-20](file://docs/KV_PREFETCH.md#L10-L20)
- [OPTANE_KV_TIER.md:100-176](file://docs/OPTANE_KV_TIER.md#L100-L176)
- [kv_coordinator.cpp:101-108](file://src/core/kv_coordinator.cpp#L101-L108)
- [foresight_swap.hpp:1-107](file://include/strata/core/foresight_swap.hpp#L1-L107)

## Dependency Analysis
The KV subsystem has clear dependency boundaries:

```mermaid
graph LR
    Placement["Placement Policy"] --> Coordinator["KvTierCoordinator"]
    Batch["KvReadBatch"] --> Coordinator
    FileStore["KvFileStore"] --> Coordinator
    Mooncake["Mooncake Store"] --> Coordinator
    Swap["ForesightSwap"] --> Coordinator
    Conversation["Conversation Cache"] --> Coordinator
```

**Diagram sources**
- [kv_placement.hpp:1-112](file://include/strata/core/kv_placement.hpp#L1-L112)
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_read_batch.hpp:1-88](file://include/strata/core/kv_read_batch.hpp#L1-L88)
- [kv_file_store.hpp:1-97](file://include/strata/core/kv_file_store.hpp#L1-L97)
- [foresight_swap.hpp:1-107](file://include/strata/core/foresight_swap.hpp#L1-L107)
- [conversation_cache.hpp:1-200](file://include/strata/core/conversation_cache.hpp#L1-L200)

Coupling and cohesion observations:

- The coordinator is the central hub for residency and I/O, increasing coupling but improving cohesion around KV lifecycle.
- Placement policy is deliberately abstracted so candidates can be tested without GPU involvement.
- Read batching isolates I/O aggregation from eviction logic.
- File store encapsulates layout, validation, and durability concerns.
- Foresight swap depends on routing and expert source information but communicates with the broader engine through well-defined methods.
- Conversation cache and cold KV store are complementary: one persists runnable state, the other persists cold KV groups.

Potential circular dependencies are avoided by keeping headers minimal and relying on forward declarations where possible, especially in the engine-neutral coordinator design.

**Section sources**
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_placement.hpp:1-112](file://include/strata/core/kv_placement.hpp#L1-L112)
- [kv_read_batch.hpp:1-88](file://include/strata/core/kv_read_batch.hpp#L1-L88)

## Performance Considerations

### Hit Rate Monitoring
Monitor these coordinator counters:

| Counter | Interpretation |
|---|---|
| `l1_hits` | Groups already in L1 |
| `l1_misses` | Groups not found in L1 |
| `l1_evictions` | Groups removed from L1 |
| `l2_reads` | Cold reads issued to the store |
| `l2_read_failures` | Failed cold reads |
| `l2_write_bytes` | Bytes written to cold tier |
| `l2_read_bytes` | Bytes attempted to read from cold tier |
| `checksum_errors` | Groups rejected due to checksum mismatch |
| `readiness_waits` | Waits caused by background I/O not being ready |
| `async_reads_submitted` | Background reads queued |
| `async_writes_submitted` | Background writes queued |
| `async_cancellations` | Cancelled reads |
| `published_groups` | Successfully published immutable groups |

A high miss rate with high eviction rate suggests L1 is too small for the working set. A rising `l2_read_failures` count indicates backend or filesystem issues. Rising `checksum_errors` indicates data corruption or layout mismatch.

### Thrashing Detection
Cache thrashing typically looks like:

- High `l1_evictions`.
- High `l1_misses`.
- Low effective hit rate.
- High cold read volume.
- Frequent readiness waits.

Thrashing causes can include:

- L1 cache too small for the active context window.
- Random access pattern instead of sequential scanning.
- Too many concurrent sessions sharing limited L1 slots.
- Aggressive prefetch generating competing reads.
- Hot-prefix reuse with insufficient L1 retention.

### Optimizing for Conversation Patterns
| Pattern | Recommendation |
|---|---|
| Sequential long-context scan | Favor CLOCK policy; ensure L1 covers the hot suffix and recent prefix |
| Repeated short prompts branching from a common prefix | Increase L1 retention for shared prefix groups; consider pinned prefixes if supported by conversation cache |
| Speculative decoding with multiple drafts | Tune foresight swap budget and depth; enable look-ahead if experts dominate latency |
| Mixed short and long sessions | Reduce per-process concurrency or isolate sessions to avoid L1 contention |
| Long agentic coding sessions | Use cold tier with appropriate group sizing; monitor L1 and disk capacity separately |

### Throughput and Latency Trade-offs
- Prefetch reduces prefill wait time but does not eliminate copies.
- Asynchronous I/O improves overlap but introduces readiness waits and worker coordination overhead.
- Larger L1 improves hit rate but increases pinned host memory.
- Larger cold tier reduces cold reads but consumes disk capacity and endurance budget.
- Foreground reads must not be starved by prefetch or migration traffic.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide

### Symptom: High Cold Read Volume
Likely causes:

- L1 too small.
- Working set larger than cache.
- Access pattern skips L1-friendly regions.
- Excessive session concurrency.

Actions:

- Increase `l1_groups`.
- Reduce batch concurrency.
- Prefer sequential access patterns.
- Measure placement policy differences using the control harness.

**Section sources**
- [kv_placement.cpp:60-126](file://src/core/kv_placement.cpp#L60-L126)
- [kv_coordinator.cpp:552-640](file://src/core/kv_coordinator.cpp#L552-L640)

### Symptom: Checksum Failures
Likely causes:

- Corrupted file store entries.
- Inconsistent layout or geometry.
- Unclean filesystem unmount.
- Cross-process directory sharing.

Actions:

- Verify the cold tier mount and filesystem health.
- Confirm the correct device path and serial.
- Ensure one engine process owns one tier directory.
- Review group validity and checksum error counters.

**Section sources**
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)
- [kv_file_store.cpp:120-200](file://src/core/kv_file_store.cpp#L120-L200)
- [kv_coordinator.cpp:332-364](file://src/core/kv_coordinator.cpp#L332-L364)

### Symptom: Prefetch Does Not Improve Latency
Likely causes:

- Prefetch disabled.
- Short context where overlap gain is negligible.
- Decode path bottleneck unrelated to KV upload.
- Missing CUDA/HIP validation on non-tested platforms.

Actions:

- Enable `STRATA_KV_PREFETCH=1`.
- Profile prefill vs decode phases.
- Validate on the intended hardware stack.

**Section sources**
- [KV_PREFETCH.md:1-57](file://docs/KV_PREFETCH.md#L1-L57)

### Symptom: Session Restore Fails After Restart
Likely causes:

- Geometry mismatch.
- Layer range mismatch.
- Invalid KV payload length.
- Non-little-endian platform assumptions.

Actions:

- Compare saved geometry and runtime geometry.
- Validate payload limits and counts.
- Avoid mixing incompatible engine versions or models.

**Section sources**
- [conversation_file.cpp:765-848](file://src/core/conversation_file.cpp#L765-L848)

### Validation and Testing
The repository includes a script that builds and runs KV coordinator tests, including:

- Coordinator contract tests.
- Tier session tests.
- File store tests.
- Graph tests.
- Read batch tests.
- Mooncake store tests.
- Placement tests.
- Failure injection tests.

Run this script to validate the KV subsystem in isolation.

**Section sources**
- [check_kv_coordinator.py:1-70](file://scripts/check_kv_coordinator.py#L1-L70)

## Conclusion
Strata’s KV cache optimization is a layered system designed for long, streaming conversations. It separates residency management, eviction policy, I/O batching, cold storage, and persistence into distinct components with clear contracts.

Key takeaways:

- Prefetching operates at both the KV prefill overlap and expert foresight levels.
- Eviction defaults to CLOCK semantics, with frequency and scan policies available for controlled comparison.
- Persistence covers both runnable conversation state and immutable cold KV groups.
- Memory consumption depends on context length, batch size, model geometry, KV format, and tier capacities.
- Monitoring counters provide direct signals for hit rates, cold reads, evictions, and failures.
- Thrashing is best addressed by aligning L1 size, access patterns, and concurrency with workload characteristics.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### KV Block Key Identity
A logical KV group is identified by:

| Field | Meaning |
|---|---|
| `session_id` | Conversation identity |
| `geometry_id` | Model KV geometry fingerprint |
| `format_id` | Numeric format fingerprint |
| `layer` | QSA layer ordinal |
| `group` | Group index inside the layer |
| `epoch` | Rewind/reset epoch |

An epoch change prevents stale groups from being served as current data.

**Section sources**
- [kv_coordinator.hpp:1-100](file://include/strata/core/kv_coordinator.hpp#L1-L100)

### KV Tier Counters Reference
| Counter | Description |
|---|---|
| `l1_hits` | L1 cache hits |
| `l1_misses` | L1 cache misses |
| `l1_evictions` | L1 evictions |
| `l2_reads` | Cold reads issued |
| `l2_read_failures` | Failed cold reads |
| `l2_write_bytes` | Bytes written to L2 |
| `l2_read_bytes` | Bytes requested from L2 |
| `l3_reads` | Shared store reads |
| `l3_write_bytes` | Shared store write bytes |
| `engine_host_restores` | Cold groups restored into engine host memory |
| `published_groups` | Completed immutable groups |
| `checksum_errors` | Groups rejected due to checksum mismatch |
| `readiness_waits` | Waits for background I/O readiness |
| `async_reads_submitted` | Background reads queued |
| `async_writes_submitted` | Background writes queued |
| `async_cancellations` | Cancelled background reads |

**Section sources**
- [kv_coordinator.hpp:100-200](file://include/strata/core/kv_coordinator.hpp#L100-L200)