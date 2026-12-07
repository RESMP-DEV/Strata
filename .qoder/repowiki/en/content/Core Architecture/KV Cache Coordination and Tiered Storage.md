# KV Cache Coordination and Tiered Storage

<cite>
**Referenced Files in This Document**
- [kv_coordinator.hpp](file://include/strata/core/kv_coordinator.hpp)
- [kv_coordinator.cpp](file://src/core/kv_coordinator.cpp)
- [kv_mooncake_store.hpp](file://include/strata/core/kv_mooncake_store.hpp)
- [kv_mooncake_store.cpp](file://src/core/kv_mooncake_store.cpp)
- [kv_file_store.hpp](file://include/strata/core/kv_file_store.hpp)
- [kv_file_store.cpp](file://src/core/kv_file_store.cpp)
- [kv_read_batch.hpp](file://include/strata/core/kv_read_batch.hpp)
- [KV_DISAGGREGATION.md](file://docs/KV_DISAGGREGATION.md)
- [OPTANE_KV_TIER.md](file://docs/OPTANE_KV_TIER.md)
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
This document explains Strata’s KV cache coordination and tiered storage system. It covers how logical KV blocks are identified, how the coordinator manages placement across VRAM, pinned host RAM, local NVMe, and a shared remote store, and how data integrity is enforced through checksums and epoch-based invalidation. It also documents batched reads, prefetching, eviction policies, error handling for corrupt entries, and performance considerations.

The KV system treats KV payload bytes as opaque data owned by Strata; the underlying transports move bytes under keys that carry session identity, model geometry, numeric format, layer, group index, and epoch. The coordinator owns residency, readiness, and consistency, while stores implement the `KvBlockStore` ABI.

## Project Structure
The KV coordination and storage logic lives primarily in the core headers and sources, with supporting documentation:

- Core API and state machine: `include/strata/core/kv_coordinator.hpp`, `src/core/kv_coordinator.cpp`
- Local immutable file store: `include/strata/core/kv_file_store.hpp`, `src/core/kv_file_store.cpp`
- Shared transport adapter and test pool: `include/strata/core/kv_mooncake_store.hpp`, `src/core/kv_mooncake_store.cpp`
- Batched read scheduling unit: `include/strata/core/kv_read_batch.hpp`
- Architecture contract: `docs/KV_DISAGGREGATION.md`
- Operational guidance for the fast NVMe tier: `docs/OPTANE_KV_TIER.md`

```mermaid
graph TB
    Coordinator["KvTierCoordinator<br/>Residency, epochs, L1 cache"] --> StoreABI["KvBlockStore ABI"]
    StoreABI --> FileStore["KvFileStore<br/>Local immutable groups"]
    StoreABI --> MooncakeStore["KvMooncakeStore<br/>Shared transport adapter"]
    MooncakeStore --> PoolTransport["KvMooncakePoolTransport<br/>In-process pool reference"]
    MemoryStore["KvMemoryStore<br/>Test and reference store"] --> StoreABI
    ReadBatch["KvReadBatch<br/>Deduplicated group reads"] --> Coordinator
```

**Diagram sources**
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_coordinator.cpp:1-200](file://src/core/kv_coordinator.cpp#L1-L200)
- [kv_file_store.hpp:1-97](file://include/strata/core/kv_file_store.hpp#L1-L97)
- [kv_mooncake_store.hpp:1-169](file://include/strata/core/kv_mooncake_store.hpp#L1-L169)
- [kv_read_batch.hpp:1-88](file://include/strata/core/kv_read_batch.hpp#L1-L88)

**Section sources**
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_mooncake_store.hpp:1-169](file://include/strata/core/kv_mooncake_store.hpp#L1-L169)
- [kv_file_store.hpp:1-97](file://include/strata/core/kv_file_store.hpp#L1-L97)
- [kv_read_batch.hpp:1-88](file://include/strata/core/kv_read_batch.hpp#L1-L88)
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)

## Core Components
The KV system is built around five main components:

| Component | Role | Key responsibilities |
|---|---|---|
| `KvBlockKey` | Immutable group identity | Identifies one KV group by session, geometry, format, layer, group, and epoch |
| `KvTierCoordinator` | Placement and consistency manager | Owns L1 slots, issues store reads/writes, enforces epoch rules, tracks counters |
| `KvBlockStore` | Abstract storage interface | `contains`, `get`, `put`, `invalidate` over opaque group payloads |
| `KvFileStore` | Local immutable file tier | Fixed-layout file, group directory, payload checksum, atomic valid markers |
| `KvMooncakeStore` | Shared/remote tier adapter | Object key generation, quota, transport abstraction, checksum verification |
| `KvReadBatch` | Batched cold-tier reads | Deduplicates groups, carries priority and deadlines |

**Section sources**
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_file_store.hpp:1-97](file://include/strata/core/kv_file_store.hpp#L1-L97)
- [kv_mooncake_store.hpp:1-169](file://include/strata/core/kv_mooncake_store.hpp#L1-L169)
- [kv_read_batch.hpp:1-88](file://include/strata/core/kv_read_batch.hpp#L1-L88)

## Architecture Overview
The KV tiers follow a layered residency model:

- **L0 VRAM hot window**: Existing page-slot resolver remains the fast path.
- **L1 pinned host cache**: Bounded set of group-sized slots with CLOCK-like eviction and pinning for the open tail.
- **L2 local immutable store**: Fixed-layout file storing whole groups atomically with checksums.
- **L3 shared/remote store**: Optional Mooncake-compatible transport; the current in-process reference uses `KvMooncakePoolTransport`.

```mermaid
flowchart TD
    Start["Engine requests or writes KV block"] --> CoordinatorCheck["KvTierCoordinator checks L1 slot"]
    CoordinatorCheck --> InL1{"Group in L1?"}
    InL1 -->|Yes| UseL1["Use L1 bytes"]
    InL1 -->|No| BuildKey["Build KvBlockKey<br/>session_id, geometry_id, format_id, layer, group, epoch"]
    BuildKey --> SubmitRead["Submit or issue store read"]
    SubmitRead --> LoadGroup["Load group into free L1 slot"]
    LoadGroup --> EvictVictim{"Free slot available?"}
    EvictVictim -->|No| Eviction["Evict least-recently-used unpinned slot"]
    Eviction --> LoadGroup
    EvictVictim -->|Yes| VerifyChecksum["Verify payload checksum"]
    VerifyChecksum --> Valid{"Checksum matches?"}
    Valid -->|No| Error["Return failure and increment checksum_errors"]
    Valid -->|Yes| Ready["Group ready in L1"]
    UseL1 --> End["Resolve to VRAM or continue computation"]
    Ready --> End
    Error --> End
```

**Diagram sources**
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)
- [kv_coordinator.hpp:200-426](file://include/strata/core/kv_coordinator.hpp#L200-L426)

**Section sources**
- [KV_DISAGGREGATION.md:1-200](file://docs/KV_DISAGGREGATION.md#L1-L200)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)

## Detailed Component Analysis

### KvBlockKey and Key Generation
`KvBlockKey` identifies an immutable KV group. Its equality includes all six fields, ensuring stale epochs never reinterpret old bytes. The coordinator builds this key from:

- `session_id`: distinguishes independent sessions.
- `geometry_id`: fingerprint of the K/V geometry.
- `format_id`: fingerprint of the numeric layout (e.g., fp16, int8, q4_0, K8V4).
- `layer`: QSA layer ordinal.
- `group`: group index inside the layer.
- `epoch`: advanced on rewind/reset so older keys become unreachable.

There are two related string representations:

| Representation | Purpose | Format |
|---|---|---|
| `key_string` | Human-readable/logical key used internally by the memory store and tests | `session_id/geometry_id/format_id/layer/group/epoch` |
| `object_key` | Transport-level object key for the shared store | `strata-kv/session_id/geometry_id/format_id/layer/group/epoch` |

The difference matters: `object_key` is what the shared transport stores and retrieves, while `key_string` is a simpler internal identifier. Both include epoch, which is the primary defense against serving stale data after a reset or rewind.

```mermaid
classDiagram
    class KvBlockKey {
        +uint64_t session_id
        +uint64_t geometry_id
        +uint64_t format_id
        +int32_t layer
        +int32_t group
        +uint32_t epoch
        +operator==()
    }

    class KvTierCoordinator {
        +operation_key(layer, group) KvBlockKey
        +published_keys() vector~KvBlockKey~
    }

    class KvMooncakeStore {
        +object_key(key) string
    }

    KvTierCoordinator --> KvBlockKey : "builds"
    KvMooncakeStore --> KvBlockKey : "maps to object key"
```

**Diagram sources**
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_mooncake_store.hpp:1-169](file://include/strata/core/kv_mooncake_store.hpp#L1-L169)
- [kv_coordinator.cpp:1-200](file://src/core/kv_coordinator.cpp#L1-L200)
- [kv_mooncake_store.cpp:1-200](file://src/core/kv_mooncake_store.cpp#L1-L200)

**Section sources**
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_coordinator.cpp:1-200](file://src/core/kv_coordinator.cpp#L1-L200)
- [kv_mooncake_store.hpp:1-169](file://include/strata/core/kv_mooncake_store.hpp#L1-L169)
- [kv_mooncake_store.cpp:1-200](file://src/core/kv_mooncake_store.cpp#L1-L200)

### KvMemoryStore: Checksum Verification, Corruption Detection, and Payload Validation
`KvMemoryStore` is both the reference implementation of `KvBlockStore` and a test double. Its validation pipeline is strict:

1. **Presence check**: If the key is absent, the request fails.
2. **Corruption flag check**: A group marked corrupt or targeted by the test harness is refused.
3. **Payload checksum verification**: The stored payload is hashed using the single shared `kv_payload_checksum` function and compared with the stored checksum.
4. **Destination validation**: The destination pointer and byte count must be valid.
5. **Bounds validation**: The requested offset plus bytes must not exceed the payload size.
6. **Copy**: Only after all checks does it copy bytes into the caller’s buffer.

This design ensures that a corrupted entry is never silently returned as zero-filled or partially valid data. The same checksum function is exposed in multiple places so writers and readers agree on “the same bytes.”

```mermaid
flowchart TD
    GetStart["KvMemoryStore.get(request)"] --> Lookup["Lookup key"]
    Lookup --> Found{"Found?"}
    Found -->|No| Absent["Return 'absent' error"]
    Found -->|Yes| CorruptCheck["Check corrupt flag"]
    CorruptCheck --> Corrupt{"Marked corrupt?"}
    Corrupt -->|Yes| ChecksumMismatch["Return checksum mismatch"]
    Corrupt -->|No| ComputeChecksum["Compute payload checksum"]
    ComputeChecksum --> Match{"Matches stored checksum?"}
    Match -->|No| ChecksumMismatch
    Match -->|Yes| ValidateRequest["Validate dst and bytes"]
    ValidateRequest --> Bounds{"Offset + bytes <= payload?"}
    Bounds -->|No| BoundsError["Return bounds error"]
    Bounds -->|Yes| Copy["Copy payload slice"]
    Copy --> Success["Return success"]
```

**Diagram sources**
- [kv_coordinator.cpp:1-200](file://src/core/kv_coordinator.cpp#L1-L200)
- [kv_coordinator.hpp:200-426](file://include/strata/core/kv_coordinator.hpp#L200-L426)

**Section sources**
- [kv_coordinator.cpp:1-200](file://src/core/kv_coordinator.cpp#L1-L200)
- [kv_coordinator.hpp:200-426](file://include/strata/core/kv_coordinator.hpp#L200-L426)

### KvFileStore: Local Immutable Group Storage
`KvFileStore` implements the local L2 tier. Its important properties are:

- **Immutable groups**: A group is written whole, and its valid marker is committed only after the payload is durable.
- **Fixed header**: The header defines session identity, layer, geometry, format, block runs, group size, max groups, offsets, and checksum.
- **Identity enforcement**: A store created for one session, geometry, and format refuses keys outside that identity.
- **Atomicity guarantee**: A reader never sees a torn group; an unset marker or bad checksum means ABSENT, not garbage.
- **16-byte aligned runs**: Direct transfers need no padding.
- **Platform limitation**: On Windows, POSIX calls are unavailable, so every operation is refused rather than compiling unsafe paths.

The file layout is conceptually:

| Region | Content |
|---|---|
| Header | Magic, version, identity, layout, offsets, total group count |
| Entry table | Fixed-size entries per group, including valid bit, epoch, and payload checksum |
| Payload area | Groups written in layout order |

**Section sources**
- [kv_file_store.hpp:1-97](file://include/strata/core/kv_file_store.hpp#L1-L97)
- [kv_file_store.cpp:1-200](file://src/core/kv_file_store.cpp#L1-L200)

### KvMooncakeStore: Shared/Remote Tier Adapter
`KvMooncakeStore` adapts Strata’s KV semantics to a transport that moves opaque bytes. It owns:

- **Object key generation**: Maps `KvBlockKey` to a transport-level key.
- **Identity filtering**: Refuses keys whose session, geometry, format, or layer do not match options.
- **Quota management**: Tracks used bytes and can refuse admissions when quotas are exceeded.
- **Checksum verification**: Uses the shared checksum function so corruption is detected at the boundary between Strata and the transport.
- **Transport abstraction**: Works with a real Mooncake client or an in-process transport such as `KvMemoryTransport` and `KvMooncakePoolTransport`.

`KvMooncakePoolTransport` provides reference pool semantics:

- One quota and one eviction order across every object identity.
- Least-stamp LRU eviction when byte or object quotas are exceeded.
- Refusal if an incoming object exceeds the quota alone.
- Refusal if an existing immutable object is replaced with different bytes.

```mermaid
classDiagram
    class KvBlockStore {
        <<interface>>
        +contains(key) bool
        +get(request) bool
        +put(put_request) bool
        +invalidate(key) bool
    }

    class KvMemoryStore
    class KvFileStore
    class KvMooncakeStore

    class KvSharedTransport {
        <<interface>>
        +put(key, data, bytes) bool
        +get(key, out) bool
        +remove(key) bool
        +has(key) bool
    }

    class KvMemoryTransport
    class KvMooncakePoolTransport

    KvMemoryStore --|> KvBlockStore
    KvFileStore --|> KvBlockStore
    KvMooncakeStore --|> KvBlockStore
    KvMooncakeStore --> KvSharedTransport
    KvMemoryTransport ..|> KvSharedTransport
    KvMooncakePoolTransport ..|> KvSharedTransport
```

**Diagram sources**
- [kv_coordinator.hpp:200-426](file://include/strata/core/kv_coordinator.hpp#L200-L426)
- [kv_file_store.hpp:1-97](file://include/strata/core/kv_file_store.hpp#L1-L97)
- [kv_mooncake_store.hpp:1-169](file://include/strata/core/kv_mooncake_store.hpp#L1-L169)

**Section sources**
- [kv_mooncake_store.hpp:1-169](file://include/strata/core/kv_mooncake_store.hpp#L1-L169)
- [kv_mooncake_store.cpp:1-200](file://src/core/kv_mooncake_store.cpp#L1-L200)

### KvTierCoordinator: Placement, Load Balancing, and Consistency
The coordinator is the only component allowed to move a logical block between tiers. Its main responsibilities are:

- **L1 ownership**: Size, own, and evict pinned host slots.
- **Store I/O**: Issue L2/L3 reads and writes through `KvBlockStore`.
- **Readiness**: Ensure a group is whole before publishing and readable before use.
- **Epoch consistency**: Advance epoch on rewind/reset and invalidate published keys so stale data cannot be served.
- **Observability**: Export counters for hits, misses, failures, checksum errors, async operations, and cold-tier usage.

#### L1 Eviction Policy
The L1 cache uses a flat LRU over groups:

- Pinned slots are the open tail and are never evicted.
- Unpinned slots are candidates.
- The victim is the least recently used unpinned slot.
- If every slot is pinned, allocation fails.
- When a slot is reused, any previous group is counted as an L1 eviction.

```mermaid
flowchart TD
    SlotSearch["Find slot for layer+group+epoch"] --> Found{"Slot found?"}
    Found -->|Yes| Touch["Touch timestamp"]
    Found -->|No| Victim["Find least-recently-used unpinned slot"]
    Victim --> Free{"Free slot?"}
    Free -->|No| PinnedFull["Every slot pinned"]
    Free -->|Yes| ClearSlot["Clear old group if present"]
    ClearSlot --> PinTail["Pin if needed"]
    PinnedFull --> Fail["Allocation fails"]
    Touch --> Done["Ready"]
    PinTail --> Done
```

**Diagram sources**
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)
- [kv_coordinator.hpp:200-426](file://include/strata/core/kv_coordinator.hpp#L200-L426)

#### Write Path and Publishing
The write path separates block completion from group publication:

1. `append` pins the open tail group in L1.
2. `write_block` writes block bytes into the L1 slot.
3. `complete` marks a block complete.
4. When all blocks in a group are complete, the group is serialized, checksummed, and submitted to the store.
5. After successful publication, the group becomes evictable.

```mermaid
sequenceDiagram
    participant Engine as "Engine"
    participant Coordinator as "KvTierCoordinator"
    participant Store as "KvBlockStore"

    Engine->>Coordinator: append(layer, block)
    Coordinator->>Coordinator: pin L1 slot for tail group
    Engine->>Coordinator: write_block(layer, block, data)
    Engine->>Coordinator: complete(layer, block)
    Coordinator->>Coordinator: check group whole
    Coordinator->>Store: put(group_bytes, checksum)
    Store-->>Coordinator: success/failure
    Coordinator->>Coordinator: unpin and mark evictable
```

**Diagram sources**
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)
- [kv_coordinator.hpp:200-426](file://include/strata/core/kv_coordinator.hpp#L200-L426)

#### Read Path, Prefetching, and Batched Reads
A read first checks L1. On miss, it selects a victim slot, loads the group from the store, verifies the checksum, and installs it in L1.

`KvReadBatch` collects attention selection blocks, deduplicates them, and issues one request per group. It supports three priorities:

| Priority | Meaning |
|---|---|
| `kForeground` | Selection the attention is waiting for |
| `kPrefetch` | Next expected group, read ahead |
| `kMigration` | Group moving between local and shared stores |

```mermaid
sequenceDiagram
    participant Resolver as "Resolver"
    participant Batch as "KvReadBatch"
    participant Coordinator as "KvTierCoordinator"
    participant Store as "KvBlockStore"

    Resolver->>Batch: add(layer, group, slot)
    Batch->>Batch: deduplicate groups
    Resolver->>Coordinator: submit_read(batch)
    Coordinator->>Coordinator: reserve L1 slots
    loop Missing groups
        Coordinator->>Store: get(group, checksum)
        Store-->>Coordinator: payload or error
    end
    Coordinator->>Resolver: wait_read(operation)
```

**Diagram sources**
- [kv_read_batch.hpp:1-88](file://include/strata/core/kv_read_batch.hpp#L1-L88)
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)

**Section sources**
- [kv_coordinator.hpp:200-426](file://include/strata/core/kv_coordinator.hpp#L200-L426)
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)
- [kv_read_batch.hpp:1-88](file://include/strata/core/kv_read_batch.hpp#L1-L88)

### Data Movement Between Tiers Under Memory Pressure
Data movement is driven by L1 capacity pressure and explicit store operations:

- **L1 full during append/write**: The coordinator evicts the least-recently-used unpinned slot.
- **L1 full during read**: The coordinator evicts a victim slot before loading the requested group.
- **Group published**: Once a group passes through the store, it can be evicted from L1 because persistence is provided by L2/L3.
- **Shared store quota pressure**: `KvMooncakePoolTransport` evicts the oldest stamp until quotas allow admission; objects larger than the quota are refused outright.

The operational documentation clarifies that the fast NVMe tier is bounded by both the coordinator’s L1 group cache and device capacity. A full device fails writes, while a full host cache mainly reduces throughput.

**Section sources**
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)
- [kv_mooncake_store.cpp:1-200](file://src/core/kv_mooncake_store.cpp#L1-L200)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)

### KV Operations Examples

#### Successful Group Write
1. Build `KvBlockKey` from session, geometry, format, layer, group, and epoch.
2. Append the final block to pin the group in L1.
3. Write each block into the L1 slot.
4. Complete blocks until the group is whole.
5. Publish the group to the store with the group checksum.
6. Unpin the slot so it becomes evictable.

#### Successful Group Read
1. Check whether the group is already in L1.
2. If absent, select a victim slot.
3. Request the group from the store with the expected checksum.
4. Verify the payload checksum.
5. Install the group in L1.
6. Resolve to VRAM.

#### Corrupt Entry Handling
- `KvMemoryStore` refuses a group whose computed checksum differs from the stored checksum.
- `KvFileStore` treats a bad checksum or unset valid marker as ABSENT.
- The coordinator increments checksum-related counters when a store reports a checksum problem.
- A refused group is a performance event because the KV tier is derived state; it should not be treated as a wrong answer.

**Section sources**
- [kv_coordinator.cpp:1-200](file://src/core/kv_coordinator.cpp#L1-L200)
- [kv_file_store.hpp:1-97](file://include/strata/core/kv_file_store.hpp#L1-L97)
- [kv_file_store.cpp:1-200](file://src/core/kv_file_store.cpp#L1-L200)

## Dependency Analysis
The dependencies form a clear separation between policy and storage:

- `KvTierCoordinator` depends on `KvBlockStore`, but not directly on file or network implementations.
- `KvFileStore` depends on the coordinator’s type definitions and the shared checksum function.
- `KvMooncakeStore` depends on `KvSharedTransport`, allowing it to work with in-process or cross-host transports.
- `KvReadBatch` depends on the coordinator types and is consumed by the coordinator’s batch submission path.

```mermaid
graph LR
    KVCoord["kv_coordinator.hpp/cpp"] --> KVStoreABI["KvBlockStore"]
    KVFile["kv_file_store.hpp/cpp"] --> KVStoreABI
    KVMooncake["kv_mooncake_store.hpp/cpp"] --> KVStoreABI
    KVMooncake --> KVTransport["KvSharedTransport"]
    KVBatch["kv_read_batch.hpp"] --> KVCoord
```

**Diagram sources**
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_file_store.hpp:1-97](file://include/strata/core/kv_file_store.hpp#L1-L97)
- [kv_mooncake_store.hpp:1-169](file://include/strata/core/kv_mooncake_store.hpp#L1-L169)
- [kv_read_batch.hpp:1-88](file://include/strata/core/kv_read_batch.hpp#L1-L88)

**Section sources**
- [kv_coordinator.hpp:1-200](file://include/strata/core/kv_coordinator.hpp#L1-L200)
- [kv_file_store.hpp:1-97](file://include/strata/core/kv_file_store.hpp#L1-L97)
- [kv_mooncake_store.hpp:1-169](file://include/strata/core/kv_mooncake_store.hpp#L1-L169)
- [kv_read_batch.hpp:1-88](file://include/strata/core/kv_read_batch.hpp#L1-L88)

## Performance Considerations
- **Group granularity**: KV operations move whole groups, not individual cells. This reduces overhead and aligns with the immutable group model.
- **Batched reads**: `KvReadBatch` deduplicates attention selections and issues one request per group, avoiding hundreds of tiny cold-tier I/Os.
- **Priority-aware scheduling**: Foreground reads should not be starved by prefetch or migration traffic.
- **Async I/O**: Phase C background I/O serializes store calls through one worker thread, avoiding races with adapters while keeping GPU graph capture boundaries clean.
- **L1 sizing**: The host cache is intentionally sized by bytes and working-set behavior; it is not assumed to hold the entire context.
- **Device endurance**: The fast NVMe tier has finite DWPD endurance, so write volume must stay within operational budgets.
- **Checksum cost**: Every verified read pays checksum cost once; this is preferable to risking silent corruption.
- **Windows platform limitation**: The local file store is disabled on Windows until POSIX support is added; this affects L2 availability on that platform.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide

### Symptom: Checksum Mismatch Errors
**Likely causes:**
- Disk corruption or dirty filesystem state.
- Cross-host transfer corruption.
- Mismatched writer/readers due to different checksum implementations.

**What to check:**
- Whether the store reports a checksum mismatch.
- Whether the coordinator incremented checksum-related counters.
- Whether the file system is cleanly mounted and unmounted.
- Whether the correct session, geometry, format, layer, group, and epoch are used.

**Recommended actions:**
- Treat refused groups as derived-state failures, not wrong answers.
- Verify filesystem health and mount options.
- Confirm the writer and reader use the same `kv_payload_checksum` function.
- Reset or rewind the coordinator if conversation state changed.

**Section sources**
- [kv_coordinator.cpp:1-200](file://src/core/kv_coordinator.cpp#L1-L200)
- [kv_file_store.hpp:1-97](file://include/strata/core/kv_file_store.hpp#L1-L97)
- [OPTANE_KV_TIER.md:1-176](file://docs/OPTANE_KV_TIER.md#L1-L176)

### Symptom: L1 Allocation Fails Because Every Slot Is Pinned
**Likely cause:**
- The open tail group remains pinned, and all other slots are either pinned or occupied.

**Recommended actions:**
- Ensure the group becomes whole and is published so the tail can be released.
- Increase `l1_groups` if the working set legitimately requires more pinned groups.
- Avoid holding references to too many tail groups concurrently.

**Section sources**
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)

### Symptom: Cold Reads Are Slow or Starved
**Likely causes:**
- Too many small I/Os instead of grouped reads.
- Foreground batches being starved by prefetch/migration traffic.
- L1 cache too small for the active working set.
- Shared store quota pressure causing repeated evictions.

**Recommended actions:**
- Use `KvReadBatch` to collect and deduplicate groups.
- Ensure foreground batches have appropriate deadlines.
- Tune L1 cache size and shared-store quota.
- Monitor counters for `l2_reads`, `l2_read_failures`, `l1_evictions`, and quota refusals.

**Section sources**
- [kv_read_batch.hpp:1-88](file://include/strata/core/kv_read_batch.hpp#L1-L88)
- [kv_coordinator.cpp:200-610](file://src/core/kv_coordinator.cpp#L200-L610)
- [kv_mooncake_store.cpp:1-200](file://src/core/kv_mooncake_store.cpp#L1-L200)

### Symptom: Local File Store Is Not Available
**Likely cause:**
- Running on Windows where POSIX file calls are not implemented for this store.

**Recommended action:**
- Use an alternative path or enable L3/shared storage where supported.
- Do not assume the tier is functional simply because the code compiles elsewhere.

**Section sources**
- [kv_file_store.cpp:1-200](file://src/core/kv_file_store.cpp#L1-L200)

## Conclusion
Strata’s KV coordination and tiered storage system separates identity, residency policy, and storage transport. `KvBlockKey` and epoch-based invalidation ensure correctness. `KvTierCoordinator` owns L1 placement, publish/readiness, and consistency. `KvBlockStore` abstracts local and shared storage, while `KvFileStore` and `KvMooncakeStore` provide concrete implementations. Batched reads and priority-aware scheduling address cold-tier throughput, and strict checksum verification protects against corruption. Operational guidance emphasizes that the fast NVMe tier is a bounded, derived-state workload requiring careful capacity, durability, and filesystem hygiene.

[No sources needed since this section summarizes without analyzing specific files]