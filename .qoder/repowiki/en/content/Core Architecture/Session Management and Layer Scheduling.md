# Session Management and Layer Scheduling

<cite>
**Referenced Files in This Document**
- [session.hpp](file://include/strata/core/session.hpp)
- [session.cpp](file://src/core/session.cpp)
- [graph.hpp](file://include/strata/core/graph.hpp)
- [graph.cpp](file://src/core/graph.cpp)
- [ngram.hpp](file://include/strata/kernels/ngram.hpp)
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
This document explains Strata’s per-sequence session management and its layer scheduling pipeline. It focuses on how `SessionState` owns the long-lived state for one generation sequence, how layers are carved into `[layer_lo, layer_hi)` ranges for multi-GPU splits, and how captured per-layer graphs enable CPU/GPU concurrency through a doorbell protocol. It also documents the PLE (ngram-based prediction) integration, the relationship between session lifecycle and token generation, and concrete examples of initialization, execution ordering, and state persistence across tokens.

## Project Structure
The relevant implementation lives under `include/strata/core` and `src/core`:

```mermaid
graph TB
    A["include/strata/core/session.hpp<br/>SessionState, SessionGraphs,<br/>session_* API"] --> B["src/core/session.cpp<br/>session_bytes/init/capture/<br/>loop/replay/stage timing"]
    C["include/strata/core/graph.hpp<br/>CapturedGraph, GraphRegistry"] --> D["src/core/graph.cpp<br/>capture/replay/wait_ms"]
    E["include/strata/kernels/ngram.hpp<br/>NG_HIST, ngram_rows,<br/>PleTable helpers"] --> A
```

**Diagram sources**
- [session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [session.cpp:201-328](file://src/core/session.cpp#L201-L328)
- [graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)
- [graph.cpp:1-146](file://src/core/graph.cpp#L1-L146)
- [ngram.hpp:1-110](file://include/strata/kernels/ngram.hpp#L1-L110)

**Section sources**
- [session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [session.cpp:201-328](file://src/core/session.cpp#L201-L328)
- [graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)
- [graph.cpp:1-146](file://src/core/graph.cpp#L1-L146)
- [ngram.hpp:1-110](file://include/strata/kernels/ngram.hpp#L1-L110)

## Core Components
- **SessionState**: per-sequence state that outlives individual layer calls, including residual stack R, QSA states (KV cache + indexer), GDN recurrence/conv history, expert handoff buffers, and PLE history/window.
- **SessionGraphs**: per-session captured graph handles for each layer, including pre/post split graphs and diagnostic timing fields.
- **CapturedGraph / GraphRegistry**: reusable CUDA graph capture and replay with event-based completion polling; arguments baked at capture time, data read from fixed device buffers at replay time.
- **Doorbell protocol**: host loop polls a device-rung ring to overlap CPU expert computation with GPU work.
- **PLE integration**: per-token ngram row selection and normalized conv history stored in session state.

**Section sources**
- [session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [session.hpp:201-425](file://include/strata/core/session.hpp#L201-L425)
- [graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)
- [ngram.hpp:1-110](file://include/strata/kernels/ngram.hpp#L1-L110)

## Architecture Overview
At a high level, one token is processed as a chain of layers. For each layer, the engine:
1. Captures or replays a “pre” graph up to the router/doorbell.
2. Lets the CPU expert pool compute missed experts while the GPU continues.
3. Combines expert outputs with the current layer’s weights via a “post” graph.
4. Advances the global residual R and moves to the next layer.

```mermaid
sequenceDiagram
    participant Host as "Host Loop"
    participant GPU as "GPU Stream"
    participant Pre as "Layer pre[l] graph"
    participant Pool as "CPU Expert Pool"
    participant Post as "Layer post[l] graph"

    Host->>GPU: launch pre[0]
    loop l = 0..n_layers-1
        GPU-->>Host: doorbell ring (h_seq increases)
        Host->>Pool: dispatch misses using published ids/x_f/weights
        Host->>GPU: copy y_miss to parts_dev
        Host->>GPU: launch post[l]
        alt overlap mode
            Host->>GPU: launch pre[l+1]
        else sync mode
            Host->>GPU: stream synchronize
        end
    end
```

**Diagram sources**
- [session.cpp:593-800](file://src/core/session.cpp#L593-L800)
- [session.cpp:201-288](file://src/core/session.cpp#L201-L288)

**Section sources**
- [session.cpp:593-800](file://src/core/session.cpp#L593-L800)
- [session.cpp:201-288](file://src/core/session.cpp#L201-L288)

## Detailed Component Analysis

### SessionState: Per-Sequence State
`SessionState` is the single owner of all state that must survive from one token to the next within a sequence. Its responsibilities include:

- Residual stack R: alias into block buffers; every layer reads/writes it in place.
- QSA states: one per QSA layer; includes KV cache and indexer. The first allocated state is primary and carries shared resources such as RoPE tables.
- GDN states: recurrence and convolution history for non-QSA layers; each layer owns its own slice.
- Expert handoff buffers: pinned/device staging so the CPU pool can produce expert outputs consumed by the next layer’s combine step.
- Range carving metadata: `layer_lo`, `layer_hi`, and ordinal offsets (`qsa_ord0`, `gdn_ord0`) allow a session to own only a subset of layers while preserving global indexing.
- PLE state: two previous tokens, the token being decoded, and a normalized conv history buffer.

```mermaid
classDiagram
    class SessionState {
        +int64_t max_cells
        +GdnBuffers gdn
        +float* gdn_state
        +QsaState* qsa_states
        +void* qsa_state_arena
        +QsaBuffers qsa_bufs
        +MoEBuffers moe
        +BlockBuffers block
        +float* R
        +int64_t k
        +int64_t layer_lo
        +int64_t layer_hi
        +int64_t qsa_ord0
        +int64_t qsa_alloc
        +int64_t gdn_ord0
        +int64_t gdn_alloc
        +const Doorbell* db
        +int32_t ple_prev[2]
        +int32_t ple_token
        +float* ple_hist
        +PleRun ple
    }
```

**Diagram sources**
- [session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)

Key behaviors:
- `session_bytes` computes arena size for a given range without allocating.
- `session_init` carves the arena, initializes GDN buffers, allocates per-range QSA/GDN rows, sets primary QSA state, and wires PLE history.
- `session_zero` resets residual, GDN state, QSA caches/indexers, and PLE history/token window.
- `session_release` frees model-level resources such as RoPE tables owned by the primary QSA state.

**Section sources**
- [session.cpp:62-150](file://src/core/session.cpp#L62-L150)
- [session.cpp:151-200](file://src/core/session.cpp#L151-L200)
- [session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)

### Layer-Range Carving for Multi-GPU Splits
A split-stage session does not allocate state for all 48 layers. Instead, it owns `[layer_lo, layer_hi)` and uses global ordinals so consumers still index correctly:

- `qsa_ord0` is the global ordinal of the first allocated QSA state.
- `gdn_ord0` is the global ordinal offset for GDN rows.
- Consumers subtract these offsets when addressing local arrays.
- If the range contains no QSA layers, one primary QSA state is still allocated so model-level uses (RoPE table, prefill identity, MTP rope borrow) remain valid.

```mermaid
flowchart TD
    Start(["session_init(layer_lo, layer_hi)"]) --> Clamp["Clamp hi to n_layers<br/>and lo to 0"]
    Clamp --> ComputeOrdinals["Compute qsa_ord0<br/>gdn_ord0<br/>qsa_alloc<br/>gdn_alloc"]
    ComputeOrdinals --> CarveArena["Carve arenas:<br/>GDN buffers + per-range GDN rows<br/>QSA states + buffers<br/>Moe + Block + PLE hist"]
    CarveArena --> PrimaryQSA["Initialize primary QSA state<br/>(owns RoPE table)"]
    PrimaryQSA --> OtherQSA["Initialize other QSA states<br/>(borrow primary)"]
    OtherQSA --> Done(["Return used bytes"])
```

**Diagram sources**
- [session.cpp:62-150](file://src/core/session.cpp#L62-L150)

**Section sources**
- [session.cpp:62-150](file://src/core/session.cpp#L62-L150)
- [session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)

### Captured Graph Unit Architecture
Each graph represents one layer with arguments baked in. This design enables:
- Fixed-address device buffers: position, step counts, and per-token staging pointers are data in pinned memory, not kernel arguments.
- Reuse across tokens: the same `cudaGraphExec_t` is launched many times.
- Concurrency: the host decides when each layer runs, allowing CPU expert work to overlap with GPU execution.

```mermaid
classDiagram
    class CapturedGraph {
        -cudaGraph_t graph_
        -cudaGraphExec_t exec_
        -cudaEvent_t done_
        -size_t nodes_
        +begin(stream, err) bool
        +end(stream, err) bool
        +launch(stream, err) bool
        +wait_ms(timeout_ms) bool
        +nodes() size_t
        +valid() bool
    }

    class GraphRegistry {
        -void* stream_
        -map<Key,CapturedGraph> graphs_
        -size_t captures_
        +record(type, n_tokens, body, err) bool
        +find(type, n_tokens) CapturedGraph*
        +launch(type, n_tokens, timeout_ms, err) bool
        +size() size_t
        +captures() size_t
    }

    GraphRegistry --> CapturedGraph : "stores"
```

**Diagram sources**
- [graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)
- [graph.cpp:1-146](file://src/core/graph.cpp#L1-L146)

Important rules documented in the code:
- Wait must poll the driver, not just memory; otherwise command submission may never flush.
- Arguments are baked in at capture; changing per-step values must go through device buffers.
- Fixed addresses are the caller’s obligation; the registry does not validate them.

**Section sources**
- [graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)
- [graph.cpp:1-146](file://src/core/graph.cpp#L1-L146)

### Per-Layer Capture, Split, and Replay
The capture path builds two graphs per layer:
- `pre[l]`: everything up to the router/doorbell, including mixer and FFN front.
- `post[l]`: expert combine, residual write, and any finalization after the CPU pool returns.

When split capture is enabled, additional graphs record partial stages for profiling:
- `preA[l]`: mixer portion.
- `preB[l]`: FFN front plus router.
- Prefix graphs `preP[k][l]` for k=1..5 to measure stage-by-stage costs.

```mermaid
flowchart TD
    CStart(["session_capture(..., split)"]) --> ForLayers{"For l in [layer_lo, layer_hi)"}
    ForLayers --> BuildPre["Capture pre[l]"]
    ForLayers --> BuildPost["Capture post[l]"]
    BuildPre --> SplitCheck{"split?"}
    BuildPost --> SplitCheck
    SplitCheck -->|Yes| BuildSplit["Capture preA[l], preB[l], preP[1..5][l]"]
    SplitCheck -->|No| NextLayer["Next layer"]
    BuildSplit --> NextLayer
    NextLayer --> End(["gr.captured = true"])
```

**Diagram sources**
- [session.cpp:201-288](file://src/core/session.cpp#L201-L288)

Replay variants:
- `session_replay`: launches only `pre[l]` for all layers.
- `session_replay_full`: launches `pre[l]` then `post[l]` per layer.
- Stage measurement APIs: `session_replay_stages`, `session_replay_stages_per_layer`, `session_replay_stage_prefixes`, `session_replay_stage_sweep`.

**Section sources**
- [session.cpp:201-288](file://src/core/session.cpp#L201-L288)
- [session.cpp:293-498](file://src/core/session.cpp#L293-L498)

### Doorbell Protocol and Host Loop Polling
The host loop implements a one-layer delay overlap:
- Before entering the loop, `pre[0]` is launched and an event recorded.
- For each layer, the host polls:
  - A doorbell ring counter in mapped pinned memory (`db.h_seq`).
  - An event query to detect whether the graph has completed.
- Once the ring is observed, the CPU expert pool is dispatched with the published miss list and inputs.
- The pool output is copied back to the fixed `parts_dev` address and combined by `post[l]`.
- In overlap mode, `pre[l+1]` is launched immediately; otherwise a stream synchronization serializes layers.

```mermaid
flowchart TD
    Entry(["session_loop(pos, pos_base, s, gr, ...)"]) --> Prep["stage_token()<br/>reset doorbell<br/>copy initial parts"]
    Prep --> Launch0["launch pre[0]"]
    Launch0 --> Loop{"for l in 0..n_layers-1"}
    Loop --> Poll["poll h_seq >= expected<br/>query probe event"]
    Poll --> RingFound{"ring found?"}
    RingFound -->|No| Error["error: ended without ringing"]
    RingFound -->|Yes| Dispatch["hits(user, Launch)<br/>pool(x_f, ids, weights, out)"]
    Dispatch --> Copy["copy y_miss to parts_dev"]
    Copy --> Combine["hits(user, Combine)"]
    Combine --> Post["launch post[l]"]
    Post --> Dump["optional dump_layers enqueue"]
    Dump --> Overlap{"overlap?"}
    Overlap -->|No| Sync["stream synchronize"]
    Overlap -->|Yes| NextPre["launch pre[l+1]"]
    Sync --> NextPre
    NextPre --> Loop
    Error --> Exit
    NextPre --> Exit(["final stream synchronize"])
```

**Diagram sources**
- [session.cpp:593-800](file://src/core/session.cpp#L593-L800)

Notes:
- The loop requires a doorbell; without it, `session_loop` fails early.
- `rings_mid_graph` tracks cases where the ring was seen while the graph was still running, indicating useful overlap.
- Diagnostic counters track cumulative time until ring observation and host-side latency between ring and next pre-launch.

**Section sources**
- [session.cpp:593-800](file://src/core/session.cpp#L593-L800)
- [session.hpp:201-425](file://include/strata/core/session.hpp#L201-L425)

### PLE (Ngram-Based Prediction) Integration
PLE is integrated as part of per-sequence state rather than as a separate module:
- `ple_prev[2]` stores the last two tokens oldest-first, matching the ngram reader’s contract.
- `ple_token` is the token currently being decoded.
- `ple_hist` holds `NG_HIST` rows of normalized history in row-fastest layout, aligned with GGML expectations.
- `ple.ready()` determines whether the PLE run is active; if false, the layer path skips PLE work.
- During `session_zero`, PLE history and token window are reset so sequences start clean.

```mermaid
stateDiagram-v2
    [*] --> Initialized
    Initialized --> Ready : "PLE loaded and configured"
    Initialized --> Skipped : "PLE disabled"
    Ready --> Running : "per-token advance"
    Skipped --> Running : "per-token skip"
    Running --> Reset : "session_zero"
    Reset --> Initialized
```

**Diagram sources**
- [session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [session.cpp:151-200](file://src/core/session.cpp#L151-L200)
- [ngram.hpp:1-110](file://include/strata/kernels/ngram.hpp#L1-L110)

**Section sources**
- [session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [session.cpp:151-200](file://src/core/session.cpp#L151-L200)
- [ngram.hpp:1-110](file://include/strata/kernels/ngram.hpp#L1-L110)

### Session Lifecycle and Token Generation
A typical lifecycle is:

1. **Capacity planning**: call `session_bytes(g, max_cells, k, layer_lo, layer_hi)` to price placement.
2. **Allocation and initialization**: carve device memory with `session_init`, which sets ranges, ordinals, buffers, and PLE history.
3. **Graph capture**: build per-layer pre/post graphs once with `session_capture`; optionally enable split capture for profiling.
4. **Token generation**:
   - Warm-up or direct replay for baseline: `session_replay` or `session_replay_full`.
   - Full overlapped path: `session_loop`, which coordinates doorbell polling, CPU expert dispatch, and post-combine.
5. **Per-token persistence**:
   - R, QSA KV/cache/indexer, GDN recurrence/conv history, and PLE history/token window remain in `SessionState`.
   - Position and per-token staging are updated before each replay via `stage_token`.
6. **Teardown**: free graph executables with `session_graphs_free`, release model-owned resources with `session_release`, and destroy session arena.

Concrete example flows:

- **Initialization example**:
  - Compute bytes with `session_bytes`.
  - Allocate arena and call `session_init`.
  - Call `session_zero` with an initial residual if needed.
  - Call `session_capture` to build graphs.

- **Execution ordering example**:
  - For each token: update position through `stage_token`.
  - Run `session_loop` in overlap mode to hide CPU expert work behind GPU work.
  - After the loop, the residual and all state reflect the newly generated token.

- **State persistence example**:
  - Between tokens, QSA KV cache grows, GDN recurrence advances, PLE history shifts, and R evolves.
  - `session_zero` resets all of these to reference-initial conditions.

**Section sources**
- [session.cpp:62-150](file://src/core/session.cpp#L62-L150)
- [session.cpp:201-328](file://src/core/session.cpp#L201-L328)
- [session.cpp:593-800](file://src/core/session.cpp#L593-L800)
- [session.hpp:201-425](file://include/strata/core/session.hpp#L201-L425)

## Dependency Analysis
The main dependencies are:

- `session.*` depends on CUDA runtime, model geometry, layer kernels, CPU expert pool, and PLE helpers.
- `graph.*` encapsulates CUDA graph capture and replay, providing event-based completion polling.
- `ngram.hpp` provides constants and functions for PLE row selection and table access.

```mermaid
graph LR
    Session_hpp["session.hpp"] --> Session_cpp["session.cpp"]
    Graph_hpp["graph.hpp"] --> Graph_cpp["graph.cpp"]
    Ngram_hpp["ngram.hpp"] --> Session_hpp
    Session_cpp --> Graph_hpp
    Session_cpp --> Ngram_hpp
```

**Diagram sources**
- [session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [session.cpp:1-200](file://src/core/session.cpp#L1-L200)
- [graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)
- [graph.cpp:1-146](file://src/core/graph.cpp#L1-L146)
- [ngram.hpp:1-110](file://include/strata/kernels/ngram.hpp#L1-L110)

**Section sources**
- [session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [session.cpp:1-200](file://src/core/session.cpp#L1-L200)
- [graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)
- [graph.cpp:1-146](file://src/core/graph.cpp#L1-L146)
- [ngram.hpp:1-110](file://include/strata/kernels/ngram.hpp#L1-L110)

## Performance Considerations
- Capturing per-layer graphs removes thousands of per-token kernel launches, trading host overhead for replayed graph execution.
- The doorbell protocol enables a one-layer overlap window: CPU expert work happens while the GPU continues the current layer’s tail.
- `ms_to_ring` measures launch-to-ring latency; `ms_host` measures ring-to-next-pre-launch latency. Together they show whether the pipeline hides CPU work or becomes host-bound.
- `rings_mid_graph` distinguishes cases where the ring was observed during GPU execution versus after completion.
- Split capture separates mixer, FFN-front/router, and post stages for precise profiling.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common failure modes and diagnostics:

- **Not captured**: `session_replay`, `session_replay_full`, or `session_loop` require graphs to be captured first.
- **Missing doorbell**: `session_loop` rejects execution without a doorbell because there is nothing to poll.
- **Ring never observed**: if a layer finishes without increasing `h_seq`, the loop reports an error rather than silently continuing.
- **Stale positions**: position must be staged before each replay; otherwise later tokens replay position zero.
- **Wrong expert combination**: the loop copies the pool’s answer into `parts_dev` and launches `post[l]` for the same layer; skipping this causes layer-stale experts to be combined.
- **Scratch mismatch**: `SessionLoopScratch` must be sized for the current `k` and `n_embd`; otherwise the loop rejects it.
- **Device synchronization leaks**: avoid creating/destroying events or pinned buffers inside the hot path; reuse `SessionLoopScratch` across tokens.

**Section sources**
- [session.cpp:293-328](file://src/core/session.cpp#L293-L328)
- [session.cpp:593-800](file://src/core/session.cpp#L593-L800)
- [graph.cpp:1-146](file://src/core/graph.cpp#L1-L146)

## Conclusion
Strata’s session system centralizes all per-sequence state in `SessionState`, enabling correct multi-token generation while supporting multi-GPU layer splits through ordinal-indexed ranges. Captured per-layer graphs provide a stable unit for replay, and the doorbell protocol allows the CPU expert pool to run concurrently with GPU work. PLE is integrated as sequence state, ensuring consistent ngram-based predictions across tokens. With careful attention to capture, staging, and overlap, the engine achieves measurable performance gains while keeping correctness and diagnostics explicit.

[No sources needed since this section summarizes without analyzing specific files]