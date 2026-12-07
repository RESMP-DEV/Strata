# Core Architecture

<cite>
**Referenced Files in This Document**   
- [README.md](file://README.md)
- [docs/architecture.md](file://docs/architecture.md)
- [docs/DETAILS.md](file://docs/DETAILS.md)
- [docs/PREFILLER.md](file://docs/PREFILLER.md)
- [serve/server.py](file://serve/server.py)
- [serve/frontend.py](file://serve/frontend.py)
- [src/core/concurrent_main.cpp](file://src/core/concurrent_main.cpp)
- [include/strata/core/session.hpp](file://include/strata/core/session.hpp)
- [src/core/session.cpp](file://src/core/session.cpp)
- [include/strata/core/graph.hpp](file://include/strata/core/graph.hpp)
- [src/core/graph.cpp](file://src/core/graph.cpp)
- [include/strata/core/expert_source.hpp](file://include/strata/core/expert_source.hpp)
- [src/core/expert_source.cpp](file://src/core/expert_source.cpp)
- [include/strata/core/kv_coordinator.hpp](file://include/strata/core/kv_coordinator.hpp)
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
Strata is a local inference system that runs a large MoE model on consumer hardware by combining a Python orchestration layer with a resident C++ engine process. The Python server exposes OpenAI, Anthropic, and Responses-compatible HTTP endpoints, normalizes requests, renders the model chat template, parses streamed reasoning and tool-call output, and manages one or more long-lived engine processes. The C++ engine owns the model graph, device execution, expert routing, KV state, session state, and backend-specific kernels for CUDA, HIP, and experimental SYCL acceleration.

The design deliberately separates concerns:
- **Python:** request handling, API compatibility, prompt templating, streaming response parsing, process lifecycle, configuration, monitoring, and optional image/tool integration.
- **C++:** weights loading, memory management, layer-graph scheduling, MoE routing, KV cache tiers, sessions, and GPU/CPU/NPU backends.
- **Process boundary:** a text-based protocol over `stdin`/`stdout` between `serve.server.StrataEngine` and a resident `strata --serve` executable.

This document explains how those pieces fit together, focusing on the process-boundary engine design, per-layer graph scheduling, session state, multi-backend support, expert routing, and data flow from HTTP to token generation.

**Section sources**
- [README.md:1-124](file://README.md#L1-L124)
- [docs/architecture.md:1-120](file://docs/architecture.md#L1-L120)

## Project Structure
At a high level, Strata is organized into:
- `serve/`: Python HTTP server, frontend normalization, engine wrapper, templates, telemetry, MCP tools, images, and tests.
- `src/`, `include/strata/`: C++ engine implementation and headers covering core execution, kernels, platform abstraction, prefill, program capture, artifacts, planning, runtime, and spec utilities.
- `sycl/`: Experimental SYCL build tree and probe code.
- `tools/`: Quantization, packing, calibration, profiling, benchmarking, and research scripts.
- `bench/`, `tests/`, `evidence/`: Benchmarks, unit/acceptance tests, and dated operational evidence.
- `docs/`: Product, installation, troubleshooting, performance, and architecture documentation.

```mermaid
graph TB
    Client["HTTP Client"] --> Server["serve/server.py<br/>HTTP + Service"]
    Server --> Frontend["serve/frontend.py<br/>Template + Parser"]
    Server --> EngineWrapper["serve/server.py::StrataEngine<br/>process stdin/stdout"]
    EngineWrapper --> EngineProc["strata --serve<br/>resident C++ process"]
    EngineProc --> Session["include/strata/core/session.hpp<br/>SessionState / SessionGraphs"]
    EngineProc --> Graph["include/strata/core/graph.hpp<br/>GraphRegistry"]
    EngineProc --> Experts["include/strata/core/expert_source.hpp<br/>ExpertSource hierarchy"]
    EngineProc --> KV["include/strata/core/kv_coordinator.hpp<br/>KV tier coordinator"]
    EngineProc --> Kernels["CUDA/HIP/SYCL kernels<br/>src/kernels/*"]
```

**Diagram sources**
- [serve/server.py:761-900](file://serve/server.py#L761-L900)
- [serve/frontend.py:1-200](file://serve/frontend.py#L1-L200)
- [include/strata/core/session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [include/strata/core/graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)
- [include/strata/core/expert_source.hpp:160-280](file://include/strata/core/expert_source.hpp#L160-L280)
- [include/strata/core/kv_coordinator.hpp:120-204](file://include/strata/core/kv_coordinator.hpp#L120-L204)

**Section sources**
- [README.md:1-124](file://README.md#L1-L124)
- [docs/architecture.md:1-120](file://docs/architecture.md#L1-L120)

## Core Components
The core runtime is composed around five responsibilities:

| Responsibility | Python component | C++ component | Purpose |
|---|---|---|---|
| HTTP surface | `serve/server.py` | — | OpenAI, Anthropic, Responses endpoints; request admission; streaming responses |
| Prompt rendering | `serve/frontend.py` | — | Jinja chat template, capability probing, reasoning/tool-call parsing |
| Process boundary | `serve/server.py::StrataEngine` | `strata --serve` | Resident engine lifecycle, line protocol (`GEN`, `T`, `PP`, `DONE`, `ERR`, `STOP`) |
| Execution & scheduling | — | `SessionState`, `SessionGraphs`, `GraphRegistry` | Per-layer captured graphs, residual chain, doorbell handoff, device streams |
| Expert routing & storage | — | `ExpertSource`, `FileExpertSource`, `PeerExperts`, `RemoteExperts` | File-backed experts, VRAM residency, PCIe streaming, peer-GPU sharing |
| KV caching | — | `KvTierCoordinator`, `KvBlockStore` implementations | L0 VRAM, L1 pinned host, L2/L3 storage tiers |

Key implementation paths:
- HTTP → service → template → `StrataEngine.generate` → engine process → C++ verify/session loop → backend kernels → token stream.
- Expert access goes through `ExpertSource::blob` and related methods, which can be backed by mapped GGUF shards, pinned arenas, VRAM caches, peer devices, or remote helpers.

**Section sources**
- [serve/server.py:761-900](file://serve/server.py#L761-L900)
- [serve/server.py:1241-1350](file://serve/server.py#L1241-L1350)
- [serve/server.py:1924-2100](file://serve/server.py#L1924-L2100)
- [include/strata/core/session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [include/strata/core/expert_source.hpp:160-280](file://include/strata/core/expert_source.hpp#L160-L280)
- [include/strata/core/kv_coordinator.hpp:120-204](file://include/strata/core/kv_coordinator.hpp#L120-L204)

## Architecture Overview
Strata’s hybrid architecture uses a persistent C++ process so that expensive resources—model weights, expert arrays, device allocations, and KV caches—are loaded once. The Python server repeatedly sends short commands instead of rebuilding the model per request.

```mermaid
sequenceDiagram
    participant Client as "HTTP Client"
    participant HTTP as "serve/server.py"
    participant Frontend as "serve/frontend.py"
    participant Engine as "serve/server.py::StrataEngine"
    participant Proc as "strata --serve"
    participant Session as "C++ SessionState"
    participant Graphs as "C++ SessionGraphs"
    participant Backends as "CUDA/HIP/SYCL Kernels"

    Client->>HTTP: POST /v1/chat/completions
    HTTP->>Frontend: Normalize messages, render template
    Frontend-->>HTTP: Tokenized prompt text
    HTTP->>Engine: generate(ids, max_new, sampling, cancel)
    Engine->>Proc: GEN <max_new> <sampling keys> <token ids>
    Proc->>Session: Initialize or reuse sequence state
    Session->>Graphs: Replay per-layer graphs
    Graphs->>Backends: Launch GDN/QSA blocks, MoE routing
    Backends-->>Session: Updated residual R, KV states
    Session-->>Proc: Next token logits
    Proc-->>Engine: T <id>
    Engine-->>HTTP: Stream token delta
    Proc-->>Engine: DONE <finish>
    Engine-->>HTTP: Finalize response
```

**Diagram sources**
- [serve/server.py:761-900](file://serve/server.py#L761-L900)
- [serve/server.py:1924-2100](file://serve/server.py#L1924-L2100)
- [include/strata/core/session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [include/strata/core/graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)

### Process Boundary Design
The Python `StrataEngine` class spawns a single `strata --serve` process and communicates with it using a simple line-oriented protocol:
- `GEN` / `GENI`: start text or image generation.
- `T`: next generated token id.
- `PP`: prompt-progress reporting.
- `INFO`: engine metadata such as version, KV slots, expert slots.
- `DONE`: end-of-request status including finish reason.
- `ERR`: fatal error from the engine.
- `STOP`: client cancellation or early termination.

The process is kept alive across requests. If it dies unexpectedly, the server detects this through pipe closure, silence timeouts, stalled activity checks, or explicit `ERR` lines, and may restart it after backoff.

```mermaid
flowchart TD
    Start(["Request received"]) --> Alive{"Engine process alive?"}
    Alive -->|No| Spawn["Spawn strata --serve"]
    Spawn --> Ready["Read READY/INFO until ready"]
    Ready --> SendGen["Send GEN/GENI line"]
    Alive -->|Yes| SendGen
    SendGen --> Loop["Read control lines"]
    Loop --> Token{"Line starts with 'T '?"}
    Token -->|Yes| YieldToken["Yield token id to client"]
    YieldToken --> Loop
    Token -->|No| Progress{"Line starts with 'PP '?"}
    Progress -->|Yes| UpdateProgress["Update prompt progress metrics"]
    UpdateProgress --> Loop
    Progress -->|No| Done{"Line starts with 'DONE'?"}
    Done -->|Yes| Finish["Parse finish, return"]
    Done -->|No| Error{"Line starts with 'ERR'?"}
    Error -->|Yes| RaiseError["Raise ValueError with engine message"]
    Error -->|No| Loop
```

**Diagram sources**
- [serve/server.py:1241-1350](file://serve/server.py#L1241-L1350)
- [serve/server.py:1924-2100](file://serve/server.py#L1924-L2100)

**Section sources**
- [serve/server.py:761-900](file://serve/server.py#L761-L900)
- [serve/server.py:1241-1350](file://serve/server.py#L1241-L1350)
- [serve/server.py:1924-2100](file://serve/server.py#L1924-L2100)

## Detailed Component Analysis

### Process-Boundary Engine
`StrataEngine` encapsulates the subprocess lifecycle, log handling, readiness waiting, command sending, control-line reading, cancellation, stall detection, and per-request result tracking. It supports both single-request mode and batched mode through an internal `generate_batched` path.

Important behaviors:
- Lazy initialization allows constructing the wrapper without immediately spawning the process.
- Startup waits for `READY` with a timeout and retries transient GPU-runtime startup failures.
- Silence and stall guards protect against hung engines while avoiding unnecessary kills when the GPU is still working.
- Early consumer termination triggers `STOP` if supported by the engine.
- Batched mode tracks per-slot results via thread-local state.

```mermaid
classDiagram
    class StrataEngine {
        +spawn
        +session_save_reclaim
        +model_path
        +log_path
        +proc
        +pump
        +log
        +ended
        +unloaded
        +max_context
        +can_stop
        +last
        +info
        +prefill_tok_s_mean
        +progress
        +progress_ms
        +reused
        +silent_note
        +last_err
        +__init__(exe, args, cwd, log, env, lazy, cpus)
        +_send(text)
        +_control(cancel, on_token, stop_when, on_quiet)
        +generate(ids, max_new, sampling, cancel, embeddings)
        +generate_batched(ids, max_new, sampling, cancel, embeddings)
        +close()
        +alive()
        +exit_code()
    }
```

**Diagram sources**
- [serve/server.py:761-900](file://serve/server.py#L761-L900)
- [serve/server.py:1241-1350](file://serve/server.py#L1241-L1350)
- [serve/server.py:1924-2100](file://serve/server.py#L1924-L2100)

**Section sources**
- [serve/server.py:761-900](file://serve/server.py#L761-L900)
- [serve/server.py:1241-1350](file://serve/server.py#L1241-L1350)
- [serve/server.py:1924-2100](file://serve/server.py#L1924-L2100)

### Layer-Graph Scheduling System
The C++ execution path is centered on two abstractions:
- `CapturedGraph` and `GraphRegistry`: capture-and-replay wrappers around CUDA graphs, keyed by `(LayerType, n_tokens)`.
- `SessionState` and `SessionGraphs`: per-sequence residual state and per-layer captured graphs for GDN and QSA layers.

Design decisions documented in the headers and implementation:
- A graph bakes in kernel arguments and pointers at capture time, so per-step mutable data must live in fixed-address device buffers rather than as direct arguments.
- Waiting for completion uses a bounded event-poll loop rather than blocking synchronization, allowing the host loop to remain mostly non-blocking.
- Each layer is its own graph unit because every layer has different weights and state, but the same layer type and token count can replay many times.
- The session loop controls the order of layers and overlaps CPU expert computation with GPU work through a doorbell protocol.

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
        -reset() void
    }

    class GraphRegistry {
        -void* stream_
        -map<Key, CapturedGraph> graphs_
        -size_t captures_
        +record(type, n_tokens, body, err) bool
        +find(type, n_tokens) const CapturedGraph*
        +launch(type, n_tokens, timeout_ms, err) bool
        +size() size_t
        +captures() size_t
    }

    class SessionState {
        +max_cells
        +gdn
        +gdn_state
        +qsa_states
        +qsa_bufs
        +moe
        +block
        +R
        +k
        +layer_lo
        +layer_hi
        +qsa_ord0
        +qsa_alloc
        +gdn_ord0
        +gdn_alloc
        +db
        +ple_prev
        +ple_token
        +ple_hist
        +ple
    }

    class SessionGraphs {
        +execs
        +n
        +posts
        +captured
        +parts_dev
        +rings_mid_graph
        +ms_to_ring
        +preP
        +preA
        +preB
        +split_captured
    }

    GraphRegistry --> CapturedGraph : "owns"
    SessionState --> SessionGraphs : "holds"
```

**Diagram sources**
- [include/strata/core/graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)
- [include/strata/core/session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)

**Section sources**
- [include/strata/core/graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)
- [src/core/graph.cpp:1-146](file://src/core/graph.cpp#L1-L146)
- [include/strata/core/session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [src/core/session.cpp:1-200](file://src/core/session.cpp#L1-L200)

### Session Management Architecture
`SessionState` holds everything a sequence needs except static weights:
- GDN recurrent and convolution history.
- QSA KV cache and indexer state.
- MoE buffers, block buffers, residual alias `R`.
- PLE (n-gram language model) history and driver-managed token window.
- Doorbell pointer for CPU/GPU overlap signaling.
- Layer-range fields supporting multi-GPU split stages.

Session sizing and initialization carve all required memory from a device arena before any token is processed, enforcing zero-token-path allocation for hot-path correctness. State zeroing resets residual, GDN recurrence, QSA caches, PLE history, and token window for fresh sequences.

```mermaid
flowchart TD
    Create["Create SessionState"] --> Size["Compute session_bytes(model_geometry, max_cells, k)"]
    Size --> Init["session_init(base, s, layer_lo, layer_hi)"]
    Init --> Carve["Carve GDN, QSA, MoE, Block, PLE arenas"]
    Carve --> Validate["Validate QSA state allocation"]
    Validate --> Zero["session_zero(R_init, stream)"]
    Zero --> Run["session_token(...) per token"]
    Run --> Release["session_release()"]
```

**Diagram sources**
- [include/strata/core/session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [src/core/session.cpp:1-200](file://src/core/session.cpp#L1-L200)

**Section sources**
- [include/strata/core/session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [src/core/session.cpp:1-200](file://src/core/session.cpp#L1-L200)

### Multi-Backend Support Structure
Strata’s primary acceleration paths are CUDA and HIP, with SYCL retained as a separately qualified experimental backend. The repository contains:
- CUDA kernels and CUDA runtime usage in core execution.
- HIP compatibility headers under `include/strata/hip_compat/` and HIP-related build/test infrastructure.
- An independent SYCL subtree under `sycl/` containing probes, serve integration, source trees, third-party GGML bindings, tools, and Intel setup scripts.
- Backend selection and qualification recorded in the architecture decision matrix.

The C++ engine’s public interface abstracts device execution behind stream pointers and CUDA-style APIs, while backend-specific code lives in `src/`, `include/strata/kernels/`, and `sycl/`. The architecture explicitly treats SYCL as experimental and requires named compiler/driver/backend evidence before promotion.

```mermaid
graph TB
    Engine["C++ Engine"] --> CUDA["CUDA Path<br/>src/core/device.cu<br/>CUDA kernels"]
    Engine --> HIP["HIP Path<br/>HIP compatibility<br/>build/test infrastructure"]
    Engine --> SYCL["SYCL Path<br/>sycl/ subtree<br/>experimental"]
    Engine --> CPU["CPU Path<br/>AVX2/AVX-VNNI/ggml-cpu"]
```

**Diagram sources**
- [docs/architecture.md:1-120](file://docs/architecture.md#L1-L120)
- [src/core/concurrent_main.cpp:1-60](file://src/core/concurrent_main.cpp#L1-L60)

**Section sources**
- [docs/architecture.md:1-120](file://docs/architecture.md#L1-L120)
- [src/core/concurrent_main.cpp:1-60](file://src/core/concurrent_main.cpp#L1-L60)

### Component Interactions: Server, Engine, and Kernel Backends
The interaction chain is layered:
1. HTTP clients call OpenAI/Anthropic/Responses endpoints.
2. `serve.frontend.ChatTemplate` renders prompts using the model’s Jinja template.
3. `serve.server.Service` admits requests, maintains slot state, and serializes access to the engine.
4. `StrataEngine` sends `GEN`/`GENI` over the process pipe and streams `T` tokens back.
5. The C++ engine loads weights, initializes sessions, schedules layer graphs, routes MoE experts, and executes backend kernels.
6. KV state is managed by the KV coordinator and stores, moving blocks between VRAM, pinned RAM, and disk tiers.
7. Expert blobs are fetched through `ExpertSource`, optionally staged, cached, or streamed from files or peer devices.

```mermaid
sequenceDiagram
    participant HTTP as "HTTP Server"
    participant Template as "ChatTemplate"
    participant Service as "Service"
    participant SE as "StrataEngine"
    participant CE as "C++ Engine"
    participant SS as "SessionState"
    participant GR as "GraphRegistry"
    participant ES as "ExpertSource"
    participant KV as "KvTierCoordinator"

    HTTP->>Template: Render messages
    Template-->>HTTP: Prompt text
    HTTP->>Service: Submit request
    Service->>SE: generate(ids, max_new, sampling)
    SE->>CE: GEN line
    CE->>SS: Initialize/reuse session
    SS->>GR: Replay layer graphs
    GR->>CE: Launch kernels
    CE->>ES: Request routed experts
    ES-->>CE: Blob pointers
    CE->>KV: Read/write KV blocks
    CE-->>SE: T token lines
    SE-->>Service: Stream token
    Service-->>HTTP: SSE/response chunk
```

**Diagram sources**
- [serve/server.py:761-900](file://serve/server.py#L761-L900)
- [serve/server.py:1924-2100](file://serve/server.py#L1924-L2100)
- [include/strata/core/session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [include/strata/core/graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)
- [include/strata/core/expert_source.hpp:160-280](file://include/strata/core/expert_source.hpp#L160-L280)
- [include/strata/core/kv_coordinator.hpp:120-204](file://include/strata/core/kv_coordinator.hpp#L120-L204)

**Section sources**
- [serve/frontend.py:1-200](file://serve/frontend.py#L1-L200)
- [serve/server.py:761-900](file://serve/server.py#L761-L900)
- [serve/server.py:1924-2100](file://serve/server.py#L1924-L2100)
- [include/strata/core/expert_source.hpp:160-280](file://include/strata/core/expert_source.hpp#L160-L280)
- [include/strata/core/kv_coordinator.hpp:120-204](file://include/strata/core/kv_coordinator.hpp#L120-L204)

### MoE Model Execution Pipeline and Expert Routing
Flash-Next is described as a hybrid MoE with 48 trunk layers, 36 GDN layers, 12 QSA layers, per-layer routed experts, a shared expert, and a PLE auxiliary module. The execution pipeline:
- Routes each token’s input to top-k experts per layer.
- Computes shared expert contributions and combines routed expert outputs.
- Maintains per-layer MoE buffers and residual updates.
- Supports resident VRAM experts, file-backed experts, prefetching, warm hints, and peer-device sharing.

The `ExpertSource` interface abstracts where expert bytes come from:
- `FileExpertSource`: maps GGUF or pack expert files and supports staging, async reads, prefetching, warm hints, and device aliases.
- `ArenaExpertSource`: serves experts from a host-side memory arena.
- `PeerExperts`: adds a second GPU’s expert tier.
- `RemoteExperts` and `RemotePrefillSource`: integrate optional remote helper tiers for otherwise CPU-served rows.

```mermaid
classDiagram
    class ExpertSource {
        <<abstract>>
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
    }

    class FileExpertSource {
        +open(pack_dir, n_layers, n_expert, err) bool
        +close() void
        +io_enqueue(layer, expert) void
        +io_worker() void
        +prefetch(layer, experts, n) void
        +warm(layer, experts, n) void
        +cached_share(samples) double
    }

    class ArenaExpertSource {
    }

    class PeerExperts {
        +reserve_mib
        +max_slots
        +src
    }

    class RemoteExperts {
        +primary
        +helpers
    }

    ExpertSource <|-- FileExpertSource
    ExpertSource <|-- ArenaExpertSource
    ExpertSource <|-- RemotePrefillSource
```

**Diagram sources**
- [include/strata/core/expert_source.hpp:160-280](file://include/strata/core/expert_source.hpp#L160-L280)
- [src/core/expert_source.cpp:828-985](file://src/core/expert_source.cpp#L828-L985)

**Section sources**
- [docs/PREFILLER.md:1-250](file://docs/PREFILLER.md#L1-L250)
- [include/strata/core/expert_source.hpp:160-280](file://include/strata/core/expert_source.hpp#L160-L280)
- [src/core/expert_source.cpp:828-985](file://src/core/expert_source.cpp#L828-L985)

## Dependency Analysis
The main dependency relationships are:

```mermaid
graph LR
    HTTP["serve/server.py"] --> FE["serve/frontend.py"]
    HTTP --> SE["serve/server.py::StrataEngine"]
    SE --> Proc["strata --serve"]
    Proc --> SS["SessionState / SessionGraphs"]
    Proc --> GR["GraphRegistry"]
    Proc --> ES["ExpertSource"]
    Proc --> KV["KvTierCoordinator"]
    ES --> FS["FileExpertSource"]
    ES --> AES["ArenaExpertSource"]
    ES --> PE["PeerExperts"]
    ES --> RE["RemoteExperts"]
    SS --> Kernels["CUDA/HIP/SYCL Kernels"]
    GR --> Kernels
```

**Diagram sources**
- [serve/server.py:761-900](file://serve/server.py#L761-L900)
- [include/strata/core/session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [include/strata/core/graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)
- [include/strata/core/expert_source.hpp:160-280](file://include/strata/core/expert_source.hpp#L160-L280)
- [include/strata/core/kv_coordinator.hpp:120-204](file://include/strata/core/kv_coordinator.hpp#L120-L204)

Coupling and cohesion observations:
- The Python side depends only on the stable text protocol exposed by the engine process, keeping template changes and API evolution isolated from kernel details.
- The C++ engine couples session state tightly with MoE buffers, KV state, and device graphs, which is appropriate because they share per-token and per-layer lifetimes.
- `ExpertSource` decouples routing logic from storage implementation, enabling file mapping, VRAM caching, peer sharing, and remote helpers behind one interface.
- KV coordination is separate from expert routing, allowing tiered placement policies without changing MoE execution.

**Section sources**
- [serve/server.py:761-900](file://serve/server.py#L761-L900)
- [include/strata/core/expert_source.hpp:160-280](file://include/strata/core/expert_source.hpp#L160-L280)
- [include/strata/core/session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [include/strata/core/kv_coordinator.hpp:120-204](file://include/strata/core/kv_coordinator.hpp#L120-L204)

## Performance Considerations
Several architectural choices are driven by measured performance rather than assumed efficiency:

- **Captured graphs reduce host launch overhead.** The registry comments note that per-launch driver costs can dominate small kernels, making replay worthwhile.
- **Per-layer graphs enable overlap.** Because each layer is a graph unit, the host can schedule CPU expert work while the GPU continues processing earlier layers.
- **Doorbell protocol measures actual overlap.** Diagnostic counters track whether the ring was observed while a graph was still running, distinguishing true overlap from idle waiting.
- **Expert residency matters.** The low-RAM, resident-expert, mmap-expert, and PCIe-streaming paths are tuned for different memory profiles. Details include context-KV memory growth, expert VRAM capacity, and SSD vs RAM behavior.
- **Concurrent CPU and GPU bandwidth contention is measured explicitly.** The concurrent benchmark compares CPU-only, GPU-only, and combined modes to validate assumptions about DRAM and PCIe contention.
- **KV cache formats trade precision for capacity.** Options like 4-bit KV and hybrid K8V4 affect memory use and long-document quality.

Recommendations:
- Keep default paths byte-identical unless measured evidence justifies changes.
- Prefer resident expert modes when RAM permits to avoid SSD stalls.
- Use KV streaming and higher-resident KV settings for very long contexts.
- Validate new expert routing or quantization changes with parity binaries and real-model output comparisons before promoting them.

**Section sources**
- [include/strata/core/graph.hpp:1-117](file://include/strata/core/graph.hpp#L1-L117)
- [include/strata/core/session.hpp:1-200](file://include/strata/core/session.hpp#L1-L200)
- [docs/DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)
- [src/core/concurrent_main.cpp:1-60](file://src/core/concurrent_main.cpp#L1-L60)

## Troubleshooting Guide
Common failure modes and their handling:

| Symptom | Likely Cause | Handling |
|---|---|---|
| Engine never becomes ready | GPU runtime not initialized, blocked process, or missing model assets | `StrataEngine` waits for `READY` with timeout, logs engine arguments, and may retry with exponential backoff |
| Engine stops during request | Pipe closed, process killed, or silent stall | `_send` raises `EngineDied`; `generate` drains remaining lines and may raise `EngineSilent` |
| Long prompt appears frozen | Slow prompt read or client disconnected | PP lines act as heartbeats; silence deadlines and stall checks distinguish dead from busy |
| Non-finite logits | Numerical instability in decoding | Engine reports `DONE ... nonfinite`; server raises `EngineNonFinite` |
| Windows process launch fails | Smart App Control or application-control policy | Custom `popen` wraps `OSError` with a readable explanation |
| Port already in use | Another Strata instance or service | `listen_problem` returns actionable diagnostic text |

Best practices:
- Check the engine log file when the server restarts or exits.
- Reduce context length, model size, or expert density when memory pressure causes slowdowns or OOM conditions.
- Avoid exposing the default loopback server widely; expose intentionally with an API key.
- Use the monitor and `INFO` lines to inspect KV slots, expert slots, and engine version.

**Section sources**
- [serve/server.py:761-900](file://serve/server.py#L761-L900)
- [serve/server.py:1241-1350](file://serve/server.py#L1241-L1350)
- [serve/server.py:1924-2100](file://serve/server.py#L1924-L2100)
- [README.md:1-124](file://README.md#L1-L124)

## Conclusion
Strata’s core architecture is a disciplined separation of orchestration and execution: Python handles user-facing protocols and prompt semantics, while a resident C++ process owns the heavy model graph, device execution, expert routing, and session state. The per-layer graph scheduler enables overlap between CPU expert computation and GPU work, and the `ExpertSource` abstraction cleanly separates routing from storage. KV tiers and session arenas provide predictable memory behavior across long conversations.

For future changes, the repository’s governance emphasizes correctness first, measured performance second, and usability third. New backends, quantization paths, or routing strategies should preserve existing contracts, add explicit opt-in configuration, and produce measurable evidence on named hardware before being promoted beyond experimental status.