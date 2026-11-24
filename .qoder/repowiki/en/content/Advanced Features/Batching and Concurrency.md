# Batching and Concurrency

<cite>
**Referenced Files in This Document**   
- [BATCHING.md](file://docs/BATCHING.md)
- [PREFILLER.md](file://docs/PREFILLER.md)
- [server.py](file://serve/server.py)
- [frontend.py](file://serve/frontend.py)
- [b550_acceptance.py](file://scripts/b550_acceptance.py)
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
This document explains how Strata batches requests, manages concurrent sessions, isolates resources between requests, and relates batching to memory utilization. It covers:

- Slot-based request allocation and pipeline grouping.
- Concurrent session lifecycle and isolation guarantees.
- Prefill-batch interaction with prompt chunks, cooperative preemption, and the optional specialized prefiller plan.
- Batch size tuning, queue management strategies, and throughput optimization techniques.
- Practical configuration examples, monitoring guidance, and bottleneck troubleshooting.
- Scaling considerations for high-throughput deployments and multi-instance load balancing.

The explanation is grounded in the server’s engine wrapper, the batch documentation, and the prefiller architecture record.

## Project Structure
Strata’s batching behavior is primarily implemented in the HTTP service layer, which wraps a resident C++ engine process:

- `serve/server.py` implements the engine wrapper, slot lifecycle, admission control, batched generation, metrics, and replica routing.
- `serve/frontend.py` normalizes client requests and renders chat templates; it does not own concurrency but feeds tokenized prompts into the engine path.
- `docs/BATCHING.md` documents the design, limits, exactness rules, and measured behavior of batch slots and pipeline groups.
- `docs/PREFILLER.md` describes an auxiliary prefiller plan for Flash-Next-style workflows and the batched-prefill routing capture format.
- `scripts/b550_acceptance.py` shows acceptance harness flags that include `--batch`, `--slots`, and `--prefill`, indicating how batching interacts with testing paths.

```mermaid
graph TB
    Client["HTTP Clients"] --> Frontend["serve/frontend.py<br/>Request normalization and template rendering"]
    Frontend --> Server["serve/server.py<br/>Engine wrapper, slots, admission, metrics"]
    Server --> Engine["C++ Strata Engine Process"]
    Engine --> Metrics["GET /metrics<br/>Slots, queues, throughput"]
    Server --> Replicas["Opt-in replicas<br/>(one engine per card group)"]
```

**Diagram sources**
- [server.py:5117-5150](file://serve/server.py#L5117-L5150)
- [server.py:5407-5429](file://serve/server.py#L5407-L5429)
- [server.py:6696-6845](file://serve/server.py#L6696-L6845)

**Section sources**
- [server.py:5117-5150](file://serve/server.py#L5117-L5150)
- [server.py:5407-5429](file://serve/server.py#L5407-L5429)
- [server.py:6696-6845](file://serve/server.py#L6696-L6845)
- [frontend.py:1-40](file://serve/frontend.py#L1-L40)
- [BATCHING.md:1-30](file://docs/BATCHING.md#L1-L30)

## Core Components
The core components involved in batching and concurrency are:

| Component | Responsibility | Key Behavior |
|---|---|---|
| `StrataEngine` | Wraps the resident engine process | Starts the engine, parses `INFO batch_slots=N`, maintains slot queues, busy flags, held tokens, and per-slot state. |
| Admission controller | Controls access to the engine’s control lines | Serializes prompt reads, supports short-first admission, and tracks waiting/admitting counts. |
| Slot allocator | Chooses a free slot for each request | Reuses slots by prefix or turn checkpoint, balances across pipeline groups, and avoids idle holes in pipelined windows. |
| Batch generator | Runs requests together through `BGEN` | Sends batched prompts, handles `BT`, `BDONE`, `BYIELD`, and `BSTOP`. |
| Metrics collector | Exposes runtime state | Reports `live.slots`, `live.running`, `parallel`, `waiting`, `admitting`, and per-slot throughput. |
| Preload/prefill planner | Optional specialized prefill planning | Plans hot routed experts and captures batched-prefill routing traces. |

**Section sources**
- [server.py:922-980](file://serve/server.py#L922-L980)
- [server.py:1346-1476](file://serve/server.py#L1346-L1476)
- [server.py:1504-1860](file://serve/server.py#L1504-L1860)
- [server.py:1860-1938](file://serve/server.py#L1860-L1938)
- [server.py:3738-3810](file://serve/server.py#L3738-L3810)
- [PREFILLER.md:1-40](file://docs/PREFILLER.md#L1-L40)

## Architecture Overview
At a high level, Strata uses a single-resident engine model with an opt-in batch mode:

- Without `parallel`, requests run one at a time on the “solo” path.
- With `parallel N`, up to `N` conversations share the engine’s verify window as rows.
- The engine reports how many batch slots it can actually run; the server adapts its view accordingly.
- On multi-GPU layer splits, `--batch-groups` pipelines different groups of slots across GPU stages.
- Long prompts are chunked; during prompt reading, short waiting requests may preempt via `BYIELD`.
- Each slot caches a conversation’s prompt, generated tokens, and checkpoint so follow-up turns avoid re-reading history.

```mermaid
sequenceDiagram
    participant Client as "HTTP Client"
    participant Frontend as "Frontend"
    participant Server as "Server"
    participant Engine as "Strata Engine"
    participant Slots as "Batch Slots"

    Client->>Frontend: Chat completion request
    Frontend->>Server: Tokenized prompt + sampling options
    Server->>Server: Admit control line (serial)
    alt Solo path
        Server->>Engine: GEN
        Engine-->>Server: T / PP / DONE
        Server-->>Client: Tokens
    else Batch path
        Server->>Slots: Pick free slot
        Server->>Engine: BGEN
        loop Prompt chunks
            Engine-->>Server: PP (per chunk)
            alt Short waiting request
                Server->>Engine: BYIELD
                Engine-->>Server: YIELDED
            end
        end
        Engine-->>Server: BT (tokens)
        Engine-->>Server: BDONE (finish, decode_ms)
        Server-->>Client: Tokens
    end
```

**Diagram sources**
- [server.py:1504-1860](file://serve/server.py#L1504-L1860)
- [server.py:1860-1938](file://serve/server.py#L1860-L1938)
- [BATCHING.md:60-120](file://docs/BATCHING.md#L60-L120)

**Section sources**
- [BATCHING.md:1-30](file://docs/BATCHING.md#L1-L30)
- [server.py:922-980](file://serve/server.py#L922-L980)
- [server.py:1504-1860](file://serve/server.py#L1504-L1860)

## Detailed Component Analysis

### Slot-Based Request Allocation
Strata’s slot allocator maps incoming prompts to batch slots using three principles:

1. **Conversation reuse**: If a slot holds a prefix matching the prompt, it is preferred so the engine only reads the remainder.
2. **Turn checkpoint reuse**: If the prompt matches a saved turn boundary, the slot acts as a cache for the next turn without reprocessing history.
3. **Pipeline balance**: When `--batch-groups` is active, slots are chosen to avoid leaving GPU stages idle; empty slots are avoided when they would create gaps under a busy slot in the same group.

```mermaid
flowchart TD
    Start(["Admission complete"]) --> FreeSlots["Find free slots"]
    FreeSlots --> HasFree{"Any free slot?"}
    HasFree -->|No| Wait["Wait for slot"]
    HasFree -->|Yes| CheckPipeline["Check --batch-groups"]
    CheckPipeline --> PipelineActive{"Pipeline active?"}
    PipelineActive -->|Yes| FillHole["Prefer slot filling pipeline hole"]
    PipelineActive -->|No| MatchPrefix["Match longest held prefix or turn checkpoint"]
    FillHole --> MatchPrefix
    MatchPrefix --> BalancedGroup["Balance by group busy count"]
    BalancedGroup --> Assign["Assign slot and mark busy"]
    Assign --> End(["Start BGEN"])
    Wait --> End
```

**Diagram sources**
- [server.py:1860-1938](file://serve/server.py#L1860-L1938)
- [BATCHING.md:80-120](file://docs/BATCHING.md#L80-L120)

Key implementation details:

- Slot order spreads consecutive requests across pipeline groups.
- Held tokens include the prompt and generated tokens; turn checkpoints align with the default turn token.
- Pipelined groups do not keep every idle slot as a conversation cache because pad rows write into them.
- Slot reuse minimizes repeated prompt reads and improves latency for alternating conversations.

**Section sources**
- [server.py:922-980](file://serve/server.py#L922-L980)
- [server.py:1860-1938](file://serve/server.py#L1860-L1938)
- [BATCHING.md:60-120](file://docs/BATCHING.md#L60-L120)

### Concurrent Session Management
Each request owns its own session state inside a slot:

- A slot stores the prompt, generated tokens, and checkpoint at the last turn boundary.
- Follow-up turns reuse the slot if the prompt starts with the held tokens.
- A client disconnect sends `BSTOP`; the server waits for `BDONE` before marking the slot free.
- If a consumer leaves early after EOS, the server attempts to consume the immediate `BDONE` and otherwise releases the slot in the background.
- Orphaned busy flags are reclaimed after a timeout to prevent deadlocks.

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Reading : "prompt admitted"
    Reading --> Decoding : "prompt chunk finished"
    Decoding --> Reading : "next chunk"
    Decoding --> Finished : "DONE / BDONE"
    Reading --> Yielded : "BYIELD"
    Yielded --> Reading : "resume from slot"
    Reading --> Released : "client disconnect"
    Decoding --> Released : "client disconnect"
    Released --> Idle : "BDONE consumed"
    Finished --> Idle : "slot reused or freed"
```

**Diagram sources**
- [server.py:1346-1476](file://serve/server.py#L1346-L1476)
- [server.py:1504-1860](file://serve/server.py#L1504-L1860)

Resource isolation points:

- Each slot has its own session state, so concurrent conversations do not share decoded tensors.
- Prompt chunks belong to the requesting conversation; batch windows carry one token per row.
- Sampling draws are row-specific, using position-based counters.
- Conversation parking restores parked sessions before admission so alternate chats return quickly.

**Section sources**
- [server.py:1346-1476](file://serve/server.py#L1346-L1476)
- [server.py:1504-1860](file://serve/server.py#L1504-L1860)
- [BATCHING.md:100-160](file://docs/BATCHING.md#L100-L160)

### Prefill-Batch Architecture
Prefill and batching interact through chunked prompt reads and cooperative preemption:

- Long prompts are read in chunks (`--prefill`).
- After each chunk, the server decodes for half as long as the chunk took, controlled by `STRATA_BATCH_DECODE_SHARE`.
- If a shorter request is waiting while a long prompt is being read, the server sends `BYIELD`; the engine responds with `YIELDED`, allowing the short request to be admitted first.
- The long prompt resumes from the slot with the same chunk sequence.
- Requests left alone in a slot can return to the solo path to use MTP drafts again, subject to limits.

```mermaid
flowchart TD
    Start(["Long prompt begins"]) --> ChunkRead["Read prompt chunk"]
    ChunkRead --> DecodeShare["Decode for configured share"]
    DecodeShare --> CheckShort{"Short request waiting?"}
    CheckShort -->|Yes| Yield["Send BYIELD"]
    Yield --> ResumeLong["Resume long prompt from slot"]
    ResumeLong --> ChunkRead
    CheckShort -->|No| NextChunk{"More chunks?"}
    NextChunk -->|Yes| ChunkRead
    NextChunk -->|No| FinishPrompt["Prompt finished"]
    FinishPrompt --> Generate["Generate response"]
```

**Diagram sources**
- [server.py:1504-1860](file://serve/server.py#L1504-L1860)
- [BATCHING.md:90-130](file://docs/BATCHING.md#L90-L130)

Specialized prefiller planning:

- The prefiller plan targets phase-specialized weights for prompt processing, handing off GDN recurrence, QSA K/V, PLE history, and ordinary outputs to the frozen decoder.
- Batched-prefill routing capture records token-major expert IDs and router weights per MoE layer.
- The harness enforces required flags like `--spec` and `--prefill`, showing how acceptance tests exercise the serving path rather than bypassing it.

**Section sources**
- [PREFILLER.md:1-40](file://docs/PREFILLER.md#L1-L40)
- [PREFILLER.md:100-200](file://docs/PREFILLER.md#L100-L200)
- [b550_acceptance.py:1-80](file://scripts/b550_acceptance.py#L1-L80)

### Memory Utilization and Resource Isolation
Batching trades VRAM capacity for latency and throughput:

- Every slot reserves session state in VRAM; longer contexts increase KV cache cost.
- With KV streaming, pinned RAM holds the full KV cache while only a window remains in VRAM.
- Slots reduce the expert cache footprint because slot sessions occupy space that could hold routed experts.
- On CPU-heavy expert cards, batching mainly reduces waiting time; per-request speed may drop.
- On multi-GPU layer splits with enough VRAM, batching increases total throughput by keeping GPUs busy across conversations.

Exactness rules ensure deterministic behavior when comparing batch output with solo runs:

- Multi-token CPU expert kernels are enabled.
- PCIe fraction is fixed to avoid per-window expert placement changes.
- Adaptive tiering is disabled during comparison.
- Prompt reads beside decoding slots avoid borrowing experts from the expert cache.

**Section sources**
- [BATCHING.md:30-100](file://docs/BATCHING.md#L30-L100)
- [BATCHING.md:120-200](file://docs/BATCHING.md#L120-L200)
- [server.py:922-980](file://serve/server.py#L922-L980)

## Dependency Analysis
The batching system depends on several layers:

```mermaid
graph LR
    API["OpenAI / Anthropic API handlers"] --> Frontend["Frontend request normalization"]
    Frontend --> EngineWrapper["StrataEngine"]
    EngineWrapper --> Admission["Admission controller"]
    Admission --> SlotAllocator["Slot allocator"]
    SlotAllocator --> BatchGenerator["Batch generator"]
    BatchGenerator --> EngineProcess["Strata engine process"]
    EngineWrapper --> Metrics["Metrics and status endpoints"]
    Metrics --> Dashboard["Monitor / Prometheus"]
```

**Diagram sources**
- [server.py:5117-5150](file://serve/server.py#L5117-L5150)
- [server.py:3738-3810](file://serve/server.py#L3738-L3810)
- [server.py:1504-1860](file://serve/server.py#L1504-L1860)

Coupling and cohesion observations:

- `StrataEngine` owns all slot state, making it the central coordinator for batching.
- Admission and slot selection are tightly coupled to the engine’s control protocol (`GEN`, `BGEN`, `BYIELD`, `BSTOP`, `BDONE`).
- Metrics depend on both live request state and engine-reported fields.
- The frontend is loosely coupled: it produces prompts and consumes text deltas without owning concurrency.

Potential circular dependencies:

- None are evident in the Python service layer; concurrency is coordinated through locks, conditions, and queues rather than mutual imports.

External integration points:

- The C++ engine process is started once and communicates over stdin/stdout.
- Optional replicas split engines across GPU groups.
- Monitoring integrates with Prometheus naming conventions.

**Section sources**
- [server.py:5117-5150](file://serve/server.py#L5117-L5150)
- [server.py:3738-3810](file://serve/server.py#L3738-L3810)
- [server.py:6696-6845](file://serve/server.py#L6696-L6845)

## Performance Considerations

### Batch Size Tuning
Recommended approach:

- Start with `parallel 2` when expert cache fit allows it.
- Respect setup recommendations: on small VRAM cards, batching often reduces per-request speed but improves latency under concurrency.
- Use `--batch-groups auto` on layer splits unless you have measured a better grouping.
- Cap `parallel` at the engine’s maximum window rows; the code notes a default ceiling related to the verify window.

Tuning signals:

- Monitor `live.parallel`, `live.running`, and `live.waiting`.
- Watch per-slot states: idle, reading, or decoding.
- Observe `tok_s` and `tok_s_mean`; a rising `waiting` with low per-slot throughput suggests excessive batching.

**Section sources**
- [BATCHING.md:30-80](file://docs/BATCHING.md#L30-L80)
- [server.py:2670-2710](file://serve/server.py#L2670-L2710)
- [server.py:3738-3810](file://serve/server.py#L3738-L3810)

### Queue Management Strategies
Queue behavior:

- Requests wait for the control lines until a prompt read begins.
- While waiting, the server tracks prompt lengths and can admit shorter requests first.
- Once admitted, a request either runs solo or takes a batch slot.
- Slots are managed with per-slot queues for batch events.

Optimization techniques:

- Enable short-first admission with `STRATA_ADMIT_SHORT_FIRST` to reduce tail latency for short prompts.
- Tune `STRATA_BATCH_DECODE_SHARE` so long prompts do not starve other conversations.
- Use conversation parking to avoid re-reading long histories for alternating turns.

**Section sources**
- [server.py:1504-1860](file://serve/server.py#L1504-L1860)
- [BATCHING.md:90-140](file://docs/BATCHING.md#L90-L140)

### Throughput Optimization Techniques
High-throughput practices:

- Prefer multi-GPU layer splits with `--batch-groups` to pipeline work.
- Keep experts in VRAM where possible; batching helps total throughput more when expert cache pressure is lower.
- Avoid unnecessary adaptive tiering during comparisons to keep expert placement stable.
- Use `--trim-stage-weights` on explicit layer splits to free VRAM for the expert cache.
- Validate with tools such as `tools/batch_test.py` and `tools/batch_interleave_test.py`.

**Section sources**
- [BATCHING.md:120-200](file://docs/BATCHING.md#L120-L200)

## Troubleshooting Guide

### Common Symptoms and Diagnostics

| Symptom | Likely Cause | Diagnostic Action |
|---|---|---|
| High `waiting` with low throughput | Too many parallel slots or CPU-bound experts | Reduce `parallel`; check expert cache and per-slot tok/s |
| Slots stuck in `idle` while requests wait | Busy flag leak or orphaned slot | Look for orphan slot logs; restart engine if needed |
| Long prompts delay short requests | Cooperative preemption threshold too high | Adjust short-first admission and decode share |
| Engine exits unexpectedly | OOM or native verification failure | Check engine log tail and `death_note` |
| Batch output drifts compared to solo | Adaptive tiering or PCIe expert placement changed | Disable adaptive tiering and fix PCIe fraction for comparisons |

**Section sources**
- [server.py:1428-1476](file://serve/server.py#L1428-L1476)
- [server.py:1000-1141](file://serve/server.py#L1000-L1141)
- [BATCHING.md:120-200](file://docs/BATCHING.md#L120-L200)

### Monitoring Queue Depths and Slot Health
Use these metrics:

- `live.parallel`: number of batch slots.
- `live.running`: total requests in flight.
- `live.waiting`: requests waiting for control lines.
- `live.admitting`: requests currently taking control lines.
- `live.outside_slots`: running requests not yet in a slot.
- `live.slots`: per-slot state, held tokens, and throughput.

Prometheus exports follow llama-server naming for compatibility, while Strata adds request-level gauges.

**Section sources**
- [server.py:3738-3810](file://serve/server.py#L3738-L3810)

### Scaling Considerations
For high-throughput deployments:

- Run multiple instances behind a load balancer when a single engine cannot saturate hardware.
- Use data-parallel replicas to assign one engine per GPU group.
- Distribute traffic by user or tenant to improve conversation-cache hit rates.
- Monitor per-instance `live.parallel`, `live.waiting`, and VRAM usage.
- Tune `--batch-groups` per machine topology rather than using a uniform value everywhere.

Best practices for load balancing:

- Sticky routing per conversation improves slot reuse.
- Separate short interactive agents from long reasoning jobs to reduce contention.
- Scale horizontally before increasing `parallel` beyond what VRAM and expert cache support.

**Section sources**
- [server.py:6696-6845](file://serve/server.py#L6696-L6845)
- [BATCHING.md:140-200](file://docs/BATCHING.md#L140-L200)

## Conclusion
Strata’s batching and concurrency model centers on slot-based allocation, pipeline-aware grouping, and conversation caching. It is designed to reduce waiting time under concurrency while preserving deterministic arithmetic where configured. Effective operation requires balancing `parallel` against VRAM and expert cache capacity, tuning prefill-batch interactions, and monitoring queue depth and slot health. For high-throughput production workloads, combine reasonable batch sizes, layered GPU splitting, conversation affinity, and horizontal scaling across replicas.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Configuration Examples

- Enable batching in the model configuration:

  - Add `parallel` with a small integer.
  - For layer splits, add `--batch`, `--batch-groups`, and optionally `--trim-stage-weights`.

- Environment variables affecting batching:

  - `STRATA_BATCH_MTP`: enable grouped MTP proposals per slot.
  - `STRATA_PARALLEL_SOLO`: disable returning to the solo path when a slot becomes idle.
  - `STRATA_ADMIT_SHORT_FIRST`: admit shorter waiting prompts first.
  - `STRATA_BATCH_DECODE_SHARE`: control decode time relative to prompt chunk time.

**Section sources**
- [BATCHING.md:30-80](file://docs/BATCHING.md#L30-L80)
- [server.py:2670-2710](file://serve/server.py#L2670-L2710)
- [server.py:1504-1860](file://serve/server.py#L1504-L1860)

### Acceptance and Testing Notes
The acceptance harness includes batch-related flags and enforces serving-mode flags, demonstrating that batching is part of the validated serving path rather than an isolated offline mode.

**Section sources**
- [b550_acceptance.py:1-80](file://scripts/b550_acceptance.py#L1-L80)