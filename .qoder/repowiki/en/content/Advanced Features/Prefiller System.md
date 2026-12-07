# Prefiller System

<cite>
**Referenced Files in This Document**
- [PREFILLER.md](file://docs/PREFILLER.md)
- [prefill.hpp](file://include/strata/prefill/prefill.hpp)
- [prefill.cpp](file://src/prefill/prefill.cpp)
- [mtp.hpp](file://include/strata/core/mtp.hpp)
- [mtp.cpp](file://src/core/mtp.cpp)
- [controller.hpp](file://include/strata/spec/controller.hpp)
- [draft_policy.hpp](file://include/strata/spec/draft_policy.hpp)
- [server.py](file://serve/server.py)
- [mtp_fetch.py](file://tools/mtp_fetch.py)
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
This document explains Strata’s prefiller system and speculative decoding capabilities with a focus on prompt-phase optimization, Multi-Token Prediction (MTP) draft tokens, configuration, routing strategies, integration with the generation pipeline, and performance trade-offs.

The prefiller accelerates the prompt phase by processing token positions through chunked GEMMs, MoE expert execution, recurrent state updates, and KV/indexer maintenance. It also integrates an MTP draft layer that predicts future tokens from prompt residuals to accelerate subsequent decode steps. Speculative decoding is coordinated by a controller and policy that choose between no drafting, suffix lookup drafts, and MTP drafts based on measured acceptance and cost estimates.

## Project Structure
The relevant code spans documentation, C++ prefill implementation, MTP drafter implementation, speculative decoding policy headers, server-side argument handling, and tools for fetching MTP weights.

```mermaid
graph TB
    Docs["docs/PREFILLER.md<br/>Prefiller architecture and planning"]
    PrefillH["include/strata/prefill/prefill.hpp<br/>Prefill class and hooks"]
    PrefillCpp["src/prefill/prefill.cpp<br/>Chunked prompt execution,<br/>expert staging, routing capture"]
    MtpH["include/strata/core/mtp.hpp<br/>MtpDrafter interface"]
    MtpCpp["src/core/mtp.cpp<br/>Draft layer load, prefill, chain, sampling"]
    SpecCtrl["include/strata/spec/controller.hpp<br/>Speculative step controller"]
    SpecPol["include/strata/spec/draft_policy.hpp<br/>MTP vs suffix policy"]
    Serve["serve/server.py<br/>Server arguments, metrics, hints"]
    Fetch["tools/mtp_fetch.py<br/>Fetch MTP tensors safely"]

    Docs --> PrefillH
    Docs --> PrefillCpp
    PrefillH --> MtpH
    PrefillCpp --> MtpCpp
    MtpH --> SpecCtrl
    MtpH --> SpecPol
    Serve --> MtpH
    Serve --> PrefillH
    Fetch --> MtpH
```

**Diagram sources**
- [PREFILLER.md:1-327](file://docs/PREFILLER.md#L1-L327)
- [prefill.hpp:1-282](file://include/strata/prefill/prefill.hpp#L1-L282)
- [prefill.cpp:1-200](file://src/prefill/prefill.cpp#L1-L200)
- [mtp.hpp:1-200](file://include/strata/core/mtp.hpp#L1-L200)
- [mtp.cpp:1-250](file://src/core/mtp.cpp#L1-L250)
- [controller.hpp:1-73](file://include/strata/spec/controller.hpp#L1-L73)
- [draft_policy.hpp:1-64](file://include/strata/spec/draft_policy.hpp#L1-L64)
- [server.py:401-424](file://serve/server.py#L401-L424)
- [mtp_fetch.py:1-180](file://tools/mtp_fetch.py#L1-L180)

**Section sources**
- [PREFILLER.md:1-327](file://docs/PREFILLER.md#L1-L327)
- [prefill.hpp:1-282](file://include/strata/prefill/prefill.hpp#L1-L282)
- [mtp.hpp:1-200](file://include/strata/core/mtp.hpp#L1-L200)

## Core Components
- **Prefill**: Processes prompt positions in chunks across layers, handles resident and streamed experts, supports peer expert computation, stage-splitting, routing capture, and an MTP draft-KV hook.
- **MtpDrafter**: Implements the MTP draft layer: loading tensors, maintaining K/V state, batching prompt cells into draft K/V, generating draft chains, supporting coupled draft sampling and probabilistic draft acceptance.
- **Speculative Controller**: Chooses per-step whether to draft none, use suffix lookup, or use MTP, balancing expected accepted tokens against verification and drafting costs.
- **Draft Policy**: Adapts window sizes and chooses between MTP and suffix lookup windows based on measured round times and acceptance rates.
- **Server Integration**: Parses arguments, exposes draft telemetry, warns about draft head VRAM issues, and controls batch-mtp behavior.
- **MTP Fetch Tool**: Downloads only the required MTP tensors with pinned SHA256 verification and safe range requests.

**Section sources**
- [prefill.hpp:1-282](file://include/strata/prefill/prefill.hpp#L1-L282)
- [mtp.hpp:1-200](file://include/strata/core/mtp.hpp#L1-L200)
- [controller.hpp:1-73](file://include/strata/spec/controller.hpp#L1-L73)
- [draft_policy.hpp:1-64](file://include/strata/spec/draft_policy.hpp#L1-L64)
- [server.py:401-424](file://serve/server.py#L401-L424)
- [mtp_fetch.py:1-180](file://tools/mtp_fetch.py#L1-L180)

## Architecture Overview
The prefiller runs during prompt processing and can prepare draft-token K/V for the MTP layer. The main decoder then uses speculative decoding to accept multiple tokens when they are verified.

```mermaid
sequenceDiagram
    participant Client as "Client"
    participant Server as "serve/server.py"
    participant Engine as "Prefill / Generation Pipeline"
    participant Prefill as "Prefill::run"
    participant Mtp as "MtpDrafter"
    participant Verify as "Verification Step"

    Client->>Server: "Request with prompt and optional MTP settings"
    Server->>Engine: "Dispatch request"
    Engine->>Prefill: "Run prompt chunks"
    Prefill->>Mtp: "Draft K/V from residual rows (on_chunk)"
    Mtp-->>Prefill: "Draft K/V ready"
    Prefill-->>Engine: "Prompt state advanced"
    Engine->>Verify: "Decode loop"
    Verify->>Mtp: "Generate draft tokens"
    Mtp-->>Verify: "Draft tokens and probabilities"
    Verify-->>Engine: "Accepted tokens"
    Engine-->>Server: "Tokens + draft telemetry"
    Server-->>Client: "Response stream"
```

**Diagram sources**
- [prefill.hpp:1-282](file://include/strata/prefill/prefill.hpp#L1-L282)
- [mtp.hpp:1-200](file://include/strata/core/mtp.hpp#L1-L200)
- [server.py:3821-3822](file://serve/server.py#L3821-L3822)

## Detailed Component Analysis

### Prefill System
The `Prefill` class processes prompts in chunks through all model layers. Key responsibilities include:
- Chunked prompt execution via `run`.
- Expert residency management: resident experts served directly; non-resident experts staged through a pinned ring.
- Peer expert offloading for multi-GPU setups.
- Layer splitting and pipelined chunk planning.
- Routing capture callbacks for diagnostics.
- MTP draft-KV preparation through `on_chunk`, delegating to `draft_kv`.

Important configuration surfaces:
- Chunk sizing and streaming thresholds such as `stream_all_min_tokens`, `pipeline_chunk`, and `ring_slots_for`.
- Pinned host memory share for DMA.
- CPU fallback share for small routed expert sets.
- Borrowed buffer layout for reused memory regions.

```mermaid
flowchart TD
    Start(["Prefill::run"]) --> Chunk["Process next chunk"]
    Chunk --> Experts{"Experts resident?"}
    Experts -->|Yes| Resident["Read resident experts"]
    Experts -->|No| Stage["Stage non-resident experts"]
    Stage --> Ring["Use pinned ring"]
    Resident --> Compute["Compute layer output"]
    Ring --> Compute
    Compute --> NextLayer["Next layer"]
    NextLayer --> MoreChunks{"More chunks?"}
    MoreChunks -->|Yes| Chunk
    MoreChunks -->|No| OnChunk["Call on_chunk for MTP draft K/V"]
    OnChunk --> Done(["Return"])
```

**Diagram sources**
- [prefill.hpp:1-282](file://include/strata/prefill/prefill.hpp#L1-L282)
- [prefill.cpp:1-200](file://src/prefill/prefill.cpp#L1-L200)

**Section sources**
- [prefill.hpp:1-282](file://include/strata/prefill/prefill.hpp#L1-L282)
- [prefill.cpp:1-200](file://src/prefill/prefill.cpp#L1-L200)

#### Prefill Configuration Options
- Chunk and pipeline control:
  - `stream_all_min_tokens`: threshold where every expert streams instead of routed-only staging.
  - `pipeline_chunk`: calculates optimal chunk size for layer-split pipelines.
  - `set_pipe` / `pipe_setting` / `pipe_key`: configure pipelining mode.
  - `force_chunk`: override chunking for planned segments.
- Memory and staging:
  - `set_pinned_share`: proportion of experts eligible for direct DMA from pinned RAM.
  - `bytes_needed`, `bytes_needed_owned`, `bytes_needed_no_ring`: memory budgeting helpers.
  - `ring_max_slots`, `ring_default_slots`, `ring_cap_for`, `ring_slots_for`: ring capacity tuning.
  - `slot_guard_bytes`: MMQ direct-read guard size.
- Diagnostics and hooks:
  - `on_routing`: callback invoked after MoE routing with actual token-major expert IDs and weights.
  - `on_stage_chunk`: mid-prompt checkpoint hook for split stages.
  - `should_stop`: cancellation check before each chunk.

**Section sources**
- [prefill.hpp:1-282](file://include/strata/prefill/prefill.hpp#L1-L282)

### MTP Draft Layer
`MtpDrafter` implements the multi-token prediction draft layer used for speculative decoding. It loads prepared MTP tensors, maintains its own QSA-style K/V state, batches prompt cells into draft K/V, and generates draft token chains.

Key behaviors:
- Loading and binding:
  - `load`: reads MTP runtime artifacts and allocates buffers.
  - `bind`: binds weights, draft head, and residual window.
  - `bind_bytes`: estimates VRAM needed for draft head and vocabulary subset.
- Prompt integration:
  - `prefill`: fills draft K/V from residual rows and next tokens.
  - `prepare_prefill` / `reserve_prefill`: graph capture and reservation for concurrent prompt reading.
- Draft generation:
  - `draft` / `draft_first`: generate up to `max_drafts` tokens.
  - `chain_launch` / `prepare_chain`: asynchronous chain launches with optional teacher forcing.
- Sampling and acceptance:
  - Coupled draft sampling: aligns draft randomness with target chain.
  - Probabilistic draft acceptance: exposes draft distributions for controlled acceptance.

```mermaid
classDiagram
    class MtpDrafter {
        +load(rt_dir, g, ss, max_t, err, window, shared) bool
        +bind(wt, head, window_R, err, shared) bool
        +prefill(R_rows, next_tokens, n, cell0, err, sync) bool
        +draft(T, tokens, p, a, drafts, err, probs, min_p, n_drafts) bool
        +draft_first(T, R_row, token, cell, drafts, err, probs, min_p, n_drafts) bool
        +prepare_chain(err) bool
        +chain_launch(T, tokens, p, a, force, n_force, n_out, n_early, err) bool
        +chain_poll(err) int
        +chain_outputs_ready(err) int
        +kv_restore(upto) void
        +set_hnorm_per_stream(on) void
        +set_q4(proj, head) void
        +set_draft_vocab(path) void
        +set_route_resident(res_row, margin, lo, hi) void
        +set_draft_sampling(sp) void
        +set_draft_history(tail, n_tail, next) void
        +kv_state() QsaState
        +top2(j) int32_t
        +max_t() int
        +vram_bytes() uint64_t
        +stream() cudaStream_t
        +idle(err) bool
    }
```

**Diagram sources**
- [mtp.hpp:1-200](file://include/strata/core/mtp.hpp#L1-L200)
- [mtp.cpp:1-250](file://src/core/mtp.cpp#L1-L250)

**Section sources**
- [mtp.hpp:1-200](file://include/strata/core/mtp.hpp#L1-L200)
- [mtp.cpp:1-250](file://src/core/mtp.cpp#L1-L250)

#### MTP Enablement and Artifacts
- Artifacts:
  - MTP tensors are fetched using `tools/mtp_fetch.py`, which performs safe HTTP range requests and verifies SHA256 values against a pinned revision.
  - The drafter expects prepared runtime directories produced by MTP tooling.
- Runtime options:
  - Draft vocabulary selection reduces VRAM pressure for the draft head.
  - Optional quantized projections and draft head reduce draft-step bandwidth at the cost of draft quality.
  - Per-stream hyper-connection normalization can be enabled to match reference behavior.
  - Route residency bias is available for experimental alignment with verifier routing.

**Section sources**
- [mtp_fetch.py:1-180](file://tools/mtp_fetch.py#L1-L180)
- [mtp.hpp:1-200](file://include/strata/core/mtp.hpp#L1-L200)
- [mtp.cpp:1-250](file://src/core/mtp.cpp#L1-L250)

### Speculative Decoding Control
Speculative decoding coordinates draft proposals and verification.

- **Controller**:
  - Selects among none, suffix lookup, and MTP drafting.
  - Uses running acceptance estimates and a cost model to maximize expected committed tokens per millisecond.
  - Exposes `K_MAX = 8` draft limit and configurable per-step cost parameters.
- **Draft Policy**:
  - Chooses window sizes and whether to append suffix lookup chains after MTP windows.
  - Learns acceptance and round-time patterns online and adapts choices accordingly.

```mermaid
flowchart TD
    Start(["Step Start"]) --> Estimate["Estimate acceptance and cost"]
    Estimate --> Choice{"Best source?"}
    Choice -->|None| Decode["Plain decode"]
    Choice -->|Lookup| Lookup["Suffix lookup window"]
    Choice -->|MTP| Mtp["MTP draft window"]
    Lookup --> Verify["Verify proposed tokens"]
    Mtp --> Verify
    Decode --> Verify
    Verify --> Update["Update acceptance estimates"]
    Update --> End(["Step End"])
```

**Diagram sources**
- [controller.hpp:1-73](file://include/strata/spec/controller.hpp#L1-L73)
- [draft_policy.hpp:1-64](file://include/strata/spec/draft_policy.hpp#L1-L64)

**Section sources**
- [controller.hpp:1-73](file://include/strata/spec/controller.hpp#L1-L73)
- [draft_policy.hpp:1-64](file://include/strata/spec/draft_policy.hpp#L1-L64)

### Prefiller Planning and Routing Strategy
The prefill planner produces a manifest describing selected experts, coverage measures, and deployment constraints.

Key planning inputs:
- Pack index and native-expert metadata.
- Expert-ID mapping sidecar for physical-to-source translation.
- Routing traces in legacy or STRP v2 batched format.
- Optional expert profiles for deterministic ranking.

Routing strategy details:
- Trace domains support physical or source expert IDs.
- Weighted or unit-weight routing evidence is supported.
- Manifest records coverage measure type and value, selected experts, and physical slot mappings.
- Strict validation rejects malformed traces, wrong magic/version fields, duplicate experts, partial layers, and incompatible formats.

Runtime capture:
- `on_routing` captures actual token-major expert IDs and router weights after each MoE layer.
- Capture avoids timing instrumentation and does not alter routing decisions.

**Section sources**
- [PREFILLER.md:1-327](file://docs/PREFILLER.md#L1-L327)

### Integration with Main Generation Pipeline
The prefiller integrates into the engine’s prompt path and hands off normal decode state afterward.

Integration points:
- `Prefill::run` advances session state through prompt chunks.
- `Prefill::on_chunk` allows MTP draft-KV construction from final residual rows.
- Server parses MTP-related arguments, reports draft telemetry, and warns when draft head VRAM fails.
- Batch-mtp controls allow waves larger than the engine’s default batch window.

```mermaid
sequenceDiagram
    participant Engine as "Generation Pipeline"
    participant Prefill as "Prefill"
    participant Mtp as "MtpDrafter"
    participant Server as "serve/server.py"

    Engine->>Prefill: "prompt(tokens, pos0, n)"
    Prefill->>Mtp: "draft_kv(R_rows, next_tokens, n, cell0)"
    Mtp-->>Prefill: "draft K/V ready"
    Prefill-->>Engine: "prompt completed"
    Engine->>Server: "report draft metrics"
    Server-->>Engine: "adjust batch-mtp or warn"
```

**Diagram sources**
- [prefill.hpp:1-282](file://include/strata/prefill/prefill.hpp#L1-L282)
- [server.py:3821-3822](file://serve/server.py#L3821-L3822)
- [server.py:2676-2694](file://serve/server.py#L2676-L2694)

**Section sources**
- [prefill.hpp:1-282](file://include/strata/prefill/prefill.hpp#L1-L282)
- [server.py:401-424](file://serve/server.py#L401-L424)
- [server.py:2676-2694](file://serve/server.py#L2676-L2694)

## Dependency Analysis
The prefiller depends on core model geometry, session state, expert sources, kernels, and MTP components. The speculative subsystem depends on draft sources, policies, and sampler interfaces.

```mermaid
graph LR
    Prefill["Prefill"]
    Session["SessionState"]
    Geometry["ModelGeometry"]
    ExpertSource["ExpertSource"]
    ExpertCache["ExpertCache"]
    Mtp["MtpDrafter"]
    SpecCtrl["spec::Controller"]
    SpecPol["spec::DraftPolicy"]
    NativeHead["NativeHead"]

    Prefill --> Session
    Prefill --> Geometry
    Prefill --> ExpertSource
    Prefill --> ExpertCache
    Prefill --> Mtp
    Mtp --> NativeHead
    Mtp --> SpecCtrl
    Mtp --> SpecPol
```

**Diagram sources**
- [prefill.hpp:1-282](file://include/strata/prefill/prefill.hpp#L1-L282)
- [mtp.hpp:1-200](file://include/strata/core/mtp.hpp#L1-L200)
- [controller.hpp:1-73](file://include/strata/spec/controller.hpp#L1-L73)
- [draft_policy.hpp:1-64](file://include/strata/spec/draft_policy.hpp#L1-L64)

**Section sources**
- [prefill.hpp:1-282](file://include/strata/prefill/prefill.hpp#L1-L282)
- [mtp.hpp:1-200](file://include/strata/core/mtp.hpp#L1-L200)

## Performance Considerations
- **Prefill chunk sizing**: Larger chunks reduce overhead but increase memory usage. The prefiller provides helpers to estimate bytes needed and auto-tune ring capacity.
- **Expert staging**: Streaming non-resident experts through a pinned ring overlaps PCIe transfer with compute. A minimum token threshold switches to full expert streaming.
- **CPU fallback**: Small routed expert sets can optionally run on the CPU pool to avoid PCIe bottlenecks, with measured sharing heuristics.
- **MTP draft bandwidth**: Quantizing draft projections and draft head reduces per-draft bandwidth at potential quality cost.
- **Speculative acceptance**: The controller and policy adapt to workload-specific acceptance and cost characteristics. High acceptance improves throughput; low acceptance adds verification overhead.
- **Batch-mtp**: Waves larger than the engine’s default batch window can improve utilization but require careful resource monitoring.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common prefiller and MTP issues:

- **Draft head VRAM failure**:
  - Symptom: startup stops because the draft head does not fit VRAM.
  - Resolution: use a smaller draft vocabulary subset and rebuild once.
  - Reference: server hint logic around draft head failures.
- **Range request problems with MTP fetch**:
  - Symptom: mirror ignores Range header or returns wrong content length.
  - Resolution: ensure HTTP 206 with correct Content-Range; verify SHA256 against pinned revision.
- **Routing capture refuses flags**:
  - Symptom: enabling literal batched prefill routing capture while prefill chunk bypasses expected paths.
  - Resolution: adjust prefill chunk thresholds so capture remains valid; avoid batch slots and BYIELD modes for capture.
- **MTP draft quality differences**:
  - Symptom: draft outputs differ slightly from reference due to FP16 GEMMs or quantized projections.
  - Resolution: understand that draft quality is separate from verified output correctness; tune MTP options carefully.

**Section sources**
- [server.py:401-424](file://serve/server.py#L401-L424)
- [mtp_fetch.py:1-180](file://tools/mtp_fetch.py#L1-L180)
- [prefill.hpp:1-282](file://include/strata/prefill/prefill.hpp#L1-L282)

## Conclusion
Strata’s prefiller accelerates prompt processing through chunked execution, expert residency management, and flexible routing capture. Its integration with the MTP draft layer enables speculative decoding that can significantly improve token throughput when draft acceptance is strong. The speculative controller and policy provide adaptive decision-making based on measured acceptance and cost. Operators should tune chunk sizes, expert staging, draft vocabulary, and batch-mtp settings according to their workload patterns, and monitor draft acceptance and VRAM usage to maintain stable performance.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Enabling MTP and Measuring Throughput Improvements
- Prepare MTP artifacts using the fetch tool and verify SHA256 integrity.
- Configure draft vocabulary to balance VRAM usage and draft-head performance.
- Enable batch-mtp if higher parallelism is beneficial and resources allow.
- Monitor draft metrics exposed by the server:
  - Drafts offered.
  - Drafts accepted.
  - Prefill tokens-per-second mean.

**Section sources**
- [mtp_fetch.py:1-180](file://tools/mtp_fetch.py#L1-L180)
- [server.py:3821-3822](file://serve/server.py#L3821-L3822)
- [server.py:2676-2694](file://serve/server.py#L2676-L2694)