# Advanced Features

<cite>
**Referenced Files in This Document**   
- [README.md](file://README.md)
- [serve/server.py](file://serve/server.py)
- [serve/images.py](file://serve/images.py)
- [serve/mcp.py](file://serve/mcp.py)
- [tools/strata_mcp.py](file://tools/strata_mcp.py)
- [docs/MCP_SERVER.md](file://docs/MCP_SERVER.md)
- [serve/prometheus.py](file://serve/prometheus.py)
- [docs/monitoring/prometheus.yml](file://docs/monitoring/prometheus.yml)
- [docs/monitoring/grafana-strata.json](file://docs/monitoring/grafana-strata.json)
- [docs/BATCHING.md](file://docs/BATCHING.md)
- [docs/PREFILLER.md](file://docs/PREFILLER.md)
- [docs/STRIX_HALO.md](file://docs/STRIX_HALO.md)
- [serve/replicas.py](file://serve/replicas.py)
- [docs/MULTI_GPU.md](file://docs/MULTI_GPU.md)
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
This document explains Strata’s advanced features beyond basic text generation: multimodal vision processing through `mmproj` files, MCP server integration for tool-use and assistant management, batching and concurrency mechanisms, the Flash-Next prefiller system and speculative decoding with MTP, Prometheus-based monitoring and Grafana dashboards, Strix Halo optimizations, data-parallel replicas that act as a dynamic identity-aware routing layer, and enterprise-grade deployment patterns. It is intended for operators, platform engineers, and advanced users who need high-throughput, observable, and multi-modal local LLM serving.

## Project Structure
The relevant code lives across three layers:
- HTTP/API surface: `serve/server.py`, `serve/images.py`, `serve/mcp.py`.
- Assistant-facing MCP server: `tools/strata_mcp.py`.
- Observability and documentation: `serve/prometheus.py`, `docs/monitoring/*`, plus feature docs under `docs/`.

```mermaid
graph TB
  Client["Client or Agent"] --> Server["HTTP Server<br/>serve/server.py"]
  Server --> Vision["Vision Encoder<br/>mmproj + strata-vision"]
  Server --> ImageGen["Image Generation<br/>serve/images.py"]
  Server --> McpHub["MCP Tool Hub<br/>serve/mcp.py"]
  Server --> Metrics["Prometheus /metrics<br/>serve/prometheus.py"]
  Assistant["AI Assistant Client"] --> AssistantMCP["Strata MCP Server<br/>tools/strata_mcp.py"]
  AssistantMCP --> Setup["Setup / Engine Scripts"]
  Server --> Replicas["Replica Router<br/>serve/replicas.py"]
  Replicas --> Engines["Independent Engine Groups"]
```

**Diagram sources**
- [serve/server.py:1-40](file://serve/server.py#L1-L40)
- [serve/images.py:1-30](file://serve/images.py#L1-L30)
- [serve/mcp.py:1-20](file://serve/mcp.py#L1-L20)
- [tools/strata_mcp.py:1-25](file://tools/strata_mcp.py#L1-L25)
- [serve/prometheus.py:1-15](file://serve/prometheus.py#L1-L15)
- [serve/replicas.py:1-25](file://serve/replicas.py#L1-L25)

**Section sources**
- [README.md:1-60](file://README.md#L1-L60)

## Core Components
- **Vision encoder**: A resident `strata-vision` process using the model’s `mmproj` file converts attached images into embeddings that reach the engine as `GENI` commands.
- **Image generation**: An optional endpoint runs Qwen-Image-2.1-Turbo via `sd-cli`, sharing GPU time with the text engine under configurable policies.
- **MCP integration**: Two distinct roles exist:
  - The model calls external tools from user-configured MCP servers through `serve/mcp.py`.
  - An AI assistant manages Strata through `tools/strata_mcp.py`.
- **Batching and concurrency**: Optional batch slots (`--batch N`) decode multiple conversations per verify window; grouped MTP can be enabled per slot.
- **Prefiller and speculative decoding**: The Flash-Next prefiller planner targets prompt-only auxiliary weights; speculative decoding uses MTP draft tokens exposed through metrics and configuration.
- **Monitoring**: `/metrics` exports vLLM-compatible names plus Strata-specific gauges, counters, and latency histograms consumed by Prometheus and Grafana.
- **Strix Halo**: Experimental HIP backend optimizations for Ryzen AI Max APUs with unified memory, gfx11 matrix cores, and tuned hipBLASLt tables.
- **Dynamic identity routing**: Data-parallel replicas route requests based on cached conversation prefixes and load, keeping each conversation sticky until waiting becomes more expensive than re-reading.

**Section sources**
- [serve/server.py:1-40](file://serve/server.py#L1-L40)
- [serve/images.py:1-40](file://serve/images.py#L1-L40)
- [serve/mcp.py:1-30](file://serve/mcp.py#L1-L30)
- [tools/strata_mcp.py:1-25](file://tools/strata_mcp.py#L1-L25)
- [docs/BATCHING.md:1-40](file://docs/BATCHING.md#L1-L40)
- [docs/PREFILLER.md:1-40](file://docs/PREFILLER.md#L1-L40)
- [serve/prometheus.py:1-25](file://serve/prometheus.py#L1-L25)
- [docs/STRIX_HALO.md:1-30](file://docs/STRIX_HALO.md#L1-L30)
- [serve/replicas.py:1-35](file://serve/replicas.py#L1-L35)

## Architecture Overview
Strata exposes OpenAI-compatible chat endpoints, Anthropic messages, responses, image generation, status, and MCP discovery. Requests are parsed, images are encoded when present, prompts are routed to a single resident engine or one of several replicas, and outputs are streamed back. Monitoring collects request-level latency histograms and live state.

```mermaid
sequenceDiagram
    participant Client as "Client"
    participant HTTP as "serve/server.py"
    participant Vision as "Vision Encoder"
    participant Engine as "Engine Process"
    participant Metrics as "Prometheus Export"

    Client->>HTTP: "POST /v1/chat/completions"
    HTTP->>HTTP: "Parse prompt and media"
    alt "Request contains images"
        HTTP->>Vision: "Encode images via mmproj"
        Vision-->>HTTP: "Embeddings file path"
        HTTP->>Engine: "GENI with embeddings"
    else "Text-only"
        HTTP->>Engine: "GEN"
    end
    Engine-->>HTTP: "Token stream"
    HTTP-->>Client: "Streamed response"
    HTTP->>Metrics: "Observe TTFT, ITL, E2E"
```

**Diagram sources**
- [serve/server.py:13-18](file://serve/server.py#L13-L18)
- [serve/server.py:1570-1690](file://serve/server.py#L1570-L1690)
- [serve/server.py:2275-2345](file://serve/server.py#L2275-L2345)
- [serve/prometheus.py:40-120](file://serve/prometheus.py#L40-L120)

## Detailed Component Analysis

### Vision Processing and Multimodal Input Handling
Vision support is opt-in through a `vision` section in the run configuration. When enabled, the server starts a dedicated `strata-vision` process that loads the model’s `mmproj` file and an image model. Incoming OpenAI `image_url` parts and Anthropic image blocks (base64, HTTP(S) URLs, or local paths) are normalized, converted to PNG when necessary, and encoded into a combined temporary file. That file is passed to the engine as `GENI`, so the model receives image embeddings rather than raw pixels.

Key behaviors:
- Combined embedding files are written to shared memory when available, otherwise to a temporary directory.
- The vision encoder can be started on demand and released after use; elastic mode may hold VRAM reserved for it.
- If the config advertises vision but the engine was not started with `--vision`, the server adds it automatically and warns.
- Vision start failures produce structured error hints, including GPU context conflicts.

```mermaid
flowchart TD
    Start(["Incoming Chat Request"]) --> HasImages{"Contains image_url or image block?"}
    HasImages -->|No| SendGen["Send GEN to engine"]
    HasImages -->|Yes| Normalize["Normalize base64, URL, or local path"]
    Normalize --> Convert["Convert unsupported formats to PNG"]
    Convert --> Encode["Call strata-vision with mmproj"]
    Encode --> EmbedPath["Write combined embeddings file"]
    EmbedPath --> SendGeni["Send GENI with embeddings path"]
    SendGen --> End(["Response Stream"])
    SendGeni --> End
```

**Diagram sources**
- [serve/server.py:13-18](file://serve/server.py#L13-L18)
- [serve/server.py:110-124](file://serve/server.py#L110-L124)
- [serve/server.py:1573-1573](file://serve/server.py#L1573-L1573)
- [serve/server.py:2275-2345](file://serve/server.py#L2275-L2345)
- [serve/server.py:2648-2659](file://serve/server.py#L2648-L2659)

**Section sources**
- [serve/server.py:110-124](file://serve/server.py#L110-L124)
- [serve/server.py:1573-1573](file://serve/server.py#L1573-L1573)
- [serve/server.py:2249-2345](file://serve/server.py#L2249-L2345)
- [serve/server.py:2648-2659](file://serve/server.py#L2648-L2659)

#### Image Generation Endpoint
`POST /v1/images/generations` runs Qwen-Image-2.1-Turbo through stable-diffusion.cpp’s `sd-cli`. Each image job takes the service’s FIFO turn so no chat turn runs on the GPU concurrently. The GPU policy determines whether the text engine stays loaded, shrinks its expert cache, unloads and restores the session, or auto-selects among those options.

Important constraints:
- Output format is limited to PNG.
- Size must be a multiple of 32 within configured bounds.
- The process releases all GPU memory between jobs.
- Optional native DiT runner can be selected through the image configuration.

**Section sources**
- [serve/images.py:1-40](file://serve/images.py#L1-L40)
- [serve/images.py:60-140](file://serve/images.py#L60-L140)
- [serve/images.py:140-200](file://serve/images.py#L140-L200)

### MCP Server Integration
There are two complementary MCP integrations:

1. **Model calling your tools**: `serve/mcp.py` implements the Model Context Protocol client used by the web app. You list MCP servers in the run configuration, and Strata offers their tools to the model as OpenAI function tools named `<server>__<tool>`. Stdio and Streamable HTTP transports are supported without an MCP SDK.
2. **Assistant managing Strata**: `tools/strata_mcp.py` is an MCP server that lets Claude Code, Cursor, VS Code, Codex, or another assistant install, start, stop, benchmark, and inspect Strata.

```mermaid
classDiagram
    class McpHub {
        +hub_from_config()
        +list_tools()
        +call_tool(name, params)
        -transports : dict
        -servers : list
    }

    class StdioTransport {
        +start()
        +request(method, params, timeout, cancel)
        -proc : subprocess
        -pending : dict
        -stderr : deque
    }

    class StrataMcpServer {
        +strata_status()
        +strata_models()
        +strata_install()
        +strata_start()
        +strata_stop()
        +strata_logs()
        +strata_benchmark()
        +strata_connect_info()
    }

    McpHub --> StdioTransport : "manages"
    StrataMcpServer --> Subprocess : "controls setup and engine"
```

**Diagram sources**
- [serve/mcp.py:1-40](file://serve/mcp.py#L1-L40)
- [serve/mcp.py:120-210](file://serve/mcp.py#L120-L210)
- [tools/strata_mcp.py:1-40](file://tools/strata_mcp.py#L1-L40)

Behavioral details:
- Tools from MCP servers are offered only to requests that explicitly ask for them; this keeps non-web clients unaffected.
- MCP tool results are capped at a configurable character limit so large trees or pages do not overflow the model context.
- Failed MCP calls return structured “error:” results so the model can react instead of breaking the chat.
- The assistant MCP server validates arguments against setup choices, never executes arbitrary shell commands, restricts managed processes to those it started, and refuses network exposure itself.

**Section sources**
- [serve/server.py:1-40](file://serve/server.py#L1-L40)
- [serve/mcp.py:1-60](file://serve/mcp.py#L1-L60)
- [serve/mcp.py:120-210](file://serve/mcp.py#L120-L210)
- [tools/strata_mcp.py:1-80](file://tools/strata_mcp.py#L1-L80)
- [docs/MCP_SERVER.md:1-60](file://docs/MCP_SERVER.md#L1-L60)

### Batching and Concurrency for High Throughput
By default, Strata serves one request at a time. With `--batch N` (also `"parallel": N`), up to N conversations decode together in verify windows. This amortizes dense weight reads and shared experts across conversations.

Key concepts:
- **Slots**: Each batch slot holds full conversation state, including GDN recurrence, QSA K/V, indexer state, and PLE history.
- **Admission**: New prompts are read through the normal prompt path, then copied into a slot. Long prompts give cooperative yield to shorter waits at chunk boundaries.
- **Solo vs batch**: A request alone prefers the solo path with MTP drafts; when alone inside a slot it returns to the solo path.
- **Grouped MTP**: With `--batch-mtp`, each slot verifies one MTP proposal per window.
- **Exactness**: Greedy batch output is verified token-by-token against solo runs under controlled settings.

```mermaid
flowchart TD
    Arrive(["New Request"]) --> SlotsFree{"Batch Slot Free?"}
    SlotsFree -->|No| Queue["Wait in queue"]
    SlotsFree -->|Yes| Admit["Read prompt normally"]
    Admit --> CopyState["Copy prompt state into slot"]
    CopyState --> DecodeWindow["Decode one verify window"]
    DecodeWindow --> MoreTokens{"More tokens?"}
    MoreTokens -->|Yes| DecodeWindow
    MoreTokens -->|No| Finish["Release or keep slot as conversation cache"]
    Queue --> SlotsFree
```

**Diagram sources**
- [docs/BATCHING.md:1-40](file://docs/BATCHING.md#L1-L40)
- [docs/BATCHING.md:60-140](file://docs/BATCHING.md#L60-L140)
- [docs/BATCHING.md:140-233](file://docs/BATCHING.md#L140-L233)

Operational notes:
- Batch slots reduce waiting time for concurrent clients but may reduce per-request throughput when most experts run on CPU.
- On layer splits, `--batch-groups` pipelines groups across GPUs.
- KV streaming trades VRAM for pinned RAM per slot.
- Repetition, frequency, and presence penalties are not applied in batch windows.

**Section sources**
- [docs/BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)

### Prefiller System and Speculative Decoding with MTP
The Flash-Next prefiller is an architecture record for an auxiliary prompt-phase optimizer targeting the deployed low-bit decoder. The current implemented piece is the host-only planner in `tools/prefiller_plan.py`; there is no training, GGUF artifact, engine runtime path, or production speed claim yet.

Design highlights:
- The prefiller constructs MoE-aware states: GDN recurrence, QSA K/V and indexer state, PLE history, and ordinary layer outputs for later positions.
- At the prompt/decode boundary, these states are handed to the frozen decoder unchanged.
- Routing alignment is explicit: hot routed experts use auxiliary prompt weights while cold experts fall back to the frozen decoder.
- The planner consumes routing traces, supports legacy and batched STRP v2 formats, and emits manifests with coverage measures.

Speculative decoding with MTP is already part of the served runtime:
- MTP draft tokens are tracked as `vllm:spec_decode_num_draft_tokens_total` and accepted counts as `vllm:spec_decode_num_accepted_tokens_total`.
- Batch slots can verify one MTP proposal per window when `--batch-mtp` is enabled.
- Configuration references include `--mtp`, `--spec`, `--lookup-chain`, and `--mtp-q4`.

```mermaid
flowchart TD
    Prompt["Prompt Tokens"] --> PrefillPlanner["Flash-Next Prefiller Planner"]
    PrefillPlanner --> AuxStates["GDN, QSA K/V, PLE History"]
    AuxStates --> Handoff["Handoff at Prompt/Decode Boundary"]
    Handoff --> Decoder["Frozen Low-Bit Decoder"]
    Decoder --> Draft["MTP Draft Policy"]
    Draft --> Verify["Verify Accepted Drafts"]
    Verify --> Output["Final Tokens"]
```

**Diagram sources**
- [docs/PREFILLER.md:1-40](file://docs/PREFILLER.md#L1-L40)
- [docs/PREFILLER.md:40-120](file://docs/PREFILLER.md#L40-L120)
- [serve/prometheus.py:80-120](file://serve/prometheus.py#L80-L120)
- [docs/BATCHING.md:10-25](file://docs/BATCHING.md#L10-L25)

**Section sources**
- [docs/PREFILLER.md:1-200](file://docs/PREFILLER.md#L1-L200)
- [serve/prometheus.py:80-120](file://serve/prometheus.py#L80-L120)
- [docs/BATCHING.md:10-25](file://docs/BATCHING.md#L10-L25)

### Monitoring and Observability
Strata exposes `/metrics` in Prometheus text format. The exporter maps internal service metrics to vLLM metric names where possible and adds Strata-specific metrics under the `strata:` namespace.

What is exported:
- vLLM-compatible gauges and counters: running/waiting requests, prompt and generation tokens, success totals, prefix cache hits, MTP draft counts, and preemption count.
- Latency histograms for time to first token, inter-token latency, and end-to-end request latency.
- Strata metrics: live state, tok/s, prefill rate, prompt-read progress, slot states, max context, total prompt and decode times, last hit rate, last decode rate, GPU utilization/memory/temperature/power, CPU utilization, and RAM usage.

Prometheus and Grafana:
- `docs/monitoring/prometheus.yml` scrapes `/metrics` every 15 seconds and supports bearer-token authentication.
- `docs/monitoring/grafana-strata.json` provides a dashboard template designed around vLLM names, so existing dashboards work unchanged.

```mermaid
graph LR
  Server["serve/server.py"] --> ServiceMetrics["Service.metrics()"]
  ServiceMetrics --> PrometheusExporter["serve/prometheus.py"]
  PrometheusExporter --> TextFormat["/metrics text/plain"]
  TextFormat --> Prometheus["Prometheus Scrape"]
  Prometheus --> Grafana["Grafana Dashboard"]
```

**Diagram sources**
- [serve/prometheus.py:1-25](file://serve/prometheus.py#L1-L25)
- [serve/prometheus.py:40-160](file://serve/prometheus.py#L40-L160)
- [docs/monitoring/prometheus.yml:1-12](file://docs/monitoring/prometheus.yml#L1-L12)
- [docs/monitoring/grafana-strata.json:1-40](file://docs/monitoring/grafana-strata.json#L1-L40)

**Section sources**
- [serve/prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [docs/monitoring/prometheus.yml:1-12](file://docs/monitoring/prometheus.yml#L1-L12)
- [docs/monitoring/grafana-strata.json:1-60](file://docs/monitoring/grafana-strata.json#L1-L60)

### Strix Halo Optimizations
Strix Halo refers to Ryzen AI Max APUs with RDNA3.5 graphics and unified LPDDR5X memory. Strata recognizes the chip by PCI ID and `gfx1151`, builds the HIP backend for it, and applies a set of switches that improve prompt and decode performance without changing outputs.

Highlights:
- Unified memory accounting uses Linux `MemAvailable` minus headroom, not just free memory.
- gfx11 matrix-core kernels cover prompt attention, block scoring, prompt GEMMs, and prompt experts.
- hipBLASLt tuning tables are provided for ROCm 7.14.1 and older wheels.
- Default-on switches include fused GDN lanes, WMMA parity paths, packed weight layouts, shared-expert second-stream overlap, and batched PLE projections.
- Opt-in fast switches change rounding order and require KL checks; they are gated by environment variables and minimum token thresholds.

Practical guidance:
- Use the documented ROCm toolchain, kernel access, and GTT pool settings.
- Apply the hipBLASLt tuning table through `STRATA_HIPBLASLT_TUNING`.
- Enable fast switches cautiously and measure with KL validation.
- Combine with speculative decoding flags like `--mtp-window`, `--spec`, `--lookup-chain`, and `--mtp-q4`.

**Section sources**
- [docs/STRIX_HALO.md:1-174](file://docs/STRIX_HALO.md#L1-L174)

### Dynamic Identity Routing and Data-Parallel Replicas
Data-parallel replicas let you run independent engines behind one HTTP front end. Each replica owns its own group of cards and maintains a prefix cache for conversation beginnings. The router assigns new requests to the replica with the lowest estimated cost: the number of prompt tokens the replica would have to re-read plus a load penalty for each running request.

Key behaviors:
- Conversations stick to the replica that served their beginning until another replica becomes cheaper.
- Prefix matching uses chained hashes of 64-token blocks.
- Dead replicas are skipped and healed after a cooldown.
- On Linux, replicas can be assigned disjoint physical CPU cores to avoid worker contention.
- Replica state appears in `/metrics` under `live.replicas`.

This is the closest implementation to “dynamic identity routing”: identity is derived from conversation prefix hashes and load, not from a static per-user label.

```mermaid
sequenceDiagram
    participant Client as "Client"
    participant Router as "Replica Router"
    participant R0 as "Replica 0"
    participant R1 as "Replica 1"

    Client->>Router: "Chat request"
    Router->>Router: "Hash 64-token blocks"
    Router->>R0: "Check cached prefix length"
    Router->>R1: "Check cached prefix length"
    Router->>Router: "Compute cost = missed tokens + inflight load"
    alt "R0 cheaper"
        Router->>R0: "Route request"
        R0-->>Router: "Running count increases"
    else "R1 cheaper"
        Router->>R1: "Route request"
        R1-->>Router: "Running count increases"
    end
    Router-->>Client: "Response from chosen replica"
```

**Diagram sources**
- [serve/replicas.py:1-40](file://serve/replicas.py#L1-L40)
- [serve/replicas.py:100-170](file://serve/replicas.py#L100-L170)
- [serve/replicas.py:340-390](file://serve/replicas.py#L340-L390)

**Section sources**
- [serve/replicas.py:1-200](file://serve/replicas.py#L1-L200)
- [serve/server.py:6695-6734](file://serve/server.py#L6695-L6734)

### Enterprise-Grade Deployment Patterns
Enterprise-oriented patterns emerge from combining several components:

- **Multi-GPU layer splitting**: Distribute contiguous layer ranges across GPUs, with pipeline parallelism, per-card expert caches, and optional stage trimming.
- **Replicas for horizontal scaling**: Run multiple independent engines, each on its own card group, and route by cached prefix and load.
- **Conversation parking and checkpoints**: Restore long conversations across stages without re-reading full prompts.
- **Observability**: Prometheus metrics aligned with vLLM names allow reuse of existing dashboards and alerts.
- **Security and isolation**: MCP tools are opt-in and scoped to trusted origins; API keys and CORS should be configured deliberately.
- **Platform-specific acceleration**: AMD HIP, NVIDIA CUDA, Intel SYCL, and Strix Halo optimizations are supported according to platform guides.

These patterns are documented across installation, multi-GPU, batching, security, and monitoring materials.

**Section sources**
- [docs/MULTI_GPU.md:1-120](file://docs/MULTI_GPU.md#L1-L120)
- [serve/replicas.py:1-40](file://serve/replicas.py#L1-L40)
- [docs/BATCHING.md:180-233](file://docs/BATCHING.md#L180-L233)
- [docs/monitoring/prometheus.yml:1-12](file://docs/monitoring/prometheus.yml#L1-L12)

## Dependency Analysis
The HTTP server coordinates vision encoding, image generation, MCP tool execution, batching, replica routing, and metrics. External dependencies include the engine process, the vision encoder, optional `sd-cli`, and MCP servers.

```mermaid
graph TB
  Server["serve/server.py"] --> Vision["strata-vision process"]
  Server --> Images["sd-cli process"]
  Server --> McpHub["serve/mcp.py"]
  Server --> Replicas["serve/replicas.py"]
  Server --> Metrics["serve/prometheus.py"]
  McpHub --> UserTools["User MCP Servers"]
  Replicas --> Engines["Independent Engines"]
```

**Diagram sources**
- [serve/server.py:1-40](file://serve/server.py#L1-L40)
- [serve/images.py:1-30](file://serve/images.py#L1-L30)
- [serve/mcp.py:1-20](file://serve/mcp.py#L1-L20)
- [serve/replicas.py:1-25](file://serve/replicas.py#L1-L25)
- [serve/prometheus.py:1-15](file://serve/prometheus.py#L1-L15)

Coupling and cohesion:
- `serve/server.py` is the central orchestrator but delegates specialized responsibilities to other modules.
- `serve/mcp.py` isolates MCP transport logic from HTTP parsing.
- `serve/replicas.py` encapsulates routing, health tracking, and CPU affinity decisions.
- `serve/prometheus.py` is a pure renderer over the service’s internal metrics dictionary.

External integration points:
- Engine process stdin/stdout control lines.
- Vision encoder `mmproj` and image model files.
- `sd-cli` diffusion models and libraries.
- MCP server stdio or HTTP endpoints.
- Prometheus scraping infrastructure.

**Section sources**
- [serve/server.py:1-40](file://serve/server.py#L1-L40)
- [serve/mcp.py:1-40](file://serve/mcp.py#L1-L40)
- [serve/replicas.py:1-40](file://serve/replicas.py#L1-L40)
- [serve/prometheus.py:1-25](file://serve/prometheus.py#L1-L25)

## Performance Considerations
- **Vision encoding**: Prefer shared-memory embedding files when available; conversion overhead applies to unsupported image formats.
- **Batching**: Use batch slots for multi-client latency reduction, especially when experts fit in VRAM or on layer splits. Be aware of per-request slowdown when experts stream from CPU.
- **Layer split**: Trim stage weights and tune chunk size to balance prompt throughput and decode latency. Keep the fastest card where the draft layer and output head reside.
- **MTP**: Enable speculative decoding for higher output throughput; combine with batch-MTP only when VRAM permits.
- **Strix Halo**: Apply gfx11 defaults and fast switches carefully; validate numerical equivalence before production use.
- **Replicas**: Tune `replica_load_tokens` and consider CPU affinity to prevent host-thread contention.
- **Monitoring**: Track `vllm:e2e_request_latency_seconds` and `strata:last_hit_rate` to detect cache degradation and latency regressions.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and where to look:
- **Vision encoder failed to start**: Check GPU context conflicts, `--vision` flag consistency, and `strata-vision` logs.
- **Port already in use**: Another Strata instance or unrelated service may occupy the port.
- **MCP tool timeouts or crashes**: Inspect the MCP server’s stderr tail and adjust `timeout_s`, `max_rounds`, and result caps.
- **Batch output drift**: Exact greedy parity requires controlled settings; sampled outputs differ row-by-row by design.
- **Replica not starting or healing**: Validate GPU group configuration, check per-replica logs, and confirm no duplicate GPU assignments.
- **Prometheus scrape fails**: Ensure bearer-token credentials file exists and the target matches the configured API key.

**Section sources**
- [serve/server.py:40-70](file://serve/server.py#L40-L70)
- [serve/server.py:2249-2345](file://serve/server.py#L2249-L2345)
- [serve/mcp.py:120-210](file://serve/mcp.py#L120-L210)
- [docs/BATCHING.md:140-233](file://docs/BATCHING.md#L140-L233)
- [serve/replicas.py:320-390](file://serve/replicas.py#L320-L390)
- [docs/monitoring/prometheus.yml:1-12](file://docs/monitoring/prometheus.yml#L1-L12)

## Conclusion
Strata’s advanced features extend far beyond single-turn text generation. Vision processing integrates `mmproj`-based image embeddings into the same chat flow, while optional image generation shares GPU time safely with the text engine. MCP integration supports both model-driven tool use and assistant-driven lifecycle management. Batching, layered multi-GPU execution, and data-parallel replicas provide high-throughput and resilient serving. The Flash-Next prefiller planner lays groundwork for prompt-phase optimization, and speculative decoding with MTP improves output efficiency. Prometheus and Grafana observability align Strata with familiar operational tooling. Finally, platform-specific optimizations such as Strix Halo and enterprise deployment patterns make Strata suitable for demanding local deployments.

[No sources needed since this section summarizes without analyzing specific files]