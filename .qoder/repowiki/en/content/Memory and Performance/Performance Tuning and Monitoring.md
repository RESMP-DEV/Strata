# Performance Tuning and Monitoring

<cite>
**Referenced Files in This Document**
- [VRAM_ELASTIC.md](file://docs/VRAM_ELASTIC.md)
- [BATCHING.md](file://docs/BATCHING.md)
- [prometheus.py](file://serve/prometheus.py)
- [telemetry.py](file://serve/telemetry.py)
- [bench_vs_llama.py](file://bench/bench_vs_llama.py)
- [serve_load.py](file://tools/serve_load.py)
- [ab_engine.py](file://tools/ab_engine.py)
- [server.py](file://serve/server.py)
- [runconfig.py](file://serve/runconfig.py)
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
This document provides production-oriented performance tuning guidance for Strata deployments. It focuses on:

- **VRAM elasticity**: how the expert cache can be segmented so VRAM is reserved for other programs and later restored.
- **Batching and concurrency**: single-request versus multi-request decoding, slot behavior, and layer-split pipeline groups.
- **Profiling and monitoring**: built-in telemetry, Prometheus-compatible metrics, and benchmark utilities.
- **Key performance indicators**: tokens per second, latency percentiles, memory utilization, GPU/CPU saturation, PCIe bandwidth, and temperature/power.
- **Configuration levers**: throughput vs latency trade-offs, batching strategies, KV caching, conversation parking, and resource isolation.
- **Operational practices**: bottleneck identification, scaling considerations, and automated regression detection.

## Project Structure
The performance-relevant surface area spans server-side HTTP handling, engine integration, telemetry collection, Prometheus rendering, and benchmark/load tools.

```mermaid
graph TB
    Client["Client or Load Generator"] --> HTTP["HTTP Server<br/>serve/server.py"]
    HTTP --> Engine["StrataEngine / subprocess"]
    Engine --> ExpertCache["Expert Cache<br/>segmented when vram_elastic is enabled"]
    HTTP --> Metrics["Metrics Collector<br/>serve/telemetry.py"]
    HTTP --> PrometheusRenderer["Prometheus Renderer<br/>serve/prometheus.py"]
    Benchmarks["Benchmarks & Load Tools"] --> HTTP
    Benchmarks -->|vs llama.cpp| LlamaServer["External llama.cpp Server"]
```

**Diagram sources**
- [server.py:2580-2700](file://serve/server.py#L2580-L2700)
- [server.py:3620-3800](file://serve/server.py#L3620-L3800)
- [telemetry.py:1-120](file://serve/telemetry.py#L1-L120)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [bench_vs_llama.py:1-80](file://bench/bench_vs_llama.py#L1-L80)
- [serve_load.py:1-60](file://tools/serve_load.py#L1-L60)

**Section sources**
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)
- [server.py:2665-2697](file://serve/server.py#L2665-L2697)
- [server.py:3145-3800](file://serve/server.py#L3145-L3800)
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [bench_vs_llama.py:1-120](file://bench/bench_vs_llama.py#L1-L120)
- [serve_load.py:1-160](file://tools/serve_load.py#L1-L160)

## Core Components
- **VRAM elasticity endpoint**: `POST /v1/vram` reserves a configurable amount of VRAM by shrinking the expert cache into segments and mapping/unmapping those segments.
- **Batch scheduler**: the engine’s batch slots (`--batch`, `--slots`) allow multiple conversations to decode together; the server routes between solo and batch paths.
- **Telemetry sampler**: background sampling of GPU, CPU, RAM, PCIe link, temperature, and power across NVIDIA, AMD, and macOS Metal backends.
- **Prometheus renderer**: `/metrics` renders a vLLM-compatible text format plus Strata-specific `strata:` metrics.
- **Benchmark suite**: `bench_vs_llama.py` compares Strata with llama.cpp; `tools/serve_load.py` drives concurrent load; `tools/ab_engine.py` performs A/B runs.

**Section sources**
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [bench_vs_llama.py:1-120](file://bench/bench_vs_llama.py#L1-L120)
- [serve_load.py:1-160](file://tools/serve_load.py#L1-L160)
- [ab_engine.py:1-139](file://tools/ab_engine.py#L1-L139)

## Architecture Overview
At runtime, requests enter the HTTP server, which either executes the fast solo path or admits them into batch slots. The engine reports progress lines that the server translates into live metrics, totals, and slot state. Telemetry samples hardware readings once per second. Prometheus exports both vLLM-style counters/gauges/histograms and Strata-specific metrics.

```mermaid
sequenceDiagram
    participant C as "Client"
    participant S as "HTTP Server"
    participant E as "StrataEngine"
    participant T as "Telemetry"
    participant P as "Prometheus Renderer"

    C->>S: "POST /v1/chat/completions"
    S->>E: "generate(ids, max_new, sampling)"
    E-->>S: "stream tokens + progress lines"
    S->>T: "update live metrics"
    S->>P: "build metrics snapshot"
    C-->>S: "streamed tokens"
    C->>S: "GET /metrics"
    S-->>C: "text/plain Prometheus output"
```

**Diagram sources**
- [server.py:3672-3800](file://serve/server.py#L3672-L3800)
- [server.py:4262-4306](file://serve/server.py#L4262-L4306)
- [prometheus.py:60-160](file://serve/prometheus.py#L60-L160)
- [telemetry.py:350-525](file://serve/telemetry.py#L350-L525)

## Detailed Component Analysis

### VRAM Elasticity
VRAM elasticity lets a deployment keep an amount of GPU memory free for other workloads while still serving requests. Instead of one large allocation, the expert cache is allocated in segments. An explicit reserve request shrinks the cache by unmapping tail segments; a grow-back request remaps segments as free VRAM becomes available.

Key behaviors:
- Enabled by `"vram_elastic": true` in the model configuration and the engine flag `--vram-elastic`.
- Segment size defaults to 512 MiB and must be at least 64 MiB.
- Only the expert cache moves; dense weights, K/V storage, MTP head, CUDA context, and prompt buffers remain resident.
- The endpoint returns detailed fields such as `reserve_mib`, `expert_slots`, `expert_cache_mib`, and `vram_free_mib`.
- Failure cases include missing virtual-memory support, low-RAM mode, peer-device mode, active decoding batches, outstanding prompt loans, and device errors.

```mermaid
flowchart TD
    Start(["POST /v1/vram"]) --> Validate["Validate reserve_mib"]
    Validate --> Valid{"Valid?"}
    Valid -->|No| BadRequest["Return 400 invalid_request_error"]
    Valid -->|Yes| CheckEngine["Check engine supports --vram-elastic"]
    CheckEngine --> Ready{"Engine ready and no active resize conflict?"}
    Ready -->|No| Conflict["Return 400 or 409 depending on state"]
    Ready -->|Yes| ShrinkOrGrow{"reserve_mib applied"}
    ShrinkOrGrow --> Shrink["Unmap last segments until reserve reached or floor hit"]
    ShrinkOrGrow --> Grow["Map segments until free VRAM used or cache full"]
    Shrink --> Report["Return 200 with vram_free_mib and expert cache fields"]
    Grow --> Report
```

**Diagram sources**
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [server.py:3172-3498](file://serve/server.py#L3172-L3498)
- [server.py:3862-3896](file://serve/server.py#L3862-L3896)

Operational guidance:
- Treat only a 200 response with status `"ok"` as successful.
- Verify `vram_free_mib >= reserve_mib` after the call.
- Retry transient 409 responses.
- On unrecoverable 400 failure paths from the engine, unload and reload the model.
- Remember that the reserve is kept in server memory, not persisted across restarts.

**Section sources**
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [server.py:3430-3498](file://serve/server.py#L3430-L3498)
- [server.py:3862-3896](file://serve/server.py#L3862-L3896)

### Batching and Concurrent Request Handling
By default, Strata serves one request at a time. Enabling `"parallel": N` (engine `--batch N` or `--slots N`) allows up to N conversations to decode together in batch windows.

Important characteristics:
- Each batch slot holds its own session state, including KV data and indexed history.
- When a second request arrives, the first may be moved into a batch slot; a request left alone in a slot can return to the faster solo path.
- Long prompts are chunked; short waiting prompts can preempt long reads at chunk boundaries.
- With a layer split, `--batch-groups G` pipelines groups across GPUs; `auto` chooses the number of groups automatically.
- `--trim-stage-weights` reduces per-GPU weight memory usage, freeing VRAM for the expert cache.
- Batch windows normally do not use speculative MTP drafts unless explicitly enabled through `--batch-mtp`.

```mermaid
flowchart TD
    Enter(["New request"]) --> Alone{"Any batch slot idle and no queue?"}
    Alone -->|Yes| Solo["Fast solo path with drafts"]
    Alone -->|No| Admit["Admit into batch slot"]
    Admit --> Chunk["Read prompt in chunks"]
    Chunk --> Decode["Decode batch window"]
    Decode --> More{"More requests or prompt chunks?"}
    More -->|Yes| Decode
    More -->|No| ReturnSolo["Return to solo path if alone"]
    ReturnSolo --> End(["Done"])
    Solo --> End
```

**Diagram sources**
- [BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)
- [server.py:1534-1722](file://serve/server.py#L1534-L1722)
- [server.py:1861-1932](file://serve/server.py#L1861-L1932)
- [server.py:2679-2697](file://serve/server.py#L2679-L2697)

Configuration recommendations:
- Use batching where most experts fit in VRAM; otherwise batching mainly improves latency under load at the cost of per-request throughput.
- Keep batch slots small enough that the expert cache still covers a useful fraction of routed experts.
- For multi-GPU layer splits, prefer grouped batching with `--batch-groups auto` or an explicit divisor of `--batch`.
- Combine batching with `--kv-resident` and conversation parking to reduce repeated prompt reads.

**Section sources**
- [BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)
- [server.py:922-956](file://serve/server.py#L922-L956)
- [server.py:1534-1722](file://serve/server.py#L1534-L1722)
- [server.py:2679-2697](file://serve/server.py#L2679-L2697)

### Built-In Metrics and Prometheus Integration
The server maintains a live metrics dictionary and totals, then exposes them through two formats:

- JSON `/metrics`: contains `live`, `totals`, `hardware`, `engine`, and `requests`.
- Prometheus `/metrics`: rendered as vLLM-compatible names plus Strata-specific `strata:` metrics.

Prometheus includes:
- Request gauges and counters matching vLLU naming conventions.
- Latency histograms for time-to-first-token, inter-token latency, and end-to-end latency.
- Strata metrics for live token rate, prefill rate, slot states, GPU utilization/memory/temperature/power, CPU utilization, and RAM usage.

```mermaid
classDiagram
    class ServiceMetrics {
        +dict live
        +dict totals
        +list requests
        +dict hardware
        +dict engine
    }

    class Latencies {
        +Histogram ttft
        +Histogram itl
        +Histogram e2e
        +observe(ttft_s, output_tokens, decode_s, total_s)
        +snapshot() dict
    }

    class PrometheusRenderer {
        +BUCKETS tuple
        +wants_prometheus(accept, query) bool
        +render(metrics, latencies) string
    }

    ServiceMetrics --> PrometheusRenderer : "input"
    Latencies --> PrometheusRenderer : "histogram snapshots"
```

**Diagram sources**
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [server.py:3672-3800](file://serve/server.py#L3672-L3800)

Practical usage:
- Use `format=prometheus` or accept headers containing `openmetrics` or `text/plain` to get Prometheus output.
- Monitor `strata:live_tok_s` for current decode throughput.
- Watch `strata:gpu_util`, `strata:gpu_mem_used_bytes`, `strata:gpu_temp_celsius`, and `strata:gpu_power_watts`.
- Track `strata:cpu`, `strata:ram_used_bytes`, and `strata:ram_total_bytes` for host saturation.
- Use the histogram buckets for TTFT, ITL, and E2E latency percentiles.

**Section sources**
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [server.py:3672-3800](file://serve/server.py#L3672-L3800)

### Hardware Telemetry and System Monitoring
The telemetry subsystem samples once per second and keeps a rolling history for sparklines and dashboards. It supports:

- **NVIDIA**: NVML-based GPU utilization, VRAM, temperature, power, PCIe generation/width, and throughput.
- **AMD**: sysfs-based utilization, VRAM, temperature, power, and PCIe link analysis.
- **macOS Metal**: IOKit acceleration node utilization and working-set memory.
- **CPU/RAM**: `psutil` when available, with OS fallbacks.

It also computes the effective PCIe link by walking device hops and reporting the narrowest/slowest hop, which is important for diagnosing bandwidth-limited expert loading and multi-GPU splits.

```mermaid
flowchart TD
    Sampler["Background Telemetry Sampler"] --> Platform{"Platform and backend"}
    Platform -->|NVIDIA| NVML["NVML Reader"]
    Platform -->|AMD| Sysfs["amdgpu sysfs Reader"]
    Platform -->|macOS| Metal["IOKit/Metal Reader"]
    NVML --> Series["GPU series: util, mem, temp, power, PCIe"]
    Sysfs --> Series
    Metal --> Series
    Sampler --> CPURAM["CPU and RAM series"]
    Series --> History["Last 60 readings per series"]
    CPURAM --> History
    History --> MetricsAPI["Service metrics snapshot"]
```

**Diagram sources**
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)
- [telemetry.py:201-525](file://serve/telemetry.py#L201-L525)

**Section sources**
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)
- [telemetry.py:201-525](file://serve/telemetry.py#L201-L525)

### Benchmarking Utilities
Strata ships several utilities for measuring throughput, latency, memory, and correctness.

| Tool | Purpose | Key Outputs |
|---|---|---|
| `bench/bench_vs_llama.py` | Head-to-head comparison with llama.cpp over OpenAI-compatible endpoints | Wall time, prompt tok/s, decode tok/s, draft stats, peak VRAM, RSS, system memory delta |
| `tools/serve_load.py` | Concurrent stream-load generator against `/v1/chat/completions` | Total tok/s, per-request tok/s, TTFT p50/p95, latency p50/p95, error counts |
| `tools/ab_engine.py` | A/B compare two builds or environments over rounds | Median decode/prompt rates per arm, request outputs |

Recommended workflow:
- Use `serve_load.py` for production-like burst testing with different client counts.
- Use `bench_vs_llama.py` for controlled engine comparisons when running one machine at a time.
- Use `ab_engine.py` to validate optimization changes across multiple rounds before promotion.

**Section sources**
- [bench_vs_llama.py:1-120](file://bench/bench_vs_llama.py#L1-L120)
- [serve_load.py:1-160](file://tools/serve_load.py#L1-L160)
- [ab_engine.py:1-139](file://tools/ab_engine.py#L1-L139)

### Configuration Parameters for Throughput vs Latency
The following parameters are central to tuning Strata for production:

| Parameter | Scope | Effect | Trade-off |
|---|---|---|---|
| `parallel` / `--batch` / `--slots` | Model config and engine args | Enables concurrent decoding in batch slots | Improves multi-request latency; may reduce per-request throughput |
| `--batch-groups` | Layer-split engines | Pipelines batches across GPUs | Better multi-GPU utilization; requires correct group count |
| `--batch-mtp` | Engine args | Verifies one MTP proposal per slot per window | Increases throughput with speculation; uses extra VRAM per slot |
| `--kv-resident` | Engine args | Keeps attention KV window in VRAM instead of streaming whole KV cache | Reduces RAM pressure but may increase VRAM usage |
| `conversation-cache-mib` / `conversation-cache-slots` | Engine args | Parks and restores conversation state | Reduces prompt read overhead for alternating turns |
| `prompt-cache` | Engine args | Controls prompt reuse behavior | Affects whether prompts are re-read or reused from cache |
| `vram_elastic` | Model config | Enables segmented expert cache and `/v1/vram` control | Allows sharing VRAM with other programs at potential expert-calculation cost |
| `min_free_vram_mib` | Server startup argument | Refuses to load model until free VRAM reaches threshold | Prevents GPU conflicts but can delay startup |
| `vram_reserve_mib` | Editable run-config arg | Sets engine default reserve passed via `--vram-reserve-mib` | Leaves more VRAM free at startup |

Run-config editability:
- The Settings view exposes a curated subset of keys, including `vram_reserve_mib`, sampling parameters, reasoning budget, lazy load, and idle unload behavior.
- Changes are validated and saved atomically, taking effect on the next start.

**Section sources**
- [BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)
- [server.py:2679-2697](file://serve/server.py#L2679-L2697)
- [server.py:3172-3498](file://serve/server.py#L3172-L3498)
- [runconfig.py:1-179](file://serve/runconfig.py#L1-L179)

## Dependency Analysis
The server composes several layers:

- **HTTP API layer**: request parsing, routing, streaming, tool calling, image handling, and safety guards.
- **Engine adapter**: manages the resident Strata engine process, stdin/stdout protocol, batch scheduling, and slot state.
- **Metrics layer**: aggregates live and total metrics, slot views, and conversation cache status.
- **Telemetry layer**: samples hardware and system resources independently of request processing.
- **Prometheus layer**: renders collected metrics into a standardized export format.

```mermaid
graph LR
    API["HTTP API<br/>serve/server.py"] --> Adapter["Engine Adapter<br/>StrataEngine"]
    Adapter --> Batch["Batch Scheduler<br/>generate_batched"]
    Adapter --> Progress["Progress Parser<br/>engine log lines"]
    API --> Metrics["Metrics Aggregator"]
    Metrics --> Prometheus["Prometheus Renderer<br/>serve/prometheus.py"]
    API --> Telemetry["Telemetry Sampler<br/>serve/telemetry.py"]
```

**Diagram sources**
- [server.py:2580-2700](file://serve/server.py#L2580-L2700)
- [server.py:3145-3800](file://serve/server.py#L3145-L3800)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)

Coupling notes:
- The batch scheduler depends heavily on engine-reported progress lines and slot state.
- Prometheus rendering depends on the same metrics dictionary used by the JSON `/metrics` endpoint.
- Telemetry is intentionally decoupled from request flow to avoid blocking hot paths.

**Section sources**
- [server.py:3145-3800](file://serve/server.py#L3145-L3800)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)

## Performance Considerations

### Key Performance Indicators
Use these indicators to evaluate a Strata deployment:

| Indicator | Source | Interpretation |
|---|---|---|
| Tokens per second | `timings.predicted_per_second`, `strata:live_tok_s`, `serve_load.py` total/per-request TPS | Decode throughput; watch both aggregate and per-request values |
| Prompt tokens per second | `timings.prompt_per_second`, `strata:live_prefill_tok_s_mean` | Pre-fill speed; bottlenecks often appear here for long prompts |
| Time to first token | `timings.prompt_ms`, Prometheus `vllm:time_to_first_token_seconds`, `serve_load.py` TTFT p50/p95 | User-perceived responsiveness |
| Inter-token latency | Prometheus `vllm:inter_token_latency_seconds` | Token-level smoothness; spikes indicate batching stalls or PCIe pressure |
| End-to-end latency | Prometheus `vllm:e2e_request_latency_seconds` | Overall request duration percentile profile |
| GPU utilization | `strata:gpu_util` | Compute saturation; sustained low utilization with high latency suggests memory or PCIe limits |
| GPU memory utilization | `strata:gpu_mem_used_bytes`, `strata:gpu_mem_total_bytes` | VRAM pressure; consider expert cache, KV cache, and batch sessions |
| Temperature and power | `strata:gpu_temp_celsius`, `strata:gpu_power_watts` | Thermal throttling or power limit constraints |
| CPU utilization | `strata:cpu` | Host CPU saturation, especially for CPU-backed experts or prompt processing |
| RAM utilization | `strata:ram_used_bytes`, `strata:ram_total_bytes` | Host memory pressure, pinned RAM under KV streaming, or conversation parking |
| PCIe bandwidth | Telemetry PCIe RX/TX and negotiated generation/width | Expert loading and cross-GPU traffic bottlenecks |

### Throughput vs Latency Trade-offs
- **Single-request mode** is usually fastest per request because it uses the optimized solo path with speculative MTP drafts.
- **Batching** reduces waiting time under load but can reduce per-request throughput when experts are mostly offloaded to CPU.
- **Layer splitting with grouped batching** tends to improve total throughput on multi-GPU systems but requires careful selection of `--batch-groups`.
- **Speculative decoding** improves throughput when draft tokens are accepted frequently; it consumes additional VRAM per slot.
- **KV streaming** reduces VRAM usage at the cost of RAM and potentially higher CPU/PCIe activity.

### Resource Isolation Guidelines
- Set `min_free_vram_mib` to prevent Strata from loading when another program occupies too much VRAM.
- Use `vram_elastic` and `vram_reserve_mib` to reserve VRAM for co-located workloads.
- Prefer dedicated processes or containers per model when possible.
- Limit `parallel` so batch sessions do not starve the expert cache below a useful threshold.
- Avoid mixing heavy vision encoding, MCP tool execution, and high-concurrency text generation on the same GPU without isolation.

### Automated Regression Detection
A practical regression pipeline:

1. **Baseline capture**: run `tools/ab_engine.py` or `bench/bench_vs_llama.py` over multiple rounds and record median decode/prompt rates, TTFT, and E2E latency.
2. **Load regression test**: run `tools/serve_load.py` with representative client counts and store p50/p95 TTFT and latency.
3. **Health checks**: poll `/health` and `/metrics`; alert on non-OK health or unexpected drops in `strata:live_tok_s`.
4. **Resource alerts**: alert on sustained GPU temperature, power-limit breaches, or VRAM exhaustion.
5. **Comparison rule**: reject a change if median decode throughput drops beyond a configured threshold or if latency percentiles regress significantly.

**Section sources**
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [serve_load.py:1-160](file://tools/serve_load.py#L1-L160)
- [bench_vs_llama.py:1-120](file://bench/bench_vs_llama.py#L1-L120)
- [ab_engine.py:1-139](file://tools/ab_engine.py#L1-L139)
- [server.py:3672-3800](file://serve/server.py#L3672-L3800)

## Troubleshooting Guide

### High Latency Under Load
Symptoms:
- Increasing TTFT and E2E latency percentiles.
- Low per-request tok/s despite high aggregate throughput.
- Many requests waiting for batch slots.

Checks:
- Inspect `live.slots` and `live.running` to determine how many requests are queued versus decoded.
- Review `strata:live_tok_s` and Prometheus inter-token latency histograms.
- Confirm whether experts are mostly on CPU; batching may be trading speed for reduced wait time.
- Reduce `parallel` if expert cache saturation dominates.

**Section sources**
- [BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)
- [server.py:3768-3800](file://serve/server.py#L3768-L3800)
- [prometheus.py:60-160](file://serve/prometheus.py#L60-L160)

### VRAM Pressure or Conflicts
Symptoms:
- Model fails to load due to insufficient free VRAM.
- Expert cache does not fill completely.
- Other applications are forced out of VRAM.

Checks:
- Use `POST /v1/vram` to inspect and adjust the reserve.
- Compare `expert_cache_mib` with `expert_cache_full_mib`.
- Tune `min_free_vram_mib` to ensure safe load conditions.
- Consider disabling or reducing `parallel`, enabling `--kv-resident` carefully, or using `--trim-stage-weights` on layer splits.

**Section sources**
- [VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)
- [server.py:3430-3498](file://serve/server.py#L3430-L3498)

### PCIe or Cross-GPU Bottleneck
Symptoms:
- GPU utilization is moderate while latency is high.
- Expert loading stalls under load.
- Multi-GPU layer split does not scale as expected.

Checks:
- Examine PCIe generation and width reported by telemetry.
- Verify `--batch-groups` divides `--batch` and matches the number of stages.
- Use `--trim-stage-weights` to reduce stage weight footprint.
- Confirm that each stage runs on its own GPU.

**Section sources**
- [BATCHING.md:1-233](file://docs/BATCHING.md#L1-L233)
- [telemetry.py:201-350](file://serve/telemetry.py#L201-L350)

### Prometheus or Monitoring Gaps
Symptoms:
- `/metrics` returns JSON instead of Prometheus text.
- Missing GPU metrics.
- Histograms show zero counts.

Checks:
- Ensure the request asks for Prometheus output via query parameter or Accept header.
- Confirm telemetry readers can access NVML, amdgpu sysfs, or IOKit.
- Validate that the engine reports GPU telemetry and that the server is passing metrics to the renderer.

**Section sources**
- [prometheus.py:1-60](file://serve/prometheus.py#L1-L60)
- [telemetry.py:1-120](file://serve/telemetry.py#L1-L120)

## Conclusion
For production Strata deployments, performance tuning should balance three axes:

1. **Memory behavior**: use VRAM elasticity, KV residency, conversation parking, and expert cache sizing to keep the right data in the right place.
2. **Concurrency behavior**: choose single-request mode for maximum per-request speed, batching for lower latency under load, and layered batch groups for multi-GPU throughput.
3. **Observability**: instrument with built-in telemetry, expose Prometheus-compatible metrics, and automate baseline comparisons using the provided benchmarks.

Start from conservative defaults, measure with representative workloads, and iterate on `parallel`, batching groups, KV caching, and VRAM reservation. Always tie configuration changes to measured KPIs rather than assumptions.