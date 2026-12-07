# Monitoring and Observability

<cite>
**Referenced Files in This Document**
- [prometheus.yml](file://docs/monitoring/prometheus.yml)
- [servicemonitor.yaml](file://docs/monitoring/servicemonitor.yaml)
- [grafana-strata.json](file://docs/monitoring/grafana-strata.json)
- [prometheus.py](file://serve/prometheus.py)
- [telemetry.py](file://serve/telemetry.py)
- [server.py](file://serve/server.py)
- [frontend.py](file://serve/frontend.py)
- [monitor.js](file://serve/web/monitor.js)
- [test_prometheus.py](file://serve/test_prometheus.py)
- [test_monitor.py](file://serve/test_monitor.py)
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
This document explains Strata’s monitoring and observability features: how metrics are collected, what is exposed, how to integrate with Prometheus and Grafana, and how to use the built-in web dashboard for real-time request inspection. It also covers key health metrics, latency distributions, memory and GPU utilization patterns, alerting guidance, log aggregation strategy, and production debugging techniques.

Strata provides two complementary observability surfaces:

- A JSON `/metrics` endpoint used by the internal Monitor tab and rendered as a Prometheus-compatible text format when requested by Prometheus.
- A hardware telemetry subsystem that samples GPU, CPU, RAM, disk, and PCIe information for dashboards and the Monitor tab.

The design keeps the JSON payload stable while exposing both vLLM-compatible metric names and Strata-specific `strata:` metrics so existing vLLM dashboards continue to work alongside Strata-specific panels.

## Project Structure
The monitoring stack is composed of Python server modules, optional native telemetry backends, static documentation artifacts, and a lightweight JavaScript dashboard.

```mermaid
graph TB
  Client["Client"] --> HTTP["HTTP Server<br/>serve/server.py"]
  HTTP --> Service["Service<br/>request accounting + history"]
  Service --> Engine["Model Engine"]
  Service --> Telemetry["Telemetry<br/>serve/telemetry.py"]
  Service --> Metrics["Metrics renderer<br/>serve/prometheus.py"]
  HTTP --> MonitorAPI["Monitor API<br/>/api-monitor, /api/requests"]
  MonitorAPI --> WebJS["Web Dashboard<br/>serve/web/monitor.js"]
  Prometheus["Prometheus"] -->|scrape| HTTP
  Grafana["Grafana"] -->|queries| Prometheus
```

**Diagram sources**
- [server.py:3145-3163](file://serve/server.py#L3145-L3163)
- [server.py:3657-3663](file://serve/server.py#L3657-L3663)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)
- [monitor.js:1-111](file://serve/web/monitor.js#L1-L111)

**Section sources**
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)
- [server.py:3145-3163](file://serve/server.py#L3145-L3163)
- [server.py:3657-3663](file://serve/server.py#L3657-L3663)
- [monitor.js:1-111](file://serve/web/monitor.js#L1-L111)

## Core Components

### Prometheus-Compatible Metrics Endpoint
The `/metrics` endpoint returns either JSON or Prometheus text. Prometheus requests select the text format through `Accept: text/plain`, `Accept: application/openmetrics-text`, or `?format=prometheus`. The JSON form is retained for clients such as the Monitor tab.

Key responsibilities:

- Render vLLM-compatible counters, gauges, and histograms under standard names.
- Emit Strata-specific gauges and counters under the `strata:` prefix.
- Convert per-request latency observations into cumulative histograms for time-to-first-token, inter-token latency, and end-to-end latency.
- Include model name labeling so multi-model deployments can be filtered consistently.

Important metric families include:

| Area | Metric family | Type | Meaning |
|---|---|---|---|
| Request volume | `vllm:num_requests_running` | gauge | Requests currently reading prompts or generating tokens. |
| Request volume | `vllm:num_requests_waiting` | gauge | Requests waiting for a slot or control line. |
| KV cache | `vllm:kv_cache_usage_perc` | gauge | Fraction of the active context window consumed by running requests. |
| Token throughput | `vllm:prompt_tokens_total` | counter | Prompt tokens produced by finished requests. |
| Token throughput | `vllm:generation_tokens_total` | counter | Generated tokens from finished requests. |
| Completion rate | `vllm:request_success_total` | counter | Finished requests. |
| Prompt cache | `vllm:prefix_cache_queries_total` | counter | Prompt token lookups against the prompt cache. |
| Prompt cache | `vllm:prefix_cache_hits_total` | counter | Prompt tokens already present in the prompt cache. |
| Speculative decoding | `vllm:spec_decode_num_draft_tokens_total` | counter | Draft tokens offered by MTP. |
| Speculative decoding | `vllm:spec_decode_num_accepted_tokens_total` | counter | Draft tokens accepted by the target model. |
| Latency | `vllm:time_to_first_token_seconds` | histogram | Time from request start to first output token. |
| Latency | `vllm:inter_token_latency_seconds` | histogram | Mean gap between tokens for generated sequences. |
| Latency | `vllm:e2e_request_latency_seconds` | histogram | Full request duration. |
| Strata engine state | `strata:live_state` | gauge | One-hot label across unloaded, idle, reading, generating. |
| Strata throughput | `strata:live_tok_s` | gauge | Decode rate over a short recent window. |
| Strata prefill | `strata:live_prefill_tok_s_mean` | gauge | Prompt read rate of the running request. |
| Strata slots | `strata:live_slots` | gauge | Batch-slot counts grouped by state. |
| Strata timing | `strata:totals_prompt_seconds_total` | counter | Cumulative seconds spent reading prompts. |
| Strata timing | `strata:totals_decode_seconds_total` | counter | Cumulative seconds spent generating. |
| Strata hardware | `strata:gpu_util`, `strata:gpu_mem_used_bytes`, `strata:gpu_mem_total_bytes`, `strata:gpu_temp_celsius`, `strata:gpu_power_watts` | gauge | Per-GPU telemetry when available. |
| Strata host | `strata:cpu`, `strata:ram_used_bytes`, `strata:ram_total_bytes` | gauge | Host CPU and RAM telemetry when available. |

**Section sources**
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [test_prometheus.py:1-181](file://serve/test_prometheus.py#L1-L181)

### Hardware Telemetry
The telemetry subsystem collects a one-minute rolling history of system readings for sparklines and the JSON `/metrics` payload. It supports multiple accelerators:

- NVIDIA GPUs through NVML.
- AMD GPUs through Linux sysfs under `amdgpu`.
- macOS Metal through IOKit where possible.
- Host CPU, RAM, and disk statistics through `psutil` when installed, with OS fallbacks otherwise.

Readings are sampled periodically. Missing sensors return `None`; telemetry failures do not stop the server.

```mermaid
flowchart TD
  Start(["Telemetry sampler"]) --> Detect["Detect backend"]
  Detect --> Nvml{"NVIDIA NVML available?"}
  Nvml -->|Yes| NvmlRead["Sample GPU utilization, VRAM, temperature, power, PCIe link"]
  Nvml -->|No| Amd{"AMD sysfs available?"}
  Amd -->|Yes| AmdRead["Sample GPU load, VRAM, temperature, power, PCIe generation"]
  Amd -->|No| Mac{"macOS Metal available?"}
  Mac -->|Yes| MacRead["Sample GPU load and VRAM where accessible"]
  Mac -->|No| Fallback["Host CPU/RAM via psutil or OS fallback"]
  NvmlRead --> Sample["Record timestamped sample"]
  AmdRead --> Sample
  MacRead --> Sample
  Fallback --> Sample
  Sample --> History["Keep last 60 samples per series"]
  History --> Snapshot["Expose now/history/static to Service.metrics()"]
```

**Diagram sources**
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)

**Section sources**
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)
- [server.py:3657-3663](file://serve/server.py#L3657-L3663)

### Web Dashboard and Request Tracing
Strata includes an opt-in web dashboard at `/api-monitor`. It shows:

- Live model state, loading status, and active request count.
- A bounded list of recent API requests.
- Per-request details including input, reasoning content, output, error messages, timing fields, and usage statistics.
- Controls to load or unload the model.

Request tracing is intentionally lightweight:

- Each captured request receives a short hexadecimal ID.
- The service stores up to 100 records in memory, with truncation limits on input and output bodies.
- Headers and API keys are excluded from stored records.
- Access to `/api/requests` requires authentication when an API key is configured.
- The dashboard is disabled by default; enable it through configuration or command-line flags.

```mermaid
sequenceDiagram
  participant Browser as "Browser"
  participant Dashboard as "/api-monitor"
  participant Server as "Service"
  participant History as "Bounded request history"

  Browser->>Dashboard: GET /api-monitor
  Dashboard-->>Browser: HTML + monitor.js
  Browser->>Server: GET /api/requests
  Server->>History: Read last 100 records
  History-->>Server: Summary list
  Server-->>Browser: {requests, loaded, auto_load}
  Browser->>Server: GET /api/requests?id=...
  Server->>History: Lookup full record
  History-->>Server: Detailed request data
  Server-->>Browser: {id, path, model, state, timings, error, ...}
```

**Diagram sources**
- [server.py:3148-3153](file://serve/server.py#L3148-L3153)
- [server.py:3707-3723](file://serve/server.py#L3707-L3723)
- [server.py:3735-3737](file://serve/server.py#L3735-L3737)
- [monitor.js:1-111](file://serve/web/monitor.js#L1-L111)
- [test_monitor.py:1-200](file://serve/test_monitor.py#L1-L200)

**Section sources**
- [server.py:3148-3153](file://serve/server.py#L3148-L3153)
- [server.py:3707-3723](file://serve/server.py#L3707-L3723)
- [server.py:3735-3737](file://serve/server.py#L3735-L3737)
- [monitor.js:1-111](file://serve/web/monitor.js#L1-L111)
- [test_monitor.py:1-200](file://serve/test_monitor.py#L1-L200)

## Architecture Overview
The monitoring architecture separates three concerns:

1. **Request lifecycle and accounting:** The service tracks queued, loading, reading, and generating states, maintains totals since startup, and records recent request history.
2. **Metrics rendering:** The Prometheus renderer consumes the service’s metrics dictionary plus latency snapshots and emits Prometheus-compatible text.
3. **Hardware telemetry:** A background sampler reads accelerator and host metrics and exposes them through the same metrics surface.

```mermaid
classDiagram
  class Service {
    +bool api_monitor
    +deque api_requests
    +threading.local request_trace
    +deque history
    +dict totals
    +Latencies latencies
    +metrics(all_requests) dict
    +start_telemetry() void
    +begin_request(path, req) dict
    +request_records(request_id) list
  }

  class Latencies {
    +Histogram ttft
    +Histogram itl
    +Histogram e2e
    +observe(ttft_s, output_tokens, decode_s, total_s) void
    +snapshot() dict
  }

  class Histogram {
    +list counts
    +float sum
    +int n
    +observe(value, times) void
  }

  class Telemetry {
    +snapshot() dict
  }

  Service --> Latencies : "observes per-request latency"
  Service --> Telemetry : "samples hardware"
  Service --> Histogram : "through Latencies"
```

**Diagram sources**
- [server.py:3145-3163](file://serve/server.py#L3145-L3163)
- [server.py:3657-3663](file://serve/server.py#L3657-L3663)
- [server.py:3707-3723](file://serve/server.py#L3707-L3723)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)

## Detailed Component Analysis

### Prometheus Metrics Rendering
The renderer builds one scrape response by combining:

- Live state, queued count, and prompt/output token usage.
- Totals accumulated since server start.
- Three latency histograms derived from finished requests.
- Strata-specific metrics derived directly from the JSON payload keys.

The implementation avoids external libraries for metric types; it formats HELP, TYPE, labels, buckets, sums, and counts manually. Unknown numeric values are skipped so missing telemetry does not produce invalid samples.

```mermaid
flowchart TD
  Scrape(["GET /metrics"]) --> Accept{"Accept header or query indicates Prometheus?"}
  Accept -->|No| Json["Return JSON payload"]
  Accept -->|Yes| Build["Build model label and live/totals view"]
  Build --> Gauges["Emit vLLM-compatible gauges and counters"]
  Gauges --> Hist["Emit TTFT, ITL, E2E histograms"]
  Hist --> Strata["Emit strata: gauges and counters"]
  Strata --> Text["Return Prometheus text"]
```

**Diagram sources**
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)

**Section sources**
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [test_prometheus.py:1-181](file://serve/test_prometheus.py#L1-L181)

### Key Health Metrics
Use these metrics to understand system health:

| Concern | Primary indicators | Interpretation |
|---|---|---|
| Throughput | `vllm:generation_tokens_total`, `vllm:prompt_tokens_total` | Rising rates indicate healthy generation and prompt processing. |
| Queue pressure | `vllm:num_requests_running`, `vllm:num_requests_waiting` | Growing waiting count suggests capacity saturation. |
| Context pressure | `vllm:kv_cache_usage_perc` | Near 1.0 means the active batch fills the context window. |
| Prompt cache effectiveness | `vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total` | High hit ratio reduces repeated prompt computation. |
| Speculative decoding benefit | `vllm:spec_decode_num_accepted_tokens_total`, `vllm:spec_decode_num_draft_tokens_total` | Higher acceptance improves draft efficiency. |
| Engine state | `strata:live_state` | Confirms whether the engine is idle, reading, or generating. |
| Decode speed | `strata:live_tok_s` | Short-window decode throughput for current activity. |
| Expert cache quality | `strata:last_hit_rate` | Lower expert hit rates can increase CPU/PCIe work and slow decode. |
| Resource saturation | `strata:gpu_util`, `strata:cpu`, `strata:ram_used_bytes` | Sustained saturation indicates workload or sizing issues. |

**Section sources**
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [grafana-strata.json:89-104](file://docs/monitoring/grafana-strata.json#L89-L104)
- [grafana-strata.json:607-642](file://docs/monitoring/grafana-strata.json#L607-L642)
- [grafana-strata.json:773-795](file://docs/monitoring/grafana-strata.json#L773-L795)

### Request Latency Distributions
Three cumulative histograms capture:

- **Time to first token:** useful for interactive latency expectations.
- **Inter-token latency:** mean gap between tokens, scaled by number of gaps.
- **End-to-end latency:** full request duration.

These are exposed as `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, and `vllm:e2e_request_latency_seconds`. Use quantile functions over bucket rates to compute p50 and p95 latency trends.

```mermaid
flowchart TD
  Finish(["Finished request"]) --> ObserveTTFT["Observe time to first token"]
  ObserveTTFT --> ObserveITL{"Output tokens > 1 and decode time available?"}
  ObserveITL -->|Yes| ScaleITL["Compute mean gap per token gap"]
  ObserveITL -->|No| SkipITL["Skip inter-token observation"]
  ScaleITL --> ObserveE2E["Observe end-to-end latency"]
  SkipITL --> ObserveE2E
  ObserveE2E --> Snapshot["Snapshot all three histograms"]
  Snapshot --> Scrape["Render cumulative buckets on next Prometheus scrape"]
```

**Diagram sources**
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)

**Section sources**
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [grafana-strata.json:212-234](file://docs/monitoring/grafana-strata.json#L212-L234)
- [grafana-strata.json:322-353](file://docs/monitoring/grafana-strata.json#L322-L353)

### Memory Utilization Patterns
Memory observability has two layers:

1. **KV cache context usage:** `vllm:kv_cache_usage_perc` reflects how much of the active request’s context window is consumed.
2. **GPU and host memory:** `strata:gpu_mem_used_bytes`, `strata:gpu_mem_total_bytes`, `strata:ram_used_bytes`, and `strata:ram_total_bytes`.

For GPU memory:

- Compare used versus total per card using the `gpu` label.
- Watch sudden jumps after prompt ingestion, which may indicate oversized prompts or insufficient context sizing.
- Correlate low expert hit rates with higher PCIe/CPU activity and slower decode, especially on models requiring expert materialization.

For host RAM:

- Track growth across long-running sessions.
- Investigate sustained high RAM usage together with increasing prompt or conversation cache sizes.

**Section sources**
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [grafana-strata.json:877-900](file://docs/monitoring/grafana-strata.json#L877-L900)
- [grafana-strata.json:923-955](file://docs/monitoring/grafana-strata.json#L923-L955)
- [grafana-strata.json:978-1000](file://docs/monitoring/grafana-strata.json#L978-L1000)

### GPU Utilization Statistics
GPU telemetry includes utilization, VRAM, temperature, power draw, and PCIe link information where supported.

Guidance:

- Use `strata:gpu_util{gpu="..."}` to compare cards individually.
- Combine temperature and power with utilization to detect thermal throttling or power limits.
- On AMD systems, PCIe generation and width can help identify link bottlenecks during expert loading or large prompt transfers.
- Treat missing fields as unavailable rather than zero; the renderer skips unknown numeric values.

**Section sources**
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [grafana-strata.json:877-900](file://docs/monitoring/grafana-strata.json#L877-L900)

## Dependency Analysis
The monitoring components have clear boundaries:

- `server.py` owns request accounting, history, telemetry initialization, and the metrics dictionary.
- `prometheus.py` depends only on the metrics dictionary and latency snapshot.
- `telemetry.py` depends on platform-specific drivers or Python packages but isolates failures.
- The web dashboard depends on the monitor API endpoints and uses standard browser fetch calls.

```mermaid
graph LR
  server_py["serve/server.py"] --> prometheus_py["serve/prometheus.py"]
  server_py --> telemetry_py["serve/telemetry.py"]
  server_py --> frontend_py["serve/frontend.py"]
  server_py --> monitor_js["serve/web/monitor.js"]
  prometheus_yml["docs/monitoring/prometheus.yml"] --> server_py
  servicemonitor_yaml["docs/monitoring/servicemonitor.yaml"] --> server_py
  grafana_json["docs/monitoring/grafana-strata.json"] --> prometheus_yml
```

**Diagram sources**
- [server.py:3145-3163](file://serve/server.py#L3145-L3163)
- [server.py:3657-3663](file://serve/server.py#L3657-L3663)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)
- [prometheus.yml:1-12](file://docs/monitoring/prometheus.yml#L1-L12)
- [servicemonitor.yaml:1-21](file://docs/monitoring/servicemonitor.yaml#L1-L21)
- [grafana-strata.json:1-12](file://docs/monitoring/grafana-strata.json#L1-L12)

**Section sources**
- [server.py:3145-3163](file://serve/server.py#L3145-L3163)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)
- [prometheus.yml:1-12](file://docs/monitoring/prometheus.yml#L1-L12)
- [servicemonitor.yaml:1-21](file://docs/monitoring/servicemonitor.yaml#L1-L21)

## Performance Considerations
- Prometheus scraping interval should balance freshness and overhead. The provided example uses a 15-second interval.
- Latency histograms are cumulative; queries should use bucket rates over a representative window.
- The request history is bounded to avoid unbounded memory growth.
- The monitor captures inputs and outputs up to fixed limits; this protects production servers but can truncate very large payloads.
- Missing telemetry values are omitted rather than forced to zero, preventing misleading graphs.
- GPU telemetry relies on driver-accessible APIs; if unavailable, hardware metrics remain absent instead of failing the server.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide

### Prometheus Cannot Scrape `/metrics`
Symptoms:

- No metrics appear in Prometheus.
- The endpoint returns JSON instead of Prometheus text.

Checks:

- Ensure Prometheus sends `Accept: text/plain` or `Accept: application/openmetrics-text`, or append `?format=prometheus`.
- Confirm the scrape target and port match the running server.
- If API authentication is enabled, verify the bearer token file or Kubernetes secret.

Relevant configuration paths:

- [prometheus.yml:1-12](file://docs/monitoring/prometheus.yml#L1-L12)
- [servicemonitor.yaml:1-21](file://docs/monitoring/servicemonitor.yaml#L1-L21)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)

### Monitor Tab Returns 404
The monitor is opt-in. By default, `/api-monitor` and `/api/requests` are disabled.

Enable the monitor through configuration or command-line options, then authenticate with the configured API key.

**Section sources**
- [test_monitor.py:1-200](file://serve/test_monitor.py#L1-L200)
- [server.py:3148-3153](file://serve/server.py#L3148-L3153)

### Missing GPU or Temperature Metrics
Symptoms:

- `strata:gpu_util`, `strata:gpu_temp_celsius`, or `strata:gpu_power_watts` are absent.

Causes:

- NVML library not available.
- Running without sufficient permissions.
- Unsupported platform or backend.
- Driver returning `None` for a sensor.

Actions:

- Verify GPU backend availability (NVML, amdgpu sysfs, or IOKit).
- Check logs for telemetry initialization errors.
- Treat absent metrics as unavailable, not zero utilization.

**Section sources**
- [telemetry.py:1-200](file://serve/telemetry.py#L1-L200)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)

### High Inter-Token Latency
Indicators:

- Rising p95 inter-token latency.
- Low expert hit rate.
- Elevated CPU or PCIe activity.

Actions:

- Inspect `strata:last_hit_rate`.
- Review GPU utilization and temperature.
- Evaluate prompt size, batching, and expert placement.
- Use the Monitor tab to inspect the latest request’s timing and error fields.

**Section sources**
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [grafana-strata.json:773-795](file://docs/monitoring/grafana-strata.json#L773-L795)
- [monitor.js:1-111](file://serve/web/monitor.js#L1-L111)

### Request Tracing Is Empty
Reasons:

- `api_monitor` is disabled.
- Records evicted beyond the bounded history.
- Authentication required but not supplied.
- Request ID no longer present in the most recent history window.

Remedies:

- Enable the monitor.
- Reduce request volume or retain records longer by adjusting deployment settings.
- Provide the correct API key.
- Retrieve the detail immediately after the request completes.

**Section sources**
- [server.py:3148-3153](file://serve/server.py#L3148-L3153)
- [server.py:3707-3723](file://serve/server.py#L3707-L3723)
- [test_monitor.py:1-200](file://serve/test_monitor.py#L1-L200)

## Conclusion
Strata’s observability stack is intentionally compact and compatible:

- Existing vLLM dashboards continue to work because core metrics use familiar names.
- Strata-specific insights are prefixed with `strata:` and mirror the JSON payload structure.
- The web dashboard provides fast operational visibility without requiring external tools.
- Prometheus and Grafana integration is documented through ready-to-use scrape and ServiceMonitor examples.
- Telemetry gracefully degrades when driver access is unavailable, keeping the server stable while still exposing everything that can be measured.

For production environments, combine Prometheus-based alerting, Grafana dashboards, the built-in Monitor tab, and structured logging into your central log pipeline.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Prometheus Integration Example
A minimal Prometheus scrape configuration targets `/metrics` every 15 seconds and attaches a bearer token when API authentication is enabled.

```yaml
scrape_configs:
  - job_name: strata
    metrics_path: /metrics
    scrape_interval: 15s
    authorization:
      type: Bearer
      credentials_file: /etc/prometheus/strata-api-key
    static_configs:
      - targets: ["127.0.0.1:8080"]
```

**Section sources**
- [prometheus.yml:1-12](file://docs/monitoring/prometheus.yml#L1-L12)

### Kubernetes ServiceMonitor Example
When running behind a Kubernetes Service named `app: strata` with an `http` port, use a ServiceMonitor to discover the endpoint automatically.

```yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: strata
  labels:
    release: kube-prometheus-stack
spec:
  selector:
    matchLabels:
      app: strata
  endpoints:
    - port: http
      path: /metrics
      interval: 15s
      authorization:
        type: Bearer
        credentials:
          name: strata-api-key
          key: key
```

**Section sources**
- [servicemonitor.yaml:1-21](file://docs/monitoring/servicemonitor.yaml#L1-L21)

### Grafana Dashboard
A prebuilt dashboard named “Strata (and vLLM)” is included. It contains panels for:

- Requests running and waiting.
- Tokens per second.
- Time to first token and end-to-end latency quantiles.
- Prompt cache hit rate.
- MTP draft acceptance rate.
- Engine state, batch slots, and throughput gauges.
- GPU utilization and memory per card.
- Host RAM.

Import the JSON file into Grafana and configure the Prometheus datasource before viewing panels.

**Section sources**
- [grafana-strata.json:1-12](file://docs/monitoring/grafana-strata.json#L1-L12)
- [grafana-strata.json:89-104](file://docs/monitoring/grafana-strata.json#L89-L104)
- [grafana-strata.json:607-642](file://docs/monitoring/grafana-strata.json#L607-L642)
- [grafana-strata.json:877-900](file://docs/monitoring/grafana-strata.json#L877-L900)

### Alerting Guidance
Alert rules should focus on conditions that require human intervention or automated scaling:

| Condition | Suggested rule idea | Reason |
|---|---|---|
| Queue grows continuously | Alert when `vllm:num_requests_waiting` increases over a sustained window. | Indicates capacity shortage. |
| Generation stalls | Alert when `vllm:generation_tokens_total` stops increasing while requests are running. | Suggests stalled decoding or engine freeze. |
| KV cache near exhaustion | Alert when `vllm:kv_cache_usage_perc` stays near 1.0. | Risk of context overflow and increased eviction. |
| GPU overheating or throttling | Alert when `strata:gpu_temp_celsius` exceeds a threshold. | Protects hardware and performance. |
| Host memory pressure | Alert when `strata:ram_used_bytes` approaches `strata:ram_total_bytes`. | Prevents OOM behavior. |
| Expert cache degradation | Alert when `strata:last_hit_rate` drops below a tuned threshold for extended periods. | Can degrade decode throughput. |

These ideas should be adapted to workload characteristics, model size, batch size, and hardware capabilities.

[No sources needed since this section provides general guidance]

### Log Aggregation Strategy
The repository does not implement a dedicated log shipping client. For production log aggregation:

- Forward process stdout/stderr to a collector such as Fluent Bit, Filebeat, or the container runtime’s logging driver.
- If the underlying engine writes structured logs, forward those files to Loki, Elasticsearch, or another log store.
- Correlate logs with Prometheus metrics using instance, model, and request identifiers captured by the Monitor tab.
- Avoid storing raw API keys or sensitive headers in logs; the Monitor deliberately excludes headers and API keys from captured request records.

[No sources needed since this section provides general guidance]