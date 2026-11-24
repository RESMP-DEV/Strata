# Multi-GPU Configurations

<cite>
**Referenced Files in This Document**   
- [MULTI_GPU.md](file://docs/MULTI_GPU.md)
- [SECOND_GPU.md](file://docs/SECOND_GPU.md)
- [server.py](file://serve/server.py)
- [runconfig.py](file://serve/runconfig.py)
- [replicas.py](file://serve/replicas.py)
- [setup.py](file://setup.py)
- [generate.cpp](file://src/program/generate.cpp)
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
This document explains how Strata discovers, configures, and runs models across multiple accelerators. It focuses on:

- GPU discovery and enumeration for NVIDIA and AMD HIP devices.
- Layer-split pipeline parallelism across NVIDIA cards.
- Secondary expert caches and the peer tier on additional GPUs.
- Data-parallel replicas behind one server process.
- Memory distribution, PCIe bandwidth sharing, and resource isolation.
- Mixed-vendor constraints, cross-GPU communication patterns, and scaling considerations.
- Practical server configuration examples, environment variables, and monitoring approaches.
- Common multi-GPU issues such as PCIe saturation, memory fragmentation, VRAM reserve mismatches, and scheduling inefficiencies.

The guidance is grounded in Strata’s documentation files, setup logic, Python server layer, and the engine’s multi-GPU options.

## Project Structure
Strata’s multi-GPU behavior spans several layers:

- Documentation describes supported modes, limitations, and measured behavior.
- `setup.py` drives device probing, user selection, engine build/runtime configuration, and persistence of multi-GPU settings.
- The Python HTTP server starts one or more engine processes and can distribute requests across data-parallel replicas.
- The C++ engine exposes CLI flags that implement layer splitting, secondary/expert caches, peer-tier P2P paths, and pipelined windows.

```mermaid
graph TB
    User["User / Admin"] --> Setup["setup.py<br/>Device probe, selection, persistence"]
    User --> Server["serve/server.py<br/>HTTP endpoints, engine lifecycle"]
    Server --> Replicas["serve/replicas.py<br/>Data-parallel routing"]
    Replicas --> Engine["src/program/generate.cpp<br/>Multi-GPU engine flags"]
    Docs["docs/MULTI_GPU.md<br/>Layer split & limits"] --> Setup
    Docs2["docs/SECOND_GPU.md<br/>Secondary & peer tiers"] --> Setup
    RunCfg["serve/runconfig.py<br/>Editable run-config keys"] --> Server
```

**Diagram sources**
- [setup.py:1218-1303](file://setup.py#L1218-L1303)
- [server.py:1-25](file://serve/server.py#L1-L25)
- [replicas.py:1-25](file://serve/replicas.py#L1-L25)
- [generate.cpp:616-771](file://src/program/generate.cpp#L616-L771)
- [MULTI_GPU.md:1-40](file://docs/MULTI_GPU.md#L1-L40)
- [SECOND_GPU.md:1-30](file://docs/SECOND_GPU.md#L1-L30)

**Section sources**
- [MULTI_GPU.md:1-40](file://docs/MULTI_GPU.md#L1-L40)
- [SECOND_GPU.md:1-30](file://docs/SECOND_GPU.md#L1-L30)
- [server.py:1-25](file://serve/server.py#L1-L25)
- [replicas.py:1-25](file://serve/replicas.py#L1-L25)
- [setup.py:1218-1303](file://setup.py#L1218-L1303)

## Core Components
Strata supports four related multi-GPU mechanisms:

| Mode | Purpose | Key configuration | Cross-GPU behavior |
|---|---|---|---|
| Layer-split pipeline parallelism | Split model layers across multiple NVIDIA GPUs so each card owns a stage. | `--gpus`, `--layer-split`, `--split-device`, `--split-skip-if-fits`, `--vram-reserve-later-mib`, `STRATA_*` flags. | One hand-off per verify window through pinned host memory; no NVLink/P2P required. |
| Secondary expert caches (CUDA1–3) | Keep extra expert rows on helper GPUs to reduce CPU misses. | `--expert-cache-device1/2/3`, `--gpu-placement stripe|layer`, `--remote-expert-opt`. | Helper outputs are reduced and returned over pinned host buffers before CUDA0 continues. |
| Peer tier (`--peer-device`) | A second adaptive expert cache that computes its own experts’ rows and shares activations/results via P2P. | `--peer-device N`, `--peer-reserve-mib`, `--peer-slots`, `--peer-adapt-swaps`, `--peer-prefill-rows`. | Uses NVLink or another P2P path where available; not combined with layer split or secondary caches. |
| Data-parallel replicas | Run independent engines, each owning disjoint GPU groups, behind one HTTP front. | `"replicas"` in the run config or `--replicas`. | No cross-GPU communication between replicas; load balancing is done by the server. |

**Section sources**
- [MULTI_GPU.md:1-40](file://docs/MULTI_GPU.md#L1-L40)
- [SECOND_GPU.md:1-40](file://docs/SECOND_GPU.md#L1-L40)
- [replicas.py:1-25](file://serve/replicas.py#L1-L25)
- [generate.cpp:616-771](file://src/program/generate.cpp#L616-L771)

## Architecture Overview
At runtime, Strata can combine these mechanisms at different levels:

```mermaid
sequenceDiagram
    participant Client as "Client"
    participant HTTP as "serve/server.py"
    participant Router as "serve/replicas.py"
    participant EngineA as "Engine replica 0"
    participant EngineB as "Engine replica 1"
    participant GG as "GPU group A"
    participant GH as "GPU group B"

    Client->>HTTP: "POST /v1/chat/completions"
    HTTP->>Router: "Select replica"
    Router->>Router: "Cost = prompt tokens to re-read + running load"
    Router->>EngineA: "Route request"
    EngineA->>GG: "Run layer split / expert caches / peer tier"
    alt Replica B selected
        Router->>EngineB: "Route request"
        EngineB->>GH: "Run local multi-GPU mode"
    end
    EngineA-->>HTTP: "Token stream"
    HTTP-->>Client: "Response"
```

**Diagram sources**
- [server.py:1-25](file://serve/server.py#L1-L25)
- [replicas.py:15-25](file://serve/replicas.py#L15-L25)
- [replicas.py:334-361](file://serve/replicas.py#L334-L361)
- [MULTI_GPU.md:1-20](file://docs/MULTI_GPU.md#L1-L20)
- [SECOND_GPU.md:1-30](file://docs/SECOND_GPU.md#L1-L30)

## Detailed Component Analysis

### GPU Discovery and Enumeration
Strata identifies usable GPUs during setup and engine startup:

- NVIDIA devices are listed and filtered by capability and VRAM requirements; older or undersized cards may be rejected unless explicitly requested.
- AMD/HIP devices are enumerated through the installed engine’s device probe, with Windows-specific registry checks and UMA carve-out handling.
- Setup persists the chosen GPU list and layer-split policy into the model’s run configuration.

```mermaid
flowchart TD
    Start(["Setup start"]) --> ProbeNVIDIA["Probe NVIDIA devices"]
    ProbeNVIDIA --> FilterNV["Filter by compute capability, VRAM, and support"]
    ProbeNVIDIA --> PromptUser["Show supported combinations"]
    FilterNV --> PromptUser
    PromptUser --> Choice{"User chooses single or multi-GPU?"}
    Choice -->|Single| PersistOne["Persist one GPU"]
    Choice -->|Multi| PersistSplit["Persist gpu list + layer_split"]
    PersistOne --> End(["Ready"])
    PersistSplit --> End
```

**Diagram sources**
- [MULTI_GPU.md:12-40](file://docs/MULTI_GPU.md#L12-L40)
- [setup.py:1135-1145](file://setup.py#L1135-L1145)
- [setup.py:1296-1303](file://setup.py#L1296-L1303)
- [setup.py:2445-2456](file://setup.py#L2445-L2456)
- [setup.py:2552-2558](file://setup.py#L2552-L2558)

Key behaviors:

- NVIDIA discovery includes capability filtering and recommendation of the best pair when multiple cards can share the model.
- HIP device enumeration uses the installed binary’s device listing, mapped through `HIP_VISIBLE_DEVICES` ordering.
- Windows AMD devices may correct reported VRAM using the driver registry and apply UMA adjustments.
- The chosen GPU list and `layer_split` value are stored in the model’s JSON configuration for future starts.

**Section sources**
- [MULTI_GPU.md:12-40](file://docs/MULTI_GPU.md#L12-L40)
- [setup.py:1135-1145](file://setup.py#L1135-L1145)
- [setup.py:1296-1303](file://setup.py#L1296-L1303)
- [setup.py:2445-2456](file://setup.py#L2445-L2456)
- [setup.py:2552-2558](file://setup.py#L2552-L2558)

### Layer-Split Pipeline Parallelism
Layer-split is the primary multi-NVIDIA-GPU mode described in the documentation:

- Layers are partitioned contiguously across GPUs.
- Each GPU keeps dense weights for its stage, session state, KV cache, verify window, prompt-path buffers, and an expert cache for its owned layers.
- The last GPU also holds the output head and draft layer.
- Tokens move between stages once per verify window through pinned host memory; NVLink or peer-to-peer access is not required.
- Startup auto placement selects split points based on free VRAM and expert profile fit, preferring faster cards later when necessary.

```mermaid
flowchart TD
    ChooseCards["Choose GPUs and split strategy"] --> AutoSplit{"Auto or explicit split?"}
    AutoSplit -->|Auto| PlaceStages["Place stages by free VRAM and speed"]
    AutoSplit -->|Explicit| ValidateSplit["Validate split points"]
    PlaceStages --> LoadStage["Load each stage's dense weights"]
    ValidateSplit --> LoadStage
    LoadStage --> Prefill["Stream prompt chunks across stages"]
    Prefill --> Verify["Verify windows with expert rows"]
    Verify --> Handoff["Stage K -> Stage K+1 once per window"]
    Handoff --> Output["Last stage produces head output"]
```

**Diagram sources**
- [MULTI_GPU.md:1-20](file://docs/MULTI_GPU.md#L1-L20)
- [MULTI_GPU.md:41-120](file://docs/MULTI_GPU.md#L41-L120)
- [generate.cpp:665-718](file://src/program/generate.cpp#L665-L718)

Important configuration points:

- `--gpus` selects the visible NVIDIA cards.
- `--layer-split auto` or explicit layer indices control stage boundaries.
- `--split-device` controls which device indices are used for later stages.
- `--split-skip-if-fits` allows skipping the split when the first GPU can hold all needed experts plus context and reserve.
- `--vram-reserve-later-mib` sets a separate VRAM reserve for later stages.
- `STRATA_SPLIT_OWN` gives later cards their own prompt buffers.
- `STRATA_PREFILL_HELP` lets an idle stage help one-chunk prompts.
- `STRATA_STAGE_TRIM` loads only each stage’s dense weights when split points are explicit.

Memory distribution:

- Every stage retains its own dense weight copy, session state, verify window, prompt buffers, and expert cache.
- The host expert arena is shared among stages.
- WDDM caps pinned expert arena registration; Linux can pin more aggressively.
- Later-stage VRAM reserves should account for display-head usage differences.

PCIe bandwidth sharing:

- The engine probes and shares PCIe bandwidth per card.
- `--pcie-frac` can override automatic sharing behavior.
- Short-prompt and prefill-help modes change how much work happens locally versus streamed.

Correctness and identity:

- With certain opt-in features, outputs may differ slightly due to floating-point summation order or MMQ grouping changes.
- Bit-exact verification is used for hand-offs and some modes.

**Section sources**
- [MULTI_GPU.md:1-40](file://docs/MULTI_GPU.md#L1-L40)
- [MULTI_GPU.md:41-120](file://docs/MULTI_GPU.md#L41-L120)
- [MULTI_GPU.md:121-200](file://docs/MULTI_GPU.md#L121-L200)
- [generate.cpp:616-771](file://src/program/generate.cpp#L616-L771)
- [setup.py:1296-1303](file://setup.py#L1296-L1303)

### Secondary Expert Caches and Remote Optimization
Secondary expert caches add up to three helper GPUs:

- CUDA0 keeps the main dense layers, KV/state, MTP, and primary expert cache.
- CUDA1, CUDA2, and CUDA3 can fill complementary expert caches.
- Experts have one owner per `(layer, expert)` entry.
- Outputs from helpers return through pinned host buffers; launches can overlap but each layer waits for participating helpers.
- Placement strategies include stripe (by expert rank) and layer (one layer per helper).
- `--remote-expert-opt` reduces transferred vectors and skips redundant activation quantization for tokens already served by helpers.

```mermaid
flowchart TD
    Main["CUDA0 main cache"] --> Helpers["CUDA1/CUDA2/CUDA3 helper caches"]
    Helpers --> Reduce["Reduce partial sums on helper"]
    Reduce --> Return["Return one vector per token"]
    Main --> Continue["Continue layer computation"]
    Helpers -.-> Profile["Expert ranking fills helpers"]
    Helpers -.-> Opt["Remote optimization avoids duplicate work"]
```

**Diagram sources**
- [SECOND_GPU.md:1-40](file://docs/SECOND_GPU.md#L1-L40)
- [SECOND_GPU.md:41-120](file://docs/SECOND_GPU.md#L41-L120)
- [generate.cpp:994-1006](file://src/program/generate.cpp#L994-L1006)

Configuration highlights:

- `--expert-cache-device1 auto|N` sizes helper caches.
- `--gpu-placement stripe|layer` controls assignment.
- `--remote-expert-opt` enables optimized helper decode behavior.
- Secondary caches require visible CUDA devices and minimum free VRAM per card.

Constraints:

- Without secondary GPUs, behavior remains unchanged.
- Long contexts increase KV/state usage on CUDA0.
- Performance should be validated with identical requests across one, two, and four GPUs.

**Section sources**
- [SECOND_GPU.md:1-40](file://docs/SECOND_GPU.md#L1-L40)
- [SECOND_GPU.md:41-120](file://docs/SECOND_GPU.md#L41-L120)
- [generate.cpp:994-1006](file://src/program/generate.cpp#L994-L1006)

### Peer Tier Across GPUs
The peer tier is an alternative to secondary expert caches:

- `--peer-device N` places an adaptive expert cache on another GPU.
- It computes rows for its experts and exchanges activations/results over P2P paths such as NVLink.
- It is incompatible with layer split and secondary expert caches.
- Sizing uses `--peer-reserve-mib`, `--peer-slots`, `--peer-adapt-swaps`, and `--peer-prefill-rows`.

```mermaid
flowchart TD
    Primary["Primary GPU"] --> PeerTier["Peer tier GPU"]
    PeerTier --> Rows["Compute expert rows"]
    Rows --> P2P["Exchange activations/results over P2P"]
    Primary --> Merge["Merge results and continue"]
```

**Diagram sources**
- [SECOND_GPU.md:120-173](file://docs/SECOND_GPU.md#L120-L173)
- [generate.cpp:1004-1010](file://src/program/generate.cpp#L1004-L1010)

Practical notes:

- The server adds `--layer-split` automatically when `--peer-device` is not present.
- With a peer, mapped host buffers gain portable allocation because a second context writes them.
- Fused int8 prompt kernels are not yet combined with the peer tier’s rows.

**Section sources**
- [SECOND_GPU.md:120-173](file://docs/SECOND_GPU.md#L120-L173)
- [generate.cpp:1004-1010](file://src/program/generate.cpp#L1004-L1010)

### Data-Parallel Replicas
Replicas provide horizontal scaling by running independent engine instances:

- Each replica owns a disjoint group of GPUs.
- Requests are routed to the replica with the lowest estimated cost: prompt tokens it must re-read plus a penalty for currently running requests.
- Conversations prefer returning to the same replica until waiting becomes cheaper than re-reading the prompt.
- On Linux, replicas can be assigned disjoint physical CPU cores to avoid contention.

```mermaid
classDiagram
    class ReplicaConfigError {
        +error_message
    }

    class Router {
        +chain(ids)
        +matched(ids)
        +note(replica, ids)
        +forget(replica)
    }

    class ReplicaEngine {
        +engines
        +router
        +inflight
        +routed
        +select_replica()
        +replica_view()
    }

    ReplicaEngine --> Router : "uses"
```

**Diagram sources**
- [replicas.py:15-25](file://serve/replicas.py#L15-L25)
- [replicas.py:43-111](file://serve/replicas.py#L43-L111)
- [replicas.py:123-169](file://serve/replicas.py#L123-L169)
- [replicas.py:334-361](file://serve/replicas.py#L334-L361)
- [replicas.py:301-304](file://serve/replicas.py#L301-L304)

Configuration examples:

- `"replicas": 2` splits the global GPU list evenly.
- `"replicas": [{"gpus": [0, 1]}, {"gpus": [2, 3]}]` names GPU groups explicitly.
- `serve/server.py --replicas N` starts multiple engines behind one server.
- Per-replica overrides allow custom `env` and `args`.

Isolation and monitoring:

- Each replica has its own log and learned-profile file suffix.
- `/metrics` exposes alive status, running count, routed count, and batch size per replica.
- Dead replicas are healed with cooldowns; missing conversations are recovered by hashing prompt blocks.

**Section sources**
- [replicas.py:1-25](file://serve/replicas.py#L1-L25)
- [replicas.py:43-111](file://serve/replicas.py#L43-L111)
- [replicas.py:123-169](file://serve/replicas.py#L123-L169)
- [replicas.py:301-361](file://serve/replicas.py#L301-L361)

### Mixed-Vendor and Compatibility Constraints
Strata’s documented compatibility for multi-GPU setups is restrictive:

- Layer split across NVIDIA cards is the supported multi-NVIDIA mode.
- Intel GPUs and mixed NVIDIA/AMD configurations are not supported for layer split.
- AMD cards can share a model among themselves using the HIP backend, configured separately.
- Older NVIDIA cards below the required compute capability are generally excluded unless explicitly named and experimental CUDA 12 is used.
- Cards with less than 8 GB VRAM are generally excluded in multi-GPU mode unless explicitly named and accepted.

Operational implications:

- Use one vendor stack per accelerator family.
- Prefer newer NVIDIA GPUs meeting the minimum capability requirement.
- For AMD acceleration, use the HIP backend consistently.
- Always validate performance with identical prompts and sampling parameters.

**Section sources**
- [MULTI_GPU.md:31-40](file://docs/MULTI_GPU.md#L31-L40)
- [MULTI_GPU.md:156-173](file://docs/MULTI_GPU.md#L156-L173)
- [SECOND_GPU.md:1-30](file://docs/SECOND_GPU.md#L1-L30)

### Resource Isolation and Memory Policies
Strata isolates resources at several levels:

| Resource | Policy | Notes |
|---|---|---|
| Dense weights | Per-stage copy in layer split; optional trimming for explicit splits. | Trimming frees VRAM for expert caches. |
| Session state and KV cache | Per GPU/stage. | Larger contexts increase per-card memory pressure. |
| Expert arena | Shared host RAM across stages. | WDDM pins limited arena; Linux can pin more. |
| Prompt buffers | Per stage, configurable. | Short-prompt help and `STRATA_SPLIT_OWN` affect buffer ownership. |
| Peer-tier buffers | Peer reserve plus portable host allocation. | Only relevant when `--peer-device` is enabled. |
| Replica CPU cores | Disjoint physical cores on Linux. | Reduces host-thread contention between engines. |

Environment and flags influencing isolation:

- `STRATA_ARENA_PIN_GIB`: controls pinned arena size under WDDM.
- `STRATA_SPLIT_OWN`: gives later cards their own prompt buffers.
- `STRATA_PREFILL_HELP`: enables idle-stage help for short prompts.
- `STRATA_STAGE_TRIM`: enables per-stage dense-weight trimming.
- `--vram-reserve-mib` and `--vram-reserve-later-mib`: control VRAM headroom.
- `--peer-reserve-mib`: leaves VRAM free on the peer tier.

**Section sources**
- [MULTI_GPU.md:121-200](file://docs/MULTI_GPU.md#L121-L200)
- [SECOND_GPU.md:120-173](file://docs/SECOND_GPU.md#L120-L173)
- [replicas.py:19-25](file://serve/replicas.py#L19-L25)
- [generate.cpp:616-771](file://src/program/generate.cpp#L616-L771)

### Scaling Considerations and Bottleneck Identification
Scaling recommendations:

- Prefer the fastest card last in layer split when auto placement is used, because the last stage handles the head, draft, and verify.
- Avoid adding a much slower third card to an already capable pair; every extra card costs a round per window.
- More cards help when routed experts do not fit the fastest cards.
- For data-parallel scaling, ensure each replica has enough VRAM to hold its full model shard or expert configuration.
- Monitor per-replica cost, running counts, and routed counts to detect hotspots.

Common bottlenecks:

- PCIe bandwidth saturation between stages or between primary and peer/helper tiers.
- KV/cache growth increasing per-card memory pressure.
- Expert arena pinning limits causing fallback streaming.
- Helper or peer tiers introducing synchronization overhead.
- CPU core contention when replicas share threads.

Monitoring indicators:

- Engine logs showing layer split choices, expert residency, and transfer sizes.
- Replica metrics showing alive status, running requests, and routed counts.
- Token throughput comparisons across one, two, and four GPUs.
- Per-request logs comparing transferred MiB with previous full-row transfers.

**Section sources**
- [MULTI_GPU.md:174-200](file://docs/MULTI_GPU.md#L174-L200)
- [SECOND_GPU.md:41-120](file://docs/SECOND_GPU.md#L41-L120)
- [replicas.py:334-361](file://serve/replicas.py#L334-L361)
- [replicas.py:301-304](file://serve/replicas.py#L301-L304)

## Dependency Analysis
Multi-GPU configuration flows from user input through setup persistence, server lifecycle, and engine flags.

```mermaid
graph LR
    UserFlags["CLI / setup flags"] --> Setup["setup.py"]
    Config["strata-*.json"] --> Setup
    Setup --> Persist["Persist gpu, layer_split, args"]
    Persist --> Server["serve/server.py"]
    Server --> Replicas["serve/replicas.py"]
    Replicas --> EngineArgs["Engine arguments"]
    EngineArgs --> Generate["src/program/generate.cpp"]
    Generate --> Devices["NVIDIA / HIP devices"]
```

**Diagram sources**
- [setup.py:1296-1303](file://setup.py#L1296-L1303)
- [setup.py:3935-3939](file://setup.py#L3935-L3939)
- [server.py:1-25](file://serve/server.py#L1-L25)
- [replicas.py:91-111](file://serve/replicas.py#L91-L111)
- [generate.cpp:616-771](file://src/program/generate.cpp#L616-L771)

Coupling observations:

- Layer split and peer tier are mutually exclusive at the engine level.
- Secondary expert caches and peer tier are also mutually exclusive.
- Replicas operate independently of intra-engine multi-GPU modes; they wrap multiple engines.
- Setup persists key multi-GPU fields alongside general server settings.

**Section sources**
- [SECOND_GPU.md:120-173](file://docs/SECOND_GPU.md#L120-L173)
- [generate.cpp:1004-1006](file://src/program/generate.cpp#L1004-L1006)
- [setup.py:3935-3939](file://setup.py#L3935-L3939)
- [replicas.py:91-111](file://serve/replicas.py#L91-L111)

## Performance Considerations
Optimization guidance:

- Use layer split when experts do not fit the fastest GPU(s), rather than adding a slow third card unnecessarily.
- Tune `--pcie-frac` only after measuring whether automatic bandwidth sharing is insufficient.
- Enable `STRATA_PREFILL_HELP` for short prompts on split systems, understanding that outputs may not be bit-identical.
- Enable `STRATA_STAGE_TRIM` with explicit split points to maximize expert-cache capacity.
- Use `--remote-expert-opt` with secondary expert caches when helper cards are configured.
- Size peer-tier VRAM reserves carefully; too small causes buffer pressure, too large wastes VRAM.
- Use replicas when you need independent pipelines rather than forcing one oversized layer split.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common multi-GPU issues and resolutions:

| Symptom | Likely cause | Recommended action |
|---|---|---|
| Layer split refuses mixed NVIDIA/AMD | Unsupported vendor mix | Use one vendor stack per accelerator family. |
| Third card slows down a working pair | Extra card adds per-window hand-off cost | Remove the slow card or test without it. |
| Short prompts perform poorly on split | Idle-stage prefill help not enabled | Try `STRATA_PREFILL_HELP=1`. |
| Host RAM grows unexpectedly | Large pinned expert arena under WDDM | Adjust `STRATA_ARENA_PIN_GIB`. |
| Later stage OOM while early stage has room | VRAM reserve mismatch | Tune `--vram-reserve-mib` and `--vram-reserve-later-mib`. |
| Peer tier fails to start | Conflicts with layer split or secondary caches | Use either peer tier or secondary caches, not both. |
| Replicas share CPU contention | Disabled or unavailable disjoint CPU affinity | Ensure Linux topology access or set `replica_cpus` appropriately. |
| Throughput does not improve across replicas | Unequal GPU groups or cold caches | Check replica routing, GPU groups, and warm-up behavior. |

Monitoring tips:

- Inspect engine logs for layer split decisions, expert residency, and transfer sizes.
- Use replica metrics to identify dead or overloaded replicas.
- Compare token throughput across single-GPU, multi-GPU, and replica configurations.
- Validate correctness when enabling non-bit-identical features.

**Section sources**
- [MULTI_GPU.md:31-40](file://docs/MULTI_GPU.md#L31-L40)
- [MULTI_GPU.md:121-200](file://docs/MULTI_GPU.md#L121-L200)
- [SECOND_GPU.md:120-173](file://docs/SECOND_GPU.md#L120-L173)
- [replicas.py:301-361](file://serve/replicas.py#L301-L361)

## Conclusion
Strata’s multi-GPU design separates concerns across four layers:

- Device discovery and user-driven selection occur in setup.
- The server manages engine lifecycle and can distribute requests across data-parallel replicas.
- The engine implements accelerator-aware execution through layer split, secondary caches, peer tier, and pipelined windows.
- Documentation defines supported modes, incompatibilities, and measured trade-offs.

For production deployments:

- Prefer consistent vendor stacks per accelerator family.
- Choose layer split for intra-node expert-capacity scaling and replicas for horizontal request scaling.
- Carefully size VRAM reserves, expert arenas, and peer/helper tiers.
- Measure PCIe bandwidth, per-stage latency, and replica routing cost.
- Validate correctness when enabling optimizations that change floating-point summation or grouping order.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Practical Configuration Examples

#### Layer Split Across Two NVIDIA GPUs
- Select GPUs: `--gpus 0,2`.
- Use automatic split: `--layer-split auto`.
- Optionally skip split if the first GPU fits everything: `--split-skip-if-fits`.
- Tune later-stage reserve: `--vram-reserve-later-mib N`.
- Persist settings in the model configuration as `gpu` and `layer_split`.

**Section sources**
- [MULTI_GPU.md:12-40](file://docs/MULTI_GPU.md#L12-L40)
- [MULTI_GPU.md:41-120](file://docs/MULTI_GPU.md#L41-L120)
- [setup.py:1296-1303](file://setup.py#L1296-L1303)

#### Secondary Expert Caches
- Configure helper caches: `--expert-cache-device1 auto --expert-cache-device2 auto`.
- Enable remote optimization: `--remote-expert-opt`.
- Choose placement: `--gpu-placement stripe` or `--gpu-placement layer`.

**Section sources**
- [SECOND_GPU.md:1-40](file://docs/SECOND_GPU.md#L1-L40)
- [SECOND_GPU.md:41-120](file://docs/SECOND_GPU.md#L41-L120)
- [generate.cpp:994-1006](file://src/program/generate.cpp#L994-L1006)

#### Peer Tier
- List both GPUs in the run config: `"gpu": [0, 1]`.
- Add peer argument: `--peer-device 1`.
- Reserve peer VRAM: `--peer-reserve-mib N`.
- Do not combine with `--layer-split` or `--expert-cache-device1..3`.

**Section sources**
- [SECOND_GPU.md:120-173](file://docs/SECOND_GPU.md#L120-L173)
- [generate.cpp:1004-1010](file://src/program/generate.cpp#L1004-L1010)

#### Data-Parallel Replicas
- Even split: `"replicas": 2`.
- Explicit groups: `"replicas": [{"gpus": [0, 1]}, {"gpus": [2, 3]}]`.
- Per-replica overrides: add `"env"` and `"args"` inside each replica entry.

**Section sources**
- [replicas.py:1-25](file://serve/replicas.py#L1-L25)
- [replicas.py:43-111](file://serve/replicas.py#L43-L111)

### Environment Variables Summary
- `STRATA_ARENA_PIN_GIB`: Controls pinned expert arena size under WDDM.
- `STRATA_SPLIT_OWN`: Gives later split cards their own prompt buffers.
- `STRATA_PREFILL_HELP`: Enables idle-stage help for short prompts.
- `STRATA_STAGE_TRIM`: Enables per-stage dense-weight trimming with explicit splits.
- `STRATA_PIPELINE_DEBUG`: Enables debug diagnostics for pipelined windows.

**Section sources**
- [MULTI_GPU.md:121-200](file://docs/MULTI_GPU.md#L121-L200)
- [generate.cpp:340-344](file://src/program/generate.cpp#L340-L344)

### Editable Run-Config Keys Related to Resources
The server’s Settings view exposes editable keys including `vram_reserve_mib`, which maps to the engine flag controlling VRAM reserve. Other multi-GPU settings are typically persisted by setup rather than edited through the Settings view.

**Section sources**
- [runconfig.py:1-25](file://serve/runconfig.py#L1-L25)
- [runconfig.py:26-50](file://serve/runconfig.py#L26-L50)
- [setup.py:3935-3939](file://setup.py#L3935-L3939)