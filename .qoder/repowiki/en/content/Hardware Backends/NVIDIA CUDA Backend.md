# NVIDIA CUDA Backend

<cite>
**Referenced Files in This Document**   
- [INSTALL.md](file://docs/INSTALL.md)
- [NVIDIA_V100.md](file://docs/NVIDIA_V100.md)
- [OLDER_GPUS.md](file://docs/OLDER_GPUS.md)
- [MULTI_GPU.md](file://docs/MULTI_GPU.md)
- [TROUBLESHOOTING.md](file://docs/TROUBLESHOOTING.md)
- [DETAILS.md](file://docs/DETAILS.md)
- [device.cu](file://src/core/device.cu)
- [generate.cpp](file://src/program/generate.cpp)
- [memory.hpp](file://include/strata/platform/memory.hpp)
- [memory.cpp](file://src/platform/memory.cpp)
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
This document explains the NVIDIA CUDA backend used by Strata. It covers supported GPU families, driver and toolkit requirements, installation flow, environment variables, memory management, multi-GPU layer splitting, performance tuning, and the runtime behavior around device enumeration, stream handling, and kernel selection. The goal is to help users set up NVIDIA hardware correctly and understand how Strata chooses kernels and moves data between CPU RAM, host pinned buffers, and one or more GPUs.

## Project Structure
The NVIDIA backend is implemented as part of the core C++ engine and its CUDA kernels:

- Runtime device access and diagnostics are in a CUDA source file that wraps `cudaGetDeviceCount`, `cudaGetDeviceProperties`, and error checking.
- Program entry-point argument parsing, environment setup, and multi-GPU orchestration live in the program generator.
- Host-side memory locking, resident/expert arena handling, read-ahead, and OS budget helpers are under the platform layer.
- Documentation files describe supported cards, older GPU paths, multi-GPU behavior, and troubleshooting.

```mermaid
graph TB
    subgraph "User Space"
        Installer["Installer / Setup"]
        Server["Server / Launcher"]
    end

    subgraph "C++ Engine"
        Generate["Program Generator<br/>Argument Parsing & Orchestration"]
        Device["CUDA Device Runtime<br/>Enumerate & Properties"]
        Memory["Platform Memory<br/>Locking, Read-Ahead, Budgets"]
    end

    subgraph "GPU Kernels"
        Prefill["Prefill Kernels"]
        Decode["Decode & Verify Kernels"]
        Expert["Expert MMQ / GDN / Router Kernels"]
    end

    Installer --> Server
    Server --> Generate
    Generate --> Device
    Generate --> Memory
    Generate --> Prefill
    Generate --> Decode
    Generate --> Expert
```

**Diagram sources**
- [device.cu:1-80](file://src/core/device.cu#L1-L80)
- [generate.cpp:2320-2340](file://src/program/generate.cpp#L2320-L2340)
- [memory.hpp:1-80](file://include/strata/platform/memory.hpp#L1-L80)

**Section sources**
- [device.cu:1-80](file://src/core/device.cu#L1-L80)
- [generate.cpp:2320-2340](file://src/program/generate.cpp#L2320-L2340)
- [memory.hpp:1-80](file://include/strata/platform/memory.hpp#L1-L80)

## Core Components

### Supported Hardware and Compatibility Matrix
Strata’s supported NVIDIA family starts at RTX 20 (Turing) and includes RTX 30, RTX 40, and RTX 50 series. The recommended minimum VRAM for comfortable operation is 12 GB; 8 GB can run but may be slower. Pascal (e.g., P100, P40), Volta (V100, Titan V), and earlier architectures are experimental through a separate CUDA 12-based engine path.

| Family | Compute capability | Support level | Notes |
|---|---:|---|---|
| RTX 20 (Turing) | 7.5 | Supported | Ready-made engines provided; optional FP16 tensor-core BF16 projection path available |
| RTX 30 (Ampere) | 8.6 | Supported | Recommended target for most workloads |
| RTX 40 (Ada) | 8.9 | Supported | Native BF16 tensor cores |
| RTX 50 (Blackwell) | 12.0 | Supported | Requires a compatible CUDA toolchain; ready-made engines avoid known compiler bugs |
| Tesla V100 / Titan V (Volta) | 7.0 | Experimental | Needs CUDA 12.x build; special attention kernels and flags documented separately |
| Tesla P100 / P40 / GTX 10-series (Pascal) | 6.0–6.1 | Experimental | CUDA 12.x engine; some paths use FP32 emulation where native tensor cores are absent |

Driver requirement for the standard supported path is a current NVIDIA driver version 580 or newer on Windows and Linux. Docker builds require the NVIDIA Container Toolkit and a driver supporting the expected CUDA stack.

**Section sources**
- [INSTALL.md:15-45](file://docs/INSTALL.md#L15-L45)
- [NVIDIA_V100.md:1-20](file://docs/NVIDIA_V100.md#L1-L20)
- [OLDER_GPUS.md:1-40](file://docs/OLDER_GPUS.md#L1-L40)

### Driver and CUDA Toolkit Requirements

- **Standard supported NVIDIA path:** driver 580 or newer; ready-made engines ship with CUDA libraries for RTX 20/30/40/50 when possible.
- **Docker on Linux:** requires the NVIDIA Container Toolkit and a driver capable of the expected CUDA stack; default images cover RTX 30, RTX 40, RTX 50, and A-series compute capabilities.
- **Experimental older GPU path:** Pascal/Volta requires CUDA 12.x because CUDA 13 dropped support for those architectures. Setup maintains a second engine (`engine-cuda12`) built with a CUDA 12.x toolkit.
- **Known compiler issue:** RTX 50 (sm_120) source builds should not use CUDA 13.2.0 or 13.2.1; use CUDA 13.0, 13.1, or 13.2.2.

Environment variable control over the toolkit can be exercised by pointing setup at a specific `nvcc` when multiple toolkits are installed.

**Section sources**
- [INSTALL.md:25-75](file://docs/INSTALL.md#L25-L75)
- [NVIDIA_V100.md:15-30](file://docs/NVIDIA_V100.md#L15-L30)
- [OLDER_GPUS.md:40-120](file://docs/OLDER_GPUS.md#L40-L120)
- [TROUBLESHOOTING.md:120-160](file://docs/TROUBLESHOOTING.md#L120-L160)

### Installation Procedures

#### Desktop installation
- On Windows, run the start script and answer setup questions; it installs Python, the engine, and the model.
- On Linux, run the setup script; it installs required packages automatically on Ubuntu distributions.
- For NVIDIA, setup prefers ready-made engines for RTX 20/30/40/50. If no ready-made engine matches, it offers to install Visual Studio Build Tools plus the CUDA Toolkit on Windows, or `build-essential` plus CUDA on Ubuntu, then compiles the engine once.

#### Docker installation
- Install Docker with the NVIDIA Container Toolkit.
- Build the image; you can restrict `CUDA_ARCHITECTURES` to speed up building for a single card family.
- Run the container with GPU access, port mapping, persistent volume, and optional environment variables such as `MODEL`, `FAMILY`, `CONTEXT`, `VISION`, `KV`, `GPUS`, `GPU`, `LAYER_SPLIT`, `RESIDENT_BUDGET_GIB`, and `KV_STREAMING`.

#### Choosing CUDA versions and older GPUs
- If only Pascal or Volta NVIDIA devices are present, setup uses the CUDA 12 engine.
- You can force CUDA 12 with an explicit option or environment setting.
- You can also opt into listing older cards as usable before setup considers them.

**Section sources**
- [INSTALL.md:35-120](file://docs/INSTALL.md#L35-L120)
- [OLDER_GPUS.md:40-120](file://docs/OLDER_GPUS.md#L40-L120)

## Architecture Overview
At startup, Strata’s program generator parses command-line arguments and environment variables, selects the appropriate CUDA toolkit/engine, configures visible devices, and decides whether to run on one GPU or split layers across multiple GPUs. The CUDA device runtime then enumerates devices, reports properties, and performs error-checked CUDA calls.

```mermaid
sequenceDiagram
    participant User as "User"
    participant Setup as "Setup / Installer"
    participant Engine as "Program Generator"
    participant CUDA as "CUDA Runtime"
    participant GPU as "NVIDIA GPU"

    User->>Setup: Run setup or start script
    Setup->>Engine: Prepare model, engine, and configuration
    Engine->>CUDA: Configure visible devices and primary device
    CUDA-->>Engine: Device count and properties
    Engine->>Engine: Select supported architecture and kernels
    Engine->>GPU: Load weights, expert caches, and KV state
    Engine->>GPU: Execute prefill, decode, and verify kernels
```

**Diagram sources**
- [generate.cpp:2320-2340](file://src/program/generate.cpp#L2320-L2340)
- [generate.cpp:3450-3475](file://src/program/generate.cpp#L3450-L3475)
- [device.cu:40-80](file://src/core/device.cu#L40-L80)

## Detailed Component Analysis

### Device Enumeration and Diagnostics
The CUDA device module provides:

- A safe wrapper that throws a typed error when a CUDA call fails.
- `device_count()`: queries the number of CUDA devices and normalizes invalid counts to zero.
- `device_summary()`: returns device name and details such as compute capability and VRAM size.
- Primary device selection: the engine sets a preferred device before creating contexts.

```mermaid
flowchart TD
    Start(["CUDA initialization"]) --> Count["Query device count"]
    Count --> Valid{"Valid count?"}
    Valid -->|No| Normalize["Return zero devices"]
    Valid -->|Yes| Summary["Query device properties"]
    Summary --> Detail["Format name, compute capability, VRAM"]
    Detail --> End(["Device summary"])
```

**Diagram sources**
- [device.cu:1-80](file://src/core/device.cu#L1-L80)

**Section sources**
- [device.cu:1-80](file://src/core/device.cu#L1-L80)

### Environment Variables and Visibility Control
Strata controls which devices are visible before any CUDA call is made. It writes `CUDA_VISIBLE_DEVICES` (or `HIP_VISIBLE_DEVICES` for AMD) early in the process so the underlying runtime sees only the intended devices. The launcher also supports:

- `CUDA_VISIBLE_DEVICES`: restricts visible devices.
- `STRATA_PRIMARY_DEVICE`: selects which visible device runs the engine’s main session; this must be set before any context exists.
- Additional per-model environment entries can be stored in the model configuration.

```mermaid
flowchart TD
    Parse["Parse arguments and env"] --> Visible["Set CUDA_VISIBLE_DEVICES or HIP_VISIBLE_DEVICES"]
    Visible --> Primary["Read STRATA_PRIMARY_DEVICE"]
    Primary --> SetPrimary["Set primary device before first CUDA context"]
    SetPrimary --> Launch["Launch engine with selected device(s)"]
```

**Diagram sources**
- [generate.cpp:2320-2340](file://src/program/generate.cpp#L2320-L2340)
- [generate.cpp:3450-3475](file://src/program/generate.cpp#L3450-L3475)

**Section sources**
- [generate.cpp:2320-2340](file://src/program/generate.cpp#L2320-L2340)
- [generate.cpp:3450-3475](file://src/program/generate.cpp#L3450-L3475)

### Multi-GPU Layer Split
Strata implements pipeline-style layer parallelism rather than tensor parallelism. Layers are partitioned into contiguous ranges, one range per GPU. Each GPU loads only its own dense weights and keeps an expert cache for its layers. Prompts flow through stages one chunk at a time, with minimal hand-off overhead.

Key behaviors:

- Auto placement chooses split points based on free VRAM and profiled expert density.
- The last stage also runs the output head and draft layer.
- Optional trimming lets each stage load only its own dense weights, saving VRAM for expert caching.
- Short-prompt optimization and prefill helper modes can improve throughput on two-GPU splits.
- The resident expert mode works across stages, keeping experts in host RAM and swapping evicted ones back to the owning GPU.

```mermaid
flowchart TD
    Plan["Plan layer split"] --> Stage0["Stage 0: layers 0..K-1"]
    Plan --> Stage1["Stage 1: layers K..L-1"]
    Plan --> StageLast["Last stage: remaining layers + head + draft"]
    Stage0 --> Handoff["Stream prompt chunk to next stage"]
    Stage1 --> Handoff
    Handoff --> Decode["Each stage computes its layers"]
    Decode --> Output["Last stage produces tokens"]
```

**Diagram sources**
- [MULTI_GPU.md:1-60](file://docs/MULTI_GPU.md#L1-L60)
- [generate.cpp:2940-3060](file://src/program/generate.cpp#L2940-L3060)
- [generate.cpp:3740-3790](file://src/program/generate.cpp#L3740-L3790)

**Section sources**
- [MULTI_GPU.md:1-120](file://docs/MULTI_GPU.md#L1-L120)
- [generate.cpp:2940-3060](file://src/program/generate.cpp#L2940-L3060)
- [generate.cpp:3740-3790](file://src/program/generate.cpp#L3740-L3790)

### Stream Handling and Execution Model
Strata uses the CUDA runtime for GPU execution. The codebase contains many CUDA-related calls and tests across prefill, decode, verification, and expert kernels. In the analyzed files, explicit stream creation is not centralized in the device module; instead, execution flows through higher-level modules that invoke CUDA kernels via generated programs and kernel wrappers.

Important implementation notes:

- Error handling is performed through a CUDA error-checking helper that converts failure codes into typed exceptions.
- The device module focuses on device discovery, properties, and primary device selection.
- Stream and event management are generally handled closer to the kernel launch sites in the prefill, verify, and program-generation layers.

```mermaid
flowchart TD
    ProgramGen["Program generator builds execution plan"] --> KernelCalls["Kernel launches via generated programs"]
    KernelCalls --> CUDAExec["CUDA runtime executes kernels"]
    CUDAExec --> Errors["Error-checked CUDA calls"]
    Errors --> Result["Results returned to host or staged for next stage"]
```

**Diagram sources**
- [device.cu:1-40](file://src/core/device.cu#L1-L40)
- [generate.cpp:3450-3475](file://src/program/generate.cpp#L3450-L3475)

**Section sources**
- [device.cu:1-40](file://src/core/device.cu#L1-L40)
- [generate.cpp:3450-3475](file://src/program/generate.cpp#L3450-L3475)

### Kernel Selection Logic
Kernel selection depends on architecture, build flags, and runtime switches:

- The ready-made engine targets supported RTX families and their native tensor-core paths.
- Experimental older GPU paths lower the minimum compute capability and compile alternative kernels.
- Flags such as BF16 tensor-core usage, attention variants, and pre-sm_80 scorer choices affect which kernels run.
- Volta-specific attention and expert paths are documented separately.

Examples of relevant selection logic:

- Older GPU builds enable additional kernel paths and replace intrinsics unavailable on older architectures.
- Turing and pre-sm_80 paths may use FP32 FMA scorers or converted BF16 paths depending on flags.
- Volta-specific optimizations include int8 DP4A experts, FP16 tensor-core projections, and tailored attention kernels.

```mermaid
flowchart TD
    Arch["Detect GPU architecture"] --> BuildType{"Ready-made or experimental build?"}
    BuildType -->|Ready-made| RTXPath["RTX 20/30/40/50 kernels"]
    BuildType -->|Experimental| OldPath["Older GPU kernel paths"]
    RTXPath --> Flags["Apply runtime flags"]
    OldPath --> Flags
    Flags --> Kernels["Select specific kernels"]
```

**Diagram sources**
- [OLDER_GPUS.md:40-176](file://docs/OLDER_GPUS.md#L40-L176)
- [NVIDIA_V100.md:20-91](file://docs/NVIDIA_V100.md#L20-L91)

**Section sources**
- [OLDER_GPUS.md:40-176](file://docs/OLDER_GPUS.md#L40-L176)
- [NVIDIA_V100.md:20-91](file://docs/NVIDIA_V100.md#L20-L91)

### Memory Management Options
Strata manages three major memory tiers:

1. **Host RAM:** Holds expert copies, conversation state, and staging buffers. Resident mode locks a subset of experts in RAM to avoid disk reads during decoding.
2. **Host pinned memory:** Used for efficient PCIe transfers and large arenas; Windows has constraints around shared non-local GPU memory budgets.
3. **GPU VRAM:** Holds dense weights, KV cache, expert caches, prompt buffers, and active activations.

Key platform features:

- Resident memory locking raises the process working-set minimum on Windows and uses `mlock` on Linux.
- Shared GPU memory budget probing on Windows uses DXGI to estimate the non-local memory budget and usage.
- File-cache-aware logic decides whether mapped expert reads should go through the OS page cache or unbuffered direct reads.
- Read-ahead helpers request upcoming file data on Linux without blocking.

```mermaid
flowchart TD
    Experts["Experts"] --> Resident["Resident RAM copy"]
    Experts --> Mapped["Mapped from disk"]
    Resident --> Pinned["Page-locked or resident host buffer"]
    Mapped --> Cache["OS file cache"]
    Pinned --> PCIe["PCIe transfer to GPU"]
    Cache --> PCIe
    PCIe --> GPU["GPU VRAM"]
```

**Diagram sources**
- [memory.hpp:1-80](file://include/strata/platform/memory.hpp#L1-L80)
- [memory.cpp:1-200](file://src/platform/memory.cpp#L1-L200)

**Section sources**
- [memory.hpp:1-80](file://include/strata/platform/memory.hpp#L1-L80)
- [memory.cpp:1-200](file://src/platform/memory.cpp#L1-L200)

## Dependency Analysis
The NVIDIA backend depends on:

- The CUDA runtime for device enumeration and kernel execution.
- Platform APIs for memory locking, huge pages, read-ahead, and Windows DXGI budget probing.
- Program generation logic for choosing engines, visible devices, and multi-GPU splits.
- Documentation-driven policy for supported architectures and fallback paths.

```mermaid
graph LR
    Docs["Installation & Troubleshooting Docs"] --> Policy["Compatibility & Tuning Policy"]
    Policy --> Generate["Program Generator"]
    Generate --> CUDA["CUDA Runtime"]
    Generate --> Platform["Platform Memory"]
    Platform --> OS["Windows / Linux OS"]
    CUDA --> GPU["NVIDIA GPU"]
```

**Diagram sources**
- [INSTALL.md:15-75](file://docs/INSTALL.md#L15-L75)
- [TROUBLESHOOTING.md:1-120](file://docs/TROUBLESHOOTING.md#L1-L120)
- [generate.cpp:2320-2340](file://src/program/generate.cpp#L2320-L2340)
- [memory.cpp:1-200](file://src/platform/memory.cpp#L1-L200)

**Section sources**
- [INSTALL.md:15-75](file://docs/INSTALL.md#L15-L75)
- [TROUBLESHOOTING.md:1-120](file://docs/TROUBLESHOOTING.md#L1-L120)
- [generate.cpp:2320-2340](file://src/program/generate.cpp#L2320-L2340)
- [memory.cpp:1-200](file://src/platform/memory.cpp#L1-L200)

## Performance Considerations

### Optimization Flags and Environment Variables
Relevant NVIDIA-focused options include:

- `STRATA_CUDA=12`: select the experimental CUDA 12 engine for older GPUs.
- `STRATA_EXPERIMENTAL_SM60=1`: allow Pascal/Volta devices to be considered usable.
- `STRATA_BF16_TC=1|0`: enable or disable FP16 tensor-core BF16 projection paths where applicable.
- `STRATA_SELECT_SIMT=1|0`: choose warp vs tiled FMAs for pre-sm_80 CUDA scorer paths.
- `STRATA_PROMPT_ATTN_OLD=1`: use an older attention kernel variant on Volta.
- `STRATA_ATTN_PRE75=0|1`: control older attention kernel defaults on older architectures.
- `CUDA_VISIBLE_DEVICES`: restrict visible devices.
- `STRATA_PRIMARY_DEVICE`: choose the primary device before CUDA context creation.

Additional general tuning options appear in installation and details documentation, including KV precision, KV streaming, speculative decoding, and prefill strategies.

**Section sources**
- [OLDER_GPUS.md:120-176](file://docs/OLDER_GPUS.md#L120-L176)
- [NVIDIA_V100.md:20-91](file://docs/NVIDIA_V100.md#L20-L91)
- [DETAILS.md:1-120](file://docs/DETAILS.md#L1-L120)

### Multi-GPU Throughput
Multi-GPU layer splitting improves prompt reading by overlapping stages and increases expert-cache capacity by distributing layers. Measured results show prompt throughput gains while decode remains close to the fastest card alone. Auto split placement balances expert coverage and free VRAM.

**Section sources**
- [MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)

## Troubleshooting Guide

### Driver Too Old
If setup reports the NVIDIA driver is too old, update the driver using the NVIDIA App or the NVIDIA drivers website, restart the system, and rerun setup.

**Section sources**
- [TROUBLESHOOTING.md:15-35](file://docs/TROUBLESHOOTING.md#L15-L35)

### CUDA Toolkit Build Issues
Known Linux build mismatches include:

- GCC newer than the CUDA toolkit accepts: install a matching `g++` version and pass it via environment variables.
- glibc 2.43 with CUDA 12.9: switch to CUDA 12.8 or a newer toolkit.
- RTX 50 sm_120 source builds with CUDA 13.2.0 or 13.2.1 produce incorrect kernels; use CUDA 13.0, 13.1, or 13.2.2.

**Section sources**
- [TROUBLESHOOTING.md:40-160](file://docs/TROUBLESHOOTING.md#L40-L160)

### VRAM Pressure and Slow Decoding
Symptoms include very slow decoding, frequent disk reads, or low free VRAM messages. Common causes:

- Explicit expert cache sizes that exceed available VRAM.
- Monitor or other GPU programs consuming VRAM.
- Low-RAM resident mode pinning too much RAM.

Recommended actions:

- Use automatic expert cache sizing.
- Reduce context size or model size.
- Close competing GPU applications.
- Adjust resident mode and pin guard settings if RAM allocation is unstable.

**Section sources**
- [TROUBLESHOOTING.md:80-120](file://docs/TROUBLESHOOTING.md#L80-L120)

### Windows Display Driver Resets
On Windows, display driver resets leading to blue screens or mid-answer crashes are attributed to the NVIDIA driver rather than Strata. Workarounds include trying a different driver branch or power limit, and avoiding problematic speculative decoding modes until a driver fix is available.

**Section sources**
- [TROUBLESHOOTING.md:100-140](file://docs/TROUBLESHOOTING.md#L100-L140)

## Conclusion
Strata’s NVIDIA backend prioritizes supported RTX 20–50 GPUs with a clean installation experience and ready-made engines. For older Pascal and Volta hardware, it provides an experimental CUDA 12 path with carefully documented kernel substitutions and tuning flags. Device enumeration and primary-device selection are controlled early, and multi-GPU layer splitting enables larger expert caches and faster prompt processing. Robust platform memory helpers manage resident RAM, pinned arenas, and OS-level read-ahead. When problems arise, the troubleshooting guide distinguishes driver issues, toolkit compatibility, VRAM pressure, and Windows display driver instability, providing actionable steps for recovery.

## Appendices

### Quick Reference: NVIDIA-Specific Settings

| Setting | Purpose | Typical Scope |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | Restricts visible CUDA devices | Process-wide before CUDA initialization |
| `STRATA_PRIMARY_DEVICE` | Selects the engine’s primary device | Before first CUDA context |
| `STRATA_CUDA=12` | Forces experimental CUDA 12 engine | Per model or startup |
| `STRATA_EXPERIMENTAL_SM60=1` | Allows Pascal/Volta to be considered usable | Startup |
| `STRATA_BF16_TC=1|0` | Controls FP16 tensor-core BF16 projection path | Startup or model config |
| `STRATA_PROMPT_ATTN_OLD=1` | Uses older attention kernel on Volta | Startup |
| `STRATA_ATTN_PRE75=0|1` | Controls pre-sm_80 attention kernel defaults | Startup |
| `STRATA_SELECT_SIMT=1|0` | Chooses warp vs tiled scorer on pre-sm_80 CUDA path | Startup |
| `STRATA_PIN_RESERVE_GIB=N` | Sets RAM reserve for page-locking guard | Startup |
| `STRATA_NO_ARENA_THP=1` | Skips transparent huge-page requests for the arena | Startup |

**Section sources**
- [OLDER_GPUS.md:120-176](file://docs/OLDER_GPUS.md#L120-L176)
- [TROUBLESHOOTING.md:60-160](file://docs/TROUBLESHOOTING.md#L60-L160)