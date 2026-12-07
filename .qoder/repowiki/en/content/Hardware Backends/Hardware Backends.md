# Hardware Backends

<cite>
**Referenced Files in This Document**   
- [CMakeLists.txt](file://CMakeLists.txt)
- [cmake/hip_backend.cmake](file://cmake/hip_backend.cmake)
- [include/strata/runtime/accelerator_plugin.hpp](file://include/strata/runtime/accelerator_plugin.hpp)
- [plugins/openvino_npu/router_plugin.cpp](file://plugins/openvino_npu/router_plugin.cpp)
- [sycl/CMakeLists.txt](file://sycl/CMakeLists.txt)
- [docs/AMD_HIP.md](file://docs/AMD_HIP.md)
- [docs/AMD_HIP_PERFORMANCE.md](file://docs/AMD_HIP_PERFORMANCE.md)
- [docs/INTEL.md](file://docs/INTEL.md)
- [docs/INTEL_ARC.md](file://docs/INTEL_ARC.md)
- [docs/MULTI_GPU.md](file://docs/MULTI_GPU.md)
- [docs/SECOND_GPU.md](file://docs/SECOND_GPU.md)
- [docs/NVIDIA_V100.md](file://docs/NVIDIA_V100.md)
- [docs/OLDER_GPUS.md](file://docs/OLDER_GPUS.md)
- [docs/TROUBLESHOOTING.md](file://docs/TROUBLESHOOTING.md)
- [docs/ACCELERATOR_PLUGINS.md](file://docs/ACCELERATOR_PLUGINS.md)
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
This document explains Strata’s multi-accelerator support across NVIDIA CUDA, AMD HIP, and the experimental Intel SYCL path, as well as the plugin-based accelerator extension mechanism. It covers platform requirements, build flags, runtime configuration, multi-GPU scaling strategies, compatibility matrices, and troubleshooting guidance. The goal is to help operators choose a backend, configure it for their hardware, and understand how requests are distributed across accelerators.

## Project Structure
Strata organizes accelerator-specific code under separate CMake targets:

- Top-level `CMakeLists.txt` selects one GPU backend at configure time: CUDA, HIP (including the gfx906 compat mode), or SYCL.
- HIP configuration lives in `cmake/hip_backend.cmake`.
- The SYCL port is a separate project under `sycl/`, with its own `CMakeLists.txt`.
- Accelerator plugins are defined by a stable ABI header and an example OpenVINO NPU implementation.
- Platform documentation is centralized under `docs/`, including per-backend setup, performance notes, multi-GPU strategy, and troubleshooting.

```mermaid
graph TB
    TopCMake["Top-level CMakeLists.txt"]
    HipCMake["cmake/hip_backend.cmake"]
    SyclCMake["sycl/CMakeLists.txt"]
    PluginABI["include/strata/runtime/accelerator_plugin.hpp"]
    OpenVINOPlug["plugins/openvino_npu/router_plugin.cpp"]
    Docs["docs/* backend guides"]

    TopCMake --> HipCMake
    TopCMake --> SyclCMake
    TopCMake --> Docs
    PluginABI --> OpenVINOPlug
```

**Diagram sources**
- [CMakeLists.txt:1-60](file://CMakeLists.txt#L1-L60)
- [cmake/hip_backend.cmake:1-40](file://cmake/hip_backend.cmake#L1-L40)
- [sycl/CMakeLists.txt:1-30](file://sycl/CMakeLists.txt#L1-L30)
- [include/strata/runtime/accelerator_plugin.hpp:1-25](file://include/strata/runtime/accelerator_plugin.hpp#L1-L25)
- [plugins/openvino_npu/router_plugin.cpp:1-25](file://plugins/openvino_npu/router_plugin.cpp#L1-L25)

**Section sources**
- [CMakeLists.txt:1-120](file://CMakeLists.txt#L1-L120)
- [cmake/hip_backend.cmake:1-40](file://cmake/hip_backend.cmake#L1-L40)
- [sycl/CMakeLists.txt:1-30](file://sycl/CMakeLists.txt#L1-L30)

## Core Components
- NVIDIA CUDA engine: default backend for supported RTX 20–50 series GPUs; experimental paths exist for older Pascal/Volta cards through a CUDA 12.x build.
- AMD HIP engine: same CUDA-shaped source compiled for AMD RDNA architectures using HIP/ROCm.
- Experimental Intel SYCL engine: a separate SYCL port of Strata’s own engine targeting Arc GPUs.
- Accelerator plugin ABI: a small, operation-scoped C ABI for offloading MoE router logits to specialized devices such as NPUs.
- Multi-GPU orchestration: layer-split pipeline parallelism on CUDA/HIP, helper/expert-tier caches, peer-device acceleration, and device selection.

**Section sources**
- [CMakeLists.txt:1-120](file://CMakeLists.txt#L1-L120)
- [cmake/hip_backend.cmake:1-40](file://cmake/hip_backend.cmake#L1-L40)
- [sycl/CMakeLists.txt:1-30](file://sycl/CMakeLists.txt#L1-L30)
- [include/strata/runtime/accelerator_plugin.hpp:1-75](file://include/strata/runtime/accelerator_plugin.hpp#L1-L75)
- [docs/MULTI_GPU.md:1-60](file://docs/MULTI_GPU.md#L1-L60)

## Architecture Overview
The runtime architecture has three main layers:

1. **Platform backends**: CUDA, HIP, SYCL. Each provides GPU memory, streams/events, and compute primitives.
2. **Engine core**: model loading, expert routing, KV cache management, prompt prefill, speculative decoding, and conversation state.
3. **Plugin seam**: optional accelerator plugin loaded at runtime for router logits.

```mermaid
graph TB
    subgraph "Backends"
        CUDA["CUDA Engine"]
        HIP["HIP Engine"]
        SYCL["SYCL Engine"]
    end

    Core["Strata Engine Core<br/>Experts, KV, Prefill, Speculation"]
    Plugins["Accelerator Plugin ABI<br/>Router Logits Offload"]

    CUDA --> Core
    HIP --> Core
    SYCL --> Core
    Plugins --> Core
```

**Diagram sources**
- [CMakeLists.txt:1-60](file://CMakeLists.txt#L1-L60)
- [cmake/hip_backend.cmake:1-40](file://cmake/hip_backend.cmake#L1-L40)
- [sycl/CMakeLists.txt:1-30](file://sycl/CMakeLists.txt#L1-L30)
- [include/strata/runtime/accelerator_plugin.hpp:1-75](file://include/strata/runtime/accelerator_plugin.hpp#L1-L75)

## Detailed Component Analysis

### NVIDIA CUDA Backend
- Supported family: RTX 20 / 30 / 40 / 50 series, starting at compute capability 7.5.
- Driver requirement: updated NVIDIA driver; setup stops when the driver is too old.
- Build flag: `-DSTRATA_ENABLE_CUDA=ON`; default ready-made engines use CUDA 13.x.
- Older GPUs:
  - Pascal sm_60 and Volta sm_70 run through an experimental CUDA 12.x engine.
  - V100/Titan V guidance is documented separately.
- Key optimization flags:
  - `STRATA_BF16_TC`: enable FP16 tensor-core path for BF16 projections below sm_80.
  - `STRATA_PROMPT_ATTN_OLD`: select the decode attention kernel for prompts.
  - `STRATA_ATTN_PRE75=0`: control pre-sm_75 attention behavior.
  - `STRATA_SELECT_SIMT=1`: switch to tiled FP32 QSA block scorer on pre-sm_80 CUDA.
  - `STRATA_SM70_TABLE=1`: opt-in table-driven kernels on sm_70.
  - `STRATA_EXP_MODE`, `STRATA_MMVQ_IL`, `STRATA_GR_FAST`: fine-tune decode kernels.
- Windows considerations: Smart App Control can block unsigned binaries; image encoder may be disabled if vision was not selected during setup.

```mermaid
flowchart TD
    Start["Start NVIDIA Setup"] --> CheckDriver["Check NVIDIA Driver Version"]
    CheckDriver -->|Too Old| UpdateDriver["Update Driver and Restart"]
    CheckDriver -->|OK| DetectGPU["Detect GPU Compute Capability"]
    DetectGPU -->|sm_75+| UseCUDA13["Use Ready-Made CUDA 13 Engine"]
    DetectGPU -->|sm_60/sm_70| UseCUDA12["Build/Use Experimental CUDA 12 Engine"]
    UseCUDA13 --> Flags["Apply Optimization Flags as Needed"]
    UseCUDA12 --> Flags
    Flags --> Run["Run Model"]
```

**Diagram sources**
- [docs/TROUBLESHOOTING.md:1-60](file://docs/TROUBLESHOOTING.md#L1-L60)
- [docs/OLDER_GPUS.md:1-60](file://docs/OLDER_GPUS.md#L1-L60)
- [docs/NVIDIA_V100.md:1-40](file://docs/NVIDIA_V100.md#L1-L40)

**Section sources**
- [docs/TROUBLESHOOTING.md:1-120](file://docs/TROUBLESHOOTING.md#L1-L120)
- [docs/OLDER_GPUS.md:1-120](file://docs/OLDER_GPUS.md#L1-L120)
- [docs/NVIDIA_V100.md:1-91](file://docs/NVIDIA_V100.md#L1-L91)
- [CMakeLists.txt:120-220](file://CMakeLists.txt#L120-L220)

### AMD HIP Backend
- Supported architectures: gfx1100 (RX 7900 XT/XTX), gfx1201 (RX 9070/R9700); community-validated gfx1101/gfx1200; unvalidated gfx1030 and others.
- ROCm installation:
  - Linux: uses amdgpu KFD topology; ROCm 7 from `/opt/rocm` or `.venv` wheels.
  - Windows: ready-made zip bundles ROCm libraries next to the executable; no system ROCm required.
- Build flags:
  - `-DSTRATA_ENABLE_HIP=ON`
  - `-DCMAKE_HIP_ARCHITECTURES=gfx1100;gfx1201`
  - `-DSTRATA_PREFILL_MMQ=ON` for MMQ prefill path.
  - `-DSTRATA_GFX1012_PORTABLE_DOT=ON` for RDNA1 portable dot.
- Runtime tuning:
  - `STRATA_HIPBLASLT_TUNING` points to architecture-and-version-matched hipBLASLt tables.
  - `STRATA_PREFILL_RING`, `STRATA_IO_THREADS`, `STRATA_PREFILL_MMQ`.
- Multi-GPU:
  - Layer split across multiple HIP cards via setup’s `--gpus`.
  - Requires matching ROCm environment for mixed families.
- Platform caveats:
  - Windows WDDM budgeting affects VRAM reporting.
  - Verify timeouts may require HIP environment variables.

```mermaid
sequenceDiagram
    participant User as "User"
    participant Setup as "setup.sh"
    participant ROCm as "ROCm Runtime"
    participant Engine as "HIP Engine"

    User->>Setup: "./setup.sh --backend hip"
    Setup->>ROCm: Locate hipcc, hipBLAS, hipBLASLt
    Setup->>Engine: Compile for CMAKE_HIP_ARCHITECTURES
    Engine->>ROCm: Initialize device and query capabilities
    Engine->>Engine: Load tuned hipBLASLt table when matched
    Engine-->>User: Ready for model execution
```

**Diagram sources**
- [docs/AMD_HIP.md:1-120](file://docs/AMD_HIP.md#L1-L120)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [docs/AMD_HIP_PERFORMANCE.md:1-60](file://docs/AMD_HIP_PERFORMANCE.md#L1-L60)

**Section sources**
- [docs/AMD_HIP.md:1-200](file://docs/AMD_HIP.md#L1-L200)
- [docs/AMD_HIP_PERFORMANCE.md:1-145](file://docs/AMD_HIP_PERFORMANCE.md#L1-L145)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [docs/TROUBLESHOOTING.md:120-233](file://docs/TROUBLESHOOTING.md#L120-L233)

### Experimental Intel SYCL Backend
- Scope: experimental SYCL port of Strata’s own engine; no ready-made release binary.
- Requirements:
  - Linux with Intel Arc drivers (`xe` or `i915`).
  - oneAPI DPC++ compiler and oneMKL, or Docker-based build.
  - Optional AOT compilation for B-series Arc.
- Build options:
  - `-DSTRATA_ENABLE_SYCL=ON`
  - `-DSTRATA_SYCL_AOT=bmg-g31` or `bmg-g21`
  - `-DSTRATA_SYCL_PARITY=OFF` to skip parity tests.
- Runtime flags:
  - `SYCL_CACHE_PERSISTENT=0` avoids persistent JIT cache issues.
  - `STRATA_VERIFY_DEVICE_PLAN=1`, `STRATA_VERIFY_NO_HOST=1`, `STRATA_STAGER_THREADS=12`.
  - Device selector: `ONEAPI_DEVICE_SELECTOR=level_zero:*`.
- Compatibility:
  - B-series Arc Pro B70/B60/B580/B570 supported with AOT.
  - A-series Alchemist runs with SPIR-V JIT.
  - No Windows native path yet; WSL2 detection is limited.

```mermaid
flowchart TD
    Start["Install Drivers and oneAPI"] --> Build["Build SYCL Engine"]
    Build -->|B-series| AOT["AOT Build with ocloc"]
    Build -->|A-series| JIT["SPIR-V JIT at First Start"]
    AOT --> Configure["Write Config with 'backend': 'sycl'"]
    JIT --> Configure
    Configure --> Run["Run Through setup.sh --backend sycl"]
```

**Diagram sources**
- [docs/INTEL_ARC.md:1-120](file://docs/INTEL_ARC.md#L1-L120)
- [docs/INTEL.md:1-120](file://docs/INTEL.md#L1-L120)
- [sycl/CMakeLists.txt:1-120](file://sycl/CMakeLists.txt#L1-L120)

**Section sources**
- [docs/INTEL_ARC.md:1-169](file://docs/INTEL_ARC.md#L1-L169)
- [docs/INTEL.md:1-200](file://docs/INTEL.md#L1-L200)
- [sycl/CMakeLists.txt:1-180](file://sycl/CMakeLists.txt#L1-L180)

### Multi-GPU Configuration and Scaling Strategies
- Layer-split pipeline parallelism:
  - Contiguous layer ranges assigned to each GPU; last card also owns output head and draft layer.
  - PCIe bandwidth probing and `--pcie-frac` override.
  - Auto placement chooses order and split points based on VRAM and profile fit.
- Expert caching:
  - Each card holds experts for its layers only.
  - Resident RAM mode reduces disk reads and improves decode stability.
- Helper/expert tiers:
  - Secondary GPU caches for routed experts.
  - Optional helper decode optimization reduces partial sums before returning results.
- Peer-device tier:
  - Dedicated adaptive expert cache on another device, using P2P or mapped host buffers.
  - Cannot be combined with layer-split or secondary expert caches.

```mermaid
sequenceDiagram
    participant Client as "Client"
    participant Server as "Server"
    participant GPU0 as "Primary GPU"
    participant GPU1 as "Secondary GPU"
    participant CPU as "CPU Pool"

    Client->>Server: Request
    Server->>GPU0: Prefill chunk
    GPU0->>GPU1: Stream experts for later stages
    GPU1-->>GPU0: Compute rows and return
    GPU0->>CPU: Fallback for missed experts
    GPU0-->>Client: Generate tokens
```

**Diagram sources**
- [docs/MULTI_GPU.md:1-140](file://docs/MULTI_GPU.md#L1-L140)
- [docs/SECOND_GPU.md:1-173](file://docs/SECOND_GPU.md#L1-L173)

**Section sources**
- [docs/MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)
- [docs/SECOND_GPU.md:1-173](file://docs/SECOND_GPU.md#L1-L173)

### Plugin-Based Accelerator Extension
- ABI version 1 defines a narrow interface for MoE router logits:
  - Create instance, create router with BF16 weights, execute synchronously to produce F32 logits.
  - Host resolves symbols via dynamic loader and validates ABI version.
- Reference probe compares plugin output against CPU reference.
- Example OpenVINO NPU plugin converts BF16 to F16, compiles a MatMul graph, and returns F32 logits.

```mermaid
classDiagram
    class AcceleratorPlugin {
        +abi() uint32
        +device_name() string
        +description() string
        +create_router(id, n_in, n_out, weights_bf16, options) Router
        +destroy() void
    }

    class AcceleratorRouter {
        +execute(n_tokens, input_bf16, logits_f32) void
        +destroy() void
    }

    class OpenVINOPlugin {
        +strata_plugin_create(options) void*
        +strata_plugin_destroy(instance) void
        +strata_plugin_create_router(...) void*
        +strata_plugin_execute_router(...) int32
        +strata_plugin_last_error() const char*
    }

    AcceleratorPlugin --> AcceleratorRouter : "creates"
    OpenVINOPlugin ..> AcceleratorPlugin : "implements ABI v1"
```

**Diagram sources**
- [include/strata/runtime/accelerator_plugin.hpp:1-75](file://include/strata/runtime/accelerator_plugin.hpp#L1-L75)
- [plugins/openvino_npu/router_plugin.cpp:1-167](file://plugins/openvino_npu/router_plugin.cpp#L1-L167)
- [docs/ACCELERATOR_PLUGINS.md:1-61](file://docs/ACCELERATOR_PLUGINS.md#L1-L61)

**Section sources**
- [include/strata/runtime/accelerator_plugin.hpp:1-75](file://include/strata/runtime/accelerator_plugin.hpp#L1-L75)
- [plugins/openvino_npu/router_plugin.cpp:1-167](file://plugins/openvino_npu/router_plugin.cpp#L1-L167)
- [docs/ACCELERATOR_PLUGINS.md:1-61](file://docs/ACCELERATOR_PLUGINS.md#L1-L61)

## Dependency Analysis
Backend selection and dependency resolution occur at CMake configure time:

- STRATA_ENABLE_SYCL: exclusive SYCL build.
- STRATA_ENABLE_CUDA vs STRATA_ENABLE_HIP: mutually exclusive except for gfx906 compat.
- HIP backend includes roc::hipblas, optionally roc::hipblaslt, and maps CUDA names to HIP.
- SYCL project depends on oneAPI toolchain or Docker image, and optionally ocloc for AOT.

```mermaid
graph LR
    CMake["Top-Level CMake"]
    CUDA["CUDA Toolkit<br/>cudart, cublas"]
    HIP["ROCm HIP<br/>hip::host, roc::hipblas, hipBLASLt?"]
    SYCL["oneAPI/DPC++<br/>spir64, ocloc?"]

    CMake -->|STRATA_ENABLE_CUDA| CUDA
    CMake -->|STRATA_ENABLE_HIP| HIP
    CMake -->|STRATA_ENABLE_SYCL| SYCL
```

**Diagram sources**
- [CMakeLists.txt:1-120](file://CMakeLists.txt#L1-L120)
- [cmake/hip_backend.cmake:40-128](file://cmake/hip_backend.cmake#L40-L128)
- [sycl/CMakeLists.txt:1-120](file://sycl/CMakeLists.txt#L1-L120)

**Section sources**
- [CMakeLists.txt:1-220](file://CMakeLists.txt#L1-L220)
- [cmake/hip_backend.cmake:40-128](file://cmake/hip_backend.cmake#L40-L128)
- [sycl/CMakeLists.txt:1-180](file://sycl/CMakeLists.txt#L1-L180)

## Performance Considerations
- NVIDIA:
  - Prefer RTX 20+ for supported builds; use CUDA 12.x engine for Pascal/Volta.
  - Optimize prompt throughput with BF16 tensor cores and attention switches where appropriate.
  - On multi-GPU splits, prefer the faster card later when it owns the head/draft stage.
- AMD:
  - Match hipBLASLt tuning tables to architecture and library version.
  - Enable MMQ and tune ring size and I/O threads for prompt-heavy workloads.
  - Be aware of WDDM VRAM reporting differences and TDR limits.
- Intel SYCL:
  - Avoid persistent JIT cache; ensure correct rounding flags.
  - Prefer AOT builds for B-series Arc to reduce first-start latency.
  - Keep sufficient VRAM headroom; allocations beyond VRAM can stall the machine.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
- NVIDIA:
  - Driver too old: update driver and restart.
  - Turing prompt top-k differences: set `STRATA_TOPK_STREAM=0`.
  - CUDA compiler miscompilation on specific versions: use a recommended nvcc version.
- AMD:
  - No KFD topology: check amdgpu driver loading.
  - Engine compiled for wrong architecture: rebuild for current card’s gfx target.
  - Windows crash in HIP DLL: fix HIP_PATH/TEMP/TMP and ensure bundled ROCm libraries are used.
  - TDR resets during long prompts: reduce chunk size, disable KV streaming temporarily, or adjust TdrDelay.
- Intel SYCL:
  - Persistent JIT cache crash: set `SYCL_CACHE_PERSISTENT=0`.
  - Missing render group: add user to docker/render groups and verify device listing.
  - No Windows path yet; WSL2 detection limitations apply.
- Multi-GPU:
  - Peer-device conflicts: cannot combine with layer-split or secondary expert caches.
  - Helper tier performance: verify PCI link speed and PCIe share settings.

**Section sources**
- [docs/TROUBLESHOOTING.md:1-233](file://docs/TROUBLESHOOTING.md#L1-L233)
- [docs/AMD_HIP.md:120-200](file://docs/AMD_HIP.md#L120-L200)
- [docs/INTEL_ARC.md:120-169](file://docs/INTEL_ARC.md#L120-L169)
- [docs/SECOND_GPU.md:100-173](file://docs/SECOND_GPU.md#L100-L173)

## Conclusion
Strata supports three accelerator paths: NVIDIA CUDA as the primary backend, AMD HIP as a robust alternative for Radeon cards, and an experimental Intel SYCL port for Arc GPUs. Operators should select the backend that matches their hardware, apply the documented optimization flags, and use layer-split or expert-tier strategies for multi-GPU scaling. The plugin ABI offers a focused extension point for specialized accelerators like NPUs. For best results, follow platform-specific setup steps, validate tuning tables and driver versions, and consult the troubleshooting sections when encountering runtime issues.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Compatibility Matrix Summary
- NVIDIA:
  - Supported: RTX 20/30/40/50 series (compute capability ≥ 7.5).
  - Experimental: Pascal sm_60, Volta sm_70 via CUDA 12.x engine.
- AMD:
  - Validated: gfx1100, gfx1201.
  - Community-validated: gfx1101, gfx1200.
  - Unvalidated: gfx1010, gfx1011, gfx1012, gfx1102, gfx1103, gfx1030, gfx1031, gfx1034, gfx1150, gfx1151.
- Intel SYCL:
  - Experimental; B-series AOT preferred; A-series JIT supported; no native Windows path.

**Section sources**
- [docs/OLDER_GPUS.md:1-120](file://docs/OLDER_GPUS.md#L1-L120)
- [cmake/hip_backend.cmake:1-40](file://cmake/hip_backend.cmake#L1-L40)
- [docs/INTEL_ARC.md:1-80](file://docs/INTEL_ARC.md#L1-L80)