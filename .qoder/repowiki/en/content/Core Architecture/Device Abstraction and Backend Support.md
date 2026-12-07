# Device Abstraction and Backend Support

<cite>
**Referenced Files in This Document**
- [CMakeLists.txt](file://CMakeLists.txt)
- [cmake/hip_backend.cmake](file://cmake/hip_backend.cmake)
- [include/strata/core/device.hpp](file://include/strata/core/device.hpp)
- [src/core/device.cu](file://src/core/device.cu)
- [include/strata/platform/memory.hpp](file://include/strata/platform/memory.hpp)
- [src/platform/memory.cpp](file://src/platform/memory.cpp)
- [include/strata/platform/hip_compat/strata_hip.h](file://include/strata/platform/hip_compat/strata_hip.h)
- [include/strata/core/pinned.hpp](file://include/strata/core/pinned.hpp)
- [src/core/pinned.cu](file://src/core/pinned.cu)
- [include/strata/runtime/accelerator_plugin.hpp](file://include/strata/runtime/accelerator_plugin.hpp)
- [plugins/openvino_npu/router_plugin.cpp](file://plugins/openvino_npu/router_plugin.cpp)
- [docs/AMD_HIP.md](file://docs/AMD_HIP.md)
- [docs/INTEL.md](file://docs/INTEL.md)
- [docs/architecture.md](file://docs/architecture.md)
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

Strata’s device abstraction layer is the boundary between model execution code and three accelerator backends:

- **NVIDIA CUDA**: the primary production backend, targeting modern NVIDIA compute capabilities.
- **AMD HIP**: a wave32 RDNA-focused backend for supported AMD GPUs.
- **Experimental Intel SYCL**: a separate engine port for Intel Arc devices.

The design does not introduce a new generic tensor graph backend seam. Instead, it provides:

1. A unified device enumeration and capability interface.
2. A CUDA-shaped runtime that maps to HIP where needed.
3. Host memory pinning and residency management.
4. An arena-based VRAM allocator.
5. Stream and graph-based kernel dispatch.
6. A plugin ABI for accelerator extensions such as an OpenVINO NPU router.

At startup, Strata selects one backend at configure time, enumerates visible devices, validates that the running hardware matches what was compiled for, and then allocates per-session device arenas and host arenas before launching kernels.

**Section sources**
- [CMakeLists.txt:1-220](file://CMakeLists.txt#L1-L220)
- [docs/architecture.md:1-135](file://docs/architecture.md#L1-L135)

## Project Structure

The device abstraction spans several directories:

| Area | Responsibility | Key files |
|---|---|---|
| Core device API | Device count, device info, arena, primary device selection | `include/strata/core/device.hpp`, `src/core/device.cu` |
| Platform memory | Resident locking, GPU shared-memory budget, physical RAM, read-ahead helpers | `include/strata/platform/memory.hpp`, `src/platform/memory.cpp` |
| HIP compatibility | CUDA-to-HIP name mapping, warp semantics, mapped-host coherence | `include/strata/platform/hip_compat/strata_hip.h` |
| Expert host arena | Pinned host memory, large pages, file-backed sharing, parallel expert loading | `include/strata/core/pinned.hpp`, `src/core/pinned.cu` |
| Plugin ABI | Stable C ABI for accelerator plugins | `include/strata/runtime/accelerator_plugin.hpp` |
| Example plugin | OpenVINO NPU router implementation | `plugins/openvino_npu/router_plugin.cpp` |
| Build configuration | Backend selection, architecture validation, HIP/CUDA/SYCL options | `CMakeLists.txt`, `cmake/hip_backend.cmake` |
| Backend documentation | AMD HIP and Intel SYCL setup, limits, and behavior notes | `docs/AMD_HIP.md`, `docs/INTEL.md` |

```mermaid
graph TB
    Core["Core Engine"] --> DeviceAPI["Device API<br/>device.hpp / device.cu"]
    Core --> MemoryAPI["Platform Memory API<br/>memory.hpp / memory.cpp"]
    Core --> PinnedArena["Pinned Expert Arena<br/>pinned.hpp / pinned.cu"]
    Core --> Plugins["Accelerator Plugins<br/>accelerator_plugin.hpp"]
    DeviceAPI --> CUDA["CUDA Runtime"]
    DeviceAPI --> HIP["HIP Runtime"]
    HIP --> HIPCompat["HIP Compatibility Layer<br/>strata_hip.h"]
    Plugins --> OpenVINO["OpenVINO NPU Router Plugin"]
```

**Diagram sources**
- [include/strata/core/device.hpp:1-103](file://include/strata/core/device.hpp#L1-L103)
- [src/core/device.cu:1-200](file://src/core/device.cu#L1-L200)
- [include/strata/platform/memory.hpp:1-80](file://include/strata/platform/memory.hpp#L1-L80)
- [src/platform/memory.cpp:1-200](file://src/platform/memory.cpp#L1-L200)
- [include/strata/platform/hip_compat/strata_hip.h:1-200](file://include/strata/platform/hip_compat/strata_hip.h#L1-L200)
- [include/strata/core/pinned.hpp:1-195](file://include/strata/core/pinned.hpp#L1-L195)
- [include/strata/runtime/accelerator_plugin.hpp:1-75](file://include/strata/runtime/accelerator_plugin.hpp#L1-L75)

**Section sources**
- [CMakeLists.txt:1-220](file://CMakeLists.txt#L1-L220)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)

## Core Components

### Device Enumeration and Capability Interface

The core device interface exposes:

- `device_count`: number of visible devices.
- `device_summary`: human-readable summary without strict architecture checks.
- `device_info`: full device information, including driver/runtime version and multi-processor count.
- `gpu_arch_problem`: backend-specific reason why a device cannot run this binary.
- `compiled_gpu_archs`: list of architectures the binary was built for.
- `set_primary_device` / `primary_device`: explicit primary device selection.
- `device_code_error`: check whether the current device has matching device code.

On CUDA builds, `DeviceInfo` carries compute capability. On HIP builds, it carries the base GCN architecture name (for example `gfx1201`).

```mermaid
classDiagram
    class DeviceInfo {
        +int ordinal
        +string name
        +int cc_major
        +int cc_minor
        +uint64_t total_bytes
        +uint64_t free_bytes
        +int driver_version
        +int runtime_version
        +int multi_processor_count
        +string arch
    }

    class DeviceArena {
        -void* base_
        -uint64_t capacity_
        -uint64_t used_
        -int ordinal_
        -bool poison_
        +alloc(bytes, align) void*
        +capacity() uint64_t
        +used() uint64_t
        +peak() uint64_t
        +ordinal() int
        +base() void*
    }

    DeviceArena --> DeviceInfo : "uses ordinal"
```

**Diagram sources**
- [include/strata/core/device.hpp:1-103](file://include/strata/core/device.hpp#L1-L103)

Key behaviors:

- The CUDA side wraps runtime calls and throws `CudaError`.
- HIP builds validate that the card’s base architecture is in the compiled architecture list and that the warp size is 32.
- `device_summary` formats either “compute capability X.Y” or “arch gfxXXXX”.
- Windows HIP adds special handling for `hipMemGetInfo`, DXGI video-memory budgets, and initial ROCm initialization errors.

**Section sources**
- [include/strata/core/device.hpp:1-103](file://include/strata/core/device.hpp#L1-L103)
- [src/core/device.cu:1-200](file://src/core/device.cu#L1-L200)

### VRAM Arena Allocator

`DeviceArena` implements a single-device, bump-style allocator backed by one `cudaMalloc` per region. It does not support arbitrary frees because the engine’s memory plan is fixed at startup: regions and sizes are known before allocations begin.

Important properties:

- Allocations are aligned to at least 256 bytes by default.
- Peak usage equals used usage because there are no frees.
- Debug builds can poison newly allocated device memory with a NaN-like pattern so uninitialized reads produce detectable values rather than plausible results.
- The arena records its device ordinal, base pointer, capacity, and current offset.

This design favors predictability over flexibility. The trade-off is documented in the header: VRAM budgeting is the binding constraint, and discovering an overcommit later in inference is worse than rejecting the plan early.

**Section sources**
- [include/strata/core/device.hpp:1-103](file://include/strata/core/device.hpp#L1-L103)

### Host Memory and Resident Pinning

Host-side memory management lives under `strata::platform`. Its responsibilities include:

- Locking ranges into physical memory (`lock_resident`, `unlock_resident`).
- Locking multiple disjoint regions while raising the process working-set minimum once (`lock_resident_ranges`).
- Querying GPU shared-memory budget on Windows through DXGI.
- Reading total physical RAM.
- Advising the OS about upcoming file reads when supported.
- Sampling Linux `/proc/self/io` for read volume and major faults.

On Windows:

- Large resident regions use `VirtualLock` after raising the process working-set minimum.
- GPU shared-memory budget is queried via `IDXGIAdapter3::QueryVideoMemoryInfo`.
- Read-ahead helpers are no-ops.

On POSIX systems:

- Resident locking uses `mlock` / `munlock`.
- Total physical memory comes from `sysconf(_SC_PHYS_PAGES)` and page size.
- Read-ahead helpers are available when enabled.

```mermaid
flowchart TD
    Start(["Resident Lock Request"]) --> CheckRange["Validate pointer and byte count"]
    CheckRange --> Platform{"Windows?"}
    Platform -->|Yes| RaiseWS["Raise process working-set minimum"]
    Platform -->|No| Mlock["Call mlock"]
    RaiseWS --> VirtualLock["VirtualLock in chunks"]
    VirtualLock --> ResultOK{"All regions locked?"}
    Mlock --> ResultOK
    ResultOK -->|Yes| Success["Return success with locked bytes"]
    ResultOK -->|No| Partial["Return partial success and error note"]
```

**Diagram sources**
- [include/strata/platform/memory.hpp:1-80](file://include/strata/platform/memory.hpp#L1-L80)
- [src/platform/memory.cpp:1-200](file://src/platform/memory.cpp#L1-L200)

**Section sources**
- [include/strata/platform/memory.hpp:1-80](file://include/strata/platform/memory.hpp#L1-L80)
- [src/platform/memory.cpp:1-200](file://src/platform/memory.cpp#L1-L200)

### Expert Host Arena and Streaming

The expert weight arena is central to Strata’s correctness and performance contract. Experts are too large to fit entirely in VRAM on many target machines, so they live in host memory and are streamed to the device.

`PinnedArena` supports:

- Large-page allocation on Windows (`MEM_LARGE_PAGES`) and Linux (`MAP_HUGETLB`).
- Normal-page fallback when large pages are unavailable.
- Deferred slice registration.
- Registration-by-need, where only selected ranges are registered for DMA while the rest is kept resident through the platform lock.
- Optional shared-file backing on Linux.
- Per-layer bounds and stride metadata for padded layouts.

It also provides:

- Parallel expert loading with per-thread handles.
- FNV-1a checksums per layer.
- Direct unbuffered read paths on Windows when conditions allow.
- Bandwidth measurement utilities for small per-expert transfers.

```mermaid
flowchart TD
    Begin(["Create PinnedArena"]) --> Reserve["Reserve host memory"]
    Reserve --> PageType{"Large pages available?"}
    PageType -->|Yes| LargePages["Use large pages"]
    PageType -->|No| NormalPages["Use normal pages"]
    LargePages --> Register["Register slices with CUDA"]
    NormalPages --> Register
    Register --> ByNeed{"Pin by need?"}
    ByNeed -->|Yes| RangeReg["Register hot ranges"]
    RangeReg --> ResidentLock["Lock remaining holes resident"]
    ByNeed -->|No| FullReg["Register full or prefix slice"]
    FullReg --> End(["Arena ready"])
    ResidentLock --> End
```

**Diagram sources**
- [include/strata/core/pinned.hpp:1-195](file://include/strata/core/pinned.hpp#L1-L195)
- [src/core/pinned.cu:1-150](file://src/core/pinned.cu#L1-L150)

**Section sources**
- [include/strata/core/pinned.hpp:1-195](file://include/strata/core/pinned.hpp#L1-L195)
- [src/core/pinned.cu:1-150](file://src/core/pinned.cu#L1-L150)

### Accelerator Plugin ABI

The accelerator plugin system is a stable C ABI for opt-in accelerator extensions. Version 1 focuses on the MoE router projection:

- The plugin copies BF16 router weights during creation.
- Execution accepts BF16 activation rows.
- It returns F32 logits synchronously.
- Top-k selection remains in Strata.
- The host resolves symbols dynamically and rejects missing operations.
- Default CUDA/CPU routing paths remain unless a plugin is explicitly loaded.

```mermaid
classDiagram
    class AcceleratorPluginApi {
        +void* library
        +abi() uint32_t
        +device_name() const char*
        +description() const char*
        +create(options) void*
        +destroy(instance) void
        +create_router(instance, id, n_in, n_out, weights_bf16, options) void*
        +destroy_router(router) void
        +execute_router(router, n_tokens, input_bf16, logits_f32) int32_t
        +last_error() const char*
    }

    class AcceleratorPlugin {
        -AcceleratorPluginApi api_
        -void* instance_
        -string device_
        -string description_
        +load(path, options) unique_ptr
        +abi() uint32_t
        +device_name() string
        +description() string
        +create_router(id, n_in, n_out, weights_bf16, options) AcceleratorRouter
    }

    class AcceleratorRouter {
        -const AcceleratorPluginApi* api_
        -void* router_
        +execute(n_tokens, input_bf16, logits_f32) void
    }

    AcceleratorPlugin --> AcceleratorPluginApi : "loads"
    AcceleratorPlugin --> AcceleratorRouter : "creates"
```

**Diagram sources**
- [include/strata/runtime/accelerator_plugin.hpp:1-75](file://include/strata/runtime/accelerator_plugin.hpp#L1-L75)

The OpenVINO NPU plugin demonstrates how a plugin conforms to the ABI:

- It reports ABI version 1.
- It converts BF16 inputs and weights to F16 for the NPU.
- It compiles a MatMul graph returning F32 logits.
- It currently restricts execution to one token per call due to dynamic upper-bound limitations.

**Section sources**
- [include/strata/runtime/accelerator_plugin.hpp:1-75](file://include/strata/runtime/accelerator_plugin.hpp#L1-L75)
- [plugins/openvino_npu/router_plugin.cpp:1-167](file://plugins/openvino_npu/router_plugin.cpp#L1-L167)

## Architecture Overview

The backend selection logic is primarily compile-time, with runtime capability checks.

```mermaid
flowchart TD
    Configure["CMake configure"] --> SYCLCheck{"STRATA_ENABLE_SYCL?"}
    SYCLCheck -->|Yes| SYCLBuild["Build sycl/ separately"]
    SYCLCheck -->|No| HIPCheck{"STRATA_ENABLE_HIP?"}
    HIPCheck -->|Yes| HIPConfig["Include hip_backend.cmake"]
    HIPCheck -->|No| CUDACheck{"STRATA_ENABLE_CUDA?"}
    CUDACheck -->|Yes| CUDAConfig["Enable CUDA targets"]
    CUDACheck -->|No| CPUOnly["CPU-only build"]
    HIPConfig --> ValidateArch["Validate CMAKE_HIP_ARCHITECTURES"]
    CUDAConfig --> ValidateCC["Validate CUDA compute capability"]
    SYCLBuild --> RuntimeStart["Runtime start"]
    ValidateArch --> RuntimeStart
    ValidateCC --> RuntimeStart
    CPUOnly --> RuntimeStart
    RuntimeStart --> Enumerate["Enumerate devices"]
    Enumerate --> ValidateCard{"Card matches compiled backend?"}
    ValidateCard -->|Yes| Initialize["Initialize device arenas and streams"]
    ValidateCard -->|No| Abort["Abort with architecture mismatch"]
```

**Diagram sources**
- [CMakeLists.txt:1-220](file://CMakeLists.txt#L1-L220)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [src/core/device.cu:1-200](file://src/core/device.cu#L1-L200)

### Backend Selection Rules

| Backend | Configuration | Notes |
|---|---|---|
| CUDA | `STRATA_ENABLE_CUDA=ON` | Primary backend; requires NVIDIA toolkit and GPU support. |
| HIP | `STRATA_ENABLE_HIP=ON` | Wave32 RDNA backend; validated for `gfx1100` and `gfx1201`, community-reported for `gfx1101` and `gfx1200`. |
| gfx906 compat | `STRATA_HIP_GFX906=ON` | Builds CUDA sources through HIP for wave64 AMD hardware; mutually exclusive with standard HIP. |
| SYCL | `STRATA_ENABLE_SYCL=ON` | Experimental Intel Arc port; must be the only GPU backend enabled. |

Mutual exclusions are enforced at configure time:

- SYCL conflicts with both CUDA and HIP.
- Standard HIP and gfx906 compat conflict.
- CUDA and HIP cannot both be enabled except through the gfx906 compat path.

**Section sources**
- [CMakeLists.txt:1-220](file://CMakeLists.txt#L1-L220)

### Compilation Flags and Backend Configuration

#### HIP Build

`cmake/hip_backend.cmake` performs:

- Normalization of `CMAKE_HIP_ARCHITECTURES`.
- Validation against known families.
- Construction of `STRATA_HIP_ARCHS`, passed to the runtime as a comma-separated list.
- Discovery of `hip::host`, `roc::hipblas`, and optional `hipBLASLt`.
- Position-independent code requirements.
- Force-inclusion of the HIP compatibility header into every host and device translation unit.
- Renaming `.cu` sources to HIP language when building for HIP.

#### CUDA Build

The top-level `CMakeLists.txt`:

- Requires compute capability 7.5 or newer by default.
- Supports experimental Pascal/Volta builds through `STRATA_EXPERIMENTAL_SM60`.
- Validates `CMAKE_CUDA_ARCHITECTURES`.
- Enables CUDA language and links `CUDA::cudart` and `CUDA::cublas`.

#### SYCL Build

When `STRATA_ENABLE_SYCL` is set, the root CMake script includes the `sycl/` subdirectory and stops configuring the main tree. The SYCL port mirrors the source layout but keeps Intel-specific changes in `sycl/`.

**Section sources**
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [CMakeLists.txt:1-220](file://CMakeLists.txt#L1-L220)
- [docs/INTEL.md:1-200](file://docs/INTEL.md#L1-L200)

## Detailed Component Analysis

### NVIDIA CUDA Backend

The CUDA backend is the primary implementation. Device queries go through the CUDA runtime, and the engine captures and replays graphs across layers and stages.

Key characteristics:

- Targets sm_120 directly, with portable fallbacks for other supported NVIDIA architectures.
- Uses `cudaGraphCapture`, `cudaGraphInstantiate`, and `cudaGraphLaunch` for reduced launch overhead.
- Uses events for stage timing and doorbell-style synchronization.
- Uses mapped pinned host memory for cross-thread/kernel handoff.
- Enforces a minimum compute capability at configure time.

The session loop avoids synchronous waits inside the token loop where possible, using event queries and stream ordering instead. When necessary, it falls back to `cudaStreamSynchronize` and records errors with layer context.

```mermaid
sequenceDiagram
    participant Caller as "Caller"
    participant Session as "Session Graph Capture"
    participant Stream as "CUDA Stream"
    participant Device as "GPU Kernels"

    Caller->>Session: Create capture stream
    Session->>Stream: Begin capture
    Stream->>Device: Launch pre-A kernels
    Stream->>Device: Launch pre-B kernels
    Stream->>Device: Launch post kernels
    Session->>Stream: End capture
    Session->>Session: Instantiate graph
    Session-->>Caller: Executable graph
```

**Diagram sources**
- [src/core/pinned.cu:209-270](file://src/core/pinned.cu#L209-L270)
- [src/core/pinned.cu:690-800](file://src/core/pinned.cu#L690-L800)

**Section sources**
- [CMakeLists.txt:120-220](file://CMakeLists.txt#L120-L220)
- [src/core/pinned.cu:200-800](file://src/core/pinned.cu#L200-L800)

### AMD HIP Backend

The HIP backend reuses most of the same engine code but runs on AMD hardware through HIP and rocBLAS/hipBLAS.

Important details:

- The CUDA runtime names are mapped to HIP names through `strata_hip.h`.
- Warp semantics are normalized to logical 32-lane warps even on wave64 hardware.
- Mapped host allocations are made coherent because coarse-grained host memory may not propagate visibility correctly.
- Device code is compiled for specific `gfxNNNN` architectures.
- At runtime, the engine compares the card’s `gcnArchName` against the compiled architecture list and enforces wave32.

The HIP compatibility layer also fixes subtle differences:

- Shared-memory opt-in attribute reporting on older AMD hardware.
- Graph instantiation variants for different HIP versions.
- A `cudaInitDevice`-style helper that sets device flags without changing the current device permanently.
- Correct casting of template kernel function pointers for `cudaFuncSetAttribute`.

```mermaid
graph TB
    Engine["CUDA-shaped Engine Code"] --> Shim["HIP Compatibility Shims<br/>strata_hip.h"]
    Shim --> HIPRuntime["HIP Runtime"]
    Shim --> HIPBLAS["hipBLAS / rocBLAS"]
    Shim --> DXGIBudget["Windows DXGI Budget Fix<br/>device.cu"]
```

**Diagram sources**
- [include/strata/platform/hip_compat/strata_hip.h:1-200](file://include/strata/platform/hip_compat/strata_hip.h#L1-L200)
- [src/core/device.cu:1-200](file://src/core/device.cu#L1-L200)

**Section sources**
- [include/strata/platform/hip_compat/strata_hip.h:1-200](file://include/strata/platform/hip_compat/strata_hip.h#L1-L200)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [docs/AMD_HIP.md:1-200](file://docs/AMD_HIP.md#L1-L200)

### Experimental Intel SYCL Backend

The SYCL backend is not layered on top of the CUDA/HIP backend. It is a separate build that ports the entire engine to SYCL and runs behind the same Strata server interfaces.

Key points:

- Everything Intel-specific lives in `sycl/`.
- No upstream files are edited.
- The port preserves the same server API surfaces.
- Build and run paths are documented separately.
- The SYCL build is marked experimental.

The SYCL port includes its own device implementation and adapter files alongside the mirrored source tree.

**Section sources**
- [CMakeLists.txt:1-25](file://CMakeLists.txt#L1-L25)
- [docs/INTEL.md:1-200](file://docs/INTEL.md#L1-L200)

### Kernel Dispatch and Stream Handling

Kernel dispatch relies on captured CUDA graphs and stream ordering rather than per-call kernel launches for hot paths.

Dispatch patterns include:

- Per-layer graphs for mixer, FFN front, router, and post stages.
- Pre-capture and post-capture stages ordered by stream.
- Event pairs around each launch for timing.
- Reuse of device buffers to avoid per-token allocations.
- Doorbell-style probes through mapped pinned memory for asynchronous completion.

The design intentionally avoids `cudaStreamSynchronize` in tight loops. Instead, it uses `cudaEventQuery` and event timestamps. When correctness or profiling requires it, it falls back to synchronization and records the exact stage that failed.

```mermaid
flowchart TD
    Start(["Layer Loop"]) --> CopyMisses["Copy missed expert outputs to staging buffer"]
    CopyMisses --> LaunchPreA["Launch pre-A graph"]
    LaunchPreA --> LaunchPreB["Launch pre-B graph"]
    LaunchPreB --> Probe["Record probe event"]
    Probe --> WaitDone{"Graph finished?"}
    WaitDone -->|No| Spin["Poll event query"]
    Spin --> WaitDone
    WaitDone -->|Yes| LaunchPost["Launch post graph"]
    LaunchPost --> NextLayer{"More layers?"}
    NextLayer -->|Yes| Start
    NextLayer -->|No| FinalSync["Final stream synchronization"]
```

**Diagram sources**
- [src/core/pinned.cu:690-800](file://src/core/pinned.cu#L690-L800)
- [src/core/pinned.cu:330-420](file://src/core/pinned.cu#L330-L420)

**Section sources**
- [src/core/pinned.cu:200-800](file://src/core/pinned.cu#L200-L800)

### Cross-Architecture Correctness

Correctness is maintained through several mechanisms:

1. **Compile-time backend selection**: Only one backend is active per build.
2. **Runtime architecture validation**: HIP binaries refuse cards whose architecture is not compiled for.
3. **Warp normalization**: The HIP shim forces logical 32-lane warp semantics.
4. **Explicit error wrapping**: CUDA errors become typed exceptions with codes.
5. **Checksummed expert loading**: Per-layer FNV-1a hashes detect short or corrupt reads.
6. **Poisoned device memory**: Debug allocations make uninitialized reads more detectable.
7. **Backend-neutral plugin ABI**: Extensions expose a stable interface independent of the host backend.

For quantization and routing, the plugin ABI keeps Strata responsible for top-k selection and default CUDA/CPU paths, reducing risk when adding accelerators that do not implement the full model graph.

**Section sources**
- [include/strata/core/device.hpp:1-103](file://include/strata/core/device.hpp#L1-L103)
- [src/core/device.cu:1-200](file://src/core/device.cu#L1-L200)
- [include/strata/platform/hip_compat/strata_hip.h:1-200](file://include/strata/platform/hip_compat/strata_hip.h#L1-L200)
- [include/strata/runtime/accelerator_plugin.hpp:1-75](file://include/strata/runtime/accelerator_plugin.hpp#L1-L75)

## Dependency Analysis

```mermaid
graph LR
    RootCMake["CMakeLists.txt"] --> HIPConfig["cmake/hip_backend.cmake"]
    RootCMake --> CoreHeaders["include/strata/core/*"]
    RootCMake --> PlatformHeaders["include/strata/platform/*"]
    RootCMake --> PluginABI["include/strata/runtime/*"]
    CoreHeaders --> DeviceH["device.hpp"]
    CoreHeaders --> PinnedH["pinned.hpp"]
    PlatformHeaders --> MemoryH["memory.hpp"]
    HIPConfig --> HIPCompat["hip_compat/strata_hip.h"]
    PluginABI --> OpenVINO["plugins/openvino_npu/router_plugin.cpp"]
    DeviceH --> DeviceCU["src/core/device.cu"]
    PinnedH --> PinnedCU["src/core/pinned.cu"]
    MemoryH --> MemoryCPP["src/platform/memory.cpp"]
```

**Diagram sources**
- [CMakeLists.txt:1-220](file://CMakeLists.txt#L1-L220)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [include/strata/core/device.hpp:1-103](file://include/strata/core/device.hpp#L1-L103)
- [include/strata/core/pinned.hpp:1-195](file://include/strata/core/pinned.hpp#L1-L195)
- [include/strata/platform/memory.hpp:1-80](file://include/strata/platform/memory.hpp#L1-L80)
- [include/strata/platform/hip_compat/strata_hip.h:1-200](file://include/strata/platform/hip_compat/strata_hip.h#L1-L200)
- [include/strata/runtime/accelerator_plugin.hpp:1-75](file://include/strata/runtime/accelerator_plugin.hpp#L1-L75)
- [plugins/openvino_npu/router_plugin.cpp:1-167](file://plugins/openvino_npu/router_plugin.cpp#L1-L167)

### Coupling and Cohesion

- The core device API is low-level and reused by higher-level session and expert machinery.
- The platform memory layer is OS-specific but presents a simple host-side contract.
- The HIP compatibility layer is tightly coupled to the assumption that engine code uses CUDA runtime names.
- The plugin ABI is deliberately narrow: it isolates accelerator-specific code from the core graph.
- SYCL is isolated in its own subtree and does not share headers with CUDA/HIP.

### External Dependencies

| Dependency | Used By | Purpose |
|---|---|---|
| CUDA runtime and BLAS | CUDA backend | Device allocation, streams, graphs, BLAS calls |
| HIP runtime and hipBLAS/rocBLAS | HIP backend | Same role as CUDA on AMD hardware |
| hipBLASLt | HIP backend (optional) | Tuned dense prefill dispatch when available |
| DXGI | Windows memory and device code | Video-memory budget and adapter queries |
| OpenVINO | NPU plugin | Compiled NPU router inference |
| OneAPI / Level Zero | SYCL backend | Intel Arc device execution |

**Section sources**
- [cmake/hip_backend.cmake:80-128](file://cmake/hip_backend.cmake#L80-L128)
- [src/platform/memory.cpp:1-200](file://src/platform/memory.cpp#L1-L200)
- [plugins/openvino_npu/router_plugin.cpp:1-167](file://plugins/openvino_npu/router_plugin.cpp#L1-L167)

## Performance Considerations

### VRAM Budgeting

VRAM is treated as the primary bottleneck. The engine plans regions before allocating them and prints startup diagnostics against device memory information. Overcommitting at token 4000 is considered worse than failing early.

Recommendations:

- Leave reserved VRAM headroom for the desktop or other GPU consumers.
- Use the device query tools before loading large models.
- Monitor peak arena usage rather than assuming free memory alone guarantees success.

### Host Memory Backing

Expert loading performance depends strongly on host memory backing:

- Large pages reduce TLB pressure for very large arenas.
- Normal pages are correct but slower.
- Registered slices enable DMA from pinned memory.
- Unregistered regions are kept resident through platform locks.
- On Windows, large pages require privileges; normal pages are the common desktop case.

### Small Transfer Bandwidth

The pinned arena documentation treats per-expert transfer bandwidth as critical because the architecture assumes many small expert misses. If small copies run significantly slower than large ones, the expected miss-bandwidth calculation becomes invalid. The provided bandwidth utilities measure this effect.

### Stream and Graph Overhead

Captured graphs reduce driver overhead, but their correctness depends on:

- Stable stream ordering.
- Proper event recording.
- Avoiding synchronous calls inside captured regions.
- Using mapped pinned buffers for cross-stage handoff.

**Section sources**
- [include/strata/core/device.hpp:1-103](file://include/strata/core/device.hpp#L1-L103)
- [include/strata/core/pinned.hpp:1-195](file://include/strata/core/pinned.hpp#L1-L195)
- [src/core/pinned.cu:200-800](file://src/core/pinned.cu#L200-L800)

## Troubleshooting Guide

### Backend Selection Failures

| Symptom | Likely Cause | Resolution |
|---|---|---|
| Configure refuses SYCL with CUDA or HIP enabled | SYCL is mutually exclusive | Disable CUDA and HIP before enabling SYCL. |
| Configure refuses CUDA and HIP together | Backends are mutually exclusive except gfx906 compat | Enable only one backend. |
| HIP build fails with unknown architecture | Unsupported `CMAKE_HIP_ARCHITECTURES` | Use `gfx1100`, `gfx1101`, `gfx1200`, `gfx1201`, or a documented unvalidated family. |
| CUDA build refuses old architecture | Compute capability below required floor | Use a supported NVIDIA architecture or the experimental SM60 path where applicable. |

**Section sources**
- [CMakeLists.txt:1-220](file://CMakeLists.txt#L1-L220)
- [cmake/hip_backend.cmake:1-80](file://cmake/hip_backend.cmake#L1-L80)

### Device Not Found or Wrong Device

- Use `device_count()` and `device_summary()` to enumerate devices.
- On HIP, prefer `HIP_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES`.
- On Windows HIP, device enumeration order differs from some expectations; integrated GPUs may not be device 0.
- The engine can override the primary device through `set_primary_device`.

**Section sources**
- [include/strata/core/device.hpp:1-103](file://include/strata/core/device.hpp#L1-L103)
- [src/core/device.cu:1-200](file://src/core/device.cu#L1-L200)
- [docs/AMD_HIP.md:1-200](file://docs/AMD_HIP.md#L1-L200)

### Invalid Device Function or Wrong Architecture

On HIP, a binary carried to another card should fail at startup with a clear message rather than producing an “invalid device function” during kernel launch.

Checklist:

- Confirm the card’s base architecture matches `compiled_gpu_archs()`.
- Ensure the binary was built for the target `gfxNNNN`.
- Verify the device runs wave32.
- On AMD, confirm ROCm drivers and libraries match the installed SDK.

**Section sources**
- [src/core/device.cu:1-200](file://src/core/device.cu#L1-L200)
- [cmake/hip_backend.cmake:1-80](file://cmake/hip_backend.cmake#L1-L80)
- [docs/AMD_HIP.md:1-200](file://docs/AMD_HIP.md#L1-L200)

### Windows HIP Memory Issues

Common Windows HIP issues include:

- Stale `hipErrorInvalidValue` after some GEMMs.
- `hipMemGetInfo` reporting less accurate free memory than expected.
- WDDM moving GPU memory out of VRAM when budgets are exceeded.
- Mapped host pointers behaving differently for device-to-device copies.

Mitigations:

- The engine clears stale errors where safe.
- Windows `mem_get_info` adjusts free memory by the DXGI process budget when available.
- The environment variable `STRATA_WDDM_BUDGET=0` disables the budget adjustment.
- Keep enough VRAM reserve for the desktop or other GPU consumers.

**Section sources**
- [src/core/device.cu:1-200](file://src/core/device.cu#L1-L200)
- [src/platform/memory.cpp:1-200](file://src/platform/memory.cpp#L1-L200)
- [docs/AMD_HIP.md:1-200](file://docs/AMD_HIP.md#L1-L200)

### Plugin Loading Errors

If a plugin fails to load:

- Confirm the plugin exports ABI version 1.
- Confirm all required symbols exist.
- Check `last_error()` for plugin-specific diagnostics.
- Remember the default engine does not automatically load plugins.
- Use the host-safe plugin probe command where available.

**Section sources**
- [include/strata/runtime/accelerator_plugin.hpp:1-75](file://include/strata/runtime/accelerator_plugin.hpp#L1-L75)
- [plugins/openvino_npu/router_plugin.cpp:1-167](file://plugins/openvino_npu/router_plugin.cpp#L1-L167)

## Conclusion

Strata’s device abstraction layer provides a focused, backend-aware foundation rather than a fully generic runtime. It achieves multi-backend support by:

- Selecting one backend at configure time.
- Mapping CUDA-shaped APIs to HIP where needed.
- Validating device capabilities at runtime.
- Using deterministic arena allocation and pinned host memory.
- Capturing and replaying kernel graphs on streams.
- Exposing a narrow, stable plugin ABI for accelerator extensions.

The strongest guarantee is correctness-first: architecture mismatches are rejected early, device memory is planned ahead, and host/expert memory paths are explicit about their backing and limitations. Performance tuning—such as large pages, registered slices, HIP BLAS tuning tables, and stream overlap—builds on top of those contracts.

For users, the practical takeaway is:

- Choose one backend at install time.
- Verify device identity and VRAM before loading large models.
- Respect reserved VRAM and host memory constraints.
- Treat HIP and SYCL configurations as separate environments.
- Use plugins only when explicitly configured and validated.