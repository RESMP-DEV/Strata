# AMD HIP Backend

<cite>
**Referenced Files in This Document**   
- [CMakeLists.txt](file://CMakeLists.txt)
- [cmake/hip_backend.cmake](file://cmake/hip_backend.cmake)
- [include/strata/hip_compat/cuda_runtime.h](file://include/strata/hip_compat/cuda_runtime.h)
- [include/strata/hip_compat/cublas_v2.h](file://include/strata/hip_compat/cublas_v2.h)
- [include/strata/hip_compat/intrinsics.hpp](file://include/strata/hip_compat/intrinsics.hpp)
- [src/core/device.cu](file://src/core/device.cu)
- [src/core/expert_cache.cpp](file://src/core/expert_cache.cpp)
- [src/prefill/gemm.cu](file://src/prefill/gemm.cu)
- [src/prefill/hipblaslt_tuning.hpp](file://src/prefill/hipblaslt_tuning.hpp)
- [src/prefill/rocblas_tuning.hpp](file://src/prefill/rocblas_tuning.hpp)
- [docs/AMD_HIP.md](file://docs/AMD_HIP.md)
- [docs/AMD_HIP_PERFORMANCE.md](file://docs/AMD_HIP_PERFORMANCE.md)
- [tools/hip/bench_prefill.py](file://tools/hip/bench_prefill.py)
- [tests/hip/handoff.cpp](file://tests/hip/handoff.cpp)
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
This document explains the Strata AMD HIP backend: how it builds, detects devices, maps CUDA-shaped code to HIP/hipBLAS/hipBLASLt, manages memory on AMD GPUs, selects optimized GEMM paths, and falls back when hardware or library features are unavailable. It also documents ROCm installation through setup, supported RDNA architectures, environment variables, build flags, tuning tables, Windows-specific runtime behavior, and diagnostic steps for compatibility and performance issues.

## Project Structure
The HIP backend is layered across three areas:

- Build configuration: top-level CMake options enable HIP, select architectures, and include the HIP backend module.
- Compatibility headers: a small shim maps CUDA runtime and BLAS names to HIP equivalents and supplies wave32 intrinsics.
- Runtime and kernels: device detection, VRAM reporting, expert cache staging, and prompt-path GEMM dispatch with hipBLASLt and rocBLAS tuning tables.

```mermaid
graph TB
  TopCMake["Top-level CMakeLists.txt"] --> HipModule["cmake/hip_backend.cmake"]
  HipModule --> CompatHeaders["include/strata/hip_compat/*"]
  HipModule --> DeviceCode["src/core/device.cu"]
  HipModule --> PrefillGemm["src/prefill/gemm.cu"]
  PrefillGemm --> LtTuning["src/prefill/hipblaslt_tuning.hpp"]
  PrefillGemm --> RocTuning["src/prefill/rocblas_tuning.hpp"]
  DeviceCode --> ExpertCache["src/core/expert_cache.cpp"]
  Docs["docs/AMD_HIP.md"] -. usage .-> TopCMake
  PerfDocs["docs/AMD_HIP_PERFORMANCE.md"] -. benchmarks .-> PrefillGemm
```

**Diagram sources**
- [CMakeLists.txt:103-104](file://CMakeLists.txt#L103-L104)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [include/strata/hip_compat/cuda_runtime.h:1-149](file://include/strata/hip_compat/cuda_runtime.h#L1-L149)
- [include/strata/hip_compat/cublas_v2.h:1-63](file://include/strata/hip_compat/cublas_v2.h#L1-L63)
- [include/strata/hip_compat/intrinsics.hpp:1-163](file://include/strata/hip_compat/intrinsics.hpp#L1-L163)
- [src/core/device.cu:1-120](file://src/core/device.cu#L1-L120)
- [src/prefill/gemm.cu:1-120](file://src/prefill/gemm.cu#L1-L120)
- [src/prefill/hipblaslt_tuning.hpp:1-135](file://src/prefill/hipblaslt_tuning.hpp#L1-L135)
- [src/prefill/rocblas_tuning.hpp:1-129](file://src/prefill/rocblas_tuning.hpp#L1-L129)
- [docs/AMD_HIP.md:1-120](file://docs/AMD_HIP.md#L1-L120)
- [docs/AMD_HIP_PERFORMANCE.md:1-60](file://docs/AMD_HIP_PERFORMANCE.md#L1-L60)

**Section sources**
- [CMakeLists.txt:62-104](file://CMakeLists.txt#L62-L104)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)

## Core Components
- HIP build module: validates `CMAKE_HIP_ARCHITECTURES`, finds HIP/hipBLAS/hipBLASLt, defines `STRATA_USE_HIP` and `STRATA_HIP_ARCHS`, and forces CUDA-shaped `.cu` files to be compiled as HIP.
- CUDA-to-HIP runtime shim: maps `cuda*` functions to `hip*`, adapts host allocation and VRAM queries, and includes architecture-specific intrinsics.
- BLAS shim: maps `cublas*` to `hipblas*`, with an older hipBLAS fallback that calls rocBLAS directly.
- Device layer: lists devices, checks compiled architectures against runtime GPU properties, enforces wave32, and handles Windows VRAM budgeting.
- Prompt GEMM dispatcher: selects hipBLASLt solution-table dispatch, rocBLAS direct GEMM, WMMA-based kernels, or dequantization plus BLAS fallbacks; includes HIP-specific error handling.
- Tuning table loaders: validate architecture family and library version before accepting calibration data.
- Expert cache and staging: uses pinned buffers and OS-aware free-memory estimates for expert uploads without relying on NVIDIA virtual memory APIs.

**Section sources**
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [include/strata/hip_compat/cuda_runtime.h:1-149](file://include/strata/hip_compat/cuda_runtime.h#L1-L149)
- [include/strata/hip_compat/cublas_v2.h:1-63](file://include/strata/hip_compat/cublas_v2.h#L1-L63)
- [include/strata/hip_compat/intrinsics.hpp:1-163](file://include/strata/hip_compat/intrinsics.hpp#L1-L163)
- [src/core/device.cu:1-120](file://src/core/device.cu#L1-L120)
- [src/prefill/gemm.cu:1-240](file://src/prefill/gemm.cu#L1-L240)
- [src/prefill/hipblaslt_tuning.hpp:1-135](file://src/prefill/hipblaslt_tuning.hpp#L1-L135)
- [src/prefill/rocblas_tuning.hpp:1-129](file://src/prefill/rocblas_tuning.hpp#L1-L129)
- [src/core/expert_cache.cpp:1-120](file://src/core/expert_cache.cpp#L1-L120)

## Architecture Overview
At build time, enabling `STRATA_ENABLE_HIP=ON` switches the engine from CUDA to HIP. The same CUDA-shaped source tree is compiled by `hipcc`, while compatibility headers translate CUDA API names to HIP. At runtime, the device layer inspects the GPU’s architecture and warp size, rejecting unsupported cards early. Prompt GEMMs prefer calibrated hipBLASLt solutions, fall back to rocBLAS or custom kernels, and finally use dequantization plus BLAS when QSA matrix instructions are not available.

```mermaid
sequenceDiagram
  participant User as "User"
  participant Setup as "setup.sh / START-HERE.bat"
  participant CMake as "CMake + hip_backend.cmake"
  participant Runtime as "device.cu"
  participant Dispatcher as "prefill/gemm.cu"
  participant BLAS as "hipBLAS / hipBLASLt / rocBLAS"

  User->>Setup: "--backend hip"
  Setup->>CMake: Configure with STRATA_ENABLE_HIP=ON<br/>and CMAKE_HIP_ARCHITECTURES
  CMake-->>User: HIP targets built for selected gfxN
  User->>Runtime: Start engine
  Runtime->>Runtime: Detect devices, verify arch/wave32
  Runtime-->>Dispatcher: Selected HIP device
  Dispatcher->>BLAS: Choose hipBLASLt table, rocBLAS, or fallback
  BLAS-->>Dispatcher: GEMM result
  Dispatcher-->>User: Prompt output
```

**Diagram sources**
- [docs/AMD_HIP.md:1-120](file://docs/AMD_HIP.md#L1-L120)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [src/core/device.cu:1-120](file://src/core/device.cu#L1-L120)
- [src/prefill/gemm.cu:1-240](file://src/prefill/gemm.cu#L1-L240)

## Detailed Component Analysis

### ROCm Installation and Supported GPUs
- Recommended Linux path: run `./setup.sh --backend hip`. If no system ROCm is usable, setup installs ROCm into `.venv` using AMD’s TheRock wheels chosen per GPU family.
- Supported families documented here:
  - RDNA3: gfx1100 (RX 7900 XT/XTX), gfx1101 (RX 7800 XT/7700 XT).
  - RDNA4: gfx1200 (RX 9060 XT), gfx1201 (RX 9070/9070 XT, Radeon AI PRO R9700).
  - RDNA2: gfx1030 (RX 6800/6900 series; community validated).
  - Experimental APU: gfx1151 (Ryzen AI Max “Strix Halo”).
- Windows requires a current AMD Adrenalin driver and uses a prebuilt HIP engine package; ROCm libraries ship under `engine\rocm`.
- Native IQ experts and MMQ prompt kernels are enabled through CMake options; HIP does not change quantization or model formats.

**Section sources**
- [docs/AMD_HIP.md:1-120](file://docs/AMD_HIP.md#L1-L120)
- [cmake/hip_backend.cmake:1-40](file://cmake/hip_backend.cmake#L1-L40)

### HIP Environment Configuration
Key environment variables and their effects:

| Variable | Scope | Meaning |
|---|---|---|
| `ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` | Runtime | Select visible HIP devices. |
| `STRATA_PREFILL_MMQ` | Runtime/build | Enables the optional GGML MMQ prefill path when built with `STRATA_PREFILL_MMQ=ON`. |
| `STRATA_HIPBLASLT_TUNING` | Runtime | Path to a hipBLASLt solution table matching the runtime architecture and library version. |
| `STRATA_ROCBLAS_TUNING` | Runtime | Path to a rocBLAS solution table for gfx103x prompt GEMMs. |
| `STRATA_WDDM_BUDGET` | Windows runtime | Set to `0` to disable the WDDM video-memory-budget correction applied to `cudaMemGetInfo`. |
| `STRATA_UMA_HEADROOM_GIB` | Linux unified-memory systems | Adjust headroom subtracted from reported free memory on integrated GPUs. |
| `STRATA_HIPBLASLT_VERBOSE` | Runtime | Prints hipBLASLt launch and fallback statistics at process teardown. |

**Section sources**
- [docs/AMD_HIP.md:120-220](file://docs/AMD_HIP.md#L120-L220)
- [docs/AMD_HIP_PERFORMANCE.md:1-60](file://docs/AMD_HIP_PERFORMANCE.md#L1-L60)
- [src/core/expert_cache.cpp:20-80](file://src/core/expert_cache.cpp#L20-L80)
- [src/core/device.cu:120-260](file://src/core/device.cu#L120-L260)
- [src/prefill/gemm.cu:160-240](file://src/prefill/gemm.cu#L160-L240)

### Compilation Flags and Build System Integration
Top-level options:

| Option | Default | Description |
|---|---:|---|
| `STRATA_ENABLE_HIP` | OFF | Enable the wave32 AMD HIP backend. |
| `STRATA_ENABLE_CUDA` | OFF | Must remain off when HIP is enabled, except for the separate gfx906 compat path. |
| `STRATA_PREFILL_MMQ` | OFF | Build optional GGML MMQ prompt kernels for HIP. |
| `STRATA_MMQ_KQUANTS` | ON | Build K-quant MMQ prompt kernels. |
| `STRATA_Q6K_EXPERTS` | ON | Build grouped expert kernels for UD-Q6_K_XL and related formats. |
| `CMAKE_HIP_ARCHITECTURES` | `gfx1100` | Target HIP architectures; supports semicolon-separated lists. |

The HIP backend module:
- Normalizes architecture strings and validates them against known RDNA families.
- Emits `STRATA_HIP_ARCHS`, which the runtime uses to reject binaries compiled for other architectures.
- Forces all `.cu` sources to compile as HIP when HIP is enabled.
- Links `hip::host`, optionally `roc::hipblaslt`, and conditionally `roc::rocblas` for older hipBLAS versions.

```mermaid
flowchart TD
  Start["Configure CMake"] --> CheckHip{"STRATA_ENABLE_HIP?"}
  CheckHip -->|No| SkipHip["Skip HIP backend"]
  CheckHip -->|Yes| ValidateArch["Validate CMAKE_HIP_ARCHITECTURES"]
  ValidateArch --> FindPkgs["Find HIP, hipBLAS, hipBLASLt"]
  FindPkgs --> DefineTargets["Define strata_hip_runtime<br/>STRATA_USE_HIP=1<br/>STRATA_HIP_ARCHS"]
  DefineTargets --> CompileCu["Compile .cu sources as HIP"]
  CompileCu --> LinkLibs["Link hip::host<br/>optional roc::hipblaslt / roc::rocblas"]
  LinkLibs --> End["Build strata HIP binary"]
```

**Diagram sources**
- [CMakeLists.txt:62-104](file://CMakeLists.txt#L62-L104)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)

**Section sources**
- [CMakeLists.txt:62-104](file://CMakeLists.txt#L62-L104)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)

### Memory Allocation Strategies
- Host allocations: mapped pinned buffers are used for CPU/GPU handoff and expert upload staging. The shim wraps `cudaHostAlloc` via `hipHostMalloc` and maps it consistently across HIP versions.
- Device allocations: `cudaMalloc` maps to `hipMalloc`; errors are wrapped by the CUDA/HIP error-checking helpers.
- VRAM reporting:
  - On Linux integrated GPUs, free memory is adjusted using `/proc/meminfo` and `MemAvailable` minus a configurable headroom.
  - On Windows, `cudaMemGetInfo` is replaced by a wrapper that lowers the reported free VRAM by the WDDM process budget, preventing the desktop from forcing GPU memory out to system RAM.
- Virtual memory segmentation: HIP builds define `STRATA_EC_NO_VMM`, disabling NVIDIA-style virtual-memory expert arenas and falling back to non-VMM expert storage.

```mermaid
flowchart TD
  Enter["Allocate expert/cache memory"] --> Platform{"Platform"}
  Platform -->|Linux UMA| ReadProc["Read MemAvailable<br/>apply headroom"]
  Platform -->|Windows| Wddm["Query DXGI budget<br/>lower hipMemGetInfo free"]
  Platform -->|Discrete Linux| Direct["Use cudaMemGetInfo"]
  ReadProc --> Estimate["Estimate safe free bytes"]
  Wddm --> Estimate
  Direct --> Estimate
  Estimate --> Allocate["Allocate pinned host buffers<br/>and device buffers"]
  Allocate --> Use["Upload experts through staged buffers"]
```

**Diagram sources**
- [src/core/expert_cache.cpp:1-120](file://src/core/expert_cache.cpp#L1-L120)
- [src/core/device.cu:120-260](file://src/core/device.cu#L120-L260)
- [include/strata/hip_compat/cuda_runtime.h:1-149](file://include/strata/hip_compat/cuda_runtime.h#L1-L149)

**Section sources**
- [src/core/expert_cache.cpp:1-120](file://src/core/expert_cache.cpp#L1-L120)
- [src/core/device.cu:120-260](file://src/core/device.cu#L120-L260)
- [include/strata/hip_compat/cuda_runtime.h:1-149](file://include/strata/hip_compat/cuda_runtime.h#L1-L149)

### Kernel Fallback Mechanisms
Prompt GEMM selection follows this order:

1. **Calibrated hipBLASLt**: When `STRATA_HIPBLASLT_AVAILABLE` is true and a valid tuning table is loaded, the dispatcher selects a solution ID for the shape and token bucket.
2. **ROCBLAS fallback**: For older hipBLAS without workspace support, or when rocBLAS tuning applies, direct rocBLAS GEMM is used.
3. **WMMA/custom kernels**: Wave-matrix–based or RDNA-specific kernels may be selected depending on architecture and build options.
4. **Dequantization plus BLAS**: QSA-only matrix operations fall back to FP32 dequantization and standard BLAS when native instructions are unavailable.

```mermaid
flowchart TD
  Shape["Prompt GEMM shape"] --> LtCheck{"hipBLASLt available<br/>and table valid?"}
  LtCheck -->|Yes| LtDispatch["Select solution ID<br/>from tuning table"]
  LtCheck -->|No| RocCheck{"rocBLAS tuning applicable?"}
  RocCheck -->|Yes| RocDispatch["Call rocBLAS GEMM"]
  RocCheck -->|No| WmmaCheck{"Wave-matrix kernel applicable?"}
  WmmaCheck -->|Yes| WmmaKernel["Launch WMMA/custom kernel"]
  WmmaCheck -->|No| Dequant["Dequantize weights<br/>call BLAS fallback"]
  LtDispatch --> Result["Return GEMM output"]
  RocDispatch --> Result
  WmmaKernel --> Result
  Dequant --> Result
```

**Diagram sources**
- [src/prefill/gemm.cu:1-240](file://src/prefill/gemm.cu#L1-L240)
- [src/prefill/hipblaslt_tuning.hpp:1-135](file://src/prefill/hipblaslt_tuning.hpp#L1-L135)
- [src/prefill/rocblas_tuning.hpp:1-129](file://src/prefill/rocblas_tuning.hpp#L1-L129)
- [cmake/hip_backend.cmake:60-128](file://cmake/hip_backend.cmake#L60-L128)

**Section sources**
- [src/prefill/gemm.cu:1-240](file://src/prefill/gemm.cu#L1-L240)
- [src/prefill/hipblaslt_tuning.hpp:1-135](file://src/prefill/hipblaslt_tuning.hpp#L1-L135)
- [src/prefill/rocblas_tuning.hpp:1-129](file://src/prefill/rocblas_tuning.hpp#L1-L129)

### Debugging Approaches for AMD Hardware
- Device listing and self-test:
  - Linux: use the configured HIP executable or `strata-device` to list devices and run diagnostics.
  - Windows: run `engine\strata-device.exe --list-devices` and `--selftest` with `engine\rocm\bin` on the PATH.
- Error inspection:
  - The HIP runtime shim exposes `cudaGetErrorString` and `hipGetLastError` wrappers so existing error messages map cleanly.
  - Stale `hipErrorInvalidValue` after successful GEMMs on Windows is absorbed only for that specific case; other errors abort.
- Graph and stream testing:
  - `tests/hip/handoff.cpp` exercises mapped host pointers, asynchronous copies, doorbell synchronization, and graph replay, validating CPU/GPU handoff correctness on HIP.
- Logging and profiling:
  - Set `STRATA_HIPBLASLT_VERBOSE` to see hipBLASLt launch counts and fallback shapes.
  - Capture server/engine logs and report card name, driver version, HIP device listing, and first-answer throughput.

**Section sources**
- [docs/AMD_HIP.md:120-220](file://docs/AMD_HIP.md#L120-L220)
- [src/prefill/gemm.cu:160-240](file://src/prefill/gemm.cu#L160-L240)
- [tests/hip/handoff.cpp:1-120](file://tests/hip/handoff.cpp#L1-L120)

## Dependency Analysis
The HIP backend depends on:

- HIP runtime and compiler (`hip::host`).
- hipBLAS (`roc::hipblas`); if version is below 1.0, rocBLAS is required directly.
- Optional hipBLASLt (`roc::hipblaslt`) for tuned dense projections.
- ROCm-compatible intrinsics and wave32 execution.

```mermaid
graph LR
  Engine["Strata HIP engine"] --> HipRuntime["hip::host"]
  Engine --> HipBlas["roc::hipblas"]
  Engine --> HipBlasLt["roc::hipblaslt (optional)"]
  Engine --> RocBlas["roc::rocblas (fallback)"]
  Engine --> Intrinsics["HIP wave32 intrinsics"]
```

**Diagram sources**
- [cmake/hip_backend.cmake:60-128](file://cmake/hip_backend.cmake#L60-L128)
- [include/strata/hip_compat/cublas_v2.h:1-63](file://include/strata/hip_compat/cublas_v2.h#L1-L63)
- [include/strata/hip_compat/intrinsics.hpp:1-163](file://include/strata/hip_compat/intrinsics.hpp#L1-L163)

**Section sources**
- [cmake/hip_backend.cmake:60-128](file://cmake/hip_backend.cmake#L60-L128)
- [include/strata/hip_compat/cublas_v2.h:1-63](file://include/strata/hip_compat/cublas_v2.h#L1-L63)

## Performance Considerations
- Use calibrated hipBLASLt tuning tables only for the exact architecture family and hipBLASLt version shipped with the table. Mismatches cause the loader to refuse the file and the dispatcher to fall back to BLAS.
- Enable `STRATA_PREFILL_MMQ` when building and running the measured MMQ path; it is opt-in at both configure time and runtime.
- Keep PLE storage on SSD; do not assume VRAM capacity alone implies throughput.
- Tune context length and prefill chunk size gradually. Large pinned host allocations can fail even when ordinary RAM is available.
- On Windows, avoid filling VRAM beyond the WDDM budget; lowering free VRAM too aggressively causes WDDM to evict GPU memory to system RAM and reduces decode speed.
- Benchmark methodology: the repository’s benchmark script captures synthetic prompts, request ordering, and timing records, but results are workload-specific and should not be generalized without independent validation.

**Section sources**
- [docs/AMD_HIP_PERFORMANCE.md:1-145](file://docs/AMD_HIP_PERFORMANCE.md#L1-L145)
- [docs/AMD_HIP.md:220-420](file://docs/AMD_HIP.md#L220-L420)
- [src/prefill/hipblaslt_tuning.hpp:1-135](file://src/prefill/hipblaslt_tuning.hpp#L1-L135)
- [tools/hip/bench_prefill.py:1-1](file://tools/hip/bench_prefill.py#L1-L1)

## Troubleshooting Guide

### ROCm Installation and Driver Problems
- Symptom: setup cannot find HIP compiler or libraries.
  - Ensure ROCm is installed and `hipcc` is reachable, or pass `-DCMAKE_HIP_COMPILER=/path/to/rocm/llvm/bin/clang++`.
  - Do not mix different ROCm installations between compiler and libraries.
- Symptom: Windows reports `hipErrorInvalidDeviceFunction` or crashes on first prompt.
  - Verify the bundled `amdhip64_7.dll` and `amd_comgr.dll` are loaded from `engine\`, not from the Windows system directory.
  - Run `engine\strata-device.exe --list-devices` before model download to confirm HIP sees the card.
- Symptom: ROCm version mismatch with hipBLASLt tuning table.
  - Update or replace the tuning table path set by `STRATA_HIPBLASLT_TUNING`; the header requires matching architecture family and hipBLASLt version.

**Section sources**
- [docs/AMD_HIP.md:120-220](file://docs/AMD_HIP.md#L120-L220)
- [src/prefill/hipblaslt_tuning.hpp:20-80](file://src/prefill/hipblaslt_tuning.hpp#L20-L80)

### Unsupported or Mismatched GPU Architectures
- Symptom: startup rejects the GPU with an architecture message.
  - Rebuild for the card’s architecture using `CMAKE_HIP_ARCHITECTURES=gfxNNNN` or `./setup.sh --backend hip`.
  - Ensure the binary was compiled for wave32; Strata rejects non-wave32 devices.
- Symptom: running a binary on another card fails with invalid device function.
  - The engine now compares `gcnArchName` against `STRATA_HIP_ARCHS` and refuses incompatible combinations early.

**Section sources**
- [cmake/hip_backend.cmake:1-40](file://cmake/hip_backend.cmake#L1-L40)
- [src/core/device.cu:20-120](file://src/core/device.cu#L20-L120)

### VRAM Overallocation and Slow Decode on Windows
- Symptom: expert cache fills past visible VRAM; decode drops significantly.
  - This occurs because Windows’ `hipMemGetInfo` does not account for the desktop’s share of VRAM.
  - The engine lowers free VRAM by the WDDM process budget; set `STRATA_WDDM_BUDGET=0` to revert to raw `hipMemGetInfo`.
  - Increase reserved VRAM with `--vram-reserve-mib` or adjust setup’s VRAM reservation.

**Section sources**
- [src/core/device.cu:120-260](file://src/core/device.cu#L120-L260)
- [docs/AMD_HIP.md:220-320](file://docs/AMD_HIP.md#L220-L320)

### hipBLASLt or rocBLAS Tuning Failures
- Symptom: tuning table rejected at load time.
  - Check the architecture family and library version printed in the error; a table calibrated for gfx1100 does not apply to gfx1201 unless they share the expected family rules.
- Symptom: frequent hipBLASLt fallbacks.
  - Enable `STRATA_HIPBLASLT_VERBOSE` to record fallback shapes and compare with your workload.
  - Provide a tuning table generated for the exact hipBLASLt version and architecture family.

**Section sources**
- [src/prefill/hipblaslt_tuning.hpp:20-135](file://src/prefill/hipblaslt_tuning.hpp#L20-L135)
- [src/prefill/gemm.cu:160-240](file://src/prefill/gemm.cu#L160-L240)

### Asynchronous Handoff and Graph Replay Issues
- Symptom: stale payloads or timeouts in producer/consumer patterns.
  - Use the HIP test `tests/hip/handoff.cpp` to validate mapped pointer visibility, stream synchronization, doorbell signaling, and graph replay.
  - Avoid querying or synchronizing streams before checking published state in producer-consumer loops.

**Section sources**
- [tests/hip/handoff.cpp:1-120](file://tests/hip/handoff.cpp#L1-L120)

## Conclusion
The Strata AMD HIP backend reuses the CUDA-shaped engine by compiling it with HIP and mapping CUDA APIs to HIP through a focused compatibility layer. It targets wave32 RDNA2/RDNA3/RDNA4 GPUs, supports calibrated hipBLASLt and rocBLAS tuning, and provides explicit fallbacks for unsupported instruction sets or library versions. Correct operation depends on matching the ROCm toolchain, selecting the right HIP architecture, respecting platform-specific VRAM reporting, and using the provided diagnostics for device detection, tuning-table validation, and asynchronous memory handoff.