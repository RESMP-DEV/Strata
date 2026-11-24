# Development and Testing

<cite>
**Referenced Files in This Document**
- [CMakeLists.txt](file://CMakeLists.txt)
- [cmake/hip_backend.cmake](file://cmake/hip_backend.cmake)
- [CONTRIBUTING.md](file://CONTRIBUTING.md)
- [docs/INSTALL.md](file://docs/INSTALL.md)
- [docs/AMD_HIP.md](file://docs/AMD_HIP.md)
- [justfile](file://justfile)
- [scripts/strata.py](file://scripts/strata.py)
- [scripts/check_setup.py](file://scripts/check_setup.py)
- [tools/kv_tier_acceptance.py](file://tools/kv_tier_acceptance.py)
- [scripts/b550_acceptance.py](file://scripts/b550_acceptance.py)
- [bench/micro/fusions_parity.cu](file://bench/micro/fusions_parity.cu)
- [tests/cuda/dma_batch_parity.cu](file://tests/cuda/dma_batch_parity.cu)
- [tests/hip/gemm_f16_io_parity.cpp](file://tests/hip/gemm_f16_io_parity.cpp)
- [tests/hip/prefill_hcd_exact_parity.cpp](file://tests/hip/prefill_hcd_exact_parity.cpp)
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
This document explains how to develop, build, test, and validate changes to Strata. It focuses on the CMake-based build system with multi-backend support for CUDA, HIP, and an experimental SYCL engine; the Ninja-compatible fast incremental compilation path; the repository’s testing strategy across CPU, CUDA, and HIP targets; parity and acceptance gates; and the contribution workflow including coding standards, required checks, receipts, and review expectations.

## Project Structure
Strata separates build configuration, host-side C++ sources, accelerator kernels, Python tooling, tests, benchmarks, documentation, and platform-specific code:

| Area | Responsibility |
| --- | --- |
| `CMakeLists.txt` | Top-level CMake project, backend selection, test registration, feature flags, and optional SYCL subproject |
| `cmake/hip_backend.cmake` | HIP ROCm discovery, architecture validation, runtime shim, and HIP source mapping |
| `src/` and `include/strata/` | Host C++ implementation and public headers shared by backends |
| `src/kernels/`, `include/strata/kernels/` | Accelerator kernels (CUDA/HIP) and shared kernel interfaces |
| `tests/` | C++ unit tests, CUDA parity tests, HIP backend tests, and platform/runtime tests |
| `bench/` | Benchmarks and micro-parity tools |
| `scripts/` | Quality gate runner, setup regression runner, plugin/deepseek/KV coordinator checks, and acceptance harnesses |
| `tools/` | Model preparation, calibration, packaging, and standalone test modules |
| `sycl/` | Experimental Intel Arc SYCL engine built through a separate CMake project |
| `docs/` | Installation, hardware guides, architecture notes, and community benchmarking policy |
| `.github/` | GitHub issue templates, funding, and pull request template |
| `setup.py` | One-click installer and start script logic used by `START-HERE.bat` and `./setup.sh` |
| `justfile` | Local development entry point that delegates to `scripts/strata.py` |

```mermaid
graph TB
    Root["Repository Root"] --> Build["CMakeLists.txt<br/>Top-level build"]
    Root --> Src["src/<br/>Host and kernel sources"]
    Root --> Include["include/strata/<br/>Public headers"]
    Root --> Tests["tests/<br/>Unit, CUDA, HIP, platform"]
    Root --> Bench["bench/<br/>Benchmarks and micro-parity"]
    Root --> Scripts["scripts/<br/>Quality, setup, acceptance"]
    Root --> Tools["tools/<br/>Model, calibration, pack, tests"]
    Root --> Docs["docs/<br/>Installation and hardware guides"]
    Root --> Sycl["sycl/<br/>Experimental SYCL engine"]
    Root --> Setup["setup.py<br/>Installer and runtime launcher"]
    Root --> Just["justfile<br/>Local quality entry point"]
    Build --> Hip["cmake/hip_backend.cmake<br/>HIP backend configuration"]
```

**Diagram sources**
- [CMakeLists.txt:1-120](file://CMakeLists.txt#L1-L120)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [justfile:1-7](file://justfile#L1-L7)

**Section sources**
- [CMakeLists.txt:1-120](file://CMakeLists.txt#L1-L120)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [justfile:1-7](file://justfile#L1-L7)

## Core Components
This section summarizes the development-facing building blocks:

- **Top-level CMake project**: Declares C++20, selects the active accelerator backend, defines optional features, registers the test suite, and excludes incompatible backend combinations. It also enables an experimental SYCL build when explicitly requested.
- **HIP backend module**: Validates HIP architectures, configures ROCm packages, sets up a CUDA-to-HIP compatibility include layer, marks `.cu` sources as HIP where needed, and exposes backend-specific compile definitions.
- **Quality gate runner**: Orchestrates repository structure checks, documentation checks, script tests, selected setup regressions, plugin ABI checks, DeepSeek contract tests, KV coordinator tests, KV tier acceptance self-test, compression-tool tests, and prefill planner tests. It writes a structured receipt under `build/reports/quality/receipt.json`.
- **Setup regression runner**: Executes a focused subset of `tools/test_setup_*.py` modules as part of the common quality gate without compiling the engine.
- **Acceptance harnesses**: Live-model correctness and scale gates that compare control and cold arms, evaluate NLL deltas, argmax mismatches, cold reads, evictions, and log-probability deltas, and report pass/fail decisions based on strict criteria.
- **Micro-parity benchmarks**: Synthetic GPU tests comparing fused kernels against unfused pipelines and measuring performance differences.

**Section sources**
- [CMakeLists.txt:1-120](file://CMakeLists.txt#L1-L120)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [scripts/strata.py:1-120](file://scripts/strata.py#L1-L120)
- [scripts/check_setup.py:1-52](file://scripts/check_setup.py#L1-L52)
- [tools/kv_tier_acceptance.py:1-120](file://tools/kv_tier_acceptance.py#L1-L120)
- [bench/micro/fusions_parity.cu:1-60](file://bench/micro/fusions_parity.cu#L1-L60)

## Architecture Overview
The development and testing architecture is layered:

```mermaid
graph TB
    Developer["Developer"] --> Just["just quality"]
    Developer --> CMake["CMake + Ninja"]
    Developer --> PythonTests["Python unittest"]
    Developer --> CppTests["ctest / native tests"]

    Just --> QualityRunner["scripts/strata.py"]
    QualityRunner --> RepoChecks["Repository structure"]
    QualityRunner --> DocChecks["docs/index check"]
    QualityRunner --> ScriptTests["scripts/tests/*"]
    QualityRunner --> SetupChecks["scripts/check_setup.py"]
    QualityRunner --> PluginCheck["scripts/check_plugins.py"]
    QualityRunner --> DeepseekCheck["scripts/check_deepseek_contracts.py"]
    QualityRunner --> KvCoordinator["scripts/check_kv_coordinator.py"]
    QualityRunner --> KvTier["tools/kv_tier_acceptance.py --self-test"]
    QualityRunner --> CompressionTools["tools.test_*"]
    QualityRunner --> PrefillerPlanner["prefiller planning tests"]

    CMake --> NativeBuild["CPU/C++ targets"]
    CMake --> CudaBuild["CUDA targets"]
    CMake --> HipBuild["HIP targets"]
    CMake --> TestRegistration["add_test(...) entries"]

    CppTests --> UnitTests["tests/core/*"]
    CppTests --> CudaParity["tests/cuda/*"]
    CppTests --> HipTests["tests/hip/*"]

    Acceptance["Acceptance harnesses"] --> B550["scripts/b550_acceptance.py"]
    Acceptance --> KVTier["tools/kv_tier_acceptance.py"]
```

**Diagram sources**
- [justfile:1-7](file://justfile#L1-L7)
- [scripts/strata.py:1-120](file://scripts/strata.py#L1-L120)
- [CMakeLists.txt:111-120](file://CMakeLists.txt#L111-L120)
- [CMakeLists.txt:251-753](file://CMakeLists.txt#L251-L753)
- [tools/kv_tier_acceptance.py:1-120](file://tools/kv_tier_acceptance.py#L1-L120)
- [scripts/b550_acceptance.py:1-120](file://scripts/b550_acceptance.py#L1-L120)

## Detailed Component Analysis

### Build System: CMake, Backends, and Ninja
Strata uses CMake as the central build orchestrator. The top-level file:

- Sets C++20 and defaults to Release builds.
- Supports an experimental SYCL engine via `STRATA_ENABLE_SYCL`; when enabled, it refuses both CUDA and HIP because SYCL is treated as a separate backend.
- Supports portable AVX2 builds and experimental older-CPU floors (`STRATA_ISA_FLOOR`).
- Selects exactly one accelerator path among CUDA, HIP, or the gfx906 HIP compatibility mode.
- Enables optional features such as MMQ prompt kernels, Q6_K expert variants, pointer-table MMQ, and native expert support.
- Registers most tests only when the test sources exist and the corresponding backend options are enabled.
- Treats warnings as errors through `STRATA_WERROR`.

```mermaid
flowchart TD
    Start(["Configure"]) --> Sycl{"STRATA_ENABLE_SYCL?"}
    Sycl -->|Yes| SyclSub["add_subdirectory(sycl)<br/>return()"]
    Sycl -->|No| BackendChoice{"CUDA vs HIP vs gfx906"}
    BackendChoice -->|gfx906| HipCompat["Enable HIP language<br/>Map CUDA::cudart / CUDA::cublas"]
    BackendChoice -->|CUDA| CudaEnable["enable_language(CUDA)<br/>Validate compute capability"]
    BackendChoice -->|HIP| HipEnable["Include hip_backend.cmake"]
    CudaEnable --> Features["Optional CUDA features"]
    HipCompat --> Features
    HipEnable --> Features
    Features --> Tests["Register test suite"]
    Tests --> End(["Configure complete"])
```

**Diagram sources**
- [CMakeLists.txt:1-120](file://CMakeLists.txt#L1-L120)
- [CMakeLists.txt:251-753](file://CMakeLists.txt#L251-L753)

#### HIP Backend Configuration
The HIP backend module validates architectures, discovers ROCm packages, configures position-independent code, defines runtime macros, includes the CUDA-to-HIP compatibility headers, and remaps `.cu` sources to HIP where necessary. Validated architectures include RDNA2/RDNA3/RDNA4 families; unvalidated architectures are warned but may still build.

Key responsibilities:
- Normalize `CMAKE_HIP_ARCHITECTURES`.
- Reject unsupported architectures.
- Require `hip::host` and `roc::hipblas`.
- Optionally detect `hipblaslt`.
- Inject `STRATA_USE_HIP=1` and the compiled architecture list into the runtime.
- Force-include the CUDA runtime compatibility header so existing CUDA-shaped sources can be compiled as HIP.
- Mark `.cu` files in `src/`, `bench/`, and `tests/` as HIP sources.

```mermaid
flowchart TD
    HipStart["HIP backend configured"] --> Arch["Normalize and validate<br/>CMAKE_HIP_ARCHITECTURES"]
    Arch --> Package["Find hip, hipBLAS,<br/>optional hipBLASLt"]
    Package --> Runtime["Create strata_hip_runtime<br/>Define STRATA_USE_HIP<br/>Set STRATA_HIP_ARCHS"]
    Runtime --> Shim["Force-include cuda_runtime.h shim"]
    Shim --> Sources["Mark .cu sources as HIP"]
    Sources --> HipEnd["HIP target ready"]
```

**Diagram sources**
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)

#### Ninja and Fast Compilation
Ninja is not declared directly in the referenced build files, but CMake supports Ninja generators and the repository’s focus on fast incremental compilation aligns with typical CMake/Ninja usage. Contributors should use a generator such as Ninja for faster reconfigurations and rebuilds while keeping the same CMake options.

Recommended workflow:
- Configure once per backend and architecture.
- Use Ninja for subsequent incremental builds.
- Keep separate build directories for different backends or architectures.

[No sources needed since this subsection provides general guidance about CMake/Ninja usage patterns rather than analyzing specific repository code.]

#### Building with CMake Options
Important options include:

| Option | Meaning |
| --- | --- |
| `STRATA_ENABLE_CUDA` | Build CUDA targets |
| `STRATA_ENABLE_HIP` | Build HIP targets for wave32 AMD GPUs |
| `STRATA_HIP_GFX906` | Build CUDA sources through HIP gfx906 compatibility |
| `STRATA_ENABLE_SYCL` | Build the experimental SYCL engine instead of the normal tree |
| `STRATA_BUILD_TESTS` | Build the main test suite |
| `STRATA_BUILD_CONVERSATION_TESTS` | Build standalone conversation cache tests |
| `STRATA_MMQ_KQUANTS` | Build MMQ prompt kernels for Unsloth K-quant formats |
| `STRATA_Q6K_EXPERTS` | Build grouped expert kernels supporting Q6_K variants |
| `STRATA_MMQ_TAB` | Build pointer-table MMQ path for CUDA |
| `STRATA_WERROR` | Treat compiler warnings as errors |
| `STRATA_ISA_FLOOR` | Experimental older-CPU floor (`avx` or `none`) |
| `STRATA_PORTABLE` | Portable AVX2 baseline and static MSVC runtime |

**Section sources**
- [CMakeLists.txt:1-120](file://CMakeLists.txt#L1-L120)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)

### Testing Strategy
Strata’s tests fall into several categories:

| Category | Location | Purpose |
| --- | --- | --- |
| Host C++ unit tests | `tests/core/` | Core data structures, GGUF handling, batching, memory guards, expert cache layout, and related contracts |
| CUDA parity tests | `tests/cuda/` | Bitwise or numerical parity between fused and unfused CUDA paths |
| HIP backend tests | `tests/hip/` | GEMM, intrinsics, router behavior, prefill parity, MMQ parity, and backend-specific correctness |
| Platform/runtime tests | `tests/platform/`, `tests/runtime/`, `tests/program/`, `tests/routing/` | Host limits, async I/O, plugin loading, routing traces, batch/split rules |
| Python tests | `scripts/tests/`, `tools/test_*.py`, `serve/test_*.py` | Repository health, setup behavior, plugin ABI, model/tooling contracts, and server boundaries |
| Acceptance tests | `scripts/b550_acceptance.py`, `tools/kv_tier_acceptance.py` | Live-model correctness and scale gates |
| Micro benchmarks | `bench/micro/` | Fused-kernel parity and timing comparisons |

#### Parity Tests
Parity tests are critical for quantized and fused accelerator paths. Examples include:

- CUDA DMA batch parity test.
- HIP GEMM FP16 I/O parity test.
- HIP prefill HCD exact parity test.
- Micro-fusion parity test comparing fused kernels against their unfused counterparts.

These tests typically generate synthetic inputs, run both implementations, and assert bitwise or numerically identical results.

```mermaid
sequenceDiagram
    participant Runner as "ctest"
    participant Binary as "Parity binary"
    participant Device as "GPU device"
    participant Reference as "Reference implementation"
    participant Result as "Assertion layer"

    Runner->>Binary: "Launch parity test"
    Binary->>Device: "Allocate and upload inputs"
    Binary->>Device: "Run fused or optimized kernel"
    Binary->>Reference: "Run reference kernel"
    Reference-->>Binary: "Reference outputs"
    Device-->>Binary: "Kernel outputs"
    Binary->>Result: "Compare outputs"
    Result-->>Binary: "Pass or fail"
    Binary-->>Runner: "Exit code"
```

**Diagram sources**
- [bench/micro/fusions_parity.cu:1-60](file://bench/micro/fusions_parity.cu#L1-L60)
- [tests/cuda/dma_batch_parity.cu](file://tests/cuda/dma_batch_parity.cu)
- [tests/hip/gemm_f16_io_parity.cpp](file://tests/hip/gemm_f16_io_parity.cpp)
- [tests/hip/prefill_hcd_exact_parity.cpp](file://tests/hip/prefill_hcd_exact_parity.cpp)

#### Integration and Acceptance Tests
Integration and acceptance tests go beyond unit correctness:

- `tools/kv_tier_acceptance.py` compares control and cold arms for identical token IDs, zero argmax mismatches, bounded mean NLL delta, nonzero cold reads and evictions, and reports max absolute log-probability delta.
- `scripts/b550_acceptance.py` is a receipt-driven harness targeting a controlled B550 environment, validating host identity, silicon, engine flags, KV-tier behavior, and serving-related requirements.

```mermaid
flowchart TD
    Start(["Run acceptance gate"]) --> Control["Run control arm"]
    Start --> Cold["Run cold arm"]
    Control --> Traces["Collect JSON traces"]
    Cold --> Traces
    Traces --> Validate["Validate metadata equality"]
    Validate --> Compare["Compare argmax and NLL values"]
    Compare --> Tolerance{"Delta within tolerance?"}
    Tolerance -->|No| Fail["Fail gate"]
    Tolerance -->|Yes| Activity{"Cold arm has reads and evictions?"}
    Activity -->|No| Fail
    Activity -->|Yes| Pass["Pass gate"]
```

**Diagram sources**
- [tools/kv_tier_acceptance.py:1-120](file://tools/kv_tier_acceptance.py#L1-L120)
- [scripts/b550_acceptance.py:1-120](file://scripts/b550_acceptance.py#L1-L120)

#### Running Tests
- Use CMake to build and register tests.
- Run the test suite through `ctest` after configuring with `STRATA_BUILD_TESTS=ON`.
- Use the quality gate for host-safe checks that do not require GPU toolchains.
- Run selected setup regression tests through `scripts/check_setup.py`.
- Run acceptance gates using the Python harnesses described below.

**Section sources**
- [CMakeLists.txt:251-753](file://CMakeLists.txt#L251-L753)
- [scripts/strata.py:1-120](file://scripts/strata.py#L1-L120)
- [scripts/check_setup.py:1-52](file://scripts/check_setup.py#L1-L52)
- [tools/kv_tier_acceptance.py:1-120](file://tools/kv_tier_acceptance.py#L1-L120)
- [scripts/b550_acceptance.py:1-120](file://scripts/b550_acceptance.py#L1-L120)
- [bench/micro/fusions_parity.cu:1-60](file://bench/micro/fusions_parity.cu#L1-L60)

### Development Environment Setup
For end users and contributors who want a working environment:

- Windows: `START-HERE.bat` installs Python if needed, downloads the engine and model, prepares the environment, and starts the server.
- Linux: `./setup.sh` performs equivalent steps and supports automatic installation of build tools when a ready-made engine does not fit the machine.
- NVIDIA cards are supported on RTX 20/30/40/50 series with sufficient VRAM.
- AMD cards are supported through the HIP backend on selected RDNA2/RDNA3/RDNA4 architectures.
- Docker is supported for Linux with NVIDIA cards.

For contributors:
- Start from a committed baseline.
- Prefer isolated worktrees.
- Record execution state in `build/<task>/work.md`.
- Run `just quality` before submitting changes.

**Section sources**
- [docs/INSTALL.md:1-197](file://docs/INSTALL.md#L1-L197)
- [docs/AMD_HIP.md:1-80](file://docs/AMD_HIP.md#L1-L80)
- [CONTRIBUTING.md:1-95](file://CONTRIBUTING.md#L1-L95)

### Coding Standards and Review Process
Contributors must follow these standards:

- Preserve surrounding style.
- Python code should use modern typing, `pathlib`, f-strings, and subprocess argv lists.
- C++ and backend changes must respect existing backend conventions and build files.
- New behavior should be opt-in unless a measured architectural decision changes defaults.
- Validate sizes, paths, external IDs, GPU responses, and protocol state before allocation or mutation.
- Tests should observe public contracts and failure recovery, not implementation details.
- Scripts should use portable bash semantics and avoid unsafe shell text construction.

Required checks depend on the changed area. The default `just quality` covers repository structure, selected setup regressions, documentation navigation, plugin ABI checks, DeepSeek manifest/host contract checks, script tests, Ruff lint/format, ShellCheck warning severity, and Git whitespace. Engine compilation is intentionally excluded from the host-safe quality gate.

Receipts are required for non-trivial work. They record date, agent, source revision, dirty state, commands, exit codes, measurements, changed contracts, and non-claims. Evidence should link to durable artifacts under `evidence/` rather than embedding large logs or machine state.

Pull requests should contain one change, describe what changes and what stays untouched, and provide evidence consistent with the changed area. Community hardware reports should follow the community benchmarking documentation and include same-day comparisons.

**Section sources**
- [CONTRIBUTING.md:1-95](file://CONTRIBUTING.md#L1-L95)
- [scripts/strata.py:1-120](file://scripts/strata.py#L1-L120)

### Writing New Kernels
When adding new kernels:

1. Decide whether the kernel belongs in the shared interface under `include/strata/kernels/` or a backend-specific implementation under `src/kernels/`.
2. Keep CUDA and HIP dependencies behind their existing boundaries.
3. If the kernel is accelerator-specific, ensure it compiles under the intended backend.
4. Add parity or unit tests that exercise the kernel with synthetic inputs.
5. If the kernel affects performance, add or update a benchmark or micro-parity test.
6. If the kernel changes defaults, justify the change with measurement and preserve backward compatibility unless explicitly required.

For CUDA kernels:
- Ensure compute capability compatibility.
- Use the existing fusion and quantization interfaces where possible.
- Add parity tests under `tests/cuda/` when bit-exact comparison matters.

For HIP kernels:
- Compile `.cu` sources through the HIP backend by letting `cmake/hip_backend.cmake` remap them.
- Avoid relying on CUDA-only intrinsics unless there is a documented fallback.
- Add HIP tests under `tests/hip/`.

For SYCL:
- Only modify SYCL-specific code when the change is SYCL-only.
- Do not introduce CUDA/HIP dependencies into SYCL-only files.

**Section sources**
- [CMakeLists.txt:1-120](file://CMakeLists.txt#L1-L120)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [CONTRIBUTING.md:1-95](file://CONTRIBUTING.md#L1-L95)

### Extending Backends
To extend or validate a backend:

- For CUDA: enable `STRATA_ENABLE_CUDA`, select appropriate `CMAKE_CUDA_ARCHITECTURES`, and verify compute capability requirements.
- For HIP: enable `STRATA_ENABLE_HIP`, set `CMAKE_HIP_ARCHITECTURES`, and ensure ROCm is available.
- For gfx906: enable `STRATA_HIP_GFX906` to build CUDA sources through the HIP compatibility layer.
- For SYCL: enable `STRATA_ENABLE_SYCL` and understand that it builds a separate experimental engine from `sycl/`.

Backend extension should not break other backends. Shared code should remain neutral, and backend-specific behavior should be gated behind existing options and compile-time definitions.

**Section sources**
- [CMakeLists.txt:1-120](file://CMakeLists.txt#L1-L120)
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)

### Validating Changes
Before submitting a change:

1. Create an isolated branch or worktree.
2. Record the source revision and dirty state.
3. Run `just quality`.
4. Build and run affected backend tests.
5. Add or update tests covering the public contract.
6. If behavior changes, collect a receipt with commands, measurements, and explicit non-claims.
7. Link evidence rather than embedding large logs.
8. Confirm that the change is opt-in where appropriate.

**Section sources**
- [CONTRIBUTING.md:1-95](file://CONTRIBUTING.md#L1-L95)
- [scripts/strata.py:1-120](file://scripts/strata.py#L1-L120)

## Dependency Analysis
The build and test system depends on:

- CMake for project configuration and test registration.
- Optional CUDA or HIP toolchains for accelerator targets.
- ROCm packages for HIP builds.
- Python for quality checks, setup regression tests, and acceptance harnesses.
- `unittest` discovery for Python test modules.
- `ctest` for native test execution after CMake configuration.

```mermaid
graph LR
    CMake["CMake"] --> Native["Native tests"]
    CMake --> Cuda["CUDA tests"]
    CMake --> Hip["HIP tests"]
    Python["Python"] --> Quality["Quality gate"]
    Python --> SetupRegress["Setup regression gate"]
    Python --> Acceptance["Acceptance harnesses"]
    Quality --> Reports["build/reports/quality/receipt.json"]
    Acceptance --> Receipts["acceptance receipts"]
```

**Diagram sources**
- [CMakeLists.txt:111-120](file://CMakeLists.txt#L111-L120)
- [CMakeLists.txt:251-753](file://CMakeLists.txt#L251-L753)
- [scripts/strata.py:1-120](file://scripts/strata.py#L1-L120)
- [scripts/check_setup.py:1-52](file://scripts/check_setup.py#L1-L52)

**Section sources**
- [CMakeLists.txt:111-120](file://CMakeLists.txt#L111-L120)
- [scripts/strata.py:1-120](file://scripts/strata.py#L1-L120)
- [scripts/check_setup.py:1-52](file://scripts/check_setup.py#L1-L52)

## Performance Considerations
Performance validation in Strata is split between micro-benchmarks, parity tests, and live acceptance runs:

- Micro-parity tests compare fused kernels against unfused pipelines and can measure timing differences.
- Parity tests protect numerical correctness when changing low-level kernels.
- Acceptance tests enforce live-model correctness, scale behavior, and KV-tier activity.
- Benchmark results are stored under `bench/results/`, with dated directories containing matrices, estimates, and README summaries.

Recommendations:
- Always add parity tests when changing fused or quantized kernels.
- Measure before and after for performance-sensitive changes.
- Report hardware, model, context, seed, cache state, and engine revision.
- Avoid claiming speedups without a same-day comparison against the build being tested.

**Section sources**
- [bench/micro/fusions_parity.cu:1-60](file://bench/micro/fusions_parity.cu#L1-L60)
- [CONTRIBUTING.md:1-95](file://CONTRIBUTING.md#L1-L95)

## Troubleshooting Guide
Common development issues and how to address them:

| Issue | Guidance |
| --- | --- |
| HIP build fails due to missing ROCm packages | Ensure `hip::host` and `roc::hipblas` are discoverable; the HIP backend requires these targets. |
| Unsupported HIP architecture | Set `CMAKE_HIP_ARCHITECTURES` to a validated or community-reported architecture listed in the HIP backend configuration. |
| CUDA compute capability too old | The build rejects architectures below the minimum required compute capability unless the experimental SM60 option is used. |
| SYCL conflicts with CUDA/HIP | Disable both CUDA and HIP when enabling `STRATA_ENABLE_SYCL`, because SYCL is a separate backend. |
| Warnings treated as errors | Enable `STRATA_WERROR` locally to match contributor requirements. |
| Quality gate fails without GPU toolchains | This is expected; `just quality` deliberately does not compile CUDA, HIP, or SYCL. |
| Acceptance gate cannot find required evidence | Verify that the harness received the expected JSON traces and that all required fields are present. |

**Section sources**
- [cmake/hip_backend.cmake:1-128](file://cmake/hip_backend.cmake#L1-L128)
- [CMakeLists.txt:1-120](file://CMakeLists.txt#L1-L120)
- [scripts/strata.py:1-120](file://scripts/strata.py#L1-L120)
- [tools/kv_tier_acceptance.py:1-120](file://tools/kv_tier_acceptance.py#L1-L120)

## Conclusion
Strata’s development workflow combines a strict CMake-based multi-backend build, a focused host-safe quality gate, extensive parity and unit tests, and live acceptance harnesses. Contributors should prioritize correctness, reproducibility, and measurable evidence. Backends should remain isolated, new behavior should be opt-in, and receipts should capture the full context of every meaningful change.

## Appendices

### Quick Commands Reference

| Task | Command |
| --- | --- |
| Run local quality gate | `just quality` |
| Run quality gate explicitly | `python3 scripts/strata.py quality` |
| Run selected setup regressions | `python3 scripts/check_setup.py` |
| Build and run tests | Configure with CMake and run `ctest` |
| Install and start Strata (Linux) | `./setup.sh` |
| Install and start Strata (Windows) | `START-HERE.bat` |
| Run KV tier acceptance self-test | `python3 tools/kv_tier_acceptance.py --self-test` |
| Run B550 acceptance harness | Follow the harness arguments defined in `scripts/b550_acceptance.py` |

**Section sources**
- [justfile:1-7](file://justfile#L1-L7)
- [scripts/strata.py:1-120](file://scripts/strata.py#L1-L120)
- [scripts/check_setup.py:1-52](file://scripts/check_setup.py#L1-L52)
- [docs/INSTALL.md:1-197](file://docs/INSTALL.md#L1-L197)
- [tools/kv_tier_acceptance.py:1-120](file://tools/kv_tier_acceptance.py#L1-L120)
- [scripts/b550_acceptance.py:1-120](file://scripts/b550_acceptance.py#L1-L120)