# Intel SYCL Backend

<cite>
**Referenced Files in This Document**
- [INTEL.md](file://docs/INTEL.md)
- [INTEL_ARC.md](file://docs/INTEL_ARC.md)
- [setup_intel.py](file://sycl/setup_intel.py)
- [CMakeLists.txt](file://sycl/CMakeLists.txt)
- [device.dp.cpp](file://sycl/src/core/device.dp.cpp)
- [sycl_queue.hpp](file://sycl/include/strata/sycl_queue.hpp)
- [sycl_doorbell.hpp](file://sycl/include/strata/sycl_doorbell.hpp)
- [server_intel.py](file://sycl/serve/server_intel.py)
- [strata-sycl.sh](file://sycl/serve/strata-sycl.sh)
- [build.sh](file://sycl/tools/build.sh)
- [gemm_launch.cpp](file://sycl/probe/gemm_launch.cpp)
- [gemm_vary.cpp](file://sycl/probe/gemm_vary.cpp)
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
This document describes the experimental Intel SYCL backend for Strata. It is a SYCL port of Strata’s own engine, not an integration with llama.cpp’s SYCL backend. The port lives under `sycl/` and runs through the normal Strata server: OpenAI and Anthropic APIs, streaming, tool calls, MCP, and the web interface are unchanged.

The backend is marked experimental because the maintainers do not own Intel GPUs. Kernel tests run on CPU or NVIDIA machines; performance numbers on Arc hardware come from community reports. There is no ready-made Intel engine binary in release archives; you build it from source on Linux.

Key facts:
- Device target: Intel Arc (B-series Xe2, A-series Alchemist).
- Compiler/toolchain: Intel oneAPI DPC++ (`icpx`), oneMKL, Level Zero / NEO.
- Build entry point: `cmake -S sycl -B build-sycl ...`, usually through Docker via `sycl/tools/build.sh`.
- Runtime wrapper: `sycl/serve/strata-sycl.sh` runs the engine inside the `strata-sycl-dev` container.
- Setup integration: `./setup.sh --backend sycl` delegates to `sycl/setup_intel.py`.

**Section sources**
- [INTEL.md:1-40](file://docs/INTEL.md#L1-L40)
- [INTEL_ARC.md:1-30](file://docs/INTEL_ARC.md#L1-L30)

## Project Structure
The SYCL backend is intentionally separate from the top-level CUDA/HIP build so upstream changes remain clean.

```mermaid
graph TB
  Top["Top-level Strata<br/>CUDA/HIP build"] --> SYCL["SYCL project<br/>sycl/CMakeLists.txt"]
  SYCL --> Src["Migrated SYCL sources<br/>sycl/src/*"]
  SYCL --> Inc["Port headers + dpct helpers<br/>sycl/include/strata,<br/>sycl/include/dpct"]
  SYCL --> Tools["Build tools<br/>sycl/tools/build.sh,<br/>sycl/tools/Dockerfile"]
  SYCL --> Probe["Device probes<br/>sycl/probe/*"]
  SYCL --> Serve["Server wrapper<br/>sycl/serve/server_intel.py,<br/>sycl/serve/strata-sycl.sh"]
  SYCL --> Setup["Setup bridge<br/>sycl/setup_intel.py"]
```

**Diagram sources**
- [CMakeLists.txt:1-20](file://sycl/CMakeLists.txt#L1-L20)
- [build.sh:1-12](file://sycl/tools/build.sh#L1-L12)
- [server_intel.py:1-20](file://sycl/serve/server_intel.py#L1-L20)
- [strata-sycl.sh:1-15](file://sycl/serve/strata-sycl.sh#L1-L15)
- [setup_intel.py:1-20](file://sycl/setup_intel.py#L1-L20)

### Directory Meaning
| Path | Responsibility |
|---|---|
| `sycl/CMakeLists.txt` | Defines the SYCL CMake project, selects migrated sources, sets `-fsycl`, `-fp-model=precise`, sub-group size, device code split, and AOT/JIT options. |
| `sycl/src/` | Migrated copies of files that touch CUDA runtime behavior; host-only files stay shared with the top-level build. |
| `sycl/include/strata/` | Port-specific headers: SYCL queue helper, doorbell synchronization, math helpers, core kernel interfaces. |
| `sycl/include/dpct/` | Vendored SYCLomatic helper library so the port builds without installing the migration tool at runtime. |
| `sycl/probe/` | Small utilities for probing GEMM launch cost, GEMM shape sensitivity, alignment, FP64 cost, and doorbell behavior. |
| `sycl/serve/` | Intel-aware server wrapper and the container runner used by setup. |
| `sycl/tools/` | Dev image, build script, CUDA header fetcher, and maintenance scripts. |
| `sycl/setup_intel.py` | Reuses upstream `setup.py`, replaces GPU detection, engine path, VRAM reserve logic, and config generation for SYCL. |

**Section sources**
- [CMakeLists.txt:1-40](file://sycl/CMakeLists.txt#L1-L40)
- [INTEL.md:120-170](file://docs/INTEL.md#L120-L170)

## Core Components
The SYCL backend consists of five cooperating pieces rather than one single class.

| Component | Purpose | Key Files |
|---|---|---|
| Build system | Configures `icx`/`icpx`, SYCL flags, AOT vs JIT, per-kernel device modules, AVX-VNNI CPU kernels, and ggml-native expert support. | [CMakeLists.txt](file://sycl/CMakeLists.txt) |
| Runtime device layer | Counts devices, queries names/memory, and maps error reporting into Strata’s exception model. | [device.dp.cpp](file://sycl/src/core/device.dp.cpp) |
| Queue and memory helpers | Provides null-stream handling, chunked zero-fills, polled host USM allocation, driver detection, arena alias checks, and guarded device allocation. | [sycl_queue.hpp](file://sycl/include/strata/sycl_queue.hpp) |
| Synchronization primitives | Implements cache-bypassing doorbell handshakes between host and device with bounded spins. | [sycl_doorbell.hpp](file://sycl/include/strata/sycl_doorbell.hpp) |
| Server integration | Wraps the standard server, adds Intel telemetry, model switching UI, and logprobs forwarding. | [server_intel.py](file://sycl/serve/server_intel.py) |
| Container runner | Runs the engine in `strata-sycl-dev`, mounts data paths, forwards environment variables, and sets defaults. | [strata-sycl.sh](file://sycl/serve/strata-sycl.sh) |
| Setup bridge | Detects Intel Arc devices, validates the built engine, converts arguments, and writes a SYCL-specific config. | [setup_intel.py](file://sycl/setup_intel.py) |

**Section sources**
- [device.dp.cpp:1-120](file://sycl/src/core/device.dp.cpp#L1-L120)
- [sycl_queue.hpp:1-60](file://sycl/include/strata/sycl_queue.hpp#L1-L60)
- [sycl_doorbell.hpp:1-77](file://sycl/include/strata/sycl_doorbell.hpp#L1-L77)
- [server_intel.py:1-40](file://sycl/serve/server_intel.py#L1-L40)
- [strata-sycl.sh:1-41](file://sycl/serve/strata-sycl.sh#L1-L41)
- [setup_intel.py:1-60](file://sycl/setup_intel.py#L1-L60)

## Architecture Overview
The SYCL backend does not replace Strata’s main engine. It rebuilds the same engine for SYCL and serves it through the same HTTP/API surface.

```mermaid
sequenceDiagram
    participant User as "User"
    participant Setup as "./setup.sh --backend sycl"
    participant Bridge as "setup_intel.py"
    participant Runner as "strata-sycl.sh"
    participant Engine as "SYCL strata binary"
    participant Web as "Strata web/API"

    User->>Setup: Start install/run
    Setup->>Bridge: Delegate Intel SYCL steps
    Bridge->>Bridge: Detect Arc in sysfs<br/>Validate build-sycl-aot or build-sycl
    Bridge-->>Setup: Write SYCL config and run script
    User->>Runner: Start model
    Runner->>Engine: docker run with /dev/dri,<br/>mount /work, forward STRATA_* / ONEAPI_* / UR_* / IGC_* / SYCL_* / ZES_*
    Engine-->>Web: Standard Strata output lines
    Web-->>User: API responses, streaming tokens, telemetry
```

**Diagram sources**
- [setup_intel.py:60-120](file://sycl/setup_intel.py#L60-L120)
- [strata-sycl.sh:15-41](file://sycl/serve/strata-sycl.sh#L15-L41)
- [server_intel.py:1-30](file://sycl/serve/server_intel.py#L1-L30)

## Detailed Component Analysis

### SYCL Build Configuration
The SYCL CMake project defines how the port differs from the top-level CUDA/HIP build.

Important behaviors:
- SYCL compilation uses `-fsycl` for every translation unit, not only kernels.
- `-fp-model=precise` overrides icpx’s default fast floating-point model because Strata compares outputs byte-for-byte against ggml.
- The device compiler receives `-cl-fp32-correctly-rounded-divide-sqrt`; otherwise quantizers diverge from ggml due to the Arc’s default fp32 divide rounding.
- Sub-group size is forced to 32 because kernels assume 32-lane warps.
- Device code split is per-kernel so each kernel loads its own module instead of sharing large images.
- AOT mode compiles for a specific Gen device such as `bmg-g31` or `bmg-g21`; otherwise SPIR-V is JIT-compiled at first start.
- CPU-side kernels can use AVX-VNNI when available.
- Native IQ experts go through ggml-cpu unless disabled.

| Option | Effect |
|---|---|
| `-DSTRATA_SYCL_AOT=bmg-g31` or `bmg-g21` | Ahead-of-time device code; requires `ocloc`. |
| Leave `STRATA_SYCL_AOT` empty | SPIR-V JIT at first kernel launch. |
| `-DSTRATA_SYCL_SPIN_MAX=N` | Fixes the device spin bound for all devices in this build. |
| `-DSTRATA_NATIVE_EXPERTS=OFF` | Skips building native IQ expert support through ggml-cpu. |
| `-DSTRATA_SYCL_PARITY=OFF` | Skips kernel parity tests during build. |

**Section sources**
- [CMakeLists.txt:10-60](file://sycl/CMakeLists.txt#L10-L60)
- [CMakeLists.txt:60-140](file://sycl/CMakeLists.txt#L60-L140)
- [build.sh:1-12](file://sycl/tools/build.sh#L1-L12)

### Device Probing and Runtime Initialization
The SYCL device layer wraps DPCT/SYCL device queries and maps them into Strata’s expected API.

Key responsibilities:
- `device_count()` returns the number of SYCL devices; exceptions are caught and converted into process exits with diagnostics.
- `device_summary()` fills name and detail strings; it distinguishes HIP and non-HIP paths and formats memory information.
- Error checking uses DPCT macros and throws Strata errors for non-zero status values.
- On Windows HIP paths, there is extra budget correction logic; the SYCL path avoids that Windows-only branch.

```mermaid
flowchart TD
  Start(["device_count()"]) --> Query["dpct::device_count()"]
  Query --> CountOK{"Status ok?"}
  CountOK -->|No| HandleError["Return 0 or throw wrapped error"]
  CountOK -->|Yes| Normalize["Normalize negative count to 0"]
  Normalize --> End(["Count"])

  Start2(["device_summary(ordinal)"]) --> GetInfo["get_device_info(device_info)"]
  GetInfo --> InfoOK{"Ordinal valid and info ok?"}
  InfoOK -->|No| ReturnFalse["Return false"]
  InfoOK -->|Yes| Format["Format compute capability/version, memory, name"]
  Format --> Fill["Fill name and detail"]
  Fill --> ReturnTrue["Return true"]
```

**Diagram sources**
- [device.dp.cpp:120-220](file://sycl/src/core/device.dp.cpp#L120-L220)

**Section sources**
- [device.dp.cpp:1-120](file://sycl/src/core/device.dp.cpp#L1-L120)
- [device.dp.cpp:120-220](file://sycl/src/core/device.dp.cpp#L120-L220)

### Queue, Memory, and Driver-Specific Workarounds
`sycl/include/strata/sycl_queue.hpp` contains the most important SYCL-specific additions to the engine’s API surface.

Highlights:
- `q_of(stream)` restores CUDA’s null-stream semantics by returning the default in-order SYCL queue when the stream pointer is null.
- `big_fill_zero()` splits very large device fills into chunks to avoid blitter timeouts on the xe driver.
- Polled host memory allocation uses Level Zero’s uncached host memory allocation when available and enabled; otherwise it falls back to `sycl::malloc_host`.
- `intel_gpu_driver()` detects whether the card is driven by `xe` or `i915`.
- `arena_alias_check()` writes and reads back tags per 64 KiB block to detect aliased pages in large device allocations.
- `malloc_device_guarded()` retries large allocations behind growing spacers when page aliasing is detected.

```mermaid
flowchart TD
  Alloc["malloc_device_guarded(bytes)"] --> Small{"Small or check disabled?"}
  Small -->|Yes| Direct["Call sycl::malloc_device"]
  Small -->|No| Check["arena_alias_check(base, bytes)"]
  Check --> Clean{"Any bad blocks?"}
  Clean -->|No| Done["Return original allocation"]
  Clean -->|Yes| FreeOld["Free old allocation"]
  FreeOld --> Spacer["Allocate spacer (growing)"]
  Spacer --> Retry["Retry sycl::malloc_device"]
  Retry --> MoreAttempts{"Attempt limit reached?"}
  MoreAttempts -->|No| Check
  MoreAttempts -->|Yes| Fail["Return nullptr"]
```

**Diagram sources**
- [sycl_queue.hpp:60-204](file://sycl/include/strata/sycl_queue.hpp#L60-L204)

**Section sources**
- [sycl_queue.hpp:1-60](file://sycl/include/strata/sycl_queue.hpp#L1-L60)
- [sycl_queue.hpp:60-204](file://sycl/include/strata/sycl_queue.hpp#L60-L204)

### Doorbell Synchronization
The decode loop uses a handshake where the GPU rings a sequence number and the host polls a flag. On Intel GPUs, plain `volatile` device reads do not bypass caches, so the port uses system-scoped atomics and explicit uncached read hints.

Important properties:
- `sys_load()` performs an acquire fence and either an annotated uncached L1+L3 read or a system-scoped atomic load depending on `STRATA_DOORBELL_ATOMIC_LOAD`.
- `sys_store()` performs a system-scoped atomic store followed by a release fence.
- Every device spin is bounded by `spin_max(queue)`, which chooses a per-device bound based on the detected driver and environment.
- The default bounds are tuned to avoid GT resets on the xe driver while still allowing enough time for slower CPU-assisted layers on i915.

```mermaid
stateDiagram-v2
  [*] --> Waiting
  Waiting --> Ringing : "host writes flag"
  Ringing --> Ringed : "device sees updated value"
  Ringed --> Processing : "device computes work"
  Processing --> Done : "work complete"
  Done --> Waiting : "next handshake"
  Ringing --> Timeout : "exceeds spin_max"
  Timeout --> Waiting : "verifier catches wrong window"
```

**Diagram sources**
- [sycl_doorbell.hpp:1-77](file://sycl/include/strata/sycl_doorbell.hpp#L1-L77)

**Section sources**
- [sycl_doorbell.hpp:1-77](file://sycl/include/strata/sycl_doorbell.hpp#L1-L77)

### Setup Integration and Configuration Conversion
`sycl/setup_intel.py` is the bridge between Strata’s normal installer and the SYCL backend. It imports upstream `setup.py`, verifies required functions still exist, detects Intel Arc GPUs, finds the built engine, and converts the configuration.

Detection logic:
- Scans `/sys/class/drm` for vendor `0x8086` under `xe` or `i915`.
- Maps PCI device IDs to known Arc models and VRAM sizes.
- Falls back to reading BAR 2 for VRAM aperture on `xe` cards when the ID is unknown.
- Ignores connector entries and integrated GPUs under `i915` without a known discrete Arc ID.

Configuration conversion:
- Removes CUDA/HIP-specific low-RAM flags.
- Adds `--stream-experts` for xe cards; uses a RAM-based host arena for i915 cards.
- Chooses VRAM reserve based on context size and card size.
- Enables KV residency for long contexts when RAM allows it.
- Sets larger prefill chunk sizes for long prompts and high-VRAM cards.
- Writes `backend: sycl`, the container runner as `exe`, and the mounted root path.

Environment handling:
- For i915 cards, disables `STRATA_VERIFY_NO_HOST` and enables DP emulation flags needed because Alchemist lacks native FP64 hardware.
- Passes `STRATA_SYCL_BIN` when the engine is not the AOT default.
- Passes `STRATA_SYCL_ROOT` when the mount root differs from the repository parent.

```mermaid
flowchart TD
  Start(["setup_intel.py.install(argv)"]) --> Detect["Scan /sys/class/drm for Intel Arc"]
  Detect --> Found{"Arc found?"}
  Found -->|No| FailNoGPU["Fail: no Intel Arc"]
  Found -->|Yes| FindEngine["Find build-sycl-aot/strata or build-sycl/strata"]
  FindEngine --> Built{"Engine exists?"}
  Built -->|No| FailNoBuild["Fail: SYCL engine not built"]
  Built -->|Yes| Convert["Convert args, reserve, env, exe"]
  Convert --> Write["Write SYCL config and run script"]
  Write --> End(["Done"])
```

**Diagram sources**
- [setup_intel.py:60-180](file://sycl/setup_intel.py#L60-L180)

**Section sources**
- [setup_intel.py:1-60](file://sycl/setup_intel.py#L1-L60)
- [setup_intel.py:60-180](file://sycl/setup_intel.py#L60-L180)

### Server Wrapper and Telemetry
`sycl/serve/server_intel.py` extends the standard server without editing shared server code.

Added features:
- Intel GPU telemetry fallback when NVML has no usable card.
- Optional model switcher UI backed by an RPC endpoint named `model_switcher`.
- Forwarding of `logprobs` and `top_logprobs` by parsing `LP` lines emitted alongside token lines.
- Serving static switcher CSS/JS under `/sycl-web/`.

Container runner:
- `sycl/serve/strata-sycl.sh` creates a Docker container with `/dev/dri`, mounts the data root at `/work`, forwards relevant environment variables, and sets defaults such as `STRATA_VERIFY_DEVICE_PLAN=1`, `STRATA_VERIFY_NO_HOST=1`, and `STRATA_STAGER_THREADS=12`.

**Section sources**
- [server_intel.py:1-80](file://sycl/serve/server_intel.py#L1-L80)
- [server_intel.py:80-160](file://sycl/serve/server_intel.py#L80-L160)
- [server_intel.py:160-294](file://sycl/serve/server_intel.py#L160-L294)
- [strata-sycl.sh:1-41](file://sycl/serve/strata-sycl.sh#L1-L41)

## Dependency Analysis
The SYCL backend depends on several external systems and internal Strata components.

```mermaid
graph LR
  User["User command"] --> Setup["setup.sh --backend sycl"]
  Setup --> Bridge["sycl/setup_intel.py"]
  Bridge --> SysFS["Linux sysfs<br/>/sys/class/drm"]
  Bridge --> EngineBin["build-sycl-aot/strata or build-sycl/strata"]
  EngineBin --> Runner["sycl/serve/strata-sycl.sh"]
  Runner --> Docker["strata-sycl-dev image"]
  Docker --> OneAPI["oneAPI DPC++, oneMKL, Level Zero"]
  Runner --> DRI["/dev/dri"]
  Runner --> Engine["SYCL strata binary"]
  Engine --> GGUF["GGUF model packs"]
  Engine --> Kernels["SYCL kernels"]
  Engine --> CPUKernels["ggml-cpu native experts"]
```

**Diagram sources**
- [setup_intel.py:60-120](file://sycl/setup_intel.py#L60-L120)
- [strata-sycl.sh:15-41](file://sycl/serve/strata-sycl.sh#L15-L41)
- [CMakeLists.txt:140-220](file://sycl/CMakeLists.txt#L140-L220)

### Coupling Notes
- `setup_intel.py` couples tightly to upstream `setup.py` function names; if those change, installation fails early with a message.
- `strata-sycl.sh` couples to the `strata-sycl-dev` image and the expected `/work` mount layout.
- The SYCL build resolves `.cu` files to `.dp.cpp` migrated copies; missing copies cause a fatal CMake error.
- Device behavior depends strongly on the driver: `xe` vs `i915` changes host memory visibility, FP64 requirements, and safe spin bounds.

**Section sources**
- [setup_intel.py:180-293](file://sycl/setup_intel.py#L180-L293)
- [CMakeLists.txt:40-100](file://sycl/CMakeLists.txt#L40-L100)

## Performance Considerations
### Compared to CUDA/HIP Backends
- The CUDA/HIP engines are unchanged; the SYCL backend is a separate CMake target and off by default.
- Community reports show the SYCL engine outperforming llama.cpp’s SYCL backend on Arc but generally lagging behind NVIDIA Strata performance on comparable RTX hardware.
- Reported decode speeds vary by workload: code drafts well under speculative decoding, prose less so.
- Prompt throughput is often lower than NVIDIA, but the SYCL engine streams experts directly from the GGUF into VRAM rather than keeping every expert in host RAM like the CUDA engine.

### Known Characteristics
- First-start JIT latency: SPIR-V kernels compile lazily; AOT removes this delay.
- FP32 divide rounding matters: without `-cl-fp32-correctly-rounded-divide-sqrt`, quantizer parity breaks significantly.
- Large device allocations may be aliased on some drivers; the guarded allocator retries behind spacers.
- Host-to-GPU flag stores are not visible on the xe driver without special handling; `STRATA_VERIFY_NO_HOST=1` is the default for xe cards.
- On i915 Alchemist cards, pinned host allocations above a few GB can fail, so experts are loaded through a RAM arena instead of streamed.

[No sources needed since this section provides general guidance derived from multiple referenced sections]

## Troubleshooting Guide

### Common Installation Problems
| Symptom | Likely Cause | Fix |
|---|---|---|
| `externally-managed-environment` when running `python3 sycl/setup_intel.py` directly | Ubuntu Python protects system packages | Use `./setup.sh --backend sycl`; do not call the wrapper manually. |
| No Intel Arc found | Missing `xe`/`i915` driver or wrong user group | Install the Intel GPU driver and add the user to `docker,render`. |
| Engine not built | Missing AOT or JIT binary | Build through Docker or natively as documented. |
| Windows setup stops | SYCL backend is Linux-only today | Use WSL2 or Linux; native Windows build is not yet supported. |
| AOT build fails | Missing `ocloc` | Install Intel’s `intel-ocloc` package or build without AOT. |

### Runtime Problems
| Symptom | Explanation | Action |
|---|---|---|
| Persistent JIT cache crashes on Xe2 | `SYCL_CACHE_PERSISTENT` segfaults during first compile | Set `SYCL_CACHE_PERSISTENT=0`. |
| NaN logits or stalled ring waits on xe cards | Host-flag stores are not visible to the GPU | Keep `STRATA_VERIFY_NO_HOST=1`; override via config `env` if needed. |
| Alchemist card refuses double kernels | i915 lacks FP64 hardware | Enable DP emulation flags; the setup bridge sets them automatically for i915. |
| Large device allocation behaves wrongly | Page aliasing on some xe drivers | The guarded allocator handles this automatically; logs warn about moves. |
| Two-card setup does not split devices | Default selector points to one card | Export `ONEAPI_DEVICE_SELECTOR=level_zero:*` and use `--layer-split`. |
| Model request exceeds VRAM | xe driver evicts buffers until the machine stalls | Compute KV size and leave ~1.5 GB headroom; do not ask for more than fits. |

### Debugging Approaches
- Use `sycl-ls` to list SYCL devices and confirm the Arc appears.
- Run the probe utilities under `sycl/probe/` to measure GEMM launch costs and shape sensitivity.
- Inspect engine stderr from `strata-sycl.sh`; it captures container stderr.
- Use the web app’s telemetry tab; on Intel hardware it falls back to the Xe reader when NVML is unavailable.
- For parity issues, compare against the CUDA engine’s greedy output, which is verified byte-identical across backends.

**Section sources**
- [INTEL_ARC.md:120-169](file://docs/INTEL_ARC.md#L120-L169)
- [INTEL.md:40-120](file://docs/INTEL.md#L40-L120)
- [sycl_queue.hpp:60-120](file://sycl/include/strata/sycl_queue.hpp#L60-L120)
- [sycl_doorbell.hpp:30-77](file://sycl/include/strata/sycl_doorbell.hpp#L30-L77)

## Conclusion
The Intel SYCL backend is a careful, file-mirrored port of Strata’s own engine to SYCL. It keeps upstream changes clean, integrates with setup and the standard server, and adapts to real Intel driver quirks such as host memory visibility, FP64 emulation, page aliasing, and cache behavior. It is experimental because it relies on community-reported Arc results rather than maintainer-owned hardware.

For production use today, prefer the NVIDIA or AMD backends when available. Use the SYCL backend when targeting Intel Arc hardware and accepting experimental stability, driver-specific tuning, and performance that varies by model, context size, and workload type.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### OneStep Summary: Setup and Run
1. Install Docker and the Intel GPU driver.
2. Build the dev image once: `docker build -t strata-sycl-dev sycl/tools`.
3. Build the engine: B-series uses AOT; A-series uses JIT.
4. Run `./setup.sh --backend sycl` with your usual model/context/port options.
5. Start the model using the generated run script or `sycl/serve/server_intel.py`.

**Section sources**
- [INTEL_ARC.md:80-140](file://docs/INTEL_ARC.md#L80-L140)
- [INTEL.md:60-120](file://docs/INTEL.md#L60-L120)
- [build.sh:1-12](file://sycl/tools/build.sh#L1-L12)

### Migration Guidance: Switching Between Backends
| Aspect | CUDA/NVIDIA | HIP/AMD | SYCL/Intel Arc |
|---|---|---|---|
| Build target | CUDA engine | HIP engine | Separate SYCL CMake project |
| Default | Usually enabled | Off by default | Off by default |
| Binary location | Top-level build | HIP build tree | `build-sycl-aot/strata` or `build-sycl/strata` |
| Container | Not required for normal build | Not required for normal build | `strata-sycl-dev` image for setup flow |
| Expert placement | Experts held in RAM | Varies by implementation | Streamed from GGUF into VRAM (xe); RAM arena (i915) |
| Context sizing | Depends on model/backend | Depends on model/backend | ~20 KiB per token for attention heads; plan carefully |
| Known driver caveats | NVIDIA ecosystem maturity | ROCm-specific notes | xe/i915 differences, FP64 emulation, persistent cache |
| Swap strategy | Change `--backend` and rebuild | Change `--backend` and rebuild | Ensure SYCL engine is built before switching |

[No sources needed since this table synthesizes previously documented behavior]