## Overview

Strata is a C++/CUDA/HIP/SYCL inference engine with a Python server. Its build system has two complementary paths:

1. **Native compilation** via `CMakeLists.txt` (with an AMD HIP shim in `cmake/hip_backend.cmake`) — used by the Docker image and by developers who opt into `--build`.
2. **End-user installer** via `setup.py` — downloads prebuilt engines from Hugging Face when one matches the host, otherwise invokes the CMake path.

A thin `justfile` entrypoint delegates to `scripts/strata.py`, which orchestrates lint/format/tests and quality gates.

## Key Files

- `CMakeLists.txt` — top-level CMake project (`project(strata VERSION 0.1.45 LANGUAGES CXX)`, C++20). Declares all backends, optional kernels, tests, and MSVC PDB emission.
- `cmake/hip_backend.cmake` — maps CUDA targets to HIP (gfx906 wave64 compat layer); also brings in ROCm toolchain flags.
- `setup.py` (~5800 lines) — user-facing installer: hardware probe, prebuilt-engine download, CMake invocation, model download, run-script generation.
- `Dockerfile` — builds inside `nvidia/cuda:13.0.0-devel-ubuntu24.04`; pins `CUDA_ARCHITECTURES=75;80;86;89;120` at build time and writes a `BUILD.json` manifest.
- `docker-entrypoint.sh` — translates env vars (`FAMILY`, `MODEL`, `GPUS`, `GPU`, `LAYER_SPLIT`, `LOW_RAM`, etc.) into `setup.py --setup` arguments.
- `setup.sh` — Linux bootstrap that installs Python 3.10+ (optionally via `uv` on NixOS), creates `.venv`, and execs `python setup.py`.
- `justfile` — default task runs `scripts/strata.py`; `quality` task runs the full quality gate.
- `requirements.txt` — Python dependencies installed by Docker and setup.
- `sycl/CMakeLists.txt` — separate CMake project for the Intel Arc SYCL port; invoked via `-DSTRATA_ENABLE_SYCL=ON`.

## Architecture and Conventions

### Backend selection (mutually exclusive)

The root `CMakeLists.txt` enforces a strict backend matrix through `message(FATAL_ERROR ...)` checks:

| Option | Meaning | Mutually exclusive with |
|---|---|---|
| `STRATA_ENABLE_CUDA` | NVIDIA CUDA build | `STRATA_ENABLE_HIP` (unless `STRATA_HIP_GFX906`) |
| `STRATA_ENABLE_HIP` | AMD HIP wave32 build (gfx1100/gfx1201) | `STRATA_ENABLE_CUDA` |
| `STRATA_HIP_GFX906` | CUDA sources compiled as HIP gfx906 wave64 compat | `STRATA_ENABLE_HIP` and `STRATA_ENABLE_SYCL` |
| `STRATA_ENABLE_SYCL` | Entirely separate SYCL subproject under `sycl/` | All of the above |

When `STRATA_ENABLE_SYCL=ON`, the top-level CMake returns immediately after adding the `sycl/` subdirectory.

### Compute capability enforcement

The CMake guard rejects any `CMAKE_CUDA_ARCHITECTURES` whose base value is below 75 (sm_75 / RTX 20) unless `-DSTRATA_EXPERIMENTAL_SM60=ON`. Even the experimental path refuses `< sm_60`. The intent is documented in the file header: "silently building for a pre-Ampere arch would produce a binary that runs and is wrong about its own performance".

### Versioning

- C++ engine version is set once in `CMakeLists.txt`: `VERSION 0.1.45` and exposed at runtime via `STRATA_VERSION` compile definition.
- `setup.py` computes `source_version()` from the git tree hash and writes it into `engine/BUILD.json` (alongside `source`, `archs`, `cuda_dirs`, and per-source SHA hashes). This manifest drives whether a locally built engine is considered current or needs rebuilding.

### Prebuilt vs. local build

`setup.py` first tries to download a ready-made Strata engine wheel/tarball matching the detected GPU and OS. If none fits, it asks the user to install build tools and then calls `setup.cmake_build(...)` which forwards to `cmake -S . -B build <flags>` using the same flag set the Dockerfile uses (`-DSTRATA_ENABLE_CUDA=ON`, `-DCMAKE_CUDA_ARCHITECTURES=...`).

### Optional kernel features (build-time switches)

Many kernel variants are toggled via CMake options so they can be omitted from the binary:

- `STRATA_MMQ_KQUANTS` (on by default) — Unsloth Q4_K/Q5_K/Q5_1/Q6_K expert kernels.
- `STRATA_Q6K_EXPERTS` (on by default) — Q6_K gate/up grouped experts.
- `STRATA_MMQ_TAB` (off by default) — pointer-table MMQ prompt path, ~37 MiB VRAM per GPU.
- `STRATA_PREFILL_MMQ` — GGML MMQ prefill path (HIP only).
- `STRATA_ORCA_Q4KS_MMQ` — OrcaRouter Q4_K_S instance.
- `STRATA_NATIVE_EXPERTS` — ggml-cpu native IQ expert support.

These map directly to `add_compile_definitions(STRATA_*=1)` and conditional `target_sources` blocks deeper in the CMake file.

### Portable and older-CPU builds

- `STRATA_PORTABLE=ON` — AVX2 baseline, static MSVC runtime (Windows), no compiler needed at runtime.
- `STRATA_ISA_FLOOR` — experimental floor: empty (AVX2), `avx` (Sandy/Ivy Bridge), or `none` (SSE4.2 + POPCNT). Conflicts with `STRATA_PORTABLE`.

### Tests

- C++ unit tests live in `tests/` and are gated by `STRATA_BUILD_TESTS` (auto-detected if `tests/CMakeLists.txt` exists).
- Standalone conversation-cache tests are built separately via `STRATA_BUILD_CONVERSATION_TESTS`.
- Python tests live alongside modules under `serve/test_*.py` and `tools/test_*.py`, invoked by `scripts/strata.py`.

### Containerization

The Dockerfile compiles the engine during `docker build` (no GPU available), producing a fat binary with cubins for every listed architecture. Runtime artifacts copied into the image are only `engine/strata` (and optionally `engine/strata-vision`); the `build/` and `build-vision/` CMake trees are deleted before the final image commit. A `/data` volume persists models, packs, MTP layers, and the installation config.

Env-driven configuration in `docker-entrypoint.sh` maps container environment variables (`FAMILY`, `MODEL`, `CONTEXT`, `VISION`, `KV`, `GPUS`, `GPU`, `LAYER_SPLIT`, `LOW_RAM`, `GGUF_DIR`, `RESIDENT_BUDGET_GIB`, `KV_STREAMING`, `CONFIG`, `REINSTALL`, `API_KEY`, `HOST`, `PORT`) into positional arguments for `setup.py --setup` and subsequent execution.

### Quality gates

`justfile` exposes two tasks:
- `default` → `python3 scripts/strata.py`
- `quality` → `python3 scripts/strata.py quality`

The `scripts/strata.py` script (invoked by both) is the single entry point for repository-quality operations: structure checks, plugin contract checks, DeepSeek contract checks, script tests, ruff lint/format, and whitespace validation.

## Conventions and Constraints

- **Only one accelerator backend may be enabled.** Enforced by `message(FATAL_ERROR ...)` pairs: `STRATA_ENABLE_CUDA` vs `STRATA_ENABLE_HIP`, `STRATA_HIP_GFX906` vs `STRATA_ENABLE_HIP`, and `STRATA_ENABLE_SYCL` vs either of them.
- **CUDA compute capability ≥ 7.5 is required** (RTX 20 class or newer) unless `-DSTRATA_EXPERIMENTAL_SM60=ON`, which itself requires compute ≥ 6.0. Enforced by per-arch `if(_base LESS 75 ...)` and `if(_base LESS 60 ...)` guards in `CMakeLists.txt`.
- **STRATA_ISA_FLOOR must be one of the three allowed values** (`""`, `avx`, `none`). Enforced by the `set_property(CACHE STRATA_ISA_FLOOR PROPERTY STRINGS ...)` plus `message(FATAL_ERROR ...)` check.
- **STRATA_ISA_FLOOR and STRATA_PORTABLE exclude each other** — enforced by a `message(FATAL_ERROR ...)` early in `CMakeLists.txt`.
- **SYCL is a completely separate project** — enabling it makes the top-level CMake `return()`, so nothing below is configured.
- **MMQ prefill requires HIP** — `STRATA_PREFILL_MMQ AND NOT STRATA_ENABLE_HIP` triggers `message(FATAL_ERROR ...)`.
- **Version string is defined exactly once** in `CMakeLists.txt` via `add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")`.
- **MSVC Release builds emit PDBs beside the executable** (`/Zi` + `/DEBUG /OPT:REF /OPT:ICF`) so minidumps map back to source lines.
- **Docker image base is pinned** to `nvidia/cuda:13.0.0-devel-ubuntu24.04`; the Dockerfile overrides `CMAKE_CUDA_COMPILER` to use the toolkit's `nvcc` and hardcodes `CUDA_ARCHITECTURES=75;80;86;89;120` at build time.
- **Container lifecycle**: `STRATA_EXECV=1` causes `setup.py` to replace itself with the server process (PID 1) so `docker stop` SIGTERM reaches it; the `HEALTHCHECK` polls `/health` with a generous `--start-period=600s` because model load takes 1–3 minutes.