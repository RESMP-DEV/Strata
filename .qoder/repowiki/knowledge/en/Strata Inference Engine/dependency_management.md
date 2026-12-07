## Approach

Strata is a mixed C++20/CUDA/HIP/SYCL engine with a Python setup/serve layer. Third-party dependencies are managed through three parallel mechanisms:

1. **Python packages** — pinned in `requirements.txt` and installed into `.venv` by `setup.py`.
2. **C++/CUDA third-party code** — vendored under `third_party/ggml/` (a pinned ggml snapshot).
3. **Model artifacts** — downloaded from Hugging Face or ModelScope at pinned repository revisions, verified via SHA-256.

There is no `go.mod`, `package.json`, Poetry, or Cargo manifest; the project has no Go/JS/Rust dependency graph.

## Key Files

| File | Role |
|---|---|
| `requirements.txt` | Single source of truth for all pip-installed Python packages, including transitive deps (`markupsafe`, `certifi`, `charset-normalizer`, `idna`, `urllib3`, `colorama`) pinned to exact versions. |
| `setup.py` | Orchestrates everything: installs `.venv` packages, downloads prebuilt engines, fetches models, patches llama.cpp, and pulls NVIDIA CUDA runtime/cuBLAS wheels. |
| `third_party/ggml/VERSION.txt` | Pins the vendored ggml commit (`3cf03257f219afbe7334045ff7c6a06ac68c627d`). |
| `CMakeLists.txt` | Declares C++/CUDA/HIP build options (backends, ISA floors, MMQ kernels) but does not pull external CMake packages — only the local `third_party/ggml` tree. |
| `Dockerfile` | Freezes the container base image (`nvidia/cuda:13.0.0-devel-ubuntu24.04`) and compiles the engine inside the image. |
| `docker-entrypoint.sh` | Passes env-driven setup choices into the image. |
| `sycl/setup_intel.py` | Intel SYCL port's own setup script (separate from the main `setup.py`). |

## Conventions Observed

### Python dependencies
- Every package in `requirements.txt` uses `==` pinning (e.g. `numpy==2.5.3`, `jinja2==3.1.6`, `regex==2026.9.10`).
- `numpy` is conditionally pinned per Python version: `>= "3.12" → 2.5.3`, `== "3.11" → 2.4.6`, `< "3.11" → 2.2.6`. This is the only use of environment markers in the file.
- Transitive dependencies are explicitly re-pinned in the same file so that an install produces the same graph regardless of pip index state.
- `setup.py::pip_install()` installs into `.venv` using `--disable-pip-version-check` and writes a stamp file `.strata-pip.json` so subsequent runs skip reinstall when the requirements list is unchanged. It also pins `cmake==4.4.3` and `ninja==1.13.2` as build tools pulled alongside user packages.
- There is no private PyPI registry configured; all packages come from the default PyPI index.

### C++/CUDA dependencies
- The only external C++ dependency is the vendored `third_party/ggml` tree. Its commit hash is stored in both `third_party/ggml/VERSION.txt` and referenced from `setup.py` as `LLAMA_CPP_COMMIT = "3cf03257f219afbe7334045ff7c6a06ac68c627d"`, which is used to download the matching `llama.cpp` zip when patching/building. The vendor directory contains only `VERSION.txt` and `ggml-common.h`; the rest of ggml is fetched on demand by the build.
- Build-time toolchain selection is done via `CMakeLists.txt` options (`STRATA_ENABLE_CUDA`, `STRATA_ENABLE_HIP`, `STRATA_HIP_GFX906`, `STRATA_ENABLE_SYCL`, `STRATA_ISA_FLOOR`, `STRATA_PORTABLE`), not via a dependency manager. Backends are mutually exclusive (enforced by `message(FATAL_ERROR ...)` checks).
- No Conan, vcpkg, FetchContent, or git submodule is used.

### Model/artifact downloading
- `setup.py` defines `HF_REVISIONS`, a dict mapping Hugging Face repo names to exact 40-char commit SHAs (e.g. `"ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF": "ed59f92082b1e93c0e96d60a8b11aab089b52f09"`). These are resolved via `hf(repo)` which constructs `https://huggingface.co/<repo>/resolve/<sha>/<path>`.
- A mirror path `hf_endpoint()` respects `HF_ENDPOINT` (for mirrors like `hf-mirror.com`); ModelScope is reachable via `MODELSCOPE_ENDPOINT` and used only when explicitly requested (`--source modelscope` / `STRATA_SOURCE=modelscope`).
- When ModelScope is used, files are checked against the SHA-256 published by ModelScope's API (`ms_meta()`). For MTP tensors, `tools/mtp_fetch.py` verifies hashes against the pinned checkpoint's own hashes.
- If a pinned revision is gone, `download()` falls back to the repository's current `main` branch (via `hf_unpinned()`) with a warning — this is the only case where non-deterministic resolution occurs.

### Containerization
- `Dockerfile` pins the base image to `nvidia/cuda:13.0.0-devel-ubuntu24.04` and hardcodes `ARG CUDA_ARCHITECTURES=75;80;86;89;120` (RTX 20/30/40/50 plus A-series). The comment says to narrow the set per card.
- Engine compilation happens inside the image, so the resulting container ships a fat binary with cubins for every listed architecture; runtime selects the matching one.

### NVIDIA CUDA libraries
- `setup.py::pip_cuda_libs()` installs NVIDIA's cuBLAS and CUDA runtime from pip wheels (`nvidia/cu13` or `nvidia/cu12`) rather than relying on a system toolkit. CUDA 13 is the default; CUDA 12 wheels are available for the experimental engine.

## Rules Enforced by the Code

1. **Pinned Python packages**: `requirements.txt` uses exact `==` pins for every entry (including transitive deps); `setup.py` reads this file as the single source of truth for pip installs.
2. **Pinned model sources**: Hugging Face repos are resolved at fixed commit SHAs via `HF_REVISIONS`; unpinned access is only a fallback when the pinned revision disappears.
3. **SHA-256 verification**: Files fetched from ModelScope are validated against the SHA-256 published by its API; MTP tensor files are validated against hashes embedded in the pinned checkpoint.
4. **Mutually exclusive backends**: `CMakeLists.txt` enforces that exactly one of `STRATA_ENABLE_CUDA`, `STRATA_ENABLE_HIP`/`STRATA_HIP_GFX906`, or `STRATA_ENABLE_SYCL` is active, raising `FATAL_ERROR` otherwise.
5. **ISA floor validation**: `STRATA_ISA_FLOOR` must be empty, `avx`, or `none`; it cannot be combined with `STRATA_PORTABLE`.
6. **Vendored ggml commit**: The commit in `third_party/ggml/VERSION.txt` must match `LLAMA_CPP_COMMIT` in `setup.py`.
7. **Container base image pinned**: `Dockerfile` fixes `FROM nvidia/cuda:13.0.0-devel-ubuntu24.04`.
8. **No private registries**: All PyPI packages and HF/ModelScope URLs are public; no `.netrc`, `PIP_INDEX_URL`, or private registry configuration exists in the repository.