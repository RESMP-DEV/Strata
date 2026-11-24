# Configuration System

## What system/approach is used

Strata has no dedicated configuration framework. Runtime settings are persisted as **per-model JSON files** (`strata-<model>.json`) and overriden at process start by **shell/environment variables**. Two layers coexist:

1. **Run config (persistent)** — a `strata-<family>-<size>.json` file in the installation root (or `/data/config/` under Docker) that records every setup choice: engine executable, `args` list, `host`, `port`, `api_key`, `cors_origins`, `trusted_origins`, `allowed_hosts`, `mcp_servers`, `before_load`, `vision`, sampling defaults, `lazy_load`, `idle_unload_s`, `engine_silence_s`, `vram_reserve_mib`, etc.
2. **Process-level overrides** — environment variables read directly from `os.environ` in `setup.py` and `docker-entrypoint.sh`. There is no env-file loader; `.env` files are not consumed.

The web server exposes a subset of the run config through an HTTP API (`GET /config`, `POST /config`) backed by `serve/runconfig.py`, which validates and mutates only the keys declared in its `EDITABLE` registry.

## Key files and packages

| File | Role |
|---|---|
| `serve/runconfig.py` | Schema for editable runtime keys, validation (`check`), deep-copy mutation (`apply`), atomic save with `.bak`, load with UTF-8-BOM support, and the `view()` serializer returned by `/config`. |
| `serve/server.py` | Loads the model's `strata-*.json` at startup, mounts `GET /config` and `POST /config` endpoints that delegate to `runconfig.view` / `runconfig.apply` / `runconfig.save`. |
| `setup.py` | Owns creation/upgrading/migration of `strata-*.json`; reads environment-driven switches; writes the final config via `write_config()`. |
| `docker-entrypoint.sh` | Translates container env vars into `setup.py --setup` flags and resolves which `strata-<tag>.json` to symlink into `/opt/strata/`. |
| `CMakeLists.txt` | Source of truth for the C++ engine version string, read by `source_version()` / `engine_version()` during config upgrade. |

## Architecture and conventions

### File layout

- A Strata installation may contain multiple configs matching `strata-*.json` in the root folder. `setup.py/model_config_files` explicitly excludes sibling files ending in `.shared-settings.json` (the web UI's per-model chat settings).
- Only files that parse as a JSON object with both an `exe` string and an `args` list are treated as a model run config; malformed files are skipped with a warning rather than aborting.
- The Docker image stores persistent configs under `$STRATA_DATA/config/` (default `/data/config/`). The entrypoint symlinks the active one as `/opt/strata/strata-<tag>.json` so `setup.py` finds it without touching the volume path.
- On write, `runconfig.save(path)` copies the current file to `<path>.bak`, writes the new content to a temporary `<path>.tmp`, then calls `os.replace(tmp, path)` — an atomic swap on POSIX.

### Config schema

`serve/runconfig.py` declares the editable surface as a list of `(key, kind, help)` tuples:

- Scalar kinds: `bool`, `int>=0`, `num>=0`, `names` (comma-separated strings).
- Enumerated kinds: `("enum", [choices])`.
- Nested paths: `("sampling", rule)` where rule is `num>=0`, `0<x<=1`, or `0<=x<=1`.
- Engine args: `("arg", "--flag-name")` — values are injected into the `args` list as `"--flag", value` pairs.

Validation rules (in `check`):
- Unknown keys raise `ValueError` — only keys listed in `EDITABLE` can be changed via the Settings view.
- `lazy_load=True` is rejected when the model has `vision` enabled (lazy loading is text-only).
- `names` values are split on commas, trimmed, and each name must be non-empty and ≤ 128 chars.
- Sampling sub-keys have tighter ranges than plain numbers (e.g. `top_p` must be strictly between 0 and 1).

Mutation (in `apply`): every change is validated first, then applied to a deep copy of the config. Keys set to `None` are removed (restoring their default). Partially invalid payloads do not mutate the config.

### Layering order

The effective configuration is layered from most-specific to least-specific:

1. CLI arguments passed to `python -m serve.server` (`--engine`, `--config`, `--port`, `--mcp-config`).
2. Values written into the `strata-<model>.json` `args` list (e.g. `--max-context`, `--gpu`, `--kv`, `--prefill`, `--mtp`).
3. Top-level fields in the same JSON (`host`, `port`, `api_key`, `cors_origins`, `trusted_origins`, `allowed_hosts`, `mcp_servers`, `before_load`, `vision`, sampling defaults, `lazy_load`, `idle_unload_s`, `engine_silence_s`, `vram_reserve_mib`).
4. Environment variables read by `setup.py` and `docker-entrypoint.sh` (see below).
5. Hard-coded defaults inside `setup.py`.

### Environment variables

All environment-driven switches are read from `os.environ` directly in `setup.py` (no shared module):

| Variable | Meaning |
|---|---|
| `HF_ENDPOINT` | Hugging Face mirror host (default `https://huggingface.co`). |
| `MODELSCOPE_ENDPOINT` | ModelScope mirror host (default `https://www.modelscope.cn`). |
| `STRATA_SOURCE` | Force download source: `auto`, `modelscope`, or `huggingface`. |
| `STRATA_DETERMINISTIC_IQ` | Patches IQ2_XS quantization weights for determinism. |
| `STRATA_TOKEN_IMATRIX` | Adds `--token-file` input to `llama-imatrix`. |
| `STRATA_EXACT_COPY` | Enables complete tensor-type override recipe. |
| `STRATA_ISA_FLOOR` | Forces minimum CPU ISA (`avx` or `none`). |
| `STRATA_EXPERIMENTAL_SM60=1` | Admits Pascal/Volta cards behind experimental CUDA 12.9 build. |
| `STRATA_NVCC=<path>` | Overrides NVCC location. |
| `STRATA_ROCM_VERSION` | Pins exact ROCm version (bypasses lookup). |
| `STRATA_ROCM_INDEX` | Overrides ROCm index selection. |
| `STRATA_EXPERIMENTAL_GFX1103=1` | Opt-in AMD iGPU support. |

Docker entrypoint translates these env vars into positional `setup.py` flags: `FAMILY`, `MODEL`, `CONTEXT`, `VISION`, `HOST`, `PORT`, `API_KEY`, `KV`, `GPUS`, `GPU`, `LAYER_SPLIT`, `LOW_RAM`, `GGUF_DIR`, `RESIDENT_BUDGET_GIB`, `KV_STREAMING`, `CONFIG`.

### Config discovery and precedence

`setup.py/previous_config` scans other known Strata installations for the newest readable `strata-*.json` and reuses its answers (family, size, context, KV, vision, network, GPU) when a fresh install has none locally. It skips unreadable files with a warning.

During update, `upgrade_config` migrates legacy options (e.g. `--prefill 2048` → `--prefill auto` in engine ≥ 0.1.13, dropping `--kv-resident` on WSL).

Calibration results are keyed by `hardware_key(cfg)` — a fingerprint of GPU(s), VRAM sum, CPU, RAM, model name, context length, and images setting — so calibration runs persist across reinstalls but are not reused across different hardware.

## Conventions and constraints

- **Persistent format**: Run configs are plain JSON objects with `exe` and `args` required; all other fields are optional. Files are loaded with `utf-8-sig` encoding to tolerate BOMs.
- **Atomic persistence**: `runconfig.save` always writes to a temp file and uses `os.replace` to atomically replace the target; the previous version is preserved as `<name>.bak`.
- **Editable surface is closed**: Only keys registered in `serve/runconfig.py::EDITABLE` can be mutated through the web Settings view; arbitrary keys cannot be injected this way.
- **Defaults come from code, not a central defaults file**: Each field's default is either hard-coded in `setup.py`/`docker-entrypoint.sh` or inferred from the running platform (e.g. VRAM reserve, GPU selection, ROCm index).
- **No hierarchical config merging**: Unlike many frameworks, there is no YAML/TOML/env-file merge layer. Environment variables are read directly at the point of use in `setup.py`; they do not flow through the run config.
- **Per-model isolation**: Multiple models coexist via distinct `strata-<family>-<size>.json` files; the web server loads the one selected by the user, and `GET /config` returns the currently mounted file's name plus the editable key/value pairs.
- **Backward compatibility**: `upgrade_config` and `choices_from_config` handle older config shapes (e.g. missing `exe`/`args`, old prefill mode, WSL-specific flags) rather than rejecting them.