## Overview

Strata has no centralized, structured logging framework. Logging is split along language boundaries:

- **Python side** (`serve/`, `scripts/`, some `tools/`): uses the standard library `logging` module with per-module loggers created via `logging.getLogger(__name__)`. No custom formatter, handler, or level configuration is introduced by Strata itself — output goes to stderr via the default root handler.
- **C++ core and kernels** (`src/`, `include/strata/`, `sycl/`): uses raw `std::fprintf(stderr, ...)` calls (and a few `printf`/`snprintf` on `stderr`) for diagnostic and debug traces. There is no spdlog, LOG_ macro, structlog, loguru, or any other logging abstraction in the C++ codebase. Output is unstructured text written directly to stderr.

No cross-cutting sink, rotation, JSON serialization, or log-level policy is implemented in this repository.

## Key Files

- `serve/frontend.py` — the only production server file that imports `logging` and defines a module logger:
  - Line 19: `import logging`
  - Line 31: `LOGGER = logging.getLogger(__name__)`
- `src/prefill/prefill.cpp` — heavy user of `std::fprintf(stderr, ...)` for prefill diagnostics, expert staging stats, trace output gated by `STRATA_TRACE`, and various `STRATA_*` feature flags.
- Other C++ files using `std::fprintf(stderr, ...)`: `src/core/kv_file_store_test.cpp`, `src/core/kv_mooncake_store_test.cpp`, `src/core/kv_tier_session_test.cpp`, `src/core/kv_coordinator_test.cpp`, `src/core/kv_failure_injection_test.cpp`, `src/program/generate.cpp`, `src/core/verify.cpp`, `src/spec/confidence_varlen_test.cpp`, `src/deepseek/geometry_test.cpp`, `src/program/split_ring_test.cpp`, `src/program/draft_kv_plan_test.cpp`, `src/program/batch_groups_test.cpp`, `src/program/conv_cache_test.cpp`, `src/qwen35/q36ref.cu`, `src/qwen35/q36_engine.cu`, `src/prefill/mmq_kq_loader.cpp`, `src/prefill/mmq_expert_bench.cpp`, plus many CUDA `.cu` sources used as parity/benchmark harnesses.
- `tools/vision/strata_vision.cpp` — uses `LOG_` from an upstream patch context; not part of Strata's own code path.
- `setup.py`, `scripts/strata.py`, `tools/strix_watch.py` — use `logging` at the top level for CLI/tool output.

## Architecture and Conventions

### Python

- Each module that needs logs creates a logger via `logging.getLogger(__name__)` (observed in `serve/frontend.py`).
- No application-wide `basicConfig`, handler attachment, formatter, or level override is present in the server entry points examined; logs therefore follow the default Python logging behaviour (level WARNING and above, emitted to stderr).
- Logs are plain strings — no structured fields, no correlation IDs, no request-scoped context attached to log records.

### C++ / CUDA

- Diagnostics are emitted directly to `stderr` via `std::fprintf`. Messages commonly begin with a fixed prefix such as `"prefill:"`, `"strata:"`, `"strata dbg:"`, `"strata pf-step:"`, `"cpu gate:"`, `"route override:"`, making them grep-able but not machine-parsed.
- Many diagnostic paths are gated by environment variables rather than log levels:
  - `STRATA_TRACE` gates detailed prompt-chunk tracing in `src/prefill/prefill.cpp`.
  - `STRATA_MMQ_DIRECT=1`, `STRATA_MMQ_GROUP_SORT=1`, `STRATA_PF_FUSED=1`, `STRATA_HC_UPMIX_CHECK`, `STRATA_CVEC_FUSE_CHECK` toggle specific diagnostic branches.
- No central initialization function configures sinks or verbosity; enabling verbose output means rebuilding or setting these env vars at runtime.

## Conventions and Constraints

- **Observed convention:** Python modules that log use `LOGGER = logging.getLogger(__name__)` rather than calling `logging.info(...)` against the root logger.
- **Observed convention:** C++ diagnostics write to `stderr` with human-readable prefixes (`prefill:`, `strata:`) instead of using a logger abstraction.
- **Observed constraint:** Verbose C++ output is opt-in through environment variables (`STRATA_TRACE`, `STRATA_*` flags); there is no runtime-configurable log level.
- **Constraint enforced by the code:** The C++ codebase does not depend on spdlog or any third-party logging library — all diagnostics are direct `stdio` calls. Adding a new logging subsystem would require touching every call site since there is no wrapper API.
- **No structured-log contract exists:** Neither the Python nor C++ paths attach structured fields (request id, session id, layer index, timing) to log records; downstream consumers must parse free-form text.