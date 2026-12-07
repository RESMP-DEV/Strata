## Overview

Strata is a hybrid Python/C++ inference engine. Error handling differs by layer:

- **Python HTTP server** (`serve/`) uses structured exception types per API surface, `try/except` blocks with explicit re-wrapping, and the stdlib `http.server` (no web framework).
- **C++ core/kernels** use `std::exception` subclasses (`runtime_error`, `invalid_argument`, `logic_error`) thrown from I/O, plugin loading, and validation; most call sites catch broadly as `std::exception`.
- There is no centralized error-code enum, no `Result<T,E>` type, and no panic/recover pattern.

## Python Layer — Serve API

### Exception Types

| Module | Type | Meaning |
|---|---|---|
| `serve/responses.py` | `ResponsesError(ValueError)` | Structured Responses-API request errors; carries `param`, `code`, `status`, `kind` and a `body()` serializing to OpenAI's `{"error": {"message", "type", "param", "code"}}` shape via `error_body()`. |
| `serve/structured.py` | `StructuredOutputError(RuntimeError)` | JSON-schema validation failure for structured output; caught at the HTTP handler and turned into a 400 response. |
| `serve/mcp.py` | `McpError(RuntimeError)` base class, plus `McpTimeout`, `McpCancelled` | MCP tool-call failures: timeout, cancellation, or downstream server error. Tool results are converted to text starting with `"error:"` so the model can react rather than the chat breaking. |
| `serve/server.py` | Internal helpers raise plain `ValueError` / `OSError` / `RuntimeError` | Image-loading, subprocess launch, vision encoder startup, VRAM reservation, and session-file errors are wrapped into user-facing `ValueError`s with human-readable messages. |

### Central Request Handler

In `serve/server.py`, the main request dispatch catches exceptions in two places:

1. `except ValueError as e:` → returns HTTP 400 with `error(e.status, str(e))` (the generic request-error body used by both Chat Completions and Responses). This covers image parsing, prompt validation, structured-output validation, etc.
2. `except SessionRefused as e:` → returns an error body enriched with `e.kind` and optionally `e.published`, preserving the kind field for clients.
3. `except ResponsesError as e:` → same path but also copies `e.kind` and `e.published` into the error dict.

This is the closest thing to a global error-to-HTTP mapping: every uncaught `ValueError` in a request becomes 400, every `SessionRefused` preserves its kind, and every `ResponsesError` emits the Responses-format envelope.

### Localized Wrapping

The codebase consistently wraps low-level IO/runtime failures into domain-specific `ValueError`s with context, then lets the central handler map them to 400:

- `popen()` (line ~80): wraps `subprocess.Popen` `OSError`; on Windows `winerror` 4551/1260 it raises a detailed `OSError` explaining Smart App Control.
- `ImageSource.read()` / `download()` (lines ~2408, ~2423): wrap `OSError` / `HTTPException` into `ValueError("the image could not be read ...")`.
- `PIL.Image.open()` (line ~2460): catches any `Exception` and raises `ValueError("the image could not be read ({e})")`.
- Vision encoder `_readline` calls (lines ~2334, ~2500): catch `RuntimeError` during startup/encode, set `self.stopped = True`, and re-raise as `ValueError(str(e))`.
- VRAM reservation (line ~3343): catches `ValueError` from the engine's `vram()` call, logs a warning, and proceeds anyway — the image encoder starts without holding expert-cache memory.

### Graceful Degradation

- Missing optional dependencies are handled with `ImportError` inside functions (e.g., `jsonschema_modules()` in `structured.py` lazily imports `jsonschema`; if absent, only basic `json_object` validation runs).
- `psutil` usage (lines ~2055, ~2070) is wrapped in bare `except Exception` with `# noqa: BLE001` comments explicitly noting that telemetry failures must not decide anything.
- MCP server startup failure is logged and the server is omitted from the tool list; runtime failures become `"error:"` prefixed text results.

## C++ Layer — Core & Plugins

### Standard Exceptions

C++ code throws standard-library exceptions rather than custom types:

- `src/runtime/accelerator_plugin.cpp`: `std::runtime_error` for missing symbols, ABI mismatch, empty return values, failed library load, failed `create()`; `std::invalid_argument` for null/zero inputs and empty paths; `std::logic_error` when the router pointer is null.
- `src/artifact/gguf_reader.cpp`, `src/artifact/dequant.cpp`, `src/runtime/plugin_probe_main.cpp`, `src/program/generate.cpp`: top-level `main()`/entry points catch `const std::exception& e` and print `e.what()` to stderr, returning non-zero exit codes.

### Catching Convention

Call sites catch broadly as `catch (const std::exception& e)`, then either:
- Set an `err` string and return false (validation helpers in `src/program/generate.cpp`).
- Print `e.what()` and return a status code (CLI tools).
- Log via `std::printf("ERROR: %s\n", e.what())` and return 1 (utility programs).

There is no try/catch around hot-path kernel execution — errors are expected to propagate out of the process boundary (engine process ↔ server process communicate over stdin/stdout lines like `READY`, `PP`, `ENC`).

## Architecture Decisions

1. **Per-API typed errors**: Each public API surface (Chat Completions, Messages, Responses, Images, MCP) defines its own error subclass derived from `ValueError`/`RuntimeError`, carrying metadata needed by that format.
2. **Central mapping at the HTTP handler**: The request dispatcher in `server.py` is the single place where Python exceptions are mapped to HTTP responses; lower layers should never emit HTTP directly.
3. **User vs. system distinction**: `ValueError` means client input is bad (400); `SessionRefused`/`ResponsesError` carry a `kind`/`status` for more nuanced client behavior; internal `RuntimeError`/`OSError` indicate infrastructure problems.
4. **C++ boundary**: C++ does not return `Result` objects; it throws `std::exception` which is caught at CLI entry points. The engine process boundary avoids propagating native exceptions back through the Python subprocess pipe.
5. **Fail-open where safe**: VRAM reservation failure, MCP server crash, and image decoding failure are all caught and degraded gracefully rather than crashing the whole request.