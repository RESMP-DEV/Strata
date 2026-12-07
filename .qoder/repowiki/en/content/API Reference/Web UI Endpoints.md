# Web UI Endpoints

<cite>
**Referenced Files in This Document**
- [server.py](file://serve/server.py)
- [images.py](file://serve/images.py)
- [mcp.py](file://serve/mcp.py)
- [frontend.py](file://serve/frontend.py)
- [chat_template.jinja](file://serve/chat_template.jinja)
- [app.js](file://serve/web/app.js)
- [index.html](file://serve/web/index.html)
- [monitor.js](file://serve/web/monitor.js)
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
This document explains Strata’s web interface endpoints and internal APIs with a focus on:
- MCP server status at `GET /mcp`.
- Service properties at `GET /props`.
- Session monitoring at `GET /slots`.
- Static file serving under `/v1/images/files/` for generated images.
- The WebSocket-like event streaming used by the chat UI, including `THINK_END`, `Event` objects, and `OutputParser`.
- Image generation through `POST /v1/images/generations` using stable-diffusion.cpp.
- Frontend JavaScript components, chat template rendering, real-time event handling, and guidance for extending the interface.

## Project Structure
Strata’s web layer is implemented as a Python HTTP server that serves both API routes and static assets from the same origin. The main entry point is `serve/server.py`. Static HTML/CSS/JS live under `serve/web/`. The image-generation backend is `serve/images.py`, the MCP integration is `serve/mcp.py`, and the shared streaming/parsing logic is `serve/frontend.py`.

```mermaid
graph TB
    Browser["Browser"] --> Server["serve/server.py<br/>HTTP server"]
    Server --> ImagesAPI["serve/images.py<br/>stable-diffusion.cpp client"]
    Server --> MCPHub["serve/mcp.py<br/>MCP server hub"]
    Server --> FrontendLib["serve/frontend.py<br/>ChatTemplate, Event, OutputParser"]
    Server --> StaticAssets["serve/web/*<br/>HTML, CSS, JS"]
    ImagesAPI --> SDCLI["stable-diffusion.cpp sd-cli"]
```

**Diagram sources**
- [server.py:5372-5625](file://serve/server.py#L5372-L5625)
- [images.py:1-120](file://serve/images.py#L1-L120)
- [mcp.py:1-120](file://serve/mcp.py#L1-L120)
- [frontend.py:40-150](file://serve/frontend.py#L40-L150)

**Section sources**
- [server.py:1-120](file://serve/server.py#L1-L120)
- [index.html:1-267](file://serve/web/index.html#L1-L267)

## Core Components
- **HTTP router**: `do_GET` and `do_POST` dispatch requests to handlers for health, metrics, models, slots, props, MCP status, static assets, and OpenAI-compatible endpoints.
- **Image generation**: A per-request `sd-cli` process runs one job at a time, sharing GPU time with the text engine according to `gpu_policy`.
- **MCP hub**: Starts or connects to MCP servers, exposes their tools to chat requests when enabled, and reports status via `/mcp`.
- **Streaming parser**: `OutputParser` splits model output into `reasoning`, `content`, and tool-call events around `THINK_END` and `<tool_call>` markers.
- **Frontend**: Vanilla JavaScript app with tabs for Chat, Images, Monitor, and About; polls `/metrics`, `/mcp`, `/health`, and streams chat completions.

**Section sources**
- [server.py:5372-5750](file://serve/server.py#L5372-L5750)
- [images.py:1-200](file://serve/images.py#L1-L200)
- [mcp.py:1-200](file://serve/mcp.py#L1-L200)
- [frontend.py:670-920](file://serve/frontend.py#L670-L920)
- [app.js:1-200](file://serve/web/app.js#L1-L200)

## Architecture Overview
The browser loads `index.html`, which includes `app.js` and CSS files served from `/web/`. Chat messages are streamed over HTTP chunked responses rather than WebSockets. The server yields `Event` objects wrapped as SSE-style chunks. The frontend reads these chunks, updates the DOM, and handles stop buttons, sampling options, MCP state, and image generation.

```mermaid
sequenceDiagram
    participant Client as "Browser"
    participant Server as "serve/server.py"
    participant Parser as "serve/frontend.py<br/>OutputParser"
    participant Engine as "Model engine"
    participant Images as "serve/images.py"

    Client->>Server: GET /health
    Server-->>Client: JSON health status

    Client->>Server: POST /v1/chat/completions (streaming)
    Server->>Engine: generate(prompt, sampling)
    loop Token stream
        Engine-->>Server: token ids
        Server->>Parser: feed delta
        Parser-->>Server: Event("reasoning"|"content"|"tool_call")
        Server-->>Client: event chunk
    end

    Client->>Server: POST /v1/images/generations
    Server->>Images: run sd-cli job
    Images-->>Server: PNG file path(s)
    Server-->>Client: b64_json or URL under /v1/images/files/<name>
```

**Diagram sources**
- [server.py:5372-5750](file://serve/server.py#L5372-L5750)
- [frontend.py:670-920](file://serve/frontend.py#L670-L920)
- [images.py:1-200](file://serve/images.py#L1-L200)

## Detailed Component Analysis

### GET /mcp — MCP Server Status
`GET /mcp` returns MCP server configuration and runtime state for the Monitor and settings views. When no MCP hub is configured, it returns an empty server list and zero tools.

- Returns JSON with server entries and tool counts.
- Requires authorization if the server was started with an API key.
- Consumers: `serve/web/app.js` loads this in the Monitor tab.

Typical response shape:
- `servers`: array of MCP server entries.
- `tools`: total number of tools exposed.

Error behavior:
- Unauthorized requests return 401.
- Missing MCP configuration returns a minimal empty status.

**Section sources**
- [server.py:5448-5465](file://serve/server.py#L5448-L5465)
- [mcp.py:1-120](file://serve/mcp.py#L1-L120)
- [app.js:411-420](file://serve/web/app.js#L411-L420)

### GET /props — Service Properties
`GET /props` reports service-level properties such as sampling parameters, supported features, and configuration-derived capabilities. It is primarily consumed by the front-end Settings view and compatible clients.

Behavior:
- Authorized-only endpoint.
- Aggregates engine and server configuration into a JSON object.
- Used to populate sampling controls and capability hints.

**Section sources**
- [server.py:5510-5516](file://serve/server.py#L5510-L5516)

### GET /slots — Session Monitoring
`GET /slots` provides session and slot information for monitoring conversation state.

- Returns a list of slot objects when the engine supports slots; otherwise returns a single-slot representation.
- Each slot includes:
  - `id`: slot identifier.
  - `n_ctx`: context size.
  - `is_processing`: whether the slot is busy.
  - `n_prompt_tokens`: prompt tokens held in the slot.
- When batch mode is enabled, one entry is returned per slot from the engine’s slot view.
- If the engine is not loaded, the endpoint returns an empty list.

Use cases:
- Display VRAM/RAM utilization.
- Show current prompt occupancy.
- Drive progress indicators in the Monitor tab.

**Section sources**
- [server.py:5513-5540](file://serve/server.py#L5513-L5540)

### File Serving Under /v1/images/files/
Generated images are stored temporarily and served through `/v1/images/files/<filename>`.

- The filename is a 32-character hexadecimal string assigned to each generated image.
- Response content type is `image/png`.
- Cache control is set to private with a long max age.
- If the file is missing, the server returns 404 with an error message indicating the server keeps only the newest images.

Usage:
- Clients receiving `response_format: "url"` get URLs pointing to this path.
- The frontend embeds these URLs in the Images tab results.

```mermaid
flowchart TD
    Start(["GET /v1/images/files/<name>"]) --> Lookup["Lookup generated PNG by name"]
    Lookup --> Found{"File exists?"}
    Found -->|Yes| Serve["Return PNG bytes<br/>Content-Type: image/png<br/>Cache-Control: private, max-age=86400"]
    Found -->|No| NotFound["Return 404 JSON error"]
    Serve --> End(["Response complete"])
    NotFound --> End
```

**Diagram sources**
- [server.py:5465-5478](file://serve/server.py#L5465-L5478)

**Section sources**
- [server.py:5465-5478](file://serve/server.py#L5465-L5478)

### WebSocket-like Event Streaming and THINK_END
Strata uses HTTP chunked responses instead of WebSockets. The server yields small JSON-like chunks containing `Event` objects. The frontend parses these chunks incrementally.

Key concepts:
- `Event`: a data class with fields for kind (`reasoning`, `content`, `tool_call`), text, and optional parsed call data.
- `THINK_END`: the literal marker `</think>` that separates reasoning from final content.
- `OutputParser`: incremental parser that emits events as new tokens arrive. It tracks code fences, inline code, and tool calls so partial tags do not leak to the client.

Processing flow:
1. The server receives tokens from the model engine.
2. Tokens are fed into `OutputParser`.
3. `OutputParser` emits:
   - `reasoning` events while inside `<think>...</think>`.
   - `content` events after `THINK_END`.
   - `tool_call` events when a valid tool call is detected.
4. The server wraps events in SSE-style chunks and sends them to the browser.
5. The frontend updates the assistant bubble, showing reasoning separately and then the final answer.

```mermaid
flowchart TD
    Feed["Feed token delta"] --> Parse["OutputParser.update(delta)"]
    Parse --> StateCheck{"Current state"}
    StateCheck -->|reasoning| ThinkCheck["Check for THINK_END"]
    ThinkCheck -->|found| EmitReasoning["Emit Event('reasoning')"]
    ThinkCheck -->|not found| HoldPartial["Hold partial tag"]
    StateCheck -->|content| ToolCheck["Check for tool call start"]
    ToolCheck -->|tool call| EmitToolStart["Emit tool_start/tool_args"]
    ToolCheck -->|normal text| EmitContent["Emit Event('content')"]
    EmitReasoning --> UpdateState["Switch to content state"]
    EmitToolStart --> CompleteCall["Complete tool_call event"]
    EmitContent --> NextDelta["Next delta"]
    HoldPartial --> NextDelta
    UpdateState --> NextDelta
    CompleteCall --> NextDelta
```

**Diagram sources**
- [frontend.py:670-920](file://serve/frontend.py#L670-L920)
- [frontend.py:878-1435](file://serve/frontend.py#L878-L1435)

**Section sources**
- [frontend.py:670-920](file://serve/frontend.py#L670-L920)
- [frontend.py:878-1435](file://serve/frontend.py#L878-L1435)
- [server.py:4234-4642](file://serve/server.py#L4234-L4642)

### Image Generation Endpoints
`POST /v1/images/generations` implements OpenAI’s image generation request shape plus Strata-specific fields. It runs `stable-diffusion.cpp`’s `sd-cli` one job at a time.

Request fields:
- `prompt`: required non-empty string, up to 16,000 characters, no NUL bytes.
- `size`: `"WIDTHxHEIGHT"` or `"auto"`; sides must be multiples of 32 between 256 and `max_side` (default 2048).
- `n`: number of images, 1–`max_n` (default 4).
- `steps`: integer 1–100; defaults to Turbo’s schedule steps unless overridden.
- `seed`: integer; randomized if omitted.
- `response_format`: `"b64_json"` or `"url"`.
- `output_format`: only `"png"` is accepted; other values are rejected.

Response format:
- `b64_json`: base64-encoded PNG embedded in the response.
- `url`: a URL under `/v1/images/files/<hex_name>`.

GPU policy:
- `keep`: text engine stays loaded and idle during the image job.
- `shrink`: shrink the text engine’s VRAM temporarily using elastic VRAM mechanisms.
- `unload`: save the conversation, stop the engine, and restore it later.
- `auto`: default; chooses keep/shrink/unload based on available resources.

Process isolation:
- One `sd-cli` process per request.
- No persistent GPU memory retained between jobs.
- Progress lines are parsed from `sd-cli` output.

```mermaid
sequenceDiagram
    participant Client as "Browser or Client"
    participant Server as "serve/server.py"
    participant Images as "serve/images.py"
    participant SD as "sd-cli"

    Client->>Server: POST /v1/images/generations
    Server->>Images: parse_request(req, cfg)
    Images->>Images: validate size, n, steps, seed
    Server->>Images: create ImageGen(cfg)
    Images->>SD: run sd-cli with prompt, size, steps, seed
    SD-->>Images: write PNG files
    Images-->>Server: file paths
    Server-->>Client: b64_json or url under /v1/images/files/<name>
```

**Diagram sources**
- [images.py:1-200](file://serve/images.py#L1-L200)
- [server.py:5704-5750](file://serve/server.py#L5704-L5750)

**Section sources**
- [images.py:1-200](file://serve/images.py#L1-L200)
- [server.py:5704-5750](file://serve/server.py#L5704-L5750)

### Frontend JavaScript Components
The frontend is a single-page application with four tabs: Chat, Images, Monitor, and About.

Key behaviors:
- Theme persistence in `localStorage`.
- Tab navigation via hash routing.
- Health polling to enable/disable the Images tab.
- Metrics polling every second with sparkline visualization.
- MCP status loading every 10 seconds on the Monitor tab.
- Chat streaming using `fetch` over chunked HTTP responses.
- Stop button aborts the active fetch controller.
- Image generation form posts to `/v1/images/generations`.

Important endpoints used by the frontend:
- `GET /health`: model name, image support, API key requirement, loaded state.
- `GET /metrics`: live telemetry and recent requests.
- `GET /mcp`: MCP server state.
- `GET /config` and `POST /config`: settings retrieval and update.
- `POST /v1/images/generations`: image generation.

**Section sources**
- [app.js:1-200](file://serve/web/app.js#L1-L200)
- [app.js:411-484](file://serve/web/app.js#L411-L484)
- [app.js:555-701](file://serve/web/app.js#L555-L701)
- [app.js:779-885](file://serve/web/app.js#L779-L885)
- [app.js:1018-1130](file://serve/web/app.js#L1018-L1130)

### Chat Template Rendering
The chat template is rendered server-side using Jinja2 with a sandboxed environment. It supports:
- System and developer roles.
- User, assistant, and tool roles.
- Vision content placeholders.
- Reasoning effort levels: `low`, `medium`, `xhigh`.
- Tool declarations and tool calls.
- Preservation of previous reasoning content when appropriate.

Customization points:
- Modify `serve/chat_template.jinja` to change how messages, vision, reasoning, and tools are formatted.
- Use `ChatTemplate.render(messages, tools, add_generation_prompt, ...)` to render prompts consistently across tools.
- Capability detection probes tool calling, parallel tool calls, system role, and preserved reasoning.

**Section sources**
- [chat_template.jinja:1-184](file://serve/chat_template.jinja#L1-L184)
- [frontend.py:40-150](file://serve/frontend.py#L40-L150)

### Real-Time Event Handling
The frontend consumes streaming responses without a dedicated WebSocket library. It:
- Opens a fetch request to the chat completion endpoint.
- Reads the response stream.
- Decodes chunks into `Event` objects.
- Updates the assistant bubble with reasoning first, then content.
- Handles tool calls by displaying structured arguments.
- Disables send and enables stop while streaming.
- Re-enables controls when the stream ends or is stopped.

Integration notes:
- The stop button sets a cancellation event that propagates to the server.
- Errors during streaming are surfaced in the UI with retry or diagnostics.
- The Monitor tab displays recent requests and allows inspection of input/output.

**Section sources**
- [app.js:676-885](file://serve/web/app.js#L676-L885)
- [monitor.js:1-111](file://serve/web/monitor.js#L1-L111)

## Dependency Analysis
The following diagram shows module-level dependencies relevant to the web interface.

```mermaid
graph LR
    AppJS["serve/web/app.js"] --> IndexHTML["serve/web/index.html"]
    AppJS --> ServerPy["serve/server.py"]
    IndexHTML --> AppCSS["serve/web/app.css"]
    IndexHTML --> ComponentsCSS["serve/web/components.css"]
    IndexHTML --> TokensCSS["serve/web/tokens.css"]
    ServerPy --> ImagesPy["serve/images.py"]
    ServerPy --> McpPy["serve/mcp.py"]
    ServerPy --> FrontendPy["serve/frontend.py"]
    FrontendPy --> ChatTemplateJinja["serve/chat_template.jinja"]
```

**Diagram sources**
- [app.js:1-200](file://serve/web/app.js#L1-L200)
- [index.html:1-267](file://serve/web/index.html#L1-L267)
- [server.py:5372-5750](file://serve/server.py#L5372-L5750)
- [images.py:1-200](file://serve/images.py#L1-L200)
- [mcp.py:1-200](file://serve/mcp.py#L1-L200)
- [frontend.py:40-150](file://serve/frontend.py#L40-L150)
- [chat_template.jinja:1-184](file://serve/chat_template.jinja#L1-L184)

**Section sources**
- [server.py:5372-5750](file://serve/server.py#L5372-L5750)
- [frontend.py:40-150](file://serve/frontend.py#L40-L150)
- [images.py:1-200](file://serve/images.py#L1-L200)
- [mcp.py:1-200](file://serve/mcp.py#L1-L200)

## Performance Considerations
- Streaming reduces perceived latency by rendering reasoning and content incrementally.
- `OutputParser` avoids leaking partial XML tags and minimizes re-parsing by tracking fences and line state.
- Image generation runs one job at a time, preventing GPU contention with the text engine.
- `gpu_policy` balances text and image workloads; `auto` adapts to available resources.
- Metrics polling occurs every second; MCP status updates are throttled to every 10 seconds on the Monitor tab.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and resolutions:
- **Unauthorized access**: Add an API key in the Settings view when the server requires one.
- **MCP servers unavailable**: Check server logs and configuration; failed MCP calls are reported as errors but do not break the chat.
- **Image generation failures**: Verify `sd-cli` installation, GPU visibility, and `gpu_policy`; errors include the last lines of `sd-cli` output.
- **Missing generated images**: Generated files are temporary; use `response_format: "b64_json"` if you need immediate data.
- **Streaming stops early**: Inspect the Monitor tab for request details, errors, and truncated output.

**Section sources**
- [mcp.py:1-120](file://serve/mcp.py#L1-L120)
- [images.py:1-200](file://serve/images.py#L1-L200)
- [monitor.js:1-111](file://serve/web/monitor.js#L1-L111)

## Conclusion
Strata’s web interface combines a lightweight HTTP server, a robust streaming parser, and a vanilla JavaScript frontend. The documented endpoints provide MCP status, service properties, session monitoring, and image generation. Extending the interface involves adding or modifying frontend components in `serve/web/`, updating templates in `serve/chat_template.jinja`, and wiring new endpoints in `serve/server.py`. For image generation, configure the `images` section and choose a GPU policy that matches your hardware constraints.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Endpoint Summary
- `GET /mcp`: MCP server status and tools.
- `GET /props`: Service properties and configuration.
- `GET /slots`: Slot/session monitoring.
- `GET /v1/images/files/<name>`: Serves generated PNG images.
- `POST /v1/images/generations`: Generates images using stable-diffusion.cpp.

**Section sources**
- [server.py:5448-5540](file://serve/server.py#L5448-L5540)
- [server.py:5465-5478](file://serve/server.py#L5465-L5478)
- [server.py:5704-5750](file://serve/server.py#L5704-L5750)

### Guidance for Extending the Web Interface
- Add new tabs by extending `index.html` and corresponding handlers in `app.js`.
- Customize chat rendering by editing `serve/chat_template.jinja`.
- Introduce additional visualization components by consuming `/metrics` and `/api/requests`.
- Extend streaming behavior by modifying `OutputParser` and event handling in `app.js`.

**Section sources**
- [index.html:1-267](file://serve/web/index.html#L1-L267)
- [app.js:1-200](file://serve/web/app.js#L1-L200)
- [chat_template.jinja:1-184](file://serve/chat_template.jinja#L1-L184)
- [frontend.py:878-1435](file://serve/frontend.py#L878-L1435)