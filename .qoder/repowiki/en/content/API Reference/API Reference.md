# API Reference

<cite>
**Referenced Files in This Document**
- [server.py](file://serve/server.py)
- [frontend.py](file://serve/frontend.py)
- [responses.py](file://serve/responses.py)
- [structured.py](file://serve/structured.py)
- [prometheus.py](file://serve/prometheus.py)
- [runconfig.py](file://serve/runconfig.py)
- [mcp.py](file://serve/mcp.py)
- [MCP_SERVER.md](file://docs/MCP_SERVER.md)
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
Strata exposes an HTTP API for text generation, structured outputs, monitoring, and tool-use integration. The server implements:
- OpenAI-compatible Chat Completions at `/v1/chat/completions`.
- Anthropic Messages API at `/v1/messages`.
- OpenAI Responses API at `/v1/responses` for stateless structured conversations.
- Health, model metadata, configuration, metrics, slots, and MCP status endpoints.
- Optional image generation under `/v1/images/*` when configured.
- Model Context Protocol (MCP) tools offered to the model through a request-scoped opt-in flag.

The API supports both streaming and non-streaming responses where applicable. Authentication is optional; CORS and Host protection are built into the HTTP layer.

## Project Structure
The HTTP surface lives primarily in `serve/server.py`, which routes requests, enforces security headers, and dispatches to the frontend layer. `serve/frontend.py` normalizes OpenAI and Anthropic requests into a shared chat template format and parses streamed output. `serve/responses.py` implements the Responses API, and `serve/structured.py` validates JSON-based structured outputs. Monitoring is exposed through `/metrics` and `/metrics/prometheus` using `serve/prometheus.py`. Run-time settings are managed via `serve/runconfig.py`, and MCP tool integration is implemented in `serve/mcp.py`.

```mermaid
graph TB
    Client["HTTP Client"] --> Router["serve/server.py<br/>Router and HTTP handlers"]
    Router --> Frontend["serve/frontend.py<br/>Request normalization and parser"]
    Router --> Responses["serve/responses.py<br/>Responses API"]
    Router --> Structured["serve/structured.py<br/>JSON validation"]
    Router --> Metrics["serve/prometheus.py<br/>Prometheus rendering"]
    Router --> Config["serve/runconfig.py<br/>Settings view"]
    Router --> MCP["serve/mcp.py<br/>Tool discovery and routing"]
```

**Diagram sources**
- [server.py:5407-5645](file://serve/server.py#L5407-L5645)
- [frontend.py:521-780](file://serve/frontend.py#L521-L780)
- [responses.py:1-200](file://serve/responses.py#L1-L200)
- [structured.py:1-218](file://serve/structured.py#L1-L218)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [runconfig.py:1-179](file://serve/runconfig.py#L1-L179)
- [mcp.py:1-200](file://serve/mcp.py#L1-L200)

**Section sources**
- [server.py:1-20](file://serve/server.py#L1-L20)
- [server.py:5407-5645](file://serve/server.py#L5407-L5645)

## Core Components
- **HTTP router**: Handles GET/POST/OPTIONS, Host and Origin checks, CORS preflight, authorization, JSON error formatting, and path dispatch.
- **Frontend request layer**: Converts OpenAI Chat Completions and Anthropic Messages payloads into template messages, tools, and kwargs. It also parses streamed reasoning, content, and tool calls from the engine’s XML-like output.
- **Responses API**: Translates the stateless Responses payload into the same internal representation used by Chat Completions, then emits OpenAI-style SSE events.
- **Structured output validator**: Enforces `json_object` and `json_schema` response formats, injecting a system directive and validating final JSON output.
- **Metrics and Prometheus**: Exposes live request/state metrics and latency histograms compatible with vLLM names.
- **Run configuration**: Provides a safe, editable subset of the run config through `/config`.
- **MCP tool hub**: Discovers, starts, and routes MCP server tools as function tools available only to requests that explicitly opt in.

**Section sources**
- [server.py:5210-5475](file://serve/server.py#L5210-L5475)
- [frontend.py:521-780](file://serve/frontend.py#L521-L780)
- [responses.py:1-200](file://serve/responses.py#L1-L200)
- [structured.py:1-218](file://serve/structured.py#L1-L218)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [runconfig.py:1-179](file://serve/runconfig.py#L1-L179)
- [mcp.py:1-200](file://serve/mcp.py#L1-L200)

## Architecture Overview
The HTTP handler authenticates and validates the request before routing it to the appropriate endpoint. For text generation, the request is normalized into template messages and tools, then passed to the engine. Streamed output is parsed incrementally and emitted to the client according to the selected API dialect.

```mermaid
sequenceDiagram
    participant C as "Client"
    participant S as "serve/server.py"
    participant F as "serve/frontend.py"
    participant R as "serve/responses.py"
    participant M as "serve/mcp.py"

    C->>S: "HTTP request"
    S->>S: "Host/CORS/auth check"
    alt "/v1/chat/completions"
        S->>F: "Normalize OpenAI request"
        F-->>S: "Messages, tools, kwargs"
    else "/v1/messages"
        S->>F: "Normalize Anthropic request"
        F-->>S: "Messages, tools, kwargs"
    else "/v1/responses"
        S->>R: "Translate Responses input"
        R-->>S: "Internal messages and event assembler"
    end
    S->>M: "Offer MCP tools if requested"
    M-->>S: "Tool definitions"
    S-->>C: "Streaming or complete response"
```

**Diagram sources**
- [server.py:5444-5645](file://serve/server.py#L5444-L5645)
- [frontend.py:521-780](file://serve/frontend.py#L521-L780)
- [responses.py:1-200](file://serve/responses.py#L1-L200)
- [mcp.py:1-200](file://serve/mcp.py#L1-L200)

## Detailed Component Analysis

### OpenAI-Compatible Endpoints

#### POST `/v1/chat/completions`
- Purpose: Generate text completions using OpenAI Chat Completions semantics.
- Request body:
  - `messages`: Array of message objects. Roles include `user`, `assistant`, `system`, and `developer` (mapped to `system`).
  - `tools`: Optional array of function tools. Each may use the OpenAI `function` wrapper.
  - `reasoning_effort` or `reasoning.effort`: Controls thinking effort (`none`, `low`, `medium`, `high`, `xhigh`).
  - `chat_template_kwargs`: Supports `enable_thinking` and `reasoning_effort`.
  - `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, and other sampling parameters supported by the engine.
  - `stream`: Boolean; when true, returns Server-Sent Events.
  - `response_format`: Supports `text`, `json_object`, and `json_schema`.
  - `strata_mcp`: Boolean; when true and MCP servers are configured, MCP tools are offered.
- Streaming:
  - When enabled, the server emits SSE chunks containing reasoning, content, and tool call deltas.
  - Tool calls are parsed from the model’s XML-like `<tool_call>` blocks and emitted progressively when stream tools are active.
- Response:
  - Non-streaming: A single completion object including content, tool calls, and optional reasoning.
  - Streaming: An event stream ending with a completion marker.
- Error handling:
  - Invalid request bodies, unsupported roles, malformed tool calls, or schema mismatches return JSON errors.
  - Structured output failures raise a structured output error rather than returning invalid JSON.

```mermaid
flowchart TD
    Start(["Receive /v1/chat/completions"]) --> Normalize["Normalize messages and tools"]
    Normalize --> Validate{"Valid request?"}
    Validate -->|No| Error["Return JSON error"]
    Validate -->|Yes| Render["Render chat template"]
    Render --> Engine["Engine generate()"]
    Engine --> Parse["Parse streamed reasoning/content/tool calls"]
    Parse --> Stream{"Stream mode?"}
    Stream -->|Yes| Emit["Emit SSE events"]
    Stream -->|No| Final["Assemble final response"]
    Emit --> Done(["Complete"])
    Final --> Done
    Error --> Done
```

**Diagram sources**
- [server.py:5641-5645](file://serve/server.py#L5641-L5645)
- [frontend.py:521-780](file://serve/frontend.py#L521-L780)
- [structured.py:1-218](file://serve/structured.py#L1-L218)

**Section sources**
- [server.py:5641-5645](file://serve/server.py#L5641-L5645)
- [frontend.py:521-780](file://serve/frontend.py#L521-L780)
- [structured.py:1-218](file://serve/structured.py#L1-L218)

#### GET `/v1/models` and GET `/models`
- Purpose: Return model metadata compatible with OpenAI clients.
- Behavior: Both paths are handled identically and report the current model, context length, aliases, and capabilities.
- Response fields include model identifiers, context size, image support flags, and supported API dialects.

**Section sources**
- [server.py:5492-5510](file://serve/server.py#L5492-L5510)

#### GET `/health`
- Purpose: Health check for readiness and basic service information.
- Response fields:
  - `status`: Always `"ok"` when healthy.
  - `max_context`: Reported context size.
  - `model`: Current model identifier.
  - `images`: Whether vision/image encoding is enabled.
  - `api_key`: Whether authentication is configured.
  - `image_generation`: Whether image generation is enabled.
  - `loaded`: Whether the model is loaded.
  - `service`: Always `"strata"`.

**Section sources**
- [server.py:5460-5475](file://serve/server.py#L5460-L5475)

#### Authentication and Security
- Authorization:
  - If `api_key` is configured, the server accepts either `Authorization: Bearer <key>` or `x-api-key`.
  - Missing or incorrect keys return a 401 authentication error.
- Host protection:
  - Without an API key, requests must use an allowed Host name; otherwise, they receive a 403 with DNS rebinding guidance.
- CORS:
  - Preflight OPTIONS responses are supported for `/v1/*` when origins are listed in `cors_origins`.
  - Allowed headers include standard SDK headers plus `x-api-key`, `anthropic-version`, and `anthropic-beta`.

**Section sources**
- [server.py:5210-5475](file://serve/server.py#L5210-L5475)

### Anthropic Messages API

#### POST `/v1/messages`
- Purpose: Implement Anthropic Messages semantics over Strata’s text engine.
- Request body:
  - `system`: Optional system prompt; supports text and image parts.
  - `messages`: Array of message blocks supporting `text`, image parts, `thinking`, `tool_use`, and `tool_result`.
  - `tools`: Function tools described by `name`, `description`, and `input_schema`.
  - `thinking`: Supports disabled/enabled modes and `budget_tokens`; maps to reasoning effort levels.
  - `output_config.effort`: Maps to low/medium/high effort.
  - `stream`: Boolean; enables SSE streaming.
- Streaming:
  - Emits reasoning, content, and tool call events similarly to the OpenAI path once normalized.
- Response:
  - Non-streaming: Complete message with content, tool calls, and optional reasoning.
  - Streaming: Event stream following Anthropic-style chunking where applicable.

```mermaid
sequenceDiagram
    participant Client as "Anthropic Client"
    participant Server as "serve/server.py"
    participant Frontend as "serve/frontend.py"

    Client->>Server: "POST /v1/messages"
    Server->>Frontend: "anthropic_to_messages()"
    Frontend-->>Server: "Normalized messages, tools, kwargs"
    Server-->>Client: "Streaming or complete response"
```

**Diagram sources**
- [server.py:5643-5645](file://serve/server.py#L5643-L5645)
- [frontend.py:590-780](file://serve/frontend.py#L590-L780)

**Section sources**
- [server.py:5643-5645](file://serve/server.py#L5643-L5645)
- [frontend.py:590-780](file://serve/frontend.py#L590-L780)

### Responses API

#### POST `/v1/responses`
- Purpose: Provide a stateless interface aligned with OpenAI’s Responses API for structured interactions and tool-use workflows.
- Request body:
  - `instructions`: System-level instructions merged into the leading system message.
  - `input`: String or array of items such as `message`, `reasoning`, `function_call`, `custom_tool_call`, `function_call_output`, `custom_tool_call_output`, and `additional_tools`.
  - `tools`: Function, custom, or namespace tools; hosted tools are skipped because the model cannot execute them remotely.
  - `text.format`: Supports `text`, `json_object`, and `json_schema`, mapped to the same structured output behavior as Chat Completions.
  - `client_metadata.x-codex-turn-metadata`: Used for Codex-specific behaviors such as thread titles and conversation compaction.
- Streaming:
  - Emits OpenAI-style SSE events: `response.created`, `response.in_progress`, `response.output_item.added`, deltas, `response.output_item.done`, and terminal `response.completed`/`response.failed`.
- Tool-use:
  - Namespaced tools are flattened to `namespace.name`.
  - Call IDs are preserved and used to order tool results correctly.
- Structured outputs:
  - Final answers are validated against `json_object` or `json_schema`; validation failures become structured output errors.

```mermaid
classDiagram
    class ResponsesAPI {
        +input_messages(req) list
        +request_tools(req) tuple
        +text_format(req) dict
        +thread_title_events(req, model) list
        +prompt_tools(req, tools) list
        +prompt_made(req, tools) void
    }
    class StructuredOutput {
        +prepare_format(response_format, messages, with_tools) tuple
        +validated_json(text, validator, finish) string
    }
    ResponsesAPI --> StructuredOutput : "uses"
```

**Diagram sources**
- [responses.py:1-430](file://serve/responses.py#L1-L430)
- [structured.py:1-218](file://serve/structured.py#L1-L218)

**Section sources**
- [responses.py:1-430](file://serve/responses.py#L1-L430)
- [structured.py:1-218](file://serve/structured.py#L1-L218)

### MCP Server Integration

#### Tool Discovery and Usage
- MCP servers can be configured via the run config or a separate MCP config file.
- Tools are exposed to the model as function tools named `<server>__<tool>` to avoid collisions.
- Requests opt into MCP tools by setting `strata_mcp: true`.
- The hub manages stdio and Streamable HTTP transports without requiring an external MCP SDK.
- Errors, timeouts, cancellations, and crashes are converted into tool result strings starting with `error:` so the model can react gracefully.

```mermaid
flowchart TD
    Config["MCP config"] --> Hub["serve/mcp.py McpHub"]
    Hub --> Stdio["StdioTransport"]
    Hub --> Http["Streamable HTTP transport"]
    Hub --> Tools["Function tools"]
    Tools --> Router["serve/server.py"]
    Router --> Model["Model prompt includes tools"]
```

**Diagram sources**
- [mcp.py:1-200](file://serve/mcp.py#L1-L200)
- [server.py:5448-5460](file://serve/server.py#L5448-L5460)

**Section sources**
- [mcp.py:1-200](file://serve/mcp.py#L1-L200)
- [server.py:5448-5460](file://serve/server.py#L5448-L5460)

### Monitoring and Configuration

#### GET `/metrics`
- Returns a JSON object with live state, totals, last requests, and engine/hardware facts.
- Accepts `?requests=all` to include all retained request records.

#### GET `/metrics/prometheus`
- Returns Prometheus text format compatible with vLLM metric names.
- Includes latency histograms for time-to-first-token, inter-token latency, and end-to-end request latency.

#### GET `/config` and POST `/config`
- GET: Returns the editable subset of the run configuration with help text and allowed kinds.
- POST: Applies validated changes and writes a backup file.

#### GET `/props`, GET `/slots`, GET `/mcp`
- `/props`: Reports engine properties such as repetition penalties.
- `/slots`: Conversation slot management when enabled.
- `/mcp`: Lists configured MCP servers, their status, and available tools.

**Section sources**
- [server.py:5407-5475](file://serve/server.py#L5407-L5475)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [runconfig.py:1-179](file://serve/runconfig.py#L1-L179)

## Dependency Analysis

```mermaid
graph LR
    Server["serve/server.py"] --> Frontend["serve/frontend.py"]
    Server --> Responses["serve/responses.py"]
    Server --> Structured["serve/structured.py"]
    Server --> Prometheus["serve/prometheus.py"]
    Server --> RunConfig["serve/runconfig.py"]
    Server --> MCP["serve/mcp.py"]
    Frontend --> Structured
    Responses --> Structured
```

**Diagram sources**
- [server.py:5407-5645](file://serve/server.py#L5407-L5645)
- [frontend.py:521-780](file://serve/frontend.py#L521-L780)
- [responses.py:1-430](file://serve/responses.py#L1-L430)
- [structured.py:1-218](file://serve/structured.py#L1-L218)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)
- [runconfig.py:1-179](file://serve/runconfig.py#L1-L179)
- [mcp.py:1-200](file://serve/mcp.py#L1-L200)

**Section sources**
- [server.py:5407-5645](file://serve/server.py#L5407-L5645)

## Performance Considerations
- Streaming reduces perceived latency by emitting reasoning, content, and tool call deltas as soon as they are parsed.
- Structured output validation occurs after generation; failed validations are reported as errors rather than silently retried.
- Prompt caching benefits are achieved by keeping stable system prompts and avoiding unnecessary changes to reasoning effort between turns when possible.
- The Prometheus exporter provides vLLM-compatible latency histograms to monitor time-to-first-token, inter-token latency, and end-to-end latency.
- Use `fit_max_tokens` in the run configuration to shorten oversized requests instead of receiving rejection errors.
- Avoid sending excessively long prompts; requests exceeding the engine’s context are rejected with a 400.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide

### Authentication Failures
- Ensure `Authorization: Bearer <key>` or `x-api-key` matches the configured API key.
- Without an API key, verify that the request Host is allowed or add it to `allowed_hosts`.

### CORS Issues
- For browser-based clients, ensure the origin is listed in `cors_origins`.
- Preflight requests should succeed for `/v1/*` when origins are configured.

### Structured Output Errors
- `json_object`: The response must be a JSON object.
- `json_schema`: The response must match the provided schema; local `$ref` references are supported, remote references are not.
- Validation errors include the schema path and message.

### MCP Tool Errors
- MCP server startup failures, timeouts, and cancellations are surfaced as tool result strings beginning with `error:`.
- Check MCP server logs and configure appropriate timeouts and maximum result sizes.

### Monitoring
- Use `/metrics` for JSON diagnostics and `/metrics/prometheus` for Prometheus scraping.
- The Monitor tab and `/api/requests` provide recent request details when API monitoring is enabled.

**Section sources**
- [server.py:5210-5475](file://serve/server.py#L5210-L5475)
- [structured.py:1-218](file://serve/structured.py#L1-L218)
- [mcp.py:1-200](file://serve/mcp.py#L1-L200)
- [prometheus.py:1-160](file://serve/prometheus.py#L1-L160)

## Conclusion
Strata’s HTTP API provides a unified backend for OpenAI-compatible chat completions, Anthropic Messages, stateless Responses, structured outputs, MCP-driven tool use, and comprehensive monitoring. Clients can integrate using standard libraries such as the OpenAI SDK, `requests`, and WebSocket clients where applicable. Proper use of streaming, structured output schemas, MCP opt-in, and monitoring endpoints enables robust, observable integrations while respecting authentication, host protection, and CORS constraints.

[No sources needed since this section summarizes without analyzing specific files]