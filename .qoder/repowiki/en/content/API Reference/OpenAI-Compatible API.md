# OpenAI-Compatible API

<cite>
**Referenced Files in This Document**
- [server.py](file://serve/server.py)
- [frontend.py](file://serve/frontend.py)
- [responses.py](file://serve/responses.py)
- [mcp.py](file://serve/mcp.py)
- [images.py](file://serve/images.py)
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
This document describes Strata’s OpenAI-compatible HTTP API exposed by the Python server module. It focuses on:

- `POST /v1/chat/completions` — chat completions with streaming and non-streaming modes.
- `GET /v1/models` and `GET /models` — model listing.
- `GET /health` — service health check.
- `GET /v1/status` — runtime status.
- Authentication, CORS, error formats, image handling, vision processing, and MCP tool integration.

The server is a single-threaded request dispatcher backed by an engine abstraction; the frontend layer normalizes requests into the model’s Jinja chat template and parses streamed reasoning, text, and tool-call output.

## Project Structure
The OpenAI-compatible behavior lives in the `serve/` package:

```mermaid
graph TB
  Client["HTTP Client"] --> Server["serve.server<br/>RequestHandler + Service"]
  Server --> Frontend["serve.frontend<br/>ChatTemplate, openai_to_messages,<br/>Event, OutputParser"]
  Server --> Responses["serve.responses<br/>Responses API assembler"]
  Server --> MCP["serve.mcp<br/>McpHub, transports"]
  Server --> Images["serve.images<br/>sd-cli image generation"]
  Server --> Engine["Engine.generate(...)"]
```

**Diagram sources**
- [server.py:3105-3250](file://serve/server.py#L3105-L3250)
- [server.py:5240-5732](file://serve/server.py#L5240-L5732)
- [frontend.py:1-120](file://serve/frontend.py#L1-L120)
- [responses.py:1-60](file://serve/responses.py#L1-L60)
- [mcp.py:1-60](file://serve/mcp.py#L1-L60)
- [images.py:1-60](file://serve/images.py#L1-L60)

**Section sources**
- [server.py:1-120](file://serve/server.py#L1-L120)
- [frontend.py:1-60](file://serve/frontend.py#L1-L60)

## Core Components
- **Service**: Holds the engine, tokenizer, chat template, sampling defaults, CORS/host configuration, MCP hub, image generator, metrics, and per-request state.
- **RequestHandler**: Parses HTTP, enforces authentication/CORS/host checks, dispatches routes, and converts exceptions to JSON errors.
- **Frontend**: Converts OpenAI `messages`, `tools`, and related fields into the chat template’s internal message form and parses streamed output into events.
- **Responses**: Implements the stateless `/v1/responses` path using the same template machinery.
- **MCP**: Discovers and calls Model Context Protocol servers, exposing their tools as function tools when enabled.
- **Images**: Validates and runs Qwen-Image-2.1-Turbo through `sd-cli`.

**Section sources**
- [server.py:3105-3250](file://serve/server.py#L3105-L3250)
- [frontend.py:278-567](file://serve/frontend.py#L278-L567)
- [responses.py:286-575](file://serve/responses.py#L286-L575)
- [mcp.py:301-612](file://serve/mcp.py#L301-L612)
- [images.py:1-250](file://serve/images.py#L1-L250)

## Architecture Overview
The OpenAI chat completion path follows this flow:

```mermaid
sequenceDiagram
  participant C as "Client"
  participant H as "RequestHandler"
  participant S as "Service"
  participant F as "Frontend"
  participant E as "Engine"

  C->>H: POST /v1/chat/completions (JSON)
  H->>H: _authorized(), Host/CORS checks
  H->>S: begin_request()
  H->>F: openai_to_messages(req)
  F-->>H: messages, tools, kwargs
  H->>S: run(messages, tools, kwargs, stream?)
  S->>E: generate(ids, max_new, sampling, cancel)
  loop Stream or non-stream
    E-->>S: token ids
    S-->>H: Event(reasoning|content|tool_call|done)
  end
  H-->>C: JSON or SSE event stream
```

**Diagram sources**
- [server.py:5538-5732](file://serve/server.py#L5538-L5732)
- [frontend.py:470-567](file://serve/frontend.py#L470-L567)

## Detailed Component Analysis

### Authentication and Request Guardrails
- When an API key is configured, every `/v1/*` request requires either:
  - `Authorization: Bearer <key>`
  - `x-api-key: <key>`
- The key can be one value or several comma-separated values. Comparison uses constant-time matching.
- Empty keys are rejected at startup.
- Host validation protects against DNS rebinding unless a key is set or the host name is allowed.
- For browser-originated POSTs without an API key, only `application/json` bodies are accepted and the origin must be trusted.

**Section sources**
- [server.py:5315-5372](file://serve/server.py#L5315-L5372)
- [server.py:6400-6487](file://serve/server.py#L6400-L6487)
- [server.py:6822-7004](file://serve/server.py#L6822-L7004)

### CORS Configuration
- CORS headers are added for `/v1/*` paths when `cors_origins` includes the request origin or `"*"`.
- Preflight `OPTIONS` returns `204` with allowed methods and headers.
- Allowed headers include common SDK headers plus `x-api-key`.
- Without `cors_origins`, no CORS headers are added.

**Section sources**
- [server.py:5315-5339](file://serve/server.py#L5315-L5339)
- [server.py:7004-7020](file://serve/server.py#L7004-L7020)

### Error Response Formats
Standard JSON error shape used across most endpoints:

```json
{
  "error": {
    "type": "<error_type>",
    "message": "<human-readable message>"
  }
}
```

Common types include:
- `authentication_error`: missing or wrong API key.
- `invalid_request_error`: malformed request or unsupported field.
- `model_busy`: concurrent control operation while a request is running.
- `structured_output_failed`: structured output validation failure.
- `server_error`: engine, GPU, or image-generation failures.

For `/v1/responses`, the Responses-specific error body wraps the same structure under an `error` object.

**Section sources**
- [server.py:5538-5732](file://serve/server.py#L5538-L5732)
- [responses.py:20-45](file://serve/responses.py#L20-L45)

### Rate Limiting Behavior
Strata does not implement a global request rate limiter. Observable performance indicators include:
- Live tokens-per-second tracking over a short window.
- Per-request timing recorded in the monitor.
- A FIFO admission mechanism that can admit shorter prompts first when configured.

Clients should use exponential backoff on transient errors such as `503` and `409`.

**Section sources**
- [server.py:3105-3250](file://serve/server.py#L3105-L3250)

---

### Endpoint: `POST /v1/chat/completions`

#### Purpose
OpenAI-compatible chat completions supporting:
- Non-streaming JSON responses.
- Streaming Server-Sent Events.
- Tool/function calling.
- Vision inputs via `image_url` content parts.
- Reasoning effort settings.
- Optional MCP tool exposure when enabled.

#### Request Schema
A JSON object with these supported fields:

| Field | Type | Required | Default | Description |
|---|---|---:|---|---|
| `model` | string | No | Server default | Model identifier. |
| `messages` | array | Yes | — | Chat messages in OpenAI format. |
| `temperature` | number | No | Server default | Sampling temperature. |
| `top_p` | number | No | Server default | Nucleus sampling probability. |
| `top_k` | integer | No | Server default | Top-K sampling count. |
| `seed` | integer | No | None | Deterministic seed. |
| `max_tokens` | integer | No | Unlimited within context | Maximum new tokens. |
| `reasoning_effort` | string or boolean | No | Configured default | Controls thinking effort: `none`, `low`, `medium`, `high`; also accepts `false`. |
| `reasoning` | object | No | — | Alternative location for `reasoning.effort`. |
| `chat_template_kwargs` | object | No | — | Pass-through template options such as `enable_thinking` and `reasoning_effort`. |
| `tools` | array | No | — | Function tools in OpenAI shape. |
| `tool_choice` | string or object | No | Server default | OpenAI-style tool selection. |
| `stream_options` | object | No | — | OpenAI-compatible streaming metadata. |
| `strata_mcp` | boolean | No | `false` | When `true`, MCP tools from configured servers are offered to the model. |
| `stop` | string or array | No | — | Stop sequences. |
| `frequency_penalty` | number | No | Server default | Frequency penalty. |
| `presence_penalty` | number | No | Server default | Presence penalty. |
| `repetition_penalty` | number | No | Server default | Repetition penalty. |
| `penalty_last_n` | integer | No | Server default | Penalty window length. |
| `min_p` | number | No | Server default | Minimum probability threshold. |

Additional OpenAI fields are accepted but may be ignored if not consumed by the implementation.

Message content supports:
- Plain strings.
- Arrays of content parts including `text` and `image_url`.
- Assistant messages with `reasoning_content` and `tool_calls`.
- Developer role mapped to system.

**Section sources**
- [frontend.py:470-567](file://serve/frontend.py#L470-L567)
- [frontend.py:376-469](file://serve/frontend.py#L376-L469)

#### Streaming Support (SSE)
When `stream` is true, the response is a sequence of SSE events:
- `delta` events carry incremental text, reasoning, or tool call updates.
- `usage` events report token usage.
- A final `done` event closes the stream.

The server watches client disconnects and cancels long-running work promptly.

**Section sources**
- [server.py:5240-5372](file://serve/server.py#L5240-L5372)
- [server.py:5538-5732](file://serve/server.py#L5538-L5732)

#### Non-Streaming Response
When `stream` is false or absent, the endpoint returns a single JSON object with a data field containing the completed completion result.

#### Supported Parameters Summary

| Parameter group | Notes |
|---|---|
| Model selection | `model`; aliases are reported by `/v1/models`. |
| Conversation input | `messages` with `role`, `content`, optional `reasoning_content`, optional `tool_calls`. |
| Image input | `image_url` content parts inside user/tool/assistant messages. |
| Sampling | `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, penalties. |
| Thinking | `reasoning_effort`, `reasoning.effort`, `chat_template_kwargs.enable_thinking`. |
| Tools | `tools`, `tool_choice`; MCP tools included when `strata_mcp` is true. |
| Streaming | `stream`, `stream_options`. |

**Section sources**
- [frontend.py:376-567](file://serve/frontend.py#L376-L567)

#### Example Requests and Responses

##### curl — Non-streaming
```bash
curl -X POST http://localhost:8095/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -d '{
    "model": "qwen3.8-flash-next",
    "messages": [
      {"role": "user", "content": "Explain how MCP tools work"}
    ],
    "temperature": 0.7,
    "max_tokens": 512
  }'
```

##### curl — Streaming
```bash
curl -N -X POST http://localhost:8095/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -d '{
    "model": "qwen3.8-flash-next",
    "messages": [{"role": "user", "content": "Summarize in three bullets"}],
    "stream": true
  }'
```

##### Python — openai
```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8095/v1", api_key="YOUR_API_KEY")

response = client.chat.completions.create(
    model="qwen3.8-flash-next",
    messages=[{"role": "user", "content": "Hello"}],
    temperature=0.7,
    max_tokens=256,
)
print(response.choices[0].message.content)
```

##### Python — httpx (non-streaming)
```python
import httpx

payload = {
    "model": "qwen3.8-flash-next",
    "messages": [{"role": "user", "content": "Write a poem"}],
    "temperature": 0.8,
}

with httpx.Client(timeout=120) as c:
    r = c.post("/v1/chat/completions", json=payload, headers={"Authorization": "Bearer YOUR_API_KEY"})
    print(r.json()["choices"][0]["message"]["content"])
```

##### Python — requests (streaming)
```python
import requests

payload = {
    "model": "qwen3.8-flash-next",
    "messages": [{"role": "user", "content": "Tell me a joke"}],
    "stream": True,
}

with requests.post("http://localhost:8095/v1/chat/completions", json=payload, stream=True) as r:
    for line in r.iter_lines():
        if line:
            print(line.decode("utf-8"))
```

**Section sources**
- [server.py:5538-5732](file://serve/server.py#L5538-L5732)

---

### Endpoint: `GET /v1/models`

#### Purpose
List available models in OpenAI-compatible shape.

#### Response Shape
```json
{
  "object": "list",
  "data": [
    {
      "id": "<model_id>",
      "object": "model",
      "status": {"value": "loaded"},
      "meta": {"n_ctx": <context_size>},
      "architecture": {
        "input_modalities": ["text", "image"],
        "output_modalities": ["text"]
      },
      "aliases": ["<alias_1>", "..."]
    },
    {
      "id": "<image_model_id>",
      "object": "model",
      "status": {"value": "loaded"},
      "architecture": {
        "input_modalities": ["text"],
        "output_modalities": ["image"]
      }
    }
  ]
}
```

Behavioral notes:
- If the text engine is unloaded because of idle unloading, the model entry may show `"unloaded"` status but still appear in the list.
- Aliases are listed both as separate entries and under the primary model’s `aliases` field.
- The image generation model is appended when image support is configured.

**Section sources**
- [server.py:5492-5532](file://serve/server.py#L5492-L5532)

---

### Endpoint: `GET /models`

This is an alias route for `/v1/models` and returns the same model list.

**Section sources**
- [server.py:5492-5532](file://serve/server.py#L5492-L5532)

---

### Endpoint: `GET /health`

#### Purpose
Health check for load balancers and orchestrators.

#### Response Shape
```json
{
  "status": "ok",
  "max_context": <number>,
  "model": "<model_name>",
  "images": <boolean>,
  "api_key": <boolean>,
  "image_generation": <boolean>,
  "loaded": <boolean>,
  "service": "strata"
}
```

**Section sources**
- [server.py:5460-5492](file://serve/server.py#L5460-L5492)

---

### Endpoint: `GET /v1/status`

#### Purpose
Runtime information about the currently active request, throughput, and service state.

#### Response Shape
```json
{
  "busy": <boolean>,
  "queued": <integer>,
  "elapsed_s": <number>,
  "tokens_per_s": <number>,
  "tokens_per_s_mean": <number>
}
```

Fields such as `elapsed_s`, `tokens_per_s`, and `tokens_per_s_mean` are present while the service is busy.

**Section sources**
- [server.py:5532-5538](file://serve/server.py#L5532-L5538)

---

### Endpoint: `POST /v1/images/generations`

#### Purpose
Generate images using Qwen-Image-2.1-Turbo through `sd-cli`.

#### Request Fields
| Field | Type | Required | Description |
|---|---|---:|---|
| `prompt` | string | Yes | Image prompt. |
| `size` | string | No | `WIDTHxHEIGHT`; each side must be a multiple of 32 between 256 and the configured maximum. |
| `n` | integer | No | Number of images. |
| `response_format` | string | No | `b64_json` or `url`. |
| `steps` | integer | No | Generation steps; defaults to the Turbo schedule. |
| `seed` | integer | No | Random seed. |
| `quality`, `style`, `user`, `background`, `moderation` | any | No | Accepted but ignored. |

#### Response Shape
Returns generated images either as base64-encoded JSON payloads or as URLs under `/v1/images/files/<name>`.

Failure cases:
- `400` for invalid request fields.
- `404` when image generation is not configured.
- `500` when the image process fails.

**Section sources**
- [images.py:1-250](file://serve/images.py#L1-L250)
- [server.py:5628-5732](file://serve/server.py#L5628-L5732)

---

### Image Handling and Vision Processing

#### `image_url` Content Parts
OpenAI message content supports arrays that mix text and image parts. An image part can be:
- `{ "type": "image_url", "image_url": "<data URL or https URL>" }`
- `{ "type": "image_url", "image_url": { "url": "<URL>" } }`

The server extracts the URL source, downloads or reads it, and passes it to the vision encoder. Unknown content-part types are logged and omitted from the prompt rather than failing the whole request.

#### Vision Encoder (`mmproj`)
Vision processing uses the model’s multimodal projection file (`mmproj`). Supported raster formats include JPEG, PNG, BMP, and GIF; other formats such as WebP, TIFF, and AVIF are converted to PNG before encoding.

Combined image embeddings are written to temporary storage, preferring shared memory when available, and are deleted after the request.

**Section sources**
- [frontend.py:306-375](file://serve/frontend.py#L306-L375)
- [server.py:120-255](file://serve/server.py#L120-L255)

---

### MCP Tool Integration

#### Enabling MCP Tools
Set `strata_mcp: true` in the chat completion request. When enabled, Strata exposes tools discovered from configured MCP servers as OpenAI function tools named `<server>__<tool>`.

#### Configuration
MCP servers are configured through:
- Run configuration `mcp_servers`.
- A separate MCP configuration file passed via `--mcp-config`.

Each server is either:
- A local program started via `command`, `args`, `env`, and `cwd`.
- A remote address using Streamable HTTP transport with optional custom headers.

#### Discovery and Routing
- On startup, Strata negotiates the MCP protocol and lists tools.
- Failed servers are skipped with a log line; chat continues without them.
- On a tool call, a stopped server is restarted automatically.
- Tool results are joined as text and capped at `max_result_chars`.
- Errors become result text beginning with `error:` so the model can react instead of breaking the conversation.

#### MCP Status
Use `GET /mcp` to inspect configured servers, their state, info, and exposed tools.

**Section sources**
- [mcp.py:1-60](file://serve/mcp.py#L1-L60)
- [mcp.py:301-612](file://serve/mcp.py#L301-L612)
- [server.py:5448-5460](file://serve/server.py#L5448-L5460)

---

### Structured Output and Responses API

While this document focuses on OpenAI compatibility, the server also implements `/v1/responses` using the same template and parsing pipeline. Structured output formats include:
- `text`
- `json_object`
- `json_schema`

Validation failures return a `structured_output_failed` error.

**Section sources**
- [responses.py:1-60](file://serve/responses.py#L1-L60)
- [responses.py:286-575](file://serve/responses.py#L286-L575)
- [server.py:5538-5732](file://serve/server.py#L5538-L5732)

## Dependency Analysis

```mermaid
classDiagram
  class Service {
    +engine
    +template
    +model
    +vision
    +mcp
    +images
    +cors_origins
    +api_key
  }

  class RequestHandler {
    +do_GET()
    +do_POST()
    +_authorized()
    +_cors()
  }

  class Frontend {
    +openai_to_messages()
    +mark_think_literals()
    +literal_tags()
  }

  class McpHub {
    +start()
    +routes()
    +template_tools()
    +call()
  }

  class ImageGen {
    +run()
    +missing()
  }

  RequestHandler --> Service : "dispatches"
  Service --> Frontend : "normalizes requests"
  Service --> McpHub : "uses MCP tools"
  Service --> ImageGen : "generates images"
```

**Diagram sources**
- [server.py:3105-3250](file://serve/server.py#L3105-L3250)
- [server.py:5240-5732](file://serve/server.py#L5240-L5732)
- [frontend.py:278-567](file://serve/frontend.py#L278-L567)
- [mcp.py:301-612](file://serve/mcp.py#L301-L612)
- [images.py:1-250](file://serve/images.py#L1-L250)

## Performance Considerations
- Token-rate statistics are computed over a rolling window rather than since request start.
- Long-running requests are monitored for silence and possible engine stalls.
- Prompt-plus-output size exceeding context capacity is rejected rather than truncated.
- Image generation shares GPU time with text generation and respects configured GPU policies.
- Conversation prefix caching reduces repeated prompt encoding when messages and tools remain stable.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide

| Symptom | Likely Cause | Resolution |
|---|---|---|
| `401 authentication_error` | Missing or incorrect API key. | Send `Authorization: Bearer <key>` or `x-api-key`. |
| `403 forbidden` | Host or Origin blocked by DNS-rebinding protection. | Add the host to `allowed_hosts` or add the origin to `cors_origins`, or configure an API key. |
| `415 Unsupported Media Type` | Browser POST without `application/json`. | Set `Content-Type: application/json`. |
| `400 invalid_request_error` | Malformed request, unsupported parameter, or invalid schema. | Validate request shape; check logs for the exact field. |
| `409 model_busy` | Control operations requested while a request is active. | Retry after the current request finishes. |
| `503 server_error` | Engine starting, GPU busy, engine died, or image job failed. | Retry with backoff; check engine logs and VRAM availability. |
| `502 structured_output_failed` | Structured output validation failed. | Adjust the JSON schema or content. |
| SSE stream ends unexpectedly | Client disconnected or engine stalled. | Use keep-alive and watch for cancellation; verify engine health. |

**Section sources**
- [server.py:5538-5732](file://serve/server.py#L5538-L5732)

## Conclusion
Strata’s OpenAI-compatible API provides a practical bridge between standard clients and its template-driven engine. The chat completion endpoint supports streaming, vision inputs, function tools, and optional MCP-backed tools. Authentication and CORS are configurable, error responses follow a consistent JSON shape, and additional endpoints expose model listings, health, and runtime status. Clients should handle streaming correctly, respect retryable error codes, and validate requests according to the schemas documented above.