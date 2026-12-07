# Anthropic Messages API

<cite>
**Referenced Files in This Document**
- [server.py](file://serve/server.py)
- [frontend.py](file://serve/frontend.py)
- [responses.py](file://serve/responses.py)
- [images.py](file://serve/images.py)
- [chat_template.jinja](file://serve/chat_template.jinja)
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
This document describes Strata’s implementation of the Anthropic Messages API endpoint at `POST /v1/messages`. It explains:

- The request shape that clients should send.
- How system prompts, user and assistant messages, and content blocks are converted into the internal representation used by Strata’s chat template and model engine.
- How image content is handled through the vision encoder.
- Streaming and non-streaming response shapes.
- Beta parameter handling via the query string suffix `?beta=true`.
- Token counting through `POST /v1/messages/count_tokens`.
- Differences from the official Anthropic API.
- Practical migration guidance for existing Anthropic clients.
- Common pitfalls and troubleshooting advice.

Strata exposes both OpenAI-compatible endpoints and an Anthropic-compatible `/v1/messages` endpoint on the same HTTP server. The Anthropic path normalizes incoming requests, renders them with the model’s Jinja chat template, runs tokenization and generation through the engine, and then emits either a single Anthropic-style message or a Server-Sent Events stream.

## Project Structure
The relevant implementation lives primarily in the Python serve layer:

| File | Responsibility |
|---|---|
| [server.py](file://serve/server.py) | HTTP routing, request validation, Anthropic streaming events, token-count endpoint, and integration with the service layer. |
| [frontend.py](file://serve/frontend.py) | Conversion between external API formats (OpenAI, Anthropic) and the internal message form consumed by the chat template. |
| [chat_template.jinja](file://serve/chat_template.jinja) | Jinja chat template that produces the exact prompt text sent to the tokenizer and model engine. |
| [responses.py](file://serve/responses.py) | Shared error-body helper used when responses mode is active; also referenced during structured-output and error handling paths. |
| [images.py](file://serve/images.py) | Optional image-generation endpoint; not the same as vision encoding, but part of the broader multimodal setup. |

```mermaid
graph TB
    Client["Anthropic Client"] --> HTTP["HTTP Handler<br/>serve/server.py"]
    HTTP --> Normalize["Anthropic Normalizer<br/>serve/frontend.py"]
    Normalize --> Template["Chat Template<br/>serve/chat_template.jinja"]
    Template --> Engine["Model Engine"]
    Engine --> Events["Anthropic Event Generator<br/>serve/server.py"]
    Events --> Client
    HTTP --> CountTokens["Token Counter<br/>serve/server.py"]
```

**Diagram sources**
- [server.py:4991-5061](file://serve/server.py#L4991-L5061)
- [server.py:5547-5646](file://serve/server.py#L5547-L5646)
- [server.py:6164-6196](file://serve/server.py#L6164-L6196)
- [frontend.py:590-624](file://serve/frontend.py#L590-L624)

**Section sources**
- [server.py:1-40](file://serve/server.py#L1-L40)
- [frontend.py:1-40](file://serve/frontend.py#L1-L40)

## Core Components

### HTTP Routing for `/v1/messages`
The HTTP handler strips query parameters before routing, which allows Claude Code to call `/v1/messages?beta=true` without breaking the route lookup. The main POST dispatcher routes `/v1/messages` to `_anthropic`, while `/v1/messages/count_tokens` is handled separately.

Key behaviors:
- Query strings are removed from the path before matching.
- JSON bodies must be dictionaries.
- Malformed or invalid requests return 400 errors.
- Missing models, busy engines, GPU issues, and engine failures map to appropriate status codes.
- Image embedding files are cleaned up even if a request fails after preparation.

**Section sources**
- [server.py:5547-5646](file://serve/server.py#L5547-L5646)
- [server.py:5643-5646](file://serve/server.py#L5643-L5646)
- [server.py:5670-5706](file://serve/server.py#L5670-L5706)

### Anthropic Request Normalization
The normalization function converts an Anthropic Messages request into:

1. An internal list of messages compatible with the chat template.
2. Optional tool definitions.
3. Additional keyword arguments such as reasoning effort and thinking settings.

Internal message content supports:
- Plain text.
- Lists of content blocks.
- Text blocks.
- Image blocks.
- Thinking blocks.
- Tool-use and tool-result blocks.

Text-only parts are extracted as plain strings when no images are present. When images are present, the content becomes an ordered list of text items and image items so the template can emit the correct vision markers.

**Section sources**
- [frontend.py:590-624](file://serve/frontend.py#L590-L624)
- [frontend.py:118-200](file://serve/frontend.py#L118-L200)

### Anthropic Response Generation
For non-streaming requests, events are collected into a single Anthropic message object. For streaming requests, the server writes Server-Sent Events with event names such as:

- `message_start`
- `content_block_start`
- `content_block_delta`
- `content_block_stop`
- `message_delta`
- `message_stop`
- `error`

The generator tracks content-block indices and maps internal event kinds to Anthropic block types:

- Reasoning output → `thinking` block.
- Regular text → `text` block.
- Tool calls → `tool_use` block.
- Tool arguments streamed as partial JSON → `input_json_delta`.

Stop reasons include:
- `end_turn`
- `stop_sequence`
- `max_tokens`
- `tool_use`
- `cancel`

Usage counts are reported in Anthropic style, including `input_tokens`, `cache_read_input_tokens`, and `output_tokens`.

**Section sources**
- [server.py:4991-5061](file://serve/server.py#L4991-L5061)
- [server.py:5061-5125](file://serve/server.py#L5061-L5125)
- [server.py:6173-6200](file://serve/server.py#L6173-L6200)

### Token Count Endpoint
`POST /v1/messages/count_tokens` returns the number of tokens the server would encode for the same request, without running model inference. It reuses the same normalization and stop-string/sampling validation logic used by the real generation path.

Response shape:
```json
{
  "input_tokens": 123
}
```

**Section sources**
- [server.py:5645-5646](file://serve/server.py#L5645-L5646)
- [server.py:6164-6172](file://serve/server.py#L6164-L6172)

## Architecture Overview

```mermaid
sequenceDiagram
    participant Client as "Anthropic Client"
    participant Server as "HTTP Handler<br/>serve/server.py"
    participant Frontend as "Message Normalizer<br/>serve/frontend.py"
    participant Template as "Chat Template<br/>serve/chat_template.jinja"
    participant Engine as "Model Engine"
    participant Vision as "Vision Encoder"

    Client->>Server: "POST /v1/messages"
    Server->>Frontend: "Normalize Anthropic request"
    Frontend->>Template: "Render internal messages"
    Template-->>Server: "Prompt text"
    Server->>Engine: "Encode and generate"
    Engine-->>Server: "Token deltas and events"
    Server->>Client: "Anthropic SSE or final message"
    Note over Client,Vision: "Images are encoded before rendering when configured"
```

**Diagram sources**
- [server.py:6173-6200](file://serve/server.py#L6173-L6200)
- [frontend.py:590-624](file://serve/frontend.py#L590-L624)

## Detailed Component Analysis

### Message Format

#### System Prompts
System prompts are accepted as an optional top-level field in the Anthropic request. They are converted into an internal message with role `system` and text content.

#### User and Assistant Messages
User and assistant messages are accepted as the standard `messages` array. Each message has:
- `role`: one of `system`, `user`, or `assistant`.
- `content`: either a string or a list of content blocks.

Assistant messages may include previously generated tool calls or results when replaying conversation history.

#### Content Blocks
Content blocks are processed according to their type:

| Block Type | Meaning | Handling |
|---|---|---|
| `text` | Ordinary text | Extracted as text content. |
| `image_url` | OpenAI-style image URL reference | Converted to an internal image item. |
| `input_image` | Responses-style image input | Converted to an internal image item. |
| `image` | Anthropic-style image block | Resolved from base64 data or URL/path source. |
| `thinking` | Internal thinking content | Preserved in assistant messages. |
| `tool_use` | Tool call | Preserved for conversation history. |
| `tool_result` | Tool result | Preserved for conversation history. |
| `redacted_thinking` | Encrypted reasoning from another server | Allowed but dropped because it cannot be read. |
| Unknown block types | Not recognized by Strata | Logged and omitted from the prompt. |

#### Image Block Processing
Image blocks support multiple origins:

- Anthropic `image` with `source.type = "base64"` uses media type and base64 data.
- Anthropic `image` with `source.type = "url"` uses a URL.
- Anthropic `image` with `path` is treated as a local file path.
- OpenAI `image_url` accepts either a string URL or an object containing `url`.
- Responses-style `input_image` carries its own URL reference.

Before reaching the template, image sources are normalized into a uniform internal image item carrying a source string. The template then emits vision markers for each image item.

```mermaid
flowchart TD
    Start(["Incoming Content"]) --> CheckList{"Is content a list?"}
    CheckList -->|No| ReturnString["Return text string"]
    CheckList -->|Yes| Iterate["Iterate blocks"]
    Iterate --> IsImage{"Block is image-like?"}
    IsImage -->|Yes| NormalizeImage["Normalize image source"]
    IsImage -->|No| IsText{"Block is text-like?"}
    IsText -->|Yes| AddText["Add text item"]
    IsText -->|No| LogSkip["Log and skip unknown block"]
    NormalizeImage --> AddImage["Add image item"]
    AddText --> Next["Next block"]
    AddImage --> Next
    LogSkip --> Next
    Next --> Done(["Ordered text/image items"])
```

**Diagram sources**
- [frontend.py:118-200](file://serve/frontend.py#L118-L200)
- [frontend.py:590-624](file://serve/frontend.py#L590-L624)

**Section sources**
- [frontend.py:118-200](file://serve/frontend.py#L118-L200)
- [frontend.py:590-624](file://serve/frontend.py#L590-L624)

### Streaming Responses

#### Non-Streaming Response Shape
When `stream` is absent or false, the server collects all events and returns a single Anthropic message object. The returned message includes:

- `id`: generated message identifier.
- `type`: `"message"`.
- `role`: `"assistant"`.
- `model`: resolved model name.
- `content`: list of content blocks.
- `stop_reason`: reason the reply ended.
- `stop_sequence`: optional stop sequence.
- `usage`: token usage information.

#### Streaming Response Shape
When `stream` is true, the server writes Server-Sent Events. The most important events are:

| Event | Purpose |
|---|---|
| `message_start` | Begins the response and includes initial input-token count. |
| `content_block_start` | Opens a new content block such as text, thinking, or tool use. |
| `content_block_delta` | Emits incremental content for the current block. |
| `content_block_stop` | Closes the current content block. |
| `message_delta` | Updates stop reason, stop sequence, and usage. |
| `message_stop` | Ends the message. |
| `error` | Reports a fatal error during streaming. |

Tool-call arguments are emitted as incremental JSON fragments. If the final tool call is incomplete, the collector attempts to parse it; if parsing fails, the incomplete block is dropped rather than producing malformed JSON.

**Section sources**
- [server.py:4991-5061](file://serve/server.py#L4991-L5061)
- [server.py:5061-5125](file://serve/server.py#L5061-L5125)
- [server.py:6173-6200](file://serve/server.py#L6173-L6200)

### Beta Parameter Handling
Claude Code sends requests like `/v1/messages?beta=true`. The server removes the query string before matching the path, so `beta=true` does not change behavior. It is effectively ignored by the API implementation.

Clients should not rely on `beta=true` enabling or disabling features; it is accepted only because the path matcher strips query parameters.

**Section sources**
- [server.py:5547-5646](file://serve/server.py#L5547-L5646)

### Token Counting
`POST /v1/messages/count_tokens` computes the same prompt that the real request would render and tokenize, but it does not run the model. It returns the length of the encoded prompt.

Validation rules applied here match the generation path:
- Stop strings are validated.
- Sampling fields are checked.
- Shared request configuration is merged.

**Section sources**
- [server.py:6164-6172](file://serve/server.py#L6164-L6172)

### Conversion Between Anthropic and Internal Representation

#### Input Conversion
The conversion pipeline is:

1. Accept Anthropic request.
2. Merge shared configuration.
3. Convert system prompt to internal system message.
4. Convert `messages` to internal messages.
5. Validate and normalize content blocks.
6. Extract tools and keyword arguments.
7. Render the chat template.
8. Encode the rendered prompt.

Unknown content block types are logged and skipped instead of failing the request. This preserves compatibility with clients that send extra blocks alongside supported ones.

#### Output Conversion
The engine emits internal events for reasoning, text, and tool calls. The server maps those events to Anthropic content blocks:

- Reasoning text → `thinking` block.
- Model text → `text` block.
- Tool call start and arguments → `tool_use` block with `input_json_delta` chunks.

#### Image Handling Through the Vision Encoder
According to the server module documentation, images go through the vision encoder when vision is configured. OpenAI `image_url` parts and Anthropic image blocks are processed so they reach the engine as embeddings. Supported raster formats can pass through directly; other formats such as WebP, TIFF, and AVIF are converted to PNG first.

```mermaid
flowchart TD
    Request["Anthropic Request"] --> Normalize["Normalize Messages<br/>frontend.py"]
    Normalize --> HasImages{"Has Images?"}
    HasImages -->|No| Render["Render Chat Template"]
    HasImages -->|Yes| Vision["Vision Encoder"]
    Vision --> Embeddings["Image Embeddings"]
    Embeddings --> Render
    Render --> Encode["Tokenize Prompt"]
    Encode --> Generate["Run Model"]
    Generate --> Emit["Emit Anthropic Events"]
```

**Diagram sources**
- [server.py:1-40](file://serve/server.py#L1-L40)
- [frontend.py:118-200](file://serve/frontend.py#L118-L200)

**Section sources**
- [frontend.py:590-624](file://serve/frontend.py#L590-L624)
- [server.py:1-40](file://serve/server.py#L1-L40)

### Differences from the Official Anthropic API

| Area | Strata Behavior |
|---|---|
| Query string `beta=true` | Accepted but ignored; path matching strips query parameters. |
| Token counting | Provided as `POST /v1/messages/count_tokens`, returning `input_tokens`. |
| Unknown content block types | Skipped with debug logging rather than rejected. |
| Stream termination | Uses SSE events; missing `Accept: text/event-stream` is not explicitly enforced in this implementation. |
| Error events | Sends an `error` SSE event during streaming when the engine raises an error. |
| Cache usage | Usage includes `cache_read_input_tokens`; clients may interpret zero input tokens differently. |
| Tool-choice semantics | Supports Anthropic-style tool choice and internal forced-call behavior. |
| Full Anthropic feature parity | Not claimed; only the subset needed for typical Anthropic clients is implemented. |

**Section sources**
- [server.py:5547-5646](file://serve/server.py#L5547-L5646)
- [server.py:6164-6172](file://serve/server.py#L6164-L6172)
- [frontend.py:161-200](file://serve/frontend.py#L161-L200)

## Dependency Analysis

```mermaid
graph LR
    Server["serve/server.py"] --> Frontend["serve/frontend.py"]
    Server --> Responses["serve/responses.py"]
    Server --> ImagesAPI["serve/images.py"]
    Frontend --> Template["serve/chat_template.jinja"]
    Frontend --> Server
```

**Diagram sources**
- [server.py:6173-6200](file://serve/server.py#L6173-L6200)
- [frontend.py:590-624](file://serve/frontend.py#L590-L624)

**Section sources**
- [server.py:6173-6200](file://serve/server.py#L6173-L6200)
- [frontend.py:590-624](file://serve/frontend.py#L590-L624)

## Performance Considerations

- **Request body size**: The default maximum body size is large enough to hold very long conversations, but it exists to prevent unbounded memory growth. Oversized chunked bodies are rejected early.
- **Image encoding**: Requests with images rewrite temporary combined-embedding files. On Linux, these may use `/dev/shm` when space is available; otherwise they fall back to the vision directory.
- **Context overflow**: Requests whose prompt plus `max_tokens` exceed the engine context are rejected with 400; truncation is not performed.
- **Unlimited generation**: An unset, zero, or negative `max_tokens` means “use whatever remains of the context.”
- **Streaming cleanup**: Image embedding files are released even if a request fails after preparation.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide

### Common Pitfalls

| Symptom | Likely Cause | Resolution |
|---|---|---|
| 400 invalid request | Malformed JSON, wrong content structure, unsupported block type, bad sampling value, or invalid stop string. | Validate request shape and log details. |
| Images produce unexpected output | Image block is not recognized, source URL is unreachable, or vision encoder is not configured. | Use supported image sources and verify vision configuration. |
| Partial tool-call JSON in streaming | The model stopped inside a tool call. | Handle incomplete `input_json_delta` streams and treat missing final input as empty. |
| Zero `input_tokens` with cache reuse | The server reports reused prompt tokens separately. | Combine `input_tokens` and `cache_read_input_tokens` if your client expects total prompt tokens. |
| `beta=true` has no effect | Query parameters are stripped before routing. | Do not depend on beta flags; use supported request fields. |
| 400 context length exceeded | Prompt plus generation budget exceeds the model context. | Reduce prompt size, tool definitions, or `max_tokens`. |
| 404 not found | Wrong path or unrecognized endpoint. | Use `/v1/messages` for generation and `/v1/messages/count_tokens` for token counting. |

### Migration Checklist

1. Send requests to `/v1/messages` instead of the upstream provider.
2. Keep `messages`, `system`, `tools`, and `max_tokens` in Anthropic format.
3. Use supported content block types: `text`, `image_url`, `input_image`, `image`, `thinking`, `tool_use`, `tool_result`.
4. If you need token estimates, call `POST /v1/messages/count_tokens` before sending the full request.
5. For streaming, handle `message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, and `message_stop`.
6. Treat `error` SSE events as terminal streaming errors.
7. Do not assume `beta=true` changes behavior.
8. If images fail, check whether vision encoding is enabled and whether the image source is valid.

**Section sources**
- [server.py:5643-5706](file://serve/server.py#L5643-L5706)
- [server.py:6164-6200](file://serve/server.py#L6164-L6200)
- [frontend.py:161-200](file://serve/frontend.py#L161-L200)

## Conclusion
Strata’s Anthropic Messages implementation provides a practical compatibility layer for existing Anthropic clients. It supports system prompts, user and assistant messages, text and image content blocks, tool calls, reasoning output, streaming, and token counting. The largest differences from the official API are limited to query-string beta handling, the separate token-count endpoint, selective skipping of unknown block types, and implementation-specific streaming and caching behavior.

For migration, focus on validating content blocks, handling streaming events carefully, accounting for cache-based token usage, and ensuring vision encoding is configured when images are involved.

[No sources needed since this section summarizes without analyzing specific files]