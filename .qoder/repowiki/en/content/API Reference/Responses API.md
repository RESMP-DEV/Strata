# Responses API

<cite>
**Referenced Files in This Document**
- [responses.py](file://serve/responses.py)
- [frontend.py](file://serve/frontend.py)
- [server.py](file://serve/server.py)
- [chat_template.jinja](file://serve/chat_template.jinja)
- [structured.py](file://serve/structured.py)
- [test_responses.py](file://serve/test_responses.py)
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
This document describes Strata’s Responses API endpoint `POST /v1/responses`. It is a stateless interface that accepts a full conversation, runs it through the same internal chat template used by the Chat Completions path, and returns OpenAI-style typed SSE events plus structured output when requested. The first documented consumer is the Codex CLI; the implementation deliberately mirrors what that client expects while remaining compatible with other Responses API consumers.

Key design points:
- Every request carries the complete conversation in `input`; no server-side response or conversation store is used.
- Instructions and developer messages are merged into the system prompt so the conversation cache remains stable across turns.
- Function tools can be organized into namespaces and supplemented by custom free-form tool definitions. Hosted tools are rejected at the model layer.
- Reasoning text is exposed as a dedicated reasoning item, and optionally as an encrypted-content payload for replay.
- Typed output formats (`text`, `json_object`, `json_schema`) are validated before delivery to the client.

## Project Structure
The Responses API is implemented in Python under `serve/`:

| File | Responsibility |
|---|---|
| `serve/responses.py` | Request validation, input-to-chat conversion, tool handling, event assembly, completion/status reporting |
| `serve/frontend.py` | Chat-template rendering, capability probing, reasoning effort mapping, content normalization |
| `serve/server.py` | HTTP routing, authentication, CORS, service execution, integration with the Responses module |
| `serve/chat_template.jinja` | Jinja template that renders messages, tools, thinking, and tool calls |
| `serve/structured.py` | JSON response format preparation and validation |
| `serve/test_responses.py` | Unit tests covering parsing, Codex compaction, HTTP behavior, errors, and structured output |

```mermaid
graph TB
    Client["Client<br/>Codex CLI or Responses consumer"] --> Server["HTTP Server<br/>serve/server.py"]
    Server --> Responses["Responses API<br/>serve/responses.py"]
    Responses --> Frontend["Chat Template Layer<br/>serve/frontend.py"]
    Frontend --> Template["Jinja Chat Template<br/>serve/chat_template.jinja"]
    Responses --> Structured["Structured Output<br/>serve/structured.py"]
    Responses --> Engine["Service.run<br/>Engine boundary"]
    Engine --> ResponseEvents["SSE Events<br/>response.*"]
```

**Diagram sources**
- [server.py:1-60](file://serve/server.py#L1-L60)
- [responses.py:1-40](file://serve/responses.py#L1-L40)
- [frontend.py:1-40](file://serve/frontend.py#L1-L40)
- [chat_template.jinja:1-40](file://serve/chat_template.jinja#L1-L40)
- [structured.py:1-30](file://serve/structured.py#L1-L30)

**Section sources**
- [responses.py:1-40](file://serve/responses.py#L1-L40)
- [server.py:1-60](file://serve/server.py#L1-L60)

## Core Components

### Stateless Request Contract
A Responses request must include a `model` and a complete conversation in `input`. The server rejects features that require server-side state:

| Field | Meaning | Rules |
|---|---|---|
| `model` | Model identifier forwarded into the response object | Required |
| `input` | Conversation items or a single string | Required; strings become one user message |
| `instructions` | Leading system prompt | Optional string or content array |
| `reasoning.effort` | Thinking level | Mapped to internal `enable_thinking` / `reasoning_effort` |
| `max_output_tokens` | Maximum generation length | Must be a positive integer |
| `temperature` / `top_p` | Sampling settings forwarded to the response snapshot | Optional |
| `parallel_tool_calls` | Whether parallel tool calls are allowed | Defaults to `True` in the response object |
| `tool_choice` | Tool selection policy | `auto` or `none`; `none` disables tools |
| `tools` | Function, namespace, custom, or hosted tool definitions | Array; hosted tools are skipped |
| `text.format` | Final answer format | `text`, `json_object`, or `json_schema` |
| `include` | Includes optional reasoning encrypted content | Used by Codex during streaming |

Stateless rejection rules are enforced early:
- `previous_response_id` is unsupported.
- `conversation` is unsupported.
- `background` responses are unsupported.
- Stored prompt templates via `prompt` are unsupported.
- `max_output_tokens` must be a positive whole number.

These validations raise `ResponsesError`, which produces a Responses-style error body.

**Section sources**
- [responses.py:1-40](file://serve/responses.py#L1-L40)
- [responses.py:451-490](file://serve/responses.py#L451-L490)

### Input Conversation Items
The `input` field supports both convenience and history reconstruction:

| Item type | Purpose | Internal mapping |
|---|---|---|
| `message` | User, assistant, system, or developer message | Normalized into the chat template’s role/content form |
| `reasoning` | Previous reasoning from another turn | Extracted as `reasoning_content` on the next assistant turn |
| `function_call` | A function call made by the model | Added to `tool_calls` on the current assistant turn |
| `custom_tool_call` | A free-form tool call | Added as a custom tool call item |
| `function_call_output` | Result of a function call | Rendered as a `tool` role message |
| `custom_tool_call_output` | Result of a custom tool call | Rendered as a `tool` role message |
| `additional_tools` | Extra tool definitions from Codex | Skipped as a message; collected into request tools |
| `item_reference` | Reference to stored response data | Rejected because this server stores nothing |

Content parts accepted inside `message.content` include:
- Text parts: `text`, `input_text`, `output_text`, `summary_text`, `reasoning_text`.
- Refusal parts: rendered as refusal text.
- Image parts: only `image_url` forms are supported; files are not persisted.

Developer messages have special cache-friendly behavior: leading developer messages merge into the system message, while later ones become user messages. This keeps the prompt prefix stable for conversation caching.

```mermaid
flowchart TD
    Start(["Input items"]) --> CheckType{"Item type?"}
    CheckType -->|message| MessageRole["Validate role<br/>user / assistant / system / developer"]
    MessageRole --> NormalizeContent["Normalize content parts"]
    NormalizeContent --> AssistantCheck{"Role is assistant?"}
    AssistantCheck -->|Yes| OpenAssistantTurn["Open assistant turn"]
    AssistantCheck -->|No| AppendMessage["Append system/user message"]
    CheckType -->|reasoning| ExtractReasoning["Extract reasoning text"]
    ExtractReasoning --> AttachToNextAssistant["Attach to next assistant turn"]
    CheckType -->|function_call| AddToolCall["Add to assistant tool_calls"]
    CheckType -->|function_call_output| ToolMessage["Append tool role message"]
    CheckType -->|additional_tools| Skip["Skip as message"]
    CheckType -->|item_reference| Reject["Reject: stateless"]
    OpenAssistantTurn --> OrderResults["Order tool results by call id"]
    AddToolCall --> OrderResults
    ToolMessage --> OrderResults
    OrderResults --> MergeSystem["Merge leading system/developer messages"]
    MergeSystem --> LateSystem["Move late system messages to user"]
    LateSystem --> End(["Chat template messages"])
```

**Diagram sources**
- [responses.py:61-160](file://serve/responses.py#L61-L160)
- [responses.py:201-225](file://serve/responses.py#L201-L225)

**Section sources**
- [responses.py:61-160](file://serve/responses.py#L61-L160)
- [responses.py:201-225](file://serve/responses.py#L201-L225)

### Tools and Namespaces
Tools are transformed into the chat template’s function schema before rendering.

Supported tool kinds:
- `function`: normal function definition with parameters.
- `namespace`: groups multiple function tools under a prefix.
- `custom`: free-form tool whose input is a raw string, optionally described with a grammar syntax and definition.
- Hosted tools such as web search, file search, computer use, code interpreter, image generation, local shell, MCP, and tool search are explicitly skipped.

Namespace organization:
- A tool named `read` inside namespace `mcp_fs` becomes `mcp_fs.read`.
- The reverse mapping records how to reconstruct the original namespace and kind when the model outputs the flat name.
- Qwen-specific naming `mcp__server__tool` is also mapped back to its namespace/name form.

Tool choice `none` disables tools entirely and returns `None` for the prompt’s tool list.

```mermaid
flowchart TD
    InputTools["Request tools array"] --> Iterate["Iterate tools"]
    Iterate --> Kind{"Kind?"}
    Kind -->|function| FunctionTool["Add function tool"]
    Kind -->|namespace| Namespace["Expand members<br/>prefix.namespace.tool"]
    Kind -->|custom| CustomTool["Add custom tool<br/>raw input + grammar description"]
    Kind -->|hosted|string_kind["Skip hosted tool"]
    FunctionTool --> RecordName["Record flat name -> (namespace, name, kind)"]
    Namespace --> RecordName
    CustomTool --> RecordName
    string_kind --> SkipHosted["Add to skipped list"]
    RecordName --> Choice{"tool_choice == none?"}
    Choice -->|Yes| NoneTools["Return None tools"]
    Choice -->|No| ReturnTools["Return normalized tools"]
```

**Diagram sources**
- [responses.py:226-300](file://serve/responses.py#L226-L300)

**Section sources**
- [responses.py:226-300](file://serve/responses.py#L226-L300)

### Event Sequence
The `Assembler` builds a sequence of typed events from the internal engine stream. The canonical order is:

1. `response.created`
2. `response.in_progress`
3. For each output item:
   - `response.output_item.added`
   - Reasoning deltas: `response.reasoning_text.delta`
   - Reasoning completion: `response.reasoning_text.done`
   - Content deltas: `response.output_text.delta`
   - Content part completion: `response.content_part.done`
   - Function call argument deltas: `response.function_call_arguments.delta`
   - Function call completion: `response.function_call_arguments.done`
   - Custom tool call input deltas: `response.custom_tool_call_input.delta`
   - Custom tool call completion: `response.custom_tool_call_input.done`
   - Item completion: `response.output_item.done`
4. Final response event:
   - `response.completed`
   - `response.incomplete` when generation stopped due to `max_output_tokens`
   - `response.failed` after the stream has started but an error occurred

For non-streaming requests, the final response object is collected from the last event.

```mermaid
sequenceDiagram
    participant Client as "Client"
    participant Server as "HTTP Server"
    participant Responses as "Assembler"
    participant Engine as "Service.run"

    Client->>Server: POST /v1/responses
    Server->>Responses: start()
    Responses-->>Server: response.created
    Responses-->>Server: response.in_progress
    Server->>Engine: generate(prompt, sampling)
    Engine-->>Responses: reasoning delta
    Responses-->>Server: response.reasoning_text.delta
    Engine-->>Responses: content delta
    Responses-->>Server: response.output_text.delta
    Engine-->>Responses: tool call
    Responses-->>Server: response.function_call_arguments.delta
    Engine-->>Responses: finish
    alt Token limit reached
        Responses-->>Server: response.incomplete
    else Successful completion
        Responses-->>Server: response.completed
    end
```

**Diagram sources**
- [responses.py:491-690](file://serve/responses.py#L491-L690)

**Section sources**
- [responses.py:491-690](file://serve/responses.py#L491-L690)

### Structured Output Formats
Structured output is handled by `serve/structured.py` and integrated into Responses through the `text.format` field:

| Format | Behavior |
|---|---|
| `text` | No structured validation; normal text output |
| `json_object` | Requires exactly one JSON object at the root |
| `json_schema` | Validates against a JSON Schema; requires `name`, `schema`, and optional `strict` |

Important constraints:
- Remote `$ref` references are rejected; only local schema references are supported.
- Schemas must accept only JSON objects at their root.
- When tools are present, the schema applies only to the final answer, not to intermediate tool-call turns.
- If the optional `jsonschema` package is unavailable, `json_schema` falls back to checking that the answer is one JSON object.

When structured output is enabled, the system injects a directive into the first system message telling the model to return exactly one JSON object matching the schema. The generated text is held until validation succeeds, then emitted as a single message item.

**Section sources**
- [structured.py:1-120](file://serve/structured.py#L1-L120)
- [structured.py:120-218](file://serve/structured.py#L120-L218)
- [responses.py:386-420](file://serve/responses.py#L386-L420)

### Reasoning Text Extraction and Encrypted Replay
Reasoning items may carry:
- `content` entries of type `reasoning_text` or `text`.
- `encrypted_content` containing an opaque base64-encoded payload prefixed by Strata’s own marker.

Extraction logic:
1. Prefer readable reasoning text from content entries.
2. Fall back to Strata’s own encrypted payload if the prefix matches.
3. Ignore foreign encrypted payloads because they cannot be safely decoded here.
4. Raise `ResponsesError` for malformed Strata encrypted payloads.

During streaming, when the client includes reasoning encrypted content, the Assembler encodes the reasoning text back into the encrypted format so clients can replay it without decoding model output.

**Section sources**
- [responses.py:41-60](file://serve/responses.py#L41-L60)
- [responses.py:560-600](file://serve/responses.py#L560-L600)

### Conversation Caching Across Turns
Conversation caching depends on preserving the initial system prompt. The implementation:
- Merges leading instructions and developer messages into one stable system message.
- Treats later developer messages as user messages.
- Keeps Codex compaction prompts aligned with the last real prompt’s tools so the rendered prompt starts identically.
- Uses Codex’s `client_metadata.x-codex-turn-metadata` to identify session, thread, and request kind.
- Stores per-conversation prompt tools so a compaction request reuses them.

This avoids forcing the engine to re-render the entire tool list from scratch on every compaction.

**Section sources**
- [responses.py:201-225](file://serve/responses.py#L201-L225)
- [responses.py:301-385](file://serve/responses.py#L301-L385)

## Architecture Overview
The Responses API shares most of the runtime with the Chat Completions and Anthropic Messages paths:

```mermaid
graph TB
    subgraph "HTTP Layer"
        Router["Route /v1/responses"]
        Auth["API key and CORS checks"]
    end

    subgraph "Responses API"
        Validate["Validate request"]
        Convert["Convert input to chat messages"]
        Tools["Build prompt tools"]
        Assemble["Assemble SSE events"]
    end

    subgraph "Template Layer"
        Frontend["Frontend helpers"]
        Jinja["chat_template.jinja"]
    end

    subgraph "Execution"
        Service["Service.run"]
        Engine["Engine.generate"]
    end

    Router --> Auth --> Validate --> Convert --> Tools --> Frontend --> Jinja --> Service --> Engine
    Engine --> Assemble --> Router
```

**Diagram sources**
- [server.py:1-60](file://serve/server.py#L1-L60)
- [responses.py:1-40](file://serve/responses.py#L1-L40)
- [frontend.py:1-40](file://serve/frontend.py#L1-L40)

**Section sources**
- [server.py:1-60](file://serve/server.py#L1-L60)
- [responses.py:1-40](file://serve/responses.py#L1-L40)

## Detailed Component Analysis

### Request Validation and Error Handling
`ResponsesError` is a `ValueError` subclass carrying:
- `message`
- `param`
- `code`
- `status`
- `kind`

Its `body()` method produces the standard Responses error shape:
```json
{
  "error": {
    "message": "...",
    "type": "...",
    "param": "...",
    "code": "..."
  }
}
```

Validation covers:
- Missing or invalid `input`.
- Unsupported roles.
- Unsupported content-part types.
- Malformed function arguments.
- Missing function call names.
- Invalid tool definitions.
- Unsupported stateful fields.
- Invalid reasoning effort values.
- Context-length overflow.

Non-streaming requests return a JSON error with HTTP 400. Streaming requests can emit `response.failed` after the stream begins.

**Section sources**
- [responses.py:21-40](file://serve/responses.py#L21-L40)
- [responses.py:61-160](file://serve/responses.py#L61-L160)
- [responses.py:451-490](file://serve/responses.py#L451-L490)

### Input-to-Chat Conversion
`input_messages` converts the Responses input array into the internal message list consumed by the chat template. Key behaviors:
- String `input` becomes one user message.
- Assistant items open a new assistant turn.
- Reasoning attaches to the next assistant turn unless a function call or existing content already opens a new turn.
- Function calls are appended to the current assistant turn’s `tool_calls`.
- Tool results are sorted by the calling assistant turn’s call order.
- Leading system/developer messages are merged.
- Late system messages are converted to user messages.

Complexity:
- Input iteration is linear in the number of items.
- Tool-result sorting is linear within each run of consecutive tool messages.
- System-message merging is linear in the number of leading system messages.

**Section sources**
- [responses.py:61-160](file://serve/responses.py#L61-L160)
- [responses.py:201-225](file://serve/responses.py#L201-L225)

### Template Integration
The chat template renders:
- System and developer messages.
- Reasoning effort instructions.
- Tool definitions.
- Assistant thinking blocks.
- Tool calls in XML-like form.
- Tool results.

The frontend detects template capabilities such as tool support, parallel tool calls, system role support, and preservation of reasoning content. It also normalizes multi-format image and text content before rendering.

```mermaid
classDiagram
    class ChatTemplate {
        +render(messages, tools, add_generation_prompt, **kwargs) str
        +_detect_caps() dict
    }
    class TemplateRequestError {
        +message str
    }
    class FrontendHelpers {
        +effort_kwargs(value) dict
        +budget_effort(tokens) dict
        +_parts_of(content) any
        +_text_of(content) str
    }
    ChatTemplate --> FrontendHelpers : "uses"
    TemplateRequestError <|-- ValueError
```

**Diagram sources**
- [frontend.py:30-120](file://serve/frontend.py#L30-L120)
- [frontend.py:120-220](file://serve/frontend.py#L120-L220)

**Section sources**
- [frontend.py:30-120](file://serve/frontend.py#L30-L120)
- [frontend.py:120-220](file://serve/frontend.py#L120-L220)
- [chat_template.jinja:1-184](file://serve/chat_template.jinja#L1-L184)

### Assembler State Machine
The `Assembler` tracks one active response and one active output item:

| State | Meaning |
|---|---|
| No open item | Ready to open reasoning, message, or tool call |
| Open reasoning item | Accumulating reasoning text and emitting reasoning deltas |
| Open message item | Accumulating text and emitting content deltas |
| Open function call item | Accumulating arguments and emitting argument deltas |
| Open custom tool call item | Accumulating input and emitting custom input deltas |

Completion rules:
- A message item ends when text stops.
- A reasoning item ends when reasoning stops.
- A function call item ends when the call is fully parsed.
- A custom tool call item ends when its input is complete.
- A structured output item is held until validation passes.
- Truncation sets the item and response status to incomplete.
- Errors set the response status to failed.

**Section sources**
- [responses.py:491-690](file://serve/responses.py#L491-L690)

### Codex Compaction and Thread Title
Codex sends compaction requests with `tools: []` and the full conversation again. To avoid losing prompt-cache benefits:
- The last real prompt’s tools are kept per conversation.
- A compaction without explicit tools uses those kept tools.
- A compaction with its own tools uses them instead.
- Thread-title turns are answered specially and do not replace the kept prompt tools.

Thread-title detection uses `x-codex-turn-metadata.thread_source == "thread_title"`. The response contains a short title derived from the first user line.

**Section sources**
- [responses.py:301-385](file://serve/responses.py#L301-L385)

### Structured Output Processing
Structured output follows this flow:

```mermaid
flowchart TD
    Start(["Generate text"]) --> Mode{"JSON mode?"}
    Mode -->|No| EmitText["Emit normal text deltas"]
    Mode -->|Yes| Collect["Collect structured text"]
    Collect --> Called{"Tool call made?"}
    Called -->|Yes| ReleaseBeside["Release beside tool call"]
    Called -->|No| Validate["Validate JSON object"]
    Validate --> Valid{"Valid?"}
    Valid -->|Yes| EmitFinal["Emit final message item"]
    Valid -->|No| Fail["Raise validation error"]
    EmitText --> Finish(["Finish response"])
    ReleaseBeside --> Finish
    EmitFinal --> Finish
    Fail --> Finish
```

**Diagram sources**
- [structured.py:80-160](file://serve/structured.py#L80-L160)
- [responses.py:560-640](file://serve/responses.py#L560-L640)

**Section sources**
- [structured.py:80-160](file://serve/structured.py#L80-L160)
- [responses.py:560-640](file://serve/responses.py#L560-L640)

## Dependency Analysis
The main dependency relationships are:

```mermaid
graph LR
    ServerPy["server.py"] --> ResponsesPy["responses.py"]
    ResponsesPy --> FrontendPy["frontend.py"]
    ResponsesPy --> StructuredPy["structured.py"]
    FrontendPy --> Template["chat_template.jinja"]
    TestResponsesPy["test_responses.py"] --> ResponsesPy
    TestResponsesPy --> FrontendPy
    TestResponsesPy --> ServerPy
```

**Diagram sources**
- [server.py:40-60](file://serve/server.py#L40-L60)
- [responses.py:1-40](file://serve/responses.py#L1-L40)
- [test_responses.py:1-40](file://serve/test_responses.py#L1-L40)

**Section sources**
- [server.py:40-60](file://serve/server.py#L40-L60)
- [responses.py:1-40](file://serve/responses.py#L1-L40)
- [test_responses.py:1-40](file://serve/test_responses.py#L1-L40)

## Performance Considerations
- Statelessness avoids server-side storage but requires sending the full conversation each time. Clients should reuse the conversation cache where possible.
- Merging leading system/developer messages stabilizes the prompt prefix, improving cache hit rates across turns.
- Codex compaction preserves prompt tools per conversation to avoid re-rendering long tool lists unnecessarily.
- Structured output holds generated text until validation completes, adding memory proportional to the structured answer.
- Tool result ordering sorts only within runs of tool messages, avoiding global sorting costs.
- Capability probing and image normalization are done once per request; repeated rendering uses the cached Jinja template.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide

### Common Validation Errors
| Symptom | Likely cause | Fix |
|---|---|---|
| Missing `input` | Request omitted conversation | Send `input` as a string or array |
| Unknown message role | Role not `user`, `assistant`, `system`, or `developer` | Use supported roles |
| Unsupported content part | Unsupported media type or missing URL | Use `input_text`/`text` or `input_image` with `image_url` |
| Damaged encrypted reasoning | Corrupted Strata encrypted payload | Regenerate or send readable reasoning content |
| Hosted tool used | Using built-in hosted tool | Remove hosted tool or use a function/custom tool |
| Background response requested | Server does not support background jobs | Stream or wait synchronously |
| Context too long | Prompt exceeds engine context | Shorten conversation or reduce tool definitions |

### Error Shape
All Responses-level errors follow this structure:
```json
{
  "error": {
    "message": "human-readable explanation",
    "type": "invalid_request_error",
    "param": "field.path",
    "code": "optional_code"
  }
}
```

Stream failures after connection begin use:
```json
{
  "type": "response.failed",
  "response": {
    "status": "failed",
    "error": {
      "code": "...",
      "message": "..."
    }
  }
}
```

**Section sources**
- [responses.py:21-40](file://serve/responses.py#L21-L40)
- [responses.py:61-160](file://serve/responses.py#L61-L160)
- [responses.py:451-490](file://serve/responses.py#L451-L490)
- [responses.py:640-690](file://serve/responses.py#L640-L690)

### Migration Guidance for Codex CLI and Other Consumers

#### From Stored Responses to Stateless Conversations
- Stop using `previous_response_id`.
- Send the complete conversation in `input`, including prior reasoning, message, and function-call items.
- Do not rely on server-side `conversation` storage.

#### From Chat Completions to Responses
- Map system prompts to `instructions` and leading `developer` messages.
- Map assistant reasoning to `reasoning` items with `reasoning_text`.
- Map assistant tool calls to `function_call` or `custom_tool_call` items.
- Map tool results to `function_call_output` or `custom_tool_call_output`.
- Expect typed events rather than raw token streams.

#### Structured Output Migration
- Use `text.format.type = "json_object"` for simple JSON-object answers.
- Use `text.format.type = "json_schema"` for strict schema validation.
- Remember that schemas apply only to the final answer; tool-call turns remain unstructured.
- Install the optional `jsonschema` package if you need full JSON Schema validation.

#### Tool Organization Migration
- Replace hosted tools with equivalent function or custom tools.
- Group related functions under a namespace to match Codex expectations.
- Preserve call IDs when reconstructing function-call history so results stay ordered correctly.

**Section sources**
- [responses.py:1-40](file://serve/responses.py#L1-L40)
- [responses.py:226-300](file://serve/responses.py#L226-L300)
- [responses.py:301-385](file://serve/responses.py#L301-L385)
- [structured.py:80-160](file://serve/structured.py#L80-L160)

## Conclusion
Strata’s Responses API is a stateless bridge between client conversations and the internal chat template. It normalizes instructions, developer messages, reasoning, function calls, and tool outputs into a stable prompt, emits OpenAI-style typed events, and supports structured final answers. The design prioritizes compatibility with Codex CLI, conversation-cache stability, and clear error reporting, while keeping server-side state minimal.

[No sources needed since this section summarizes without analyzing specific files]