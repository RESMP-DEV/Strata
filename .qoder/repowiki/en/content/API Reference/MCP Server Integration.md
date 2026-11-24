# MCP Server Integration

<cite>
**Referenced Files in This Document**
- [serve/mcp.py](file://serve/mcp.py)
- [serve/mcp_fake_server.py](file://serve/mcp_fake_server.py)
- [serve/server.py](file://serve/server.py)
- [serve/test_mcp.py](file://serve/test_mcp.py)
- [tools/strata_mcp.py](file://tools/strata_mcp.py)
- [docs/MCP_SERVER.md](file://docs/MCP_SERVER.md)
</cite>

## Table of Contents
1. [Introduction](#introduction)
2. [Project Structure](#project-structure)
3. [Core Components](#core-components)
4. [Architecture Overview](#architecture-overview)
5. [Detailed Component Analysis](#detailed-component-analysis)
6. [Configuration and Setup](#configuration-and-setup)
7. [Tool Discovery and Routing](#tool-discovery-and-routing)
8. [Execution Flow and Error Handling](#execution-flow-and-error-handling)
9. [Result Conversion and Limits](#result-conversion-and-limits)
10. [Integration with the Strata Web App](#integration-with-the-strata-web-app)
11. [Performance Considerations](#performance-considerations)
12. [Troubleshooting Guide](#troubleshooting-guide)
13. [Conclusion](#conclusion)

## Introduction
This document explains how Strata integrates with external Model Context Protocol servers through `McpHub`. The integration lets the model call tools hosted by other MCP servers during a chat, while keeping those servers isolated from the rest of the application.

Two transports are supported:
- **stdio transport**: Strata starts a child process and communicates over newline-delimited JSON-RPC 2.0 on its standard input and output.
- **Streamable HTTP transport**: Strata sends JSON-RPC requests to an HTTP URL and accepts either a direct JSON response or an event stream.

The feature is opt-in for chat requests. It does not change ordinary API behavior unless the request explicitly enables it.

## Project Structure
The MCP client implementation lives under `serve/mcp.py`. Supporting pieces include:
- A fake MCP server used by tests and examples.
- The web server integration that exposes `/mcp` status and routes MCP-enabled chats.
- A separate MCP server file that lets an external AI assistant manage Strata itself; this is distinct from the MCP client described here.
- Tests that validate configuration, tool routing, error handling, timeouts, cancellation, truncation, and transport-specific behavior.

```mermaid
graph TB
    Client["Web App or API Client"] --> Server["serve/server.py<br/>HTTP endpoint /v1/chat/completions"]
    Server --> Hub["serve/mcp.py<br/>McpHub"]
    Hub --> Stdio["StdioTransport<br/>Child process"]
    Hub --> Http["HttpTransport<br/>HTTP /mcp"]
    Stdio --> FakeStdio["serve/mcp_fake_server.py<br/>stdio mode"]
    Http --> FakeHttp["serve/mcp_fake_server.py<br/>HTTP mode"]
    Hub --> Status["GET /mcp"]
```

**Diagram sources**
- [serve/server.py:5939-5963](file://serve/server.py#L5939-L5963)
- [serve/mcp.py:580-676](file://serve/mcp.py#L580-L676)
- [serve/mcp_fake_server.py:1-172](file://serve/mcp_fake_server.py#L1-L172)

**Section sources**
- [serve/mcp.py:1-25](file://serve/mcp.py#L1-L25)
- [serve/server.py:7-12](file://serve/server.py#L7-L12)
- [serve/mcp_fake_server.py:1-20](file://serve/mcp_fake_server.py#L1-L20)

## Core Components
- `McpHub`: central manager of configured MCP servers, their tools, and the namespaced routing table exposed to the model.
- `McpServer`: one logical server instance, including state, transport, discovery, restart logic, and per-call dispatch.
- `StdioTransport`: JSON-RPC over stdio for command-line MCP servers.
- `HttpTransport`: Streamable HTTP transport for URL-based MCP servers.
- `result_text`: converts MCP content blocks into plain text for the model.
- `hub_from_config`, `servers_from`, `settings_from`: configuration loaders and validators.

Key responsibilities:
- Start servers without blocking the main application.
- Discover tools through `initialize` and paginated `tools/list`.
- Map `<server>__<tool>` names back to the correct server and original tool name.
- Convert tool results to model-readable text and enforce result length limits.
- Report status through `GET /mcp`.

**Section sources**
- [serve/mcp.py:32-200](file://serve/mcp.py#L32-L200)
- [serve/mcp.py:201-540](file://serve/mcp.py#L201-L540)
- [serve/mcp.py:541-676](file://serve/mcp.py#L541-L676)

## Architecture Overview
At startup, Strata loads MCP configuration and creates one `McpServer` per entry. Each server is started in its own background thread. During initialization, Strata negotiates the MCP protocol, collects available tools, and marks the server ready when discovery succeeds. If discovery fails, the server stays failed but does not prevent the rest of the chat from working.

During a chat, the web server injects MCP tools only when the request opts in. The model sees OpenAI-style function tools named `<server>__<tool>`. When the model calls such a tool, Strata routes the call to the original server and converts the result back into prompt context.

```mermaid
sequenceDiagram
    participant Client as "Client"
    participant Web as "serve/server.py"
    participant Hub as "serve/mcp.py::McpHub"
    participant Srv as "serve/mcp.py::McpServer"
    participant Tr as "StdioTransport or HttpTransport"
    participant Ext as "External MCP server"

    Client->>Web: POST /v1/chat/completions with strata_mcp=true
    Web->>Hub: template_tools()
    Hub-->>Web: namespaced tools
    Web->>Hub: call("<server>__<tool>", arguments)
    Hub->>Srv: call(tool, arguments, timeout, cancel)
    Srv->>Tr: request("tools/call", params)
    Tr->>Ext: JSON-RPC tools/call
    Ext-->>Tr: MCP result or error
    Tr-->>Srv: raw result
    Srv-->>Hub: raw result
    Hub-->>Web: converted text result
    Web-->>Client: streaming chunks with strata_mcp events
```

**Diagram sources**
- [serve/server.py:5939-5963](file://serve/server.py#L5939-L5963)
- [serve/server.py:4740-4815](file://serve/server.py#L4740-L4815)
- [serve/mcp.py:580-676](file://serve/mcp.py#L580-L676)

## Detailed Component Analysis

### McpHub
`McpHub` owns all configured servers and produces two important views:
- A routing table mapping the model-facing name `<server>__<tool>` to `(server, original_tool_name)`.
- An OpenAI-compatible tool list built from each discovered tool’s schema.

It also controls lifecycle:
- `start()` launches each server in a daemon thread.
- `wait()` joins starting threads so callers can wait briefly after server startup.
- `routes()` recomputes the routing table, including tools from servers that previously became stopped.
- `call()` runs one tool, converts its result, applies `max_result_chars`, and returns a uniform result dictionary.

```mermaid
classDiagram
    class McpHub {
        +dict settings
        +dict servers
        +list threads
        -dict _routes
        +start(wait)
        +wait(timeout)
        +routes() dict
        +template_tools(exclude) list
        +openai_tools() list
        +call(name, arguments, cancel) dict
        +status() dict
        +close() void
    }

    class McpServer {
        +string name
        +dict cfg
        +dict settings
        +string kind
        +string status
        +string error
        +list tools
        +dict info
        +transport
        +float last_start
        +start() bool
        +call(tool, arguments, timeout, cancel) dict
        +close() void
    }

    class StdioTransport {
        +string kind
        +string name
        +subprocess proc
        +dict pending
        +int next_id
        +start()
        +alive() bool
        +request(method, params, timeout, cancel)
        +notify(method, params)
        +close()
    }

    class HttpTransport {
        +string kind
        +string name
        +string url
        +dict headers
        +string session
        +string protocol
        +start()
        +alive() bool
        +request(method, params, timeout, cancel)
        +notify(method, params)
        +close()
    }

    McpHub --> McpServer : "manages"
    McpServer --> StdioTransport : "uses"
    McpServer --> HttpTransport : "uses"
```

**Diagram sources**
- [serve/mcp.py:32-200](file://serve/mcp.py#L32-L200)
- [serve/mcp.py:201-540](file://serve/mcp.py#L201-L540)
- [serve/mcp.py:541-676](file://serve/mcp.py#L541-L676)

**Section sources**
- [serve/mcp.py:541-676](file://serve/mcp.py#L541-L676)

### StdioTransport
The stdio transport starts a subprocess using the configured `command`, `args`, `env`, and `cwd`. It reads stdout line-by-line as JSON-RPC messages and writes requests with unique IDs. It also captures stderr lines and keeps a short tail for error reporting.

Important behaviors:
- On Windows, executable resolution uses `shutil.which`; otherwise the configured command string is passed directly.
- Non-Windows processes are placed in a new session so they can be terminated together with their children.
- A reader thread handles stdout; another handles stderr.
- When the pipe closes, any pending requests receive a “server stopped” error.
- Cancellation sends `notifications/cancelled` before raising `McpCancelled`.

```mermaid
flowchart TD
    Start(["request()"]) --> Alive{"alive()?"}
    Alive -->|No| RaiseNotRunning["Raise McpError"]
    Alive -->|Yes| CreateSlot["Create slot with unique id"]
    CreateSlot --> Send["Write JSON-RPC message to stdin"]
    Send --> Wait["Wait on slot with timeout and cancel check"]
    Wait --> Cancelled{"cancel set?"}
    Cancelled -->|Yes| NotifyCancel["Send notifications/cancelled"]
    NotifyCancel --> RaiseCancelled["Raise McpCancelled"]
    Cancelled -->|No| Timeout{"deadline reached?"}
    Timeout -->|Yes| RaiseTimeout["Raise McpTimeout"]
    Timeout -->|No| ReadResponse["Read response from stdout"]
    ReadResponse --> ErrorMsg{"response has error?"}
    ErrorMsg -->|Yes| RaiseServerError["Raise McpError"]
    ErrorMsg -->|No| ReturnResult["Return result"]
```

**Diagram sources**
- [serve/mcp.py:32-200](file://serve/mcp.py#L32-L200)

**Section sources**
- [serve/mcp.py:32-200](file://serve/mcp.py#L32-L200)

### HttpTransport
The HTTP transport implements Streamable HTTP semantics:
- Every request is a POST to the configured URL.
- After `initialize`, the server may return an `Mcp-Session-Id` header that is reused.
- Responses can be JSON or an event stream containing progress notifications followed by the actual response.
- Cancellation is sent as a separate POST notification.
- A 404 after a session is established is treated as an expired session.

```mermaid
sequenceDiagram
    participant T as "HttpTransport"
    participant H as "urllib.request"
    participant S as "Remote MCP server"

    T->>H: POST initialize
    H-->>T: JSON response with optional Mcp-Session-Id
    T->>S: POST tools/list (with session and protocol headers)
    S-->>T: JSON tool page or event stream
    T->>S: POST tools/call
    S-->>T: Event stream with progress then result
    T->>S: POST notifications/cancelled (on cancel)
```

**Diagram sources**
- [serve/mcp.py:201-540](file://serve/mcp.py#L201-L540)

**Section sources**
- [serve/mcp.py:201-540](file://serve/mcp.py#L201-L540)

### McpServer
Each `McpServer` wraps one transport and manages:
- Startup, initialization, and tool discovery.
- Pagination through `nextCursor` up to a hard limit.
- Status transitions: `idle` → `starting` → `ready` | `failed`, and `ready` → `stopped` when the underlying transport ends.
- Restart-on-use: if a live server dies mid-call, the next call attempts to start it again. Failed-to-start servers are retried at most once every ten seconds.

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> starting : "start()"
    starting --> ready : "initialize + tools/list complete"
    starting --> failed : "initialization error"
    ready --> stopped : "transport ended"
    stopped --> starting : "next call"
    failed --> starting : "retry after cooldown"
```

**Diagram sources**
- [serve/mcp.py:201-540](file://serve/mcp.py#L201-L540)

**Section sources**
- [serve/mcp.py:201-540](file://serve/mcp.py#L201-L540)

## Configuration and Setup

### Where MCP servers are configured
MCP servers can be defined in two places:
1. The run configuration under `mcp_servers` or `mcpServers`.
2. A separate JSON file passed via `--mcp-config`, typically in Claude Desktop format.

When both sources define the same server name, the `--mcp-config` file wins.

### Supported fields
- **stdio server**:
  - `command`: required program path or executable name.
  - `args`: optional array of arguments.
  - `env`: optional object merged into the child process environment.
  - `cwd`: optional working directory for the child process.
- **HTTP server**:
  - `url`: required base URL, commonly ending in `/mcp`.
  - `headers`: optional object of additional HTTP headers.
- **Common fields**:
  - `disabled`: when `true`, the server entry is ignored.
  - `type`: the old `"sse"` value is rejected; Strata uses Streamable HTTP.

### Global MCP settings
Global settings come from the `mcp` block in the run configuration:
- `timeout_s`: positive number of seconds for tool execution. Default is 60.
- `start_timeout_s`: positive number of seconds for server initialization. Default is 120.
- `max_result_chars`: positive integer limiting tool result text. Default is 20,000.
- `max_rounds`: positive integer limiting MCP tool rounds per chat. Default is 8.

Invalid values cause startup to exit early rather than silently accept bad configuration.

### Example configurations

#### stdio server
A typical stdio server starts a Python script with arguments and inherits or extends the parent environment:
```jsonc
{
  "name": {
    "command": "python",
    "args": ["path/to/mcp_server.py"],
    "env": {"MY_VAR": "value"},
    "cwd": "/workspace"
  }
}
```

#### HTTP server
A Streamable HTTP server needs only a reachable URL and optional authentication headers:
```jsonc
{
  "name": {
    "url": "http://localhost:8080/mcp",
    "headers": {
      "Authorization": "Bearer secret-token"
    }
  }
}
```

#### Combining runconfig and --mcp-config
The test suite demonstrates:
- `mcp_servers` and `mcpServers` are both accepted.
- A server disabled in one source is still loaded if enabled elsewhere.
- `--mcp-config` can override entries with the same name.
- Missing files, malformed JSON, missing `mcpServers`, wrong types, zero/negative timeouts, and non-positive integers all fail fast.

**Section sources**
- [serve/mcp.py:580-676](file://serve/mcp.py#L580-L676)
- [serve/test_mcp.py:201-275](file://serve/test_mcp.py#L201-L275)

## Tool Discovery and Routing

### Discovery
After transport initialization, Strata calls `tools/list`. If pagination is used, it follows `nextCursor` until no cursor remains or the loop reaches a safe limit. Servers that do not support tools but expose prompts or resources are allowed to respond with a method-not-supported error during discovery; Strata treats that as “no tools” rather than a fatal failure.

### Naming convention
Tools are exposed to the model as `<server>__<tool>`. The server name and tool name are cleaned to alphanumeric characters, underscores, and hyphens. If cleaning produces a collision between two tools, a numeric suffix is appended.

### Routing
The routing table maps the namespaced name to:
- The owning `McpServer`.
- The original tool name.

When the model calls `fake__echo`, Strata looks up `fake` as the server and `echo` as the tool. This allows multiple servers to independently expose a tool named `search` without conflict.

### Exposing tools to the model
For MCP-enabled requests, `McpHub.template_tools()` builds OpenAI-style function definitions from each tool’s `inputSchema`. If a tool has no schema, Strata uses a generic object schema.

**Section sources**
- [serve/mcp.py:32-200](file://serve/mcp.py#L32-L200)
- [serve/mcp.py:541-676](file://serve/mcp.py#L541-L676)
- [serve/test_mcp.py:76-122](file://serve/test_mcp.py#L76-L122)

## Execution Flow and Error Handling

### Normal tool execution
1. The web server detects `strata_mcp: true` and injects MCP tools.
2. The model generates a call matching a namespaced tool.
3. `McpHub.call()` resolves the original server and tool.
4. `McpServer.call()` ensures the transport is alive; if not, it retries startup.
5. The transport sends `tools/call` with the original tool name and arguments.
6. The result is converted to text and wrapped in a uniform result dictionary.

### Errors become model-readable text
Errors are intentionally turned into text results rather than crashing the chat:
- A tool returning an MCP error (`isError`) becomes text starting with `error:`.
- JSON-RPC errors from the transport become text starting with `error:`.
- Unknown tool names become a descriptive error text.
- Crashes, timeouts, and cancelled operations are surfaced to the model instead of breaking the conversation.

### Timeouts
Both transports use a deadline-based wait. If the timeout expires, the operation reports a timeout error. For stdio, cancellation is attempted; for HTTP, a cancellation notification is sent asynchronously.

### Crashes and restarts
If a stdio server stops or an HTTP session becomes invalid, subsequent calls attempt to restart the server. A server that failed during initial startup is retried at most once every ten seconds to avoid busy loops.

### Cancellation
When a user cancels a chat while a tool is running, Strata raises `McpCancelled`. The stdio transport sends `notifications/cancelled` with the request ID; the HTTP transport sends the same notification as a background request. Tests verify that the fake server receives the cancellation event.

```mermaid
flowchart TD
    CallStart["Call <server>__<tool>"] --> Resolve["Resolve server and tool"]
    Resolve --> Found{"Found?"}
    Found -->|No| ErrorUnknown["Return error text"]
    Found -->|Yes| Alive{"Transport alive?"}
    Alive -->|No| Retry["Retry start()"]
    Retry --> RetryOk{"Restart succeeded?"}
    RetryOk -->|No| ErrorFailed["Return restart error text"]
    RetryOk -->|Yes| Dispatch["Dispatch tools/call"]
    Alive -->|Yes| Dispatch
    Dispatch --> Result{"Result ok?"}
    Result -->|No| ErrorText["Wrap as error text"]
    Result -->|Yes| Text["Convert content blocks to text"]
    Text --> Cap["Apply max_result_chars"]
    Cap --> Return["Return result"]
    ErrorText --> Cap
    ErrorUnknown --> Return
    ErrorFailed --> Return
```

**Diagram sources**
- [serve/mcp.py:541-676](file://serve/mcp.py#L541-L676)
- [serve/mcp.py:201-540](file://serve/mcp.py#L201-L540)

**Section sources**
- [serve/mcp.py:32-200](file://serve/mcp.py#L32-L200)
- [serve/mcp.py:201-540](file://serve/mcp.py#L201-L540)
- [serve/mcp.py:541-676](file://serve/mcp.py#L541-L676)
- [serve/test_mcp.py:123-200](file://serve/test_mcp.py#L123-L200)

## Result Conversion and Limits

### Converting MCP content to text
`result_text` walks the MCP `content` array and:
- Includes `text` blocks directly.
- Represents resource objects as readable descriptions.
- Shows resource links as text summaries.
- Omits binary image and audio data and prints a summary line.
- Falls back to JSON serialization for unknown block types.
- Also supports `structuredContent` when present.

### Truncation
If the converted text exceeds `max_result_chars`, Strata:
- Keeps the first N characters.
- Appends a note showing the full character count and the truncated limit.
- Marks the result as truncated.
- Returns the original full length in `chars`.

Tests show that large outputs are reduced to well below the limit while preserving enough information for the model to understand what was truncated.

**Section sources**
- [serve/mcp.py:541-676](file://serve/mcp.py#L541-L676)
- [serve/test_mcp.py:154-173](file://serve/test_mcp.py#L154-L173)

## Integration with the Strata Web App

### Opt-in mechanism
MCP tools are not automatically added to every request. The web server checks:
- Whether `Service.mcp` exists.
- Whether the request field `strata_mcp` is exactly boolean `true`.
- Whether there are usable MCP tools after building the template tool list.

Plain API clients see the normal tool-calling behavior. Only requests with `strata_mcp: true` receive namespaced MCP tools and the special `strata_mcp` event stream.

### Streaming MCP events
During an MCP-enabled chat, the server yields special events:
- `start`: MCP tool execution begins.
- `call`: the namespaced tool name, server, tool, and arguments.
- `result`: whether the call succeeded, the converted text, character counts, truncation flag, and timing.
- `limit`: when `max_rounds` is reached.
- `not run`: when the model’s turn ended inside a partial MCP call.

These events are embedded in streaming responses under a `strata_mcp` field. The web app consumes them to display tool activity, while the regular completion delta contains only the model’s final textual answer.

### Security and origin checking
Tests assert that cross-origin simple requests are rejected with a content-type error, and requests with a suspicious `Origin` header are rejected with a forbidden response. This protects the MCP-enabled flow from unintended browser-based access.

### GET /mcp status endpoint
The web server exposes `GET /mcp`, which returns:
- Per-server status, transport type, error, and metadata.
- Namespaced tools mapped back to original tool names.
- Total tool count.
- Active MCP settings.

When `api_key` is set, the `/mcp` endpoint requires authentication.

**Section sources**
- [serve/server.py:5939-5963](file://serve/server.py#L5939-L5963)
- [serve/server.py:4740-4815](file://serve/server.py#L4740-L4815)
- [serve/server.py:4860-4956](file://serve/server.py#L4860-L4956)
- [serve/server.py:5448-5451](file://serve/server.py#L5448-L5451)
- [serve/test_mcp.py:276-447](file://serve/test_mcp.py#L276-L447)

## Performance Considerations

### Background startup
Each MCP server starts in its own daemon thread. This prevents slow external setup, such as downloading packages, from delaying the chat server.

### Transport overhead
- stdio: one JSON-RPC message per line; a reader thread handles incoming messages, and a write lock serializes stdout writes.
- HTTP: each request is a separate POST; long-running tool calls may arrive as an event stream.

### Concurrency
- The hub uses locks around pending requests and per-server state.
- HTTP transport spawns a background thread for each POST so the caller can still observe cancellation and deadlines.
- The fake stdio server runs tool handlers on separate threads, allowing slow tools not to block cancellation handling.

### Result size
Large tool outputs should be considered carefully because they enter the model’s context. Use `max_result_chars` to prevent megabyte-sized trees or pages from overwhelming the prompt.

### Timeouts
Set `timeout_s` according to expected tool latency. Slow tools like network fetchers or benchmarks need higher values; interactive tools can use shorter values to keep the chat responsive.

[No sources needed since this section provides general guidance based on analyzed code paths]

## Troubleshooting Guide

### Common symptoms and causes
- **Server never starts**: Check `command`, `args`, `PATH`, and `cwd`. A missing executable or invalid config exits early.
- **Tools not visible**: Ensure `strata_mcp: true` is sent as a real boolean. Plain requests do not include MCP tools.
- **Timeouts**: Increase `timeout_s`. Verify the remote server responds within the configured time.
- **Crashes mid-call**: Look at the stdio server’s stderr or the HTTP server logs. The next call will retry startup.
- **Cancellation not received**: Confirm the client actually aborts the streaming request. The fake server logs cancellations when `FAKE_MCP_LOG` is set.
- **Too much output**: Reduce `max_result_chars` or adjust the MCP server to return smaller results.

### Debugging techniques
- Run the fake MCP server manually in stdio or HTTP mode to inspect its behavior.
- Set `FAKE_MCP_LOG` to record calls and cancellations from the fake server.
- Use `GET /mcp` to inspect server status, transport type, and discovered tools.
- Enable detailed logging where appropriate; the stdio transport echoes stderr lines when debugging is enabled.
- Validate MCP configuration by running the module as a script against a JSON config file.

### Using the provided example server
The repository includes `serve/mcp_fake_server.py`, which can be used for local testing:
- stdio mode: run the script directly; it listens on stdin/stdout.
- HTTP mode: run with an HTTP argument to listen locally at `/mcp`.
- Tools include echo, sleep, big output, deterministic failures, crashes, and simple arithmetic.

### External MCP server setup
For external MCP clients that want to manage Strata itself, use `tools/strata_mcp.py`. This is a separate MCP server for assistants such as Claude Code or Claude Desktop and is not the same as Strata’s MCP client.

**Section sources**
- [serve/mcp_fake_server.py:1-172](file://serve/mcp_fake_server.py#L1-L172)
- [serve/test_mcp.py:201-447](file://serve/test_mcp.py#L201-L447)
- [docs/MCP_SERVER.md:1-60](file://docs/MCP_SERVER.md#L1-L60)

## Conclusion
Strata’s MCP integration is a focused client layer around external MCP servers. It abstracts stdio and Streamable HTTP transports, discovers tools through the MCP protocol, and exposes them safely to the model under clear `<server>__<tool>` names. Errors, timeouts, crashes, and cancellations are converted into model-readable feedback so chats remain robust. The feature is opt-in through `strata_mcp: true`, configurable through `mcp_servers`, `mcpServers`, or `--mcp-config`, and limited through `max_result_chars` and `max_rounds` to protect context size and responsiveness.