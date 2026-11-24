# MCP Server Integration

<cite>
**Referenced Files in This Document**   
- [MCP_SERVER.md](file://docs/MCP_SERVER.md)
- [mcp.py](file://serve/mcp.py)
- [mcp_fake_server.py](file://serve/mcp_fake_server.py)
- [test_mcp.py](file://serve/test_mcp.py)
- [server.py](file://serve/server.py)
- [runconfig.py](file://serve/runconfig.py)
- [strata_mcp.py](file://tools/strata_mcp.py)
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
This document explains how Strata integrates with the Model Context Protocol (MCP). It covers two distinct integration directions:

- **Strata as an MCP client**: The web chat can call tools exposed by external MCP servers, turning model reasoning into tool calls executed over stdio or Streamable HTTP.
- **Strata as an MCP server**: `tools/strata_mcp.py` lets an AI assistant manage a Strata installation, install models, start and stop the model server, check status, run diagnostics, and connect clients.

The documentation also documents the protocol expectations, message formats, connection lifecycle, configuration, error handling, security considerations, debugging techniques, and performance characteristics.

## Project Structure
The MCP integration is implemented in Python under `serve/`, with a separate MCP server for AI assistants under `tools/`.

```mermaid
graph TB
  subgraph "AI Assistant"
    Client["Claude Code / Cursor / VS Code / Codex"]
  end

  subgraph "Strata MCP Server"
    ToolsMCP["tools/strata_mcp.py"]
  end

  subgraph "Strata Web Server"
    Server["serve/server.py"]
    Hub["serve/mcp.py<br/>McpHub"]
    Stdio["StdioTransport"]
    Http["HttpTransport"]
  end

  subgraph "External MCP Servers"
    Fake["serve/mcp_fake_server.py"]
    Any["Any MCP server"]
  end

  Client -->|stdio MCP| ToolsMCP
  Server -->|tool loop| Hub
  Hub -->|initialize/tools/list/call| Stdio
  Hub -->|initialize/tools/list/call| Http
  Stdio -->|JSON-RPC lines| Fake
  Http -->|HTTP POST/event stream| Any
```

**Diagram sources**
- [strata_mcp.py:1-120](file://tools/strata_mcp.py#L1-L120)
- [mcp.py:1-120](file://serve/mcp.py#L1-L120)
- [mcp_fake_server.py:1-40](file://serve/mcp_fake_server.py#L1-L40)
- [server.py:4739-4765](file://serve/server.py#L4739-L4765)

**Section sources**
- [MCP_SERVER.md:1-205](file://docs/MCP_SERVER.md#L1-L205)
- [mcp.py:1-120](file://serve/mcp.py#L1-L120)
- [server.py:4739-4765](file://serve/server.py#L4739-L4765)

## Core Components
- **`tools/strata_mcp.py`**: An MCP server that exposes Strata management tools to AI assistants. It validates arguments against setup tables, manages background processes, reads logs, checks health endpoints, and keeps only its own process tree.
- **`serve/mcp.py`**: An MCP client inside Strata. It owns configured external MCP servers, negotiates initialization, lists tools, routes `tools/call`, supports stdio and Streamable HTTP transports, handles cancellation, timeouts, crashes, and result truncation.
- **`serve/mcp_fake_server.py`**: A minimal MCP server used by tests. It implements stdio and HTTP modes, pagination, errors, cancellation, large results, and process death.
- **`serve/server.py`**: Integrates MCP tool execution into the chat request pipeline and exposes `/mcp` state.
- **`serve/runconfig.py`**: Documents where MCP server configuration appears.
- **`serve/test_mcp.py`**: End-to-end tests for initialization, pagination, namespacing, error conversion, timeouts, truncation, crash recovery, cancellation, and HTTP transport behavior.

**Section sources**
- [strata_mcp.py:1-120](file://tools/strata_mcp.py#L1-L120)
- [mcp.py:1-120](file://serve/mcp.py#L1-L120)
- [mcp_fake_server.py:1-40](file://serve/mcp_fake_server.py#L1-L40)
- [server.py:4739-4765](file://serve/server.py#L4739-L4765)
- [test_mcp.py:1-60](file://serve/test_mcp.py#L1-L60)

## Architecture Overview
Strata has two MCP roles:

1. **Model calling your tools through MCP servers.**
   - The user configures one or more MCP servers.
   - Strata starts them lazily, lists their tools, and offers namespaced OpenAI function tools such as `<server>__<tool>`.
   - During a chat turn, if the model writes a call to a namespaced MCP tool, Strata executes it, collects results, and feeds them back into the model until completion or a round limit.

2. **AI assistant managing Strata through its MCP server.**
   - The assistant connects to `tools/strata_mcp.py` using stdio.
   - The assistant runs tools like `strata_status`, `strata_install`, `strata_start`, `strata_stop`, `strata_logs`, `strata_benchmark`, and `strata_connect_info`.

```mermaid
sequenceDiagram
  participant Model as "Model in chat"
  participant Server as "serve/server.py"
  participant Hub as "serve/mcp.py McpHub"
  participant Transport as "StdioTransport / HttpTransport"
  participant External as "External MCP server"

  Model->>Server: Chat request with strata_mcp opt-in
  Server->>Hub: template_tools()
  Hub-->>Server: Namespaced tool list
  Model->>Server: Writes <function=hub__tool>
  Server->>Hub: call(hub__tool, arguments)
  Hub->>Transport: initialize (if needed)
  Transport->>External: JSON-RPC initialize
  External-->>Transport: serverInfo + protocol
  Hub->>Transport: tools/list (paginated)
  Transport->>External: tools/list cursor
  External-->>Transport: tools[]
  Hub->>Transport: tools/call(name, arguments)
  Transport->>External: tools/call
  External-->>Transport: content blocks
  Transport-->>Hub: result
  Hub-->>Server: ok/text/truncated/ms
  Server-->>Model: Tool result appended to conversation
```

**Diagram sources**
- [mcp.py:200-538](file://serve/mcp.py#L200-L538)
- [server.py:4739-4765](file://serve/server.py#L4739-L4765)

## Detailed Component Analysis

### Strata as an MCP Client (`serve/mcp.py`)

#### Responsibilities
- Define MCP error types: `McpError`, `McpTimeout`, `McpCancelled`.
- Implement two transports:
  - `StdioTransport`: launches a subprocess, reads newline-delimited JSON-RPC on stdout/stderr, dispatches responses, and sends cancellations.
  - `HttpTransport`: posts JSON-RPC messages to a URL, supports event-stream answers, session IDs, and cleanup via `DELETE`.
- Manage one logical MCP server per configuration entry: initialization, protocol negotiation, paginated `tools/list`, and `tools/call`.
- Provide `McpHub`, which starts all servers, builds namespaced routes, generates OpenAI-compatible tool templates, and converts failures into safe text results.

#### Connection Lifecycle
1. `McpServer.start()` creates a transport and calls `initialize`.
2. It records `protocolVersion`, `serverInfo`, and notifies `notifications/initialized`.
3. It pages `tools/list` up to a bounded number of pages.
4. On failure, the server is marked `failed`; successful servers are `ready`.
5. On later calls, stopped or failed servers are restarted with backoff.

```mermaid
stateDiagram-v2
  [*] --> idle
  idle --> starting : "start()"
  starting --> ready : "initialize + tools/list succeed"
  starting --> failed : "initialize or tools/list error"
  ready --> stopped : "transport died"
  stopped --> starting : "next call restarts"
  failed --> starting : "next call after cooldown"
```

**Diagram sources**
- [mcp.py:200-538](file://serve/mcp.py#L200-L538)

#### Message Formats
- JSON-RPC 2.0 messages are either:
  - Single objects on stdio lines.
  - Arrays of JSON-RPC messages on stdio lines.
  - HTTP POST bodies returning either a single object or a list.
  - Event streams for `tools/call`, carrying progress notifications before the response.
- Cancellation uses `notifications/cancelled` with a `requestId`.
- The hub normalizes MCP content blocks into readable text, resource links, structured content, and size notes for binary media.

#### Error Handling
- Tool errors from MCP servers become text starting with `error:` so the model can react.
- Timeouts raise `McpTimeout`; cancellations raise `McpCancelled`.
- Crashed or expired sessions mark the server stopped or broken; subsequent calls attempt restart.
- Result text is capped at `max_result_chars`; oversized results set a truncation flag.

#### Configuration and Routing
- `McpHub` merges multiple servers into a route table.
- Tool names are cleaned and prefixed as `<server>__<tool>`.
- Duplicate names get suffixes when cleaning produces collisions.
- `template_tools()` returns OpenAI-style function schemas for the chat template.

**Section sources**
- [mcp.py:1-120](file://serve/mcp.py#L1-L120)
- [mcp.py:200-538](file://serve/mcp.py#L200-L538)
- [mcp.py:538-676](file://serve/mcp.py#L538-L676)
- [test_mcp.py:60-200](file://serve/test_mcp.py#L60-L200)

### External MCP Server Implementation Guide

#### Protocol Specification Summary
- Revision negotiated during `initialize`. Strata requests `2025-06-18`; the remote answer’s `protocolVersion` is recorded.
- Required methods:
  - `initialize`: return `protocolVersion`, `capabilities`, and `serverInfo`.
  - `tools/list`: support paging with `cursor` and `nextCursor`.
  - `tools/call`: accept `name` and `arguments`; return content blocks and optional `isError`.
- Optional notifications:
  - `notifications/cancelled` carries the cancelled `requestId`.
  - Progress notifications may precede `tools/call` results over event streams.
- Transports:
  - **stdio**: UTF-8 newline-delimited JSON-RPC.
  - **Streamable HTTP**: JSON POST, session ID in `Mcp-Session-Id`, event-stream answers for long calls.

#### Minimal Server Pattern
A working external MCP server should:
1. Reconfigure stdin/stdout/stderr to UTF-8.
2. Parse each line as JSON-RPC.
3. Respond to `initialize` with capabilities and server info.
4. Page `tools/list` with cursors.
5. Handle `tools/call` safely and return content blocks.
6. Honor `notifications/cancelled`.
7. For HTTP, require the initialized session ID and emit event-stream responses for `tools/call`.

```mermaid
flowchart TD
  Start(["Receive JSON-RPC"]) --> Init{"method == 'initialize'?"}
  Init -->|Yes| Initialize["Return serverInfo and capabilities"]
  Init -->|No| List{"method == 'tools/list'?"}
  List -->|Yes| ListTools["Return tools with cursor or nextCursor"]
  List -->|No| Call{"method == 'tools/call'?"}
  Call -->|Yes| Execute["Validate arguments and execute tool"]
  Execute --> Result["Return content blocks and isError"]
  Call -->|No| Notify{"notification?"}
  Notify -->|Yes| Ignore["Ignore notification"]
  Notify -->|No| Unknown["Return unknown method error"]
```

**Diagram sources**
- [mcp_fake_server.py:1-172](file://serve/mcp_fake_server.py#L1-L172)
- [mcp.py:200-538](file://serve/mcp.py#L200-L538)

#### Example Integrations
- **Echo/fail/sleep/big/die/add**: Demonstrates text results, error results, delays, large outputs, process death, and integer math.
- **Pagination**: `--page N` exercises client paging behavior.
- **HTTP mode**: `--http PORT` serves Streamable HTTP with session management and event-stream tool results.

These examples show how to implement common patterns without an MCP SDK.

**Section sources**
- [mcp_fake_server.py:1-172](file://serve/mcp_fake_server.py#L1-L172)
- [test_mcp.py:1-200](file://serve/test_mcp.py#L1-L200)

### Strata as an MCP Server (`tools/strata_mcp.py`)

#### Purpose
This file is not the same feature as `serve/mcp.py`. It is an MCP server for AI assistants to manage Strata itself. It uses only the Python standard library and can run before Strata’s virtual environment exists.

#### Available Tools
- `strata_status`: Health, installed components, hardware summary, and recommendations.
- `strata_models`: Families, sizes, download sizes, RAM requirements, context lengths, and PC fit.
- `strata_install`: Plan and run setup with schema-validated arguments.
- `strata_start`: Start an installed model and wait for readiness.
- `strata_stop`: Unload the model and terminate the managed server process.
- `strata_logs`: Read recent server, engine, or setup logs.
- `strata_benchmark`: Run a fixed benchmark request and report throughput.
- `strata_connect_info`: Provide base URLs, model identifiers, and client settings.

All tools return JSON with a one-line summary and structured content.

#### Argument Validation and Safety
- Every argument is validated against strict schemas: type, enum, range, pattern, length, and control-character checks.
- Commands are passed as argument lists, never through a shell.
- Only the current Strata folder, its data directory, and carefully constrained new directories are allowed.
- Network exposure is restricted to localhost; experimental options are omitted.
- Process identity includes PID and start time, preventing accidental termination of unrelated processes.

#### Connection Lifecycle
- The server prints a ready diagnostic to stderr and waits for stdio input.
- It negotiates MCP revisions and exposes its fixed tool set.
- Background processes (setup, model server) are tracked with identity tokens and logs written to `.strata-mcp/`.

```mermaid
sequenceDiagram
  participant Assistant as "AI assistant"
  participant StrataMCP as "tools/strata_mcp.py"
  participant Setup as "setup.py"
  participant Engine as "Strata model server"

  Assistant->>StrataMCP: strata_install(plan)
  StrataMCP->>StrataMCP: validate_schema()
  StrataMCP-->>Assistant: plan with download size and command
  Assistant->>StrataMCP: strata_install(confirm=true)
  StrataMCP->>Setup: spawn_detached(...)
  Setup-->>StrataMCP: .strata-mcp/setup.log
  Assistant->>StrataMCP: strata_start(model, port)
  StrataMCP->>Engine: GET /health repeatedly
  Engine-->>StrataMCP: healthy
  StrataMCP-->>Assistant: running
```

**Diagram sources**
- [strata_mcp.py:200-549](file://tools/strata_mcp.py#L200-L549)
- [MCP_SERVER.md:1-205](file://docs/MCP_SERVER.md#L1-L205)

#### Security Considerations
- No shell execution.
- Strict path allowlist for `data_dir`.
- Localhost-only operations.
- Protected process termination using recorded start times.
- Requires explicit confirmation before large downloads.
- Experimental features are excluded.

**Section sources**
- [strata_mcp.py:1-120](file://tools/strata_mcp.py#L1-L120)
- [strata_mcp.py:200-549](file://tools/strata_mcp.py#L200-L549)
- [MCP_SERVER.md:1-205](file://docs/MCP_SERVER.md#L1-L205)

### Chat Integration and Tool Execution Context

#### Request-Level Opt-In
MCP tools are offered only when the request explicitly enables them. In the web app, this is done with `strata_mcp: true`. Other clients do not see these tools unless they opt in.

#### Tool Loop
When enabled:
1. The server obtains namespaced MCP tool definitions.
2. If the model writes a call to one of those tools, Strata executes it through `McpHub`.
3. Events such as start, limit, call, and result are emitted back to the client.
4. Results are appended to the conversation and the model continues reasoning.
5. A maximum round limit prevents infinite tool loops.

```mermaid
sequenceDiagram
  participant User as "User"
  participant Web as "Web request"
  participant Service as "Service.run"
  participant MCP as "run_with_mcp"
  participant Hub as "McpHub"

  User->>Web: Chat with strata_mcp=true
  Web->>Service: prepare request
  Service->>MCP: run_with_mcp(messages, tools, mcp_names)
  MCP->>Hub: call(namespaced_tool, args)
  Hub-->>MCP: {ok, text, truncated, ms}
  MCP-->>Service: ("mcp", event)
  Service-->>Web: chunks including strata_mcp events
```

**Diagram sources**
- [server.py:4739-4765](file://serve/server.py#L4739-L4765)
- [server.py:4860-4955](file://serve/server.py#L4860-L4955)
- [server.py:5939-5963](file://serve/server.py#L5939-L5963)

#### State Management Across Requests
- MCP tool state lives in the external MCP server. Strata does not persist tool state between calls except through the remote server.
- Strata maintains local runtime state for MCP server lifecycle: status, error, tools, process information, and last-start timestamps.
- For Strata-as-MCP-server, persistent state is stored under `.strata-mcp/*.json`, recording managed process identity and logs.

**Section sources**
- [server.py:4739-4765](file://serve/server.py#L4739-L4765)
- [server.py:4860-4955](file://serve/server.py#L4860-L4955)
- [server.py:5939-5963](file://serve/server.py#L5939-L5963)
- [strata_mcp.py:200-549](file://tools/strata_mcp.py#L200-L549)

## Dependency Analysis

```mermaid
graph LR
  ServerPy["serve/server.py"] --> MCPPy["serve/mcp.py"]
  TestMCP["serve/test_mcp.py"] --> MCPPy
  TestMCP --> FakeMCP["serve/mcp_fake_server.py"]
  ToolsMCP["tools/strata_mcp.py"] -. "not imported by serve" .- MCPPy
```

- `serve/server.py` imports `McpCancelled` and `hub_from_config` from `serve/mcp.py`.
- `serve/test_mcp.py` imports `McpHub`, `hub_from_config`, and `McpCancelled`, plus the fake server.
- `tools/strata_mcp.py` is independent of `serve/mcp.py`; it is a separate MCP server for AI assistants.
- `serve/mcp.py` depends only on the Python standard library and no MCP SDK.

**Diagram sources**
- [server.py:63](file://serve/server.py#L63)
- [server.py:6825-6876](file://serve/server.py#L6825-L6876)
- [server.py:7096-7097](file://serve/server.py#L7096-L7097)
- [test_mcp.py:1-60](file://serve/test_mcp.py#L1-L60)

**Section sources**
- [server.py:63](file://serve/server.py#L63)
- [server.py:6825-6876](file://serve/server.py#L6825-L6876)
- [server.py:7096-7097](file://serve/server.py#L7096-L7097)
- [test_mcp.py:1-60](file://serve/test_mcp.py#L1-L60)

## Performance Considerations

### Latency
- Each MCP tool call adds network or subprocess latency.
- Initialization and `tools/list` happen once per server, but may be retried after crashes.
- Long-running tools should respond promptly to cancellation and progress updates.

### Throughput
- MCP tool results are joined into text and capped at `max_result_chars`. Large outputs are truncated to avoid overwhelming the model context.
- Pagination avoids loading every tool definition into memory at once.
- Background startup threads prevent slow server initialization from blocking the chat.

### Resource Isolation
- stdio servers run in their own process groups on POSIX and use Windows job containment where available.
- HTTP servers keep session state and use dedicated threads for POST requests.
- The Strata MCP server isolates managed processes by PID and start time.

### Optimization Recommendations
- Prefer lightweight tools and small results.
- Use streaming or incremental output where possible.
- Cache stable metadata such as tool schemas and server info.
- Avoid blocking I/O in tool handlers; offload heavy work and report progress.
- Tune `timeout_s`, `max_result_chars`, `max_rounds`, and `start_timeout_s` according to workload.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide

### Debugging MCP Communication
- Enable `STRATA_DEBUG` to print MCP server stderr lines to the Strata process log.
- Use `serve/mcp_fake_server.py --http PORT` to inspect HTTP behavior, session IDs, and event streams.
- Set `FAKE_MCP_LOG` to append incoming calls and cancellations to a JSONL file.
- Inspect MCP server lifecycle through `GET /mcp` and the server status returned by `McpHub.status()`.

### Common Issues
- **Tool not visible**: Ensure the request opts in with `strata_mcp: true` and the MCP server started successfully.
- **Timeouts**: Increase `timeout_s` or reduce tool work. Check whether the remote server honors cancellation.
- **Crashes mid-call**: Expect a stopped server; the next call attempts restart. Verify stderr logs and exit codes.
- **Truncation**: Large results exceed `max_result_chars`; reduce output size or paginate outside MCP.
- **HTTP session expired**: A 404 after a session ID indicates the remote server ended the session; the client will restart the server and obtain a new session.
- **Strata MCP server not ready**: Confirm the Strata folder, Python version, and `--root` path. Check `.strata-mcp/setup.log`, server logs, and engine logs.

**Section sources**
- [mcp.py:1-120](file://serve/mcp.py#L1-L120)
- [mcp.py:200-538](file://serve/mcp.py#L200-L538)
- [mcp_fake_server.py:1-172](file://serve/mcp_fake_server.py#L1-L172)
- [test_mcp.py:1-200](file://serve/test_mcp.py#L1-L200)
- [MCP_SERVER.md:1-205](file://docs/MCP_SERVER.md#L1-L205)

## Conclusion
Strata’s MCP integration separates two concerns clearly:

- `serve/mcp.py` makes Strata a robust MCP client for the web chat, supporting stdio and Streamable HTTP, lifecycle management, error conversion, cancellation, and safe tool routing.
- `tools/strata_mcp.py` makes Strata an MCP server for AI assistants, providing safe, schema-validated commands to install, start, monitor, and diagnose Strata.

Together, they enable secure tool-use workflows, predictable error behavior, testability through the fake server, and operational visibility for both model-driven tool use and assistant-driven Strata management.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Enabling MCP Servers in Strata
- Configure MCP servers in the run configuration under `"mcp_servers"` or pass a Claude Desktop-style configuration file with `--mcp-config`.
- The web app’s chat page requests MCP tools explicitly.
- The server loads hubs before serving requests and reports the number of configured MCP servers.

**Section sources**
- [server.py:6825-6876](file://serve/server.py#L6825-L6876)
- [server.py:7096-7097](file://serve/server.py#L7096-L7097)
- [runconfig.py:5-7](file://serve/runconfig.py#L5-L7)

### API Surface for MCP State
- `GET /mcp` returns the configured MCP servers and total tool count.
- When no MCP servers are configured, it returns an empty server list and zero tools.

**Section sources**
- [server.py:5448-5451](file://serve/server.py#L5448-L5451)