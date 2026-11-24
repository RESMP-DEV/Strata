# Getting Started

<cite>
**Referenced Files in This Document**   
- [README.md](file://README.md)
- [docs/INSTALL.md](file://docs/INSTALL.md)
- [docs/TROUBLESHOOTING.md](file://docs/TROUBLESHOOTING.md)
- [docs/AMD_HIP.md](file://docs/AMD_HIP.md)
- [docs/INTEL_ARC.md](file://docs/INTEL_ARC.md)
- [setup.py](file://setup.py)
- [requirements.txt](file://requirements.txt)
- [SETUP.bat](file://SETUP.bat)
- [START-HERE.bat](file://START-HERE.bat)
- [setup.sh](file://setup.sh)
- [update.sh](file://update.sh)
- [serve/server.py](file://serve/server.py)
- [serve/frontend.py](file://serve/frontend.py)
</cite>

## Table of Contents
1. [Introduction](#introduction)
2. [What You Need](#what-you-need)
3. [Installation](#installation)
4. [First Run and First API Call](#first-run-and-first-api-call)
5. [Web Interface](#web-interface)
6. [Common Problems and Fixes](#common-problems-and-fixes)
7. [Quick Reference](#quick-reference)
8. [Conclusion](#conclusion)

## Introduction
Strata is a local inference engine that runs the Qwen3.8-Flash-Next 125B mixture-of-experts model on your own computer. It downloads and prepares the model, exposes an OpenAI-compatible API at `http://127.0.0.1:8080`, and includes a browser-based chat interface. The README describes Strata as a way to run this large model on a normal PC without sending data to a remote server.

This guide focuses on getting you from installation to your first conversation and first API call with minimal confusion.

**Section sources**
- [README.md:1-40](file://README.md#L1-L40)

## What You Need

### Supported Hardware
| Area | Requirement | Notes |
| --- | --- | --- |
| **GPU** | NVIDIA RTX 20, 30, 40, or 50 series; AMD Radeon RX 7900 XT / XTX, RX 7800 XT / 7700 XT, RX 9060 XT, RX 9070 / 9070 XT, or Radeon AI PRO R9700; Intel Arc is experimental | 12 GB VRAM or more is recommended. NVIDIA 8 GB can run but slowly. |
| **RAM** | 32 GB or more; 64 GB runs every normal size | A larger GPU reduces RAM pressure. |
| **CPU** | x86-64 with AVX2 (typical desktop CPU from roughly the last eight years) | Older CPUs without AVX2 are experimental and slow. |
| **Disk** | About 70–80 GB free for the model, plus about 6 GB for the MTP draft layer and around 1 GB extra if images are enabled | NVMe SSD is strongly recommended. |
| **OS** | Windows 10/11, or Linux | Ubuntu 22.04/24.04 get many dependencies installed automatically by setup. |
| **Drivers** | Current NVIDIA driver 580 or newer, or current AMD Adrenalin driver on Windows; Linux uses the kernel’s `amdgpu` driver | Only drivers are installed manually; Python, packages, engine, and model are set up for you. |

The project header also lists NVIDIA RTX 20–50 and supported AMD cards as the main consumer path, with experimental support for older GPUs, Intel Arc, and pre-AVX2 CPUs through separate hardware guides.

**Section sources**
- [README.md:25-40](file://README.md#L25-L40)
- [docs/INSTALL.md:13-34](file://docs/INSTALL.md#L13-L34)
- [docs/AMD_HIP.md:1-30](file://docs/AMD_HIP.md#L1-L30)
- [docs/INTEL_ARC.md:1-25](file://docs/INTEL_ARC.md#L1-L25)

### Python Requirements
Strata installs its own private Python environment under `.venv/`. The requirements file states that it supports Python 3.10+, while the Windows launcher prefers installing Python 3.12 when none is available. On Linux, `setup.sh` looks for a Python interpreter with version 3.10+ and a working `venv` module.

The pinned Python dependencies include NumPy, Jinja2, regex, PyYAML, tqdm, requests, Pillow, psutil, and build tools such as CMake and Ninja.

| Item | Detail |
| --- | --- |
| **Python version** | 3.10+ required; installer targets 3.12 when possible |
| **Environment** | Private `.venv/` directory in the Strata folder |
| **System Python** | Not modified unless the system package manager installs missing components on Linux |
| **Key libraries** | NumPy, Jinja2, regex, PyYAML, tqdm, requests, Pillow, psutil, CMake, Ninja |

**Section sources**
- [requirements.txt:1-19](file://requirements.txt#L1-L19)
- [START-HERE.bat:1-52](file://START-HERE.bat#L1-L52)
- [setup.sh:1-56](file://setup.sh#L1-L56)

## Installation

### Installation Overview
Strata’s one-time setup process checks your GPU, RAM, disk space, and CPU; asks a few questions about the model, context length, and image support; installs Python packages into `.venv`; gets the ready-made engine (or builds it when necessary); downloads the model; prepares the model pack and MTP layer; and starts the server.

```mermaid
flowchart TD
    Start["Start installer"] --> Check["Check GPU, RAM, disk, CPU, drivers"]
    Check --> Questions["Ask model, context, and vision options"]
    Questions --> Packages["Install Python packages into .venv"]
    Packages --> Engine["Get ready-made engine or compile one"]
    Engine --> Model["Download model and optional vision encoder"]
    Model --> Prepare["Prepare model pack and MTP draft layer"]
    Prepare --> Server["Start server on http://127.0.0.1:8080"]
    Server --> Browser["Open web interface"]
```

**Diagram sources**
- [setup.py:1-40](file://setup.py#L1-L40)

**Section sources**
- [setup.py:1-40](file://setup.py#L1-L40)

### Windows Installation
1. Download the Strata repository archive or clone it.
2. Unzip the archive if needed.
3. Double-click `START-HERE.bat`.
4. Answer the setup questions, or press Enter to accept recommended defaults.
5. Wait for the model download and first start. Your browser should open `http://127.0.0.1:8080`.
6. To change settings or install another model later, double-click `SETUP.bat`.

`SETUP.bat` is a thin wrapper that calls `START-HERE.bat --setup`. `START-HERE.bat` installs Python 3.12 if needed, creates `.venv/`, and then runs `setup.py`.

```mermaid
sequenceDiagram
    participant User as "User"
    participant Bat as "START-HERE.bat"
    participant Setup as "setup.py"
    participant Venv as ".venv/"
    participant Server as "Local server"

    User->>Bat: Double-click START-HERE.bat
    Bat->>Bat: Find or install Python 3.12
    Bat->>Venv: Create .venv
    Bat->>Setup: Run setup.py
    Setup->>Server: Start model and API
    Server-->>User: Open http://127.0.0.1:8080
```

**Diagram sources**
- [START-HERE.bat:1-52](file://START-HERE.bat#L1-L52)
- [SETUP.bat:1-3](file://SETUP.bat#L1-L3)
- [setup.py:1-40](file://setup.py#L1-L40)

**Section sources**
- [docs/INSTALL.md:35-56](file://docs/INSTALL.md#L35-L56)
- [SETUP.bat:1-3](file://SETUP.bat#L1-L3)
- [START-HERE.bat:1-52](file://START-HERE.bat#L1-L52)

### Linux/macOS Installation
On Linux, run:

```bash
./setup.sh
```

On macOS, use the same script pattern if your shell environment provides Python 3.10+ with `venv`; otherwise follow the general steps below.

1. Download the Strata repository archive or clone it.
2. Make sure Python 3.10+ is available.
3. Run `./setup.sh`.
4. Accept the recommended answers unless you have specific needs.
5. Wait for the engine and model preparation.
6. Open `http://127.0.0.1:8080` in your browser.

`setup.sh` detects whether a suitable Python interpreter exists, creates `.venv/`, and then executes `python setup.py` with the same arguments you passed to the shell script. On NixOS or when `STRATA_UV=1`, it can use `uv` to manage the environment.

```mermaid
flowchart TD
    Shell["Run ./setup.sh"] --> Detect["Find Python 3.10+ with venv"]
    Detect --> CreateVenv["Create .venv if missing"]
    CreateVenv --> InstallDeps["Install packages from requirements.txt"]
    InstallDeps --> RunSetup["Run python setup.py"]
    RunSetup --> StartModel["Start Strata server"]
```

**Diagram sources**
- [setup.sh:1-56](file://setup.sh#L1-L56)
- [requirements.txt:1-19](file://requirements.txt#L1-L19)
- [setup.py:1-40](file://setup.py#L1-L40)

**Section sources**
- [docs/INSTALL.md:58-67](file://docs/INSTALL.md#L58-L67)
- [setup.sh:1-56](file://setup.sh#L1-L56)

### AMD Radeon Cards
AMD installation follows the same user flow: `START-HERE.bat` on Windows and `./setup.sh` on Linux. If no usable NVIDIA card is found, setup chooses the AMD backend automatically; on mixed systems, pass `--backend hip`.

On Linux, setup may install ROCm into `.venv` when no compatible system ROCm 7 is present, then compile the engine for your card architecture. On Windows, the release ships a ready-made HIP engine and bundled ROCm libraries, so no manual ROCm SDK install is required.

| Platform | AMD notes |
| --- | --- |
| **Windows** | Use `START-HERE.bat`; setup selects AMD when no NVIDIA card is usable. |
| **Linux** | Use `./setup.sh`; ROCm may be installed into `.venv`, and the engine is compiled once. |
| **Images** | Images are processed through the CPU encoder (`--vision cpu`) in current AMD guidance. |
| **Multiple cards** | Layer splitting across AMD cards is supported through `--gpus`. |

**Section sources**
- [docs/INSTALL.md:69-88](file://docs/INSTALL.md#L69-L88)
- [docs/AMD_HIP.md:1-80](file://docs/AMD_HIP.md#L1-L80)

### Intel Arc Experimental Support
Intel Arc support is explicitly labeled experimental. There is no ready-made Intel engine in the release; the SYCL port lives under `sycl/` and is built from source on Linux. The documentation reports community measurements rather than maintained guarantees for Arc hardware.

For beginners, NVIDIA or AMD cards are the intended starting point. Try Intel Arc only after you are comfortable with Strata’s normal installation and troubleshooting paths.

**Section sources**
- [docs/INTEL_ARC.md:1-25](file://docs/INTEL_ARC.md#L1-L25)
- [docs/INTEL_ARC.md:105-169](file://docs/INTEL_ARC.md#L105-L169)

## First Run and First API Call

### Starting the Server
After setup finishes, Strata starts a local server listening on `http://127.0.0.1:8080`. The server exposes OpenAI-compatible endpoints, including chat completions, models listing, health checks, and other routes.

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/v1/chat/completions` | POST | OpenAI-compatible chat generation |
| `/v1/messages` | POST | Anthropic-compatible messages endpoint |
| `/v1/models` | GET | List available models |
| `/health` | GET | Health check |
| `/v1/status` | GET | Status information used by Docker and monitoring |

Any API key and model name are accepted locally, because the server is intended for local use. When exposing the server to other devices, always set an API key and bind deliberately.

**Section sources**
- [README.md:64-80](file://README.md#L64-L80)
- [serve/server.py:1-30](file://serve/server.py#L1-L30)

### Example Calls

#### Using cURL
Send a simple text message to the OpenAI-compatible chat endpoint:

```bash
curl -s \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Say hello briefly."}]}' \
  http://127.0.0.1:8080/v1/chat/completions
```

#### Using the OpenAI Python Client
If you already have the OpenAI client installed:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="anything",
)

response = client.chat.completions.create(
    model="qwen",
    messages=[{"role": "user", "content": "Explain Strata in one sentence."}],
)

print(response.choices[0].message.content)
```

#### Using Anthropic-Compatible Apps
Applications that expect the Anthropic Messages API can point their base URL to:

```
http://127.0.0.1:8080/v1/messages
```

#### Streaming Responses
The server supports streaming for both OpenAI Chat Completions and Anthropic Messages. For cURL, add `-N` and stream the JSON response lines. For the OpenAI client, enable streaming in the request parameters.

**Section sources**
- [serve/server.py:1-30](file://serve/server.py#L1-L30)
- [README.md:64-80](file://README.md#L64-L80)

## Web Interface

### Opening the Interface
After the first successful start, Strata opens `http://127.0.0.1:8080`. The README says the browser shows Chat, the live Monitor, and current settings.

At the web interface you can:
- Send messages to the local model.
- Select reasoning effort levels such as off, low, medium, or high.
- Attach images when vision was enabled during setup.
- View runtime information through the monitor.

Chats are stored in the browser’s local storage under `strata.*` keys, not on the server. Clearing site data removes local chat history.

```mermaid
flowchart TD
    User["Open http://127.0.0.1:8080"] --> Chat["Type a message in Chat"]
    Chat --> Request["Browser sends OpenAI-compatible request"]
    Request --> Server["Strata server processes request"]
    Server --> Engine["Engine generates tokens"]
    Engine --> Response["Response rendered in browser"]
```

**Diagram sources**
- [README.md:64-80](file://README.md#L64-L80)
- [serve/frontend.py:1-30](file://serve/frontend.py#L1-L30)

**Section sources**
- [README.md:64-80](file://README.md#L64-L80)
- [docs/INSTALL.md:160-197](file://docs/INSTALL.md#L160-L197)
- [serve/frontend.py:1-30](file://serve/frontend.py#L1-L30)

## Common Problems and Fixes

| Problem | Likely Cause | Fix |
| --- | --- | --- |
| **PC freezes or becomes very slow on first start** | Loading 35–55 GB into RAM and locking memory for the GPU | Wait 1–3 minutes; do not close the window. Reduce other memory-heavy programs. |
| **Installation stopped mid-download** | Network interruption or temporary failure | Run `START-HERE.bat` or `./setup.sh` again; setup resumes where it stopped. |
| **NVIDIA driver too old** | Driver version below 580 | Update the NVIDIA driver and restart before running setup again. |
| **Port 8080 is already in use** | Another instance of Strata or another service | Close the existing window, or start with a different port using `--port`. |
| **Windows blocks the engine** | Smart App Control or application-control policy | Disable Smart App Control temporarily, or run setup with `--vision no` if only the image encoder is blocked. |
| **Engine misbehaves after update** | New engine binary issue | Roll back the previous engine with `python setup.py --rollback-engine`. |
| **Git update fails due to rewritten history** | Repository history cleanup before October 2026 | Follow the update instructions or move the clone to the new history as documented. |
| **Engine does not compile on Linux** | CUDA toolkit mismatch or incompatible compiler | Install g++-14 or use a compatible CUDA version as described in the troubleshooting guide. |
| **Decode is slow and disk activity is heavy** | Free RAM is exhausted | Close other programs or choose a smaller model such as Q2_0 or IQ2_XS. |
| **Prompt exceeds context** | Conversation longer than configured context | Start a new chat or increase context through setup. |
| **AMD card not detected on Linux** | Kernel `amdgpu` driver not loaded for the card | Verify the driver is active and re-run setup. |
| **AMD engine exits early on Windows** | Missing or invalid ROCm environment variables or temporary folder | Clear `HIP_PATH`/`HIP_DEVICE_LIB_PATH`/`LLVM_PATH` and ensure `TEMP`/`TMP` points to a valid folder. |

The troubleshooting document also explains long cold-start behavior, huge-page configuration hints on Linux, checksum mismatches for downloaded engines, and driver-related crashes.

**Section sources**
- [docs/TROUBLESHOOTING.md:1-120](file://docs/TROUBLESHOOTING.md#L1-L120)
- [docs/TROUBLESHOOTING.md:121-200](file://docs/TROUBLESHOOTING.md#L121-L200)

## Quick Reference

### Commands
| Action | Windows | Linux/macOS |
| --- | --- | --- |
| Install and start | `START-HERE.bat` | `./setup.sh` |
| Change settings or install another model | `SETUP.bat` | `./setup.sh --setup` |
| Update Strata without starting the model | `UPDATE.bat` | `./update.sh` |
| Start server on a custom port | `START-HERE.bat --port 8081` | `./setup.sh --port 8081` |
| Force AMD backend | `START-HERE.bat --backend hip` | `./setup.sh --backend hip` |

### Recommended Choices for Beginners
| Situation | Recommendation |
| --- | --- |
| Uncertain which model to pick | Choose **IQ2_XS** with 48–64 GB RAM. |
| Only 32 GB RAM available | Use the **Coder** variant. |
| Best general quality among normal sizes | Full-expert **Q2_0**, **IQ2_XS**, or **IQ3_S**. |
| Want images | Enable images during setup; NVIDIA GPU encoding is faster when supported. |

**Section sources**
- [README.md:48-63](file://README.md#L48-L63)
- [docs/INSTALL.md:35-88](file://docs/INSTALL.md#L35-L88)

## Conclusion
You can run Strata locally by downloading the repository, letting the installer prepare Python, the engine, and the model, and then opening `http://127.0.0.1:8080`. From there, use the browser chat for quick tests or connect any OpenAI-compatible application to the local API. If something goes wrong during installation or startup, resume setup, check your drivers and available memory, and consult the troubleshooting guide for common errors.