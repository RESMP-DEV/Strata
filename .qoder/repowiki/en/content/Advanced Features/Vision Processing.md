# Vision Processing

<cite>
**Referenced Files in This Document**
- [server.py](file://serve/server.py)
- [images.py](file://serve/images.py)
- [test_vision_busy.py](file://serve/test_vision_busy.py)
- [test_vision_elastic.py](file://serve/test_vision_elastic.py)
- [TROUBLESHOOTING.md](file://docs/TROUBLESHOOTING.md)
- [DETAILS.md](file://docs/DETAILS.md)
- [INSTALL.md](file://docs/INSTALL.md)
- [AMD_HIP.md](file://docs/AMD_HIP.md)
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
This document explains Strata’s vision processing: how to enable the image encoder, configure the model’s multimodal projection file (`mmproj`), preprocess images, send them through the OpenAI-compatible API, and integrate visual embeddings with text generation across a conversation. It also covers context-window management for multimodal requests, multi-image handling, performance tuning, and common troubleshooting scenarios.

Vision is optional. When enabled during setup, Strata starts a separate `strata-vision` process that uses llama.cpp’s mtmd library and the model’s `mmproj` file to convert images into embeddings. The server then injects those embeddings into the generation command so the language model can attend to images alongside text.

## Project Structure
The vision path spans the Python HTTP service, the resident image encoder, and documentation describing setup and behavior:

- `serve/server.py`: HTTP endpoints, message preparation, image URL download, encoding orchestration, embedding file assembly, and the `GENI`/`BGENI` commands sent to the engine.
- `serve/images.py`: Optional `/v1/images/generations` endpoint for Qwen-Image-2.1-Turbo diffusion; not the same as the multimodal vision path, but it shares GPU-turn policy concepts.
- Documentation under `docs/`: installation, configuration, troubleshooting, and model-specific notes.

```mermaid
graph TB
    Client["OpenAI-compatible client"] --> Server["serve.server.HTTP endpoints"]
    Server --> Service["Service.prepare()"]
    Service --> Vision["Vision (strata-vision + mmproj)"]
    Vision --> Encoder["mtmd / mmproj image encoder"]
    Service --> Embeddings["Combined .sve embeddings file"]
    Service --> Engine["Engine.generate(..., embeddings=...)"]
    Engine --> Model["Language model with multimodal support"]
```

**Diagram sources**
- [server.py:3956-4046](file://serve/server.py#L3956-L4046)
- [server.py:4339-4342](file://serve/server.py#L4339-L4342)

**Section sources**
- [server.py:1-25](file://serve/server.py#L1-L25)
- [DETAILS.md:1261-1339](file://docs/DETAILS.md#L1261-L1339)

## Core Components
- **Vision encoder**: A resident `strata-vision` process started by `Vision.__init__`. It receives `--mmproj`, `--model`, optional `--gpu`, thread/token limits, and communicates via stdin/stdout using `ENC <image> <out>` lines. Results are cached by normalized image hash.
- **Image preprocessing**: Images arrive as base64 data URLs, HTTPS/HTTP URLs, or local file paths. Supported formats pass directly when recognized by the decoder; other formats are converted to PNG, with JPEG EXIF orientation correction and transparency handling.
- **Embedding assembly**: Per-request combined `.sve` files containing one encoded image per chunk, written to a temporary directory, optionally under Linux `/dev/shm`.
- **Generation integration**: After prompt encoding, image placeholders are expanded into image tokens, and the combined embeddings file path plus image keys are passed to the engine through `GENI`/`BGENI`.
- **Context window enforcement**: Prompt tokens plus image tokens are counted before answer room is computed. Requests that exceed the context are rejected rather than truncated.

**Section sources**
- [server.py:2274-2572](file://serve/server.py#L2274-L2572)
- [server.py:3956-4150](file://serve/server.py#L3956-L4150)
- [DETAILS.md:1261-1293](file://docs/DETAILS.md#L1261-L1293)

## Architecture Overview
The end-to-end flow from an image-bearing request to a model response is:

```mermaid
sequenceDiagram
    participant Client as "Client"
    participant HTTP as "HTTP Handler"
    participant Service as "Service.prepare()"
    participant Vision as "Vision"
    participant Engine as "Engine"
    participant Model as "Model"

    Client->>HTTP: POST /v1/chat/completions<br/>messages include image_url
    HTTP->>Service: prepare(messages, tools, kwargs)
    Service->>Service: encode_prompt(messages)
    Service->>Vision: download/load each image source
    Vision->>Vision: normalize(image bytes)
    Vision->>Vision: cache by SHA-256(normalized bytes)
    Vision->>Vision: write ENC line to strata-vision
    Vision-->>Service: (embeddings file path, image token count)
    Service->>Service: expand IMAGE_PAD into image tokens
    Service->>Service: combine all .sve files into one .sve
    Service->>Engine: generate(ids, max_new, sampling, embeddings=file_path)
    Engine->>Model: GENI/BGENI with embeddings and image keys
    Model-->>Engine: token stream
    Engine-->>Service: streamed token IDs
    Service-->>HTTP: OpenAI-style response
```

**Diagram sources**
- [server.py:3956-4046](file://serve/server.py#L3956-L4046)
- [server.py:4251-4342](file://serve/server.py#L4251-L4342)

## Detailed Component Analysis

### mmproj and Vision Configuration
The `vision` section tells Strata how to start `strata-vision`:

| Key | Meaning |
| --- | --- |
| `exe` | Path to the `strata-vision` executable. |
| `mmproj` | Path to the model’s multimodal projection GGUF file. |
| `model` | Path to the model used by the encoder. |
| `gpu` | Optional device selection forwarded to the encoder. |
| `threads` | Optional CPU thread limit for the encoder. |
| `max_tokens` | Maximum image tokens produced by the encoder. |
| `min_tokens` | Minimum image tokens, if explicitly configured. |
| `elastic` | Opt-in elastic mode: defer starting until the first picture. |
| `elastic_mib` | VRAM budget kept free for the encoder while elastic. |
| `elastic_idle_s` | Seconds without a picture after which the elastic encoder stops. |

Setup writes these values when you choose `--vision gpu` or `--vision cpu`. You can point `mmproj` at another quantization of the same model family, such as a Q8_0 variant, which reduces encoder memory on CPU runs.

```mermaid
flowchart TD
    Start(["Start Service"]) --> CheckVision{"Config has 'vision'?"}
    CheckVision -->|No| TextOnly["Run text-only engine"]
    CheckVision -->|Yes| ValidateArgs{"args contain '--vision'?"}
    ValidateArgs -->|No| AddFlag["Add '--vision' and possibly '--vram-reserve-mib'"]
    ValidateArgs -->|Yes| InitVision["Create Vision(cfg)"]
    InitVision --> LazyOrElastic{"lazy or elastic?"}
    LazyOrElastic -->|No| StartEncoder["Start strata-vision immediately"]
    LazyOrElastic -->|Yes| DeferStart["Defer start until first image"]
    StartEncoder --> Ready["READY line received"]
    DeferStart --> FirstPicture["First picture triggers _vision_up()"]
```

**Diagram sources**
- [server.py:2299-2334](file://serve/server.py#L2299-L2334)
- [server.py:2648-2659](file://serve/server.py#L2648-L2659)

**Section sources**
- [server.py:2299-2334](file://serve/server.py#L2299-L2334)
- [server.py:2648-2659](file://serve/server.py#L2648-L2659)
- [DETAILS.md:1261-1293](file://docs/DETAILS.md#L1261-L1293)

### Image Preprocessing Pipeline
The preprocessing pipeline handles three input kinds:

1. **Data URLs**: Decoded from base64.
2. **HTTPS/HTTP URLs**: Downloaded with a user agent and a 60-second timeout.
3. **Local file paths**: Read from disk; network paths are rejected.

Supported formats:

| Input format | Behavior |
| --- | --- |
| JPEG | Passes through unless EXIF rotation is detected; rotated JPEGs are corrected when Pillow is available. |
| PNG | Passes through. |
| BMP | Passes through. |
| GIF | Passes through. |
| WebP, TIFF, AVIF, and others | Converted to PNG via Pillow. |
| RGBA/LA/P with transparency | Pasted onto a white background so transparent areas do not become black. |
| Other non-RGB modes | Converted to RGB before saving as PNG. |

If a non-standard format requires Pillow, a missing-Pillow error is raised. If Pillow fails to open or process an image, a readable ValueError is returned instead of crashing the encoder.

```mermaid
flowchart TD
    Input["Image source"] --> Kind{"data URL, http(s), or local file?"}
    Kind -->|data URL| DecodeBase64["Decode base64 payload"]
    Kind -->|http(s)| Download["Download up to fixed URL limit"]
    Kind -->|local file| ReadFile["Read local file; reject network paths"]
    DecodeBase64 --> Normalize["Normalize image bytes"]
    Download --> Normalize
    ReadFile --> Normalize
    Normalize --> FormatCheck{"JPEG/PNG/BMP/GIF without rotation?"}
    FormatCheck -->|Yes| PassThrough["Return original bytes"]
    FormatCheck -->|No| Pillow["Open with Pillow"]
    Pillow --> CorrectOrientation["Apply EXIF orientation"]
    CorrectOrientation --> HandleTransparency["White background for transparency"]
    HandleTransparency --> ConvertRGB["Convert to RGB if needed"]
    ConvertRGB --> SavePNG["Save as PNG bytes"]
    SavePNG --> ReturnNormalized["Return normalized bytes"]
```

**Diagram sources**
- [server.py:2413-2473](file://serve/server.py#L2413-L2473)

**Section sources**
- [server.py:2413-2473](file://serve/server.py#L2413-L2473)

### Multimodal Message Handling and Context Window
When messages contain image parts:

1. The server extracts image sources.
2. Sources are downloaded outside the service FIFO so slow HTTP does not block other requests.
3. Encoding happens inside the FIFO while the engine is idle, avoiding concurrent GPU work between the text engine and the image encoder.
4. Each image placeholder is expanded into the number of tokens reported by the encoder.
5. All per-image `.sve` chunks are concatenated into one combined embeddings file.
6. The prompt is checked against the context window.
7. The combined embeddings file path and image keys are attached to generation.

Key constraints:

- **Context window**: If prompt tokens leave no room for any answer, the request is rejected. If `max_tokens` would exceed remaining room, it is either rejected or shortened depending on `fit_max_tokens`.
- **Image token expansion**: Placeholders are expanded only where the template writes them, so literal markers in user text are preserved.
- **Mismatch protection**: If the number of encoded images does not match the number of placeholders, a mismatch error is raised.

```mermaid
flowchart TD
    Messages["Messages with image_url parts"] --> ExtractImages["Extract image sources"]
    ExtractImages --> Download["Download URLs outside FIFO"]
    Download --> EncodeTurn["Encode images inside FIFO while engine is idle"]
    EncodeTurn --> ExpandTokens["Expand IMAGE_PAD into image-token slots"]
    ExpandTokens --> Combine["Concatenate .sve chunks into combined file"]
    Combine --> ContextCheck{"Fits in context window?"}
    ContextCheck -->|No| Reject["Reject with context-exceeded message"]
    ContextCheck -->|Yes| AttachEmbeddings["Attach embeddings path and image keys"]
    AttachEmbeddings --> Generate["Call Engine.generate(...)"]
```

**Diagram sources**
- [server.py:3956-4046](file://serve/server.py#L3956-L4046)
- [server.py:4042-4046](file://serve/server.py#L4042-L4046)

**Section sources**
- [server.py:3956-4150](file://serve/server.py#L3956-L4150)

### Integration with Text Generation
Visual embeddings reach the engine through two mechanisms:

- **Single-request generation**: `generate(ids, max_new, sampling, cancel, embeddings=combined_file)` sends a `GENI` command followed by the embeddings path and image keys.
- **Batched generation**: `BGENI` carries the same information for batched execution.

The engine matches images by their normalized byte hashes, not by embedding float values, so restarts or cache evictions still align correctly.

```mermaid
sequenceDiagram
    participant Service as "Service.run()"
    participant Engine as "Engine"
    participant Model as "Model"

    Service->>Engine: generate(prompt_ids, max_new, sampling, embeddings=path)
    Engine->>Model: GENI <left><keys> <path>
    Model-->>Engine: token stream
    Engine-->>Service: streamed token IDs
```

**Diagram sources**
- [server.py:1937-1937](file://serve/server.py#L1937-L1937)
- [server.py:1573-1573](file://serve/server.py#L1573-L1573)
- [server.py:1685-1685](file://serve/server.py#L1685-L1685)
- [server.py:4339-4342](file://serve/server.py#L4339-L4342)

**Section sources**
- [server.py:1519-1585](file://serve/server.py#L1519-L1585)
- [server.py:1685-1699](file://serve/server.py#L1685-L1699)
- [server.py:1937-1937](file://serve/server.py#L1937-L1937)
- [server.py:4251-4342](file://serve/server.py#L4251-L4342)

### Multi-Image Inputs
Strata supports multiple images in one message. For each image:

- The source is loaded and normalized once.
- The encoder returns an embeddings file path and the number of image tokens.
- The placeholder is expanded into that many token slots.
- All `.sve` chunks are appended into one combined file.
- Image keys are collected so the engine can correlate checkpoints with pictures.

There is no explicit per-request image count limit in the preprocessing code; practical limits come from context size, VRAM/RAM, and encoder output size.

**Section sources**
- [server.py:2473-2572](file://serve/server.py#L2473-L2572)
- [server.py:3956-4046](file://serve/server.py#L3956-L4046)

### Elastic Vision Encoder
When `elastic` is enabled, the encoder does not start with the server. Instead:

- The first image causes the service to reserve `elastic_mib` VRAM from the expert cache and start the encoder.
- Subsequent images reuse the running encoder.
- After `elastic_idle_s` without a new image, the encoder stops and the reserved VRAM is returned to the cache.
- Additional `POST /v1/vram` reserves stack on top of the encoder’s share.

This mode avoids keeping the encoder alive when no images are used, reducing idle VRAM pressure.

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Reserving : "first image arrives"
    Reserving --> Running : "encoder started"
    Running --> Running : "more images"
    Running --> Idle : "idle timeout"
    Idle --> Reserving : "next image arrives"
```

**Diagram sources**
- [server.py:2316-2334](file://serve/server.py#L2316-L2334)
- [server.py:3329-3388](file://serve/server.py#L3329-L3388)

**Section sources**
- [server.py:2316-2334](file://serve/server.py#L2316-L2334)
- [server.py:3329-3388](file://serve/server.py#L3329-L3388)
- [test_vision_elastic.py:1-123](file://serve/test_vision_elastic.py#L1-L123)

## Dependency Analysis
The vision path depends on several runtime components:

- **Python dependencies**: Pillow is optional but required for unsupported image formats and EXIF orientation correction.
- **External process**: `strata-vision` implements the actual multimodal encoding.
- **GPU resources**: Both the text engine and the encoder may use the GPU. Concurrent GPU work is avoided by serializing encoding through the service FIFO and by elastic/idle policies.
- **Disk/temporary storage**: Encoded images and combined `.sve` files live in a temporary directory; on Linux, `/dev/shm` is preferred when space permits.

```mermaid
graph TB
    Server["serve.server.py"] --> VisionClass["Vision class"]
    VisionClass --> Process["strata-vision process"]
    VisionClass --> Cache["Hash-based image cache"]
    VisionClass --> TempDir["Temporary /shm working directory"]
    Server --> ServicePrepare["Service.prepare()"]
    ServicePrepare --> EmbeddingFile["Combined .sve file"]
    Server --> EngineAPI["Engine.generate(embeddings=)"]
```

**Diagram sources**
- [server.py:2274-2572](file://serve/server.py#L2274-L2572)
- [server.py:3956-4046](file://serve/server.py#L3956-L4046)

**Section sources**
- [server.py:2274-2572](file://serve/server.py#L2274-L2572)
- [server.py:3956-4046](file://serve/server.py#L3956-L4046)

## Performance Considerations

### Choosing Between CPU and GPU Vision
- **CPU vision**: Uses the encoder on CPU cores. Typical cost is several seconds per image, scaling with image tokens and thread count.
- **GPU vision**: Requires NVIDIA or supported hardware. It reduces encoding latency to roughly fractions of a second but consumes additional VRAM.

Tuning knobs include:

- `--vision-tokens N` at setup, controlling maximum image tokens.
- `min_tokens` in the `vision` section.
- `threads` in the `vision` section.
- Using a smaller `mmproj` quantization, such as Q8_0, for CPU runs.

### Memory and Disk Patterns
- Each encoded image produces an `.sve` file. Combined files concatenate all images for one request.
- On Linux, combined files are placed in `/dev/shm` when there is enough free space; otherwise they fall back to the encoder’s temporary directory.
- The encoder caches encoded images by normalized byte hash to avoid re-encoding repeated pictures within a conversation.
- The cache evicts old entries beyond 64 items, except files still referenced by the current request.

### Avoiding Concurrent GPU Work
Encoding is deliberately serialized behind the service FIFO while the engine is idle. Starting encoding during an active generation request can stall the request because both processes compete for GPU resources.

### Multi-Image Optimization Tips
- Reuse images across turns when possible; the encoder’s hash cache avoids redundant work.
- Prefer JPEG or PNG inputs to avoid Pillow conversion overhead.
- Keep image dimensions reasonable; larger images produce more image tokens and increase both encoding time and context usage.
- Use `elastic` mode when images are intermittent, so the encoder does not hold VRAM continuously.

[No sources needed since this section provides general guidance derived from earlier sourced sections]

## Troubleshooting Guide

### Common Errors and Fixes

| Symptom | Likely Cause | Recommended Action |
| --- | --- | --- |
| `"this server was started without the vision encoder"` | Model was set up for text only. | Run setup again with `--vision gpu` or `--vision cpu`. |
| Pictures are slow | Encoder runs on CPU. | Use `--vision gpu`; expect lower latency but higher VRAM usage. |
| Windows blocks `strata-vision.exe` | Smart App Control or application-control policy. | Disable Smart App Control, or run setup with `--vision no` if only the encoder is blocked. |
| Vision encoder cannot start due to busy GPU | CUDA device is busy or unavailable, often under exclusive compute mode. | Check GPU state with tools like `nvidia-smi`; resolve Exclusive_Process or similar conditions. |
| Nonstandard image format raises a Pillow error | Missing Pillow or failed image decode. | Install Pillow or convert the image to JPEG/PNG first. |
| Context exceeded | Prompt plus image tokens plus requested output exceed context. | Shorten the conversation, reduce image count/resolution, or enable `fit_max_tokens`. |

### Specific Scenarios

#### Windows Smart App Control Blocking the Encoder
The server wraps subprocess startup errors and adds a human-readable hint pointing to Smart App Control settings or the `--vision no` option.

**Section sources**
- [server.py:84-91](file://serve/server.py#L84-L91)
- [TROUBLESHOOTING.md:23-31](file://docs/TROUBLESHOOTING.md#L23-L31)

#### GPU Busy or Unavailable During Vision Startup
The encoder startup error formatter detects CUDA busyness and suggests checking GPU status tools.

**Section sources**
- [test_vision_busy.py:1-52](file://serve/test_vision_busy.py#L1-L52)
- [server.py:2249-2271](file://serve/server.py#L2249-L2271)

#### Slow Vision Encoding
On CPU, encoding can take several seconds per image. GPU vision reduces this significantly. Thread count and `max_tokens` also affect speed.

**Section sources**
- [TROUBLESHOOTING.md:172-173](file://docs/TROUBLESHOOTING.md#L172-L173)
- [DETAILS.md:1261-1293](file://docs/DETAILS.md#L1261-L1293)

#### AMD/HIP Limitations
Some platforms currently rely on the CPU encoder for vision. Installation documentation reflects this limitation.

**Section sources**
- [AMD_HIP.md:52-52](file://docs/AMD_HIP.md#L52-L52)
- [INSTALL.md:72-72](file://docs/INSTALL.md#L72-L72)

## Conclusion
Strata’s vision processing integrates a separate `strata-vision` encoder with the main language model by converting images into embeddings and attaching them to generation commands. The system supports multiple image sources, normalizes and converts formats safely, enforces strict context-window limits, and coordinates GPU usage to avoid deadlocks. Proper configuration of `mmproj`, vision mode, and context sizing is essential for reliable multimodal conversations.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Practical Examples

#### Sending One Image Through the OpenAI-Compatible API
Send a message with an `image_url` part. The source can be:

- A base64 data URL.
- An HTTPS or HTTP URL.
- A local file path.

Example shape:

```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
      ]
    }
  ]
}
```

The server downloads or reads the image, encodes it, expands placeholders into image tokens, checks context capacity, and passes the resulting embeddings to the engine.

**Section sources**
- [DETAILS.md:1331-1339](file://docs/DETAILS.md#L1331-L1339)
- [server.py:3956-4046](file://serve/server.py#L3956-L4046)

#### Sending Multiple Images
Include multiple `image_url` parts in one message. Each image is independently loaded, normalized, encoded, and expanded into its own token slots.

```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Compare these two photos."},
        {"type": "image_url", "image_url": {"url": "..."}},
        {"type": "image_url", "image_url": {"url": "..."}}
      ]
    }
  ]
}
```

**Section sources**
- [server.py:2473-2572](file://serve/server.py#L2473-L2572)
- [server.py:3956-4046](file://serve/server.py#L3956-L4046)

#### Optimizing Vision Performance
- Use `--vision gpu` when supported to reduce encoding latency.
- Tune `--vision-tokens` during setup to control maximum image tokens.
- Use `min_tokens` in the `vision` section when needed.
- Choose a lighter `mmproj` quantization for CPU runs.
- Adjust `threads` in the `vision` section.
- Enable `elastic` mode for intermittent vision workloads.
- Avoid sending unnecessarily large or high-resolution images.

**Section sources**
- [DETAILS.md:1261-1293](file://docs/DETAILS.md#L1261-L1293)
- [server.py:2299-2334](file://serve/server.py#L2299-L2334)
- [test_vision_elastic.py:1-123](file://serve/test_vision_elastic.py#L1-L123)