# Model Packing Tools

<cite>
**Referenced Files in This Document**   
- [strata_pack.py](file://tools/strata_pack.py)
- [iq_pack.py](file://tools/iq_pack.py)
- [mtp_pack.py](file://tools/mtp_pack.py)
- [pack_layer.py](file://tools/pack_layer.py)
- [pack_index.py](file://tools/pack_index.py)
- [canonical_xcheck.py](file://tools/canonical_xcheck.py)
- [gguf_reader.py](file://tools/gguf_reader.py)
- [MODELS.md](file://docs/MODELS.md)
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
This document explains the model packing tools that convert raw GGUF model checkpoints into optimized Strata artifacts. The repository provides three complementary packers:

- **`tools/strata_pack.py`**: canonical quantized dense/embd packing and expert arena construction for Q2_0 models.
- **`tools/iq_pack.py`**: native i-quant packing (Q2_0, IQ2_XS, IQ3_XXS), with optional `experts.bin` extraction and base-pack reuse.
- **`tools/mtp_pack.py`**: preparation of the MTP draft-layer GGUF from BF16 tensors, including per-block 2-bit expert quantization.

Each tool reads a source GGUF or checkpoint material, produces an artifact directory containing packed data files, manifests or indices, and optionally tokenizer metadata. The engine later consumes these artifacts through loaders driven by the generated index files.

## Project Structure
The packing tools live under `tools/`:

| File | Responsibility |
|---|---|
| `tools/strata_pack.py` | Canonical strata-pack build, verify, and info; writes `manifest.json`, `dense.bin`, `embd.bin`, and delegates expert arena creation to `pack_layer`. |
| `tools/iq_pack.py` | Native i-quant packing, GGUF-native tensor serving, optional expert extraction, tokenizer export, and compatibility conversions. |
| `tools/mtp_pack.py` | Draft MTP layer GGUF from fetched BF16 tensors; supports Q2_0, Q4_0, and Q8_0 experts. |
| `tools/pack_layer.py` | Builds the fixed-layout expert blob used by the canonical Q2_0 pack. |
| `tools/pack_index.py` | Generates the engine’s flat text index for the canonical pack’s dense tensors. |
| `tools/canonical_xcheck.py` | Canonical dequantization mapping used as the reference for bit-exact verification. |
| `tools/gguf_reader.py` | Lightweight GGUF shard reader used by the packers. |
| `docs/MODELS.md` | Model family context for Qwen3.8-Flash-Next sizes and versions consumed by these packers. |

```mermaid
graph TB
    User["User"] --> SP["tools/strata_pack.py"]
    User --> IP["tools/iq_pack.py"]
    User --> MP["tools/mtp_pack.py"]

    SP --> PL["tools/pack_layer.py"]
    SP --> CC["tools/canonical_xcheck.py"]
    SP --> GR["tools/gguf_reader.py"]

    IP --> GR
    MP --> GR

    SP --> Manifest["manifest.json<br/>dense.bin<br/>embd.bin<br/>experts.bin"]
    IP --> IndexTxt["index.txt<br/>dense.bin<br/>tokenizer/<br/>native_experts.txt"]
    MP --> MTPGGUF["mtp-q*.gguf"]
```

**Diagram sources**
- [strata_pack.py:425-452](file://tools/strata_pack.py#L425-L452)
- [iq_pack.py:493-600](file://tools/iq_pack.py#L493-L600)
- [mtp_pack.py:134-193](file://tools/mtp_pack.py#L134-L193)
- [pack_layer.py:1-123](file://tools/pack_layer.py#L1-L123)

**Section sources**
- [strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)
- [iq_pack.py:1-602](file://tools/iq_pack.py#L1-L602)
- [mtp_pack.py:1-193](file://tools/mtp_pack.py#L1-L193)
- [pack_layer.py:1-123](file://tools/pack_layer.py#L1-L123)
- [pack_index.py:1-260](file://tools/pack_index.py#L1-L260)
- [MODELS.md:1-158](file://docs/MODELS.md#L1-L158)

## Core Components

### Strata Pack Builder (`tools/strata_pack.py`)
This is the canonical builder and verifier for the strata-pack format. It implements the documented pack layout and treats Python as the specification: if the C++ port disagrees, the Python implementation is authoritative.

Key responsibilities:
- Build canonical dense and embedding blobs from GGUF shards.
- Delegate expert arena construction to `pack_layer.py`.
- Record manifest metadata, including codebook values, alignment, shapes, offsets, and optional shard hashes.
- Verify packed tensors bit-exactly against the source shard using canonical dequantization.

Important implementation characteristics:
- Code packing stores one code per element, LSB-first, with multiple codes per byte depending on form width.
- Scale precision is FP16 only when the round-trip is exact; otherwise FP32 is stored.
- Expert arena bytes are not re-encoded; they are relaid out so that dequantizing the arena equals dequantizing the original GGML blocks.
- Verification refuses a pack built from a different shard than recorded unless explicitly limited.

```mermaid
flowchart TD
    Start(["strata_pack build"]) --> CheckOutput["Check output directory markers"]
    CheckOutput --> Prepare["Prepare manifest and alignment"]
    Prepare --> Experts["Delegate expert arena build"]
    Experts --> DenseEmb["Iterate non-expert tensors"]
    DenseEmb --> Canonicalize["Canonicalize codes/scales/offsets"]
    Canonicalize --> WriteBlob["Write aligned blob segments"]
    WriteBlob --> Manifest["Write manifest.json"]
    Manifest --> Hash["Optionally hash source shards"]
    Hash --> Done(["Build complete"])
```

**Diagram sources**
- [strata_pack.py:201-320](file://tools/strata_pack.py#L201-L320)
- [strata_pack.py:425-452](file://tools/strata_pack.py#L425-L452)

**Section sources**
- [strata_pack.py:1-200](file://tools/strata_pack.py#L1-L200)
- [strata_pack.py:201-452](file://tools/strata_pack.py#L201-L452)

### Native i-Quant Packer (`tools/iq_pack.py`)
This tool produces a native pack suitable for ordinary GGUF models such as Q2_0, IQ2_XS, and IQ3_XXS. Its design keeps quantized tensors in their GGUF form and serves them natively, while converting only the small projections the engine expects in specific float formats.

Key responsibilities:
- Discover multi-shard GGUF inputs and validate split metadata.
- Decide which tensors are served natively from the GGUF versus written into `dense.bin`.
- Convert selected tensors to the engine’s expected form: BF16, F16, or F32.
- Generate a flat `index.txt` and optional `extra.bin` for additional BF16 tensors.
- Export tokenizer data and chat template.
- Optionally extract expert blobs into `experts.bin` with a sidecar describing its source.

Compatibility behavior:
- Without `--compat-bf16`, tensors whose GGUF type differs from the engine’s expectation are refused.
- With `--compat-bf16`, rounding conversions are allowed and recorded in `conversions.json`.

```mermaid
flowchart TD
    StartIP(["iq_pack"]) --> ReadModel["Read GGUF shard(s)"]
    ReadModel --> ValidateSplit["Validate split metadata"]
    ValidateSplit --> Classify["Classify tensors: native vs dense"]
    Classify --> Convert["Convert selected tensors to engine form"]
    Convert --> WriteDense["Write dense.bin and index.txt"]
    WriteDense --> Tokenizer["Export tokenizer"]
    Tokenizer --> Experts{"--experts-bin?"}
    Experts -->|No| FinishIP["Finish without rewriting experts.bin"]
    Experts -->|Yes| ExtractExperts["Extract expert blobs"]
    ExtractExperts --> Sidecar["Write experts.bin.src.json"]
    Sidecar --> FinishIP
```

**Diagram sources**
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [iq_pack.py:201-492](file://tools/iq_pack.py#L201-L492)
- [iq_pack.py:493-602](file://tools/iq_pack.py#L493-L602)

**Section sources**
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [iq_pack.py:201-492](file://tools/iq_pack.py#L201-L492)
- [iq_pack.py:493-602](file://tools/iq_pack.py#L493-L602)

### MTP Draft Layer Packer (`tools/mtp_pack.py`)
This tool prepares the MTP draft layer as a Strata-compatible GGUF from BF16 tensors produced by `tools/mtp_fetch.py`. It does not run the model; it only packs and reports reconstruction error for sampled experts.

Key responsibilities:
- Load a manifest listing MTP tensors.
- Keep dense tensors as BF16 or F32 where needed.
- Quantize routed expert tensors using Q2_0, Q4_0, or Q8_0.
- Report relative RMS error for the first few experts.
- Write the resulting GGUF and a JSON report.

```mermaid
sequenceDiagram
    participant User as "User"
    participant MTP as "tools/mtp_pack.py"
    participant Manifest as "mtp-manifest.json"
    participant GGUF as "gguf-py writer"

    User->>MTP: Run with --src and --out
    MTP->>Manifest: Read tensor list
    MTP->>MTP: Select expert quantizer
    loop For each tensor
        alt Expert tensor
            MTP->>MTP: Stream experts and quantize
            MTP->>GGUF: Add quantized expert blob
        else 1-D norm
            MTP->>GGUF: Add F32 tensor
        else Dense tensor
            MTP->>GGUF: Add BF16 tensor
        end
    end
    MTP->>GGUF: Write header, KV, tensors
    MTP->>User: Write .report.json
```

**Diagram sources**
- [mtp_pack.py:1-193](file://tools/mtp_pack.py#L1-L193)

**Section sources**
- [mtp_pack.py:1-193](file://tools/mtp_pack.py#L1-L193)

### Expert Arena Builder (`tools/pack_layer.py`)
This module builds the fixed-layout expert blob required by the canonical strata-pack. Each layer contributes 512 expert blobs of exactly 1,382,400 bytes.

Key responsibilities:
- Read Q2_0 expert tensors from a hardcoded shard path.
- Interleave gate and up rows so fused passes can read both activations efficiently.
- Preserve code and scale bytes exactly so that dequantization remains bit-for-bit identical to the GGML reference.
- Emit a JSON manifest describing blob size, offsets, layers, and source tensor offsets.

```mermaid
flowchart TD
    StartPL(["pack_layer build"]) --> OpenShard["Open Q2_0 shard"]
    OpenShard --> IterateLayers["For each layer"]
    IterateLayers --> ReadRoles["Read gate, up, down expert roles"]
    ReadRoles --> Interleave["Interleave gate/up rows"]
    Interleave --> Concatenate["Concatenate codes and scales"]
    Concatenate --> AssertShape["Assert 512 experts × fixed blob size"]
    AssertShape --> WriteBlob["Write blob and layer record"]
    WriteBlob --> NextLayer{"More layers?"}
    NextLayer -->|Yes| IterateLayers
    NextLayer -->|No| WriteJSON["Write manifest.json"]
```

**Diagram sources**
- [pack_layer.py:1-123](file://tools/pack_layer.py#L1-L123)

**Section sources**
- [pack_layer.py:1-123](file://tools/pack_layer.py#L1-L123)

### Engine Index Generator (`tools/pack_index.py`)
This tool generates the engine’s flat text index for the canonical pack’s dense tensors. It deliberately avoids a new binary contract between Python and C++; instead, it emits readable lines with explicit kinds and plane sizes.

Key responsibilities:
- Read the canonical pack’s `manifest.json`.
- Compute engine-form plane sizes, widening FP16 scales to FP32 when necessary.
- Validate plane contiguity, shape divisibility, and manifest consistency.
- Emit `index.txt` with columns describing file, kind, offsets, shapes, quantization properties, and activation quantization class.

```mermaid
flowchart TD
    StartPI(["pack_index"]) --> ReadManifest["Read manifest.json"]
    ReadManifest --> IterateTensors["Iterate tensor entries"]
    IterateTensors --> DetermineKind["Determine engine kind"]
    DetermineKind --> ComputePlaneSizes["Compute src and dst plane sizes"]
    ComputePlaneSizes --> ValidatePlanes["Validate planes and widths"]
    ValidatePlanes --> AlignPool["Align destination pool offsets"]
    AlignPool --> WriteIndex["Write index.txt"]
```

**Diagram sources**
- [pack_index.py:1-260](file://tools/pack_index.py#L1-L260)

**Section sources**
- [pack_index.py:1-260](file://tools/pack_index.py#L1-L260)

## Architecture Overview
The packing pipeline moves from raw GGUF or BF16 checkpoints to engine-ready artifacts through well-defined stages.

```mermaid
graph TB
    subgraph "Source Artifacts"
        GGUF["GGUF Shard(s)"]
        BF16["BF16 Tensors"]
    end

    subgraph "Packing Stage"
        StrataPack["strata_pack.py"]
        IQPack["iq_pack.py"]
        MTPPack["mtp_pack.py"]
        PackLayer["pack_layer.py"]
        PackIndex["pack_index.py"]
    end

    subgraph "Runtime Artifacts"
        Manifest["manifest.json"]
        DenseEmb["dense.bin / embd.bin"]
        ExpertsBin["experts.bin"]
        IndexTxt["index.txt"]
        Tokenizer["tokenizer/"]
        MTPGGUF["mtp-q*.gguf"]
    end

    GGUF --> StrataPack
    GGUF --> IQPack
    BF16 --> MTPPack

    StrataPack --> PackLayer
    StrataPack --> Manifest
    StrataPack --> DenseEmb
    StrataPack --> ExpertsBin

    IQPack --> IndexTxt
    IQPack --> DenseEmb
    IQPack --> Tokenizer
    IQPack --> ExpertsBin

    MTPPack --> MTPGGUF
    PackIndex --> IndexTxt
```

**Diagram sources**
- [strata_pack.py:201-452](file://tools/strata_pack.py#L201-L452)
- [iq_pack.py:201-602](file://tools/iq_pack.py#L201-L602)
- [mtp_pack.py:134-193](file://tools/mtp_pack.py#L134-L193)
- [pack_layer.py:1-123](file://tools/pack_layer.py#L1-L123)
- [pack_index.py:99-260](file://tools/pack_index.py#L99-L260)

## Detailed Component Analysis

### Packing Workflow: Raw Checkpoint to Optimized Artifact
The canonical workflow has two main families:

1. **Canonical strata-pack (Q2_0)**
   - Input: GGUF shard(s).
   - Output: `manifest.json`, `dense.bin`, `embd.bin`, `experts.bin`.
   - Verification: bit-exact decode comparison against the source shard.

2. **Native i-quant pack (Q2_0, IQ2_XS, IQ3_XXS)**
   - Input: GGUF shard(s).
   - Output: `index.txt`, `dense.bin`, optional `extra.bin`, optional `experts.bin`, `tokenizer/`, optional `conversions.json`.
   - Compatibility: optional conversion of small projections to BF16/F16/F32.

3. **MTP draft layer**
   - Input: BF16 tensors and `mtp-manifest.json`.
   - Output: MTP GGUF and `.report.json`.

```mermaid
sequenceDiagram
    participant User as "User"
    participant GGUF as "GGUF Source"
    participant Packer as "Packing Tool"
    participant Index as "Engine Index"
    participant Runtime as "Strata Engine Loader"

    User->>Packer: Run build command
    Packer->>GGUF: Read tensors and metadata
    Packer->>Packer: Canonicalize or convert
    Packer->>Packer: Write packed blobs
    Packer->>Index: Write manifest/index
    Index-->>Runtime: Flat index and offsets
    Runtime->>Runtime: Load weights according to index
```

**Diagram sources**
- [strata_pack.py:201-452](file://tools/strata_pack.py#L201-L452)
- [iq_pack.py:201-602](file://tools/iq_pack.py#L201-L602)
- [pack_index.py:99-260](file://tools/pack_index.py#L99-L260)

**Section sources**
- [strata_pack.py:201-452](file://tools/strata_pack.py#L201-L452)
- [iq_pack.py:201-602](file://tools/iq_pack.py#L201-L602)
- [pack_index.py:99-260](file://tools/pack_index.py#L99-L260)

### Layer Packing Algorithms

#### Canonical Quantized Tensor Packing
The canonical packer converts raw GGUF bytes into canonical planes:
- Codes: packed integer codes.
- Scales: per-group FP16 or FP32 scale factors.
- Optional offsets: per-group bias values.
- Mapping metadata: codebook, block dimensions, group size, and shape.

Complexity considerations:
- Code packing is linear in the number of elements.
- Scale selection checks FP16 round-trip equality once per tensor.
- Verification reconstructs decoded values and compares bit-by-bit against the canonical reference.

```mermaid
flowchart TD
    StartC["Raw GGUF bytes"] --> Map["Lookup canonical mapping"]
    Map --> Encode["Encode codes and scales"]
    Encode --> ChooseScale{"FP16 round-trip exact?"}
    ChooseScale -->|Yes| UseFP16["Store FP16 scales"]
    ChooseScale -->|No| UseFP32["Store FP32 scales"]
    UseFP16 --> MaybeOffset{"Has offset?"}
    UseFP32 --> MaybeOffset
    MaybeOffset -->|Yes| StoreOffset["Store FP16 or FP32 offsets"]
    MaybeOffset -->|No| SkipOffset["Skip offset plane"]
    StoreOffset --> Planes["Codes + Scales + Optional Offsets"]
    SkipOffset --> Planes
    Planes --> Blob["Aligned blob segment"]
```

**Diagram sources**
- [strata_pack.py:1-200](file://tools/strata_pack.py#L1-L200)

**Section sources**
- [strata_pack.py:1-200](file://tools/strata_pack.py#L1-L200)

#### Expert Arena Layout
The expert arena is a fixed-size concatenation:
- Gate-up interleaved codes.
- Down codes.
- Gate-up FP16 scales.
- Down FP16 scales.

Each layer contains 512 experts, and every role tensor is reshaped so that one expert occupies a contiguous block. The layout is validated by asserting exact byte counts.

```mermaid
classDiagram
    class ExpertArena {
        +int blob_bytes
        +dict offsets
        +list layers
        +int n_layers
        +build(n_layers, out_path) dict
        +rebuild_role(blob, role) bytes
    }

    class LayerRecord {
        +int layer
        +int offset
        +dict role_offsets
    }

    ExpertArena --> LayerRecord : "contains"
```

**Diagram sources**
- [pack_layer.py:1-123](file://tools/pack_layer.py#L1-L123)
- [strata_pack.py:321-400](file://tools/strata_pack.py#L321-L400)

**Section sources**
- [pack_layer.py:1-123](file://tools/pack_layer.py#L1-L123)
- [strata_pack.py:321-400](file://tools/strata_pack.py#L321-L400)

#### Native Expert Extraction
The native expert extractor:
- Validates that all expert tensors have consistent expert counts across layers.
- Records absolute offsets in the source GGUF for each role.
- Supports per-role shard splits for models whose layers cross shard boundaries.
- Writes `native_experts.txt` as a completion marker after successful planning.

```mermaid
flowchart TD
    StartE["Expert layout planning"] --> FindExperts["Find expert tensors"]
    FindExperts --> ValidateCount["Validate expert count consistency"]
    ValidateCount --> ValidateShape["Validate 3-D shapes and whole blocks"]
    ValidateShape --> ResolveShards["Resolve source shards per role"]
    ResolveShards --> WriteLayout["Write native_experts.txt"]
    WriteLayout --> ExtractBin{"--experts-bin?"}
    ExtractBin -->|No| FinishE["Finish"]
    ExtractBin -->|Yes| WriteExperts["Write experts.bin"]
    WriteExperts --> WriteSidecar["Write experts.bin.src.json"]
    WriteSidecar --> FinishE
```

**Diagram sources**
- [iq_pack.py:421-590](file://tools/iq_pack.py#L421-L590)

**Section sources**
- [iq_pack.py:421-590](file://tools/iq_pack.py#L421-L590)

### Index Generation and Metadata Optimization
The canonical index generator computes engine-form sizes and validates the manifest-driven layout:
- BF16 and promoted F16 values may be reduced to 16 bits in the engine pool.
- FP16 scales are widened to FP32 in the engine because the loader reads them as 4-byte floats.
- Plane spans must be contiguous and match both derived and recorded sizes.

Optimization trade-offs:
- Reducing promoted 16-bit values saves gigabytes in the engine pool.
- Widening FP16 scales costs megabytes but avoids teaching kernel families a second scale width.

**Section sources**
- [pack_index.py:1-260](file://tools/pack_index.py#L1-L260)

### Command-Line Interfaces

#### `tools/strata_pack.py`
Subcommands:
- `build`: construct canonical pack.
- `verify`: bit-exact verification against source shard.
- `info`: print pack metadata.

Options:
- `--gguf`: source GGUF shard.
- `--out`: output directory.
- `--layers`: number of expert layers (default 48).
- `--skip-hash`: skip recording shard SHA-256.
- `--force`: rebuild into a directory that already holds a pack.
- `--limit`: verify only the first N tensors.
- `--expert-every`: verify every Nth expert per layer (default 32; set to 0 to disable).

Example usage patterns:
- Build a full canonical pack.
- Verify a pack against the same shard used during build.
- Inspect an existing pack’s file sizes and forms.

**Section sources**
- [strata_pack.py:425-452](file://tools/strata_pack.py#L425-L452)

#### `tools/iq_pack.py`
Options:
- `--gguf`: required GGUF shard 1.
- `--base`: optional Q2_0 canonical pack whose `dense.bin` may be reused.
- `--out`: required output directory.
- `--skip-experts`: rewrite the index without rebuilding experts.
- `--compat-bf16`: allow dequantization-based conversions to BF16.
- `--experts-bin`: write `experts.bin` extracted from the GGUF.

Example usage patterns:
- Standalone native pack from a GGUF.
- Native pack sharing dense weights with a base canonical pack.
- Native pack with compatibility conversions.

**Section sources**
- [iq_pack.py:493-602](file://tools/iq_pack.py#L493-L602)

#### `tools/mtp_pack.py`
Options:
- `--src`: directory containing BF16 tensors and `mtp-manifest.json`.
- `--experts`: expert quantizer choice: `q2_0`, `q4_0`, or `q8_0`.
- `--out`: output GGUF path.
- `--check-experts`: number of experts sampled for error reporting.

Example usage patterns:
- Build an MTP draft GGUF from BF16 tensors.
- Compare expert quantizers by inspecting the generated report.

**Section sources**
- [mtp_pack.py:134-193](file://tools/mtp_pack.py#L134-L193)

### Configuration Options and Output Formats

#### Canonical Pack Outputs
- `manifest.json`: canonical format version, alignment, tensor entries, expert arena metadata, optional shard hashes, and shard 2 tensor reference.
- `dense.bin`: canonical quantized and float tensors.
- `embd.bin`: token embedding tensor.
- `experts.bin`: fixed-layout expert arena.

#### Native i-Quant Pack Outputs
- `index.txt`: flat engine index.
- `dense.bin`: converted float tensors.
- `extra.bin`: additional BF16 tensors when present.
- `tokenizer/`: exported tokenizer and chat template.
- `native_experts.txt`: expert table describing GGUF-native expert locations.
- `experts.bin`: optional extracted expert blobs.
- `experts.bin.src.json`: sidecar describing expert source shards and expected size.
- `conversions.json`: records of compatibility conversions.

#### MTP Draft Layer Outputs
- `mtp-q*.gguf`: GGUF containing BF16 dense tensors and quantized experts.
- `<output>.report.json`: total bytes and per-tensor format and error information.

**Section sources**
- [strata_pack.py:201-400](file://tools/strata_pack.py#L201-L400)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [iq_pack.py:201-492](file://tools/iq_pack.py#L201-L492)
- [mtp_pack.py:134-193](file://tools/mtp_pack.py#L134-L193)

### Batch Processing and Parallel Packing
The current implementations process tensors sequentially within a single process:
- `strata_pack.py` iterates tensors and writes aligned segments.
- `iq_pack.py` streams shard tensors and writes temporary files before atomically replacing published outputs.
- `mtp_pack.py` streams experts one at a time to avoid materializing large fused tensors.
- `pack_layer.py` iterates layers and writes blobs sequentially.

There is no explicit multi-process parallel packing in these tools. Parallelism would require:
- Independent shard processing.
- Thread-safe asset writing.
- A final atomic publish step similar to the temporary-file pattern already used by `iq_pack.py`.

[No sources needed since this section provides general guidance based on observed sequential iteration]

### Validation Procedures
Validation is central to the packers:

- **Bit-exact verification**: `strata_pack.py verify` decodes every packed tensor and compares it with the canonical dequantization of the source shard.
- **Expert arena verification**: the tool rebuilds each role from the expert blob and checks the reconstructed values against the reference.
- **Manifest integrity**: the canonical verifier can compare the source shard hash recorded at build time.
- **Index validation**: `pack_index.py` checks plane contiguity, shape divisibility, derived plane sizes, and manifest consistency.
- **Split validation**: `iq_pack.py` validates GGUF split metadata and refuses mismatched shards.
- **Conversion audit**: `iq_pack.py` records whether compatibility conversions were exact or rounded.

```mermaid
flowchart TD
    StartV["Verification Entry"] --> Decode["Decode packed tensor"]
    Decode --> Reference["Compute canonical reference"]
    Reference --> Compare{"Values equal?"}
    Compare -->|Yes| NextTensor["Next tensor"]
    Compare -->|No| ReportError["Report mismatch"]
    NextTensor --> More{"More tensors?"}
    More -->|Yes| Decode
    More -->|No| ExpertCheck{"Verify experts?"}
    ExpertCheck -->|Yes| RebuildArena["Rebuild expert roles"]
    RebuildArena --> CompareExperts{"Arena values match?"}
    CompareExperts -->|Yes| Pass["PASS"]
    CompareExperts -->|No| Fail["FAIL"]
    ExpertCheck -->|No| Pass
```

**Diagram sources**
- [strata_pack.py:321-452](file://tools/strata_pack.py#L321-L452)
- [pack_index.py:99-260](file://tools/pack_index.py#L99-L260)

**Section sources**
- [strata_pack.py:321-452](file://tools/strata_pack.py#L321-L452)
- [pack_index.py:99-260](file://tools/pack_index.py#L99-L260)

### Troubleshooting Common Packing Failures

| Symptom | Likely Cause | Recommended Action |
|---|---|---|
| Build refuses to overwrite an existing directory | Output directory already contains pack markers. | Delete the directory, choose another `--out`, or use `--force`. |
| Verify reports shard hash mismatch | Pack was built from a different shard than currently supplied. | Supply the original shard or rebuild the pack. |
| Expert arena verification fails | Expert blob layout or source shard mismatch. | Rebuild with matching shard and inspect expert layer/expert/role mismatches. |
| Native pack refuses conversion | Small projection requires BF16 but `--compat-bf16` is not enabled. | Rerun with `--compat-bf16`, or fix the source GGUF. |
| Native pack cannot reuse base dense weights | Float tensor differs from the base model. | Reproduce the base pack from the same source or drop `--base`. |
| Native pack warns about existing `experts.bin` | Existing expert blob may belong to another source. | Remove it or rerun with `--experts-bin`. |
| Missing model shards | Multi-shard download incomplete. | Wait for the download to finish and ensure all `-0000N-of-0000M.gguf` files exist. |
| Unsupported or truncated tensor | Corrupted GGUF or unsupported shape. | Inspect the offending tensor name and regenerate the source shard. |
| Engine load rejects scale plane size | Manifest says FP16 scale but engine loader assumed FP32 width. | Regenerate the canonical pack and index; the bug described in the index generator is guarded by strict validation. |
| MTP report shows high expert error | Chosen expert quantizer is too aggressive. | Try a larger expert format or inspect the reported relative RMS error. |

**Section sources**
- [strata_pack.py:201-452](file://tools/strata_pack.py#L201-L452)
- [iq_pack.py:201-602](file://tools/iq_pack.py#L201-L602)
- [mtp_pack.py:134-193](file://tools/mtp_pack.py#L134-L193)
- [pack_index.py:99-260](file://tools/pack_index.py#L99-L260)

## Dependency Analysis
The packers depend on shared utilities rather than importing each other directly, except where delegation is intentional.

```mermaid
graph LR
    StrataPack["strata_pack.py"] --> CanonicalXCheck["canonical_xcheck.py"]
    StrataPack --> GgufReader["gguf_reader.py"]
    StrataPack --> PackLayer["pack_layer.py"]

    IQPack["iq_pack.py"] --> GgufReader

    MTPPack["mtp_pack.py"] --> GgufReader

    PackIndex["pack_index.py"] --> JSON["Python JSON"]
```

**Diagram sources**
- [strata_pack.py:1-40](file://tools/strata_pack.py#L1-L40)
- [iq_pack.py:1-40](file://tools/iq_pack.py#L1-L40)
- [mtp_pack.py:1-40](file://tools/mtp_pack.py#L1-L40)
- [pack_index.py:1-30](file://tools/pack_index.py#L1-L30)

Coupling observations:
- `strata_pack.py` depends on `pack_layer.py` for expert arena layout, keeping arena geometry in one place.
- All packers rely on `gguf_reader.py` for lightweight GGUF access.
- Canonical verification depends on `canonical_xcheck.py` as the reference dequantization mapping.
- `pack_index.py` is independent of runtime code and focuses on transforming manifest metadata into a loader-friendly index.

**Section sources**
- [strata_pack.py:1-40](file://tools/strata_pack.py#L1-L40)
- [iq_pack.py:1-40](file://tools/iq_pack.py#L1-L40)
- [mtp_pack.py:1-40](file://tools/mtp_pack.py#L1-L40)
- [pack_index.py:1-30](file://tools/pack_index.py#L1-L30)

## Performance Considerations
- **Sequential I/O dominates**: packing is mostly disk-bound, reading GGUF shards and writing aligned blobs.
- **Memory mapping**: `iq_pack.py` uses memory-mapped shard access to avoid loading entire files into RAM.
- **Streaming experts**: `mtp_pack.py` streams experts one at a time to avoid materializing large fused tensors.
- **Atomic publishes**: temporary files are replaced only after successful writes, reducing the risk of partial artifacts.
- **Hashing cost**: canonical pack hashing is intentionally noted as the slow part when shard fingerprints are recorded.
- **Engine pool optimization**: reducing promoted 16-bit values saves gigabytes; widening FP16 scales costs megabytes but simplifies the loader.

[No sources needed since this section provides general guidance derived from observed implementation details]

## Conclusion
The Strata model packing tools provide a layered approach to creating optimized artifacts:

- The canonical packer enforces bit-exact correctness for Q2_0 dense and expert artifacts.
- The native i-quant packer supports a broader range of quantizations while keeping most tensors native to the GGUF.
- The MTP packer prepares draft-layer experts with measured quantization choices.
- Index generation makes the manifest human-readable and machine-verifiable.
- Validation is not optional: malformed or inconsistent artifacts are refused rather than silently accepted.

For production workflows, prefer building and verifying the canonical pack first, then using the native packer when supporting other quantizations or when extracting native experts. Always treat verification failures as fatal, because a failed pack does not represent a valid artifact.