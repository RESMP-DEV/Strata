# Model Management

<cite>
**Referenced Files in This Document**
- [MODELS.md](file://docs/MODELS.md)
- [CALIBRATION.md](file://docs/CALIBRATION.md)
- [DETAILS.md](file://docs/DETAILS.md)
- [UNSLOTH_Q4.md](file://docs/UNSLOTH_Q4.md)
- [UNSLOTH_Q6.md](file://docs/UNSLOTH_Q6.md)
- [ORCA.md](file://docs/ORCA.md)
- [MODEL_CARDS.md](file://docs/MODEL_CARDS.md)
- [TROUBLESHOOTING.md](file://docs/TROUBLESHOOTING.md)
- [gguf_reader.py](file://tools/gguf_reader.py)
- [gguf_writer.py](file://tools/gguf_writer.py)
- [strata_pack.py](file://tools/strata_pack.py)
- [iq_pack.py](file://tools/iq_pack.py)
- [standard_imatrix.py](file://tools/standard_imatrix.py)
- [calibrate.py](file://tools/calibrate.py)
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
This document explains how Strata loads, validates, calibrates, packs, and selects models. It focuses on GGUF checkpoints for Qwen3.8-Flash-Next-style routed-expert models and the quantization formats used by the repository’s supported model families:

- **Q2_0**: Strata’s native 2-bit expert encoding for its own GSQ-RCO artifacts.
- **IQ2_XS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, IQ1_M**: Intel I-series quantizations for experts and related tensors.
- **Unsloth UD-Q4_K_XL, UD-Q6_K_XL**: experimental mixed-format GGUF files that are integrated through a compatibility packer.
- **Custom variants**: third-party GGUFs (for example OrcaRouter IQ3_XXS) packed with `tools/iq_pack.py` when their geometry matches Strata’s expectations.

The goal is to help operators choose the right artifact for their hardware, build deterministic calibration pipelines, produce validated optimized artifacts, and extend support to new quantization formats.

## Project Structure
Model management spans user-facing documentation, Python packaging tools, minimal GGUF readers/writers, and engine configuration guidance. The most relevant areas are:

| Area | Responsibility | Key Files |
|---|---|---|
| Model selection and RAM/speed guidance | Explains sizes, versions, fit rules, low-RAM mode, and family choices | [MODELS.md](file://docs/MODELS.md), [DETAILS.md](file://docs/DETAILS.md) |
| Calibration corpus and iMatrix tokens | Defines the standard token stream, pinned tokenizer, exact-copy rerun policy, and checkpointing | [CALIBRATION.md](file://docs/CALIBRATION.md), [standard_imatrix.py](file://tools/standard_imatrix.py) |
| GGUF format contract | Reads GGUF v3 headers, maps ggml type IDs, defines block geometry, and writes synthetic Q2_0 artifacts | [gguf_reader.py](file://tools/gguf_reader.py), [gguf_writer.py](file://tools/gguf_writer.py) |
| Native expert packing | Builds Strata’s canonical pack with `experts.bin`, `dense.bin`, `embd.bin`, manifest, and bit-exact verification | [strata_pack.py](file://tools/strata_pack.py) |
| Mixed-format GGUF packing | Packs Unsloth and other external GGUFs while converting small float projections to BF16/F16 as required | [iq_pack.py](file://tools/iq_pack.py) |
| Hardware tuning | Measures PCIe fraction, draft confidence floor, worker count, and adaptive expert tier | [calibrate.py](file://tools/calibrate.py) |
| Artifact publication | Records provenance, pruning, quantization allocation, pack metadata, quality gates, and reproducibility | [MODEL_CARDS.md](file://docs/MODEL_CARDS.md) |

```mermaid
flowchart TD
    User["Operator or Setup"] --> Selection["Choose model family and size"]
    Selection --> GGUF["GGUF checkpoint"]
    GGUF --> Calibration["Optional iMatrix calibration"]
    Calibration --> PackNative["Pack native GSQ-RCO artifacts"]
    GGUF --> PackMixed["Pack mixed-format or custom GGUF"]
    PackNative --> Engine["Strata engine runtime"]
    PackMixed --> Engine
    Engine --> Performance["Hardware-dependent throughput and memory behavior"]
```

**Diagram sources**
- [MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [CALIBRATION.md:1-132](file://docs/CALIBRATION.md#L1-L132)
- [strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)

**Section sources**
- [MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [MODEL_CARDS.md:1-123](file://docs/MODEL_CARDS.md#L1-L123)

## Core Components
Strata’s model management can be understood as five cooperating components:

1. **GGUF loader contract**
   - Parses GGUF v3 headers without depending on ggml at read time.
   - Maps ggml type IDs to named quantization formats.
   - Enforces block geometry so tensor data length checks are possible.

2. **Quantization format registry**
   - Supports Q2_0, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, MXFP4, NVFP4, grouped K-quants, and several fused variants.
   - Distinguishes Strata-native expert formats from external mixed-format GGUFs.

3. **Calibration pipeline**
   - Uses a pinned RESMP-DEV calibration view rather than raw text tokenization.
   - Produces an anchored iMatrix token stream verified against the target vocabulary.
   - Supports resume, deterministic IQ2_XS expression control, and exact-copy recipes.

4. **Packing utilities**
   - `strata-pack`: canonical Strata pack with expert arena, dense/embd blobs, manifest, and bit-exact verification.
   - `iq_pack`: GGUF-native pack for IQ and mixed formats, including compatibility conversion for small projection tensors.

5. **Runtime integration**
   - Loads native GGUF tensors directly where kernels exist.
   - Falls back to CPU paths or mapped/expert-arena modes when VRAM/RAM constraints require it.

**Section sources**
- [gguf_reader.py:1-142](file://tools/gguf_reader.py#L1-L142)
- [gguf_writer.py:1-200](file://tools/gguf_writer.py#L1-L200)
- [CALIBRATION.md:1-132](file://docs/CALIBRATION.md#L1-L132)
- [strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)

## Architecture Overview
The model lifecycle has two major branches:

- **Native GSQ-RCO artifacts**: These are built into Strata’s canonical pack form, which stores experts in `experts.bin` and dense tensors in `dense.bin`/`embd.bin`.
- **External GGUF artifacts**: These may stay in place and be served natively, or be wrapped by a compatibility pack that converts only the tensors the engine expects to read as floats.

```mermaid
graph TB
    subgraph "Checkpoint Sources"
        Native["GSQ-RCO GGUF<br/>Q2_0 experts"]
        External["External GGUF<br/>UD-Q4_K_XL / UD-Q6_K_XL / Orca IQ3_XXS"]
    end

    subgraph "Preparation Tools"
        Calib["iMatrix calibration<br/>RESMP-DEV standard tokens"]
        PackerN["strata-pack"]
        PackerI["iq_pack --compat-bf16"]
    end

    subgraph "Artifacts"
        StrataPack["manifest.json<br/>experts.bin<br/>dense.bin<br/>embd.bin"]
        IqPack["index.txt<br/>native_experts.txt<br/>dense.bin<br/>conversions.json"]
    end

    subgraph "Engine"
        Loader["GGUF reader + quant kernels"]
        ExpertArena["Expert arena / mmap tier"]
        NativeServe["Native GGUF serve path"]
    end

    Native --> PackerN
    External --> PackerI
    Calib --> PackerN
    Calib --> PackerI

    PackerN --> StrataPack
    PackerI --> IqPack

    StrataPack --> Loader
    IqPack --> Loader
    External --> NativeServe
    Loader --> ExpertArena
    NativeServe --> ExpertArena
```

**Diagram sources**
- [strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [CALIBRATION.md:1-132](file://docs/CALIBRATION.md#L1-L132)
- [UNSLOTH_Q4.md:1-200](file://docs/UNSLOTH_Q4.md#L1-L200)
- [ORCA.md:1-96](file://docs/ORCA.md#L1-L96)

## Detailed Component Analysis

### GGUF Checkpoint Loading and Supported Formats
Strata’s reference GGUF reader handles GGUF v3 and explicitly includes type 42, `Q2_0`, because upstream tooling may lag behind the format this engine targets. It also records block geometry per type so the expected byte count can be validated from shape and type alone.

Supported types include:

| Format | Typical Role in Strata Artifacts | Notes |
|---|---|---|
| `F32`, `F16`, `BF16`, `F64` | Routers, SSM gates, norms, small projections, embeddings, output heads | Small projections are often read as BF16 by the engine. |
| `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1` | Attention, shared-expert projections, PLE keys, some down experts | Frequently paired with grouped-kernel paths. |
| `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K` | Unsloth UD-Q4_K_XL and UD-Q6_K_XL experts | Grouped quantization; prompt and decode kernels vary by platform. |
| `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ3_S`, `IQ2_S`, `IQ4_XS` | Experts and router-related tensors | I-series formats have specific block sizes and kernel paths. |
| `IQ4_NL` | Down experts, PLE table in many artifacts | Canonical codebook mapping exists in the packer. |
| `IQ1_M` | Coder variant experts | Lower precision expert encoding. |
| `MXFP4`, `NVFP4` | Experimental or fork-specific encodings | Present in the type map; usage depends on engine build. |

Block geometry matters because Strata uses it to validate tensor payloads and to dequantize or compare weights during packing and verification.

```mermaid
classDiagram
    class GGUFFile {
        +path
        +metadata
        +tensors
        +version
        +alignment
        +data_start
        +by_type()
        +find(needle)
    }

    class TensorInfo {
        +name
        +shape
        +type_id
        +type_name
        +offset
        +elements()
        +expected_bytes()
    }

    GGUFFile --> TensorInfo : "parses"
```

**Diagram sources**
- [gguf_reader.py:1-142](file://tools/gguf_reader.py#L1-L142)

**Section sources**
- [gguf_reader.py:1-142](file://tools/gguf_reader.py#L1-L142)

### Quantization Types: Q2_0, IQ2_XS, IQ3_S, UD-Q4_K_XL, and Custom Variants

#### Q2_0
Q2_0 is Strata’s native expert encoding for GSQ-RCO artifacts. Its writer enforces:

- 64 elements per block.
- FP16 scale equal to the absolute maximum.
- 2-bit codes representing symbols {-1, 0, +1, +2}.
- LSB-first packing of four codes per byte.
- Row-major layout along dimension 0.

The canonical packer treats Q2_0 as the expert source type for `experts.bin`, storing codes and scales in separate planes and interleaving gate/up rows. Verification rebuilds each role from the arena and compares it with the original shard.

#### IQ2_XS and IQ3_S
These are Intel I-series expert quantizations. They differ from Q2_0 in block size, scale handling, and kernel path:

- IQ2_XS uses a 256-element block with 74 bytes.
- IQ3_S uses a 256-element block with 110 bytes.
- Both are handled by the GGUF type map and by the IQ packer when building non-Q2_0 artifacts.
- IQ2_XS is highlighted as the recommended default size for general use when RAM allows.

#### UD-Q4_K_XL and UD-Q6_K_XL
Unsloth’s mixed-format GGUFs are not Strata-native packs. They are loaded natively through `iq_pack.py` with `--compat-bf16`, which:

- Leaves routed experts and large attention/embedding tensors in their GGUF storage format.
- Converts small projection tensors that the engine reads as BF16 or F16.
- Records every conversion in `conversions.json`, including source/destination type, method, exactness, largest absolute error, and source SHA-256.
- Does not create `experts.bin`; instead, the engine reads experts from the GGUF shards.

UD-Q4_K_XL is 4-bit with mixed expert down matrices and a Q8_0 PLE key plus IQ4_NL PLE table. UD-Q6_K_XL upgrades gate/up experts to Q6_K and down experts to Q8_0, with a 54.4 GB Q8_0 PLE table.

#### Custom Variants
Third-party GGUFs such as OrcaRouter IQ3_XXS follow the same compatibility workflow:

- Geometry must match Strata’s Qwen4Exp expectation.
- Small projections are expanded and rounded to BF16 when necessary.
- The tokenizer is exported from the GGUF and kept local to the pack.
- The PLE table stays on disk unless explicitly configured otherwise.

```mermaid
flowchart TD
    Start["Load GGUF"] --> Type{"Tensor type"}
    Type -->|Q2_0| NativeQ2["Canonical expert arena<br/>codes + scales"]
    Type -->|IQ2_XS / IQ3_S / IQ4_NL| NativeIQ["Native GGUF serve path"]
    Type -->|Q4_K / Q5_K / Q6_K / Q8_0| Mixed["Mixed-format compatibility pack"]
    Type -->|Float| FloatPath["Convert to BF16/F16 if engine expects float"]
    NativeQ2 --> Validate["Bit-exact verification"]
    NativeIQ --> Validate
    Mixed --> Convert["Record conversions.json"]
    FloatPath --> Validate
    Validate --> Runtime["Engine execution"]
    Convert --> Runtime
```

**Diagram sources**
- [gguf_writer.py:1-200](file://tools/gguf_writer.py#L1-L200)
- [strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [UNSLOTH_Q4.md:1-200](file://docs/UNSLOTH_Q4.md#L1-L200)
- [ORCA.md:1-96](file://docs/ORCA.md#L1-L96)

**Section sources**
- [gguf_writer.py:1-200](file://tools/gguf_writer.py#L1-L200)
- [strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [UNSLOTH_Q4.md:1-200](file://docs/UNSLOTH_Q4.md#L1-L200)
- [UNSLOTH_Q6.md:1-142](file://docs/UNSLOTH_Q6.md#L1-L142)
- [ORCA.md:1-96](file://docs/ORCA.md#L1-L96)

### Calibration Pipeline Using iMatrix Tokens
The calibration pipeline is intentionally explicit and reproducible:

1. **Pin the corpus**  
   Use the RESMP-DEV calibration dataset revision and the pinned Qwen3.8-27B tokenizer revision.

2. **Export the standard token view**  
   Export `calibration_256x2048.npy` as a little-endian int32 stream called `calibration_256x2048.i32`. The script verifies dataset, receipt, tokenizer JSON, and token file hashes.

3. **Validate the target vocabulary**  
   Ensure the GGUF’s vocabulary contains all token IDs, uses `tokenizer.ggml.pre=qwen35`, and has EOS ID `248046`.

4. **Run llama-imatrix with the token file**  
   The research path adds a patch enabling `--token-file`. The tool reports chunk counts so runs can be resumed deterministically.

5. **Enable deterministic reruns**  
   Combine token iMatrix input, deterministic IQ2_XS derived-weight expression control, and exact-copy recipe controls to preserve non-target tensors byte-for-byte.

```mermaid
sequenceDiagram
    participant Operator as "Operator"
    participant Standard as "standard_imatrix.py"
    participant HF as "Hugging Face datasets/tokenizers"
    participant GGUF as "Target GGUF"
    participant Llama as "llama-imatrix"

    Operator->>Standard: prepare directory
    Standard->>HF: download corpus and tokenizer
    Standard->>Standard: verify dataset, receipt, tokenizer hash
    Standard->>Standard: export int32 token stream
    Standard->>GGUF: validate vocabulary, pre-tokenizer, EOS
    Operator->>Llama: run with --token-file
    Llama-->>Operator: iMatrix chunks
    Note over Standard,Llama: Resume by chunk_count
```

**Diagram sources**
- [standard_imatrix.py:1-200](file://tools/standard_imatrix.py#L1-L200)
- [CALIBRATION.md:1-132](file://docs/CALIBRATION.md#L1-L132)

**Section sources**
- [CALIBRATION.md:1-132](file://docs/CALIBRATION.md#L1-L132)
- [standard_imatrix.py:1-200](file://tools/standard_imatrix.py#L1-L200)

### Model Selection Guidelines Based on Hardware and Use Case
Selection should balance RAM, VRAM, context length, language/task focus, and acceptable speed.

| Situation | Recommended Choice | Reason |
|---|---|---|
| 32 GB RAM | Coder or IQ2_XS/Q2_0 if GPU is large enough | Coder fits 32 GB but keeps fewer experts; Q2_0/IQ2_XS can fit with a large GPU using low-RAM mode. |
| 48 GB RAM | IQ2_XS | Full model sizes do not fit larger options. |
| 64 GB RAM | IQ2_XS recommended; IQ3_XXS or IQ3_S possible | Every size fits, though IQ3_S leaves less headroom. |
| 96 GB+ RAM | IQ3_S or Unsloth UD-IQ4_XS | Room for the largest experts and tables. |
| Code-focused work | Coder | Pruned to code-relevant experts. |
| General use | IQ2_XS or Q2_0 | Better balance of quality and speed when RAM permits. |
| Maximum quality | IQ3_S or Unsloth UD-Q4_K_XL / UD-Q6_K_XL | Closest to full-model behavior, at higher cost. |
| Low-RAM PC with large GPU | Low-RAM or resident expert mode | Experts may come from SSD or a RAM budget rather than full pinning. |

Key constraints from the documentation:

- Shard 1 experts go to system RAM; the second shard’s lookup table remains on disk.
- A big GPU improves speed but does not lower RAM requirements except in low-RAM mode.
- Low-RAM mode maps experts from disk; resident mode copies eligible experts into RAM once.
- Context KV cache competes with expert cache for VRAM.
- Draft vocab, speculative decoding, and image encoder can change VRAM pressure.

**Section sources**
- [MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)

### Packing Utilities: Creating Optimized Artifacts

#### Strata-Pack: Native GSQ-RCO Artifacts
`tools/strata_pack.py` builds the canonical pack:

- `experts.bin`: per-layer expert arena containing gate/up/down Q2_0 blocks.
- `dense.bin` and `embd.bin`: non-expert tensors encoded into canonical planes.
- `manifest.json`: format version, alignment, codebooks, tensor entries, expert offsets, and source shard hashes.
- Optional shard 2 tensor metadata for the PLE table.

Verification decodes every tensor from the pack and compares it bit-for-bit with the dequantized source shard. Expert verification samples experts across layers and roles.

```mermaid
flowchart TD
    Start(["Build strata-pack"]) --> ReadGGUF["Read GGUF header and tensors"]
    ReadGGUF --> BuildExperts["Build experts.bin arena"]
    BuildExperts --> EncodeDense["Encode dense.bin and embd.bin"]
    EncodeDense --> WriteManifest["Write manifest.json"]
    WriteManifest --> HashShards["Hash source shards"]
    HashShards --> Verify["Decode pack and compare with source"]
    Verify --> End(["Pass or FAIL"])
```

**Diagram sources**
- [strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)

**Section sources**
- [strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)

#### IQ Pack: Mixed-Format and Custom GGUFs
`tools/iq_pack.py` supports any of the model files that carry IQ or mixed formats:

- Keeps quantized tensors in GGUF form and serves them natively.
- Exports tokenizer and chat template.
- Writes `native_experts.txt` describing expert layer roles and shard placement.
- Writes `index.txt` describing the engine load plan.
- Optionally writes `dense.bin` for converted float tensors.
- Records conversions in `conversions.json`.
- Handles split shards and shard boundaries that fall inside a layer.

For Unsloth and Orca artifacts, `--compat-bf16` is essential because the engine reads certain small projections as BF16 even when they are stored as Q8_0 or F32 in the GGUF.

**Section sources**
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [UNSLOTH_Q4.md:1-200](file://docs/UNSLOTH_Q4.md#L1-L200)
- [UNSLOTH_Q6.md:1-142](file://docs/UNSLOTH_Q6.md#L1-L142)
- [ORCA.md:1-96](file://docs/ORCA.md#L1-L96)

### Validation Procedures
Validation occurs at multiple levels:

| Stage | What Is Checked | Tool or Policy |
|---|---|---|
| GGUF header | Magic number, version, tensor list, metadata types | [gguf_reader.py](file://tools/gguf_reader.py) |
| Tensor payload | Shape, block geometry, expected bytes | [gguf_reader.py](file://tools/gguf_reader.py) |
| Calibration tokens | Dataset, receipt, tokenizer, token stream hash, max token ID | [standard_imatrix.py](file://tools/standard_imatrix.py) |
| Target vocabulary | Tokenizer prefix, EOS ID, vocabulary size | [standard_imatrix.py](file://tools/standard_imatrix.py) |
| Native pack | Decode-equals-dequantize bit-for-bit | [strata_pack.py](file://tools/strata_pack.py) |
| Expert arena | Rebuilt role bytes compared with original shard | [strata_pack.py](file://tools/strata_pack.py) |
| Mixed-format pack | Shard integrity, conversion log, native vs converted tensors | [iq_pack.py](file://tools/iq_pack.py) |
| Publication | Provenance, pruning map, quantization allocation, SHA-256 sums, quality and runtime gates | [MODEL_CARDS.md](file://docs/MODEL_CARDS.md) |

The packer’s one rule is that decoding the pack must equal dequantizing the source bit-for-bit. If verification fails, the pack is treated as invalid.

**Section sources**
- [gguf_reader.py:1-142](file://tools/gguf_reader.py#L1-L142)
- [standard_imatrix.py:1-200](file://tools/standard_imatrix.py#L1-L200)
- [strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [MODEL_CARDS.md:1-123](file://docs/MODEL_CARDS.md#L1-L123)

### Custom Model Integration and Extension Points
To integrate a new GGUF-based model:

1. Confirm geometry matches Strata’s Qwen4Exp expectations.
2. Inspect GGUF types and shapes with the reference reader.
3. Decide whether the model is native-strata or external-GGUF:
   - Native-strata experts → `strata_pack.py`.
   - External GGUF with IQ/K-quants → `iq_pack.py`.
4. If the engine reads small tensors as BF16/F16, use `--compat-bf16` for external GGUFs.
5. Record conversions and validate the resulting pack.
6. Configure the server with the pack, tokenizer, optional MTP runtime, and expert profile.
7. For published artifacts, prepare a model card with provenance, quantization allocation, pack metadata, quality gates, and reproducibility notes.

Extension points for new quantization formats include:

- Adding a ggml type ID and block geometry to the GGUF reader/type map.
- Implementing or reusing canonical encoding/decoding mappings in the packer.
- Providing kernels or CPU fallbacks for the new format.
- Updating compatibility conversion rules in the IQ packer if the engine expects a different float representation.
- Recording the format in model cards and validation evidence.

**Section sources**
- [gguf_reader.py:1-142](file://tools/gguf_reader.py#L1-L142)
- [strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [MODEL_CARDS.md:1-123](file://docs/MODEL_CARDS.md#L1-L123)

## Dependency Analysis
The model management tools depend on each other in a layered way:

```mermaid
graph LR
    GGUFReader["gguf_reader.py"] --> StrataPack["strata_pack.py"]
    GGUFReader --> IQPack["iq_pack.py"]
    StandardImatrix["standard_imatrix.py"] --> Calibration["CALIBRATION.md"]
    Calibration --> IQPack
    Calibration --> StrataPack
    MODELS["MODELS.md"] --> Selection["Operator decision"]
    DETAILS["DETAILS.md"] --> Selection
    UNSLOTH4["UNSLOTH_Q4.md"] --> IQPack
    ORCA["ORCA.md"] --> IQPack
    MODEL_CARDS["MODEL_CARDS.md"] --> Validation["Publication and audit"]
```

**Diagram sources**
- [gguf_reader.py:1-142](file://tools/gguf_reader.py#L1-L142)
- [strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [standard_imatrix.py:1-200](file://tools/standard_imatrix.py#L1-L200)
- [MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)
- [UNSLOTH_Q4.md:1-200](file://docs/UNSLOTH_Q4.md#L1-L200)
- [ORCA.md:1-96](file://docs/ORCA.md#L1-L96)
- [MODEL_CARDS.md:1-123](file://docs/MODEL_CARDS.md#L1-L123)

**Section sources**
- [gguf_reader.py:1-142](file://tools/gguf_reader.py#L1-L142)
- [strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [standard_imatrix.py:1-200](file://tools/standard_imatrix.py#L1-L200)
- [MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)
- [UNSLOTH_Q4.md:1-200](file://docs/UNSLOTH_Q4.md#L1-L200)
- [ORCA.md:1-96](file://docs/ORCA.md#L1-L96)
- [MODEL_CARDS.md:1-123](file://docs/MODEL_CARDS.md#L1-L123)

## Performance Considerations
Performance tuning is separate from model loading but directly affects model usability:

- **Hardware-dependent settings**: PCIe fraction, draft confidence floor, CPU worker count, and adaptive expert tier swapping are measured rather than assumed.
- **Low-RAM mode**: When system RAM cannot hold all experts, mapping from disk reduces resident memory at the cost of potential disk reads.
- **Resident expert mode**: Copies eligible experts into RAM once so repeated tokens avoid SSD reads.
- **KV cache compression**: 4-bit or hybrid K8V4 KV caches reduce VRAM pressure but may affect long-document precision.
- **Draft vocabulary**: Expanding the draft vocab subset can improve performance for specific languages.
- **MMQ K-quants**: Built-in grouped-kernel prompts can reduce GPU compute time for Q4_K/Q5_K/Q6_K experts, but the overall bottleneck may still be storage bandwidth.

Use `tools/calibrate.py` to measure and keep only settings that beat defaults by a meaningful margin, recognizing that single measurements can be noisy.

**Section sources**
- [calibrate.py:1-200](file://tools/calibrate.py#L1-L200)
- [DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)
- [MODELS.md:1-158](file://docs/MODELS.md#L1-L158)

## Troubleshooting Guide

### Model Loading Failures
| Symptom | Likely Cause | Action |
|---|---|---|
| GGUF magic mismatch or unsupported version | File is not GGUF v3 or is corrupted | Verify checksums and re-download. |
| Unsupported or truncated tensor | Missing shards or incompatible model | Ensure all shards are present and belong to the same model. |
| Vocabulary too small for calibration tokens | Wrong GGUF or tokenizer mismatch | Use the pinned Qwen3.8 tokenizer and a compatible GGUF. |
| Pack verification fails | Pack was built from different shards or corruption occurred | Rebuild with matching shards; inspect manifest source hashes. |
| Mixed-format pack refuses to build | Small projections need BF16 conversion | Add `--compat-bf16` for Unsloth/Orca artifacts. |
| Engine start fails due to missing expert kernels | New quantization format not supported yet | Extend type map, block geometry, and kernels before use. |
| First start freezes or slows dramatically | Large RAM allocation and expert loading | Wait; pick a smaller model if it persists. |
| Disk reads continue during answers | Experts outside VRAM/RAM budget are streamed | Increase VRAM, reduce context, or tune expert cache and resident budget. |

### Performance Tuning by Architecture
- **NVIDIA GPUs**: Prefer native expert kernels and MMQ K-quants where available; watch CUDA toolkit version mismatches for newer architectures.
- **AMD GPUs**: Ensure ROCm/HIP backend matches the card architecture; driver resets under long prompts may require TDR or workload adjustments.
- **Small VRAM cards**: Expect SSD-backed expert streaming; prefer smaller models or resident/expert-cache tuning.
- **Large VRAM cards**: Fit more experts in VRAM to reduce disk reads and improve throughput.
- **Hybrid CPUs**: Fewer CPU workers can outperform physical-core counts; let calibration select the best value.

**Section sources**
- [TROUBLESHOOTING.md:1-200](file://docs/TROUBLESHOOTING.md#L1-L200)
- [DETAILS.md:1-180](file://docs/DETAILS.md#L1-L180)
- [strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)

## Conclusion
Strata’s model management combines a strict GGUF contract, deterministic calibration, two complementary packing strategies, and hardware-aware runtime behavior. Operators should:

1. Choose a model family based on RAM, VRAM, context needs, and task focus.
2. Use the standard iMatrix token stream for reproducible calibration when quantizing or validating artifacts.
3. Build native Strata packs for GSQ-RCO artifacts and mixed-format compatibility packs for external GGUFs.
4. Always verify packs and record provenance, conversions, and quality gates.
5. Tune performance through calibrated hardware settings rather than guessing PCIe fractions, worker counts, or expert-tier policies.
6. Extend new quantization formats by updating the type map, block geometry, packer mappings, and engine kernels, then validate end-to-end.