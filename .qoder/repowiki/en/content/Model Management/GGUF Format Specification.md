# GGUF Format Specification

<cite>
**Referenced Files in This Document**   
- [gguf_reader.py](file://tools/gguf_reader.py)
- [gguf_writer.py](file://tools/gguf_writer.py)
- [gguf_reader.hpp](file://include/strata/artifact/gguf_reader.hpp)
- [gguf_reader_test.cpp](file://src/artifact/gguf_reader_test.cpp)
- [conversation_file.cpp](file://src/core/conversation_file.cpp)
- [expert_source.cpp](file://src/core/expert_source.cpp)
- [generate.cpp](file://src/program/generate.cpp)
- [verify.cpp](file://src/core/verify.cpp)
- [native_dense.cpp](file://src/core/native_dense.cpp)
- [native_head.cpp](file://src/core/native_head.cpp)
- [gguf_fingerprints.json](file://data/gguf_fingerprints.json)
</cite>

## Table of Contents
1. [Introduction](#introduction)
2. [Project Structure](#project-structure)
3. [GGUF File Layout](#gguf-file-layout)
4. [Supported Data Types and Quantization Schemes](#supported-data-types-and-quantization-schemes)
5. [Tensor Metadata and Shape Semantics](#tensor-metadata-and-shape-semantics)
6. [Multi-Shard Model Contracts](#multi-shard-model-contracts)
7. [Model Fingerprinting and Cache Management](#model-fingerprinting-and-cache-management)
8. [Validation, Error Handling, and Corruption Recovery](#validation-error-handling-and-corruption-recovery)
9. [Version Compatibility and Migration](#version-compatibility-and-migration)
10. [Relationship to Strata’s Internal Model Representation](#relationship-to-stratas-internal-model-representation)
11. [Practical Examples](#practical-examples)
12. [Performance Considerations](#performance-considerations)
13. [Troubleshooting Guide](#troubleshooting-guide)
14. [Conclusion](#conclusion)

## Introduction
This document specifies how Strata reads, validates, and uses GGUF v3 model artifacts. It focuses on the file layout, metadata contract, supported quantization encodings, tensor shape semantics, multi-shard organization, fingerprint-based integrity checks, and the mapping from GGUF tensors into Strata’s internal weights and execution plans. The specification is derived from Strata’s reference Python reader/writer, its C++ header-only reader, tests, expert-source integration, session fingerprinting, and the public manifest used for model catalogs.

## Project Structure
The GGUF-related implementation is split between a small Python reference implementation and a production C++ reader integrated with Strata’s artifact loading pipeline:

```mermaid
graph TB
    PyReader["Python GGUF v3 reader<br/>tools/gguf_reader.py"]
    PyWriter["Python GGUF v3 writer<br/>tools/gguf_writer.py"]
    CPPReader["C++ GGUF reader<br/>include/strata/artifact/gguf_reader.hpp"]
    Tests["Reader tests<br/>src/artifact/gguf_reader_test.cpp"]
    ExpertSource["Expert source / GGUF in-place load<br/>src/core/expert_source.cpp"]
    SessionFP["Session fingerprinting<br/>src/core/conversation_file.cpp"]
    Generator["Session generation & GGUF validation<br/>src/program/generate.cpp"]
    Manifest["GGUF catalog fingerprints<br/>data/gguf_fingerprints.json"]
    Verify["Kernel verification paths<br/>src/core/verify.cpp"]

    PyReader --> CPPReader
    PyWriter --> PyReader
    CPPReader --> ExpertSource
    CPPReader --> Tests
    CPPReader --> Generator
    ExpertSource --> SessionFP
    SessionFP --> Generator
    Manifest --> Generator
    Verify --> CPPReader
```

**Diagram sources**
- [gguf_reader.py:1-142](file://tools/gguf_reader.py#L1-L142)
- [gguf_writer.py:1-234](file://tools/gguf_writer.py#L1-L234)
- [gguf_reader.hpp:1-822](file://include/strata/artifact/gguf_reader.hpp#L1-L822)
- [gguf_reader_test.cpp:1-129](file://src/artifact/gguf_reader_test.cpp#L1-L129)
- [expert_source.cpp:4293-4657](file://src/core/expert_source.cpp#L4293-L4657)
- [conversation_file.cpp:943-991](file://src/core/conversation_file.cpp#L943-L991)
- [generate.cpp:9057-9125](file://src/program/generate.cpp#L9057-L9125)
- [gguf_fingerprints.json:1-200](file://data/gguf_fingerprints.json#L1-L200)

**Section sources**
- [gguf_reader.py:1-142](file://tools/gguf_reader.py#L1-L142)
- [gguf_writer.py:1-234](file://tools/gguf_writer.py#L1-L234)
- [gguf_reader.hpp:1-822](file://include/strata/artifact/gguf_reader.hpp#L1-L822)
- [gguf_reader_test.cpp:1-129](file://src/artifact/gguf_reader_test.cpp#L1-L129)

## GGUF File Layout
Strata implements a minimal GGUF v3 reader that maps the entire file read-only and parses only the header, key-value metadata, and tensor directory. Tensor data is not decoded by the reader; offsets are used later by loaders and kernels.

### Header Fields
| Offset | Size | Field | Endianness | Meaning |
|---|---:|---|---:|---|
| 0 | 4 bytes | Magic | Little-endian | Must be `0x46554747` (`"GGUF"`). |
| 4 | 4 bytes | Version | Little-endian | Strata requires version `3`. |
| 8 | 8 bytes | Number of tensors | Little-endian | Count of tensor entries in the tensor directory. |
| 16 | 8 bytes | Number of KV pairs | Little-endian | Count of metadata key-value pairs. |

After the header come the KV pairs, then the tensor directory, followed by alignment padding and the contiguous tensor data section.

### Metadata Section
Each KV entry is:
1. Key length (64-bit little-endian integer).
2. UTF-8 key bytes.
3. Value type ID (32-bit unsigned integer).
4. Value payload.

Supported metadata value types include unsigned and signed integers up to 64 bits, 32-bit and 64-bit floats, booleans, strings, and arrays. Arrays carry an element type and count; nested arrays are limited to depth two by the reader.

### Tensor Directory
For each tensor:
1. Name length (64-bit little-endian).
2. Name bytes (UTF-8).
3. Dimension count (32-bit unsigned integer).
4. Dimensions in GGUF order (each a 64-bit unsigned integer).
5. Type ID (32-bit unsigned integer).
6. Offset from the start of the data section (64-bit unsigned integer).

### Data Section
The data section starts at the first address greater than or equal to the end of the tensor directory that is aligned to `general.alignment`, which defaults to 32. Each tensor’s payload is expected to be aligned to the same boundary. A shard may have no tensors but still define metadata; in that case, the data section can be absent, and the reader clamps the logical data-start position to the file size.

```mermaid
flowchart TD
    Start(["Open file"]) --> ReadMagic["Read magic"]
    ReadMagic --> MagicOK{"Magic == 'GGUF'?"}
    MagicOK -->|No| BadMagic["Throw bad magic error"]
    MagicOK -->|Yes| ReadHeader["Read version, n_tensors, n_kv"]
    ReadHeader --> VersionOK{"Version == 3?"}
    VersionOK -->|No| BadVersion["Throw unsupported version error"]
    VersionOK -->|Yes| ParseKV["Parse all KV pairs"]
    ParseKV --> ParseTensors["Parse tensor directory"]
    ParseTensors --> DuplicateCheck{"Duplicate tensor name?"}
    DuplicateCheck -->|Yes| DuplicateError["Throw duplicate-name error"]
    DuplicateCheck -->|No| ComputeAlign["Compute general.alignment"]
    ComputeAlign --> AlignDataStart["Round-up tensor-directory end to alignment"]
    AlignDataStart --> HasData{"Has tensors?"}
    HasData -->|Yes| CheckEOF{"Aligned start <= file size?"}
    CheckEOF -->|No| DataPastEOF["Throw data section starts past EOF"]
    CheckEOF -->|Yes| Ready["File open"]
    HasData -->|No| Ready
```

**Diagram sources**
- [gguf_reader.hpp:420-508](file://include/strata/artifact/gguf_reader.hpp#L420-L508)
- [gguf_reader.py:61-105](file://tools/gguf_reader.py#L61-L105)

**Section sources**
- [gguf_reader.hpp:120-200](file://include/strata/artifact/gguf_reader.hpp#L120-L200)
- [gguf_reader.hpp:420-508](file://include/strata/artifact/gguf_reader.hpp#L420-L508)
- [gguf_reader.py:25-105](file://tools/gguf_reader.py#L25-L105)

## Supported Data Types and Quantization Schemes
Strata recognizes a subset of ggml type IDs. The C++ reader and the Python reference agree on most commonly used encodings and explicitly add support for newer or model-specific types.

| Type ID | Name | Block geometry | Notes |
|---:|---|---:|---|
| 0 | F32 | 1 × 4 B | Full precision float32. |
| 1 | F16 | 1 × 2 B | Half precision. |
| 30 | BF16 | 1 × 2 B | Brain float16. |
| 28 | F64 | 1 × 8 B | Double precision (declared in Python map; not listed in C++ block geometry). |
| 24 | I8 | 1 × 1 B | Raw bytes; used for PLE tables. |
| 2 | Q4_0 | 32 × 18 B | Standard Q4_0. |
| 3 | Q4_1 | 32 × 20 B | |
| 6 | Q5_0 | 32 × 22 B | |
| 7 | Q5_1 | 32 × 24 B | |
| 8 | Q8_0 | 32 × 34 B | |
| 9 | Q8_1 | 32 × 36 B | |
| 10 | Q2_K | 256 × 84 B | K-quants. |
| 11 | Q3_K | 256 × 110 B | |
| 12 | Q4_K | 256 × 144 B | |
| 13 | Q5_K | 256 × 176 B | |
| 14 | Q6_K | 256 × 210 B | |
| 15 | Q8_K | 256 × 292 B | |
| 16 | IQ2_XXS | 256 × 66 B | Introspective quantization. |
| 17 | IQ2_XS | 256 × 74 B | |
| 18 | IQ3_XXS | 256 × 98 B | |
| 19 | IQ1_S | 256 × 50 B | |
| 20 | IQ4_NL | 32 × 18 B | Non-linear 4-bit. |
| 21 | IQ3_S | 256 × 110 B | |
| 22 | IQ2_S | 256 × 82 B | |
| 23 | IQ4_XS | 256 × 136 B | |
| 29 | IQ1_M | 256 × 56 B | |
| 34 | TQ1_0 | Declared | Recognized by name; not present in C++ block geometry switch. |
| 35 | TQ2_0 | Declared | Recognized by name; not present in C++ block geometry switch. |
| 39 | MXFP4 | 32 × 17 B | One E8M0 scale + 16 bytes of 4-bit values. |
| 40 | NVFP4 | 64 × 36 B | Four UE4M3 sub-block scales + 32 bytes of E2M1 codes. |
| 41 | Q1_0 | Declared | Name recognized by C++ reader; not present in Python map or C++ block geometry. |
| 42 | Q2_0 | 64 × 18 B | GSQ-RCO routed-expert ternary-like encoding used by Strata. |

Q2_0 is central to Strata’s expert-path artifacts: each 64-element block has one fp16 scale and 16 bytes of packed 2-bit symbols, LSB-first, four symbols per byte. Its symbol grid is asymmetric and maps to {-1, 0, +1, +2}.

```mermaid
classDiagram
    class GGMLType {
        <<enumeration>>
        F32
        F16
        BF16
        F64
        I8
        Q4_0
        Q4_1
        Q5_0
        Q5_1
        Q8_0
        Q8_1
        Q2_K
        Q3_K
        Q4_K
        Q5_K
        Q6_K
        Q8_K
        IQ2_XXS
        IQ2_XS
        IQ3_XXS
        IQ1_S
        IQ4_NL
        IQ3_S
        IQ2_S
        IQ4_XS
        IQ1_M
        MXFP4
        NVFP4
        Q2_0
    }

    class BlockGeometry {
        +elements_per_block : int
        +bytes_per_block : int
        +check(elements, shape) bool
    }

    GGMLType --> BlockGeometry : "maps to"
```

**Diagram sources**
- [gguf_reader.hpp:120-200](file://include/strata/artifact/gguf_reader.hpp#L120-L200)
- [gguf_reader.hpp:180-260](file://include/strata/artifact/gguf_reader.hpp#L180-L260)
- [gguf_reader.py:15-45](file://tools/gguf_reader.py#L15-L45)
- [gguf_writer.py:26-63](file://tools/gguf_writer.py#L26-L63)

**Section sources**
- [gguf_reader.hpp:120-200](file://include/strata/artifact/gguf_reader.hpp#L120-L200)
- [gguf_reader.hpp:180-260](file://include/strata/artifact/gguf_reader.hpp#L180-L260)
- [gguf_reader.py:15-45](file://tools/gguf_reader.py#L15-L45)
- [gguf_writer.py:26-63](file://tools/gguf_writer.py#L26-L63)

## Tensor Metadata and Shape Semantics
A tensor entry stores:
- Name.
- Dimension count between 1 and 4.
- Dimensions in GGUF order, where dimension 0 varies fastest.
- Type ID.
- Byte offset relative to the data-section start.

Shape validity is checked as follows:
- Dimension count must be non-zero and at most 4.
- For quantized types, the total number of elements must be divisible by the block size; otherwise the payload cannot be computed.
- The payload size is computed as `(total_elements / elements_per_block) * bytes_per_block`.
- An unknown type, zero dimension, or overflow returns zero payload size, signaling that bounds checking should fail.

The C++ reader exposes:
- `TensorInfo::name`, `shape`, `type`, `offset`.
- `TensorInfo::elements()`.
- `GgufFile::find(name)` returning the first match.
- `GgufFile::tensor_data(tensor)` returning a pointer into the mapped region at `data_start + offset`.

```mermaid
flowchart TD
    Entry["Tensor directory entry"] --> Name["Read name"]
    Name --> DimCount["Read dimension count"]
    DimCount --> DimOK{"1 ≤ dim_count ≤ 4?"}
    DimOK -->|No| BadDim["Throw bad n_dims error"]
    DimOK -->|Yes| ReadDims["Read dims"]
    ReadDims --> ReadType["Read type_id"]
    ReadType --> ReadOffset["Read data offset"]
    ReadOffset --> Geometry["Lookup block geometry"]
    Geometry --> WholeBlock{"Elements divisible by block size?"}
    WholeBlock -->|No| UnknownPayload["Return zero payload bytes"]
    WholeBlock -->|Yes| Payload["Compute blocks × bytes_per_block"]
```

**Diagram sources**
- [gguf_reader.hpp:458-508](file://include/strata/artifact/gguf_reader.hpp#L458-L508)
- [gguf_reader.hpp:510-543](file://include/strata/artifact/gguf_reader.hpp#L510-L543)

**Section sources**
- [gguf_reader.hpp:458-543](file://include/strata/artifact/gguf_reader.hpp#L458-L543)

## Multi-Shard Model Contracts
Strata treats a model as a set of GGUF shards. The first shard carries the model’s architecture and configuration keys. Later shards declare their shard identity through metadata:

| Metadata key | Meaning |
|---|---|
| `split.count` | Total number of shards in the model. |
| `split.no` | One-based shard index. |
| `split.tensors.count` | Expected total number of tensors across all shards. |

A valid multi-shard model satisfies:
- At least one shard path is provided.
- Shard 1 contains `general.architecture`.
- Every shard declares `split.count`, `split.no`, and matching `split.tensors.count`.
- No tensor name appears in more than one shard.
- The union of tensor directories equals `split.tensors.count`.

The C++ reader also guards against opening a single shard as if it were the complete model when its `split.count` indicates multiple shards.

```mermaid
sequenceDiagram
    participant Loader as "GgufModel"
    participant Shard1 as "Shard 1"
    participant ShardN as "Shard N"

    Loader->>Shard1: Open and read metadata
    Shard1-->>Loader: general.architecture + optional model keys
    Loader->>ShardN: Open shard N
    ShardN-->>Loader: split.count, split.no, split.tensors.count
    Loader->>Loader: Validate split.count == N
    Loader->>Loader: Validate split.no == N
    Loader->>Loader: Sum tensor directories
    Loader->>Loader: Reject duplicate tensor names
    Loader-->>Loader: Build cross-shard tensor index
```

**Diagram sources**
- [gguf_reader.hpp:545-708](file://include/strata/artifact/gguf_reader.hpp#L545-L708)

**Section sources**
- [gguf_reader.hpp:545-708](file://include/strata/artifact/gguf_reader.hpp#L545-L708)

## Model Fingerprinting and Cache Management
Strata does not rely solely on filename-based cache keys. It builds a deterministic fingerprint from the files and resolved settings that participate in a session:

1. **Model fingerprint**: Samples the head and tail of every input file used by the session. If a file participates under multiple roles, it is sampled once and included under each role. Optional files that are missing are recorded as absent rather than failing outright.
2. **Configuration fingerprint**: Covers the resolved session configuration.
3. **Session identity**: Stores both fingerprints so that restored sessions can reject mismatched models or engine configurations.

```mermaid
flowchart TD
    Inputs["Session model inputs"] --> OpenFiles["Open each file"]
    OpenFiles --> SampleHead["Sample first 1 MiB"]
    SampleHead --> SampleTail["Sample last 1 MiB"]
    SampleTail --> DigestOne["Digest file sample"]
    DigestOne --> RoleMap["Attach digest to each role"]
    RoleMap --> Combine["Combine file list, roles, and samples"]
    Combine --> ModelFP["Model fingerprint"]
    Config["Resolved config"] --> ConfigFP["Configuration fingerprint"]
    ModelFP --> SessionID["Session identity"]
    ConfigFP --> SessionID
```

**Diagram sources**
- [conversation_file.cpp:943-991](file://src/core/conversation_file.cpp#L943-L991)
- [conversation_file.cpp:878-891](file://src/core/conversation_file.cpp#L878-L891)
- [generate.cpp:9057-9125](file://src/program/generate.cpp#L9057-L9125)

The public manifest `data/gguf_fingerprints.json` records model fingerprints, architectures, tensor counts, sizes, expert-bits-per-weight breakdowns, shard file lists, and repository locations. It is used by tooling and documentation to identify published GGUF variants such as Q2_0, IQ2_XS, IQ3_XXS, IQ3_S, Swift, coder, and Unsloth variants.

**Section sources**
- [conversation_file.cpp:878-991](file://src/core/conversation_file.cpp#L878-L991)
- [generate.cpp:9057-9125](file://src/program/generate.cpp#L9057-L9125)
- [gguf_fingerprints.json:1-200](file://data/gguf_fingerprints.json#L1-L200)

## Validation, Error Handling, and Corruption Recovery
The reader performs early, precise validation before any tensor data is accessed:

| Failure | Behavior |
|---|---|
| Wrong magic | Throws a “bad magic” error. |
| Unsupported version | Throws an error stating the detected version and that only v3 is handled. |
| Truncated header | Throws an “unexpected end of file in header” error via the bounds-checked cursor. |
| Duplicate tensor name | Throws an error naming the tensor and the file. |
| Invalid dimension count | Throws an error naming the tensor. |
| Aligned data start past EOF with tensors | Throws “data section starts past EOF”. |
| Missing required architecture key | Architecture check fails downstream. |
| Unknown metadata type | Throws an “unknown metadata value type” error. |
| Implausible array length | Throws an “implausible array length” error. |
| Array nesting too deep | Throws an “array nesting too deep” error. |
| Duplicate tensor across shards | Throws an error naming both shard files. |
| Mismatched split metadata | Throws an error naming the offending shard and the conflicting field. |
| Tensor payload outside file bounds | `in_bounds()` reports false, preventing unsafe access. |

The Python reference behaves consistently: it rejects wrong magic, unsupported versions, unknown metadata types, and unknown tensor types. It also computes expected payload sizes using block geometry and refuses cases where the number of elements is not a whole number of blocks.

```mermaid
flowchart TD
    Load["Load GGUF shard(s)"] --> ValidateHeader["Validate magic, version, KV, tensor directory"]
    ValidateHeader --> ValidateSplit["Validate split metadata"]
    ValidateSplit --> IndexTensors["Index tensors and detect duplicates"]
    IndexTensors --> Bounds["Compute payload size and check bounds"]
    Bounds --> SafeAccess{"Safe to access?"}
    SafeAccess -->|Yes| Use["Pass to loader / kernel"]
    SafeAccess -->|No| Error["Throw descriptive error"]
```

**Diagram sources**
- [gguf_reader.hpp:420-708](file://include/strata/artifact/gguf_reader.hpp#L420-L708)
- [gguf_reader.py:61-142](file://tools/gguf_reader.py#L61-L142)
- [gguf_reader_test.cpp:1-129](file://src/artifact/gguf_reader_test.cpp#L1-L129)

**Section sources**
- [gguf_reader.hpp:420-708](file://include/strata/artifact/gguf_reader.hpp#L420-L708)
- [gguf_reader.py:61-142](file://tools/gguf_reader.py#L61-L142)
- [gguf_reader_test.cpp:1-129](file://src/artifact/gguf_reader_test.cpp#L1-L129)

## Version Compatibility and Migration
- **Required version**: Strata’s reader accepts only GGUF v3.
- **Architecture guard**: The compiled engine requires `general.architecture` to be `qwen4exp`. Other architectures are rejected by name before generic geometry parsing.
- **Geometry compatibility**: Model geometry is initialized from compiled constants and then overwritten by positive integer metadata keys under the `qwen4exp.` prefix. Incompatible shapes cause explicit errors about mismatched fields.
- **Quantization compatibility**: Only types with known block geometry are considered valid for payload sizing. Newer or unsupported types result in zero payload size and will fail bounds checks unless explicitly added.
- **Migration guidance**:
  - Do not rename shards from another model family; the split metadata and tensor names must belong to the same model.
  - If a shard is opened alone but declares `split.count > 1`, open the full model.
  - When adding a new quantization type, add it to both the Python reference map and the C++ block geometry and type-name table.
  - When changing GGUF version handling, update both the Python and C++ readers and their tests.
  - For expert artifacts, ensure native packs either contain the required expert blobs or provide GGUF offsets compatible with the current layout.

**Section sources**
- [gguf_reader.hpp:708-822](file://include/strata/artifact/gguf_reader.hpp#L708-L822)
- [gguf_reader.py:1-30](file://tools/gguf_reader.py#L1-L30)
- [gguf_writer.py:1-40](file://tools/gguf_writer.py#L1-L40)

## Relationship to Strata’s Internal Model Representation
GGUF is Strata’s persistent storage format; it is not the runtime memory layout. The reader converts GGUF metadata into Strata’s internal `ModelGeometry` and supplies tensor descriptors to weight loaders.

Key relationships:

| GGUF concept | Strata representation |
|---|---|
| `general.architecture` | Architecture guard; must be `qwen4exp`. |
| `qwen4exp.*` keys | Internal dimensions such as layers, embedding width, expert counts, attention heads, SSM state size, hyper-connection rank, etc. |
| `tokenizer.ggml.tokens` | Vocabulary size used by geometry. |
| `general.alignment` | Default alignment for data-section layout. |
| Tensor name, shape, type, offset | Weight descriptor passed to loaders, expert sources, or direct GGUF mappings. |
| Multi-shard model | Cross-shard tensor index used to locate the correct shard for each tensor. |
| Expert GGUF offsets | Used by `FileExpertSource` and arena loaders to read gate/up/down expert tensors directly from GGUF shards without intermediate repacking. |

```mermaid
graph LR
    GGUF["GGUF shard"] --> Reader["GgufFile / GgufModel"]
    Reader --> Geometry["ModelGeometry from qwen4exp.* keys"]
    Reader --> Weights["WeightRef / expert tensors"]
    Weights --> Kernels["CPU/GPU kernels"]
    ExpertLayout["Expert layout"] --> Experts["ExpertSource"]
    Experts --> Kernels
```

**Diagram sources**
- [gguf_reader.hpp:708-822](file://include/strata/artifact/gguf_reader.hpp#L708-L822)
- [expert_source.cpp:4293-4657](file://src/core/expert_source.cpp#L4293-L4657)

**Section sources**
- [gguf_reader.hpp:708-822](file://include/strata/artifact/gguf_reader.hpp#L708-L822)
- [expert_source.cpp:4293-4657](file://src/core/expert_source.cpp#L4293-L4657)
- [native_dense.cpp:273-274](file://src/core/native_dense.cpp#L273-L274)
- [native_head.cpp:127-127](file://src/core/native_head.cpp#L127-L127)

## Practical Examples

### Valid GGUF Header
A minimal valid header consists of:
- Magic: `0x46554747`.
- Version: `3`.
- Tensor count: non-negative integer.
- KV count: non-negative integer.

The test fixture writes this exact structure for synthetic files used by unit tests.

**Section sources**
- [gguf_reader_test.cpp:44-60](file://src/artifact/gguf_reader_test.cpp#L44-L60)

### Valid Tensor Description
A valid tensor description includes:
- A unique name within the shard.
- Between 1 and 4 dimensions.
- A supported type ID.
- An offset pointing into the aligned data section.
- A total element count divisible by the type’s block size.

For Q2_0 experts, the row width equals the first dimension, and block packing runs along that dimension.

**Section sources**
- [gguf_reader.hpp:458-543](file://include/strata/artifact/gguf_reader.hpp#L458-L543)
- [gguf_writer.py:104-145](file://tools/gguf_writer.py#L104-L145)

### Valid Manifest Structure
A manifest entry includes:
- Identifier combining model family and quantization scheme.
- Architecture tag.
- Tensor count and total file size.
- Expert-type byte counts.
- Expert bits-per-weight and overall bits-per-weight.
- Ordered shard filenames.
- Repository URL.

This enables tooling to select, verify, and reproduce GGUF variants without scanning arbitrary directories.

**Section sources**
- [gguf_fingerprints.json:1-200](file://data/gguf_fingerprints.json#L1-L200)

## Performance Considerations
- **Memory mapping**: The C++ reader uses platform-specific memory mapping instead of loading the whole file into a buffer, reducing memory pressure and enabling large GGUF artifacts.
- **Header-only parsing**: The reader parses metadata and tensor directories without decoding tensor payloads, allowing fast preflight and split validation.
- **Alignment-aware layout**: Alignment avoids unnecessary copies during tensor access and keeps kernel expectations consistent with llama.cpp-style layouts.
- **In-place expert reads**: Expert tensors can be read directly from GGUF shards through offsets, avoiding an intermediate repacked expert blob when appropriate.
- **Fingerprint sampling**: Session fingerprints sample the head and tail of files rather than hashing entire GB-scale artifacts, keeping session identity computation efficient.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide

| Symptom | Likely Cause | Resolution |
|---|---|---|
| `not a GGUF file (bad magic)` | File is corrupted, truncated, or not a GGUF artifact. | Re-download or rebuild the GGUF. |
| `GGUF vN, this reader handles v3` | Artifact uses an unsupported GGUF version. | Rebuild with a compatible GGUF v3 writer. |
| `duplicate tensor name` | Two tensors in the same shard share a name. | Fix the GGUF writer or shard assembly. |
| `data section starts past EOF` | File claims tensors but ends before the aligned data region. | Repack the GGUF; ensure tensor data is written after alignment. |
| `architecture is ..., this engine requires 'qwen4exp'` | Artifact belongs to another model family. | Use a qwen4exp GGUF or change the compiled architecture. |
| `missing qwen4exp.block_count` | Required geometry metadata is absent. | Regenerate metadata from the model definition. |
| `tensor ... is in two shards` | Same tensor name appears in multiple shards. | Ensure shard partitioning assigns each tensor exactly once. |
| `does not declare itself shard N` | Split metadata is inconsistent. | Re-split the model or use the intended shard collection. |
| Expert load fails with GGUF offset mismatch | Native expert layout or offsets are stale. | Repack experts with the current toolchain or regenerate GGUF offsets. |
| Session restore says model fingerprint differs | Model files changed since the session was saved. | Discard the stale session or restore with the original model files. |

**Section sources**
- [gguf_reader.hpp:420-708](file://include/strata/artifact/gguf_reader.hpp#L420-L708)
- [gguf_reader_test.cpp:1-129](file://src/artifact/gguf_reader_test.cpp#L1-L129)
- [expert_source.cpp:4354-4407](file://src/core/expert_source.cpp#L4354-L4407)
- [conversation_file.cpp:1209-1210](file://src/core/conversation_file.cpp#L1209-L1210)

## Conclusion
Strata’s GGUF specification is a focused subset of GGUF v3 tuned for qwen4exp models and mixed-precision expert workloads. It enforces strict header validation, architecture guards, multi-shard consistency, and bounds-checked tensor layouts. Quantization support covers standard Q4/Q5/Q8 families, K-quants, introspective IQ formats, MXFP4, NVFP4, and Strata’s Q2_0 expert encoding. Integrity and caching rely on deterministic model and configuration fingerprints rather than filenames alone. Correct GGUF artifacts require unique tensor names, consistent split metadata, supported type IDs, whole-block shapes, and alignment-compatible data sections.

[No sources needed since this section summarizes without analyzing specific files]