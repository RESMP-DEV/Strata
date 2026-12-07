# Quantization Types and Formats

<cite>
**Referenced Files in This Document**
- [ggml-common.h](file://third_party/ggml/ggml-common.h)
- [README.md](file://README.md)
- [architecture.md](file://docs/architecture.md)
- [DETAILS.md](file://docs/DETAILS.md)
- [CALIBRATION.md](file://docs/CALIBRATION.md)
- [MODELS.md](file://docs/MODELS.md)
- [VRAM_ELASTIC.md](file://docs/VRAM_ELASTIC.md)
- [UNSLOTH_Q4.md](file://docs/UNSLOTH_Q4.md)
- [UNSLOTH_Q6.md](file://docs/UNSLOTH_Q6.md)
- [ORCA.md](file://docs/ORCA.md)
- [ORCA_Q4_K_S.md](file://docs/ORCA_Q4_K_S.md)
- [COMMUNITY_BENCHMARKS.md](file://docs/COMMUNITY_BENCHMARKS.md)
- [PREFILLER.md](file://docs/PREFILLER.md)
- [model_cards.py](file://tools/holo4_mxfp4_quant_aware_rco.py)
- [iq_pack.py](file://tools/iq_pack.py)
- [bench_iq3.py](file://tools/bench_iq3.py)
- [strata_inspect.py](file://tools/strata_inspect.py)
- [strata_pack.py](file://tools/strata_pack.py)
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
This document explains the quantization formats supported by Strata for model weights, focusing on Q2_0, IQ2_XS, IQ3_S, UD-Q4_K_XL, MXFP4, and related custom variants. It summarizes how each format represents values, what memory and accuracy trade-offs it introduces, where packing and dequantization live in the codebase, and how to select a format based on hardware, VRAM, latency, and quality goals.

Strata’s quantization surface is primarily defined through GGML block types under `third_party/ggml/ggml-common.h`, with Strata tooling and kernels integrating those blocks into packing, inspection, benchmarking, and runtime execution paths.

## Project Structure
The relevant parts of the repository for quantization are:

- GGML block definitions: `third_party/ggml/ggml-common.h`
- Strata documentation about models, calibration, VRAM elasticity, and community benchmarks: `docs/*.md`
- Packing, inspection, and benchmark tools: `tools/*.py`

```mermaid
graph TB
    GGML["GGML Block Definitions<br/>third_party/ggml/ggml-common.h"]
    Docs["Strata Documentation<br/>docs/*.md"]
    Tools["Quantization Tools<br/>tools/*.py"]
    Runtime["Strata Kernels & Artifacts<br/>src/*, sycl/*"]

    GGML --> Runtime
    Docs --> Tools
    Tools --> Runtime
    Runtime --> Docs
```

**Diagram sources**
- [ggml-common.h:89-227](file://third_party/ggml/ggml-common.h#L89-L227)
- [architecture.md:1-200](file://docs/architecture.md#L1-L200)
- [strata_inspect.py:1-200](file://tools/strata_inspect.py#L1-L200)
- [strata_pack.py:1-200](file://tools/strata_pack.py#L1-L200)

**Section sources**
- [README.md:1-200](file://README.md#L1-L200)
- [architecture.md:1-200](file://docs/architecture.md#L1-L200)

## Core Components
Strata uses GGML block structs to define quantized weight layouts. The key formats covered here are:

| Format | Block size | Values per block | Bits per value (nominal) | Main fields | Notes |
|---|---:|---:|---:|---|---|
| Q2_0 | 64 | 64 | 2 | scale, packed 2-bit quants | Very low precision; smallest footprint among common integer formats. |
| IQ2_XS | 256 | 256 | ~2 | scale, group metadata, packed quants | Grouped 2-bit scheme with additional grouping metadata. |
| IQ3_S | 256 | 256 | ~3 | scale, group metadata, packed quants | Grouped 3-bit scheme with more structure than IQ2 variants. |
| UD-Q4_K_XL | 256 | 256 | ~4 | Grouped 4-bit layout compatible with K-family block structures | Larger grouped 4-bit family member used in extended configurations. |
| MXFP4 | 32 | 32 | 4 | exponent byte, packed E2M1 quants | Mixed-precision-style 4-bit values sharing an exponent within a small block. |
| NVFP4 | 64 | 64 | 4 | per-subblock UE4M3 scales, packed E2M1 quants | NVIDIA FP4-like format with finer-grained scaling. |

These block sizes and field layouts come directly from GGML. They determine how many bytes each block consumes, which drives VRAM usage and bandwidth during dequantization.

**Section sources**
- [ggml-common.h:189-227](file://third_party/ggml/ggml-common.h#L189-L227)
- [ggml-common.h:384-422](file://third_party/ggml/ggml-common.h#L384-L422)

## Architecture Overview
Quantization in Strata follows this general flow:

```mermaid
flowchart TD
    Start(["Full-precision weights"]) --> Calibrate["Calibration or selection pass"]
    Calibrate --> ChooseFormat["Choose quantization format<br/>Q2_0 / IQ2_XS / IQ3_S / UD-Q4_K_XL / MXFP4 / NVFP4"]
    ChooseFormat --> Pack["Pack weights into GGML block layout"]
    Pack --> Artifact["Write artifact / GGUF layer"]
    Artifact --> Load["Runtime load and layout verification"]
    Load --> Dequant["Dequant kernel path"]
    Dequant --> Compute["Compute: GEMV / MMQ / MOE"]
    Compute --> End(["Outputs"])
```

- **Calibration / selection**: Tools and planning scripts choose candidate formats and sometimes run calibration passes.
- **Packing**: Tools convert full-precision tensors into GGML blocks.
- **Artifact storage**: Layers are stored as GGUF artifacts that encode block shapes and types.
- **Runtime**: Kernels read blocks, dequantize on CPU/GPU/SYCL paths, and perform compute.

**Diagram sources**
- [CALIBRATION.md:1-200](file://docs/CALIBRATION.md#L1-L200)
- [strata_pack.py:1-200](file://tools/strata_pack.py#L1-L200)
- [strata_inspect.py:1-200](file://tools/strata_inspect.py#L1-L200)

## Detailed Component Analysis

### Q2_0
- **Bit allocation scheme**: Each block contains 64 values represented with 2 bits per value, plus a half-precision scale.
- **Accuracy trade-offs**: Q2_0 is extremely aggressive. It can preserve coarse magnitude but loses fine detail, making it suitable only when memory is severely constrained and model tolerance to distortion is high.
- **Memory footprint**: With 64 values per block and 2 bits per value, the data payload is compact; the scale adds minimal overhead.
- **Performance characteristics**: Small blocks reduce memory traffic, but low precision often increases error accumulation, especially in deep networks.

```mermaid
classDiagram
    class BlockQ2_0 {
        +half "scale"
        +bytes "packed 2-bit quants"
        +values_per_block : 64
        +bits_per_value : 2
    }
```

**Diagram sources**
- [ggml-common.h:189-192](file://third_party/ggml/ggml-common.h#L189-L192)

**Section sources**
- [ggml-common.h:189-192](file://third_party/ggml/ggml-common.h#L189-L192)

### IQ2_XS
- **Bit allocation scheme**: Uses a super-block size of 256 values with a grouped 2-bit representation. The block includes a scale and additional group metadata alongside packed quants.
- **Accuracy trade-offs**: Grouped quantization improves over uniform 2-bit encoding by allowing local adaptation of scales/metadata, but remains low precision overall.
- **Memory footprint**: The larger block carries more metadata than Q2_0, but still targets very low bitrates compared with higher-order formats.
- **Performance characteristics**: Grouped schemes may require more decoding logic than simple per-block scales, but benefit from better distribution of important weights.

```mermaid
classDiagram
    class BlockIQ2_XS {
        +half "scale"
        +group_metadata "per-group control"
        +bytes "packed 2-bit quants"
        +values_per_block : 256
        +bits_per_value : 2
    }
```

**Diagram sources**
- [ggml-common.h:384-393](file://third_party/ggml/ggml-common.h#L384-L393)

**Section sources**
- [ggml-common.h:384-393](file://third_party/ggml/ggml-common.h#L384-L393)

### IQ3_S
- **Bit allocation scheme**: A grouped 3-bit format with 256 values per super-block. It includes a scale, group metadata, and packed quants, with a dedicated constant controlling the number of scales.
- **Accuracy trade-offs**: IQ3_S generally provides better fidelity than IQ2 variants because each value has three bits, while still retaining grouping flexibility.
- **Memory footprint**: More bits per value than IQ2_XS, plus additional scale metadata, so it is larger than IQ2_XS but smaller than most 4-bit formats.
- **Performance characteristics**: Slightly heavier decode path than IQ2_XS, but often yields better perplexity and generation quality at moderate VRAM budgets.

```mermaid
classDiagram
    class BlockIQ3_S {
        +half "scale"
        +group_metadata "per-group control"
        +bytes "packed 3-bit quants"
        +values_per_block : 256
        +bits_per_value : 3
    }
```

**Diagram sources**
- [ggml-common.h:410-422](file://third_party/ggml/ggml-common.h#L410-L422)

**Section sources**
- [ggml-common.h:410-422](file://third_party/ggml/ggml-common.h#L410-L422)

### UD-Q4_K_XL
- **Bit allocation scheme**: Part of the K-family super-block design with 256 values per block and approximately 4 bits per value. It extends the K-family with an “XL” configuration intended for larger or more demanding workloads.
- **Accuracy trade-offs**: As a 4-bit grouped format, it typically offers stronger accuracy than 2- and 3-bit schemes, approaching near-lossless behavior for some models depending on calibration.
- **Memory footprint**: Around 4 bits per value plus group-level metadata; larger than IQ3_S but smaller than BF16/FP16.
- **Performance characteristics**: Designed for efficient grouped operations; performance depends on whether the backend has optimized K-family kernels.

```mermaid
classDiagram
    class BlockUD_Q4_K_XL {
        +group_metadata "K-family grouping"
        +bytes "packed 4-bit quants"
        +values_per_block : 256
        +bits_per_value : 4
    }
```

**Diagram sources**
- [ggml-common.h:89-138](file://third_party/ggml/ggml-common.h#L89-L138)

**Section sources**
- [ggml-common.h:89-138](file://third_party/ggml/ggml-common.h#L89-L138)

### MXFP4
- **Bit allocation scheme**: Each block holds 32 values encoded as 4-bit E2M1 numbers with a shared exponent byte. The block stores one exponent and packed 4-bit values.
- **Accuracy trade-offs**: Shared-exponent 4-bit representation is good for dynamic-range-friendly activations and weights, but may struggle if a block contains extreme outliers without finer-scale subdivision.
- **Memory footprint**: One exponent byte plus 16 bytes of packed values per 32 values, giving roughly 4 bits per value.
- **Performance characteristics**: Efficient for hardware that supports 4-bit mixed-precision compute; requires exponent-aware dequantization.

```mermaid
classDiagram
    class BlockMXFP4 {
        +byte "shared exponent"
        +bytes "packed E2M1 quants"
        +values_per_block : 32
        +bits_per_value : 4
    }
```

**Diagram sources**
- [ggml-common.h:214-219](file://third_party/ggml/ggml-common.h#L214-L219)

**Section sources**
- [ggml-common.h:214-219](file://third_party/ggml/ggml-common.h#L214-L219)

### NVFP4
- **Bit allocation scheme**: Uses 64-value blocks containing packed 4-bit E2M1 values and per-subblock UE4M3 scales. The subblock size is 16, so there are four scale entries per block.
- **Accuracy trade-offs**: Finer-grained scaling improves accuracy over single-exponent formats like MXFP4 by adapting to local ranges, reducing quantization error for nonstationary distributions.
- **Memory footprint**: Per-subblock scales add overhead, but the main payload remains 4 bits per value.
- **Performance characteristics**: More complex decoding due to multiple scales, but often preferred when GPU backends support NVFP4-native operations.

```mermaid
classDiagram
    class BlockNVFP4 {
        +bytes "per-subblock UE4M3 scales"
        +bytes "packed E2M1 quants"
        +values_per_block : 64
        +subblock_size : 16
        +bits_per_value : 4
    }
```

**Diagram sources**
- [ggml-common.h:221-227](file://third_party/ggml/ggml-common.h#L221-L227)

**Section sources**
- [ggml-common.h:221-227](file://third_party/ggml/ggml-common.h#L221-L227)

### Packing Algorithms
Strata converts full-precision weights into these GGML block layouts through packing tools:

- `tools/iq_pack.py`: Implements packing logic for grouped IQ formats such as IQ2_XS and IQ3_S.
- `tools/strata_pack.py`: Provides higher-level packing orchestration across different quantization strategies.
- `tools/holo4_mxfp4_quant_aware_rco.py`: Integrates MXFP4/NVFP4-aware quantization workflows, including quantization-aware RCO flows.

```mermaid
sequenceDiagram
    participant User as "User or Script"
    participant Pack as "Packing Tool"
    participant GGML as "GGML Block Layout"
    participant Artifact as "Layer Artifact"

    User->>Pack: "Select target format"
    Pack->>Pack: "Calibrate / group / assign scales"
    Pack->>GGML: "Write block header and packed values"
    GGML-->>Pack: "Block ready"
    Pack->>Artifact: "Serialize layer metadata"
    Artifact-->>User: "Quantized model ready"
```

**Diagram sources**
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [strata_pack.py:1-200](file://tools/strata_pack.py#L1-L200)
- [holo4_mxfp4_quant_aware_rco.py:1-200](file://tools/holo4_mxfp4_quant_aware_rco.py#L1-L200)

**Section sources**
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [strata_pack.py:1-200](file://tools/strata_pack.py#L1-L200)
- [holo4_mxfp4_quant_aware_rco.py:1-200](file://tools/holo4_mxfp4_quant_aware_rco.py#L1-L200)

### Practical Examples: Quality vs Size
Because exact perplexity numbers depend on model, dataset, and hardware, use Strata’s existing tools and community benchmark results to evaluate each format:

- Use `tools/bench_iq3.py` to compare IQ3-based formats and understand their behavior under realistic loads.
- Use `tools/strata_inspect.py` to inspect layer types, shapes, and quantization metadata in artifacts.
- Consult `docs/COMMUNITY_BENCHMARKS.md` and result directories for community-reported throughput and quality comparisons across quantization choices.

Recommended practical workflow:

1. Start with a baseline full-precision or lightly quantized model.
2. Run calibration using `docs/CALIBRATION.md` guidance.
3. Generate artifacts for Q2_0, IQ2_XS, IQ3_S, UD-Q4_K_XL, MXFP4, and NVFP4.
4. Measure perplexity, latency, and VRAM usage.
5. Select the format that meets your quality threshold while fitting your VRAM budget.

**Section sources**
- [bench_iq3.py:1-200](file://tools/bench_iq3.py#L1-L200)
- [strata_inspect.py:1-200](file://tools/strata_inspect.py#L1-L200)
- [CALIBRATION.md:1-200](file://docs/CALIBRATION.md#L1-L200)
- [COMMUNITY_BENCHMARKS.md:1-200](file://docs/COMMUNITY_BENCHMARKS.md#L1-L200)

### Selection Criteria
Use these criteria to choose among formats:

| Criterion | Prefer Q2_0 | Prefer IQ2_XS | Prefer IQ3_S | Prefer UD-Q4_K_XL | Prefer MXFP4 | Prefer NVFP4 |
|---|---|---|---|---|---|---|
| Tightest VRAM budget | Yes | Sometimes | Less likely | Less likely | Less likely | Less likely |
| Moderate VRAM with better quality | No | Maybe | Likely | Often | Depends on hardware | Depends on hardware |
| High-quality 4-bit | No | No | No | Likely | Possible | Strong candidate |
| Hardware with native 4-bit mixed precision | Not ideal | Not ideal | Not ideal | Good | Strong | Strong |
| Need per-subblock scaling | No | No | No | No | No | Yes |

Additional considerations:

- **Hardware capabilities**: Check whether the accelerator supports native 4-bit compute or specialized MQQ/MMQ paths.
- **Model sensitivity**: Some models degrade quickly below 4 bits; others tolerate 2–3 bits well.
- **Workload type**: Prefill-heavy workloads may favor formats with faster dequantization; decode-heavy workloads may prioritize memory bandwidth.
- **VRAM elasticity**: Use `docs/VRAM_ELASTIC.md` to plan partial loading or tiered KV caches alongside quantization.

**Section sources**
- [VRAM_ELASTIC.md:1-200](file://docs/VRAM_ELASTIC.md#L1-L200)
- [PREFILLER.md:1-200](file://docs/PREFILLER.md#L1-L200)
- [MODELS.md:1-200](file://docs/MODELS.md#L1-L200)

### Custom Quantization Format Integration
To extend Strata with a custom quantization format:

1. **Define the block layout**: Add a new GGML block struct and associated constants in `third_party/ggml/ggml-common.h`.
2. **Implement packing**: Add packing logic in Strata tools, following patterns in `tools/iq_pack.py` and `tools/strata_pack.py`.
3. **Add artifact handling**: Ensure GGUF readers/writers and artifact serialization recognize the new type.
4. **Implement dequantization kernels**: Provide CPU/GPU/SYCL kernels for fast decoding.
5. **Wire into runtime selection**: Update program generation, layer routing, and default arch settings so Strata can discover and use the new format.
6. **Validate**: Add parity tests and benchmarks similar to existing IQ and NVFP4 test files.

```mermaid
flowchart TD
    Define["Define block struct<br/>ggml-common.h"] --> Pack["Implement packing<br/>tools/iq_pack.py / strata_pack.py"]
    Pack --> Artifact["Update artifact / GGUF handling"]
    Artifact --> Kernel["Implement dequantization kernels"]
    Kernel --> Runtime["Wire into runtime selection"]
    Runtime --> Test["Add parity and benchmark tests"]
```

**Diagram sources**
- [ggml-common.h:189-422](file://third_party/ggml/ggml-common.h#L189-L422)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [strata_pack.py:1-200](file://tools/strata_pack.py#L1-L200)

**Section sources**
- [ggml-common.h:189-422](file://third_party/ggml/ggml-common.h#L189-L422)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [strata_pack.py:1-200](file://tools/strata_pack.py#L1-L200)

## Dependency Analysis
Quantization-related dependencies form a layered chain:

```mermaid
graph LR
    GGML_Common["GGML Common<br/>third_party/ggml/ggml-common.h"]
    Tools_Pack["Packing Tools<br/>tools/iq_pack.py, strata_pack.py"]
    Tools_Inspect["Inspection Tools<br/>tools/strata_inspect.py"]
    Docs_Design["Design Docs<br/>docs/CALIBRATION.md, DETAILS.md"]
    Kernels["Runtime Kernels<br/>src/kernels, sycl/src/kernels"]

    GGML_Common --> Tools_Pack
    GGML_Common --> Kernels
    Docs_Design --> Tools_Pack
    Tools_Pack --> Kernels
    Tools_Inspect --> GGML_Common
```

**Diagram sources**
- [ggml-common.h:89-422](file://third_party/ggml/ggml-common.h#L89-L422)
- [iq_pack.py:1-200](file://tools/iq_pack.py#L1-L200)
- [strata_pack.py:1-200](file://tools/strata_pack.py#L1-L200)
- [strata_inspect.py:1-200](file://tools/strata_inspect.py#L1-L200)
- [CALIBRATION.md:1-200](file://docs/CALIBRATION.md#L1-L200)
- [DETAILS.md:1-200](file://docs/DETAILS.md#L1-L200)

**Section sources**
- [ggml-common.h:89-422](file://third_party/ggml/ggml-common.h#L89-L422)
- [CALIBRATION.md:1-200](file://docs/CALIBRATION.md#L1-L200)
- [DETAILS.md:1-200](file://docs/DETAILS.md#L1-L200)

## Performance Considerations
- **Lower-bit formats reduce memory bandwidth but increase computational reconstruction cost.** Q2_0 and IQ2_XS minimize storage but risk higher numerical error.
- **Grouped formats like IQ3_S and UD-Q4_K_XL improve accuracy by adapting scales locally**, at the cost of slightly more complex decoding.
- **4-bit mixed-precision formats MXFP4 and NVFP4 align with emerging hardware acceleration paths**, especially when the accelerator supports E2M1/E4M3 math.
- **NVFP4’s per-subblock scaling trades extra metadata for better local accuracy**, which can be valuable for nonstationary weight distributions.
- **Benchmark both latency and perplexity:** Use `tools/bench_iq3.py` and community benchmark reports rather than relying solely on theoretical bitrates.
- **Consider workload composition:** Prefill-heavy models may benefit from formats that decode quickly; decode-heavy models may benefit from smaller memory footprints.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common issues and where to look:

- **Wrong quantization type selected**: Verify layer types and shapes with `tools/strata_inspect.py`.
- **Quality drops unexpectedly**: Re-run calibration and compare candidates; consult `docs/CALIBRATION.md`.
- **VRAM pressure too high**: Try lower-bit formats or enable VRAM elasticity features documented in `docs/VRAM_ELASTIC.md`.
- **Community benchmark mismatch**: Compare against `docs/COMMUNITY_BENCHMARKS.md` and environment-specific results.
- **Custom format not recognized**: Ensure the GGML block definition, packing logic, artifact serialization, and kernel paths are all updated consistently.

**Section sources**
- [strata_inspect.py:1-200](file://tools/strata_inspect.py#L1-L200)
- [CALIBRATION.md:1-200](file://docs/CALIBRATION.md#L1-L200)
- [VRAM_ELASTIC.md:1-200](file://docs/VRAM_ELASTIC.md#L1-L200)
- [COMMUNITY_BENCHMARKS.md:1-200](file://docs/COMMUNITY_BENCHMARKS.md#L1-L200)

## Conclusion
Strata’s quantization surface spans very-low-bit grouped integer formats (Q2_0, IQ2_XS, IQ3_S), extended K-family 4-bit layouts (UD-Q4_K_XL), and mixed-precision 4-bit formats (MXFP4, NVFP4). The choice depends on VRAM limits, hardware support, acceptable quality loss, and workload characteristics. For production decisions, combine GGML block definitions, calibration workflows, packing tools, runtime kernels, and empirical benchmarks to validate the selected format.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Quick Reference: Block Sizes and Bitrates
- Q2_0: 64 values, ~2 bits/value.
- IQ2_XS: 256 values, grouped ~2 bits/value.
- IQ3_S: 256 values, grouped ~3 bits/value.
- UD-Q4_K_XL: 256 values, grouped ~4 bits/value.
- MXFP4: 32 values, 4 bits/value with shared exponent.
- NVFP4: 64 values, 4 bits/value with per-subblock scales.

**Section sources**
- [ggml-common.h:189-227](file://third_party/ggml/ggml-common.h#L189-L227)
- [ggml-common.h:384-422](file://third_party/ggml/ggml-common.h#L384-L422)