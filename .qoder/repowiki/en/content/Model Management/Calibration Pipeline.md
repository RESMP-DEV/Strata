# Calibration Pipeline

<cite>
**Referenced Files in This Document**
- [CALIBRATION.md](file://docs/CALIBRATION.md)
- [architecture.md](file://docs/architecture.md)
- [standard_imatrix.py](file://tools/standard_imatrix.py)
- [calibration_npy.py](file://tools/calibration_npy.py)
- [generate.cpp](file://src/program/generate.cpp)
- [MODEL_CARDS.md](file://docs/MODEL_CARDS.md)
- [iq2-imatrix-npu-experiment.json](file://evidence/iq2-imatrix-npu-experiment.json)
- [standard-calibration-token-imatrix.json](file://evidence/standard-calibration-token-imatrix.json)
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
This document explains Strata’s calibration pipeline for importance-matrix-based quantization, focusing on the iMatrix token generation process and its role in optimizing quantization accuracy. It traces the workflow from a pinned raw text corpus through preprocessing, token sampling, statistical analysis by llama.cpp’s `llama-imatrix`, and final calibrated artifacts consumed by quantization. It also documents the standard RESMP-DEV calibration corpus, exact-token handling, parameter choices, reproducibility receipts, and how calibration quality relates to later model performance controls.

## Project Structure
The calibration pipeline is primarily implemented in Python tooling under `tools/`, with documentation in `docs/` and supporting evidence under `evidence/`. The runtime engine consumes iMatrix data during quantization rather than at normal inference time.

```mermaid
graph TB
    Corpus["RESMP-DEV<br/>ptq-calibration-corpus"] --> Exporter["standard_imatrix.py"]
    Exporter --> Tokens["calibration_256x2048.i32"]
    Tokens --> Imatrix["llama-imatrix<br/>--token-file"]
    Model["Target GGUF model"] --> Imatrix
    Imatrix --> Artifact["*.imatrix.gguf"]
    Artifact --> Quantizer["Quantization pipeline"]
```

**Diagram sources**
- [standard_imatrix.py:1-363](file://tools/standard_imatrix.py#L1-L363)
- [CALIBRATION.md:1-132](file://docs/CALIBRATION.md#L1-L132)

**Section sources**
- [architecture.md:27-40](file://docs/architecture.md#L27-L40)
- [CALIBRATION.md:1-132](file://docs/CALIBRATION.md#L1-L132)

## Core Components
- **Standard token exporter:** `tools/standard_imatrix.py` pins the dataset repository, revision, NumPy matrix shape, tokenizer identity, expected SHA-256 values, and the resulting little-endian int32 token stream.
- **Numpy calibration writer:** `tools/calibration_npy.py` converts validated raw token streams into deterministic `.npy` matrices without NumPy, preserving byte-for-byte tokens and recording source/output hashes.
- **llama-imatrix integration:** The script builds or locates `llama-imatrix`, validates that it supports the `--token-file` option, prepares command-line arguments, and optionally resumes partial runs.
- **Calibration contract and policy:** `docs/CALIBRATION.md` distinguishes the public iMatrix used historically from the RESMP-DEV standard calibration corpus and explains why exact-token handling matters.
- **Runtime calibration trace:** `src/program/generate.cpp` emits a runtime pipeline calibration trace for expert routing confidence, which is separate from the offline iMatrix but demonstrates how calibration-like statistics are observed during execution.

**Section sources**
- [standard_imatrix.py:1-100](file://tools/standard_imatrix.py#L1-L100)
- [calibration_npy.py:1-80](file://tools/calibration_npy.py#L1-L80)
- [CALIBRATION.md:1-132](file://docs/CALIBRATION.md#L1-L132)
- [generate.cpp:14383-14516](file://src/program/generate.cpp#L14383-L14516)

## Architecture Overview
Strata’s calibration architecture separates three responsibilities:

1. **Data provenance:** A pinned dataset view and tokenizer produce a fixed token sequence.
2. **Token export:** The sequence is converted into a small, verifiable, tokenizer-free binary representation.
3. **Importance measurement:** `llama-imatrix` reads those tokens directly against the target model vocabulary and writes an iMatrix artifact.

```mermaid
sequenceDiagram
    participant User as "User"
    participant Script as "standard_imatrix.py"
    participant Dataset as "HuggingFace dataset"
    participant Tokenizer as "Pinned Qwen tokenizer"
    participant Imatrix as "llama-imatrix"
    participant Model as "Target GGUF"

    User->>Script: Run preparation + build tools
    Script->>Dataset: Download pinned calibration NPY and receipt
    Script->>Tokenizer: Download pinned tokenizer.json
    Script->>Script: Verify SHA-256 values
    Script->>Script: Export int32 token stream
    Script->>Imatrix: Build or validate --token-file support
    Script->>Model: Validate tokenizer.ggml metadata
    Script->>Imatrix: Execute with token file, context, chunks
    Imatrix-->>Script: Write *.imatrix.gguf
```

**Diagram sources**
- [standard_imatrix.py:101-200](file://tools/standard_imatrix.py#L101-L200)
- [standard_imatrix.py:201-363](file://tools/standard_imatrix.py#L201-L363)
- [CALIBRATION.md:40-132](file://docs/CALIBRATION.md#L40-L132)

## Detailed Component Analysis

### iMatrix Token Generation Process
The iMatrix token generation process avoids retokenizing raw text. Instead, it loads a preselected set of contiguous token windows from a pinned dataset and exports them as a raw integer stream. This preserves the original sampling boundaries and prevents downstream randomness from changing the calibration distribution.

Key behaviors:
- Downloads a specific dataset view containing 256 disjoint windows of 2,048 token IDs.
- Verifies both the dataset NPY and its associated receipt.
- Downloads and verifies a pinned tokenizer JSON.
- Converts the dataset’s int64 values into a little-endian unsigned int32 stream.
- Validates every token ID against the target GGUF’s vocabulary and tokenizer contract.
- Writes a reproducible `.i32` token file whose SHA-256 is checked.

```mermaid
flowchart TD
    Start(["Start standard_imatrix.py"]) --> Download["Download pinned dataset and tokenizer"]
    Download --> Verify["Verify dataset, receipt, and tokenizer hashes"]
    Verify --> Convert["Convert int64 dataset to little-endian int32"]
    Convert --> SaveTokens["Save calibration_256x2048.i32"]
    SaveTokens --> ValidateVocab["Validate target model vocabulary and tokenizer contract"]
    ValidateVocab --> CheckImatrix["Check llama-imatrix --token-file support"]
    CheckImatrix --> Command["Build llama-imatrix command"]
    Command --> Execute["Run llama-imatrix over token stream"]
    Execute --> Output["Write iMatrix GGUF artifact"]
```

**Diagram sources**
- [standard_imatrix.py:101-199](file://tools/standard_imatrix.py#L101-L199)
- [standard_imatrix.py:201-363](file://tools/standard_imatrix.py#L201-L363)

#### Data Structures and Contracts
| Concept | Description |
|---|---|
| Pinned dataset | `RESMP-DEV/ptq-calibration-corpus@6ef2bbf949b94192ee8bb78d45a2fc840a10cff5` |
| Dataset view | `data/tokenizers/qwen3.8-27b/calibration_256x2048.npy` |
| Expected shape | 256 sequences × 2,048 tokens = 524,288 tokens |
| Token format | Little-endian unsigned int32 stream |
| Tokenizer identity | `Qwen/Qwen3.8-27B@1d4bf0f2ff6012fd039f2fa52739d0dd7c60c0` |
| Vocabulary contract | `tokenizer.ggml.pre=qwen35`; EOS `248046`; all token IDs must belong to the target model |
| Resume key | `imatrix.chunk_count` metadata in the output GGUF |

**Section sources**
- [standard_imatrix.py:1-100](file://tools/standard_imatrix.py#L1-L100)
- [standard_imatrix.py:201-260](file://tools/standard_imatrix.py#L201-L260)
- [CALIBRATION.md:10-45](file://docs/CALIBRATION.md#L10-L45)

### Calibration Workflow: Raw Text Corpus to Calibrated Artifacts
Although the current standard path uses a pre-tokenized NumPy array, the conceptual end-to-end calibration flow is:

1. **Raw corpus selection:** A mixed-source compilation under `PROVENANCE.md` supplies a larger token pool.
2. **Seeded window selection:** A deterministic permutation selects 256 nonoverlapping 2,048-token windows.
3. **Export to canonical token stream:** The selected windows become `calibration_256x2048.i32`.
4. **Validation:** Every token ID is checked against the target vocabulary.
5. **Statistical analysis:** `llama-imatrix` computes per-tensor importance scores using the token stream.
6. **Artifact creation:** The importance matrix is written as a GGUF file consumable by quantization.

```mermaid
flowchart TD
    RawText["Raw text corpus pool"] --> SeededSelection["Seeded permutation selects windows"]
    SeededSelection --> NPY["256×2048 token IDs"]
    NPY --> Int32Stream["Little-endian int32 stream"]
    Int32Stream --> VocabularyCheck["Target vocabulary validation"]
    VocabularyCheck --> ImportanceCalculation["llama-imatrix importance calculation"]
    ImportanceCalculation --> IMatrixArtifact["iMatrix GGUF artifact"]
```

**Diagram sources**
- [CALIBRATION.md:10-45](file://docs/CALIBRATION.md#L10-L45)
- [standard_imatrix.py:101-199](file://tools/standard_imatrix.py#L101-L199)

**Section sources**
- [CALIBRATION.md:10-45](file://docs/CALIBRATION.md#L10-L45)
- [standard_imatrix.py:101-199](file://tools/standard_imatrix.py#L101-L199)

### Preprocessing Steps
Preprocessing is intentionally conservative:

- No tokenizer is applied during conversion from the standard NumPy view.
- No shuffling or resampling occurs after the dataset’s seeded permutation.
- The output `.i32` stream contains only nonnegative integers.
- If a source receipt is provided, `calibration_npy.py` cross-checks the declared SHA-256 and geometry.

This design ensures that calibration tokens are not silently altered by different tokenizers or sample-ordering behavior.

**Section sources**
- [calibration_npy.py:1-80](file://tools/calibration_npy.py#L1-L80)
- [CALIBRATION.md:40-65](file://docs/CALIBRATION.md#L40-L65)

### Token Sampling Strategy
The standard calibration strategy emphasizes stability over raw corpus size:

| Parameter | Standard value | Meaning |
|---|---:|---|
| Number of sequences | 256 | Disjoint calibration windows |
| Sequence length | 2,048 | Context window preserved per sample |
| Total tokens | 524,288 | Product of sequences and sequence length |
| Sampling method | Dataset’s seeded permutation | Deterministic subset of a larger token pool |
| Default llama-imatrix chunk count | 256 | Matches the number of available windows |
| Default context passed to llama-imatrix | 2,048 | Preserves the original token window size |

The documentation notes that the earlier experiment used fewer tokens (319 chunks of 512 tokens) and a different dataset identity. The RESMP-DEV standard provides more calibration tokens and longer contexts.

**Section sources**
- [CALIBRATION.md:10-45](file://docs/CALIBRATION.md#L10-L45)
- [standard_imatrix.py:1-40](file://tools/standard_imatrix.py#L1-L40)
- [standard_imatrix.py:260-320](file://tools/standard_imatrix.py#L260-L320)

### Statistical Analysis and Convergence Criteria
The actual importance computation is performed by `llama-imatrix`. Strata’s helper does not implement the statistical algorithm itself; it prepares inputs, invokes the tool, and records configuration.

Observed behavior:
- Perplexity evaluation is disabled (`--no-ppl`).
- The main iMatrix is written every ten chunks.
- Intermediate snapshots are saved every fifty chunks.
- Resuming reads `imatrix.chunk_count` from the existing output and asks `llama-imatrix` to skip exactly that many windows.
- There is no built-in convergence threshold in the wrapper; progress is checkpointed rather than terminated by a numerical stopping criterion.

```mermaid
flowchart TD
    Start(["Run llama-imatrix"]) --> WriteMain["Write main iMatrix every 10 chunks"]
    WriteMain --> Snapshot["Save numbered snapshot every 50 chunks"]
    Snapshot --> Continue{"More chunks?"}
    Continue -->|Yes| NextChunk["Process next chunk"]
    NextChunk --> WriteMain
    Continue -->|No| Done(["Complete iMatrix GGUF"])
```

**Diagram sources**
- [standard_imatrix.py:260-320](file://tools/standard_imatrix.py#L260-L320)
- [standard_imatrix.py:201-260](file://tools/standard_imatrix.py#L201-L260)

**Section sources**
- [standard_imatrix.py:201-320](file://tools/standard_imatrix.py#L201-L320)
- [CALIBRATION.md:65-100](file://docs/CALIBRATION.md#L65-L100)

### Calibration Parameters
The following parameters control calibration behavior:

| Parameter | Default / Value | Purpose |
|---|---:|---|
| `--context` | 2,048 | Token context length forwarded to `llama-imatrix` |
| `--chunks` | 256 | Number of token windows processed |
| `--resume` | Off | Enables loading previous output and continuing at stored chunk count |
| `--imatrix-arg` | None | Passes additional arguments to `llama-imatrix` |
| `--download-dir` | `build/standard-calibration` | Directory for dataset, tokenizer, and exported tokens |
| `--tools-build-dir` | `build/llama-token-tools` | Directory for building `llama-imatrix` |
| `STRATA_TOKEN_IMATRIX` | Environment gate | Applies the opt-in research patch when building llama.cpp |

Constraints enforced by the code:
- `context` and `chunks` must be positive.
- `chunks × context` cannot exceed the standard token count.
- The target model’s tokenizer preprocessor and EOS token must match the pinned Qwen3.8 contract.
- All token IDs must exist in the model’s tokenizer table.

**Section sources**
- [standard_imatrix.py:300-363](file://tools/standard_imatrix.py#L300-L363)
- [CALIBRATION.md:65-132](file://docs/CALIBRATION.md#L65-L132)

### Running Calibration on Custom Datasets
The standard script is designed around the pinned RESMP-DEV corpus. To run calibration on custom data, follow this operational approach:

1. **Prepare your dataset:**
   - Select representative text for the domain you intend to quantify.
   - Decide on a fixed sequence length and total token budget.
   - Avoid random shuffling if you want reproducible results.

2. **Produce a raw token stream:**
   - Tokenize with the same tokenizer identity used by the target model.
   - Validate that all token IDs belong to the target vocabulary.
   - Write a little-endian unsigned int32 stream.

3. **Optionally convert to `.npy`:**
   - Use `tools/calibration_npy.py` to create a deterministic matrix with a known shape.
   - Record source and output SHA-256 values.

4. **Run importance measurement:**
   - Build or locate `llama-imatrix`.
   - Use `--token-file` with your validated token stream.
   - Choose `--context` and `--chunks` so their product matches your stream length.
   - Disable perplexity unless you specifically need diagnostic output.

5. **Consume the artifact:**
   - Feed the resulting iMatrix GGUF to the quantization step.
   - Record the full command, model hash, and calibration input identity.

```mermaid
flowchart TD
    CustomCorpus["Custom raw text"] --> CustomTokenizer["Pinned target tokenizer"]
    CustomTokenizer --> ValidatedTokens["Validated token IDs"]
    ValidatedTokens --> Stream["Little-endian int32 stream"]
    Stream --> LlamaImatrix["llama-imatrix --token-file"]
    LlamaImatrix --> CustomIMatrix["Custom iMatrix artifact"]
```

**Diagram sources**
- [calibration_npy.py:1-120](file://tools/calibration_npy.py#L1-L120)
- [CALIBRATION.md:40-100](file://docs/CALIBRATION.md#L40-L100)

**Section sources**
- [calibration_npy.py:1-120](file://tools/calibration_npy.py#L1-L120)
- [CALIBRATION.md:40-100](file://docs/CALIBRATION.md#L40-L100)

### Interpreting Calibration Results
Interpretation should focus on reproducibility and downstream controls rather than assuming any single metric proves quality:

- **Reproducibility:** Confirm that the same raw token stream produces the same `.npy` or `.i32` bytes and the same iMatrix artifact.
- **Input coverage:** Verify that the token range and sequence length reflect the intended workload.
- **Checkpoint progress:** For long runs, inspect intermediate snapshots and the recorded `imatrix.chunk_count`.
- **Downstream verification:** A calibrated artifact must pass perplexity or output controls and same-day performance checks before being promoted.

The repository explicitly states that no quality conclusion follows merely from changing the calibration source. Calibration is a required but not sufficient condition for a valid quantization choice.

**Section sources**
- [CALIBRATION.md:100-132](file://docs/CALIBRATION.md#L100-L132)
- [architecture.md:27-40](file://docs/architecture.md#L27-L40)

### Relationship Between Calibration Quality and Final Model Performance
Calibration quality influences quantization accuracy because iMatrix guides which tensors receive higher-precision treatment. However, Strata treats calibration as one part of a broader acceptance process:

- Calibration source identities and exact-token handling are documented separately from model cards and benchmarks.
- Model cards require source identity, calibration/heal corpus identity, rights statements, and explicit non-claims.
- Evidence files record iMatrix identity, commands, and downstream artifact relationships.
- Runtime calibration traces in the engine measure expert routing confidence, showing how calibration-related statistics can appear at inference time as well.

```mermaid
graph LR
    CalibrationQuality["Calibration quality"] --> QuantizationAccuracy["Quantization accuracy"]
    QuantizationAccuracy --> DownstreamPerplexity["Perplexity / output controls"]
    DownstreamPerplexity --> SameDayPerformance["Same-day throughput/memory controls"]
    SameDayPerformance --> PromotionDecision["Promotion decision"]
```

[No sources needed since this diagram shows conceptual workflow, not actual code structure]

**Section sources**
- [MODEL_CARDS.md:35-106](file://docs/MODEL_CARDS.md#L35-L106)
- [iq2-imatrix-npu-experiment.json:31-58](file://evidence/iq2-imatrix-npu-experiment.json#L31-L58)
- [standard-calibration-token-imatrix.json:66-88](file://evidence/standard-calibration-token-imatrix.json#L66-L88)

## Dependency Analysis
The calibration pipeline has clear external dependencies and internal boundaries:

- **External dependencies:**
  - HuggingFace CLI (`hf`) for downloading the dataset and tokenizer.
  - CMake and the pinned llama.cpp source for building `llama-imatrix`.
  - Target GGUF metadata for vocabulary and tokenizer validation.
- **Internal boundaries:**
  - `standard_imatrix.py` owns data preparation, validation, and command construction.
  - `calibration_npy.py` owns deterministic `.npy` conversion and receipt writing.
  - `generate.cpp` contains unrelated runtime calibration tracing for expert routing.

```mermaid
graph TB
    HF["HuggingFace CLI"] --> Dataset["Pinned dataset"]
    HF --> TokenizerJSON["Pinned tokenizer.json"]
    Dataset --> StandardExporter["standard_imatrix.py"]
    TokenizerJSON --> StandardExporter
    StandardExporter --> ImatrixTool["llama-imatrix"]
    GGUF["Target GGUF"] --> StandardExporter
    GGUF --> ImatrixTool
    ImatrixTool --> IMatrixArtifact["iMatrix GGUF"]
```

**Diagram sources**
- [standard_imatrix.py:101-200](file://tools/standard_imatrix.py#L101-L200)
- [standard_imatrix.py:300-363](file://tools/standard_imatrix.py#L300-L363)

**Section sources**
- [standard_imatrix.py:101-200](file://tools/standard_imatrix.py#L101-L200)
- [standard_imatrix.py:300-363](file://tools/standard_imatrix.py#L300-L363)

## Performance Considerations
Calibration is computationally heavier than simple token export because it performs model passes over the token stream. Practical considerations include:

- **Long-running jobs:** Use `--resume` to recover from interruption via `imatrix.chunk_count`.
- **Intermediate checkpoints:** Snapshots every fifty chunks make long runs safer without altering arithmetic.
- **Context size:** Larger context increases memory use and compute per chunk.
- **Chunk count:** More chunks increase total work linearly; ensure `chunks × context` matches your token stream.
- **Hardware variance:** Calibration is sensitive to the underlying implementation of `llama-imatrix`; keep tool revisions and build flags consistent.

These points come from the documented default save frequencies, resume behavior, and the repository’s emphasis on measured, reproducible calibration.

**Section sources**
- [CALIBRATION.md:65-100](file://docs/CALIBRATION.md#L65-L100)
- [standard_imatrix.py:260-320](file://tools/standard_imatrix.py#L260-L320)

## Troubleshooting Guide

### Insufficient or Mismatched Data
**Symptoms:**
- Token count does not match expected shape.
- Token IDs are negative or out of vocabulary range.
- `chunks × context` exceeds the standard token count.

**Actions:**
- Verify the raw token stream length equals `sequences × sequence_length`.
- Ensure all token IDs are nonnegative and present in the target model’s tokenizer table.
- Reduce `chunks` or `context` so their product does not exceed the available token budget.

**Section sources**
- [calibration_npy.py:80-160](file://tools/calibration_npy.py#L80-L160)
- [standard_imatrix.py:260-320](file://tools/standard_imatrix.py#L260-L320)
- [standard_imatrix.py:201-260](file://tools/standard_imatrix.py#L201-L260)

### Numerical Instability or Invalid Input
**Symptoms:**
- Errors about unsupported `.npy` versions or wrong dtype.
- Errors indicating raw stream length is not a multiple of four.
- Round-trip shape or token mismatch.

**Actions:**
- Use `tools/calibration_npy.py` to write the `.npy` container directly rather than relying on third-party NumPy behavior.
- Confirm the stream is little-endian unsigned int32.
- Re-run the round-trip validation inside the tool to detect truncation or byte-order issues.

**Section sources**
- [calibration_npy.py:1-120](file://tools/calibration_npy.py#L1-L120)

### Missing or Incompatible llama-imatrix
**Symptoms:**
- Error stating `llama-imatrix` lacks `--token-file`.
- Build failure when constructing `llama-imatrix`.

**Actions:**
- Set `STRATA_TOKEN_IMATRIX=1` when building llama.cpp to apply the opt-in research patch.
- Use `--build-tools` to configure and build `llama-imatrix`.
- Verify the executable exists under the configured tools directory.
- Pass `--print-command` first to inspect the generated command before executing it.

**Section sources**
- [standard_imatrix.py:300-363](file://tools/standard_imatrix.py#L300-L363)
- [CALIBRATION.md:40-80](file://docs/CALIBRATION.md#L40-L80)

### Vocabulary or Tokenizer Contract Mismatch
**Symptoms:**
- Error that the model vocabulary does not contain a standard token ID.
- Error that tokenizer preprocessor or EOS token differs from the pinned Qwen3.8 contract.
- Error that tokenizer merges differ.

**Actions:**
- Confirm the target GGUF uses `tokenizer.ggml.pre=qwen35` and EOS `248046`.
- Use the pinned tokenizer JSON referenced by the standard preparation receipt.
- Do not mix arbitrary tokenizer revisions with the standard token stream.

**Section sources**
- [standard_imatrix.py:201-260](file://tools/standard_imatrix.py#L201-L260)
- [CALIBRATION.md:45-65](file://docs/CALIBRATION.md#L45-L65)

### Quality Degradation After Calibration
**Symptoms:**
- Perplexity or output quality worse than expected.
- Throughput or memory characteristics do not match controls.

**Actions:**
- Compare against the baseline calibration source rather than assuming absolute quality.
- Record the full calibration command, model hash, and input manifest.
- Run the same-day performance controls required by model card promotion.
- Remember that calibration alone does not prove quality; downstream verification is mandatory.

**Section sources**
- [CALIBRATION.md:100-132](file://docs/CALIBRATION.md#L100-L132)
- [MODEL_CARDS.md:35-106](file://docs/MODEL_CARDS.md#L35-L106)

## Conclusion
Strata’s calibration pipeline prioritizes deterministic, verifiable inputs over convenience. The standard path pins a dataset view, tokenizer identity, and token stream, then delegates importance computation to `llama-imatrix`. Calibration artifacts are meaningful only when combined with downstream quantization controls, perplexity or output verification, and same-day performance checks. For custom datasets, the same principles apply: pin the tokenizer, validate token IDs, preserve token boundaries, and record all inputs and outputs so calibration remains auditable and reproducible.

## Appendices

### Key File Roles Summary
| File | Role |
|---|---|
| `docs/CALIBRATION.md` | Explains distinction between public iMatrix and RESMP-DEV standard; documents exact-token path and reproducibility gates |
| `tools/standard_imatrix.py` | Pins dataset and tokenizer, exports token stream, validates model vocabulary, constructs and runs `llama-imatrix` |
| `tools/calibration_npy.py` | Converts raw token streams to deterministic `.npy` matrices with SHA-256 receipts |
| `src/program/generate.cpp` | Emits runtime pipeline calibration traces for expert routing confidence |
| `docs/MODEL_CARDS.md` | Requires calibration/source identity, rights, and non-claims in model documentation |
| `evidence/iq2-imatrix-npu-experiment.json` | Records iMatrix identity and dependency chain |
| `evidence/standard-calibration-token-imatrix.json` | Records standard calibration reproduction steps and command evidence |

**Section sources**
- [CALIBRATION.md:1-132](file://docs/CALIBRATION.md#L1-L132)
- [standard_imatrix.py:1-363](file://tools/standard_imatrix.py#L1-L363)
- [calibration_npy.py:1-226](file://tools/calibration_npy.py#L1-L226)
- [MODEL_CARDS.md:35-106](file://docs/MODEL_CARDS.md#L35-L106)
- [iq2-imatrix-npu-experiment.json:31-58](file://evidence/iq2-imatrix-npu-experiment.json#L31-L58)
- [standard-calibration-token-imatrix.json:66-88](file://evidence/standard-calibration-token-imatrix.json#L66-L88)