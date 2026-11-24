# Tools and Utilities

<cite>
**Referenced Files in This Document**   
- [tools/calibrate.py](file://tools/calibrate.py)
- [docs/CALIBRATION.md](file://docs/CALIBRATION.md)
- [tools/standard_imatrix.py](file://tools/standard_imatrix.py)
- [tools/strata_inspect.py](file://tools/strata_inspect.py)
- [scripts/check_setup.py](file://scripts/check_setup.py)
- [tools/make_profile.py](file://tools/make_profile.py)
- [tools/serve_load.py](file://tools/serve_load.py)
- [bench/bench_vs_llama.py](file://bench/bench_vs_llama.py)
- [tools/strata_pack.py](file://tools/strata_pack.py)
- [tools/iq_pack.py](file://tools/iq_pack.py)
- [scripts/b550_acceptance.py](file://scripts/b550_acceptance.py)
- [tools/test_strata_inspect.py](file://tools/test_strata_inspect.py)
- [tools/test_standard_imatrix.py](file://tools/test_standard_imatrix.py)
- [tools/test_calibrate.py](file://tools/test_calibrate.py)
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
This document describes Strata’s development and maintenance tooling with a focus on calibration, model packing, diagnostics, profiling, benchmarking, and acceptance testing. It explains how to generate iMatrix tokens for importance-weighted quantization, pack models into optimized artifacts, inspect GGUF models, validate the environment, profile expert cache usage, measure throughput and latency, and run quality-controlled acceptance tests.

The tools are Python scripts under `tools/` and `scripts/`, with benchmarks under `bench/`. Several tools depend on external binaries such as llama.cpp’s tokenizer utilities or Hugging Face’s CLI; their documentation references these dependencies where relevant.

## Project Structure
The relevant tooling is organized by purpose:

- Calibration and token preparation: `tools/calibrate.py`, `tools/standard_imatrix.py`, `docs/CALIBRATION.md`
- Diagnostics and inspection: `tools/strata_inspect.py`, `scripts/check_setup.py`
- Profiling: `tools/make_profile.py`
- Benchmarking and load generation: `tools/serve_load.py`, `bench/bench_vs_llama.py`
- Model packing and format conversion: `tools/strata_pack.py`, `tools/iq_pack.py`
- Acceptance testing and quality assurance: `scripts/b550_acceptance.py`, plus unit tests under `tools/test_*.py`

```mermaid
graph TB
    Cal["Calibration"] --> Tokens["iMatrix tokens"]
    Tokens --> Quantize["Model quantization"]
    Inspect["Model inspection"] --> Fingerprints["Fingerprint matching"]
    Pack["Pack builders"] --> Artifacts["Optimized artifacts"]
    Profile["Expert profile builder"] --> Cache["VRAM expert cache"]
    LoadGen["Load generator"] --> Server["OpenAI-compatible server"]
    Bench["Head-to-head benchmark"] --> Metrics["Throughput, latency, memory"]
    Accept["Acceptance harness"] --> Evidence["Receipts and traces"]
    SetupCheck["Setup validation"] --> Tests["Deterministic setup tests"]
```

**Diagram sources**
- [tools/calibrate.py:1-60](file://tools/calibrate.py#L1-L60)
- [tools/standard_imatrix.py:1-60](file://tools/standard_imatrix.py#L1-L60)
- [tools/strata_inspect.py:1-60](file://tools/strata_inspect.py#L1-L60)
- [tools/make_profile.py:1-40](file://tools/make_profile.py#L1-L40)
- [tools/serve_load.py:1-40](file://tools/serve_load.py#L1-L40)
- [bench/bench_vs_llama.py:1-40](file://bench/bench_vs_llama.py#L1-L40)
- [tools/strata_pack.py:1-40](file://tools/strata_pack.py#L1-L40)
- [tools/iq_pack.py:1-60](file://tools/iq_pack.py#L1-L60)
- [scripts/b550_acceptance.py:1-60](file://scripts/b550_acceptance.py#L1-L60)
- [scripts/check_setup.py:1-30](file://scripts/check_setup.py#L1-L30)

**Section sources**
- [tools/calibrate.py:1-60](file://tools/calibrate.py#L1-L60)
- [tools/standard_imatrix.py:1-60](file://tools/standard_imatrix.py#L1-L60)
- [tools/strata_inspect.py:1-60](file://tools/strata_inspect.py#L1-L60)
- [tools/make_profile.py:1-40](file://tools/make_profile.py#L1-L40)
- [tools/serve_load.py:1-40](file://tools/serve_load.py#L1-L40)
- [bench/bench_vs_llama.py:1-40](file://bench/bench_vs_llama.py#L1-L40)
- [tools/strata_pack.py:1-40](file://tools/strata_pack.py#L1-L40)
- [tools/iq_pack.py:1-60](file://tools/iq_pack.py#L1-L60)
- [scripts/b550_acceptance.py:1-60](file://scripts/b550_acceptance.py#L1-L60)
- [scripts/check_setup.py:1-30](file://scripts/check_setup.py#L1-L30)

## Core Components
- **Calibration pipeline**: Measures hardware-dependent engine parameters and prepares a pinned standard calibration corpus for deterministic iMatrix generation.
- **Model packing utilities**: Build and verify Strata’s packed artifact formats and convert GGUF tensors into engine-native forms.
- **Diagnostics**: Inspect GGUF headers, match known variants, and validate the development environment.
- **Profiling**: Generate ranked expert-cache profiles from routing traces.
- **Benchmarking**: Measure throughput, latency, and resource utilization against other engines.
- **Acceptance testing**: Run bounded, receipt-driven acceptance tests and collect evidence.

**Section sources**
- [tools/calibrate.py:1-120](file://tools/calibrate.py#L1-L120)
- [docs/CALIBRATION.md:1-80](file://docs/CALIBRATION.md#L1-L80)
- [tools/strata_pack.py:1-80](file://tools/strata_pack.py#L1-L80)
- [tools/iq_pack.py:1-120](file://tools/iq_pack.py#L1-L120)
- [tools/strata_inspect.py:1-60](file://tools/strata_inspect.py#L1-L60)
- [scripts/check_setup.py:1-52](file://scripts/check_setup.py#L1-L52)
- [tools/make_profile.py:1-40](file://tools/make_profile.py#L1-L40)
- [tools/serve_load.py:1-60](file://tools/serve_load.py#L1-L60)
- [bench/bench_vs_llama.py:1-60](file://bench/bench_vs_llama.py#L1-L60)
- [scripts/b550_acceptance.py:1-80](file://scripts/b550_acceptance.py#L1-L80)

## Architecture Overview
Strata’s toolchain can be viewed as a sequence of stages:

1. **Calibration input preparation**: Standardized token corpus and tokenizer are downloaded, verified, and exported into an exact i32 stream.
2. **Importance matrix generation**: A patched llama.cpp iMatrix tool runs over the exact token stream to produce an importance matrix.
3. **Quantization and packing**: The model is quantized and packed into optimized Strata artifacts, with bit-exact verification.
4. **Deployment diagnostics**: Inspectors check whether a GGUF variant is supported and compatible.
5. **Profiling**: Expert routing traces build a VRAM-friendly expert profile.
6. **Benchmarking**: Throughput, latency, and memory are measured across configurations.
7. **Acceptance testing**: Bounded tests collect receipts and evidence for deployment gates.

```mermaid
sequenceDiagram
    participant User as "User"
    participant StdImatrix as "standard_imatrix.py"
    participant Llama as "llama-imatrix"
    participant Quantizer as "Quantizer"
    participant Packer as "strata_pack / iq_pack"
    participant Inspector as "strata_inspect"
    participant Profiler as "make_profile"
    participant Loader as "serve_load / bench_vs_llama"
    participant Accept as "b550_acceptance"

    User->>StdImatrix: Prepare standard tokens
    StdImatrix-->>User: Verified i32 token file
    User->>Llama: Run importance matrix with token file
    Llama-->>User: Importance matrix
    User->>Quantizer: Quantize model
    Quantizer-->>User: Quantized GGUF
    User->>Packer: Build and verify pack
    Packer-->>User: Optimized artifact
    User->>Inspector: Analyze GGUF variant
    Inspector-->>User: Support verdict
    User->>Profiler: Build expert profile from trace
    Profiler-->>User: Ranked expert profile
    User->>Loader: Measure throughput and latency
    Loader-->>User: Metrics
    User->>Accept: Run acceptance harness
    Accept-->>User: Receipt and evidence
```

**Diagram sources**
- [tools/standard_imatrix.py:60-180](file://tools/standard_imatrix.py#L60-L180)
- [docs/CALIBRATION.md:60-132](file://docs/CALIBRATION.md#L60-L132)
- [tools/strata_pack.py:200-452](file://tools/strata_pack.py#L200-L452)
- [tools/iq_pack.py:201-493](file://tools/iq_pack.py#L201-L493)
- [tools/strata_inspect.py:60-176](file://tools/strata_inspect.py#L60-L176)
- [tools/make_profile.py:40-126](file://tools/make_profile.py#L40-L126)
- [tools/serve_load.py:60-160](file://tools/serve_load.py#L60-L160)
- [bench/bench_vs_llama.py:40-200](file://bench/bench_vs_llama.py#L40-L200)
- [scripts/b550_acceptance.py:60-200](file://scripts/b550_acceptance.py#L60-L200)

## Detailed Component Analysis

### Calibration Pipeline for iMatrix Tokens and Model Quantization

#### Purpose
- Tune hardware-dependent engine settings for decode performance.
- Produce a pinned, reproducible calibration token stream.
- Generate an importance matrix using an exact-token path.

#### Key responsibilities
- **Hardware tuning**: Sweep PCIe fraction, draft confidence threshold, CPU worker count, and adaptive expert tier settings.
- **Standard corpus handling**: Download pinned dataset and tokenizer, verify checksums, export int32 tokens, and validate target vocabulary.
- **Exact token path**: Ensure llama.cpp receives the exact token stream rather than re-tokenizing text.

```mermaid
flowchart TD
    Start(["Start calibration"]) --> Tune["Measure hardware-dependent settings"]
    Tune --> SelectBest["Select best setting if gain exceeds threshold"]
    SelectBest --> PrepareTokens["Prepare standard tokens"]
    PrepareTokens --> VerifyChecksums["Verify dataset, receipt, tokenizer SHA-256"]
    VerifyChecksums --> ExportTokens["Export little-endian int32 token stream"]
    ExportTokens --> ValidateVocab["Validate max token ID against GGUF vocabulary"]
    ValidateVocab --> BuildCommand["Build llama-imatrix command with --token-file"]
    BuildCommand --> RunImatrix["Run importance matrix generation"]
    RunImatrix --> Checkpoint["Optionally resume from checkpoint"]
    Checkpoint --> End(["End calibration"])
```

**Diagram sources**
- [tools/calibrate.py:60-200](file://tools/calibrate.py#L60-L200)
- [tools/standard_imatrix.py:60-180](file://tools/standard_imatrix.py#L60-L180)
- [docs/CALIBRATION.md:60-132](file://docs/CALIBRATION.md#L60-L132)

#### Usage examples
- Tune engine settings for a configuration:
  - `python tools/calibrate.py strata-q2_0.json`
- Prepare and run the standard calibration corpus:
  - `python tools/standard_imatrix.py --build-tools --model /path/to/model.gguf --output /path/to/standard.imatrix.gguf --print-command`
- Resume an interrupted iMatrix run:
  - `python tools/standard_imatrix.py --model model.gguf --output standard.imatrix.gguf --imatrix build/llama-token-tools/bin/llama-imatrix --resume`

#### Output interpretation
- Calibration output includes selected flags such as PCIe fraction, minimum draft probability, pool workers, and adaptive tier settings when they improve median decode speed above the noise threshold.
- Standard iMatrix output includes a pinned token export and a GGUF importance matrix with metadata keys like chunk count for resumption.

**Section sources**
- [tools/calibrate.py:1-200](file://tools/calibrate.py#L1-L200)
- [tools/standard_imatrix.py:1-180](file://tools/standard_imatrix.py#L1-L180)
- [docs/CALIBRATION.md:1-132](file://docs/CALIBRATION.md#L1-L132)
- [tools/test_calibrate.py:1-200](file://tools/test_calibrate.py#L1-L200)
- [tools/test_standard_imatrix.py:1-111](file://tools/test_standard_imatrix.py#L1-L111)

### Model Packing Utilities and Format Conversion

#### Purpose
- Build optimized Strata artifacts from GGUF shards.
- Convert float tensors to the exact forms the engine reads.
- Verify bit-exactness between source weights and packed outputs.

#### Two main packers
- **Strata pack (`tools/strata_pack.py`)**: Implements the canonical pack specification, builds `experts.bin`, `dense.bin`, `embd.bin`, and `manifest.json`, and verifies every tensor through canonical decoding.
- **Native experts pack (`tools/iq_pack.py`)**: Plans native packs for Q2_0, IQ2_XS, IQ3_XXS, sharing dense tensors with a base pack when possible and recording conversions.

```mermaid
classDiagram
    class StrataPack {
        +build(gguf, out_dir, n_layers, skip_hash, force)
        +verify(gguf, out_dir, limit, expert_every)
        +info(out_dir)
        -open_shard(path)
        -tensor_entry(name, meta, tname, raw, seg_offset)
        -decode_entry(head, ent)
    }

    class IqPack {
        +index_standalone(src, out, model, compat_bf16)
        +index_from_base(a, src, base, out, g, T, mm)
        +expert_layout(model, src)
        +experts_source(model, text, total)
    }

    class GGUFFile {
        +metadata
        +tensors
        +data_start
    }

    StrataPack --> GGUFFile : "reads"
    IqPack --> GGUFFile : "reads"
```

**Diagram sources**
- [tools/strata_pack.py:200-452](file://tools/strata_pack.py#L200-L452)
- [tools/iq_pack.py:201-493](file://tools/iq_pack.py#L201-L493)

#### Usage examples
- Build a Strata pack:
  - `python tools/strata_pack.py build --gguf model-00001-of-00002.gguf --out pack/q2_0`
- Verify a Strata pack:
  - `python tools/strata_pack.py verify --gguf model-00001-of-00002.gguf --out pack/q2_0`
- Show pack information:
  - `python tools/strata_pack.py info --out pack/q2_0`
- Plan a native experts pack:
  - `python tools/iq_pack.py --gguf model-00001-of-00002.gguf --out pack/iq3_xxs`
- Share dense tensors with a base pack:
  - `python tools/iq_pack.py --gguf model-00001-of-00002.gguf --base pack/full --out pack/iq_variant`

#### Output interpretation
- `build`: Reports tensor counts, data offsets, expert arena size, shard hashes, and manifest contents.
- `verify`: Compares decoded pack values with source dequantized values, reports mismatches, and optionally samples experts.
- `info`: Lists pack version, layers, file sizes, tensor forms, and expert blob details.
- Native pack index: Reports served-native tensors, converted tensors, alignment, and extra binary size.

**Section sources**
- [tools/strata_pack.py:1-452](file://tools/strata_pack.py#L1-L452)
- [tools/iq_pack.py:1-493](file://tools/iq_pack.py#L1-L493)

### Diagnostic Tools

#### Model inspection: `tools/strata_inspect.py`
- Reads only GGUF headers via HTTP range requests.
- Summarizes architecture, tensor roles, bits per weight, and routed-expert quantizations.
- Matches fingerprints against known setup-installed variants and returns a verdict: known, layout, untested, or no.

```mermaid
flowchart TD
    Input["GGUF source"] --> ReadHeaders["Read headers with quantscope"]
    ReadHeaders --> Fingerprint["Compute fingerprint"]
    Fingerprint --> Match["Match against fingerprints"]
    Match --> Verdict{"Known?"}
    Verdict -->|Yes| Known["Return known variant"]
    Verdict -->|No| Layout{"Same expert layout?"}
    Layout -->|Yes| LayoutVerdict["Return layout match"]
    Layout -->|No| Unchecked{"New roles or unsupported expert types?"}
    Unchecked --> Unknown["Return untested or no"]
```

**Diagram sources**
- [tools/strata_inspect.py:60-176](file://tools/strata_inspect.py#L60-L176)

#### Environment validation: `scripts/check_setup.py`
- Runs a focused set of deterministic setup regression tests.
- Executes each test module via unittest discovery and aggregates pass/fail results.

```mermaid
flowchart TD
    Start(["check_setup.py"]) --> Modules["Selected setup modules"]
    Modules --> Discover["unittest discover in tools"]
    Discover --> Results["Collect exit codes"]
    Results --> Report["Print PASS/FAIL per module"]
    Report --> Exit["Exit 0 if all pass, else 1"]
```

**Diagram sources**
- [scripts/check_setup.py:1-52](file://scripts/check_setup.py#L1-L52)

#### Usage examples
- Inspect a local GGUF folder or URL:
  - `python tools/strata_inspect.py D:/models/my-copy-00001-of-00002.gguf`
  - `python tools/strata_inspect.py https://example.com/x-00001-of-00002.gguf`
- List known variants for a repository:
  - `python tools/strata_inspect.py ms:ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`
- Regenerate the fingerprints table:
  - `python tools/strata_inspect.py --fingerprints data/gguf_fingerprints.json`
- Run the setup validation gate:
  - `python scripts/check_setup.py`

**Section sources**
- [tools/strata_inspect.py:1-176](file://tools/strata_inspect.py#L1-L176)
- [tools/test_strata_inspect.py:1-63](file://tools/test_strata_inspect.py#L1-L63)
- [scripts/check_setup.py:1-52](file://scripts/check_setup.py#L1-L52)

### Profiling Utilities

#### Purpose
- Build an expert-cache ranking file that determines which (layer, expert) pairs start resident in VRAM.
- Combine a base profile with observed routing traces to prioritize frequently used experts.

#### Behavior
- Default mode appends trace-ranked pairs after the base ranking.
- `--reorder` ranks traces first, letting workload traces decide the top while still filling missing pairs.
- `--no-base` drops the shipped base entirely.

```mermaid
flowchart TD
    Start(["make_profile.py"]) --> ReadTraces["Read routing traces"]
    ReadTraces --> CountFreq["Count (layer, expert) frequency"]
    CountFreq --> Base["Read base profile"]
    Base --> Rank["Rank pairs"]
    Rank --> Options{"Mode?"}
    Options -->|Default| Append["Base then traces then fill"]
    Options -->|Reorder| TracesFirst["Traces first, base then fill"]
    Options -->|No base| TraceOnly["Trace-only then fill"]
    Append --> WriteProfile["Write STRP profile"]
    TracesFirst --> WriteProfile
    TraceOnly --> WriteProfile
```

**Diagram sources**
- [tools/make_profile.py:40-126](file://tools/make_profile.py#L40-L126)

#### Usage examples
- Build a profile from routing traces:
  - `python tools/make_profile.py trace.bin --base data/expert-profile.bin --out data/expert-profile.bin`
- Let traces decide the top ranking:
  - `python tools/make_profile.py trace.bin --reorder --out data/expert-profile.bin`
- Drop the base ranking:
  - `python tools/make_profile.py trace.bin --no-base --out data/expert-profile.bin`

**Section sources**
- [tools/make_profile.py:1-126](file://tools/make_profile.py#L1-L126)

### Benchmarking Tools

#### Load generator: `tools/serve_load.py`
- Sends concurrent streamed chat requests to an OpenAI-compatible server.
- Reports total tokens per second, per-request tokens per second, time to first token percentiles, request latency percentiles, and errors.
- Supports saving and comparing answers for reproducibility.

```mermaid
sequenceDiagram
    participant Runner as "serve_load.py"
    participant Threads as "Client threads"
    participant Server as "Server /v1/chat/completions"
    Runner->>Threads: Start N clients
    Threads->>Server: Stream chat request
    Server-->>Threads: SSE chunks
    Threads-->>Runner: First token, token count, wall time
    Runner->>Runner: Compute p50/p95 metrics
    Runner-->>Runner: Save or compare responses
    Runner-->>Runner: Print summary table
```

**Diagram sources**
- [tools/serve_load.py:60-160](file://tools/serve_load.py#L60-L160)

#### Head-to-head benchmark: `bench/bench_vs_llama.py`
- Drives both Strata and llama.cpp servers through their OpenAI-compatible HTTP endpoints.
- Uses the same prompt, sampler settings, and GGUF.
- Collects server-side timings, peak VRAM, process RSS, and system memory delta.

```mermaid
flowchart TD
    Prompts["Build prompts"] --> RunConfigs["Run configs interleaved"]
    RunConfigs --> Warmup["Warm-up request"]
    Warmup --> Cells["Run measurement cells"]
    Cells --> Metrics["Collect prompt_tps, pred_tps, TTFT, VRAM, RAM"]
    Metrics --> Summary["Median over rounds"]
```

**Diagram sources**
- [bench/bench_vs_llama.py:40-200](file://bench/bench_vs_llama.py#L40-L200)

#### Usage examples
- Load generator:
  - `python3 tools/serve_load.py http://127.0.0.1:8080 --clients 1,2,4,8 --rounds 3 --max-tokens 256`
- Compare two runs byte-for-byte:
  - `python3 tools/serve_load.py http://127.0.0.1:8080 --save DIR_A`
  - `python3 tools/serve_load.py http://127.0.0.1:8080 --compare DIR_A`
- Head-to-head benchmark:
  - `python bench_vs_llama.py prompts --out DIR --tokenizer DIR --corpus FILE...`
  - `python bench_vs_llama.py run --machine CFG.json --out DIR --rounds N`

**Section sources**
- [tools/serve_load.py:1-160](file://tools/serve_load.py#L1-L160)
- [bench/bench_vs_llama.py:1-200](file://bench/bench_vs_llama.py#L1-L200)

### Acceptance Testing and Quality Assurance

#### Purpose
- Run bounded, receipt-driven acceptance tests for specific hardware and disaggregated KV scenarios.
- Capture commands, exit codes, elapsed time, stdout/stderr, and structured evidence.
- Enforce required flags and controlled seeds to ensure comparability.

```mermaid
flowchart TD
    Start(["Harness starts"]) --> LocalRemote["Execute local or remote steps"]
    LocalRemote --> Result["Record Result object"]
    Result --> Timeout{"Timeout or error?"}
    Timeout -->|Yes| ErrorResult["Create error result"]
    Timeout -->|No| Success["Use subprocess result"]
    ErrorResult --> Steps["Append step"]
    Success --> Steps
    Steps --> Receipt["Write receipt.json"]
    Receipt --> Evidence["Produce evidence dict"]
```

**Diagram sources**
- [scripts/b550_acceptance.py:60-200](file://scripts/b550_acceptance.py#L60-L200)

#### Usage examples
- Run the acceptance harness:
  - `python scripts/b550_acceptance.py`
- Inspect generated evidence:
  - Read `build/reports/b550-acceptance/receipt.json`

**Section sources**
- [scripts/b550_acceptance.py:1-200](file://scripts/b550_acceptance.py#L1-L200)

## Dependency Analysis
Key internal dependencies among tools:

- `tools/calibrate.py` imports the serving engine to construct arguments and measure decode speed.
- `tools/standard_imatrix.py` uses the Hugging Face CLI and a GGUF reader to validate vocabularies and export tokens.
- `tools/strata_pack.py` depends on GGUF reading, canonical mapping tables, and layer packing helpers.
- `tools/iq_pack.py` depends on GGUF reading, optional gguf-py quantization routines, and NumPy.
- `tools/strata_inspect.py` depends on `quantscope` for header reading and variant resolution.
- `tools/make_profile.py` reads binary routing traces and writes a compact profile blob.
- `tools/serve_load.py` is self-contained and uses only the standard library.
- `bench/bench_vs_llama.py` depends on `psutil` and `nvidia-smi` for resource monitoring.
- `scripts/check_setup.py` orchestrates unittest discovery for selected setup modules.
- `scripts/b550_acceptance.py` executes local and remote commands and produces receipts.

```mermaid
graph LR
    Calibrate["calibrate.py"] --> ServeEngine["serve.server"]
    StandardImatrix["standard_imatrix.py"] --> GGUFReader["gguf_reader"]
    StandardImatrix --> HFCLI["huggingface CLI"]
    StrataPack["strata_pack.py"] --> GGUFReader
    StrataPack --> Canonical["canonical_xcheck"]
    StrataPack --> PackLayer["pack_layer"]
    IqPack["iq_pack.py"] --> GGUFReader
    IqPack --> GgufPy["gguf-py (optional)"]
    StrataInspect["strata_inspect.py"] --> Quantscope["quantscope"]
    MakeProfile["make_profile.py"] --> BinaryIO["binary profile"]
    ServeLoad["serve_load.py"] --> Stdlib["stdlib"]
    BenchVsLlama["bench_vs_llama.py"] --> Psutil["psutil"]
    BenchVsLlama --> NvidiaSmi["nvidia-smi"]
    CheckSetup["check_setup.py"] --> Unittest["unittest"]
    B550Accept["b550_acceptance.py"] --> Subprocess["subprocess"]
```

**Diagram sources**
- [tools/calibrate.py:1-120](file://tools/calibrate.py#L1-L120)
- [tools/standard_imatrix.py:1-120](file://tools/standard_imatrix.py#L1-L120)
- [tools/strata_pack.py:1-120](file://tools/strata_pack.py#L1-L120)
- [tools/iq_pack.py:1-120](file://tools/iq_pack.py#L1-L120)
- [tools/strata_inspect.py:1-80](file://tools/strata_inspect.py#L1-L80)
- [tools/make_profile.py:1-60](file://tools/make_profile.py#L1-L60)
- [tools/serve_load.py:1-60](file://tools/serve_load.py#L1-L60)
- [bench/bench_vs_llama.py:1-80](file://bench/bench_vs_llama.py#L1-L80)
- [scripts/check_setup.py:1-52](file://scripts/check_setup.py#L1-L52)
- [scripts/b550_acceptance.py:1-120](file://scripts/b550_acceptance.py#L1-L120)

**Section sources**
- [tools/calibrate.py:1-120](file://tools/calibrate.py#L1-L120)
- [tools/standard_imatrix.py:1-120](file://tools/standard_imatrix.py#L1-L120)
- [tools/strata_pack.py:1-120](file://tools/strata_pack.py#L1-L120)
- [tools/iq_pack.py:1-120](file://tools/iq_pack.py#L1-L120)
- [tools/strata_inspect.py:1-80](file://tools/strata_inspect.py#L1-L80)
- [tools/make_profile.py:1-60](file://tools/make_profile.py#L1-L60)
- [tools/serve_load.py:1-60](file://tools/serve_load.py#L1-L60)
- [bench/bench_vs_llama.py:1-80](file://bench/bench_vs_llama.py#L1-L80)
- [scripts/check_setup.py:1-52](file://scripts/check_setup.py#L1-L52)
- [scripts/b550_acceptance.py:1-120](file://scripts/b550_acceptance.py#L1-L120)

## Performance Considerations
- Calibration sweeps multiple rounds and reverses value order to reduce drift bias; only gains exceeding a small threshold are kept.
- Packing relies on canonical mappings and bit-exact verification; FP16 scales are used only when the round-trip is exact.
- Expert profile construction prefers base rankings unless explicitly reordered; the ranking is consumed by the layer-split cost model.
- Load generation measures streaming token counts and time-to-first-token across concurrent clients.
- Head-to-head benchmarking alternates config order across rounds and tracks peak VRAM and RSS.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide

### Calibration failures
- If engine startup fails during calibration, the tool records failed starts and may keep earlier measurements.
- Check logs for engine-specific errors and ensure GPU memory is sufficient for the evaluated settings.

**Section sources**
- [tools/calibrate.py:120-200](file://tools/calibrate.py#L120-L200)
- [tools/test_calibrate.py:120-200](file://tools/test_calibrate.py#L120-L200)

### Standard iMatrix issues
- Missing or invalid Hugging Face downloads raise runtime errors.
- Token IDs outside the target vocabulary cause validation failure.
- Resuming requires a valid checkpoint with recorded chunk count.

**Section sources**
- [tools/standard_imatrix.py:60-180](file://tools/standard_imatrix.py#L60-L180)
- [tools/test_standard_imatrix.py:1-111](file://tools/test_standard_imatrix.py#L1-L111)

### Packing verification errors
- Mismatched shapes or values indicate an invalid pack or mismatched source shard.
- Expert arena checks sample experts per layer; use `--expert-every` to tune sampling granularity.
- Reuse of a base pack requires identical float tensors; otherwise reuse is refused.

**Section sources**
- [tools/strata_pack.py:200-452](file://tools/strata_pack.py#L200-L452)
- [tools/iq_pack.py:201-493](file://tools/iq_pack.py#L201-L493)

### Model inspection verdicts
- “no”: unsupported architecture or expert quantization.
- “layout”: same expert layout but not a known setup file.
- “untested”: new tensor roles or naming differences.

**Section sources**
- [tools/strata_inspect.py:60-176](file://tools/strata_inspect.py#L60-L176)
- [tools/test_strata_inspect.py:1-63](file://tools/test_strata_inspect.py#L1-L63)

### Acceptance test timeouts
- Remote commands have a configurable timeout; timeouts produce a distinct error result.
- Required serve flags must be present; otherwise the harness refuses paths that bypass the intended hooks.

**Section sources**
- [scripts/b550_acceptance.py:60-200](file://scripts/b550_acceptance.py#L60-L200)

## Conclusion
Strata’s tooling spans the full lifecycle from calibration inputs and importance matrices to packed artifacts, diagnostics, profiling, benchmarking, and acceptance evidence. Each tool emphasizes reproducibility: pinned versions, checksums, exact-token streams, bit-exact verification, and structured receipts. Users should follow the provided examples, interpret outputs carefully, and rely on the included tests as behavioral contracts for maintenance and evolution.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Quick reference: common commands

- Calibration and iMatrix
  - `python tools/calibrate.py strata-q2_0.json`
  - `python tools/standard_imatrix.py --build-tools --model MODEL.gguf --output OUT.gguf --print-command`
  - `python tools/standard_imatrix.py --model MODEL.gguf --output OUT.gguf --imatrix PATH/llama-imatrix --resume`

- Diagnostics
  - `python tools/strata_inspect.py SOURCE VARIANT`
  - `python tools/strata_inspect.py --fingerprints data/gguf_fingerprints.json`
  - `python scripts/check_setup.py`

- Profiling
  - `python tools/make_profile.py TRACE --reorder --out data/expert-profile.bin`

- Packing
  - `python tools/strata_pack.py build --gguf SHARD.gguf --out PACK`
  - `python tools/strata_pack.py verify --gguf SHARD.gguf --out PACK`
  - `python tools/strata_pack.py info --out PACK`
  - `python tools/iq_pack.py --gguf SHARD.gguf --out PACK`
  - `python tools/iq_pack.py --gguf SHARD.gguf --base BASE_PACK --out NEW_PACK`

- Benchmarking
  - `python3 tools/serve_load.py SERVER_URL --clients 1,2,4,8 --rounds 3 --max-tokens 256`
  - `python bench_vs_llama.py prompts --out OUT --tokenizer TOKDIR --corpus CORPUS`
  - `python bench_vs_llama.py run --machine CFG.json --out OUT --rounds N`

- Acceptance
  - `python scripts/b550_acceptance.py`

[No sources needed since this section lists commands without analyzing specific files]