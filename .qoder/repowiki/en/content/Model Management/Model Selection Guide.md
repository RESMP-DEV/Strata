# Model Selection Guide

<cite>
**Referenced Files in This Document**   
- [README.md](file://README.md)
- [docs/MODELS.md](file://docs/MODELS.md)
- [docs/DETAILS.md](file://docs/DETAILS.md)
- [docs/MULTI_GPU.md](file://docs/MULTI_GPU.md)
- [docs/BATCHING.md](file://docs/BATCHING.md)
- [docs/VRAM_ELASTIC.md](file://docs/VRAM_ELASTIC.md)
- [data/deepseek_v41_manifest.json](file://data/deepseek_v41_manifest.json)
- [evidence/deepseek-v41-flash-engine-landscape.json](file://evidence/deepseek-v41-flash-engine-landscape.json)
- [evidence/deepseek-v41-b550-bringup.json](file://evidence/deepseek-v41-b550-bringup.json)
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
This guide helps Strata users choose the right model family and configuration for their hardware, latency and throughput goals, and workloads such as coding, reasoning, or general chat. It covers:

- The Qwen3.8-Flash-Next sizes currently exposed by Strata’s installer.
- DeepSeek V4.1 model-family metadata and compatibility evidence present in this repository.
- Hardware requirements, memory layout, expert routing, multi-GPU distribution, and VRAM elasticity.
- Practical decision matrices, scaling guidance, and upgrade strategies between model generations.

The goal is to make selection decisions transparent: which model fits your RAM and VRAM, how fast it responds, when batching or multi-GPU helps, and what trade-offs exist between quality, speed, and resource usage.

## Project Structure
Strata exposes one primary user-facing model family through its installer—Qwen3.8-Flash-Next—in several compressed sizes and a few specialized versions. DeepSeek V4.1 support is represented in manifest and evidence files rather than as an installed size in the same installer menu.

```mermaid
graph TB
    User["User"] --> Installer["Model Installer<br/>and Launcher"]
    Installer --> Docs["Documentation<br/>MODELS / DETAILS / MULTI_GPU / BATCHING"]
    Installer --> Engine["Inference Engine"]
    Engine --> GPU["GPU(s)<br/>Expert cache + dense weights"]
    Engine --> RAM["Host RAM<br/>Resident experts"]
    Engine --> SSD["SSD<br/>Experts + lookup table"]
    Engine --> DeepseekManifest["DeepSeek V4.1 Manifest"]
    Evidence["Research Evidence<br/>B550 probe + landscape"] --> DeepseekManifest
```

**Diagram sources**
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [docs/MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)
- [docs/BATCHING.md:1-200](file://docs/BATCHING.md#L1-L200)
- [data/deepseek_v41_manifest.json:1-200](file://data/deepseek_v41_manifest.json#L1-L200)
- [evidence/deepseek-v41-flash-engine-landscape.json:1-200](file://evidence/deepseek-v41-flash-engine-landscape.json#L1-L200)

**Section sources**
- [README.md:1-124](file://README.md#L1-L124)
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)

## Core Components
Strata’s model-selection experience centers on four practical dimensions:

| Dimension | What matters | Where it is documented |
|---|---|---|
| Model family | Qwen3.8-Flash-Next sizes; Coder; Swift 1.5; Unsloth variants; DeepSeek V4.1 manifest | [docs/MODELS.md](file://docs/MODELS.md), [data/deepseek_v41_manifest.json](file://data/deepseek_v41_manifest.json) |
| Hardware | GPU VRAM, system RAM, CPU, NVMe storage | [README.md](file://README.md), [docs/MODELS.md](file://docs/MODELS.md), [docs/DETAILS.md](file://docs/DETAILS.md) |
| Performance | Tokens per second for prompt reading and output, context length, speculative decoding | [docs/MODELS.md](file://docs/MODELS.md), [docs/DETAILS.md](file://docs/DETAILS.md), [docs/BATCHING.md](file://docs/BATCHING.md) |
| Scaling | Expert routing, layer split, batch slots, KV streaming, VRAM elasticity | [docs/MULTI_GPU.md](file://docs/MULTI_GPU.md), [docs/BATCHING.md](file://docs/BATCHING.md), [docs/VRAM_ELASTIC.md](file://docs/VRAM_ELASTIC.md) |

Key implementation anchors:

- **Expert routing**: Strata separates dense model weights from routed experts. Experts are cached on the GPU, with resident or mapped fallbacks in host RAM or SSD.
- **Layer-split multi-GPU**: A model can be distributed across multiple NVIDIA GPUs using pipeline (layer) parallelism, not tensor parallelism.
- **Batching**: Multiple conversation slots share verify windows, improving concurrency and sometimes total throughput when enough experts fit in VRAM.
- **VRAM elasticity**: On supported NVIDIA engines, the expert cache can shrink or grow around a reserve, exposing `/v1/vram`.

**Section sources**
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [docs/DETAILS.md:1-1650](file://docs/DETAILS.md#L1-L1650)
- [docs/MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)
- [docs/BATCHING.md:1-200](file://docs/BATCHING.md#L1-L200)
- [docs/VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)

## Architecture Overview
At runtime, Strata divides model computation among GPU, RAM, CPU, and SSD:

1. Dense weights are loaded onto GPU memory.
2. Routed experts are selected per token and preferentially cached on the GPU.
3. Missing experts fall back to resident RAM or mapped SSD storage.
4. Speculative decoding uses a draft layer to propose tokens before verification.
5. Multi-GPU layer splitting assigns contiguous layer ranges to different cards.
6. Batching groups multiple conversations into shared verify windows.

```mermaid
flowchart TD
    Prompt["Prompt Input"] --> Prefill["Prefill Path<br/>Prompt Cache + KV Stream"]
    Prefill --> Router["Expert Router<br/>Select Active Experts"]
    Router --> GPUCache["GPU Expert Cache"]
    GPUCache -->|Hit| Decode["Decode Window"]
    GPUCache -->|Miss| Fallback["RAM / SSD Fallback"]
    Fallback --> Decode
    Decode --> Draft["Draft Layer<br/>Speculative Decoding"]
    Draft --> Verify["Target Verification"]
    Verify --> Output["Token Output"]
    MultiGPU["Multi-GPU Layer Split"] --> Decode
    Batch["Batch Slots"] --> Decode
```

**Diagram sources**
- [docs/DETAILS.md:1-1650](file://docs/DETAILS.md#L1-L1650)
- [docs/MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)
- [docs/BATCHING.md:1-200](file://docs/BATCHING.md#L1-L200)

## Detailed Component Analysis

### Qwen3.8-Flash-Next Model Sizes
The installer recommends Qwen3.8-Flash-Next sizes based on available RAM. The main options are:

| Size | Approximate RAM requirement | Relative speed | Relative quality | Best use case |
|---|---:|---:|---:|---|
| Q2_0 | ~37.6 GB | Fastest normal size | Good | General chat where speed matters |
| IQ2_XS | ~39.2 GB | Fast | Better | Recommended default for most systems |
| IQ3_XXS | ~47.0 GB | Slower | Great | Longer contexts and higher accuracy |
| IQ3_S | ~54.8 GB | Slowest | Best | Highest-quality normal size |
| Coder (IQ1_M) | Fits on 32 GB | Moderate | Code-focused | Coding tasks when RAM is limited |

Additional versions include Swift 1.5 (shorter thinking fine-tune), Unsloth UD-IQ4_XS and UD-Q4_K_XL (larger downloads, more RAM/storage), and OrcaRouter Uncensored IQ3_XXS via manual setup.

```mermaid
classDiagram
    class Qwen38FlashNext {
        +sizes : "Q2_0, IQ2_XS, IQ3_XXS, IQ3_S"
        +coder_variant : "IQ1_M"
        +swift_variant : "Swift 1.5"
        +unsloth_variants : "UD-IQ4_XS, UD-Q4_K_XL"
        +vision_support : "Optional"
        +context_window : "Up to 262K depending on size"
    }
    class HardwareRequirements {
        +min_gpu : "NVIDIA RTX 20+ or supported AMD"
        +recommended_vram : "12 GB"
        +min_ram : "32 GB"
        +storage : "~80 GB NVMe"
    }
    class PerformanceMetrics {
        +prompt_tokens_per_second : "Varies by model and context"
        +output_tokens_per_second : "Varies by model and context"
        +speculative_decoding : "MTP draft layer"
    }
    Qwen38FlashNext --> HardwareRequirements : "installed on"
    Qwen38FlashNext --> PerformanceMetrics : "measured by"
```

**Diagram sources**
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [README.md:1-124](file://README.md#L1-L124)
- [docs/DETAILS.md:1-1650](file://docs/DETAILS.md#L1-L1650)

#### Decision Matrix: Qwen3.8-Flash-Next by RAM and Use Case

| Available RAM | Recommended Model | Reason |
|---|---|---|
| 32 GB | Coder | Fits; strongest for code but weaker outside code |
| 48 GB | IQ2_XS or Q2_0 | Larger sizes do not fit comfortably |
| 64 GB | IQ2_XS recommended; IQ3_XXS or IQ3_S also possible | Every normal size fits; IQ3_S needs little else open |
| 96 GB or more | IQ3_S or Unsloth UD-IQ4_XS | Room for largest sizes and larger expert sets |

#### Decision Matrix: Latency vs Throughput

| Goal | Preferred Choice | Notes |
|---|---|---|
| Lowest first-token latency | Q2_0 or IQ2_XS on a capable GPU | Faster expert caching reduces waiting |
| High short-chat throughput | Q2_0 | Fewer precision losses than IQ3 models |
| Long-context reading | IQ3_S or IQ3_XXS with KV streaming | Longer prompts benefit from streaming KV cache |
| Coding agent work | Coder if RAM-limited; full model otherwise | Coder keeps only code-selected experts |

**Section sources**
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [docs/DETAILS.md:1-1650](file://docs/DETAILS.md#L1-L1650)

### DeepSeek V4.1 Model Family
DeepSeek V4.1 appears in this repository as a structured manifest and supporting evidence rather than as an installer-provided Qwen3.8-Flash-Next size. The manifest describes an official `deepseek-ai/DeepSeek-V4.1-Flash-1017` revision with a large MoE architecture.

Key manifest properties:

| Property | Value | Meaning |
|---|---:|---|
| `model_type` | `deepseek_v41` | Identifies the DeepSeek V4.1 text architecture |
| `architectures` | `["DeepseekV41ForCausalLM"]` | Hugging Face-style model class |
| `shards` | 48 | Number of checkpoint shards |
| `num_hidden_layers` | 40 | Text trunk layers |
| `n_routed_experts` | 384 | Total routed experts per layer |
| `num_experts_per_tok` | 6 | Experts active per token |
| `scoring_func` | `sqrtsoftplus` | Expert scoring function |
| `topk_method` | `noaux_tc` | Top-k routing behavior |
| `norm_topk_prob` | true | Normalizes top-k probabilities |
| `routed_scaling_factor` | 1.5 | Scales routed expert activations |
| `compress_ratios` | Array of layer-wise compression values | Per-layer expert compression profile |
| `kv_source_layer_ids` | `[2, 8, 14, 20]` | Layers used as KV source |
| `index_source_layer_ids` | `[2, 8, 14, 20, 24, 28, 32, 36]` | Index source layers |
| `engram_layer_ids` | `[1, 14]` | Engram embedding layers |
| `quantization_config.expert_dtype` | `fp4` | Expert weight dtype |
| `quantization_config.quant_method` | `fp8` | Dense quant method |
| `vision_config_invariants.num_hidden_layers` | 32 | Vision encoder depth |

```mermaid
classDiagram
    class DeepSeekV41Manifest {
        +model_type : "deepseek_v41"
        +shards : 48
        +text_layers : 40
        +routed_experts : 384
        +experts_per_token : 6
        +expert_dtype : "fp4"
        +dense_quant_method : "fp8"
        +compression_ratios : "per-layer array"
        +kv_source_layers : "[2, 8, 14, 20]"
        +index_source_layers : "[2, 8, 14, 20, 24, 28, 32, 36]"
        +engram_layers : "[1, 14]"
        +vision_layers : 32
    }
    class OfficialRepo {
        +repo : "deepseek-ai/DeepSeek-V4.1-Flash-1017"
        +revision : "1bae0e1088993b9b82de08f59de5be5a34e42170"
    }
    DeepSeekV41Manifest --> OfficialRepo : "describes"
```

**Diagram sources**
- [data/deepseek_v41_manifest.json:1-200](file://data/deepseek_v41_manifest.json#L1-L200)

#### DeepSeek V4.1 Hardware Compatibility Observations
Evidence files show that:

- A B550 test host has two RTX 3090 Ti GPUs, 91 GB RAM, and large NVMe storage.
- Existing llama.cpp tools probed did not support DeepSeek V4.1 at probe time.
- The repository contains manifest validation checks and candidate-selection tests, but no performance measurement claiming a Strata backend load for V4.1.
- The official DeepSeek stack includes CUDA-only libraries such as FlashMLA, DeepGEMM, TileKernels, and DeepSelect.

This means DeepSeek V4.1 should be treated as an advanced research contract in this repository snapshot, not as a ready-to-install Strata model size comparable to Qwen3.8-Flash-Next.

**Section sources**
- [data/deepseek_v41_manifest.json:1-200](file://data/deepseek_v41_manifest.json#L1-L200)
- [evidence/deepseek-v41-flash-engine-landscape.json:1-200](file://evidence/deepseek-v41-flash-engine-landscape.json#L1-L200)
- [evidence/deepseek-v41-b550-bringup.json:1-185](file://evidence/deepseek-v41-b550-bringup.json#L1-L185)

### Hardware Compatibility Matrices

#### Minimum Hardware Requirements
| Requirement | Recommendation | Notes |
|---|---|---|
| GPU | NVIDIA RTX 20-50 or supported AMD Radeon | 12 GB VRAM recommended; 8 GB NVIDIA runs slowly |
| RAM | 32 GB minimum; 64 GB recommended | Needed for experts and long contexts |
| Storage | ~80 GB free NVMe SSD | Weights, MTP draft layer, and expert data |
| System | Windows 10/11 or Linux | Requires current NVIDIA or AMD drivers |

#### VRAM-Based Model Fit Matrix
| GPU VRAM | Feasible Models | Expected Behavior |
|---|---|---|
| 8 GB | Q2_0, IQ2_XS, Coder | Slow; experts often fall back to CPU/SSD |
| 12 GB | Q2_0, IQ2_XS, Coder | Recommended baseline; moderate speed |
| 16 GB | Q2_0, IQ2_XS, Coder | Better expert residency |
| 24 GB | All normal sizes | Best single-GPU balance |
| 48 GB+ | IQ3_S, Unsloth variants | Higher quality and longer contexts |

#### Multi-GPU Suitability Matrix
| Configuration | Suitable For | Important Notes |
|---|---|---|
| Single modern NVIDIA GPU | Most users | Simplest deployment |
| Two compatible NVIDIA GPUs | Heavy models, high concurrency | Layer split, not tensor parallelism |
| Three or more NVIDIA GPUs | Large expert sets and batched workloads | Each extra card adds per-window hand-off cost |
| Mixed NVIDIA and AMD | Not supported for layer split | AMD has separate HIP mode |

**Section sources**
- [README.md:1-124](file://README.md#L1-L124)
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [docs/MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)

### Memory Layout and Expert Routing
Strata splits model weights so that hot experts stay on the GPU while the full expert set remains accessible through RAM or SSD. This is central to selecting a model:

- Shard 1 contains experts that normally go into host RAM.
- The rest of the model is placed on the GPU.
- A large lookup table stays on SSD.
- Low-RAM mode maps experts from disk instead of copying them into RAM.
- Resident mode locks needed experts in RAM to avoid SSD reads during inference.

```mermaid
flowchart TD
    Start["Model Load"] --> Shard1["Shard 1<br/>Experts → Host RAM"]
    Shard1 --> Shard2["Shard 2<br/>Lookup Table → SSD"]
    Shard1 --> GPU["GPU<br/>Dense Weights + Expert Cache"]
    GPU --> ActiveExperts["Active Experts<br/>Per Token"]
    ActiveExperts -->|Cache Hit| FastPath["Fast Decode"]
    ActiveExperts -->|Cache Miss| Fallback["RAM or SSD Fallback"]
    Fallback --> SlowPath["Slower Decode"]
```

**Diagram sources**
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [docs/DETAILS.md:1-1650](file://docs/DETAILS.md#L1-L1650)

**Section sources**
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [docs/DETAILS.md:1-1650](file://docs/DETAILS.md#L1-L1650)

### Multi-GPU Model Distribution and Load Balancing
Strata supports running one model across multiple NVIDIA GPUs using pipeline (layer) parallelism:

- Layers are split into contiguous ranges, one range per GPU.
- The last GPU also runs the output head and draft layer.
- Each GPU maintains its own expert cache for its assigned layers.
- No NVLink or peer-to-peer access is required.
- Auto placement chooses split points based on free VRAM and expert profiles.

```mermaid
sequenceDiagram
    participant Client as "Client"
    participant Server as "Strata Server"
    participant GPU0 as "GPU 0"
    participant GPU1 as "GPU 1"
    participant Host as "Host RAM"

    Client->>Server: "Request"
    Server->>GPU0: "Prefill layers 0..K"
    GPU0-->>Server: "Intermediate state"
    Server->>GPU1: "Prefill layers K..end"
    GPU1-->>Server: "Draft verification"
    Server->>GPU0: "Verify window"
    GPU0-->>Server: "Expert decode"
    Server->>GPU1: "Finalize head"
    GPU1-->>Server: "Output token"
    Server-->>Client: "Streamed response"
```

**Diagram sources**
- [docs/MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)

Important load-balancing considerations:

- Put the fastest card first; auto placement gives it more layers.
- Avoid adding a much slower third card unless the faster pair cannot hold the routed experts.
- Batch grouping (`--batch-groups`) pipelines conversation slots across GPUs.
- `--trim-stage-weights` lets each GPU load only the dense weights for its layers, freeing VRAM for experts.
- `split_skip_if_fits` can run on the first GPU alone if it holds all needed resources.

**Section sources**
- [docs/MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)

### Batching and Concurrency
Batching improves concurrency and, under the right conditions, total throughput:

- One GPU normally serves one request unless `parallel` is enabled.
- Each batch slot owns conversation state and shares verify windows.
- Setup recommends batching only when enough experts fit in VRAM.
- With layer split, `--batch-groups` pipelines slots across GPUs.
- Without enough VRAM, batching reduces per-request speed because the expert cache shrinks.

```mermaid
flowchart TD
    Request["New Request"] --> Solo{"Any Free Slot?"}
    Solo -->|No| Queue["Wait in Server Queue"]
    Solo -->|Yes| Admit["Admit Into Batch Slot"]
    Admit --> Decode["Shared Verify Window"]
    Decode --> MoreRequests{"More Requests?"}
    MoreRequests -->|Yes| Decode
    MoreRequests -->|No| ReturnSolo["Return to Solo Path When Alone"]
    Queue --> Decode
```

**Diagram sources**
- [docs/BATCHING.md:1-200](file://docs/BATCHING.md#L1-L200)

**Section sources**
- [docs/BATCHING.md:1-200](file://docs/BATCHING.md#L1-L200)

### VRAM Elasticity
On supported NVIDIA serving engines, Strata can adjust the expert cache around a reserved amount of free VRAM:

- Enabled via `vram_elastic` and segment sizing.
- Exposed through `POST /v1/vram`.
- Shrinking frees VRAM for other programs but moves missing experts to CPU.
- Growing remaps segments until the driver supplies more VRAM or the cache is full.
- Does not resize dense weights, KV cache, CUDA context, or prompt buffers.

```mermaid
flowchart TD
    Start["Runtime"] --> Shrink{"reserve_mib > Current Free?"}
    Shrink -->|Yes| Unmap["Unmap Last Segments"]
    Unmap --> CPUFallback["Missing Experts → CPU"]
    Shrink -->|No| Grow{"reserve_mib < Current Free?"}
    Grow -->|Yes| Map["Map New Segments"]
    Map --> FillCache["Fill Expert Cache"]
    Grow -->|No| Idle["Keep Current State"]
    CPUFallback --> End["Continue Inference"]
    FillCache --> End
    Idle --> End
```

**Diagram sources**
- [docs/VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)

**Section sources**
- [docs/VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)

### Model Scaling Factors and Expert Count Guidance
For Strata’s Qwen3.8-Flash-Next family, the main scaling factor is the compressed size and retained expert coverage:

- Smaller sizes like Q2_0 and IQ2_XS prioritize speed and fit.
- IQ3_XXS and IQ3_S retain more precision and match broader quality targets.
- The Coder retains fewer experts chosen for code, trading general capability for coding strength and lower RAM requirements.

For DeepSeek V4.1, the manifest provides explicit expert counts and routing parameters:

| Factor | Qwen3.8-Flash-Next | DeepSeek V4.1 |
|---|---|---|
| Primary scaling dimension | Compressed size and expert retention | Large MoE with FP8 dense weights and FP4 experts |
| Experts per token | Implicitly routed; Coder retains fewer experts | 6 routed experts per token |
| Total routed experts | Size-dependent pruning/retention | 384 routed experts |
| Context capacity | Up to 262K depending on size and KV settings | 1M max position embeddings in manifest |
| Vision support | Optional in Qwen3.8-Flash-Next | Separate vision config with 32 layers |

**Section sources**
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [data/deepseek_v41_manifest.json:1-200](file://data/deepseek_v41_manifest.json#L1-L200)

### Memory Optimization Strategies
Use these strategies when selecting and tuning a model:

| Strategy | When to Use | Effect |
|---|---|---|
| Choose smaller size | Limited RAM or slow storage | Faster load and better expert residency |
| Enable KV streaming | Long contexts beyond 64K | Moves most KV to RAM, keeping attention window in VRAM |
| Use 4-bit or hybrid KV cache | Very long contexts with acceptable precision trade-offs | Reduces KV memory footprint |
| Prefer resident experts over mapped experts | Enough RAM but small GPU | Avoids SSD reads during inference |
| Use layer split | Multiple GPUs | Increases effective expert cache and throughput |
| Use batch groups | Multi-GPU with multiple concurrent requests | Pipelines conversations across stages |
| Enable VRAM elasticity | Shared workstation or server | Frees VRAM temporarily for other processes |
| Trim stage weights | Explicit layer split | Loads only per-stage dense weights, increasing expert cache |

**Section sources**
- [docs/DETAILS.md:1-1650](file://docs/DETAILS.md#L1-L1650)
- [docs/MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)
- [docs/BATCHING.md:1-200](file://docs/BATCHING.md#L1-L200)
- [docs/VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)

### Recommendations for Upgrades and Migration
Recommended migration path between model generations and families:

1. **Start with Q2_0 or IQ2_XS** if you are new to Strata.
2. **Move to IQ3_XXS or IQ3_S** when your RAM and GPU can hold more experts and you need stronger quality.
3. **Use Coder only when RAM is constrained and coding is the main workload**.
4. **Consider Swift 1.5** when shorter thinking is preferred without changing hardware significantly.
5. **Consider Unsloth variants** when maximum quality is desired and you have large RAM and storage.
6. **Evaluate DeepSeek V4.1 only as research-level integration** in this repository snapshot; it requires additional toolchain and backend support not shown as installed in the evidence.

Migration checklist:

| Step | Action |
|---|---|
| Measure current performance | Use community benchmark templates and your own hardware |
| Compare expert residency | Ensure enough VRAM so experts do not fall back to SSD |
| Test long contexts | Try 32K, 64K, and 128K with KV streaming |
| Add concurrency gradually | Start with one batch slot, then increase |
| Validate correctness | Greedy outputs should remain stable; sampling may vary slightly |
| Benchmark upgrades | Compare first-token latency, tokens per second, and quality-sensitive tasks |

**Section sources**
- [README.md:1-124](file://README.md#L1-L124)
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [docs/DETAILS.md:1-1650](file://docs/DETAILS.md#L1-L1650)

## Dependency Analysis
Strata’s model selection depends on interactions between documentation, installer logic, engine behavior, and hardware capabilities.

```mermaid
graph LR
    README["README.md<br/>Overview and quick start"] --> MODELS["MODELS.md<br/>Sizes, versions, fit"]
    MODELS --> DETAILS["DETAILS.md<br/>Speed, KV, low-RAM, kernels"]
    MODELS --> MULTI["MULTI_GPU.md<br/>Layer split"]
    MODELS --> BATCH["BATCHING.md<br/>Concurrency"]
    DETAILS --> DEEPSEEK["DeepSeek V4.1 Manifest"]
    EVIDENCE["DeepSeek Bring-up & Landscape Evidence"] --> DEEPSEEK
```

**Diagram sources**
- [README.md:1-124](file://README.md#L1-L124)
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [docs/DETAILS.md:1-1650](file://docs/DETAILS.md#L1-L1650)
- [docs/MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)
- [docs/BATCHING.md:1-200](file://docs/BATCHING.md#L1-L200)
- [data/deepseek_v41_manifest.json:1-200](file://data/deepseek_v41_manifest.json#L1-L200)
- [evidence/deepseek-v41-b550-bringup.json:1-185](file://evidence/deepseek-v41-b550-bringup.json#L1-L185)
- [evidence/deepseek-v41-flash-engine-landscape.json:1-200](file://evidence/deepseek-v41-flash-engine-landscape.json#L1-L200)

**Section sources**
- [README.md:1-124](file://README.md#L1-L124)
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [data/deepseek_v41_manifest.json:1-200](file://data/deepseek_v41_manifest.json#L1-L200)

## Performance Considerations
General guidance derived from the repository’s measurements and documentation:

- **GPU VRAM matters more than raw clock speed** because it determines how many experts stay resident.
- **Short prompts benefit most from batching and multi-GPU overlap**, especially when prompt chunks flow through different stages.
- **Long prompts benefit from KV streaming** and larger expert caches.
- **Speculative decoding improves throughput** when drafts are accepted frequently.
- **AMD and NVIDIA paths differ**; Strata selects engines automatically but some features are NVIDIA-specific, such as VRAM elasticity.
- **Community benchmarks should supplement official tables** because every PC differs.

[No sources needed since this section provides general guidance]

## Troubleshooting Guide
Common selection and performance issues:

| Symptom | Likely Cause | Recommended Fix |
|---|---|---|
| First start freezes or OOM | Experts plus system memory exceed RAM | Reduce model size or enable low-RAM mode |
| Slow decode with heavy disk activity | Experts streamed from SSD | Move to a larger model size or add VRAM |
| Port 8080 busy | Another Strata instance already running | Stop the existing process or change port |
| Multi-GPU slower than expected | Too many GPUs or very slow third card | Remove the slow card or keep two |
| Batched throughput lower than single | Expert cache too small | Increase VRAM or reduce batch size |
| VRAM reserve not applied after restart | Reserve remembered only in memory | Reapply reserve or restart service intentionally |
| DeepSeek V4.1 does not load | Backend or toolchain not configured | Treat as research; validate contracts before building backends |

**Section sources**
- [README.md:1-124](file://README.md#L1-L124)
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [docs/VRAM_ELASTIC.md:1-112](file://docs/VRAM_ELASTIC.md#L1-L112)

## Conclusion
For most Strata users, model selection is a balance between available RAM, VRAM, and workload focus:

- Start with Q2_0 or IQ2_XS for balanced speed and quality.
- Upgrade to IQ3_XXS or IQ3_S when RAM allows and quality matters more.
- Use Coder only when RAM is limited and coding is the primary task.
- Enable KV streaming, batching, and multi-GPU layer split only when they improve expert residency and actual workload performance.
- Treat DeepSeek V4.1 as a structured research target in this repository snapshot, validated by manifest and evidence files but not yet presented as a standard installer model.

The best final decision should combine these guidelines with measurements on your own hardware.

[No sources needed since this section summarizes without analyzing specific files]

## Appendices

### Quick Reference: Selecting Your Model
| You have... | Choose... | Then try... |
|---|---|---|
| 32 GB RAM | Coder | Lower context or switch to full-expert size if RAM increases |
| 48 GB RAM | IQ2_XS or Q2_0 | KV streaming for long prompts |
| 64 GB RAM | IQ2_XS recommended | IQ3_XXS or IQ3_S for quality |
| 96 GB+ RAM | IQ3_S or Unsloth UD-IQ4_XS | Multi-GPU layer split and batch groups |
| One 12-16 GB GPU | Q2_0 or IQ2_XS | VRAM elasticity if sharing the machine |
| Two compatible NVIDIA GPUs | Any supported size | Layer split with auto placement |
| Research interest in DeepSeek V4.1 | Review manifest and evidence | Build and validate backend contracts separately |

**Section sources**
- [docs/MODELS.md:1-158](file://docs/MODELS.md#L1-L158)
- [docs/MULTI_GPU.md:1-200](file://docs/MULTI_GPU.md#L1-L200)
- [data/deepseek_v41_manifest.json:1-200](file://data/deepseek_v41_manifest.json#L1-L200)