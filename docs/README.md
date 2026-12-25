# Documentation index

This index routes readers to the operational detail. The README remains the
product entry point, architecture remains the single implementation plan and
decision record, and each page below owns only its specialized procedure or
evidence.

## Authorities

| Reference | Authority |
| --- | --- |
| [README](../README.md) | Product entry point and current product status decisions |
| [Architecture](architecture.md) | Single implementation plan, ownership, choices and work log |
| [Contributing](../CONTRIBUTING.md) | Procedure, code standards and required checks |
| [Agent contract](../AGENTS.md) | Contributor and agent boundaries |

## Start here

| Document | Use it for |
| --- | --- |
| [AI setup](AI_SETUP.md) | Let a coding agent inspect the PC and complete installation |
| [Install](INSTALL.md) | Requirements, Windows/Linux setup, updates, Docker, storage and options |
| [Models](MODELS.md) | Model sizes, variants, RAM fit, downloads and measured speed |
| [How it works](HOW_IT_WORKS.md) | The plain-language engine, memory-tier and speculative-decoding model |
| [Details](DETAILS.md) | The long-form user and API reference |
| [Troubleshooting](TROUBLESHOOTING.md) | Startup, memory, GPU, port and update failures |

## Serving and applications

| Document | Use it for |
| --- | --- |
| [B550 serving lanes](B550_SERVING_LANES.md) | Live B550 dual-lane map, safe per-request vs config changes, and hard foot-guns |
| [Batching](BATCHING.md) | Parallel requests, slots, fairness and concurrency limits |
| [MCP server](MCP_SERVER.md) | Agent-safe install, status and control operations |
| [Test requests](TEST_REQUESTS.md) | Representative API and model smoke requests |
| [llama-swap](LLAMA_SWAP.md) | Swapping Strata in a multi-model llama-swap deployment |

## NVIDIA, AMD and Intel hardware

| Document | Use it for |
| --- | --- |
| [AMD HIP](AMD_HIP.md) | Radeon setup, kernels, tuning and measured behavior |
| [AMD HIP performance](AMD_HIP_PERFORMANCE.md) | Radeon-specific performance procedures and controls |
| [Intel Arc](INTEL_ARC.md) | Community Arc setup and validation |
| [Intel oneAPI/SYCL](INTEL.md) | Experimental Intel backend build and qualification |
| [Multi-GPU](MULTI_GPU.md) | Layer splits, multiple NVIDIA/AMD cards and topology |
| [Second GPU](SECOND_GPU.md) | Adding a helper card and PCIe work sharing |
| [NVIDIA V100](NVIDIA_V100.md) | Volta kernels and validation |
| [Older GPUs](OLDER_GPUS.md) | Turing, Pascal, Volta and older Radeon community paths |
| [Strix Halo](STRIX_HALO.md) | AMD Ryzen AI Max build and tuning |
| [Accelerator plugins](ACCELERATOR_PLUGINS.md) | Backend-neutral ABI and external NPU/OpenVINO routing |
| [Strix watcher](STRIX_WATCH.md) | Persistent Strix host telemetry and failure diagnosis |

## Memory, KV and expert placement

| Document | Use it for |
| --- | --- |
| [Batched DMA](BATCHED_DMA.md) | Batched host/device transfer design and controls |
| [Disjoint expert cache](DISJOINT_EXPERT_CACHE.md) | Avoiding shared expert-cache corruption |
| [Exchange rotation](EXCHANGE_ROTATION.md) | Rotating resident expert complements safely |
| [KV disaggregation](KV_DISAGGREGATION.md) | Local/shared KV pool architecture and ABI |
| [KV prefetch](KV_PREFETCH.md) | Prefetch controls and measured effects |
| [Message-boundary cache](MESSAGE_BOUNDARY_CACHE.md) | Reusing state at chat message boundaries |
| [P4800X KV tier](OPTANE_KV_TIER.md) | B550 fast-NVMe cold-tier operations and identity |
| [Prompt-cache tail](PROMPT_CACHE_TAIL.md) | Long-prompt tail cache behavior |
| [VRAM elastic](VRAM_ELASTIC.md) | Dynamic VRAM allocation and resize behavior |

## Quantization and model variants

| Document | Use it for |
| --- | --- |
| [Calibration](CALIBRATION.md) | iMatrix provenance, token views and deterministic reruns |
| [Orca manual setup](ORCA.md) | OrcaRouter IQ3_XXS compatibility and launch |
| [Orca Q4_K_S](ORCA_Q4_K_S.md) | Four-bit OrcaRouter pack procedure |
| [Unsloth Q4](UNSLOTH_Q4.md) | UD-Q4_K_XL and UD-IQ4_XS setup and verification |
| [Unsloth Q6](UNSLOTH_Q6.md) | UD-Q6_K_XL artifact verification and use |
| [Flash-Next prefiller](PREFILLER.md) | Phase-specialized auxiliary prefiller architecture and planner |
| [Flash-Next pruning](PRUNING.md) | Coder prototype, Strata-owned pruned decoder, and routing gates |
| [Model cards](MODEL_CARDS.md) | Pruned-artifact publication checklist and the SHA-256-pinned Qwen4 inference standard |

## Measurements and research

| Document | Use it for |
| --- | --- |
| [Community benchmarks](COMMUNITY_BENCHMARKS.md) | External hardware reports and submission format |
| [Research runs](RESEARCH_RUNS.md) | Local research controls and dated measurement series |
| [MMVQ IL table](MMVQ_IL_TABLE.md) | Instruction-level table generation and use |
| [Windows Zen2 gfx1030 workers](benchmarks/windows-zen2-gfx1030-workers.md) | Dated community worker benchmark detail |
| [Nemochonk Nano 95B RTX 3090 PL280W](benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md) | Dated upstream benchmark detail |
| [Strata paper](paper/Strata-Paper.pdf) | The engine's detailed design paper |

## Upstream v0.2.38 reference docs

Additional operational and historical pages imported verbatim from `upstream/main` (`dcdffb052`, v0.2.38). Subtrees `docs/bench-results/`, `docs/history/`, `docs/hy4-flash/`, `docs/lang/`, `docs/media/`, `docs/nemochonk/`, and `docs/work/` hold upstream archival, benchmark, and localized pages.

| Document | File |
| --- | --- |
| [A770 SPEED SPEC](A770_SPEED_SPEC.md) | `A770_SPEED_SPEC.md` |
| [AI REFERENCE](AI_REFERENCE.md) | `AI_REFERENCE.md` |
| [BENCHMARK PROTOCOL](BENCHMARK_PROTOCOL.md) | `BENCHMARK_PROTOCOL.md` |
| [CAPABILITIES](CAPABILITIES.md) | `CAPABILITIES.md` |
| [CLOSING](CLOSING.md) | `CLOSING.md` |
| [DEEPSEEK41](DEEPSEEK41.md) | `DEEPSEEK41.md` |
| [DEEPSEEK MAC](DEEPSEEK_MAC.md) | `DEEPSEEK_MAC.md` |
| [DETERMINISTIC](DETERMINISTIC.md) | `DETERMINISTIC.md` |
| [DEVELOPER INTEGRATION HANDOFF](DEVELOPER_INTEGRATION_HANDOFF.md) | `DEVELOPER_INTEGRATION_HANDOFF.md` |
| [DGX SPARK LINUX](DGX_SPARK_LINUX.md) | `DGX_SPARK_LINUX.md` |
| [DOCKER](DOCKER.md) | `DOCKER.md` |
| [EXPERTDEC](EXPERTDEC.md) | `EXPERTDEC.md` |
| [GDN CONTRACT](GDN_CONTRACT.md) | `GDN_CONTRACT.md` |
| [GYRO](GYRO.md) | `GYRO.md` |
| [IMAGES](IMAGES.md) | `IMAGES.md` |
| [INKLING KV](INKLING_KV.md) | `INKLING_KV.md` |
| [INKLING SM120](INKLING_SM120.md) | `INKLING_SM120.md` |
| [INKLING TURBO](INKLING_TURBO.md) | `INKLING_TURBO.md` |
| [INTEL INT8 EXPERTS](INTEL_INT8_EXPERTS.md) | `INTEL_INT8_EXPERTS.md` |
| [KVA](KVA.md) | `KVA.md` |
| [LOGIT BIAS](LOGIT_BIAS.md) | `LOGIT_BIAS.md` |
| [LOOPED ADAPTER](LOOPED_ADAPTER.md) | `LOOPED_ADAPTER.md` |
| [MAC](MAC.md) | `MAC.md` |
| [MANAGEMENT PROTOCOL](MANAGEMENT_PROTOCOL.md) | `MANAGEMENT_PROTOCOL.md` |
| [MCP IMAGES](MCP_IMAGES.md) | `MCP_IMAGES.md` |
| [MEDIA KIT](MEDIA_KIT.md) | `MEDIA_KIT.md` |
| [NEMOCHONK](NEMOCHONK.md) | `NEMOCHONK.md` |
| [NVFP4](NVFP4.md) | `NVFP4.md` |
| [PREFILL HEAD ALIAS](PREFILL_HEAD_ALIAS.md) | `PREFILL_HEAD_ALIAS.md` |
| [QSAROWS](QSAROWS.md) | `QSAROWS.md` |
| [QUANTS](QUANTS.md) | `QUANTS.md` |
| [QWEN36](QWEN36.md) | `QWEN36.md` |
| [QWEN4 35B](QWEN4_35B.md) | `QWEN4_35B.md` |
| [RADEON 780M](RADEON_780M.md) | `RADEON_780M.md` |
| [RELEASE GRID](RELEASE_GRID.md) | `RELEASE_GRID.md` |
| [SAFETY](SAFETY.md) | `SAFETY.md` |
| [SETTINGS](SETTINGS.md) | `SETTINGS.md` |
| [SOURCE INSTALL](SOURCE_INSTALL.md) | `SOURCE_INSTALL.md` |
| [SPLIT ENGINE](SPLIT_ENGINE.md) | `SPLIT_ENGINE.md` |
| [SPLIT SERVE](SPLIT_SERVE.md) | `SPLIT_SERVE.md` |
| [STRIX HALO WINDOWS](STRIX_HALO_WINDOWS.md) | `STRIX_HALO_WINDOWS.md` |
| [TERMINAL](TERMINAL.md) | `TERMINAL.md` |
| [TERMINAL IMPLEMENTATION STATUS](TERMINAL_IMPLEMENTATION_STATUS.md) | `TERMINAL_IMPLEMENTATION_STATUS.md` |
| [TERMINAL LAUNCH](TERMINAL_LAUNCH.md) | `TERMINAL_LAUNCH.md` |
| [TERMINAL QUALIFICATION](TERMINAL_QUALIFICATION.md) | `TERMINAL_QUALIFICATION.md` |
| [TERMINAL QUICKSTART](TERMINAL_QUICKSTART.md) | `TERMINAL_QUICKSTART.md` |
| [TERMINAL TELEMETRY FIELDS](TERMINAL_TELEMETRY_FIELDS.md) | `TERMINAL_TELEMETRY_FIELDS.md` |
| [release notes 0.2.0](release-notes-0.2.0.md) | `release-notes-0.2.0.md` |
| [release notes 0.2.1](release-notes-0.2.1.md) | `release-notes-0.2.1.md` |
| [release notes 0.2.2](release-notes-0.2.2.md) | `release-notes-0.2.2.md` |
| [release notes 0.2.3.1](release-notes-0.2.3.1.md) | `release-notes-0.2.3.1.md` |
| [release notes 0.2.3](release-notes-0.2.3.md) | `release-notes-0.2.3.md` |
| [release notes 0.2.4.1](release-notes-0.2.4.1.md) | `release-notes-0.2.4.1.md` |
| [release notes 0.2.4.2](release-notes-0.2.4.2.md) | `release-notes-0.2.4.2.md` |
| [release notes 0.2.4](release-notes-0.2.4.md) | `release-notes-0.2.4.md` |
| [release notes 0.2.7](release-notes-0.2.7.md) | `release-notes-0.2.7.md` |
