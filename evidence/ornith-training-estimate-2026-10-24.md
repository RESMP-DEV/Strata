# Ornith 192-expert QAT training estimate

Date: 2026-10-24, 17:10 America/Los_Angeles

## Scope

Estimate QLoRA/QAT wall time and paid-GPU cost for
`Ornith-1.5-35B-A3B` after materialization to 192 routed experts. No training
run or cloud rental was started. The estimate is for the text language model
and excludes the vision tower and MTP head.

## Model arithmetic

The safetensors headers contain 35.952B parameters total:

| Component | Parameters |
| --- | ---: |
| All routed experts | 32.212B |
| Linear attention | 1.012B |
| MTP head | 0.845B |
| Embedding | 0.509B |
| LM head | 0.509B |
| Vision tower | 0.447B |
| Full attention | 0.273B |
| Shared experts | 0.126B |
| Routers | 0.021B |

After removing 64 of 256 experts, the checkpoint has 27.899B parameters. Its
active text cost remains unchanged because the model still routes to eight
experts per token. The active text path is 2.473B parameters.

For frozen-base LoRA QAT with gradient checkpointing, approximate compute is
six active-parameter passes per token: forward, recomputed forward, activation
gradient, and adapter work. With a 2% reserve for nonlinear attention, router,
and 2,048-token full-attention overhead:

```text
6 * 2.473B * 1.02 = 15.14 GFLOP / training token
```

This excludes checkpoint I/O, compilation, host data loading, evaluation, and
MTP auxiliary loss. If MTP is trained in the same pass, multiply times by
about 1.34.

## Memory

Assume MXFP4 storage plus an E8M0 byte every 32 values:

```text
27.899B * 4.25 bits / 8 = 13.80 GiB base
```

If LoRA rank `r` covers both projections of every routed expert, there are
`40 * 192 * r * 90,112` adapter parameters:

| LoRA rank | Adapter params | Base + BF16 adapters/grads + 8-bit Adam + activations | Verdict on 24 GB |
| ---: | ---: | ---: | --- |
| 16 | 0.692B | about 18.97 GiB | Fits |
| 32 | 1.384B | about 22.84 GiB | Tight but fits with disciplined activation memory |
| 64 | 2.768B | about 30.57 GiB | Does not fit |

The estimate includes a 1.30 GiB activation reserve at sequence length 2,048.
Rank 32 needs a live memory trace before it is accepted. If adapters cover only
attention/shared experts, memory falls greatly, but that is a different
recovery experiment.

## Corpus measurements

The local Codex MultiTeacher parquet has 50,000 rollout records, not the
64,964 records described by its README. Tokenization used the Ornith
tokenizer directly:

| Corpus | Tokens | Use |
| --- | ---: | --- |
| Rendered parquet turn snapshots | 1,372,323,543 | Not directly train; repeated snapshots |
| Unique message contents | 1,014,971,450 | Needs aggressive reconstruction/decontamination |
| Unique user content | 1,006,412,984 | Mostly repository/context snapshots |
| Unique tool output | 13,592,798 | Needs filtering |
| Unique assistant content | 737,354 | Too small alone for 25% prune recovery |

The local calibration corpus was also re-tokenized:

| File | Tokens | Use |
| --- | ---: | --- |
| `full_calibration_corpus.txt` | 2,398,551 | Trainable calibration smoke |
| agentic long-context heldout | 2,294,964 | Evaluation only |

The B550 copy of the agentic long-context file is SHA-256 identical to the
local heldout file, so it must not be added to training. No receipt for a
separate 190M-token curated corpus was found in this snapshot; that number is
therefore a planning scenario, not a measured local corpus.

## Throughput and price assumptions

The estimate uses an emulated MXFP4 dequant-to-BF16 training path, not an
unbuilt fused FP4 training kernel. Planning throughput is therefore expressed
as achieved TFLOPS on the 15.14 GFLOP/token workload:

| Lane | Assumed achieved TFLOPS | Tokens/s | Live price |
| --- | ---: | ---: | ---: |
| One B550 3090 Ti | 12.4-24.8 | 0.82k-1.64k | Local |
| Both B550 3090 Ti | 23.5-47.0 | 1.55k-3.10k | Local |
| RunPod A100-80 PCIe | 70-110 | 4.63k-7.27k | $1.19/h |
| RunPod RTX PRO 6000 96GB | 100-180 | 6.61k-11.89k | $1.69/h |
| RunPod H100-80 PCIe | 130-220 | 8.59k-14.55k | $1.99/h |
| RunPod H100-80 SXM | 200-350 | 13.21k-23.12k | $2.69/h |

The one-GPU 3090 Ti range brackets the earlier 1.57k tokens/s shorthand. It is
not yet an end-to-end trainer measurement. The current B550 GPUs are occupied
by two live Strata serving processes, each holding about 23.7 GiB, so no
benchmark was run over them.

## Scenario table

| Processed training tokens | One 3090 Ti | Two 3090 Ti | A100 PCIe | RTX PRO 6000 | H100 PCIe | H100 SXM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7.20M (2.399M calibration x3) | 1.2-2.4h | 0.6-1.3h | $0.33-$0.51 | $0.28-$0.51 | $0.27-$0.46 | $0.23-$0.41 |
| 75M (25M curated x3) | 12.7-25.4h | 6.7-13.4h | $3.41-$5.36 | $2.96-$5.33 | $2.85-$4.83 | $2.42-$4.24 |
| 380M (190M curated x2) | 64.4-128.9h | 34.0-68.0h | $17.29-$27.16 | $15.00-$27.00 | $14.45-$24.46 | $12.28-$21.49 |
| 2.030B (full unique snapshot x2) | 344.2-688.3h | 181.6-363.2h | $92.34-$145.10 | $80.14-$144.25 | $77.21-$130.66 | $65.60-$114.80 |
| 2B generic CPT target | 339.1-678.2h | 178.9-357.9h | $90.97-$142.96 | $78.96-$142.12 | $76.07-$128.73 | $64.63-$113.11 |

Across these compute-only scenarios, H100 SXM has the lowest cost despite its
$2.69/h rate because its assumed achieved throughput more than offsets the
price. The standing hardware prior still favors RTX PRO 6000 for the intended
native-low-bit lane; a fused MXFP4/FP4 trainer would need a separate benchmark
before replacing this dequant-to-BF16 estimate.

## Recommendation

1. Run the 7.2M-token calibration smoke locally on rank 16 once one GPU is
   available. This validates the 3090 Ti token rate, optimizer memory, QDQ
   gradients, and checkpoint path for free.
2. Build a real 25M-token decontaminated training set before any cloud spend.
   The current snapshot's 1.015B unique tokens are not a training set: they are
   dominated by user-side repository snapshots and have only 0.737M supervised
   assistant tokens.
3. Use a 75M-token gate (25M x3) before a 380M recovery run. At current prices,
   that gate is only about $3-$5 on one paid GPU, so quality, not compute, is
   the expensive part.
4. Do not buy a 2B-token CPT pass until the 75M and 380M gates show that the
   25% prune recovers on the target workload. The current corpus does not
   justify that spend.

## Live-state evidence

- B550 hostname: `b550`; both 3090 Ti GPUs held about 23.7 GiB for live Strata
  serving PIDs 1009967 and 1011699 at 2026-10-24 16:59:30 -0700.
- Modal credit balance: -$28.35, so the usual credit-first lane is unavailable.
- Prime wallet balance: -$1.11.
- Vast AI has $20 signup credit, but no instance was launched for this estimate.
- RunPod live list showed A100-80 PCIe at $1.19/h community, RTX PRO 6000 96GB
  at $1.69/h, H100-80 PCIe at $1.99/h, and H100-80 SXM at $2.69/h.

## Non-claims

- No trainer step ran on Ornith in this estimate.
- No end-to-end tokens/s was measured on A100, H100, or RTX PRO 6000.
- No fused FP4 training kernel exists in this plan; Blackwell FP4 speedups are
  not claimed.
- The 190M curated corpus and 25M target are planning scenarios until their
  records and token receipts are built.
- The full 50k-record trace snapshot is private and is not ready for training
  because session reconstruction, benchmark decontamination, code deduplication,
  and license filtering remain incomplete.
