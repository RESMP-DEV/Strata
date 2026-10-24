# Flint RCO-224 inference measurements and KV-cache status

## Serving profiles measured

The resident deployment is an agentic coding service, so the benchmark cases
match the four profiles that actually occur:

1. **Single agentic coding turn.** A roughly 1,000-token code prompt with a
   256-token edit or explanation. Case `short1x` uses 4,000 prompt characters,
   concurrency 1, 256 output tokens.
2. **Multi-agent fan-out.** Four agents working in parallel over similar
   project context. Case `burst4x` uses 4,000 characters, concurrency 4,
   128 output tokens each.
3. **Long-context comprehension.** Repository-scale context with a short
   answer. Case `long1x` uses 32,000 characters (about 7,660 tokens),
   concurrency 1, 128 output tokens.
4. **Parallel long-context agents.** Case `longburst2x` uses 32,000
   characters, concurrency 2, 96 output tokens each.

The prompt file is 26,366 characters of real Python from this repository's
own tools, so the corpus is representative code rather than filler text.

## Method

All three artifacts ran through the same resident service
(`dev.resmp.flint224-mxfp4` on `127.0.0.1:8084`) with identical flags:
decode concurrency 4, prompt concurrency 2, prefill step 2,048, prompt cache
size 32. Each model was loaded fresh, load time was measured to first healthy
response, and RSS was sampled every 0.5 seconds during the run. Cases ran in a
cold pass and a warm pass; the table reports medians.

These are local serving measurements on one M4 Max, not vendor benchmarks.

## Results

| Metric | Full 256 | Sliced 224 | Mixed 224 |
| :---- | ----: | ----: | ----: |
| Peak resident memory | 20.88 GB | 18.50 GB | 18.56 GB |
| Load time | 11.11 s | 11.10 s | 11.11 s |
| Single-stream decode (`short1x`) | 81.5 tok/s | 90.1 tok/s | 88.9 tok/s |
| Four-stream decode sum (`burst4x`) | 222.8 tok/s | 226.8 tok/s | 222.5 tok/s |
| Long-context decode (`long1x`) | 79.5 tok/s | 81.7 tok/s | 82.5 tok/s |
| Long-context first token (`long1x`) | 6.19 s | 5.40 s | 5.42 s |
| Two parallel long agents (`longburst2x`) | 131.5 tok/s | 117.9 tok/s | 133.4 tok/s |

Reading for the deployment:

- The 224-expert variants save about 2.3 GB of resident memory and are 9 to
  10 percent faster on single-stream decode than the 256-expert model.
- The mixed artifact performs the same as the sliced artifact within noise;
  the pruning gain, not the calibration choice, drives throughput. Since the
  mixed artifact also has the best measured quality (PPL 6.0412 versus
  6.2061), it is the serving default.
- Concurrency 4 roughly 2.5x-aggregates single-stream throughput
  (approximately 222 tok/s versus 89 tok/s), so the decode concurrency budget
  is not saturated; prompt prefill is the limiting factor in the fan-out case.
- Long-context first-token time of roughly 5.4 seconds for 7,660 tokens
  implies about 1,420 prefill tok/s.

Receipts: `build/reports/flint/inference-compare/summary.json` and the
per-model JSON, RSS traces, and pass-two runs beside it.

## KV cache and PagedAttention status

MLX has no vLLM-style PagedAttention: there are no block tables, no virtual
KV memory, and no cross-request page sharing. The RESMP-DEV MLX-LM fork does
ship a prefix cache built from a token trie plus an LRU over whole-sequence
caches, and the model uses `KVCache` for the 14 full-attention layers and
`RotatingKVCache(max_size=513)` for the 35 sliding-attention layers.

Live probes on a 2,900-token prompt show exactly where reuse works and where
it stops:

| Request pattern | Cached tokens | Latency | Result |
| :---- | ----: | ----: | :---- |
| First request | 0 | 2.387 s | cold prefill |
| Byte-identical repeat | 2,901 of 2,902 | 0.326 s | 7.3x faster |
| Shared 2,900-token prefix, different final suffix | 0 | 2.346 s | no reuse |
| Strict extension of a cached shorter prompt | 2,898 of 2,902 | 0.406 s | 5.9x faster |

The failure case is the important one, because an agentic loop is exactly a
shared system and project prefix followed by a differing final user turn. Two
independent causes block it:

1. `RotatingKVCache.is_trimmable()` returns `offset < max_size`. Once any
   sliding-attention layer has processed 513 tokens, the whole 49-layer cache
   becomes non-trimmable, which disables the trim-based reuse path. Verified
   directly: a sliding cache is trimmable at 512 tokens and non-trimmable at
   513; the assembled Flint cache is non-trimmable at 600 tokens.
2. Every prefix hit does `copy.deepcopy` of the entire cache, so even a
   successful hit physically duplicates the KV tensors per active request
   rather than sharing pages.

The measured prize is large: the shared-prefix case takes 2.346 seconds with
no reuse while the identical-prompt case takes 0.326 seconds. Restoring
divergent-prefix reuse would remove roughly 2.0 seconds, or 87 percent of
prefill, from the dominant agentic request pattern.

## Recommended next work

1. **Near term, high value:** restore divergent-prefix reuse. Either make
   sliding-window caches reconstructable from a prefix so the trim path can
   run, or insert intermediate cache checkpoints at segment boundaries so the
   non-trimming `shorter` path can hit. This targets the measured 87 percent
   prefill saving with no change to model quality.
2. **Medium term:** block-paged KV with per-block hashes, a shared page pool,
   and copy-on-write. That removes the deep copy, makes memory scale with
   unique pages instead of active requests, and is the MLX analogue of
   PagedAttention's automatic prefix caching.
3. **Independent:** the four-stream decode aggregate of roughly 222 tok/s
   against 89 tok/s single-stream suggests testing decode concurrency 6 and 8
   once prefill reuse is fixed.

Non-claims: these are single-host serving measurements with one prompt corpus
and two passes per case; they do not establish vendor-comparable benchmark
numbers, and no task-quality measurement was run here.
