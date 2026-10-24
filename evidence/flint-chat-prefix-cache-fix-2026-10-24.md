# Chat system-prefix cache checkpoint fix

## Root cause

The MLX-LM server splits a chat prompt into segments so the prompt cache can
store a KV checkpoint at each segment boundary. The system-prompt boundary was
found by tokenizing `system messages + one empty user turn` and locating the
first mismatch against the full prompt.

For Flint's chat template, that reference render is an **exact token prefix**
of the full prompt, so no mismatch ever occurs. The boundary variable stayed
at zero, no system segment was created, and no checkpoint was stored. Two
requests sharing a 5,709-token system prompt therefore re-prefilled the entire
shared context every turn.

Verified against the live tokenizer before the fix:

- Prompt A (user turn A): 5,718 tokens.
- Prompt B (user turn B): 5,716 tokens.
- Shared prefix: 5,709 tokens.
- `system + empty user` render: 5,709 tokens, an exact prefix of both prompts.
- Computed `sys_end`: 0.

## Fix

`mlx_lm/server.py` now uses `_system_prefix_end(sys_tokens, prompt)`. When the
reference render is an exact prefix of the prompt, the boundary is the render
length; when the sequences are identical the boundary is zero. The existing
segment machinery then extracts and stores the KV cache at the system
boundary, exactly as it already did for templates that produce a mismatch.

Revision: `RESMP-DEV/mlx-lm@51d6db2` on `main`.

## Live measurements

Resident service `dev.resmp.flint224-mxfp4`, mixed RCO-224 artifact, identical
5,709-token shared system prompt:

| Case | Before fix | After fix | Cached tokens after |
| :---- | ----: | ----: | ----: |
| Different user turn, cold cache | 4.177 s | 5.479 s | 0 |
| Different user turn after one request | 4.084 s | **0.366 s** | 5,709 of 5,716 |
| Byte-identical repeat | 0.309 s | 0.313 s | 5,717 |

The steady-state divergent-turn case drops from 4.084 s to 0.366 s, an 11.2x
reduction, and reuses 99.9 percent of the shared prefix.

Four concurrent agents sharing the system prompt, 64 output tokens each:

| Pass | Wall | Cached per request | Aggregate output |
| :---- | ----: | ----: | ----: |
| Checkpoint warm | 1.748 s | 5,709 each | 146.5 tok/s |
| Exact-repeat warm | 1.406 s | 5,717 each | 182.1 tok/s |

Boundary of the fix, measured on the same service: raw `/v1/completions`
prompts without a system segment still show no reuse for divergent suffixes
(1.984 s and 2.092 s, zero cached tokens), while identical repeats and strict
extensions still hit. That path needs block-level checkpointing, which remains
the medium-term paged-KV work.

## Verification

- `tests/test_prompt_cache_segments.py`: five unit tests covering exact
  prefix, first mismatch, identical sequences, empty render, and longer
  render; all pass.
- `tests/test_flint.py`: four model tests executed through a direct function
  harness, all pass.
- Live service restarted onto the patched checkout and revalidated with the
  probe table above.

Non-claims: this is a prefill-latency and KV-reuse fix on one host; it does
not change decode throughput or model quality, and it does not add paged KV,
cross-request page sharing, or raw-completion prefix reuse.
