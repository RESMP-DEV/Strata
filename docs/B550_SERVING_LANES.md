# B550 Strata serving lanes: change contract and foot-guns

This page is the operational contract for the two live `Qwen4-35B-A3B` Strata serving lanes on `b550` (`ssh b550-zt`, dual RTX 3090 Ti 24 GiB, Ubuntu 26.04.1, CUDA 13.2 `nvcc` + CUDA 12.8 runtime libs). Its purpose is to tell callers, routers, and agents what each lane owns, what can be changed safely at request time or config time, and which changes cause measured failures.

## Live lane map

Inspect live lane identity without SSH via `GET http://127.0.0.1:{18081,18082}/health`, `GET /v1/debug/state`, `GET /metrics/prometheus` (`strata:lane_info`), or `python3 tools/strata_telemetry_pull.py --strict --json`.

| Lane | Local Mac / B550 port | User systemd unit | GPU & CPU affinity | Model & residency | Intended traffic |
| --- | --- | --- | --- | --- | --- |
| `b550-lane-a-phonon` | `127.0.0.1:18081` | `strata-qwen4.service` + `strata-qwen4-warm.timer` | GPU 1, cores `0-7 16-23` (`STRATA_HOST_CORE=first`) | `GSQ-RCO-IQ3_XXS` + `blk.40` MTP + BF16 vision (`10,240/10,240` resident) | Primary Phonon dictation (warmed 4,242-token system prefix) |
| `b550-lane-b-agents` | `127.0.0.1:18082` | `strata-qwen4-b.service` | GPU 0, cores `8-15 24-31` (`STRATA_HOST_CORE=last`) | `GSQ-RCO-IQ3_XXS` + `blk.40` MTP + BF16 vision (`10,240/10,240` resident) | Multimodal tool-calling, screenshots, agents, CCR fallback |

Both lanes run identical engine capabilities (`max_context: 524288`, `reasoning_entropy_stop: true`, `answer_room: false`, `reasoning_budget_tokens: 0`, `--vision --vram-elastic`, `dev_mode: true`, loopback-only `--no-api-key`, `model_name: "qwen4-35b-a3b-strata"`).

## What can be changed safely per request (no restart, zero blast radius)

- **Entropy-stop tuning (`reasoning_entropy_stop`):** Pass `false` to disable or pass a dict overriding `converge_bits`, `converge_window`, `min_tokens`, `wandering_bits`, `wandering_window`, or `repeat_threshold`.
- **Thinking mode toggle:** Pass `reasoning_effort` (`"xhigh"`, `"high"`, `"low"`, `"off"`) OR `chat_template_kwargs: {"enable_thinking": false}`. These two keys are mutually exclusive.
- **Sampling parameters:** Omit sampling keys to inherit the verbatim `Qwen/Qwen4-35B-A3B` thinking defaults (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`, pinned in `data/qwen4_model_card_standard.json`), or pass explicit per-request `temperature` / `top_p` / `top_k` / `min_p`.
- **Multimodal & tool calling:** Send `image_url` (`data:image/png;base64,...`) in `user` or `tool` messages alongside OpenAI `tools` and `tool_choice` on either lane (prefer `:18082` for multi-turn agent/vision bursts).
- **Live debugging (`dev_mode: true`, loopback only):** Send `X-Strata-Debug: 1` for `X-Strata-{Finish,Reused,Entropy-Reason,Draft-Accepted}` headers; query `GET /v1/debug/state` and `GET /v1/debug/requests?limit=N`; call `POST /v1/debug/reset-counters` for clean A/B runs.

## What can be changed via config + rolling restart

Always deploy and verify on **Lane B (`:18082`, GPU 0) first**, then rolling-deploy **Lane A (`:18081`, GPU 1)** and re-run `systemctl --user start strata-qwen4-warm.service` twice (cold populate + warm hit).

- **Python server updates (`terminal/serve/{server,prometheus}.py`):** Sync files to `/home/kearm/strata-entropy-stop-v0238/terminal/serve/` (no C++ recompile needed), back up originals, and rolling-restart.
- **Vision parameters (`"vision"` block):** Adjust `max_tokens` (within VRAM limits below), `elastic_mib`, `elastic_idle_s`, or switch `"gpu": false` for 0-VRAM CPU encoding (`~916 MB` RAM).
- **Lane labels (`"lane"` block) and systemd `Description=`:** Update metadata in `server-phonon-1808{1,2}.json` and `~/.config/systemd/user/strata-qwen4*.service.d/40-reconciled-v0238.conf` while keeping `"model_name": "qwen4-35b-a3b-strata"`.
- **Phonon prompt warmup:** Sync live Mac `~/Library/Application Support/Phonon/byok_prompt.txt` to `/home/kearm/strata-scratch/qwen4-35b/dictation-prompt.txt` and keep `warmup.py` aligned with Phonon's thinking-mode prefix and `"strata_prefix": {"messages": 1}`.

## What cannot be done (foot-guns and hard invariants)

1. **Do not set `reasoning_budget_tokens > 0` or `"answer_room": true`.** Hard token budgets truncate real reasoning mid-thought, and `scripts/check_model_card_standards.py` blocks non-zero defaults. Use `reasoning_entropy_stop: true` instead.
2. **Do not set `presence_penalty: 1.5` on thinking mode.** Thinking mode must keep `presence_penalty: 0.0` per `data/qwen4_model_card_standard.json` (enforced by `just quality`).
3. **Do not raise `--max-context` to `1048576` on a single 24 GiB RTX 3090 Ti.** At `--kv q4_0`, 10 QSA layers need `~7.45 GiB` of KV/RoPE/indexer pools at `1048576` versus `~3.65 GiB` at `524288`. Full `1M` leaves `< 0.75 GiB` free and collides with `10,240/10,240` expert residency, `blk.40` MTP (`694 MiB`), and `strata-vision` (`1,326 MiB`). Keep `--max-context 524288`.
4. **Do not raise `vision.max_tokens` toward `16384` without `--vram-elastic` (especially on GPU 1 `:18081`).** `strata-vision` uses `1,326 MiB` at `max_tokens: 1024`, but peaks at `3,264-3,674 MiB` at `16384`, which will OOM GPU 1 (`1,737 MiB` free while vision is loaded, `3,061 MiB` idle). Always keep `--vram-elastic` in engine `args` and `"elastic": true` in `"vision"`.
5. **Do not route heavy multi-turn agent or vision workloads to Lane A (`:18081`).** Both lanes have a 4-slot conversation cache (`conversation_cache_slots: 4`). Multi-turn traffic on `:18081` evicts Phonon's warmed `4,242`-token dictation prefix and regresses prefill from `~38 ms` back to `~2.65 s`. Send agent and vision workloads to Lane B (`:18082`).
6. **Do not mismatch `enable_thinking` between `warmup.py` and Phonon.** When `enable_thinking` is omitted, Qwen4's `chat_template.jinja` prepends `"Reasoning effort is set to ..."` at token 0. Sending `enable_thinking: false` in `warmup.py` while Phonon omits it breaks exact-prefix matching and causes `cache_n: 0` misses on every dictation request.
7. **Do not bind `0.0.0.0` with `--no-api-key` or `dev_mode: true`.** Per `AGENTS.md`, non-loopback binds require `--api-key` and must not expose unauthenticated `/v1/debug/*` routes. Keep both lanes bound to `127.0.0.1` and reach them from the Mac via `strata_b550_tunnel.sh` (which requires `-o ControlPath=none` to avoid `b550-access-master` mux churn).
8. **Do not rename `model_name` or remove `CPUAffinity` partitioning.** Clients expect `"qwen4-35b-a3b-strata"`, and removing `30-cpu-partition*.conf` (`0-7 16-23` vs `8-15 24-31`) causes dual-lane CPU pool contention.
9. **Do not compile `strata` on B550 without `STRATA_GEOMETRY=q4_lite` and the reconciled CUDA 13.2 fixes.** B550 has CUDA 13.2 `nvcc` without `cublasLt.h` (falling back to distro 12.4 `cublasLt.h`) plus GCC 15.2. Always build from reconciled `v0.2.38+` (which includes the `STRATA_CUBLASLT_MXFP8` header probe and `qsa_decode_attn.cu` `SWAP_XZ` fix) and verify `ldd` resolves `lib{cudart,cublas,cublasLt}.so.12` from `/usr/local/cuda-12.8/targets/x86_64-linux/lib`.
10. **Do not run GPU training jobs on B550 while the serving lanes are active.** Both RTX 3090 Ti cards run at `21.3-22.4 GiB / 24.5 GiB` (`87-91%`) when loaded. B550 is dedicated to serving; run training on cloud GPUs.

## Post-change verification command

Run from the main Mac after any config or server change:

```bash
curl -sf http://127.0.0.1:18081/health && echo ""
curl -sf http://127.0.0.1:18082/health && echo ""
python3 tools/strata_telemetry_pull.py \
  --endpoints http://127.0.0.1:18081,http://127.0.0.1:18082 \
  --state-file ~/.local/state/strata-telemetry/state.json \
  --jsonl ~/.local/state/strata-telemetry/events.jsonl \
  --strict --json
```

Expected: both `/health` calls return `"status": "ok"`, `"loaded": true`, `"images": true`, `"max_context": 524288`, and their expected `"lane"` block; `strata_telemetry_pull.py --strict` exits `0` with `fail: 0` and `10240/10240` expert residency on both lanes.
