#!/usr/bin/env python3
"""RCO expert-pruning search for Ornith-1.5-35B-A3B on B550."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ornith-rco")


def load_model(model_path: str, device: str = "cpu"):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    tc = config.text_config if hasattr(config, "text_config") else config

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cpu",
    )

    model.eval()
    if device != "cpu":
        model = model.to(device)
    return model, tc


def collect_routing_scores(
    model, tc, tokens: np.ndarray, device: str = "cpu", batch_size: int = 1
) -> dict[int, np.ndarray]:
    num_experts = tc.num_experts
    layers = model.model.layers
    moe_layers = [i for i, l in enumerate(layers) if hasattr(l.mlp, "experts")]
    log.info("MoE layers (%d): %s", len(moe_layers), moe_layers)

    scores = {i: [] for i in moe_layers}
    hooks = []

    def make_hook(layer_idx: int):
        def hook(module, input, output):
            # Router returns (logits, topk_scores, topk_indices); logits is (seq, num_experts)
            if isinstance(output, tuple) and len(output) >= 1:
                logits = output[0]
                if isinstance(logits, torch.Tensor) and logits.shape[-1] == num_experts:
                    scores[layer_idx].append(logits.detach().float().cpu().numpy())
            elif isinstance(output, torch.Tensor) and output.shape[-1] == num_experts:
                scores[layer_idx].append(output.detach().float().cpu().numpy())
        return hook

    for i in moe_layers:
        hooks.append(layers[i].mlp.gate.register_forward_hook(make_hook(i)))

    with torch.no_grad():
        for b in range(0, tokens.shape[0], batch_size):
            batch = torch.tensor(
                tokens[b : b + batch_size], dtype=torch.long, device=device
            )
            model(batch, use_cache=False)
            if (b // batch_size) % 8 == 0:
                log.info("batch %d/%d", b // batch_size + 1, (tokens.shape[0] + batch_size - 1) // batch_size)

    for h in hooks:
        h.remove()

    return {i: np.concatenate(s, axis=0) for i, s in scores.items() if s}


def expert_importance(scores: np.ndarray, top_k: int) -> np.ndarray:
    n_tokens, n_experts = scores.shape
    # Router uses softmax then top-k with renormalization
    exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    topk_indices = np.argpartition(probs, -top_k, axis=1)[:, -top_k:]
    topk_values = np.take_along_axis(probs, topk_indices, axis=1)
    topk_weights = topk_values / topk_values.sum(axis=1, keepdims=True)
    importance = np.zeros(n_experts)
    for k in range(top_k):
        np.add.at(importance, topk_indices[:, k], topk_weights[:, k])
    return importance


def select_mask(importance: np.ndarray, keep: int) -> list[int]:
    return sorted(np.argsort(importance)[-keep:].tolist())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--budgets", default="224,208,192")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=8192)
    args = parser.parse_args()

    tokens = np.load(args.tokens)
    if args.max_tokens and tokens.shape[0] * tokens.shape[1] > args.max_tokens:
        keep_rows = max(1, args.max_tokens // tokens.shape[1])
        tokens = tokens[:keep_rows]
    log.info("tokens shape: %s", tokens.shape)

    model, tc = load_model(args.model, args.device)
    log.info("model loaded: %d experts, top-%d, %d layers",
             tc.num_experts, tc.num_experts_per_tok, tc.num_hidden_layers)

    t0 = time.time()
    scores = collect_routing_scores(model, tc, tokens, args.device, args.batch_size)
    log.info("routing scores collected in %.1fs", time.time() - t0)

    budgets = [int(x) for x in args.budgets.split(",")]
    result: dict[str, Any] = {
        "schema": "ornith-rco-mask-v1",
        "model": args.model,
        "num_experts": tc.num_experts,
        "top_k": tc.num_experts_per_tok,
        "num_layers": len(scores),
        "tokens_used": int(tokens.shape[0] * tokens.shape[1]),
        "budgets": {},
    }

    for budget in budgets:
        masks = {}
        for layer_idx, layer_scores in sorted(scores.items()):
            imp = expert_importance(layer_scores, tc.num_experts_per_tok)
            masks[str(layer_idx)] = select_mask(imp, budget)
        result["budgets"][str(budget)] = {
            "keep_ids": masks,
            "pruned": tc.num_experts - budget,
            "reduction_pct": round(100 * (tc.num_experts - budget) / tc.num_experts, 2),
        }
        log.info("budget %d: %d pruned (%.1f%%)", budget,
                 tc.num_experts - budget,
                 100 * (tc.num_experts - budget) / tc.num_experts)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    log.info("mask written to %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
