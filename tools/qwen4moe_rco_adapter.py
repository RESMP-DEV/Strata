#!/usr/bin/env python3
"""Qwen4-35B-A3B topology adapter for the stock RCO expert-pruning search.

Qwen4-35B-A3B is released as ``Qwen4MoeForConditionalGeneration``, which breaks
two of the stock RCO pipeline's assumptions:

1. ``search.prune.get_moe_info`` reads ``model.config.num_hidden_layers``,
   ``num_experts`` and ``num_experts_per_tok`` at the top level. This release
   keeps every ``num_*`` under ``config.text_config``, so the top-level reads
   return nothing.
2. ``search.prune.install_wrappers`` reaches the MoE block at
   ``model.model.layers[l].mlp``. This release keeps the decoder stack one
   level deeper, at ``model.model.language_model.layers[l].mlp`` (the released
   checkpoint's weight keys are ``model.language_model.layers.N.mlp...``).

The MoE block itself already fits the stock ``MoEPruneWrapper``, so only these
two resolvers are replaced. ``evaluate_with_mask`` and ``remove_wrappers`` are
the stock functions, captured before any injection.

The pruning target is the routed experts only. The PLE n-gram table is 36% of
the checkpoint by bytes and is not a serving bottleneck, so it is neither
pruned nor quantized; only the routed experts change the expert-cache
residency that bounds decode.
"""

from __future__ import annotations

import sys
from pathlib import Path

RCO_ROOT = Path.home() / ".local" / "share" / "strata-tools" / "RCO"


def _import_stock():
    src = RCO_ROOT / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import search.prune as prune

    return prune


def resolve_layers(model):
    """Return the decoder-layer list across the ``language_model`` hop."""
    inner = getattr(model, "model", None)
    language_model = getattr(inner, "language_model", None) if inner is not None else None
    for candidate in (language_model, inner, model):
        layers = getattr(candidate, "layers", None)
        if layers is not None and len(layers) > 0:
            return layers
    raise RuntimeError("Qwen4-35B-A3B: no decoder layer list found")


def resolve_moe_counts(config):
    """Return (n_layers, n_experts, top_k) from a nested or flat config."""
    text = getattr(config, "text_config", None)
    if text is None:
        getter = getattr(config, "get_text_config", None)
        text = getter() if callable(getter) else None
    if text is None:
        text = config
    return (
        int(text.num_hidden_layers),
        int(text.num_experts),
        int(text.num_experts_per_tok),
    )


def install():
    """Patch the two resolvers on the stock module and return the originals."""
    prune = _import_stock()
    originals = {
        "get_moe_info": prune.get_moe_info,
        "install_wrappers": prune.install_wrappers,
    }

    def get_moe_info(model_):
        return resolve_moe_counts(model_.config)

    def install_wrappers(model_, n_layers, n_experts, shared_state):
        layers = resolve_layers(model_)
        return [
            prune.MoEPruneWrapper(layers[index].mlp, index, n_experts, shared_state)
            for index in range(n_layers)
        ]

    prune.get_moe_info = get_moe_info
    prune.install_wrappers = install_wrappers
    return originals


def restore(originals):
    prune = _import_stock()
    for name, value in originals.items():
        setattr(prune, name, value)
