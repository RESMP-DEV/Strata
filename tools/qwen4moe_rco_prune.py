#!/usr/bin/env python3
"""Run the stock RCO expert-pruning search on Qwen4-35B-A3B.

Three mechanical differences from the stock entry point:

1. The checkpoint declares ``transformers_version: 5.26.0.dev0`` and its
   weights are keyed for ``Qwen4MoeForConditionalGeneration``. Stock RCO loads
   through ``AutoModelForCausalLM``, which maps this config to the text-only
   ``Qwen4MoeForCausalLM`` and therefore drops the ``language_model`` prefix.
   ``models.load_model`` is replaced so the wrapper class is used.
2. The PLE n-gram embedding is stored as 128 shards of (1250028, 128) that
   concatenate exactly to (160003584, 128); the model expects one tensor. Every
   other key matches the checkpoint 1307/1308.
3. Stock RCO reads MoE counts at the top level and reaches blocks at
   ``model.model.layers[l].mlp``. This release keeps counts under
   ``text_config`` and the stack at ``model.model.language_model.layers``.

Ordering matters: ``rco_search_prune`` binds ``get_moe_info`` at import and
``models.load_model`` is looked up there too, so both are patched before the
entry module is imported.

The pruning target is the routed experts only. The n-gram table is 41 GiB of
the 105.8 GiB checkpoint and is not a serving bottleneck, so it is loaded but
never pruned.

This runs on the CUDA compute host. The model is 105.8 GiB and does not fit in
48 GiB of VRAM, so placement goes through accelerate with an explicit
``max_memory`` and a wired ``offload_folder``.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import qwen4moe_rco_adapter as adapter  # noqa: E402

RCO_SRC = adapter.RCO_ROOT / "src"
for _path in (adapter.RCO_ROOT, RCO_SRC):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
if str(RCO_SRC) not in sys.path:
    sys.path.insert(0, str(RCO_SRC))

# Host RAM accelerate may plan for. Without an explicit "cpu" entry the
# n-gram parameter is offloaded to disk, and its offload hook then tries to
# materialize 38.15 GiB on one 23.55 GiB GPU.
MAX_MEMORY_CPU_GIB = 80
INT8_EXPERTS = False
RELEASE_PAGE_CACHE = True

NGRAM_KEY = (
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
)


def _release_page_cache(path: Path) -> None:
    if not RELEASE_PAGE_CACHE or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError as error:
        print(
            f"warning: failed to release page cache for {path}: {error}",
            file=sys.stderr,
            flush=True,
        )


def _ngram_shards(root: Path) -> list[tuple[int, Path, str]]:
    found: list[tuple[int, Path, str]] = []
    for name in sorted(os.listdir(root)):
        if not name.endswith(".safetensors"):
            continue
        path = root / name
        with path.open("rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_len))
        for tensor_name in header:
            if ".ngram_embedding.shard_" in tensor_name:
                index = int(tensor_name.rsplit("shard_", 1)[1].split(".", 1)[0])
                found.append((index, path, tensor_name))
    found.sort(key=lambda item: item[0])
    return found


def _fill_ngram(root: Path, target: torch.Tensor) -> None:
    """Stream the 128 n-gram shards straight into the model parameter.

    Assembling the table with ``torch.cat`` held every shard plus the
    concatenated copy at once, about 82 GiB of CPU RAM on top of an
    already-loaded 105.8 GiB model. Copying shard by shard keeps the peak at
    one shard, about 320 MiB.
    """
    from safetensors import safe_open

    shards = _ngram_shards(root)
    if not shards:
        raise RuntimeError(f"no n-gram shards found under {root}")
    rows_total = int(target.shape[0])
    offset = 0
    with torch.no_grad():
        for index, path, tensor_name in shards:
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                piece = handle.get_tensor(tensor_name)
            rows = int(piece.shape[0])
            if offset + rows > rows_total:
                raise RuntimeError(
                    f"n-gram shard {index} overflows the table: "
                    f"{offset + rows} > {rows_total}"
                )
            target[offset : offset + rows].copy_(piece)
            offset += rows
            del piece
            _release_page_cache(path)
    if offset != rows_total:
        raise RuntimeError(
            f"n-gram table incomplete: filled {offset} of {rows_total} rows"
        )


def _install_chunked_metrics():
    """Chunk RCO's reference cache and KL reference copies over the sequence.

    Stock code builds an fp32 log-softmax over the full 248k vocabulary in one
    shot, and moves the whole fp16 reference cache to the GPU before chunking.
    At batch size 2 that is about 9.5 GiB per batch on top of resident weights,
    more than a 24 GiB card holding 17 GiB of weights can spare. The KL is a
    sum over tokens, so chunking it is exact.
    """
    import logging

    import search.prune as prune
    import torch.nn.functional as F

    from common import get_input_device
    from metrics import compute_kl_loss as stock_kl

    log = logging.getLogger(__name__)
    chunk_tokens = 128

    @torch.no_grad()
    def compute_reference_log_probs(model, calibration_data, batch_size=4):
        log.info("Computing reference log-probabilities (chunked)...")
        device = get_input_device(model)
        ref_log_probs = []
        n = calibration_data.size(0)
        for i in range(0, n, batch_size):
            batch = calibration_data[i:i + batch_size].to(device)
            logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :]
            pieces = []
            for start in range(0, logits.shape[1], chunk_tokens):
                piece = logits[:, start:start + chunk_tokens, :]
                pieces.append(F.log_softmax(piece.float(), dim=-1).half().cpu())
            ref_log_probs.append(torch.cat(pieces, dim=1))
        total_tokens = sum(lp.numel() // lp.size(-1) for lp in ref_log_probs)
        mem_mb = sum(lp.nbytes for lp in ref_log_probs) / 1e6
        log.info(
            f"Cached reference log-probs: {len(ref_log_probs)} batches, "
            f"{total_tokens} tokens, {mem_mb:.0f} MB"
        )
        return ref_log_probs

    def compute_kl_loss(model, input_ids, ref_log_probs, mask=None, topk=0):
        outputs = model(input_ids=input_ids, use_cache=False)
        logits = outputs.logits[:, :-1, :].contiguous()
        shift_mask = None
        if mask is not None:
            shift_mask = mask[:, 1:].contiguous().float().to(logits.device)

        B, T, V = logits.shape
        chunk = 128
        total_kl = 0.0
        total_tokens = 0.0

        for t in range(0, T, chunk):
            te = min(t + chunk, T)
            model_lp = F.log_softmax(logits[:, t:te, :].float(), dim=-1)
            rp = ref_log_probs[:, t:te, :].to(logits.device)

            if topk > 0 and topk < V:
                _, tk_idx = rp.topk(topk, dim=-1)
                rp_k = rp.gather(-1, tk_idx)
                mp_k = model_lp.gather(-1, tk_idx)
                rp_k_norm = rp_k - rp_k.logsumexp(dim=-1, keepdim=True)
                kl = (rp_k_norm.exp() * (rp_k_norm - mp_k)).sum(dim=-1)
            else:
                kl = (rp.exp() * (rp - model_lp)).sum(dim=-1)

            if shift_mask is not None:
                m_chunk = shift_mask[:, t:te]
                total_kl = total_kl + (kl * m_chunk).sum()
                total_tokens = total_tokens + m_chunk.sum()
            else:
                total_kl = total_kl + kl.sum()
                total_tokens = total_tokens + kl.numel()

        if isinstance(total_tokens, torch.Tensor):
            total_tokens = total_tokens.clamp(min=1)
        elif total_tokens < 1:
            total_tokens = 1
        return total_kl / total_tokens

    from search.prune import apply_hard_pruning_mask, remove_hooks

    def evaluate_with_mask(model, prune_mask, cal_data, ref_log_probs,
                           ref_masks, batch_size=4):
        """Chunked KL of a discrete mask, same value as stock.

        Stock materializes fp32 logits, fp32 log-softmax, the fp32 reference
        and its exponential for the whole batch at once, about 20 GiB at batch
        size 2 over a 248k vocabulary.
        """
        hooks = apply_hard_pruning_mask(model, prune_mask)
        device = get_input_device(model)
        total_kl = 0.0
        n_answer_tok = 0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            for i in range(0, cal_data.size(0), batch_size):
                batch = cal_data[i:i + batch_size].to(device)
                bi = i // batch_size
                bi = min(bi, len(ref_log_probs) - 1)
                m_all = ref_masks[bi][:, 1:].to(device)
                with torch.no_grad():
                    logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :]
                seq = logits.shape[1]
                for t in range(0, seq, chunk_tokens):
                    te = min(t + chunk_tokens, seq)
                    q_lp = F.log_softmax(logits[:, t:te, :].float(), dim=-1)
                    r_lp = ref_log_probs[bi][:, t:te, :].to(device).float()
                    kl = (r_lp.exp() * (r_lp - q_lp)).sum(dim=-1)
                    m = m_all[:, t:te]
                    total_kl += (kl * m).sum().item()
                    n_answer_tok += m.sum().item()
        finally:
            remove_hooks(hooks)
        return total_kl / max(n_answer_tok, 1)

    prune._compute_reference_log_probs = compute_reference_log_probs
    prune.compute_kl_loss = compute_kl_loss
    prune.evaluate_with_mask = evaluate_with_mask
    import metrics
    import rco_search_prune

    metrics.compute_kl_loss = compute_kl_loss
    metrics.compute_reference_log_probs = compute_reference_log_probs
    rco_search_prune.evaluate_with_mask = evaluate_with_mask
    log.info("chunked metrics installed (stock KL kept at %s)", stock_kl.__name__)


def _force_cpu_main_device():
    """Dispatch with main_device="cpu" so host-RAM modules stay resident.

    With a GPU main device, accelerate extracts every ``"cpu"`` module into an
    offload state_dict and sets its execution device to the GPU
    (big_modeling.py:386-401). The 38.15 GiB n-gram table is then materialized
    on a 23.55 GiB card at forward time. main_device="cpu" keeps those weights
    resident on host RAM, executes them there, and leaves the GPU modules on
    their own devices.
    """
    import accelerate
    import transformers.integrations.accelerate as integration

    original = integration.dispatch_model

    def dispatch_model(model, device_map, **kwargs):
        kwargs.setdefault("main_device", "cpu")
        print(f"dispatch_model main_device={kwargs['main_device']}", flush=True)
        return original(model, device_map, **kwargs)

    integration.dispatch_model = dispatch_model
    accelerate.dispatch_model = dispatch_model
    return original


def _build_device_map(root, gpu_budget_gib, cpu_budget_gib, int8_experts=False):
    """Deterministic device map with no disk offload.

    accelerate's ``auto`` planner fills whichever device has the most free
    space, so the 38.15 GiB n-gram table went to host RAM first and the
    remaining decoder layers spilled to disk. That disk copy is materialized
    onto the module's GPU at forward time, which cannot hold 38.15 GiB on a
    23.55 GiB card. Placing units explicitly keeps the n-gram on host RAM and
    the routed experts on the GPUs.
    """
    from accelerate import init_empty_weights
    from accelerate.utils import check_device_map
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

    config = AutoConfig.from_pretrained(root, trust_remote_code=True)
    with init_empty_weights():
        meta = Qwen4MoeForConditionalGeneration(config)

    sizes = {
        name: param.numel() * param.element_size()
        for name, param in meta.named_parameters()
    }
    if int8_experts:
        # routed experts are stored as int8 after the swap below
        for name in sizes:
            if ".mlp.experts." in name:
                sizes[name] = sizes[name] // 2
    units: dict[str, int] = {}
    for name, nbytes in sizes.items():
        parts = name.split(".")
        if name.startswith("model.language_model.layers."):
            unit = ".".join(parts[:4])
        else:
            unit = ".".join(parts[:3])
            if unit.endswith((".weight", ".bias")):
                unit = unit.rsplit(".", 1)[0]
        units[unit] = units.get(unit, 0) + nbytes

    gib = 2**30
    free = {
        0: gpu_budget_gib * gib,
        1: gpu_budget_gib * gib,
        "cpu": cpu_budget_gib * gib,
    }
    plan: dict[str, int | str] = {}
    layer_prefix = "model.language_model.layers."
    ordered = sorted(
        (unit for unit in units if not unit.startswith(layer_prefix)),
        key=lambda unit: -units[unit],
    ) + sorted(
        (unit for unit in units if unit.startswith(layer_prefix)),
        key=lambda unit: -units[unit],
    )
    for unit in ordered:
        for device in (0, 1, "cpu"):
            if free[device] >= units[unit]:
                free[device] -= units[unit]
                plan[unit] = device
                break
        else:
            raise RuntimeError(
                f"unit {unit} ({units[unit] / gib:.2f} GiB) fits nowhere in "
                f"gpu {gpu_budget_gib} GiB x2 + cpu {cpu_budget_gib} GiB"
            )
    check_device_map(meta, plan)
    used = {
        device: budget - free[device]
        for device, budget in (
            (0, gpu_budget_gib * gib),
            (1, gpu_budget_gib * gib),
            ("cpu", cpu_budget_gib * gib),
        )
    }
    print(
        "device map used: "
        + ", ".join(f"{device}={nbytes / gib:.2f}GiB" for device, nbytes in used.items()),
        flush=True,
    )
    print(
        "n-gram layer -> "
        + str(plan.get("model.language_model.layers.1")),
        flush=True,
    )
    return plan


def _keep_checkpointing_alive(model):
    """Re-assert training=True on every forward.

    RCO's optimize() calls model.eval() after the checkpointing flag is set,
    which resets training=False on every decoder layer, and
    GradientCheckpointingLayer only checkpoints in training mode
    (modeling_layers.py:96). A forward pre-hook restores the flag after any
    eval() call, so checkpointing fires for the search's forward and backward.
    """

    def pre_hook(module, args, kwargs=None):
        for decoder_layer in model.model.language_model.layers:
            decoder_layer.training = True

    model.register_forward_pre_hook(pre_hook, with_kwargs=True)


def _install_int8_experts(model):
    """Store routed experts as per-expert int8 and materialize bf16 per layer.

    In BF16 the routed experts are 61.5 GiB of the 105.8 GiB checkpoint, which
    forces about 19 of 40 decoder layers onto host RAM. On this host the CPU
    backward then costs about 25 minutes per sample, because Zen 3 has no
    native bf16 matmul. At int8 the experts are 30.75 GiB, so every layer fits
    in VRAM and the search runs on the GPUs. Weights are dequantized per layer
    inside the fused expert forward, so the math is unchanged apart from the
    int8 rounding.
    """
    import transformers.integrations.moe as moe

    for layer in model.model.language_model.layers:
        experts = getattr(getattr(layer, "mlp", None), "experts", None)
        if experts is None:
            continue
        for name in ("gate_up_proj", "down_proj"):
            param = getattr(experts, name, None)
            if not isinstance(param, torch.nn.Parameter) or param.numel() == 0:
                continue
            weight = param.data
            scale = weight.abs().amax(dim=tuple(range(1, weight.dim())))
            scale = scale.clamp_min(1e-8).div_(127.0).to(torch.bfloat16)
            shape = (scale.shape[0],) + (1,) * (weight.dim() - 1)
            quant = torch.round(weight / scale.view(shape)).clamp_(-127, 127).to(torch.int8)
            object.__setattr__(experts, name + "_q", quant)
            object.__setattr__(experts, name + "_scale", scale.view(shape))
            param.data = torch.empty((0,), dtype=torch.bfloat16)
        object.__setattr__(experts, "_int8", True)

    original = moe.grouped_mm_experts_forward

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if not getattr(self, "_int8", False):
            return original(self, hidden_states, top_k_index, top_k_weights)
        gate_up = self.gate_up_proj_q.to(torch.bfloat16) * self.gate_up_proj_scale
        down = self.down_proj_q.to(torch.bfloat16) * self.down_proj_scale
        object.__setattr__(self, "gate_up_proj", gate_up)
        object.__setattr__(self, "down_proj", down)
        try:
            return original(self, hidden_states, top_k_index, top_k_weights)
        finally:
            self.__dict__.pop("gate_up_proj", None)
            self.__dict__.pop("down_proj", None)

    moe.grouped_mm_experts_forward = forward
    print("int8 experts installed for", len(model.model.language_model.layers), "layers", flush=True)


def _set_execution_device(module, device):
    for sub in module.modules():
        hook = getattr(sub, "_hf_hook", None)
        if hook is not None:
            hook.execution_device = device


def _promote_layers_to_gpu(model):
    """Move host-RAM decoder layers onto the GPUs after the int8 swap.

    The load has to use BF16-sized placement because the checkpoint
    materializes in BF16 before the experts are quantized, which leaves about
    half of the decoder stack on host RAM. Once the experts are int8 the
    layers are roughly 1.09 GiB each and the freed VRAM can hold almost all of
    them, which is what takes the backward off the CPU.
    """
    free = {0: torch.cuda.mem_get_info(0)[0], 1: torch.cuda.mem_get_info(1)[0]}
    moved = 0
    for layer in model.model.language_model.layers:
        hook = getattr(layer, "_hf_hook", None)
        device = getattr(hook, "execution_device", None) if hook is not None else None
        if device is not None and str(device).startswith("cuda"):
            continue
        target = max(free, key=lambda index: free[index])
        nbytes = sum(p.numel() * p.element_size() for p in layer.parameters())
        nbytes += sum(b.numel() * b.element_size() for b in layer.buffers())
        if nbytes > free[target] - (1 << 30):
            continue
        name = f"cuda:{target}"
        layer.to(name)
        _set_execution_device(layer, name)
        free[target] -= nbytes
        moved += 1
    print(
        f"promoted {moved} layers to GPU; free "
        f"0={free[0] / 2**30:.2f}GiB 1={free[1] / 2**30:.2f}GiB",
        flush=True,
    )


STREAM_LAYERS = False
AUTO_STREAM = False


def _stream_disk_modules_to_gpu():
    """Route disk-offloaded decoder layers to the GPUs.

    With main_device="cpu" accelerate keeps host modules resident (which the
    38 GiB n-gram needs) but gives "disk" modules the CPU as their execution
    device, so streamed layers would compute on the CPU. Rewriting the
    execution device for offloaded modules to alternate GPUs gives real
    layer-wise streaming: one layer resident on the card at a time, weights
    read from SSD per forward and freed after it.
    """
    import accelerate.big_modeling as big_modeling

    original = big_modeling.attach_align_device_hook_on_blocks

    def attach(module, execution_device=None, offload=False, **kwargs):
        if isinstance(execution_device, dict) and isinstance(offload, dict):
            routed = dict(execution_device)
            index = 0
            for name, is_offloaded in offload.items():
                if is_offloaded:
                    routed[name] = f"cuda:{index % 2}"
                    index += 1
            execution_device = routed
        return original(module, execution_device=execution_device, offload=offload, **kwargs)

    big_modeling.attach_align_device_hook_on_blocks = attach
    print("disk modules will stream to the GPUs", flush=True)


def _build_streaming_map(root, gpu_budget_gib):
    """Map: non-layer modules resident on GPU 0, layer 1 and its n-gram on host
    RAM, every other decoder layer on disk for per-forward streaming."""
    from accelerate import init_empty_weights
    from accelerate.utils import check_device_map
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

    config = AutoConfig.from_pretrained(root, trust_remote_code=True)
    with init_empty_weights():
        meta = Qwen4MoeForConditionalGeneration(config)

    sizes = {
        name: param.numel() * param.element_size()
        for name, param in meta.named_parameters()
    }
    units: dict[str, int] = {}
    for name, nbytes in sizes.items():
        parts = name.split(".")
        if name.startswith("model.language_model.layers."):
            unit = ".".join(parts[:4])
        else:
            unit = ".".join(parts[:3])
            if unit.endswith((".weight", ".bias")):
                unit = unit.rsplit(".", 1)[0]
        units[unit] = units.get(unit, 0) + nbytes

    gib = 2**30
    free = gpu_budget_gib * gib
    plan: dict[str, str] = {}
    # The output path has to sit on the GPU: a CPU lm_head puts the logits on
    # the host and breaks the loss against a GPU-scale tensor.
    priority = ["lm_head", "model.language_model.norm"]
    ordered = [unit for unit in priority if unit in units]
    ordered += [
        unit
        for unit in sorted(units, key=lambda item: -units[item])
        if unit not in priority
    ]
    for unit in ordered:
        if unit == "model.language_model.layers.1":
            plan[unit] = "cpu"
        elif unit.startswith("model.language_model.layers."):
            plan[unit] = "disk"
        elif units[unit] <= free:
            plan[unit] = 0
            free -= units[unit]
        else:
            plan[unit] = "cpu"
    check_device_map(meta, plan)
    streamed = sum(1 for unit, device in plan.items() if device == "disk")
    print(
        f"streaming map: {streamed} layers on disk, "
        f"resident GPU0 {gpu_budget_gib - free / gib:.2f}GiB, "
        f"layer1/n-gram on host RAM",
        flush=True,
    )
    return plan


def _move_to(value, device):
    """Move tensors inside nested args/kwargs, including position_embeddings."""
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_to(item, device) for item in value)
    if isinstance(value, list):
        return [_move_to(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _move_to(item, device) for key, item in value.items()}
    return value


def _ensure_grad(value):
    """Give a floating tensor a grad-requiring clone, else pass it through.

    Reentrant checkpoint needs at least one input that requires grad. RCO
    freezes the whole model, so the first streamed layer's input does not.
    Only floating tensors are cloned; integer ids and boolean masks are left
    alone so their dtypes stay exact.
    """
    if not torch.is_tensor(value) or not torch.is_floating_point(value):
        return value
    if value.requires_grad:
        return value
    return value.detach().clone().requires_grad_(True)


def _install_checkpoint_streaming(model, root, plan):
    """Stream each disk-mapped decoder layer from the checkpoint and checkpoint it.

    Freeing weights in a post-forward hook is not enough once autograd is on:
    the graph keeps every weight used in a matmul so it can compute grad_input,
    so 40 layers of 1.6 GiB accumulate and the run OOMs at the first gradient
    step. Wrapping the layer forward in torch.utils.checkpoint with the load
    inside the checkpointed function makes the backward recompute one layer at
    a time, reload it, and free it again.
    """
    import json

    import torch.utils.checkpoint as checkpoint_mod
    from accelerate.hooks import remove_hook_from_module
    from safetensors import safe_open

    root = Path(root)
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    owners: dict[str, tuple[torch.nn.Module, str]] = {}
    for module_name, module in model.named_modules():
        for pname, _param in module.named_parameters(recurse=False):
            full = f"{module_name}.{pname}" if module_name else pname
            owners[full] = (module, pname)

    layers = model.model.language_model.layers
    installed = 0
    for index, layer in enumerate(layers):
        unit = f"model.language_model.layers.{index}"
        if plan.get(unit) != "disk":
            continue
        device = "cuda:0"
        remove_hook_from_module(layer, recurse=True)
        pairs = []
        for name, (owner, pname) in owners.items():
            if name.startswith(unit + "."):
                pairs.append((owner, pname, name, tuple(owner._parameters[pname].shape)))
        if not pairs:
            raise RuntimeError(f"no parameters found for {unit}")
        by_shard: dict[str, list[tuple[torch.nn.Module, str, str, tuple[int, ...]]]] = {}
        for owner, pname, full, expected in pairs:
            by_shard.setdefault(weight_map[full], []).append((owner, pname, full, expected))
        shard_paths = tuple(root / shard for shard in by_shard)
        original_forward = getattr(type(layer).forward, "__wrapped__", type(layer).forward)

        def load(_pairs=pairs, _by_shard=by_shard, _root=root, _device=device):
            for shard, shard_pairs in _by_shard.items():
                with safe_open(str(_root / shard), framework="pt", device="cpu") as handle:
                    for owner, pname, full, expected in shard_pairs:
                        tensor = handle.get_tensor(full)
                        if tuple(tensor.shape) != expected:
                            raise RuntimeError(
                                f"streamed weight {full} shape {tuple(tensor.shape)} "
                                f"does not match module shape {expected}"
                            )
                        if not bool(torch.isfinite(tensor).all()):
                            raise RuntimeError(f"streamed weight {full} is non-finite")
                        owner._parameters[pname] = torch.nn.Parameter(
                            tensor.to(_device), requires_grad=False
                        )
            for owner, pname, full, _expected in _pairs:
                if pname not in owner._parameters or owner._parameters[pname].is_meta:
                    raise RuntimeError(f"streamed weight {full} stayed on meta")

        def free(_pairs=pairs):
            for owner, pname, _full, _expected in _pairs:
                owner._parameters[pname] = torch.nn.Parameter(
                    torch.empty((0,), dtype=torch.bfloat16), requires_grad=False
                )

        def streamed_forward(*args, _layer=layer, _of=original_forward, _load=load,
                             _free=free, _device=device,
                             _shard_paths=shard_paths, **kwargs):
            def run(*a, _kwargs=kwargs, **k):
                # RCO freezes every weight (prune.py: model.requires_grad_(False)),
                # so the first streamed layer's input carries no grad. Reentrant
                # checkpoint requires at least one input that requires grad, so
                # force it on a detached clone for floating tensors only. The
                # gradient reaching alpha flows through the STE masks inside the
                # MoE blocks, not through this clone, so nothing is lost.
                a = tuple(
                    _ensure_grad(_move_to(item, _device)) for item in a
                )
                k = {
                    key: _move_to(value, _device)
                    for key, value in {**_kwargs, **k}.items()
                }
                target = torch.device(_device)
                for buffer in _layer.buffers():
                    if not buffer.is_meta and buffer.device != target:
                        buffer.data = buffer.data.to(target)
                _load()
                try:
                    return _of(_layer, *a, **k)
                finally:
                    _free()
                    for shard_path in _shard_paths:
                        _release_page_cache(shard_path)

            if torch.is_grad_enabled():
                # use_reentrant=True: the non-reentrant implementation compares the
                # tensors saved during the forward against those saved during the
                # recompute. The MoE block saves a data-dependent number of
                # tensors, because its expert loop runs once per expert that
                # received at least one token, so a single token flipping between
                # experts changes the saved-tensor count and the comparison fails.
                # The reentrant implementation builds the backward graph entirely
                # from the recomputation instead, so forward and recompute cannot
                # disagree, and it performs no saved-tensor bookkeeping at all.
                # Reentrant checkpoint takes positional inputs only, so the
                # layer's keyword arguments travel through the closure above
                # instead of through checkpoint's own kwargs.
                # The grad-forcing clone has to be applied here, to the args
                # checkpoint actually validates, and not only inside run().
                grad_args = tuple(_ensure_grad(item) for item in args)
                return checkpoint_mod.checkpoint(
                    run, *grad_args, use_reentrant=True
                )
            return run(*args, **kwargs)

        layer.forward = streamed_forward
        installed += 1

    # Reentrant checkpoint runs torch.autograd.backward once per layer inside its
    # own backward. RCO shares one STE mask tensor across every MoE block, so each
    # layer's inner backward traverses the same alpha -> ste_keep subgraph and the
    # engine frees it after the first layer, raising "Trying to backward through
    # the graph a second time". Retaining the graph is the correct semantics here:
    # the shared part is only the alpha -> ste_keep path, which is small, while the
    # large per-layer weight tensors are still released by each checkpoint.
    import torch.autograd as autograd_module

    if not getattr(autograd_module.backward, "_rco_retains_graph", False):
        stock_backward = autograd_module.backward

        def backward_retaining_graph(*args, **kwargs):
            # Tensor.backward() forwards retain_graph positionally as the third
            # argument, and the default is None (treated as False). Force it True
            # in both positions: the outer loss.backward() frees nodes as it
            # goes, and a later layer's inner backward still needs the shared
            # alpha -> ste_keep path that the outer pass would otherwise release.
            if len(args) >= 3:
                if not args[2]:
                    args = (*args[:2], True, *args[3:])
            else:
                kwargs["retain_graph"] = True
            return stock_backward(*args, **kwargs)

        backward_retaining_graph._rco_retains_graph = True
        autograd_module.backward = backward_retaining_graph

    print(f"checkpointed streaming installed on {installed} layers", flush=True)
    return installed


def _load_model(model_path, dtype="bfloat16", device_map="balanced",
                max_memory=None, offload_folder=None):
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

    root = Path(model_path)
    config = AutoConfig.from_pretrained(root, trust_remote_code=True)
    if AUTO_STREAM:
        max_memory = {
            0: "19GiB",
            1: "19GiB",
            "cpu": "45GiB",
            "disk": "200GiB",
        }
        _force_cpu_main_device()
        _stream_disk_modules_to_gpu()
        offload_folder = offload_folder or "/home/kearm/rco-offload"
        model = Qwen4MoeForConditionalGeneration.from_pretrained(
            root,
            config=config,
            torch_dtype=getattr(torch, dtype),
            device_map="auto",
            max_memory=max_memory,
            offload_folder=offload_folder,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            use_kernels=False,
        )
        print("auto-stream map:", model.hf_device_map, flush=True)
        model.config.use_cache = False
        model.eval()
        if INT8_EXPERTS:
            _install_int8_experts(model)
            _promote_layers_to_gpu(model)
        object.__setattr__(
            model.model, "layers", model.model.language_model.layers
        )
        target = dict(model.named_parameters())[NGRAM_KEY]
        if target.is_meta:
            from accelerate.utils import set_module_tensor_to_device

            set_module_tensor_to_device(
                model, NGRAM_KEY, "cpu",
                value=torch.empty(tuple(target.shape), dtype=target.dtype),
            )
            target = dict(model.named_parameters())[NGRAM_KEY]
        _fill_ngram(root, target)
        print("model loaded; n-gram table assembled", flush=True)
        return model
    if device_map in (None, "single"):
        plan = None
    else:
        gpu_budget = 22
        if isinstance(max_memory, dict):
            for key, value in max_memory.items():
                if isinstance(key, int):
                    gpu_budget = int(str(value).lower().rstrip("gib"))
                    break
        plan = (
            _build_streaming_map(root, gpu_budget)
            if STREAM_LAYERS
            else _build_device_map(root, gpu_budget, MAX_MEMORY_CPU_GIB)
        )
        max_memory = None
        _force_cpu_main_device()
        if STREAM_LAYERS:
            _stream_disk_modules_to_gpu()
            offload_folder = offload_folder or "/home/kearm/strata-scratch/rco-offload"
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        root,
        config=config,
        torch_dtype=getattr(torch, dtype),
        device_map=plan,
        max_memory=max_memory,
        offload_folder=offload_folder,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        use_kernels=False,
    )
    if INT8_EXPERTS:
        _install_int8_experts(model)
        _promote_layers_to_gpu(model)
    model.config.use_cache = False
    model.eval()
    if STREAM_LAYERS and device_map not in (None, "single"):
        _install_checkpoint_streaming(model, root, plan)
    if device_map not in (None, "single") and not STREAM_LAYERS:
        # The stock search runs its KL with autograd on, which retains about
        # 6 GiB of MoE and linear-attention activations per 1024-token batch
        # on top of resident weights. GradientCheckpointingLayer only
        # checkpoints when the layer is in training mode, and this model has
        # no dropout, so flipping the flag costs only the recomputation.
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        for layer in model.model.language_model.layers:
            layer.training = True
        _keep_checkpointing_alive(model)
    # Stock RCO reaches blocks at ``model.model.layers[l].mlp`` in four places
    # (install_wrappers, compute_frequency, compute_router_scores and the
    # block lookup). This release keeps the stack one level deeper at
    # ``model.model.language_model.layers``. One alias fixes all four without
    # touching RCO. ``object.__setattr__`` keeps it out of the module registry,
    # so it does not duplicate parameters in state_dict().
    object.__setattr__(
        model.model, "layers", model.model.language_model.layers
    )
    target = dict(model.named_parameters())[NGRAM_KEY]
    if target.device.type not in ("cpu", "meta"):
        raise RuntimeError(
            f"n-gram parameter landed on {target.device}, which cannot hold "
            f"{tuple(target.shape)}; keep it on cpu with --max-memory-cpu"
        )
    if target.is_meta:
        from accelerate.utils import set_module_tensor_to_device

        set_module_tensor_to_device(
            model,
            NGRAM_KEY,
            "cpu",
            value=torch.empty(tuple(target.shape), dtype=target.dtype),
        )
        target = dict(model.named_parameters())[NGRAM_KEY]
    _fill_ngram(root, target)
    print("model loaded; n-gram table assembled", flush=True)
    return model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="/home/kearm/models/Qwen_Qwen4-35B-A3B-BF16",
        help="Path to the BF16 HF checkpoint directory.",
    )
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--sparsity", type=float, default=0.25)
    parser.add_argument("--n-steps", type=int, default=2)
    parser.add_argument("--calibration-samples", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Accelerate device map. 'auto' spreads the 105.8 GiB model over "
        "the visible CUDA devices and host RAM; 'single' loads on CPU and "
        "moves to cuda:0.",
    )
    parser.add_argument(
        "--max-memory-per-gpu",
        type=int,
        default=None,
        help="GiB of each visible GPU accelerate may plan for. Leave unset to "
        "let accelerate read free VRAM, which is wrong while serving lanes "
        "hold the GPUs.",
    )
    parser.add_argument(
        "--max-memory-cpu",
        type=int,
        default=80,
        help="GiB of host RAM accelerate may plan for, so the 38.15 GiB "
        "n-gram parameter stays on CPU instead of disk offload.",
    )
    parser.add_argument(
        "--n-gumbel-samples",
        type=int,
        default=4,
        help="Gumbel samples per step; each is a forward and backward pass.",
    )
    parser.add_argument("--kl-topk", type=int, default=20)
    parser.add_argument(
        "--int8-experts",
        action="store_true",
        help="Store routed experts as per-expert int8 so all layers fit in VRAM.",
    )
    parser.add_argument(
        "--stream-layers",
        action="store_true",
        help="Stream every decoder layer from SSD per forward instead of "
        "keeping the model resident in VRAM and host RAM.",
    )
    parser.add_argument(
        "--auto-stream",
        action="store_true",
        help="Let transformers build the map with a disk budget so it writes "
        "the offload index itself during load.",
    )
    parser.add_argument(
        "--no-release-page-cache",
        action="store_true",
        help="Leave streamed checkpoint pages in the host page cache after "
        "release instead of discarding them.",
    )
    parser.add_argument(
        "--calibration-seq-length",
        type=int,
        default=None,
        help="Override RCO calibration sequence length (forwarded only when set).",
    )
    parser.add_argument("--save-mask", default=None)
    parser.add_argument("--save-json", default=None)
    parser.add_argument("--offload-folder", default=None)
    args = parser.parse_args()

    global MAX_MEMORY_CPU_GIB, INT8_EXPERTS, STREAM_LAYERS, AUTO_STREAM
    global RELEASE_PAGE_CACHE
    MAX_MEMORY_CPU_GIB = args.max_memory_cpu
    INT8_EXPERTS = bool(args.int8_experts)
    STREAM_LAYERS = bool(args.stream_layers)
    AUTO_STREAM = bool(args.auto_stream)
    RELEASE_PAGE_CACHE = not args.no_release_page_cache

    import models

    models.load_model = _load_model

    import rco_search_prune

    _install_chunked_metrics()
    originals = adapter.install()
    entry_get_moe_info = rco_search_prune.get_moe_info
    rco_search_prune.get_moe_info = lambda model: adapter.resolve_moe_counts(
        model.config
    )
    try:
        return rco_search_prune.main(
            [
                "--model", args.model,
                "--calibration-data", args.calibration,
                "--sparsity", str(args.sparsity),
                "--n-steps", str(args.n_steps),
                "--calibration-samples", str(args.calibration_samples),
                "--batch-size", str(args.batch_size),
                "--device-map", args.device_map,
                *(
                    ["--max-memory-per-gpu", str(args.max_memory_per_gpu)]
                    if args.max_memory_per_gpu
                    else []
                ),
                *(["--offload-folder", args.offload_folder] if args.offload_folder else []),
                *(
                    ["--calibration-seq-length", str(args.calibration_seq_length)]
                    if args.calibration_seq_length is not None
                    else []
                ),
                "--n-gumbel-samples", str(args.n_gumbel_samples),
                "--kl-topk", str(args.kl_topk),
                *(["--save-mask", args.save_mask] if args.save_mask else []),
                *(["--save-json", args.save_json] if args.save_json else []),
            ]
        )
    finally:
        adapter.restore(originals)
        rco_search_prune.get_moe_info = entry_get_moe_info


if __name__ == "__main__":
    raise SystemExit(main())
