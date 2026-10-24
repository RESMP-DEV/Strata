#!/usr/bin/env python3
"""Materialize a physically pruned Ornith MoE expert checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

MASK_SCHEMA = "ornith-rco-mask-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def materialize(
    source: Path,
    mask_path: Path,
    output: Path,
    budget: int,
) -> dict[str, Any]:
    mask_doc = json.loads(mask_path.read_text(encoding="utf-8"))
    if mask_doc.get("schema") != MASK_SCHEMA:
        raise ValueError(f"mask schema must be {MASK_SCHEMA}")
    budget_key = str(budget)
    if budget_key not in mask_doc["budgets"]:
        raise ValueError(f"budget {budget} not in mask; available: {list(mask_doc['budgets'])}")
    keep_map = mask_doc["budgets"][budget_key]["keep_ids"]
    source_experts = mask_doc["num_experts"]

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    tc = config.get("text_config", config)
    if tc.get("num_experts") != source_experts:
        raise ValueError(f"config num_experts {tc['num_experts']} != mask {source_experts}")

    index = json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    shards = sorted(set(weight_map.values()))

    if output.exists():
        raise ValueError(f"output already exists: {output}")
    output.mkdir(parents=True)

    # Copy non-weight files
    for path in source.iterdir():
        if path.is_file() and not path.name.endswith(".safetensors") and path.name != "model.safetensors.index.json":
            shutil.copy2(path, output / path.name)

    # Update config
    tc["num_experts"] = budget
    tc["original_num_experts"] = source_experts
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    expert_id_map: dict[str, list[int]] = {}
    shard_rows: list[dict[str, Any]] = []
    sliced_tensors = 0

    for shard_name in shards:
        weights = load_file(str(source / shard_name), device="cpu")
        out_weights: dict[str, torch.Tensor] = {}

        for name, tensor in weights.items():
            # Match expert tensor: model.layers.N.mlp.experts.gate_up_proj or down_proj
            parts = name.split(".")
            # Paths are model.language_model.layers.N.mlp.experts.{name}
            is_expert = (
                len(parts) >= 6
                and parts[0] == "model" and parts[1] == "language_model"
                and parts[2] == "layers"
                and parts[4] == "mlp" and parts[5] == "experts"
                and parts[-1] in ("gate_up_proj", "down_proj")
                and tensor.ndim == 3
            )
            is_router = (
                len(parts) >= 6
                and parts[0] == "model" and parts[1] == "language_model"
                and parts[2] == "layers"
                and parts[4] == "mlp" and parts[5] == "gate"
                and parts[-1] == "weight"
            )

            if is_expert:
                layer_key = parts[3]
                keep = keep_map.get(layer_key)
                if keep is None:
                    raise ValueError(f"mask missing layer {layer_key}")
                keep_t = torch.tensor(keep, dtype=torch.long)
                out_weights[name] = tensor[keep_t].contiguous()
                sliced_tensors += 1
                if layer_key not in expert_id_map:
                    expert_id_map[layer_key] = keep
            elif is_router:
                layer_key = parts[3]
                keep = keep_map.get(layer_key)
                if keep is None:
                    raise ValueError(f"mask missing layer {layer_key}")
                keep_t = torch.tensor(keep, dtype=torch.long)
                out_weights[name] = tensor[keep_t].contiguous()
                sliced_tensors += 1
            else:
                out_weights[name] = tensor

        dest = output / shard_name
        save_file(out_weights, str(dest), metadata={"format": "pt"})
        shard_rows.append({
            "name": shard_name,
            "bytes": dest.stat().st_size,
            "sha256": sha256(dest),
        })
        del weights, out_weights

    # Write the expert-ID map
    id_map = {
        "schema": "ornith-expert-id-map-v1",
        "source_expert_count": source_experts,
        "physical_expert_count": budget,
        "physical_to_source": [keep_map[str(i)] for i in range(len(keep_map))],
    }
    (output / "expert-id-map.json").write_text(
        json.dumps(id_map, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Write the index (shard assignments unchanged, tensor names same)
    index_out = {"metadata": index.get("metadata", {}), "weight_map": weight_map}
    (output / "model.safetensors.index.json").write_text(
        json.dumps(index_out, indent=2) + "\n", encoding="utf-8"
    )

    receipt = {
        "schema": "ornith-pruned-materialization-v1",
        "source": str(source),
        "output": str(output),
        "budget": budget,
        "source_experts": source_experts,
        "sliced_tensors": sliced_tensors,
        "shards": shard_rows,
        "payload_bytes": sum(r["bytes"] for r in shard_rows),
        "expert_id_map_sha256": sha256(output / "expert-id-map.json"),
        "mask_sha256": sha256(mask_path),
    }
    (output / "materialization.receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--budget", required=True, type=int)
    args = parser.parse_args()
    started = time.time()
    result = materialize(args.source, args.mask, args.output, args.budget)
    result["elapsed_seconds"] = round(time.time() - started, 1)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
