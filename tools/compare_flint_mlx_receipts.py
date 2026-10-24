#!/usr/bin/env python3
"""Compare two MLX Flint quality receipts with a paired bootstrap."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - depends on the host
    np = None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_receipt(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    for field in ("per_window_nll", "per_window_top1"):
        if field not in document:
            raise ValueError(f"{path}: receipt lacks {field}")
    windows = len(document["per_window_nll"])
    if windows != len(document["per_window_top1"]):
        raise ValueError(f"{path}: window counts differ between NLL and top-1")
    if windows == 0:
        raise ValueError(f"{path}: receipt holds no windows")
    return document


def summarize(document: dict[str, Any]) -> dict[str, Any]:
    nll = document["per_window_nll"]
    top1 = document["per_window_top1"]
    mean_nll = sum(nll) / len(nll)
    return {
        "model": document.get("model"),
        "windows": len(nll),
        "mean_nll_nats": mean_nll,
        "perplexity": math.exp(mean_nll),
        "top1_accuracy": sum(top1) / len(top1),
        "parameter_bytes": document.get("model_parameter_bytes_after"),
        "elapsed_seconds": document.get("elapsed_seconds"),
    }


def paired_bootstrap(
    baseline: list[float],
    candidate: list[float],
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    """Resample whole windows to bound the paired NLL difference."""
    if iterations <= 0:
        raise ValueError("bootstrap iterations must be positive")
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate hold different window counts")
    if np is None:
        raise RuntimeError("numpy is required for the paired bootstrap")
    deltas = np.asarray([c - b for b, c in zip(baseline, candidate, strict=True)], dtype="float64")
    count = len(deltas)
    generator = np.random.default_rng(seed)
    picks = generator.integers(0, count, size=(iterations, count))
    samples = deltas[picks].mean(axis=1)
    low, high = (float(value) for value in np.percentile(samples, [2.5, 97.5]))
    mean_delta = float(deltas.mean())
    return {
        "mean_delta_nats": mean_delta,
        "mean_delta_bits": mean_delta / math.log(2.0),
        "bootstrap_iterations": iterations,
        "bootstrap_seed": seed,
        "delta_nats_ci95": [low, high],
        "delta_significant_at_95": not (low <= 0.0 <= high),
    }


def compare(
    baseline_path: Path,
    candidate_path: Path,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    baseline = load_receipt(baseline_path)
    candidate = load_receipt(candidate_path)
    result = {
        "schema": "strata-flint-mlx-quality-comparison-v1",
        "baseline": summarize(baseline),
        "candidate": summarize(candidate),
        "paired": paired_bootstrap(
            baseline["per_window_nll"],
            candidate["per_window_nll"],
            iterations,
            seed,
        ),
        "inputs": {
            "baseline_path": str(baseline_path),
            "baseline_sha256": sha256(baseline_path),
            "candidate_path": str(candidate_path),
            "candidate_sha256": sha256(candidate_path),
            "tokens_sha256_baseline": baseline.get("tokens_sha256"),
            "tokens_sha256_candidate": candidate.get("tokens_sha256"),
        },
        "non_claims": [
            "This is teacher-forced token quality, not a task-success benchmark.",
            "The bootstrap bounds window-level sampling noise, not corpus bias.",
        ],
    }
    result["inputs"]["same_token_file"] = (
        result["inputs"]["tokens_sha256_baseline"] is not None
        and result["inputs"]["tokens_sha256_baseline"]
        == result["inputs"]["tokens_sha256_candidate"]
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=173)
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate, args.bootstrap_iterations, args.bootstrap_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
