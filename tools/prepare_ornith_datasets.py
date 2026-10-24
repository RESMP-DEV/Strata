#!/usr/bin/env python3
"""Prepare contamination-filtered CPT and SFT datasets for Ornith QAT."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

# Known benchmark repositories to exclude (SWE-bench, HumanEval, etc.)
CONTAMINATED_REPOS = {
    "swe-bench", "swebench", "human-eval", "humaneval", "mbpp",
    "django", "sympy", "matplotlib", "scikit-learn", "sklearn",
    "astropy", "flask", "requests", "pytest", "numpy",
    "pandas", "scipy", "pip", "setuptools",
}
CONTAMINATED_PATTERNS = [
    re.compile(r"def\s+check\s*\(", re.IGNORECASE),
    re.compile(r"def\s+test_\w+\s*\(", re.IGNORECASE),
    re.compile(r"assert\s+\w+\s*==", re.IGNORECASE),
    re.compile(r"class\s+Test\w+", re.IGNORECASE),
    re.compile(r"#\s*(TODO|FIXME|HACK|XXX)", re.IGNORECASE),
]


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_contaminated(text: str, repo_name: str = "") -> bool:
    repo_lower = repo_name.lower()
    for repo in CONTAMINATED_REPOS:
        if repo in repo_lower:
            return True
    for pattern in CONTAMINATED_PATTERNS:
        if pattern.search(text):
            return True
    return False


def extract_repo_name(text: str) -> str:
    match = re.search(r'<repository name="([^"]+)"', text)
    return match.group(1) if match else ""


def dedup_ngrams(texts: list[str], n: int = 8) -> tuple[list[str], int]:
    """Remove texts sharing an n-gram with a previously seen text."""
    seen: set[str] = set()
    kept: list[str] = []
    removed = 0
    for text in texts:
        words = text.lower().split()
        grams = {" ".join(words[i:i+n]) for i in range(max(0, len(words) - n + 1))}
        if grams & seen:
            removed += 1
            continue
        seen.update(grams)
        kept.append(text)
    return kept, removed


def split_repository_units(text: str, max_chars: int = 8192) -> list[str]:
    """Split a repository block into chunks at natural boundaries."""
    if len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            for boundary in ("\n</repository>", "\n\n\n", "\n\n", "\n"):
                idx = text.rfind(boundary, start, end)
                if idx > start + max_chars // 2:
                    end = idx + len(boundary)
                    break
        chunks.append(text[start:end].strip())
        start = end
    return [c for c in chunks if len(c) > 200]


def make_sft_pair(chunk: str, index: int) -> dict[str, str]:
    """Generate a simple instruction-response pair from a code chunk."""
    repo = extract_repo_name(chunk) or f"repository-{index}"
    first_line = chunk.split("\n")[0][:120] if chunk else ""
    instruction = (
        f"Analyze the following code from {repo} and explain its structure, "
        f"key functions, and any design patterns used. "
        f"The content begins with: {first_line}"
    )
    return {
        "instruction": instruction,
        "input": "",
        "output": chunk,
        "source": "agentic-coding",
        "repo": repo,
        "content_hash": content_hash(chunk),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path, help="raw agentic corpus text")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--max-chunk-chars", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw = args.input.read_text(encoding="utf-8")
    repos = raw.split("</repository>")
    repos = [r + "</repository>" for r in repos if r.strip()]

    stats: dict[str, Any] = {"schema": "ornith-dataset-prep-v1", "seed": args.seed}
    stats["source_repos"] = len(repos)

    # Stage 1: contamination filter
    clean_repos = []
    contaminated = 0
    for repo_text in repos:
        repo_name = extract_repo_name(repo_text)
        if is_contaminated(repo_text, repo_name):
            contaminated += 1
        else:
            clean_repos.append(repo_text)
    stats["contaminated_removed"] = contaminated
    stats["clean_repos"] = len(clean_repos)

    # Stage 2: chunk into training units
    chunks: list[str] = []
    for repo_text in clean_repos:
        chunks.extend(split_repository_units(repo_text, args.max_chunk_chars))
    stats["total_chunks"] = len(chunks)

    # Stage 3: n-gram deduplication
    deduped, dup_removed = dedup_ngrams(chunks, n=8)
    stats["duplicates_removed"] = dup_removed
    stats["deduped_chunks"] = len(deduped)

    # Stage 4: split train/test
    random.shuffle(deduped)
    split_idx = int(len(deduped) * args.train_ratio)
    train_chunks = deduped[:split_idx]
    test_chunks = deduped[split_idx:]
    stats["train_chunks"] = len(train_chunks)
    stats["test_chunks"] = len(test_chunks)

    # Stage 5: write CPT format (raw text)
    (args.output_dir / "cpt_train.txt").write_text(
        "\n\n".join(train_chunks), encoding="utf-8"
    )
    (args.output_dir / "cpt_test.txt").write_text(
        "\n\n".join(test_chunks), encoding="utf-8"
    )

    # Stage 6: write SFT format (instruction-response pairs)
    train_sft = [make_sft_pair(c, i) for i, c in enumerate(train_chunks)]
    test_sft = [make_sft_pair(c, i) for i, c in enumerate(test_chunks)]
    with (args.output_dir / "sft_train.jsonl").open("w") as f:
        for row in train_sft:
            f.write(json.dumps(row) + "\n")
    with (args.output_dir / "sft_test.jsonl").open("w") as f:
        for row in test_sft:
            f.write(json.dumps(row) + "\n")

    stats["sft_train_pairs"] = len(train_sft)
    stats["sft_test_pairs"] = len(test_sft)
    stats["output_dir"] = str(args.output_dir)

    (args.output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
