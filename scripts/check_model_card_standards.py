#!/usr/bin/env python3
"""Verify the repository's Qwen4 implementation against the SHA-256-pinned model-card standard.

The pinned JSON is authority. This checker inspects local primary files and, with
--weights-dir, the three pinned Hugging Face card/config files. It does not download,
load, or run weights.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STANDARD_PATH = ROOT / "data" / "qwen4_model_card_standard.json"
HASH_CHARS = frozenset("0123456789abcdef")

EXPECTED_SAMPLING = {
    "thinking": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    "non_thinking": {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    },
}
EXPECTED_GENERATION = {
    "bos_token_id": 248044,
    "do_sample": True,
    "eos_token_id": [248046, 248044],
    "pad_token_id": 248044,
}
EXPECTED_CONTEXT = {
    "native_context": 1048576,
    "rope_type": "default",
    "rope_theta": 10000000,
    "partial_rotary_factor": 0.25,
    "yarn": False,
}
EXPECTED_SERVING_POLICY = {
    "answer_room_default": False,
    "thinking_presence_penalty": 0.0,
}


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path}: {error}") from error


def _source(path: Path) -> ast.Module:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"{path}: {error}") from error
    try:
        return ast.parse(text, filename=str(path))
    except SyntaxError as error:
        raise ValueError(f"{path}: {error}") from error


def _module_assignments(tree: ast.Module, name: str) -> list[ast.expr]:
    matches = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one {name} module assignment, found {len(matches)}")
    return matches


def _class_attribute_assignments(tree: ast.Module, class_name: str, name: str) -> list[ast.expr]:
    result: list[ast.expr] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        result.extend(
            item.value
            for item in ast.walk(node)
            if isinstance(item, ast.Assign)
            and any(
                isinstance(target, ast.Attribute) and target.attr == name for target in item.targets
            )
        )
    return result


def _literal(value: ast.expr, path: Path, name: str) -> Any:
    try:
        return ast.literal_eval(value)
    except (TypeError, ValueError, MemoryError) as error:
        raise ValueError(f"{path}: {name} is not a literal: {error}") from error


def _exact(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, found {actual!r}")


def _validate_standard(value: Any) -> dict[str, Any]:
    required_top = {
        "schema_version",
        "provenance",
        "files",
        "sampling",
        "context",
        "recommended_output_lengths",
        "thinking_control",
        "generation_config",
        "non_claims",
        "required_contract",
    }
    if not isinstance(value, dict):
        raise ValueError("standard: expected a JSON object")
    missing = required_top - value.keys()
    if missing:
        raise ValueError(f"standard: missing {', '.join(sorted(missing))}")
    if value["schema_version"] != 1:
        raise ValueError("standard: unsupported schema_version")
    provenance = value["provenance"]
    _exact(
        set(provenance),
        {"repo_id", "revision", "last_modified", "hash_encoding"},
        "standard.provenance keys",
    )
    _exact(provenance["repo_id"], "Qwen/Qwen4-35B-A3B", "standard provenance repo_id")
    _exact(
        provenance["revision"],
        "c93e56b88723044caa5fb44d752795e41f7a0cc8",
        "standard provenance revision",
    )
    expected_files = {"README.md", "generation_config.json", "config.json"}
    if not isinstance(value["files"], dict):
        raise ValueError("standard.files: expected a JSON object")
    files = value["files"]
    if set(files) != expected_files:
        missing_files = expected_files - set(files)
        unexpected_files = set(files) - expected_files
        details = []
        if missing_files:
            details.append(f"missing {', '.join(sorted(missing_files))}")
        if unexpected_files:
            details.append(f"unexpected {', '.join(sorted(unexpected_files))}")
        raise ValueError(f"standard.files: {'; '.join(details) or 'manifest is empty'}")
    for name, record in value["files"].items():
        _exact(set(record), {"bytes", "sha256"}, f"standard.files.{name} keys")
        digest = record["sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or not set(digest) <= HASH_CHARS:
            raise ValueError(f"standard.files.{name}.sha256: expected 64 lowercase hex characters")
        if (
            not isinstance(record["bytes"], int)
            or isinstance(record["bytes"], bool)
            or record["bytes"] < 0
        ):
            raise ValueError(f"standard.files.{name}.bytes: expected a nonnegative integer")
    _exact(value["sampling"], EXPECTED_SAMPLING, "standard.sampling")
    _exact(value["serving_policy"], EXPECTED_SERVING_POLICY, "standard.serving_policy")
    _exact(value["context"], EXPECTED_CONTEXT, "standard.context")
    _exact(value["generation_config"], EXPECTED_GENERATION, "standard.generation_config")
    return value


def check_standard(root: Path = ROOT, standard_path: Path = STANDARD_PATH) -> list[str]:
    """Return the verified contract names; every drift raises ValueError."""
    standard = _validate_standard(_json(standard_path))
    contract = standard["required_contract"]

    dialect = _source(root / contract["dialect"])
    _exact(
        _literal(
            _module_assignments(dialect, "SAMPLING_THINKING")[0],
            Path(contract["dialect"]),
            "SAMPLING_THINKING",
        ),
        EXPECTED_SAMPLING["thinking"],
        "Qwen4 dialect thinking sampling",
    )
    _exact(
        _literal(
            _module_assignments(dialect, "SAMPLING_NON_THINKING")[0],
            Path(contract["dialect"]),
            "SAMPLING_NON_THINKING",
        ),
        EXPECTED_SAMPLING["non_thinking"],
        "Qwen4 dialect non-thinking sampling",
    )
    _exact(
        _literal(_module_assignments(dialect, "EFFORTS")[0], Path(contract["dialect"]), "EFFORTS"),
        tuple(standard["thinking_control"]["supported_efforts"]),
        "Qwen4 supported efforts",
    )
    _exact(
        _literal(_module_assignments(dialect, "EOS_IDS")[0], Path(contract["dialect"]), "EOS_IDS"),
        tuple(standard["generation_config"]["eos_token_id"]),
        "Qwen4 EOS tokens",
    )

    api_path = Path(contract["api_model_card_sampling"])
    api = _source(root / api_path)
    api_table_assignments = _module_assignments(api, "MODEL_CARD_SAMPLING")
    api_table = _literal(api_table_assignments[0], api_path, "MODEL_CARD_SAMPLING")
    if not isinstance(api_table, dict):
        raise ValueError(f"{api_path}: MODEL_CARD_SAMPLING is not a dict literal")
    for node in api.body:
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
            continue
        call = node.value
        if not (
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "update"
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "MODEL_CARD_SAMPLING"
        ):
            continue
        argument = call.args[0] if call.args else None
        if isinstance(argument, ast.Dict) and any(
            isinstance(key, ast.Constant) and key.value == "qwen4exp_q4_lite"
            for key in argument.keys
        ):
            raise ValueError(f"{api_path}: MODEL_CARD_SAMPLING may not be updated after definition")
    qwen4_api_sampling = {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
    }
    qwen4_assignments: list[ast.expr] = []
    for node in api.body:
        if not isinstance(node, ast.Assign) or not any(
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id == "MODEL_CARD_SAMPLING"
            and isinstance(target.slice, ast.Constant)
            and target.slice.value == "qwen4exp_q4_lite"
            for target in node.targets
        ):
            continue
        qwen4_assignments.append(node.value)
    if len(qwen4_assignments) != 1:
        raise ValueError(
            f"{api_path}: expected one qwen4exp_q4_lite assignment, found {len(qwen4_assignments)}"
        )
    qwen4_api_sampling = _literal(
        qwen4_assignments[0], api_path, "MODEL_CARD_SAMPLING['qwen4exp_q4_lite']"
    )
    _exact(
        qwen4_api_sampling,
        {
            "thinking": {
                k: EXPECTED_SAMPLING["thinking"][k]
                for k in ("temperature", "top_p", "top_k", "presence_penalty")
            },
            "instruct": {
                k: EXPECTED_SAMPLING["non_thinking"][k]
                for k in ("temperature", "top_p", "top_k", "presence_penalty")
            },
        },
        "API qwen4exp_q4_lite model-card sampling",
    )

    generation_path = root / contract["test_generation_config"]
    _exact(
        _json(generation_path),
        EXPECTED_GENERATION | {"temperature": 1.0, "top_k": 20, "top_p": 0.95},
        "Qwen4 generation_config fixture",
    )

    fit_path = Path(contract["fit_context"])
    fit = _source(root / fit_path)
    assignments = _module_assignments(fit, "MAX_CONTEXT")
    if len(assignments) != 1:
        raise ValueError(
            f"{fit_path}: expected one MAX_CONTEXT assignment, found {len(assignments)}"
        )
    _exact(
        _literal(assignments[0], fit_path, "MAX_CONTEXT"),
        EXPECTED_CONTEXT["native_context"],
        "Qwen4 MAX_CONTEXT",
    )

    server_path = root / contract["server_reasoning_budget"]
    server = _source(server_path)
    budgets = _class_attribute_assignments(server, "Service", "reasoning_budget_tokens")
    if len(budgets) != 1:
        raise ValueError(
            f"{server_path}: expected one Service attribute reasoning_budget_tokens assignment, "
            f"found {len(budgets)}"
        )
    _exact(
        _literal(budgets[0], server_path, "Service.reasoning_budget_tokens"),
        0,
        "default reasoning budget",
    )
    answer_rooms = _class_attribute_assignments(server, "Service", "answer_room")
    if len(answer_rooms) != 1:
        raise ValueError(
            f"{server_path}: expected one Service attribute answer_room assignment, "
            f"found {len(answer_rooms)}"
        )
    _exact(
        _literal(answer_rooms[0], server_path, "Service.answer_room"),
        standard["serving_policy"]["answer_room_default"],
        "default answer_room (no synthetic reasoning budget)",
    )

    qwen4exp = api_table.get("qwen4exp")
    if not isinstance(qwen4exp, dict):
        raise ValueError(  # noqa: TRY004, RUF100
            f"{api_path}: MODEL_CARD_SAMPLING['qwen4exp'] is missing"
        )
    qwen4exp_thinking = qwen4exp.get("thinking")
    if not isinstance(qwen4exp_thinking, dict):
        raise ValueError(  # noqa: TRY004, RUF100
            f"{api_path}: MODEL_CARD_SAMPLING['qwen4exp']['thinking'] is missing"
        )
    _exact(
        qwen4exp_thinking.get("presence_penalty", 0.0),
        standard["serving_policy"]["thinking_presence_penalty"],
        "thinking-mode presence penalty (no presence-penalty hack)",
    )

    return [
        "dialect-sampling",
        "api-model-card-sampling",
        "generation-config-fixture",
        "max-context",
        "default-reasoning-budget",
        "answer-room-default-off",
        "thinking-presence-penalty-zero",
    ]


def check_weights(weights_dir: Path, standard_path: Path = STANDARD_PATH) -> list[str]:
    """Verify pinned card/config bytes in a local mirror."""
    standard = _validate_standard(_json(standard_path))
    verified: list[str] = []
    for name, record in standard["files"].items():
        path = weights_dir / name
        try:
            data = path.read_bytes()
        except OSError as error:
            raise ValueError(f"{path}: {error}") from error
        if len(data) != record["bytes"]:
            raise ValueError(f"{path}: expected {record['bytes']} bytes, found {len(data)}")
        digest = hashlib.sha256(data).hexdigest()
        if digest != record["sha256"]:
            raise ValueError(
                f"{path}: SHA-256 mismatch, expected {record['sha256']}, found {digest}"
            )
        verified.append(name)
    return verified


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="write a machine-readable result")
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="repository root (tests may use a fixture root)"
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        help="local Hugging Face mirror whose README/config/generation files are hashed",
    )
    arguments = parser.parse_args()
    standard_path = arguments.root / "data" / "qwen4_model_card_standard.json"
    try:
        standard_label = str(standard_path.relative_to(ROOT))
    except ValueError:
        standard_label = str(standard_path)
    result: dict[str, Any] = {
        "standard": standard_label,
        "ok": False,
        "verified": None,
        "weights_verified": None,
    }
    try:
        result["verified"] = check_standard(arguments.root, standard_path)
        if arguments.weights_dir is not None:
            result["weights_verified"] = check_weights(arguments.weights_dir, standard_path)
    except (
        OSError,
        ValueError,
        TypeError,
        SyntaxError,
        KeyError,
        IndexError,
        AttributeError,
    ) as error:
        result["error"] = str(error)
        if arguments.json:
            print(json.dumps(result, indent=2))
        else:
            print(f"FAIL model-card-standards: {error}", file=sys.stderr)
        return 1
    result["ok"] = True
    print(json.dumps(result, indent=2) if arguments.json else "PASS model-card-standards")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
