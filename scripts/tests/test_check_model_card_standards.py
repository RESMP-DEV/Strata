"""Positive and mutation controls for the Qwen4 model-card standard checker."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys_path = str(ROOT / "scripts")
if sys_path not in __import__("sys").path:
    __import__("sys").path.insert(0, sys_path)
from check_model_card_standards import (  # noqa: E402
    check_standard,  # noqa: E402
    check_weights,  # noqa: E402
)

CHECKER = ROOT / "scripts" / "check_model_card_standards.py"


def _fixture_root() -> tuple[tempfile.TemporaryDirectory[str], Path]:
    temporary = tempfile.TemporaryDirectory()
    root = Path(temporary.name)
    for relative in (
        "data/qwen4_model_card_standard.json",
        "terminal/serve/qwen4_dialect.py",
        "terminal/serve/server_parts/http_api.py",
        "terminal/tests/data/qwen4/generation_config.json",
        "terminal/strata_control/qwen4_fit.py",
        "terminal/serve/server.py",
    ):
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    return temporary, root


class ModelCardStandardTests(unittest.TestCase):
    def test_repository_matches_pinned_standard(self) -> None:
        self.assertEqual(
            check_standard(ROOT),
            [
                "dialect-sampling",
                "api-model-card-sampling",
                "generation-config-fixture",
                "max-context",
                "default-reasoning-budget",
                "answer-room-default-off",
                "thinking-presence-penalty-zero",
            ],
        )

    def _mutate_and_fail(self, relative: str, transform: Callable[[Path], None]) -> None:
        temporary, root = _fixture_root()
        try:
            transform(root / relative)
            with self.assertRaises(ValueError):
                check_standard(root, root / "data/qwen4_model_card_standard.json")
        finally:
            temporary.cleanup()

    @staticmethod
    def _replace(text: str, old: str, new: str) -> str:
        if old not in text:
            raise AssertionError(f"fixture marker absent: {old}")
        return text.replace(old, new, 1)

    def test_dialect_temperature_drift_fails(self) -> None:
        def mutate(path: Path) -> None:
            text = path.read_text()
            path.write_text(self._replace(text, '"temperature": 1.0', '"temperature": 1.1'))

        self._mutate_and_fail("terminal/serve/qwen4_dialect.py", mutate)

    def test_api_presence_penalty_drift_fails(self) -> None:
        def mutate(path: Path) -> None:
            text = path.read_text()
            marker = 'MODEL_CARD_SAMPLING["qwen4exp_q4_lite"]'
            start = text.index(marker)
            needle = '"presence_penalty": 1.5'
            index = text.index(needle, start)
            path.write_text(text[:index] + '"presence_penalty": 1.4' + text[index + len(needle) :])

        self._mutate_and_fail("terminal/serve/server_parts/http_api.py", mutate)

    def test_invalid_standard_hash_format_fails(self) -> None:
        def mutate(path: Path) -> None:
            value = json.loads(path.read_text())
            value["files"]["README.md"]["sha256"] = "zz" * 32
            path.write_text(json.dumps(value))

        self._mutate_and_fail("data/qwen4_model_card_standard.json", mutate)

    def test_mismatched_standard_generation_contract_fails(self) -> None:
        def mutate(path: Path) -> None:
            value = json.loads(path.read_text())
            value["generation_config"]["pad_token_id"] = 1
            path.write_text(json.dumps(value))

        self._mutate_and_fail("data/qwen4_model_card_standard.json", mutate)

    def test_forced_nonzero_reasoning_budget_fails(self) -> None:
        def mutate(path: Path) -> None:
            path.write_text(
                self._replace(
                    path.read_text(),
                    "self.reasoning_budget_tokens = 0",
                    "self.reasoning_budget_tokens = 1024",
                )
            )

        self._mutate_and_fail("terminal/serve/server.py", mutate)

    def test_answer_room_default_on_fails(self) -> None:
        def mutate(path: Path) -> None:
            path.write_text(
                self._replace(
                    path.read_text(),
                    "self.answer_room = False",
                    "self.answer_room = True",
                )
            )

        self._mutate_and_fail("terminal/serve/server.py", mutate)

    def test_thinking_presence_penalty_nonzero_fails(self) -> None:
        def mutate(path: Path) -> None:
            text = path.read_text()
            marker = '"qwen4exp": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}'
            path.write_text(
                self._replace(
                    text,
                    marker,
                    marker[:-1] + ', "presence_penalty": 1.5}',
                )
            )

        self._mutate_and_fail("terminal/serve/server_parts/http_api.py", mutate)

    def test_empty_files_manifest_fails(self) -> None:
        def mutate(path: Path) -> None:
            value = json.loads(path.read_text())
            value["files"] = {}
            path.write_text(json.dumps(value))

        self._mutate_and_fail("data/qwen4_model_card_standard.json", mutate)

    def test_missing_files_manifest_entry_fails(self) -> None:
        def mutate(path: Path) -> None:
            value = json.loads(path.read_text())
            del value["files"]["config.json"]
            path.write_text(json.dumps(value))

        self._mutate_and_fail("data/qwen4_model_card_standard.json", mutate)

    def test_unexpected_files_manifest_entry_fails(self) -> None:
        def mutate(path: Path) -> None:
            value = json.loads(path.read_text())
            value["files"]["extra.json"] = {"bytes": 1, "sha256": "0" * 64}
            path.write_text(json.dumps(value))

        self._mutate_and_fail("data/qwen4_model_card_standard.json", mutate)

    def test_non_dict_files_manifest_fails(self) -> None:
        def mutate(path: Path) -> None:
            value = json.loads(path.read_text())
            value["files"] = []
            path.write_text(json.dumps(value))

        self._mutate_and_fail("data/qwen4_model_card_standard.json", mutate)

    def _weights_fixture(self) -> tuple[tempfile.TemporaryDirectory[str], Path]:
        temporary, root = _fixture_root()
        standard = json.loads((root / "data/qwen4_model_card_standard.json").read_text())
        for name, record in standard["files"].items():
            target = root / "weights" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x" * record["bytes"])
        return temporary, root

    def test_weight_hash_mismatch_fails(self) -> None:
        temporary, root = self._weights_fixture()
        try:
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                check_weights(root / "weights", root / "data/qwen4_model_card_standard.json")
        finally:
            temporary.cleanup()

    def test_missing_weight_file_fails(self) -> None:
        temporary, root = self._weights_fixture()
        try:
            (root / "weights" / "README.md").unlink()
            with self.assertRaisesRegex(ValueError, "No such file"):
                check_weights(root / "weights", root / "data/qwen4_model_card_standard.json")
        finally:
            temporary.cleanup()

    def test_missing_module_assignment_fails(self) -> None:
        def mutate(path: Path) -> None:
            text = path.read_text()
            start = text.index("MAX_CONTEXT")
            end = text.index("\n", start) + 1
            path.write_text(text[:start] + text[end:])

        self._mutate_and_fail("terminal/strata_control/qwen4_fit.py", mutate)

    def test_duplicate_module_assignment_fails(self) -> None:
        def mutate(path: Path) -> None:
            text = path.read_text()
            start = text.index("MAX_CONTEXT")
            line = text[text.rindex("\n", 0, start) + 1 : text.index("\n", start)]
            path.write_text(text + line + "\n")

        self._mutate_and_fail("terminal/strata_control/qwen4_fit.py", mutate)

    def test_model_card_sampling_subscript_mutation_fails(self) -> None:
        def mutate(path: Path) -> None:
            text = path.read_text()
            path.write_text(text + '\nMODEL_CARD_SAMPLING["qwen4exp_q4_lite"] = {}\n')

        self._mutate_and_fail("terminal/serve/server_parts/http_api.py", mutate)

    def test_model_card_sampling_update_mutation_fails(self) -> None:
        def mutate(path: Path) -> None:
            mutation = '\nMODEL_CARD_SAMPLING.update({"qwen4exp_q4_lite": {}})\n'
            path.write_text(path.read_text() + mutation)

        self._mutate_and_fail("terminal/serve/server_parts/http_api.py", mutate)

    def test_cli_json_failure_contract_malformed_standard(self) -> None:
        temporary, root = _fixture_root()
        try:
            (root / "data/qwen4_model_card_standard.json").write_text("[]")
            completed = subprocess.run(
                [sys.executable, str(CHECKER), "--json", "--root", str(root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 1)
            payload = json.loads(completed.stdout)
            self.assertEqual(
                set(payload),
                {"standard", "ok", "verified", "weights_verified", "error"},
            )
            self.assertIs(payload["ok"], False)
            self.assertIsNone(payload["verified"])
            self.assertIsNone(payload["weights_verified"])
            self.assertTrue(payload["error"])
        finally:
            temporary.cleanup()


if __name__ == "__main__":
    unittest.main()
