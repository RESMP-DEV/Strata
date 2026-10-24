#!/usr/bin/env python3
"""Tests for the MLX artifact sealing tool."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "seal_flint_mlx_artifact", TOOLS / "seal_flint_mlx_artifact.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class SealFlintMlxArtifactTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.model = Path(self.tmp.name) / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text('{"a": 1}', encoding="utf-8")
        (self.model / "README.md").write_text("card\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_seal_writes_sums_and_manifest(self) -> None:
        manifest = MODULE.seal(self.model)
        self.assertEqual(manifest["file_count"], 2)
        self.assertEqual(manifest["model"], "model")
        sums = (self.model / "SHA256SUMS").read_text(encoding="utf-8")
        self.assertIn("config.json", sums)
        self.assertIn("README.md", sums)
        on_disk = json.loads((self.model / "artifact-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["file_count"], 2)

    def test_seal_excludes_the_seal_files_from_the_manifest(self) -> None:
        MODULE.seal(self.model)
        manifest = json.loads((self.model / "artifact-manifest.json").read_text(encoding="utf-8"))
        names = {row["path"] for row in manifest["files"]}
        self.assertNotIn("SHA256SUMS", names)
        self.assertNotIn("artifact-manifest.json", names)

    def test_seal_merges_metadata(self) -> None:
        manifest = MODULE.seal(self.model, metadata={"experts": {"kept": 224}})
        self.assertEqual(manifest["experts"], {"kept": 224})

    def test_verify_accepts_a_sealed_directory(self) -> None:
        MODULE.seal(self.model)
        result = MODULE.verify(self.model)
        self.assertTrue(result["ok"])
        self.assertEqual(result["checked"], 2)

    def test_verify_detects_a_changed_file(self) -> None:
        MODULE.seal(self.model)
        (self.model / "README.md").write_text("changed\n", encoding="utf-8")
        result = MODULE.verify(self.model)
        self.assertFalse(result["ok"])
        self.assertEqual(result["failures"][0]["path"], "README.md")

    def test_verify_detects_a_missing_file(self) -> None:
        MODULE.seal(self.model)
        (self.model / "README.md").unlink()
        result = MODULE.verify(self.model)
        self.assertFalse(result["ok"])
        self.assertEqual(result["failures"][0]["error"], "missing")

    def test_seal_rejects_an_empty_directory(self) -> None:
        empty = Path(self.tmp.name) / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "no sealable files"):
            MODULE.seal(empty)


if __name__ == "__main__":
    unittest.main()
