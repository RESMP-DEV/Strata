#!/usr/bin/env python3
"""Tests for the documentation index contract."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_docs


class CheckDocsTest(unittest.TestCase):
    def test_missing_local_link_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "docs" / "reference").mkdir(parents=True)
            (root / "README.md").write_text("[missing](docs/missing.md)\n", encoding="utf-8")
            with (
                mock.patch.object(check_docs, "ROOT", root),
                mock.patch.object(check_docs, "README", root / "README.md"),
                mock.patch.object(check_docs, "INDEX", root / "docs/README.md"),
            ):
                result = check_docs._links_resolve()
        self.assertFalse(result.passed)
        self.assertIn("docs/missing.md", result.detail)

    def test_missing_markdown_anchor_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            docs = root / "docs"
            docs.mkdir()
            (docs / "architecture.md").write_text("## Real heading\n", encoding="utf-8")
            (root / "README.md").write_text(
                "[status](docs/architecture.md#missing)", encoding="utf-8"
            )
            with (
                mock.patch.object(check_docs, "ROOT", root),
                mock.patch.object(check_docs, "README", root / "README.md"),
                mock.patch.object(check_docs, "INDEX", docs / "README.md"),
            ):
                result = check_docs._links_resolve()
        self.assertFalse(result.passed)
        self.assertIn("#missing", result.detail)

    def test_unindexed_top_level_document_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "docs").mkdir()
            (root / "docs" / "INSTALL.md").write_text("install\n", encoding="utf-8")
            (root / "docs" / "README.md").write_text("[install](INSTALL.md)\n", encoding="utf-8")
            with (
                mock.patch.object(check_docs, "ROOT", root),
                mock.patch.object(check_docs, "INDEX", root / "docs/README.md"),
            ):
                result = check_docs._index_covers_docs()
        self.assertFalse(result.passed)
        self.assertIn("INSTALL.md", result.detail)

    def test_oversized_readme_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            readme = root / "README.md"
            readme.write_text(
                "\n".join(
                    [
                        "[index](docs/README.md)",
                        "[status](docs/architecture.md#project-status-and-governance)",
                        "## Project status and governance",
                        "| a | b |",
                        "| --- | --- |",
                        "| one | two |",
                        "## After",
                        *(f"line {number}" for number in range(150)),
                    ]
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.object(check_docs, "ROOT", root),
                mock.patch.object(check_docs, "README", readme),
            ):
                result = check_docs._readme_contract()
        self.assertFalse(result.passed)
        self.assertIn("exceeds", result.detail)

    def test_third_duplicate_heading_uses_github_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "document.md"
            path.write_text("## Same\n## Same\n## Same\n", encoding="utf-8")
            self.assertIn("same-2", check_docs._heading_slugs(path))

    def test_missing_readme_status_heading_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            readme = root / "README.md"
            readme.write_text(
                "\n".join(
                    [
                        "[index](docs/README.md)",
                        "[status](docs/architecture.md#project-status-and-governance)",
                        "| a | b |",
                        "| --- | --- |",
                    ]
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.object(check_docs, "ROOT", root),
                mock.patch.object(check_docs, "README", readme),
            ):
                result = check_docs._readme_contract()
        self.assertFalse(result.passed)
        self.assertIn("missing README status heading", result.detail)

    def test_parallel_status_page_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parallel = root / "docs" / "reference" / "PROJECT_STATUS.md"
            parallel.parent.mkdir(parents=True)
            parallel.write_text("parallel status\n", encoding="utf-8")
            with mock.patch.object(check_docs, "ROOT", root):
                result = check_docs._authority_contract()
        self.assertFalse(result.passed)
        self.assertIn("PROJECT_STATUS.md", result.detail)

    def _scan(self, root: Path, allowed: tuple[str, ...] = ()) -> tuple[list, dict[str, int]]:
        with (
            mock.patch.object(check_docs, "ROOT", root),
            mock.patch.object(check_docs, "SCAN_ROOTS", ("include",)),
            mock.patch.object(check_docs, "SCAN_FILES", ()),
            mock.patch.object(check_docs, "ALLOWED_MISSING_DOCS", allowed),
        ):
            return check_docs._docs_references()

    def test_dangling_reference_fails_with_file_and_line(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "include"
            source.mkdir()
            (source / "kernel.cpp").write_text(
                "// quantization contract: docs/does-not-exist-contract.md\n", encoding="utf-8"
            )
            violations, _counts = self._scan(root)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].location, "include/kernel.cpp:1")
        self.assertIn("does-not-exist-contract.md", violations[0].detail)

    def test_allowed_missing_reference_passes_and_is_counted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "include"
            source.mkdir()
            (source / "kernel.cpp").write_text("// see docs/q2_0-contract.md\n", encoding="utf-8")
            violations, counts = self._scan(root, ("docs/q2_0-contract.md",))
        self.assertEqual(violations, [])
        self.assertEqual(counts["docs/q2_0-contract.md"], 1)

    def test_existing_document_reference_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "docs").mkdir()
            (root / "docs" / "architecture.md").write_text("plan\n", encoding="utf-8")
            source = root / "include"
            source.mkdir()
            (source / "kernel.cpp").write_text("// see docs/architecture.md\n", encoding="utf-8")
            violations, _counts = self._scan(root)
        self.assertEqual(violations, [])

    def test_reference_in_skipped_directory_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            generated = root / "include" / "build"
            generated.mkdir(parents=True)
            (generated / "generated.cpp").write_text(
                "// see docs/does-not-exist-contract.md\n", encoding="utf-8"
            )
            violations, _counts = self._scan(root)
        self.assertEqual(violations, [])

    def test_allowed_entry_that_exists_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "docs").mkdir()
            (root / "docs" / "pack-format.md").write_text("format\n", encoding="utf-8")
            source = root / "include"
            source.mkdir()
            (source / "kernel.cpp").write_text("// see docs/pack-format.md\n", encoding="utf-8")
            violations, _counts = self._scan(root, ("docs/pack-format.md",))
        self.assertEqual(len(violations), 1)
        self.assertIn("pack-format.md", violations[0].location)
        self.assertIn("exists on disk", violations[0].detail)

    def test_allowed_entry_without_reference_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "include"
            source.mkdir()
            (source / "kernel.cpp").write_text("// no citation here\n", encoding="utf-8")
            violations, _counts = self._scan(root, ("docs/semantics.md",))
        self.assertEqual(len(violations), 1)
        self.assertIn("semantics.md", violations[0].location)
        self.assertIn("no longer referenced", violations[0].detail)

    def test_repository_references_resolve(self) -> None:
        violations, counts = check_docs._docs_references()
        self.assertEqual(violations, [])
        for name in (
            "docs/q2_0-contract.md",
            "docs/pack-format.md",
            "docs/activation-contract.md",
            "docs/semantics.md",
        ):
            self.assertIn(name, counts)
            self.assertGreater(counts[name], 0)


if __name__ == "__main__":
    unittest.main()
