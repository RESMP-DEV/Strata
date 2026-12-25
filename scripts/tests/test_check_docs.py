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

import check_docs  # noqa: E402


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
                        *(f"line {number}" for number in range(check_docs.MAX_README_LINES + 10)),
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

    def _scan_tree(self, root: Path, allowed: tuple[str, ...] = ()) -> tuple[list, dict[str, int]]:
        with (
            mock.patch.object(check_docs, "ROOT", root),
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

    def test_dangling_reference_in_docs_markdown_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "docs").mkdir()
            (root / "docs" / "guide.md").write_text(
                "See `docs/missing-from-docs.md`.\n", encoding="utf-8"
            )
            violations, _counts = self._scan_tree(root)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].location, "docs/guide.md:1")
        self.assertIn("missing-from-docs.md", violations[0].detail)

    def test_dangling_reference_in_agents_and_contributing_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "AGENTS.md").write_text("See docs/missing-agents.md\n", encoding="utf-8")
            (root / "CONTRIBUTING.md").write_text("See docs/missing-contrib.md\n", encoding="utf-8")
            (root / "README.md").write_text("See docs/missing-readme.md\n", encoding="utf-8")
            (root / "engine").mkdir()
            (root / "engine" / "README.md").write_text(
                "See docs/missing-src.md\n", encoding="utf-8"
            )
            violations, _counts = self._scan_tree(root)
        locations = {violation.location for violation in violations}
        self.assertEqual(
            locations,
            {"AGENTS.md:1", "CONTRIBUTING.md:1", "README.md:1", "engine/README.md:1"},
        )

    def test_uppercase_md_extension_reference_is_seen(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "include"
            source.mkdir()
            (source / "kernel.cpp").write_text("// see docs/MISSING.MD\n", encoding="utf-8")
            violations, _counts = self._scan(root)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].location, "include/kernel.cpp:1")
        self.assertIn("docs/MISSING.MD", violations[0].detail)

    def test_external_url_and_prefixed_docs_path_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "include"
            source.mkdir()
            (source / "kernel.cpp").write_text(
                "\n".join(
                    [
                        "// https://example.com/docs/missing.md",
                        "// other/docs/x.md",
                        "// sub_docs/x.md",
                        "// .docs/x.md",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            violations, _counts = self._scan(root)
        self.assertEqual(violations, [])

    def test_anchored_reference_passes_for_valid_heading_and_fails_otherwise(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "docs").mkdir()
            (root / "docs" / "architecture.md").write_text("## Real heading\n", encoding="utf-8")
            source = root / "include"
            source.mkdir()
            (source / "ok.cpp").write_text(
                "// see docs/architecture.md#real-heading\n", encoding="utf-8"
            )
            ok_violations, _counts = self._scan(root)

            (source / "bad_anchor.cpp").write_text(
                "// see docs/architecture.md#fake-anchor\n", encoding="utf-8"
            )
            bad_anchor_violations, _counts = self._scan(root)

            (source / "bad_anchor.cpp").unlink()
            (source / "bad_file.cpp").write_text(
                "// see docs/missing.md#real-heading\n", encoding="utf-8"
            )
            bad_file_violations, _counts = self._scan(root)
        self.assertEqual(ok_violations, [])
        self.assertEqual(len(bad_anchor_violations), 1)
        self.assertEqual(bad_anchor_violations[0].location, "include/bad_anchor.cpp:1")
        self.assertIn("#fake-anchor", bad_anchor_violations[0].detail)
        self.assertEqual(len(bad_file_violations), 1)
        self.assertEqual(bad_file_violations[0].location, "include/bad_file.cpp:1")
        self.assertIn("docs/missing.md", bad_file_violations[0].detail)

    def test_parent_traversal_reference_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "docs").mkdir()
            (root / "README.md").write_text("root readme\n", encoding="utf-8")
            source = root / "include"
            source.mkdir()
            (source / "kernel.cpp").write_text("// see docs/../README.md\n", encoding="utf-8")
            violations, _counts = self._scan(root)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].location, "include/kernel.cpp:1")
        self.assertIn("escapes", violations[0].detail)

    def test_dot_segment_normalizes_against_allowlist_and_disk(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "docs").mkdir()
            (root / "docs" / "architecture.md").write_text("plan\n", encoding="utf-8")
            source = root / "include"
            source.mkdir()
            (source / "kernel.cpp").write_text(
                "// see docs/./architecture.md and docs/./EXPERTDEC.md\n", encoding="utf-8"
            )
            violations, counts = self._scan(root, ("docs/EXPERTDEC.md",))
        self.assertEqual(violations, [])
        self.assertEqual(counts["docs/EXPERTDEC.md"], 1)

    def test_wrong_case_reference_fails_case_sensitively(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "docs").mkdir()
            (root / "docs" / "architecture.md").write_text("plan\n", encoding="utf-8")
            source = root / "include"
            source.mkdir()
            (source / "kernel.cpp").write_text("// see docs/ARCHITECTURE.md\n", encoding="utf-8")
            violations, _counts = self._scan(root)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].location, "include/kernel.cpp:1")
        self.assertIn("docs/ARCHITECTURE.md", violations[0].detail)

    def test_directory_path_does_not_count_as_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "docs" / "subdir.md").mkdir(parents=True)
            source = root / "include"
            source.mkdir()
            (source / "kernel.cpp").write_text("// see docs/subdir.md\n", encoding="utf-8")
            violations, _counts = self._scan(root)
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].location, "include/kernel.cpp:1")
        self.assertIn("docs/subdir.md", violations[0].detail)

    def test_check_all_includes_docs_references(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            docs = root / "docs"
            docs.mkdir()
            (docs / "architecture.md").write_text(
                "## Project status and governance\n", encoding="utf-8"
            )
            (docs / "README.md").write_text("[arch](architecture.md)\n", encoding="utf-8")
            (root / "README.md").write_text(
                "\n".join(
                    [
                        "[index](docs/README.md)",
                        "[status](docs/architecture.md#project-status-and-governance)",
                        "## Project status and governance",
                        "| a | b |",
                        "| --- | --- |",
                        "| one | two |",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            source = root / "engine"
            source.mkdir()
            (source / "kernel.cpp").write_text("// see docs/missing.md\n", encoding="utf-8")
            with (
                mock.patch.object(check_docs, "ROOT", root),
                mock.patch.object(check_docs, "README", root / "README.md"),
                mock.patch.object(check_docs, "INDEX", docs / "README.md"),
                mock.patch.object(check_docs, "ALLOWED_MISSING_DOCS", ()),
            ):
                results = check_docs.check_all()
        by_name = {result.name: result for result in results}
        self.assertIn("docs-references", by_name)
        self.assertFalse(by_name["docs-references"].passed)
        self.assertIn("docs/missing.md", by_name["docs-references"].detail)

    def test_repository_references_resolve(self) -> None:
        violations, counts = check_docs._docs_references()
        self.assertEqual(violations, [])
        for name in (
            "docs/q2_0-contract.md",
            "docs/pack-format.md",
            "docs/activation-contract.md",
            "docs/semantics.md",
            "docs/dspark.md",
        ):
            self.assertIn(name, counts)
            self.assertGreater(counts[name], 0)


if __name__ == "__main__":
    unittest.main()
