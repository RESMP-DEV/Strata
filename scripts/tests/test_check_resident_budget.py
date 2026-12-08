#!/usr/bin/env python3
"""Colocated tests for the resident-budget guard: the fixtures must FAIL loudly."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_resident_budget as crb  # noqa: E402
import resident_budget as rb  # noqa: E402


def _artifact(resident, streamed, resident_total, total):
    return {
        "title": "fixture",
        rb.DECLARATION_KEY: {
            "unit": "bytes",
            "resident_terms": resident,
            "streamed_terms": streamed,
            "resident_total_bytes": resident_total,
            "total_bytes": total,
        },
    }


def _decl(resident, streamed, resident_total, total):
    return _artifact(resident, streamed, resident_total, total)[rb.DECLARATION_KEY]


class TestClassification(unittest.TestCase):
    def test_streamed_tensor_is_not_resident(self):
        self.assertFalse(rb.is_resident("per_layer_token_embd.weight"))
        self.assertFalse(rb.is_resident("per_layer_token_embd"))

    def test_expert_tensor_is_resident(self):
        self.assertTrue(rb.is_resident("blk.0.ffn_gate_exps.weight"))
        self.assertTrue(rb.is_resident("blk.0.ffn_gate_exps.weight: IQ2_XXS"))

    def test_per_block_ple_tensors_are_resident_not_streamed(self):
        # Only the n-gram table is streamed; the per-block PLE tensors at blk.1 are resident.
        self.assertTrue(rb.is_resident("blk.1.ple_key.weight"))
        self.assertTrue(rb.is_resident("blk.1.ple_value.weight"))

    def test_prose_aliases_are_recognised(self):
        for phrase in ("n-gram table", "ngram table", "engram table", "ple table"):
            self.assertTrue(rb.mentions_streamed(f"the {phrase} is streamed"), phrase)
        self.assertFalse(rb.mentions_streamed("the per-block PLE at blk.1"))


class TestDeclarationRules(unittest.TestCase):
    def test_clean_declaration_passes(self):
        decl = _decl(
            resident=[{"name": "blk.0.ffn_gate_exps.weight", "bytes": 100}],
            streamed=[{"name": "per_layer_token_embd.weight", "bytes": 50}],
            resident_total=100,
            total=150,
        )
        self.assertEqual(rb.declaration_errors(decl), [])

    def test_d2_streamed_in_resident_terms_fails(self):
        decl = _decl(
            resident=[{"name": "per_layer_token_embd.weight", "bytes": 50}],
            streamed=[],
            resident_total=50,
            total=50,
        )
        codes = [e.split(" ", 1)[0] for e in rb.declaration_errors(decl)]
        self.assertIn("D2", codes)

    def test_d3_total_not_sum_of_terms_fails(self):
        decl = _decl(
            resident=[{"name": "blk.0.ffn_gate_exps.weight", "bytes": 100}],
            streamed=[],
            resident_total=999,
            total=999,
        )
        self.assertIn("D3", [e.split(" ", 1)[0] for e in rb.declaration_errors(decl)])

    def test_d4_total_omits_streamed_bytes_fails(self):
        decl = _decl(
            resident=[{"name": "blk.0.ffn_gate_exps.weight", "bytes": 100}],
            streamed=[{"name": "per_layer_token_embd.weight", "bytes": 50}],
            resident_total=100,
            total=100,
        )
        self.assertIn("D4", [e.split(" ", 1)[0] for e in rb.declaration_errors(decl)])

    def test_d5_names_table_but_omits_streamed_terms_fails(self):
        decl = _decl(
            resident=[{"name": "per_layer_token_embd.weight", "bytes": 50}],
            streamed=[],
            resident_total=50,
            total=50,
        )
        self.assertIn("D5", [e.split(" ", 1)[0] for e in rb.declaration_errors(decl)])

    def test_d3_missing_total_is_caught(self):
        decl = {
            "resident_terms": [{"name": "blk.0.ffn_gate_exps.weight", "bytes": 100}],
            "streamed_terms": [],
            "total_bytes": 100,
        }
        self.assertIn("D3", [e.split(" ", 1)[0] for e in rb.declaration_errors(decl)])

    def test_d3_and_d4_reject_floats_and_bools(self):
        decl = _decl(
            resident=[{"name": "blk.0.ffn_gate_exps.weight", "bytes": 100}],
            streamed=[],
            resident_total=100.5,
            total=100.5,
        )
        codes = [e.split(" ", 1)[0] for e in rb.declaration_errors(decl)]
        self.assertIn("D3", codes)
        self.assertIn("D4", codes)

    def test_exact_numeric_strings_are_accepted(self):
        decl = _decl(
            resident=[{"name": "blk.0.ffn_gate_exps.weight", "bytes": 100}],
            streamed=[],
            resident_total="100",
            total="100",
        )
        self.assertEqual(rb.declaration_errors(decl), [])


class TestLogicalUnits(unittest.TestCase):
    def test_markdown_splits_into_bullets_rows_and_paragraphs(self):
        path = Path("x.md")
        text = "para one\n\n- bullet a\n- bullet b\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"
        units = rb.logical_units(text, path)
        # paragraph, two bullets, then three table lines (header, separator, data row)
        self.assertEqual(len(units), 6)
        self.assertEqual([u for _l, u in units][:3], ["para one", "- bullet a", "- bullet b"])
        self.assertTrue(all(u.startswith("|") for _l, u in units[3:]))

    def test_rewrap_does_not_change_a_paragraph_digest(self):
        path = Path("x.md")
        a = rb.logical_units("the n-gram table is streamed from disk\n", path)
        b = rb.logical_units("the n-gram table is streamed\nfrom disk\n", path)
        self.assertEqual(a[0][1], b[0][1])

    def test_json_is_one_unit(self):
        path = Path("x.json")
        units = rb.logical_units('{"a": 1}\n', path)
        self.assertEqual(len(units), 1)

    def test_section_bounds_find_the_enclosing_heading(self):
        text = "## A\n\none\n\n## B\n\ntwo\n\n### B1\n\nthree\n"
        self.assertEqual(rb.section_bounds(text, 3), (1, 4))
        self.assertEqual(rb.section_bounds(text, 7), (5, 8))
        self.assertEqual(rb.section_bounds(text, 11), (9, 11))


class TestTreeScan(unittest.TestCase):
    def test_new_undeclared_artifact_fails_d1(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "evidence" / "brand-new-budget.json"
            p.parent.mkdir(parents=True)
            p.write_text(
                json.dumps({"title": "new", "note": "the engram table at 10.73 GiB"}),
                encoding="utf-8",
            )
            violations = crb._undeclared(p, p.read_text(encoding="utf-8"))
            self.assertTrue(violations)
            self.assertEqual(violations[0].code, "D1")
            self.assertTrue(violations[0].digest)

    def test_declared_artifact_passes_d1(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "evidence" / "brand-new-budget.json"
            p.parent.mkdir(parents=True)
            p.write_text(
                json.dumps(
                    _artifact(
                        resident=[{"name": "blk.0.ffn_gate_exps.weight", "bytes": 100}],
                        streamed=[{"name": "per_layer_token_embd.weight", "bytes": 50}],
                        resident_total=100,
                        total=150,
                    )
                ),
                encoding="utf-8",
            )
            self.assertEqual(crb._undeclared(p, p.read_text(encoding="utf-8")), [])

    def test_a_declaration_only_covers_its_own_section(self):
        text = (
            "## A\n\n"
            "```json\n" + json.dumps(_artifact([], [], 0, 0)) + "\n```\n\n"
            "## B\n\n"
            "the n-gram table costs 10.73 GiB\n"
        )
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "docs" / "x.md"
            p.parent.mkdir(parents=True)
            p.write_text(text, encoding="utf-8")
            violations = crb._undeclared(p, p.read_text(encoding="utf-8"))
            self.assertEqual(len(violations), 1)
            self.assertEqual(violations[0].code, "D1")

    def test_baseline_suppresses_only_an_exact_digest(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "evidence" / "historical.json"
            p.parent.mkdir(parents=True)
            original = json.dumps({"note": "the n-gram table is 28.8 GB"})
            p.write_text(original, encoding="utf-8")
            first = crb._undeclared(p, original)[0]
            saved = crb._baseline
            crb._baseline = lambda: {first.digest}
            try:
                self.assertEqual(crb._undeclared(p, original), [])
                edited = json.dumps({"note": "the n-gram table is 28.8 GB and resident"})
                again = crb._undeclared(p, edited)
                self.assertEqual(len(again), 1)
                self.assertNotEqual(again[0].digest, first.digest)
            finally:
                crb._baseline = saved

    def test_live_tree_is_clean(self):
        self.assertEqual(crb.check_all(), [])

    def test_baseline_file_exists_and_is_well_formed(self):
        raw = json.loads(crb.BASELINE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(raw["schema"], crb.BASELINE_SCHEMA)
        self.assertTrue(raw["entries"])
        for digest, meta in raw["entries"].items():
            self.assertEqual(len(digest), 64)
            self.assertEqual(meta["rule"], "D1")
            self.assertIn("path", meta)


if __name__ == "__main__":
    unittest.main()
