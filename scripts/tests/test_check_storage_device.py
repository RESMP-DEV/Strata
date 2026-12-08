#!/usr/bin/env python3
"""Colocated tests for the storage-device guard: the fixtures must FAIL loudly."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_storage_device as csd  # noqa: E402
import storage_device as sd  # noqa: E402


class TestClaimDetection(unittest.TestCase):
    def test_a_tok_s_claim_with_a_medium_is_a_storage_claim(self):
        self.assertTrue(sd.is_storage_claim("decode 117.1 tok/s from the n-gram table on the NVMe"))

    def test_a_json_metric_key_with_a_medium_is_a_storage_claim(self):
        self.assertTrue(sd.is_storage_claim('"bandwidth_mib_s": 2480.8 on the nvme scratch'))

    def test_pcie_bandwidth_is_not_a_storage_claim(self):
        self.assertFalse(sd.is_storage_claim("PCIe Gen3 x4 at 2.92 GB/s host to device"))

    def test_gpu_tok_s_is_not_a_storage_claim(self):
        self.assertFalse(sd.is_storage_claim("GPU decode reached 117.1 tok/s"))

    def test_an_explicit_negation_is_not_a_storage_claim(self):
        self.assertFalse(sd.is_storage_claim("disk was not involved; independent of NVMe reads"))

    def test_a_metric_without_a_medium_is_not_a_storage_claim(self):
        self.assertFalse(sd.is_storage_claim("prefill took 27.7 s"))


class TestDeclarationRules(unittest.TestCase):
    def test_clean_declaration_passes(self):
        decl = {
            "device_key": "b550-root-nvme-4tb",
            "media_class": "flash-3d-nand",
            "rotational": False,
            "metric": "tok_s",
        }
        self.assertEqual(sd.declaration_errors(decl), [])

    def test_clean_optane_declaration_passes(self):
        decl = {
            "device_key": "b550-p4800x-750g",
            "media_class": "3d-xpoint",
            "rotational": False,
            "metric": "qd1_4k_randread_latency_us",
        }
        self.assertEqual(sd.declaration_errors(decl), [])

    def test_d1_missing_device_key(self):
        codes = [e.split(" ", 1)[0] for e in sd.declaration_errors({})]
        self.assertEqual(codes, ["D1"])

    def test_d2_unknown_device_key(self):
        codes = [e.split(" ", 1)[0] for e in sd.declaration_errors({"device_key": "nope"})]
        self.assertEqual(codes, ["D2"])

    def test_d3_unestablished_identity_is_refused(self):
        decl = {"device_key": "b550-usb-enclosure", "media_class": "unknown", "rotational": False}
        self.assertIn("D3", [e.split(" ", 1)[0] for e in sd.declaration_errors(decl)])

    def test_d4_media_class_disagreement(self):
        decl = {"device_key": "b550-hdd-24tb", "media_class": "flash-3d-nand", "rotational": False}
        codes = [e.split(" ", 1)[0] for e in sd.declaration_errors(decl)]
        self.assertIn("D4", codes)

    def test_d4_rotational_disagreement(self):
        decl = {
            "device_key": "b550-root-nvme-4tb",
            "media_class": "flash-3d-nand",
            "rotational": True,
        }
        self.assertIn("D4", [e.split(" ", 1)[0] for e in sd.declaration_errors(decl)])


class TestManifest(unittest.TestCase):
    def test_manifest_is_well_formed(self):
        self.assertEqual(sd.manifest_errors(sd.manifest()), [])

    def test_the_p4800x_is_measured_3d_xpoint_optane(self):
        entry = sd.device("b550-p4800x-750g")
        self.assertEqual(entry["media_class"], "3d-xpoint")
        self.assertEqual(entry["pci_vendor_device"], "8086:2701")
        self.assertFalse(entry["rotational"])
        self.assertEqual(entry["media_identity"]["status"], "measured")
        self.assertLessEqual(entry["media_identity"]["discriminator"]["qd1_4k_randread_p50_us"], 20)

    def test_the_hdd_is_rotational_and_the_root_nvme_is_not(self):
        self.assertTrue(sd.device("b550-hdd-24tb")["rotational"])
        self.assertFalse(sd.device("b550-root-nvme-4tb")["rotational"])

    def test_unverified_media_identity_cannot_claim_specific_class(self):
        doc = copy.deepcopy(sd.manifest())
        doc["devices"]["b550-usb-enclosure"]["media_class"] = "flash-tlc"
        errors = sd.manifest_errors(doc)
        self.assertTrue(any("specific media_class" in e for e in errors), errors)

    def test_optane_pci_id_cannot_be_labeled_tlc(self):
        doc = copy.deepcopy(sd.manifest())
        doc["devices"]["b550-p4800x-750g"]["media_class"] = "flash-tlc"
        errors = sd.manifest_errors(doc)
        self.assertTrue(any("Optane PCI ID" in e for e in errors), errors)

    def test_3d_xpoint_requires_low_qd1_latency_discriminator(self):
        doc = copy.deepcopy(sd.manifest())
        doc["devices"]["b550-p4800x-750g"]["media_identity"]["discriminator"][
            "qd1_4k_randread_p50_us"
        ] = 85.0
        errors = sd.manifest_errors(doc)
        self.assertTrue(any("3d-xpoint" in e and ">35 us" in e for e in errors), errors)

    def test_measured_media_identity_requires_latency_discriminator(self):
        doc = copy.deepcopy(sd.manifest())
        doc["devices"]["b550-p4800x-750g"]["media_identity"]["discriminator"] = {}
        errors = sd.manifest_errors(doc)
        self.assertTrue(any("discriminator" in e for e in errors), errors)


class TestTreeScan(unittest.TestCase):
    def test_new_undeclared_claim_fails_d1(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "evidence" / "new.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({"decode_tok_s": 117.1, "medium": "NVMe"}), encoding="utf-8")
            violations = csd._undeclared(p, p.read_text(encoding="utf-8"))
            self.assertEqual(len(violations), 1)
            self.assertEqual(violations[0].code, "D1")
            self.assertTrue(violations[0].digest)

    def test_declared_claim_passes_d1(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "evidence" / "new.json"
            p.parent.mkdir(parents=True)
            p.write_text(
                json.dumps(
                    {
                        "decode_tok_s": 117.1,
                        sd.DECLARATION_KEY: {
                            "device_key": "b550-root-nvme-4tb",
                            "media_class": "flash-3d-nand",
                            "rotational": False,
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(csd._undeclared(p, p.read_text(encoding="utf-8")), [])

    def test_guard_has_no_english_prose_word_ban_rule(self):
        self.assertFalse(hasattr(csd, "_retired_name_checks"))
        self.assertFalse(hasattr(csd, "_RETIRED_NAME_NEGATION"))
        self.assertFalse(hasattr(sd, "retired_name_aliases"))

    def test_live_tree_is_clean(self):
        self.assertEqual(csd.check_all(), [])

    def test_baseline_file_exists_and_is_well_formed(self):
        raw = json.loads(csd.BASELINE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(raw["schema"], csd.BASELINE_SCHEMA)
        self.assertTrue(raw["entries"])
        for digest, meta in raw["entries"].items():
            self.assertEqual(len(digest), 64)
            self.assertIn("path", meta)


if __name__ == "__main__":
    unittest.main()
