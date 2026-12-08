#!/usr/bin/env python3
"""Colocated tests for the artifact-placement guard: the fixtures must FAIL loudly."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import artifact_placement as ap  # noqa: E402
import check_artifact_placement as cap  # noqa: E402

HDD = "/mnt/resmp-24tb"
OPTANE = "/mnt/optane"


class TestPathResolution(unittest.TestCase):
    def test_the_root_mount_does_not_swallow_an_hdd_alias(self):
        # `/` matches every absolute path, so an early exit on mounts would resolve this to the
        # root NVMe and every HDD placement would silently pass.
        key, length = ap.resolve_device("/mnt/weights/hf-weights/model.safetensors")
        self.assertEqual(key, "b550-hdd-24tb")
        self.assertEqual(length, len("/mnt/weights"))

    def test_mount_and_alias_agree_on_the_hdd(self):
        self.assertEqual(ap.resolve_device(f"{HDD}/x")[0], "b550-hdd-24tb")

    def test_optane_resolves_to_its_own_device(self):
        self.assertEqual(ap.resolve_device(f"{OPTANE}/models/x.gguf")[0], "b550-p4800x-750g")

    def test_a_home_path_resolves_through_the_root_mount(self):
        self.assertEqual(ap.resolve_device("/home/kearm/x")[0], "b550-root-nvme-4tb")

    def test_a_relative_path_resolves_to_nothing(self):
        self.assertEqual(ap.resolve_device("relative/path"), (None, 0))

    def test_a_sibling_with_a_shared_prefix_does_not_match(self):
        self.assertNotEqual(ap.resolve_device("/mnt/optane_fake/x")[0], "b550-p4800x-750g")


class TestClassification(unittest.TestCase):
    def test_model_shard_is_a_serving_model(self):
        self.assertEqual(ap.classify_path(f"{HDD}/hf-weights/m/model.safetensors"), "serving-model")

    def test_offload_folder_is_training_scratch(self):
        self.assertEqual(ap.classify_path(f"{HDD}/rco-offload"), "training-scratch")

    def test_torrents_are_media(self):
        self.assertEqual(ap.classify_path(f"{HDD}/torrents/downloads/a.mkv"), "media")

    def test_an_archive_is_a_cold_archive(self):
        self.assertEqual(ap.classify_path(f"{HDD}/archives/b550-ssd-2026-10-26/x"), "cold-archive")

    def test_a_backup_directory_is_a_cold_archive(self):
        # The leading-slash-free rule is what catches `optane-backup-20261208`.
        self.assertEqual(ap.classify_path(f"{HDD}/optane-backup-20261208/"), "cold-archive")

    def test_a_log_is_logs(self):
        self.assertEqual(ap.classify_path(f"{HDD}/engine.log"), "logs")

    def test_an_unrecognised_path_is_unknown(self):
        self.assertEqual(ap.classify_path(f"{HDD}/zzz"), "unknown")


class TestPlacementClaim(unittest.TestCase):
    def test_a_concrete_slow_device_path_is_a_placement(self):
        self.assertTrue(ap.is_placement_claim(f"model at {HDD}/hf-weights/m.bin"))

    def test_a_bare_mount_root_is_not_a_placement(self):
        self.assertFalse(ap.is_placement_claim(f"the drive is mounted at {HDD}"))

    def test_an_unguarded_fast_device_path_is_not_a_placement(self):
        # The root NVMe is fast and not placement-enforced, so nothing it holds is a claim.
        self.assertFalse(ap.is_placement_claim("model at /home/kearm/models/m.gguf"))

    def test_the_enforced_optane_path_is_a_placement(self):
        # The Optane is guarded by placement_enforced, not by being rotational.
        self.assertTrue(ap.is_placement_claim(f"archive at {OPTANE}/archives/old"))


class TestDeclarationRules(unittest.TestCase):
    def test_a_complete_declaration_is_clean(self):
        decl = {
            "device_key": "b550-hdd-24tb",
            "artifact_class": "media",
            "media_class": "hdd-rotational",
            "rotational": True,
        }
        self.assertEqual(ap.declaration_errors(decl), [])

    def test_missing_keys_are_p4(self):
        codes = [e.split(" ", 1)[0] for e in ap.declaration_errors({})]
        self.assertEqual(codes, ["P4", "P4"])

    def test_an_unknown_device_is_p4(self):
        decl = {"device_key": "nope", "artifact_class": "media"}
        codes = [e.split(" ", 1)[0] for e in ap.declaration_errors(decl)]
        self.assertIn("P4", codes)

    def test_a_disallowed_pair_is_p4(self):
        decl = {"device_key": "b550-hdd-24tb", "artifact_class": "serving-model"}
        codes = [e.split(" ", 1)[0] for e in ap.declaration_errors(decl)]
        self.assertIn("P4", codes)


class TestPolicy(unittest.TestCase):
    def test_the_shipped_policy_is_clean(self):
        self.assertEqual(ap.policy_errors(), [])

    def test_an_unknown_device_in_the_allow_table_is_p2(self):
        doc = {"schema": ap.POLICY_SCHEMA, "allow": {"not-a-device": ["media"]}}
        codes = [e.split(" ", 1)[0] for e in ap.policy_errors(doc)]
        self.assertIn("P2", codes)

    def test_an_unestablished_device_is_p3(self):
        doc = {"schema": ap.POLICY_SCHEMA, "allow": {"b550-usb-enclosure": ["media"]}}
        codes = [e.split(" ", 1)[0] for e in ap.policy_errors(doc)]
        self.assertIn("P3", codes)

    def test_a_wrong_schema_is_p5(self):
        codes = [e.split(" ", 1)[0] for e in ap.policy_errors({"schema": "wrong"})]
        self.assertIn("P5", codes)

    def test_a_missing_policy_is_p5(self):
        self.assertEqual([e.split(" ", 1)[0] for e in ap.policy_errors({})], ["P5"])


class TestTreeScan(unittest.TestCase):
    def test_new_undeclared_placement_fails_p1(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "evidence" / "new.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({"offload_folder": f"{HDD}/rco-offload"}), encoding="utf-8")
            violations = cap._undeclared(p, p.read_text(encoding="utf-8"))
            self.assertEqual(len(violations), 1)
            self.assertEqual(violations[0].code, "P1")
            self.assertTrue(violations[0].digest)

    def test_a_declared_placement_passes_p1(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "evidence" / "declared.json"
            p.parent.mkdir(parents=True)
            p.write_text(
                json.dumps(
                    {
                        "offload_folder": f"{HDD}/archives/x",
                        "strata_artifact_placement": {
                            "device_key": "b550-hdd-24tb",
                            "artifact_class": "cold-archive",
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(cap._undeclared(p, p.read_text(encoding="utf-8")), [])

    def test_an_unguarded_fast_device_never_fires(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "evidence" / "fast.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({"native": "/home/kearm/models/m.gguf"}), encoding="utf-8")
            self.assertEqual(cap._undeclared(p, p.read_text(encoding="utf-8")), [])

    def test_cold_bulk_on_the_optane_is_refused(self):
        # The Optane is fast, so `rotational` cannot express that cold bulk does not belong
        # on it. placement_enforced is what makes this a violation.
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "evidence" / "optane_bulk.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({"archive": f"{OPTANE}/archives/old-model"}), encoding="utf-8")
            violations = cap._undeclared(p, p.read_text(encoding="utf-8"))
            self.assertEqual(len(violations), 1)
            self.assertEqual(violations[0].code, "P1")

    def test_serving_material_on_the_optane_passes(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "evidence" / "optane_serve.json"
            p.parent.mkdir(parents=True)
            p.write_text(json.dumps({"native": f"{OPTANE}/models/m.gguf"}), encoding="utf-8")
            self.assertEqual(cap._undeclared(p, p.read_text(encoding="utf-8")), [])

    def test_baseline_suppresses_only_an_exact_digest(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "evidence" / "historical.json"
            p.parent.mkdir(parents=True)
            original = json.dumps({"path": f"{HDD}/hf-weights/m.bin"})
            p.write_text(original, encoding="utf-8")
            first = cap._undeclared(p, original)[0]
            saved = cap._baseline
            cap._baseline = lambda: {first.digest}
            try:
                self.assertEqual(cap._undeclared(p, original), [])
                edited = json.dumps({"path": f"{HDD}/hf-weights/m.bin", "extra": 1})
                again = cap._undeclared(p, edited)
                self.assertEqual(len(again), 1)
                self.assertNotEqual(again[0].digest, first.digest)
            finally:
                cap._baseline = saved

    def test_live_tree_is_clean(self):
        self.assertEqual(cap.check_all(), [])

    def test_the_baseline_is_well_formed(self):
        raw = json.loads(cap.BASELINE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(raw.get("schema"), cap.BASELINE_SCHEMA)
        self.assertTrue(raw.get("entries"))
        for digest, meta in raw["entries"].items():
            self.assertEqual(len(digest), 64)
            self.assertTrue(all(c in "0123456789abcdef" for c in digest))
            self.assertIn("path", meta)
            self.assertEqual(meta.get("rule"), "P1")


class TestConfigMode(unittest.TestCase):
    def test_a_config_pointing_at_the_hdd_fails(self):
        doc = {
            "args": [
                "--native",
                f"{HDD}/cold-storage/x-00001-of-00002.gguf",
                "--ple-gguf",
                f"{HDD}/cold-storage/x-00002-of-00002.gguf",
            ]
        }
        violations = cap._config_violations(Path("server.json"), doc)
        self.assertEqual(len(violations), 2)
        self.assertTrue(all(v.code == "P1" for v in violations))

    def test_a_config_pointing_at_the_optane_passes(self):
        doc = {
            "args": [
                "--native",
                f"{OPTANE}/models/x-00001-of-00002.gguf",
                "--ple-gguf",
                f"{OPTANE}/models/x-00002-of-00002.gguf",
            ]
        }
        self.assertEqual(cap._config_violations(Path("server.json"), doc), [])

    def test_an_offload_folder_default_is_caught(self):
        doc = {"args": ["--offload-folder", f"{HDD}/rco-offload"]}
        violations = cap._config_violations(Path("server.json"), doc)
        self.assertEqual(len(violations), 1)
        self.assertIn("training-scratch", violations[0].detail)


class TestCodeDefaults(unittest.TestCase):
    def test_an_hdd_default_fails_p6(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "tool.py"
            p.write_text(
                'offload_folder = offload_folder or "/mnt/resmp-24tb/rco-offload"\n',
                encoding="utf-8",
            )
            violations = cap._code_defaults(p, p.read_text(encoding="utf-8"))
            self.assertEqual(len(violations), 1)
            self.assertEqual(violations[0].code, "P6")
            self.assertIn("training-scratch", violations[0].detail)
            self.assertTrue(violations[0].digest)

    def test_an_optane_default_passes(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "tool.py"
            p.write_text(
                'offload_folder = offload_folder or "/mnt/optane/scratch/rco"\n',
                encoding="utf-8",
            )
            self.assertEqual(cap._code_defaults(p, p.read_text(encoding="utf-8")), [])

    def test_a_media_default_passes(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "tool.py"
            p.write_text(
                'library_root = os.environ.get("X") or "/mnt/resmp-24tb/jellyfin-library-v1"\n',
                encoding="utf-8",
            )
            self.assertEqual(cap._code_defaults(p, p.read_text(encoding="utf-8")), [])

    def test_the_guards_own_files_are_not_scanned(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "artifact_placement.py"
            p.write_text(
                '# docstring quotes the anti-pattern\nX = "/mnt/resmp-24tb/rco-offload"\n',
                encoding="utf-8",
            )
            # The exclusion is by repo-relative path, so a same-named file outside the tree is
            # still scanned; assert the exclusion set itself instead.
            self.assertIn("scripts/artifact_placement.py", cap.CODE_SELF)
            self.assertIn("scripts/check_artifact_placement.py", cap.CODE_SELF)
            self.assertIn("scripts/tests/test_check_artifact_placement.py", cap.CODE_SELF)


class TestHostSelection(unittest.TestCase):
    """B550 and Tetra both mount a device at /mnt/optane, so host context is mandatory."""

    def test_the_same_path_resolves_differently_per_host(self):
        self.assertEqual(
            ap.resolve_device(f"{OPTANE}/models/x.gguf", host="b550")[0], "b550-p4800x-750g"
        )
        self.assertEqual(
            ap.resolve_device(f"{OPTANE}/models/x.gguf", host="tetra")[0], "tetra-optane-900p-480g"
        )

    def test_the_default_host_comes_from_the_manifest(self):
        self.assertEqual(ap.resolve_device(f"{OPTANE}/models/x.gguf")[0], "b550-p4800x-750g")

    def test_an_unknown_host_resolves_nothing(self):
        self.assertEqual(ap.resolve_device(f"{OPTANE}/models/x.gguf", host="nope"), (None, 0))

    def test_a_tetra_only_mount_is_invisible_from_b550(self):
        # /data exists only on Tetra; from B550 it falls through the root mount.
        self.assertEqual(
            ap.resolve_device("/data/ds.bin", host="tetra")[0], "tetra-data-wd-sn8100-4tb"
        )
        self.assertEqual(ap.resolve_device("/data/ds.bin", host="b550")[0], "b550-root-nvme-4tb")

    def test_every_device_declares_a_host(self):
        doc = ap.manifest()
        for key, entry in doc["devices"].items():
            self.assertIn(entry.get("host"), doc["hosts"], key)


class TestTetra(unittest.TestCase):
    """Tetra is guest-owned but measured: identity and media class are live-probed."""

    TETRA_DEVICES = (
        "tetra-data-wd-sn8100-4tb",
        "tetra-scratch-samsung-9100-1tb",
        "tetra-root-samsung-9100-1tb",
        "tetra-home-crucial-p310-4tb",
        "tetra-optane-900p-480g",
        "tetra-sata-wd-blue-sa510-2tb",
    )

    def test_all_six_devices_are_present(self):
        devices = ap.manifest()["devices"]
        for key in self.TETRA_DEVICES:
            self.assertIn(key, devices)

    def test_every_tetra_device_is_established(self):
        # Measured by live SSH probe on 2026-12-08, corroborated by the 2026-12-07 rdma-flash
        # receipt that supersedes the earlier non-sudo guest record.
        devices = ap.manifest()["devices"]
        for key in self.TETRA_DEVICES:
            self.assertEqual(devices[key]["identity"]["status"], "established", key)

    def test_every_tetra_media_identity_is_measured(self):
        devices = ap.manifest()["devices"]
        for key in self.TETRA_DEVICES:
            self.assertEqual(devices[key]["media_identity"]["status"], "measured", key)

    def test_every_tetra_device_carries_a_numeric_discriminator(self):
        devices = ap.manifest()["devices"]
        for key in self.TETRA_DEVICES:
            disc = devices[key]["media_identity"]["discriminator"]
            self.assertGreater(disc["qd1_4k_randread_mean_us"], 0, key)
            self.assertGreater(disc["qd1_4k_randread_iops"], 0, key)

    def test_only_the_tetra_optane_is_guarded(self):
        for key in self.TETRA_DEVICES:
            guarded = ap.is_guarded(key, host="tetra")
            if key == "tetra-optane-900p-480g":
                self.assertTrue(guarded, key)
            else:
                self.assertFalse(guarded, key)

    def test_the_tetra_optane_measures_in_the_3d_xpoint_range(self):
        entry = ap.manifest()["devices"]["tetra-optane-900p-480g"]
        self.assertEqual(entry["media_class"], "3d-xpoint")
        disc = entry["media_identity"]["discriminator"]
        self.assertLessEqual(disc["qd1_4k_randread_p50_us"], 35.0)

    def test_the_tetra_optane_is_faster_than_every_tetra_ssd(self):
        devices = ap.manifest()["devices"]
        optane = devices["tetra-optane-900p-480g"]["media_identity"]["discriminator"]
        for key in self.TETRA_DEVICES:
            if key == "tetra-optane-900p-480g":
                continue
            ssd = devices[key]["media_identity"]["discriminator"]
            self.assertGreater(
                ssd["qd1_4k_randread_mean_us"], optane["qd1_4k_randread_mean_us"], key
            )

    def test_the_tetra_optane_row_exists_and_matches_its_role(self):
        # The operator granted blanket capability for this drive on 2026-12-08, so it carries
        # the same latency-sensitive allow list as the B550 Optane.
        allow = ap.policy()["allow"]
        self.assertEqual(
            sorted(allow["tetra-optane-900p-480g"]),
            ["inference-cache", "logs", "serving-model", "training-scratch"],
        )

    def test_the_other_tetra_drives_still_have_no_row(self):
        allow = ap.policy()["allow"]
        for key in self.TETRA_DEVICES:
            if key == "tetra-optane-900p-480g":
                continue
            self.assertNotIn(key, allow)

    def test_a_tetra_row_validates_clean(self):
        doc = {
            "schema": ap.POLICY_SCHEMA,
            "allow": {"tetra-optane-900p-480g": ["serving-model"]},
        }
        self.assertEqual(ap.policy_errors(doc), [])

    def test_cold_bulk_on_the_tetra_optane_is_refused(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "evidence" / "tetra_bulk.json"
            p.parent.mkdir(parents=True)
            p.write_text(
                json.dumps({"archive": "/mnt/optane/archives/old-model"}), encoding="utf-8"
            )
            violations = cap._undeclared(p, p.read_text(encoding="utf-8"), host="tetra")
            self.assertEqual(len(violations), 1)
            self.assertEqual(violations[0].code, "P1")
            self.assertIn("tetra-optane-900p-480g", violations[0].detail)


class TestOptaneManagement(unittest.TestCase):
    def test_the_optane_is_guarded_without_being_rotational(self):
        entry = ap.manifest()["devices"]["b550-p4800x-750g"]
        self.assertFalse(entry["rotational"])
        self.assertTrue(entry["placement_enforced"])
        self.assertTrue(ap.is_guarded("b550-p4800x-750g", host="b550"))

    def test_a_cold_bulk_default_on_the_optane_is_p6(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "tool.py"
            p.write_text('archive = "/mnt/optane/archives/old"\n', encoding="utf-8")
            violations = cap._code_defaults(p, p.read_text(encoding="utf-8"))
            self.assertEqual(len(violations), 1)
            self.assertEqual(violations[0].code, "P6")

    def test_a_bare_mount_root_default_is_not_p6(self):
        with tempfile.TemporaryDirectory() as raw:
            p = Path(raw) / "tool.py"
            p.write_text('root = "/mnt/optane"\n', encoding="utf-8")
            self.assertEqual(cap._code_defaults(p, p.read_text(encoding="utf-8")), [])


if __name__ == "__main__":
    unittest.main()
