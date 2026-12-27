#!/usr/bin/env python3
"""Colocated tests for the KV tier config preflight: every rule must fail loudly."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import check_kv_tier_config as kvtc  # noqa: E402

SCRIPT = SCRIPTS / "check_kv_tier_config.py"


def _args(
    changes: dict[str, str | None] | None = None, extra: list[str] | None = None
) -> list[str]:
    """The valid engine args with the named flags changed; a None value drops the flag."""
    flags = dict(kvtc.BASE_FLAGS)
    if changes:
        flags.update(changes)
    args: list[str] = []
    for name, value in flags.items():
        if value is None:
            continue
        args.append(name)
        args.append(str(value))
    return [*args, *(extra or [])]


def _rules(violations: list[kvtc.Violation]) -> set[str]:
    return {violation.rule for violation in violations}


class TestValidConfig(unittest.TestCase):
    def test_a_valid_config_has_no_violation(self):
        self.assertEqual(kvtc.check_args(_args(), "config.json"), [])

    def test_a_config_without_the_tier_is_not_checked(self):
        args = _args({"--kv-tier": None, "--kv-resident": None, "--vram-reserve-mib": None})
        self.assertEqual(kvtc.check_args(args, "config.json"), [])


class TestRules(unittest.TestCase):
    def test_r1_needs_a_resident_window(self):
        found = kvtc.check_args(_args({"--kv-resident": None}), "config.json")
        self.assertEqual(_rules(found), {"R1"})

    def test_r1_needs_the_engine_minimum(self):
        found = kvtc.check_args(_args({"--kv-resident": "8192"}), "config.json")
        self.assertEqual(_rules(found), {"R1"})
        self.assertIn("20480", found[0].message)

    def test_r2_needs_an_explicit_reserve(self):
        found = kvtc.check_args(_args({"--vram-reserve-mib": None}), "config.json")
        self.assertEqual(_rules(found), {"R2"})

    def test_r2_needs_the_minimum_reserve(self):
        found = kvtc.check_args(_args({"--vram-reserve-mib": "256"}), "config.json")
        self.assertEqual(_rules(found), {"R2"})
        self.assertIn("512", found[0].message)

    def test_r2_cites_the_live_reserve_logic(self):
        found = kvtc.check_args(_args({"--vram-reserve-mib": None}), "config.json")
        self.assertIn("src/program/generate.cpp:6237-6254", found[0].message)

    def test_r3_needs_an_absolute_path(self):
        found = kvtc.check_args(_args({"--kv-tier": "kv-tier"}), "config.json")
        self.assertEqual(_rules(found), {"R3"})

    def test_r3_refuses_the_filesystem_root(self):
        found = kvtc.check_args(_args({"--kv-tier": "/"}), "config.json")
        self.assertEqual(_rules(found), {"R3"})

    def test_r3_refuses_a_parent_step(self):
        found = kvtc.check_args(
            _args({"--kv-tier": "/mnt/optane/../strata-kv-tier"}), "config.json"
        )
        self.assertEqual(_rules(found), {"R3"})

    def test_r3_refuses_a_mount_root(self):
        found = kvtc.check_args(_args({"--kv-tier": "/mnt/optane"}), "config.json", {"/mnt/optane"})
        self.assertEqual(_rules(found), {"R3"})

    def test_r4_needs_one_group_per_layer(self):
        found = kvtc.check_args(_args({"--kv-tier-l1": "0"}), "config.json")
        self.assertEqual(_rules(found), {"R4"})

    def test_r5_refuses_a_batched_run(self):
        found = kvtc.check_args(_args(extra=["--batch", "4"]), "config.json")
        self.assertEqual(_rules(found), {"R5"})

    def test_r5_refuses_a_layer_split(self):
        found = kvtc.check_args(_args(extra=["--layer-split", "24,36"]), "config.json")
        self.assertEqual(_rules(found), {"R5"})

    def test_r5_cites_the_live_tier_refusal(self):
        batched = kvtc.check_args(_args(extra=["--batch", "4"]), "config.json")
        self.assertIn("src/program/generate.cpp:3132-3137", batched[0].message)
        split = kvtc.check_args(_args(extra=["--layer-split", "24,36"]), "config.json")
        self.assertIn("src/program/generate.cpp:3132-3137", split[0].message)

    def test_r6_refuses_a_duplicated_flag(self):
        found = kvtc.check_args(_args(extra=["--max-context", "65536"]), "config.json")
        self.assertEqual(_rules(found), {"R6"})

    def test_r6_allows_the_engines_repeatable_flags(self):
        args = _args(extra=["--native-dense-gguf", "/models/second.gguf"])
        self.assertEqual(kvtc.check_args(args, "config.json"), [])


class TestConfigFiles(unittest.TestCase):
    def _write(self, directory: Path, args: list[str]) -> Path:
        path = directory / "config.json"
        path.write_text(json.dumps({"args": args}), encoding="utf-8")
        return path

    def test_a_valid_config_file_passes(self):
        with tempfile.TemporaryDirectory() as name:
            path = self._write(Path(name), _args())
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertIn("PASS kv-tier-config", completed.stdout)

    def test_a_broken_config_names_its_path_and_rule(self):
        with tempfile.TemporaryDirectory() as name:
            path = self._write(Path(name), _args({"--kv-resident": "8192"}))
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 1)
            self.assertIn(f"FAIL kv-tier-config: {path}:R1 ", completed.stdout)

    def test_a_config_without_args_is_reported(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "config.json"
            path.write_text(json.dumps({"engine": "strata"}), encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 1)
            self.assertIn("FAIL kv-tier-config: ", completed.stdout)


class TestJsonReport(unittest.TestCase):
    def test_the_json_report_has_its_documented_shape(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "config.json"
            path.write_text(
                json.dumps({"args": _args({"--kv-resident": "8192"})}), encoding="utf-8"
            )
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), "--json", str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 1)
            report = json.loads(completed.stdout)
        self.assertEqual(report["schema"], "strata-kv-tier-config-v1")
        self.assertFalse(report["passed"])
        self.assertEqual(report["checked"], 1)
        self.assertEqual(len(report["configs"]), 1)
        entry = report["configs"][0]
        self.assertEqual(entry["source"], "config")
        self.assertTrue(entry["kv_tier"])
        self.assertEqual(entry["violations"], 1)
        self.assertEqual(entry["arg_count"], len(_args()))
        self.assertEqual(len(report["violations"]), 1)
        violation = report["violations"][0]
        self.assertEqual(violation["rule"], "R1")
        self.assertEqual(set(violation), {"config", "rule", "message"})
        self.assertTrue(violation["message"])

    def test_a_valid_config_reports_passed(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "config.json"
            path.write_text(json.dumps({"args": _args()}), encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), "--json", str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0)
            report = json.loads(completed.stdout)
        self.assertTrue(report["passed"])
        self.assertEqual(report["violations"], [])


class TestSelfTest(unittest.TestCase):
    def test_the_built_in_cases_pass(self):
        for name, passed, detail in kvtc.self_test():
            self.assertTrue(passed, f"{name}: {detail}")

    def test_the_self_test_exits_zero(self):
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "--self-test"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("PASS kv-tier-config", completed.stdout)
