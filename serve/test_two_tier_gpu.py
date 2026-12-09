"""Unit tests for two-tier asymmetric GPU detection and ordering (no GPU or socket bind)."""
from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import child_env, gpu_pcie_scores, ordered_gpus  # noqa: E402


class TwoTierGpuTests(unittest.TestCase):
    def test_symmetric_and_single_gpu_unchanged(self):
        self.assertEqual(
            ordered_gpus({"gpu": 0, "args": []}, scores={0: 100.0}, pcie_scores={0: 3.94}),
            [0],
        )
        self.assertEqual(
            ordered_gpus(
                {"gpu": [0, 1], "args": []},
                scores={0: 100.0, 1: 101.0},
                pcie_scores={0: 31.52, 1: 31.52},
            ),
            [0, 1],
        )
        self.assertEqual(
            ordered_gpus({"gpu": [0, 1], "args": []}, scores={0: 100.0, 1: 100.0}),
            [0, 1],
        )
        # Zero/unmeasured PCIe scores keep original order
        self.assertEqual(
            ordered_gpus(
                {"gpu": [0, 1], "args": []},
                scores={0: 100.0, 1: 100.0},
                pcie_scores={0: 0.0, 1: 0.0},
            ),
            [0, 1],
        )
        self.assertEqual(
            ordered_gpus(
                {"gpu": [0, 1], "args": []},
                scores={0: 100.0, 1: 100.0},
                pcie_scores={1: 31.52},
            ),
            [0, 1],
        )

    def test_asymmetric_pcie_places_higher_link_tier1_first(self):
        cfg = {"gpu": [0, 1], "args": []}
        tied_compute = {0: 173000000.0, 1: 171500000.0}  # within 5% tie band (dual 3090 Ti)
        tied_vram = {0: 24576, 1: 24576}
        asymmetric_pcie = {0: 3.94, 1: 31.52}  # GPU0 Gen3 x4 vs GPU1 Gen4 x16
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(ordered_gpus(cfg, tied_compute, tied_vram, asymmetric_pcie), [1, 0])
            self.assertEqual(
                ordered_gpus({"gpu": [1, 0], "args": []}, tied_compute, tied_vram, asymmetric_pcie),
                [1, 0],
            )

    def test_vram_or_compute_mismatch_skips_tier_tiebreak(self):
        tied_compute = {0: 100.0, 1: 100.0}
        asymmetric_pcie = {0: 3.94, 1: 31.52}
        # Outside 5% VRAM tie band: keep config order
        self.assertEqual(
            ordered_gpus(
                {"gpu": [0, 1], "args": []},
                tied_compute,
                {0: 24576, 1: 12288},
                asymmetric_pcie,
            ),
            [0, 1],
        )
        # Outside 5% compute tie band: existing #1352 compute ordering (faster compute card last)
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(
                ordered_gpus(
                    {"gpu": [1, 0], "args": []},
                    {0: 200.0, 1: 100.0},
                    None,
                    asymmetric_pcie,
                ),
                [1, 0],
            )
            self.assertEqual(
                ordered_gpus(
                    {"gpu": [0, 1], "args": []},
                    {0: 200.0, 1: 100.0},
                    None,
                    asymmetric_pcie,
                ),
                [1, 0],
            )

    def test_opt_outs(self):
        tied_compute = {0: 100.0, 1: 100.0}
        tied_vram = {0: 24576, 1: 24576}
        asymmetric_pcie = {0: 3.94, 1: 31.52}
        self.assertEqual(
            ordered_gpus(
                {"gpu": [0, 1], "args": [], "tier_order": "explicit"},
                tied_compute,
                tied_vram,
                asymmetric_pcie,
            ),
            [0, 1],
        )
        self.assertEqual(
            ordered_gpus(
                {"gpu": [0, 1], "args": [], "gpu_order": "as_given"},
                tied_compute,
                tied_vram,
                asymmetric_pcie,
            ),
            [0, 1],
        )
        with mock.patch.dict(os.environ, {"STRATA_GPU_TIER_SORT": "0"}):
            self.assertEqual(
                ordered_gpus({"gpu": [0, 1], "args": []}, tied_compute, tied_vram, asymmetric_pcie),
                [0, 1],
            )

    def test_gpu_pcie_scores_fallbacks_and_nvidia_smi(self):
        self.assertEqual(gpu_pcie_scores([]), {})
        with mock.patch("serve.server.subprocess.run", side_effect=FileNotFoundError), \
                mock.patch("serve.server.os.path.isdir", return_value=False):
            self.assertEqual(gpu_pcie_scores([0, 1]), {0: 0.0, 1: 0.0})

        bad = subprocess.CompletedProcess(["nvidia-smi"], 1, stdout="", stderr="err")
        with mock.patch("serve.server.subprocess.run", return_value=bad), \
                mock.patch("serve.server.os.path.isdir", return_value=False):
            self.assertEqual(gpu_pcie_scores([0, 1]), {0: 0.0, 1: 0.0})

        partial = subprocess.CompletedProcess(
            ["nvidia-smi"], 0, stdout="0, [N/A], 4\n1, 4, 16\n", stderr="",
        )
        with mock.patch("serve.server.subprocess.run", return_value=partial), \
                mock.patch("serve.server.os.path.isdir", return_value=False):
            sc = gpu_pcie_scores([0, 1])
            self.assertEqual(sc[0], 0.0)
            self.assertGreater(sc[1], 30.0)

        good = subprocess.CompletedProcess(
            ["nvidia-smi"], 0, stdout="0, 3, 4\n1, 4, 16\n", stderr="",
        )
        with mock.patch("serve.server.subprocess.run", return_value=good), \
                mock.patch("serve.server.os.path.isdir", return_value=False):
            sc = gpu_pcie_scores([0, 1])
            self.assertGreater(sc[1], sc[0])
            self.assertAlmostEqual(sc[0], 3.94, places=2)
            self.assertAlmostEqual(sc[1], 31.52, places=2)

    def test_gpu_pcie_scores_sysfs_upstream_bottleneck(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # GPU 0 behind a Gen3 x4 upstream bridge even though endpoint reports Gen4 x16
            bridge = root / "pci0000:00" / "0000:00:01.2"
            ep0 = bridge / "0000:04:00.0"
            ep0.mkdir(parents=True)
            (bridge / "max_link_speed").write_text("8.0 GT/s PCIe\n", encoding="utf-8")
            (bridge / "max_link_width").write_text("4\n", encoding="utf-8")
            (ep0 / "max_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
            (ep0 / "max_link_width").write_text("16\n", encoding="utf-8")
            # GPU 1 directly on CPU Gen4 x16
            ep1 = root / "pci0000:00" / "0000:01:00.0"
            ep1.mkdir(parents=True)
            (ep1 / "max_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
            (ep1 / "max_link_width").write_text("16\n", encoding="utf-8")

            sysfs = root / "devices"
            sysfs.mkdir()
            os.symlink(ep1, sysfs / "0000:01:00.0")
            os.symlink(ep0, sysfs / "0000:04:00.0")

            with mock.patch("serve.server.subprocess.run", side_effect=FileNotFoundError):
                sc = gpu_pcie_scores([0, 1], sysfs_root=str(sysfs))
            self.assertGreater(sc[0], sc[1])  # 0000:01:00.0 is Gen4 x16, 0000:04:00.0 is Gen3 x4
            self.assertAlmostEqual(sc[0], 31.52, places=2)
            self.assertAlmostEqual(sc[1], 3.94, places=2)

    def test_child_env_uses_live_tier_sort(self):
        with mock.patch("serve.server.gpu_speed_scores", return_value={0: 100.0, 1: 100.0}), \
                mock.patch("serve.server.gpu_vram_mib", return_value={0: 24576, 1: 24576}), \
                mock.patch("serve.server.gpu_pcie_scores", return_value={0: 3.94, 1: 31.52}), \
                mock.patch("sys.stdout", new_callable=io.StringIO):
            env = child_env({"gpu": [0, 1], "args": []})
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1,0")
            self.assertEqual(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")

            env_explicit = child_env({"gpu": [0, 1], "args": [], "tier_order": "explicit"})
            self.assertEqual(env_explicit["CUDA_VISIBLE_DEVICES"], "0,1")


if __name__ == "__main__":
    unittest.main()
