"""serve/test_two_tier_gpu.py - the two-tier PCIe tie-break of the automatic layer split (#1608, from d1c11ccb1).

When the cards are within the 5% compute tie band (#1760) but sit on different PCIe links, the higher-link GPU
(Tier 1) orders ahead of the slower-link one (Tier 2), unless STRATA_GPU_TIER_SORT=0 or the config's
"tier_order" is "explicit".  No GPU or socket is needed: the scores are injected.

    python -m unittest serve.test_two_tier_gpu -v
"""
from __future__ import annotations

import io
import os
import unittest
from pathlib import Path
from unittest import mock

from serve.server import ordered_gpus


class TwoTierGpuTests(unittest.TestCase):
    def test_symmetric_and_single_gpu_unchanged(self):
        self.assertEqual(ordered_gpus({"gpu": 0, "args": []}, scores={0: 100.0}, pcie_scores={0: 3.94}), [0])
        self.assertEqual(ordered_gpus({"gpu": [0, 1], "args": []}, scores={0: 100.0, 1: 101.0},
                                      pcie_scores={0: 31.52, 1: 31.52}), [0, 1])
        self.assertEqual(ordered_gpus({"gpu": [0, 1], "args": []}, scores={0: 100.0, 1: 100.0}), [0, 1])
        # zero / unmeasured PCIe scores keep the config's order
        self.assertEqual(ordered_gpus({"gpu": [0, 1], "args": []}, scores={0: 100.0, 1: 100.0},
                                      pcie_scores={0: 0.0, 1: 0.0}), [0, 1])
        self.assertEqual(ordered_gpus({"gpu": [0, 1], "args": []}, scores={0: 100.0, 1: 100.0},
                                      pcie_scores={1: 31.52}), [0, 1])

    def test_asymmetric_pcie_places_the_higher_link_tier1_first(self):
        tied_compute = {0: 173000000.0, 1: 171500000.0}      # within the 5% tie band (dual 3090 Ti)
        tied_vram = {0: 24576, 1: 24576}
        asymmetric = {0: 3.94, 1: 31.52}                     # GPU0 Gen3 x4 vs GPU1 Gen4 x16
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(ordered_gpus({"gpu": [0, 1], "args": []}, tied_compute, tied_vram,
                                          pcie_scores=asymmetric), [1, 0])
            self.assertEqual(ordered_gpus({"gpu": [1, 0], "args": []}, tied_compute, tied_vram,
                                          pcie_scores=asymmetric), [1, 0])

    def test_the_env_and_the_config_can_keep_the_config_order(self):
        tied_compute = {0: 100.0, 1: 100.0}
        tied_vram = {0: 24576, 1: 24576}
        asymmetric = {0: 3.94, 1: 31.52}
        with mock.patch.dict(os.environ, {"STRATA_GPU_TIER_SORT": "0"}):
            self.assertEqual(ordered_gpus({"gpu": [0, 1], "args": []}, tied_compute, tied_vram,
                                          pcie_scores=asymmetric), [0, 1])
        self.assertEqual(ordered_gpus({"gpu": [0, 1], "args": [], "tier_order": "explicit"}, tied_compute,
                                      tied_vram, pcie_scores=asymmetric), [0, 1])

    def test_a_vram_mismatch_skips_the_tie_break(self):
        tied_compute = {0: 100.0, 1: 100.0}
        asymmetric = {0: 3.94, 1: 31.52}
        self.assertEqual(ordered_gpus({"gpu": [0, 1], "args": []}, tied_compute, {0: 24576, 1: 12288},
                                      pcie_scores=asymmetric), [0, 1])

    def test_a_compute_mismatch_keeps_the_speed_order(self):
        # outside the 5% band the #1352 rule wins: the faster card goes last, the PCIe tie-break is not consulted
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(ordered_gpus({"gpu": [0, 1], "args": []}, {0: 100.0, 1: 200.0}, {0: 24576, 1: 24576},
                                          pcie_scores={0: 31.52, 1: 3.94}), [0, 1])


if __name__ == "__main__":
    unittest.main()
