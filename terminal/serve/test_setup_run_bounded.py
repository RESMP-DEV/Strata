"""serve/test_setup_run_bounded.py - the installer's bounded build step (#1608, from 53827fd0e).

`setup.py run_bounded` gives a build a time limit and a heartbeat: a long build says it is still alive, and one
that overruns the limit is ended and reported instead of hanging the console for good.

    python -m unittest serve.test_setup_run_bounded -v
"""
from __future__ import annotations

import importlib.util
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def load_setup():
    spec = importlib.util.spec_from_file_location("strata_setup_for_run_bounded", ROOT / "setup.py")
    module = importlib.util.module_from_spec(spec)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(module)
    return module


class RunBounded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.setup = load_setup()

    def test_a_command_that_finishes_returns_its_result(self):
        r = self.setup.run_bounded([sys.executable, "-c", "print('ok')"], timeout=30)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.args[0], sys.executable)

    def test_a_command_that_overruns_is_ended_and_reported(self):
        started = time.monotonic()
        with mock.patch.object(self.setup, "BUILD_BEAT_S", 0.05):
            with self.assertRaises(SystemExit):
                self.setup.run_bounded([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.2)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 10, "the overrun is ended at the bound, not waited for")
        self.assertGreaterEqual(elapsed, 0.15)

    def test_the_quiet_path_is_bounded_too(self):
        with self.assertRaises(SystemExit):
            self.setup.run_bounded([sys.executable, "-c", "import time; time.sleep(30)"],
                                   quiet=True, timeout=0.2)

    def test_the_build_timeout_comes_from_the_environment(self):
        with mock.patch.dict("os.environ", {"STRATA_BUILD_TIMEOUT_S": "7"}):
            module = load_setup()
        self.assertEqual(module.BUILD_TIMEOUT_S, 7.0)

    def test_the_build_timeout_defaults_to_a_healthy_build(self):
        with mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("STRATA_BUILD_TIMEOUT_S", None)
            module = load_setup()
        self.assertEqual(module.BUILD_TIMEOUT_S, 3600.0)


if __name__ == "__main__":
    unittest.main()
