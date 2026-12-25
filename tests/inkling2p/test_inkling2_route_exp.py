"""INK2_ROUTE_EXP: opt-in routing experiments (fixed k, per-loop-pass k, dynamic cumulative-weight p). Default routing is unchanged:
with the env set and the all-8 config the logits are bitwise the env-less logits. GPU class: INK2_GPU_TESTS=1."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


def run(tag, env, d):
    e = dict(os.environ, INK2_KV="f16", **env)
    out = os.path.join(d, tag)
    r = subprocess.run([sys.executable, os.path.join(HERE, "route_driver.py"), out], env=e, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    with open(out + ".json") as f:
        st = json.load(f)
    return np.load(out + ".npz"), st


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class RouteExp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.plain, _ = run("plain", {}, cls.d)
        cls.exp, cls.st = run("exp", {"INK2_ROUTE_EXP": "1"}, cls.d)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, True)

    def test_default_unchanged(self):
        self.assertTrue(np.array_equal(self.plain["base"], self.exp["base"]))
        self.assertAlmostEqual(self.st["base"]["avg"], 8.0)

    def test_fixed_k(self):
        self.assertAlmostEqual(self.st["k6"]["avg"], 6.0, places=3)
        self.assertTrue(np.isfinite(self.exp["k6"]).all())
        self.assertFalse(np.array_equal(self.exp["k6"], self.exp["base"]))

    def test_per_loop_k(self):
        per = self.st["loops876"]["per_visit"]
        self.assertEqual(len(per), 48)
        self.assertTrue(all(abs(x - 8) < 1e-3 for x in per[:6]) and all(abs(x - 8) < 1e-3 for x in per[42:]))
        for a, k in ((6, 8), (18, 7), (30, 6)):
            self.assertTrue(all(abs(x - k) < 1e-3 for x in per[a:a + 12]), (k, per[a:a + 12]))

    def test_dynamic_p(self):
        a8, a9 = self.st["p80"]["avg"], self.st["p90"]["avg"]
        self.assertTrue(4.0 <= a8 < a9 < 8.0, (a8, a9))
        self.assertTrue(np.isfinite(self.exp["p90"]).all())


if __name__ == "__main__":
    unittest.main()
