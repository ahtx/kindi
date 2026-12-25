"""INK2_ROUTE_MODE: DECODE-ONLY routing trim (p95 = dynamic cumulative-weight p=0.95, loops886 = core passes keep 8/8/6).  Prefill always routes
exactly; the trim is armed on the device after every prefill.  Public interface: Kindi backend _prepare_prompt + eng.replay, mode via the env
(INK2_ROUTE_MODE).  GPU class: INK2_GPU_TESTS=1 (one engine at a time; the server must be stopped).

Mutation switches (copy of the tree, see the report): drop the phase(False) in _prepare_prompt -> prefill logits differ; drop the
phase(True) -> decode keeps all 8 experts."""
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


def run(tag, mode, d):
    e = dict(os.environ, INK2_KV="f16")
    e.pop("INK2_ROUTE_EXP", None)
    if mode is None:
        e.pop("INK2_ROUTE_MODE", None)
    else:
        e["INK2_ROUTE_MODE"] = mode
    out = os.path.join(d, tag)
    r = subprocess.run([sys.executable, os.path.join(HERE, "route_mode_driver.py"), out], env=e, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    with open(out + ".json") as f:
        st = json.load(f)
    return np.load(out + ".npz"), st


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class RouteMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.off, cls.st_off = run("off", None, cls.d)
        cls.p95, cls.st_p95 = run("p95", "p95", cls.d)
        cls.l886, cls.st_l886 = run("l886", "loops886", cls.d)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, True)

    def test_off_has_no_trim_machinery(self):
        self.assertFalse(self.st_off["has_cfg"])
        self.assertEqual(self.st_off["mode"], "off")

    def test_prefill_exact_in_every_mode(self):
        for name in ("p1_prefill", "p2_prefill"):
            self.assertTrue(np.array_equal(self.off[name], self.p95[name]), name + " p95")
            self.assertTrue(np.array_equal(self.off[name], self.l886[name]), name + " loops886")

    def test_p95_decode_is_trimmed_after_each_prefill(self):
        for p in ("p1", "p2"):
            avg = self.st_p95[p]["avg"]
            self.assertTrue(4.0 <= avg < 7.9, (p, avg))
            self.assertFalse(np.array_equal(self.off[p + "_decode"], self.p95[p + "_decode"]), p)
            self.assertTrue(np.isfinite(self.p95[p + "_decode"]).all())

    def test_loops886_decode_per_pass(self):
        for p in ("p1", "p2"):
            per = self.st_l886[p]["per_visit"]
            self.assertEqual(len(per), 48)
            for a, k in ((0, 8), (6, 8), (18, 8), (30, 6), (42, 8)):
                n = 6 if a in (0, 42) else 12
                self.assertTrue(all(abs(x - k) < 1e-3 for x in per[a:a + n]), (p, k, per[a:a + n]))
            self.assertFalse(np.array_equal(self.off[p + "_decode"], self.l886[p + "_decode"]), p)


if __name__ == "__main__":
    unittest.main()
