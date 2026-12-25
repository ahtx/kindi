"""INK2_HOST_RAM_MB: host expert RAM is capped and the rest is read from NVMe (O_DIRECT) - with bitwise the uncapped output.

Public interface only: the Kindi backend's prefill + captured-graph decode in a subprocess per configuration (one engine at a
time), the process's own smaps_rollup, and the engine's hostcap stats. GPU class: INK2_GPU_TESTS=1, pack ~/.kindi/pack-gsq.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


def run(tag, env, d):
    e = dict(os.environ, INK2_KV="k8v4", **env)
    e.pop("INK2_HOST_RAM_MB", None)
    e.update(env)
    out = os.path.join(d, tag)
    r = subprocess.run([sys.executable, os.path.join(HERE, "hostcap_driver.py"), out], env=e, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    with open(out + ".json") as f:
        rep = json.load(f)
    return np.load(out + ".npy"), rep


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class HostCap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.full, cls.full_rep = run("full", {}, cls.d)
        cls.cap, cls.cap_rep = run("cap", {"INK2_HOST_RAM_MB": "2000"}, cls.d)
        cls.ssd, cls.ssd_rep = run("ssd", {"INK2_HOST_RAM_MB": "0"}, cls.d)

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.d, True)

    def test_capped_is_bitwise_uncapped(self):
        for name, L, rep in (("2000MB", self.cap, self.cap_rep), ("0MB", self.ssd, self.ssd_rep)):
            self.assertIsNone(rep["hostcap_err"], rep["hostcap_err"])
            self.assertEqual(L.shape, self.full.shape)
            self.assertTrue(np.array_equal(L, self.full), "%s: logits differ, max abs %g" % (name, np.abs(L - self.full).max()))

    def test_ssd_path_is_exercised(self):
        for rep in (self.cap_rep, self.ssd_rep):
            hc = rep["hostcap"]
            self.assertIsNotNone(hc)
            self.assertGreater(hc.get("sync_reads", 0) + hc.get("prefetch_reads", 0), 0)
            self.assertGreater(hc.get("stage_ssd_experts", 0), 0)
        self.assertEqual(self.ssd_rep["hostcap"]["resident"], 0)

    def test_rss_respects_cap(self):
        full, cap, ssd = self.full_rep["anon_mib"], self.cap_rep["anon_mib"], self.ssd_rep["anon_mib"]
        # the uncapped arena is ~7.6 GB; the capped run's anonymous memory drops by about that much less the cap
        self.assertLess(cap, full - 4500, (full, cap))
        self.assertLess(ssd, cap, (cap, ssd))
        # the engine-controlled host tier (residents + ring) is within the cap, but for the ring floor
        self.assertLessEqual(self.cap_rep["hostcap"]["total_mib"], 2000 + 700)


if __name__ == "__main__":
    unittest.main()
