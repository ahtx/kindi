"""Conversation reuse and short prefill tails under INK2_HOST_RAM_MB: bitwise the uncapped run.

One subprocess per configuration (uncapped, 2000 MB, 0 MB; one engine at a time) drives tests/hostcap_reuse_driver.py through the
Kindi backend's public generate(): a fresh prompt, a follow-up that re-renders the reply (ring/conv rewind), the same follow-up with
nothing active (block-cache restore, files on NVMe), and 1- and 2-row prefill tails after a block restore and on a continued state.
GPU class: INK2_GPU_TESTS=1, pack ~/.kindi/pack-gsq.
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
    e = dict(os.environ, INK2_KV="k8v4")
    e.pop("INK2_HOST_RAM_MB", None)
    e.update(env)
    out = os.path.join(d, tag)
    r = subprocess.run([sys.executable, os.path.join(HERE, "hostcap_reuse_driver.py"), out], env=e, capture_output=True, text=True,
                       timeout=2400)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    with open(out + ".json") as f:
        rep = json.load(f)
    z = np.load(out + ".npz")
    return {k: z[k] for k in z.files}, rep


def differing(a, b):
    """names of requests whose logits are not bitwise equal"""
    assert sorted(a) == sorted(b)
    return [k for k in sorted(a) if not np.array_equal(a[k], b[k])]


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class HostCapReuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.full, cls.full_rep = run("full", {}, cls.d)
        cls.runs = {"2000": run("cap", {"INK2_HOST_RAM_MB": "2000"}, cls.d), "0": run("ssd", {"INK2_HOST_RAM_MB": "0"}, cls.d)}

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.d, True)

    def test_reuse_paths_are_the_ones_under_test(self):
        for rep in [self.full_rep] + [r for _, r in self.runs.values()]:
            self.assertEqual(rep["paths"]["rewind"], "rewind")
            self.assertEqual(rep["paths"]["blocks"], "blocks")
            self.assertGreaterEqual(rep["cached"]["blocks"], 2048)
            self.assertGreater(rep["block_health"]["blocks_restored_disk"], 0)       # restored from files, not RAM
            self.assertEqual(rep["paths"]["act_tail1"], "active")
            self.assertEqual(rep["paths"]["blk_tail1"], "blocks")
            self.assertEqual(rep["cached"]["blk_tail1"], 2048)                        # a 1-row tail after the restore
            self.assertEqual(rep["cached"]["blk_tail2"], 2048)                        # and a 2-row tail
            self.assertEqual(rep["cached"]["act_tail1"], 2049)
            self.assertEqual(rep["cached"]["act_tail2"], 2050)
        for _, rep in self.runs.values():
            self.assertIsNone(rep["hostcap_err"], rep["hostcap_err"])
            hc = rep["hostcap"]
            self.assertGreater(hc.get("sync_reads", 0) + hc.get("prefetch_reads", 0), 0)

    def test_capped_reuse_is_bitwise_uncapped(self):
        for cap, (lg, rep) in self.runs.items():
            self.assertEqual(differing(lg, self.full), [], "INK2_HOST_RAM_MB=%s: logits differ" % cap)
            self.assertEqual(rep["text"], self.full_rep["text"], "INK2_HOST_RAM_MB=%s: greedy text differs" % cap)
            self.assertEqual(rep["paths"], self.full_rep["paths"])
            self.assertEqual(rep["cached"], self.full_rep["cached"])

    def test_comparison_is_live(self):
        """mutation: one logit of one request flipped must be reported (proves the bitwise check bites)"""
        lg, _ = self.runs["2000"]
        bad = {k: v.copy() for k, v in lg.items()}
        bad["blk_tail1"].reshape(-1)[3] += 1e-3
        self.assertEqual(differing(bad, lg), ["blk_tail1"])


if __name__ == "__main__":
    unittest.main()
