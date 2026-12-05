"""Multi-row verify taps equal single-token replay taps, row by row (GPU, P4).

The drafter conditions on the four dspark taps of every committed position. A verify window's
row r must leave the taps a replay of that token at that position leaves, in the captured graph
widths and in the eager body alike. (Regression: the captured graph never wrote taps 0-2, and
the eager body snapshotted taps 0-1 of the window's last row into every row.)
Run: INK2_GPU_TESTS=1 python3 -m unittest tests.test_inkling2_verify_taps
"""
import json
import os
import unittest

import numpy as np

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
PACK = os.environ.get("INK2_TEST_PACK", os.path.expanduser("~/.kindi/pack"))
# k8v4 KV: any fp32/dp4a reorder between two numerically different paths flips KV rounding codes (a V code is
# 1/8 of its block max), so prefill-vs-replay differences are ~sqrt(noise * step), not ~noise. Bitwise paths
# (graph/eager verify vs replay) keep their exact gate; only the cross-numerics gate is widened (a wrong row or
# layer is O(1) off, far beyond it).
TEXT = "The quick brown fox jumps over the lazy dog. Count from one to twenty and explain."


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class VerifyTaps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.inkling2p.gen import Inkling2Backend
        man = json.load(open(os.path.join(PACK, "kindi_pack.json")))
        cls.b = Inkling2Backend(man, {"pack": PACK, "ctx": 1024}, log=lambda *a: None)
        cls.e = cls.b.eng
        ids = cls.b.tok.encode(TEXT)
        cls.pre, cls.seq = ids[:12], ids[12:16]
        e = cls.e
        e.reset()
        for t in cls.pre:
            e.replay(t)
        cls.ref = []
        for t in cls.seq:
            e.replay(t)
            cls.ref.append(e.xp.asnumpy(e.dspark_taps).copy())

    def window(self, graph):
        e = self.e
        e.reset()
        for t in self.pre:
            e.replay(t)
        saved = e.vgraphs_ready
        e.vgraphs_ready = saved and graph
        try:
            txn = e.verify_draft(self.seq[0], self.seq[1:])
            got = [e.xp.asnumpy(txn._tap_checkpoints[r + 1]) for r in range(len(self.seq))]
            e.commit_verify(txn, len(self.seq))
        finally:
            e.vgraphs_ready = saved
        return got

    def check(self, got, exact=True):
        for r, g in enumerate(got):
            for j in range(4):
                if exact:
                    np.testing.assert_array_equal(g[j], self.ref[r][j], err_msg="row %d tap %d" % (r, j))
                else:        # fp32 prefill math vs replay's dp4a: noise far below the tap's scale
                    err = np.linalg.norm(g[j] - self.ref[r][j]) / np.linalg.norm(self.ref[r][j])
                    self.assertLess(err, 0.15 if self.e.kvq else 1e-3, "row %d tap %d" % (r, j))

    def test_graph_window(self):
        self.assertTrue(self.e.vgraphs_ready)
        self.check(self.window(True))

    def test_eager_window(self):
        self.check(self.window(False))

    def test_prefill_rows_taps(self):
        e = self.e
        e.reset()
        for t in self.pre:
            e.replay(t)
        rows = e.prefill_rows(self.seq, taps=True)
        self.check([e.xp.asnumpy(r) for r in rows], exact=False)


if __name__ == "__main__":
    unittest.main()
