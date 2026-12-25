"""Verify rows with batched dense attention projections == single-token replay, bitwise.

GPU-gated like test_inkling2_slot_cache: INK2_GPU_TESTS=1 on the P4 with the pack
at ~/.kindi/pack, ctx 256. A 4-row verify_draft + commit_verify(txn, 4) must leave
logits per row (and the post-window state, observed through the next token's
logits) bitwise equal to 4 single replay() steps from the same starting state.
"""
import os
import unittest

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class VerifyDenseBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 256}, log=lambda *a, **kw: None)
        cls.ids = cls.K.nanbeige.tok.encode("Explain why the sky is blue, in detail, with examples. " * 2)

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.K = None
        gc.collect()
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    def test_four_row_verify_equals_four_replays(self):
        import cupy as cp
        eng = self.K.nanbeige.eng
        ids = [int(t) for t in self.ids]
        n0 = 12
        eng.reset()
        for t in ids[:n0]:
            eng.replay(t)
        st = eng.snapshot()
        win = ids[n0:n0 + 4]
        txn = eng.verify_draft(win[0], win[1:])
        got = [cp.asnumpy(txn.logits[i]).copy() for i in range(4)]
        eng.commit_verify(txn, 4)
        nxt = ids[n0 + 4]
        after_v = cp.asnumpy(eng.replay(nxt)).copy()
        eng.restore(st)
        ref = [cp.asnumpy(eng.replay(t)).copy() for t in win]
        after_r = cp.asnumpy(eng.replay(nxt)).copy()
        for i in range(4):
            self.assertEqual(got[i].tobytes(), ref[i].tobytes(), "row %d logits" % i)
        self.assertEqual(after_v.tobytes(), after_r.tobytes(), "state after commit (next-token logits)")


if __name__ == "__main__":
    unittest.main()
