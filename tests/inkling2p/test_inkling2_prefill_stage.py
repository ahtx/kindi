"""Staged prefill windows (INK2_PREFILL_STAGE): each visit's expert union is DMA'd host -> card once and the grouped
kernels read VRAM. The bytes are the same, so a staged window is bitwise an unstaged one (logits_buf and the following
replays); the decode slot region was the staging area, so afterwards the slot cache must be empty and valid (a replay
that claims slots gives the same logits as without staging). GPU-gated, GSQ pack (native experts + slots)."""
import os
import unittest

PACK = os.environ.get("INK2_GSQ_PACK", os.path.expanduser("~/.kindi/pack-gsq"))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1" and os.path.isdir(PACK)


@unittest.skipUnless(GPU, "GPU-gated: INK2_GPU_TESTS=1 and the GSQ pack")
class PrefillStage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 512}, log=lambda *a, **kw: None)
        b = cls.K.nanbeige
        cls.eng = b.eng
        cls.ids = [int(t) for t in b.tok.encode("Explain why the sky is blue, in detail, with examples. " * 14)]

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.K = cls.eng = None
        gc.collect()

    def _run(self, stage, n0=12, B=48, nxt=3):
        import cupy as cp
        e, ids = self.eng, self.ids
        e.reset()
        e.slot_reset()
        for t in ids[:n0]:
            e.replay(t)                                      # claims slots: the cache is warm
        e.prefill_rows(ids[n0:n0 + B], stage=stage)
        win = cp.asnumpy(e.logits_buf).copy()
        after = [cp.asnumpy(e.replay(t)).copy() for t in ids[n0 + B:n0 + B + nxt]]
        return win, after

    def test_staged_window_is_bitwise_the_unstaged_one_and_slots_stay_valid(self):
        w0, a0 = self._run(False)
        w1, a1 = self._run(True)
        self.assertTrue(self.eng._stage_dirty is False)
        self.assertEqual(w0.tobytes(), w1.tobytes(), "window logits")
        for i in range(len(a0)):
            self.assertEqual(a0[i].tobytes(), a1[i].tobytes(), "replay %d after the window" % i)

    def test_staged_window_empties_the_slot_cache(self):
        import numpy as np
        e = self.eng
        e.reset()
        for t in self.ids[:12]:
            e.replay(t)
        self.assertTrue(any(int((p["owner"] >= 0).sum()) for p in e.slot_pools.values()), "warm cache precondition")
        e.prefill_rows(self.ids[12:44], stage=True)
        for p in e.slot_pools.values():
            self.assertTrue(bool((p["owner"] < 0).all()))
            for live, pristine in zip(p["tbl"], p["tbl0"]):
                self.assertTrue(np.array_equal(live.get(), pristine.get()))


if __name__ == "__main__":
    unittest.main()
