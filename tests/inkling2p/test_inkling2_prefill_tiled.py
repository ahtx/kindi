"""Tiled expert kernels in prefill windows (INK2_PREFILL_TILED): windows with >= INK2_TILED_MIN picks run natt_* (a thread owns a weight
row, a decoded unit is applied to up to 32 picks). Rows equal the lane-split natg kernels up to the fp32 summation order, so a
window gives the same top tokens and logits within a small tolerance, and the following decode replays stay close. The tiled path must
really run (kernel launch counter on the public NatKernels object) and must be OFF below the pick threshold and with the switch off.
GPU-gated, GSQ pack (native experts)."""
import os
import unittest

PACK = os.environ.get("INK2_GSQ_PACK", os.path.expanduser("~/.kindi/pack-gsq"))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1" and os.path.isdir(PACK)


_PIN = {}


def setUpModule():
    """This oracle compares batched prefill math with the per-row / verify path, which is only (bit-)equal with the fp16 kernels:
    pin the default-on int8-dp4a window attention and fp32-sgemm dense projections off here. Those paths have their own tests
    (tests/test_inkling2_prefill_attn_split.py, test_inkling2_dense_gemm.py) and the quality gates in ROADMAP-perf.md #2 / #11."""
    import kindi.inkling2p.engine as E
    for k in ("PREFILL_ATTN_DP4A", "PREFILL_DENSE_GEMM"):
        _PIN[k] = getattr(E, k)
        setattr(E, k, False)


def tearDownModule():
    import kindi.inkling2p.engine as E
    for k, v in _PIN.items():
        setattr(E, k, v)


@unittest.skipUnless(GPU, "GPU-gated: INK2_GPU_TESTS=1 and the GSQ pack")
class PrefillTiled(unittest.TestCase):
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

    def _run(self, tiled, B=64, stage=False):
        import cupy as cp
        e, ids = self.eng, self.ids
        e.prefill_tiled = tiled
        e.reset()
        e.slot_reset()
        nk = e._natk
        c0 = nk.tiled_calls if nk is not None else 0
        e.prefill_rows(ids[:B], stage=stage)
        win = cp.asnumpy(e.logits_buf).copy()
        calls = e._natk.tiled_calls - c0
        after = [cp.asnumpy(e.replay(t)).copy() for t in ids[B:B + 3]]
        e.prefill_tiled = True
        return win, after, calls

    def test_tiled_window_matches_natg_window(self):
        import numpy as np
        w0, a0, c0 = self._run(False)
        w1, a1, c1 = self._run(True)
        self.assertEqual(c0, 0)
        self.assertGreater(c1, 0)
        top0, top1 = np.argsort(w0)[-5:][::-1], np.argsort(w1)[-5:][::-1]
        self.assertEqual(int(top0[0]), int(top1[0]))
        self.assertGreaterEqual(len(set(top0.tolist()) & set(top1.tolist())), 4)
        rel = np.abs(w1 - w0).max() / np.abs(w0).max()
        self.assertLess(rel, 2e-2, "window logits rel diff %g" % rel)
        for i in range(len(a0)):
            self.assertEqual(int(np.argmax(a0[i])), int(np.argmax(a1[i])), "replay %d" % i)
            self.assertLess(np.abs(a1[i] - a0[i]).max() / np.abs(a0[i]).max(), 2e-2)

    def test_small_windows_keep_the_natg_kernels(self):
        _, _, calls = self._run(True, B=8)          # 64 picks < INK2_TILED_MIN (128)
        self.assertEqual(calls, 0)

    def test_staged_tiled_window_equals_unstaged_tiled_window(self):
        w0, a0, _ = self._run(True)
        w1, a1, _ = self._run(True, stage=True)
        self.assertEqual(w0.tobytes(), w1.tobytes())


if __name__ == "__main__":
    unittest.main()
