"""Batched prefill window vs per-row replay with the PRODUCTION defaults (no pins): int8-dp4a window attention
(INK2_PREFILL_ATTN_DP4A), fixed-M fp32 sgemm dense projections (INK2_PREFILL_DENSE_GEMM), the tiled expert GEMM.

The bitwise oracles (test_inkling2_prefill_rows / _batch / _tiled / _q8_batched_rows / _attn) pin those flags off, because with them on a
window is no longer bit-equal to replay(). This module is what covers the batched path as shipped: through the public engine
calls (prefill_rows, replay, snapshot/restore) it checks that a window's last-row logits and the three replays after it
(the state the window left in the KV/ring/conv buffers) stay inside the numerics noise band of the per-row path.

Noise band. Under k8v4 a window is NOT near-bitwise to replay() even with the new kernels off: replay is the decode path (int8-activation
dp4a GEMVs, split-KV) and a window is the fp32 prefill path, so KL(replay || window) is 0.0004-0.04 per case on this model whatever the
flags are (measured, 4 cases below: flags both on 0.011 / 0.0004 / 0.016 / 0.014, dense off 0.011 / 0.0009 / 0.012 / 0.038, dp4a
off 0.014 / 0.0007 / 0.020 / 0.017). So a fixed KL bound would have to sit above that noise and would not see a small bug. The test
therefore compares the production window with the same window run with the two new flags OFF (the previously shipped numerics) against
the same replay reference, in the same process and on the same state: the production window must be no farther from replay than the old
window by more than a factor KL_RATIO plus KL_SLACK, and under KL_ABS (2.5x the largest legitimate value seen). Real bugs
are orders of magnitude above that (mutations: ROADMAP-perf.md #11 and the commit message).

GPU class: INK2_GPU_TESTS=1, pack ~/.kindi/pack-gsq (INK2_TEST_PACK), ctx 4096; run with the server stopped.
"""
import os
os.environ.setdefault("INK2_KV", "k8v4")    # the production KV format: the int8 dp4a window attention exists only for k8v4 (f16 KV runs the fp16 kernels)
import unittest

from tests.inkling2p import long_text

import numpy as np

PACK = os.environ.get("INK2_TEST_PACK", os.path.expanduser("~/.kindi/pack-gsq"))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"

KL_ABS = 0.1       # production window vs replay: 2.5x the largest value seen with either flag off (0.038)
KL_RATIO = 1.5     # production no farther from replay than the old numerics times this ...
KL_SLACK = 0.01    # ... plus this (the on/off pairs seen differ by up to 0.02 either way)
DL_RATIO = 1.5     # max|dlogit| to replay, same comparison: a wrong ring index moves a logit by 7 while its KL stays 0.004 (mutation), so the max is checked too
DL_SLACK = 1.0     # legitimate pairs seen: (2.26, 2.45), (1.44, 2.67), (2.09, 1.83), (2.81, 2.98) for (on, off)


def lsm(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def kl(ref, got):
    r, g = lsm(ref), lsm(got)
    return float((np.exp(r) * (r - g)).sum(-1).mean())


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class PrefillProduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        import kindi.inkling2p.engine as E
        cls.E = E
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 4096}, log=lambda *a, **kw: None)
        cls.b = cls.K.nanbeige
        text = long_text()
        cls.ids = [int(t) for t in cls.b.tok.encode(text[:20000])][:1700]

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.K = cls.b = None
        gc.collect()

    def _prefix(self, n0):
        eng = self.b.eng
        eng.reset()
        i = 0
        while i < n0:
            w = min(512, n0 - i)
            eng.prefill_rows(self.ids[i:i + w], taps=False, stage=True)
            i += w
        return eng.snapshot()

    def _window(self, st, n0, B, nxt, flags):
        """last-row logits of a B-row window + the logits of nxt replays after it, with the two flags set to `flags`"""
        import cupy as cp
        E, eng = self.E, self.b.eng
        old = (E.PREFILL_ATTN_DP4A, E.PREFILL_DENSE_GEMM)
        E.PREFILL_ATTN_DP4A = E.PREFILL_DENSE_GEMM = flags
        try:
            eng.restore(st)
            eng.prefill_rows(self.ids[n0:n0 + B], taps=False, stage=True)
        finally:
            E.PREFILL_ATTN_DP4A, E.PREFILL_DENSE_GEMM = old
        out = [cp.asnumpy(eng.logits_buf).astype(np.float32).copy()]
        out += [cp.asnumpy(eng.replay(t)).astype(np.float32).copy() for t in self.ids[n0 + B:n0 + B + nxt]]
        return np.stack(out)

    def _case(self, n0, B, nxt=3):
        import cupy as cp
        eng = self.b.eng
        st = self._prefix(n0)
        on = self._window(st, n0, B, nxt, True)
        off = self._window(st, n0, B, nxt, False)
        eng.restore(st)
        for t in self.ids[n0:n0 + B]:
            eng.replay(t)
        ref = [cp.asnumpy(eng.logits_buf).astype(np.float32).copy()]
        ref += [cp.asnumpy(eng.replay(t)).astype(np.float32).copy() for t in self.ids[n0 + B:n0 + B + nxt]]
        ref = np.stack(ref)
        k_on, k_off = kl(ref, on), kl(ref, off)
        print("\nPROD n0=%d B=%d: KL(replay||window) flags on %.5f off %.5f; max|dlogit| on %.3f off %.3f; top1 on %s" % (
            n0, B, k_on, k_off, np.abs(on - ref).max(), np.abs(off - ref).max(), (on.argmax(-1) == ref.argmax(-1)).tolist()), flush=True)
        return k_on, k_off, on, float(np.abs(on - ref).max()), float(np.abs(off - ref).max())

    def _check(self, n0, B):
        k_on, k_off, on, d_on, d_off = self._case(n0, B)
        self.assertTrue(np.isfinite(on).all())
        self.assertLess(k_on, KL_ABS, "n0=%d B=%d: KL to replay %g" % (n0, B, k_on))
        self.assertLessEqual(k_on, KL_RATIO * k_off + KL_SLACK,
                             "n0=%d B=%d: production window is farther from replay than the old numerics: %g vs %g" % (n0, B, k_on, k_off))
        self.assertLessEqual(d_on, DL_RATIO * d_off + DL_SLACK,
                             "n0=%d B=%d: max|dlogit| to replay %g vs %g with the old numerics" % (n0, B, d_on, d_off))

    def test_flags_are_the_production_defaults(self):
        self.assertTrue(self.b.eng.kvq, "the production KV format is k8v4 (INK2_KV); with f16 KV the dp4a attention is not used")
        self.assertTrue(self.E.PREFILL_ATTN_DP4A)
        self.assertTrue(self.E.PREFILL_DENSE_GEMM)

    def test_shallow_small_window(self):
        self._check(12, 33)

    def test_shallow_window_over_one_dense_chunk(self):
        self._check(12, 160)          # 160 rows = a full 128-row sgemm chunk plus a zero-padded one

    def test_deep_window_wraps_the_sliding_ring(self):
        self._check(1100, 64)         # n0 + B > 1031: the sliding layers read through the ring wrap

    def test_deep_full_window(self):
        self._check(1100, 512)        # four dense chunks, 17 key tiles per row group


if __name__ == "__main__":
    unittest.main()
