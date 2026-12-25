"""INK2_PREFILL_STREAM: prefill windows read experts without touching decode's slot cache.

GPU-gated (INK2_GPU_TESTS=1, Tesla P4, pack at ~/.kindi/pack). Oracle = the existing
prefill_rows path (slot staging, MULTI_M=4). Contracts, all through public engine calls:
 * logits and the next replays are bitwise equal to the slot-staged path (each row's
   reduction order is independent of how many members share a weight read);
 * the slot cache (owner/age/score, offset tables, stats) is untouched by a stream window;
 * the grouped kernels at M=8 match the per-pick kernels for the overflow shapes: one
   expert with 64 member rows, all 128 experts in the union, B > 8 members (NVFP4 + Q8).
"""
import os
os.environ.setdefault("INK2_REQ4_EXPERTS", "0")    # Q8-expert oracle: blocks 20-23 stay Q8_0 (default requantizes them to NVFP4)
os.environ["INK2_DP4A"] = "0"   # bitwise oracle vs replay(): prefill windows are fp32, so the decode side is pinned to fp32 too
import unittest

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class PrefillStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 256}, log=lambda *a, **kw: None)
        cls.ids = [int(t) for t in cls.K.nanbeige.tok.encode(
            "Explain why the sky is blue, in detail, with examples. " * 14)]
        cls.eng = cls.K.nanbeige.eng
        cls.eng.prefill_gemm = False    # bitwise stream-vs-staged oracle needs the order-preserving GEMV
        cls.eng.prefill_attn = False    # likewise the per-row attention kernels

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.K = cls.eng = None
        gc.collect()
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    def _run(self, stream, B, n0=12):
        import cupy as cp
        eng = self.eng
        eng.prefill_stream = stream
        eng.reset()
        for t in self.ids[:n0]:
            eng.replay(t)
        eng.prefill_rows(self.ids[n0:n0 + B])
        out = [cp.asnumpy(eng.logits_buf).copy()]
        for t in self.ids[n0 + B:n0 + B + 2]:
            out.append(cp.asnumpy(eng.replay(t)).copy())
        return out

    def tearDown(self):
        self.eng.prefill_stream = False

    def test_window_equals_slot_path(self):
        for B in (2, 9, 33, 64):
            ref = self._run(False, B)
            got = self._run(True, B)
            for i, (a, b) in enumerate(zip(got, ref)):
                self.assertEqual(a.tobytes(), b.tobytes(), "B=%d output %d" % (B, i))

    def _slot_state(self):
        import cupy as cp
        eng = self.eng
        st = {"stats": repr(eng.slot_stats())}
        for ty, p in eng.slot_pools.items():
            for k in ("owner", "age", "score", "tick"):
                st[(ty, k)] = cp.asnumpy(p[k]).tobytes()
        for k in ("off_tbl_gu", "off_tbl_dn", "off_tbl_q8_gu", "off_tbl_q8_dn"):
            st[k] = cp.asnumpy(getattr(eng, k)).tobytes()
        return st

    def test_slot_cache_untouched(self):
        eng = self.eng
        eng.prefill_stream = True
        eng.reset()
        for t in self.ids[:12]:
            eng.replay(t)
        before = self._slot_state()
        eng.prefill_rows(self.ids[12:12 + 64])
        after = self._slot_state()
        for k in before:
            self.assertEqual(before[k], after[k], "slot state %r changed" % (k,))

    def _x16(self, k, cols, seed):
        import cupy as cp
        return (cp.random.RandomState(seed).standard_normal((k, cols)) * 0.5).astype(cp.float16)

    def _ids(self, kind, k=512):
        import cupy as cp
        if kind == "one":                       # a single expert with every row of the window
            v = [7] * 64
        elif kind == "all":                     # the whole union: all 128 experts, 4 rows each
            v = [i % 128 for i in range(k)]
        else:                                   # skew: some experts have >8 members, some 1
            v = [(i * i) % 128 for i in range(k)]
        return cp.asarray(v, cp.int64)

    def test_grouped_overflow_shapes_w4(self):
        import cupy as cp
        eng, s = self.eng, self.eng.s
        for kind in ("one", "all", "skew"):
            ids = self._ids(kind)
            k = int(ids.shape[0])
            for which, rows, cols in (("gu", 2 * s.n_ff_exp, s.n_embd), ("dn", s.n_embd, s.n_ff_exp)):
                x = self._x16(k, cols, 3)
                ref = eng.w4_gemv_tbl(ids, x, rows, cols, cols // 64, 3, which)
                for M in (4, 8):
                    got = eng.w4_gemv_tbl_multi(ids, x, rows, cols, cols // 64, 3, which, M)
                    self.assertEqual(cp.asnumpy(got).tobytes(), cp.asnumpy(ref).tobytes(),
                                     "%s %s M=%d" % (kind, which, M))

    def test_grouped_overflow_shapes_q8(self):
        import cupy as cp
        eng, s = self.eng, self.eng.s
        ib = 21
        if eng.experts[ib].ty != 8:
            self.skipTest("block %d is not Q8" % ib)
        for kind in ("one", "all", "skew"):
            ids = self._ids(kind)
            k = int(ids.shape[0])
            for which, rows, cols in (("gu", 2 * s.n_ff_exp, s.n_embd), ("dn", s.n_embd, s.n_ff_exp)):
                x = self._x16(k, cols, 5)
                ref = eng.q8_gemv_tbl(ids, x, rows, cols, ib, which)
                got = eng.q8_gemv_grouped(ids, x, rows, cols, ib, which)
                self.assertEqual(cp.asnumpy(got).tobytes(), cp.asnumpy(ref).tobytes(), "%s %s" % (kind, which))


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class PrefillGemm(unittest.TestCase):
    """INK2_PREFILL_GEMM tiled grouped GEMM vs the current per-pick kernels (public engine calls).

    Summation order differs (16 k-slices + FP32 weights vs the lane-strided GEMV), so equality is
    toleranced: per output, |d| <= 2e-6 * max(|ref| over that row's matrix output). FP32 accumulation
    over <= 2304 terms of mixed sign errs ~2e-7 of that (measured); any dropped weight tile or member sub-tile
    moves outputs by O(0.1) of it, five orders over the bound."""
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 256}, log=lambda *a, **kw: None)
        cls.eng = cls.K.nanbeige.eng
        cls.eng.prefill_attn = False    # isolate the GEMM: the attention kernel has its own gate

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.K = cls.eng = None
        gc.collect()
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    SHAPES = {
        "n1": [5],
        "n8": [9] * 8,
        "n9": [9] * 9,
        "n33": [9] * 33 + [4, 4, 4],
        "n64": [9] * 64,
        "mixed": [(i * i) % 128 for i in range(512)],          # skew: counts 1..many
        "all128": [i % 128 for i in range(512)],               # whole union
        "skip": [-1, 3, -1, 3, 7, -1] + [11] * 20,             # -1 entries amid real groups
        "wide3000": [(i * 7) % 128 for i in range(3000)],      # a 375-row window (> 1024 picks): the 512-row windows of the exact mode's Q8 blocks
        "hot64": [7] * 64 + [(i * 5) % 128 for i in range(64)],  # one expert with all 64 rows' picks
    }

    def _check(self, ib, q8):
        import cupy as cp
        import numpy as np
        eng, s = self.eng, self.eng.s
        for name, v in self.SHAPES.items():
            ids = cp.asarray(v, cp.int64)
            k = len(v)
            for which, rows, cols, xdiv in (("gu", 2 * s.n_ff_exp, s.n_embd, 8), ("dn", s.n_embd, s.n_ff_exp, 1)):
                nx = (k + xdiv - 1) // xdiv
                x = (cp.random.RandomState(11).standard_normal((nx, cols)) * 0.5).astype(cp.float16)
                xk = cp.repeat(x, xdiv, axis=0)[:k]
                if q8:
                    ref = eng.q8_gemv_tbl(ids, xk, rows, cols, ib, which)
                else:
                    ref = eng.w4_gemv_tbl(ids, xk, rows, cols, cols // 64, ib, which)
                got = eng.expert_gemm(ids, x, rows, cols, ib, which, xdiv, q8)
                r, g = cp.asnumpy(ref).astype(np.float64), cp.asnumpy(got).astype(np.float64)
                self.assertEqual(r.shape, g.shape)
                bound = 2e-6 * max(np.abs(r).max(), 1e-6)
                err = np.abs(r - g).max()
                self.assertLessEqual(err, bound, "%s %s ib=%d maxerr %.3g bound %.3g" % (name, which, ib, err, bound))
                for i, e in enumerate(v):
                    if e < 0:
                        self.assertTrue((g[i] == 0).all(), "%s %s skip row %d" % (name, which, i))

    def test_w4_gemm_matches_gemv(self):
        self._check(3, False)

    def test_q8_gemm_matches_gemv(self):
        if self.eng.experts[21].ty != 8:
            self.fail("block 21 is not Q8")
        self._check(21, True)

    def test_window_greedy_close_to_stream_gemv(self):
        """prefill_rows with the GEMM: same top tokens and logits correlation 0.9995 vs the stream GEMV window."""
        import cupy as cp
        import numpy as np
        eng = self.eng
        ids = [int(t) for t in self.K.nanbeige.tok.encode("Explain why the sky is blue, in detail. " * 14)]
        outs = []
        for gemm in (False, True):
            eng.prefill_stream = True
            eng.prefill_gemm = gemm
            eng.reset()
            for t in ids[:12]:
                eng.replay(t)
            eng.prefill_rows(ids[12:12 + 64])
            outs.append(cp.asnumpy(eng.logits_buf).astype(np.float64).copy())
        eng.prefill_gemm = False
        a, b = outs
        self.assertEqual(int(a.argmax()), int(b.argmax()))
        # 24 layers of recurrent state amplify fp32 reorder noise to ~1e-2 of the logit scale; a wrong
        # expert output (dropped tile / sub-tile) decorrelates the logits entirely
        # k8v4 KV: the same fp32 reorder also flips KV rounding codes (see test_inkling2_kv_quant), so the bar is
        # 0.998 (a wrong expert output still decorrelates the logits far below it)
        self.assertGreater(float(np.corrcoef(a, b)[0, 1]), 0.998 if eng.kvq else 0.9995)
        self.assertEqual(set(np.argsort(a)[-3:]), set(np.argsort(b)[-3:]))


if __name__ == "__main__":
    unittest.main()
