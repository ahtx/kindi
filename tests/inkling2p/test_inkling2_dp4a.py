"""dp4a GEMVs over int8-quantised activations (INK2_DP4A): NVFP4 experts, Q8 dense/head, Q8 experts.

GPU-gated (INK2_GPU_TESTS=1, Tesla P4, pack at ~/.kindi/pack); run ONE class per process:
  INK2_GPU_TESTS=1 python3 -m unittest tests.test_inkling2_dp4a.Dp4aW4
  INK2_GPU_TESTS=1 python3 -m unittest tests.test_inkling2_dp4a.Dp4aQ8
Everything goes through the engine's public calls (w4_gemv_tbl, _q8_gemv, q8_gemv_tbl), with eng.dp4a flipped.

Three oracles:
 * FP64 numpy of the SAME quantised math: x -> int8 per 32 (scale amax/127, rint), weights decoded from the
   arena bytes, y = w . (xq * xs). The kernel's only departure is fp32 rounding of ~100 group terms:
   |err| <= 1e-5 * sum|terms| (100 roundings * 6e-8 = 6e-6, rounded up).
 * "lossless x": x = integer * 2^k with a +-127 in every 32-block quantises exactly, so dp4a must equal the
   fp32 kernel up to summation order only: |err| <= 2e-4 * max|y|.
 * a real x against the fp32 kernel with the rigorous quantisation bound sum_i |w_i| * xs_blk / 2 (+1e-5 abssum).
"""
import os
os.environ.setdefault("INK2_REQ4_EXPERTS", "0")    # Q8-expert oracle: blocks 20-23 stay Q8_0 (default requantizes them to NVFP4)
import unittest

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
KV = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]


def np_quant(x, perm):
    """x (rows, cols) fp16 -> (xq int8 (rows, cols), xs fp32 (rows, cols/32)), same fp32 ops as quant_x8"""
    import numpy as np
    r, c = x.shape
    v = x.astype(np.float32).reshape(r, c // 32, 32)
    am = np.abs(v).max(2)
    inv = np.where(am > 0, np.float32(127) / np.where(am > 0, am, 1), 0).astype(np.float32)
    q = np.rint(v * inv[:, :, None]).astype(np.int8)
    xs = (am * np.float32(1.0 / 127.0)).astype(np.float32)
    if perm:
        q = q.reshape(r, c // 16, 16)
        out = np.empty_like(q)
        for e in range(16):
            out[:, :, 2 * e if e < 8 else 2 * (e - 8) + 1] = q[:, :, e]
        q = out
    return q.reshape(r, c), xs


def lossless_x(rng, k, cols, scale_log2=-4):
    """fp16 rows that quantise exactly: integers * 2^k, a +-127 in every 32-block"""
    import numpy as np
    n = rng.randint(-127, 128, (k, cols // 32, 32))
    n[:, :, 0] = np.where(rng.rand(k, cols // 32) < 0.5, 127, -127)
    sh = rng.randint(-2, 3, (k, cols // 32, 1))
    return (n * 2.0 ** (scale_log2 + sh)).reshape(k, cols).astype(np.float16)


def _boot(cls, ctx=256):
    from kindi.server import Kindi
    cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": ctx}, log=lambda *a, **kw: None)
    cls.eng = cls.K.nanbeige.eng
    cls.eng.dp4a = False
    cls.eng.dp4a_x2 = False


def _free(cls):
    import gc
    cls.K = cls.eng = None
    gc.collect()
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class Dp4aW4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _boot(cls)

    @classmethod
    def tearDownClass(cls):
        _free(cls)

    def _ib(self):
        return next(i for i in range(len(self.eng.experts)) if self.eng.experts[i].ty != 8)

    def _resident(self, ib, n=8):
        import cupy as cp
        eng = self.eng
        g = cp.asnumpy(eng.off_tbl_gu).reshape(-1)[ib * 128:(ib + 1) * 128]
        d = cp.asnumpy(eng.off_tbl_dn).reshape(-1)[ib * 128:(ib + 1) * 128]
        ok = [e for e in range(128) if g[e] >= 0 and d[e] >= 0][:n]
        self.assertEqual(len(ok), n)
        return ok

    def _weights(self, ib, e, which, rows, nblk):
        """decoded fp64 (rows, nblk*64) weights of expert e (arena planes -> value * ue * alpha)"""
        import cupy as cp
        import numpy as np
        import kindi.inkling2p.loader as base
        eng = self.eng
        tbl = eng.off_tbl_gu if which == "gu" else eng.off_tbl_dn
        arena = eng.arena_gu if which == "gu" else eng.arena_dn
        o = int(tbl.reshape(-1)[ib * 128 + e])
        self.assertGreaterEqual(o, 0)
        a = float((eng.alpha_tbl_gu if which == "gu" else eng.alpha_tbl_dn).reshape(-1)[ib * 128 + e])
        raw = cp.asnumpy(arena[o:o + rows * nblk * 36]).view(np.uint32).reshape(rows, 9, nblk)
        sc = np.ascontiguousarray(raw[:, 0, :]).view(np.uint8).reshape(rows, nblk, 4)
        ue = base._UE4M3.astype(np.float64)[sc]                       # (rows, nblk, 4 groups)
        by = np.ascontiguousarray(raw[:, 1:, :]).view(np.uint8).reshape(rows, 8, nblk, 4)
        w = np.zeros((rows, nblk, 4, 16))
        kv = np.array(KV, np.float64)
        for p in range(8):
            s2, r0 = p >> 1, (p & 1) * 4
            for b in range(4):
                w[:, :, s2, r0 + b] = kv[by[:, p, :, b] & 15]
                w[:, :, s2, r0 + b + 8] = kv[by[:, p, :, b] >> 4]
        return (w * ue[:, :, :, None] * a).reshape(rows, nblk * 64)

    def _run(self, ids_l, x16, rows, cols, ib, which, dp):
        import cupy as cp
        self.eng.dp4a = dp
        try:
            y = self.eng.w4_gemv_tbl(cp.asarray(ids_l, cp.int64), x16, rows, cols, cols // 64, ib, which)
            return cp.asnumpy(y).astype("float64")
        finally:
            self.eng.dp4a = False

    SHAPES = (("gu", 37, 5), ("gu", 1, 1), ("gu", 50, 48), ("gu", 16, 33))

    def test_quant_kernel(self):
        import cupy as cp
        import numpy as np
        rng = np.random.RandomState(5)
        x = (rng.standard_normal((5, 256)) * np.exp(rng.standard_normal((5, 256)))).astype(np.float16)
        x[1, 32:64] = 0                                   # all-zero block: scale 0, q 0
        for perm in (0, 1):
            xq, xs = self.eng._quant_x8(cp.asarray(x), 5, 256, perm)
            rq, rs = np_quant(x, perm)
            self.assertEqual(cp.asnumpy(xq).tobytes(), rq.tobytes(), "perm %d" % perm)
            self.assertEqual(cp.asnumpy(xs).tobytes(), rs.tobytes())

    def test_matches_fp64_same_math(self):
        import cupy as cp
        import numpy as np
        ib = self._ib()
        res = self._resident(ib)
        rng = np.random.RandomState(1)
        s = self.eng.s
        shapes = list(self.SHAPES) + [("gu", 2 * s.n_ff_exp, s.n_embd // 64), ("dn", s.n_embd, s.n_ff_exp // 64)]
        for ids_l in (res, [res[0], -1, res[2], res[3], res[0], res[5], -1, res[7]]):
            for which, rows, nblk in shapes:
                cols = nblk * 64
                x = (rng.standard_normal((8, cols)) * np.exp(rng.standard_normal((8, cols)))).astype(np.float16)
                got = self._run(ids_l, cp.asarray(x), rows, cols, ib, which, True)
                rq, rs = np_quant(x, 0)
                xh = rq.astype(np.float64) * np.repeat(rs.astype(np.float64), 32, 1)
                for i, e in enumerate(ids_l):
                    if e < 0:
                        self.assertTrue((got[i] == 0).all(), "-1 pick must give zeros")
                        continue
                    w = self._weights(ib, e, which, rows, nblk)
                    ref = w @ xh[i]
                    ab = np.abs(w) @ np.abs(xh[i])
                    self.assertTrue((np.abs(got[i] - ref) <= 1e-5 * ab + 1e-30).all(),
                                    "%s rows %d nblk %d pick %d: worst %.3g of bound %.3g" % (
                                        which, rows, nblk, i, np.abs(got[i] - ref).max(), (1e-5 * ab).max()))

    def test_lossless_x_equals_fp32_kernel(self):
        import cupy as cp
        import numpy as np
        ib = self._ib()
        res = self._resident(ib)
        rng = np.random.RandomState(2)
        s = self.eng.s
        for ids_l in (res, [res[1], -1, res[2], res[3], res[4], res[5], res[6], -1]):
            for which, rows, nblk in [("gu", 2 * s.n_ff_exp, s.n_embd // 64), ("dn", s.n_embd, s.n_ff_exp // 64),
                                       ("gu", 37, 5)]:
                cols = nblk * 64
                x = cp.asarray(lossless_x(rng, 8, cols))
                a = self._run(ids_l, x, rows, cols, ib, which, True)
                b = self._run(ids_l, x, rows, cols, ib, which, False)
                tol = 2e-4 * np.abs(b).max()
                self.assertLessEqual(np.abs(a - b).max(), tol, "%s %d %d: %.3g > %.3g" % (
                    which, rows, nblk, np.abs(a - b).max(), tol))

    def test_real_x_within_quantisation_bound(self):
        import cupy as cp
        import numpy as np
        ib = self._ib()
        res = self._resident(ib)
        rng = np.random.RandomState(3)
        s = self.eng.s
        rows, nblk = 2 * s.n_ff_exp, s.n_embd // 64
        x = (rng.standard_normal((8, nblk * 64)) * 0.7).astype(np.float16)
        a = self._run(res, cp.asarray(x), rows, nblk * 64, ib, "gu", True)
        b = self._run(res, cp.asarray(x), rows, nblk * 64, ib, "gu", False)
        rq, rs = np_quant(x, 0)
        for i, e in enumerate(res[:3]):
            w = np.abs(self._weights(ib, e, "gu", rows, nblk))
            bound = w @ (np.repeat(rs[i].astype(np.float64), 32) / 2 * 1.01) + 1e-5 * (w @ np.abs(x[i].astype(np.float64)))
            self.assertTrue((np.abs(a[i] - b[i]) <= bound).all(), "pick %d" % i)
            self.assertLess(np.sqrt(((a[i] - b[i]) ** 2).mean()) / np.sqrt((b[i] ** 2).mean()), 0.02)

    def test_x2_is_near_exact(self):
        """INK2_DP4A_X2: two int8 terms (x ~ s*(q + q2/254)); real x matches the fp32 kernel to <= 2e-4 rms"""
        import cupy as cp
        import numpy as np
        ib = self._ib()
        res = self._resident(ib)
        rng = np.random.RandomState(8)
        s = self.eng.s
        for which, rows, nblk in (("gu", 2 * s.n_ff_exp, s.n_embd // 64), ("dn", s.n_embd, s.n_ff_exp // 64), ("gu", 37, 5)):
            x = (rng.standard_normal((8, nblk * 64)) * np.exp(rng.standard_normal((8, nblk * 64)))).astype(np.float16)
            self.eng.dp4a_x2 = True
            try:
                a = self._run(res, cp.asarray(x), rows, nblk * 64, ib, which, True)
            finally:
                self.eng.dp4a_x2 = False
            b = self._run(res, cp.asarray(x), rows, nblk * 64, ib, which, False)
            rel = np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean())
            self.assertLess(rel, 2e-4, "%s %d %d" % (which, rows, nblk))
            a1 = self._run(res, cp.asarray(x), rows, nblk * 64, ib, which, True)
            self.assertGreater(np.sqrt(((a1 - b) ** 2).mean() / (b ** 2).mean()), 10 * rel)   # x2 is the finer one

    def test_decode_call_time(self):
        import cupy as cp
        eng = self.eng
        ib = self._ib()
        ids = cp.asarray(self._resident(ib), cp.int64)
        s = eng.s
        ceil = {"gu": 230.0, "dn": 170.0}                 # fp32 kernel: 287 / 190 us
        eng.dp4a = True
        try:
            for which, rows, cols in (("gu", 2 * s.n_ff_exp, s.n_embd), ("dn", s.n_embd, s.n_ff_exp)):
                x = (cp.random.RandomState(2).standard_normal((8, cols)) * 0.5).astype(cp.float16)
                for _ in range(1500):
                    eng.w4_gemv_tbl(ids, x, rows, cols, cols // 64, ib, which)
                best = 1e9
                for _ in range(5):
                    a, b = cp.cuda.Event(), cp.cuda.Event()
                    a.record()
                    for _ in range(100):
                        eng.w4_gemv_tbl(ids, x, rows, cols, cols // 64, ib, which)
                    b.record()
                    b.synchronize()
                    best = min(best, cp.cuda.get_elapsed_time(a, b) * 1000 / 100)
                print("dp4a w4 %s: %.1f us (incl. quantise launch)" % (which, best))
                self.assertLess(best, ceil[which], "%s %.1f us" % (which, best))
        finally:
            eng.dp4a = False


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class Dp4aQ8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _boot(cls)

    @classmethod
    def tearDownClass(cls):
        _free(cls)

    def _dense(self, k, out_n, dp, x16, w=None):
        import cupy as cp
        eng = self.eng
        w = eng.out_w_q8 if w is None else w
        eng.dp4a = dp
        try:
            y = cp.empty((k, out_n), cp.float32)
            eng._q8_gemv(w, x16, y, out_n, x16.shape[-1], k)
            return cp.asnumpy(y).astype("float64")
        finally:
            eng.dp4a = False

    def _np_rows(self, out_n, in_n):
        import cupy as cp
        import numpy as np
        nblk = in_n // 32
        raw = cp.asnumpy(self.eng.out_w_q8[:out_n * nblk * 34]).reshape(out_n, nblk * 34)
        d = np.ascontiguousarray(raw[:, :2 * nblk]).view(np.float16).astype(np.float64)       # (out_n, nblk)
        q = raw[:, 2 * nblk:].view(np.int8).astype(np.float64).reshape(out_n, nblk, 32)
        return d, q

    def test_dense_matches_fp64_same_math(self):
        import cupy as cp
        import numpy as np
        rng = np.random.RandomState(4)
        in_n = 2304
        for k, out_n in ((1, 997), (1, 64), (1, 301), (1, 1)):   # dp4a is the single-row (decode/head) path
            x = (rng.standard_normal((k, in_n)) * np.exp(rng.standard_normal((k, in_n)))).astype(np.float16)
            got = self._dense(k, out_n, True, cp.asarray(x))
            d, q = self._np_rows(out_n, in_n)
            rq, rs = np_quant(x, 0)
            for i in range(k):
                terms = d[:, :, None] * q * (rs[i].astype(np.float64)[None, :, None] * rq[i].reshape(1, -1, 32))
                ref = terms.sum((1, 2))
                ab = np.abs(terms).sum((1, 2))
                self.assertTrue((np.abs(got[i] - ref) <= 1e-5 * ab + 1e-30).all(), "k %d out %d row %d" % (k, out_n, i))

    def test_dense_lossless_equals_fp32_kernel(self):
        import cupy as cp
        import numpy as np
        rng = np.random.RandomState(6)
        for k, out_n in ((1, 4096), (1, 777), (1, 201024)):
            x = cp.asarray(lossless_x(rng, k, 2304))
            a, b = self._dense(k, out_n, True, x), self._dense(k, out_n, False, x)
            self.assertLessEqual(np.abs(a - b).max(), 2e-4 * np.abs(b).max())

    def test_x2_dense_and_expert_near_exact(self):
        import cupy as cp
        import numpy as np
        eng = self.eng
        rng = np.random.RandomState(9)
        x = cp.asarray((rng.standard_normal((3, 2304)) * np.exp(rng.standard_normal((3, 2304)))).astype(np.float16))
        eng.dp4a_x2 = True
        try:
            a = self._dense(1, 3000, True, x[:1])
        finally:
            eng.dp4a_x2 = False
        b = self._dense(1, 3000, False, x[:1])
        self.assertLess(np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean()), 2e-4)
        ib = next(i for i in range(len(eng.experts)) if eng.experts[i].ty == 8)
        ids = cp.asarray([3, 17, 42, -1, 5, 64, 120, 8], cp.int64)
        xe = cp.asarray((rng.standard_normal((8, eng.s.n_embd)) * 0.8).astype(np.float16))
        outs = []
        for dp, x2 in ((True, True), (False, False)):
            eng.dp4a, eng.dp4a_x2 = dp, x2
            try:
                outs.append(cp.asnumpy(eng.q8_gemv_tbl(ids, xe, 2 * eng.s.n_ff_exp, eng.s.n_embd, ib, "gu")).astype("float64"))
            finally:
                eng.dp4a = eng.dp4a_x2 = False
        self.assertLess(np.sqrt(((outs[0] - outs[1]) ** 2).mean() / (outs[1] ** 2).mean()), 2e-4)

    def test_batched_rows_stay_fp32(self):
        """k > 1 (prefill / verify chunks) keeps the bitwise fp32 kernel: dp4a on or off gives the same bytes"""
        import cupy as cp
        import numpy as np
        x = cp.asarray((np.random.RandomState(3).standard_normal((4, 2304))).astype(np.float16))
        a, b = self._dense(4, 500, True, x), self._dense(4, 500, False, x)
        self.assertEqual(a.tobytes(), b.tobytes())

    def test_q8_expert_lossless_equals_fp32_kernel(self):
        import cupy as cp
        import numpy as np
        eng = self.eng
        ib = next((i for i in range(len(eng.experts)) if eng.experts[i].ty == 8), None)
        self.assertIsNotNone(ib, "no Q8 expert block")
        s = eng.s
        rng = np.random.RandomState(7)
        for ids_l in ([3, 17, 42, 99, 5, 64, 120, 8], [3, -1, 42, 99, 5, 64, -1, 8]):
            ids = cp.asarray(ids_l, cp.int64)
            for which, rows, cols in (("gu", 2 * s.n_ff_exp, s.n_embd), ("dn", s.n_embd, s.n_ff_exp)):
                x = cp.asarray(lossless_x(rng, 8, cols))
                outs = []
                for dp in (True, False):
                    eng.dp4a = dp
                    try:
                        outs.append(cp.asnumpy(eng.q8_gemv_tbl(ids, x, rows, cols, ib, which)).astype("float64"))
                    finally:
                        eng.dp4a = False
                a, b = outs
                self.assertLessEqual(np.abs(a - b).max(), 2e-4 * np.abs(b).max(), "%s %s" % (which, ids_l))
                for i, e in enumerate(ids_l):
                    if e < 0:
                        self.assertTrue((a[i] == 0).all())

    def test_dense_call_time(self):
        import cupy as cp
        eng = self.eng
        x = cp.asarray((cp.random.RandomState(1).standard_normal((1, 2304)) * 0.5).astype(cp.float16))
        y = cp.empty((1, 201024), cp.float32)
        eng.dp4a = True
        try:
            for _ in range(30):
                eng._q8_gemv(eng.out_w_q8, x, y, 201024, 2304, 1)
            best = 1e9
            for _ in range(5):
                a, b = cp.cuda.Event(), cp.cuda.Event()
                a.record()
                for _ in range(20):
                    eng._q8_gemv(eng.out_w_q8, x, y, 201024, 2304, 1)
                b.record()
                b.synchronize()
                best = min(best, cp.cuda.get_elapsed_time(a, b) * 1000 / 20)
            print("dp4a head: %.0f us" % best)
            self.assertLess(best, CEIL_HEAD_US)
        finally:
            eng.dp4a = False


CEIL_HEAD_US = 3750.0                                  # dp4a 3.56 ms; the fp32 q8_gemv_wv head 3.89 ms (bandwidth-bound)


if __name__ == "__main__":
    unittest.main()
