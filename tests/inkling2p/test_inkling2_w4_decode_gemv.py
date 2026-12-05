"""Decode expert GEMV (w4_gemv_tbl at the decode shapes k=8): speed and exactness.

GPU-gated (INK2_GPU_TESTS=1, Tesla P4, pack at ~/.kindi/pack). Through the public
w4_gemv_tbl call:
 * the result is bitwise equal to the one-row-per-warp kernel (w4_gemv_tbl4, compiled
   straight from the engine source as the oracle), including a pick with id -1;
 * a gate/up and a down call run under the measured ceilings. Before the two-rows-per-warp
   kernel the engine measured 325/231 us (gu/dn) with the card warm; the ceilings sit
   between that and the new ~290/195 us.
"""
import os
os.environ.setdefault("INK2_DP4A", "0")    # the oracle is the fp32 kernel (dp4a is the default decode math)
import unittest

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
CEIL_US = {"gu": 295.0, "dn": 212.0}


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class W4DecodeGemv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 256}, log=lambda *a, **kw: None)
        cls.eng = cls.K.nanbeige.eng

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

    def _shapes(self):
        s = self.eng.s
        return (("gu", 2 * s.n_ff_exp, s.n_embd), ("dn", s.n_embd, s.n_ff_exp))

    def _old(self, ids, x, rows, cols, ib, which):
        import cupy as cp
        import numpy as np
        import kindi.inkling2p.engine as E
        eng = self.eng
        f = cp.RawModule(code=E._NVFP4_SRC).get_function("w4_gemv_tbl4")
        y = cp.empty((int(ids.shape[0]), rows), cp.float32)
        tbl = eng.off_tbl_gu if which == "gu" else eng.off_tbl_dn
        atbl = eng.alpha_tbl_gu if which == "gu" else eng.alpha_tbl_dn
        k = int(ids.shape[0])
        f((k * (rows // 16),), (512,),
          (eng.arena_gu if which == "gu" else eng.arena_dn, eng.host_arena, tbl, atbl, eng.ue_table,
           ids, x, y, np.int32(cols), np.int32(rows), np.int32(cols // 64), np.int32(k), np.int32(ib)),
          shared_mem=(cols // 64) * 66 * 4)
        return y

    def test_bitwise_equal_to_one_row_per_warp(self):
        import cupy as cp
        eng = self.eng
        ib = next(i for i in range(len(eng.experts)) if eng.experts[i].ty != 8)
        for ids_l in ([3, 17, 42, 99, 5, 64, 120, 8], [3, -1, 42, 99, 5, 64, 7, 8]):
            ids = cp.asarray(ids_l, cp.int64)
            for which, rows, cols in self._shapes():
                x = (cp.random.RandomState(1).standard_normal((8, cols)) * 0.5).astype(cp.float16)
                got = eng.w4_gemv_tbl(ids, x, rows, cols, cols // 64, ib, which)
                ref = self._old(ids, x, rows, cols, ib, which)
                self.assertEqual(cp.asnumpy(got).tobytes(), cp.asnumpy(ref).tobytes(), "%s %s" % (which, ids_l))

    def _resident_ids(self, ib):
        """8 experts whose gate/up and down weights both sit in a device arena (not UVA)"""
        import cupy as cp
        eng = self.eng
        g = cp.asnumpy(eng.off_tbl_gu).reshape(-1)[ib * 128:(ib + 1) * 128]
        d = cp.asnumpy(eng.off_tbl_dn).reshape(-1)[ib * 128:(ib + 1) * 128]
        ok = [e for e in range(128) if g[e] >= 0 and d[e] >= 0][:8]
        self.assertEqual(len(ok), 8, "block %d has too few card-resident experts" % ib)
        return cp.asarray(ok, cp.int64)

    def test_decode_call_time(self):
        import cupy as cp
        eng = self.eng
        ib = next(i for i in range(len(eng.experts)) if eng.experts[i].ty != 8)
        ids = self._resident_ids(ib)
        for which, rows, cols in self._shapes():
            x = (cp.random.RandomState(2).standard_normal((8, cols)) * 0.5).astype(cp.float16)
            for _ in range(1500):                     # let the card clock up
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
            print("w4 %s: %.1f us" % (which, best))
            self.assertLess(best, CEIL_US[which], "%s %.1f us" % (which, best))


if __name__ == "__main__":
    unittest.main()
