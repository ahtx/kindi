"""Engine._res_attn inside a captured graph (decode's setting): time per call.

GPU-gated (INK2_GPU_TESTS=1, Tesla P4, pack at ~/.kindi/pack). The numerics are pinned
by test_inkling2_res_attn (NumPy oracle); this pins that the kernel the engine launches
is not a single 256-thread block walking each row with ~70 dependent strided loads
(measured 21 us per call at 5 rows in a graph; with all rows in parallel warps ~17 us).
"""
import os
import unittest

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
CEIL_US = 19.0


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class ResAttnSpeed(unittest.TestCase):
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

    def test_call_time_in_graph(self):
        import cupy as cp
        eng = self.eng
        d = eng.s.n_embd
        rs = cp.random.RandomState(4)
        rows = [rs.standard_normal(d).astype(cp.float32) for _ in range(4)]
        partial = rs.standard_normal(d).astype(cp.float32)
        q = (rs.standard_normal(d) * 0.02).astype(cp.float32)
        N = 100

        def body():
            for _ in range(N):
                eng._res_attn(rows, partial, q)
        g = eng._capture(body)
        for _ in range(50):
            g.launch()
        cp.cuda.Device().synchronize()
        best = 1e9
        for _ in range(8):
            a, b = cp.cuda.Event(), cp.cuda.Event()
            a.record()
            for _ in range(10):
                g.launch()
            b.record()
            b.synchronize()
            best = min(best, cp.cuda.get_elapsed_time(a, b) * 1000 / (10 * N))
        print("res_attn (5 rows): %.1f us per call in graph" % best)
        self.assertLess(best, CEIL_US)


if __name__ == "__main__":
    unittest.main()
