"""gate_apply_tile (wide prefill windows, weights through shared memory) vs the per-row message-gate kernels.

GPU-gated (INK2_GPU_TESTS=1, GSQ pack). engine._gate_merge_batch on a 200-row window (>= INK2_TILED_MIN, so the tiled kernel;
200 = 6 full 32-slot chunks + 8) must give, for every stream, rows bitwise equal to engine._gate_merge (the decode path's
gate_gh + gate_apply kernels) per row. Red proof: a mutated tile kernel (one weight column dropped) fails the comparison."""
import os
os.environ["INK2_DP4A"] = "0"
import unittest

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack-gsq")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class GateTile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 512}, log=lambda *a, **kw: None)
        cls.eng = cls.K.nanbeige.eng

    @classmethod
    def tearDownClass(cls):
        import gc
        import cupy
        cls.K = cls.eng = None
        gc.collect()
        cupy.get_default_memory_pool().free_all_blocks()

    def _compare(self, B=200):
        import numpy as np
        import cupy as cp
        eng = self.eng
        rng = np.random.default_rng(5)
        ib = sorted(eng.LOOP)[0]
        d = eng.s.n_embd
        bad = 0
        for stream in ("attn", "k", "v", "mlp"):
            H = cp.asarray(rng.standard_normal((B, d)).astype(np.float32))
            M = cp.asarray(rng.standard_normal((B, d)).astype(np.float32) * 0.5)
            got = eng._gate_merge_batch(H, M, ib, stream, B)
            want = cp.stack([eng._gate_merge(H[r], M[r], ib, stream) for r in range(B)])
            bad += int((got.get().tobytes() != want.get().tobytes()))
        return bad

    def test_tile_kernel_is_bitwise_the_per_row_gate(self):
        self.assertTrue(self.eng.prefill_tiled)
        self.assertEqual(self._compare(), 0)

    def test_mutated_tile_kernel_is_detected(self):
        from kindi.inkling2p import engine as E
        a = "for (int c = 0; c < 32; ++c) {\n            const float2 x2 = __half22float2(sg[sl][c]);"
        self.assertIn(a, E._NVFP4_SRC)
        real, eng = E._NVFP4_SRC, self.eng
        try:
            E._NVFP4_SRC = real.replace(a, a.replace("c < 32", "c < 31"))
            eng._kgmb = None                       # recompile from the mutated source
            self.assertGreater(self._compare(), 0)
        finally:
            E._NVFP4_SRC = real
            eng._kgmb = None


if __name__ == "__main__":
    unittest.main()
