"""Phase 8 red-green: vectorized Q8_0 output-head GEMV (AC8.1 hotspot 3).

q8_gemv_wv computes y = W @ x for the 201024x2304 Q8_0 output head, with rows
repacked by q8_repack_rows to [all block scales][all int8]. Contract, checked
against an independent NumPy dequantize-and-multiply reference:
  * exact products: int8 weight x fp16 block scale x fp16 input in fp32;
  * k = 1 (decode) and k = 8 rows at once;
  * row counts off the block grid; the repack is a pure permutation of each row.
"""

import os
import unittest

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


def reference(gguf_rows, out_n, in_n, x):
    """GGUF Q8_0 bytes (out_n rows x nblk blocks x 34 B) and fp16 x (k, in_n) -> (k, out_n) float64"""
    import numpy as np
    nblk = in_n // 32
    w = np.frombuffer(gguf_rows, np.uint8).reshape(out_n, nblk, 34)
    sc = w[:, :, :2].copy().view(np.float16).astype(np.float64).reshape(out_n, nblk, 1)
    q = w[:, :, 2:].copy().view(np.int8).astype(np.float64)
    W = (q * sc).reshape(out_n, in_n)
    return x.astype(np.float64) @ W.T


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class Q8Head(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.engine import _NVFP4_SRC, q8_repack_rows
        self.np, self.cp = np, cp
        self.repack = q8_repack_rows
        self.krn = cp.RawModule(code=_NVFP4_SRC).get_function("q8_gemv_wv")
        self.rng = np.random.default_rng(11)

    def build(self, out_n, in_n):
        np = self.np
        nblk = in_n // 32
        w = self.rng.integers(-128, 128, size=(out_n, nblk, 32), dtype=np.int8).astype(np.uint8)
        sc = (self.rng.uniform(0.001, 0.05, size=(out_n, nblk, 1))).astype(np.float16).view(np.uint8)
        gguf = np.ascontiguousarray(np.concatenate([sc, w], axis=2))
        return gguf.reshape(-1), gguf

    def run_kernel(self, raw, out_n, in_n, x, stage=None):
        cp, np = self.cp, self.np
        k = x.shape[0]
        packed = cp.asarray(self.repack(raw, in_n))
        xd = cp.asarray(x)
        y = cp.full((k, out_n), np.nan, cp.float32)
        threads = 256
        blocks = max(1, (out_n * 32 + threads - 1) // threads)
        smem = k * (in_n // 16) * 36
        if stage is None:                              # the engine's rule
            stage = 1 if smem <= 44 * 1024 else 0
        self.krn((blocks,), (threads,),
                 (packed, xd, y, cp.int32(out_n), cp.int32(in_n), cp.int32(k), cp.int32(stage)),
                 shared_mem=smem if stage else 0)
        cp.cuda.Device().synchronize()
        return cp.asnumpy(y)

    def check(self, out_n, in_n, k, stage=None):
        np = self.np
        raw, gguf = self.build(out_n, in_n)
        x = (self.rng.standard_normal((k, in_n)) * 0.7).astype(np.float16)
        out = self.run_kernel(raw, out_n, in_n, x, stage)
        ref = reference(raw, out_n, in_n, x)
        self.assertFalse(np.isnan(out).any(), "kernel left outputs unwritten")
        err = np.abs(out - ref).max()
        self.assertLess(err, 1e-5 * np.abs(ref).max() + 1e-3,
                        "max abs error %.3e against reference scale %.1f" % (err, np.abs(ref).max()))

    def test_repack_is_a_permutation_of_each_row(self):
        np = self.np
        raw, gguf = self.build(37, 2304)
        packed = self.repack(raw, 2304).reshape(37, -1)
        self.assertEqual(packed.shape, gguf.reshape(37, -1).shape, "repack must keep every row's bytes")
        nblk = 2304 // 32
        for r in (0, 19, 36):
            row = packed[r]
            np.testing.assert_array_equal(row[:2 * nblk].view(np.float16), gguf[r, :, :2].copy().view(np.float16).reshape(-1))
            np.testing.assert_array_equal(row[2 * nblk:].reshape(nblk, 32), gguf[r, :, 2:])

    def test_decode_k1(self):
        self.check(4096, 2304, 1)

    def test_eight_rows(self):
        self.check(1024, 2304, 8)

    def test_uneven_rows_and_small_width(self):
        self.check(1001, 2304, 1)
        self.check(77, 256, 3)

    def test_dense_projection_shapes(self):
        # attn_q/gate/output (3072x2304) and attn_k/v (1024x2304) share this kernel;
        # attn_output is (2304, 3072): at k=8 its staged x exceeds 48 KB, so x is
        # read from global there — both modes are checked on the same data
        self.check(3072, 2304, 1)
        self.check(1024, 2304, 1)
        self.check(3072, 2304, 8)
        self.check(2304, 3072, 8)
        self.check(2304, 3072, 8, stage=0)
        self.check(2304, 3072, 4, stage=1)
        self.check(2304, 3072, 4, stage=0)


if __name__ == "__main__":
    unittest.main()
