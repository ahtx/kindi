"""k=B q8_gemv_wv must equal k=1 calls row for row, bitwise, for the dense attention shapes.

GPU-gated (INK2_GPU_TESTS=1). Synthetic Q8 weights via q8_repack_rows; engine
object is bare (only the Engine._q8_gemv / _gemv_b methods are exercised).
"""
import os
os.environ.setdefault("INK2_REQ4_EXPERTS", "0")    # Q8-expert oracle: blocks 20-23 stay Q8_0 (default requantizes them to NVFP4)
import unittest
import numpy as np

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
# (name, in_n, out_n): nh=24, nkv=8, hd=128, n_relative=16, n_embd=2304
SHAPES = [("q", 2304, 24 * 128), ("k", 2304, 8 * 128), ("v", 2304, 8 * 128),
          ("rel", 2304, 24 * 16), ("gate", 2304, 24 * 128), ("output", 24 * 128, 2304)]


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


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1")
class Q8BatchedRows(unittest.TestCase):
    def test_k_rows_bitwise_equal_k1(self):
        import cupy as cp
        from kindi.inkling2p.engine import Engine, q8_repack_rows
        e = object.__new__(Engine)
        e.xp = cp
        e._kq8w = None
        e.dp4a = False                   # fp32 k>1 oracle (bare engine: no head weights)
        rng = np.random.default_rng(7)
        for name, in_n, out_n in SHAPES:
            nblk = in_n // 32
            raw = np.empty((out_n, nblk, 34), np.uint8)
            raw[:, :, 2:] = rng.integers(0, 256, (out_n, nblk, 32), dtype=np.uint8)
            sc = rng.uniform(0.001, 0.05, (out_n, nblk)).astype(np.float16)
            raw[:, :, :2] = sc.view(np.uint8).reshape(out_n, nblk, 2)
            w = cp.asarray(q8_repack_rows(raw.tobytes(), in_n))
            for B in range(2, 9):
                X = cp.asarray(rng.standard_normal((B, in_n)).astype(np.float16))
                Y = e._gemv_b(w, X, out_n)
                for r in range(B):
                    y1 = e._gemv(w, X[r], out_n)
                    self.assertEqual(cp.asnumpy(Y[r]).tobytes(), cp.asnumpy(y1).tobytes(),
                                     "%s B=%d row %d" % (name, B, r))


if __name__ == "__main__":
    unittest.main()
