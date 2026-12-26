"""CPU expert kernels (kindi/qx_cpu.c through kindi.qx_cpu) for IQ2_XXS, IQ2_XS and IQ1_M.

Public entry points only: qx_dequant (the weights with qwen4exp_quant.py's float arithmetic), qx_row_dot and
qx_row_dot256 (the AVX2 kernels) against qx_row_dot_ref / qx_row_dot256_ref (scalar) and against a float64 dot of the
NumPy decoder's weights with the dequantised activations."""
import ctypes
import unittest

import numpy as np

from kindi import qwen4exp_quant as Q
from kindi import qx_cpu

TYPES = (16, 17, 29)
K = 1024


def blocks(ty, nb, seed):
    """random block bytes with a sane fp16 scale (IQ1_M keeps it in the top nibbles of its 4 scale words)"""
    rng = np.random.default_rng(seed * 100 + ty)
    raw = rng.integers(0, 256, (nb, Q.BLOCK[ty][1]), dtype=np.uint8)
    d = rng.uniform(0.001, 0.05, nb).astype(np.float16).view(np.uint16).astype(np.int64)
    if ty == 29:
        w = raw[:, 48:56].copy().view(np.uint16).astype(np.int64)
        for i in range(4):
            w[:, i] = (w[:, i] & 0x0FFF) | (((d >> (4 * i)) & 15) << 12)
        raw[:, 48:56] = w.astype(np.uint16).view(np.uint8).reshape(nb, 8)
    else:
        raw[:, 0:2] = d.astype(np.uint16).view(np.uint8).reshape(nb, 2)
    return raw


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def quant(L, x, ab):
    n = x.size
    q = np.zeros(n, np.int8)
    d = np.zeros(n // ab, np.float32)
    (L.qx_quant if ab == 32 else L.qx_quant256)(ptr(x), n, ptr(q), ptr(d))
    return q, d


class Iq2Cpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.L = qx_cpu.lib()

    def test_dequant_bit_exact_with_numpy_decoder(self):
        for ty in TYPES:
            raw = blocks(ty, 64, 1)
            out = np.zeros(64 * 256, np.float32)
            self.assertEqual(self.L.qx_dequant(ty, ptr(raw), out.size, ptr(out)), 0)
            self.assertTrue(np.array_equal(out, Q.decode(ty, raw.tobytes(), out.size)), "type %d" % ty)

    def test_avx2_rows_match_scalar_reference_and_float_dot(self):
        for ty in TYPES:
            rng = np.random.default_rng(ty)
            row = blocks(ty, K // 256, 2)
            w = Q.decode(ty, row.tobytes(), K).astype(np.float64)
            for npairs in (1, 2, 3, 4):
                x = rng.standard_normal((npairs, K)).astype(np.float32)
                for ab, fn, ref in ((32, self.L.qx_row_dot, self.L.qx_row_dot_ref),
                                    (256, self.L.qx_row_dot256, self.L.qx_row_dot256_ref)):
                    qs, ds = zip(*[quant(self.L, x[i].copy(), ab) for i in range(npairs)])
                    qa, da = np.concatenate(qs), np.concatenate(ds)
                    out = np.zeros(npairs, np.float32)
                    qp = [qa.ctypes.data + i * K for i in range(npairs)]       # the vectors are contiguous
                    dp = [da.ctypes.data + i * 4 * (K // ab) for i in range(npairs)]
                    fn(ty, ptr(row), K, npairs, ptr(qa), ptr(da), ptr(out))
                    for i in range(npairs):
                        r = self.L.qx_row_dot_ref(ty, ptr(row), K, qp[i], dp[i]) if ab == 32 else \
                            self.L.qx_row_dot256_ref(ty, ptr(row), K, qp[i], dp[i])
                        self.assertEqual(out[i].view(np.uint32), np.float32(r).view(np.uint32), "type %d ab %d" % (ty, ab))
                        xd = (qs[i].astype(np.float64).reshape(-1, ab) * ds[i][:, None]).reshape(-1)
                        self.assertAlmostEqual(float(out[i]), float(w @ xd), delta=1e-4 * float(np.abs(w) @ np.abs(xd)) + 1e-9)

    def test_layer_accepts_the_types(self):
        for ty in TYPES:
            buf = np.zeros(Q.nbytes(ty, K) * 8 * 2, np.uint8)
            dn = np.zeros(Q.nbytes(ty, 256) * K * 2, np.uint8)
            r = self.L.qx_add_layer(K, 256, 2, ty, ty, ptr(buf), ptr(buf), ptr(dn))
            self.assertGreaterEqual(r, 0, "type %d" % ty)


if __name__ == "__main__":
    unittest.main()
