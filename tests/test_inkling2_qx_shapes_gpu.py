"""Bit-identity tests of kindi.qx_gpu.Kernels.gate_up_slots / down_slots at Inkling-2-Mini shapes.

Inkling-2-Mini GSQ-RCO-Q2_K_XL uses:
  - K = 2304 (9 x 256) for gate/up inputs (quantised per 256 values)
  - F = 1152 (18 x 64) for down inputs (dab = 64, the DN64 path; k_fdn256 does not apply)
  - gate/up formats: IQ1_S (19), IQ1_M (29), IQ2_XXS (16), IQ2_XS (17), IQ2_S (22), IQ3_XXS (18)
  - down formats:    IQ4_NL (20, 32/block), Q2_0 (42, 64/block)

CPU test checks qx_cpu.c row_dot256 / row_dot at K=2304, F=1152 against qwen4exp_quant.decode.
GPU test (KINDI_GPU_TESTS=1) checks gate_up_slots / down_slots against qx_cpu.c bit-for-bit:
    KINDI_GPU_TESTS=1 python3 -m unittest tests.test_inkling2_qx_shapes_gpu
"""
import os
import unittest
import numpy as np

from kindi import qwen4exp_quant as Q
from tests.test_qwen4exp_iq2_cpu import ptr, quant

GPU = os.environ.get("KINDI_GPU_TESTS", "") == "1"
K, F = 2304, 1152          # Inkling-2-Mini shapes: 9 x 256, 18 x 64
DAB = 64                   # down activation block size (F is not a multiple of 256)
PAIRS = (
    (19, 20),  # IQ1_S / IQ4_NL
    (19, 42),  # IQ1_S / Q2_0
    (29, 20),  # IQ1_M / IQ4_NL
    (16, 20),  # IQ2_XXS / IQ4_NL
    (17, 42),  # IQ2_XS / Q2_0
    (22, 20),  # IQ2_S / IQ4_NL
    (18, 42),  # IQ3_XXS / Q2_0
)
HOT = (2, 0, 1)


def ink_blocks(ty, nvals, seed):
    """Random valid block bytes for any Inkling GSQ expert type (32, 64, or 256 values/block)."""
    per, bsz = Q.BLOCK[ty]
    assert nvals % per == 0
    nb = nvals // per
    rng = np.random.default_rng(seed * 100 + ty)
    raw = rng.integers(0, 256, (nb, bsz), dtype=np.uint8)
    d = rng.uniform(0.001, 0.05, nb).astype(np.float16).view(np.uint16).astype(np.int64)
    if ty == 29:  # IQ1_M stores fp16 scale across top nibbles of last 4 uint16 words
        w = raw[:, 48:56].copy().view(np.uint16).astype(np.int64)
        for i in range(4):
            w[:, i] = (w[:, i] & 0x0FFF) | (((d >> (4 * i)) & 15) << 12)
        raw[:, 48:56] = w.astype(np.uint16).view(np.uint8).reshape(nb, 8)
    elif ty == 42:  # Q2_0: f16 d at offset 0
        raw[:, 0:2] = d.astype(np.uint16).view(np.uint8).reshape(nb, 2)
    else:
        raw[:, 0:2] = d.astype(np.uint16).view(np.uint8).reshape(nb, 2)
    return raw


class TestInklingShapesCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi import qx_cpu
        cls.L = qx_cpu.lib()

    def test_iq1s_row_dot256_at_2304(self):
        L = self.L
        rng = np.random.default_rng(190)
        w = ink_blocks(19, 4 * K, 1)
        x = rng.standard_normal(K).astype(np.float32)
        xq, xd = quant(L, x, 256)
        got = np.zeros(4, np.float32)
        for r in range(4):
            L.qx_row_dot256(19, ptr(w[r * (K // 256):]), K, 1, ptr(xq), ptr(xd), ptr(got[r:]))
        self.assertTrue(np.isfinite(got).all())
        ref = np.array([L.qx_row_dot256_ref(19, ptr(w[r * (K // 256):]), K, ptr(xq), ptr(xd)) for r in range(4)], np.float32)
        np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))

    def test_down_types_at_1152(self):
        L = self.L
        rng = np.random.default_rng(2042)
        x = rng.standard_normal(F).astype(np.float32)
        xq, xd = quant(L, x, 32)
        for ty in (20, 42):
            w = ink_blocks(ty, 4 * F, ty)
            per = Q.BLOCK[ty][0]
            got = np.zeros(4, np.float32)
            for r in range(4):
                L.qx_row_dot(ty, ptr(w[r * (F // per):]), F, 1, ptr(xq), ptr(xd), ptr(got[r:]))
            ref = np.array([L.qx_row_dot_ref(ty, ptr(w[r * (F // per):]), F, ptr(xq), ptr(xd)) for r in range(4)], np.float32)
            np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32), err_msg=f"ty={ty}")


@unittest.skipUnless(GPU, "set KINDI_GPU_TESTS=1 (needs the card's memory)")
class TestInklingShapesGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from kindi import qx_cpu, qx_gpu
        cls.cp, cls.L, cls.G = cp, qx_cpu.lib(), qx_gpu.Kernels()
        cls.G._ctx(0)

    def _run_pair(self, tyg, tyd, seed):
        cp, L = self.cp, self.L
        rbg, rbd = Q.nbytes(tyg, K), Q.nbytes(tyd, F)
        gate = [ink_blocks(tyg, F * K, 10 * seed + e) for e in range(3)]
        up = [ink_blocks(tyg, F * K, 20 * seed + e) for e in range(3)]
        down = [ink_blocks(tyd, K * F, 30 * seed + e) for e in range(3)]
        rowbytes = 2 * F * rbg + K * rbd
        hot = np.concatenate([np.concatenate([gate[e].reshape(-1), up[e].reshape(-1), down[e].reshape(-1)])
                              for e in range(3)])
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(K).astype(np.float32)
        xq, xd = quant(L, x, 256)
        hq_all, hd_all = [], []
        for _ in HOT:
            q_, d_ = quant(L, rng.standard_normal(F).astype(np.float32), DAB)
            hq_all.append(q_)
            hd_all.append(d_)

        # CPU reference at K=2304, F=1152 (qx_cpu.c row_dot uses 32-value blocks)
        per_g, per_d = Q.BLOCK[tyg][0], Q.BLOCK[tyd][0]
        hq_all, hd_all = [], []
        for _ in HOT:
            q_, d_ = quant(L, rng.standard_normal(F).astype(np.float32), 32)
            hq_all.append(q_)
            hd_all.append(d_)
        h_ref, p_ref = [], []
        for s, e in enumerate(HOT):
            g, u = np.zeros(F, np.float32), np.zeros(F, np.float32)
            for r in range(F):
                L.qx_row_dot256(tyg, ptr(gate[e][r * (K // per_g):]), K, 1, ptr(xq), ptr(xd), ptr(g[r:]))
                L.qx_row_dot256(tyg, ptr(up[e][r * (K // per_g):]), K, 1, ptr(xq), ptr(xd), ptr(u[r:]))
            ex = np.array([L.qx_expf(float(-v)) for v in g], np.float32)
            h_ref.append((g / (np.float32(1) + ex)) * u)
            v = np.zeros(K, np.float32)
            for r in range(K):
                L.qx_row_dot(tyd, ptr(down[e][r * (F // per_d):]), F, 1, ptr(hq_all[s]), ptr(hd_all[s]), ptr(v[r:]))
            p_ref.append(v)

        self.G.DN = 32
        self.G.FSLOTS = self.G.FSDN256 = True
        d_hot = cp.asarray(hot)
        d_sel = cp.asarray(np.array(HOT, np.int32))
        d_slots = cp.asarray(np.array([0, 1, 2], np.int32))
        d_xq, d_xd = cp.asarray(xq), cp.asarray(xd)
        d_hq, d_hd = cp.asarray(np.concatenate(hq_all)), cp.asarray(np.concatenate(hd_all))
        d_h = cp.zeros(len(HOT) * F, np.float32)
        d_p = cp.zeros(len(HOT) * K, np.float32)
        self.G.gate_up_slots(0, 0, tyg, K, F, len(HOT), d_sel.data.ptr, d_slots.data.ptr, d_hot.data.ptr,
                             rowbytes, d_xq.data.ptr, d_xd.data.ptr, d_h.data.ptr)
        self.G.down_slots(0, 0, tyg, tyd, K, F, len(HOT), d_sel.data.ptr, d_slots.data.ptr, d_hot.data.ptr,
                          rowbytes, d_hq.data.ptr, d_hd.data.ptr, d_p.data.ptr)
        cp.cuda.runtime.deviceSynchronize()
        np.testing.assert_array_equal(cp.asnumpy(d_h).view(np.uint32),
                                      np.concatenate(h_ref).view(np.uint32), err_msg=f"gu ({tyg},{tyd})")
        np.testing.assert_array_equal(cp.asnumpy(d_p).view(np.uint32),
                                      np.concatenate(p_ref).view(np.uint32), err_msg=f"dn ({tyg},{tyd})")

    def test_all_gsq_pairs_2304_1152(self):
        for i, (tyg, tyd) in enumerate(PAIRS):
            with self.subTest(tyg=tyg, tyd=tyd):
                self._run_pair(tyg, tyd, 70 + i)


if __name__ == "__main__":
    unittest.main()
