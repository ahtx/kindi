"""Card expert kernels (kindi/qx_gpu.cu through kindi.qx_gpu, NVRTC) for IQ2_XXS, IQ2_XS and IQ1_M against the CPU
kernels (kindi/qx_cpu.c): the same bits (the engine's card = CPU contract). Needs a card with free memory
(KINDI_GPU_TESTS=1; the P4 is sm_61, which has dp4a); run this file in its own process:
    KINDI_GPU_TESTS=1 python3 -m unittest tests.test_qwen4exp_iq2_gpu"""
import ctypes
import os
import unittest

import numpy as np

from kindi import qwen4exp_quant as Q
from tests.test_qwen4exp_iq2_cpu import TYPES, blocks, ptr, quant

GPU = os.environ.get("KINDI_GPU_TESTS", "") == "1"
K, F = 512, 32


@unittest.skipUnless(GPU, "set KINDI_GPU_TESTS=1 (needs the card's memory)")
class Iq2Gpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from kindi import qx_cpu, qx_gpu
        cls.cp, cls.L, cls.G = cp, qx_cpu.lib(), qx_gpu.Kernels()
        cls.G._ctx(0)
        cls.stream = 0

    def _upload(self, a):
        d = self.cp.asarray(a)
        return d

    def test_gate_up_and_down_match_cpu_bits(self):
        cp, L, G = self.cp, self.L, self.G
        for ty in TYPES:
            rng = np.random.default_rng(ty)
            rb = Q.nbytes(ty, K)
            gate, up = blocks(ty, F * K // 256, 3), blocks(ty, F * K // 256, 4)
            down = blocks(ty, K * (F * 16) // 256, 5)            # down: K rows of F * 16 = 512 values
            x = rng.standard_normal(K).astype(np.float32)
            xq, xd = quant(L, x, 256)
            # CPU: g, u by the 256-block kernel, then h = silu(g) * u with the engine's expf
            g, u = np.zeros(F, np.float32), np.zeros(F, np.float32)
            for r in range(F):
                L.qx_row_dot256(ty, ptr(gate[r * (K // 256):]), K, 1, ptr(xq), ptr(xd), ptr(g[r:]))
                L.qx_row_dot256(ty, ptr(up[r * (K // 256):]), K, 1, ptr(xq), ptr(xd), ptr(u[r:]))
            ex = np.array([L.qx_expf(float(-v)) for v in g], np.float32)
            h_cpu = (g / (np.float32(1) + ex)) * u
            # card
            dg, du, dd = cp.asarray(gate.reshape(-1)), cp.asarray(up.reshape(-1)), cp.asarray(down.reshape(-1))
            mats = cp.asarray(np.array([dg.data.ptr, du.data.ptr, dd.data.ptr], np.uint64))
            pstart, ptok = cp.asarray(np.array([0, 1], np.int32)), cp.asarray(np.zeros(1, np.int32))
            dxq, dxd, dh = cp.asarray(xq), cp.asarray(xd), cp.zeros(F, np.float32)
            G.launch(0, 0, "k_gate_up", ((F + 15) // 16, 1), 128,
                     [("i", ty), ("i", K), ("i", F), ("p", mats.data.ptr), ("p", pstart.data.ptr), ("p", ptok.data.ptr),
                      ("p", dxq.data.ptr), ("p", dxd.data.ptr), ("p", dh.data.ptr)])
            cp.cuda.runtime.deviceSynchronize()
            self.assertTrue(np.array_equal(cp.asnumpy(dh).view(np.uint32), h_cpu.view(np.uint32)), "gate/up type %d" % ty)
            # down: K rows on a 32-value activation (the engine's DN32 path: per sub-block float steps)
            Fd = F * 16
            hq, hd = quant(L, rng.standard_normal(Fd).astype(np.float32), 32)
            v_cpu = np.zeros(K, np.float32)
            for r in range(K):
                L.qx_row_dot(ty, ptr(down[r * (Fd // 256):]), Fd, 1, ptr(hq), ptr(hd), ptr(v_cpu[r:]))
            dhq, dhd, dparts = cp.asarray(hq), cp.asarray(hd), cp.zeros(K, np.float32)
            pslot = cp.asarray(np.zeros(1, np.int32))
            G.launch(0, 0, "k_down", ((K + 15) // 16, 1), 128,
                     [("i", ty), ("i", K), ("i", Fd), ("i", 1), ("p", mats.data.ptr), ("p", pstart.data.ptr),
                      ("p", ptok.data.ptr), ("p", pslot.data.ptr), ("p", dhq.data.ptr), ("p", dhd.data.ptr),
                      ("p", dparts.data.ptr), ("i", 32)])
            cp.cuda.runtime.deviceSynchronize()
            self.assertTrue(np.array_equal(cp.asnumpy(dparts).view(np.uint32), v_cpu.view(np.uint32)), "down type %d" % ty)

    def test_prompt_gemm_exact_at_the_largest_sums(self):
        """L.xmm_mxf (the prompt's experts on cards without tensor cores) sums code * m * x in fp32 and is exact only
        while a run stays below 2^24: the largest codes and scales with inputs of one sign, against the CPU's rows"""
        cp, L, G = self.cp, self.L, self.G
        cols, rows, T = 512, 64, 16
        for ty in TYPES:
            rng = np.random.default_rng(40 + ty)
            nb = rows * cols // 256
            raw = blocks(ty, nb, 9)
            if ty == 16:                                     # the last grid rows (values up to 43), no signs, scale 15
                raw[:, 2:] = np.tile(np.array([0, 0, 0, 0, 0, 0, 0, 0xF0], np.uint8), (nb, 8))
                for j in range(8):
                    raw[:, 2 + 8 * j:6 + 8 * j] = rng.integers(248, 256, (nb, 4))
            elif ty == 17:
                raw[:, 2:66] = rng.integers(496, 512, (nb, 32)).astype(np.uint16).view(np.uint8).reshape(nb, 64)
                raw[:, 66:74] = 0xFF
            xq = rng.integers(96, 128, (T, cols)).astype(np.int8)
            xd = rng.uniform(0.001, 0.02, (T, cols // 256)).astype(np.float32)
            want = np.zeros((T, rows), np.float32)
            for t in range(T):
                for r in range(rows):
                    L.qx_row_dot256(ty, ptr(raw[r * (cols // 256):]), cols, 1, ptr(xq[t:]), ptr(xd[t:]), ptr(want[t, r:]))
            dm, dxq, dxd = cp.asarray(raw.reshape(-1)), cp.asarray(xq), cp.asarray(xd)
            mats = cp.asarray(np.array([dm.data.ptr] * 3, np.uint64))
            pstart, ptok = cp.asarray(np.array([0, T], np.int32)), cp.asarray(np.arange(T, dtype=np.int32))
            pslot, out = cp.zeros(T, np.int32), cp.zeros((T, rows), np.float32)
            G.xmm_mxf(0, 0, ty, cols, rows, 256, 1, mats.data.ptr, 0, pstart.data.ptr, ptok.data.ptr, pslot.data.ptr, 1, 0,
                      dxq.data.ptr, dxd.data.ptr, out.data.ptr, rows)
            cp.cuda.runtime.deviceSynchronize()
            got = cp.asnumpy(out)
            with self.subTest(type=ty):
                self.assertTrue(np.array_equal(got.view(np.uint32), want.view(np.uint32)),
                                "type %d: %d of %d rows differ" % (ty, int((got != want).sum()), want.size))


if __name__ == "__main__":
    unittest.main()
