"""The decode's card expert slots (kindi.qx_gpu.Kernels.gate_up_slots / down_slots) for the formats of the Qwen4 GSQ IQ3_XXS
file: the fused kernels (k_fgu for IQ2_XXS / IQ2_XS, k_fdn256 for the down rows on 256-value inputs) against the CPU kernels
(kindi/qx_cpu.c) and against the generic kernels (KINDI_QXG_FSLOTS=0 / KINDI_QXG_FSDN256=0): the same bits. Needs a card with
free memory (KINDI_GPU_TESTS=1; the P4 is sm_61); run this file in its own process:
    KINDI_GPU_TESTS=1 python3 -m unittest tests.test_qwen4exp_fused_gpu"""
import os
import unittest

import numpy as np

from kindi import qwen4exp_quant as Q
from tests.test_qwen4exp_iq2_cpu import blocks, ptr, quant

GPU = os.environ.get("KINDI_GPU_TESTS", "") == "1"
K, F = 512, 512                        # down rows: 2 weight blocks of 256 values
# (gate/up format, down format): the pairs of the file's layers, and IQ1_M (generic kernels) beside them
PAIRS = ((16, 21), (16, 17), (17, 17), (17, 22), (18, 18), (21, 21), (22, 22), (22, 21), (21, 18), (29, 29), (16, 29))
HOT = (2, 0, 1)                        # the expert of each pick (all three on the card)


@unittest.skipUnless(GPU, "set KINDI_GPU_TESTS=1 (needs the card's memory)")
class FusedSlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from kindi import qx_cpu, qx_gpu
        cls.cp, cls.L, cls.G = cp, qx_cpu.lib(), qx_gpu.Kernels()
        cls.G._ctx(0)

    def _case(self, tyg, ty, seed, dn):
        cp, L = self.cp, self.L
        rbg, rbd = Q.nbytes(tyg, K), Q.nbytes(ty, F)
        gate = [blocks(tyg, F * K // 256, 10 * seed + e) for e in range(4)]
        up = [blocks(tyg, F * K // 256, 20 * seed + e) for e in range(4)]
        down = [blocks(ty, K * F // 256, 30 * seed + e) for e in range(4)]
        rowbytes = 2 * F * rbg + K * rbd
        hot = np.concatenate([np.concatenate([gate[e].reshape(-1), up[e].reshape(-1), down[e].reshape(-1)])
                              for e in (0, 1, 2)])
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(K).astype(np.float32)
        xq, xd = quant(L, x, 256)
        hq_all, hd_all = [], []
        for _ in HOT:
            q_, d_ = quant(L, rng.standard_normal(F).astype(np.float32), dn)
            hq_all.append(q_); hd_all.append(d_)
        # CPU reference
        h_ref, p_ref = [], []
        for s, e in enumerate(HOT):
            g, u = np.zeros(F, np.float32), np.zeros(F, np.float32)
            for r in range(F):
                L.qx_row_dot256(tyg, ptr(gate[e][r * (K // 256):]), K, 1, ptr(xq), ptr(xd), ptr(g[r:]))
                L.qx_row_dot256(tyg, ptr(up[e][r * (K // 256):]), K, 1, ptr(xq), ptr(xd), ptr(u[r:]))
            ex = np.array([L.qx_expf(float(-v)) for v in g], np.float32)
            h_ref.append((g / (np.float32(1) + ex)) * u)
            v = np.zeros(K, np.float32)
            for r in range(K):
                (L.qx_row_dot if dn == 32 else L.qx_row_dot256)(ty, ptr(down[e][r * (F // 256):]), F, 1, ptr(hq_all[s]), ptr(hd_all[s]), ptr(v[r:]))
            p_ref.append(v)
        return dict(hot=hot, rowbytes=rowbytes, xq=xq, xd=xd, hq=np.concatenate(hq_all), hd=np.concatenate(hd_all),
                    h_ref=np.concatenate(h_ref), p_ref=np.concatenate(p_ref))

    def _run(self, tyg, ty, c, fused, dn, end_slot=2**31 - 1):
        cp, G = self.cp, self.G
        G.DN = dn
        G.FSLOTS = G.FSDN256 = fused
        names = []
        launch = G.launch
        G.launch = lambda dev, st, name, *a: (names.append(name), launch(dev, st, name, *a))[1]
        try:
            idx = cp.asarray(np.array(HOT, np.int32))
            slotmap = cp.asarray(np.array([0, 1, 2, -1], np.int32))
            dhot, dxq, dxd = cp.asarray(c["hot"]), cp.asarray(c["xq"]), cp.asarray(c["xd"])
            dh = cp.zeros(len(HOT) * F, np.float32)
            G.gate_up_slots(0, 0, tyg, K, F, len(HOT), idx.data.ptr, slotmap.data.ptr, dhot.data.ptr, c["rowbytes"],
                            dxq.data.ptr, dxd.data.ptr, dh.data.ptr)
            dhq, dhd = cp.asarray(c["hq"]), cp.asarray(c["hd"])
            dp = cp.zeros(len(HOT) * K, np.float32)
            G.down_slots(0, 0, tyg, ty, K, F, len(HOT), idx.data.ptr, slotmap.data.ptr, dhot.data.ptr, c["rowbytes"],
                         dhq.data.ptr, dhd.data.ptr, dp.data.ptr, end_slot=end_slot)
            cp.cuda.runtime.deviceSynchronize()
        finally:
            G.launch = launch
        return cp.asnumpy(dh), cp.asnumpy(dp), names

    def _check(self, dn, kernel):
        for i, (tyg, ty) in enumerate(PAIRS):
            c = self._case(tyg, ty, 7 + i, dn)
            for fused in (True, False):
                h, p, names = self._run(tyg, ty, c, fused, dn)
                tag = "gate/up %d down %d dn %d %s" % (tyg, ty, dn, "fused" if fused else "generic")
                self.assertTrue(np.array_equal(h.view(np.uint32), c["h_ref"].view(np.uint32)), "gate/up " + tag)
                self.assertTrue(np.array_equal(p.view(np.uint32), c["p_ref"].view(np.uint32)), "down " + tag)
                if fused and tyg in (16, 17, 18, 21, 22):
                    self.assertIn("k_fgu", names, tag)
                if fused and ty in (16, 17, 18, 21, 22) and tyg in (16, 17, 18, 21, 22):
                    self.assertIn(kernel, names, tag)
                if not fused:
                    self.assertNotIn("k_fgu", names)
                    self.assertNotIn(kernel, names)

    def test_down_blocks_256_match_cpu_bits(self):
        self._check(256, "k_fdn256")

    def test_end_slot_leaves_later_slots_alone(self):
        """slots from end_slot on belong to another launch (the elastic part): their rows are not written"""
        c = self._case(21, 21, 3, 256)
        for fused in (True, False):
            _, p, _ = self._run(21, 21, c, fused, 256, end_slot=2)
            for s, e in enumerate(HOT):
                want = np.zeros(K, np.float32) if e >= 2 else c["p_ref"][s * K:(s + 1) * K]
                self.assertTrue(np.array_equal(p[s * K:(s + 1) * K], want), "fused %s pick %d" % (fused, s))


if __name__ == "__main__":
    unittest.main()
