"""Native GSQ-RCO expert GEMVs (kindi/inkling2_nat.py) vs an FP64 numpy reference of the same math
(ggml dequantised weights x dequantised int8 activations), on real expert tensors of the Q2_K_XL file.

Also: the same expert read from the card arena (offset >= 0) and from pinned host memory (offset < 0) gives
bitwise-equal rows, ids < 0 give zero rows, k does not change a pick's result (verify/prefill rows == decode rows),
and a mutation of each type's decode makes the comparison fail (red proof). GPU-gated: INK2_GPU_TESTS=1."""
import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
NEW = os.environ.get("INK2_TEST_GSQ", "")
GPU = os.environ.get("INK2_GPU_TESTS") == "1" and os.path.exists(NEW)
# (ggml type, block with that type, "gate_up" | "down")
CASES = [(19, 0, "gate_up"), (29, 4, "gate_up"), (16, 6, "gate_up"), (17, 9, "gate_up"), (22, 10, "gate_up"),
         (18, 16, "gate_up"), (42, 0, "down"), (20, 7, "down")]
# one source mutation per type that must break the kernel (red proof)
MUTATIONS = {
    19: ("(qh & 0x8000u) ? -0.125f : 0.125f", "(qh & 0x8000u) ? 0.125f : -0.125f"),
    29: ("(h0 & 8) ? -0.125f", "(h0 & 4) ? -0.125f"),
    16: ("#ifdef NAT_MUTANT", "#if 1"), 17: ("#ifdef NAT_MUTANT", "#if 1"), 22: ("#ifdef NAT_MUTANT", "#if 1"),
    18: ("#ifdef NAT_MUTANT", "#if 1"),
    42: ("__vsub4(q2x(p & 255), 0x01010101u)", "__vsub4(q2x(p & 255), 0x00000000u)"),
    20: ("0x6420", "0x7531"),
}


def _setup():
    import cupy as cp
    from kindi.gguf import GGUF
    from kindi.inkling2p.loader import Loader
    from kindi.inkling2p import ggml as G
    from kindi.inkling2p.engine import _NVFP4_SRC
    g = GGUF(NEW)
    L = Loader(g)
    return cp, g, L, G, cp.RawModule(code=_NVFP4_SRC).get_function("quant_x8")


def _expert(g, L, G, blk, which, e):
    name = "blk.%d.ffn_%s_exps.weight" % (blk, which)
    t = L.where[name]
    ne, ty, off = t[1], t[2], t[3]
    n = int(ne[0]) * int(ne[1])
    per = G.nbytes(ty, n)
    a = g.data_start + off + e * per
    return np.frombuffer(L.mm[a:a + per], np.uint8).copy(), ty, int(ne[0]), int(ne[1])      # cols, rows


def _quant(cp, qk, x16, x2):
    k, cols = x16.shape
    xq = cp.empty((k, cols), cp.int8)
    xs = cp.empty((k, cols // 32), cp.float32)
    xq2 = cp.empty((k, cols), cp.int8) if x2 else None
    nb = k * (cols // 32)
    qk(((nb * 32 + 255) // 256,), (256,), (x16, xq, xs, cp.int32(nb), cp.int32(0), xq2 if x2 else cp.uint64(0)))
    return xq, xs, xq2


def _xdeq(xq, xs, xq2):
    q = xq.get().astype(np.float64)
    if xq2 is not None:
        q = q + xq2.get().astype(np.float64) / 254.0
    return q * np.repeat(xs.get().astype(np.float64), 32, axis=1)


@unittest.skipUnless(GPU, "GPU-gated: INK2_GPU_TESTS=1 and the GSQ GGUF")
class NatGemv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cp, cls.g, cls.L, cls.G, cls.qk = _setup()
        from kindi.inkling2p.nat import NatKernels
        cls.NK = NatKernels
        cls.nk = NatKernels(cls.cp)

    def _run(self, nk, ty, raw, cols, rows, x16, x2, order=(0, 1)):
        """expert 0 of the arena at device offset 4096 (+ pinned host copy of expert 1 as the host tier)"""
        cp = self.cp
        dev = cp.zeros(8192 + raw.size, cp.uint8)
        dev[4096:4096 + raw.size] = cp.asarray(raw)
        pin = cp.cuda.alloc_pinned_memory(raw.size + 64)
        hb = np.frombuffer(pin, np.uint8, raw.size + 64)
        hb[:raw.size] = raw
        tbl = cp.asarray(np.array([[4096, -(0) - 1] + [0] * 126], np.int64))
        ids = cp.asarray(np.array([order[0]] * x16.shape[0], np.int64))
        xq, xs, xq2 = _quant(cp, self.qk, x16, x2)
        k = x16.shape[0]
        y = cp.empty((k, rows), cp.float32)
        nk.gemv(ty, dev, pin.ptr, tbl, ids, xq, xs, xq2, y, cols, rows, k, 0)
        cp.cuda.Device().synchronize()
        yh = cp.empty((k, rows), cp.float32)
        nk.gemv(ty, dev, pin.ptr, tbl, cp.asarray(np.array([order[1]] * k, np.int64)), xq, xs, xq2, yh, cols, rows, k, 0)
        cp.cuda.Device().synchronize()
        return y.get(), yh.get(), _xdeq(xq, xs, xq2), (dev, pin)

    def _x(self, k, cols, seed):
        r = np.random.default_rng(seed)
        x = r.standard_normal((k, cols)) * np.exp(r.standard_normal((k, cols)) * 0.5)
        x[:, ::97] *= 12
        return self.cp.asarray(x.astype(np.float16))

    def test_each_type_matches_fp64_reference_arena_and_host_equal(self):
        for ty, blk, which in CASES:
            raw, rty, cols, rows = _expert(self.g, self.L, self.G, blk, which, 3)
            self.assertEqual(rty, ty)
            ref_w = self.G.ref_dequant(ty, raw.tobytes(), cols * rows).reshape(rows, cols).astype(np.float64)
            for x2 in (False, True):
                x16 = self._x(3, cols, ty)
                ya, yh, xd, _ = self._run(self.nk, ty, raw, cols, rows, x16, x2)
                ref = xd @ ref_w.T
                err = np.abs(ya - ref).max() / np.abs(ref).max()
                self.assertLess(err, 2e-5, "%s x2=%s rel err %g" % (self.G.TYPES[ty][0], x2, err))
                self.assertGreater(np.abs(ref).max(), 1e-3)
                self.assertEqual(ya.tobytes(), yh.tobytes(), "arena vs host differ for type %d" % ty)

    def test_skip_and_pick_independence(self):
        cp = self.cp
        ty, blk, which = 18, 16, "gate_up"
        raw, _, cols, rows = _expert(self.g, self.L, self.G, blk, which, 5)
        x16 = self._x(4, cols, 7)
        ya, _, _, (dev, pin) = self._run(self.nk, ty, raw, cols, rows, x16, True)
        xq, xs, xq2 = _quant(cp, self.qk, x16, True)
        tbl = cp.asarray(np.array([[4096] + [0] * 127], np.int64))
        ids = cp.asarray(np.array([0, -1, 0, -1], np.int64))
        y = cp.full((4, rows), 7.0, cp.float32)
        self.nk.gemv(ty, dev, pin.ptr, tbl, ids, xq, xs, xq2, y, cols, rows, 4, 0)
        y = y.get()
        self.assertTrue((y[1] == 0).all() and (y[3] == 0).all())                      # -1 skip
        self.assertEqual(y[0].tobytes(), ya[0].tobytes())                              # k=4 pick 0 == k=4 all-live pick 0
        self.assertEqual(y[2].tobytes(), ya[2].tobytes())
        one = cp.empty((1, rows), cp.float32)                                           # k=1 decode row == row of k=4
        self.nk.gemv(ty, dev, pin.ptr, tbl, ids[:1], xq[:1], xs[:1], xq2[:1], one, cols, rows, 1, 0)
        self.assertEqual(one.get()[0].tobytes(), ya[0].tobytes())

    def _grouped_vs_decode(self, nk, ty, blk, which):
        cp, G = self.cp, self.G
        raws = [_expert(self.g, self.L, G, blk, which, e) for e in range(5)]
        per, cols, rows = raws[0][0].size, raws[0][2], raws[0][3]
        dev = cp.zeros(per * 5 + 4096, cp.uint8)
        for e in range(5):
            dev[e * per:(e + 1) * per] = cp.asarray(raws[e][0])
        tbl = cp.asarray(np.array([[e * per for e in range(5)] + [0] * 123], np.int64))
        r = np.random.default_rng(ty)
        idn = r.integers(0, 5, 41)
        idn[[3, 17]] = -1
        ids = cp.asarray(idn.astype(np.int64))
        k = ids.shape[0]
        xq, xs, xq2 = _quant(cp, self.qk, self._x(k, cols, ty + 1), True)
        y0, y1 = cp.empty((k, rows), cp.float32), cp.full((k, rows), 9.0, cp.float32)
        nk.gemv(ty, dev, dev, tbl, ids, xq, xs, xq2, y0, cols, rows, k, 0)
        from kindi.inkling2p.nat import group_plan
        o, gs, gc = group_plan(cp, ids)
        nk.gemv_grouped(ty, dev, dev, tbl, ids, o, gs, gc, xq, xs, xq2, y1, cols, rows, k, 0)
        cp.cuda.Device().synchronize()
        return y0.get(), y1.get()

    def test_grouped_kernel_is_bitwise_the_decode_kernel(self):
        for ty, blk, which in CASES:
            y0, y1 = self._grouped_vs_decode(self.nk, ty, blk, which)
            self.assertEqual(y0.tobytes(), y1.tobytes(), "grouped != decode for type %d" % ty)

    def test_mutated_grouped_kernel_is_detected(self):
        from kindi.inkling2p.nat import NAT_SRC
        a = "                    if (j < nm) {"
        self.assertIn(a, NAT_SRC)
        nk = self.NK(self.cp, source=NAT_SRC.replace(a, "                    if (j < nm - (nm > 2 ? 1 : 0)) {"))
        y0, y1 = self._grouped_vs_decode(nk, 20, 7, "down")
        self.assertNotEqual(y0.tobytes(), y1.tobytes())

    def _tiled_vs_decode(self, nk, ty, blk, which, k, ne, x2=True):
        cp, G = self.cp, self.G
        raws = [_expert(self.g, self.L, G, blk, which, e) for e in range(ne)]
        per, cols, rows = raws[0][0].size, raws[0][2], raws[0][3]
        dev = cp.zeros(per * ne + 4096, cp.uint8)
        for e in range(ne):
            dev[e * per:(e + 1) * per] = cp.asarray(raws[e][0])
        tbl = cp.asarray(np.array([[e * per for e in range(ne)] + [0] * (128 - ne)], np.int64))
        r = np.random.default_rng(ty + 100)
        idn = r.integers(0, ne, k)
        idn[[3, min(17, k - 2)]] = -1
        ids = cp.asarray(idn.astype(np.int64))
        xq, xs, xq2 = _quant(cp, self.qk, self._x(k, cols, ty + 1), x2)
        y0, y1 = cp.empty((k, rows), cp.float32), cp.full((k, rows), 9.0, cp.float32)
        nk.gemv(ty, dev, dev, tbl, ids, xq, xs, xq2, y0, cols, rows, k, 0)
        from kindi.inkling2p.nat import group_plan
        o, gs, gc = group_plan(cp, ids)
        nk.gemv_tiled(ty, dev, dev, tbl, ids, o, gs, gc, xq, xs, xq2, y1, cols, rows, k, 0)
        cp.cuda.Device().synchronize()
        return y0.get(), y1.get(), idn

    def test_tiled_kernel_is_the_decode_kernel_up_to_summation_order(self):
        # 41 picks over 5 experts (8 per expert) and 90 over 2 (45 per expert: more than one TK_MP pick chunk), ids < 0 -> 0
        for ty, blk, which in CASES:
            for k, ne in ((41, 5), (90, 2)):
                y0, y1, idn = self._tiled_vs_decode(self.nk, ty, blk, which, k, ne)
                self.assertTrue((y1[idn < 0] == 0).all())
                self.assertGreater(np.abs(y0).max(), 1e-3)
                err = np.abs(y1 - y0).max() / np.abs(y0).max()
                self.assertLess(err, 5e-6, "tiled != decode for type %d k=%d: %g" % (ty, k, err))

    def test_tiled_kernel_small_groups_and_no_second_term(self):
        """groups of 1..7 picks per expert (tails of the pick-group unrolling, stale shared-memory picks never reach y), with and
        without the second int8 term: still the decode kernel up to summation order"""
        for ty, blk, which in CASES:
            for x2 in (True, False):
                y0, y1, idn = self._tiled_vs_decode(self.nk, ty, blk, which, 13, 6, x2)
                self.assertTrue((y1[idn < 0] == 0).all())
                err = np.abs(y1 - y0).max() / np.abs(y0).max()
                self.assertLess(err, 5e-6, "type %d x2=%s: %g" % (ty, x2, err))

    def test_mutated_activation_sums_are_detected(self):
        """the per-(unit, pick) activation sums the IQ1 delta terms use are computed once per tile (x_group_sums); a wrong second-term
        weight must show in the IQ1 types"""
        from kindi.inkling2p.nat import NAT_SRC
        a = "r[g] = X2 ? s * 254 + s2 : s;"
        self.assertIn(a, NAT_SRC)
        nk = self.NK(self.cp, source=NAT_SRC.replace(a, "r[g] = X2 ? s * 127 + s2 : s;"))
        for ty, blk, which in CASES[:2]:
            y0, y1, _ = self._tiled_vs_decode(nk, ty, blk, which, 90, 2)
            self.assertGreater(np.abs(y1 - y0).max() / np.abs(y0).max(), 1e-3)

    def _throughput(self, ty, blk, which, k=768, ne=24):
        """GMAC/s of gemv_tiled (best of 5 timings) on k picks spread over ne experts (prefill-window-like: ~32 picks per expert)"""
        import time
        from kindi.inkling2p.nat import group_plan
        cp, G = self.cp, self.G
        raws = [_expert(self.g, self.L, G, blk, which, e) for e in range(ne)]
        per, cols, rows = raws[0][0].size, raws[0][2], raws[0][3]
        dev = cp.zeros(per * ne + 4096, cp.uint8)
        for e in range(ne):
            dev[e * per:(e + 1) * per] = cp.asarray(raws[e][0])
        tbl = cp.asarray(np.array([[e * per for e in range(ne)] + [0] * (128 - ne)], np.int64))
        ids = cp.asarray(np.random.default_rng(1).integers(0, ne, k).astype(np.int64))
        xq, xs, xq2 = _quant(cp, self.qk, self._x(k, cols, ty), True)
        y = cp.empty((k, rows), cp.float32)
        o, gs, gc = group_plan(cp, ids)
        f = lambda: self.nk.gemv_tiled(ty, dev, dev, tbl, ids, o, gs, gc, xq, xs, xq2, y, cols, rows, k, 0)
        f(); f(); cp.cuda.Device().synchronize()
        best = 1e9
        for _ in range(5):
            t = time.perf_counter()
            for _ in range(8):
                f()
            cp.cuda.Device().synchronize()
            best = min(best, (time.perf_counter() - t) / 8)
        return k * rows * cols / best / 1e9

    def test_tiled_kernel_throughput_floor(self):
        """the prefill expert GEMM must keep >= 1.2x the kernel of b0d56f5 (this test's inputs, P4: IQ2_XXS ~957, IQ1_M ~596 GMAC/s;
        landed kernel 1200-1480 / ~900): floors 1150 / 710"""
        self.assertGreater(self._throughput(16, 6, "gate_up"), 1150)
        self.assertGreater(self._throughput(29, 4, "gate_up"), 710)

    def test_mutated_tiled_kernel_is_detected(self):
        from kindi.inkling2p.nat import NAT_SRC
        a = "const int nm = min(TK_MP, cnt - b0);"
        self.assertIn(a, NAT_SRC)
        nk = self.NK(self.cp, source=NAT_SRC.replace(a, "const int nm = min(TK_MP, cnt - b0) - (cnt - b0 > 2 ? 1 : 0);"))
        y0, y1, _ = self._tiled_vs_decode(nk, 20, 7, "down", 90, 2)
        self.assertGreater(np.abs(y1 - y0).max() / np.abs(y0).max(), 1e-3)

    def test_mutation_of_each_type_is_detected(self):
        from kindi.inkling2p.nat import NAT_SRC
        for ty, blk, which in CASES:
            raw, _, cols, rows = _expert(self.g, self.L, self.G, blk, which, 3)
            ref_w = self.G.ref_dequant(ty, raw.tobytes(), cols * rows).reshape(rows, cols).astype(np.float64)
            a, b = MUTATIONS[ty]
            self.assertIn(a, NAT_SRC)
            nk = self.NK(self.cp, source=NAT_SRC.replace(a, b))
            ya, _, xd, _ = self._run(nk, ty, raw, cols, rows, self._x(2, cols, ty), False)
            err = np.abs(ya - xd @ ref_w.T).max() / np.abs(xd @ ref_w.T).max()
            self.assertGreater(err, 1e-2, "mutation of type %d not detected (err %g)" % (ty, err))


if __name__ == "__main__":
    unittest.main()
