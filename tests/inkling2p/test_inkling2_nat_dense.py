"""Native dense (attention / head) GEMVs (kindi/inkling2_nat.py natd_*) for the GSQ-RCO file: Q4_K, Q5_K, Q6_K, IQ4_XS rows served
in their verbatim ggml bytes vs an FP64 numpy reference of the same math (ggml dequantised weights x dequantised int8 activations)
on real tensors; every row of a k > 1 call is bitwise the k=1 (decode) row; a source mutation per type is detected (red proof).
GPU-gated: INK2_GPU_TESTS=1."""
import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
from test_inkling2_nat_gemv import NEW, GPU, _setup, _quant, _xdeq

TYPES = (12, 13, 14, 23)
MUTATIONS = {
    12: ("const u8* q = x + 16 + 32 * (sub >> 1);", "const u8* q = x + 16 + 32 * (sub & 1);"),
    13: ("(((hv[k] >> sub) & 0x01010101u) << 4)", "(((hv[k] >> sub) & 0x01010101u) << 3)"),
    14: ("__vsub4(lo | hi, 0x20202020u)", "__vsub4(lo | hi, 0x10101010u)"),
    23: ("(ld16(x + 2) >> (2 * sub)) & 3u) << 4)", "(ld16(x + 2) >> (2 * sub)) & 3u) << 3)"),
}


def dense_tensor(L, ty, part=""):
    """first dense tensor of ggml type ty in the file (attention weights / the head) whose name contains part"""
    for name, t in L.where.items():
        if (L.src_ty or {}).get(name, t[2]) == ty and ("attn_" in name or name == "output.weight") and part in name and len(t[1]) == 2:
            return name, t
    return None, None


@unittest.skipUnless(GPU, "GPU-gated: INK2_GPU_TESTS=1 and the GSQ GGUF")
class NatDense(unittest.TestCase):
    ROWS = 600

    @classmethod
    def setUpClass(cls):
        cls.cp, cls.g, cls.L, cls.G, cls.qk = _setup()
        from kindi.inkling2p.nat import NatKernels
        cls.NK = NatKernels
        cls.nk = NatKernels(cls.cp)

    def _w(self, ty, part=""):
        name, t = dense_tensor(self.L, ty, part)
        self.assertIsNotNone(name, "no dense tensor of type %d in the file" % ty)
        cols = int(t[1][0])
        rows = min(self.ROWS, int(t[1][1]))
        per = self.G.nbytes(ty, cols * rows)
        a = self.g.data_start + t[3]
        raw = np.frombuffer(self.L.mm[a:a + per], np.uint8).copy()
        ref = self.G.ref_dequant(ty, raw.tobytes(), cols * rows).reshape(rows, cols).astype(np.float64)
        return raw, cols, rows, ref

    def _x(self, k, cols, seed):
        r = np.random.default_rng(seed)
        x = r.standard_normal((k, cols)) * np.exp(r.standard_normal((k, cols)) * 0.5)
        x[:, ::97] *= 12
        return self.cp.asarray(x.astype(np.float16))

    def _run(self, nk, ty, raw, cols, rows, x16, x2):
        cp = self.cp
        xq, xs, xq2 = _quant(cp, self.qk, x16, x2)
        k = x16.shape[0]
        y = cp.empty((k, rows), cp.float32)
        nk.dense(ty, cp.asarray(raw), xq, xs, xq2, y, cols, rows, k)
        cp.cuda.Device().synchronize()
        return y.get(), _xdeq(xq, xs, xq2), (xq, xs, xq2)

    def test_each_type_matches_fp64_reference(self):
        for ty in TYPES:
            raw, cols, rows, ref_w = self._w(ty)
            for x2 in (False, True):
                y, xd, _ = self._run(self.nk, ty, raw, cols, rows, self._x(3, cols, ty), x2)
                ref = xd @ ref_w.T
                self.assertGreater(np.abs(ref).max(), 1e-3)
                err = np.abs(y - ref).max() / np.abs(ref).max()
                self.assertLess(err, 2e-5, "%s x2=%s rel err %g" % (self.G.TYPES[ty][0], x2, err))

    def test_rows_of_wide_calls_are_bitwise_decode_rows(self):
        cp = self.cp
        for ty in TYPES:
            raw, cols, rows, _ = self._w(ty)
            w = cp.asarray(raw)
            for x2 in (False, True):
                x16 = self._x(8, cols, ty + 5)
                y8, _, (xq, xs, xq2) = self._run(self.nk, ty, raw, cols, rows, x16, x2)
                for i in range(8):
                    y1 = cp.empty((1, rows), cp.float32)
                    self.nk.dense(ty, w, xq[i:i + 1], xs[i:i + 1], xq2[i:i + 1] if x2 else None, y1, cols, rows, 1)
                    self.assertEqual(y1.get()[0].tobytes(), y8[i].tobytes(), "type %d row %d" % (ty, i))

    def test_row_dependent_mutation_breaks_wide_vs_decode_rows(self):
        """red proof of the bitwise test: a k-dependent accumulation makes wide-call rows differ from decode rows"""
        from kindi.inkling2p.nat import NAT_SRC
        a = "acc[i] += unit_dot<NS, DELTA>(wv, x, xq2 ? xb : (const int*)0, sxs[i * nunits + u]);"
        self.assertEqual(NAT_SRC.count(a), 1)
        nk = self.NK(self.cp, source=NAT_SRC.replace(a, a.replace("acc[i] += ", "acc[i] += (i ? 1.0001f : 1.f) * ")))
        cp = self.cp
        raw, cols, rows, _ = self._w(14)
        y8, _, (xq, xs, xq2) = self._run(nk, 14, raw, cols, rows, self._x(8, cols, 3), False)
        y1 = cp.empty((1, rows), cp.float32)
        nk.dense(14, cp.asarray(raw), xq[5:6], xs[5:6], None, y1, cols, rows, 1)
        self.assertNotEqual(y1.get()[0].tobytes(), y8[5].tobytes())

    def test_wide_input_rows_chunked_by_shared_memory(self):
        """attn_output has 3072 columns: a k=11 call is split to fit 48 KB of activations; rows stay bitwise k=1 rows"""
        cp = self.cp
        for ty in TYPES:
            raw, cols, rows, ref_w = self._w(ty, "attn_output")
            self.assertEqual(cols, 3072)
            y, xd, (xq, xs, xq2) = self._run(self.nk, ty, raw, cols, rows, self._x(11, cols, ty), True)
            ref = xd @ ref_w.T
            self.assertLess(np.abs(y - ref).max() / np.abs(ref).max(), 2e-5)
            y1 = cp.empty((1, rows), cp.float32)
            self.nk.dense(ty, cp.asarray(raw), xq[10:11], xs[10:11], xq2[10:11], y1, cols, rows, 1)
            self.assertEqual(y1.get()[0].tobytes(), y[10].tobytes())

    def _tiled(self, nk, ty, part, k, x2):
        cp = self.cp
        raw, cols, rows, ref_w = self._w(ty, part)
        x16 = self._x(k, cols, ty + 11)
        xq, xs, xq2 = _quant(cp, self.qk, x16, x2)
        y = cp.empty((k, rows), cp.float32)
        nk.dense(ty, cp.asarray(raw), xq, xs, xq2, y, cols, rows, k, tiled=True)
        cp.cuda.Device().synchronize()
        y0 = cp.empty((k, rows), cp.float32)
        nk.dense(ty, cp.asarray(raw), xq, xs, xq2, y0, cols, rows, k)
        cp.cuda.Device().synchronize()
        return y.get(), y0.get(), _xdeq(xq, xs, xq2) @ ref_w.T

    def test_tiled_gemm_is_the_decode_kernel_up_to_summation_order(self):
        """tiled=True (natdt_*, prefill windows): 200 rows (more than 6 TK_MP chunks, split over blockIdx.y), every type, attn_q and the
        3072-column attn_output, with and without the second int8 term: fp64-reference error as the decode kernel's, rows ~1e-6 of it"""
        for ty in TYPES:
            for part in ("", "attn_output"):
                for x2 in (False, True):
                    y, y0, ref = self._tiled(self.nk, ty, part, 200, x2)
                    self.assertGreater(np.abs(ref).max(), 1e-3)
                    self.assertLess(np.abs(y - ref).max() / np.abs(ref).max(), 2e-5, "type %d %r x2=%s" % (ty, part, x2))
                    self.assertLess(np.abs(y - y0).max() / np.abs(y0).max(), 5e-6, "type %d %r x2=%s vs decode" % (ty, part, x2))

    def test_tiled_gemm_throughput_floor(self):
        """natdt_* on a 512-row window of the 600-row attn_output slice must keep >= 1.2x the kernel of b0d56f5 (P4: Q4_K / Q5_K / IQ4_XS
        ~627 / 615 / 675 GMAC/s; landed ~790-1000 / ~930 / ~1200): floors 750 / 740 / 810"""
        import time
        cp = self.cp
        for ty, floor in ((12, 750), (13, 740), (23, 810)):
            raw, cols, rows, _ = self._w(ty, "attn_output")
            k = 512
            xq, xs, xq2 = _quant(cp, self.qk, self._x(k, cols, ty + 5), True)
            w = cp.asarray(raw)
            y = cp.empty((k, rows), cp.float32)
            f = lambda: self.nk.dense(ty, w, xq, xs, xq2, y, cols, rows, k, tiled=True)
            f(); f(); cp.cuda.Device().synchronize()
            best = 1e9
            for _ in range(5):
                t = time.perf_counter()
                for _ in range(8):
                    f()
                cp.cuda.Device().synchronize()
                best = min(best, (time.perf_counter() - t) / 8)
            gmac = k * rows * cols / best / 1e9
            self.assertGreater(gmac, floor, "type %d: %.0f GMAC/s" % (ty, gmac))

    def test_mutated_dense_activation_sums_are_detected(self):
        from kindi.inkling2p.nat import NAT_SRC
        a = "r[g] = X2 ? s * 254 + s2 : s;"
        self.assertIn(a, NAT_SRC)
        nk = self.NK(self.cp, source=NAT_SRC.replace(a, "r[g] = X2 ? s * 127 + s2 : s;"))
        y, y0, _ = self._tiled(nk, 12, "", 200, True)          # Q4_K: DELTA = 2 (mins x activation sums)
        self.assertGreater(np.abs(y - y0).max() / np.abs(y0).max(), 1e-3)

    def test_mutated_tiled_gemm_is_detected(self):
        from kindi.inkling2p.nat import NAT_SRC
        a = "const int nm = min(TK_MP, k - b0);"
        self.assertEqual(NAT_SRC.count(a), 1)
        nk = self.NK(self.cp, source=NAT_SRC.replace(a, "const int nm = min(TK_MP, k - b0) - (k - b0 > 2 ? 1 : 0);"))
        y, y0, _ = self._tiled(nk, 14, "", 200, False)
        self.assertFalse(np.abs(y - y0).max() / np.abs(y0).max() <= 1e-3)        # NaN (rows never written) counts as detected

    def test_mutation_of_each_type_is_detected(self):
        from kindi.inkling2p.nat import NAT_SRC
        for ty in TYPES:
            raw, cols, rows, ref_w = self._w(ty)
            a, b = MUTATIONS[ty]
            self.assertEqual(NAT_SRC.count(a), 1)
            nk = self.NK(self.cp, source=NAT_SRC.replace(a, b))
            y, xd, _ = self._run(nk, ty, raw, cols, rows, self._x(2, cols, ty), False)
            err = np.abs(y - xd @ ref_w.T).max() / np.abs(xd @ ref_w.T).max()
            self.assertGreater(err, 1e-2, "mutation of type %d not detected (err %g)" % (ty, err))


if __name__ == "__main__":
    unittest.main()
