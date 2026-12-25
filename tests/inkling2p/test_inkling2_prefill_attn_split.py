"""Split-K prefill window attention (INK2_PREFILL_ATTN_SPLIT / INK2_PREFILL_ATTN_DP4A), kernel level, no model.

GPU-gated (INK2_GPU_TESTS=1, Tesla P4; needs < 1 GB of VRAM, so run it with the server stopped).
  * fp32 split kernel vs the shipped attn_prefill_kv_q (same per-key math, only the online-softmax order differs): 2e-5.
  * dp4a kernel vs an FP64 reference that applies the SAME Q quantisation (per row, head, 32-d group; scale max/127): 2e-5,
    so the arithmetic of the kernel is pinned; and vs the unquantised FP64 reference: 5e-2 (random-byte K makes the softmax very sharp; real data is judged by the quality gate) (what the Q quantisation costs).
Depths include non-multiples of the 32-key tile and of the row group, ring wrap (SWA T=1031) and a full ring at 67k.
"""
import os
import unittest

import numpy as np

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
NH, NKV, HD = 24, 8, 128
KQ, VQ = 136, 72


def make_rows(rng, n, rb, sc_off, scale_lo, scale_hi):
    a = rng.randint(0, 256, (n, NKV, rb)).astype(np.uint8)
    sc = rng.uniform(scale_lo, scale_hi, (n, NKV, 4)).astype(np.float16)
    a[:, :, sc_off:sc_off + 8] = np.frombuffer(sc.tobytes(), np.uint8).reshape(n, NKV, 8)
    return a


def deq_k(rows):          # (n, nkv, 136) -> (n, nkv, 128) float64
    n = rows.shape[0]
    v = rows[:, :, :128].view(np.int8).astype(np.float64)
    sc = np.ascontiguousarray(rows[:, :, 128:136]).view(np.float16).astype(np.float64).reshape(n, NKV, 4)
    return v * np.repeat(sc, 32, axis=2)


def deq_v(rows):          # (n, nkv, 72) -> (n, nkv, 128)
    n = rows.shape[0]
    b = rows[:, :, :64]
    e = np.stack([(b & 15).astype(np.float64) - 8, (b >> 4).astype(np.float64) - 8], axis=3).reshape(n, NKV, 128)
    sc = np.ascontiguousarray(rows[:, :, 64:72]).view(np.float16).astype(np.float64).reshape(n, NKV, 4)
    return e * np.repeat(sc, 32, axis=2)


def quant_q(q16):         # emulate the kernel's per (row, head, 32-d group) int8 quantisation; returns dequantised float64 incl. 1/sqrt(128) NOT applied
    q = q16.astype(np.float32).reshape(-1, 4, 32)
    amax = np.abs(q).max(axis=2, keepdims=True)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), np.float32(0))
    qi = np.rint(q * inv)
    sc = (amax * np.float32(1.0 / 127.0)).astype(np.float32)
    return (qi.astype(np.float64) * sc.astype(np.float64)).reshape(q16.shape)


def ref_attention(q, kd, vd, prof, sink, p0, lim, extent, T):
    """FP64. q (B,nh,hd) float64, kd/vd dequantised logical rows (P, nkv, hd) in position order."""
    B = q.shape[0]
    rep = NH // NKV
    out = np.zeros((B, NH, HD))
    for r in range(B):
        pos = p0 + r
        t = np.arange(max(0, pos - lim + 1), pos + 1)
        dist = pos - t
        K = kd[t]
        V = vd[t]
        for kv in range(NKV):
            hs = np.arange(kv * rep, (kv + 1) * rep)
            a = (K[:, kv] @ q[r, hs].T).T / np.sqrt(HD)
            a = a + np.where(dist < extent, prof[r][hs][:, np.minimum(dist, extent - 1)], 0.0)
            m = np.maximum(a.max(axis=1), sink[r, hs])
            e = np.exp(a - m[:, None])
            out[r, hs] = (e @ V[:, kv]) / (e.sum(axis=1) + np.exp(sink[r, hs] - m))[:, None]
    return out


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class PrefillAttnSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from kindi.inkling2p import engine as E
        cls.E, cls.cp = E, cp

    def case(self, B, p0, T, extent, lim, seed):
        cp = self.cp
        rng = np.random.RandomState(seed)
        P = p0 + B
        krows = make_rows(rng, P, KQ, 128, 0.01, 0.05)
        vrows = make_rows(rng, P, VQ, 64, 0.01, 0.05)
        q = (rng.randn(B, NH, HD) * 1.0).astype(np.float16)
        prof = (rng.randn(B, NH, extent) * 0.7).astype(np.float32)
        sink = rng.randn(B, NH).astype(np.float32)
        Kc = np.zeros((T, NKV, KQ), np.uint8)
        Vc = np.zeros((T, NKV, VQ), np.uint8)
        for t in range(max(0, p0 - T), p0):
            Kc[t % T], Vc[t % T] = krows[t], vrows[t]
        d = dict(B=B, p0=p0, T=T, extent=extent, lim=lim, q=q, prof=prof, sink=sink, krows=krows, vrows=vrows,
                 dev=(cp.asarray(q), cp.asarray(Kc), cp.asarray(Vc), cp.asarray(krows[p0:]), cp.asarray(vrows[p0:]),
                      cp.asarray(prof), cp.asarray(sink)))
        return d

    def run_new(self, d, dp, S):
        cp = self.cp
        out = cp.full((d["B"], NH, HD), cp.nan, cp.float32)
        self.E.prefill_attn_split(cp, dp, *d["dev"], out, NH, NKV, d["T"], NH // NKV, d["B"], d["p0"], d["extent"], d["lim"], S=S)
        return cp.asnumpy(out).astype(np.float64)

    def run_old(self, d):
        cp = self.cp
        f = cp.RawModule(code=self.E._NVFP4_SRC).get_function("attn_prefill_kv_q")
        out = cp.zeros((d["B"], NH, HD), cp.float32)
        R = 48 // (NH // NKV)
        f((NKV, (d["B"] + R - 1) // R), (256,), d["dev"] + (out, np.int32(NH), np.int32(NKV), np.int32(d["T"]), np.int32(NH // NKV),
          np.int32(d["B"]), np.int32(d["p0"]), np.int32(d["extent"]), np.int32(d["lim"])))
        return cp.asnumpy(out).astype(np.float64)

    def ref(self, d, quantq):
        B, p0, T = d["B"], d["p0"], d["T"]
        kd, vd = deq_k(d["krows"]), deq_v(d["vrows"])
        q = d["q"].astype(np.float64)
        if quantq:
            q = quant_q(d["q"].reshape(B * NH, HD)).reshape(B, NH, HD)
        return ref_attention(q, kd, vd, d["prof"].astype(np.float64), d["sink"].astype(np.float64), p0, d["lim"], d["extent"], T)

    @staticmethod
    def rel(a, b):
        return np.abs(a - b).max() / np.abs(b).max()

    CASES = [  # (B, p0, T, extent, lim) full-attention-like (T = ctx) and sliding (ring 1031, lim 1024)
        (1, 0, 4096, 1536, 4096), (9, 31, 4096, 1536, 4096), (33, 33, 4096, 1536, 4096), (100, 1000, 4096, 1536, 4096),
        (97, 4097, 8192, 1536, 8192), (512, 1500, 4096, 1536, 4096), (65, 9001, 12288, 1536, 12288),
        (1, 0, 1031, 1024, 1024), (64, 0, 1031, 1024, 1024), (130, 5000, 1031, 1024, 1024), (512, 3, 1031, 1024, 1024),
        (47, 2000, 1031, 1024, 1024),
    ]

    def test_split_matches_shipped_kernel(self):
        for i, (B, p0, T, ext, lim) in enumerate(self.CASES):
            d = self.case(B, p0, T, ext, lim, 100 + i)
            old = self.run_old(d)
            for S in (2, 3, 7, 0):
                got = self.run_new(d, False, S)
                self.assertLess(self.rel(got, old), 2e-5, "split fp32 B=%d p0=%d lim=%d S=%d rel %g" % (B, p0, lim, S, self.rel(got, old)))

    def test_dp4a_matches_quantised_q_reference(self):
        for i, (B, p0, T, ext, lim) in enumerate(self.CASES):
            if B > 130:
                continue
            d = self.case(B, p0, T, ext, lim, 200 + i)
            ref = self.ref(d, True)
            for S in (1, 3, 0):
                got = self.run_new(d, True, S)
                self.assertLess(self.rel(got, ref), 2e-5, "dp4a B=%d p0=%d lim=%d S=%d rel %g" % (B, p0, lim, S, self.rel(got, ref)))

    def test_dp4a_close_to_unquantised_reference(self):
        for i, (B, p0, T, ext, lim) in enumerate(self.CASES):
            if B > 130:
                continue
            d = self.case(B, p0, T, ext, lim, 300 + i)
            ref = self.ref(d, False)
            got = self.run_new(d, True, 0)
            self.assertLess(self.rel(got, ref), 5e-2, "dp4a vs f64 B=%d p0=%d lim=%d rel %g" % (B, p0, lim, self.rel(got, ref)))

    def test_rows_do_not_depend_on_the_window(self):
        """a row is bitwise the same whether it runs in a 512-row window or in a shorter window that starts later (resumed prefill)"""
        cp = self.cp
        for dp in (False, True):
            d = self.case(300, 9000, 12288, 1536, 12288, 500)
            whole = self.run_new(d, dp, 0)
            for lo, n in ((0, 300), (37, 100), (96, 33), (200, 100)):
                d2 = dict(d)
                B2, p02 = n, d["p0"] + lo
                dev = list(d["dev"])
                dev[0] = cp.asarray(d["q"][lo:lo + n]); dev[3] = cp.asarray(d["krows"][p02:p02 + n]); dev[4] = cp.asarray(d["vrows"][p02:p02 + n])
                dev[5] = cp.asarray(d["prof"][lo:lo + n]); dev[6] = cp.asarray(d["sink"][lo:lo + n])
                Kc = d["dev"][1].copy(); Vc = d["dev"][2].copy()          # ring rows below the new window start: rows p0..p0+lo-1 are real keys
                kk = cp.asarray(d["krows"][d["p0"]:p02]); vv = cp.asarray(d["vrows"][d["p0"]:p02])
                Kc[cp.arange(d["p0"], p02) % d["T"]] = kk; Vc[cp.arange(d["p0"], p02) % d["T"]] = vv
                dev[1], dev[2] = Kc, Vc
                d2.update(B=B2, p0=p02, dev=tuple(dev))
                part = self.run_new(d2, dp, 0)
                self.assertTrue(np.array_equal(part, whole[lo:lo + n]), "dp=%s rows %d..%d differ with the window" % (dp, lo, lo + n))

    def test_deep_ring_67k(self):
        for (B, p0) in ((40, 66001), (9, 40007)):
            d = self.case(B, p0, 70000, 1536, 70000, 400 + B)
            old = self.run_old(d)
            ref = self.ref(d, True)
            self.assertLess(self.rel(self.run_new(d, False, 0), old), 2e-5)
            self.assertLess(self.rel(self.run_new(d, True, 0), ref), 2e-5)
            self.assertLess(self.rel(self.run_new(d, True, 5), ref), 2e-5)


if __name__ == "__main__":
    unittest.main()
