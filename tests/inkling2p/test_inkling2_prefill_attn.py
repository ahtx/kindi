"""Batched causal prefill-window attention (INK2_PREFILL_ATTN).

GPU-gated (INK2_GPU_TESTS=1, Tesla P4). Gate (user decision, 2026-11-28): a tight tolerance against an FP64
numpy reference of the per-row path's math, and top tokens equal on window logits; exact greedy text is not
required. Run each class in its own process.

Kernel class: ``attn_prefill`` + ``store_window_rows`` vs an FP64 reference for window sizes 1/9/64,
row_begin 0 and ~1000, a sliding layer (ring T = swa + 7, wrapped) and a global layer (T = ctx).
Engine class: prefill_rows with prefill_attn on vs off (per-row kernels), ~1000 tokens of context.
"""
import os
import unittest

import numpy as np

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
NH, NKV, HD = 24, 4, 128


def ref_attention(q, kfull, vfull, prof, sink, p0, lim, extent):
    """FP64: q (B,nh,hd), kfull/vfull (P,nkv,hd) logical rows 0..p0+B-1, prof (B,nh,extent), sink (B,nh)."""
    B = q.shape[0]
    rep = NH // NKV
    out = np.zeros((B, NH, HD))
    for r in range(B):
        pos = p0 + r
        t = np.arange(max(0, pos - lim + 1), pos + 1)
        dist = pos - t
        for h in range(NH):
            kv = h // rep
            a = (kfull[t, kv] @ q[r, h]) / np.sqrt(HD) + np.where(dist < extent, prof[r, h, np.minimum(dist, extent - 1)], 0.0)
            m = max(a.max(), sink[r, h])
            e = np.exp(a - m)
            out[r, h] = (e @ vfull[t, kv]) / (e.sum() + np.exp(sink[r, h] - m))
    return out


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


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class PrefillAttnKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from kindi.inkling2p import engine as E
        mod = cp.RawModule(code=E._NVFP4_SRC)
        cls.kern, cls.store = mod.get_function("attn_prefill"), mod.get_function("store_window_rows")

    def _run(self, B, p0, T, extent, lim, seed=0):
        import cupy as cp
        rng = np.random.RandomState(seed)
        P = p0 + B
        h16 = lambda a: a.astype(np.float16)
        kfull = h16(rng.randn(P, NKV, HD) * 1.5)
        vfull = h16(rng.randn(P, NKV, HD))
        q = h16(rng.randn(B, NH, HD))
        prof = (rng.randn(B, NH, extent) * 0.7).astype(np.float32)
        sink = (rng.randn(B, NH)).astype(np.float32)
        ring_k = np.zeros((T, NKV, HD), np.float16)
        ring_v = np.zeros((T, NKV, HD), np.float16)
        for t in range(max(0, p0 - T), p0):            # state before the window
            ring_k[t % T], ring_v[t % T] = kfull[t], vfull[t]
        out = cp.empty((B, NH, HD), cp.float32)
        dk, dv = cp.asarray(ring_k), cp.asarray(ring_v)
        wk, wv = cp.asarray(kfull[p0:]), cp.asarray(vfull[p0:])
        self.kern((NH, (B + 31) // 32), (256,),
                  (cp.asarray(q), dk, dv, wk, wv, cp.asarray(prof), cp.asarray(sink), out,
                   np.int32(NH), np.int32(NKV), np.int32(T), np.int32(NH // NKV), np.int32(B),
                   np.int32(p0), np.int32(extent), np.int32(lim)))
        n = NKV * HD
        for dst, src in ((dk, wk), (dv, wv)):
            self.store((int((n + 255) // 256), B), (256,),
                       (dst, src, np.int32(p0), np.int32(T), np.int32(n), np.int32(B)))
        ref = ref_attention(q.astype(np.float64), kfull.astype(np.float64), vfull.astype(np.float64),
                            prof.astype(np.float64), sink.astype(np.float64), p0, lim, extent)
        got = cp.asnumpy(out).astype(np.float64)
        err = np.abs(got - ref).max() / np.abs(ref).max()
        self.assertLess(err, 1e-5, "B=%d p0=%d T=%d rel err %g" % (B, p0, T, err))
        # ring after the window == the last min(T, P) logical rows
        want_k = ring_k.copy()
        for t in range(p0, P):
            want_k[t % T] = kfull[t]
        self.assertEqual(cp.asnumpy(dk).tobytes(), want_k.tobytes(), "ring K store")

    def test_sliding(self):                  # swa 1024 (ring 1031), first-layer type
        for B in (1, 9, 64):
            for p0 in (0, 1000):
                self._run(B, p0, 1031, 1024, 1024, seed=B + p0)

    def test_global(self):                   # last-layer type: T = ctx, extent = relative_extent-like
        for B in (1, 9, 64):
            for p0 in (0, 1000):
                self._run(B, p0, 1280, 1536, 1280, seed=7 + B + p0)


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class PrefillAttnKvKernel(unittest.TestCase):
    """attn_prefill_kv (one block = kv head x 8 rows x its 6 q heads, K/V tile shared) vs the FP64 reference
    (f16 ring) and vs attn_prefill_q (quantised ring, same dequant). Run in its own process."""

    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from kindi.inkling2p import engine as E
        mod = cp.RawModule(code=E._NVFP4_SRC)
        cls.kv, cls.kvq = mod.get_function("attn_prefill_kv"), mod.get_function("attn_prefill_kv_q")
        cls.oldq = mod.get_function("attn_prefill_q")

    def _args(self, cp, B, p0, T, extent, lim, seed):
        rng = np.random.RandomState(seed)
        P = p0 + B
        h16 = lambda a: a.astype(np.float16)
        d = dict(kfull=h16(rng.randn(P, NKV, HD) * 1.5), vfull=h16(rng.randn(P, NKV, HD)), q=h16(rng.randn(B, NH, HD)),
                 prof=(rng.randn(B, NH, extent) * 0.7).astype(np.float32), sink=rng.randn(B, NH).astype(np.float32))
        return d

    def _launch(self, k, cp, B, p0, T, extent, lim, bufs, d):
        out = cp.zeros((B, NH, HD), cp.float32)
        k(((NKV), (B + 7) // 8), (256,), (cp.asarray(d["q"]),) + bufs +
          (cp.asarray(d["prof"]), cp.asarray(d["sink"]), out, np.int32(NH), np.int32(NKV), np.int32(T), np.int32(NH // NKV),
           np.int32(B), np.int32(p0), np.int32(extent), np.int32(lim)))
        return cp.asnumpy(out).astype(np.float64)

    def test_f16_vs_fp64(self):
        import cupy as cp
        for (B, p0, T, ext, lim) in ((1, 0, 1031, 1024, 1024), (9, 1000, 1031, 1024, 1024), (64, 1000, 1031, 1024, 1024),
                                     (37, 0, 1280, 1536, 1280), (100, 1000, 1280, 1536, 1280), (512, 1500, 2048, 1536, 2048)):
            d = self._args(cp, B, p0, T, ext, lim, B + p0)
            P = p0 + B
            ring_k = np.zeros((T, NKV, HD), np.float16); ring_v = np.zeros((T, NKV, HD), np.float16)
            for t in range(max(0, p0 - T), p0):
                ring_k[t % T], ring_v[t % T] = d["kfull"][t], d["vfull"][t]
            got = self._launch(self.kv, cp, B, p0, T, ext, lim, (cp.asarray(ring_k), cp.asarray(ring_v), cp.asarray(d["kfull"][p0:]), cp.asarray(d["vfull"][p0:])), d)
            ref = ref_attention(d["q"].astype(np.float64), d["kfull"].astype(np.float64), d["vfull"].astype(np.float64),
                                d["prof"].astype(np.float64), d["sink"].astype(np.float64), p0, lim, ext)
            err = np.abs(got - ref).max() / np.abs(ref).max()
            self.assertLess(err, 1e-5, "B=%d p0=%d rel err %g" % (B, p0, err))

    def test_quantised_matches_attn_prefill_q(self):
        import cupy as cp
        rng = np.random.RandomState(5)

        def rows(n, rb, sc_off):
            a = rng.randint(0, 256, (n, NKV, rb)).astype(np.uint8)
            a[:, :, sc_off:] = np.frombuffer(np.full((n, NKV, 4), 0.02, np.float16).tobytes(), np.uint8).reshape(n, NKV, 8)
            return cp.asarray(a)
        for (B, p0, T, ext, lim) in ((9, 1000, 1031, 1024, 1024), (130, 1000, 1280, 1536, 1280), (512, 1500, 2048, 1536, 2048)):
            d = self._args(cp, B, p0, T, ext, lim, B)
            bufs = (rows(T, 136, 128), rows(T, 72, 64), rows(B, 136, 128), rows(B, 72, 64))
            new = self._launch(self.kvq, cp, B, p0, T, ext, lim, bufs, d)
            out = cp.zeros((B, NH, HD), cp.float32)
            self.oldq((NH, (B + 31) // 32), (256,), (cp.asarray(d["q"]),) + bufs +
                      (cp.asarray(d["prof"]), cp.asarray(d["sink"]), out, np.int32(NH), np.int32(NKV), np.int32(T), np.int32(NH // NKV),
                       np.int32(B), np.int32(p0), np.int32(ext), np.int32(lim)))
            old = cp.asnumpy(out).astype(np.float64)
            err = np.abs(new - old).max() / np.abs(old).max()
            self.assertLess(err, 1e-5, "B=%d p0=%d rel err %g" % (B, p0, err))


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class PrefillAttnEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 1280}, log=lambda *a, **kw: None)
        cls.ids = [int(t) for t in cls.K.nanbeige.tok.encode(
            " ".join("Item %d: the quick brown fox number %d jumps over lazy dog %d times." % (i, i * 7, i % 5)
                     for i in range(400)))]

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.K = None
        gc.collect()
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    def _check(self, B, n0):
        import cupy as cp
        eng = self.K.nanbeige.eng
        eng.prefill_gemm = False                      # isolate the attention change
        self.assertGreater(len(self.ids), n0 + B)
        eng.reset()
        eng.prefill_attn = False
        for i in range(0, n0, 64):
            eng.prefill_rows(self.ids[i:min(n0, i + 64)])
        st = eng.snapshot()
        win = self.ids[n0:n0 + B]
        eng.prefill_rows(win)
        ref = cp.asnumpy(eng.logits_buf).astype(np.float64).copy()
        eng.restore(st)
        eng.prefill_attn = True
        try:
            eng.prefill_rows(win)
        finally:
            eng.prefill_attn = type(eng).prefill_attn
        got = cp.asnumpy(eng.logits_buf).astype(np.float64).copy()
        self.assertEqual(int(got.argmax()), int(ref.argmax()), "top token B=%d n0=%d" % (B, n0))
        if eng.kvq:     # quantised KV (k8v4): a 4-bit V code flip moves a logit by more than the top-5 gaps: top-1 equal + 3 of 5 shared
            self.assertGreaterEqual(len(set(np.argsort(-got)[:5]) & set(np.argsort(-ref)[:5])), 3, "top-5 overlap")
        else:   # attn_prefill_kv is not bitwise attn_prefill (other tile boundaries -> other online-softmax rescale order, ~1e-7):
                # a near-tie at rank 5 may swap; top-1 equal and >= 4 of 5 shared
            self.assertGreaterEqual(len(set(np.argsort(-got)[:5]) & set(np.argsort(-ref)[:5])), 4, "top-5 overlap")
        # fp16 storage of every layer output turns any fp32 reorder into ~3e-4 relative flips per layer that
        # compound over 48 visits, so window logits move by an amount set by the text (the accepted tiled
        # expert GEMM, a pure fp32 reorder, moves them rms 2e-3..1.2e-1 at B=9/64 on these prompts). The
        # logit check is therefore a top-token / gross-error gate; the tight checks are the FP64 kernel test
        # (1e-5) and test_same_input_per_layer (every visit, identical inputs, KV/conv state bitwise).
        err = np.sqrt(((got - ref) ** 2).mean() / (ref ** 2).mean())
        self.assertLess(err, 0.25, "logit rms rel err %g" % err)
        self.assertGreater(np.abs(ref).max(), 1.0)

    def test_same_input_per_layer(self):
        """Every attention visit of a 64-row window at p0=0 and a 36-row window at p0=64, fed identical
        inputs and state: batched output within fp16-flip tolerance of the per-row path; K/V ring and
        conv state bitwise equal."""
        import cupy as cp
        eng = self.K.nanbeige.eng
        eng.prefill_gemm = False
        cls = type(eng)
        orig = cls.attention_rows
        seen = []

        def wrap(self_, il, Q, Kk, V, B, rb=None, re=None, win_p0=None):
            if win_p0 is None:
                return orig(self_, il, Q, Kk, V, B, rb, re)
            keep = [cp.array(x, copy=True) for x in (self_.kconv[il], self_.vconv[il], self_.k[il], self_.v[il])]
            A0 = cp.asnumpy(orig(self_, il, Q, Kk, V, B, rb, re)).astype(np.float64)
            ref = [cp.array(x, copy=True) for x in (self_.kconv[il], self_.vconv[il], self_.k[il], self_.v[il])]
            self_.kconv[il], self_.vconv[il] = keep[0], keep[1]
            self_.k[il][...] = keep[2]
            self_.v[il][...] = keep[3]
            A1 = orig(self_, il, Q, Kk, V, B, rb, re, win_p0=win_p0)
            d = np.abs(cp.asnumpy(A1).astype(np.float64) - A0).max() / np.abs(A0).max()
            same = all(bool((a == b).all()) for a, b in zip(ref, (self_.kconv[il], self_.vconv[il], self_.k[il], self_.v[il])))
            seen.append((il, win_p0, d, same))
            return A1
        cls.attention_rows = wrap
        try:
            eng.reset()
            eng.prefill_attn = True
            eng.prefill_rows(self.ids[:64])
            eng.prefill_rows(self.ids[64:100])
        finally:
            cls.attention_rows = orig
            eng.prefill_attn = cls.prefill_attn
        self.assertEqual(len(seen), 96)
        for il, p0, d, same in seen:
            self.assertTrue(same, "visit %d p0 %d: KV/conv state differs" % (il, p0))
            self.assertLess(d, 2e-3, "visit %d p0 %d: rel diff %g" % (il, p0, d))

    def test_b1_start(self):
        self._check(1, 0)

    def test_b9_start(self):
        self._check(9, 0)

    def test_b64_start(self):
        self._check(64, 0)

    def test_b9_ctx1000(self):
        self._check(9, 1000)

    def test_b64_ctx1000(self):
        self._check(64, 1000)


if __name__ == "__main__":
    unittest.main()
