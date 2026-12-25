"""Quantised KV cache (INK2_KV=k8v4): K int8 in 32-blocks (136 B / row), V 4-bit in 32-blocks (72 B / row).

Layers: (1) CPU: the host quantiser against an independent FP64 reference, the on-disk/parked-state format
gate; (2) GPU kernels (INK2_GPU_TESTS=1, P4, no pack): every store and reader kernel against an FP64 reference
of the same math on the same stored bytes; (3) GPU engine (pack): decode, snapshot/restore, sizing.
Run each GPU class in its own process (python3 -m unittest tests.test_inkling2_kv_quant.KvQuantEngine).
"""
import os
import unittest

import numpy as np

from kindi.inkling2p import engine as E

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
NH, NKV, HD = 24, 4, 128


# ---- independent FP64 decoders / quantiser (do not use the engine's helpers) -------------------------
def dec_k(raw):
    raw = np.ascontiguousarray(raw)
    q = raw[..., :128].view(np.int8).astype(np.float64).reshape(raw.shape[:-1] + (4, 32))
    d = np.ascontiguousarray(raw[..., 128:]).view(np.float16).astype(np.float64)
    return (q * d[..., None]).reshape(raw.shape[:-1] + (128,))


def dec_v(raw):
    raw = np.ascontiguousarray(raw)
    b = raw[..., :64]
    q = np.stack([b & 15, b >> 4], -1).reshape(raw.shape[:-1] + (4, 32)).astype(np.float64) - 8
    d = np.ascontiguousarray(raw[..., 64:]).view(np.float16).astype(np.float64)
    return (q * d[..., None]).reshape(raw.shape[:-1] + (128,))


def ref_quant(x, kind):
    """FP64 loop reference: returns (dequantised values, per-block scale) of one 128-vector."""
    out = np.zeros(128)
    for b in range(4):
        blk = x[b * 32:(b + 1) * 32].astype(np.float64)
        if kind == "k":
            d = float(np.float16(np.abs(blk).max() / 127.0))
            q = np.clip(np.rint(blk / d), -127, 127) if d else np.zeros(32)
            out[b * 32:(b + 1) * 32] = q * d
        else:
            m = blk[np.argmax(np.abs(blk))]
            d = float(np.float16(m / -8.0))
            q = np.clip(np.floor(blk / d + 8.5), 0, 15) if d else np.full(32, 8.0)
            out[b * 32:(b + 1) * 32] = (q - 8) * d
    return out


class KvQuantHost(unittest.TestCase):
    def _x(self, seed=0, n=64):
        rng = np.random.RandomState(seed)
        x = rng.randn(n, NKV, HD).astype(np.float32) * np.exp(rng.randn(n, NKV, 1)).astype(np.float32)
        x[0] = 0.0                                   # an all-zero row must round-trip to exact zeros
        return x

    def test_row_sizes(self):
        x = self._x()
        self.assertEqual(E.kv_quant_k(x).shape, (64, NKV, 136))
        self.assertEqual(E.kv_quant_v(x).shape, (64, NKV, 72))
        self.assertEqual((E.KQ_ROW, E.VQ_ROW), (136, 72))

    def test_k_vs_fp64_reference(self):
        x = self._x(1)
        raw = E.kv_quant_k(x)
        got = dec_k(raw)
        self.assertTrue((got[0] == 0).all())
        ref = np.array([[ref_quant(x[i, j], "k") for j in range(NKV)] for i in range(len(x))])
        d = np.abs(ref - got)
        scale = np.abs(x).reshape(len(x), NKV, 4, 32).max(-1, keepdims=True) / 127.0
        self.assertLess((d.reshape(len(x), NKV, 4, 32) / np.maximum(scale, 1e-30)).max(), 1.0 + 1e-3)  # <= 1 code
        self.assertLess((d > 1e-12).mean(), 0.005)                    # only rounding-tie flips differ
        # absolute: error within half a step of the stored (fp16) scale
        step = np.repeat(np.ascontiguousarray(raw[..., 128:]).view(np.float16).astype(np.float64), 32, -1)
        self.assertTrue((np.abs(got - x) <= 0.5 * step * (1 + 1e-5) + 1e-30).all())

    def test_v_vs_fp64_reference(self):
        x = self._x(2)
        raw = E.kv_quant_v(x)
        got = dec_v(raw)
        self.assertTrue((got[0] == 0).all())
        ref = np.array([[ref_quant(x[i, j], "v") for j in range(NKV)] for i in range(len(x))])
        d = np.abs(ref - got)
        self.assertLess((d > 1e-12).mean(), 0.005)
        step = np.repeat(np.abs(np.ascontiguousarray(raw[..., 64:]).view(np.float16).astype(np.float64)), 32, -1)
        # the opposite-sign extreme can clip at +7 (one full step), everything else is within half a step
        self.assertTrue((np.abs(got - x) <= 1.0 * step * (1 + 1e-5) + 1e-30).all())
        self.assertLess((np.abs(got - x) > 0.5 * step * (1 + 1e-5)).mean(), 0.02)

    def test_engine_dequant_matches_independent_decoder(self):
        x = self._x(3)
        for q, dq, dec in ((E.kv_quant_k, E.kv_dequant_k, dec_k), (E.kv_quant_v, E.kv_dequant_v, dec_v)):
            raw = q(x)
            self.assertEqual(dq(raw).astype(np.float64).tobytes(), dec(raw).astype(np.float32).astype(np.float64).tobytes())


class KvFormatGate(unittest.TestCase):
    """A parked/saved state carries its KV format; a different format is rejected, never misread."""

    def _eng(self, fmt):
        e = object.__new__(E.Engine)
        e.kv_format, e.kvq, e.xp = fmt, fmt == "k8v4", np
        return e

    def test_snapshot_format_mismatch_rejected(self):
        for have, saved in (("k8v4", "f16"), ("f16", "k8v4")):
            st = {"pos": 0, "slot": 0, "kv_format": saved}
            with self.assertRaises(ValueError):
                self._eng(have).restore(st)

    def test_unversioned_state_is_f16(self):
        with self.assertRaises(ValueError):
            self._eng("k8v4").restore({"pos": 0, "slot": 0})

    def test_env_validation(self):
        os.environ["INK2_KV"] = "q3"
        try:
            e = self._eng("f16")
            e.xp, e.hd, e.nkv, e.kv_caps = np, 128, 1, []
            e.s = type("S", (), {"swa": 4, "swa_pattern": [], "n_logical": 0})()
            with self.assertRaises(ValueError):
                e._init_kv(16)
        finally:
            del os.environ["INK2_KV"]


def ref_decode(q, Kd, Vd, prof, sink, pos, T, window, extent):
    """FP64: one query row. Kd/Vd (T, nkv, hd) are the decoded ring; logical key t lives in slot t % T."""
    rep = NH // NKV
    out = np.zeros((NH, HD))
    t = np.arange(max(0, pos - min(T, window) + 1), pos + 1)
    dist = pos - t
    for h in range(NH):
        kv = h // rep
        a = (Kd[t % T, kv] @ q[h]) / np.sqrt(HD) + np.where(dist < extent, prof[h, np.minimum(dist, extent - 1)], 0.0)
        m = max(a.max(), sink[h])
        e = np.exp(a - m)
        out[h] = (e @ Vd[t % T, kv]) / (e.sum() + np.exp(sink[h] - m))
    return out


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class KvQuantKernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        cls.cp = cp
        cls.mod = cp.RawModule(code=E._NVFP4_SRC)

    def fn(self, name):
        return self.mod.get_function(name)

    def _rows(self, n, seed, scale=1.0):
        rng = np.random.RandomState(seed)
        return (rng.randn(n, NKV, HD) * scale * np.exp(rng.randn(n, NKV, 1) * 0.5)).astype(np.float32)

    # -- stores ----------------------------------------------------------------------------------
    def test_store_kernels_match_host_quantiser(self):
        cp = self.cp
        T, B = 9, 3
        x = self._rows(1, 1)[0]
        v = self._rows(1, 2)[0]
        kd = cp.zeros((T, NKV, 136), cp.uint8)
        vd = cp.zeros((T, NKV, 72), cp.uint8)
        for pos in (0, 5, 13):                                    # 13 wraps (13 % 9 == 4)
            p = cp.asarray(np.array([pos], np.int32))
            self.fn("store_k_q")((1,), (128,), (kd, cp.asarray(x), p, np.int32(NKV), np.int32(T)))
            self.fn("store_v_q")((1,), (128,), (vd, cp.asarray(v), p, np.int32(NKV), np.int32(T)))
            self.assertEqual(cp.asnumpy(kd[pos % T]).tobytes(), E.kv_quant_k(x).tobytes())
            self.assertEqual(cp.asnumpy(vd[pos % T]).tobytes(), E.kv_quant_v(v).tobytes())
        # batch: slot s writes its own ring row at pos[s]
        xs, vs = self._rows(B, 3), self._rows(B, 4)
        kb = cp.zeros((B, T, NKV, 136), cp.uint8)
        vb = cp.zeros((B, T, NKV, 72), cp.uint8)
        pos = cp.asarray(np.array([2, 10, 0], np.int32))
        self.fn("store_k_q_batch")((1, B), (128,), (kb, cp.asarray(xs), pos, np.int32(NKV), np.int32(T), np.int32(B)))
        self.fn("store_v_q_batch")((1, B), (128,), (vb, cp.asarray(vs), pos, np.int32(NKV), np.int32(T), np.int32(B)))
        for s, ps in enumerate((2, 10, 0)):
            self.assertEqual(cp.asnumpy(kb[s, ps % T]).tobytes(), E.kv_quant_k(xs[s]).tobytes())
            self.assertEqual(cp.asnumpy(vb[s, ps % T]).tobytes(), E.kv_quant_v(vs[s]).tobytes())
            others = [i for i in range(T) if i != ps % T]
            self.assertFalse(cp.asnumpy(kb[s, others]).any())
        # staging quantiser (window rows) + byte ring store
        w = self._rows(5, 5)
        kw = cp.empty((5, NKV, 136), cp.uint8)
        self.fn("quant_rows_k")(((5 * NKV * 32 + 255) // 256,), (256,), (kw, cp.asarray(w), np.int32(5 * NKV)))
        self.assertEqual(cp.asnumpy(kw).tobytes(), E.kv_quant_k(w).tobytes())
        ring = cp.zeros((T, NKV, 136), cp.uint8)
        n = NKV * 136
        self.fn("store_window_rows_q")(((n + 255) // 256, 5), (256,), (ring, kw, np.int32(7), np.int32(T), np.int32(n), np.int32(5)))
        for r in range(5):
            self.assertEqual(cp.asnumpy(ring[(7 + r) % T]).tobytes(), cp.asnumpy(kw[r]).tobytes())

    # -- decode readers --------------------------------------------------------------------------
    def _ring(self, T, pos, seed):
        """quantised ring holding the last min(T, pos+1) logical rows, plus its decoded FP64 twin"""
        kr, vr = np.zeros((T, NKV, 136), np.uint8), np.zeros((T, NKV, 72), np.uint8)
        kx, vx = self._rows(pos + 1, seed, 1.5), self._rows(pos + 1, seed + 1)
        for t in range(max(0, pos + 1 - T), pos + 1):
            kr[t % T], vr[t % T] = E.kv_quant_k(kx[t]), E.kv_quant_v(vx[t])
        return kr, vr

    def _decode_case(self, T, pos, window, extent, seed):
        cp = self.cp
        rng = np.random.RandomState(seed)
        kr, vr = self._ring(T, pos, seed)
        q = rng.randn(NH, HD).astype(np.float16)
        prof = (rng.randn(NH, extent) * 0.7).astype(np.float32)
        sink = rng.randn(NH).astype(np.float32)
        ref = ref_decode(q.astype(np.float64), dec_k(kr), dec_v(vr), prof.astype(np.float64),
                         sink.astype(np.float64), pos, T, window, extent)
        return kr, vr, q, prof, sink, ref

    def _check(self, got, ref, what):
        err = np.abs(np.asarray(got, np.float64).reshape(ref.shape) - ref).max() / np.abs(ref).max()
        self.assertLess(err, 1e-5, "%s rel err %g" % (what, err))

    def test_decode_scores_softmax_out(self):
        cp = self.cp
        for T, pos, window, extent in ((1031, 1500, 1024, 1024), (1280, 1279, 1280, 1536), (300, 120, 300, 1536)):
            kr, vr, q, prof, sink, ref = self._decode_case(T, pos, window, extent, T + pos)
            dk, dv = cp.asarray(kr), cp.asarray(vr)
            pdev = cp.asarray(np.array([pos], np.int32))
            att = cp.empty((NH, T), cp.float32)
            per = NH * T
            self.fn("attn_scores_q")((max(1, min(65535, per * 32 // 256 or 1)),), (256,),
                (cp.asarray(q).reshape(-1), dk, att, np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T), np.int32(NH // NKV)))
            p = cp.empty((NH, T), cp.float32)
            self.fn("attn_bias_softmax")((NH,), (256,), (att, cp.asarray(prof), pdev, cp.asarray(sink), np.int32(T),
                                                         np.int32(extent), np.int32(window), p))
            oh = cp.zeros((NH, HD), cp.float32)
            self.fn("attn_out_q")((NH,), (E.KV_AOQ_THREADS,),
                (p, dv, oh.reshape(-1), np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T), np.int32(NH // NKV)))
            self._check(cp.asnumpy(oh), ref, "decode T=%d pos=%d" % (T, pos))
            # batch kernels: slot s of B reads its own ring; slot 1 == the single-row result bitwise
            B = 2
            kb = cp.stack([dk, dk]); vb = cp.stack([dv, dv])
            qb = cp.stack([cp.asarray(q).reshape(-1)] * B).reshape(B, NH, HD)
            attb = cp.empty((B, NH, T), cp.float32)
            self.fn("attn_scores_batch_q")((max(1, min(65535, per * 32 // 256 or 1)), B), (256,),
                (qb, kb, attb, np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T), np.int32(NH // NKV), np.int32(B)))
            self.assertEqual(cp.asnumpy(attb[1]).tobytes(), cp.asnumpy(att).tobytes(), "batch scores bitwise")
            pb = cp.empty((B, NH, T), cp.float32)
            self.fn("attn_bias_softmax_batch")((NH, B), (256,), (attb, cp.stack([cp.asarray(prof)] * B),
                cp.asarray(np.array([pos, pos], np.int32)), cp.stack([cp.asarray(sink)] * B), np.int32(T), np.int32(extent),
                np.int32(window), np.int32(NH), np.int32(B), pb))
            ob = cp.empty((B, NH, HD), cp.float32)
            self.fn("attn_out_batch_q")((NH, B), (E.KV_AOQ_THREADS,),
                (pb, vb, ob, np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T), np.int32(NH // NKV), np.int32(B)))
            self.assertEqual(cp.asnumpy(ob[1]).tobytes(), cp.asnumpy(oh).tobytes(), "batch out bitwise")

    def test_online_split_attention(self):
        cp = self.cp
        for T, pos, P in ((9000, 8999, 2), (9000, 12000, 3), (1031, 600, 1)):
            window = T if T > 2000 else 1024
            extent = 16384 if T > 2000 else 1024
            kr, vr, q, prof, sink, ref = self._decode_case(T, pos, window, extent, 7 + P)
            part = cp.empty((1, NH, P, HD + 2), cp.float32)
            oh = cp.empty((1, NH, HD), cp.float32)
            self.fn("attn_split_online_q")((NH, P, 1), (128,),
                (cp.asarray(q).reshape(1, -1), cp.asarray(kr), cp.asarray(vr), cp.asarray(prof),
                 cp.asarray(np.array([pos], np.int32)), np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T),
                 np.int32(NH // NKV), np.int32(1), np.int32(extent), np.int32(window), np.int32(P), part))
            self.fn("attn_combine_online")((NH, 1), (128,), (cp.asarray(sink), part, np.int32(NH), np.int32(HD),
                                                              np.int32(1), np.int32(P), oh))
            self._check(cp.asnumpy(oh), ref, "online T=%d pos=%d P=%d" % (T, pos, P))

    # -- prefill / verify window kernel ----------------------------------------------------------
    def test_prefill_window_kernel(self):
        cp = self.cp
        for B, p0, T, extent, lim in ((1, 0, 1031, 1024, 1024), (9, 1000, 1031, 1024, 1024), (64, 1000, 1031, 1024, 1024),
                                      (64, 0, 1280, 1536, 1280), (9, 1000, 1280, 1536, 1280)):
            rng = np.random.RandomState(B + p0 + T)
            P = p0 + B
            kx, vx = self._rows(P, B + p0, 1.5), self._rows(P, B + p0 + 1)
            q = rng.randn(B, NH, HD).astype(np.float16)
            prof = (rng.randn(B, NH, extent) * 0.7).astype(np.float32)
            sink = rng.randn(B, NH).astype(np.float32)
            kr, vr = np.zeros((T, NKV, 136), np.uint8), np.zeros((T, NKV, 72), np.uint8)
            for t in range(max(0, p0 - T), p0):
                kr[t % T], vr[t % T] = E.kv_quant_k(kx[t]), E.kv_quant_v(vx[t])
            kw = cp.empty((B, NKV, 136), cp.uint8)
            vw = cp.empty((B, NKV, 72), cp.uint8)
            self.fn("quant_rows_k")(((B * NKV * 32 + 255) // 256,), (256,), (kw, cp.asarray(kx[p0:]), np.int32(B * NKV)))
            self.fn("quant_rows_v")(((B * NKV * 32 + 255) // 256,), (256,), (vw, cp.asarray(vx[p0:]), np.int32(B * NKV)))
            dk, dv = cp.asarray(kr), cp.asarray(vr)
            out = cp.empty((B, NH, HD), cp.float32)
            self.fn("attn_prefill_q")((NH, (B + 31) // 32), (256,),
                (cp.asarray(q), dk, dv, kw, vw, cp.asarray(prof), cp.asarray(sink), out, np.int32(NH), np.int32(NKV),
                 np.int32(T), np.int32(NH // NKV), np.int32(B), np.int32(p0), np.int32(extent), np.int32(lim)))
            for dst, src, n in ((dk, kw, NKV * 136), (dv, vw, NKV * 72)):
                self.fn("store_window_rows_q")(((n + 255) // 256, B), (256,),
                    (dst, src, np.int32(p0), np.int32(T), np.int32(n), np.int32(B)))
            # FP64 reference of the same math on the stored bytes: the logical row t = decoded ring/window row
            kfull = np.zeros((P, NKV, HD)); vfull = np.zeros((P, NKV, HD))
            for t in range(max(0, p0 - T), p0):
                kfull[t], vfull[t] = dec_k(kr[t % T]), dec_v(vr[t % T])
            kfull[p0:], vfull[p0:] = dec_k(cp.asnumpy(kw)), dec_v(cp.asnumpy(vw))
            ref = np.zeros((B, NH, HD))
            for r in range(B):
                pos = p0 + r
                t = np.arange(max(0, pos - lim + 1), pos + 1)
                for h in range(NH):
                    kv = h // (NH // NKV)
                    a = kfull[t, kv] @ q[r, h].astype(np.float64) / np.sqrt(HD) + np.where(pos - t < extent, prof[r, h, np.minimum(pos - t, extent - 1)], 0.0)
                    m = max(a.max(), sink[r, h]); e = np.exp(a - m)
                    ref[r, h] = (e @ vfull[t, kv]) / (e.sum() + np.exp(sink[r, h] - m))
            self._check(cp.asnumpy(out), ref, "prefill B=%d p0=%d T=%d" % (B, p0, T))
            # consistency with decode: row r of the window == the decode kernels on the ring holding rows <= p0 + r
            if B == 9 and p0 == 1000:
                r = B - 1
                kfin, vfin = dk, dv                       # ring after the window store holds rows up to p0 + B - 1
                pos = p0 + r
                att = cp.empty((NH, T), cp.float32)
                self.fn("attn_scores_q")((max(1, min(65535, NH * T * 32 // 256)),), (256,),
                    (cp.asarray(q[r]).reshape(-1), kfin, att, np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T), np.int32(NH // NKV)))
                p = cp.empty((NH, T), cp.float32)
                self.fn("attn_bias_softmax")((NH,), (256,), (att, cp.asarray(prof[r]), cp.asarray(np.array([pos], np.int32)),
                    cp.asarray(sink[r]), np.int32(T), np.int32(extent), np.int32(lim), p))
                oh = cp.zeros((NH, HD), cp.float32)
                self.fn("attn_out_q")((NH,), (E.KV_AOQ_THREADS,),
                    (p, vfin, oh.reshape(-1), np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T), np.int32(NH // NKV)))
                d = np.abs(cp.asnumpy(oh) - cp.asnumpy(out[r])).max() / np.abs(cp.asnumpy(oh)).max()
                self.assertLess(d, 1e-5, "prefill row vs decode kernels")

    def test_pinned_dram_tier_store_and_zero(self):
        cp = self.cp
        keep = []
        T = 8
        k = E.Engine._pinned_array(cp, (T, NKV, 136), cp.uint8, keep)
        v = E.Engine._pinned_array(cp, (T, NKV, 72), cp.uint8, keep)
        e = object.__new__(E.Engine)
        e.xp, e.nkv, e.hd, e.kv_caps, e.k, e.v = cp, NKV, HD, [T], [k], [v]
        e.kvq, e.kv_format = True, "k8v4"
        e._kzero = e._kstore = e._kstoreT = None
        e.pos_dev = cp.zeros(1, cp.int32)
        x, y = self._rows(12, 1), self._rows(12, 2)
        for pos in range(12):
            e.pos = pos
            e._store_eager_kv(0, cp.asarray(x[pos]), cp.asarray(y[pos]))
        cp.cuda.Device().synchronize()
        import ctypes
        view = lambda a: np.frombuffer(ctypes.string_at(ctypes.cast(a.data.ptr, ctypes.POINTER(ctypes.c_uint8)), a.nbytes),
                                       np.uint8).reshape(a.shape).copy()
        gk, gv = view(k), view(v)
        for s in range(T):
            t = 11 - ((11 - s) % T)
            self.assertEqual(gk[s].tobytes(), E.kv_quant_k(x[t]).tobytes())
            self.assertEqual(gv[s].tobytes(), E.kv_quant_v(y[t]).tobytes())
        e._zero_kv()
        cp.cuda.Device().synchronize()
        self.assertFalse(view(k).any() or view(v).any())


@unittest.skipUnless(GPU and os.path.isdir(PACK), "GPU-gated: INK2_GPU_TESTS=1 and a pack")
class KvQuantEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["INK2_KV"] = "k8v4"
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 1280}, log=lambda *a, **kw: None)
        cls.eng = cls.K.nanbeige.eng
        cls.ids = [int(t) for t in cls.K.nanbeige.tok.encode(
            " ".join("Item %d: the quick brown fox number %d jumps over lazy dog %d times." % (i, i * 7, i % 5)
                     for i in range(100)))]

    def test_format_and_size(self):
        e = self.eng
        self.assertEqual((e.kv_format, e.kvq), ("k8v4", True))
        self.assertEqual((e.k[0].dtype, e.k[0].shape[-1], e.v[0].shape[-1]), (np.uint8, 136, 72))
        f16 = e.batch_slots * sum(cap * e.nkv * e.hd * 4 for cap in e.kv_caps)
        self.assertAlmostEqual(e.kv_bytes / f16, 208 / 512, places=6)

    def test_snapshot_restore_roundtrip_bitwise(self):
        import cupy as cp
        e = self.eng
        e.reset()
        for t in self.ids[:40]:
            e.decode(t)
        st = e.snapshot()
        self.assertEqual(st["kv_format"], "k8v4")
        for t in self.ids[40:46]:
            e.decode(t)
        # (the first replay after a snapshot differs from later ones at f16 too: the decode slot cache is warm
        # by then; so the bitwise check is restore -> replay twice, plus the parked bytes themselves)
        runs = []
        for _ in range(2):
            e.restore(st)
            back = e.snapshot()
            for key in ("k", "v"):
                for x, y in zip(st[key], back[key]):
                    self.assertEqual(x.tobytes(), y.tobytes(), "restored %s bytes" % key)
            runs.append([cp.asnumpy(e.decode(t)).copy() for t in self.ids[40:46]])
        for x, y in zip(*runs):
            self.assertEqual(x.tobytes(), y.tobytes())
        with self.assertRaises(ValueError):
            e.restore(dict(st, kv_format="f16"))
        legacy = {k: v for k, v in st.items() if k != "kv_format"}
        with self.assertRaises(ValueError):
            e.restore(legacy)
