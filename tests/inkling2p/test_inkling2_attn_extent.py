"""Global-layer attention beyond rel_extent: the reference (Inkling2LoopRelativePositionBias) zeroes only the
BIAS for distance >= rel_extent; the key is still attended (global layers are causal-only). FP64 numpy reference
of that semantics at T = 3000 > extent = 1024, for the decode, split-online, batch and prefill-window (also the
verify window) kernels, f16 and k8v4 (_q) KV. GPU-gated; run in its own process."""
import os
import unittest

import numpy as np

from kindi.inkling2p import engine as E
from tests.inkling2p.test_inkling2_kv_quant import dec_k, dec_v

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
NH, NKV, HD, T, EXT = 24, 4, 128, 3000, 1024


def ref_row(q, Kd, Vd, prof, sink, pos, window):
    """one query row; keys = causal + sliding window ONLY; bias = prof[dist] if dist < extent else 0"""
    rep = NH // NKV
    t = np.arange(max(0, pos - window + 1), pos + 1)
    dist = pos - t
    bias = np.where(dist[None, :] < EXT, np.take_along_axis(prof, np.minimum(dist, EXT - 1)[None, :].repeat(NH, 0), 1), 0.0)
    out = np.zeros((NH, HD))
    for h in range(NH):
        kv = h // rep
        a = (Kd[t % T, kv] @ q[h]) / np.sqrt(HD) + bias[h]
        m = max(a.max(), sink[h]); e = np.exp(a - m)
        out[h] = (e @ Vd[t % T, kv]) / (e.sum() + np.exp(sink[h] - m))
    return out


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class AttnBeyondExtent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        cls.cp = cp
        cls.mod = cp.RawModule(code=E._NVFP4_SRC)

    def _data(self, kvq, rows, seed):
        rng = np.random.RandomState(seed)
        kx = (rng.randn(rows, NKV, HD) * 1.5).astype(np.float32)
        vx = rng.randn(rows, NKV, HD).astype(np.float32)
        if kvq:
            kr = np.stack([E.kv_quant_k(x) for x in kx]); vr = np.stack([E.kv_quant_v(x) for x in vx])
            return kr, vr, dec_k(kr), dec_v(vr)
        k, v = kx.astype(np.float16), vx.astype(np.float16)
        return k, v, k.astype(np.float64), v.astype(np.float64)

    def _case(self, kvq, pos=T - 1, seed=3):
        rng = np.random.RandomState(seed)
        K, V, Kd, Vd = self._data(kvq, T, seed)
        q = rng.randn(NH, HD).astype(np.float16)
        prof = (rng.randn(NH, EXT) * 0.7).astype(np.float32)
        sink = rng.randn(NH).astype(np.float32)
        ref = ref_row(q.astype(np.float64), Kd, Vd, prof.astype(np.float64), sink.astype(np.float64), pos, T)
        return K, V, q, prof, sink, ref, Kd, Vd

    def _chk(self, got, ref, what):
        err = np.abs(np.asarray(got, np.float64).reshape(ref.shape) - ref).max() / np.abs(ref).max()
        self.assertLess(err, 1e-5, "%s rel err %g" % (what, err))

    def _each(self):
        for kvq in (False, True):
            yield kvq, "_q" if kvq else ""

    def test_decode_and_batch(self):
        cp = self.cp
        for kvq, sfx in self._each():
            K, V, q, prof, sink, ref, _, _ = self._case(kvq)
            pos = T - 1
            dk, dv = cp.asarray(K), cp.asarray(V)
            per = NH * T
            att = cp.empty((NH, T), cp.float32)
            self.mod.get_function("attn_scores" + sfx)((max(1, min(65535, per * 32 // 256)),), (256,),
                (cp.asarray(q).reshape(-1), dk, att, np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T), np.int32(NH // NKV)))
            p = cp.empty((NH, T), cp.float32)
            self.mod.get_function("attn_bias_softmax")((NH,), (256,), (att, cp.asarray(prof), cp.asarray(np.array([pos], np.int32)),
                cp.asarray(sink), np.int32(T), np.int32(EXT), np.int32(T), p))
            oh = cp.zeros((NH, HD), cp.float32)
            self.mod.get_function("attn_out" + sfx)(((NH,) if kvq else ((NH * HD + 255) // 256,)),
                (E.KV_AOQ_THREADS if kvq else 256,),
                (p, dv, oh.reshape(-1), np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T), np.int32(NH // NKV)))
            self._chk(cp.asnumpy(oh), ref, "decode kvq=%s" % kvq)
            B = 2
            kb, vb = cp.stack([dk, dk]), cp.stack([dv, dv])
            qb = cp.stack([cp.asarray(q)] * B)
            attb = cp.empty((B, NH, T), cp.float32)
            self.mod.get_function("attn_scores_batch" + sfx)((max(1, min(65535, per * 32 // 256)), B), (256,),
                (qb, kb, attb, np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T), np.int32(NH // NKV), np.int32(B)))
            pb = cp.empty((B, NH, T), cp.float32)
            self.mod.get_function("attn_bias_softmax_batch")((NH, B), (256,), (attb, cp.stack([cp.asarray(prof)] * B),
                cp.asarray(np.array([pos, pos], np.int32)), cp.stack([cp.asarray(sink)] * B), np.int32(T), np.int32(EXT),
                np.int32(T), np.int32(NH), np.int32(B), pb))
            ob = cp.empty((B, NH, HD), cp.float32)
            self.mod.get_function("attn_out_batch" + sfx)(((NH, B) if kvq else ((NH * HD + 255) // 256, B)),
                (E.KV_AOQ_THREADS if kvq else 256,),
                (pb, vb, ob, np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T), np.int32(NH // NKV), np.int32(B)))
            self._chk(cp.asnumpy(ob[1]), ref, "batch kvq=%s" % kvq)

    def test_split_online(self):
        cp = self.cp
        for kvq, sfx in self._each():
            K, V, q, prof, sink, ref, _, _ = self._case(kvq, seed=5)
            P = 2
            part = cp.empty((1, NH, P, HD + 2), cp.float32)
            oh = cp.empty((1, NH, HD), cp.float32)
            self.mod.get_function("attn_split_online" + sfx)((NH, P, 1), (128,),
                (cp.asarray(q).reshape(1, -1), cp.asarray(K), cp.asarray(V), cp.asarray(prof),
                 cp.asarray(np.array([T - 1], np.int32)), np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T),
                 np.int32(NH // NKV), np.int32(1), np.int32(EXT), np.int32(T), np.int32(P), part))
            self.mod.get_function("attn_combine_online")((NH, 1), (128,), (cp.asarray(sink), part, np.int32(NH), np.int32(HD),
                                                                           np.int32(1), np.int32(P), oh))
            self._chk(cp.asnumpy(oh), ref, "online kvq=%s" % kvq)

    def test_prefill_window(self):
        cp = self.cp
        B, p0 = 9, 2000
        for kvq, sfx in self._each():
            rng = np.random.RandomState(9)
            K, V, Kd, Vd = self._data(kvq, p0 + B, 9)       # logical rows 0..p0+B-1
            ring_k = np.zeros((T,) + K.shape[1:], K.dtype); ring_v = np.zeros((T,) + V.shape[1:], V.dtype)
            ring_k[:p0], ring_v[:p0] = K[:p0], V[:p0]       # T > p0: slot == logical row
            q = rng.randn(B, NH, HD).astype(np.float16)
            prof = (rng.randn(B, NH, EXT) * 0.7).astype(np.float32)
            sink = rng.randn(B, NH).astype(np.float32)
            out = cp.empty((B, NH, HD), cp.float32)
            self.mod.get_function("attn_prefill" + sfx)((NH, (B + 31) // 32), (256,),
                (cp.asarray(q), cp.asarray(ring_k), cp.asarray(ring_v), cp.asarray(K[p0:]), cp.asarray(V[p0:]),
                 cp.asarray(prof), cp.asarray(sink), out, np.int32(NH), np.int32(NKV), np.int32(T), np.int32(NH // NKV),
                 np.int32(B), np.int32(p0), np.int32(EXT), np.int32(T)))
            got = cp.asnumpy(out)
            for r in range(B):
                ref = ref_row(q[r].astype(np.float64), Kd, Vd, prof[r].astype(np.float64), sink[r].astype(np.float64), p0 + r, T)
                self._chk(got[r], ref, "prefill row %d kvq=%s" % (r, kvq))


if __name__ == "__main__":
    unittest.main()
