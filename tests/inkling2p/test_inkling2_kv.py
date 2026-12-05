"""KV tier/ring regressions for the P4 decode path (GPU-gated).

Covers pinned-UVA raw stores/reset and physical-ring attention equivalence to a
full logical cache before and after wraparound.
"""
import ctypes
import os
import unittest

import numpy as np

from kindi.inkling2p.engine import Engine, _NVFP4_SRC

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


def _host_view(array):
    """Read a pinned-UVA CuPy array without asking CUDA to copy a host pointer."""
    ptr = ctypes.cast(array.data.ptr, ctypes.POINTER(ctypes.c_uint8))
    n = int(np.prod(array.shape)) * array.dtype.itemsize
    raw = ctypes.string_at(ptr, n)
    return np.frombuffer(raw, dtype=array.dtype).reshape(array.shape).copy()


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class PinnedKvStoreTests(unittest.TestCase):
    def test_raw_store_wraps_and_reset_zeroes_pinned_memory(self):
        import cupy as cp
        mod = cp.RawModule(code=_NVFP4_SRC)
        keep = []
        k = Engine._pinned_array(cp, (8, 2, 4), cp.float16, keep)
        v = Engine._pinned_array(cp, (8, 2, 4), cp.float16, keep)
        e = object.__new__(Engine)
        e.xp = cp
        e.nkv, e.hd = 2, 4
        e.kv_caps = [8]
        e.k, e.v = [k], [v]
        e._kstore = mod.get_function("store_rows_dev")
        e._kstoreT = None
        e._kzero = None

        for pos in range(12):
            e.pos = pos
            kc = cp.full((2, 4), pos + 1, cp.float32)
            vc = cp.full((2, 4), -(pos + 1), cp.float32)
            e._store_eager_kv(0, kc, vc)
        cp.cuda.Device().synchronize()

        got_k, got_v = _host_view(k), _host_view(v)
        for slot in range(8):
            logical = 11 - ((11 - slot) % 8)
            self.assertTrue(np.all(got_k[slot] == logical + 1))
            self.assertTrue(np.all(got_v[slot] == -(logical + 1)))

        e._zero_kv()
        cp.cuda.Device().synchronize()
        self.assertFalse(np.any(_host_view(k)))
        self.assertFalse(np.any(_host_view(v)))

    def test_snapshot_restore_pinned_state(self):
        import cupy as cp
        keep = []
        e = object.__new__(Engine)
        e.xp = cp
        e.nkv, e.hd = 2, 4
        e.kv_caps = [8]
        e.k = [Engine._pinned_array(cp, (8, 2, 4), cp.float16, keep)]
        e.v = [Engine._pinned_array(cp, (8, 2, 4), cp.float16, keep)]
        e.kconv = [cp.ones((3, 8), cp.float16)]
        e.vconv = [cp.ones((3, 8), cp.float16)]
        e.pconv = [cp.ones((3, 8), cp.float16)]
        e.mconv = [cp.ones((3, 8), cp.float16)]
        e.logits_buf = cp.arange(16, dtype=cp.float32)
        e.gpos = 11
        e.pos_dev = cp.array([11], cp.int32)
        e._kzero = None
        st = e.snapshot()
        e._zero_kv()
        e.kconv[0].fill(9); e.vconv[0].fill(9)
        e.pconv[0].fill(9); e.mconv[0].fill(9)
        e.logits_buf.fill(9)
        e.restore(st)
        cp.cuda.Device().synchronize()
        self.assertEqual(int(e.pos_dev[0]), 11)
        self.assertFalse(np.any(_host_view(e.k[0])))
        self.assertFalse(np.any(_host_view(e.v[0])))
        self.assertTrue(np.all(cp.asnumpy(e.logits_buf) == np.arange(16)))



@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class RingAttentionTests(unittest.TestCase):
    def test_ring_attention_matches_full_logical_cache(self):
        import cupy as cp
        mod = cp.RawModule(code=_NVFP4_SRC)
        scores = mod.get_function("attn_scores")
        softmax = mod.get_function("attn_bias_softmax")
        out = mod.get_function("attn_out")
        rng = np.random.default_rng(29)
        nh, nkv, hd, rep, T = 4, 2, 8, 2, 16
        q = (rng.standard_normal((nh, hd)) * 0.5).astype(np.float16)
        k_all = (rng.standard_normal((40, nkv, hd)) * 0.5).astype(np.float16)
        v_all = (rng.standard_normal((40, nkv, hd)) * 0.5).astype(np.float16)
        prof = (rng.standard_normal((nh, T)) * 0.2).astype(np.float32)
        sink = (rng.standard_normal(nh) * 0.1).astype(np.float32)

        for pos in (7, 15, 16, 31, 39):
            k = cp.zeros((T, nkv, hd), cp.float16)
            vt = cp.zeros((T, nkv, hd), cp.float16)
            pos_dev = cp.array([pos], cp.int32)
            store_k = mod.get_function("store_rows_dev")
            store_v = mod.get_function("store_rows_t")
            for logical in range(pos + 1):
                pos_dev[0] = logical
                store_k((1,), (256,), (k, cp.asarray(k_all[logical].astype(np.float32)),
                                      pos_dev, cp.int32(nkv * hd), cp.int32(T)))
                store_v((1,), (256,), (vt, cp.asarray(v_all[logical].astype(np.float32)),
                                      pos_dev, cp.int32(nkv), cp.int32(hd), cp.int32(T)))
            pos_dev[0] = pos
            att = cp.empty((nh, T), cp.float32)
            p = cp.empty((nh, T), cp.float32)
            oh = cp.empty((nh, hd), cp.float32)
            scores((1,), (256,), (cp.asarray(q), k, att, cp.int32(nh), cp.int32(nkv),
                                  cp.int32(hd), cp.int32(T), cp.int32(rep)))
            softmax((nh,), (256,), (att, cp.asarray(prof), pos_dev, cp.asarray(sink),
                                    cp.int32(T), cp.int32(T), cp.int32(T), p))
            out((1,), (256,), (p, vt, oh, cp.int32(nh), cp.int32(nkv),
                               cp.int32(hd), cp.int32(T), cp.int32(rep)))
            cp.cuda.Device().synchronize()

            lo = max(0, pos - T + 1)
            logical = np.arange(lo, pos + 1)
            dist = pos - logical
            kx = np.repeat(k_all[logical], rep, axis=1).astype(np.float32)
            vx = np.repeat(v_all[logical], rep, axis=1).astype(np.float32)
            a = np.einsum("hd,thd->ht", q.astype(np.float32), kx) * hd ** -0.5
            a += prof[:, dist]
            comb = np.concatenate([a, sink[:, None]], axis=1)
            e = np.exp(comb - comb.max(1, keepdims=True))
            ref_p = e[:, :-1] / e.sum(1, keepdims=True)
            ref_p_phys = np.zeros((nh, T), np.float64)
            ref_p_phys[:, logical % T] = ref_p
            ref_o = np.einsum("ht,thd->hd", ref_p, vx)
            self.assertTrue(np.allclose(cp.asnumpy(p), ref_p_phys, atol=2e-6, rtol=2e-5),
                            "ring probabilities differ at pos=%d" % pos)
            self.assertTrue(np.allclose(cp.asnumpy(oh), ref_o, atol=2e-5, rtol=2e-4),
                            "ring output differs at pos=%d" % pos)


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class OnlineAttentionTests(unittest.TestCase):
    def test_split_online_matches_reference_before_and_after_ring_wrap(self):
        import cupy as cp
        mod = cp.RawModule(code=_NVFP4_SRC)
        split = mod.get_function("attn_split_online")
        combine = mod.get_function("attn_combine_online")
        rng = np.random.default_rng(31)
        nh, nkv, hd, rep, T, window = 4, 2, 16, 2, 40, 32
        k_all = (rng.standard_normal((96, nkv, hd)) * 0.4).astype(np.float16)
        v_all = (rng.standard_normal((96, nkv, hd)) * 0.4).astype(np.float16)
        prof = (rng.standard_normal((nh, window)) * 0.2).astype(np.float32)
        sink = (rng.standard_normal(nh) * 0.1).astype(np.float32)
        for k in (1, 3, 8):
            q = (rng.standard_normal((k, nh, hd)) * 0.5).astype(np.float16)
            for pos in (7, 31, 32, 47, 79):
                end = pos + k
                khost = np.zeros((T, nkv, hd), np.float16)
                vhost = np.zeros((T, nkv, hd), np.float16)
                khost[np.arange(end) % T] = k_all[:end]
                vhost[np.arange(end) % T] = v_all[:end]
                kbuf = cp.asarray(khost)
                vbuf = cp.asarray(vhost)
                pos_dev = cp.array([pos], cp.int32)
                for P in (1, 3, 8):
                    part = cp.empty((k, nh, P, hd + 2), cp.float32)
                    oh = cp.empty((k, nh, hd), cp.float32)
                    split((nh, P, k), (128,),
                        (cp.asarray(q), kbuf, vbuf, cp.asarray(prof), pos_dev,
                         cp.int32(nh), cp.int32(nkv), cp.int32(hd), cp.int32(T),
                         cp.int32(rep), cp.int32(k), cp.int32(window), cp.int32(window), cp.int32(P), part))
                    combine((nh, k), (128,),
                        (cp.asarray(sink), part, cp.int32(nh), cp.int32(hd),
                         cp.int32(k), cp.int32(P), oh))
                    cp.cuda.Device().synchronize()
                    for qi in range(k):
                        qpos = pos + qi
                        lo = max(0, qpos - window + 1)
                        logical = np.arange(lo, qpos + 1)
                        dist = qpos - logical
                        kx = np.repeat(k_all[logical], rep, axis=1).astype(np.float32)
                        vx = np.repeat(v_all[logical], rep, axis=1).astype(np.float32)
                        a = np.einsum("hd,thd->ht", q[qi].astype(np.float32), kx) * hd ** -0.5
                        a += prof[:, dist]
                        comb = np.concatenate([a, sink[:, None]], axis=1)
                        e = np.exp(comb - comb.max(1, keepdims=True))
                        ref = np.einsum("ht,thd->hd", e[:, :-1] / e.sum(1, keepdims=True), vx)
                        self.assertTrue(np.allclose(cp.asnumpy(oh[qi]), ref, atol=3e-5, rtol=3e-4),
                                        "online attention differs k=%d pos=%d qi=%d P=%d" %
                                        (k, pos, qi, P))


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class BatchKernelTests(unittest.TestCase):
    def test_dwconv_batch_matches_independent_single_calls(self):
        import cupy as cp
        mod = cp.RawModule(code=_NVFP4_SRC)
        batch = mod.get_function("dwconv_batch")
        single = mod.get_function("dwconv_fused")
        rng = np.random.default_rng(37)
        B, C = 2, 1024
        state = rng.standard_normal((B, 3, C)).astype(np.float16)
        x = rng.standard_normal((B, C)).astype(np.float32)
        w = rng.standard_normal((C, 4)).astype(np.float32)
        sb, xb, wb = cp.asarray(state), cp.asarray(x), cp.asarray(w)
        out = cp.empty((B, C), cp.float32)
        batch(((C + 255) // 256, B), (256,),
              (sb, wb, xb, out, cp.int32(C), cp.int32(0), cp.int32(B)))
        refs, states = [], []
        for i in range(B):
            ss = cp.asarray(state[i].copy())
            oo = cp.empty(C, cp.float32)
            single(((C + 255) // 256,), (256,),
                   (ss, wb, cp.asarray(x[i]), oo, cp.int32(C), cp.int32(0)))
            refs.append(cp.asnumpy(oo)); states.append(cp.asnumpy(ss))
        cp.cuda.Device().synchronize()
        self.assertTrue(np.array_equal(cp.asnumpy(out), np.stack(refs)))
        self.assertTrue(np.array_equal(cp.asnumpy(sb), np.stack(states)))


if __name__ == "__main__":
    unittest.main()
