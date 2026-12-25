"""Split-KV decode attention kernel (kindi/inkling2_splitkv.py) against the shipped decode kernel and an FP64 reference.

GPU test (INK2_GPU_TESTS=1, P4, no pack needed, ~300 MB): random k8v4 K/V bytes in a full-attention layer cache of capacity 81920,
decode position pos_dev, rep=3 query heads per KV head, relative-bias profile, sink.  Lengths cover 1 key, chunk-boundary and
non-multiples of the chunk size, and the full 81920-key cache.  The old kernel and the new one differ only in FP32 summation order.

Mutation check: INK2_SPLITKV_MUTATE=<name> patches the kernel source before it is compiled (the tests must go red):
  lastkey   drop the last key of every chunk     sink   drop the sink term     bias   ignore the relative bias
  mask      do not stop at pos (read stale keys past the position) split  combine reads one chunk too few
  kvf_alias the kv-head-major grid order maps two blocks to one head
Run: INK2_GPU_TESTS=1 python3 -m unittest tests.test_inkling2_splitkv
"""
import os
import unittest

import numpy as np

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
NH, NKV, HD, REP = 24, 8, 128, 3
CAP, EXTENT = 81920, 4096
MUT = {
    "lastkey": ("const int t1 = min(min(t0 + ch, pos + 1), T);", "const int t1 = min(min(t0 + ch, pos + 1), T) - 1;"),
    "sink": ("den = rl[0] + rl[1] + rl[2] + rl[3] + expf(sink[h] - M);", "den = rl[0] + rl[1] + rl[2] + rl[3];"),
    "bias": ("(dist < extent ? prof[(long long)h * extent + dist] : 0.f)", "0.f"),
    "mask": ("const int t1 = min(min(t0 + ch, pos + 1), T);", "const int t1 = min(t0 + ch, T);"),
    "kvf_alias": ("kv = SK_KVF ? blockIdx.x : blockIdx.y;", "kv = SK_KVF ? (blockIdx.x & 6) : blockIdx.y;"),
    "split": ("const int nact = min(S, pos_dev[0] / ch + 1);", "const int nact = max(1, min(S, pos_dev[0] / ch));"),
}


def dec_k(raw):
    q = raw[..., :128].view(np.int8).astype(np.float64).reshape(raw.shape[:-1] + (4, 32))
    d = np.ascontiguousarray(raw[..., 128:]).view(np.float16).astype(np.float64)
    return (q * d[..., None]).reshape(raw.shape[:-1] + (128,))


def dec_v(raw):
    b = raw[..., :64]
    q = np.stack([b & 15, b >> 4], -1).reshape(raw.shape[:-1] + (4, 32)).astype(np.float64) - 8
    d = np.ascontiguousarray(raw[..., 64:]).view(np.float16).astype(np.float64)
    return (q * d[..., None]).reshape(raw.shape[:-1] + (128,))


def ref64(q, Kraw, Vraw, prof, sink, pos):
    """FP64: q (nh,hd) f16 values, K/V raw rows for keys 0..pos -> (nh, hd)"""
    K, V = dec_k(Kraw[:pos + 1]), dec_v(Vraw[:pos + 1])            # (n, nkv, hd)
    dist = pos - np.arange(pos + 1)
    out = np.zeros((NH, HD))
    for h in range(NH):
        kv = h // REP
        a = K[:, kv] @ q[h].astype(np.float64) / np.sqrt(128.0)
        a = a + np.where(dist < EXTENT, prof[h][np.minimum(dist, EXTENT - 1)], 0.0)
        m = max(a.max(), float(sink[h]))
        e = np.exp(a - m)
        out[h] = (e[:, None] * V[:, kv]).sum(0) / (e.sum() + np.exp(float(sink[h]) - m))
    return out


@unittest.skipUnless(GPU, "set INK2_GPU_TESTS=1 (P4)")
class SplitKvKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from kindi.inkling2p import engine as E
        from kindi.inkling2p import splitkv as S
        cls.cp, cls.E, cls.S = cp, E, S
        mut = os.environ.get("INK2_SPLITKV_MUTATE")
        if mut:
            old, new = MUT[mut]
            assert old in S.SPLITKV_SRC, mut
            S.SPLITKV_SRC = S.SPLITKV_SRC.replace(old, new)
        rng = np.random.RandomState(7)
        cls.Kraw = np.zeros((CAP, NKV, 136), np.uint8)
        cls.Kraw[..., :128] = rng.randint(-127, 128, (CAP, NKV, 128)).astype(np.int8).view(np.uint8)
        cls.Kraw[..., 128:] = (rng.rand(CAP, NKV, 4).astype(np.float16) * np.float16(0.06) + np.float16(0.002)).view(np.uint8).reshape(CAP, NKV, 8)
        cls.Vraw = np.zeros((CAP, NKV, 72), np.uint8)
        cls.Vraw[..., :64] = rng.randint(0, 256, (CAP, NKV, 64)).astype(np.uint8)
        cls.Vraw[..., 64:] = (rng.rand(CAP, NKV, 4).astype(np.float16) * np.float16(0.1) + np.float16(0.005)).view(np.uint8).reshape(CAP, NKV, 8)
        cls.q = (rng.randn(NH, HD) * 0.5).astype(np.float16)
        cls.prof = (rng.randn(NH, EXTENT) * 1.0).astype(np.float32)
        cls.sink = (rng.randn(NH) * 1.5).astype(np.float32)
        cls.dK, cls.dV = cp.asarray(cls.Kraw), cp.asarray(cls.Vraw)
        cls.dq, cls.dprof, cls.dsink = cp.asarray(cls.q.reshape(-1)), cp.asarray(cls.prof), cp.asarray(cls.sink)
        cls.pos_dev = cp.zeros(1, cp.int32)
        cls.mod = cp.RawModule(code=E._NVFP4_SRC)
        cls.old = (cls.mod.get_function("attn_split_online_q"), cls.mod.get_function("attn_combine_online"))
        cls.new = S.SplitKV(cp, NH, NKV, HD, REP, CAP, EXTENT)

    def run_old(self, pos):
        cp = self.cp
        self.pos_dev[0] = pos
        P = min(64, max(1, (CAP + 8191) // 8192))
        part = cp.empty((1, NH, P, HD + 2), cp.float32)
        oh = cp.empty((1, NH, HD), cp.float32)
        self.old[0]((NH, P, 1), (128,), (self.dq, self.dK, self.dV, self.dprof, self.pos_dev, np.int32(NH), np.int32(NKV), np.int32(HD),
                    np.int32(CAP), np.int32(REP), np.int32(1), np.int32(EXTENT), np.int32(CAP), np.int32(P), part))
        self.old[1]((NH, 1), (128,), (self.dsink, part, np.int32(NH), np.int32(HD), np.int32(1), np.int32(P), oh))
        return cp.asnumpy(oh).reshape(NH, HD)

    def run_new(self, pos):
        cp = self.cp
        self.pos_dev[0] = pos
        out = cp.empty((NH, HD), cp.float32)
        self.new(self.dq, self.dK, self.dV, self.dprof, self.dsink, self.pos_dev, out)
        return cp.asnumpy(out)

    def test_matches_shipped_kernel_and_fp64(self):
        # keys = pos + 1: 1 key, chunk edges (256), non-multiples, prime-ish, 8192-split edges, full capacity
        for pos in (0, 1, 7, 8, 255, 256, 257, 1000, 4095, 4096, 8191, 8192, 30001, 65535, 81918, CAP - 1):
            o, n = self.run_old(pos), self.run_new(pos)
            scale = max(np.abs(o).max(), 1e-6)
            err = np.abs(o - n).max()
            self.assertLess(err / scale, 2e-4, "pos %d: max abs diff %.3g (scale %.3g)" % (pos, err, scale))
            self.assertTrue(np.isfinite(n).all(), pos)
            if pos in (0, 255, 256, 4097, 30001, CAP - 1):
                r = ref64(self.q, self.Kraw, self.Vraw, self.prof, self.sink, pos)
                e64 = np.abs(r - n).max() / max(np.abs(r).max(), 1e-6)
                self.assertLess(e64, 2e-4, "pos %d vs fp64: %.3g" % (pos, e64))

    def test_grid_order_is_bitwise_equal(self):
        """INK2_DECODE_SKVF only reorders the launch (kv-head-major blocks): the output must be BITWISE the chunk-major kernel's,
        and a baseline-vs-baseline control must agree too (so a mismatch is the flag, not nondeterminism)"""
        cp = self.cp
        a = self.S.SplitKV(cp, NH, NKV, HD, REP, CAP, EXTENT, kvf=False)
        b = self.S.SplitKV(cp, NH, NKV, HD, REP, CAP, EXTENT, kvf=True)
        self.assertTrue(b.kvf and not a.kvf)
        for pos in (0, 255, 256, 1000, 8192, 30001, CAP - 1):
            self.pos_dev[0] = pos
            o1, o2, o3 = (cp.empty((NH, HD), cp.float32) for _ in range(3))
            a(self.dq, self.dK, self.dV, self.dprof, self.dsink, self.pos_dev, o1)
            a(self.dq, self.dK, self.dV, self.dprof, self.dsink, self.pos_dev, o3)
            b(self.dq, self.dK, self.dV, self.dprof, self.dsink, self.pos_dev, o2)
            self.assertTrue(bool((o1 == o3).all()), "control pos %d" % pos)
            self.assertTrue(bool((o1 == o2).all()), "pos %d: kvf output differs from chunk-major" % pos)

    def test_graph_capturable_and_pos_driven(self):
        """one captured launch, replayed at several positions through pos_dev only (what the decode graph does)"""
        cp = self.cp
        out = cp.empty((NH, HD), cp.float32)
        self.pos_dev[0] = 5
        self.new(self.dq, self.dK, self.dV, self.dprof, self.dsink, self.pos_dev, out)          # warm
        cp.cuda.Device().synchronize()
        st = cp.cuda.Stream(non_blocking=True)
        st.begin_capture()
        with st:
            self.new(self.dq, self.dK, self.dV, self.dprof, self.dsink, self.pos_dev, out)
        g = st.end_capture()
        for pos in (3, 300, 20000):
            self.pos_dev[0] = pos
            cp.cuda.Device().synchronize()
            g.launch(st)
            st.synchronize()
            ref = self.run_old(pos)
            self.assertLess(np.abs(cp.asnumpy(out) - ref).max() / np.abs(ref).max(), 2e-4, pos)


if __name__ == "__main__":
    unittest.main()
