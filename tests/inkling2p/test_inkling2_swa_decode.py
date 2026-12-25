"""Fused sliding-window decode attention (kindi/inkling2_swa_decode.py) against the shipped three-kernel chain
(attn_scores_q -> attn_bias_softmax -> attn_out_q): the outputs must be BITWISE equal.

GPU test (INK2_GPU_TESTS=1, P4, no pack needed, small): random k8v4 K/V bytes in a sliding-window ring of capacity 1031
(window 1024 + VERIFY_ROWS - 1), rep=3, relative-bias profile, sink.  Positions cover an empty ring, a part-filled ring,
the exact wrap edges and deep wrapped rings; two bias extents (== window, and shorter than the window).

Mutation check: INK2_SWA_MUTATE=<name> patches the kernel source before it is compiled (the tests must go red):
  mask   ignore the window (reads stale ring slots)   sink  drop the sink term      bias  ignore the relative bias
  order  sum the 256 softmax partials in reverse       fma   fuse scale and bias into one FMA   lastkey  skip the last key
  rep    swap the query-head slot of a shared K row
Run: INK2_GPU_TESTS=1 python3 -m unittest tests.test_inkling2_swa_decode
"""
import os
import unittest

import numpy as np

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
NH, NKV, HD, REP = 24, 8, 128, 3
T, WINDOW = 1031, 1024
MUT = {
    "mask": ("if (ok) e = expf(lgv[i][r] - sh[r][0]);", "e = expf(lgv[i][r] - sh[r][0]);"),
    "sink": ("sh[tid][1] = expf(sk - m);", "sh[tid][1] = 0.f;"),
    "bias": ("__fmul_rn(v[0], scale), (dist < extent ? prof[(long long)h * extent + dist] : 0.f))", "__fmul_rn(v[0], scale), 0.f)"),
    "order": ("for (int i = 0; i < 16; ++i) tot += v[i];", "for (int i = 15; i >= 0; --i) tot += v[i];"),
    "fma": ("__fadd_rn(__fmul_rn(v[0], scale), (dist < extent ? prof[(long long)h * extent + dist] : 0.f))",
            "v[0] * scale + (dist < extent ? prof[(long long)h * extent + dist] : 0.f)"),
    "lastkey": ("for (int t = wp; t < T; t += AOQ_S) {", "for (int t = wp; t < T - 1; t += AOQ_S) {"),
    "rep": ("const int h = kv * SWA_REP + r;\n                lg[", "const int h = kv * SWA_REP + (r + 1) % SWA_REP;\n                lg["),
    "tree": ("v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);", "v[0] += __shfl_xor_sync(0xffffffffu, v[0], 4);"),
}


@unittest.skipUnless(GPU, "set INK2_GPU_TESTS=1 (P4)")
class SwaDecodeKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from kindi.inkling2p import engine as E
        from kindi.inkling2p import swa_decode as S
        cls.cp, cls.E, cls.S = cp, E, S
        mut = os.environ.get("INK2_SWA_MUTATE")
        if mut:
            old, new = MUT[mut]
            assert old in S.SWA_SRC, mut
            S.SWA_SRC = S.SWA_SRC.replace(old, new)
        rng = np.random.RandomState(11)
        cls.Kraw = np.zeros((T, NKV, 136), np.uint8)
        cls.Kraw[..., :128] = rng.randint(-127, 128, (T, NKV, 128)).astype(np.int8).view(np.uint8)
        cls.Kraw[..., 128:] = (rng.rand(T, NKV, 4).astype(np.float16) * np.float16(0.06) + np.float16(0.002)).view(np.uint8).reshape(T, NKV, 8)
        cls.Vraw = np.zeros((T, NKV, 72), np.uint8)
        cls.Vraw[..., :64] = rng.randint(0, 256, (T, NKV, 64)).astype(np.uint8)
        cls.Vraw[..., 64:] = (rng.rand(T, NKV, 4).astype(np.float16) * np.float16(0.1) + np.float16(0.005)).view(np.uint8).reshape(T, NKV, 8)
        cls.q = (rng.randn(NH, HD) * 0.5).astype(np.float16)
        cls.dK, cls.dV, cls.dq = cp.asarray(cls.Kraw), cp.asarray(cls.Vraw), cp.asarray(cls.q.reshape(-1))
        cls.sink = cp.asarray((rng.randn(NH) * 1.5).astype(np.float32))
        cls.profs = {e: cp.asarray((rng.randn(NH, e) * 1.0).astype(np.float32)) for e in (1024, 600)}
        cls.pos_dev = cp.zeros(1, cp.int32)
        cls.mod = cp.RawModule(code=E._NVFP4_SRC)
        cls.old = (cls.mod.get_function("attn_scores_q"), cls.mod.get_function("attn_bias_softmax"), cls.mod.get_function("attn_out_q"))
        cls.new = S.SwaDecode(cp, NH, NKV, HD, REP, WINDOW)

    def run_old(self, pos, extent):
        cp, E = self.cp, self.E
        self.pos_dev[0] = pos
        att, p = cp.empty((NH, T), cp.float32), cp.empty((NH, T), cp.float32)
        oh = cp.zeros((NH, HD), cp.float32)
        self.old[0]((max(1, min(65535, NH * T * 32 // 256)),), (256,),
                    (self.dq, self.dK, att, np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T), np.int32(REP)))
        self.old[1]((NH,), (256,), (att, self.profs[extent], self.pos_dev, self.sink, np.int32(T), np.int32(extent), np.int32(WINDOW), p))
        self.old[2]((NH,), (E.KV_AOQ_THREADS,), (p, self.dV, oh.reshape(-1), np.int32(NH), np.int32(NKV), np.int32(HD), np.int32(T), np.int32(REP)))
        return self.cp.asnumpy(oh)

    def run_new(self, pos, extent):
        cp = self.cp
        self.pos_dev[0] = pos
        out = cp.full((NH, HD), cp.nan, cp.float32)
        self.new(self.dq, self.dK, self.dV, self.profs[extent], self.sink, self.pos_dev, T, out)
        return cp.asnumpy(out)

    def test_bitwise_equal_to_shipped_chain(self):
        for extent in (1024, 600):
            for pos in (0, 1, 7, 500, 1022, 1023, 1024, 1030, 1031, 1032, 2062, 5000, 30001, 81919):
                o, n = self.run_old(pos, extent), self.run_new(pos, extent)
                self.assertTrue(np.isfinite(n).all(), (pos, extent))
                self.assertTrue(np.array_equal(o.view(np.uint32), n.view(np.uint32)),
                                "pos %d extent %d: max abs diff %.3g" % (pos, extent, np.abs(o - n).max()))

    def test_graph_capturable_and_pos_driven(self):
        """one captured launch, replayed at several positions through pos_dev only (what the decode graph does)"""
        cp = self.cp
        out = cp.empty((NH, HD), cp.float32)
        args = (self.dq, self.dK, self.dV, self.profs[1024], self.sink, self.pos_dev, T, out)
        self.pos_dev[0] = 5
        self.new(*args)
        cp.cuda.Device().synchronize()
        st = cp.cuda.Stream(non_blocking=True)
        st.begin_capture()
        with st:
            self.new(*args)
        g = st.end_capture()
        for pos in (3, 300, 1500, 20000):
            self.pos_dev[0] = pos
            cp.cuda.Device().synchronize()
            g.launch(st)
            st.synchronize()
            ref = self.run_old(pos, 1024)
            self.assertTrue(np.array_equal(cp.asnumpy(out).view(np.uint32), ref.view(np.uint32)), pos)


class DefaultFlag(unittest.TestCase):
    def test_default_and_switch(self):
        from kindi.inkling2p import swa_decode as S
        self.assertEqual(S.default_enabled({}), True)
        self.assertEqual(S.default_enabled({"INK2_DECODE_SWA": "1"}), True)
        self.assertEqual(S.default_enabled({"INK2_DECODE_SWA": "0"}), False)

    def test_engine_default_follows_env(self):
        """the engine attribute that selects the kernel path is built from the same switch"""
        import re
        from kindi.inkling2p import engine as E
        src = open(E.__file__).read()
        self.assertIsNotNone(re.search(r"self\.decode_swa = _swa_default\(\)", src))


if __name__ == "__main__":
    unittest.main()
