"""Small-op fusion of the decode step (INK2_DECODE_SMALL): Engine._res_attn with ONE launch for all queries, and Engine._gate_merge3 (the visit's
three message gates in two launches) must be BITWISE equal to the per-query / per-stream launches they replace.  Called through the engine methods on
random inputs (a stand-in engine object carrying only what these methods read).  GPU test (INK2_GPU_TESTS=1, tiny).

Mutation check: INK2_SMALL_MUTATE=<name> patches the kernel source before it is compiled (the tests must go red):
  out    the multi-query res_attn writes every query to the first output row     q    every block reads query 0
  gate   gate_apply3 reads stream 1's input for stream 2                          gh   gate_gh3 writes every stream's gh to the same slot
  epi    the fused attention epilogue uses the fast exp                           v2last res_attn_q0_v2 drops the last row of the weighted sum                    v2tail  res_attn_q0_v2 skips its remainder loop
"""
import os
import types
import unittest

import numpy as np

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
MUT = {
    "out": ("    out += (long long)blockIdx.x * d;\n", "\n"),
    "q": ("    q += (long long)blockIdx.x * d;                 // block b", "    // block b"),
    "gate": ("s == 0 ? wf0 : s == 1 ? wf1 : wf2", "s == 0 ? wf0 : wf1"),
    "gh": ("eps, gh16 + 64 * s, d);", "eps, gh16, d);"),
    "epi": ("const float e = expf(-g[i]);", "const float e = __expf(-g[i]);"),
    "v2last": ("            if (r < n) acc += p[r] * (v[r] * scale[r]);", "            if (r < n - 1) acc += p[r] * (v[r] * scale[r]);"),
    "v2tail": ("        for (; c < d; c += 32)\n            acc += __half2float(__float2half(rr[c] * sr))", "        for (; c < 0; c += 32)\n            acc += __half2float(__float2half(rr[c] * sr))"),
}
D = 2304


def fake(cp, E, small, v2=False, d=D):
    e = types.SimpleNamespace(xp=cp, _kres=None, _kgm=None, _kgm3=None, _kgh_buf=None, _kgh3_buf=None, eps=1e-6, decode_small=small, decode_resv2=v2, _kres2=None,
                              s=types.SimpleNamespace(n_embd=d), LOOP={0: {}}, LOOP16={0: {}})
    rng = np.random.RandomState(5)
    for st in ("k", "v", "attn"):
        e.LOOP16[0][st + "_down"] = cp.asarray((rng.randn(64, 2 * D) * 0.05).astype(np.float16))
        e.LOOP16[0][st + "_forget"] = cp.asarray((rng.randn(D, 64) * 0.3).astype(np.float16))
        e.LOOP16[0][st + "_gain"] = cp.asarray((rng.randn(D, 64) * 0.3).astype(np.float16))
    e._res_attn = types.MethodType(E.Engine._res_attn, e)
    e._gate_merge = types.MethodType(E.Engine._gate_merge, e)
    e._gate_merge3 = types.MethodType(E.Engine._gate_merge3, e)
    return e


class Default(unittest.TestCase):
    def test_default_on_and_off_switch(self):
        from kindi.inkling2p import engine as E
        self.assertTrue(E.decode_small_default({}))
        self.assertTrue(E.decode_small_default({"INK2_DECODE_SMALL": "1"}))
        self.assertFalse(E.decode_small_default({"INK2_DECODE_SMALL": "0"}))
        for name in ("INK2_DECODE_RESV2", "INK2_DECODE_EPI"):
            self.assertTrue(E.decode_flag_on(name, {}))
            self.assertTrue(E.decode_flag_on(name, {name: "1"}))
            self.assertFalse(E.decode_flag_on(name, {name: "0"}))


@unittest.skipUnless(GPU, "set INK2_GPU_TESTS=1 (P4)")
class SmallFusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from kindi.inkling2p import engine as E
        cls.cp, cls.E = cp, E
        mut = os.environ.get("INK2_SMALL_MUTATE")
        if mut:
            old, new = MUT[mut]
            assert old in E._NVFP4_SRC, mut
            E._NVFP4_SRC = E._NVFP4_SRC.replace(old, new)
        cls.on, cls.off, cls.v2 = fake(cp, E, True), fake(cp, E, False), fake(cp, E, True, True)
        cls.off_r, cls.v2_r = fake(cp, E, True, False, 2272), fake(cp, E, True, True, 2272)      # 2272 = 71 x 32: exercises the remainder loop

    def bits(self, a):
        return np.ascontiguousarray(self.cp.asnumpy(a)).view(np.uint32)

    def test_res_attn_all_queries_in_one_launch_is_bitwise(self):
        cp = self.cp
        rng = np.random.RandomState(1)
        for nrows in (2, 3, 5, 9):
            rows = [cp.asarray((rng.randn(D) * (1 + i)).astype(np.float32)) for i in range(nrows)]
            for nq in (1, 3, 4):
                q = cp.asarray((rng.randn(nq, D) * 0.4).astype(np.float32))
                a = self.off._res_attn(rows[:-1], rows[-1], q)
                b = self.on._res_attn(rows[:-1], rows[-1], q)
                self.assertEqual(a.shape, b.shape)
                self.assertTrue(np.isfinite(self.cp.asnumpy(b)).all())
                self.assertTrue(np.array_equal(self.bits(a), self.bits(b)), "rows %d queries %d" % (nrows, nq))
                if nq > 1:
                    self.assertFalse(np.array_equal(self.bits(b[0]), self.bits(b[1])))      # distinct queries give distinct rows

    def test_res_attn_batched_loads_kernel_is_bitwise(self):
        """res_attn_q0_v2 (loads batched ahead of the in-order sums) against the shipped kernel; row counts around the 8-element batches"""
        cp = self.cp
        rng = np.random.RandomState(9)
        for nrows in (2, 3, 4, 7, 8, 9):
            for d, ref, new in ((D, self.off, self.v2), (2272, self.off_r, self.v2_r)):
                rows = [cp.asarray((rng.randn(d) * (0.5 + i)).astype(np.float32)) for i in range(nrows)]
                for nq in (1, 3, 4):
                    q = cp.asarray((rng.randn(nq, d) * 0.4).astype(np.float32))
                    a = ref._res_attn(rows[:-1], rows[-1], q)
                    b = new._res_attn(rows[:-1], rows[-1], q)
                    self.assertTrue(np.isfinite(self.cp.asnumpy(b)).all())
                    self.assertTrue(np.array_equal(self.bits(a), self.bits(b)), "d %d rows %d queries %d" % (d, nrows, nq))

    def test_attention_epilogue_matches_the_cupy_chain(self):
        """attn_epilogue (gate sigmoid * attention output, fp16 cast) against the shipped 7-launch cupy chain, bitwise"""
        cp = self.cp
        rng = np.random.RandomState(4)
        n = 24 * 128 * 64                      # enough elements that a 1-ulp fp32 difference shows in the fp16 result
        oh = cp.asarray((rng.randn(n) * 3).astype(np.float32))
        g = cp.asarray((rng.randn(n) * 6).astype(np.float32))
        g[:5] = cp.asarray(np.array([0, -60, 60, -1e-6, 88.5], np.float32))
        o = oh.astype(cp.float32)
        gate = 1.0 / (1.0 + cp.exp(-g))
        ref = (o * gate).astype(cp.float16)
        k = cp.RawModule(code=self.E._NVFP4_SRC).get_function("attn_epilogue")
        out = cp.empty(n, cp.float16)
        k(((n + 255) // 256,), (256,), (oh, g, out, np.int32(n)))
        self.assertTrue(np.array_equal(cp.asnumpy(out).view(np.uint16), cp.asnumpy(ref).view(np.uint16)))
        self.assertTrue(np.isfinite(cp.asnumpy(out)).all())

    def test_three_message_gates_in_two_launches_are_bitwise(self):
        cp = self.cp
        rng = np.random.RandomState(2)
        ins = [cp.asarray(rng.randn(D).astype(np.float32)) for _ in range(3)]
        msgs = [cp.asarray((rng.randn(D) * 2).astype(np.float32)) for _ in range(3)]
        streams = ("k", "v", "attn")
        ref = [self.off._gate_merge(h, m, 0, st) for h, m, st in zip(ins, msgs, streams)]
        got = self.on._gate_merge3(ins, msgs, 0, streams)
        for st, r, g in zip(streams, ref, got):
            self.assertTrue(np.isfinite(self.cp.asnumpy(g)).all())
            self.assertTrue(np.array_equal(self.bits(r), self.bits(g)), st)
        self.assertFalse(np.array_equal(self.bits(got[0]), self.bits(got[1])))


if __name__ == "__main__":
    unittest.main()
