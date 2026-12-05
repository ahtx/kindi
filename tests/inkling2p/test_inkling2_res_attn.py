"""Phase 8 red-green: fused block-attention-residual kernel (AC8.1 hotspot 4).

_res_attn (Inkling2BlockAttentionResidual, query 0) was a composition of ~22
CuPy launches per call, 96 calls per decode step. res_attn_q0 does it in one.
Contract, checked against an independent NumPy composition:
  out = sum_r p_r * rms(row_r), with rms(x) = x / sqrt(mean(x^2) + eps),
  p = softmax_r(st16_r . q16 / sqrt(d)), st16 = fp16(rms(row)), q16 = fp16(q)
  * every stack depth the model uses (1..9 rows);
  * run-to-run determinism (the server's greedy determinism test depends on it).
"""

import os
import unittest

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
D = 2304


def reference(rows, q, eps):
    import numpy as np
    stack = np.stack(rows).astype(np.float32)                       # (n, d)
    scale = (np.mean(stack.astype(np.float64) ** 2, -1, keepdims=True) + eps) ** -0.5
    st = (stack * scale.astype(np.float32)).astype(np.float32)
    st16 = st.astype(np.float16)
    q0 = q[0] if q.ndim == 2 else q
    score = st16.astype(np.float64) @ q0.astype(np.float16).astype(np.float64)
    p = np.exp((score - score.max()) * (D ** -0.5))
    p = p / p.sum()
    return (p[:, None] * st.astype(np.float64)).sum(0)


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class ResAttnQ0(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.engine import _NVFP4_SRC
        self.np, self.cp = np, cp
        self.krn = cp.RawModule(code=_NVFP4_SRC).get_function("res_attn_q0")
        self.rng = np.random.default_rng(5)

    def run_kernel(self, rows, q, eps):
        cp, np = self.cp, self.np
        n = len(rows)
        ptrs = [cp.asarray(r) for r in rows]
        out = cp.full(D, np.nan, cp.float32)
        args = tuple(p.data.ptr for p in ptrs) + (0,) * (9 - n)
        self.krn((1,), (256,), args + (cp.int32(n), cp.asarray(q, cp.float32), cp.float32(eps), out, cp.int32(D)))
        cp.cuda.Device().synchronize()
        return out

    def check(self, n, qrows=1, scale=1.0):
        np, cp = self.np, self.cp
        rows = [(self.rng.standard_normal(D) * scale).astype(np.float32) for _ in range(n)]
        q = (self.rng.standard_normal((qrows, D)) * 0.02).astype(np.float32)
        out = cp.asnumpy(self.run_kernel(rows, q, 1e-6)).astype(np.float64)
        ref = reference(rows, q, 1e-6)
        self.assertFalse(np.isnan(out).any(), "kernel left outputs unwritten")
        err = np.abs(out - ref).max() / np.abs(ref).max()
        self.assertLess(err, 2e-5, "max rel error %.3e at n=%d" % (err, n))

    def test_every_stack_depth(self):
        for n in range(1, 10):                     # the last block's FFN residual has 9 rows
            self.check(n)

    def test_three_row_query_uses_query_zero(self):
        self.check(5, qrows=3)

    def test_large_and_small_magnitude_rows(self):
        self.check(4, scale=40.0)
        self.check(4, scale=0.01)

    def test_deterministic_across_runs(self):
        cp = self.cp
        rows = [cp.asarray((self.rng.standard_normal(D)).astype(cp.float32)) for _ in range(7)]
        q = cp.asarray((self.rng.standard_normal(D) * 0.02).astype(cp.float32))
        outs = []
        for _ in range(4):
            args = tuple(r.data.ptr for r in rows) + (0,) * (9 - len(rows))
            out = cp.empty(D, cp.float32)
            self.krn((1,), (256,), args + (cp.int32(7), q, cp.float32(1e-6), out, cp.int32(D)))
            outs.append(cp.asnumpy(out).tobytes())
        self.assertEqual(len(set(outs)), 1, "identical inputs must give identical outputs")


if __name__ == "__main__":
    unittest.main()
