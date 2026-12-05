"""INK2_REQ4_DENSE / INK2_REQ4_HEAD: dense Q8 weights and the output head requantized to NVFP4 planes.

GPU-gated (INK2_GPU_TESTS=1, P4, ctx 256); ONE class per process. Through Engine._q8_gemv (the
public dense/head GEMV entry): the result equals an FP64 matmul of the FP64-reference quantization
(inkling2_req4.quantize_ref) of the GGUF's own Q8 values, for the fp32 kernel (k = 1, 3) within fp32
rounding and for the dp4a kernel (k = 1) within the int8 activation bound; both ends of the head.
"""
import os
import unittest

import numpy as np

os.environ["INK2_REQ4_DENSE"] = "1"
os.environ["INK2_REQ4_HEAD"] = "1"
PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class Req4Dense(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 256}, log=lambda *a, **kw: None)
        cls.eng = cls.K.nanbeige.eng

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.K = cls.eng = None
        gc.collect()

    def _ref_rows(self, name, rows, in_n):
        """FP64 reference: dequantized requantization of the given row indices of a GGUF Q8 tensor"""
        from kindi.inkling2p import req4 as r
        from kindi.inkling2p.loader import dequant_nvfp4
        raw = self.eng.L.raw(name)[0]
        q = np.frombuffer(raw, np.uint8).reshape(-1, in_n // 32, 34)
        out = []
        for i in rows:
            b = q[i]
            d = b[:, :2].copy().view(np.float16).astype(np.float64)
            v = (b[:, 2:].view(np.int8).astype(np.float64) * d).reshape(-1)
            out.append(dequant_nvfp4(r.quantize_ref(v).tobytes(), in_n).astype(np.float64))
        return np.stack(out)

    def _check(self, w, name, out_n, in_n, rows, k, dp):
        import cupy as cp
        eng = self.eng
        self.assertIn(id(w), eng._w4d, "%s must be an NVFP4 dense weight" % name)
        self.assertEqual(w.size, out_n * (in_n // 64) * 36)
        rng = np.random.default_rng(3)
        x = (rng.standard_normal((k, in_n)) * 0.7).astype(np.float16)
        eng.dp4a = dp
        y = cp.empty((k, out_n), cp.float32)
        eng._q8_gemv(w, cp.asarray(x), y, out_n, in_n, k)
        y = cp.asnumpy(y).astype(np.float64)
        ref = self._ref_rows(name, rows, in_n)
        want = x.astype(np.float64) @ ref.T
        got = y[:, rows]
        bound = (np.abs(x.astype(np.float64)) @ np.abs(ref).T) * (2e-3 if dp else 2e-5)
        self.assertTrue((np.abs(got - want) <= bound + 1e-9).all(),
                        "%s k=%d dp=%s max rel %.3g" % (name, k, dp, (np.abs(got - want) / (bound + 1e-30)).max()))
        self.assertTrue((np.abs(want) > 0).all())

    def test_head_both_ends_fp32_and_dp4a(self):
        eng = self.eng
        rows = list(range(0, 6)) + list(range(201024 - 6, 201024))
        for k, dp in ((1, False), (3, False), (1, True)):
            self._check(eng.out_w_q8, "output.weight", 201024, 2304, rows, k, dp)

    def test_dense_attention_weights_fp32_and_dp4a(self):
        eng = self.eng
        done = 0
        for ib in (0, 5):
            for t in ("attn_q", "attn_output"):
                w = eng.W[ib].get(t)
                if w is None or id(w) not in eng._w4d:
                    continue
                out_n, in_n = eng._w4d[id(w)]
                rows = [0, 1, 2, out_n - 2, out_n - 1]
                for k, dp in ((1, False), (3, False), (1, True)):
                    self._check(w, "blk.%d.%s.weight" % (ib, t), out_n, in_n, rows, k, dp)
                done += 1
        self.assertGreater(done, 0, "no dense weight was requantized")


if __name__ == "__main__":
    unittest.main()
