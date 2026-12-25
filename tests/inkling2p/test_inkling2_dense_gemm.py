"""INK2_PREFILL_DENSE_GEMM: Q8_0 / fp16 dense attention projections of prefill windows with >= INK2_DENSE_GEMM_MIN rows run as a
transient fp32 dequant + sgemm. Default ON since 2026-12-01 (INK2_PREFILL_DENSE_GEMM=0 turns it off); the sgemm runs in fixed zero-padded 128-row calls so a row is bitwise window-independent. The default is checked on the public module
settings in a fresh interpreter (CPU); the GPU test checks the kernel's rows against an fp64 reference built from the Q8_0 bytes."""
import os
import subprocess
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


def settings(env_extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("INK2_")}
    env.update(env_extra)
    env["PYTHONPATH"] = ROOT
    out = subprocess.run([sys.executable, "-c",
                          "import kindi.inkling2p.engine as E;print(int(E.PREFILL_DENSE_GEMM), E.PREFILL_DENSE_GEMM_MIN)"],
                         env=env, capture_output=True, text=True, timeout=120, cwd=ROOT)
    return out.stdout.split()


class Defaults(unittest.TestCase):
    def test_default_on_with_min_2_and_off_switch(self):
        self.assertEqual(settings({}), ["1", "2"])
        self.assertEqual(settings({"INK2_PREFILL_DENSE_GEMM": "0"})[0], "0")

    def test_env_switches_it_on_and_sets_min(self):
        self.assertEqual(settings({"INK2_DENSE_GEMM_MIN": "256"}), ["1", "256"])


@unittest.skipUnless(GPU, "GPU-gated: INK2_GPU_TESTS=1")
class Kernel(unittest.TestCase):
    def test_q8_and_fp16_rows_match_reference(self):
        import types
        import cupy as cp
        import kindi.inkling2p.engine as E
        rng = np.random.default_rng(0)
        out_n, in_n, k = 192, 512, 130
        nblk = in_n // 32
        scales = (rng.random((out_n, nblk)) * 0.02 + 0.001).astype(np.float16)
        q = rng.integers(-127, 128, (out_n, nblk * 32), dtype=np.int8)
        raw = np.concatenate([scales.view(np.uint8).reshape(out_n, -1), q.view(np.uint8)], axis=1)      # per row [nblk fp16 scales | nblk*32 int8]
        w = cp.asarray(raw.reshape(-1))
        wref = (scales.astype(np.float64)[:, :, None] * q.reshape(out_n, nblk, 32)).reshape(out_n, in_n)
        x = rng.standard_normal((k, in_n)).astype(np.float16)
        stub = types.SimpleNamespace(xp=cp, _kq8deq=None)
        y = cp.asnumpy(E.Engine._dense_gemm_f32(stub, w, cp.asarray(x), out_n, in_n)).astype(np.float64)
        ref = x.astype(np.float64) @ wref.T
        self.assertLess(np.abs(y - ref).max() / np.sqrt((ref ** 2).mean()), 1e-4)
        wh = rng.standard_normal((out_n, in_n)).astype(np.float16)
        yh = cp.asnumpy(E.Engine._dense_gemm_f32(stub, cp.asarray(wh), cp.asarray(x), out_n, in_n)).astype(np.float64)
        refh = x.astype(np.float64) @ wh.astype(np.float64).T
        self.assertLess(np.abs(yh - refh).max() / np.sqrt((refh ** 2).mean()), 1e-4)

    def test_row_bits_do_not_depend_on_window_size(self):
        """fresh and resumed prefills cut windows differently: a row's projection must be bitwise the same in any window"""
        import types
        import cupy as cp
        import kindi.inkling2p.engine as E
        rng = np.random.default_rng(1)
        out_n, in_n = 320, 576
        wh = cp.asarray(rng.standard_normal((out_n, in_n)).astype(np.float16))
        x = cp.asarray(rng.standard_normal((700, in_n)).astype(np.float16))
        stub = types.SimpleNamespace(xp=cp, _kq8deq=None)
        full = cp.asnumpy(E.Engine._dense_gemm_f32(stub, wh, x, out_n, in_n))
        for lo, n in ((0, 2), (5, 9), (0, 37), (100, 127), (200, 128), (300, 129), (0, 512), (11, 600)):
            part = cp.asnumpy(E.Engine._dense_gemm_f32(stub, wh, x[lo:lo + n], out_n, in_n))
            self.assertTrue(np.array_equal(part, full[lo:lo + n]), "rows %d..%d differ with the window" % (lo, lo + n))


if __name__ == "__main__":
    unittest.main()
