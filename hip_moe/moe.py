"""Loader for the HIP MoE kernels. CuPy RawModule only: no CUDA transpiler, no compat shim.

The kernels keep the GGUF's own formats (Q8_0 / Q4_K / Q6_K) and decode fp16 scales by integer
arithmetic. The 27B's substrate (kindi/spec.py's RawModule path, tc_hip.cu) is the reference.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class Kernels(object):
    def __init__(self, source="moe_mv.cu"):
        import cupy as cp
        self.cp = cp
        code = open(os.path.join(HERE, source), encoding="utf-8").read()
        self.mod = cp.RawModule(code=code, options=("-std=c++17",))
        self._fn = {}

    def fn(self, name):
        if name not in self._fn:
            self._fn[name] = self.mod.get_function(name)
        return self._fn[name]

    def mv8(self, w, rows, cols, x, y):
        """y[rows] = W_q8[rows, cols] @ x[cols], one warp per row."""
        self.fn("k_moe_mv8")((int(rows),), (32,), (w, np.int32(rows), np.int32(cols), x, y))
