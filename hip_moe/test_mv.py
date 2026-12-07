"""Validate and time hip_moe's Q8_0 GEMV against the GGUF's own weights.

Run:  python hip_moe/test_mv.py
Exact = rel. error 0 against the dequantized tensor (the GGUF decode, torch fp32).
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch

from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from kindi.qwen35moe_ref import Model
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf")


def main():
    m = Model(P)
    K = Kernels()
    rng = np.random.RandomState(0)
    total = 0.0
    print("model: %s" % os.path.basename(P))
    for name in ("blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight", "output.weight"):
        mm, base, ne, ty = m.w.t[name]
        rows, cols = int(ne[1]), int(ne[0])
        rb = Q.nbytes(ty, cols)
        x = (rng.randn(cols).astype(np.float32) * 0.05)
        xg = cp.asarray(x)
        wg = cp.asarray(np.frombuffer(mm, np.uint8, rb * rows, base))
        y = cp.zeros(rows, dtype=cp.float32)
        K.mv8(wg, rows, cols, xg, y)
        cp.cuda.runtime.deviceSynchronize()
        rel = float("nan")
        if rows <= 8192:
            wd = m.w.get(name).float()
            ref = (torch.from_numpy(x)[None] @ wd.T).numpy()[0]
            rel = float(np.linalg.norm(cp.asnumpy(y) - ref) / (np.linalg.norm(ref) + 1e-9))
        t0 = time.perf_counter()
        n = 20
        for _ in range(n):
            K.mv8(wg, rows, cols, xg, y)
        cp.cuda.runtime.deviceSynchronize()
        dt = (time.perf_counter() - t0) / n
        total += dt
        print("%-26s ty=%d %6dx%-6d rel=%s %.3f ms  %.1f GB/s" % (
            name, ty, rows, cols, ("%.6f" % rel) if rel == rel else "  (skip)",
            1000 * dt, rb * rows / dt / 1e9))
        del wg, y
    print("sum of the four products: %.2f ms" % (1000 * total))


if __name__ == "__main__":
    main()
