"""Batched prefill GEMM (int8, T tokens per weight read) against the dequantized reference.

Measured on the RX 6700 XT at T=32: attn_qkv 1.181 ms (27,092 tok/s for that matrix),
ssm_out 0.682 ms (46,919), output head 25.309 ms (1,264 tok/s = 644 GMAC/s, 8% of the sdot4 peak).
Run: python hip_moe/test_gemm.py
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
T = 32


def main():
    m = Model(P)
    K = Kernels()
    rng = np.random.RandomState(0)
    for name in ("blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "output.weight"):
        mm, base, ne, ty = m.w.t[name]
        rows, cols = int(ne[1]), int(ne[0])
        rb = Q.nbytes(ty, cols)
        ns = cols // 32
        wg = cp.asarray(np.frombuffer(mm, np.uint8, rb * rows, base))
        X = (rng.randn(T, cols).astype(np.float32) * 0.05)
        xq = cp.zeros((T, cols), cp.int8)
        xs = cp.zeros((T, ns), cp.float32)
        for t in range(T):
            q_, s_, _ = K.q8(cp.asarray(X[t]), cols)
            xq[t] = q_
            xs[t] = s_
        Y = cp.zeros((T, rows), cp.float32)
        K.gemm8i(wg, rows, cols, xq, xs, Y, T, rows)
        cp.cuda.runtime.deviceSynchronize()
        rel = float("nan")
        if rows <= 8192:
            xdq = cp.asnumpy(xq).astype(np.float32).reshape(T, -1, 32) * cp.asnumpy(xs)[:, :, None]
            ref = torch.from_numpy(xdq.reshape(T, -1)) @ m.w.get(name).float().T
            rel = float(np.linalg.norm(cp.asnumpy(Y) - ref.numpy()) / (np.linalg.norm(ref.numpy()) + 1e-9))
        for _ in range(3):
            K.gemm8i(wg, rows, cols, xq, xs, Y, T, rows)
        cp.cuda.runtime.deviceSynchronize()
        t0 = time.perf_counter()
        n = 20
        for _ in range(n):
            K.gemm8i(wg, rows, cols, xq, xs, Y, T, rows)
        cp.cuda.runtime.deviceSynchronize()
        dt = (time.perf_counter() - t0) / n
        macs = rows * cols * T
        print("T=%2d %-26s rel=%s %8.3f ms %6.1f GB/s %6.0f tok/s  %.0f GMAC/s" % (
            T, name, ("%.7f" % rel) if rel == rel else "  (skip)", 1000 * dt,
            rb * rows / dt / 1e9, T / dt, macs / dt / 1e9))
        del wg, Y


if __name__ == "__main__":
    main()
