"""Q4_K expert GEMV by integer dot (no per-value dequant), validated on a real Ornith expert.

Correctness: y against x @ W.T (the dequantized tensor) and against the same dot with the
quantized activations (the only difference there is the activation quantization itself).
Run: python hip_moe/test_experts.py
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
    for name in ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight"):
        mm, base, ne, ty = m.w.t[name]
        cols, rows, n_exp = int(ne[0]), int(ne[1]), int(ne[2])
        eb = Q.nbytes(ty, cols) * rows
        raw = np.frombuffer(mm, np.uint8, eb, base)       # expert 0
        wg = cp.asarray(raw)
        wd = m.w.expert(name, 0).float()                  # [rows, cols]
        x = (rng.randn(cols).astype(np.float32) * 0.05)
        xg = cp.asarray(x)
        xq, xs, xa = K.q8(xg, cols)
        y = cp.zeros(rows, dtype=cp.float32)
        K.mv4k(ty, wg, rows, cols, xq, xs, xa, y)
        cp.cuda.runtime.deviceSynchronize()
        # reference 1: float x, dequantized W
        ref = (torch.from_numpy(x)[None] @ wd.T).numpy()[0]
        # reference 2: the same integer dot with the quantized x (no activation error)
        xdq = cp.asnumpy(xq).astype(np.float32).reshape(-1, 32) * cp.asnumpy(xs)[:, None]
        refq = (torch.from_numpy(xdq.reshape(-1))[None] @ wd.T).numpy()[0]
        yh = cp.asnumpy(y)
        rel = np.linalg.norm(yh - ref) / (np.linalg.norm(ref) + 1e-9)
        relq = np.linalg.norm(yh - refq) / (np.linalg.norm(refq) + 1e-9)
        t0 = time.perf_counter()
        n = 20
        for _ in range(n):
            K.mv4k(ty, wg, rows, cols, xq, xs, xa, y)
        cp.cuda.runtime.deviceSynchronize()
        dt = (time.perf_counter() - t0) / n
        print("%-26s ty=%d %5dx%-5d x%-3d rel=%.5f rel(quant-x)=%.6f %.3f ms %.1f GB/s" % (
            name, ty, rows, cols, n_exp, rel, relq, 1000 * dt, eb / dt / 1e9))
        del wg, y


if __name__ == "__main__":
    main()
