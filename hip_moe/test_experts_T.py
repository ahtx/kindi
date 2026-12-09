"""T-batched routed experts against the per-token kernels (exact), one layer, T=32.

Pairs (token, slot) sorted by slot: a heavily used expert's weights are read once for all its tokens.
Measured on the RX 6700 XT: rel 0.0000000, batched 2.903 ms/chunk (11,022 tok/s) against 14.927 ms
(2,144 tok/s) for 32 separate tokens, with 8 slots holding 32 pairs each (an upper bound on the
concentration the real routing shows).
Run: python hip_moe/test_experts_T.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from kindi.qwen35moe_ref import Model
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf")
T, NU, fd = 32, 8, 512


def main():
    m = Model(P)
    K = Kernels()
    rng = np.random.RandomState(0)
    wg = wu = wd = None
    for key in ("gate", "up", "down"):
        mm, base, ne, ty = m.w.t["blk.0.ffn_%s_exps.weight" % key]
        cols, rows = int(ne[0]), int(ne[1])
        eb = Q.nbytes(ty, cols) * rows
        raw = np.empty(eb * NU, np.uint8)
        for s in range(NU):
            raw[s * eb:(s + 1) * eb] = np.frombuffer(mm, np.uint8, eb, base + s * eb)
        buf = cp.asarray(raw)
        if key == "gate":
            wg, tyg = buf, ty
        elif key == "up":
            wu = buf
        else:
            wd, tyd = buf, ty
    slots = np.sort(rng.randint(0, NU, (T, NU)), 1)
    X = (rng.randn(T, 2048).astype(np.float32) * 0.05)
    XQ = cp.zeros((T, 2048), cp.int8)
    XS = cp.zeros((T, 64), cp.float32)
    XA = cp.zeros((T, 64), cp.int32)
    for t in range(T):
        q_, s_, a_ = K.q8(cp.asarray(X[t]), 2048)
        XQ[t], XS[t], XA[t] = q_, s_, a_
    wt = (np.sort(rng.rand(T, NU), 1) / 2.0).astype(np.float32)
    pairs = sorted(((t, e, wt[t, j]) for t in range(T) for j, e in enumerate(slots[t])), key=lambda z: (z[1], z[0]))
    np_ = len(pairs)
    PSLOT = cp.asarray(np.array([p[1] for p in pairs], np.int32))
    PTOK = cp.asarray(np.array([p[0] for p in pairs], np.int32))
    WT = cp.asarray(np.array([p[2] for p in pairs], np.float32))
    H = cp.zeros(np_ * fd, cp.float32)
    PARTS = cp.zeros(np_ * 2048, cp.float32)
    Y = cp.zeros(T * 2048, cp.float32)

    def batched():
        K.gate_upT(tyg, wg, wu, fd, 2048, XQ, XS, XA, PSLOT, PTOK, np_, H)
        q2 = K.q8(H, np_ * fd)
        K.downT(tyd, wd, 2048, fd, q2[0], q2[1], q2[2], PSLOT, np_, PARTS)
        K.combineT(PARTS, WT, PTOK, np_, 2048, T, Y)

    def pertoken():
        for t in range(T):
            sl = cp.asarray(slots[t].astype(np.int32))
            h = K.gate_up(tyg, wg, wu, sl, NU, fd, 2048, XQ[t], XS[t], XA[t])
            q2 = K.q8(h, NU * fd)
            K.down(tyd, wd, sl, NU, 2048, fd, q2[0], q2[1], q2[2], cp.asarray(wt[t]))

    batched()
    cp.cuda.runtime.deviceSynchronize()
    yb = cp.asnumpy(Y).reshape(T, 2048).copy()
    pertoken()
    cp.cuda.runtime.deviceSynchronize()
    # reference from the per-token kernels, recomputed into a buffer
    Yref = np.zeros((T, 2048), np.float32)
    for t in range(T):
        sl = cp.asarray(slots[t].astype(np.int32))
        h = K.gate_up(tyg, wg, wu, sl, NU, fd, 2048, XQ[t], XS[t], XA[t])
        q2 = K.q8(h, NU * fd)
        Yref[t] = cp.asnumpy(K.down(tyd, wd, sl, NU, 2048, fd, q2[0], q2[1], q2[2], cp.asarray(wt[t])))
    rel = float(np.linalg.norm(yb - Yref) / (np.linalg.norm(Yref) + 1e-9))
    print("batched vs per-token: rel = %.7f  (pairs %d)" % (rel, np_))
    for label, fn in (("batched", batched), ("per-token x32", pertoken)):
        for _ in range(2):
            fn()
        cp.cuda.runtime.deviceSynchronize()
        t0 = time.perf_counter()
        n = 10
        for _ in range(n):
            fn()
        cp.cuda.runtime.deviceSynchronize()
        dt = (time.perf_counter() - t0) / n
        print("%-14s %.3f ms/chunk -> %6.0f tok/s (one layer)" % (label, 1000 * dt, T / dt))


if __name__ == "__main__":
    main()
