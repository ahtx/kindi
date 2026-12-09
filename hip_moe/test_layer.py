"""A full routed-expert layer on the card: gate+up (one launch) -> q8(h) -> down+combine (one launch).

Validated against the GGUF reference experts and timed against the per-layer bandwidth budget.
Run: python hip_moe/test_layer.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn.functional as F

from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from kindi.qwen35moe_ref import Model
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf")
LAYER = int(os.environ.get("KINDI_MOE_LAYER", "0"))
NU = 8


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-9))


def main():
    m = Model(P)
    K = Kernels()
    rng = np.random.RandomState(0)
    pre = "blk.%d." % LAYER
    names = {"g": pre + "ffn_gate_exps.weight", "u": pre + "ffn_up_exps.weight", "d": pre + "ffn_down_exps.weight"}
    meta = {}
    for k, n in names.items():
        mm, base, ne, ty = m.w.t[n]
        cols, rows, n_exp = int(ne[0]), int(ne[1]), int(ne[2])
        eb = Q.nbytes(ty, cols) * rows
        raw = np.frombuffer(mm, np.uint8, eb * NU, base)      # experts 0..NU-1, contiguous
        meta[k] = dict(ty=ty, cols=cols, rows=rows, eb=eb, wg=cp.asarray(raw), mm=mm, base=base, ne=ne)
    fd, kdim = meta["g"]["rows"], meta["g"]["cols"]
    dcols = meta["d"]["cols"]
    print("layer %d: K=%d Fd=%d  gate/up ty=%d %dx%d  down ty=%d %dx%d  (%0.2f MB per expert)" % (
        LAYER, kdim, fd, meta["g"]["ty"], fd, kdim, meta["d"]["ty"], meta["d"]["rows"], dcols,
        (meta["g"]["eb"] + meta["u"]["eb"] + meta["d"]["eb"]) / 1e6))

    idx = cp.asarray(np.arange(NU, dtype=np.int32))
    top = rng.rand(NU).astype(np.float32) + 0.5
    top /= top.sum()
    topg = cp.asarray(top)
    x = (rng.randn(kdim).astype(np.float32) * 0.05)
    xg = cp.asarray(x)

    # ---------------- correctness
    xq, xs, xa = K.q8(xg, kdim)
    h = K.gate_up(meta["g"]["ty"], meta["g"]["wg"], meta["u"]["wg"], idx, NU, fd, kdim, xq, xs, xa)
    cp.cuda.runtime.deviceSynchronize()
    xdq = cp.asnumpy(xq).astype(np.float32).reshape(-1, 32) * cp.asnumpy(xs)[:, None]
    xdq = torch.from_numpy(xdq.reshape(-1))[None]
    ref_h = []
    for e in range(NU):
        g = (xdq @ m.w.expert(names["g"], e).float().T)
        u = (xdq @ m.w.expert(names["u"], e).float().T)
        ref_h.append((F.silu(g) * u).numpy()[0])
    ref_h = np.concatenate(ref_h)
    hh = cp.asnumpy(h)
    print("gate_up:      rel(quant-x) = %.6f  (max |d| %.5f)" % (rel(hh, ref_h), np.abs(hh - ref_h).max()))

    nbh = NU * fd // 32
    hq, hs, ha = K.q8(h, NU * fd)
    y = K.down(meta["d"]["ty"], meta["d"]["wg"], idx, NU, meta["d"]["rows"], dcols, hq, hs, ha, topg)
    cp.cuda.runtime.deviceSynchronize()
    hqd = cp.asnumpy(hq).astype(np.float32).reshape(-1, 32) * cp.asnumpy(hs)[:, None]
    ref_y = np.zeros(meta["d"]["rows"], np.float64)
    for e in range(NU):
        b0, b1 = e * fd // 32, (e + 1) * fd // 32
        he = torch.from_numpy(hqd[b0:b1].reshape(-1))
        ref_y += top[e] * (he[None] @ m.w.expert(names["d"], e).float().T).numpy()[0]
    yy = cp.asnumpy(y)
    print("down+combine: rel(quant-h) = %.6f  (max |d| %.5f)" % (rel(yy, ref_y), np.abs(yy - ref_y).max()))

    # ---------------- timing: one full routed-expert layer
    def layer_once():
        q1 = K.q8(xg, kdim)
        h2 = K.gate_up(meta["g"]["ty"], meta["g"]["wg"], meta["u"]["wg"], idx, NU, fd, kdim, q1[0], q1[1], q1[2])
        q2 = K.q8(h2, NU * fd)
        K.down(meta["d"]["ty"], meta["d"]["wg"], idx, NU, meta["d"]["rows"], dcols, q2[0], q2[1], q2[2], topg)

    for _ in range(3):
        layer_once()
    cp.cuda.runtime.deviceSynchronize()
    t0 = time.perf_counter()
    N = 20
    for _ in range(N):
        layer_once()
    cp.cuda.runtime.deviceSynchronize()
    dt = (time.perf_counter() - t0) / N
    nbytes = NU * (meta["g"]["eb"] + meta["u"]["eb"] + meta["d"]["eb"])
    print("one layer:    %.3f ms  %.1f GB/s over %.2f MB  (budget at 300 GB/s: %.3f ms)" % (
        1000 * dt, nbytes / dt / 1e9, nbytes / 1e6, 1000 * nbytes / 300e9))
    print("40 layers:    %.2f ms/token of expert work" % (40 * 1000 * dt))


if __name__ == "__main__":
    main()
