"""k32 vs the row-tiled 16-token kernels (r2, r4) on real expert matrices.

Checks bit equality against k32 with the same 16-token tile list, then times:
  - k32 with 32-token tiles (the current model path)
  - k32, r2, r4 with 16-token tiles (the row-tiled path)

Run: python hip_moe/bench_k32r.py
"""
import os
import sys
import time
import mmap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from kindi import qwen4exp_quant as Q
from kindi.gguf import GGUF

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf")
T = int(os.environ.get("KINDI_TEST_T", "2048"))
g = GGUF(P)
fh = open(P, "rb")
mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
want = {"blk.0.ffn_gate_exps.weight": "gate", "blk.0.ffn_down_exps.weight": "down"}
tens = {}
for name, ne, ty, off in g.tensors:
    if name in want:
        tens[want[name]] = (ne, ty, off)
K = Kernels()
rng = np.random.default_rng(11)
print("T=%d" % T, flush=True)


def tiles(step, sstart, slen, ntiles):
    te = cp.zeros(ntiles, cp.int32)
    tt = cp.asarray(np.arange(0, T, step, dtype=np.int32))
    return te, tt, cp.asarray(np.int32(ntiles))


for role, (ne, ty, off) in tens.items():
    cols, rows = int(ne[0]), int(ne[1])
    eb = Q.nbytes(ty, cols) * rows
    w = cp.asarray(np.frombuffer(mm, np.uint8, eb, g.data_start + off))
    x = cp.asarray((rng.standard_normal((T, cols)).astype(np.float32) * 0.5))
    xq = cp.zeros(T * cols, cp.int8)
    xs = cp.zeros(T * (cols // 32), cp.float32)
    xa = cp.zeros(T * (cols // 32), cp.int32)
    K.q8_into(x, T * cols, xq, xs, xa)
    ss = cp.asarray([0], np.int32)
    sl = cp.asarray([T], np.int32)
    ptok = cp.asarray(np.arange(T, dtype=np.int32))
    nt16, nt32 = T // 16, T // 32
    te16, tt16, nd16 = tiles(16, ss, sl, nt16)
    te32, tt32, nd32 = tiles(32, ss, sl, nt32)

    def run(r, te_, tt_, nd_, y, nt):
        K.gemm_k32(ty, w, rows, cols, xq, xs, xa, ptok, ss, sl, te_, tt_, nt, 0, y, rows,
                   ntiles_dev=nd_, rt=r)

    y_ref = cp.zeros((T, rows), cp.float32)
    run(0, te16, tt16, nd16, y_ref, nt16)
    for r in (2,):
        y = cp.zeros((T, rows), cp.float32)
        run(r, te16, tt16, nd16, y, nt16)
        cp.cuda.runtime.deviceSynchronize()
        a, b = cp.asnumpy(y_ref), cp.asnumpy(y)
        print("%s r%d bit_equal=%s maxabs=%.3e" % (role, r, np.array_equal(a, b),
                                                    np.abs(a - b).max()), flush=True)

    def bench(fn, n=8):
        y = cp.zeros((T, rows), cp.float32)
        for _ in range(2):
            fn(y)
        cp.cuda.runtime.deviceSynchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn(y)
        cp.cuda.runtime.deviceSynchronize()
        return (time.perf_counter() - t0) / n * 1e3

    macs = T * rows * cols
    t32 = bench(lambda y: run(0, te32, tt32, nd32, y, nt32))
    t16 = bench(lambda y: run(0, te16, tt16, nd16, y, nt16))
    print("%s ty=%d rows=%d cols=%d k32/32 %.2f ms (%.2f TMAC/s)" % (
        role, ty, rows, cols, t32, macs / (t32 * 1e-3) / 1e12), flush=True)
    print("%s ty=%d rows=%d cols=%d k32/16 %.2f ms" % (role, ty, rows, cols, t16), flush=True)
    for r in (2,):
        t = bench(lambda y: run(r, te16, tt16, nd16, y, nt16))
        print("%s r%d/16 %.2f ms (%.2f TMAC/s, %.2fx vs k32/32, %.2fx vs k32/16)" % (
            role, r, t, macs / (t * 1e-3) / 1e12, t32 / t, t16 / t), flush=True)
