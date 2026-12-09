"""Compare the row-per-lane expert kernels with the warp-per-(pair,row) ones on real weights, in two
   routing regimes: concentrated (8 slots x 32 pairs) and spread (200 slots, 256 pairs).

Run: python hip_moe/test_experts_row.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from kindi_hip import install
install()
import torch
torch.ones(1, device="cuda")
import cupy as cp

from hip_moe.moe import Kernels
from kindi.qwen35moe_ref import Model
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf")
K = Kernels()
m = Model(P)
H, fd, n_exp, nu = m.H, 512, m.n_exp, m.n_used
T = 32
npair = T * nu
rng = np.random.RandomState(0)


def tinfo(name):
    mm, base, ne, ty = m.w.t[name]
    return mm, base, int(ne[0]), int(ne[1]), ty


def load(name, nsl):
    mm, base, cols, rows, ty = tinfo(name)
    eb = Q.nbytes(ty, cols) * rows
    return np.frombuffer(mm, np.uint8, eb * nsl, base), rows, cols, ty


mm, base, Kc, Fd, ty = tinfo("blk.0.ffn_gate_exps.weight")
eb = Q.nbytes(ty, Kc) * Fd
wg = cp.asarray(np.frombuffer(mm, np.uint8, eb * 256, base))
mm, base, Fd2, Kd, tyd = tinfo("blk.0.ffn_down_exps.weight")
ebd = Q.nbytes(tyd, Fd2) * Kd
wd = cp.asarray(np.frombuffer(mm, np.uint8, ebd * 256, base))
print("gate %d x %d ty %d (row %d B); down %d x %d ty %d (row %d B)" % (
    Fd, Kc, ty, Q.nbytes(ty, Kc), Kd, Fd2, tyd, Q.nbytes(tyd, Fd2)))


def timeit(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / n


x = (rng.randn(T, H).astype(np.float32) * 0.05)
xq, xs, xa = [cp.asarray(t) for t in K.q8(cp.asarray(x.reshape(-1)), T * H)]
pwt = cp.asarray(np.full(npair, 1.0 / nu, np.float32))
he_old = cp.zeros(npair * fd, cp.float32)
he_new = cp.zeros(npair * fd, cp.float32)
pd_old = cp.zeros(npair * H, cp.float32)
pd_new = cp.zeros(npair * H, cp.float32)
hq = cp.zeros(npair * fd, cp.int8); hs = cp.zeros(npair * fd // 32, cp.float32)
ha = cp.zeros(npair * fd // 32, cp.int32)
y = cp.zeros((T, H), cp.float32)


def run_regime(name, pslot_np, ptok_np):
    pslot = cp.asarray(pslot_np.astype(np.int32))
    ptok = cp.asarray(ptok_np.astype(np.int32))
    K.fn("k_moe_gate_upT")((npair * fd,), (32,), (np.int32(ty), wg, wg, np.int32(fd), np.int32(Kc),
                                                 xq, xs, xa, pslot, ptok, np.int32(npair), he_old))
    K.gate_upT(ty, wg, wg, fd, Kc, xq, xs, xa, pslot, ptok, npair, he_new)
    torch.cuda.synchronize()
    rel = float(cp.linalg.norm(he_old - he_new) / (cp.linalg.norm(he_old) + 1e-9))
    hq, hs, ha = [cp.asarray(t) for t in K.q8(he_new, npair * fd)]
    K.fn("k_moe_downT")((npair * H,), (32,), (np.int32(tyd), wd, np.int32(H), np.int32(fd),
                                              hq, hs, ha, pslot, np.int32(npair), pd_old))
    K.downT(tyd, wd, H, fd, hq, hs, ha, pslot, npair, pd_new)
    torch.cuda.synchronize()
    rel_d = float(cp.linalg.norm(pd_old - pd_new) / (cp.linalg.norm(pd_old) + 1e-9))

    def old_gd():
        for _ in range(40):
            K.fn("k_moe_gate_upT")((npair * fd,), (32,), (np.int32(ty), wg, wg, np.int32(fd), np.int32(Kc),
                                                         xq, xs, xa, pslot, ptok, np.int32(npair), he_old))
            K.fn("k_moe_downT")((npair * H,), (32,), (np.int32(tyd), wd, np.int32(H), np.int32(fd),
                                                      hq, hs, ha, pslot, np.int32(npair), pd_old))

    def new_gd():
        for _ in range(40):
            K.gate_upT(ty, wg, wg, fd, Kc, xq, xs, xa, pslot, ptok, npair, he_new)
            K.downT(tyd, wd, H, fd, hq, hs, ha, pslot, npair, pd_new)

    print("[%s] gate rel %.3e  down rel %.3e | old %7.1f ms  new %7.1f ms  (40 layers)" % (
        name, rel, rel_d, timeit(old_gd), timeit(new_gd)), flush=True)


run_regime("concentrated 8 slots", np.repeat(np.arange(8, dtype=np.int32), T),
           np.tile(np.arange(T, dtype=np.int32), 8))
spread = np.sort(np.concatenate([np.arange(200), rng.randint(0, 200, npair - 200)]))
run_regime("spread 200 slots", spread, rng.permutation(npair) % T)
print("combine new, 40 layers: %8.1f ms" % timeit(lambda: [K.combineT(pd_new, pwt, cp.asarray(np.arange(npair, dtype=np.int32) % T), npair, H, T, y) for _ in range(40)]))
print("free %.1f GB" % (torch.cuda.mem_get_info()[0] / 1e9))
