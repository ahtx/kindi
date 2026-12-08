"""Expert kernels at the chunk sizes the engine actually uses: per-pair (gate_upT/downT16) against
   slot-major (gate_upX/downX) at np=256 over 183 slots (T=32) and np=1024 (T=128).

Run: python hip_moe/test_experts_slot.py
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
H, fd, nused = m.H, 512, m.n_used
NS = 183
rng = np.random.RandomState(0)


def timeit(fn, n=10):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / n


mm, base, ne, ty = m.w.t["blk.0.ffn_gate_exps.weight"]
Kc, Fd = int(ne[0]), int(ne[1])
wg = cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(ty, Kc) * Fd * NS, base))
mm, base, ne, tyd = m.w.t["blk.0.ffn_down_exps.weight"]
Fd2, Kd = int(ne[0]), int(ne[1])
wd = cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(tyd, Fd2) * Kd * NS, base))
print("gate %d x %d ty %d; down %d x %d ty %d; %d resident slots" % (Fd, Kc, ty, Kd, Fd2, tyd, NS))


def run(T, pairs_per_slot=None):
    npair = T * nused
    # routing: pairs sorted by slot, spread over the resident set
    counts = np.full(NS, npair // NS, np.int32)
    counts[:npair % NS] += 1
    sstart = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    pslot_np = np.repeat(np.arange(NS, dtype=np.int32), counts)
    ptok_np = (rng.permutation(npair) % T).astype(np.int32)
    pslot = cp.asarray(pslot_np); ptok = cp.asarray(ptok_np)
    ss = cp.asarray(sstart[:-1]); sl = cp.asarray(counts)
    ss1 = cp.asarray(sstart)
    pwt = cp.asarray(np.full(npair, 1.0 / nused, np.float32))

    x = (rng.randn(T, H).astype(np.float32) * 0.05)
    xq, xs, xa = [cp.asarray(t) for t in K.q8(cp.asarray(x.reshape(-1)), T * H)]
    he_t = cp.zeros(npair * fd, cp.float32); he_x = cp.zeros(npair * fd, cp.float32)
    hq = cp.zeros(npair * fd, cp.int8); hs = cp.zeros(npair * fd // 32, cp.float32)
    ha = cp.zeros(npair * fd // 32, cp.int32)
    pd_t = cp.zeros(npair * H, cp.float32); pd_x = cp.zeros(npair * H, cp.float32)
    y = cp.zeros((T, H), cp.float32)

    K.gate_upX(ty, wg, wg, fd, Kc, xq, xs, xa, ss1, sl, ptok, NS, he_x)
    K.gate_upT(ty, wg, wg, fd, Kc, xq, xs, xa, pslot, ptok, npair, he_t)
    torch.cuda.synchronize()
    rel_g = float(cp.linalg.norm(he_t - he_x) / (cp.linalg.norm(he_t) + 1e-9))
    K.downX(tyd, wd, H, fd, hq, hs, ha, ss1, sl, NS, pd_x)
    K.downT(tyd, wd, H, fd, hq, hs, ha, pslot, npair, pd_t)
    torch.cuda.synchronize()
    rel_d = float(cp.linalg.norm(pd_t - pd_x) / (cp.linalg.norm(pd_t) + 1e-9))

    t_pair = timeit(lambda: [K.gate_upT(ty, wg, wg, fd, Kc, xq, xs, xa, pslot, ptok, npair, he_t) for _ in range(10)])
    t_slot = timeit(lambda: [K.gate_upX(ty, wg, wg, fd, Kc, xq, xs, xa, ss1, sl, ptok, NS, he_x) for _ in range(10)])
    d_pair = timeit(lambda: [K.downT(tyd, wd, H, fd, hq, hs, ha, pslot, npair, pd_t) for _ in range(10)])
    d_slot = timeit(lambda: [K.downX(tyd, wd, H, fd, hq, hs, ha, ss1, sl, NS, pd_x) for _ in range(10)])
    print("T=%3d np=%4d avg/slot %.1f | gate: pair %6.1f slot %6.1f ms | down: pair %6.1f slot %6.1f ms"
          " | rel g %.2e d %.2e" % (T, npair, npair / NS, t_pair, t_slot, d_pair, d_slot, rel_g, rel_d), flush=True)


for TT in (32, 64, 128, 256):
    run(TT)
print("free %.1f GB" % (torch.cuda.mem_get_info()[0] / 1e9))
