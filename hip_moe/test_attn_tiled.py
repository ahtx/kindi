"""Verify the tiled attention (k_moe_attnT2) against the per-token kernel at pos=0 and pos=4096, and
   time it against the old chunk kernel.

Run: python hip_moe/test_attn_tiled.py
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

K = Kernels()
m = Model(os.environ.get("KINDI_MOE_MODEL", r"E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf"))
nh, nkv, hd, rdim = m.nh, m.nkv, m.hd, m.rope_dim
eps, CTX = m.eps, 8192
scale = 1.0 / hd ** 0.5
rng = np.random.RandomState(0)
invf = cp.asarray(m.inv_freq.float().numpy())
qn = cp.asarray((rng.rand(hd) * 0.5 + 0.75).astype(np.float32))
kn = cp.asarray((rng.rand(hd) * 0.5 + 0.75).astype(np.float32))
posd = cp.zeros(1, cp.int32)
oa = cp.zeros(nh * hd, cp.float32)


def timeit(fn, n=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / n


def check(pos0, T):
    qg = cp.asarray((rng.randn(T, nh * 2 * hd) * 0.1).astype(np.float32))
    kx = cp.asarray((rng.randn(T, nkv * hd) * 0.1).astype(np.float32))
    vx = cp.asarray((rng.randn(T, nkv * hd) * 0.1).astype(np.float32))
    kc0 = cp.asarray((rng.randn(CTX, nkv, hd) * 0.1).astype(np.float32))
    vc0 = cp.asarray((rng.randn(CTX, nkv, hd) * 0.1).astype(np.float32))
    kc = kc0.copy(); vc = vc0.copy()
    o1 = cp.zeros((T, nh * hd), cp.float32)
    for t in range(T):
        posd[...] = pos0 + t
        K.attn(cp.ascontiguousarray(qg[t]), cp.ascontiguousarray(kx[t]), cp.ascontiguousarray(vx[t]),
               qn, kn, invf, posd, kc, vc, oa, nh, nkv, hd, rdim, eps, scale)
        o1[t] = oa
    for nm, fn in (("t2", K.attnT2),):
        kc2 = kc0.copy(); vc2 = vc0.copy()
        o2 = cp.zeros((T, nh * hd), cp.float32)
        posd[...] = pos0
        fn(qg, kx, vx, qn, kn, invf, pos0, posd, kc2, vc2, o2, nh, nkv, hd, rdim, eps, scale, T, CTX)
        torch.cuda.synchronize()
        ro = float(cp.linalg.norm(o1 - o2) / (cp.linalg.norm(o1) + 1e-9))
        rk = float(cp.linalg.norm(kc - kc2) / (cp.linalg.norm(kc) + 1e-9))
        rv = float(cp.linalg.norm(vc - vc2) / (cp.linalg.norm(vc) + 1e-9))
        print("pos0=%4d T=%3d %s  O rel %.3e   K rel %.3e   V rel %.3e" % (pos0, T, nm, ro, rk, rv), flush=True)


for p0 in (0, 3968):
    for TT in (2, 8, 32, 128):
        check(p0, TT)

# timing at the sizes the engine uses
qg32 = cp.asarray((rng.randn(32, nh * 2 * hd) * 0.1).astype(np.float32))
kx32 = cp.asarray((rng.randn(32, nkv * hd) * 0.1).astype(np.float32))
vx32 = cp.asarray((rng.randn(32, nkv * hd) * 0.1).astype(np.float32))
o32 = cp.zeros((32, nh * hd), cp.float32)
kc = cp.zeros((CTX, nkv, hd), cp.float32); vc = cp.zeros((CTX, nkv, hd), cp.float32)
for p0 in (0, 2048, 4096 - 32):
    old = timeit(lambda: [K.attnT(qg32, kx32, vx32, qn, kn, invf, p0, kc, vc, o32, nh, nkv, hd, rdim, eps, scale, 32)
                          for _ in range(10)])
    posd[...] = p0
    new = timeit(lambda: [K.attnT2(qg32, kx32, vx32, qn, kn, invf, p0, posd, kc, vc, o32, nh, nkv, hd, rdim, eps, scale, 32, CTX)
                          for _ in range(10)])
    print("T=32 pos0=%4d  10 layers: old %7.1f ms   tiled %7.1f ms" % (p0, old, new), flush=True)
print("free %.1f GB" % (torch.cuda.mem_get_info()[0] / 1e9))
