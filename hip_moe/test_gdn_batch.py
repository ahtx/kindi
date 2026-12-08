"""k_moe_gdnT T=5 vs five T=1 calls on the 122B GDN geometry (nk=16, nv=64, dk=dv=128, C=12288)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from kindi_hip import install
install()
import cupy as cp
from hip_moe.moe import Kernels

K = Kernels()
rng = np.random.default_rng(7)
nk, nv, dk, dv, C, kw, eps = 16, 64, 128, 128, 12288, 4, 1e-6
T = 5
qkv = cp.asarray(rng.standard_normal((T, C)).astype(np.float32) * 0.1)
z = cp.asarray(rng.standard_normal((T, nv * dv)).astype(np.float32) * 0.1)
b = cp.asarray(rng.standard_normal((T, nv)).astype(np.float32) * 0.1)
a = cp.asarray(rng.standard_normal((T, nv)).astype(np.float32) * 0.1)
cw = cp.asarray(rng.standard_normal(C * kw).astype(np.float32) * 0.1)
ssma = cp.asarray(rng.standard_normal(nv).astype(np.float32) * 0.1)
dtb = cp.asarray(rng.standard_normal(nv).astype(np.float32) * 0.1)
norm = cp.asarray(rng.standard_normal(dv).astype(np.float32) * 0.1)
S0 = cp.asarray(rng.standard_normal((nv, dk, dv)).astype(np.float32) * 0.01)
P0 = cp.asarray(rng.standard_normal((kw - 1, C)).astype(np.float32) * 0.1)

# one T=5 call
S1, P1 = S0.copy(), P0.copy()
o1 = cp.zeros((T, nv * dv), np.float32)
K.gdnT(qkv, z, b, a, cw, P1, kw, ssma, dtb, norm, S1, o1, nk, nv, dk, dv, C, eps, T)
cp.cuda.runtime.deviceSynchronize()

# five T=1 calls
S2, P2 = S0.copy(), P0.copy()
o2 = cp.zeros((T, nv * dv), np.float32)
for t in range(T):
    K.gdnT(qkv[t:t + 1], z[t:t + 1], b[t:t + 1], a[t:t + 1], cw, P2, kw, ssma, dtb, norm, S2,
           o2[t:t + 1], nk, nv, dk, dv, C, eps, 1)
cp.cuda.runtime.deviceSynchronize()

for name, x, y in (("O", o1, o2), ("S", S1, S2), ("PREV", P1, P2)):
    a1, a2 = cp.asnumpy(x), cp.asnumpy(y)
    den = np.linalg.norm(a2) + 1e-9
    print("%-5s maxabs %.3e rel %.3e" % (name, np.abs(a1 - a2).max(), np.linalg.norm(a1 - a2) / den))
print("O first row chunk", cp.asnumpy(o1[0])[:4], "single", cp.asnumpy(o2[0])[:4])
