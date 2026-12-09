"""GPU dense-resident benchmark: DeepSeek-V4 K160 with no per-matvec D2H.

Uploads the dense attention/shared/head tensors once (the GGUF's own Q8_0/F16 bytes)
and times a full 43-layer dense pass plus one layer's expert path, all device-side
with a single sync at the end. This is the achievable per-token GPU lower bound for
the device-resident engine (the existing test_deepseek4.py syncs per matvec).

Run: python tools/bench_gpu_dense.py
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
from kindi.gguf import GGUF
from kindi import qwen4exp_quant as Q

MODEL = os.environ.get("KINDI_DSV4_MODEL",
                       r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf")
g = GGUF(MODEL)
T = {n: (tuple(int(v) for v in ne), int(ty), int(off)) for n, ne, ty, off in g.tensors}
fh = open(MODEL, "rb")
mm = __import__("mmap").mmap(fh.fileno(), 0, access=__import__("mmap").ACCESS_READ)
K = Kernels()

dev = {}
total = 0
t0 = time.time()
for name, ne, ty, off in g.tensors:
    if len(ne) < 2 or "exps" in name or name == "token_embd.weight" or "tid2eid" in name:
        continue
    n = int(np.prod(ne))
    nb = n * 4 if ty == 26 else Q.nbytes(ty, ne[0]) * (n // int(ne[0]))
    raw = mm[g.data_start + off: g.data_start + off + nb]
    dev[name] = (cp.asarray(np.frombuffer(raw, np.uint8)), ne, ty)
    total += nb
print("dense resident: %.2f GB in %.1f s" % (total / 1e9, time.time() - t0), flush=True)

x = cp.ones(4096, cp.float32)
xq = cp.zeros(4096, cp.int8)
xs = cp.zeros(128, cp.float32)
xa = cp.zeros(128, cp.int32)
K.q8_into(x, 4096, xq, xs, xa)
y = cp.zeros(129280, cp.float32)


def dense_pass():
    for name, (w, ne, ty) in dev.items():
        rows, cols = int(ne[1]), int(ne[0])
        if ty == 8:
            K.gemmT8B(w, rows, cols, xq, xs, y, 1, rows)
        elif ty == 1:
            K.gemmF16B(w, rows, cols, x, y, 1, rows)
        elif ty == 0:
            K.gemmT32B(w, rows, cols, x, y, 1, rows)
        elif ty == 30:
            K.gemmBF16B(w, rows, cols, x, y, 1, rows)
        else:
            K.gemmKB(ty, w, rows, cols, xq, xs, xa, y, 1, rows)


for rep in range(4):
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    dense_pass()
    cp.cuda.Stream.null.synchronize()
    dt = time.perf_counter() - t0
    print("dense pass %.4f s  (%.1f GB/s, %.1f GMAC/s)" % (
        dt, total / dt / 1e9, 7.29 / dt), flush=True)

# ---- one layer's expert path (6 experts uploaded once, compute repeated)
p = "blk.0."
gbuf = ubuf = dbuf = b""
for e in range(6):
    for which, key in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
        ne, ty, off = T[p + "ffn_%s_exps.weight" % key]
        rb = Q.nbytes(ty, ne[0])
        b = g.data_start + off + rb * int(ne[1]) * e
        raw = mm[b:b + rb * int(ne[1])]
        if which == "w1":
            gbuf += raw
        elif which == "w3":
            ubuf += raw
        else:
            dbuf += raw
tyg = T[p + "ffn_gate_exps.weight"][1]
tyd = T[p + "ffn_down_exps.weight"][1]
wg = cp.asarray(np.frombuffer(gbuf, np.uint8))
wu = cp.asarray(np.frombuffer(ubuf, np.uint8))
wd = cp.asarray(np.frombuffer(dbuf, np.uint8))
n, fd, nt = 4096, 2048, 6
xq2 = cp.zeros(n, cp.int8)
xs2 = cp.zeros(n // 32, cp.float32)
xa2 = cp.zeros(n // 32, cp.int32)
K.q8_into(x, n, xq2, xs2, xa2)
pslot = cp.arange(nt, dtype=cp.int32)
ptok = cp.zeros(nt, cp.int32)
pwt = cp.ones(nt, dtype=cp.float32) / nt * 2.5
he = cp.zeros(nt * fd, cp.float32)
hq = cp.zeros(nt * fd, cp.int8)
hs = cp.zeros(nt * fd // 32, cp.float32)
ha = cp.zeros(nt * fd // 32, cp.int32)
parts = cp.zeros(nt * n, cp.float32)
yy = cp.zeros(n, cp.float32)


def expert_pass():
    K.gate_upT(tyg, wg, wu, fd, n, xq2, xs2, xa2, pslot, ptok, nt, he, limit=10.0)
    K.q8_into(he, nt * fd, hq, hs, ha)
    K.downT(tyd, wd, n, fd, hq, hs, ha, pslot, nt, parts)
    K.combineT(parts, pwt, ptok, nt, n, 1, yy)


for rep in range(4):
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        expert_pass()
    cp.cuda.Stream.null.synchronize()
    dt = (time.perf_counter() - t0) / 10
    print("expert layer pass %.4f s  -> x43 %.3f s/token" % (dt, dt * 43), flush=True)

# ---- launch overhead: 1000 small kernels, one sync
small = cp.zeros(4096, cp.float32)
cp.cuda.Stream.null.synchronize()
t0 = time.perf_counter()
for _ in range(1000):
    K.fn("k_moe_addscale")(((4096 + 255) // 256,), (256,), (small, small, small, np.int32(4096), np.float32(1.0)))
cp.cuda.Stream.null.synchronize()
print("1000 launches %.2f ms (%.1f us/launch)" % ((time.perf_counter() - t0) * 1e3, (time.perf_counter() - t0) * 1e6 / 1000))
mm.close()
fh.close()
