"""Oracle tests for the IQ4_NL (20) and Q2_K (10) GPU expert decoders.

IQ4_NL is checked against kindi.qwen4exp_quant._iq4nl (the fp32 decoder used by the reference
model); Q2_K has no Python decoder in the tree, so the reference here is the layout in
kindi/gemma4.cu's g4_kfrom<10>/g4_kraw<10>: 16 scale bytes, 64 q2 bytes (two 128-value halves,
four 32-value columns per half, each column two 16-value runs), fp16 d and dmin.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from kindi import qwen4exp_quant as Q

K = Kernels()
rng = np.random.default_rng(1234)


def gpu_mv(ty, wbytes, rows, cols, xq_np, xs_np):
    w = cp.asarray(wbytes)
    xq = cp.asarray(xq_np)
    xs = cp.asarray(xs_np)
    xa = cp.asarray((xq_np.astype(np.int32).reshape(-1, 32).sum(1)).astype(np.int32))
    y = cp.zeros(rows, cp.float32)
    K.mv4k(ty, w, rows, cols, xq, xs, xa, y)
    return cp.asnumpy(y)


def q8_input(cols):
    xq = rng.integers(-127, 128, cols, dtype=np.int16).astype(np.int8)
    xs = (rng.standard_normal(cols // 32).astype(np.float32) * 0.01 + 0.02)
    xf = xq.astype(np.float32) * np.repeat(xs, 32)
    return xq, xs, xf


ok = True


def check(name, got, ref, tol=3e-3):
    global ok
    rel = np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-12)
    good = rel <= tol
    ok = ok and good
    print("%-28s rel %.3e  %s" % (name, rel, "ok" if good else "FAIL (tol %.1e)" % tol), flush=True)


# ---------------- IQ4_NL ----------------
rows, cols = 6, 512
nb = cols // 32
w = np.zeros((rows, nb * 18), np.uint8)
ref = np.zeros((rows, cols), np.float32)
for r in range(rows):
    for b in range(nb):
        d = np.float16(rng.uniform(0.01, 0.05))
        qs = rng.integers(0, 256, 16, dtype=np.uint8)
        blk = np.concatenate([np.frombuffer(np.float16(d).tobytes(), np.uint8), qs])
        w[r, b * 18:(b + 1) * 18] = blk
        vals = np.concatenate([Q.IQ4_LEVELS[qs & 15], Q.IQ4_LEVELS[qs >> 4]]) * float(d)
        ref[r, b * 32:(b + 1) * 32] = vals
xq, xs, xf = q8_input(cols)
got = gpu_mv(20, w.reshape(-1), rows, cols, xq, xs)
check("IQ4_NL GPU dot", got, ref @ xf, 5e-3)
py = np.stack([Q.decode(Q.IQ4_NL, w[r].tobytes(), cols) for r in range(rows)])
check("IQ4_NL python decode", py, ref, 1e-6)

# ---------------- Q2_K ----------------
rows, cols = 4, 512
nsb = cols // 256
w = np.zeros((rows, nsb * 84), np.uint8)
ref = np.zeros((rows, cols), np.float32)
for r in range(rows):
    for s in range(nsb):
        scales = rng.integers(0, 256, 16, dtype=np.uint8)
        qs = rng.integers(0, 256, 64, dtype=np.uint8)
        d = np.float16(rng.uniform(0.005, 0.02))
        dmin = np.float16(rng.uniform(0.005, 0.02))
        blk = np.concatenate([scales, qs, np.frombuffer(np.float16(d).tobytes(), np.uint8),
                              np.frombuffer(np.float16(dmin).tobytes(), np.uint8)])
        w[r, s * 84:(s + 1) * 84] = blk
        # reference decode of this superblock
        base = s * 256
        for n in range(2):
            for g in range(4):
                for rr in range(2):
                    c = int(scales[n * 8 + g * 2 + rr])
                    sc = float(d) * (c & 15)
                    mn = float(dmin) * (c >> 4)
                    word = qs[n * 32 + rr * 16:n * 32 + rr * 16 + 16]
                    col0 = base + n * 128 + g * 32 + rr * 16
                    for k in range(4):
                        wv = int.from_bytes(word[4 * k:4 * k + 4], "little")
                        for bb in range(4):
                            q = (wv >> (2 * g + 8 * bb)) & 3
                            ref[r, col0 + 4 * k + bb] = sc * q - mn
xq, xs, xf = q8_input(cols)
got = gpu_mv(10, w.reshape(-1), rows, cols, xq, xs)
check("Q2_K GPU dot", got, ref @ xf, 5e-3)
py = np.stack([Q.decode(Q.Q2_K, w[r].tobytes(), cols) for r in range(rows)])
check("Q2_K python decode", py, ref, 1e-6)

print("ALL OK" if ok else "FAILURES", flush=True)
sys.exit(0 if ok else 1)
