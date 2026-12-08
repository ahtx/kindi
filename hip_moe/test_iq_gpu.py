"""Validate the new GPU IQ/Q3 row dots against the bit-exact CPU decoders on real GGUF rows."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from kindi.gguf import GGUF
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf")
WANT = {11: "Q3_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
        21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS"}

g = GGUF(P)
K = Kernels()
f = open(P, "rb")
seen = set()
rng = np.random.default_rng(3)
for name, ne, ty, off in g.tensors:
    if ty not in WANT or ty in seen:
        continue
    cols = int(ne[0])
    nb = Q.nbytes(ty, cols)
    f.seek(g.data_start + off)
    raw = f.read(nb)
    seen.add(ty)
    row = cp.asarray(np.frombuffer(raw, np.uint8))
    x = rng.standard_normal(cols).astype(np.float32)
    xq, xs, xa = K.q8(cp.asarray(x), cols)
    y = cp.zeros(1, cp.float32)
    K.mv4k(ty, row, 1, cols, xq, xs, xa, y)
    cp.cuda.runtime.deviceSynchronize()
    got = float(y[0])
    w = Q.decode(ty, raw, cols)
    xqh, xsh = cp.asnumpy(xq), cp.asnumpy(xs)
    ref = float(np.sum(xsh * np.sum(w.reshape(-1, 32) * xqh.reshape(-1, 32).astype(np.float32), axis=1)))
    rel = abs(got - ref) / (abs(ref) + 1e-6)
    print("%-8s %-36s cols=%d got=%.6f ref=%.6f rel=%.3e %s" % (
        WANT[ty], name[:36], cols, got, ref, rel, "OK" if rel < 2e-6 else "FAIL"))
f.close()
