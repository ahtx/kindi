"""Time the T-batched MoE sub-kernels (gate_upT, q8, downT, combineT) at chunk size T.

Uses one layer's real expert weights from the xstore, a realistic pair list
(T tokens x top-6, union of distinct experts), and syncs around each kernel.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "hip_moe"))

import numpy as np
import torch

from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from dsv4_gpu_device import DevEngine
from kindi import deepseek4_ref as R

torch.set_grad_enabled(False)
H, FD, NE = 4096, 2048, 160


def sync():
    cp.cuda.Stream.null.synchronize()


def timeit(fn, reps=3):
    fn()
    sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def main():
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    e = DevEngine(os.environ["KINDI_DSV4_MODEL"], xstore_gb=28.0, maxpos=4096, verbose=False)
    K = e.K
    a = e.attrs_d(layer)
    p = "blk.%d." % layer

    # a realistic pair list: T tokens routed independently over the 160 experts
    rng = np.random.default_rng(7)
    pairs = []
    for t in range(T):
        ids = rng.choice(NE, 6, replace=False)
        w = rng.random(6).astype(np.float32)
        for k in range(6):
            pairs.append((int(ids[k]), t, float(w[k])))
    union = sorted(set(q[0] for q in pairs))
    rank = {x: i for i, x in enumerate(union)}
    pairs.sort(key=lambda q: rank[q[0]])
    npair = len(pairs)
    pslot = cp.asarray(np.array([rank[q[0]] for q in pairs], np.int32))
    ptok = cp.asarray(np.array([q[1] for q in pairs], np.int32))
    pwt = cp.asarray(np.array([q[2] for q in pairs], np.float32))

    x = rng.standard_normal((T, H)).astype(np.float32)
    xq = cp.zeros(T * H, cp.int8)
    xs = cp.zeros(T * H // 32, cp.float32)
    xa = cp.zeros(T * H // 32, cp.int32)
    K.q8_into(cp.asarray(x), T * H, xq, xs, xa)
    he = cp.zeros(npair * FD, cp.float32)
    hq = cp.zeros(npair * FD, cp.int8)
    hs = cp.zeros(npair * FD // 32, cp.float32)
    ha = cp.zeros(npair * FD // 32, cp.int32)
    parts = cp.zeros(npair * H, cp.float32)
    y = cp.zeros(T * H, cp.float32)

    t_up = timeit(lambda: e._upload_experts(layer, union), 1)
    wg, wu, wd, tyg, tyd, miss = e._upload_experts(layer, union)
    print("T=%d pairs=%d unique=%d ty=%d/%d  upload %.3f s (%.1f MB)"
          % (T, npair, len(union), tyg, tyd, t_up, len(union) * 6.8))

    t_gu = timeit(lambda: K.gate_upT(tyg, wg, wu, FD, H, xq, xs, xa, pslot, ptok, npair, he,
                                     limit=10.0))
    t_q8 = timeit(lambda: K.q8_into(he, npair * FD, hq, hs, ha))
    t_dn = timeit(lambda: K.downT(tyd, wd, H, FD, hq, hs, ha, pslot, npair, parts))
    t_cb = timeit(lambda: K.combineT(parts, pwt, ptok, npair, H, T, y))
    tot = t_gu + t_q8 + t_dn + t_cb
    print("gate_upT  %.4f s  (%.2f Gop/s)" % (t_gu, npair * 2 * FD * H / t_gu / 1e9))
    print("q8_into   %.4f s" % t_q8)
    print("downT     %.4f s  (%.2f Gop/s)" % (t_dn, npair * H * FD / t_dn / 1e9))
    print("combineT  %.4f s" % t_cb)
    print("sum       %.4f s  (%.3f s/token)" % (tot, tot / T))
    e.close()


if __name__ == "__main__":
    main()
