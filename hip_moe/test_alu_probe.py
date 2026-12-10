"""Times hip_moe/alu_probe.cu on the card so instruction choices are numbers.

Run: python hip_moe/test_alu_probe.py          (needs the GPU)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "hip_moe"))

from kindi_hip import install  # noqa: E402
install()

import numpy as np  # noqa: E402
import cupy as cp  # noqa: E402

from hip_moe.moe import Kernels  # noqa: E402

L = Kernels(source="alu_probe.cu")


def A(*args):
    return tuple(np.int32(x) if isinstance(x, (int, np.integer))
                 else np.float32(x) if isinstance(x, float)
                 else x.data.ptr for x in args)


def timeit(fn, reps):
    fn()
    cp.cuda.Stream.null.synchronize()
    ev0, ev1 = cp.cuda.Event(), cp.cuda.Event()
    ev0.record()
    for _ in range(reps):
        fn()
    ev1.record()
    cp.cuda.Stream.null.synchronize()
    return cp.cuda.get_elapsed_time(ev0, ev1) / reps   # ms per launch


def main():
    rng = np.random.default_rng(7)
    # ---- integer dot: MAC throughput per instruction ----
    n = 65536
    a = cp.asarray(rng.integers(0, 2 ** 31, 2 * n, dtype=np.uint32))
    b = cp.asarray(rng.integers(0, 2 ** 31, 2 * n, dtype=np.uint32))
    S = cp.zeros(32, cp.int32)
    blocks, thr = 64, 256
    print("integer dot, grid sweep (threads=%d), equal iteration counts:" % thr)
    rows = []
    for blocks in (64, 256, 1024):
        for name, kernel, nn, macs in (("v_dot4c_i32_i8", "idot4", n, 4),
                                      ("v_dot8_i32_i4", "idot8", n, 8)):
            ms = timeit(lambda: L.fn(kernel)((blocks,), (thr,), A(a, b, nn, S)), 500)
            rows.append((blocks, name, ms, blocks * nn * macs / ms / 1e6))
    for blocks, name, ms, gm in rows:
        print("  blocks=%-5d %-16s %8.4f ms  %8.1f GMAC/s" % (blocks, name, ms, gm))
    d4 = dict((b, g) for b, nm, _, g in rows if nm == "v_dot4c_i32_i8")
    d8 = dict((b, g) for b, nm, _, g in rows if nm == "v_dot8_i32_i4")
    for b in d4:
        print("  dot8/dot4 at blocks=%-5d %.2fx per instruction" % (b, d8[b] / d4[b]))

    # ---- f16 GEMV variants ----
    rows_n, cols = 4096, 4096
    W = cp.asarray(rng.integers(0, 65535, rows_n * cols, dtype=np.uint16))
    X = rng.standard_normal(cols).astype(np.float32)
    X2 = cp.asarray(X).astype(cp.float16).view(cp.uint16)   # half2 pairs, once
    Yf = cp.zeros(rows_n, cp.float32)
    Yh = cp.zeros(rows_n, cp.uint16)
    dX = cp.asarray(X)
    print("f16 GEMV rows=%d cols=%d:" % (rows_n, cols))
    out = []
    for name, fn in (("base  (convert + f32 fma)", lambda: L.fn("f16mv_base")(
                         (rows_n,), (32,), A(W, rows_n, cols, dX, Yf))),
                     ("cvt2  (paired convert, f32 fma)", lambda: L.fn("f16mv_cvt2")(
                         (rows_n,), (32,), A(W, rows_n, cols, dX, Yf))),
                     ("h2    (__hfma2, f16 acc)", lambda: L.fn("f16mv_h2")(
                         (rows_n,), (32,), A(W, rows_n, cols, X2, Yh)))):
        ms = timeit(fn, 500)
        out.append((name, ms, rows_n * cols / ms / 1e6))
    for name, ms, gm in out:
        print("  %-32s %8.4f ms  %7.2f GMAC/s" % (name, ms, gm))
    print("  cvt2 vs base: %.2fx   h2 vs base: %.2fx"
          % (out[1][2] / out[0][2], out[2][2] / out[0][2]))


if __name__ == "__main__":
    main()
