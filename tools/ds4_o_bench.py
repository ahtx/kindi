"""P2-2 slice test: what does the DS4 o-projection cost at T=1, and what could
batching it over the chunk save?

`verify()` runs the o-projection per token: 8 `gemmT8B` over the 1024x4096
`attn_output_a` groups plus one over the 4096x8192 `attn_output_b`, i.e. 9
launches x 43 layers = 387 launches per token. This measures that exact launch
sequence with the real kernels and Q8_0 weight layout, at T=1 and at T=160
(contiguous per group, the optimistic batched case), and separates submission
time (Python/ctypes) from GPU time.

Run: python tools/ds4_o_bench.py [--layers 43]
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kindi_hip import install  # noqa: E402

install()
import cupy as cp  # noqa: E402

from hip_moe.moe import Kernels  # noqa: E402

HA, COLS_A, GROUPS = 4096, 8192, 8      # attn_output_a: [4096, 8192] = 8 x (1024, 4096)
ROWS_A = HA // GROUPS
ROWS_B, COLS_B = 4096, 8192             # attn_output_b: [4096, 8192]
NB_A, NB_B = COLS_A // 32, COLS_B // 32


def q8_bytes(rows, nb):
    return rows * nb * 34


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=43)
    ap.add_argument("--chunk", type=int, default=160)
    a = ap.parse_args()
    K = Kernels()

    wa = cp.zeros(q8_bytes(HA, NB_A), cp.uint8)          # all 8 groups back to back
    wb = cp.zeros(q8_bytes(ROWS_B, NB_B), cp.uint8)
    row_a = q8_bytes(ROWS_A, NB_A)                        # bytes per group

    def buffers(T):
        return dict(
            xq=cp.zeros(T * COLS_A, cp.int8), xs=cp.ones(T * NB_A, cp.float32),
            oa=cp.zeros(T * GROUPS * 1024, cp.float32),
            qoa=cp.zeros(T * GROUPS * 1024, cp.int8), soa=cp.ones(T * 256, cp.float32),
            y=cp.zeros(T * ROWS_B, cp.float32))

    b1, bN = buffers(1), buffers(a.chunk)

    def layer(b, T):
        for gi in range(GROUPS):
            K.gemmT8B(wa[gi * row_a:], 1024, 4096, b["xq"][gi * 4096:], b["xs"][gi * 128:],
                      b["oa"][gi * 1024:], T, 1024)
        K.gemmT8B(wb, ROWS_B, COLS_B, b["qoa"], b["soa"], b["y"], T, ROWS_B)

    # warm the kernels (compile + first launch) outside the measurement
    layer(b1, 1)
    cp.cuda.runtime.deviceSynchronize()
    layer(bN, a.chunk)
    cp.cuda.runtime.deviceSynchronize()

    def bench(b, T, layers):
        cp.cuda.runtime.deviceSynchronize()
        t0 = time.perf_counter()
        for _ in range(layers):
            layer(b, T)
        t_sub = time.perf_counter() - t0
        cp.cuda.runtime.deviceSynchronize()
        t_all = time.perf_counter() - t0
        return t_sub * 1e3, t_all * 1e3

    sub1, all1 = bench(b1, 1, a.layers)
    subN, allN = bench(bN, a.chunk, a.layers)
    launches = a.layers * (GROUPS + 1)
    print("o-projection: %d layers, %d launches/token" % (a.layers, GROUPS + 1))
    print("  T=1     submit %7.2f ms  gpu %7.2f ms  (%.2f us/launch submit)"
          % (sub1, all1, sub1 * 1e3 / launches))
    print("  T=%d   submit %7.2f ms  gpu %7.2f ms  -> %.3f ms/token"
          % (a.chunk, subN, allN, allN / a.chunk))
    print("  saving if perfectly batched: %.2f ms/token (of the 130 ms/token prefill)"
          % (all1 - allN / a.chunk))
    print("  share of the 130 ms/token prefill at T=1: %.1f%%" % (100.0 * all1 / 130.0))


if __name__ == "__main__":
    main()
