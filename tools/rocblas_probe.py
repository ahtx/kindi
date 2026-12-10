"""What rocBLAS gives this card for one expert's gate+up GEMM.

The proposal: stack gate and up into one [2*fd, K] fp16 matrix and call
rocblas_gemm_ex once per expert with (m, n, k) = (2*fd, T, K). This measures
that shape at the token counts the engines actually run - decode T=1..8,
prefill T=32..512 - plus the card's own large-GEMM ceiling, so the result can
be read as "fraction of what this GPU can do" rather than a bare number.

  python tools/rocblas_probe.py

Shapes are Inkling-2-Mini's routed expert (fd 1152 -> 2304 rows for the pair,
K 2304) and Qwen3.5-35B's (fd 512 -> 1024, K 2048); the -fd/--tokens flags
override.
"""
import argparse
import time

import torch


def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
    a = ap.parse_args()
    dt = torch.float16 if a.dtype == "fp16" else torch.bfloat16
    dev = "cuda"
    print("device:", torch.cuda.get_device_name(0))

    # the card's ceiling: one large square GEMM
    n = 4096
    A = torch.randn(n, n, device=dev, dtype=dt)
    B = torch.randn(n, n, device=dev, dtype=dt)
    t = bench(lambda: A @ B, iters=10, warmup=3)
    print("ceiling  %4d^3 %-4s  %8.2f ms  %7.2f TFLOP/s"
          % (n, a.dtype, 1e3 * t, 2 * n ** 3 / t / 1e12))

    # one expert's gate+up pair, stacked: [2*fd, K] x [K, T]
    for fd, K in ((1152, 2304), (512, 2048)):
        W = torch.randn(2 * fd, K, device=dev, dtype=dt)
        rows = []
        for T in (1, 4, 8, 32, 128, 512):
            X = torch.randn(K, T, device=dev, dtype=dt)
            t = bench(lambda: W @ X)
            flops = 2 * (2 * fd) * K * T
            rows.append((T, t, flops / t / 1e12))
        print("\nexpert gate+up  [%d, %d] x [%d, T]  (%s)"
              % (2 * fd, K, K, a.dtype))
        for T, t, tf in rows:
            print("  T=%-4d %8.3f ms  %6.2f TFLOP/s  (%5.2f us/token)"
                  % (T, 1e3 * t, tf, 1e6 * t / T))

    # the traffic side of the same choice, per expert per token
    print("\nbytes for one expert's gate+up pair:")
    for name, b in (("Q4_K", 108 * 1024), ("MXFP4", 102 * 1024),
                    ("FP16", 2 * 2 * 1152 * 2304), ("FP16 (Qwen shape)", 2 * 1024 * 2048)):
        print("  %-18s %8.1f KiB" % (name, b / 1024.0))


if __name__ == "__main__":
    main()
