"""Is rocBLAS actually running the expert GEMM on this card, and what does the
expansion it needs cost?

The tagged rocBLAS presets list gfx1030, not gfx1031, so throughput alone is
not proof: a fallback (tensile reference kernel, or a CPU path) would also
return numbers. This checks the arithmetic against a float64 CPU reference and
checks that the FUSED gate+up call the experiment plans equals the two
separate ones - then times the two transfers the A/B has to count, packed
weights against the expanded fp16.

  python tools/rocblas_probe2.py
"""
import time

import numpy as np
import torch


def main():
    dev = "cuda"
    torch.manual_seed(0)
    print("device:", torch.cuda.get_device_name(0))
    print("rocblas:", torch.version.hip, "| hipblasLt:", torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)

    # ---- 1. does the GEMM compute the right thing? ------------------------
    # An expert-sized GEMM, checked against float64 on the host.
    fd, K, T = 1152, 2304, 64
    W = (torch.randn(2 * fd, K, device=dev, dtype=torch.float16) * 0.05)
    X = torch.randn(K, T, device=dev, dtype=torch.float16)
    Y = W @ X
    ref = (W.double().cpu() @ X.double().cpu()).float()
    err = (Y.cpu() - ref).abs()
    rel = (err / ref.abs().clamp_min(1e-3)).max().item()
    print("\nGEMM   [%d,%d]x[%d,%d]  max abs %.3e  max rel %.3e"
          % (2 * fd, K, K, T, err.max().item(), rel))

    # ---- 2. is the FUSED call the same as gate and up separately? --------
    Wg, Wu = W[:fd].contiguous(), W[fd:].contiguous()
    Yg, Yu = Wg @ X, Wu @ X
    same = torch.equal(torch.cat([Yg, Yu], 0), Y)
    diff = (torch.cat([Yg, Yu], 0) - Y).abs().max().item()
    print("fused gate+up == separate: %s (max |d| %.3e)" % (same, diff))

    # ---- 3. the two transfers the A/B must count -------------------------
    # Same shape on both sides, or the ratio means nothing: one expert's
    # gate+up at fd 1152 / K 2304 is 5.31M weights.
    n_w = 2 * (2 * fd) * K
    packed_mib = n_w * 4.5 / 8 / (1 << 20)      # Q4_K: 4.5 bits a weight
    fp16_mib = n_w * 2 / (1 << 20)
    print("\none expert gate+up (%d.1fM weights): packed Q4_K %.2f MiB, "
          "expanded fp16 %.2f MiB (%.2fx)"
          % (n_w / 1e6, packed_mib, fp16_mib, fp16_mib / packed_mib))
    for mib in (packed_mib, fp16_mib):
        src = torch.zeros(int(mib * (1 << 20)) // 2, dtype=torch.float16, pin_memory=True)
        dst = torch.empty_like(src, device=dev)
        for _ in range(5):
            dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 200
        for _ in range(n):
            dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n
        print("  H2D %8.3f MiB  %7.3f ms  %6.2f GB/s" % (mib, 1e3 * dt, mib / 1024 / dt))

    # ---- 4. the per-layer arithmetic for a 1024-token chunk --------------
    print("\nper-layer MoE, 1024-token chunk, Qwen3.5 shape (fd 512, K 2048):")
    n_exp = 256
    Wq = torch.randn(1024, 2048, device=dev, dtype=torch.float16)
    for rows in (32, 64, 128):
        Xq = torch.randn(2048, rows, device=dev, dtype=torch.float16)
        for _ in range(10):
            Wq @ Xq
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            Wq @ Xq
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 50
        print("  %3d distinct experts x T=%-4d : %7.2f ms  (%.1f tok/s ceiling)"
              % (n_exp, rows, 1e3 * dt * n_exp, 1024 / (dt * n_exp)))


if __name__ == "__main__":
    main()
