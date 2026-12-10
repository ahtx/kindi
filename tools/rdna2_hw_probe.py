"""The card's core bits, measured: what gfx1031 actually is and what it can do.

Two halves. First the device's own properties through the HIP runtime (CU count,
wavefront width, clocks, cache sizes, bus width) - the numbers every tuning
decision should be made against. Then the ceilings that matter to this engine,
measured with the same stack the engines use:

  * device-to-device copy bandwidth (the expert-streaming ceiling)
  * host-to-device pageable and pinned (the promotion ceiling)
  * fp32 and fp16 FMA throughput
  * int8 dot throughput (the expert-kernel arithmetic)

Deliberately small buffers and short loops: this must never push the card into
an allocation that spills (that is what made the desktop sluggish).

  python tools/rdna2_hw_probe.py
"""
import ctypes
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_torch = None


def props():
    from kindi_hip import install
    install()
    import cupy as cp
    p = cp.cuda.runtime.getDeviceProperties(0)
    keys = ("name", "multiProcessorCount", "warpSize", "clockRate", "memoryClockRate",
            "memoryBusWidth", "l2CacheSize", "totalGlobalMem", "sharedMemPerBlock",
            "regsPerBlock", "maxThreadsPerBlock", "major", "minor")
    out = {}
    for k in keys:
        v = p.get(k)
        if isinstance(v, bytes):
            v = v.decode()
        out[k] = v
    return out


def bench(fn, iters=20, warm=5):
    for _ in range(warm):
        fn()
    _torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main():
    global _torch
    import torch
    _torch = torch
    pr = props()
    name = pr.get("name")
    wgp = int(pr.get("multiProcessorCount") or 0)
    wave = int(pr.get("warpSize") or 0)
    # HIP reports a gfx10 device's count in WORKGROUP PROCESSORS (one WGP = two
    # compute units), so 20 here is the 40 CUs the driver and Kraken print.
    clk_ghz = float(pr.get("clockRate") or 0) / 1e6          # clockRate is kHz
    mclk_ghz = float(pr.get("memoryClockRate") or 0) / 1e6
    bus = int(pr.get("memoryBusWidth") or 0)
    l2 = float(pr.get("l2CacheSize") or 0) / 2**20
    print("device            %s" % name)
    print("compute units     %d (%d WGP x 2)   wavefront %d" % (wgp * 2, wgp, wave))
    print("clocks            %.2f GHz core, %.2f GHz memory" % (clk_ghz, mclk_ghz))
    print("memory bus        %d bit" % bus)
    print("L2 cache          %.1f MB (plus Infinity Cache on this class)" % l2)
    print("total VRAM        %.1f GB" % (float(pr.get("totalGlobalMem") or 0) / 1e9))

    # ---- copies (the expert-streaming ceiling) ---------------------------
    n = 64 << 20                                            # 64 MiB
    src = torch.empty(n, dtype=torch.uint8, device="cuda")
    dst = torch.empty(n, dtype=torch.uint8, device="cuda")
    t = bench(lambda: dst.copy_(src, non_blocking=True))
    print("\ndevice to device  %.0f GB/s  (n=%d MiB)" % (n / t / 1e9, n >> 20))

    host = torch.empty(n, dtype=torch.uint8)                 # pageable
    t = bench(lambda: dst.copy_(host, non_blocking=True))
    print("host pageable     %.1f GB/s" % (n / t / 1e9))

    pinned = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    t = bench(lambda: dst.copy_(pinned, non_blocking=True))
    print("host pinned       %.1f GB/s" % (n / t / 1e9))

    # ---- arithmetic ceilings --------------------------------------------
    m = 2048
    a32 = torch.randn(m, m, device="cuda")
    b32 = torch.randn(m, m, device="cuda")
    t = bench(lambda: a32 @ b32, iters=20)
    print("\nfp32 GEMM         %.2f TFLOP/s" % (2 * m ** 3 / t / 1e12))

    a16 = a32.half()
    b16 = b32.half()
    t = bench(lambda: a16 @ b16, iters=20)
    print("fp16 GEMM         %.2f TFLOP/s" % (2 * m ** 3 / t / 1e12))

    # int8: rocBLAS on this card ships 4xi8 tensor-library kernels; measure the
    # element-wise integer dot that the expert kernels actually use instead,
    # since that is what the engine runs.
    x = torch.randint(-127, 127, (1 << 22,), dtype=torch.int8, device="cuda")
    y = torch.randint(-127, 127, (1 << 22,), dtype=torch.int8, device="cuda")
    xi = x.view(torch.int32).to(torch.int64)
    yi = y.view(torch.int32).to(torch.int64)
    t = bench(lambda: (xi * yi).sum(), iters=10)
    print("int8 dot (int32)  %.2f Gop/s   [%d MB read per pass]"
          % ((1 << 22) / t / 1e9, (1 << 22) >> 20))

    print("\ncore bits for kernels: %d CUs x %d lanes x 4 ALUs, wave%d, no WMMA"
          % (wgp * 2, wave, wave))


if __name__ == "__main__":
    main()
