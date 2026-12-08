"""Arc device probe: the card, its read bandwidth, and the K-quant matrix-vector kernels (correctness against numpy,
speed on the shapes of Qwen3.8-27B). python -m kindi.arc.probe [--quick]

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import sys
import time

import numpy as np

from kindi.arc import ze
from kindi.arc import kquant as KQ


def rand_raw(ty, rows, K, rng):
    nb = rows * K // 256
    b = rng.integers(0, 256, (nb, KQ.BLOCK[ty]), dtype=np.uint8)
    if ty == KQ.Q4_K:
        b[:, 0:2] = np.full(nb, 0.002, np.float16).view(np.uint8).reshape(nb, 2)
        b[:, 2:4] = np.full(nb, 0.001, np.float16).view(np.uint8).reshape(nb, 2)
    else:
        b[:, 208:210] = np.full(nb, 0.0005, np.float16).view(np.uint8).reshape(nb, 2)
        b[:, 192:208] = rng.integers(-64, 64, (nb, 16), dtype=np.int8).view(np.uint8)
    return b.tobytes()


def timed(dev, fn, reps):
    g = dev.graph()
    for _ in range(reps):
        fn(g.cl)
    g.end()
    g.run()
    t = time.perf_counter()
    g.run()
    return (time.perf_counter() - t) / reps


def main(argv):
    quick = "--quick" in argv
    dev = ze.Device()
    print("device %s id 0x%x EUs %d clock %d MHz max alloc %.1f GB" % (dev.name, dev.device_id, dev.eus,
                                                                     dev.clock_mhz, dev.max_alloc / 1e9))
    mod = dev.build(KQ.KQ_CL)
    rng = np.random.default_rng(1)

    # read bandwidth
    n = (1 if quick else 4) << 30
    buf = dev.alloc(n)
    dev.fill(buf, 1)
    out = dev.alloc(64)
    for wg in (256, 512):
        for groups in (dev.eus * 2, dev.eus * 8, dev.eus * 32):
            dt = timed(dev, lambda cl: mod.k_readbw.append(cl, (groups,), (wg,), [buf, np.int64(n // 16), out]), 5)
            print("readbw wg %d groups %d: %.1f GB/s" % (wg, groups, n / dt / 1e9))
    dev.free(buf)

    # correctness
    for ty, name in ((KQ.Q4_K, "Q4_K"), (KQ.Q6_K, "Q6_K")):
        rows, K = 256, 5120
        raw = rand_raw(ty, rows, K, rng)
        W = KQ.dequant(ty, raw, rows, K)
        m = KQ.KMat(dev, ty, raw, rows, K)
        for nc in KQ.NCOLS:
            x = rng.standard_normal((nc, K)).astype(np.float32)
            xb = dev.to_dev(x)
            xq, xs = dev.alloc(nc * K), dev.alloc(nc * K // 256 * 4)
            y = dev.alloc(nc * rows * 4)
            mod.k_quant256(((nc * K // 256 + 3) // 4,), (64,), xb, nc * K // 256, xq, xs)
            m.append(dev.imm, nc, xq, xs, y)
            got = dev.download(y).reshape(nc, rows)
            q, s = KQ.quant256(x)
            gq = dev.download(xq, np.int8).reshape(nc, K)
            xd = (q.astype(np.float32).reshape(nc, -1, 256) * s[:, :, None]).reshape(nc, K)
            ref = xd.astype(np.float64) @ W.T.astype(np.float64)
            ex = x.astype(np.float64) @ W.T.astype(np.float64)
            e = np.abs(got - ref).max() / np.abs(ref).max()
            eq = np.abs(got - ex).max() / np.abs(ex).max()
            print("%s nc %d: quant match %s, rel err vs quantized-x ref %.2e, vs fp32-x %.2e %s" % (
                name, nc, bool((gq == q).all()), e, eq, "OK" if e < 1e-3 else "FAIL"))
            for b in (xb, xq, xs, y):
                dev.free(b)
        for b in m.p.values():
            dev.free(b)

    # prompt products (DPAS) against numpy and the GEMV
    for ty, name in ((KQ.Q4_K, "Q4_K"), (KQ.Q6_K, "Q6_K")):
        rows, K, T = 200, 5120, 70
        raw = rand_raw(ty, rows, K, rng)
        W = KQ.dequant(ty, raw, rows, K)
        m = KQ.KMat(dev, ty, raw, rows, K)
        Tp = (T + 31) // 32 * 32
        x = rng.standard_normal((T, K)).astype(np.float32)
        xb = dev.to_dev(x)
        xq, xs, sx = dev.alloc(Tp * K), dev.alloc(Tp * K // 256 * 4), dev.alloc(Tp * K // 32 * 4)
        y = dev.alloc(T * rows * 4)
        mod.k_quant256(((T * K // 256 + 3) // 4,), (64,), xb, T * K // 256, xq, xs)
        mod.k_sx32(((T * K // 32 + 255) // 256,), (256,), xq, T * K // 32, sx)
        k = mod.gemm_q4k if ty == KQ.Q4_K else mod.gemm_q6k
        w = [m.p["QS"], m.p["HD"]] if ty == KQ.Q4_K else [m.p["QL"], m.p["QH"], m.p["SC"], m.p["D"]]
        k(((rows + 15) // 16, (T + 255) // 256), (128,), *(w + [rows, K, xq, xs, sx, T, y, rows, 0]))
        got = dev.download(y).reshape(T, rows)
        q, s_ = KQ.quant256(x)
        xd = (q.astype(np.float32).reshape(T, -1, 256) * s_[:, :, None]).reshape(T, K)
        ref = xd.astype(np.float64) @ W.T.astype(np.float64)
        e = np.abs(got - ref).max() / np.abs(ref).max()
        print("%s gemm T %d: rel err vs quantized-x ref %.2e %s" % (name, T, e, "OK" if e < 1e-3 else "FAIL"))
        for b in list(m.p.values()) + [xb, xq, xs, sx, y]:
            dev.free(b)
    for ty, rows, K, name in ((KQ.Q4_K, 17408, 5120, "gate/up Q4_K"), (KQ.Q6_K, 5120, 17408, "down Q6_K"),
                              (KQ.Q4_K, 5120, 17408, "down Q4_K")):
        m = KQ.KMat(dev, ty, rand_raw(ty, rows, K, rng), rows, K)
        for T in (64, 256, 512):
            xq, xs, sx, y = dev.alloc(T * K), dev.alloc(T * K // 64), dev.alloc(T * K // 8), dev.alloc(4 * T * rows)
            dev.fill(xq, 1)
            dev.fill(xs, 0)
            dev.fill(sx, 0)
            k = mod.gemm_q4k if ty == KQ.Q4_K else mod.gemm_q6k
            w = [m.p["QS"], m.p["HD"]] if ty == KQ.Q4_K else [m.p["QL"], m.p["QH"], m.p["SC"], m.p["D"]]
            dt = timed(dev, lambda cl: k.append(cl, ((rows + 15) // 16, (T + 255) // 256), (128,),
                                                w + [rows, K, xq, xs, sx, T, y, rows, 0]), 5)
            print("gemm %-14s %5d x %5d T %3d: %8.1f us  %6.1f TOPS  %7.0f tok/s-equiv" % (
                name, rows, K, T, dt * 1e6, 2.0 * rows * K * T / dt / 1e12, T / dt))
            for b in (xq, xs, sx, y):
                dev.free(b)
        for b in m.p.values():
            dev.free(b)

    # bf16 prompt products against numpy (activations rounded to bf16 in the reference too)
    def bf16(a):
        u = np.ascontiguousarray(a, np.float32).view(np.uint32)
        u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        return u
    for ty, name in ((KQ.Q4_K, "Q4_K"), (KQ.Q6_K, "Q6_K")):
        rows, K, T = 200, 5120, 70
        raw = rand_raw(ty, rows, K, rng)
        W = KQ.dequant(ty, raw, rows, K)
        m = KQ.KMat(dev, ty, raw, rows, K)
        x = rng.standard_normal((T, K)).astype(np.float32)
        xb16 = bf16(x)
        xbd = dev.to_dev(xb16)
        y = dev.alloc(T * rows * 4)
        k = mod.gemmb_q4k if ty == KQ.Q4_K else mod.gemmb_q6k
        w = [m.p["QS"], m.p["HD"]] if ty == KQ.Q4_K else [m.p["QL"], m.p["QH"], m.p["SC"], m.p["D"]]
        k(((T + 63) // 64, (rows + 127) // 128), (128,), *(w + [rows, K, xbd, T, T, y, rows, 0]))
        got = dev.download(y).reshape(T, rows)
        xr = (xb16.astype(np.uint32) << 16).view(np.float32)
        ref = xr.astype(np.float64) @ W.T.astype(np.float64)
        e = np.abs(got - ref).max() / np.abs(ref).max()
        print("%s gemmb T %d: rel err vs bf16-x ref %.2e %s" % (name, T, e, "OK" if e < 1e-2 else "FAIL"))
        for b in list(m.p.values()) + [xbd, y]:
            dev.free(b)
    for ty, rows, K, name in ((KQ.Q4_K, 17408, 5120, "gate/up Q4_K"), (KQ.Q6_K, 5120, 17408, "down Q6_K"),
                              (KQ.Q4_K, 5120, 17408, "down Q4_K")):
        m = KQ.KMat(dev, ty, rand_raw(ty, rows, K, rng), rows, K)
        k = mod.gemmb_q4k if ty == KQ.Q4_K else mod.gemmb_q6k
        w = [m.p["QS"], m.p["HD"]] if ty == KQ.Q4_K else [m.p["QL"], m.p["QH"], m.p["SC"], m.p["D"]]
        for T in (64, 256, 512):
            xbd, y = dev.alloc(2 * T * K), dev.alloc(4 * T * rows)
            dev.fill(xbd, 0)
            dt = timed(dev, lambda cl: k.append(cl, ((T + 63) // 64, (rows + 127) // 128), (128,),
                                                w + [rows, K, xbd, T, T, y, rows, 0]), 5)
            print("gemmb %-14s %5d x %5d T %3d: %8.1f us  %6.1f TFLOPS  %7.0f tok/s-equiv" % (
                name, rows, K, T, dt * 1e6, 2.0 * rows * K * T / dt / 1e12, T / dt))
            dev.free(xbd)
            dev.free(y)
        for b in m.p.values():
            dev.free(b)
    if "--gemm" in argv:
        return

    # speed on the 27B shapes
    shapes = [(KQ.Q4_K, 17408, 5120, "ffn_gate/up Q4_K"), (KQ.Q6_K, 5120, 17408, "ffn_down Q6_K"),
              (KQ.Q4_K, 5120, 17408, "ffn_down Q4_K"), (KQ.Q4_K, 10240, 5120, "gdn qkv Q4_K"),
              (KQ.Q6_K, 248320 // (8 if quick else 1), 5120, "output Q6_K")]
    for ty, rows, K, name in shapes:
        m = KQ.KMat(dev, ty, rand_raw(ty, rows, K, rng), rows, K)
        xq, xs, y = dev.alloc(8 * K), dev.alloc(8 * K // 256 * 4), dev.alloc(8 * rows * 4)
        dev.fill(xq, 1)
        dev.fill(xs, 0)
        for nc in (1, 2, 4, 5, 8):
            for rpw in (2, 4, 8):
                dt = timed(dev, lambda cl: m.append(cl, nc, xq, xs, y, rows_per_wg=rpw), 20)
                print("%-18s %6d x %5d nc %d rpw %d: %8.1f us  %6.1f GB/s" % (name, rows, K, nc, rpw, dt * 1e6,
                                                                             m.nbytes / dt / 1e9))
        for b in list(m.p.values()) + [xq, xs, y]:
            dev.free(b)

    # eager launch cost
    m = KQ.KMat(dev, KQ.Q4_K, rand_raw(KQ.Q4_K, 64, 5120, rng), 64, 5120)
    xq, xs, y = dev.alloc(5120), dev.alloc(80), dev.alloc(256)
    t = time.perf_counter()
    for _ in range(200):
        m.append(dev.imm, 1, xq, xs, y)
    dev.sync()
    print("eager launch: %.1f us each" % ((time.perf_counter() - t) / 200 * 1e6))
    dt = timed(dev, lambda cl: m.append(cl, 1, xq, xs, y), 1000)
    print("graph launch of a tiny gemv: %.1f us each" % (dt * 1e6))


if __name__ == "__main__":
    main(sys.argv[1:])
