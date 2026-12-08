"""The bf16 prompt products (gemmb_q4k / gemmb_q6k) at several token tiles BT: correctness against numpy and speed
on the Qwen3.8-27B shapes. The inputs and references are made on another host (CPU) and copied over:
  python -m kindi.arc.gemmsweep --make DIR          (no card)
  python -m kindi.arc.gemmsweep --data DIR [--bt 64,96,128]

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import json
import os
import sys

import numpy as np

from kindi.arc import kquant as KQ
from kindi.arc.probe import rand_raw, timed


LRF = "-ze-opt-large-register-file"


def bt_options(bt, lrf=False):
    return ("" if not lrf else LRF) if bt == 64 else "-DBT=%d %s" % (bt, LRF)


def bf16(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


SHAPES = ((KQ.Q4_K, 17408, 5120, "gate/up Q4_K"), (KQ.Q6_K, 5120, 17408, "down Q6_K"),
          (KQ.Q4_K, 5120, 17408, "down Q4_K"), (KQ.Q4_K, 10240, 5120, "gdn qkv Q4_K"))
CHECK_T, CHECK_ROWS, CHECK_K = 300, 200, 5120


def make(d):
    """inputs and float64 references (no card): weights, bf16 activations, expected products"""
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(3)
    D = {}
    for ty, name in ((KQ.Q4_K, "Q4_K"), (KQ.Q6_K, "Q6_K")):
        raw = rand_raw(ty, CHECK_ROWS, CHECK_K, rng)
        W = KQ.dequant(ty, raw, CHECK_ROWS, CHECK_K)
        xb16 = bf16(rng.standard_normal((CHECK_T, CHECK_K)).astype(np.float32))
        D["c_%s_raw" % name] = np.frombuffer(raw, np.uint8)
        D["c_%s_x" % name] = xb16
        xf = rng.standard_normal((CHECK_T, CHECK_K)).astype(np.float32)
        q, qs = KQ.quant256(xf)
        D["c_%s_xq" % name], D["c_%s_xs" % name] = q, qs.astype(np.float32)
        D["c_%s_sx" % name] = q.reshape(CHECK_T, -1, 32).astype(np.int32).sum(-1).astype(np.int32)
        D["c_%s_wanti" % name] = (q.astype(np.float64).reshape(CHECK_T, -1, 256) * qs[:, :, None]).reshape(
            CHECK_T, CHECK_K) @ W.T.astype(np.float64)
        D["c_%s_want" % name] = (xb16.astype(np.uint32) << 16).view(np.float32).astype(np.float64) @ W.T.astype(
            np.float64)
    # bf16 x bf16 (gemm_bf16): W [256][5120] bf16 in the Wp layout [K / 2][R] words, x = the Q4_K check's activations
    Wf = rng.standard_normal((256, CHECK_K)).astype(np.float32) * 0.05
    Wb = bf16(Wf)
    D["bf_wp"] = np.ascontiguousarray((Wb[:, 0::2].astype(np.uint32) | (Wb[:, 1::2].astype(np.uint32) << 16)).T)
    xr = (D["c_Q4_K_x"].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    D["bf_want"] = xr @ (Wb.astype(np.uint32) << 16).view(np.float32).astype(np.float64).T
    for i, (ty, rows, K, name) in enumerate(SHAPES):
        D["t%d_raw" % i] = np.frombuffer(rand_raw(ty, rows, K, rng), np.uint8)
        xf = rng.standard_normal((512, K)).astype(np.float32)
        D["t%d_x" % i] = bf16(xf)
        q, qs = KQ.quant256(xf)
        D["t%d_xq" % i], D["t%d_xs" % i] = q, qs.astype(np.float32)
        D["t%d_sx" % i] = q.reshape(512, -1, 32).astype(np.int32).sum(-1).astype(np.int32)
    np.savez(os.path.join(d, "gemm.npz"), **D)
    print("made %s/gemm.npz" % d)


def main(argv):
    arg = lambda k, dflt=None: argv[argv.index(k) + 1] if k in argv else dflt        # noqa: E731
    if "--make" in argv:
        make(arg("--make"))
        return 0
    D = np.load(os.path.join(arg("--data", "."), "gemm.npz"))
    bts = [int(x) for x in arg("--bt", "64,96,128").split(",")]
    from kindi.arc import ze
    dev = ze.Device()
    fails = 0
    lrfs = [x == "1" for x in arg("--lrf", "0").split(",")]       # build with the large register file: 0, 1 or 0,1
    for bt, lrf in [(b, f) for b in bts for f in lrfs]:
        mod = dev.build(KQ.KQ_CL, bt_options(bt, lrf))
        for ty, name in ((KQ.Q4_K, "Q4_K"), (KQ.Q6_K, "Q6_K")):
            rows, K, T = CHECK_ROWS, CHECK_K, CHECK_T
            m = KQ.KMat(dev, ty, D["c_%s_raw" % name].tobytes(), rows, K)
            xbd, y = dev.to_dev(D["c_%s_x" % name]), dev.alloc(T * rows * 4)
            k = mod.gemmb_q4k if ty == KQ.Q4_K else mod.gemmb_q6k
            w = [m.p["QS"], m.p["HD"]] if ty == KQ.Q4_K else [m.p["QL"], m.p["QH"], m.p["SC"], m.p["D"]]
            k(((T + bt - 1) // bt, (rows + 127) // 128), (128,), *(w + [rows, K, xbd, T, T, y, rows, 0]))
            dev.sync()
            got = dev.download(y, np.float32, T * rows).reshape(T, rows)
            ref = D["c_%s_want" % name]
            e = float(np.abs(got - ref).max() / np.abs(ref).max())
            fails += not e < 1e-2
            print(json.dumps({"bt": bt, "lrf": lrf, "test": "gemmb_" + name, "T": T, "rel_err": float("%.3g" % e),
                              "ok": e < 1e-2}), flush=True)
            for b in list(m.p.values()) + [xbd, y]:
                dev.free(b)
        for i, (ty, rows, K, name) in enumerate(SHAPES):
            m = KQ.KMat(dev, ty, D["t%d_raw" % i].tobytes(), rows, K)
            k = mod.gemmb_q4k if ty == KQ.Q4_K else mod.gemmb_q6k
            w = [m.p["QS"], m.p["HD"]] if ty == KQ.Q4_K else [m.p["QL"], m.p["QH"], m.p["SC"], m.p["D"]]
            for T in (256, 512):
                xbd, y = dev.to_dev(D["t%d_x" % i][:T]), dev.alloc(4 * T * rows)
                dt = timed(dev, lambda cl: k.append(cl, ((T + bt - 1) // bt, (rows + 127) // 128), (128,),
                                                    w + [rows, K, xbd, T, T, y, rows, 0]), 5)
                print(json.dumps({"bt": bt, "lrf": lrf, "shape": name, "rows": rows, "K": K, "T": T, "us": round(dt * 1e6, 1),
                                  "tflops": round(2.0 * rows * K * T / dt / 1e12, 1)}), flush=True)
                dev.free(xbd)
                dev.free(y)
            for b in m.p.values():
                dev.free(b)
    if "--bf16" in argv:                                  # gemm_bf16: the dequantize-once products (large register file)
        mod = dev.build(KQ.KQ_CL, bt_options(64, True))
        R, K, T = 256, CHECK_K, CHECK_T
        wp, xbd, y = dev.to_dev(D["bf_wp"]), dev.to_dev(D["c_Q4_K_x"]), dev.alloc(4 * T * R)
        mod.gemm_bf16(((T + 63) // 64, (R + 255) // 256), (128,), wp, R, K, xbd, T, T, y, R, 0)
        dev.sync()
        got = dev.download(y, np.float32, T * R).reshape(T, R)
        e = float(np.abs(got - D["bf_want"]).max() / np.abs(D["bf_want"]).max())
        fails += not e < 1e-3
        print(json.dumps({"bf16": 1, "test": "gemm_bf16", "T": T, "rel_err": float("%.3g" % e), "ok": e < 1e-3}),
              flush=True)
        for x in (wp, xbd, y):
            dev.free(x)
        for i, (ty, rows, K, name) in enumerate(SHAPES):
            nw = rows * K // 2
            wp = dev.alloc(4 * nw)
            mod.k_fillbf(((nw + 255) // 256,), (256,), wp, np.int64(nw), i + 1)
            for T in (256, 512, 1024):
                xs_ = D["t%d_x" % i]
                xh = np.ascontiguousarray(np.tile(xs_, (T // 512 + 1, 1))[:T]) if T > 512 else xs_[:T]
                xbd, y = dev.to_dev(xh), dev.alloc(4 * T * rows)
                dt = timed(dev, lambda cl: mod.gemm_bf16.append(cl, ((T + 63) // 64, (rows + 255) // 256), (128,), [
                    wp, rows, K, xbd, T, T, y, rows, 0]), 5)
                print(json.dumps({"bf16": 1, "shape": name, "rows": rows, "K": K, "T": T, "us": round(dt * 1e6, 1),
                                  "tflops": round(2.0 * rows * K * T / dt / 1e12, 1)}), flush=True)
                dev.free(xbd)
                dev.free(y)
            dev.free(wp)
    if "--bk" in argv:                                    # gemmbk: gemmb with split-K (large register file)
        mod = dev.build(KQ.KQ_CL, bt_options(64, True))
        for i, (ty, rows, K, name) in enumerate(SHAPES):
            if rows > 8192:
                continue
            m = KQ.KMat(dev, ty, D["t%d_raw" % i].tobytes(), rows, K)
            k = mod.gemmbk_q4k if ty == KQ.Q4_K else mod.gemmbk_q6k
            w = [m.p["QS"], m.p["HD"]] if ty == KQ.Q4_K else [m.p["QL"], m.p["QH"], m.p["SC"], m.p["D"]]
            T = 256
            xbd, y = dev.to_dev(D["t%d_x" % i][:T]), dev.alloc(4 * T * rows)
            y1 = dev.alloc(4 * T * rows)
            mod.gemmb_q4k(((T + 63) // 64, (rows + 127) // 128), (128,), *(w + [rows, K, xbd, T, T, y1, rows, 0]))                 if ty == KQ.Q4_K else mod.gemmb_q6k(((T + 63) // 64, (rows + 127) // 128), (128,),
                                                    *(w + [rows, K, xbd, T, T, y1, rows, 0]))
            for ks in (2, 4):
                part = dev.alloc(4 * ks * T * rows)

                def launch(cl):
                    k.append(cl, ((T + 63) // 64, (rows + 127) // 128, ks), (128,), w + [rows, K, xbd, T, T, y, rows, 0,
                                                                                         part, None])
                    mod.k_ksum.append(cl, ((T * rows + 255) // 256,), (256,), [part, ks, T, rows, y, rows, 0])
                dt = timed(dev, launch, 5)
                dev.sync()
                a, b = dev.download(y, np.float32, T * rows), dev.download(y1, np.float32, T * rows)
                e = float(np.abs(a - b).max() / (np.abs(b).max() + 1e-30))
                fails += not e < 1e-4
                print(json.dumps({"bk": ks, "lrf": True, "shape": name, "rows": rows, "K": K, "T": T,
                                  "us": round(dt * 1e6, 1), "tflops": round(2.0 * rows * K * T / dt / 1e12, 1),
                                  "test": "gemmbk_vs_gemmb", "rel_err": float("%.3g" % e), "ok": e < 1e-4}),
                      flush=True)
                dev.free(part)
            for x in list(m.p.values()) + [xbd, y, y1]:
                dev.free(x)
    if "--ksfix" in argv:                                 # split-K summed in the product launch (KS_FIX) vs + k_ksum
        mod = dev.build(KQ.KQ_CL, bt_options(64, True))
        cnt = dev.alloc(4 * 8192)
        dev.fill(cnt, 0)
        for i, (ty, rows, K, name) in enumerate(SHAPES):
            if rows > 8192:
                continue
            m = KQ.KMat(dev, ty, D["t%d_raw" % i].tobytes(), rows, K)
            w = [m.p["QS"], m.p["HD"]] if ty == KQ.Q4_K else [m.p["QL"], m.p["QH"], m.p["SC"], m.p["D"]]
            T = 256
            xbd, y0, y1 = dev.to_dev(D["t%d_x" % i][:T]), dev.alloc(4 * T * rows), dev.alloc(4 * T * rows)
            for kern, ks, grid in (("gemmbk", 4, ((T + 63) // 64, (rows + 127) // 128, 4)),
                                   ("gemmd", 4, ((T + 255) // 256, (rows + 31) // 32, 4))):
                if kern == "gemmd" and ty != KQ.Q6_K:
                    continue
                k = getattr(mod, "%s_%s" % (kern, "q4k" if ty == KQ.Q4_K else "q6k"))
                part = dev.alloc(4 * ks * T * rows)
                res = {}
                for fx, y in ((0, y0), (1, y1)):
                    def launch(cl, fx=fx, y=y):
                        k.append(cl, grid, (128,), w + [rows, K, xbd, T, T, y, rows, 0, part, cnt if fx else None])
                        if not fx:
                            mod.k_ksum.append(cl, ((T * rows + 255) // 256,), (256,), [part, ks, T, rows, y, rows, 0])
                    res[fx] = timed(dev, launch, 8)       # 8 launches per graph, the graph run twice: counter reuse
                dev.sync()
                a, b = dev.download(y0, np.float32, T * rows), dev.download(y1, np.float32, T * rows)
                same = bool(np.array_equal(a.view(np.uint32), b.view(np.uint32)))
                left = int(np.count_nonzero(dev.download(cnt, np.int32, 8192)))
                fails += not (same and left == 0)
                print(json.dumps({"ksfix": 1, "kern": kern, "ks": ks, "shape": name, "rows": rows, "K": K, "T": T,
                                  "us_ksum": round(res[0] * 1e6, 1), "us_fused": round(res[1] * 1e6, 1),
                                  "bit_identical": same, "counters_left": left, "ok": same and left == 0}), flush=True)
                dev.free(part)
            for x in list(m.p.values()) + [xbd, y0, y1]:
                dev.free(x)
        dev.free(cnt)
    for lrf in (lrfs if "--gd" in argv else []):          # gemmd: one dequantization per 256-token tile
        mod = dev.build(KQ.KQ_CL, bt_options(64, lrf))
        for ty, name in ((KQ.Q4_K, "Q4_K"), (KQ.Q6_K, "Q6_K")):
            rows, K, T = CHECK_ROWS, CHECK_K, CHECK_T
            m = KQ.KMat(dev, ty, D["c_%s_raw" % name].tobytes(), rows, K)
            xbd, y = dev.to_dev(D["c_%s_x" % name]), dev.alloc(T * rows * 4)
            k = mod.gemmd_q4k if ty == KQ.Q4_K else mod.gemmd_q6k
            w = [m.p["QS"], m.p["HD"]] if ty == KQ.Q4_K else [m.p["QL"], m.p["QH"], m.p["SC"], m.p["D"]]
            for ks in (1, 4):
                part = dev.alloc(4 * ks * T * rows) if ks > 1 else None
                k(((T + 255) // 256, (rows + 31) // 32, ks), (128,), *(w + [rows, K, xbd, T, T, y, rows, 0, part, None]))
                if ks > 1:
                    mod.k_ksum(((T * rows + 255) // 256,), (256,), part, ks, T, rows, y, rows, 0)
                dev.sync()
                got = dev.download(y, np.float32, T * rows).reshape(T, rows)
                ref = D["c_%s_want" % name]
                e = float(np.abs(got - ref).max() / np.abs(ref).max())
                fails += not e < 1e-2
                print(json.dumps({"gd": 1, "lrf": lrf, "ks": ks, "test": "gemmd_" + name, "T": T,
                                  "rel_err": float("%.3g" % e), "ok": e < 1e-2}), flush=True)
                if part is not None:
                    dev.free(part)
            for x in list(m.p.values()) + [xbd, y]:
                dev.free(x)
        for i, (ty, rows, K, name) in enumerate(SHAPES):
            m = KQ.KMat(dev, ty, D["t%d_raw" % i].tobytes(), rows, K)
            k = mod.gemmd_q4k if ty == KQ.Q4_K else mod.gemmd_q6k
            w = [m.p["QS"], m.p["HD"]] if ty == KQ.Q4_K else [m.p["QL"], m.p["QH"], m.p["SC"], m.p["D"]]
            for T, ks in ((256, 1), (512, 1), (256, 2), (256, 4)):
                if ks > 1 and rows > 8192:
                    continue
                xbd, y = dev.to_dev(D["t%d_x" % i][:T]), dev.alloc(4 * T * rows)
                part = dev.alloc(4 * ks * T * rows) if ks > 1 else None

                def launch(cl):
                    k.append(cl, ((T + 255) // 256, (rows + 31) // 32, ks), (128,), w + [rows, K, xbd, T, T, y, rows, 0,
                                                                                         part, None])
                    if ks > 1:
                        mod.k_ksum.append(cl, ((T * rows + 255) // 256,), (256,), [part, ks, T, rows, y, rows, 0])
                dt = timed(dev, launch, 5)
                print(json.dumps({"gd": 1, "lrf": lrf, "ks": ks, "shape": name, "rows": rows, "K": K, "T": T,
                                  "us": round(dt * 1e6, 1), "tflops": round(2.0 * rows * K * T / dt / 1e12, 1)}),
                      flush=True)
                for x in (xbd, y) + ((part,) if part is not None else ()):
                    dev.free(x)
            for x in m.p.values():
                dev.free(x)
    for lrf in (lrfs if "--pb" in argv else []):          # gemmc: integer-built bf16 B (BT 64)
        mod = dev.build(KQ.KQ_CL, bt_options(64, lrf))

        def cargs(ty, m, xbd, st, T, y, rows, K):
            w = [m.p["QS"], m.p["HD"]] if ty == KQ.Q4_K else [m.p["QL"], m.p["QH"], m.p["SC"], m.p["D"]]
            return w + [rows, K, xbd, T, T, st, y, rows, 0]

        def sums(xbd, T, K, st, cl=None):
            n = T * (K // 16)
            if cl is None:
                mod.k_sum16(((n + 255) // 256,), (256,), xbd, T, K, T, st)
            else:
                mod.k_sum16.append(cl, ((n + 255) // 256,), (256,), [xbd, T, K, T, st])
        for ty, name in ((KQ.Q4_K, "Q4_K"), (KQ.Q6_K, "Q6_K")):
            rows, K, T = CHECK_ROWS, CHECK_K, CHECK_T
            m = KQ.KMat(dev, ty, D["c_%s_raw" % name].tobytes(), rows, K)
            xbd, y, st = dev.to_dev(D["c_%s_x" % name]), dev.alloc(T * rows * 4), dev.alloc(4 * (T * K // 16 + 64))
            sums(xbd, T, K, st)
            k = mod.gemmc_q4k if ty == KQ.Q4_K else mod.gemmc_q6k
            k(((T + 63) // 64, (rows + 127) // 128), (128,), *cargs(ty, m, xbd, st, T, y, rows, K))
            dev.sync()
            got = dev.download(y, np.float32, T * rows).reshape(T, rows)
            ref = D["c_%s_want" % name]
            e = float(np.abs(got - ref).max() / np.abs(ref).max())
            fails += not e < 1e-3
            print(json.dumps({"pb": "c", "lrf": lrf, "test": "gemmc_" + name, "T": T, "rel_err": float("%.3g" % e),
                              "ok": e < 1e-3}), flush=True)
            for x in list(m.p.values()) + [xbd, y, st]:
                dev.free(x)
        for i, (ty, rows, K, name) in enumerate(SHAPES):
            m = KQ.KMat(dev, ty, D["t%d_raw" % i].tobytes(), rows, K)
            k = mod.gemmc_q4k if ty == KQ.Q4_K else mod.gemmc_q6k
            for T in (256, 512):
                xbd, y = dev.to_dev(D["t%d_x" % i][:T]), dev.alloc(4 * T * rows)
                st = dev.alloc(4 * (T * K // 16 + 64))
                a = cargs(ty, m, xbd, st, T, y, rows, K)
                dt = timed(dev, lambda cl: (sums(xbd, T, K, st, cl), k.append(
                    cl, ((T + 63) // 64, (rows + 127) // 128), (128,), a)), 5)
                print(json.dumps({"pb": "c", "lrf": lrf, "shape": name, "rows": rows, "K": K, "T": T, "us": round(dt * 1e6, 1),
                                  "tflops": round(2.0 * rows * K * T / dt / 1e12, 1)}), flush=True)
                for x in (xbd, y, st):
                    dev.free(x)
            for x in m.p.values():
                dev.free(x)
    from kindi.arc.qwen35 import gi_options
    for gi in [int(x) for x in arg("--gi", "32,64").split(",") if x]:
        mod = dev.build(KQ.KQ_CL, gi_options(gi))
        loc = (16 * (256 // gi),)

        def args(ty, m, xq, xs, sx, T, y, rows, K):
            w = [m.p["QS"], m.p["HD"]] if ty == KQ.Q4_K else [m.p["QL"], m.p["QH"], m.p["SC"], m.p["D"]]
            return w + [rows, K, xq, T, xs, sx, T, y, rows, 0]
        for ty, name in ((KQ.Q4_K, "Q4_K"), (KQ.Q6_K, "Q6_K")):
            rows, K, T = CHECK_ROWS, CHECK_K, CHECK_T
            m = KQ.KMat(dev, ty, D["c_%s_raw" % name].tobytes(), rows, K)
            b = [dev.to_dev(D["c_%s_%s" % (name, v)]) for v in ("xq", "xs", "sx")]
            y = dev.alloc(T * rows * 4)
            k = mod.gemmi_q4k if ty == KQ.Q4_K else mod.gemmi_q6k
            k(((rows + 15) // 16, (T + 255) // 256), loc, *args(ty, m, b[0], b[1], b[2], T, y, rows, K))
            dev.sync()
            got = dev.download(y, np.float32, T * rows).reshape(T, rows)
            ref = D["c_%s_wanti" % name]
            e = float(np.abs(got - ref).max() / np.abs(ref).max())
            fails += not e < 1e-3
            print(json.dumps({"gi": gi, "test": "gemmi_" + name, "T": T, "rel_err": float("%.3g" % e),
                              "ok": e < 1e-3}), flush=True)
            for x in list(m.p.values()) + b + [y]:
                dev.free(x)
        for i, (ty, rows, K, name) in enumerate(SHAPES):
            m = KQ.KMat(dev, ty, D["t%d_raw" % i].tobytes(), rows, K)
            k = mod.gemmi_q4k if ty == KQ.Q4_K else mod.gemmi_q6k
            for T in (256, 512):
                b = [dev.to_dev(np.ascontiguousarray(D["t%d_%s" % (i, v)][:T])) for v in ("xq", "xs", "sx")]
                y = dev.alloc(4 * T * rows)
                a = args(ty, m, b[0], b[1], b[2], T, y, rows, K)
                dt = timed(dev, lambda cl: k.append(cl, ((rows + 15) // 16, (T + 255) // 256), loc, a), 5)
                print(json.dumps({"gi": gi, "shape": name, "rows": rows, "K": K, "T": T, "us": round(dt * 1e6, 1),
                                  "tops": round(2.0 * rows * K * T / dt / 1e12, 1)}), flush=True)
                for x in b + [y]:
                    dev.free(x)
            for x in m.p.values():
                dev.free(x)
    print("GEMMSWEEP %s" % ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
