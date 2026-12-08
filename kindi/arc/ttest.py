"""Card tests of the ternary kernels (kindi/arc/ternary.cl) against stored numpy references: gemv_ptq (nc 1 / 5),
gemm_ptq (T 300), k_had (both modes), k_embed_ptq, k_mm_f32, plus speed on the 27B shapes.
  python -m kindi.arc.ttest --make DIR      (no card: inputs + references)
  python -m kindi.arc.ttest --data DIR      (the card). Exit 1 on a FAIL.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import json
import os
import sys
import time

import numpy as np

fails = []
SHAPES = ((17408 * 2, 5120, "gate/up"), (5120, 17408, "down"), (16384, 5120, "gdn qkv+gate"))


def check(name, got, want, tol, **kw):
    e = float(np.abs(got - want).max() / (np.abs(want).max() + 1e-30))
    ok = bool(np.isfinite(got).all()) and e < tol
    print(json.dumps(dict(test=name, rel_err=float("%.3g" % e), tol=tol, ok=ok, **kw)), flush=True)
    if not ok:
        fails.append(name)


def rand_ptq(rng, rows, K):
    """valid PTQ1_0 bytes for random trits and scales"""
    nb = rows * K // 128
    t = rng.integers(0, 3, (nb, 128))
    raw = np.zeros((nb, 28), np.uint8)
    p5, p4 = 3 ** np.arange(4, -1, -1), 3 ** np.arange(3, -1, -1)
    for i in range(16):
        raw[:, i] = ((t[:, [16 * k + i for k in range(5)]] @ p5) * 256 + 242) // 243
    for i in range(8):
        raw[:, 16 + i] = ((t[:, [80 + 8 * k + i for k in range(5)]] @ p5) * 256 + 242) // 243
    for i in range(2):
        raw[:, 24 + i] = ((t[:, [120 + 2 * k + i for k in range(4)]] @ p4) * 256 + 80) // 81
    raw[:, 26:28] = (rng.uniform(0.005, 0.02, nb).astype(np.float16)).view(np.uint8).reshape(nb, 2)
    return raw


def dequant(raw, rows, K):
    from kindi.convert import trits_from_raw
    d = raw[:, 26:28].copy().view(np.float16).astype(np.float64)
    return ((trits_from_raw(raw).astype(np.float64) - 1) * d).reshape(rows, K)


def bf16(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def sylv(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def make(d):
    from kindi.arc.kquant import quant256
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(11)
    D = {}
    R, K = 300, 2048
    raw = rand_ptq(rng, R, K)
    W = dequant(raw, R, K)
    D["w"] = raw.reshape(-1)
    x = rng.standard_normal((300, K)).astype(np.float32)
    q, s = quant256(x[:5])
    D["xq"], D["xs"] = q, s.astype(np.float32)
    xd = (q.astype(np.float64).reshape(5, -1, 256) * s[:, :, None]).reshape(5, K)
    D["gemv_want"] = xd @ W.T
    xb = bf16(x)
    D["xb"] = xb
    D["gemm_want"] = (xb.astype(np.uint32) << 16).view(np.float32).astype(np.float64) @ W.T
    HB, n = 512, 2048
    sg = np.where(rng.random(n) < 0.5, -1.0, 1.0).astype(np.float32)
    D["sg"] = sg
    hx = rng.standard_normal((3, n)).astype(np.float32)
    D["hx"] = hx
    H = sylv(HB)
    pre, post = np.empty((3, n)), np.empty((3, n))
    for b in range(n // HB):
        sl = slice(b * HB, (b + 1) * HB)
        pre[:, sl] = (hx[:, sl] * sg[sl]) @ H.T / np.sqrt(HB)
        post[:, sl] = (hx[:, sl] @ H.T) / np.sqrt(HB) * sg[sl]
    D["had_pre"], D["had_post"] = pre, post
    ids = np.array([0, 7, 123, 299], np.int32)
    D["emb_ids"], D["emb_want"] = ids, W[ids]
    Wf = rng.standard_normal((96, K)).astype(np.float32)
    xbf = (xb[:7].astype(np.uint32) << 16).view(np.float32)
    D["wf"], D["mm_x"], D["mm_want"] = Wf, xbf, xbf.astype(np.float64) @ Wf.T.astype(np.float64)
    for i, (rows, k, _) in enumerate(SHAPES):
        D["t%d_w" % i] = rand_ptq(rng, rows, k).reshape(-1)
        D["t%d_x" % i] = bf16(rng.standard_normal((256, k)).astype(np.float32))
    np.savez(os.path.join(d, "ternary.npz"), **D)
    print("made %s/ternary.npz" % d)


def timed(dev, fn, reps=5):
    g = dev.graph()
    for _ in range(reps):
        fn(g.cl)
    g.end()
    g.run()
    dev.sync()
    t = time.perf_counter()
    g.run()
    dev.sync()
    return (time.perf_counter() - t) / reps


def run(d):
    from kindi.arc import ze
    from kindi.arc.bonsai import TER_CL
    D = np.load(os.path.join(d, "ternary.npz"))
    dev = ze.Device()
    m = dev.build(TER_CL, "-ze-opt-large-register-file")
    R, K = 300, 2048
    w = dev.to_dev(D["w"])
    xq, xs = dev.to_dev(D["xq"]), dev.to_dev(D["xs"])
    y = dev.alloc(4 * 300 * R)
    for kname in ("gemv_ptq", "gemv_ptq2"):
        for nc in (1, 5):
            getattr(m, kname)(((R + 3) // 4,), (64,), w, R, K, nc, xq, xs, y, R, 0)
            dev.sync()
            check(kname, dev.download(y, np.float32, nc * R).reshape(nc, R), D["gemv_want"][:nc], 1e-4, nc=nc)
    xb = dev.to_dev(D["xb"])
    st = dev.alloc(4 * (300 * K // 128 + 64))
    n = 300 * (K // 128)
    m.k_sum128(((n + 255) // 256,), (256,), xb, 300, K, 300, st)
    m.gemm_ptq(((300 + 63) // 64, (R + 127) // 128), (128,), w, R, K, xb, 300, 300, st, y, R, 0)
    dev.sync()
    check("gemm_ptq", dev.download(y, np.float32, 300 * R).reshape(300, R), D["gemm_want"], 1e-4, T=300)
    hx, sg = dev.to_dev(D["hx"]), dev.to_dev(D["sg"])
    hy = dev.alloc(D["hx"].nbytes)
    for post, key in ((0, "had_pre"), (1, "had_post")):
        m.k_had((2048 // 512, 3), (256,), hx, hy, 2048, sg, 512, post)
        dev.sync()
        check("k_had", dev.download(hy, np.float32, 3 * 2048).reshape(3, 2048), D[key], 1e-5, post=post)
    prm = dev.to_dev(np.concatenate([[0], D["emb_ids"]]).astype(np.int32))
    eo = dev.alloc(4 * 4 * K)
    m.k_embed_ptq((4,), (256,), w, K, prm, eo)
    dev.sync()
    check("k_embed_ptq", dev.download(eo, np.float32, 4 * K).reshape(4, K), D["emb_want"], 1e-6)
    wf, xf = dev.to_dev(D["wf"]), dev.to_dev(D["mm_x"])
    yb = dev.alloc(4 * 7 * 96)
    m.k_mm_f32(((96 * 7 + 3) // 4,), (64,), wf, 96, K, xf, K, 7, yb, 96)
    dev.sync()
    check("k_mm_f32", dev.download(yb, np.float32, 7 * 96).reshape(7, 96), D["mm_want"], 1e-5)
    for i, (rows, k, name) in enumerate(SHAPES):
        wt, xt = dev.to_dev(D["t%d_w" % i]), dev.to_dev(D["t%d_x" % i])
        yt, stt = dev.alloc(4 * 256 * rows), dev.alloc(4 * (256 * k // 128 + 64))
        q5, s5 = dev.alloc(5 * k), dev.alloc(4 * 5 * k // 256)
        dev.fill(q5, 1)
        dev.fill(s5, 0)
        n = 256 * (k // 128)
        dt = timed(dev, lambda cl: (
            m.k_sum128.append(cl, ((n + 255) // 256,), (256,), [xt, 256, k, 256, stt]),
            m.gemm_ptq.append(cl, ((256 + 63) // 64, (rows + 127) // 128), (128,), [wt, rows, k, xt, 256, 256, stt,
                                                                                  yt, rows, 0])))
        print(json.dumps({"time": "gemm_ptq", "shape": name, "rows": rows, "K": k, "T": 256, "us": round(dt * 1e6, 1),
                          "tflops": round(2.0 * rows * k * 256 / dt / 1e12, 1)}), flush=True)
        for kname in ("gemv_ptq", "gemv_ptq2"):
            for nc in (1, 3):
                dt = timed(dev, lambda cl: getattr(m, kname).append(cl, ((rows + 3) // 4,), (64,), [
                    wt, rows, k, nc, q5, s5, yt, rows, 0]))
                print(json.dumps({"time": kname, "shape": name, "nc": nc, "us": round(dt * 1e6, 1),
                                  "GBps": round(rows * k * 28 / 128 / dt / 1e9, 1)}), flush=True)
        for b in (wt, xt, yt, stt, q5, s5):
            dev.free(b)
    print("TTEST %s (%s)" % ("FAIL" if fails else "PASS", ", ".join(sorted(set(fails)))))
    return 1 if fails else 0


def main(argv):
    if "--make" in argv:
        make(argv[argv.index("--make") + 1])
        return 0
    return run(argv[argv.index("--data") + 1])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
