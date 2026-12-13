"""Tests of the Inkling 2 Mini kernels (kindi/arc/inkling.cl, ikattn.cl) against numpy (kindi/arc/inkling_ref.py):

  python -m kindi.arc.iktest --make DIR            (no card: random inputs and references -> DIR/ik.npz)
  python -m kindi.arc.iktest --data DIR [--fake]   (the card, or the fake device; exit 1 on a FAIL)

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from kindi.arc import inkling as I
from kindi.arc import inkling_ref as R

fails = []


def check(name, got, want, tol, **kw):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    e = float(np.abs(got - want).max() / (np.abs(want).max() + 1e-30))
    ok = bool(np.isfinite(got).all()) and e < tol
    print(json.dumps(dict(test=name, rel_err=float("%.3g" % e), tol=tol, ok=ok, **kw)), flush=True)
    if not ok:
        fails.append(name)


def q32(x):
    """the int8 / 32 activations: (q int8, s fp32 [n / 32]) and their float64 values"""
    b = np.asarray(x, np.float32).reshape(-1, 32)
    am = np.abs(b).max(1)
    sc = (am / np.float32(127)).astype(np.float16).astype(np.float32)
    with np.errstate(divide="ignore"):
        inv = np.where(sc != 0, np.float32(1) / (am / np.float32(127)), 0).astype(np.float32)
    q = np.rint(b * inv[:, None]).astype(np.int8)
    return q.reshape(np.shape(x)), sc, (q.astype(np.float64) * sc[:, None]).reshape(np.shape(x))


def card_x(cq, cs):
    """float64 values of the card's int8 / 32 activations"""
    return (np.asarray(cq, np.float64).reshape(-1, 32) * np.asarray(cs, np.float64)[:, None]).reshape(np.shape(cq))


def ties(x, cq, cs, name):
    """the card's codes and scales against numpy's; every code that differs must sit on a rounding tie: x / dx (with
    dx = amax / 127 in fp32, the unrounded scale both engines divide by) within 1e-4 of a half-integer"""
    x = np.asarray(x, np.float32).reshape(-1, 32)
    q, sc, _ = q32(x)
    q = q.reshape(-1, 32)
    cq = np.asarray(cq).reshape(-1, 32)
    am = np.abs(x).max(1)
    t = x.astype(np.float64) / (am / np.float32(127)).astype(np.float64)[:, None]
    d = cq != q
    dist = np.abs(np.abs(t - np.floor(t)) - 0.5)
    worst = float(dist[d].max()) if d.any() else 0.0
    ok = bool((np.asarray(cs) == sc).all()) and worst < 1e-4 and int(np.abs(cq.astype(int) - q.astype(int)).max()) <= 1
    print(json.dumps(dict(test=name + "_ties", ok=ok, codes=int(q.size), diff=int(d.sum()),
                          worst_tie_dist=float("%.3g" % worst), scale_diff=int((np.asarray(cs) != sc).sum()))),
          flush=True)
    if not ok:
        fails.append(name + "_ties")


def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def rand_blocks(rng, ty, n):
    if ty == R.Q8_0:
        b = rng.integers(0, 256, (n // 32, 34), dtype=np.uint8)
        b[:, :2] = rng.uniform(0.001, 0.02, n // 32).astype(np.float16).view(np.uint8).reshape(-1, 2)
    elif ty == R.NVFP4:
        b = rng.integers(0, 256, (n // 64, 36), dtype=np.uint8)
        b[:, :4] = rng.integers(0x30, 0x48, (n // 64, 4))            # moderate ue4m3 scales
    elif ty == R.Q5_K:
        b = rng.integers(0, 256, (n // 256, 176), dtype=np.uint8)
        b[:, 0:2] = rng.uniform(0.001, 0.01, n // 256).astype(np.float16).view(np.uint8).reshape(-1, 2)
        b[:, 2:4] = rng.uniform(0.0, 0.01, n // 256).astype(np.float16).view(np.uint8).reshape(-1, 2)
    return b.reshape(-1)


E, NU, T = 8, 8, 3


def make(d):
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(5)
    A = {}
    Dm = R.D
    # Q8_0 GEMV (T columns)
    w = rand_blocks(rng, R.Q8_0, 300 * Dm)
    x = rng.standard_normal((T, Dm)).astype(np.float32)
    A["q8_w"], A["q8_x"] = w, x
    A["q8_want"] = q32(x)[2] @ R.deq(R.Q8_0, w.tobytes(), 300 * Dm).reshape(300, Dm).astype(np.float64).T
    # experts: NVFP4 gate | up (2 FF x D), NVFP4 down (D x FF), Q5_K gate | up, Q8_0 down
    ids = np.stack([rng.choice(E, NU, replace=False) for _ in range(T)]).astype(np.int32).reshape(-1)
    A["ids"] = ids
    xe = rng.standard_normal((T, Dm)).astype(np.float32)
    xd = rng.standard_normal((T * NU, R.FF)).astype(np.float32)
    A["xe"], A["xd"] = xe, xd
    esc = rng.uniform(0.5, 2.0, E).astype(np.float32)
    A["esc"] = esc
    TP = 64                                   # a prompt chunk: tiles of pairs by expert, bf16 on the matrix units
    ids64 = np.stack([rng.choice(E, NU, replace=False) for _ in range(TP)]).astype(np.int32).reshape(-1)
    A["ids64"], A["xe64"] = ids64, rng.standard_normal((TP, Dm)).astype(np.float32)
    A["xd64"] = rng.standard_normal((TP * NU, R.FF)).astype(np.float32)
    for nm, ty, rows, K, xin, xr in (("nvgu", R.NVFP4, 2 * R.FF, Dm, xe, NU), ("nvdn", R.NVFP4, Dm, R.FF, xd, 1),
                                     ("q5gu", R.Q5_K, 2 * R.FF, Dm, xe, NU), ("q8dn", R.Q8_0, Dm, R.FF, xd, 1)):
        w = rand_blocks(rng, ty, E * rows * K)
        A[nm + "_w"] = w
        W = R.deq(ty, w.tobytes(), E * rows * K).reshape(E, rows, K).astype(np.float64)
        xq = q32(xin)[2]
        sc = esc if ty == R.NVFP4 else np.ones(E)
        A[nm + "_want"] = np.stack([sc[e] * (W[e] @ xq[p // xr]) for p, e in enumerate(ids)])
        Wb = bf16(W).astype(np.float64)
        xb = bf16(A["xe64"] if xr == NU else A["xd64"]).astype(np.float64)
        A[nm + "_want64"] = np.stack([sc[e] * (Wb[e] @ xb[p // xr]) for p, e in enumerate(ids64)])
    # conv (plain and with input-dependent taps)
    C, TT = R.GQA, 5
    xc = rng.standard_normal((TT, C)).astype(np.float32)
    wc = rng.standard_normal((C, 4)).astype(np.float32) * 0.3
    hs = rng.standard_normal((3, C)).astype(np.float32)
    dyn = rng.standard_normal((TT, C // R.HD, 4)).astype(np.float32) * 0.3
    A["c_x"], A["c_w"], A["c_h"], A["c_dyn"] = xc, wc, hs, dyn
    h1, h2 = hs.copy(), hs.copy()
    A["c_want"], A["c_hwant"] = R.conv(xc, wc, h1), h1
    A["cd_want"], A["cd_hwant"] = R.conv(xc, wc, h2, dyn), h2
    # mix (3 blocks + cur, 3 queries), router, situ
    blks = rng.standard_normal((3, T, Dm)).astype(np.float32)
    cur = rng.standard_normal((T, Dm)).astype(np.float32)
    qm = rng.standard_normal((3, Dm)).astype(np.float32)
    A["m_b"], A["m_cur"], A["m_q"] = blks, cur, qm
    A["m_want"] = R.mix(list(blks), cur, qm)                                 # [T, 3, D]
    lg = rng.standard_normal((T, R.NE)).astype(np.float32)
    bias = (rng.standard_normal(R.NE) * 0.1).astype(np.float32)
    A["r_lg"], A["r_bias"] = lg, bias
    pr = 1 / (1 + np.exp(-lg.astype(np.float64)))
    sel = np.argsort(-(pr + bias), axis=1, kind="stable")[:, :NU]
    wv = np.take_along_axis(pr, sel, 1)
    A["r_ids"], A["r_w"] = sel.astype(np.int32), wv * (R.EXPS / wv.sum(1, keepdims=True))
    gu = rng.standard_normal((T * NU, 2 * R.FF)).astype(np.float32) * 3
    A["s_gu"], A["s_want"] = gu, R.situ(gu[:, :R.FF].astype(np.float64), gu[:, R.FF:].astype(np.float64))
    # attention: one full-attention layer at positions 0 .. P-1 (cache prefilled from numpy), T queries at P
    P = 300
    Qx = rng.standard_normal((T, R.NH, R.HD)).astype(np.float32) * 3
    Rx = rng.standard_normal((T, R.NH, R.NREL)).astype(np.float32) * 3
    K0 = rng.standard_normal((P, R.NKV, R.HD)).astype(np.float16)
    V0 = rng.standard_normal((P, R.NKV, R.HD)).astype(np.float16)
    Kx = rng.standard_normal((T, R.NKV * R.HD)).astype(np.float32) * 3
    Vx = rng.standard_normal((T, R.NKV * R.HD)).astype(np.float32)
    sinks = rng.standard_normal((T, R.NH)).astype(np.float32)
    relb = rng.standard_normal((R.RELEXT, R.NREL)).astype(np.float32) * 0.1
    qclip = (1 + 0.1 * rng.standard_normal((R.NH, R.HD))).astype(np.float32)
    rclip = (1 + 0.1 * rng.standard_normal((R.NH, R.NREL))).astype(np.float32)
    G = rng.standard_normal((T, R.NH * R.HD)).astype(np.float32)
    for k_, v_ in dict(a_Q=Qx, a_R=Rx, a_K0=K0, a_V0=V0, a_Kx=Kx, a_Vx=Vx, a_sinks=sinks, a_relb=relb, a_qclip=qclip,
                       a_rclip=rclip, a_G=G).items():
        A[k_] = v_
    pos = P + np.arange(T)
    for full in (0, 1):
        Qc = R.clip(Qx, qclip, R.QKCLIP)
        Rc = R.clip(Rx, rclip, R.RELCLIP)
        if full:
            tau = 1.0 + R.LOGALPHA * np.log(np.maximum((pos + 1) / R.LOGFLOOR, 1.0))
            Qc, Rc = Qc * tau[:, None, None], Rc * tau[:, None, None]
        Kn = R.clip(Kx.reshape(T, R.NKV, R.HD), None, R.QKCLIP).astype(np.float16).astype(np.float64)
        Vn = R.rms(Vx.reshape(T, R.NKV, R.HD)).astype(np.float16).astype(np.float64)
        Kall = np.concatenate([K0.astype(np.float64), Kn])
        Vall = np.concatenate([V0.astype(np.float64), Vn])
        out = np.empty((T, R.NH, R.HD))
        for t in range(T):
            pq = pos[t]
            ks = 0 if full else max(0, pq - R.SWA + 1)
            for h in range(R.NH):
                kh = h // (R.NH // R.NKV)
                dist = np.minimum(pq - np.arange(ks, pq + 1), R.RELEXT)
                tab = np.concatenate([relb @ Rc[t, h], [0.0]]) - sinks[t, h]
                s = Kall[ks:pq + 1, kh] @ Qc[t, h] / np.sqrt(R.HD) + tab[dist]
                m = max(s.max(), 0.0)
                e = np.exp(s - m)
                out[t, h] = e @ Vall[ks:pq + 1, kh] / (e.sum() + np.exp(-m))
        A["a_want%d" % full] = out.reshape(T, -1) / (1 + np.exp(-G.astype(np.float64)))
    np.savez(os.path.join(d, "ik.npz"), **A)
    print("references in", d)


def run(d, fake=False):
    if fake:
        from kindi.arc import fakedev
        dev = fakedev.Device()
    else:
        from kindi.arc import ze
        dev = ze.Device()
    A = np.load(os.path.join(d, "ik.npz"))
    k, ka = dev.build(I.CL), dev.build(I.ACL, I.LRF)
    Dm = R.D

    def up(x):
        return dev.to_dev(np.ascontiguousarray(x))

    def go(fn, reps=10):
        g = dev.graph()
        fn(g.cl)
        g.end()
        g.run()
        t = time.perf_counter()
        for _ in range(reps):
            g.run()
        return round((time.perf_counter() - t) / reps * 1e6, 1)

    def dl(b, n, dt=np.float32):
        return dev.download(b, dt, n)

    # quant32 + Q8_0 GEMV
    x = A["q8_x"]
    xb, xq, xs, y = up(x), dev.alloc(T * Dm), dev.alloc(4 * T * Dm // 32), dev.alloc(4 * T * 300)
    m8 = I.Q8M(dev, A["q8_w"].tobytes(), 300, Dm, k)

    def q8(cl):
        k.ik_quant32.append(cl, ((T * Dm // 32 + 3) // 4,), (64,), [xb, T * Dm // 32, xq, xs])
        m8.append(cl, T, xq, xs, y, 300)
    us = go(q8)
    # (against numpy's quantization; then the codes and scales themselves, and strict on the card's own codes. moe-w7:
    # the codes all matched, the scales were fp32 (f2h2f did not round): now rounded in bits, rnd_f16)
    check("quant32+q80_T%d" % T, dl(y, T * 300).reshape(T, 300), A["q8_want"], 1e-5, us=us)
    cq, cs = dl(xq, T * Dm, np.int8).reshape(T, Dm), dl(xs, T * Dm // 32)
    ties(x, cq, cs, "quant32_T%d" % T)
    W8 = R.deq(R.Q8_0, A["q8_w"].tobytes(), 300 * Dm).reshape(300, Dm).astype(np.float64)
    check("q80_T%d_cardq" % T, dl(y, T * 300).reshape(T, 300), card_x(cq, cs) @ W8.T, 1e-5)
    # experts
    ids = up(A["ids"])
    P = T * NU
    esc = up(A["esc"])
    xq_e, xs_e = dev.alloc(T * Dm), dev.alloc(4 * T * Dm // 32)
    xq_d, xs_d = dev.alloc(P * R.FF), dev.alloc(4 * P * R.FF // 32)
    k_ = k

    def quant(cl, src, n, q, s):
        k_.ik_quant32.append(cl, ((n // 32 + 3) // 4,), (64,), [src, n // 32, q, s])
    xe, xdd = up(A["xe"]), up(A["xd"])
    for nm, rows, K, xr in (("nvgu", 2 * R.FF, Dm, NU), ("nvdn", Dm, R.FF, 1), ("q5gu", 2 * R.FF, Dm, NU),
                            ("q8dn", Dm, R.FF, 1)):
        w = A[nm + "_w"]
        yb = dev.alloc(4 * P * rows)
        src, n, qq, ss = (xe, T * Dm, xq_e, xs_e) if xr == NU else (xdd, P * R.FF, xq_d, xs_d)
        if nm.startswith("nv"):
            b = w.reshape(-1, 36)
            sc, qb = up(b[:, :4]), up(b[:, 4:])

            def fn(cl):
                quant(cl, src, n, qq, ss)
                k.ik_nv_pairs.append(cl, ((rows + 3) // 4, P), (64,), [sc, qb, rows, K, ids, xr, esc, qq, ss, yb, rows])
        elif nm == "q5gu":
            wb = up(w)

            def fn(cl):
                quant(cl, src, n, qq, ss)
                k.ik_q5k_pairs.append(cl, ((rows + 3) // 4, P), (64,), [wb, rows, K, ids, xr, qq, ss, yb, rows])
        else:
            b = w.reshape(-1, 34)
            qs, dw = up(b[:, 2:]), up(b[:, :2])

            def fn(cl):
                quant(cl, src, n, qq, ss)
                k.ik_q80_pairs.append(cl, ((rows + 3) // 4, P), (64,), [qs, dw, rows, K, ids, xr, qq, ss, yb, rows])
        us = go(fn)
        got = dl(yb, P * rows).reshape(P, rows)
        check(nm, got, A[nm + "_want"], 1e-5, us=us)
        ty = {"nv": R.NVFP4, "q5": R.Q5_K, "q8": R.Q8_0}[nm[:2]]
        cq, cs = dl(qq, n, np.int8), dl(ss, n // 32)
        xin = card_x(cq, cs).reshape(-1, K)
        ties(A["xe"] if xr == NU else A["xd"], cq, cs, nm + "_x")
        W = R.deq(ty, w.tobytes(), E * rows * K).reshape(E, rows, K)
        scl = A["esc"] if nm.startswith("nv") else np.ones(E)
        want = np.stack([scl[e] * (W[e].astype(np.float64) @ xin[p_ // xr]) for p_, e in enumerate(A["ids"])])
        check(nm + "_cardq", got, want, 1e-5)
    # prompt chunks: tiles + gathered bf16 rows + the matrix units (references with bf16-rounded w and x)
    from kindi.arc.qwen35moe import BTE
    TPc = 64
    P64 = TPc * NU
    mt = (P64 + BTE - 1) // BTE + E
    ids64 = up(A["ids64"])
    plist, tiles = dev.alloc(4 * P64), dev.alloc(4 * (4 + 4 * mt))
    xg = dev.alloc(2 * P64 * Dm)
    for nm, rows, K, xr in (("nvgu", 2 * R.FF, Dm, NU), ("nvdn", Dm, R.FF, 1), ("q5gu", 2 * R.FF, Dm, NU),
                            ("q8dn", Dm, R.FF, 1)):
        w = A[nm + "_w"]
        xsrc = A["xe64"] if xr == NU else A["xd64"]
        xbb = up((bf16(xsrc).view(np.uint32) >> 16).astype(np.uint16))
        yb = dev.alloc(4 * P64 * rows)
        if nm.startswith("nv"):
            b = w.reshape(-1, 36)
            sc_, qb = up(b[:, :4]), up(b[:, 4:])
            wargs, kern = [sc_, qb], k.ik_gemmg_nv
        elif nm == "q5gu":
            wargs, kern = [up(w)], k.ik_gemmg_q5k
        else:
            b = w.reshape(-1, 34)
            wargs, kern = [up(b[:, 2:]), up(b[:, :2])], k.ik_gemmg_q80

        def fn(cl):
            k.k_moe_tiles.append(cl, (1,), (E,), [ids64, P64, E, plist, tiles])
            k.k_moe_gather.append(cl, (P64,), (128,), [plist, P64, xr, xbb, K, xg])
            kern.append(cl, (mt, (rows + 127) // 128), (128,), wargs + [rows, K, tiles, plist, xg, yb, rows] +
                        ([esc] if nm.startswith("nv") else []))
        us = go(fn)
        check(nm + "_gemmg_T%d" % TPc, dl(yb, P64 * rows).reshape(P64, rows), A[nm + "_want64"], 1e-4, us=us)
    # conv
    C, TT = R.GQA, 5
    for nm, dyn in (("c", None), ("cd", A["c_dyn"])):
        xc, hs = up(A["c_x"]), up(A["c_h"])
        g = dev.graph()
        k.ik_conv.append(g.cl, ((C + 255) // 256,), (256,), [xc, C, C, TT, up(A["c_w"]), hs,
                                                             up(dyn) if dyn is not None else None])
        g.end()
        g.run()
        check("conv_" + nm, dl(xc, TT * C).reshape(TT, C), A[nm + "_want"], 1e-5)
        check("conv_hist_" + nm, dl(hs, 3 * C).reshape(3, C), A[nm + "_hwant"], 1e-6)
    # mix (3 queries: out rows q * T + t)
    out = dev.alloc(4 * 3 * T * Dm)
    us = go(lambda cl: k.ik_mix.append(cl, (T,), (256,), [up(A["m_b"]), 3, T, up(A["m_cur"]), up(A["m_q"]), 3, R.EPS,
                                                         out, T, 1]))
    check("mix", dl(out, 3 * T * Dm).reshape(3, T, Dm).transpose(1, 0, 2), A["m_want"], 1e-5, us=us)
    # router, situ
    rid, rw = dev.alloc(4 * T * NU), dev.alloc(4 * T * NU)
    go(lambda cl: k.ik_route.append(cl, (T,), (R.NE,), [up(A["r_lg"]), up(A["r_bias"]), R.NE, NU, R.EXPS, rid, rw]))
    same = bool((dl(rid, T * NU, np.int32).reshape(T, NU) == A["r_ids"]).all())
    print(json.dumps(dict(test="route_ids", ok=same)), flush=True)
    if not same:
        fails.append("route_ids")
    check("route_w", dl(rw, T * NU).reshape(T, NU), A["r_w"], 1e-5)
    hb = dev.alloc(4 * P * R.FF)
    gu = up(A["s_gu"])
    go(lambda cl: k.ik_situ.append(cl, ((P * R.FF + 255) // 256,), (256,), [gu, R.FF, P, hb]))
    check("situ", dl(hb, P * R.FF).reshape(P, R.FF), A["s_want"], 1e-5)
    order = up(np.arange(P - 1, -1, -1, dtype=np.int32))
    converted, control, fused = [dev.alloc(2 * P * R.FF) for _ in range(3)]
    go(lambda cl: (k.ik_tobf16.append(cl, ((P * R.FF + 255) // 256,), (256,),
                                    [hb, np.int64(P * R.FF), converted]),
                   k.k_moe_gather.append(cl, (P,), (128,), [order, P, 1, converted, R.FF, control])))
    go(lambda cl: k.ik_situ_bf16_gather.append(cl, (P,), (128,), [gu, R.FF, order, fused]))
    same = np.array_equal(dl(control, P * R.FF, np.uint16), dl(fused, P * R.FF, np.uint16))
    print(json.dumps(dict(test="situ_bf16_gather", ok=same)), flush=True)
    if not same:
        fails.append("situ_bf16_gather")
    # attention (full and sliding-window layouts of the same keys: the window covers them all at P = 300)
    Pk = A["a_K0"].shape[0]
    prm = up(np.asarray([Pk] + [0] * T, np.int32))
    for full in (0, 1):
        cap = Pk + 64
        Kc = np.zeros((cap, R.NKV, R.HD), np.float16)
        Vc = np.zeros((cap, R.NKV, R.HD), np.float16)
        Kc[:Pk], Vc[:Pk] = A["a_K0"], A["a_V0"]
        kc, vc = up(Kc.view(np.uint16)), up(Vc.view(np.uint16))
        Q, Rr, att = up(A["a_Q"]), up(A["a_R"]), dev.alloc(4 * T * R.NH * R.HD)
        nsp = (cap + 255) // 256 if full else (R.SWA + 255) // 256
        part = dev.alloc(4 * T * R.NH * nsp * (R.HD + 2))
        g = dev.graph()
        ka.ik_prep.append(g.cl, (T, R.NH + R.NKV + 1), (R.HD,), [Q, up(A["a_Kx"]), R.GQA, up(A["a_Vx"]), R.GQA, Rr, up(A["a_qclip"]),
                                                up(A["a_rclip"]), full, prm, cap, kc, vc])
        ka.ik_attn.append(g.cl, (T * R.NH, nsp), (16,), [Q, Rr, up(A["a_sinks"]), up(A["a_relb"]), kc, vc, cap,
                                                         1 - full, prm, 256, nsp, part])
        ka.ik_attn_merge.append(g.cl, (T * R.NH,), (R.HD,), [part, nsp, up(A["a_G"]), att])
        g.end()
        g.run()
        check("attn_%s" % ("full" if full else "swa"), dl(att, T * R.NH * R.HD).reshape(T, -1), A["a_want%d" % full],
              2e-3)
        # the prompt-chunk kernel (8 queries per sub-group, splits of 1,024) on the same cache and the prepared Q / R
        nsp2 = (cap + 1023) // 1024 if full else 2
        part2 = dev.alloc(4 * T * R.NH * nsp2 * (R.HD + 2))
        att2 = dev.alloc(4 * T * R.NH * R.HD)
        g = dev.graph()
        ka.ik_attn_pf.append(g.cl, ((T + 7) // 8 * R.NH, nsp2), (16,), [Q, Rr, up(A["a_sinks"]), up(A["a_relb"]), kc, vc,
                                                                         cap, 1 - full, prm, T, 1024, nsp2, part2])
        ka.ik_attn_merge.append(g.cl, (T * R.NH,), (R.HD,), [part2, nsp2, up(A["a_G"]), att2])
        g.end()
        g.run()
        check("attn_pf_%s" % ("full" if full else "swa"), dl(att2, T * R.NH * R.HD).reshape(T, -1),
              A["a_want%d" % full], 2e-3)
    print("IKTEST %s (%d fails: %s)" % ("PASS" if not fails else "FAIL", len(fails), fails), flush=True)
    return 0 if not fails else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--make")
    ap.add_argument("--data")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args(argv)
    if a.make:
        make(a.make)
        return 0
    if a.data:
        return run(a.data, a.fake)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
