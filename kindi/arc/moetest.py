"""Tests of the Arc MoE kernels (kindi/arc/moe.cl) and of the qwen35moe engine's expert layout.

  python -m kindi.arc.moetest --make DIR          (no card: random weights, inputs and float64 references -> DIR)
  python -m kindi.arc.moetest --data DIR          (the card: runs the kernels on DIR's inputs and compares; exit 1
                                                   on a FAIL)
  python -m kindi.arc.moetest --sim MODEL.gguf [--layer N]
        (no card: the engine's stacked expert planes, read back the way the kernels address them, against the fp32
         reference's Model.moe on real weights; needs torch)

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from kindi.arc import kquant as KQ
from kindi.arc import qwen35moe as M

fails = []


def check(name, got, want, tol, **kw):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    e = float(np.abs(got - want).max() / (np.abs(want).max() + 1e-30))
    ok = bool(np.isfinite(got).all()) and e < tol
    print(json.dumps(dict(test=name, rel_err=float("%.3g" % e), tol=tol, ok=ok, **kw)), flush=True)
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------- random weights (valid fp16 scales)
def rand_raw(rng, ty, rows, K):
    nblk = rows * K // (32 if ty == M.Q8_0 else 256)
    bs = M.BLOCK8 if ty == M.Q8_0 else KQ.BLOCK[ty]
    b = rng.integers(0, 256, (nblk, bs), dtype=np.uint8)
    h = lambda lo, hi: rng.uniform(lo, hi, nblk).astype(np.float16).view(np.uint8).reshape(nblk, 2)  # noqa: E731
    if ty == KQ.Q4_K:
        b[:, 0:2], b[:, 2:4] = h(0.001, 0.01), h(0.0, 0.01)
    elif ty == KQ.Q6_K:
        b[:, 208:210] = h(0.001, 0.01)
    else:
        b[:, 0:2] = h(0.001, 0.02)
    return b.tobytes()


def deq(ty, raw, rows, K):
    return M.dequant8(raw, rows, K) if ty == M.Q8_0 else KQ.dequant(ty, raw, rows, K)


def xdeq(x):
    """the int8 activations as the kernels see them (float64)"""
    q, s = KQ.quant256(x)
    return (q.astype(np.float64).reshape(-1, 256) * s.reshape(-1, 1)).reshape(x.shape)


def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def topk_ref(lg, E, NU):
    p = np.exp(lg[:, :E] - lg[:, :E].max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    idx = np.argsort(-p, axis=1, kind="stable")[:, :NU]
    w = np.take_along_axis(p, idx, 1)
    return idx.astype(np.int32), (w / w.sum(1, keepdims=True)).astype(np.float32)


E, NU, H, FE = 16, 8, 2048, 512


def make(d):
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(11)
    A = {}
    # Q8_0 GEMV and the bf16 prompt product
    R, K = 300, 2048
    raw = rand_raw(rng, M.Q8_0, R, K)
    A["q80_raw"] = np.frombuffer(raw, np.uint8)
    W = deq(M.Q8_0, raw, R, K).astype(np.float64)
    for nc in (1, 2, 5, 8):
        x = rng.standard_normal((nc, K)).astype(np.float32)
        A["q80_x%d" % nc], A["q80_want%d" % nc] = x, xdeq(x) @ W.T
    x = rng.standard_normal((70, K)).astype(np.float32)
    A["q80b_x"], A["q80b_want"] = x, bf16(x).astype(np.float64) @ bf16(W).astype(np.float64).T   # (the kernel rounds w too)
    # experts: gate | up Q4_K (K = H), down Q4_K and Q6_K (K = FE)
    for T in (1, 3, 5, 64):
        ids = np.stack([rng.choice(E, NU, replace=False) for _ in range(T)]).astype(np.int32)
        A["e%d_ids" % T] = ids
        A["e%d_x" % T] = rng.standard_normal((T, H)).astype(np.float32)
        A["e%d_xd" % T] = rng.standard_normal((T * NU, FE)).astype(np.float32)
    rg, ru = rand_raw(rng, KQ.Q4_K, FE * E, H), rand_raw(rng, KQ.Q4_K, FE * E, H)
    A["eg_raw"], A["eu_raw"] = np.frombuffer(rg, np.uint8), np.frombuffer(ru, np.uint8)
    Wg = deq(KQ.Q4_K, rg, FE * E, H).reshape(E, FE, H).astype(np.float64)
    Wu = deq(KQ.Q4_K, ru, FE * E, H).reshape(E, FE, H).astype(np.float64)
    for ty, nm in ((KQ.Q4_K, "d4"), (KQ.Q6_K, "d6")):
        rd = rand_raw(rng, ty, H * E, FE)
        A[nm + "_raw"] = np.frombuffer(rd, np.uint8)
        Wd = deq(ty, rd, H * E, FE).reshape(E, H, FE).astype(np.float64)
        for T in (1, 3, 5, 64):
            ids = A["e%d_ids" % T].reshape(-1)
            xd = (bf16 if T > 5 else xdeq)(A["e%d_xd" % T]).astype(np.float64)
            Wt = bf16(Wd).astype(np.float64) if T > 5 else Wd         # the prompt kernels round w to bf16 too
            A["%s_want%d" % (nm, T)] = np.stack([Wt[e] @ xd[p] for p, e in enumerate(ids)])
    for T in (1, 3, 5, 64):
        ids = A["e%d_ids" % T].reshape(-1)
        x = (bf16 if T > 5 else xdeq)(A["e%d_x" % T]).astype(np.float64)
        Gt, Ut = (bf16(Wg).astype(np.float64), bf16(Wu).astype(np.float64)) if T > 5 else (Wg, Wu)
        A["gu_want%d" % T] = np.stack([np.concatenate([Gt[e] @ x[p // NU], Ut[e] @ x[p // NU]])
                                       for p, e in enumerate(ids)])
    # Q8_0 experts (the A3B MTP head, kindi/arc/mtpq8.py): gate | up, GEMV (T 3) and the DPAS tiles (T 64)
    r8g, r8u = rand_raw(rng, M.Q8_0, FE * E, H), rand_raw(rng, M.Q8_0, FE * E, H)
    A["e8g_raw"], A["e8u_raw"] = np.frombuffer(r8g, np.uint8), np.frombuffer(r8u, np.uint8)
    W8g = deq(M.Q8_0, r8g, FE * E, H).reshape(E, FE, H).astype(np.float64)
    W8u = deq(M.Q8_0, r8u, FE * E, H).reshape(E, FE, H).astype(np.float64)
    for T in (3, 64):
        ids = A["e%d_ids" % T].reshape(-1)
        x = (bf16 if T > 5 else xdeq)(A["e%d_x" % T]).astype(np.float64)
        Gt, Ut = (bf16(W8g).astype(np.float64), bf16(W8u).astype(np.float64)) if T > 5 else (W8g, W8u)
        A["gu8_want%d" % T] = np.stack([np.concatenate([Gt[e] @ x[p // NU], Ut[e] @ x[p // NU]])
                                        for p, e in enumerate(ids)])
    # router (fp32 GEMV, E + 1 rows), top-k, combine
    LS = 257
    Wr = (rng.standard_normal((LS, H)) * 0.05).astype(np.float32)
    A["r_w"] = Wr
    for T in (1, 5, 64, 256):
        x = rng.standard_normal((T, H)).astype(np.float32)
        lg = x.astype(np.float64) @ Wr.T.astype(np.float64)
        ids, w = topk_ref(lg, 256, NU)
        A["r%d_x" % T], A["r%d_lg" % T], A["r%d_ids" % T], A["r%d_w" % T] = x, lg, ids, w
        ye = rng.standard_normal((T * NU, H)).astype(np.float32)
        ysh = rng.standard_normal((T, H)).astype(np.float32)
        h0 = rng.standard_normal((T, H)).astype(np.float32)
        A["c%d_ye" % T], A["c%d_ysh" % T], A["c%d_h" % T] = ye, ysh, h0
        sg = 1 / (1 + np.exp(-lg[:, 256]))
        A["c%d_want" % T] = h0 + (w[:, :, None] * ye.reshape(T, NU, H)).sum(1) + sg[:, None] * ysh
    np.savez(os.path.join(d, "moe.npz"), **A)
    print("references in", d)


# ---------------------------------------------------------------- the card
def run(d, fake=False):
    if fake:                                  # a dry run: launches checked against the kernel signatures, no card
        from kindi.arc import fakedev
        dev = fakedev.Device()
    else:
        from kindi.arc import ze
        dev = ze.Device()
    A = np.load(os.path.join(d, "moe.npz"))
    km = dev.build(M.MOE_CL)

    def up(x):
        return dev.to_dev(np.ascontiguousarray(x))

    def go(fn):
        g = dev.graph()
        fn(g.cl)
        g.end()
        g.run()
        t = time.perf_counter()
        for _ in range(20):
            g.run()
        return (time.perf_counter() - t) / 20 * 1e6

    # Q8_0
    R, K = 300, 2048
    m8 = M.Mat8(dev, M.Q8_0, [(A["q80_raw"].tobytes(), R)], K)
    for nc in (1, 2, 5, 8):
        q, s = KQ.quant256(A["q80_x%d" % nc])
        xq, xs, y = up(q), up(s.astype(np.float32)), dev.alloc(4 * nc * R)
        us = go(lambda cl: m8.append(cl, nc, xq, xs, y, R))
        check("gemv_q80_%d" % nc, dev.download(y, np.float32, nc * R).reshape(nc, R), A["q80_want%d" % nc], 1e-5,
              us=round(us, 1))
    x = A["q80b_x"]
    T = len(x)
    Tp = (T + 63) // 64 * 64
    xb = np.zeros((Tp, K), np.uint16)
    xb[:T] = bf16(x).view(np.uint32) >> 16
    xbd, y = up(xb), dev.alloc(4 * T * R)
    us = go(lambda cl: m8.gemmb(cl, T, xbd, y, R))
    check("gemmb_q80", dev.download(y, np.float32, T * R).reshape(T, R), A["q80b_want"], 1e-4, us=round(us, 1))
    # experts
    egu = M.ExpMat(dev, KQ.Q4_K, [A["eg_raw"].tobytes(), A["eu_raw"].tobytes()], FE, H, E)
    for nm, ty in (("d4", KQ.Q4_K), ("d6", KQ.Q6_K)):
        edn = M.ExpMat(dev, ty, [A[nm + "_raw"].tobytes()], H, FE, E)
        for T in (1, 3, 5):
            P = T * NU
            ids = up(A["e%d_ids" % T].reshape(-1))
            q, s = KQ.quant256(A["e%d_xd" % T])
            xq, xs, y = up(q), up(s.astype(np.float32)), dev.alloc(4 * P * H)
            us = go(lambda cl: edn.append(cl, P, ids, 1, xq, xs, y, H))
            check("moe_down_%s_T%d" % (nm, T), dev.download(y, np.float32, P * H).reshape(P, H),
                  A["%s_want%d" % (nm, T)], 1e-5, us=round(us, 1))
    for T in (1, 3, 5):
        P = T * NU
        ids = up(A["e%d_ids" % T].reshape(-1))
        q, s = KQ.quant256(A["e%d_x" % T])
        xq, xs, y = up(q), up(s.astype(np.float32)), dev.alloc(4 * P * 2 * FE)
        us = go(lambda cl: egu.append(cl, P, ids, NU, xq, xs, y, 2 * FE))
        check("moe_gu_q4k_T%d" % T, dev.download(y, np.float32, P * 2 * FE).reshape(P, 2 * FE), A["gu_want%d" % T],
              1e-5, us=round(us, 1))
    # prompt chunks: tiles of pairs by expert, bf16 products on the matrix units
    T = 64
    P = T * NU
    ids = up(A["e%d_ids" % T].reshape(-1))
    mt = (P + M.BTE - 1) // M.BTE + E
    plist, tiles = dev.alloc(4 * P), dev.alloc(4 * (4 + 4 * mt))
    g = dev.graph()
    km.k_moe_tiles.append(g.cl, (1,), (E,), [ids, P, E, plist, tiles])
    g.end()
    g.run()
    tl = dev.download(tiles, np.int32, 4 + 4 * mt)
    nt = int(tl[0])
    td = tl[4:4 + 4 * nt].reshape(nt, 4)
    pl = dev.download(plist, np.int32, P)
    want_ids = A["e%d_ids" % T].reshape(-1)
    ok = (sorted(pl.tolist()) == list(range(P)) and int(td[:, 2].sum()) == P and
          all((want_ids[pl[s0:s0 + n0]] == e0).all() and 0 < n0 <= M.BTE for e0, s0, n0, _ in td))
    print(json.dumps(dict(test="moe_tiles_T%d" % T, ok=bool(ok), tiles=nt)), flush=True)
    if not ok:
        fails.append("moe_tiles")

    def tobf(x):
        return up((bf16(x).view(np.uint32) >> 16).astype(np.uint16))
    xb, y = tobf(A["e%d_x" % T]), dev.alloc(4 * P * 2 * FE)
    us = go(lambda cl: egu.gemmb(cl, mt, tiles, plist, NU, xb, y, 2 * FE))
    check("moe_gemmb_gu_q4k_T%d" % T, dev.download(y, np.float32, P * 2 * FE).reshape(P, 2 * FE),
          A["gu_want%d" % T], 1e-4, us=round(us, 1))
    xbd = tobf(A["e%d_xd" % T])
    for nm, ty in (("d4", KQ.Q4_K), ("d6", KQ.Q6_K)):
        edn = M.ExpMat(dev, ty, [A[nm + "_raw"].tobytes()], H, FE, E)
        y = dev.alloc(4 * P * H)
        us = go(lambda cl: edn.gemmb(cl, mt, tiles, plist, 1, xbd, y, H))
        check("moe_gemmb_down_%s_T%d" % (nm, T), dev.download(y, np.float32, P * H).reshape(P, H),
              A["%s_want%d" % (nm, T)], 1e-4, us=round(us, 1))
    e8 = M.ExpMat(dev, M.Q8_0, [A["e8g_raw"].tobytes(), A["e8u_raw"].tobytes()], FE, H, E)
    y = dev.alloc(4 * P * 2 * FE)
    us = go(lambda cl: e8.gemmb(cl, mt, tiles, plist, NU, xb, y, 2 * FE))
    check("moe_gemmb_gu_q80_T64", dev.download(y, np.float32, P * 2 * FE).reshape(P, 2 * FE), A["gu8_want64"],
          1e-4, us=round(us, 1))
    # v2: the tile rows gathered (k_moe_gather), 2-D block reads (moe_gemmg_*): the same references
    xg = dev.alloc(2 * P * H)
    y4 = dev.alloc(4 * P * 2 * FE)

    def gu_g(cl, m=egu):
        km.k_moe_gather.append(cl, (P,), (128,), [plist, P, NU, xb, H, xg])
        m.gemmg(cl, mt, tiles, plist, xg, y4, 2 * FE)
    us = go(gu_g)
    check("moe_gemmg_gu_q4k_T64", dev.download(y4, np.float32, P * 2 * FE).reshape(P, 2 * FE), A["gu_want64"],
          1e-4, us=round(us, 1))
    us = go(lambda cl: gu_g(cl, e8))
    check("moe_gemmg_gu_q80_T64", dev.download(y4, np.float32, P * 2 * FE).reshape(P, 2 * FE), A["gu8_want64"],
          1e-4, us=round(us, 1))
    for nm, ty in (("d4", KQ.Q4_K), ("d6", KQ.Q6_K)):
        edn = M.ExpMat(dev, ty, [A[nm + "_raw"].tobytes()], H, FE, E)
        yd = dev.alloc(4 * P * H)

        def dn_g(cl):
            km.k_moe_gather.append(cl, (P,), (128,), [plist, P, 1, xbd, FE, xg])
            edn.gemmg(cl, mt, tiles, plist, xg, yd, H)
        us = go(dn_g)
        check("moe_gemmg_down_%s_T64" % nm, dev.download(yd, np.float32, P * H).reshape(P, H),
              A["%s_want64" % nm], 1e-4, us=round(us, 1))
    T = 3
    P3 = T * NU
    ids3 = up(A["e3_ids"].reshape(-1))
    q, s_ = KQ.quant256(A["e3_x"])
    xq, xs, y = up(q), up(s_.astype(np.float32)), dev.alloc(4 * P3 * 2 * FE)
    us = go(lambda cl: e8.append(cl, P3, ids3, NU, xq, xs, y, 2 * FE))
    check("moe_gu_q80_T3", dev.download(y, np.float32, P3 * 2 * FE).reshape(P3, 2 * FE), A["gu8_want3"], 1e-5,
          us=round(us, 1))
    # router, top-k, combine
    LS = 257
    wr = up(A["r_w"])
    for T in (1, 5, 64, 256):
        x, lg = up(A["r%d_x" % T]), dev.alloc(4 * T * LS)
        ids, wts = dev.alloc(4 * T * NU), dev.alloc(4 * T * NU)

        def rt(cl):
            km.k_gemv_f32.append(cl, ((LS + 3) // 4,), (64,), [wr, LS, H, x, T, lg, LS])
            km.k_topk.append(cl, (T,), (256,), [lg, LS, 256, NU, ids, wts])
        us = go(rt)
        lg1 = dev.download(lg, np.float32, T * LS).reshape(T, LS)
        check("router_T%d" % T, lg1, A["r%d_lg" % T], 1e-5, us=round(us, 1))
        us = go(lambda cl: km.k_gemv_f32t.append(cl, ((LS + 3) // 4, (T + 7) // 8), (64,), [wr, LS, H, x, T, lg, LS]))
        lg2 = dev.download(lg, np.float32, T * LS).reshape(T, LS)
        same = bool(np.array_equal(lg1, lg2))
        print(json.dumps(dict(test="router_t_T%d_same_bits" % T, ok=same, us=round(us, 1))), flush=True)
        if not same:
            fails.append("router_t_T%d" % T)
        us = go(lambda cl: km.k_gemv_f32r.append(cl, ((LS + 31) // 32, (T + 7) // 8), (64,), [wr, LS, H, x, T, lg, LS]))
        lg3 = dev.download(lg, np.float32, T * LS).reshape(T, LS)
        same = bool(np.array_equal(lg1, lg3))
        print(json.dumps(dict(test="router_r_T%d_same_bits" % T, ok=same, us=round(us, 1))), flush=True)
        if not same:
            fails.append("router_r_T%d" % T)
        gi = dev.download(ids, np.int32, T * NU).reshape(T, NU)
        same = bool((gi == A["r%d_ids" % T]).all())
        print(json.dumps(dict(test="topk_ids_T%d" % T, ok=same)), flush=True)
        if not same:
            fails.append("topk_ids_T%d" % T)
        check("topk_w_T%d" % T, dev.download(wts, np.float32, T * NU).reshape(T, NU), A["r%d_w" % T], 1e-5)
        ye, ysh, h = up(A["c%d_ye" % T]), up(A["c%d_ysh" % T]), up(A["c%d_h" % T])
        dev.upload(lg, A["r%d_lg" % T].astype(np.float32))
        dev.upload(wts, A["r%d_w" % T])
        g = dev.graph()
        km.k_moe_comb.append(g.cl, ((T * H + 255) // 256,), (256,), [ye, wts, NU, ysh, lg, LS, 256, H, T, h])
        g.end()
        g.run()
        check("moe_comb_T%d" % T, dev.download(h, np.float32, T * H).reshape(T, H), A["c%d_want" % T], 1e-5)
    print("MOETEST %s (%d fails: %s)" % ("PASS" if not fails else "FAIL", len(fails), fails), flush=True)
    return 0 if not fails else 1


# ---------------------------------------------------------------- the layout against the reference (no card)
class _HostDev(object):
    allocated = 0

    def to_dev(self, a):
        return a

    def build(self, *a, **k):
        return None


def expert_rows(m, ex):
    """expert ex's weights [R, K] fp32, read from the stacked planes at the kernels' offsets"""
    nbe = m.R * (m.K // 256)
    if m.ty == KQ.Q4_K:
        b = np.concatenate([m.p["HD"][ex * nbe * 16:(ex + 1) * nbe * 16].reshape(nbe, 16),
                            m.p["QS"][ex * nbe * 128:(ex + 1) * nbe * 128].reshape(nbe, 128)], 1)
    elif m.ty == KQ.Q6_K:
        b = np.concatenate([m.p["QL"][ex * nbe * 128:(ex + 1) * nbe * 128].reshape(nbe, 128),
                            m.p["QH"][ex * nbe * 64:(ex + 1) * nbe * 64].reshape(nbe, 64),
                            m.p["SC"][ex * nbe * 16:(ex + 1) * nbe * 16].reshape(nbe, 16),
                            m.p["D"][ex * nbe * 2:(ex + 1) * nbe * 2].reshape(nbe, 2)], 1)
    else:
        raise ValueError(m.ty)
    return KQ.dequant(m.ty, b.tobytes(), m.R, m.K)


def sim(path, layer):
    import torch
    from kindi.gguf import GGUF
    from kindi import qwen35moe_ref as RF
    g = GGUF(path)
    t = {n: (ne, ty, g.data_start + off) for n, ne, ty, off in g.tensors}
    mm = open(path, "rb")

    def raw(n):
        ne, ty, off = t[n]
        mm.seek(off)
        return mm.read(M.nbytes(ty, int(np.prod(ne))))
    p = "blk.%d." % layer
    kv = g.kv
    Ex, NUx, Hx = kv["qwen35moe.expert_count"], kv["qwen35moe.expert_used_count"], kv["qwen35moe.embedding_length"]
    FEx = kv["qwen35moe.expert_feed_forward_length"]
    hd = _HostDev()
    ng, nd = t[p + "ffn_gate_exps.weight"], t[p + "ffn_down_exps.weight"]
    egu = M.ExpMat(hd, ng[1], [raw(p + "ffn_gate_exps.weight"), raw(p + "ffn_up_exps.weight")], FEx, Hx, Ex)
    edn = M.ExpMat(hd, nd[1], [raw(p + "ffn_down_exps.weight")], Hx, FEx, Ex)
    ref = RF.Model(path)
    rng = np.random.default_rng(3)
    T = 4
    x = torch.from_numpy((rng.standard_normal((T, Hx)) * 0.3).astype(np.float32))
    want = ref.moe(layer, x).numpy().astype(np.float64)
    rw = np.frombuffer(raw(p + "ffn_gate_inp.weight"), np.float32).reshape(Ex, Hx)
    ids, w = topk_ref(x.numpy().astype(np.float64) @ rw.T.astype(np.float64), Ex, NUx)
    xd = xdeq(x.numpy())
    out = np.zeros((T, Hx))
    for tk in range(T):
        for s in range(NUx):
            e = ids[tk, s]
            gu = expert_rows(egu, e) @ xd[tk]
            a = gu[:FEx] / (1 + np.exp(-gu[:FEx])) * gu[FEx:]
            out[tk] += w[tk, s] * (expert_rows(edn, e) @ xdeq(a.astype(np.float32)[None])[0])
    W = ref.w
    xs = x.double()
    sh = (torch.nn.functional.silu(xs @ W.get(p + "ffn_gate_shexp.weight").T.double())
          * (xs @ W.get(p + "ffn_up_shexp.weight").T.double())) @ W.get(p + "ffn_down_shexp.weight").T.double()
    sg = torch.sigmoid(xs @ W.get(p + "ffn_gate_inp_shexp.weight").double())
    out += (sg[:, None] * sh).numpy()
    check("sim_moe_layer%d" % layer, out, want, 3e-2, types=[int(ng[1]), int(nd[1])])
    cos = float((out * want).sum() / np.sqrt((out * out).sum() * (want * want).sum()))
    print("cos %.6f" % cos)
    return 0 if not fails else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--make")
    ap.add_argument("--data")
    ap.add_argument("--sim")
    ap.add_argument("--layer", type=int, action="append")
    ap.add_argument("--fake", action="store_true", help="--data on kindi.arc.fakedev (no card)")
    a = ap.parse_args(argv)
    if a.make:
        make(a.make)
        return 0
    if a.data:
        return run(a.data, a.fake)
    if a.sim:
        rc = 0
        for layer in a.layer or [0]:
            rc |= sim(a.sim, layer)
        return rc
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
