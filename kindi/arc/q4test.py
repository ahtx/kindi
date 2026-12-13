"""Tests of the Qwen4 engine on Intel Arc (kindi/arc/qwen4.cl, kindi/arc/qwen4.py).

  python -m kindi.arc.q4test --card              (the card: every qwen4.cl kernel on random inputs against a float64
                                                  NumPy reference computed here; exit 1 on a FAIL)
  python -m kindi.arc.q4test --fake MODEL.gguf   (no card: loads the model on the fake device of kindi/arc/fakedev.py,
                                                  records every command list (decode T = 1 .. TMAX, prompt chunks,
                                                  dense and QSA) and runs the host side of prefill / forward)
  python -m kindi.arc.q4test --reftaps MODEL.gguf IDS OUT.npz   (no card: the fp32 reference's streams before every
                                                  layer, its last-row logits and greedy token, for token ids IDS =
                                                  a comma list or @file.json)
  python -m kindi.arc.q4test --taps MODEL.gguf REF.npz[,REF2.npz]  (the card: the engine's streams for the same ids
                                                  against the reference, layer by layer, the last-row logits and a
                                                  decode check)
  python -m kindi.arc.q4test --all MODEL.gguf REFS GATE.jsonl[,...] @DOC.json [CTX [READS]]  (the card, one load: --taps,
                                                  the token gate per file, decode speed, prompt reading at 2K-32K)

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import json
import math
import os
import sys
import time

import numpy as np

fails = []


def check(name, got, want, tol, **kw):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    e = float(np.abs(got - want).max() / (np.abs(want).max() + 1e-30))
    ok = bool(np.isfinite(got).all()) and e < tol
    print(json.dumps(dict(test=name, rel_err=float("%.3g" % e), tol=tol, ok=ok, **kw)), flush=True)
    if not ok:
        fails.append(name)
    return ok


def same(name, ok, **kw):
    print(json.dumps(dict(test=name, ok=bool(ok), **kw)), flush=True)
    if not ok:
        fails.append(name)


def bf16r(x):
    """x rounded to bf16 (nearest even), as float64"""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32).astype(np.float64)


def q256(x):
    """the int8 activations per 256 values as the kernels make them, dequantized (float64)"""
    from kindi.arc import kquant as KQ
    q, s = KQ.quant256(np.ascontiguousarray(x, np.float32))
    return (q.astype(np.float64).reshape(-1, 256) * s.astype(np.float64).reshape(-1, 1)).reshape(x.shape)


def rms(x, w, eps, group):
    s = x.shape
    y = x.reshape(*s[:-1], -1, group)
    y = y / np.sqrt((y * y).mean(-1, keepdims=True) + eps)
    return y.reshape(s) * w


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sig(x)


def rope(x, pos, RD, base):
    """NeoX rotation of the first RD dims of each head; x [T, heads, d], pos [T]"""
    half = RD // 2
    inv = 1.0 / (base ** (np.arange(0, RD, 2, dtype=np.float64) / RD))
    ang = (np.asarray(pos, np.float64)[:, None] * inv[None, :]).astype(np.float32).astype(np.float64)
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2, rest = x[..., :half], x[..., half:RD], x[..., RD:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s, rest], -1)


def rope_table(ctx, RD, base):
    inv = 1.0 / (base ** (np.arange(0, RD, 2, dtype=np.float64) / RD))
    ang = (np.arange(ctx, dtype=np.float64)[:, None] * inv[None, :]).astype(np.float32)
    return np.stack([np.cos(ang), np.sin(ang)], -1).astype(np.float32)


# ---------------------------------------------------------------- the card
def card():
    from kindi.arc import ze
    from kindi.arc import kquant as KQ
    from kindi.arc import qwen4 as Q4
    from kindi.arc import qwen35moe as M
    rng = np.random.default_rng(7)
    dev = ze.Device()
    k4 = dev.build(Q4.Q4_CL)
    k4l = dev.build(Q4.Q4_CL, Q4.LRF)
    kp = dev.build(Q4.QP_CL, Q4.LRF)
    kqb = dev.build(KQ.KQ_CL, "-ze-opt-large-register-file")
    f32 = np.float32
    up = lambda a: dev.to_dev(np.ascontiguousarray(a))   # noqa: E731
    dn = lambda b, n, dt=f32: dev.download(b, dt, n)     # noqa: E731

    def go(fn, reps=0):
        """run fn's launches once (the results checked); reps > 0: then reps more for the timing (only for launches
        that do not accumulate into their inputs)"""
        g = dev.graph()
        fn(g.cl)
        g.end()
        g.run()
        if not reps:
            return 0.0
        t = time.perf_counter()
        for _ in range(reps):
            g.run()
        return (time.perf_counter() - t) / reps * 1e6
    H, HC, LR, eps = 2048, 4, 256, 1e-6
    HCH = H * HC
    for T in (1, 3, 64):
        S = rng.standard_normal((T, HCH)).astype(f32) * 3
        w = (1 + 0.1 * rng.standard_normal(HCH)).astype(f32)
        Sd, wd = up(S), up(w)
        hn, xq, xs, xb = dev.alloc(4 * T * HCH), dev.alloc(T * HCH), dev.alloc(4 * T * HCH // 256), dev.alloc(2 * T * HCH)
        go(lambda cl: k4.k_hc_rms.append(cl, (T * HC,), (H // 16,), [Sd, wd, eps, H, HC, hn, xq, xs, xb]))
        want = rms(S.astype(np.float64), w, eps, H)
        check("hc_rms_T%d" % T, dn(hn, T * HCH).reshape(T, HCH), want, 1e-5)
        got_q = dn(xq, T * HCH, np.int8).astype(np.float64).reshape(-1, 256) * dn(xs, T * HCH // 256).reshape(-1, 1)
        check("hc_rms_q_T%d" % T, got_q.reshape(T, HCH), want, 1.2e-2)
        got_b = dn(xb, T * HCH, np.uint16).astype(np.uint32) << 16
        check("hc_rms_b_T%d" % T, got_b.view(np.float32).reshape(T, HCH), want, 8e-3)
        # mid: D [T][260] -> silu(v / HC) (xq / xs / xb [T][256]) and wr [T][4]
        DS = LR + HC
        D = rng.standard_normal((T, DS)).astype(f32) * 4
        Dd, wr = up(D), dev.alloc(4 * T * HC)
        go(lambda cl: k4.k_hc_mid.append(cl, ((T + 3) // 4,), (64,), [Dd, DS, LR, HC, T, xq, xs, xb, wr]))
        want = silu(D[:, :LR].astype(np.float64) / HC)
        got_q = dn(xq, T * LR, np.int8).astype(np.float64).reshape(-1, 256) * dn(xs, T * LR // 256).reshape(-1, 1)
        check("hc_mid_q_T%d" % T, got_q.reshape(T, LR), want, 1.2e-2)
        got_b = (dn(xb, T * LR, np.uint16).astype(np.uint32) << 16).view(np.float32)
        check("hc_mid_b_T%d" % T, got_b.reshape(T, LR), want, 8e-3)
        check("hc_mid_wr_T%d" % T, dn(wr, T * HC).reshape(T, HC), 2 * sig(D[:, LR:].astype(np.float64) / HC), 1e-5)
        # mix: x = mean_s sigmoid(U) hn
        U = rng.standard_normal((T, HCH)).astype(f32) * 2
        Hn = rng.standard_normal((T, HCH)).astype(f32)
        Ud, Hd = up(U), up(Hn)
        xf, yz = dev.alloc(4 * T * H), up(np.ones((T, H), f32))
        go(lambda cl: k4.k_hc_mix.append(cl, ((T * (H // 256) + 3) // 4,), (64,), [Ud, Hd, H, HC, T, xf, xq, xs, xb, yz]))
        want = (sig(U.astype(np.float64)) * Hn).reshape(T, HC, H).mean(1)
        check("hc_mix_T%d" % T, dn(xf, T * H).reshape(T, H), want, 1e-5)
        got_q = dn(xq, T * H, np.int8).astype(np.float64).reshape(-1, 256) * dn(xs, T * H // 256).reshape(-1, 1)
        check("hc_mix_q_T%d" % T, got_q.reshape(T, H), want, 1.2e-2)
        same("hc_mix_yz_T%d" % T, (dn(yz, T * H) == 0).all())
        # write: S += y * wr
        y = rng.standard_normal((T, H)).astype(f32)
        WR = rng.uniform(0, 2, (T, HC)).astype(f32)
        S2 = up(S)
        yd, wrd = up(y), up(WR)
        go(lambda cl: k4.k_hc_write.append(cl, ((T * HCH + 255) // 256,), (256,), [S2, yd, wrd, H, HC, T]))
        want = S + (y[:, None, :] * WR[:, :, None]).reshape(T, HCH)
        check("hc_write_T%d" % T, dn(S2, T * HCH).reshape(T, HCH), want, 1e-6)
        E = rng.standard_normal((T, H)).astype(f32)
        Ed, S3 = up(E), dev.alloc(4 * T * HCH)
        go(lambda cl: k4.k_hc_embed.append(cl, ((T * HCH + 255) // 256,), (256,), [Ed, H, HC, T, S3]))
        same("hc_embed_T%d" % T, (dn(S3, T * HCH).reshape(T, HCH) == np.tile(E, (1, HC))).all())

    # bf16 matrices: gemv (int8 activations) and gemm_bf16 (bf16 activations) through qwen4.MatBF
    for R, K in ((260, 8192), (8192, 256), (640, 2048), (64, 2048)):
        W = (rng.standard_normal((R, K)) * 0.05).astype(f32)
        Wb = (W.view(np.uint32) >> 16).astype(np.uint16)
        Wf = (Wb.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        m = Q4.MatBF(dev, [(Wb.tobytes(), R)], K, k4, kqb)
        for nc in (1, 2, 5):
            x = rng.standard_normal((nc, K)).astype(f32)
            q, s = KQ.quant256(x)
            xq_, xs_, y_ = up(q), up(s.astype(f32)), dev.alloc(4 * nc * R)
            us = go(lambda cl: m.append(cl, nc, xq_, xs_, y_, R), 20)
            check("gemv_bf16p_%dx%d_nc%d" % (R, K, nc), dn(y_, nc * R).reshape(nc, R), q256(x) @ Wf.T, 1e-5,
                  us=round(us, 1))
        for T in (64, 300):
            x = rng.standard_normal((T, K)).astype(f32)
            xb_ = up((x.view(np.uint32) >> 16).astype(np.uint16))
            y_ = dev.alloc(4 * T * R)
            us = go(lambda cl: m.gemmb(cl, T, xb_, y_, R), 5)
            xbf = ((x.view(np.uint32) >> 16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            check("gemm_bf16_%dx%d_T%d" % (R, K, T), dn(y_, T * R).reshape(T, R), xbf @ Wf.T, 1e-4, us=round(us, 1))

    # the precise products (qwen4p.cl): decode fp32 activations and prompt hi + lo against fp64, and against each other
    for R, K in ((260, 8192), (8192, 256), (640, 2048)):
        raw8 = bytearray(rng.integers(0, 256, (R * K // 32, 34), dtype=np.uint8).tobytes())
        b8 = np.frombuffer(raw8, np.uint8).reshape(-1, 34).copy()
        b8[:, 0:2] = rng.uniform(0.001, 0.02, len(b8)).astype(np.float16).view(np.uint8).reshape(-1, 2)
        W8 = M.dequant8(b8.tobytes(), R, K).astype(np.float64)
        m8 = Q4.Mat8P(dev, M.Q8_0, [(b8.tobytes(), R)], K)
        Wb = (rng.standard_normal((R, K)).astype(f32).view(np.uint32) >> 16).astype(np.uint16)
        Wbf = (Wb.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        mb = Q4.MatBF(dev, [(Wb.tobytes(), R)], K, k4, kqb)
        for nm, m, W in (("q80", m8, W8), ("bf16", mb, Wbf)):
            x = (rng.standard_normal((300, K)) * 2).astype(f32)
            xd = up(x)
            want = x.astype(np.float64) @ W.T
            for nc in (1, 5):
                y_ = dev.alloc(4 * nc * R)
                us = go(lambda cl: m.fgemv(kp, cl, nc, xd, y_, R), 10)
                g1 = dn(y_, nc * R).reshape(nc, R)
                check("gemvf_%s_%dx%d_nc%d" % (nm, R, K, nc), g1, want[:nc], 2e-6, us=round(us, 1))
            for T in (64, 300):
                y_ = dev.alloc(4 * T * R)
                us = go(lambda cl: m.pgemm(kp, cl, T, xd, y_, R), 5)
                g2 = dn(y_, T * R).reshape(T, R)
                check("gemmp_%s_%dx%d_T%d" % (nm, R, K, T), g2, want[:T], 2e-6, us=round(us, 1))
            check("gemmp_vs_gemvf_%s_%dx%d" % (nm, R, K), g2[:5], g1, 3e-6)   # (each about 1.4e-6 from fp64)
    D_ = rng.standard_normal((5, 260)).astype(f32) * 4
    Dd, mid, wr2 = up(D_), dev.alloc(4 * 5 * 256), dev.alloc(4 * 5 * 4)
    go(lambda cl: k4.k_hc_midf.append(cl, ((5 * 256 + 255) // 256,), (256,), [Dd, 260, 256, 4, 5, mid, wr2]))
    check("hc_midf", dn(mid, 5 * 256).reshape(5, 256), silu(D_[:, :256].astype(np.float64) / 4), 1e-6)
    check("hc_midf_wr", dn(wr2, 20).reshape(5, 4), 2 * sig(D_[:, 256:].astype(np.float64) / 4), 1e-6)

    # experts on float activations: moe_q4kf against the dequantized Q4_K experts (fp64), k_swiglu_f
    E_, R_, K_, NU_ = 16, 1024, 2048, 8
    raw = bytearray(rng.integers(0, 256, (E_ * R_ * K_ // 256, 144), dtype=np.uint8).tobytes())
    blk = np.frombuffer(raw, np.uint8).reshape(-1, 144).copy()
    blk[:, 0:2] = rng.uniform(0.001, 0.01, len(blk)).astype(np.float16).view(np.uint8).reshape(-1, 2)
    blk[:, 2:4] = rng.uniform(0.0, 0.01, len(blk)).astype(np.float16).view(np.uint8).reshape(-1, 2)
    em = M.ExpMat(dev, KQ.Q4_K, [blk.tobytes()], R_, K_, E_)
    Wd = KQ.dequant(KQ.Q4_K, blk.tobytes(), E_ * R_, K_).astype(np.float64).reshape(E_, R_, K_)
    for T in (1, 5):
        P_ = T * NU_
        ids = rng.integers(0, E_, P_).astype(np.int32)
        x = rng.standard_normal((T, K_)).astype(f32)
        idd, xd, yd = up(ids), up(x), dev.alloc(4 * P_ * R_)
        go(lambda cl: k4.moe_q4kf.append(cl, ((R_ + 3) // 4, P_), (64,), [em.p["QS"], em.p["HD"], R_, K_, idd, NU_,
                                                                        xd, yd, R_]))
        want = np.stack([Wd[ids[pr]] @ x[pr // NU_].astype(np.float64) for pr in range(P_)])
        check("moe_q4kf_T%d" % T, dn(yd, P_ * R_).reshape(P_, R_), want, 2e-6)
        km = dev.build(M.MOE_CL, M.MOE_OPT)
        for TT in (T, 64):
            PP = TT * NU_
            ids2 = rng.integers(0, E_, PP).astype(np.int32)
            x2 = rng.standard_normal((TT, K_)).astype(f32)
            i2, x2d, y2 = up(ids2), up(x2), dev.alloc(4 * PP * R_)
            mt = (PP + M.BTE - 1) // M.BTE + E_
            pl, tl, xg = dev.alloc(4 * PP), dev.alloc(4 * (4 + 4 * mt)), dev.alloc(4 * PP * K_)
            us = go(lambda cl: (km.k_moe_tiles.append(cl, (1,), (E_,), [i2, PP, E_, pl, tl]),
                                kp.k_gather_f.append(cl, (PP,), (128,), [pl, PP, NU_, x2d, K_, xg]),
                                kp.moe_gemmp_q4k.append(cl, (mt, (R_ + 127) // 128), (128,), [
                                    em.p["QS"], em.p["HD"], R_, K_, tl, pl, xg, y2, R_])))
            want2 = np.stack([Wd[ids2[pr]] @ x2[pr // NU_].astype(np.float64) for pr in range(PP)])
            check("moe_gemmp_q4k_T%d" % TT, dn(y2, PP * R_).reshape(PP, R_), want2, 2e-6, us=round(us, 1))
        gu = rng.standard_normal((P_, 2 * 512)).astype(f32)
        gud, of = up(gu), dev.alloc(4 * P_ * 512)
        go(lambda cl: k4.k_swiglu_f.append(cl, ((P_ * 512 + 255) // 256,), (256,), [gud, 512, P_, of]))
        check("swiglu_f_T%d" % T, dn(of, P_ * 512).reshape(P_, 512), silu(gu[:, :512].astype(np.float64)) * gu[:, 512:],
              1e-6)

    # PLE: gate, conv, state
    for T in (1, 5, 40):
        KS = HCH + H
        KV = rng.standard_normal((T, KS)).astype(f32)
        S = rng.standard_normal((T, HCH)).astype(f32) * 2
        nk, nq, nc_ = [(1 + 0.1 * rng.standard_normal(HCH)).astype(f32) for _ in range(3)]
        KVd, Sd, nkd, nqd, ncd = up(KV), up(S), up(nk), up(nq), up(nc_)
        gv, gvn = dev.alloc(4 * T * HCH), dev.alloc(4 * T * HCH)
        go(lambda cl: k4.k_ple_gate.append(cl, (T * HC,), (H // 16,), [KVd, KS, Sd, nkd, nqd, ncd, eps, H, HC, gv,
                                                                        gvn]))
        key = rms(KV[:, :HCH].astype(np.float64), nk, eps, H).reshape(T, HC, H)
        qry = rms(S.astype(np.float64), nq, eps, H).reshape(T, HC, H)
        g = (key * qry).sum(-1, keepdims=True) / math.sqrt(H)
        g = np.sqrt(np.maximum(np.abs(g), 1e-6)) * np.sign(g)
        GV = (sig(g) * KV[:, None, HCH:].astype(np.float64)).reshape(T, HCH)
        GVN = rms(GV, nc_, eps, H)
        check("ple_gate_gv_T%d" % T, dn(gv, T * HCH).reshape(T, HCH), GV, 1e-5)
        check("ple_gate_gvn_T%d" % T, dn(gvn, T * HCH).reshape(T, HCH), GVN, 1e-5)
        KW, DIL = 4, 3
        NP = (KW - 1) * DIL
        st = rng.standard_normal((NP, HCH)).astype(f32)
        cw = rng.standard_normal((HCH, KW)).astype(f32) * 0.5
        std, cwd, S4 = up(st), up(cw), up(S)
        gvnv, gvv = up(GVN.astype(f32)), up(GV.astype(f32))
        go(lambda cl: (k4.k_ple_conv.append(cl, ((HCH + 255) // 256, T), (256, 1), [gvnv, gvv, T, HCH, KW, DIL, std,
                                                                                   cwd, S4]),
                       k4.k_ple_state.append(cl, ((HCH + 255) // 256,), (256,), [gvnv, T, HCH, KW, DIL, std])))
        xp = np.concatenate([st.astype(np.float64), GVN.astype(f32).astype(np.float64)])
        yv = np.stack([sum(cw[:, k] * xp[t + k * DIL] for k in range(KW)) for t in range(T)])
        check("ple_conv_T%d" % T, dn(S4, T * HCH).reshape(T, HCH), S + GV.astype(f32) + silu(yv), 1e-5)
        check("ple_state_T%d" % T, dn(std, NP * HCH).reshape(NP, HCH), xp[-NP:], 1e-7)

    # Gated DeltaNet sigmoid gated norm
    T, NV, PS, zoff = 3, 32, 12352, 8192
    O = rng.standard_normal((T, NV, 128)).astype(f32)
    P = rng.standard_normal((T, PS)).astype(f32)
    nw = (1 + 0.1 * rng.standard_normal(128)).astype(f32)
    out = dev.alloc(4 * T * NV * 128)
    Od, Pd, nwd = up(O), up(P), up(nw)
    go(lambda cl: k4.k_gdn_norm_sig.append(cl, ((T * NV + 3) // 4,), (64,), [Od, Pd, PS, zoff, nwd, eps, NV, T, out]))
    o64 = O.astype(np.float64)
    want = o64 / np.sqrt((o64 ** 2).mean(-1, keepdims=True) + eps) * nw * sig(P[:, zoff:zoff + NV * 128].reshape(
        T, NV, 128))
    check("gdn_norm_sig", dn(out, T * NV * 128).reshape(T, NV, 128), want, 1e-5)

    # QSA: the whole selection and attention against kindi.qwen4exp_ref.qsa_mask semantics (float64 here)
    NH, NKV, HD, NI, DI, RD, RA, KB, base = 16, 2, 256, 4, 128, 64, 4, 512, 1e7
    ctx = 4096
    rt = rope_table(ctx, RD, base)
    ropd = up(rt)
    for (p0, T) in ((0, 5), (2045, 5), (2049, 5), (3000, 1), (2600, 64), (3900, 5), (1000, 300), (2100, 300)):
        PS = 9856
        qoff, koff = NH * 2 * HD + 2 * NKV * HD, NH * 2 * HD + 2 * NKV * HD + NI * DI
        Pall = rng.standard_normal((p0 + T, PS)).astype(f32)
        iqn, ikn = [(1 + 0.1 * rng.standard_normal(DI)).astype(f32) for _ in range(2)]
        RK, BK = dev.alloc(4 * ctx * DI), dev.alloc(4 * (ctx // RA + 1) * DI)
        dev.fill(RK, 0)
        dev.fill(BK, 0)
        # history: the earlier positions through the same kernels (chunks of 256)
        prm = dev.alloc(4 * 8)
        qi, iqnd, iknd = dev.alloc(4 * 300 * NI * DI), up(iqn), up(ikn)

        def keys(cl, Pd, Tc, cutoff=0):
            k4.k_qsa_prep.append(cl, ((Tc * (NI + 1) + 3) // 4,), (64,), [Pd, PS, qoff, koff, NI, Tc, iqnd, eps, RD,
                                                                          ropd, prm, qi, RK, cutoff])
            nbt = (Tc + RA - 1) // RA + 1
            k4.k_qsa_bkey.append(cl, ((nbt + 3) // 4,), (64,), [RK, iknd, eps, RD, ropd, prm, Tc, RA, BK])
        for c0 in range(0, p0, 256):
            Tc = min(256, p0 - c0)
            dev.upload(prm, np.asarray([c0], np.int32))
            Pd = up(Pall[c0:c0 + Tc])
            go(lambda cl: keys(cl, Pd, Tc))
        # this call: K/V caches of all positions (fp16, random), queries normed + roped (random Qr)
        Kc = (rng.standard_normal((ctx, NKV, HD)) * 0.5).astype(np.float16)
        Vc = rng.standard_normal((ctx, NKV, HD)).astype(np.float16)
        Qr = rng.standard_normal((T, NH, HD)).astype(f32)
        Kcd, Vcd, Qrd = up(Kc), up(Vc), up(Qr)
        Pd = up(Pall[p0:])
        dev.upload(prm, np.asarray([p0], np.int32))
        scs = ctx // RA + 1
        sc, sel = dev.alloc(4 * T * scs), dev.alloc(4 * T * KB)
        ns = 16 if T <= 5 else 4
        part, o = dev.alloc(4 * T * NH * ns * (HD + 2)), dev.alloc(4 * T * NH * HD)

        def call(cl, a8=False, prog=None, name=None, cutoff=0):
            keys(cl, Pd, T, cutoff)
            k4.k_qsa_score.append(cl, (64 if T <= 5 else 4, T), (64, 1), [qi, BK, NI, T, RA, prm, sc, scs, cutoff])
            k4.k_qsa_topk.append(cl, (T,), (256,), [sc, scs, T, RA, KB, prm, sel])
            getattr(prog or (k4l if a8 else k4), name or ("k_qsa_attn8" if a8 else "k_qsa_attn")).append(cl, (ns, NKV if a8 else NH, T), (16, 1, 1), [
                Qrd, Kcd, Vcd, sel, NH, NKV, T, RA, KB, ns, prm, 1.0 / math.sqrt(HD), part])
            k4.k_qsa_merge.append(cl, (T * NH,), (HD,), [part, Pd, PS, NH, T, ns, o])
        us8 = go(lambda cl: call(cl, True), 3)
        o8 = dn(o, T * NH * HD).reshape(T, NH, HD)
        us8p = go(lambda cl: call(cl, True, kp, "k_qsa_attn8p"), 3)
        o8p = dn(o, T * NH * HD).reshape(T, NH, HD)
        us = go(call, 3)
        # the reference
        P64 = Pall.astype(np.float64)
        pos = np.arange(p0, p0 + T)
        kraw = P64[:, koff:koff + DI]
        qiv = rope(rms(P64[p0:, qoff:qoff + NI * DI].reshape(T, NI, DI), iqn, eps, DI), pos, RD, base)
        nb = (p0 + T) // RA
        bk = kraw[:nb * RA].reshape(nb, RA, DI).mean(1)
        bk = rope(rms(bk, ikn, eps, DI)[:, None, :], np.arange(nb) * RA, RD, base)[:, 0, :]
        scr = np.maximum(np.einsum("thd,bd->thb", qiv, bk), 0).sum(1) / math.sqrt(DI)
        nvis = (pos + 1) // RA
        gsc = dn(sc, T * scs).reshape(T, scs)
        ok_sc = all(np.allclose(gsc[t, :nvis[t]], scr[t, :nvis[t]], rtol=1e-4, atol=1e-4) for t in range(T))
        same("qsa_score_p%d_T%d" % (p0, T), ok_sc)
        sc8 = dev.alloc(4 * T * scs)
        go(lambda cl: k4.k_qsa_score8.append(cl, (16 if T <= 5 else 8, (T + 1) // 2), (16, 1), [
            qi, BK, NI, T, RA, prm, sc8, scs, 0]))
        g8 = dn(sc8, T * scs).reshape(T, scs)
        e8 = max([float(np.abs(g8[t, :nvis[t]] - scr[t, :nvis[t]]).max() / (np.abs(scr[t, :nvis[t]]).max() + 1e-30))
                  for t in range(T) if nvis[t] > 0] or [0.0])
        same("qsa_score8_p%d_T%d" % (p0, T), e8 < 5e-3, rel_err=round(e8, 6))
        gsel = dn(sel, T * KB, np.int32).reshape(T, KB)
        # the selection from the kernel's own scores: the exact top KB (ties: lowest block numbers)
        sel_ok = True
        mask = np.zeros((T, p0 + T), bool)
        for t in range(T):
            n = nvis[t]
            s_t = gsc[t, :n].astype(np.float32)
            if n <= KB:
                want_set = set(range(n))
            else:
                order = sorted(range(n), key=lambda b: (-float(s_t[b]), b))
                want_set = set(order[:KB])
            got_set = set(int(b) for b in gsel[t] if b >= 0)
            sel_ok &= got_set == want_set
            for b in got_set:
                mask[t, b * RA:(b + 1) * RA] = True
            mask[t, n * RA:pos[t] + 1] = True
        same("qsa_topk_p%d_T%d" % (p0, T), sel_ok)
        mask &= np.arange(p0 + T)[None, :] <= pos[:, None]
        if p0 + T <= KB * RA:
            same("qsa_mask_causal_p%d_T%d" % (p0, T), (mask == (np.arange(p0 + T)[None, :] <= pos[:, None])).all())
        rep = NH // NKV
        K64 = Kc[:p0 + T].astype(np.float64).repeat(rep, axis=1)
        V64 = Vc[:p0 + T].astype(np.float64).repeat(rep, axis=1)
        s = np.einsum("thd,shd->hts", Qr.astype(np.float64), K64) / math.sqrt(HD)
        s = np.where(mask[None], s, -np.inf)
        s = np.exp(s - s.max(-1, keepdims=True))
        att = np.einsum("hts,shd->thd", s / s.sum(-1, keepdims=True), V64)
        gate = P64[p0:, :NH * 2 * HD].reshape(T, NH, 2 * HD)[..., HD:]
        check("qsa_attn_p%d_T%d" % (p0, T), dn(o, T * NH * HD).reshape(T, NH, HD), att * sig(gate), 1e-4,
              us=round(us, 1))
        check("qsa_attn8_p%d_T%d" % (p0, T), o8, att * sig(gate), 4e-3, us=round(us8, 1))
        check("qsa_attn8p_p%d_T%d" % (p0, T), o8p, att * sig(gate), 2e-5, us=round(us8p, 1))
        cutoff = (KB + 1) * RA - 1
        if p0 < cutoff <= p0 + T - 1:
            ordinary = dn(o, T * NH * HD, np.uint32)
            dev.fill(qi, 255)
            dev.fill(sc, 255)
            go(lambda cl: call(cl, cutoff=cutoff))
            same("qsa_skip_crossing_positions", np.array_equal(ordinary, dn(o, T * NH * HD, np.uint32))
                 and np.array_equal(gsel, dn(sel, T * KB, np.int32).reshape(T, KB)))

    # top-k with ties and zeros (scores written directly)
    T, n = 3, 2000
    p0 = n * RA - 1 - 0
    scs = n + 1
    scv = np.zeros((T, scs), f32)
    scv[0, :n] = rng.integers(0, 50, n).astype(f32)          # many ties
    scv[1, :n] = 0.0                                          # all zero
    scv[2, :n] = rng.random(n).astype(f32)
    scd, sel, prm = up(scv), dev.alloc(4 * T * KB), up(np.asarray([p0 - 2], np.int32))
    go(lambda cl: k4.k_qsa_topk.append(cl, (T,), (256,), [scd, scs, T, RA, KB, prm, sel]))
    gsel = dn(sel, T * KB, np.int32).reshape(T, KB)
    go(lambda cl: k4.k_qsa_topk_split.append(cl, (T,), (256,), [scd, scs, T, RA, KB, prm, sel]))
    same("qsa_split_histogram_order", np.array_equal(gsel, dn(sel, T * KB, np.int32).reshape(T, KB)))
    ok = True
    for t in range(T):
        nv = (p0 - 2 + t + 1) // RA
        order = sorted(range(nv), key=lambda b: (-float(scv[t, b]), b))
        ok &= set(order[:KB]) == set(int(b) for b in gsel[t])
    same("qsa_topk_ties", ok)

    print("Q4TEST %s (%d fails: %s)" % ("PASS" if not fails else "FAIL", len(fails), fails), flush=True)
    return 0 if not fails else 1


def qsaprof():
    """the card: each QSA kernel's time for a 1,024-token prompt chunk at positions 2,048 / 8,192 / 31,744 and for a
    decode call (T = 1, 5) at 31,744 (random caches; timing only)"""
    from kindi.arc import ze
    from kindi.arc import qwen4 as Q4
    rng = np.random.default_rng(3)
    dev = ze.Device()
    k4 = dev.build(Q4.Q4_CL)
    k4l = dev.build(Q4.Q4_CL, Q4.LRF)
    kp = dev.build(Q4.QP_CL, Q4.LRF)
    NH, NKV, HD, NI, DI, RD, RA, KB, ctx = 16, 2, 256, 4, 128, 64, 4, 512, 34816
    up = lambda a: dev.to_dev(np.ascontiguousarray(a))   # noqa: E731
    scs = ctx // RA + 1
    RK = up(rng.standard_normal((ctx, DI)).astype(np.float32))
    BK = up(rng.standard_normal((scs, DI)).astype(np.float32))
    Kc = up((rng.standard_normal((ctx, NKV, HD)) * 0.3).astype(np.float16))
    Vc = up(rng.standard_normal((ctx, NKV, HD)).astype(np.float16))
    rope = up(rope_table(ctx, RD, 1e7))
    iqn = up(np.ones(DI, np.float32))
    PS = 9856
    qoff = NH * 2 * HD + 2 * NKV * HD
    for p0, T in ((2048, 1024), (8192, 1024), (31744, 1024), (31744, 1), (31744, 5)):
        P = up(rng.standard_normal((T, PS)).astype(np.float32))
        Qr = up(rng.standard_normal((T, NH, HD)).astype(np.float32))
        prm = up(np.asarray([p0], np.int32))
        qi, sc, sel = dev.alloc(4 * T * NI * DI), dev.alloc(4 * T * scs), dev.alloc(4 * T * KB)
        ns = 16 if T <= 5 else 4
        part, o = dev.alloc(4 * T * NH * ns * (HD + 2)), dev.alloc(4 * T * NH * HD)
        ks = {
            "prep": lambda cl: k4.k_qsa_prep.append(cl, ((T * (NI + 1) + 3) // 4,), (64,), [
                P, PS, qoff, qoff + NI * DI, NI, T, iqn, 1e-6, RD, rope, prm, qi, RK, 0]),
            "bkey": lambda cl: k4.k_qsa_bkey.append(cl, (((T + 3) // 4 + 1 + 3) // 4,), (64,), [
                RK, iqn, 1e-6, RD, rope, prm, T, RA, BK]),
            "score": lambda cl: k4.k_qsa_score.append(cl, (64 if T <= 5 else 4, T), (64, 1), [
                qi, BK, NI, T, RA, prm, sc, scs, 0]),
            "topk": lambda cl: k4.k_qsa_topk.append(cl, (T,), (256,), [sc, scs, T, RA, KB, prm, sel]),
            "attn": lambda cl: k4.k_qsa_attn.append(cl, (ns, NH, T), (16, 1, 1), [
                Qr, Kc, Vc, sel, NH, NKV, T, RA, KB, ns, prm, 1 / 16.0, part]),
            "score8": lambda cl: k4.k_qsa_score8.append(cl, (16 if T <= 5 else 8, (T + 1) // 2), (16, 1), [
                qi, BK, NI, T, RA, prm, sc, scs, 0]),
            "attn8p": lambda cl: kp.k_qsa_attn8p.append(cl, (ns, NKV, T), (16, 1, 1), [
                Qr, Kc, Vc, sel, NH, NKV, T, RA, KB, ns, prm, 1 / 16.0, part]),
            "attn8": lambda cl: k4l.k_qsa_attn8.append(cl, (ns, NKV, T), (16, 1, 1), [
                Qr, Kc, Vc, sel, NH, NKV, T, RA, KB, ns, prm, 1 / 16.0, part]),
            "merge": lambda cl: k4.k_qsa_merge.append(cl, (T * NH,), (HD,), [part, P, PS, NH, T, ns, o]),
        }
        row = {"pos": p0, "T": T}
        for name, fn in ks.items():
            g = dev.graph()
            fn(g.cl)
            g.end()
            g.run()
            t = time.perf_counter()
            for _ in range(5):
                g.run()
            row[name + "_us"] = round((time.perf_counter() - t) / 5 * 1e6, 1)
        print(json.dumps(row), flush=True)
    return 0


# ---------------------------------------------------------------- no card: the fake device
def fake(path):
    from kindi.arc import fakedev
    from kindi.arc import qwen35 as Q
    from kindi.arc import qwen4 as Q4
    dev = fakedev.Device()
    t0 = time.time()
    m = Q4.Model(path, ctx=8192, dev=dev)
    n = 0
    for T in list(range(1, Q.TMAX + 1)) + [Q.TP, 300]:
        for sp in (False, True):
            n += len(m.record(T, sparse=sp).cl)
    print("q4test fake: %d launches recorded and checked, %.2f GB would be on the card (load %.0f s)" % (
        n, dev.allocated / 1e9, time.time() - t0))
    m.reset()
    ids = list(range(1000, 1000 + 2 * Q.TP + 130))
    m.prefill(ids, logits_last=True)
    m.forward([1, 2, 3], logits=True)
    snap = m.save_states()
    m.forward([4])
    m.load_states(snap)
    print("q4test fake: OK (pos %d, n-gram context %s)" % (m.pos, list(m.ple_ctx)))
    return 0


# ---------------------------------------------------------------- the reference's taps (no card) and the card's
def _ids(s):
    if s.startswith("@"):
        return [int(v) for v in json.load(open(s[1:]))]
    return [int(v) for v in s.split(",")]


def _rows_of(n):
    """the rows the taps files keep: the first, the middle and the last nine (the decode check's)"""
    return sorted(set([0, n // 2] + list(range(max(0, n - 9), n))))


def reftaps(path, ids_s, out):
    import torch
    from kindi.qwen4exp_ref import Model
    ids = _ids(ids_s)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
    m = Model(path)
    m.decode_threads = 8
    taps = {}
    rows = _rows_of(len(ids))

    def tap(l, h):
        taps[l] = h[rows].numpy().astype(np.float32)
    m.tap = tap
    t0 = time.time()
    lg = m.logits(ids, log=lambda s: print(s, file=sys.stderr, flush=True))
    lg = lg[rows].numpy().astype(np.float32)
    np.savez_compressed(out, ids=np.asarray(ids, np.int64), rows=np.asarray(rows), logits=lg,
                        taps=np.stack([taps[l] for l in range(m.L + 1)]))
    print("reftaps: %d ids, %d layers, greedy %s, %.0f s -> %s" % (len(ids), m.L, lg.argmax(-1).tolist(),
                                                                   time.time() - t0, out))
    return 0


def _cmp(name, g, want, tie=0.35):
    e = float(np.abs(g - want).max() / (np.abs(want).max() + 1e-30))
    o = np.argsort(-want)
    gs = np.sort(g)
    rg = float(want[o[0]] - want[o[1]])
    ok = int(g.argmax()) == int(o[0]) or rg < tie
    print(json.dumps(dict(test=name, rel_err=round(e, 5), kindi_top=int(g.argmax()), ref_top=int(o[0]),
                          ref_gap=round(rg, 4), kindi_gap=round(float(gs[-1] - gs[-2]), 4), ok=ok)), flush=True)
    if not ok:
        fails.append(name)
    return e


def taps(path, refs, m=None):
    """the card against reference taps files (a comma list): streams by layer (prompts of at most TP ids), the last
    row's logits through prefill, and a decode check (the last up to 8 ids one call of <= TMAX tokens at a time)"""
    from kindi.arc import qwen35 as Q
    from kindi.arc import qwen4 as Q4
    Rs = [np.load(f) for f in refs.split(",")]
    need = max(len(R["ids"]) for R in Rs)
    if m is None:
        m = Q4.Model(path, ctx=max(8192, (need + 1023) // 1024 * 1024 + 1024))
    for fi, R in enumerate(Rs):
        ids, rows = [int(v) for v in R["ids"]], [int(v) for v in R["rows"]]
        n = len(ids)
        ri = {r: i for i, r in enumerate(rows)}
        tag = "f%d_n%d" % (fi, n)
        if n <= Q.TP:
            tp = m.taps(ids)
            worst = 0.0
            for l in range(m.L + 1):
                g, w = tp[l][rows], R["taps"][l]
                e = float(np.abs(g - w).max() / (np.abs(w).max() + 1e-30))
                c = float((g * w).sum() / (np.linalg.norm(g) * np.linalg.norm(w) + 1e-30))
                worst = max(worst, e)
                per = [round(float(np.abs(g[i] - w[i]).max() / (np.abs(w[i]).max() + 1e-30)), 4) for i in range(len(rows))]
                print(json.dumps(dict(file=tag, layer=l, rel_err=round(e, 5), cos=round(c, 6), rows=rows, per_row=per)),
                      flush=True)
            if worst > 0.25:
                fails.append("streams_" + tag)
        t0 = time.time()
        m.reset()
        top, lg = m.prefill(ids, logits_last=True)
        dt = time.time() - t0
        _cmp("prefill_last_" + tag, lg[-1], R["logits"][ri[n - 1]])
        print(json.dumps(dict(file=tag, prefill_s=round(dt, 3), tok_s=round(n / dt, 1))), flush=True)
        k = min(8, n - 1)
        m.reset()
        top, lg = m.prefill(ids[:n - k], logits_last=True)
        _cmp("decode_%s_row%d" % (tag, n - k - 1), lg[-1], R["logits"][ri[n - k - 1]])
        i = n - k
        while i < n:
            ch = ids[i:min(n, i + Q.TMAX if (i - n + k) % 2 == 0 else i + 3)]
            top, lg = m.forward(ch, logits=True)
            for j in range(len(ch)):
                _cmp("decode_%s_T%d_row%d" % (tag, len(ch), i + j), lg[j], R["logits"][ri[i + j]])
            i += len(ch)
    print("TAPS %s (%d fails: %s)" % ("PASS" if not fails else "FAIL", len(fails), fails), flush=True)
    return 0 if not fails else 1


def decodecheck(m, ref, n=24, tie=0.35):
    """decode vs prefill self-consistency (as tools/qwen4exp_decode_check.py on CUDA): a greedy reply decoded one
    token a call must give at every step the logits of a fresh prompt read of prompt + reply so far. A step fails
    when the argmax differs and the read's top-2 gap is above tie."""
    rows = [json.loads(x) for x in open(ref) if x.strip()]
    bad = steps = worst = 0
    for pi, r in enumerate(rows):
        pworst = 0.0
        ids = list(r["ids"])
        m.reset()
        top, lg = m.prefill(ids, logits_last=True)
        dec, gen = [lg[-1]], [int(top[-1])]
        for _ in range(n - 1):
            top, lg = m.forward([gen[-1]], logits=True)
            dec.append(lg[-1])
            gen.append(int(top[-1]))
        for j in range(n):
            m.reset()
            top, lg = m.prefill(ids + gen[:j], logits_last=True)
            rd = lg[-1]
            o = np.argsort(-rd)
            gap = float(rd[o[0]] - rd[o[1]])
            d = float(np.abs(dec[j] - rd).max())
            worst = max(worst, d)
            pworst = max(pworst, d)
            steps += 1
            if int(dec[j].argmax()) != int(o[0]) and gap > tie:
                bad += 1
                print(json.dumps(dict(decode_fail=True, prompt=len(ids), step=j, dec=int(dec[j].argmax()),
                                      read=int(o[0]), gap=round(gap, 4))), flush=True)
        print(json.dumps(dict(decode_row=pi, max_abs=float("%.3g" % pworst), gen=gen)), flush=True)
    print("DECODECHECK %s: %d steps, %d real differences, largest logit difference %.3f" % (
        "PASS" if not bad else "FAIL", steps, bad, worst), flush=True)
    if bad:
        fails.append("decodecheck")
    return bad == 0


def allrun(path, refs, gate_refs, doc, ctx=40960, reads="2048,8192,16384,32768"):
    """one load on the card: taps (refs), the token gate (gate_refs, a comma list of reference .jsonl files: each
    gated on its own), decode speed, prompt reading and decode at long positions (doc: token ids, @file.json)"""
    from kindi.arc import qwen4 as Q4
    from kindi.arc.run import gate, speed
    t0 = time.time()
    m = Q4.Model(path, ctx=ctx)
    print(json.dumps(dict(load_s=round(time.time() - t0, 1), ctx=m.ctx, card_gb=round(m.dev.allocated / 1e9, 2))),
          flush=True)
    if refs:
        taps(path, refs, m=m)          # (its misses are in fails)
    for f in [x for x in gate_refs.split(",") if x]:
        if not os.path.exists(f):
            print("GATE SKIP: no %s" % f, flush=True)
            continue
        ok = gate(m, 0.35, log=lambda s: print(s, flush=True), refs=(f,))
        print("GATE_FILE %s %s" % (os.path.basename(f), "PASS" if ok else "FAIL"), flush=True)
        if not ok:
            fails.append("gate_" + os.path.basename(f))
    if os.environ.get("Q4_DECODECHECK", "1") == "1":
        decodecheck(m, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "reference-qwen4-35b-a3b.jsonl"))
    speed(m, 64, log=lambda s: print(s, flush=True))
    ids = _ids(doc)
    m.reset()
    m.prefill(ids[:4096])                        # records the prompt-chunk lists (dense and QSA)
    for n in [int(v) for v in reads.split(",") if v]:
        if n + 40 > m.ctx or n > len(ids):
            continue
        m.reset()
        t = time.perf_counter()
        top = m.prefill(ids[:n])
        dt = time.perf_counter() - t
        tok = int(top[-1])
        m.forward([tok])
        t = time.perf_counter()
        for _ in range(32):
            tok = int(m.forward([tok])[0])
        dd = time.perf_counter() - t
        print(json.dumps(dict(name="read%d" % n, prompt=n, read_s=round(dt, 3), read_tps=round(n / dt, 1),
                              write_tps=round(32 / dd, 1))), flush=True)
    print("ALL %s (%d fails: %s)" % ("PASS" if not fails else "FAIL", len(fails), fails), flush=True)
    return 0 if not fails else 1


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if a[:1] == ["--card"]:
        return card()
    if a[:1] == ["--qsaprof"]:
        return qsaprof()
    if a[:1] == ["--fake"]:
        return fake(a[1])
    if a[:1] == ["--reftaps"]:
        return reftaps(a[1], a[2], a[3])
    if a[:1] == ["--taps"]:
        return taps(a[1], a[2])
    if a[:1] == ["--all"]:              # MODEL REFS GATE_REFS DOC [CTX]
        return allrun(a[1], a[2], a[3], a[4], *([int(a[5])] if len(a) > 5 else []), *a[6:7])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
