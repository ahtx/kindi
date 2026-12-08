"""Kernel tests on the card against stored numpy references, for the long-context paths: decode / verify attention
(k_fa_split + k_fa_merge) and prompt attention (k_fa_pf, k_fa_pfs + k_fa_pmerge) at positions up to ctx, the Gated
DeltaNet scan (k_gdn_prep / scan / norm) against the step kernel and numpy, and the time per layer call. Shapes of
Qwen3.8-27B. The references take CPU time, so they are made on another host and copied to the test host:

  python -m kindi.arc.ktest --make DIR [--ctx 40960]       (no card: inputs + float64 references -> DIR)
  python -m kindi.arc.ktest --data DIR [--attn-only]       (the card; reads DIR, compares, times). Exit 1 on a FAIL.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import json
import os
import sys
import time

import numpy as np

from kindi.arc import ref

NH, NKV, HD = 24, 4, 256
NK, NV, DK, DV = 16, 48, 128, 128
SPL, TPF, NS, TMAX = 256, 256, 16, 5        # qwen35.SPL, TP (prompt chunk), PFS splits, TMAX
EPS = 1e-6
fails = []
SUFFIX = ""
DEFAULT_ONLY = False          # --default-path: only the kernels the engine runs by default (no pf2 / pf3 / pfs / spl)


def check(name, got, want, tol, **kw):
    name += SUFFIX
    e = float(np.abs(got - want).max() / (np.abs(want).max() + 1e-30))
    ok = bool(np.isfinite(got).all()) and e < tol
    print(json.dumps(dict(test=name, rel_err=float("%.3g" % e), tol=tol, ok=ok, **kw)), flush=True)
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------- references (any host, CPU)
def make(d, ctx):
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(7)
    scale = 1.0 / np.sqrt(HD)
    kh = (rng.standard_normal((ctx, NKV, HD), dtype=np.float32) * 0.5).astype(np.float16)
    vh = rng.standard_normal((ctx, NKV, HD), dtype=np.float32).astype(np.float16)
    np.save(os.path.join(d, "kv_k.npy"), kh)
    np.save(os.path.join(d, "kv_v.npy"), vh)
    np.save(os.path.join(d, "kv_kt.npy"), np.ascontiguousarray(kh.transpose(1, 2, 0)))     # [NKV][HD][ctx] (-DKT)
    A, meta = {}, {"ctx": ctx, "split": [], "pf": []}
    poss = [0, 1, 255, 256, 300, 4095, 8191, 16383, 32760, ctx - 8]
    for pos0 in sorted(set(p for p in poss if 0 <= p <= ctx - TMAX)):
        for T in (1, 2, 3, 5):
            i = len(meta["split"])
            qr = rng.standard_normal((T, NH, HD)).astype(np.float32) * 2
            qp = rng.standard_normal((T, NH, 2 * HD)).astype(np.float32)
            A["s%d_qr" % i], A["s%d_qp" % i] = qr, qp
            A["s%d_want" % i] = ref.attn(qr, kh, vh, qp[:, :, HD:], pos0, scale)
            meta["split"].append({"pos": pos0, "T": T})
    for pos0 in (0, 1000, 8192, 16128, 32512):
        if pos0 + TPF > ctx:
            continue
        i = len(meta["pf"])
        qr = rng.standard_normal((TPF, NH, HD)).astype(np.float32) * 2
        qp = rng.standard_normal((TPF, NH, 2 * HD)).astype(np.float32)
        sel = np.r_[0:4, TPF // 2:TPF // 2 + 4, TPF - 4:TPF]
        A["p%d_qr" % i], A["p%d_qp" % i], A["p%d_sel" % i] = qr, qp, sel
        A["p%d_want" % i] = np.stack([ref.attn(qr[t:t + 1], kh, vh, qp[t:t + 1, :, HD:], pos0 + t, scale)[0]
                                      for t in sel])
        meta["pf"].append({"pos": pos0, "T": TPF})
    np.savez(os.path.join(d, "attn.npz"), **A)
    G = {"ssm_a": -np.exp(rng.standard_normal(NV)).astype(np.float32),
         "dtb": rng.standard_normal(NV).astype(np.float32),
         "nw": (1 + 0.1 * rng.standard_normal(DV)).astype(np.float32)}
    C, NVDV = 2 * NK * DK + NV * DV, NV * DV
    PS = C + NVDV + 2 * NV
    zoff, boff, aoff = C, C + NVDV, C + NVDV + NV
    meta["gdn"] = [1, 2, 5, 64, 256]
    for T in meta["gdn"]:
        X = rng.standard_normal((T, C)).astype(np.float32)
        P = rng.standard_normal((T, PS)).astype(np.float32)
        S0 = (0.1 * rng.standard_normal((NV, DK, DV))).astype(np.float32)
        Or, Sr, Shr = ref.gdn(X, NK, NV, DK, DV, P[:, boff:boff + NV], P[:, aoff:aoff + NV], G["ssm_a"], G["dtb"], S0)
        G["g%d_X" % T], G["g%d_P" % T], G["g%d_S0" % T] = X, P, S0
        G["g%d_want" % T] = ref.gdn_norm(Or, P[:, zoff:zoff + NVDV].reshape(T, NV, DV), G["nw"], EPS)
        G["g%d_S" % T] = Sr.astype(np.float32)
        if T <= TMAX:
            G["g%d_Sh" % T] = Shr.astype(np.float32)
    # the prompt conv (k_conv_pf / k_conv_state): T 256 rows of PS values, channels 0 .. C - 1
    Tc, Cc, PSc = 256, C, C + 64
    Pc = rng.standard_normal((Tc, PSc)).astype(np.float32)
    csc = rng.standard_normal((3, Cc)).astype(np.float32)
    cwc = (0.3 * rng.standard_normal((Cc, 4))).astype(np.float32)
    xx = np.concatenate([csc, Pc[:, :Cc]]).astype(np.float64)        # [3 + T][C], oldest first
    v = sum(cwc[:, j].astype(np.float64) * xx[j:j + Tc] for j in range(4))
    G["cv_P"], G["cv_cs"], G["cv_cw"] = Pc, csc, cwc
    G["cv_want"], G["cv_state"] = v / (1 + np.exp(-v)), Pc[Tc - 3:, :Cc]
    np.savez(os.path.join(d, "gdn.npz"), **G)
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    print("made %s: %d split, %d prompt, %d gdn cases" % (d, len(meta["split"]), len(meta["pf"]), len(meta["gdn"])))


# ---------------------------------------------------------------- the card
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


def attn_tests(dev, Q, d, meta, kt=False, kb=64, kb2=32, fax=""):
    ka = dev.build(Q.ATTN_CL, Q.attn_options(kt, kb, kb2, fax))
    ctx, scale = meta["ctx"], 1.0 / np.sqrt(HD)
    nsp = (ctx + SPL - 1) // SPL
    Kc = dev.to_dev(np.load(os.path.join(d, "kv_kt.npy" if kt else "kv_k.npy")))
    Vc = dev.to_dev(np.load(os.path.join(d, "kv_v.npy")))
    var = "kt%d_kb%d_kbb%d%s" % (kt, kb, kb2, ("_" + fax) if fax else "")
    global SUFFIX
    SUFFIX = "/" + var                                     # the variant in every check record
    A = np.load(os.path.join(d, "attn.npz"))
    Qr, Qp = dev.alloc(4 * TPF * NH * HD), dev.alloc(4 * TPF * NH * 2 * HD)
    O = dev.alloc(4 * TPF * NH * HD)
    part = dev.alloc(4 * nsp * TMAX * NH * (HD + 2))
    ppart = dev.alloc(4 * TPF * NH * NS * (HD + 2))
    prm = dev.alloc(64)
    for i, c in enumerate(meta["split"]):
        pos0, T = c["pos"], c["T"]
        dev.upload(Qr, A["s%d_qr" % i])
        dev.upload(Qp, A["s%d_qp" % i])
        dev.upload(prm, np.asarray([pos0], np.int32))
        M = T * (NH // NKV)
        ka.k_fa_split(((M + 7) // 8, NKV, nsp), (16,), Qr, Kc, Vc, NH, NKV, T, ctx, prm, scale, SPL, part)
        ka.k_fa_merge((NKV * M,), (HD,), part, Qp, NH * 2 * HD, NH, NKV, T, nsp, prm, SPL, O)
        dev.sync()
        check("fa_split", dev.download(O, np.float32, T * NH * HD).reshape(T, NH * HD), A["s%d_want" % i], 1e-2,
              pos=pos0, T=T)
    for i, c in enumerate(meta["pf"]):
        pos0, T = c["pos"], c["T"]
        sel, want = A["p%d_sel" % i], A["p%d_want" % i]
        dev.upload(Qr, A["p%d_qr" % i])
        dev.upload(Qp, A["p%d_qp" % i])
        dev.upload(prm, np.asarray([pos0], np.int32))
        M = T * (NH // NKV)
        ka.k_fa_pf(((M + 63) // 64, NKV), (128,), Qr, Kc, Vc, NH, NKV, T, ctx, prm, scale, Qp, NH * 2 * HD, O)
        dev.sync()
        check("fa_pf", dev.download(O, np.float32, T * NH * HD).reshape(T, NH * HD)[sel], want, 1e-2, pos=pos0, T=T)
        if DEFAULT_ONLY:
            continue
        dev.fill(O, 0)
        ka.k_fa_pfs(((M + 63) // 64, NKV, NS), (128,), Qr, Kc, Vc, NH, NKV, T, ctx, prm, scale, ppart)
        ka.k_fa_pmerge((NKV * M,), (HD,), ppart, Qp, NH * 2 * HD, NH, NKV, T, NS, O)
        dev.sync()
        check("fa_pfs", dev.download(O, np.float32, T * NH * HD).reshape(T, NH * HD)[sel], want, 1e-2, pos=pos0,
              T=T, ns=NS)
        dev.fill(O, 0)
        ka.k_fa_pf2(((M + 63) // 64, NKV), (128,), Qr, Kc, Vc, NH, NKV, T, ctx, prm, scale, Qp, NH * 2 * HD, O)
        dev.sync()
        check("fa_pf2", dev.download(O, np.float32, T * NH * HD).reshape(T, NH * HD)[sel], want, 1e-2, pos=pos0, T=T)
        dev.fill(O, 0)
        ka.k_fa_pf3(((M + 15) // 16, NKV), (64,), Qr, Kc, Vc, NH, NKV, T, ctx, prm, scale, Qp, NH * 2 * HD, O)
        dev.sync()
        check("fa_pf3", dev.download(O, np.float32, T * NH * HD).reshape(T, NH * HD)[sel], want, 1e-2, pos=pos0, T=T)
    for spl in (() if DEFAULT_ONLY else (64, 128)):         # decode splits: more work-groups (timing + a check)
        nsp2 = (ctx + spl - 1) // spl
        part2 = dev.alloc(4 * nsp2 * TMAX * NH * (HD + 2))
        for pos0 in (4096, 16384, 32760):
            if pos0 + TMAX > ctx:
                continue
            dev.upload(prm, np.asarray([pos0], np.int32))
            for T in (1, 3):
                M = T * (NH // NKV)
                dt = timed(dev, lambda cl: (
                    ka.k_fa_split.append(cl, ((M + 7) // 8, NKV, nsp2), (16,), [Qr, Kc, Vc, NH, NKV, T, ctx, prm, scale,
                                                                               spl, part2]),
                    ka.k_fa_merge.append(cl, (NKV * M,), (HD,), [part2, Qp, NH * 2 * HD, NH, NKV, T, nsp2, prm, spl,
                                                                O])))
                print(json.dumps({"time": "fa_split+merge", "var": var, "spl": spl, "pos": pos0, "T": T,
                                  "us": round(dt * 1e6, 1)}), flush=True)
        i = next((i for i, c in enumerate(meta["split"]) if c["pos"] >= 16383 and c["T"] == 3), None)
        if i is not None:
            c = meta["split"][i]
            dev.upload(Qr, A["s%d_qr" % i])
            dev.upload(Qp, A["s%d_qp" % i])
            dev.upload(prm, np.asarray([c["pos"]], np.int32))
            M = c["T"] * (NH // NKV)
            ka.k_fa_split(((M + 7) // 8, NKV, nsp2), (16,), Qr, Kc, Vc, NH, NKV, c["T"], ctx, prm, scale, spl, part2)
            ka.k_fa_merge((NKV * M,), (HD,), part2, Qp, NH * 2 * HD, NH, NKV, c["T"], nsp2, prm, spl, O)
            dev.sync()
            check("fa_split_spl%d" % spl, dev.download(O, np.float32, c["T"] * NH * HD).reshape(c["T"], NH * HD),
                  A["s%d_want" % i], 1e-2, pos=c["pos"], T=c["T"])
        dev.free(part2)
    for pos0 in (2048, 8192, 16384, 32768, 65536 - 8):
        if pos0 + TMAX > ctx:
            continue
        dev.upload(prm, np.asarray([pos0], np.int32))
        for T in (1, 3):
            M = T * (NH // NKV)
            dt = timed(dev, lambda cl: (
                ka.k_fa_split.append(cl, ((M + 7) // 8, NKV, nsp), (16,), [Qr, Kc, Vc, NH, NKV, T, ctx, prm, scale,
                                                                          SPL, part]),
                ka.k_fa_merge.append(cl, (NKV * M,), (HD,), [part, Qp, NH * 2 * HD, NH, NKV, T, nsp, prm, SPL, O])))
            print(json.dumps({"time": "fa_split+merge", "var": var, "pos": pos0, "T": T, "us": round(dt * 1e6, 1)}),
                  flush=True)
        if pos0 + TPF <= ctx:
            M = TPF * (NH // NKV)
            dt = timed(dev, lambda cl: ka.k_fa_pf.append(cl, ((M + 63) // 64, NKV), (128,), [
                Qr, Kc, Vc, NH, NKV, TPF, ctx, prm, scale, Qp, NH * 2 * HD, O]), 3)
            print(json.dumps({"time": "fa_pf", "var": var, "pos": pos0, "T": TPF, "us": round(dt * 1e6, 1)}), flush=True)
            if DEFAULT_ONLY:
                continue
            dt = timed(dev, lambda cl: ka.k_fa_pf2.append(cl, ((M + 63) // 64, NKV), (128,), [
                Qr, Kc, Vc, NH, NKV, TPF, ctx, prm, scale, Qp, NH * 2 * HD, O]), 3)
            print(json.dumps({"time": "fa_pf2", "var": var, "pos": pos0, "T": TPF, "us": round(dt * 1e6, 1)}), flush=True)
            dt = timed(dev, lambda cl: ka.k_fa_pf3.append(cl, ((M + 15) // 16, NKV), (64,), [
                Qr, Kc, Vc, NH, NKV, TPF, ctx, prm, scale, Qp, NH * 2 * HD, O]), 3)
            print(json.dumps({"time": "fa_pf3", "var": var, "pos": pos0, "T": TPF, "us": round(dt * 1e6, 1)}), flush=True)
            dt = timed(dev, lambda cl: (
                ka.k_fa_pfs.append(cl, ((M + 63) // 64, NKV, NS), (128,), [Qr, Kc, Vc, NH, NKV, TPF, ctx, prm, scale,
                                                                          ppart]),
                ka.k_fa_pmerge.append(cl, (NKV * M,), (HD,), [ppart, Qp, NH * 2 * HD, NH, NKV, TPF, NS, O])), 3)
            print(json.dumps({"time": "fa_pfs+merge", "var": var, "pos": pos0, "T": TPF, "ns": NS,
                              "us": round(dt * 1e6, 1)}),
                  flush=True)
    for b in (Kc, Vc, Qr, Qp, O, part, ppart, prm):
        dev.free(b)


def gdn_tests(dev, Q, d, meta):
    k = dev.build(Q.CL, "-DMAXQ=%d" % (TMAX * NH // NKV))
    kg = dev.build(Q.GDN_CL, "-ze-opt-large-register-file")
    G = np.load(os.path.join(d, "gdn.npz"))
    C, NVDV = 2 * NK * DK + NV * DV, NV * DV
    PS = C + NVDV + 2 * NV
    zoff, boff, aoff = C, C + NVDV, C + NVDV + NV
    da, dd, dn = dev.to_dev(G["ssm_a"]), dev.to_dev(G["dtb"]), dev.to_dev(G["nw"])
    if "cv_P" in G:
        Tc, PSc = G["cv_P"].shape
        dPc, dcs, dcw = dev.to_dev(G["cv_P"]), dev.to_dev(G["cv_cs"]), dev.to_dev(G["cv_cw"])
        dout = dev.alloc(4 * Tc * C)
        kg.k_conv_pf(((C + 255) // 256, Tc), (256, 1), dPc, PSc, C, Tc, dcs, dcw, dout)
        kg.k_conv_state(((C + 255) // 256,), (256,), dPc, PSc, C, Tc, dcs)
        dev.sync()
        check("conv_pf", dev.download(dout, np.float32, Tc * C).reshape(Tc, C), G["cv_want"], 1e-5)
        check("conv_state", dev.download(dcs, np.float32, 3 * C).reshape(3, C), G["cv_state"], 1e-6)
        dt1 = timed(dev, lambda cl: k.k_gdn_conv.append(cl, ((C + 255) // 256,), (256,), [dPc, PSc, C, Tc, dcs, dcw,
                                                                                         dout, None]))
        dt2 = timed(dev, lambda cl: (kg.k_conv_pf.append(cl, ((C + 255) // 256, Tc), (256, 1), [dPc, PSc, C, Tc, dcs,
                                                                                            dcw, dout]),
                                     kg.k_conv_state.append(cl, ((C + 255) // 256,), (256,), [dPc, PSc, C, Tc, dcs])))
        print(json.dumps({"time": "conv", "T": Tc, "loop_us": round(dt1 * 1e6, 1), "pf_us": round(dt2 * 1e6, 1)}),
              flush=True)
        for b in (dPc, dcs, dcw, dout):
            dev.free(b)
    for T in meta["gdn"]:
        dX, dP = dev.to_dev(G["g%d_X" % T]), dev.to_dev(G["g%d_P" % T])
        S1, S2 = dev.to_dev(G["g%d_S0" % T]), dev.to_dev(G["g%d_S0" % T])
        O1, O2 = dev.alloc(4 * T * NVDV), dev.alloc(4 * T * NVDV)
        hist = T <= TMAX
        Sh1 = dev.alloc(4 * T * NV * DK * DV) if hist else None
        Sh2 = dev.alloc(4 * T * NV * DK * DV) if hist else None
        k.k_gdn_step((NV,), (512,), dX, NK, NV, T, dP, PS, zoff, boff, aoff, S1, da, dd, dn, EPS, O1, Sh1)
        qn, kn = dev.alloc(4 * T * NK * DK), dev.alloc(4 * T * NK * DK)
        bt, eg, oraw = dev.alloc(4 * T * NV), dev.alloc(4 * T * NV), dev.alloc(4 * T * NVDV)
        nu = T * 2 * NK + T
        kg.k_gdn_prep(((nu + 3) // 4,), (64,), dX, C, dP, PS, boff, aoff, da, dd, NK, NV, T, qn, kn, bt, eg)
        kg.k_gdn_scan((NV,), (DV,), dX, C, qn, kn, bt, eg, NK, NV, T, S2, oraw, Sh2)
        kg.k_gdn_norm(((T * NV + 3) // 4,), (64,), oraw, dP, PS, zoff, dn, EPS, NV, T, O2)
        dev.sync()
        o1 = dev.download(O1, np.float32, T * NVDV).reshape(T, NVDV)
        o2 = dev.download(O2, np.float32, T * NVDV).reshape(T, NVDV)
        want = G["g%d_want" % T]
        check("gdn_step_vs_ref", o1, want, 1e-3, T=T)
        check("gdn_scan_vs_ref", o2, want, 1e-3, T=T)
        check("gdn_scan_vs_step", o2, o1, 1e-4, T=T)
        check("gdn_scan_state", dev.download(S2, np.float32, NV * DK * DV).reshape(NV, DK, DV), G["g%d_S" % T], 1e-4,
              T=T)
        if hist:
            check("gdn_scan_hist", dev.download(Sh2, np.float32, T * NV * DK * DV).reshape(T, NV, DK, DV),
                  G["g%d_Sh" % T], 1e-4, T=T)
        dt1 = timed(dev, lambda cl: k.k_gdn_step.append(cl, (NV,), (512,), [
            dX, NK, NV, T, dP, PS, zoff, boff, aoff, S1, da, dd, dn, EPS, O1, None]))
        dt2 = timed(dev, lambda cl: (
            kg.k_gdn_prep.append(cl, ((nu + 3) // 4,), (64,), [dX, C, dP, PS, boff, aoff, da, dd, NK, NV, T, qn, kn,
                                                              bt, eg]),
            kg.k_gdn_scan.append(cl, (NV,), (DV,), [dX, C, qn, kn, bt, eg, NK, NV, T, S2, oraw, None]),
            kg.k_gdn_norm.append(cl, ((T * NV + 3) // 4,), (64,), [oraw, dP, PS, zoff, dn, EPS, NV, T, O2])))
        print(json.dumps({"time": "gdn", "T": T, "step_us": round(dt1 * 1e6, 1), "scan_us": round(dt2 * 1e6, 1)}),
              flush=True)
        for b in [dX, dP, S1, S2, O1, O2, qn, kn, bt, eg, oraw] + ([Sh1, Sh2] if hist else []):
            dev.free(b)


def main(argv):
    arg = lambda k, dflt=None: argv[argv.index(k) + 1] if k in argv else dflt        # noqa: E731
    if "--make" in argv:
        make(arg("--make"), int(arg("--ctx", "40960")))
        return 0
    d = arg("--data")
    if not d:
        print(__doc__)
        return 2
    from kindi.arc import ze
    from kindi.arc import qwen35 as Q
    global DEFAULT_ONLY
    DEFAULT_ONLY = "--default-path" in argv
    meta = json.load(open(os.path.join(d, "meta.json")))
    dev = ze.Device()
    print("device %s id 0x%x, references %s (ctx %d)" % (dev.name, dev.device_id, d, meta["ctx"]), flush=True)
    if "--attn-only" not in argv:
        gdn_tests(dev, Q, d, meta)
    for v in arg("--attn-variants", "0:128").split(","):    # kt:kb[:kb2[:defines]], e.g. 0:128,0:128:32:FA_NATIVE
        f = v.split(":")
        attn_tests(dev, Q, d, meta, f[0] == "1", int(f[1]), int(f[2]) if len(f) > 2 else 32, f[3] if len(f) > 3 else "")
    print("KTEST %s (%d failed: %s)" % ("FAIL" if fails else "PASS", len(fails), ", ".join(sorted(set(fails)))))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
