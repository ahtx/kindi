"""Qwen3-Coder-53B-A3B (qwen3moe) on the card, token by token, against kindi/qwen3moe_ref.py.

The qwen3moe block is the simplest one in the repo: RMS norm -> GQA with per-head Q/K norms and rotary
(no gate, k_moe_attn_ng) -> residual -> RMS norm (ffn_norm) -> F32 router -> top-10 -> Q4_K/Q6_K experts
-> residual, no shared expert. Dense weights are 0.55 GB for all 84 layers; the experts (33 GB in total)
are streamed per layer from the mmap into a small slot cache, so the whole model fits the card.

Run: python hip_moe/test_coder53.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from kindi_hip import install
install()
import torch
torch.ones(1, device="cuda")
import cupy as cp

from hip_moe.moe import Kernels
from kindi.qwen3moe_ref import Model
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL",
                   r"E:\Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf")
PROMPT = [750, 75698, 1445, 982, 257]
K = Kernels()
m = Model(P)
W = m.w
H, L, nh, nkv, hd = m.H, m.L, m.nh, m.nkv, m.hd
n_exp, nused, fd, eps = m.n_exp, m.n_used, m.fd, m.eps
CTX = int(os.environ.get("KINDI_CTX", "256"))
SLOTS = int(os.environ.get("KINDI_SLOTS", "16"))
USAGE = os.environ.get("KINDI_USAGE", os.path.join(ROOT, "kindi", "qwen3moe-coder53-experts.json"))
# The calibrated resident plan is 14.4-27 tok/s against 0.42 tok/s round-robin
# on the 12 GiB card, with the same generated tokens when the picks are covered.
# `KINDI_MODE=rr` is the exact fallback; `calib` rebuilds the usage file.
MODE = os.environ.get("KINDI_MODE", "plan" if os.path.exists(USAGE) else "rr")
BUDGET = int(float(os.environ.get("KINDI_CARD_GB", "10.0")) * 1e9)
TRACE = None
GRAPH = int(os.environ.get("KINDI_GRAPH", "0"))
# NB: stage-skipping probes are not used here - removing a stage changes the chosen tokens, hence the
# routing and the expert working set, so their deltas are not attributable costs.
PROF_L = int(os.environ.get("KINDI_PROF_L", "-1"))
FUSE = int(os.environ.get("KINDI_FUSE", "0"))   # per-layer marks; each includes host launch time
PROF_L = int(os.environ.get("KINDI_PROF_L", "-1"))
FUSE = int(os.environ.get("KINDI_FUSE", "0"))
scale = 1.0 / hd ** 0.5
invf = cp.asarray(m.inv_freq.float().numpy())
posd = cp.zeros(1, cp.int32)
print("H=%d L=%d nh=%d nkv=%d hd=%d nexp=%d nused=%d fd=%d ctx=%d slots=%d" % (
    H, L, nh, nkv, hd, n_exp, nused, fd, CTX, SLOTS), flush=True)


def dense(name):
    mm, base, ne, ty = W.t[name]
    cols = int(ne[0])
    rows = int(ne[1]) if len(ne) > 1 else 1
    return cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(ty, cols) * rows, base)), ty, rows, cols


def vec(name):
    return cp.asarray(W.get(name).float().numpy().reshape(-1))


t0 = time.perf_counter()
layers = []
for l in range(L):
    p = "blk.%d." % l
    d = {"an": vec(p + "attn_norm.weight"), "fn": vec(p + "ffn_norm.weight"),
         "qn": vec(p + "attn_q_norm.weight"), "kn": vec(p + "attn_k_norm.weight")}
    for k in ("q", "k", "v", "o"):
        d[k], d["ty_" + k], _, _ = dense(p + {"q": "attn_q", "k": "attn_k", "v": "attn_v",
                                              "o": "attn_output"}[k] + ".weight")
    d["router"], d["ty_r"], _, _ = dense(p + "ffn_gate_inp.weight")
    mm, base, ne, ty = W.t[p + "ffn_gate_exps.weight"]
    d["g"] = (mm, base, Q.nbytes(ty, int(ne[0])) * int(ne[1]), int(ne[0]), int(ne[1]), ty)
    mm, base, ne, ty = W.t[p + "ffn_up_exps.weight"]
    d["u"] = (mm, base, Q.nbytes(ty, int(ne[0])) * int(ne[1]), ty)
    mm, base, ne, ty = W.t[p + "ffn_down_exps.weight"]
    d["d"] = (mm, base, Q.nbytes(ty, int(ne[0])) * int(ne[1]), int(ne[0]), int(ne[1]), ty)
    eb = d["g"][2]
    d["wg"] = cp.zeros(eb * SLOTS, np.uint8); d["wu"] = cp.zeros(eb * SLOTS, np.uint8)
    d["wd"] = cp.zeros(d["d"][2] * SLOTS, np.uint8)
    d["sm_np"] = np.full(n_exp, -1, np.int32); d["sm"] = cp.asarray(d["sm_np"])
    d["map"] = {}; d["slot_expert"] = {}; d["next"] = 0
    d["kc"] = cp.zeros((CTX, nkv, hd), cp.float32); d["vc"] = cp.zeros((CTX, nkv, hd), cp.float32)
    layers.append(d)
out_w, out_ty, out_rows, out_cols = dense("output.weight")
out_norm = vec("output_norm.weight")
print("dense uploaded in %.1f s" % (time.perf_counter() - t0), flush=True)

xq = cp.zeros(H, cp.int8); xs = cp.zeros(H // 32, cp.float32); xa = cp.zeros(H // 32, cp.int32)
qg = cp.zeros(nh * hd, cp.float32); kk = cp.zeros(nkv * hd, cp.float32); vv = cp.zeros(nkv * hd, cp.float32)
o = cp.zeros(nh * hd, cp.float32)
oq = cp.zeros(nh * hd, cp.int8); os_ = cp.zeros(nh * hd // 32, cp.float32); oa = cp.zeros(nh * hd // 32, cp.int32)
h = cp.zeros(H, cp.float32); x = cp.zeros(H, cp.float32); y = cp.zeros(H, cp.float32)
r = cp.zeros(n_exp, cp.float32); idx = cp.zeros(nused, cp.int32); wt = cp.zeros(nused, cp.float32)
pslot = cp.zeros(nused, cp.int32); ptok = cp.zeros(nused, cp.int32); pwt = cp.zeros(nused, cp.float32)
he = cp.zeros(nused * fd, cp.float32); hq = cp.zeros(nused * fd, cp.int8)
hs = cp.zeros(nused * fd // 32, cp.float32); ha = cp.zeros(nused * fd // 32, cp.float32)
parts = cp.zeros(nused * H, cp.float32); yexp = cp.zeros(H, cp.float32)
logits = cp.zeros(out_rows, cp.float32)
uploads = [0]
ss = cp.zeros(n_exp + 1, cp.int32); sl = cp.zeros(n_exp, cp.int32)


def ensure(l, e, pinned):
    """the expert's slot; a new one is taken from the round-robin, never one already used by this token"""
    d = layers[l]
    s = d["map"].get(e)
    if s is not None:
        pinned.add(s)
        return s
    for _ in range(SLOTS):
        s = d["next"]; d["next"] = (d["next"] + 1) % SLOTS
        if s not in pinned:
            break
    else:
        s = d["next"]; d["next"] = (d["next"] + 1) % SLOTS
    old = d["slot_expert"].get(s)
    if old is not None:
        del d["map"][old]; d["sm_np"][old] = -1
    mm, base, eb, cols, rows, ty = d["g"]
    d["wg"][s * eb:(s + 1) * eb] = cp.asarray(np.frombuffer(mm, np.uint8, eb, base + e * eb))
    mm, base, eb2, ty2 = d["u"]
    d["wu"][s * eb:(s + 1) * eb] = cp.asarray(np.frombuffer(mm, np.uint8, eb, base + e * eb))
    mm, base, ebd, cols_d, rows_d, tyd = d["d"]
    d["wd"][s * ebd:(s + 1) * ebd] = cp.asarray(np.frombuffer(mm, np.uint8, ebd, base + e * ebd))
    d["slot_expert"][s] = e; d["map"][e] = s; d["sm_np"][e] = s
    pinned.add(s)
    d["sm"][...] = cp.asarray(d["sm_np"])
    uploads[0] += 1
    return s


def gmv(w, ty, rows, cols, xqq, xss, xaa, xf, out, ldy):
    nb = cols // 32
    if ty == 8:
        K.gemmT8(w, rows, cols, xqq, xss, out, 1, ldy)
        return
    if ty == 0:
        K.f32mvT(w, rows, cols, xf, out, 1, ldy)
        return
    K.mv4k(ty, w, rows, cols, xqq, xss, xaa, out)


def step(tok, pos):
    h[...] = cp.asarray(W.rows("token_embd.weight", [tok]).float().numpy()[0])
    posd[...] = pos
    if GRAPH == 1:
        cp.cuda.runtime.graphLaunch(ex_h[0], st_h[0].ptr)
        st_h[0].synchronize()
        return cp.asnumpy(logits)
    step_dev()
    return cp.asnumpy(logits)


def step_dev():
    prof = {}
    for l in range(L):
        d = layers[l]
        tp = [None]
        if l == PROF_L:
            cp.cuda.runtime.deviceSynchronize(); tp[0] = time.perf_counter()

        def mk(nm):
            if tp[0] is None:
                return
            cp.cuda.runtime.deviceSynchronize()
            now = time.perf_counter()
            prof[nm] = prof.get(nm, 0.0) + now - tp[0]
            tp[0] = now
        if FUSE:
            K.rmsq8(h, d["an"], x, H, 1, eps, xq, xs, xa)
        else:
            K.rms(h, d["an"], x, H, eps)
            K.q8_into(x, H, xq, xs, xa)
        mk("norm+q8")
        if True:
            if FUSE:
                K.qkv(d, H, xq, xs, xa, qg, kk, vv, nh, nkv, hd)
            else:
                gmv(d["q"], d["ty_q"], nh * hd, H, xq, xs, xa, x, qg, nh * hd)
                gmv(d["k"], d["ty_k"], nkv * hd, H, xq, xs, xa, x, kk, nkv * hd)
                gmv(d["v"], d["ty_v"], nkv * hd, H, xq, xs, xa, x, vv, nkv * hd)
            K.attn_ng(qg, kk, vv, d["qn"], d["kn"], invf, posd, d["kc"], d["vc"], o, nh, nkv, hd, hd, eps, scale)
            K.q8_into(o, nh * hd, oq, os_, oa)
            gmv(d["o"], d["ty_o"], H, nh * hd, oq, os_, oa, o, y, H)
            K.addscale(h, y, x, H, 1.0)
        mk("attention")
        mk("ffn norm")
        if FUSE:
            K.rmsq8(x, d["fn"], h, H, 1, eps, xq, xs, xa)
        else:
            K.rms(x, d["fn"], h, H, eps)
            K.q8_into(h, H, xq, xs, xa)
        gmv(d["router"], d["ty_r"], n_exp, H, xq, xs, xa, h, r, n_exp)
        K.topk(r, n_exp, nused, idx, wt)
        mk("router+topk")
        if MODE == "plan":
            K.route(idx, d["sm"], wt, nused, 1, pslot, ptok, pwt, d["nsl"], ss, sl)
        else:
            ids = cp.asnumpy(idx).tolist(); ws = cp.asnumpy(wt)
            if TRACE is not None:
                for e in ids:
                    TRACE[l][e] += 1.0
            pinned = set()
            slots = [ensure(l, e, pinned) for e in ids]
            for i in range(nused):
                pslot[i] = slots[i]; ptok[i] = 0; pwt[i] = ws[i]
        mk("route")
        K.gate_upT(d["g"][5], d["wg"], d["wu"], fd, H, xq, xs, xa, pslot, ptok, nused, he)
        K.q8_into(he, nused * fd, hq, hs, ha)
        mk("gate_up+q8")
        K.downT(d["d"][5], d["wd"], H, fd, hq, hs, ha, pslot, nused, parts)
        K.combineT(parts, pwt, ptok, nused, H, 1, yexp)
        mk("down")
        K.addscale(x, yexp, h, H, 1.0)
        mk("combine")
    K.rms(h, out_norm, x, H, eps)
    K.q8_into(x, H, xq, xs, xa)
    K.mv4k(out_ty, out_w, out_rows, H, xq, xs, xa, logits)
    if PROF_L >= 0:
        cp.cuda.runtime.deviceSynchronize()
        print("layer %d stages (ms): %s" % (PROF_L, {k: round(1000 * v, 3) for k, v in prof.items()}), flush=True)


def setup_plan():
    """usage-plan resident set: contiguous slots per layer, device slot map, one upload of the set"""
    from kindi.moe import MoESpec, Usage, plan
    import json
    eb = {l: 2 * layers[l]["g"][2] + layers[l]["d"][2] for l in range(L)}
    spec = MoESpec(range(L), n_exp, nused, eb)
    use = Usage.load(spec, USAGE)
    print("usage: %s" % use.describe(), flush=True) if hasattr(use, "describe") else None
    pl = plan(spec, use, BUDGET, min_card=nused)
    print("plan: %s" % pl.describe(), flush=True)
    t0 = time.perf_counter(); total = 0
    for l in range(L):
        d = layers[l]
        sets = [int(e) for e in pl.on(l, "card")]
        nsl = len(sets); d["nsl"] = nsl; total += nsl
        mm, base, ebg, cols, rows, tyg = d["g"]
        mmu, baseu, ebu, tyu = d["u"]
        mmd, based, ebd, colsd, rowsd, tyd = d["d"]
        d["wg"] = cp.zeros(ebg * nsl, np.uint8)      # one contiguous slot per resident expert
        d["wu"] = cp.zeros(ebg * nsl, np.uint8)
        d["wd"] = cp.zeros(ebd * nsl, np.uint8)
        sm = np.full(n_exp, -1, np.int32)
        for i, e in enumerate(sets):
            sm[e] = i
        d["sm"][...] = cp.asarray(sm)
        for i, e in enumerate(sets):
            d["wg"][i * ebg:(i + 1) * ebg] = cp.asarray(np.frombuffer(mm, np.uint8, ebg, base + e * ebg))
            d["wu"][i * ebg:(i + 1) * ebg] = cp.asarray(np.frombuffer(mmu, np.uint8, ebu, baseu + e * ebu))
            d["wd"][i * ebd:(i + 1) * ebd] = cp.asarray(np.frombuffer(mmd, np.uint8, ebd, based + e * ebd))
    cp.cuda.runtime.deviceSynchronize()
    print("resident: %d experts, %.2f GB, uploaded in %.1f s" % (
        total, total * 3.06e6 / 1e9, time.perf_counter() - t0), flush=True)


if __name__ == "__main__":
    if MODE == "calib":
        TRACE = {l: np.zeros(n_exp, np.float64) for l in range(L)}
    if MODE == "plan":
        setup_plan()
    ex_h = [None]; st_h = [None]
    if GRAPH == 1 and MODE == "plan":
        st = cp.cuda.Stream()
        st.begin_capture()
        with st:
            step_dev()
        g = st.end_capture()
        ex_h[0] = cp.cuda.runtime.cudaGraphInstantiate(g)
        st_h[0] = st
        print("graph captured for the 84-layer token", flush=True)
    t0 = time.perf_counter()
    lg = None
    for pos, tk in enumerate(PROMPT):
        lg = step(tk, pos)
    cp.cuda.runtime.deviceSynchronize()
    print("prompt %d tokens in %.2f s (%.1f ms/token), %d expert uploads" % (
        len(PROMPT), time.perf_counter() - t0, 1000 * (time.perf_counter() - t0) / len(PROMPT), uploads[0]), flush=True)
    print("card top5 %s" % np.argsort(-lg)[:5].tolist(), flush=True)
    # greedy continuation (card only)
    toks = []
    t0 = time.perf_counter()
    for i in range(int(os.environ.get("KINDI_GEN", "6"))):
        tk = int(np.argmax(lg))
        toks.append(tk)
        lg = step(tk, len(PROMPT) + i)
    dt = time.perf_counter() - t0
    print("generated %d tokens in %.2f s (%.1f ms/token) -> %s" % (
        len(toks), dt, 1000 * dt / len(toks), toks), flush=True)
    try:
        from kindi.gguf import GGUF
        from kindi.lightning_tokenizer import LightningTokenizer
        tokz = LightningTokenizer(GGUF(P).kv, user_defined=True)
        print("text: %r" % tokz.decode(toks))
    except Exception as e:                      # noqa: BLE001
        print("(decode skipped: %s)" % e)
    if MODE == "calib":
        from kindi.moe import MoESpec, Usage
        import json
        eb = {l: 2 * layers[l]["g"][2] + layers[l]["d"][2] for l in range(L)}
        spec = MoESpec(range(L), n_exp, nused, eb)
        u = Usage(spec)
        u.counts = {l: [float(x) for x in TRACE[l]] for l in range(L)}
        u.save(USAGE)
        print("usage saved to %s" % USAGE, flush=True)
    if os.environ.get("KINDI_REF"):
        t0 = time.perf_counter()
        rl = m.logits(PROMPT, last_n=1).numpy()[-1]
        print("ref argmax %d top5 %s in %.0f s" % (int(np.argmax(rl)), np.argsort(-rl)[:5].tolist(),
                                                   time.perf_counter() - t0))
