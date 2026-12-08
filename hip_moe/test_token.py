"""The whole qwen35moe token on the card, one layer at a time (eager first, then graphed).

Only the routed experts of each layer are uploaded (8 of 256) - the measured requirement.
Run: python hip_moe/test_token.py
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from kindi.qwen35moe_ref import Model
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf")
PROMPT = [760, 6511, 314, 9338, 369]
CTX = 512


def main():
    m = Model(P)
    K = Kernels()
    H, L = m.H, m.L
    nh, nkv, hd, rdim = m.nh, m.nkv, m.hd, m.rope_dim
    nk, nv, dk, dv = m.ssm_groups, m.ssm_heads, m.ssm_state, 128
    eps, nused, n_exp, fd = m.eps, m.n_used, m.n_exp, 512
    kw = 4
    scale = 1.0 / (hd ** 0.5)
    invf = cp.asarray(m.inv_freq.float().numpy())
    attn_layers = [l for l in range(L) if (l + 1) % m.interval == 0]
    print("L=%d attn=%s fd=%d nused=%d" % (L, attn_layers, fd, nused))

    def raw(name, rows=None):
        mm, base, ne, ty = m.w.t[name]
        cols = int(ne[0]); rr = int(ne[1]) if len(ne) > 1 else 1
        n = Q.nbytes(ty, cols) * rr * (int(ne[2]) if len(ne) > 2 else 1)
        return np.frombuffer(mm, np.uint8, n, base)

    def up(name):                       # a dense matrix into a device tensor
        mm, base, ne, ty = m.w.t[name]
        cols, rows = int(ne[0]), int(ne[1])
        return cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(ty, cols) * rows, base)), ty, rows, cols

    def upv(name):                      # a 1-D tensor kept in the file's type (no decode)
        mm, base, ne, ty = m.w.t[name]
        n = Q.nbytes(ty, ne[0])
        return cp.asarray(np.frombuffer(mm, np.uint8, n, base)), ty, int(ne[0])

    def f32(name):
        return cp.asarray(m.w.get(name).float().numpy().reshape(-1))

    w = {}
    for l in range(L):
        pre = "blk.%d." % l
        d = {"attn_norm": f32(pre + "attn_norm.weight"), "post_norm": f32(pre + "post_attention_norm.weight"),
             }
        d["router"], d["ty_router"], _, _ = up(pre + "ffn_gate_inp.weight")
        d["sh_g"], d["ty_sh_g"], _ = upv(pre + "ffn_gate_inp_shexp.weight")
        d["sh_gate"], d["ty_sh_gate"], _, _ = up(pre + "ffn_gate_shexp.weight")
        d["sh_up"], d["ty_sh_up"], _, _ = up(pre + "ffn_up_shexp.weight")
        d["sh_down"], d["ty_sh_down"], _, _ = up(pre + "ffn_down_shexp.weight")
        if l in attn_layers:
            d["q"], d["ty_q"], _, _ = up(pre + "attn_q.weight")
            d["k"], d["ty_k"], _, _ = up(pre + "attn_k.weight")
            d["v"], d["ty_v"], _, _ = up(pre + "attn_v.weight")
            d["o"], d["ty_o"], _, _ = up(pre + "attn_output.weight")
            d["qn"], d["kn"] = f32(pre + "attn_q_norm.weight"), f32(pre + "attn_k_norm.weight")
            d["kc"] = cp.zeros((CTX, nkv, hd), dtype=cp.float32)
            d["vc"] = cp.zeros((CTX, nkv, hd), dtype=cp.float32)
        else:
            d["qkv"], d["ty_qkv"], _, _ = up(pre + "attn_qkv.weight")
            d["agate"], d["ty_agate"], _, _ = up(pre + "attn_gate.weight")
            d["beta"], d["ty_beta"], _, _ = up(pre + "ssm_beta.weight")
            d["alpha"], d["ty_alpha"], _, _ = up(pre + "ssm_alpha.weight")
            d["cw"] = cp.asarray(m.w.get(pre + "ssm_conv1d.weight").float().numpy().reshape(-1))
            d["ssma"], d["dtb"] = f32(pre + "ssm_a"), f32(pre + "ssm_dt.bias")
            d["ssm_norm"] = f32(pre + "ssm_norm.weight")
            d["ssm_out"], d["ty_ssm_out"], _, _ = up(pre + "ssm_out.weight")
            d["prev"] = cp.zeros((kw - 1, 8192), dtype=cp.float32)
            d["S"] = cp.zeros((nv, dk, dv), dtype=cp.float32)
        # expert bytes per layer (types and sizes checked once)
        mm, base, ne, ty = m.w.t[pre + "ffn_gate_exps.weight"]
        d["ty_g"], d["eb_g"], d["eb_u"], d["eb_d"] = ty, Q.nbytes(ty, ne[0]) * ne[1], 0, 0
        mm, base, ne, ty = m.w.t[pre + "ffn_down_exps.weight"]
        d["ty_d"], d["eb_d"] = ty, Q.nbytes(ty, ne[0]) * ne[1]
        d["eb_u"] = d["eb_g"]
        w[l] = d
    out_w, out_ty, out_rows, out_cols = up("output.weight")
    out_norm = f32("output_norm.weight")

    # the usage-placed per-layer resident set (kindi/moe.plan): slot = position in the usage order
    from kindi.moe import MoESpec, Usage, plan
    spec = MoESpec(range(L), n_exp, nused, {l: w[l]["eb_g"] + w[l]["eb_u"] + w[l]["eb_d"] for l in range(L)})
    upath = os.environ.get("KINDI_QXG_USAGE") or os.path.join(ROOT, "kindi", "qwen35moe-experts.json")
    use = Usage.load(spec, upath)
    SLOTS = int(os.environ.get("KINDI_MOE_SLOTS", "0"))
    n_card = int(float(os.environ.get("KINDI_MOE_CARD_GB", "8.0")) * 1e9)
    if SLOTS:
        n_card = SLOTS * (sum(w[l]["eb_g"] + w[l]["eb_u"] + w[l]["eb_d"] for l in [0])) * L
    pl = plan(spec, use, n_card, min_card=nused)
    print("plan: %s" % pl.describe())
    slotmap = cp.full((L, n_exp), -1, dtype=cp.int32)
    t_up = time.perf_counter()
    for l in range(L):
        sets = pl.on(l, "card")[:SLOTS] if SLOTS else pl.on(l, "card")
        for key, name in (("wg", "ffn_gate_exps.weight"), ("wu", "ffn_up_exps.weight"), ("wd", "ffn_down_exps.weight")):
            mm, base, ne, ty = m.w.t["blk.%d.%s" % (l, name)]
            eb = Q.nbytes(ty, ne[0]) * ne[1]
            raw = np.empty(eb * len(sets), np.uint8)
            for s_, e_ in enumerate(sets):
                raw[s_ * eb:(s_ + 1) * eb] = np.frombuffer(mm, np.uint8, eb, base + int(e_) * eb)
            w[l][key] = cp.asarray(raw)
        sm = np.full(n_exp, -1, np.int32)
        for s_, e_ in enumerate(sets):
            sm[int(e_)] = s_
        slotmap[l] = cp.asarray(sm)
    n_res = sum(len(pl.on(l, "card")) for l in range(L))
    slotmap_host = [cp.asnumpy(slotmap[l]) for l in range(L)]
    slot_count = {l: len(pl.on(l, "card")[:SLOTS]) if SLOTS else 0 for l in range(L)}
    stream_next = {l: slot_count[l] for l in range(L)}
    cpu = None
    if os.environ.get("KINDI_MOE_EXACT") == "1":
        from kindi import qx_cpu
        t_cpu = time.perf_counter()
        cpu = qx_cpu.Experts(P, cpu_list=os.environ.get("KINDI_MOE_CPUS", "0-11"))
        print("CPU expert tier ready in %.1f s" % (time.perf_counter() - t_cpu))
    print("resident: %d experts, %.2f GB, uploaded in %.1f s" % (
        n_res, sum(len(pl.on(l, "card")) * (w[l]["eb_g"] + w[l]["eb_u"] + w[l]["eb_d"]) for l in range(L)) / 1e9,
        time.perf_counter() - t_up))

    # fixed per-layer activation buffers
    buf = dict(h=cp.empty(H, cp.float32), x=cp.empty(H, cp.float32), y=cp.empty(H, cp.float32),
               o=cp.empty(nh * hd, cp.float32), qg=cp.empty(2 * nh * hd, cp.float32),
               kk=cp.empty(nkv * hd, cp.float32), vv=cp.empty(nkv * hd, cp.float32),
               qkv=cp.empty(8192, cp.float32), z=cp.empty(nv * dv, cp.float32),
               b=cp.empty(32, cp.float32), a=cp.empty(32, cp.float32),
               r=cp.empty(256, cp.float32), idx=cp.empty(nused, cp.int32), wt=cp.empty(nused, cp.float32),
               xq=cp.empty(H, cp.int8), xs=cp.empty(H // 32, cp.float32), xa=cp.empty(H // 32, cp.int32),
               he=cp.empty(nused * fd, cp.float32), hq=cp.empty(nused * fd, cp.int8),
               hs=cp.empty(nused * fd // 32, cp.float32), ha=cp.empty(nused * fd // 32, cp.int32),
               yexp=cp.empty(H, cp.float32), shg=cp.empty(fd, cp.float32), shu=cp.empty(fd, cp.float32),
               shh=cp.empty(fd, cp.float32), ysh=cp.empty(H, cp.float32), sg=cp.empty(1, cp.float32),
               logits=cp.empty(out_rows, cp.float32), posd=cp.zeros(1, cp.int32),
               slot=cp.empty(nused, cp.int32), wte=cp.empty(nused, cp.float32),
               cpu_part=cp.empty(H, cp.float32),
               oq=cp.empty(nv * dv, cp.int8), os=cp.empty(nv * dv // 32, cp.float32),
               oa=cp.empty(nv * dv // 32, cp.int32),
               shq=cp.empty(fd, cp.int8), shs=cp.empty(fd // 32, cp.float32),
               sha=cp.empty(fd // 32, cp.int32))
    idx8 = cp.asarray(np.arange(nused, dtype=np.int32))

    def dmv(d, key, rows, cols, xq, xs, xa, xf, y):
        ty = d["ty_" + key]
        if ty == 8:
            K.mv8i(d[key], rows, cols, xq, xs, y)
        elif ty == 0:                     # F32: 4 bytes per value, a different kernel entirely
            K.f32mv(d[key], rows, cols, xf, y)
        elif ty == 1:                     # F16 (Tiel-APEX ssm_beta/alpha)
            K.f16mv(d[key], rows, cols, xf, y)
        elif ty == 30:                    # BF16 (the MTP block's routers)
            K.bf16mv(d[key], rows, cols, xf, y)
        else:
            K.mv4k(ty, d[key], rows, cols, xq, xs, xa, y)

    def set_experts(l, ids):
        d = w[l]
        for key, name in (("wg", "ffn_gate_exps.weight"), ("wu", "ffn_up_exps.weight"), ("wd", "ffn_down_exps.weight")):
            mm, base, ne, ty = m.w.t["blk.%d.%s" % (l, name)]
            eb = Q.nbytes(ty, ne[0]) * ne[1]
            b_ = np.empty(eb * nused, np.uint8)
            for s, e in enumerate(ids):
                b_[s * eb:(s + 1) * eb] = np.frombuffer(mm, np.uint8, eb, base + int(e) * eb)
            d[key] = cp.asarray(b_)

    CAL = {"static": False, "ids": {}}
    TRACE = {"on": bool(os.environ.get("KINDI_MOE_TRACE")),
             "counts": {l: np.zeros(n_exp, np.int64) for l in range(L)}}

    def step(h, pos, write_pos=True):
        for l in range(L):
            d = w[l]
            K.rms(buf["h"], d["attn_norm"], buf["x"], H, eps)
            K.q8_into(buf["x"], H, buf["xq"], buf["xs"], buf["xa"])
            if l in attn_layers:
                dmv(d, "q", 2 * nh * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["qg"])
                dmv(d, "k", nkv * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["kk"])
                dmv(d, "v", nkv * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["vv"])
                if write_pos:
                    buf["posd"][...] = pos
                K.attn(buf["qg"], buf["kk"], buf["vv"], d["qn"], d["kn"], invf, buf["posd"], d["kc"], d["vc"],
                       buf["o"], nh, nkv, hd, rdim, eps, scale)
                K.q8_into(buf["o"], nh * hd, buf["oq"], buf["os"], buf["oa"])
                dmv(d, "o", H, nh * hd, buf["oq"], buf["os"], buf["oa"], buf["o"], buf["y"])
            else:
                dmv(d, "qkv", 8192, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["qkv"])
                dmv(d, "agate", nv * dv, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["z"])
                dmv(d, "beta", 32, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["b"])
                dmv(d, "alpha", 32, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["a"])
                if os.environ.get("KINDI_MOE_DEBUG") and l < 3:
                    cp.cuda.runtime.deviceSynchronize()
                    print("    gdn l%d: |qkv| %.3f |z| %.3f |b| %.3f |a| %.3f |cw| %.3f" % (
                        l, float(cp.linalg.norm(buf["qkv"])), float(cp.linalg.norm(buf["z"])),
                        float(cp.linalg.norm(buf["b"])), float(cp.linalg.norm(buf["a"])),
                        float(cp.linalg.norm(d["cw"]))))
                K.gdn(buf["qkv"], buf["z"], buf["b"], buf["a"], d["cw"], d["prev"], kw, d["ssma"], d["dtb"],
                      d["ssm_norm"], d["S"], buf["o"], nk, nv, dk, dv, 8192, eps)
                if os.environ.get("KINDI_MOE_DEBUG") and l < 3:
                    cp.cuda.runtime.deviceSynchronize()
                    print("    gdn l%d: |o| %.3f |S| %.3f" % (l, float(cp.linalg.norm(buf["o"])), float(cp.linalg.norm(d["S"]))))
                K.q8_into(buf["o"], nv * dv, buf["oq"], buf["os"], buf["oa"])
                dmv(d, "ssm_out", H, nv * dv, buf["oq"], buf["os"], buf["oa"], buf["o"], buf["y"])
                if os.environ.get("KINDI_MOE_DEBUG") and l < 2:
                    cp.cuda.runtime.deviceSynchronize(); print("    l%d ssm_out |y| %.3f" % (l, float(cp.linalg.norm(buf["y"]))))
            K.addscale(buf["h"], buf["y"], buf["x"], H, 1.0)
            K.rms(buf["x"], d["post_norm"], buf["h"], H, eps)
            K.q8_into(buf["h"], H, buf["xq"], buf["xs"], buf["xa"])
            dmv(d, "router", 256, H, buf["xq"], buf["xs"], buf["xa"], buf["h"], buf["r"])
            K.topk(buf["r"], 256, nused, buf["idx"], buf["wt"])
            if TRACE["on"]:
                ids = cp.asnumpy(buf["idx"])
                for e in ids:
                    TRACE["counts"][l][int(e)] += 1
            if SLOTS:
                ids_h = cp.asnumpy(buf["idx"])
                sm = slotmap_host[l]
                changed = False
                for e in ids_h:
                    e = int(e)
                    if sm[e] < 0:
                        sl_ = stream_next[l] % max(slot_count[l], 1)
                        stream_next[l] += 1
                        for key, nm in (("wg", "ffn_gate_exps.weight"), ("wu", "ffn_up_exps.weight"),
                                        ("wd", "ffn_down_exps.weight")):
                            mm, base, ne, ty = m.w.t["blk.%d.%s" % (l, nm)]
                            eb = Q.nbytes(ty, ne[0]) * ne[1]
                            raw = np.frombuffer(mm, np.uint8, eb, base + e * eb)
                            K.upload_pinned(raw, w[l][key], sl_ * eb)
                        old = np.where(sm == sl_)[0]
                        if len(old):
                            sm[int(old[0])] = -1
                        sm[e] = sl_
                        changed = True
                if changed:
                    slotmap[l] = cp.asarray(sm)
            K.lookup(buf["idx"], slotmap[l], nused, buf["slot"], buf["wt"], buf["wte"])
            if cpu is not None:
                ids_h = cp.asnumpy(buf["idx"]); wt_h = cp.asnumpy(buf["wt"])
                sm = slotmap_host[l]
                miss = [(int(e), float(w)) for e, w in zip(ids_h, wt_h) if sm[int(e)] < 0]
                if miss:
                    mi = np.array([m[0] for m in miss], np.int32)[None]
                    mw = np.array([m[1] for m in miss], np.float32)[None]
                    part = cpu.forward(l, cp.asnumpy(buf["h"])[None], mi, mw)
                    buf["cpu_part"][...] = cp.asarray(part[0])
                    K.addscale(buf["yexp"], buf["cpu_part"], buf["yexp"], H, 1.0)
            K.gate_up_into(d["ty_g"], d["wg"], d["wu"], buf["slot"], nused, fd, H, buf["xq"], buf["xs"], buf["xa"], buf["he"])
            K.q8_into(buf["he"], nused * fd, buf["hq"], buf["hs"], buf["ha"])
            if os.environ.get("KINDI_MOE_DEBUG") and l < 2:
                cp.cuda.runtime.deviceSynchronize(); print("    l%d he |%.3f| types %d/%d" % (
                    l, float(cp.linalg.norm(buf["he"])), d["ty_g"], d["ty_d"]))
            K.down_into(d["ty_d"], d["wd"], buf["slot"], nused, H, fd, buf["hq"], buf["hs"], buf["ha"], buf["wte"], buf["yexp"])
            if os.environ.get("KINDI_MOE_DEBUG") and l < 2:
                cp.cuda.runtime.deviceSynchronize(); print("    l%d after down |yexp| %.3f" % (l, float(cp.linalg.norm(buf["yexp"]))))
            dmv(d, "sh_gate", fd, H, buf["xq"], buf["xs"], buf["xa"], buf["h"], buf["shg"])
            dmv(d, "sh_up", fd, H, buf["xq"], buf["xs"], buf["xa"], buf["h"], buf["shu"])
            K.silu_mul(buf["shg"], buf["shu"], buf["shh"], fd)
            K.q8_into(buf["shh"], fd, buf["shq"], buf["shs"], buf["sha"])
            dmv(d, "sh_down", H, fd, buf["shq"], buf["shs"], buf["sha"], buf["shh"], buf["ysh"])
            dmv(d, "sh_g", 1, H, buf["xq"], buf["xs"], buf["xa"], buf["h"], buf["sg"])
            K.addgated(buf["yexp"], buf["ysh"], buf["sg"], buf["y"], H)
            K.addscale(buf["x"], buf["y"], buf["h"], H, 1.0)
            if os.environ.get("KINDI_MOE_DEBUG") and (l < 3 or l == L - 1):
                cp.cuda.runtime.deviceSynchronize()
                print("  layer %2d: |x_pre| %.3f |y_attn| %.3f |h| %.3f |y_exp| %.3f" % (
                    l, float(cp.linalg.norm(buf["x"])), float(cp.linalg.norm(buf["y"])),
                    float(cp.linalg.norm(buf["h"])), float(cp.linalg.norm(buf["yexp"]))))
        K.rms(buf["h"], out_norm, buf["x"], H, eps)
        K.q8_into(buf["x"], H, buf["xq"], buf["xs"], buf["xa"])
        if out_ty == 8:
            K.mv8i(out_w, out_rows, out_cols, buf["xq"], buf["xs"], buf["logits"])
        elif out_ty == 0:
            K.f32mv(out_w, out_rows, out_cols, buf["x"], buf["logits"])
        else:
            K.mv4k(out_ty, out_w, out_rows, out_cols, buf["xq"], buf["xs"], buf["xa"], buf["logits"])
        return buf["logits"]

    # prompt: read the embedding rows and step through the 5 ids
    t0 = time.perf_counter()
    nxt = None
    for pos, tok in enumerate(PROMPT):
        h = cp.asarray(m.w.rows("token_embd.weight", [tok]).float().numpy()[0])
        buf["h"][...] = h
        lg = step(buf["h"], pos)
        lg_h = cp.asnumpy(lg)
        nxt = int(np.argmax(lg_h))
        print("pos %d tok %d -> argmax %d  (top5 %s)" % (pos, tok, nxt, np.argsort(-lg_h)[:5].tolist()))
    dt = time.perf_counter() - t0
    print("5-token prompt eager: %.1f ms/token" % (1000 * dt / len(PROMPT)))
    print("first generated token: %d (reference 11751)" % nxt)
    if os.environ.get("KINDI_MOE_H_DUMP"):
        # the hidden state after the last layer for the last prompt token, and the token it predicts:
        # exactly what the MTP drafter consumes
        np.savez(os.environ["KINDI_MOE_H_DUMP"], h=cp.asnumpy(buf["h"]), nxt=np.int32(nxt))
        print("hidden state dumped to %s (norm %.4f)" % (
            os.environ["KINDI_MOE_H_DUMP"], float(np.linalg.norm(cp.asnumpy(buf["h"])))))

    if TRACE["on"]:
        from kindi.gguf import GGUF
        from kindi.lightning_tokenizer import LightningTokenizer
        from kindi.moe import MoESpec, Usage, plan
        tok = LightningTokenizer(GGUF(P).kv, user_defined=True)
        text = open(os.path.join(ROOT, "docs", "A3B.md"), encoding="utf-8").read()
        tids = tok.encode(text, special=True)[:int(os.environ.get("KINDI_MOE_TRACE_N", "120"))]
        print("usage trace: %d tokens of docs/A3B.md" % len(tids))
        for pos, t in enumerate(tids):
            buf["h"][...] = cp.asarray(m.w.rows("token_embd.weight", [t]).float().numpy()[0])
            step(buf["h"], pos % CTX)
        eb = w[0]["eb_g"] + w[0]["eb_u"] + w[0]["eb_d"]
        spec = MoESpec(range(L), n_exp, nused, eb)
        u = Usage(spec)
        u.counts = {l: [float(c) for c in TRACE["counts"][l]] for l in range(L)}
        u.save(os.environ["KINDI_MOE_TRACE"])
        for l in (0, 1, 2, 20, 39):
            c = TRACE["counts"][l]
            tot = max(float(c.sum()), 1.0)
            print("layer %2d: top8 share %.3f  distinct experts chosen %d/256  max count %d" % (
                l, float(np.sort(c)[-8:].sum()) / tot, int((c > 0).sum()), int(c.max())))
        pl = plan(spec, u, int(9.0e9), min_card=8)
        print("plan (9 GB for experts, min 8/layer): %s" % pl.describe())
        print("saved:", os.environ["KINDI_MOE_TRACE"], "%.1f KB" % (os.path.getsize(os.environ["KINDI_MOE_TRACE"]) / 1024))
        return

    # ---- graph: the expert sets from the calibration pass stay resident; the token runs as one graph
    if SLOTS:
        print("streaming: %d slots/layer (%.2f GB resident), on-demand uploads: %.1f ms/token -> %.2f tok/s" % (
            SLOTS, sum(w[l]["eb_g"] + w[l]["eb_u"] + w[l]["eb_d"] for l in range(L)) * SLOTS / 1e9,
            1000 * dt / len(PROMPT), len(PROMPT) / dt))
        return
    if cpu is not None:
        print("exact path (every pick computed, CPU fallback for the misses): %.1f ms/token -> %.2f tok/s" % (
            1000 * dt / len(PROMPT), len(PROMPT) / dt))
        return
    # (the plan's resident sets are already uploaded; nothing per token is uploaded)
    h = cp.asarray(m.w.rows("token_embd.weight", [nxt]).float().numpy()[0])
    buf["h"][...] = h
    buf["posd"][...] = len(PROMPT)
    st = cp.cuda.Stream()
    st.begin_capture()
    with st:
        step(buf["h"], len(PROMPT), write_pos=False)
    g = st.end_capture()
    ex = cp.cuda.runtime.cudaGraphInstantiate(g)
    cp.cuda.runtime.graphLaunch(ex, st.ptr); st.synchronize()
    lg_g = cp.asnumpy(buf["logits"])
    print("graph first token after 11751: argmax %d (reference 13)" % int(np.argmax(lg_g)))
    if os.environ.get("KINDI_MOE_PREFILL"):
        from kindi.gguf import GGUF
        from kindi.lightning_tokenizer import LightningTokenizer
        tok = LightningTokenizer(GGUF(P).kv, user_defined=True)
        text = open(os.path.join(ROOT, "docs", "A3B.md"), encoding="utf-8").read()
        n = int(os.environ["KINDI_MOE_PREFILL"])
        ids = tok.encode(text, special=True)[:n]
        print("prefill: %d tokens through the token graph (position advances)" % len(ids))
        t0 = time.perf_counter()
        for i, tk in enumerate(ids):
            buf["h"][...] = cp.asarray(m.w.rows("token_embd.weight", [tk]).float().numpy()[0])
            buf["posd"][...] = 5 + i
            cp.cuda.runtime.graphLaunch(ex, st.ptr)
        st.synchronize()
        dt = time.perf_counter() - t0
        print("prefill read: %.1f tok/s (%.2f ms/token, token-by-token baseline)" % (len(ids) / dt, 1000 * dt / len(ids)))
        return
    if os.environ.get("KINDI_MOE_HSEQ"):
        # the MTP loop's inputs: the engine's own hidden state and chosen token at each step
        N = int(os.environ["KINDI_MOE_HSEQ"])
        d = os.environ.get("KINDI_MOE_HSEQ_DIR") or os.path.join(os.environ.get("TEMP", "."), "apex_trace")
        os.makedirs(d, exist_ok=True)
        p_ = len(PROMPT)
        tk0 = int(np.argmax(lg_g))          # the token the check just produced: feed it, not the old one
        buf["h"][...] = cp.asarray(m.w.rows("token_embd.weight", [tk0]).float().numpy()[0])
        print("trace: starting from token %d at pos %d" % (tk0, p_ + 1), flush=True)
        for i in range(N):
            p_ += 1
            if os.environ.get("KINDI_MOE_HSEQ_EAGER"):
                buf["posd"][...] = p_
                step(buf["h"], p_, write_pos=False)
            else:
                buf["posd"][...] = p_
                cp.cuda.runtime.graphLaunch(ex, st.ptr)
                st.synchronize()
            tk = int(np.argmax(cp.asnumpy(buf["logits"])))
            np.savez(os.path.join(d, "step_%d.npz" % i), h=cp.asnumpy(buf["h"]), tok=np.int32(tk))
            print("trace step %d: pos %d token %d" % (i, p_, tk), flush=True)
            buf["h"][...] = cp.asarray(m.w.rows("token_embd.weight", [tk]).float().numpy()[0])
        return
    pos = len(PROMPT)
    t0 = time.perf_counter(); N = 20
    for _ in range(N):
        pos += 1
        buf["posd"][...] = pos
        cp.cuda.runtime.graphLaunch(ex, st.ptr)
    st.synchronize()
    per = (time.perf_counter() - t0) / N
    print("graph replay: %.1f ms/token  -> %.2f tok/s (per-token routing over the 8 GB resident set, pos advances)" % (1000 * per, 1.0 / per))


if __name__ == "__main__":
    main()
