"""Qwen4-35B-A3B (qwen4exp, the Flash-Next preview) on the card with the native HIP kernels.

The architecture is not the qwen35moe one: the residual is `hc` = 4 streams of H joined by gated
"hyper-connection" mixers, every 4th layer is full attention (with a q gate), the others are Gated
DeltaNet whose output gate is sigmoid(z), layer 1 adds the n-gram (PLE) branch, and the MoE is
256 experts x top-8 + a gated shared expert with 512-wide experts. Everything runs at its own type
through the integer-dot row kernel: Q8_0 is 433 of the 912 tensors, Q5_K/Q6_K the experts, and the
per-layer token table (160M rows) is the one Q5_0 tensor - it is read row by row from the file, never
resident (14 GB), so only the dense weights (0.3 GB) and the head/embedding (1.1 GB) are.

Decode is one token at a time (the other engines' shape); the QSA indexer is skipped because with
2048 visible tokens or fewer it selects every token, i.e. plain causal attention (KINDI_CTX <= 2048).

Run: python hip_moe/test_qwen4.py
  KINDI_MODE=ring (default) streams each layer's 8 picks into a 16-slot ring (exact, slow);
  KINDI_MODE=calib counts the picks; KINDI_MODE=plan uses the resident set (fast).
  KINDI_REF=1 prints the CPU reference's top5 for the same prompt (minutes).
  KINDI_TAP=1 runs the reference with per-layer taps and compares the card's streams layer by layer.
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
from kindi.qwen4exp_ref import Model
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf")
# A prompt past the OS command line's length limit (about 7k ids) comes from a
# file: one id per whitespace-separated field.
F_IDS = os.environ.get("KINDI_IDS_FILE")
PROMPT = ([int(x) for x in open(F_IDS).read().split()] if F_IDS
          else [int(x) for x in os.environ.get("KINDI_IDS", "760,6511,314").split(",")])
K = Kernels()
m = Model(P)
W = m.w
H, L, hc = m.H, m.L, m.hc
nh, nkv, hd, rdim = m.nh, m.nkv, m.hd, m.rope_dim
nk, nv, dk = m.ssm_groups, m.ssm_heads, m.ssm_state
dv = int(W.get("blk.0.ssm_norm.weight").numel())
C = 2 * nk * dk + nv * dv
n_exp, nused = m.n_exp, m.n_used
fd = int(W.t["blk.0.ffn_gate_exps.weight"][2][1])
lr = int(W.t["blk.0.hc_attn_down.weight"][2][1])          # hyper_connection.low_rank (256 / 320)
kw = int(int(W.t["blk.0.ssm_conv1d.weight"][2][0]))
ple_k, ple_dil = m.ple_kernel, m.ple_n           # PLE conv kernel and dilation = ngram_size
ple_pad = (ple_k - 1) * ple_dil
ple_eos = m.ple_eos
SLOTS = int(os.environ.get("KINDI_SLOTS", "16"))
eps = m.eps
MODE = os.environ.get("KINDI_MODE", "ring")       # ring | calib | plan
USAGE = os.environ.get("KINDI_USAGE", os.path.join(ROOT, "kindi", "qwen4moe-experts.json"))
BUDGET = int(float(os.environ.get("KINDI_CARD_GB", "9.0")) * 1e9)
TRACE = None
DEBUG = int(os.environ.get("KINDI_DEBUG", "0"))
CTX = int(os.environ.get("KINDI_CTX", "512"))
QSA = CTX > 2048
KROT4 = int(os.environ.get("KINDI_KV_ROT4", "1"))
scale = 1.0 / hd ** 0.5
invf = cp.asarray(m.inv_freq.float().numpy())
invf_np = m.inv_freq.float().numpy().astype(np.float32)
posd = cp.zeros(1, cp.int32)
attn_layers = set(l for l in range(L) if (l + 1) % m.interval == 0)
ple_layers = set(m.ple_layers)
plc = int(W.t["blk.%d.ple_key.weight" % sorted(ple_layers)[0]][2][0]) if ple_layers else H
print("H=%d L=%d hc=%d lr=%d | nh=%d nkv=%d hd=%d rdim=%d | nk=%d dk=%d nv=%d dv=%d C=%d | nexp=%d nused=%d fd=%d"
      " | attn %d, ple %s" % (H, L, hc, lr, nh, nkv, hd, rdim, nk, dk, nv, dv, C, n_exp, nused, fd,
                              len(attn_layers), sorted(ple_layers)), flush=True)


def tens(name):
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
    d = {"an": vec(p + "hc_attn_norm.weight"),
         "ad": tens(p + "hc_attn_down.weight"), "au": tens(p + "hc_attn_up.weight"),
         "ai": tens(p + "hc_attn_inject.weight"),
         "fn": vec(p + "hc_ffn_norm.weight"),
         "fd": tens(p + "hc_ffn_down.weight"), "fu": tens(p + "hc_ffn_up.weight"),
         "fi": tens(p + "hc_ffn_inject.weight"),
         "router": tens(p + "ffn_gate_inp.weight"),
         "shg": tens(p + "ffn_gate_shexp.weight"), "shu": tens(p + "ffn_up_shexp.weight"),
         "shd": tens(p + "ffn_down_shexp.weight"), "sh_g": tens(p + "ffn_gate_inp_shexp.weight")}
    if l in attn_layers:
        d["q"] = tens(p + "attn_q.weight"); d["k"] = tens(p + "attn_k.weight")
        d["v"] = tens(p + "attn_v.weight"); d["o"] = tens(p + "attn_output.weight")
        d["qn"] = vec(p + "attn_q_norm.weight"); d["kn"] = vec(p + "attn_k_norm.weight")
        if KROT4:
            rb = (hd // 32) * 14
            d["kc"] = cp.zeros((CTX, nkv, rb), cp.uint8); d["vc"] = cp.zeros((CTX, nkv, rb), cp.uint8)
        else:
            d["kc"] = cp.zeros((CTX, nkv, hd), cp.float32); d["vc"] = cp.zeros((CTX, nkv, hd), cp.float32)
        d["iqp"] = tens(p + "indexer.q_proj.weight"); d["ikp"] = tens(p + "indexer.k_proj.weight")
        d["iqn"] = vec(p + "indexer.q_norm.weight"); d["ikn"] = vec(p + "indexer.k_norm.weight")
        d["iqn_np"] = W.get(p + "indexer.q_norm.weight").float().numpy()
        d["ikn_np"] = W.get(p + "indexer.k_norm.weight").float().numpy()
        d["idx_d"] = d["ikp"][2]
        d["ni"] = d["iqp"][2] // d["idx_d"]
        d["ik"] = np.zeros((CTX, d["idx_d"]), np.float32)
    else:
        d["qkv"] = tens(p + "attn_qkv.weight"); d["ag"] = tens(p + "attn_gate.weight")
        d["be"] = tens(p + "ssm_beta.weight"); d["al"] = tens(p + "ssm_alpha.weight")
        d["so"] = tens(p + "ssm_out.weight")
        d["cw"] = vec(p + "ssm_conv1d.weight"); d["ssma"] = vec(p + "ssm_a")
        d["dtb"] = vec(p + "ssm_dt.bias"); d["sn"] = vec(p + "ssm_norm.weight")
        d["prev"] = cp.zeros((kw - 1, C), cp.float32); d["S"] = cp.zeros((nv, dk, dv), cp.float32)
    if l in ple_layers:
        d["pk"] = tens(p + "ple_key.weight"); d["pv"] = tens(p + "ple_value.weight")
        d["pnk"] = vec(p + "ple_norm_key.weight"); d["pnq"] = vec(p + "ple_norm_query.weight")
        d["pnc"] = vec(p + "ple_norm_conv.weight"); d["pcw"] = vec(p + "ple_conv1d.weight")
        d["pp"] = [cp.zeros((ple_pad, hc * H), cp.float32), cp.zeros((ple_pad, hc * H), cp.float32)]
        d["embp"] = cp.zeros(plc, cp.float32)
        d["ppn"] = 0
    mmg, baseg, neg, tyg = W.t[p + "ffn_gate_exps.weight"]
    d["ty_g"], d["ebg"] = tyg, Q.nbytes(tyg, int(neg[0])) * int(neg[1])
    mmu, baseu = W.t[p + "ffn_up_exps.weight"][:2]
    mmd, based, ned, tyd = W.t[p + "ffn_down_exps.weight"]
    d["ty_d"], d["ebd"] = tyd, Q.nbytes(tyd, int(ned[0])) * int(ned[1])
    d["gg"] = (mmg, baseg); d["ggu"] = (mmu, baseu); d["ggd"] = (mmd, based)
    nsl0 = SLOTS if MODE in ("ring", "calib") else 1
    d["wg"] = cp.zeros(d["ebg"] * nsl0, np.uint8)
    d["wu"] = cp.zeros(d["ebg"] * nsl0, np.uint8)
    d["wd"] = cp.zeros(d["ebd"] * nsl0, np.uint8)
    d["nsl"] = nsl0
    d["map"] = {}; d["slot_of"] = {}; d["next"] = 0
    d["sm"] = cp.asarray(np.full(n_exp, -1, np.int32))
    layers.append(d)
out_w, out_ty, out_rows, out_cols = tens("output.weight")
out_n = vec("output_hc_norm.weight"); out_d = tens("output_hc_down.weight"); out_u = tens("output_hc_up.weight")
cp.cuda.runtime.deviceSynchronize()
print("dense resident in %.1f s, free %.1f GB" % (time.perf_counter() - t0, torch.cuda.mem_get_info()[0] / 1e9),
      flush=True)

# ---- buffers (one token at a time) ----
h = cp.zeros(hc * H, cp.float32)              # the hc streams
hn = cp.zeros(hc * H, cp.float32); md = cp.zeros(lr, cp.float32); G = cp.zeros(hc * H, cp.float32)
x = cp.zeros(H, cp.float32); y = cp.zeros(H, cp.float32); INJ = cp.zeros(hc, cp.float32)
WR = cp.zeros(hc, cp.float32)
nq = cp.zeros(hc * H, cp.int8); nsq = cp.zeros(hc * H // 32, cp.float32); naq = cp.zeros(hc * H // 32, cp.int32)
mq = cp.zeros(lr, cp.int8); msq = cp.zeros(lr // 32, cp.float32); maq = cp.zeros(lr // 32, cp.int32)
hq8 = cp.zeros(H, cp.int8); hs8 = cp.zeros(H // 32, cp.float32); ha8 = cp.zeros(H // 32, cp.int32)
oq = cp.zeros(nv * dv, cp.int8); os_ = cp.zeros(nv * dv // 32, cp.float32); oa_ = cp.zeros(nv * dv // 32, cp.int32)
qkv = cp.zeros(C, cp.float32); z = cp.zeros(nv * dv, cp.float32)
b = cp.zeros(nv, cp.float32); a = cp.zeros(nv, cp.float32); o = cp.zeros(nv * dv, cp.float32)
qg = cp.zeros(2 * nh * hd, cp.float32); kk = cp.zeros(nkv * hd, cp.float32); vv = cp.zeros(nkv * hd, cp.float32)
oa2 = cp.zeros(nh * hd, cp.float32)
aq = cp.zeros(nh * hd, cp.int8); as_ = cp.zeros(nh * hd // 32, cp.float32); aa = cp.zeros(nh * hd // 32, cp.int32)
r = cp.zeros(n_exp, cp.float32); idx = cp.zeros(nused, cp.int32); wt = cp.zeros(nused, cp.float32)
pslot = cp.zeros(nused, cp.int32); ptok = cp.zeros(nused, cp.int32); pwt = cp.zeros(nused, cp.float32)
he = cp.zeros(nused * fd, cp.float32); hq = cp.zeros(nused * fd, cp.int8)
hs = cp.zeros(nused * fd // 32, cp.float32); ha = cp.zeros(nused * fd // 32, cp.int32)
parts = cp.zeros(nused * H, cp.float32); yexp = cp.zeros(H, cp.float32)
shg = cp.zeros(fd, cp.float32); shu = cp.zeros(fd, cp.float32); shh = cp.zeros(fd, cp.float32)
shq = cp.zeros(fd, cp.int8); shs = cp.zeros(fd // 32, cp.float32); sha = cp.zeros(fd // 32, cp.int32)
ysh = cp.zeros(H, cp.float32); sg = cp.zeros(1, cp.float32)
emb = cp.zeros(plc, cp.float32); KEY = cp.zeros(hc * H, cp.float32); VAL = cp.zeros(H, cp.float32)
eq = cp.zeros(plc, cp.int8); eqs = cp.zeros(plc // 32, cp.float32); eqa = cp.zeros(plc // 32, cp.int32)
QRY = cp.zeros(hc * H, cp.float32); GATE = cp.zeros(hc, cp.float32); GV = cp.zeros(hc * H, cp.float32)
GVN = cp.zeros(hc * H, cp.float32); PLY = cp.zeros(hc * H, cp.float32)
logits = cp.zeros(out_rows, cp.float32)
uploads = [0]
ss = cp.zeros(n_exp + 1, cp.int32); sl = cp.zeros(n_exp, cp.int32)


def gmv(w, ty, rows, cols, xq_, xs_, xa_, xf, out, ldy):
    if ty == 8:
        K.gemmT8(w, rows, cols, xq_, xs_, out, 1, ldy); return
    if ty == 0:
        K.f32mvT(w, rows, cols, xf, out, 1, ldy); return
    if ty == 1:
        K.f16mv(w, rows, cols, xf, out); return
    if ty == 30:
        K.bf16mv(w, rows, cols, xf, out); return
    K.mv4k(ty, w, rows, cols, xq_, xs_, xa_, out)


def setup_plan():
    """usage-plan resident set: contiguous slots per layer, device slot map, one upload of the set"""
    from kindi.moe import MoESpec, Usage, plan
    eb = {l: 2 * layers[l]["ebg"] + layers[l]["ebd"] for l in range(L)}
    spec = MoESpec(range(L), n_exp, nused, eb)
    use = Usage.load(spec, USAGE)
    pl = plan(spec, use, BUDGET, min_card=nused)
    print("plan: %s" % pl.describe(), flush=True)
    t0 = time.perf_counter(); total = 0
    for l in range(L):
        d = layers[l]
        sets = [int(e) for e in pl.on(l, "card")]
        nsl = len(sets); d["nsl"] = nsl; total += nsl
        d["wg"] = cp.zeros(d["ebg"] * nsl, np.uint8)
        d["wu"] = cp.zeros(d["ebg"] * nsl, np.uint8)
        d["wd"] = cp.zeros(d["ebd"] * nsl, np.uint8)
        sm = np.full(n_exp, -1, np.int32)
        for i, e in enumerate(sets):
            sm[e] = i
            for key, mmk, ebk in (("wg", "gg", d["ebg"]), ("wu", "ggu", d["ebg"]), ("wd", "ggd", d["ebd"])):
                mm, base = d[mmk]
                d[key][i * ebk:(i + 1) * ebk] = cp.asarray(np.frombuffer(mm, np.uint8, ebk, base + e * ebk))
        d["sm"][...] = cp.asarray(sm)
    cp.cuda.runtime.deviceSynchronize()
    print("resident: %d experts, %.2f GB, uploaded in %.1f s, free %.1f GB" % (
        total, total * (2 * layers[0]["ebg"] + layers[0]["ebd"]) / 1e9, time.perf_counter() - t0,
        torch.cuda.mem_get_info()[0] / 1e9), flush=True)


def ensure(l, e, pinned):
    d = layers[l]
    s = d["map"].get(e)
    if s is not None:
        pinned.add(s); return s
    for _ in range(SLOTS):
        s = d["next"]; d["next"] = (d["next"] + 1) % SLOTS
        if s not in pinned: break
    old = d["slot_of"].get(s)
    if old is not None:
        del d["map"][old]
    for key, mmk, ebk in (("wg", "gg", d["ebg"]), ("wu", "ggu", d["ebg"]), ("wd", "ggd", d["ebd"])):
        mm, base = d[mmk]
        d[key][s * ebk:(s + 1) * ebk] = cp.asarray(np.frombuffer(mm, np.uint8, ebk, base + e * ebk))
    d["slot_of"][s] = e; d["map"][e] = s; pinned.add(s); uploads[0] += 1
    return s


def rms_g(src, w, dst):
    for g in range(hc):
        K.rms(src[g * H:(g + 1) * H], w[g * H:(g + 1) * H], dst[g * H:(g + 1) * H], H, eps)


def mixer(nw, divec, upv, injv, want_wr=True):
    """x = mixer branch input of the streams h; the write gates go to WR"""
    K.rmsq8g(h, nw, hn, H, hc, eps, nq, nsq, naq)
    gmv(divec[0], divec[1], divec[2], divec[3], nq, nsq, naq, hn, md, 256)
    K.silu_q8(md, divec[2], 1.0 / hc, mq, msq, maq)
    gmv(upv[0], upv[1], upv[2], upv[3], mq, msq, maq, md, G, hc * H)
    K.hc_mix(G, hn, x, hc, H)
    if want_wr:
        gmv(injv[0], injv[1], injv[2], injv[3], nq, nsq, naq, hn, INJ, hc)
        K.hc_wr(INJ, WR, hc, 1.0 / hc)
    return x


def ple_rows_dev(d, tok):
    """the PLE (n-gram table) rows of this token, decoded host-side into the layer's static buffer"""
    rows = m.ple_rows([tok], D["ids"]).reshape(-1)
    d["embp"][...] = cp.asarray(W.rows("per_layer_token_embd.weight", rows).float().numpy().reshape(-1))


def ple(l, d):
    """layer l's n-gram branch: h += gv + silu(conv(gvn))  (the reference's ple()); the rows are preloaded"""
    eb = d["embp"]
    K.q8_into(eb, plc, eq, eqs, eqa)
    gmv(d["pk"][0], d["pk"][1], d["pk"][2], plc, eq, eqs, eqa, eb, KEY, hc * H)
    gmv(d["pv"][0], d["pv"][1], d["pv"][2], plc, eq, eqs, eqa, eb, VAL, H)
    rms_g(KEY, d["pnk"], KEY)
    rms_g(h, d["pnq"], QRY)
    K.ple_gate(KEY, QRY, GATE, hc, H)
    K.sig_bcast(GATE, VAL, GV, hc, H)
    rms_g(GV, d["pnc"], GVN)
    pp = d["pp"]; n = d["ppn"]
    K.ple_conv(pp[n], GVN, d["pcw"], PLY, hc * H, ple_k, ple_dil)
    K.ple_push(pp[n], GVN, pp[1 - n], ple_pad, hc * H)
    d["ppn"] = 1 - n
    K.addscale(h, GV, h, hc * H, 1.0)
    K.addscale(h, PLY, h, hc * H, 1.0)


D = {"ids": None, "pos": 0}
qi_b = cp.zeros(4 * 128, cp.float32)
kr_b = cp.zeros(128, cp.float32)
rows_b = cp.zeros(2048 + 16, cp.int32)


def rope_np(x, pos):
    half = rdim // 2
    ang = np.asarray(pos, np.float32).reshape(-1, 1) * invf_np[:half].reshape(1, -1)
    c, s = np.cos(ang), np.sin(ang)
    y = x.copy()
    y[:, :half] = x[:, :half] * c - x[:, half:rdim] * s
    y[:, half:rdim] = x[:, half:rdim] * c + x[:, :half] * s
    return y


def qsa_rows(l, d, x, pos):
    """indexer key for this token; above 2048 visible tokens, the selected key positions"""
    dk = d["idx_d"]
    gmv(d["ikp"][0], d["ikp"][1], dk, H, hq8, hs8, ha8, x, kr_b, dk)
    d["ik"][pos] = cp.asnumpy(kr_b[:dk])
    if pos + 1 <= 2048:
        return None
    ni = d["ni"]
    gmv(d["iqp"][0], d["iqp"][1], ni * dk, H, hq8, hs8, ha8, x, qi_b, ni * dk)
    qi = cp.asnumpy(qi_b[:ni * dk]).reshape(ni, dk)
    qi = qi * (1.0 / np.sqrt((qi * qi).mean(1, keepdims=True) + eps)) * d["iqn_np"]
    qi = rope_np(qi, np.array([pos]))
    nb = (pos + 1) // 4
    bk = d["ik"][:nb * 4].reshape(nb, 4, dk).mean(1)
    bk = bk * (1.0 / np.sqrt((bk * bk).mean(1, keepdims=True) + eps)) * d["ikn_np"]
    bk = rope_np(bk, np.arange(nb) * 4)
    sc = np.maximum(qi @ bk.T, 0.0).sum(0) / np.sqrt(dk)
    nvis = (pos + 1) // 4
    sc[nvis:] = -np.inf
    k = min(512, nb)
    top = np.argpartition(-sc, k - 1)[:k]
    posn = (top[:, None] * 4 + np.arange(4)[None, :]).reshape(-1)
    rows = posn[posn < pos]
    tail = np.arange(nvis * 4, pos)
    return np.unique(np.concatenate((rows, tail))).astype(np.int32)




def body():
    """one token through the 40 layers and the head: static buffers only, so it can be graph-captured"""
    NL = int(os.environ.get("KINDI_ONLY_L", "0")) or L
    for l in range(NL):
        d = layers[l]
        if l in ple_layers:
            ple(l, d)
        mixer(d["an"], d["ad"], d["au"], d["ai"])
        if DEBUG and l == 0:
            torch.cuda.synchronize()
            print("      mixer1 |hn| %.4f |md| %.4f |G| %.4f |x| %.4f WR %s" % (
                float(np.linalg.norm(cp.asnumpy(hn))), float(np.linalg.norm(cp.asnumpy(md))),
                float(np.linalg.norm(cp.asnumpy(G))), float(np.linalg.norm(cp.asnumpy(x))),
                np.round(cp.asnumpy(WR), 4).tolist()), flush=True)
        K.q8_into(x, H, hq8, hs8, ha8)
        if l in attn_layers:
            gmv(d["q"][0], d["q"][1], 2 * nh * hd, H, hq8, hs8, ha8, x, qg, 2 * nh * hd)
            gmv(d["k"][0], d["k"][1], nkv * hd, H, hq8, hs8, ha8, x, kk, nkv * hd)
            gmv(d["v"][0], d["v"][1], nkv * hd, H, hq8, hs8, ha8, x, vv, nkv * hd)
            rr = qsa_rows(l, d, x, D["pos"])
            if KROT4:
                if rr is None:
                    K.attn_rot4(qg, kk, vv, d["qn"], d["kn"], invf, posd, d["kc"], d["vc"], oa2,
                                nh, nkv, hd, rdim, l, eps, scale)
                else:
                    rows_b[:len(rr)] = cp.asarray(rr)
                    K.attn_rows_rot4(qg, kk, vv, d["qn"], d["kn"], invf, posd, d["kc"], d["vc"],
                                     rows_b, len(rr), oa2, nh, nkv, hd, rdim, l, eps, scale)
            elif rr is None:
                K.attn(qg, kk, vv, d["qn"], d["kn"], invf, posd, d["kc"], d["vc"], oa2,
                       nh, nkv, hd, rdim, eps, scale)
            else:
                rows_b[:len(rr)] = cp.asarray(rr)
                K.attn_rows(qg, kk, vv, d["qn"], d["kn"], invf, posd, d["kc"], d["vc"],
                            rows_b, len(rr), oa2, nh, nkv, hd, rdim, eps, scale)
            K.q8_into(oa2, nh * hd, aq, as_, aa)
            gmv(d["o"][0], d["o"][1], H, nh * hd, aq, as_, aa, oa2, y, H)
        else:
            for nm, dk_, buf in (("qkv", C, qkv), ("ag", nv * dv, z), ("be", nv, b), ("al", nv, a)):
                gmv(d[nm][0], d[nm][1], dk_, H, hq8, hs8, ha8, x, buf, dk_)
            K.gdnT(qkv, z, b, a, d["cw"], d["prev"], kw, d["ssma"], d["dtb"], d["sn"], d["S"], o,
                   nk, nv, dk, dv, C, eps, 1, 1)
            if DEBUG and l == 0:
                torch.cuda.synchronize()
                print("      gdn |qkv| %.4f |o| %.4f |z| %.4f" % (
                    float(np.linalg.norm(cp.asnumpy(qkv))), float(np.linalg.norm(cp.asnumpy(o))),
                    float(np.linalg.norm(cp.asnumpy(z)))), flush=True)
            K.q8_into(o, nv * dv, oq, os_, oa_)
            gmv(d["so"][0], d["so"][1], H, nv * dv, oq, os_, oa_, o, y, H)
        K.hc_write(h, y, WR, hc, H)
        mixer(d["fn"], d["fd"], d["fu"], d["fi"])
        if NOMOE:
            K.hc_write(h, y, WR, hc, H)
            continue
        K.q8_into(x, H, hq8, hs8, ha8)
        gmv(d["router"][0], d["router"][1], n_exp, H, hq8, hs8, ha8, x, r, n_exp)
        K.topk(r, n_exp, nused, idx, wt)
        if MODE == "plan":
            K.route(idx, layers[l]["sm"], wt, nused, 1, pslot, ptok, pwt, d["nsl"], ss, sl)
        else:
            ids = cp.asnumpy(idx).tolist(); ws = cp.asnumpy(wt)
            if TRACE is not None:
                for e in ids:
                    TRACE[l][e] += 1.0
            pinned = set()
            slots = [ensure(l, e, pinned) for e in ids]
            for i in range(nused):
                pslot[i] = slots[i]; ptok[i] = 0; pwt[i] = ws[i]
        if NOEXP:
            yexp[...] = 0.0
        else:
            K.gate_upT(d["ty_g"], d["wg"], d["wu"], fd, H, hq8, hs8, ha8, pslot, ptok, nused, he)
            K.q8_into(he, nused * fd, hq, hs, ha)
            K.downT(d["ty_d"], d["wd"], H, fd, hq, hs, ha, pslot, nused, parts)
            K.combineT(parts, pwt, ptok, nused, H, 1, yexp)
        if NOSH:
            K.addscale(yexp, yexp, y, H, 0.0)
            K.addscale(yexp, yexp, y, H, 1.0)
        else:
            for nm, rows_, buf, ldy in (("shg", fd, shg, fd), ("shu", fd, shu, fd)):
                gmv(d[nm][0], d[nm][1], rows_, H, hq8, hs8, ha8, x, buf, ldy)
            K.silu_mul(shg, shu, shh, fd)
            K.q8_into(shh, fd, shq, shs, sha)
            gmv(d["shd"][0], d["shd"][1], H, fd, shq, shs, sha, shh, ysh, H)
            gmv(d["sh_g"][0], d["sh_g"][1], 1, H, hq8, hs8, ha8, x, sg, 1)
            K.addgatedT(yexp, ysh, sg, y, H, 1)
        K.hc_write(h, y, WR, hc, H)
        if TAPGPU is not None and D["pos"] == len(PROMPT) - 1:
            TAPS.append(cp.asnumpy(h).copy())
        if (DEBUG or TAP is not None) and not GRAPHING:
            torch.cuda.synchronize()
            hh = cp.asnumpy(h)
            if TAP is not None and (l + 1) in TAP and D["cur"] < TAP[l + 1].shape[0]:
                ref = TAP[l + 1][D["cur"]]
                rel = float(np.linalg.norm(hh - ref) / (np.linalg.norm(ref) + 1e-9))
                print("   L%02d %s |h| %.4f ref %.4f rel %.3e%s" % (
                    l, "attn" if l in attn_layers else "gdn ", float(np.linalg.norm(hh)),
                    float(np.linalg.norm(ref)), rel, "" if rel < 2e-2 else "   <-- DIVERGES"), flush=True)
                if rel >= float(os.environ.get("KINDI_TAP_REL", "2e-2")) and os.environ.get("KINDI_TAP_STOP"):
                    raise SystemExit(1)
            else:
                print("   L%02d %s |h| %.4f" % (l, "attn" if l in attn_layers else "gdn ",
                                               float(np.linalg.norm(hh))), flush=True)
    mixer(out_n, out_d, out_u, None, want_wr=False)
    K.q8_into(x, H, hq8, hs8, ha8)
    K.mv4k(out_ty, out_w, out_rows, H, hq8, hs8, ha8, logits)


def prep(tok):
    """host side of a token: the embedding row, the PLE rows, the position"""
    emb_ = W.rows("token_embd.weight", [tok]).float().numpy()[0]
    h[...] = cp.asarray(np.tile(emb_, hc))
    posd[...] = D["pos"]
    D["cur"] = D["pos"]
    for l in ple_layers:
        ple_rows_dev(layers[l], tok)
    ctx = m.ple_n - 1
    prev = list(D["ids"]) if D["ids"] is not None else [ple_eos] * ctx
    D["ids"] = np.asarray((prev + [tok])[-ctx:], np.int64)


def step(tok):
    prep(tok)
    body()
    D["pos"] += 1
    return cp.asnumpy(logits)


def reset_state():
    """a fresh sequence: every recurrent/conv/attention/PLE buffer and the position"""
    for d in layers:
        for k in ("S", "prev"):
            if k in d:
                d[k][...] = 0.0
        for k in ("kc", "vc"):
            if k in d:
                d[k][...] = 0.0
        if "pp" in d:
            d["pp"][0][...] = 0.0; d["pp"][1][...] = 0.0; d["ppn"] = 0
    posd[...] = 0
    D["pos"] = 0; D["ids"] = None


def make_graphs():
    """one graph per PLE history buffer (the push alternates, so capture both roles)"""
    graphs = []
    st = cp.cuda.Stream()
    for n in (0, 1):
        for l in ple_layers:
            layers[l]["ppn"] = n
        st.begin_capture()
        with st:
            body()
        g = st.end_capture()
        graphs.append(cp.cuda.runtime.cudaGraphInstantiate(g))
        reset_state()
    return st, graphs


TAP = None
REFLOG = None
GRAPHING = False
TAPGPU = os.environ.get("KINDI_TAP_SAVE")
TAPS = []
NOEXP = int(os.environ.get("KINDI_NOEXP", "0"))     # probe: skip the routed experts
NOSH = int(os.environ.get("KINDI_NOSH", "0"))      # probe: skip the shared expert
NOMOE = int(os.environ.get("KINDI_NOMOE", "0"))    # probe: skip the whole MoE
NOEXP = int(os.environ.get("KINDI_NOEXP", "0"))     # probe: skip the routed experts
NOSH = int(os.environ.get("KINDI_NOSH", "0"))      # probe: skip the shared expert
NOMOE = int(os.environ.get("KINDI_NOMOE", "0"))    # probe: skip the whole MoE
if __name__ == "__main__":
    TAPF = os.path.join(os.environ.get("TEMP", "."), "qwen4-tap.npz")
    if os.environ.get("KINDI_TAP"):
        if not os.path.exists(TAPF):
            got = {}
            m.tap = lambda l, hh: got.__setitem__(l, hh.float().numpy())
            t0 = time.perf_counter()
            lg = m.logits(PROMPT, last_n=1)
            np.savez(TAPF, logits=lg.float().numpy()[-1], **{str(k): v for k, v in got.items()})
            print("reference tap saved in %.0f s" % (time.perf_counter() - t0), flush=True)
        znp = np.load(TAPF)
        TAP = {int(k): znp[k] for k in znp.files if k.isdigit()}
        if "logits" in znp.files:
            REFLOG = znp["logits"]
        print("tap: %d layers, %d prompt tokens" % (len(TAP), TAP[0].shape[0]), flush=True)
    if MODE == "calib":
        TRACE = {l: np.zeros(n_exp, np.float64) for l in range(L)}
    if MODE == "plan":
        setup_plan()
    lg = None
    GREP = None
    if os.environ.get("KINDI_GRAPH"):
        if MODE != "plan":
            raise SystemExit("KINDI_GRAPH needs KINDI_MODE=plan (the ring path syncs per layer)")
        if QSA:
            raise SystemExit("KINDI_GRAPH needs KINDI_CTX <= 2048 (the QSA selection runs on the host)")
        if DEBUG or TAP is not None:
            raise SystemExit("KINDI_GRAPH cannot run with the per-layer instrumentation")
        t0 = time.perf_counter()
        GRAPHING = True
        st, GREP = make_graphs()
        GRAPHING = False
        reset_state()
        print("graphs captured in %.1f s (%d PLE buffers)" % (time.perf_counter() - t0, len(GREP)), flush=True)
    if GREP is not None:
        cur = 0
        for pos, tk in enumerate(PROMPT):
            prep(tk)
            t0 = time.perf_counter()
            cp.cuda.runtime.graphLaunch(GREP[cur], st.ptr); cur ^= 1
            st.synchronize()
            D["pos"] += 1
            lg = cp.asnumpy(logits)
            print("pos %d tok %d -> argmax %d  %.4f s/token, %d uploads" % (
                pos, tk, int(np.argmax(lg)), time.perf_counter() - t0, uploads[0]), flush=True)
        print("card top5 %s" % np.argsort(-lg)[:5].tolist(), flush=True)
        N = int(os.environ.get("KINDI_GEN", "2"))
        for i in range(N):
            tk = int(np.argmax(lg))
            prep(tk)
            t1 = time.perf_counter()
            cp.cuda.runtime.graphLaunch(GREP[cur], st.ptr); cur ^= 1
            st.synchronize()
            D["pos"] += 1
            lg = cp.asnumpy(logits)
            print("gen %d -> %d  %.4f s/token" % (i, tk, time.perf_counter() - t1), flush=True)
    else:
        for pos, tk in enumerate(PROMPT):
            t0 = time.perf_counter()
            lg = step(tk)
            dt = time.perf_counter() - t0
            print("pos %d tok %d -> argmax %d  %.3f s/token, %d uploads" % (
                pos, tk, int(np.argmax(lg)), dt, uploads[0]), flush=True)
        print("card top5 %s" % np.argsort(-lg)[:5].tolist(), flush=True)
        if TAPGPU is not None:
            np.savez(TAPGPU, **{"l%d" % i: TAPS[i] for i in range(len(TAPS))})
            print("saved %d layer taps to %s" % (len(TAPS), TAPGPU), flush=True)
        if os.environ.get("KINDI_SAVE_LOGITS"):
            np.savez(os.environ["KINDI_SAVE_LOGITS"], logits=lg, pos=D["pos"] - 1)
            print("saved logits at pos %d" % (D["pos"] - 1), flush=True)
        toks = []
        for i in range(int(os.environ.get("KINDI_GEN", "2"))):
            tk = int(np.argmax(lg)); toks.append(tk)
            t0 = time.perf_counter()
            lg = step(tk)
            print("gen %d -> %d  %.3f s/token" % (i, tk, time.perf_counter() - t0), flush=True)
    if MODE == "calib":
        from kindi.moe import MoESpec, Usage
        eb = {l: 2 * layers[l]["ebg"] + layers[l]["ebd"] for l in range(L)}
        spec = MoESpec(range(L), n_exp, nused, eb)
        u = Usage(spec)
        u.counts = {l: [float(x) for x in TRACE[l]] for l in range(L)}
        u.save(USAGE)
        print("usage saved to %s" % USAGE, flush=True)
    if REFLOG is not None:
        print("ref top5 (tap) %s" % np.argsort(-REFLOG)[:5].tolist(), flush=True)
    if os.environ.get("KINDI_REF"):
        t0 = time.perf_counter()
        rl = m.logits(PROMPT, last_n=1).numpy()[-1]
        print("ref argmax %d top5 %s in %.0f s" % (int(np.argmax(rl)), np.argsort(-rl)[:5].tolist(),
                                                   time.perf_counter() - t0), flush=True)
