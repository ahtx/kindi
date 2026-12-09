"""Slab prefill for qwen4exp: one launch per matrix per slab, QSA selection on the GPU.

The prompt runs in slabs of S tokens.  For each layer and slab the dense matrices are one
big-T GEMM launch each (grid rows x token-tiles), the GDN recurrence is one gdnT launch, the
rot4 K/V write and rows attention are one launch each, and the MoE is one route + gate_upT +
downT + combineT launch per slab.  The Qwen Sparse Attention selection runs on the GPU with
torch: raw indexer keys -> block keys -> scores -> topk(512) -> per-token row lists.

Run: KINDI_MOE_MODEL=<gguf> python hip_moe/prefill_qwen4_slab.py
Env: KINDI_PREFILL_N (65536), KINDI_SLAB (4096), KINDI_CTX (65536), KINDI_PROBE, KINDI_ONLY_L.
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
import torch
torch.ones(1, device="cuda")

from hip_moe.moe import Kernels
from hip_moe.prefill_exact import LayerStreamer
from kindi.qwen4exp_ref import Model
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf")
N = int(os.environ.get("KINDI_PREFILL_N", "64"))
S = int(os.environ.get("KINDI_SLAB", "4096"))
CTX = int(os.environ.get("KINDI_CTX", "65536"))
PROBE = [int(x) for x in os.environ.get("KINDI_PROBE", "").split(",") if x.strip()]
ONLY_L = int(os.environ.get("KINDI_ONLY_L", "0"))
DEBUG = int(os.environ.get("KINDI_DEBUG", "0"))
SAVE = os.environ.get("KINDI_SAVE_LOGITS", "")
SAVE_TAP = os.environ.get("KINDI_SAVE_TAP", "")
EB = int(os.environ.get("KINDI_MOE_BATCH", "32"))
MERGE8 = int(os.environ.get("KINDI_MOE_MERGE8", "1"))
MERGEK = int(os.environ.get("KINDI_MOE_K32", "1"))
K32_TY = (8, 12, 13, 14)
MULTI_TY = (8, 10, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23)

m = Model(P)
K = Kernels()
W = m.w
H, L, hc = m.H, m.L, m.hc
nh, nkv, hd, rdim = m.nh, m.nkv, m.hd, m.rope_dim
nk, nv, dk = m.ssm_groups, m.ssm_heads, m.ssm_state
dv = int(W.get("blk.0.ssm_norm.weight").numel())
C = 2 * nk * dk + nv * dv
n_exp, nused = m.n_exp, m.n_used
fd = int(W.t["blk.0.ffn_gate_exps.weight"][2][1])
lr = int(W.t["blk.0.hc_attn_down.weight"][2][1])
kw = int(int(W.t["blk.0.ssm_conv1d.weight"][2][0]))
ple_k, ple_dil, ple_n = m.ple_kernel, m.ple_n, m.ple_n
ple_pad = (ple_k - 1) * ple_dil
ple_eos = m.ple_eos
eps = m.eps
attn_layers = set(l for l in range(L) if (l + 1) % m.interval == 0)
ple_layers = set(m.ple_layers)
plc = int(W.t["blk.%d.ple_key.weight" % sorted(ple_layers)[0]][2][0]) if ple_layers else H
scale = 1.0 / hd ** 0.5
invf = cp.asarray(m.inv_freq.float().numpy())
posd = cp.zeros(1, cp.int32)
RMAX = 2048 + 4
assert hd == 256 and nh // nkv <= 16
dev = torch.device("cuda")
invf_np = m.inv_freq.float().numpy().astype(np.float32)
invf_t = torch.as_tensor(invf_np, device=dev)
print("H=%d L=%d hc=%d lr=%d | nh=%d nkv=%d hd=%d rdim=%d | nk=%d dk=%d nv=%d dv=%d C=%d |"
      " nexp=%d nused=%d fd=%d plc=%d | attn %d ple %s | N=%d S=%d"
      % (H, L, hc, lr, nh, nkv, hd, rdim, nk, dk, nv, dv, C, n_exp, nused, fd, plc,
         len(attn_layers), sorted(ple_layers), N, S), flush=True)


def tens(name):
    mm, base, ne, ty = W.t[name]
    cols = int(ne[0])
    rows = int(ne[1]) if len(ne) > 1 else 1
    return cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(ty, cols) * rows, base)), ty, rows, cols


def vec(name):
    return cp.asarray(W.get(name).float().numpy().reshape(-1))


t0 = time.perf_counter()
layers = []
max_ebg = max_ebd = 0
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
        d["iqp"] = tens(p + "indexer.q_proj.weight"); d["ikp"] = tens(p + "indexer.k_proj.weight")
        d["iqn"] = vec(p + "indexer.q_norm.weight"); d["ikn"] = vec(p + "indexer.k_norm.weight")
        d["iqn_t"] = torch.as_tensor(W.get(p + "indexer.q_norm.weight").float().numpy(), device=dev)
        d["ikn_t"] = torch.as_tensor(W.get(p + "indexer.k_norm.weight").float().numpy(), device=dev)
        d["idx_d"] = d["ikp"][2]
        d["ni"] = d["iqp"][2] // d["idx_d"]
        rb = (hd // 32) * 14
        d["kc"] = cp.zeros((CTX, nkv, rb), cp.uint8); d["vc"] = cp.zeros((CTX, nkv, rb), cp.uint8)
        d["ik"] = cp.zeros((CTX, d["idx_d"]), cp.float32)
        d["nb"] = 0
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
        d["ppn"] = 0
    mmg, baseg, neg, tyg = W.t[p + "ffn_gate_exps.weight"]
    d["ty_g"], d["ebg"] = tyg, Q.nbytes(tyg, int(neg[0])) * int(neg[1])
    mmu, baseu = W.t[p + "ffn_up_exps.weight"][:2]
    mmd, based, ned, tyd = W.t[p + "ffn_down_exps.weight"]
    d["ty_d"], d["ebd"] = tyd, Q.nbytes(tyd, int(ned[0])) * int(ned[1])
    d["gg"], d["ggu"], d["ggd"] = (mmg, baseg), (mmu, baseu), (mmd, based)
    max_ebg, max_ebd = max(max_ebg, d["ebg"]), max(max_ebd, d["ebd"])
    layers.append(d)
out_w, out_ty, out_rows, out_cols = tens("output.weight")
out_n = vec("output_hc_norm.weight"); out_d = tens("output_hc_down.weight")
out_u = tens("output_hc_up.weight")
cp.cuda.runtime.deviceSynchronize()
print("dense resident in %.1f s, free %.2f GB" % (time.perf_counter() - t0,
      cp.cuda.runtime.memGetInfo()[0] / 1e9), flush=True)

ids_chk = os.environ.get("KINDI_PREFILL_IDS", "")
if ids_chk:
    IDS = np.asarray([int(x) for x in ids_chk.split(",") if x.strip()], np.int64)
else:
    from kindi.gguf import GGUF
    from kindi.lightning_tokenizer import LightningTokenizer
    tokz = LightningTokenizer(GGUF(P).kv, user_defined=True)
    text = open(os.path.join(ROOT, "docs", "A3B.md"), encoding="utf-8").read()
    base = tokz.encode(text, special=True)
    if len(base) < N:
        base = (base * (N // len(base) + 1))[:N]
    IDS = np.asarray(base[:N], np.int64)
N = len(IDS)
assert N <= CTX

H_all = cp.zeros((N, hc * H), cp.float32)
HNQ = cp.zeros(N * H, cp.int8)
HNS = cp.zeros(N * H // 32, cp.float32)
HNA = cp.zeros(N * H // 32, cp.int32)
WR2 = cp.zeros((N, hc), cp.float32)
SG_all = cp.zeros((N, 1), cp.float32)
YSH = cp.zeros((N, H), cp.float32)
IDX = cp.zeros((N, nused), cp.int32)
WT = cp.zeros((N, nused), cp.float32)
slot_id = cp.arange(n_exp, dtype=cp.int32)
ple_prev = [ple_eos] * (ple_n - 1)
TAPS = []

# ---- slab buffers ----
buf = dict(
    hn=cp.zeros((S, hc * H), cp.float32), hnq=cp.zeros(S * hc * H, cp.int8),
    hns=cp.zeros(S * hc * H // 32, cp.float32), hna=cp.zeros(S * hc * H // 32, cp.int32),
    md=cp.zeros((S, lr), cp.float32), mq=cp.zeros(S * lr, cp.int8),
    ms=cp.zeros(S * lr // 32, cp.float32), ma=cp.zeros(S * lr // 32, cp.int32),
    G=cp.zeros((S, hc * H), cp.float32), x=cp.zeros((S, H), cp.float32),
    xq=cp.zeros(S * H, cp.int8), xs=cp.zeros(S * H // 32, cp.float32), xa=cp.zeros(S * H // 32, cp.int32),
    inj=cp.zeros((S, hc), cp.float32), wr=cp.zeros((S, hc), cp.float32),
    y=cp.zeros((S, H), cp.float32),
    qg=cp.zeros((S, 2 * nh * hd), cp.float32), kk=cp.zeros((S, nkv * hd), cp.float32),
    vv=cp.zeros((S, nkv * hd), cp.float32), o=cp.zeros((S, nh * hd), cp.float32),
    aq=cp.zeros(S * nh * hd, cp.int8), as_=cp.zeros(S * nh * hd // 32, cp.float32),
    aa=cp.zeros(S * nh * hd // 32, cp.int32),
    kr=cp.zeros((S, 256), cp.float32), qi=cp.zeros((S, 2048), cp.float32),
    qkv=cp.zeros((S, C), cp.float32), z=cp.zeros((S, nv * dv), cp.float32),
    b=cp.zeros((S, nv), cp.float32), a=cp.zeros((S, nv), cp.float32),
    he=cp.zeros(S * nused * fd, cp.float32), heu=cp.zeros(S * nused * fd, cp.float32),
    hq=cp.zeros(S * nused * fd, cp.int8),
    hs=cp.zeros(S * nused * fd // 32, cp.float32), ha=cp.zeros(S * nused * fd // 32, cp.int32),
    parts=cp.zeros(S * nused * H, cp.float32), yexp=cp.zeros((S, H), cp.float32),
    pslot=cp.zeros(S * nused, cp.int32), ptok=cp.zeros(S * nused, cp.int32),
    pwt=cp.zeros(S * nused, cp.float32), tlist=cp.zeros(S * nused, cp.int32),
    tile_e=cp.zeros(S * nused + n_exp, cp.int32), tile_t0=cp.zeros(S * nused + n_exp, cp.int32),
    ntiles=cp.zeros(1, cp.int32),
    sstart=cp.zeros(n_exp + 1, cp.int32),
    slen=cp.zeros(n_exp, cp.int32), r=cp.zeros((S, n_exp), cp.float32),
    idx=cp.zeros((S, nused), cp.int32), wt=cp.zeros((S, nused), cp.float32),
    shg=cp.zeros((S, fd), cp.float32), shu=cp.zeros((S, fd), cp.float32),
    shh=cp.zeros((S, fd), cp.float32), shq=cp.zeros(S * fd, cp.int8),
    shs=cp.zeros(S * fd // 32, cp.float32), sha=cp.zeros(S * fd // 32, cp.int32),
    ysh=cp.zeros((S, H), cp.float32), sg=cp.zeros((S, 1), cp.float32),
    rows=cp.zeros((S, RMAX), cp.int32), nr=cp.zeros(S, cp.int32),
    emb=cp.zeros((S, plc), cp.float32), eq=cp.zeros(S * plc, cp.int8),
    eqs=cp.zeros(S * plc // 32, cp.float32), eqa=cp.zeros(S * plc // 32, cp.int32),
    VAL=cp.zeros((S, H), cp.float32), KEY=cp.zeros((S, hc * H), cp.float32),
    PLY=cp.zeros((S, hc * H), cp.float32), GATE=cp.zeros((S, hc), cp.float32),
)
dum_q = cp.zeros(1, cp.int8); dum_s = cp.zeros(1, cp.float32); dum_a = cp.zeros(1, cp.int32)


def gmv(wt, ty, rows, cols, xq, xs, xa, xf, y, n, ldy):
    """dense product for a whole slab: one launch for Q8_0/F32."""
    nb = cols // 32
    if ty == 8:
        K.gemmT8B(wt, rows, cols, xq.reshape(-1), xs.reshape(-1), y, n, ldy)
        return
    if ty == 0:
        K.gemmT32B(wt, rows, cols, xf.reshape(-1), y, n, ldy)
        return
    if ty == 1:
        K.gemmF16B(wt, rows, cols, xf, y, n, ldy)
        return
    if ty == 30:
        for t in range(n):
            yr = y[t] if getattr(y, "ndim", 2) == 2 else y[t * ldy:t * ldy + rows]
            K.bf16mv(wt, rows, cols, cp.ascontiguousarray(xf[t * cols:(t + 1) * cols]), yr)
        return
    K.gemmKB(ty, wt, rows, cols, xq, xs, xa, y, n, ldy)


def rope_t(x, pos):
    """NeoX rope of the first rdim dims; x [T, heads, d] or [T, d], pos [T]."""
    half = rdim // 2
    ang = pos.float().unsqueeze(1) * invf_t[:half].unsqueeze(0)
    c, s = ang.cos(), ang.sin()
    y = x.clone()
    if x.dim() == 3:
        c, s = c.unsqueeze(1), s.unsqueeze(1)
    y[..., :half] = x[..., :half] * c - x[..., half:rdim] * s
    y[..., half:rdim] = x[..., half:rdim] * c + x[..., :half] * s
    return y


_ROW_CACHE = {}
_EMB_CACHE = {}


def rows_cached(table, rows):
    """decode a table's rows with a dict cache (the n-gram table repeats heavily in a prompt)"""
    out = np.empty((len(rows), W.t[table][2][0]), np.float32)
    for i, r in enumerate(rows):
        r = int(r)
        v = _ROW_CACHE.get((table, r))
        if v is None:
            v = W.rows(table, [r]).float().numpy()[0]
            _ROW_CACHE[(table, r)] = v
        out[i] = v
    return out


def ple_slab(l, t0c, n):
    d = layers[l]
    global ple_prev
    rows = m.ple_rows([int(x) for x in IDS[t0c:t0c + n]], ple_prev)
    buf["emb"][:n] = cp.asarray(rows_cached("per_layer_token_embd.weight", rows.reshape(-1)).reshape(n, -1))
    K.q8_into(buf["emb"], n * plc, buf["eq"], buf["eqs"], buf["eqa"])
    gmv(d["pk"][0], d["pk"][1], hc * H, plc, buf["eq"], buf["eqs"], buf["eqa"], buf["emb"],
        buf["KEY"], n, hc * H)
    gmv(d["pv"][0], d["pv"][1], H, plc, buf["eq"], buf["eqs"], buf["eqa"], buf["emb"],
        buf["VAL"], n, H)
    K.rmsq8gT(buf["KEY"], d["pnk"], buf["KEY"], H, hc, eps, dum_q, dum_s, dum_a, n, 0)
    K.rmsq8gT(H_all[t0c:t0c + n], d["pnq"], buf["G"], H, hc, eps, dum_q, dum_s, dum_a, n, 0)
    K.ple_gateT(buf["KEY"], buf["G"], buf["GATE"], hc, H, n)
    K.sig_bcastT(buf["GATE"], buf["VAL"], buf["hn"], hc, H, n)
    K.rmsq8gT(buf["hn"], d["pnc"], buf["KEY"], H, hc, eps, dum_q, dum_s, dum_a, n, 0)
    K.ple_convT(d["pp"][d["ppn"]], buf["KEY"], d["pcw"], buf["PLY"], hc * H, ple_k, ple_dil, n)
    K.ple_pushT(d["pp"][d["ppn"]], buf["KEY"], d["pp"][1 - d["ppn"]], ple_pad, hc * H, n)
    d["ppn"] = 1 - d["ppn"]
    K.addscale(H_all[t0c:t0c + n], buf["hn"], H_all[t0c:t0c + n], n * hc * H, 1.0)
    K.addscale(H_all[t0c:t0c + n], buf["PLY"], H_all[t0c:t0c + n], n * hc * H, 1.0)
    ple_prev = np.asarray((list(ple_prev) + [int(x) for x in IDS[t0c:t0c + n]])[-(ple_n - 1):], np.int64)


def qsa_slab(l, d, t0c, n):
    """GPU QSA: raw keys -> block keys -> scores -> top512 -> rows (selected 2048 + tail)."""
    dk_ = d["idx_d"]
    K.gemmT8B(d["ikp"][0], dk_, H, buf["xq"], buf["xs"], buf["kr"], n, buf["kr"].shape[1])
    K.gemmT8B(d["iqp"][0], d["ni"] * dk_, H, buf["xq"], buf["xs"], buf["qi"], n, buf["qi"].shape[1])
    cp.cuda.Stream.null.synchronize()
    IK = d["ik"]
    IK[t0c:t0c + n] = buf["kr"][:n, :dk_]
    cp.cuda.Stream.null.synchronize()
    pos = torch.arange(t0c, t0c + n, device=dev, dtype=torch.int64)
    nb = (t0c + n) // 4
    if nb < 1 or t0c + n <= 2048:
        buf["nr"][:n] = 0
        return
    ik_t = torch.as_tensor(IK, device=dev)
    bk = ik_t[:nb * 4].view(nb, 4, dk_).mean(1)
    bk = bk * torch.rsqrt(bk.pow(2).mean(-1, keepdim=True) + eps) * d["ikn_t"]
    bk = rope_t(bk, torch.arange(nb, device=dev) * 4)
    qi = torch.as_tensor(buf["qi"], device=dev)[:n, :d["ni"] * dk_].view(n, d["ni"], dk_).clone()
    qi = qi * torch.rsqrt(qi.pow(2).mean(-1, keepdim=True) + eps) * d["iqn_t"]
    qi = rope_t(qi, pos)
    nvis = (pos + 1) // 4
    tq = 256
    for a in range(0, n, tq):
        na = min(tq, n - a)
        q = qi[a:a + na]
        sc = torch.relu(q @ bk.T).sum(1) / (dk_ ** 0.5)
        nb_a = torch.arange(nb, device=dev)
        sc = sc.masked_fill(nb_a.unsqueeze(0) >= nvis[a:a + na].unsqueeze(1), float("-inf"))
        kk = min(512, nb)
        idx = torch.topk(sc, kk, dim=1).indices
        sel = (idx.unsqueeze(2) * 4 + torch.arange(4, device=dev)).reshape(na, kk * 4)
        torch.as_tensor(buf["rows"], device=dev)[a:a + na, :kk * 4] = sel.to(torch.int32)
        tl = (pos[a:a + na] - 4 * nvis[a:a + na]).clamp(0, 3)
        tail = (4 * nvis[a:a + na].unsqueeze(1) + torch.arange(3, device=dev)).clamp(
            max=pos[a:a + na].unsqueeze(1))
        torch.as_tensor(buf["rows"], device=dev)[a:a + na, kk * 4:kk * 4 + 3] = tail.to(torch.int32)
        nr = torch.where(pos[a:a + na] + 1 > 2048, kk * 4 + tl,
                         torch.zeros_like(tl))
        torch.as_tensor(buf["nr"], device=dev)[a:a + na] = nr.to(torch.int32)
    cp.cuda.Stream.null.synchronize()


def attn_slab(l, d, t0c, n):
    Hs = H_all[t0c:t0c + n]
    K.q8_into(buf["x"], n * H, buf["xq"], buf["xs"], buf["xa"])
    gmv(d["q"][0], d["q"][1], 2 * nh * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"],
        buf["qg"], n, 2 * nh * hd)
    gmv(d["k"][0], d["k"][1], nkv * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"],
        buf["kk"], n, nkv * hd)
    gmv(d["v"][0], d["v"][1], nkv * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"],
        buf["vv"], n, nkv * hd)
    qsa_slab(l, d, t0c, n)
    posd[...] = t0c
    K.attnKV_rot4(buf["kk"], buf["vv"], d["kn"], invf, posd, d["kc"], d["vc"],
                  nkv, hd, rdim, l, eps, n, CTX)
    K.attn_rows_rot4T(buf["qg"], buf["kk"], buf["vv"], d["qn"], d["kn"], invf, posd,
                      d["kc"], d["vc"], buf["rows"], buf["nr"], buf["o"], nh, nkv, hd,
                      rdim, l, n, RMAX, eps, scale)
    K.q8_into(buf["o"], n * nh * hd, buf["aq"], buf["as_"], buf["aa"])
    gmv(d["o"][0], d["o"][1], H, nh * hd, buf["aq"], buf["as_"], buf["aa"], buf["o"],
        buf["y"], n, H)


def gdn_slab(l, d, t0c, n):
    K.q8_into(buf["x"], n * H, buf["xq"], buf["xs"], buf["xa"])
    gmv(d["qkv"][0], d["qkv"][1], C, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["qkv"], n, C)
    gmv(d["ag"][0], d["ag"][1], nv * dv, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["z"], n, nv * dv)
    gmv(d["be"][0], d["be"][1], nv, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["b"], n, nv)
    gmv(d["al"][0], d["al"][1], nv, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], buf["a"], n, nv)
    K.gdnT(buf["qkv"], buf["z"], buf["b"], buf["a"], d["cw"], d["prev"], kw, d["ssma"],
           d["dtb"], d["sn"], d["S"], buf["o"], nk, nv, dk, dv, C, eps, n, 1)
    K.q8_into(buf["o"], n * nv * dv, buf["aq"], buf["as_"], buf["aa"])
    gmv(d["so"][0], d["so"][1], H, nv * dv, buf["aq"], buf["as_"], buf["aa"], buf["o"],
        buf["y"], n, H)


def mixer_slab(l, t0c, n):
    d = layers[l]
    Hs = H_all[t0c:t0c + n]
    if l in ple_layers:
        ple_slab(l, t0c, n)
    K.rmsq8gT(Hs, d["an"], buf["hn"], H, hc, eps, buf["hnq"], buf["hns"], buf["hna"], n, 1)
    gmv(d["ad"][0], d["ad"][1], lr, hc * H, buf["hnq"], buf["hns"], buf["hna"], buf["hn"],
        buf["md"], n, lr)
    K.silu_q8T(buf["md"], lr, 1.0 / hc, buf["mq"], buf["ms"], buf["ma"], n)
    gmv(d["au"][0], d["au"][1], hc * H, lr, buf["mq"], buf["ms"], buf["ma"], buf["md"],
        buf["G"], n, hc * H)
    K.hc_mixT(buf["G"], buf["hn"], buf["x"], hc, H, n)
    gmv(d["ai"][0], d["ai"][1], hc, hc * H, buf["hnq"], buf["hns"], buf["hna"], buf["hn"],
        buf["inj"], n, hc)
    K.hc_wrT(buf["inj"], buf["wr"], hc, 1.0 / hc, n)
    if l in attn_layers:
        attn_slab(l, d, t0c, n)
    else:
        gdn_slab(l, d, t0c, n)
    K.hc_writeT(Hs, buf["y"], buf["wr"], hc, H, n)
    K.rmsq8gT(Hs, d["fn"], buf["hn"], H, hc, eps, buf["hnq"], buf["hns"], buf["hna"], n, 1)
    gmv(d["fd"][0], d["fd"][1], lr, hc * H, buf["hnq"], buf["hns"], buf["hna"], buf["hn"],
        buf["md"], n, lr)
    K.silu_q8T(buf["md"], lr, 1.0 / hc, buf["mq"], buf["ms"], buf["ma"], n)
    gmv(d["fu"][0], d["fu"][1], hc * H, lr, buf["mq"], buf["ms"], buf["ma"], buf["md"],
        buf["G"], n, hc * H)
    K.hc_mixT(buf["G"], buf["hn"], buf["x"], hc, H, n)
    gmv(d["fi"][0], d["fi"][1], hc, hc * H, buf["hnq"], buf["hns"], buf["hna"], buf["hn"],
        buf["inj"], n, hc)
    K.hc_wrT(buf["inj"], buf["wr"], hc, 1.0 / hc, n)
    xq = HNQ[t0c * H:(t0c + n) * H]
    xs = HNS[t0c * H // 32:(t0c + n) * H // 32]
    xa = HNA[t0c * H // 32:(t0c + n) * H // 32]
    K.q8_into(buf["x"], n * H, xq, xs, xa)
    WR2[t0c:t0c + n] = buf["wr"][:n]
    gmv(d["sh_g"][0], d["sh_g"][1], 1, H, xq, xs, xa, buf["x"], SG_all[t0c:t0c + n], n, 1)
    gmv(d["router"][0], d["router"][1], n_exp, H, xq, xs, xa, buf["x"], buf["r"], n, n_exp)
    K.topkT(buf["r"], n_exp, nused, IDX[t0c:t0c + n], WT[t0c:t0c + n], n)
    # the shared expert for this slab (its gate is stored above; it is added after the experts)
    gmv(d["shg"][0], d["shg"][1], fd, H, xq, xs, xa, buf["x"], buf["shg"], n, fd)
    gmv(d["shu"][0], d["shu"][1], fd, H, xq, xs, xa, buf["x"], buf["shu"], n, fd)
    K.silu_mul(buf["shg"], buf["shu"], buf["shh"], n * fd)
    K.q8_into(buf["shh"], n * fd, buf["shq"], buf["shs"], buf["sha"])
    gmv(d["shd"][0], d["shd"][1], H, fd, buf["shq"], buf["shs"], buf["sha"], buf["shh"],
        buf["ysh"], n, H)
    YSH[t0c:t0c + n] = buf["ysh"][:n]


def head_rows(rows):
    rr = cp.asarray(np.asarray(rows, np.int64))
    k = len(rows)
    hr = H_all[rr]
    K.rmsq8gT(hr, out_n, buf["hn"], H, hc, eps, buf["hnq"], buf["hns"], buf["hna"], k, 1)
    gmv(out_d[0], out_d[1], lr, hc * H, buf["hnq"], buf["hns"], buf["hna"], buf["hn"],
        buf["md"], k, lr)
    K.silu_q8T(buf["md"], lr, 1.0 / hc, buf["mq"], buf["ms"], buf["ma"], k)
    gmv(out_u[0], out_u[1], hc * H, lr, buf["mq"], buf["ms"], buf["ma"], buf["md"],
        buf["G"], k, hc * H)
    K.hc_mixT(buf["G"], buf["hn"], buf["x"], hc, H, k)
    K.q8_into(buf["x"], k * H, buf["xq"], buf["xs"], buf["xa"])
    lg = cp.zeros((k, out_rows), cp.float32)
    gmv(out_w, out_ty, out_rows, H, buf["xq"], buf["xs"], buf["xa"], buf["x"], lg, k, out_rows)
    return cp.asnumpy(lg)


# experts: two whole-256 buffers, uploaded one layer ahead
sets = [{"wg": cp.zeros(max_ebg * n_exp, np.uint8), "wu": cp.zeros(max_ebg * n_exp, np.uint8),
         "wd": cp.zeros(max_ebd * n_exp, np.uint8)} for _ in range(2)]
for b, s in enumerate(sets):
    for d in layers:
        d["wg%d" % b], d["wu%d" % b], d["wd%d" % b] = s["wg"], s["wu"], s["wd"]
paths = {id(mm): fh.name for fh, mm in W.files}
streamer = LayerStreamer(layers, max_ebg, max_ebd, n_exp, paths)
cp.cuda.runtime.deviceSynchronize()
print("two %d-expert sets resident, free %.2f GB" % (2 * n_exp,
      cp.cuda.runtime.memGetInfo()[0] / 1e9), flush=True)

# embeddings
t0 = time.perf_counter()
for b0 in range(0, N, S):
    n = min(S, N - b0)
    emb = rows_cached("token_embd.weight", IDS[b0:b0 + n])
    H_all[b0:b0 + n] = cp.asarray(np.tile(emb, (1, hc)))
cp.cuda.runtime.deviceSynchronize()
print("embeddings: %d rows in %.1f s" % (N, time.perf_counter() - t0), flush=True)


def moe_slab(l, t0c, n):
    d = layers[l]
    bsel = l & 1
    xq = HNQ[t0c * H:(t0c + n) * H]
    xs = HNS[t0c * H // 32:(t0c + n) * H // 32]
    xa = HNA[t0c * H // 32:(t0c + n) * H // 32]
    np_ = n * nused
    K.route_list(IDX[t0c:t0c + n], slot_id, WT[t0c:t0c + n], nused, n, buf["pslot"],
                 buf["ptok"], buf["pwt"], n_exp, buf["sstart"], buf["slen"], buf["tlist"])
    if MERGEK and int(d["ty_g"]) in K32_TY and int(d["ty_d"]) in K32_TY:
        tmax = np_ // 32 + n_exp
        K.build_tiles(buf["sstart"], buf["slen"], n_exp, 32, tmax, buf["tile_e"], buf["tile_t0"],
                      buf["ntiles"])
        K.gemm_k32(d["ty_g"], d["wg%d" % bsel], fd, H, xq, xs, xa, buf["ptok"],
                   buf["sstart"], buf["slen"], buf["tile_e"], buf["tile_t0"], tmax, 0,
                   buf["he"], fd, ntiles_dev=buf["ntiles"])
        K.gemm_k32(d["ty_g"], d["wu%d" % bsel], fd, H, xq, xs, xa, buf["ptok"],
                   buf["sstart"], buf["slen"], buf["tile_e"], buf["tile_t0"], tmax, 0,
                   buf["heu"], fd, ntiles_dev=buf["ntiles"])
        K.silu_mul(buf["he"], buf["heu"], buf["he"], np_ * fd)
        K.q8_into(buf["he"], np_ * fd, buf["hq"], buf["hs"], buf["ha"])
        K.gemm_k32(d["ty_d"], d["wd%d" % bsel], H, fd, buf["hq"], buf["hs"], buf["ha"],
                   buf["ptok"], buf["sstart"], buf["slen"], buf["tile_e"], buf["tile_t0"],
                   tmax, 1, buf["parts"], H, ntiles_dev=buf["ntiles"])
    elif MERGE8 and int(d["ty_g"]) in MULTI_TY and int(d["ty_d"]) in MULTI_TY:
        ss = cp.asnumpy(buf["sstart"][:n_exp + 1])
        te, tt = [], []
        for e in range(n_exp):
            ln = int(ss[e + 1]) - int(ss[e])
            for t0 in range(0, ln, 8):
                te.append(e); tt.append(t0)
        ntiles = len(te)
        buf["tile_e"][:ntiles] = cp.asarray(np.asarray(te, np.int32))
        buf["tile_t0"][:ntiles] = cp.asarray(np.asarray(tt, np.int32))
        K.gate_up_multi8(d["ty_g"], d["wg%d" % bsel], d["wu%d" % bsel], fd, H, xq, xs, xa,
                         buf["ptok"], buf["sstart"], buf["slen"], buf["tile_e"], buf["tile_t0"],
                         ntiles, buf["he"])
        K.q8_into(buf["he"], np_ * fd, buf["hq"], buf["hs"], buf["ha"])
        K.down_multi8(d["ty_d"], d["wd%d" % bsel], H, fd, buf["hq"], buf["hs"], buf["ha"],
                      buf["sstart"], buf["slen"], buf["tile_e"], buf["tile_t0"], ntiles,
                      buf["parts"])
    elif EB <= 0 or EB >= n_exp:
        K.gate_upT(d["ty_g"], d["wg%d" % bsel], d["wu%d" % bsel], fd, H, xq, xs, xa,
                   buf["pslot"], buf["ptok"], np_, buf["he"])
        K.q8_into(buf["he"], np_ * fd, buf["hq"], buf["hs"], buf["ha"])
        K.downT(d["ty_d"], d["wd%d" % bsel], H, fd, buf["hq"], buf["hs"], buf["ha"],
                buf["pslot"], np_, buf["parts"])
    else:
        ss = cp.asnumpy(buf["sstart"][:n_exp + 1])
        for e0 in range(0, n_exp, EB):
            p0, p1 = int(ss[e0]), int(ss[min(e0 + EB, n_exp)])
            if p1 <= p0:
                continue
            npb = p1 - p0
            K.gate_upT(d["ty_g"], d["wg%d" % bsel], d["wu%d" % bsel], fd, H, xq, xs, xa,
                       buf["pslot"][p0:p1], buf["ptok"][p0:p1], npb, buf["he"][p0 * fd:])
            K.q8_into(buf["he"][p0 * fd:p1 * fd], npb * fd, buf["hq"][p0 * fd:],
                      buf["hs"][p0 * fd // 32:], buf["ha"][p0 * fd // 32:])
            K.downT(d["ty_d"], d["wd%d" % bsel], H, fd, buf["hq"][p0 * fd:],
                    buf["hs"][p0 * fd // 32:], buf["ha"][p0 * fd // 32:],
                    buf["pslot"][p0:p1], npb, buf["parts"][p0 * H:])
    K.combineT_list(buf["parts"], buf["pwt"], buf["tlist"], buf["pslot"], nused, H, n, buf["yexp"])
    K.addgatedT(buf["yexp"], YSH[t0c:t0c + n], SG_all[t0c:t0c + n], buf["y"], H, n)
    K.hc_writeT(H_all[t0c:t0c + n], buf["y"], WR2[t0c:t0c + n], hc, H, n)


TQ = {"mixer": 0.0, "moe": 0.0, "wait": 0.0}
NL = ONLY_L or L
t_all = time.perf_counter()
streamer.start(0, 0)
for l in range(NL):
    if l + 1 < NL:
        streamer.start(l + 1, (l + 1) & 1)
    cp.cuda.Stream.null.synchronize()
    tm = time.perf_counter()
    for b0 in range(0, N, S):
        mixer_slab(l, b0, min(S, N - b0))
    cp.cuda.Stream.null.synchronize()
    TQ["mixer"] += time.perf_counter() - tm
    tw = time.perf_counter()
    streamer.done[l & 1].wait()
    TQ["wait"] += time.perf_counter() - tw
    if streamer.err is not None:
        raise streamer.err
    tm = time.perf_counter()
    for b0 in range(0, N, S):
        moe_slab(l, b0, min(S, N - b0))
    cp.cuda.Stream.null.synchronize()
    TQ["moe"] += time.perf_counter() - tm
    streamer.moe_done[l & 1].record()
    if SAVE_TAP:
        TAPS.append(cp.asnumpy(H_all).copy())
    print("L%02d %s mixer %.3f s, moe %.3f s | h[%d] |%.4f|"
          % (l, "attn" if l in attn_layers else "gdn ", TQ["mixer"], TQ["moe"], N - 1,
             float(cp.linalg.norm(H_all[N - 1]))), flush=True)
streamer.join()
cp.cuda.runtime.deviceSynchronize()
dt_all = time.perf_counter() - t_all
print("slab: %d tokens in %.2f s = %.1f tok/s (mixer %.1f s, moe %.1f s, wait %.1f s)"
      % (N, dt_all, N / dt_all, TQ["mixer"], TQ["moe"], TQ["wait"]), flush=True)

if NL == L:
    rows = sorted(set([int(x) for x in PROBE if 0 <= int(x) < N] + [N - 1]))
    t0 = time.perf_counter()
    lg = np.stack([head_rows([r])[0] for r in rows])
    cp.cuda.runtime.deviceSynchronize()
    print("head for rows %s in %.2f s" % (rows, time.perf_counter() - t0), flush=True)
    for i, r in enumerate(rows):
        print("row %d: argmax %d top5 %s" % (r, int(np.argmax(lg[i])), np.argsort(-lg[i])[:5].tolist()),
              flush=True)
    if SAVE:
        np.savez(SAVE, rows=np.asarray(rows), logits=lg)
        print("saved %s" % SAVE, flush=True)
if SAVE_TAP:
    np.savez(SAVE_TAP, **{"l%d" % i: TAPS[i] for i in range(len(TAPS))})
    print("saved %d layer taps" % len(TAPS), flush=True)
