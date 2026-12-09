"""Layer-major batched prefill for qwen4exp (Qwen4-35B-A3B / Qwen3.8-Flash-Next).

One prompt runs as consecutive chunks of T <= 32 tokens.  For every layer the whole prompt's
chunks are processed before the next layer (layer-major): the layer's 256-expert set is read
from the file once into two device buffers while its MoE runs over all tokens, so the expert
bytes are paid once per layer instead of once per token.  Dense weights (Q8_0/F32 in these
GGUFs) run through the batched GEMM kernels; the routed experts (Q5_K/Q6_K here) run through
gate_upT/downT over every (token, slot) pair of the layer.

Attention is the rot4 cache with the same QSA selection as the token engine: every 4-token
block's indexer key is built incrementally, the indexer scores the visible complete blocks,
and each query attends its 512 best blocks (2,048 tokens) plus the tail.  Up to 2,048 visible
tokens the mask is plain causal, exactly as qwen4exp_ref.qsa_mask does it.

Run: python hip_moe/prefill_qwen4.py
Env: KINDI_MOE_MODEL, KINDI_PREFILL_N (65536), KINDI_PREFILL_T (32), KINDI_CTX (65536),
     KINDI_PROBE (comma-separated positions for the head), KINDI_ONLY_L, KINDI_DEBUG.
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
from hip_moe.prefill_exact import LayerStreamer
from kindi.qwen4exp_ref import Model
from kindi import qwen4exp_quant as Q
from kindi_hip.rocm import get_runtime

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf")
N = int(os.environ.get("KINDI_PREFILL_N", "64"))
TMAX = int(os.environ.get("KINDI_PREFILL_T", "32"))
CTX = int(os.environ.get("KINDI_CTX", "65536"))
PROBE = [int(x) for x in os.environ.get("KINDI_PROBE", "").split(",") if x.strip()]
ONLY_L = int(os.environ.get("KINDI_ONLY_L", "0"))
DEBUG = int(os.environ.get("KINDI_DEBUG", "0"))
PROF = int(os.environ.get("KINDI_PROF", "0"))
PROF_L = int(os.environ.get("KINDI_PROF_L", "-1"))
PROF_B0 = int(os.environ.get("KINDI_PROF_B0", "0"))
SAVE = os.environ.get("KINDI_SAVE_LOGITS", "")
SAVE_TAP = os.environ.get("KINDI_SAVE_TAP", "")
SAVE_ST = os.environ.get("KINDI_STAGE_TAP", "")

m = Model(P)
K = Kernels()
_PRT = get_runtime(); _HIP = _PRT.hip
PMARKS = []
PROF_ACT = [False]


def mk(name):
    """close the previous GPU interval and open one named `name` (empty marks are dropped)"""
    if not PROF_ACT[0]:
        return
    if PMARKS and PMARKS[-1][2] is None:
        e = cp.cuda.Event(); e.record(); PMARKS[-1][2] = e
    e0 = cp.cuda.Event(); e0.record(); PMARKS.append([name, e0, None])


def prof_report():
    if not PMARKS:
        return
    e = cp.cuda.Event(); e.record(); PMARKS[-1][2] = e
    cp.cuda.Stream.null.synchronize()
    import ctypes
    acc = {}
    for name, e0, e1 in PMARKS:
        if e1 is None:
            continue
        ms = ctypes.c_float()
        _HIP.hipEventElapsedTime(ctypes.byref(ms), ctypes.c_void_p(e0.ptr), ctypes.c_void_p(e1.ptr))
        acc[name] = acc.get(name, 0.0) + ms.value
    print("prof (one chunk, ms): %s" % {k: round(v, 3) for k, v in
                                        sorted(acc.items(), key=lambda kv: -kv[1])}, flush=True)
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
ple_k, ple_dil = m.ple_kernel, m.ple_n
ple_n = m.ple_n
ple_pad = (ple_k - 1) * ple_dil
ple_eos = m.ple_eos
eps = m.eps
attn_layers = set(l for l in range(L) if (l + 1) % m.interval == 0)
ple_layers = set(m.ple_layers)
plc = int(W.t["blk.%d.ple_key.weight" % sorted(ple_layers)[0]][2][0]) if ple_layers else H
scale = 1.0 / hd ** 0.5
invf = cp.asarray(m.inv_freq.float().numpy())
invf_np = m.inv_freq.float().numpy().astype(np.float32)
posd = cp.zeros(1, cp.int32)
RMAX = 2048 + 4
assert hd == 256 and nh // nkv <= 8, "the batched rot4 rows kernel needs hd=256, rep<=8"
print("H=%d L=%d hc=%d lr=%d | nh=%d nkv=%d hd=%d rdim=%d | nk=%d dk=%d nv=%d dv=%d C=%d |"
      " nexp=%d nused=%d fd=%d plc=%d | attn %d, ple %s | N=%d T=%d"
      % (H, L, hc, lr, nh, nkv, hd, rdim, nk, dk, nv, dv, C, n_exp, nused, fd, plc,
         len(attn_layers), sorted(ple_layers), N, TMAX), flush=True)


def tens(name):
    mm, base, ne, ty = W.t[name]
    cols = int(ne[0])
    rows = int(ne[1]) if len(ne) > 1 else 1
    return cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(ty, cols) * rows, base)), ty, rows, cols


def vec(name):
    return cp.asarray(W.get(name).float().numpy().reshape(-1))


# ---- dense weights (all resident: Q8_0 / F32 in these files) ----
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
        d["iqn_np"] = W.get(p + "indexer.q_norm.weight").float().numpy()
        d["ikn_np"] = W.get(p + "indexer.k_norm.weight").float().numpy()
        d["idx_d"] = d["ikp"][2]
        d["ni"] = d["iqp"][2] // d["idx_d"]
        rb = (hd // 32) * 14
        d["kc"] = cp.zeros((CTX, nkv, rb), cp.uint8); d["vc"] = cp.zeros((CTX, nkv, rb), cp.uint8)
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
print("dense resident in %.1f s, free %.2f GB (expert max %.2f/%.2f MB per expert)"
      % (time.perf_counter() - t0, cp.cuda.runtime.memGetInfo()[0] / 1e9,
         max_ebg / 1e6, max_ebd / 1e6), flush=True)

# ---- prompt ----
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
assert N <= CTX, "prompt longer than the rot4 cache (%d > %d)" % (N, CTX)

# ---- global state: the residual streams, the MoE input q8, the routing, the QSA block keys ----
H_all = cp.zeros((N, hc * H), cp.float32)
HNQ = cp.zeros(N * H, cp.int8)
HNS = cp.zeros(N * H // 32, cp.float32)
HNA = cp.zeros(N * H // 32, cp.int32)
WR2 = cp.zeros((N, hc), cp.float32)
SG_all = cp.zeros((N, 1), cp.float32)
IDX = cp.zeros((N, nused), cp.int32)
WT = cp.zeros((N, nused), cp.float32)
qsd = []
for l in range(L):
    if l in attn_layers:
        qsd.append({"ik": np.zeros((CTX, layers[l]["idx_d"]), np.float32),
                    "bk": np.zeros((CTX // 4, layers[l]["idx_d"]), np.float32), "nb": 0})
    else:
        qsd.append(None)
slot_id = cp.arange(n_exp, dtype=cp.int32)
ple_prev = [ple_eos] * (ple_n - 1)

# ---- one chunk's buffers ----
T = TMAX
buf = dict(
    hn=cp.zeros((T, hc * H), cp.float32), hnq=cp.zeros(T * hc * H, cp.int8),
    hns=cp.zeros(T * hc * H // 32, cp.float32), hna=cp.zeros(T * hc * H // 32, cp.int32),
    md=cp.zeros((T, lr), cp.float32), mq=cp.zeros(T * lr, cp.int8),
    ms=cp.zeros(T * lr // 32, cp.float32), ma=cp.zeros(T * lr // 32, cp.int32),
    G=cp.zeros((T, hc * H), cp.float32), x=cp.zeros((T, H), cp.float32),
    xq=cp.zeros(T * H, cp.int8), xs=cp.zeros(T * H // 32, cp.float32), xa=cp.zeros(T * H // 32, cp.int32),
    inj=cp.zeros((T, hc), cp.float32), wr=cp.zeros((T, hc), cp.float32),
    y=cp.zeros((T, H), cp.float32),
    qg=cp.zeros((T, 2 * nh * hd), cp.float32), kk=cp.zeros((T, nkv * hd), cp.float32),
    vv=cp.zeros((T, nkv * hd), cp.float32), o=cp.zeros((T, nh * hd), cp.float32),
    aq=cp.zeros(T * nh * hd, cp.int8), as_=cp.zeros(T * nh * hd // 32, cp.float32),
    aa=cp.zeros(T * nh * hd // 32, cp.int32),
    kr=cp.zeros((T, 4096), cp.float32), qi=cp.zeros((T, 4096), cp.float32),
    qkv=cp.zeros((T, C), cp.float32), z=cp.zeros((T, nv * dv), cp.float32),
    b=cp.zeros((T, nv), cp.float32), a=cp.zeros((T, nv), cp.float32),
    he=cp.zeros(T * nused * fd, cp.float32), hq=cp.zeros(T * nused * fd, cp.int8),
    hs=cp.zeros(T * nused * fd // 32, cp.float32), ha=cp.zeros(T * nused * fd // 32, cp.int32),
    parts=cp.zeros(T * nused * H, cp.float32), yexp=cp.zeros((T, H), cp.float32),
    pslot=cp.zeros(T * nused, cp.int32), ptok=cp.zeros(T * nused, cp.int32),
    pwt=cp.zeros(T * nused, cp.float32), sstart=cp.zeros(n_exp + 1, cp.int32),
    slen=cp.zeros(n_exp, cp.int32), r=cp.zeros((T, n_exp), cp.float32),
    idx=cp.zeros((T, nused), cp.int32), wt=cp.zeros((T, nused), cp.float32),
    shg=cp.zeros((T, fd), cp.float32), shu=cp.zeros((T, fd), cp.float32),
    shh=cp.zeros((T, fd), cp.float32), shq=cp.zeros(T * fd, cp.int8),
    shs=cp.zeros(T * fd // 32, cp.float32), sha=cp.zeros(T * fd // 32, cp.int32),
    ysh=cp.zeros((T, H), cp.float32), sg=cp.zeros((T, 1), cp.float32),
    rows=cp.zeros((T, RMAX), cp.int32), nr=cp.zeros(T, cp.int32),
    logits=cp.zeros((8, out_rows), cp.float32),
    emb=cp.zeros((T, plc), cp.float32), eq=cp.zeros(T * plc, cp.int8),
    eqs=cp.zeros(T * plc // 32, cp.float32), eqa=cp.zeros(T * plc // 32, cp.int32),
    KEY=cp.zeros((T, hc * H), cp.float32), VAL=cp.zeros((T, H), cp.float32),
    KEYN=cp.zeros((T, hc * H), cp.float32), QRY=cp.zeros((T, hc * H), cp.float32),
    GATE=cp.zeros((T, hc), cp.float32), GV=cp.zeros((T, hc * H), cp.float32),
    GVN=cp.zeros((T, hc * H), cp.float32), PLY=cp.zeros((T, hc * H), cp.float32),
)
dum_q = cp.zeros(1, cp.int8); dum_s = cp.zeros(1, cp.float32); dum_a = cp.zeros(1, cp.int32)


def gmv(wt_, ty, rows, cols, xq, xs, xa, xf, y, n, ldy):
    """dense product: the batched GEMM for Q8_0/F32, else the per-token row kernel."""
    nb = cols // 32
    xq, xs, xa, xf = xq.reshape(-1), xs.reshape(-1), xa.reshape(-1), xf.reshape(-1)
    if ty == 8:
        for b0 in range(0, n, 32):
            K.gemmT8(wt_, rows, cols, xq[b0 * cols:], xs[b0 * nb:], y[b0:], min(32, n - b0), ldy)
        return
    if ty == 0:
        K.f32mvT(wt_, rows, cols, xf, y, n, ldy)
        return
    for t in range(n):
        yr = y[t] if getattr(y, "ndim", 2) == 2 else y[t * ldy:t * ldy + rows]
        if ty == 1:
            K.f16mv(wt_, rows, cols, cp.ascontiguousarray(xf[t * cols:(t + 1) * cols]), yr)
        elif ty == 30:
            K.bf16mv(wt_, rows, cols, cp.ascontiguousarray(xf[t * cols:(t + 1) * cols]), yr)
        else:
            K.mv4k(ty, wt_, rows, cols, cp.ascontiguousarray(xq[t * cols:(t + 1) * cols]),
                   cp.ascontiguousarray(xs[t * nb:(t + 1) * nb]),
                   cp.ascontiguousarray(xa[t * nb:(t + 1) * nb]), yr)


def rope_np(x, pos):
    half = rdim // 2
    ang = np.asarray(pos, np.float32).reshape(-1, 1) * invf_np[:half].reshape(1, -1)
    c, s = np.cos(ang), np.sin(ang)
    y = x.copy()
    y[:, :half] = x[:, :half] * c - x[:, half:rdim] * s
    y[:, half:rdim] = x[:, half:rdim] * c + x[:, :half] * s
    return y


def ple_chunk(l, t0c, n):
    d = layers[l]
    global ple_prev
    rows = m.ple_rows([int(x) for x in IDS[t0c:t0c + n]], ple_prev)
    emb = W.rows("per_layer_token_embd.weight", rows.reshape(-1)).float().numpy().reshape(n, -1)
    buf["emb"][:n] = cp.asarray(emb)
    K.q8_into(buf["emb"], n * plc, buf["eq"], buf["eqs"], buf["eqa"])
    gmv(d["pk"][0], d["pk"][1], hc * H, plc, buf["eq"], buf["eqs"], buf["eqa"], buf["emb"],
        buf["KEY"], n, hc * H)
    gmv(d["pv"][0], d["pv"][1], H, plc, buf["eq"], buf["eqs"], buf["eqa"], buf["emb"],
        buf["VAL"], n, H)
    K.rmsq8gT(buf["KEY"], d["pnk"], buf["KEYN"], H, hc, eps, dum_q, dum_s, dum_a, n, 0)
    K.rmsq8gT(H_all[t0c:t0c + n], d["pnq"], buf["QRY"], H, hc, eps,
              dum_q, dum_s, dum_a, n, 0)
    K.ple_gateT(buf["KEYN"], buf["QRY"], buf["GATE"], hc, H, n)
    K.sig_bcastT(buf["GATE"], buf["VAL"], buf["GV"], hc, H, n)
    K.rmsq8gT(buf["GV"], d["pnc"], buf["GVN"], H, hc, eps, dum_q, dum_s, dum_a, n, 0)
    K.ple_convT(d["pp"][d["ppn"]], buf["GVN"], d["pcw"], buf["PLY"], hc * H, ple_k, ple_dil, n)
    K.ple_pushT(d["pp"][d["ppn"]], buf["GVN"], d["pp"][1 - d["ppn"]], ple_pad, hc * H, n)
    d["ppn"] = 1 - d["ppn"]
    K.addscale(H_all[t0c:t0c + n], buf["GV"], H_all[t0c:t0c + n], n * hc * H, 1.0)
    K.addscale(H_all[t0c:t0c + n], buf["PLY"], H_all[t0c:t0c + n], n * hc * H, 1.0)
    ple_prev = np.asarray((list(ple_prev) + [int(x) for x in IDS[t0c:t0c + n]])[-(ple_n - 1):], np.int64)


def qsa_chunk(l, d, t0c, n):
    """the token engine's qsa_rows for T tokens: raw indexer keys, block keys, per-token rows"""
    t1 = time.perf_counter()
    dk_ = d["idx_d"]
    kr = cp.asnumpy(buf["kr"].reshape(-1)[:n * dk_]).reshape(n, dk_)
    qi = cp.asnumpy(buf["qi"].reshape(-1)[:n * d["ni"] * dk_]).reshape(n, d["ni"], dk_)
    qs = qsd[l]
    qs["ik"][t0c:t0c + n] = kr
    upto = (t0c + n) // 4
    for b in range(qs["nb"], upto):
        blk = qs["ik"][4 * b:4 * b + 4].mean(0)
        blk = blk * (1.0 / np.sqrt((blk * blk).mean() + eps)) * d["ikn_np"]
        qs["bk"][b] = rope_np(blk[None, :], np.array([4 * b]))[0]
    qs["nb"] = upto
    if t0c + n <= 2048:
        buf["nr"][:n] = 0
        return
    qn = qi * (1.0 / np.sqrt((qi * qi).mean(-1, keepdims=True) + eps)) * d["iqn_np"]
    qn = rope_np(qn.reshape(n * d["ni"], dk_),
                 np.repeat(t0c + np.arange(n), d["ni"])).reshape(n, d["ni"], dk_)
    nvis_max = upto
    bkc = qs["bk"][:nvis_max]
    sc = np.maximum(qn.reshape(n * d["ni"], dk_) @ bkc.T, 0.0).reshape(n, d["ni"], nvis_max).sum(1)
    sc /= np.sqrt(dk_)
    rows_host = np.zeros((n, RMAX), np.int32)
    nr_host = np.zeros(n, np.int32)
    for i in range(n):
        p = t0c + i
        if p + 1 <= 2048:
            continue
        nvis = (p + 1) // 4
        s = sc[i, :nvis]
        k = min(512, nvis)
        top = np.argpartition(-s, k - 1)[:k]
        posn = (top[:, None] * 4 + np.arange(4)[None, :]).reshape(-1)
        tail = np.arange(nvis * 4, p)
        rr = np.sort(np.concatenate((posn, tail)))
        rows_host[i, :len(rr)] = rr
        nr_host[i] = len(rr)
    buf["rows"][:n] = cp.asarray(rows_host)
    buf["nr"][:n] = cp.asarray(nr_host)
    TQ["qsa"] += time.perf_counter() - t1


def attn_chunk(l, d, t0c, n):
    K.q8_into(buf["x"], n * H, buf["xq"], buf["xs"], buf["xa"])
    gmv(d["q"][0], d["q"][1], 2 * nh * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"],
        buf["qg"], n, 2 * nh * hd)
    gmv(d["k"][0], d["k"][1], nkv * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"],
        buf["kk"], n, nkv * hd)
    gmv(d["v"][0], d["v"][1], nkv * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["x"],
        buf["vv"], n, nkv * hd)
    gmv(d["ikp"][0], d["ikp"][1], d["idx_d"], H, buf["xq"], buf["xs"], buf["xa"], buf["x"],
        buf["kr"], n, d["idx_d"])
    gmv(d["iqp"][0], d["iqp"][1], d["ni"] * d["idx_d"], H, buf["xq"], buf["xs"], buf["xa"],
        buf["x"], buf["qi"], n, d["ni"] * d["idx_d"])
    if DEBUG:
        cp.cuda.runtime.deviceSynchronize()
        for nm, bb in (("x", buf["x"]), ("qg", buf["qg"]), ("kk", buf["kk"]), ("vv", buf["vv"])):
            v = cp.asnumpy(bb[:n]).reshape(-1)
            print("    L%02d %s nan %d |v| %.4f max %.4f" % (
                l, nm, int(np.isnan(v).sum()), float(np.linalg.norm(v)), float(np.max(np.abs(v)))),
                flush=True)
    qsa_chunk(l, d, t0c, n)
    posd[...] = t0c
    K.attnKV_rot4(buf["kk"], buf["vv"], d["kn"], invf, posd, d["kc"], d["vc"],
                  nkv, hd, rdim, l, eps, n, CTX)
    K.attn_rows_rot4T(buf["qg"], buf["kk"], buf["vv"], d["qn"], d["kn"], invf, posd,
                      d["kc"], d["vc"], buf["rows"], buf["nr"], buf["o"], nh, nkv, hd,
                      rdim, l, n, RMAX, eps, scale)
    if DEBUG:
        cp.cuda.runtime.deviceSynchronize()
        v = cp.asnumpy(buf["o"][:n]).reshape(-1)
        print("    L%02d o nan %d |v| %.4f max %.4f" % (
            l, int(np.isnan(v).sum()), float(np.linalg.norm(v)), float(np.max(np.abs(v)))), flush=True)
    K.q8_into(buf["o"], n * nh * hd, buf["aq"], buf["as_"], buf["aa"])
    gmv(d["o"][0], d["o"][1], H, nh * hd, buf["aq"], buf["as_"], buf["aa"], buf["o"],
        buf["y"], n, H)


def gdn_chunk(l, d, t0c, n):
    K.q8_into(buf["x"], n * H, buf["xq"], buf["xs"], buf["xa"])
    gmv(d["qkv"][0], d["qkv"][1], C, H, buf["xq"], buf["xs"], buf["xa"], buf["x"],
        buf["qkv"], n, C)
    gmv(d["ag"][0], d["ag"][1], nv * dv, H, buf["xq"], buf["xs"], buf["xa"], buf["x"],
        buf["z"], n, nv * dv)
    gmv(d["be"][0], d["be"][1], nv, H, buf["xq"], buf["xs"], buf["xa"], buf["x"],
        buf["b"], n, nv)
    gmv(d["al"][0], d["al"][1], nv, H, buf["xq"], buf["xs"], buf["xa"], buf["x"],
        buf["a"], n, nv)
    K.gdnT(buf["qkv"], buf["z"], buf["b"], buf["a"], d["cw"], d["prev"], kw, d["ssma"],
           d["dtb"], d["sn"], d["S"], buf["o"], nk, nv, dk, dv, C, eps, n, 1)
    K.q8_into(buf["o"], n * nv * dv, buf["aq"], buf["as_"], buf["aa"])
    gmv(d["so"][0], d["so"][1], H, nv * dv, buf["aq"], buf["as_"], buf["aa"], buf["o"],
        buf["y"], n, H)


def mixer_chunk(l, t0c, n):
    d = layers[l]
    Hs = H_all[t0c:t0c + n]
    if l in ple_layers:
        ple_chunk(l, t0c, n)
    mk("rms1")
    K.rmsq8gT(Hs, d["an"], buf["hn"], H, hc, eps, buf["hnq"], buf["hns"], buf["hna"], n, 1)
    mk("down1")
    gmv(d["ad"][0], d["ad"][1], lr, hc * H, buf["hnq"], buf["hns"], buf["hna"], buf["hn"],
        buf["md"], n, lr)
    mk("silu1")
    K.silu_q8T(buf["md"], lr, 1.0 / hc, buf["mq"], buf["ms"], buf["ma"], n)
    mk("up1")
    gmv(d["au"][0], d["au"][1], hc * H, lr, buf["mq"], buf["ms"], buf["ma"], buf["md"],
        buf["G"], n, hc * H)
    mk("hcmix1")
    K.hc_mixT(buf["G"], buf["hn"], buf["x"], hc, H, n)
    mk("inj1")
    gmv(d["ai"][0], d["ai"][1], hc, hc * H, buf["hnq"], buf["hns"], buf["hna"], buf["hn"],
        buf["inj"], n, hc)
    K.hc_wrT(buf["inj"], buf["wr"], hc, 1.0 / hc, n)
    mk("wr1")
    if SAVE_ST and l == 0:
        STAGES["x1"][t0c:t0c+n] = cp.asnumpy(buf["x"][:n])
    if l in attn_layers:
        attn_chunk(l, d, t0c, n)
    else:
        gdn_chunk(l, d, t0c, n)
    if SAVE_ST and l == 0:
        STAGES["y1"][t0c:t0c+n] = cp.asnumpy(buf["y"][:n])
    if DEBUG and l in attn_layers:
        cp.cuda.runtime.deviceSynchronize()
        for nm, bb in (("y", buf["y"]), ("wr", buf["wr"])):
            v = cp.asnumpy(bb[:n]).reshape(-1)
            print("    L%02d %s nan %d |v| %.4f max %.4f" % (
                l, nm, int(np.isnan(v).sum()), float(np.linalg.norm(v)), float(np.max(np.abs(v)))),
                flush=True)
    mk("branch")
    K.hc_writeT(Hs, buf["y"], buf["wr"], hc, H, n)
    mk("hcwrite1")
    if SAVE_ST and l == 0:
        STAGES["h1"][t0c:t0c+n] = cp.asnumpy(Hs)
    if DEBUG and l in attn_layers:
        cp.cuda.runtime.deviceSynchronize()
        v = cp.asnumpy(Hs).reshape(-1)
        print("    L%02d H after write nan %d |v| %.4f" % (
            l, int(np.isnan(v).sum()), float(np.linalg.norm(v))), flush=True)
    K.rmsq8gT(Hs, d["fn"], buf["hn"], H, hc, eps, buf["hnq"], buf["hns"], buf["hna"], n, 1)
    mk("rms2")
    gmv(d["fd"][0], d["fd"][1], lr, hc * H, buf["hnq"], buf["hns"], buf["hna"], buf["hn"],
        buf["md"], n, lr)
    mk("down2")
    K.silu_q8T(buf["md"], lr, 1.0 / hc, buf["mq"], buf["ms"], buf["ma"], n)
    mk("silu2")
    gmv(d["fu"][0], d["fu"][1], hc * H, lr, buf["mq"], buf["ms"], buf["ma"], buf["md"],
        buf["G"], n, hc * H)
    mk("up2")
    K.hc_mixT(buf["G"], buf["hn"], buf["x"], hc, H, n)
    mk("hcmix2")
    gmv(d["fi"][0], d["fi"][1], hc, hc * H, buf["hnq"], buf["hns"], buf["hna"], buf["hn"],
        buf["inj"], n, hc)
    K.hc_wrT(buf["inj"], buf["wr"], hc, 1.0 / hc, n)
    if DEBUG and l in attn_layers:
        cp.cuda.runtime.deviceSynchronize()
        for nm, bb in (("hn", buf["hn"]), ("G", buf["G"]), ("x", buf["x"]), ("inj", buf["inj"])):
            v = cp.asnumpy(bb[:n]).reshape(-1)
            print("    L%02d mixer2 %s nan %d |v| %.4f max %.4f" % (
                l, nm, int(np.isnan(v).sum()), float(np.linalg.norm(v)), float(np.max(np.abs(v)))),
                flush=True)
    xq = HNQ[t0c * H:(t0c + n) * H]
    xs = HNS[t0c * H // 32:(t0c + n) * H // 32]
    xa = HNA[t0c * H // 32:(t0c + n) * H // 32]
    if SAVE_ST and l == 0:
        STAGES["x2"][t0c:t0c+n] = cp.asnumpy(buf["x"][:n])
    mk("inj2")
    K.q8_into(buf["x"], n * H, xq, xs, xa)
    mk("q8x")
    WR2[t0c:t0c + n] = buf["wr"][:n]
    gmv(d["sh_g"][0], d["sh_g"][1], 1, H, xq, xs, xa, buf["x"], SG_all[t0c:t0c + n], n, 1)
    mk("shg")
    gmv(d["router"][0], d["router"][1], n_exp, H, xq, xs, xa, buf["x"], buf["r"], n, n_exp)
    mk("router")
    K.topkT(buf["r"], n_exp, nused, IDX[t0c:t0c + n], WT[t0c:t0c + n], n)
    mk("topk")
    if SAVE_ST and l == 0:
        STAGES["idx"][t0c:t0c+n] = cp.asnumpy(IDX[t0c:t0c + n])
        STAGES["wt"][t0c:t0c+n] = cp.asnumpy(WT[t0c:t0c + n])


def moe_chunk(l, t0c, n):
    d = layers[l]
    bsel = l & 1
    xq = HNQ[t0c * H:(t0c + n) * H]
    xs = HNS[t0c * H // 32:(t0c + n) * H // 32]
    xa = HNA[t0c * H // 32:(t0c + n) * H // 32]
    np_ = n * nused
    mk("route")
    K.route(IDX[t0c:t0c + n], slot_id, WT[t0c:t0c + n], nused, n, buf["pslot"], buf["ptok"],
            buf["pwt"], n_exp, buf["sstart"], buf["slen"])
    mk("gateup")
    K.gate_upT(d["ty_g"], d["wg%d" % bsel], d["wu%d" % bsel], fd, H, xq, xs, xa, buf["pslot"], buf["ptok"],
               np_, buf["he"])
    mk("q8he")
    K.q8_into(buf["he"], np_ * fd, buf["hq"], buf["hs"], buf["ha"])
    mk("down")
    K.downT(d["ty_d"], d["wd%d" % bsel], H, fd, buf["hq"], buf["hs"], buf["ha"], buf["pslot"], np_,
            buf["parts"])
    mk("combine")
    K.combineT(buf["parts"], buf["pwt"], buf["ptok"], np_, H, n, buf["yexp"])
    if SAVE_ST and l == 0:
        STAGES["yexp"][t0c:t0c+n] = cp.asnumpy(buf["yexp"][:n])
    mk("sharedg")
    gmv(d["shg"][0], d["shg"][1], fd, H, xq, xs, xa, buf["x"], buf["shg"], n, fd)
    gmv(d["shu"][0], d["shu"][1], fd, H, xq, xs, xa, buf["x"], buf["shu"], n, fd)
    mk("sharedh")
    K.silu_mul(buf["shg"], buf["shu"], buf["shh"], n * fd)
    mk("q8sh")
    K.q8_into(buf["shh"], n * fd, buf["shq"], buf["shs"], buf["sha"])
    mk("shdown")
    gmv(d["shd"][0], d["shd"][1], H, fd, buf["shq"], buf["shs"], buf["sha"], buf["shh"],
        buf["ysh"], n, H)
    mk("shgate")
    K.addgatedT(buf["yexp"], buf["ysh"], SG_all[t0c:t0c + n], buf["y"], H, n)
    mk("addgated")
    if SAVE_ST and l == 0:
        STAGES["ysh"][t0c:t0c+n] = cp.asnumpy(buf["ysh"][:n])
        STAGES["ymoe"][t0c:t0c+n] = cp.asnumpy(buf["y"][:n])
    if DEBUG and l == 3:
        cp.cuda.runtime.deviceSynchronize()
        for nm, bb in (("yexp", buf["yexp"]), ("ysh", buf["ysh"]), ("y", buf["y"]), ("sg", buf["sg"])):
            v = cp.asnumpy(bb[:n]).reshape(-1)
            print("    L%02d moe %s nan %d inf %d |v| %.4e max %.4e" % (
                l, nm, int(np.isnan(v).sum()), int(np.isinf(v).sum()), float(np.linalg.norm(v)),
                float(np.max(np.abs(v)))), flush=True)
        print("    pslot", cp.asnumpy(buf["pslot"][:16]).tolist(), "idx", cp.asnumpy(IDX[t0c])[:8].tolist(),
              "wt", np.round(cp.asnumpy(WT[t0c])[:8], 4).tolist(), flush=True)
    mk("hcwrite2")
    K.hc_writeT(H_all[t0c:t0c + n], buf["y"], WR2[t0c:t0c + n], hc, H, n)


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
    gmv(out_w, out_ty, out_rows, H, buf["xq"], buf["xs"], buf["xa"], buf["x"],
        buf["logits"], k, out_rows)
    return cp.asnumpy(buf["logits"][:k])


# ---- streamed expert sets: two whole-256 buffers, uploaded one layer ahead ----
sets = [{"wg": cp.zeros(max_ebg * n_exp, np.uint8), "wu": cp.zeros(max_ebg * n_exp, np.uint8),
         "wd": cp.zeros(max_ebd * n_exp, np.uint8)} for _ in range(2)]
for b, s in enumerate(sets):
    for d in layers:
        d["wg%d" % b], d["wu%d" % b], d["wd%d" % b] = s["wg"], s["wu"], s["wd"]
paths = {id(mm): fh.name for fh, mm in W.files}
streamer = LayerStreamer(layers, max_ebg, max_ebd, n_exp, paths)
cp.cuda.runtime.deviceSynchronize()
print("two %d-expert sets resident (%.2f GB), free %.2f GB"
      % (2 * n_exp, 2 * (max_ebg + max_ebg + max_ebd) * n_exp / 1e9,
         cp.cuda.runtime.memGetInfo()[0] / 1e9), flush=True)

# ---- the prompt's embedding rows ----
t0 = time.perf_counter()
for b0 in range(0, N, TMAX):
    n = min(TMAX, N - b0)
    emb = W.rows("token_embd.weight", [int(x) for x in IDS[b0:b0 + n]]).float().numpy()
    H_all[b0:b0 + n] = cp.asarray(np.tile(emb, (1, hc)))
cp.cuda.runtime.deviceSynchronize()
print("embeddings: %d rows in %.1f s" % (N, time.perf_counter() - t0), flush=True)

TQ = {"mixer": 0.0, "moe": 0.0, "qsa": 0.0, "wait": 0.0}
NL = ONLY_L or L
TAPS = []
STAGES = {}
if SAVE_ST:
    STAGES.update({"x1": np.zeros((N, H), np.float32), "y1": np.zeros((N, H), np.float32),
                   "h1": np.zeros((N, hc * H), np.float32), "x2": np.zeros((N, H), np.float32),
                   "idx": np.zeros((N, nused), np.int32), "wt": np.zeros((N, nused), np.float32),
                   "yexp": np.zeros((N, H), np.float32), "ysh": np.zeros((N, H), np.float32),
                   "ymoe": np.zeros((N, H), np.float32)})
t_all = time.perf_counter()
streamer.start(0, 0)
for l in range(NL):
    if l + 1 < NL:
        streamer.start(l + 1, (l + 1) & 1)
    cp.cuda.Stream.null.synchronize()
    tm = time.perf_counter()
    for b0 in range(0, N, TMAX):
        PROF_ACT[0] = bool(PROF) and l == PROF_L and b0 == PROF_B0
        mixer_chunk(l, b0, min(TMAX, N - b0))
        PROF_ACT[0] = False
    cp.cuda.Stream.null.synchronize()
    TQ["mixer"] += time.perf_counter() - tm
    tw = time.perf_counter()
    streamer.done[l & 1].wait()
    TQ["wait"] += time.perf_counter() - tw
    if streamer.err is not None:
        raise streamer.err
    tm = time.perf_counter()
    for b0 in range(0, N, TMAX):
        PROF_ACT[0] = bool(PROF) and l == PROF_L and b0 == PROF_B0
        moe_chunk(l, b0, min(TMAX, N - b0))
        PROF_ACT[0] = False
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
prof_report()
dt_all = time.perf_counter() - t_all
print("layer-major: %d tokens in %.2f s = %.1f tok/s (mixer %.1f s [qsa %.1f], moe %.1f s,"
      " stream wait %.1f s)" % (N, dt_all, N / dt_all, TQ["mixer"], TQ["qsa"], TQ["moe"],
                                 TQ["wait"]), flush=True)

rows = sorted(set([int(x) for x in PROBE if 0 <= int(x) < N] + [N - 1]))
t0 = time.perf_counter()
lg = np.stack([head_rows([r])[0] for r in rows])
cp.cuda.runtime.deviceSynchronize()
print("head for rows %s in %.2f s" % (rows, time.perf_counter() - t0), flush=True)
for i, r in enumerate(rows):
    print("row %d: argmax %d top5 %s" % (r, int(np.argmax(lg[i])), np.argsort(-lg[i])[:5].tolist()),
          flush=True)
if SAVE_ST:
    np.savez(SAVE_ST, **STAGES)
    print("saved stages to %s" % SAVE_ST, flush=True)
if SAVE_TAP:
    np.savez(SAVE_TAP, **{"l%d" % i: TAPS[i] for i in range(len(TAPS))})
    print("saved %d layer taps to %s" % (len(TAPS), SAVE_TAP), flush=True)
if SAVE:
    np.savez(SAVE, rows=np.asarray(rows), logits=lg)
    print("saved %s" % SAVE, flush=True)
