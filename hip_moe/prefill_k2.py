"""K2-Horizon layer-major slab prefill: group RMSNorm, MoVA (batched 4/64 value experts),
softplus beta=ln2 output gate, 3 dense layers then 100-expert top-8 sigmoid MoE + shared.
rot4 KV + hd=128 plain attention (no QK norm). One launch per matrix per slab.

Run: KINDI_PREFILL_N=65536 KINDI_SLAB=2048 python hip_moe/prefill_k2.py
"""
import os
import sys
import time
import mmap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from kindi import qwen4exp_quant as Q
from kindi.qwen4exp_quant import decode as qdecode
from kindi.gguf import GGUF
from kindi.lightning_tokenizer import LightningTokenizer

P = os.environ.get("KINDI_MOE_MODEL", r"E:\K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf")
N = int(os.environ.get("KINDI_PREFILL_N", "64"))
S = int(os.environ.get("KINDI_SLAB", "2048"))
RT = int(os.environ.get("KINDI_MOE_RT", "2"))
RT = RT if RT in (0, 2, 4) else 0
TSTEP = 16 if RT in (2, 4) else 32
CTX = int(os.environ.get("KINDI_CTX", "65536"))
PROBE = [int(x) for x in os.environ.get("KINDI_PROBE", "").split(",") if x.strip()]
SAVE = os.environ.get("KINDI_SAVE_LOGITS", "")

K = Kernels()
g = GGUF(P); kv = g.kv; arch = kv["general.architecture"]
assert arch == "k2-horizon"
gk = lambda k: kv["%s.%s" % (arch, k)]     # noqa: E731
H, L = gk("embedding_length"), gk("block_count")
nh, nkv, hd = gk("attention.head_count"), gk("attention.head_count_kv"), gk("attention.key_length")
rdim, rbase = gk("rope.dimension_count"), float(gk("rope.freq_base"))
eps, groups = gk("attention.layer_norm_rms_epsilon"), gk("attention.group_norm_groups")
n_exp, n_used = gk("expert_count"), gk("expert_used_count")
n_dense, fd = gk("leading_dense_block_count"), gk("expert_feed_forward_length")
fd_dense = gk("feed_forward_length")
n_vexp, n_vused = gk("attention.value_expert_count"), gk("attention.value_expert_used_count")
w_norm, w_scale = gk("expert_weights_norm"), gk("expert_weights_scale")
Hg = H // groups
invf = cp.asarray((1.0 / (rbase ** (np.arange(0, rdim, 2, dtype=np.float64) / rdim))).astype(np.float32))
invf_np = (1.0 / (rbase ** (np.arange(0, rdim, 2, dtype=np.float64) / rdim))).astype(np.float32)
posd = cp.zeros(1, cp.int32)
scale = 1.0 / hd ** 0.5
print("H=%d L=%d nh=%d nkv=%d hd=%d groups=%d nexp=%d nused=%d dense=%d fd=%d/%d vexp=%d/%d N=%d S=%d"
      % (H, L, nh, nkv, hd, groups, n_exp, n_used, n_dense, fd, fd_dense, n_vexp, n_vused, N, S),
      flush=True)

fh = open(P, "rb"); mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
T = {}
for name, ne, ty, off in g.tensors:
    T[name] = (mm, g.data_start + off, ne, ty)
_t_load = time.perf_counter()


def tens(name):
    mm_, b, ne, ty = T[name]
    cols = int(ne[0]); rows = int(ne[1]) if len(ne) > 1 else 1
    return cp.asarray(np.frombuffer(mm_, np.uint8, Q.nbytes(ty, cols) * rows, b)), ty, rows, cols


def vec(name):
    mm_, b, ne, ty = T[name]
    n = int(np.prod(ne))
    return cp.asarray(Q.decode(ty, mm_[b:b + Q.nbytes(ty, n)], n).astype(np.float32))


def exps(name, n):
    mm_, b, ne, ty = T[name]
    eb = Q.nbytes(ty, int(ne[0])) * int(ne[1])
    return (mm_, b, ne, ty, eb, n)


def load_exps(x):
    mm_, b, ne, ty, eb, n = x
    return cp.asarray(np.frombuffer(mm_, np.uint8, eb * n, b))


layers = []
for l in range(L):
    p = "blk.%d." % l
    d = {"an": vec(p + "attn_norm.weight"), "q": tens(p + "attn_q.weight"),
         "k": tens(p + "attn_k.weight"), "gate": tens(p + "attn_gate.weight"),
         "o": tens(p + "attn_output.weight"), "fn": vec(p + "ffn_norm.weight")}
    if l < n_dense:
        d["v"] = tens(p + "attn_v.weight")
        d["fg"] = tens(p + "ffn_gate.weight"); d["fu"] = tens(p + "ffn_up.weight")
        d["fdn"] = tens(p + "ffn_down.weight")
    else:
        d["vg"] = tens(p + "attn_v_gate.weight")
        d["vb"] = vec(p + "attn_v_gate.bias") if p + "attn_v_gate.bias" in T else None
        d["vx"] = exps(p + "attn_v_exps.weight", n_vexp)
        d["router"] = tens(p + "ffn_gate_inp.weight")
        d["eg"] = exps(p + "ffn_gate_exps.weight", n_exp)
        d["eu"] = exps(p + "ffn_up_exps.weight", n_exp)
        d["ed"] = exps(p + "ffn_down_exps.weight", n_exp)
        d["sg"] = tens(p + "ffn_gate_shexp.weight"); d["su"] = tens(p + "ffn_up_shexp.weight")
        d["sd"] = tens(p + "ffn_down_shexp.weight")
    rb = (hd // 32) * 14
    d["kc"] = cp.zeros((CTX, nkv, rb), cp.uint8); d["vc"] = cp.zeros((CTX, nkv, rb), cp.uint8)
    layers.append(d)
out_w, out_ty, out_rows, out_cols = tens("output.weight")
out_norm = vec("output_norm.weight")
cp.cuda.runtime.deviceSynchronize()
print("dense resident in %.1f s, free %.2f GB" % (time.perf_counter() - _t_load, cp.cuda.runtime.memGetInfo()[0] / 1e9),
      flush=True)

ids_chk = os.environ.get("KINDI_PREFILL_IDS", "")
if ids_chk:
    IDS = np.asarray([int(x) for x in ids_chk.split(",") if x.strip()], np.int64)
else:
    tokz = LightningTokenizer(GGUF(P).kv, user_defined=True)
    text = open(os.path.join(ROOT, "docs", "A3B.md"), encoding="utf-8").read()
    base = tokz.encode(text, special=True)
    if len(base) < N:
        base = (base * (N // len(base) + 1))[:N]
    IDS = np.asarray(base[:N], np.int64)
N = len(IDS)
assert N <= CTX

X = cp.zeros((N, H), cp.float32)
HNQ = cp.zeros(N * H, cp.int8)
HNS = cp.zeros(N * H // 32, cp.float32)
HNA = cp.zeros(N * H // 32, cp.int32)
IDX = cp.zeros((N, n_used), cp.int32)
WT = cp.zeros((N, n_used), cp.float32)
_emb = {}
t0 = time.perf_counter()
for i, tk in enumerate(IDS):
    v = _emb.get(int(tk))
    if v is None:
        mm_, b, ne, ty = T["token_embd.weight"]
        off = b + Q.nbytes(ty, int(tk) * ne[0])
        v = qdecode(ty, mm_[off:off + Q.nbytes(ty, ne[0])], ne[0]).astype(np.float32)
        _emb[int(tk)] = v
    X[i] = cp.asarray(v)
print("embeddings in %.1f s, free %.2f GB" % (time.perf_counter() - t0, cp.cuda.runtime.memGetInfo()[0] / 1e9),
      flush=True)

# slab buffers
buf = dict(
    h=cp.zeros((S, H), cp.float32), xq=cp.zeros(S * H, cp.int8),
    xs=cp.zeros(S * H // 32, cp.float32), xa=cp.zeros(S * H // 32, cp.int32),
    qg=cp.zeros((S, nh * hd), cp.float32), kk=cp.zeros((S, nkv * hd), cp.float32),
    vv=cp.zeros((S, nkv * hd), cp.float32), o=cp.zeros((S, nh * hd), cp.float32),
    oq=cp.zeros(S * nh * hd, cp.int8), os=cp.zeros(S * nh * hd // 32, cp.float32),
    oa=cp.zeros(S * nh * hd // 32, cp.int32), y=cp.zeros((S, H), cp.float32),
    gateb=cp.zeros((S, nh * hd), cp.float32),
    vgate=cp.zeros((S, n_vexp), cp.float32), vvals=cp.zeros(S * n_vused * nkv * hd, cp.float32),
    vpslot=cp.zeros(S * n_vused, cp.int32), vptok=cp.zeros(S * n_vused, cp.int32),
    vpwt=cp.zeros(S * n_vused, cp.float32), vtlist=cp.zeros(S * n_vused, cp.int32),
    vss=cp.zeros(n_vexp + 1, cp.int32), vsl=cp.zeros(n_vexp, cp.int32),
    ve=cp.zeros(S * n_vused + n_vexp, cp.int32), vt0=cp.zeros(S * n_vused + n_vexp, cp.int32),
    vnt=cp.zeros(1, cp.int32),
    r=cp.zeros((S, n_exp), cp.float32),
    pslot=cp.zeros(S * n_used, cp.int32), ptok=cp.zeros(S * n_used, cp.int32),
    pwt=cp.zeros(S * n_used, cp.float32), tlist=cp.zeros(S * n_used, cp.int32),
    ss=cp.zeros(n_exp + 1, cp.int32), sl=cp.zeros(n_exp, cp.int32),
    te=cp.zeros(S * n_used + n_exp, cp.int32), tt0=cp.zeros(S * n_used + n_exp, cp.int32),
    nt=cp.zeros(1, cp.int32),
    he=cp.zeros(S * n_used * fd, cp.float32), heu=cp.zeros(S * n_used * fd, cp.float32),
    hq=cp.zeros(S * n_used * fd, cp.int8), hs=cp.zeros(S * n_used * fd // 32, cp.float32),
    ha=cp.zeros(S * n_used * fd // 32, cp.int32), parts=cp.zeros(S * n_used * H, cp.float32),
    zexp=cp.zeros((S, H), cp.float32),
    shg=cp.zeros((S, fd), cp.float32), shu=cp.zeros((S, fd), cp.float32),
    shh=cp.zeros((S, fd), cp.float32), shq=cp.zeros(S * fd, cp.int8),
    shs=cp.zeros(S * fd // 32, cp.float32), sha=cp.zeros(S * fd // 32, cp.int32),
    ysh=cp.zeros((S, H), cp.float32), logits=cp.zeros((8, out_rows), cp.float32),
)
slot_v = cp.arange(n_vexp, dtype=cp.int32)
slot_e = cp.arange(n_exp, dtype=cp.int32)


def gmv(wt, ty, rows, cols, xq, xs, xa, xf, y, n, ldy):
    if ty == 8:
        K.gemmT8B(wt, rows, cols, xq, xs, y, n, ldy); return
    if ty == 0:
        K.gemmT32B(wt, rows, cols, xf, y, n, ldy); return
    if ty == 1:
        K.gemmF16B(wt, rows, cols, xf, y, n, ldy); return
    if ty == 30:
        K.gemmBF16B(wt, rows, cols, xf, y, n, ldy); return
    K.gemmKB(ty, wt, rows, cols, xq, xs, xa, y, n, ldy)


def rms_g(x, w, y, xq, xs, xa, n):
    K.rmsq8gT(x, w, y, Hg, groups, eps, xq, xs, xa, n, 1)


def router_host(p, k, abias=None):
    p = p.astype(np.float64)
    probs = 1.0 / (1.0 + np.exp(-p))
    sel = probs + (abias if abias is not None else 0.0)
    top = np.argsort(-sel, axis=1)[:, :k]
    w = np.take_along_axis(probs, top, axis=1)
    if w_norm:
        w = w / np.clip(w.sum(1, keepdims=True), 6.103515625e-5, None)
    return top.astype(np.int32), (w * w_scale).astype(np.float32)


def mixer(l, t0c, n):
    d = layers[l]
    xs_ = X[t0c:t0c + n]
    rms_g(xs_, d["an"], buf["h"][:n], buf["xq"], buf["xs"], buf["xa"], n)
    gmv(d["q"][0], d["q"][1], nh * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["h"],
        buf["qg"], n, nh * hd)
    gmv(d["k"][0], d["k"][1], nkv * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["h"],
        buf["kk"], n, nkv * hd)
    if l < n_dense:
        gmv(d["v"][0], d["v"][1], nkv * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["h"],
            buf["vv"], n, nkv * hd)
    else:
        gmv(d["vg"][0], d["vg"][1], n_vexp, H, buf["xq"], buf["xs"], buf["xa"], buf["h"],
            buf["vgate"], n, n_vexp)
        p = cp.asnumpy(buf["vgate"][:n])
        top, wv = router_host(p, n_vused, cp.asnumpy(d["vb"]) if d["vb"] is not None else None)
        IDXV = cp.asarray(top); WTV = cp.asarray(wv)
        K.route_list(IDXV, slot_v, WTV, n_vused, n, buf["vpslot"], buf["vptok"], buf["vpwt"],
                     n_vexp, buf["vss"], buf["vsl"], buf["vtlist"])
        tmax = n * n_vused // TSTEP + n_vexp
        K.build_tiles(buf["vss"], buf["vsl"], n_vexp, TSTEP, tmax, buf["ve"], buf["vt0"], buf["vnt"])
        K.gemm_k32(d["vx"][3], CUR_VX, nkv * hd, H, buf["xq"], buf["xs"], buf["xa"],
                   buf["vptok"], buf["vss"], buf["vsl"], buf["ve"], buf["vt0"], tmax, 0,
                   buf["vvals"], nkv * hd, ntiles_dev=buf["vnt"], rt=RT)
        K.combineT_list_silu(buf["vvals"], buf["vpwt"], buf["vtlist"], n_vused, nkv * hd, n,
                             buf["vv"])
    posd[...] = t0c
    K.attnKV_rot4_plain(buf["kk"], buf["vv"], invf, posd, d["kc"], d["vc"], nkv, hd, rdim,
                        l, n, CTX)
    K.attn_rows_rot4_plain(buf["qg"], buf["kk"], buf["vv"], invf, posd, d["kc"], d["vc"],
                           buf["o"], nh, nkv, hd, rdim, l, n, scale)
    gmv(d["gate"][0], d["gate"][1], nh * hd, H, buf["xq"], buf["xs"], buf["xa"], buf["h"],
        buf["gateb"], n, nh * hd)
    K.softplus_mul(buf["o"], buf["gateb"], buf["o"], n * nh * hd)
    K.q8_into(buf["o"], n * nh * hd, buf["oq"], buf["os"], buf["oa"])
    gmv(d["o"][0], d["o"][1], H, nh * hd, buf["oq"], buf["os"], buf["oa"], buf["o"],
        buf["y"], n, H)
    K.addscale(xs_, buf["y"], xs_, n * H, 1.0)
    # FFN norm + q8 + router into the global HN buffers
    hq = HNQ[t0c * H:(t0c + n) * H]; hss = HNS[t0c * H // 32:(t0c + n) * H // 32]
    haa = HNA[t0c * H // 32:(t0c + n) * H // 32]
    rms_g(xs_, d["fn"], buf["h"][:n], hq, hss, haa, n)
    if l >= n_dense:
        gmv(d["router"][0], d["router"][1], n_exp, H, hq, hss, haa, buf["h"][:n],
            buf["r"], n, n_exp)
        top, w = router_host(cp.asnumpy(buf["r"][:n]), n_used)
        IDX[t0c:t0c + n] = cp.asarray(top)
        WT[t0c:t0c + n] = cp.asarray(w)


def ffn(l, t0c, n):
    d = layers[l]
    hq = HNQ[t0c * H:(t0c + n) * H]; hss = HNS[t0c * H // 32:(t0c + n) * H // 32]
    haa = HNA[t0c * H // 32:(t0c + n) * H // 32]
    if l < n_dense:
        g = cp.zeros((n, fd_dense), cp.float32); u = cp.zeros((n, fd_dense), cp.float32)
        gmv(d["fg"][0], d["fg"][1], fd_dense, H, hq, hss, haa, buf["h"][:n], g, n, fd_dense)
        gmv(d["fu"][0], d["fu"][1], fd_dense, H, hq, hss, haa, buf["h"][:n], u, n, fd_dense)
        K.silu_mul(g, u, g, n * fd_dense)
        K.q8_into(g, n * fd_dense, buf["shq"], buf["shs"], buf["sha"])
        gmv(d["fdn"][0], d["fdn"][1], H, fd_dense, buf["shq"], buf["shs"], buf["sha"], g,
            buf["ysh"], n, H)
        K.addscale(X[t0c:t0c + n], buf["ysh"], X[t0c:t0c + n], n * H, 1.0)
        return
    np_ = n * n_used
    K.route_list(IDX[t0c:t0c + n], slot_e, WT[t0c:t0c + n], n_used, n, buf["pslot"],
                 buf["ptok"], buf["pwt"], n_exp, buf["ss"], buf["sl"], buf["tlist"])
    tmax = np_ // TSTEP + n_exp
    K.build_tiles(buf["ss"], buf["sl"], n_exp, TSTEP, tmax, buf["te"], buf["tt0"], buf["nt"])
    K.gemm_k32(d["eg"][3], CUR_EG, fd, H, hq, hss, haa, buf["ptok"], buf["ss"], buf["sl"],
               buf["te"], buf["tt0"], tmax, 0, buf["he"], fd, ntiles_dev=buf["nt"], rt=RT)
    K.gemm_k32(d["eu"][3], CUR_EU, fd, H, hq, hss, haa, buf["ptok"], buf["ss"], buf["sl"],
               buf["te"], buf["tt0"], tmax, 0, buf["heu"], fd, ntiles_dev=buf["nt"], rt=RT)
    K.silu_mul(buf["he"], buf["heu"], buf["he"], np_ * fd)
    K.q8_into(buf["he"], np_ * fd, buf["hq"], buf["hs"], buf["ha"])
    K.gemm_k32(d["ed"][3], CUR_ED, H, fd, buf["hq"], buf["hs"], buf["ha"], buf["ptok"],
               buf["ss"], buf["sl"], buf["te"], buf["tt0"], tmax, 1, buf["parts"], H,
               ntiles_dev=buf["nt"], rt=RT)
    K.combineT_list(buf["parts"], buf["pwt"], buf["tlist"], buf["pslot"], n_used, H, n,
                    buf["zexp"])
    gmv(d["sg"][0], d["sg"][1], fd, H, hq, hss, haa, buf["h"][:n], buf["shg"], n, fd)
    gmv(d["su"][0], d["su"][1], fd, H, hq, hss, haa, buf["h"][:n], buf["shu"], n, fd)
    K.silu_mul(buf["shg"], buf["shu"], buf["shh"], n * fd)
    K.q8_into(buf["shh"], n * fd, buf["shq"], buf["shs"], buf["sha"])
    gmv(d["sd"][0], d["sd"][1], H, fd, buf["shq"], buf["shs"], buf["sha"], buf["shh"],
        buf["ysh"], n, H)
    K.addscale(buf["zexp"], buf["ysh"], buf["zexp"], n * H, 1.0)
    K.addscale(X[t0c:t0c + n], buf["zexp"], X[t0c:t0c + n], n * H, 1.0)


TQ = {"mixer": 0.0, "ffn": 0.0}
CUR_VX = CUR_EG = CUR_EU = CUR_ED = None
t_all = time.perf_counter()
for l in range(L):
    d = layers[l]
    if l >= n_dense:
        CUR_VX = load_exps(d["vx"])
        CUR_EG = load_exps(d["eg"]); CUR_EU = load_exps(d["eu"]); CUR_ED = load_exps(d["ed"])
    cp.cuda.Stream.null.synchronize()
    tm = time.perf_counter()
    for b0 in range(0, N, S):
        mixer(l, b0, min(S, N - b0))
    cp.cuda.Stream.null.synchronize()
    TQ["mixer"] += time.perf_counter() - tm
    tm = time.perf_counter()
    for b0 in range(0, N, S):
        ffn(l, b0, min(S, N - b0))
    cp.cuda.Stream.null.synchronize()
    TQ["ffn"] += time.perf_counter() - tm
    print("L%02d %s mixer %.3f s, ffn %.3f s | h[%d] |%.4f|" % (
        l, "dense" if l < n_dense else "moe  ", TQ["mixer"], TQ["ffn"], N - 1,
        float(cp.linalg.norm(X[N - 1]))), flush=True)
dt = time.perf_counter() - t_all
print("k2 slab: %d tokens in %.2f s = %.1f tok/s (mixer %.1f s, ffn %.1f s, %.2f GB staged)" % (
    N, dt, N / dt, TQ["mixer"], TQ["ffn"], 0.0), flush=True)

rows = sorted(set([int(x) for x in PROBE if 0 <= int(x) < N] + [N - 1]))
t0 = time.perf_counter()
lg = []
for r in rows:
    rms_g(X[r:r + 1], out_norm, buf["h"][:1], buf["xq"], buf["xs"], buf["xa"], 1)
    gmv(out_w, out_ty, out_rows, H, buf["xq"], buf["xs"], buf["xa"], buf["h"][:1],
        buf["logits"], 1, out_rows)
    cp.cuda.runtime.deviceSynchronize()
    lg.append(cp.asnumpy(buf["logits"][0]))
lg = np.stack(lg)
for i, r in enumerate(rows):
    print("row %d argmax %d top5 %s" % (r, int(np.argmax(lg[i])), np.argsort(-lg[i])[:5].tolist()),
          flush=True)
if SAVE:
    np.savez(SAVE, rows=np.asarray(rows), logits=lg)
