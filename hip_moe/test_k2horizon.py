"""K2-Horizon (k2-horizon) token engine on the native HIP kernels.

The oracle is kindi/k2horizon_ref.py (the llama.cpp k2-horizon semantics): group RMSNorm,
Q/K without a norm, MoVA `V = sum w_k silu(W_k x)` (top-4 of 64, sigmoid, bias for selection,
normalized x2.5), the softplus output gate, 3 dense layers then 100-expert top-8 sigmoid MoE
(normalized x2.5) plus one shared expert.

This is the short-context correctness path (fp32 KV). The 64K path uses a rot4 plain-attention
kernel and is separate.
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
from kindi import qwen4exp_quant as Q
from kindi.qwen4exp_quant import decode
from kindi.gguf import GGUF

P = os.environ.get("KINDI_MOE_MODEL", r"E:\K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf")
CTX = int(os.environ.get("KINDI_CTX", "512"))
PROMPT = [int(x) for x in os.environ.get("KINDI_IDS", "4").split(",")]
K = Kernels()

g = GGUF(P)
kv = g.kv
a = kv["general.architecture"]
assert a == "k2-horizon"
gk = lambda k: kv["%s.%s" % (a, k)]     # noqa: E731
H, L = gk("embedding_length"), gk("block_count")
nh, nkv, hd = gk("attention.head_count"), gk("attention.head_count_kv"), gk("attention.key_length")
rdim, base = gk("rope.dimension_count"), float(gk("rope.freq_base"))
eps, groups = gk("attention.layer_norm_rms_epsilon"), gk("attention.group_norm_groups")
n_exp, n_used = gk("expert_count"), gk("expert_used_count")
n_dense, fd = gk("leading_dense_block_count"), gk("expert_feed_forward_length")
fd_dense = gk("feed_forward_length")
n_vexp, n_vused = gk("attention.value_expert_count"), gk("attention.value_expert_used_count")
w_norm, w_scale = gk("expert_weights_norm"), gk("expert_weights_scale")
invf = cp.asarray((1.0 / (base ** (np.arange(0, rdim, 2, dtype=np.float64) / rdim))).astype(np.float32))
posd = cp.zeros(1, cp.int32)
scale = 1.0 / hd ** 0.5
print("H=%d L=%d nh=%d nkv=%d hd=%d rdim=%d groups=%d nexp=%d nused=%d dense=%d fd=%d/%d vexp=%d/%d"
      % (H, L, nh, nkv, hd, rdim, groups, n_exp, n_used, n_dense, fd, fd_dense, n_vexp, n_vused),
      flush=True)

import mmap
fh = open(P, "rb")
mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
T = {}
for name, ne, ty, off in g.tensors:
    T[name] = (mm, g.data_start + off, ne, ty)


def tens(name):
    mm_, b, ne, ty = T[name]
    cols = int(ne[0])
    rows = int(ne[1]) if len(ne) > 1 else 1
    return cp.asarray(np.frombuffer(mm_, np.uint8, Q.nbytes(ty, cols) * rows, b)), ty, rows, cols


def vec(name):
    mm_, b, ne, ty = T[name]
    n = int(np.prod(ne))
    return cp.asarray(Q.decode(ty, mm_[b:b + Q.nbytes(ty, n)], n).astype(np.float32))


def expert(name, e):
    mm_, b, ne, ty = T[name]
    n = int(ne[0]) * int(ne[1])
    off = b + Q.nbytes(ty, e * n)
    nb = Q.nbytes(ty, (e + 1) * n) - Q.nbytes(ty, e * n)
    return cp.asarray(np.frombuffer(mm_, np.uint8, nb, off)), ty, int(ne[1]), int(ne[0])


layers = []
for l in range(L):
    p = "blk.%d." % l
    d = {"an": vec(p + "attn_norm.weight"), "q": tens(p + "attn_q.weight"),
         "k": tens(p + "attn_k.weight"), "gate": tens(p + "attn_gate.weight"),
         "o": tens(p + "attn_output.weight"), "fn": vec(p + "ffn_norm.weight")}
    if l < n_dense:
        d["v"] = tens(p + "attn_v.weight")
        d["fg"] = tens(p + "ffn_gate.weight"); d["fu"] = tens(p + "ffn_up.weight")
        d["fd"] = tens(p + "ffn_down.weight")
    else:
        d["vg"] = tens(p + "attn_v_gate.weight")
        d["vb"] = vec(p + "attn_v_gate.bias") if p + "attn_v_gate.bias" in T else None
        d["vx"] = p + "attn_v_exps.weight"
        d["router"] = tens(p + "ffn_gate_inp.weight")
        d["eg"] = p + "ffn_gate_exps.weight"; d["eu"] = p + "ffn_up_exps.weight"
        d["ed"] = p + "ffn_down_exps.weight"
        d["sg"] = tens(p + "ffn_gate_shexp.weight"); d["su"] = tens(p + "ffn_up_shexp.weight")
        d["sd"] = tens(p + "ffn_down_shexp.weight")
    d["kc"] = cp.zeros((CTX, nkv, hd), cp.float32); d["vc"] = cp.zeros((CTX, nkv, hd), cp.float32)
    layers.append(d)
out_w, out_ty, out_rows, out_cols = tens("output.weight")
out_norm = vec("output_norm.weight")
print("dense resident, free %.2f GB" % (cp.cuda.runtime.memGetInfo()[0] / 1e9), flush=True)

xq = cp.zeros(H, cp.int8); xs = cp.zeros(H // 32, cp.float32); xa = cp.zeros(H // 32, cp.int32)
qg = cp.zeros(nh * hd, cp.float32); kk = cp.zeros(nkv * hd, cp.float32); vv = cp.zeros(nkv * hd, cp.float32)
o = cp.zeros(nh * hd, cp.float32); gateb = cp.zeros(nh * hd, cp.float32)
y = cp.zeros(H, cp.float32); hbuf = cp.zeros(H, cp.float32)
fd_buf = cp.zeros(fd_dense, cp.float32); fq = cp.zeros(fd_dense, cp.int8)
fs = cp.zeros(fd_dense // 32, cp.float32); fa = cp.zeros(fd_dense // 32, cp.int32)
ed_buf = cp.zeros(fd, cp.float32); eq = cp.zeros(fd, cp.int8)
es = cp.zeros(fd // 32, cp.float32); ea = cp.zeros(fd // 32, cp.int32)
logits = cp.zeros(out_rows, cp.float32)
logits1 = cp.zeros(out_rows, cp.float32)


def gmv1(w, ty, rows, cols, xf, xq_, xs_, xa_, out):
    if ty == 8:
        K.gemmT8B(w, rows, cols, xq_, xs_, out, 1, rows)
    elif ty == 0:
        K.gemmT32B(w, rows, cols, xf, out, 1, rows)
    elif ty == 1:
        K.gemmF16B(w, rows, cols, xf, out, 1, rows)
    elif ty == 30:
        K.gemmBF16B(w, rows, cols, xf, out, 1, rows)
    else:
        K.gemmKB(ty, w, rows, cols, xq_, xs_, xa_, out, 1, rows)


def q8(x):
    K.q8_into(x, H, xq, xs, xa)


def rms_g(x, w, out):
    hg = H // groups
    for gi in range(groups):
        K.rms(x[gi * hg:(gi + 1) * hg], w[gi * hg:(gi + 1) * hg], out[gi * hg:(gi + 1) * hg], hg, eps)


def sigmoid_np(v):
    return 1.0 / (1.0 + np.exp(-v))


def silu_np(v):
    return v / (1.0 + np.exp(-v))


def moe(l, d, hq):
    rr = cp.zeros(n_exp, cp.float32)
    gmv1(d["router"][0], d["router"][1], n_exp, H, hbuf, xq, xs, xa, rr)
    p = sigmoid_np(cp.asnumpy(rr))
    top = np.argsort(-p)[:n_used]
    w = p[top]
    if w_norm:
        w = w / max(w.sum(), 6.103515625e-5)
    w = w * w_scale
    acc = np.zeros(H, np.float32)
    for j, e in enumerate(top):
        Wg, tyg, rg, cg = expert(d["eg"], int(e))
        Wu, tyu, ru, cu = expert(d["eu"], int(e))
        Wd, tyd, rd, cd = expert(d["ed"], int(e))
        g = cp.zeros(fd, cp.float32); u = cp.zeros(fd, cp.float32)
        K.mv4k(tyg, Wg, fd, H, xq, xs, xa, g)
        K.mv4k(tyu, Wu, fd, H, xq, xs, xa, u)
        hnp = silu_np(cp.asnumpy(g)) * cp.asnumpy(u)
        K.q8_into(cp.asarray(hnp), fd, eq, es, ea)
        dd = cp.zeros(H, cp.float32)
        K.mv4k(tyd, Wd, H, fd, eq, es, ea, dd)
        acc += w[j] * cp.asnumpy(dd)
    g = cp.zeros(fd, cp.float32); u = cp.zeros(fd, cp.float32)
    gmv1(d["sg"][0], d["sg"][1], fd, H, hbuf, xq, xs, xa, g)
    gmv1(d["su"][0], d["su"][1], fd, H, hbuf, xq, xs, xa, u)
    hnp = silu_np(cp.asnumpy(g)) * cp.asnumpy(u)
    K.q8_into(cp.asarray(hnp), fd, eq, es, ea)
    dd = cp.zeros(H, cp.float32)
    gmv1(d["sd"][0], d["sd"][1], H, fd, cp.asarray(hnp), eq, es, ea, dd)
    acc += cp.asnumpy(dd)
    return acc


def mova(d, hq):
    rr = cp.zeros(n_vexp, cp.float32)
    gmv1(d["vg"][0], d["vg"][1], n_vexp, H, hbuf, xq, xs, xa, rr)
    p = sigmoid_np(cp.asnumpy(rr)) + (cp.asnumpy(d["vb"]) if d["vb"] is not None else 0.0)
    top = np.argsort(-p)[:n_vused]
    w = sigmoid_np(cp.asnumpy(rr))[top]
    if w_norm:
        w = w / max(w.sum(), 6.103515625e-5)
    w = w * w_scale
    out = np.zeros(nkv * hd, np.float32)
    for j, e in enumerate(top):
        W, ty, rows, cols = expert(d["vx"], int(e))
        vv2 = cp.zeros(nkv * hd, cp.float32)
        K.mv4k(ty, W, nkv * hd, H, xq, xs, xa, vv2)
        out += w[j] * silu_np(cp.asnumpy(vv2))
    return out


def step(tok, pos):
    mm_, b, ne, ty = T["token_embd.weight"]
    off = b + Q.nbytes(ty, tok * ne[0])
    row = decode(ty, mm_[off:off + Q.nbytes(ty, ne[0])], ne[0]).astype(np.float32)
    x = cp.asarray(row)
    posd[...] = pos
    for l in range(L):
        d = layers[l]
        rms_g(x, d["an"], hbuf); q8(hbuf)
        gmv1(d["q"][0], d["q"][1], nh * hd, H, hbuf, xq, xs, xa, qg)
        gmv1(d["k"][0], d["k"][1], nkv * hd, H, hbuf, xq, xs, xa, kk)
        if l < n_dense:
            gmv1(d["v"][0], d["v"][1], nkv * hd, H, hbuf, xq, xs, xa, vv)
        else:
            vv[...] = cp.asarray(mova(d, hbuf))
        K.attn_plain(qg, kk, vv, invf, posd, d["kc"], d["vc"], o, nh, nkv, hd, rdim, scale)
        gmv1(d["gate"][0], d["gate"][1], nh * hd, H, hbuf, xq, xs, xa, gateb)
        K.softplus_mul(o, gateb, o, nh * hd)
        K.q8_into(o, nh * hd, oq, os_, oa_)
        gmv1(d["o"][0], d["o"][1], H, nh * hd, o, oq, os_, oa_, y)
        x = x + y
        rms_g(x, d["fn"], hbuf); q8(hbuf)
        if l < n_dense:
            gg = cp.zeros(fd_dense, cp.float32); uu = cp.zeros(fd_dense, cp.float32)
            gmv1(d["fg"][0], d["fg"][1], fd_dense, H, hbuf, xq, xs, xa, gg)
            gmv1(d["fu"][0], d["fu"][1], fd_dense, H, hbuf, xq, xs, xa, uu)
            hh = silu_np(cp.asnumpy(gg)) * cp.asnumpy(uu)
            K.q8_into(cp.asarray(hh), fd_dense, fq, fs, fa)
            dd = cp.zeros(H, cp.float32)
            gmv1(d["fd"][0], d["fd"][1], H, fd_dense, cp.asarray(hh), fq, fs, fa, dd)
            x = x + dd
        else:
            x = x + cp.asarray(moe(l, d, hbuf))
        cp.cuda.runtime.deviceSynchronize()
    rms_g(x, out_norm, hbuf); q8(hbuf)
    gmv1(out_w, out_ty, out_rows, H, hbuf, xq, xs, xa, logits)
    cp.cuda.runtime.deviceSynchronize()
    return cp.asnumpy(logits)


# q8 buffers for the 4096 attention output
oq = cp.zeros(nh * hd, cp.int8); os_ = cp.zeros(nh * hd // 32, cp.float32); oa_ = cp.zeros(nh * hd // 32, cp.int32)

if __name__ == "__main__":
    lg = None
    t0 = time.perf_counter()
    for pos, tk in enumerate(PROMPT):
        lg = step(tk, pos)
        print("pos %d tok %d -> argmax %d top5 %s" % (pos, tk, int(np.argmax(lg)),
                                                      np.argsort(-lg)[:5].tolist()), flush=True)
    if os.environ.get("KINDI_SAVE_LOGITS"):
        np.savez(os.environ["KINDI_SAVE_LOGITS"], logits=lg)
        print("saved %s" % os.environ["KINDI_SAVE_LOGITS"], flush=True)
    print("done in %.1f s" % (time.perf_counter() - t0), flush=True)
