"""qwen3moe on the card, one layer at a time, against the CPU reference (kindi/qwen3moe_ref.py).

Layer 0 of Qwen3-Coder-53B-A3B: RMS norm -> GQA attention with per-head Q/K norms and rotary (no gate)
-> residual -> RMS norm -> F32 router -> top-10 -> Q4_K/Q6_K experts -> residual. The card side uses the
same kernels the A3B engine uses, plus k_moe_attn_ng for the ungated attention.

Run: python hip_moe/test_coder53_layer.py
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
from kindi.qwen3moe_ref import Model, rms as ref_rms
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL",
                   r"E:\Qwen3-Coder-53B-A3B-Instruct-TOTAL-RECALL-v2-MASTER-CODER-L.i1-Q4_K_M.gguf")
K = Kernels()
m = Model(P)
H, nh, nkv, hd = m.H, m.nh, m.nkv, m.hd
nused, eps, fd = m.n_used, m.eps, m.fd
scale = 1.0 / hd ** 0.5
invf = cp.asarray(m.inv_freq.float().numpy())
posd = cp.zeros(1, cp.int32)
T = 5
print("H=%d nh=%d nkv=%d hd=%d nexp=%d nused=%d fd=%d L=%d" % (H, nh, nkv, hd, m.n_exp, nused, fd, m.L))


def tens(name, nsl=None):
    mm, base, ne, ty = m.w.t[name]
    cols, rows = int(ne[0]), int(ne[1]) if len(ne) > 1 else 1
    n = nsl if nsl else 1
    return cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(ty, cols) * rows * n, base)), ty, rows, cols


def vec(name):
    return cp.asarray(m.w.get(name).float().numpy().reshape(-1))


pre = "blk.0."
q_w, ty_q, _, _ = tens(pre + "attn_q.weight")
k_w, ty_k, _, _ = tens(pre + "attn_k.weight")
v_w, ty_v, _, _ = tens(pre + "attn_v.weight")
o_w, ty_o, _, _ = tens(pre + "attn_output.weight")
qn, kn = vec(pre + "attn_q_norm.weight"), vec(pre + "attn_k_norm.weight")
an, fn = vec(pre + "attn_norm.weight"), vec(pre + "ffn_norm.weight")
router, ty_r, _, _ = tens(pre + "ffn_gate_inp.weight")
wg, ty_g, Fd, Kc = tens(pre + "ffn_gate_exps.weight", m.n_exp)
wu, _, _, _ = tens(pre + "ffn_up_exps.weight", m.n_exp)
wd, ty_d, Kd, Fdd = tens(pre + "ffn_down_exps.weight", m.n_exp)
print("types: q %d k %d v %d o %d router %d gate %d down %d" % (ty_q, ty_k, ty_v, ty_o, ty_r, ty_g, ty_d))

xq = cp.zeros(T * H, cp.int8); xs = cp.zeros(T * H // 32, cp.float32); xa = cp.zeros(T * H // 32, cp.int32)
qg = cp.zeros(T * nh * hd, cp.float32); kk = cp.zeros(T * nkv * hd, cp.float32); vv = cp.zeros(T * nkv * hd, cp.float32)
o = cp.zeros(nh * hd, cp.float32)
oq = cp.zeros(nh * hd, cp.int8); os_ = cp.zeros(nh * hd // 32, cp.float32); oa = cp.zeros(nh * hd // 32, cp.int32)
y = cp.zeros((T, H), cp.float32)
r = cp.zeros((T, m.n_exp), cp.float32)
idx = cp.zeros(T * nused, cp.int32); wt = cp.zeros(T * nused, cp.float32)
pslot = cp.zeros(T * nused, cp.int32); ptok = cp.zeros(T * nused, cp.int32); pwt = cp.zeros(T * nused, cp.float32)
sstart = cp.zeros(m.n_exp + 1, cp.int32); slen = cp.zeros(m.n_exp, cp.int32)
he = cp.zeros(T * nused * fd, cp.float32); hq = cp.zeros(T * nused * fd, cp.int8)
hs = cp.zeros(T * nused * fd // 32, cp.float32); ha = cp.zeros(T * nused * fd // 32, cp.int32)
parts = cp.zeros(T * nused * H, cp.float32); yexp = cp.zeros((T, H), cp.float32)
kc = cp.zeros((4096, nkv, hd), cp.float32); vc = cp.zeros((4096, nkv, hd), cp.float32)
h = cp.zeros((T, H), cp.float32); xn = cp.zeros((T, H), cp.float32); h1 = cp.zeros((T, H), cp.float32)
slot_all = cp.asarray(np.arange(m.n_exp, dtype=np.int32))     # every expert of layer 0 resident

ids = [750, 75698, 1445, 982, 257]
emb = m.w.rows("token_embd.weight", ids).float().numpy()
h[...] = cp.asarray(emb)


def gmv(w, ty, rows, cols, xq_, xs_, xa_, xf, out, n, ldy):
    nb = cols // 32
    xq_, xs_, xa_, xf = xq_.reshape(-1), xs_.reshape(-1), xa_.reshape(-1), xf.reshape(-1)
    if ty == 8:
        for b0 in range(0, n, 32):
            K.gemmT8(w, rows, cols, xq_[b0 * cols:], xs_[b0 * nb:], out[b0:], min(32, n - b0), ldy)
        return
    if ty == 0:
        K.f32mvT(w, rows, cols, xf, out, n, ldy)
        return
    for t in range(n):
        yr = out[t] if getattr(out, 'ndim', 2) == 2 else out[t * ldy:t * ldy + rows]
        K.mv4k(ty, w, rows, cols, cp.ascontiguousarray(xq_[t * cols:(t + 1) * cols]),
               cp.ascontiguousarray(xs_[t * nb:(t + 1) * nb]),
               cp.ascontiguousarray(xa_[t * nb:(t + 1) * nb]), yr)


# ---- GPU layer 0
t0 = time.perf_counter()
K.rmsT(h, an, xn, H, T, eps)
xn_a = cp.asnumpy(xn).copy()                 # the attention norm, before xn is reused for the MoE norm
K.q8_into(xn, T * H, xq, xs, xa)
gmv(q_w, ty_q, nh * hd, H, xq, xs, xa, xn, qg, T, nh * hd)
gmv(k_w, ty_k, nkv * hd, H, xq, xs, xa, xn, kk, T, nkv * hd)
gmv(v_w, ty_v, nkv * hd, H, xq, xs, xa, xn, vv, T, nkv * hd)
RD = int(os.environ.get("KINDI_QWEN3MOE_ROPE_DIM", "0")) or hd
for t in range(T):
    posd[...] = t
    K.attn_ng(cp.ascontiguousarray(qg[t * nh * hd:(t + 1) * nh * hd]),
              cp.ascontiguousarray(kk[t * nkv * hd:(t + 1) * nkv * hd]),
              cp.ascontiguousarray(vv[t * nkv * hd:(t + 1) * nkv * hd]),
              qn, kn, invf, posd, kc, vc, o, nh, nkv, hd, RD, eps, scale)
    K.q8_into(o, nh * hd, oq, os_, oa)
    gmv(o_w, ty_o, H, nh * hd, oq, os_, oa, o, y[t], 1, H)
K.addscale(h, y, h1, T * H, 1.0)
K.rmsT(h1, fn, xn, H, T, eps)
K.q8_into(xn, T * H, xq, xs, xa)
gmv(router, ty_r, m.n_exp, H, xq, xs, xa, xn, r, T, m.n_exp)
K.topkT(r, m.n_exp, nused, idx, wt, T)
K.route(idx, slot_all, wt, nused, T, pslot, ptok, pwt, m.n_exp, sstart, slen)
K.gate_upT(ty_g, wg, wu, fd, H, xq, xs, xa, pslot, ptok, T * nused, he)
K.q8_into(he, T * nused * fd, hq, hs, ha)
K.downT(ty_d, wd, H, fd, hq, hs, ha, pslot, T * nused, parts)
K.combineT(parts, pwt, ptok, T * nused, H, T, yexp)
K.addscale(h1, yexp, h, T * H, 1.0)
torch.cuda.synchronize()
gpu = cp.asnumpy(h)
print("gpu layer 0 in %.3f s; h norm %.4f" % (time.perf_counter() - t0, float(np.linalg.norm(gpu))), flush=True)

# ---- attention core: k, v, and the pre-projection output for the last token
with torch.no_grad():
    xr = ref_rms(torch.from_numpy(emb), m.w.get(pre + "attn_norm.weight"), eps)
    kr = xr @ m.w.get(pre + "attn_k.weight").T
    vr = xr @ m.w.get(pre + "attn_v.weight").T
    qr = (xr @ m.w.get(pre + "attn_q.weight").T).view(T, nh, hd)
    qn2 = ref_rms(qr, m.w.get(pre + "attn_q_norm.weight"), eps)
    kn2 = ref_rms(kr.view(T, nkv, hd), m.w.get(pre + "attn_k_norm.weight"), eps)
    pos = torch.arange(T)
    qr2, kr2 = m.rope(qn2, pos), m.rope(kn2, pos)
    rep = nh // nkv
    k2 = kr2.repeat_interleave(rep, 1)
    v2 = vr.view(T, nkv, hd).repeat_interleave(rep, 1)
    mask = torch.arange(T)[None, :] <= pos[:, None]
    satt = torch.einsum("thd,shd->hts", qr2, k2) / hd ** 0.5
    satt = satt.masked_fill(~mask[None], float("-inf"))
    oref = torch.einsum("hts,shd->thd", torch.softmax(satt, -1), v2)
print("k rel %.3e  v rel %.3e  o(last) rel %.3e  (|gpu o| %.4f |ref| %.4f)" % (
    float(np.linalg.norm(cp.asnumpy(kk).reshape(T, nkv * hd) - kr.numpy()) / (np.linalg.norm(kr.numpy()) + 1e-9)),
    float(np.linalg.norm(cp.asnumpy(vv).reshape(T, nkv * hd) - vr.numpy()) / (np.linalg.norm(vr.numpy()) + 1e-9)),
    float(np.linalg.norm(cp.asnumpy(o) - oref[T - 1].reshape(-1).numpy()) / (np.linalg.norm(oref[T - 1].numpy()) + 1e-9)),
    float(np.linalg.norm(cp.asnumpy(o))), float(np.linalg.norm(oref[T - 1].numpy()))), flush=True)

# ---- stage-by-stage against the reference
with torch.no_grad():
    xr = ref_rms(torch.from_numpy(emb), m.w.get(pre + "attn_norm.weight"), eps)
    qref = (xr @ m.w.get(pre + "attn_q.weight").T)
    print("norm rel %.3e" % (float(np.linalg.norm(xn_a - xr.numpy()) / (np.linalg.norm(xr.numpy()) + 1e-9))))
    qg2 = cp.asnumpy(qg).reshape(T, nh * hd)
    print("q    rel %.3e" % (float(np.linalg.norm(qg2 - qref.numpy()) / (np.linalg.norm(qref.numpy()) + 1e-9))))

# ---- CPU reference layer 0 (the same algebra, fp32)
with torch.no_grad():
    hr = torch.from_numpy(emb)
    xr = ref_rms(hr, m.w.get(pre + "attn_norm.weight"), eps)
    ar = m.attn(0, xr, None)
    hr = hr + ar
    print("attn rel %.3e  (|gpu y| %.4f |ref| %.4f)" % (
        float(np.linalg.norm(cp.asnumpy(y)[:, :] - ar.numpy()) / (np.linalg.norm(ar.numpy()) + 1e-9)),
        float(np.linalg.norm(cp.asnumpy(y))), float(np.linalg.norm(ar.numpy()))))
    print("h1   rel %.3e" % (float(np.linalg.norm(cp.asnumpy(h1) - hr.numpy()) / (np.linalg.norm(hr.numpy()) + 1e-9))))
    xr2 = ref_rms(hr, m.w.get(pre + "ffn_norm.weight"), eps)
    mo = m.moe(0, xr2)
    print("moe  rel %.3e  (|gpu yexp| %.4f |ref| %.4f)" % (
        float(np.linalg.norm(cp.asnumpy(yexp) - mo.numpy()) / (np.linalg.norm(mo.numpy()) + 1e-9)),
        float(np.linalg.norm(cp.asnumpy(yexp))), float(np.linalg.norm(mo.numpy()))))
    hr = hr + mo
    ref = hr.numpy()
rel = float(np.linalg.norm(gpu - ref) / (np.linalg.norm(ref) + 1e-9))
print("layer 0 hidden rel %.3e  (|gpu| %.4f |ref| %.4f)" % (rel, float(np.linalg.norm(gpu)), float(np.linalg.norm(ref))), flush=True)
print("gpu top5 last row %s" % np.argsort(-gpu[-1])[:5].tolist())
print("ref top5 last row %s" % np.argsort(-ref[-1])[:5].tolist())
print("hidden top5 rel %.3e" % (float(np.linalg.norm(gpu[-1] - ref[-1]) / (np.linalg.norm(ref[-1]) + 1e-9))))
