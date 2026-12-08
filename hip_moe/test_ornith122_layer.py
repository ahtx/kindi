"""Ornith-1.5-122B layer 0 on the card against kindi/qwen35moe_ref.py.

Same architecture as the 35B engine, different dimensions: H=3072, GDN width C = 2*nk*dk + nv*dv = 12288
(nk=16, dk=128, nv=64, dv=128), expert width Fd=1024, 256 experts x top-8. One layer's dense is 190 MB and
its 256 experts 2.1 GB, so a layer fits even though the whole model's dense (9.3 GB) does not.

Run: python hip_moe/test_ornith122_layer.py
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
from kindi.qwen35moe_ref import Model, rms as ref_rms
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Ornith-1.5-122B-Q4_K_M-UNCENSORED.gguf")
K = Kernels()
m = Model(P)
H, nh, nkv, hd, rdim = m.H, m.nh, m.nkv, m.hd, m.rope_dim
nv, nk, dk, dv = m.ssm_heads, m.ssm_groups, m.ssm_state, 128
C = 2 * nk * dk + nv * dv
n_exp, nused, kw, eps = m.n_exp, m.n_used, 4, m.eps
fd = int(m.w.t["blk.0.ffn_gate_exps.weight"][2][1])          # the model's expert width (122B: 1024, 35B: 512)
scale = 1.0 / hd ** 0.5
invf = cp.asarray(m.inv_freq.float().numpy())
posd = cp.zeros(1, cp.int32)
T = 1
print("H=%d L=%d nh=%d nkv=%d hd=%d rdim=%d | nk=%d dk=%d nv=%d dv=%d C=%d | nexp=%d nused=%d fd=%d" % (
    H, m.L, nh, nkv, hd, rdim, nk, dk, nv, dv, C, n_exp, nused, fd), flush=True)


def tens(name, nsl=None):
    mm, base, ne, ty = m.w.t[name]
    cols = int(ne[0])
    rows = int(ne[1]) if len(ne) > 1 else 1
    n = nsl if nsl else 1
    return cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(ty, cols) * rows * n, base)), ty, rows, cols


def vec(name):
    return cp.asarray(m.w.get(name).float().numpy().reshape(-1))


pre = "blk.0."
qkv_w, ty_qkv, _, _ = tens(pre + "attn_qkv.weight")
ag_w, ty_ag, _, _ = tens(pre + "attn_gate.weight")
be_w, ty_be, _, _ = tens(pre + "ssm_beta.weight")
al_w, ty_al, _, _ = tens(pre + "ssm_alpha.weight")
so_w, ty_so, _, _ = tens(pre + "ssm_out.weight")
an, pn = vec(pre + "attn_norm.weight"), vec(pre + "post_attention_norm.weight")
cw, ssma, dtb, snorm = (vec(pre + "ssm_conv1d.weight"), vec(pre + "ssm_a"), vec(pre + "ssm_dt.bias"),
                        vec(pre + "ssm_norm.weight"))
router, ty_r, _, _ = tens(pre + "ffn_gate_inp.weight")
shg_w, ty_shg, _, _ = tens(pre + "ffn_gate_shexp.weight")
shu_w, ty_shu, _, _ = tens(pre + "ffn_up_shexp.weight")
shd_w, ty_shd, _, _ = tens(pre + "ffn_down_shexp.weight")
sh_g_w, ty_shg2, _, _ = tens(pre + "ffn_gate_inp_shexp.weight")
wg, ty_g, Fd, Kc = tens(pre + "ffn_gate_exps.weight", n_exp)
wu, _, _, _ = tens(pre + "ffn_up_exps.weight", n_exp)
wd, ty_d, Kd, Fdd = tens(pre + "ffn_down_exps.weight", n_exp)
print("types: qkv %d agate %d beta %d alpha %d ssm_out %d router %d shexp %d/%d/%d/%d gate %d down %d" % (
    ty_qkv, ty_ag, ty_be, ty_al, ty_so, ty_r, ty_shg, ty_shu, ty_shd, ty_shg2, ty_g, ty_d), flush=True)

xq = cp.zeros(C, cp.int8); xs = cp.zeros(C // 32, cp.float32); xa = cp.zeros(C // 32, cp.int32)
hxq = cp.zeros(H, cp.int8); hxs = cp.zeros(H // 32, cp.float32); hxa = cp.zeros(H // 32, cp.int32)
qkv = cp.zeros(C, cp.float32); z = cp.zeros(nv * dv, cp.float32)
b = cp.zeros(nv, cp.float32); a = cp.zeros(nv, cp.float32)
o = cp.zeros(nv * dv, cp.float32)
oq = cp.zeros(nv * dv, cp.int8); os_ = cp.zeros(nv * dv // 32, cp.float32); oa = cp.zeros(nv * dv // 32, cp.int32)
prev = cp.zeros((kw - 1, C), cp.float32); S = cp.zeros((nv, dk, dv), cp.float32)
x = cp.zeros(H, cp.float32); h = cp.zeros(H, cp.float32); y = cp.zeros(H, cp.float32)
r = cp.zeros(n_exp, cp.float32); idx = cp.zeros(nused, cp.int32); wt = cp.zeros(nused, cp.float32)
pslot = cp.zeros(nused, cp.int32); ptok = cp.zeros(nused, cp.int32); pwt = cp.zeros(nused, cp.float32)
he = cp.zeros(nused * fd, cp.float32); hq = cp.zeros(nused * fd, cp.int8)
hs = cp.zeros(nused * fd // 32, cp.float32); ha = cp.zeros(nused * fd // 32, cp.int32)
parts = cp.zeros(nused * H, cp.float32); yexp = cp.zeros(H, cp.float32)
shg = cp.zeros(fd, cp.float32); shu = cp.zeros(fd, cp.float32); shh = cp.zeros(fd, cp.float32)
shq = cp.zeros(fd, cp.int8); shs = cp.zeros(fd // 32, cp.float32); sha = cp.zeros(fd // 32, cp.int32)
ysh = cp.zeros(H, cp.float32); sg = cp.zeros(1, cp.float32)
slot_all = cp.asarray(np.arange(n_exp, dtype=np.int32))

ids = [760, 6511, 314]
emb = m.w.rows("token_embd.weight", ids).float().numpy()
h[...] = cp.asarray(emb[0])


def gmv(w, ty, rows, cols, xqq, xss, xaa, xf, out, ldy):
    nb = cols // 32
    if ty == 8:
        K.gemmT8(w, rows, cols, xqq, xss, out, 1, ldy)
        return
    if ty == 0:
        K.f32mvT(w, rows, cols, xf, out, 1, ldy)
        return
    K.mv4k(ty, w, rows, cols, xqq, xss, xaa, out)


t0 = time.perf_counter()
K.rms(h, an, x, H, eps)
K.q8_into(x, H, hxq, hxs, hxa)
gmv(qkv_w, ty_qkv, C, H, hxq, hxs, hxa, x, qkv, C)
gmv(ag_w, ty_ag, nv * dv, H, hxq, hxs, hxa, x, z, nv * dv)
gmv(be_w, ty_be, nv, H, hxq, hxs, hxa, x, b, nv)
gmv(al_w, ty_al, nv, H, hxq, hxs, hxa, x, a, nv)
K.gdnT(qkv, z, b, a, cw, prev, kw, ssma, dtb, snorm, S, o, nk, nv, dk, dv, C, eps, T)
K.q8_into(o, nv * dv, oq, os_, oa)
gmv(so_w, ty_so, H, nv * dv, oq, os_, oa, o, y, H)
K.addscale(h, y, x, H, 1.0)
h1_gpu = cp.asnumpy(x).copy()
K.rms(x, pn, h, H, eps)
K.q8_into(h, H, hxq, hxs, hxa)
gmv(router, ty_r, n_exp, H, hxq, hxs, hxa, h, r, n_exp)
K.topk(r, n_exp, nused, idx, wt)
ids_p = cp.asnumpy(idx).tolist(); ws = cp.asnumpy(wt)
for i in range(nused):
    pslot[i] = ids_p[i]; ptok[i] = 0; pwt[i] = ws[i]
K.gate_upT(ty_g, wg, wu, fd, H, hxq, hxs, hxa, pslot, ptok, nused, he)
K.q8_into(he, nused * fd, hq, hs, ha)
K.downT(ty_d, wd, H, fd, hq, hs, ha, pslot, nused, parts)
K.combineT(parts, pwt, ptok, nused, H, 1, yexp)
gmv(shg_w, ty_shg, fd, H, hxq, hxs, hxa, h, shg, fd)
gmv(shu_w, ty_shu, fd, H, hxq, hxs, hxa, h, shu, fd)
K.silu_mul(shg, shu, shh, fd)
K.q8_into(shh, fd, shq, shs, sha)
gmv(shd_w, ty_shd, H, fd, shq, shs, sha, shh, ysh, H)
gmv(sh_g_w, ty_shg2, 1, H, hxq, hxs, hxa, h, sg, 1)
K.addgatedT(yexp, ysh, sg, y, H, 1)
K.addscale(x, y, h, H, 1.0)
moe_gpu = cp.asnumpy(y).copy()
torch.cuda.synchronize()
gpu = cp.asnumpy(h)
print("gpu layer 0 in %.3f s; |h| %.4f" % (time.perf_counter() - t0, float(np.linalg.norm(gpu))), flush=True)

with torch.no_grad():
    xr0 = ref_rms(torch.from_numpy(emb[0:1]), m.w.get(pre + "attn_norm.weight"), eps)
    qkv_r = xr0 @ m.w.get(pre + "attn_qkv.weight").T
    z_r = xr0 @ m.w.get(pre + "attn_gate.weight").T
    b_r = xr0 @ m.w.get(pre + "ssm_beta.weight").T
    a_r = xr0 @ m.w.get(pre + "ssm_alpha.weight").T
    for nm, g_, o_ in (("qkv", cp.asnumpy(qkv), qkv_r.numpy()[0]), ("z", cp.asnumpy(z), z_r.numpy()[0]),
                       ("beta", cp.asnumpy(b), b_r.numpy()[0]), ("alpha", cp.asnumpy(a), a_r.numpy()[0])):
        print("  proj %-5s rel %.3e" % (nm, float(np.linalg.norm(g_ - o_) / (np.linalg.norm(o_) + 1e-9))))
    # the conv + silu on the reference's own projections
    cwn = m.w.get(pre + "ssm_conv1d.weight")
    qq = torch.cat([torch.zeros(3, qkv_r.shape[1]), qkv_r])
    cv = torch.nn.functional.silu(torch.nn.functional.conv1d(qq.T[None], cwn[:, None, :], groups=cwn.shape[0]))[0].T
    print("  conv(ch0, first 6 taps) gpu %.6f ref %.6f" % (float(cp.asnumpy(qkv)[0]), float(cv[0, 0])))
    hr = torch.from_numpy(emb[0:1])
    xr = ref_rms(hr, m.w.get(pre + "attn_norm.weight"), eps)
    ar = m.gdn(0, xr, None)
    hr = hr + ar
    h1 = hr.numpy()[0]
    xr2 = ref_rms(hr, m.w.get(pre + "post_attention_norm.weight"), eps)
    mo = m.moe(0, xr2)
    hr = hr + mo
    ref = hr.numpy()[0]
print("gdn rel %.3e   moe rel %.3e" % (
    float(np.linalg.norm(h1_gpu - h1) / (np.linalg.norm(h1) + 1e-9)),
    float(np.linalg.norm(moe_gpu - mo.numpy()[0]) / (np.linalg.norm(mo.numpy()[0]) + 1e-9))))
print("layer 0 hidden rel %.3e  (|gpu| %.4f |ref| %.4f)" % (
    float(np.linalg.norm(gpu - ref) / (np.linalg.norm(ref) + 1e-9)), float(np.linalg.norm(gpu)),
    float(np.linalg.norm(ref))), flush=True)
lg = m.logits(ids, last_n=1).numpy()[-1] if os.environ.get("KINDI_REF_LOGITS") else None
if lg is not None:
    print("ref logits argmax %d top5 %s" % (int(np.argmax(lg)), np.argsort(-lg)[:5].tolist()))
