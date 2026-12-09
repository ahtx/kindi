"""DeepSeek K160 routed-expert GPU path vs the CPU reference.

Loads layer 0's dense tensors and the six routed experts of a real token, runs the
per-token GPU kernels (`gate_upT`/`downT`/`combineT`, types IQ2_XXS=16 and Q2_K=10),
and compares the routed sum against the reference. The q8 activation is the engine's
actual path; the reference float32 value is shown for scale.

Run: python hip_moe/test_dsv4_moe.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch

from kindi_hip import install
install()
import cupy as cp

from hip_moe.moe import Kernels
from kindi import deepseek4_ref as R
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_DSV4_MODEL",
                   r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf")
TOK = int(os.environ.get("KINDI_DSV4_TOK", "100"))
K = Kernels()
torch.set_grad_enabled(False)

m = R.Model(P)
c = m.c
W = m.W
hc = m.hc
# layer-0 input to the MoE (same path as the layer-0 smoke test)
h = W.embed(TOK).repeat(hc, 1)
a = m._attrs(0)
residual = h
x, post, comb = R.hc_pre(h, a["hc_attn_fn"], a["hc_attn_scale"], a["hc_attn_base"], hc,
                         c["rms_eps"], c["hc_eps"], c["sinkhorn"])
x = R.rmsnorm(x, a["norm"], c["rms_eps"])
m.pos = 0
cache = torch.zeros(c["window"] + 4096, c["head_dim"])
x = m._attention(x, a, 0, 0, cache, None, [0])
h = R.hc_post(x, residual, post, comb, hc)
residual = h
x, post, comb = R.hc_pre(h, a["hc_ffn_fn"], a["hc_ffn_scale"], a["hc_ffn_base"], hc,
                         c["rms_eps"], c["hc_eps"], c["sinkhorn"])
x = R.rmsnorm(x, a["ffn_norm"], c["rms_eps"])

logits = x.unsqueeze(0) @ a["gate"].float().T
w, idx = R.route(logits, a["gate_bias"], a["tid2eid"], torch.tensor([TOK]),
                 c["topk"], c["route_scale"])
ids = [int(e) for e in idx[0]]
print("token %d experts %s weights %s" % (TOK, ids, [round(float(v), 4) for v in w[0]]), flush=True)

# reference routed sum (float32 x)
yref = torch.zeros(c["hidden"])
for k in range(c["topk"]):
    e = ids[k]
    g_ = x @ W.expert(0, "w1", e).T
    u_ = x @ W.expert(0, "w3", e).T
    yref = yref + float(w[0, k]) * (R.swiglu(g_, u_, c["swiglu"]) @ W.expert(0, "w2", e).T)

# GPU: the same six experts' raw bytes in slot order, q8 x
def raw_expert(which, e):
    names = {"w1": "ffn_gate_exps", "w3": "ffn_up_exps", "w2": "ffn_down_exps"}
    name = "blk.0.%s.weight" % names[which]
    ne, ty, off = W.t[name]
    rb = Q.nbytes(ty, ne[0])
    b = W.g.data_start + off + rb * ne[1] * e
    return W._mm[b:b + rb * ne[1]], ty, ne[0], ne[1]

gbuf = bytearray(); ubuf = bytearray(); dbuf = bytearray()
tyg = tyu = tyd = None
gcols = gup_rows = dcols = drows = 0
for e in ids:
    g, tg, gc, gr = raw_expert("w1", e)
    u, tu, uc, ur = raw_expert("w3", e)
    d, td, dc, dr = raw_expert("w2", e)
    gbuf += g; ubuf += u; dbuf += d
    tyg, tyu, tyd = tg, tu, td
    gcols, gup_rows, dcols, drows = gc, gr, dc, dr
print("types gate/up/down %d/%d/%d  gate cols/rows %d/%d  down cols/rows %d/%d"
      % (tyg, tyu, tyd, gcols, gup_rows, dcols, drows), flush=True)

wg = cp.asarray(np.frombuffer(bytes(gbuf), np.uint8))
wu = cp.asarray(np.frombuffer(bytes(ubuf), np.uint8))
wd = cp.asarray(np.frombuffer(bytes(dbuf), np.uint8))
x32 = cp.asarray(x.numpy().astype(np.float32))
n = c["hidden"]
xq = cp.zeros(n, cp.int8); xs = cp.zeros(n // 32, cp.float32); xa = cp.zeros(n // 32, cp.int32)
K.q8_into(x32, n, xq, xs, xa)
pslot = cp.arange(c["topk"], dtype=cp.int32)
ptok = cp.zeros(c["topk"], cp.int32)
pwt = cp.asarray(w[0].numpy().astype(np.float32))
he = cp.zeros(c["topk"] * gup_rows, cp.float32)
hq = cp.zeros(c["topk"] * gup_rows, cp.int8)
hs = cp.zeros(c["topk"] * gup_rows // 32, cp.float32)
ha = cp.zeros(c["topk"] * gup_rows // 32, cp.int32)
parts = cp.zeros(c["topk"] * drows, cp.float32)
y = cp.zeros(drows, cp.float32)
K.gate_upT(tyg, wg, wu, gup_rows, gcols, xq, xs, xa, pslot, ptok, c["topk"], he, limit=c["swiglu"])
K.q8_into(he, c["topk"] * gup_rows, hq, hs, ha)
K.downT(tyd, wd, drows, dcols, hq, hs, ha, pslot, c["topk"], parts)
K.combineT(parts, pwt, ptok, c["topk"], drows, 1, y)
cp.cuda.runtime.deviceSynchronize()
yg = torch.from_numpy(cp.asnumpy(y))
rel = float((yg - yref).norm() / yref.norm())
cos = float(torch.dot(yg, yref) / (yg.norm() * yref.norm()))
print("GPU vs float32 ref: rel %.4e cos %.6f maxabs %.4e"
      % (rel, cos, float((yg - yref).abs().max())), flush=True)

# the q8 activation itself limits the comparison; dequantise it and rerun the reference
q = cp.asnumpy(xq).astype(np.float32)
sc = np.repeat(cp.asnumpy(xs), 32)
xdeq = torch.from_numpy(q * sc)
ydeq = torch.zeros(c["hidden"])
for k in range(c["topk"]):
    e = ids[k]
    g_ = xdeq @ W.expert(0, "w1", e).T
    u_ = xdeq @ W.expert(0, "w3", e).T
    ydeq = ydeq + float(w[0, k]) * (R.swiglu(g_, u_, c["swiglu"]) @ W.expert(0, "w2", e).T)
print("GPU vs q8-dequant ref: rel %.4e cos %.6f"
      % (float((yg - ydeq).norm() / ydeq.norm()),
         float(torch.dot(yg, ydeq) / (yg.norm() * ydeq.norm()))), flush=True)
# no-clamp reference: isolates the DeepSeek SwiGLU clamp (gate<=10, up in [-10,10])
y0 = torch.zeros(c["hidden"])
for k in range(c["topk"]):
    e = ids[k]
    g_ = xdeq @ W.expert(0, "w1", e).T
    u_ = xdeq @ W.expert(0, "w3", e).T
    y0 = y0 + float(w[0, k]) * (R.swiglu(g_, u_, 0.0) @ W.expert(0, "w2", e).T)
print("GPU vs q8-dequant no-clamp ref: rel %.4e cos %.6f"
      % (float((yg - y0).norm() / y0.norm()),
         float(torch.dot(yg, y0) / (yg.norm() * y0.norm()))), flush=True)
# per-kernel isolation: gate/up with the same q8-dequant x, down with the GPU's q8 he
he_ref = torch.zeros(c["topk"], gup_rows)
for k in range(c["topk"]):
    e = ids[k]
    g_ = xdeq @ W.expert(0, "w1", e).T
    u_ = xdeq @ W.expert(0, "w3", e).T
    he_ref[k] = R.swiglu(g_, u_, 0.0)
he_gpu = torch.from_numpy(cp.asnumpy(he)).reshape(c["topk"], gup_rows)
print("gate/up vs ref: rel %.4e cos %.6f  |max| %.3f"
      % (float((he_gpu - he_ref).norm() / he_ref.norm()),
         float(torch.dot(he_gpu.flatten(), he_ref.flatten()) /
               (he_gpu.norm() * he_ref.norm())), float(he_ref.abs().max())), flush=True)
hqd = torch.from_numpy(cp.asnumpy(hq).astype(np.float32) *
                       np.repeat(cp.asnumpy(hs), 32)).reshape(c["topk"], gup_rows)
yq = torch.zeros(c["hidden"])
for k in range(c["topk"]):
    e = ids[k]
    yq = yq + float(w[0, k]) * (hqd[k] @ W.expert(0, "w2", e).T)
print("down vs GPU-he ref: rel %.4e cos %.6f"
      % (float((yg - yq).norm() / yq.norm()),
         float(torch.dot(yg, yq) / (yg.norm() * yq.norm()))), flush=True)
# clamp test: scale the input 10x so gate/up cross the limit and the clamp is active
xb32 = cp.asarray((xdeq.numpy().astype(np.float32) * 10.0))
xqb = cp.zeros(n, cp.int8); xsb = cp.zeros(n // 32, cp.float32); xab = cp.zeros(n // 32, cp.int32)
K.q8_into(xb32, n, xqb, xsb, xab)
heb = cp.zeros(c["topk"] * gup_rows, cp.float32)
K.gate_upT(tyg, wg, wu, gup_rows, gcols, xqb, xsb, xab, pslot, ptok, c["topk"], heb,
           limit=c["swiglu"])
cp.cuda.runtime.deviceSynchronize()
xb_deq = torch.from_numpy(cp.asnumpy(xqb).astype(np.float32) *
                          np.repeat(cp.asnumpy(xsb), 32))
heb_ref = torch.zeros(c["topk"], gup_rows)
for k in range(c["topk"]):
    e = ids[k]
    g_ = xb_deq @ W.expert(0, "w1", e).T
    u_ = xb_deq @ W.expert(0, "w3", e).T
    heb_ref[k] = R.swiglu(g_, u_, c["swiglu"])
heb_gpu = torch.from_numpy(cp.asnumpy(heb)).reshape(c["topk"], gup_rows)
print("gate/up clamp(10) vs ref: rel %.4e cos %.6f  gate_max %.2f up_max %.2f"
      % (float((heb_gpu - heb_ref).norm() / heb_ref.norm()),
         float(torch.dot(heb_gpu.flatten(), heb_ref.flatten()) /
               (heb_gpu.norm() * heb_ref.norm())),
         float((xb_deq @ W.expert(0, "w1", ids[0]).T).max()),
         float((xb_deq @ W.expert(0, "w3", ids[0]).T).abs().max())), flush=True)
m.W.close()
