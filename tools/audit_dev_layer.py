"""Audit one layer of the device engine against the CPU reference.

Prereq: run the device engine with KINDI_DEVDBG=1 KINDI_DEVDBG_LAYER=<l>
KINDI_DEVDBG_POS=<p> so %TEMP%/opencode/devdbg.npz holds that layer's dumps.
Usage: python tools/audit_dev_layer.py [layer] [pos] [ids]
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hip_moe"))
torch.set_grad_enabled(False)

from test_deepseek4_cpu import CpuModel  # noqa: E402
from kindi import deepseek4_ref as R  # noqa: E402

l = int(sys.argv[1]) if len(sys.argv) > 1 else 5
pos = int(sys.argv[2]) if len(sys.argv) > 2 else 2
ids = [int(x) for x in (sys.argv[3].split(",") if len(sys.argv) > 3 else "100,200,300".split(","))]
tok = ids[pos]

m = CpuModel(os.environ["KINDI_DSV4_MODEL"], xstore_gb=28.0, verbose=False)
c = m.c
a = m._attrs(l)
eps = c["rms_eps"]
hd, rd, H = c["head_dim"], c["qk_rope"], c["n_head"]
win = c["window"]
p = "blk.%d." % l

rec = []
comp = {}
orig = R.hc_post
orig_cs = R.compress_step


def hp(h, *args, **kw):
    out = orig(h, *args, **kw)
    rec.append(out.detach().clone())
    return out


def cs_hook(state, kv, score, ape, position):
    out = orig_cs(state, kv, score, ape, position)
    if out is not None:
        comp.setdefault(id(state), []).append(out.detach().clone())
    return out


R.hc_post = hp
R.compress_step = cs_hook
for step, t in enumerate(ids[: pos + 1]):
    rec.clear()
    m.pos = step
    m.forward([t])
R.hc_post = orig
R.compress_step = orig_cs

h0 = rec[2 * l - 1] if l > 0 else m.W.embed(tok).repeat(m.hc, 1)
x, p1, c1 = R.hc_pre(h0, a["hc_attn_fn"], a["hc_attn_scale"], a["hc_attn_base"], m.hc, eps,
                    c["hc_eps"], c["sinkhorn"])
xn = R.rmsnorm(x, a["norm"], eps)
qr = R.rmsnorm(m.mv(p + "attn_q_a.weight", xn), a["q_norm"], eps)
q = m.mv(p + "attn_q_b.weight", qr).reshape(H, hd)
q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
fc = m.fc_comp if a["ratio"] else m.fc_plain
q = torch.cat([q[:, : hd - rd], R.apply_rope(q[:, hd - rd:], fc[pos])], -1)
kv = R.rmsnorm(m.mv(p + "attn_kv.weight", xn), a["kv_norm"], eps)
kv = torch.cat([kv[: hd - rd], R.apply_rope(kv[hd - rd:], fc[pos])], -1)
cache, cs, nc = m.caches[l]
n = min(pos + 1, win)
idxs = [(pos - k) % win for k in range(n)] + [-1] * (win - n)
idxs += [win + i for i in range(nc[0])]
o_pre = m.sparse_attn_fast(q, cache, a["sink"], torch.tensor(idxs, dtype=torch.long), hd ** -0.5)
o = torch.cat([o_pre[:, : hd - rd], R.apply_rope(o_pre[:, hd - rd:], fc[pos], inverse=True)], -1)
oa = [m.mv(p + "attn_output_a.weight", o.reshape(8, 4096)[gi], off=gi * 1024 * 4352,
           rows=1024, cols=4096) for gi in range(8)]
yattn = m.mv(p + "attn_output_b.weight", torch.cat(oa))
h1 = R.hc_post(yattn, h0, p1, c1, m.hc)
x2, p2, c2 = R.hc_pre(h1, a["hc_ffn_fn"], a["hc_ffn_scale"], a["hc_ffn_base"], m.hc, eps,
                      c["hc_eps"], c["sinkhorn"])
xffn = R.rmsnorm(x2, a["ffn_norm"], eps)
logits = m.mv(p + "ffn_gate_inp.weight", xffn).unsqueeze(0)
w2, idx2 = R.route(logits, a["gate_bias"], a["tid2eid"], torch.tensor([tok]), c["topk"],
                   c["route_scale"])
yffn = m._ffn(xffn, a, l, tok)
sg = m.mv(p + "ffn_gate_shexp.weight", xffn)
su = m.mv(p + "ffn_up_shexp.weight", xffn)
sh = m.mv(p + "ffn_down_shexp.weight", R.swiglu(sg, su, c["swiglu"]))
h2 = R.hc_post(yffn, h1, p2, c2, m.hc)

d = np.load(os.path.join(os.environ["TEMP"], "opencode", "devdbg.npz"))
ref = dict(h=h0.reshape(-1), x=x, post=p1, comb=c1.reshape(-1), xn=xn, q=q.reshape(-1), kv=kv,
           o_pre=o_pre.reshape(-1), o=o.reshape(-1), yattn=yattn, h_attn=h1.reshape(-1),
           xffn=xffn, yffn_moe=yffn - sh, sh=sh, h_ffn=h2.reshape(-1))
print("layer %d pos %d tok %d  ratio %d" % (l, pos, tok, a["ratio"]))
print("ids   ref", idx2[0].tolist(), "dev", d["ids"].tolist())
print("w     ref", [round(float(v), 4) for v in w2[0]], "dev", [round(float(v), 4) for v in d["w"]])
bad = []
for k, v in ref.items():
    if k not in d:
        print("%-7s (no dev dump)" % k)
        continue
    dv = d[k].reshape(-1)
    vv = v.detach().numpy().reshape(-1) if torch.is_tensor(v) else np.asarray(v, np.float32).reshape(-1)
    num = np.abs(dv - vv).max()
    den = max(np.abs(vv).max(), 1e-9)
    ok = num / den < 1e-2
    if not ok:
        bad.append(k)
    print("%-7s ref %.4f dev %.4f  max %.3e rel %.3e %s" % (
        k, np.abs(vv).max(), np.abs(dv).max(), num, num / den, "OK" if ok else "BAD"))
print("BAD:", bad if bad else "none")
if a["ratio"] and "pooled_raw" in d:
    outs = comp.get(id(m.caches[l][1]), [])
    raw = outs[-1]
    norm = R.rmsnorm(raw, a["c_norm"], eps)
    roped = torch.cat([norm[: hd - rd], R.apply_rope(norm[hd - rd:], fc[pos + 1 - a["ratio"]])])
    for k, rv in (("pooled_raw", raw), ("pooled_rope", roped)):
        dv = d[k].reshape(-1)
        rv = rv.numpy().reshape(-1)
        num = np.abs(dv - rv).max()
        print("%-11s ref %.4f dev %.4f  max %.3e rel %.3e %s" % (
            k, np.abs(rv).max(), np.abs(dv).max(), num, num / max(np.abs(rv).max(), 1e-9),
            "OK" if num / max(np.abs(rv).max(), 1e-9) < 1e-2 else "BAD"))
    print("ncomp ref %d dev %d" % (m.caches[l][2][0], int(d["ncomp"][0])))
m.xs.close()
m.W.close()
