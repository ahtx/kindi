"""Where the prefill chunk goes, stage by stage, at the engine's real sizes; and how the serial stages
   (gdnT, attnT) scale from T=32 to T=128, which decides the next chunk size.

Run: python hip_moe/prof_prefill.py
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
from kindi.qwen35moe_ref import Model
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf")
K = Kernels()
m = Model(P)
H, L = m.H, m.L
nh, nkv, hd, rdim = m.nh, m.nkv, m.hd, m.rope_dim
nv, dv, fd, nused = m.ssm_heads, 128, 512, m.n_used
nk, dk = m.ssm_groups, m.ssm_state
eps, kw = m.eps, 4
invf = cp.asarray(m.inv_freq.float().numpy())
rng = np.random.RandomState(0)
T = 32


def up(name):
    mm, base, ne, ty = m.w.t[name]
    cols, rows = int(ne[0]), int(ne[1])
    return cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(ty, cols) * rows, base)), ty, rows, cols


def timeit(fn, n=10):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / n


xq = cp.zeros(T * H, cp.int8); xs = cp.zeros(T * H // 32, cp.float32); xa = cp.zeros(T * H // 32, cp.int32)
q_, s_, a_ = K.q8(cp.asarray((rng.randn(T * H) * 0.05).astype(np.float32)), T * H)
xq[...] = q_; xs[...] = s_; xa[...] = a_
xf = cp.asarray((rng.randn(T * H) * 0.05).astype(np.float32))
q4, s4, a4 = K.q8(cp.asarray((rng.randn(T * 4096) * 0.05).astype(np.float32)), T * 4096)
oq4096, os4096, oa4096 = [cp.asarray(t) for t in (q4, s4, a4)]
q5, s5, a5 = K.q8(cp.asarray((rng.randn(T * 512) * 0.05).astype(np.float32)), T * 512)
xq512, xs512, xa512 = [cp.asarray(t) for t in (q5, s5, a5)]

# ---- dense projections: 1 GDN layer's 5 matrices + shared expert gate/up/down, x40
wq, tyq, rq, cq = up("blk.0.attn_qkv.weight")
wa, tya, ra, ca = up("blk.0.attn_gate.weight")
ws, tys, rs, cs = up("blk.0.ssm_out.weight")
sg_, tyg, rg, cg = up("blk.0.ffn_gate_shexp.weight")
su_, tyu, ru, cu = up("blk.0.ffn_up_shexp.weight")
sd_, tyd, rd, cd = up("blk.0.ffn_down_shexp.weight")
Hw = H
y8 = cp.zeros((T, 8192), cp.float32)


def stage_dense():
    for _ in range(L):
        K.gemmT8(wq, rq, cq, xq, xs, y8, T, rq)
        K.gemmT8(wa, ra, ca, xq, xs, y8, T, ra)
        K.gemmT8(ws, rs, cs, oq4096, os4096, y8, T, rs)
        K.gemmT8(sg_, rg, cg, xq, xs, y8, T, rg)
        K.gemmT8(su_, ru, cu, xq, xs, y8, T, ru)
        K.gemmT8(sd_, rd, cd, xq512, xs512, y8, T, rd)


dense_ms = timeit(stage_dense)

# ---- experts with the real regime: 183 resident experts of layer 0, 256 pairs spread over them
NS = 183
mm, base, ne, ty_e = m.w.t["blk.0.ffn_gate_exps.weight"]
Kc, Fd = int(ne[0]), int(ne[1])
eb = Q.nbytes(ty_e, Kc) * Fd
wg_raw = np.frombuffer(mm, np.uint8, eb * NS, base)
mm, base, ne, ty_d = m.w.t["blk.0.ffn_down_exps.weight"]
Fd2, Kd = int(ne[0]), int(ne[1])
ebd = Q.nbytes(ty_d, Fd2) * Kd
wd_raw = np.frombuffer(mm, np.uint8, ebd * NS, base)
wg = cp.asarray(wg_raw); wd = cp.asarray(wd_raw)
npair = T * nused
pslot_np = np.sort(np.concatenate([np.arange(NS), rng.randint(0, NS, npair - NS)])).astype(np.int32)
ptok_np = (rng.permutation(npair) % T).astype(np.int32)
pslot = cp.asarray(pslot_np); ptok = cp.asarray(ptok_np)
pwt = cp.asarray(np.full(npair, 1.0 / nused, np.float32))
he = cp.zeros(npair * fd, cp.float32); hq = cp.zeros(npair * fd, cp.int8)
hs = cp.zeros(npair * fd // 32, cp.float32); ha = cp.zeros(npair * fd // 32, cp.int32)
parts = cp.zeros(npair * H, cp.float32); yexp = cp.zeros((T, H), cp.float32)
he_q = K.q8(cp.zeros(npair * fd, cp.float32), npair * fd)
he_q = [cp.asarray(t) for t in he_q]

gu_ms = timeit(lambda: [K.gate_upT(ty_e, wg, wg, fd, Kc, xq, xs, xa, pslot, ptok, npair, he) for _ in range(L)])
dn_ms = timeit(lambda: [K.downT(ty_d, wd, H, fd, he_q[0], he_q[1], he_q[2], pslot, npair, parts) for _ in range(L)])
cb_ms = timeit(lambda: [K.combineT(parts, pwt, ptok, npair, H, T, yexp) for _ in range(L)])
q8_ms = timeit(lambda: [K.q8_into(he, npair * fd, hq, hs, ha) for _ in range(L)])

# ---- routing: topkT + route, x40
r = cp.asarray((rng.randn(T, 256) * 0.1).astype(np.float32))
idx = cp.zeros(T * nused, cp.int32); wt = cp.zeros(T * nused, cp.float32)
slotd = cp.asarray(np.arange(256, dtype=np.int32))
p_sl = cp.zeros(npair, cp.int32); p_tk = cp.zeros(npair, cp.int32); p_w = cp.zeros(npair, cp.float32)
ss = cp.zeros(NS + 1, cp.int32); sl_ = cp.zeros(NS, cp.int32)
rt_ms = timeit(lambda: [K.route(idx, slotd, wt, nused, T, p_sl, p_tk, p_w, NS, ss, sl_) for _ in range(L)])
tk_ms = timeit(lambda: [K.topkT(r, 256, nused, idx, wt, T) for _ in range(L)])

# ---- norms/glue, x40
rms_ms = timeit(lambda: [K.rmsT(cp.zeros((T, H), cp.float32), cp.zeros(H, cp.float32), cp.zeros((T, H), cp.float32), H, T, eps)
                         for _ in range(2 * L)])
as_ms = timeit(lambda: [K.addscale(cp.zeros(T * H, cp.float32), cp.zeros(T * H, cp.float32),
                                   cp.zeros(T * H, cp.float32), T * H, 1.0) for _ in range(2 * L)])

# ---- head, one launch
ow, oty, orow, ocol = up("output.weight")
lg = cp.zeros((T, orow), cp.float32)
head_ms = timeit(lambda: K.gemmT8(ow, orow, ocol, xq, xs, lg, T, orow), n=5)

print("dense    %7.1f ms" % dense_ms)
print("experts  %7.1f ms  (gate_up %.1f  q8 %.1f  down %.1f  combine %.1f)" % (gu_ms + q8_ms + dn_ms + cb_ms, gu_ms, q8_ms, dn_ms, cb_ms))
print("routing  %7.1f ms  (topkT %.1f  route %.1f)" % (tk_ms + rt_ms, tk_ms, rt_ms))
print("norms    %7.1f ms  (rms %.1f  addscale %.1f)" % (rms_ms + as_ms, rms_ms, as_ms))
print("head     %7.1f ms" % head_ms)

# ---- serial stages: gdnT (24 layers of the 40) and attnT (16), at T=32 and T=128
for TT in (32, 128):
    qkv = cp.zeros(TT * 8192, cp.float32); z = cp.zeros(TT * nv * dv, cp.float32)
    b = cp.zeros(TT * 32, cp.float32); a2 = cp.zeros(TT * 32, cp.float32)
    o = cp.zeros(TT * nv * dv, cp.float32)
    cw = cp.asarray(m.w.get("blk.0.ssm_conv1d.weight").float().numpy().reshape(-1))
    ssma = cp.asarray(m.w.get("blk.0.ssm_a").float().numpy().reshape(-1))
    dtb = cp.asarray(m.w.get("blk.0.ssm_dt.bias").float().numpy().reshape(-1))
    snorm = cp.asarray(m.w.get("blk.0.ssm_norm.weight").float().numpy().reshape(-1))
    prev = cp.zeros((kw - 1, 8192), cp.float32); S = cp.zeros((nv, dk, dv), cp.float32)
    g = timeit(lambda: [K.gdnT(qkv, z, b, a2, cw, prev, kw, ssma, dtb, snorm, S, o, nk, nv, dk, dv, 8192, eps, TT)
                        for _ in range(24)], n=5)
    CC = 4096
    qg = cp.zeros((TT, 2 * nh * hd), cp.float32); kx = cp.zeros((TT, nkv * hd), cp.float32)
    vx = cp.zeros((TT, nkv * hd), cp.float32); ob = cp.zeros((TT, nh * hd), cp.float32)
    qn = cp.ones(hd, cp.float32); kn = cp.ones(hd, cp.float32)
    kc = cp.zeros((CC, nkv, hd), cp.float32); vc = cp.zeros((CC, nkv, hd), cp.float32)
    at = timeit(lambda: [K.attnT(qg, kx, vx, qn, kn, invf, 0, kc, vc, ob, nh, nkv, hd, rdim, eps, 1.0 / hd ** 0.5, TT)
                         for _ in range(16)], n=5)
    print("T=%3d: gdn %7.1f ms (24 layers)  attn %7.1f ms (16 layers)" % (TT, g, at))
print("free %.1f GB" % (torch.cuda.mem_get_info()[0] / 1e9))
