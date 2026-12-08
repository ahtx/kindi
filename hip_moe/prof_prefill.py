"""Where the 421 ms prefill chunk goes: time each stage at T=32 with the real weights."""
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
from kindi.qwen35moe_ref import Model
from kindi import qwen4exp_quant as Q
from hip_moe import fence

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf")
T, L = 32, 40
K = Kernels()
m = Model(P)
H, nh, nkv, hd = m.H, m.nh, m.nkv, m.hd
nv, dv, fd = m.ssm_heads, 128, 512
rng = np.random.RandomState(0)


def up(name):
    mm, base, ne, ty = m.w.t[name]
    cols, rows = int(ne[0]), int(ne[1])
    return cp.asarray(np.frombuffer(mm, np.uint8, Q.nbytes(ty, cols) * rows, base)), ty, rows, cols


xq = cp.zeros(T * H, cp.int8); xs = cp.zeros(T * H // 32, cp.float32); xa = cp.zeros(T * H // 32, cp.int32)
q_, s_, a_ = K.q8(cp.asarray(rng.randn(T * H).astype(np.float32) * 0.05), T * H)
xq[...] = q_; xs[...] = s_; xa[...] = a_
xf = cp.asarray(rng.randn(T * H).astype(np.float32))
y = cp.zeros((T, 8192), cp.float32)

# --- 1. dense projections of one GDN layer + the 3 shared-expert matrices, x40
wq, tyq, rq, cq = up("blk.0.attn_qkv.weight")
wa, tya, ra, ca = up("blk.0.attn_gate.weight")
ws, tys, rs, cs = up("blk.0.ssm_out.weight")
sg_, tyg, rg, cg = up("blk.0.ffn_gate_shexp.weight")
sd_, tyd, rd, cd = up("blk.0.ffn_down_shexp.weight")
def stage_dense():
    for _ in range(L):
        K.gemmT8(wq, rq, cq, xq, xs, y, T, rq)
        K.gemmT8(wa, ra, ca, xq, xs, y, T, ra)
        K.gemmT8(sg_, rg, cg, xq, xs, y, T, rg)
        K.gemmT8(sg_, rg, cg, xq, xs, y, T, rg)
        K.gemmT8(sd_, rd, cd, xq, xs, y, T, rd)
torch.cuda.synchronize(); t0 = time.perf_counter(); stage_dense(); torch.cuda.synchronize()
dense_ms = 1000 * (time.perf_counter() - t0)

# --- 2. expert batches: 256 pairs (T x 8), gate_upT + q8 + downT + combineT, x40
nu = 8
mm, base, ne, tyg2 = m.w.t["blk.0.ffn_gate_exps.weight"]
eb = Q.nbytes(tyg2, ne[0]) * ne[1]
wg = cp.asarray(np.frombuffer(mm, np.uint8, eb * nu, base))
wu = wg
mm, base, ne, tyd2 = m.w.t["blk.0.ffn_down_exps.weight"]
ebd = Q.nbytes(tyd2, ne[0]) * ne[1]
wd = cp.asarray(np.frombuffer(mm, np.uint8, ebd * nu, base))
npair = T * nu
pslot = cp.asarray(np.arange(npair, dtype=np.int32) % nu); ptok = cp.asarray(np.arange(npair, dtype=np.int32) // nu)
pwt = cp.asarray(np.full(npair, 1.0 / nu, np.float32))
he = cp.zeros(npair * fd, cp.float32); hq = cp.zeros(npair * fd, cp.int8)
hs = cp.zeros(npair * fd // 32, cp.float32); ha = cp.zeros(npair * fd // 32, cp.int32)
parts = cp.zeros(npair * H, cp.float32); yexp = cp.zeros((T, H), cp.float32)
he_q = K.q8(cp.zeros(npair * fd, cp.float32), npair * fd)
def timed(fn):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(L):
        fn()
    torch.cuda.synchronize(); return 1000 * (time.perf_counter() - t0)
gu = timed(lambda: K.gate_upT(tyg2, wg, wu, fd, H, xq, xs, xa, pslot, ptok, npair, he))
q8 = timed(lambda: K.q8(he, npair * fd))
dn = timed(lambda: K.downT(tyd2, wd, H, fd, he_q[0], he_q[1], he_q[2], pslot, npair, parts))
cb = timed(lambda: K.combineT(parts, pwt, ptok, npair, H, T, yexp))
exp_ms = gu + q8 + dn + cb

# --- 3. routing: 32 topk + one D2H + the host pair grouping, x40
r = cp.asarray(rng.randn(T, 256).astype(np.float32))
ti, tw = cp.zeros(nu, cp.int32), cp.zeros(nu, cp.float32)
sm = np.arange(256, dtype=np.int32)
def stage_route():
    for _ in range(L):
        for t in range(T):
            K.topk(cp.ascontiguousarray(r[t]), 256, nu, ti, tw)
        idxs, wts = cp.asnumpy(cp.asarray(np.tile(np.arange(nu, dtype=np.int32), (T, 1))) ), np.zeros((T, nu), np.float32)
        pairs = []
        for t in range(T):
            for k in range(nu):
                pairs.append((int(sm[int(idxs[t, k])]), t, float(wts[t, k])))
        pairs.sort()
torch.cuda.synchronize(); t0 = time.perf_counter(); stage_route(); torch.cuda.synchronize()
route_ms = 1000 * (time.perf_counter() - t0)

# --- 4. the head, one launch at T=32
ow, oty, orow, ocol = up("output.weight")
lg = cp.zeros((T, orow), cp.float32)
torch.cuda.synchronize(); t0 = time.perf_counter()
K.gemmT8(ow, orow, ocol, xq, xs, lg, T, orow)
torch.cuda.synchronize()
head_ms = 1000 * (time.perf_counter() - t0)

tot = dense_ms + exp_ms + route_ms + head_ms
print("dense    %8.1f ms" % dense_ms)
print("experts  %8.1f ms  (gate_up %.1f  q8 %.1f  down %.1f  combine %.1f)" % (exp_ms, gu, q8, dn, cb))
print("routing  %8.1f ms" % route_ms)
print("head     %8.1f ms" % head_ms)
print("sum      %8.1f ms  (measured chunk: 421 ms)" % tot)
