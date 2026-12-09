"""Unit tests for the batched qwen4exp kernels against their token oracles.

Every batched kernel must reproduce the token kernel it replaces (the q8 ones bit-exactly);
the rot4 attention is checked over the whole cache and against the token rows kernel.
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from kindi_hip import install
install()
import cupy as cp
from hip_moe.moe import Kernels

K = Kernels()
rng = np.random.default_rng(7)


def f(x):
    return cp.asarray(x.astype(np.float32))


def rel(a, b):
    a = cp.asnumpy(a).astype(np.float64).reshape(-1)
    b = cp.asnumpy(b).astype(np.float64).reshape(-1)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


ok = True


def check(name, a, b, tol=0.0):
    global ok
    r = rel(a, b)
    good = r <= tol
    ok = ok and good
    print("%-22s rel %.3e  %s" % (name, r, "ok" if good else "FAIL (tol %.1e)" % tol), flush=True)


# ---- grouped rms + q8, silu + q8 ----
T, H, hc = 5, 2048, 4
X = cp.asarray(rng.standard_normal((T, hc * H)).astype(np.float32))
Wt = cp.asarray(rng.standard_normal(hc * H).astype(np.float32) * 0.1 + 1.0)
Y1 = cp.zeros((T, hc * H), cp.float32); Q1 = cp.zeros(T * hc * H, cp.int8)
S1 = cp.zeros(T * hc * H // 32, cp.float32); A1 = cp.zeros(T * hc * H // 32, cp.int32)
K.rmsq8gT(X, Wt, Y1, H, hc, 1e-6, Q1, S1, A1, T, 1)
Y2 = cp.zeros_like(Y1); Q2 = cp.zeros_like(Q1); S2 = cp.zeros_like(S1); A2 = cp.zeros_like(A1)
for t in range(T):
    K.rmsq8g(X[t], Wt, Y2[t], H, hc, 1e-6, Q2[t * hc * H:(t + 1) * hc * H],
             S2[t * hc * H // 32:(t + 1) * hc * H // 32], A2[t * hc * H // 32:(t + 1) * hc * H // 32])
check("rmsq8gT y", Y1, Y2)
check("rmsq8gT q8 bits", Q1.astype(np.int32), Q2.astype(np.int32))
check("rmsq8gT scales", S1, S2)
check("rmsq8gT sums", A1.astype(np.int32), A2.astype(np.int32))

n = 256
V = cp.asarray(rng.standard_normal((T, n)).astype(np.float32))
V1 = V.copy(); V2 = V.copy()
q1 = cp.zeros(T * n, cp.int8); s1 = cp.zeros(T * n // 32, cp.float32); a1 = cp.zeros(T * n // 32, cp.int32)
K.silu_q8T(V1, n, 0.25, q1, s1, a1, T)
q2 = cp.zeros_like(q1); s2 = cp.zeros_like(s1); a2 = cp.zeros_like(a1)
for t in range(T):
    K.silu_q8(V2[t], n, 0.25, q2[t * n:(t + 1) * n], s2[t * n // 32:(t + 1) * n // 32],
              a2[t * n // 32:(t + 1) * n // 32])
check("silu_q8T", V1, V2)
check("silu_q8T bits", q1.astype(np.int32), q2.astype(np.int32))

# ---- hyper-connection glue ----
G = cp.asarray(rng.standard_normal((T, hc * H)).astype(np.float32))
HN = cp.asarray(rng.standard_normal((T, hc * H)).astype(np.float32))
X1 = cp.zeros((T, H), cp.float32)
K.hc_mixT(G, HN, X1, hc, H, T)
X2 = cp.zeros((T, H), cp.float32)
for t in range(T):
    K.hc_mix(G[t], HN[t], X2[t], hc, H)
check("hc_mixT", X1, X2)

INJ = cp.asarray(rng.standard_normal((T, hc)).astype(np.float32))
WR1 = cp.zeros((T, hc), cp.float32); K.hc_wrT(INJ, WR1, hc, 1.0 / hc, T)
WR2 = cp.zeros_like(WR1)
for t in range(T):
    K.hc_wr(INJ[t], WR2[t], hc, 1.0 / hc)
check("hc_wrT", WR1, WR2)

HIN1 = cp.asarray(rng.standard_normal((T, hc * H)).astype(np.float32))
HIN2 = HIN1.copy(); Y = cp.asarray(rng.standard_normal((T, H)).astype(np.float32))
K.hc_writeT(HIN1, Y, WR1, hc, H, T)
for t in range(T):
    K.hc_write(HIN2[t], Y[t], WR2[t], hc, H)
check("hc_writeT", HIN1, HIN2)

# ---- PLE branch ----
KEY = cp.asarray(rng.standard_normal((T, hc * H)).astype(np.float32))
QRY = cp.asarray(rng.standard_normal((T, hc * H)).astype(np.float32))
GT1 = cp.zeros((T, hc), cp.float32); K.ple_gateT(KEY, QRY, GT1, hc, H, T)
GT2 = cp.zeros_like(GT1)
for t in range(T):
    K.ple_gate(KEY[t], QRY[t], GT2[t], hc, H)
check("ple_gateT", GT1, GT2)

SIG = cp.asarray(rng.standard_normal((T, hc)).astype(np.float32))
VAL = cp.asarray(rng.standard_normal((T, H)).astype(np.float32))
GV1 = cp.zeros((T, hc * H), cp.float32); K.sig_bcastT(SIG, VAL, GV1, hc, H, T)
GV2 = cp.zeros_like(GV1)
for t in range(T):
    K.sig_bcast(SIG[t], VAL[t], GV2[t], hc, H)
check("sig_bcastT", GV1, GV2)

C = 64; kw = 4; dil = 3; pad = (kw - 1) * dil
prev = cp.asarray(rng.standard_normal((pad, C)).astype(np.float32))
cur = cp.asarray(rng.standard_normal((T, C)).astype(np.float32))
cw = cp.asarray(rng.standard_normal(C * kw).astype(np.float32))
Y1 = cp.zeros((T, C), cp.float32)
dst = cp.zeros_like(prev)
K.ple_convT(prev, cur, cw, Y1, C, kw, dil, T)
K.ple_pushT(prev, cur, dst, pad, C, T)
p2 = prev.copy(); Y2 = cp.zeros_like(Y1)
for t in range(T):
    K.ple_conv(p2, cur[t], cw, Y2[t], C, kw, dil)
    nxt = cp.zeros_like(p2); K.ple_push(p2, cur[t], nxt, pad, C); p2 = nxt
check("ple_convT", Y1, Y2)
check("ple_pushT", dst, p2)

# ---- rot4 attention, dense path: whole cache and per-token oracle ----
T, nh, nkv, hd, rdim, lay = 9, 16, 2, 256, 64, 5
rb = (hd // 32) * 14
qg = cp.asarray(rng.standard_normal((T, nh, 2 * hd)).astype(np.float32) * 0.2)
kk = cp.asarray(rng.standard_normal((T, nkv, hd)).astype(np.float32) * 0.2)
vv = cp.asarray(rng.standard_normal((T, nkv, hd)).astype(np.float32) * 0.2)
qn = cp.ones(hd, cp.float32); kn = cp.ones(hd, cp.float32)
invf = cp.asarray((0.01 * np.arange(1, rdim // 2 + 1)).astype(np.float32))
posd = cp.zeros(1, cp.int32); scale = 1.0 / hd ** 0.5
KC1 = cp.zeros((64, nkv, rb), cp.uint8); VC1 = cp.zeros_like(KC1)
KC2 = cp.zeros_like(KC1); VC2 = cp.zeros_like(KC1)
O1 = cp.zeros((T, nh, hd), cp.float32)
O2 = cp.zeros_like(O1)
posd[...] = 0
K.attnKV_rot4(kk, vv, kn, invf, posd, KC1, VC1, nkv, hd, rdim, lay, 1e-6, T, 64)
K.attn_rows_rot4T(qg, kk, vv, qn, kn, invf, posd, KC1, VC1, cp.zeros((T, 4), cp.int32),
                  cp.zeros(T, cp.int32), O1, nh, nkv, hd, rdim, lay, T, 4, 1e-6, scale)
for t in range(T):
    posd[...] = t
    K.attn_rot4(qg[t], kk[t], vv[t], qn, kn, invf, posd, KC2, VC2, O2[t], nh, nkv, hd, rdim,
                lay, 1e-6, scale)
check("attnKV_rot4 cache K", KC1[:T].astype(np.int32), KC2[:T].astype(np.int32))
check("attnKV_rot4 cache V", VC1[:T].astype(np.int32), VC2[:T].astype(np.int32))
check("attn_rows_rot4T dense", O1, O2, 2e-5)

# ---- rep=16 (Flash-Next: 32 q heads, 2 kv heads) ----
nh2 = 32
qg2 = cp.asarray(rng.standard_normal((T, nh2, 2 * hd)).astype(np.float32) * 0.2)
kk2 = cp.asarray(rng.standard_normal((T, nkv, hd)).astype(np.float32) * 0.2)
vv2 = cp.asarray(rng.standard_normal((T, nkv, hd)).astype(np.float32) * 0.2)
KC3 = cp.zeros((64, nkv, rb), cp.uint8); VC3 = cp.zeros_like(KC3)
KC4 = cp.zeros_like(KC3); VC4 = cp.zeros_like(KC3)
O3 = cp.zeros((T, nh2, hd), cp.float32); O4 = cp.zeros_like(O3)
posd[...] = 0
K.attnKV_rot4(kk2, vv2, kn, invf, posd, KC3, VC3, nkv, hd, rdim, lay, 1e-6, T, 64)
K.attn_rows_rot4T(qg2, kk2, vv2, qn, kn, invf, posd, KC3, VC3, cp.zeros((T, 4), cp.int32),
                  cp.zeros(T, cp.int32), O3, nh2, nkv, hd, rdim, lay, T, 4, 1e-6, scale)
for t in range(T):
    posd[...] = t
    K.attn_rot4(qg2[t], kk2[t], vv2[t], qn, kn, invf, posd, KC4, VC4, O4[t], nh2, nkv, hd, rdim,
                lay, 1e-6, scale)
check("attn_rows_rot4T rep=16", O3, O4, 2e-5)

# ---- rot4 attention, QSA rows path ----
P = 260
KC1 = cp.zeros((P + 8, nkv, rb), cp.uint8); VC1 = cp.zeros_like(KC1)
KC2 = cp.zeros_like(KC1); VC2 = cp.zeros_like(KC2)
kall = cp.asarray(rng.standard_normal((P, nkv, hd)).astype(np.float32) * 0.2)
vall = cp.asarray(rng.standard_normal((P, nkv, hd)).astype(np.float32) * 0.2)
posd[...] = 0
K.attnKV_rot4(kall, vall, kn, invf, posd, KC1, VC1, nkv, hd, rdim, lay, 1e-6, P, P + 8)
posd[...] = 250
TC = 3
qg2 = cp.asarray(rng.standard_normal((TC, nh, 2 * hd)).astype(np.float32) * 0.2)
kk2 = kall[250:250 + TC].copy(); vv2 = vall[250:250 + TC].copy()
O1 = cp.zeros((TC, nh, hd), cp.float32)
rows_host = np.zeros((TC, 300), np.int32); nr = np.zeros(TC, np.int32)
for i in range(TC):
    p = 250 + i
    rs = set(list(range(0, 40, 2)) + list(range(96, 128)) + [200, 201, 240]) | set(range(248, p))
    if i == 1:
        rs.add(p)                     # the self token: the kernel must skip it (exact diagonal)
    rs = np.array(sorted(rs))
    rows_host[i, :len(rs)] = rs; nr[i] = len(rs)
KR = cp.asarray(rows_host); NR = cp.asarray(nr)
K.attn_rows_rot4T(qg2, kk2, vv2, qn, kn, invf, cp.asarray(np.array([250], np.int32)), KC1, VC1,
                  KR, NR, O1, nh, nkv, hd, rdim, lay, TC, 300, 1e-6, scale)
O2 = cp.zeros_like(O1)
KC2 = KC1.copy(); VC2 = VC1.copy()
for i in range(TC):
    p = 250 + i
    posd[...] = p
    rs = np.array(sorted(set(list(range(0, 40, 2)) + list(range(96, 128)) + [200, 201, 240]) | set(range(248, p))))
    RB = cp.asarray(rs.astype(np.int32))
    K.attn_rows_rot4(qg2[i], kk2[i], vv2[i], qn, kn, invf, posd, KC2, VC2, RB, len(rs), O2[i],
                     nh, nkv, hd, rdim, lay, 1e-6, scale)
check("rows_rot4T qsa", O1, O2, 2e-5)
for i in range(TC):
    p = 250 + i
    check("rows cache %d" % p, KC1[p].astype(np.int32), KC2[p].astype(np.int32))

print("ALL OK" if ok else "FAILURES", flush=True)
sys.exit(0 if ok else 1)
