"""Numpy references for the Arc attention and Gated DeltaNet kernels (float64; the kernel tests in ktest.py compare
the card against these, and tests/test_arc_ref.py checks these against plain formulas on the CPU).

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import numpy as np


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def attn(Qr, Kc, Vc, gate, pos0, scale):
    """gated causal attention of T new rows at positions pos0 .. pos0 + T - 1.
    Qr [T, NH, HD] (normed, rotated queries), Kc / Vc [>= pos0 + T, NKV, HD] (the cache, new rows included),
    gate [T, NH, HD]. Returns O [T, NH * HD] = softmax(q K^T * scale) V * sigmoid(gate); query head h reads KV head
    h // (NH // NKV)."""
    T, NH, HD = Qr.shape
    NKV = Kc.shape[1]
    rep = NH // NKV
    dt = np.float64 if Kc.dtype == np.float64 else np.float32       # fp16 caches: fp32 sums (one conversion per call)
    K, V = Kc[:pos0 + T].astype(dt), Vc[:pos0 + T].astype(dt)
    O = np.empty((T, NH, HD))
    for t in range(T):
        n = pos0 + t + 1
        for h in range(NH):
            g = h // rep
            s = (K[:n, g] @ Qr[t, h].astype(dt)).astype(np.float64) * scale
            p = np.exp(s - s.max())
            O[t, h] = (p / p.sum()).astype(dt) @ V[:n, g]
    return (O * sig(gate.astype(np.float64))).reshape(T, NH * HD)


def gdn(X, NK, NV, DK, DV, b, a, ssm_a, dtb, S0):
    """the Gated DeltaNet recurrence before its output norm, token by token.
    X [T, 2 NK DK + NV DV] = q | k | v (after the conv), b / a [T, NV] (beta and alpha inputs), S0 [NV, DK, DV].
    V head h reads QK head h % NK. Returns (Oraw [T, NV, DV], S [NV, DK, DV], Sh [T, NV, DK, DV])."""
    T = X.shape[0]
    X = X.astype(np.float64)
    S = S0.astype(np.float64).copy()
    O = np.empty((T, NV, DV))
    Sh = np.empty((T, NV, DK, DV))
    for t in range(T):
        q = X[t, :NK * DK].reshape(NK, DK)
        k = X[t, NK * DK:2 * NK * DK].reshape(NK, DK)
        v = X[t, 2 * NK * DK:].reshape(NV, DV)
        q = q / np.sqrt((q * q).sum(1, keepdims=True) + 1e-6) / np.sqrt(DK)
        k = k / np.sqrt((k * k).sum(1, keepdims=True) + 1e-6)
        beta = sig(b[t].astype(np.float64))
        ax = a[t].astype(np.float64) + dtb
        eg = np.exp(ssm_a * np.where(ax > 20, ax, np.log1p(np.exp(np.minimum(ax, 20)))))
        for h in range(NV):
            kh, qh = k[h % NK], q[h % NK]
            S[h] *= eg[h]
            mem = kh @ S[h]                              # [DV]
            S[h] += np.outer(kh, (v[h] - mem) * beta[h])
            O[t, h] = qh @ S[h]
        Sh[t] = S
    return O, S, Sh


def gdn_norm(Oraw, z, nw, eps):
    """o * rsqrt(mean(o^2) + eps) * nw * silu(z), per (token, V head); Oraw / z [T, NV, DV] -> [T, NV * DV]"""
    o = Oraw.astype(np.float64)
    r = 1.0 / np.sqrt((o * o).mean(-1, keepdims=True) + eps)
    z = z.astype(np.float64)
    return (o * r * nw * z * sig(z)).reshape(o.shape[0], -1)


def kv_bytes(ctx, n_attn, NKV, HD):
    """fp16 K and V cache of n_attn attention layers at ctx positions"""
    return 2 * 2 * ctx * NKV * HD * n_attn
