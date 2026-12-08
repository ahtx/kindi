"""Inkling 2 Mini (GGUF inkling2_loop) in numpy fp32: the reference of the Arc port (kindi/arc/inkling.py). One call
runs a whole token sequence from position 0 (no caches: the sliding window of 1,024 covers the test sequences),
with the weights dequantized to fp32 and fp32 activations. The math is the one of Kindi's CPU engine
(kindi/inkling2_cpu.c run_forward_internal / run_layer):

  embedding (Q8_0 rows, rms norm) -> layers 0-5 -> layers 6-17 three times (passes 2 and 3 get a message: a mix of
  the previous pass's blocks and output, applied to each projection input by a gated low-rank controller) ->
  layers 18-23 -> a mix of the blocks -> rms norm -> Q8_0 head (200,058 rows) -> 30 tanh(l / 30).

  A layer: mixes (softmax-weighted sums of the rms-normed block outputs and the current rows) give the attention
  inputs; Q / K / V / gate / relative-position projections; per-head sinks; short causal convolutions (4 taps; K / V
  of the full-attention layers with input-dependent taps); clips of Q, K and R, rms-normed V heads; on full-attention
  layers a log-length scale of Q and R; attention with a learned relative-position bias over distances 0 .. 1,023
  (sliding window 1,024 on 5 of every 6 layers) and an implicit sink logit 0; sigmoid output gate; output product;
  post convolution; the residual (every 6th layer starts a new block); then the FFN mix, router (sigmoid + bias, top
  8, weights renormalized x 8), the experts (SiTU activation), post convolution and residual.

python -m kindi.arc.inkling_ref MODEL.gguf [--cases N] [--tie 0.35]
  (the teacher-forced gate against kindi/reference-inkling2-mini.json)

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import json
import mmap
import os
import sys
import time

import numpy as np

from kindi.gguf import GGUF

F32, Q8_0, Q5_K, BF16, NVFP4 = 0, 8, 13, 30, 40
D, FF, NH, NKV, HD, NREL, RELEXT, SWA = 2304, 1152, 24, 8, 128, 16, 1024, 1024
QDIM, GQA, NE, NU = NH * HD, NKV * HD, 128, 8
NL, CORE0, CORE1, NPASS, BLOCK = 24, 6, 18, 3, 6
EPS, EXPS, BETA, LBETA, QKCLIP, RELCLIP = 1e-6, 8.0, 4.0, 25.0, 22.627416610717773, 8.0
LOGFLOOR, LOGALPHA, CAP, VU = 8192.0, 0.1, 30.0, 200058
FP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float32)


def _ue4m3():
    t = np.zeros(256, np.float32)
    for x in range(256):
        if x in (0, 0x7F):
            continue
        e, m = (x >> 3) & 15, x & 7
        v = np.ldexp(float(m), -9) if e == 0 else np.ldexp(1.0 + m * 0.125, e - 7)
        t[x] = v * 0.5
    return t


UE4M3 = _ue4m3()
REF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reference-inkling2-mini.json")


def nbytes(ty, n):
    return {F32: 4 * n, BF16: 2 * n, Q8_0: n // 32 * 34, Q5_K: n // 256 * 176, NVFP4: n // 64 * 36}[ty]


def deq(ty, raw, n):
    """fp32 [n] from the file bytes of type ty"""
    b = np.frombuffer(raw, np.uint8)
    if ty == F32:
        return b.view(np.float32).copy()
    if ty == BF16:
        return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    if ty == Q8_0:
        b = b.reshape(-1, 34)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        return (d * b[:, 2:].view(np.int8).astype(np.float32)).reshape(-1)
    if ty == NVFP4:
        b = b.reshape(-1, 36)
        sc = UE4M3[b[:, :4]]                                       # [nb, 4]
        q = b[:, 4:].reshape(-1, 4, 8)
        v = np.concatenate([FP4[q & 15], FP4[q >> 4]], axis=2)    # [nb, 4, 16]: k, k + 8
        return (v * sc[:, :, None]).reshape(-1)
    if ty == Q5_K:
        b = b.reshape(-1, 176)
        d = b[:, 0:2].copy().view(np.float16).astype(np.float32)[:, 0]
        dm = b[:, 2:4].copy().view(np.float16).astype(np.float32)[:, 0]
        q = b[:, 4:16].astype(np.int32)
        sc = np.empty((len(b), 8), np.int32)
        mn = np.empty((len(b), 8), np.int32)
        for j in range(8):
            if j < 4:
                sc[:, j], mn[:, j] = q[:, j] & 63, q[:, j + 4] & 63
            else:
                sc[:, j] = (q[:, j + 4] & 15) | ((q[:, j - 4] >> 6) << 4)
                mn[:, j] = (q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)
        qh = b[:, 16:48].astype(np.int32)
        qs = b[:, 48:176].reshape(-1, 4, 32).astype(np.int32)
        out = np.empty((len(b), 8, 32), np.float32)
        for g in range(4):
            lo = (qs[:, g] & 15) + (((qh >> (2 * g)) & 1) << 4)
            hi = (qs[:, g] >> 4) + (((qh >> (2 * g + 1)) & 1) << 4)
            out[:, 2 * g] = d[:, None] * sc[:, 2 * g, None] * lo - dm[:, None] * mn[:, 2 * g, None]
            out[:, 2 * g + 1] = d[:, None] * sc[:, 2 * g + 1, None] * hi - dm[:, None] * mn[:, 2 * g + 1, None]
        return out.reshape(-1)
    raise ValueError("type %d" % ty)


def rms(x, w=None):
    r = 1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    return x * r * w if w is not None else x * r


def situ(g, u):
    return BETA * np.tanh(g / BETA) / (1.0 + np.exp(-g)) * (LBETA * np.tanh(u / LBETA))


def mix(blks, cur, query):
    """[T, nq, D]: per token and query, softmax over the rms-normed blocks and current rows of their dot with the
    query / sqrt(D), and the weighted sum of those normed rows"""
    S = np.stack([rms(b) for b in blks] + [rms(cur)], 1)               # [T, ns, D]
    sc = np.einsum("tsd,qd->tqs", S, query) / np.sqrt(D)
    sc = np.exp(sc - sc.max(-1, keepdims=True))
    sc /= sc.sum(-1, keepdims=True)
    return np.einsum("tqs,tsd->tqd", sc, S)


def clip(v, scale, thr):
    """v [T, n, dim] (* scale [n, dim]), each vector scaled down to norm thr when longer"""
    if scale is not None:
        v = v * scale
    n = np.sqrt((v * v).sum(-1, keepdims=True)) + 1e-6
    return v * np.minimum(thr / n, 1.0)


def conv(x, w, hist, dyn=None):
    """causal 4-tap convolution of x [T, C] with the kept inputs hist [3, C] (updated); w [C, 4]; dyn [T, C / HD, 4]:
    input-dependent taps per head"""
    T, C = x.shape
    full = np.concatenate([hist, x])                                   # [3 + T, C]
    o = sum(full[j:j + T] * w[:, j] for j in range(4))
    if dyn is not None:
        dd = np.repeat(dyn, HD, axis=1)                                # [T, C, 4]
        o = o + sum(full[3 - j + np.arange(T)][:, :] * dd[:, :, j] for j in range(4))
    hist[:] = full[T:T + 3]
    return (x + o) * ((1.0 / 3.0) if dyn is not None else 1.0 / np.sqrt(5.0))


class Ref(object):
    def __init__(self, path):
        g = GGUF(path)
        self.fh = open(path, "rb")
        self.mm = mmap.mmap(self.fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.t = {n: (ne, ty, g.data_start + off) for n, ne, ty, off in g.tensors}
        self.cache = {}

    def raw(self, name):
        ne, ty, off = self.t[name]
        return self.mm[off:off + nbytes(ty, int(np.prod(ne)))]

    def get(self, name):
        """fp32, shape [rows, cols] for matrices (GGUF ne reversed), [n] for vectors; cached"""
        a = self.cache.get(name)
        if a is None:
            ne, ty, _ = self.t[name]
            a = deq(ty, self.raw(name), int(np.prod(ne))).reshape(tuple(ne[::-1]))
            if name.endswith("_exps.weight"):
                return a
            self.cache[name] = a
        return a

    def has(self, name):
        return name in self.t

    def expert(self, ip, kind, e):
        """expert e's gate | up [2 FF, D] or down [D, FF], fp32, with the expert scale (NVFP4)"""
        name = "blk.%d.ffn_%s_exps.weight" % (ip, kind)
        ne, ty, off = self.t[name]
        n = int(ne[0] * ne[1])
        eb = nbytes(ty, n)
        w = deq(ty, self.mm[off + e * eb:off + (e + 1) * eb], n).reshape(ne[1], ne[0])
        sname = "blk.%d.ffn_%s_exps.scale" % (ip, kind)
        if ty == NVFP4 and self.has(sname):
            w = w * self.get(sname)[e]
        return w

    # ---------------------------------------------------------------- forward
    def control(self, x, msg, ip, c):
        p = "blk.%d.loop_%s_ctrl_" % (ip, ("q", "k", "v", "ffn")[c])
        inp = np.concatenate([rms(x), rms(msg)], -1)                   # [T, 2D]
        g = inp @ self.get(p + "down.weight").T                        # [T, 64]
        gn, fg = g @ self.get(p + "gain.weight").T, g @ self.get(p + "forget.weight").T
        return (1 - np.tanh(fg)) * x + np.tanh(gn) * msg

    def layer(self, il, ip, cur, blks, hist, msg):
        p = "blk.%d." % ip
        T = cur.shape[0]
        swa = ip % BLOCK != 5
        inpsa = cur.copy()
        if self.has(p + "attn_res_query.weight"):
            q = self.get(p + "attn_res_query.weight").reshape(-1, D)
            m = mix(blks, cur, q)
            ins = [m[:, 0]] * 3 if swa else [m[:, 0], m[:, 1], m[:, 2]]
        else:
            ins = [cur] * 3
        if msg is not None:
            ins = [self.control(ins[c], msg[:, c], ip, c) for c in range(3)]
        if swa:
            ins = [rms(x, self.get(p + "attn_norm.weight")) for x in ins]
        else:
            ins = [rms(ins[0], self.get(p + "attn_q_inp_norm.weight")), rms(ins[1], self.get(p + "attn_k_inp_norm.weight")),
                   rms(ins[2], self.get(p + "attn_v_inp_norm.weight"))]
        x0, x1, x2 = ins
        Q = x0 @ self.get(p + "attn_q.weight").T
        K = x1 @ self.get(p + "attn_k.weight").T
        V = x2 @ self.get(p + "attn_v.weight").T
        G = x0 @ self.get(p + "attn_gate.weight").T
        R = x0 @ self.get(p + "attn_rel.weight").T
        sinks = x0 @ self.get(p + "attn_sink_proj.weight").T            # [T, NH]
        kd = vd = None
        if not swa:
            kd = (x1 @ self.get(p + "attn_k_conv_proj.weight").T).reshape(T, NKV, 4)
            vd = (x2 @ self.get(p + "attn_v_conv_proj.weight").T).reshape(T, NKV, 4)
        K = conv(K, self.get(p + "attn_k_conv.weight"), hist[il][0], kd)
        V = conv(V, self.get(p + "attn_v_conv.weight"), hist[il][1], vd)
        Q = clip(Q.reshape(T, NH, HD), self.get(p + "attn_q_clip.weight"), QKCLIP)
        K = clip(K.reshape(T, NKV, HD), None, QKCLIP)
        V = rms(V.reshape(T, NKV, HD))
        R = clip(R.reshape(T, NH, NREL), self.get(p + "attn_rel_clip.weight"), RELCLIP)
        pos = np.arange(T)
        if not swa:
            tau = 1.0 + LOGALPHA * np.log(np.maximum((pos + 1) / LOGFLOOR, 1.0))
            Q, R = Q * tau[:, None, None], R * tau[:, None, None]
        K = K.astype(np.float16).astype(np.float32)                    # the K / V cache is fp16
        V = V.astype(np.float16).astype(np.float32)
        rb = self.get(p + "attn_rel_bias.weight")                      # [RELEXT, NREL]
        dist = pos[:, None] - pos[None, :]                             # [Tq, Tk]
        mask = dist >= 0
        if swa:
            mask &= dist < SWA
        out = np.empty((T, NH, HD), np.float32)
        for h in range(NH):
            kh = h // (NH // NKV)
            tab = np.concatenate([R[:, h] @ rb.T, np.zeros((T, 1), np.float32)], 1) - sinks[:, h:h + 1]   # [T, RELEXT+1]
            s = Q[:, h] @ K[:, kh].T / np.sqrt(HD) + np.take_along_axis(tab, np.minimum(np.maximum(dist, 0), RELEXT), 1)
            s = np.where(mask, s, -np.inf)
            m = np.maximum(s.max(1, keepdims=True), 0.0)               # the implicit sink logit 0
            e = np.exp(s - m)
            out[:, h] = (e @ V[:, kh]) / (e.sum(1, keepdims=True) + np.exp(-m))
        o = (out.reshape(T, QDIM) / (1 + np.exp(-G))) @ self.get(p + "attn_output.weight").T
        o = conv(o, self.get(p + "attn_post_conv.weight"), hist[il][2])
        if ip % BLOCK == 0:
            blks.append(inpsa)
            cur = o
        else:
            cur = inpsa + o
        ffninp = cur
        x = mix(blks, cur, self.get(p + "ffn_res_query.weight").reshape(1, D))[:, 0]
        if msg is not None:
            x = self.control(x, msg[:, 3], ip, 3)
        x = rms(x, self.get(p + "ffn_norm.weight"))
        pr = 1.0 / (1.0 + np.exp(-(x @ self.get(p + "ffn_gate_inp.weight").T)))
        sc = pr + self.get(p + "exp_probs_b.bias")
        sel = np.argsort(-sc, axis=1, kind="stable")[:, :NU]
        w = np.take_along_axis(pr, sel, 1)
        w = w * (EXPS / (w.sum(1, keepdims=True) + 1e-20))
        y = np.zeros((T, D), np.float32)
        for e in np.unique(sel):
            tk, sl = np.nonzero(sel == e)
            gu = x[tk] @ self.expert(ip, "gate_up", e).T
            hh = situ(gu[:, :FF], gu[:, FF:])
            y[tk] += w[tk, sl][:, None] * (hh @ self.expert(ip, "down", e).T)
        y = conv(y, self.get(p + "ffn_post_conv.weight"), hist[il][3])
        return ffninp + y

    def logits(self, ids, tap=None):
        T = len(ids)
        emb = deq(Q8_0, b"".join(self.raw_row("token_embd.weight", i) for i in ids), T * D).reshape(T, D)
        cur = rms(emb, self.get("token_embd_norm.weight"))
        hist = {il: [np.zeros((3, GQA), np.float32), np.zeros((3, GQA), np.float32), np.zeros((3, D), np.float32),
                     np.zeros((3, D), np.float32)] for il in range(NL + (NPASS - 1) * (CORE1 - CORE0))}
        blks = []
        visit = 0

        def run(il, ip, cur, msg=None):
            nonlocal visit
            if tap:
                tap(visit, cur)
            visit += 1
            return self.layer(il, ip, cur, blks, hist, msg)
        for il in range(CORE0):
            cur = run(il, il, cur)
        pre, blks_pre = cur.copy(), [b.copy() for b in blks]
        for ps in range(NPASS):
            if ps == 0:
                for ip in range(CORE0, CORE1):
                    cur = run(ip, ip, cur)
                continue
            bank = [b.copy() for b in blks[len(blks_pre) + 1:]]
            bank_out = cur.copy()
            cur = pre.copy()
            blks[:] = [b.copy() for b in blks_pre]
            for ip in range(CORE0, CORE1):
                il = NL + (ps - 1) * (CORE1 - CORE0) + (ip - CORE0)
                msg = mix(bank, bank_out, self.get("blk.%d.loop_msg_query.weight" % ip).reshape(4, D))   # [T, 4, D]
                cur = run(il, ip, cur, msg)
        for il in range(CORE1, NL):
            cur = run(il, il, cur)
        x = rms(mix(blks, cur, self.get("output_res_query.weight").reshape(1, D))[:, 0], self.get("output_norm.weight"))
        if tap:
            tap(visit, x)
        W = self.head()
        lg = x @ W.T
        return CAP * np.tanh(lg / CAP)

    def raw_row(self, name, i):
        ne, ty, off = self.t[name]
        rb = nbytes(ty, ne[0])
        return self.mm[off + i * rb:off + (i + 1) * rb]

    def head(self):
        W = self.cache.get("_head")
        if W is None:
            ne, ty, off = self.t["output.weight"]
            W = self.cache["_head"] = deq(ty, self.mm[off:off + nbytes(ty, VU * ne[0])], VU * ne[0]).reshape(VU, ne[0])
        return W


def gate(model, refs, tie, log=print):
    """teacher-forced against the llama.cpp rows: each case's prompt ids + expected tokens in one pass"""
    agree = total = ties = 0
    misses = []
    for c in refs:
        ids, exp, gaps = c["ids"], c["expected"], c.get("gap") or []
        t0 = time.time()
        lg = model.logits(list(ids) + list(exp[:-1]))
        P = len(ids)
        for i, e in enumerate(exp):
            row = lg[P - 1 + i]
            top = int(row.argmax())
            total += 1
            if top == e:
                agree += 1
                continue
            a = np.partition(row, -2)[-2:]
            kg = float(a[1] - a[0])
            rg = gaps[i] if i < len(gaps) else None
            nt = (rg is not None and abs(rg) <= tie) or kg <= tie
            ties += nt
            misses.append({"case": c["name"], "pos": i, "ref": e, "kindi": top, "ref_gap": rg, "kindi_gap": kg,
                           "near_tie": bool(nt)})
        log("case %s (%d ids, %d expected): %.0f s, misses so far %d" % (c["name"], P, len(exp), time.time() - t0,
                                                                         len(misses)))
    ok = agree + ties == total
    log("GATE %s: %d / %d agree, %d near-tie misses, %d hard misses" % ("PASS" if ok else "FAIL", agree, total, ties,
                                                                       total - agree - ties))
    for m in misses:
        log("  miss %s" % m)
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--cases", type=int, default=0)
    ap.add_argument("--tie", type=float, default=0.35)
    ap.add_argument("--taps", default="", help="save the rows before every layer visit (and the head input) of the "
                    "first case here (.npy)")
    a = ap.parse_args(argv)
    m = Ref(a.model)
    cases = json.load(open(REF))["cases"]
    if a.cases:
        cases = cases[:a.cases]
    if a.taps:
        rows = []
        c = cases[0]
        m.logits(list(c["ids"]) + list(c["expected"][:-1]), tap=lambda v, x: rows.append(x.copy()))
        np.save(a.taps, np.stack(rows))
    return 0 if gate(m, cases, a.tie) else 1


if __name__ == "__main__":
    sys.exit(main())
