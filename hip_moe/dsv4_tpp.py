"""DeepSeek-V4 K160 CPU speculative decode: MTP drafts + one batched verify pass.

The MTP (deepseek4-dspark) drafts K tokens at 0.07 s/step; the target then verifies
[token, d1..dK] in ONE batched forward (dsv4_mv_batch: one weight load for K+1 rows),
and the accepted prefix is committed. Greedy acceptance is exact: the emitted stream
equals serial greedy decoding (the test checks this token by token).

Per round: draft K (MTP) -> verify K+1 (target) -> accept a -> commit [token, d] +
one free token. The target's compressor state is snapshotted before the verify and
replayed for the committed prefix (so ratio-4/128 rows match serial).

Run:
    python hip_moe/dsv4_tpp.py --prompt "The history of the Roman Empire" --tokens 24 --k 5
"""
import argparse
import ctypes
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "hip_moe"))

import numpy as np
import torch

from kindi import deepseek4_ref as R
from kindi import qwen4exp_quant as Q
from test_deepseek4_cpu import CpuModel, pv
from dsv4_mtp import MTPModel

torch.set_grad_enabled(False)

PROF = {} if os.environ.get("KINDI_TPP_PROF") else None
def _pt(tag, t0):
    if PROF is not None:
        PROF[tag] = PROF.get(tag, 0.0) + time.perf_counter() - t0


def rmsnorm_b(x, w, eps):
    x = x.float()
    return w.float() * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps))


def hc_split_b(mixes, scale, base, hc, iters, eps):
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = (mixes[..., 2 * hc:] * scale[2] + base[2 * hc:]).reshape(*mixes.shape[:-1], hc, hc)
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def rope_b(x, fc, pos0, inverse=False):
    n = x.shape[0]
    f = fc[pos0:pos0 + n]
    if inverse:
        f = f.conj()
    c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    shp = (n,) + (1,) * (c.dim() - 2) + (c.shape[-1],)
    return torch.view_as_real(c * f.reshape(shp)).flatten(-2)


class TppModel(CpuModel):
    def __init__(self, path, mtp_path, xstore_gb=28.0, verbose=True):
        super().__init__(path, xstore_gb=xstore_gb, verbose=verbose)
        self.mtp = MTPModel(self, mtp_path, verbose=verbose)
        self._bb = {}
        self._snap = {}
        self._comp = {}

    # ------------------------------------------------------- batch matvec ---
    def q8b(self, xrows):
        x = np.ascontiguousarray(xrows, np.float32)
        n, cols = x.shape
        key = (n, cols)
        if key not in self._bb:
            self._bb[key] = (np.empty(n * cols, np.int8), np.empty(n * cols // 32, np.float32))
        q, s = self._bb[key]
        self.lib.dsv4_q8_rows(pv(x), n, cols, pv(q), pv(s))
        return q, s

    def mvb_ptr(self, ty, ptr, rows, cols, xrows):
        _t = time.perf_counter() if PROF is not None else 0.0
        if PROF is not None:
            self._mv_n = getattr(self, "_mv_n", 0) + 1
        x = np.ascontiguousarray(xrows, np.float32)
        n = x.shape[0]
        y = np.zeros(n * rows, np.float32)
        if ty in (8, 10, 16):
            q, s = self.q8b(x)
            self.lib.dsv4_mv_batch(ty, ctypes.c_void_p(ptr), rows, cols, pv(q), pv(s), None, n, pv(y))
        else:
            self.lib.dsv4_mv_batch(ty, ctypes.c_void_p(ptr), rows, cols, None, None, pv(x), n, pv(y))
        if PROF is not None: _pt("mvb", _t)
        return torch.from_numpy(y.reshape(n, rows))

    def mvb(self, name, xrows, off=0, rows=None, cols=None):
        ne, ty, toff = self.W.t[name]
        rows = int(rows if rows is not None else ne[1])
        cols = int(cols if cols is not None else ne[0])
        ptr = self.xs.base + self.W.g.data_start + toff + off
        return self.mvb_ptr(ty, ptr, rows, cols, xrows)

    def cmvb(self, ty, ptr, rows, cols, xrows):
        return self.mvb_ptr(ty, ptr, rows, cols, xrows)

    def xs_acq(self, l, ids):
        n = len(ids)
        a = (ctypes.c_int * n)(*ids)
        p = (ctypes.c_void_p * (3 * n))()
        self.xs.lib.xs_acquire(l, n, a, ctypes.cast(p, ctypes.POINTER(ctypes.c_void_p)))
        return [int(p[i]) for i in range(3 * n)], a

    def xs_rel(self, l, a):
        self.xs.lib.xs_release(l, len(a), a)

    # ---------------------------------------------------------- batch math ---
    def _hc_pre_b(self, h, a, l, which):
        _th = time.perf_counter() if PROF is not None else 0.0
        c = self.c
        n = h.shape[0]
        flat = h.reshape(n, -1)
        rsqrt = torch.rsqrt(flat.float().square().mean(1, keepdim=True) + c["rms_eps"])
        mixes = self.mvb("blk.%d.hc_%s_fn.weight" % (l, which), flat.numpy()) * rsqrt
        pre, post, comb = hc_split_b(
            mixes, self._attrs(l)["hc_%s_scale" % which], self._attrs(l)["hc_%s_base" % which],
            self.hc, c["sinkhorn"], c["hc_eps"])
        out = (pre.unsqueeze(-1) * h.float()).sum(1)
        if PROF is not None: _pt("hc", _th)
        return out, post, comb

    def _attn_b(self, x, a, l, pos0):
        c = self.c
        n = x.shape[0]
        hd, rd, H = c["head_dim"], c["qk_rope"], c["n_head"]
        eps = c["rms_eps"]
        p = "blk.%d." % l
        fc = self.fc_comp if a["ratio"] else self.fc_plain
        xn = x.numpy()
        qr = rmsnorm_b(self.mvb(p + "attn_q_a.weight", xn), a["q_norm"], eps)
        q = self.mvb(p + "attn_q_b.weight", qr.numpy()).reshape(n, H, hd)
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
        q = torch.cat([q[:, :, :hd - rd], rope_b(q[:, :, hd - rd:], fc, pos0)], dim=-1)
        kv = rmsnorm_b(self.mvb(p + "attn_kv.weight", xn), a["kv_norm"], eps)
        kv = torch.cat([kv[:, :hd - rd], rope_b(kv[:, hd - rd:], fc, pos0)], dim=-1)
        cache, cs, nc = self.caches[l]
        win = c["window"]
        ck = csc = None
        if a["ratio"]:
            ck = self.mvb(p + "attn_compressor_kv.weight", xn)
            csc = self.mvb(p + "attn_compressor_gate.weight", xn)
            self._comp[l] = (ck.numpy().copy(), csc.numpy().copy())
        outs = []
        _ta = time.perf_counter() if PROF is not None else 0.0
        for j in range(n):
            pos = pos0 + j
            cache[pos % win] = kv[j]
            if a["ratio"]:
                _tc = time.perf_counter() if PROF is not None else 0.0
                pooled = R.compress_step(cs, ck[j], csc[j], a["c_ape"], pos)
                if PROF is not None: _pt("compress", _tc)
                if pooled is not None:
                    pooled = R.rmsnorm(pooled, a["c_norm"], eps)
                    pooled = torch.cat([pooled[:hd - rd],
                                        R.apply_rope(pooled[hd - rd:], fc[pos + 1 - a["ratio"]])], dim=-1)
                    cache[win + nc[0]] = pooled
                    nc[0] += 1
            nidx = min(pos + 1, win)
            idxs = [(pos - k) % win for k in range(nidx)] + [-1] * (win - nidx)
            idxs += [win + i for i in range(nc[0])]
            o = self.sparse_attn_fast(q[j], cache, a["sink"], torch.tensor(idxs, dtype=torch.long),
                                      hd ** -0.5)
            outs.append(torch.cat([o[:, :hd - rd],
                                   R.apply_rope(o[:, hd - rd:], fc[pos], inverse=True)], dim=-1))
        if PROF is not None: _pt("attn_tok", _ta)
        o = torch.stack(outs).numpy()
        g, gr = c["o_groups"], c["o_lora"]
        gw = H * hd // g
        wty = self.W.t[p + "attn_output_a.weight"][1]
        rb = Q.nbytes(wty, gw)
        og = o.reshape(n, g, gw)
        oa = []
        for gi in range(g):
            oa.append(self.mvb(p + "attn_output_a.weight", np.ascontiguousarray(og[:, gi, :]),
                               off=gi * gr * rb, rows=gr, cols=gw))
        oa = torch.cat(oa, dim=1)
        return self.mvb(p + "attn_output_b.weight", oa.numpy())

    def _ffn_b(self, x, a, l, ids):
        c = self.c
        n, fd, nt = c["hidden"], c["ff_exp"], c["topk"]
        p = "blk.%d." % l
        xn = x.numpy()
        logits = self.mvb(p + "ffn_gate_inp.weight", xn)
        routes = []
        for j in range(len(ids)):
            w, idx = R.route(torch.from_numpy(np.ascontiguousarray(logits[j:j + 1].numpy())),
                             a["gate_bias"], a["tid2eid"], torch.tensor([ids[j]]),
                             nt, c["route_scale"])
            routes.append(([int(e) for e in idx[0]], [float(v) for v in w[0]]))
        groups = {}
        for j, (eids, ws) in enumerate(routes):
            for e, w in zip(eids, ws):
                groups.setdefault(e, []).append((j, w))
        y = torch.zeros(len(ids), n)
        tyg = self.W.t[p + "ffn_gate_exps.weight"][1]
        tyd = self.W.t[p + "ffn_down_exps.weight"][1]
        sl = sorted(groups)
        _te = time.perf_counter() if PROF is not None else 0.0
        ptrs, idbuf = self.xs_acq(l, sl)
        for k, e in enumerate(sl):
            items = groups[e]
            rows = [j for j, _ in items]
            xg = np.ascontiguousarray(xn[rows])
            g_ = self.cmvb(tyg, ptrs[3 * k], fd, n, xg)
            u_ = self.cmvb(tyg, ptrs[3 * k + 1], fd, n, xg)
            he = R.swiglu(g_, u_, c["swiglu"])
            dwn = self.cmvb(tyd, ptrs[3 * k + 2], n, fd, he.numpy())
            for i, (j, w) in enumerate(items):
                y[j] = y[j] + w * dwn[i]
        self.xs_rel(l, idbuf)
        if PROF is not None: _pt("ffn_exp", _te)
        gs = self.mvb(p + "ffn_gate_shexp.weight", xn)
        us = self.mvb(p + "ffn_up_shexp.weight", xn)
        return y + self.mvb(p + "ffn_down_shexp.weight", R.swiglu(gs, us, c["swiglu"]).numpy())

    # ------------------------------------------------------- batch forward ---
    def forward_batch(self, ids, pos0):
        c = self.c
        n = len(ids)
        eps = c["rms_eps"]
        h = torch.stack([self.W.embed(int(t)) for t in ids]).repeat(1, self.hc)
        h = h.reshape(n, self.hc, c["hidden"])
        self._snap = {}
        self._comp = {}
        self._wsnap = {}
        for l in range(c["n_layer"]):
            a = self._attrs(l)
            if l not in self.caches:
                cap = (self.maxpos // a["ratio"] + 16) if a["ratio"] else 0
                self.caches[l] = (torch.zeros(c["window"] + cap, c["head_dim"]),
                                  R.CompressorState(a["ratio"], c["head_dim"]) if a["ratio"] else None,
                                  [0])
            # the raw window ring is overwritten for every token of the batch; a
            # rejected block must restore it or later tokens read stale rows
            cache = self.caches[l][0]
            rows = [((pos0 + j) % c["window"]) for j in range(n)]
            self._wsnap[l] = (rows, cache[rows].clone())
            if a["ratio"]:
                cache, cs, nc = self.caches[l]
                self._snap[l] = (cs.kv.clone(), cs.score.clone(), nc[0])
            x, post, comb = self._hc_pre_b(h, a, l, "attn")
            x = rmsnorm_b(x, a["norm"], eps)
            o = self._attn_b(x, a, l, pos0)
            h = R.hc_post(o, h, post, comb, self.hc)
            residual = h
            x, post, comb = self._hc_pre_b(h, a, l, "ffn")
            x = rmsnorm_b(x, a["ffn_norm"], eps)
            x = self._ffn_b(x, a, l, ids)
            h = R.hc_post(x, residual, post, comb, self.hc)
        self.last_h = h
        fn = self.W.dense("output_hc_fn.weight", torch.float32)
        fs = self.W.dense("output_hc_scale.weight", torch.float32)
        fb = self.W.dense("output_hc_base.weight", torch.float32)
        flat = h.reshape(n, -1)
        rsqrt = torch.rsqrt(flat.float().square().mean(1, keepdim=True) + eps)
        mixes = self.mvb("output_hc_fn.weight", flat.numpy()) * rsqrt
        pre = torch.sigmoid(mixes * fs[0] + fb) + c["hc_eps"]
        x = (pre.unsqueeze(-1) * h.float()).sum(1)
        x = rmsnorm_b(x, self.W.dense("output_norm.weight", torch.float32), eps)
        return self.mvb("output.weight", x.numpy()), h

    def rollback_compressor(self, pos0, ncommit):
        c = self.c
        hd, rd = c["head_dim"], c["qk_rope"]
        for l, (rows, vals) in self._wsnap.items():
            # only the rejected tail is undone: the committed prefix's rows are
            # exactly what a serial run would have written
            self.caches[l][0][rows[ncommit:]] = vals[ncommit:]
        for l, (kv0, sc0, nc0) in self._snap.items():
            cache, cs, nc = self.caches[l]
            cs.kv.copy_(kv0)
            cs.score.copy_(sc0)
            nc[0] = nc0
            a = self._attrs(l)
            ck, csc = self._comp[l]
            for j in range(ncommit):
                pooled = R.compress_step(cs, torch.from_numpy(ck[j]), torch.from_numpy(csc[j]),
                                         a["c_ape"], pos0 + j)
                if pooled is not None:
                    pooled = R.rmsnorm(pooled, a["c_norm"], c["rms_eps"])
                    pooled = torch.cat([pooled[:hd - rd],
                                        R.apply_rope(pooled[hd - rd:],
                                                     self.fc_comp[pos0 + j + 1 - a["ratio"]])], dim=-1)
                    cache[c["window"] + nc[0]] = pooled
                    nc[0] += 1

    # ------------------------------------------------------------- decode ---
    def reset(self):
        self.caches = {}
        self.mtp.cache.zero_()
        self.pos = 0

    def prefill(self, ids):
        hprev = torch.zeros(self.hc, self.c["hidden"])
        lg = None
        for i, t in enumerate(ids):
            self.pos = i
            lg = self.forward([int(t)])
            h = self.last_h.clone()
            self.mtp.forward(int(t), i, hprev)
            hprev = h
        return lg, hprev

    def speculate(self, out, n_new, k, next_tok, h_last, pos0):
        stats = dict(rounds=0, accepted=0, drafts=0)
        t_mtp = t_ver = 0.0
        while len(out) < n_new:
            t0 = time.perf_counter()
            h = h_last
            tok = next_tok
            drafts = []
            for i in range(k):
                lg, x = self.mtp.forward(tok, pos0 + i, h)
                tok = int(torch.argmax(lg))
                drafts.append(tok)
                h = x
            t_mtp += time.perf_counter() - t0
            t1 = time.perf_counter()
            logits, hs = self.forward_batch([next_tok] + drafts, pos0)
            a = 0
            while a < k and int(torch.argmax(logits[a])) == drafts[a]:
                a += 1
            extra = int(torch.argmax(logits[a]))
            t_ver += time.perf_counter() - t1
            self.rollback_compressor(pos0, 1 + a)
            t2 = time.perf_counter()
            for j in range(1, 1 + a):
                self.mtp.forward(drafts[j - 1], pos0 + j, hs[j - 1])
            t_mtp += time.perf_counter() - t2
            out.extend(drafts[:a])
            out.append(extra)
            stats["rounds"] += 1
            stats["accepted"] += a
            stats["drafts"] += k
            next_tok = extra
            h_last = hs[a]
            pos0 += 1 + a
        return out[:n_new], stats, t_mtp, t_ver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--mtp", default=os.environ.get(
        "KINDI_DSV4_MTP",
        r"E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf"))
    ap.add_argument("--prompt", default="The history of the Roman Empire spans more than a thousand years.")
    ap.add_argument("--ids", default="")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--xs", type=float, default=28.0)
    ap.add_argument("--no-serial", action="store_true")
    a = ap.parse_args()

    from kindi.dsv4_tokenizer import Tokenizer
    tokr = Tokenizer(a.model)
    prompt = [int(x) for x in a.ids.split(",")] if a.ids else tokr.encode(a.prompt, bos=True)
    print("prompt %d tokens: %s" % (len(prompt), tokr.decode(prompt)[:120].replace("\n", " ")), flush=True)

    m = TppModel(a.model, a.mtp, xstore_gb=a.xs)

    # ---- serial baseline
    serial = []
    if not a.no_serial:
        t0 = time.perf_counter()
        lg, hprev = m.prefill(prompt)
        nxt = int(torch.argmax(lg))
        serial.append(nxt)
        pos = len(prompt)
        t_pre = time.perf_counter() - t0
        t1 = time.perf_counter()
        while len(serial) < a.tokens:
            m.pos = pos
            lg = m.forward([nxt])
            nxt = int(torch.argmax(lg))
            serial.append(nxt)
            pos += 1
        t_ser = time.perf_counter() - t1
        print("serial: prefill %.1f s, %d tokens in %.1f s = %.2f tok/s" % (
            t_pre, len(serial), t_ser, len(serial) / t_ser), flush=True)

    # ---- speculative
    m.reset()
    t0 = time.perf_counter()
    lg, hprev = m.prefill(prompt)
    nxt = int(torch.argmax(lg))
    out = [nxt]
    t_pre = time.perf_counter() - t0
    t1 = time.perf_counter()
    out, stats, t_mtp, t_ver = m.speculate(out, a.tokens, a.k, nxt, hprev, len(prompt))
    t_spec = time.perf_counter() - t1
    acc = stats["accepted"]
    rounds = stats["rounds"]
    print("spec:   prefill %.1f s, %d tokens in %.1f s = %.2f tok/s  (%d rounds, %.2f accepted/round, %.1f%% of drafts)" % (
        t_pre, len(out), t_spec, len(out) / t_spec, rounds, acc / max(rounds, 1),
        100.0 * acc / max(stats["drafts"], 1)), flush=True)
    print("        verify %.2f s/round, mtp %.2f s/round, %.2f tokens/round" % (
        t_ver / max(rounds, 1), t_mtp / max(rounds, 1), len(out) / max(rounds, 1)), flush=True)
    if serial:
        same = out[:len(serial)] == serial[:len(out)]
        print("        greedy stream identical to serial: %s" % same, flush=True)
        print("        serial: %s" % serial, flush=True)
        print("        spec:   %s" % out, flush=True)
    print("        text: %s" % tokr.decode(out)[:200].replace("\n", " "), flush=True)
    if m.xs is not None:
        m.xs.close()
    m.mtp.close()
    m.W.close()


if __name__ == "__main__":
    main()
