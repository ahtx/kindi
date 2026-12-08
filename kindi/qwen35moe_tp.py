"""Two-card tensor parallel decode for qwen35moe (Qwen3.6-35B-A3B, Ornith-1.5) with the CPU experts' mailbox pass.

1.0 K1: Ornith-1.5 on two 4 GB Quadro K1200s. One card + the CPU experts (KINDI_QXG_PASS=1) spends about 72 of its
85 ms a token in the dense products, so each card here runs every layer on half of it:

- Gated DeltaNet: half the key groups and half the value heads (attn_qkv rows as [q half | k half | v half], attn_gate,
  ssm_beta / ssm_alpha rows, the conv channels and the delta-rule state per head), its ssm_out columns;
- attention: half the query heads and half the K/V heads (attn_q / attn_k / attn_v rows, the K/V caches), its
  attn_output columns;
- the shared expert: half of its width (gate / up rows, down columns); the shared expert's gate and the norms on both;
- the routed experts: the router and the CPU experts' mailbox on card 0 only (no card experts);
- the output head: half its rows on each card (KINDI_QXG_HEAD2's split).

The column-split products give partial sums: two exchanges a layer (after attention or GDN, after the experts)
through mapped host memory (k_tp_xadd: out = hin + (p0 + p1) on both cards, the same bits). The prompt stays on card
0 (the one-card model); load() splits its state over the cards. KINDI_QXG_TP=1 with two cards (the model on the first).
"""
import ctypes
import os
import time

import numpy as np
import torch

from kindi import qwen4exp_gpu as G
from kindi import qwen4exp_quant as Q
from kindi.qwen35moe_ref import norm_name


def _p(t):
    return t.data_ptr()


def _runs(idx):
    """sorted indices -> [(start, end), ...] of their contiguous runs"""
    out = []
    for i in idx:
        if out and out[-1][1] == i:
            out[-1] = (out[-1][0], i + 1)
        else:
            out.append((i, i + 1))
    return out


class TPDecoder(object):
    def __init__(self, gm, lmax, d1):
        self.g, self.m, self.lmax = gm, gm.ref, lmax
        m = self.m
        self.d = [gm.devices[0], torch.device("cuda", int(d1))]
        if self.d[1] == self.d[0]:
            raise ValueError("KINDI_QXG_TP: the second card is the model's card")
        if gm.cpu is None or not hasattr(gm.cpu, "layer"):
            raise ValueError("KINDI_QXG_TP: needs the in-process CPU experts")
        if any(gm.hot_count[l] for l in range(m.L)):
            raise ValueError("KINDI_QXG_TP: card experts are not split (run with no hot experts)")
        self.nsel, self.H = m.n_used, G.H
        self.T = 0
        self.totals = {"steps": 0, "tokens": 0, "wall_s": 0.0, "cpu_s": 0.0, "picks": 0, "card_picks": 0}
        self.kvd = getattr(gm, "kv_dtype", torch.float32)
        self._shards()
        self._state()
        self._mailbox()
        self._exchange()
        self._warm()
        self._capture()

    # ------------------------------------------------------------------ the weights of each card
    def _w(self, name):
        return self.g.mat[name]

    def _rows(self, c, name, parts):
        """rows [(r0, r1), ...] of a quantized matrix on card c, in that order: a view on card 0 when one part, else
        a copy"""
        w, ty, rows, cols = self._w(name)
        rb = Q.nbytes(ty, cols)
        if len(parts) == 1 and c == 0:
            r0, r1 = parts[0]
            return (w[r0 * rb:r1 * rb], ty, r1 - r0, cols)
        t = torch.cat([w[r0 * rb:r1 * rb] for r0, r1 in parts]).to(self.d[c])
        return (t, ty, sum(r1 - r0 for r0, r1 in parts), cols)

    def _cols(self, c, name, parts):
        """columns [(c0, c1), ...] (whole blocks) of a quantized matrix, in that order: a copy on card c"""
        w, ty, rows, cols = self._w(name)
        per, bb = Q.BLOCK[ty]
        if any(c0 % per or c1 % per for c0, c1 in parts):
            raise ValueError("%s: columns %s are not whole %d-value blocks" % (name, parts, per))
        v = w.view(rows, cols // per, bb)
        a = torch.cat([v[:, c0 // per:c1 // per] for c0, c1 in parts], 1).contiguous().view(-1)
        return (a.to(self.d[c]), ty, rows, sum(c1 - c0 for c0, c1 in parts))

    def _reg(self, c, name, entry):
        self.g.mat["tp%d:%s" % (c, name)] = entry

    def _vec(self, name):
        return self.g.vec[name]

    def _shards(self):
        g, m = self.g, self.m
        nk, nv, dk = m.ssm_groups, m.ssm_heads, m.ssm_state
        self.v = [{}, {}]
        for l in range(m.L):
            p = "blk.%d." % l
            for c in range(2):
                dv = self.d[c]
                vv = self.v[c]
                for nm in ("attn_norm.weight", "post_attention_norm.weight"):
                    vv[p + nm] = self._vec(p + nm).to(dv)
                if (l + 1) % m.interval == 0:                       # attention
                    nh, nkv, hd = m.nh, m.nkv, m.hd
                    hq, hk = nh // 2, nkv // 2
                    self._reg(c, p + "attn_q.weight", self._rows(c, p + "attn_q.weight", [(c * hq * 2 * hd, (c + 1) * hq * 2 * hd)]))
                    self._reg(c, p + "attn_k.weight", self._rows(c, p + "attn_k.weight", [(c * hk * hd, (c + 1) * hk * hd)]))
                    self._reg(c, p + "attn_v.weight", self._rows(c, p + "attn_v.weight", [(c * hk * hd, (c + 1) * hk * hd)]))
                    self._reg(c, p + "attn_output.weight", self._cols(c, p + "attn_output.weight", [(c * hq * hd, (c + 1) * hq * hd)]))
                    for nm in ("attn_q_norm.weight", "attn_k_norm.weight"):
                        vv[p + nm] = self._vec(p + nm).to(dv)
                else:                                                # Gated DeltaNet
                    dvh = self._vec(p + "ssm_norm.weight").numel()
                    gk = nk // 2
                    # value head j reads key group j % nk (tiled): card c takes key groups [c gk, (c + 1) gk) and the
                    # value heads of those groups, in order (locally head j' then reads group j' % gk: the same)
                    vh = [j for j in range(nv) if (j % nk) // gk == c]
                    hr = _runs(vh)                                          # value-head ranges
                    qr = (c * gk * dk, (c + 1) * gk * dk)
                    kr = (nk * dk + qr[0], nk * dk + qr[1])
                    vr = [(2 * nk * dk + a * dvh, 2 * nk * dk + b * dvh) for a, b in hr]
                    zr = [(a * dvh, b * dvh) for a, b in hr]
                    self._reg(c, p + "attn_qkv.weight", self._rows(c, p + "attn_qkv.weight", [qr, kr] + vr))
                    self._reg(c, p + "attn_gate.weight", self._rows(c, p + "attn_gate.weight", zr))
                    self._reg(c, p + "ssm_beta.weight", self._rows(c, p + "ssm_beta.weight", hr))
                    self._reg(c, p + "ssm_alpha.weight", self._rows(c, p + "ssm_alpha.weight", hr))
                    self._reg(c, p + "ssm_out.weight", self._cols(c, p + "ssm_out.weight", zr))
                    cw = self._vec(p + "ssm_conv1d.weight")                 # [C, kw]
                    ch = [qr, kr] + vr
                    vv[p + "ssm_conv1d.weight"] = torch.cat([cw[a:b] for a, b in ch]).contiguous().to(dv)
                    hidx = torch.tensor(vh, device=self._vec(p + "ssm_a").device)
                    vv[p + "ssm_a"] = self._vec(p + "ssm_a")[hidx].contiguous().to(dv)
                    vv[p + "ssm_dt.bias"] = self._vec(p + "ssm_dt.bias")[hidx].contiguous().to(dv)
                    vv[p + "ssm_norm.weight"] = self._vec(p + "ssm_norm.weight").to(dv)
                    vv["_ch%d" % l], vv["_vh%d" % l] = ch, vh
                fs = self._w(p + "ffn_gate_shexp.weight")[2]
                hf = fs // 2
                self._reg(c, p + "ffn_gate_shexp.weight", self._rows(c, p + "ffn_gate_shexp.weight", [(c * hf, (c + 1) * hf)]))
                self._reg(c, p + "ffn_up_shexp.weight", self._rows(c, p + "ffn_up_shexp.weight", [(c * hf, (c + 1) * hf)]))
                self._reg(c, p + "ffn_down_shexp.weight", self._cols(c, p + "ffn_down_shexp.weight", [(c * hf, (c + 1) * hf)]))
                vv[p + "ffn_gate_inp_shexp.weight"] = self._vec(p + "ffn_gate_inp_shexp.weight").to(dv)
        for c in range(2):
            self.v[c]["output_norm.weight"] = self._vec(norm_name("output_hc")).to(self.d[c])
        w, ty, rows, cols = self._w("output.weight")
        r0 = (rows // 2 + 63) // 64 * 64
        self._reg(0, "output.weight", self._rows(0, "output.weight", [(0, r0)]))
        self._reg(1, "output.weight", self._rows(1, "output.weight", [(r0, rows)]))
        self.vocab, self.r0 = rows, r0

    # ------------------------------------------------------------------ the per-card state
    def _state(self):
        m, H = self.m, self.H
        self.S, self.conv, self.kc, self.vc = [{}, {}], [{}, {}], [{}, {}], [{}, {}]
        self.pos = [torch.zeros((), dtype=torch.long, device=d) for d in self.d]
        self.hin = [torch.zeros((1, H), device=d) for d in self.d]
        self.zero = [torch.zeros((1, H), device=d) for d in self.d]
        self.wr1 = [torch.ones(1, device=d) for d in self.d]
        for l in range(self.m.L):
            for c in range(2):
                dv = self.d[c]
                if (l + 1) % m.interval == 0:
                    hk = m.nkv // 2
                    if c == 0 and getattr(self.g, "kv_share", False):
                        # card 0's heads are the first of the model's shared caches (no copy, no load: 64K on 4 GB)
                        kb, vb = self.g.kv_buffers(l, self.lmax)
                        self.kc[c][l], self.vc[c][l] = kb[:self.lmax], vb[:self.lmax]
                    else:
                        self.kc[c][l] = torch.zeros((self.lmax, hk, m.hd), dtype=self.kvd, device=dv)
                        self.vc[c][l] = torch.zeros((self.lmax, hk, m.hd), dtype=self.kvd, device=dv)
                else:
                    p = "blk.%d." % l
                    dvh = self._vec(p + "ssm_norm.weight").numel()
                    C, kw = self.v[c][p + "ssm_conv1d.weight"].shape
                    self.S[c][l] = torch.zeros((m.ssm_heads // 2, m.ssm_state, dvh), device=dv)
                    self.conv[c][l] = torch.zeros((kw - 1, C), device=dv)
        d0 = self.d[0]
        self.idx = {l: torch.zeros(self.nsel, dtype=torch.int32, device=d0) for l in range(m.L)}
        self.top = {l: torch.zeros(self.nsel, device=d0) for l in range(m.L)}
        self.coldp = {l: torch.zeros((self.nsel, H), device=d0) for l in range(m.L)}
        self.hotp = torch.zeros((self.nsel, H), device=d0)
        self.slotmap = {l: torch.from_numpy(self.g.slot[l]).to(d0) for l in range(m.L)}
        self.x2 = {}

    def load(self, st):
        """the prompt's state (card 0, the whole model) split over the cards"""
        m = self.m
        T = st["pos"]
        if T + 1 > self.lmax:
            raise ValueError("the decode caches hold %d positions (KINDI_QXG_LMAX)" % self.lmax)
        for l in range(m.L):
            for c in range(2):
                dv = self.d[c]
                if (l + 1) % m.interval == 0:
                    hk = m.nkv // 2
                    if T and st["k"][l].data_ptr() == self.kc[c][l].data_ptr():
                        continue                             # (card 0's view of the shared caches)
                    self.kc[c][l].zero_(); self.vc[c][l].zero_()
                    self.kc[c][l][:T].copy_(st["k"][l][:T, c * hk:(c + 1) * hk])
                    self.vc[c][l][:T].copy_(st["v"][l][:T, c * hk:(c + 1) * hk])
                else:
                    ch, vh = self.v[c]["_ch%d" % l], self.v[c]["_vh%d" % l]
                    S = st["S"][l].reshape(m.ssm_heads, *self.S[c][l].shape[1:])
                    self.S[c][l].copy_(S[torch.tensor(vh, device=S.device)])
                    cs = st["conv"][l].reshape(-1, st["conv"][l].shape[-1])
                    self.conv[c][l].copy_(torch.cat([cs[:, a:b] for a, b in ch], 1))
        self.T = T

    # ------------------------------------------------------------------ the CPU experts' mailbox (card 0)
    def _mailbox(self):
        from kindi import qx_cpu
        g, m, H = self.g, self.m, self.H
        d0 = self.d[0]
        C = qx_cpu.lib()
        off = (ctypes.c_long * 4)()
        C.ma_box_layout(1, self.nsel, H * 4, H * 4, 1, off)
        self.box_off = list(off)
        self.box_h, self.box_d = G.lib().host_mapped(d0.index, self.box_off[3] * m.L)
        self.seq = [torch.zeros(1, dtype=torch.int32, device=d) for d in self.d]
        self.seq_h = 0
        self.ma_handles = np.array([g.cpu.layer[l] for l in range(m.L)], np.int32)
        self.ma_oncard = np.zeros((m.L, m.n_exp), np.uint8)
        self.ma_ctx = C.qx_ma_ctx_new(m.L, m.n_exp, self.nsel, self.ma_handles.ctypes.data, self.ma_oncard.ctypes.data)
        self.ma_fn = C.qx_ma_fn_ptr()
        if G.FAST["tail"] > 0:
            C.qx_ma_ctx_set_tail(self.ma_ctx, G.FAST["tail"], H)

    def _exchange(self):
        """the slots: card c, layer l, phase k: H floats then a flag word (64-byte aligned)"""
        m, H = self.m, self.H
        self.slot_b = (H * 4 + 64 + 63) // 64 * 64
        n = 2 * m.L * 2
        h, d0 = G.lib().host_mapped(self.d[0].index, n * self.slot_b)
        self.xh = h
        self.xdev = [d0, G.lib().host_mapped_on(self.d[1].index, h)]

    def _slot(self, c, l, k, dev):
        base = self.xdev[dev] + ((c * self.m.L + l) * 2 + k) * self.slot_b
        return base, base + self.H * 4

    def _xadd(self, c, l, k, hin, mine):
        L = G.lib()
        out = torch.empty_like(hin)
        sm, fm = self._slot(c, l, k, c)
        so, fo = self._slot(1 - c, l, k, c)
        d_, st = G._st(hin)
        L.tp_xadd(d_, st, _p(hin), _p(mine), _p(out), self.H, c, _p(self.seq[c]), sm, fm, so, fo)
        return out

    # ------------------------------------------------------------------ one layer on card c
    def _mv(self, c, name, x):
        return self.g.mv("tp%d:%s" % (c, name), x)

    def _mvm(self, c, names, x):
        return self.g.mv_multi(["tp%d:%s" % (c, n) for n in names], x)

    def _rms(self, c, h, w):
        out = torch.empty_like(h)
        G.lib().rms_g(*G._st(h), _p(h), _p(w), _p(out), 1, self.H, self.m.eps)
        return out

    def _gdn(self, c, l, x):
        g, m = self.g, self.m
        L = G.lib()
        p = "blk.%d." % l
        vv = self.v[c]
        gk, gv = m.ssm_groups // 2, m.ssm_heads // 2
        dvh = vv[p + "ssm_norm.weight"].numel()
        qkv, z, b, a = self._mvm(c, [p + "attn_qkv.weight", p + "attn_gate.weight", p + "ssm_beta.weight",
                                     p + "ssm_alpha.weight"], x)
        cw = vv[p + "ssm_conv1d.weight"]
        d_, st = G._st(qkv)
        C, kw = cw.shape
        y = torch.empty(C, device=qkv.device)
        L.conv1(d_, st, _p(qkv), _p(self.conv[c][l]), _p(cw), _p(y), C, kw)
        raw = torch.empty(gv * dvh, device=qkv.device)
        L.gdn1(d_, st, gk, gv, _p(y), _p(b), _p(a), _p(vv[p + "ssm_a"]), _p(vv[p + "ssm_dt.bias"]),
               _p(self.S[c][l]), _p(raw))
        o = torch.empty(1, gv * dvh, device=qkv.device)
        L.gnorm(d_, st, _p(raw), _p(z), _p(vv[p + "ssm_norm.weight"]), _p(o), gv, m.eps,
                silu=getattr(m, "gdn_gate", "") == "silu")
        return self._mv(c, p + "ssm_out.weight", o)

    def _attn(self, c, l, x):
        g, m = self.g, self.m
        p = "blk.%d." % l
        vv = self.v[c]
        hq, hk, hd = m.nh // 2, m.nkv // 2, m.hd
        qg, kx, vx = self._mvm(c, [p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"], x)
        pos = self.pos[c]
        qg = qg.view(1, hq, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(1, hq * hd)
        q = G.rms(q, vv[p + "attn_q_norm.weight"], m.eps)
        k = G.rms(kx.view(1, hk, hd), vv[p + "attn_k_norm.weight"], m.eps)
        v = vx.view(1, hk, hd)
        pv = pos.view(1)
        q, k = g._rope(q, pv), g._rope(k, pv)
        kc, vc = self.kc[c][l], self.vc[c][l]
        nkv_c = kc.shape[1]                                  # (card 0 on the shared caches: all heads, its first hk)
        kc.narrow(1, 0, hk).index_copy_(0, pv, k.to(kc.dtype))
        vc.narrow(1, 0, hk).index_copy_(0, pv, v.to(vc.dtype))
        qo = q.contiguous()
        part = torch.empty((hq, 16, hd + 2), dtype=torch.float32, device=x.device)
        out = torch.empty((1, hq * hd), dtype=torch.float32, device=x.device)
        d_, st = G._st(qo)
        G.lib().attn_dense(d_, st, _p(pos), _p(qo), _p(kc), _p(vc), nkv_c, hq // hk, hd, _p(qg.contiguous()),
                           _p(part), _p(out), half=kc.dtype == torch.float16, heads=hk)
        return self._mv(c, p + "attn_output.weight", out)

    def _layer(self, c, l, h):
        """layer l on card c: h (the same on both cards) -> h after the layer"""
        g, m = self.g, self.m
        L = G.lib()
        p = "blk.%d." % l
        vv = self.v[c]
        x = self._rms(c, h, vv[p + "attn_norm.weight"])
        y = self._attn(c, l, x) if (l + 1) % m.interval == 0 else self._gdn(c, l, x)
        h = self._xadd(c, l, 0, h, y)
        x = self._rms(c, h, vv[p + "post_attention_norm.weight"])
        d_, st = G._st(x)
        if c == 0:
            logit = self.g.mv(p + "ffn_gate_inp.weight", x)
            L.router(d_, st, _p(logit), logit.shape[1], m.n_used, _p(self.idx[l]), _p(self.top[l]))
            box = self.box_d + l * self.box_off[3]
            L.ma_post(d_, st, box, _p(self.seq[0]), _p(self.idx[l]), _p(x), 1, self.nsel, self.H, self.box_off[1])
        gs, us = self._mvm(c, [p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"], x)
        hs = torch.empty_like(gs)
        L.swiglu(d_, st, _p(gs), _p(us), _p(hs), gs.numel())
        sh = self._mv(c, p + "ffn_down_shexp.weight", hs)
        sdot = torch.empty(1, device=x.device)
        L.dot(d_, st, _p(x), _p(vv[p + "ffn_gate_inp_shexp.weight"]), self.H, _p(sdot))
        part = torch.empty_like(h)
        if c == 0:
            box = self.box_d + l * self.box_off[3]
            L.ma_wait(d_, st, box, _p(self.seq[0]), _p(self.coldp[l]), _p(self.idx[l]), _p(self.slotmap[l]), 1,
                      self.nsel, self.H, self.box_off[2])
            routed = torch.empty_like(h)
            L.combine_sel(d_, st, self.nsel, self.H, _p(self.top[l]), _p(self.idx[l]), _p(self.slotmap[l]),
                          _p(self.hotp), _p(self.coldp[l]), _p(routed))
            L.write(d_, st, _p(self.zero[0]), _p(routed), _p(sh), _p(sdot), _p(self.wr1[0]), _p(part), 1, self.H)
        else:
            L.write(d_, st, _p(self.zero[1]), _p(self.zero[1]), _p(sh), _p(sdot), _p(self.wr1[1]), _p(part), 1,
                    self.H)
        return self._xadd(c, l, 1, h, part)

    # ------------------------------------------------------------------ the two graphs
    def _body(self, c):
        L = G.lib()
        d_, st = G._st(self.seq[c])
        L.ma_seq(d_, st, _p(self.seq[c]))
        h = self.hin[c]
        for l in range(self.m.L):
            h = self._layer(c, l, h)
        x = self._rms(c, h, self.v[c]["output_norm.weight"])
        return self._mv(c, "output.weight", x)

    def _warm(self):
        """the descriptors of the multi-matrix products and the rotary tables, made outside the captures"""
        m = self.m
        for c in range(2):
            x = torch.zeros((1, self.H), device=self.d[c])
            for l in range(m.L):
                p = "blk.%d." % l
                if (l + 1) % m.interval == 0:
                    self._mvm(c, [p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"], x)
                    self.g._rope(torch.zeros((1, 1, m.hd), device=self.d[c]), self.pos[c].view(1))
                else:
                    self._mvm(c, [p + "attn_qkv.weight", p + "attn_gate.weight", p + "ssm_beta.weight",
                                  p + "ssm_alpha.weight"], x)
                self._mvm(c, [p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"], x)
            torch.cuda.synchronize(self.d[c])

    def _capture(self):
        self.graphs, self.logits_c = [], [None, None]
        for c in (1, 0):
            dv = self.d[c]
            with torch.cuda.device(dv):
                cap = torch.cuda.Stream(dv)
                gr = torch.cuda.CUDAGraph()
                self._capturing = True
                with torch.cuda.graph(gr, pool=torch.cuda.graph_pool_handle(), stream=cap):
                    self.logits_c[c] = self._body(c)
                self._capturing = False
                self.graphs.append((c, gr))
        self.logits = torch.empty((1, self.vocab), dtype=torch.float32, device=self.d[0])

    # the one-card decoder's other entry points: no windows, no card experts
    def free_windows(self):
        pass

    def set_tail(self, r):
        from kindi import qx_cpu
        qx_cpu.lib().qx_ma_ctx_set_tail(self.ma_ctx, int(r), self.H)

    def step(self, tok):
        from kindi import qx_cpu
        m = self.m
        t0 = time.time()
        if self.T + 1 > self.lmax:
            raise ValueError("the decode caches hold %d positions (KINDI_QXG_LMAX)" % self.lmax)
        for c in range(2):
            self.pos[c].fill_(self.T)
        emb = self.g.emb_rows([tok], self.d[0], "token_embd.weight", min_rows=1)
        self.hin[0].copy_(emb)
        self.hin[1].copy_(self.hin[0])
        for c, gr in self.graphs:                       # card 1 first: card 0's graph waits for the CPU
            with torch.cuda.device(self.d[c]):
                gr.replay()
        self.seq_h += 1
        t1 = time.time()
        r = qx_cpu.lib().ma_box_serve_pass(self.box_h, m.L, 1, self.nsel, self.H * 4, self.H * 4, 1, self.seq_h,
                                           self.ma_fn, self.ma_ctx, 60.0)
        t1 = time.time() - t1
        if r != 0:
            raise RuntimeError("TP mailbox pass: layer %d failed or timed out" % (-r - 1))
        self.logits[:, :self.r0].copy_(self.logits_c[0])
        self.logits[:, self.r0:].copy_(self.logits_c[1])
        self.T += 1
        t = self.totals
        t["steps"] += 1; t["tokens"] += 1; t["cpu_s"] += t1
        t["picks"] += m.L * self.nsel
        t["wall_s"] += time.time() - t0             # (the logits copy is queued, not waited for)
        return self.logits[0]
