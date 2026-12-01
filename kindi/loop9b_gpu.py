"""SenseNova-Loop-9B (sensenova_loop GGUF) on one card: Kindi's qwen35 layers (the Gated DeltaNet and gated attention
steps of kindi/qwen4exp_gpu.py and kindi/qwen35moe_gpu.py, the matrix kernels of kindi/qx_gpu.cu) run in the order of
the Loop execution plan, with mHC routing on the looped layers and a dense SwiGLU FFN.

Follows kindi/loop9b_ref.py (the fp32 CPU reference) step by step: the execution plan (56 executions of 32
layers), one cache per execution, two-stream mHC on layers 4..27, entering and leaving at each pass.

Every weight matrix stays in the file's quantization on the card (Q4_K / Q6_K); the fused GGUF tensors
(attn_qkv_gate, ssm_beta_alpha) are split by rows at load. The prompt and one-token steps share the code of the
qwen35 engine (prompt chunks: dequantize + GEMM; one token: k_dense*)."""
import math
import mmap
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from kindi import qwen4exp_gpu as G
from kindi import qwen4exp_quant as Q
from kindi import qwen35moe_gpu as A
from kindi import loop9b_ref as LR
from kindi.gguf import GGUF


class LoopGPU(object):
    def __init__(self, path, device=0, log=print):
        self.log = log
        torch.cuda.init()
        self.dev = torch.device("cuda", device)
        self.devices = [self.dev]
        self.ref = m = LR.Model(path, split=False)
        G.H = m.H
        G._family = "sensenova_loop"
        g = GGUF(path)
        self.kv = g.kv
        f = open(path, "rb")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        f.close()
        self.mm = mm
        t0 = time.time()
        self.mat, self.vec = {}, {}
        nk, nv, dk = m.ssm_groups, m.ssm_heads, m.ssm_state
        n_qkv = 2 * nk * dk + nv * dk
        for name, ne, ty, off in g.tensors:
            if (m.mtp_block is not None and name.startswith("blk.%d." % m.mtp_block)) or name == "token_embd.weight":
                continue                                   # the MTP block (later); the embedding is read on the host
            start = g.data_start + off
            if len(ne) == 2 and ty not in (Q.F32,):
                rows, cols = int(ne[1]), int(ne[0])
                rb = Q.nbytes(ty, cols)
                raw = np.frombuffer(mm, np.uint8, rows * rb, start)
                if name.endswith("attn_qkv_gate.weight"):
                    p = name[:-len("attn_qkv_gate.weight")]
                    self._mat(p + "attn_qkv.weight", raw[:n_qkv * rb], ty, n_qkv, cols)
                    self._mat(p + "attn_gate.weight", raw[n_qkv * rb:], ty, rows - n_qkv, cols)
                elif name.endswith("ssm_beta_alpha.weight"):
                    p = name[:-len("ssm_beta_alpha.weight")]
                    b, a = raw[:nv * rb], raw[nv * rb:]
                    if LR.BA == "ab":
                        b, a = a, b
                    self._mat(p + "ssm_beta.weight", b, ty, nv, cols)
                    self._mat(p + "ssm_alpha.weight", a, ty, nv, cols)
                else:
                    self._mat(name, raw, ty, rows, cols)
            else:
                n = int(np.prod(ne))
                v = Q.decode(ty, mm[start:start + Q.nbytes(ty, n)], n)
                t = torch.from_numpy(v.reshape(int(ne[1]), int(ne[0])) if len(ne) == 2 else v).to(self.dev)
                self.vec[name] = t
        torch.cuda.synchronize(self.dev)
        self.log("Loop: %d matrices on %s in %.1f s, %.2f GB" % (
            len(self.mat), self.dev, time.time() - t0,
            sum(w.numel() for w, _, _, _ in self.mat.values()) / 1e9))

    def _mat(self, name, raw, ty, rows, cols):
        w = torch.from_numpy(np.array(raw)).to(self.dev)
        self.mat[name] = (w, ty, rows, cols)

    # the pieces of the qwen35 engine (unbound: they read self.mat, self.vec, self.ref)
    mv = G.Model.mv
    gdn = G.Model.gdn
    attn = A.Model.attn

    def _rope(self, x, pos):
        """loop9b_ref.Model.rope on the card (YaRN frequencies, cos / sin scaled by mscale)"""
        m = self.ref
        half = m.rope_dim // 2
        inv = self.__dict__.setdefault("_inv", m.inv_freq.to(self.dev))
        ang = (pos[:, None].double() * inv[None, :]).float()
        c, s = (ang.cos() * m.mscale)[:, None, :], (ang.sin() * m.mscale)[:, None, :]
        x1, x2, rest = x[..., :half], x[..., half:m.rope_dim], x[..., m.rope_dim:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, rest], dim=-1)

    def ffn(self, l, x):
        p = "blk.%d." % l
        gt, up = self.mv(p + "ffn_gate.weight", x), self.mv(p + "ffn_up.weight", x)
        return self.mv(p + "ffn_down.weight", F.silu(gt) * up)

    def op(self, l, x, st):
        return self.attn(l, x, st) if (l + 1) % self.ref.interval == 0 else self.gdn(l, x, st)

    def router(self, Rs, name):
        T, s, H = Rs.shape
        flat = Rs.reshape(T, s * H)
        n = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + 1e-6)
        lg = n @ self.vec[name + ".weight"].T + self.vec[name + ".bias"]
        pre = torch.sigmoid(lg[:, :s])
        post = 2 * torch.sigmoid(lg[:, s:2 * s])
        mix = LR.sinkhorn(lg[:, 2 * s:].reshape(T, s, s), self.ref.mhc[3])
        return torch.einsum("ts,tsh->th", pre, Rs) * self.ref.mhc_pre_scale, post, mix

    def emb(self, ids):
        return self.ref.w.rows("token_embd.weight", list(ids)).to(self.dev)

    def new_state(self):
        return self.ref.new_state()

    def logits(self, ids, last_n=None, state=None):
        m = self.ref
        st = state
        ms, me, s = m.mhc[0], m.mhc[1], m.mhc[2]
        with torch.no_grad():
            h = self.emb(ids)
            Rs = None
            for v, l in enumerate(m.plan):
                vs = LR.Model._visit(st, v)
                b_ = m.bn(l)
                p = "blk.%d." % b_
                if ms <= l < me:
                    if l == ms:
                        Rs = h[:, None, :].repeat(1, s, 1)
                    b, post, mix = self.router(Rs, p + "hc_attn_fn")
                    y = self.op(b_, G.rms(b, self.vec[p + "attn_norm.weight"], m.eps), vs)
                    Rs = LR.Model.merge(Rs, y, post, mix)
                    b, post, mix = self.router(Rs, p + "hc_ffn_fn")
                    y = self.ffn(b_, G.rms(b, self.vec[p + "post_attention_norm.weight"], m.eps))
                    Rs = LR.Model.merge(Rs, y, post, mix)
                    if l == me - 1:
                        h = Rs.mean(1)
                else:
                    h = h + self.op(b_, G.rms(h, self.vec[p + "attn_norm.weight"], m.eps), vs)
                    h = h + self.ffn(b_, G.rms(h, self.vec[p + "post_attention_norm.weight"], m.eps))
            x = G.rms(h, self.vec["output_norm.weight"], m.eps)
            if last_n:
                x = x[-last_n:]
            out = self.mv("output.weight", x)
        if st is not None:
            st["pos"] += len(ids)
        return out

    def generate(self, ids, n):
        st = self.new_state()
        t = int(self.logits(ids, last_n=1, state=st)[-1].argmax())
        out = [t]
        while len(out) < n:
            t = int(self.logits([t], last_n=1, state=st)[-1].argmax())
            out.append(t)
        return out


class LoopDecoder(object):
    """one-token steps of LoopGPU as one CUDA graph: static caches per execution (attention K/V of lmax positions,
    convolution and delta-rule states), the position on the card, the fused one-token kernels of qx_gpu.cu for the
    Gated DeltaNet step (k_conv1, k_gdn1, k_gnorm_silu) and the dense attention (k_attn_dense). The prompt goes
    through LoopGPU.logits() (the eager path); load() copies its state into the static caches."""

    def __init__(self, g, lmax=8192):
        self.g, self.m, self.lmax = g, g.ref, lmax
        m, dv = self.m, g.dev
        z = lambda *s: torch.zeros(s, dtype=torch.float32, device=dv)   # noqa: E731
        self.pos = torch.zeros((), dtype=torch.long, device=dv)
        self.kc, self.vc, self.conv, self.S = {}, {}, {}, {}
        for v, l in enumerate(m.plan):
            b = m.bn(l)
            if (b + 1) % m.interval == 0:
                self.kc[v], self.vc[v] = z(lmax, m.nkv, m.hd), z(lmax, m.nkv, m.hd)
            else:
                p = "blk.%d." % b
                cw = g.vec[p + "ssm_conv1d.weight"]
                self.conv[v] = z(cw.shape[1] - 1, cw.shape[0])
                self.S[v] = z(m.ssm_heads, m.ssm_state, g.vec[p + "ssm_norm.weight"].numel())
        self.hin = z(1, m.H)
        self.graph = None
        self.T = 0

    def load(self, st):
        """the eager state after a prompt (st of LoopGPU.logits) -> the static caches"""
        n = st["pos"]
        if n > self.lmax:
            raise ValueError("the decode caches hold %d positions" % self.lmax)
        for v in self.kc:
            self.kc[v][:n].copy_(st["k"][v])
            self.vc[v][:n].copy_(st["v"][v])
        for v in self.conv:
            self.conv[v].copy_(st["conv"][v])
            self.S[v].copy_(st["S"][v])
        self.T = n

    def _gdn(self, b, x):
        g, m = self.g, self.m
        L = G.lib()
        p = "blk.%d." % b
        qkv, zz = g.mv(p + "attn_qkv.weight", x), g.mv(p + "attn_gate.weight", x)
        bb, aa = g.mv(p + "ssm_beta.weight", x), g.mv(p + "ssm_alpha.weight", x)
        return qkv, zz, bb, aa

    def _gdn_rest(self, v, b, qkv, zz, bb, aa):
        g, m = self.g, self.m
        L = G.lib()
        p = "blk.%d." % b
        nk, nv = m.ssm_groups, m.ssm_heads
        dvv = g.vec[p + "ssm_norm.weight"].numel()
        cw = g.vec[p + "ssm_conv1d.weight"]
        d_, st = G._st(qkv)
        C, kw = cw.shape
        y = torch.empty(C, device=qkv.device)
        L.conv1(d_, st, G._p(qkv), G._p(self.conv[v]), G._p(cw), G._p(y), C, kw)
        raw = torch.empty(nv * dvv, device=qkv.device)
        L.gdn1(d_, st, nk, nv, G._p(y), G._p(bb), G._p(aa), G._p(g.vec[p + "ssm_a"]), G._p(g.vec[p + "ssm_dt.bias"]),
               G._p(self.S[v]), G._p(raw))
        o = torch.empty(1, nv * dvv, device=qkv.device)
        L.gnorm(d_, st, G._p(raw), G._p(zz), G._p(g.vec[p + "ssm_norm.weight"]), G._p(o), nv, m.eps, silu=True)
        return g.mv(p + "ssm_out.weight", o)

    def _attn(self, v, b, x):
        g, m = self.g, self.m
        p = "blk.%d." % b
        nh, nkv, hd = m.nh, m.nkv, m.hd
        qg = g.mv(p + "attn_q.weight", x).view(1, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(1, nh * hd)
        q = G.rms(q, g.vec[p + "attn_q_norm.weight"], m.eps)
        k = G.rms(g.mv(p + "attn_k.weight", x).view(1, nkv, hd), g.vec[p + "attn_k_norm.weight"], m.eps)
        vv = g.mv(p + "attn_v.weight", x).view(1, nkv, hd)
        pv = self.pos.view(1)
        q, k = g._rope(q, pv), g._rope(k, pv)
        self.kc[v].index_copy_(0, pv, k)
        self.vc[v].index_copy_(0, pv, vv)
        rep = nh // nkv
        qo = q.contiguous()
        part = torch.empty((nh, 16, hd + 2), dtype=torch.float32, device=x.device)
        out = torch.empty((1, nh * hd), dtype=torch.float32, device=x.device)
        d_, st = G._st(qo)
        G.lib().attn_dense(d_, st, G._p(self.pos), G._p(qo), G._p(self.kc[v]), G._p(self.vc[v]), nkv, rep, hd,
                           G._p(qg.contiguous()), G._p(part), G._p(out))
        return g.mv(p + "attn_output.weight", out)

    def _op(self, v, b, x):
        if (b + 1) % self.m.interval == 0:
            return self._attn(v, b, x)
        return self._gdn_rest(v, b, *self._gdn(b, x))

    def _body(self):
        g, m = self.g, self.m
        ms, me, s = m.mhc[0], m.mhc[1], m.mhc[2]
        h = self.hin
        Rs = None
        for v, l in enumerate(m.plan):
            b_ = m.bn(l)
            p = "blk.%d." % b_
            if ms <= l < me:
                if l == ms:
                    Rs = h[:, None, :].repeat(1, s, 1)
                bb, post, mix = g.router(Rs, p + "hc_attn_fn")
                Rs = LR.Model.merge(Rs, self._op(v, b_, G.rms(bb, g.vec[p + "attn_norm.weight"], m.eps)), post, mix)
                bb, post, mix = g.router(Rs, p + "hc_ffn_fn")
                Rs = LR.Model.merge(Rs, g.ffn(b_, G.rms(bb, g.vec[p + "post_attention_norm.weight"], m.eps)), post, mix)
                if l == me - 1:
                    h = Rs.mean(1)
            else:
                h = h + self._op(v, b_, G.rms(h, g.vec[p + "attn_norm.weight"], m.eps))
                h = h + g.ffn(b_, G.rms(h, g.vec[p + "post_attention_norm.weight"], m.eps))
        x = G.rms(h, g.vec["output_norm.weight"], m.eps)
        return g.mv("output.weight", x)

    def _capture(self):
        dv = self.g.dev
        save = (self.pos.clone(), {v: (self.conv[v].clone(), self.S[v].clone()) for v in self.conv})
        s = torch.cuda.Stream(dv)
        s.wait_stream(torch.cuda.current_stream(dv))
        with torch.cuda.stream(s):
            self._body()                                   # warm-up (allocations, kernel loads)
        torch.cuda.current_stream(dv).wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = self._body()
        self.pos.copy_(save[0])                            # the warm-up and the capture moved the states: back
        for v, (c, S) in save[1].items():
            self.conv[v].copy_(c)
            self.S[v].copy_(S)

    def step(self, tok):
        """feed tok at the next position; return the logits [vocab] (a static buffer)"""
        if self.T + 1 > self.lmax:
            raise ValueError("the decode caches hold %d positions" % self.lmax)
        if self.graph is None:
            self._capture()
        self.hin.copy_(self.g.emb([tok]))
        self.pos.fill_(self.T)
        self.graph.replay()
        self.T += 1
        return self.logits[0]


def generate_graph(g, ids, n, lmax=8192):
    """greedy: the prompt on the eager path, then n - 1 graph steps"""
    st = g.new_state()
    with torch.no_grad():
        t = int(g.logits(ids, last_n=1, state=st)[-1].argmax())
        dec = getattr(g, "_dec", None)
        if dec is None or dec.lmax < len(ids) + n:
            dec = g._dec = LoopDecoder(g, max(lmax, len(ids) + n))
        dec.load(st)
        out = [t]
        while len(out) < n:
            t = int(dec.step(t).argmax())
            out.append(t)
    return out
