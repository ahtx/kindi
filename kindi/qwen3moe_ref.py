"""CPU reference forward pass for qwen3moe GGUF files (Qwen3-Coder-53B-A3B and its family).

The simplest of the MoE families the repo handles: every layer is plain grouped-query attention with
per-head Q/K RMS norms and rotary, then a routed MoE (softmax router, top-k, no shared expert, no
Gated DeltaNet, no attention gate). fp32 on the CPU with PyTorch; the weights are read with the shared
qwen4exp weight reader, so every format the rest of the repo decodes is available here too.

Verification target for the card engine: `logits(ids)` and `generate(ids, n)`.
"""
import os

import torch
import torch.nn.functional as F

from kindi import qwen4exp_ref as R


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


class Model(object):
    def __init__(self, path):
        self.w = W = R.Weights(path)
        kv = W.kv
        a = kv["general.architecture"]
        if a != "qwen3moe":
            raise ValueError("not a qwen3moe file: %s" % a)
        g = lambda k: kv["%s.%s" % (a, k)]     # noqa: E731
        self.H = g("embedding_length")
        self.L = g("block_count")
        self.nh, self.nkv = g("attention.head_count"), g("attention.head_count_kv")
        self.hd = kv["%s.attention.key_length" % a]
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.rope_base = g("rope.freq_base")
        self.n_exp, self.n_used = g("expert_count"), g("expert_used_count")
        self.fd = g("expert_feed_forward_length")
        self.norm_topk = os.environ.get("KINDI_QWEN3MOE_NORM_TOPK", "1") == "1"
        self.rope_dim = int(os.environ.get("KINDI_QWEN3MOE_ROPE_DIM", "0")) or self.hd
        self.inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, self.rope_dim, 2, dtype=torch.float64)
                                                  / self.rope_dim))

    @staticmethod
    def new_state():
        return {"pos": 0, "k": {}, "v": {}}

    def rope(self, x, pos):
        """plain rotary over the head dim (qwen3moe has no sections)"""
        half = self.rope_dim // 2
        ang = pos[:, None].float() * self.inv_freq.float()[None, :]
        c, s = ang.cos()[:, None, :], ang.sin()[:, None, :]
        x1, x2 = x[..., :half], x[..., half:2 * half]
        rot = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
        return rot if self.rope_dim == self.hd else torch.cat([rot, x[..., 2 * half:]], dim=-1)

    def attn(self, l, x, st=None):
        W = self.w
        p = "blk.%d." % l
        T = x.shape[0]
        q = (x @ W.get(p + "attn_q.weight").T).view(T, self.nh, self.hd)
        k = (x @ W.get(p + "attn_k.weight").T).view(T, self.nkv, self.hd)
        v = (x @ W.get(p + "attn_v.weight").T).view(T, self.nkv, self.hd)
        q = rms(q, W.get(p + "attn_q_norm.weight"), self.eps)
        k = rms(k, W.get(p + "attn_k_norm.weight"), self.eps)
        p0 = st["pos"] if st else 0
        pos = torch.arange(p0, p0 + T)
        q, k = self.rope(q, pos), self.rope(k, pos)
        if st is not None:
            if l in st["k"]:
                k, v = torch.cat([st["k"][l], k]), torch.cat([st["v"][l], v])
            st["k"][l], st["v"][l] = k, v
        P = k.shape[0]
        mask = torch.arange(P)[None, :] <= pos[:, None]
        rep = self.nh // self.nkv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        s = torch.einsum("thd,shd->hts", q, k) / (self.hd ** 0.5)
        s = s.masked_fill(~mask[None], float("-inf"))
        o = torch.einsum("hts,shd->thd", torch.softmax(s, -1), v).reshape(T, -1)
        return o @ W.get(p + "attn_output.weight").T

    def moe(self, l, x):
        W = self.w
        p = "blk.%d." % l
        probs = torch.softmax(x @ W.get(p + "ffn_gate_inp.weight").T, dim=-1)
        top, idx = probs.topk(self.n_used, dim=-1)
        if self.norm_topk:
            top = top / top.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        for e in torch.unique(idx).tolist():
            tok, slot = torch.where(idx == e)
            wg = W.expert(p + "ffn_gate_exps.weight", e)
            wu = W.expert(p + "ffn_up_exps.weight", e)
            wd = W.expert(p + "ffn_down_exps.weight", e)
            xe = x[tok]
            ye = (F.silu(xe @ wg.T) * (xe @ wu.T)) @ wd.T
            out.index_add_(0, tok, ye * top[tok, slot][:, None])
        return out

    def logits(self, ids, last_n=None, state=None, trace=None):
        W = self.w
        ids = list(ids)
        with torch.no_grad():
            h = W.rows("token_embd.weight", ids)
            for l in range(self.L):
                x = rms(h, W.get("blk.%d.attn_norm.weight" % l), self.eps)
                h = h + self.attn(l, x, state)
                x = rms(h, W.get("blk.%d.ffn_norm.weight" % l), self.eps)
                h = h + self.moe(l, x)
                for nm in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_inp"):
                    W.cache.pop("blk.%d.%s.weight" % (l, nm), None)     # 84 layers do not fit in RAM
                if trace:
                    trace(l)
            x = rms(h, W.get("output_norm.weight"), self.eps)
            if last_n:
                x = x[-last_n:]
            out = x @ W.get("output.weight").T
        if state is not None:
            state["pos"] += len(ids)
        return out

    def generate(self, ids, n, state=None):
        """greedy continuation (returns the new ids); state=None starts a fresh sequence"""
        st = state if state is not None else self.new_state()
        ids = list(ids)
        out = []
        lg = self.logits(ids, last_n=1, state=st)
        for _ in range(n):
            tk = int(torch.argmax(lg[-1]))
            out.append(tk)
            lg = self.logits([tk], last_n=1, state=st)
        return out
