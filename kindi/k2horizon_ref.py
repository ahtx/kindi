"""CPU fp32 reference for K2-Horizon (k2-horizon): Llama-style decoder with group RMSNorm,
an optional softplus output gate, a DeepSeek-V3-style MoE FFN, and MoVA (mixture of value
experts) in the sparse layers.

Semantics follow llama.cpp's src/models/k2-horizon.cpp:
  - group RMS: reshape the hidden dim into `group_norm_groups` slices, RMS each slice, then
    multiply by the one full-length weight;
  - attention: Q/K untouched (no QK norm in this GGUF), NeoX RoPE over `rope.dimension_count`;
    MoVA layers replace V with sum_k w_k * silu(W_k x), 4 of 64 value experts, sigmoid router,
    bias selection-only, weights from the unbiased sigmoid, normalized and scaled by 2.5;
  - the output gate: softplus(wqkv_gate x) applied to the attention output before o_proj;
  - FFN: the first 3 layers are dense SiLU, the rest 100-expert top-8 sigmoid MoE (normalized,
    scaled 2.5) plus one shared expert.

This is the oracle for hip_moe/test_k2horizon.py, not the fast path. It runs fp32 on the CPU
and reads the file's own Q4_K/Q6_K blocks through kindi.qwen4exp_quant.
"""
import math

import numpy as np

from kindi import qwen4exp_quant as Q
from kindi.gguf import GGUF


class Model(object):
    def __init__(self, path):
        g = GGUF(path)
        self.kv = g.kv
        a = self.kv["general.architecture"]
        if a != "k2-horizon":
            raise ValueError("not a k2-horizon file: %s" % a)
        gk = lambda k: self.kv["%s.%s" % (a, k)]     # noqa: E731
        self.H = gk("embedding_length")
        self.L = gk("block_count")
        self.nh = gk("attention.head_count")
        self.nkv = gk("attention.head_count_kv")
        self.hd = gk("attention.key_length")
        self.rdim = gk("rope.dimension_count")
        self.rope_base = float(gk("rope.freq_base"))
        self.eps = gk("attention.layer_norm_rms_epsilon")
        self.groups = gk("attention.group_norm_groups")
        self.n_exp = gk("expert_count")
        self.n_used = gk("expert_used_count")
        self.n_dense = gk("leading_dense_block_count")
        self.fd = gk("expert_feed_forward_length")
        self.fd_dense = gk("feed_forward_length")
        self.n_vexp = gk("attention.value_expert_count")
        self.n_vused = gk("attention.value_expert_used_count")
        self.gating = gk("expert_gating_func")       # 2 = sigmoid
        self.w_norm = gk("expert_weights_norm")
        self.w_scale = gk("expert_weights_scale")
        self.interval = gk("moe_every_n_layers") if "moe_every_n_layers" in self.kv else 1
        self.files = []
        self.t = {}
        import mmap
        fh = open(path, "rb")
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.files.append((fh, mm))
        for name, ne, ty, off in g.tensors:
            self.t[name] = (mm, g.data_start + off, ne, ty)
        self.cache = {}
        self.inv_freq = 1.0 / (self.rope_base ** (np.arange(0, self.rdim, 2, dtype=np.float64) / self.rdim))

    def has(self, name):
        return name in self.t

    def get(self, name):
        w = self.cache.get(name)
        if w is None:
            mm, base, ne, ty = self.t[name]
            n = int(np.prod(ne))
            a = Q.decode(ty, mm[base:base + Q.nbytes(ty, n)], n)
            w = a.reshape(ne[1], ne[0]) if len(ne) == 2 else a.reshape(-1)
            self.cache[name] = w
        return w

    def rows(self, name, idx):
        mm, base, ne, ty = self.t[name]
        out = np.empty((len(idx), ne[0]), np.float32)
        for i, r in enumerate(idx):
            out[i] = Q.decode(ty, mm[base + Q.nbytes(ty, int(r) * ne[0]):], ne[0])
        return out

    def expert(self, name, e):
        mm, base, ne, ty = self.t[name]
        n = ne[0] * ne[1]
        return Q.decode(ty, mm[base + Q.nbytes(ty, e * n):base + Q.nbytes(ty, (e + 1) * n)], n).reshape(ne[1], ne[0])

    # ---- pieces ----
    def group_rms(self, x, w):
        xg = x.reshape(self.groups, -1)
        xg = xg * (1.0 / np.sqrt((xg * xg).mean(-1, keepdims=True) + self.eps))
        return xg.reshape(-1) * w

    def rope(self, x, pos):
        half = self.rdim // 2
        ang = float(pos) * self.inv_freq[:half]
        c, s = np.cos(ang), np.sin(ang)
        x1, x2 = x[..., :half].copy(), x[..., half:self.rdim].copy()
        x[..., :half] = x1 * c - x2 * s
        x[..., half:self.rdim] = x2 * c + x1 * s
        return x

    def mova(self, p, x):
        gate = x @ self.get(p + "attn_v_gate.weight").T
        probs = 1.0 / (1.0 + np.exp(-gate))
        sel_score = probs + (self.get(p + "attn_v_gate.bias") if self.has(p + "attn_v_gate.bias") else 0.0)
        top = np.argsort(-sel_score)[:self.n_vused]
        w = probs[top]
        if self.w_norm:
            w = w / max(w.sum(), 6.103515625e-5)
        w = w * self.w_scale
        v = np.zeros(self.nkv * self.hd, np.float32)
        for j, e in enumerate(top):
            vals = x @ self.expert(p + "attn_v_exps.weight", int(e)).T      # [nkv*hd]
            v += w[j] * (vals / (1.0 + np.exp(-vals)))
        return v

    def attn(self, l, x, pos, kc, vc):
        p = "blk.%d." % l
        H, nh, nkv, hd = self.H, self.nh, self.nkv, self.hd
        q = x @ self.get(p + "attn_q.weight").T
        k = x @ self.get(p + "attn_k.weight").T
        v = self.mova(p, x) if (l >= self.n_dense and self.n_vexp > 0) else x @ self.get(p + "attn_v.weight").T
        q = q.reshape(nh, hd); k = k.reshape(nkv, hd); v = v.reshape(nkv, hd)
        self.rope(q, pos); self.rope(k, pos)
        kc[pos] = k; vc[pos] = v
        rep = nh // nkv
        out = np.empty((nh, hd), np.float32)
        for h in range(nh):
            kv = h // rep
            s = (kc[:pos + 1, kv] * q[h]).sum(-1) / math.sqrt(hd)
            s = np.exp(s - s.max())
            s = s / s.sum()
            out[h] = (s[:, None] * vc[:pos + 1, kv]).sum(0)
        out = out.reshape(-1)
        gate = x @ self.get(p + "attn_gate.weight").T
        gate = np.where(gate > 20.0, gate, np.log2(1.0 + np.exp2(gate)))   # beta = ln2
        out = out * gate
        return out @ self.get(p + "attn_output.weight").T

    def moe(self, l, x):
        p = "blk.%d." % l
        if l < self.n_dense:
            g = x @ self.get(p + "ffn_gate.weight").T
            u = x @ self.get(p + "ffn_up.weight").T
            return (g / (1.0 + np.exp(-g)) * u) @ self.get(p + "ffn_down.weight").T
        logits = x @ self.get(p + "ffn_gate_inp.weight").T
        probs = 1.0 / (1.0 + np.exp(-logits))
        top = np.argsort(-probs)[:self.n_used]
        w = probs[top]
        if self.w_norm:
            w = w / max(w.sum(), 6.103515625e-5)
        w = w * self.w_scale
        out = np.zeros(self.H, np.float32)
        for j, e in enumerate(top):
            g = x @ self.expert(p + "ffn_gate_exps.weight", int(e)).T
            u = x @ self.expert(p + "ffn_up_exps.weight", int(e)).T
            out += w[j] * ((g / (1.0 + np.exp(-g)) * u) @ self.expert(p + "ffn_down_exps.weight", int(e)).T)
        g = x @ self.get(p + "ffn_gate_shexp.weight").T
        u = x @ self.get(p + "ffn_up_shexp.weight").T
        out += (g / (1.0 + np.exp(-g)) * u) @ self.get(p + "ffn_down_shexp.weight").T
        return out

    def logits(self, ids, last_n=1):
        ids = list(ids)
        H, L = self.H, self.L
        h = self.rows("token_embd.weight", ids).astype(np.float32)
        kc = [np.zeros((len(ids), self.nkv, self.hd), np.float32) for _ in range(L)]
        vc = [np.zeros((len(ids), self.nkv, self.hd), np.float32) for _ in range(L)]
        outs = []
        for t, tk in enumerate(ids):
            x = h[t]
            for l in range(L):
                p = "blk.%d." % l
                hcur = self.group_rms(x, self.get(p + "attn_norm.weight"))
                y = self.attn(l, hcur, t, kc[l], vc[l])
                x = x + y
                hcur = self.group_rms(x, self.get(p + "ffn_norm.weight"))
                x = x + self.moe(l, hcur)
            x = self.group_rms(x, self.get("output_norm.weight"))
            outs.append((x @ self.get("output.weight").T).astype(np.float32))
        return np.stack(outs[-last_n:])


if __name__ == "__main__":
    import sys
    m = Model(sys.argv[1])
    ids = [int(v) for v in sys.argv[2].split(",")]
    lg = m.logits(ids, last_n=1)[-1]
    print("top5", np.argsort(-lg)[:5].tolist(), flush=True)
