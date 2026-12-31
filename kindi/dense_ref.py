"""Generic dense-transformer reference for standard GGUF files (1.1 dense families): Llama (and Mistral, which GGUF
stores as "llama"), Qwen2 and Qwen3. fp32 PyTorch on the CPU or a card; the weights are the file's own blocks decoded
by kindi/qwen4exp_quant.py (Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32).

This is the correctness oracle of the card engine for these families: the card engine's logits are compared against
it, and it is itself compared against Hugging Face transformers (tests/dense_parity.py). It is not a speed path.

One layer of every family here: pre-norm RMS, grouped-query attention (rotary on the first rope_dim dims of each
head), optional q/k bias (Qwen2) or per-head q/k RMS norm (Qwen3), SwiGLU, residual; final RMS norm and an output
matrix (tied to the token table when the file has none). The families differ in:
  llama   rotary on adjacent pairs ("norm": the file's q/k rows are stored permuted for it), no bias, no q/k norm;
          Llama 3.x scales the rotary frequencies with the tensor rope_freqs.weight (divide by factor)
  qwen2   rotary on split halves ("neox"), q/k/v bias
  qwen3   rotary on split halves, q/k per-head RMS norm (attn_q_norm / attn_k_norm), head size from key_length
Spec: the model cards and Hugging Face configs of the families; the GGUF metadata keys of the published format."""
import math
import os

import numpy as np

import torch
import torch.nn.functional as F

from kindi import qwen4exp_ref as R

# the K/V rows of a sliding-window layer: a ring of window + RING_PAD positions (position p in row p % rows) when the state
# has a fixed capacity. A pass of T tokens writes its rows before it reads, so a ring holds every key a pass needs while
# T <= RING_PAD (prompt chunks are 512 tokens, decode steps and check passes at most 8). KINDI_DENSE_KV_RING=0: full rows.
RING_PAD = 512
FIT_RESERVE = 512 << 20      # DenseRef.kv_fit: prompt buffers, decoder scratch, allocator slack (GTX 1080, Qwen3 8B 16K fp16: 0.51 GB)
# the part of a prompt chunk's scratch (dense_dec.chunk_scratch) the reserve already holds: a 16,320-token prompt in a
# 16K fp16 context on the GTX 1080 (Qwen3 8B, chunk scratch 84,017,152 bytes by the formula) peaked at the same allocated
# bytes as a 600-token one, and 2 MB more reserved; kv_fit counts only the scratch above this
CHUNK_COVERED = 84017152


def _yarn_inv_freq(base, dim, factor, orig, beta_fast=32.0, beta_slow=1.0):
    """YaRN frequencies [dim / 2] fp64 (HF transformers _compute_yarn_parameters, and kindi/loop9b_ref.yarn): the high
    frequencies unchanged, the low ones divided by factor, a linear ramp between the correction dims of beta_fast and
    beta_slow rotations. The caller applies the cos/sin scale (attention_factor) to the full-attention layers."""
    pos = base ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    if factor <= 1.0 or orig <= 0:
        return 1.0 / pos

    def corr(rot):
        return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))
    lo, hi = max(math.floor(corr(beta_fast)), 0), min(math.ceil(corr(beta_slow)), dim - 1)
    ramp = ((torch.arange(dim // 2, dtype=torch.float64) - lo) / max(hi - lo, 1e-3)).clamp(0, 1)
    keep = 1.0 - ramp                                # 1: extrapolate (the original frequency)
    return (1.0 / (factor * pos)) * (1 - keep) + (1.0 / pos) * keep


FAMILIES = {
    "llama": dict(rope="norm", bias=False, qk_norm=False),
    "qwen2": dict(rope="neox", bias=True, qk_norm=False),
    "qwen3": dict(rope="neox", bias=False, qk_norm=True),
    # Gemma: embeddings scaled by sqrt(n_embd), GELU (tanh) gate, a norm after the attention and after the FFN output
    # (weights stored with the +1 of Gemma's norm already added), the attention scale 1/sqrt(head size); windows:
    # gemma2 every other layer (the even ones), gemma3 five of six (the sixth is global, with the file's rope base;
    # the others use base 10000)
    # Phi-3: one fused attn_qkv matrix (q, k, v rows) and one fused ffn_up (gate rows, then up rows); rotary on split halves
    "phi3": dict(rope="neox", bias=False, qk_norm=False),
    "gemma2": dict(rope="neox", bias=False, qk_norm=False, gemma=True, window="even"),
    "gemma3": dict(rope="neox", bias=False, qk_norm=True, gemma=True, window="pattern"),
    # OLMo 3 / OLMo 3.1 (llama.cpp arch olmo2): no learnable pre-norm — the attention and the FFN read the residual
    # stream itself; a weighted RMSNorm after each sublayer (post_attention_norm, post_ffw_norm); full-width q/k
    # RMSNorm with weights over nh*hd and nkv*hd (before the heads); SwiGLU, untied head; 3 sliding + 1 full layer
    # (attention.sliding_window_pattern bool array); YaRN on the full layers only, plain RoPE on the sliding ones
    "olmo2": dict(rope="neox", bias=False, qk_norm="full", pre_norm=False, post_norm=True, window="bool"),
}


def supported(arch):
    return arch in FAMILIES


class DenseRef(object):
    def __init__(self, path, device="cpu", wdtype=None, quant=None, keep=True):
        """wdtype: the dtype the matrices are held in (fp32 on the CPU; fp16 on a card halves the memory: the products
        then read fp16 weights and give fp32 sums, the residual stream stays fp32).
        quant: keep Q8_0 / Q4_K / Q6_K matrices as the file's blocks on the card (kindi/dense_q.py); None = when their
        fp16 size would take more than 55% of the card's free memory (KINDI_DENSE_QUANT=1 / 0 forces it).
        keep=False: decode a matrix at each use and keep nothing (the CPU reference of a model that does not fit RAM)"""
        self.w = W = R.Weights(path, ())
        kv = self.kv = W.kv
        a = self.arch = kv["general.architecture"]
        if a not in FAMILIES:
            raise ValueError("dense_ref: architecture %r is not supported (have %s)" % (a, ", ".join(sorted(FAMILIES))))
        fam = FAMILIES[a]
        g = lambda k, d=None: kv.get("%s.%s" % (a, k), d)     # noqa: E731
        self.ctx_train = int(g("context_length", 0) or 0)       # the training context (GGUF metadata; 0: not given)
        self.dev = torch.device(device)
        self.qcache = {}
        self.sdpa = False          # (the fused attention was not faster for the prompt chunks of 512: kept as an option)
        self.kvdt = torch.float16 if self.dev.type == "cuda" else torch.float32       # K/V rows: fp16 on a card, fp32 in the CPU reference
        self.wdt = wdtype or (torch.float32 if self.dev.type == "cpu" else torch.float16)
        self.keep = keep
        self.rope_style, self.bias, self.qk_norm = fam["rope"], fam["bias"], fam["qk_norm"]
        self.pre_norm = fam.get("pre_norm", True)       # False: the sublayers read the residual stream (OLMo 3)
        self.post_norm = fam.get("post_norm", False)    # True: weighted RMSNorm after each sublayer (OLMo 3)
        self.L = g("block_count")
        self.H = g("embedding_length")
        self.nh = g("attention.head_count")
        self.nkv = g("attention.head_count_kv", self.nh)
        self.hd = g("attention.key_length", self.H // self.nh)
        self.eps = float(g("attention.layer_norm_rms_epsilon", 1e-5))
        self.rope_dim = g("rope.dimension_count", self.hd)
        self.rope_base = float(g("rope.freq_base", 10000.0))
        self.vocab = len(kv["tokenizer.ggml.tokens"])
        self.tied = not W.has("output.weight")
        inv = 1.0 / (self.rope_base ** (torch.arange(0, self.rope_dim, 2, dtype=torch.float64) / self.rope_dim))
        if W.has("rope_freqs.weight"):                          # Llama 3.x: per-frequency divisors
            inv = inv / W.get("rope_freqs.weight").double()
        self.inv_freq = inv
        self.gemma = fam.get("gemma", False)
        self.window = int(g("attention.sliding_window", 0) or 0) if fam.get("window") else 0
        self.wkind = fam.get("window")
        raw_pat = g("attention.sliding_window_pattern", 6)
        if isinstance(raw_pat, (list, tuple)):                 # OLMo 3: a bool array per layer (True = sliding)
            self.wpattern, self.pattern = [bool(x) for x in raw_pat], None
        else:
            self.wpattern, self.pattern = None, int(raw_pat or 6)
        self.attn_cap = float(g("attn_logit_softcapping", 0) or 0)
        self.final_cap = float(g("final_logit_softcapping", 0) or 0)
        if g("rope.scaling.type") == "linear":                  # the global layers' rotary frequencies, divided
            self.inv_freq = self.inv_freq / float(g("rope.scaling.factor", 1.0))
        self.inv_local = self.inv_freq
        if a == "gemma3":
            self.inv_local = 1.0 / (10000.0 ** (torch.arange(0, self.rope_dim, 2, dtype=torch.float64) / self.rope_dim))
        self.rope_scale = 1.0                                   # cos/sin factor on the full-attention layers (YaRN)
        if g("rope.scaling.type") == "yarn":                    # OLMo 3: YaRN on the full layers, plain RoPE on the sliding ones
            factor = float(g("rope.scaling.factor", 1.0) or 1.0)
            orig = int(g("rope.scaling.original_context_length", 0) or 0)
            bf = float(g("rope.scaling.yarn_beta_fast", 32.0) or 32.0)
            bs = float(g("rope.scaling.yarn_beta_slow", 1.0) or 1.0)
            self.inv_freq = _yarn_inv_freq(self.rope_base, self.rope_dim, factor, orig, bf, bs)
            af = g("rope.scaling.attn_factor", None)            # old converters; newer: yarn_attn_factor
            if af is None:
                af = g("rope.scaling.yarn_attn_factor", None)
            self.rope_scale = float(af) if af is not None else 0.1 * math.log(factor) + 1.0
        self.cache = {}
        self.quant = False
        if self.dev.type == "cuda":
            from . import dense_q
            qt = [(n, v) for n, v in W.t.items() if len(v[2]) == 2 and v[3] in dense_q.BLOCK_BYTES]
            fp16 = sum(2 * v[2][0] * v[2][1] for n, v in W.t.items() if len(v[2]) == 2)
            env = os.environ.get("KINDI_DENSE_QUANT", "")
            free = torch.cuda.mem_get_info(self.dev)[0]
            self.quant = quant if quant is not None else (env == "1" or (env != "0" and fp16 > 0.55 * free))

    # ------------------------------------------------------------------ weights
    def t(self, name):
        x = self.cache.get(name)
        if x is None:
            mm, base, ne, ty = self.w.t[name]
            if self.quant and len(ne) == 2:
                from . import dense_q
                if ty in dense_q.BLOCK_BYTES:
                    raw = np.frombuffer(mm, np.uint8, R.Q.nbytes(ty, ne[0]) * ne[1], base)
                    x = dense_q.QMatrix(torch.from_numpy(raw.copy()).to(self.dev), ty, ne[1], ne[0])
                    self.cache[name] = x
                    return x
            x = self.w.get(name)
            self.w.cache.pop(name, None)             # (the decoded fp32 copy is not kept next to the device copy)
            x = x.to(self.dev, self.wdt if x.dim() == 2 else torch.float32)
            if self.keep:
                self.cache[name] = x
        return x

    def qt(self, name):
        """the matrix in the file's blocks on the card for the one-token decoder (the prompt path keeps fp16 matrices when they
        fit); the dense tensor when the file's type has no block kernel"""
        if self.dev.type != "cuda":
            return self.t(name)
        from . import dense_q
        mm, base, ne, ty = self.w.t[name]
        if ty in dense_q.INT8_ONLY and name.startswith("blk.") and len(ne) == 2 and ne[0] % 256 == 0:
            from . import dense_tc                  # (also with quant: t() keeps such a matrix in fp16)
            if not dense_tc.mvq_ok():
                return self.t(name)
        elif self.quant:
            return self.t(name)
        elif len(ne) != 2 or ty not in dense_q.BLOCK_BYTES or ne[0] % dense_q.BLOCK_VALUES[ty]:
            return self.t(name)
        x = self.qcache.get(name)
        if x is None:
            raw = np.frombuffer(mm, np.uint8, R.Q.nbytes(ty, ne[0]) * ne[1], base)
            x = self.qcache[name] = dense_q.QMatrix(torch.from_numpy(raw.copy()).to(self.dev), ty, ne[1], ne[0])
        return x

    def mm(self, x, name):
        w = self.t(name)
        if hasattr(w, "matvec"):
            return w.mm(x)
        return (x.to(w.dtype) @ w.T).float()

    # ------------------------------------------------------------------ layer
    def kv_rows(self, l, cap):
        """the K/V rows layer l keeps for a state of capacity cap: a ring for a sliding-window layer, else cap"""
        if cap and self.window and self.is_local(l) and os.environ.get("KINDI_DENSE_KV_RING", "1") != "0":
            return min(int(cap), self.window + RING_PAD)
        return cap

    def is_local(self, l):
        if self.wkind == "even":
            return l % 2 == 0
        if self.wkind == "pattern":
            return (l + 1) % self.pattern != 0
        if self.wkind == "bool":                                 # OLMo 3: attention.sliding_window_pattern bool array
            return bool(self.wpattern[l]) if self.wpattern and l < len(self.wpattern) else False
        return False

    def rope(self, x, pos, local=False):
        """x (T, heads, d); the first rope_dim dims rotate"""
        rd = self.rope_dim
        inv = self.inv_local if local else self.inv_freq
        ang = (pos[:, None].double() * inv[None, :].to(pos.device)).float()
        c, s = ang.cos()[:, None, :], ang.sin()[:, None, :]
        ms = 1.0 if local else self.rope_scale                 # YaRN attention_factor: full layers only
        if ms != 1.0:
            c, s = c * ms, s * ms
        rot, rest = x[..., :rd], x[..., rd:]
        if self.rope_style == "neox":
            x1, x2 = rot[..., :rd // 2], rot[..., rd // 2:]
            rot = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
        else:
            x1, x2 = rot[..., 0::2], rot[..., 1::2]
            rot = torch.stack([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).flatten(-2)
        return torch.cat([rot, rest], dim=-1)

    def attn(self, l, x, st):
        p = "blk.%d." % l
        T = x.shape[0]
        nh, nkv, hd = self.nh, self.nkv, self.hd
        if self.w.has(p + "attn_qkv.weight"):
            qkv = self.mm(x, p + "attn_qkv.weight")
            q, k, v = qkv[:, :nh * hd], qkv[:, nh * hd:(nh + nkv) * hd], qkv[:, (nh + nkv) * hd:]
        else:
            q, k, v = self.mm(x, p + "attn_q.weight"), self.mm(x, p + "attn_k.weight"), self.mm(x, p + "attn_v.weight")
        if self.bias:
            q, k, v = q + self.t(p + "attn_q.bias"), k + self.t(p + "attn_k.bias"), v + self.t(p + "attn_v.bias")
        if self.qk_norm == "full":                               # OLMo 3: one RMSNorm over nh*hd / nkv*hd, before the heads
            q = R.rms(q, self.t(p + "attn_q_norm.weight"), self.eps)
            k = R.rms(k, self.t(p + "attn_k_norm.weight"), self.eps)
        q, k, v = q.view(T, nh, hd), k.view(T, nkv, hd), v.view(T, nkv, hd)
        if self.qk_norm is True:                                 # Qwen3: per-head RMSNorm (weight of head size)
            q = R.rms(q, self.t(p + "attn_q_norm.weight"), self.eps)
            k = R.rms(k, self.t(p + "attn_k_norm.weight"), self.eps)
        p0 = st["pos"]
        pos = torch.arange(p0, p0 + T, device=self.dev)
        loc = self.is_local(l)
        q, k = self.rope(q, pos, loc), self.rope(k, pos, loc)
        S = p0 + T
        cap = st.get("cap") or 4096
        rows = self.kv_rows(l, st.get("cap"))
        vrot = False
        if st.get("kvq") is not None:                             # the quantized cache (kindi/kvq.py, KINDI_KVQ)
            c = st["kvq"]
            if c.lut is not None and T <= c.rr - c.win:            # the card kernels (V comes back rotated)
                K, V = c.rows_dev(l, p0, k.transpose(0, 1), v.transpose(0, 1))
                vrot = True
            else:
                c.store_torch(l, p0, k.transpose(0, 1), v.transpose(0, 1))
                K, V = c.rows_torch(l, S, p0 - c.win)
            kidx = torch.arange(S, device=self.dev)
        elif rows and rows < cap:                                  # a ring (sliding-window layer, fixed capacity)
            assert T <= rows - self.window, "a pass longer than the ring's margin"
            if l not in st["k"]:
                for n in ("k", "v"):
                    st[n][l] = torch.zeros(nkv, rows, hd, device=self.dev, dtype=self.kvdt)
            slot = pos % rows
            st["k"][l][:, slot], st["v"][l][:, slot] = k.transpose(0, 1).to(self.kvdt), v.transpose(0, 1).to(self.kvdt)
            lo = max(0, p0 - self.window + 1)                     # the oldest key the first query of the pass sees
            kidx = torch.arange(lo, S, device=self.dev)
            K, V = st["k"][l][:, kidx % rows], st["v"][l][:, kidx % rows]
        else:
            if l not in st["k"] or st["k"][l].shape[1] < S:       # the K/V rows of the sequence: fp16, (kv head, position, dim)
                cap = max(S, cap)
                for n in ("k", "v"):
                    new = torch.zeros(nkv, cap, hd, device=self.dev, dtype=self.kvdt)
                    if l in st[n]:
                        new[:, :p0] = st[n][l][:, :p0]
                    st[n][l] = new
            st["k"][l][:, p0:S], st["v"][l][:, p0:S] = k.transpose(0, 1).to(self.kvdt), v.transpose(0, 1).to(self.kvdt)
            kidx = torch.arange(S, device=self.dev)
            K, V = st["k"][l][:, :S], st["v"][l][:, :S]
        qpos = (torch.arange(T, device=self.dev) + (S - T))[:, None]
        kpos = kidx[None, :]
        mask = kpos <= qpos
        if loc and self.window:
            mask = mask & (kpos > qpos - self.window)
        if self.sdpa and self.dev.type == "cuda" and not self.attn_cap and st.get("kvq") is None:      # fp16 K/V, fused attention (the soft cap of Gemma 2 needs the explicit form)
            o = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(0, 1).half()[None], K[None], V[None],
                attn_mask=mask[None, None], scale=1.0 / math.sqrt(hd), enable_gqa=True)
            o = o[0].transpose(0, 1).float().reshape(T, nh * hd)
        else:                    # one K/V head at a time: its query heads share the fp32 copy of its rows (no copy per head)
            rep = nh // nkv
            o = torch.empty(T, nh, hd, device=q.device, dtype=torch.float32)
            # (query rows in blocks: the scores of a block stay near 16 MB however long the context)
            tb = max(16, min(T, (1 << 22) // max(1, rep * K.shape[1])))
            for g in range(nkv):
                kk, vv = K[g].float(), V[g].float()                                             # (keys, d)
                for t0 in range(0, T, tb):
                    t1 = min(T, t0 + tb)
                    s = torch.einsum("thd,sd->hts", q[t0:t1, g * rep:(g + 1) * rep], kk) / math.sqrt(hd)
                    if self.attn_cap:
                        s = self.attn_cap * torch.tanh(s / self.attn_cap)
                    s = s.masked_fill(~mask[None, t0:t1], float("-inf"))
                    o[t0:t1, g * rep:(g + 1) * rep] = torch.einsum("hts,sd->thd", torch.softmax(s, -1), vv)
            if vrot:
                from . import kvq
                o = kvq.unrotate(o)
            o = o.reshape(T, nh * hd)
        return self.mm(o, p + "attn_output.weight")

    def ffn(self, l, x):
        p = "blk.%d." % l
        if self.w.has(p + "ffn_gate.weight"):
            g, u = self.mm(x, p + "ffn_gate.weight"), self.mm(x, p + "ffn_up.weight")
        else:
            g, u = self.mm(x, p + "ffn_up.weight").chunk(2, dim=-1)
        g = F.gelu(g, approximate="tanh") if self.gemma else F.silu(g)
        return self.mm(g * u, p + "ffn_down.weight")

    # ------------------------------------------------------------------ model
    @staticmethod
    def new_state(cap=None):
        """cap: positions the K/V cache holds (the card decoder's graph needs a fixed one)"""
        return {"pos": 0, "k": {}, "v": {}, "cap": cap}

    def kvq_ok(self):
        """the quantized K/V cache serves this model: head size 64 / 128 / 256, groups of 1 / 2 / 4 / 8 query heads, no
        sliding windows and no attention soft cap; NVIDIA cards only (not validated on AMD in 1.3)"""
        from . import kvq
        from .qx_gpu import is_hip
        return not is_hip() and not self.window and not self.attn_cap and kvq.supported(self.hd, self.nh // self.nkv)

    def weight_bytes(self):
        """bytes of the weights on the card once the decoder and the prompt path hold them: the file's blocks where t()
        keeps them (quant), else an fp16 copy for the prompt path plus the blocks qt() keeps for the decoder"""
        from . import dense_q
        tot = 0
        for name, (mm, base, ne, ty) in self.w.t.items():
            n = 1
            for x in ne:
                n *= int(x)
            if len(ne) != 2:
                tot += 4 * n
                continue
            blk = R.Q.nbytes(ty, ne[0]) * ne[1] if ty in dense_q.BLOCK_BYTES and ne[0] % dense_q.BLOCK_VALUES[ty] == 0 else 0
            tot += blk if (self.quant and blk) else 2 * n + blk
        return tot

    def kv_fit(self, cap, free=None):
        """the context plan of a card: (bytes the weights and an fp16 K/V cache of cap positions need, the same with the
        4-bit quantized cache (None when kvq_ok() is False), the card's free bytes). Both sums carry FIT_RESERVE for the
        prompt buffers and workspace, and the scratch of a prompt chunk at the end of the context (dense_dec.chunk_scratch,
        the engine's chunk size), which grows with it, above the CHUNK_COVERED bytes the reserve was measured to hold. free: the card's free memory now (default: torch.cuda.mem_get_info)."""
        from . import kvq
        from .dense_dec import chunk_scratch
        from .dense_gen import CHUNK, TC_N
        if free is None:
            free = torch.cuda.mem_get_info(self.dev)[0]
        w = self.weight_bytes() + FIT_RESERVE + max(0, chunk_scratch(self, cap, max(CHUNK, TC_N)) - CHUNK_COVERED)
        kv16 = sum(2 * self.nkv * self.kv_rows(l, cap) * self.hd * 2 for l in range(self.L))
        q4 = kvq.Cache.estimate(self.L, self.nkv, self.hd, cap, 4, kvq.window()) if self.kvq_ok() else None
        return w + kv16, (None if q4 is None else w + q4), int(free)

    def kvq_max_ctx(self, free):
        """the largest context (a multiple of the key group) whose 4-bit cache fits in free bytes by kv_fit; 0 when none"""
        from . import kvq
        lo, hi = 0, max(1, self.ctx_train or 1 << 20) // kvq.G + 1
        while lo < hi:                                          # (kv_fit grows with the context)
            mid = (lo + hi + 1) // 2
            if self.kv_fit(mid * kvq.G, free)[1] <= free:
                lo = mid
            else:
                hi = mid - 1
        return lo * kvq.G

    def kvq_state(self, cap, bits=None, win=None):
        """a state with the quantized K/V cache (kindi/kvq.py) when bits (default KINDI_KVQ) is 3 or 4 and the model allows
        it (kvq_ok()); else a plain state"""
        from . import kvq
        bits = kvq.mode() if bits is None else bits
        st = self.new_state(cap)
        if bits and cap and self.kvq_ok():
            st["kvq"] = kvq.Cache(self.L, self.nkv, self.hd, cap, bits, kvq.window() if win is None else win, self.dev)
        return st

    def logits(self, ids, state=None, last_only=True, head=True, embeds=None):
        """logits (vocab,) of the last position (or (T, vocab)) for the ids appended to the state; head=False: only
        the state advances (a prompt chunk that is not the last). embeds: (rows [R, H], {index: row}) replaces the
        token embedding of those positions of ids (Molmo3 image rows)"""
        st = state if state is not None else self.new_state()
        ids = torch.as_tensor(list(ids), dtype=torch.long)
        h = self.w.rows("token_embd.weight", ids.tolist()).to(self.dev)
        if embeds is not None:
            rows, where = embeds
            for t, r in where.items():
                h[t] = rows[r].to(device=h.device, dtype=h.dtype)
        if self.gemma:
            h = h * math.sqrt(self.H)
        with torch.no_grad():
            for l in range(self.L):
                p = "blk.%d." % l
                xin = R.rms(h, self.t(p + "attn_norm.weight"), self.eps) if self.pre_norm else h
                a = self.attn(l, xin, st)
                if self.gemma or self.post_norm:                # Gemma: after the sublayer too; OLMo 3: only after it
                    a = R.rms(a, self.t(p + "post_attention_norm.weight"), self.eps)
                h = h + a
                xin = R.rms(h, self.t(p + "ffn_norm.weight"), self.eps) if self.pre_norm else h
                f = self.ffn(l, xin)
                if self.gemma or self.post_norm:
                    f = R.rms(f, self.t(p + "post_ffw_norm.weight"), self.eps)
                h = h + f
            st["pos"] += len(ids)
            if not head:
                return None
            h = R.rms(h[-1:] if last_only else h, self.t("output_norm.weight"), self.eps)
            out = self.mm(h, "token_embd.weight" if self.tied else "output.weight")
            if self.final_cap:
                out = self.final_cap * torch.tanh(out / self.final_cap)
        return out[0] if last_only else out

    def generate(self, ids, n):
        st = self.new_state()
        out = []
        z = self.logits(ids, st)
        for _ in range(n):
            t = int(z.argmax())
            out.append(t)
            z = self.logits([t], st)
        return out
