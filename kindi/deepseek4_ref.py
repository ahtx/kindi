"""DeepSeek-V4-Flash (deepseek4, K160) CPU reference on our GGUF.

The kernel math is adapted from `deepseek-v4-in-c/tools/dsv4_ref.py`
(SPDX-License-Identifier: Apache-2.0, Copyright the deepseek-v4-in-c authors),
which reimplements DeepSeek's `inference/model.py` in plain PyTorch. The GGUF
loader, the K160 tensor map and the token loop are this repo's.

The file is 57.46 GB (dense 8.77 GB, experts 48.70 GB); the reference keeps the
dense in half precision and decodes only the six routed experts of each layer,
so it peaks around 20 GB and never maps the whole expert set resident. It is an
oracle, not the engine: slow, one token at a time, and only the first 512
compressed rows (the indexer top-k is the long-context path).

Run:
    python kindi/deepseek4_ref.py --ids 100,200,300 --save-logits out.npz
"""
import argparse
import mmap
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kindi import qwen4exp_quant as Q
from kindi.gguf import GGUF

torch.set_grad_enabled(False)

# KINDI_REF_KV_F16=1 rounds every KV cache write through f16 before it is read
# back, so the CPU oracle can measure how much this model amplifies KV storage
# precision. It shares no code with the GPU cache - a cross-check, not a port.
_KV_DTYPE = torch.float16 if os.environ.get("KINDI_REF_KV_F16") == "1" else None


# ---------------------------------------------------------------- RMSNorm ---
def rmsnorm(x, weight, eps):
    x = x.float()
    var = x.square().mean(-1, keepdim=True)
    return weight.float() * (x * torch.rsqrt(var + eps))


def swiglu(gate, up, limit):
    gate = gate.float()
    up = up.float()
    if limit > 0:
        up = torch.clamp(up, min=-limit, max=limit)
        gate = torch.clamp(gate, max=limit)
    return torch.nn.functional.silu(gate) * up


# ------------------------------------------------------------------ router ---
def route(logits, bias, tid2eid, token_ids, topk, route_scale):
    scores = torch.nn.functional.softplus(logits.float()).sqrt()
    original = scores
    if bias is not None:
        scores = scores + bias.float()
    if tid2eid is not None:
        indices = tid2eid[token_ids].long()
    else:
        indices = scores.topk(topk, dim=-1)[1]
    weights = original.gather(1, indices)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights * route_scale, indices


# --------------------------------------------------------------- YaRN RoPE ---
def freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
    import math
    def correction_dim(num_rot):
        return dim * math.log(original_seq_len / (num_rot * 2 * math.pi)) / (2 * math.log(base))
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0 and factor > 1:
        low = max(math.floor(correction_dim(beta_fast)), 0)
        high = min(math.ceil(correction_dim(beta_slow)), dim - 1)
        if low == high:
            high += 0.001
        ramp = (torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)
        smooth = 1 - torch.clamp(ramp, 0, 1)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    t = torch.arange(seqlen, dtype=torch.float32)
    return torch.polar(torch.ones(seqlen, dim // 2), torch.outer(t, freqs))


def apply_rope(x, fc, inverse=False):
    c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    if inverse:
        fc = fc.conj()
    return torch.view_as_real(c * fc).flatten(-2)


# ------------------------------------------------------------------- mHC ----
def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc, iters, eps):
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (mixes[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).reshape(
        *mixes.shape[:-1], hc, hc)
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def hc_pre(x, hc_fn, hc_scale, hc_base, hc, norm_eps, hc_eps, iters):
    flat = x.reshape(-1).float()
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    mixes = (hc_fn.float() @ flat) * rsqrt
    pre, post, comb = hc_split_sinkhorn(mixes, hc_scale, hc_base, hc, iters, hc_eps)
    return (pre.unsqueeze(-1) * x.float()).sum(dim=0), post, comb


def hc_post(x, residual, post, comb, hc):
    return post.unsqueeze(-1) * x.float().unsqueeze(-2) \
         + (comb.unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(dim=-3)


def hc_head(x, hc_fn, hc_scale, hc_base, hc, norm_eps, hc_eps):
    flat = x.reshape(-1).float()
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    mixes = (hc_fn.float() @ flat) * rsqrt
    pre = torch.sigmoid(mixes * hc_scale[0] + hc_base) + hc_eps
    return (pre.unsqueeze(-1) * x.float()).sum(dim=0)


# -------------------------------------------------------- sparse attention ---
def sparse_attn(q, kv, attn_sink, topk_idxs, scale):
    h, d = q.shape
    out = torch.zeros(h, d, dtype=torch.float32)
    valid = topk_idxs >= 0
    idx = topk_idxs.clamp(min=0)
    gathered = kv[idx].float()
    for i in range(h):
        s = (q[i].float() * gathered).sum(-1) * scale
        s = torch.where(valid, s, torch.full_like(s, float("-inf")))
        mx = s.max()
        if torch.isinf(mx) and mx < 0:
            e = torch.zeros_like(s)
        else:
            e = torch.exp(s - mx)
            e = torch.where(valid, e, torch.zeros_like(e))
        denom = e.sum() + torch.exp(attn_sink[i].float() - mx)
        out[i] = (e.unsqueeze(-1) * gathered).sum(0) / denom
    return out


class CompressorState:
    def __init__(self, ratio, head_dim):
        self.ratio = ratio
        self.overlap = (ratio == 4)
        self.coff = 1 + self.overlap
        w = self.coff * head_dim
        n = self.coff * ratio
        self.kv = torch.zeros(n, w)
        self.score = torch.full((n, w), float("-inf"))
        self.d = head_dim


def compress_step(cs, kv, score, ape, pos):
    r, d, ov = cs.ratio, cs.d, cs.overlap
    phase = pos % r
    score = score + ape[phase]
    slot = (r + phase) if ov else phase
    cs.kv[slot] = kv
    cs.score[slot] = score
    if (pos + 1) % r != 0:
        return None
    if ov:
        k_sel = torch.cat([cs.kv[:r, :d], cs.kv[r:, d:]], dim=0)
        s_sel = torch.cat([cs.score[:r, :d], cs.score[r:, d:]], dim=0)
        out = (k_sel * s_sel.softmax(dim=0)).sum(dim=0)
        cs.kv[:r] = cs.kv[r:].clone()
        cs.score[:r] = cs.score[r:].clone()
    else:
        out = (cs.kv * cs.score.softmax(dim=0)).sum(dim=0)
    return out


# ------------------------------------------------------------- GGUF loader ---
class Weights:
    def __init__(self, path):
        self.path = path
        self.g = GGUF(path)
        kv = self.g.kv
        self.kv = kv
        h = lambda k: kv["deepseek4." + k]  # noqa: E731
        self.cfg = dict(
            hidden=int(h("embedding_length")),
            n_layer=int(h("block_count")),
            n_head=int(h("attention.head_count")),
            n_kv=int(h("attention.head_count_kv")),
            head_dim=int(h("attention.key_length")),
            qk_rope=int(h("rope.dimension_count")),
            q_lora=int(h("attention.q_lora_rank")),
            o_lora=int(h("attention.output_lora_rank")),
            o_groups=int(h("attention.output_group_count")),
            window=int(h("attention.sliding_window")),
            n_expert=0,           # from the tensor, the metadata says 256 but the file is 160
            topk=int(h("expert_used_count")),
            ff_exp=int(h("expert_feed_forward_length")),
            share=int(h("expert_shared_count")),
            route_scale=float(h("expert_weights_scale")),
            rms_eps=float(h("attention.layer_norm_rms_epsilon")),
            hc=int(h("hyper_connection.count")),
            sinkhorn=int(h("hyper_connection.sinkhorn_iterations")),
            hc_eps=float(h("hyper_connection.epsilon")),
            hash_layers=int(h("hash_layer_count")),
            n_ctx=int(h("context_length")),
            rope_base=float(h("rope.freq_base")),
            compress_base=float(h("attention.compress_rope_freq_base")),
            factor=float(h("rope.scaling.factor")),
            orig_ctx=int(h("rope.scaling.original_context_length")),
            beta_fast=float(h("rope.scaling.yarn_beta_fast")),
            beta_slow=float(h("rope.scaling.yarn_beta_slow")),
        )
        if "deepseek4.attention.indexer.top_k" in kv:
            self.cfg["indexer_top_k"] = int(h("attention.indexer.top_k"))
            self.cfg["indexer_head"] = int(h("attention.indexer.head_count"))
            self.cfg["indexer_dim"] = int(h("attention.indexer.key_length"))
        self.cfg["ratios"] = list(h("attention.compress_ratios"))
        self.cfg["swiglu"] = float(h("swiglu_clamp_exp")[0])
        self.cfg["vocab"] = int(h("vocab_size"))
        self.t = {}
        for name, ne, ty, off in self.g.tensors:
            self.t[name] = (tuple(int(x) for x in ne), int(ty), int(off))
        self.cfg["n_expert"] = int(self.t["blk.0.ffn_gate_exps.weight"][0][2])
        self._fh = open(path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._dense = {}

    def close(self):
        try:
            self._mm.close(); self._fh.close()
        except Exception:
            pass

    def raw(self, name):
        ne, ty, off = self.t[name]
        n = int(np.prod(ne))
        nbytes = n * 4 if ty == 26 else Q.nbytes(ty, ne[0]) * (n // ne[0])
        b = self.g.data_start + off
        return self._mm[b:b + nbytes], ne, ty

    def dense(self, name, dtype=torch.float16):
        key = (name, dtype)
        if key in self._dense:
            return self._dense[key]
        ne, ty, off = self.t[name]
        if ty == 26:
            v = torch.from_numpy(np.frombuffer(self.raw(name)[0], np.int32).reshape(ne[1], ne[0]).copy())
            self._dense[key] = v
            return v
        b, _, _ = self.raw(name)
        n = int(np.prod(ne))
        x = Q.decode(ty, b, n).astype(np.float32)
        # GGUF rows are ne0 contiguous; the math wants [out=ne1, in=ne0]
        x = torch.from_numpy(x.reshape(ne[1], ne[0]) if len(ne) > 1 else x)
        v = x.to(dtype)
        self._dense[key] = v
        return v

    def expert(self, layer, which, eid):
        """gate = w1, up = w3, down = w2; returns [out, in] float32."""
        names = {"w1": "ffn_gate_exps", "w3": "ffn_up_exps", "w2": "ffn_down_exps"}
        name = "blk.%d.%s.weight" % (layer, names[which])
        ne, ty, off = self.t[name]
        cols, rows = ne[0], ne[1]
        rb = Q.nbytes(ty, cols)
        b = self.g.data_start + off + rb * rows * eid
        raw = self._mm[b:b + rb * rows]
        x = Q.decode(ty, raw, cols * rows).astype(np.float32)
        return torch.from_numpy(x.reshape(rows, cols))

    def embed(self, tok):
        ne, ty, off = self.t["token_embd.weight"]
        rb = Q.nbytes(ty, ne[0])
        b = self.g.data_start + off + rb * tok
        x = Q.decode(ty, self._mm[b:b + rb], ne[0]).astype(np.float32)
        return torch.from_numpy(x)


# ------------------------------------------------------------------- model ---
class Model:
    def __init__(self, path, verbose=True):
        self.W = Weights(path)
        self.c = self.W.cfg
        d = self.c["hidden"]
        rope_len = min(self.c["n_ctx"], int(os.environ.get("KINDI_DSV4_ROPE_LEN", "131072")))
        self.fc_plain = freqs_cis(self.c["qk_rope"], rope_len, 0, self.c["rope_base"],
                                  1.0, 0.0, 0.0)
        self.fc_comp = freqs_cis(self.c["qk_rope"], rope_len, self.c["orig_ctx"],
                                 self.c["compress_base"], self.c["factor"],
                                 self.c["beta_fast"], self.c["beta_slow"])
        self.maxpos = int(os.environ.get("KINDI_DSV4_MAXPOS", "16384"))
        self.hc = self.c["hc"]
        self.caches = {}
        self.uv = None
        self.pos = 0
        if verbose:
            print("deepseek4 ref: L%d H%d hd%d q_lora%d o_lora%d/%d experts %d top%d ratios %s"
                  % (self.c["n_layer"], d, self.c["head_dim"], self.c["q_lora"],
                     self.c["o_lora"], self.c["o_groups"], self.c["n_expert"], self.c["topk"],
                     self.c["ratios"][:8]), flush=True)

    def _attrs(self, l):
        p = "blk.%d." % l
        W = self.W
        a = dict(
            wq_a=W.dense(p + "attn_q_a.weight"), q_norm=W.dense(p + "attn_q_a_norm.weight", torch.float32),
            wq_b=W.dense(p + "attn_q_b.weight"), wkv=W.dense(p + "attn_kv.weight"),
            kv_norm=W.dense(p + "attn_kv_a_norm.weight", torch.float32),
            sink=W.dense(p + "attn_sinks.weight", torch.float32),
            norm=W.dense(p + "attn_norm.weight", torch.float32),
            ffn_norm=W.dense(p + "ffn_norm.weight", torch.float32),
            hc_attn_fn=W.dense(p + "hc_attn_fn.weight", torch.float32),
            hc_attn_scale=W.dense(p + "hc_attn_scale.weight", torch.float32),
            hc_attn_base=W.dense(p + "hc_attn_base.weight", torch.float32),
            hc_ffn_fn=W.dense(p + "hc_ffn_fn.weight", torch.float32),
            hc_ffn_scale=W.dense(p + "hc_ffn_scale.weight", torch.float32),
            hc_ffn_base=W.dense(p + "hc_ffn_base.weight", torch.float32),
            gate=W.dense(p + "ffn_gate_inp.weight", torch.float32),
            w1=W.dense(p + "ffn_gate_shexp.weight"),
            w3=W.dense(p + "ffn_up_shexp.weight"),
            w2=W.dense(p + "ffn_down_shexp.weight"),
        )
        if l < self.c["hash_layers"]:
            a["tid2eid"] = W.dense(p + "ffn_gate_tid2eid.weight")
            a["gate_bias"] = None
        else:
            a["tid2eid"] = None
            a["gate_bias"] = W.dense(p + "exp_probs_b.bias", torch.float32)
        r = self.c["ratios"][l]
        a["ratio"] = r
        if r:
            a["c_wkv"] = W.dense(p + "attn_compressor_kv.weight")
            a["c_wgate"] = W.dense(p + "attn_compressor_gate.weight")
            a["c_ape"] = W.dense(p + "attn_compressor_ape.weight", torch.float32)
            a["c_norm"] = W.dense(p + "attn_compressor_norm.weight", torch.float32)
        if p + "attn_output_a.weight" in W.t:
            a["wo_a"] = W.dense(p + "attn_output_a.weight")
            a["wo_b"] = W.dense(p + "attn_output_b.weight")
        return a

    def _attention(self, x, a, l, pos, cache, cs, n_comp):
        c = self.c
        hd, rd, H = c["head_dim"], c["qk_rope"], c["n_head"]
        eps = c["rms_eps"]
        qr = rmsnorm(x @ a["wq_a"].float().T, a["q_norm"], eps)
        q = (qr @ a["wq_b"].float().T).reshape(H, hd)
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)
        fc = self.fc_comp if a["ratio"] else self.fc_plain
        q = torch.cat([q[:, :hd - rd], apply_rope(q[:, hd - rd:], fc[pos])], dim=-1)
        kv = rmsnorm(x @ a["wkv"].float().T, a["kv_norm"], eps)
        kv = torch.cat([kv[:hd - rd], apply_rope(kv[hd - rd:], fc[pos])], dim=-1)
        win = c["window"]
        cache[pos % win] = kv.to(_KV_DTYPE).float() if _KV_DTYPE is not None else kv
        if os.environ.get("KINDI_REF_KV_DUMP") and l == 0 and pos == 0:
            p = os.environ["KINDI_REF_KV_DUMP"]
            np.save(p + ".src.npy", kv.detach().float().numpy())
            np.save(p + ".stored.npy", cache[pos % win].detach().float().numpy())
            print("kv dump: src %s %s  stored %s %s  KV_DTYPE %s"
                  % (tuple(kv.shape), kv.dtype, tuple(cache[pos % win].shape),
                     cache.dtype, _KV_DTYPE), flush=True)
        if a["ratio"]:
            ck = x @ a["c_wkv"].float().T
            csc = x @ a["c_wgate"].float().T
            pooled = compress_step(cs, ck, csc, a["c_ape"], pos)
            if pooled is not None:
                pooled = rmsnorm(pooled, a["c_norm"], eps)
                pooled = torch.cat([pooled[:hd - rd],
                                    apply_rope(pooled[hd - rd:], fc[pos + 1 - a["ratio"]])], dim=-1)
                if win + n_comp[0] >= cache.shape[0]:
                    raise RuntimeError("reference compressed cache full; use the indexer path")
                cache[win + n_comp[0]] = (pooled.to(_KV_DTYPE).float()
                                          if _KV_DTYPE is not None else pooled)
                n_comp[0] += 1
        n = min(pos + 1, win)
        idxs = [(pos - k) % win for k in range(n)] + [-1] * (win - n)
        idxs += [win + i for i in range(n_comp[0])]
        o = sparse_attn(q, cache, a["sink"], torch.tensor(idxs, dtype=torch.long), hd ** -0.5)
        o = torch.cat([o[:, :hd - rd], apply_rope(o[:, hd - rd:], fc[pos], inverse=True)], dim=-1)
        g, gr = c["o_groups"], c["o_lora"]
        gw = H * hd // g
        o = o.reshape(g, gw)
        wo_a = a["wo_a"].float().reshape(g, gr, gw)
        o = torch.einsum("gd,grd->gr", o, wo_a).reshape(-1)
        return o @ a["wo_b"].float().T

    def _ffn(self, x, a, l, tok):
        c = self.c
        logits = (x.unsqueeze(0) @ a["gate"].float().T)
        w, idx = route(logits, a["gate_bias"], a["tid2eid"], torch.tensor([tok]),
                       c["topk"], c["route_scale"])
        y = torch.zeros(c["hidden"])
        W = self.W
        for k in range(c["topk"]):
            e = int(idx[0, k])
            g_ = x @ W.expert(l, "w1", e).T
            u_ = x @ W.expert(l, "w3", e).T
            y = y + float(w[0, k]) * (swiglu(g_, u_, c["swiglu"]) @ W.expert(l, "w2", e).T)
        gs = x @ a["w1"].float().T
        us = x @ a["w3"].float().T
        return y + swiglu(gs, us, c["swiglu"]) @ a["w2"].float().T

    def forward(self, ids):
        c = self.c
        h = self.W.embed(int(ids[0])).repeat(self.hc, 1) if self.uv is None else self.uv
        hc = self.hc
        for l in range(c["n_layer"]):
            a = self._attrs(l)
            residual = h
            x, post, comb = hc_pre(h, a["hc_attn_fn"], a["hc_attn_scale"], a["hc_attn_base"],
                                   hc, c["rms_eps"], c["hc_eps"], c["sinkhorn"])
            x = rmsnorm(x, a["norm"], c["rms_eps"])
            key = l
            if key not in self.caches:
                cap = (self.maxpos // a["ratio"] + 16) if a["ratio"] else 0
                self.caches[key] = (torch.zeros(c["window"] + cap, c["head_dim"]),
                                    CompressorState(a["ratio"], c["head_dim"]) if a["ratio"] else None,
                                    [0])
            cache, cs, nc = self.caches[key]
            # one token per call at the same position: use the caller's pos via self.pos
            x = self._attention(x, a, l, self.pos, cache, cs, nc)
            h = hc_post(x, residual, post, comb, hc)
            residual = h
            x, post, comb = hc_pre(h, a["hc_ffn_fn"], a["hc_ffn_scale"], a["hc_ffn_base"],
                                   hc, c["rms_eps"], c["hc_eps"], c["sinkhorn"])
            x = rmsnorm(x, a["ffn_norm"], c["rms_eps"])
            x = self._ffn(x, a, l, int(ids[0]))
            h = hc_post(x, residual, post, comb, hc)
        flat = h.reshape(-1)
        head_fn = self.W.dense("output_hc_fn.weight", torch.float32)
        head_scale = self.W.dense("output_hc_scale.weight", torch.float32)
        head_base = self.W.dense("output_hc_base.weight", torch.float32)
        h = hc_head(h, head_fn, head_scale, head_base, hc, c["rms_eps"], c["hc_eps"])
        h = rmsnorm(h, self.W.dense("output_norm.weight", torch.float32), c["rms_eps"])
        return h @ self.W.dense("output.weight").float().T

    def reset(self):
        self.caches = {}
        self.uv = None
        self.pos = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--ids", default="100")
    ap.add_argument("--save-logits", default="")
    ap.add_argument("--max", type=int, default=1)
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",") if x.strip()]
    m = Model(a.model)
    outs = []
    t0 = time.time()
    for step, tok in enumerate(ids[:a.max]):
        m.pos = step
        lg = m.forward([tok])
        outs.append(lg.float().numpy())
        top = np.argsort(-outs[-1])[:5].tolist()
        print("pos %d tok %d -> argmax %d top5 %s (%.1f s)" % (
            step, tok, int(np.argmax(outs[-1])), top, time.time() - t0), flush=True)
    if a.save_logits:
        np.savez(a.save_logits, ids=np.asarray(ids[:len(outs)]), logits=np.stack(outs))
        print("saved", a.save_logits)


if __name__ == "__main__":
    main()
