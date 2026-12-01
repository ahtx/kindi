"""CPU reference forward pass for sensenova_loop GGUF files (SenseNova-Loop-9B), fp32 with PyTorch.

The correctness reference for Kindi's Loop engine. It reuses the qwen35 reference (kindi.qwen35moe_ref, itself on
kindi.qwen4exp_ref) for the Gated DeltaNet layers and the gated attention, which the Loop backbone shares with
Qwen3.5-9B, and adds what SenseNova Loop changes (from its published config and modeling code, read for the math
only):

- the execution plan: physical layers 0..start-1, then start..end-1 count times, then end..L-1 (4, 28, 2: 56
  layer executions from 32 layers). Every execution has its own cache (attention K/V, convolution and delta-rule
  state); the weights are shared.
- two-stream mHC on the layers start..end-1: entering the first of them the hidden state becomes 2 equal streams;
  before each sublayer (attention / Gated DeltaNet, then the FFN) a router reads the RMS-normed (no weight, eps 1e-6)
  concatenated streams: logits = W x + b (8 values, FP32): pre = sigmoid(logits[0:2]) (the sublayer input is the
  pre-weighted sum of the streams), post = 2 sigmoid(logits[2:4]), mix = Sinkhorn(logits[4:8] as 2x2, 20 iterations
  in log space, rows then columns). The streams become mix @ streams + post * sublayer output. Leaving the last of
  them, the streams are averaged. Each pass through the loop enters and leaves again.
- a dense SwiGLU FFN (no experts).

GGUF layout of this file: attn_qkv_gate = [attn_qkv | attn_gate] rows (Gated DeltaNet's qkv and z projections),
ssm_beta_alpha = [beta | alpha] rows; mHC routers in blk.N.hc_attn_fn / hc_ffn_fn (weight [8, 2H], bias [8]); the
MTP block is the last block (nextn)."""
import math
import os
import sys

import torch

from kindi import qwen35moe_ref as A
from kindi import qwen4exp_ref as R
from kindi.qwen4exp_ref import rms

# layouts of the fused tensors (fixed by the token gate)
QKVZ = os.environ.get("KINDI_LOOP_QKVZ", "cat")        # attn_qkv_gate rows: "cat" = [qkv | z]
BA = os.environ.get("KINDI_LOOP_BA", "ba")             # ssm_beta_alpha rows: "ba" = [beta | alpha], "ab"


def plan(start, end, count, L):
    return list(range(start)) + list(range(start, end)) * count + list(range(end, L))


def yarn(base, dim, kind, factor, orig, beta_fast=32.0, beta_slow=1.0):
    """(inv_freq [dim / 2] fp64, mscale): plain RoPE, or YaRN (the Loop file: factor 2 over 262,144 positions). YaRN
    keeps the high frequencies, divides the low ones by factor, ramps between the correction dims of beta_fast and
    beta_slow rotations, and scales cos and sin by 0.1 ln(factor) + 1 (the published YaRN method)"""
    pos = base ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
    if kind != "yarn" or factor <= 1.0:
        return 1.0 / pos, 1.0

    def corr(rot):
        return dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(base))
    lo, hi = max(math.floor(corr(beta_fast)), 0), min(math.ceil(corr(beta_slow)), dim - 1)
    ramp = ((torch.arange(dim // 2, dtype=torch.float64) - lo) / max(hi - lo, 1e-3)).clamp(0, 1)
    keep = 1.0 - ramp                                   # 1: extrapolate (the original frequency)
    inv = (1.0 / (factor * pos)) * (1 - keep) + (1.0 / pos) * keep
    return inv, 0.1 * math.log(factor) + 1.0


def sinkhorn(lg, it):
    for _ in range(it):
        lg = lg - torch.logsumexp(lg, -1, keepdim=True)
        lg = lg - torch.logsumexp(lg, -2, keepdim=True)
    return lg.exp()


class Model(A.Model):
    def __init__(self, path, split=True):
        """split: decode the fused tensors now (the CPU reference); the card engine splits them itself"""
        self.w = W = R.Weights(path)
        kv = W.kv
        a = kv["general.architecture"]
        if a != "sensenova_loop":
            raise ValueError("not a sensenova_loop file: %s" % a)
        g = lambda k: kv["%s.%s" % (a, k)]     # noqa: E731
        self.arch = a
        self.H = g("embedding_length")
        self.nextn = int(kv.get("%s.nextn_predict_layers" % a, 0) or 0)
        self.loop = (g("loop.start"), g("loop.end"), g("loop.count"))
        self.mhc = (g("mhc.start"), g("mhc.end"), g("mhc.streams"), g("mhc.iterations"))
        self.mhc_pre_scale = float(kv.get(a + ".mhc.pre_scale", 1.0))
        assert not kv.get(a + ".mhc.fixed_identity", False), "fixed-identity mHC is not supported"
        # physical layers: block_count counts the executions + the MTP block. The file names the layers after the
        # loop by their execution index (physical 28..31 are blk.52..55) and the MTP block blk.56
        idx = sorted({int(n.split(".")[1]) for n in W.t if n.startswith("blk.")})
        self.L = len(idx) - self.nextn
        self.mtp_block = idx[-1] if self.nextn else None
        self.plan = plan(self.loop[0], self.loop[1], self.loop[2], self.L)
        self.shift = (self.loop[2] - 1) * (self.loop[1] - self.loop[0])     # physical l >= end: blk.(l + shift)
        self.interval = g("full_attention_interval")
        self.nh, self.nkv, self.hd = g("attention.head_count"), g("attention.head_count_kv"), g("attention.key_length")
        self.rope_dim, self.rope_base = g("rope.dimension_count"), g("rope.freq_base")
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.hc = 1
        self.ssm_groups, self.ssm_state = g("ssm.group_count"), g("ssm.state_size")
        self.ssm_heads = g("ssm.time_step_rank")
        self.ple_layers = []
        self.ple_n = 2
        self.ple_eos = kv.get("tokenizer.ggml.eos_token_id", 0)
        self.gdn_heads = os.environ.get("KINDI_LOOP_GDN_HEADS", "tile")
        self.q_layout = "head"
        self.inv_freq, self.mscale = yarn(self.rope_base, self.rope_dim, kv.get(a + ".rope.scaling.type"),
                                          float(kv.get(a + ".rope.scaling.factor", 1.0) or 1.0),
                                          int(kv.get(a + ".rope.scaling.original_context_length", 0) or 0))
        if split:
            self._split_fused()

    def _split_fused(self):
        """the fused GGUF tensors under the names of the qwen35 reference (cached fp32 row ranges)"""
        W = self.w
        nk, nv, dk = self.ssm_groups, self.ssm_heads, self.ssm_state
        for l in range(self.L):
            p = "blk.%d." % self.bn(l)
            if p + "attn_qkv_gate.weight" in W.t:
                full = W.get(p + "attn_qkv_gate.weight")
                n_qkv = 2 * nk * dk + nv * dk
                assert QKVZ == "cat"
                W.cache[p + "attn_qkv.weight"], W.cache[p + "attn_gate.weight"] = full[:n_qkv], full[n_qkv:]
                ba = W.get(p + "ssm_beta_alpha.weight")
                b, a = (ba[:nv], ba[nv:]) if BA == "ba" else (ba[nv:], ba[:nv])
                W.cache[p + "ssm_beta.weight"], W.cache[p + "ssm_alpha.weight"] = b, a
                for n in ("attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"):
                    W.t[p + n + ".weight"] = W.t[p + "attn_qkv_gate.weight"]
                del W.cache[p + "attn_qkv_gate.weight"], W.cache[p + "ssm_beta_alpha.weight"]

    def bn(self, l):
        """the GGUF block number of physical layer l"""
        return l if l < self.loop[1] else l + self.shift

    # ------------------------------------------------------------------ mHC
    def router(self, Rs, name):
        """Rs [T, s, H] -> (branch input [T, H], post [T, s], mix [T, s, s])"""
        T, s, H = Rs.shape
        flat = Rs.reshape(T, s * H)
        n = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + 1e-6)
        lg = n @ self.w.get(name + ".weight").T + self.w.get(name + ".bias")
        pre = torch.sigmoid(lg[:, :s])
        post = 2 * torch.sigmoid(lg[:, s:2 * s])
        mix = sinkhorn(lg[:, 2 * s:].reshape(T, s, s), self.mhc[3])
        branch = torch.einsum("ts,tsh->th", pre, Rs) * self.mhc_pre_scale
        return branch, post, mix

    @staticmethod
    def merge(Rs, out, post, mix):
        return torch.einsum("tij,tjh->tih", mix, Rs) + post[:, :, None] * out[:, None, :]

    def rope(self, x, pos):
        """NeoX rotation of the first rope_dim dims with the YaRN frequencies and cos / sin scaled by mscale"""
        half = self.rope_dim // 2
        ang = (pos[:, None].double() * self.inv_freq[None, :]).float()
        c, s = (ang.cos() * self.mscale)[:, None, :], (ang.sin() * self.mscale)[:, None, :]
        x1, x2, rest = x[..., :half], x[..., half:self.rope_dim], x[..., self.rope_dim:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, rest], dim=-1)

    def ffn(self, l, x):
        W = self.w
        p = "blk.%d." % l
        return (torch.nn.functional.silu(x @ W.get(p + "ffn_gate.weight").T) * (x @ W.get(p + "ffn_up.weight").T)) \
            @ W.get(p + "ffn_down.weight").T

    def op(self, l, x, st):
        return self.attn(l, x, st) if (l + 1) % self.interval == 0 else self.gdn(l, x, st)

    # ------------------------------------------------------------------ forward
    def logits(self, ids, last_n=None, log=None, state=None, streams=None):
        W = self.w
        ids = list(ids)
        st = state
        ms, me, s = self.mhc[0], self.mhc[1], self.mhc[2]
        with torch.no_grad():
            h = W.rows("token_embd.weight", ids)
            Rs = None
            for v, l in enumerate(self.plan):
                vs = self._visit(st, v)
                b_ = self.bn(l)
                p = "blk.%d." % b_
                if ms <= l < me:
                    if l == ms:
                        Rs = h[:, None, :].repeat(1, s, 1)
                    b, post, mix = self.router(Rs, p + "hc_attn_fn")
                    Rs = self.merge(Rs, self.op(b_, rms(b, W.get(p + "attn_norm.weight"), self.eps), vs), post, mix)
                    b, post, mix = self.router(Rs, p + "hc_ffn_fn")
                    Rs = self.merge(Rs, self.ffn(b_, rms(b, W.get(p + "post_attention_norm.weight"), self.eps)), post,
                                    mix)
                    if l == me - 1:
                        h = Rs.mean(1)
                else:
                    h = h + self.op(b_, rms(h, W.get(p + "attn_norm.weight"), self.eps), vs)
                    h = h + self.ffn(b_, rms(h, W.get(p + "post_attention_norm.weight"), self.eps))
                if log:
                    log("execution %d (layer %d) done" % (v, l))
            if streams is not None:
                streams.append(h)
            x = rms(h, W.get("output_norm.weight"), self.eps)
            if last_n:
                x = x[-last_n:]
            out = x @ W.get("output.weight").T
        if st is not None:
            st["pos"] += len(ids)
        return out

    @staticmethod
    def _visit(st, v):
        """the cache of execution v: a state dict whose per-layer entries are keyed by the execution index"""
        if st is None:
            return None
        return _View(st, v)

    def new_state(self):
        return {"pos": 0, "ids": None, "ple": {}, "conv": {}, "S": {}, "k": {}, "v": {}, "ik": {}}


class _View(object):
    """st with its per-layer maps re-keyed: layer l of execution v reads and writes key v instead of l"""
    def __init__(self, st, v):
        self.st, self.v = st, v

    def __bool__(self):
        return True

    def __getitem__(self, k):
        if k == "pos":
            return self.st["pos"]
        return _Keyed(self.st[k], self.v)

    def get(self, k, d=None):
        return self[k]


class _Keyed(object):
    def __init__(self, m, v):
        self.m, self.v = m, v

    def get(self, l, d=None):
        return self.m.get(self.v, d)

    def __getitem__(self, l):
        return self.m[self.v]

    def __setitem__(self, l, x):
        self.m[self.v] = x

    def __contains__(self, l):
        return self.v in self.m


def main(argv):
    """k09 gate driver: loop9b_ref.py MODEL.gguf REF.json -> agreement with the llama.cpp reference"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import json
    import time
    m = Model(argv[0])
    ref = json.load(open(argv[1], encoding="utf-8"))
    mx = int(argv[argv.index("--max") + 1]) if "--max" in argv else 1 << 30
    nmax = int(argv[argv.index("--n") + 1]) if "--n" in argv else 1 << 30
    tot = agree = 0
    out = {"source": "kindi/loop9b_ref.py fp32 PyTorch CPU reference", "prompts": []}
    for r in ref["prompts"]:
        if len(r["ids"]) > mx:
            continue
        want = r["expected"][:nmax]
        t0 = time.time()
        st = m.new_state()
        lg = m.logits(r["ids"], last_n=1, state=st)[-1]
        got, gaps = [], []
        for _ in range(len(want)):
            lp = torch.log_softmax(lg.double(), -1)
            top = torch.topk(lp, 2)
            got.append(int(top.indices[0]))
            gaps.append(round(float(top.values[0] - top.values[1]), 4))
            lg = m.logits([got[-1]], last_n=1, state=st)[-1]
        pre = next((k for k in range(len(want)) if got[k] != want[k]), len(want))
        tot += len(want)
        agree += pre
        print("%-44s %2d of %2d agree%s (%.0f s)" % (repr(r["prompt"])[:44], pre, len(want),
              "" if pre == len(want) else "; llama.cpp gap %s, fp32 gap %s" % (r["gap"][pre], gaps[pre]),
              time.time() - t0), flush=True)
        out["prompts"].append({"prompt": r["prompt"], "ids": r["ids"], "expected": got, "gap": gaps})
    print("prefix tokens agreeing with llama.cpp: %d of %d" % (agree, tot))
    json.dump(out, open(os.path.splitext(argv[1])[0] + ".fp32.json", "w"), indent=0)


if __name__ == "__main__":
    main(sys.argv[1:])
