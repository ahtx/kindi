"""CPU reference forward pass for qwen35moe GGUF files (Qwen3.6-35B-A3B and its family).

The correctness reference for Kindi's A3B engine, in fp32 with PyTorch on the CPU. It reuses the Flash-Next reference
(kindi.qwen4exp_ref): the two models share the Gated DeltaNet layers, the gated attention with per-head Q/K norms,
the routed experts with a sigmoid-gated shared expert and the weight conventions of the GGUF files. qwen35moe is the
simpler of the two:

- one residual stream with pre-norm (attn_norm, post_attention_norm, output_norm) instead of 4 streams joined by
  gated-residual mixers;
- no n-gram (PLE) table;
- dense causal attention (no sparse block selection), 16 Q heads and 2 KV heads of 256, rotary on the first 64 dims.

The rotary sections of the file (11, 11, 10: text, height, width) all take the token position for text input, so the
rotation is the plain one over 64 dims. Image input is not supported.

Spec: the Hugging Face config of Qwen/Qwen3.6-35B-A3B (qwen3_5_moe_text) and the GGUF metadata; checked by the token
gate against a black-box llama.cpp run on the same file (tools/qwen4exp_gate.py --arch qwen35moe)."""
import torch

from kindi import qwen4exp_ref as R
from kindi.qwen4exp_ref import rms, shards  # noqa: F401  (re-exported for callers)

NORM = {"hc_attn": "attn_norm", "hc_ffn": "post_attention_norm"}


def norm_name(pre):
    """the pre-norm weight that stands in for a Flash-Next mixer: blk.N.hc_attn -> blk.N.attn_norm.weight, ..."""
    if pre in ("output_hc", "mtp.output_hc"):
        return "output_norm.weight" if pre == "output_hc" else "mtp.output_norm.weight"
    head, _, tail = pre.rpartition(".")
    return "%s.%s.weight" % (head, NORM[tail])


class Model(R.Model):
    plain = True
    gdn_gate = "silu"          # the gated norm of Gated DeltaNet multiplies by silu(z) (qwen4exp: sigmoid(z))
    usage_file = "qwen35moe-experts.json"     # the shipped routing counts (kindi/), when made

    def __init__(self, path, mtp=None):
        self.w = W = R.Weights(path, [mtp] if mtp else ())
        kv = W.kv
        a = kv["general.architecture"]
        if a != "qwen35moe":
            raise ValueError("not a qwen35moe file: %s" % a)
        g = lambda k: kv["%s.%s" % (a, k)]     # noqa: E731
        self.arch = a
        self.H = g("embedding_length")
        # block_count counts the native MTP block(s) of files such as Ornith-1.5 (nextn_predict_layers): the main
        # model is the first block_count - nextn blocks; the next block is the MTP head (layer L)
        self.nextn = int(kv.get("%s.nextn_predict_layers" % a, 0) or 0)
        self.L = g("block_count") - self.nextn
        if self.nextn:
            self._alias_nextn(W)
        self.interval = g("full_attention_interval")
        self.nh, self.nkv, self.hd = g("attention.head_count"), g("attention.head_count_kv"), g("attention.key_length")
        self.rope_dim, self.rope_base = g("rope.dimension_count"), g("rope.freq_base")
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.n_exp, self.n_used = g("expert_count"), g("expert_used_count")
        self.hc = 1
        self.ssm_groups, self.ssm_state = g("ssm.group_count"), g("ssm.state_size")
        self.ssm_heads = g("ssm.time_step_rank")
        self.ple_layers = []
        self.ple_n = 2           # keeps one past id in the state (unused: no n-gram table)
        self.ple_eos = kv.get("tokenizer.ggml.eos_token_id", 0)
        # V-head order of Gated DeltaNet and the [q | gate] layout of attn_q: see qwen4exp_ref; fixed by the gate
        self.gdn_heads = "tile"
        self.q_layout = "head"
        self.inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, self.rope_dim, 2, dtype=torch.float64)
                                                  / self.rope_dim))

    def _alias_nextn(self, W):
        """the in-file MTP block under the names of the separate head file (kindi/qwen35moe_mtp_import.py): its input
        norms, the two column halves of eh_proj ([embedding | hidden]) and its output norm"""
        p = "blk.%d.nextn." % self.L
        for src, dst in (("enorm.weight", "mtp.norm_emb.weight"), ("hnorm.weight", "mtp.norm_hid.weight"),
                         ("shared_head_norm.weight", "mtp.output_norm.weight")):
            if p + src in W.t:
                W.t[dst] = W.t[p + src]
        if p + "eh_proj.weight" in W.t:
            full = W.get(p + "eh_proj.weight")                # [H, 2H]
            Hh = full.shape[1] // 2
            for dst, part in (("mtp.fc_emb.weight", full[:, :Hh]), ("mtp.fc_hid.weight", full[:, Hh:])):
                W.cache[dst] = part.contiguous()
                W.t[dst] = W.t[p + "eh_proj.weight"]          # (present; the matrix comes from the cache)

    def mixer(self, h, pre, inject=True):
        x = rms(h, self.w.get(norm_name(pre)), self.eps)
        return (x, h, None) if inject else x

    @staticmethod
    def write(hin, y, wr):
        return hin + y

    def attn(self, l, x, st=None):
        W = self.w
        p = "blk.%d." % l
        T = x.shape[0]
        p0 = st["pos"] if st else 0
        nh, nkv, hd = self.nh, self.nkv, self.hd
        qg = x @ W.get(p + "attn_q.weight").T
        if self.q_layout == "block":
            q, gate = qg[:, :nh * hd].reshape(T, nh, hd), qg[:, nh * hd:]
        else:
            qg = qg.view(T, nh, 2 * hd)
            q, gate = qg[..., :hd], qg[..., hd:].reshape(T, nh * hd)
        q = rms(q, W.get(p + "attn_q_norm.weight"), self.eps)
        k = rms((x @ W.get(p + "attn_k.weight").T).view(T, nkv, hd), W.get(p + "attn_k_norm.weight"), self.eps)
        v = (x @ W.get(p + "attn_v.weight").T).view(T, nkv, hd)
        pos = torch.arange(p0, p0 + T)
        q, k = self.rope(q, pos), self.rope(k, pos)
        if st is not None:
            if l in st["k"]:
                k, v = torch.cat([st["k"][l], k]), torch.cat([st["v"][l], v])
            st["k"][l], st["v"][l] = k, v
        P = k.shape[0]
        mask = torch.arange(P)[None, :] <= pos[:, None]
        rep = nh // nkv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        s = torch.einsum("thd,shd->hts", q, k) / (hd ** 0.5)
        s = s.masked_fill(~mask[None], float("-inf"))
        o = torch.einsum("hts,shd->thd", torch.softmax(s, -1), v).reshape(T, -1)
        return (o * torch.sigmoid(gate)) @ W.get(p + "attn_output.weight").T


def open_model(path, mtp=None):
    """the reference model for a qwen4exp or qwen35moe file"""
    from kindi.gguf import GGUF
    a = GGUF(shards(path)[0]).kv.get("general.architecture")
    return Model(path, mtp) if a == "qwen35moe" else R.Model(path, mtp)
