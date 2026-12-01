"""Qwen3.8-27B (GGUF arch "qwen35": the dense member of the Qwen3.5/3.6/3.8 family) on cards with standard K-quant
GGUF files (Q4_K_M: Q4_K and Q6_K blocks), and its fp32 CPU reference.

The layer is the A3B layer (kindi/qwen35moe_ref.py, kindi/qwen35moe_gpu.py) with a dense SwiGLU FFN in place of the
routed and shared experts: one residual stream with pre-norms, Gated DeltaNet (16 QK heads, 48 V heads of 128, conv 4,
SiLU-gated norm) on three of every four layers, gated attention (24 Q / 4 KV heads of 256, q/k norms, output gate,
rotary on the first 64 dims, base 1e7) on the fourth; 64 layers, hidden 5120, FFN 17408. A file may carry one more
block (qwen35.nextn_predict_layers: the MTP layer); it is not loaded here.

Everything runs on the cards (there are no experts to keep on the CPU): the layers are split over the given cards by
their bytes, and the token table stays in host memory (a decode step decodes its one row on the card). The prompt
goes through Model.logits (the engine's prefill path, chunked), the decode through one CUDA graph per layer
(GraphDecoder) with the engine's fused kernels (Gated DeltaNet step, dense attention, norms, residual writes). The
matrix products are the engine's (kindi/qx_gpu.cu, the file's own Q4_K / Q6_K / Q8_0 blocks), so LoRA adapters
(kindi/lora_qx.py) attach to this model as to the A3B one.

Spec: the Hugging Face config of Qwen/Qwen3.8-27B (qwen3_5_text) and the GGUF metadata; checked by the token gate
against a black-box llama.cpp run on the same file."""
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from kindi import qwen35moe_ref as QR
from kindi import qwen4exp_ref as R
from kindi.gguf import GGUF


# ------------------------------------------------------------------------------------------------ reference
class RefModel(QR.Model):
    usage_file = None

    def __init__(self, path, mtp=None):
        self.w = W = R.Weights(path, ())
        kv = W.kv
        a = kv["general.architecture"]
        if a != "qwen35":
            raise ValueError("not a qwen35 (dense) file: %s" % a)
        g = lambda k: kv["%s.%s" % (a, k)]     # noqa: E731
        self.arch = a
        self.H = g("embedding_length")
        self.L = g("block_count") - int(kv.get("%s.nextn_predict_layers" % a, 0) or 0)
        self.interval = g("full_attention_interval")
        self.nh, self.nkv, self.hd = g("attention.head_count"), g("attention.head_count_kv"), g("attention.key_length")
        self.rope_dim, self.rope_base = g("rope.dimension_count"), g("rope.freq_base")
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.ffn = g("feed_forward_length")
        self.n_exp, self.n_used = 0, 0
        self.hc = 1
        self.ssm_groups, self.ssm_state = g("ssm.group_count"), g("ssm.state_size")
        self.ssm_heads = g("ssm.time_step_rank")
        self.ple_layers = []
        self.ple_n = 2
        self.ple_eos = kv.get("tokenizer.ggml.eos_token_id", 0)
        self.gdn_heads = "tile"
        self.q_layout = "head"
        self.inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, self.rope_dim, 2, dtype=torch.float64)
                                                  / self.rope_dim))

    def moe(self, l, x):
        """the dense SwiGLU FFN (the name keeps the reference's layer loop)"""
        W = self.w
        p = "blk.%d." % l
        return (F.silu(x @ W.get(p + "ffn_gate.weight").T) * (x @ W.get(p + "ffn_up.weight").T)) \
            @ W.get(p + "ffn_down.weight").T


def is_dense(path):
    return GGUF(R.shards(path)[0]).kv.get("general.architecture") == "qwen35"


# ------------------------------------------------------------------------------------------------ cards
def _classes():
    """the card classes, made on first use (importing kindi.qwen35moe_gpu loads the engine's modules)"""
    from kindi import qwen4exp_gpu as G
    from kindi import qwen35moe_gpu as Q

    class Model(Q.Model):
        """the engine's Model API (logits, generate, decoder, mv, mv_multi, stats) for a dense qwen35 file"""

        def __init__(self, path, devices=(0,), log=print, split=None, mtp=None, cpu_experts=None, expert_gb=None,
                     **kw):
            kv = GGUF(R.shards(path)[0]).kv
            if kv.get("general.architecture") != "qwen35":
                raise ValueError("not a qwen35 (dense) file")
            if getattr(G, "_family", None) not in (None, "qwen35"):
                raise RuntimeError("another engine family is loaded in this process")
            G._family = "qwen35"
            G.H = kv["qwen35.embedding_length"]
            torch.cuda.init()
            for d in devices:
                torch.cuda.get_device_capability(d)
            self._ones_c = {}
            self.ref = m = RefModel(path)
            W = m.w
            self.devices = [torch.device("cuda", d) for d in devices]
            self.L = m.L
            self.log = log
            G.lib()
            nb = lambda n: G.Q.nbytes(W.t[n][3], W.t[n][2][0]) * int(np.prod(W.t[n][2][1:]))   # noqa: E731
            self._nb = nb
            dense = {l: sum(nb(n) for n in W.t if n.startswith("blk.%d." % l)) for l in range(self.L)}
            if split is None:
                n = len(self.devices)
                # the head (output.weight) sits on the last card: count it there
                tot = sum(dense.values()) + nb("output.weight")
                acc, split, cur = 0, [], 0
                for l in range(self.L):
                    acc += dense[l]
                    split.append(cur)
                    if cur < n - 1 and acc >= tot * (cur + 1) / n:
                        cur += 1
            self.dev_of = list(split)
            self.mat, self.vec = {}, {}
            t0 = time.time()
            for name in W.t:
                if name == "token_embd.weight":
                    continue
                if name.startswith("blk."):
                    l = int(name.split(".")[1])
                    if l >= self.L:                     # the MTP block (not loaded)
                        continue
                    d = self.devices[self.dev_of[l]]
                else:
                    d = self.devices[-1]
                mm, base, ne, ty = W.t[name]
                if len(ne) == 2 and ne[1] > 1 and not name.endswith("conv1d.weight"):
                    raw = np.frombuffer(mm, np.uint8, nb(name), base)
                    self.mat[name] = (torch.from_numpy(raw.copy()).to(d), ty, ne[1], ne[0])
                else:
                    self.vec[name] = W.get(name).float().to(d)
            torch.cuda.synchronize()
            self.mtp = False
            self.cache_of, self.slot, self.hot, self.hot_count = {}, {}, {}, {}
            self.cpu = None
            self.layer_major = False
            self.all_on_cards = True
            self.draft_ok = False
            self.prompt_chunk = int(os.environ.get("KINDI_QD_CHUNK", "512"))
            self.times = {"cpu_experts": 0.0}
            self.hotset_path = None
            per = {}
            for name, (w, _, _, _) in self.mat.items():
                per[w.device] = per.get(w.device, 0) + w.numel()
            log("Qwen3.8 dense: %d layers on %s (split at %s), %s GB of weights on the cards (%.0f s)" % (
                self.L, [str(d) for d in self.devices],
                [self.dev_of.index(i) for i in range(1, len(self.devices)) if i in self.dev_of],
                ", ".join("%.2f" % (v / 1e9) for v in per.values()), time.time() - t0))

        new_state = staticmethod(R.Model.new_state)

        def moe(self, l, x):
            p = "blk.%d." % l
            return self.mv(p + "ffn_down.weight",
                           F.silu(self.mv(p + "ffn_gate.weight", x)) * self.mv(p + "ffn_up.weight", x))

        def ext_off(self, keep_windows=None):
            dec = getattr(self, "_dec", None)
            if dec is not None and keep_windows is False:
                pass

        def stats(self):
            return {"hot_experts": 0, "cards": [str(d) for d in self.devices]}

        def decoder(self, lmax=None):
            if getattr(self, "_dec", None) is None:
                self._dec = GraphDecoder(self, lmax or int(os.environ.get("KINDI_QXG_LMAX", "8192")))
            return self._dec

    class GraphDecoder(Q.GraphDecoder):
        """one CUDA graph per layer (attention or Gated DeltaNet, then the FFN), one for the head"""

        def __init__(self, gm, lmax):
            self.g, self.m, self.lmax = gm, gm.ref, lmax
            m = self.m
            self.K, self.nsel = G.H, 0
            self._ones_c, self._ar = {}, {}
            self.pos = {dv: torch.zeros((), dtype=torch.long, device=dv) for dv in gm.devices}
            self.hin, self.hout = {}, {}
            self.S, self.conv, self.kc, self.vc, self.plec, self.rk, self.bk = {}, {}, {}, {}, {}, {}, {}
            self.ev, self.ple_emb, self.graphs, self.fetch = {}, None, None, None
            self.fused = os.environ.get("KINDI_QXG_FUSED", "1") != "0"
            self.coldsum, self.passmode = False, False
            self._ik = self._iq = None
            nv, dk = m.ssm_heads, m.ssm_state
            for l in range(m.L):
                dv = gm.devices[gm.dev_of[l]]
                z = lambda *s: torch.zeros(s, dtype=torch.float32, device=dv)   # noqa: E731
                self.hin[l] = z(1, G.H) if l == 0 or gm.dev_of[l] != gm.dev_of[l - 1] else None
                if (l + 1) % m.interval == 0:
                    self.kc[l], self.vc[l] = z(lmax, m.nkv, m.hd), z(lmax, m.nkv, m.hd)
                else:
                    dvv = gm.vec["blk.%d.ssm_norm.weight" % l].numel()
                    self.S[l] = z(nv, dk, dvv)
                    C = gm.vec["blk.%d.ssm_conv1d.weight" % l].shape[0]
                    self.conv[l] = z(gm.vec["blk.%d.ssm_conv1d.weight" % l].shape[1] - 1, C)

        def _layer(self, l, h):
            g, L = self.g, G.lib()
            p = "blk.%d." % l
            x, hin, wr = self._mixer(h, "blk.%d.hc_attn" % l)
            y = self._attn(l, x) if (l + 1) % self.m.interval == 0 else self._gdn(l, x)
            h = self._write(hin, y, wr)
            x, hin, wr = self._mixer(h, "blk.%d.hc_ffn" % l)
            if self.fused:
                gs, us = g.mv_multi([p + "ffn_gate.weight", p + "ffn_up.weight"], x)
                hs = torch.empty_like(gs)
                L.swiglu(*G._st(gs), G._p(gs), G._p(us), G._p(hs), gs.numel())
            else:
                hs = F.silu(g.mv(p + "ffn_gate.weight", x)) * g.mv(p + "ffn_up.weight", x)
            return self._write(hin, g.mv(p + "ffn_down.weight", hs), wr)

        def _capture(self):
            g, m = self.g, self.m
            self.graphs, self.hout = [], {}
            pools, cap = {}, {}
            h = None
            for l in range(m.L):
                dv = g.devices[g.dev_of[l]]
                with torch.cuda.device(dv):
                    if self.hin[l] is not None:
                        h = self.hin[l]
                    s = torch.cuda.Stream(dv)
                    s.wait_stream(torch.cuda.current_stream(dv))
                    with torch.cuda.stream(s):                    # warm-up outside the graph
                        self._layer(l, h)
                    torch.cuda.current_stream(dv).wait_stream(s)
                    if dv not in pools:
                        pools[dv] = torch.cuda.graph_pool_handle()
                        cap[dv] = torch.cuda.Stream(dv)
                    gl = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gl, pool=pools[dv], stream=cap[dv]):
                        hout = self._layer(l, h)
                    self.hout[l] = hout
                    self.graphs.append((dv, gl))
                    h = hout
            dv = g.devices[-1]
            with torch.cuda.device(dv):
                hl = self.hout[m.L - 1]
                self.hhead = hl if g.dev_of[m.L - 1] == len(g.devices) - 1 else torch.zeros_like(hl, device=dv)
                gh = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gh, pool=pools[dv], stream=cap[dv]):
                    x = self._mixer(self.hhead, "output_hc", inject=False)
                    self.logits = g.mv("output.weight", x)
                self.ghead = gh

        def step(self, tok):
            g, m = self.g, self.m
            if self.T + 1 > self.lmax:
                raise ValueError("the decode caches hold %d positions (KINDI_QXG_LMAX)" % self.lmax)
            for dv in g.devices:
                self.pos[dv].fill_(self.T)
            emb = g.emb_rows([tok], g.devices[0], min_rows=1)
            self.hin[0].copy_(emb)
            for l, (dv, gl) in enumerate(self.graphs):
                with torch.cuda.device(dv):
                    if self.hin[l] is not None and l > 0:
                        self.hin[l].copy_(self.hout[l - 1])
                    gl.replay()
            dv = g.devices[-1]
            with torch.cuda.device(dv):
                if self.hhead is not self.hout[m.L - 1]:
                    self.hhead.copy_(self.hout[m.L - 1])
                self.ghead.replay()
            self.T += 1
            self.ctx = (self.ctx + [tok])[-1:]
            return self.logits[0]

        def step_summary(self):
            return {}

    return Model, GraphDecoder


def open_gpu(path, devices=(0,), **kw):
    Model, _ = _classes()
    lora = kw.pop("lora", None) or os.environ.get("KINDI_LORA", "")
    m = Model(path, devices=devices, **kw)
    if lora:
        from kindi import lora_qx
        lora_qx.attach(m, lora, log=kw.get("log", print))
        lora_qx.activate_default(m)
    return m
