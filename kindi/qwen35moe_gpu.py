"""Qwen3.6-35B-A3B (qwen35moe) on cards: the Flash-Next card engine (kindi/qwen4exp_gpu.py) with the qwen35moe
layer shape. The engine's expert placement (hot experts on the cards, the rest on the CPU pool of kindi/qx_cpu.c),
its kernels (kindi/qx_gpu.cu), the prompt paths and the CUDA-graph decode are used as they are. What differs:

- one residual stream with RMSNorm before each block (attn_norm, post_attention_norm, output_norm) in place of the
  4-stream gated-residual mixers: a "mixer" here is the norm, and the residual write gets a write gate of 1;
- dense causal attention (16 Q heads, 2 KV heads of 256, output gate), no sparse block selection;
- no n-gram table; hidden size 2048, 40 layers, 256 experts (top 8) of 512, one shared expert.

The module-level hidden size of kindi.qwen4exp_gpu is set to the file's when a model is made, so one process runs
one model family at a time (the server and the tools do)."""
import math
import os
import time

import torch

from kindi import qwen4exp_gpu as G
from kindi.qwen35moe_ref import norm_name
from kindi.gguf import GGUF

# with every expert on the cards: one decode graph per card for all its layers (KINDI_A3B_CARDGRAPH, 1) instead
# of three graphs per layer replayed from Python
CARDGRAPH = os.environ.get("KINDI_A3B_CARDGRAPH", "1") != "0"
# the decode attention on k_attn_dense (KINDI_A3B_ATTNK, 1) or over the whole cache in PyTorch (0)
DENSE_K = os.environ.get("KINDI_A3B_ATTNK", "1") != "0"


def _ones(cache, dev, T=1):
    """the write gate of 1 for T rows. Never cached when made during a graph capture: such a tensor lives in that
    graph's private pool, and the drafter's window graphs are freed before a long prompt (free_windows), so a cached
    one would point at memory the next allocations reuse (0.9 rc1: a short drafted request, then a long one, gave
    garbage from the first T = 2 window; the T = 2 gate had been made inside the first T = 2 capture)"""
    t = cache.get((dev, T))
    if t is None:
        t = torch.ones((T, 1), dtype=torch.float32, device=dev)
        if not torch.cuda.is_current_stream_capturing():
            cache[(dev, T)] = t
    return t


def _turing(dev):
    """True on an sm_75 card (Turing), where 0.9 leaves the A3B MTP head out by default"""
    try:
        return tuple(torch.cuda.get_device_capability(dev)) == (7, 5)
    except Exception:
        return False


def in_file_mtp(path, kv):
    """the file (any shard) holds the MTP block's tensors (blk.L.*, L = block_count - nextn_predict_layers)"""
    from kindi.qwen35moe_ref import shards
    L = int(kv.get("qwen35moe.block_count", 0)) - int(kv.get("qwen35moe.nextn_predict_layers", 0) or 0)
    pre = "blk.%d." % L
    return any(name.startswith(pre) for f in shards(path) for name, _, _, _ in GGUF(f).tensors)


class Model(G.Model):
    def __init__(self, path, devices=(0,), **kw):
        from kindi.qwen35moe_ref import shards
        g0 = GGUF(shards(path)[0])
        kv = g0.kv
        if kv.get("general.architecture") != "qwen35moe":
            raise ValueError("not a qwen35moe file")
        if getattr(G, "_family", None) not in (None, "qwen35moe"):
            raise RuntimeError("a qwen4exp model is loaded in this process")
        G._family = "qwen35moe"
        G.H = kv["qwen35moe.embedding_length"]
        # the MTP head: the given file, else KINDI_MTP_FILE, else qwen35moe-mtp.gguf next to the model
        # (kindi/qwen35moe_mtp_import.py); KINDI_MTP=0 leaves it out
        # block_count counts the in-file MTP block(s) (Ornith-1.5: 41 = 40 main layers + blk.40); the reference's L is
        # block_count - nextn_predict_layers and that block is only the drafter. (The 0.9 card gate failure on Ornith,
        # 50 of 206, was the CPU experts' Q6_K down matrices on the many-pairs path, kindi/qx_cpu.c; fixed 11-29.)
        nextn = int(kv.get("qwen35moe.nextn_predict_layers", 0) or 0)
        if nextn and not in_file_mtp(path, kv):
            # the header declares an MTP block that the file does not hold (Phai-A1-35B-1M: the block is in a
            # separate -MTP file): no in-file head; the main model is still block_count - nextn layers
            log = kw.get("log") or print
            log("kindi: %s declares %d MTP block(s) but holds none of their tensors: no in-file MTP head"
                % (os.path.basename(path), nextn))
            nextn = 0
        mtp_env = os.environ.get("KINDI_MTP")
        if mtp_env is None and devices and _turing(devices[0]):
            # Turing (sm_75): drafting with the MTP head measured no gain (T4, A3B: 34.3 drafted vs 34.4 plain, 0.9
            # coverage), so the head is left out by default there and its card memory holds experts; KINDI_MTP=1 loads it
            mtp_env = "0"
            os.environ["KINDI_MTP"] = "0"              # (the base class reads it too)
        if mtp_env == "0":
            kw["mtp"] = None
        elif kw.get("mtp") is None and nextn:
            kw["mtp"] = path                              # the head is the file's own MTP block (Ornith-1.5)
        elif kw.get("mtp") is None:
            near = os.environ.get("KINDI_MTP_FILE") or os.path.join(os.path.dirname(os.path.abspath(path)),
                                                                     "qwen35moe-mtp.gguf")
            if os.path.exists(near):
                kw["mtp"] = near
            else:
                os.environ["KINDI_MTP"] = "0"          # (the base class would look for the Flash-Next names)
        # the K-quant experts (Q4_K / Q5_K) run on 256-value activation blocks on both sides (card and CPU), the
        # down input too (k_xmm_tc has the K-quant steps; the tiled k_xtile_* kernels do not, so they are skipped)
        os.environ.setdefault("KINDI_QX_DN", "256")
        # prompt chunks of 1024 tokens also without the stream (several cards): 3 x RTX 3080, 4K read 949 -> 1,476
        os.environ.setdefault("KINDI_QXG_CHUNK", "1024")
        # the card's expert cache as large as it fits: 3060, 8 chats x 200 tokens: 43.3 tok/s against 38.0 with the
        # calibration's 2.1 GB reserve (the Flash-Next rule B12 does not hold here)
        os.environ.setdefault("KINDI_QXG_CAL", "0")
        self._ones_c = {}
        # the exact path (KINDI_FAST=0: `kindi verify`, the gates) reads prompts with fp32 GEMMs, not TF32. Ornith-1.5's
        # 2,003-token gate prompt moves by up to 3 nats under any change of the prompt's rounding (TF32 on the K-quant
        # matrices alone, or on the router alone, or fp16: 3.0-3.4; Qwen3.6: 1.1-1.2; 3060, 11-29), and with TF32 the
        # 4060 Ti missed a token at llama.cpp gap 1.70 while fp32 passed there. fp32 repeats bit for bit. Cost on the
        # 3060, exact path only: read 4K about 1,238 -> 971 tok/s. The fast mode (the default) keeps its fp16 GEMMs.
        # KINDI_QXG_PGEMM still chooses
        if os.environ.get("KINDI_FAST", "1") == "0" and "KINDI_QXG_PGEMM" not in os.environ:
            G.PGEMM = "fp32"
        # CUDA initialised here, on this thread: the base class starts a page-lock thread (the embedding table) that
        # also touches CUDA, and with several cards a lazy init racing with it failed ("Invalid device id", three RTX 3080s)
        torch.cuda.init()
        for d in devices:
            torch.cuda.get_device_capability(d)
        super().__init__(path, devices=devices, **kw)
        self._hn_cache = {}
        self._split_eh_proj()

    def _split_eh_proj(self):
        """the in-file MTP block: its eh_proj [H, 2H] as two card matrices (mtp.fc_emb, mtp.fc_hid: the column halves,
        whole weight blocks each), the names the drafter reads"""
        from kindi import qwen4exp_quant as Q
        name = "blk.%d.nextn.eh_proj.weight" % self.L
        if name not in self.mat:
            return
        w, ty, rows, cols = self.mat[name]
        rb, half = Q.nbytes(ty, cols), Q.nbytes(ty, cols // 2)
        w2 = w.view(rows, rb)
        self.mat["mtp.fc_emb.weight"] = (w2[:, :half].contiguous().view(-1), ty, rows, cols // 2)
        self.mat["mtp.fc_hid.weight"] = (w2[:, half:].contiguous().view(-1), ty, rows, cols // 2)

    # one stream: the "mixer" is the pre-norm, the write gate is 1 (R.Model.write multiplies by it: exact)
    def mixer(self, h, pre, inject=True):
        x = G.rms(h, self.vec[norm_name(pre)], self.ref.eps)
        return (x, h, _ones(self._ones_c, h.device, h.shape[0])) if inject else x

    _mixer_fused = mixer

    def attn(self, l, x, st):
        m = self.ref
        p = "blk.%d." % l
        T = x.shape[0]
        p0 = st["pos"] if st else 0
        nh, nkv, hd = m.nh, m.nkv, m.hd
        qg = self.mv(p + "attn_q.weight", x).view(T, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(T, nh * hd)
        q = G.rms(q, self.vec[p + "attn_q_norm.weight"], m.eps)
        k = G.rms(self.mv(p + "attn_k.weight", x).view(T, nkv, hd), self.vec[p + "attn_k_norm.weight"], m.eps)
        v = self.mv(p + "attn_v.weight", x).view(T, nkv, hd)
        pos = torch.arange(p0, p0 + T, device=x.device)
        q, k = self._rope(q, pos), self._rope(k, pos)
        if st is not None:
            if l in st["k"]:
                k, v = torch.cat([st["k"][l], k]), torch.cat([st["v"][l], v])
            st["k"][l], st["v"][l] = k, v
        mask = torch.arange(k.shape[0], device=x.device)[None, :] <= pos[:, None]
        rep = nh // nkv
        qg = q.reshape(T, nkv, rep, hd)
        if G.FAST["attn"]:
            o = self._attn_fast(qg, k, v, mask, hd).reshape(T, -1)
            return self.mv(p + "attn_output.weight", o * torch.sigmoid(gate))
        outs = []
        for a in range(0, T, G.QCHUNK):
            end = min(k.shape[0], p0 + a + G.QCHUNK) if G.CAUSAL_PREFILL else k.shape[0]
            s = torch.einsum("tgrd,sgd->grts", qg[a:a + G.QCHUNK], k[:end]) / math.sqrt(hd)
            s = s.masked_fill(~mask[None, None, a:a + G.QCHUNK, :end], float("-inf"))
            outs.append(torch.einsum("grts,sgd->tgrd", torch.softmax(s, -1), v[:end]))
        o = torch.cat(outs).reshape(T, -1)
        return self.mv(p + "attn_output.weight", o * torch.sigmoid(gate))

    def decoder(self, lmax=None):
        if getattr(self, "_dec", None) is None:
            self._dec = GraphDecoder(self, lmax or int(os.environ.get("KINDI_QXG_LMAX", "8192")))
        return self._dec


class GraphDecoder(G.GraphDecoder):
    def __init__(self, gm, lmax):
        self._ones_c = {}
        for dv in gm.devices:                         # the gates of every window size, made outside any capture
            for T in range(1, 9):
                _ones(self._ones_c, torch.device("cuda", dv) if isinstance(dv, int) else dv, T)
        super().__init__(gm, lmax)
        self._ar = {}

    def _capture(self):
        g, m = self.g, self.m
        if not (CARDGRAPH and g.all_on_cards and not self.passmode):
            self._cardg = None
            return super()._capture()
        self.graphs, self.hout, self._cardg = [], {}, []
        groups = []
        for l in range(m.L):
            if not groups or g.dev_of[l] != g.dev_of[groups[-1][-1]]:
                groups.append([])
            groups[-1].append(l)
        pools = {}
        for layers in groups:
            dv = g.devices[g.dev_of[layers[0]]]
            with torch.cuda.device(dv):
                s = torch.cuda.Stream(dv)
                s.wait_stream(torch.cuda.current_stream(dv))
                with torch.cuda.stream(s):                    # warm-up outside the graph
                    h = self.hin[layers[0]]
                    for l in layers:
                        self._pre(l, h)
                        h = self._post(l)
                torch.cuda.current_stream(dv).wait_stream(s)
                pools[dv] = torch.cuda.graph_pool_handle()
                cap = torch.cuda.Stream(dv)
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, pool=pools[dv], stream=cap):
                    h = self.hin[layers[0]]
                    for l in layers:
                        self._pre(l, h)
                        h = self._post(l)
                        self.hout[l] = h
                self._cardg.append((dv, layers[0], gr))
        dv = g.devices[-1]
        with torch.cuda.device(dv):
            hl = self.hout[m.L - 1]
            self.hhead = hl if g.dev_of[m.L - 1] == len(g.devices) - 1 else torch.zeros_like(hl, device=dv)
            gh = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gh, pool=pools[dv], stream=torch.cuda.Stream(dv)):
                x = self._mixer(self.hhead, "output_hc", inject=False)
                self.logits = g.mv("output.weight", x)
            self.ghead = gh

    def step(self, tok):
        if not getattr(self, "_cardg", None):
            return super().step(tok)
        t_step = time.time()
        g, m = self.g, self.m
        if self.T + 1 > self.lmax:
            raise ValueError("the decode caches hold %d positions (KINDI_QXG_LMAX)" % self.lmax)
        for dv in g.devices:
            self.pos[dv].fill_(self.T)
        self.hin[0].copy_(self._erows("token_embd.weight", [tok]))
        for dv, l0, gr in self._cardg:
            with torch.cuda.device(dv):
                if l0 > 0:
                    self.hin[l0].copy_(self.hout[l0 - 1])
                gr.replay()
        with torch.cuda.device(g.devices[-1]):
            if self.hhead is not self.hout[m.L - 1]:
                self.hhead.copy_(self.hout[m.L - 1])
            self.ghead.replay()
        self._note_step("step", 1, t_step, 0.0, lambda l: self.idx_h[l].numpy())
        self.T += 1
        self.ctx = (self.ctx + [tok])[-(m.ple_n - 1):]
        return self.logits[0]

    def _hn_buf(self, h):
        """A stable output buffer for the fused pre-norm.

        `torch.empty_like(h)` in _mixer was the first allocation the decode
        graph capture met, and on this HIP port an allocation inside capture
        faults (0xC0000005 in c10_hip, at _capture -> _pre_a -> _pre -> _mixer).
        The warm-up pass before the capture cannot help: the mixer allocated a
        fresh tensor on every call, so capture allocated again. Keyed by
        shape/dtype/device, so the graph sees one address and eager calls reuse
        it.
        """
        key = (h.device, h.dtype, tuple(h.shape))
        cache = getattr(self, "_hn_cache", None)
        if cache is None:
            cache = self._hn_cache = {}
        b = cache.get(key)
        if b is None:
            b = torch.empty_like(h)
            cache[key] = b
        return b

    def _mixer(self, h, pre, inject=True):
        g, m = self.g, self.m
        if not self.fused:
            return g.mixer(h, pre, inject)
        d_, st = G._st(h)
        hn = self._hn_buf(h)
        G.lib().rms_g(d_, st, G._p(h), G._p(g.vec[norm_name(pre)]), G._p(hn), 1, G.H, m.eps)
        return (hn, h, _ones(self._ones_c, h.device)) if inject else hn

    def _mixerT(self, h, pre, inject=True):
        """the window's pre-norm (T rows), as _mixer"""
        m = self.m
        T = h.shape[0]
        d_, st = G._st(h)
        hn = self._hn_buf(h)
        G.lib().rms_gT(d_, st, G._p(h), G._p(self.g.vec[norm_name(pre)]), G._p(hn), 1, G.H, m.eps, T)
        return (hn, h, _ones(self._ones_c, h.device, T)) if inject else hn

    def _attn(self, l, x):
        g = self.g
        p = "blk.%d." % l
        pos = self.pos[x.device]
        if self.fused:
            qg, kx, vx = g.mv_multi([p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"], x)
        else:
            qg, kx, vx = g.mv(p + "attn_q.weight", x), g.mv(p + "attn_k.weight", x), g.mv(p + "attn_v.weight", x)
        self._ik = self._iq = None
        return g.mv(p + "attn_output.weight", self._attn_rest(l, x, qg, kx, vx, pos))

    def _attn_rest(self, l, x, qg, kx, vx, pos):
        """one token's dense attention over the cache (positions 0 .. pos; the rest masked)"""
        g, m = self.g, self.m
        p = "blk.%d." % l
        nh, nkv, hd = m.nh, m.nkv, m.hd
        qg = qg.view(1, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(1, nh * hd)
        q = G.rms(q, g.vec[p + "attn_q_norm.weight"], m.eps)
        k = G.rms(kx.view(1, nkv, hd), g.vec[p + "attn_k_norm.weight"], m.eps)
        v = vx.view(1, nkv, hd)
        pv = pos.view(1)
        q, k = g._rope(q, pv), g._rope(k, pv)
        self.kc[l].index_copy_(0, pv, k)
        self.vc[l].index_copy_(0, pv, v)
        dev = x.device
        rep = nh // nkv
        if DENSE_K and hd == 256 and rep <= 12:
            # k_attn_dense: only positions 0 .. pos are read (the cache holds KINDI_QXG_LMAX positions)
            qo = q.contiguous()
            part = torch.empty((nh, 16, hd + 2), dtype=torch.float32, device=dev)
            out = torch.empty((1, nh * hd), dtype=torch.float32, device=dev)
            d_, st = G._st(qo)
            G.lib().attn_dense(d_, st, G._p(pos), G._p(qo), G._p(self.kc[l]), G._p(self.vc[l]), nkv, rep, hd,
                               G._p(qg.contiguous()), G._p(part), G._p(out))
            return out
        ar = self._ar.get(dev)
        if ar is None:                                # (not cached when made inside a capture: see _ones)
            ar = torch.arange(self.lmax, device=dev)
            if not torch.cuda.is_current_stream_capturing():
                self._ar[dev] = ar
        qr = q.view(nkv, rep, hd)
        s = torch.einsum("grd,sgd->grs", qr, self.kc[l]) / math.sqrt(hd)
        s = s.masked_fill((ar > pos)[None, None, :], float("-inf"))
        o = torch.einsum("grs,sgd->grd", torch.softmax(s, -1), self.vc[l]).reshape(1, -1)
        return o * torch.sigmoid(gate)


def open_gpu(path, devices=(0,), **kw):
    """the card engine for a qwen4exp or qwen35moe file"""
    from kindi.qwen35moe_ref import shards
    a = GGUF(shards(path)[0]).kv.get("general.architecture")
    if a == "qwen35":                         # the dense member of the family (Qwen3.8-27B): kindi/qwen35dense.py
        from kindi.qwen35dense import open_gpu as dense
        kw.pop("cpu_experts", None), kw.pop("expert_gb", None)
        return dense(path, devices=devices, **kw)
    lora = kw.pop("lora", None) or os.environ.get("KINDI_LORA", "")
    m = (Model if a == "qwen35moe" else G.Model)(path, devices=devices, **kw)
    if lora:                                  # LoRA adapters beside the base weights (kindi/lora_qx.py)
        from kindi import lora_qx
        lora_qx.attach(m, lora, log=kw.get("log", print))
        lora_qx.activate_default(m)
    return m
