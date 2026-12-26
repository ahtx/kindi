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


SMALL_CARD_GB = 6.0          # cards below this much memory take the long-context settings above 32,768 positions


def long_context_defaults(lmax, card_gb, env):
    """the settings a long context needs on small cards (1.0 K1: Ornith-1.5 at 64K on a 4 GB Quadro K1200): above
    32,768 positions (KINDI_QXG_LMAX) with every card below SMALL_CARD_GB, the MTP head off (KINDI_MTP=0: its head and
    drafting buffers), no elastic expert tails (KINDI_QXG_EXT=0) and prompt attention in steps of 16 queries
    (KINDI_QXG_QCHUNK=16: the scores of 64 did not fit at 61K). Returns {name: value} for those not set in env."""
    if lmax <= 32768 or not card_gb or max(card_gb) >= SMALL_CARD_GB:
        return {}
    want = {"KINDI_MTP": "0", "KINDI_QXG_EXT": "0", "KINDI_QXG_QCHUNK": "16"}
    return {k: v for k, v in want.items() if k not in env}


def tp_auto(devices, cards, env):
    """the second card of the two-card TP decode (kindi/qwen35moe_tp.py), or None. KINDI_QXG_TP: a card number, 0/off,
    or auto (default): with the mailbox pass (KINDI_QXG_PASS=1), the model on one card and every visible card Maxwell
    (sm_5x) below SMALL_CARD_GB (1.0 K1: 2x Quadro K1200, 14 tok/s against 10.9 on one card), the first other card.
    cards: [(major, GB)] of the visible cards."""
    v = env.get("KINDI_QXG_TP", "auto")
    if v in ("0", "off", ""):
        return None
    if v != "auto":
        t = int(v)
        # the TP decode splits the one model card's layers with card t; with the layers already split over several
        # cards (devices) its weight views do not exist (illegal address in the first TP step): refuse it here
        if len(devices) != 1:
            raise ValueError("KINDI_QXG_TP=%s needs the model on one card (devices %s); use one device, "
                             "or KINDI_QXG_TP=0 for the layer split" % (v, list(devices)))
        if t == devices[0]:
            raise ValueError("KINDI_QXG_TP=%s is the model's own card" % v)
        return t
    if env.get("KINDI_QXG_PASS", "0") != "1" or len(devices) != 1 or len(cards) < 2:
        return None
    if not all(maj == 5 and gb < SMALL_CARD_GB for maj, gb in cards):
        return None
    return next(i for i in range(len(cards)) if i != devices[0])


def in_file_mtp(path, kv):
    """the file (any shard) holds the MTP block's tensors (blk.L.*, L = block_count - nextn_predict_layers)"""
    from kindi.qwen35moe_ref import shards
    L = int(kv.get("qwen35moe.block_count", 0)) - int(kv.get("qwen35moe.nextn_predict_layers", 0) or 0)
    pre = "blk.%d." % L
    return any(name.startswith(pre) for f in shards(path) for name, _, _, _ in GGUF(f).tensors)


class Model(G.Model):
    # the plan's count of the prompt attention's fp32 copies of fp16 K/V (qwen4exp _context_bytes): left out here
    # until an A3B long-context gate measures the change (the A3B plan stays as in 1.1)
    KV16_PROMPT_COPY = False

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
        try:
            gbs = [torch.cuda.get_device_properties(d).total_memory / 1e9 for d in devices]
        except Exception:                             # noqa: BLE001 (no card: the CPU path)
            gbs = []
        try:
            cards = [(torch.cuda.get_device_capability(i)[0], torch.cuda.get_device_properties(i).total_memory / 1e9)
                     for i in range(torch.cuda.device_count())]
        except Exception:                             # noqa: BLE001 (no card)
            cards = []
        tp = tp_auto([torch.device(d).index if not isinstance(d, int) else d for d in devices], cards, os.environ)
        self.tp_card = tp
        if tp is not None:
            (kw.get("log") or print)("kindi: two-card tensor parallel decode on cards %s and %d (KINDI_QXG_TP)" % (
                devices[0], tp))
            if kw.get("expert_gb") is None:
                kw["expert_gb"] = 0                      # the TP decode runs no card experts (kindi/qwen35moe_tp.py)
        # below sm_80 (no streamed prompt experts) the prompt reads layer by layer with the CPU's routed experts of
        # each chunk overlapped with the card's next chunk (KINDI_QXG_LAYER_MAJOR=1, KINDI_QXG_LM_OVERLAP=1; the
        # same bits as the chunked read). 1.0 K1, Ornith on a Quadro K1200 + 6 cores: read 4K 59 -> 77-85 tok/s.
        # Prompts longer than KINDI_QXG_LM_MAXTOK (16,384) keep the chunked read (layer-major holds every chunk's rows)
        try:
            caps = [torch.cuda.get_device_capability(d)[0] for d in devices]
        except Exception:                             # noqa: BLE001 (no card)
            caps = []
        if caps and max(caps) < 8 and "KINDI_QXG_LAYER_MAJOR" not in os.environ:
            os.environ["KINDI_QXG_LAYER_MAJOR"] = "1"
            os.environ.setdefault("KINDI_QXG_LM_OVERLAP", "1")
            self.lm_cap = int(os.environ.get("KINDI_QXG_LM_MAXTOK", "16384"))
        lc = long_context_defaults(int(os.environ.get("KINDI_QXG_LMAX", "8192")), gbs, os.environ)
        if lc:
            os.environ.update(lc)
            if "KINDI_QXG_QCHUNK" in lc:
                G.QCHUNK = int(lc["KINDI_QXG_QCHUNK"])   # (read at import by kindi.qwen4exp_gpu)
            (kw.get("log") or print)("kindi: a context above 32,768 positions on cards of %.1f GB: %s" % (
                max(gbs), " ".join("%s=%s" % i for i in sorted(lc.items()))))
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
        # KINDI_QXG_KV16 (auto: on above 32,768 positions; 1 on; 0 off): the attention K/V in fp16, in the decode caches
        # (k_attn_dense_h) and in the prompt's state, half the card memory of fp32. 1.0 K1: Ornith-1.5 at 64K on a
        # 4 GB Quadro K1200 (fp32: 2 x 2.7 GB for the 10 attention layers)
        kv = os.environ.get("KINDI_QXG_KV16", "auto")
        self.kv_dtype = torch.float16 if kv == "1" or (kv == "auto" and int(os.environ.get(
            "KINDI_QXG_LMAX", "8192")) > 32768) else torch.float32
        # with fp16 K/V also one copy of them: the prompt writes its K/V into the decoder's caches (kv_buffers) and its
        # state holds views of them, so load() has nothing to copy (64K on 4 GB: two copies did not fit). A state
        # that is not such a view (a restored snapshot) keeps its own tensors and is copied as before.
        self.kv_share = self.kv_dtype == torch.float16 and os.environ.get("KINDI_QXG_KVSHARE", "1") == "1"
        self._kvbuf = {}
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
        # P5 (KINDI_QXG_P5=1): the TP decode's second card also takes a share of the prompt's CPU experts
        # (kindi/qwen4exp_gpu.py _p5_*; the same bits)
        # KINDI_QXG_P5: 1 = the second card only; 2 = the second card and the model's card (in that order)
        # default 1 with the TP decode (2x Quadro K1200, Ornith K1: read 4K 86 -> 104, 16K 86 -> 112 tok/s; 2 was slower:
        # the model's card and the CPU's staging copies compete with the card's own work)
        p5 = os.environ.get("KINDI_QXG_P5", "1")
        if tp is not None and p5 in ("1", "2") and self.cpu is not None:
            self.p5_devs = [torch.device("cuda", tp)] + ([self.devices[0]] if p5 == "2" else [])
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

    def kv_buffers(self, l, n):
        """the shared fp16 K/V caches of attention layer l, at least n positions (kv_share)"""
        b = self._kvbuf.get(l)
        if b is None or b[0].shape[0] < n:
            dv = self.devices[self.dev_of[l]]
            shp = (n, self.ref.nkv, self.ref.hd)
            b = self._kvbuf[l] = (torch.zeros(shp, dtype=self.kv_dtype, device=dv),
                                  torch.zeros(shp, dtype=self.kv_dtype, device=dv))
        return b

    def _kv_into(self, l, st, p0, k, v):
        """kv_share: write the chunk's K/V at p0 into the shared caches; True when the state now holds views of them"""
        lm = int(os.environ.get("KINDI_QXG_LMAX", "8192"))
        b = self._kvbuf.get(l)
        if p0 + k.shape[0] > lm:
            return False
        if l in st["k"]:
            if b is None or st["k"][l].data_ptr() != b[0].data_ptr() or st["k"][l].shape[0] != p0:
                return False
        elif p0 != 0:
            return False
        kb, vb = self.kv_buffers(l, lm)
        kb[p0:p0 + k.shape[0]].copy_(k)
        vb[p0:p0 + v.shape[0]].copy_(v)
        st["k"][l], st["v"][l] = kb[:p0 + k.shape[0]], vb[:p0 + v.shape[0]]
        return True

    def _kv_append(self, l, st, k, v):
        """P6: the chunk's K/V appended to the state's own per-layer buffers (state dtype kv_dtype), grown by doubling,
        so a prompt does not copy its whole K/V every chunk (torch.cat did: two full copies alive at once, the 27B
        ran out of memory at 16K on 10 GB cards). st["k"][l] / st["v"][l] stay contiguous views of the first n rows.
        A buffer is appended to in place only when the state's view is the buffer's whole written part (a state
        copied from this one and appended to since gets its own buffer: no state ever sees another's rows)"""
        kvd = self.kv_dtype
        cap = st.setdefault("kvcap", {})
        cur, curv = st["k"].get(l), st["v"].get(l)
        n0 = 0 if cur is None else cur.shape[0]
        n = n0 + k.shape[0]
        b = cap.get(l)
        if not (b is not None and cur is not None and cur.data_ptr() == b[0].data_ptr() and b[2] == n0
                and b[0].shape[0] >= n and b[0].dtype == kvd):
            size = max(n, 1024, 2 * (b[0].shape[0] if b is not None else 0))
            kb = torch.empty((size,) + tuple(k.shape[1:]), dtype=kvd, device=k.device)
            vb = torch.empty_like(kb)
            if n0:
                kb[:n0].copy_(cur)
                vb[:n0].copy_(curv)
            b = [kb, vb, n0]
        b[0][n0:n].copy_(k)
        b[1][n0:n].copy_(v)
        b[2] = n
        cap[l] = b
        st["k"][l], st["v"][l] = b[0][:n], b[1][:n]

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
        kv_raw = None                                # the state's stored K/V (any dtype) for the tiled kernel
        if st is not None:
            if not (self.kv_share and self._kv_into(l, st, p0, k, v)):
                self._kv_append(l, st, k, v)
            kv_raw = st["k"][l], st["v"][l]
        if PF_ATTN and T >= 32 and _pf_attn_ok(x.device.index, hd):
            # KINDI_PF_ATTN=1 (P1, sm_75+): the shared tiled prefill attention (kindi/pf_core.cu), gate fused; it reads
            # the stored K/V as they are (fp16 or fp32), so no fp32 copy of the cache is made
            from kindi import pf_core
            kc, vc = kv_raw if kv_raw is not None else (k, v)
            qc, kc, vc = q.contiguous(), kc.contiguous(), vc.contiguous()
            o = torch.empty((T, nh, hd), dtype=torch.float32, device=x.device)
            gc = gate.contiguous()
            pf_core.attn_prefill(x.device.index, torch.cuda.current_stream(x.device).cuda_stream, qc, kc, vc, o, T=T,
                                 Hq=nh, Hkv=nkv, D=hd, pos0=kc.shape[0] - T, scale=1.0 / math.sqrt(hd),
                                 q_strides=(nh * hd, hd), kv_strides=(nkv * hd, hd), o_strides=(nh * hd, hd),
                                 kv_fp32=kc.dtype == torch.float32, gate=gc, gate_stride_t=nh * hd)
            return self.mv(p + "attn_output.weight", o.view(T, -1))
        if kv_raw is not None:
            # the PyTorch products over every stored position, in fp32 (an fp16 state: from the stored values)
            k, v = kv_raw if kv_raw[0].dtype == torch.float32 else (kv_raw[0].float(), kv_raw[1].float())
        # the mask rows of each query block from the queries' positions (a [T, positions] mask was 59 MB at 58K
        # positions with 1,024-token chunks: with the score blocks, the 4 GB cards ran out of memory near 60K)
        rep = nh // nkv
        qg = q.reshape(T, nkv, rep, hd)
        if G.FAST["attn"]:
            o = self._attn_fast(qg, k, v, pos, hd).reshape(T, -1)
            return self.mv(p + "attn_output.weight", o * torch.sigmoid(gate))
        outs = []
        qc = G.qchunk_for(k.shape[0])                 # (half the queries per step past QCHUNK_LONG positions)
        for a in range(0, T, qc):
            end = min(k.shape[0], p0 + a + qc) if G.CAUSAL_PREFILL else k.shape[0]
            s = torch.einsum("tgrd,sgd->grts", qg[a:a + qc], k[:end]) / math.sqrt(hd)
            mk = torch.arange(end, device=x.device)[None, :] <= pos[a:a + qc, None]
            s = s.masked_fill_(~mk[None, None], float("-inf"))
            outs.append(torch.einsum("grts,sgd->tgrd", torch.softmax(s, -1), v[:end]))
        o = torch.cat(outs).reshape(T, -1)
        return self.mv(p + "attn_output.weight", o * torch.sigmoid(gate))

    def decoder(self, lmax=None):
        if getattr(self, "_dec", None) is None:
            lm = lmax or int(os.environ.get("KINDI_QXG_LMAX", "8192"))
            tp = getattr(self, "tp_card", None)
            if tp is not None and os.environ.get("KINDI_QXG_PASS", "0") == "1":
                # two-card tensor parallel decode (kindi/qwen35moe_tp.py) with card tp (tp_auto)
                from kindi.qwen35moe_tp import TPDecoder
                self._dec = TPDecoder(self, lm, tp)
            else:
                self._dec = GraphDecoder(self, lm)
        return self._dec


# KINDI_PF_ATTN: the prompt's attention on the shared tiled kernel (kindi/pf_core.cu, P1). auto (default): on cards
# where it runs (sm_75+, head sizes 64/128/256); 1: the same; 0: off (the PyTorch products). The 27B's 16K read on
# two 10 GB Ampere cards: about 16x with it (TF32), and the PyTorch scores ran out of memory without it; the token
# gate passes either way (12-02)
_PFA = os.environ.get("KINDI_PF_ATTN", "auto")
# AMD: auto is off until Ornith's fast-mode gate passes with it (12-03: token 1 of the long row flips; amd-pf)
PF_ATTN = _PFA == "1" or (_PFA == "auto" and not G._qxg.is_hip())


def _pf_attn_ok(dev, hd):
    from kindi import pf_core
    try:
        return pf_core.attn_ok(dev, hd)
    except Exception:  # noqa: BLE001 - no NVRTC / driver for the shared kernels: the PyTorch path
        return False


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

    def _mixer(self, h, pre, inject=True):
        g, m = self.g, self.m
        if not self.fused:
            return g.mixer(h, pre, inject)
        d_, st = G._st(h)
        hn = torch.empty_like(h)
        G.lib().rms_g(d_, st, G._p(h), G._p(g.vec[norm_name(pre)]), G._p(hn), 1, G.H, m.eps)
        return (hn, h, _ones(self._ones_c, h.device)) if inject else hn

    def _mixerT(self, h, pre, inject=True):
        """the window's pre-norm (T rows), as _mixer"""
        m = self.m
        T = h.shape[0]
        d_, st = G._st(h)
        hn = torch.empty_like(h)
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
        rp = getattr(self, "rpos", None)              # qwen35dense: the rope position apart from the slot (images)
        rv = rp[x.device].view(1) if rp is not None else pv
        q, k = g._rope(q, rv), g._rope(k, rv)
        half = self.kc[l].dtype == torch.float16
        self.kc[l].index_copy_(0, pv, k.to(self.kc[l].dtype))
        self.vc[l].index_copy_(0, pv, v.to(self.vc[l].dtype))
        dev = x.device
        rep = nh // nkv
        if DENSE_K and hd == 256 and rep <= 12:
            # k_attn_dense: only positions 0 .. pos are read (the cache holds KINDI_QXG_LMAX positions)
            qo = q.contiguous()
            part = torch.empty((nh, 16, hd + 2), dtype=torch.float32, device=dev)
            out = torch.empty((1, nh * hd), dtype=torch.float32, device=dev)
            d_, st = G._st(qo)
            G.lib().attn_dense(d_, st, G._p(pos), G._p(qo), G._p(self.kc[l]), G._p(self.vc[l]), nkv, rep, hd,
                               G._p(qg.contiguous()), G._p(part), G._p(out), half=half)
            return out
        ar = self._ar.get(dev)
        if ar is None:                                # (not cached when made inside a capture: see _ones)
            ar = torch.arange(self.lmax, device=dev)
            if not torch.cuda.is_current_stream_capturing():
                self._ar[dev] = ar
        qr = q.view(nkv, rep, hd)
        kc, vc = (self.kc[l].float(), self.vc[l].float()) if half else (self.kc[l], self.vc[l])
        s = torch.einsum("grd,sgd->grs", qr, kc) / math.sqrt(hd)
        s = s.masked_fill((ar > pos)[None, None, :], float("-inf"))
        o = torch.einsum("grs,sgd->grd", torch.softmax(s, -1), vc).reshape(1, -1)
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
