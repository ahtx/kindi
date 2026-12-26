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
from kindi.ctx_limits import check_ctx, multi_card_ctx_limit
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
        if "output.weight" not in W.t and "token_embd.weight" in W.t:
            W.t["output.weight"] = W.t["token_embd.weight"]     # tied embeddings (Qwen3.5-0.8B / 2B)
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

    mrope_assign = "interleaved"     # how the rotary frequencies are shared out among t, h, w (kindi/vision/mrope.py)

    def logits(self, ids, last_n=None, log=None, state=None, streams=None, embeds=None, mpos=None):
        """the reference logits, with image input: embeds is a list of (start, rows [n, H]) that replace the token
        embeddings at those positions (the vision tower's output over the <|image_pad|> run), mpos the int64 [3, T]
        multimodal rope positions of these ids (kindi.vision.mrope.positions). With a state, the shift between cache
        slots and rope positions carries over, so text after an image continues from the image's next position."""
        T = len(ids)
        p0 = state["pos"] if state else 0
        d = state.get("mdelta", 0) if state else 0
        r_end = None
        if embeds is None and mpos is None and any(int(t) < 0 for t in ids):
            from kindi.vision import seq                 # image rows as pseudo-ids (kindi/vision/seq.py)
            ids, embeds, mpos, r_end = seq.resolve(ids, p0 - d)
        if mpos is None and d:
            r = torch.arange(p0 - d, p0 - d + T, dtype=torch.int64)
            mpos = torch.stack([r, r, r])
        if mpos is not None:
            mpos = torch.as_tensor(mpos, dtype=torch.int64)
            if tuple(mpos.shape) != (3, T):
                raise ValueError("mpos is %s, expected (3, %d)" % (tuple(mpos.shape), T))
            if self._mpos_axis is None:
                from kindi.vision import mrope
                sec = self.w.kv.get("%s.rope.dimension_sections" % self.arch) or [11, 11, 10, 0]
                self._mpos_axis = mrope.axis_of_freq(sec, self.rope_dim // 2, self.mrope_assign)
        self._mpos, self._embeds = mpos, embeds
        try:
            out = super(RefModel, self).logits(ids, last_n=last_n, log=log, state=state, streams=streams)
        finally:
            self._mpos, self._embeds = None, None
        if state is not None and mpos is not None and T:
            state["mdelta"] = p0 + T - (r_end if r_end is not None else int(mpos.max()) + 1)
        return out

    def moe(self, l, x):
        """the dense SwiGLU FFN (the name keeps the reference's layer loop)"""
        W = self.w
        p = "blk.%d." % l
        return (F.silu(x @ W.get(p + "ffn_gate.weight").T) * (x @ W.get(p + "ffn_up.weight").T)) \
            @ W.get(p + "ffn_down.weight").T


def _pf_cuda():
    from kindi import pf_core
    return pf_core.cuda_build()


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
            if split is None and os.environ.get("KINDI_QD_SPLIT_AT") and len(self.devices) == 2:
                # KINDI_QD_SPLIT_AT=N: layers 0 .. N - 1 on the first card, the rest on the second (balancing tests)
                at = int(os.environ["KINDI_QD_SPLIT_AT"])
                split = [0 if l < at else 1 for l in range(self.L)]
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
            # gate and up as one matrix (KINDI_QD_GATEUP, default 1): their rows stored back to back, so a prompt chunk
            # takes one GEMM of 2 x FF rows and one SwiGLU kernel; "ffn_gate" / "ffn_up" stay as views of the two
            # halves (the decode's products and LoRA adapters read them by name, the same bytes)
            if os.environ.get("KINDI_QD_GATEUP", "1") != "0":
                for l in range(self.L):
                    g, u = "blk.%d.ffn_gate.weight" % l, "blk.%d.ffn_up.weight" % l
                    if g in self.mat and u in self.mat:
                        (wg, tg, rg, cg), (wu, tu, ru, cu) = self.mat[g], self.mat[u]
                        if tg == tu and cg == cu and wg.device == wu.device:
                            buf = torch.cat([wg, wu])
                            self.mat["blk.%d.ffn_gateup.weight" % l] = (buf, tg, rg + ru, cg)
                            self.mat[g] = (buf[:wg.numel()], tg, rg, cg)
                            self.mat[u] = (buf[wg.numel():], tu, ru, cu)
                            del wg, wu
            torch.cuda.synchronize()
            self.mtp = False
            self.cache_of, self.slot, self.hot, self.hot_count = {}, {}, {}, {}
            self.cpu = None
            self.layer_major = False
            self.all_on_cards = True
            self.draft_ok = False
            # prompt chunks: 2,048 tokens on one card (the dequantization of each matrix to fp16 is per chunk: 512
            # tokens 30% of a read's card time, 2,048 10%; one RTX 3090, 8K read 669 -> 910 tok/s), 512 over several
            # cards (2x RTX 3080 10 GB: 2,048 read 2K slower, 607 vs 670 tok/s, and ran out of memory at 16K; 12-03)
            self.prompt_chunk = int(os.environ.get("KINDI_QD_CHUNK", "2048" if len(devices) == 1 else "512"))
            # the prompt's GEMMs in fp16 (fp32 accumulation) unless KINDI_QXG_PGEMM says otherwise (tf32, fp32: the
            # exact mode). The 16K read with the tiled attention on two 10 GB Ampere cards: fp16 about 1.4x TF32;
            # the token gate passes both (12-02)
            if "KINDI_QXG_PGEMM" not in os.environ:
                G.PGEMM = "fp16"
            # the attention K/V attributes of qwen35moe_gpu.Model.__init__ (not called here): fp32 K/V in the prompt's
            # state unless KINDI_QXG_KV16 (auto: above 32,768 positions), one shared copy with fp16
            kv16 = os.environ.get("KINDI_QXG_KV16", "auto")
            self.kv_dtype = torch.float16 if kv16 == "1" or (kv16 == "auto" and int(os.environ.get(
                "KINDI_QXG_LMAX", "8192")) > 32768) else torch.float32
            self.kv_share = self.kv_dtype == torch.float16 and os.environ.get("KINDI_QXG_KVSHARE", "1") == "1"
            self._kvbuf = {}
            self.times = {"cpu_experts": 0.0}
            self.hotset_path = None
            per, seen = {}, set()
            for name, (w, _, _, _) in self.mat.items():
                if w.data_ptr() in seen or name.endswith(("ffn_gate.weight", "ffn_up.weight")) and                         name.replace("ffn_gate.", "ffn_gateup.").replace("ffn_up.", "ffn_gateup.") in self.mat:
                    continue                        # views of the fused gate/up matrix: counted once
                seen.add(w.data_ptr())
                per[w.device] = per.get(w.device, 0) + w.numel()
            log("Qwen3.8 dense: %d layers on %s (split at %s), %s GB of weights on the cards (%.0f s)" % (
                self.L, [str(d) for d in self.devices],
                [self.dev_of.index(i) for i in range(1, len(self.devices)) if i in self.dev_of],
                ", ".join("%.2f" % (v / 1e9) for v in per.values()), time.time() - t0))
            self.ctx_limit = multi_card_ctx_limit(self.devices)
            if self.ctx_limit:
                log("qwen3.8-27b on %d cards: context limited to %d in 1.0 (longer contexts in 1.0.1)" % (
                    len(set(self.devices)), self.ctx_limit))

        new_state = staticmethod(R.Model.new_state)
        _img = None          # image rows [n, H] of the current logits call; their ids are V + row (see logits)
        _mp = None           # (mpos int64 [3, n] on the card, first slot) of the current call's multimodal positions
        _rshift = 0          # rope position = slot - _rshift (text after an image, from the state's mdelta)

        def logits(self, ids, last_n=None, state=None, tap=None, draft_prefill_retry=False, embeds=None, mpos=None,
                   **kw):
            """image input (1.3): embeds [(start, rows [n, H])] replace the token rows at those positions, mpos (int64
            [3, len(ids)]) are the multimodal rope positions (kindi.vision.mrope). With a state, the rope shift after
            the images is kept in state["mdelta"], so later calls (and the decoder) continue at the image's next
            position (mpos of a continuation must then start at state["pos"] - state["mdelta"]). Without embeds /
            mpos / a shift the text path runs unchanged."""
            d = state.get("mdelta", 0) if state is not None else 0
            busy = self._img is not None or self._mp is not None or self._rshift   # a chunk of an outer call
            if busy or (embeds is None and mpos is None and not d and not any(int(t) < 0 for t in ids)):
                return self._logits_text(ids, last_n, state, tap, draft_prefill_retry, **kw)
            ids = list(ids)
            V = self.ref.w.t["token_embd.weight"][2][1]
            p0 = state["pos"] if state is not None else 0
            r_end = None
            if embeds is None and mpos is None and any(int(t) < 0 for t in ids):
                from kindi.vision import seq             # image rows as pseudo-ids (kindi/vision/seq.py)
                ids, embeds, mpos, r_end = seq.resolve(ids, p0 - d)
            img = None
            if embeds:
                rows, k = [], 0
                for s0, e in embeds:
                    n = e.shape[0]
                    ids[s0:s0 + n] = range(V + k, V + k + n)
                    rows.append(e.float().to(self.devices[0]))
                    k += n
                img = torch.cat(rows).to(self.devices[0])
            mp = None
            if mpos is not None:
                mpos = torch.as_tensor(mpos, dtype=torch.int64)
                if tuple(mpos.shape) != (3, len(ids)):
                    raise ValueError("mpos is %s, expected (3, %d)" % (tuple(mpos.shape), len(ids)))
                mp = (mpos.to(self.devices[-1]), p0)
            self._img, self._mp, self._rshift = img, mp, d
            try:
                out = self._logits_text(ids, last_n, state, tap, draft_prefill_retry, **kw)
            finally:
                self._img, self._mp, self._rshift = None, None, 0
            if state is not None and mpos is not None and len(ids):
                state["mdelta"] = p0 + len(ids) - (r_end if r_end is not None else int(mpos.max()) + 1)
            return out

        def emb_rows(self, ids, dv, name="token_embd.weight", min_rows=32):
            if self._img is None or name != "token_embd.weight":
                return super().emb_rows(ids, dv, name, min_rows)
            V = self.ref.w.t["token_embd.weight"][2][1]
            a = np.asarray(ids, np.int64)
            im = a >= V
            if not im.any():
                return super().emb_rows(ids, dv, name, min_rows)
            out = torch.empty((len(a), self.ref.H), dtype=torch.float32, device=dv)
            if (~im).any():
                out[torch.from_numpy(~im).to(dv)] = super().emb_rows(a[~im].tolist(), dv, name, min_rows)
            out[torch.from_numpy(im).to(dv)] = self._img[torch.from_numpy(a[im] - V).to(self._img.device)].to(dv)
            return out

        def _rope(self, x, pos):
            if self._mp is None:
                if self._rshift:
                    return super()._rope(x, pos - self._rshift)
                return super()._rope(x, pos)
            mp, base = self._mp
            m = self.ref
            if m._mpos_axis is None:
                from kindi.vision import mrope
                sec = m.w.kv.get("%s.rope.dimension_sections" % m.arch) or [11, 11, 10, 0]
                m._mpos_axis = mrope.axis_of_freq(sec, m.rope_dim // 2, m.mrope_assign)
            cache = self.__dict__.setdefault("_mp_axis_dev", {})
            if x.device not in cache:
                cache[x.device] = (m._mpos_axis.to(x.device), m.inv_freq.to(x.device))
            axis, inv = cache[x.device]
            p3 = mp.to(x.device)[:, (pos - base).long()]                   # [3, T]
            ang = (p3[axis].double() * inv[:, None]).T.float()            # [T, half]
            half = m.rope_dim // 2
            c, s_ = ang.cos()[:, None, :], ang.sin()[:, None, :]
            x1, x2, rest = x[..., :half], x[..., half:m.rope_dim], x[..., m.rope_dim:]
            return torch.cat([x1 * c - x2 * s_, x2 * c + x1 * s_, rest], dim=-1)

        def _logits_text(self, ids, last_n=None, state=None, tap=None, draft_prefill_retry=False, **kw):
            """a prompt longer than one chunk, read through a state: layer by layer (every chunk through layer l,
            then layer l + 1) when the card has room to keep the layer's matrices dequantized for all its chunks
            (KINDI_QD_LAYER_MAJOR, auto; 0 off). Each chunk's arithmetic is the chunked path's (the same values,
            positions and state order), so the same logits; the dequantization runs once per layer per prompt, not
            once per chunk. Otherwise the engine's chunked path."""
            check_ctx(self.ctx_limit, state["pos"] if state is not None else 0, len(ids))
            pc = self.prompt_chunk
            lm = os.environ.get("KINDI_QD_LAYER_MAJOR", "auto")
            # auto: one card only. Over several cards the grouped path read 8K +9% on 2x 3080 but the first decode
            # after it hit an illegal address there (with the fp16 shared K/V caches; under investigation), so it
            # runs there only with KINDI_QD_LAYER_MAJOR=1
            if lm == "auto":
                lm = "1" if len(set(self.devices)) == 1 else "0"
            if (state is not None and tap is None and not draft_prefill_retry and pc and len(ids) > pc and last_n
                    and last_n <= pc and lm != "0"):
                out = self._logits_layer_major(list(ids), last_n, state, pc)
                if out is not None:
                    return out
            # kw: the base class's keyword-only arguments (1.2: its chunked read calls self.logits(..., _emit_head=),
            # the MTP prompt read passes _draft_prefix)
            return super().logits(ids, last_n=last_n, state=state, tap=tap, draft_prefill_retry=draft_prefill_retry,
                                  **kw)

        def _dq_sizes(self, l):
            """[(bytes, name)] of layer l's matrices dequantized for the prompt GEMMs, largest first (gate / up are
            views of the fused matrix when there is one)"""
            p = "blk.%d." % l
            per = 2 if G.PGEMM == "fp16" else 4
            fused = p + "ffn_gateup.weight" in self.mat
            return sorted(((r * c * per, n) for n, (_, _, r, c) in self.mat.items() if n.startswith(p)
                           and not (fused and n in (p + "ffn_gate.weight", p + "ffn_up.weight"))), reverse=True)

        def _logits_layer_major(self, ids, last_n, st, pc):
            """the prompt in groups of chunks (KINDI_QD_LM_GROUP tokens; default: the whole prompt on one card,
            2,048 tokens over several), each group layer by layer: within a group every chunk goes through layer l
            before layer l + 1, with layer l's matrices dequantized once for the group. The matrices kept are the
            largest that fit the card's free memory (the rest dequantized per chunk as before). Groups are issued
            one after another without a host wait, so over several cards the first card reads group g + 1 while
            the next one finishes group g. None (the chunked path) when a card cannot keep its largest matrix."""
            m = self.ref
            # the margin: 256 MB plus the K/V this prompt adds on the card (it grows while the prompt is read)
            margin = int(os.environ.get("KINDI_QD_LM_MARGIN_MB", "256")) << 20
            kvb = 2 if self.kv_dtype == torch.float16 else 4
            allow = set()
            for d in self.devices:                  # one free-memory reading per card, before any work
                natt = sum(1 for l in range(self.L) if self.devices[self.dev_of[l]] == d and (l + 1) % m.interval == 0)
                budget = torch.cuda.mem_get_info(d)[0] - margin - natt * len(ids) * m.nkv * m.hd * 2 * kvb
                for l in range(self.L):
                    if self.devices[self.dev_of[l]] != d:
                        continue
                    sizes, used = self._dq_sizes(l), 0
                    if not sizes or sizes[0][0] > budget:
                        if not getattr(self, "_lm_said", False):
                            self._lm_said = True
                            self.log("layer-major prompt off: %s has %.0f MB free for a %.0f MB matrix" % (
                                d, budget / 1e6, sizes[0][0] / 1e6 if sizes else 0))
                        return None
                    for nb, n in sizes:
                        if used + nb <= budget:
                            allow.add(n)
                            used += nb
            if not getattr(self, "_lm_said", False):
                self._lm_said = True
                self.log("layer-major prompt: %d matrices kept dequantized per layer group" % len(allow))
            one = len(set(self.devices)) == 1
            gt = int(os.environ.get("KINDI_QD_LM_GROUP", "0" if one else "2048")) or len(ids)
            gt = max(pc, gt // pc * pc)
            chunks = [ids[i:i + pc] for i in range(0, len(ids), pc)]
            per = gt // pc
            groups = [list(range(i, min(i + per, len(chunks)))) for i in range(0, len(chunks), per)]
            starts, p = [], st["pos"]
            for c in chunks:
                starts.append(p)
                p += len(c)
            pos0 = st["pos"]
            with torch.no_grad():
                hs = [None] * len(chunks)
                for grp in groups:
                    for ci in grp:
                        hs[ci] = self.emb_rows(chunks[ci], self.devices[0]).repeat(1, m.hc)
                    for l in range(self.L):
                        self._dq, self._dq_any, self._dq_allow = {}, True, allow
                        try:
                            for ci in grp:
                                st["pos"] = starts[ci]
                                hs[ci] = self.layer(l, hs[ci], chunks[ci], st)
                        finally:
                            self._dq, self._dq_any, self._dq_allow = None, False, None
                    if grp[-1] != len(chunks) - 1:
                        for ci in grp:               # only the last chunk's rows are needed at the end
                            hs[ci] = None
                out = self.head(hs[-1], min(last_n, len(chunks[-1])))
            st["pos"] = pos0 + len(ids)
            ctx = m.ple_n - 1
            prev = list(st["ids"]) if st["ids"] is not None else [m.ple_eos] * ctx
            st["ids"] = np.asarray((prev + ids)[-ctx:], np.int64)
            return out

        def moe(self, l, x):
            p = "blk.%d." % l
            gu = p + "ffn_gateup.weight"
            if (gu in self.mat and "mv" not in self.__dict__ and x.shape[0] >= G.GEMM_MIN_T and x.is_cuda
                    and _pf_cuda()):
                # a prompt chunk: one GEMM for gate and up, then silu(gate) * up in one kernel (pf_core); not with a
                # LoRA adapter attached (it wraps mv per matrix name)
                from kindi import pf_core
                y = self.mv(gu, x)
                T, ff = y.shape[0], y.shape[1] // 2
                h = torch.empty((T, ff), dtype=torch.float32, device=y.device)
                pf_core.swiglu(y.device.index, torch.cuda.current_stream(y.device).cuda_stream, y, T, ff, h)
                return self.mv(p + "ffn_down.weight", h)
            return self.mv(p + "ffn_down.weight",
                           F.silu(self.mv(p + "ffn_gate.weight", x)) * self.mv(p + "ffn_up.weight", x))

        def ext_off(self, keep_windows=None, n=0):     # n: the base class's signature (1.2: logits passes it)
            dec = getattr(self, "_dec", None)
            if dec is not None and keep_windows is False:
                pass

        def stats(self):
            return {"hot_experts": 0, "cards": [str(d) for d in self.devices]}

        def decoder(self, lmax=None):
            if getattr(self, "_dec", None) is None:
                lmax = lmax or int(os.environ.get("KINDI_QXG_LMAX", "8192"))
                # over several cards the graph decoder hit an illegal address after some prompts (2x RTX 3080, 2K
                # read then a 16-token prompt, 12-03; not found yet): the plain decode there unless
                # KINDI_QD_GRAPH_MULTI=1
                if len(set(self.devices)) > 1 and os.environ.get("KINDI_QD_GRAPH_MULTI", "0") != "1":
                    self._dec = PlainDecoder(self, lmax)
                else:
                    self._dec = GraphDecoder(self, lmax)
            return self._dec

    class PlainDecoder:
        """the GraphDecoder's load / step through Model.logits, one token at a time (no graphs): the prompt's state
        is copied at load, so the caller's state stays the prompt's"""

        def __init__(self, gm, lmax):
            self.g, self.lmax, self.st, self.T, self.ctx = gm, lmax, None, 0, []

        def load(self, st, prefix_key=None):
            """prefix_key (the base class's KV reuse): not reused here; returns False as the base does then"""
            T = st["pos"]
            if T + 1 > self.lmax:
                raise ValueError("the decode caches hold %d positions (KINDI_QXG_LMAX)" % self.lmax)

            def cp(v):
                if torch.is_tensor(v):
                    return v.clone()
                if isinstance(v, dict):
                    return {k: cp(x) for k, x in v.items()}
                if isinstance(v, list):
                    return list(v)
                return v
            self.st = cp(st)
            self.T, self.ctx = T, list(st["ids"] or [])
            return False

        def step(self, tok):
            if self.T + 1 > self.lmax:
                raise ValueError("the decode caches hold %d positions (KINDI_QXG_LMAX)" % self.lmax)
            lg = self.g.logits([int(tok)], last_n=1, state=self.st)[-1]
            self.T += 1
            self.ctx = (self.ctx + [int(tok)])[-1:]
            return lg

        def step_summary(self):
            return {}

    class GraphDecoder(Q.GraphDecoder):
        """one CUDA graph per layer (attention or Gated DeltaNet, then the FFN), one for the head"""

        def __init__(self, gm, lmax):
            self.g, self.m, self.lmax = gm, gm.ref, lmax
            m = self.m
            self.K, self.nsel = G.H, 0
            self._ones_c, self._ar = {}, {}
            self.pos = {dv: torch.zeros((), dtype=torch.long, device=dv) for dv in gm.devices}
            # the rope position of the step: the slot minus the prompt's image shift (state["mdelta"], 0 for text)
            self.rpos = {dv: torch.zeros((), dtype=torch.long, device=dv) for dv in gm.devices}
            self.rdelta = 0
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
                self.rpos[dv].fill_(self.T - self.rdelta)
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

        def load(self, st, **kw):
            r = super().load(st, **kw)
            self.rdelta = int(st.get("mdelta", 0) or 0)
            return r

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
