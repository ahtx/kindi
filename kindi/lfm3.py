"""Kindi engine for LFM3 GGUF files (Liquid AI LFM3-1.7B): the K-quant matrix kernels of the Nanbeige engine (nbq.cu)
and the LFM3 kernels of lfm3.cu, on one card.

The model (from its published config and modeling code, read for the math only): 24 layers, 13 gated short
convolutions (width 7), 6 full-attention and 5 sliding-window (256) attention layers, hidden 2048, SwiGLU 7680, 16
query heads and 4 K/V heads of 128, a sigmoid gate per head on the attention output, RMSNorm on Q and K per head,
RoPE on halves (full layers: base 1e6 and the first 32 of 64 frequencies; sliding layers: base 1e4, all 64), sandwich
norms, and the output head tied to the token embedding (Q6_K in the standard file).

One step and an n-token check pass run the same launches (_pass); the cards before sm_80 and the first version of
this engine read prompts in check passes of 8 tokens. The K/V cache is f16."""
import os

import numpy as np

from . import nanbeige as N
from .nanbeige import NULL, NSPLIT, Engine, Weight


class LfmEngine(Engine):
    def __init__(self, path, ctx=4096, devices=None, log=print, **kw):
        from .gguf import GGUF
        kv = GGUF(path).kv
        a = "lfm3"
        hkv = kv[a + ".attention.head_count_kv"]
        self.kinds = ["conv" if h == 0 else "attn" for h in hkv]
        self.swa = [bool(s) for s in kv[a + ".attention.sliding_window_pattern"]]
        self.window = int(kv.get(a + ".attention.sliding_window", 0))
        self.base_swa = float(kv.get(a + ".rope.freq_base_swa", 10000.0))
        self.conv_w = int(kv.get(a + ".shortconv.l_cache", 7))
        assert self.conv_w == 7, "lfm3.cu is written for width-7 convolutions"
        devices = list(devices) if devices is not None else None
        if devices is not None and len(devices) > 1:
            raise SystemExit("kindi: the LFM3 engine runs on one card")
        super().__init__(path, ctx=ctx, devices=devices[:1] if devices else [0], split=[], kv="f16", log=log, **kw)

    # ------------------------------------------------------------------ the parts the llama engine reads differently
    def _hkv(self, kv):
        return max(kv) if isinstance(kv, list) else kv

    def _nbytes(self, name):
        if name not in self.tinfo:                       # (no output.weight: the head is the token embedding)
            return 0
        return Engine._nbytes(self, name)

    def _per(self, ctx):
        w = max(sum(self._nbytes(n) for n in self.tinfo if n.startswith("blk.%d." % il)) for il in range(self.n_layer))
        return w + self._kvl(ctx)

    def _plan(self, devices):
        if self.ctx <= 0:
            self.ctx = 8192
        return []

    def freqs(self, il):
        half = self.hd // 2
        if self.swa[il]:
            f = 1.0 / (self.base_swa ** (np.arange(half, dtype=np.float64) * 2 / self.hd))
        else:
            f = 1.0 / (self.base ** (np.arange(half, dtype=np.float64) * 2 / self.hd))
            f[half // 2:] = 0.0                           # partial rotary 0.5: a zero tail
        return f.astype(np.float32)

    def _load_card(self, c, first, last):
        cp = self.cp
        E, F, ld = self.n_embd, self.n_ff, self.n_embd + 2 * self.n_kv * self.hd
        with cp.cuda.Device(c.dev):
            c.w["embd"] = self._upload(c, "token_embd.weight")
            # the head is tied to the token table; the cards without dp4a (before sm_61, c.k35) read matrices in the
            # chunk-major layout of nbq_mvc, which the token table does not have (rows are looked up in place): the
            # head gets its own reordered copy there (P100 sm_60: "'Weight' object has no attribute 'nc'")
            c.w["out"] = self._kreorder(c, c.w["embd"]) if c.k35 else c.w["embd"]
            c.w["out_norm"] = self._upload(c, "output_norm.weight")
            c.conv_state = {}
            for il in range(self.n_layer):
                b = "blk.%d." % il
                for t in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
                    c.w[(il, t)] = self._upload(c, b + t + ".weight")
                for t in ("ffn_gate", "ffn_up", "ffn_down"):
                    c.w[(il, t)] = self._upload(c, b + t + ".weight")
                if self.kinds[il] == "conv":
                    c.w[(il, "in_proj")] = self._upload(c, b + "shortconv.in_proj.weight")
                    c.w[(il, "out_proj")] = self._upload(c, b + "shortconv.out_proj.weight")
                    c.w[(il, "conv")] = self._upload(c, b + "shortconv.conv.weight")      # F32 [E][7]
                    c.conv_state[il] = cp.zeros((6, E), cp.float32)
                else:
                    for t in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_gate"):
                        c.w[(il, t)] = self._upload(c, b + t + ".weight")
                    for t in ("attn_q_norm", "attn_k_norm"):
                        c.w[(il, t)] = self._upload(c, b + t + ".weight")
                    c.w[(il, "freq")] = cp.asarray(self.freqs(il))
                    c.kc[il] = cp.zeros((self.n_kv, self.ctx, self.hd), cp.float16)
                    c.vc[il] = cp.zeros((self.n_kv, self.ctx, self.hd), cp.float16)
                if c.k35:
                    cp.get_default_memory_pool().free_all_blocks()
            c.logits = cp.zeros(self.vocab, cp.float32)
            c.am_v = cp.zeros(256, cp.float32)
            c.am_i = cp.zeros(256, cp.int32)
            c.tok_out = cp.zeros(4, cp.int32)
            c.pos = cp.zeros(4, cp.int32)
            c.tok = cp.zeros(4, cp.int32)
            c.s = self._bufs(1)                              # the one-token step's buffers
            c.x, c.xq, c.xs = c.s["X"], c.s["XQ"], c.s["XS"]
            if c.k35 and getattr(c, "kpart", 0):
                c.KPART = cp.zeros(c.kpart, cp.float32)
            cp.cuda.Device().synchronize()

    def _bufs(self, n):
        cp, E, F = self.cp, self.n_embd, self.n_ff
        ld = E + 2 * self.n_kv * self.hd
        return {"X": cp.zeros((n, E), cp.float32), "BR": cp.zeros((n, E), cp.float32),
                "XQ": cp.zeros((n, max(3 * E, F)), cp.int8), "XS": cp.zeros((n, max(3 * E, F) // 32), cp.float32),
                "QKV": cp.zeros((n, ld), cp.float32), "GATE": cp.zeros((n, self.n_head), cp.float32),
                "BCX": cp.zeros((n, 3 * E), cp.float32), "CO": cp.zeros((n, E), cp.float32),
                "GU": cp.zeros((n, 2 * F), cp.float32),
                "PO": cp.zeros(n * self.n_head * NSPLIT * self.hd, cp.float32),
                "PMS": cp.zeros(n * self.n_head * NSPLIT * 2, cp.float32)}

    def _pbufs(self, c):
        """the buffers of n-token passes (check passes of up to 8 tokens and prompt chunks of up to CHUNK)"""
        if not hasattr(c, "X"):
            with self.cp.cuda.Device(c.dev):
                c.r = self._bufs(N.CHUNK)
                c.X, c.XQ, c.XS = c.r["X"], c.r["XQ"], c.r["XS"]
                c.TOK = self.cp.zeros(N.CHUNK, self.cp.int32)
                c.P = self.cp.zeros(N.CHUNK, self.cp.int32)
                # the zero fills run on the legacy stream, the passes on c.stream (non-blocking): without this wait
                # the first prompt raced them (RTX 4060 Ti, T4: the first answer all token 0, right with
                # CUDA_LAUNCH_BLOCKING=1)
                self.cp.cuda.Device().synchronize()

    # ------------------------------------------------------------------ the launches
    def _mat(self, c, w, n, y, ldy, yo, xq, xs):
        """y[t][yo + r] = W x_t for the n token rows (int8 runs xq, xs)"""
        if n == 1:
            if xq is not c.xq:                             # _mv reads the step's c.xq / c.xs
                raise AssertionError("one-token products read c.xq")
            return self._mv(c, w, y.ravel()[yo:])
        if n > 8 and (self.tc or c.k35):                   # a prompt chunk: int8 tensor-core GEMM / Kepler cuBLAS
            assert xq is c.XQ
            return self._mm(c, w, n, y, ldy, yo)
        for t0 in range(0, n, 8):                          # the n-token decode kernels, 8 rows at a time
            m = min(8, n - t0)
            self._mvn(c, w, m, y[t0:], ldy, yo, xq=xq.ravel()[t0 * w.cols:], xs=xs.ravel()[t0 * w.cols // 32:])

    def _pass(self, c, n, b, tok, pos, head):
        """the launches of n tokens (tok, pos: device arrays) with the buffer set b"""
        k, E, F = c.k, self.n_embd, self.n_ff
        eps = np.float32(self.eps)
        ld = E + 2 * self.n_kv * self.hd
        scale = np.float32(1.0 / np.sqrt(self.hd))
        X, BR, XQ, XS = b["X"], b["BR"], b["XQ"], b["XS"]
        embd = c.w["embd"]
        k["nbq_embed_t%d" % embd.ty](((E // 32 + 7) // 8, n), (256,), (embd.body, embd.d, tok, np.int32(E), X))
        k["nbq_add_rms_q8_rows"]((n,), (1024,), (X, NULL, c.w[(0, "attn_norm")], np.int32(E), eps, XQ, XS))
        g4 = "nbq_attn_part" + ("" if self.G == 7 else "_g%d" % self.G)
        for il in range(self.n_layer):
            if self.kinds[il] == "conv":
                self._mat(c, c.w[(il, "in_proj")], n, b["BCX"], 3 * E, 0, XQ, XS)
                k["lfm_conv_rows"](((E + 127) // 128,), (128,), (b["BCX"], np.int32(3 * E), np.int32(n),
                                   c.w[(il, "conv")], c.conv_state[il], np.int32(E), b["CO"]))
                k["nbq_q8_rows"](((E // 32 + 7) // 8, n), (256,), (b["CO"], np.int32(E), XQ, XS))
                self._mat(c, c.w[(il, "out_proj")], n, BR, E, 0, XQ, XS)
            else:
                self._mat(c, c.w[(il, "attn_q")], n, b["QKV"], ld, 0, XQ, XS)
                self._mat(c, c.w[(il, "attn_k")], n, b["QKV"], ld, E, XQ, XS)
                self._mat(c, c.w[(il, "attn_v")], n, b["QKV"], ld, E + self.n_kv * self.hd, XQ, XS)
                self._mat(c, c.w[(il, "attn_gate")], n, b["GATE"], self.n_head, 0, XQ, XS)
                k["lfm_qk_rope_store_rows"]((self.n_head + self.n_kv, n), (128,), (
                    b["QKV"], np.int32(ld), pos, np.int32(self.n_head), np.int32(self.n_kv),
                    c.w[(il, "attn_q_norm")], c.w[(il, "attn_k_norm")], eps, c.w[(il, "freq")],
                    c.kc[il], c.vc[il], np.int32(self.ctx)))
                if self.swa[il]:
                    k["nbq_attn_part_g4w"]((self.n_kv, NSPLIT, n), (256,), (b["QKV"], c.kc[il], c.vc[il], pos,
                                           np.int32(self.ctx), scale, b["PO"], b["PMS"], np.int32(ld),
                                           np.int32(self.window)))
                else:
                    k[g4]((self.n_kv, NSPLIT, n), (256,), (b["QKV"], c.kc[il], c.vc[il], pos, np.int32(self.ctx),
                          scale, b["PO"], b["PMS"], np.int32(ld)))
                k["lfm_attn_merge_gate_q8_rows"]((self.n_head, n), (128,), (b["PO"], b["PMS"], np.int32(NSPLIT),
                                                 b["GATE"], np.int32(self.n_head), XQ, XS))
                self._mat(c, c.w[(il, "attn_output")], n, BR, E, 0, XQ, XS)
            k["lfm_post_add_rms_q8_rows"]((n,), (1024,), (X, BR, c.w[(il, "post_attention_norm")],
                                          c.w[(il, "ffn_norm")], np.int32(E), eps, XQ, XS))
            self._mat(c, c.w[(il, "ffn_gate")], n, b["GU"], 2 * F, 0, XQ, XS)
            self._mat(c, c.w[(il, "ffn_up")], n, b["GU"], 2 * F, F, XQ, XS)
            k["nbq_swiglu_q8_rows"](((F // 32 + 7) // 8, n), (256,), (b["GU"], np.int32(F), XQ, XS))
            self._mat(c, c.w[(il, "ffn_down")], n, BR, E, 0, XQ, XS)
            nxt = c.w[(il + 1, "attn_norm")] if il + 1 < self.n_layer else c.w["out_norm"]
            k["lfm_post_add_rms_q8_rows"]((n,), (1024,), (X, BR, c.w[(il, "post_ffw_norm")], nxt, np.int32(E), eps,
                                          XQ, XS))
        if head == "one":                                  # the step: logits and the greedy token of the token
            self._mv(c, c.w["out"], c.logits)
            k["nbq_argmax_part"]((256,), (256,), (c.logits, np.int32(self.vocab), c.am_v, c.am_i))
            k["nbq_argmax_final"]((1,), (32,), (c.am_v, c.am_i, np.int32(256), c.tok_out, NULL))
        elif head == "rows":
            self._mvn(c, c.w["out"], n, c.LOG, self.vocab, 0, xq=XQ, xs=XS)
            k["nbq_argmax_rows"]((n,), (1024,), (c.LOG, np.int32(self.vocab), np.int32(self.vocab), c.TOKS))

    def _layers(self, c, first, head):
        self._pass(c, 1, c.s, c.tok, c.pos, "one" if head else None)

    def _check_card(self, c, n, first, head):
        self._pass(c, n, c.r, c.TOK, c.P, "rows" if head else None)

    def prefill_batch(self, ids, pos0=0, chunk=None, hidden=None):
        """the prompt in chunks of up to CHUNK tokens (no graph; the matrix products of _mat), then the head on the
        last token; returns its greedy token and leaves its logits in c.logits"""
        cp, E = self.cp, self.n_embd
        c = self.cards[0]
        if len(ids) == 1:
            return self.step(ids[0], pos0)
        self._pbufs(c)
        chunk = min(N.CHUNK, chunk or int(os.environ.get("KINDI_LFM_PCHUNK", "256")))
        with cp.cuda.Device(c.dev), c.stream:
            for s in range(0, len(ids), chunk):
                part = ids[s:s + chunk]
                n = len(part)
                c.TOK[:n] = cp.asarray(np.asarray(part, np.int32))
                c.P[:n] = cp.arange(pos0 + s, pos0 + s + n, dtype=cp.int32)
                self._pass(c, n, c.r, c.TOK, c.P, None)
            c.xq[0, :E] = c.r["XQ"].ravel()[(n - 1) * E:n * E]       # the last row's normed input of the head
            c.xs[0, :E // 32] = c.r["XS"].ravel()[(n - 1) * E // 32:n * E // 32]
            k = c.k
            self._mv(c, c.w["out"], c.logits)
            k["nbq_argmax_part"]((256,), (256,), (c.logits, np.int32(self.vocab), c.am_v, c.am_i))
            k["nbq_argmax_final"]((1,), (32,), (c.am_v, c.am_i, np.int32(256), c.tok_out, NULL))
            t = int(c.tok_out[0].get())
        return t

    def reset(self):
        """forget the convolution states (a new sequence from position 0)"""
        for c in self.cards:
            with self.cp.cuda.Device(c.dev):
                for s in c.conv_state.values():
                    s.fill(0)
                self.cp.cuda.Device().synchronize()

    def generate(self, ids, n, batch=True):
        self.reset()
        return Engine.generate(self, ids, n, batch)
