"""Server backend "kindi_dense" for the common dense families (Llama 3.x, Qwen2, Qwen3) from standard GGUF files: the
Lightning backend (GGUF chat template, thinking block, tool calls, sampling, prompt reuse; kindi/lightning_gen.py)
over DenseEngine, which gives kindi.dense_ref.DenseRef the interface of the card engines. The engine runs on the card
when PyTorch sees one (matrices in fp16) and on the CPU otherwise (fp32); KINDI_DENSE_DEVICE=cpu forces the CPU."""
import os
import threading

import numpy as np
import torch

from .dense_ref import DenseRef
from .lightning_gen import LightningBackend

CHUNK = 512
TC_N = 512                  # tokens of a prompt chunk on the tensor cores
TC_T = 8                    # tokens of the smallest prompt graph (int8 tensor cores, sm_80+): a rest of 2-16 tokens
TC_MIN = 128                # shorter tails (and prompts) take the small chunks below
TC_S = 128                  # tokens of a small prompt chunk on the tensor cores (the rest of a prompt after the 512-token chunks)
TAIL_STEPS = int(os.environ.get("KINDI_DENSE_TAIL_STEPS", "3"))     # at most this many last tokens go as one-token decode steps


def _check_pass():
    """speculative decoding's n <= 8 check pass runs here (int8 tensor cores; the dp4a prompt GEMMs of sm_61-75 do not count)"""
    from . import dense_tc
    return dense_tc.check_pass()


class DenseEngine(object):
    """the interface of lightning.Engine over DenseRef"""

    def __init__(self, path, ctx, log=print, quant=None, auto_kvq=True):
        dev = os.environ.get("KINDI_DENSE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.m = DenseRef(path, device=dev, quant=quant)
        self.log = log
        from .dense_cli import train_ctx
        self.ctx = train_ctx(ctx, self.m.ctx_train, log)
        self.cp = None
        self.pos = 0
        self.kvq_auto = False                     # the 4-bit K/V cache chosen by itself (_kvq_bits)
        self.st = self.m.kvq_state(self.ctx, bits=self._kvq_bits(log, auto_kvq)) if dev.startswith("cuda") \
            else self.m.new_state(self.ctx)
        if self.st.get("kvq") is None:
            from . import kvq
            from .qx_gpu import is_hip
            m = self.m
            why = (kvq.HIP_WHY if is_hip() else "this model has sliding-window layers" if m.window else "this model caps its attention scores"
                   if m.attn_cap else "head size %d / %d query heads a K/V head is not supported" % (m.hd, m.nh // m.nkv)
                   if not kvq.supported(m.hd, m.nh // m.nkv) else "it needs a CUDA card")
            kvq.ignored("dense", log=log, why=why)
        if self.st.get("kvq") is not None and not self.kvq_auto:
            c = self.st["kvq"]
            log("dense: K/V cache in %d bits a value (KINDI_KVQ), the last %d positions in fp16: %.2f GB for %d positions "
                "(fp16: %.2f GB)" % (c.bits, c.win, c.nbytes() / 1e9, self.ctx,
                                     2 * self.m.L * self.m.nkv * self.ctx * self.m.hd * 2 / 1e9))
        self.z = None
        self.last = None
        self.dec = None
        self.dec_v = None
        self.tcd = None
        self.emb_rows = None                     # (Molmo3) image embedding rows fp32 (R, H) on dev, and their positions
        self.emb_rows_c = None
        self.emb_map = None                      # absolute prompt position -> row index
        self._hist = [0] * (self.ctx + 16)
        self.graph = dev.startswith("cuda") and os.environ.get("KINDI_DENSE_GRAPH", "1") != "0"
        self._snap = None
        self._plan = []                           # speculative decoding: the (input, greedy answer) pairs still to come
        self.spec = None                          # (draft DenseEngine, k) once attach_draft() ran
        self.spec_on = False                      # per request: greedy decoding without logits or penalties
        self.spec_stats = [0, 0]
        self._dpos = 0                            # the draft's K/V rows 0 .. _dpos - 1 match _hist
        # sliding-window layers keep a ring of K/V rows (DenseRef.kv_rows): it holds the rows of positions [_ra, _rb) of the
        # sequence in _hist; a pass at p needs [max(0, p - window + 1), p) of them. A rewind further back than the ring
        # reaches restores a checkpoint (the window's rows copied to the host at a snapshot and at the end of a prompt)
        # and reads on from it, or reads the sequence again from 0.
        self._ring = [l for l in range(self.m.L) if (self.m.kv_rows(l, self.ctx) or self.ctx) < self.ctx]
        self._rrows = self.m.kv_rows(self._ring[0], self.ctx) if self._ring else 0
        self._ra = self._rb = 0
        self._ckpt = {}                           # tag -> (position c, tokens [0, c), host rows of [c - window + 1, c))
        self._replaying = False
        self.ring_stats = [0, 0]                  # checkpoint restores, reads from 0
        log("dense engine: %s, %d layers on %s (%s)" % (self.m.arch, self.m.L, dev, str(self.m.wdt).replace("torch.", "")))

    def _kvq_bits(self, log, auto_kvq=True):
        """the K/V cache's bits a value: KINDI_KVQ=4 / 3 when set; else, in the fast mode, 4 when the fp16 cache of the
        context does not fit on the card's free memory (DenseRef.kv_fit) and the model allows it, and a stop naming the largest
        context that fits when the 4-bit cache does not fit either; else 0 (fp16: the same state and code path as without
        the quantized cache). KINDI_KVQ=0 and the exact mode (KINDI_FAST=0) keep fp16."""
        from . import kvq
        from .qx_gpu import is_hip
        self.kvq_auto = False
        bits = kvq.mode()
        if is_hip():                    # (not validated on AMD in 1.3: explicit settings log in __init__, auto keeps fp16)
            return 0
        if bits or not auto_kvq or not kvq.auto() or not self.m.kvq_ok():
            return bits
        from .dense_ref import FIT_RESERVE
        n16, n4, free = self.m.kv_fit(self.ctx)
        if n16 <= free:
            return 0
        if n4 > free:
            best = self.m.kvq_max_ctx(free)
            raise SystemExit("kindi: a context of %d positions does not fit on this card: it needs %.2f GB with the fp16 K/V "
                             "cache and %.2f GB with the 4-bit cache, and %.2f GB are free (%.2f GB kept in reserve). The "
                             "largest context that fits with the 4-bit cache is %d; set KINDI_CTX=%d or less"
                             % (self.ctx, n16 / 1e9, n4 / 1e9, free / 1e9, FIT_RESERVE / 1e9, best, best))
        log("dense: context %d needs %.2f GB with an fp16 K/V cache, %.2f GB are free (%.2f GB kept in reserve): the 4-bit "
            "K/V cache is chosen (%.2f GB; KINDI_KVQ=0 keeps fp16)" % (self.ctx, n16 / 1e9, free / 1e9, FIT_RESERVE / 1e9,
                                                                     n4 / 1e9))
        self.kvq_auto = True
        return 4

    @property
    def logits(self):
        return self.z

    def reset(self):
        self._plan = []
        self._dpos = 0
        self._ra = self._rb = 0
        for c, toks, host in self._ckpt.values():   # (a new sequence: the old checkpoints go; a host buffer is kept for reuse)
            if host is not None:
                self._spare = host
        self._ckpt.clear()
        self.st["pos"] = 0                        # (the K/V rows stay: the decoder's graph holds their addresses)
        self.pos = 0

    def attach_embeds(self, embeds):
        """Molmo3 image rows: embeds [(positions, rows [N, H] fp32)] as vision.molmo3.expand_prompt returns them (or
        None): the rows replace the token embeddings at those absolute prompt positions. The caller keeps a different
        image's cached K/V rows apart (the token ids of two images of one layout are the same)."""
        if not embeds:
            self.emb_map = None
            return
        from .dense_dec import _cu
        dev, H = self.m.dev, self.m.H
        pos, rows = [], []
        for ps, r in embeds:
            pos += [int(p) for p in ps]
            rows.append(torch.as_tensor(r, dtype=torch.float32).reshape(len(ps), -1))
        rows = torch.cat(rows, 0).to(dev)
        R = rows.shape[0]
        if self.emb_rows is None or self.emb_rows.shape[0] < R:
            cap = max(R, 2048)
            self.emb_rows = torch.zeros(cap, H, device=dev, dtype=torch.float32)
            self.emb_rows_c = _cu(self.emb_rows)
            for nm in ("tcd", "tcs", "tct", "dec", "dec_v"):     # (decoders made without the rows: rebuilt with them)
                if hasattr(self, nm):
                    setattr(self, nm, None)
        self.emb_rows[:R].copy_(rows)
        self.emb_map = {p: i for i, p in enumerate(pos)}

    def _mkdec(self, d):
        """a new decoder reads the image rows when the engine holds them"""
        d.eb_rows_c = self.emb_rows_c if self.emb_map is not None else None
        return d

    def _emb_bind(self, d, start):
        """the image row of each token of decoder d's chunk at positions start .. start + d.n - 1 (-1: the token
        embedding); a decoder that reads rows is cleared when the engine holds none"""
        if d is None:
            return
        if self.emb_map is None or d.eb_rows_c is None:
            if d.eb_rows_c is not None:
                d.set_rows(d.eb_rows_c, [-1] * d.n)
            return
        if d.eb_rows_c is not self.emb_rows_c:
            d.eb_rows_c = self.emb_rows_c
        d.set_rows(self.emb_rows_c, [self.emb_map.get(start + t, -1) for t in range(d.n)])

    def _emb_where(self, start, n):
        """(rows, {local index: row}) for the torch logits path over n tokens at positions start .. (or None)"""
        if not self.emb_map:
            return None
        w = {t: self.emb_map[start + t] for t in range(n) if (start + t) in self.emb_map}
        return (self.emb_rows, w) if w else None

    def _tc_decoder(self):
        """the 512-token prompt graph on int8 tensor cores, when every projection of the model is a Q4_K / Q5_K / Q6_K matrix"""
        if self.tcd is None:
            self.tcd = False
            from . import dense_tc
            if self.m.dev.type == "cuda" and dense_tc.enabled() and (self.m.w.has("blk.0.ffn_gate.weight") or
                                                                         self.m.arch == "phi3"):
                from .dense_dec import Decoder
                try:
                    d = self._mkdec(Decoder(self.m, self.st, n=TC_N, tc=True, head=False))
                    mats = [w for l in d.layers for k in ("qkv", "gu") for w in l[k]] + [l[k] for l in d.layers for k in ("o", "down")]
                    if all(hasattr(w, "ty") and dense_tc.usable(w.ty, w.cols) for w in mats):
                        self.tcd = d
                except Exception as e:                       # (no int8 kernels here: the fp16 route)
                    self.log("dense: the int8 prompt path is off (%s)" % str(e)[:80])
        return self.tcd or None

    # ------------------------------------------------------------------ the K/V ring of the sliding-window layers
    def _ring_ok(self, p):
        return p <= self._rb and self._ra <= max(0, p - self.m.window + 1)

    def _wrote(self, p, e):
        """the ring rows of positions [p, e) were written (from a state that held what they needed)"""
        c = self.st.get("kvq")
        if c is not None and e > p:
            c.top = e
        if self._ring and e > p:
            self._ra, self._rb = max(self._ra, e - self._rrows), e

    def _ring_prepare(self, p, e):
        """before the passes that write positions [p, e): make the ring hold the rows they need (restore a checkpoint and
        read on, or read again from 0), and copy a checkpoint still in the ring to the host when these writes reach it"""
        c = self.st.get("kvq")
        if c is not None and p < c.top:         # a rewind: the window's rows the ring no longer holds, from their codes
            c.refill(p - c.win, min(p, c.top - c.rr))
            c.top = p
        if not self._ring:
            return
        if not self._replaying and not self._ring_ok(p):
            best = None
            for tag, (c, toks, host) in self._ckpt.items():
                if c <= p and (best is None or c > best[1]) and self._hist[:c] == toks:
                    best = (tag, c)
            self._replaying = True
            try:
                if best is not None:
                    self._ckpt_load(best[0])
                    self.ring_stats[0] += 1
                    c = best[1]
                else:
                    self._ra = self._rb = 0
                    self.ring_stats[1] += 1
                    c = 0
                if p > c:
                    self.prefill_body(self._hist[c:p], c)
            finally:
                self._replaying = False
        # a checkpoint whose rows are still only in the ring: writes up to c + reach leave them alone; writes further on
        # copy them to the host first; writes before c of other tokens end it (writes of the same tokens keep it)
        reach = self._rrows - self.m.window
        for tag, (c, toks, host) in list(self._ckpt.items()):
            if host is not None:
                continue
            if p < c:
                q = min(e, c)
                if self._hist[p:q] != toks[p:q]:
                    del self._ckpt[tag]
                    continue
            if e > c + reach:
                self._ckpt_copy(tag)

    def _ckpt_save(self, tag):
        """a checkpoint at the current position: its window's rows stay in the ring until a write would reach them
        (_ring_prepare copies them to the host then: most replies end before that)"""
        if not self._ring:
            return
        c = self.pos
        old = self._ckpt.pop(tag, None)
        if self._ring_ok(c):
            self._ckpt[tag] = (c, list(self._hist[:c]), None)
            if old is not None and old[2] is not None:
                self._spare = old[2]

    def _ckpt_copy(self, tag):
        c, toks, _ = self._ckpt[tag]
        W, nkv, hd = self.m.window, self.m.nkv, self.m.hd
        idx = torch.arange(max(0, c - W + 1), c, device=self.m.dev) % self._rrows
        n = int(idx.numel())
        host = getattr(self, "_spare", None)
        self._spare = None
        if host is None:
            host = torch.empty((len(self._ring), 2, nkv * (W - 1) * hd), dtype=torch.float16,
                               pin_memory=self.m.dev.type == "cuda")
        for i, l in enumerate(self._ring):
            for j, kv in enumerate(("k", "v")):
                host[i, j, :nkv * n * hd].copy_(self.st[kv][l][:, idx].reshape(-1), non_blocking=True)
        if self.m.dev.type == "cuda":
            torch.cuda.current_stream().synchronize()
        self._ckpt[tag] = (c, toks, host)

    def _ckpt_load(self, tag):
        c, _, host = self._ckpt[tag]
        W, nkv, hd = self.m.window, self.m.nkv, self.m.hd
        lo = max(0, c - W + 1)
        if host is not None:                    # (a checkpoint not copied still has its rows in the ring)
            idx = torch.arange(lo, c, device=self.m.dev) % self._rrows
            n = int(idx.numel())
            for i, l in enumerate(self._ring):
                for j, kv in enumerate(("k", "v")):
                    self.st[kv][l][:, idx] = host[i, j, :nkv * n * hd].view(nkv, n, hd).to(self.m.dev, non_blocking=True)
        self._ra, self._rb = lo, c
        self.pos = self.st["pos"] = c

    def prefill_body(self, ids, start):
        """read ids without computing the head"""
        ids = list(ids)
        self._hist[start:start + len(ids)] = ids
        if ids:
            self._ring_prepare(start, start + len(ids))
        self._dpos = min(self._dpos, start)
        i = 0
        cap = self.st["cap"]
        d = self._tc_decoder() if len(ids) >= TC_MIN else None
        while d is not None and len(ids) - i >= TC_MIN and start + i + TC_N <= cap:
            chunk = ids[i:i + TC_N]
            self._emb_bind(d, start + i)
            d.run(chunk + [0] * (TC_N - len(chunk)), start + i)
            i += len(chunk)
        if self.graph and self.m.dev.type == "cuda":
            # the short rest on the card's graphs: chunks of TC_S tokens on the int8 tensor cores, the last few tokens
            # (and files without int8 kernels) as one-token decode steps
            dt = self._tc_tiny() if 1 < len(ids) - i <= 2 * TC_T else None
            while dt is not None and i < len(ids) and start + i + TC_T <= cap:      # (one pass costs about one decode step)
                chunk = ids[i:i + TC_T]
                self._emb_bind(dt, start + i)
                dt.run(chunk + [0] * (TC_T - len(chunk)), start + i)
                i += len(chunk)
            ds = self._tc_small() if len(ids) - i > TAIL_STEPS else None
            while ds is not None and len(ids) - i > TAIL_STEPS and start + i + TC_S <= cap:
                chunk = ids[i:i + TC_S]
                self._emb_bind(ds, start + i)
                ds.run(chunk + [0] * (TC_S - len(chunk)), start + i)
                i += len(chunk)
            if i < len(ids) and len(ids) - i <= max(TAIL_STEPS, 16):
                dec = self.decoder()
                for j in range(i, len(ids)):
                    self._emb_bind(dec, start + j)
                    dec.run([ids[j]], start + j)
                i = len(ids)
        for j in range(i, len(ids), CHUNK):
            self.st["pos"] = start + j
            self.m.logits(ids[j:j + CHUNK], self.st, head=False, embeds=self._emb_where(start + j, len(ids[j:j + CHUNK])))
        self.pos = start + len(ids)
        self.st["pos"] = self.pos
        self._wrote(start, self.pos)

    def prefill(self, ids, start):
        ids = list(ids)
        if start == 0:
            self.reset()
        self._hist[start:start + len(ids)] = ids
        self._ring_prepare(start, start + len(ids))
        if len(ids) > 1:
            self.prefill_body(ids[:-1], start)
        self._hist[start + len(ids) - 1] = ids[-1]
        self._plan = []
        if self.graph and self.m.dev.type == "cuda":           # the last token: a decode step of the graph decoder
            dec = self.decoder()
            self._emb_bind(dec, start + len(ids) - 1)
            self.last = dec.run([ids[-1]], start + len(ids) - 1)[0]
            self.z = dec.logits
            self.pos = start + len(ids)
            self.st["pos"] = self.pos
            self._wrote(start + len(ids) - 1, self.pos)
            self._ckpt_save("end")
            return self.last
        self.st["pos"] = start + len(ids) - 1
        self.z = self.m.logits(ids[-1:], self.st, embeds=self._emb_where(start + len(ids) - 1, 1))
        self.pos = start + len(ids)
        self.st["pos"] = self.pos
        self._wrote(start + len(ids) - 1, self.pos)
        self._ckpt_save("end")
        self.last = int(self.z.argmax())
        return self.last

    def _tc_small(self):
        """the TC_S-token prompt graph (the rest of a prompt), when the 512-token one exists"""
        if getattr(self, "tcs", None) is None:
            self.tcs = False
            if self._tc_decoder() is not None:
                from .dense_dec import Decoder
                self.tcs = self._mkdec(Decoder(self.m, self.st, n=TC_S, tc=True, head=False))
        return self.tcs or None

    def _tc_tiny(self):
        """the TC_T-token prompt graph (a short rest of a prompt), when the 512-token one exists and the card runs the n <= 8
        int8 products (KINDI_DENSE_TINY=0: off)"""
        if getattr(self, "tct", None) is None:
            self.tct = False
            if os.environ.get("KINDI_DENSE_TINY", "1") != "0" and self._tc_decoder() is not None and _check_pass():
                from .dense_dec import Decoder
                self.tct = self._mkdec(Decoder(self.m, self.st, n=TC_T, tc=True, head=False))
        return self.tct or None

    def decoder(self):
        """the one-token graph decoder of this engine"""
        if self.dec is None:
            from .dense_dec import Decoder
            tcok = os.environ.get("KINDI_DENSE_TCDEC") == "1" and self._tc_decoder() is not None and _check_pass()
            self.dec = self._mkdec(Decoder(self.m, self.st, n=1, tc=tcok))
        return self.dec

    def attach_draft(self, draft, k=4):
        """lossless speculative decoding with a smaller engine of the same vocabulary: greedy steps are then served by rounds
        of one CUDA graph (the draft's k + 1 steps, one check pass of k + 1 tokens, the accept loop). Only where the check pass
        computes every token as plain decoding does (the output equals plain greedy; see tools/dense_serve_check.py)."""
        self.spec = (draft, int(k))
        self._dpos = 0

    def _spec_step(self, tok):
        """the greedy token after tok, from the plan of an earlier round or from a new round; None when a plain step is needed"""
        draft, k = self.spec
        if self._plan and self._plan[0][0] == tok:
            _, out = self._plan.pop(0)
            self._hist[self.pos] = tok
            self.pos += 1
            self.st["pos"] = self.pos
            self.last = out
            return out
        self._plan = []
        self._dpos = min(self._dpos, self.pos)
        p = self.pos
        if p + k + 3 >= self.st["cap"] or p + k + 3 >= draft.st["cap"] or self._tc_decoder() is None or not _check_pass():
            return None
        if self._dpos < p:
            draft.prefill_body(self._hist[self._dpos:p], self._dpos)          # the draft reads what plain steps added
        if self.dec_v is None or self.dec_v.n != k + 1:
            from .dense_dec import Decoder
            self.dec_v = self._mkdec(Decoder(self.m, self.st, n=k + 1, tc=True))
            self._emb_bind(self.dec_v, self.pos)
        key = (id(draft), k)
        if getattr(self, "_rnd", (None,))[0] != key:
            self._rnd = (key, self.dec_v.round_graph(draft.decoder(), k))
        m, toks = self._rnd[1](tok, p)
        self._hist[p] = tok
        self._hist[p + 1:p + 1 + m] = toks[:m]
        self._plan = [(toks[j], toks[j + 1]) for j in range(m)]
        self._dpos = p + m + 1
        self.pos = p + 1
        self.st["pos"] = self.pos
        self.last = toks[0]
        self.spec_stats[0] += 1
        self.spec_stats[1] += m
        return toks[0]

    def step(self, tok=None):
        if tok is None:
            tok = self.last
        if self.spec and self.spec_on:
            r = self._spec_step(int(tok))
            if r is not None:
                return r
        self._plan = []
        self._dpos = min(self._dpos, self.pos)
        self._hist[self.pos] = int(tok)
        self._ring_prepare(self.pos, self.pos + 1)
        if self.graph:
            if self.dec is None:
                from .dense_dec import Decoder
                # int8 tensor cores where the file allows: a decode step and a check pass of k + 1 tokens then compute every
                # (KINDI_DENSE_TCDEC=1: the one-token decoder on int8 tensor cores too; CUDA-core kernels are faster for one token)
                tcok = os.environ.get("KINDI_DENSE_TCDEC") == "1" and self._tc_decoder() is not None and _check_pass()
                self.dec = self._mkdec(Decoder(self.m, self.st, n=1, tc=tcok))
            self._emb_bind(self.dec, self.pos)
            self.last = self.dec.step(int(tok), self.pos)
            self.z = self.dec.logits
        else:
            self.z = self.m.logits([int(tok)], self.st)
            self.last = int(self.z.argmax())
        self.pos += 1
        self.st["pos"] = self.pos
        self._wrote(self.pos - 1, self.pos)
        return self.last

    def step_begin(self, tok):
        """step() without waiting for the card's token: returns a function that waits and returns it (the caller handles
        the text of tok meanwhile), or None where step() must be used (speculative decoding, no graph decoder)"""
        if (self.spec and self.spec_on) or not self.graph or os.environ.get("KINDI_DENSE_ASYNC", "1") == "0":
            return None
        self._plan = []
        self._dpos = min(self._dpos, self.pos)
        self._hist[self.pos] = int(tok)
        self._ring_prepare(self.pos, self.pos + 1)
        dec = self.decoder()
        wait = dec.run_async([int(tok)], self.pos)
        self.z = dec.logits
        self.pos += 1
        self.st["pos"] = self.pos
        self._wrote(self.pos - 1, self.pos)

        def done():
            self.last = wait()[0]
            return self.last
        return done

    def snapshot(self, edited=False):
        self._plan = []
        self._snap = self.pos                     # (the K/V rows are indexed by position: a rewind keeps them;
        self._ckpt_save("edit" if edited else "snap")       # a ring's window is copied to the host)

    def restore(self, edited=False):
        self._plan = []
        self._dpos = min(self._dpos, self._snap)
        self.pos = self.st["pos"] = self._snap

    def spec_generate(self, ids, n, draft, k=4):
        """n greedy tokens after the prompt ids, drafted by a small engine of the same vocabulary (DenseEngine) and checked
        by this one k + 1 tokens at a pass: the tokens are exactly this model's own greedy tokens (a drafted token is
        kept only where this model's greedy choice at that position is the same)."""
        from .dense_dec import Decoder
        if self.dec_v is None or self.dec_v.n != k + 1:
            self.dec_v = self._mkdec(Decoder(self.m, self.st, n=k + 1, tc=self._tc_decoder() is not None))       # (int8 tensor cores where the file allows)
        self.prefill(ids, 0)
        draft.prefill(ids, 0)
        self._hist[:len(ids)] = list(ids)
        cur, out = self.last, [self.last]
        rnd = None
        self.spec_stats = [0, 0]                      # rounds, drafted tokens kept
        self._dpos = len(ids)
        while len(out) < n:
            p = self.pos                               # the target has read everything before cur
            if rnd is None:
                key = (id(draft), k)
                if getattr(self, "_rnd", (None,))[0] != key:
                    self._rnd = (key, self.dec_v.round_graph(draft.decoder(), k))
                rnd = self._rnd[1]
                m, toks = rnd(cur, p)
            else:
                m, toks = rnd()
            out.extend(toks)
            self._hist[p:p + m + 1] = ([cur] + toks[:m])
            cur = toks[m]
            self.pos = self.st["pos"] = p + m + 1
            self.last = cur
            self.spec_stats[0] += 1
            self.spec_stats[1] += m
        return out[:n]

    def candidates(self, w):
        z = self.z
        idx = torch.nonzero(z >= z.max() - w).flatten()
        if idx.numel() > 4096:
            return None
        return idx.cpu().numpy().astype(np.int64), z[idx].cpu().numpy().astype(np.float64)

    def generate(self, ids, n):
        self.reset()
        out = [self.prefill(list(ids), 0)]
        while len(out) < n:
            out.append(self.step())
        return out


from .dense_cli import NEAR_TIE, TURN_ENDS, TURN_STARTS, classify_divergences  # noqa: F401      # noqa: E402  (the lists live where a torch-free engine can read them)


def _msg_text(content):
    """the text of a message's content (a string, or a list of parts)"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p if isinstance(p, str) else str(p.get("text") or "") for p in content
                         if not (isinstance(p, dict) and p.get("type") in ("image_url", "input_image", "image")))
    return "" if content is None else str(content)


def _fold_system(messages):
    """the Molmo3 template has no system role: the system text is folded into the first user message"""
    sys_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "system"]
    if not sys_msgs:
        return messages
    text = "\n\n".join(t for t in (_msg_text(m.get("content")).strip() for m in sys_msgs) if t)
    out = [m for m in messages if not (isinstance(m, dict) and m.get("role") == "system")]
    for i, m in enumerate(out):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                out[i] = dict(m, content=([{"type": "text", "text": text}] + list(c)) if text else list(c))
            else:
                out[i] = dict(m, content=(text + "\n\n" + (c or "")).strip() if text else (c or ""))
            break
    else:
        out.insert(0, {"role": "user", "content": text})
    return out


def _image_parts(messages):
    """the OpenAI / Anthropic image parts as the template's {"type": "image"} (the image itself travels through
    vision.parts.collect; the template only counts them and writes <|image|>)"""
    from .vision.parts import is_image_part
    out = []
    for m in messages:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, str):
                    parts.append({"type": "text", "text": p})
                elif is_image_part(p):
                    parts.append({"type": "image"})
                elif isinstance(p, dict) and p.get("type") == "text":
                    parts.append(p)
            m = dict(m, content=parts)
        out.append(m)
    return out


class DenseBackend(LightningBackend):
    name = "Kindi"

    def _attach_draft(self, cfg, kv, log):
        """config draft_model: speculative decoding for greedy requests. Llama-family files only (a check pass that reproduces
        plain decoding exactly; other families keep plain decoding), and only a draft with the same vocabulary."""
        path = os.path.expanduser(str(cfg.get("draft_model") or ""))
        if not path:
            return
        if self.eng.st.get("kvq") is not None:
            log("dense: draft_model ignored (speculative decoding does not run with the quantized K/V cache, KINDI_KVQ)")
            return
        if self.eng.m.arch != "llama" or self.eng._tc_decoder() is None or not _check_pass():
            log("dense: draft_model ignored (speculative decoding is for Llama-family Q4_K / Q6_K files on sm_80+ cards)")
            return
        from .gguf import GGUF
        dk = GGUF(path).kv
        if dk.get("tokenizer.ggml.tokens") != kv.get("tokenizer.ggml.tokens"):
            log("dense: draft_model ignored (its vocabulary differs)")
            return
        # the draft keeps the file's blocks only (no fp16 copy for its prompt path: the int8 chunks and the block kernels read
        # the blocks); an fp16 copy of a 1B draft is 2.5 GB, enough to push a 10 GB card into paging
        draft = DenseEngine(path, self.eng.ctx, log, quant=True, auto_kvq=False)
        self.eng.attach_draft(draft, int(cfg.get("draft_k", 4)))
        log("dense: speculative decoding with %s, %s drafted tokens a round (greedy requests; output equals plain decoding)"
            % (os.path.basename(path), cfg.get("draft_k", 4)))

    def generate(self, K, req, cancel=None):
        if self.molmo3 is None:
            return LightningBackend.generate(self, K, self.tools.request(self, req), cancel)
        req = self._molmo3_req(req)
        r = self.tools.request(self, req)
        norm = self._msg_norm.get(threading.get_ident())
        if norm is not None:
            # (Tools.request flattens list content to text; the Molmo3 template needs its {"type": "image"} parts)
            r = dict(r, messages=norm)
        return LightningBackend.generate(self, K, r, cancel)

    def _molmo3_req(self, req):
        """Molmo3: system text folded into the first user message, image parts as the template's {"type": "image"},
        and the request's images encoded (a prompt check: the layout length of each only)"""
        from .vision import parts as _vp
        msgs = _fold_system(req.get("messages") or [])
        refs = [r for _, _, r in _vp.collect(msgs)]
        if bool(req.get("_kindi_check")):
            imgs = [self.molmo3.count(r) for r in refs]         # (the layout lengths only: the tower does not run)
        else:
            imgs = [self.molmo3.encode(r) for r in refs]
            if imgs and str(self.molmo3.device).startswith("cuda") and self.eng.m.dev.type == "cuda":
                torch.cuda.empty_cache()                       # (the encode's activations: back to the card for the prompt read)
        self._images[threading.get_ident()] = imgs
        self._msg_norm[threading.get_ident()] = _image_parts(msgs)
        return dict(req, messages=msgs)

    def _encode_prompt(self, prompt):
        ids = LightningBackend._encode_prompt(self, prompt)
        if self.molmo3 is None:
            return ids
        from .vision import molmo3
        imgs = self._images.get(threading.get_ident()) or []
        if imgs and all(isinstance(i, int) for i in imgs):          # (a prompt check: each placeholder -> its layout's length)
            out, it = [], iter(imgs)
            for t in ids:
                if int(t) == molmo3.IMAGE_TOKEN:
                    out += [molmo3.IMAGE_END] * next(it)
                else:
                    out.append(t)
            return out
        if not imgs:
            self._img_new = ()
            self.eng.attach_embeds(None)
            return ids
        ids, embeds = molmo3.expand_prompt(ids, imgs)
        self._img_new = tuple(im.digest for im in imgs)
        self.eng.attach_embeds(embeds)
        if len(ids) >= self.eng.ctx:
            raise OverflowError("the prompt has %d tokens with its images; context is %d" % (len(ids), self.eng.ctx))
        return ids

    def _attach_vision(self, man, cfg, kv):
        """Molmo3 image input (vision/molmo3.py) when a molmo2 mmproj sits beside the model (KINDI_MMPROJ, the pack's
        "mmproj", or the one mmproj of the model's hidden size): the tower encodes the images, their rows replace the
        embeddings of the image tokens. Other towers (Qwen3.5) are not served by this backend."""
        self.molmo3 = None
        self.vision = None                     # (the server's "does this backend take images" check reads .vision)
        self._images = {}                       # per thread: the request's images (encoded, or a check's counts)
        self._msg_norm = {}                     # per thread: the messages with the template's {"type": "image"} parts
        self._img_key = ()                      # the digests the engine's cached rows were computed with
        self._img_new = ()                      # the digests of the prompt being encoded
        try:
            from .vision import serve as _vs
            from .gguf import GGUF
            mp = _vs.find_mmproj(self.path, man, self.eng.m.H)
            if not mp or GGUF(mp).kv.get("clip.projector_type") != "molmo2":
                return
            from .vision.molmo3 import Molmo3Vision
            dev = "cuda:0" if self.eng.m.dev.type == "cuda" else "cpu"
            self.molmo3 = Molmo3Vision(mp, device=dev, log=self.log, source="beside the model")
            self.vision = self.molmo3
        except Exception as e:  # noqa: BLE001
            self.log("vision: no Molmo3 tower (%s)" % e)
            self.molmo3 = self.vision = None

    def _read(self, ids):
        if self.molmo3 is not None and self._img_new != self._img_key:
            # different images: the engine's rows were computed with the old ones (a match on ids cannot see that)
            self.cached = []
            self.snap = []
            self.eng.reset()
            self._img_key = self._img_new
        s = getattr(self, "_samp", {})
        self.eng.spec_on = bool(self.eng.spec) and float(s.get("temperature", 1.0)) == 0.0 and float(s.get("rp", 1.0)) <= 1.0
        return super()._read(ids)

    def __init__(self, man, cfg, log=print):
        from .gguf import GGUF
        from .nanbeige_cli import tokenizer
        self.log = log
        self.path = man["model_path"]
        kv = GGUF(self.path).kv
        self.tok = tokenizer(kv)                   # byte-level BPE or SentencePiece
        if not hasattr(self.tok, "sid"):           # (SentencePiece: the names of the BPE class)
            self.tok.sid, self.tok.decode_bytes = self.tok.index, self.tok.piece
        self.tok.add_bos = False                   # the chat templates write the BOS token themselves
        self.name = man.get("model_id") or "Kindi"
        self.tok.eos = int(self.tok.eos)
        starts = [self.tok.sid[s] for s in TURN_STARTS if s in self.tok.sid]
        self.stop_ids = {self.tok.eos} | {self.tok.sid[s] for s in TURN_ENDS if s in self.tok.sid} | set(starts)
        self.im_start = starts[0] if starts else -1                  # the marker of the last assistant header (the prompt copy)
        self.render_kw = {"special": True}
        self.minicalls = None
        self.translate = None
        from .native_calls import Tools
        self.tools = Tools(self, kv)               # tool calls in the model's native format
        self.eng = DenseEngine(self.path, int(cfg["ctx"]), log)
        if getattr(self.eng.m, "arch", "") == "olmo2":   # OLMo 3 model card: temperature 0.6, top_p 0.95
            self.sampling_default = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "min_p": 0.0}
        self._attach_draft(cfg, kv, log)
        self._attach_vision(man, cfg, kv)
        self.cached = []
        self.snap = []
