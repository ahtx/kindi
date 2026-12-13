"""Server backend "kindi_dense" for the common dense families (Llama 3.x, Qwen2, Qwen3) from standard GGUF files: the
Lightning backend (GGUF chat template, thinking block, tool calls, sampling, prompt reuse; kindi/lightning_gen.py)
over DenseEngine, which gives kindi.dense_ref.DenseRef the interface of the card engines. The engine runs on the card
when PyTorch sees one (matrices in fp16) and on the CPU otherwise (fp32); KINDI_DENSE_DEVICE=cpu forces the CPU."""
import os

import numpy as np
import torch

from .dense_ref import DenseRef
from .lightning_gen import LightningBackend

CHUNK = 512
TC_N = 512                  # tokens of a prompt chunk on the tensor cores
TC_MIN = 128                # shorter tails (and prompts) take the fp16 route                                                # prompt tokens per pass


def _check_pass():
    """speculative decoding's n <= 8 check pass runs here (int8 tensor cores; the dp4a prompt GEMMs of sm_61-75 do not count)"""
    from . import dense_tc
    return dense_tc.check_pass()


class DenseEngine(object):
    """the interface of lightning.Engine over DenseRef"""

    def __init__(self, path, ctx, log=print, quant=None):
        dev = os.environ.get("KINDI_DENSE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.m = DenseRef(path, device=dev, quant=quant)
        self.log = log
        self.ctx = int(ctx)
        self.cp = None
        self.pos = 0
        self.st = self.m.new_state(self.ctx)
        self.z = None
        self.last = None
        self.dec = None
        self.dec_v = None
        self.tcd = None
        self._hist = [0] * (self.ctx + 16)
        self.graph = dev.startswith("cuda") and os.environ.get("KINDI_DENSE_GRAPH", "1") != "0"
        self._snap = None
        self._plan = []                           # speculative decoding: the (input, greedy answer) pairs still to come
        self.spec = None                          # (draft DenseEngine, k) once attach_draft() ran
        self.spec_on = False                      # per request: greedy decoding without logits or penalties
        self.spec_stats = [0, 0]
        self._dpos = 0                            # the draft's K/V rows 0 .. _dpos - 1 match _hist
        log("dense engine: %s, %d layers on %s (%s)" % (self.m.arch, self.m.L, dev, str(self.m.wdt).replace("torch.", "")))

    @property
    def logits(self):
        return self.z

    def reset(self):
        self._plan = []
        self._dpos = 0
        self.st["pos"] = 0                        # (the K/V rows stay: the decoder's graph holds their addresses)
        self.pos = 0

    def _tc_decoder(self):
        """the 512-token prompt graph on int8 tensor cores, when every projection of the model is a Q4_K / Q6_K matrix"""
        if self.tcd is None:
            self.tcd = False
            from . import dense_tc
            if self.m.dev.type == "cuda" and dense_tc.enabled() and not self.m.gemma and self.m.w.has("blk.0.ffn_gate.weight"):
                from .dense_dec import Decoder
                try:
                    d = Decoder(self.m, self.st, n=TC_N, tc=True, head=False)
                    mats = [w for l in d.layers for k in ("qkv", "gu") for w in l[k]] + [l[k] for l in d.layers for k in ("o", "down")]
                    if all(hasattr(w, "ty") and dense_tc.usable(w.ty, w.cols) for w in mats):
                        self.tcd = d
                except Exception as e:                       # (no int8 kernels here: the fp16 route)
                    self.log("dense: the int8 prompt path is off (%s)" % str(e)[:80])
        return self.tcd or None

    def prefill_body(self, ids, start):
        """read ids without computing the head"""
        ids = list(ids)
        self._hist[start:start + len(ids)] = ids
        self._dpos = min(self._dpos, start)
        i = 0
        d = self._tc_decoder() if len(ids) >= TC_MIN else None
        while d is not None and len(ids) - i >= TC_MIN and start + i + TC_N <= self.st["cap"]:
            chunk = ids[i:i + TC_N]
            d.run(chunk + [0] * (TC_N - len(chunk)), start + i)
            i += len(chunk)
        for j in range(i, len(ids), CHUNK):
            self.st["pos"] = start + j
            self.m.logits(ids[j:j + CHUNK], self.st, head=False)
        self.pos = start + len(ids)
        self.st["pos"] = self.pos

    def prefill(self, ids, start):
        ids = list(ids)
        if start == 0:
            self.reset()
        if len(ids) > 1:
            self.prefill_body(ids[:-1], start)
        self._hist[start + len(ids) - 1] = ids[-1]
        self._plan = []
        self.z = self.m.logits(ids[-1:], self.st)
        self.pos = start + len(ids)
        self.last = int(self.z.argmax())
        return self.last

    def decoder(self):
        """the one-token graph decoder of this engine"""
        if self.dec is None:
            from .dense_dec import Decoder
            tcok = os.environ.get("KINDI_DENSE_TCDEC") == "1" and self._tc_decoder() is not None and _check_pass()
            self.dec = Decoder(self.m, self.st, n=1, tc=tcok)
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
            self.dec_v = Decoder(self.m, self.st, n=k + 1, tc=True)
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
        if self.graph:
            if self.dec is None:
                from .dense_dec import Decoder
                # int8 tensor cores where the file allows: a decode step and a check pass of k + 1 tokens then compute every
                # (KINDI_DENSE_TCDEC=1: the one-token decoder on int8 tensor cores too; CUDA-core kernels are faster for one token)
                tcok = os.environ.get("KINDI_DENSE_TCDEC") == "1" and self._tc_decoder() is not None and _check_pass()
                self.dec = Decoder(self.m, self.st, n=1, tc=tcok)
            self.last = self.dec.step(int(tok), self.pos)
            self.z = self.dec.logits
        else:
            self.z = self.m.logits([int(tok)], self.st)
            self.last = int(self.z.argmax())
        self.pos += 1
        self.st["pos"] = self.pos
        return self.last

    def snapshot(self, edited=False):
        self._plan = []
        self._snap = self.pos                     # (the K/V rows are indexed by position: a rewind keeps them)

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
            self.dec_v = Decoder(self.m, self.st, n=k + 1, tc=self._tc_decoder() is not None)       # (int8 tensor cores where the file allows)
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


class DenseBackend(LightningBackend):
    name = "Kindi"

    def _attach_draft(self, cfg, kv, log):
        """config draft_model: speculative decoding for greedy requests. Llama-family files only (a check pass that reproduces
        plain decoding exactly; other families keep plain decoding), and only a draft with the same vocabulary."""
        path = os.path.expanduser(str(cfg.get("draft_model") or ""))
        if not path:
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
        draft = DenseEngine(path, self.eng.ctx, log, quant=True)
        self.eng.attach_draft(draft, int(cfg.get("draft_k", 4)))
        log("dense: speculative decoding with %s, %s drafted tokens a round (greedy requests; output equals plain decoding)"
            % (os.path.basename(path), cfg.get("draft_k", 4)))

    def generate(self, K, req, cancel=None):
        return LightningBackend.generate(self, K, self.tools.request(self, req), cancel)

    def _read(self, ids):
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
        self._attach_draft(cfg, kv, log)
        self.cached = []
        self.snap = []
