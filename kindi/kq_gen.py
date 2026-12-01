"""Generation for the byte-level BPE models on the Nanbeige kernels in Kindi's server (backend "kindi_kq": MiniCPM5,
LFM3): the Lightning backend (kindi/lightning_gen.py: the GGUF chat template, the thinking block as reasoning, tool
calls in the XML form, sampling, prompt reuse) over an adapter that gives the Nanbeige / LFM3 engines its interface.

Prompt reuse: the K/V cache is indexed by position, so a prompt that shares a prefix with the engine's sequence
reads from the end of that prefix. LFM3 also keeps convolution states; they cannot go back, so the adapter keeps a
copy of them at the last assistant header (snapshot / restore), as the Lightning engine does with its Mamba states.

MiniCPM5 writes tool calls as <function name="NAME"><param name="KEY">VALUE</param></function> (VALUE may be in a
CDATA block); MiniCalls rewrites that, token by token, into the <tool_call><function=NAME><parameter=KEY> form the
Lightning parser reads."""
import os
import re

import numpy as np

from .lightning_gen import LightningBackend


class KQEngine(object):
    """the interface of lightning.Engine over nanbeige.Engine / lfm3.LfmEngine"""

    def __init__(self, man, ctx, log):
        if man.get("arch") == "lfm3":
            from .lfm3 import LfmEngine
            self.e = LfmEngine(man["model_path"], ctx=ctx, log=log)
        else:
            from .nanbeige import Engine
            self.e = Engine(man["model_path"], ctx=ctx, log=log)
        self.cp = self.e.cp
        self.ctx = self.e.ctx
        self.pos = 0
        self.last = None
        self._snap = None

    @property
    def logits(self):
        return self.e.cards[-1].logits

    def reset(self):
        if hasattr(self.e, "reset"):
            self.e.reset()
        self.pos = 0

    def prefill(self, ids, start):
        if start == 0:
            self.reset()
        self.last = self.e.prefill_batch(list(ids), pos0=start)
        self.pos = start + len(ids)
        return self.last

    def step(self, tok=None):
        tok = self.last if tok is None else tok
        self.last = self.e.step(int(tok), self.pos)
        self.pos += 1
        return self.last

    def snapshot(self):
        c = self.e.cards[0]
        st = getattr(c, "conv_state", None)
        with self.cp.cuda.Device(c.dev):
            self._snap = (self.pos, {k: v.copy() for k, v in st.items()} if st else None)

    def restore(self):
        pos, st = self._snap
        c = self.e.cards[0]
        if st:
            with self.cp.cuda.Device(c.dev):
                for k, v in st.items():
                    c.conv_state[k][...] = v
                self.cp.cuda.Device().synchronize()
        self.pos = pos

    def candidates(self, w):
        cp = self.cp
        c = self.e.cards[-1]
        with cp.cuda.Device(c.dev):
            z = c.logits
            idx = cp.flatnonzero(z >= z.max() - w)
            if int(idx.size) > 4096:
                return None
            return cp.asnumpy(idx).astype(np.int64), cp.asnumpy(z[idx]).astype(np.float64)

    def generate(self, ids, n):
        self.reset()
        out = self.e.generate(list(ids), n)
        self.pos = len(ids) + n - 1
        self.last = out[-1]
        return out


class MiniCalls(object):
    """MiniCPM5's call syntax -> the Qwen XML form, piece by piece (its <function, <param, </param> and </function>
    are single control tokens)"""
    NAME = re.compile(r'name\s*=\s*"([^"]*)"')

    def __init__(self, tok):
        self.ids = {s: tok.sid[s] for s in ("<function", "<param", "</param>", "</function>") if s in tok.sid}
        self.mode, self.buf = None, ""

    def reset(self):
        self.mode, self.buf = None, ""

    def __call__(self, token, piece):
        if token == self.ids.get("<function"):
            self.mode, self.buf = "f", ""
            return ""
        if token == self.ids.get("<param"):
            self.mode, self.buf = "p", ""
            return ""
        if token == self.ids.get("</param>"):
            return "\n</parameter>\n"
        if token == self.ids.get("</function>"):
            return "</function>\n</tool_call>"
        if self.mode:
            self.buf += piece
            j = self.buf.find(">")
            if j < 0:
                return ""
            m = self.NAME.search(self.buf[:j])
            name = m.group(1) if m else self.buf[:j].strip()
            rest = self.buf[j + 1:]
            head = "<tool_call>\n<function=%s>\n" % name if self.mode == "f" else "<parameter=%s>\n" % name
            self.mode, self.buf = None, ""
            return head + rest
        return piece.replace("<![CDATA[", "").replace("]]>", "")


class KQBackend(LightningBackend):
    name = "Kindi"

    def __init__(self, man, cfg, log=print):
        from .gguf import GGUF
        from .bpe_tok import BPETokenizer
        self.log = log
        self.path = man["model_path"]
        kv = GGUF(self.path).kv
        self.tok = BPETokenizer(kv)
        self.tok.tokens = self.tok.vocab
        self.name = man.get("model_id") or "Kindi"
        # a turn ends at the end-of-text tokens and at <|im_start|> (a new turn); the other control tokens are the
        # models' own tags (MiniCPM5's <function, <param, ...)
        stops = {self.tok.eos} | {self.tok.sid[s] for s in ("<|im_end|>", "<|im_start|>", "<|endoftext|>", "</s>")
                                  if s in self.tok.sid}
        self.stop_ids = stops
        self.im_start = self.tok.sid["<|im_start|>"]
        self.render_kw = {"special": True}
        self.minicalls = MiniCalls(self.tok) if man.get("arch") == "llama" else None
        self.translate = self.minicalls
        self.eng = KQEngine(man, int(cfg["ctx"]), log)
        self.cached = []
        self.snap = []
        if os.environ.get("KINDI_KQ_SELFCHECK", "1") != "0":
            self.selfcheck()

    def selfcheck(self):
        from .lightning_chat import render
        eng = self.eng
        ids = self.tok.encode(render(self.path, [{"role": "user", "content": "Count from one to ten in words."}],
                                     enable_thinking=False, special=True))
        a = eng.generate(ids, 10)
        b = eng.generate(ids, 10)
        eng.prefill(ids[:1], 0)
        for t in ids[1:-1]:
            eng.step(t)
        c = [eng.step(ids[-1])]
        while len(c) < 10:
            c.append(eng.step())
        self.cached = []
        if not (a == b and len(set(a)) > 3):
            raise RuntimeError("%s self-check failed: %s / %s" % (self.name, a, b))
        self.log("%s self-check: %s (token by token: %s)" % (
            self.name, repr(self.tok.decode(a))[:60], "the same" if c == a else "differs after a near tie"))

    def generate(self, K, req, cancel=None):
        if self.minicalls is not None:
            self.minicalls.reset()
        return LightningBackend.generate(self, K, req, cancel)
