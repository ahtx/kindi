"""Kindi's server on the Intel Arc engine (backend "kindi_arc"): the Lightning backend (kindi/lightning_gen.py: the
GGUF chat template, thinking, tool calls, sampling, prompt reuse) over an adapter that gives the Arc Qwen3.8 engine
(kindi/arc/qwen35.py) its interface. The weights stay in the GGUF; `kindi arc pack MODEL.gguf [DIR]` writes the pack
manifest that `kindi serve` reads.

Greedy requests (temperature 0, no repeat penalty) decode with the file's MTP head: the adapter runs one drafted
step and hands its tokens out one per step() call. A call whose token is not the one handed out, or a new prompt
before the drafted tokens are used, rolls the engine back to the tokens the server has really used (the K/V cache is
positional; the Gated DeltaNet states come from the verify pass's per-token history).

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import json
import os

import numpy as np

from ..lightning_gen import LightningBackend

KD = int(os.environ.get("KINDI_ARC_MTP", "2"))         # drafts per step for greedy requests (0: no drafting)


class _NumpyCP(object):
    """the two cupy calls LightningBackend makes on a full-vocabulary fallback"""
    flatnonzero = staticmethod(np.flatnonzero)
    asnumpy = staticmethod(np.asarray)


class ArcEngine(object):
    """the interface of lightning.Engine over qwen35.Model: pos, ctx, logits, reset, prefill, step, snapshot,
    restore, candidates, generate"""

    def __init__(self, path, ctx, log=print, model=None):
        if model is None:
            from ..gguf import GGUF
            arch = GGUF(path).kv.get("general.architecture")
            if arch == "qwen35moe":                                          # Qwen3.6-35B-A3B, Ornith-1.5 (MoE)
                from .qwen35moe import Model                                 # (the A3B MTP head: mtpq8.py's file)
            elif arch == "qwen4exp":                                         # Qwen4-35B-A3B (kindi/arc/qwen4.py)
                from .qwen4 import Model
            else:
                from .qwen35 import Model
            model = Model(path, ctx=ctx, log=log)
        self.m = model
        self.ctx = model.ctx
        self.cp = _NumpyCP
        self.pos = 0                  # tokens the server has given the engine (the model may be ahead: drafted)
        self.row = 0                  # the logits row of the last call
        self._lg = None
        self.spec = False             # greedy request: draft with the MTP head
        self.out = []                 # drafted tokens not yet handed out
        self.expect = None            # the token handed out last (the server feeds it back next)
        self.vbase = None             # (position of the last verify batch, its length): the roll-back range
        self._snap = self._edited_snap = None

    # ---------------------------------------------------------------- the model's own position
    def _sync(self):
        """drop the drafted tokens the server has not used: the model goes back to self.pos"""
        m = self.m
        self.out, self.expect = [], None
        if m.pos == self.pos:
            return
        p0, T = self.vbase if self.vbase else (None, 0)
        if p0 is None or not (p0 + 1 <= self.pos <= p0 + T):
            raise RuntimeError("arc: cannot roll back from %d to %d" % (m.pos, self.pos))
        a = self.pos - p0 - 1
        m.graph(("roll", a), lambda: m.record_roll(a)).run()
        m.pos = self.pos
        m.dr = []                     # the drafts were for the dropped position
        self.vbase = None

    @property
    def logits(self):
        if self._lg is None:
            m = self.m
            self._lg = m.dev.download(m.logits, np.float32, m.V, off=4 * m.V * self.row)
        return self._lg

    def reset(self):
        self.m.reset()
        self.pos, self.out, self.expect, self.vbase, self._lg = 0, [], None, None, None

    def prefill(self, ids, start):
        """Read ids at position start and return the greedy next token."""
        self._begin_prefill(start)
        kd = KD if (self.spec and self.m.mtp) else 0
        out = self.m.prefill(list(ids), kd=kd)
        self.pos = self.m.pos
        self.row = len(out) - 1
        self._lg = None
        self.expect = int(out[-1])
        return self.expect

    def _begin_prefill(self, start):
        if start == 0:
            self.reset()
        self._sync()
        if self.m.pos != start:
            raise RuntimeError("arc: prefill at %d, the engine is at %d" % (start, self.m.pos))

    def prefill_body(self, ids, start):
        """Advance Qwen4 before a prompt snapshot without its unused output head."""
        read_body = getattr(self.m, "prefill_body", None)
        if read_body is None:
            self.prefill(ids, start)
            return
        self._begin_prefill(start)
        read_body(list(ids))
        self.pos = self.m.pos
        self.row, self.out, self.expect, self.vbase, self._lg = 0, [], None, None, None

    def step(self, tok=None):
        tok = self.expect if tok is None else int(tok)
        m = self.m
        if self.spec and self.out and tok == self.expect:
            self.pos += 1                                  # already in the model: the next drafted token
            self.expect = self.out.pop(0)
            return self.expect
        if tok != self.expect or not self.spec or not m.dr or self.pos != m.pos:
            self._sync()
            if self.spec and m.dr and tok == m.tok:
                pass                                       # the drafted path below
            else:
                top = m.forward([tok])
                self.pos = m.pos
                self.row, self._lg = 0, None
                self.expect = int(top[-1])
                m.tok, m.dr = self.expect, []              # plain from here until the next prompt
                return self.expect
        p0 = m.pos
        new = m.spec_step(KD)                              # feeds tok and the accepted drafts
        self.vbase = (p0, KD + 1)
        self.pos = p0 + 1
        self._lg = None
        self.expect, self.out = new[0], new[1:]
        return self.expect

    def snapshot(self, edited=False):
        """a copy of the Gated DeltaNet and conv states at self.pos (the backend's copy at the last assistant
        header)"""
        self._sync()
        old = self._edited_snap if edited else self._snap
        snap = (self.m.save_states(old[0] if old else None), self.pos)
        if edited:
            self._edited_snap = snap
        else:
            self._snap = snap

    def restore(self, edited=False):
        snap, pos = self._edited_snap if edited else self._snap
        m = self.m
        m.load_states(snap)
        m.pos = self.pos = pos
        m.tok, m.dr = None, []
        self.out, self.expect, self.vbase, self._lg = [], None, None, None

    def candidates(self, w):
        z = self.logits
        idx = np.flatnonzero(z >= z.max() - w)
        if idx.size > 4096:
            return None
        return idx.astype(np.int64), z[idx].astype(np.float64)

    def generate(self, ids, n):
        out = [self.prefill(ids, 0)]
        while len(out) < n:
            out.append(self.step(out[-1]))
        return out


class ArcBackend(LightningBackend):
    name = "Kindi"

    def __init__(self, man, cfg, log=print, engine=None):
        from ..gguf import GGUF
        from ..lightning_tokenizer import LightningTokenizer
        from .. import lightning_gen as _lg
        self.log = log
        self.path = man["model_path"]
        # as Flash-Next's Qwen3.8 files: <think>, </think> and <tool_call> (type 4) are whole tokens
        self.tok = LightningTokenizer(GGUF(self.path).kv, user_defined=True)
        self.tok.tokens = self.tok.vocab
        self.name = man.get("model_id") or "Kindi"
        self.stop_ids = {self.tok.eos} | {i for i, t in enumerate(self.tok.types) if t == 3}
        # Qwen4-35B-A3B's GGUF has the thinking and tool-call tags as control tokens: part of a reply, not its end
        # (kindi/qwen4exp_gen.py PROTOCOL_TAGS; the qwen35 files have them as user-defined tokens)
        self.qwen4 = GGUF(self.path).kv.get("general.architecture") == "qwen4exp"
        if self.qwen4:
            self.stop_ids -= {self.tok.sid[t] for t in ("<think>", "</think>", "<tool_call>", "</tool_call>")
                              if t in self.tok.sid}
        self.im_start = self.tok.sid[_lg.IM_START]
        self.translate = None
        self.eng = engine or ArcEngine(self.path, int(cfg["ctx"]), log)
        self.cached = []
        self.snap = []
        if self.qwen4:
            edit = os.environ.get("KINDI_ARC_EDIT_PREFIX", "auto")
            model = self.eng.m
            dev = getattr(model, "dev", None)
            if edit == "auto" and getattr(dev, "device_id", None) == 0xe223:
                from .fitctx import has_memory_headroom
                snapshots = 2 * sum(buf.nbytes for buf in model.S + model.cs)
                edit = "1" if has_memory_headroom(dev, snapshots) else "0"
            if edit == "1":
                self._edited_prefix_chunk = model.prompt_chunk
                self._edited_prefix_tokens = max(0, int(os.environ.get("KINDI_ARC_EDIT_PREFIX_TOKENS", "0")))
        log("%s on the Intel Arc engine: ctx %d, MTP drafts %d for greedy requests" % (self.name, self.eng.ctx, KD))

    def generate(self, K, req, cancel=None):
        if not self.qwen4:
            yield from LightningBackend.generate(self, K, req, cancel)
            return
        # Qwen4: Qwen's sampling defaults for the request's thinking mode, as on the CUDA engine
        # (kindi/qwen4exp_gen.py FlashNextBackend.generate)
        from .. import lightning_gen as _lg
        from ..qwen4exp_gen import SAMPLING_THINK, SAMPLING_PLAIN
        kw = req.get("chat_template_kwargs") or {}
        thinking = kw.get("enable_thinking", req.get("enable_thinking", True)) is not False
        saved = dict(_lg.MODEL_SAMPLING)
        _lg.MODEL_SAMPLING.update(SAMPLING_THINK if thinking else SAMPLING_PLAIN)
        try:
            yield from LightningBackend.generate(self, K, req, cancel)
        finally:
            _lg.MODEL_SAMPLING.clear()
            _lg.MODEL_SAMPLING.update(saved)

    def _read(self, ids):
        s = getattr(self, "_samp", None) or {}
        self.eng.spec = KD > 0 and float(s.get("temperature", 1.0)) <= 0 and float(s.get("rp", 1.0)) <= 1.0
        return LightningBackend._read(self, ids)


def pack(argv):
    """kindi arc pack MODEL.gguf [DIR]: the manifest of a pack that runs the GGUF in place on the Arc engine"""
    from .a770 import build as a770_build
    if a770_build.requested():
        return a770_build.pack(argv)
    from ..gguf import GGUF
    if not argv or argv[0].startswith("-"):
        print("usage: kindi arc pack MODEL.gguf [PACK_DIR]  (default PACK_DIR: MODEL.gguf.arc)")
        return 2
    path = os.path.abspath(argv[0])
    out = os.path.abspath(argv[1]) if len(argv) > 1 else path + ".arc"
    kv = GGUF(path).kv
    arch = kv.get("general.architecture")
    backend, model_id = "kindi_arc", None
    if arch == "qwen35":
        main_layers = int(kv.get("qwen35.block_count") or 0) - int(kv.get("qwen35.nextn_predict_layers") or 0)
        if kv.get("qwen35.embedding_length") == 5120 and main_layers == 64:
            model_id = "qwen3.8-27b"
    elif arch == "qwen35moe" and kv.get("qwen35moe.embedding_length") == 2048:
        # Qwen3.6-35B-A3B, or Ornith-1.5 (its MTP block in the file); the gate rows by model id (kindi/arc/arcverify.py)
        name = (str(kv.get("general.name", "")) + os.path.basename(path)).lower()
        model_id = "ornith-1.5-35b-a3b" if "ornith" in name else "qwen36-35b-a3b"
    elif arch == "inkling2_loop":
        backend, model_id = "kindi_arc_inkling", "inkling-2-mini"
    elif arch == "qwen4exp" and kv.get("qwen4exp.embedding_length") == 2048 and kv.get("qwen4exp.expert_count") == 256:
        model_id = "qwen4-35b-a3b"                    # Qwen4-35B-A3B (kindi/arc/qwen4.py; the first file of the 3)
    if model_id is None:
        raise SystemExit("kindi arc pack: the Arc engine runs Qwen3.8-27B (qwen35, 64 layers), Qwen3.6-35B-A3B / "
                         "Ornith-1.5 (qwen35moe), Qwen4-35B-A3B (qwen4exp) and Inkling 2 Mini (inkling2_loop) GGUF "
                         "files")
    os.makedirs(out, exist_ok=True)
    from .. import __version__
    man = {"kindi_version": __version__, "backend": backend, "model": kv.get("general.name"),
           "model_id": model_id, "source_file": os.path.basename(path), "model_path": path,
           "context_length": kv.get("%s.context_length" % arch)}
    with open(os.path.join(out, "kindi_pack.json"), "w") as f:
        json.dump(man, f, indent=2)
    print("pack %s: %s on the Arc engine (the weights stay in %s); kindi serve --pack %s" % (
        out, man["model"], path, out))
    return 0
