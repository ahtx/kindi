"""Kindi's server on the Intel Arc engine for Inkling 2 Mini (backend "kindi_arc_inkling"): the Inkling backend of
the CUDA / CPU engine (kindi/inkling2_gen.py: the chat template, thinking, tool calls, sampling, prompt reuse) over an
adapter that gives the Arc engine (kindi/arc/inkling.py) the interface of kindi/inkling2.Engine:

  gguf, ctx, pos, maxb, reset(), prefill(ids, pos), step(tok), forward_logits(ids, pos), snapshot(), restore(snap),
  can_park() (False: one conversation on the card).

snapshot() keeps what positions alone do not give back: the short-convolution states of every layer visit and the
sliding-window K / V rings, copied on the card into one spare set (a new snapshot replaces it). The full-attention
K / V caches are positional. No draft head on the Arc yet: requests decode token by token.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import os

import numpy as np

CAP = 30.0                                     # the head's logit softcap (the engine's argmax applies it too)


class ArcInklingEngine(object):
    def __init__(self, path, ctx, log=print, model=None):
        from ..gguf import GGUF
        from . import inkling as I
        self.I = I
        self.m = model or I.Model(path, ctx=ctx, log=log)
        self.gguf = GGUF(path)
        self.ctx = self.m.ctx
        self.maxb = self.m.TB                  # the spare slots of a sliding-window ring (SWA + TB slots)
        self._snap = {}
        self.edit_prefix = False
        edit_default = "1" if getattr(self.m, "b70_tuned", False) else "0"
        if os.environ.get("KINDI_ARC_IK_EDIT_PREFIX", edit_default) == "1":
            from .fitctx import has_memory_headroom
            # Leave room for both the end and earlier prompt states.
            self.edit_prefix = has_memory_headroom(self.m.dev, 2 * sum(b.nbytes for b in self._parts()))
        self.checkpoint_batch = self.maxb
        capture_default = "1" if getattr(self.m, "fast_prompt_checkpoint", False) else "0"
        if self.edit_prefix and os.environ.get("KINDI_ARC_IK_CAPTURE_MID_CHUNK", capture_default) == "1":
            self.checkpoint_batch = min(self.maxb, 1536)

    @property
    def pos(self):
        return self.m.pos

    @pos.setter
    def pos(self, p):
        self.m.pos = int(p)

    def can_park(self):
        return False

    def reset(self):
        self.m.reset()

    def prefill(self, ids, pos=None, return_gap=False, progress=None):
        """read ids (at pos); progress(n): tokens read so far, after each prompt chunk (the server's /health)"""
        if pos is not None:
            self.m.pos = int(pos)
        if self.m.pos + len(ids) > self.ctx:
            raise AssertionError("prompt exceeds ctx %d" % self.ctx)
        ids, top, gap = list(ids), None, None
        step = self.m.TB if progress else max(1, len(ids))      # whole chunks: the same reads as one call
        for i in range(0, len(ids), step):
            top, gap = self.m.prefill(ids[i:i + step])
            if progress:
                progress(min(i + step, len(ids)))
        return (int(top[-1]), float(gap[-1])) if return_gap else int(top[-1])

    def prefill_body(self, ids, pos, progress=None, checkpoint=None):
        """Read prompt rows whose logits the chat backend will never consume."""
        if pos + len(ids) > self.ctx:
            raise AssertionError("prompt exceeds ctx %d" % self.ctx)
        self.pos = pos
        for start in range(0, len(ids), self.m.TB):
            end = min(start + self.m.TB, len(ids))
            if checkpoint is not None and start < checkpoint < end:
                assert checkpoint - start >= 3
                rings = self._rings()
                saved = self._snapshot_buffers("early", self._parts(rings))
                self.m.forward(ids[start:end], head=False, capture=(checkpoint - start, tuple(saved[len(rings):])))
                # A ring has a full prompt batch of extra slots, so this chunk's later rows
                # cannot evict any keys still needed at the checkpoint.
                self._copy_state(saved, rings)
            else:
                self.m.forward(ids[start:end], head=False)
            if progress:
                progress(end)

    def prefill_with_checkpoint(self, ids, pos, prefix, progress=None):
        if prefix % self.m.TB >= 3:
            self.prefill_body(ids, pos, progress, checkpoint=prefix)
            return ("early", pos + prefix)
        self.prefill_body(ids[:prefix], pos, progress)
        checkpoint = self.snapshot("early")
        finish = (lambda n: progress(prefix + n)) if progress else None
        self.prefill_body(ids[prefix:], pos + prefix, finish)
        return checkpoint

    def step(self, tok, return_gap=False):
        if self.m.pos >= self.ctx:
            raise AssertionError("context full (%d)" % self.ctx)
        top, gap = self.m.forward([int(tok)])
        return (int(top[0]), float(gap[0])) if return_gap else int(top[0])

    def forward_logits(self, ids, pos=None):
        """[T, vocab] float32 softcapped logits of ids (read at pos, or the current position)"""
        if pos is not None:
            self.m.pos = int(pos)
        rows = []
        for i in range(0, len(ids), self.I.TMAX):
            _, _, lg = self.m.forward(list(ids[i:i + self.I.TMAX]), logits=True)
            rows.append(lg)
        lg = np.concatenate(rows)
        return (CAP * np.tanh(lg / CAP)).astype(np.float32)

    # ---------------------------------------------------------------- the state at the end of a prompt
    def _rings(self):
        # The full-attention caches retain the original rows at their positions.
        return [b for cap, kb, vb in self.m.kv if cap != self.m.ctx for b in (kb, vb)]

    def _parts(self, rings=None):
        return (self._rings() if rings is None else rings) + [b for h in self.m.hist for b in h]

    def _snapshot_buffers(self, slot, parts):
        if slot not in self._snap:
            self._snap[slot] = [self.m.dev.alloc(b.nbytes) for b in parts]
        return self._snap[slot]

    def _copy_state(self, dest, source):
        d = self.m.dev
        for dst, src in zip(dest, source):
            d.copy(dst, src, src.nbytes)
        d.sync()

    def snapshot(self, slot="arc"):
        parts = self._parts()
        self._copy_state(self._snapshot_buffers(slot, parts), parts)
        return (slot, self.m.pos)

    def restore(self, snap):
        slot, pos = snap
        if slot not in self._snap:
            raise RuntimeError("Inkling (Arc): no state copy to restore")
        self._copy_state(self._parts(), self._snap[slot])
        self.m.pos = int(pos)


def backend(man, cfg, log=print):
    """the server backend for an Arc Inkling pack"""
    from ..inkling2_gen import InklingBackend
    eng = ArcInklingEngine(man["model_path"], int(cfg["ctx"]), log)
    log("Inkling 2 Mini on the Intel Arc engine: ctx %d" % eng.ctx)
    return InklingBackend(man, cfg, log=log, engine=eng)
