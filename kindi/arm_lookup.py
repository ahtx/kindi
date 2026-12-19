"""Greedy prompt lookup on ARM. Only consumed inputs belong to the prompt cache."""
import time

from .lookup import Lookup


class ArmLookup:
    def __init__(self, engine, tokens):
        self.eng, self.tokens = engine, tokens
        # Only use full four-token SDOT tiles. Back off after slow checks.
        self.index = Lookup(tokens, nmin=4, nmax=4, cost={4: 1.5, 8: 2.5}, match_context=True)
        self.pending = []
        self.saved = None
        self.start = self.cooldown = 0
        self.step_s = 0.
        self.stats = dict(passes=0, accepted=0, drafted=0, rejected=0)

    def _restore(self):
        # K/V rows below start are immutable. Replay overwrites the tail,
        # including recurrent and convolution state, up to the consumed prefix.
        for dst, src in zip(self.eng.M + self.eng.conv, self.saved):
            dst[...] = src
        self.eng.kv_changed()
        for pos in range(self.start, len(self.tokens)):
            self.eng.feed(self.tokens[pos], pos)
        self.saved = None
        self.pending.clear()

    def close(self):
        if self.saved is not None:
            self._restore()
        return self.stats

    def step(self, tok, remaining):
        pos = len(self.tokens)
        if self.pending and self.pending[0][0] != tok:
            self._restore()
        self.index.add(tok)
        if self.pending:
            _, nxt = self.pending.pop(0)
            if not self.pending:
                self.saved = None
        else:
            k = min(remaining, self.eng.ctx - pos, 8) - 1
            draft = []
            if self.cooldown:
                self.cooldown -= 1
                if not self.cooldown:
                    self.index.acc, self.index.tries = 3., 5.
            elif k >= 3 and self.step_s:
                draft = self.index.draft(k, repeat=True)
            if len(draft) >= 3:
                nxt = self._check(tok, draft[:7 if len(draft) >= 7 else 3], pos)
            else:
                t = time.perf_counter()
                nxt = self.eng.step(tok, pos)
                dt = time.perf_counter() - t
                self.step_s = .75 * self.step_s + .25 * dt if self.step_s else dt
        self.tokens.append(tok)
        return nxt

    def _check(self, tok, draft, pos):
        t = time.perf_counter()
        self.start = pos
        try:
            self.saved = [a.copy() for a in self.eng.M + self.eng.conv]
        except MemoryError:
            self.cooldown = self.eng.ctx
            return self.eng.step(tok, pos)
        block = [tok] + draft
        try:
            pred = self.eng.verify_rows(block, pos)
        except Exception:
            self._restore()
            raise
        kept = next((i for i, x in enumerate(draft) if pred[i] != x), len(draft))
        self.index.kept(kept, len(draft))
        self.stats["passes"] += 1
        self.stats["drafted"] += len(draft)
        self.stats["accepted"] += kept
        if kept < len(draft):
            self.stats["rejected"] += 1
            self._restore()
            self.eng.feed(tok, pos)
            self.cooldown = 32
        else:
            self.pending = list(zip(draft, pred[1:]))
        dt = time.perf_counter() - t
        if dt >= self.step_s * len(block):
            self.cooldown = 64
        return pred[0]
