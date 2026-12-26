"""Multimodal rope for the token-by-token engines (kindi/engine.py on the card, kindi/cpu.py on the CPU).

Those engines rotate the token in cache slot s by the row cos_t[s] / sin_t[s] of a table built for one-axis rope
(angle s * inv_freq[i]). An image prompt needs other angles: an image row rotates frequency i by its t, h or w
position (kindi/vision/mrope.py, rope.dimension_sections), and every token after an image rotates by s - delta.
RopeSlots rewrites the table rows of the slots a prompt with images uses, and puts the original rows back before
a prompt without images reads (or decodes) there: a text-only prompt then sees exactly the table it always had.

Rows of tokens whose three positions are equal (all text) are copied from the original table at that position, so
text after an image rotates by the very float32 values a text-only prompt would use at that position."""
import numpy as np

from kindi.vision import mrope


class RopeSlots(object):
    def __init__(self, cos_t, sin_t, inv_freq, sections, assign="interleaved", put=None):
        """cos_t, sin_t: the engine's [ctx, rope_dim/2] float32 tables (NumPy, or device arrays with put(dst_rows,
        start, host_rows) writing host rows into them); inv_freq: float64 [rope_dim/2]"""
        self.cos_t, self.sin_t = cos_t, sin_t
        self.inv = np.asarray(inv_freq, np.float64)
        self.rh = len(self.inv)
        self.axis = mrope.axis_of_freq(sections, self.rh, assign).numpy()
        self.put = put
        self.orig = None                  # host copies of the original tables (taken the first time a row changes)
        self.dirty = None                 # [lo, hi) slots that differ from the original table

    def _host(self, t):
        return np.asarray(t) if isinstance(t, np.ndarray) else t.get()

    def _write(self, start, cs, sn):
        if self.put is None:
            self.cos_t[start:start + len(cs)] = cs
            self.sin_t[start:start + len(sn)] = sn
        else:
            self.put(self.cos_t, start, cs)
            self.put(self.sin_t, start, sn)

    def ctx(self):
        return int(self.cos_t.shape[0])

    def restore(self):
        """the original rows back in every slot that was changed"""
        if self.dirty is None:
            return
        lo, hi = self.dirty
        self._write(lo, self.orig[0][lo:hi], self.orig[1][lo:hi])
        self.dirty = None

    def apply(self, slot0, pos3, delta):
        """slots slot0 .. slot0 + n - 1 rotate by pos3 (int64 [3, n]: t, h, w); every later slot s by s - delta"""
        pos3 = np.asarray(pos3, np.int64)
        n, C = pos3.shape[1], self.ctx()
        if self.orig is None:
            self.orig = (self._host(self.cos_t).copy(), self._host(self.sin_t).copy())
        self.restore()
        if slot0 + n > C:
            raise OverflowError("position %d is past the context (%d)" % (slot0 + n - 1, C))
        oc, os_ = self.orig
        if int(pos3.max(initial=0)) >= C or int(pos3.min(initial=0)) < 0:
            raise OverflowError("rope position outside the table")
        text = (pos3[0] == pos3[1]) & (pos3[1] == pos3[2])
        cs = oc[pos3[0]].copy()
        sn = os_[pos3[0]].copy()
        img = np.nonzero(~text)[0]
        if len(img):
            ang = pos3[self.axis][:, img].T.astype(np.float64) * self.inv[None, :]     # [k, rh]
            cs[img] = np.cos(ang).astype(np.float32)
            sn[img] = np.sin(ang).astype(np.float32)
        tail = np.arange(slot0 + n, C) - int(delta)
        tail = np.clip(tail, 0, C - 1)
        cs = np.concatenate([cs, oc[tail]])
        sn = np.concatenate([sn, os_[tail]])
        self._write(slot0, cs, sn)
        self.dirty = (slot0, C)
