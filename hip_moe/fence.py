"""Host-side launch fence: prove a kernel's byte ranges fit its buffers BEFORE it is launched.

An illegal access on this Windows/ROCm setup takes the whole device down (hipError 719 -> no GPU until a
reboot), so the cheap check must happen in Python, not in the kernel. Every wrapper calls `need()` with
the exact extent the kernel will touch; a mismatch raises instead of launching.

Row bytes mirror hip_moe.moe_mv.cu's `moe_rb`:
  Q8_0 34/32, MXFP4 17/32, Q4_K/Q5_K/Q6_K 144/176/210 per 256 values, F32 4/value.
"""
from __future__ import annotations

import numpy as np

BLOCK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84),
         11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
         16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50),
         20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 39: (32, 17)}


def row_bytes(ty, cols):
    per, size = BLOCK[int(ty)]
    if cols % per:
        raise ValueError("fence: %d values is not a whole number of %d-value blocks (type %d)" % (cols, per, ty))
    return (cols // per) * size


def nbytes(t):
    n = getattr(t, "nbytes", None)
    if n is None:
        n = int(t.size) * int(t.dtype.itemsize)
    return int(n)


def need(t, begin, length, label):
    """the kernel will touch [begin, begin + length) of t: raise unless t holds it."""
    n = nbytes(t)
    if begin < 0 or length < 0 or begin + length > n:
        raise ValueError("fence: %s touches [%d, %d) of a %d-byte buffer" % (label, begin, begin + length, n))
    return n


def matrix(w, ty, rows, cols, label):
    """the whole matrix the kernel indexes: rows x row_bytes(ty, cols)."""
    rb = row_bytes(ty, cols)
    n = nbytes(w)
    if rb * rows > n:
        raise ValueError("fence: %s needs %d bytes (%d x %d), buffer has %d" % (label, rb * rows, rows, rb, n))
    if n % rb:
        raise ValueError("fence: %s buffer (%d B) is not a whole number of %d-byte rows" % (label, n, rb))
    return rb
