"""Regression tests for the prompt-reuse cache in kindi/fasttok.py (NativeTok._reuse).

No C library, tokenizer tables or model are needed: a fake native encoder maps each input byte to one token id and
places a checkpoint every `checkpoint` bytes, so the cache logic is exercised on Python 3.6 and on newer versions.

Run with `python tests/test_fasttok.py` (standard library only), or with pytest.
"""
import ctypes
import os
import sys
import threading
import unittest
from array import array

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kindi import fasttok  # noqa: E402


class _FakeLib(object):
    def ft_common_prefix(self, a, la, b, lb):
        n = min(la, lb)
        ba = ctypes.string_at(a, n)
        bb = ctypes.string_at(b, n)
        i = 0
        while i < n and ba[i] == bb[i]:
            i += 1
        return i


class _FakeNativeTok(fasttok.NativeTok):
    """NativeTok whose encoder emits id == byte value and checkpoints every `checkpoint` bytes."""

    def __init__(self, checkpoint=1000, extra_need=0):
        fasttok.NativeTok.__init__(self, None, "fake", 0)
        self._lib = _FakeLib()
        self._hlock = threading.Lock()
        self._hist = []
        self.reuse = True
        self.checkpoint = checkpoint
        self.extra_need = extra_need

    def _call(self, data, start, bos, special, nthreads, want_ck, no_prefix=False):
        seg = data[start:]
        ids = array("i", list(bytearray(seg)))
        ck = None
        if want_ck:
            ck = array("Q")
            off = self.checkpoint
            while off < len(seg):
                ck.extend((off, off + self.extra_need, off))
                off += self.checkpoint
        return ids, ck


def _bytes(n, seed=0):
    return bytes(bytearray((i * 37 + seed * 11 + 13) % 251 for i in range(n)))


class FasttokReuseTest(unittest.TestCase):
    def test_reuse_returns_full_ids(self):
        tok = _FakeNativeTok(checkpoint=1000)
        base = _bytes(5000)
        self.assertEqual(tok.encode_bytes(base), list(bytearray(base)))

        extended = base + _bytes(1200, seed=1)
        self.assertEqual(tok.encode_bytes(extended), list(bytearray(extended)))
        self.assertGreater(tok.stats["reused_bytes"], 0)

    def test_reuse_keeps_prefix_max_needs(self):
        # The shared prefix's last checkpoint carries a larger token "need" than the first checkpoints of the
        # re-encoded tail. New needs must be prefix maxima starting from that base (the Python 3.8-only `initial=`
        # argument), and stay non-decreasing so later bisect calls pick the right checkpoint.
        tok = _FakeNativeTok(checkpoint=1000, extra_need=1500)
        base = _bytes(6000)
        self.assertEqual(tok.encode_bytes(base), list(bytearray(base)))
        tok.extra_need = 0

        extended = base + _bytes(2000, seed=2)
        self.assertEqual(tok.encode_bytes(extended), list(bytearray(extended)))
        needs = tok._hist[0][4]
        self.assertEqual(needs, [2500, 3500, 4500, 5500, 5500, 6000, 7000])
        self.assertEqual(needs, sorted(needs))

    def test_chained_reuse(self):
        tok = _FakeNativeTok(checkpoint=1000)
        texts = [_bytes(5000)]
        texts.append(texts[0] + _bytes(1500, seed=1))
        texts.append(texts[1] + _bytes(1500, seed=2))
        texts.append(texts[2] + _bytes(1500, seed=3))
        for text in texts:
            self.assertEqual(tok.encode_bytes(text), list(bytearray(text)))
        self.assertGreater(tok.stats["reused_bytes"], 0)
        needs = tok._hist[0][4]
        self.assertEqual(needs, sorted(needs))

    def test_short_prompt_is_not_cached(self):
        tok = _FakeNativeTok(checkpoint=1000)
        short = _bytes(fasttok.REUSE_MIN - 1)
        self.assertEqual(tok.encode_bytes(short), list(bytearray(short)))
        self.assertEqual(tok._hist, [])

    def test_reuse_disabled(self):
        tok = _FakeNativeTok(checkpoint=1000)
        tok.reuse = False
        base = _bytes(5000)
        self.assertEqual(tok.encode_bytes(base), list(bytearray(base)))
        self.assertEqual(tok.encode_bytes(base), list(bytearray(base)))
        self.assertEqual(tok.stats["reused_bytes"], 0)
        self.assertEqual(tok._hist, [])


if __name__ == "__main__":
    unittest.main()
