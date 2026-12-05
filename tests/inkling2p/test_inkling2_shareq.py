"""Per-visit sharing of an attention activation's int8 quantisation (kindi/inkling2_shareq.py, Engine._quant_x8, INK2_DECODE_SHAREQ).

Public behaviour: inside a visit (memo present) quantising the SAME fp16 array twice returns the first result and launches nothing; a different array
(even with equal values), another row/col/perm/x2 setting, or no memo launches a new quantisation; the memoised bytes are identical to a fresh
quantisation.  Default ON, =0 switches off.  The GPU part needs INK2_GPU_TESTS=1 (tiny).  A mutation self-check proves the test can fail:
a memo whose key ignores the array identity is rejected.
"""
import os
import types
import unittest

import numpy as np

from kindi.inkling2p import shareq as S

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


def exercise(memo_cls):
    """run the sharing scenario with the given memo class; raises AssertionError on any violated expectation"""
    import cupy as cp
    from kindi.inkling2p import engine as E
    eng = types.SimpleNamespace(xp=cp, _kqx=None, _qmemo=None)
    base = E.Engine._quant_x8
    launches = []
    real = cp.RawModule(code=E._NVFP4_SRC).get_function("quant_x8")

    class Counting:
        def __call__(self, *a, **k):
            launches.append(1)
            return real(*a, **k)
    eng._kqx = Counting()
    rng = np.random.RandomState(3)
    x = cp.asarray((rng.randn(2304) * 3).astype(np.float16))
    y = x.copy()                                      # equal values, another array
    fresh = [cp.asnumpy(a) for a in base(eng, x, 1, 2304, 0, False)]
    n0 = len(launches)
    eng._qmemo = memo_cls()
    a1 = base(eng, x, 1, 2304, 0, False)
    a2 = base(eng, x, 1, 2304, 0, False)
    assert len(launches) == n0 + 1, "second quantisation of the same array must not launch"
    assert a1 is a2 or all(p is q for p, q in zip(a1, a2))
    for p, q in zip(a1, fresh):
        assert np.array_equal(cp.asnumpy(p), q), "memoised bytes differ from a fresh quantisation"
    base(eng, y, 1, 2304, 0, False)
    assert len(launches) == n0 + 2, "another array must be quantised again"
    base(eng, x, 1, 2304, 1, False)
    assert len(launches) == n0 + 3, "another perm must be quantised again"
    b = base(eng, x, 1, 2304, 0, True)
    assert len(launches) == n0 + 4 and len(b) == 3, "x2 variant must be quantised again"
    eng._qmemo = None
    base(eng, x, 1, 2304, 0, False)
    base(eng, x, 1, 2304, 0, False)
    assert len(launches) == n0 + 6, "without a memo every call launches"


class Defaults(unittest.TestCase):
    def test_default_on_and_off_switch(self):
        self.assertTrue(S.default_enabled({}))
        self.assertTrue(S.default_enabled({"INK2_DECODE_SHAREQ": "1"}))
        self.assertFalse(S.default_enabled({"INK2_DECODE_SHAREQ": "0"}))

    def test_memo_keys(self):
        m = S.QuantMemo()
        a, b = object(), object()
        m.put(a, 1, 2304, 0, False, "ra")
        self.assertEqual(m.get(a, 1, 2304, 0, False), "ra")
        self.assertIsNone(m.get(b, 1, 2304, 0, False))
        self.assertIsNone(m.get(a, 1, 2304, 1, False))
        self.assertIsNone(m.get(a, 1, 2304, 0, True))
        self.assertIsNone(m.get(a, 2, 2304, 0, False))


@unittest.skipUnless(GPU, "set INK2_GPU_TESTS=1 (P4)")
class OnDevice(unittest.TestCase):
    def test_engine_quantisation_is_shared_inside_a_visit(self):
        exercise(S.QuantMemo)

    def test_mutated_memo_is_rejected(self):
        class Broken(S.QuantMemo):
            @staticmethod
            def key(x16, rows, cols, perm, x2):          # forgets which array it is
                return (int(rows), int(cols), int(perm), bool(x2))
        with self.assertRaises(AssertionError):
            exercise(Broken)


if __name__ == "__main__":
    unittest.main()
