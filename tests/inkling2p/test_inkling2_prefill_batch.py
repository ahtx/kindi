"""Prefill windows with the per-row small ops fused across the rows (INK2_PREFILL_BATCH).

GPU-gated (INK2_GPU_TESTS=1, P4, GSQ pack). A 64-row window run with prefill_batch=True must leave the
engine in the bitwise state of the same window with prefill_batch=False (per-row small kernels): the
logits and the next replays (KV rings, the four conv histories, position). And it must launch far
fewer kernels: every cupy RawKernel launch is counted through a wrapped cupy.RawModule installed before
the engine is built.
"""
import os
os.environ["INK2_DP4A"] = "0"
import unittest

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack-gsq")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


_PIN = {}


def setUpModule():
    """This oracle compares batched prefill math with the per-row / verify path, which is only (bit-)equal with the fp16 kernels:
    pin the default-on int8-dp4a window attention and fp32-sgemm dense projections off here. Those paths have their own tests
    (tests/test_inkling2_prefill_attn_split.py, test_inkling2_dense_gemm.py) and the quality gates in ROADMAP-perf.md #2 / #11."""
    import kindi.inkling2p.engine as E
    for k in ("PREFILL_ATTN_DP4A", "PREFILL_DENSE_GEMM"):
        _PIN[k] = getattr(E, k)
        setattr(E, k, False)


def tearDownModule():
    import kindi.inkling2p.engine as E
    for k, v in _PIN.items():
        setattr(E, k, v)


class _Counter:
    n = 0


def _install_counter():
    import cupy
    real = cupy.RawModule

    class _K:
        def __init__(self, k):
            self._k = k

        def __call__(self, *a, **kw):
            _Counter.n += 1
            return self._k(*a, **kw)

        def __getattr__(self, name):
            return getattr(self._k, name)

    class CountingModule:
        def __init__(self, *a, **kw):
            self._m = real(*a, **kw)

        def get_function(self, name):
            return _K(self._m.get_function(name))

        def __getattr__(self, name):
            return getattr(self._m, name)

    cupy.RawModule = CountingModule
    return real


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class PrefillBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._real = _install_counter()
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 512}, log=lambda *a, **kw: None)
        cls.eng = cls.K.nanbeige.eng
        cls.ids = [int(t) for t in cls.K.nanbeige.tok.encode(
            "Explain why the sky is blue, in detail, with examples. " * 20)]

    @classmethod
    def tearDownClass(cls):
        import gc
        import cupy
        cupy.RawModule = cls._real
        cls.K = cls.eng = None
        gc.collect()
        try:
            cupy.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    def _run(self, batch, win, n0=12):
        import cupy as cp
        eng = self.eng
        eng.prefill_batch = batch
        eng.reset()
        for t in self.ids[:n0]:
            eng.replay(t)
        cp.cuda.Stream.null.synchronize()
        _Counter.n = 0
        eng.prefill_rows(win)
        cp.cuda.Stream.null.synchronize()
        launches = _Counter.n
        got = cp.asnumpy(eng.logits_buf).copy()
        after = [cp.asnumpy(eng.replay(t)).copy() for t in self.ids[n0 + len(win):n0 + len(win) + 3]]
        return launches, got, after

    def _same(self, B, attn):
        self.eng.prefill_attn = attn
        self.eng.prefill_gemm = False
        win = self.ids[12:12 + B]
        la, ga, aa = self._run(False, win)
        lb, gb, ab = self._run(True, win)
        self.assertEqual(ga.tobytes(), gb.tobytes(), "B=%d attn=%s logits" % (B, attn))
        for i in range(3):
            self.assertEqual(aa[i].tobytes(), ab[i].tobytes(), "B=%d attn=%s replay %d" % (B, attn, i))
        return la, lb

    def test_equal_attn_window(self):
        la, lb = self._same(64, True)
        print("RawKernel launches per 64-row window: per-row %d, batched %d" % (la, lb))
        self.assertLess(lb * 4, la)

    def test_equal_attn_perrow_kernels(self):
        self._same(33, False)

    def test_equal_small_window(self):
        self._same(2, True)
        self._same(9, True)


if __name__ == "__main__":
    unittest.main()
