"""prefill_rows(toks) over B prompt tokens == B sequential replay() calls, bitwise.

GPU-gated like test_inkling2_verify_dense_batch (INK2_GPU_TESTS=1, P4, pack at
~/.kindi/pack, ctx 256). After prefill_rows the engine's logits_buf and the NEXT
replay()'s logits (the whole recurrent state: KV rows, four conv histories, position)
must equal those of B single-token replays from the same start state.
"""
import os
os.environ["INK2_DP4A"] = "0"   # bitwise oracle vs replay(): prefill windows are fp32, so the decode side is pinned to fp32 too
import unittest

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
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


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class PrefillRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 256}, log=lambda *a, **kw: None)
        # Bitwise window-vs-replay oracle: pin the order-preserving GEMV expert path; the tiled
        # GEMM (default) reorders fp32 sums and is covered by tolerance tests in test_inkling2_prefill_stream.
        cls.K.nanbeige.eng.prefill_gemm = False
        cls.K.nanbeige.eng.prefill_attn = False      # per-row kernels are the bitwise replay oracle
        cls.ids = [int(t) for t in cls.K.nanbeige.tok.encode(
            "Explain why the sky is blue, in detail, with examples. " * 14)]

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.K = None
        gc.collect()
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    def _check(self, B, n0=12):
        import cupy as cp
        eng = self.K.nanbeige.eng
        ids = self.ids
        self.assertGreater(len(ids), n0 + B + 3)
        eng.reset()
        for t in ids[:n0]:
            eng.replay(t)
        st = eng.snapshot()
        win = ids[n0:n0 + B]
        eng.prefill_rows(win)
        got = cp.asnumpy(eng.logits_buf).copy()
        pos_got = eng.gpos
        nxts = ids[n0 + B:n0 + B + 3]
        after_p = [cp.asnumpy(eng.replay(t)).copy() for t in nxts]
        eng.restore(st)
        for t in win:
            eng.replay(t)
        ref = cp.asnumpy(eng.logits_buf).copy()
        self.assertEqual(pos_got, n0 + B)
        after_r = [cp.asnumpy(eng.replay(t)).copy() for t in nxts]
        self.assertEqual(got.tobytes(), ref.tobytes(), "B=%d logits_buf" % B)
        for i in range(3):
            self.assertEqual(after_p[i].tobytes(), after_r[i].tobytes(), "B=%d next replay %d" % (B, i))

    def test_b2(self):
        self._check(2)

    def test_b9(self):
        self._check(9)

    def test_b33(self):
        self._check(33)

    def test_b64(self):
        self._check(64)

    def test_taps_match_verify_window(self):
        # tap authority = the verify body's per-row tap checkpoints (a replay()'s taps 0-1
        # differ from them on this engine already, measured on the unchanged verify path)
        import cupy as cp
        eng = self.K.nanbeige.eng
        win = self.ids[12:12 + 8]
        eng.reset()
        for t in self.ids[:12]:
            eng.replay(t)
        st = eng.snapshot()
        rows = eng.prefill_rows(win, taps=True)
        got = [cp.asnumpy(r).copy() for r in rows]
        eng.restore(st)
        txn = eng.verify_draft(win[0], win[1:])
        ref = [cp.asnumpy(txn._tap_checkpoints[j]).copy() for j in range(1, 9)]
        eng.commit_verify(txn, 8)
        self.assertEqual(len(got), 8)
        for i in range(8):
            self.assertEqual(got[i].tobytes(), ref[i].tobytes(), "tap row %d" % i)


if __name__ == "__main__":
    unittest.main()
