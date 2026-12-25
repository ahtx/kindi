"""Under INK2_DP4A=1 a verified row equals the decode row bitwise (logits + post-commit state).

GPU-gated (INK2_GPU_TESTS=1, Tesla P4, pack at ~/.kindi/pack, ctx 256); ONE class per process.
verify_draft + commit_verify(txn, w) at widths 4, 3, 2 vs w sequential replay() steps from the same state;
the state is observed through the next token's logits. Prefill windows stay fp32 (not covered here).
"""
import os
os.environ["INK2_DP4A"] = "1"
os.environ.setdefault("INK2_DP4A_X2", "1")
import unittest

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
# measured 2026-12-04 on the P4, GSQ pack, 16 random rows x 6 blocks (every size class): window row vs decode row rel 1.6e-5 .. 5.5e-5
TILED_REL_BOUND = 2e-4


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class Dp4aVerifyEqualsDecode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 256}, log=lambda *a, **kw: None)
        cls.ids = [int(t) for t in cls.K.nanbeige.tok.encode("Explain why the sky is blue, in detail, with examples. " * 2)]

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

    def _check(self, w):
        import cupy as cp
        eng = self.K.nanbeige.eng
        self.assertTrue(eng.dp4a and eng.dp4a_x2, "dp4a must be active for this test")
        ids, n0 = self.ids, 12
        eng.reset()
        for t in ids[:n0]:
            eng.replay(t)
        st = eng.snapshot()
        win = ids[n0:n0 + w]
        txn = eng.verify_draft(win[0], win[1:])
        got = [cp.asnumpy(txn.logits[i]).copy() for i in range(w)]
        eng.commit_verify(txn, w)
        after_v = cp.asnumpy(eng.replay(ids[n0 + w])).copy()
        eng.restore(st)
        ref = [cp.asnumpy(eng.replay(t)).copy() for t in win]
        after_r = cp.asnumpy(eng.replay(ids[n0 + w])).copy()
        for i in range(w):
            self.assertEqual(got[i].tobytes(), ref[i].tobytes(), "width %d row %d logits" % (w, i))
        self.assertEqual(after_v.tobytes(), after_r.tobytes(), "width %d state after commit" % w)

    def test_width_4(self):
        self._check(4)

    def test_width_3(self):
        self._check(3)

    def test_width_2(self):
        self._check(2)


GSQ = os.environ.get("INK2_TEST_GSQ", "")


@unittest.skipUnless(GPU and os.path.exists(GSQ), "GPU-gated: INK2_GPU_TESTS=1 and the GSQ GGUF")
class NativeVerifyEqualsDecode(unittest.TestCase):
    """Native GSQ experts (inkling2_nat): verify windows and the prefill grouped path use the decode kernel per
    pick, so a verified row is bitwise a decode row. ONE class per process."""

    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from kindi.inkling2p.engine import Engine
        cls.eng = Engine(GSQ, xp=cp, max_ctx=256)
        cls.eng.build_graph()
        cls.eng.build_graph_verify()
        cls.ids = [(1013 * i + 7) % 150000 + 100 for i in range(40)]

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.eng = None
        gc.collect()
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    def test_experts_are_native(self):
        self.assertEqual(len(self.eng.nat), 24)
        self.assertEqual({n["tg"] for n in self.eng.nat.values()}, {19, 29, 16, 17, 22, 18})
        self.assertEqual({n["td"] for n in self.eng.nat.values()}, {42, 20})

    def test_dense_and_head_weights_are_native_and_batched_rows_equal_decode_rows(self):
        """attention + head served as verbatim ggml bytes; the engine's batched dense GEMV (prefill windows / verify)
        row i == the k=1 decode GEMV of row i, bitwise, for every ggml type, the head and attn_output (3072 cols)"""
        import cupy as cp
        eng = self.eng
        self.assertIn(id(eng.out_w_q8), eng._nd)
        self.assertEqual(eng._nd[id(eng.out_w_q8)], (13, 201024, 2304))
        tys = {eng._nd[id(w)][0] for b in eng.W.values() for w in b.values() if id(w) in eng._nd}
        self.assertEqual(tys, {12, 13, 14, 23})
        r = cp.random.RandomState(5)
        for ib, t in ((0, "attn_q"), (1, "attn_output"), (2, "attn_v"), (3, "attn_k"), (5, "attn_gate")):
            w = eng.W[ib][t]
            if id(w) not in eng._nd:
                continue
            rows, cols = eng._nd[id(w)][1:]
            X = (r.standard_normal((13, cols)) * 0.7).astype(cp.float16)
            Y = cp.asnumpy(eng._gemv_b(w, X, rows))
            for i in range(13):
                one = cp.asnumpy(eng._gemv(w, X[i], rows))
                self.assertEqual(one.tobytes(), Y[i].tobytes(), "%d %s row %d" % (ib, t, i))
        X = (r.standard_normal((11, 2304)) * 0.7).astype(cp.float16)
        Y = cp.asnumpy(eng._gemv_b(eng.out_w_q8, X, 201024))
        for i in (0, 7, 10):
            self.assertEqual(cp.asnumpy(eng._gemv(eng.out_w_q8, X[i], 201024)).tobytes(), Y[i].tobytes())

    def _check(self, w):
        import cupy as cp
        eng = self.eng
        ids, n0 = self.ids, 12
        eng.reset()
        for t in ids[:n0]:
            eng.replay(t)
        st = eng.snapshot()
        win = ids[n0:n0 + w]
        txn = eng.verify_draft(win[0], win[1:])
        got = [cp.asnumpy(txn.logits[i]).copy() for i in range(w)]
        eng.commit_verify(txn, w)
        after_v = cp.asnumpy(eng.replay(ids[n0 + w])).copy()
        eng.restore(st)
        ref = [cp.asnumpy(eng.replay(t)).copy() for t in win]
        after_r = cp.asnumpy(eng.replay(ids[n0 + w])).copy()
        for i in range(w):
            self.assertEqual(got[i].tobytes(), ref[i].tobytes(), "width %d row %d logits" % (w, i))
        self.assertEqual(after_v.tobytes(), after_r.tobytes(), "width %d state after commit" % w)

    def test_width_4(self):
        self._check(4)

    def test_width_2(self):
        self._check(2)

    def _window_vs_decode(self, tiled):
        """per (block, stream) the max over rows of ||window row - decode row|| / ||decode row||, and the tiled-kernel launches"""
        import cupy as cp
        import numpy as np
        eng = self.eng
        eng.prefill_tiled = tiled
        try:
            r = cp.random.RandomState(3)
            out = {}
            for ib in (0, 4, 7, 10, 16, 20):
                H = (r.standard_normal((16, eng.s.n_embd)) * 0.8).astype(cp.float32)      # 16 rows x 8 = 128 picks = INK2_TILED_MIN
                for stream in (True, False):
                    c0 = eng._natk.tiled_calls if eng._natk is not None else 0
                    G = cp.asnumpy(eng.moe_grouped(ib, H, stream=stream))
                    calls = eng._natk.tiled_calls - c0
                    rel = 0.0
                    for i in range(16):
                        one = cp.asnumpy(eng.moe(ib, H[i]))
                        if G[i].tobytes() != one.tobytes():
                            rel = max(rel, float(np.linalg.norm(G[i] - one) / np.linalg.norm(one)))
                    out[(ib, stream)] = (rel, calls)
            return out
        finally:
            eng.prefill_tiled = True

    def test_prefill_window_moe_rows_equal_decode_rows(self):
        """moe_grouped(stream=True) (prefill window) row i == moe(row i), every size class, bitwise: with the lane-split
        natg kernels (INK2_PREFILL_TILED=0). The tiled kernels (default since 722d683, windows of >= 128 picks) sum in a
        different fp32 order, so they are not bitwise (test_prefill_window_moe_tiled_rows_track_decode_rows)."""
        for (ib, stream), (rel, calls) in sorted(self._window_vs_decode(False).items()):
            self.assertEqual(calls, 0, "block %d stream=%s: tiled kernel ran with the switch off" % (ib, stream))
            self.assertEqual(rel, 0.0, "block %d stream=%s: a row differs from its decode row (rel %.3g)" % (ib, stream, rel))

    def test_prefill_window_moe_tiled_rows_track_decode_rows(self):
        """the production default (tiled expert kernels in a 128-pick window): the tiled kernels really run for the
        streamed window, a decode-shaped window (stream=False) stays bitwise, and each streamed row is within the
        fp32-summation-order bound of its decode row"""
        res = self._window_vs_decode(True)
        for (ib, stream), (rel, calls) in sorted(res.items()):
            if stream:
                self.assertGreater(calls, 0, "block %d: the tiled path did not run for a streamed 128-pick window" % ib)
                self.assertLess(rel, TILED_REL_BOUND, "block %d: tiled window row vs decode row rel %.3g" % (ib, rel))
            else:
                self.assertEqual(calls, 0, "block %d: a non-streamed window must not take the tiled path" % ib)
                self.assertEqual(rel, 0.0, "block %d: verify-shaped window row differs from decode (rel %.3g)" % (ib, rel))


if __name__ == "__main__":
    unittest.main()
