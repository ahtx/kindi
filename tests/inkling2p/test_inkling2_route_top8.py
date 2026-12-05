"""Single-token router (Engine._route): one fused kernel, same answers as the cupy chain.

GPU-gated (INK2_GPU_TESTS=1, Tesla P4, pack at ~/.kindi/pack). Oracle = the chain the
kernel replaced (sigmoid, + bias, stable argsort read backwards, renormalised scores),
written here with cupy ops. Contracts:
 * ids and weights are bitwise equal to the chain on the real router of every stored
   block, on random logits and on logits full of exact ties;
 * a route call costs one kernel launch worth of time: under CEIL_US per call, where the
   chain took ~100+ us (a 26 us radix sort and about a dozen tiny launches).
"""
import os
import unittest

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
CEIL_US = 60.0


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class RouteTop8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 256}, log=lambda *a, **kw: None)
        cls.eng = cls.K.nanbeige.eng

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.K = cls.eng = None
        gc.collect()
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    def _chain(self, ib, logits):
        import cupy as cp
        W = self.eng.W[ib]
        scores = 1.0 / (1.0 + cp.exp(-logits))
        biased = scores + (W["exp_bias"] if "exp_bias" in W else 0)
        top = cp.argsort(biased)[::-1][:8]
        wts = scores[top]
        return top, wts / (wts.sum() + 1e-20)

    def _route_with(self, ib, logits):
        eng = self.eng
        orig = eng._router_logits
        eng._router_logits = lambda _ib, _x: logits
        try:
            return eng._route(ib, None)
        finally:
            eng._router_logits = orig

    def _same(self, ib, logits, what):
        import cupy as cp
        gt, gw = self._route_with(ib, logits)
        rt, rw = self._chain(ib, logits)
        self.assertEqual(cp.asnumpy(gt).tolist(), cp.asnumpy(rt).tolist(), "ids " + what)
        self.assertEqual(cp.asnumpy(gw).tobytes(), cp.asnumpy(rw).tobytes(), "weights " + what)

    def test_real_router_every_block(self):
        import cupy as cp
        eng = self.eng
        for ib in range(len(eng.W)):
            x = (cp.random.RandomState(ib).standard_normal(eng.s.n_embd)).astype(cp.float32)
            gt, gw = eng._route(ib, x)
            rt, rw = self._chain(ib, eng._router_logits(ib, x))
            self.assertEqual(cp.asnumpy(gt).tolist(), cp.asnumpy(rt).tolist(), "ids block %d" % ib)
            self.assertEqual(cp.asnumpy(gw).tobytes(), cp.asnumpy(rw).tobytes(), "weights block %d" % ib)

    def test_random_and_tied_logits(self):
        import cupy as cp
        for seed in range(40):
            rs = cp.random.RandomState(seed)
            lg = (rs.standard_normal(128) * 2).astype(cp.float32)
            self._same(seed % len(self.eng.W), lg, "random %d" % seed)
            tied = cp.round(lg).astype(cp.float32)            # dozens of exact ties
            ib = seed % len(self.eng.W)
            W = self.eng.W[ib]
            saved = W.get("exp_bias")
            W["exp_bias"] = cp.zeros(128, cp.float32)          # the learned bias would break the ties
            try:
                self._same(ib, tied, "tied %d" % seed)
                self._same(ib, cp.zeros(128, cp.float32), "all equal %d" % seed)
            finally:
                if saved is None:
                    del W["exp_bias"]
                else:
                    W["exp_bias"] = saved

    def test_route_call_time(self):
        import cupy as cp
        eng = self.eng
        x = cp.random.RandomState(3).standard_normal(eng.s.n_embd).astype(cp.float32)
        for _ in range(300):
            eng._route(5, x)
        best = 1e9
        for _ in range(5):
            a, b = cp.cuda.Event(), cp.cuda.Event()
            a.record()
            for _ in range(200):
                eng._route(5, x)
            b.record()
            b.synchronize()
            best = min(best, cp.cuda.get_elapsed_time(a, b) * 1000 / 200)
        print("route: %.1f us per call" % best)
        self.assertLess(best, CEIL_US)


if __name__ == "__main__":
    unittest.main()
