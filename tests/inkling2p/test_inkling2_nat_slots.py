"""Variable-size slot pools of the native GSQ experts: whether an expert is read from a decode slot, the static card
arena or the host arena, the logits are bitwise equal; slot classes have different strides; misses are staged
verbatim. GPU-gated (INK2_GPU_TESTS=1, P4); ONE class per process."""
import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
GSQ = os.environ.get("INK2_TEST_GSQ", "")
GPU = os.environ.get("INK2_GPU_TESTS") == "1" and os.path.exists(GSQ)


@unittest.skipUnless(GPU, "GPU-gated: INK2_GPU_TESTS=1 and the GSQ GGUF")
class NativeSlotPools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from kindi.inkling2p.engine import Engine
        cls.cp = cp
        prof = os.environ.get("INK2_TEST_PROFILE", "")                  # slot pools exist only with a routing profile
        if prof and os.path.exists(prof):
            os.environ["INK2_EXPERT_PROFILE"] = prof
        cls.eng = Engine(GSQ, xp=cp, max_ctx=256)
        cls.toks = [(977 * i + 11) % 150000 + 100 for i in range(10)]

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.eng = None
        gc.collect()
        try:
            cls.cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    def _decode(self):
        e = self.eng
        e.reset()
        return [self.cp.asnumpy(e.decode(t)).copy() for t in self.toks]

    def test_pools_have_variable_strides_and_more_slots_than_nvfp4(self):
        e = self.eng
        strides = {(c["sg"], c["sd"]) for c in e.nat_classes}
        self.assertGreaterEqual(len(strides), 3)
        self.assertTrue(all(c["n"] > 0 for c in e.nat_classes))
        mean = np.mean([n["per_g"] + n["per_d"] for n in e.nat.values()])
        self.assertLess(mean, 0.65 * 4478976)                          # native experts are ~42 % smaller
        for ib, n in e.nat.items():                                    # every layer's expert fits its class stride
            c = e.nat_classes[n["cls"]]
            self.assertLessEqual(n["per_g"], c["sg"])
            self.assertLessEqual(n["per_d"], c["sd"])
        self.assertTrue(e.slot_on and len(e.slot_pools) == len(e.nat_classes))

    def test_slot_arena_and_host_reads_are_bitwise_equal(self):
        e = self.eng
        e.slot_configure(enabled=False)                                  # static card arena + host arena only
        e.slot_reset()
        base = self._decode()
        e.slot_configure(enabled=True)
        e.slot_reset()
        cold = self._decode()                                            # misses staged into the size-class slots
        st = e.slot_stats()
        warm = self._decode()                                            # same tokens: now served from slots
        st2 = e.slot_stats()
        for i in range(len(base)):
            self.assertEqual(base[i].tobytes(), cold[i].tobytes(), "cold token %d" % i)
            self.assertEqual(base[i].tobytes(), warm[i].tobytes(), "warm token %d" % i)
        staged = {k: v[3] for k, v in st.items()}
        self.assertGreater(sum(staged.values()), 0)
        self.assertGreater(len([k for k, v in staged.items() if v > 0]), 1, "misses staged in several size classes")
        self.assertGreater(sum(v[1] for v in st2.values()), sum(v[1] for v in st.values()))     # warm run hits


if __name__ == "__main__":
    unittest.main()
