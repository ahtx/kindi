"""Phase 4 tests: the inkling2 -> kindi.moe adapter (CPU-only).

 expert_bytes formula (per stored block, per expert, from the file's dtypes):
   NVFP4 (ggml ty 40, blocks 0-19): (2*1152*2304 elems / 64) * 36 B
                                     + (1152*2304 / 64) * 36 B
                                   = 2985984 + 1492992 = 4478976 B
   Q8_0  (ggml ty 8,  blocks 20-23): (2*1152*2304 / 32) * 34 B
                                     + (1152*2304 / 32) * 34 B
                                   = 5640192 + 2820096 = 8460288 B
 so Q8 experts are strictly larger (4.5 bits/elem eff. vs 4.5 -> 8.5 B/elem
 vs 4.5 B/elem of packed payload: 34/32 vs 36/64 bytes per element group).
"""
import os
import unittest

from kindi.inkling2p import moe as inkling2_moe
from kindi import moe

REAL_GGUF = os.environ.get("INK2_TEST_Q4XL", "")
REAL_NPZ = os.environ.get("INK2_TEST_PROFILE", "")
CARD_BYTES = 4400 << 20

have_gguf = os.path.exists(REAL_GGUF)
have_npz = os.path.exists(REAL_NPZ)


class SpecTests(unittest.TestCase):
    @unittest.skipUnless(have_gguf, "real GGUF not present")
    def test_spec_from_real_gguf(self):
        sp = inkling2_moe.spec(REAL_GGUF)
        self.assertEqual(sp.layers, list(range(24)))
        self.assertEqual(sp.n_exp, 128)
        self.assertEqual(sp.n_used, 8)
        self.assertFalse(sp.shared)
        # documented formula, derived from the file's dtypes and shapes
        nvfp4 = (2 * 1152 * 2304 // 64) * 36 + (1152 * 2304 // 64) * 36
        q8 = (2 * 1152 * 2304 // 32) * 34 + (1152 * 2304 // 32) * 34
        for ib in range(24):
            self.assertEqual(sp.eb(ib), nvfp4 if ib < 20 else q8, "block %d" % ib)
        # Q8 experts are strictly larger than NVFP4 experts
        self.assertGreater(sp.eb(20), sp.eb(0))


class UsageTests(unittest.TestCase):
    @unittest.skipUnless(have_gguf and have_npz, "real GGUF or profile not present")
    def test_usage_from_real_profile(self):
        sp = inkling2_moe.spec(REAL_GGUF)
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            # point at a copy so nothing here depends on the repository
            import shutil
            p = os.path.join(d, "expert-profile.npz")
            shutil.copy(REAL_NPZ, p)
            u = inkling2_moe.usage_from_profile(p, sp)
            self.assertTrue(u.has_counts())
            self.assertFalse(u.meta["synthetic"])
            for il in sp.layers:
                c = u.counts[il]
                self.assertEqual(len(c), 128)
                self.assertTrue(all(x == x and abs(x) != float("inf") for x in c))
                self.assertGreater(sum(c), 0)
                self.assertEqual(len(u.order(il)), 128)
            # counts JSON round-trips through Usage.load
            u.save(os.path.join(d, "inkling2p-experts.json"))
            u2 = moe.Usage.load(sp, os.path.join(d, "inkling2p-experts.json"))
            self.assertTrue(u2.has_counts())
            self.assertEqual(u2.order(0), u.order(0))

    @unittest.skipUnless(have_gguf, "real GGUF not present")
    def test_usage_uniform_fallback(self):
        sp = inkling2_moe.spec(REAL_GGUF)
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            u = inkling2_moe.usage_from_profile(os.path.join(d, "missing.npz"), sp)
            self.assertTrue(u.has_counts())
            self.assertTrue(u.meta["synthetic"])
            for il in sp.layers:
                self.assertEqual(u.counts[il], [1.0] * 128)
                self.assertEqual(len(u.order(il)), 128)
            self.assertEqual(os.listdir(d), [], "reading a profile writes nothing")


class PlaceTests(unittest.TestCase):
    @unittest.skipUnless(have_gguf and have_npz, "real GGUF or profile not present")
    def test_place_4400mb(self):
        sp = inkling2_moe.spec(REAL_GGUF)
        u = inkling2_moe.usage_from_profile(REAL_NPZ, sp)
        pl = inkling2_moe.place(sp, u, CARD_BYTES)
        cc = pl.counts("card")
        per_layer = [cc[il] for il in sp.layers]
        self.assertTrue(all(8 <= c <= 128 for c in per_layer))
        self.assertGreaterEqual(sum(per_layer), 8 * 24)
        self.assertLessEqual(sum(per_layer), 24 * 128)
        for il in sp.layers:
            for t in pl.tier[il]:
                self.assertIn(t, ("card", "host"))
        served = pl.served("card")
        self.assertIsNotNone(served)
        self.assertGreater(served, 0.0)
        self.assertLessEqual(served, 1.0)
        # budget respected
        self.assertLessEqual(sum(cc[il] * sp.eb(il) for il in sp.layers), CARD_BYTES)
        # P4 invariant hook: every expert named exactly once
        tiers = inkling2_moe.placement_tiers(pl)
        self.assertEqual(len(tiers), 24 * 128)
        self.assertEqual(len({(il, e) for il, e, _ in tiers}), 24 * 128)
        self.assertEqual(pl.describe(), pl.describe())


if __name__ == "__main__":
    unittest.main()
