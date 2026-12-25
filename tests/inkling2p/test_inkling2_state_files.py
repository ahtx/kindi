"""Files the engine derives from a model or a profile: never shared between models, never written into the repository, no
half-written file left behind, no fixed home directory (CPU)."""
import os
import pickle
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np

from kindi.inkling2p import engine as E
from kindi.inkling2p import moe as M
from kindi.inkling2p import req4 as R


class Dir(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = t.name

    def model(self, name, fill):
        p = os.path.join(self.d, name)
        with open(p, "wb") as f:
            f.write(bytes([fill]) * 5000)
        return p


class ModelsDoNotShareCaches(Dir):
    def test_requantized_experts(self):
        built = []

        def loader(path, fill):
            ne = (64, 1, 2)
            return NS(g=NS(path=path), src_ty={}, where={"blk.0.ffn_%s_exps.weight" % k: (0, ne, 8) for k in ("gate_up", "down")},
                      raw=lambda name: (bytes([fill]) * 128, ne, 8, 128))

        def quant(raw, xp):
            built.append(raw[0])
            return np.full(36, raw[0], np.uint8)
        with mock.patch.object(R, "quantize_q8_gpu", quant):
            get = lambda p, f: int(R.build_or_load(loader(p, f), [0], np, self.d, log=lambda *a: None)  # noqa: E731
                                   ["blk.0.ffn_down_exps.weight"][0])
            a, b = self.model("a", 1), self.model("b", 2)
            self.assertEqual((get(a, 1), get(b, 2)), (1, 2), "the second model got the first one's experts")
            n = len(built)
            self.assertEqual((get(a, 9), len(built)), (1, n), "the same model builds its file once")

    def test_dequantized_experts(self):
        a, b = self.model("a", 1), self.model("b", 2)
        with mock.patch.object(E.HostExperts, "CACHE", self.d):
            with open(os.path.join(self.d, ".decoder"), "w") as f:
                f.write(E.HostExperts.marker(a) + "\n")
            self.assertTrue(E.HostExperts._cache_is_current(a))
            self.assertFalse(E.HostExperts._cache_is_current(b))

    def test_card_arena(self):
        off = {(0, 3): {"ty": 40, "g40": 0, "d40": 0}, (1, 5): {"ty": 8, "g8": 0, "d8": 0}}
        parts = [np.arange(n, dtype=np.uint8) for n in (3, 4, 5, 0)]
        a, b = (E.arena_cache_path(self.d, 1000, "-k", self.model(n, i)) for i, n in enumerate("ab"))
        self.assertNotEqual(a, b)
        E.arena_cache_save(a, off, parts)
        self.assertEqual([f for f in os.listdir(self.d) if "tmp" in f], [])
        for x, y in zip(E.arena_cache_load(a, off), parts):
            np.testing.assert_array_equal(x, y)
        self.assertIsNone(E.arena_cache_load(a, {(0, 4): off[(0, 3)]}), "another placement")
        self.assertIsNone(E.arena_cache_load(b, off), "no file")

    def test_a_broken_or_pickled_arena_file_is_rebuilt(self):
        p, ran = os.path.join(self.d, "x.npz"), os.path.join(self.d, "ran")

        class Evil:
            def __reduce__(self):
                return (open, (ran, "w"))
        np.savez(p, off=np.array(Evil(), dtype=object))
        self.assertIsNone(E.arena_cache_load(p, {}))
        self.assertFalse(os.path.exists(ran), "loading ran code from the file")
        with open(p, "wb") as f:
            f.write(b"PK\x03\x04 half a file")
        self.assertIsNone(E.arena_cache_load(p, {}))

    def test_a_crash_while_writing_leaves_no_file(self):
        p = os.path.join(self.d, "x.npz")
        with mock.patch.object(E.np, "savez", side_effect=OSError("disk full")):
            E.arena_cache_save(p, {}, [np.zeros(1, np.uint8)] * 4)              # reported, not raised: the engine has the data
        self.assertEqual(os.listdir(self.d), [])


class Profile(Dir):
    SP = NS(layers=[0, 1], n_exp=4, n_used=1)

    def profile(self, d=None):
        p = os.path.join(d or self.d, "expert-profile.npz")
        np.savez(p, counts=np.arange(8).reshape(2, 4), n_tokens=8)
        return p

    def test_reading_a_profile_writes_nothing(self):
        p = self.profile()
        with mock.patch.object(M.moe, "Usage", lambda sp, counts, meta: NS(counts=counts, meta=meta, save=lambda q: open(q, "w").close())):
            u = M.usage_from_profile(p, self.SP)
        self.assertEqual(u.counts[1], [4.0, 5.0, 6.0, 7.0])
        self.assertEqual(os.listdir(self.d), ["expert-profile.npz"])

    def test_where_the_profile_is_looked_for(self):
        env = {k: v for k, v in os.environ.items() if k != "INK2_EXPERT_PROFILE"}
        with mock.patch.dict(os.environ, dict(env, HOME=self.d), clear=True):
            self.assertEqual(M.profile_path(), os.path.join(self.d, ".kindi", "expert-profile.npz"))
            os.makedirs(os.path.join(self.d, ".kindi"))
            mine = self.profile(os.path.join(self.d, ".kindi"))
            self.assertEqual(M.profile_path(), mine)
            for v in ("/some/where.npz", ""):
                os.environ["INK2_EXPERT_PROFILE"] = v
                self.assertEqual(M.profile_path(), v)



if __name__ == "__main__":
    unittest.main()
