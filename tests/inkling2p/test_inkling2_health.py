"""/health engine fields (kindi.inkling2p.gen.engine_health) against a stub engine; no GPU."""
import unittest
import numpy as np
from kindi.inkling2p.gen import engine_health


class _Xp:
    asnumpy = staticmethod(np.asarray)


class _Stub:
    xp = _Xp
    max_ctx, pos, kv_format, kv_bytes = 8192, 123, "k8v4", 512 << 20
    pin_off = {(0, 1): 1, (0, 2): 2, (1, 3): 3}
    nat = {0: 1}

    class L:
        native_dense = {"output.weight"}

    def __init__(self):
        self.slot_pools = {1000: {"n": 4, "owner": np.array([0, 1, -1, -1])},
                           1001: {"n": 2, "owner": np.array([-1, -1])}}
        self.stats = {1000: (100, 80, 5, 2000, 500), 1001: (100, 60, 3, 1000, 0)}

    def slot_stats(self):
        return self.stats


class EngineHealthTests(unittest.TestCase):
    def test_fields(self):
        h = engine_health(_Stub(), "/m/Inkling-Q3.gsq", {}, now=100.0)
        self.assertEqual(h["model_file"], "Inkling-Q3.gsq")
        self.assertEqual((h["card_static_experts"], h["slots_total"], h["slots_in_use"]), (3, 6, 2))
        self.assertEqual(h["slot_hit_rate"], 0.7)
        self.assertEqual(h["miss_bytes"], 3500)
        self.assertEqual((h["kv_format"], h["kv_mib"]), ("k8v4", 512))
        self.assertEqual((h["ctx_capacity"], h["ctx_used"]), (8192, 123))
        self.assertTrue(h["native_experts"] and h["native_dense"])
        self.assertEqual([p["slots"] for p in h["slot_pools"]], [4, 2])

    def test_recent_rate_and_cache(self):
        e, st = _Stub(), {}
        engine_health(e, "m", st, now=0.0)
        e.stats = {1000: (200, 180, 5, 2000, 500), 1001: (100, 60, 3, 1000, 0)}
        self.assertEqual(engine_health(e, "m", st, now=1.0)["slot_lookups"], 200)   # cached within 2 s
        h = engine_health(e, "m", st, now=5.0)
        self.assertEqual(h["slot_lookups"], 300)
        self.assertEqual(h["slot_hit_rate_recent"], 1.0)                              # 100 new lookups, all hits


if __name__ == "__main__":
    unittest.main()
