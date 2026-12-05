"""Phase 8 red-green: slot-cache kernels on synthetic tables (fast; needs a CUDA context).

slot_lookup / slot_copy are the device-side LRU of the decode slot cache. This
exercises their contract without the 17 GB model: misses claim empty slots then
evict the least-recently-used one, the victim's live table entry returns to its
host offset, hits only touch, card-tier experts are untouched, telemetry counts
exactly, and staged bytes equal the source bytes.
"""

import os
import unittest

GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"

NS, E, N, U = 2, 5, 3, 4             # blocks, experts, slots, routed experts per call
PER_G, PER_D = 32, 16


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class SlotKernels(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.engine import _NVFP4_SRC
        self.np, self.cp = np, cp
        mod = cp.RawModule(code=_NVFP4_SRC)
        self.lookup, self.copy = mod.get_function("slot_lookup"), mod.get_function("slot_copy")
        # tables are (blocks, 128); host-tier: e0 e1 e3 e4 (negative = -(offset)-1),
        # every other expert card-resident (positive)
        t0g = np.full((NS, 128), 5000, np.int64)
        t0d = np.full((NS, 128), 6000, np.int64)
        for e, (og, od) in {0: (-1, -33), 1: (-65, -97), 3: (-193, -225), 4: (-257, -289)}.items():
            t0g[:, e], t0d[:, e] = og, od
        self.tbl0g, self.tbl0d = cp.asarray(t0g), cp.asarray(t0d)
        self.tg, self.td = self.tbl0g.copy(), self.tbl0d.copy()
        self.owner = cp.full(N, -1, cp.int32)
        self.age = cp.zeros(N, cp.int32)
        self.score = cp.zeros(N, cp.float32)
        self.exp_score = cp.zeros((NS, 128), cp.float32)
        self.wts = cp.full(U, 1.0 / U, cp.float32)
        self.tick = cp.zeros(1, cp.int32)
        self.ctl = cp.array([1, N], cp.int32)
        self.slot = cp.zeros(U, cp.int32)
        self.stat = cp.zeros(4, cp.int64)
        self.src = cp.asarray(np.arange(4096, dtype=np.uint8))          # stands in for the host arena
        self.base_g, self.base_d = 100000, 100000
        self.dev_g = cp.zeros(self.base_g + N * PER_G, cp.uint8)
        self.dev_d = cp.zeros(self.base_d + N * PER_D, cp.uint8)

    def call(self, ib, ids, nb=None):
        cp, xp = self.cp, self.cp
        nb_g, nb_d = nb or (PER_G, PER_D)
        ids = cp.asarray(ids, cp.int64)
        self.lookup((1,), (128,), (ids, self.wts, self.ctl, self.tbl0g, self.tbl0d, self.tg, self.td,
                                  self.owner, self.age, self.tick, self.score, self.exp_score,
                                  xp.int64(self.base_g), xp.int64(PER_G),
                                  xp.int64(self.base_d), xp.int64(PER_D), self.slot, self.stat,
                                  xp.int32(len(ids)), xp.int32(ib), xp.float32(0.95), xp.float32(0.0), xp.int32(0),
                                  xp.int64(1)))      # no_host: 1 = no capped host tier
        self.copy((8, len(ids)), (256,), (self.src, self.dev_g, self.dev_d, self.tbl0g, self.tbl0d,
                                         xp.int64(self.base_g), xp.int64(PER_G), xp.int64(self.base_d),
                                         xp.int64(PER_D), self.slot, ids, self.wts, self.score,
                                         xp.int32(len(ids)), xp.int32(ib), xp.int64(nb_g), xp.int64(nb_d)))
        cp.cuda.Device().synchronize()

    def staged(self, ib, e):
        """(gu slot bytes, dn slot bytes, source gu bytes, source dn bytes) or None if not staged"""
        np, cp = self.np, self.cp
        og, od = int(self.tg[ib, e].get()), int(self.td[ib, e].get())
        if og < 0:
            self.assertLess(od, 0)
            return None
        sg, sd = (og - self.base_g) // PER_G, (od - self.base_d) // PER_D
        self.assertEqual(og, self.base_g + sg * PER_G)
        self.assertEqual(od, self.base_d + sd * PER_D)
        self.assertEqual(sg, sd, "gu and dn must share one slot")
        return (self.dev_g[og:og + PER_G].get(), self.dev_d[od:od + PER_D].get(),
                self.src[-int(self.tbl0g[ib, e]) - 1: -int(self.tbl0g[ib, e]) - 1 + PER_G].get(),
                self.src[-int(self.tbl0d[ib, e]) - 1: -int(self.tbl0d[ib, e]) - 1 + PER_D].get())

    def test_misses_fill_empty_slots_then_copy_exact_bytes(self):
        np = self.np
        self.call(0, [0, 1, 3, 2])
        self.assertEqual(self.slot.get().tolist(), [0, 1, 2, -1], "three misses fill slots in order; card-tier skipped")
        self.assertEqual(self.stat.get().tolist(), [3, 0, 0, 3 * (PER_G + PER_D)])
        for e in (0, 1, 3):
            g, d, sg, sd = self.staged(0, e)
            self.assertTrue(np.array_equal(g, sg) and np.array_equal(d, sd), "staged bytes differ (e%d)" % e)
        self.assertIsNone(self.staged(0, 4))
        self.assertEqual(int(self.tg[0, 2]), 5000, "card-tier entry must not move")
        self.assertEqual(int(self.tg[1, 0]), -1, "another block's entry must not move")
        self.assertEqual(self.owner.get().tolist(), [0, 1, 3])

    def test_layer_smaller_than_class_stride_copies_only_its_bytes(self):
        """native size classes: slot stride is the class maximum, a smaller layer's expert moves only its own
        (16-byte multiple) bytes"""
        np = self.np
        self.call(0, [0, 1], nb=(PER_G // 2, PER_D))
        for e in (0, 1):
            g, d, sg, sd = self.staged(0, e)
            self.assertTrue(np.array_equal(g[:PER_G // 2], sg[:PER_G // 2]) and np.array_equal(d, sd))
            self.assertTrue((g[PER_G // 2:] == 0).all(), "bytes beyond the layer's size were copied")

    def test_hit_touches_and_lowest_score_victim_returns_to_host_offset(self):
        np = self.np
        self.call(0, [0, 1, 3, 2])             # ages: e0 < e1 < e3
        self.call(0, [0, 4, 1, 3])             # e0 hit; e4 evicts e1; e1 evicts e3; e3 evicts e0
        self.assertEqual(self.slot.get().tolist(), [-1, 1, 2, 0])
        self.assertEqual(self.stat.get().tolist(), [7, 1, 3, 6 * (PER_G + PER_D)])
        self.assertEqual(self.owner.get().tolist(), [3, 4, 1])
        for e, s in ((3, 0), (4, 1), (1, 2)):
            self.assertEqual(int(self.tg[0, e]), self.base_g + s * PER_G)
            g, d, sg, sd = self.staged(0, e)
            self.assertTrue(np.array_equal(g, sg) and np.array_equal(d, sd), "staged bytes differ (e%d)" % e)
        self.assertEqual(int(self.tg[0, 0]), -1, "evicted expert must read the host arena again")
        self.assertEqual(int(self.td[0, 0]), -33)

    def test_disabled_or_shrunk_pool_only_reads_host(self):
        self.ctl[0] = 0
        self.call(0, [0, 1, 3])
        self.assertEqual(self.slot.get().tolist()[:3], [-1, -1, -1])
        self.assertEqual(self.stat.get().tolist(), [0, 0, 0, 0])
        self.assertEqual(int(self.tg[0, 0]), -1)
        self.ctl[0] = 1
        self.ctl[1] = 1                      # one usable slot
        self.call(0, [0, 1, 3])
        self.assertEqual(self.slot.get().tolist()[:3], [0, -1, -1],
                         "first pick claims the only slot; the rest stay on host (no in-call race)")
        self.assertEqual(self.stat.get().tolist(), [3, 0, 0, PER_G + PER_D])
        self.assertEqual(int(self.tg[0, 0]), self.base_g, "only claimant owns the slot")
        self.assertEqual(int(self.tg[0, 3]), -193)

    def test_promotion_threshold_keeps_strays_on_host(self):
        """With a threshold, a low-weight host expert is never staged; a high-weight
        one is. The stray's offset stays negative so the GEMV reads it via UVA."""
        np, cp = self.np, self.cp
        self.wts[:] = cp.asarray([0.7, 0.05, 0.2, 0.05], cp.float32)
        self.lookup((1,), (128,), (cp.asarray([0, 1, 3, 4], cp.int64), self.wts, self.ctl,
                                  self.tbl0g, self.tbl0d, self.tg, self.td, self.owner,
                                  self.age, self.tick, self.score, self.exp_score,
                                  cp.int64(self.base_g), cp.int64(PER_G),
                                  cp.int64(self.base_d), cp.int64(PER_D), self.slot, self.stat,
                                  cp.int32(4), cp.int32(0), cp.float32(0.95), cp.float32(0.5), cp.int32(0),
                                  cp.int64(1)))
        cp.cuda.Device().synchronize()
        # e0 (0.7) promoted, e1/e3/e4 below threshold stay on host
        self.assertEqual(int(self.slot[0]), 0)
        self.assertEqual(self.slot.get().tolist()[1:], [-1, -1, -1])
        self.assertEqual(int(self.tg[0, 0]), self.base_g)
        self.assertEqual(int(self.tg[0, 1]), -65)
        self.assertEqual(int(self.tg[0, 3]), -193)
        self.assertEqual(int(self.tg[0, 4]), -257)
        self.assertEqual(self.stat.get().tolist(), [4, 0, 0, PER_G + PER_D])

    def test_duplicate_pick_keeps_its_claim_until_staged(self):
        """A multi-row window routes the same expert more than once per call. The repeat must
        not clear the slot's claimed-this-call mark: red before the fix, the repeat lowered it
        to an ordinary score, a later miss evicted that slot, and two picks staged into it."""
        cp = self.cp
        self.slot = cp.zeros(8, cp.int32)
        self.call(0, [0, 0, 1, 3, 4])                  # 3 slots, 4 distinct host-tier experts
        slots = [int(x) for x in self.slot.get()[:5] if x >= 0]
        self.assertEqual(len(slots), len(set(slots)), "two picks staged into one slot: %s" % slots)
        self.assertIsNotNone(self.staged(0, 0), "the repeated expert lost its slot")
        for e in (0, 1, 3):
            g, d, sg, sd = self.staged(0, e)
            self.assertTrue((g == sg).all() and (d == sd).all())
        self.assertIsNone(self.staged(0, 4), "every slot was claimed: e4 stays on the host arena")

    def test_keys_are_per_block(self):
        self.call(0, [0, 1, 3])
        self.call(1, [0, 1, 3])              # same expert ids, other block: no hits
        self.assertEqual(self.stat.get().tolist(), [6, 0, 3, 6 * (PER_G + PER_D)])
        self.assertEqual(self.owner.get().tolist(), [128, 129, 131], "block 1 evicts all of block 0")
        self.assertEqual(int(self.tg[0, 0]), -1, "block 0's expert is back on the host arena")


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class SlotLookupSpeed(unittest.TestCase):
    """an all-hit visit (the common case: ~85% of picks) must not scan the 595 slots"""

    def test_all_hit_lookup_is_cheap_and_correct(self):
        import numpy as np
        import cupy as cp
        from kindi.inkling2p.engine import _NVFP4_SRC
        lookup = cp.RawModule(code=_NVFP4_SRC).get_function("slot_lookup")
        n, u, pg, pd, bg, bd = 595, 8, 32, 16, 1 << 20, 1 << 20
        t0g = cp.asarray(-(np.arange(128, dtype=np.int64) * 64) - 1)[None, :].copy()
        t0d = cp.asarray(-(np.arange(128, dtype=np.int64) * 32) - 1)[None, :].copy()
        tg, td = t0g.copy(), t0d.copy()
        owner, age = cp.full(n, -1, cp.int32), cp.zeros(n, cp.int32)
        score, tick = cp.zeros(n, cp.float32), cp.zeros(1, cp.int32)
        exps, slot = cp.zeros((1, 128), cp.float32), cp.zeros(u, cp.int32)
        ctl, stat = cp.array([1, n], cp.int32), cp.zeros(5, cp.int64)
        wts = cp.full(u, 0.125, cp.float32)
        ids = cp.arange(u, dtype=cp.int64)

        def run():
            lookup((1,), (512,), (ids, wts, ctl, t0g, t0d, tg, td, owner, age, tick, score, exps,
                                  cp.int64(bg), cp.int64(pg), cp.int64(bd), cp.int64(pd), slot, stat,
                                  cp.int32(u), cp.int32(0), cp.float32(0.95), cp.float32(0.0), cp.int32(0),
                                  cp.int64(1)))
        run()                                                    # 8 misses claim slots 0..7
        cp.cuda.Device().synchronize()
        self.assertEqual(slot.get().tolist(), list(range(u)))
        run()                                                    # all hit: nothing to stage
        self.assertEqual(slot.get().tolist(), [-1] * u)
        self.assertEqual(int(stat[1].get()), u)
        reps = 200
        s, e = cp.cuda.Event(), cp.cuda.Event()
        s.record()
        for _ in range(reps):
            run()
        e.record()
        e.synchronize()
        us = cp.cuda.get_elapsed_time(s, e) * 1000.0 / reps
        print("all-hit slot_lookup %.1f us" % us)
        self.assertLess(us, 32.0, "all-hit lookup scans the slot pool")
