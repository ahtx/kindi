"""Phase 8 red-green: dynamic decode slot cache (AC8.1 hotspot 1, AC8.2).

Host-tier experts that recur across decode steps are staged into device
slots, so repeated picks read device memory instead of the PCIe host arena.

Contract under test, through the real Kindi stack on the P4:
  1. The cache changes no logits: replaying one token sequence with the cache
     off and on gives bitwise-identical logits — with full pools and under
     heavy eviction (tiny pools).
  2. A reused host-tier expert is served from device memory: its live offset
     table entries are non-negative, the staged bytes equal the host-arena
     bytes exactly (gu and dn, both pools), and no slot is shared.
  3. Telemetry is exact: hits <= lookups, evictions <= misses, and copied
     bytes == misses x (per-expert bytes) for each pool.

Run on the P4 in its own process (one 7.6 GB card):
  INK2_GPU_TESTS=1 python3 -m unittest tests.test_inkling2_slot_cache
Engine behavior + engine state only; no source asserts, no stubs.
"""

import os
import unittest

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
MESSAGES = [{"role": "user", "content": "Continue: The quick brown"}]
STEPS = 12


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class SlotCacheBehavioral(unittest.TestCase):
    K = None
    ids = None

    @classmethod
    def setUpClass(cls):
        # This oracle is written for the UD-Q4_K_XL pack (NVFP4 pool 40 + Q8 pool 8), whose host arena makes the process ~26 GB
        # resident. On a box with less free RAM the kernel OOM-kills it (exit 137: seen at 5bf613b and at 77bebf2), which is
        # environmental, not a regression: say so instead of dying.
        avail = 0
        try:
            avail = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable:")) >> 10
        except Exception:  # noqa: BLE001
            pass
        need = int(os.environ.get("INK2_SLOT_TEST_MIN_FREE_MB", "30000"))
        if avail < need and not os.environ.get("INK2_SLOT_TEST_FORCE"):
            raise unittest.SkipTest("Q4_K_XL pack needs ~26 GB host RAM, %d MB available (set INK2_SLOT_TEST_FORCE=1 to run)" % avail)
        os.environ.setdefault("INK2_REQ4_EXPERTS", "0")    # this oracle exercises the Q8 expert pool (blocks 20-23)
        os.environ.setdefault("INK2_SLOT_MB", "1000")      # default split: 1000 slots + 3400 static
        from kindi.server import Kindi
        from kindi.inkling2p.gen import render
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 256}, log=lambda *a, **kw: None)
        cls.ids = cls.K.nanbeige.tok.encode(render(MESSAGES, None, None))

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

    @property
    def eng(self):
        return self.K.nanbeige.eng

    def setUp(self):
        import numpy as np
        import cupy as cp
        self.np, self.cp = np, cp
        eng = self.eng
        self.assertTrue(eng.slot_on, "engine must allocate decode slots when arenas exist")
        pools = eng.slot_pools
        self.assertGreaterEqual(pools[40]["n"], 8, "test needs >= 8 NVFP4 slots")
        self.assertGreaterEqual(pools[8]["n"], 1, "test needs >= 1 Q8 slot")

    def _prefill(self):
        """the backend's prompt path (the single-token graph, as _prepare_prompt runs it);
        returns a host copy of the last prompt position's logits"""
        eng, cp, np = self.eng, self.cp, self.np
        eng.reset()
        last = None
        for i in range(len(self.ids)):
            last = eng.replay(int(self.ids[i]))
        return np.array(cp.asnumpy(last))

    def _decode(self, first, n):
        """n greedy replay steps from the prompt's last logits; logits of each step"""
        eng, cp, np = self.eng, self.cp, self.np
        out, lg = [], first
        for _ in range(n):
            lg = np.array(cp.asnumpy(eng.replay(int(lg.argmax()))))
            out.append(lg)
        return np.stack(out)

    def _run(self, enabled, n4=None, n8=None):
        eng = self.eng
        eng.slot_configure(enabled=enabled, n4=n4, n8=n8)   # pool sizes persist until reconfigured
        eng.slot_reset()
        return self._decode(self._prefill(), STEPS)

    def test_logits_identical_cache_off_vs_on(self):
        off = self._run(enabled=False)
        on = self._run(enabled=True)
        self.assertEqual(off.tobytes(), on.tobytes(), "slot cache must not change any logit")

    def test_logits_identical_under_eviction(self):
        off = self._run(enabled=False)
        tiny = self._run(enabled=True, n4=3, n8=1)      # far below the per-token working set
        self.assertEqual(off.tobytes(), tiny.tobytes(), "eviction must never serve stale bytes")
        st = self.eng.slot_stats()
        self.assertGreater(st[40][2], 0, "tiny NVFP4 pool must evict: %r" % (st,))
        self.assertGreater(st[8][2], 0, "tiny Q8 pool must evict: %r" % (st,))

    def test_the_default_policy_stages_only_recurring_experts(self):
        """The staging default is a promotion threshold of 0.3: an expert picked once is read
        from the host arena where it lies, and only a recurring one is copied into a slot. Every
        copy is a PCIe write plus card reads, so staging a pick that is evicted again pays for a
        copy that is thrown away. Measured on the P4 at the server's context (24,576, three
        greedy prompts): 8.47 tok/s when every pick is staged, 8.77 at 0.3. Separate processes:
        the threshold is a kernel argument fixed when the decode graph is captured, so it cannot
        be A/B'd inside one process.

        What it pins here: the default does not stage every miss (some picks are reported as
        host-arena reads), those reads are whole experts, and staged plus direct bytes are
        exactly the misses. Red: run with INK2_PROMOTE_THRESHOLD=0 (every pick staged, no direct
        reads) and the first assertion below fails."""
        eng = self.eng
        if "INK2_PROMOTE_THRESHOLD" not in os.environ:      # an override is a deliberate A/B
            self.assertEqual(eng.promote_threshold, 0.3,
                             "the staging default is the measured policy")
        self._run(enabled=True, n4=eng.slot_pools[40]["n"], n8=eng.slot_pools[8]["n"])
        st = eng.slot_stats()
        for ty in (40, 8):
            lookups, hits, evictions, staged, direct = st[ty]
            per = sum(eng.slot_pools[ty]["per"])
            misses = lookups - hits
            self.assertGreater(direct, 0,
                               "pool %d: no pick was served from the host arena, so the threshold "
                               "staged everything" % ty)
            self.assertGreater(staged, 0, "pool %d: nothing was staged at all" % ty)
            self.assertEqual(staged % per, 0, "pool %d: staged bytes must be whole experts" % ty)
            self.assertEqual(direct % per, 0, "pool %d: direct bytes must be whole experts" % ty)
            self.assertEqual(staged // per + direct // per, misses,
                             "pool %d: every miss is either staged or read directly (%d + %d != %d)"
                             % (ty, staged // per, direct // per, misses))
            self.assertLess(staged, misses * per,
                            "pool %d: the default staged every miss, not only recurring ones" % ty)

    def test_copy_overlap_is_bitwise_identical(self):
        """INK2_COPY_OVERLAP: slot_copy runs on a side stream while the visit's resident
        picks are computed; the staged misses are computed after the join. Every row's
        arithmetic is unchanged and masked rows are exact zeros, so eager decode logits
        must be bitwise equal with the overlap on and off."""
        eng, np = self.eng, self.np
        runs = []
        for on in (False, True):
            eng.copy_overlap = on
            try:
                first = self._prefill()
                eng.pos = eng.gpos
                lg, out = first, []
                for _ in range(4):
                    lg = np.array(eng.decode(int(lg.argmax())))
                    out.append(lg)
                runs.append(np.stack(out))
            finally:
                eng.copy_overlap = False
        np.testing.assert_array_equal(runs[0], runs[1])

    def test_profile_records_fast_path_picks(self):
        """profile=True must count every routed expert on the host-registered fast path.
        Red before the fix: the fast path returned before the profile block, so all counts
        stayed zero and the transcript residency study analyzed an empty workload."""
        eng = self.eng
        eng.profile = True
        try:
            eng.pick_counts[:] = 0
            first = self._prefill()
            eng.pos = eng.gpos
            eng.decode(int(first.argmax()))
            self.assertEqual(int(eng.pick_counts.sum()),
                             eng.s.n_logical * eng.s.n_exp_used,
                             "one decode step must record top-k picks for every logical visit")
        finally:
            eng.profile = False

    def test_reused_host_expert_is_served_from_device(self):
        np, cp, eng = self.np, self.cp, self.eng
        pools = eng.slot_pools
        self._run(enabled=True, n4=pools[40]["n"], n8=pools[8]["n"])
        st = eng.slot_stats()
        ns = eng.s.loop.n_stored
        data = np.frombuffer(eng.L.mm_rw, np.uint8)
        # host arena offsets (eng.expo) are arena-relative in the compact layout
        data0 = 0 if getattr(eng, "_compact", None) else eng.g.data_start
        for ty in (40, 8):
            lookups, hits, evictions, staged, direct = st[ty]
            per_gu, per_dn = eng.slot_pools[ty]["per"]
            self.assertGreater(lookups, 0, "pool %d must see host-tier picks" % ty)
            self.assertGreater(hits, 0, "pool %d must reuse a staged expert" % ty)
            self.assertLessEqual(hits, lookups)
            self.assertLessEqual(evictions, lookups - hits)
            # staged bytes are the staged misses, exactly; and with the default threshold the rest
            # of the picks are host-arena reads, so the two together are every pick but a hit
            self.assertEqual(staged % (per_gu + per_dn), 0,
                             "pool %d: staged bytes must be whole experts" % ty)
            self.assertLessEqual(staged, (lookups - hits) * (per_gu + per_dn),
                                 "pool %d: more staged bytes than misses" % ty)
            self.assertLessEqual(direct, lookups * (per_gu + per_dn),
                                 "pool %d: more direct bytes than picks" % ty)
            p = eng.slot_pools[ty]
            live_gu, live_dn = cp.asnumpy(p["tbl"][0]), cp.asnumpy(p["tbl"][1])
            host_gu, host_dn = cp.asnumpy(p["tbl0"][0]), cp.asnumpy(p["tbl0"][1])
            base_gu, base_dn = p["base"]
            staged, slots = 0, set()
            for ib in range(ns):
                if eng.experts[ib].ty != ty:
                    continue
                for e in range(live_gu.shape[1]):
                    if host_gu[ib, e] >= 0:
                        continue                                # card-tier: static entry
                    o_gu, o_dn = int(live_gu[ib, e]), int(live_dn[ib, e])
                    if o_gu < 0 and o_dn < 0:
                        continue                                # host-tier, not staged
                    self.assertGreaterEqual(o_gu, base_gu, "staged gu entry must land in the slot tail")
                    self.assertGreaterEqual(o_dn, base_dn, "staged dn entry must land in the slot tail")
                    s_gu = (o_gu - base_gu) // per_gu
                    s_dn = (o_dn - base_dn) // per_dn
                    self.assertEqual(s_gu, s_dn, "gu and dn of one expert share one slot")
                    self.assertNotIn(s_gu, slots, "two live experts claim slot %d" % s_gu)
                    slots.add(s_gu)
                    staged += 1
                    for w, (o, per, off0) in enumerate(((o_gu, per_gu, int(eng.expo[ib][0])),
                                                        (o_dn, per_dn, int(eng.expo[ib][1])))):
                        host = data[data0 + off0 + e * per: data0 + off0 + (e + 1) * per]
                        dev = cp.asnumpy(p["arena"][w][o:o + per])
                        self.assertEqual(host.nbytes, per)
                        self.assertTrue(np.array_equal(dev, host),
                                        "staged bytes differ from host: block %d expert %d %s"
                                        % (ib, e, "gu" if w == 0 else "dn"))
            self.assertGreater(staged, 0, "pool %d must stage experts" % ty)
            # owner table and live tables agree both ways for every owned slot
            owner = cp.asnumpy(p["owner"])
            for s in range(p["n"]):
                key = int(owner[s])
                if key < 0:
                    continue
                ib, e = divmod(key, 128)
                self.assertEqual(int(live_gu[ib, e]), base_gu + s * per_gu,
                                 "owner of slot %d does not point back at it" % s)
                self.assertEqual(int(live_dn[ib, e]), base_dn + s * per_dn,
                                 "owner of slot %d does not point back at it" % s)


if __name__ == "__main__":
    unittest.main()
