"""Long replies that loop, conversations continued after long replies, host memory, RAM-cap read errors, batch jobs on the
engine thread (CPU; the engine doubles hold exactly the rows they were fed)."""
import json
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np

from kindi.inkling2p import convcache as CC
from kindi.inkling2p import gen as G
from kindi.inkling2p import hostcap as HC
from kindi import server
from tests.inkling2p.test_inkling2_error_recovery import V, ask, backend, kindi


class Loops(unittest.TestCase):
    def reply(self, script, cfg=None, explicit=(), **req):
        b, K = backend(), kindi()
        cfg = type("C", (dict,), {"explicit": set(explicit)})(dict({"max_tokens": 8}, **(cfg or {})))
        b.cfg = K.cfg = cfg
        b.eng.max_ctx = 10 ** 6
        n = [0]

        def pick(*a):
            n[0] += 1
            return script(n[0] - 1)
        b._pick = pick
        got = ask(b, K, [1, 2, 3], **dict({"max_tokens": 6000}, **req))
        self.assertEqual(b.eng.rows, b.active_tokens)
        return got

    def test_a_reply_that_repeats_a_block_ends_with_length(self):
        for period in (1, 7, 300, 700):
            with self.subTest(period):
                got = self.reply(lambda i: (i % period) * 31 % 40 + (i % period) // 40 % 7)
                self.assertEqual(got["finish"], "length")
                self.assertLess(got["usage"]["completion_tokens"], max(1024, 4 * period) + 200)

    def test_a_reply_that_does_not_repeat_runs_to_its_end(self):
        rnd = np.random.RandomState(0).randint(0, 40, 6000)
        self.assertEqual(self.reply(lambda i: int(rnd[i]))["usage"]["completion_tokens"], 6000)

    def test_a_table_of_equal_rows_is_not_a_loop(self):
        rnd = np.random.RandomState(0).randint(0, 40, 6000)
        self.assertEqual(self.reply(lambda i: i % 8 if 500 <= i < 1400 else int(rnd[i]), max_tokens=3000)
                         ["usage"]["completion_tokens"], 3000)

    def test_repeat_stop_0_turns_it_off_and_a_builtin_default_does_not(self):
        off = self.reply(lambda i: 5, cfg={"repeat_stop": "0"}, explicit={"repeat_stop"}, max_tokens=3000)
        self.assertEqual(off["usage"]["completion_tokens"], 3000)
        on = self.reply(lambda i: 5, cfg={"repeat_stop": "0"}, max_tokens=3000)
        self.assertLess(on["usage"]["completion_tokens"], 1500)


class DecodeBlocks(unittest.TestCase):
    """B = 64: a reply that runs over block boundaries leaves a chain without holes"""
    B = 64

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        cap = lambda eng, b, B: {"rows": np.array(eng.rows[:(b + 1) * B], np.int32)}  # noqa: E731

        def restore(eng, chain, B):
            eng.rows = [int(x) for x in chain[-1]["rows"]]
            return len(eng.rows)
        for name, f in (("capture_block", cap), ("restore_blocks", restore)):
            p = mock.patch.object(CC, name, f)
            p.start()
            self.addCleanup(p.stop)
        self.b, self.K = backend(), kindi()
        self.b.blocks = CC.BlockStore(self.d.name, "f" * 16, self.B, 1 << 30, 1 << 30, log=lambda *a: None, min_free=0)

    def test_a_long_reply_is_stored_and_reused(self):
        P = list(range(1, 41)) * 3                                                    # 120 rows
        ask(self.b, self.K, P, max_tokens=300)
        turn = list(self.b.active_tokens)
        ids = turn + P
        ask(self.b, self.K, ids)                                                      # continues it
        n = len(self.b.blocks.longest(ids, len(ids) - 1))
        self.assertEqual(n, (len(ids) - 1) // self.B, "blocks behind a hole can never be restored")
        fresh = backend()
        fresh.blocks = self.b.blocks
        self.b.blocks.flush()
        got = ask(fresh, kindi(), ids)
        self.assertEqual(got["usage"]["prompt_tokens_details"]["cached_tokens"], n * self.B)
        self.assertEqual(got["content"], ask(backend(), kindi(), ids)["content"])

    def test_rows_decoded_under_another_route_mode_are_not_stored(self):
        ask(self.b, self.K, list(range(1, 41)), max_tokens=4)
        self.b.foreign_from = 45
        self.b.blocks.put = mock.Mock()
        self.b.mark_decode_mode = lambda n: None
        ask(self.b, self.K, list(self.b.active_tokens), max_tokens=100)
        self.b.blocks.put.assert_not_called()


class Store(unittest.TestCase):
    def store(self, d, ram=1 << 20, **kw):
        return CC.BlockStore(d, "a" * 16, 64, ram, 1 << 30, log=lambda *a: None, min_free=0, **kw)

    def test_a_failed_write_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as d:
            s = self.store(d)

            def bad(f, **kw):
                f.write(b"half")
                raise OSError("no space")
            with mock.patch.object(CC.np, "savez", bad):
                s.put("k1", {"a": np.zeros(4)}, parent=None)
                s.flush()
            self.assertEqual(os.listdir(s.dir), [])

    def test_no_ram_tier_still_leaves_the_disk_tier(self):
        with tempfile.TemporaryDirectory() as d:
            b = object.__new__(G.Inkling2Backend)
            b.eng = NS(slots=1, kv_format="f16", kv_caps=[8], n_slots=1)
            b.man, b.cfg, b.log, b.batch_slots, b.drafter = {"model_path": None}, {}, lambda *a: None, 1, None
            b.blocks, b.cache_on = None, True
            with mock.patch.dict(os.environ, {"INK2_CONV_DIR": d, "INK2_CONV_RAM_MB": "0", "INK2_CONV_DISK_MB": "64"}):
                b._init_block_cache({"conv_block": 64})
            self.assertIsNotNone(b.blocks, "a RAM limit of 0 turned the disk tier off too")
            self.assertEqual(b.blocks.ram_limit, 0)
            b.blocks.put("k1", {"a": np.zeros(4)}, parent=None)
            b.blocks.flush()
            self.assertIn("k1", b.blocks.disk)


class ParkingFollowsFreeMemory(unittest.TestCase):
    def parked(self, avail_mb, cfg=None):
        b = backend()
        b.park_max, b.prefix_min, b.cfg = 3, 1, cfg or {}
        b.active_tokens = [1, 2, 3]
        b.eng.snapshot = lambda: {"rows": [1, 2, 3], "nbytes": 1 << 30}
        b.cache_budget = 12 << 30
        with mock.patch.object(CC, "mem_available_mb", lambda *a: avail_mb):
            b._park_active()
        return len(b.parked)

    def test_a_conversation_is_parked_only_while_memory_is_left_for_the_host(self):
        self.assertEqual((self.parked(30000), self.parked(3000)), (1, 0))


class RamCapReadErrors(unittest.TestCase):
    def test_a_failed_read_fails_the_request_and_the_next_one_is_clean(self):
        b, K = backend(), kindi()
        calls = []

        def recover():
            calls.append("recover")
            b.eng.hostcap.err = None
        b.eng.hostcap = NS(err=None, recover=recover)
        b.eng.slot_reset = lambda: calls.append("slots")
        real, n = b.eng.replay, [0]

        def replay(tok):
            n[0] += 1
            if n[0] == 2:
                b.eng.hostcap.err = "Traceback\nOSError: [Errno 5] Input/output error"
            return real(tok)
        b.eng.replay = replay
        with self.assertRaisesRegex(RuntimeError, "Input/output error"):
            ask(b, K, [1, 2, 3], max_tokens=8)
        self.assertEqual(calls, ["recover", "slots"])
        self.assertEqual(ask(b, K, [1, 2, 3])["content"], ask(backend(), kindi(), [1, 2, 3])["content"])

    def test_recover_forgets_the_experts_that_were_not_read(self):
        h = object.__new__(HC.HostCap)
        h.lock, h.err = threading.RLock(), "x"
        bad, good = [__import__("concurrent.futures").futures.Future() for _ in range(2)]
        bad.set_exception(OSError("io")); good.set_result(None)
        h.ent_key, h.ent_fut, h.ent_touch = [(0, 3), (0, 4), None], [[good, bad], [good], None], [9, 9, 0]
        h.key_ent = {(0, 3): 0, (0, 4): 1}
        h.hg, h.hd = np.full((1, 8), -77), np.full((1, 8), -77)
        h.recover()
        self.assertIsNone(h.err)
        self.assertEqual((h.key_ent, h.ent_key), ({(0, 4): 1}, [None, (0, 4), None]))
        self.assertEqual((h.hg[0, 3], h.hd[0, 3], h.hg[0, 4]), (HC.SENT, HC.SENT, -77))


class BatchRequests(unittest.TestCase):
    def test_everything_a_batch_parses_is_checked_before_a_request_joins_one(self):
        ok = {"messages": [{"role": "user", "content": "hi"}], "_kindi_check": True}
        for bad in ({"seed": -1}, {"seed": "x"}, {"seed": 2 ** 40}, {"max_tokens": "many"}, {"max_tokens": [1]},
                    {"max_completion_tokens": {"a": 1}}, {"max_tokens": 1e999}, {"n": 2}, {"temperature": float("nan")}, {"stop": 5}):
            with self.subTest(bad), self.assertRaises(ValueError):
                list(backend().generate(kindi(), dict(ok, **bad)))
        self.assertEqual(list(backend().generate(kindi(), dict(ok, seed=1, max_tokens="12"))), [])


if __name__ == "__main__":
    unittest.main()
