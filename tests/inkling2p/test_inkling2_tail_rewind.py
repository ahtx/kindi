"""Follow-up turn whose history re-renders the previous reply: the previous PROMPT's state is resumed at token
granularity (rings + convs rewound, global rows kept), not rounded down to a 1024-token block restore.

GPU class: INK2_GPU_TESTS=1, pack ~/.kindi/pack-gsq (INK2_TEST_PACK), ctx 8192; one GPU class per process.
"""
import os
import shutil
import tempfile
import unittest

from tests.inkling2p import long_text

import numpy as np

PACK = os.environ.get("INK2_TEST_PACK", os.path.expanduser("~/.kindi/pack-gsq"))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class TailRewind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 8192}, log=lambda *a, **kw: None)
        cls.b = cls.K.nanbeige
        cls.d = tempfile.mkdtemp()
        text = long_text()
        cls.doc = text[:9000]

    @classmethod
    def tearDownClass(cls):
        import gc
        shutil.rmtree(cls.d, True)
        cls.K = cls.b = None
        gc.collect()

    # Noise band of two legitimate window schedules, from tools/tail_window_eval.py (6 misaligned 1275-row tails, KL to the replay-exact reference,
    # perf-results/tail_window_eval.json): per-scenario KL 0.004-0.023 for the split schedule, 0.0035-0.012 unsplit; unsplit minus split
    # ranged -0.013 .. +0.0001. KL_BAND (unsplit may be this much worse than split) is 50x the largest positive gap seen; KL_ABS is 2x the
    # largest per-scenario KL seen (a real bug, e.g. a wrong ring index, gives KL >= 0.2).
    KL_BAND = 0.005
    KL_ABS = 0.05

    @staticmethod
    def _lsm(x):
        x = np.asarray(x, np.float64)
        m = x.max(-1, keepdims=True)
        return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))

    @classmethod
    def _kl(cls, ref, x):
        r, g = cls._lsm(ref), cls._lsm(x)
        return float((np.exp(r) * (r - g)).sum(-1).mean())

    def ask(self, messages, n=6):
        """one request through the backend's public generate(); (cached tokens, prompt tokens, text, prep)"""
        req = {"messages": messages, "temperature": 0, "max_tokens": n}
        done = None
        for kind, payload in self.b.generate(self.K, req):
            if kind == "done":
                done = payload
        u = done["usage"]
        return (u["prompt_tokens_details"]["cached_tokens"], u["prompt_tokens"], done["content"] + done["reasoning"],
                done["timing"].get("prep"))

    def test_followup_with_rerendered_reply_reuses_the_whole_previous_prompt(self):
        from kindi.inkling2p.convcache import BlockStore, fingerprint
        b = self.b
        b.park_max = 0
        u1 = [{"role": "user", "content": self.doc + "\nSummarise in one line."}]
        u2 = u1 + [{"role": "assistant", "content": "Done: a short summary that is not what was generated."},
                   {"role": "user", "content": "And now the risks? " + "Consider the engine caches and kernels in detail. " * 12}]
        # reference: no cache of any kind, the second prompt read from row 0
        b.blocks, b.active_tokens, b.tail_ckpt = None, [], None
        ref = self.ask(u2)
        self.assertEqual(ref[0], 0)
        # block store as in the server (B=1024): the old path restores down to the last block boundary
        fp = fingerprint(b.eng, b.man.get("model_path"), 1024)
        b.blocks = BlockStore(self.d, fp, 1024, 1 << 30, 1 << 30, log=lambda *a: None, min_free=0)
        b.active_tokens, b.tail_ckpt = [], None
        first = self.ask(u1)
        p1 = first[1]
        self.assertGreater(p1, 2100)
        sizes, orig = [], b.eng.prefill_rows
        b.eng.prefill_rows = lambda toks, **kw: (sizes.append((len(toks), bool(kw.get("stage")))), orig(toks, **kw))[1]
        try:
            got = self.ask(u2)
        finally:
            del b.eng.prefill_rows
        # (windows end on block boundaries, so a tail that crosses one is two windows)
        self.assertLessEqual(len(sizes), 2, "a tail of %d rows is staged windows of up to 512 rows, not 64-row windows "
                             "streaming the experts: %s" % (got[1] - got[0], sizes))
        self.assertTrue(all(st for _, st in sizes), sizes)
        self.assertEqual(got[0], p1, "the whole previous prompt (%d tokens), not %d" % (p1, p1 // 1024 * 1024))
        self.assertEqual(got[3]["path"], "rewind")
        # (not the text: the no-cache read has other window boundaries, so a near-tie word can differ. That the rewound state
        # is the right one is test_rewind_logits_are_bitwise_equal_to_continuing_the_state's to prove, bit for bit.)
        self.assertTrue(got[2])
        b.blocks = None
        b.active_tokens, b.tail_ckpt = [], None

    def _logits_probe(self):
        """wrap _prepare_prompt: the last-row logits (host float32) of every request, and every prefill window size"""
        b = self.b
        logits, sizes = [], []
        orig_pp, orig_rows = b._prepare_prompt, b.eng.prefill_rows
        def pp(ids):
            r = orig_pp(ids)
            logits.append(b.eng.xp.asnumpy(r[0]).astype(np.float32).copy())
            return r
        b._prepare_prompt = pp
        b.eng.prefill_rows = lambda toks, **kw: (sizes.append(len(toks)), orig_rows(toks, **kw))[1]
        def restore():
            del b._prepare_prompt
            del b.eng.prefill_rows
        return logits, sizes, restore

    def test_misaligned_tail_over_stored_blocks_is_not_split(self):
        """A rewound tail that starts off a block boundary: windows end on a boundary only where that block must still be captured.
        Cold (blocks absent) it splits at the boundary (>= 4 windows for ~1275 rows); with the blocks stored it runs unsplit
        (512-row windows). Not bitwise: see the assertion on the distance to the no-cache read; INK2_BLOCK_UNSPLIT=0 restores the split schedule."""
        from kindi.inkling2p.convcache import BlockStore, fingerprint
        b = self.b
        b.park_max = 0
        n = len(b.tok.encode(self.doc))                            # a first prompt that ends some 200 tokens before a boundary
        doc = b.tok.decode([int(i) for i in b.tok.encode(self.doc)][:n // 1024 * 1024 - 250])
        u1 = [{"role": "user", "content": doc + "\nSummarise in one line."}]
        u2 = u1 + [{"role": "assistant", "content": "Done: a short summary that is not what was generated."},
                   {"role": "user", "content": "And now the risks? " + "Consider the engine caches and kernels in detail. " * 130}]
        b.blocks, b.active_tokens, b.tail_ckpt = None, [], None
        lg_ref, sz_ref, undo = self._logits_probe()
        try:
            ref = self.ask(u2)
        finally:
            undo()
        fp = fingerprint(b.eng, b.man.get("model_path"), 1024)
        own = tempfile.mkdtemp(dir=self.d)                         # a store of its own: the other tests leave blocks of the same text
        b.blocks = BlockStore(own, fp, 1024, 1 << 30, 1 << 30, log=lambda *a: None, min_free=0)
        b.active_tokens, b.tail_ckpt = [], None
        p1 = self.ask(u1)[1]
        lg, sz_cold, undo = self._logits_probe()
        try:
            cold = self.ask(u2)                                    # rewind; the new blocks are captured at their boundaries
        finally:
            undo()
        b.blocks.flush()
        tail = cold[1] - cold[0]
        self.assertEqual(cold[3]["path"], "rewind")
        self.assertGreater(p1 % 1024, 0)
        self.assertGreater(tail, 1100)
        self.assertGreater(p1 + tail, (p1 // 1024 + 1) * 1024 + 1024, "the tail must cross at least two block boundaries")
        self.assertEqual(sum(sz_cold), tail)
        self.assertGreaterEqual(len(sz_cold), -(-tail // 512) + 1, "cold: a window ends on the first boundary: %s" % sz_cold)
        self.assertEqual(sz_cold[0], 1024 - p1 % 1024)
        b.active_tokens, b.tail_ckpt = [], None
        self.ask(u1)                                               # blocks path: re-reads u1 from the stored blocks, parks p1's tail checkpoint
        lg2, sz_warm, undo = self._logits_probe()
        try:
            warm = self.ask(u2)                                    # rewind again; every block of u2 is stored now
        finally:
            undo()
        self.assertEqual(warm[3]["path"], "rewind")
        self.assertEqual(sum(sz_warm), tail)
        self.assertEqual(len(sz_warm), -(-tail // 512), "warm: the stored boundaries do not split the windows: %s" % sz_warm)
        self.assertEqual(sz_warm[0], 512)
        print("\nWINDOWS cold %s warm %s | max|dlogit| warm-cold %g, ref-cold %g, ref-warm %g | text ref/cold/warm %r %r %r" % (
            sz_cold, sz_warm, np.abs(lg[0] - lg2[0]).max(), np.abs(lg_ref[0] - lg[0]).max(), np.abs(lg_ref[0] - lg2[0]).max(),
            ref[2], cold[2], warm[2]), flush=True)
        # Not bitwise (the output depends on where windows start). One sample is noisy (two legitimate schedules gave max|dlogit| 1.6 and
        # 3.8 on this prompt before the int8-dp4a / dense-sgemm defaults, 2.8 and 3.6 after, in the other order), so the one-sample check is
        # on the KL of the last row to the no-cache read and only rejects a clear regression: the unsplit read may be no farther than the
        # split one plus KL_BAND, and neither may be grossly off. This class runs the default (f16) KV; the schedule-vs-replay-reference
        # comparison over several tails with the production k8v4 numerics (int8 dp4a window attention) is tests/test_inkling2_tail_schedule.py.
        k_cold, k_warm = self._kl(lg_ref[0], lg[0]), self._kl(lg_ref[0], lg2[0])
        print("KL to the no-cache read: cold %.5f warm %.5f" % (k_cold, k_warm), flush=True)
        self.assertTrue(np.isfinite(lg2[0]).all())
        self.assertLess(k_warm, self.KL_ABS, "unsplit windows are off the no-cache read: KL %g (cold %g)" % (k_warm, k_cold))
        self.assertLessEqual(k_warm, k_cold + self.KL_BAND, "unsplit windows are farther from the no-cache read than the split ones: KL %g vs %g" % (k_warm, k_cold))
        b.blocks = None
        b.active_tokens, b.tail_ckpt = [], None

    def test_divergence_before_the_previous_prompt_end_does_not_rewind(self):
        b = self.b
        b.park_max = 0
        b.blocks, b.active_tokens, b.tail_ckpt = None, [], None
        u1 = [{"role": "user", "content": self.doc + "\nSummarise in one line."}]
        self.ask(u1)
        other = [{"role": "user", "content": self.doc + "\nList three risks."}]
        c, p, _, prep = self.ask(other)
        self.assertLess(c, p - 4)
        self.assertNotEqual(prep["path"], "rewind")
        b.active_tokens, b.tail_ckpt = [], None

    def _tail_run(self, tail, dec):
        """tail rows through prefill_rows windows (stage like the server for >= 48 rows) then teacher-forced replays;
        returns the last-row logits of every window and every decode row, as host float32."""
        e, out = self.b.eng, []
        i = 0
        while i < len(tail):
            w = min(512, len(tail) - i)
            e.prefill_rows([int(t) for t in tail[i:i + w]], taps=False, **({"stage": True} if len(tail) >= 48 else {}))
            out.append(e.xp.asnumpy(e.logits_buf).astype(np.float32).copy())
            i += w
        for t in dec:
            out.append(e.xp.asnumpy(e.replay(int(t))).astype(np.float32).copy())
        return out

    def _rewind_exact(self, tamper=None):
        from kindi.inkling2p.convcache import capture_tail, rewind_tail
        b = self.b
        b.park_max = 0
        b.blocks, b.active_tokens, b.tail_ckpt = None, [], None
        ids = [int(t) for t in b.tok.encode(self.doc)][:2400]
        self.assertGreater(len(ids), 2300)
        P = 2048
        b._prepare_prompt(ids[:P])
        ck = capture_tail(b.eng)
        self.assertEqual(ck["pos"], P)
        results = {}
        for tail_n in (64, 200):
            tail, dec = ids[P:P + tail_n], ids[P + tail_n:P + tail_n + 8]
            first = self._tail_run(tail, dec)           # continuing the state, no rewind
            if tamper:
                tamper(ck)
            self.assertEqual(rewind_tail(b.eng, ck), P)
            second = self._tail_run(tail, dec)          # same windows after the rewind
            results[tail_n] = [float(np.abs(x - y).max()) for x, y in zip(first, second)]
            for x, y in zip(first, second):
                self.assertTrue(np.array_equal(x, y))
            self.assertEqual(len(first), 1 + len(dec))
            ck2 = capture_tail(b.eng)                    # (state after run 2 must equal state after run 1's end)
            self.assertEqual(ck2["pos"], P + tail_n + len(dec))
            rewind_tail(b.eng, ck)
        b.active_tokens, b.tail_ckpt = [], None
        return results

    def test_rewind_logits_are_bitwise_equal_to_continuing_the_state(self):
        """every logits row after rewind_tail (tail window rows + decode rows) is bit-identical to the no-rewind run"""
        self._rewind_exact()

    def test_rewind_exactness_check_detects_a_corrupt_ring_entry(self):
        """mutation: one ring entry corrupted in the checkpoint must fail the exactness assertion (proves the check is live)"""
        def tamper(ck):
            k = next(k for k in ck["arr"] if k.startswith("rk"))
            a = ck["arr"][k]
            flat = a.reshape(-1).view(np.uint8)
            flat[flat.size // 2] ^= 0x40
        with self.assertRaises(AssertionError):
            self._rewind_exact(tamper)


if __name__ == "__main__":
    unittest.main()
