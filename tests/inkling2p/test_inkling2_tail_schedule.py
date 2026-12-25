"""Window schedules of a misaligned prefill tail with the PRODUCTION numerics (k8v4 KV: int8 dp4a window attention, fp32 sgemm dense),
against the replay-exact reference (64-row non-staged windows = bitwise replay).  tests/test_inkling2_tail_rewind.py runs the default f16 KV
(its greedy-text assertions are not stable under k8v4); this module is the same schedule question under the shipped numerics.

GPU class: INK2_GPU_TESTS=1, pack ~/.kindi/pack-gsq (INK2_TEST_PACK), ctx 8192; run with the server stopped.

Noise band of two legitimate window schedules, from tools/tail_window_eval.py (6 misaligned 1275-row tails, KL to the replay-exact reference,
perf-results/tail_window_eval.json): per-scenario KL 0.004-0.023 for the split schedule, 0.0035-0.012 unsplit; unsplit minus split ranged
-0.013 .. +0.0001. Measured here (k8v4, defaults, 3 tails of 640 rows, last row + 8 decode rows): split 0.0035 / 0.0064 / 0.0058, unsplit
0.0039 / 0.0076 / 0.0054.  KL_BAND (the unsplit mean may exceed the split mean by this much) is 50x the largest positive gap in the 6-tail eval;
KL_ABS is 2x the largest per-scenario KL there.  A real state bug (a wrong ring store index, mutation) gives KL 0.007-0.11 on these tails.
"""
import os
os.environ.setdefault("INK2_KV", "k8v4")
import unittest

from tests.inkling2p import long_text

import numpy as np

PACK = os.environ.get("INK2_TEST_PACK", os.path.expanduser("~/.kindi/pack-gsq"))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
KL_BAND = 0.005
KL_ABS = 0.05


def lsm(x):
    x = np.asarray(x, np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def kl(ref, x):
    r, g = lsm(ref), lsm(x)
    return float((np.exp(r) * (r - g)).sum(-1).mean())


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class TailSchedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 8192}, log=lambda *a, **kw: None)
        cls.b = cls.K.nanbeige

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.K = cls.b = None
        gc.collect()

    def test_unsplit_schedule_is_no_farther_from_the_replay_reference(self):
        """Window schedules for a misaligned tail, from one snapshot, against the replay-exact reference (64-row non-staged windows =
        bitwise replay): split (windows end on every 1024 boundary, the cold schedule) and unsplit (512-row windows, the warm one).
        KL to the reference of the last row + 8 teacher-forced decode rows (they read the KV/ring/conv state the schedule left),
        mean over 3 prefix lengths: unsplit no worse than split + KL_BAND, both under KL_ABS (see the band's derivation in the module docstring)."""
        b = self.b
        e = b.eng
        b.park_max = 0
        b.blocks, b.active_tokens, b.tail_ckpt = None, [], None
        ids = [int(t) for t in b.tok.encode(long_text()[:24000])]
        TAIL, ND = 640, 8
        self.assertGreater(len(ids), 2100 + TAIL + ND + 2)

        def sizes(P, kind):
            out, i = [], P
            while i < P + TAIL:
                w = min(64 if kind == "ref" else 512, P + TAIL - i)
                if kind == "split":
                    w = min(w, 1024 - i % 1024)
                out.append(w)
                i += w
            return out

        kls = {"split": [], "unsplit": []}
        for P in (1500, 1750, 1939):
            b._prepare_prompt(ids[:P])
            snap = e.snapshot()
            tail, dec = ids[P:P + TAIL], ids[P + TAIL:P + TAIL + ND]
            outs = {}
            for kind in ("ref", "split", "unsplit"):
                e.restore(snap)
                i = 0
                for w in sizes(P, kind):
                    e.prefill_rows(tail[i:i + w], taps=False, **({"stage": True} if kind != "ref" else {}))
                    i += w
                rows = [e.xp.asnumpy(e.logits_buf).astype(np.float32).copy()]
                rows += [e.xp.asnumpy(e.replay(t)).astype(np.float32).copy() for t in dec]
                outs[kind] = np.stack(rows)
                self.assertTrue(np.isfinite(outs[kind]).all())
            self.assertNotEqual(sizes(P, "split"), sizes(P, "unsplit"))
            for kind in kls:
                kls[kind].append(kl(outs["ref"], outs[kind]))
            print("P=%d split %s unsplit %s: KL to replay ref split %.5f unsplit %.5f" % (
                P, sizes(P, "split"), sizes(P, "unsplit"), kls["split"][-1], kls["unsplit"][-1]), flush=True)
            del snap
        ms, mu = float(np.mean(kls["split"])), float(np.mean(kls["unsplit"]))
        print("mean KL to replay ref: split %.5f unsplit %.5f" % (ms, mu), flush=True)
        self.assertLess(max(kls["split"] + kls["unsplit"]), KL_ABS, "a schedule is far from the replay reference: %s" % kls)
        self.assertLessEqual(mu, ms + KL_BAND, "unsplit windows are farther from the replay reference than the split ones: %g vs %g" % (mu, ms))
        b.active_tokens, b.tail_ckpt = [], None



if __name__ == "__main__":
    unittest.main()
