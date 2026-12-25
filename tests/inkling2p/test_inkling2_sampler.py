"""Phase 8 red-green: the host sampler (Inkling2Backend._pick).

Equivalence: for the same RNG stream it returns exactly the tokens of the original
full-vocabulary implementation (frozen below) for greedy, temperature, top-k, top-p
and top-k+top-p. Speed: a top-p draw over the 201,024-row head used to argsort the whole
vocabulary (13.8 ms on the i7-8700, serial with the GPU every sampled token); it must be
at least 3x faster than that reference on flat and peaked logits. CPU-only.
"""
import time
import types
import unittest

import numpy as np

from kindi.inkling2p.gen import Inkling2Backend

V, ROWS = 200058, 201024


def _pick_ref(logits, temperature, top_p, top_k, rng):
    logits = logits[:V]
    if temperature <= 0.01:
        return int(np.argmax(logits))
    logits = logits.astype(np.float64) / temperature
    if top_k and 0 < top_k < logits.shape[0]:
        thr = np.partition(logits, -top_k)[-top_k]
        logits[logits < thr] = -1e30
    if 0.0 < top_p < 1.0:
        order = np.argsort(logits)[::-1]
        p = np.exp(logits[order] - logits[order[0]])
        p = p / p.sum()
        keep = int(np.searchsorted(np.cumsum(p), top_p)) + 1
        mask = np.ones_like(logits, bool)
        mask[order[:keep]] = False
        logits[mask] = -1e30
    p = np.exp(logits - logits.max())
    p = p / p.sum()
    return int(rng.choice(p.shape[0], p=p))


class Sampler(unittest.TestCase):
    def setUp(self):
        self.b = types.SimpleNamespace(vocab=range(V))
        self.pick = lambda *a: Inkling2Backend._pick(self.b, *a)

    def _logits(self, seed, scale):
        return (np.random.default_rng(seed).standard_normal(ROWS) * scale).astype(np.float32)

    def test_same_tokens_as_full_vocabulary_sampler(self):
        cases = [(0.0, 1.0, 0), (0.7, 1.0, 0), (0.7, 1.0, 40), (0.7, 0.95, 0), (1.0, 0.9, 50),
                 (0.6, 0.5, 0), (1.3, 0.99, 0)]
        for scale in (2.0, 6.0):                      # flat and peaked distributions
            lg = self._logits(int(scale), scale)
            for t, tp, tk in cases:
                r1, r2 = np.random.default_rng(11), np.random.default_rng(11)
                got = [self.pick(lg, t, tp, tk, r1) for _ in range(200)]
                want = [_pick_ref(lg, t, tp, tk, r2) for _ in range(200)]
                self.assertEqual(got, want, "t=%s top_p=%s top_k=%s scale=%s" % (t, tp, tk, scale))

    def test_padded_head_rows_are_never_sampled(self):
        lg = np.full(ROWS, -10.0, np.float32)
        lg[V:] = 50.0
        r = np.random.default_rng(0)
        self.assertTrue(all(self.pick(lg, 1.0, 0.95, 0, r) < V for _ in range(50)))

    def test_top_p_draw_is_at_least_3x_faster_than_full_sort(self):
        def ms(fn, lg):
            # best of 7 batches of 10 draws: a load spike inflates a batch, never shortens one
            r = np.random.default_rng(0)
            fn(lg, 0.7, 0.95, 0, r)
            best = float("inf")
            for _ in range(7):
                t0 = time.perf_counter()
                for _ in range(10):
                    fn(lg, 0.7, 0.95, 0, r)
                best = min(best, (time.perf_counter() - t0) / 10 * 1e3)
            return best
        for scale in (3.0, 6.0):                      # flat (16k candidates) and peaked (1k)
            lg = self._logits(1, scale)
            new, ref = ms(self.pick, lg), ms(_pick_ref, lg)
            self.assertLess(new * 3, ref, "scale %s: %.1f ms vs reference %.1f ms" % (scale, new, ref))


if __name__ == "__main__":
    unittest.main()
