"""The drafter's block is always ``block_size`` rows, whatever the draft width ``k``.

In the reference (ninfer ``executor.cpp``, ``spark_pass``) ``b = d.block`` for every ``k``: the
anchor and ``b - 1`` mask rows go through the drafter's layers, every row attending over the
anchor's window and the whole block; the recurrent head then reads rows ``1..k``. So the block,
and therefore every draft, is the same for any ``k``: the drafts of ``propose(anchor, k)`` are
the first ``k`` drafts of ``propose(anchor, block_size - 1)``. The engine built ``k + 1`` rows,
so a narrower draft saw a smaller block (handoff finding D3).

Fixture: the synthetic drafter of ``test_inkling2_dspark`` (``block_size`` 4 there).
"""
import os
import tempfile
import unittest

import numpy as np

from kindi.inkling2p.dspark import DSparkDrafter

from tests.inkling2p.test_inkling2_dspark import (
    SyntheticTarget, make_fixture, oracle_propose, synthetic_weights)


class BlockWidth(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = make_fixture(self.tmp.name)
        self.weights = synthetic_weights()
        self.target = SyntheticTarget()
        self.taps = np.random.default_rng(45).normal(size=(3, 4, 8)).astype(np.float32)

    def tearDown(self):
        self.tmp.cleanup()

    def test_drafts_do_not_depend_on_the_draft_width(self):
        d = DSparkDrafter(self.path, self.target, max_context=16, weights=self.weights)
        try:
            block = d.config.block_size
            d.ingest(self.taps[:2])
            checkpoint = d.snapshot()
            widest = d.propose(3, block - 1)
            # The width itself, not only its independence of k: the oracle builds exactly the
            # fixture's four rows, so a block of block_size + 1 rows differs from it.
            tokens, confidence = oracle_propose(self.weights, self.target, self.taps[:2], 3, block - 1)
            np.testing.assert_array_equal(widest.tokens, tokens)
            np.testing.assert_allclose(widest.confidence, confidence, rtol=2e-6, atol=2e-6)
            for k in range(1, block - 1):
                d.restore(checkpoint)
                got = d.propose(3, k)
                np.testing.assert_array_equal(got.tokens, widest.tokens[:k],
                                              err_msg="k=%d: the block must have %d rows for any k" % (k, block))
                np.testing.assert_allclose(got.confidence, widest.confidence[:k], rtol=1e-6, atol=0)
        finally:
            d.close()


if __name__ == "__main__":
    unittest.main()
