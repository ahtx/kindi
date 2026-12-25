"""The drafter's size is known before it is loaded.

The target's VRAM planner sizes its slot arenas from the card's free memory before the drafter
exists. To reserve the drafter's bytes it needs them from the GGUF's header and the context
alone. The formulae here are what the drafter then allocates, checked against a drafter that has
allocated them.
"""
import os
import tempfile
import unittest

import numpy as np

from kindi.inkling2p.dspark import CONTEXT_HISTORY, DSparkDrafter, cache_capacities, state_bytes

from tests.inkling2p.test_inkling2_dspark import SyntheticTarget, make_fixture, synthetic_weights


class PlanBytes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = make_fixture(self.tmp.name)
        self.weights = synthetic_weights()
        self.target = SyntheticTarget()
        self.taps = np.random.default_rng(45).normal(size=(3, 4, 8)).astype(np.float32)

    def tearDown(self):
        self.tmp.cleanup()

    def test_planned_state_is_what_the_drafter_allocates(self):
        for max_context in (1, 16, 1000):
            d = DSparkDrafter(self.path, self.target, max_context=max_context, weights=self.weights)
            try:
                self.assertEqual(state_bytes(d.config, max_context), d.memory_usage()["state_bytes"],
                                 "max_context %d" % max_context)
            finally:
                d.close()

    def test_a_sliding_layer_keeps_a_ring_and_a_full_layer_the_context_and_a_block(self):
        d = DSparkDrafter(self.path, self.target, max_context=16, weights=self.weights)
        try:
            c = d.config
            ring = c.sliding_window + CONTEXT_HISTORY
            self.assertEqual(cache_capacities(c, 16), [ring if s else 16 + c.block_size for s in c.sliding_layers])
            self.assertEqual(cache_capacities(c, 1000), [ring if s else 1000 + c.block_size for s in c.sliding_layers])
        finally:
            d.close()

    def test_a_parked_copy_comes_back_exactly(self):
        """A turn's drafter rows are parked as a host copy and restored when the turn is resumed.
        Restored, the drafter proposes exactly what it proposed before other conversations ran."""
        d = DSparkDrafter(self.path, self.target, max_context=16, weights=self.weights)
        try:
            d.ingest(self.taps)
            parked = d.park()
            before = d.propose(5, d.config.block_size - 1)
            # other work in between, over the rows the parked turn read: another conversation's
            # rows at positions 0.., its own park and a block. A restore that brings back only the
            # position would propose from these rows.
            d.reset()
            d.ingest(self.taps[:2] * -1.0)
            d.park()
            d.propose(2, 1)
            d.restore(parked)
            self.assertEqual(d.position, len(self.taps))
            after = d.propose(5, d.config.block_size - 1)
            np.testing.assert_array_equal(after.tokens, before.tokens)
            np.testing.assert_array_equal(after.confidence, before.confidence)
        finally:
            d.close()


if __name__ == "__main__":
    unittest.main()
