"""The drafter reads the target's residual stream entering its tap visits.

The DSpark drafter conditions on three taps of the target's hidden state and on the target's head
input. In the reference (ninfer's executor; handoff finding D1) the taps are the *inputs* of
visits 5, 23 and 41, that is the states after visits 4, 22 and 40; the last tap is what the
target's head reads, the output mix under the final norm (handoff D2).

The engine stored each tap after its visit and, before the exactness work, the raw final state
as the last tap. Harness and hand-run rule: ``test_inkling2_residual_blocks``. Speculation is
single-slot, so the two-slot graph keeps no taps.
"""
import unittest

import numpy as np

from tests.inkling2p.test_inkling2_residual_blocks import ForwardPaths, official, rms_norm

TAP_VISITS = (5, 23, 41)


class DrafterTaps(ForwardPaths, unittest.TestCase):
    def check(self, e):
        first = self.embeddings[0]
        mixes, output_rows, _ = official(first)
        for j, il in enumerate(TAP_VISITS):
            entering = mixes[il][0][-1]                       # the stream visit ``il`` reads
            np.testing.assert_allclose(e.dspark_taps[j], entering, rtol=1e-5, atol=1e-6,
                                       err_msg="tap %d is not the input of visit %d" % (j, il))
            self.assertFalse(np.allclose(e.dspark_taps[j], mixes[il][1][-1]),
                             "tap %d is the partial row inside visit %d, not its input" % (j, il))
        np.testing.assert_allclose(e.dspark_taps[3], rms_norm(np.sum(np.stack(output_rows), axis=0),
                                                              e.out_norm, e.eps),
                                   rtol=1e-5, atol=1e-6, err_msg="the last tap is the head's input")

    def test_single_token_graph(self):
        e = self.single()
        self.check(e)

    def test_eager_decode(self):
        e = self.eager()
        self.check(e)


if __name__ == "__main__":
    unittest.main()
