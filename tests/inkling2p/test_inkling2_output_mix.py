"""The head must read the output's block-attention residual, in every forward path.

Official (``modeling_inkling2_loop.py:1442``, after the last layer)::

    hidden_states = self.norm(self.final_input(block_states, hidden_states)[0])   # the head's input

``final_input`` is the depth mix over the block states plus the final residual stream with the
output query. The drafter's last tap is that same input (ninfer ``executor.cpp``: "the drafter's
last tap" is the output mix's FP32 rows). Harness and expected rows: ``test_inkling2_residual_blocks``.
"""
import unittest

import numpy as np

from tests.inkling2p.test_inkling2_residual_blocks import DIM, EMBED, ForwardPaths, official, rms_norm

SOFTCAP = 30.0


class OutputMix(ForwardPaths, unittest.TestCase):
    """Captured graphs hand the head ``out.astype(float16)`` through ``_q8_gemv``; eager decode
    projects through ``_out_w_cpu`` (the identity here) and soft-caps, so its logits are its input."""

    def engine(self, slots=1, embeddings=(EMBED,)):
        e = super().engine(slots, embeddings)
        e._out_w_cpu = np.eye(DIM, dtype=np.float32)
        e.head_inputs = []

        def head(w, x, y, out_n, in_n, k=1):
            e.head_inputs.append(np.array(x, np.float32))
            y[...] = 0
            return y

        e._q8_gemv = head
        return e

    def head_input(self, e, rows):
        """The head's input for an output mix over ``rows``: the mix's answer, RMS-normed."""
        return rms_norm(np.sum(np.stack(rows), axis=0), e.out_norm, e.eps)

    def assert_head_reads_the_output_mix(self, e, expected, head_kernel_calls):
        """``expected``: the output mix's rows for each row of the path, in order.

        Captured graphs call the head kernel once with all rows (``head_kernel_calls`` 1); eager
        decode projects in NumPy, so its head input is checked through its logits (0).
        """
        recorded = [rows for visit, kind, rows, slot in self.mixes if kind == "output"]
        self.assertEqual(len(recorded), len(expected), "the output mix must run once per row")
        for n, (actual, rows) in enumerate(zip(recorded, expected)):
            self.assert_rows(actual, rows, "output mix row %d" % n)
        want = [self.head_input(e, rows) for rows in expected]
        self.assertEqual(len(e.head_inputs), head_kernel_calls)
        if head_kernel_calls:
            self.assertEqual(np.atleast_2d(e.head_inputs[0]).shape[0], len(expected))
            for row, w in zip(np.atleast_2d(e.head_inputs[0]), want):
                np.testing.assert_allclose(row, w.astype(np.float16), rtol=3e-3, atol=1e-7)
        return want

    def test_single_token_graph_head_reads_the_output_mix(self):
        e = self.single()
        self.assert_follows_the_block_rule()
        (want,) = self.assert_head_reads_the_output_mix(e, [official(self.embeddings[0])[1]], 1)
        np.testing.assert_allclose(e.dspark_taps[3], want, rtol=1e-5)


    def test_two_slot_graph_head_reads_the_output_mix(self):
        e = self.two_slot()
        self.assert_follows_the_block_rule()
        expected = [official(self.embeddings[0])[1], official(self.embeddings[1], 2.0)[1]]
        self.assert_head_reads_the_output_mix(e, expected, 1)

    def test_eager_decode_head_reads_the_output_mix(self):
        e = self.eager()
        self.assert_follows_the_block_rule()
        (want,) = self.assert_head_reads_the_output_mix(e, [official(self.embeddings[0])[1]], 0)
        np.testing.assert_allclose(e.logits, SOFTCAP * np.tanh(want.astype(np.float16) / SOFTCAP),
                                   rtol=2e-3, atol=1e-9)   # the eager head rounds to FP16
        np.testing.assert_allclose(e.dspark_taps[3], want, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
