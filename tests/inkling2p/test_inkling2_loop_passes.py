"""Later passes over the core restart from the prelude and gate in learned-query messages.

Official (``modeling_inkling2_loop.py``, the text model's forward, about lines 1378-1410)::

    pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states   # after the prelude
    for loop_idx in range(1, loop_num_passes):
        previous_block_states = block_states[..., num_pre_loop_blocks + 1:, :]
        previous_hidden_states = hidden_states
        hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states
        for loop_layer_idx, decoder_layer in enumerate(self.layers[loop_start:loop_end]):
            messages = self.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
            ... decoder_layer(hidden_states, block_states, messages, ...)

``message_input`` is an ``Inkling2LoopMessageAttentionResidual`` (:145-175): four learned queries
per loop layer (the query, key, value and MLP messages) over the RMS-normalised stack of the
previous pass's block states and its final hidden state. A loop layer blends each message into
its corresponding input with a message gate (``Inkling2LoopMessageGate``, :79-96)::

    gate_hidden_states = down_proj(cat([norm(hidden_states), norm(message)]))
    forget_gate = tanh(forget_gate_proj(gate_hidden_states))
    message_gate = tanh(message_gate_proj(gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message

Layout from the config (loop.core_start=6, core_end=18, 3 passes): prelude = visits 0-5, pass 1
over the core = 6-17 (no messages), pass 2 = 18-29, pass 3 = 30-41, coda = 42-47. Harness and
expected rows: ``test_inkling2_residual_blocks``. The four message queries carry their own tags
and a depth mix answers each query row with ``1, 2, …`` times the sum of the rows it reads.
"""
import unittest
from types import SimpleNamespace

import numpy as np

from kindi.inkling2p.engine import Engine

from tests.inkling2p.test_inkling2_residual_blocks import (
    EMBED, ForwardPaths, LATER_PASSES, as_float16, message_gate, official, rms_norm)

STREAMS = ("attn", "k", "v", "mlp")        # the inputs the four messages are blended into
GATE_SCALE = {"attn": 1.0, "k": 10.0, "v": 100.0, "mlp": 1000.0}   # tells the blends apart


class LoopPasses(ForwardPaths, unittest.TestCase):
    def engine(self, slots=1, embeddings=(EMBED,)):
        e = super().engine(slots, embeddings)
        self.gates = []

        def visit_of(stream):                      # the MLP gate runs after its visit's MLP mix
            return self.visit - (stream == "mlp")

        def gate(h, m, ib, stream):                # h + scaled message; records the message
            self.gates.append((visit_of(stream), stream, None, np.array(m, np.float64)))
            return h + GATE_SCALE[stream] * m

        def gate_batch(H, M, ib, stream, B):
            for slot in range(B):
                self.gates.append((visit_of(stream), stream, slot, np.array(M[slot], np.float64)))
            return H + GATE_SCALE[stream] * M

        e._gate_merge, e._gate_merge_batch = gate, gate_batch
        return e

    def assert_restarts_and_reads_messages(self):
        self.assert_follows_the_block_rule()       # with the restart: block states return to the prelude's
        for slot, first in enumerate(self.embeddings):
            _, _, messages = official(first, 1.0 if slot == 0 else 2.0)
            self.assertEqual(tuple(sorted(messages)), LATER_PASSES)
            for il, (blocks, hidden) in messages.items():
                answer = np.sum(np.stack(blocks + (hidden,)), axis=0)
                want = {stream: (j + 1) * answer for j, stream in enumerate(STREAMS)}
                for visit, stream, gate_slot, got in self.gates:
                    if visit == il and gate_slot in (None, slot):
                                np.testing.assert_allclose(got, want[stream], rtol=1e-5, atol=1e-6,
                                               err_msg="visit %d %s message, slot %s"
                                                       % (il, stream, slot))
                mixes = [rows for visit, kind, rows, mix_slot in self.mixes
                         if visit == il and kind == "message" and mix_slot in (None, slot)]
                self.assertEqual(len(mixes), 1, "visit %d must retrieve its messages once" % il)
                self.assert_rows(mixes[0], blocks + (hidden,), "visit %d message mix" % il)
        self.assertEqual(sorted(set((visit, stream) for visit, stream, _, _ in self.gates)),
                         sorted((il, stream) for il in LATER_PASSES for stream in STREAMS))
        for slot in range(self.slots):
            self.assert_attention_reads_the_streams(None if self.slots == 1 else slot)

    def total(self, il, kind, slot):
        """What visit ``il``'s mix of that kind answers its first query: the sum of the rows it reads."""
        rows = [rows for visit, k, rows, mix_slot in self.mixes
                if visit == il and k == kind and mix_slot == slot]
        return np.sum(rows[0], axis=0)

    def assert_attention_reads_the_streams(self, slot):
        """Inkling2LoopDecoderLayer.forward: without messages one input serves query, key and
        value; with messages each stream is its own gated input, on sliding layers too."""
        for il, (q, k, v) in self.attn_ins:
            if il == 0:                                  # the raw embedding: no mix, no messages
                continue
            def pick(x):                 # None: the stream shares the query's input
                if x is None:
                    return None
                x = np.asarray(x, np.float64)
                return x[slot] if slot is not None else (x[0] if x.ndim == 2 else x)
            q, k, v = pick(q), pick(k), pick(v)
            attn = self.total(il, "attention", slot)     # every layer has one attention query here
            if il not in LATER_PASSES:
                np.testing.assert_allclose(q, attn, err_msg="visit %d query stream" % il)
                for got, name in ((k, "key"), (v, "value")):
                    if got is not None:
                        np.testing.assert_allclose(got, q, err_msg="visit %d %s stream" % (il, name))
                continue
            message = self.total(il, "message", slot)
            for j, (got, name) in enumerate(zip((q, k, v), STREAMS)):
                want = attn + GATE_SCALE[name] * (j + 1) * message
                self.assertIsNotNone(got, "visit %d %s stream is not fed" % (il, name))
                np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6,
                                           err_msg="visit %d %s stream, slot %s" % (il, name, slot))

    def test_single_token_graph_restarts_and_reads_messages(self):
        self.single()
        self.assert_restarts_and_reads_messages()


    def test_two_slot_graph_restarts_and_reads_messages_per_slot(self):
        self.two_slot()
        self.assert_restarts_and_reads_messages()

    def test_eager_decode_restarts_and_reads_messages(self):
        self.eager()
        self.assert_restarts_and_reads_messages()


class MessageGate(unittest.TestCase):
    def test_forget_gate_is_tanh(self):
        """The NumPy path of ``_gate_merge`` is the official gate: tanh on both gates."""
        rng = np.random.default_rng(5)
        d = 32
        e = object.__new__(Engine)
        e.xp, e.eps = np, 1e-6
        weights = {"down": rng.normal(size=(64, 2 * d)).astype(np.float32),
                   "forget": rng.normal(size=(d, 64)).astype(np.float32),
                   "gain": rng.normal(size=(d, 64)).astype(np.float32)}
        e.LOOP = {6: {"attn_" + k: v for k, v in weights.items()}}
        e._rms_k = lambda x, norm=None: rms_norm(x, 1.0, e.eps)     # the gate concatenates raw norms
        e._gemv = lambda w, x16, out_n: as_float16(w) @ np.asarray(x16, np.float64)
        h, m = (rng.normal(size=(2, d)) * 3).astype(np.float32)
        np.testing.assert_allclose(e._gate_merge(h, m, 6, "attn"), message_gate(weights, h, m, e.eps),
                                   rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
