"""Attention is fed the right query, key and value inputs, normed, on every visit.

Full-attention visits read three depth mixes: separate query, key and value inputs.

Official (``modeling_inkling2_loop.py``, ``Inkling2LoopFullDecoderLayer``)::

    self.attention_input = Inkling2LoopBlockAttentionResidual(config, num_queries=3) if layer_idx > 0 else None
    ...
    query_hidden_states, key_hidden_states, value_hidden_states = self.attention_input(block_states, hidden_states)

Sliding visits have one query, so their three inputs coincide, and visit 0 reads the embedding.
Stored layers 5, 11, 17 and 23 are full attention. Harness and expected rows:
``test_inkling2_residual_blocks``; its depth mix answers each query with ``1, 2, …`` times the
row sum, so the three streams are tellable apart. These tests check routing; the mix's
arithmetic is checked on the P4 (``test_depth_mix_answers_every_query``) and for the NumPy
branch below.
"""
import unittest
from types import SimpleNamespace

import numpy as np

from kindi.inkling2p.engine import Engine

from tests.inkling2p.test_inkling2_residual_blocks import (
    ATTN_Q, DIM, EMBED, VISITS, ForwardPaths, official, rms_norm)

KEY_MIX_Q, VALUE_MIX_Q = 4.0, 5.0     # query tags of a full-attention layer's key and value mixes
FULL_ATTENTION_STORED = (5, 11, 17, 23)


def expected_inputs(first, scale):
    """What attention receives at each visit, (query, key, value), per the official model, with
    the harness's message gate (input + the stream's message) in the later passes."""
    out = []
    mixes, _, messages = official(first, scale)
    for il, (rows, _) in enumerate(mixes):
        if rows is None:                               # visit 0 has no attention residual
            out.append((first, first, first))
            continue
        answer = np.sum(np.stack(rows), axis=0)
        streams = (answer, 2 * answer, 3 * answer) if il % 6 == 5 else (answer,) * 3
        if il in messages:
            total = np.sum(np.stack(list(messages[il][0]) + [messages[il][1]]), axis=0)
            streams = tuple(s + (j + 1) * total for j, s in enumerate(streams))
        out.append(streams)
    return out


class AttentionStreams(ForwardPaths, unittest.TestCase):
    def engine(self, slots=1, embeddings=(EMBED,)):
        e = super().engine(slots, embeddings)
        three = np.stack([np.full(DIM, t, np.float32) for t in (ATTN_Q, KEY_MIX_Q, VALUE_MIX_Q)])
        for ib in FULL_ATTENTION_STORED:
            e.W[ib] = dict(e.W[ib], attn_res_q=three)
        self.attention_inputs = []
        for name in ("attention_fixed", "attention_fixed3", "attention", "attention_batch"):
            inner = getattr(e, name)

            def recording(*args, _inner=inner, **kwargs):      # None: the stream shares the query's
                out = _inner(*args, **kwargs)
                k_in = kwargs["k_in"] if "k_in" in kwargs else (args[2] if len(args) > 2 else None)
                v_in = kwargs["v_in"] if "v_in" in kwargs else (args[3] if len(args) > 3 else None)
                self.attention_inputs.append((self.tag[0], np.array(args[1], np.float64), k_in, v_in))
                return out

            setattr(e, name, recording)
        return e

    def assert_attention_inputs(self, expected):
        """``expected``: per row or slot, what attention receives at each visit."""
        self.assertEqual(len(self.attention_inputs), VISITS)
        for il, q_in, k_in, v_in in self.attention_inputs:
            for row, per_visit in enumerate(expected):
                pick = lambda x: x[row] if x.ndim == 2 else x      # noqa: E731  one row of a 2-D input
                q = pick(q_in)
                k, v = (q if x is None else pick(x) for x in (k_in, v_in))
                for name, got, want in zip(("query", "key", "value"), (q, k, v), per_visit[il]):
                    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6,
                                               err_msg="visit %d row %d %s input" % (il, row, name))

    def test_single_token_graph_feeds_attention_three_streams(self):
        self.single()
        self.assert_attention_inputs([expected_inputs(self.embeddings[0], 1.0)])


    def test_two_slot_graph_feeds_attention_three_streams_per_slot(self):
        self.two_slot()
        self.assert_attention_inputs([expected_inputs(self.embeddings[0], 1.0),
                                      expected_inputs(self.embeddings[1], 2.0)])

    def test_eager_decode_feeds_attention_three_streams(self):
        self.eager()
        self.assert_attention_inputs([expected_inputs(self.embeddings[0], 1.0)])


class DepthMixOnNumPy(unittest.TestCase):
    """The NumPy branch of ``_res_attn`` (``xp is np``) answers each query.

    The branch scores in FP16, so the check mirrors its casts; with the score kernel doubled
    it shows the per-query routing, not the kernel's arithmetic.
    """

    def test_every_query_gets_its_own_answer(self):
        rng = np.random.default_rng(11)
        e = object.__new__(Engine)
        e.xp, e.eps, e.s = np, 1e-6, SimpleNamespace(n_embd=64)
        rows = rng.normal(size=(5, 64)).astype(np.float32)
        q = rng.normal(size=(3, 64)).astype(np.float32)
        e._gemv = lambda w, x16, out_n: w.astype(np.float64) @ x16.astype(np.float64)
        out = e._res_attn([r for r in rows[:4]], rows[4], q)
        self.assertEqual(out.shape, (3, 64))

        def fp16(x):
            return np.asarray(x, np.float16).astype(np.float64)       # as the branch casts

        stack = rows.astype(np.float64)
        normed = stack / np.sqrt((stack * stack).mean(-1, keepdims=True) + e.eps)
        for j in range(3):
            scores = fp16(normed) @ fp16(q[j]) / np.sqrt(64)
            p = np.exp(scores - scores.max())
            p /= p.sum()
            np.testing.assert_allclose(out[j], p @ normed, rtol=1e-4, atol=1e-7)
        self.assertEqual(e._res_attn([r for r in rows[:4]], rows[4], q[0]).shape, (1, 64))


class StreamNorms(unittest.TestCase):
    """The attention helpers' first step (``Engine._attn_streams``), official
    ``Inkling2LoopDecoderLayer.forward`` (about lines 966-972)::

        if messages is None:
            query_hidden_states = key_hidden_states = value_hidden_states = self.input_layernorm(hidden_states)
        else:
            query_hidden_states = self.input_layernorm(self.q_message_gate(hidden_states, query_message))
            key_hidden_states = self.input_layernorm(self.k_message_gate(hidden_states, key_message))
            value_hidden_states = self.input_layernorm(self.v_message_gate(hidden_states, value_message))

    A sliding layer with messages therefore norms three different vectors with one norm; one
    without messages gets the same vector for all three. ``_rms_k`` is doubled by the official
    norm; every attention helper (eager, captured, two-slot) goes through this step."""

    def engine(self, d=8):
        rng = np.random.default_rng(3)
        e = object.__new__(Engine)
        e.xp, e.eps = np, 1e-6
        e.s = SimpleNamespace(loop=SimpleNamespace(logical_to_stored=lambda il: 0))
        e.W = [{"attn_norm": np.full(d, 2.0, np.float32),
                "attn_q_inp_norm": np.full(d, 0.5, np.float32),
                "attn_k_inp_norm": np.full(d, 4.0, np.float32),
                "attn_v_inp_norm": np.full(d, 8.0, np.float32)}]
        e._rms_k = lambda x, w: rms_norm(x, np.ones(d) if w is None else w, e.eps)
        return e, rng.normal(size=(3, d)).astype(np.float32)

    def test_sliding_layer_with_messages_norms_each_stream(self):
        e, (q, k, v) = self.engine()
        xq, xk, xv = e._attn_streams(4, q, k, v)
        for got, src in ((xq, q), (xk, k), (xv, v)):
            np.testing.assert_allclose(got, rms_norm(src, 2.0, e.eps), rtol=1e-5, atol=1e-6)
        self.assertFalse(np.allclose(xk, xq) or np.allclose(xv, xq), "the streams must not collapse")

    def test_sliding_layer_without_messages_shares_the_query_input(self):
        e, (q, _, _) = self.engine()
        xq, xk, xv = e._attn_streams(4, q)
        for got in (xq, xk, xv):
            np.testing.assert_allclose(got, rms_norm(q, 2.0, e.eps), rtol=1e-5, atol=1e-6)

    def test_full_attention_layer_norms_each_stream_its_own_way(self):
        e, (q, k, v) = self.engine()
        xq, xk, xv = e._attn_streams(5, q, k, v)
        for got, src, norm in ((xq, q, 0.5), (xk, k, 4.0), (xv, v, 8.0)):
            np.testing.assert_allclose(got, rms_norm(src, norm, e.eps), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
