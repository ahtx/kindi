"""The embedding's norm and the MoE's input, on every forward path.

Official (``modeling_inkling2_loop.py``)::

    class Inkling2LoopNormedEmbedding:                        # :1243-1246
        return self.embed_norm(super().forward(input_ids))
    hidden_states = self.mlp_message_gate(...)                                       # :993, later passes
    hidden_states = self.mlp(self.post_attention_layernorm(hidden_states).to(dtype))   # :908

So the first block state is ``rms_norm(embedding) * token_embd_norm``, and the experts, and the
router that reads the same vector, get ``rms_norm(mlp_input) * ffn_norm``, the message gate
inside the norm. The eager path gets the first from ``Engine.embed``; the captured graphs embed
on device and must apply the norm themselves.

Harness and expected rows: ``test_inkling2_residual_blocks``. The paths run on unit embedding
rows, whose RMS norm is not 1, and the harness's norm weight for the MoE is ``FFN_NORM``, so a
path that skipped either norm differs from the expected rows.
"""
import unittest
from types import SimpleNamespace

import numpy as np

from kindi.inkling2p.engine import Engine

from tests.inkling2p.test_inkling2_residual_blocks import (
    DIM, EMBED, FFN_NORM, LATER_PASSES, OTHER, VISITS, ForwardPaths, normed_embedding, rms_norm)

RAW = 4 * EMBED                                  # embedding rows before the norm
RAW2 = (4 * EMBED, 3 * OTHER)


class EmbeddingNorm(ForwardPaths, unittest.TestCase):
    def check_captured(self, raws):
        """Every mix reads the official rows for the normed embeddings, not the raw ones."""
        self.assert_follows_the_block_rule()
        first = [rows for visit, kind, rows, slot in self.mixes if visit == 0 and kind == "mlp"]
        for raw, rows in zip(raws, first):
            np.testing.assert_allclose(rows[0], normed_embedding(raw), rtol=1e-5, atol=1e-6)
            self.assertFalse(np.allclose(rows[0], raw), "the first block state is the raw embedding")

    def test_single_token_graph_norms_the_embedding(self):
        self.single(RAW)
        self.check_captured((RAW,))


    def test_two_slot_graph_norms_each_slots_embedding(self):
        self.two_slot(RAW2)
        self.check_captured(RAW2)

    def test_eager_embedding_applies_the_norm(self):
        """``Engine.embed`` on a Q8_0 table whose row is all 2.0: rms_norm(2.0 ...) * norm."""
        e = object.__new__(Engine)
        e.xp, e.eps = np, 1e-6
        n_embd = 72 * 32                                   # 72 Q8_0 blocks of 32 values
        e.s = SimpleNamespace(n_embd=n_embd)
        blocks = np.zeros((8 * 72, 34), np.uint8)          # 8 tokens; per block an FP16 scale, 32 quants
        blocks[:, :2] = np.array([2.0], np.float16).view(np.uint8)
        blocks[:, 2:] = 1
        e.emb_q8 = blocks
        e.emb_norm = np.full(n_embd, 0.25, np.float32)
        want = rms_norm(np.full((1, n_embd), 2.0), e.emb_norm, e.eps)
        np.testing.assert_allclose(e.embed(7), want, rtol=1e-5, atol=1e-6)
        self.assertFalse(np.allclose(e.embed(7), 0.5), "without the norm step the row would be 0.5")


class MoeInput(ForwardPaths, unittest.TestCase):
    def check(self):
        """Every MoE call reads ``rms_norm(MLP mix, then its message gate) * ffn_norm``. The
        harness's gate adds the message, so the norm's place, after the gate, is pinned."""
        self.assert_follows_the_block_rule()
        slots = (None,) if self.slots == 1 else tuple(range(self.slots))
        self.assertEqual(len(self.moe_ins), VISITS * self.slots)
        self.assertFalse(np.allclose(self.normed(0, slots[0]), np.sum(self.mix_rows(0, slots[0]), axis=0)),
                         "the norm must change the MoE's input")
        for il in range(VISITS):
            for slot in slots:
                np.testing.assert_allclose(self.normed(il, slot), self.want(il, slot),
                                           rtol=1e-5, atol=1e-6, err_msg="visit %d slot %s" % (il, slot))

    def mix_rows(self, il, slot):
        """The rows the MLP mix of visit ``il`` reads (one query, no message gate: it answers
        their sum)."""
        return [rows for visit, kind, rows, mix_slot in self.mixes
                if visit == il and kind == "mlp" and mix_slot == slot][0]

    def want(self, il, slot):
        """The MoE's input: the MLP mix, blended with its message in the later passes, then normed."""
        mlp = np.sum(self.mix_rows(il, slot), axis=0)
        if il in LATER_PASSES:
            message = [rows for visit, kind, rows, mix_slot in self.mixes
                       if visit == il and kind == "message" and mix_slot == slot][0]
            mlp = mlp + 4 * np.sum(message, axis=0)            # the MLP message: the mix's fourth answer
        return rms_norm(mlp, FFN_NORM, 1e-6)

    def normed(self, il, slot):
        """What the MoE of visit ``il`` read."""
        return [x for visit, mix_slot, x in self.moe_ins if visit == il and mix_slot == slot][0]

    def test_single_token_graph_norms_the_moe_input(self):
        self.single()
        self.check()

    def test_eager_decode_norms_the_moe_input(self):
        self.eager()
        self.check()

    def test_two_slot_graph_norms_the_moe_input_per_slot(self):
        self.two_slot()
        self.check()


if __name__ == "__main__":
    unittest.main()
