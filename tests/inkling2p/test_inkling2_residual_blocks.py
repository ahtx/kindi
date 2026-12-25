"""Structural conformance of the engine's forward paths to the official Inkling2Loop model.

The official rule (``modeling_inkling2_loop.py``, every decoder layer: ``:861`` and
``:887-912``; the model forward keeps each boundary layer's input as a persistent block state
after the layer call)::

    block_residual = hidden_states                 # the visit's input
    pc = post_attention_convolution(attention(attention_input(block_states, hidden_states)))
    if layer_idx % n_layers_per_attn_res_block == 0:      # the visit starts a residual block
        block_states = cat([block_states, block_residual])  # its input becomes a block state ...
        residual = pc                                      # ... and is not added back
    else:
        residual = block_residual + pc
    hidden_states = mlp_input(block_states, residual)     # depth mix: blocks + ONE partial row
    hidden_states = post_mlp_convolution(mlp(...))
    return residual + hidden_states

Layer 0 has no attention residual (it reads the embedding), so the first block state is the
normed embedding.

Each forward path runs eagerly on NumPy with every kernel replaced by a tagged basis vector, so
the rows each depth mix reads are observed directly. Expected rows are computed from the rule
above, independently of the engine. Run: ``python3 -m unittest tests.test_inkling2_residual_blocks``.
"""
import unittest
from types import SimpleNamespace

import numpy as np

from kindi.inkling2p.engine import Engine, LoopState

VISITS, BLOCK = 48, 6
DIM = 4 + 2 * VISITS + 4                  # one basis vector per tagged quantity, plus spare rows
ATTN_Q, FFN_Q, OUTPUT_Q = 1.0, 2.0, 3.0    # query tags: attention mix, MLP mix, output mix
FFN_NORM = 0.5                           # the MoE's input norm (post_attention_layernorm)
FFN_CONV = 5.0                          # the taps of the convolution after the MoE (after
                                        # attention they are all 1)
MAX_MIX_ROWS = 9                          # res_attn_q0: 8 block states + the partial row


def rms_norm(x, norm, eps):
    """Inkling2LoopRMSNorm: x / sqrt(mean(x^2) + eps) * norm."""
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps) * norm


def as_float16(x):
    return np.asarray(x, np.float16).astype(np.float64)     # where the engine's kernels round


def message_gate(weights, h, m, eps, round16=as_float16):
    """Inkling2LoopMessageGate (``modeling_inkling2_loop.py``, :79-96), on NumPy arrays::

        gate_hidden_states = down_proj(cat([norm(hidden_states), norm(message)]))
        return (1 - tanh(forget_gate_proj(gate_hidden_states))) * hidden_states \
               + tanh(message_gate_proj(gate_hidden_states)) * message

    ``round16`` is applied where the engine's kernels and NumPy path read FP16 (weights, the
    normed inputs, the rank-64 state). ``weights``: ``down`` (64, 2d), ``forget`` and ``gain`` (d, 64).
    """
    norm = lambda x: x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)       # noqa: E731
    gh = round16(round16(weights["down"]) @ np.concatenate([round16(norm(h)), round16(norm(m))], -1))
    forget = np.tanh(round16(weights["forget"]) @ gh)
    gain = np.tanh(round16(weights["gain"]) @ gh)
    return (1 - forget) * h + gain * m


def normed_embedding(raw):
    """The first block state of an embedding row: its RMS norm (the harness's norm weight is 1)."""
    return rms_norm(np.asarray(raw, np.float32), np.float32(1.0), 1e-6).astype(np.float64)


def unit(i):
    v = np.zeros(DIM, np.float32)
    v[i] = 1.0
    return v


EMBED = unit(0)
OTHER = unit(DIM - 1)                     # a second slot's embedding, so slots cannot be confused
ATTN = [unit(1 + 2 * il) for il in range(VISITS)]     # what the attention + its conv produce
MOE = [unit(2 + 2 * il) for il in range(VISITS)]      # what the MoE + its conv produce


CORE_START, CORE_VISITS, PASSES = 6, 12, 3    # loop.core_start, core_end - core_start, loop_num_passes
RESTARTS = tuple(CORE_START + k * CORE_VISITS for k in range(1, PASSES))
PRELUDE_BLOCKS = sum(1 for il in range(CORE_START) if il % BLOCK == 0)     # the embedding
LATER_PASSES = tuple(range(CORE_START + CORE_VISITS, CORE_START + PASSES * CORE_VISITS))
CORE = range(CORE_START, CORE_START + CORE_VISITS)         # the stored core blocks
MSG_TAG = 6.0                             # the tag of the four message queries (the mix reads the first)
MESSAGE_Q = np.full((4, DIM), MSG_TAG, np.float32)


def stored(il):
    """``LoopPlan.logical_to_stored`` for this layout: prefix, (core x passes), suffix."""
    if il < CORE_START:
        return il
    if il in LATER_PASSES or il < CORE_START + CORE_VISITS:
        return CORE_START + (il - CORE_START) % CORE_VISITS
    return CORE_START + CORE_VISITS + il - (CORE_START + PASSES * CORE_VISITS)


def official(first, scale=1.0):
    """The official rule, run by hand.

    Returns ``(rows each depth mix reads per visit, the output mix's rows, message stacks)``.
    ``first`` is the normed embedding, the visit-0 input. ``scale`` multiplies what the kernels
    produce (multi-row paths give their rows scaled copies of the tagged vectors). The output
    mix reads the block states after the last visit plus the final residual stream. After the
    prelude (the visits before the core) each later pass restarts from the prelude's final
    stream and block states; its messages are read from the block states the pass before
    appended beyond their first, plus that pass's final stream.
    """
    h, blocks, mixes, messages = first, [], [], {}
    prelude = stack = None
    for il in range(VISITS):
        if il == CORE_START:                            # the prelude has just ended
            prelude = (h, list(blocks))
        if il in RESTARTS:
            stack = (tuple(blocks[PRELUDE_BLOCKS + 1:]), h)
            h, blocks = prelude[0], list(prelude[1])
        if il in LATER_PASSES:
            messages[il] = stack
        entry = h
        attention_rows = None if il == 0 else tuple(blocks) + (entry,)
        if il % BLOCK == 0:
            blocks = blocks + [entry]
            residual = scale * ATTN[il]
        else:
            residual = entry + scale * ATTN[il]
        mixes.append((attention_rows, tuple(blocks) + (residual,)))
        h = residual + scale * MOE[il]
    return mixes, tuple(blocks) + (h,), messages


def depth_mix(stack, queries, eps):
    """Inkling2LoopBlockAttentionResidual on raw rows: per query, softmax over
    ``query . RMS-normalised row * d^-0.5``, then the weighted sum of the normalised rows."""
    stack = np.asarray(stack, np.float64)
    normed = stack / np.sqrt((stack * stack).mean(-1, keepdims=True) + eps)
    scores = np.asarray(queries, np.float64).reshape(-1, stack.shape[1]) @ normed.T
    scores /= np.sqrt(stack.shape[1])
    p = np.exp(scores - scores.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return p @ normed


class ForwardPaths:
    """Harness: every forward path kindi ships, run eagerly with kernel doubles.

    Single-token graph, two-slot graph and eager decode. A visit runs its
    attention-input mixes, then its MLP-input mix, so a mix belongs to the visit whose MLP mixes
    have not all run yet. A depth mix answers each of its queries with ``1, 2, …`` times the
    sum of the rows it reads. Row ``j`` of a multi-row path and slot ``j`` of the two-slot path
    get ``(j + 1)`` times the tagged vectors, and slot 1 its own embedding, so a mix that reads
    the wrong row or slot cannot pass.
    """

    KINDS = {ATTN_Q: "attention", FFN_Q: "mlp", OUTPUT_Q: "output", MSG_TAG: "message"}   # tag -> mix kind

    def engine(self, slots=1, embeddings=(EMBED,)):
        e = object.__new__(Engine)
        e.xp = np
        e.eps = 1e-6
        e.s = SimpleNamespace(n_logical=VISITS, n_embd=DIM,
                              loop=SimpleNamespace(logical_to_stored=stored, core_start=CORE_START,
                                                   core_end=CORE_START + CORE_VISITS, n_loops=PASSES))
        e.loop_state = LoopState(e.s.loop)
        e.W = [{"attn_res_q": np.full(DIM, ATTN_Q, np.float32),
                "ffn_res_q": np.full(DIM, FFN_Q, np.float32),
                "attn_post_conv": np.ones(DIM, np.float32),
                "ffn_post_conv": np.full(DIM, FFN_CONV, np.float32),      # the MoE's own convolution
                "ffn_norm": np.full(DIM, FFN_NORM, np.float32)}] * 24     # one dict, all blocks
        e.LOOP = {ib: {"msg_query": MESSAGE_Q} for ib in CORE}
        e.output_res_q = np.full(DIM, OUTPUT_Q, np.float32)
        e.emb_norm = e.out_norm = np.ones(DIM, np.float32)
        e.emb_q8 = e.out_w_q8 = e.tok_dev = e.toks_dev = e.btoks_dev = np.zeros(1, np.int32)
        e._skip = {}
        e.pos = 0
        e.dspark_taps = np.zeros((4, DIM), np.float32)
        for key in ("pconv", "mconv", "bpconv", "bmconv"):
            setattr(e, key, [np.zeros((3, DIM), np.float32) for _ in range(VISITS)])
        self.slots, self.mixes, self.tag, self.embeddings = slots, [], [-1], embeddings
        self.attn_ins = []                           # (visit, [query, key, value] inputs)
        e._res_attn = lambda rows, partial, q: self.mix(list(rows) + [partial], q, None)
        e._res_attn_batch = self.res_attn_batch

        def messages_batch(stacks, hidden, ib, B):      # as the engine's, one mix per slot
            out = np.empty((4, B, DIM), np.float32)
            for slot in range(B):
                out[:, slot] = self.mix(stacks[slot] + [hidden[slot]], e.LOOP[ib]["msg_query"], slot)
            return out

        e._messages_batch = messages_batch
        e.attention_fixed = e.attention_fixed3 = e.attention = e.attention_batch = self.attend
        e._kembed = e._kembed_b = lambda *args, **kwargs: None
        e.embed = lambda token: embeddings[0][None, :]
        e._dwconv = lambda state, w, x: (x, state)
        e._dwconv_batch = lambda state, w, x, B: x
        e._gate_merge = lambda h, m, ib, stream: h + m          # a blend that keeps the message
        e._gate_merge_batch = lambda H, M, ib, stream, B: H + M
        self.moe_ins = []                           # (visit, slot or None, input rows) per MoE call

        def moe(ib, x):
            self.moe_ins.append((self.visit - 1, None, np.array(x, np.float64)))
            return MOE[self.tag[0]]

        def moe_batch(ib, H):
            for slot in range(H.shape[0]):
                self.moe_ins.append((self.visit - 1, slot, np.array(H[slot], np.float64)))
            return self.scaled(MOE[self.tag[0]], H.shape[0])

        e.moe, e.moe_batch = moe, moe_batch
        e._rms_k = lambda x, norm: rms_norm(x, norm, e.eps)
        e._q8_gemv = lambda w, x, y, out_n, in_n, k=1: y.__setitem__(Ellipsis, 0)
        return e

    def scaled(self, vector, rows):
        """One row: the vector itself; several: row ``j`` gets ``(j + 1)`` times it."""
        return vector if rows == 1 else np.stack([(j + 1) * vector for j in range(rows)])

    def attend(self, *args, **kwargs):
        """The attention kernel: opens a visit, notes the query, key and value inputs it is
        given (``None``: a stream shares the query's), returns that visit's tagged vectors."""
        self.tag[0] += 1
        q = args[1]
        k = kwargs.get("k_in", args[2] if len(args) > 2 else None)
        v = kwargs.get("v_in", args[3] if len(args) > 3 else None)
        self.attn_ins.append((self.tag[0], [None if x is None else np.array(x, np.float64) for x in (q, k, v)]))
        return self.scaled(ATTN[self.tag[0]], self.rows)

    @property
    def visit(self):
        """The visit being run (its attention-input mixes come before its MLP-input mix)."""
        return sum(k == "mlp" for _, k, _, _ in self.mixes) // self.slots

    def res_attn_batch(self, buf, slot, q, n):
        """As the engine's per-slot mix: a stack of queries gets a row each, one query its bare row."""
        q = np.asarray(q)
        out = self.mix([buf[slot, i] for i in range(n)], q, slot)
        return out[0] if q.ndim == 1 else out

    def mix(self, rows, q, slot=None):
        """A depth mix: record which rows it reads; answer each query (rows are copied)."""
        q = np.asarray(q)
        queries = q if q.ndim == 2 else q[None, :]
        kind = self.KINDS[float(queries[0, 0])]
        rows = [np.array(r, np.float64) for r in rows]
        self.mixes.append((VISITS if kind == "output" else self.visit, kind, rows, slot))
        total = np.sum(np.stack(rows), axis=0)
        return np.stack([(i + 1) * total for i in range(len(queries))])

    def single(self, raw=EMBED):
        """``raw``: the embedding row before its norm (the path applies it)."""
        self.rows, e = 1, self.engine()
        self.embeddings = (normed_embedding(raw),)
        e.emb_row_buf = np.array(raw, np.float32)
        e.pos_dev = np.zeros(1, np.int32)
        e.logits_buf = np.zeros(DIM, np.float32)
        e._graph_body()
        return e


    def two_slot(self, raw=(EMBED, OTHER)):
        B = self.slots = self.rows = 2
        e = self.engine(slots=B, embeddings=tuple(normed_embedding(r) for r in raw))
        e.bemb_buf = np.stack(raw).astype(np.float32)
        e.blogits_buf = np.zeros((B, DIM), np.float32)
        e._graph_body_batch(B)
        return e

    def eager(self):
        self.rows = 1
        e = self.engine()
        e._out_w_cpu = np.eye(DIM, dtype=np.float32)   # the eager head projects through it
        e.logits = e.decode(7)
        return e

    def assert_rows(self, actual, rows, what):
        self.assertLessEqual(len(actual), MAX_MIX_ROWS,
                             "%s reads %d rows; the depth-mix kernel holds at most %d"
                             % (what, len(actual), MAX_MIX_ROWS))
        self.assertEqual(len(actual), len(rows), "%s reads %d rows, officially %d"
                         % (what, len(actual), len(rows)))
        for n, (a, b) in enumerate(zip(actual, rows)):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6, err_msg="%s row %d" % (what, n))

    def assert_follows_the_block_rule(self):
        """Each path's mixes must equal the official ones for its routed row (row 0, slot by slot)."""
        scales = {0: 1.0}
        if self.slots == 2:
            scales = {0: 1.0, 1: 2.0}
        want = {slot: official(first, scales[slot])[0] for slot, first in enumerate(self.embeddings)}
        ran = set((il, kind) for il, kind, _, _ in self.mixes)
        expected = set((il, kind) for il, (a, m) in enumerate(want[0])
                       for kind in (["attention"] if a is not None else []) + ["mlp"])
        self.assertTrue(expected <= ran, "depth mixes missing: %s" % sorted(expected - ran))
        for il in range(VISITS):
            for kind in ("attention", "mlp"):
                if want[0][il][0 if kind == "attention" else 1] is None:
                    continue
                for visit, k, actual, slot in self.mixes:
                    if visit == il and k == kind:
                        rows = want[slot or 0][il][0 if kind == "attention" else 1]
                        self.assert_rows(actual, rows, "visit %d %s mix%s"
                                         % (il, kind, "" if slot is None else " slot %d" % slot))


class BlockRule(ForwardPaths, unittest.TestCase):
    """A block's first visit stores its input as a block state and does not add it back."""

    def test_single_token_graph_follows_the_block_rule(self):
        self.single()
        self.assert_follows_the_block_rule()


    def test_two_slot_graph_follows_the_block_rule(self):
        self.two_slot()
        self.assert_follows_the_block_rule()

    def test_eager_decode_follows_the_block_rule(self):
        self.eager()
        self.assert_follows_the_block_rule()


if __name__ == "__main__":
    unittest.main()
