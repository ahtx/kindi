"""CPU reference implementation of Inkling-2-Mini's fused DSpark drafter.

The artifact is the ``dflash`` GGUF exported by unsloth's ``--dspark`` path, not
an upstream Markov-head DFlash model.  Its graph is:

* four target taps (the residual stream entering visits 5, 23 and 41, i.e. the outputs of
  visits 4, 22 and 40, and the target's final-normed hidden), softmax mixtures and RMSNorm
  for each draft layer and the recurrent context;
* per-layer context K/V injection, followed by a non-causal [anchor, mask...]
  block through three SwiGLU transformer layers;
* a rank-R gated recurrent head whose latent corrects the target output head;
* a final tanh softcap and lowest-token-ID argmax.

Arrays use row-major ``(out, in)`` matrix shapes, unlike GGUF's fastest-first
``ne``.  Math is FP32 on NumPy.  ``xp`` is the sole array-module seam so a later
CUDA backend can keep this public API.  No approximate graph or fallback is
used.

Target integration supplies three things absent from the fused GGUF:
``target.embedding(token)`` (raw), ``target.embedding_norm``,
``target.rms_norm_eps``, and ``target.project(hidden)`` (raw, *unsoftcapped*
logits over ``unpadded_vocab_size`` rows).  The final tap passed to ``ingest``
is likewise the target's final-normed hidden consumed by its output head.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from ..gguf import GGUF
from .loader import Loader

F32, BF16, Q8_0 = 0, 30, 8
TARGET_VISITS = (5, 23, 41, 48)
CONTEXT_HISTORY = 32


@dataclass(frozen=True)
class DSparkConfig:
    hidden_size: int
    intermediate_size: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    block_size: int
    markov_rank: int
    sliding_window: int
    rope_theta: float
    rms_norm_eps: float
    softcap: float
    vocab_size: int
    unpadded_vocab_size: int
    target_visits: tuple[int, ...]
    sliding_layers: tuple[bool, ...]

    @property
    def n_taps(self) -> int:
        return len(self.target_visits)

    @classmethod
    def from_gguf(cls, g: GGUF) -> "DSparkConfig":
        kv = g.kv
        p = "dflash."

        def integer(name):
            value = kv.get(p + name)
            if type(value) is not int or value <= 0:
                raise ValueError("dflash.%s must be a positive integer" % name)
            return value

        def real(name):
            value = kv.get(p + name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("dflash.%s must be a positive finite number" % name)
            return float(value)

        if kv.get("general.architecture") != "dflash":
            raise ValueError("expected the fused Inkling-2-Mini dflash/dspark GGUF")
        for key, expected in (("sample_from_anchor", False),
                              ("has_confidence_head", False),
                              ("attention.causal", False)):
            if kv.get(p + key) is not expected:
                raise ValueError("dflash.%s must be %r for this fused drafter" % (key, expected))
        visits = kv.get(p + "target_layers")
        if visits != list(TARGET_VISITS):
            raise ValueError("dflash.target_layers must be [5, 23, 41, 48]")
        n_layers = integer("block_count")
        pattern = kv.get(p + "attention.sliding_window_pattern")
        if (not isinstance(pattern, list) or len(pattern) != n_layers
                or any(type(v) is not bool for v in pattern)):
            raise ValueError("dflash.attention.sliding_window_pattern must match block_count")
        h, d = integer("embedding_length"), integer("attention.key_length")
        heads, kv_heads = integer("attention.head_count"), integer("attention.head_count_kv")
        rank, width = integer("dspark.markov_rank"), integer("feed_forward_length")
        block, window = integer("block_size"), integer("attention.sliding_window")
        vocab, unpadded = integer("vocab_size"), integer("vocab_size_unpadded")
        if (heads % kv_heads or d % 2 or integer("attention.value_length") != d
                or integer("rope.dimension_count") != d or block < 2 or block > 8
                or unpadded > vocab):
            raise ValueError("inconsistent fused DSpark geometry")
        return cls(h, width, n_layers, heads, kv_heads, d, block, rank, window,
                   real("rope.freq_base"), real("attention.layer_norm_rms_epsilon"),
                   real("final_logit_softcapping"), vocab, unpadded,
                   TARGET_VISITS, tuple(pattern))


def tensor_inventory(c: DSparkConfig) -> dict[str, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Required tensors as ``GGUF ne -> logical array shape``.

    F32/BF16/Q8_0 are the only accepted storage types, exactly those decoded by
    the existing :class:`kindi.inkling2p.loader.Loader`.  Vectors are F32; the recurrent
    token embedding is BF16, as in ninfer's artifact contract.
    """
    h, w, r = c.hidden_size, c.intermediate_size, c.markov_rank
    q, kvd = c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim
    out = {
        "dspark_fuse.weight": ((c.n_taps, c.n_layers + 1), (c.n_layers + 1, c.n_taps)),
        "dspark_hidden_out.bias": ((h,), (h,)),
        "dspark_hidden_out.weight": ((r, h), (h, r)),
        "dspark_norm.weight": ((h,), (h,)),
        "joint_proj.bias": ((3 * r,), (3 * r,)),
        "joint_proj.weight": ((2 * r + 2 * h, 3 * r), (3 * r, 2 * r + 2 * h)),
        "markov_w1.weight": ((r, c.vocab_size), (c.vocab_size, r)),
        "mask_embd.weight": ((h,), (h,)),
        "output_norm.weight": ((h,), (h,)),
    }
    for b in range(c.n_layers):
        p = "blk.%d." % b
        out.update({
            p + "attn_k.weight": ((h, kvd), (kvd, h)),
            p + "attn_k_ctx.weight": ((h, kvd), (kvd, h)),
            p + "attn_k_ctx_norm.weight": ((c.head_dim,), (c.head_dim,)),
            p + "attn_k_norm.weight": ((c.head_dim,), (c.head_dim,)),
            p + "attn_norm.weight": ((h,), (h,)),
            p + "attn_output.weight": ((q, h), (h, q)),
            p + "attn_q.weight": ((h, q), (q, h)),
            p + "attn_q_norm.weight": ((c.head_dim,), (c.head_dim,)),
            p + "attn_v.weight": ((h, kvd), (kvd, h)),
            p + "attn_v_ctx.weight": ((h, kvd), (kvd, h)),
            p + "dflare_norm.weight": ((h,), (h,)),
            p + "ffn_down.weight": ((w, h), (h, w)),
            p + "ffn_gate.weight": ((h, w), (w, h)),
            p + "ffn_norm.weight": ((h,), (h,)),
            p + "ffn_up.weight": ((h, w), (w, h)),
        })
    return out


def validate_inventory(g: GGUF, c: DSparkConfig) -> dict[str, tuple[int, ...]]:
    """Validate metadata, every required tensor shape/type, and file bounds."""
    expected = tensor_inventory(c)
    where = {name: (ne, ty, off) for name, ne, ty, off in g.tensors}
    if len(where) != len(g.tensors):
        raise ValueError("duplicate tensor names in DSpark GGUF")
    file_size = os.path.getsize(g.path)
    for name, (ne, shape) in expected.items():
        if name not in where:
            raise ValueError("missing DSpark tensor %s" % name)
        got_ne, ty, off = where[name]
        if tuple(got_ne) != ne:
            raise ValueError("%s: GGUF shape %s, expected %s" % (name, got_ne, ne))
        n = math.prod(ne)
        if ty not in (F32, BF16, Q8_0) or (ty == Q8_0 and n % 32):
            raise ValueError("%s: unsupported storage type/geometry %d" % (name, ty))
        if name == "markov_w1.weight" and ty != BF16:
            raise ValueError("markov_w1.weight must be BF16")
        if len(shape) == 1 and ty != F32:
            raise ValueError("%s must be F32" % name)
        nbytes = 4 * n if ty == F32 else 2 * n if ty == BF16 else (n // 32) * 34
        if off + nbytes > file_size:
            raise ValueError("%s extends past the GGUF file" % name)
    return {name: shape for name, (_, shape) in expected.items()}


def _rms_norm(x, norm, eps, xp=np):
    inv = 1.0 / xp.sqrt(xp.mean(xp.square(x), axis=-1, keepdims=True) + eps)
    return x * inv * norm


def feature_mix(taps, fuse_row, norm, eps, xp=np):
    """``RMSNorm(sum_j softmax(fuse_row)_j taps_j) * norm`` (one token).

    ``DSparkDrafter.mix`` is this function: the reference vectors run through the method."""
    taps = xp.asarray(taps, dtype=xp.float32)
    fuse = xp.asarray(fuse_row, dtype=xp.float32)
    top = xp.max(fuse)
    weights = xp.exp(fuse - top)
    weights /= xp.sum(weights)
    return _rms_norm(xp.sum(taps * weights[:, None], axis=0), xp.asarray(norm, xp.float32), eps, xp)


def apply_rope(x, positions, theta, xp=np):
    """NeoX half rotation, FP64 angle reduction before FP32 sin/cos.

    ``x`` is ``[tokens, heads, head_dim]`` and ``positions`` is ``[tokens]``.
    Pair ``i`` joins dimensions ``i`` and ``i + head_dim/2``.
    """
    x = xp.asarray(x, dtype=xp.float32)
    pos = xp.asarray(positions, dtype=xp.float64).reshape(-1)
    if x.ndim != 3 or x.shape[0] != len(pos) or x.shape[-1] % 2:
        raise ValueError("apply_rope expects [tokens, heads, even_dim]")
    half = x.shape[-1] // 2
    inv = xp.power(xp.float64(theta), -2.0 * xp.arange(half, dtype=xp.float64) / x.shape[-1])
    angle = pos[:, None] * inv[None, :]
    angle -= 2.0 * xp.pi * xp.rint(angle / (2.0 * xp.pi))
    cs = xp.cos(angle).astype(xp.float32)[:, None, :]
    sn = xp.sin(angle).astype(xp.float32)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return xp.concatenate((a * cs - b * sn, b * cs + a * sn), axis=-1)


def rotate_heads(x, positions, norm, eps, theta, xp=np):
    """Per-head RMSNorm followed by :func:`apply_rope`.

    ``DSparkDrafter._rotate`` is this function: the reference vectors run through the method."""
    x = xp.asarray(x, dtype=xp.float32)
    return apply_rope(_rms_norm(x, xp.asarray(norm, xp.float32), eps, xp), positions, theta, xp)


def recurrent_step(state, prev_embedding, hidden, context, weight, bias):
    """One exact fused-head step; returns ``(new_state, output_latent)``."""
    state = np.asarray(state, np.float32)
    prev_embedding = np.asarray(prev_embedding, np.float32)
    hidden, context = np.asarray(hidden, np.float32), np.asarray(context, np.float32)
    weight, bias = np.asarray(weight, np.float32), np.asarray(bias, np.float32)
    joint = weight @ np.concatenate((state, prev_embedding, hidden, context)) + bias
    r = len(state)
    gate = 1.0 / (1.0 + np.exp(-joint[:r]))
    candidate = np.tanh(joint[r:2 * r])
    return candidate + gate * (state - candidate), np.tanh(joint[2 * r:])


def softcap(logits, cap):
    return cap * np.tanh(np.asarray(logits, np.float32) / cap)


def stable_argmax(logits):
    """First (lowest-ID) maximum, independent of backend argmax tie behavior."""
    x = np.asarray(logits)
    return int(np.argmax(x == np.max(x)))


@dataclass(frozen=True)
class DraftProposal:
    tokens: np.ndarray                 # int32 [k]
    confidence: np.ndarray             # float32 [k], 1 / softmax mass
    position: int                      # first proposed logical position


@dataclass(frozen=True)
class DSparkSnapshot:
    position: int
    keys: tuple
    values: tuple
    context: np.ndarray
    nbytes: int


class _Weights:
    def __init__(self, drafter, g, config, supplied):
        self.drafter = drafter
        self.shapes = validate_inventory(g, config)
        self.loader = Loader(g) if supplied is None else None
        self.cache = {}
        self.loaded_bytes = 0
        self.supplied = supplied
        if supplied is not None:
            missing = set(self.shapes) - set(supplied)
            if missing:
                raise ValueError("missing synthetic DSpark weights: %s" % sorted(missing))
            for name, shape in self.shapes.items():
                a = supplied[name]
                if tuple(a.shape) != shape:
                    raise ValueError("%s: logical shape %s, expected %s" % (name, a.shape, shape))

    def get(self, name):
        if name not in self.cache:
            a = self.loader.dequant(name) if self.supplied is None else self.supplied[name]
            a = self.drafter.xp.asarray(a, dtype=self.drafter.xp.float32)
            self.cache[name] = a
            self.loaded_bytes += int(a.nbytes)
        return self.cache[name]

    def close(self):
        if self.loader is not None:
            self.loader.close()
            self.loader = None


def cache_capacities(config, max_context):
    """Per layer, the K/V rows a drafter of ``config`` allocates at ``max_context``: a sliding
    layer keeps a ring of the window plus the recurrent context's history; a full layer keeps
    every position and room for one draft block past the context."""
    ring = config.sliding_window + CONTEXT_HISTORY
    return [ring if sliding else max_context + config.block_size for sliding in config.sliding_layers]


def state_bytes(config, max_context):
    """Bytes of context K/V and the recurrent context ring a drafter of ``config`` holds at
    ``max_context`` (FP32). Known before anything is loaded."""
    row = config.n_kv_heads * config.head_dim * 4
    return (sum(2 * capacity * row for capacity in cache_capacities(config, max_context))
            + CONTEXT_HISTORY * config.hidden_size * 4)


class _KVCache:
    def __init__(self, xp, full, capacity, n_kv_heads, head_dim):
        self.xp, self.full, self.capacity = xp, full, capacity
        shape = (capacity, n_kv_heads, head_dim)
        self.k = xp.zeros(shape, xp.float32)
        self.v = xp.zeros(shape, xp.float32)

    def slot(self, position):
        return position if self.full else position % self.capacity

    def write(self, position, k, v):
        slot = self.slot(position)
        self.k[slot] = k
        self.v[slot] = v

    def read(self, positions):
        slots = [self.slot(int(p)) for p in positions]
        return self.k[slots], self.v[slots]


class DSparkDrafter:
    """Stateful drafter for one committed token stream.

    Typical rollback protocol::

        checkpoint = drafter.snapshot()
        proposal = drafter.propose(anchor, k)
        # target verifies proposal.tokens
        drafter.restore(checkpoint)
        for token, taps in accepted:
            drafter.ingest(taps, token)

    ``propose`` writes speculative K/V rows.  They are never committed
    implicitly; restoring the snapshot removes them.  The recurrent head state
    itself starts at zero for every proposal, matching both reference graphs.
    """

    def __init__(self, path, target, *, xp=np, max_context=4096, weights=None):
        self.path, self.target, self.xp = path, target, xp
        if max_context <= 0:
            raise ValueError("max_context must be positive")
        self.max_context = int(max_context)
        self.g = GGUF(path)
        self.config = DSparkConfig.from_gguf(self.g)
        self._validate_target(target)
        if (target.hidden_size != self.config.hidden_size
                or target.vocab_size != self.config.vocab_size
                or target.unpadded_vocab_size != self.config.unpadded_vocab_size):
            raise ValueError("target geometry does not match the fused DSpark GGUF")
        self.weights = _Weights(self, self.g, self.config, weights)
        self.position = 0
        c = self.config
        self._caches = [
            _KVCache(xp, not sliding, capacity, c.n_kv_heads, c.head_dim)
            for sliding, capacity in zip(c.sliding_layers, cache_capacities(c, self.max_context))
        ]
        self._context = xp.zeros((CONTEXT_HISTORY, c.hidden_size), xp.float32)

    @staticmethod
    def _validate_target(target):
        for name in ("hidden_size", "vocab_size", "unpadded_vocab_size", "rms_norm_eps",
                     "embedding_norm", "embedding", "project"):
            if not hasattr(target, name):
                raise ValueError("target must expose %s" % name)
        if target.unpadded_vocab_size > target.vocab_size:
            raise ValueError("target unpadded vocabulary exceeds padded vocabulary")

    def reset(self):
        """Discard all committed and speculative drafter state, keeping weights."""
        for cache in self._caches:
            cache.k.fill(0)
            cache.v.fill(0)
        self._context.fill(0)
        self.position = 0

    def close(self):
        self.weights.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def rms_norm(self, x, norm, eps=None):
        eps = self.config.rms_norm_eps if eps is None else eps
        inv = 1.0 / self.xp.sqrt(self.xp.mean(self.xp.square(x), axis=-1, keepdims=True) + eps)
        return x * inv * norm

    def mix(self, taps, row, norm):
        """Public target-tap mixture used by injection and recurrent context."""
        return feature_mix(taps, self.weights.get("dspark_fuse.weight")[row], norm,
                           self.config.rms_norm_eps, self.xp)

    def _rotate(self, x, positions, norm):
        return rotate_heads(x, positions, norm, self.config.rms_norm_eps, self.config.rope_theta, self.xp)

    def _taps(self, taps):
        xp = self.xp
        c = self.config
        if isinstance(taps, Mapping):
            try:
                taps = [taps[v] for v in c.target_visits]
            except KeyError as exc:
                raise ValueError("missing target tap %s" % exc.args[0]) from exc
        a = xp.asarray(taps, dtype=xp.float32)
        if a.ndim == 2:
            a = a[None, :, :]
        if a.ndim != 3 or a.shape[1:] != (c.n_taps, c.hidden_size):
            raise ValueError("taps must be [tokens, %d, %d] or a visit mapping" % (c.n_taps, c.hidden_size))
        if not bool(xp.all(xp.isfinite(a))):
            raise ValueError("target taps must be finite")
        return a

    def _ingest_rows(self, taps, position):
        """The checked rows of an ``ingest`` call: the taps as ``[T, 4, H]``, the first
        position, and the positions. Batch positions are contiguous and continue at the
        drafter's position."""
        a = self._taps(taps)
        n = len(a)
        first = self.position if position is None else int(position)
        if n == 0 or first < 0 or first + n > self.max_context:
            raise ValueError("target taps lie outside max_context")
        if first != self.position:
            raise ValueError("ingest must continue at committed position %d" % self.position)
        return a, first, list(range(first, first + n))

    def ingest(self, taps, position=None):
        """Inject committed target taps into context K/V and recurrent rings.

        ``taps`` is ``[T,4,H]``, ``[4,H]``, or a mapping keyed by 5/23/41/48.
        Batch positions are contiguous.  The final tap must already include the
        target's final RMSNorm (the hidden row given to the target output head).
        """
        xp, c = self.xp, self.config
        a, first, positions = self._ingest_rows(taps, position)
        for t, pos in enumerate(positions):
            for layer in range(c.n_layers):
                p = "blk.%d." % layer
                context = self.mix(a[t], layer, self.weights.get(p + "dflare_norm.weight"))
                k = (context @ self.weights.get(p + "attn_k_ctx.weight").T).reshape(c.n_kv_heads, c.head_dim)
                v = (context @ self.weights.get(p + "attn_v_ctx.weight").T).reshape(c.n_kv_heads, c.head_dim)
                k = self._rotate(k[None, :, :], [pos], self.weights.get(p + "attn_k_ctx_norm.weight"))[0]
                self._caches[layer].write(pos, k, v)
            self._context[pos % CONTEXT_HISTORY] = self.mix(a[t], c.n_layers,
                                                           self.weights.get("dspark_norm.weight"))
        self.position = first + len(a)
        return self.position

    def _attention(self, layer, q, positions):
        xp, c = self.xp, self.config
        cache = self._caches[layer]
        last = int(positions[-1])
        lo = 0 if cache.full else max(0, last - (c.sliding_window + len(positions)) + 1)
        keys_pos = list(range(lo, last + 1))
        ck, cv = cache.read(keys_pos)
        group = c.n_heads // c.n_kv_heads
        ck = xp.repeat(ck, group, axis=1)
        cv = xp.repeat(cv, group, axis=1)
        scores = xp.einsum("thd,shd->hts", q, ck) / math.sqrt(c.head_dim)
        scores = scores - xp.max(scores, axis=-1, keepdims=True)
        probs = xp.exp(scores)
        probs = probs / xp.sum(probs, axis=-1, keepdims=True)
        return xp.einsum("hts,shd->thd", probs, cv).reshape(len(positions), c.n_heads * c.head_dim)

    def _linear(self, name, x):
        """``x @ W.T`` for the weight ``name``. The seam of the GPU backend, which routes its
        compact weights through a kernel."""
        return x @ self.weights.get(name).T

    def _anchor_norm(self):
        """The target's embedding norm, as this backend's array module."""
        return self.xp.asarray(self.target.embedding_norm, self.xp.float32)

    def _check_propose(self, anchor, k, position):
        """The arguments of ``propose``, as ints."""
        k, anchor = int(k), int(anchor)
        if not 1 <= k <= self.config.block_size - 1:
            raise ValueError("k must be in [1, block_size - 1]")
        if not 0 <= anchor < self.config.unpadded_vocab_size:
            raise ValueError("anchor is outside the scored vocabulary")
        if self.position == 0:
            raise ValueError("ingest the anchor's target taps before proposing")
        if position is not None and int(position) != self.position:
            raise ValueError("proposal must start at committed position %d" % self.position)
        return anchor, k

    def _backbone(self, anchor, k):
        """The drafter's layers over the block (the anchor and ``block_size - 1`` masks, whatever
        ``k``: every row sees the anchor's window and the whole block) and its final norm; the
        ``k`` rows the recurrent steps read."""
        xp, c = self.xp, self.config
        rows = c.block_size
        positions = list(range(self.position, self.position + rows))
        if self.position + rows > self.max_context:
            raise ValueError("draft block lies outside max_context")
        raw = xp.asarray(self.target.embedding(int(anchor)), dtype=xp.float32)
        if raw.shape != (c.hidden_size,):
            raise ValueError("target embedding has the wrong hidden shape")
        h = xp.empty((rows, c.hidden_size), xp.float32)
        h[0] = self.rms_norm(raw, self._anchor_norm(), self.target.rms_norm_eps)
        h[1:] = self.weights.get("mask_embd.weight")
        for layer in range(c.n_layers):
            p = "blk.%d." % layer
            noise = self.rms_norm(h, self.weights.get(p + "attn_norm.weight"))
            q = self._linear(p + "attn_q.weight", noise).reshape(rows, c.n_heads, c.head_dim)
            kk = self._linear(p + "attn_k.weight", noise).reshape(rows, c.n_kv_heads, c.head_dim)
            v = self._linear(p + "attn_v.weight", noise).reshape(rows, c.n_kv_heads, c.head_dim)
            q = self._rotate(q, positions, self.weights.get(p + "attn_q_norm.weight"))
            kk = self._rotate(kk, positions, self.weights.get(p + "attn_k_norm.weight"))
            for t, pos in enumerate(positions):
                self._caches[layer].write(pos, kk[t], v[t])
            attended = self._attention(layer, q, positions)
            h = h + self._linear(p + "attn_output.weight", attended)
            ffn = self.rms_norm(h, self.weights.get(p + "ffn_norm.weight"))
            gate = self._linear(p + "ffn_gate.weight", ffn)
            up = self._linear(p + "ffn_up.weight", ffn)
            mid = (gate / (1.0 + xp.exp(-gate))) * up
            h = h + self._linear(p + "ffn_down.weight", mid)
        return self.rms_norm(h, self.weights.get("output_norm.weight"))[1:k + 1]

    # -- the head, shared by every backend. A backend changes the hooks only: -------------------
    #
    # Contract of the five hooks, which `propose` calls in this order:
    #   _check_propose -> _backbone -> target.project -> _begin_proposal(base)
    #   -> per row: _embed_token(prev), _head_step(...), target.project(correction),
    #               _finalize_row(base, row, correction_logits) -> prev
    #   -> _proposal(base)
    # `prev` is always a one-element int32 array: the anchor for the first row, then what
    # `_finalize_row` returned, which must be the token it chose, in that form. A backend that
    # keeps a row's result anywhere but in `_tokens` / `_confidence` overrides `_begin_proposal`,
    # `_finalize_row` and `_proposal` together: the base's `_proposal` reads those two lists, which
    # only the base's `_finalize_row` fills.

    def _begin_proposal(self, base):
        """Prepare the ``k`` base-logit rows; returns the rows to finalise from."""
        self._tokens, self._confidence = [], []
        return base

    def _embed_token(self, prev):
        """The drafter's embedding row of ``prev``, a one-element int32 array."""
        return self.weights.get("markov_w1.weight")[prev.item()]

    def _head_step(self, state, prev_embedding, hidden_row, context):
        """One step of the recurrent head: its next state, and the correction to the target's
        hidden (the base logits of the correction come from ``target.project``)."""
        xp, c = self.xp, self.config
        r = c.markov_rank
        joint = (self.weights.get("joint_proj.weight")
                 @ xp.concatenate((state, prev_embedding, hidden_row, context))
                 + self.weights.get("joint_proj.bias"))
        gate = 1.0 / (1.0 + xp.exp(-joint[:r]))
        candidate = xp.tanh(joint[r:2 * r])
        latent = xp.tanh(joint[2 * r:])
        correction = (self.weights.get("dspark_hidden_out.weight") @ latent
                      + self.weights.get("dspark_hidden_out.bias"))
        return candidate + gate * (state - candidate), correction

    def _finalize_row(self, base, row, correction_logits):
        """Row ``row`` of the proposal: base plus correction, softcapped, first maximum.
        Returns the token, as the next step's ``prev``. Every row must be finite."""
        xp, c = self.xp, self.config
        logits = c.softcap * xp.tanh((base[row] + correction_logits) / c.softcap)
        if not bool(xp.all(xp.isfinite(logits))):
            raise ValueError("nonfinite DSpark logits")
        top = xp.max(logits)
        self._tokens.append(int(xp.argmax(logits == top)))
        self._confidence.append(float(1.0 / xp.sum(xp.exp(logits - top))))
        return xp.asarray([self._tokens[-1]], dtype=xp.int32)

    def _proposal(self, base):
        """The finished proposal over the ``k`` rows of ``base``."""
        xp = self.xp
        return DraftProposal(xp.asarray(self._tokens, dtype=xp.int32),
                             xp.asarray(self._confidence, dtype=xp.float32), self.position)

    def propose(self, anchor, k, position=None):
        """Deterministically propose ``k`` IDs following committed ``anchor``.

        ``1 <= k <= block_size - 1``.  The target must verify every returned ID;
        this method does not sample or perform acceptance.  The head runs one
        recurrent step per row: ``prev`` is the anchor, then each proposed token.
        """
        xp, c = self.xp, self.config
        anchor, k = self._check_propose(anchor, k, position)
        hidden = self._backbone(anchor, k)
        base = xp.asarray(self.target.project(hidden), dtype=xp.float32)
        if base.shape != (k, c.unpadded_vocab_size):
            raise ValueError("target.project must return unsoftcapped [k, unpadded_vocab] logits")
        base = self._begin_proposal(base)
        state = xp.zeros((c.markov_rank,), xp.float32)
        prev = xp.asarray([anchor], dtype=xp.int32)
        context = self._context[(self.position - 1) % CONTEXT_HISTORY]
        for row in range(k):
            state, correction = self._head_step(state, self._embed_token(prev), hidden[row], context)
            correction_logits = xp.asarray(self.target.project(correction), dtype=xp.float32)
            if correction_logits.shape != (c.unpadded_vocab_size,):
                raise ValueError("target.project must return unsoftcapped [unpadded_vocab] logits")
            prev = self._finalize_row(base, row, correction_logits)
        return self._proposal(base)

    def snapshot(self):
        """Copy all live recurrent/cache state for exact rollback."""
        xp = self.xp
        keys, values = [], []
        for cache in self._caches:
            if cache.full:
                keys.append(xp.array(cache.k[:self.position], copy=True))
                values.append(xp.array(cache.v[:self.position], copy=True))
            else:
                keys.append(xp.array(cache.k, copy=True))
                values.append(xp.array(cache.v, copy=True))
        context = xp.array(self._context, copy=True)
        arrays = keys + values + [context]
        return DSparkSnapshot(self.position, tuple(keys), tuple(values), context,
                              sum(int(a.nbytes) for a in arrays))

    def park(self):
        """A host copy of the committed state, to keep with a parked conversation and give back
        through ``restore``: the reference parks the drafter's rings with the engine's state."""
        live = self.snapshot()

        def host(a):
            # ``asnumpy`` already copies; a second copy would double the host traffic
            return np.array(a, copy=True) if self.xp is np else self.xp.asnumpy(a)

        return DSparkSnapshot(live.position, tuple(host(k) for k in live.keys),
                              tuple(host(v) for v in live.values), host(live.context), live.nbytes)

    def restore(self, snapshot):
        """Restore a snapshot produced by this drafter, or a parked copy (``park``), before
        further drafting."""
        if not isinstance(snapshot, DSparkSnapshot):
            raise ValueError("restore expects a DSparkSnapshot")
        if len(snapshot.keys) != len(self._caches):
            raise ValueError("snapshot layer count does not match")
        xp = self.xp
        for cache, k, v in zip(self._caches, snapshot.keys, snapshot.values):
            k, v = xp.asarray(k), xp.asarray(v)
            if cache.full:
                if len(k) != snapshot.position or len(k) != len(v) or k.shape[1:] != cache.k.shape[1:]:
                    raise ValueError("invalid full-cache snapshot")
                cache.k[:len(k)] = k
                cache.v[:len(v)] = v
                cache.k[len(k):] = 0
                cache.v[len(k):] = 0
            else:
                if k.shape != cache.k.shape or v.shape != cache.v.shape:
                    raise ValueError("invalid sliding-cache snapshot")
                cache.k[...] = k
                cache.v[...] = v
        self._context[...] = xp.asarray(snapshot.context)
        self.position = snapshot.position

    def memory_usage(self):
        """FP32 CPU reference memory, excluding the caller-owned target model."""
        cache_bytes = sum(int(cache.k.nbytes + cache.v.nbytes) for cache in self._caches)
        context_bytes = int(self._context.nbytes)
        return {"loaded_weight_bytes": self.weights.loaded_bytes,
                "total_weight_bytes": sum(math.prod(shape) * 4 for shape in self.weights.shapes.values()),
                "kv_cache_bytes": cache_bytes,
                "recurrent_context_bytes": context_bytes,
                "state_bytes": cache_bytes + context_bytes}
