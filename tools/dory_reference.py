#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Dory1.0-4B K-quant reference forward (the D1 engine step after intake).

NumPy transcription of the pinned reference - llama.cpp PR 30306,
``src/models/dory.cpp`` at ``1c3cdd2`` - for validation, not serving. It
dequantizes the released Q5_K_M file's own GGUF types (Q5_K and Q6_K weights,
BF16 scales/embeddings/head) exactly and runs the nGPT sublayer arithmetic,
the loop schedule and greedy decode the reference defines, so the future
engine's 4/4 k=1 exactness gate has a host-side target before its full device graph exists.
``--device Arc`` moves the 252 Q5_K matrices and the 18 Q6_K ``ffn_down`` matrices to the
dequantizing OpenCL GEMV in ``kindi.intel_q5k``/``kindi.intel_q6k``; both kernels share one
OpenCL context and command queue.  The 18 Q6_K attention-V matrices stay on the host by default;
``--device-q6v`` routes them through the same Q6 kernel for the p2 near-tie experiment.  BF16
embeddings/head and nGPT arithmetic stay on the host either way.

Scope and provisional points (pinned by ``tests/test_dory_reference.py``;
all synthetic until 2026-11-29, when the released ``dory-q5_k_m.gguf``
(sha256 96080be4...) was read on this host: the tensor-name map below matched
with 0 misses and a 4-token ``forward`` returned finite ``(4, 131072)`` logits
(load 67.0 s, forward 253.1 s in NumPy). Exactness against the pinned binary
stays open (3/4 k=1 goldens on the Arc); ``Emulation`` models the four
behaviours the plain GGUF graph does not show - Q8_K activation quantization on
K-quant matmuls, the BF16 head's activation rounding, the F16 K/V cache, and CPU
flash attention (Q rounded to F16 for the score dot, the weighted-V accumulator
kept in F16, and `1/sqrt(hd)`/`1/S` reciprocals instead of divisions) - while
the remaining differences are the Q5_K/Q6_K integer dot and bit-exact RoPE/trig:

- ``dequantize`` delegates to the exact decoders this repo already verifies
  (``kindi.qwen4exp_quant.decode`` for Q5_K/Q6_K, ``kindi.dtypes.bf16_to_f32``
  for BF16); the hand-computed block tests pin the wiring, not a second codec.
- ``l2_norm`` is the reference's own ``build_gdn_l2_norm``: ``ggml_scale(
  ggml_rms_norm(x, 1e-6/n), 1/sqrt(n))`` (``src/models/models.h`` at
  ``1c3cdd2``). That is algebraically ``x / sqrt(sum(x^2) + 1e-6)``, but the
  reference sums in double, applies eps to the mean and post-scales, so this
  mirrors that evaluation order instead of only the algebra.
- RoPE is NeoX split-half rotation at the layer's own base: ``llama-model.cpp``
  maps ``LLM_ARCH_DORY`` to ``LLAMA_ROPE_TYPE_NEOX``, and ``ggml_rope_ext``
  pairs element ``i`` with ``i + head_dim/2`` at ``pos*base**(-2i/head_dim)``.
- ``load_gguf_weights`` maps GGUF tensor names to logical weights by candidate
  lists; checked against the released file on 2026-11-29 (every global and
  per-block tensor found, shapes consistent), and a miss still fails loudly by
  naming the logical tensor and the block's actual names.
- ``greedy_decode`` re-runs the full prefix per token (no KV cache yet): exact
  but slow. A per-loop KV cache is D3 work in ``docs/DORY.md``.

References: ``docs/DORY.md`` (contract + phases),
``docs/benchmarks/dory-d0/README.md`` (goldens this must eventually
reproduce), ``kindi/dory.py`` (map parity - the plan comes from it).
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from kindi import dory as dory_map  # noqa: E402
from kindi.dtypes import bf16_to_f32  # noqa: E402
from kindi.qwen4exp_quant import decode as kquant_decode  # noqa: E402
from kindi.qwen4exp_quant import nbytes as kquant_nbytes  # noqa: E402

Q5_K, Q6_K, BF16, F32, F16 = 13, 14, 30, 0, 1
SUPPORTED_TYPES = (F32, F16, BF16, Q5_K, Q6_K)
L2_EPS = 1e-6
QK_K = 256


class Emulation(object):
    """The pinned-binary behaviours the GGUF graph alone does not show.

    llama.cpp runs the released file's K-quant projections with Q8_K activations
    (``vec_dot_type = GGML_TYPE_Q8_K``), stores K/V in F16, and multiplies the
    BF16 head by a BF16-rounded hidden state.  Its CPU flash-attention kernel
    also rounds Q to F16 for the score dot and keeps the weighted V accumulator
    in F16.  Each changes the last bits and therefore can flip a near-tie;
    keeping them separate makes a golden run able to name which one moved a
    token.
    """

    __slots__ = ("q8k", "bf16_head", "f16_kv", "flash")

    def __init__(self, q8k=True, bf16_head=True, f16_kv=True, flash=True):
        self.q8k = bool(q8k)
        self.bf16_head = bool(bf16_head)
        self.f16_kv = bool(f16_kv)
        self.flash = bool(flash)
        if self.flash and not self.f16_kv:
            raise ValueError("dory reference: flash attention requires the F16 K/V cache")

    @classmethod
    def none(cls):
        return cls(False, False, False, False)

    @classmethod
    def all(cls):
        return cls(True, True, True, True)

    def __repr__(self):
        return "Emulation(q8k=%r, bf16_head=%r, f16_kv=%r, flash=%r)" % (
            self.q8k, self.bf16_head, self.f16_kv, self.flash)

    def __eq__(self, other):
        return (isinstance(other, Emulation) and self.q8k == other.q8k
                and self.bf16_head == other.bf16_head and self.f16_kv == other.f16_kv
                and self.flash == other.flash)

    def __hash__(self):
        return hash((self.q8k, self.bf16_head, self.f16_kv, self.flash))


DEFAULT_EMULATION = Emulation.all()


def _emulation_from_names(spec):
    """Parse ``--emulate``: ``all``, ``none`` or a comma list of the stages."""
    names = [part.strip().lower().replace("_", "-")
             for part in str(spec).split(",") if part.strip()]
    if names == ["all"]:
        return Emulation.all()
    if names in ([], ["none"]):
        return Emulation.none()
    known = {"q8k": "q8k", "bf16-head": "bf16_head", "f16-kv": "f16_kv",
             "flash": "flash"}
    bad = [name for name in names if name not in known]
    if bad:
        raise ValueError("dory reference: unknown emulation %r (need q8k, bf16-head, f16-kv, "
                         "flash, all or none)" % (bad[0],))
    stages = {"q8k": False, "bf16_head": False, "f16_kv": False, "flash": False}
    for name in names:
        stages[known[name]] = True
    if stages["flash"]:
        # The pinned kernel's F16 V accumulator only exists because the cache is
        # F16; naming flash without f16-kv would describe a kernel llama.cpp
        # cannot select for this model.  Emulation.__init__ enforces the same
        # rule, so the parser builds through it instead of mutating an object.
        stages["f16_kv"] = True
    return Emulation(**stages)


def f32_to_bf16(x):
    """Round float32 values to BF16 (nearest, ties to even), kept as float32.

    ``GGML_FP32_TO_BF16`` adds ``0x7fff + ((bits >> 16) & 1)`` before dropping
    the low 16 bits, which is round-to-nearest-even with the usual mantissa
    carry into the exponent.  Infinities and NaNs keep their top half; the
    activation being rounded is finite, so no extra NaN payload handling is
    needed here.
    """
    a = np.asarray(x, dtype=np.float32)
    bits = a.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def f32_to_f16(x):
    """Round float32 values to F16 and widen them back, as the cache stores them."""
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


def quantize_q8k(x):
    """Round each 256-wide activation row to llama.cpp's Q8_K values.

    ``quantize_row_q8_K_ref`` takes the signed element of largest magnitude in
    each block, sets ``iscale = -127/max`` so that element maps to -127, rounds
    every product to the nearest int8 and reconstructs ``d*q`` with ``d = 1/
    iscale``.  Only the reconstructed values reach the dot product, so returning
    them as float32 feeds the reference's quantized activation values into that
    product; the kernel's integer accumulation and per-block scale/min correction
    are not reproduced here.  A row whose
    width is not a multiple of 256 cannot be a K-quant matrix's activation and
    is returned unchanged (the R6 K-quant dump has 256-wide blocks throughout).
    """
    a = np.asarray(x, dtype=np.float32)
    width = a.shape[-1]
    if width % QK_K:
        return a
    blocks = a.reshape(-1, width // QK_K, QK_K)
    out = np.empty_like(blocks)
    for bi in range(blocks.shape[1]):
        block = blocks[:, bi, :]
        # np.argmax picks the first maximum, as the C loop does for a strict >.
        amax_at = np.argmax(np.abs(block), axis=-1)
        extreme = np.take_along_axis(block, amax_at[:, None], axis=-1)[:, 0]
        zero = extreme == 0
        iscale = np.float32(-127.0) / np.where(zero, np.float32(1.0), extreme)
        q = np.rint(block * iscale[:, None])
        q = np.clip(q, -127.0, 127.0).astype(np.float32)
        d = np.float32(1.0) / iscale
        out[:, bi, :] = np.where(zero[:, None], np.float32(0.0), d[:, None] * q)
    return out.reshape(a.shape).astype(np.float32)


def _blas_threads():
    """The half-the-logical-CPU cap, kept one function so a run header can print what it used."""
    return max(1, min(8, (os.cpu_count() or 8) // 2))


def _blas_limits():
    """Keep OpenBLAS from oversubscribing this host's physical cores during the skinny matmuls.

    With the default 12 threads on the 6c/12t host, a 5x7168x2560 matmul intermittently takes
    ~1.1-1.7 s instead of ~5 ms; six threads are stable. ``threadpoolctl`` is optional, so a
    checkout without it keeps NumPy's default rather than failing; the test requirements pin it
    so the baseline is reproducible.
    """
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        from contextlib import nullcontext
        return nullcontext()
    return threadpool_limits(limits=_blas_threads())


def dequantize(raw, gguf_type, n):
    """Exactly dequantize ``n`` values of one GGUF tensor to float32.

    ``raw`` is the tensor bytes exactly as stored in the GGUF. Q5_K/Q6_K use
    the repo's verified K-quant decoder, BF16 widens exactly, F32/F16 copy.
    """
    if gguf_type not in SUPPORTED_TYPES:
        raise ValueError("dory reference: unsupported GGUF type %d (need Q5_K/Q6_K/BF16/F32/F16)"
                         % int(gguf_type))
    if isinstance(raw, (bytes, bytearray, memoryview)):
        buf = bytes(raw)
    else:
        buf = np.asarray(raw, dtype=np.uint8).tobytes()
    if gguf_type == F32:
        out = np.frombuffer(buf, dtype=np.float32, count=int(n)).copy()
    elif gguf_type == F16:
        out = np.frombuffer(buf, dtype=np.float16, count=int(n)).astype(np.float32)
    elif gguf_type == BF16:
        out = bf16_to_f32(np.frombuffer(buf, dtype=np.uint16, count=int(n))).astype(np.float32)
    else:
        out = kquant_decode(gguf_type, buf, int(n)).astype(np.float32, copy=False)
    if out.size != int(n):
        raise ValueError("dory reference: dequantized %d values, expected %d" % (out.size, int(n)))
    return np.ascontiguousarray(out, dtype=np.float32)


def tensor_nbytes(gguf_type, n):
    """Stored byte size of ``n`` values of a supported type."""
    if gguf_type in (F32,):
        return int(n) * 4
    if gguf_type in (F16, BF16):
        return int(n) * 2
    return kquant_nbytes(gguf_type, int(n))


def _gpt2_byte_decoder():
    """The inverse of GPT-2's bytes-to-unicode table (``Ġ`` -> space, ``Ċ`` -> newline)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs, strict=True)}


BYTE_DECODER = _gpt2_byte_decoder()


def gguf_vocab(gguf_path):
    """The GGUF's own token strings and tokenizer model (a header read, no weights)."""
    g = _open_gguf(gguf_path)
    tokens = g.kv.get("tokenizer.ggml.tokens")
    if not tokens:
        raise ValueError("dory reference: %s has no tokenizer.ggml.tokens" % gguf_path)
    return list(tokens), str(g.kv.get("tokenizer.ggml.model", ""))


def detokenize(ids, tokens):
    """Text for generated ids from the file's own vocabulary (GPT-2 byte-level BPE).

    llama.cpp prints the reference as text and this build has no ``--logits-file``, so the D1
    comparison is text: the model's ids run back through the same vocabulary. ``<0xNN>``
    byte-fallback pieces are emitted as that byte, every other piece through the GPT-2 table.
    """
    out = bytearray()
    for tid in ids:
        piece = tokens[int(tid)]
        if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
            out.append(int(piece[3:5], 16))
            continue
        for ch in piece:
            byte = BYTE_DECODER.get(ch)
            if byte is None:
                out.extend(ch.encode("utf-8"))
            else:
                out.append(byte)
    return bytes(out).decode("utf-8", errors="replace")


def l2_norm(x, eps=L2_EPS):
    """The reference's ``build_gdn_l2_norm`` over the last axis.

    ``dory.cpp`` calls ``build_gdn_l2_norm(x, 1e-6f)``; ``src/models/models.h``
    builds that as ``ggml_scale(ggml_rms_norm(x, eps/n), 1.0f/sqrtf(n))``. The
    algebra is ``x / sqrt(sum(x^2) + eps)``, but ggml sums in double, puts eps
    on the mean and multiplies by ``1/sqrt(n)`` afterwards, so a plain
    ``x / sqrt(sum + eps)`` differs by a few ulps per vector. This mirrors that
    order; the double sum is NumPy's pairwise reduction rather than ggml's
    sequential one, which was bit-equal at the widths tested but is not
    guaranteed by construction.
    """
    a = np.asarray(x, dtype=np.float32)
    n = np.int64(a.shape[-1])
    sq = a * a                                        # ggml squares in f32, then widens
    total = np.sum(sq, axis=-1, dtype=np.float64)     # ggml_float is double
    mean = (total / np.float64(n)).astype(np.float32)
    scale = np.float32(1.0) / np.sqrt(mean + np.float32(eps) / np.float32(n))
    inv_sqrt_n = np.float32(1.0) / np.sqrt(np.float32(n))
    return ((a * scale[..., None]) * inv_sqrt_n).astype(np.float32)


def silu(x):
    """SiLU activation in float32."""
    a = np.asarray(x, dtype=np.float32)
    return (a / (1.0 + np.exp(-a))).astype(np.float32)


def sigmoid(x):
    """Logistic sigmoid in float32 (overflow-safe on both tails)."""
    a = np.asarray(x, dtype=np.float32)
    pos = a >= 0
    out = np.empty_like(a)
    out[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
    e = np.exp(a[~pos])
    out[~pos] = e / (1.0 + e)
    return out.astype(np.float32)


def softmax(x, axis=-1):
    """Numerically stable softmax in float32."""
    a = np.asarray(x, dtype=np.float32)
    a = a - np.max(a, axis=axis, keepdims=True)
    e = np.exp(a)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def _rope_angles(positions, hd, theta):
    """ggml's RoPE angle table: start at the position, multiply by theta_scale per pair.

    ``ggml_rope_cache_init`` starts ``theta = pos`` and then does
    ``theta *= powf(base, -2/head_dim)`` once per pair, in float32. Building the
    closed form ``pos * step**i`` instead rounds differently (up to 1.9e-6 rad at
    position 31 for the file's 256-wide head, at either base; the file selects
    1e7 for slot 1 and 1e4 for slot 2), so this keeps the reference's own
    sequence.
    """
    pos = np.asarray(positions, dtype=np.float32).reshape(-1)
    half = int(hd) // 2
    step = np.float32(theta) ** np.float32(-2.0 / float(hd))
    angles = np.empty((pos.size, half), dtype=np.float32)
    if half:
        angles[:, 0] = pos
    for i in range(1, half):
        angles[:, i] = angles[:, i - 1] * step
    return angles


def rope_apply(x, positions, theta):
    """NeoX split-half RoPE, matching ``ggml_rope_ext``'s Dory configuration.

    ``x`` is ``(..., heads, head_dim)`` (any leading batch/sequence axes are
    kept), ``positions`` is ``(T,)``. ``llama-model.cpp`` maps
    ``LLM_ARCH_DORY`` to ``LLAMA_ROPE_TYPE_NEOX``: element ``i`` rotates with
    element ``i + head_dim/2`` at ``pos * theta**(-2i/head_dim)``. The angles
    come from :func:`_rope_angles`, which reproduces ggml's running ``theta``;
    the cos/sin are NumPy's float32 trig, within 1 ulp of the binary's
    ``cosf``/``sinf``, not bit-identical to them.
    """
    a = np.asarray(x, dtype=np.float32)
    pos = np.asarray(positions, dtype=np.float32).reshape(-1)
    hd = a.shape[-1]
    if hd % 2:
        raise ValueError("dory reference: RoPE needs an even head_dim, got %d" % hd)
    half = hd // 2
    ang = _rope_angles(pos, hd, theta)
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    while cos.ndim < a.ndim:
        cos = cos[:, None, :]
        sin = sin[:, None, :]
    x0, x1 = a[..., :half], a[..., half:]
    y0 = (x0 * cos - x1 * sin).astype(np.float32)
    y1 = (x0 * sin + x1 * cos).astype(np.float32)
    return np.concatenate((y0, y1), axis=-1).astype(np.float32, copy=False)


def residual_blend(resid, out, alpha_vec, alpha_init, init_std):
    """The per-channel nGPT residual: ``L2(a + (b - a) * |alpha_vec * alpha_init / init_std|)``."""
    a = l2_norm(resid)
    b = l2_norm(out)
    alpha = np.abs(np.asarray(alpha_vec, dtype=np.float32)
                   * (np.float32(alpha_init) / np.float32(init_std)))
    while alpha.ndim < a.ndim:
        alpha = alpha[None, :]
    return l2_norm(a + (b - a) * alpha)


def _mm(weights, key, h, device=None, emulate=DEFAULT_EMULATION):
    """One logical projection with the pinned K-quant activation rounding."""
    if emulate.q8k:
        h = quantize_q8k(h)
    if device is not None and device.has(key):
        return device.matmul(key, h)
    return h @ weights[key].T


def _mlp(h, weights, phys, spec, device=None, emulate=DEFAULT_EMULATION):
    """One MLP sublayer (pattern ``-``) over ``(T, E)`` rows."""
    suv_gate = weights["blk.%d.ffn_gate_scale" % phys].astype(np.float32)
    suv_up = weights["blk.%d.ffn_up_scale" % phys].astype(np.float32)
    root = np.sqrt(np.float32(spec.embd))
    g = _mm(weights, "blk.%d.ffn_gate" % phys, h, device, emulate) * (suv_gate * root)[None, :]
    u = _mm(weights, "blk.%d.ffn_up" % phys, h, device, emulate) * (suv_up * root)[None, :]
    return _mm(weights, "blk.%d.ffn_down" % phys, l2_norm(silu(g) * u), device, emulate)


def attention_mask(positions, window=None):
    """Boolean ``[query, key]`` mask: true where attention is blocked.

    A causal key must not be in the future, and a sliding layer drops keys more
    than ``window - 1`` positions behind the query: ``llama-hparams.h``'s
    ``is_masked_swa`` masks when ``key - query >= n_swa``, so a key at exactly
    ``query - window + 1`` is still visible.
    """
    pos = np.asarray(positions)
    blocked = pos[None, :] > pos[:, None]
    if window is not None:
        blocked = blocked | (pos[None, :] <= pos[:, None] - int(window))
    return blocked


def flash_scores(q, k, head_dim):
    """The score matrix ``ggml_compute_forward_flash_attn_ext_f16`` forms.

    Q and K arrive as F16 values; ``ggml_vec_dot_f16`` widens them and sums in
    float, and the score is scaled by ``1/sqrt(head_dim)`` computed once.  The
    reciprocal is load-bearing: at ``dot = 3`` and ``head_dim = 2`` it differs
    from a division by one F32 ulp.
    """
    scale = np.float32(1.0) / np.sqrt(np.float32(head_dim))
    return np.matmul(np.asarray(q, dtype=np.float32),
                     np.swapaxes(np.asarray(k, dtype=np.float32), -1, -2)) * scale


def flash_attention(q, k, v, heads, kv_heads, head_dim, window=None, positions=None):
    """llama.cpp's CPU flash-attention arithmetic for one causal attention layer.

    ``ggml_compute_forward_flash_attn_ext_f16`` converts Q to F16 for the score
    dot (K's ``vec_dot_type``), runs an online softmax, and - because the V cache
    is F16 - keeps the weighted-V accumulator in F16, rounding after every scale
    and every multiply-add.  A plain F32 softmax followed by a matmul is close
    enough to choose the same token most of the time but not at a near-tie, so
    the reference reproduces the kernel's order here.  Shapes are ``(T, heads,
    head_dim)`` and ``(T, kv_heads, head_dim)``; GQA repeats each KV head over
    its contiguous query-head group, as ``i02 = i12 / (nh/nkv)`` does.

    The score uses F16 *values* but F32 accumulation: ``ggml_vec_dot_f16``
    widens both operands and sums in float, while numpy's float16 matmul would
    sum in F16 (and overflow past 65,504), so the F16-rounded operands are cast
    to float32 for the dot.
    """
    t = q.shape[0]
    if (k.shape[0] != t or v.shape[0] != t
            or q.shape[1] != heads or k.shape[1] != kv_heads or v.shape[1] != kv_heads
            or q.shape[2] != head_dim or v.shape[2] != head_dim):
        raise ValueError("dory reference: flash shapes do not match t=%d, heads=%d, "
                         "kv_heads=%d, head_dim=%d" % (t, heads, kv_heads, head_dim))
    if positions is None:
        positions = np.arange(t)
    blocked = attention_mask(positions, window)
    groups = heads // kv_heads
    qh = np.swapaxes(f32_to_f16(q), 0, 1).astype(np.float32)
    kh = np.swapaxes(np.repeat(k, groups, axis=1), 0, 1).astype(np.float32)
    vh = np.swapaxes(np.repeat(v, groups, axis=1), 0, 1)
    scores = flash_scores(qh, kh, head_dim)
    acc = np.zeros((heads, t, head_dim), dtype=np.float32)
    row_max = np.full((heads, t), -np.inf, dtype=np.float32)
    row_sum = np.zeros((heads, t), dtype=np.float32)
    for ic in range(t):
        s = scores[:, :, ic]
        active = ~blocked[:, ic]
        new_max = active[None, :] & (s > row_max)
        ms = np.ones((heads, t), dtype=np.float32)
        vs = np.zeros((heads, t), dtype=np.float32)
        ms[new_max] = np.exp(row_max[new_max] - s[new_max])
        vs[new_max] = np.float32(1.0)
        normal = active[None, :] & ~new_max
        vs[normal] = np.exp(s[normal] - row_max[normal])
        row_max[new_max] = s[new_max]
        # The kernel scales the F16 accumulator (rounding to F16) and then does
        # an F32 multiply-add that is rounded back to F16, two roundings.
        acc = f32_to_f16(acc * ms[:, :, None])
        acc = f32_to_f16(acc + vh[:, ic, :][:, None, :] * vs[:, :, None])
        row_sum = row_sum * ms + vs
    inv_sum = np.float32(1.0) / row_sum
    out = np.swapaxes(acc * inv_sum[:, :, None], 0, 1).reshape(t, heads * head_dim)
    return out


def _attn(h, weights, phys, spec, positions, device=None, emulate=DEFAULT_EMULATION):
    """One attention sublayer (pattern ``S``/``*``) over ``(T, E)`` rows."""
    hd, nh, nkv = spec.key_len, spec.heads, spec.heads_kv
    nq = nh * hd
    t = h.shape[0]
    q = _mm(weights, "blk.%d.attn_q" % phys, h, device, emulate).reshape(t, nh, hd)
    k = _mm(weights, "blk.%d.attn_k" % phys, h, device, emulate).reshape(t, nkv, hd)
    v = _mm(weights, "blk.%d.attn_v" % phys, h, device, emulate).reshape(t, nkv, hd)
    theta = spec.theta_2 if dory_map.rope_slot(spec, phys) == 2 else spec.theta_1
    q = rope_apply(q, positions, theta)
    k = rope_apply(k, positions, theta)
    sqk = weights["blk.%d.attn_qk_scale" % phys].astype(np.float32)
    sq = (sqk * (np.sqrt(np.float32(hd)) / np.float32(spec.init_std))) ** 2
    q = l2_norm(q) * sq.reshape(1, nh, hd)
    k = l2_norm(k)
    if emulate.f16_kv:
        k = f32_to_f16(k)
        v = f32_to_f16(v)
    gate_scale = weights["blk.%d.attn_gate_scale" % phys].astype(np.float32)
    sg = gate_scale * (np.sqrt(np.float32(spec.gate_init)) / np.float32(spec.init_std))
    gate = sigmoid(_mm(weights, "blk.%d.attn_gate" % phys, h, device, emulate)
                   * (sg ** 2)[None, :])
    window = spec.window if dory_map.step_kind(spec, phys) == dory_map.SLIDING else None
    if emulate.flash:
        out = flash_attention(q, k, v, nh, nkv, hd, window=window, positions=positions)
    else:
        groups = nh // nkv
        qh = np.swapaxes(q, 0, 1)  # (nh, T, hd): one score matrix per head
        kh = np.swapaxes(np.repeat(k, groups, axis=1), 0, 1)
        vh = np.swapaxes(np.repeat(v, groups, axis=1), 0, 1)
        scores = np.matmul(qh, np.swapaxes(kh, -1, -2)) / np.sqrt(np.float32(hd))
        blocked = attention_mask(positions, window)
        scores = np.where(blocked[None, :, :], np.float32("-inf"), scores)
        attn = softmax(scores, axis=-1)
        if not np.all(np.isfinite(attn)):
            raise ValueError("dory reference: non-finite attention weights at block %d" % phys)
        out = np.swapaxes(np.matmul(attn, vh), 0, 1).reshape(t, nq)
    cur = l2_norm(out * gate)
    return _mm(weights, "blk.%d.attn_output" % phys, cur, device, emulate)


# NVIDIA's published sampler for Dory 1.0 (generation_config.json plus the model card's llama-server
# line): temperature 1.0, top_p 0.95, top_k 0, min_p 0, repeat_penalty 1. Thinking and fast share it -
# only the chat template's generation prompt differs - so a comparison that changes these is comparing
# two different models' behaviour, not two implementations of one.
CARD_SAMPLING = {"temp": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0}


def sample_token(logits, temp=1.0, top_p=1.0, top_k=0, min_p=0.0, repeat_penalty=1.0,
                 history=(), rng=None):
    """One token from ``logits`` through the order llama.cpp's default chain uses.

    Penalties, then top_k, then top_p, then min_p, then temperature, then a draw. ``temp <= 0``
    is greedy and ignores the draw (and the RNG), which is the only setting two implementations
    can be compared on token for token: at temp 1.0 the token depends on the RNG stream.
    """
    z = np.asarray(logits, dtype=np.float64).copy()
    if repeat_penalty != 1.0 and len(history):
        for tok in sorted({int(t) for t in history}):
            if 0 <= tok < z.size:
                # llama.cpp divides a positive logit by the penalty and multiplies a negative one
                z[tok] = z[tok] / repeat_penalty if z[tok] > 0 else z[tok] * repeat_penalty
    if temp <= 0.0:
        return int(np.argmax(z))
    if 0 < top_k < z.size:
        cut = np.partition(z, z.size - top_k)[z.size - top_k]
        z[z < cut] = -np.inf
    order = np.argsort(-z, kind="stable")
    scaled = z[order] / float(temp)
    probs = np.exp(scaled - scaled.max())
    probs /= probs.sum()
    keep = np.ones(probs.size, dtype=bool)
    if top_p < 1.0:
        # the nucleus: every token whose mass is reached before top_p, head always included
        keep &= np.concatenate(([True], np.cumsum(probs)[:-1] < top_p))
    if min_p > 0.0:
        keep &= probs >= min_p * probs[0]
        keep[0] = True
    kept = np.where(keep, probs, 0.0)
    kept /= kept.sum()
    rng = np.random.default_rng(0) if rng is None else rng
    return int(order[int(rng.choice(kept.size, p=kept))])


def forward(token_ids, weights, spec, loops=None, device=None, emulate=DEFAULT_EMULATION, trace=None):
    """Reference logits for one prompt: ``(T, vocab)`` float32.

    Runs the ``dory.cpp`` graph: embedding lookup, the
    ``32 + 40k`` virtual layer order from ``kindi/dory.py`` with its loop
    boundary/end normalizations, per-channel residual blends, and the scaled
    untied head. No KV cache: the whole prompt is re-run per call, which is
    exact and slow (D3 work in ``docs/DORY.md``).

    ``trace``, when a list, receives the post-layer hidden state after each
    virtual layer (the graph's ``l_out`` callback names); it is a diagnostic
    for locating the first node that differs from the pinned binary.
    """
    ids = [int(t) for t in token_ids]
    if not ids:
        raise ValueError("dory reference: need at least one token")
    k = spec.loops if loops is None else int(loops)
    order = dory_map.physical_layers(spec, k)
    if len(order) != len(dory_map.plan(spec, k)):
        raise ValueError("dory reference: plan/physical order disagree")
    t = len(ids)
    h = np.ascontiguousarray(weights["token_embd"][np.asarray(ids)], dtype=np.float32)
    if trace is not None and not trace:
        trace.append(h.copy())       # the graph's inp_embd
    ni, nr = spec.n_input, spec.n_recurrent
    rec_end = ni + nr * k
    input_h = None
    positions = np.arange(t)
    for il, phys in enumerate(order):
        if il == ni:
            input_h = h.copy()
        if il >= ni and il < rec_end and (il - ni) % nr == 0:
            assert input_h is not None      # set above at il == ni, the first recurrent layer
            h = l2_norm(h + input_h)
        resid = h
        if dory_map.step_kind(spec, phys) == dory_map.MLP:
            h = _mlp(h, weights, phys, spec, device, emulate)
        else:
            h = _attn(h, weights, phys, spec, positions, device, emulate)
        h = residual_blend(resid, h, weights["blk.%d.residual_alpha" % phys],
                           spec.alpha_init, spec.init_std)
        if il >= ni and il < rec_end and (il + 1 - ni) % nr == 0:
            h = l2_norm(h)
        if trace is not None:
            trace.append(h.copy())   # l_out-<il>, after the loop-end norm
    if emulate.bf16_head:
        h = f32_to_bf16(h)
    logits = h @ weights["output"].T
    scale = (weights["logit_scale"].astype(np.float32) / np.float32(spec.init_std))[None, :]
    return np.ascontiguousarray(logits * scale, dtype=np.float32)


def greedy_decode(prefix_ids, n_new, weights, spec, loops=None, eog=None, device=None,
                  emulate=DEFAULT_EMULATION):
    """Greedy continuation of a prompt: ``n_new`` token ids (exact, slow).

    Re-runs :func:`forward` over the growing prefix per token (no KV cache),
    sampling ``argmax`` of the last position, stopping early at ``eog`` ids.
    """
    ids = [int(t) for t in prefix_ids]
    stop = set(int(t) for t in (eog or ()))
    out = []
    for _ in range(int(n_new)):
        logits = forward(ids, weights, spec, loops, device, emulate)
        nxt = int(np.argmax(logits[-1]))
        if nxt in stop:
            break
        ids.append(nxt)
        out.append(nxt)
    return out


def greedy_match(prefix_ids, want_ids, forward_fn, limit=None):
    """Match a greedy continuation against reference ids, stopping at the first miss.

    ``forward_fn`` maps the running id list to ``(positions, vocab)`` logits; the
    reference continuation is compared token by token, so a mismatch reports the
    step, both ids and the step's top-5 ids instead of running the whole golden.
    Returns ``matched`` (the identical prefix length), ``first_mismatch`` (a step
    index or None), the generated ids and the top-5 at a mismatch.
    """
    ids = [int(t) for t in prefix_ids]
    want = [int(t) for t in want_ids]
    n = len(want) if limit is None else min(len(want), int(limit))
    got = []
    for step in range(n):
        logits = forward_fn(ids)
        row = logits[-1]
        nxt = int(np.argmax(row))
        got.append(nxt)
        if nxt != want[step]:
            golden = int(want[step])
            return {"matched": step, "first_mismatch": step, "got": got,
                    "want": want[:step + 1],
                    "top5": [int(i) for i in np.argsort(row)[-5:][::-1]],
                    "top_logit": float(row[nxt]), "golden_logit": float(row[golden]),
                    "gap": float(row[nxt]) - float(row[golden]),
                    "golden_rank": 1 + int(np.sum(row > row[golden]))}
        ids.append(nxt)
    return {"matched": n, "first_mismatch": None, "got": got,
            "want": want[:n], "top5": None}


def compare_layer_traces(host_trace, device_trace, at=-1, tol=1e-6):
    """Compare two ``forward(..., trace=...)`` traces at one token position.

    Returns one row per traced node (``embd`` then ``l_out-<i>``), the first node whose
    maximum absolute difference is non-zero, the first above ``tol``, and the worst node.
    This is the arithmetic comparison used by ``--trace-compare``; it does not depend on
    a device, so a fake pair pins its naming and threshold rules.
    """
    if len(host_trace) != len(device_trace):
        raise ValueError("dory reference: traces have %d and %d nodes"
                         % (len(host_trace), len(device_trace)))
    rows = []
    for index, (host, device) in enumerate(zip(host_trace, device_trace, strict=True)):
        host = np.asarray(host, dtype=np.float32)
        device = np.asarray(device, dtype=np.float32)
        if host.shape != device.shape:
            raise ValueError("dory reference: trace node %d has shapes %s and %s"
                             % (index, host.shape, device.shape))
        if host.ndim < 1 or not -host.shape[0] <= at < host.shape[0]:
            raise ValueError("dory reference: trace position %d is outside %d rows"
                             % (at, host.shape[0] if host.ndim else 0))
        delta = np.abs(host[at] - device[at])
        rows.append({"index": index,
                     "layer": "embd" if index == 0 else "l_out-%d" % (index - 1),
                     "max_abs": float(delta.max()) if delta.size else 0.0,
                     "mean_abs": float(delta.mean()) if delta.size else 0.0,
                     "rms": float(np.sqrt(np.mean(delta * delta))) if delta.size else 0.0})
    first_nonzero = next((row for row in rows if row["max_abs"] > 0.0), None)
    first_above = next((row for row in rows if row["max_abs"] > float(tol)), None)
    worst = max(rows, key=lambda row: row["max_abs"]) if rows else None
    return {"rows": rows, "first_nonzero": first_nonzero, "first_above": first_above,
            "worst": worst, "at": at, "tol": float(tol)}


def compare_device_trace(gguf_path, token_ids, loops=None, device_name=None,
                         emulate=DEFAULT_EMULATION, q6v=False, at=-1, tol=1e-6, log=print):
    """Run the same prefix on the host and the Intel device and name the first differing node.

    The host weights are opened without a skip set, so the host arm can evaluate every
    projection while the device arm still takes its Q5_K/Q6_K matvecs.  The trace is taken at
    the last token position unless ``at`` says otherwise, and only that position is compared.
    """
    if not device_name:
        raise ValueError("dory reference: --trace-compare needs --device")
    spec = spec_of(gguf_path)
    if spec is None:
        raise ValueError("dory reference: %s does not satisfy the Dory metadata contract"
                         % gguf_path)
    device = DoryKQuantDevice(gguf_path, spec, device_name, q6v=q6v)
    try:
        log("trace: %d ids, loops %s, host vs %s (Q6 V %s)"
            % (len(token_ids), spec.loops if loops is None else loops, device.device_name,
               "device" if q6v else "host"))
        weights = open_gguf_weights(gguf_path, spec)
        host_trace, device_trace = [], []
        with _blas_limits():
            host_logits = forward(token_ids, weights, spec, loops, None, emulate, trace=host_trace)
            device_logits = forward(token_ids, weights, spec, loops, device, emulate,
                                    trace=device_trace)
        result = compare_layer_traces(host_trace, device_trace, at=at, tol=tol)
        log("%6s %-10s %12s %12s %12s" % ("node", "name", "max|d|", "mean|d|", "rms"))
        for row in result["rows"]:
            log("%6d %-10s %12.4e %12.4e %12.4e"
                % (row["index"], row["layer"], row["max_abs"], row["mean_abs"], row["rms"]))
        for key, label in (("first_nonzero", "first non-zero"),
                           ("first_above", "first above %.1e" % tol),
                           ("worst", "worst")):
            row = result[key]
            log("%s: %s" % (label, "none" if row is None else
                             "%s (node %d, max|d| %.4e)" % (row["layer"], row["index"],
                                                            row["max_abs"])))
        host_row = host_logits[-1]
        device_row = device_logits[-1]
        host_top = [int(i) for i in np.argsort(host_row)[-5:][::-1]]
        device_top = [int(i) for i in np.argsort(device_row)[-5:][::-1]]
        log("        logits: host top5 %s, device top5 %s, max|dlogit| %.4e"
            % (host_top, device_top, float(np.max(np.abs(host_row - device_row)))))
        result.update(host_top5=host_top, device_top5=device_top)
        return result
    finally:
        device.close()


def golden_cases(goldens_path, k=1, only=None):
    """The tracked golden runs for one loop count, optionally filtered by run name."""
    import json

    with open(goldens_path, encoding="utf-8") as f:
        doc = json.load(f)
    cases = []
    for run in doc.get("runs", []):
        if int(run.get("k", -1)) != int(k):
            continue
        prompt_ids = [int(x) for x in (run.get("prompt_ids") or [])]
        generated_ids = [int(x) for x in (run.get("generated_ids") or [])]
        if not prompt_ids or not generated_ids:
            raise ValueError("dory reference: golden %r has no prompt/generated ids"
                             % (run.get("name"),))
        cases.append({"name": run.get("name") or "k%d" % k,
                      "prompt": run.get("prompt", ""),
                      "prompt_ids": prompt_ids,
                      "generated_ids": generated_ids})
    if only:
        wanted = set(only)
        cases = [case for case in cases if case["name"] in wanted]
        missing = sorted(wanted - {case["name"] for case in cases})
        if missing:
            raise ValueError("dory reference: no golden run named %s at k=%d"
                             % (", ".join(missing), k))
    if not cases:
        raise ValueError("dory reference: %s has no golden runs at k=%d"
                         % (goldens_path, k))
    return cases


def compare_goldens(gguf_path, goldens_path, k=1, eager=False, log=print, device_name=None,
                    emulate=DEFAULT_EMULATION, limit=None, q6v=False, only=None):
    """Run every tracked prompt at one loop count and report match or first miss."""
    import time

    if eager and device_name:
        raise ValueError("dory reference: --device keeps the Q5_K/Q6_K weights in GGUF blocks on "
                         "the device; it cannot be combined with --eager")
    if q6v and not device_name:
        raise ValueError("dory reference: --device-q6v needs --device")
    spec = spec_of(gguf_path)
    if spec is None:
        raise ValueError("dory reference: %s does not satisfy the Dory metadata contract"
                         % gguf_path)
    cases = golden_cases(goldens_path, k, only=only)
    log("blas: %d thread(s)" % _blas_threads())
    device = DoryKQuantDevice(gguf_path, spec, device_name, q6v=q6v) if device_name else None
    try:
        t0 = time.time()
        weights = (load_gguf_weights(gguf_path, spec) if eager else
                   open_gguf_weights(gguf_path, spec, skip=device.keys if device else ()))
        if device is not None:
            log("kquant device: %s, %d Q5_K/Q6_K tensors, %.1f MiB, upload %.1f s (Q6 V %s)"
                % (device.device_name, len(device.keys), device.bytes / 1048576.0,
                   device.upload_seconds, "device" if q6v else "host"))
        tokens, tokenizer = gguf_vocab(gguf_path)
        log("goldens: %s, k=%d, %d prompt(s), %s, tokenizer %s, model loaded in %.1f s"
            % (goldens_path, k, len(cases), emulate, tokenizer or "?", time.time() - t0))
        sys.stdout.flush()

        def piece(token_id):
            try:
                return repr(detokenize([token_id], tokens))
            except Exception:      # a malformed piece is a display detail, not a match failure
                return "?"

        rows = []
        for case in cases:
            start = time.time()
            with _blas_limits():
                result = greedy_match(case["prompt_ids"], case["generated_ids"],
                                      lambda ids, w=weights: forward(ids, w, spec, k, device, emulate),
                                      limit=limit)
            result.update(name=case["name"], prompt=case["prompt"],
                          seconds=time.time() - start,
                          n_golden=len(case["generated_ids"]) if limit is None
                          else min(len(case["generated_ids"]), int(limit)))
            rows.append(result)
            head = "%s %r" % (case["name"], case["prompt"])
            if result["first_mismatch"] is None:
                log("  %s: MATCH %d/%d tokens in %.1f s"
                    % (head, result["matched"], result["n_golden"], result["seconds"]))
            else:
                step = result["first_mismatch"]
                log("  %s: MISMATCH at token %d (matched %d/%d): got %d %s %.4f, want %d %s "
                    "%.4f (rank %d, gap %.4f), top5 %s, %.1f s"
                    % (head, step, result["matched"], result["n_golden"],
                       result["got"][step], piece(result["got"][step]), result["top_logit"],
                       result["want"][step], piece(result["want"][step]), result["golden_logit"],
                       result["golden_rank"], result["gap"], result["top5"], result["seconds"]))
            sys.stdout.flush()
        matched = sum(1 for r in rows if r["first_mismatch"] is None)
        log("summary: %d/%d prompts matched all reference tokens at k=%d"
            % (matched, len(rows), k))
        sys.stdout.flush()
        return rows
    finally:
        if device is not None:
            device.close()


# --- GGUF loading (provisional name map; fails loudly until the file lands) ---

_LOGICAL_2D = ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output",
               "ffn_gate", "ffn_up", "ffn_down")
_LOGICAL_1D = ("residual_alpha", "attn_qk_scale", "attn_gate_scale",
               "ffn_gate_scale", "ffn_up_scale")

_CANDIDATES = {
    "token_embd": ["token_embd.weight"],
    "output": ["output.weight"],
    "logit_scale": ["output_scale.weight"],
}


def _block_candidates(phys, logical):
    """Candidate GGUF names for one per-block logical tensor (provisional)."""
    base = "blk.%d.%s" % (phys, logical)
    return [base + ".weight", base]


def _find_tensor(tensors, wanted):
    """The unique tensor info matching one of ``wanted`` names, else a loud error."""
    by_name = dict((n, (n, ne, ty, off)) for n, ne, ty, off in tensors)
    for name in wanted:
        if name in by_name:
            return by_name[name]
    raise ValueError("dory reference: no tensor named %s; block tensors on disk: %s"
                     % ("/".join(wanted),
                        ", ".join(sorted(n for n, _ne, _ty, _off in tensors)[:12])))


def _read_raw(gguf_path, g, info):
    """Read one tensor's stored bytes (no dequantization)."""
    name, ne, ty, off = info
    n = int(np.prod(np.asarray(ne, dtype=np.int64)))
    want = tensor_nbytes(int(ty), n)
    with open(gguf_path, "rb") as f:
        f.seek(g.data_start + int(off))
        raw = f.read(want)
    if len(raw) != want:
        raise ValueError("dory reference: short read on %s" % name)
    return raw


def _read_typed(gguf_path, g, info):
    """Read and dequantize one tensor to a float32 vector."""
    name, ne, ty, off = info
    n = int(np.prod(np.asarray(ne, dtype=np.int64)))
    raw = _read_raw(gguf_path, g, (name, ne, ty, off))
    return dequantize(raw, int(ty), n)


def _logical_shape(logical, p, spec, is_attn):
    """The ``(rows, cols)``/``(n,)`` logical shape of one per-block tensor."""
    e, nh, nkv, hd, ff = spec.embd, spec.heads, spec.heads_kv, spec.key_len, spec.ffn
    nq, nkv_w = nh * hd, nkv * hd
    shapes_2d = {
        "attn_q": (nq, e), "attn_k": (nkv_w, e), "attn_v": (nkv_w, e),
        "attn_gate": (nq, e), "attn_output": (e, nq),
        "ffn_gate": (ff, e), "ffn_up": (ff, e), "ffn_down": (e, ff),
    }
    shapes_1d = {
        "residual_alpha": (e,), "attn_qk_scale": (nq,), "attn_gate_scale": (nq,),
        "ffn_gate_scale": (ff,), "ffn_up_scale": (ff,),
    }
    _ = (p, is_attn)
    if logical in shapes_2d:
        return shapes_2d[logical]
    return shapes_1d[logical]


def _open_gguf(gguf_path):
    """The GGUF index, after checking that it declares the architecture this file models."""
    from kindi.gguf import GGUF  # deferred: keeps module import light for tests

    g = GGUF(gguf_path)
    if (g.kv.get("general.architecture") or "") != "dory":
        raise ValueError("dory reference: %s declares architecture %r, not dory"
                         % (gguf_path, g.kv.get("general.architecture")))
    return g


def _global_infos(g):
    """logical -> tensor info for the three file-wide tensors (embedding, head, logit scale)."""
    return {logical: _find_tensor(g.tensors, wanted) for logical, wanted in _CANDIDATES.items()}


def _tensor_role(key):
    """The logical role (last dotted segment) of a block-tensor key, e.g. ``ffn_down``.

    This names what the tensor does in the block, not how its GGUF filename happens to end;
    the Q6_K device upload uses it to select ``ffn_down`` (always) and ``attn_v`` (opt-in).
    """
    name = str(key)
    if name.endswith(".weight"):
        name = name[:-7]
    return name.rsplit(".", 1)[-1]


def _block_infos(g, spec, phys):
    """``{key: (info, shape)}`` for one physical block's tensors, in the order ``forward`` applies them."""
    is_attn = dory_map.step_kind(spec, phys) != dory_map.MLP
    block = [t for t in g.tensors if t[0].startswith("blk.%d." % phys)]
    names = ["residual_alpha"] + [
        logical for logical in list(_LOGICAL_2D) + list(_LOGICAL_1D)
        if logical != "residual_alpha" and logical.startswith("attn") == is_attn
    ]
    return {"blk.%d.%s" % (phys, logical):
            (_find_tensor(block, _block_candidates(phys, logical)),
             _logical_shape(logical, phys, spec, is_attn))
            for logical in names}


def _reshape_wide(vec, embd, what):
    """Reshape an embedding/head vector to ``(rows, embd)``, refusing a width the spec cannot explain."""
    if embd <= 0 or vec.size % embd:
        raise ValueError("dory reference: %s has %d values, not a multiple of embd=%d"
                         % (what, vec.size, embd))
    return vec.reshape(-1, embd)


def load_gguf_weights(gguf_path, spec):
    """Dequantize the released GGUF into logical ``forward`` weights, all at once.

    Eager: on the released 4B file the f32 copy is about 16 GiB and does not fit
    next to everything else on this host, which is why :func:`open_gguf_weights`
    (one physical block at a time) exists. This function stays for small packs,
    synthetic fixtures and comparisons that can afford the whole model.

    PROVISIONAL tensor-name map (best guesses from ``dory.cpp``'s tensor
    slots): every miss raises ``ValueError`` naming the logical tensor, the
    candidates tried and the block's actual on-disk names, so the first run
    against the released file corrects the map instead of guessing silently.
    """
    g = _open_gguf(gguf_path)
    weights = {}
    for logical, info in _global_infos(g).items():
        weights[logical] = _read_typed(gguf_path, g, info)
    for logical in ("token_embd", "output"):
        weights[logical] = _reshape_wide(weights[logical], spec.embd, logical)
    n_phys = spec.n_input + spec.n_recurrent + spec.n_output
    for phys in range(n_phys):
        for key, (info, shape) in _block_infos(g, spec, phys).items():
            vec = _read_typed(gguf_path, g, info)
            if vec.size != int(np.prod(shape)):
                raise ValueError("dory reference: %s has %d values, expected %s for %s"
                                 % (info[0], vec.size, shape, key))
            weights[key] = vec.reshape(shape)
    return weights


class StreamingWeights(object):
    """The logical weights of the released GGUF, one physical block in float32 at a time.

    ``forward`` applies one physical block at a time - its attention or MLP
    sublayer, then that block's residual blend - so only that block has to be
    dequantized to be used. This holder keeps the three file-wide tensors (token
    embedding, output head and logit scale, about 2.7 GiB together on the
    released file) and loads a block on first access, dropping the previous one
    when the next is asked for. The resident set is therefore the wide tensors
    plus one block, instead of the whole 4B model in f32 (~16 GiB).

    A block revisited by another loop pass is read and dequantized again: the
    result is identical to the eager path, at the cost of repeating that block's
    read. That is why a short decode is the target here; a long one wants the
    eager path on a host that fits it, or a real engine (D3 in docs/DORY.md).
    One thread of control only: reads share a file handle and one block cache.
    """

    def __init__(self, gguf_path, spec, skip=()):
        self.path, self.spec = gguf_path, spec
        self._skip = set(skip)
        self.g = _open_gguf(gguf_path)
        self._wide = {logical: _read_typed(gguf_path, self.g, info)
                      for logical, info in _global_infos(self.g).items()}
        for logical in ("token_embd", "output"):
            self._wide[logical] = _reshape_wide(self._wide[logical], spec.embd, logical)
        self._phys = None
        self._block = {}
        self.loads = 0            # blocks dequantized so far; a revisit counts again

    def block(self, phys):
        """The tensors of one physical block, dequantized if it is not the resident one."""
        if self._phys != phys:
            self._block = {}
            for key, (info, shape) in _block_infos(self.g, self.spec, phys).items():
                if key in self._skip:
                    continue
                vec = _read_typed(self.path, self.g, info)
                if vec.size != int(np.prod(shape)):
                    raise ValueError("dory reference: %s has %d values, expected %s for %s"
                                     % (info[0], vec.size, shape, key))
                self._block[key] = vec.reshape(shape)
            self._phys = phys
            self.loads += 1
        return self._block

    def __getitem__(self, key):
        if key in self._wide:
            return self._wide[key]
        if key in self._skip:
            raise KeyError("dory reference: %s is on the device; use its matmul" % key)
        return self.block(int(key.split(".")[1]))[key]      # "blk.<phys>.<logical>"


def open_gguf_weights(gguf_path, spec, skip=()):
    """``forward`` weights read one physical block at a time (see :class:`StreamingWeights`)."""
    return StreamingWeights(gguf_path, spec, skip)


class DoryKQuantDevice(object):
    """The released file's Q5_K and Q6_K matrices resident on an Intel GPU.

    252 of the 288 2-D tensors are Q5_K; the 18 Q6_K ``ffn_down`` matrices are uploaded too.
    The 18 Q6_K attention-V matrices stay on the host by default; ``q6v=True`` uploads them as
    well for the attention-V experiment.  Uploading the blocks once keeps their GGUF layout on
    the device, so :func:`forward` never materializes their float32 copies.  Q5_K and Q6_K share
    one OpenCL context and queue, and closing the Q5 owner also closes a live Q6 child; the BF16
    embeddings/head and the nGPT arithmetic stay on the host.
    """

    def __init__(self, gguf_path, spec, device_name=None, q6v=False):
        import time

        from kindi.intel_q5k import Q5KMatVec
        from kindi.intel_q6k import Q6KMatVec

        start = time.time()
        self.g = _open_gguf(gguf_path)
        self.q5 = Q5KMatVec(device_name=device_name)
        self.q6 = None
        self.device_name = self.q5.device_name
        self.keys = set()
        seen = set()
        try:
            # One device session: the Q6 kernel compiles on the Q5 context/queue rather than
            # opening a second context for the six Q6 projections per loop.
            self.q6 = Q6KMatVec(device_name=device_name, share=self.q5)
            for phys in range(spec.n_input + spec.n_recurrent + spec.n_output):
                for key, (info, shape) in _block_infos(self.g, spec, phys).items():
                    ty = int(info[2])
                    if ty not in (Q5_K, Q6_K) or len(shape) != 2 or key in seen:
                        continue
                    role = _tensor_role(key)
                    if ty == Q6_K and role != "ffn_down" and not (q6v and role == "attn_v"):
                        continue
                    raw = _read_raw(gguf_path, self.g, info)
                    target = self.q5 if ty == Q5_K else self.q6
                    target.add(key, raw, shape[0], shape[1])
                    seen.add(key)
                    self.keys.add(key)
        except BaseException:
            self.close()
            raise
        self.q6v = bool(q6v)
        self.upload_seconds = time.time() - start

    @property
    def bytes(self):
        return self.q5.bytes + (self.q6.bytes if self.q6 is not None else 0)

    @property
    def calls(self):
        return self.q5.calls + (self.q6.calls if self.q6 is not None else 0)

    def has(self, key):
        return key in self.keys

    def matmul(self, key, x):
        if self.q5.has(key):
            return self.q5.matmul(key, x)
        if self.q6 is not None and self.q6.has(key):
            return self.q6.matmul(key, x)
        raise KeyError("dory reference: %s is not on the device" % key)

    def close(self):
        # The Q5 owner closes its live Q6 child before releasing the shared context/queue.
        self.q5.close()
        self.q6 = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def peak_rss_mb():
    """Peak resident set size of this process, MiB, or None where the platform gives no cheap read."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # handle widths matter here: with default int argtypes the 64-bit pseudo-handle is
        # truncated and the call fails, so give the prototypes explicitly
        read = getattr(kernel32, "K32GetProcessMemoryInfo", None) or ctypes.WinDLL(
            "psapi").GetProcessMemoryInfo
        read.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), wintypes.DWORD]
        read.restype = wintypes.BOOL
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        info = _PMC()
        info.cb = ctypes.sizeof(_PMC)
        ok = read(kernel32.GetCurrentProcess(), ctypes.byref(info), info.cb)
        return info.PeakWorkingSetSize / 1048576.0 if ok else None
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except (ImportError, AttributeError, OSError):
        return None


def main(argv=None):
    """CLI for the D1 comparison: decode a prompt's ids and print the first token (greedy by default)."""
    import argparse
    import time

    ap = argparse.ArgumentParser(description="Dory 1.0 reference forward (streaming loader by default)")
    ap.add_argument("--model", required=True, help="the released dory GGUF")
    ap.add_argument("--ids", default=None, help='prompt token ids, e.g. "1784, 8961, 1307"')
    ap.add_argument("--goldens", default=None,
                    help="goldens.json to compare every prompt at --k (implies greedy, no sampling)")
    ap.add_argument("--k", type=int, default=1, help="loop count of the golden runs to compare (default 1)")
    ap.add_argument("--n-new", type=int, default=1, help="tokens to generate (default 1)")
    ap.add_argument("--loops", type=int, default=None,
                    help="recurrent loops (default: the file's own; NVIDIA recommends 2)")
    ap.add_argument("--temp", type=float, default=0.0, help="temperature; 0 = greedy (default)")
    ap.add_argument("--top-p", type=float, default=1.0, help="top_p; 1.0 = off (default)")
    ap.add_argument("--top-k", type=int, default=0, help="top_k; 0 = off (default)")
    ap.add_argument("--min-p", type=float, default=0.0, help="min_p; 0 = off (default)")
    ap.add_argument("--repeat-penalty", type=float, default=1.0, help="1.0 = off (default)")
    ap.add_argument("--seed", type=int, default=0, help="sampler seed (only used when temp > 0)")
    ap.add_argument("--card-sampling", action="store_true",
                    help="NVIDIA's published sampler: temp 1.0, top_p 0.95, top_k 0, min_p 0, repeat 1")
    ap.add_argument("--eager", action="store_true", help="dequantize the whole model up front (~16 GiB)")
    ap.add_argument("--device", default=None,
                    help="Intel GPU name (e.g. Arc) for the Q5_K matvecs; other tensors stay host")
    ap.add_argument("--device-q6v", action="store_true",
                    help="also route Q6_K attention-V through the device (default: host)")
    ap.add_argument("--trace-compare", action="store_true",
                    help="for --ids, run host and device forwards and name the first differing layer")
    ap.add_argument("--only", default=None,
                    help="with --goldens, compare only these run names (comma-separated)")
    ap.add_argument("--text", action="store_true", help="detokenize the continuation with the file's vocabulary")
    ap.add_argument("--expect", default=None,
                    help="reference continuation text to compare (implies --text)")
    ap.add_argument("--logits-out", default=None, help="write the last position's logits as .npy")
    ap.add_argument("--emulate", default="all",
                    help="pinned-binary rounding to apply: all, none, or a comma list of "
                         "q8k, bf16-head, f16-kv, flash (default all)")
    ap.add_argument("--limit", type=int, default=None,
                    help="compare at most this many reference tokens per golden prompt")
    args = ap.parse_args(argv)
    emulate = _emulation_from_names(args.emulate)

    if args.card_sampling:
        args.temp = CARD_SAMPLING["temp"]
        args.top_p = CARD_SAMPLING["top_p"]
        args.top_k = CARD_SAMPLING["top_k"]
        args.min_p = CARD_SAMPLING["min_p"]
        args.repeat_penalty = CARD_SAMPLING["repeat_penalty"]

    if args.device and args.eager:
        raise SystemExit("kindi: --device keeps the Q5_K weights in GGUF blocks on the device; "
                         "it cannot be combined with --eager")
    if args.device_q6v and not args.device:
        raise SystemExit("kindi: --device-q6v needs --device")
    only = None
    if args.only:
        only = [name.strip() for name in args.only.split(",") if name.strip()]
    if args.goldens:
        if args.ids:
            raise SystemExit("kindi: give --ids or --goldens, not both")
        if args.trace_compare:
            raise SystemExit("kindi: --trace-compare takes --ids, not --goldens")
        rows = compare_goldens(args.model, args.goldens, k=args.k, eager=args.eager,
                               device_name=args.device, emulate=emulate, limit=args.limit,
                               q6v=args.device_q6v, only=only)
        return 1 if any(r["first_mismatch"] is not None for r in rows) else 0
    if not args.ids:
        raise SystemExit("kindi: give --ids or --goldens")
    if only:
        raise SystemExit("kindi: --only filters --goldens; it does not apply to --ids")
    ids = [int(x) for x in args.ids.replace(",", " ").split()]
    spec = spec_of(args.model)
    if spec is None:
        raise SystemExit("kindi: %s does not satisfy the Dory metadata contract; run `kindi loop-info %s`"
                         % (args.model, args.model))
    if args.trace_compare:
        try:
            compare_device_trace(args.model, ids, loops=args.loops, device_name=args.device,
                                 emulate=emulate, q6v=args.device_q6v)
        except ValueError as exc:
            raise SystemExit("kindi: %s" % exc) from exc
        return 0
    device = DoryKQuantDevice(args.model, spec, args.device, q6v=args.device_q6v) if args.device else None
    try:
        print("blas: %d thread(s)" % _blas_threads(), flush=True)
        t0 = time.time()
        w = (load_gguf_weights(args.model, spec) if args.eager else
             open_gguf_weights(args.model, spec, skip=device.keys if device else ()))
        t1 = time.time()
        print("loaded %s in %.1f s" % ("eagerly" if args.eager else "one block at a time", t1 - t0),
              flush=True)
        if device is not None:
            print("kquant device: %s, %d Q5_K/Q6_K tensors, %.1f MiB, upload %.1f s (Q6 V %s)"
                  % (device.device_name, len(device.keys), device.bytes / 1048576.0,
                     device.upload_seconds, "device" if args.device_q6v else "host"), flush=True)
        print("sampler: temp %g top_p %g top_k %d min_p %g repeat %g seed %d; loops %s; %s"
              % (args.temp, args.top_p, args.top_k, args.min_p, args.repeat_penalty, args.seed,
                 args.loops if args.loops is not None else spec.loops, emulate), flush=True)

        rng = np.random.default_rng(args.seed)
        seq = list(ids)
        logits = None
        top = []
        t2 = time.time()
        for step in range(max(1, args.n_new)):
            t_step = time.time()
            with _blas_limits():
                logits = forward(seq, w, spec, args.loops, device, emulate)
            if step == 0:
                top = [int(i) for i in np.argsort(logits[-1])[-5:][::-1]]
            seq.append(sample_token(logits[-1], args.temp, args.top_p, args.top_k, args.min_p,
                                    args.repeat_penalty, seq, rng))
            print("step %d/%d: token %d over %d ids in %.1f s"
                  % (step + 1, max(1, args.n_new), seq[-1], len(seq) - 1, time.time() - t_step),
                  flush=True)
        t3 = time.time()
        print("decode: %d prompt ids + %d new in %.1f s; first token %d; top5 %s"
              % (len(ids), max(1, args.n_new), t3 - t2, seq[len(ids)], top), flush=True)
        if args.n_new > 1:
            print("continuation: %s" % (seq[len(ids):],), flush=True)
        if args.text or args.expect is not None:
            tokens, tok_model = gguf_vocab(args.model)
            text = detokenize(seq[len(ids):], tokens)
            print("prompt text (%s vocab): %r" % (tok_model or "?", detokenize(ids, tokens)), flush=True)
            print("continuation text: %r" % (text,), flush=True)
            if args.expect is not None:
                ok = text.strip() == args.expect.strip()
                print("reference: %r -> %s" % (args.expect, "MATCH" if ok else "MISMATCH"), flush=True)
                if not ok:
                    got, want = text.strip(), args.expect.strip()
                    at = next((i for i, (a, b) in enumerate(zip(got, want, strict=False)) if a != b),
                              min(len(got), len(want)))
                    print("first difference at char %d: %r vs %r"
                          % (at, got[max(0, at - 20):at + 20], want[max(0, at - 20):at + 20]), flush=True)
        if args.logits_out and logits is not None:
            np.save(args.logits_out, logits[-1])
            print("last logits written to %s" % args.logits_out)
        if isinstance(w, StreamingWeights):
            print("blocks dequantized: %d" % w.loads)
        if device is not None:
            print("kquant device calls: %d" % device.calls)
        rss = peak_rss_mb()
        if rss is not None:
            print("peak RSS: %.0f MiB" % rss)
        return 0
    finally:
        if device is not None:
            device.close()


def spec_of(gguf_path):
    """The ``DorySpec`` a GGUF file declares (one read, shared by the CLI's two loaders)."""
    from kindi.gguf import GGUF

    return dory_map.spec_from_gguf(GGUF(gguf_path))


def synthetic_weights(rng, spec):
    """Tiny random logical weights with the right shapes (for tests only)."""
    # default_rng, not the C-level RandomState (invisible to Pylint): this default is only the
    # unseeded case, so the stream change costs nothing - callers that care pass `rng`.
    rnd = np.random.default_rng() if rng is None else rng
    e = spec.embd
    weights = {
        "token_embd": (0.1 * rnd.standard_normal((32, e))).astype(np.float32),
        "output": (0.1 * rnd.standard_normal((32, e))).astype(np.float32),
        "logit_scale": np.abs(0.5 + 0.1 * rnd.standard_normal((32),)).astype(np.float32),
    }
    n_phys = spec.n_input + spec.n_recurrent + spec.n_output
    for p in range(n_phys):
        is_attn = dory_map.step_kind(spec, p) != dory_map.MLP
        weights["blk.%d.residual_alpha" % p] = (
            0.5 + 0.1 * rnd.standard_normal((e,))).astype(np.float32)
        for logical in (_LOGICAL_2D + _LOGICAL_1D):
            if logical == "residual_alpha":
                continue
            wants_attn = logical.startswith("attn")
            if wants_attn != is_attn:
                continue
            shape = _logical_shape(logical, p, spec, is_attn)
            scale = 0.1 if "scale" not in logical else 1.0
            vec = rnd.standard_normal((int(np.prod(shape)),)).astype(np.float32)
            if "scale" in logical:
                vec = np.abs(0.5 + 0.1 * vec)
            weights["blk.%d.%s" % (p, logical)] = (scale * vec).reshape(shape)
    return weights


DoryQ5Device = DoryKQuantDevice   # old name, kept for callers of the reference tool

__all__ = [
    "Q5_K", "Q6_K", "BF16", "F32", "F16", "SUPPORTED_TYPES", "L2_EPS",
    "dequantize", "tensor_nbytes", "detokenize", "gguf_vocab", "BYTE_DECODER",
    "l2_norm", "silu", "sigmoid", "softmax", "flash_attention",
    "rope_apply", "residual_blend", "forward", "greedy_decode", "greedy_match",
    "Emulation", "DEFAULT_EMULATION", "f32_to_bf16", "f32_to_f16", "quantize_q8k",
    "golden_cases", "compare_goldens", "compare_layer_traces", "compare_device_trace",
    "load_gguf_weights", "open_gguf_weights", "StreamingWeights", "DoryKQuantDevice", "DoryQ5Device",
    "synthetic_weights",
    "CARD_SAMPLING", "sample_token",
    "peak_rss_mb", "spec_of", "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
