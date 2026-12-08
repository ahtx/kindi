# SPDX-License-Identifier: AGPL-3.0-only
"""The Dory K-quant reference forward: exact dequant wiring plus the nGPT math.

All synthetic here; the released file was read on 2026-11-29 (tensor map
matched, one 4-token forward ran), so the 4/4 k=1 gate against the pinned
binary stays open and is not claimed. These tests pin
the transcription of ``src/models/dory.cpp`` at ``1c3cdd2``
(``tools/dory_reference.py``): the L2 norm is the reference's
``build_gdn_l2_norm`` composition and RoPE is NeoX split-half, both read from
that revision's own tree.
"""
import os

import numpy as np
import pytest

from kindi import dory as dory_map
from tools import dory_reference as ref

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tiny_spec():
    # 1 input + 2 recurrent + 1 output physical blocks:
    # S (attn-swa), - (mlp), * (attn-full), - (mlp).
    return dory_map.DorySpec(
        arch="dory", name="Dory1.0-4B test",
        n_input=1, n_recurrent=2, n_output=1, loops=2, kv_mode="per_loop",
        pattern="S-*-", profile=[2, 0, 1, 0],
        theta_1=10000.0, theta_2=1000.0, window=8,
        embd=16, heads=2, heads_kv=1, key_len=4, value_len=4, ffn=32,
        context=64, init_std=0.02, alpha_init=0.05, gate_init=50.0,
    )


def f16_bytes(value):
    return np.asarray([value], dtype="<f2").tobytes()


def test_bf16_widens_exactly():
    assert ref.dequantize(b"\x80\x3f", ref.BF16, 1)[0] == pytest.approx(1.0)
    assert ref.dequantize(b"\x00\x00", ref.BF16, 1)[0] == pytest.approx(0.0)


def test_bf16_head_rounding_is_nearest_with_even_ties():
    one = np.float32(1.0)
    bits = one.view(np.uint32)
    # halfway between BF16 1.0 (0x3f80) and 1.0078125 (0x3f81): the even one wins
    half = np.array([bits + 0x8000, bits + 0x8000 + 1], dtype=np.uint32).view(np.float32)
    got = ref.f32_to_bf16(half)
    assert got[0] == one
    assert got[1] == np.float32(1.0078125)            # 0x3f81, the odd lower half rounded up
    assert np.array_equal(ref.f32_to_bf16(np.array([-0.0, np.inf], np.float32)),
                          np.array([-0.0, np.inf], np.float32))


def test_f16_kv_rounding_is_nearest_even():
    values = np.array([1.0 + 2.0 ** -11, 1.0 + 3.0 * 2.0 ** -11, 65504.0, 1e-8], np.float32)
    got = ref.f32_to_f16(values)
    assert got[0] == np.float32(1.0)                 # exact halfway, even mantissa
    assert got[1] == np.float32(1.0 + 2.0 ** -9)     # next even mantissa upward
    assert got[2] == np.float32(65504.0)
    assert got[3] == np.float32(0.0)


def test_q8k_matches_the_reference_quantizer_on_a_known_block():
    # max is -2: iscale = 63.5, values map to [-127, 127] and back within one iscale step
    x = np.zeros((2, 256), dtype=np.float32)
    x[0, 0], x[0, 1] = -2.0, 1.0
    x[1, 3] = 0.0
    got = ref.quantize_q8k(x)
    assert got[0, 0] == np.float32(-2.0)
    assert got[0, 1] == np.float32(64.0 / 63.5)
    assert np.array_equal(got[1], np.zeros(256, dtype=np.float32))   # zero block stays zero
    assert np.allclose(got[0, 2:], 0.0)


def test_q8k_rounds_each_256_block_independently():
    x = np.zeros((1, 512), dtype=np.float32)
    x[0, 0], x[0, 300] = -1.0, -4.0
    got = ref.quantize_q8k(x)
    # block 0 reconstructs -1 exactly; block 1's own max keeps -4 exact
    assert got[0, 0] == np.float32(-1.0)
    assert got[0, 300] == np.float32(-4.0)
    unchanged = np.arange(12, dtype=np.float32)
    assert np.array_equal(ref.quantize_q8k(unchanged), unchanged)      # not a K-quant width


def test_f32_copies():
    raw = np.asarray([1.5, -2.0], dtype="<f4").tobytes()
    assert np.allclose(ref.dequantize(raw, ref.F32, 2), [1.5, -2.0])


def test_q6_k_hand_block_is_minus_32():
    # d=1, every int8 scale 1, every 6-bit code 0 -> 1*1*(0-32).
    raw = b"\x00" * 128 + b"\x00" * 64 + b"\x01" * 16 + f16_bytes(1.0)
    assert len(raw) == 210
    out = ref.dequantize(raw, ref.Q6_K, 256)
    assert out.shape == (256,)
    assert np.allclose(out, -32.0)


def test_q5_k_hand_block_is_minus_1():
    # d=1, dmin=1, every scale/min group 1 (the cascade packing), codes 0.
    scales = bytearray(12)
    for k in range(4):
        scales[k] = 1
        scales[k + 4] = 1
    for k in range(4):
        scales[k + 8] = 0x11
    raw = f16_bytes(1.0) + f16_bytes(1.0) + bytes(scales) + b"\x00" * 32 + b"\x00" * 128
    assert len(raw) == 176
    out = ref.dequantize(raw, ref.Q5_K, 256)
    assert out.shape == (256,)
    assert np.allclose(out, -1.0)


def test_q5_k_and_q6_k_match_the_verified_k_quant_decoder():
    from kindi.qwen4exp_quant import decode as direct

    rng = np.random.RandomState(7)
    for ty, size in ((ref.Q5_K, 176), (ref.Q6_K, 210)):
        raw = rng.randint(0, 256, size=size).astype(np.uint8).tobytes()
        assert np.array_equal(ref.dequantize(raw, ty, 256), direct(ty, raw, 256))


def test_dequantize_refuses_unknown_types_and_short_reads():
    with pytest.raises(ValueError, match="unsupported GGUF type 42"):
        ref.dequantize(b"\x00" * 18, 42, 32)
    with pytest.raises(ValueError, match="buffer is smaller than requested size"):
        ref.dequantize(b"\x00" * 10, ref.Q6_K, 256)


def test_l2_norm_is_unit_and_scale_invariant():
    rng = np.random.RandomState(3)
    x = rng.standard_normal((5, 16)).astype(np.float32)
    n = ref.l2_norm(x)
    assert np.allclose(np.sum(n * n, axis=-1), 1.0, atol=1e-6)
    assert np.allclose(ref.l2_norm(3.0 * x), n, atol=1e-6)
    assert np.all(np.isfinite(ref.l2_norm(np.zeros((2, 8), dtype=np.float32))))


def test_residual_blend_with_zero_alpha_returns_the_normalized_residual():
    rng = np.random.RandomState(5)
    resid = rng.standard_normal((4, 16)).astype(np.float32)
    out = rng.standard_normal((4, 16)).astype(np.float32)
    got = ref.residual_blend(resid, out, np.zeros(16, dtype=np.float32), 0.05, 0.02)
    assert np.allclose(got, ref.l2_norm(ref.l2_norm(resid)), atol=1e-6)
    neg = ref.residual_blend(resid, out, -np.ones(16, dtype=np.float32), 0.05, 0.02)
    pos = ref.residual_blend(resid, out, np.ones(16, dtype=np.float32), 0.05, 0.02)
    assert np.allclose(neg, pos)  # the reference takes abs(alpha)


def test_rope_at_position_zero_is_the_identity():
    rng = np.random.RandomState(11)
    x = rng.standard_normal((3, 2, 8)).astype(np.float32)
    assert np.allclose(ref.rope_apply(x, [0, 0, 0], 10000.0), x, atol=1e-6)


def test_rope_moves_with_position_and_base():
    rng = np.random.RandomState(13)
    x = rng.standard_normal((2, 2, 8)).astype(np.float32)
    one = ref.rope_apply(x, [0, 1], 10000.0)
    assert not np.allclose(one[1], x[1])
    assert np.allclose(one[0], x[0], atol=1e-6)
    other = ref.rope_apply(x, [0, 1], 1000.0)
    assert not np.allclose(one[1], other[1])


@pytest.mark.parametrize("base", (10000.0, 10000000.0))
def test_rope_is_neox_split_half_at_the_reference_frequency(base):
    """Dory is LLAMA_ROPE_TYPE_NEOX: pair i with i + head_dim/2 at -2i/head_dim."""
    hd = 8
    x = np.zeros((1, 1, hd), dtype=np.float32)
    x[0, 0, 1] = 1.0
    out = ref.rope_apply(x, [3], base)
    # pair 1 is (element 1, element 5); its angle is 3 * base**(-2/8)
    theta = np.float32(3.0) * (np.float32(base) ** np.float32(-2.0 / hd))
    assert out[0, 0, 1] == pytest.approx(float(np.cos(theta)), abs=2e-6)
    assert out[0, 0, 5] == pytest.approx(float(np.sin(theta)), abs=2e-6)
    # NORM mode would rotate (0, 1) and use -1/head_dim; both are ruled out here
    assert out[0, 0, 0] == 0.0 and out[0, 0, 4] == 0.0
    assert abs(out[0, 0, 5]) > 0.01


def _scalar_gdn_l2(row, eps=1e-6):
    """``build_gdn_l2_norm`` for one row, in ggml's order: f32 squares, double sum, eps/n, post-scale."""
    n = len(row)
    total = 0.0
    for value in row:
        value = np.float32(value)
        total += float(np.float32(value * value))      # xi*xi is f32, then widened to ggml_float (double)
    mean = np.float32(total / n)                       # const float mean = sum/ne00
    scale = np.float32(1.0) / np.sqrt(mean + np.float32(eps) / np.float32(n))
    inv_sqrt_n = np.float32(1.0) / np.sqrt(np.float32(n))
    return np.array([np.float32(np.float32(v * scale) * inv_sqrt_n) for v in row], dtype=np.float32)


def test_l2_norm_is_bit_exact_to_the_scalar_build_gdn_l2_norm():
    rng = np.random.RandomState(17)
    for factor in (0.01, 1.0, 10.0):
        x = (factor * rng.standard_normal((3, 32))).astype(np.float32)
        want = np.stack([_scalar_gdn_l2(row) for row in x])
        assert np.array_equal(ref.l2_norm(x), want)
    for width in (256, 2560, 4096, 7168):      # the widths forward() actually normalizes
        x = rng.standard_normal((1, width)).astype(np.float32)
        assert np.array_equal(ref.l2_norm(x), np.stack([_scalar_gdn_l2(x[0])]))
    # eps is inside the root, not a floor: a vector far below eps is shrunk
    small = ref.l2_norm(np.full((1, 16), 1e-4, dtype=np.float32))
    assert np.allclose(small, 1e-4 / np.sqrt(16 * 1e-8 + 1e-6), rtol=1e-5)
    assert float(np.linalg.norm(small)) < 0.5


@pytest.mark.parametrize("hd,base", ((8, 10000.0), (256, 10000000.0)))
def test_rope_angles_are_ggmls_running_theta_not_the_closed_form(hd, base):
    got = ref._rope_angles([31.0], hd, base)
    theta = np.float32(31.0)
    step = np.float32(base) ** np.float32(-2.0 / hd)
    for i in range(hd // 2):
        assert got[0, i] == theta                    # same f32 multiply sequence
        theta = np.float32(theta * step)
    closed = np.float32(31.0) * np.power(
        np.float32(base), np.float32(-2.0) * np.arange(hd // 2, dtype=np.float32) / np.float32(hd))
    assert not np.array_equal(got[0], closed)         # the order is observable in f32


def test_forward_is_deterministic_and_loop_count_changes_the_function():
    spec = tiny_spec()
    weights = ref.synthetic_weights(np.random.RandomState(21), spec)
    ids = [1, 5, 9]
    once = ref.forward(ids, weights, spec, loops=1)
    twice = ref.forward(ids, weights, spec, loops=1)
    assert once.shape == (3, 32) and np.all(np.isfinite(once))
    assert np.array_equal(once, twice)
    other_k = ref.forward(ids, weights, spec, loops=2)
    assert other_k.shape == (3, 32)
    assert not np.allclose(once, other_k)


def test_emulation_stages_are_independently_selectable():
    spec = tiny_spec()
    weights = ref.synthetic_weights(np.random.RandomState(41), spec)
    ids = [1, 5, 9]
    plain = ref.forward(ids, weights, spec, emulate=ref.Emulation.none())
    assert np.array_equal(plain, ref.forward(ids, weights, spec, emulate=ref.Emulation.none()))
    for stage in ({"bf16_head": True}, {"f16_kv": True},
                  {"f16_kv": True, "flash": True}):
        kwargs = {"q8k": False, "bf16_head": False, "f16_kv": False, "flash": False}
        kwargs.update(stage)
        assert not np.array_equal(ref.forward(ids, weights, spec, emulate=ref.Emulation(**kwargs)),
                                  plain)
    assert ref._emulation_from_names("q8k,f16-kv") == ref.Emulation(q8k=True, f16_kv=True,
                                                                    bf16_head=False, flash=False)
    assert ref._emulation_from_names("flash") == ref.Emulation(f16_kv=True, flash=True,
                                                              q8k=False, bf16_head=False)
    assert ref._emulation_from_names("none") == ref.Emulation.none()
    assert ref._emulation_from_names("all") == ref.Emulation.all()
    with pytest.raises(ValueError, match="unknown emulation"):
        ref._emulation_from_names("q8")


def test_flash_attention_rounds_q_and_accumulates_v_in_f16():
    # One head, two values per head.  The first query sees only key 0, so its
    # output is the F16-rounded V row regardless of Q/K.  Equal scores at the
    # second query make every online weight 1, so the output is the sequential
    # F16 accumulator divided by the (exactly representable) count.
    q = np.array([[[3.0, -1.0]], [[1.0, 2.0]]], dtype=np.float32)
    k = np.array([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=np.float32)
    v = np.array([[[0.5, 1.5]], [[2.5, -0.5]]], dtype=np.float32)
    out = ref.flash_attention(q, k, v, heads=1, kv_heads=1, head_dim=2)
    assert np.array_equal(out[0], ref.f32_to_f16(v[0, 0]))
    # q=0 yields equal scores for both keys; online accumulation adds each V.

    zero_q = np.zeros_like(q)
    out = ref.flash_attention(zero_q, k, v, heads=1, kv_heads=1, head_dim=2)
    acc = ref.f32_to_f16(np.zeros(2, dtype=np.float32))
    for ic in range(2):
        acc = ref.f32_to_f16(acc + ref.f32_to_f16(v[ic, 0]))
    assert np.array_equal(out[1], acc / np.float32(2.0))


def test_flash_scores_accumulate_in_f32():
    # 256 F16-exact Q values of 1000 against K=1 sum to 256,000, past F16's
    # 65,504.  ggml_vec_dot_f16 widens both operands and accumulates in float,
    # so the score is 16,000 after the 1/sqrt(256) scale; a float16 matmul
    # would overflow to inf.  (Testing this through flash_attention's output
    # would be vacuous: with one key the result is V whatever the score.)
    q = np.full((1, 1, 256), 1000.0, dtype=np.float32)
    k = np.ones((1, 1, 256), dtype=np.float32)
    scores = ref.flash_scores(q, k, 256)
    assert np.isfinite(scores).all()
    assert scores[0, 0, 0] == np.float32(16000.0)


def test_flash_attention_repeats_kv_heads_over_contiguous_query_groups():
    q = np.zeros((1, 4, 2), dtype=np.float32)
    k = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
    v = np.array([[[0.5, 1.0], [2.0, 4.0]]], dtype=np.float32)
    out = ref.flash_attention(q, k, v, heads=4, kv_heads=2, head_dim=2)
    want = np.concatenate([ref.f32_to_f16(v[0, 0]), ref.f32_to_f16(v[0, 0]),
                           ref.f32_to_f16(v[0, 1]), ref.f32_to_f16(v[0, 1])])
    assert np.array_equal(out[0], want)


def test_attention_mask_is_causal_and_sliding():
    mask = ref.attention_mask(np.arange(4), window=2)
    assert mask[0].tolist() == [False, True, True, True]
    assert mask[3].tolist() == [True, True, False, False]
    assert np.array_equal(ref.attention_mask(np.arange(4)),
                          np.triu(np.ones((4, 4), dtype=bool), 1))


def test_flash_attention_uses_the_sliding_window():
    q = np.zeros((4, 1, 2), dtype=np.float32)
    k = np.zeros((4, 1, 2), dtype=np.float32)
    v = np.array([[[1.0, 0.0]], [[2.0, 0.0]], [[4.0, 0.0]], [[8.0, 0.0]]],
                 dtype=np.float32)
    out = ref.flash_attention(q, k, v, heads=1, kv_heads=1, head_dim=2, window=2)
    # token 3 sees only keys 2 and 3: (4 + 8) / 2, not the six-key average.
    assert out[3, 0] == np.float32(6.0)


def test_flash_attention_rounds_q_and_v_for_non_uniform_scores():
    # V accumulator: 1.0 + 0.0001 rounds back to 1.0 in F16; an F32 accumulator
    # would return ~0.50005 instead of exactly 0.5.
    zero_q = np.zeros((2, 1, 2), dtype=np.float32)
    k = np.zeros((2, 1, 2), dtype=np.float32)
    small_v = np.array([[[1.0, 0.0]], [[0.0001, 0.0]]], dtype=np.float32)
    out = ref.flash_attention(zero_q, k, small_v, heads=1, kv_heads=1, head_dim=2)
    assert out[1, 0] == np.float32(0.5)

    # Q score: 1.0001 rounds to 1.0 in F16 before the dot.  An F32 Q would
    # shift the key-0 score and the returned weight.
    q = np.array([[[0.0, 0.0]], [[1.0001, 0.0]]], dtype=np.float32)
    k = np.array([[[1.0, 0.0]], [[0.0, 0.0]]], dtype=np.float32)
    v = np.array([[[1.0, 0.0]], [[0.0, 0.0]]], dtype=np.float32)
    out = ref.flash_attention(q, k, v, heads=1, kv_heads=1, head_dim=2)
    score = np.float32(1.0) / np.sqrt(np.float32(2.0))
    want = np.float32(1.0) / (np.float32(1.0) + np.exp(-score))
    assert out[1, 0] == want


def test_flash_attention_final_scale_is_the_reciprocal():
    # Three equal-weight keys give S = 3 and an F16 accumulator of 2.5;
    # 2.5 * (1/3) and 2.5 / 3 differ by one F32 ulp, and the kernel multiplies.
    q = np.zeros((3, 1, 1), dtype=np.float32)
    k = np.zeros((3, 1, 1), dtype=np.float32)
    v = np.array([[[2.5]], [[0.0]], [[0.0]]], dtype=np.float32)
    out = ref.flash_attention(q, k, v, heads=1, kv_heads=1, head_dim=1)
    rec = np.float32(2.5) * (np.float32(1.0) / np.float32(3.0))
    assert rec != np.float32(2.5) / np.float32(3.0)
    assert out[2, 0] == rec


def test_flash_scores_use_the_reciprocal_scale():
    q = np.array([[[3.0, 0.0]]], dtype=np.float32)  # both F16-exact
    k = np.array([[[1.0, 0.0]]], dtype=np.float32)
    scores = ref.flash_scores(q, k, 2)
    rec = np.float32(3.0) * (np.float32(1.0) / np.sqrt(np.float32(2.0)))
    assert rec != np.float32(3.0) / np.sqrt(np.float32(2.0))
    assert scores[0, 0, 0] == rec


def test_flash_attention_refuses_mismatched_shapes():
    q = np.zeros((1, 2, 2), dtype=np.float32)
    k = np.zeros((1, 1, 2), dtype=np.float32)
    v = np.zeros((1, 1, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="do not match"):
        ref.flash_attention(q, k, v, heads=4, kv_heads=1, head_dim=2)
    # One query with two keys used to ignore key 1 (the loop runs range(t)).
    q = np.zeros((1, 1, 2), dtype=np.float32)
    k = np.zeros((2, 1, 2), dtype=np.float32)
    v = np.zeros((2, 1, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="do not match"):
        ref.flash_attention(q, k, v, heads=1, kv_heads=1, head_dim=2)


def test_emulation_refuses_flash_without_the_f16_kv_cache():
    with pytest.raises(ValueError, match="F16 K/V"):
        ref.Emulation(f16_kv=False, flash=True)


def test_q8k_rounds_ties_to_even():
    # max = 127/64 makes iscale exactly -64, so -62.5/64 maps to +62.5.
    # Half-even gives +62 (-0.96875); rounding half up or away gives +63
    # (-0.984375).
    block = np.zeros(256, dtype=np.float32)
    block[0] = np.float32(127.0) / np.float32(64.0)
    block[1] = np.float32(-62.5) / np.float32(64.0)
    out = ref.quantize_q8k(block)
    assert out[0] == block[0]
    assert out[1] == np.float32(-0.96875)


class _FakeQ5(object):
    """The device seam without OpenCL: records keys and runs the same host matmul."""

    def __init__(self, weights, keys):
        self.weights, self.keys, self.calls = weights, set(keys), []

    def has(self, key):
        return key in self.keys

    def matmul(self, key, x):
        self.calls.append(key)
        return x @ self.weights[key].T


def test_forward_routes_only_q5_matrices_through_the_device():
    spec = tiny_spec()
    weights = ref.synthetic_weights(np.random.RandomState(31), spec)
    q5_keys = {key for key, value in weights.items()
               if value.ndim == 2 and not key.endswith("ffn_down")}
    device = _FakeQ5(weights, q5_keys)
    want = ref.forward([1, 5, 9], weights, spec, loops=1)
    got = ref.forward([1, 5, 9], weights, spec, loops=1, device=device)
    assert np.array_equal(got, want)
    assert device.calls and set(device.calls) <= q5_keys
    assert not any(key.endswith("ffn_down") for key in device.calls)


def test_forward_routes_q6_ffn_down_through_the_device():
    """The Q6_K half of the device seam: ffn_down must use its matmul instead of the host copy."""
    spec = tiny_spec()
    weights = ref.synthetic_weights(np.random.RandomState(32), spec)
    q6_keys = {key for key, value in weights.items() if key.endswith("ffn_down")}
    assert q6_keys
    device = _FakeQ5(weights, q6_keys)
    want = ref.forward([1, 5, 9], weights, spec, loops=1)
    got = ref.forward([1, 5, 9], weights, spec, loops=1, device=device)
    assert np.array_equal(got, want)
    assert device.calls and set(device.calls) == q6_keys


def test_forward_routes_q6_attention_v_when_the_device_has_it():
    """A q6v device upload is usable without any forward-side special case."""
    spec = tiny_spec()
    weights = ref.synthetic_weights(np.random.RandomState(33), spec)
    q6_keys = {key for key, value in weights.items() if key.endswith("attn_v")}
    assert q6_keys
    device = _FakeQ5(weights, q6_keys)
    want = ref.forward([1, 5, 9], weights, spec, loops=1)
    got = ref.forward([1, 5, 9], weights, spec, loops=1, device=device)
    assert np.array_equal(got, want)
    assert device.calls and set(device.calls) == q6_keys


def test_tensor_role_reads_the_logical_role_not_a_filename_suffix():
    assert ref._tensor_role("blk.1.ffn_down") == "ffn_down"
    assert ref._tensor_role("blk.1.ffn_down.weight") == "ffn_down"
    assert ref._tensor_role("blk.1.attn_v") == "attn_v"


def test_forward_covers_the_virtual_plan_from_kindi_dory():
    spec = tiny_spec()
    weights = ref.synthetic_weights(np.random.RandomState(23), spec)
    for loops, virtual in ((1, 4), (2, 6)):
        assert len(dory_map.plan(spec, loops)) == virtual
        assert ref.forward([2, 3], weights, spec, loops=loops).shape == (2, 32)


def test_greedy_decode_returns_valid_ids_and_stops_at_eog():
    spec = tiny_spec()
    weights = ref.synthetic_weights(np.random.RandomState(29), spec)
    got = ref.greedy_decode([1, 2], 4, weights, spec, loops=1)
    assert len(got) == 4 and all(0 <= t < 32 for t in got)
    again = ref.greedy_decode([1, 2], 4, weights, spec, loops=1)
    assert got == again
    cut = ref.greedy_decode([1, 2], 4, weights, spec, loops=1, eog=[got[0]])
    assert cut == []


def test_greedy_match_stops_at_the_first_reference_difference():
    def forward_fn(ids):
        row = np.zeros(8, dtype=np.float32)
        row[5], row[2], row[3] = 3.0, 2.0, 1.0
        return row[None, :]

    miss = ref.greedy_match([1, 2], [5, 5, 3], forward_fn)
    assert miss["matched"] == 2
    assert miss["first_mismatch"] == 2
    assert miss["got"] == [5, 5, 5] and miss["want"] == [5, 5, 3]
    assert miss["top5"][:3] == [5, 2, 3]
    assert miss["top_logit"] == 3.0 and miss["golden_logit"] == 1.0
    assert miss["gap"] == 2.0 and miss["golden_rank"] == 3

    hit = ref.greedy_match([1], [5, 5], forward_fn)
    assert hit["matched"] == 2 and hit["first_mismatch"] is None
    assert hit["top5"] is None


def test_compare_layer_traces_names_the_first_nonzero_and_thresholded_nodes():
    host = [np.zeros((2, 3), np.float32), np.ones((2, 3), np.float32),
            np.full((2, 3), 2.0, np.float32)]
    device = [host[0].copy(), host[1].copy(), host[2].copy()]
    device[1][1, 0] = np.float32(1.0 + 2e-7)       # below the tolerance (last row)
    device[2][1, 2] = np.float32(2.0 + 2e-6)       # above it
    result = ref.compare_layer_traces(host, device, at=-1, tol=1e-6)
    assert [row["layer"] for row in result["rows"]] == ["embd", "l_out-0", "l_out-1"]
    assert result["first_nonzero"]["layer"] == "l_out-0"
    assert result["first_above"]["layer"] == "l_out-1"
    assert result["worst"]["layer"] == "l_out-1"
    assert result["rows"][1]["max_abs"] == 2.384185791015625e-07
    assert result["rows"][2]["max_abs"] == 1.9073486328125e-06


def test_compare_layer_traces_refuses_mismatched_traces_and_positions():
    with pytest.raises(ValueError, match="traces have 1 and 2 nodes"):
        ref.compare_layer_traces([np.zeros((2, 3), np.float32)],
                                 [np.zeros((2, 3), np.float32)] * 2)
    with pytest.raises(ValueError, match="shapes"):
        ref.compare_layer_traces([np.zeros((2, 3), np.float32)],
                                 [np.zeros((2, 4), np.float32)])
    with pytest.raises(ValueError, match="position 2 is outside 2 rows"):
        ref.compare_layer_traces([np.zeros((2, 3), np.float32)],
                                 [np.zeros((2, 3), np.float32)], at=2)


def test_compare_goldens_refuses_q6v_without_a_device():
    with pytest.raises(ValueError, match="--device-q6v needs --device"):
        ref.compare_goldens("missing.gguf", "missing.json", q6v=True)


def test_compare_device_trace_runs_both_arms_and_closes_the_device(monkeypatch):
    spec = tiny_spec()
    monkeypatch.setattr(ref, "spec_of", lambda _path: spec)
    monkeypatch.setattr(ref, "open_gguf_weights", lambda *_args, **_kwargs: object())

    class _Device(object):
        last = None

        def __init__(self, _path, _spec, device_name, q6v=False):
            self.device_name = device_name
            self.q6v = q6v
            self.closed = 0
            type(self).last = self

        def close(self):
            self.closed += 1

    monkeypatch.setattr(ref, "DoryKQuantDevice", _Device)
    calls = []

    def fake_forward(ids, weights, spec, loops, device, emulate, trace=None):
        calls.append(device)
        trace.append(np.zeros((len(ids), spec.embd), np.float32))
        trace.append(np.zeros((len(ids), spec.embd), np.float32) +
                     (1.0 if device is not None else 0.0))
        return np.zeros((len(ids), 32), np.float32)

    monkeypatch.setattr(ref, "forward", fake_forward)
    result = ref.compare_device_trace("unused.gguf", [1, 2], loops=1, device_name="Arc",
                                      q6v=True, log=lambda *_args: None)
    assert calls[0] is None and calls[1] is _Device.last
    assert _Device.last.q6v is True and _Device.last.closed == 1
    assert result["first_nonzero"]["layer"] == "l_out-0"
    assert result["rows"][1]["max_abs"] == 1.0


def test_the_four_tracked_k1_prompts_are_the_golden_comparison_cases():
    path = os.path.join(ROOT, "docs", "benchmarks", "dory-d0", "goldens", "goldens.json")
    cases = ref.golden_cases(path, k=1)
    assert [c["name"] for c in cases] == ["k1-p1", "k1-p2", "k1-p3", "k1-p4"]
    assert [c["prompt"] for c in cases] == [
        "The capital of France is",
        "Once upon a time, there was a",
        "def fibonacci(n):",
        "The sky appears blue because",
    ]
    assert cases[0]["prompt_ids"] == [1784, 8961, 1307, 5498, 1395]
    assert all(len(c["generated_ids"]) == 32 for c in cases)


def test_golden_cases_can_filter_by_run_name_and_refuse_an_unknown_one():
    path = os.path.join(ROOT, "docs", "benchmarks", "dory-d0", "goldens", "goldens.json")
    cases = ref.golden_cases(path, k=1, only=["k1-p2"])
    assert [case["name"] for case in cases] == ["k1-p2"]
    with pytest.raises(ValueError, match="no golden run named k1-nope at k=1"):
        ref.golden_cases(path, k=1, only=["k1-p2", "k1-nope"])


def test_detokenize_is_the_gpt2_inverse_and_reads_byte_fallback():
    # the released file's tokenizer.ggml.model is "gpt2": space is "Ġ" (U+0120), newline "Ċ"
    tokens = ["<unk>", "The", "\u0120capital", "\u0120is", "\u010a", "<0x41>"]
    assert ref.detokenize([1, 2, 3], tokens) == "The capital is"
    assert ref.detokenize([1, 4, 5, 3], tokens) == "The\nA is"


def test_find_tensor_fails_loudly_with_the_block_listing():
    tensors = [("blk.0.attn_q.weight", [64, 16], 13, 0)]
    with pytest.raises(ValueError, match="blk.0.attn_k"):
        ref._find_tensor(tensors, ref._block_candidates(0, "attn_k"))
    info = ref._find_tensor(tensors, ref._block_candidates(0, "attn_q"))
    assert info[0] == "blk.0.attn_q.weight"


def _tiny_dory_gguf(path, spec, vocab=32, seed=0):
    """Write a tiny dory GGUF (F32 tensors) carrying the names the loader looks for.

    No writer exists in the repo, and the streaming loader's whole point is which
    tensors are read from where, so the test needs a real file: a header, the
    logical names, and the offset table the loader seeks through.
    """
    import struct

    rnd = np.random.default_rng(seed)
    tensors = []

    def add(name, shape):
        arr = (0.05 * rnd.standard_normal(shape)).astype(np.float32)
        tensors.append((name, shape, arr))

    add("token_embd.weight", (vocab, spec.embd))
    add("output.weight", (vocab, spec.embd))
    add("output_scale.weight", (vocab,))
    for phys in range(spec.n_input + spec.n_recurrent + spec.n_output):
        is_attn = dory_map.step_kind(spec, phys) != dory_map.MLP
        for logical in ("residual_alpha",) + tuple(
                name for name in ref._LOGICAL_2D + ref._LOGICAL_1D
                if name != "residual_alpha" and name.startswith("attn") == is_attn):
            add("blk.%d.%s.weight" % (phys, logical),
                ref._logical_shape(logical, phys, spec, is_attn))

    def text(value):
        raw = value.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", 2)
    for key, value in (("general.architecture", "dory"), ("general.alignment", 32)):
        head += text(key)
        if isinstance(value, str):
            head += struct.pack("<I", 8) + text(value)          # STRING
        else:
            head += struct.pack("<I", 4) + struct.pack("<I", value)   # UINT32
    blobs, offset = [], 0
    for name, shape, arr in tensors:
        head += text(name) + struct.pack("<I", len(shape))
        head += b"".join(struct.pack("<Q", n) for n in shape)
        head += struct.pack("<I", 0) + struct.pack("<Q", offset)      # F32
        raw = arr.tobytes()
        pad = (-len(raw)) % 32
        blobs.append(raw + b"\0" * pad)
        offset += len(raw) + pad
    head += b"\0" * ((-len(head)) % 32)
    with open(path, "wb") as f:
        f.write(head + b"".join(blobs))


def test_the_streaming_loader_gives_the_same_forward_as_the_eager_one(tmp_path):
    """One block at a time must be the same arithmetic, not an approximation of it."""
    spec = tiny_spec()
    path = str(tmp_path / "tiny-dory.gguf")
    _tiny_dory_gguf(path, spec)
    eager = ref.load_gguf_weights(path, spec)
    stream = ref.open_gguf_weights(path, spec)
    want = ref.forward([1, 2, 3], eager, spec)
    got = ref.forward([1, 2, 3], stream, spec)
    assert np.array_equal(want, got)
    assert stream.loads >= spec.n_input + spec.n_recurrent + spec.n_output


def test_only_one_block_is_resident_and_a_revisit_is_read_again(tmp_path):
    """The holder drops the previous block on a switch, and a loop pass re-reads what it revisits."""
    spec = tiny_spec()
    path = str(tmp_path / "tiny-dory.gguf")
    _tiny_dory_gguf(path, spec)
    one = ref.open_gguf_weights(path, spec)
    ref.forward([1, 2], one, spec, loops=1)
    two = ref.open_gguf_weights(path, spec)
    ref.forward([1, 2], two, spec, loops=2)
    assert two.loads > one.loads, (one.loads, two.loads)   # the recurrent block came back
    resident = {key.split(".")[1] for key in two._block}   # blk.<phys>.<logical>
    assert resident == {str(two._phys)}, resident          # one physical block, not a cache of all
    assert "token_embd" in two._wide and "output" in two._wide


def test_the_cli_refuses_a_file_without_the_dory_contract(tmp_path):
    """The CLI reads the spec from the file; a header that only names the architecture is not enough."""
    path = str(tmp_path / "tiny-dory.gguf")
    _tiny_dory_gguf(path, tiny_spec())
    with pytest.raises(SystemExit, match="Dory metadata contract"):
        ref.main(["--model", path, "--ids", "1, 2, 3"])


def test_greedy_sampling_is_the_argmax_and_a_penalty_can_move_it():
    logits = np.array([0.1, 5.0, 2.0, -1.0], dtype=np.float32)
    assert ref.sample_token(logits, temp=0.0) == 1
    # llama.cpp divides a penalised positive logit, so 5.0 / 8 = 0.625 loses to 2.0
    assert ref.sample_token(logits, temp=0.0, repeat_penalty=8.0, history=[1]) == 2


def test_top_k_one_pins_the_argmax_under_sampling():
    logits = np.array([0.1, 5.0, 2.0], dtype=np.float32)
    rng = np.random.default_rng(0)
    assert {ref.sample_token(logits, temp=1.0, top_k=1, rng=rng) for _ in range(20)} == {1}


def test_top_p_and_min_p_cut_the_tail():
    close = np.array([8.0, 7.9, 0.0, -5.0], dtype=np.float32)
    rng = np.random.default_rng(0)
    assert {ref.sample_token(close, temp=1.0, top_p=0.5, rng=rng) for _ in range(20)} == {0}
    skewed = np.array([8.0, 4.0, 3.5], dtype=np.float32)
    assert {ref.sample_token(skewed, temp=1.0, min_p=0.5, rng=rng) for _ in range(20)} == {0}


def test_repeat_penalty_pushes_a_repeated_token_down():
    logits = np.array([3.0, 2.9], dtype=np.float32)
    assert ref.sample_token(logits, temp=0.0) == 0
    assert ref.sample_token(logits, temp=0.0, repeat_penalty=4.0, history=[0]) == 1
    # the penalty moves down whichever way the logit points: 2.0 / 4 < 1.9, and -0.5 * 4 < -1.0
    assert ref.sample_token(np.array([2.0, 1.9], dtype=np.float32), temp=0.0,
                            repeat_penalty=4.0, history=[0]) == 1
    assert ref.sample_token(np.array([-1.0, -0.5], dtype=np.float32), temp=0.0,
                            repeat_penalty=4.0, history=[1]) == 0


def test_the_card_sampler_is_the_published_one():
    assert ref.CARD_SAMPLING == {"temp": 1.0, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0}


def test_sampling_is_seeded_and_draws_more_than_one_token():
    logits = np.zeros(64, dtype=np.float32)

    def draw():
        rng = np.random.default_rng(7)          # one stream per run, as the CLI does
        return [ref.sample_token(logits, temp=1.0, rng=rng) for _ in range(8)]

    assert draw() == draw()
    assert len(set(draw())) > 1


class _FakeDevice(object):
    last = None

    def __init__(self, *_args, **_kwargs):
        self.closed = 0
        self.device_name = "fake"
        self.keys = set()
        self.q5 = type("Q5", (), {"bytes": 0, "calls": 0})()
        type(self).last = self

    def close(self):
        self.closed += 1


def test_compare_goldens_refuses_eager_with_a_device_before_reading():
    with pytest.raises(ValueError, match="cannot be combined with --eager"):
        ref.compare_goldens("missing.gguf", "missing.json", eager=True, device_name="Arc")


def test_compare_goldens_closes_a_device_when_the_weight_load_fails(monkeypatch):
    spec = tiny_spec()
    monkeypatch.setattr(ref, "spec_of", lambda _path: spec)
    monkeypatch.setattr(ref, "golden_cases", lambda _path, _k, only=None: [
        {"name": "one", "prompt": "p", "prompt_ids": [1], "generated_ids": [2]}])
    monkeypatch.setattr(ref, "DoryKQuantDevice", _FakeDevice)
    monkeypatch.setattr(ref, "open_gguf_weights",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("load failed")))
    with pytest.raises(RuntimeError, match="load failed"):
        ref.compare_goldens("unused.gguf", "unused.json", device_name="Arc")
    assert _FakeDevice.last is not None and _FakeDevice.last.closed == 1


def test_the_cli_closes_a_device_when_the_weight_load_fails(monkeypatch):
    monkeypatch.setattr(ref, "spec_of", lambda _path: tiny_spec())
    monkeypatch.setattr(ref, "DoryKQuantDevice", _FakeDevice)
    monkeypatch.setattr(ref, "open_gguf_weights",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("load failed")))
    with pytest.raises(RuntimeError, match="load failed"):
        ref.main(["--model", "unused.gguf", "--ids", "1", "--device", "Arc"])
    assert _FakeDevice.last is not None and _FakeDevice.last.closed == 1


def _patch_upload_layout(monkeypatch):
    import kindi.intel_q5k as q5mod
    import kindi.intel_q6k as q6mod

    class _Fake(object):
        last = None
        closed = []

        def __init__(self, device_name=None, share=None):
            self.device_name = device_name or "fake"
            self.share = share
            self.keys = []
            self.children = []
            self.bytes = 0
            self.calls = 0
            type(self).last = self
            if share is not None:
                share.children.append(self)

        def add(self, key, *_args):
            self.keys.append(key)

        def close(self):
            for child in list(self.children):
                child.close()
            self.children = []
            type(self).closed.append("q6" if self.share is not None else "q5")

    monkeypatch.setattr(q5mod, "Q5KMatVec", _Fake)
    monkeypatch.setattr(q6mod, "Q6KMatVec", _Fake)
    monkeypatch.setattr(ref, "_open_gguf", lambda _path: object())
    monkeypatch.setattr(ref, "_block_infos", lambda _g, _spec, _phys: {
        "blk.0.attn_q": (("blk.0.attn_q.weight", [2, 2], ref.Q5_K, 0), (2, 2)),
        "blk.0.attn_v": (("blk.0.attn_v.weight", [2, 2], ref.Q6_K, 0), (2, 2)),
        "blk.1.ffn_down": (("blk.1.ffn_down.weight", [2, 2], ref.Q6_K, 0), (2, 2)),
    })
    monkeypatch.setattr(ref, "_read_raw", lambda *_args: b"")
    return _Fake


def test_the_device_upload_can_route_q6_v(monkeypatch):
    """The opt-in upload adds attention-V; the default test below proves it is not the default."""
    _Fake = _patch_upload_layout(monkeypatch)
    dev = ref.DoryKQuantDevice("unused.gguf", tiny_spec(), "Arc", q6v=True)
    try:
        assert dev.q6v is True
        assert dev.q6 is not None
        assert dev.q6.keys == ["blk.0.attn_v", "blk.1.ffn_down"]
        assert dev.keys == {"blk.0.attn_q", "blk.0.attn_v", "blk.1.ffn_down"}
    finally:
        dev.close()
    assert _Fake.closed == ["q6", "q5"]


def test_the_device_upload_keeps_q6_v_on_the_host(monkeypatch):
    """Only Q6 ffn_down is routed by default; Q6 attention-V stays on the host."""
    _Fake = _patch_upload_layout(monkeypatch)
    dev = ref.DoryKQuantDevice("unused.gguf", tiny_spec(), "Arc")
    assert _Fake.last is not None
    assert "blk.0.attn_q" in dev.q5.keys
    assert dev.q6 is not None and dev.q6.keys == ["blk.1.ffn_down"]
    assert dev.q6.share is dev.q5
    assert "blk.0.attn_v" not in dev.keys and "blk.1.ffn_down" in dev.keys
    dev.close()
    assert _Fake.closed == ["q6", "q5"]
    assert dev.q5.children == []


def test_the_real_dory_device_shares_one_session_and_routes_by_role(monkeypatch):
    """Exercise the actual Q5/Q6 classes through Dory's upload, not just fake matvecs."""
    from kindi import intel_q5k as q5mod

    try:
        probe = q5mod.Q5KMatVec(device_name="Arc")
    except RuntimeError as exc:
        pytest.skip("Intel OpenCL device unavailable: %s" % exc)
    probe.close()

    monkeypatch.setattr(ref, "_open_gguf", lambda _path: object())
    monkeypatch.setattr(ref, "_block_infos", lambda _g, _spec, _phys: {
        "blk.0.attn_q": (("blk.0.attn_q.weight", [1, 256], ref.Q5_K, 0), (1, 256)),
        "blk.0.attn_v": (("blk.0.attn_v.weight", [1, 256], ref.Q6_K, 0), (1, 256)),
        "blk.0.ffn_down": (("blk.0.ffn_down.weight", [1, 256], ref.Q6_K, 0), (1, 256)),
    })
    monkeypatch.setattr(ref, "_read_raw", lambda _path, _g, info:
                        b"\0" * (176 if info[2] == ref.Q5_K else 210))
    dev = ref.DoryKQuantDevice("unused.gguf", tiny_spec(), "Arc")
    q5dev, q6dev = dev.q5, dev.q6
    try:
        assert q6dev is not None and q6dev._parent is q5dev
        assert q6dev.context == q5dev.context and q6dev.queue == q5dev.queue
        assert q5dev.has("blk.0.attn_q")
        assert q6dev.has("blk.0.ffn_down") and not q6dev.has("blk.0.attn_v")
        assert dev.keys == {"blk.0.attn_q", "blk.0.ffn_down"}
        x = np.ones((1, 256), dtype=np.float32)
        assert np.allclose(dev.matmul("blk.0.attn_q", x), 0.0)
        assert np.allclose(dev.matmul("blk.0.ffn_down", x), 0.0)
        assert q6dev._owns_context is False
        dev.close()
        assert dev.q6 is None
        assert q6dev.lib is None and q5dev.lib is None
    finally:
        dev.close()


def test_a_failed_q5_upload_closes_the_partial_device(monkeypatch):
    import kindi.intel_q5k as q5mod
    import kindi.intel_q6k as q6mod

    class _FakeQ5(object):
        last = None

        def __init__(self, device_name=None, share=None):
            self.device_name = device_name or "fake"
            self.share = share
            self.bytes = 0
            self.calls = 0
            self.closed = 0
            self.children = []
            type(self).last = self
            if share is not None:
                share.children.append(self)

        def add(self, *_args):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("upload OOM")

        def close(self):
            for child in list(self.children):
                child.close()
            self.children = []
            self.closed += 1

    monkeypatch.setattr(q5mod, "Q5KMatVec", _FakeQ5)
    monkeypatch.setattr(q6mod, "Q6KMatVec", _FakeQ5)
    monkeypatch.setattr(ref, "_open_gguf", lambda _path: object())
    monkeypatch.setattr(ref, "_block_infos", lambda _g, _spec, phys: {
        "blk.%d.attn_q" % phys: (("blk.%d.attn_q.weight" % phys, [256], ref.Q5_K, 0),
                                 (1, 256))})
    monkeypatch.setattr(ref, "_read_raw", lambda *_args: b"")
    with pytest.raises(RuntimeError, match="upload OOM"):
        ref.DoryKQuantDevice("unused.gguf", tiny_spec(), "Arc")
    assert _FakeQ5.last is not None and _FakeQ5.last.closed == 1
    assert _FakeQ5.last.share is not None and _FakeQ5.last.share.closed == 1


def test_a_failed_owner_close_keeps_the_child_reference_for_retry():
    class _Owner(object):
        def __init__(self):
            self.fail = True
            self.closed = 0

        def close(self):
            if self.fail:
                raise RuntimeError("owner close failed")
            self.closed += 1

    owner = _Owner()
    child = object()
    device = ref.DoryKQuantDevice.__new__(ref.DoryKQuantDevice)
    device.q5, device.q6 = owner, child
    with pytest.raises(RuntimeError, match="owner close failed"):
        device.close()
    assert device.q6 is child
    owner.fail = False
    device.close()
    assert device.q6 is None and owner.closed == 1
