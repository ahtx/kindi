"""CPU correctness tests for the fused Inkling-2-Mini DSpark drafter."""
import math
import os
import struct
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from kindi.gguf import GGUF
from kindi.inkling2p.dspark import (
    BF16, F32, DSparkConfig, DSparkDrafter, apply_rope, feature_mix,
    recurrent_step, rotate_heads, softcap, stable_argmax, tensor_inventory,
    validate_inventory,
)
from kindi.inkling2p.dspark_gpu import (
    DSparkDrafterGPU, _unpack_result, finalize_reference, weight_storage_plan,
)

REAL_GGUF = os.environ.get("INK2_TEST_DSPARK", "")
T_U32, T_F32, T_BOOL, T_STR, T_ARR = 4, 6, 7, 8, 9


def _pstr(value):
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return struct.pack("<Q", len(raw)) + raw


def _bf16_round(a):
    return (np.asarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _bf16_values(a):
    return (_bf16_round(a).astype(np.uint32) << 16).view(np.float32)


def write_gguf(path, kv, arrays):
    """Write a tiny GGUF; arrays map name -> (fastest-first ne, type, values)."""
    body = struct.pack("<QQ", len(arrays), len(kv))
    for key, value in kv.items():
        body += _pstr(key)
        if isinstance(value, str):
            body += struct.pack("<I", T_STR) + _pstr(value)
        elif isinstance(value, bool):
            body += struct.pack("<I", T_BOOL) + struct.pack("<?", value)
        elif isinstance(value, int):
            body += struct.pack("<I", T_U32) + struct.pack("<I", value)
        elif isinstance(value, float):
            body += struct.pack("<I", T_F32) + struct.pack("<f", value)
        else:
            element = T_BOOL if all(type(v) is bool for v in value) else T_U32
            fmt = "<?" if element == T_BOOL else "<I"
            body += struct.pack("<IIQ", T_ARR, element, len(value))
            body += b"".join(struct.pack(fmt, v) for v in value)
    offset = 0
    infos = []
    for name, (ne, ty, values) in arrays.items():
        infos.append((name, ne, ty, offset))
        n = math.prod(ne)
        size = 4 * n if ty == F32 else 2 * n if ty == BF16 else (n // 32) * 34
        offset += (size + 31) // 32 * 32
    for name, ne, ty, off in infos:
        body += _pstr(name) + struct.pack("<I", len(ne))
        body += b"".join(struct.pack("<Q", d) for d in ne)
        body += struct.pack("<IQ", ty, off)
    body += b"\0" * (-(8 + len(body)) % 32)
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<I", 3) + body)
        for name, (ne, ty, values) in arrays.items():
            a = np.asarray(values)
            if ty == F32:
                raw = a.astype(np.float32).tobytes()
            elif ty == BF16:
                raw = _bf16_round(a).tobytes()
            else:
                raise ValueError("tiny fixture only writes F32/BF16")
            f.write(raw)
            f.write(b"\0" * (-len(raw) % 32))


def tiny_kv():
    return {
        "general.architecture": "dflash",
        "dflash.block_count": 3,
        "dflash.embedding_length": 8,
        "dflash.feed_forward_length": 12,
        "dflash.attention.head_count": 2,
        "dflash.attention.head_count_kv": 1,
        "dflash.attention.key_length": 4,
        "dflash.attention.value_length": 4,
        "dflash.rope.dimension_count": 4,
        "dflash.rope.freq_base": 100.0,
        "dflash.attention.layer_norm_rms_epsilon": 1e-6,
        "dflash.final_logit_softcapping": 30.0,
        "dflash.vocab_size": 9,
        "dflash.vocab_size_unpadded": 7,
        "dflash.block_size": 4,
        "dflash.target_layers": [5, 23, 41, 48],
        "dflash.dspark.markov_rank": 3,
        "dflash.sample_from_anchor": False,
        "dflash.has_confidence_head": False,
        "dflash.attention.causal": False,
        "dflash.attention.sliding_window": 3,
        "dflash.attention.sliding_window_pattern": [True, False, True],
    }


class SyntheticTarget:
    hidden_size = 8
    vocab_size = 9
    unpadded_vocab_size = 7
    rms_norm_eps = 1e-6

    def __init__(self):
        rng = np.random.default_rng(701)
        self.table = rng.normal(size=(self.vocab_size, self.hidden_size)).astype(np.float32)
        self.embedding_norm = np.linspace(0.8, 1.2, self.hidden_size, dtype=np.float32)
        self.output = rng.normal(scale=0.2, size=(self.vocab_size, self.hidden_size)).astype(np.float32)

    def embedding(self, token):
        return self.table[int(token)]

    def project(self, hidden):
        return (np.asarray(hidden, np.float32) @ self.output.T)[..., :self.unpadded_vocab_size]


def synthetic_weights():
    rng = np.random.default_rng(1701)
    h, w, r, heads, kv_heads, d = 8, 12, 3, 2, 1, 4
    weights = {
        "dspark_fuse.weight": rng.normal(scale=0.4, size=(4, 4)).astype(np.float32),
        "dspark_hidden_out.bias": rng.normal(scale=0.1, size=h).astype(np.float32),
        "dspark_hidden_out.weight": rng.normal(scale=0.2, size=(h, r)).astype(np.float32),
        "dspark_norm.weight": np.linspace(0.7, 1.3, h, dtype=np.float32),
        "joint_proj.bias": rng.normal(scale=0.1, size=3 * r).astype(np.float32),
        "joint_proj.weight": rng.normal(scale=0.15, size=(3 * r, 2 * r + 2 * h)).astype(np.float32),
        "markov_w1.weight": _bf16_values(rng.normal(scale=0.3, size=(9, r))),
        "mask_embd.weight": rng.normal(scale=0.2, size=h).astype(np.float32),
        "output_norm.weight": np.linspace(0.9, 1.1, h, dtype=np.float32),
    }
    for b in range(3):
        p = "blk.%d." % b
        weights.update({
            p + "attn_k.weight": rng.normal(scale=0.2, size=(kv_heads * d, h)).astype(np.float32),
            p + "attn_k_ctx.weight": rng.normal(scale=0.2, size=(kv_heads * d, h)).astype(np.float32),
            p + "attn_k_ctx_norm.weight": np.linspace(0.8, 1.2, d, dtype=np.float32),
            p + "attn_k_norm.weight": np.linspace(0.7, 1.3, d, dtype=np.float32),
            p + "attn_norm.weight": np.linspace(0.8, 1.2, h, dtype=np.float32),
            p + "attn_output.weight": rng.normal(scale=0.2, size=(h, heads * d)).astype(np.float32),
            p + "attn_q.weight": rng.normal(scale=0.2, size=(heads * d, h)).astype(np.float32),
            p + "attn_q_norm.weight": np.linspace(0.7, 1.3, d, dtype=np.float32),
            p + "attn_v.weight": rng.normal(scale=0.2, size=(kv_heads * d, h)).astype(np.float32),
            p + "attn_v_ctx.weight": rng.normal(scale=0.2, size=(kv_heads * d, h)).astype(np.float32),
            p + "dflare_norm.weight": np.linspace(0.7, 1.3, h, dtype=np.float32),
            p + "ffn_down.weight": rng.normal(scale=0.2, size=(h, w)).astype(np.float32),
            p + "ffn_gate.weight": rng.normal(scale=0.2, size=(w, h)).astype(np.float32),
            p + "ffn_norm.weight": np.linspace(0.8, 1.2, h, dtype=np.float32),
            p + "ffn_up.weight": rng.normal(scale=0.2, size=(w, h)).astype(np.float32),
        })
    return weights


def fixture_arrays(weights):
    arrays = {}
    for name, value in weights.items():
        logical = np.asarray(value, np.float32)
        ne = tuple(logical.shape[::-1])
        ty = BF16 if name == "markov_w1.weight" else F32
        arrays[name] = (ne, ty, logical)
    return arrays


def make_fixture(directory, *, kv=None, weights=None):
    path = os.path.join(directory, "tiny-dspark.gguf")
    write_gguf(path, tiny_kv() if kv is None else kv,
               fixture_arrays(synthetic_weights() if weights is None else weights))
    return path


def oracle_rms(x, norm, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * norm


def oracle_mix(taps, fuse, norm):
    e = np.exp(fuse - np.max(fuse))
    return oracle_rms(np.sum(taps * (e / np.sum(e))[:, None], axis=0), norm)


def oracle_rope(x, positions, theta=100.0):
    out = np.empty_like(x, dtype=np.float32)
    half = x.shape[-1] // 2
    for t, position in enumerate(positions):
        for head in range(x.shape[1]):
            for i in range(half):
                angle = float(position) * theta ** (-2.0 * i / x.shape[-1])
                angle -= 2 * math.pi * round(angle / (2 * math.pi))
                a, b = x[t, head, i], x[t, head, i + half]
                out[t, head, i] = a * math.cos(angle) - b * math.sin(angle)
                out[t, head, i + half] = b * math.cos(angle) + a * math.sin(angle)
    return out


def oracle_propose(weights, target, tap_rows, anchor, k):
    """Independent scalar-loop oracle for the complete tiny graph."""
    h, w, r, heads, kv_heads, d = 8, 12, 3, 2, 1, 4
    window, rows = 3, 4                 # the fixture's dflash.block_size: the block for any k
    caches = [dict() for _ in range(3)]
    contexts = {}
    for position, taps in enumerate(tap_rows):
        for layer in range(3):
            p = "blk.%d." % layer
            context = oracle_mix(taps, weights["dspark_fuse.weight"][layer], weights[p + "dflare_norm.weight"])
            key = (context @ weights[p + "attn_k_ctx.weight"].T).reshape(kv_heads, d)
            val = (context @ weights[p + "attn_v_ctx.weight"].T).reshape(kv_heads, d)
            key = oracle_rope(oracle_rms(key, weights[p + "attn_k_ctx_norm.weight"])[None], [position])[0]
            caches[layer][position] = (key, val)
        contexts[position] = oracle_mix(taps, weights["dspark_fuse.weight"][3], weights["dspark_norm.weight"])
    first = len(tap_rows)
    positions = list(range(first, first + rows))
    block = np.empty((rows, h), np.float32)
    block[0] = oracle_rms(target.embedding(anchor), target.embedding_norm, target.rms_norm_eps)
    block[1:] = weights["mask_embd.weight"]
    for layer in range(3):
        p = "blk.%d." % layer
        noise = oracle_rms(block, weights[p + "attn_norm.weight"])
        q = (noise @ weights[p + "attn_q.weight"].T).reshape(rows, heads, d)
        key = (noise @ weights[p + "attn_k.weight"].T).reshape(rows, kv_heads, d)
        val = (noise @ weights[p + "attn_v.weight"].T).reshape(rows, kv_heads, d)
        q = oracle_rope(oracle_rms(q, weights[p + "attn_q_norm.weight"]), positions)
        key = oracle_rope(oracle_rms(key, weights[p + "attn_k_norm.weight"]), positions)
        for t, position in enumerate(positions):
            caches[layer][position] = (key[t], val[t])
        full = layer == 1
        lo = 0 if full else max(0, positions[-1] - (window + rows) + 1)
        visible = list(range(lo, positions[-1] + 1))
        attended = np.empty((rows, heads, d), np.float32)
        group = heads // kv_heads
        for t in range(rows):
            for head in range(heads):
                kh = head // group
                keys = np.stack([caches[layer][position][0][kh] for position in visible])
                vals = np.stack([caches[layer][position][1][kh] for position in visible])
                scores = keys @ q[t, head] / math.sqrt(d)
                probs = np.exp(scores - np.max(scores))
                probs /= np.sum(probs)
                attended[t, head] = probs @ vals
        block = block + attended.reshape(rows, heads * d) @ weights[p + "attn_output.weight"].T
        ffn = oracle_rms(block, weights[p + "ffn_norm.weight"])
        gate = ffn @ weights[p + "ffn_gate.weight"].T
        up = ffn @ weights[p + "ffn_up.weight"].T
        block = block + (gate / (1 + np.exp(-gate)) * up) @ weights[p + "ffn_down.weight"].T
    hidden = oracle_rms(block, weights["output_norm.weight"])[1:k + 1]   # the rows the k steps read
    base = target.project(hidden)
    state, prev = np.zeros(r, np.float32), anchor
    context = contexts[first - 1]
    tokens, confidence = [], []
    for row in range(k):
        joint = weights["joint_proj.weight"] @ np.concatenate((state, weights["markov_w1.weight"][prev], hidden[row], context))
        joint += weights["joint_proj.bias"]
        gate = 1 / (1 + np.exp(-joint[:r]))
        candidate = np.tanh(joint[r:2 * r])
        state = candidate + gate * (state - candidate)
        latent = np.tanh(joint[2 * r:])
        correction = weights["dspark_hidden_out.weight"] @ latent + weights["dspark_hidden_out.bias"]
        logits = base[row] + target.project(correction)
        logits = 30 * np.tanh(logits / 30)
        token = int(np.argmax(logits == np.max(logits)))
        tokens.append(token)
        confidence.append(1 / np.sum(np.exp(logits - np.max(logits))))
        prev = token
    return np.asarray(tokens, np.int32), np.asarray(confidence, np.float32)


class FormulaTests(unittest.TestCase):
    def test_softmax_fuse_mixture_then_rmsnorm(self):
        taps = np.array([[1, 2, -1, 4], [3, -2, 2, 1], [-1, 5, 3, 2]], np.float32)
        fuse = np.array([0.3, -0.2, 1.1], np.float32)
        norm = np.array([0.5, 1.5, 2.0, 0.75], np.float32)
        e = np.exp(fuse - fuse.max())
        mixed = np.sum(taps * (e / e.sum())[:, None], axis=0)
        expected = mixed / np.sqrt(np.mean(mixed * mixed) + 0.25) * norm
        np.testing.assert_allclose(feature_mix(taps, fuse, norm, 0.25), expected, rtol=1e-6, atol=1e-6)

    def test_rope_neox_halves_and_fp64_angle(self):
        x = np.array([[[1, 2, 3, 4], [4, -1, 2, 0.5]]], np.float32)
        expected = oracle_rope(x, [37], 100.0)
        np.testing.assert_allclose(apply_rope(x, [37], 100.0), expected, rtol=1e-6, atol=1e-6)
        norm = np.array([0.8, 1.1, 0.9, 1.3], np.float32)
        normed = oracle_rms(x, norm, 0.125)
        np.testing.assert_allclose(rotate_heads(x, [37], norm, 0.125, 100.0),
                                   oracle_rope(normed, [37], 100.0), rtol=1e-6, atol=1e-6)

    def test_recurrent_gate_candidate_and_latent(self):
        rng = np.random.default_rng(99)
        r, h = 3, 2
        state = rng.normal(size=r).astype(np.float32)
        prev = rng.normal(size=r).astype(np.float32)
        hidden = rng.normal(size=h).astype(np.float32)
        context = rng.normal(size=h).astype(np.float32)
        weight = rng.normal(size=(3 * r, 2 * r + 2 * h)).astype(np.float32)
        bias = rng.normal(size=3 * r).astype(np.float32)
        joint = weight @ np.concatenate((state, prev, hidden, context)) + bias
        gate = 1 / (1 + np.exp(-joint[:r]))
        candidate = np.tanh(joint[r:2 * r])
        expected_state = candidate + gate * (state - candidate)
        got_state, got_latent = recurrent_step(state, prev, hidden, context, weight, bias)
        np.testing.assert_allclose(got_state, expected_state, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(got_latent, np.tanh(joint[2 * r:]), rtol=1e-6, atol=1e-6)

    def test_softcap_and_lowest_id_ties(self):
        x = np.array([-100, -2, 0, 2, 100], np.float32)
        np.testing.assert_allclose(softcap(x, 30), 30 * np.tanh(x / 30), rtol=0, atol=0)
        self.assertEqual(stable_argmax(np.array([4, 7, 7, 2, 7], np.float32)), 1)
        self.assertEqual(stable_argmax(np.array([-3, -3, -3], np.float32)), 0)


class GPUSeamTests(unittest.TestCase):
    def test_finalize_reference_lowest_id_and_confidence(self):
        base = np.array([[0, 2, 2, -100], [1, 1, 1, 1]], np.float32)
        tokens, confidence, errors = finalize_reference(base, np.zeros_like(base), 30.0)
        np.testing.assert_array_equal(tokens, np.array([1, 0], np.int32))
        np.testing.assert_array_equal(errors, np.zeros(2, bool))
        expected = 1 / np.sum(np.exp(30 * np.tanh(base / 30) - 30 * np.tanh(base.max(axis=1)[:, None] / 30)), axis=1)
        np.testing.assert_allclose(confidence, expected, rtol=1e-6, atol=1e-6)

    def test_finalize_reference_rejects_nonfinite_rows(self):
        base = np.array([[0, np.nan, 1], [0, np.inf, 1]], np.float32)
        tokens, confidence, errors = finalize_reference(base, np.zeros_like(base), 30.0)
        np.testing.assert_array_equal(errors, np.array([True, True]))
        np.testing.assert_array_equal(tokens, np.zeros(2, np.int32))

    def test_grouped_attention_matches_repeated_head_reference(self):
        rng = np.random.default_rng(91)
        q = rng.normal(size=(2, 4, 2)).astype(np.float32)
        ck = rng.normal(size=(5, 2, 2)).astype(np.float32)
        cv = rng.normal(size=(5, 2, 2)).astype(np.float32)
        cache = SimpleNamespace(full=True, read=lambda positions: (ck, cv))
        d = object.__new__(DSparkDrafterGPU)
        d.xp = np
        d.config = SimpleNamespace(n_heads=4, n_kv_heads=2, head_dim=2, sliding_window=3)
        d._caches = [cache]
        got = d._attention(0, q, [3, 4])
        scores = np.einsum("thd,shd->hts", q, np.repeat(ck, 2, axis=1)) / math.sqrt(2)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        expected = np.einsum("hts,shd->thd", probs, np.repeat(cv, 2, axis=1)).reshape(2, 8)
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    def test_packed_result_round_trip(self):
        tokens = np.array([3, 1], np.int32)
        confidence = np.array([0.25, 0.5], np.float32)
        errors = np.array([0, 1], np.int32)
        host = tokens.tobytes() + confidence.tobytes() + errors.tobytes()
        got_tokens, got_confidence, got_errors = _unpack_result(host, 2)
        np.testing.assert_array_equal(got_tokens, tokens)
        np.testing.assert_array_equal(got_confidence, confidence)
        np.testing.assert_array_equal(got_errors, errors)

    def test_packed_result_partial_capacity_uses_error_plane(self):
        capacity, k = 7, 3
        tokens = np.arange(capacity, dtype=np.int32) + 10
        confidence = np.linspace(0.1, 0.7, capacity, dtype=np.float32)
        errors = np.zeros(capacity, np.int32)
        host = tokens.tobytes() + confidence.tobytes() + errors.tobytes()
        got_tokens, got_confidence, got_errors = _unpack_result(host, k)
        np.testing.assert_array_equal(got_tokens, tokens[:k])
        np.testing.assert_array_equal(got_confidence, confidence[:k])
        np.testing.assert_array_equal(got_errors, errors[:k])

    @unittest.skipUnless(os.path.exists(REAL_GGUF), "set INK2_TEST_DSPARK to the dspark-Inkling-2-Mini GGUF")
    def test_real_artifact_storage_plan_stays_quantized(self):
        g = GGUF(REAL_GGUF)
        c = DSparkConfig.from_gguf(g)
        plan = weight_storage_plan(g, c)
        self.assertEqual(sum(storage == "q8" for storage, _, _ in plan.values()), 27)
        self.assertEqual(sum(nbytes for storage, _, nbytes in plan.values() if storage == "q8"), 278249472)
        self.assertEqual(plan["markov_w1.weight"][0], "bf16")
        self.assertEqual(plan["markov_w1.weight"][2], 102924288)
        self.assertEqual(sum(nbytes for _, _, nbytes in plan.values()), 399389248)

    def test_supplied_plan_and_cupy_requirement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_fixture(tmp)
            g = GGUF(path)
            c = DSparkConfig.from_gguf(g)
            plan = weight_storage_plan(g, c, synthetic_weights())
            self.assertTrue(all(storage == "f32" for name, (storage, _, _) in plan.items()
                                if name != "markov_w1.weight"))
            self.assertEqual(plan["markov_w1.weight"][0], "bf16")
        with self.assertRaisesRegex(ValueError, "requires CuPy"):
            DSparkDrafterGPU("not-opened.gguf", SyntheticTarget(), xp=np)


@unittest.skipUnless(os.path.exists(REAL_GGUF), "set INK2_TEST_DSPARK to the dspark-Inkling-2-Mini GGUF")
class RealArtifactTests(unittest.TestCase):
    def test_real_metadata_and_complete_tensor_inventory(self):
        g = GGUF(REAL_GGUF)
        c = DSparkConfig.from_gguf(g)
        self.assertEqual((c.hidden_size, c.n_layers, c.n_heads, c.n_kv_heads, c.head_dim),
                         (2304, 3, 24, 8, 128))
        self.assertEqual((c.intermediate_size, c.block_size, c.markov_rank, c.sliding_window),
                         (9216, 8, 256, 1024))
        self.assertEqual(c.target_visits, (5, 23, 41, 48))
        self.assertEqual(c.sliding_layers, (True, False, True))
        self.assertEqual((c.vocab_size, c.unpadded_vocab_size), (201024, 200058))
        shapes = validate_inventory(g, c)
        self.assertEqual(len(shapes), 54)
        self.assertEqual(shapes["joint_proj.weight"], (768, 5120))
        self.assertEqual(shapes["markov_w1.weight"], (201024, 256))
        self.assertEqual(shapes["blk.2.ffn_down.weight"], (2304, 9216))
        self.assertEqual(set(tensor_inventory(c)), set(shapes))


class SyntheticGraphTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = make_fixture(self.tmp.name)
        self.weights = synthetic_weights()
        self.target = SyntheticTarget()
        self.taps = np.random.default_rng(44).normal(size=(3, 4, 8)).astype(np.float32)

    def tearDown(self):
        self.tmp.cleanup()

    def drafter(self, **kwargs):
        return DSparkDrafter(self.path, self.target, max_context=16, weights=self.weights, **kwargs)

    def test_inventory_rejects_bad_metadata_and_shapes(self):
        bad_kv = tiny_kv()
        bad_kv["dflash.target_layers"] = [5, 23, 41, 47]
        bad_path = make_fixture(self.tmp.name, kv=bad_kv)
        with self.assertRaisesRegex(ValueError, "target_layers"):
            DSparkConfig.from_gguf(GGUF(bad_path))
        bad_weights = dict(self.weights)
        bad_weights["mask_embd.weight"] = np.zeros(9, np.float32)
        bad_shape_path = make_fixture(self.tmp.name, weights=bad_weights)
        with self.assertRaisesRegex(ValueError, "GGUF shape"):
            validate_inventory(GGUF(bad_shape_path), DSparkConfig.from_gguf(GGUF(bad_shape_path)))
        missing = dict(fixture_arrays(self.weights))
        del missing["joint_proj.bias"]
        missing_path = os.path.join(self.tmp.name, "missing.gguf")
        write_gguf(missing_path, tiny_kv(), missing)
        with self.assertRaisesRegex(ValueError, "missing DSpark tensor"):
            validate_inventory(GGUF(missing_path), DSparkConfig.from_gguf(GGUF(missing_path)))

    def test_real_loader_path_matches_synthetic_weight_path(self):
        loaded = DSparkDrafter(self.path, self.target, max_context=16)
        try:
            injected = self.drafter()
            try:
                loaded.ingest(self.taps[0])
                injected.ingest(self.taps[0])
                a = loaded.propose(2, 3)
                b = injected.propose(2, 3)
                np.testing.assert_array_equal(a.tokens, b.tokens)
                for name in self.weights:
                    np.testing.assert_array_equal(loaded.weights.get(name), self.weights[name], err_msg=name)
                np.testing.assert_allclose(a.confidence, b.confidence, rtol=0, atol=0)
                self.assertGreater(loaded.memory_usage()["loaded_weight_bytes"], 0)
            finally:
                injected.close()
        finally:
            loaded.close()

    def test_complete_graph_matches_independent_oracle(self):
        d = self.drafter()
        try:
            d.ingest(self.taps[:2])
            got = d.propose(3, 3)
            tokens, confidence = oracle_propose(self.weights, self.target, self.taps[:2], 3, 3)
            np.testing.assert_array_equal(got.tokens, tokens)
            np.testing.assert_allclose(got.confidence, confidence, rtol=2e-6, atol=2e-6)
        finally:
            d.close()

    def test_candidates_deterministic_and_snapshot_rolls_back_cache(self):
        d = self.drafter()
        try:
            d.ingest({visit: self.taps[0, i] for i, visit in enumerate((5, 23, 41, 48))})
            checkpoint = d.snapshot()
            first = d.propose(1, 3)
            d.restore(checkpoint)
            after = d.snapshot()
            for a, b in zip(checkpoint.keys + checkpoint.values + (checkpoint.context,),
                            after.keys + after.values + (after.context,)):
                np.testing.assert_array_equal(a, b)
            second = d.propose(1, 3)
            np.testing.assert_array_equal(first.tokens, second.tokens)
            np.testing.assert_array_equal(first.confidence, second.confidence)
            self.assertEqual(d.position, 1)
            d.ingest(self.taps[1])
            third = d.propose(4, 2)
            tokens, confidence = oracle_propose(self.weights, self.target, self.taps[:2], 4, 2)
            np.testing.assert_array_equal(third.tokens, tokens)
            np.testing.assert_allclose(third.confidence, confidence, rtol=2e-6, atol=2e-6)
        finally:
            d.close()

    def test_reset_clears_committed_and_speculative_state(self):
        d = self.drafter()
        try:
            d.ingest(self.taps[:2])
            d.propose(3, 3)
            d.reset()
            self.assertEqual(d.position, 0)
            for cache in d._caches:
                self.assertFalse(np.any(cache.k))
                self.assertFalse(np.any(cache.v))
            self.assertFalse(np.any(d._context))
            d.ingest(self.taps[0])
            np.testing.assert_array_equal(d.propose(2, 3).tokens,
                                          oracle_propose(self.weights, self.target,
                                                         self.taps[:1], 2, 3)[0])
        finally:
            d.close()

    def test_proposal_ties_choose_lowest_token_id(self):
        weights = dict(self.weights)
        weights["dspark_hidden_out.weight"] = np.zeros_like(weights["dspark_hidden_out.weight"])
        weights["dspark_hidden_out.bias"] = np.zeros_like(weights["dspark_hidden_out.bias"])
        self.target.output.fill(0)
        d = DSparkDrafter(self.path, self.target, max_context=16, weights=weights)
        try:
            d.ingest(self.taps[0])
            proposal = d.propose(2, 3)
            np.testing.assert_array_equal(proposal.tokens, np.zeros(3, np.int32))
            np.testing.assert_allclose(proposal.confidence, np.full(3, 1 / 7, np.float32),
                                       rtol=1e-6, atol=1e-6)
        finally:
            d.close()

    def test_batch_ingest_and_argument_validation(self):
        d = self.drafter()
        try:
            with self.assertRaisesRegex(ValueError, "ingest the anchor"):
                d.propose(1, 1)
            d.ingest(self.taps[:2])
            with self.assertRaisesRegex(ValueError, "continue at committed position"):
                d.ingest(self.taps[0], position=0)
            with self.assertRaisesRegex(ValueError, "k must be"):
                d.propose(1, 4)
            with self.assertRaisesRegex(ValueError, "scored vocabulary"):
                d.propose(8, 1)
            before = d.snapshot()
            original = self.target.embedding
            self.target.embedding = lambda token: np.zeros(7, np.float32)
            try:
                with self.assertRaisesRegex(ValueError, "wrong hidden shape"):
                    d.propose(1, 1)
            finally:
                self.target.embedding = original
                d.restore(before)
            self.assertEqual(d.position, 2)
        finally:
            d.close()


if __name__ == "__main__":
    unittest.main()
