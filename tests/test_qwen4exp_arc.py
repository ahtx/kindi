# SPDX-License-Identifier: AGPL-3.0-only
"""Qwen4 Arc experts: exact routed sums, the bounded hot set and its eviction.

The fake model is a real memmap of Q4_K gate/up and IQ4_XS down expert bytes.  The expected
value decodes those same bytes with ``kindi.qwen4exp_quant.decode`` and does the reference's
softmax-top-k -> SiLU(gate)*up -> down -> weighted-sum arithmetic in NumPy, so a wrong expert
offset, a transposed down matrix or a lost slot weight cannot pass.
"""
import os

import numpy as np
import pytest

from kindi import qwen4exp_arc as arc
from kindi import qwen4exp_quant as Q

H = 2048
FF = 512
E = 4
GATE_ROWS, GATE_COLS = FF, H
DOWN_ROWS, DOWN_COLS = H, FF


def _q4k_raw(rows, cols, seed=0, d=0.03125, experts=1):
    nb = rows * cols // 256 * experts
    rng = np.random.default_rng(seed)
    raw = np.empty((nb, 144), dtype=np.uint8)
    raw[:, 0:2] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
    raw[:, 2:4] = np.frombuffer(np.float16(d / 2).tobytes(), dtype=np.uint8)
    raw[:, 4:16] = rng.integers(0, 256, size=(nb, 12), dtype=np.uint8)
    raw[:, 16:144] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
    return raw.tobytes()


def _iq4xs_raw(rows, cols, seed=0, d=0.03125, experts=1):
    nb = rows * cols // 256 * experts
    rng = np.random.default_rng(seed)
    raw = np.empty((nb, 136), dtype=np.uint8)
    raw[:, 0:2] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
    raw[:, 2:4] = rng.integers(0, 256, size=(nb, 2), dtype=np.uint8)
    raw[:, 4:8] = rng.integers(0, 256, size=(nb, 4), dtype=np.uint8)
    raw[:, 8:136] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
    return raw.tobytes()


def _round_d(rows, cols, seed, d=0.03125):
    return _q4k_raw(rows, cols, seed=seed, d=d, experts=E)


def _round_down(rows, cols, seed, d=0.03125):
    return _iq4xs_raw(rows, cols, seed=seed, d=d, experts=E)


class _W(object):
    def __init__(self, t):
        self.t = t


class _Model(object):
    L = 1

    def __init__(self, t):
        self.w = _W(t)


def _files(tmp_path, seed=0):
    specs = {
        "ffn_gate_exps.weight": (GATE_COLS, GATE_ROWS, Q.Q4_K,
                                 _round_d(GATE_ROWS, GATE_COLS, seed, d=0.001)),
        "ffn_up_exps.weight": (GATE_COLS, GATE_ROWS, Q.Q4_K,
                               _round_d(GATE_ROWS, GATE_COLS, seed + 1, d=0.001)),
        "ffn_down_exps.weight": (DOWN_COLS, DOWN_ROWS, Q.IQ4_XS,
                                 _round_down(DOWN_ROWS, DOWN_COLS, seed + 2, d=0.001)),
    }
    t = {}
    for i, (name, (cols, rows, ty, raw)) in enumerate(sorted(specs.items())):
        path = tmp_path / ("%d.bin" % i)
        path.write_bytes(raw)
        mm = np.memmap(path, np.uint8, mode="r")
        t["blk.0." + name] = (mm, 0, [cols, rows, E], ty)
    return _Model(t)


def _want(x, ids, weights, model):
    from kindi.qwen4exp_quant import decode

    out = np.zeros_like(x, dtype=np.float32)
    for expert in np.unique(ids).tolist():
        tok, slot = np.where(ids == expert)
        xe = x[tok]
        mats = []
        for name in arc.EXPERT_NAMES:
            mm, base, ne, ty = model.w.t["blk.0." + name]
            n = ne[0] * ne[1]
            size = Q.nbytes(ty, n)
            raw = mm[expert * size:(expert + 1) * size]
            mats.append(decode(ty, bytes(raw), n).reshape(ne[1], ne[0]))
        wg, wu, wd = mats
        ye = (xe @ wg.T)
        ye = (ye / (1.0 + np.exp(-ye))) * (xe @ wu.T)
        ye = ye @ wd.T
        out[tok] += ye * weights[tok, slot][:, None]
    return out


@pytest.fixture(scope="module")
def device_name():
    return os.environ.get("KINDI_QWEN4_ARC_DEVICE") or "Arc"


def _experts(model, device_name, hot_gb):
    try:
        return arc.ArcExperts(model, device_name=device_name, hot_gb=hot_gb, log=lambda *a: None)
    except RuntimeError as exc:
        pytest.skip("Intel OpenCL device %r unavailable: %s" % (device_name, exc))


def test_routed_experts_match_the_decoded_reference(tmp_path, device_name):
    model = _files(tmp_path, seed=3)
    x = np.random.default_rng(4).standard_normal((2, H)).astype(np.float32)
    ids = np.array([[0, 1], [1, 0]], dtype=np.int64)
    weights = np.array([[0.6, 0.4], [0.5, 0.5]], dtype=np.float32)
    dev = _experts(model, device_name, 0)
    try:
        got = dev.forward(0, x, ids, weights)
        want = _want(x, ids, weights, model)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-3)
        assert got.shape == x.shape
        assert dev.stats()["experts"] == 0          # hot_gb=0 streams every expert once
        assert dev.stats()["uploads"] == 6          # two experts x three matrices
    finally:
        dev.close()


def test_the_hot_set_keeps_and_reuses_an_expert(tmp_path, device_name):
    model = _files(tmp_path, seed=5)
    x = np.random.default_rng(6).standard_normal((1, H)).astype(np.float32)
    ids = np.array([[0, 1]], dtype=np.int64)
    weights = np.array([[0.5, 0.5]], dtype=np.float32)
    need = 2 * Q.nbytes(Q.Q4_K, GATE_ROWS * GATE_COLS) + Q.nbytes(Q.IQ4_XS, DOWN_ROWS * DOWN_COLS)
    dev = _experts(model, device_name, need * 2.5 / (1 << 30))
    try:
        first = dev.forward(0, x, ids, weights)
        second = dev.forward(0, x, ids, weights)
        np.testing.assert_array_equal(first, second)
        stats = dev.stats()
        assert stats["experts"] == 2 and stats["hits"] == 2 and stats["misses"] == 2
        assert stats["bytes"] == 2 * need
    finally:
        dev.close()


def test_an_expert_beyond_the_budget_is_released_after_use(tmp_path, device_name):
    model = _files(tmp_path, seed=7)
    x = np.random.default_rng(8).standard_normal((1, H)).astype(np.float32)
    ids = np.array([[0, 1]], dtype=np.int64)
    weights = np.array([[0.5, 0.5]], dtype=np.float32)
    dev = _experts(model, device_name, 0)
    try:
        dev.forward(0, x, ids, weights)
        assert dev.stats()["experts"] == 0 and dev.stats()["bytes"] == 0
        assert len(dev.q4.buffers) == 0 and len(dev.iq4xs.buffers) == 0
    finally:
        dev.close()


def test_the_lru_evicts_to_stay_inside_the_budget(tmp_path, device_name):
    model = _files(tmp_path, seed=9)
    x = np.random.default_rng(10).standard_normal((2, H)).astype(np.float32)
    ids = np.array([[0, 1], [2, 3]], dtype=np.int64)
    weights = np.full((2, 2), 0.5, dtype=np.float32)
    need = 2 * Q.nbytes(Q.Q4_K, GATE_ROWS * GATE_COLS) + Q.nbytes(Q.IQ4_XS, DOWN_ROWS * DOWN_COLS)
    dev = _experts(model, device_name, need * 2.5 / (1 << 30))
    try:
        got = dev.forward(0, x, ids, weights)
        want = _want(x, ids, weights, model)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-3)
        stats = dev.stats()
        assert stats["experts"] == 2 and stats["bytes"] <= dev.budget
        assert stats["evictions"] == 2
    finally:
        dev.close()


def test_an_unknown_expert_and_a_bad_shape_are_refused(tmp_path, device_name):
    model = _files(tmp_path, seed=11)
    dev = _experts(model, device_name, 0)
    try:
        x = np.zeros((1, H), dtype=np.float32)
        with pytest.raises(ValueError, match="outside"):
            dev.forward(0, x, np.array([[E, 0]]), np.array([[0.5, 0.5]], dtype=np.float32))
        with pytest.raises(ValueError, match="must be"):
            dev.forward(0, x, np.array([[0]]), np.array([[0.5, 0.5]], dtype=np.float32))
    finally:
        dev.close()


def test_expert_ids_are_validated_before_the_hot_set_is_touched():
    """Floats, strings, bools and out-of-range ids must not truncate or evict."""
    dev = arc.ArcExperts.__new__(arc.ArcExperts)
    dev._closed = False
    dev._experts = lambda layer, name: E
    sentinel = object()
    dev.cache = {(9, 9): sentinel}
    dev.bytes = 123
    dev.evictions = 0
    x = np.zeros((1, H), dtype=np.float32)
    weights = np.ones((1, 1), dtype=np.float32)
    for bad in (np.array([[1.5]]), np.array([["1"]]), np.array([[True]])):
        with pytest.raises(ValueError, match="integer array"):
            dev.forward(0, x, bad, weights)
    for bad in (np.array([[-1]]), np.array([[E]])):
        with pytest.raises(ValueError, match="outside 0"):
            dev.forward(0, x, bad, weights)
    with pytest.raises(ValueError, match="outside 0"):
        dev._ensure(0, E)
    assert dev.cache == {(9, 9): sentinel} and dev.bytes == 123 and dev.evictions == 0


def test_close_is_idempotent(tmp_path, device_name):
    dev = _experts(_files(tmp_path, seed=13), device_name, 0)
    dev.close()
    dev.close()
    with pytest.raises(RuntimeError, match="closed"):
        dev.forward(0, np.zeros((1, H), dtype=np.float32), np.array([[0]]),
                    np.array([[1.0]], dtype=np.float32))


def test_a_token_count_mismatch_is_a_value_error_before_indexing(tmp_path, device_name):
    model = _files(tmp_path, seed=17)
    dev = _experts(model, device_name, 0)
    try:
        with pytest.raises(ValueError, match="must be"):
            dev.forward(0, np.zeros((2, H), dtype=np.float32),
                        np.array([[0, 1]], dtype=np.int64),
                        np.array([[0.5, 0.5]], dtype=np.float32))
    finally:
        dev.close()


def test_an_expert_larger_than_the_budget_is_not_cached(tmp_path, device_name):
    model = _files(tmp_path, seed=19)
    x = np.random.default_rng(20).standard_normal((1, H)).astype(np.float32)
    ids = np.array([[0, 1]], dtype=np.int64)
    weights = np.array([[0.5, 0.5]], dtype=np.float32)
    need = 2 * Q.nbytes(Q.Q4_K, GATE_ROWS * GATE_COLS) + Q.nbytes(Q.IQ4_XS, DOWN_ROWS * DOWN_COLS)
    dev = _experts(model, device_name, need * 0.99 / (1 << 30))
    try:
        got = dev.forward(0, x, ids, weights)
        want = _want(x, ids, weights, model)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-3)
        assert dev.stats()["experts"] == 0 and dev.stats()["bytes"] == 0
    finally:
        dev.close()


def test_q6_k_is_a_runnable_expert_type():
    assert Q.Q6_K in arc.KERNELS


def _q6k_raw(rows, cols, seed=0, d=1e-6, experts=1):
    nb = rows * cols // 256 * experts
    rng = np.random.default_rng(seed)
    raw = np.empty((nb, 210), dtype=np.uint8)
    raw[:, 0:128] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
    raw[:, 128:192] = rng.integers(0, 256, size=(nb, 64), dtype=np.uint8)
    raw[:, 192:208] = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
    raw[:, 208:210] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
    return raw.tobytes()


def test_q6_k_experts_are_dispatched_to_the_q6_kernel(tmp_path, device_name):
    raw_gate = _q6k_raw(GATE_ROWS, GATE_COLS, seed=41, experts=E)
    raw_up = _q6k_raw(GATE_ROWS, GATE_COLS, seed=42, experts=E)
    raw_down = _q6k_raw(DOWN_ROWS, DOWN_COLS, seed=43, experts=E)
    t = {}
    for i, (name, cols, rows, raw) in enumerate((
            ("ffn_gate_exps.weight", GATE_COLS, GATE_ROWS, raw_gate),
            ("ffn_up_exps.weight", GATE_COLS, GATE_ROWS, raw_up),
            ("ffn_down_exps.weight", DOWN_COLS, DOWN_ROWS, raw_down))):
        path = tmp_path / ("q6-%d.bin" % i)
        path.write_bytes(raw)
        t["blk.0." + name] = (np.memmap(path, np.uint8, mode="r"), 0, [cols, rows, E], Q.Q6_K)
    model = _Model(t)
    x = np.random.default_rng(44).standard_normal((1, H)).astype(np.float32)
    ids = np.array([[0, 1]], dtype=np.int64)
    weights = np.array([[0.5, 0.5]], dtype=np.float32)
    dev = _experts(model, device_name, 1)
    try:
        got = dev.forward(0, x, ids, weights)
        want = _want(x, ids, weights, model)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-3)
    finally:
        dev.close()
