# SPDX-License-Identifier: AGPL-3.0-only
"""Q6_K dequantizing GEMV: exact CPU reference and the Arc kernel against it.

The CPU tests run everywhere; the device tests skip when no Intel GPU is visible.  Every device
comparison decodes the same bytes with ``kindi.qwen4exp_quant.decode`` and does ``x @ w.T`` in
NumPy, so a wrong high-bit part, scale half or row offset cannot pass as a rounding difference.
"""
import os

import numpy as np
import pytest

from kindi import intel_q5k as q5
from kindi import intel_q6k as q6

Q6K_DEVICE = os.environ.get("KINDI_Q6K_DEVICE") or "Arc"


def q5k_raw(rows, cols, seed=0, d=0.03125, dmin=0.015625):
    """Valid Q5_K bytes for the shared-session test; mirrors tests/test_intel_q5k.py."""
    nb = rows * cols // 256
    rng = np.random.default_rng(seed)
    raw = np.empty((nb, 176), dtype=np.uint8)
    raw[:, 0:2] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
    raw[:, 2:4] = np.frombuffer(np.float16(dmin).tobytes(), dtype=np.uint8)
    raw[:, 4:16] = rng.integers(0, 256, size=(nb, 12), dtype=np.uint8)
    raw[:, 16:48] = rng.integers(0, 256, size=(nb, 32), dtype=np.uint8)
    raw[:, 48:176] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
    return raw.tobytes()


def q6k_raw(rows, cols, seed=0, d=0.03125):
    """Valid Q6_K bytes: random low/high parts and signed scales, one finite fp16 scale."""
    nb = rows * cols // 256
    rng = np.random.default_rng(seed)
    raw = np.empty((nb, 210), dtype=np.uint8)
    raw[:, 0:128] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
    raw[:, 128:192] = rng.integers(0, 256, size=(nb, 64), dtype=np.uint8)
    raw[:, 192:208] = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
    raw[:, 208:210] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
    return raw.tobytes()


def test_reference_gemv_is_the_verified_decoder_then_a_matmul():
    rows, cols = 3, 512
    raw = q6k_raw(rows, cols, seed=4)
    x = np.arange(cols, dtype=np.float32).reshape(1, -1) / 32.0
    got = q6.reference_gemv(raw, rows, cols, x)
    from kindi.qwen4exp_quant import Q6_K, decode

    w = decode(Q6_K, raw, rows * cols).reshape(rows, cols)
    assert got.shape == (1, rows)
    assert np.array_equal(got, x @ w.T)


def test_reference_gemv_refuses_a_shape_its_blocks_cannot_fill():
    with pytest.raises(ValueError, match="multiple of 256"):
        q6.reference_gemv(b"", 1, 512 - 1, np.zeros((1, 511), dtype=np.float32))
    with pytest.raises(ValueError, match="expected 420"):
        q6.reference_gemv(b"\0" * 210, 1, 512, np.zeros((1, 512), dtype=np.float32))
    with pytest.raises(ValueError, match="x must be"):
        q6.reference_gemv(q6k_raw(1, 256), 1, 256, np.zeros((1, 255), dtype=np.float32))


@pytest.fixture(scope="module")
def q6_device():
    try:
        dev = q6.Q6KMatVec(device_name=Q6K_DEVICE)
    except RuntimeError as exc:
        pytest.skip("Intel OpenCL device %r unavailable: %s" % (Q6K_DEVICE, exc))
    yield dev
    dev.close()


def test_device_gemv_matches_the_cpu_reference(q6_device):
    rng = np.random.default_rng(9)
    for index, (rows, cols, tokens) in enumerate(((7, 256, 1), (5, 512, 3), (3, 768, 2))):
        key = "test.mixed.%d" % index
        raw = q6k_raw(rows, cols, seed=10 + index)
        q6_device.add(key, raw, rows, cols)
        x = rng.standard_normal((tokens, cols)).astype(np.float32)
        got = q6_device.matmul(key, x)
        want = q6.reference_gemv(raw, rows, cols, x)
        assert got.shape == (tokens, rows)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-3)


def test_device_gemv_reads_every_value_of_every_block(q6_device):
    """x = 1 checks the whole row sum: a skipped lane, wrong high part or wrong scale moves it."""
    rows, cols = 4, 512
    raw = q6k_raw(rows, cols, seed=21)
    key = "test.rowsum"
    q6_device.add(key, raw, rows, cols)
    got = q6_device.matmul(key, np.ones((1, cols), dtype=np.float32))
    want = q6.reference_gemv(raw, rows, cols, np.ones((1, cols), dtype=np.float32))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=2e-3)


def test_device_refuses_a_tensor_the_kernel_cannot_index(q6_device):
    with pytest.raises(ValueError, match="multiple of 256"):
        q6_device.add("test.bad", b"\0" * 210, 1, 512 - 1)
    with pytest.raises(ValueError, match="expected 420"):
        q6_device.add("test.short", b"\0" * 210, 1, 512)
    with pytest.raises(KeyError, match="not uploaded"):
        q6_device.matmul("test.missing", np.zeros((1, 256), dtype=np.float32))


@pytest.mark.parametrize("d", [
    5.6505203e-05,                          # a real subnormal fp16 scale
    5.9604645e-08,                          # the smallest positive fp16 subnormal
    -0.03125,                               # the sign field, not an implicit positive
])
def test_reference_gemv_keeps_the_scale_edge_values(d):
    """A normal-only decoder would drop these; the reference must decode them exactly."""
    rows, cols = 3, 512
    raw = q6k_raw(rows, cols, seed=31, d=d)
    x = np.arange(cols, dtype=np.float32).reshape(1, -1) / 32.0
    got = q6.reference_gemv(raw, rows, cols, x)
    from kindi.qwen4exp_quant import Q6_K, decode

    want = x @ decode(Q6_K, raw, rows * cols).reshape(rows, cols).T
    assert np.array_equal(got, want)


def test_shared_session_runs_both_kernels_and_closes_child_first():
    """One real context/queue carries both GEMVs; the child releases before its owner."""
    try:
        owner = q5.Q5KMatVec(device_name=Q6K_DEVICE)
    except RuntimeError as exc:
        pytest.skip("Intel OpenCL device %r unavailable: %s" % (Q6K_DEVICE, exc))
    child = None
    try:
        child = q6.Q6KMatVec(share=owner)
        assert child.context == owner.context
        assert child.queue == owner.queue
        assert child._parent is owner
        rows, cols = 3, 512
        raw5, raw6 = q5k_raw(rows, cols, seed=61), q6k_raw(rows, cols, seed=62)
        owner.add("test.shared.q5", raw5, rows, cols)
        child.add("test.shared.q6", raw6, rows, cols)
        x = np.random.default_rng(63).standard_normal((2, cols)).astype(np.float32)
        np.testing.assert_allclose(owner.matmul("test.shared.q5", x),
                                   q5.reference_gemv(raw5, rows, cols, x),
                                   rtol=2e-4, atol=1e-3)
        np.testing.assert_allclose(child.matmul("test.shared.q6", x),
                                   q6.reference_gemv(raw6, rows, cols, x),
                                   rtol=2e-4, atol=2e-3)
    finally:
        if child is not None:
            child.close()
        owner.close()
    assert owner.lib is None


def test_device_gemv_matches_the_reference_on_scale_edges(q6_device):
    rows, cols = 3, 512
    x = np.arange(cols, dtype=np.float32).reshape(1, -1) / 32.0
    for index, d in enumerate((5.6505203e-05, 5.9604645e-08, -0.03125)):
        raw = q6k_raw(rows, cols, seed=40 + index, d=d)
        key = "test.scale-edge.%d" % index
        q6_device.add(key, raw, rows, cols)
        got = q6_device.matmul(key, x)
        want = q6.reference_gemv(raw, rows, cols, x)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=1e-6)
