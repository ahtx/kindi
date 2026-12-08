# SPDX-License-Identifier: AGPL-3.0-only
"""Q5_K dequantizing GEMV: exact CPU reference and the Arc kernel against it.

The CPU test runs everywhere; the kernel tests skip when no Intel GPU is visible.  Every device
comparison decodes the same bytes with ``kindi.qwen4exp_quant.decode`` and does ``x @ w.T`` in NumPy,
so a wrong high-bit run, scale group or row offset cannot pass as a rounding difference.
"""
import os

import numpy as np
import pytest

from kindi import intel_q5k as q5

Q5K_DEVICE = os.environ.get("KINDI_Q5K_DEVICE") or "Arc"


def q5k_raw(rows, cols, seed=0, d=0.03125, dmin=0.015625):
    """Valid Q5_K bytes: every block has finite fp16 scales and random scale/min/code fields."""
    nb = rows * cols // 256
    rng = np.random.default_rng(seed)
    raw = np.empty((nb, 176), dtype=np.uint8)
    raw[:, 0:2] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
    raw[:, 2:4] = np.frombuffer(np.float16(dmin).tobytes(), dtype=np.uint8)
    raw[:, 4:16] = rng.integers(0, 256, size=(nb, 12), dtype=np.uint8)
    raw[:, 16:48] = rng.integers(0, 256, size=(nb, 32), dtype=np.uint8)
    raw[:, 48:176] = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
    return raw.tobytes()


def test_reference_gemv_is_the_verified_decoder_then_a_matmul():
    rows, cols = 3, 512
    raw = q5k_raw(rows, cols, seed=4)
    x = np.arange(cols, dtype=np.float32).reshape(1, -1) / 32.0
    got = q5.reference_gemv(raw, rows, cols, x)
    from kindi.qwen4exp_quant import Q5_K, decode

    w = decode(Q5_K, raw, rows * cols).reshape(rows, cols)
    assert got.shape == (1, rows)
    assert np.array_equal(got, x @ w.T)


def test_reference_gemv_refuses_a_shape_its_blocks_cannot_fill():
    with pytest.raises(ValueError, match="multiple of 256"):
        q5.reference_gemv(b"", 1, 512 - 1, np.zeros((1, 511), dtype=np.float32))
    with pytest.raises(ValueError, match="expected 352"):
        q5.reference_gemv(b"\0" * 176, 1, 512, np.zeros((1, 512), dtype=np.float32))
    with pytest.raises(ValueError, match="x must be"):
        q5.reference_gemv(q5k_raw(1, 256), 1, 256, np.zeros((1, 255), dtype=np.float32))


@pytest.fixture(scope="module")
def q5_device():
    try:
        dev = q5.Q5KMatVec(device_name=Q5K_DEVICE)
    except RuntimeError as exc:
        pytest.skip("Intel OpenCL device %r unavailable: %s" % (Q5K_DEVICE, exc))
    yield dev
    dev.close()


def test_device_gemv_matches_the_cpu_reference(q5_device):
    rng = np.random.default_rng(9)
    for index, (rows, cols, tokens) in enumerate(((7, 256, 1), (5, 512, 3), (3, 768, 2))):
        key = "test.mixed.%d" % index
        raw = q5k_raw(rows, cols, seed=10 + index)
        q5_device.add(key, raw, rows, cols)
        x = rng.standard_normal((tokens, cols)).astype(np.float32)
        got = q5_device.matmul(key, x)
        want = q5.reference_gemv(raw, rows, cols, x)
        assert got.shape == (tokens, rows)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=1e-3)


def test_device_gemv_reads_every_value_of_every_block(q5_device):
    """x = 1 checks the whole row sum: a skipped lane, wrong high bit or wrong scale group moves it."""
    rows, cols = 4, 512
    raw = q5k_raw(rows, cols, seed=21)
    key = "test.rowsum"
    q5_device.add(key, raw, rows, cols)
    got = q5_device.matmul(key, np.ones((1, cols), dtype=np.float32))
    want = q5.reference_gemv(raw, rows, cols, np.ones((1, cols), dtype=np.float32))
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-3)


def test_device_gemv_waits_with_the_blocking_read_not_an_extra_finish(q5_device, monkeypatch):
    """The input read is CL_TRUE, so a separate clFinish is a redundant host trip."""
    rows, cols = 3, 512
    key = "test.no-extra-finish"
    raw = q5k_raw(rows, cols, seed=22)
    q5_device.add(key, raw, rows, cols)
    x = np.random.default_rng(23).standard_normal((1, cols)).astype(np.float32)

    def boom(*_args, **_kwargs):
        raise AssertionError("matmul must not call clFinish before its blocking read")

    monkeypatch.setattr(q5, "_finish", boom)
    got = q5_device.matmul(key, x)
    want = q5.reference_gemv(raw, rows, cols, x)
    np.testing.assert_allclose(got, want, rtol=2e-4, atol=1e-3)


def test_the_read_helper_is_the_blocking_read_matmul_relies_on():
    """`matmul` has no completion wait of its own; this helper must stay CL_TRUE."""
    from kindi import intel_cl

    observed = []

    class _Lib(object):
        def clEnqueueReadBuffer(self, queue, handle, blocking, offset, size,
                                pointer, wait_count, waits, event):
            observed.append((queue, handle, blocking, offset, size))
            return 0

    report = {"returncodes": {}}
    assert intel_cl._read_back(_Lib(), 11, 22, 4, report, "read") == b"\0" * 16
    assert observed == [(11, 22, 1, 0, 16)]
    assert report["returncodes"] == {"read": "0x00000000"}


@pytest.mark.parametrize("finish_fails", [False, True])
def test_matmul_drains_before_it_releases_the_input_when_the_read_fails(monkeypatch, finish_fails):
    """A failed finish is best effort; the read error must survive and the release follow it."""
    events = []
    blocking_seen = []

    class _Lib(object):
        def clEnqueueNDRangeKernel(self, *_args):
            events.append("enqueue")
            return 0

        def clReleaseMemObject(self, handle):
            events.append(("release", handle))

    device = q5.Q5KMatVec.__new__(q5.Q5KMatVec)
    device.lib, device.context, device.report = _Lib(), 1, {}
    device.queue, device.kernel, device.buffers = 2, 3, {"one": 7}
    device.shapes, device._scratch_buffers, device.calls = {"one": (4, 256)}, {}, 0
    device._scratch = lambda *_args, **_kwargs: 42

    def fail_read(*_args, blocking=1, **_kwargs):
        blocking_seen.append(blocking)
        raise ValueError("injected read failure")

    def finish(*_args, **_kwargs):
        events.append("finish")
        if finish_fails:
            raise RuntimeError("injected finish failure")

    monkeypatch.setattr(q5, "create_buffer", lambda *_args, **_kwargs: 41)
    monkeypatch.setattr(q5, "_set_arg", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(q5, "_read_back", fail_read)
    monkeypatch.setattr(q5, "_finish", finish)
    with pytest.raises(ValueError, match="injected read failure"):
        device.matmul("one", np.zeros((1, 256), dtype=np.float32))
    assert events == ["enqueue", "finish", ("release", 41)]
    assert blocking_seen == [1]


def test_device_refuses_a_tensor_the_kernel_cannot_index(q5_device):
    with pytest.raises(ValueError, match="multiple of 256"):
        q5_device.add("test.bad", b"\0" * 176, 1, 512 - 1)
    with pytest.raises(ValueError, match="expected 352"):
        q5_device.add("test.short", b"\0" * 176, 1, 512)
    with pytest.raises(KeyError, match="not uploaded"):
        q5_device.matmul("test.missing", np.zeros((1, 256), dtype=np.float32))


@pytest.mark.parametrize("d,dmin", [
    (5.6505203e-05, 0.015625),              # a real subnormal fp16 scale
    (5.9604645e-08, 5.9604645e-08),         # the smallest positive fp16 subnormal
    (-0.03125, -0.015625),                  # the sign field, not an implicit positive
])
def test_reference_gemv_keeps_the_scale_edge_values(d, dmin):
    """A normal-only decoder would drop these; the reference must decode them exactly."""
    rows, cols = 3, 512
    raw = q5k_raw(rows, cols, seed=31, d=d, dmin=dmin)
    x = np.arange(cols, dtype=np.float32).reshape(1, -1) / 32.0
    got = q5.reference_gemv(raw, rows, cols, x)
    from kindi.qwen4exp_quant import Q5_K, decode

    want = x @ decode(Q5_K, raw, rows * cols).reshape(rows, cols).T
    assert np.array_equal(got, want)


def test_device_gemv_matches_the_reference_on_scale_edges(q5_device):
    rows, cols = 3, 512
    x = np.arange(cols, dtype=np.float32).reshape(1, -1) / 32.0
    for index, (d, dmin) in enumerate(((5.6505203e-05, 0.015625),
                                       (5.9604645e-08, 5.9604645e-08),
                                       (-0.03125, -0.015625))):
        raw = q5k_raw(rows, cols, seed=40 + index, d=d, dmin=dmin)
        key = "test.scale-edge.%d" % index
        q5_device.add(key, raw, rows, cols)
        got = q5_device.matmul(key, x)
        want = q5.reference_gemv(raw, rows, cols, x)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=1e-7)


def test_q6_shares_the_q5_context_and_queue(monkeypatch):
    """The Dory device opens one OpenCL session; its owner closes live children."""
    from kindi import intel_q6k as q6

    class _FakeLib(object):
        def __init__(self):
            self.releases = []
            self.contexts = self.queues = self.programs = 0

        def clCreateContext(self, *_args):
            self.contexts += 1
            return 10

        def clCreateCommandQueue(self, *_args):
            self.queues += 1
            return 20

        def clCreateProgramWithSource(self, *_args):
            self.programs += 1
            return 100 + self.programs

        def clBuildProgram(self, *_args):
            return 0

        def clCreateKernel(self, *_args):
            return 200 + self.programs

        def clReleaseMemObject(self, handle):
            self.releases.append(handle)

        def clReleaseKernel(self, handle):
            self.releases.append(handle)

        def clReleaseProgram(self, handle):
            self.releases.append(handle)

        def clReleaseCommandQueue(self, handle):
            self.releases.append(handle)

        def clReleaseContext(self, handle):
            self.releases.append(handle)

    lib = _FakeLib()
    monkeypatch.setattr(q5, "_open", lambda *_args: (lib, None))
    monkeypatch.setattr(q5, "_bind", lambda *_args: None)
    monkeypatch.setattr(q5, "_enumerate", lambda *_args: ([(0, 1, None)], None))
    monkeypatch.setattr(q5, "pick_device", lambda _lib, _devs, _idx, _name:
                        (0, {"name": "Fake", "max_work_group_size": 256}, None))
    monkeypatch.setattr(q5, "_build_log", lambda *_args: "")
    owner = q5.Q5KMatVec()
    child = q6.Q6KMatVec(share=owner)
    assert lib.contexts == 1 and lib.queues == 1
    assert child.lib is owner.lib
    assert child.context == owner.context == 10
    assert child.queue == owner.queue == 20
    assert child._device_handle == owner._device_handle
    assert child._owns_context is False
    assert child._parent is owner
    with pytest.raises(RuntimeError, match="context owner"):
        q6.Q6KMatVec(share=child)

    # Explicit child-first close leaves the owner's session alive.
    child.close()
    assert owner.context == 10 and owner.queue == 20
    assert 20 not in lib.releases and 10 not in lib.releases
    lib.releases.clear()

    # Closing the owner directly detaches and releases every live child before
    # its own program, queue and context, exactly once each.
    child = q6.Q6KMatVec(share=owner)
    sibling = q6.Q6KMatVec(share=owner)
    assert owner._children == {child, sibling}
    owner.close()
    assert child.lib is None and sibling.lib is None
    assert child._parent is None and sibling._parent is None
    assert owner.lib is None and not owner._children
    released = lib.releases
    assert len(released) == len(set(released)) == 8
    assert released[-2:] == [20, 10]
    for handle in (103, 203, 104, 204):
        assert released.index(handle) < released.index(101)
    assert released.index(101) < released.index(20)
    assert released.index(201) < released.index(20)

    # A context-manager exit, including one carrying a body exception, closes
    # the live child before releasing the shared session.
    lib.releases.clear()
    owner = q5.Q5KMatVec()
    child = q6.Q6KMatVec(share=owner)
    with pytest.raises(ValueError, match="body error"):
        with owner:
            raise ValueError("body error")
    assert child.lib is None and child._parent is None
    assert owner.lib is None and not owner._children
    assert lib.releases[-2:] == [20, 10]
    assert len(lib.releases) == len(set(lib.releases)) == 6


def test_a_failed_shared_build_leaves_the_owner_context_alive(monkeypatch):
    from kindi import intel_q6k as q6

    class _FakeLib(object):
        def __init__(self):
            self.releases = []
            self.contexts = self.queues = self.programs = self.builds = 0

        def clCreateContext(self, *_args):
            self.contexts += 1
            return 10

        def clCreateCommandQueue(self, *_args):
            self.queues += 1
            return 20

        def clCreateProgramWithSource(self, *_args):
            self.programs += 1
            return 100 + self.programs

        def clBuildProgram(self, *_args):
            self.builds += 1
            return 0 if self.builds == 1 else 1

        def clCreateKernel(self, *_args):
            return 200 + self.programs

        def _release(self, handle):
            self.releases.append(handle)

        clReleaseMemObject = clReleaseKernel = clReleaseProgram = _release
        clReleaseCommandQueue = clReleaseContext = _release

    lib = _FakeLib()
    monkeypatch.setattr(q5, "_open", lambda *_args: (lib, None))
    monkeypatch.setattr(q5, "_bind", lambda *_args: None)
    monkeypatch.setattr(q5, "_enumerate", lambda *_args: ([(0, 1, None)], None))
    monkeypatch.setattr(q5, "pick_device", lambda _lib, _devs, _idx, _name:
                        (0, {"name": "Fake", "max_work_group_size": 256}, None))
    monkeypatch.setattr(q5, "_build_log", lambda *_args: "build failed")
    owner = q5.Q5KMatVec()
    with pytest.raises(RuntimeError, match="clBuildProgram returned"):
        q6.Q6KMatVec(share=owner)
    assert lib.contexts == 1 and lib.queues == 1
    assert 10 not in lib.releases and 20 not in lib.releases
    assert owner.context == 10 and owner.queue == 20
    assert not owner._children and 102 in lib.releases and 101 not in lib.releases
    owner.close()
    assert 10 in lib.releases and 20 in lib.releases


def test_a_closed_device_refuses_matmul_instead_of_a_key_error():
    class _FakeLib(object):
        def __init__(self):
            self.released = []

        def clReleaseMemObject(self, handle):
            self.released.append(handle)

        def clReleaseKernel(self, handle):
            self.released.append(handle)

        def clReleaseProgram(self, handle):
            self.released.append(handle)

        def clReleaseCommandQueue(self, handle):
            self.released.append(handle)

        def clReleaseContext(self, handle):
            self.released.append(handle)

    device = q5.Q5KMatVec.__new__(q5.Q5KMatVec)
    device.lib, device.buffers = _FakeLib(), {"one": 7}
    device.kernel = device.program = device.queue = device.context = 1
    device._owns_context, device._parent, device._children = True, None, set()
    device.close()
    assert device.lib is None
    with pytest.raises(RuntimeError, match="closed"):
        device.matmul("one", np.zeros((1, 256), dtype=np.float32))
    device.close()                                        # idempotent


def test_scratch_keeps_the_old_buffer_when_reallocation_fails(monkeypatch):
    """A failed clCreateBuffer must not release the old handle or store the failed one."""
    class _Lib(object):
        def __init__(self):
            self.released = []

        def clReleaseMemObject(self, handle):
            self.released.append(handle)

    device = q5.Q5KMatVec.__new__(q5.Q5KMatVec)
    device.lib, device.context, device.report = _Lib(), 1, {}
    device._scratch_buffers = {"y": (41, 4)}

    def boom(*_args, **_kwargs):
        raise ValueError("clCreateBufferY returned CL_OUT_OF_HOST_MEMORY")

    monkeypatch.setattr(q5, "create_buffer", boom)
    with pytest.raises(ValueError, match="CL_OUT_OF_HOST_MEMORY"):
        device._scratch("y", 8, q5.CL_MEM_WRITE_ONLY, "clCreateBufferY")
    assert device._scratch_buffers["y"] == (41, 4)
    assert device.lib.released == []


def test_matmul_releases_the_input_buffer_when_the_output_allocation_fails(monkeypatch):
    """The output scratch is allocated after the input upload; an OOM there must not leak the input."""
    class _Lib(object):
        def __init__(self):
            self.released = []

        def clReleaseMemObject(self, handle):
            self.released.append(handle)

    device = q5.Q5KMatVec.__new__(q5.Q5KMatVec)
    device.lib, device.context, device.report = _Lib(), 1, {}
    device.queue, device.kernel, device.buffers = None, None, {"one": 7}
    device.shapes = {"one": (4, 256)}
    device._scratch_buffers = {}
    device.calls = 0

    def create(_lib, _ctx, _flags, _arr, _report, key):
        if key == "clCreateBufferY":
            raise ValueError("clCreateBufferY returned CL_OUT_OF_HOST_MEMORY")
        return 41

    monkeypatch.setattr(q5, "create_buffer", create)
    for _ in range(2):
        with pytest.raises(ValueError, match="CL_OUT_OF_HOST_MEMORY"):
            device.matmul("one", np.zeros((1, 256), dtype=np.float32))
    assert device.lib.released == [41, 41]


def test_scratch_successful_growth_releases_the_old_buffer(monkeypatch):
    class _Lib(object):
        def __init__(self):
            self.released = []

        def clReleaseMemObject(self, handle):
            self.released.append(handle)

    device = q5.Q5KMatVec.__new__(q5.Q5KMatVec)
    device.lib, device.context, device.report = _Lib(), 1, {}
    device._scratch_buffers = {"y": (41, 4)}
    monkeypatch.setattr(q5, "create_buffer", lambda *_a, **_k: 99)
    assert device._scratch("y", 8, q5.CL_MEM_WRITE_ONLY, "clCreateBufferY") == 99
    assert device.lib.released == [41]
    assert device._scratch_buffers["y"] == (99, 8)
