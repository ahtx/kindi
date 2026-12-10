"""kindi_hip.cupy_shim — Standalone, Zero-CuPy drop-in `cupy` runtime backed directly by ROCm HIP.

Registers `cupy`, `cupy.cuda`, `cupy.cuda.runtime`, `cupy.cuda.memory`, `cupy.cuda.driver`,
`cupy.cuda.device`, `cupy.cuda.compiler`, `cupy.cuda.function`, `cupy.cuda.nvrtc`,
`cupy_backends`, `cupy_backends.cuda`, `cupy_backends.cuda.libs`,
`cupy_backends.cuda.libs.cublas`, and `cupyx` in `sys.modules` before `kindi` is imported.

Covers 100% of the CuPy / cuBLAS / cupyx surface audited across all 114 files in Kindi 0.9.6,
with zero compilation of CuPy from source and zero Docker requirement on Windows or Linux.
"""
from __future__ import annotations

import contextlib
import ctypes
import gc
import math
import os
import re
import sys
import threading
import types
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover — handled gracefully when probing without numpy
    np = None  # type: ignore

from .rocm import (
    HIPBLAS_COMPUTE_16F,
    HIPBLAS_COMPUTE_32F,
    HIPBLAS_GEMM_DEFAULT,
    HIPBLAS_OP_C,
    HIPBLAS_OP_N,
    HIPBLAS_OP_T,
    HIPBLAS_R_16F,
    HIPBLAS_R_32F,
    HIPBLAS_R_64F,
    HIP_ERROR_NOT_READY,
    HIP_ERROR_OUT_OF_MEMORY,
    HIP_EVENT_DEFAULT,
    HIP_EVENT_DISABLE_TIMING,
    HIP_HOST_MALLOC_MAPPED,
    HIP_HOST_MALLOC_PORTABLE,
    HIP_MEMCPY_DEVICE_TO_DEVICE,
    HIP_MEMCPY_DEVICE_TO_HOST,
    HIP_MEMCPY_HOST_TO_DEVICE,
    HIP_MEMCPY_HOST_TO_HOST,
    HIP_R_16F,
    HIP_R_32F,
    HIP_STREAM_DEFAULT,
    HIP_STREAM_NON_BLOCKING,
    HIP_SUCCESS,
    ROCBLAS_DATATYPE_F16_R,
    ROCBLAS_DATATYPE_F32_R,
    ROCBLAS_DATATYPE_F64_R,
    ROCBLAS_GEMM_ALGO_STANDARD,
    ROCBLAS_OP_C,
    ROCBLAS_OP_N,
    ROCBLAS_OP_T,
    HipError,
    HipRuntime,
    get_runtime,
)
from .transpiler import compile_cached

_TLS = threading.local()


def _require_numpy():
    if np is None:
        raise RuntimeError(
            "kindi_hip: numpy is required for array operations (install with `pip install numpy`)."
        )
    return np


def _round_up_alloc(nbytes: int) -> int:
    """Round allocation size up to bucket boundary (512B small, power-of-2-sub-bucket large)."""
    if nbytes <= 0:
        return 512
    if nbytes <= 4096:
        return (nbytes + 511) & ~511
    if nbytes <= (1 << 20):
        return (nbytes + 4095) & ~4095
    # 1/8th power-of-two granularity reduces VRAM fragmentation on 8 GB / 12 GB discrete cards
    shift = max(12, nbytes.bit_length() - 4)
    gran = 1 << shift
    return (nbytes + gran - 1) & ~(gran - 1)


def _current_stream_ptr() -> int:
    stack = getattr(_TLS, "stream_stack", None)
    if stack:
        return stack[-1].ptr
    return 0


def _raw_host_ptr(buf: Any) -> int:
    if isinstance(buf, int):
        return buf
    if isinstance(buf, ctypes.c_void_p):
        return buf.value or 0
    if np is not None and isinstance(buf, np.ndarray):
        return int(buf.ctypes.data)
    if hasattr(buf, "ptr"):
        return int(buf.ptr)
    if isinstance(buf, (ctypes.Array, ctypes._SimpleCData)):
        return ctypes.addressof(buf)
    mv = memoryview(buf)
    arr = (ctypes.c_char * mv.nbytes).from_buffer(mv)
    return ctypes.addressof(arr)


# --------------------------------------------------------------------------- Exceptions
class OutOfMemoryError(MemoryError):
    """Drop-in for `cupy.cuda.memory.OutOfMemoryError`."""

    def __init__(self, size: int, total: int = 0):
        self.size = int(size)
        self.total = int(total)
        super().__init__(
            f"Out of memory allocating {size:,} bytes (allocated so far: {total:,} bytes)"
        )


# --------------------------------------------------------------------------- Memory & Pools
class UnownedMemory:
    """Drop-in for `cupy.cuda.UnownedMemory` wrapping an externally owned device pointer."""

    def __init__(self, ptr: int, size: int, owner: Any = None, device_id: int = -1):
        self.ptr = int(ptr)
        self.size = int(size)
        self.owner = owner
        self.device_id = int(device_id)


class _DeviceBlock:
    __slots__ = ("ptr", "size", "device_id", "pool", "_freed")

    def __init__(self, ptr: int, size: int, device_id: int, pool: Optional["MemoryPool"] = None):
        self.ptr = int(ptr)
        self.size = int(size)
        self.device_id = int(device_id)
        self.pool = pool
        self._freed = False

    def release(self) -> None:
        if self._freed or self.ptr == 0:
            return
        self._freed = True
        if self.pool is not None:
            self.pool._return_block(self.device_id, self.size, self.ptr)
        else:
            try:
                rt = get_runtime()
                rt.hip.hipFree(ctypes.c_void_p(self.ptr))
            except Exception:
                pass

    def __del__(self):
        self.release()


class MemoryPointer:
    """Drop-in for `cupy.cuda.MemoryPointer`."""

    __slots__ = ("mem", "offset", "ptr")

    def __init__(self, mem: Any, offset: int = 0):
        self.mem = mem
        self.offset = int(offset)
        self.ptr = int(mem.ptr) + self.offset if mem is not None else self.offset

    @property
    def device_id(self) -> int:
        return getattr(self.mem, "device_id", 0)

    @property
    def device(self) -> "Device":
        did = self.device_id
        return Device(did if did >= 0 else get_runtime().get_device())

    def __int__(self) -> int:
        return self.ptr

    def __add__(self, offset: int) -> "MemoryPointer":
        return MemoryPointer(self.mem, self.offset + int(offset))

    def __radd__(self, offset: int) -> "MemoryPointer":
        return self.__add__(offset)

    def __sub__(self, offset: int) -> "MemoryPointer":
        return MemoryPointer(self.mem, self.offset - int(offset))

    def copy_from_host(self, mem: Any, size: int) -> None:
        if size <= 0:
            return
        rt = get_runtime()
        rt.check(
            rt.hip.hipMemcpy(
                ctypes.c_void_p(self.ptr),
                ctypes.c_void_p(_raw_host_ptr(mem)),
                int(size),
                HIP_MEMCPY_HOST_TO_DEVICE,
            ),
            "hipMemcpy(H2D)",
        )

    def copy_from_host_async(self, mem: Any, size: int, stream: Any = None) -> None:
        if size <= 0:
            return
        rt = get_runtime()
        st = stream.ptr if hasattr(stream, "ptr") else int(stream or _current_stream_ptr())
        rt.check(
            rt.hip.hipMemcpyAsync(
                ctypes.c_void_p(self.ptr),
                ctypes.c_void_p(_raw_host_ptr(mem)),
                int(size),
                HIP_MEMCPY_HOST_TO_DEVICE,
                ctypes.c_void_p(st),
            ),
            "hipMemcpyAsync(H2D)",
        )

    def copy_to_host(self, mem: Any, size: int) -> None:
        if size <= 0:
            return
        rt = get_runtime()
        rt.check(
            rt.hip.hipMemcpy(
                ctypes.c_void_p(_raw_host_ptr(mem)),
                ctypes.c_void_p(self.ptr),
                int(size),
                HIP_MEMCPY_DEVICE_TO_HOST,
            ),
            "hipMemcpy(D2H)",
        )

    def copy_to_host_async(self, mem: Any, size: int, stream: Any = None) -> None:
        if size <= 0:
            return
        rt = get_runtime()
        st = stream.ptr if hasattr(stream, "ptr") else int(stream or _current_stream_ptr())
        rt.check(
            rt.hip.hipMemcpyAsync(
                ctypes.c_void_p(_raw_host_ptr(mem)),
                ctypes.c_void_p(self.ptr),
                int(size),
                HIP_MEMCPY_DEVICE_TO_HOST,
                ctypes.c_void_p(st),
            ),
            "hipMemcpyAsync(D2H)",
        )

    def copy_from_device(self, src: "MemoryPointer", size: int) -> None:
        if size <= 0:
            return
        rt = get_runtime()
        rt.check(
            rt.hip.hipMemcpy(
                ctypes.c_void_p(self.ptr),
                ctypes.c_void_p(int(src.ptr)),
                int(size),
                HIP_MEMCPY_DEVICE_TO_DEVICE,
            ),
            "hipMemcpy(D2D)",
        )

    def copy_from_device_async(self, src: "MemoryPointer", size: int, stream: Any = None) -> None:
        if size <= 0:
            return
        rt = get_runtime()
        st = stream.ptr if hasattr(stream, "ptr") else int(stream or _current_stream_ptr())
        rt.check(
            rt.hip.hipMemcpyAsync(
                ctypes.c_void_p(self.ptr),
                ctypes.c_void_p(int(src.ptr)),
                int(size),
                HIP_MEMCPY_DEVICE_TO_DEVICE,
                ctypes.c_void_p(st),
            ),
            "hipMemcpyAsync(D2D)",
        )

    def memset(self, value: int, size: int) -> None:
        if size <= 0:
            return
        rt = get_runtime()
        rt.check(rt.hip.hipMemset(ctypes.c_void_p(self.ptr), int(value), int(size)), "hipMemset")

    def memset_async(self, value: int, size: int, stream: Any = None) -> None:
        if size <= 0:
            return
        rt = get_runtime()
        st = stream.ptr if hasattr(stream, "ptr") else int(stream or _current_stream_ptr())
        rt.check(
            rt.hip.hipMemsetAsync(ctypes.c_void_p(self.ptr), int(value), int(size), ctypes.c_void_p(st)),
            "hipMemsetAsync",
        )


def _raw_malloc(size: int) -> MemoryPointer:
    rt = get_runtime()
    dev = rt.get_device()
    if size <= 0:
        return MemoryPointer(UnownedMemory(0, 0, device_id=dev), 0)
    p = ctypes.c_void_p()
    rc = rt.hip.hipMalloc(ctypes.byref(p), int(size))
    if rc == HIP_ERROR_OUT_OF_MEMORY or (rc != HIP_SUCCESS and not p.value):
        raise OutOfMemoryError(size)
    rt.check(rc, "hipMalloc")
    return MemoryPointer(_DeviceBlock(p.value or 0, int(size), dev, pool=None), 0)


class MemoryPool:
    """Bucketed per-device GPU memory pool (drop-in for `cupy.cuda.MemoryPool`)."""

    def __init__(self, allocator: Optional[Callable[[int], MemoryPointer]] = None):
        self._allocator = allocator
        self._lock = threading.Lock()
        self._free: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        self._used: Dict[int, int] = defaultdict(int)
        self._total: Dict[int, int] = defaultdict(int)
        self._limit: Dict[int, int] = {}

    def malloc(self, size: int) -> MemoryPointer:
        size = int(size)
        if self._allocator is not None:
            return self._allocator(size)
        rt = get_runtime()
        dev = rt.get_device()
        if size <= 0:
            return MemoryPointer(UnownedMemory(0, 0, device_id=dev), 0)

        bucket = _round_up_alloc(size)
        with self._lock:
            flist = self._free.get((dev, bucket))
            if flist:
                ptr = flist.pop()
                self._used[dev] += bucket
                return MemoryPointer(_DeviceBlock(ptr, bucket, dev, pool=self), 0)
            lim = self._limit.get(dev)
            if lim is not None and self._total[dev] + bucket > lim:
                pass  # attempt reclamation below

        p = ctypes.c_void_p()
        rc = rt.hip.hipMalloc(ctypes.byref(p), bucket)
        if rc != HIP_SUCCESS:
            # Reclaim cached blocks and dead Python wrappers, then retry once
            gc.collect()
            self.free_all_blocks(dev_id=dev)
            rc = rt.hip.hipMalloc(ctypes.byref(p), bucket)
            if rc != HIP_SUCCESS:
                # Try exact unrounded size on tight 8/12 GB cards
                rc2 = rt.hip.hipMalloc(ctypes.byref(p), size)
                if rc2 != HIP_SUCCESS:
                    raise OutOfMemoryError(size, self.total_bytes(dev))
                bucket = size

        with self._lock:
            self._used[dev] += bucket
            self._total[dev] += bucket
        return MemoryPointer(_DeviceBlock(p.value or 0, bucket, dev, pool=self), 0)

    def _return_block(self, dev: int, size: int, ptr: int) -> None:
        with self._lock:
            self._used[dev] = max(0, self._used[dev] - size)
            self._free[(dev, size)].append(ptr)

    def free_all_blocks(self, stream: Any = None, dev_id: Optional[int] = None) -> None:
        del stream
        to_free: List[Tuple[int, int, int]] = []
        with self._lock:
            keys = [k for k in list(self._free.keys()) if dev_id is None or k[0] == dev_id]
            for k in keys:
                d, sz = k
                ptrs = self._free.pop(k, [])
                for ptr in ptrs:
                    self._total[d] = max(0, self._total[d] - sz)
                    to_free.append((d, sz, ptr))
        if not to_free:
            return
        rt = get_runtime()
        for _, _, ptr in to_free:
            rt.hip.hipFree(ctypes.c_void_p(ptr))

    def free_all_free(self) -> None:
        self.free_all_blocks()

    def used_bytes(self, dev_id: Optional[int] = None) -> int:
        with self._lock:
            if dev_id is None:
                return sum(self._used.values())
            return self._used.get(dev_id, 0)

    def total_bytes(self, dev_id: Optional[int] = None) -> int:
        with self._lock:
            if dev_id is None:
                return sum(self._total.values())
            return self._total.get(dev_id, 0)

    def free_bytes(self, dev_id: Optional[int] = None) -> int:
        """Bytes held in cached free blocks (cupy.MemoryPool.free_bytes API)."""
        with self._lock:
            return sum(sz * len(ptrs) for (d, sz), ptrs in self._free.items()
                       if dev_id is None or d == dev_id)

    def n_free_blocks(self) -> int:
        with self._lock:
            return sum(len(v) for v in self._free.values())

    def set_limit(self, size: Optional[int] = None, fraction: Optional[float] = None) -> None:
        rt = get_runtime()
        dev = rt.get_device()
        if fraction is not None:
            _, total = rt.mem_get_info(dev)
            size = int(total * float(fraction))
        with self._lock:
            if size is None:
                self._limit.pop(dev, None)
            else:
                self._limit[dev] = int(size)


# Registry of live pinned host allocations: maps host_ptr -> (end_ptr, device_ptr).
# Used to auto-normalize `memcpy(..., kind=3 /* D2D */)` calls like `kindi/nanbeige.py:440`
# that rely on NVIDIA UVA accepting pinned host pointers as D2D endpoints (fails on Windows PAL!).
_PINNED_LOCK = threading.Lock()
_PINNED_RANGES: Dict[int, Tuple[int, int]] = {}


def _is_pinned_host_ptr(addr: int) -> bool:
    if not addr:
        return False
    with _PINNED_LOCK:
        for start, (end, _dp) in _PINNED_RANGES.items():
            if start <= addr < end:
                return True
    return False


def _normalize_memcpy_kind(dst: int, src: int, kind: int) -> int:
    """Fix NVIDIA-UVA `kind=3 (D2D)` copies involving pinned host memory on HIP Windows PAL."""
    k = int(kind)
    if k == HIP_MEMCPY_DEVICE_TO_DEVICE:
        d_host = _is_pinned_host_ptr(int(dst))
        s_host = _is_pinned_host_ptr(int(src))
        if d_host and s_host:
            return HIP_MEMCPY_HOST_TO_HOST
        if d_host and not s_host:
            return HIP_MEMCPY_DEVICE_TO_HOST
        if s_host and not d_host:
            return HIP_MEMCPY_HOST_TO_DEVICE
    return k


class PinnedMemory:
    """Page-locked, optionally device-mapped host memory (`cupy.cuda.PinnedMemory`).

    Implements the buffer protocol via `_ctypes_buf` so `np.frombuffer(pm, ...)` works directly.
    """

    def __init__(self, size: int, flags: int = HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_MAPPED):
        self.size = int(size)
        self.flags = int(flags)
        self.ptr = 0
        self.device_ptr = 0
        self._freed = False
        self._buf = None
        if self.size > 0:
            rt = get_runtime()
            p = ctypes.c_void_p()
            rc = rt.hip.hipHostMalloc(ctypes.byref(p), self.size, self.flags)
            if rc != HIP_SUCCESS:
                # Retry without MAPPED if runtime denies it
                rc = rt.hip.hipHostMalloc(ctypes.byref(p), self.size, HIP_HOST_MALLOC_PORTABLE)
                if rc != HIP_SUCCESS:
                    raise OutOfMemoryError(self.size)
                self.flags = HIP_HOST_MALLOC_PORTABLE
            self.ptr = p.value or 0
            if (self.flags & HIP_HOST_MALLOC_MAPPED) and hasattr(rt.hip, "hipHostGetDevicePointer"):
                dp = ctypes.c_void_p()
                if rt.hip.hipHostGetDevicePointer(ctypes.byref(dp), ctypes.c_void_p(self.ptr), 0) == HIP_SUCCESS:
                    self.device_ptr = dp.value or self.ptr
                else:
                    self.device_ptr = self.ptr
            else:
                self.device_ptr = self.ptr
            if self.ptr:
                with _PINNED_LOCK:
                    _PINNED_RANGES[self.ptr] = (self.ptr + self.size, self.device_ptr)
            self._buf = (ctypes.c_ubyte * self.size).from_address(self.ptr)

    def __buffer__(self, flags: int):  # Python 3.12+
        return memoryview(self._buf if self._buf is not None else b"")

    @property
    def buffer(self):
        return memoryview(self._buf) if self._buf is not None else memoryview(b"")

    def __len__(self) -> int:
        return self.size

    def release(self) -> None:
        if self._freed or self.ptr == 0:
            return
        self._freed = True
        self._buf = None
        old_ptr = self.ptr
        self.ptr = 0
        self.device_ptr = 0
        with _PINNED_LOCK:
            _PINNED_RANGES.pop(old_ptr, None)
        try:
            get_runtime().hip.hipHostFree(ctypes.c_void_p(old_ptr))
        except Exception:
            pass

    def __del__(self):
        self.release()


_PINNED_ARRAY_TYPES: Dict[int, type] = {}


def _pinned_array_type(size: int) -> type:
    size = max(0, int(size))
    cls = _PINNED_ARRAY_TYPES.get(size)
    if cls is None:
        cls = type(
            f"PinnedMemoryPointer_{size}",
            (ctypes.Array,),
            {
                "_type_": ctypes.c_ubyte,
                "_length_": size,
                "__int__": lambda self: self.ptr,
            },
        )
        if len(_PINNED_ARRAY_TYPES) < 256:
            _PINNED_ARRAY_TYPES[size] = cls
    return cls


def _make_pinned_pointer(mem: PinnedMemory, offset: int = 0):
    """Create a C-level buffer-protocol pinned pointer (works with `np.frombuffer` on Python 3.8–3.14+)."""
    off = int(offset)
    size = max(0, mem.size - off)
    ptr = (mem.ptr + off) if mem.ptr else 0
    dptr = (mem.device_ptr + off) if mem.device_ptr else ptr
    cls = _pinned_array_type(size)
    obj = cls.from_address(ptr) if (size > 0 and ptr) else cls()
    obj.mem = mem  # keeps PinnedMemory alive while any np.frombuffer view references `obj`
    obj.offset = off
    obj.ptr = ptr
    obj.device_ptr = dptr
    obj.size = size
    return obj


class PinnedMemoryPointer:
    """Factory drop-in for `cupy.cuda.PinnedMemoryPointer` exposing native C buffer protocol."""

    def __new__(cls, mem: PinnedMemory, offset: int = 0):
        return _make_pinned_pointer(mem, offset)


class PinnedMemoryPool:
    """Drop-in for `cupy.cuda.PinnedMemoryPool`."""

    def __init__(self):
        self._lock = threading.Lock()
        self._free: Dict[int, List[PinnedMemory]] = defaultdict(list)

    def malloc(self, size: int, flags: int = HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_MAPPED) -> PinnedMemoryPointer:
        bucket = _round_up_alloc(int(size))
        with self._lock:
            flist = self._free.get(bucket)
            if flist:
                pm = flist.pop()
                return PinnedMemoryPointer(pm, 0)
        pm = PinnedMemory(bucket, flags=flags)
        return PinnedMemoryPointer(pm, 0)

    def free_all_blocks(self) -> None:
        with self._lock:
            items = list(self._free.values())
            self._free.clear()
        for lst in items:
            for pm in lst:
                pm.release()

    def n_free_blocks(self) -> int:
        with self._lock:
            return sum(len(v) for v in self._free.values())


_DEFAULT_POOL = MemoryPool()
_DEFAULT_PINNED_POOL = PinnedMemoryPool()


def _alloc_device(size: int) -> MemoryPointer:
    alloc = getattr(_TLS, "allocator", None)
    if alloc is not None:
        return alloc(int(size))
    return _DEFAULT_POOL.malloc(int(size))


@contextlib.contextmanager
def using_allocator(allocator: Optional[Callable[[int], MemoryPointer]] = None):
    """Drop-in for `cupy.cuda.using_allocator`."""
    prev = getattr(_TLS, "allocator", None)
    _TLS.allocator = allocator
    try:
        yield
    finally:
        _TLS.allocator = prev


def alloc_pinned_memory(size: int, flags: int = HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_MAPPED) -> PinnedMemoryPointer:
    return PinnedMemoryPointer(PinnedMemory(int(size), flags=flags), 0)


# --------------------------------------------------------------------------- Device, Stream, Event
class Device:
    """Drop-in for `cupy.cuda.Device`."""

    def __init__(self, device: Optional[Union[int, "Device"]] = None):
        if isinstance(device, Device):
            self.id = device.id
        elif device is None:
            self.id = get_runtime().get_device()
        else:
            self.id = int(device)
        self._prev: Optional[int] = None

    def use(self) -> "Device":
        get_runtime().set_device(self.id)
        return self

    def __enter__(self) -> "Device":
        rt = get_runtime()
        self._prev = rt.get_device()
        if self._prev != self.id:
            rt.set_device(self.id)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._prev is not None and self._prev != self.id:
            get_runtime().set_device(self._prev)
        self._prev = None

    def synchronize(self) -> None:
        with self:
            rt = get_runtime()
            rt.check(rt.hip.hipDeviceSynchronize(), "hipDeviceSynchronize")

    @property
    def compute_capability(self) -> str:
        """Return safe emulated CUDA CC string for Kindi arch gates ('61' for gfx1031, '52' for gfx803)."""
        override = os.environ.get("KINDI_HIP_CC", "").strip()
        if override:
            return override
        return get_runtime().query_device(self.id).profile.emulated_cc

    @property
    def mem_info(self) -> Tuple[int, int]:
        return get_runtime().mem_get_info(self.id)

    @property
    def pci_bus_id(self) -> str:
        return get_runtime().query_device(self.id).pci_bus_id

    @property
    def attributes(self) -> Dict[str, Any]:
        # Real CuPy's Device.attributes is keyed by cudaDevAttr ENUM names
        # ("MultiProcessorCount", "MemoryClockRate", "GlobalMemoryBusWidth"),
        # not by the getDeviceProperties field names ("multiProcessorCount",
        # ...). kindi/nanbeige.py:302 and :357 read the enum form, so the shim
        # must provide it - returning only the property dict made the dense kq
        # engine die with KeyError: 'MemoryClockRate' before touching the GPU.
        # Both spellings are returned: the enum names the engines use and the
        # property names other callers may pass through.
        info = get_runtime().query_device(self.id)
        props = info.to_cupy_props()
        props.update({
            "MultiProcessorCount": info.multi_processor_count,
            "PhysicalMultiProcessorCount": info.physical_mp_count,
            "MemoryClockRate": info.mem_clock_rate_khz,
            "GlobalMemoryBusWidth": info.mem_bus_width,
            "ClockRate": info.clock_rate_khz,
            "MemoryBusWidth": info.mem_bus_width,
            "L2CacheSize": info.l2_cache_size,
            "WarpSize": info.warp_size,
            "MaxThreadsPerBlock": info.max_threads_per_block,
            "MaxThreadsPerMultiProcessor": info.max_threads_per_mp,
            "SharedMemPerBlock": info.max_shared_mem_per_block,
            "SharedMemPerMultiprocessor": info.shared_mem_per_mp,
            "RegsPerBlock": info.regs_per_block,
            "Integrated": int(info.is_integrated),
            "IsLargeBar": int(info.is_large_bar),
            "CanMapHostMemory": int(info.can_map_host_memory),
            "ConcurrentKernels": int(info.concurrent_kernels),
            "CooperativeLaunch": int(info.cooperative_launch),
            "AsyncEngineCount": int(info.async_engine_count),
            "UnifiedAddressing": int(info.unified_addressing),
            "MemoryPoolsSupported": int(info.memory_pools_supported),
        })
        return props

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Device) and self.id == other.id

    def __repr__(self) -> str:
        return f"<HIP Device {self.id}>"


class Event:
    """Drop-in for `cupy.cuda.Event`."""

    def __init__(self, block: bool = False, disable_timing: bool = False, interprocess: bool = False):
        del interprocess
        flags = HIP_EVENT_DEFAULT
        if block:
            flags |= 0x1
        if disable_timing:
            flags |= HIP_EVENT_DISABLE_TIMING
        rt = get_runtime()
        ev = ctypes.c_void_p()
        rt.check(rt.hip.hipEventCreateWithFlags(ctypes.byref(ev), flags), "hipEventCreateWithFlags")
        self.ptr = ev.value or 0
        self._freed = False

    def record(self, stream: Optional["Stream"] = None) -> None:
        rt = get_runtime()
        st = stream.ptr if stream is not None else _current_stream_ptr()
        rt.check(rt.hip.hipEventRecord(ctypes.c_void_p(self.ptr), ctypes.c_void_p(st)), "hipEventRecord")

    def synchronize(self) -> None:
        rt = get_runtime()
        rt.check(rt.hip.hipEventSynchronize(ctypes.c_void_p(self.ptr)), "hipEventSynchronize")

    @property
    def done(self) -> bool:
        rc = get_runtime().hip.hipEventQuery(ctypes.c_void_p(self.ptr))
        if rc == HIP_SUCCESS:
            return True
        if rc == HIP_ERROR_NOT_READY:
            return False
        get_runtime().check(rc, "hipEventQuery")
        return False

    def __del__(self):
        if not getattr(self, "_freed", True) and getattr(self, "ptr", 0):
            self._freed = True
            try:
                get_runtime().hip.hipEventDestroy(ctypes.c_void_p(self.ptr))
            except Exception:
                pass


def get_elapsed_time(start_event: Event, end_event: Event) -> float:
    rt = get_runtime()
    ms = ctypes.c_float(0.0)
    rt.check(
        rt.hip.hipEventElapsedTime(
            ctypes.byref(ms), ctypes.c_void_p(start_event.ptr), ctypes.c_void_p(end_event.ptr)
        ),
        "hipEventElapsedTime",
    )
    return float(ms.value)


class Stream:
    """Drop-in for `cupy.cuda.Stream`."""

    null: "Stream"

    def __init__(self, null: bool = False, non_blocking: bool = False, ptds: bool = False):
        del ptds
        self._owned = False
        if null:
            self.ptr = 0
        else:
            rt = get_runtime()
            st = ctypes.c_void_p()
            flags = HIP_STREAM_NON_BLOCKING if non_blocking else HIP_STREAM_DEFAULT
            rt.check(rt.hip.hipStreamCreateWithFlags(ctypes.byref(st), flags), "hipStreamCreateWithFlags")
            self.ptr = st.value or 0
            self._owned = True

    def use(self) -> "Stream":
        stack = getattr(_TLS, "stream_stack", None)
        if stack is None:
            _TLS.stream_stack = [self]
        elif stack:
            stack[-1] = self
        else:
            stack.append(self)
        return self

    def __enter__(self) -> "Stream":
        stack = getattr(_TLS, "stream_stack", None)
        if stack is None:
            stack = []
            _TLS.stream_stack = stack
        stack.append(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        stack = getattr(_TLS, "stream_stack", None)
        if stack:
            stack.pop()

    def synchronize(self) -> None:
        rt = get_runtime()
        rt.check(rt.hip.hipStreamSynchronize(ctypes.c_void_p(self.ptr)), "hipStreamSynchronize")

    @property
    def done(self) -> bool:
        rc = get_runtime().hip.hipStreamQuery(ctypes.c_void_p(self.ptr))
        return rc == HIP_SUCCESS

    def record(self, event: Optional[Event] = None) -> Event:
        ev = event if event is not None else Event()
        ev.record(self)
        return ev

    def wait_event(self, event: Event) -> None:
        rt = get_runtime()
        rt.check(
            rt.hip.hipStreamWaitEvent(ctypes.c_void_p(self.ptr), ctypes.c_void_p(event.ptr), 0),
            "hipStreamWaitEvent",
        )

    def begin_capture(self, mode: int = 0) -> None:
        rt = get_runtime()
        rt.check(rt.hip.hipStreamBeginCapture(ctypes.c_void_p(self.ptr), int(mode)), "hipStreamBeginCapture")

    def end_capture(self) -> "Graph":
        rt = get_runtime()
        g = ctypes.c_void_p()
        rt.check(rt.hip.hipStreamEndCapture(ctypes.c_void_p(self.ptr), ctypes.byref(g)), "hipStreamEndCapture")
        return Graph(g.value or 0)

    def __del__(self):
        if getattr(self, "_owned", False) and getattr(self, "ptr", 0):
            self._owned = False
            try:
                get_runtime().hip.hipStreamDestroy(ctypes.c_void_p(self.ptr))
            except Exception:
                pass


Stream.null = Stream(null=True)


class Graph:
    """Drop-in for `cupy.cuda.Graph`: a captured stream graph, instantiated once
    and launched as one call.

    CuPy's `Stream.end_capture()` returns this object, not the raw hipGraph_t
    handle. Kindi's nanbeige engine calls `graph.launch(stream)` on it
    (kindi/nanbeige.py:797), and the shim used to return an int there - the
    dense kq engine loaded 42 layers and then died with
    `'int' object has no attribute 'launch'` before the first token.
    """

    def __init__(self, graph: int = 0):
        self.graph = int(graph or 0)
        self.exec = 0

    def instantiate(self, flags: int = 0) -> int:
        del flags
        if not self.exec and self.graph:
            rt = get_runtime()
            ex = ctypes.c_void_p()
            rt.check(
                rt.hip.hipGraphInstantiate(ctypes.byref(ex), ctypes.c_void_p(self.graph), None, None, 0),
                "hipGraphInstantiate",
            )
            self.exec = ex.value or 0
        return self.exec

    def launch(self, stream: Optional["Stream"] = None) -> None:
        ex = self.instantiate()
        rt = get_runtime()
        st = stream.ptr if stream is not None else 0
        rt.check(rt.hip.hipGraphLaunch(ctypes.c_void_p(ex), ctypes.c_void_p(st)), "hipGraphLaunch")

    def __del__(self):
        try:
            rt = get_runtime()
        except Exception:
            return
        if getattr(self, "exec", 0):
            ex = self.exec
            self.exec = 0
            try:
                rt.hip.hipGraphExecDestroy(ctypes.c_void_p(ex))
            except Exception:
                pass
        if getattr(self, "graph", 0):
            g = self.graph
            self.graph = 0
            try:
                rt.hip.hipGraphDestroy(ctypes.c_void_p(g))
            except Exception:
                pass


def get_current_stream() -> Stream:
    stack = getattr(_TLS, "stream_stack", None)
    if stack:
        return stack[-1]
    return Stream.null


# --------------------------------------------------------------------------- RawModule / RawKernel
def _norm_dim3(d: Union[int, Tuple[int, ...]]) -> Tuple[int, int, int]:
    if isinstance(d, int):
        return (int(d), 1, 1)
    if len(d) == 1:
        return (int(d[0]), 1, 1)
    if len(d) == 2:
        return (int(d[0]), int(d[1]), 1)
    return (int(d[0]), int(d[1]), int(d[2]))


def _pack_kernel_arg(arg: Any):
    """Convert one Python/NumPy/ndarray/ctypes kernel argument into a ctypes value holder."""
    if isinstance(arg, ndarray):
        return ctypes.c_void_p(arg.data.ptr)
    if isinstance(arg, MemoryPointer):
        return ctypes.c_void_p(arg.ptr)
    if isinstance(arg, PinnedMemory) or (hasattr(arg, "device_ptr") and hasattr(arg, "mem")):
        return ctypes.c_void_p(arg.device_ptr or arg.ptr)
    if isinstance(arg, (ctypes._SimpleCData, ctypes.Structure, ctypes.Array)):
        return arg
    if np is not None and isinstance(arg, np.generic):
        dt = arg.dtype
        if dt == np.int32:
            return ctypes.c_int32(int(arg))
        if dt == np.uint32:
            return ctypes.c_uint32(int(arg))
        if dt == np.int64:
            return ctypes.c_int64(int(arg))
        if dt == np.uint64:
            return ctypes.c_uint64(int(arg))
        if dt == np.float32:
            return ctypes.c_float(float(arg))
        if dt == np.float64:
            return ctypes.c_double(float(arg))
        if dt == np.int16:
            return ctypes.c_int16(int(arg))
        if dt == np.uint16:
            return ctypes.c_uint16(int(arg))
        if dt == np.float16:
            return ctypes.c_uint16(int(arg.view(np.uint16)))
        if dt == np.int8:
            return ctypes.c_int8(int(arg))
        if dt == np.uint8:
            return ctypes.c_uint8(int(arg))
        if dt == np.bool_:
            return ctypes.c_bool(bool(arg))
    if isinstance(arg, bool):
        return ctypes.c_bool(arg)
    if isinstance(arg, int):
        return ctypes.c_longlong(arg)
    if isinstance(arg, float):
        return ctypes.c_double(arg)
    if arg is None:
        return ctypes.c_void_p(0)
    raise TypeError(f"kindi_hip: unsupported kernel argument type: {type(arg).__name__}")


class _HipFunction:
    """Callable `hipFunction_t` matching CuPy's `Function` / `RawKernel` interface."""

    def __init__(self, mod: "RawModule", name: str, ptr: int):
        self._mod = mod  # prevent hipModuleUnload while function is alive
        self.name = name
        self.ptr = int(ptr)
        # `kindi/tp.py` reads `kern.kernel.ptr` (cupy.Function handle) for its launch plans
        self.kernel = self

    def __call__(
        self,
        grid: Union[int, Tuple[int, ...]],
        block: Union[int, Tuple[int, ...]],
        args: Sequence[Any],
        shared_mem: int = 0,
        stream: Optional[Stream] = None,
    ) -> None:
        gx, gy, gz = _norm_dim3(grid)
        bx, by, bz = _norm_dim3(block)
        n = len(args)
        holders = [_pack_kernel_arg(a) for a in args]
        param_arr = (ctypes.c_void_p * n)(*(ctypes.addressof(h) for h in holders)) if n else None
        st = stream.ptr if stream is not None else _current_stream_ptr()
        rt = get_runtime()
        rc = rt.hip.hipModuleLaunchKernel(
            ctypes.c_void_p(self.ptr),
            gx, gy, gz,
            bx, by, bz,
            int(shared_mem),
            ctypes.c_void_p(st),
            param_arr,
            None,
        )
        rt.check(rc, f"hipModuleLaunchKernel({self.name})")

    @property
    def max_dynamic_shared_size_bytes(self) -> int:
        return 0

    @max_dynamic_shared_size_bytes.setter
    def max_dynamic_shared_size_bytes(self, val: int) -> None:
        rt = get_runtime()
        if hasattr(rt.hip, "hipFuncSetAttribute"):
            rt.hip.hipFuncSetAttribute(ctypes.c_void_p(self.ptr), 8, int(val))


class RawModule:
    """Drop-in for `cupy.RawModule` compiling via hipRTC + transpiler + persistent HSACO cache."""

    def __init__(
        self,
        code: Optional[str] = None,
        path: Optional[str] = None,
        options: Tuple[str, ...] = (),
        backend: str = "nvrtc",
        translate_cucomplex: bool = False,
        enable_cooperative_groups: bool = False,
        name_expressions: Optional[Sequence[str]] = None,
        log_stream: Any = None,
        jitify: bool = False,
    ):
        del backend, translate_cucomplex, enable_cooperative_groups, name_expressions, log_stream, jitify
        self.ptr = 0
        self._funcs: Dict[str, _HipFunction] = {}
        self.cache_hit = False
        self.transpile_report = None
        rt = get_runtime()
        self._dev = rt.get_device()

        if path is not None:
            with open(path, "rb") as fh:
                hsaco = fh.read()
        elif code is not None:
            info = rt.query_device(self._dev)
            hsaco, hit, rep = compile_cached(
                rt,
                code,
                arch=info.gcn_arch,
                name="kindi_raw.hip",
                options=tuple(options),
            )
            self.cache_hit = hit
            self.transpile_report = rep
        else:
            raise ValueError("RawModule requires either `code` or `path`")

        mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(hsaco, len(hsaco))
        rt.check(rt.hip.hipModuleLoadData(ctypes.byref(mod), ctypes.byref(buf)), "hipModuleLoadData")
        self.ptr = mod.value or 0

    def get_function(self, name: str) -> _HipFunction:
        if name in self._funcs:
            return self._funcs[name]
        rt = get_runtime()
        fn = ctypes.c_void_p()
        rt.check(
            rt.hip.hipModuleGetFunction(ctypes.byref(fn), ctypes.c_void_p(self.ptr), name.encode("utf-8")),
            f"hipModuleGetFunction({name})",
        )
        wrapped = _HipFunction(self, name, fn.value or 0)
        self._funcs[name] = wrapped
        return wrapped

    def get_global(self, name: str) -> MemoryPointer:
        rt = get_runtime()
        ptr = ctypes.c_void_p()
        sz = ctypes.c_size_t(0)
        rt.check(
            rt.hip.hipModuleGetGlobal(
                ctypes.byref(ptr), ctypes.byref(sz), ctypes.c_void_p(self.ptr), name.encode("utf-8")
            ),
            f"hipModuleGetGlobal({name})",
        )
        return MemoryPointer(UnownedMemory(ptr.value or 0, int(sz.value), owner=self, device_id=self._dev), 0)

    def compile(self, log_stream: Any = None) -> None:
        del log_stream

    def __del__(self):
        if getattr(self, "ptr", 0):
            p = self.ptr
            self.ptr = 0
            try:
                get_runtime().hip.hipModuleUnload(ctypes.c_void_p(p))
            except Exception:
                pass


class FunctionHandle:
    """The subset of `cupy.cuda.Function` that Kindi's launch plans read: `.ptr` (the CUfunction)."""
    __slots__ = ("ptr", "name")

    def __init__(self, ptr: int, name: str = ""):
        self.ptr = int(ptr)
        self.name = name


class RawKernel:
    """Drop-in for `cupy.RawKernel`."""

    def __init__(self, code: str, name: str, options: Tuple[str, ...] = (), **kwargs):
        self._mod = RawModule(code=code, options=options, **kwargs)
        self._fn = self._mod.get_function(name)
        self.name = name
        self.ptr = self._fn.ptr
        # `kindi/tp.py` builds launch plans from `kern.kernel.ptr` (cupy's Function handle)
        self.kernel = FunctionHandle(self._fn.ptr, name)

    def __call__(self, grid, block, args, shared_mem: int = 0, stream: Optional[Stream] = None) -> None:
        self._fn(grid, block, args, shared_mem=shared_mem, stream=stream)


_EW_TYPE_MAP = {
    "float32": ("float", "float32"),
    "float64": ("double", "float64"),
    "float16": ("__half", "float16"),
    "int32": ("int", "int32"),
    "uint32": ("unsigned int", "uint32"),
    "int64": ("long long", "int64"),
    "uint64": ("unsigned long long", "uint64"),
    "int16": ("short", "int16"),
    "uint16": ("unsigned short", "uint16"),
    "int8": ("signed char", "int8"),
    "uint8": ("unsigned char", "uint8"),
    "bool": ("bool", "bool"),
}


class ElementwiseKernel:
    """Lean drop-in for `cupy.ElementwiseKernel` (covers `kindi/mtp.py` `silumul` and 1D ops)."""

    def __init__(self, in_params: str, out_params: str, operation: str, name: str = "kindi_ew", **kwargs):
        del kwargs
        self.name = name
        self._ins = self._parse_params(in_params)
        self._outs = self._parse_params(out_params)
        self._op = operation.strip()
        if self._op and not self._op.endswith(";"):
            self._op += ";"
        c_args = [f"const {ct}* __restrict__ _in_{nm}" for ct, _, nm in self._ins]
        c_args += [f"{ct}* __restrict__ _out_{nm}" for ct, _, nm in self._outs]
        c_args.append("long long _n")
        loads = "\n  ".join(f"{ct} {nm} = _in_{nm}[_i];" for ct, _, nm in self._ins)
        decls = "\n  ".join(f"{ct} {nm};" for ct, _, nm in self._outs)
        stores = "\n  ".join(f"_out_{nm}[_i] = {nm};" for _, _, nm in self._outs)
        src = (
            f'extern "C" __global__ void {name}({", ".join(c_args)}) {{\n'
            f"  long long _i = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
            f"  if (_i >= _n) return;\n"
            f"  {loads}\n"
            f"  {decls}\n"
            f"  {self._op}\n"
            f"  {stores}\n"
            f"}}\n"
        )
        self._kernel = RawKernel(src, name)

    @staticmethod
    def _parse_params(spec: str) -> List[Tuple[str, str, str]]:
        out = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            toks = part.split()
            if len(toks) < 2:
                raise ValueError(f"ElementwiseKernel unsupported param: {part!r}")
            tname, vname = toks[-2], toks[-1]
            if tname not in _EW_TYPE_MAP:
                raise ValueError(f"ElementwiseKernel unsupported dtype: {tname!r}")
            ct, npdt = _EW_TYPE_MAP[tname]
            out.append((ct, npdt, vname))
        return out

    def __call__(self, *args, **kwargs):
        n = _require_numpy()
        stream = kwargs.get("stream")
        nin, nout = len(self._ins), len(self._outs)
        in_arrs = [ascontiguousarray(a, dtype=self._ins[i][1]) for i, a in enumerate(args[:nin])]
        shape = in_arrs[0].shape
        total = in_arrs[0].size
        if len(args) >= nin + nout:
            out_arrs = list(args[nin : nin + nout])
        else:
            out_arrs = [empty(shape, dtype=self._outs[j][1]) for j in range(nout)]
        if total > 0:
            grid = ((total + 255) // 256,)
            self._kernel(grid, (256,), tuple(in_arrs) + tuple(out_arrs) + (n.int64(total),), stream=stream)
        return out_arrs[0] if nout == 1 else tuple(out_arrs)


# --------------------------------------------------------------------------- Built-in utility kernels
_UTIL_MOD_CACHE: Dict[int, RawModule] = {}

_UTIL_HIP_SRC = r"""
extern "C" __global__ void _khip_scatter_add_f32(
    float* __restrict__ out, const long long* __restrict__ idx, const float* __restrict__ val,
    long long n_idx, long long stride) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = n_idx * stride;
  if (i >= total) return;
  long long r = i / stride, c = i - r * stride;
  long long dst = idx[r];
  atomicAdd(out + dst * stride + c, val[i]);
}

extern "C" __global__ void _khip_scatter_add_i32(
    int* __restrict__ out, const long long* __restrict__ idx, const int* __restrict__ val,
    long long n_idx, long long stride) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = n_idx * stride;
  if (i >= total) return;
  long long r = i / stride, c = i - r * stride;
  long long dst = idx[r];
  atomicAdd(out + dst * stride + c, val[i]);
}

/* Register-tiled 64x64 LDS column-major GEMM fallbacks (4x4 outputs/thread, 16x16 = 256 threads).
 * Used when rocBLAS/hipBLAS DLL is absent OR lacks Tensile ISA kernels for this GPU
 * (e.g., stock Windows ROCm on gfx1031 or HIP SDK 5.7.1 on gfx803 — prevents rocBLAS std::abort!).
 * Pads LDS rows by +1 to eliminate 32-way bank conflicts; uses v_dot2_f32_f16 (fdot2) on RDNA2+.
 */
extern "C" __global__ void __launch_bounds__(256) _khip_sgemm_col(
    int transa, int transb, int M, int N, int K,
    float alpha, const float* __restrict__ A, int lda,
    const float* __restrict__ B, int ldb,
    float beta, float* __restrict__ C, int ldc) {
  __shared__ float As[16][65];
  __shared__ float Bs[16][65];
  int tx = threadIdx.x, ty = threadIdx.y;
  int m0 = blockIdx.x * 64, n0 = blockIdx.y * 64;
  float acc[4][4];
  #pragma unroll
  for (int r = 0; r < 4; ++r)
    #pragma unroll
    for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += 16) {
    int gk_a = k0 + ty;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      int mr = r * 16 + tx, gm = m0 + mr;
      As[ty][mr] = (gm < M && gk_a < K)
          ? (transa ? A[(long long)gm * lda + gk_a] : A[(long long)gk_a * lda + gm]) : 0.0f;
    }
    int gk_b = k0 + tx;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      int nc = c * 16 + ty, gn = n0 + nc;
      Bs[tx][nc] = (gk_b < K && gn < N)
          ? (transb ? B[(long long)gk_b * ldb + gn] : B[(long long)gn * ldb + gk_b]) : 0.0f;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      float av[4], bv[4];
      #pragma unroll
      for (int r = 0; r < 4; ++r) av[r] = As[k][r * 16 + tx];
      #pragma unroll
      for (int c = 0; c < 4; ++c) bv[c] = Bs[k][c * 16 + ty];
      #pragma unroll
      for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = fmaf(av[r], bv[c], acc[r][c]);
    }
    __syncthreads();
  }
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    int col = n0 + c * 16 + ty;
    if (col >= N) continue;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      int row = m0 + r * 16 + tx;
      if (row >= M) continue;
      long long ci = (long long)col * ldc + row;
      C[ci] = (beta == 0.0f) ? (alpha * acc[r][c]) : (alpha * acc[r][c] + beta * C[ci]);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) _khip_hgemm_col(
    int transa, int transb, int M, int N, int K,
    float alpha, const unsigned short* __restrict__ A, int lda,
    const unsigned short* __restrict__ B, int ldb,
    float beta, void* __restrict__ C_raw, int ldc, int c_is_f16) {
  __shared__ unsigned short As[16][65];
  __shared__ unsigned short Bs[16][65];
  int tx = threadIdx.x, ty = threadIdx.y;
  int m0 = blockIdx.x * 64, n0 = blockIdx.y * 64;
  float acc[4][4];
  #pragma unroll
  for (int r = 0; r < 4; ++r)
    #pragma unroll
    for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += 16) {
    int gk_a = k0 + ty;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      int mr = r * 16 + tx, gm = m0 + mr;
      As[ty][mr] = (gm < M && gk_a < K)
          ? (transa ? A[(long long)gm * lda + gk_a] : A[(long long)gk_a * lda + gm]) : (unsigned short)0;
    }
    int gk_b = k0 + tx;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      int nc = c * 16 + ty, gn = n0 + nc;
      Bs[tx][nc] = (gk_b < K && gn < N)
          ? (transb ? B[(long long)gk_b * ldb + gn] : B[(long long)gn * ldb + gk_b]) : (unsigned short)0;
    }
    __syncthreads();
#if (KINDI_ARCH_RDNA2 || KINDI_ARCH_RDNA3_PLUS || KINDI_ARCH_CDNA_OR_VEGA20) && defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_fdot2)
#define _KHIP_USE_FDOT2 1
#endif
#endif
#ifdef _KHIP_USE_FDOT2
#if defined(__clang_major__) && __clang_major__ >= 22
    /* LLVM PR #174527 / #176033 (Clang 22/23): __builtin_amdgcn_fdot2 takes _ExtVector<2, _Float16> */
    typedef _Float16 _khip_f16_t;
#else
    typedef __fp16 _khip_f16_t;
#endif
    typedef _khip_f16_t _khip_f16x2 __attribute__((ext_vector_type(2)));
    #pragma unroll
    for (int k = 0; k < 16; k += 2) {
      _khip_f16x2 av[4], bv[4];
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        union { unsigned short u[2]; _khip_f16x2 v; } ua;
        ua.u[0] = As[k][r * 16 + tx];
        ua.u[1] = As[k + 1][r * 16 + tx];
        av[r] = ua.v;
      }
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        union { unsigned short u[2]; _khip_f16x2 v; } ub;
        ub.u[0] = Bs[k][c * 16 + ty];
        ub.u[1] = Bs[k + 1][c * 16 + ty];
        bv[c] = ub.v;
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c)
          acc[r][c] = __builtin_amdgcn_fdot2(av[r], bv[c], acc[r][c], false);
    }
#undef _KHIP_USE_FDOT2
#else
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      float av[4], bv[4];
      #pragma unroll
      for (int r = 0; r < 4; ++r) av[r] = __kindi_h2f_u16(As[k][r * 16 + tx]);
      #pragma unroll
      for (int c = 0; c < 4; ++c) bv[c] = __kindi_h2f_u16(Bs[k][c * 16 + ty]);
      #pragma unroll
      for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = fmaf(av[r], bv[c], acc[r][c]);
    }
#endif
    __syncthreads();
  }
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    int col = n0 + c * 16 + ty;
    if (col >= N) continue;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      int row = m0 + r * 16 + tx;
      if (row >= M) continue;
      long long ci = (long long)col * ldc + row;
      if (c_is_f16) {
        unsigned short* C16 = (unsigned short*)C_raw;
        float v = (beta == 0.0f) ? (alpha * acc[r][c]) : (alpha * acc[r][c] + beta * __kindi_h2f_u16(C16[ci]));
        C16[ci] = __kindi_f2h_u16(v);
      } else {
        float* C32 = (float*)C_raw;
        C32[ci] = (beta == 0.0f) ? (alpha * acc[r][c]) : (alpha * acc[r][c] + beta * C32[ci]);
      }
    }
  }
}
"""


def _util_fn(name: str) -> _HipFunction:
    dev = get_runtime().get_device()
    mod = _UTIL_MOD_CACHE.get(dev)
    if mod is None:
        mod = RawModule(code=_UTIL_HIP_SRC)
        _UTIL_MOD_CACHE[dev] = mod
    return mod.get_function(name)


# --------------------------------------------------------------------------- ndarray
def _c_strides(shape: Tuple[int, ...], itemsize: int) -> Tuple[int, ...]:
    if not shape:
        return ()
    strides = [0] * len(shape)
    st = itemsize
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = st
        st *= max(1, shape[i])
    return tuple(strides)


def _is_c_contiguous(shape: Tuple[int, ...], strides: Tuple[int, ...], itemsize: int) -> bool:
    if not shape:
        return True
    for s in shape:
        if s == 0:
            return True
    expected = itemsize
    for s, st in zip(reversed(shape), reversed(strides)):
        if s > 1 and st != expected:
            return False
        expected *= s
    return True


class _Flags:
    def __init__(self, c_contig: bool):
        self.c_contiguous = c_contig
        self.f_contiguous = False
        self.owndata = False


class ndarray:
    """GPU array drop-in for `cupy.ndarray` backed by `MemoryPointer`."""

    __array_priority__ = 100.0

    def __init__(
        self,
        shape: Union[int, Sequence[int]],
        dtype: Any = "float32",
        memptr: Optional[MemoryPointer] = None,
        strides: Optional[Sequence[int]] = None,
        order: str = "C",
    ):
        del order
        n = _require_numpy()
        if isinstance(shape, int):
            self.shape = (int(shape),)
        else:
            self.shape = tuple(int(s) for s in shape)
        self.dtype = n.dtype(dtype)
        self.itemsize = int(self.dtype.itemsize)
        self.ndim = len(self.shape)
        sz = 1
        for s in self.shape:
            sz *= s
        self.size = int(sz)
        self.nbytes = self.size * self.itemsize
        if strides is None:
            self.strides = _c_strides(self.shape, self.itemsize)
        else:
            self.strides = tuple(int(st) for st in strides)
        self.data = memptr if memptr is not None else _alloc_device(self.nbytes)

    @property
    def flags(self) -> _Flags:
        return _Flags(_is_c_contiguous(self.shape, self.strides, self.itemsize))

    @property
    def device(self) -> Device:
        return self.data.device

    @property
    def __cuda_array_interface__(self) -> Dict[str, Any]:
        return {
            "shape": self.shape,
            "typestr": self.dtype.str,
            "data": (self.data.ptr, False),
            "strides": None if self.flags.c_contiguous else self.strides,
            "version": 3,
        }

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of unsized object")
        return self.shape[0]

    def get(self, stream: Optional[Stream] = None, order: str = "C", out: Any = None, blocking: bool = True):
        del order
        n = _require_numpy()
        if self.flags.c_contiguous:
            host = out if out is not None else n.empty(self.shape, dtype=self.dtype)
            if self.nbytes > 0:
                if stream is not None and not blocking:
                    self.data.copy_to_host_async(host, self.nbytes, stream=stream)
                elif stream is not None:
                    self.data.copy_to_host_async(host, self.nbytes, stream=stream)
                    stream.synchronize()
                else:
                    self.data.copy_to_host(host, self.nbytes)
            return host
        # Non-contiguous view: determine minimal span from base pointer
        span_end = self.itemsize
        for s, st in zip(self.shape, self.strides):
            if s > 1:
                span_end += (s - 1) * abs(st)
        min_off = sum((s - 1) * st for s, st in zip(self.shape, self.strides) if s > 1 and st < 0)
        raw = n.empty(span_end, dtype=n.uint8)
        (self.data + min_off).copy_to_host(raw, span_end)
        arr = n.ndarray(self.shape, dtype=self.dtype, buffer=raw, offset=-min_off, strides=self.strides)
        res = n.ascontiguousarray(arr)
        if out is not None:
            out[...] = res
            return out
        return res

    def set(self, arr: Any, stream: Optional[Stream] = None) -> None:
        n = _require_numpy()
        host = n.ascontiguousarray(arr, dtype=self.dtype)
        if host.shape != self.shape:
            host = host.reshape(self.shape)
        if not self.flags.c_contiguous:
            raise ValueError("kindi_hip: ndarray.set() requires C-contiguous destination")
        if self.nbytes > 0:
            if stream is not None:
                self.data.copy_from_host_async(host, self.nbytes, stream=stream)
            else:
                self.data.copy_from_host(host, self.nbytes)

    def copy(self, order: str = "C") -> "ndarray":
        del order
        if self.flags.c_contiguous:
            out = ndarray(self.shape, dtype=self.dtype)
            if self.nbytes > 0:
                out.data.copy_from_device_async(self.data, self.nbytes)
            return out
        return asarray(self.get())

    def fill(self, value: Any) -> None:
        n = _require_numpy()
        if value == 0 and self.flags.c_contiguous:
            self.data.memset_async(0, self.nbytes)
            return
        host = n.full(self.shape, value, dtype=self.dtype)
        self.set(host)

    def reshape(self, *shape, order: str = "C") -> "ndarray":
        del order
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            new_shape = list(shape[0])
        else:
            new_shape = list(shape)
        neg = [i for i, d in enumerate(new_shape) if d == -1]
        if len(neg) > 1:
            raise ValueError("can only specify one unknown dimension")
        if neg:
            known = 1
            for i, d in enumerate(new_shape):
                if i != neg[0]:
                    known *= int(d)
            new_shape[neg[0]] = self.size // known if known else 0
        tshape = tuple(int(d) for d in new_shape)
        prod = 1
        for d in tshape:
            prod *= d
        if prod != self.size:
            raise ValueError(f"cannot reshape array of size {self.size} into shape {tshape}")
        if self.flags.c_contiguous:
            return ndarray(tshape, dtype=self.dtype, memptr=self.data)
        return self.copy().reshape(tshape)

    def ravel(self, order: str = "C") -> "ndarray":
        return self.reshape(-1, order=order)

    def view(self, dtype: Any = None) -> "ndarray":
        n = _require_numpy()
        if dtype is None:
            return ndarray(self.shape, dtype=self.dtype, memptr=self.data, strides=self.strides)
        dt = n.dtype(dtype)
        if not self.flags.c_contiguous:
            return self.copy().view(dt)
        if self.ndim == 0:
            if dt.itemsize != self.itemsize:
                raise ValueError("Cannot change itemsize of 0-d view")
            return ndarray((), dtype=dt, memptr=self.data)
        last_bytes = self.shape[-1] * self.itemsize
        if last_bytes % dt.itemsize != 0:
            raise ValueError("Last axis byte size must be divisible by new dtype itemsize")
        new_shape = self.shape[:-1] + (last_bytes // dt.itemsize,)
        return ndarray(new_shape, dtype=dt, memptr=self.data)

    def astype(self, dtype: Any, order: str = "K", casting: str = "unsafe", copy: bool = True) -> "ndarray":
        del order, casting
        n = _require_numpy()
        dt = n.dtype(dtype)
        if dt == self.dtype and not copy:
            return self
        if dt == self.dtype:
            return self.copy()
        return asarray(self.get().astype(dt))

    @property
    def T(self) -> "ndarray":
        if self.ndim <= 1:
            return self
        return ndarray(
            tuple(reversed(self.shape)),
            dtype=self.dtype,
            memptr=self.data,
            strides=tuple(reversed(self.strides)),
        )

    def transpose(self, *axes) -> "ndarray":
        if not axes:
            return self.T
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        return ndarray(
            tuple(self.shape[a] for a in axes),
            dtype=self.dtype,
            memptr=self.data,
            strides=tuple(self.strides[a] for a in axes),
        )

    def item(self, *args):
        return self.get().item(*args)

    def tolist(self):
        return self.get().tolist()

    def __float__(self) -> float:
        return float(self.item())

    def __int__(self) -> int:
        return int(self.item())

    def __bool__(self) -> bool:
        return bool(self.item())

    def _try_basic_view(self, key: Any) -> Optional["ndarray"]:
        if not isinstance(key, tuple):
            key = (key,)
        # Expand Ellipsis
        if Ellipsis in key:
            idx = key.index(Ellipsis)
            n_none = sum(1 for k in key if k is None)
            n_real = len(key) - 1 - n_none
            fill = (slice(None),) * (self.ndim - n_real)
            key = key[:idx] + fill + key[idx + 1 :]

        new_shape: List[int] = []
        new_strides: List[int] = []
        byte_off = 0
        axis = 0
        for k in key:
            if k is None:
                new_shape.append(1)
                new_strides.append(0)
                continue
            if axis >= self.ndim:
                return None
            dim = self.shape[axis]
            st = self.strides[axis]
            if isinstance(k, (int,)) or (np is not None and isinstance(k, np.integer)):
                ik = int(k)
                if ik < 0:
                    ik += dim
                if ik < 0 or ik >= dim:
                    raise IndexError(f"index {k} is out of bounds for axis {axis} with size {dim}")
                byte_off += ik * st
                axis += 1
            elif isinstance(k, slice):
                start, stop, step = k.indices(dim)
                length = max(0, (stop - start + (step - 1 if step > 0 else step + 1)) // step)
                byte_off += start * st
                new_shape.append(length)
                new_strides.append(st * step)
                axis += 1
            else:
                return None
        while axis < self.ndim:
            new_shape.append(self.shape[axis])
            new_strides.append(self.strides[axis])
            axis += 1
        return ndarray(tuple(new_shape), dtype=self.dtype, memptr=self.data + byte_off, strides=tuple(new_strides))

    def __getitem__(self, key: Any) -> "ndarray":
        v = self._try_basic_view(key)
        if v is not None:
            return v
        # Fancy / boolean indexing fallback via NumPy
        h_key = _to_host(key)
        return asarray(self.get()[h_key])

    def __setitem__(self, key: Any, value: Any) -> None:
        v = self._try_basic_view(key)
        if v is not None and v.flags.c_contiguous:
            if isinstance(value, ndarray) and value.dtype == v.dtype and value.flags.c_contiguous and value.shape == v.shape:
                if v.nbytes > 0:
                    v.data.copy_from_device_async(value.data, v.nbytes)
                return
            if isinstance(value, (int, float)) and value == 0:
                v.data.memset_async(0, v.nbytes)
                return
            if np is not None and isinstance(value, np.ndarray) and value.dtype == v.dtype and value.shape == v.shape:
                v.set(value)
                return
            h_val = _to_host(value)
            n = _require_numpy()
            b = n.broadcast_to(n.asarray(h_val, dtype=v.dtype), v.shape)
            v.set(b)
            return
        host = self.get()
        host[_to_host(key)] = _to_host(value)
        self.set(host)

    # Numeric / comparison / reduction helpers (cold-path NumPy bridge; Kindi hot paths run RawKernels)
    def _binop(self, other: Any, fn) -> "ndarray":
        return asarray(fn(self.get(), _to_host(other)))

    def _rbinop(self, other: Any, fn) -> "ndarray":
        return asarray(fn(_to_host(other), self.get()))

    def _ibinop(self, other: Any, fn) -> "ndarray":
        res = fn(self.get(), _to_host(other)).astype(self.dtype, copy=False)
        self.set(res)
        return self

    def __add__(self, o): return self._binop(o, lambda a, b: a + b)
    def __radd__(self, o): return self._rbinop(o, lambda a, b: a + b)
    def __iadd__(self, o): return self._ibinop(o, lambda a, b: a + b)
    def __sub__(self, o): return self._binop(o, lambda a, b: a - b)
    def __rsub__(self, o): return self._rbinop(o, lambda a, b: a - b)
    def __isub__(self, o): return self._ibinop(o, lambda a, b: a - b)
    def __mul__(self, o): return self._binop(o, lambda a, b: a * b)
    def __rmul__(self, o): return self._rbinop(o, lambda a, b: a * b)
    def __imul__(self, o): return self._ibinop(o, lambda a, b: a * b)
    def __truediv__(self, o): return self._binop(o, lambda a, b: a / b)
    def __rtruediv__(self, o): return self._rbinop(o, lambda a, b: a / b)
    def __itruediv__(self, o): return self._ibinop(o, lambda a, b: a / b)
    def __floordiv__(self, o): return self._binop(o, lambda a, b: a // b)
    def __mod__(self, o): return self._binop(o, lambda a, b: a % b)
    def __pow__(self, o): return self._binop(o, lambda a, b: a ** b)
    def __matmul__(self, o): return matmul(self, o)
    def __neg__(self): return asarray(-self.get())
    def __pos__(self): return self.copy()
    def __abs__(self): return asarray(abs(self.get()))
    def __invert__(self): return asarray(~self.get())
    def __and__(self, o): return self._binop(o, lambda a, b: a & b)
    def __or__(self, o): return self._binop(o, lambda a, b: a | b)
    def __xor__(self, o): return self._binop(o, lambda a, b: a ^ b)
    def __eq__(self, o): return self._binop(o, lambda a, b: a == b)  # type: ignore[override]
    def __ne__(self, o): return self._binop(o, lambda a, b: a != b)  # type: ignore[override]
    def __lt__(self, o): return self._binop(o, lambda a, b: a < b)
    def __le__(self, o): return self._binop(o, lambda a, b: a <= b)
    def __gt__(self, o): return self._binop(o, lambda a, b: a > b)
    def __ge__(self, o): return self._binop(o, lambda a, b: a >= b)

    def sum(self, axis=None, dtype=None, keepdims=False): return asarray(self.get().sum(axis=axis, dtype=dtype, keepdims=keepdims))
    def mean(self, axis=None, dtype=None, keepdims=False): return asarray(self.get().mean(axis=axis, dtype=dtype, keepdims=keepdims))
    def max(self, axis=None, keepdims=False): return asarray(self.get().max(axis=axis, keepdims=keepdims))
    def min(self, axis=None, keepdims=False): return asarray(self.get().min(axis=axis, keepdims=keepdims))
    def argmax(self, axis=None, keepdims=False):
        r = self.get().argmax(axis=axis)
        if keepdims and axis is not None:
            r = _require_numpy().expand_dims(r, axis=axis)
        return asarray(r)
    def argmin(self, axis=None): return asarray(self.get().argmin(axis=axis))
    def any(self, axis=None, keepdims=False): return asarray(self.get().any(axis=axis, keepdims=keepdims))
    def all(self, axis=None, keepdims=False): return asarray(self.get().all(axis=axis, keepdims=keepdims))
    def clip(self, a_min=None, a_max=None, out=None):
        r = self.get().clip(a_min, a_max)
        if out is not None:
            out.set(r)
            return out
        return asarray(r)
    def squeeze(self, axis=None):
        h_sh = _require_numpy().empty(self.shape, dtype=_require_numpy().uint8).squeeze(axis=axis).shape
        return self.reshape(h_sh)
    def dot(self, b): return matmul(self, b)

    def __repr__(self) -> str:
        return f"hip.ndarray(shape={self.shape}, dtype={self.dtype}, ptr=0x{self.data.ptr:x})"


def _to_host(x: Any) -> Any:
    if isinstance(x, ndarray):
        return x.get()
    if isinstance(x, tuple):
        return tuple(_to_host(e) for e in x)
    if isinstance(x, list):
        return [_to_host(e) for e in x]
    return x


# --------------------------------------------------------------------------- Top-level cp.* functions
def empty(shape, dtype="float32", order="C") -> ndarray:
    return ndarray(shape, dtype=dtype, order=order)


def empty_like(a, dtype=None, order="C", shape=None) -> ndarray:
    dt = a.dtype if dtype is None else dtype
    sh = a.shape if shape is None else shape
    return ndarray(sh, dtype=dt, order=order)


def zeros(shape, dtype="float32", order="C") -> ndarray:
    arr = ndarray(shape, dtype=dtype, order=order)
    if arr.nbytes > 0:
        arr.data.memset_async(0, arr.nbytes)
    return arr


def zeros_like(a, dtype=None, order="C", shape=None) -> ndarray:
    dt = a.dtype if dtype is None else dtype
    sh = a.shape if shape is None else shape
    return zeros(sh, dtype=dt, order=order)


def ones(shape, dtype="float32", order="C") -> ndarray:
    return full(shape, 1, dtype=dtype, order=order)


def full(shape, fill_value, dtype=None, order="C") -> ndarray:
    del order
    n = _require_numpy()
    host = n.full(shape, fill_value, dtype=dtype)
    out = ndarray(host.shape, dtype=host.dtype)
    out.set(host)
    return out


def asarray(a, dtype=None, order=None) -> ndarray:
    del order
    n = _require_numpy()
    if isinstance(a, ndarray):
        if dtype is None or n.dtype(dtype) == a.dtype:
            return a
        return a.astype(dtype)
    host = n.ascontiguousarray(a, dtype=dtype)
    out = ndarray(host.shape, dtype=host.dtype)
    if out.nbytes > 0:
        out.data.copy_from_host(host, out.nbytes)
    return out


def ascontiguousarray(a, dtype=None) -> ndarray:
    arr = asarray(a, dtype=dtype)
    return arr if arr.flags.c_contiguous else arr.copy()


def asnumpy(a, stream: Optional[Stream] = None, order: str = "C", out: Any = None, blocking: bool = True):
    if isinstance(a, ndarray):
        return a.get(stream=stream, order=order, out=out, blocking=blocking)
    return _require_numpy().asarray(a)


def copyto(dst: ndarray, src: Any, casting: str = "same_kind", where: Any = True) -> None:
    del casting
    if where is True and isinstance(src, ndarray) and dst.dtype == src.dtype and dst.shape == src.shape:
        if dst.flags.c_contiguous and src.flags.c_contiguous:
            if dst.nbytes > 0:
                dst.data.copy_from_device_async(src.data, dst.nbytes)
            return
    n = _require_numpy()
    if where is True:
        h = n.broadcast_to(n.asarray(_to_host(src), dtype=dst.dtype), dst.shape)
        dst.set(h)
    else:
        hd = dst.get()
        n.copyto(hd, _to_host(src), where=_to_host(where))
        dst.set(hd)


def arange(*args, **kwargs) -> ndarray:
    return asarray(_require_numpy().arange(*args, **kwargs))


def concatenate(tup, axis=0, out=None, dtype=None) -> ndarray:
    n = _require_numpy()
    res = n.concatenate([_to_host(a) for a in tup], axis=axis)
    if dtype is not None:
        res = res.astype(dtype)
    if out is not None:
        out.set(res)
        return out
    return asarray(res)


def matmul(a, b, out=None) -> ndarray:
    n = _require_numpy()
    if (
        isinstance(a, ndarray)
        and isinstance(b, ndarray)
        and a.ndim == 2
        and b.ndim == 2
        and a.dtype == n.float32
        and b.dtype == n.float32
        and a.size * b.shape[1] >= 65536
    ):
        # Row-major C[M,N] = A[M,K] @ B[K,N]  <=>  Col-major C^T[N,M] = B^T[N,K] @ A^T[K,M]
        ac = ascontiguousarray(a)
        bc = ascontiguousarray(b)
        M, K = ac.shape
        K2, N = bc.shape
        if K != K2:
            raise ValueError(f"matmul shape mismatch: {ac.shape} @ {bc.shape}")
        c = out if out is not None else empty((M, N), dtype=n.float32)
        one = n.array([1.0], dtype=n.float32)
        zero = n.array([0.0], dtype=n.float32)
        h = _get_cublas_handle()
        _cublas_set_stream(h, _current_stream_ptr())
        _cublas_sgemm(
            h, 0, 0, N, M, K,
            one.ctypes.data, bc.data.ptr, N,
            ac.data.ptr, K, zero.ctypes.data, c.data.ptr, N,
        )
        return c
    res = n.matmul(_to_host(a), _to_host(b))
    if out is not None:
        out.set(res)
        return out
    return asarray(res)


def _wrap_np(name: str):
    def _fn(*args, **kwargs):
        n = _require_numpy()
        out = kwargs.pop("out", None)
        hargs = [_to_host(a) for a in args]
        hkw = {k: _to_host(v) for k, v in kwargs.items()}
        res = getattr(n, name)(*hargs, **hkw)
        if isinstance(res, tuple):
            return tuple(asarray(r) for r in res)
        if out is not None:
            out.set(res)
            return out
        return asarray(res)

    _fn.__name__ = name
    return _fn


# --------------------------------------------------------------------------- cupyx helpers
def scatter_add(a: ndarray, slices: Any, value: Any) -> None:
    """GPU atomicAdd scatter_add for 1D index tensors (`cluster.py:73`, `gemma4.py:942`)."""
    n = _require_numpy()
    if (
        isinstance(a, ndarray)
        and a.flags.c_contiguous
        and a.dtype in (n.float32, n.int32)
        and not isinstance(slices, tuple)
    ):
        idx = ascontiguousarray(slices, dtype=n.int64).ravel()
        val = ascontiguousarray(value, dtype=a.dtype)
        stride = int(a.size // max(1, a.shape[0]))
        n_idx = idx.size
        if val.size == n_idx * stride and n_idx > 0:
            fn_name = "_khip_scatter_add_f32" if a.dtype == n.float32 else "_khip_scatter_add_i32"
            total = n_idx * stride
            _util_fn(fn_name)(((total + 255) // 256,), (256,), (a, idx, val, n.int64(n_idx), n.int64(stride)))
            return
    host = a.get()
    n.add.at(host, _to_host(slices), _to_host(value))
    a.set(host)


def empty_pinned(shape, dtype="float32", order="C"):
    """Drop-in for `cupyx.empty_pinned` (`gemma4_cache.py:71`)."""
    del order
    n = _require_numpy()
    dt = n.dtype(dtype)
    if isinstance(shape, int):
        shape = (shape,)
    sz = 1
    for s in shape:
        sz *= int(s)
    nbytes = max(1, sz * dt.itemsize)
    pm = PinnedMemory(nbytes)
    raw = n.ctypeslib.as_array((ctypes.c_ubyte * (sz * dt.itemsize)).from_address(pm.ptr))
    arr = raw.view(dt).reshape(shape)
    # Tie PinnedMemory lifetime to numpy array by storing ref inside a small cache attached via base wrapper
    _PINNED_REFS[id(arr)] = pm
    import weakref
    weakref.finalize(arr, _PINNED_REFS.pop, id(arr), None)
    return arr


_PINNED_REFS: Dict[int, PinnedMemory] = {}


# --------------------------------------------------------------------------- rocBLAS / hipBLAS / cuBLAS shim
# On AMD ROCm, hipBLAS is a thin wrapper over rocBLAS. Calling rocBLAS directly avoids
# hipblas.dll vs libhipblas.dll naming variance AND hipBLAS v1/v2 enum churn.
# CRITICAL: rocBLAS calls `std::abort()` (killing Python) if `rocblas/library/` lacks
# TensileLibrary*<arch>* blobs (e.g., stock ROCm on gfx1031 or HIP 5.7 on gfx803).
# `select_blas_backend()` pre-checks Tensile presence and engages the 64x64 register-tiled
# HIP GEMM fallback (with v_dot2_f32_f16 on RDNA2+) before rocBLAS can abort!
_CUBLAS_HANDLES: Dict[int, int] = {}
_CUBLAS_STREAMS: Dict[int, int] = {}
_HANDLE_BACKEND: Dict[int, str] = {}  # handle -> "rocblas" | "hipblas" | "fallback"
_FALLBACK_HANDLE_BASE = 0x4B494E4400000000
_FALLBACK_NEXT = 1
_TENSILE_WARNED = False


def select_blas_backend(dev: Optional[int] = None) -> Tuple[str, str]:
    """Return `(backend, reason)` where backend is `'rocblas'`, `'hipblas'`, or `'fallback'`."""
    if os.environ.get("KINDI_HIP_FALLBACK_GEMM", "0") == "1":
        return ("fallback", "KINDI_HIP_FALLBACK_GEMM=1")
    mode = os.environ.get("KINDI_HIP_BLAS", "auto").strip().lower()
    if mode == "fallback":
        return ("fallback", "KINDI_HIP_BLAS=fallback")

    rt = get_runtime()
    if rt.rocblas is None and rt.hipblas is None:
        return ("fallback", "no rocBLAS/hipBLAS library found")

    if mode in ("auto", "rocblas", "hipblas") and os.environ.get("KINDI_HIP_SKIP_TENSILE_CHECK", "0") != "1":
        d = rt.get_device() if dev is None else int(dev)
        ts = rt.check_tensile(d)
        if not ts.safe_to_call:
            return ("fallback", f"abort prevented — {ts.reason}")

    if mode == "rocblas":
        if rt.rocblas is not None:
            return ("rocblas", "KINDI_HIP_BLAS=rocblas")
        return ("fallback", "KINDI_HIP_BLAS=rocblas requested but rocblas library unavailable")
    if mode == "hipblas":
        if rt.hipblas is not None:
            return ("hipblas", "KINDI_HIP_BLAS=hipblas")
        return ("fallback", "KINDI_HIP_BLAS=hipblas requested but hipblas library unavailable")

    # auto: prefer direct rocBLAS over hipBLAS wrapper
    if rt.rocblas is not None:
        return ("rocblas", "direct rocBLAS")
    return ("hipblas", "hipBLAS v2" if rt.hipblas_v2 else "hipBLAS v1")


def _map_op(op: int) -> int:
    if op in (ROCBLAS_OP_N, ROCBLAS_OP_T, ROCBLAS_OP_C):
        return op
    return {0: ROCBLAS_OP_N, 1: ROCBLAS_OP_T, 2: ROCBLAS_OP_C}.get(int(op), ROCBLAS_OP_N)


def _is_trans(op: int) -> int:
    return 1 if op in (1, 2, ROCBLAS_OP_T, ROCBLAS_OP_C) else 0


def _map_dtype_v1(dt: int) -> int:
    if dt >= 150:
        return dt
    return {0: ROCBLAS_DATATYPE_F32_R, 1: ROCBLAS_DATATYPE_F64_R, 2: ROCBLAS_DATATYPE_F16_R}.get(
        int(dt), ROCBLAS_DATATYPE_F32_R
    )


def _map_compute_rocblas(ct: int) -> int:
    # CUDA: CUDA_R_16F=2, CUBLAS_COMPUTE_16F=64/65; CUDA_R_32F=0, CUBLAS_COMPUTE_32F=68
    if int(ct) in (2, 64, 65, ROCBLAS_DATATYPE_F16_R):
        return ROCBLAS_DATATYPE_F16_R
    return ROCBLAS_DATATYPE_F32_R


def _map_dtype_v2(dt: int) -> int:
    if dt in (HIP_R_32F, HIP_R_16F):
        return dt
    return {HIPBLAS_R_32F: HIP_R_32F, HIPBLAS_R_16F: HIP_R_16F}.get(int(dt), int(dt))


def _map_compute_v2(ct: int) -> int:
    if int(ct) in (2, 64, 65, HIPBLAS_R_16F):
        return HIPBLAS_COMPUTE_16F
    return HIPBLAS_COMPUTE_32F


def _cublas_create() -> int:
    global _FALLBACK_NEXT, _TENSILE_WARNED
    backend, reason = select_blas_backend()
    rt = get_runtime()
    if backend == "rocblas" and rt.rocblas is not None:
        h = ctypes.c_void_p()
        rc = rt.rocblas.rocblas_create_handle(ctypes.byref(h))
        if rc == 0 and h.value:
            _HANDLE_BACKEND[h.value] = "rocblas"
            return h.value
        if os.environ.get("KINDI_HIP_STRICT_BLAS", "0") == "1":
            raise HipError(rc, "rocblas_create_handle")
    elif backend == "hipblas" and rt.hipblas is not None:
        h = ctypes.c_void_p()
        rc = rt.hipblas.hipblasCreate(ctypes.byref(h))
        if rc == 0 and h.value:
            _HANDLE_BACKEND[h.value] = "hipblas"
            return h.value
        if os.environ.get("KINDI_HIP_STRICT_BLAS", "0") == "1":
            raise HipError(rc, "hipblasCreate")
    elif "abort prevented" in reason and not _TENSILE_WARNED:
        _TENSILE_WARNED = True
        print(f"[kindi-hip] BLAS fallback active ({reason})", file=sys.stderr)

    hid = _FALLBACK_HANDLE_BASE + _FALLBACK_NEXT
    _FALLBACK_NEXT += 1
    _CUBLAS_STREAMS[hid] = 0
    _HANDLE_BACKEND[hid] = "fallback"
    return hid


def _cublas_destroy(handle: int) -> None:
    kind = _HANDLE_BACKEND.pop(handle, "fallback" if handle >= _FALLBACK_HANDLE_BASE else "hipblas")
    _CUBLAS_STREAMS.pop(handle, None)
    if not handle or kind == "fallback":
        return
    rt = get_runtime()
    if kind == "rocblas" and rt.rocblas is not None:
        rt.rocblas.rocblas_destroy_handle(ctypes.c_void_p(handle))
    elif kind == "hipblas" and rt.hipblas is not None:
        rt.hipblas.hipblasDestroy(ctypes.c_void_p(handle))


def _cublas_set_stream(handle: int, stream_ptr: int) -> None:
    _CUBLAS_STREAMS[handle] = int(stream_ptr or 0)
    kind = _HANDLE_BACKEND.get(handle, "fallback" if handle >= _FALLBACK_HANDLE_BASE else "hipblas")
    if kind == "fallback":
        return
    rt = get_runtime()
    if kind == "rocblas" and rt.rocblas is not None:
        rc = rt.rocblas.rocblas_set_stream(ctypes.c_void_p(handle), ctypes.c_void_p(int(stream_ptr or 0)))
        if rc != 0:
            raise HipError(rc, "rocblas_set_stream")
    elif kind == "hipblas" and rt.hipblas is not None:
        rc = rt.hipblas.hipblasSetStream(ctypes.c_void_p(handle), ctypes.c_void_p(int(stream_ptr or 0)))
        if rc != 0:
            raise HipError(rc, "hipblasSetStream")


def _cublas_set_pointer_mode(handle: int, mode: int) -> None:
    kind = _HANDLE_BACKEND.get(handle, "fallback" if handle >= _FALLBACK_HANDLE_BASE else "hipblas")
    if kind == "fallback":
        return
    rt = get_runtime()
    if kind == "rocblas" and rt.rocblas is not None:
        rc = rt.rocblas.rocblas_set_pointer_mode(ctypes.c_void_p(handle), int(mode))
        if rc != 0:
            raise HipError(rc, "rocblas_set_pointer_mode")
    elif kind == "hipblas" and rt.hipblas is not None:
        rc = rt.hipblas.hipblasSetPointerMode(ctypes.c_void_p(handle), int(mode))
        if rc != 0:
            raise HipError(rc, "hipblasSetPointerMode")


def _cublas_sgemm(handle, transa, transb, m, n_, k, alpha, A, lda, B, ldb, beta, C, ldc) -> None:
    kind = _HANDLE_BACKEND.get(handle, "fallback" if handle >= _FALLBACK_HANDLE_BASE else "hipblas")
    rt = get_runtime()
    if kind == "rocblas" and rt.rocblas is not None:
        rc = rt.rocblas.rocblas_sgemm(
            ctypes.c_void_p(handle),
            _map_op(transa), _map_op(transb),
            int(m), int(n_), int(k),
            ctypes.c_void_p(int(alpha)),
            ctypes.c_void_p(int(A)), int(lda),
            ctypes.c_void_p(int(B)), int(ldb),
            ctypes.c_void_p(int(beta)),
            ctypes.c_void_p(int(C)), int(ldc),
        )
        if rc == 0:
            return
        if os.environ.get("KINDI_HIP_STRICT_BLAS", "0") == "1":
            raise HipError(rc, "rocblas_sgemm")
    elif kind == "hipblas" and rt.hipblas is not None:
        rc = rt.hipblas.hipblasSgemm(
            ctypes.c_void_p(handle),
            _map_op(transa), _map_op(transb),
            int(m), int(n_), int(k),
            ctypes.c_void_p(int(alpha)),
            ctypes.c_void_p(int(A)), int(lda),
            ctypes.c_void_p(int(B)), int(ldb),
            ctypes.c_void_p(int(beta)),
            ctypes.c_void_p(int(C)), int(ldc),
        )
        if rc == 0:
            return
        if os.environ.get("KINDI_HIP_STRICT_BLAS", "0") == "1":
            raise HipError(rc, "hipblasSgemm")

    a_val = ctypes.c_float.from_address(int(alpha)).value
    b_val = ctypes.c_float.from_address(int(beta)).value
    st_ptr = _CUBLAS_STREAMS.get(handle, _current_stream_ptr())
    st = Stream(null=True)
    st.ptr = st_ptr
    _util_fn("_khip_sgemm_col")(
        ((int(m) + 63) // 64, (int(n_) + 63) // 64),
        (16, 16),
        (
            ctypes.c_int(_is_trans(transa)), ctypes.c_int(_is_trans(transb)),
            ctypes.c_int(int(m)), ctypes.c_int(int(n_)), ctypes.c_int(int(k)),
            ctypes.c_float(a_val), ctypes.c_void_p(int(A)), ctypes.c_int(int(lda)),
            ctypes.c_void_p(int(B)), ctypes.c_int(int(ldb)),
            ctypes.c_float(b_val), ctypes.c_void_p(int(C)), ctypes.c_int(int(ldc)),
        ),
        stream=st,
    )


def _cublas_gemm_ex(
    handle, transa, transb, m, n_, k,
    alpha, A, Atype, lda, B, Btype, ldb,
    beta, C, Ctype, ldc, computeType, algo,
) -> None:
    del algo
    kind = _HANDLE_BACKEND.get(handle, "fallback" if handle >= _FALLBACK_HANDLE_BASE else "hipblas")
    rt = get_runtime()
    if kind == "rocblas" and rt.rocblas is not None and hasattr(rt.rocblas, "rocblas_gemm_ex"):
        ct_rb = _map_compute_rocblas(computeType)
        dt_c = _map_dtype_v1(Ctype)
        rc = rt.rocblas.rocblas_gemm_ex(
            ctypes.c_void_p(handle),
            _map_op(transa), _map_op(transb),
            int(m), int(n_), int(k),
            ctypes.c_void_p(int(alpha)),
            ctypes.c_void_p(int(A)), _map_dtype_v1(Atype), int(lda),
            ctypes.c_void_p(int(B)), _map_dtype_v1(Btype), int(ldb),
            ctypes.c_void_p(int(beta)),
            ctypes.c_void_p(int(C)), dt_c, int(ldc),
            ctypes.c_void_p(int(C)), dt_c, int(ldc),  # D == C (in-place update, matching cuBLAS)
            ct_rb, ROCBLAS_GEMM_ALGO_STANDARD, 0, 0,
        )
        if rc == 0:
            return
        if os.environ.get("KINDI_HIP_STRICT_BLAS", "0") == "1":
            raise HipError(rc, "rocblas_gemm_ex")
    elif kind == "hipblas" and rt.hipblas is not None:
        if rt.hipblas_v2:
            rc = rt.hipblas.hipblasGemmEx_v2(
                ctypes.c_void_p(handle),
                _map_op(transa), _map_op(transb),
                int(m), int(n_), int(k),
                ctypes.c_void_p(int(alpha)),
                ctypes.c_void_p(int(A)), _map_dtype_v2(Atype), int(lda),
                ctypes.c_void_p(int(B)), _map_dtype_v2(Btype), int(ldb),
                ctypes.c_void_p(int(beta)),
                ctypes.c_void_p(int(C)), _map_dtype_v2(Ctype), int(ldc),
                _map_compute_v2(computeType), HIPBLAS_GEMM_DEFAULT,
            )
        else:
            rc = rt.hipblas.hipblasGemmEx(
                ctypes.c_void_p(handle),
                _map_op(transa), _map_op(transb),
                int(m), int(n_), int(k),
                ctypes.c_void_p(int(alpha)),
                ctypes.c_void_p(int(A)), _map_dtype_v1(Atype), int(lda),
                ctypes.c_void_p(int(B)), _map_dtype_v1(Btype), int(ldb),
                ctypes.c_void_p(int(beta)),
                ctypes.c_void_p(int(C)), _map_dtype_v1(Ctype), int(ldc),
                _map_compute_rocblas(computeType),
                HIPBLAS_GEMM_DEFAULT,
            )
        if rc == 0:
            return
        if os.environ.get("KINDI_HIP_STRICT_BLAS", "0") == "1":
            raise HipError(rc, "hipblasGemmEx")

    # Fallback 64x64 register-tiled HIP HGEMM (uses v_dot2_f32_f16 on RDNA2+; f16->f16 & f16->f32)
    c_is_f16 = 1 if int(Ctype) in (2, HIPBLAS_R_16F) else 0
    ct_is_f16 = int(computeType) in (2, 64, 65, HIPBLAS_R_16F)
    if ct_is_f16 and np is not None:
        a_val = float(np.frombuffer(ctypes.string_at(int(alpha), 2), dtype=np.float16)[0])
        b_val = float(np.frombuffer(ctypes.string_at(int(beta), 2), dtype=np.float16)[0])
    else:
        a_val = ctypes.c_float.from_address(int(alpha)).value
        b_val = ctypes.c_float.from_address(int(beta)).value
    st_ptr = _CUBLAS_STREAMS.get(handle, _current_stream_ptr())
    st = Stream(null=True)
    st.ptr = st_ptr
    _util_fn("_khip_hgemm_col")(
        ((int(m) + 63) // 64, (int(n_) + 63) // 64),
        (16, 16),
        (
            ctypes.c_int(_is_trans(transa)), ctypes.c_int(_is_trans(transb)),
            ctypes.c_int(int(m)), ctypes.c_int(int(n_)), ctypes.c_int(int(k)),
            ctypes.c_float(a_val), ctypes.c_void_p(int(A)), ctypes.c_int(int(lda)),
            ctypes.c_void_p(int(B)), ctypes.c_int(int(ldb)),
            ctypes.c_float(b_val), ctypes.c_void_p(int(C)), ctypes.c_int(int(ldc)),
            ctypes.c_int(c_is_f16),
        ),
        stream=st,
    )


def _get_cublas_handle() -> int:
    dev = get_runtime().get_device()
    h = _CUBLAS_HANDLES.get(dev)
    if h is None:
        h = _cublas_create()
        _CUBLAS_HANDLES[dev] = h
    return h


# --------------------------------------------------------------------------- Module tree builder
def _build_runtime_module() -> types.ModuleType:
    m = types.ModuleType("cupy.cuda.runtime")
    m.is_hip = True  # type: ignore[attr-defined]
    m.memcpyHostToHost = 0  # type: ignore[attr-defined]
    m.memcpyHostToDevice = HIP_MEMCPY_HOST_TO_DEVICE  # type: ignore[attr-defined]
    m.memcpyDeviceToHost = HIP_MEMCPY_DEVICE_TO_HOST  # type: ignore[attr-defined]
    m.memcpyDeviceToDevice = HIP_MEMCPY_DEVICE_TO_DEVICE  # type: ignore[attr-defined]
    m.memcpyDefault = 4  # type: ignore[attr-defined]
    m.hostAllocDefault = 0  # type: ignore[attr-defined]
    m.hostAllocPortable = HIP_HOST_MALLOC_PORTABLE  # type: ignore[attr-defined]
    m.hostAllocMapped = HIP_HOST_MALLOC_MAPPED  # type: ignore[attr-defined]

    m.getDeviceCount = lambda: get_runtime().device_count()  # type: ignore[attr-defined]
    m.getDevice = lambda: get_runtime().get_device()  # type: ignore[attr-defined]
    m.setDevice = lambda d: get_runtime().set_device(int(d))  # type: ignore[attr-defined]
    m.deviceSynchronize = lambda: get_runtime().check(get_runtime().hip.hipDeviceSynchronize(), "hipDeviceSynchronize")  # type: ignore[attr-defined]
    m.runtimeGetVersion = lambda: get_runtime().runtime_version()  # type: ignore[attr-defined]
    m.memGetInfo = lambda: get_runtime().mem_get_info()  # type: ignore[attr-defined]
    m.getDeviceProperties = lambda d=0: get_runtime().query_device(int(d)).to_cupy_props()  # type: ignore[attr-defined]
    m.deviceGetPCIBusId = lambda d=0: get_runtime().query_device(int(d)).pci_bus_id  # type: ignore[attr-defined]

    def _malloc(size: int) -> int:
        rt = get_runtime()
        p = ctypes.c_void_p()
        rc = rt.hip.hipMalloc(ctypes.byref(p), int(size))
        if rc != HIP_SUCCESS:
            raise OutOfMemoryError(int(size))
        return p.value or 0

    def _free(ptr: int) -> None:
        if ptr:
            rt = get_runtime()
            rt.check(rt.hip.hipFree(ctypes.c_void_p(int(ptr))), "hipFree")

    def _host_alloc(size: int, flags: int = 0) -> int:
        rt = get_runtime()
        p = ctypes.c_void_p()
        rt.check(rt.hip.hipHostMalloc(ctypes.byref(p), int(size), int(flags)), "hipHostMalloc")
        ptr = p.value or 0
        if ptr and size > 0:
            with _PINNED_LOCK:
                _PINNED_RANGES[ptr] = (ptr + int(size), ptr)
        return ptr

    def _free_host(ptr: int) -> None:
        if ptr:
            with _PINNED_LOCK:
                _PINNED_RANGES.pop(int(ptr), None)
            rt = get_runtime()
            rt.check(rt.hip.hipHostFree(ctypes.c_void_p(int(ptr))), "hipHostFree")

    def _memcpy(dst: int, src: int, size: int, kind: int) -> None:
        if size <= 0:
            return
        rt = get_runtime()
        eff_kind = _normalize_memcpy_kind(int(dst), int(src), int(kind))
        rt.check(
            rt.hip.hipMemcpy(ctypes.c_void_p(int(dst)), ctypes.c_void_p(int(src)), int(size), eff_kind),
            "hipMemcpy",
        )

    def _memcpy_async(dst: int, src: int, size: int, kind: int, stream: int = 0) -> None:
        if size <= 0:
            return
        rt = get_runtime()
        eff_kind = _normalize_memcpy_kind(int(dst), int(src), int(kind))
        rt.check(
            rt.hip.hipMemcpyAsync(
                ctypes.c_void_p(int(dst)), ctypes.c_void_p(int(src)), int(size), eff_kind, ctypes.c_void_p(int(stream))
            ),
            "hipMemcpyAsync",
        )

    def _memcpy_peer_async(dst: int, dst_dev: int, src: int, src_dev: int, size: int, stream: int = 0) -> None:
        if size <= 0:
            return
        rt = get_runtime()
        rt.check(
            rt.hip.hipMemcpyPeerAsync(
                ctypes.c_void_p(int(dst)), int(dst_dev),
                ctypes.c_void_p(int(src)), int(src_dev),
                int(size), ctypes.c_void_p(int(stream)),
            ),
            "hipMemcpyPeerAsync",
        )

    def _stream_end_capture(stream: int) -> int:
        rt = get_runtime()
        g = ctypes.c_void_p()
        rt.check(rt.hip.hipStreamEndCapture(ctypes.c_void_p(int(stream)), ctypes.byref(g)), "hipStreamEndCapture")
        return g.value or 0

    def _graph_instantiate(graph: int) -> int:
        rt = get_runtime()
        ex = ctypes.c_void_p()
        rt.check(
            rt.hip.hipGraphInstantiate(ctypes.byref(ex), ctypes.c_void_p(int(graph)), None, None, 0),
            "hipGraphInstantiate",
        )
        return ex.value or 0

    def _graph_launch(exec_h: int, stream: int = 0) -> None:
        rt = get_runtime()
        rt.check(rt.hip.hipGraphLaunch(ctypes.c_void_p(int(exec_h)), ctypes.c_void_p(int(stream))), "hipGraphLaunch")

    def _graph_destroy(graph: int) -> None:
        if graph:
            get_runtime().hip.hipGraphDestroy(ctypes.c_void_p(int(graph)))

    def _graph_exec_destroy(exec_h: int) -> None:
        if exec_h:
            get_runtime().hip.hipGraphExecDestroy(ctypes.c_void_p(int(exec_h)))

    m.malloc = _malloc  # type: ignore[attr-defined]
    m.free = _free  # type: ignore[attr-defined]
    m.hostAlloc = _host_alloc  # type: ignore[attr-defined]
    m.freeHost = _free_host  # type: ignore[attr-defined]
    m.memcpy = _memcpy  # type: ignore[attr-defined]
    m.memcpyAsync = _memcpy_async  # type: ignore[attr-defined]
    m.memcpyPeerAsync = _memcpy_peer_async  # type: ignore[attr-defined]
    m.cudaStreamEndCapture = _stream_end_capture  # type: ignore[attr-defined]
    m.cudaGraphInstantiate = _graph_instantiate  # type: ignore[attr-defined]
    m.graphLaunch = _graph_launch  # type: ignore[attr-defined]
    m.graphDestroy = _graph_destroy  # type: ignore[attr-defined]
    m.graphExecDestroy = _graph_exec_destroy  # type: ignore[attr-defined]
    m.CUDARuntimeError = HipError  # type: ignore[attr-defined]
    return m


def install_cupy_shim(force: bool = False) -> types.ModuleType:
    """Register drop-in `cupy`, `cupy_backends`, and `cupyx` modules in `sys.modules`."""
    if not force and "cupy" in sys.modules and getattr(sys.modules["cupy"], "__kindi_hip_shim__", False):
        return sys.modules["cupy"]

    if force:
        _CUBLAS_HANDLES.clear()
        _CUBLAS_STREAMS.clear()
        _HANDLE_BACKEND.clear()
        _UTIL_MOD_CACHE.clear()

    # Ensure runtime initializes cleanly
    rt = get_runtime()

    cp_mod = types.ModuleType("cupy")
    cp_mod.__kindi_hip_shim__ = True  # type: ignore[attr-defined]
    cp_mod.__version__ = "14.0.0+kindi-hip"  # type: ignore[attr-defined]

    cuda_mod = types.ModuleType("cupy.cuda")
    rt_mod = _build_runtime_module()

    mem_mod = types.ModuleType("cupy.cuda.memory")
    mem_mod.OutOfMemoryError = OutOfMemoryError  # type: ignore[attr-defined]
    mem_mod.MemoryPointer = MemoryPointer  # type: ignore[attr-defined]
    mem_mod.MemoryPool = MemoryPool  # type: ignore[attr-defined]
    mem_mod.UnownedMemory = UnownedMemory  # type: ignore[attr-defined]
    mem_mod.alloc = _alloc_device  # type: ignore[attr-defined]
    mem_mod._malloc = _raw_malloc  # type: ignore[attr-defined]

    drv_mod = types.ModuleType("cupy.cuda.driver")
    drv_mod.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8  # type: ignore[attr-defined]

    def _func_set_attr(func: int, attr: int, val: int) -> None:
        r = get_runtime()
        if hasattr(r.hip, "hipFuncSetAttribute"):
            r.hip.hipFuncSetAttribute(ctypes.c_void_p(int(func)), int(attr), int(val))

    drv_mod.funcSetAttribute = _func_set_attr  # type: ignore[attr-defined]
    drv_mod.CUDADriverError = HipError  # type: ignore[attr-defined]

    dev_mod = types.ModuleType("cupy.cuda.device")
    dev_mod.Device = Device  # type: ignore[attr-defined]
    dev_mod.get_cublas_handle = _get_cublas_handle  # type: ignore[attr-defined]

    comp_mod = types.ModuleType("cupy.cuda.compiler")
    comp_mod._kindi_arch_fix = True  # type: ignore[attr-defined]

    func_mod = types.ModuleType("cupy.cuda.function")
    func_mod.Module = RawModule  # type: ignore[attr-defined]
    func_mod.Function = _HipFunction  # type: ignore[attr-defined]

    nvrtc_mod = types.ModuleType("cupy.cuda.nvrtc")
    nvrtc_mod.getVersion = lambda: get_runtime().hiprtc_version()  # type: ignore[attr-defined]

    cublas_mod = types.ModuleType("cupy_backends.cuda.libs.cublas")
    cublas_mod.CUBLAS_OP_N = 0  # type: ignore[attr-defined]
    cublas_mod.CUBLAS_OP_T = 1  # type: ignore[attr-defined]
    cublas_mod.CUBLAS_OP_C = 2  # type: ignore[attr-defined]
    cublas_mod.CUBLAS_POINTER_MODE_HOST = 0  # type: ignore[attr-defined]
    cublas_mod.CUBLAS_POINTER_MODE_DEVICE = 1  # type: ignore[attr-defined]
    cublas_mod.create = _cublas_create  # type: ignore[attr-defined]
    cublas_mod.destroy = _cublas_destroy  # type: ignore[attr-defined]
    cublas_mod.setStream = _cublas_set_stream  # type: ignore[attr-defined]
    cublas_mod.setPointerMode = _cublas_set_pointer_mode  # type: ignore[attr-defined]
    cublas_mod.sgemm = _cublas_sgemm  # type: ignore[attr-defined]
    cublas_mod.gemmEx = _cublas_gemm_ex  # type: ignore[attr-defined]

    cuda_mod.runtime = rt_mod  # type: ignore[attr-defined]
    cuda_mod.memory = mem_mod  # type: ignore[attr-defined]
    cuda_mod.driver = drv_mod  # type: ignore[attr-defined]
    cuda_mod.device = dev_mod  # type: ignore[attr-defined]
    cuda_mod.compiler = comp_mod  # type: ignore[attr-defined]
    cuda_mod.function = func_mod  # type: ignore[attr-defined]
    cuda_mod.nvrtc = nvrtc_mod  # type: ignore[attr-defined]
    cuda_mod.cublas = cublas_mod  # type: ignore[attr-defined]
    cuda_mod.Device = Device  # type: ignore[attr-defined]
    cuda_mod.Stream = Stream  # type: ignore[attr-defined]
    cuda_mod.Event = Event  # type: ignore[attr-defined]
    cuda_mod.Graph = Graph  # type: ignore[attr-defined]
    cuda_mod.get_current_stream = get_current_stream  # type: ignore[attr-defined]
    cuda_mod.get_elapsed_time = get_elapsed_time  # type: ignore[attr-defined]
    cuda_mod.MemoryPointer = MemoryPointer  # type: ignore[attr-defined]
    cuda_mod.MemoryPool = MemoryPool  # type: ignore[attr-defined]
    cuda_mod.UnownedMemory = UnownedMemory  # type: ignore[attr-defined]
    cuda_mod.PinnedMemory = PinnedMemory  # type: ignore[attr-defined]
    cuda_mod.PinnedMemoryPointer = PinnedMemoryPointer  # type: ignore[attr-defined]
    cuda_mod.PinnedMemoryPool = PinnedMemoryPool  # type: ignore[attr-defined]
    cuda_mod.alloc_pinned_memory = alloc_pinned_memory  # type: ignore[attr-defined]
    cuda_mod.using_allocator = using_allocator  # type: ignore[attr-defined]
    cuda_mod.get_cuda_path = lambda: rt.paths.rocm_root or ""  # type: ignore[attr-defined]
    cuda_mod.get_rocm_path = lambda: rt.paths.rocm_root or ""  # type: ignore[attr-defined]

    # Top-level cupy exports
    cp_mod.cuda = cuda_mod  # type: ignore[attr-defined]
    cp_mod.ndarray = ndarray  # type: ignore[attr-defined]
    cp_mod.RawModule = RawModule  # type: ignore[attr-defined]
    cp_mod.RawKernel = RawKernel  # type: ignore[attr-defined]
    cp_mod.ElementwiseKernel = ElementwiseKernel  # type: ignore[attr-defined]
    cp_mod.get_default_memory_pool = lambda: _DEFAULT_POOL  # type: ignore[attr-defined]
    cp_mod.get_default_pinned_memory_pool = lambda: _DEFAULT_PINNED_POOL  # type: ignore[attr-defined]
    cp_mod.empty = empty  # type: ignore[attr-defined]
    cp_mod.empty_like = empty_like  # type: ignore[attr-defined]
    cp_mod.zeros = zeros  # type: ignore[attr-defined]
    cp_mod.zeros_like = zeros_like  # type: ignore[attr-defined]
    cp_mod.ones = ones  # type: ignore[attr-defined]
    cp_mod.full = full  # type: ignore[attr-defined]
    cp_mod.asarray = asarray  # type: ignore[attr-defined]
    cp_mod.array = asarray  # type: ignore[attr-defined]
    cp_mod.ascontiguousarray = ascontiguousarray  # type: ignore[attr-defined]
    cp_mod.asnumpy = asnumpy  # type: ignore[attr-defined]
    cp_mod.copyto = copyto  # type: ignore[attr-defined]
    cp_mod.arange = arange  # type: ignore[attr-defined]
    cp_mod.concatenate = concatenate  # type: ignore[attr-defined]
    cp_mod.matmul = matmul  # type: ignore[attr-defined]
    cp_mod.inf = math.inf  # type: ignore[attr-defined]
    cp_mod.nan = math.nan  # type: ignore[attr-defined]

    if np is not None:
        for dt_name in (
            "float16", "float32", "float64",
            "int8", "int16", "int32", "int64",
            "uint8", "uint16", "uint32", "uint64", "bool_",
        ):
            setattr(cp_mod, dt_name, getattr(np, dt_name))

    for fn_name in (
        "abs", "add", "argmax", "argmin", "argpartition", "argsort", "clip",
        "cumsum", "exp", "flatnonzero", "isfinite", "isin", "log", "maximum",
        "minimum", "nonzero", "rint", "sqrt", "sum", "unique", "where",
    ):
        setattr(cp_mod, fn_name, _wrap_np(fn_name))

    linalg_mod = types.ModuleType("cupy.linalg")
    linalg_mod.norm = lambda x, ord=None, axis=None, keepdims=False: asarray(  # type: ignore[attr-defined]
        _require_numpy().linalg.norm(_to_host(x), ord=ord, axis=axis, keepdims=keepdims)
    )
    cp_mod.linalg = linalg_mod  # type: ignore[attr-defined]

    # cupy_backends & cupyx trees
    cb_root = types.ModuleType("cupy_backends")
    cb_cuda = types.ModuleType("cupy_backends.cuda")
    cb_libs = types.ModuleType("cupy_backends.cuda.libs")
    cb_root.cuda = cb_cuda  # type: ignore[attr-defined]
    cb_cuda.libs = cb_libs  # type: ignore[attr-defined]
    cb_libs.cublas = cublas_mod  # type: ignore[attr-defined]

    cupyx_mod = types.ModuleType("cupyx")
    cupyx_mod.scatter_add = scatter_add  # type: ignore[attr-defined]
    cupyx_mod.empty_pinned = empty_pinned  # type: ignore[attr-defined]

    for mod_name, mod_obj in (
        ("cupy", cp_mod),
        ("cupy.cuda", cuda_mod),
        ("cupy.cuda.runtime", rt_mod),
        ("cupy.cuda.memory", mem_mod),
        ("cupy.cuda.driver", drv_mod),
        ("cupy.cuda.device", dev_mod),
        ("cupy.cuda.compiler", comp_mod),
        ("cupy.cuda.function", func_mod),
        ("cupy.cuda.nvrtc", nvrtc_mod),
        ("cupy.cuda.cublas", cublas_mod),
        ("cupy.linalg", linalg_mod),
        ("cupy_backends", cb_root),
        ("cupy_backends.cuda", cb_cuda),
        ("cupy_backends.cuda.libs", cb_libs),
        ("cupy_backends.cuda.libs.cublas", cublas_mod),
        ("cupyx", cupyx_mod),
    ):
        sys.modules[mod_name] = mod_obj

    return cp_mod
