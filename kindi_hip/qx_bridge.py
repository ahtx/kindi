"""kindi_hip.qx_bridge — Standalone CUDA Driver/NVRTC -> HIP/hipRTC adapter for qx_gpu.py & lora_qx.py.

Kindi's Qwen 3.5–4 & Loop 9B engines (`kindi/qx_gpu.py`, `kindi/lora_qx.py`) bypass CuPy and call
`nvcuda.dll` / `libcuda.so.1` + `nvrtc` directly alongside PyTorch CUDA tensors.
This adapter exposes the exact `cu*` and `nvrtc*` method names backed by `amdhip64` + `hiprtc`
+ `kindi_hip.transpiler` (which rewrites `dp4a_us`, `__funnelshift_r`, `cvt.f32.f16`,
`%globaltimer`, and `__byte_perm` for `gfx1031` and `gfx803`).

Usage (with ROCm PyTorch installed on Windows or Linux):
    from kindi_hip.qx_bridge import HipDriverShim, compile_qx_source
"""
from __future__ import annotations

import ctypes
from typing import Dict, Optional, Tuple

from .rocm import HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE, HipRuntime, get_runtime
from .transpiler import compile_cached


class HipDriverShim:
    """Expose CUDA driver (`cu*`) entry points used by qx_gpu.py & lora_qx.py over amdhip64."""

    def __init__(self, rt: Optional[HipRuntime] = None):
        self.rt = rt or get_runtime()
        h = self.rt.hip
        self.cuInit = h.hipInit
        self.cuModuleLoadData = h.hipModuleLoadData
        self.cuModuleUnload = h.hipModuleUnload
        self.cuModuleGetFunction = h.hipModuleGetFunction
        self.cuModuleGetGlobal_v2 = h.hipModuleGetGlobal
        self.cuLaunchKernel = h.hipModuleLaunchKernel
        self.cuFuncSetAttribute = h.hipFuncSetAttribute
        self.cuStreamSynchronize = h.hipStreamSynchronize
        self.cuCtxSynchronize = h.hipDeviceSynchronize
        self.cuEventCreate = h.hipEventCreateWithFlags
        self.cuEventDestroy_v2 = h.hipEventDestroy
        self.cuEventRecord = h.hipEventRecord
        self.cuEventSynchronize = h.hipEventSynchronize
        self.cuEventElapsedTime = h.hipEventElapsedTime
        self.cuGraphCreate = getattr(h, "hipGraphCreate", None)
        self.cuGraphDestroy = getattr(h, "hipGraphDestroy", None)
        self.cuGraphAddKernelNode = getattr(h, "hipDrvGraphAddKernelNode", None)
        self.cuGraphInstantiate = getattr(h, "hipGraphInstantiate", None)
        self.cuGraphExecDestroy = getattr(h, "hipGraphExecDestroy", None)
        self.cuGraphExecKernelNodeSetParams = getattr(h, "hipGraphExecKernelNodeSetParams", None)
        self.cuGraphLaunch = getattr(h, "hipGraphLaunch", None)

    def cuCtxGetCurrent(self, pctx) -> int:
        d = ctypes.c_int(0)
        rc = self.rt.hip.hipGetDevice(ctypes.byref(d))
        if rc == 0:
            pctx._obj.value = d.value + 1  # non-zero sentinel like kindi/gpudrv.py
        return rc

    def cuCtxSetCurrent(self, ctx) -> int:
        v = ctx.value if isinstance(ctx, ctypes.c_void_p) else int(ctx or 0)
        if v <= 0:
            return 0
        return self.rt.hip.hipSetDevice(v - 1)

    def cuMemcpyHtoDAsync_v2(self, dst, src, nbytes, stream) -> int:
        return self.rt.hip.hipMemcpyAsync(dst, src, nbytes, HIP_MEMCPY_HOST_TO_DEVICE, stream)

    def cuMemcpyDtoHAsync_v2(self, dst, src, nbytes, stream) -> int:
        return self.rt.hip.hipMemcpyAsync(dst, src, nbytes, HIP_MEMCPY_DEVICE_TO_HOST, stream)

    def cuMemcpyHtoD_v2(self, dst, src, nbytes) -> int:
        return self.rt.hip.hipMemcpy(dst, src, nbytes, HIP_MEMCPY_HOST_TO_DEVICE)

    def cuMemcpyDtoH_v2(self, dst, src, nbytes) -> int:
        return self.rt.hip.hipMemcpy(dst, src, nbytes, HIP_MEMCPY_DEVICE_TO_HOST)

    def cuMemHostAlloc(self, pp, nbytes, flags) -> int:
        return self.rt.hip.hipHostMalloc(pp, nbytes, flags)

    def cuMemFreeHost(self, p) -> int:
        return self.rt.hip.hipHostFree(p)

    def cuMemHostGetDevicePointer_v2(self, pdptr, hptr, flags) -> int:
        return self.rt.hip.hipHostGetDevicePointer(pdptr, hptr, flags)

    def cuGetErrorString(self, err, pstr) -> int:
        raw = self.rt.error_string(int(err)).encode("utf-8")
        pstr._obj.value = raw
        return 0


def compile_qx_source(
    source: str,
    name: str = "qx_gpu.cu",
    dev: int = 0,
    options: Tuple[str, ...] = (),
    headers: Optional[Dict[str, str]] = None,
    rt: Optional[HipRuntime] = None,
) -> Tuple[ctypes.c_void_p, bool]:
    """Transpile and compile qx_gpu.cu / lora_qx.cu into a loaded `hipModule_t` handle."""
    r = rt or get_runtime()
    info = r.query_device(dev)
    hsaco, hit, _ = compile_cached(r, source, arch=info.gcn_arch, name=name, options=options, headers=headers)
    mod = ctypes.c_void_p()
    buf = ctypes.create_string_buffer(hsaco, len(hsaco))
    r.check(r.hip.hipModuleLoadData(ctypes.byref(mod), ctypes.byref(buf)), "hipModuleLoadData")
    return mod, hit
