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
        # Memory ops
        self.cuMemAlloc_v2 = h.hipMalloc
        self.cuMemFree_v2 = h.hipFree
        self.cuMemcpyDtoD_v2 = getattr(h, "hipMemcpyDtoD", None) or h.hipMemcpy
        self.cuMemcpyDtoDAsync_v2 = getattr(h, "hipMemcpyDtoDAsync", None)
        self.cuMemsetD8_v2 = getattr(h, "hipMemsetD8", None)
        self.cuMemsetD32_v2 = getattr(h, "hipMemsetD32", None)
        self.cuMemGetInfo_v2 = h.hipMemGetInfo
        self.cuPointerGetAttribute = getattr(h, "hipPointerGetAttribute", None)

    def cuDeviceGet(self, pdev, ordinal):
        # CUDA: returns device handle in *pdev; we use ordinal as the handle
        pdev._obj.value = int(ordinal)
        return 0

    def cuDevicePrimaryCtxRetain(self, pctx, dev):
        # Return a non-zero sentinel context handle
        v = dev.value if hasattr(dev, 'value') else int(dev)
        pctx._obj.value = v + 1
        return 0

    def cuDeviceGetAttribute(self, pi, attrib, dev):
        # Best-effort: map a few common CUDA attributes; otherwise return 0
        v = dev.value if hasattr(dev, 'value') else int(dev)
        a = attrib.value if hasattr(attrib, 'value') else int(attrib)
        # 75=MAJOR, 76=MINOR
        if a == 75:
            # get arch from runtime
            try:
                info = self.rt.query_device(v)
                major = int(info.gcn_arch.replace("gfx","")[:2]) if info.gcn_arch.startswith("gfx") else 10
            except Exception:
                major = 10
            pi._obj.value = major
            return 0
        if a == 76:
            pi._obj.value = 0
            return 0
        # fallback
        try:
            val = ctypes.c_int(0)
            rc = self.rt.hip.hipDeviceGetAttribute(ctypes.byref(val), a, v)
            if rc == 0:
                pi._obj.value = val.value
                return 0
        except Exception:
            pass
        pi._obj.value = 0
        return 0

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

    def cuMemHostRegister_v2(self, p, nbytes, flags) -> int:
        # CUDA cuMemHostRegister_v2 -> HIP hipHostRegister (the names differ; the generic
        # cu->hip fallback would look for hipMemHostRegister, which does not exist).
        return self.rt.hip.hipHostRegister(p, nbytes, flags)

    def cuMemHostUnregister(self, p) -> int:
        return self.rt.hip.hipHostUnregister(p)

    def cuGetErrorString(self, err, pstr) -> int:
        raw = self.rt.error_string(int(err)).encode("utf-8")
        pstr._obj.value = raw
        return 0

    def __getattr__(self, name):
        # Generic fallback: map cuXxx to hipXxx where possible
        h = self.rt.hip
        if name.startswith("cu"):
            hip_name = "hip" + name[2:]
            # strip _v2/_v3 suffixes for lookup
            for cand in (hip_name, hip_name.replace("_v2","").replace("_v3",""), hip_name):
                fn = getattr(h, cand, None)
                if fn is not None:
                    return fn
        raise AttributeError(name)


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
