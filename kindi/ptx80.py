# SPDX-License-Identifier: AGPL-3.0-only
"""Kernels with sm_80 instructions (int8 and fp16 mma.sync, cvt.rn.f16x2.f32) under an NVRTC that has no sm_80
target (CUDA 10.2, the CUDA container image: GitHub #113).

CuPy compiles for the highest architecture its NVRTC knows: compute_75 under NVRTC 10.2. The inline assembly
passes through NVRTC unchecked, and the driver's PTX JIT then rejects the whole module on an sm_80 or later card
(CUDA_ERROR_INVALID_PTX). Here the source is compiled for compute_75 with CuPy's own options, the PTX version and
target are raised (PTX 7.1, sm_80 or sm_86; later cards get sm_80 code), and the driver builds it for the card.
Only the header lines change, so every kernel's arithmetic is the PTX that CuPy would have loaded. The retargeted
PTX is kept in CuPy's kernel cache folder. gemma4.py loads gemma4_tc.cu the same way."""
import hashlib
import os
import re

_PTX_VERSION = "7.1"       # sm_86 needs PTX 7.1 (CUDA 11.1; drivers 455 and later)


def nvrtc_version():
    """(major, minor) of CuPy's NVRTC"""
    import cupy as cp
    try:
        return tuple(cp.cuda.nvrtc.getVersion())
    except AttributeError:
        from cupy.cuda import compiler
        return tuple(compiler._get_nvrtc_version())


def needed():
    """True when this CUDA device is sm_80 or later and CuPy's NVRTC cannot target it (NVRTC before 11.0)"""
    import cupy as cp
    if getattr(cp.cuda.runtime, "is_hip", False):
        return False
    major = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["major"]
    return major >= 8 and nvrtc_version() < (11, 0)


def target():
    """the PTX target for this card: sm_80 or sm_86 (PTX 7.1 knows no later target; sm_89 and sm_90 run sm_80 code)"""
    import cupy as cp
    p = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    sm = "sm_%d%d" % (p["major"], p["minor"])
    return sm if sm in ("sm_80", "sm_86") else "sm_80"


def retarget(ptx, sm):
    """the PTX with its .version and .target lines raised (the first of each; the code is not touched)"""
    ptx = re.sub(r"^\.version \d+\.\d+", ".version " + _PTX_VERSION, ptx, count=1, flags=re.M)
    return re.sub(r"^\.target sm_\d+", ".target " + sm, ptx, count=1, flags=re.M)


class _Kernel(object):
    """a driver Function shaped like a cupy RawKernel: called the same way, with .kernel (the Function, whose .ptr
    the launch plans and the chunk path's ctypes launches read)"""

    def __init__(self, f):
        self.kernel = f

    def __call__(self, *a, **k):
        return self.kernel(*a, **k)


class _Module(object):
    """a loaded module shaped like a cupy RawModule: get_function(name) -> _Kernel"""

    def __init__(self, m):
        self.module = m
        self._fns = {}

    def get_function(self, name):
        f = self._fns.get(name)
        if f is None:
            f = self._fns[name] = _Kernel(self.module.get_function(name))
        return f


def module(src, name="kindi_ptx80.cu", options=()):
    """src compiled and loaded as above, shaped like a cupy RawModule (get_function, kernels with .kernel.ptr)"""
    from cupy.cuda import compiler, function
    opts = tuple(options) + ("-ftz=true", "-arch=compute_75")    # CuPy adds -ftz=true to every RawModule
    sm = target()
    key = hashlib.md5(repr((nvrtc_version(), opts, sm, _PTX_VERSION, src)).encode("utf-8")).hexdigest()
    cache = os.path.join(compiler.get_cache_dir(), "kindi_ptx80_%s.ptx" % key)
    ptx = None
    try:
        with open(cache, "rb") as f:
            ptx = f.read()
    except OSError:
        pass
    if not ptx:
        out, _ = compiler._NVRTCProgram(src, name).compile(opts)
        ptx = retarget(out.decode() if isinstance(out, bytes) else out, sm).encode()
        try:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            tmp = "%s.%d.tmp" % (cache, os.getpid())
            with open(tmp, "wb") as f:
                f.write(ptx)
            os.replace(tmp, cache)
        except OSError:
            pass
    m = function.Module()
    m.load(ptx)
    return _Module(m)
