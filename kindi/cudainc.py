# SPDX-License-Identifier: AGPL-3.0-only
"""The CUDA headers' directory for NVRTC programs that include cuda_runtime.h or cuda_fp16.h (gemma4_tc.cu,
nanbeige, DSpine). CuPy's get_cuda_path() is the CUDA root of a toolkit, conda or CUDA 13 wheels; with CUDA 12's
pip wheels (nvidia-cuda-runtime-cu12: headers in site-packages/nvidia/cuda_runtime/include) and no toolkit,
CuPy 14 returns None, and the old fallback /usr/local/cuda/include did not exist: NVRTC stopped with "cannot open
source file cuda_runtime.h" (cc2, RTX 3080, 2026-12-14: Nemotron E4B in 1.1.1 and 1.2 alike)."""
import os


def _wheel_include():
    """site-packages/nvidia/cuda_runtime/include (CUDA 12 wheels), or None"""
    try:
        import nvidia.cuda_runtime as rt               # a namespace package: no __file__, a __path__
    except ImportError:
        return None
    for root in list(getattr(rt, "__path__", [])):
        inc = os.path.join(root, "include")
        if os.path.isfile(os.path.join(inc, "cuda_runtime.h")):
            return inc
    return None


def cuda_include():
    """the first of: CuPy's CUDA root's include, /usr/local/cuda/include, the CUDA 12 wheel's include; the
    /usr/local/cuda one when none has cuda_runtime.h (the error then names it)"""
    cands = []
    try:
        import cupy as cp
        root = cp.cuda.get_cuda_path()
        if root:
            cands.append(os.path.join(root, "include"))
    except Exception:
        pass
    cands.append("/usr/local/cuda/include")
    for inc in cands:
        if os.path.isfile(os.path.join(inc, "cuda_runtime.h")):
            return inc
    return _wheel_include() or cands[-1]
