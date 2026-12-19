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


def _cuda_h_version(inc):
    """CUDA_VERSION of inc/cuda.h (for example 10020), or None"""
    import re
    try:
        with open(os.path.join(inc, "cuda.h"), encoding="utf-8", errors="replace") as f:
            m = re.search(r"#define\s+CUDA_VERSION\s+(\d+)", f.read())
        return int(m.group(1)) if m else None
    except OSError:
        return None


def matching_include(nvrtc_version, cupy_root=None):
    """the include folder of a CUDA toolkit whose cuda.h is the version of NVRTC ((major, minor)), or None. CuPy takes
    its headers from CUDA_PATH or the nvcc on PATH, which need not be the toolkit of its NVRTC: CuPy 9.6 (NVRTC 10.2)
    with a CUDA 11.8 nvcc on PATH read the 11.8 cuda_fp16.h, which does not compile with NVRTC 10.2 ("cannot overload
    functions distinguished by return type alone"; tesla-k80, Tesla K80, 2026-12-16). Searched: CUDA_PATH, CuPy's
    root, /usr/local/cuda-M.m, /usr/local/cuda."""
    want = nvrtc_version[0] * 1000 + nvrtc_version[1] * 10
    roots = [os.environ.get("CUDA_PATH"), cupy_root, "/usr/local/cuda-%d.%d" % tuple(nvrtc_version[:2]), "/usr/local/cuda"]
    for r in roots:
        if r and _cuda_h_version(os.path.join(r, "include")) == want:
            return os.path.join(r, "include")
    return None


_dll_handles = {}      # folder -> os.add_dll_directory handle (kept: closing one takes its folder off the search path)


def add_dll_dir(path):
    """os.add_dll_directory(path) once (Windows; elsewhere nothing). True when the folder is on the search path."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory") or not os.path.isdir(path):
        return False
    key = os.path.normcase(os.path.abspath(path))
    if key not in _dll_handles:
        try:
            _dll_handles[key] = os.add_dll_directory(path)
        except OSError:
            return False
    return True


def win_dll_dirs():
    """Windows: put the DLL folders of the CUDA 12 pip wheels (site-packages/nvidia/*/bin) and the cuBLAS that Kindi
    downloads for Nemotron E4B (kindi.wincublas.bin_dir) on the DLL search path, once. CuPy 13 searches only
    CUDA_PATH/bin and its own wheel folder, and Python 3.8+ ignores PATH for the DLLs an extension module loads, so
    cuBLAS from nvidia-cublas-cu12 was not found ("DLL load failed while importing cublas"). Returns the folders on
    the path; elsewhere an empty list."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return []
    import importlib.util
    try:
        spec = importlib.util.find_spec("nvidia")     # a namespace package (no __init__): nothing is imported
    except (ImportError, ValueError):
        spec = None
    cands = []
    for root in list(getattr(spec, "submodule_search_locations", None) or []):
        try:
            names = sorted(os.listdir(root))
        except OSError:
            continue
        cands += [os.path.join(root, n, "bin") for n in names]
    from .wincublas import bin_dir
    cands.append(bin_dir())
    return [c for c in cands if os.path.isdir(c) and add_dll_dir(c)]
