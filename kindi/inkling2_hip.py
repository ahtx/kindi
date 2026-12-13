"""Inkling-2-Mini on AMD cards (ROCm): the card list, the hipRTC compile of inkling2_gpu.cu's kernels and the
host part's build flags. No PyTorch or CuPy: libamdhip64 and libhiprtc through ctypes. The process uses one HIP
runtime: the one already loaded (PyTorch's ROCm build, when another engine loaded it), else ROCm's
($ROCM_PATH/lib, default /opt/rocm/lib); the host part links against that same library.

KINDI_INKLING_HIP: auto (default: on when no NVIDIA driver loads and a HIP runtime does), 1, 0.
KINDI_HIP_ARCH: the card's gfx target for hipRTC (default: from HSA_OVERRIDE_GFX_VERSION, else the card's name)."""
import ctypes
import os

_HIP = None


def _rocm():
    return os.environ.get("ROCM_PATH", "/opt/rocm")


def _loaded(stem):
    """the path of the library of that name already in this process (/proc/self/maps), else None"""
    if os.name == "nt" or not os.path.exists("/proc/self/maps"):
        return None
    for line in open("/proc/self/maps"):
        f = line.split()[-1]
        if os.path.basename(f).startswith(stem + ".so"):
            return f
    return None


def hip_lib_path():
    return _loaded("libamdhip64") or os.path.join(_rocm(), "lib", "libamdhip64.so")


def _pin_torch():
    """KINDI_INKLING_HIP_TORCH=1 (default): when PyTorch's ROCm build is installed, load it first, so this process has
    one HIP runtime (PyTorch's libamdhip64, its libhiprtc for the kernels, the host part linked to it) whatever ROCm
    the system has (a pod with ROCm 7.1 under PyTorch 6.4: two runtimes in one process otherwise)"""
    if os.environ.get("KINDI_INKLING_HIP_TORCH", "1") == "0":
        return
    try:
        import torch
        if getattr(torch.version, "hip", None):
            torch.cuda.init()
    except Exception:  # noqa: BLE001 - no PyTorch: the system ROCm
        pass


def hip():
    """libamdhip64 (loaded once, RTLD_GLOBAL so the host part binds to the same copy)"""
    global _HIP
    if _HIP is None:
        if os.environ.get("KINDI_THP", "0") != "1":   # THP off for the process (the 780M resets otherwise)
            try:
                ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0)
            except (OSError, AttributeError):
                pass
        _pin_torch()
        _HIP = ctypes.CDLL(hip_lib_path(), mode=getattr(ctypes, "RTLD_GLOBAL", 0))
    return _HIP


def enabled():
    mode = os.environ.get("KINDI_INKLING_HIP", "auto")
    if mode in ("0", "1"):
        return mode == "1"
    if os.name == "nt":
        return False
    try:
        ctypes.CDLL("libcuda.so.1")
        return False
    except OSError:
        pass
    try:
        hip()
        return True
    except OSError:
        return False


def _gfx_from_override():
    v = os.environ.get("HSA_OVERRIDE_GFX_VERSION", "")
    p = v.split(".")
    if len(p) == 3 and all(x.isdigit() for x in p):
        return "gfx%d%d%x" % (int(p[0]), int(p[1]), int(p[2]))
    return None


def _agent_gfx(i):
    """the i-th GPU agent's gfx name (rocm_agent_enumerator; the CPU agent is gfx000)"""
    import subprocess
    try:
        names = subprocess.run([os.path.join(_rocm(), "bin", "rocm_agent_enumerator"), "-name"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               universal_newlines=True, timeout=30).stdout.split()
    except (OSError, subprocess.SubprocessError):
        names = []
    gpus = [n for n in names if n.startswith("gfx") and n != "gfx000"]
    if i < len(gpus):
        return gpus[i]
    raise RuntimeError("the card's gfx target is unknown: set KINDI_HIP_ARCH (e.g. gfx1102)")


def probe():
    """[(index, name, cc_int, free_mb, total_mb, gfx)]; cc_int = major * 10 + minor of the HIP device
    (gfx1102: 110), above every NVIDIA gate the host part uses (the dp4a forms: cc >= 61)"""
    h = hip()
    n = ctypes.c_int()
    if h.hipGetDeviceCount(ctypes.byref(n)) or n.value <= 0:
        return []
    cur = ctypes.c_int()
    h.hipGetDevice(ctypes.byref(cur))
    out = []
    try:
        for i in range(n.value):
            name = ctypes.create_string_buffer(256)
            h.hipDeviceGetName(name, 256, i)
            ma, mi = ctypes.c_int(), ctypes.c_int()
            h.hipDeviceGetAttribute(ctypes.byref(ma), 23, i)   # hipDeviceAttributeComputeCapabilityMajor
            h.hipDeviceGetAttribute(ctypes.byref(mi), 61, i)   # hipDeviceAttributeComputeCapabilityMinor (ROCm 6.3)
            h.hipSetDevice(i)
            fr, tot = ctypes.c_size_t(), ctypes.c_size_t()
            h.hipMemGetInfo(ctypes.byref(fr), ctypes.byref(tot))
            gfx = os.environ.get("KINDI_HIP_ARCH") or _gfx_from_override() or _agent_gfx(i)
            out.append((i, name.value.decode(errors="replace"), ma.value * 10 + mi.value, fr.value >> 20,
                        tot.value >> 20, gfx))
    finally:
        h.hipSetDevice(cur.value)
    return out


def _hip_include():
    """the HIP headers for the host part: $ROCM_PATH/include, else the copy that ships with PyTorch's ROCm build (its
    Triton package: triton/backends/amd/include), so a machine with only the PyTorch wheel (no system ROCm) builds it"""
    inc = os.path.join(_rocm(), "include")
    if os.path.exists(os.path.join(inc, "hip", "hip_runtime_api.h")):
        return inc
    try:
        import triton
        t = os.path.join(os.path.dirname(triton.__file__), "backends", "amd", "include")
        if os.path.exists(os.path.join(t, "hip", "hip_runtime_api.h")):
            return t
    except Exception:  # noqa: BLE001
        pass
    return inc


def host_flags():
    """gcc flags for the host part on HIP (inkling2_hip_host.h): the headers of $ROCM_PATH and the same
    libamdhip64 as this process"""
    d = os.path.dirname(os.path.realpath(hip_lib_path()))
    lib = os.path.basename(hip_lib_path())
    return (["-DIK_HIP_HOST", "-D__HIP_PLATFORM_AMD__", "-I" + _hip_include()],
            ["-L" + d, "-Wl,-rpath," + d, "-l:" + lib, "-ldl", "-lm"])


def compile_code_object(src, tbl, gfx):
    """hipRTC: inkling2_gpu.cu's device part for gfx, as the AMD code object (stands in for the PTX)"""
    path = _loaded("libhiprtc") or os.path.join(os.path.dirname(os.path.realpath(hip_lib_path())), "libhiprtc.so")
    if not os.path.exists(path):
        path = os.path.join(_rocm(), "lib", "libhiprtc.so")
    rtc = ctypes.CDLL(path)
    prog = ctypes.c_void_p()
    rc = rtc.hiprtcCreateProgram(ctypes.byref(prog), ctypes.c_char_p(src), b"inkling2_gpu.cu", 1,
                                 (ctypes.c_char_p * 1)(tbl), (ctypes.c_char_p * 1)(b"inkling2_iq2_tables.h"))
    if rc:
        raise RuntimeError("hiprtcCreateProgram failed (%d)" % rc)
    try:
        opts = [("--offload-arch=" + gfx).encode(), b"-O3", b"-std=c++14"]
        rc = rtc.hiprtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
        n = ctypes.c_size_t()
        rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(n))
        log = ctypes.create_string_buffer(n.value + 1)
        rtc.hiprtcGetProgramLog(prog, log)
        if rc:
            raise RuntimeError("hipRTC compile failed for %s (%d):\n%s" % (gfx, rc, log.value.decode(errors="replace")))
        rtc.hiprtcGetCodeSize(prog, ctypes.byref(n))
        code = ctypes.create_string_buffer(n.value)
        if rtc.hiprtcGetCode(prog, code):
            raise RuntimeError("hiprtcGetCode failed")
        return code.raw
    finally:
        rtc.hiprtcDestroyProgram(ctypes.byref(prog))
