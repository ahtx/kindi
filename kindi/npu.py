"""Optional RK3588 NPU GEMMs for the Bonsai CPU engine's prompt reading (kindi/kcpu_npu.c).

Nothing from Rockchip ships with Kindi: kcpu_npu.c dlopen()s the user's own librknnrt.so (installed by the board
vendor's image, e.g. /usr/lib/librknnrt.so on Orange Pi and Radxa images). KINDI_NPU=0 turns this off, 1 requires
it (an error when the runtime is missing); the default uses it on AArch64 Linux when the runtime loads.

The matrices are put on the NPU largest first while they fit the budget: KINDI_NPU_MB, else MemAvailable minus
1.5 GB after the CPU weights are loaded (the int8 copies live in DMA memory taken from system RAM). The output head
stays on the CPU (prompt reading computes it for the last token only). Writing (one token at a time) stays on the CPU.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only."""
import ctypes
import hashlib
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESERVE_MB = 1536


def wanted():
    """None: off; "auto" or "require" """
    v = os.environ.get("KINDI_NPU", "auto").strip().lower()
    if v in ("0", "off", "no", "false"):
        return None
    if not sys.platform.startswith("linux") or platform.machine().lower() not in ("aarch64", "arm64"):
        if v in ("1", "on", "require"):
            raise SystemExit("kindi: KINDI_NPU=1 needs an AArch64 Linux board with Rockchip's librknnrt.so")
        return None
    return "require" if v in ("1", "on", "require") else "auto"


def _lib(log):
    src = os.path.join(HERE, "kcpu_npu.c")
    cache = os.environ.get("KINDI_CPU_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "kindi")
    os.makedirs(cache, exist_ok=True)
    flags = ["-O3", "-mcpu=native", "-fopenmp", "-shared", "-fPIC"]
    with open(src, "rb") as f:
        key = hashlib.sha256(f.read() + " ".join(flags).encode()).hexdigest()[:16]
    so = os.path.join(cache, "libkcnpu-%s.so" % key)
    cmd = ["gcc"] + flags + ["-o", so, src, "-ldl", "-lpthread", "-lm"]
    if not os.path.exists(so):
        log("kindi: building the NPU bridge with %s" % " ".join(cmd))
        subprocess.check_call(cmd)
    L = ctypes.CDLL(so)
    L.npu_error.restype = ctypes.c_char_p
    L.npu_resident.restype = ctypes.c_longlong
    L.npu_open.argtypes = [ctypes.c_char_p]
    L.npu_add.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    L.npu_set_cpus.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    return L


def kv_changed():
    """the K/V cache was cleared or restored: the NPU's converted K/V tiles are stale"""
    L = getattr(attach, "lib", None)
    if L is not None:
        L.npu_attn_reset()


def mem_available_mb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


def attach(kc_lib, arrays, skip=(), log=print):
    """Put matrices on the NPU. arrays: {name: (W q2 codes, S scales)}. Returns {name: npu id + 1} (empty: none),
    and points kcpu's batched GEMM at npu_gemm."""
    mode = wanted()
    if not mode:
        return {}
    log = log or (lambda *a: None)
    L = _lib(log)
    if L.npu_open(os.environ.get("KINDI_NPU_LIB", "").encode() or None):
        msg = "kindi: no NPU runtime (%s); prompt reading stays on the CPU" % L.npu_error().decode("utf-8", "replace")
        if mode == "require":
            raise SystemExit(msg)
        log(msg)
        return {}
    from .cores import big_cpus, _allowed
    cpus = big_cpus(_allowed())
    L.npu_set_cpus(len(cpus), (ctypes.c_int * len(cpus))(*cpus))
    budget = int(os.environ.get("KINDI_NPU_MB", "0")) or (mem_available_mb() - RESERVE_MB)
    t0 = time.time()
    ids, used, left = {}, 0, []
    names = sorted((n for n in arrays if n not in skip), key=lambda n: -arrays[n][0].size)
    for n in names:
        W, S = arrays[n]
        R, C = W.shape[0] * 8, S.shape[1] * 128
        mb = R * C / 1048576.0
        if used + mb > budget or R % 32 or C % 32:
            left.append(n)
            continue
        rc = L.npu_add(len(ids), W.ctypes.data, S.ctypes.data, R, C)
        if rc:
            log("kindi: NPU could not take %s (%s)" % (n, L.npu_error().decode("utf-8", "replace")))
            left.append(n)
            continue
        ids[n] = len(ids) + 1
        used += mb
    kc_lib.kc_set_npu.argtypes = [ctypes.c_void_p]
    kc_lib.kc_set_npu(ctypes.cast(L.npu_gemm, ctypes.c_void_p).value)
    if os.environ.get("KINDI_NPU_ATTN", "1") != "0":     # prompt attention (fp16 QK^T and PV) on the NPU too
        kc_lib.kc_set_npu_attn.argtypes = [ctypes.c_void_p]
        kc_lib.kc_set_npu_attn(ctypes.cast(L.npu_attn, ctypes.c_void_p).value)
    attach.lib = L
    L.npu_attn_reset()
    log("kindi-cpu: NPU holds %d of %d matrices (%.0f MB int8, budget %d MB, %.1fs)%s" % (
        len(ids), len(names), used, budget, time.time() - t0, "; on the CPU: %d" % len(left) if left else ""))
    return ids
