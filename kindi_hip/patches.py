"""kindi_hip.patches — Non-invasive, in-memory runtime tuning & Windows/ROCm patches for Kindi 0.9.6.

Applies ZERO edits to any file inside `kindi/`. Instead, after `install_cupy_shim()`, this module:
  1. Sets safe discrete-VRAM environment defaults (`KINDI_G5_DUAL=0`, `KINDI_TC_DUAL=0` — prevents
     2x ~11.2 GB weight copy OOM on Bonsai 27B on 12 GB RX 6700 XT), `KINDI_HIP_LIB`,
     `KINDI_BLOCKING_SYNC=0`, `KINDI_LT_TC=0`, `KINDI_NBQ_SIMT=1`, and for `gfx803` (`KINDI_DP4A=0`,
     `KINDI_P100_FP16_PROMPT=0`).
  2. Installs a lightweight `sys.meta_path` / post-import hook that patches Kindi modules as they
     load:
       - `kindi.engine`: adds `gfx1031`..`gfx1036` to `PLAN_SMALL_HIP`.
       - `kindi.spec`:   replaces `Replay` (and `Graph` when `KINDI_TC_GRAPHS!=1`) with `FastReplay`
                         backed by `hip_replay.c` (~7–10x lower dispatch latency per token).
       - `kindi.sched`:  avoids blocking-sync flag on `gfx1031` (`100301`) and Windows WDDM.
       - `kindi.vramguard` / `kindi.vram`: replaces `nvidia-smi` queries with HIP `memGetInfo`.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List

from .replay import make_fast_replay_class
from .rocm import DeviceInfo, get_runtime

_APPLIED_MODULES = set()


def configure_environment(info: DeviceInfo) -> Dict[str, str]:
    """Set safe, fast discrete-AMD default environment variables (user overrides always win)."""
    applied: Dict[str, str] = {}

    def _default(key: str, val: str) -> None:
        if key not in os.environ:
            os.environ[key] = val
            applied[key] = val

    rt = get_runtime()

    # Windows: make sure ROCm DLLs (amdhip64*.dll, rocblas.dll, etc.) are resolved from
    # the ROCm folder, NOT from C:\Windows\System32 which may contain a different HIP runtime.
    if sys.platform == "win32":
        # Prevent kindi.engine._no_thp() from calling ctypes.CDLL(None).prctl() at import time.
        # prctl is Linux-only; on Windows this crashes the process.
        _default("KINDI_THP", "1")

        # Add ROCm bin to DLL search path FIRST so amdhip64.dll resolves to the ROCm copy.
        rocm_bin = os.path.dirname(rt.paths.hip_lib) if rt.paths.hip_lib else None
        dll_dirs = []
        if rocm_bin and os.path.isdir(rocm_bin):
            dll_dirs.append(rocm_bin)
        # MinGW runtime DLLs needed by compiled CPU expert DLLs (libwinpthread-1.dll etc.)
        for mingw_bin in ("C:\\Strawberry\\c\\bin", "C:\\msys64\\mingw64\\bin",
                          os.environ.get("KINDI_MINGW_BIN", "")):
            if mingw_bin and os.path.isdir(mingw_bin):
                dll_dirs.append(mingw_bin)
                break
        for d in dll_dirs:
            try:
                os.add_dll_directory(d)
            except (AttributeError, OSError):
                pass
            if d not in os.environ.get("PATH", ""):
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
                applied.setdefault("PATH_prepend", d)

        # Python on Windows lacks sched_getaffinity/sched_setaffinity used by kindi CPU pool.
        if not hasattr(os, "sched_getaffinity"):
            os.sched_getaffinity = lambda pid=0: set(range(os.cpu_count() or 1))
        if not hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity = lambda pid, mask: None

    if rt.paths.hip_lib:
        _default("KINDI_HIP_LIB", rt.paths.hip_lib)
    if rt.paths.tensile_dir:
        _default("ROCBLAS_TENSILE_LIBPATH", rt.paths.tensile_dir)

    # CRITICAL: hipBLASLt has NO gfx103x/gfx803 kernels; leaving it enabled causes internal errors
    # or ~1 ms/call uncached empty heuristic rescans in rocBLAS (ROCm/rocm-libraries#17011).
    if info.profile.family in ("rdna2", "rdna1", "polaris", "vega"):
        _default("ROCBLAS_USE_HIPBLASLT", "0")

    # CRITICAL: On discrete GPUs (12 GB RX 6700 XT, 8 GB RX 580), Kindi's HIP defaults assume
    # unified APU memory and keep TWO copies of repacked 5-trit / TC weights (~11.2 GB on 27B!).
    if not info.is_integrated:
        _default("KINDI_TC_DUAL", "0")

    # Avoid slow blocking-sync wakeup overhead on RDNA2 (matches Linux gfx1030 / gfx1151 behavior)
    if info.profile.family in ("rdna2", "rdna3", "rdna4") or sys.platform == "win32":
        _default("KINDI_BLOCKING_SYNC", "0")

    # Disable CUDA-only mma.sync tensor-core paths; enable dp4a SIMT path on Nanbeige/Llama
    _default("KINDI_LT_TC", "0")
    _default("KINDI_NBQ_SIMT", "1")
    _default("KINDI_G5_FUSED", "1")
    _default("KINDI_G5_AB", "1")

    # MTP drafting settings for this class of card: Prism's speculative.md recommends
    # --spec-draft-n-max 3 / --spec-draft-p-min 0.1 on CUDA/ROCm (measured 1.5-1.8x decode
    # there). The engine's own defaults were tuned on a 3060 (k=2, p_min=0.5); the ROCm
    # numbers are the documented starting point, and KINDI_FN_DRAFT_K / KINDI_MTP_PMIN
    # still win if set explicitly.
    _default("KINDI_FN_DRAFT_K", "3")
    _default("KINDI_MTP_PMIN", "0.1")

    # Architecture-specific guards
    if info.profile.has_sdot4 or info.profile.has_sudot4:
        _default("KINDI_DP4A", "1")
    else:
        # gfx803 (RX 580 Polaris), gfx900, gfx1010 have NO int8 dot4 instruction
        _default("KINDI_DP4A", "0")

    if not info.profile.has_fp16_fast:
        # Polaris gfx803 has 1:1 FP16/FP32 throughput (no 2x FP16 speed gain)
        _default("KINDI_P100_FP16_PROMPT", "0")

    if info.gcn_arch and info.gcn_arch != "unknown":
        _default("KINDI_HIP_ARCH", info.gcn_arch)

    # Engine compute-capability gates. `torch.cuda.get_device_capability()` reports the ROCm
    # (major, minor) for the device, so gfx1031 shows up as (10, 3) and the qwen4exp engine's
    # `sm80` test turns on its "tensor core" expert/prompt paths (`KINDI_QXG_TCX`, `KINDI_QX_DN=64`)
    # even though RDNA2 has no WMMA/MFMA. The transpiler then compiles the mma.sync guards out for
    # this arch, so those kernels run with the matrix instructions disabled and the logits are
    # wrong (measured: tcx=1 top tokens [213613, 86196, ...] vs tcx=0 [11751, 264, ...] on the
    # same prompt/weights). Force the SIMT/dp4a path for architectures without WMMA.
    arch = (info.gcn_arch or "").lower()
    if arch.startswith(("gfx8", "gfx9", "gfx10")):
        _default("KINDI_QXG_TCX", "0")
        # KINDI_QX_DN is deliberately NOT forced here. The engine sets 256 for
        # the K-quant path (row_dot256_kq) and 64 otherwise; the old shim's 32
        # sent Q4_K/Q5_K down projections through row_dot, whose codes4 has no
        # K-quant case and decodes them as Q2_0 (one expert measured 0.87 rel.
        # error against 0.017, silently). Let the engine answer from the types
        # it loaded.
        _default("KINDI_QXG_STREAM", os.environ.get("KINDI_QXG_STREAM", "auto"))
        # the streamed prompt path needs the tensor-core tiles; keep it off unless asked for
        _default("KINDI_QXG_PIN", "0")

    return applied


def _patch_engine(mod) -> None:
    if hasattr(mod, "PLAN_SMALL_HIP"):
        cur = tuple(mod.PLAN_SMALL_HIP)
        extra = ("gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036")
        mod.PLAN_SMALL_HIP = tuple(dict.fromkeys(cur + extra))


def _patch_spec(mod) -> None:
    if os.environ.get("KINDI_HIP_FAST_REPLAY", "1") == "0":
        return
    get_drv = getattr(mod, "_gdrv", None)
    tmax = int(getattr(mod, "TMAX", 8))
    if get_drv is None:
        return
    fast_cls = make_fast_replay_class(get_drv, tmax)
    old_replay = getattr(mod, "Replay", None)
    mod.Replay = fast_cls
    if os.environ.get("KINDI_TC_GRAPHS", "0") != "1" and getattr(mod, "Graph", None) is old_replay:
        mod.Graph = fast_cls


def _patch_sched(mod) -> None:
    # Ensure sched.py never fails looking for /sys/class/kfd on Windows and skips blocking sync for gfx1031
    if hasattr(mod, "_spin_only"):
        orig = mod._spin_only

        def _hip_spin_only(*args, **kwargs):
            try:
                info = get_runtime().query_device(0)
                if info.profile.kfd_gfx_target in (100300, 100301, 100302, 110501, 110502):
                    return True
            except Exception:
                pass
            return orig(*args, **kwargs)

        mod._spin_only = _hip_spin_only


def _patch_vram(mod) -> None:
    """Replace nvidia-smi polling in kindi.vram / kindi.vramguard with direct HIP memGetInfo."""

    def _hip_free_mib(dev: int = 0) -> float:
        free_b, _ = get_runtime().mem_get_info(dev)
        return free_b / (1024.0 * 1024.0)

    def _hip_used_mib(dev: int = 0) -> float:
        free_b, total_b = get_runtime().mem_get_info(dev)
        return (total_b - free_b) / (1024.0 * 1024.0)

    def _hip_total_mib(dev: int = 0) -> float:
        _, total_b = get_runtime().mem_get_info(dev)
        return total_b / (1024.0 * 1024.0)

    if hasattr(mod, "smi_used_mib"):
        mod.smi_used_mib = lambda card=0: _hip_used_mib(int(card))
    if hasattr(mod, "smi_free_mib"):
        mod.smi_free_mib = lambda card=0: _hip_free_mib(int(card))
    if hasattr(mod, "smi_total_mib"):
        mod.smi_total_mib = lambda card=0: _hip_total_mib(int(card))
    if hasattr(mod, "query_cards"):
        def _hip_query_cards():
            rt = get_runtime()
            out = []
            for i in range(rt.device_count()):
                inf = rt.query_device(i)
                used = (inf.total_global_mem - inf.free_mem) // (1024 * 1024)
                tot = inf.total_global_mem // (1024 * 1024)
                out.append((i, inf.name, int(used), int(tot)))
            return out
        mod.query_cards = _hip_query_cards


def _patch_cards(mod) -> None:
    """Provide HIP-backed GPU discovery on Windows where /sys/class/kfd & nvidia-smi don't exist."""
    if hasattr(mod, "amd_arch"):
        orig = mod.amd_arch

        def _hip_amd_arch(card: int = 0):
            try:
                return get_runtime().query_device(int(card)).gcn_arch
            except Exception:
                return orig(card)

        mod.amd_arch = _hip_amd_arch


def _patch_qx_gpu(mod) -> None:
    """Replace nvcuda.dll + NVRTC with HIP + hipRTC via HipDriverShim."""
    from .qx_bridge import HipDriverShim, compile_qx_source
    from .rocm import get_runtime
    import os, ctypes

    shim = HipDriverShim(get_runtime())

    # Make ctypes.CDLL return HIP shim when nvcuda is requested
    _real_CDLL = ctypes.CDLL
    def _cdll_hook(name, *a, **kw):
        n = str(name).lower()
        if "nvcuda" in n or "libcuda.so" in n:
            return shim
        return _real_CDLL(name, *a, **kw)
    ctypes.CDLL = _cdll_hook

    if not hasattr(mod, "Kernels"):
        return

    # Patch init to use shim instead of nvcuda/nvrtc
    orig_init = mod.Kernels.__init__
    def patched_init(self, arch=None):
        # Bypass nvcuda.dll/nvrtc loading; use HIP shim
        self.cu = shim
        self._chk = lambda rc, name: (_ for _ in ()).throw(RuntimeError(f"{name} failed: {rc}")) if rc != 0 else None
        self._chk(self.cu.cuInit(0), "cuInit")
        self.nvrtcs = [(None, (0, 0), None)]
        self.nvrtc_path = None
        self.nvrtc_version = (0, 0)
        self.nvrtc = None
        self.arch = arch
        self.ptx = {}
        self.mod = {}
        self._hip_modules = {}
        # copy any class-level config attributes that _compile expects
        for attr in ('D8RW','FS_GL','IDENSE'):
            if not hasattr(self, attr):
                # defaults; real values may be set by subclass/engine
                setattr(self, attr, 0)
    mod.Kernels.__init__ = patched_init

    # hipRTC compiles the module (the qx_gpu.cu sources plus the headers); _build/_load keep their CUDA
    # signatures as no-ops, as the HIP path never produces PTX
    def patched_compile(self, arch):
        if arch in self.ptx:
            return self.ptx[arch]
        HERE = os.path.dirname(os.path.abspath(mod.__file__))
        src = open(os.path.join(HERE, "qx_gpu.cu"), encoding="utf-8").read()
        hdr = open(os.path.join(HERE, "nbq_grids.h"), encoding="utf-8").read()
        mah = open(os.path.join(HERE, "moeaccel.cuh"), encoding="utf-8").read()
        opts = [
            "-DXG_RW=%d" % getattr(self, "D8RW", 0),
            "-DXG_DV8Q=%d" % int(os.environ.get("KINDI_QXG_DV8Q", "1")),
            "-DXG_XTMINB=%d" % int(os.environ.get("KINDI_QXG_XTMINB", "1")),
            "-DXG_DV8MINB=%d" % int(os.environ.get("KINDI_QXG_DV8MINB", "1")),
            "-DXG_D8MINB=%d" % int(os.environ.get("KINDI_QXG_D8MINB", "3")),
            "-DXG_GL=%d" % getattr(self, "FS_GL", 1),
            "-DXG_I2F=%d" % int(os.environ.get("KINDI_QXG_I2F", "1")),
            "-DXG_D8TMINB=%d" % int(os.environ.get("KINDI_QXG_D8TMINB", "3")),
            "-DXG_ROUTER2=%d" % int(os.environ.get("KINDI_QXG_ROUTER2", "1")),
            "-DXG_Q6T=%d" % int(os.environ.get("KINDI_QXG_Q6T", "1")),
            "-DXG_KQ5=%d" % int(os.environ.get("KINDI_QXG_KQ5", "3")),
            "-DXG_IDENSE=%d" % int(getattr(self, "IDENSE", 0)),
        ]
        headers = {"nbq_grids.h": hdr, "moeaccel.cuh": mah}
        hip_mod, _ = compile_qx_source(src, "qx_gpu.cu", dev=0, options=tuple(opts), headers=headers)
        self._hip_modules = getattr(self, "_hip_modules", {})
        self._hip_modules[0] = hip_mod
        self.ptx[arch] = b"HIP_MODULE_LOADED"
        return self.ptx[arch]

    def patched_build(self, cu, arch, major, minor):
        return ctypes.c_void_p(1)

    def patched_load(self, cu, mod_, ptx, major):
        return None

    mod.Kernels._compile = patched_compile
    mod.Kernels._build = patched_build
    mod.Kernels._load = patched_load

    # _ctx binds the kernels of the hipRTC module (one per device) and the xg_p global when the module has it
    def patched_ctx(self, dev):
        cu = self.cu
        d = ctypes.c_int()
        self._chk(cu.cuDeviceGet(ctypes.byref(d), dev), "cuDeviceGet")
        ctx = ctypes.c_void_p()
        if dev not in self.mod:
            self._chk(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), d), "cuDevicePrimaryCtxRetain")
            self._chk(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
            ma, mi = ctypes.c_int(), ctypes.c_int()
            cu.cuDeviceGetAttribute(ctypes.byref(ma), 75, d)
            cu.cuDeviceGetAttribute(ctypes.byref(mi), 76, d)
            arch = self.arch or "compute_%d%d" % (ma.value, mi.value)
            hip_mod = self._hip_modules.get(0)
            if hip_mod is None:
                self._compile(arch)
                hip_mod = self._hip_modules.get(0)
            fns = {}
            for k in mod.KERNELS:
                f = ctypes.c_void_p()
                self._chk(cu.cuModuleGetFunction(ctypes.byref(f), hip_mod, k.encode()), "cuModuleGetFunction " + k)
                fns[k] = f
            g = ctypes.c_void_p()
            n = ctypes.c_size_t()
            rc = cu.cuModuleGetGlobal_v2(ctypes.byref(g), ctypes.byref(n), hip_mod, b"xg_p")
            if rc != 0:
                g = ctypes.c_void_p()
            self.mod[dev] = (ctx, fns, g.value)
        else:
            self._chk(cu.cuCtxSetCurrent(self.mod[dev][0]), "cuCtxSetCurrent")
        return self.mod[dev][1]

    mod.Kernels._ctx = patched_ctx


_PATCHERS = {
    "kindi.engine": _patch_engine,
    "kindi.spec": _patch_spec,
    "kindi.sched": _patch_sched,
    "kindi.vram": _patch_vram,
    "kindi.vramguard": _patch_vram,
    "kindi.cards": _patch_cards,
    "kindi.qx_gpu": _patch_qx_gpu,
}


class _PostImportHook:
    """Wraps module execution to apply in-memory patches the moment a target `kindi.*` loads."""

    def __init__(self):
        self._busy = set()

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname not in _PATCHERS or fullname in self._busy or fullname in _APPLIED_MODULES:
            return None
        self._busy.add(fullname)
        try:
            import importlib.util
            spec = None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    break
            if spec is None or spec.loader is None:
                return None
            orig_loader = spec.loader
            patcher = _PATCHERS[fullname]

            class _WrappedLoader:
                def create_module(self, s):
                    if hasattr(orig_loader, "create_module"):
                        return orig_loader.create_module(s)
                    return None

                def exec_module(self, module):
                    orig_loader.exec_module(module)
                    if fullname not in _APPLIED_MODULES:
                        _APPLIED_MODULES.add(fullname)
                        patcher(module)

            spec.loader = _WrappedLoader()  # type: ignore[assignment]
            return spec
        finally:
            self._busy.discard(fullname)


def install_runtime_patches() -> List[str]:
    """Install post-import patch hook and patch any already-imported `kindi.*` modules."""
    patched: List[str] = []
    if not any(isinstance(f, _PostImportHook) for f in sys.meta_path):
        sys.meta_path.insert(0, _PostImportHook())  # type: ignore[arg-type]
    for name, fn in _PATCHERS.items():
        if name in sys.modules and name not in _APPLIED_MODULES:
            _APPLIED_MODULES.add(name)
            fn(sys.modules[name])
            patched.append(name)
    return patched
