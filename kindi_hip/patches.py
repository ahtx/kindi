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
        _default("KINDI_G5_DUAL", "0")
        _default("KINDI_TC_DUAL", "0")

    # Avoid slow blocking-sync wakeup overhead on RDNA2 (matches Linux gfx1030 / gfx1151 behavior)
    if info.profile.family in ("rdna2", "rdna3", "rdna4") or sys.platform == "win32":
        _default("KINDI_BLOCKING_SYNC", "0")

    # Disable CUDA-only mma.sync tensor-core paths; enable dp4a SIMT path on Nanbeige/Llama
    _default("KINDI_LT_TC", "0")
    _default("KINDI_NBQ_SIMT", "1")
    _default("KINDI_G5_FUSED", "1")
    _default("KINDI_G5_AB", "1")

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


_PATCHERS = {
    "kindi.engine": _patch_engine,
    "kindi.spec": _patch_spec,
    "kindi.sched": _patch_sched,
    "kindi.vram": _patch_vram,
    "kindi.vramguard": _patch_vram,
    "kindi.cards": _patch_cards,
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
