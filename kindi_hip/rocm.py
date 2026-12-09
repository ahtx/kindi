"""kindi_hip.rocm â€” Zero-CuPy ROCm/HIP discovery and ABI-stable ctypes bindings (Windows + Linux).

Supports:
  - Windows native ROCm (C:\\Rocm10\\bin, ROCM_PATH, HIP_PATH, C:\\Program Files\\AMD\\ROCm\\*, PATH)
    across HIP 5.7 (gfx803 Polaris), HIP 6.x (amdhip64_6.dll), HIP 7.x (amdhip64_7.dll),
    and ROCm 10.x / TheRock.
  - Linux native ROCm (/opt/rocm, ROCM_PATH, system lib dirs: libamdhip64.so{.7,.6,}).

Uses ABI-stable `hipDeviceGetAttribute` + `hipDeviceGetName` + `hipDeviceTotalMem` +
`hipDeviceGetPCIBusId` + `hipMemGetInfo` for core numeric properties, avoiding struct-layout
breakage across ROCm major versions. Extracts `gcnArchName` via `hipGetDevicePropertiesR0600`
(ROCm 6+/7+/10+) with safe raw-buffer `gfx[0-9a-f]+` fallback, `hipGetDeviceProperties` fallback
(HIP 5.7 / gfx803), `hipInfo.exe` fallback, and `KINDI_HIP_ARCH` explicit override.
"""
from __future__ import annotations

import ctypes
import glob
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

IS_WIN = sys.platform == "win32"

# --------------------------------------------------------------------------- Verified HIP constants
# Verified against upstream ROCm hip_runtime_api.h (hipDeviceAttribute_t enum).
HIP_SUCCESS = 0
HIP_ERROR_OUT_OF_MEMORY = 2
HIP_ERROR_NOT_READY = 600
HIP_ERROR_NOT_SUPPORTED = 801

HIP_MEMCPY_HOST_TO_HOST = 0
HIP_MEMCPY_HOST_TO_DEVICE = 1
HIP_MEMCPY_DEVICE_TO_HOST = 2
HIP_MEMCPY_DEVICE_TO_DEVICE = 3
HIP_MEMCPY_DEFAULT = 4

HIP_HOST_MALLOC_DEFAULT = 0x0
HIP_HOST_MALLOC_PORTABLE = 0x1
HIP_HOST_MALLOC_MAPPED = 0x2
HIP_HOST_MALLOC_WRITE_COMBINED = 0x4
HIP_HOST_MALLOC_COHERENT = 0x40000000
HIP_HOST_MALLOC_NON_COHERENT = 0x80000000

HIP_STREAM_DEFAULT = 0x0
HIP_STREAM_NON_BLOCKING = 0x1

HIP_EVENT_DEFAULT = 0x0
HIP_EVENT_BLOCKING_SYNC = 0x1
HIP_EVENT_DISABLE_TIMING = 0x2

HIP_DEVICE_SCHEDULE_AUTO = 0x0
HIP_DEVICE_SCHEDULE_SPIN = 0x1
HIP_DEVICE_SCHEDULE_YIELD = 0x2
HIP_DEVICE_SCHEDULE_BLOCKING_SYNC = 0x4

HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8

# enum hipDeviceAttribute_t (exact 0-based indices from ROCm HIP 7.16 hip_runtime_api.h)
HIP_ATTR_ASYNC_ENGINE_COUNT = 2
HIP_ATTR_CAN_MAP_HOST_MEMORY = 3
HIP_ATTR_CAN_USE_HOST_PTR_FOR_REG_MEM = 4
HIP_ATTR_CLOCK_RATE = 5
HIP_ATTR_CONCURRENT_KERNELS = 8
HIP_ATTR_COOPERATIVE_LAUNCH = 10
HIP_ATTR_HOST_NATIVE_ATOMIC_SUPPORTED = 15
HIP_ATTR_INTEGRATED = 16
HIP_ATTR_L2_CACHE_SIZE = 19
HIP_ATTR_COMPUTE_CAPABILITY_MAJOR = 23
HIP_ATTR_MAX_BLOCKS_PER_MP = 25
HIP_ATTR_MAX_THREADS_PER_BLOCK = 56
HIP_ATTR_MAX_THREADS_PER_MP = 57
HIP_ATTR_MEMORY_BUS_WIDTH = 59
HIP_ATTR_MEMORY_CLOCK_RATE = 60
HIP_ATTR_COMPUTE_CAPABILITY_MINOR = 61
HIP_ATTR_MULTIPROCESSOR_COUNT = 63
HIP_ATTR_PCI_BUS_ID = 67
HIP_ATTR_PCI_DEVICE_ID = 68
HIP_ATTR_PCI_DOMAIN_ID = 69
HIP_ATTR_MAX_REGISTERS_PER_BLOCK = 71
HIP_ATTR_MAX_REGISTERS_PER_MP = 72
HIP_ATTR_MAX_SHARED_MEM_PER_BLOCK = 74
HIP_ATTR_SHARED_MEM_PER_BLOCK_OPTIN = 75
HIP_ATTR_SHARED_MEM_PER_MP = 76
HIP_ATTR_TOTAL_GLOBAL_MEM = 84
HIP_ATTR_UNIFIED_ADDRESSING = 85
HIP_ATTR_WARP_SIZE = 87
HIP_ATTR_MEMORY_POOLS_SUPPORTED = 88
HIP_ATTR_VMM_SUPPORTED = 89
HIP_ATTR_HOST_REGISTER_SUPPORTED = 90
# AMD-specific attributes (hipDeviceAttributeAmdSpecificBegin = 10000)
HIP_ATTR_CLOCK_INSTRUCTION_RATE = 10000
HIP_ATTR_MAX_SHARED_MEM_PER_MP_AMD = 10002
HIP_ATTR_IS_LARGE_BAR = 10011
HIP_ATTR_ASIC_REVISION = 10012
HIP_ATTR_PHYSICAL_MP_COUNT = 10015
HIP_ATTR_WALL_CLOCK_RATE = 10017
HIP_ATTR_MAX_AVAILABLE_VGPRS_PER_THREAD = 10019

# rocBLAS / hipBLAS v1 enums (frozen since rocBLAS 0.8; differ from cuBLAS!)
ROCBLAS_OP_N = 111
ROCBLAS_OP_T = 112
ROCBLAS_OP_C = 113
ROCBLAS_DATATYPE_F16_R = 150
ROCBLAS_DATATYPE_F32_R = 151
ROCBLAS_DATATYPE_F64_R = 152
ROCBLAS_DATATYPE_I8_R = 160
ROCBLAS_DATATYPE_U8_R = 161
ROCBLAS_DATATYPE_I32_R = 162
ROCBLAS_GEMM_ALGO_STANDARD = 0

HIPBLAS_OP_N = 111
HIPBLAS_OP_T = 112
HIPBLAS_OP_C = 113
HIPBLAS_R_16F = 150
HIPBLAS_R_32F = 151
HIPBLAS_R_64F = 152
HIPBLAS_R_8I = 160
HIPBLAS_R_8U = 161
HIPBLAS_R_32I = 162
HIPBLAS_GEMM_DEFAULT = 160
# hipBLAS v2 hipDataType / hipblasComputeType_t
HIP_R_32F = 0
HIP_R_16F = 2
HIPBLAS_COMPUTE_16F = 0
HIPBLAS_COMPUTE_32F = 2

# Architecture -> LLVM generic target prefix & Linux HSA sibling used by Tensile libraries
_GENERIC_ISA_MAP = {
    "gfx101": "gfx10-1-generic",
    "gfx103": "gfx10-3-generic",
    "gfx110": "gfx11-generic",
    "gfx115": "gfx11-generic",
    "gfx120": "gfx12-generic",
}
_SIBLING_ISA_MAP = {
    "gfx1031": ("gfx1030", "10.3.0"),
    "gfx1032": ("gfx1030", "10.3.0"),
    "gfx1034": ("gfx1030", "10.3.0"),
    "gfx1035": ("gfx1030", "10.3.0"),
    "gfx1036": ("gfx1030", "10.3.0"),
    "gfx1102": ("gfx1100", "11.0.0"),
}

_GFX_RE = re.compile(rb"(gfx[0-9a-fA-F]{3,4}(?::[a-zA-Z0-9_+-]+)*)")
_DLL_DIR_HANDLES: List[object] = []


class HipError(RuntimeError):
    """Raised when a HIP runtime, driver, hipRTC, or hipBLAS call fails."""

    def __init__(self, code: int, call: str, detail: str = ""):
        self.code = int(code)
        self.call = call
        msg = f"{call} failed with error {code}"
        if detail:
            msg += f" ({detail})"
        super().__init__(msg)


@dataclass
class ArchProfile:
    """Instruction-set and microarchitecture capabilities derived from gcnArchName."""

    gcn_arch: str  # base arch without target features, e.g. "gfx1031" or "gfx803"
    full_arch: str  # raw gcnArchName, e.g. "gfx1031" or "gfx1031:xnack-"
    family: str  # "rdna2", "rdna3", "rdna4", "rdna1", "polaris", "vega", "cdna", "unknown"
    wave_size: int
    has_sdot4: bool
    has_sudot4: bool
    has_sdot8: bool
    has_fdot2: bool
    has_wmma: bool
    has_fp16_fast: bool  # True when FP16 rate is 2x FP32
    emulated_cc: str  # conservative CUDA CC string for Kindi feature gating
    kfd_gfx_target: int  # e.g. 100301 for gfx1031, 80003 for gfx803


def classify_arch(gcn_arch_name: str, reported_warp_size: int = 0) -> ArchProfile:
    """Classify an AMD GCN/RDNA/CDNA architecture string into concrete capabilities."""
    full = (gcn_arch_name or "").strip()
    base = full.split(":", 1)[0].lower()

    # Parse gfxXXYZ -> target int similar to Linux KFD gfx_target_version
    kfd_ver = 0
    m = re.match(r"^gfx([0-9]+)([0-9a-f])([0-9a-f])$", base)
    if m:
        maj = int(m.group(1))
        min_ = int(m.group(2), 16)
        step = int(m.group(3), 16)
        kfd_ver = maj * 10000 + min_ * 100 + step

    if base.startswith("gfx103"):
        # RDNA2: RX 6700 XT (gfx1031), RX 6800/6900 (gfx1030), RX 6600 (gfx1032), etc.
        return ArchProfile(
            gcn_arch=base, full_arch=full or base, family="rdna2",
            wave_size=reported_warp_size or 32,
            has_sdot4=True, has_sudot4=False, has_sdot8=True, has_fdot2=True,
            has_wmma=False, has_fp16_fast=True, emulated_cc="61", kfd_gfx_target=kfd_ver,
        )
    if base.startswith(("gfx110", "gfx115")):
        return ArchProfile(
            gcn_arch=base, full_arch=full or base, family="rdna3",
            wave_size=reported_warp_size or 32,
            has_sdot4=False, has_sudot4=True, has_sdot8=True, has_fdot2=True,
            has_wmma=True, has_fp16_fast=True, emulated_cc="61", kfd_gfx_target=kfd_ver,
        )
    if base.startswith("gfx120"):
        return ArchProfile(
            gcn_arch=base, full_arch=full or base, family="rdna4",
            wave_size=reported_warp_size or 32,
            has_sdot4=False, has_sudot4=True, has_sdot8=True, has_fdot2=True,
            has_wmma=True, has_fp16_fast=True, emulated_cc="61", kfd_gfx_target=kfd_ver,
        )
    if base in ("gfx1011", "gfx1012"):
        return ArchProfile(
            gcn_arch=base, full_arch=full or base, family="rdna1",
            wave_size=reported_warp_size or 32,
            has_sdot4=True, has_sudot4=False, has_sdot8=False, has_fdot2=True,
            has_wmma=False, has_fp16_fast=True, emulated_cc="61", kfd_gfx_target=kfd_ver,
        )
    if base.startswith("gfx101"):
        return ArchProfile(
            gcn_arch=base, full_arch=full or base, family="rdna1",
            wave_size=reported_warp_size or 32,
            has_sdot4=False, has_sudot4=False, has_sdot8=False, has_fdot2=False,
            has_wmma=False, has_fp16_fast=True, emulated_cc="52", kfd_gfx_target=kfd_ver,
        )
    if base.startswith("gfx80"):
        # Polaris / Fiji: RX 580 / RX 570 / RX 480 (gfx803)
        return ArchProfile(
            gcn_arch=base, full_arch=full or base, family="polaris",
            wave_size=reported_warp_size or 64,
            has_sdot4=False, has_sudot4=False, has_sdot8=False, has_fdot2=False,
            has_wmma=False, has_fp16_fast=False, emulated_cc="52", kfd_gfx_target=kfd_ver,
        )
    if base == "gfx900":
        return ArchProfile(
            gcn_arch=base, full_arch=full or base, family="vega",
            wave_size=reported_warp_size or 64,
            has_sdot4=False, has_sudot4=False, has_sdot8=False, has_fdot2=False,
            has_wmma=False, has_fp16_fast=True, emulated_cc="52", kfd_gfx_target=kfd_ver,
        )
    if base in ("gfx906", "gfx908", "gfx90a", "gfx940", "gfx941", "gfx942"):
        fam = "vega" if base == "gfx906" else "cdna"
        return ArchProfile(
            gcn_arch=base, full_arch=full or base, family=fam,
            wave_size=reported_warp_size or 64,
            has_sdot4=True, has_sudot4=False, has_sdot8=False, has_fdot2=True,
            has_wmma=False, has_fp16_fast=True, emulated_cc="61", kfd_gfx_target=kfd_ver,
        )
    return ArchProfile(
        gcn_arch=base or "unknown", full_arch=full or "unknown", family="unknown",
        wave_size=reported_warp_size or 32,
        has_sdot4=False, has_sudot4=False, has_sdot8=False, has_fdot2=False,
        has_wmma=False, has_fp16_fast=False, emulated_cc="52", kfd_gfx_target=kfd_ver,
    )


@dataclass
class DeviceInfo:
    """ABI-stable GPU telemetry gathered via hipDeviceGetAttribute & safe queries."""

    index: int
    name: str
    gcn_arch_name: str
    gcn_arch: str
    major: int
    minor: int
    total_global_mem: int
    free_mem: int
    multi_processor_count: int
    physical_mp_count: int
    warp_size: int
    clock_rate_khz: int
    mem_clock_rate_khz: int
    mem_bus_width: int
    l2_cache_size: int
    max_threads_per_block: int
    max_threads_per_mp: int
    max_shared_mem_per_block: int
    shared_mem_per_mp: int
    regs_per_block: int
    is_integrated: bool
    is_large_bar: bool
    can_map_host_memory: bool
    concurrent_kernels: bool
    cooperative_launch: bool
    host_native_atomic: bool
    pci_bus_id: str
    profile: ArchProfile
    async_engine_count: int = 0
    unified_addressing: bool = False
    can_use_host_ptr_for_reg_mem: bool = False
    memory_pools_supported: bool = False
    vmm_supported: bool = False
    host_register_supported: bool = False

    def to_cupy_props(self) -> Dict[str, object]:
        """Return dict matching CuPy's getDeviceProperties() keys used across Kindi."""
        return {
            "name": self.name.encode("utf-8"),
            "major": self.major,
            "minor": self.minor,
            "multiProcessorCount": self.multi_processor_count,
            "totalGlobalMem": self.total_global_mem,
            "warpSize": self.warp_size,
            "l2CacheSize": self.l2_cache_size,
            "clockRate": self.clock_rate_khz,
            "memoryClockRate": self.mem_clock_rate_khz,
            "memoryBusWidth": self.mem_bus_width,
            "maxThreadsPerBlock": self.max_threads_per_block,
            "maxThreadsPerMultiProcessor": self.max_threads_per_mp,
            "sharedMemPerBlock": self.max_shared_mem_per_block,
            "sharedMemPerMultiprocessor": self.shared_mem_per_mp,
            "regsPerBlock": self.regs_per_block,
            "integrated": int(self.is_integrated),
            "isLargeBar": int(self.is_large_bar),
            "canMapHostMemory": int(self.can_map_host_memory),
            "concurrentKernels": int(self.concurrent_kernels),
            "cooperativeLaunch": int(self.cooperative_launch),
            "asyncEngineCount": int(self.async_engine_count),
            "unifiedAddressing": int(self.unified_addressing),
            "memoryPoolsSupported": int(self.memory_pools_supported),
            "gcnArchName": self.gcn_arch_name.encode("utf-8"),
        }


@dataclass
class TensileStatus:
    """Pre-flight check result for rocBLAS Tensile ISA library presence.

    On AMD ROCm, rocBLAS (and hipBLAS, which delegates to rocBLAS) calls `std::abort()` and kills
    the entire Python process if `TensileLibrary*<arch>*` is missing from `rocblas/library/`.
    """

    arch: str
    library_dir: Optional[str]
    exact_files: int = 0
    generic_files: int = 0
    kpack_files: int = 0
    sibling_arch: Optional[str] = None
    sibling_files: int = 0
    total_tensile_files: int = 0
    safe_to_call: bool = True
    reason: str = "no rocblas library directory checked"


@dataclass
class RocmPaths:
    """Resolved ROCm installation directory and shared library paths."""

    rocm_root: Optional[str] = None
    include_dir: Optional[str] = None
    hip_lib: Optional[str] = None
    hiprtc_lib: Optional[str] = None
    rocblas_lib: Optional[str] = None
    hipblas_lib: Optional[str] = None
    tensile_dir: Optional[str] = None
    search_dirs: List[str] = field(default_factory=list)


def _version_sort_key(path: str) -> Tuple[int, ...]:
    """Sort versioned DLL/SO filenames newest-first (e.g. hiprtc0716.dll > hiprtc0604.dll > hiprtc.dll)."""
    nums = [int(x) for x in re.findall(r"\d+", os.path.basename(path))]
    return tuple(nums) if nums else (0,)


def _find_in_dirs(dirs: List[str], patterns: List[str]) -> Optional[str]:
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for pat in patterns:
            matches = [m for m in glob.glob(os.path.join(d, pat)) if os.path.isfile(m)]
            if matches:
                matches.sort(key=_version_sort_key, reverse=True)
                return matches[0]
    return None


def _find_tensile_dir(roots: List[str], dll_paths: List[Optional[str]]) -> Optional[str]:
    """Locate rocblas/library directory containing TensileLibrary*.dat / .co / .kpack."""
    candidates: List[str] = []
    env_p = os.environ.get("ROCBLAS_TENSILE_LIBPATH", "").strip().strip('"')
    if env_p:
        candidates.append(env_p)
    for dp in dll_paths:
        if dp:
            d = os.path.dirname(os.path.abspath(dp))
            candidates.append(os.path.join(d, "rocblas", "library"))
            candidates.append(os.path.join(os.path.dirname(d), "lib", "rocblas", "library"))
    for r in roots:
        if IS_WIN:
            candidates.append(os.path.join(r, "bin", "rocblas", "library"))
            candidates.append(os.path.join(r, "lib", "rocblas", "library"))
        else:
            candidates.append(os.path.join(r, "lib", "rocblas", "library"))
            candidates.append(os.path.join(r, "lib64", "rocblas", "library"))
    for c in candidates:
        if c and os.path.isdir(c):
            return c
    return None


def check_rocblas_tensile_support(arch: str, paths: RocmPaths) -> TensileStatus:
    """Inspect rocblas/library before calling rocBLAS/hipBLAS to prevent fatal `std::abort()`.

    Note: on Linux HSA, `HSA_OVERRIDE_GFX_VERSION=10.3.0` maps `gfx1031` -> `gfx1030` inside
    rocBLAS; on Windows PAL (`ROCCLR_ENABLE_PAL=1`), `HSA_OVERRIDE_GFX_VERSION` is ignored!
    """
    base = (arch or "").split(":", 1)[0].lower()
    tdir = paths.tensile_dir or _find_tensile_dir(
        [paths.rocm_root] if paths.rocm_root else [],
        [paths.rocblas_lib, paths.hipblas_lib, paths.hip_lib],
    )
    sib_info = _SIBLING_ISA_MAP.get(base)
    sib_arch = sib_info[0] if sib_info else None
    gen_name = _GENERIC_ISA_MAP.get(base[:6]) if len(base) >= 6 else None

    if not tdir or not os.path.isdir(tdir):
        # Also look for TheRock .kpack archives next to rocblas/hip DLLs or under rocm_root
        kpacks = 0
        for p in (paths.rocblas_lib, paths.hipblas_lib, paths.rocm_root):
            if not p:
                continue
            d = p if os.path.isdir(p) else os.path.dirname(os.path.abspath(p))
            kpacks += len(glob.glob(os.path.join(d, "**", "*.kpack"), recursive=False))
        return TensileStatus(
            arch=base, library_dir=None, kpack_files=kpacks, sibling_arch=sib_arch,
            safe_to_call=True,
            reason="kpack archive present" if kpacks else "tensile dir not found (mock or embedded)",
        )

    try:
        names = [e.lower() for e in os.listdir(tdir)]
    except OSError as exc:
        return TensileStatus(arch=base, library_dir=tdir, safe_to_call=False, reason=str(exc))

    tensile_files = [n for n in names if "tensilelibrary" in n or n.endswith((".dat", ".co", ".hsaco", ".kpack"))]
    exact = sum(1 for n in tensile_files if base and base in n)
    generic = sum(1 for n in tensile_files if gen_name and gen_name in n)
    kpack = sum(1 for n in names if n.endswith(".kpack") and (not base or base in n or (gen_name and gen_name in n)))
    sibling = sum(1 for n in tensile_files if sib_arch and sib_arch in n)

    if exact > 0:
        return TensileStatus(
            arch=base, library_dir=tdir, exact_files=exact, generic_files=generic,
            kpack_files=kpack, sibling_arch=sib_arch, sibling_files=sibling,
            total_tensile_files=len(tensile_files), safe_to_call=True,
            reason=f"native {base} Tensile files ({exact})",
        )
    if generic > 0:
        return TensileStatus(
            arch=base, library_dir=tdir, exact_files=0, generic_files=generic,
            kpack_files=kpack, sibling_arch=sib_arch, sibling_files=sibling,
            total_tensile_files=len(tensile_files), safe_to_call=True,
            reason=f"generic {gen_name} Tensile files ({generic})",
        )
    if kpack > 0:
        return TensileStatus(
            arch=base, library_dir=tdir, kpack_files=kpack, sibling_arch=sib_arch,
            sibling_files=sibling, total_tensile_files=len(tensile_files), safe_to_call=True,
            reason=f"TheRock .kpack archive ({kpack})",
        )
    # Check Linux HSA override matching sibling (e.g. HSA_OVERRIDE_GFX_VERSION=10.3.0 on gfx1031)
    hsa_ovr = os.environ.get("HSA_OVERRIDE_GFX_VERSION", "").strip()
    if not IS_WIN and sib_info and sibling > 0 and hsa_ovr == sib_info[1]:
        return TensileStatus(
            arch=base, library_dir=tdir, sibling_arch=sib_arch, sibling_files=sibling,
            total_tensile_files=len(tensile_files), safe_to_call=True,
            reason=f"Linux HSA_OVERRIDE_GFX_VERSION={hsa_ovr} -> {sib_arch} ({sibling} files)",
        )
    # Check for monolithic legacy TensileLibrary.dat
    if "tensilelibrary.dat" in names:
        return TensileStatus(
            arch=base, library_dir=tdir, sibling_arch=sib_arch, sibling_files=sibling,
            total_tensile_files=len(tensile_files), safe_to_call=True,
            reason="monolithic TensileLibrary.dat present",
        )
    if len(tensile_files) > 0:
        hint = (
            f"Windows PAL ignores HSA_OVERRIDE_GFX_VERSION; use built-in HIP GEMM fallback "
            f"or install TheRock {base[:6]}X rocblas library"
            if IS_WIN
            else (
                f"set HSA_OVERRIDE_GFX_VERSION={sib_info[1]} on Linux or use built-in HIP GEMM fallback"
                if (sib_info and sibling > 0)
                else "using built-in HIP GEMM fallback"
            )
        )
        return TensileStatus(
            arch=base, library_dir=tdir, exact_files=0, generic_files=0, kpack_files=0,
            sibling_arch=sib_arch, sibling_files=sibling,
            total_tensile_files=len(tensile_files), safe_to_call=False,
            reason=f"0 {base} Tensile files in {tdir} ({len(tensile_files)} other-arch"
                   + (f", {sibling} {sib_arch}" if sibling else "")
                   + f") â€” {hint}",
        )
    return TensileStatus(
        arch=base, library_dir=tdir, sibling_arch=sib_arch,
        safe_to_call=True, reason="empty rocblas/library dir",
    )


def discover_rocm() -> RocmPaths:
    """Locate ROCm root, include dir, amdhip64, hiprtc, rocblas, and hipblas on Windows or Linux."""
    roots: List[str] = []
    for var in ("KINDI_ROCM_PATH", "ROCM_PATH", "HIP_PATH"):
        v = os.environ.get(var, "").strip().strip('"')
        if v:
            roots.append(v)
    # Also pick up versioned Windows SDK vars like HIP_PATH_101, HIP_PATH_71, HIP_PATH_64
    for var in sorted((k for k in os.environ if k.startswith("HIP_PATH_")), key=_version_sort_key, reverse=True):
        v = os.environ.get(var, "").strip().strip('"')
        if v:
            roots.append(v)

    if IS_WIN:
        # Check PATH via hipInfo.exe / amdhip64*.dll before hard-coded fallbacks
        hipinfo = shutil.which("hipInfo.exe") or shutil.which("hipconfig.exe")
        if hipinfo:
            bdir = os.path.dirname(os.path.abspath(hipinfo))
            roots.append(os.path.dirname(bdir) if os.path.basename(bdir).lower() == "bin" else bdir)
        roots.extend([r"C:\Rocm10", r"C:\ROCm", r"C:\opt\rocm"])
        pf_rocm = sorted(glob.glob(r"C:\Program Files\AMD\ROCm\*"), key=_version_sort_key, reverse=True)
        roots.extend(pf_rocm)
    else:
        hipinfo = shutil.which("hipInfo") or shutil.which("rocminfo")
        if hipinfo:
            bdir = os.path.dirname(os.path.abspath(hipinfo))
            roots.append(os.path.dirname(bdir) if os.path.basename(bdir) == "bin" else bdir)
        roots.append("/opt/rocm")
        roots.extend(sorted(glob.glob("/opt/rocm-*"), key=_version_sort_key, reverse=True))

    seen = set()
    uniq_roots: List[str] = []
    for r in roots:
        nr = os.path.normpath(r)
        if nr not in seen and os.path.isdir(nr):
            seen.add(nr)
            uniq_roots.append(nr)

    rocm_root = uniq_roots[0] if uniq_roots else None
    search_dirs: List[str] = []
    for r in uniq_roots:
        if IS_WIN:
            for sub in ("bin", "lib", ""):
                cand = os.path.join(r, sub) if sub else r
                if os.path.isdir(cand) and cand not in search_dirs:
                    search_dirs.append(cand)
        else:
            for sub in ("lib", "lib64", "hip/lib"):
                cand = os.path.join(r, sub)
                if os.path.isdir(cand) and cand not in search_dirs:
                    search_dirs.append(cand)

    if IS_WIN:
        for p in os.environ.get("PATH", "").split(os.pathsep):
            if p and os.path.isdir(p) and p not in search_dirs:
                search_dirs.append(p)
        sys32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
        if os.path.isdir(sys32) and sys32 not in search_dirs:
            search_dirs.append(sys32)
        hip_patterns = ["amdhip64_1*.dll", "amdhip64_7*.dll", "amdhip64_6*.dll", "amdhip64_*.dll", "amdhip64.dll"]
        rtc_patterns = ["hiprtc1*.dll", "hiprtc0*.dll", "hiprtc_*.dll", "hiprtc.dll"]
        # Direct rocBLAS (preferred on AMD â€” avoids hipblas wrapper & v1/v2 enum drift)
        rocblas_patterns = ["rocblas.dll", "rocblas*.dll", "librocblas*.dll"]
        # ROCm 7.1+/TheRock ships `libhipblas.dll` as well as `hipblas.dll` (exclude hipblaslt!)
        blas_patterns = ["hipblas.dll", "libhipblas.dll", "hipblas_*.dll", "libhipblas_*.dll"]
    else:
        for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
            if p and os.path.isdir(p) and p not in search_dirs:
                search_dirs.append(p)
        for p in ("/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/usr/local/lib"):
            if os.path.isdir(p) and p not in search_dirs:
                search_dirs.append(p)
        hip_patterns = ["libamdhip64.so.1*", "libamdhip64.so.7*", "libamdhip64.so.6*", "libamdhip64.so.5*", "libamdhip64.so"]
        rtc_patterns = ["libhiprtc.so.1*", "libhiprtc.so.7*", "libhiprtc.so.6*", "libhiprtc.so.5*", "libhiprtc.so"]
        rocblas_patterns = ["librocblas.so.5*", "librocblas.so.4*", "librocblas.so.3*", "librocblas.so.0*", "librocblas.so"]
        blas_patterns = ["libhipblas.so.3*", "libhipblas.so.2*", "libhipblas.so.1*", "libhipblas.so"]

    hip_override = os.environ.get("KINDI_HIP_LIB", "").strip()
    hip_lib = hip_override if (hip_override and os.path.isfile(hip_override)) else _find_in_dirs(search_dirs, hip_patterns)

    rtc_override = os.environ.get("KINDI_HIPRTC_LIB", "").strip()
    hiprtc_lib = rtc_override if (rtc_override and os.path.isfile(rtc_override)) else _find_in_dirs(search_dirs, rtc_patterns)
    if hip_lib and not hiprtc_lib:
        hiprtc_lib = _find_in_dirs([os.path.dirname(hip_lib)], rtc_patterns)

    rblas_override = os.environ.get("KINDI_ROCBLAS_LIB", "").strip()
    rocblas_lib = rblas_override if (rblas_override and os.path.isfile(rblas_override)) else _find_in_dirs(search_dirs, rocblas_patterns)
    if hip_lib and not rocblas_lib:
        rocblas_lib = _find_in_dirs([os.path.dirname(hip_lib)], rocblas_patterns)

    blas_override = os.environ.get("KINDI_HIPBLAS_LIB", "").strip()
    hipblas_lib = blas_override if (blas_override and os.path.isfile(blas_override)) else _find_in_dirs(search_dirs, blas_patterns)
    if hip_lib and not hipblas_lib:
        hipblas_lib = _find_in_dirs([os.path.dirname(hip_lib)], blas_patterns)

    tensile_dir = _find_tensile_dir(uniq_roots, [rocblas_lib, hipblas_lib, hip_lib])

    include_dir = None
    for r in uniq_roots:
        inc = os.path.join(r, "include")
        if os.path.isdir(os.path.join(inc, "hip")):
            include_dir = inc
            break

    return RocmPaths(
        rocm_root=rocm_root,
        include_dir=include_dir,
        hip_lib=hip_lib,
        hiprtc_lib=hiprtc_lib,
        rocblas_lib=rocblas_lib,
        hipblas_lib=hipblas_lib,
        tensile_dir=tensile_dir,
        search_dirs=search_dirs,
    )


def _register_win_dll_dir(path: Optional[str]) -> None:
    if not IS_WIN or not path:
        return
    d = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
    if d and os.path.isdir(d) and hasattr(os, "add_dll_directory"):
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(d))
        except OSError:
            pass


class HipRuntime:
    """Thin, version-resilient ctypes wrapper around amdhip64, hiprtc, and optional hipblas."""

    def __init__(self, paths: Optional[RocmPaths] = None):
        self.paths = paths or discover_rocm()
        if not self.paths.hip_lib:
            hint = (
                r"Set KINDI_ROCM_PATH=C:\Rocm10 (or KINDI_HIP_LIB=C:\Rocm10\bin\amdhip64_7.dll)"
                if IS_WIN
                else "Set KINDI_ROCM_PATH=/opt/rocm (or KINDI_HIP_LIB=/opt/rocm/lib/libamdhip64.so)"
            )
            raise RuntimeError(f"kindi_hip: could not locate AMD HIP runtime library. {hint}")

        _register_win_dll_dir(self.paths.hip_lib)
        if self.paths.rocm_root and IS_WIN:
            _register_win_dll_dir(os.path.join(self.paths.rocm_root, "bin"))

        self.hip = ctypes.CDLL(self.paths.hip_lib)
        self._bind_hip(self.hip)

        self.hiprtc: Optional[ctypes.CDLL] = None
        if self.paths.hiprtc_lib:
            _register_win_dll_dir(self.paths.hiprtc_lib)
            self.hiprtc = ctypes.CDLL(self.paths.hiprtc_lib)
            self._bind_hiprtc(self.hiprtc)

        # If Tensile library dir was located alongside rocblas/hipblas, export it before DLL init
        if self.paths.tensile_dir:
            os.environ.setdefault("ROCBLAS_TENSILE_LIBPATH", self.paths.tensile_dir)

        self.rocblas: Optional[ctypes.CDLL] = None
        if self.paths.rocblas_lib:
            _register_win_dll_dir(self.paths.rocblas_lib)
            try:
                rb = ctypes.CDLL(self.paths.rocblas_lib)
                if self._bind_rocblas(rb):
                    self.rocblas = rb
            except OSError:
                self.rocblas = None

        self.hipblas: Optional[ctypes.CDLL] = None
        self.hipblas_v2: bool = False
        if self.paths.hipblas_lib:
            _register_win_dll_dir(self.paths.hipblas_lib)
            try:
                hb = ctypes.CDLL(self.paths.hipblas_lib)
                if self._bind_hipblas(hb):
                    self.hipblas = hb
            except OSError:
                self.hipblas = None

        # Export KINDI_HIP_LIB so kindi/gpudrv.py picks up the exact same DLL on Windows & Linux
        os.environ.setdefault("KINDI_HIP_LIB", self.paths.hip_lib)
        self._dev_cache: Dict[int, DeviceInfo] = {}
        self._tensile_cache: Dict[str, TensileStatus] = {}

        # Optional hipInit(0)
        if hasattr(self.hip, "hipInit"):
            self.hip.hipInit(0)

    @staticmethod
    def _opt_bind(lib: ctypes.CDLL, name: str, argtypes: list, restype=ctypes.c_int) -> bool:
        fn = getattr(lib, name, None)
        if fn is None:
            return False
        fn.argtypes = argtypes
        fn.restype = restype
        return True

    def _bind_hip(self, h: ctypes.CDLL) -> None:
        P = ctypes.c_void_p
        I = ctypes.c_int
        U = ctypes.c_uint
        Z = ctypes.c_size_t
        CP = ctypes.c_char_p
        FP = ctypes.POINTER(ctypes.c_float)
        IP = ctypes.POINTER(I)
        ZP = ctypes.POINTER(Z)
        PP = ctypes.POINTER(P)

        self._opt_bind(h, "hipInit", [U])
        self._opt_bind(h, "hipGetErrorString", [I], CP)
        self._opt_bind(h, "hipGetErrorName", [I], CP)
        self._opt_bind(h, "hipRuntimeGetVersion", [IP])
        self._opt_bind(h, "hipDriverGetVersion", [IP])
        self._opt_bind(h, "hipGetDeviceCount", [IP])
        self._opt_bind(h, "hipGetDevice", [IP])
        self._opt_bind(h, "hipSetDevice", [I])
        self._opt_bind(h, "hipSetDeviceFlags", [U])
        self._opt_bind(h, "hipDeviceSynchronize", [])
        self._opt_bind(h, "hipDeviceGetAttribute", [IP, I, I])
        self._opt_bind(h, "hipDeviceGetName", [CP, I, I])
        self._opt_bind(h, "hipDeviceTotalMem", [ZP, I])
        self._opt_bind(h, "hipDeviceGetPCIBusId", [CP, I, I])
        self._opt_bind(h, "hipGetDevicePropertiesR0600", [P, I])
        self._opt_bind(h, "hipGetDeviceProperties", [P, I])
        self._opt_bind(h, "hipMemGetInfo", [ZP, ZP])
        self._opt_bind(h, "hipMalloc", [PP, Z])
        self._opt_bind(h, "hipFree", [P])
        self._opt_bind(h, "hipHostMalloc", [PP, Z, U])
        self._opt_bind(h, "hipHostFree", [P])
        self._opt_bind(h, "hipHostGetDevicePointer", [PP, P, U])
        self._opt_bind(h, "hipHostRegister", [P, Z, U])
        self._opt_bind(h, "hipHostUnregister", [P])
        self._opt_bind(h, "hipMemcpy", [P, P, Z, I])
        self._opt_bind(h, "hipMemcpyAsync", [P, P, Z, I, P])
        self._opt_bind(h, "hipMemcpyPeerAsync", [P, I, P, I, Z, P])
        self._opt_bind(h, "hipMemset", [P, I, Z])
        self._opt_bind(h, "hipMemsetAsync", [P, I, Z, P])
        self._opt_bind(h, "hipStreamCreateWithFlags", [PP, U])
        self._opt_bind(h, "hipStreamDestroy", [P])
        self._opt_bind(h, "hipStreamSynchronize", [P])
        self._opt_bind(h, "hipStreamQuery", [P])
        self._opt_bind(h, "hipStreamWaitEvent", [P, P, U])
        self._opt_bind(h, "hipStreamBeginCapture", [P, I])
        self._opt_bind(h, "hipStreamEndCapture", [P, PP])
        self._opt_bind(h, "hipEventCreateWithFlags", [PP, U])
        self._opt_bind(h, "hipEventDestroy", [P])
        self._opt_bind(h, "hipEventRecord", [P, P])
        self._opt_bind(h, "hipEventSynchronize", [P])
        self._opt_bind(h, "hipEventQuery", [P])
        self._opt_bind(h, "hipEventElapsedTime", [FP, P, P])
        self._opt_bind(h, "hipModuleLoadData", [PP, P])
        self._opt_bind(h, "hipModuleLoadDataEx", [PP, P, U, P, P])
        self._opt_bind(h, "hipModuleUnload", [P])
        self._opt_bind(h, "hipModuleGetFunction", [PP, P, CP])
        self._opt_bind(h, "hipModuleGetGlobal", [PP, ZP, P, CP])
        self._opt_bind(h, "hipModuleLaunchKernel", [P, U, U, U, U, U, U, U, P, P, P])
        self._opt_bind(h, "hipFuncSetAttribute", [P, I, I])
        self._opt_bind(h, "hipGraphCreate", [PP, U])
        self._opt_bind(h, "hipGraphAddKernelNode", [PP, P, P, Z, P])
        self._opt_bind(h, "hipGraphDestroy", [P])
        self._opt_bind(h, "hipDrvGraphAddKernelNode", [PP, P, P, Z, P])
        self._opt_bind(h, "hipGraphInstantiate", [PP, P, P, CP, Z])
        self._opt_bind(h, "hipGraphExecDestroy", [P])
        self._opt_bind(h, "hipGraphExecKernelNodeSetParams", [P, P, P])
        self._opt_bind(h, "hipGraphLaunch", [P, P])
        self._opt_bind(h, "hipDeviceCanAccessPeer", [IP, I, I])
        self._opt_bind(h, "hipDeviceEnablePeerAccess", [I, U])

    def _bind_hiprtc(self, r: ctypes.CDLL) -> None:
        P = ctypes.c_void_p
        I = ctypes.c_int
        Z = ctypes.c_size_t
        CP = ctypes.c_char_p
        PP = ctypes.POINTER(P)
        IP = ctypes.POINTER(I)
        ZP = ctypes.POINTER(Z)
        CPP = ctypes.POINTER(CP)

        self._opt_bind(r, "hiprtcGetErrorString", [I], CP)
        self._opt_bind(r, "hiprtcVersion", [IP, IP])
        self._opt_bind(r, "hiprtcCreateProgram", [PP, CP, CP, I, CPP, CPP])
        self._opt_bind(r, "hiprtcCompileProgram", [P, I, CPP])
        self._opt_bind(r, "hiprtcGetProgramLogSize", [P, ZP])
        self._opt_bind(r, "hiprtcGetProgramLog", [P, CP])
        self._opt_bind(r, "hiprtcGetCodeSize", [P, ZP])
        self._opt_bind(r, "hiprtcGetCode", [P, CP])
        self._opt_bind(r, "hiprtcDestroyProgram", [PP])

    def _bind_rocblas(self, b: ctypes.CDLL) -> bool:
        P = ctypes.c_void_p
        I = ctypes.c_int
        U = ctypes.c_uint32
        PP = ctypes.POINTER(P)
        ok = self._opt_bind(b, "rocblas_create_handle", [PP])
        self._opt_bind(b, "rocblas_destroy_handle", [P])
        self._opt_bind(b, "rocblas_set_stream", [P, P])
        self._opt_bind(b, "rocblas_set_pointer_mode", [P, I])
        ok &= self._opt_bind(b, "rocblas_sgemm", [P, I, I, I, I, I, P, P, I, P, I, P, P, I])
        # rocblas_gemm_ex(handle, transA, transB, m, n, k, alpha, a, a_type, lda, b, b_type, ldb,
        #                 beta, c, c_type, ldc, d, d_type, ldd, compute_type, algo, solution_index, flags)
        self._opt_bind(
            b, "rocblas_gemm_ex",
            [P, I, I, I, I, I, P, P, I, I, P, I, I, P, P, I, I, P, I, I, I, I, I, U],
        )
        return ok

    def _bind_hipblas(self, b: ctypes.CDLL) -> bool:
        P = ctypes.c_void_p
        I = ctypes.c_int
        PP = ctypes.POINTER(P)
        ok = self._opt_bind(b, "hipblasCreate", [PP])
        self._opt_bind(b, "hipblasDestroy", [P])
        self._opt_bind(b, "hipblasSetStream", [P, P])
        self._opt_bind(b, "hipblasSetPointerMode", [P, I])
        ok &= self._opt_bind(b, "hipblasSgemm", [P, I, I, I, I, I, P, P, I, P, I, P, P, I])
        self._opt_bind(b, "hipblasGemmEx", [P, I, I, I, I, I, P, P, I, I, P, I, I, P, P, I, I, I, I])
        if self._opt_bind(b, "hipblasGemmEx_v2", [P, I, I, I, I, I, P, P, I, I, P, I, I, P, P, I, I, I, I]):
            self.hipblas_v2 = True
        return ok

    def check_tensile(self, dev: int = 0, refresh: bool = False) -> TensileStatus:
        """Check whether rocBLAS Tensile library has ISA kernels for device `dev`."""
        arch = self.query_device(dev).gcn_arch
        if not refresh and arch in self._tensile_cache:
            return self._tensile_cache[arch]
        st = check_rocblas_tensile_support(arch, self.paths)
        self._tensile_cache[arch] = st
        return st

    def error_string(self, code: int) -> str:
        fn = getattr(self.hip, "hipGetErrorString", None)
        if fn is not None:
            raw = fn(int(code))
            if raw:
                return raw.decode("utf-8", errors="replace")
        return f"code={code}"

    def check(self, code: int, call: str) -> None:
        if code != HIP_SUCCESS:
            raise HipError(code, call, self.error_string(code))

    def rtc_check(self, code: int, call: str) -> None:
        if code != 0:
            detail = ""
            if self.hiprtc is not None and hasattr(self.hiprtc, "hiprtcGetErrorString"):
                raw = self.hiprtc.hiprtcGetErrorString(int(code))
                if raw:
                    detail = raw.decode("utf-8", errors="replace")
            raise HipError(code, call, detail)

    def runtime_version(self) -> int:
        v = ctypes.c_int(0)
        if hasattr(self.hip, "hipRuntimeGetVersion"):
            rc = self.hip.hipRuntimeGetVersion(ctypes.byref(v))
            if rc == HIP_SUCCESS:
                return int(v.value)
        return 0

    def hiprtc_version(self) -> Tuple[int, int]:
        if self.hiprtc is None or not hasattr(self.hiprtc, "hiprtcVersion"):
            return (0, 0)
        maj, min_ = ctypes.c_int(0), ctypes.c_int(0)
        if self.hiprtc.hiprtcVersion(ctypes.byref(maj), ctypes.byref(min_)) == 0:
            return (int(maj.value), int(min_.value))
        return (0, 0)

    def device_count(self) -> int:
        n = ctypes.c_int(0)
        self.check(self.hip.hipGetDeviceCount(ctypes.byref(n)), "hipGetDeviceCount")
        return int(n.value)

    def get_device(self) -> int:
        d = ctypes.c_int(0)
        self.check(self.hip.hipGetDevice(ctypes.byref(d)), "hipGetDevice")
        return int(d.value)

    def set_device(self, dev: int) -> None:
        self.check(self.hip.hipSetDevice(int(dev)), "hipSetDevice")

    def mem_get_info(self, dev: Optional[int] = None) -> Tuple[int, int]:
        prev = None
        if dev is not None:
            prev = self.get_device()
            if prev != dev:
                self.set_device(dev)
        try:
            free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
            self.check(self.hip.hipMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b)), "hipMemGetInfo")
            return int(free_b.value), int(total_b.value)
        finally:
            if prev is not None and prev != dev:
                self.set_device(prev)

    def _get_attr(self, attr: int, dev: int, default: int = 0) -> int:
        val = ctypes.c_int(default)
        rc = self.hip.hipDeviceGetAttribute(ctypes.byref(val), int(attr), int(dev))
        return int(val.value) if rc == HIP_SUCCESS else default

    def _extract_gcn_arch_name(self, dev: int) -> str:
        override = os.environ.get("KINDI_HIP_ARCH", "").strip()
        if override:
            return override

        # Try hipGetDevicePropertiesR0600 first (ROCm 6+/7+/10+), then hipGetDeviceProperties (HIP 5.7)
        # Allocate generous zeroed buffer (4096B > sizeof(hipDeviceProp_tR0600) â‰ˆ 1472B) to avoid overflow
        # even if future ROCm adds trailing fields, then scan past name[256] for `gfx[0-9a-f]+`.
        for fn_name in ("hipGetDevicePropertiesR0600", "hipGetDeviceProperties"):
            fn = getattr(self.hip, fn_name, None)
            if fn is None:
                continue
            buf = ctypes.create_string_buffer(4096)
            if fn(ctypes.byref(buf), int(dev)) == HIP_SUCCESS:
                raw = buf.raw[256:]
                m = _GFX_RE.search(raw)
                if m:
                    return m.group(1).decode("ascii", errors="ignore")

        # Fallback: parse `hipInfo` CLI if available
        hipinfo = shutil.which("hipInfo.exe" if IS_WIN else "hipInfo")
        if hipinfo:
            try:
                out = subprocess.check_output([hipinfo], timeout=5, stderr=subprocess.DEVNULL)
                matches = _GFX_RE.findall(out)
                if dev < len(matches):
                    return matches[dev].decode("ascii", errors="ignore")
                if matches:
                    return matches[0].decode("ascii", errors="ignore")
            except (OSError, subprocess.SubprocessError):
                pass
        return ""

    def _detect_large_bar(self, dev: int = 0) -> bool:
        # HIP attribute 10011 is unreliable on Windows/ROCm 10 (returns 0 even when ReBAR is on).
        if bool(self._get_attr(HIP_ATTR_IS_LARGE_BAR, dev, 0)):
            return True
        if IS_WIN:
            try:
                import winreg
                base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as k:
                    for i in range(32):
                        try:
                            name = winreg.EnumKey(k, i)
                        except OSError:
                            break
                        try:
                            with winreg.OpenKey(k, name) as sk:
                                try:
                                    desc, _ = winreg.QueryValueEx(sk, "DriverDesc")
                                except OSError:
                                    continue
                                if "AMD" not in str(desc) and "Radeon" not in str(desc):
                                    continue
                                try:
                                    rebar, _ = winreg.QueryValueEx(sk, "KMD_RebarControlMode")
                                    if int(rebar) == 1:
                                        return True
                                except OSError:
                                    pass
                                try:
                                    mem, _ = winreg.QueryValueEx(sk, "HardwareInformation.qwMemorySize")
                                    if int(mem) > 1024*1024*1024:
                                        return True
                                except OSError:
                                    pass
                        except OSError:
                            continue
            except Exception:
                pass
        return False

    def query_device(self, dev: int = 0, refresh: bool = False) -> DeviceInfo:
        """Query full GPU telemetry using ABI-stable attribute calls."""
        if not refresh and dev in self._dev_cache:
            cached = self._dev_cache[dev]
            try:
                free_b, _ = self.mem_get_info(dev)
                cached.free_mem = free_b
            except HipError:
                pass
            return cached

        name_buf = ctypes.create_string_buffer(256)
        name = f"AMD HIP Device {dev}"
        if hasattr(self.hip, "hipDeviceGetName"):
            if self.hip.hipDeviceGetName(name_buf, 256, int(dev)) == HIP_SUCCESS:
                decoded = name_buf.value.decode("utf-8", errors="replace").strip()
                if decoded:
                    name = decoded

        pci_buf = ctypes.create_string_buffer(64)
        pci_id = ""
        if hasattr(self.hip, "hipDeviceGetPCIBusId"):
            if self.hip.hipDeviceGetPCIBusId(pci_buf, 64, int(dev)) == HIP_SUCCESS:
                pci_id = pci_buf.value.decode("ascii", errors="replace").strip()

        total_b = ctypes.c_size_t(0)
        if hasattr(self.hip, "hipDeviceTotalMem"):
            self.hip.hipDeviceTotalMem(ctypes.byref(total_b), int(dev))
        free_b = 0
        try:
            free_b, total_from_info = self.mem_get_info(dev)
            if total_b.value == 0:
                total_b.value = total_from_info
        except HipError:
            pass

        major = self._get_attr(HIP_ATTR_COMPUTE_CAPABILITY_MAJOR, dev, 0)
        minor = self._get_attr(HIP_ATTR_COMPUTE_CAPABILITY_MINOR, dev, 0)
        mp_count = self._get_attr(HIP_ATTR_MULTIPROCESSOR_COUNT, dev, 1)
        phys_mp = self._get_attr(HIP_ATTR_PHYSICAL_MP_COUNT, dev, mp_count)
        warp = self._get_attr(HIP_ATTR_WARP_SIZE, dev, 32)
        gcn_full = self._extract_gcn_arch_name(dev)
        if not gcn_full and major > 0:
            # Last-resort synthetic tag from major/minor (e.g. 10,3 -> gfx1030)
            gcn_full = f"gfx{major}{minor}0"

        profile = classify_arch(gcn_full, reported_warp_size=warp)
        info = DeviceInfo(
            index=dev,
            name=name,
            gcn_arch_name=profile.full_arch,
            gcn_arch=profile.gcn_arch,
            major=major,
            minor=minor,
            total_global_mem=int(total_b.value),
            free_mem=int(free_b),
            multi_processor_count=mp_count,
            physical_mp_count=phys_mp,
            warp_size=warp,
            clock_rate_khz=self._get_attr(HIP_ATTR_CLOCK_RATE, dev, 0),
            mem_clock_rate_khz=self._get_attr(HIP_ATTR_MEMORY_CLOCK_RATE, dev, 0),
            mem_bus_width=self._get_attr(HIP_ATTR_MEMORY_BUS_WIDTH, dev, 0),
            l2_cache_size=self._get_attr(HIP_ATTR_L2_CACHE_SIZE, dev, 0),
            max_threads_per_block=self._get_attr(HIP_ATTR_MAX_THREADS_PER_BLOCK, dev, 1024),
            max_threads_per_mp=self._get_attr(HIP_ATTR_MAX_THREADS_PER_MP, dev, 2048),
            max_shared_mem_per_block=self._get_attr(HIP_ATTR_MAX_SHARED_MEM_PER_BLOCK, dev, 65536),
            shared_mem_per_mp=self._get_attr(
                HIP_ATTR_SHARED_MEM_PER_MP,
                dev,
                self._get_attr(HIP_ATTR_MAX_SHARED_MEM_PER_MP_AMD, dev, 65536),
            ),
            regs_per_block=self._get_attr(HIP_ATTR_MAX_REGISTERS_PER_BLOCK, dev, 65536),
            is_integrated=bool(self._get_attr(HIP_ATTR_INTEGRATED, dev, 0)),
            is_large_bar=self._detect_large_bar(dev),
            can_map_host_memory=bool(self._get_attr(HIP_ATTR_CAN_MAP_HOST_MEMORY, dev, 1)),
            concurrent_kernels=bool(self._get_attr(HIP_ATTR_CONCURRENT_KERNELS, dev, 1)),
            cooperative_launch=bool(self._get_attr(HIP_ATTR_COOPERATIVE_LAUNCH, dev, 0)),
            host_native_atomic=bool(self._get_attr(HIP_ATTR_HOST_NATIVE_ATOMIC_SUPPORTED, dev, 0)),
            pci_bus_id=pci_id,
            profile=profile,
            async_engine_count=self._get_attr(HIP_ATTR_ASYNC_ENGINE_COUNT, dev, 0),
            unified_addressing=bool(self._get_attr(HIP_ATTR_UNIFIED_ADDRESSING, dev, 0)),
            can_use_host_ptr_for_reg_mem=bool(self._get_attr(HIP_ATTR_CAN_USE_HOST_PTR_FOR_REG_MEM, dev, 0)),
            memory_pools_supported=bool(self._get_attr(HIP_ATTR_MEMORY_POOLS_SUPPORTED, dev, 0)),
            vmm_supported=bool(self._get_attr(HIP_ATTR_VMM_SUPPORTED, dev, 0)),
            host_register_supported=bool(self._get_attr(HIP_ATTR_HOST_REGISTER_SUPPORTED, dev, 0)),
        )
        self._dev_cache[dev] = info
        return info

    def launch_fn_address(self) -> int:
        """Return raw C function pointer address of hipModuleLaunchKernel for hip_replay.c."""
        return ctypes.cast(self.hip.hipModuleLaunchKernel, ctypes.c_void_p).value or 0

    def compile_hsaco(
        self,
        source: str,
        name: str = "kindi_kernel.hip",
        options: Tuple[str, ...] = (),
        headers: Optional[Dict[str, str]] = None,
    ) -> bytes:
        """Compile HIP C++ source into a binary HSACO code object using hipRTC."""
        if self.hiprtc is None:
            raise RuntimeError(
                "kindi_hip: hipRTC library not found. Set KINDI_HIPRTC_LIB or install ROCm HIP Runtime Compiler."
            )
        prog = ctypes.c_void_p()
        src_b = source.encode("utf-8")
        name_b = name.encode("utf-8")

        hdr_srcs = None
        hdr_names = None
        nhdr = 0
        if headers:
            items = list(headers.items())
            nhdr = len(items)
            h_src_b = [v.encode("utf-8") for _, v in items]
            h_nam_b = [k.encode("utf-8") for k, _ in items]
            hdr_srcs = (ctypes.c_char_p * nhdr)(*h_src_b)
            hdr_names = (ctypes.c_char_p * nhdr)(*h_nam_b)

        self.rtc_check(
            self.hiprtc.hiprtcCreateProgram(ctypes.byref(prog), src_b, name_b, nhdr, hdr_srcs, hdr_names),
            "hiprtcCreateProgram",
        )
        try:
            opt_b = [o.encode("utf-8") for o in options]
            opt_arr = (ctypes.c_char_p * len(opt_b))(*opt_b) if opt_b else None
            rc = self.hiprtc.hiprtcCompileProgram(prog, len(opt_b), opt_arr)
            if rc != 0:
                log_sz = ctypes.c_size_t(0)
                self.hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_txt = ""
                if log_sz.value > 1:
                    buf = ctypes.create_string_buffer(log_sz.value)
                    self.hiprtc.hiprtcGetProgramLog(prog, buf)
                    log_txt = buf.value.decode("utf-8", errors="replace")
                raise HipError(rc, f"hiprtcCompileProgram({name})", f"options={options}\n{log_txt}")

            code_sz = ctypes.c_size_t(0)
            self.rtc_check(self.hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(code_sz)), "hiprtcGetCodeSize")
            code_buf = ctypes.create_string_buffer(code_sz.value)
            self.rtc_check(self.hiprtc.hiprtcGetCode(prog, code_buf), "hiprtcGetCode")
            return code_buf.raw
        finally:
            self.hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))


_GLOBAL_RT: Optional[HipRuntime] = None


def get_runtime(paths: Optional[RocmPaths] = None) -> HipRuntime:
    global _GLOBAL_RT
    if _GLOBAL_RT is None:
        _GLOBAL_RT = HipRuntime(paths=paths)
    return _GLOBAL_RT


def reset_runtime() -> None:
    """Reset the singleton runtime (used in tests)."""
    global _GLOBAL_RT
    _GLOBAL_RT = None
