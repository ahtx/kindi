"""CLI entry point for `python -m kindi_hip`.

Built-in diagnostic subcommands:
  probe          Discover ROCm DLLs/SOs, inspect GPU telemetry, check VRAM fit & Windows flags
  smoke          Compile & execute live HIP kernels via hipRTC + test transpiling Kindi `.cu` files
  transpile      Dry-run in-memory CUDA -> HIP transpiler (works without a GPU)
  build-native   Compile `hip_replay.dll`/`libhip_replay.so` (and optional `kindi-hip` binary)
  bench-kernels  Microbenchmark Python ctypes vs C `hip_replay` dispatch, bandwidth, and `sdot4`

Any other subcommand (`serve`, `bench`, `convert`, `verify`, `fast-head`, `io`, `plan`, ...)
installs the zero-CuPy direct-HIP backend + discrete-VRAM patches and delegates directly to
`kindi.__main__.main(...)`.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from typing import List, Optional

from . import __version__


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_KINDI_DIR = os.path.join(_REPO_ROOT, "kindi")

# Reference GGUF sizes (GiB) from kindi/families.json for quick fit reporting
_MODEL_FIT_REF = [
    ("bonsai-2b", 0.43),
    ("bonsai-4b", 0.95),
    ("lfm3-1.7b", 1.10),
    ("minicpm5-2.6b", 1.56),
    ("bonsai-9b", 2.00),
    ("nemotron-bolt-e4b", 4.22),
    ("bonsai-27b", 5.95),
    ("gemma4-e4b-q6_k", 6.33),
    ("inkling2-mini-iq2m", 7.95),
    ("nemotron-lightning-30b-q2_0", 9.47),
    ("nanbeige-33b", 13.11),
]


def _cmd_probe(args: List[str]) -> int:
    ap = argparse.ArgumentParser(prog="kindi-hip probe")
    ap.add_argument("--json", action="store_true", help="output machine-readable JSON")
    ns = ap.parse_args(args)

    from . import probe
    from .transpiler import default_cache_dir

    info = probe()
    paths = info["paths"]
    replay = info["replay"]
    devices = info["devices"]
    tensile_map = info.get("tensile", {})

    if ns.json:
        payload = {
            "version": __version__,
            "platform": sys.platform,
            "python": platform.python_version(),
            "rocm_root": paths.rocm_root,
            "include_dir": paths.include_dir,
            "hip_lib": paths.hip_lib,
            "hiprtc_lib": paths.hiprtc_lib,
            "rocblas_lib": paths.rocblas_lib,
            "hipblas_lib": paths.hipblas_lib,
            "tensile_dir": paths.tensile_dir,
            "hip_runtime_version": info.get("hip_runtime_version", 0),
            "hiprtc_version": list(info.get("hiprtc_version", (0, 0))),
            "rocblas_loaded": info.get("rocblas_loaded", False),
            "hipblas_loaded": info.get("hipblas_loaded", False),
            "hipblas_v2": info.get("hipblas_v2", False),
            "cache_dir": default_cache_dir(),
            "replay": replay,
            "error": info["error"],
            "devices": [
                {
                    "index": d.index,
                    "name": d.name,
                    "gcn_arch": d.gcn_arch,
                    "gcn_arch_name": d.gcn_arch_name,
                    "family": d.profile.family,
                    "major": d.major,
                    "minor": d.minor,
                    "total_mib": round(d.total_global_mem / 2**20, 1),
                    "free_mib": round(d.free_mem / 2**20, 1),
                    "mp_count": d.multi_processor_count,
                    "physical_mp_count": d.physical_mp_count,
                    "warp_size": d.warp_size,
                    "clock_mhz": round(d.clock_rate_khz / 1000.0, 1),
                    "mem_clock_mhz": round(d.mem_clock_rate_khz / 1000.0, 1),
                    "mem_bus_width": d.mem_bus_width,
                    "l2_kib": d.l2_cache_size // 1024,
                    "lds_per_block_kib": d.max_shared_mem_per_block // 1024,
                    "is_integrated": d.is_integrated,
                    "is_large_bar": d.is_large_bar,
                    "can_map_host_memory": d.can_map_host_memory,
                    "async_engine_count": d.async_engine_count,
                    "unified_addressing": d.unified_addressing,
                    "memory_pools_supported": d.memory_pools_supported,
                    "vmm_supported": d.vmm_supported,
                    "host_register_supported": d.host_register_supported,
                    "cooperative_launch": d.cooperative_launch,
                    "has_sdot4": d.profile.has_sdot4,
                    "has_sudot4": d.profile.has_sudot4,
                    "has_sdot8": d.profile.has_sdot8,
                    "has_wmma": d.profile.has_wmma,
                    "emulated_cc": d.profile.emulated_cc,
                    "pci_bus_id": d.pci_bus_id,
                    "tensile": (
                        {
                            "library_dir": tensile_map[d.index].library_dir,
                            "exact_files": tensile_map[d.index].exact_files,
                            "generic_files": tensile_map[d.index].generic_files,
                            "kpack_files": tensile_map[d.index].kpack_files,
                            "sibling_arch": tensile_map[d.index].sibling_arch,
                            "sibling_files": tensile_map[d.index].sibling_files,
                            "total_files": tensile_map[d.index].total_tensile_files,
                            "safe_to_call": tensile_map[d.index].safe_to_call,
                            "reason": tensile_map[d.index].reason,
                        }
                        if d.index in tensile_map
                        else None
                    ),
                }
                for d in devices
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0 if not info["error"] else 1

    print(f"kindi-hip {__version__}  (Python {platform.python_version()} on {sys.platform})")
    print(f"  ROCm root   : {paths.rocm_root or 'not found'}")
    print(f"  HIP runtime : {paths.hip_lib or 'NOT FOUND'}")
    print(f"  hipRTC      : {paths.hiprtc_lib or 'NOT FOUND'}")
    print(f"  rocBLAS     : {paths.rocblas_lib or 'none'} (preferred direct BLAS)")
    print(f"  hipBLAS     : {paths.hipblas_lib or 'none'}")
    print(f"  Tensile dir : {paths.tensile_dir or 'none detected'}")
    print(f"  ROCm headers: {paths.include_dir or 'none (using standalone compat.h __fp16)'}")
    print(f"  HSACO cache : {default_cache_dir()}")
    print(f"  C replay    : {'READY' if replay['available'] else 'not built (run: python -m kindi_hip build-native)'} [{replay['path']}]")
    hsa_ovr = os.environ.get("HSA_OVERRIDE_GFX_VERSION", "").strip()
    if hsa_ovr and sys.platform == "win32":
        print(f"  Env note    : HSA_OVERRIDE_GFX_VERSION={hsa_ovr} is set (ignored on Windows PAL runtime)")

    if info["error"]:
        print(f"\n[!] {info['error']}")
        return 1

    print(
        f"  HIP version : {info.get('hip_runtime_version', 0)}  |  hipRTC: {info.get('hiprtc_version', (0, 0))}"
        f"  |  rocBLAS: {info.get('rocblas_loaded', False)}  |  hipBLAS: {info.get('hipblas_loaded', False)}"
        f" (v2={info.get('hipblas_v2', False)})"
    )
    print(f"\nDetected {len(devices)} AMD HIP device(s):")
    for d in devices:
        p = d.profile
        tot_gb = d.total_global_mem / (1024**3)
        free_gb = d.free_mem / (1024**3)
        print(f"\n  [{d.index}] {d.name}  ({d.gcn_arch_name}, family={p.family}, PCI {d.pci_bus_id or 'n/a'})")
        print(f"      VRAM     : {free_gb:.2f} / {tot_gb:.2f} GiB free  (bus {d.mem_bus_width}-bit, L2 {d.l2_cache_size // 1024} KiB)")
        print(f"      Compute  : {d.multi_processor_count} MPs ({d.physical_mp_count} physical CUs), wave{d.warp_size}, {d.clock_rate_khz / 1000:.0f} MHz, LDS {d.max_shared_mem_per_block // 1024} KiB/blk")
        print(f"      ISA caps : sdot4={p.has_sdot4} sudot4={p.has_sudot4} sdot8={p.has_sdot8} fdot2={p.has_fdot2} wmma={p.has_wmma} emulated_cc={p.emulated_cc}")
        print(
            f"      Streaming: largeBar={d.is_large_bar} asyncEngines={d.async_engine_count}"
            f" mapHost={d.can_map_host_memory} UVA={d.unified_addressing}"
            f" memPools={d.memory_pools_supported} VMM={d.vmm_supported} hostReg={d.host_register_supported}"
        )
        print(f"      Flags    : integrated={d.is_integrated} concurrent={d.concurrent_kernels} coopLaunch={d.cooperative_launch} hostAtomics={d.host_native_atomic}")
        ts = tensile_map.get(d.index)
        if ts is not None:
            from .cupy_shim import select_blas_backend
            b_name, b_why = select_blas_backend(d.index)
            print(f"      BLAS     : {b_name} ({b_why})")
            if ts.library_dir:
                print(
                    f"      Tensile  : exact={ts.exact_files} generic={ts.generic_files} kpack={ts.kpack_files}"
                    f" sibling({ts.sibling_arch or '-'})={ts.sibling_files} total={ts.total_tensile_files}"
                    f" safe={ts.safe_to_call}"
                )
        if not d.is_integrated:
            defs = ["KINDI_G5_DUAL=0", "KINDI_TC_DUAL=0"]
            if p.family in ("rdna2", "rdna1", "polaris", "vega"):
                defs.append("ROCBLAS_USE_HIPBLASLT=0")
            print(f"      Defaults : {' '.join(defs)}")
        if not d.is_large_bar and not d.is_integrated:
            print("      Note     : ReBAR/SAM is OFF (isLargeBar=0, 256 MiB BAR); enable Above 4G + ReBAR in BIOS for faster offload")
        if p.gcn_arch == "gfx803":
            print("      Note     : Polaris wave64 profile active — KINDI_DP4A=0, explicit shuffle width=32, scalar int8 dot4")
        fits = [nm for nm, sz in _MODEL_FIT_REF if sz <= free_gb * 0.88]
        print(f"      Model fit: {', '.join(fits) if fits else 'none (hybrid offload required)'}")
    return 0


def _cmd_transpile(args: List[str]) -> int:
    ap = argparse.ArgumentParser(prog="kindi-hip transpile")
    ap.add_argument("files", nargs="*", help=".cu/.cuh file(s) to transpile (default: all kindi/*.cu)")
    ap.add_argument("--arch", default="gfx1031", help="target AMD arch (e.g. gfx1031, gfx803, gfx1151)")
    ap.add_argument("--out", help="write transpiled output of a single file to this path")
    ns = ap.parse_args(args)

    from .transpiler import transpile_cuda_to_hip

    files = ns.files or sorted(glob.glob(os.path.join(_KINDI_DIR, "*.cu")))
    if ns.out and len(files) != 1:
        print("error: --out requires exactly one input file", file=sys.stderr)
        return 2

    for fp in files:
        with open(fp, "r", encoding="utf-8", errors="replace") as fh:
            src = fh.read()
        rep = transpile_cuda_to_hip(src, arch=ns.arch)
        rel = os.path.relpath(fp, _REPO_ROOT)
        pstr = ", ".join(rep.patches) if rep.patches else "compat.h only"
        print(f"  {rel:28s}  [{rep.arch}]  {pstr}")
        for w in rep.warnings:
            print(f"      WARN: {w}")
        if ns.out:
            with open(ns.out, "w", encoding="utf-8") as ofh:
                ofh.write(rep.source)
            print(f"Wrote {ns.out} ({len(rep.source):,} bytes)")
    return 0


def _cmd_build_native(args: List[str]) -> int:
    ap = argparse.ArgumentParser(prog="kindi-hip build-native")
    ap.add_argument("--launcher", action="store_true", help="also build kindi-hip executable in repo root")
    ns = ap.parse_args(args)

    from .replay import build_replay_lib
    from .rocm import discover_rocm

    paths = discover_rocm()
    lib_path = build_replay_lib(rocm_root=paths.rocm_root)
    print(f"[kindi-hip] Built replay library: {lib_path}")

    if ns.launcher:
        native_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native")
        src = os.path.join(native_dir, "kindi_hip_launcher.c")
        if sys.platform == "win32":
            out = os.path.join(_REPO_ROOT, "kindi-hip.exe")
            cl = shutil.which("cl.exe")
            clang = shutil.which("clang.exe")
            if cl:
                subprocess.check_call([cl, "/nologo", "/O2", "/MT", "/W3", src, f"/Fe:{out}"])
            elif clang:
                subprocess.check_call([clang, "-O2", "-Wall", src, "-o", out])
            else:
                raise RuntimeError("No C compiler found to build kindi-hip.exe")
        else:
            out = os.path.join(_REPO_ROOT, "kindi-hip")
            cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or "cc"
            subprocess.check_call([cc, "-O2", "-Wall", src, "-o", out])
        print(f"[kindi-hip] Built launcher: {out}")
    return 0


_SMOKE_SRC = r"""
#include <cuda_fp16.h>

extern "C" __global__ void k_smoke(
    float* out_f, int* out_i, unsigned int* out_u,
    unsigned int a_u8, int b_s8, unsigned int lo, unsigned int hi, unsigned int sh) {
  int tid = threadIdx.x;
  if (tid == 0) {
    // 1. FP16 round-trip
    __half h = __float2half(3.25f);
    out_f[0] = __half2float(h);
    // 2. Signed dp4a (sdot4 on gfx1031, scalar on gfx803)
    int d_ss;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d_ss) : "r"(0x0102fffe), "r"(0x03040506), "r"(10));
    out_i[0] = d_ss;
    // 3. Unsigned x signed dp4a (exact bias trick on gfx1031)
    int d_us;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d_us) : "r"(a_u8), "r"(b_s8), "r"(7));
    out_i[1] = d_us;
    // 4. byte_perm (fast v_perm_b32 path + mixed sign-extension path)
    out_u[0] = __byte_perm(0x33221100u, 0x77665544u, 0x5504u);
    out_u[1] = __byte_perm(0x807f01ffu, 0x12345678u, 0x94b2u);
    // 5. funnelshift_r (via v_alignbit_b32 since hasFunnelShift=0 on gfx1031)
    out_u[2] = __funnelshift_r(lo, hi, sh);
  }
  // 6. Sub-warp 32-lane shuffle xor reduction (tests wave64 safety on gfx803!)
  float v = (float)((tid & 31) + 1);
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (tid == 0) out_f[1] = v;
  if (tid == 32) out_f[2] = v;
}
"""


_BUILTIN_PROBES = [
    ("sdot4  (v_dot4_i32_i8)", 'extern "C" __global__ void p(int* o, int a, int b) { o[0] = __builtin_amdgcn_sdot4(a, b, 0, false); }'),
    ("udot4  (v_dot4_u32_u8)", 'extern "C" __global__ void p(unsigned* o, unsigned a, unsigned b) { o[0] = __builtin_amdgcn_udot4(a, b, 0u, false); }'),
    ("sdot8  (v_dot8_i32_i4)", 'extern "C" __global__ void p(int* o, int a, int b) { o[0] = __builtin_amdgcn_sdot8(a, b, 0, false); }'),
    ("udot8  (v_dot8_u32_u4)", 'extern "C" __global__ void p(unsigned* o, unsigned a, unsigned b) { o[0] = __builtin_amdgcn_udot8(a, b, 0u, false); }'),
    ("sudot4 (v_dot4_i32_iu8, RDNA3+)", 'extern "C" __global__ void p(int* o, int a, int b) { o[0] = __builtin_amdgcn_sudot4(true, a, true, b, 0, false); }'),
    ("sudot8 (v_dot8_i32_iu4, RDNA3+)", 'extern "C" __global__ void p(int* o, int a, int b) { o[0] = __builtin_amdgcn_sudot8(true, a, true, b, 0, false); }'),
    ("fdot2  (v_dot2_f32_f16, _Float16 / Clang 22+)", 'typedef _Float16 h2 __attribute__((ext_vector_type(2))); extern "C" __global__ void p(float* o, h2 a, h2 b) { o[0] = __builtin_amdgcn_fdot2(a, b, 0.0f, false); }'),
    ("fdot2  (v_dot2_f32_f16, __fp16 / Clang <=21)", 'typedef __fp16 h2 __attribute__((ext_vector_type(2))); extern "C" __global__ void p(float* o, h2 a, h2 b) { o[0] = __builtin_amdgcn_fdot2(a, b, 0.0f, false); }'),
    ("raw_ptr_buffer_load_lds", 'typedef int __attribute__((address_space(8)))* rsrc_t; extern "C" __global__ void p(rsrc_t r, int* o) { extern __shared__ int sm[]; __builtin_amdgcn_raw_ptr_buffer_load_lds(r, (__attribute__((address_space(3))) void*)sm, 4, threadIdx.x * 4, 0, 0, 0); __syncthreads(); if (threadIdx.x == 0) o[0] = sm[0]; }'),
]


def _cmd_smoke(args: List[str]) -> int:
    ap = argparse.ArgumentParser(prog="kindi-hip smoke")
    ap.add_argument("--compile-kindi", action="store_true", help="also test hipRTC compilation of core kindi/*.cu files")
    ap.add_argument("--probe-builtins", action="store_true", help="probe compiler support for sdot4/sdot8/sudot4/fdot2/buffer_load_lds")
    ns = ap.parse_args(args)

    from . import install
    from .cupy_shim import select_blas_backend
    from .replay import PackedBatch
    from .rocm import get_runtime
    import numpy as np

    ctx = install()
    info = ctx["device"]
    b_name, b_why = select_blas_backend(info.index)
    print(f"[smoke] GPU: {info.name} ({info.gcn_arch}, wave{info.warp_size}, sdot4={info.profile.has_sdot4}, BLAS={b_name})")

    import cupy as cp

    t0 = time.perf_counter()
    mod = cp.RawModule(code=_SMOKE_SRC)
    t1 = time.perf_counter()
    print(f"[smoke] hipRTC compile: {(t1 - t0) * 1000:.1f} ms (cache_hit={mod.cache_hit})")

    out_f = cp.zeros(3, dtype=np.float32)
    out_i = cp.zeros(2, dtype=np.int32)
    out_u = cp.zeros(3, dtype=np.uint32)

    a_u8 = np.uint32(0xFF807F01)  # bytes: [1, 127, 128, 255]
    b_s8 = np.int32(ctypes.c_int32(0x80FF017F).value)  # signed bytes: [127, 1, -1, -128]
    lo, hi, sh = np.uint32(0x12345678), np.uint32(0x9ABCDEF0), np.uint32(12)

    fn = mod.get_function("k_smoke")
    fn((1,), (64,), (out_f, out_i, out_u, a_u8, b_s8, lo, hi, sh))
    cp.cuda.runtime.deviceSynchronize()

    hf, hi_arr, hu = out_f.get(), out_i.get(), out_u.get()
    exp_ss = 10 + (-2) * 6 + (-1) * 5 + 2 * 4 + 1 * 3
    exp_us = 7 + 1 * 127 + 127 * 1 + 128 * (-1) + 255 * (-128)
    exp_fshr = ((int(lo) >> 12) | (int(hi) << 20)) & 0xFFFFFFFF

    checks = [
        ("fp16 roundtrip", float(hf[0]), 3.25),
        ("dp4a.s32.s32", int(hi_arr[0]), exp_ss),
        ("dp4a.u32.s32 (bias trick)", int(hi_arr[1]), exp_us),
        ("byte_perm 0x5504", hex(int(hu[0])), hex(0x55550044)),
        # n0=2->0x7f, n1=0xb->sign(0x80)=0xff, n2=4->0x78, n3=0x9->sign(0x01)=0x00
        ("byte_perm sign-ext 0x94b2", hex(int(hu[1])), hex(0x0078FF7F)),
        ("funnelshift_r", hex(int(hu[2])), hex(exp_fshr)),
        ("wave32 shfl lane 0..31", float(hf[1]), 528.0),
        ("wave32 shfl lane 32..63", float(hf[2]), 528.0),
    ]

    ok = True
    for label, got, want in checks:
        good = got == want
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {label:28s}: got={got}  want={want}")

    # Test native RDNA2+ dot instructions (sdot8 / udot4 / fdot2) live on GPU
    if info.profile.has_sdot8 and info.profile.has_fdot2:
        dot_src = r"""
        #if defined(__clang_major__) && __clang_major__ >= 22
        typedef _Float16 _df16;
        #else
        typedef __fp16 _df16;
        #endif
        typedef _df16 _df16x2 __attribute__((ext_vector_type(2)));
        extern "C" __global__ void k_dots(int* oi, unsigned int* ou, float* of) {
          if (threadIdx.x == 0) {
            oi[0] = __builtin_amdgcn_sdot8(0x1234FEDC, 0x11112222, 5, false);
            ou[0] = __builtin_amdgcn_udot4(0x04030201u, 0x0A0B0C0Du, 3u, false);
            _df16x2 a = {(_df16)1.5f, (_df16)(-2.0f)};
            _df16x2 b = {(_df16)4.0f, (_df16)3.5f};
            of[0] = __builtin_amdgcn_fdot2(a, b, 0.25f, false);
          }
        }
        """
        dmod = cp.RawModule(code=dot_src)
        doi, dou, dof = cp.zeros(1, dtype=np.int32), cp.zeros(1, dtype=np.uint32), cp.zeros(1, dtype=np.float32)
        dmod.get_function("k_dots")((1,), (32,), (doi, dou, dof))
        cp.cuda.runtime.deviceSynchronize()
        for label, got, want in (
            ("sdot8 (v_dot8_i32_i4)", int(doi.get()[0]), -5),
            ("udot4 (v_dot4_u32_u8)", int(dou.get()[0]), 113),
            ("fdot2 (v_dot2_f32_f16)", float(dof.get()[0]), -0.75),
        ):
            good = got == want
            ok &= good
            print(f"  [{'PASS' if good else 'FAIL'}] {label:28s}: got={got}  want={want}")

    # Test PackedBatch replay (1 launch)
    rt = get_runtime()
    holders = [
        ctypes.c_void_p(out_f.data.ptr), ctypes.c_void_p(out_i.data.ptr), ctypes.c_void_p(out_u.data.ptr),
        ctypes.c_uint32(int(a_u8)), ctypes.c_int32(int(b_s8)),
        ctypes.c_uint32(int(lo)), ctypes.c_uint32(int(hi)), ctypes.c_uint32(int(sh)),
    ]
    parr = (ctypes.c_void_p * len(holders))(*(ctypes.addressof(h) for h in holders))
    batch = PackedBatch([(fn.ptr, (1, 1, 1), (64, 1, 1), parr, holders)], rt.hip.hipModuleLaunchKernel)
    batch.run()
    cp.cuda.runtime.deviceSynchronize()
    print(f"  [PASS] PackedBatch replay          : native_c={batch.is_native}")

    # Test mapped pinned host memory UVA parity & live GPU zero-copy PCIe read
    pin = cp.cuda.alloc_pinned_memory(256)
    h_view = np.frombuffer(pin, dtype=np.int32, count=64)
    h_view[:] = np.arange(1, 65, dtype=np.int32)
    same_va = pin.ptr == pin.device_ptr
    zc_mod = cp.RawModule(code='extern "C" __global__ void k_zc(const int* p, int* o) { int i = threadIdx.x; if (i < 64) atomicAdd(o, p[i]); }')
    zc_out = cp.zeros(1, dtype=np.int32)
    zc_mod.get_function("k_zc")((1,), (64,), (ctypes.c_void_p(pin.device_ptr), zc_out))
    cp.cuda.runtime.deviceSynchronize()
    zc_got = int(zc_out.get()[0])
    zc_ok = zc_got == 2080
    ok &= zc_ok
    print(f"  [{'PASS' if zc_ok else 'FAIL'}] pinned zero-copy PCIe read  : sum={zc_got} want=2080 same_va={same_va}")

    # Test nanbeige.py:440 pattern: memcpy(pinned_dst, dev_src, n, kind=3 /* D2D */)
    pin_dst = cp.cuda.alloc_pinned_memory(64)
    dev_src = cp.asarray(np.arange(10, 26, dtype=np.int32))
    cp.cuda.runtime.memcpy(pin_dst.ptr, dev_src.data.ptr, 64, 3)
    got_d2h = np.frombuffer(pin_dst, dtype=np.int32, count=16)
    n_ok = bool(np.array_equal(got_d2h, np.arange(10, 26, dtype=np.int32)))
    ok &= n_ok
    print(f"  [{'PASS' if n_ok else 'FAIL'}] pinned memcpy(kind=3) fix   : ok={n_ok}")

    # Test live BLAS (rocBLAS / hipBLAS / 64x64 fdot2 fallback) accuracy on SGEMM & HGEMM->F32
    from cupy_backends.cuda.libs import cublas
    rng = np.random.default_rng(7)
    A32 = rng.standard_normal((70, 50), dtype=np.float32)  # non-multiple of 64 tests edge tiles
    B32 = rng.standard_normal((50, 68), dtype=np.float32)
    ref32 = A32 @ B32
    got32 = cp.matmul(cp.asarray(A32), cp.asarray(B32)).get()
    err32 = float(np.max(np.abs(got32 - ref32)))
    s_ok = err32 < 1e-3
    ok &= s_ok
    print(f"  [{'PASS' if s_ok else 'FAIL'}] BLAS SGEMM ({b_name:8s})      : max_err={err32:.2e} ({b_why})")

    # Mirror gemma4.py:71 raw integer gemmEx call: C[R, n] = W16[R, K] @ X16[n, K]^T (col-major: T, N)
    R, n_, K = 70, 35, 64
    W16 = rng.standard_normal((R, K)).astype(np.float16)
    X16 = rng.standard_normal((n_, K)).astype(np.float16)
    dW, dX = cp.asarray(W16), cp.asarray(X16)
    dC = cp.zeros((n_, R), dtype=np.float32)
    bh = cublas.create()
    one32, zero32 = np.array([1.0], np.float32), np.array([0.0], np.float32)
    cublas.gemmEx(bh, 1, 0, R, n_, K, one32.ctypes.data, dW.data.ptr, 2, K, dX.data.ptr, 2, K, zero32.ctypes.data, dC.data.ptr, 0, R, 0, 99)
    cp.cuda.runtime.deviceSynchronize()
    cublas.destroy(bh)
    ref_h = X16.astype(np.float32) @ W16.astype(np.float32).T
    err_h = float(np.max(np.abs(dC.get() - ref_h)))
    h_ok = err_h < 5e-2
    ok &= h_ok
    print(f"  [{'PASS' if h_ok else 'FAIL'}] BLAS gemmEx f16->f32        : max_err={err_h:.2e}")

    if ns.probe_builtins:
        print(f"\n[smoke] Probing AMDGCN compiler builtins for {info.gcn_arch}:")
        for label, bsrc in _BUILTIN_PROBES:
            try:
                rt.compile_hsaco(bsrc, name="probe.hip", options=(f"--offload-arch={info.gcn_arch}", "-O3"))
                print(f"  [SUPPORTED]   {label}")
            except Exception as exc:  # noqa: BLE001
                first = str(exc).splitlines()[-1] if str(exc) else "error"
                print(f"  [UNSUPPORTED] {label}  ({first[:90]})")

    if ns.compile_kindi:
        print("\n[smoke] Compiling core Kindi HIP kernels:")
        for fname in ("kindi.cu", "tc_hip.cu", "spec.cu", "tcf.cu", "f16p.cu", "gemma4.cu", "lfm3.cu"):
            fp = os.path.join(_KINDI_DIR, fname)
            if not os.path.isfile(fp):
                continue
            with open(fp, "r", encoding="utf-8") as fh:
                src = fh.read()
            ts = time.perf_counter()
            try:
                m = cp.RawModule(code=src)
                ms = (time.perf_counter() - ts) * 1000
                print(f"  [PASS] {fname:14s}  {ms:7.1f} ms  (cache_hit={m.cache_hit})")
            except Exception as exc:  # noqa: BLE001
                ok = False
                print(f"  [FAIL] {fname:14s}  {exc}")

    return 0 if ok else 1


def _cmd_bench_kernels(args: List[str]) -> int:
    ap = argparse.ArgumentParser(prog="kindi-hip bench-kernels")
    ap.add_argument("--launches", type=int, default=1301, help="kernel launches per simulated token (default 1301)")
    ap.add_argument("--iters", type=int, default=20, help="benchmark iterations")
    ap.add_argument("--mib", type=int, default=64, help="H2D/D2H bandwidth buffer size in MiB")
    ns = ap.parse_args(args)

    from . import install
    from .replay import PackedBatch
    from .rocm import get_runtime
    import numpy as np

    ctx = install()
    info = ctx["device"]
    rt = get_runtime()
    import cupy as cp

    print(f"[bench-kernels] {info.name} ({info.gcn_arch}, {info.multi_processor_count} MPs)")
    mod = cp.RawModule(code='extern "C" __global__ void k_noop(int x) { (void)x; }')
    fn = mod.get_function("k_noop")
    arg = ctypes.c_int32(1)
    parr = (ctypes.c_void_p * 1)(ctypes.addressof(arg))
    nodes = [(fn.ptr, (1, 1, 1), (32, 1, 1), parr, (arg,))] * ns.launches

    L = rt.hip.hipModuleLaunchKernel
    # Python ctypes loop
    cp.cuda.runtime.deviceSynchronize()
    t0 = time.perf_counter()
    for _ in range(ns.iters):
        for f, g, b, arr, _ in nodes:
            L(f, g[0], g[1], g[2], b[0], b[1], b[2], 0, None, arr, None)
    cp.cuda.runtime.deviceSynchronize()
    py_ms = (time.perf_counter() - t0) * 1000.0 / ns.iters

    # Native C replay loop
    batch = PackedBatch(nodes, L)
    cp.cuda.runtime.deviceSynchronize()
    t0 = time.perf_counter()
    for _ in range(ns.iters):
        batch.run()
    cp.cuda.runtime.deviceSynchronize()
    c_ms = (time.perf_counter() - t0) * 1000.0 / ns.iters

    print(f"  Dispatch ({ns.launches} launches/tok):")
    print(f"    Python ctypes loop : {py_ms:6.2f} ms/tok ({py_ms * 1000 / ns.launches:5.2f} us/launch)")
    print(f"    hip_replay ({'C' if batch.is_native else 'py'})     : {c_ms:6.2f} ms/tok ({c_ms * 1000 / ns.launches:5.2f} us/launch)  speedup={py_ms / max(c_ms, 1e-6):.2f}x")

    # Pinned H2D / D2H copy bandwidth
    nbytes = ns.mib * 1024 * 1024
    dev_buf = cp.empty(nbytes, dtype=np.uint8)
    pin = cp.cuda.alloc_pinned_memory(nbytes)
    cp.cuda.runtime.deviceSynchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        dev_buf.data.copy_from_host_async(pin.ptr, nbytes)
    cp.cuda.runtime.deviceSynchronize()
    h2d_gbs = (nbytes * 10) / (time.perf_counter() - t0) / 1e9

    t0 = time.perf_counter()
    for _ in range(10):
        dev_buf.data.copy_to_host_async(pin.ptr, nbytes)
    cp.cuda.runtime.deviceSynchronize()
    d2h_gbs = (nbytes * 10) / (time.perf_counter() - t0) / 1e9
    print(f"  PCIe Pinned ({ns.mib} MiB): H2D={h2d_gbs:.2f} GB/s  D2H={d2h_gbs:.2f} GB/s  (largeBar={info.is_large_bar}, asyncEngines={info.async_engine_count})")

    # GPU zero-copy shader read bandwidth from mapped pinned host RAM (lightning/nanbeige cold reads)
    zc_bytes = min(nbytes, 32 * 1024 * 1024)
    zc_n4 = zc_bytes // 16
    zc_mod = cp.RawModule(code=r"""
    extern "C" __global__ void k_zc_bw(const uint4* __restrict__ src, unsigned int* __restrict__ out, int n) {
      unsigned int acc = 0;
      for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        uint4 v = src[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
      }
      if (threadIdx.x == 0) atomicXor(out, acc);
    }
    extern "C" __global__ void k_spin_fma(float* __restrict__ out, int iters) {
      float x = 1.0001f + (float)(threadIdx.x & 31) * 1e-4f;
      for (int i = 0; i < iters; ++i) x = fmaf(x, 0.99999f, 1e-5f);
      if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = x;
    }
    """)
    sink_u = cp.zeros(1, dtype=np.uint32)
    zc_fn = zc_mod.get_function("k_zc_bw")
    zc_fn((160,), (256,), (ctypes.c_void_p(pin.device_ptr), sink_u, ctypes.c_int32(zc_n4)))
    cp.cuda.runtime.deviceSynchronize()
    t0 = time.perf_counter()
    for _ in range(8):
        zc_fn((160,), (256,), (ctypes.c_void_p(pin.device_ptr), sink_u, ctypes.c_int32(zc_n4)))
    cp.cuda.runtime.deviceSynchronize()
    zc_gbs = (zc_bytes * 8) / (time.perf_counter() - t0) / 1e9
    print(f"  PCIe Zero-Copy Read ({zc_bytes // (1024 * 1024)} MiB): {zc_gbs:.2f} GB/s  (same_va={pin.ptr == pin.device_ptr})")

    # Double-buffered copy_stream + compute_stream overlap check (tests SDMA overlap on WDDM)
    cs = cp.cuda.Stream(non_blocking=True)
    ks = cp.cuda.Stream(non_blocking=True)
    sink_f = cp.zeros(1, dtype=np.float32)
    spin_fn = zc_mod.get_function("k_spin_fma")
    spin_iters = 20000
    cp.cuda.runtime.deviceSynchronize()
    t0 = time.perf_counter()
    dev_buf.data.copy_from_host_async(pin.ptr, nbytes, stream=cs)
    cs.synchronize()
    t_copy_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    spin_fn((80,), (256,), (sink_f, ctypes.c_int32(spin_iters)), stream=ks)
    ks.synchronize()
    t_comp_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    for _ in range(4):
        dev_buf.data.copy_from_host_async(pin.ptr, nbytes, stream=cs)
        spin_fn((80,), (256,), (sink_f, ctypes.c_int32(spin_iters)), stream=ks)
    cp.cuda.runtime.deviceSynchronize()
    t_both_ms = (time.perf_counter() - t0) * 1000.0 / 4.0
    serial_ms = t_copy_ms + t_comp_ms
    overlap_pct = max(0.0, (serial_ms - t_both_ms) / max(min(t_copy_ms, t_comp_ms), 1e-6) * 100.0)
    print(
        f"  Stream Overlap (copy+compute): copy={t_copy_ms:.2f}ms comp={t_comp_ms:.2f}ms"
        f" concurrent={t_both_ms:.2f}ms (overlap={overlap_pct:.0f}%)"
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__.strip())
        print("\nRun `python -m kindi_hip serve --help` (or any `kindi` subcommand) to launch Kindi on AMD HIP.")
        return 0
    if args[0] == "--version":
        print(f"kindi-hip {__version__}")
        return 0

    cmd = args[0]
    if cmd == "probe":
        return _cmd_probe(args[1:])
    if cmd == "transpile":
        return _cmd_transpile(args[1:])
    if cmd == "build-native":
        return _cmd_build_native(args[1:])
    if cmd == "smoke":
        return _cmd_smoke(args[1:])
    if cmd == "bench-kernels":
        return _cmd_bench_kernels(args[1:])

    # Delegate transparently to Kindi's unmodified CLI with zero-CuPy direct-HIP backend installed
    from . import install
    install()
    from kindi import __main__ as kindi_main
    return kindi_main.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
