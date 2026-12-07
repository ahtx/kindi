# Kindi 0.9.6 — Exhaustive AMD ROCm HIP Porting Map & Standalone Backend Guide

> **Scope:** Complete, line-verified porting specification and companion standalone backend (`kindi_hip/`) for running **Kindi 0.9.6** (`93ac6b0`, 88,035+ LOC across 161 files) natively on **AMD ROCm HIP** without Docker on **Windows** (`C:\Rocm10\bin`) and **Linux** (`/opt/rocm`), with **zero modifications to `kindi/`**.
>
> **Primary Target:** AMD Radeon **RX 6700 XT** (`gfx1031`, RDNA2, 12 GB GDDR6, wave32)  
> **Secondary Target (Phase 2):** AMD Radeon **RX 580** (`gfx803`, Polaris, 8 GB GDDR5, wave64)

---

## Table of Contents

1. [Executive Summary & Architecture Decision (Zero Docker)](#1-executive-summary--architecture-decision-zero-docker)
2. [Hardware Capability Profiles & Arithmetic Limits](#2-hardware-capability-profiles--arithmetic-limits)
3. [Model Fit Matrix (All 13 Families)](#3-model-fit-matrix-all-13-families)
4. [Complete `.cu` / `.cuh` Kernel Inventory (All 33 Files)](#4-complete-cu--cuh-kernel-inventory-all-33-files)
5. [Exhaustive PTX & CUDA Intrinsic → HIP / AMDGCN Replacement Table](#5-exhaustive-ptx--cuda-intrinsic--hip--amdgcn-replacement-table)
6. [Python Module, CuPy, hipBLAS, Driver & OS API Replacement Map](#6-python-module-cupy-hipblas-driver--os-api-replacement-map)
7. [Direct-NVRTC, PyTorch & Offline-`nvcc` Engines](#7-direct-nvrtc-pytorch--offline-nvcc-engines)
8. [All 11 `kindi/*.c` & 3 `kindi/*.h` Files — Windows Porting Map](#8-all-11-kindic--3-kindih-files--windows-porting-map)
9. [Critical Bugs, OOM Traps & Correctness Hazards](#9-critical-bugs-oom-traps--correctness-hazards)
10. [Performance Engineering Deep-Dive: Matching & Beating Baseline on RX 6700 XT](#10-performance-engineering-deep-dive-matching--beating-baseline-on-rx-6700-xt)
11. [Secondary Target Roadmap: AMD Radeon RX 580 (`gfx803`, Polaris, 8 GB)](#11-secondary-target-roadmap-amd-radeon-rx-580-gfx803-polaris-8-gb)
12. [Standalone `kindi_hip/` Backend Usage & Desktop Validation Plan](#12-standalone-kindi_hip-backend-usage--desktop-validation-plan)

---

## 1. Executive Summary & Architecture Decision (Zero Docker)

### Why NOT Docker, WSL2, Source-Built CuPy, or ZLUDA?

| Approach | Windows Native? | Linux Native? | RX 6700 XT (`gfx1031`) | RX 580 (`gfx803`) | Build / Maintenance Cost | Verdict |
|---|---|---|---|---|---|---|
| **WSL2 + Docker** (current `docs/AMD.md`) | No (`/dev/kfd` missing for AMD in WSL2) | Heavy container | Broken on Win | Broken | Docker Desktop + 15 GB image | Rejected |
| **Upstream `cupy-rocm-*` wheels** | No Windows ROCm wheels published | Only ROCm 6.3/7.0 x86_64 | Source build fails/brittle on Win | Dropped upstream | Multi-hour Cython/MSVC/HIP build | Rejected |
| **ZLUDA (CUDA PTX translator)** | Partial (`vosen/ZLUDA` excludes Polaris; fork needed) | Partial | Extra PTX→LLVM JIT layer, breaks `is_hip` | Needs HIP 5.7 + patched rocBLAS | External runtime risk | Fallback only for `dsv41` / `qx_gpu` |
| **Standalone Direct-HIP Runtime (`kindi_hip/`)** | **Yes (`C:\Rocm10\bin`)** | **Yes (`/opt/rocm`)** | **Native HSACO + C replay** | **Native HIP 5.7 + zero rocBLAS** | **Pure Python + 2 tiny C files** | **CHOSEN** |

### Why Direct-HIP Zero-CuPy Fits Kindi Uniquely Well

Kindi **does not rely on heavy CuPy array math** on its hot paths — every hot decode, prefill, attention, GDN recurrence, RoPE, RMSNorm, FWHT, and quantized GEMM/GEMV is a custom `extern "C" __global__` kernel launched via `RawModule` / `hipModuleLaunchKernel`. Across all 114 Python files in `kindi/`:

- Only **48 distinct `cp.*` identifiers** are referenced (most on cold sampling/clustering/setup paths).
- Only **5 `getDeviceProperties()` keys** are read (`major`, `minor`, `name`, `multiProcessorCount`, `totalGlobalMem`).
- Only **7 `cublas.*` symbols** are called (`CUBLAS_OP_N`, `CUBLAS_OP_T`, `create`, `setPointerMode`, `setStream`, `sgemm`, `gemmEx`), in 4 files (`chunk.py`, `gemma4.py`, `lightning.py`, `nanbeige.py`).
- Only **2 `cupyx.*` helpers** are used (`scatter_add`, `empty_pinned`).

By loading `amdhip64*.dll` / `libamdhip64.so`, `hiprtc*.dll` / `libhiprtc.so`, and optional `hipblas*.dll` / `libhipblas.so` directly over `ctypes`, injecting `sys.modules["cupy"]` (plus submodules, `cupy_backends`, `cupyx`) before importing `kindi`, transpiling `.cu` sources **in memory** with a persistent `.hsaco` disk cache, and accelerating plan replay with a 90-line C library (`hip_replay.c`):

- **Zero Docker** on Windows and Linux (one command: `python -m kindi_hip ...` or `kindi-hip.exe` / `kindi-hip`).
- **Zero edits** to core `kindi/` (`git diff kindi/` stays completely empty).
- **Only runtime dependency**: `numpy` + existing ROCm/HIP driver (`C:\Rocm10\bin` or `/opt/rocm`).
- **Works across ROCm 5.7, 6.x, 7.x, and 10.x (TheRock)** via ABI-stable `hipDeviceGetAttribute` + `hipGetDevicePropertiesR0600` fallback.

```
kindi-hip.exe / kindi-hip  (optional thin C launcher)
         │
         ▼
python -m kindi_hip <cmd>
         ├── kindi_hip/rocm.py       (Windows/Linux DLL discovery, ABI-stable telemetry, ctypes bindings)
         ├── kindi_hip/transpiler.py (in-memory PTX/CUDA→HIP rewriter + compat.h + SHA-256 .hsaco cache)
         ├── kindi_hip/cupy_shim.py  (drop-in cupy / cupy.cuda.* / cupyx / cublas + tiled GEMM fallback)
         ├── kindi_hip/replay.py     (+ native/hip_replay.c: 1 C call replaces ~1,301 Python launches/tok)
         ├── kindi_hip/patches.py    (post-import hook: discrete VRAM defaults, PLAN_SMALL_HIP, FastReplay)
         ├── kindi_hip/qx_bridge.py  (nvcuda/nvrtc → amdhip64/hiprtc adapter for qx_gpu.py & lora_qx.py)
         ▼
   Unmodified kindi/* (0.9.6)
```

---

## 2. Hardware Capability Profiles & Arithmetic Limits

| Property / Metric | **RX 6700 XT (`gfx1031`, Primary)** | **RX 580 (`gfx803`, Secondary)** | Porting Implication |
|---|---|---|---|
| Architecture / Family | RDNA2 (Navi 22, PCI `13:0.0`) | GCN 4 / Polaris 20 | `classify_arch()` selects distinct ISA path |
| Verified Windows Toolchain | **`C:\Rocm10`** (`HIP_PATH_101`): **ROCm 10.1 / TheRock HIP `7.16.26332`** + **AMD Clang `23.0.0git`** (MSVC target; `lld-link`, no `llc`) | HIP SDK 5.7.1 (last Polaris runtime) or OpenCL 2.0 | `rocm.py` probes `HIP_PATH_*`, `amdhip64_1*`/`_7*`/`_6*`/`.dll` |
| Host System (Primary Box) | **Ryzen 5 5600X** (6C/12T Zen 3, AVX2, PCIe 4.0 x16) + **48 GB DDR4-3000** | — | Keep pinned offload ≤24 GB (WDDM pin limit & DDR4 flex-mode, §10.9) |
| Multiprocessors | **20 WGPs** (40 physical CUs, 2560 SPs) | **36 CUs** (2304 SPs) | `multiProcessorCount` reports 20 in WGP mode on RDNA2 |
| Boost Shader Clock | 2,424 MHz | ~1,340–1,411 MHz | — |
| Native Wavefront Size | **wave32** | **wave64** | **CRITICAL:** explicit `, 32` width on all `__shfl*` for `gfx803` |
| Max Threads / Block | 1,024 | 1,024 | Matches CUDA |
| Max Threads / MP | 2,048 / WGP | 2,560 / CU (40 waves × 64) | Tune blocks accordingly |
| VGPRs / Thread | 256 | 256 | Watch occupancy on `g5r*` vs `g5a*` |
| LDS (Shared Memory) | **64 KB/blk**, 128 KB/WGP | **64 KB/blk**, 64 KB/CU | `g5a*` (~4 KB LDS) fits max concurrent blocks |
| Cache Hierarchy | 3 MB L2 + **96 MB Infinity Cache** | 2 MB L2 (no Infinity Cache) | 96 MB IC gives ~900–1,400 GB/s on hot KV/LUT/small-model tiles |
| VRAM & Bus | **11.98 GB** (`11.85 GB` free), 192-bit GDDR6 (384 GB/s) | **8.00 GB**, 256-bit GDDR5 (256 GB/s) | Discrete VRAM → **MUST force `KINDI_G5_DUAL=0`, `KINDI_TC_DUAL=0`** |
| `isIntegrated` | `0` (discrete) | `0` (discrete) | Kindi's HIP defaults wrongly assumed unified APU memory |
| `isLargeBar` (ReBAR/SAM) | **`0` (256 MB BAR)** | `0` | Batch H2D into pinned buffers; avoid large PCIe zero-copy reads |
| `canMapHostMemory` | `1` | `1` | `hipHostMalloc(..., Portable \| Mapped)` supported |
| `concurrentKernels` | `1` | `1` | Multi-stream overlap works |
| `cooperativeLaunch` | **`0`** | `0` | Never rely on cooperative grid sync |
| `hostNativeAtomicSupported` | `1` | `0` | Mailbox atomics OK on `gfx1031` |
| `hasFloatAtomicAdd` | `1` | `1` | `scatter_add` atomicAdd works natively |
| `hasFunnelShift` | **`0`** | `0` | Rewrite `__funnelshift_r` → `__builtin_amdgcn_alignbit` |
| `hasSyncThreadsExt` | **`0`** | `0` | Avoid `__syncthreads_count`/`_and`/`_or` |
| FP32 Peak | 12.41 TFLOPS | 6.17 TFLOPS | Baseline |
| FP16 / `v_dot2_f32_f16` | **24.82 TFLOPS** (2× FP32) | 6.17 TFLOPS (**1:1 FP32**) | Disable `KINDI_P100_FP16_PROMPT` on `gfx803` |
| INT8 `dp4a` (`sdot4`) | **49.64 TOPS** (`v_dot4_i32_i8`) | **None** | `gfx1031`: `sdot4`; `gfx803`: scalar 4-mul (`KINDI_DP4A=0`) |
| INT8 mixed (`sudot4`) | **None** (RDNA3+ only) | **None** | Bias trick: `sdot4(a^0x80808080,b,c) + 128*sdot4(0x01010101,b,0)` |
| INT4 `sdot8` | **99.3 TOPS** (`v_dot8_i32_i4`) | **None** | Future optimization target for ternary kernels (§10.6) |
| WMMA / Matrix Cores | **None** (RDNA3+ only) | **None** | All `mma.sync` / `wmma` kernels routed to SIMT/dot4 paths |
| KFD `gfx_target_version` | `100301` | `80003` | Missing from `kindi/sched.py:48` (`{110501, 100300}`) |
| Emulated `compute_capability` | `"61"` (enables `dp4a`, skips `cc >= 75` TC) | `"52"` (disables `dp4a` & TC) | Override via `KINDI_HIP_CC` if needed |

---

## 3. Model Fit Matrix (All 13 Families)

Source: `kindi/families.json` (13 families: `bonsai-ternary`, `deepseek-v41`, `gemma4`, `inkling2`, `lfm3`, `minicpm5`, `nanbeige`, `nemotron-bolt`, `nemotron-lightning`, `qwen35moe-a3b`, `qwen38-27b`, `qwen4-35b-a3b`, `qwen4exp-flash-next`).

| Tier | Model / Checkpoint | Family | Engine | Approx Weight Size | RX 6700 XT (11.85 GB free) | RX 580 (8 GB) | Notes |
|---|---|---|---|---:|---|---|---|
| **T1** | `bonsai-2b` | `bonsai-ternary` | Ternary (`engine`/`tp`/`spec`) | 0.43 GB | Fits easily (IC-friendly!) | Fits easily | Entire active working set mostly hits 96 MB Infinity Cache on chunk tiles |
| **T1** | `bonsai-4b` | `bonsai-ternary` | Ternary (`engine`/`tp`/`spec`) | 0.95 GB | Fits easily | Fits easily | `C=2560` fails `C % 1024 == 0` in `tc_hip.cu` (`spec.py:362`) → uses `g5r`/`g5a` |
| **T1** | `bonsai-9b` | `bonsai-ternary` | Ternary (`engine`/`tp`/`spec`) | 2.00 GB | Fits easily | Fits easily | Add `gfx1031` to `PLAN_SMALL_HIP` (done by `patches.py`) |
| **T1** | `bonsai-27b` | `bonsai-ternary` | Ternary (`tp`/`spec`) | 5.95 GB | **Fits ONLY with `DUAL=0`** | Tight (small ctx) | **OOMs (~11.2 GB) if `KINDI_G5_DUAL=1` or `KINDI_TC_DUAL=1`!** |
| **T1** | `bonsai25-27b` | `bonsai-ternary` | Ternary (`tp`/`spec`) | 5.99 GB | **Fits ONLY with `DUAL=0`** | Tight (small ctx) | Leaves ~5.8 GB for KV + scratch when `DUAL=0` |
| **T1** | `nemotron-bolt-e4b` | `nemotron-bolt` | Gemma 4 (`gemma4.py`) | 4.22 GB | Fits | Fits | Uses `gemma4.cu` (`g4_dp4a` → `sdot4`) |
| **T1** | `gemma4` E4B Q6_K | `gemma4` | Gemma 4 (`gemma4.py`) | 6.33 GB | Fits | Tight (KV parking on) | Needs `cublas.gemmEx` enum translation (`gemma4.py:71`) |
| **T2** | `lfm3-1.7b` | `lfm3` | Nanbeige/Llama (`nanbeige.py`) | 1.10 GB | Fits (`NBQ_SIMT=1`) | Fits (scalar) | `lfm3.cu` has zero PTX; uses `nbq.cu` `NBQ_SIMT` |
| **T2** | `minicpm5-2.6b` | `minicpm5` | Nanbeige/Llama (`nanbeige.py`) | 1.56 GB | Fits (`NBQ_SIMT=1`) | Fits (scalar) | Uses `nbq.cu` `NBQ_SIMT=1` + `hipblasSgemm` |
| **T2** | `nemotron-lightning-30b` Q2_0 | `nemotron-lightning` | Lightning (`lightning.py`) | 9.47 GB | Fits (~2.3 GB left) | Offload / OOM | Set `KINDI_LT_TC=0` (emulated CC `"61"`) |
| **T3** | `inkling2-mini-iq2m` | `inkling2` | Inkling2 (`inkling2_gpu.py`) | 7.95 GB | Fits (~3.9 GB left) | OOM | Needs split HIP DLL replacing `gcc -lcudart` (§7.2) |
| **T4** | `nanbeige-33b` | `nanbeige` | Nanbeige (`nanbeige.py`) | 13.11 GB | Hybrid CPU/PCIe offload | Offload | Enable BIOS ReBAR/SAM (`isLargeBar=1`) for speedup |
| **T4** | `inkling2-mini` Q4_K_M | `inkling2` | Inkling2 (`inkling2_gpu.py`) | 16.61 GB | Hybrid offload | Offload | — |
| **T4** | `qwen38-27b` | `qwen38-27b` | Direct NVRTC (`qx_gpu.py`) | 16.81 GB | Hybrid offload | Offload | Requires ROCm PyTorch + `qx_bridge.py` (§7.1) |
| **T4** | `qwen36-35b-a3b` | `qwen35moe-a3b` | Direct NVRTC (`qx_gpu.py`) | 20.54 GB | MoE hot-expert offload | Offload | Hot experts on GPU, cold on `qx_cpu.c` (needs Win32 port) |
| **T4** | `ornith-1.5-35b-a3b` | `qwen35moe-a3b` | Direct NVRTC (`qx_gpu.py`) | 21.71 GB | MoE hot-expert offload | Offload | Same as above |
| **T4** | `qwen4-35b-a3b` | `qwen4-35b-a3b` | Direct NVRTC (`qx_gpu.py`) | 32.90 GB | MoE hot-expert offload | Offload | Same as above |
| **T4** | `qwen38-flash-next` | `qwen4exp-flash-next` | Direct NVRTC (`qx_gpu.py`) | 83.62 GB | MoE hot-expert offload | Offload | Same as above |
| **T5** | `deepseek-v4.1-flash` | `deepseek-v41` | Offline `nvcc` (`dsv41.py`) | 500.71 GB | Server-class offload | N/A | Offline `hipcc -ffp-contract=off -shared` (§7.3) |

---

## 4. Complete `.cu` / `.cuh` Kernel Inventory (All 33 Files)

Exact machine-verified inventory of all 33 device source files in `kindi/` (**28,213 lines**, **539 direct `__global__` functions** + **97 macro-expanded instantiations**).

### Group A — Core Ternary / 5-Trit Engine (CuPy + `gpudrv`)

| File | Lines | Direct `__global__` | Macro Insts | Feature Flags | Current HIP Status | `gfx1031` Strategy | `gfx803` Strategy |
|---|---:|---:|---:|---|---|---|---|
| `kindi.cu` | 2,543 | 60 | 12 | `HIP,dp4a,shfl,bperm,cvt,ldcv` | Partial HIP | Ready via `transpiler.py` (**fixes L2110 `k_attn_sq8d` bug!** + `__byte_perm`→`v_perm_b32`) | Same + scalar `kdp4a` (replaces `sudot4` L2065) + width-32 shuffles |
| `tc_hip.cu` | 292 | 13 | 0 | `HIP,dp4a,shfl` | Native HIP | Ready (`td_dot4` → `sdot4`); note `C % 1024 == 0` guard in `spec.py:362` | Replace `sudot4` L30 with scalar + width-32 shuffles |
| `tcf.cu` | 812 | 24 | 0 | `HIP,dp4a,shfl` | Native HIP (`_TCF_HIP` in `spec.py`) | Ready (`dp4a.s32.s32` L476 rewritten → `sdot4`) | Scalar `dp4a` + width-32 shuffles |
| `spec.cu` | 332 | 10 | 0 | `HIP,ldcv` | Native HIP | Ready (`ld.global.cv` already under `#if !KHIP`) | Ready |
| `chunk.cu` | 918 | 14 | 0 | `HIP,dp4a,shfl` | Native HIP | Ready | Width-32 `KSHFLX`/`KSHFL` |
| `chunk1.cu` | 634 | 8 | 0 | `HIP,shfl` | Native HIP | Ready (2-bit fallback path) | Width-32 `KSHFLX`/`KSHFL` |
| `f16p.cu` | 97 | 4 | 0 | `fp16.h` | CUDA header only | Strip `<cuda_fp16.h>`, use `compat.h` `__fp16` + `hipblasGemmEx` | Disable (`KINDI_P100_FP16_PROMPT=0`, 1:1 FP16 rate) |
| `dspine.cu` | 763 | 32 | 0 | `dp4a,shfl,fp16.h` | Gated `not is_hip` (`dspine.py:47`) | Strip `<cuda_fp16.h>`, rewrite `dp4a_` L647 → `sdot4`; unlock `dspine.py:47` to enable 27B drafter | Scalar `dp4a` + width-32 shuffles |

### Group B — CUDA-Only Tensor-Core Alternatives (Skipped Under HIP)

| File | Lines | Direct | Macro | Feature Flags | Replacement on AMD (`gfx1031` & `gfx803`) |
|---|---:|---:|---:|---|---|
| `tc.cu` | 694 | 20 | 0 | `mma,cpa,shfl,bperm,cvt` | Replaced by `tc_hip.cu` (already selected by `spec.py:161` when `is_hip=True`) |
| `tcp.cu` | 425 | 10 | 0 | `dp4a,shfl,bperm,cvt` | Pascal `sm_61` path — disabled when `is_hip=True` (`tc.py:54`) |
| `tca.cu` | 253 | 1 | 0 | `mma,cpa,shfl,cvt` | Ampere `sm_80` `cp.async` — disabled (`tc.py:29`) |
| `tcl.cu` | 111 | 0 | 8 | `dp4a,bperm` | `sm_60` lane-table path — disabled (`tc.py:80`) |
| `gemma4_tc.cu` | 92 | 0 | 1 | `mma,dp4a` | CUDA `mma.sync` — skipped under HIP (`gemma4.py:56` sets `cc="hip"`) |

### Group C — Gemma 4 / Bolt Engine (CuPy + hipBLAS)

| File | Lines | Direct | Macro | Feature Flags | Current HIP Status | `gfx1031` Strategy | `gfx803` Strategy |
|---|---:|---:|---:|---|---|---|---|
| `gemma4.cu` | 1,574 | 55 | 7 | `HIP,dp4a,wmma,shfl,bperm,ldcv,fp16.h` | Partial HIP (RDNA2 `sdot4` at L272, RDNA3 WMMA at L1497/1540) | Strip `<cuda_fp16.h>`, WMMA skipped (`!__gfx11xx__`), `g4_dp4a` → `sdot4`, translate `cublas.gemmEx` | Replace `sudot4` L274 with scalar, width-32 shuffles, tiled fallback HGEMM |

### Group D — Nanbeige / MiniCPM5 / LFM3 Llama-GGUF Engine (CuPy + hipBLAS)

| File | Lines | Direct | Macro | Feature Flags | `gfx1031` Strategy | `gfx803` Strategy |
|---|---:|---:|---:|---|---|---|
| `nbq.cu` | 746 | 20 | 10 | `dp4a,shfl,fp16.h` | Strip `<cuda_fp16.h>`, rewrite `dp4a` L21 → `sdot4`, compile with **`NBQ_SIMT=1`** (`nbq.cu:31`) | Same + scalar `dp4a` + width-32 shuffles |
| `nbq_k35.cu` | 399 | 4 | 18 | `dp4a,shfl,bperm` | Kepler dequant+SGEMM fallback; ready via `transpiler.py` (`__byte_perm`→`v_perm_b32`) | Useful fallback when no `sdot4` |
| `nbq_mm.cu` | 471 | 4 | 8 | `mma,ldm,dp4a` | Guard out `mma.sync`/`ldmatrix` via `NBQ_SIMT=1`; L284 `prefetch.global.L2` stripped automatically | Use `NBQ_SIMT=1` / `nbq_k35.cu` |
| `nbq_mvn.cu` | 187 | 2 | 2 | `shfl` | Ready via `compat.h` | Width-32 shuffles |
| `nbq_fa.cu` | 294 | 0 | 12 | `mma,ldm,shfl` | Skip CUDA TC flash-attn (guarded by `cc >= 75`); use `nbq.cu` SIMT attention | Same (emulated `cc="52"`) |
| `nbq_tcv.cu` | 123 | 1 | 6 | `ldm,dp4a,shfl` | Skip (`cc >= 75` TC verify) | Skip |
| `nbq_q8kv.cu` | 168 | 1 | 4 | `dp4a,shfl` | Ready (`sdot4`) | Scalar `dp4a` + width-32 shuffles |
| `nbq_mtp.cu` | 76 | 4 | 0 | `shfl` | Ready via `compat.h` | Width-32 shuffles |
| `lfm3.cu` | 146 | 6 | 0 | none | Compiles out of the box | Compiles out of the box |

### Group E — Nemotron-H Lightning MoE Q2_0 Engine (CuPy + hipBLAS)

| File | Lines | Direct | Macro | Feature Flags | `gfx1031` Strategy | `gfx803` Strategy |
|---|---:|---:|---:|---|---|---|
| `lightning.cu` | 1,367 | 32 | 0 | `dp4a,shfl,fp16.h` | Strip `<cuda_fp16.h>`, rewrite `lt_dp4a` L32 → `sdot4`; `emulated_cc="61"` selects this path | Scalar `lt_dp4a` (`emulated_cc="52"`) + width-32 shuffles |
| `lightning_k35.cu` | 499 | 11 | 0 | `dp4a,bperm` | Ready (`__byte_perm`→`v_perm_b32`) | Selected automatically when `cc < 61` (`lightning.py:112`) |
| `lightning_tc.cu` | 444 | 4 | 0 | `mma,ldm,shfl,cvt,fp16.h` | Skip (`KINDI_LT_TC=0` + `emulated_cc="61"`) | Skip |

### Group F — Direct-NVRTC / PyTorch & Offline-`nvcc` Engines

| File | Lines | Direct | Macro | Feature Flags | `gfx1031` Strategy | `gfx803` Strategy |
|---|---:|---:|---:|---|---|---|
| `qx_gpu.cu` | 3,880 | 75 | 9 | `mma,ldm,cpa,dp4a,shfl,fshr,bperm,cvt` | Guard `mma.sync`/`ldmatrix`/`cp.async` branches (`L1086/1613/2834/3080-3102`); `transpiler.py` already rewrites `dp4a_us` L1304, `cvt.rn.f16x2`, `globaltimer` L3718, 6× `__funnelshift_r`, 6× `__byte_perm` | Same + scalar `dp4a`/`dp4a_us` + width-32 shuffles |
| `lora_qx.cu` | 68 | 2 | 0 | `shfl` | Compiles cleanly via `compat.h` | Width-32 shuffles |
| `moeaccel.cuh` | 62 | 3 | 0 | `ldcv` | `__ldcv` L60 → `__kindi_ldcv`, `__nanosleep` L48 → `s_sleep(2)` | Same |
| `inkling2_gpu.cu` | 5,256 | 45 | 0 | `dp4a,shfl,cvt` | Transpiles cleanly (`strip-cuda-header`, `dp4a`, `cvt.f32.f16`, `cvt.rn.f16`); host side needs HIP DLL replacing `gcc -lcudart` (§7.2) | Scalar `dp4a` + width-32 shuffles |
| `dsv41_gpu.cu` | 849 | 11 | 0 | `mma,cpa,dp4a,shfl,fp16.h` | Offline `hipcc -ffp-contract=off -shared`; disable `mma`/`cp.async` blocks | N/A (500 GB model) |
| `dsv41_gpu2.cu` | 478 | 3 | 0 | `dp4a,shfl,bperm,fp16.h` | Offline `hipcc -ffp-contract=off -shared`; `__dp4a` → `sdot4` | N/A |
| `dsv41_gpu_fwd.cuh` | 3,160 | 60 | 0 | `mma,dp4a,shfl,vote` | Offline `hipcc`; disable `mma` blocks + `__ballot_sync` helper | N/A |

*Total: 33 files, 28,213 lines, 539 direct `__global__` + 97 macro instantiations.* (Plus 2 inline Python kernel sources: `kindi/cluster.py:20` `deq` and `kindi/mtp.py:151,154` `SRC` + `silumul`.)

---

## 5. Exhaustive PTX & CUDA Intrinsic → HIP / AMDGCN Replacement Table

Every non-standard PTX statement and CUDA intrinsic across all 33 `.cu/.cuh` files and 2 inline `.py` kernels is handled in `kindi_hip/compat.h` + `kindi_hip/transpiler.py`:

| CUDA PTX / Intrinsic | Exact Sites (`file:line`) | `gfx1031` (RDNA2, wave32) Replacement | `gfx803` (Polaris, wave64) Replacement | Bit-Exact? |
|---|---|---|---|---|
| `asm("dp4a.s32.s32 %0,%1,%2,%3;")` | `kindi.cu:2067`, `gemma4.cu:276`, `tcf.cu:476`, `dspine.cu:647`, `lightning.cu:32`, `nbq.cu:21`, `inkling2_gpu.cu:120` | `__builtin_amdgcn_sdot4(a, b, c, false)` (`v_dot4_i32_i8`) | 4× `(signed char)` multiply-add (`__kindi_dp4a_scalar`) | **Yes** |
| `__dp4a(a, b, c)` | `qx_gpu.cu`, `inkling2_gpu.cu:380+`, `dsv41_gpu.cu:175+`, `dsv41_gpu2.cu:46` | `__kindi_dp4a_ss(a, b, c)` → `sdot4` | `__kindi_dp4a_scalar(a, b, c)` | **Yes** |
| `asm("dp4a.u32.s32 ...")` (`dp4a_us`) | `qx_gpu.cu:1304` | **Bias trick (exact for all `u8×s8`):**<br>`sdot4(a ^ 0x80808080u, b, c) + (sdot4(0x01010101, b, 0) << 7)`<br>*(Or single `sdot4(a, b, c, false)` when all bytes of `a ≤ 127`, e.g. ternary `0/1/2`, Q4_K `0..15`, Q5_K `0..31`, Q6_K `0..63`!)* | 4× `(unsigned char) * (signed char)` add | **Yes** (verified on all corner pairs + 2,000 random 32-bit vectors) |
| `__builtin_amdgcn_sudot4(...)` | `kindi.cu:2065`, `gemma4.cu:274`, `tc_hip.cu:30` | Not supported on RDNA2 (`#elif KHIP` skipped for `gfx103x`, guarded by transpiler) | **FAILS TO COMPILE unless replaced** → `__kindi_dp4a_scalar` | **Yes** |
| `__byte_perm(x, y, s)` / `prmt.b32` | `kindi.cu:199-202,290-293,2209`, `gemma4.cu:766`, `nbq_k35.cu`, `lightning_k35.cu`, `qx_gpu.cu`, `dsv41_gpu2.cu`, `tcp.cu`, `tcl.cu`, `tc.cu` | If `(s & 0x8888u) == 0`: expand 4 nibbles→4 bytes, call **`__builtin_amdgcn_perm(y, x, sel)`** (note operand swap: `src0=hi=y`, `src1=lo=x` → single `v_perm_b32`). Else sign-ext nibble loop. | Same (`v_perm_b32` exists since GCN 3 / `gfx803`!) | **Yes** |
| `__funnelshift_r(lo, hi, sh)` | `qx_gpu.cu` (6 sites, `L241/267/282-284/...`) | **`__builtin_amdgcn_alignbit(hi, lo, sh & 31u)`** (`v_alignbit_b32`). Mandatory because `hasFunnelShift=0`! | Same (`v_alignbit_b32` exists on GCN) | **Yes** |
| `__funnelshift_l(lo, hi, sh)` | Defensive compat | `s==0 ? hi : ((hi<<s) \| (lo>>(32-s)))` | Same | **Yes** |
| `asm("cvt.f32.f16 %0, %1;")` | `kindi.cu:38`, `cluster.py:20`, `inkling2_gpu.cu:139`, `qx_gpu.cu:46`, `tc.cu`, `tcp.cu`, `lightning_tc.cu` | `union { u16 u; __fp16 f; }` → `(float)cv.f` (`v_cvt_f32_f16`) | Same | **Yes** |
| `asm("cvt.rn.f16.f32 %0, %1;")` | `kindi.cu`, `inkling2_gpu.cu:145`, `qx_gpu.cu:51` (+ nested expr), `tca.cu` | `(__fp16)x` (`v_cvt_f16_f32`, round-to-nearest-even) | Same | **Yes** |
| `asm("cvt.rn.f16x2.f32 %0,%1,%2;")` | `qx_gpu.cu`, `tca.cu` | `((u32)f2h(hi) << 16) \| f2h(lo)` | Same | **Yes** |
| `#include <cuda_fp16.h>` | `dspine.cu`, `f16p.cu`, `gemma4.cu`, `inkling2_gpu.cu`, `lightning.cu`, `lightning_tc.cu`, `nbq.cu`, `dsv41_gpu*.cu` | Stripped in-memory; replaced by `compat.h` Clang built-in `__fp16` (or `<hip/hip_fp16.h>` with `KINDI_HIP_USE_SYSTEM_FP16=1`) | Same | **Yes** |
| `__shfl*_sync(mask, v, o)` & `KSHFL*` | `kindi.cu:6-7`, `tc_hip.cu:21-23`, `chunk.cu`, `chunk1.cu`, `gemma4.cu`, `mtp.py:61,76,81,124`, `lora_qx.cu`, `nbq*.cu`, `lightning.cu`, `dspine.cu`, `inkling2_gpu.cu`, `qx_gpu.cu` | `__shfl_xor(v, o, 32)` / `__shfl(v, l, 32)` / `__shfl_up(v, d, 32)` / `__shfl_down(v, d, 32)` | **Explicit `, 32` width REQUIRED** (omitting it defaults to `warpSize=64` and silently corrupts lanes 32..63!) | **Yes** |
| `__ballot_sync` / `__any_sync` / `__all_sync` / `__activemask` | `qx_gpu.cu`, `dsv41_gpu_fwd.cuh` | `((unsigned int)__ballot(pred)) & mask` | Extract low/high 32 bits of 64-bit `__ballot(pred)` using `(threadIdx.x & 32)` | **Yes** |
| `ld.global.cv.*` / `__ldcv(p)` | `kindi.cu` (`#if !KHIP`), `gemma4.cu` (`#if !KHIP`), `spec.cu` (`#if !KHIP`), `moeaccel.cuh:60` | `__builtin_nontemporal_load(p)` (fallback `*(const volatile T*)p`) + `__threadfence_system()` | Same | **Yes** |
| `asm volatile("mov.u64 %0, %%globaltimer;")` | `qx_gpu.cu:3718` (`k_ts`) | `__builtin_amdgcn_s_memrealtime()` (fallback `clock64()`) | Same | Counter units differ (see `wallClockRate` attr `10017`) |
| `asm volatile("prefetch.global.L2 [%0];")` | `nbq_mm.cu:284` | No-op `(void)(ptr);` | No-op | **Yes** |
| `__nanosleep(ns)` | `moeaccel.cuh:48` (`#if __CUDA_ARCH__ >= 700`) | `__builtin_amdgcn_s_sleep(2)` | Same | N/A (poll backoff) |
| `__vsub4(a, b)` | `gemma4.cu:267` | Already guarded by `#if KHIP` SWAR bit-twiddle at `gemma4.cu:265` | Same | **Yes** |
| `bar.sync 1, 512` | `kindi.cu` (`#if !KHIP`) | Already replaced by `__syncthreads()` in `#if KHIP` branch | Same | **Yes** |
| `mma.sync` / `ldmatrix.sync` / `cp.async` | `tc.cu`, `tca.cu`, `gemma4_tc.cu`, `lightning_tc.cu`, `nbq_mm.cu`, `nbq_fa.cu`, `nbq_tcv.cu`, `qx_gpu.cu` (`L1086/1613/2834/3080-3102`), `dsv41_gpu*.cu` | **No hardware equivalent on `gfx1031`** → route to `tc_hip.cu`, `NBQ_SIMT=1`, `lightning.cu` `sdot4`, `gemma4.cu` `g4_dp4a` | Same (scalar paths) | Equivalent float/int accumulation |
| `__builtin_amdgcn_wmma_*` | `gemma4.cu:1497,1540` | RDNA3+ (`gfx11xx`) only — skipped on `gfx1031` | Skipped on `gfx803` | — |

### Fact-Check: `sdot4`/`sdot8` vs `sudot4`/`sudot8` on RDNA2 (`gfx1031`)

> **Important correction to secondary docs / summaries:** Some summaries state that RDNA2 supports `__builtin_amdgcn_sudot4`/`sudot8` and lacks `sdot4`/`sdot8`. In upstream **LLVM AMDGPU (`BuiltinsAMDGPU.td` / `AMDGPU.td`)**, that is reversed:
> - `__builtin_amdgcn_sdot4` (`v_dot4_i32_i8`) & `__builtin_amdgcn_sdot8` (`v_dot8_i32_i4`) require **`dot1-insts`** → **PRESENT on `gfx1030`/`gfx1031` (RDNA2)!**
> - `__builtin_amdgcn_udot4` (`v_dot4_u32_u8`) & `__builtin_amdgcn_udot8` (`v_dot8_u32_u4`) require **`dot7-insts`** → **PRESENT on `gfx1030`/`gfx1031`!**
> - `__builtin_amdgcn_fdot2` (`v_dot2_f32_f16`) requires **`dot10-insts`** → **PRESENT on `gfx1030`/`gfx1031`!** *(Clang 22/23 breaking change: LLVM PR #174527 & #176033 switched `__builtin_amdgcn_fdot2` operands from `__fp16` to **`_Float16`** `ext_vector_type(2)`; `_khip_hgemm_col` in `kindi_hip/cupy_shim.py` switches on `__clang_major__ >= 22`.)*
> - `__builtin_amdgcn_sudot4` (`v_dot4_i32_iu8`) & `__builtin_amdgcn_sudot8` (`v_dot8_i32_iu4`) require **`dot8-insts`** → **RDNA3 (`gfx11xx`) / RDNA4 (`gfx12xx`) ONLY** (calling `sudot4` on `gfx1031` fails compilation with `needs target feature dot8-insts`).
>
> Run `python -m kindi_hip smoke --probe-builtins` on `C:\Rocm10` to verify Clang `23.0.0git`'s live acceptance of every builtin (`sdot4`, `udot4`, `sdot8`, `udot8`, `sudot4`, `sudot8`, `fdot2`, `raw_ptr_buffer_load_lds`).

### Proof of `dp4a_us` Bias Trick (`kindi_hip/compat.h`)

For any unsigned byte $u_i \in [0, 255]$ and signed byte $s_i \in [-128, 127]$, flipping the MSB gives two's-complement signed byte $u'_i = \text{int8}(u_i \oplus \text{0x80}) = u_i - 128 \in [-128, 127]$. Therefore:
$$c + \sum_{i=0}^{3} u_i s_i = \underbrace{\left(c + \sum_{i=0}^{3} (u_i - 128)\,s_i\right)}_{\texttt{sdot4(a \^{} 0x80808080u, b, c, false)}} + 128 \cdot \underbrace{\left(\sum_{i=0}^{3} 1 \cdot s_i\right)}_{\texttt{sdot4(0x01010101, b, 0, false)}}$$
Because `v_dot4_i32_i8` accumulates in 32-bit signed integer and $|4 \times (-128) \times (-128)| = 65{,}536 \ll 2^{31}$, intermediate overflow is impossible. Cost: **2 instructions** (`2 × v_dot4_i32_i8` + 1 `v_lshl_add_u32`), or **1 instruction** whenever the quantized weight format already obeys $u_i \le 127$ (`__kindi_dp4a_u7s`).

---

## 6. Python Module, CuPy, hipBLAS, Driver & OS API Replacement Map

### 6.1 CuPy Top-Level API Surface (`cupy` — imported by 29 files)

| Category | Exact Symbols Audited Across `kindi/**/*.py` | `kindi_hip/cupy_shim.py` Implementation |
|---|---|---|
| Kernel Compilation | `RawModule`, `RawKernel`, `ElementwiseKernel` | `hipRTC` + `transpiler.py` + atomic SHA-256 `.hsaco` disk cache + `hipModuleLoadData` / `hipModuleGetFunction` (exposes `.ptr`!) |
| Memory Pools | `get_default_memory_pool`, `get_default_pinned_memory_pool` | Bucketed per-device `MemoryPool` (1/8th power-of-2 large granularity + GC/flush OOM retry) & `PinnedMemoryPool` |
| Array Construction | `ndarray`, `empty`, `empty_like`, `zeros`, `zeros_like`, `ones`, `full`, `asarray`, `ascontiguousarray`, `asnumpy`, `arange`, `concatenate`, `copyto` | GPU `MemoryPointer`-backed `ndarray`; zero-copy slicing/reshape/view/transpose; D2D `hipMemcpyAsync` for `copyto` & `copy()`; `hipMemsetAsync` for `zeros`/`fill(0)` |
| Dtypes & Constants | `float16`, `float32`, `int8`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `inf`, `nan` | Aliased to NumPy dtypes & `math.{inf,nan}` |
| Math / Cold Ops | `abs`, `add`, `argmax`, `argpartition`, `argsort`, `clip`, `cumsum`, `exp`, `flatnonzero`, `isfinite`, `isin`, `linalg.norm`, `log`, `matmul`, `maximum`, `nonzero`, `rint`, `sqrt`, `unique`, `where` | `matmul` (2D float32 `≥65536` MACs) dispatches to `hipblasSgemm`/tiled HIP SGEMM; cold sampling/clustering ops bridge cleanly via NumPy |
| `cupyx` | `cupyx.scatter_add` (`cluster.py:73`, `gemma4.py:942`), `cupyx.empty_pinned` (`gemma4_cache.py:71`) | GPU `_khip_scatter_add_{f32,i32}` (`atomicAdd`); `empty_pinned` returns `hipHostMalloc`-backed NumPy view tied via `weakref.finalize` |

### 6.2 `cupy.cuda.*` Submodules & Runtime Functions

| Submodule / Class | Symbols Used | Direct HIP Equivalent |
|---|---|---|
| `cupy.cuda.Device` | `.id`, `.use()`, context manager, `.synchronize()`, `.compute_capability` | `hipGetDevice`, `hipSetDevice`, `hipDeviceSynchronize`, `profile.emulated_cc` (`"61"` / `"52"`) |
| `cupy.cuda.Stream` | `Stream.null`, `non_blocking`, `.ptr`, `.use()`, `with s:`, `.synchronize()`, `.record()`, `.wait_event()`, `begin_capture`, `end_capture`, `get_current_stream()` | `hipStreamCreateWithFlags`, `hipStreamDestroy`, `hipStreamSynchronize`, `hipStreamWaitEvent`, `hipStreamBeginCapture`, `hipStreamEndCapture` |
| `cupy.cuda.Event` | `.record()`, `.synchronize()`, `.done`, `get_elapsed_time(a, b)` | `hipEventCreateWithFlags`, `hipEventRecord`, `hipEventSynchronize`, `hipEventQuery`, `hipEventElapsedTime` |
| `cupy.cuda.memory` | `OutOfMemoryError`, `MemoryPointer`, `MemoryPool`, `UnownedMemory`, `using_allocator` | `hipMalloc`, `hipFree`, `hipMemcpy*`, `hipMemset*` |
| `cupy.cuda.PinnedMemory*` | `PinnedMemory(size, flags)`, `alloc_pinned_memory(size)` | `hipHostMalloc` + `hipHostGetDevicePointer` wrapped in C `ctypes.Array` subtype so **`np.frombuffer(alloc_pinned_memory(n), ...)` works on Python 3.8–3.14** (`lightning.py:312,345,526,929`, `nanbeige.py:336,505,781,819,1020,1195,1300`) |
| `cupy.cuda.driver` | `funcSetAttribute(fn, attr, val)` (`nanbeige.py:115`) | `hipFuncSetAttribute` |
| `cupy.cuda.device` | `get_cublas_handle()` | Per-device lazy `hipblasCreate()` handle |
| `cupy.cuda.compiler` | `_kindi_arch_fix` flag (`engine.py:26`) | Set to `True` |
| `cupy.cuda.function` | `Module`, `Function` (`tc.py:12`) | `RawModule`, `_HipFunction` |
| `cupy.cuda.nvrtc` | `getVersion()` (`container.py:333`) | `hiprtcVersion(&maj, &min)` |
| `cupy.cuda.runtime` | `is_hip=True`, `getDeviceCount`, `getDevice`, `setDevice`, `deviceSynchronize`, `runtimeGetVersion`, `memGetInfo`, `getDeviceProperties`, `deviceGetPCIBusId`, `malloc`, `free`, `hostAlloc`, `hostAllocMapped=2`, `hostAllocPortable=1`, `memcpy`, `memcpyAsync`, `memcpyHostToDevice=1`, `memcpyDeviceToHost=2`, `memcpyPeerAsync`, `cudaStreamEndCapture`, `cudaGraphInstantiate` | Direct `hip*` 1:1 mappings in `rocm.py` / `cupy_shim.py` |

### 6.3 ABI-Stable `hipDeviceAttribute_t` Table (Why NOT raw `hipGetDeviceProperties`!)

> **CRITICAL ABI WARNING:** ROCm 6.0+ changed `hipDeviceProp_t` layout (`hipGetDevicePropertiesR0600`). Calling unversioned `hipGetDeviceProperties` via `ctypes` on ROCm 6/7/10 fills the legacy pre-6.0 struct and leaves `gcnArchName` shifted/empty; conversely, ROCm 5.7 (needed for `gfx803` on Windows) only exports unversioned `hipGetDeviceProperties`!

`kindi_hip/rocm.py` queries all numeric fields using **ABI-stable `hipDeviceGetAttribute(int* val, hipDeviceAttribute_t attr, int dev)`** (exact enum integers verified against upstream `hip_runtime_api.h`):

| Attribute Enum | Int | Field Populated |
|---|---:|---|
| `hipDeviceAttributeCanMapHostMemory` | `3` | `canMapHostMemory` |
| `hipDeviceAttributeClockRate` | `5` | `clockRate` (kHz) |
| `hipDeviceAttributeConcurrentKernels` | `8` | `concurrentKernels` |
| `hipDeviceAttributeCooperativeLaunch` | `10` | `cooperativeLaunch` |
| `hipDeviceAttributeHostNativeAtomicSupported` | `15` | `host_native_atomic` |
| `hipDeviceAttributeIntegrated` | `16` | `integrated` |
| `hipDeviceAttributeL2CacheSize` | `19` | `l2CacheSize` (bytes) |
| `hipDeviceAttributeComputeCapabilityMajor` | `23` | `major` (`10` on `gfx1031`, `8` on `gfx803`) |
| `hipDeviceAttributeMaxThreadsPerBlock` | `56` | `maxThreadsPerBlock` |
| `hipDeviceAttributeMaxThreadsPerMultiProcessor` | `57` | `maxThreadsPerMultiProcessor` |
| `hipDeviceAttributeMemoryBusWidth` | `59` | `memoryBusWidth` (bits) |
| `hipDeviceAttributeMemoryClockRate` | `60` | `memoryClockRate` (kHz) |
| `hipDeviceAttributeComputeCapabilityMinor` | `61` | `minor` (`3` on `gfx1031`, `0` on `gfx803`) |
| `hipDeviceAttributeMultiprocessorCount` | `63` | `multiProcessorCount` (`20` WGPs on `gfx1031`, `36` CUs on `gfx803`) |
| `hipDeviceAttributeMaxRegistersPerBlock` | `71` | `regsPerBlock` |
| `hipDeviceAttributeMaxSharedMemoryPerBlock` | `74` | `sharedMemPerBlock` (65536) |
| `hipDeviceAttributeSharedMemPerMultiprocessor` | `76` | `sharedMemPerMultiprocessor` (131072 / 65536) |
| `hipDeviceAttributeWarpSize` | `87` | `warpSize` (`32` on `gfx1031`, `64` on `gfx803`) |
| `hipDeviceAttributeIsLargeBar` | `10011` | `isLargeBar` (ReBAR/SAM flag) |
| `hipDeviceAttributePhysicalMultiProcessorCount` | `10015` | `physical_mp_count` (`40` CUs on `gfx1031`) |
| `hipDeviceAttributeWallClockRate` | `10017` | `wallClockRate` (kHz) |

`gcnArchName` is read via `hipGetDevicePropertiesR0600` (with fallback to `hipGetDeviceProperties` for HIP 5.7) into a 4,096-byte zeroed buffer scanned past `name[256]` for `gfx[0-9a-f]+`, with fallbacks to `hipInfo.exe` and `KINDI_HIP_ARCH`.

### 6.4 `rocBLAS` vs `hipBLAS` vs `hipBLASLt` on `gfx1031` — Avoiding the Fatal `std::abort()`!

> **CRITICAL REALITY CHECK (RX 6700 XT & RX 580):**
> 1. On AMD ROCm, **`hipBLAS` is NOT a separate GEMM engine** — `hipblas.dll` / `libhipblas.dll` is only a thin marshalling wrapper over **`rocblas.dll`** (`rocBLAS` → Tensile or `hipBLASLt`). Calling **`rocblas.dll` directly** removes one DLL hop (`libhipblas.dll` vs `hipblas.dll` naming split in ROCm 7.1+/TheRock) and avoids hipBLAS v1 vs v2 enum churn (`rocBLAS` enums have been frozen since 0.8!).
> 2. **`hipBLASLt` ships ZERO `gfx103x` kernels**! Leaving it active in ROCm 7/10 causes `CUBLAS_STATUS_INTERNAL_ERROR` or ~1 ms/call uncached empty heuristic rescans (`ROCm/rocm-libraries#17011`). `kindi_hip/patches.py` defaults **`ROCBLAS_USE_HIPBLASLT=0`** **only** on RDNA2, RDNA1, Polaris, and Vega (leaving it unset on `gfx12xx`, where forcing `=0` causes a ~7.5× batched GEMM regression in rocBLAS 5.7, `ROCm/TheRock#7881`).
> 3. **Missing `TensileLibrary` causes `std::abort()` (`SIGABRT`) — NOT a return code!** If `rocblas/library/` ships `TensileLibrary_lazy_gfx1030.dat` and **0** `gfx1031` (or `gfx10-3-generic` / `.kpack`) files, calling `rocblas_sgemm` / `hipblasGemmEx` **immediately terminates Python** (`rocBLAS error: Cannot read .../TensileLibrary.dat: No such file or directory for GPU arch : gfx1031 — Aborted`).
> 4. **`HSA_OVERRIDE_GFX_VERSION` IS IGNORED ON WINDOWS!** Windows ROCm/TheRock builds use **PAL** (`-DROCCLR_ENABLE_PAL=1 -DROCCLR_ENABLE_HSA=0`), not HSA (`ROCm/TheRock#1719`). Setting `HSA_OVERRIDE_GFX_VERSION=10.3.0` only tricks `rocBLAS` on **Linux HSA** (where host device binaries must also include `gfx1030`). Renaming/symlinking `gfx1030` `.dat` files to `gfx1031` stops the abort only to fail every GEMM with `status 6 (internal_error)`.
> 5. **Raw cuBLAS literals trap:** `kindi/gemma4.py:71` passes hardcoded cuBLAS integers (`transa=1, transb=0, Atype=2, Ctype=0, compute=0, algo=99`), and `kindi/chunk.py:101-104` passes `R16=2, ct=64, algo=-1`.

| Concept | cuBLAS Value | **Direct `rocBLAS` (preferred)** | hipBLAS v1 (`hipblasGemmEx`) | hipBLAS v2 (`hipblasGemmEx_v2`) |
|---|---:|---:|---:|---:|
| `OP_N` | `0` | **`111`** (`rocblas_operation_none`) | `111` | `111` |
| `OP_T` | `1` | **`112`** (`rocblas_operation_transpose`) | `112` | `112` |
| `OP_C` | `2` | **`113`** (`rocblas_operation_conjugate_transpose`) | `113` | `113` |
| `R_32F` | `0` | **`151`** (`rocblas_datatype_f32_r`) | `151` | `0` (`HIP_R_32F`) |
| `R_16F` | `2` | **`150`** (`rocblas_datatype_f16_r`) | `150` | `2` (`HIP_R_16F`) |
| `COMPUTE_16F` | `2` or `64` | **`150`** (`rocblas_datatype_f16_r`) | `150` | `0` (`HIPBLAS_COMPUTE_16F`) |
| `COMPUTE_32F` | `0` or `68` | **`151`** (`rocblas_datatype_f32_r`) | `151` | `2` (`HIPBLAS_COMPUTE_32F`) |
| `algo` | `-1` or `99` | **`0`** (`rocblas_gemm_algo_standard`, `D == C`) | `160` | `160` |

**`kindi_hip` BLAS selection chain (`KINDI_HIP_BLAS=auto|rocblas|hipblas|fallback`):**
1. Pre-flight **`check_rocblas_tensile_support()`** inspects `ROCBLAS_TENSILE_LIBPATH` / `<rocm_root>/bin/rocblas/library` for `*gfx1031*`, `*gfx10-3-generic*`, `.kpack` bundles, or (Linux only) sibling `gfx1030` with `HSA_OVERRIDE_GFX_VERSION=10.3.0`.
2. If Tensile blobs for *other* arches exist and **zero** cover this GPU → automatically engages the built-in **64×64 register-tiled HIP GEMM fallback** (`4×4` outputs/thread, `+1` bank-conflict-free LDS padding, and native **`__builtin_amdgcn_fdot2`** `v_dot2_f32_f16` on RDNA2/3/4!) **before** `rocBLAS` can `std::abort()`.
3. Otherwise calls **direct `rocblas.dll`** (`rocblas_sgemm` / `rocblas_gemm_ex`) → falls back to **`hipblas.dll` / `libhipblas.dll`** → falls back to built-in 64×64 HIP GEMM on any runtime error.
4. For full ~25 TFLOPS native `rocBLAS` on Windows `gfx1031`, keep `rocblas/library/` from a **TheRock `gfx103X` build** (note: `kindi_hip` auto-exports `ROCBLAS_TENSILE_LIBPATH` when found).

### 6.5 Windows DLL & Linux Shared Library Discovery (`kindi_hip/rocm.py`)

| Library | Windows Search Names (newest first) | Linux Search Names (newest first) | Override Env Var |
|---|---|---|---|
| HIP Runtime | `amdhip64_1*.dll`, `amdhip64_7*.dll`, `amdhip64_6*.dll`, `amdhip64_*.dll`, `amdhip64.dll` | `libamdhip64.so.1*`, `.7*`, `.6*`, `.5*`, `.so` | `KINDI_HIP_LIB` |
| hipRTC JIT | `hiprtc1*.dll`, `hiprtc0*.dll`, `hiprtc_*.dll`, `hiprtc.dll` | `libhiprtc.so.1*`, `.7*`, `.6*`, `.5*`, `.so` | `KINDI_HIPRTC_LIB` |
| **rocBLAS (pref.)** | `rocblas.dll`, `rocblas*.dll`, `librocblas*.dll` | `librocblas.so.5*`, `.4*`, `.3*`, `.0*`, `.so` | `KINDI_ROCBLAS_LIB` |
| hipBLAS (alt.) | `hipblas.dll`, **`libhipblas.dll`**, `hipblas_*.dll`, `libhipblas_*.dll` | `libhipblas.so.3*`, `.2*`, `.1*`, `.so` | `KINDI_HIPBLAS_LIB` |

Windows root probe order: `KINDI_ROCM_PATH` → `ROCM_PATH` → `HIP_PATH` → `HIP_PATH_*` (e.g. `HIP_PATH_101`) → `hipInfo.exe` parent → `C:\Rocm10` → `C:\ROCm` → `C:\opt\rocm` → `C:\Program Files\AMD\ROCm\*` (newest first) → `PATH` → `System32` (registers directory with `os.add_dll_directory()`).

### 6.6 All `is_hip` Branches & `compute_capability` Call Sites in `kindi/`

- **`is_hip` (37 lines across 11 files):** `cache.py:804` (`_PARK_DEFAULT="1"`), `chunk.py:139,269,354`, `chunk1.py:59`, `dspine.py:47`, `engine.py:26,71,641`, `gemma4.py:16,56`, `gpudrv.py:16`, `spec.py:66,74,139,161,331,353,362,640,675,714,1771`, `tc.py:29,36,54,70,80`, `tc_turing.py:48`, `tp.py:118,136,150,169,191,361,362,445,652`.
- **`compute_capability` (6 files):**
  - `__main__.py:390` — informational print only.
  - `engine.py:28,33` — skipped because `is_hip=True`.
  - `gemma4.py:56` — skipped because `is_hip=True` (sets `cc="hip"`).
  - `lightning.py:112` — `cc < 61` → `lightning_k35.cu`, `cc >= 75` → `lightning_tc.cu`. Returning **`"61"` on `gfx1031`** picks `sdot4`; **`"52"` on `gfx803`** picks `lightning_k35`!
  - `nanbeige.py:162,290,305` — same pattern: `"61"` enables `dp4a` without triggering `sm_75` `mma.sync`.

### 6.7 Complete OS / Linux-Only Dependency Audit Across All 60 Relevant `.py` Files

| File(s) | Linux / NVIDIA Dependency | Status / Replacement |
|---|---|---|
| `kindi/gpudrv.py:27` | Hardcodes `libamdhip64.so` on HIP, `nvcuda.dll` on Windows | **Handled:** `rocm.py` exports `KINDI_HIP_LIB=<resolved amdhip64*.dll>` |
| `kindi/cards.py` | Reads `/sys/class/kfd` & runs `nvidia-smi` | **Handled:** `patches.py` hooks `amd_arch()` to `rocm.query_device()` |
| `kindi/sched.py:48` | Reads `/sys/class/kfd` for `{110501, 100300}`; calls `hipSetDeviceFlags(4)` | **Handled:** `patches.py` sets `KINDI_BLOCKING_SYNC=0` + patches `_spin_only` for `100301` |
| `kindi/vram.py`, `kindi/vramguard.py` | Shells out to `nvidia-smi` | **Handled:** `patches.py` routes queries to `hipMemGetInfo` |
| `kindi/engine.py:75` | `prctl(PR_SET_THP_DISABLE)` on Linux | Already caught in `try/except`; no-op on Windows |
| `kindi/__main__.py:402` | `libc.so.6` `mallopt(-3, 1<<20)` | Already caught in `try/except (OSError, AttributeError)` |
| `kindi/container.py:29` | `fcntl` lock + `libcuda.so.1` probe | Only used for Docker/container CLI checks; not called by inference |
| `kindi/place.py`, `kindi/hostram.py`, `kindi/cores.py` | `/proc/meminfo`, `/proc/cpuinfo`, `nvidia-smi` | For Windows planning CLI, add `GlobalMemoryStatusEx` / `os.cpu_count()` + `rocm.query_device()` |
| `kindi/qwen4exp_gpu.py`, `kindi/qx_cpu.py`, `kindi/qx_gpu.py:741` | `/proc/meminfo`, `/proc/self/maps` | Only needed for Tier-4 Qwen 3.5–4 MoE offload (§7.1) |
| `kindi/dsv41.py`, `kindi/dsv41_server.py` | `/dev/shm`, `/proc/loadavg`, `nvcc` | Only needed for Tier-5 DeepSeek V4.1 500 GB (§7.3) |
| `kindi/cpu.py` | `gcc` (Linux) / `clang`+MSVC+`libomp` (Windows) | Already supports Windows for `kcpu.c`! |
| `kindi/io_probe.py`, `kindi/bench.py`, `kindi/verify.py`, `kindi/server.py`, `kindi/slots.py`, `kindi/sampling.py`, `kindi/catalog.py` | Pure `cupy` + stdlib | Works automatically through `cupy_shim.py` |

*(Remaining 54 of the 114 `kindi/**/*.py` files are pure Python / NumPy / tokenizer / HTTP / GGUF utilities requiring zero GPU changes.)*

---

## 7. Direct-NVRTC, PyTorch & Offline-`nvcc` Engines

### 7.1 `qx_gpu.py` & `lora_qx.py` (Qwen 3.5–4, Loop 9B — 80 direct kernels)

These bypass CuPy, calling `nvcuda.dll` + `nvrtc` directly alongside PyTorch CUDA tensors (`tensor.data_ptr()`).

- **Prerequisite:** Install ROCm PyTorch wheel (on ROCm PyTorch, `torch.cuda.*` transparently backs HIP device pointers).
- **Driver & Compiler Bridge:** `kindi_hip/qx_bridge.py` provides `HipDriverShim` (all `cu*` entry points forwarded to `amdhip64*.dll`, including `cuCtxGetCurrent`/`cuCtxSetCurrent` sentinel mapping) and `compile_qx_source()` (calls `transpiler.compile_cached()` → `hipModuleLoadData`).
- **Kernel guards required in `qx_gpu.cu`:**
  - `L1086`, `L1613`, `L2834`, `L3080–3102`: NVIDIA `mma.sync` / `ldmatrix` / `cp.async` branches must be skipped (disable `KINDI_QXG_TC=0` / guard with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750`).
  - `L1304` (`dp4a_us`), `L241/267/282–284` (`__funnelshift_r`), `L3718` (`%globaltimer`), `cvt.rn.f16.f32`, `cvt.rn.f16x2.f32`, and `__byte_perm` are **already rewritten automatically** by `kindi_hip/transpiler.py`.
  - `moeaccel.cuh:48,60`: `__nanosleep(200)` → `s_sleep(2)` and `__ldcv` → `__kindi_ldcv` (already rewritten).
- **Linux note:** `qx_gpu.py:741` reads `/proc/self/maps` to verify host lib mapping; skip on `win32`.

### 7.2 `inkling2_gpu.py` (Inkling 2 Mini — 45 direct kernels)

Splits `inkling2_gpu.cu` (5,256 lines) into device code compiled via NVRTC and a host wrapper compiled via `gcc -shared -lcudart -ldl` linked against `libinkling2_cpu`.

- **Device part:** `inkling2_gpu.cu` **already transpiles cleanly** with `kindi_hip/transpiler.py` (`strip-cuda-header`, `dp4a`, `cvt.f32.f16`, `cvt.rn.f16`, zero `mma.sync`!).
- **Host wrapper:** Replace `gcc -shared -lcudart -ldl` with:
  - **Windows:** `hipcc -O3 -shared -D__HIP_PLATFORM_AMD__ -o inkling2_hip.dll ... -L%ROCM_PATH%\lib -lamdhip64` (replace `dlopen`/`dlsym` with `LoadLibraryA`/`GetProcAddress`).
  - **Linux:** `hipcc -O3 -shared -fPIC -o libinkling2_hip.so ... -lamdhip64 -ldl`.

### 7.3 `dsv41.py` (DeepSeek V4.1 — 74 direct kernels across 3 files)

Offline-compiles `dsv41_gpu.cu`, `dsv41_gpu2.cu`, `dsv41_gpu_fwd.cuh` with `nvcc -shared -fmad=false`.

- Replace compiler invocation with `hipcc -O3 -shared -fPIC -ffp-contract=off --offload-arch=gfx1031` (preserves bit-exact non-contracted float arithmetic).
- Guard `mma.sync` / `cp.async` blocks in `dsv41_gpu.cu` & `dsv41_gpu_fwd.cuh` behind `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800`.
- Replace `/dev/shm` IPC in `dsv41_server.py` with `mmap` named file mappings (`tagname=...`) on Windows.

---

## 8. All 11 `kindi/*.c` & 3 `kindi/*.h` Files — Windows Porting Map

| File | Lines | Has `_WIN32`? | POSIX Headers Used | Windows Port Effort & Exact Replacements |
|---|---:|---|---|---|
| `kcpu.c` | 633 | **Yes** | None | **Ready now** — compiles with `clang` + MSVC + `libomp` via `kindi/cpu.py` |
| `nbq_cpu.c` | 112 | No | None | **Trivial** — add `__declspec(dllexport)` + compile DLL |
| `moeaccel.c` | 242 | No | None | **Trivial** — add `__declspec(dllexport)` + atomics (`_Interlocked*` / `<stdatomic.h>` under Clang) |
| `fnmodel.c` | 1,961 | No | None | **Low** — pure C; compile with ROCm/LLVM `clang -O3 -shared` |
| `inkling2_dspark.c` | 576 | No | None | **Low** — pure C; compile with `clang -O3 -shared` |
| `fncpu.c` | 1,374 | No | `sys/mman.h`, `unistd.h` | **Medium** — wrap `mmap`/`munmap` → `CreateFileMappingA`/`MapViewOfFile`/`UnmapViewOfFile`, `sysconf(_SC_PAGESIZE)` → `GetSystemInfo` |
| `qx_cpu.c` | 1,378 | No | `fcntl.h`, `sys/mman.h`, `sys/stat.h`, `unistd.h` | **Medium** — Win32 file mapping + `_open`/`_fstat64` |
| `moe_cpu.c` | 1,284 | No | `pthread.h`, `sys/mman.h`, `unistd.h` | **Medium** — Win32 mmap + `CreateThread`/`SRWLOCK` (or MinGW `winpthreads`) |
| `xstore.c` | 639 | No | `fcntl.h`, `pthread.h`, `sys/mman.h`, `unistd.h` | **Medium** — same Win32 shim header |
| `inkling2_cpu.c` | 3,350 | No | `fcntl.h`, `pthread.h`, `sys/mman.h`, `sys/stat.h`, `unistd.h` | **Medium-High** — same Win32 shim header |
| `dsv41_cpu.c` | 3,265 | No | `pthread.h`, `fcntl.h`, `sys/mman.h`, `unistd.h`, `dlfcn.h` | **High** — add `LoadLibraryA`/`GetProcAddress` shim (500 GB model, low priority for 12 GB GPU) |
| `inkling2_iq2_tables.h` | 277 | — | None | Header-only LUT |
| `moeaccel.h` | 92 | — | None | Header-only mailbox layout |
| `nbq_grids.h` | 360 | — | None | Header-only IQ grid tables |

> **Tip:** On Windows, **one single 80-line `win32_posix_shim.h`** (`mmap`/`munmap`/`pread`/`pthread_create`/`pthread_join`/`pthread_mutex_*`/`dlopen`/`dlsym`) passed via `clang -include win32_posix_shim.h -O3 -shared` ports all 6 POSIX `.c` files with zero edits to upstream code!

---

## 9. Critical Bugs, OOM Traps & Correctness Hazards

| # | Severity | File & Line | Bug / Hazard | Impact Without Fix | Fix in `kindi_hip` |
|---|---|---|---|---|---|
| 1 | **CRITICAL (OOM)** | `tp.py:445`, `spec.py:353` | `KINDI_G5_DUAL` & `KINDI_TC_DUAL` both default to `"1"` on HIP (assumes unified APU RAM) | Keeps **2 copies** of repacked weights (~**11.2 GB** on Bonsai 27B) → instant OOM on 11.85 GB RX 6700 XT | `patches.py` sets both to `"0"` whenever `is_integrated == False` (frees **~5.6 GB**) |
| 2 | **CRITICAL (ABI)** | HIP 6/7/10 vs 5.7 | `hipGetDeviceProperties` vs `hipGetDevicePropertiesR0600` struct layout mismatch | Empty/corrupt `gcnArchName` or wrong `multiProcessorCount` | `rocm.py` uses `hipDeviceGetAttribute` + `R0600` → legacy fallback |
| 3 | **CRITICAL (API)** | `gemma4.py:71`, `chunk.py:101-104` | Raw cuBLAS enum ints (`OP_T=1`, `R_16F=2`, `algo=99/-1`) | `HIPBLAS_STATUS_INVALID_VALUE` crash on first Gemma 4 / FP16 prompt | `cupy_shim.py` translates v1 & v2 hipBLAS enums + tiled HIP fallback |
| 4 | **HIGH (Perf Bug)** | `kindi/kindi.cu:2110` | `k_attn_sq8d` uses `#if __CUDA_ARCH__ >= 610` (0 under HIP!) | Silently drops to 16-iteration scalar loop instead of `kdp4a` (`sdot4`) on ALL AMD GPUs | `transpiler.py` rewrites guard to enable `kdp4a` on RDNA2/RDNA3 (`fix-kindi-cu-2110-k_attn_sq8d-dp4a`) |
| 5 | **HIGH (Perf)** | `spec.py:315-332` | HIP `Replay.launch()` loops ~1,301 Python `ctypes` `hipModuleLaunchKernel` calls/tok | **~20.8 ms/tok pure CPU launch overhead** (~16 µs/call in Python) | `replay.py` + `hip_replay.c` collapses all launches into 1 C loop (**~2–3 ms/tok**) |
| 6 | **HIGH (Build, `gfx803`)** | `kindi.cu:2065`, `gemma4.cu:274`, `tc_hip.cu:30` | Unconditional `#elif KHIP` / `#else` calls `__builtin_amdgcn_sudot4(...)` | hipRTC compile error on `gfx803` (RX 580), `gfx900`, `gfx1010` | `transpiler.py` replaces `sudot4` with `__kindi_dp4a_ss`/`_u7s` (scalar on `gfx803`) |
| 7 | **HIGH (Data Corrupt, `gfx803`)** | `kindi.cu:6-7`, `tc_hip.cu:21-23` | `__shfl_xor(v, o)` / `__shfl(v, l)` omit width `32` | On **wave64** (`gfx803`), lanes 32..63 read from lanes 0..31 → silent garbage output | `transpiler.py` & `compat.h` enforce explicit `, 32` width on all shuffles |
| 8 | **HIGH (Py 3.11)** | `lightning.py:312,345,526`, `nanbeige.py:336,505+` | `np.frombuffer(cp.cuda.alloc_pinned_memory(n), ...)` | `TypeError` on Python < 3.12 if shim object lacks C `bf_getbuffer` | `cupy_shim.py` returns cached `ctypes.Array` subtype owning `PinnedMemory` |
| 9 | **MEDIUM (Perf)** | `engine.py:580`, `sched.py:48` | `PLAN_SMALL_HIP` only lists `("gfx1151", "gfx1030")`; `sched.py` skips blocking sync only for `{110501, 100300}` | RX 6700 XT (`gfx1031`, `100301`) misses small-model plan engine & takes slower blocking sync | `patches.py` adds `gfx1031`..`gfx1036` to `PLAN_SMALL_HIP` and sets `KINDI_BLOCKING_SYNC=0` |
| 10 | **MEDIUM (Width)** | `spec.py:362` | `tc_hip.cu` requires `C % 1024 == 0` | Bonsai 4B (`C=2560`) cannot use `tc_hip.cu` without padding/partial unit support | Documented in §10.7; falls back cleanly to `g5r`/`g5a` |
| 11 | **MEDIUM (Intrinsic)** | `qx_gpu.cu` (6 sites) | `__funnelshift_r` called directly (`hasFunnelShift=0` on `gfx1031`) | Undefined / broken under hipRTC | Rewritten to `__builtin_amdgcn_alignbit(hi, lo, sh & 31u)` |
| 12 | **MEDIUM (`gfx803` gate)** | `tp.py:362` | `prop["major"]*10 + prop["minor"] >= 61` evaluates `80 >= 61` (`True`) on `gfx803` | Enables `dp4a` score path even though Polaris has NO `sdot4` | `patches.py` forces `KINDI_DP4A=0` when `not (has_sdot4 or has_sudot4)` |

---

## 10. Performance Engineering Deep-Dive: Matching & Beating Baseline on RX 6700 XT

The RX 6700 XT (`gfx1031`) has **384 GB/s GDDR6** sustained (~330–350 GB/s achievable) plus a massive **96 MB L3 Infinity Cache** (~900–1,400 GB/s effective bandwidth for cache-resident reads) and **49.64 TOPS INT8 `sdot4` / 99.3 TOPS INT4 `sdot8`**. Theoretical single-token decode memory ceilings on GDDR6:

- **Bonsai 2B** (0.43 GB): `~340 / 0.43` ≈ **~790 tok/s** ceiling (dispatch-latency-bound — `hip_replay.c` / HIP Graphs dominate!).
- **Bonsai 4B** (0.95 GB): `~340 / 0.95` ≈ **~355 tok/s** ceiling (heavily dispatch-bound!).
- **Bonsai 9B** (2.00 GB): `~340 / 2.00` ≈ **~170 tok/s** ceiling.
- **Bonsai 27B** (5.95 GB): `~340 / 5.95` ≈ **~57 tok/s** ceiling (without `hip_replay.c`, 20.8 ms Python dispatch alone cuts 57 tok/s → **~26 tok/s** — more than **2× lost** to Python!).

### 10.1 Eliminate CPU Launch Overhead (~7–10× Lower Dispatch Cost)

- **Baseline HIP (`spec.py:326`):** ~1,301 Python `ctypes` calls/token × ~16 µs ≈ **20.8 ms/token**.
- **Built-in `kindi_hip/native/hip_replay.c` (`FastReplay`):** One single C call replays all `KindiHipNode` records while reading in-place mutated `Dyn` argument holders → **~2–3 ms/token** (~1.5–2.5 µs/launch).
  - On Bonsai 27B: `(17.5 ms GPU + 20.8 ms Python)` = **26.1 tok/s** → `(17.5 ms GPU + 2.5 ms C)` = **~50.0 tok/s** (**+91% speedup**!).
  - On Bonsai 9B: `(5.9 ms GPU + 14 ms Python)` = **~50 tok/s** → `(5.9 ms GPU + 2.0 ms C)` = **~126 tok/s** (**+150% speedup**!).
- **Next step — True HIP Graphs (`KINDI_TC_GRAPHS=1`):** Benchmark `hipDrvGraphAddKernelNode` + `hipGraphExecKernelNodeSetParams` (only updating the few `Dyn` nodes for `tok`/`pos`) on `C:\Rocm10\bin`. If ROCm 10 WDDM command-buffer replay works reliably, dispatch drops below **0.5 ms/token**, unlocking near-roofline speeds on 2B/4B/9B!

### 10.2 Fix `k_attn_sq8d` Scalar Fallback (`kindi.cu:2110`)

- Currently `#if __CUDA_ARCH__ >= 610` evaluates to `0` under HIP, emitting **16 scalar byte-unpack + `v_mul_i32_i24` + add** per `uint4` word instead of **4 × `v_dot4_i32_i8`** (`4×` fewer instructions, lower VGPR pressure).
- **Automatic** in `kindi_hip/transpiler.py` (`fix-kindi-cu-2110-k_attn_sq8d-dp4a`). Biggest win at long contexts (4K–32K tokens).

### 10.3 `g5r*` vs `g5a*` LDS & WGP Occupancy Analysis on `gfx1031`

RX 6700 XT operates in **WGP mode** (20 WGPs, each containing 2 CUs, **128 KB total LDS/WGP**, **64 KB max LDS/block**, max 2,048 threads = 64 wave32/WGP):

| Kernel Variant | LDS / Block | Max Resident 512-th Blocks / WGP (LDS limit) | Effective Threads / WGP | Recom. on `gfx1031` |
|---|---:|---:|---:|---|
| `k_g5r*` (full 24×243 LUTs) | `~23.9 KB` (`5,832 + 162` floats) | 4 blocks (96 KB) | 2,048 (VGPR-capped to 2–3) | Good when `R` is large |
| **`k_g5a*` (`AB` split 24×36 + 2×81 LUTs)** | **`4.1 KB`** (`1,026` floats) | **4 blocks (16.4 KB, 100% max!)** | **2,048 (minimal table-build cost!)** | **Winner with `KINDI_G5_AB=1` + `KINDI_G5_FUSED=1`!** |

- With only **20 WGPs** (vs Strix Halo's 20 WGPs / 40 CUs — **literally the exact same CU count as `gfx1151`!**), keeping `KINDI_G5_AB=1` and `KINDI_G5_FUSED=1` (`k_g5r*s` fused single-launch column-split reduction using atomic counter) removes hundreds of `k_sumparts` launches per token.
- Record measured optimal `(kernel, block, split)` tuples for `gfx1031` and add a `_G5_6700XT` dictionary into `tp.G5_PINNED_HIP` inside `kindi_hip/patches.py` to skip autotune warmup on startup.

### 10.4 Exploiting the 96 MB Infinity Cache (L3)

Unlike NVIDIA cards of the same tier (RTX 3070 has 4 MB L2) or RDNA3 APUs, RX 6700 XT has **96 MB of Infinity Cache** at ~3× GDDR6 bandwidth:

- **Q8_0 KV Cache** for Bonsai 9B/27B at 4K–8K context fits **100% inside 96 MB IC** — attention reads stay L3-resident!
- **Chunked Prompt Prefill (`KINDI_CHUNK`):** Keep chunk weight tile (`R × 512` unpacked FP16 or `1024`-col 5-trit panel) + chunk activations (`T × D`) under **~48–64 MB** (`KINDI_CHUNK=128` or `256`) so the `B` activation matrix never thrashes out of the 96 MB IC across row tiles!
- **Avoid nontemporal loads on weight/KV reads** (only use `__kindi_ldcv` on cross-device PCIe mailbox lines in `moeaccel.cuh`).

### 10.5 Persistent `.hsaco` Disk Cache

- `hipRTC` compiling `kindi.cu` + `tc_hip.cu` + `spec.cu` + `tcf.cu` cold takes ~2–8 seconds on Windows.
- `kindi_hip/transpiler.py` caches compiled ELFs atomically under `%LOCALAPPDATA%\kindi-hip\cache\<arch>\<sha256>.hsaco` (Windows) or `~/.cache/kindi-hip/<arch>/<sha256>.hsaco` (Linux) → subsequent starts load in **<50 ms**.

### 10.6 Future Kernel Optimization: `v_dot8_i32_i4` (99.3 TOPS, 2× `sdot4`!)

RX 6700 XT executes **`__builtin_amdgcn_sdot8(int a, int b, int c, false)`** (8 signed 4-bit `[-8..+7]` × signed 4-bit `[-8..+7]` → int32) at **2× the throughput of `sdot4` (99.3 TOPS vs 49.64 TOPS!)**.

- Ternary weights $\{-1, 0, +1\}$ already fit easily in signed 4-bit (`0xF, 0x0, 0x1`) — **8 weights per 32-bit register** instead of 4!
- When prefilling long prompts (`T ≥ 32`) with `KINDI_TURBO` (or using a 2-pass exact split of signed `int8` activation $q = 16\,q_{\text{hi}} + q_{\text{lo}}$ where $q_{\text{hi}} \in [-8..7]$ and $q_{\text{lo}} \in [-8..7]$!), even **100% bit-exact** ternary × int8 matmul can halve weight-register traffic (2 `sdot8` instructions process 8 weights × 8-bit acts, matching 2 `sdot4` ops while cutting LDS weight footprint in half!), and **true 4-bit turbo activations** run at **2× peak TOPS**!
- Similarly, FP16 `k_mm_f16` prompt kernels can emit **`__builtin_amdgcn_fdot2(half2 a, half2 b, float c, false)`** (24.82 TFLOPS, 2× FP32 with FP32 accumulation).

### 10.7 Lifting the `C % 1024 == 0` Restriction in `tc_hip.cu` (`spec.py:362`)

- Currently `spec.py:362` rejects any matrix where `C % 1024 != 0` under HIP (skipping `tc_hip.cu` on Bonsai 4B's `C = 2560`, 20 groups of 128).
- Notice `chunk.py:57` already packs partial units using `nug(C) = NU | (NG << 16)`! Decoding `NG = (nug >> 16) ? (nug >> 16) : (8 * (nug & 0xffff))` inside a forked `kindi_hip/kernels/tc_hip_ext.cu` unlocks `sdot4` batched decode/speculative verify for **all** `C % 128 == 0` widths (including Bonsai 4B `2560` and MLP widths like `6912`).

### 10.8 Direct-to-LDS (`raw_ptr_buffer_load_lds`) & RDNA2 Cache Policy Control

RDNA2 (`gfx1031`) exposes a capability **removed in RDNA3 (`gfx11xx`) and RDNA4 (`gfx12xx`)**: loading global memory **directly into LDS bypassing VGPRs** via `__builtin_amdgcn_raw_ptr_buffer_load_lds` (LLVM feature `lds-buffer-load-insts`; 1, 2, or 4 bytes per lane, plus `aux` cache-policy bits):

- **Use for:** prefill GEMM tile staging, Q4/Q8 weight staging, and attention K/V tiles where VGPR pressure caps occupancy. **Do NOT use for batch-1 decode** (single-use weights go straight into VGPRs without barrier cost).
- **Important compiler caveats:** On ROCm 7.2 `gfx1030`, static `__shared__` base addresses triggered a compiler miscompile — always target `extern __shared__` dynamic LDS, respect the single-wave `m0` base offset constraint, and emit explicit `s_waitcnt vmcnt(0)` + `__syncthreads()`.
- **Cache policy (`aux` bits — `GLC=bit0, SLC=bit1, DLC=bit2`):**
  - `0/0/0`: normal LRU across L1/L2 (KV cache, quantization scales, hot metadata).
  - `0/1/0`: L2 streaming (sequential once-per-layer weight pages).
  - `0/1/1`: L1 miss/evict + L2 no-allocate (cold scattered accesses).
- **ISA verification on `C:\Rocm10`:** Because `llc` is not bundled in `C:\Rocm10\lib\llvm\bin`, inspect cached `.hsaco` binaries in `%LOCALAPPDATA%\kindi-hip\cache\gfx1031\` with `llvm-objdump.exe -d --mcpu=gfx1031` or **AMD RGA 2.15** (+ **RGP 2.7.1** for live Windows 11 HIP timeline & occupancy profiling). Look for `v_dot4_i32_i8`, `v_dot8_i32_i4`, `v_dot2_f32_f16`, and `buffer_load_dword ... lds`.

### 10.9 Kindi PCIe Streaming, ReBAR (`isLargeBar`), & 5600X + 48 GB DDR4-3000 Tuning

Kindi already implements **four distinct host↔GPU streaming engines** — here is how each interacts with `isLargeBar=0`, Windows WDDM/PAL, and **Ryzen 5 5600X (PCIe 4.0 x16 ≈ 24–26 GB/s bidirectional pinned DMA) + 48 GB DDR4-3000**:

| Kindi Streaming Path | Mechanism in `kindi/` | Behavior on `gfx1031` (`isLargeBar=0`) + 48 GB RAM | Fix / Tuning |
|---|---|---|---|
| **KV & Checkpoint Parking** (`cache.py:45,71,679`) | Non-blocking side stream (`_SIDE[card]`), chunked pinned D2H/H2D | Fast on PCIe 4.0 x16 (~10–30 ms to swap 4K–8K KV); default budget 20% of 48 GB = 9.6 GB | Works natively via `PinnedMemory` |
| **Layer Ring-Buffer Offload** (`nanbeige.py:436-537`) | `HOST_SLOTS` ring buffers on `c.hstream` + `c.hready`/`c.hfree` events + optional CPU FFN split (`nbq_cpu.c`) | **`nanbeige-33b` (13.11 GB)** only streams ~2.5–3 GB/tok (~7–9 tok/s theoretical on PCIe 4.0 x16!) | **FIXED BUG (`nanbeige.py:440`):** `memcpy(pinned, dev, n, kind=3 /* D2D */)` auto-normalized to `D2H (2)` in `cupy_shim.py`! |
| **MoE Double-Buffered Staging & Zero-Copy Decode** (`lightning.py:311,401-448`) | `self.stage[2]` on `copy_stream` for prompt; GPU reads cold `w.hmem.ptr` over PCIe during decode | `nemotron-lightning-30b-q2_0` (9.47 GB) stays **100% resident in 12 GB VRAM** (only 2.9 KB/tok embed over PCIe) | Verify `same_va` (`host_ptr == device_ptr`) + zero-copy BW via `kindi_hip smoke` & `bench-kernels` |
| **MoE Expert LRU Cache** (`qx_gpu.py`, `xstore.c`, `moeaccel.cuh`) | Hot experts in VRAM, cold in host RAM (48 GB fits `qwen36/ornith/qwen4-35b-a3b` with zero NVMe swap!) | Note RDNA L2 writeback: mailbox/flag stores to mapped pinned RAM need `__threadfence_system()` or `hipHostMallocCoherent` | Use `__kindi_ldcv` (`__builtin_nontemporal_load`) already in `compat.h` |

**Critical hardware realities for `isLargeBar=0` & 48 GB DDR4-3000:**
- **What `isLargeBar=0` DOES and DOES NOT block:** A 256 MB PCIe BAR caps **CPU-initiated direct writes to VRAM** (hurts initial weight upload paging, WDDM eviction, CPU staging). It does **NOT** stop the **GPU's SDMA engine or shaders** from reading/writing pinned host RAM over 64-bit PCIe DMA! Still, **Ryzen 5 5600X + B550/X570 + RX 6700 XT fully supports AMD SAM / ReBAR** — enabling `Above 4G Decoding` + `Re-Size BAR Support` in BIOS flips `isLargeBar` to `1` (+10–30% upload & offload stability).
- **WDDM `asyncEngineCount` & Stream Overlap:** `hipInfo.exe` omits `asyncEngineCount`. `kindi_hip probe` queries `hipDeviceAttributeAsyncEngineCount` (index `2`) directly, and `kindi_hip bench-kernels` measures **real concurrent `copy_stream` H2D + `compute_stream` kernel overlap %** on Windows WDDM!
- **48 GB DDR4-3000 Memory Layout & WDDM Pin Limit:** Windows WDDM caps pinned (`hipHostMalloc`) allocations around ~50% of RAM (~24 GB on 48 GB). Also check DIMM layout: `8+16+8+16` gives full dual-channel (~38–42 GB/s) across all 48 GB; asymmetric **`16+32` (AMD Flex Mode)** runs dual-channel on the first 32 GB and **drops to single-channel (~19–21 GB/s, slower than PCIe 4.0 x16!)** on the upper 16 GB. Keep pinned offload budgets **≤ 24 GB** to stay inside both WDDM limits and the dual-channel window.

### 10.10 Windows-Specific System Tuning (`RX 6700 XT`)

1. **Enable Resizable BAR / AMD SAM in BIOS** (`Above 4G Decoding` + `Re-Size BAR Support`): flips `isLargeBar` from `0` (256 MB window) to `1` (full 12 GB BAR).
2. **Windows WDDM TDR Timeout:** Long initial autotune or large prompt chunks (>2 s in one launch) can trigger driver reset (`hipErrorLaunchTimeOut = 702`). Raise `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\TdrDelay` (DWORD) to `10`–`30` seconds (reboot required).
3. **Adrenalin Tuning:** Set GPU Min Frequency closer to Max during benchmarks to avoid WDDM downclocking between short bursts.
4. **Windows Defender exclusion** on `%LOCALAPPDATA%\kindi-hip\cache` and model GGUF folders avoids AV scanning stalls on 6–10 GB reads.

---

## 11. Secondary Target Roadmap: AMD Radeon RX 580 (`gfx803`, Polaris, 8 GB)

Polaris (`gfx803`) was dropped from official ROCm 6+/7+/10+ Windows installers, so the runtime reality differs cleanly from `gfx1031`:

| Dimension | Windows (`gfx803`) | Linux (`gfx803`) |
|---|---|---|
| **Recommended Runtime** | **AMD HIP SDK 5.7.1** (`amdhip64.dll` + `hiprtc0507.dll`, preserves Adrenalin driver) | Community ROCm 5.7/6.x `gfx803` build (`HSA_OVERRIDE_GFX_VERSION=8.0.3` where needed) |
| **rocBLAS / hipBLAS** | **NOT required for core ternary/Gemma 4!** Stock rocBLAS 5.7 ships zero `gfx803` blobs — `kindi_hip` automatically falls back to `_khip_sgemm_col` / `_khip_hgemm_col` (or optionally drop in patched `advanced-lvl-up` rocBLAS blobs for faster SGEMM) | Patched rocBLAS or `KINDI_HIP_FALLBACK_GEMM=1` |
| **Alternative if HIP 5.7 unavailable** | Thin **OpenCL 2.0** backend (`amdocl64.dll` ships in every Adrenalin driver; 30-line `kindi_hip/ocl_compat.h` mapping `__global__` → `__kernel`, `__shared__` → `__local`, `threadIdx.x` → `get_local_id(0)`) | ROCm OpenCL or Mesa Rusticl |
| **Wavefront size** | **wave64** — `kindi_hip` already enforces explicit `, 32` width on all `__shfl*` & halves `__ballot` via `(threadIdx.x & 32)` | Same |
| **INT8 `dp4a` / `sdot4`** | **Absent** — `transpiler.py` replaces `sudot4`/`dp4a` with `__kindi_dp4a_scalar`; `patches.py` forces `KINDI_DP4A=0` and `emulated_cc="52"` | Same |
| **FP16 prompt GEMM** | **1:1 with FP32** (no speedup) — `patches.py` forces `KINDI_P100_FP16_PROMPT=0` | Same |
| **VRAM Budget (8 GB)** | `KINDI_G5_DUAL=0`, `KINDI_TC_DUAL=0`, KV cache parking ON (`cache.py:804`); ideal models: **Bonsai 2B / 4B / 9B**, **LFM3 1.7B**, **MiniCPM5 2.6B**, **Nemotron Bolt E4B**, tight **Bonsai 27B** (short ctx) | Same |

### Explicit Wave64 Audit Checklist for `gfx803` Desktop Testing

1. Verify `python -m kindi_hip smoke` passes **both** `wave32 shfl lane 0..31 == 528.0` **AND** `wave32 shfl lane 32..63 == 528.0`!
2. Inspect any custom kernel using `__shared__ float sm[8]` indexed by `threadIdx.x >> 5` — safe because `blockDim.x == 256` still yields 8 sub-warps of 32 lanes as long as every shuffle passes width `32`.
3. Verify `verify` subcommand output matches CPU reference bit-for-bit (or within `1e-4` on `expf`) on Bonsai 2B before advancing to 9B/27B.

---

## 12. Standalone `kindi_hip/` Backend Usage & Desktop Validation Plan

### Files Added (Zero Edits to `kindi/`)

| Path | Role |
|---|---|
| `kindi_hip/__init__.py` | `install()` and `probe()` entry points |
| `kindi_hip/__main__.py` | CLI: `probe`, `smoke`, `transpile`, `build-native`, `bench-kernels`, plus passthrough to `kindi` |
| `kindi_hip/rocm.py` | Windows/Linux ROCm discovery, exact `hipDeviceAttribute_t` enums, ABI-stable `query_device()`, `ctypes` bindings |
| `kindi_hip/compat.h` | Standalone hipRTC compatibility preamble (`__fp16`, `sdot4`/`dp4a_us`, `v_perm_b32`, `v_alignbit_b32`, width-32 shuffles) |
| `kindi_hip/transpiler.py` | Balanced-paren PTX/CUDA→HIP transpiler + `kindi.cu:2110` fix + `gfx803` guards + atomic `.hsaco` disk cache |
| `kindi_hip/cupy_shim.py` | Zero-CuPy drop-in `cupy` / `cupy.cuda.*` / `cupyx` / `cublas` (with v1/v2 enum map + tiled GEMM fallback) |
| `kindi_hip/replay.py` | Python wrapper for native C batch replay (`PackedBatch`, `FastReplay`) |
| `kindi_hip/patches.py` | Non-invasive post-import hooks (`DUAL=0`, `PLAN_SMALL_HIP`, `FastReplay`, `sched`, `vram`/`cards`) |
| `kindi_hip/qx_bridge.py` | Direct `nvcuda`/`nvrtc` → `amdhip64`/`hiprtc` adapter for `qx_gpu.py` & `lora_qx.py` |
| `kindi_hip/native/hip_replay.c` | 90-line C loop collapsing ~1,301 Python launches/token into 1 C call |
| `kindi_hip/native/kindi_hip_launcher.c` | Thin native launcher (`kindi-hip.exe` on Windows, `kindi-hip` on Linux) |
| `kindi_hip/native/build_windows.ps1` | Windows MSVC / Clang build script for `hip_replay.dll` + `kindi-hip.exe` |
| `kindi_hip/native/build_linux.sh` | Linux `gcc` / `clang` build script for `libhip_replay.so` + `kindi-hip` |
| `kindi_hip/tests/test_kindi_hip.py` | Pure-stdlib + mock-HIP unit & integration test suite |

### Quickstart — Native Windows (Zero Docker, `C:\Rocm10\bin`)

```powershell
# 1. Install minimal Python dependency (NO cupy-rocm, NO Docker!)
pip install numpy

# 2. (Optional, recommended for ~7-10x lower launch overhead) Build hip_replay.dll + kindi-hip.exe
.\kindi_hip\native\build_windows.ps1 -RocmPath C:\Rocm10

# 3. Probe GPU, ROCm DLLs, VRAM fit & ReBAR status
$env:KINDI_ROCM_PATH = "C:\Rocm10"
python -m kindi_hip probe

# 4. Run live hipRTC smoke test (fp16, sdot4, dp4a_us, byte_perm, funnelshift_r, wave32 shfl, C replay)
python -m kindi_hip smoke --compile-kindi

# 5. Microbenchmark Python ctypes vs C hip_replay dispatch latency & PCIe pinned bandwidth
python -m kindi_hip bench-kernels

# 6. Run unmodified Kindi commands directly on RX 6700 XT!
python -m kindi_hip convert path\to\bonsai-2b.gguf
python -m kindi_hip verify
python -m kindi_hip bench
python -m kindi_hip serve --host 127.0.0.1 --port 8080
# Or with the native executable:
.\kindi-hip.exe serve --host 127.0.0.1 --port 8080
```

### Quickstart — Native Linux (Zero Docker, `/opt/rocm`)

```bash
pip install numpy
./kindi_hip/native/build_linux.sh
./kindi-hip probe
./kindi-hip smoke --compile-kindi
./kindi-hip bench
./kindi-hip serve --host 127.0.0.1 --port 8080
```

### Environment Variable Reference

| Variable | Default (`gfx1031`) | Default (`gfx803`) | Purpose |
|---|---|---|---|
| `KINDI_ROCM_PATH` | auto (`C:\Rocm10` / `/opt/rocm`) | auto | Explicit ROCm installation root |
| `KINDI_HIP_LIB` | auto-discovered | auto-discovered | Override path to `amdhip64*.dll` / `libamdhip64.so` |
| `KINDI_HIPRTC_LIB` | auto-discovered | auto-discovered | Override path to `hiprtc*.dll` / `libhiprtc.so` |
| `KINDI_ROCBLAS_LIB` | auto-discovered | auto-discovered | Override path to `rocblas.dll` / `librocblas.so` (preferred direct BLAS) |
| `KINDI_HIPBLAS_LIB` | auto-discovered | auto-discovered | Override path to `hipblas.dll` / `libhipblas.dll` / `libhipblas.so` |
| `KINDI_HIP_BLAS` | `auto` | `auto` | Force `auto`, `rocblas`, `hipblas`, or `fallback` (64×64 `fdot2` HIP GEMM) |
| `ROCBLAS_USE_HIPBLASLT` | `0` | `0` | Disable `hipBLASLt` (zero `gfx103x`/`gfx803` kernels; avoids 1 ms rescans) |
| `ROCBLAS_TENSILE_LIBPATH` | auto-detected | auto-detected | Directory containing `TensileLibrary*` / `.kpack` for `rocBLAS` |
| `KINDI_HIP_SKIP_TENSILE_CHECK` | `0` | `0` | Set `1` to bypass pre-flight Tensile `std::abort()` guard |
| `KINDI_HIP_ARCH` | `gfx1031` | `gfx803` | Override target `--offload-arch` |
| `KINDI_HIP_CC` | `61` | `52` | Override emulated `Device.compute_capability` |
| `KINDI_G5_DUAL` | `0` (discrete) | `0` (discrete) | Disable 2× 5-trit weight copy (saves ~5.6 GB on 27B) |
| `KINDI_TC_DUAL` | `0` (discrete) | `0` (discrete) | Disable 2× TC weight copy |
| `KINDI_DP4A` | `1` | `0` | Enable/disable `sdot4` Q8_0 attention scores |
| `KINDI_G5_AB` | `1` | `1` | Prefer low-LDS `k_g5a*` split-table GEMV |
| `KINDI_G5_FUSED` | `1` | `1` | Fuse `k_sumparts` reduction into column-split kernel |
| `KINDI_BLOCKING_SYNC` | `0` | `0` | Spin-wait instead of `hipSetDeviceFlags(4)` |
| `KINDI_HIP_FAST_REPLAY` | `1` | `1` | Enable C `hip_replay` drop-in for `spec.Replay` |
| `KINDI_TC_GRAPHS` | `0` | `0` | Set `1` to benchmark native HIP Graph replay |
| `KINDI_HIP_CACHE` | `1` | `1` | Enable persistent atomic `.hsaco` disk cache |
| `KINDI_HIP_CACHE_DIR` | `%LOCALAPPDATA%\kindi-hip\cache` | same | Custom `.hsaco` cache directory |
| `KINDI_HIP_USE_SYSTEM_FP16` | `0` | `0` | Set `1` to `#include <hip/hip_fp16.h>` instead of built-in `__fp16` |
| `KINDI_HIP_FALLBACK_GEMM` | `0` | `0` (auto on err) | Set `1` to force built-in tiled HIP SGEMM/HGEMM over hipBLAS |

### Staged Desktop Validation Order

1. **Stage 0 (Tooling):** `python -m kindi_hip probe` → confirm `gfx1031`, `20 MPs (40 physical CUs)`, `11.85 GiB free`, `hipRTC` loaded, `C replay: READY`.
2. **Stage 1 (Kernels):** `python -m kindi_hip smoke --compile-kindi` → confirm all 8 intrinsic tests PASS + all 7 core `.cu` files compile to `.hsaco` (second run shows `cache_hit=True`).
3. **Stage 2 (Dispatch):** `python -m kindi_hip bench-kernels` → verify C `hip_replay` drops 1,301-launch token dispatch from ~20 ms to ~2–3 ms.
4. **Stage 3 (Small Ternary):** `bonsai-2b` → `convert`, `verify`, `bench`, `serve`.
5. **Stage 4 (Large Ternary VRAM Gate):** `bonsai-27b` → confirm ~6.0 GB VRAM used (no 11.2 GB dual-copy OOM), measure `tok/s` with `KINDI_TC=0` vs `KINDI_TC=1` and `KINDI_TC_GRAPHS=0` vs `1`.
6. **Stage 5 (Gemma 4 / Bolt):** `nemotron-bolt-e4b` or `gemma4-e4b-q6_k` → confirm `hipblasGemmEx` v1/v2 enum translation & `verify`.
7. **Stage 6 (Llama GGUF & Lightning):** `lfm3-1.7b` / `minicpm5-2.6b` (`KINDI_NBQ_SIMT=1`), then `nemotron-lightning-30b` Q2_0 (`KINDI_LT_TC=0`).
8. **Stage 7 (Secondary GPU — RX 580 `gfx803`):** Repeat Stages 0–4 under HIP SDK 5.7.1 (confirm wave64 both-halves shuffle test PASS & `KINDI_DP4A=0`).

### AMD status on this machine (verified Dec 2026, RX 6700 XT / gfx1031)

What is present and measured: the Bonsai ternary packs (`~/.kindi/pack_bonsai`, `pack_bonsai27mtp`),
27B plain 43.1 / MTP K=2 51.4-51.6 tok/s, 2B plain 326.7 / MTP K=1 279-303, exact hashes, full_test 9/9.

What is **not** present, checked by file rather than assumed:

- **A3B (`qwen3-30b` pack)**: the directory has `quant.bin`, `f32.bin`, `index.json`, `kindi_pack.json`,
  `vocab.json`, `merges.txt` and **lacks `bcodes.bin`, `bcodes_index.json` and `dpm.bin`**, which
  `engine.py:146` and `tp.py:1135` load unconditionally, so the load fails with
  `FileNotFoundError: bcodes_index.json`. The source GGUF is not on the machine. Needs a complete pack or
  the `Qwen3-30B-A3B-...i1-Q2_K.gguf`.
- **Inkling 2 Mini**: the engine is here and complete (`inkling2.py`, `inkling2_gpu.cu` 45 kernels,
  `inkling2_cpu.c`, `inkling2_iq2_tables.h`), and the IQ2_M checkpoint is 7.95 GB, which would fit (about
  3.9 GB left). Two things are missing: there is **no Inkling GGUF anywhere on the machine** (the loader is
  `GGUF(self.model_path)`), and the host wrapper in `inkling2_gpu.py` is built for CUDA - device code via
  `libnvrtc`, host via `gcc -shared -lcudart -ldl` - so on Windows/ROCm it needs the section 7.2 port
  (`hipcc -shared ... -lamdhip64`, `LoadLibraryA`/`GetProcAddress` for `dlopen`/`dlsym`, hipRTC for nvrtc).
- **Tiel Q8_0**: there is **no reference to it anywhere in this tree** - not in the docs, the README, the
  family list (`kindi/families.json` has 13 families, none Tiel) or the code - and no model data. It is not
  a Kindi model as shipped; it needs to be identified before it can be scoped.

### MoE residency: how Kindi does it (verified in code)

The user-facing rule is right, and the engine already implements it: **only the routed experts are hot; the rest
are demand-paged or served from an NVMe store.** Each family names the mode explicitly:

| family | variable / planner | modes |
|---|---|---|
| qwen35moe (**A3B**, **Ornith**) | `KINDI_A3B_EXPERTS` (`a3b_cpu.py:39`) | `ram` (repacked into RAM), `file` (read **in place from the mapped file**, page cache), `nvme` (expert store with a RAM budget, `KINDI_XS_GB`); default `ram` when RAM has room |
| DeepSeek V4.1 | `KINDI_DSV_EXPERTS` (`dsv41.py:437`) | `mmap` (in place) or `stream` (reads only the routed experts) |
| Inkling 2 | `inkling2_gpu.py` planner | `hetero_k420`, `hybrid_multi`, `gpu_pinned`, `gpu_full` - "N/M experts in VRAM", "pinned cold" experts in host memory |

VRAM holds the dense layers, the head and the hot experts; the rest live in the mapped file or the expert store.
That is the design the AMD port should keep, not change.

### What each still needs on Windows / ROCm here

- **A3B / Ornith (qwen35moe)**: the model data (the `qwen3-30b` pack here lacks `bcodes.bin`,
  `bcodes_index.json`, `dpm.bin`; no GGUF), and `qx_cpu.c` needs the Win32 port the porting map already lists
  (it is the CPU expert kernel used when experts are off-card).
- **Inkling 2 Mini**: the IQ2_M GGUF **and** a larger port than section 7.2 said:
  `inkling2_cpu.c:19` includes `sys/mman.h`, so the 158 KB CPU library is POSIX (mmap/pthreads/dl) and needs
  Win32 `CreateFileMapping`/`MapViewOfFile` and threading before it will even compile with MinGW; the GPU host
  wrapper separately needs hipRTC + `LoadLibraryA` (section 7.2).
- **Tiel**: still no reference anywhere in the tree.

### Correction: the MoE models are on this machine (E:)

The earlier "model data missing" note checked only `~/.kindi`. The GGUFs are on `E:`:

| size | file |
|---|---|
| 73.9 GB | `Ornith-1.5-122B-Q4_K_M-UNCENSORED.gguf` |
| 35.9 GB | `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` |
| 24.8 GB | `Tiel-Coder-35B-A3B-MTP-APEX.gguf` (and `...-UD-Q5_K_XL.gguf`) |
| 20.8 GB | `Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf` |
| 10.6 / 8.5 GB | `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` / `Inkling-2-Mini-UD-Q2_K_XL.gguf` |
| 0.5 GB | `qwen35moe-mtp.gguf` (the A3B/Ornith MTP head) |

So **Tiel is a 35B-A3B coder** (qwen35moe family), and A3B/Ornith/Tiel/Inkling are data-ready. The blocker is
the engine path, not the models.

Progress on that path, verified today:

- **`qx_cpu.c` (the CPU expert kernels) compiles on Windows/MinGW.** `gcc -O2 -std=gnu11 -march=native
  -mavx2 -mfma -Ikindi -c kindi/qx_cpu.c` exits 0 and produces a 137 KB object; it includes
  `kindi/windows_port.h`, which supplies the POSIX pieces MinGW lacks. So the half that runs the off-card
  experts is no longer a port.
- **The remaining port is `qx_gpu.py`**: it compiles `qx_gpu.cu` with NVRTC and loads PTX through the CUDA
  driver API. On ROCm that must become hipRTC to a code object plus `hipModuleLoadData`, the same shape as
  section 7.2 for Inkling.
- **`Ornith-1.5-122B` is 73.9 GB against 47.9 GB of RAM.** It cannot be resident; it would need the
  `KINDI_A3B_EXPERTS=nvme` expert store (RAM budget `KINDI_XS_GB`) with the experts streamed from `E:`, and
  the engine port above before any of that can be measured. The 20.8 GB Ornith-35B-A3B is the right first
  target (47.9 GB RAM, 11.85 GB VRAM).

### The MoE models run on this machine (first measurement)

`E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf` loads and generates through the CPU qwen35moe
engine (`kindi/a3b_cpu.py`) with the in-file MTP head (`qwen35moe-mtp.gguf`):

```
A3B CPU: routed experts read in place from the mapped file
A3B CPU: MTP head (qwen35moe-mtp.gguf), draft vocabulary 40960 tokens
A3B CPU: 40 layers repacked, 13.9 GB, 12 threads (19 s)      LOADED in 20.8 s
```

| `KINDI_A3B_EXPERTS` | where the routed experts are | load | tok/s |
|---|---|---|---|
| `file` | streamed from the GGUF, page cache | 20.8 s | **1.07** |
| `ram` | repacked into RAM, 27.5 GB | 22.7 s | **3.17** |

That is the residency trade measured on the real model: 3x from keeping the experts resident, with the
file mode working when RAM is short (the 73.9 GB Ornith-122B only fits that way, and would need `nvme`).

The GPU side is closer than the earlier note claimed: `kindi_hip/patches.py` and `kindi_hip/qx_bridge.py`
already port `qx_gpu.py` to hipRTC, and on this machine the patched `Kernels` compiles `qx_gpu.cu` for
gfx1031 and loads **92 of 92 kernels** in 0.1 s from cache; ROCm PyTorch 2.15 sees the card
(`hip 7.16`, "AMD Radeon RX 6700 XT"); and `qx_cpu.c` compiles with MinGW. The next step is the documented
A3B split - dense layers on the GPU through `qx_gpu`, the routed experts on the CPU - which is now
unblocked on this machine for the first time.

Tiel is a 35B-A3B coder (`Tiel-Coder-35B-A3B-MTP-APEX.gguf`, 24.8 GB), i.e. the same qwen35moe family, so
it takes the same engine with an MTP block.
