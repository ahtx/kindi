# RDNA2 (RX 6700 XT, gfx1031) support matrix

What a 6700 XT owner can run today with this tree, measured on one machine,
with the exact command for each. The point is support: does it load, does it
decode, does it exit clean. Throughput at depth lives in
[BENCHMARKS_AMD.md](BENCHMARKS_AMD.md); the DeepSeek numbers are in
[DEEPSEEK4.md](DEEPSEEK4.md).

| | |
|---|---|
| card | AMD Radeon RX 6700 XT, gfx1031, 40 CU, 12 GiB, wave32, no WMMA |
| runtime | HIP 7.16.26332, driver 71626332 |
| host | Ryzen 5 5600X, 47.9 GiB RAM, Windows |
| smokes | 3-token prompt, 2 generated tokens, ctx 1024, `KINDI_MODE=plan` |

## Status

| family | file used | status | measured |
|---|---|---|---|
| **qwen35moe** | `Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL` | **works** | 0.02-0.03 s/token |
| **qwen35moe** | `Tiel-Coder-35B-A3B-MTP-APEX` (Q5) | **works** | 0.02 s/token |
| **qwen35moe** | `Ornith-1.5-122B-UD-IQ2_XXS` (39 GB) | **works** | 0.04 s/token |
| **qwen4exp** | `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M` | **works** | 0.050 s/token |
| **qwen4exp** | `Whittle-Next-27B-A3B-v4.4-Q5_K_M` | **works** | 0.048 s/token |
| **qwen4exp** | `Qwen3.8-Flash-Next-REAP-320` (62 GB) | **works** | 0.080 s/token |
| **k2-horizon** | `K2-Horizon-MoVA-36B-A4B-Q4_K_M` | **works** | top5 sane, 3/3 positions |
| **deepseek4** | `DeepSeek-V4-Flash-0731-K160-IQ2XXS...` (53.5 GB) | **works** | 0.13 s/token prefill, 0.16-0.28 decode |
| **inkling2_loop** | `Inkling-2-Mini-GSQ-RCO-IQ3_S` | **FAILS on GPU** | see below |
| ternary Bonsai / Bitnet | packs under `~/.kindi` | not smoked here | documented in BENCHMARKS_AMD.md |
| dense kq (MiniCPM5, Qwen2.5) | `MiniCPM5-2B-Q4_K_M` | not smoked here | dense `kq` engine |
| qwen3moe (Coder53) | no file on disk | untested | needs a Coder53 GGUF |
| deepseek41 | `C:\models` shards | **blocked** | `kindi/dsv41_cpu.c` is POSIX-only (mmap/pthread); no Linux toolchain on this host |

Seven of eight families with weights on disk load and decode. The one GPU
failure and the one blocked family are below, with what is known.

## The one GPU failure: inkling2

```
inkling2_gpu: CUDA error unspecified launch failure
  at C:\Users\rr\.cache\kindi\inkling2_gpu_hip_host_<hash>.dll.c:624
RuntimeError: ik_gpu_init failed for mode gpu_full
```

- Reproduced on **both** Inkling files (`GSQ-RCO-IQ3_S` and `UD-Q2_K_XL`), so
  it is not the quant.
- All modes (`gpu_full`, `gpu_pinned`, `hybrid_multi`, `gpu_full_multi`,
  `hetero_k420`) share the same init, so there is no mode to fall back to.
- Line 624 is `upload_dense_slice()`, line 661 the expert upload beside it.
  The error is **asynchronous**: it surfaces at the `CK()` of a later
  allocation, which means a repack kernel launched just before it faulted.
  The suspects are `FN_REPACK_Q4` / `FN_REPACK_Q8` in
  `kindi/inkling2_gpu.cu` - the dense-slice repack is the first GPU work the
  process does, and it is the only thing running when the fault is reported.
- Workaround today: the CPU path (`hip_moe/test_inkling.py`), documented at
  8.0 / 5.7 tok/s in BENCHMARKS_AMD.md.

## The one blocked family: deepseek41

`kindi/dsv41_cpu.c` is a POSIX engine (`sys/mman.h`, `pthread`, AVX2). It
builds with `gcc` on Linux and cannot build with MinGW on Windows; there is
no WSL on this host. The engine itself is complete (the IQ4_NL engram decode
was validated bit-exact against the real 110.6 GB table, commit `08763de`);
what is missing is a Windows port or a Linux host.

## Two gaps that show up while using it

### MXFP4 experts have no CPU path

`Qwen3.5-35B-A3B-UD-Q4_K_XL` carries **MXFP4** expert tensors (ggml type 39).
The GPU kernels read them (type 39 is in the supported list in
MODEL_TYPES_AND_PLAN.md), but the CPU expert pool does not, so the file fails
at load with:

```
ValueError: layer 0: expert types 39/39 are not supported
```

The same model in a format the pool knows (Ornith-1.5-35B, Tiel-Coder) runs
fine, so this is a format gap, not an architecture gap. Adding it means a
`qx_block` case (17 bytes per 32 values), an E2M1 decode scaled by E8M0
(`kvalues_fp4 / 2 * 2^(e-127)`), and the type added to `QX_TYPES` in
`kindi/qx_cpu.c`.

### The card-engine path (`kindi/qwen4exp_gpu.py`) faults

`tools/qwen_bench.py` and any other caller of `kindi.qwen4exp_gpu.Model`
load, place experts and then die in `amdhip64_7.dll` at an
`empty_strided_cuda` allocation (0xC0000005), with or without a 4 GiB
reserve, at 1k-token prompts as well as 16k. The documented runners in
`hip_moe/` do not use that path and are unaffected. The environment also
warns that the kernels were compiled against `10.1.0a20260816` while the
installed ROCm is `10.1.0a20260817`.

## Reproducing the matrix

```
powershell -ExecutionPolicy Bypass -File tools/rdna2_matrix.ps1
```

One log per model under `%TEMP%\opencode\rdna2\`, the pass/fail summary in
`matrix.txt`. Override a single step by running its script with the env it
lists; the smoke is deliberately tiny (3 prompt tokens, 2 generated) so the
whole matrix is minutes rather than an afternoon.

## What a 6700 XT owner needs

1. ROCm/HIP with gfx1031 support, and `HSA_OVERRIDE_GFX_VERSION=10.3.1`
   unless the runtime already reports gfx1031.
2. The `kindi_hip` shim installed before any engine import
   (`from kindi_hip import install; install()`), which is what routes
   `nvcuda.dll` and the kernel launches onto HIP.
3. `OMP_NUM_THREADS` set to the physical cores, not the SMT threads: the CPU
   expert pool is the decode path for any model bigger than the card.
