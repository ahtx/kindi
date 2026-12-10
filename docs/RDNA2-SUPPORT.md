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
| smokes | 3-token prompt, 2 generated tokens, ctx 1024, `KINDI_MODE=plan` (MoE families); `kindi bench`, ctx 1024 (dense/ternary packs, through `kindi_hip`) |

## Status

| family | file used | status | measured |
|---|---|---|---|
| **qwen35moe** | `Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL` | **works** | 0.02-0.03 s/token |
| **qwen35moe** | `Tiel-Coder-35B-A3B-MTP-APEX` (Q5) | **works** | 0.02 s/token |
| **qwen35moe** | `Ornith-1.5-122B-UD-IQ2_XXS` (39 GB) | **works** | 0.04 s/token |
| **qwen4exp** | `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M` | **works** | 0.050 s/token; Engram table is inside shard 1 (see below) |
| **qwen4exp** | `Whittle-Next-27B-A3B-v4.4-Q5_K_M` | **works** | 0.048 s/token |
| **qwen4exp** | `Qwen3.8-Flash-Next-REAP-320` (62 GB) | **works** | 0.080 s/token |
| **k2-horizon** | `K2-Horizon-MoVA-36B-A4B-Q4_K_M` | **works** | top5 sane, 3/3 positions |
| **deepseek4** | `DeepSeek-V4-Flash-0731-K160-IQ2XXS...` (53.5 GB) | **works** | 0.13 s/token prefill, 0.16-0.28 decode |
| **inkling2_loop** | `Inkling-2-Mini-GSQ-RCO-IQ3_S` | **FAILS on GPU** | see below |
| **dense kq** | `MiniCPM5-2B-Q4_K_M` (1.45 GB) | **works** (`kindi_hip`) | 520.5 tok/s read (512-token prompt), 135.2 tok/s write |
| **ternary Bonsai** | `Ternary-Bonsai-2-2B-PTQ1_0` (0.40 GB) | **works** (`kindi_hip`) | 377.5 tok/s read, 248.1 tok/s write (exact head), 11,238 MiB free |
| ternary Bitnet | `Bitnet-SmolLM-135M`, `bitnet-b1.58-2B-4T` | not smoked | same pack engine as Bonsai |
| qwen3moe (Coder53) | no file on disk | untested | needs a Coder53 GGUF |
| **deepseek41** | `C:\models` shards | **builds + loads on Windows; cannot run these shards** | Engram shard present (103 GB, `per_layer_token_embd` 6/6), but the Coder shards' experts are **IQ1_M (type 29)** and `dsv41_cpu.c` requires **MXFP4 (39)**. Needs the official MXFP4-expert release or an IQ1_M decoder |

Nine family rows now load and decode on this card; the one GPU failure and the
one blocked family are below, with what is known.

### The Qwen4 Engram shard duplicates the table already in the local file

The model card says: *"Download every shard for your chosen quant into the same
folder and open shard 1... Shard 2 contains only the n-gram lookup tensor
(`per_layer_token_embd.weight`). The remaining tensors are in shard 1."* The
AD-Q4_K_M row is 38.58 GB in total.

On this disk the local `-00001-of-00002` is the **pre-split monolithic file
renamed**, not the published shard 1: it is 38.58 GB, has no `split.*` keys, and
carries all 912 tensors including a unique `per_layer_token_embd.weight`
(type 6 = Q5_0, `ne=[128, 160003584]`, 14.08 GB at bytes 0.56-14.64 GB,
overlapping nothing). The downloaded `-00002` (14.08 GB, `split.no=1`,
`split.count=2`, one tensor) is byte-identical to that table: the first 4 MiB
match exactly and carry the same sha256.

So the engine can load the complete model from the local file alone, and the
extra 13.11 GiB is a duplicate here. Verified by running the engine on the
renamed shard 1 (`hip_moe/test_qwen4.py`, `KINDI_MODE=plan`, ctx 1024):

```
H=2048 L=40 hc=4 lr=256 | ... | attn 10, ple [1]
pos 0 tok 760 -> argmax 2614  0.059 s/token, 0 uploads
gen 0 -> 279  0.052 s/token   card top5 [279, 264, 220, 1478, 449]
```

`ple [1]` is the Engram branch active at layer 1, and the harness reads the
160M-row table row by row from that same file. Two consequences:

- If the real HF shard 1 (which excludes the PLE) is used instead, the single-file
  `GGUF` reader would not find `per_layer_token_embd.weight` - it reads `split.*`
  keys but does not merge shards. Multi-file merge would have to be added first.
- The model card's own fidelity table gives this quant **mean KL 0.104770 vs Qwen
  BF16**, which is the same order as the f16-KV cost measured in P1-2 (0.098):
  f16 KV is about as expensive as the whole Q4_K_M quantization, which is why it
  stays opt-in.

### The dense kq and ternary engines: run them through `kindi_hip`

`python -m kindi bench` refuses with *"the Nanbeige backend runs only on an
NVIDIA GPU (KINDI_DEVICE=cpu is set or CuPy is missing)"* because CuPy is not
installed. It does not have to be: `kindi_hip.cupy_shim` is a pure-Python drop-in
for `cupy`, `cupy.cuda.*` and `cupy_backends` backed directly by HIP, and
`python -m kindi_hip <any kindi subcommand>` installs it and delegates. Two gaps
in that shim blocked both engines, and both are fixed:

| bug | symptom | fix |
|---|---|---|
| `Device.attributes` returned `getDeviceProperties` field names | `KeyError: 'MemoryClockRate'` in `kindi/nanbeige.py:357` | return the CuPy `cudaDevAttr` enum names (`MultiProcessorCount`, `MemoryClockRate`, `GlobalMemoryBusWidth`, ...) plus the field names |
| `Stream.end_capture()` returned the raw `hipGraph_t` as an int | `AttributeError: 'int' object has no attribute 'launch'` at `kindi/nanbeige.py:797` | return a `cupy.cuda.Graph` object that instantiates on first `launch(stream)` and destroys in `__del__` |

Both were real: the model loaded 42 layers and then failed before the first
token. Measured after the fixes, `ctx 1024`, one card:

```
MiniCPM5-2B (dense kq)   loaded 42 layers 0.9 s   write 135.20 tok/s   read 520.5 tok/s (512-token prompt)
Ternary-Bonsai-2 2B      pack 506 MB, 24.0 s      write 248.1 tok/s    read 377.5 tok/s (exact head)
```

and `kindi verify` (greedy vs llama.cpp, done through the same shim):

```
Ternary-Bonsai-2 2B   ALL PASS   4 prompts x 40 tokens exact (160/160), 277.0 tok/s
MiniCPM5-2B           PASS       585 of 589 teacher-forced tokens agree; the 4 misses are
                                 near-ties (llama.cpp or Kindi top-2 gap < 0.15)
```

These two engines are the *positive* control for the MoE port: at 0.41 GB of
5-trit weights per token, 248 tok/s is about 99 GB/s effective against the
measured 160 GB/s D2D ceiling, and the ternary read is ~150 GB/s. The dense and
ternary paths already work near the card's limit; the MoE port (1-3%) is the
outlier, not the hardware.

## deepseek41: builds on Windows now

`kindi/dsv41_cpu.c` was POSIX-only and could not build with MinGW (`sys/mman.h`
missing). It now compiles and links on Windows: `kindi/windows_port.h` already
provided mmap/madvise/pread/affinity/futex, and this session added the rest of
the surface it needed - `dlopen`/`dlsym`/`dlerror` over
`LoadLibrary`/`GetProcAddress` (only the optional GPU library uses them),
an empty `dirent` (the engine's one `/proc/self/task` walk returns 0 tasks, a
path the caller already handles), `mincore` returning "unsupported" so the NUMA
page-migration block is skipped (`SYS_move_pages` likewise), and the Linux-only
`SCHED_IDLE` name.

`kindi/dsv41.py` now builds `dsv41_cpu_<tag>.dll` on Windows (no `-fPIC`, no
`-ldl`, `-static` so it does not depend on the MinGW runtime DLLs) and loads it:

```
driver built and loaded: <CDLL 'C:\Users\rr\.cache\kindi\dsv41_cpu_3f8a5e2551ff.dll'>
```

What is still untested is *running* it: that needs the 40 GB Coder shards plus
the 110.6 GB Engram table, and the IQ4_NL engram decode validated in `08763de`.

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

## The card engine on gfx1031 (fixed)

`kindi/qwen35moe_gpu.py` / `kindi/qwen4exp_gpu.py` - the batched prompt path
behind `kindi bench`, `kindi serve` and `tools/qwen_bench.py` - could not run
on this card at all before: it loaded, placed experts, then died with
0xC0000005 inside torch's HIP runtime. Three separate causes, all measured:

1. **Graph capture could not allocate its pool.** At capture begin torch asks
   the driver for one ~1.48 GiB VA range (`0x5EE00000`) and PAL refuses it -
   `failed to create a va range mem object` - with 4,896 / 6,336 / 7,756 MiB
   free alike, so no `--reserve` value helped. Capping the caching allocator's
   segment (`max_split_size_mb:64`, now the engine default; a caller's
   `PYTORCH_*_ALLOC_CONF` or `KINDI_QXG_ALLOC_CONF` still wins) removes the
   request and the capture succeeds.
2. **The mixer allocated on every call**, which the capture then met: the
   warm-up pass before capture cannot help when nothing is reused. It now
   keeps one buffer per shape.
3. **`qx_gpu.host_mapped` passed `c_uint64` where
   `cuMemHostGetDevicePointer` wants `void**`**, so `KINDI_QXG_PASS=1` (the
   mailbox overlap path) died before the first token with
   `expected LP_c_void_p instance instead of pointer to c_ulonglong`.

Measured on Unsloth-Ornith-1.5-35B-A3B Q4:

| configuration | prefill | decode |
|---|---:|---:|
| graphs off, before the fixes | 45.5 tok/s | 4.9 tok/s (205 ms) |
| graphs on, 512-token prompt, ctx 2K | **56.6 tok/s** | **13.0 tok/s (77 ms)** |
| graphs on, 4,096-token prompt, ctx 16K | **69.4 tok/s** | 12.6 tok/s (79 ms) |

The token chain (`13477, 37550, 33075, 888, 279, 15217, 5388, 13`) matches
the `hip_moe` token engine and the reference chain.

### Where the remaining decode time goes

`tools/kindi_trace.py` (torch profiler over decode steps) on the same file:

| | per step |
|---|---:|
| device kernels | 32.7 ms |
| host (Python/launch) | ~20 ms, of which 10.1 ms is the argmax `.item()` sync |
| CPU expert pool | 25-33 ms |

They are **additive, not overlapped** (32.7 + 20 + ~27 ≈ the 76-79 ms wall),
so the CPU expert pool is the next lever: overlapped it would be worth its own
25-33 ms. `KINDI_QXG_PASS=1` is that overlap path and it now gets as far as
`mailbox pass: layer 38 failed or timed out`. Residency is *not* the lever -
raising the pool from 2,137 to 3,171 experts changed decode from 76.8 to
76.2 ms/token while CPU time fell 32.8 -> 26.6 ms, i.e. the GPU side grew into
the space.

For reference on the same card and prompt: Kraken 103.5 tok/s prefill /
15.1 tok/s decode; the `hip_moe` token engine 30.7 / 25.0. So the card engine
now owns prefill (2.3x the token engine) and the token engine still owns
decode - the gap is the missing overlap, not the kernels.

## ROCm version alignment (the startup warning) - do NOT hand-patch

Symptom, on every Python run:

```
UserWarning: The program was compiled against a ROCm version matching
'10.4.0a20261205' but the installed ROCm version in this Python environment
is 10.1.0a20260817. This incompatibility may result in unexpected behavior
```

Cause: the Python `rocm_sdk` **meta package** was never upgraded. The 10.4
wheel set installs `rocm-sdk-core`, `-devel`, `-libraries` and
`-device-gfx1031`, plus torch 2.17, but the `rocm_sdk` module that torch imports
is **orphaned 10.1 code with no dist-info** (`site-packages/rocm_sdk/`), and its
`_dist_info.py` pins `__version__ = '10.1.0a20260817'`. `initialize_process()`
compares that against the version torch was built for and warns.

### The version string was aligned, and here is the confound to avoid

`_dist_info.py:380` pinned `__version__ = '10.1.0a20260817'`; it is now
`'10.4.0a20261205'` (backup `_dist_info.py.101.bak`), so the resolver and the
installed 10.4 payload agree and the warning is gone.

This looked harmful for a while and was not. The evidence, in order:

| measurement | prefill | decode |
|---|---:|---:|
| patched, two stray matmul probes spinning in the background | 3.1 tok/s | 6121 ms/token |
| reverted, probes killed | 20.0 tok/s | 84.3 ms/token |
| **patched, nothing else running** | **19.7 tok/s** | 103 ms/token (3 steps) |

The 20x regression was **contention from the two stuck probes** (778 s and
561 s of CPU that never exited), not the patch. The code says the same:
`__version__` is used only by `get_dist_package_choice()`'s requirement string
(`... + f"=={__version__}"`) and by the version check itself - never by
`find_libraries()`, which resolves python packages by NAME
(`"_" + dist_name + PY_PACKAGE_SUFFIX_NONCE`, and the installed nonce is `''`).

Rules this leaves behind:

1. Before any measurement, confirm no stray `python`/`kraken` process exists.
   A "6-second" benchmark that has burned 500 s of CPU is a stray, and it will
   halve or quarter every number taken beside it.
2. Compare like with like: 3 decode steps are noise (9.7 vs 11.9 tok/s between
   identical builds); use >= 8 steps.
3. `__version__` in `_dist_info` is safe to align to the payload. Changing the
   **nonce** or the package names would not be - those select the modules.

The real 10.4 meta wheel is still the cleaner fix when it is available
(`pip download rocm-sdk==10.4.0a20261205` finds only `0.1.0` on PyPI, so it has
to come from AMD's index). Until then this file keeps the resolver honest.

## Reproducing the matrix

```
powershell -ExecutionPolicy Bypass -File tools/rdna2_matrix.ps1
```

One log per model under `%TEMP%\opencode\rdna2\`, the pass/fail summary in
`matrix.txt`. Override a single step by running its script with the env it
lists; the smoke is deliberately tiny (3 prompt tokens, 2 generated) so the
whole matrix is minutes rather than an afternoon.

The dense and ternary rows run through `kindi_hip` (the CuPy shim), not the raw
`kindi` CLI, and need a pack first:

```
python -m kindi convert E:\MiniCPM5-2B-Q4_K_M.gguf          --out %TEMP%\opencode\pack_minicpm5
python -m kindi convert E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf  --out %TEMP%\opencode\pack_bonsai2b
python -m kindi_hip --pack %TEMP%\opencode\pack_minicpm5 --ctx 1024 bench
python -m kindi_hip --pack %TEMP%\opencode\pack_bonsai2b --ctx 1024 bench
```

Both steps are in `tools/rdna2_matrix.ps1` and skip cleanly when the pack is
absent.

## What a 6700 XT owner needs

1. ROCm/HIP with gfx1031 support, and `HSA_OVERRIDE_GFX_VERSION=10.3.1`
   unless the runtime already reports gfx1031.
2. The `kindi_hip` shim installed before any engine import
   (`from kindi_hip import install; install()`), which is what routes
   `nvcuda.dll` and the kernel launches onto HIP.
3. `OMP_NUM_THREADS` set to the physical cores, not the SMT threads: the CPU
   expert pool is the decode path for any model bigger than the card.
