# RDNA2 / Kindi - open work

The items below are the ones identified by measurement and **not** done yet.
Each carries the evidence that put it on the list, the files it touches, the
change, and the gate that would close it. Done items are at the bottom so the
list stays auditable.

Machine: RX 6700 XT (gfx1031, 12 GiB), Ryzen 5 5600X, 47.9 GiB RAM, Windows,
ROCm 10.4 / torch 2.17.0a0+rocm10.4.0a20261205, HIP 7.18.26484.

Priorities: **P0** blocks a user-visible capability, **P1** measured speed on
the table, **P2** hardening / evidence quality.

---

## P0-1 - MXFP4 (ggml type 39) CPU expert decoder - **DONE** (`dbe0b85`)

- [x] Type 39 added to `kindi/qx_cpu.c` at every dispatch point: enum,
      `qx_block` (17 bytes / 32 values), AVX2 `qx_codes`, scalar `qx_codes_ref`,
      `QX_TYPES`, and the `qx_dequant` scale.
- [x] Bit-exact against llama.cpp's `dequantize_row_mxfp4` on real rows of
      `blk.0.attn_gate.weight` (ne=[2048, 4096]) in
      `E:\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf`.
- [x] Both paths agree: the scalar decode bit-for-bit, and the AVX2 kernel
      through `qx_row_dot` on all 2,048 values with worst relative error 0.00e+00
      (`tools/mxfp4_check.py`; it builds the real translation unit with the
      pool/store symbols stubbed).
- [ ] Still to do: run the file in the engine (needs an 18 GB load) and confirm
      the matrix row turns green.
- Note: `moe_cpu.c` (the DS4 engine's CPU path) already implemented MXFP4 with
  the other convention (true E2M1 codes and 2^(e-127)); the two are equivalent
  and both are now in the tree.

Why: the GPU kernels read type 39 (it is in the supported list in
`docs/MODEL_TYPES_AND_PLAN.md`), the CPU pool does not, so the load dies with

```
ValueError: layer 0: expert types 39/39 are not supported
```

Reference (from the local llama.cpp `ggml-quants.c`):

```
block_mxfp4 = { uint8_t e; uint8_t qs[QK_MXFP4/2]; }   // 17 bytes, QK=32
d  = GGML_E8M0_TO_FP32_HALF(e)                          // e == 0 -> 2^-127 path
y[j]        = kvalues_mxfp4[qs[j] & 0x0F] * d
y[j + 16]   = kvalues_mxfp4[qs[j] >> 4]   * d
kvalues_mxfp4 = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
```

Note the half layout: the first 16 values come from the low nibbles and the
**next 16** from the high nibbles of the same 16 bytes - not interleaved.

---

## P0-2 - Mailbox pass deadlocks at layer 38 - **NOT VIABLE on this host**

Evidence gathered (keep for anyone who tries again):

- With `KINDI_QXG_PASS=1` the prompt pass works (128 tokens in 3.99 s = 32 tok/s)
  but is **slower** than the normal path (46-48 tok/s): the card posts the
  routing and then waits while the CPU serves the experts, so nothing overlaps
  on a prompt of that size.
- The first decode step deadlocks: `pass debug l38: posted 1 done 0`, l39 the
  same, and `queue idle (graph blocked on a wait, no kernel error)`. So the card
  posted and is waiting for the CPU, while the CPU's serve loop is waiting for a
  post it never observes - a lost wake, not a slow layer.
- Raising the deadline (`KINDI_QXG_PASS_TIMEOUT=300`, added in `bc2a82a`) does
  not unblock it: the serving threads spin (947 s of CPU in ~2 min wall) until
  the run is killed. The deadline is not the cause.
- Even if fixed, the upside is bounded by `min(CPU experts, device time)`. Those
  are 27 ms and 33 ms (`tools/kindi_trace.py`), so the ceiling is ~27 ms/token
  against a 76 ms token - real, but not worth a path that can wedge.

Decision: the mailbox pass stays **off** (it already defaults off). The plain
CPU-expert decode (79 ms/token, 12-13 tok/s) is the fastest stable path here,
and the prefill work (P0-3) is measured negative, so decode on this host is
bounded by the CPU pool, not by a missing overlap.

If it is ever revived: instrument the **card side** (per-layer global timer in
the pass graph, like `KINDI_QXG_TIMELINE` does for the window pass) rather than
the host, because the host view cannot distinguish "never posted" from
"posted late" once the queue is idle.

---

## P0-3 - Prefill: get the cold experts onto the card - **MEASURED, NEGATIVE**

Result (256-token prompt, ctx 4096, reserve 4.0, `KINDI_QXG_STAGE=1`,
`KINDI_QXG_STAGE_MAX=32`, RX 6700 XT):

| arm | prefill | cpu_experts | staged |
|---|---:|---:|---:|
| CPU path (staging off) | **5.74 s = 44.6 tok/s** | 3.59 s | 0 |
| staging on | **56.57 s = 4.5 tok/s** | 0.19 s | 330 experts / 643 MB |

The CPU expert time did collapse (3.59 s -> 0.19 s), so the plumbing works -
but the copies come from the **GGUF mapping**, whose pages are not resident
(the CPU pool holds its own decoded copy), so every staged expert faults in
from disk: 643 MB of random 0.6 MB reads costs ~50 s here. Moving cold experts
to the card is therefore slower than computing them on this host.

What would make it win, and why it is not available here:
- the raw expert bytes must already be in RAM. A page-locked copy was tried
  (`ed03503`): 19.7 GB on top of the CPU pool's ~20 GB made the whole machine
  sluggish (`E:0`/VRAM spill), so that route is closed on 48 GB of RAM.
- or the file must be small enough that the mapping stays cached, i.e. a model
  that already fits - a different regime from the one this path exists for.
- the third option is fixing the engine's own ring (`_experts_stream`), which
  fails earlier with `hipErrorInvalidValue` on a 151 MB VMA the driver refuses.

Status: staging stays **off by default**; the code and the bounded buffer are
kept (`20cc4e3`) because the measurement is why the negative is known, and
because a host with the model in RAM would show a different number.

Buffer safety (learned the hard way): the first version grew its buffer per
layer and walked dedicated VRAM to 12.0/12.0 GB, after which Windows spilled to
shared memory and the desktop went sluggish at 3% 3D utilisation. It is now one
allocation, capped by `KINDI_QXG_STAGE_MAX`, refusing below 2,400 MB free.

---

## P1-1 - rocBLAS resident-FP16 A/B - **REFUTED by the roofline (analysis, not built)**

The plan was: expand the plan's resident experts to FP16 once, then run one
fused `gemm_ex` per resident expert, gated on prompt-logits KL. The arithmetic
says it cannot pay on this host, using only measured numbers:

```
per (expert, token) pair: gate 512x2048 + up 512x2048 + down 2048x512
                        = 3.15M MAC = 6.3 MFLOP
per token (8 experts x 40 layers)      = 2.0 GFLOP
at the measured fp16 ceiling 18.41 TFLOP/s = 0.11 ms per token
measured device time per token             = 32.7 ms   (tools/kindi_trace.py)
                                             ^ 0.3%
```

So the expert *arithmetic* is 0.3% of the device time; the rest is launches,
copies and waits. Replacing packed kernels with fp16 rocBLAS changes the 0.3%,
and it is exactly the arithmetic-to-transfer trade that failed twice today
(staging: 643 MB of faults for 3.4 s of CPU math; mailbox: a deadlock for
<=27 ms). The same arithmetic also explains the CPU side honestly: 2.0 GFLOP a
token x 256 tokens = 512 GFLOP, which at the pool's ~150 GFLOP/s is 3.4 s -
measured `cpu_experts 3.59 s`.

What *would* make it worth building: the model's raw bytes resident in RAM (so
the expansion does not fault from disk) **and** the CPU pool removed from the
path. Neither holds on 48 GB, so the experiment is closed by analysis with the
retest condition stated rather than run.

## P1-3 gate - exercised (`KINDI_HOST_GB`)

| run | result |
|---|---|
| `KINDI_HOST_GB=8 KINDI_HOST_STRICT=1` | **refused**: `RuntimeError: host expert memory 13.9 GB exceeds KINDI_HOST_GB=8.0: raise the card budget (lower KINDI_QXG_RESERVE_GB / --reserve), lower the context, or raise the cap` |
| default (no env) | reports `host experts: 13.9 GB resident for the CPU pool (cap 35.5 GB, RAM - 16 GB)` and runs |

- [ ] Implement the A/B from `docs/ROCBLAS-EXPERTS.md`: expand the plan's
      resident experts to FP16 once, run one fused `gemm_ex` per expert for
      resident picks, packed kernels for the rest.
- [ ] Gate: prompt logits KL against the packed baseline (fused ≠ split by
      3.9e-3, so bit-exactness is not available), plus prefill tok/s, decode
      tok/s (expected unchanged - that is a result), peak VRAM, expansion bytes
      and seconds.
- [ ] Decision rule already measured: 12-15 TFLOP/s at T≥128, launch-bound at
      T≤8; only a **resident, reused** FP16 copy can win, because FP16 is 3.55x
      the bytes.

---

## P1-2 - DS4 f16 KV contradiction - **RESOLVED: the write and read are exact; the KL is real**

- [x] The cache-content diff exists and ran: `--kv-dump PREFIX --kv-layer 0,2`
      (a layer's 128 attention rows plus its compressed rows), `KINDI_DSV4_KV_SRC=1`
      (pre-write source rows, for a within-run check), `tools/kv_f16_diff.py`
      (bit comparison) and `tools/ds4_attn_ref.py` (NumPy `k160_attn` reference).
- [x] Result: the f16 store equals `cast(source)` bit for bit (16/16 attention
      rows, 4/4 compressed rows, layer 2, within one run), and cross-run layer 0
      is 128/128 bit-identical. The GPU's attention output matches the NumPy
      reference built from its own f16 rows to 4.9e-07 absolute (1.9e-07
      relative). So neither the f16 write nor the f16 read is wrong.
- [x] The difference is arithmetic *after* the cache: f16 rounding changes one
      layer's attention output by 5.7e-04 absolute, and end to end f32-vs-f16 KV
      gives mean KL **9.83e-2**, max **3.58e-1**, argmax **7/16** - the recorded
      0.098/0.358/43.8% reproduced exactly (`lg0.npy` vs `lg1.npy`, 16 ids).
- [x] The CPU oracle's 6.4e-7 does **not** reproduce at 2 tokens: the re-run gives
      mean KL **9.68e-8** (pos 0 3.1e-11, pos 1 1.9e-7), 2/2 top-1, same top-5 as
      f32 at both positions - while the GPU's pos 0 already differs by 1.6e-4.
      So the oracle's f16 flag changes its logits ~1e-7 where the GPU changes
      ~1e-4 at the same position. The code says the oracle's rounding is genuine
      (`apply_rope` and `rmsnorm` upcast to f32, `cache` is f32, the write casts
      through `_KV_DTYPE`), so this is **still open**. Next step: dump the
      oracle's stored row for layer 0/pos 0 in both modes and compare it with the
      GPU's row (one forward per mode, ~3 min each).
- [x] Metric context, from an independent engine: Radiance (Codeberg, 2.9.0) measures
      Qwen4-35B with BF16 weights + int8 KV at **mean KL 0.1366 but stable-position
      KL 0.00146**, and warns "over long sequences the model amplifies any
      perturbation... compare quants by median, tail, top-1 or stable-position KL
      rather than mean KL alone". Our DS4 f16-KV mean 0.098 on 16 positions is the
      same regime, so the gate number should be restated as median/stable-position
      KL, not only the mean.
- [x] Settled at the row level. The oracle's hook saves the pre-write and stored
      row; with `KINDI_REF_KV_F16=1` its store is **exact rounding** (`stored ==
      cast(src)` on **512/512 bits**, dtype float32, KV_DTYPE float16). But the
      oracle's f32 row and the GPU's f32 row share **0/512** bits and differ by
      **6.887e-3 max** - 30x the f16 rounding - because the oracle runs the dense
      weights in f16 while the GPU uses the file's Q8_0/F16 bytes. `cast(oracle)`
      matches the GPU's f16 row on only 33/512 bits.
- [x] Conclusion: the 6.4e-7 and the 0.098 are the sensitivities of **two
      different numerical models** to the same f16 write; the CPU oracle is not a
      reference for the GPU. Within the GPU the path is proven: write exact
      (16/16 rows == cast(source)), read exact (4.9e-07 vs NumPy), end-to-end
      mean KL 9.83e-2. No GPU bug remains in P1-2.
- [x] Decision: f16 stays opt-in; rot4/turbo3 must be compared against the
      measured 0.098 mean KL **and** its stable-position/median counterpart, not
      against 6.4e-7. (`tools/oracle_kv_row.py` holds the comparison.)

---

## P1-3 - Host-RAM guard (the machine-hygiene fix) - code landed, gate open

- [x] `KINDI_HOST_GB` caps the CPU pool's resident expert bytes, computed from
      the plan (host experts per layer × bytes per expert), a warning by default
      and a refusal with `KINDI_HOST_STRICT=1`; the message names the knobs
      (`KINDI_QXG_RESERVE_GB`, the context, the cap). `391eced`.
- [ ] Gate: a run with `KINDI_HOST_GB=8 KINDI_HOST_STRICT=1` refuses with the
      reason on a 21 GB model, and a run with a large cap reports the number
      instead of the machine going sluggish.
- [ ] Optional next: make the *default* the installed RAM minus a 16 GB
      headroom, so no one has to know the variable exists.

- [ ] Bound the engine's host memory, not a lock call: a load parks ~20.1 GB in
      the CPU expert pool ("RAM 51.5 GB, 20.1 GB page-locked (experts + tables)")
      on top of the model's page cache, and two such processes (or the old
      19.7 GB pinned copy **plus** the pool) push Windows into trimming and the
      desktop becomes sluggish. There is no `VirtualLock` in the C sources; the
      figure is the pool's resident expert memory, so the knob has to be its
      size.
- [ ] Add `KINDI_HOST_GB` (default: a fraction of installed RAM) that caps the
      host expert corpus and the page-lock accounting, and make the existing
      startup line report the cap and what it clamped.
- [ ] Refuse to start, with a named error, when the plan exceeds it.
- [ ] Gate: a run with `KINDI_HOST_GB=8` obeys or refuses with the reason, and
      measured RSS stays under the ceiling.

Note: `kindi/windows_port.h` already exists (MinGW shims for mmap/madvise/pread/
affinity, used by `moe_cpu.c`, `qx_cpu.c`, `xstore.c`, `fncpu.c`,
`inkling2_cpu.c`), so this item is about policy, not portability.

---

## P1-4 - Support-matrix gaps

- [x] `deepseek41`: **builds and loads on Windows now** (`391eced`). Added the
      dlfcn/dirent/mincore/SCHED_IDLE shims to `kindi/windows_port.h`, the
      Windows include branch in `dsv41_cpu.c`, and the Driver build in
      `dsv41.py` (no `-fPIC`/`-ldl`, `-static`). All four translation units
      compile, the DLL links with no missing symbols, and
      `kindi.dsv41.lib()` loads it.
- [ ] `deepseek41` **running** is blocked by the expert codec, not by the Engram:
      the Engram shard is present (`C:\models\...-00006-of-00006.gguf`, 103 GB,
      `per_layer_token_embd.weight` `[256,768022850]`, split 6/6, 6 shards
      discovered by `dsv41.shards()`), but the first real run stops with
      `blk.11.ffn_down_exps.weight uses GGUF type 29, but the DeepSeek expert
      kernels require MXFP4 (39)`. Type 29 is **IQ1_M**. Needs either the official
      MXFP4-expert DeepSeek-V4.1 release (the file `families.json` names) or an
      IQ1_M expert decoder in `dsv41_cpu.c`.
- [ ] `qwen3moe` (Coder-53B): no file on this host - record as untested, or fetch
      one and smoke it.
- [x] Ternary Bonsai and dense `kq` are smoked through the matrix now, through
      `python -m kindi_hip` (the pure-Python CuPy shim over HIP). Two shim bugs
      had to be fixed first, both fatal before the first token:
      `Device.attributes` returned `getDeviceProperties` field names where
      `kindi/nanbeige.py:357` reads the `cudaDevAttr` enum form
      (`KeyError: 'MemoryClockRate'`), and `Stream.end_capture()` returned the
      raw `hipGraph_t` int where `kindi/nanbeige.py:797` calls
      `graph.launch(stream)` (`AttributeError: 'int' object has no attribute
      'launch'`). Measured, ctx 1024: MiniCPM5-2B (dense kq) 135.2 tok/s write /
      520.5 tok/s read; Ternary-Bonsai-2 2B 248.1 tok/s write / 377.5 tok/s read
      (exact head), 11,238 MiB free. Correctness through the same shim:
      Ternary-Bonsai-2 2B is **token-exact** with llama.cpp (4 prompts x 40
      tokens, 160/160, 277.0 tok/s); MiniCPM5-2B is 585/589 teacher-forced with
      the 4 misses at top-2 gaps < 0.15 (llama.cpp or Kindi side). Both rows are
      in `tools/rdna2_matrix.ps1`.
- [x] Gate: `docs/RDNA2-SUPPORT.md` shows a row per family with a status and a
      command; nine family rows load and decode on this card.

---

## P2-1 - 3-agent debate per fix

- [x] Ritual exercised on the `kindi_hip` dense/ternary fix (`ffe45ce`): three
      internal adversarial reviews (performance / port-and-compiler /
      product-and-ops), and it paid for itself.
      - **performance**: `Device.attributes` rebuilds the dict on each access
        (`query_device` + `to_cupy_props`); nanbeige reads it twice per device at
        load, so it is load-time noise. `Graph` instantiates once and each step is
        one `hipGraphLaunch`. Re-ran the dense bench after the changes: 517.5
        tok/s read against 520.5 before, i.e. unchanged within run noise.
      - **port-and-compiler**: the fix is additive (both key spellings in
        `attributes`), so nothing that indexed `memoryClockRate` breaks.
        `Graph.__del__` was written wrong: it zeroed `self.exec` **before**
        passing it to `hipGraphExecDestroy`, destroying handle 0 and leaking the
        exec graph on every captured graph. Fixed to capture the handle first.
        Destructors guard `get_runtime()` for interpreter shutdown.
      - **product-and-ops**: the raw CLI said *"runs only on an NVIDIA GPU
        (KINDI_DEVICE=cpu is set or CuPy is missing)"* on an AMD host where the
        shim exists and CuPy need not be installed - a wrong diagnosis that sends
        the operator to the wrong remedy. `kindi/bench.py` now says the backend
        needs CuPy and names `python -m kindi_hip ... bench`.
- [x] Poolside agents are dead; this is an internal review, not an API call.
- [ ] Repeat per fix from now on, not only for the prefill decision.

---

## P2-2 - T6 layer-major prefill for DS4

- [x] DS4 prefill is 0.13 s/token (7.7 tok/s); the tandem.cpp reference measured
      199 → 61 s for 15.7k tokens with layer-major prompts.
- [x] The o-projection slice is measured in isolation (`tools/ds4_o_bench.py`,
      real kernels and Q8_0 layout, 43 layers, 9 launches/layer/token):

      T=1    submit 10.00 ms  wall 11.74 ms   (25.8 us/launch, 387 launches/token)
      T=160  submit 10.56 ms  wall 114.55 ms  -> 0.716 ms/token

      So the o-projection is **9.0% of the 130 ms/token prefill** (11.7 ms), and
      a perfect batch over the chunk saves ~11.0 ms/token. The cause is
      weight traffic, not FLOPs: 71 MB of o-projection weights per layer is
      3.05 GB per token at T=1, read once per 160 tokens when batched.
      Submission is 10.0 ms of the 11.7 - the launch count (387/token) dominates
      at T=1, and batching drops it to 19 launches per chunk/layer.
- [x] In-situ split, 160-token chunk, `--chunk 160` (ids 100..259, xs 4):
      baseline `attn 11.53 s [q 1.24 kv 0.51 comp 0.50 idx 0.40 core 0.33 o 2.06]`,
      i.e. **12.9 ms/token in the o-projection**, matching the isolated 11.7 ms.
      Total was I/O-bound on the cold run (`read_s 15.9`, 15,525 failed reads).
- [x] Batched implementation (`KINDI_DSV4_O_BATCH=1`): group-major repack, one
      q8 pass over T rows, 8 T-row `gemmT8B`, one `wo_b`, `hc_post` per token.
      With the CuPy repack the logits are **bit-identical to the baseline**
      (`array_equal` true, max|diff| 0.0, 160/160 positions).
- [x] Per-part breakdown at T=16 (`KINDI_DSV4_O_DEBUG=1`), per layer:
      repack 8.0 ms with the CuPy transpose, q8 0.12, gemm 0.31, q8b 0.40,
      wo_b 0.09, hc_post 0.93. The GEMMs are as cheap as predicted; the CuPy
      repack was 26x them.
- [x] A HIP repack kernel (`k160_repack_o` in `dsv4_layer.cu`) replaces the CuPy
      transpose: the `o` split falls from 2.06 s to 0.20-0.25 s per chunk
      (12.9 -> ~1.5 ms/token). Its output buffer is exact (verified against the
      transpose at T=16 and T=160).
- [x] Gate **passed with the shipped defaults** (one xstore thread, o-batch on,
      HIP repack): batched logits are `array_equal` to the baseline (max|diff| 0.0)
      over 160 positions, and the `o` split falls from **1.97 s to 0.20 s per
      chunk**. The whole chunk's attention drops 11.20 -> 7.55 s
      (~17% off the chunk: attn 7.55 + moe 6.40 + rest 3.30 + head 0.34 vs
      attn 11.20 + moe 6.50 + rest 3.28 + head 0.34), i.e. ~11 ms/token.
- [x] The earlier "HIP repack differs" result was the **xstore 8-thread race**:
      two identical baselines differed at 159/160 positions (max|diff| 4.96)
      while the engine still defaulted to 8 I/O threads, although
      `docs/DEEPSEEK4.md` said 1. `test_deepseek4_cpu.py` now defaults to 1;
      single-threaded, baseline==baseline and batched==baseline are both exact.
- [x] Decode (T=1): the 8 wo_a launches are merged into one `k_moe_gemm8o`
      (generic module; same block loop, lane order and shfl tree as
      `k_moe_gemmT8B` at T=1). Launches per layer drop 9 -> 4 (q8, merged gemm,
      q8, wo_b), i.e. 387 -> 172 per token. Bit-identical on the 16-token
      forward path (`array_equal`, max|diff| 0.0), shipped by default
      (`KINDI_DSV4_O1=0` restores the eight launches). Wall time in that run
      0.52 -> 0.46 s/token including I/O.
- [ ] The remaining decode cost is not the o-projection: 27 ms CPU experts and
      32.7 ms device time dominate. The Radiance decode arm (8 lanes walk one
      weight row, several activation rows staged in LDS) is the next kernel idea
      for the expert gate/up, not another o-projection change.

---

## House rules learned the hard way

- **Check for stray GPU processes before any measurement.** Two "6-second"
  matmul probes that had spun for 778 s and 561 s of CPU made a patched engine
  run measure 3.1 tok/s against 20.0 tok/s, and sent the investigation after
  the wrong change for one round. `Get-Process python,kraken` must be empty.
- **Use >= 8 decode steps.** Three steps gave 9.7 vs 11.9 tok/s between
  identical builds.
- Never run two GPU engines at once. Kraken (ROCm in `C:\Rocm10`) and the Python
  stack (`rocm_sdk`) each hide their VRAM from the other's `mem_get_info`; that
  combination hung the card once.
- Keep >= 2 GiB VRAM free. An allocation-to-failure test (allocating until OOM)
  hung the display driver, and VRAM at 12/12 spills to shared memory, which is
  what makes the desktop sluggish (3D shows copy/blit traffic, not our math).
- Do not pin a second copy of the experts while the CPU pool holds its own; the
  two together exceed the RAM that Windows needs to stay responsive.
- `torch.profiler` with CUDA activity corrupts the router output on this port
  (garbage expert ids). Profile CPU only, or use controlled A/B runs.
- In `site-packages/rocm_sdk/_dist_info.py`, `__version__` may be aligned to the
  installed payload (it only builds a pip requirement string), but the **nonce**
  and the package names must not change - those select the modules. Torch 2.17
  + the 10.4 payload now report 10.4 and the warning is gone (`56e0d8e`).

---

## Done (for audit)

| item | commit | evidence |
|---|---|---|
| Card engine ran at all (graph capture, mixer alloc, `void**` ctypes) | `b353103` | 45.5 → 56.6 tok/s prefill; 205 → 77 ms decode; reference token chain |
| fp16 prompt GEMM had no BLAS on ROCm | `e61e253` | `cuBLAS not found` gone |
| Expert pinning refused on the GGUF mapping | `ed03503` | pinned copy works, 19.7 GB |
| Staging path through the resident kernels | `6ae5590` | code; measurement open (P0-3) |
| Inkling placement + dtype guard | `333283a` | 123-126 tok/s prefill, 27.7-28.6 decode, reference match |
| Support matrix | `05b4679` | 7 of 8 families run |
| Kraken loader gaps (DS4 names, K2 gate, `--prompt-file`) | `ea6b320` | files load |
| Kraken release-path device syncs | `f2a6e29` | 42,280 → 0 |
| ROCm 10.4 + torch 2.17 | install | HIP 7.18; same speed as 10.1 at 1024 tokens |
| rocBLAS gfx1031 verified | `9ce41ec` | native fp16/int8 kernels, 21.28 TFLOP/s |
| Calculus of Association distilled | `c93548c` | `docs/CALCULUS-OF-ASSOCIATION.md` |
