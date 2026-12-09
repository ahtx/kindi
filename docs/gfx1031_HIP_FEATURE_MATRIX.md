# gfx1031 (RX 6700 XT, RDNA2) HIP feature matrix — measured, not assumed

Compiler/runtime used: `C:\Rocm10` (hipRTC 7.16, clang 23), `--offload-arch=gfx1031`,
`-Ic:\Rocm10\include`, disassembled with `C:\Rocm10\lib\llvm\bin\llvm-objdump.exe -d`.
Probe source and raw results: `docs/gfx1031_probe_results.txt` (regenerate with `_probe.py`).

## What the compiler actually emits here

| Builtin | Probe result | ISA seen | Where it matters in this engine |
|---|---|---|---|
| `__builtin_amdgcn_sdot4(a,b,c,false)` | **OK** | `v_dot4` | already the prefill path (`k_mm_g5q`, `k_attn_sq8d`) |
| `__builtin_amdgcn_sdot8(a,b,c,false)` | **OK** | **`v_dot8`** | **INT4 prompt GEMM: up to 2× the dp4a ceiling** |
| `__builtin_amdgcn_fdot2(h2,h2,f,false)` | **OK** | `v_dot2` | attention / fp16 rows |
| `__builtin_amdgcn_ds_swizzle(v,m)` | **OK** | `ds_swizzle` | attention tile exchange without LDS round trip |
| `__builtin_amdgcn_ds_bpermute(a,v)` | **OK** | `ds_bpermute` | same |
| `__builtin_amdgcn_permlane16(...)` | **OK** | `v_permlane16` | 16-lane row permutes (Wave32 halves) |
| `__builtin_amdgcn_wave_reduce_add_u32(v,0)` | **OK** | `wave_reduce` | row sums in RMSNorm / routing |
| `__builtin_amdgcn_ballot_w32(p)` | **OK** | compare + scalar | MoE routing masks, compaction |
| `__builtin_amdgcn_mbcnt_lo(a,b)` | **OK** | `v_mbcnt` | lane compaction for expert dispatch |
| `__builtin_amdgcn_readfirstlane(v)` | **OK** (optimised to copy) | — | uniform-address hoisting |
| `sudot4` / `udot4` / `udot8` / `fdot2_f32` | FAIL in this probe | — | signature mismatch in the probe, not proven unsupported; retest with the exact LLVM signatures |
| `*_buffer_load_lds`, `make_buffer_rsrc` | not yet probed | — | needs a buffer resource descriptor; next probe |

Notes:
- `sdot8` producing `v_dot8` on gfx1031 is the important result: the RDNA2 guide lists it as architecture-dependent, but this clang/hipRTC emits it.
- Ordinary C++ does not reliably select these instructions. The engine must use the builtins (or inline asm) explicitly.

## What this buys, against the measured bottlenecks

Measured on the 27B Bonsai (PQ2_0, 5.6 GB weights), RX 6700 XT, ctx 4096, lane layout:

| Phase | Measured | Dominant kernel | Headroom | Lever |
|---|---|---|---|---|
| Prefill 256 tok | 593 ms device (≈432 tok/s) | `k_mm_g5q` 74.8 % | dp4a at ~51 % of 49.6 TOPS; INT4 ceiling ≈ 917–1830 tok/s | `v_dot8` weight layout (8 trits/uint32, 4-bit each) |
| Decode | ~31 ms/token (32 tok/s) | `k_g5n4` 401 calls × 110 µs | floor 14.6 ms/token (5.6 GB @ 384 GB/s) → 68 tok/s | GEMV shape/cache policy; `ds_*`/`permlane` for the reductions; fuse the 5 elementwise kernels |

Hard ceilings for this card and a dense 27B (arithmetic, not opinion):
- prefill: 27e9 × 2 FLOP / 49.6 TOPS(dp4a) = **1.09 s / 1000 tok → 917 tok/s**; INT4 (`v_dot8`, 99 TOPS) ≈ **1,830 tok/s**. 4,000 tok/s would need 216 TFLOPS — above the card's INT4 peak.
- decode: 5.6 GB of weights per token / 384 GB/s = **14.6 ms → 68 tok/s** maximum, before any overhead.
- The 2B (0.41 GB) has no such limit: measured **5,170 tok/s prefill / 271 tok/s decode** with the dual layout.

## Layout/feature settings that are now automatic

- `KINDI_G5_DUAL=auto` (default): row layout for decode + lane copy for the chunked prompt GEMM when both fit in free VRAM. 2B → dual (5,170 prefill, 271 decode). 27B → single layout (does not fit twice).
- `KINDI_G5L=1` — lane-only layout: fast prompt GEMM, ~20 % slower decode. `KINDI_G5L=0` + `KINDI_G5_DUAL=1` — both, needs 2× weights.
- The 5-trit cache is built once (parallel host repack, then uploaded); later starts load it in ~2 s. `KINDI_G5_CACHE=0` builds in RAM and uploads without touching the SSD.

## Next probes (in order)

1. `raw_ptr_buffer_load_lds` + `make_buffer_rsrc` (1/2/4-byte lanes) — stage weight tiles directly into LDS, cut VGPR pressure in `k_mm_g5q`.
2. `sudot4`/`udot4`/`udot8` with the exact LLVM signatures — the signedness-selectable variants may map the ±1 trits without a bias trick.
3. `v_dot8` weight layout for the 5-trit chunk GEMM — the only path past the dp4a prefill ceiling.
4. Cache-policy loads (SLC/DLC) for the decode GEMV — stream weights past L0/L1 into L2.


## 5-trit layout operating points on gfx1031 (27B, measured, same token hash)

| layout | setting | prefill | decode | notes |
|---|---|---:|---:|---|
| row | `KINDI_G5L=0` | 54 tok/s | **41.1 tok/s** | fastest decode; the chunked prompt GEMM is off, so prompts run token by token |
| lane | `KINDI_G5L=1` | **474 tok/s** | 32.7 tok/s | chunked prompt GEMM on; decode uses the lane tables (untuned shape) |
| dual | `KINDI_G5_DUAL=1` | 474 tok/s | ~41 tok/s | needs 2x the weights in VRAM (11.2 GB) -> does not fit a 12 GB card |

The decode gap between row and lane (41.1 vs 32.7) is the measured value of the on-demand lane repack:
keep the row layout on the card, and repack one tensor at a time into a ~66 MB scratch when a prompt
chunk runs, so the chunk GEMM gets lane tiles without the second permanent copy. `k_g5_pack`
(verified bit-exact against the CPU packer) is the kernel for it; the remaining work is inserting a
`Plan.call(repack)` before each chunk GEMM and pointing that GEMM at the scratch descriptor.

Graph replay (explicit HIP graphs, `KINDI_HIP_GRAPH=1`) is correct (hashes identical) and at compute
parity: 1044 nodes, 97 with per-token params (0.169 ms of SetParams), replay+sync 30.255 ms against a
~30.7 ms eager token. Launch submission is 2.21 ms and overlaps the GPU, so graphs optimize a
non-critical path here; they are opt-in.

## 6. dp4a plans and MTP on this card (measured)

`kindi/tc_hip.cu` is the tc plan interface on `__builtin_amdgcn_sdot4` (dp4a); RDNA2 has no
`mma.sync`. With `KINDI_TC=1` the plan engine builds it, repacks the 5-trit weights in place
(`KINDI_TC_DUAL=0`: the second copy does not fit 12 GB) and decodes with it:

```
27B: prefill 104 tok/s, decode 31.0 tok/s, greedy tokens identical to the lane layout
     (hash 24c0642d... on the 8-token sweep)
2B:  prefill 1168 tok/s, decode 261.6 tok/s
```

The T = 1 .. 8 plans are bit-identical row by row (T=2/3/4 rows equal the sequential tokens on
fresh state), and `verify + commit(n)` leaves the GDN state, the convolution state and the
K/V cache bit-identical to n plain steps, so speculative output is exactly the plain output
(with `KINDI_FD=1`, the kernel split that `KINDI_SPEC` selects).

The 27B MTP head (NextN block `blk.64`, converted with `kindi.bonsai25_mtp`) drafts at 47%
(chat) / 36% (prose) acceptance and gives 33.9 tok/s at k=1 (31.0 without it); k=2 and k=3
lose because every draft costs one full-vocabulary projection. The 2B head (55% acceptance)
does not pay on this card: 221 tok/s against 261.6. The dp4a head GEMV `k_h8` is integrated
(`KINDI_MTP_DP4A=1`, int8 activations via `k_q8row`) and numerically exact (3.3e-07 vs numpy),
but the head's cost is the output projection, not the 8 small matrices.

Row vs lane vs tc decode (27B): 41.1 / 35.6 / 31.0 tok/s; prefill 54 / 474 / 104 tok/s. The
lane GEMV's RDNA2 variants (`k_g5n2`, 2 tiles per warp, 512 threads) took the lane decode from
32.7 to 35.6 tok/s; `k_g5n4` at 512 threads (1024 rows per block) measured 33.3 and was not
kept. The remaining row-vs-lane gap is the lane kernel's per-group shared-table rebuild, not a
layout requirement: `KINDI_G5L=0` remains the best decode and `KINDI_G5L=1` the best prefill.
