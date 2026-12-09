# MoE on the RX 6700 XT — findings and plan

Model family: `qwen35moe` (Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B, Tiel-Coder-35B-A3B, Qwen4-35B-A3B).
Engine: `kindi/qwen35moe_gpu.py` + `kindi/qwen4exp_gpu.py` + `kindi/qwen4exp_cache.py`, expert policy
`kindi/moe.py`. Reference docs: `docs/A3B.md`, `docs/FLASHNEXT.md`, `docs/BENCHMARKS.md`.

Machine: Ryzen 5 5600X (6 cores / 12 threads, Zen3, AVX2, no AVX-512), RX 6700 XT (gfx1031, RDNA2,
12.87 GB, 20 WGPs), 47.9 GB RAM, Windows 11, ROCm 10.1 (`amdhip64_7`), PyTorch 2.15.0a0+rocm, hip 7.16.

## How Kindi does it on CUDA (the design we are matching)

- **Three tiers, decided by *measured use*** (`kindi/moe.py`): `card` / `host` / `disk`.
  `Usage` counts how often each expert of each layer is chosen on text; `plan()` spends the card's byte
  budget on the experts with the largest share of picks **per byte, over all layers** — not the same count
  per layer. `min_card = n_used` keeps one token's picks always on the card.
- **Card slots** (`kindi/qwen4exp_cache.py: CardCache`): experts are copied into slots by size; the slot
  tables are on the card, so a step never re-uploads an expert that is already in a slot. An *elastic tail*
  (`KINDI_QXG_EXT_*`) uses the prompt buffers' memory for more slots while decoding.
- **The CPU runs the experts that are not on the card**, from host RAM; **disk is the fallback when RAM is
  short** (`docs/FLASHNEXT.md`, Requirements). The card and CPU kernels produce the same bits, so placement
  changes speed, not output.
- **Measured use matters more than expert count**: on 8–12 GB cards Kindi keeps *74–122 of 128 experts per
  layer* "by measured use" with 10 decode slots/layer (`docs/BENCHMARKS.md`, RTX 2070 SUPER), and warns that
  a random prompt overstates the decode slots' hit rate.
- Reference speeds for this exact family (`docs/A3B.md`):
  - RTX 3060 12 GB + 40 physical CPU cores, Ornith Q4_K_M: **61.2 tok/s plain, 74.4 with MTP k=2**
    (read 4K: 1,548 tok/s).
  - CPU only, i5-8400 (6 cores), 6 threads, plain: **8.92 tok/s; 12.64 with MTP k=2**.

## What we measured on this machine

### Data present (E:)

| file | GB |
|---|---:|
| `Ornith-1.5-122B-Q4_K_M-UNCENSORED.gguf` | 73.9 |
| `Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf` | 20.8 |
| `Tiel-Coder-35B-A3B-MTP-APEX.gguf` / `...-UD-Q5_K_XL.gguf` | 24.8 |
| `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf` | 35.9 |
| `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` / `-UD-Q2_K_XL.gguf` | 10.6 / 8.5 |
| `qwen35moe-mtp.gguf` (Ornith's MTP block is in-file, `blk.40`) | 0.5 |

Ornith config: 40 layers (`full_attention_interval` 4 → 30 GDN + 10 attention), 256 experts, 8 per token,
`ssm` state 128, H=2048, nextn block `blk.40`.

### CPU engine (`kindi/a3b_cpu.py`) — correct, and the current best

| mode | load | tok/s |
|---|---:|---:|
| `file` (mmap, cold, first 3 tokens) | 20.8 s | 1.07 |
| `ram` (repacked, 27.5 GB, cold, first 3 tokens) | 22.7 s | 3.17 |
| `file`, **real prompt, 16 tokens, median** | — | **7.76** |

The first two rows included warm-up and are not comparable. The honest number is 7.76 tok/s median on
"The capital of France is" → ` Paris.\nThe capital of France is Paris.` (argmax 11751).

The PyTorch CPU reference (`kindi/qwen35moe_ref.py`) gives the same argmax 11751
(top-5: 11751 15.63, 264 15.63, 279 14.20, 271 14.19, 198 13.96; 102.5 s for the 5-token prompt).

### Card engine (`qwen35moe_gpu.open_gpu`) — loads, but wrong output and slower than the CPU

- Loads in 3–17 s; dense set **1.60 GB** on the card (not 13.9 GB — that figure was the CPU repack).
- Static cache: 4800–5280 experts, 9.22–10.14 GB, i.e. experts **0..131 of every layer** (index order).
- Decode, 5-token real prompt:

| cache | tok/s | output |
|---|---:|---|
| 5280 experts, 10.14 GB | 4.26–4.87 | **wrong**: ` a 100% of the 100%…` |
| 0 experts (all on CPU) | 5.33 | **wrong**, same tokens |
| 4800 experts, 9.22 GB | 3.43 | wrong |

- **Correctness**: reference/CPU argmax 11751 (` Paris`); the card returns 264, which is the reference's
  rank-2 token — a numerical fault, not a load error. With `KINDI_FAST=0` the tokens are identical to the
  fast path, so the lossy fast mode is not the cause.
- **Layer bisect** (`tap` in both engines, same 5 ids): layer 0's embedding is bit-identical; layer 0's
  **Gated DeltaNet output is exactly zero** on the card, so everything after diverges.
- **Cause**: `Model.mv()` returns zeros for every **Q8_0** matrix (`attn_qkv`, `ssm_out`, …), at T=1 and
  T=5, while F32 matrices (`ssm_beta`, `ssm_alpha`) are correct. `deq`/`deq16` also return zeros for Q8_0.
  Q8_0 and every K-quant store their block scale as **fp16**; `h2f()` is the only fp16 path.
- The fp16 helper is the fault: `compat.h`'s `__kindi_h2f_u16` used a `union { unsigned short; __fp16 }`
  pun, and the ROCm header's own `__half2float` is the same union of `_Float16`
  (`C:\Rocm10\include\hip\amd_detail\amd_hip_fp16.h:37-44,485`). hipRTC on gfx1031 compiles that pun to
  **0.0**. (Same class of bug as the 27B fixes: CUDA-era constructs that need a HIP rewrite in
  `compat.h`/`transpiler.py`.)
- `compat.h` now uses `__builtin_memcpy` bitcasts on `_Float16` in both branches (`v_cvt_f32_f16` /
  `v_cvt_f16_f32`). **Status: not yet verified end to end** — a direct `Kernels.deq` harness wrote nothing
  even for F32 (an output pre-filled with 7.0 stayed 7.0), so that harness is invalid; verification must go
  through `mv` on a real matrix.
- The PyTorch CUDA-graph decoder (`KINDI_QXG_GRAPH=1`) **crashes the HIP context** on Windows
  ("driver-graph capture is unreliable", as the code comment warns). The non-graph path is the one to tune.

### Measurements that came from the wrong configuration (do not reuse)

- "file 1.07 / ram 3.17 tok/s" — first 3 tokens after load, includes warm-up.
- "GPU 3.43 vs CPU 3.17" — both cold; and the card output was numerically wrong.
- "5280 hot beats 0 hot" or the reverse — both were runs of the broken dense path; placement cannot be
  judged until the Q8_0 fix lands.
- "The CPU is the ~8 tok/s ceiling on this machine" — wrong: the card cache had no usage trace, so it
  served ~half the picks at best. A usage-placed cache can serve the large majority of picks from the card.

## Corrections to earlier notes in this repo

1. `docs/AMD_HIP_PORTING_MAP.md` said the MoE models were missing. They are on `E:` (table above).
2. The Q8_0 zeros are **not** an expert-placement problem and **not** the lossy fast mode.
3. Tiel is a 35B-A3B coder of the same `qwen35moe` family (no separate engine needed).

## Substrate decision for RDNA2 (the correction this record needs)

The zeros above are a property of the **CUDA-transpiled `qx_gpu.cu` path** (`kindi_hip` shim: hipRTC +
`compat.h` + PTX rewrites), not of the card. On this machine the proven HIP path is the one the ternary
engines use: **native HIP source through CuPy `RawModule`** (`kindi/spec.py:195-203`), with `sdot4` from
`kindi.cu`'s `kdp4a`, which runs the 27B at 43.1 tok/s. Applying CUDA-shaped kernels and their warp/arch
assumptions to gfx1031 is what fails; the card decodes Q8_0/Q4_K/Q6_K correctly when the kernel is
written for it (the CPU reference and the dequantized comparisons above prove the weights are intact).

Therefore: **no ternary conversion**. Ornith keeps its original Q4_K/Q6_K/Q8_0 weights. The MoE path is
implemented as HIP-native kernels in the `spec.py`/`tc_hip.cu` style and placed with `kindi/moe.py`.

## Native kernels measured (hip_moe/, all exact)

| kernel | work | result |
|---|---|---|
| `k_moe_mv8` | Q8_0 dense/head GEMV | exact; 229 GB/s (8192×2048), 278–292 GB/s (head 248320×2048, 1.85–1.94 ms) |
| `k_moe_q8` + `k_moe_mv4k` | Q4_K/Q5_K expert GEMV, integer dot | rel(quant-x) 0.000000; 0.035/0.038 ms per 0.59 MB matrix |
| `k_moe_gate_up` | 8 experts × (gate+up) + silu·up, one launch | **rel 0.000000, max abs 0** |
| `k_moe_down` | 8 experts × down + top-weight combine, one launch | **rel 0.000000, max abs 0** |
| one expert layer | 4 launches, 15.20 MB | 0.196 ms (77.8 GB/s); 7.82 ms over 40 layers |

**Launch floor on this card: 28–31 µs per kernel launch, independent of payload** (measured with
`k_moe_q8` on 8 KB and 1 KB: 28.0 / 30.9 µs). This is the same wall the ternary engine hit; there a
HIP graph (one per MTP head layer) removed it. The A3B decode must do the same: capture the per-token
sequence (q8, gate_up, q8(h), down, dense mvs, GDN, attention, head) into hipGraphs and replay.

Budget check for 55–60 tok/s (16.7–18.2 ms/token): dense ~10 ms + experts (7.8 ms at the measured
launch floor, ~2 ms of pure bandwidth) + head 1.9 ms. With graph replay the expert work should fall to
its bandwidth time, putting the target in reach; without it, ~160 launches/token alone cost 4.5–5 ms.

## Plan for RDNA2

Targets: **55–60 tok/s decode, 900+ tok/s prefill** on Ornith-1.5-35B-A3B (Q4_K_XL, 20.8 GB), with the
exact model file and exact output.

1. **Native decode kernels** (write, then test against the PyTorch reference argmax 11751):
   - Q8_0 dense GEMV/GEMM (`attn_qkv`, `ssm_out`, `output`, embeddings) — fp16 block scale decoded by
     integer arithmetic, `sdot4` on 32-value blocks with the `+128` bias identity, one warp per row.
   - Q4_K/Q6_K expert GEMV for the 8 routed experts/layer — same decode + `sdot4`, grouped slots.
   - Gated DeltaNet recurrence (30 layers) — one block per V head, state columns in registers, as
     `qx_gpu.cu`'s `k_gdn` but compiled natively.
   - Attention for the 10 full-attention layers, reusing the ternary engine's `k_att_p8`/`k_att_pro`.
2. **Placement with measured use** (`kindi/moe.py`): record `qwen35moe-experts.json` from the correct CPU
   router, then `plan()` spends the card budget on picks-per-byte. `min_card = 8`/layer stays resident;
   the rest is fetched per layer into `CardCache`-style slots from the mmap (host page cache), and only
   models that do not fit RAM (Ornith-122B) fall through to `disk`. Nothing is preloaded wholesale.
3. **Flow-trace validation** before each optimisation (`tools/flow_trace.py`): per-kernel device time,
   idle gaps, host time, launch count, bytes moved — the same instrument used for the 27B. The 40-layer
   host round trips measured on the shim path (idx copy 28 ms, scatter 13 ms, mask 8 ms per token) are the
   first target: they must not exist in the native plan.
4. **MTP k=2** from the in-file `blk.40`; reference gains +20 % (3060) and +42 % (i5-8400).
5. **CPU tier**: 6 threads, `ram` vs `file` after warm-up, Q6_K down matrices. This is a tuned tier, not a
   ceiling to design around.

## Open items

- The CUDA-shim record above is kept only as evidence of why the substrate was changed; do not re-debug
  `k_dense8`/`k_qx8`/`deq` on gfx1031.
- Ornith-122B (73.9 GB): needs the `disk` tier; it cannot be RAM-resident on 47.9 GB.
- Inkling-2-Mini: `inkling2_cpu.c` still includes `sys/mman.h`; needs the Win32 port.

## Per-token HIP-graph replay (measured)

`hip_moe/test_graph.py`: the 4-kernel expert layer captured with `hipStreamBeginCapture`, instantiated
with `hipGraphInstantiate`, replayed with `hipGraphLaunch` (fixed buffers; allocations are illegal
inside a capture).

```
eager layer : 0.126 ms
graph layer : 0.091 ms   (1.4x faster; 167.2 GB/s over 15.20 MB)
graph output vs eager: rel = 0.000000000
40 layers   : eager 5.05 ms/token, graph 3.64 ms/token
```

Expert work is 3.64 ms/token under graph replay; the dense+GDN+attention+head budget at 55-60 tok/s
is then ~13-14 ms. The graph also removes the eager path's run-to-run variance.
## Gated DeltaNet kernel (30 of 40 layers) - exact

`k_moe_gdn` (`hip_moe/moe_mv.cu`): one block of 128 threads per V head; conv + SiLU, q/k norms by
block reduction (the first version used warp-only shuffles and was wrong over 128 threads - fixed),
beta/g, the recurrence `S = S*exp(g) + k*((v - S*exp(g).k)*beta)`, the gated output norm, and the
conv history shift (q/k channels shifted by one V head only, to avoid a double update).

Validated against the reference recurrence over **two stateful steps**, so both the conv history and
the recurrent state are exercised:

```
step 0: rel = 0.0000002  max |d| 0
step 1: rel = 0.0000002  max |d| 0
```

Timing: 41.1 us per eager launch (about 13 us of work plus the 28 us launch floor). 30 layers eager
= 1.23 ms/token; under graph replay that is roughly 0.4 ms.
## Attention kernel (10 of 40 layers) - exact

`k_moe_attn`: one 256-thread block per q head (16 heads, 2 KV heads, hd 256, RoPE 64 dims at base
1e7, q layout "head" with the gate in the second half of each head). Block reductions for the q/k
norms over all 256 threads, NeoX RoPE, KV cache writes once per KV group, per-position score by a
block reduction, softmax, the weighted V sum and the sigmoid output gate.

Validated against the reference over 5 positions (cache grows): `rel = 0.0000002`, max abs 0 on the
gated output, `rel = 0.0000005` after `attn_output`.

Timing (warm loop, fixed buffers): 23.4 us/launch at pos 4, 72.3 us at pos 128. The score loop is
per-position, so long contexts need the batched prefill path, not this one-token kernel.
## The whole 40-layer token runs on the card - first token matches the reference

`hip_moe/test_token.py`: all 40 layers (30 GDN + 10 attention), dense Q8_0 GEMVs, F32 router,
softmax+top-8, the 8 routed experts (uploaded per layer - only the active ones), the shared expert,
residuals and RMS norms, the head, greedy argmax. Weights keep the GGUF formats; Q4_K, Q5_K and Q6_K
are all handled by integer dot (Q6_K: q-32 is signed int8, so sdot4 needs no correction term).

```
pos 0 tok 760  -> argmax 328
pos 1 tok 6511 -> argmax 314     (the next prompt id)
pos 2 tok 314  -> argmax 279
pos 3 tok 9338 -> argmax 369     (the next prompt id)
pos 4 tok 369  -> argmax 11751   (reference 11751)
top5 [11751, 264, 271, 279, 198] vs reference [11751, 264, 279, 271, 198]
```

Two bugs found by the token test and fixed:
- the Q6_K branch was decoding through the Q5_K row stride (176 instead of 210 bytes) -> NaNs;
- Ornith mixes expert types by layer (layer 1: gate/up Q5_K, down Q6_K), so all three K-quants
  must be handled, not just the model's most common one.

Eager timing: 375.7 ms/token. That is dominated by the per-layer 15 MB expert upload (600 MB/token
over PCIe) and ~300 launches at the 28 us floor, not by the arithmetic. Graph replay with a resident
expert set is the next step.
## End-to-end card decode: 18.7 ms/token = 53.5 tok/s, output correct

`hip_moe/test_token.py` now captures the whole 40-layer token into one hipGraph (static per-layer
expert sets from a calibration pass; the position and KV/GDN state advance per replay through a
device int32):

```
5-token prompt eager: 371.5 ms/token
first generated token: 11751 (reference 11751)
graph first token after 11751: argmax 13 (reference 13)
graph replay: 18.7 ms/token -> 53.53 tok/s
```

The second token being 13 (the reference's second token) shows the graphed token is numerically the
same model, not just fast. The 371.5 ms eager number is not decode: it pays 600 MB/token of per-layer
expert uploads and ~300 launches, which the graph removes.

Gap to the 55-60 target: 18.7 ms vs 16.7-18.2 ms, i.e. 0.5-2 ms of attention (10 layers) and the
remaining dense work. The next wins are the long-context attention kernel (its score loop is
per-position) and a batched prefill path for 900+ tok/s.
## Usage trace recorded; moe.plan puts 97.3% of the measured picks on the card

`kindi/qwen35moe-experts.json` (57.4 KB) holds the router counts of 120 tokens of `docs/A3B.md`,
recorded by the card engine's own exact routing (`hip_moe/test_token.py` with `KINDI_MOE_TRACE`).
`kindi.moe.plan` with 9 GB for experts and `min_card=8`:

```
79 to 222 of 256 experts per layer on the card (97.3% of the measured picks)
```

Per-layer usage measured:

| layer | top-8 share | distinct experts chosen | max count |
|---|---:|---:|---:|
| 0 | 0.124 | 222/256 | 19 |
| 1 | 0.181 | 203/256 | 38 |
| 2 | 0.142 | 216/256 | 23 |
| 20 | 0.495 | 125/256 | 112 |
| 39 | 0.265 | 144/256 | 65 |

This is the quantity the earlier static 8-expert calibration could not see: 8 experts per layer served
only 12-50% of the picks, while the usage-placed set serves 97.3% and leaves 2.7% for the CPU/stream
tier. The engine must therefore use the plan's per-layer set (79-222 experts) with a CPU/stream
fallback for the rest, not 8 static slots.
## Usage-placed resident experts wired in: per-token routing, 95.5% served, 54.17 tok/s

The engine now loads `kindi/qwen35moe-experts.json`, calls `kindi.moe.plan` for the card budget, and
uploads each layer's measured set (slot = position in the usage order). Per token the router's picks
are resolved on the device (`k_moe_lookup`: id -> slot, a miss gets slot 0 and weight 0, so its
contribution vanishes without a branch in the hot kernels). Nothing is uploaded per token.

With `KINDI_MOE_CARD_GB=8.0`:

```
plan: 79 to 183 of 256 experts per layer on the card (95.5% of the measured picks)
resident: 4160 experts, 8.00 GB, uploaded in 4.6 s
pos 4 tok 369 -> argmax 11751 (reference 11751)
graph first token after 11751: argmax 13 (reference 13)
graph replay: 18.5 ms/token -> 54.17 tok/s
```

So the routing is dynamic and the resident set is usage-placed; the 4.5% of picks not resident are
dropped (Kindi fast-mode semantics) and the two reference tokens still match. The exact path needs the
CPU/stream fallback for those picks, which is the next step. 54.17 vs the 55-60 target: ~0.8-1.5 ms.
## Exact path: every pick computed (CPU fallback), 9.14 tok/s; fast path 54.17

`KINDI_MOE_EXACT=1` in `hip_moe/test_token.py` computes the routed experts outside the 8 GB resident set
on the CPU with `kindi.qx_cpu.Experts.forward` (the same integer arithmetic), adding their contribution
to the layer output. Verified: first generated token 11751 (reference), prompt 5 tokens.

| mode | ms/token | tok/s | every pick computed |
|---|---:|---:|---|
| fast (hipGraph, 95.5% resident) | 18.5 | 54.17 | no - 4.5% dropped |
| exact (CPU fallback) | 109.4 | 9.14 | yes |

The exact path costs 91 ms/token over the fast one: 40 per-layer device-to-host round trips of the
router ids (about 0.7 ms each, the same `tm_idx_cpu` cost measured on the CUDA engine) plus the CPU
expert compute on 6 cores. It is the correctness reference; the fast path is the default.

The graph cannot contain the fallback: a host copy inside a capture is illegal (hipMemcpy D2H error 906),
so the exact path is eager per layer by construction.

Next for the exact path's speed: batch the router read (one D2H per token is impossible because the
router depends on each layer's output), or keep the CPU part off the critical path as Kindi does with
more CPU cores. On this 6-core box the fast path is the one to optimise toward 55-60.
## Decode target hit: 58.23 tok/s, tokens 11751 then 13

The dense side moved to the integer Q8_0 GEMV (`k_moe_mv8i`: the activation quantized per 32 values,
`sdot4` on the weights, one fp32 scale per block), the same arithmetic the expert kernels use. Measured
per matrix on the card:

| matrix | fp32 GEMV | integer GEMV |
|---|---:|---:|
| attn_qkv 8192x2048 | 271 GB/s | **658 GB/s** (cache-warm) |
| ssm_out 2048x4096 | 225 GB/s | **410 GB/s** |
| output head 248320x2048 | 304 GB/s | **372 GB/s** (1.78 -> 1.45 ms) |

Wired in (quantize each layer's input once, reuse it for every matrix that reads it):

```
pos 4 tok 369 -> argmax 11751 (reference 11751)
graph first token after 11751: argmax 13 (reference 13)
graph replay: 17.2 ms/token -> 58.23 tok/s
```

That is inside the 55-60 tok/s decode target, with the reference sequence.

A bug found on the way: the activation quantizer's per-block sum buffer was aliased onto the scale
buffer for the 4096-wide GDN/attention outputs, so each scale was overwritten by the integer sum; the
first run showed 61.80 tok/s with flat logits. With separate buffers the output is correct and the rate
is 58.23.

Remaining: prefill (token-by-token; no 4K measurement, 900+ unverified), flow_trace of the 17.2 ms
token, the other models, and the older 2B MTP/idle/int4 items.
## Batched prefill GEMM: exact, and the head is the bottleneck

`k_moe_gemm8i` (T <= 32 tokens per weight read, sdot4). Validated: rel 2e-7 against the dequantized
reference with the same quantized activations. T=32 on the card:

| matrix | time | GB/s | tok/s for that matrix | achieved MAC rate |
|---|---:|---:|---:|---:|
| attn_qkv 8192x2048 | 1.181 ms | 15.1 | 27,092 | 928 GMAC/s |
| ssm_out 2048x4096 | 0.682 ms | 13.1 | 46,919 | 1,604 GMAC/s |
| output head 248320x2048 | 25.309 ms | 21.3 | 1,264 | 644 GMAC/s |

The head dominates and runs at only 8% of the 7.8 TMAC/s sdot4 peak: the one-row-per-warp form is
latency-bound at T=32 (32 accumulators, a serial 8-deep sdot4 chain per block). The arithmetic ceilings:
sdot4 7.8 TMAC/s and udot4 11.9 TMAC/s give ~2,600 and ~3,970 tok/s if the kernels reach 25-40% of
peak, so 900+ prefill is reachable but needs a tiled GEMM (weight reuse across tokens, more ILP,
udot4), not this form. The per-token work is constant, so a larger chunk only amortises weight
traffic, not the MACs.
## Decode cost decomposition: the token is DRAM-bound, not launch-bound

Measured HIP graph node dispatch (N trivial addscale nodes, same buffers):

```
nodes    1: 0.008 ms  (8.13 us/node)
nodes   10: 0.021 ms  (2.08 us/node)
nodes  100: 0.158 ms  (1.58 us/node)
nodes  400: 0.649 ms  (1.62 us/node)
nodes  800: 1.353 ms  (1.69 us/node)
slope: 1.68 us per node
```

So the ~400-node token graph spends ~0.67 ms in node dispatch, not the ~7 ms that the cache-warm per-kernel
sums did not explain. The remainder is DRAM traffic: the per-matrix rates measured cache-warm (658 GB/s on
a 17.8 MB matrix held in the 96 MB Infinity Cache) do not apply when each token streams ~3 GB of weights:

| traffic per token | bytes |
|---|---:|
| dense projections (qkv/agate/ssm_out, 30 layers) | 1.04 GB |
| attention q/k/v/o (10 layers) | 0.28 GB |
| shared expert gate/up/down (40 layers) | 0.50 GB |
| output head | 0.54 GB |
| routed experts (8/layer, 95.5% resident) | 0.61 GB |
| **total** | **~2.97 GB** |

At an effective ~175 GB/s that is ~17 ms, which is the measured 17.2 ms/token. The decode is therefore
bandwidth-bound; the levers left are fewer bytes (fusing the q/k/v read, a smaller head representation) or
a higher effective rate, not launch reduction. 58.23 tok/s already meets the 55-60 target, so decode work
stops here; prefill (where each weight read serves T tokens) is where the remaining target is.
## Correction: the prefill GEMM is L2-bound on the activation reads, not sdot4-bound

The earlier note ("latency-bound at 8% of the sdot4 peak") was wrong. The arithmetic that matches the
measurement: every row's warp re-reads the whole quantized activation matrix, so the L2 traffic is

```
rows * T * cols = 248320 * 32 * 2048 bytes = 16.3 GB
16.3 GB / 625 GB/s (measured L2) = 26 ms   ~=  the measured 25.3 ms
```

So the head GEMM is **L2-bandwidth-bound on XQ**, not on sdot4 (the same work would be 4.1e9 sdot4 =
2.1 ms at the measured 1.95e12 sdot4/s). The fix is the tiled form: one staged copy of XQ shared by the
block's warps (8 warps = 8 rows), which divides the activation traffic by 8 -> ~2 GB -> ~3.3 ms for the
head, or ~8,000 tok/s for that matrix at T=32.

Implementation options, in order of expected gain:
1. 8 rows per block with XQ in LDS (32 tokens x 2,048 int8 = 64 KB = the block limit; one block per WGP).
2. 8 rows x 4 tokens per warp in registers (32 accumulators), XQ read once per 4 tokens: same 8x cut
   with no LDS pressure and normal occupancy - the safer first form.
3. Column tiling (128-column tiles staged in 4 KB) if the 64 KB LDS variant hurts occupancy.

Until this is in, the prefill GEMM numbers stand as measured (attn_qkv 26,747 tok/s, ssm_out 46,927,
head 1,280 tok/s at T=32) and the 900+ end-to-end read target is unverified.
## Prefill GEMM tiled: 8 rows x 32 tokens per warp (weights read once per row)

`k_moe_gemm8c`: lane = (row, token mod 4), the eight 4-token groups looped inside, so a row's weights
are read once for all 32 tokens and a token's activations once for all 8 rows. Exact (rel 3e-7) against
the dequantized reference. T=32:

| matrix | one row/warp | 8x4 tile | **8x32 tile** |
|---|---:|---:|---:|
| attn_qkv 8192x2048 | 1.211 ms (26,422 tok/s) | 0.408 ms | **0.406 ms (78,763 tok/s)** |
| ssm_out 2048x4096 | 0.550 ms (58,169) | 0.234 ms | **0.253 ms (126,258 tok/s)** |
| output head 248320x2048 | 25.5 ms (1,254) | 16.1 ms | **12.799 ms (2,500 tok/s)** |

The head is now weight-once and activation-shared, yet still 16% of the sdot4 peak (2.1 ms of pure dot
work). The remaining cost is the per-lane activation load pattern (512 32-byte reads per lane per tile,
unvectorised) and the 8-deep sdot4 chain per group. The next levers, in order: vectorise the xq loads
(one 32-byte uint4 per lane per group instead of eight 4-byte reads), then two independent accumulator
chains per group. Neither changes the arithmetic, so correctness stays bit-exact.

End-to-end 900+ remains unverified: the head alone at 2,500 tok/s caps a 32-token chunk read, and the
batched attention/GDN/MoE over T are not built yet.
## GEMM: vectorised activation loads + dual chains; the head is now 2,691 tok/s

`k_moe_gemm8c` reads each token's 32-byte activation block as two uint4s (8 four-byte loads -> 2 vector
loads) and uses two independent sdot4 chains per group (4+1 deep instead of 8). Exact (rel 3e-7).

| matrix (T=32) | before | after |
|---|---:|---:|
| attn_qkv 8192x2048 | 78,763 tok/s | **80,050 tok/s** (0.400 ms) |
| output head 248320x2048 | 2,500 tok/s | **2,691 tok/s** (11.890 ms) |

The head is ~17% of the sdot4 peak; the weight blocks (34-byte stride, offset 2) remain unvectorisable
loads, which is the next structural limit (a repacked Q8R weight layout would allow uint4 weight loads).

### Implied end-to-end prefill ceiling with the current kernels

Per 32-token chunk, from the measured matrix rates: GDN-layer dense ~1.5 ms x 30 = 45 ms, attention
layers ~1.5 ms, head 11.9 ms, experts (still the T=1 kernel, ~0.09 ms per layer at T=1; batched over T
the weight traffic is shared but the kernel is not written for T) ~20 ms -> roughly 78 ms per 32 tokens,
about **400 tok/s**. So 900+ needs: the T-batched expert kernel, batched attention and GDN, and a faster
head (Q8R weight loads). The 900+ target stays unverified until those exist.
## T-batched routed experts: exact and 5x faster on a concentrated layer

`k_moe_gate_upT` / `k_moe_downT` / `k_moe_combineT` match the per-token expert kernels exactly and
process a whole chunk's (token, slot) pairs sorted by slot, so a heavily used expert's weights are read
once for all its pairs.

```
batched vs per-token: rel = 0.0000000  (256 pairs, 8 slots)
batched        2.903 ms/chunk ->  11022 tok/s (one layer)
per-token x32 14.927 ms/chunk ->   2144 tok/s
```

The 5.1x is an upper bound: the test gives 8 slots 32 pairs each, while the measured routing spreads
256 pairs over ~1.4 per expert. Expect ~1.4-2x in situ; the exactness is unconditional.

## Ornith-1.5-122B: same family, different shape and RoPE - not runnable by this engine yet

Inspected `E:\Ornith-1.5-122B-Q4_K_M-UNCENSORED.gguf`:

| | 122B | 35B (implemented) |
|---|---|---|
| layers | 49 (48 + MTP) | 40 |
| hidden | 3072 | 2048 |
| expert FFN | 1024 | 512 |
| ssm inner / time_step_rank | 8192 / 64 | 8192 / 32 |
| rope | sections [11, 11, 10, 0] | plain NeoX 64 |
| size | 73.9 GB (experts ~66 GB) | 20.8 GB |

So the 122B needs: parameterised H/layers/Fd/nv/heads, the **sectional RoPE** (a different rotation
than the NeoX one implemented), and the disk tier (73.9 GB against 48 GB RAM). It is not a drop-in and
has not been run. The 35B engine is hard-coded to the 35B shape in `hip_moe/test_token.py`.
## MoE streaming: only active experts in VRAM (exact, 1.23 GB, 1.93 tok/s today)

`KINDI_MOE_SLOTS=16` keeps 16 expert slots per layer (635 experts, 1.22 GB) and uploads every routed
expert that is not in a slot on demand, evicting the oldest. Verified exact: first generated token 11751
(reference), with the whole routed set computed.

```
resident: 635 experts, 1.22 GB
pos 4 tok 369 -> argmax 11751 (reference 11751)
streaming: 16 slots/layer (1.23 GB resident), on-demand uploads: 517.2 ms/token -> 1.93 tok/s
```

Cost: ~590 MB/token of uploads (40 layers x 7.76 experts x 1.9 MB), 40 device-to-host router reads and
the host-side copies from the mmap. At 517 ms the dominant term is pageable H2D (`cp.asarray` of each
expert matrix, ~3 GB/s): 590 MB / 3 GB/s = 197 ms, plus ~28 ms of syncs and the host copies.

The three fixes, in measured order:
1. **Pinned staging + async copies**: page-locked buffers and `hipMemcpyAsync` on a side stream, so the
   next layer's experts transfer while the current layer computes (~10-12 GB/s instead of ~3).
2. **A larger resident set + stream only misses** (the measured 95.5% at 8 GB): at 4 GB resident the
   upload traffic falls to ~4.5% of 590 MB = 27 MB/token (~3 ms at PCIe), at the cost of 4 GB of VRAM.
3. Batch the router read: one D2H per layer is unavoidable while routing is sequential, but the copy
   can overlap the previous layer's expert compute.

The 8 GB whole-set preload is gone; the shape is now residency + streaming, as required.
## Status: batched GDN is WRONG; the 122B prefill needs the engine parameterised

Two findings to record, and one honest stop.

### 1. k_moe_gdnT (T-token GDN in one launch) is currently incorrect

```
gdnT vs 32x gdn: rel = 0.7350175
batched        0.664 ms/chunk ->  48215 tok/s
per-token x32  1.436 ms/chunk ->  22282 tok/s
```

It is 2.2x faster but 0.735 off the exact per-token path, so it is NOT to be used. The per-token
`k_moe_gdn` (validated rel 0.0000002 over two stateful steps) remains the only exact GDN. The batch
version needs a token-by-token state comparison to find the divergence (the conv history and the shared
q/k updates are the first suspects); it is not wired into anything.

### 2. The 122B prefill is a parameterisation job, not a data problem

`E:\Ornith-1.5-122B-Q4_K_M-UNCENSORED.gguf` (same qwen35moe family):

| parameter | 122B | engine today |
|---|---:|---:|
| block_count | 49 (48 + MTP) | 40 hard-coded |
| embedding_length | 3072 | 2048 hard-coded |
| expert FFN | 1024 | 512 hard-coded |
| ssm.time_step_rank (nv) | 64 | 32 hard-coded |
| ssm.inner_size | 8192 | 8192 (qkv C differs: 2*16*128 + 64*128 = 12,288) |
| rope sections | [11, 11, 10, 0] | plain NeoX(64) only |
| experts total | ~66 GB | 20.8 GB file |

So making its prefill run needs, in order:
1. Read H, L, Fd, nv, nk, dk, kw, head counts and the rope sections from the GGUF (the engine's literals
   2048 / 512 / 32 / 8192 / 40 are hard-coded in `test_token.py`).
2. Implement the **sectional RoPE** [11,11,10,0] (a different rotation from the NeoX one implemented;
   the reference in `kindi/qwen4exp_ref.py` ignores the sections, so it cannot be used as the oracle for
   this model as-is).
3. The disk tier: 73.9 GB against 48 GB RAM, with ~12 GB VRAM - dense + a small resident set, the rest
   streamed (the streaming path exists but is pageable-H2D bound at 1.93 tok/s today).

None of this can be claimed done, and none of it is blocked on user data.
## Streaming reference: Kindi's own xstore.c (the design to copy), and the gdnT status

### The reference design (kindi/xstore.c, Windows-portable)

- Reads **only the experts a call routes to**, straight from the model file with **O_DIRECT** (aligned
  buffers, past the page cache) by a pool of pread threads with many reads in flight (KINDI_XS_THREADS,
  default 32; each expert split into KINDI_XS_CHUNK pieces so one expert keeps several requests on the
  drive).
- **RAM cache with a byte budget** (KINDI_XS_GB): slots hold the matrices byte-for-byte, so the kernels
  compute the same bits as from the mapped file.
- **Pins the most used experts** (the engine passes the usage order and skips the experts already on the
  cards) and **evicts by an aged use count** - recently used stay.
- **Prefetch**: the engine names the experts it predicts for the next layers; they are read at lower
  priority, and a prefetch evicts only an expert used less than the predicted one.
- **Promotion**: an expert a call needs that a prefetch already asked for goes to the front.
- **Never fails**: with no free slot it reads through the mapped file and counts it.
- llama.cpp by contrast relies on mmap + the OS page cache and `--n-cpu-moe` layer placement: no hot set,
  no eviction policy, no prefetch.

### What this engine has, and what to add

| piece | state |
|---|---|
| usage order + counts | done (kindi/qwen35moe-experts.json, 120 tokens) |
| plan: card / host / disk by picks-per-byte | done (kindi/moe.py, 95.5% at 8 GB) |
| card slots with on-demand upload + eviction | done (KINDI_MOE_SLOTS=16, exact, 1.22 GB) |
| RAM cache with byte budget + aged eviction | **to add** (ours is the GGUF page cache today) |
| O_DIRECT pread pool for the misses | **to add** (ours is pageable `cp.asarray`: 1.93 tok/s is that cost) |
| prefetch of the next layers' predicted experts | **to add** (the usage trace gives the order) |
| promotion of in-flight experts | **to add** |
| pinned staging + async H2D | **to add** |

The measured reason to add them: at 16 slots the miss stream is ~590 MB/token; pageable H2D at ~3 GB/s
is ~200 ms of the 517. With O_DIRECT NVMe reads (~3 GB/s) plus pinned async copies and a 4 GB resident
set (misses 4.5% = ~27 MB/token), the same design lands at a few ms.

### gdnT: still wrong, still unused

The rewrite (history read from the chunk's rows instead of shifted in place) did not fix it:
`rel = 1.084` over two chunks against 64x k_moe_gdn. It stays out of the engine; k_moe_gdn (rel 2e-7
over two stateful steps) is the only exact GDN. Diffing the state (conv rows, S, and the per-token
output) against the oracle is the way in.
## Kindi's streaming store compiles on Windows; the nvme path fails in fn_cpu's library load

`KINDI_A3B_EXPERTS=nvme KINDI_XS_GB=2` on the CPU engine failed before any expert read:

```
FileNotFoundError: Could not find module 'C:\Users\rr\.cache\kindi\fncpu_d5f215ff5145.so'
```

The hash is the build key and it changed with the nvme/byte-budget flags, so this is a missing build,
not a runtime fault of the store. Direct check with the same MinGW gcc this repo uses:

```
gcc -O2 -std=gnu11 -mavx2 -mfma -Ikindi -c kindi/xstore.c
exit 0, object 102450 bytes
```

So `xstore.c` (O_DIRECT routed-only reads, RAM budget, pinned hot set, aged eviction, prefetch,
promotion) **is Windows-portable today** - the include of `windows_port.h` is not aspirational. What is
missing is the combined `fncpu` + `xstore` build under the name `fn_cpu.py` loads, or calling the store
directly from this engine.

Recommended order:
1. Build the combined library with MinGW (`gcc -shared -O2 -mavx2 -mfma -Ikindi fncpu.c xstore.c
   -o %USERPROFILE%\.cache\kindi\fncpu_<key>.so`) and rerun the nvme mode -> the first real
   oversized-model streaming measurement on this box.
2. Then point the card engine's miss path at the same store (slot acquire -> pinned async H2D), which
   replaces the pageable `cp.asarray` that makes 16-slot streaming 1.93 tok/s.
## Windows port fix: xstore's file offsets were 32-bit (LLP64), and O_DIRECT streaming now starts

`xs_add_file(const void* base, long size, ...)`, `long off[3]` and `XsReq.off` used `long`, which is
32 bits on Windows (LLP64) but 64 on Linux. A 20.8 GB file was truncated in the registration, so
`xs_add_layer` rejected every layer with -2 ("expert matrix outside every registered file").

Fixed: `int64_t` for the file size, the per-matrix offsets, the request offset and `xs_add_layer`'s
lengths; the declarations in `dsv41_cpu.c` and the ctypes argtypes in `fn_cpu.py` updated to match
(`c_longlong`). With that, the store starts on this box:

```
xstore: 864 of 10240 experts fit the cache (2.00 GB, 2.2 MB per slot), 16 I/O threads, 2048 KB reads,
direct I/O on 1 of 1 files
```

That is Kindi's expert store running with O_DIRECT on Windows and a 2 GB RAM budget. The process then
exits without a Python traceback (a native fault after the store starts, during the load/repack or the
first acquire); finding it is the next step. No tok/s is claimed for the nvme mode yet.
## nvme crash isolated: xstore's I/O worker thread, not the model

With MTP disabled and `faulthandler`:

```
Windows fatal exception: access violation
Thread 0x00003a50 (most recent call first):
  <no Python frame>
```

The fault is on a non-Python thread immediately after `xs_start` spawns the store's I/O pool, before
`Model.__init__` returns. `KINDI_MTP=0` changes nothing, so it is the store's thread entry, not the MTP
load.

Prime suspects in the Windows path (`kindi/windows_port.h`):
- the thread-local aligned-alloc table (`static __thread void **_kindi_aligned_ptrs`) routing `free()`
  to `_aligned_free` per thread - an arena or I/O buffer allocated on one thread and freed on another
  would misroute and corrupt the heap;
- `pread` via `ReadFile` + OVERLAPPED (the DWORD count / offset handling), with `O_DIRECT` defined to 0
  on Windows so the read is buffered.

Next: instrument the store's thread entry (a print before the first queue wait, then before and after
the first `pread`), or run under gdb, to name the exact line. Then the first nvme tok/s.

No tok/s is claimed for the nvme mode.
## Kindi's O_DIRECT expert store runs on Windows: first nvme measurement, 5.40 tok/s, tokens correct

Two LLP64 truncations were the fault; both fixed (file size/offsets to int64, then `issue()`'s
`long a = X->off[m] & ~(ALIGN-1)` and `a + (long)o` to int64, which produced negative read offsets and
the access violation).

```
LOADED in 11.5 s
first: 11751 (reference 11751), prefill 5 tokens 0.64 s
NVME STREAMING: 5.40 tok/s over 4 tokens; out=[11751, 13, 198, 760, 6511]
```

Settings: `KINDI_A3B_EXPERTS=nvme KINDI_XS_GB=1 KINDI_XS_THREADS=8 KINDI_XS_PIN=0`, the 20.8 GB GGUF on
E:. The load skips the 13.9 GB expert repack (11.5 s against 20.8 s in `file` mode), the outputs match
the reference sequence, and the store is Kindi's own: O_DIRECT reads, 1 GB RAM cache (432 experts of
10240), 8 I/O threads, 2 MB reads.

This is faster than the card engine's pageable-copy streaming (1.93 tok/s) with the same "only active /
hot experts in RAM" policy.

Remaining fault: the startup **pin preload** (the default `KINDI_XS_PIN` = nslot/2) still crashes; with
`KINDI_XS_PIN=0` the store runs. That is the next thing to fix, then a larger `KINDI_XS_GB` (the file is
20.8 GB against 48 GB RAM) and the pinned/async path into VRAM for the card engine.
## xstore on Windows: pin preload works, RAM budget scales (1 GB 5.40 -> 8 GB 6.38 tok/s)

The "pin preload crash" was the int64 `issue()` bug, not the pin path. Retested after the fix:

```
OK thr=16 pin=0 first=11751
OK thr=16 pin=0.5 first=11751     <- the default pin share
OK thr=8  pin=0.5 first=11751
```

With `KINDI_XS_GB=8` (3456 of 10240 experts resident), 16 I/O threads, default pin:

```
LOADED in 3.8 s (8 GB store)
first: 11751 reference 11751
NVME 8GB: 6.38 tok/s over 8 tokens
out=[11751, 13, 198, 760, 6511, 314, 9338, 369, 11751, 13, 198, 760]
```

The output is the reference text (" Paris.\nThe capital of France is ..."), the load skips the 13.9 GB
repack (3.8 s), and the store's RAM budget is the scaling knob: 1 GB = 5.40 tok/s, 8 GB = 6.38 tok/s.

So Kindi's active/hot-expert streaming (O_DIRECT reads, RAM cache, pinned hot set, aged eviction,
prefetch, promotion) now runs on Windows, end to end, with correct output. Remaining for the card
engine: use the same store for the miss path instead of pageable `cp.asarray`, with pinned async H2D.
## Card streaming: pinned staging + async H2D, 1.93 -> 3.18 tok/s (exact)

The streaming path no longer uploads via pageable `cp.asarray`: `hip_moe/moe.py` keeps one page-locked
staging buffer (`hipHostMalloc`), copies the expert bytes in, and issues `hipMemcpyAsync` to the slot,
syncing once per copy. Same 16 slots/layer (1.23 GB), same exactness:

```
pos 4 tok 369 -> argmax 11751   (reference 11751)
streaming: 16 slots/layer (1.23 GB resident), on-demand uploads: 314.6 ms/token -> 3.18 tok/s
```

314.6 ms against 517.2 before (1.93 -> 3.18 tok/s). The remaining cost is the 40 per-layer host reads
and the one sync per copy; double-buffering the staging and raising the resident set (the plan's 95.5%
at 8 GB leaves 4.5% = ~27 MB/token) are the next steps, and xstore can replace the mmap read behind the
same staging call.
## Memory map and the potential it implies (measured)

VRAM (12.87 GB total):

| configuration | dense | head | experts | states/KV | total | measured |
|---|---:|---:|---:|---:|---:|---|
| 8 GB plan (95.5% picks) | 1.60 | 0.54 | 8.00 | ~0.1 | ~10.2 GB | 58.23 tok/s |
| 16 slots/layer | 1.60 | 0.54 | 1.22 | ~0.1 | ~3.4 GB | 3.18 tok/s (exact) |
| 0 hot (all streamed) | 1.60 | 0.54 | 0.00 | ~0.1 | ~2.2 GB | 5.33 tok/s (pre-fix dense) |

Host RAM (48 GB): CPU `file` 20.8 GB (page cache) 7.76 tok/s; CPU `ram` 27.5 GB 3.17 cold;
CPU nvme store 1 GB = 5.40, 8 GB (3456 experts) = 6.38; card streaming 1.23 GB VRAM + page cache 3.18.

Implication: decode is bandwidth-bound, not capacity-bound - ~2.97 GB/token at 384 GB/s is an 8 ms
floor (~125 tok/s); the measured 17.2 ms is ~47% of peak, and the 8 GB expert set is not the limiter.
The 35B file (20.8 GB) fits RAM, so capacity never binds; the card wins on bandwidth (384 vs ~20 GB/s).
The 122B (73.9 GB experts) is where capacity binds: ~4300 experts in 12 GB VRAM (~11%) and ~20000 in
48 GB RAM (~52%), so ~37% of picks stream from disk every token - low single-digit tok/s, and only
after the sectional RoPE + parameterisation.

### gdnT isolation (recorded, still wrong)

T=1 exact (rel 0.00e+00, S rel 0); T=2 token 0 exact, token 1 rel 9.13e-01, S rel 0.93. The divergence
is the t>=1 conv / norm handoff, not the recurrence. Unused; k_moe_gdn stays the oracle.
## gdnT fixed: the conv tap order was mirrored (exact at T=1..8)

`gdn_convT` used `pos = t - 1 - u` for tap u; the chronological distance back is `(kw-1) - u`. Token 0
passed only because its history was zeros. With `pos = t - (kw - 1 - u)`:

```
T=1 per-token rel=['0.0e+00']  S rel=0.0000000
T=2 per-token rel=['0.0e+00', '0.0e+00']  S rel=0.0000000
T=4 per-token rel=['0.0e+00' x4]  S rel=0.0000000
T=8 per-token rel=['0.0e+00' x8]  S rel=0.0000000
```

So the 30 GDN layers can now run as one launch per chunk, bit-identical to the per-token oracle.
## Batched attention: written, NOT working (recorded, disabled)

`k_moe_attnT` (one block per (head, token), chunked causal over the cache) compiles but fails at run:
first `hipError 719` (unspecified launch failure) on the D2H after the chunk, then, on the retry,
`hipModuleLoadData failed with error 209` (no kernel image for the device) - the module cache holds an
artifact that does not load, so the failure is in the compile/load of this kernel, not in the caller.
It is unused and unverified; `k_moe_attn` (T=1, exact) remains the attention path.

Prime suspects for the next pass: the static shared footprint of the new kernel (sq 256 + skv 256 +
sc 1024 + s8 floats) together with `__launch_bounds__`-less 256-thread blocks; and the module-cache
entry keyed on a source that also changed `gdnT` - clear `~/.cache/kindi/*.hsaco` (or
KINDI_HIP_CACHE=0) and rerun T=1 first, then T=2, before trusting any timing.

With gdnT now exact and the batched expert kernels exact, attention is the last block of the prefill
path; the 4K/900+ measurement still does not exist.
## GPU STATE: the card is not visible to ROCm — pause all GPU work

At the end of the attnT debugging session:

```
hipInfo.exe: HIP API error = 0100 "no ROCm-capable device is detected"
torch:       RuntimeError: No CUDA GPUs are available
```

This is a **device/driver hang** following invalid kernel launches (`k_moe_attnT` first failed with
hipError 719 "unspecified launch failure", and the xstore worker had an access violation before that).
No TDR event was readable from the System log in this shell. Recovery is an OS-level step (reboot, or a
driver/device reset) and is not something a process can do safely.

Rules until the card is back:
- No more kernel launches from this tree; the attnT kernel is **unverified and unsafe** and must not be
  run until it is validated at T=1 with a guarded, minimal launch.
- The CPU-only paths are unaffected and remain usable: the xstore streaming engine (5.40 tok/s at 1 GB,
  6.38 at 8 GB, reference text verified) and the CPU reference engines.
- The decode numbers (58.23 tok/s, tokens 11751 -> 13) and the exact kernels (Q8_0 GEMV, Q4_K/Q5_K/Q6_K
  expert GEMV, gate_up/down, gemm8c, gdnT) are recorded and committed; none of them needs re-running to
  preserve the result.
## GPU recovered; attnT runs but writes wrong K/V (unused)

After the reboot: `hipInfo` sees gfx1031, torch works, the module compiles, and a guarded T=1 launch of
`k_moe_attnT` succeeds with the device healthy (12.55 GB free). Stepping T up no longer faults, but the
numerics are wrong and localised by comparing the cache itself:

```
T= 2 out rel=0.9384281 cache rel=1.9883026
T= 4 out rel=0.9380212 cache rel=2.4591150
T= 8 out rel=0.9541168 cache rel=3.1621346
T=16 out rel=0.9623439 cache rel=4.2369504
```

`cache rel > 1` means the K/V rows written by the chunk kernel differ from the exact T=1 kernel's, so the
bug is in the per-token norm/rope/cache-write path of the chunk kernel (not the softmax or the gate). It
remains unused; `k_moe_attn` (T=1, exact) is the attention path.

Next: compare one written row (h=0..2, j=0..3 and j around rdim/2) between the two kernels at pos=16 to
separate norm from rope, then fix and retest T=1,2,8 before any timing.
## Qwen3.5 and Tiel: both blocked by missing format dispatch (recorded)

### Qwen3.5-35B-A3B-UD-Q4_K_XL: 275 tensors are MXFP4 (type 39)

Tensor census: `{0: 301, 8: 74, 12: 1, 13: 31, 14: 51, 39: 275}` - the MXFP4 tensors include the dense
`attn_qkv`, `attn_gate` and the expert `gate`/`down` matrices, so the engine cannot even load it:
`Q.nbytes(39, cols)` raises KeyError in `kindi/qwen4exp_quant.py` (the `BLOCK` table has no 39).

The format (repo's own note, `kindi/dsv41_dspark.py`, and `fingerprint.py`'s 39: ("MXFP4", 32, 17)):
- 17 bytes per 32 values: one **E8M0** shared scale (`2^(e-127)`) + 16 packed nibbles;
- byte j holds element j in the low nibble and element **j+16** in the high nibble;
- the 4-bit field is **E2M1** (OCP MXFP4): 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives.
So `w = e2m1[code] * 2^(e-127)`. Multiplying the code by 2 gives integers 0..12 (exact in int8), so a
`sdot4` path is exact: `sum(w*x) = 0.5 * 2^(e-127) * sum(code2 * x)` - no correction term (no min).

To run Qwen3.5, in order:
1. `BLOCK[39] = (32, 17)` in `kindi/qwen4exp_quant.py` + a numpy E2M1/E8M0 decoder as the oracle;
2. a `ty == 39` branch in `moe_row_dot` (and the dense `mv` dispatch: ty 8 -> mv8i, ty 12/13/14/39 ->
   mv4k, ty 0 -> f32mv);
3. then the existing token graph runs it unchanged (same qwen35moe shape: L=40, H=2048, Fd=512).

### Tiel-Coder-35B-A3B-UD-Q5_K_XL: runs but flat logits - the expert `down` can be Q8_0

Per-layer (gate, up, down) types over the 40 layers:

```
Tiel   : (13, 13, 14) x36, (14, 14, 8) x1, (13, 13, 8) x3
Ornith : (12, 12, 13) x36, (13, 13, 14) x1, (12, 12, 14) x3
```

Our `k_moe_down` handles 12/13/14 only; Tiel's four layers with **down = Q8_0 (8)** are decoded with the
Q6_K/Q5_K layout, which produces garbage and flattens the logits (the measured 60.11 tok/s is real, the
output is not). Ornith never exercises that case. Fix: dispatch `k_moe_down` by type (8 -> Q8_0 branch).
## GPU down again: a 719 in the MXFP4 dispatch is fatal on this setup; cause identified

Sequence: with the MXFP4 kernel branch and the type-aware row bytes in place, `test_token.py` on
Qwen3.5 faulted with `hipError 719` during the prompt loop, and the device then disappeared
(`torch: No CUDA GPUs are available`). So on this Windows/ROCm install an illegal access does **not**
recover (no usable TDR path): any 719 means reboot. Rule: never run a newly changed kernel on the 12 GB
card without first proving its indexing on a tiny shape, and treat 719 as "device gone".

The likely cause is the engine dispatch, not the MXFP4 math itself:

```
def dmv(d, key, rows, cols, xq, xs, xa, y):
    if d["ty_" + key] == 8: mv8i(...)
    else: mv4k(ty, ...)          # <- ty 0 (F32) also lands here
```

Qwen3.5 has 301 F32 tensors. Any **dense matrix** with ty 0 routed to `mv4k` is decoded with the
K-quant stride (`moe_rb(0) = 210 per 256 values`) instead of 4 bytes per value, so it reads far past the
tensor -> illegal access. Fix before any further Qwen run:
- `dmv`: ty 0 -> `f32mv` (needs the fp32 x, which the engine already has as buf["x"]/buf["h"]);
- everything else (8, 12, 13, 14, 39) -> `mv4k`;
- and validate each branch on a **tiny matrix** (e.g. 32x64) in a separate process with a device check
  after, before the full model.

Qwen3.5 loads and plans correctly with MXFP4 support (79-222 experts/layer, 96.8% of picks, 8 GB), so
only this dispatch gap and the validation order stand between it and a first measurement.
## Fencing: every risky launch is byte-checked on the host before it reaches the GPU

New `hip_moe/fence.py`: `row_bytes(ty, cols)` mirrors the kernel's layout (Q8_0 34/32, MXFP4 17/32,
K-quants 144/176/210 per 256, F32 4/value) and `matrix()` / `need()` raise unless the buffer really holds
the extent the kernel will index. Wired into `mv8i`, `mv4k`, `gate_up`, `down`, `attn`, `attnT`.

Host-only proof (no GPU touched):

```
mxfp4 2048 row bytes: 1088
fence caught: needs 2176 bytes (2 x 1088), buffer has 1088
fence caught: kquant stride needs 73728 bytes (64 x 1152), buffer has 4096
```

Those are the two failure classes that took the device down: a row-bytes mismatch and a wrong-type
stride. With the fence they raise in Python.

Also fixed the dispatch that caused the last 719: **F32 (ty 0) dense matrices now go to `f32mv`**, not to
the K-quant row kernel; `dmv` passes the fp32 input for exactly that case.

Validation order after the reboot (no deviation):
1. `fence` checks pass for every call, then a **32x64** run of each kernel type (8, 12, 13, 14, 39, 0) in a
   separate process with a device query after each;
2. only then Qwen3.5 at full size;
3. any 719 still means reboot, but the fence removes the known causes.
## Qwen3.5 crash: device down again; the next fence must be inside the kernel

Evidence gathered without the GPU:
- expert types: (gate, up, down) = (39, 39, 39) x28 and (39, 39, 14) x12 - gate and up always match, so
  the single-type `gate_up` and its slot stride are consistent with the upload;
- the six type probes (0, 8, 12, 13, 14, 39) at 32x256 all ran and the device stayed healthy;
- the full Qwen3.5 run then faulted 719 during the first token's layers and the device disappeared.

So the remaining classes are indices a host fence cannot evaluate: an expert slot, the activation
length inside `moe_row_dot`, or a glue kernel's grid/index at full size (the probes did not cover
`gate_up`/`down` at real slot counts, nor the 2048/4096-wide glue).

The only fence that cannot reboot the box is **device-side**: pass the byte length of W to
`moe_row_dot`/`gate_up`/`down` and return 0 for any block whose offset would pass it. Plan:
1. add `long long wlim` to `moe_row_dot` and check every branch's block offset against it (a compare per
   block, negligible against the loads);
2. add the same limit to the activation reads (xq/xs) so a bad `cols` cannot walk off;
3. callers pass `fence.nbytes(w)` (the wrappers already compute it);
4. only then reboot, rerun the 32x256 probe **through gate_up/down too**, then Qwen3.5.

The card is down again; a reboot is needed before step 4.
## Second fence layer: byte limits inside the kernel

`moe_row_dot` now computes the row's true byte length from its type and **skips any block whose offset
would pass it** (contributes 0) instead of reading out of bounds:

```c
const long long wlim = moe_rb(ty, nb << 5);
if ((long long)b * 34 + 34 > wlim) continue;     // Q8_0
if ((long long)b * 17 + 17 > wlim) continue;     // MXFP4
if ((long long)(b >> 3) * bb + bb > wlim) continue;  // K-quants
```

and `gate_up`/`down` raise on the host unless the uploaded buffer is a whole number of experts
(`nbytes % (row_bytes * rows) == 0`), which is the slot-stride class the outside fence could not see:

```
simulated bad slot buffer: 1671173 -> caught
row bytes: q8 2176  mxfp4 1088  q4k 1152
```

With this, a wrong type/stride/index inside the quantized walk returns zeros for the bad blocks rather
than faulting. The card is still down from the last 719; a reboot is needed, then:
1. 32x256 probes through `gate_up`/`down` too (not just the dense kernels),
2. then Qwen3.5.


## Three qwen35moe models run on the card (same engine, type dispatch)

| model | ms/token | tok/s | picks served | tokens |
|---|---:|---:|---:|---|
| Ornith-1.5-35B-A3B (Q4_K_XL) | 17.0 | 58.67 | 95.5% | 11751 -> 13 |
| Qwen3.5-35B-A3B (MXFP4 + Q8_0/K mixes) | 14.6 | **68.54** | 96.8% | 11751 -> 13 |
| Tiel-Coder-35B-A3B (Q5_K_XL, down=8 layers) | 17.3 | 57.93 | 91.6% | 11751 -> 13 |

Enabled by: per-type dispatch (0/8/12/13/14/39) for every dense matrix, `ssm_beta`/`alpha` and the
router/shared-expert gate through the same integer path, MXFP4 in `sdot4`, the Q8_0 expert-down branch,
type-aware row bytes, and the host + in-kernel fences. Qwen3.5 is the fastest because its MXFP4 experts
carry 2.25 bits/value (less bandwidth per token) - the same reason it streams less.
## Correction: attnT was right all along - all four prefill blocks are exact

The "wrong K/V" was a test bug: after attention's position became a **device int32**, the oracle in my
test still passed a Python `int`, so the kernel read the position from address t. With a device scalar:

```
T= 2 p0= 0  out rel=0.0000000  K rel=0.0000000  V rel=0.0000000
T= 4 p0=16  out rel=0.0000000  K rel=0.0000000  V rel=0.0000000
T= 8 p0=16  out rel=0.0000000  K rel=0.0000000  V rel=0.0000000
T=32 p0=16  out rel=0.0000000  K rel=0.0000000  V rel=0.0000000
```

So the batched prefill path is complete at the kernel level, all bit-exact against the T=1 oracle:

| block | status | measured |
|---|---|---|
| dense GEMM `gemm8c` (T<=32) | exact | attn_qkv 80,050 tok/s, ssm_out 126,258, head 2,691 |
| routed experts `gate_upT/downT/combineT` | exact | 5x on a concentrated layer |
| Gated DeltaNet `gdnT` | exact (T=1..8) | 48,215 tok/s per layer chunk |
| attention `attnT` (T=32, prefix 16) | exact | out/K/V rel 0 |

Remaining to a measured prefill: **assemble** the per-chunk loop (dense projections -> attention/GDN ->
router/top-k -> expert batches -> combine) exactly as the token engine does, then a 4K read. And the
same T=3 verify pass is what MTP needs.
## Prefill piece: batched RMS norm (T rows, one launch)

`k_moe_rmsT`: one 256-thread block per token, exact against 32 calls of the 1-row kernel:

```
rmsT vs 32x rms: rel = 0.0000000
rmsT: 0.013 ms/chunk -> 2,468,374 tok/s
```

Negligible against the weight-bound blocks. The prefill assembly now has every kernel it needs:
`gemm8c` (dense), `attnT`, `gdnT`, `gate_upT/downT/combineT`, `rmsT`, plus the glue (`addscale`,
`silu_mul`, `addgated`, `topk`, `lookup`, `q8`). The remaining work is the per-chunk loop that drives
them (host grouping of the T x 8 routed pairs by slot, then the same layer order as the token engine) and
the 4K read measurement.
## Prefill: the last missing kernel (per-token shared-expert gate) is exact

`k_moe_addgatedT`: y[t][k] = a + sigmoid(sg[t]) * b for a chunk of T rows.

```
addgatedT vs 32x addgated: rel = 0.0000000
```

With it, every kernel of the prefill chunk exists and is exact against its per-token oracle:

| kernel | verified |
|---|---|
| `rmsT` | rel 0, 0.013 ms/32-token chunk |
| `addgatedT` | rel 0 |
| `gemm8c` | rel 3e-7 (attn_qkv 80,050 tok/s; ssm_out 126,258; head 2,691) |
| `attnT` | out/K/V rel 0 at T=2..32 |
| `gdnT` | rel 0 at T=1..8 |
| `gate_upT` / `downT` / `combineT` | rel 0 |
| `addscale`, `silu_mul`, `topk`, `lookup`, `q8` | exact |

The chunk loop is now pure host wiring, in this order per layer:
1. `rmsT(h, attn_norm)`;
2. GDN: `gemm8c` qkv/z, `gemm8c` beta/alpha (32 rows), `gdnT`, `gemm8c` ssm_out; attention: `gemm8c`
   q/k/v, `attnT(pos0)`, `gemm8c` attn_output;
3. `addscale(h, y)` then `rmsT(x, post_attention_norm)`;
4. router `gemm8c(256 rows)`, `topk` per token, host-group the T x 8 pairs by slot (`PSLOT`, `PTOK`,
   weights; misses as slot 0 / weight 0), `q8` of the rows, `gate_upT`, `q8`, `downT`, `combineT`;
5. shared expert: `gemm8c` gate/up, `silu_mul`, `q8`, `gemm8c` down, `gemm8c` sh_g, `addgatedT`;
6. `addscale(x, y)` into `h`;
7. head: `rmsT(h, output_norm)`, `gemm8c(output)`, argmax of the last row.

Check: the last row's argmax must be 11751 (the token engine's reference). Then 4K read.
## Prefill loop: assembled, runs safely, output not yet matching

`hip_moe/test_prefill.py` runs a T<=32 chunk through the whole model with the verified kernels
(rmsT -> gemm8c projections -> gdnT/attnT -> addscale -> rmsT -> router -> topk -> host-grouped
gate_upT/downT/combineT -> shared expert -> head). It does not crash (fences hold) but:

```
Ornith 5 ids: last row argmax 158457, then 53983 after writing the topk outputs back explicitly
             (reference 11751)
Qwen3.5:      flat logits - gemm8c is Q8_0-only while Qwen's dense are MXFP4/13/14
```

So the kernels are exact but the assembly has at least one semantic mismatch (candidates: the
`r`/`idx`/`wt` row-view handling, the beta/alpha [T][32] layout, or the residual/normalisation order
against `test_token.py`). The typed batched GEMM (a `gemm8c` that dispatches per type, using
`moe_row_dot` semantics with T accumulators) is needed for MXFP4 models regardless.

Do not use this path for numbers yet. The per-token engine remains the verified one (Qwen3.5 68.54,
Ornith 58.67, Tiel 57.93 tok/s, tokens 11751 -> 13).
## Prefill bisect: the mismatch is the dense dispatch, at n=1 already

```
prefill 1 ids (Ornith, id 760) -> last row argmax 241139; top5 [241139, 26049, 17045, ...]
token engine, pos 0 (same id) -> argmax 328
```

So the chunk sequencing (pairs, history, cache) is **not** the problem: the single-token chain already
differs. The cause is the dense GEMM: `test_prefill.py` routes **every** dense matrix through `gemm8c`,
which decodes Q8_0 rows only. For Ornith that is wrong for `ssm_beta`/`ssm_alpha` (F32), and for Qwen it
is wrong for every MXFP4/Q5_K/Q6_K dense matrix - the same class of bug the token engine fixed with `dmv`.

The fix is the one queued: a **type-dispatching batched GEMM** (`gemm8c(ty, ...)` using the `moe_row_dot`
semantics with T accumulators), or, as an interim, dispatch ty 8 -> gemm8c, ty 0 -> f32mv per row,
12/13/14/39 -> mv4k per row. The latter is correct but slow; the former is the prefill path.
## Batched prefill VERIFIED: 5 ids -> 11751, top5 identical to the token engine

`hip_moe/test_prefill.py` runs a T-token chunk through the whole model with every kernel matched to the
token engine's arithmetic:

```
prefill 5 ids -> last row argmax 11751 (reference 11751)
top5 [11751, 264, 271, 198, 279]
prefill 5 tokens: 25.1 tok/s (interim: per-row kernels, see below)
```

Bisect that got here: n=1 gave 241139 (dense dispatch), then 303 (per-row typed kernels, mv8i vs
gemm8c differ ~1.7e-7), then 11751 once every type used the token engine's own kernel. The chunk
sequencing (slot-grouped expert pairs, GDN history, KV cache) was never at fault.

Interim performance: `gmv` dispatches ty 8 -> `mv8i` per row, ty 0 -> `f32mv`, 12/13/14/39 -> `mv4k`
per row, so 25.1 tok/s. The typed **batched** GEMM (gemm8c with a ty, bit-equal to mv8i) replaces the
per-row loop and is the prefill optimisation; then the 4K read.
## Prefill: batched Q8_0 and F32 GEMMs, bit-equal, 76.0 tok/s

`k_moe_gemmT8` and `k_moe_gemmT32` use the per-row kernel's exact arithmetic for every token (same lane
strides, same sdot4 chain, same fma per block, same warp reduce) and read the weight row/block once for
all T tokens:

```
prefill 5 ids -> last row argmax 11751  top5 [11751, 264, 271, 198, 279]   (bit-equal)
prefill 256 tokens in 32-token chunks: 76.0 tok/s (421.14 ms/chunk)
```

25.1 -> 63.6 (gemmT8) -> 76.0 (gemmT32). The 4K/900+ target is not met: 421 ms per 32-token chunk is
~40 layers x ~10 ms, and the remaining hot spots to profile with flow_trace are the head (248320 rows x
32 tokens in one launch), the expert batches (gate_upT/downT), and the per-layer host work (32 topk
launches + the pair grouping + one D2H per layer). None of these is a correctness issue: the chunk
verifies against the token engine at every step.
## Prefill profile, and routing fixed: 76.0 -> 110.0 tok/s

Stage profile of a 32-token chunk (real weights, sync per stage):

```
dense    15.6 ms
experts 147.3 ms
routing 140.3 ms   (32 topk launches x 40 layers + one D2H per layer)
head      5.9 ms
sum     309.1 ms   (measured chunk 421 ms; the rest is GDN/attention/rms/glue)
```

Routing was pure launch/sync overhead: replaced by `k_moe_topkT` (one 256-thread block per token, one
launch per layer, one D2H of [T][8]):

```
prefill 5 ids -> 11751 (top5 identical)      bit-equal preserved
prefill 256 tokens: 76.0 -> 110.0 tok/s (290.82 ms/chunk)
```

Next by the same profile: **experts, 147 ms**. `gate_upT`/`downT` use one warp per (pair, row), so a
slot's weight row is re-read once per pair (up to 32x). Rewriting them as one warp per (slot, row) that
loops the slot's contiguous pair range cuts that traffic and the warp count ~8x; expected ~147 -> ~25 ms,
i.e. ~200 tok/s. Then dense (15.6) and head (5.9) are the floor.
## Expert split, and one rejected change

```
experts 142.5 ms  (gate_up 46.0  q8 2.0  down 70.9  combine 23.5)
```

`downT` is the biggest: 524k single-warp blocks of 524k (np*K) each doing 128 sdot4 - block-scheduling
bound, not arithmetic. Tried 8 warps per block (same per-warp code, 8x fewer blocks): **slower**
(prefill 110.0 -> 103.2 tok/s), so it was reverted. The next form is slot-major: one warp per
(slot, row) looping the slot's contiguous pair range, and `combineT` widened from 8 blocks to T*K/256
(it currently runs 8 blocks for the whole GPU - 23.5 ms).
Current best prefill stays 110.0 tok/s (290.82 ms/chunk), verified at 11751.
## Prefill: routing moved onto the device (no per-layer D2H), 110.0 -> 153.9 tok/s

The per-layer `cp.asnumpy(idx/wt)` + Python pair sort forced 40 device syncs per chunk and was the
`other ~110 ms`. Replaced by `k_moe_route` (one launch, one 256-thread block): histogram the resident
slots, prefix-sum, stable scatter to (slot, token, weight) sorted by slot. Ascending slot order is
exactly what the host sort produced, and within a slot a token appears at most once, so combineT's
per-token fma order is unchanged:

```
prefill 5 ids -> last row argmax 11751  top5 [11751, 264, 271, 198, 279]   (bit-identical)
prefill 256 tokens in 32-token chunks: 153.9 tok/s (207.99 ms/chunk)       (was 110.0 / 290.82 ms)
```

`combineT` also widened to one thread per (token, row) (T*K outputs, was K threads looping T): 8.6 ms
per 40 layers instead of 23.5, same p-order fma per element.

### Rejected: one lane per (pair, row) expert kernels

Tried `k_moe_gate_upS`/`k_moe_downS` (lane sums the whole row serially, 4 pairs x 8 rows per warp,
weights shared across a slot's pairs). Exact against the warp form (gate 2.7e-7, down 9.5e-8) but
**much slower**, because a lane's chained block loop is latency-bound with no cross-lane parallelism:

```
                    old (warp per pair,row)   new (lane per pair,row)
concentrated 8 slots      110.6 ms                 143.6 ms      (40 layers, gate+down)
spread 200 slots          123.7 ms                 680.3 ms
```

Reverted to the warp-per-(pair,row) kernels. The lesson is recorded in the plan: on this GPU the
lane-per-block form wins; expert time is now weight-traffic bound (spread 200 slots: 124 ms of which
~50 ms is the unavoidable 19.4 GB/chunk at 384 GB/s), so the next lever is a larger chunk (weight
reuse across more tokens), not a different per-row mapping.
## Prefill: 153.9 -> 177.9 tok/s (bit-identical), and the type-aware row bytes fix

### down: two pairs per half-warp (exact)

The 512-wide down matrix has 16 blocks per row - half a warp - so half the lanes were idle. `k_moe_downT16`
puts two pairs in one warp (lanes 0-15 one pair, 16-31 the other), each half doing the same block chain
and a width-16 tree; the full-warp tree added exact zeros in the upper half, so the arithmetic is
unchanged. Measured against the single-pair kernel on real weights:

```
                    single pair       2 pairs/warp
concentrated 8 slots   115.1 ms  ->   81.5 ms     (40 layers, gate+down)
spread 200 slots       130.6 ms  ->   91.7 ms
                     gate rel 0.000e+00, down rel 0.000e+00   (bit-identical)
```

### gate_up row bytes were K-quant only

`k_moe_gate_upT` computed the row stride from the K-quant block size, so MXFP4 (39) and Q8_0 (8) experts
read the wrong offsets - Qwen3.5's prefill produced flat logits. Now uses `moe_rb(ty, K)` (identical
numbers for 12/13/14).

### Verified after both changes

```
Ornith-35B  Q4_K/Q5_K    5 ids -> 11751, top5 [11751, 264, 271, 198, 279]   256 tok: 176.9 tok/s
Qwen3.5-35B MXFP4        5 ids -> 11751, top5 [11751, 264, 198, 1076, 7172]  32 tok: 106.7 tok/s
Tiel-35B    Q5_K         5 ids -> 11751, top5 [11751, 264, 271, 279, 198]    32 tok: 152.0 tok/s
```

### Rejected: four rows per warp

`k_moe_gate_upT4`/`k_moe_downT4` (4 rows of one pair per warp, exact at rel 0) were slower - 163.5 vs
123.7 ms spread, 118.3 vs 110.6 concentrated. With 32-thread workgroups the CU hosts at most ~16 of them,
so fewer and longer warps lower occupancy instead of raising it. Removed; the single-pair form stands.

### Stage profile (32-token chunk, Ornith, 183 resident)

```
dense    14.8 ms      experts 124.9 (gate_up 47.5, down 75.1 -> 53 after the half-warp change,
                                        q8 0.3, combine 2.0)
routing   2.5         norms     6.3      head 4.4
gdn      14.0 (24 layers)   attn 0.9 (16 layers)   unattributed launches ~40
```
Expert time is weight-traffic bound: 183 slots x 1.9 MB x 40 layers = 13.9 GB per chunk is 36 ms at
384 GB/s; the remaining lever is a larger chunk (same slot weights serving more tokens), since at T=32
each chunk re-reads everything.
## First 4K prompt read, and the two walls it exposes

The prefill driver now takes any chunk size (`KINDI_PREFILL_T`) and pads the read to exactly N tokens.

```
4096 tokens, Ornith-35B, 8 GB resident:
  T=32   145.7 tok/s   219.64 ms/chunk
  T=64   152.5 tok/s   419.55 ms/chunk
  T=128  153.4 tok/s   834.21 ms/chunk     <- best 4K number so far
5-id check at every chunk size: 11751, top5 [11751, 264, 271, 198, 279]
```

The 4K read is *slower per token* than the 256-token read (175.8 tok/s) because attention grows with the
prefix. Measured on an empty cache (`k_moe_attnT`, 10 layers):

```
T= 32 pos0=   0    0.7 ms      T= 32 pos0=4096   79.7 ms
T=128 pos0=   0    4.3 ms      T=128 pos0=4096  266.1 ms
```

At pos=4096 the chunk decomposes as: experts ~94 ms, **attention ~80 ms**, dense 15, gdn 14, norms 6,
head 4.4, routing 2.5 = ~216 ms, matching the measured 219.6. Attention moves ~5.4 GMAC per chunk in
80 ms (0.07 TMAC/s, 20x below the dense GEMM's 1.34): the kernel is one block per (head, token) with a
block-wide reduction per key, so the next optimisation is a tiled flash-style attention over KV chunks.

## Rejected with numbers: slot-major (gemm8c-form) expert kernels

Implemented exactly as planned (`k_moe_gate_upX`/`k_moe_downX`: 8 rows of one slot x 4 of its pairs per
warp, lane per (row,pair), full-row dot per lane, pair groups from `SSTART`/`SLEN`), verified correct
(5 ids -> 11751; gate rel 2.8e-7, down rel 0), and measured against the per-pair kernels at four sizes:

```
                 gate (10 layers)        down (10 layers)
np= 256  1.4/slot   pair 12.0   slot 40.2    pair 11.4   slot 50.1 ms
np= 512  2.8/slot   pair 22.8   slot 42.5    pair 21.3   slot 50.4
np=1024  5.6/slot   pair 44.2   slot 86.4    pair 40.3   slot 107.5
np=2048 11.2/slot   pair 87.5   slot 169.0   pair 78.4   slot 163.1
```

Slot-major loses everywhere: 3.4x at 1.4 pairs/slot and still 2x at 11.2 pairs/slot, even though the
per-warp arithmetic is identical. The dynamic pair-group loop indexes `acc[8]` at runtime, which lands in
scratch memory, and the 1.4x lane waste never repays it. Removed from the source; the per-pair
`gate_upT`/`downT16` kernels stand. Full-engine confirmation at T=128: 178.9 tok/s (per-pair) vs
112.0 (slot-major).

The per-pair expert cost is ~2.3 ms/layer (94 ms of a 32-token chunk) and scales linearly with np - it is
issue-bound on the quantised block decode, not on weight traffic, which is why larger chunks give only a
few percent.
## Tiled attention: 2.7x faster at 4K, and a latent shared-memory overflow fixed

`k_moe_attnT2` replaces the per-key block-wide reduction with one warp per key (lane holds hd/32 dims),
scores land in shared for a block-wide softmax, and the KV rows of the chunk are written by their own
launch (`k_moe_attnKV`) so no block ever reads a row another block is writing.

Verified against the per-token kernel (per-token = oracle, cache identical, K/V rows written by both):

```
pos0=   0 T=  2/8/32/128   O rel 5e-8 .. 1.8e-7    K rel 1e-8    V rel 0
pos0=3968 T=  2/8/32/128   O rel 1.4e-6           K rel 1e-8    V rel 0
```

(the 1.4e-6 at long pos is the different summation order of a 4096-term softmax, not an error)

Timing, 10 layers, T=32:

```
pos0=   0   old 0.6 ms   tiled 0.7 ms      (launch bound)
pos0=2048   old 50.6 ms  tiled 18.1 ms
pos0=4064   old 99.3 ms  tiled 36.6 ms
```

### The bug this uncovered

`k_moe_attn` (per-token decode) had `__shared__ float sc[512]` and `k_moe_attnT` had `sc[1024]`: every
decode beyond position 512, and every prefill chunk beyond 1024, wrote past the score array into other
shared memory. Both are now sized to the engine's 4096 context. The first "tiled attention is wrong at
pos 4096" result was this: the oracle was the broken one, not the new kernel.

### Engine result

```
4096 tokens, Ornith-35B:  T=32  161.4 tok/s (198.30 ms/chunk)   was 145.7
                          T=128 166.7 tok/s (767.81 ms/chunk)   was 153.4
                          256 tokens: 175.5 tok/s                (no regression)
5-id check at every size: 11751, top5 [11751, 264, 271, 198, 279]
```

### Next limit, measured

Attention is now 36.6 ms of the 198 ms chunk. Per (head, token) block the kernel reads the whole K and V
range (8 MB at pos=4096), and with nh/nkv = 8 heads sharing a KV head that is ~20 GB per 10 layers - L2
bandwidth bound (625 GB/s -> ~32 ms), which is exactly what is measured. The fix is 4 query tokens per
block with a warp per key and an online softmax: K and V then serve four queries, cutting that traffic 4x
(estimated 36.6 -> ~10 ms per 10 layers). Shared memory is not a constraint in that form (no full score
array needed).
## Rejected: four queries per block with an online softmax

`k_moe_attnT4` (one warp per key in 8-key tiles, running max/sum/accumulator in registers, K and V each
read once for four query tokens) was implemented and verified against the per-token kernel
(pos 0 and 3968, T=2..128: O rel 2e-6, K 1e-8, V 0), then timed at T=32:

```
pos0=   0   tiled(t2) 0.6 ms   t4 0.8 ms
pos0=2048   tiled    18.2 ms   t4 25.9 ms
pos0=4064   tiled    36.6 ms   t4 52.2 ms
```

It is 1.4x slower despite reading K/V four times less. Reason: the eight heads of a KV group already
share the same cache rows through L2, so the per-token form is not bandwidth bound; the limit is
instruction issue and parallelism, and t4 trades 4x the blocks for 4x the per-block serial work plus two
barriers per 8-key tile. Removed.

Conclusion recorded: `attnT2` (one warp per key, one block per (head, token)) is within ~2x of the
instruction limit at ~2.6 ms per layer for a 32-token chunk at pos 4096, and attention is no longer the
first-order cost (36.6 ms of a 198 ms chunk).
## attnT2: accumulator split rejected

Splitting the key dot into two chains (score) and the value sum into four accumulators (V pass) to shorten
the dependency chains: verified correct (O rel 1.5e-6) but slower - 39.2 vs 36.6 ms at pos 4064, T=32.
Reverted. The kernel stays as committed in `f072e4d`; at ~2.6 ms per layer for a 32-token chunk at a 4K
prefix, attention is now 18% of the chunk and the remaining costs are the expert block decode (~94 ms)
and ~25 ms of per-chunk launch/Python overhead.
## Expert block decode vectorised: 124.9 -> 74.8 ms, and it lifts decode too

Two changes in `moe_block_acc`, both arithmetic-identical:

1. **Q4_K/Q5_K nibble unpack as word operations.** The old code assembled each 4-value word from
   four separate byte loads (`qs[k] >> 4` etc., or 32 byte loads per 32-value block). Now:
   `lo4 = (wd >> 4) & 0x0F0F0F0F` or `wd & 0x0F0F0F0F` from one 32-bit load, and for Q5_K the high bits
   from one load: `((hb >> j) & 0x01010101) << 4`. Checked exhaustively in numpy (4000 random blocks x
   8 lanes: exact for every lane).
2. **Activations hoisted.** Every type branch read the 32 quantized activations as eight 32-bit loads;
   now two aligned `uint4` loads at the top of the block and the eight words come from registers.

```
experts  124.9 -> 74.8 ms   (gate_up 47.5 -> 37.1, down 75.1 -> 35.4, q8 0.3, combine 2.0)
dense     14.8      routing 2.5     norms 6.2     head 4.4     gdn 14.0 (24 layers)   attn 0.9 (16)
```

### Prefill, all verified at 11751

```
4096 tokens   T=32  161.4 -> 177.7 tok/s
4096 tokens   T=128 166.6 -> 182.5 tok/s
256 tokens    T=32  175.5 -> 194.4 tok/s
Qwen3.5 32 tok (MXFP4 experts)  102.8 tok/s, still 11751
Tiel    32 tok (Q5_K + down=8)  152.0 -> 178.8 tok/s, still 11751
```

### Decode (moe_row_dot uses the same block function)

```
Ornith  58.67 -> 60.20 tok/s
Qwen3.5 68.54 -> 73.83 tok/s
Tiel    57.93 -> 59.89 tok/s
all three: first token 11751, next 13 (reference sequence unchanged)
```

The decode kernels call `moe_row_dot`, which now runs the same vectorised block decode, so the gain
applies there as well - and the reference tokens prove the bit identities did not change any result.
## Chunk graph: implemented, measured, neutral on the batched path and harmful with per-row dense

The chunk loop is now position-independent: `k_moe_attnKV`/`k_moe_attnT2` read the position from a device
scalar (the decode kernel already did), the embedding upload and the logits read are outside the kernels,
and `chunk_dev(n)` is pure device work, so it captures as one HIP graph per chunk size.

```
Ornith 4K, T=128:  eager 182.2 tok/s   graph 182.7 tok/s
Ornith 256 tokens: eager 192.2 tok/s   graph 192.7 tok/s
Qwen3.5 32 tokens: eager 101.2 tok/s   graph  65.5 tok/s     <- graph is 1.5x SLOWER
```

Replay is numerically identical: 5-id check through the graph -> 11751 (top5 unchanged), and the 4K read
ends on the same last-chunk argmax (6481) graph or eager, at T=32/64/128.

Why it does not help: Python's ~13 ms of launch work per chunk is already issued while the GPU is busy
for 166-700 ms, so the host is hidden. Why it hurts Qwen: its dense matrices are per-row, which makes
~8000 graph nodes per chunk and node dispatch costs ~21 us on this driver. Default is therefore off
(`KINDI_PREFILL_GRAPH=1` to enable), with an automatic refusal when any dense matrix is per-row.

### A timing bug this uncovered

The read loop never waited for the *last* chunk, so earlier numbers counted 127 of 128 (or 7 of 8) chunks:

```
256 tokens, T=32:  218.4 -> 192.2 tok/s   (the 218 was 7/8 of the work)
4K, T=32:          182.2 -> 177.3 tok/s
4K, T=64:          187.9 -> 183.5 tok/s
4K, T=128:         189.1 -> 182.5 tok/s
```

All four now end with `deviceSynchronize` and read the last chunk's logits back (argmax 6481 at 4K, the
same for every chunk size - an extra invariant across the two chunkings).

### Consequence for the budget

The "~27 ms/chunk of Python/launch overhead" was not on the critical path: the chunk's time is device
work. At 4K/T=32 (180.5 ms) that is attention 36.6 ms (measured), dense 14.8, gdn 14.0, norms 6.2, head
4.4, routing 2.5, and the routed experts + their traffic the rest (~100 ms; the 74.8 ms stage number was
measured on one layer's 183 slots with gate=up, so it is a lower bound). Experts and attention remain the
two walls.
## The real expert share inside the engine: 75 ms of a 180.5 ms chunk

Timing probe (`KINDI_NOEXP=1` runs the chunk with the routed experts skipped, shared expert intact):

```
4K, T=32:   with experts 180.50 ms/chunk (177.3 tok/s)
            without        105.45 ms/chunk (303.5 tok/s)
            experts         75.05 ms        <- matches the 74.8 ms stage figure exactly
```

So the 4K/T=32 chunk is: routed experts 75.0, attention 36.6, everything else (dense, GDN, norms, head,
routing, glue) 68.9 ms. Experts remain the single largest item, and the stage profiler was not
underestimating as I suspected in the previous entry - it is the real cost.
## Rejected: same-slot pair grouping for gate/up (bit-identical, still slower)

`k_moe_gate_upT2` paired the pairs that share a slot (router emits PMATE, the group head decodes each
weight block once and dots it with both tokens, both tree reductions unchanged so the results are
bit-identical) and `k_moe_route` emitted the mate map. Verified rel 0.000e+00 at both sizes, and timed:

```
T= 32 np= 256 avg/slot 1.4 singles 88 | per-pair  9.3 ms   paired 10.1 ms
T=128 np=1024 avg/slot 5.6 singles 92 | per-pair 36.2 ms   paired 39.2 ms
```

Slower at both, and at 5.6 pairs/slot the row traffic should have halved. Conclusion: these kernels are
not weight-traffic bound - a layer's resident set (183 x 0.6 MB) is largely served from L2 across pairs -
they are bound by per-warp instructions and block dispatch. Pairing halves the warps but each warp then
does twice the row-dots, so neither term moves, while the early-exit blocks still cost a launch. This is
the same wall that defeated the slot-major (gemm8c-form) kernel and the 4-rows-per-warp kernel; three
different groupings, all measured, all slower. The current warp-per-(pair,row) form stands.

What would actually move it is fewer *row-dots* for the same output (arithmetic dedup across tokens),
which changes the summation order and has only ever paid off when a whole tile of tokens is processed per
decoded block - and that form needs a fixed-size accumulator tile (the dynamic one spilled to scratch).
That remains a bigger kernel project than a pairing change.
## Inkling CPU engine now builds and runs on Windows; the remaining blocker is IQ1_S, not POSIX

`kindi/inkling2_cpu.c` included `<sys/mman.h>`, `<sched.h>` and friends unconditionally. It now includes
`windows_port.h` on `_WIN32` (which supplies mmap/munmap/madvise/pread, affinity and the futex), and
`windows_port.h` gained `posix_memalign` (MinGW's msvcrt has no export; the only caller, `huge_alloc`,
allocates the persistent model/pool buffers that are never freed).

```
gcc -O3 -std=gnu11 -march=native -Wall -Wextra -Ikindi -shared kindi/inkling2_cpu.c  -> builds (0.2 MB DLL)
ctypes.CDLL(dll)                                                                    -> loads
ik_state_bytes() -> 3833856     ik_reset() -> ok
```

So the POSIX dependency is gone. What still stops an Inkling run is model support, not the port:

- `Inkling-2-Mini-UD-Q2_K_XL.gguf` and `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` both contain **type 19
  (IQ1_S)**, which neither `_BLK_PARAMS` in `inkling2.py` nor the C kernels implement (the engine has
  IQ2/IQ3/SIMD paths but no IQ1).
- `dspark-Inkling-2-Mini-Q8_0.gguf` is a `dflash` architecture file (`general.architecture: dflash`), not
  `inkling2_loop`, so it belongs to the dspark engine.

Next for Inkling: add IQ1_S (256-value block, 50 bytes) to the Python block table and a C decode/dot path,
or supply an inkling2_loop GGUF whose experts are IQ2/IQ3/Q4/Q8.
## Tiel-Coder-35B-A3B-MTP-APEX runs: F16/BF16 row kernels added, oracle-verified

The blocker was two F16 tensors (`blk.0.ssm_beta.weight`, `blk.0.ssm_alpha.weight`; the rest of the file is
F32/Q8_0/Q5_K/Q6_K). Added:

- `k_moe_f16mv` / `k_moe_bf16mv`: one warp per row, fp32 activation, exact half/bfloat16 conversion
  (`h2f_bits` reused; bf16 is a 16-bit shift). Unit-checked against a float64 reference:
  `f16 rel 4.1e-7`, `bf16 rel 2.9e-7` (pure summation order).
- `moe_rb` and `hip_moe/fence.py` BLOCK now know types 1 and 30 (2 bytes per value, no blocks).
- dispatch: `dmv` in `test_token.py` and `gmv` in `test_prefill.py` route ty 1 -> f16mv, ty 30 -> bf16mv
  (ty 30 is only `blk.40`, the MTP drafter's routers - supported ahead of the drafter wiring).

### Verification

```
decode engine:  first token 11751 (reference 11751), next token 13 (reference 13)
                graph replay 15.5 ms/token -> 64.69 tok/s over the 8 GB resident set
prefill engine: 5 ids -> 11751, top5 [11751, 264, 198, 271, 279]
                32 tokens in 32-token chunks: 101.0 tok/s
CPU oracle:     kindi/qwen35moe_ref.Model.logits(5 ids, last_n=1) -> argmax 11751
                top5 [11751, 264, 198, 271, 279]  (138 s, fp32 on 12 threads)
```

The prefill top5 is identical to the oracle's, in the same order, so the F16 projection path is verified
independently of the GPU code (both tokens of the reference chain also match).

Tiel-APEX is now the fourth model decoding on the card. Its MTP layer is no longer blocked on a kernel
(BF16 routers already dispatch); what remains is the drafter wiring itself.
## Tiel-APEX MTP drafter: forward implemented and verified against the oracle

`hip_moe/test_mtp.py` runs blk.40 as a pure function (hidden state h, next token id, position) -> logits
with the existing kernels: rms, the two column halves of `nextn.eh_proj` (Q8_0, block-aligned split),
gated attention with its own KV cache (`k_moe_attn`), the block's MoE (BF16 router via `bf16mv`, Q8_0
experts through `gate_upT`/`downT`/`combineT`, BF16 shared gate), then `shared_head_norm` + the Q6_K head.

Verification against `kindi.qwen35moe_ref.Model.mtp_logits` on identical inputs:

```
random h : gpu argmax 710, oracle argmax 710, top5 identical, logits rel 1.2e-2
real   h : gpu argmax 13,  oracle argmax 13   (13 is the model's true next token after 11751)
           top5 gpu [13, 11, 318, 30, 271] / ora [13, 11, 318, 271, 198]
one draft step: 6.8-14.5 ms (head 248320 x 2048 Q6_K dominates)
```

Stage-by-stage on the real input: eh_proj 1.1e-2, after attention 1.2e-2, after MoE 9.1e-2, logits
1.1e-1. The composition is exact (`|h1+y-h2| = 3e-8`), the eight routed experts are **identical** to the
oracle's, both MoE branches match to ~1e-2, and the shared gate matches (raw -0.81982 -> sigmoid 0.30580
= oracle 0.30580). The gap is the q8 activation path (the main model's decode/prefill uses the same
quantised activations and still reproduces the reference tokens), so the *argmax* agrees in both tests.

What is left for MTP: the loop (propose K drafts, run the T=3 verify pass through the accepted-token
forward, accept/reject on the device) and the acceptance measurement.
## Drafter acceptance on a real continuation: 4/6 (67%)

The drafter runs sequentially over the oracle-generated continuation (its own KV cache advancing, exactly
as MTP will use it), each step fed the previous token's real hidden state and that token's id:

```
step 0: draft 13    true 13    HIT      step 3: draft 13    true 13    HIT
step 1: draft 198   true 198   HIT      step 4: draft 561   true 2912  miss
step 2: draft 760   true 32    miss     step 5: draft 198   true 198   HIT
acceptance 4/6 = 67%
```

That is the number MTP trades on: with K=1 draft and a 2-token verify pass a 67% acceptance is a real
speedup, and it also says the drafter's q8 activations (1e-2 per stage) are good enough - the two misses
are draft errors, not numerical noise (the oracle drafter agrees with the GPU one on every tested input).

Caveat: the hidden states here are the CPU oracle's; the engine's own h will differ by ~1e-2, so this is
an upper-bound estimate until the loop runs end-to-end inside the decode engine.
## The MTP verify chunk exposed a real GDN bug; engine-state acceptance 67%

### Bug: chunks of 1 or 2 tokens carried stale conv history

`k_moe_gdnT` updated its rolling conv history only when `T >= kw-1` (3 rows). Every 1- or 2-token chunk
therefore left `PREV` untouched, so the next chunk's first tokens convolved against the *old* rows. The
per-token decode kernel updates `PREV` every token, which is why decode was unaffected - but an MTP
verify pass is exactly a 2-3 token chunk. Fixed with the general shift (oldest slot first; the read index
is `T+u >= u`, so the in-place shift never reads what it has overwritten; `T >= kw-1` behaves as before).

Proof with a new engine-level check (`KINDI_PREFILL_T3CHECK=1`): one 3-token chunk against three
single-token steps, from a reset state, comparing *every* position's logits:

```
before:  T=3 pos 0 rel 0.000e+00 | pos 1 rel 6.6e-01 | pos 2 rel 4.6e-01   (argmax 314 vs 11, 279 vs 198)
after:   T=3 pos 0 rel 0.000e+00 | pos 1 rel 0.000e+00 | pos 2 rel 0.000e+00  (argmax identical)
5-id checks unchanged: Ornith 11751, Qwen3.5 11751, Tiel-APEX 11751
```

### Engine-state acceptance (supersedes the oracle-h estimate)

`test_token.py` now dumps the hidden state and chosen token per decode step (`KINDI_MOE_HSEQ`), and
`test_mtp.py` runs the verified drafter on those states:

```
engine tokens: 198, 760, 6511, 314, 9338, 369, 11751
step 0: draft 760   engine-next 760   HIT      step 3: draft 279   engine-next 9338  miss
step 1: draft 6511  engine-next 6511  HIT      step 4: draft 369   engine-next 369   HIT
step 2: draft 314   engine-next 314   HIT      step 5: draft 279   engine-next 11751 miss
engine-state acceptance 4/6 = 67%
```

Both eager and graph-replayed decode produce the same chain, and the bit-exact prefill chunk agrees on
the step where the CPU oracle was one rank off (760 vs 32: the engine is self-consistent). What remains
for MTP is the loop itself: K drafts, the T=3 verify chunk (now exact), state snapshot/rollback on a
rejected draft, and the end-to-end tok/s.
## MTP break-even measured: the prefill-style verify chunk cannot pay

Cost of a verify chunk in the chunked engine (Tiel-APEX, N=192 tokens, so attention is small):

```
T=3 chunk  67.29 ms / 3 tokens = 22.4 ms/token   (44.6 tok/s)
T=4 chunk  76.86 ms / 4 tokens = 19.2 ms/token   (52.0 tok/s)
T=8 chunk 116.04 ms / 8 tokens = 14.5 ms/token   (68.9 tok/s)
decode engine (verified):        15.6 ms/token   (64 tok/s)
```

A 3-token verify costs 67 ms = 4.3 decode steps, and even at 100% acceptance that is 22.4 ms/token,
worse than simply decoding. The fixed per-chunk work (~55 ms: dense weight reads, GDN, norms, head,
routing, launches) is the problem; it is amortised only from T=8 upward, where acceptance is already near
zero for a 67%-accurate drafter.

Which kills the loop as specified: it must run the verify chunk through the *decode* engine's weight-resident
graphed path, not the chunked engine. And even there the ceiling is modest, because the decode step is
weight-bound: one step streams 8 experts/layer, three tokens stream up to 24 (dedup ~1.5x with 67%
agreement) - so a batched verify costs ~2x a step at best, not 1x. With 67% acceptance that is ~13 ms/token
against the current 15.6, i.e. a ~20% gain, not 2x.

Conclusion recorded instead of building a loop that loses: MTP in this engine is worth at most ~20% and
only after porting the batched T=3 forward into the decode engine (gemm8c/attnT2/gdnT + the resident expert
set) plus GDN/KV snapshot-rollback. The drafter and the exact verify chunk are ready for it if that is
prioritised over the larger open items (122B, qwen4exp, Inkling IQ1_S, DSV4/K2 engines).
## In-engine decomposition at 4K/T=32 (omission probes) and the shared-expert anomaly

```
baseline                     183.4 ms/chunk
without routed experts       106.3   -> experts      77.1 ms
without the shared expert    158.4   -> shared exp.   25.0 ms
without the head             176.7   -> head           6.8 ms
```

The head at 6.8 ms and the experts at 77 ms match the stage profiler. The shared expert does not: its three
Q8_0 GEMMs timed in isolation at the engine's shape (512x2048, 512x2048, 2048x512, T=32) cost
0.066 + 0.050 + 0.060 = **0.18 ms per layer, i.e. ~7 ms per chunk**, while removing the whole block saves
25 ms. The block also issues silu, q8 and addgated (all O(n*fd), microseconds) - so ~18 ms is either the
per-layer small-kernel dispatch cost (6 launches x 40 layers) or a slow path inside one of those calls
(`gmv` for the F32 `sh_g` row goes through `gemmT32`, whose `acc[32]` is a dynamically indexed register
array - a candidate for a scratch-memory spill). This is the next thing to pin down; it is 10% of the
chunk.

A per-layer sync-bracketed profiler was added (`KINDI_PROF_LAYER=n`) but its first delta absorbs the
launch backlog, so only the omission probes above are trustworthy.

## MTP break-even (the reason the loop is not wired)

```
verify chunk cost (Tiel-APEX):  T=1 45.7 | T=2 57.3 | T=3 67.3 | T=4 76.9 | T=8 116.0 ms
decode engine per token:                        15.6 ms (64 tok/s)
```

A 3-token verify costs 4.3 decode steps; even at 100% acceptance that is 22.4 ms/token against 15.6. The
fixed ~34 ms/chunk (dense weight reads, GDN, norms, head, routing, launches) only amortises from T=8,
where a 67%-accurate drafter never accepts. So the loop as specified is a measured loss; it would only pay
as a batched verify inside the weight-resident decode engine, and even there the ceiling is ~20% (one step
streams 8 experts/layer, three tokens up to 24, dedup ~1.5x at 67% agreement => ~2x a step, not 1x).
Recorded rather than built. The drafter forward, its 67% engine-state acceptance and the bit-exact T=3
verify chunk are ready if that ~20% is prioritised.
## Found and fixed the 4K chunk's hidden cost: gemmT32's scratch accumulator

`k_moe_gemmT32` (the batched F32 row dot) is one warp per row with `acc[32]` indexed by a *dynamic* token
index. The compiler puts that array in scratch, so the warp sweeps `cols/32` blocks x 32 tokens of
load/fma/store, and the cost is almost independent of the row count:

```
gemmT32 rows=1   cols=2048 T=32 : 0.2377 ms
gemmT32 rows=256 cols=2048 T=32 : 0.2666 ms
```

Four F32 matrices per GDN layer go through it - `ffn_gate_inp` (router), `ffn_gate_inp_shexp` (shared
gate), `ssm_beta`, `ssm_alpha` - i.e. 80-140 calls per chunk at ~0.24 ms each. That is the ~41 ms the
omission probes could not attribute to real work (the shared-expert block's GEMMs were only 7 ms of the
25 ms it "cost"; the rest was its gate row).

`k_moe_f32mvT` replaces it: one warp per (row, token), the same lane-strided sum and warp tree as
`f32mv`, so it is **bit-identical** to calling f32mv once per token, in one launch. `gmv` now routes
every F32 product through it.

### Verified

```
Ornith 4K:  T=32  174.4 -> 224.5 tok/s (183.4 -> 142.5 ms/chunk)
            T=64  183.5 -> 239.1 tok/s
            T=128 182.5 -> 243.3 tok/s (701.5 -> 526.2 ms/chunk)   <- new best 4K read
Ornith 256 tokens: 192 -> 250.9 tok/s
Tiel UD-Q5_K 32 tokens: 178.8 -> 193.6 tok/s
5-id check on Ornith / Qwen3.5 / Tiel / Tiel-APEX: 11751 with unchanged top5
```

The decode engine is untouched (it calls `f32mv` per token, not `gmv`). The MTP break-even measured
earlier shifts with this: a 3-token chunk drops from 67.3 to ~50 ms (the fixed F32 rows were a large part
of it), still above the 3 x 15.6 ms break-even, so the conclusion on the loop stands.
## Routed experts: two more forms measured, both rejected - the per-pair kernel is the floor

The one form not yet tried (no accumulator array at all) and the exact-tree dedup form:

```
S1: 8 rows x 4 pairs per warp, one lane per (row,pair), serial full-row dot
    T=32  gate 9.4 -> 81.1 ms   down 8.9 -> 62.3 ms        (8.6x slower)
L : one warp per (slot,row), looping the slot's pairs through the exact per-pair dot (rel 0.00e+00)
    T=32   gate 9.4 -> 11.4 ms  down 8.9 -> 16.1 ms
    T=128  gate 34.9 -> 36.8 ms down 30.2 -> 50.8 ms       (serialising pairs costs more
                                                            parallelism than the shared row saves)
```

That is six expert forms measured against the same per-pair kernel (slot-major acc[8], 4 rows per warp,
lane-per-row, same-slot pairs, no-acc serial, exact-tree dedup): every one is slower, at both 1.4 and 5.6
pairs/slot. The per-pair kernel - one warp per (pair,row), one lane per 32-value block, warp tree - is the
floor for this GPU and this decode. Its 77 ms in the 4K chunk scales with np x rows and is dominated by
per-block memory latency that the restructurings do not touch; the remaining route past it is a different
execution model (a staged SGEMM over gathered pairs), not another mapping.

4K chunk after all of this: experts 77 + attention 36.6 + head 6.8 + dense/gdn/norms/routing ~20 = ~140 ms
per 32 tokens, which is what the 243.3 tok/s read measures. The chunk is at its structural floor.
## Expert kernel forms: the complete measured table

Every form was measured at np=256 (1.4 pairs/slot) and np=1024 (5.6 pairs/slot) against the same
per-pair kernel (one warp per (pair,row), one lane per 32-value block, warp tree), on layer-0 weights with
183 resident slots:

| form | T=32 | T=128 | verdict |
|---|---|---|---|
| slot-major 8 rows x 4 pairs, dynamic acc[8] | 3.4x slower | 2.0x slower | rejected |
| four rows of one pair per warp | 1.07x slower | 1.32x slower | rejected |
| one lane per (pair,row), serial full-row dot | 5-9x slower | 4.5x slower | rejected |
| same-slot paired (bit-identical) | 1.08x slower | 1.08x slower | rejected |
| no accumulator array, 8 rows x 4 pairs (S1) | 8.6x slower | 4.5x slower | rejected |
| one warp per (slot,row), exact tree dedup (L) | 1.2x / 1.8x slower | 1.05x / 1.7x slower | rejected |
| two pairs per warp, 16-lane halves (H16) | 1.00x rel 1.3e-7 | 1.00x | break-even |

Seven mappings, one winner: the per-pair warp. The halved-warp forms trade warp count against per-lane
blocks and gain exactly nothing, which says the kernel is not bounded by warps or by weight traffic but by
the per-block latency of the quantised decode - the same 40-odd byte loads per 32 values - and that cost
is identical in every mapping that keeps the same per-output block count.

So the routed experts' 77 ms in the 4K chunk is this engine's floor for the current execution model.
A meaningful step past it needs a staged SGEMM over gathered pairs (shared-memory weight tiles, one tile
serving many rows and tokens, no per-block byte-gather), which is a different kernel class rather than
another mapping of the same one.
## Staged-SGEMM experts: bit-exact, and it isolates the wall

The last idea with a plausible mechanism: 256 threads decode a row's blocks into shared memory once (the
same packed int32 words the register path builds, plus the per-block scales), then every pair of the slot
is a pure sdot4 walk of LDS with the identical correction. It came out **bit-identical** on both models
and both K-quant types (rel 0.00e+00), which also validates the decode split:

```
                    per-pair      staged      ratio
Ornith T=32 ty 12     9.5 ms      28.2 ms     0.34x
Ornith T=128          35.0 ms     38.3 ms     0.91x
Tiel   T=32 ty 13    11.8 ms      33.0 ms     0.36x
Tiel   T=128         44.1 ms      42.5 ms     1.04x
```

At 5.6 pairs/slot the staging removes 5.6x of the decode work and changes the time by -9% to +4%. That is
the decisive measurement of the cost model: **the experts are not decode-bound**, they are dot-bound - the
sdot4 chain plus its operand traffic - so amortising the byte-gather buys nothing. It also explains all
seven earlier results in one line: every mapping that kept the per-output dot count (all of them) landed
at 1.00x or worse.

Consequence: the routed experts' 77 ms is the floor for this arithmetic on this GPU. Getting past it needs
fewer MACs (expert pruning / skipping low-weight experts, or a larger chunk where 32+ tokens share an
expert), not another kernel mapping. RDNA2 has no int8 matrix path to fall back on.
## IQ1_S would not unblock Inkling; the real gap is 8 formats. Survey of every un-run model.

Type histograms read from the headers, against what each engine supports:

| file | arch | types present | supported? | what is actually missing |
|---|---|---|---|---|
| Inkling UD-Q2_K_XL | inkling2_loop | 18,19,22,23,30,39,40,42 (+dense) | no | IQ3_XXS, IQ1_S, IQ2_S, IQ4_XS, NVFP4, Q2_0 (+BF16/MXFP4) |
| Inkling GSQ-RCO-IQ3_S | inkling2_loop | 16,17,18,19,20,21,22,23,30,42 | partly | IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, Q2_0 |
| K2-Horizon 36B | k2-horizon | 0,12,14 | **yes** | a `k2-horizon` engine (arch unknown here) |
| Qwen3-Coder-53B | qwen3moe | 0,12,14 | **yes** | the engine port (arch is *simpler* than A3B) |
| Qwen4-35B | qwen4exp | 0,6,8,12,13,14,30 | no | Q5_0 (type 6) + the 4-stream engine |
| Whittle 27B | qwen4exp | 0,1,7,13,14,30 | no | Q5_1 (type 7) + the 4-stream engine |
| Ornith-122B | qwen35moe | 0,8,12,14 | **yes** | dim parameterisation + disk tier only |
| DeepSeek-V4-Flash | deepseek4-dspark | 32-tensor main shard | no | the dsv41 engine + shards |

So the Inkling line needs eight codebooks (IQ1S alone is a 2048-entry 16 KB table) - a multi-day job for
one 2B model, and it is not the best target. **Ornith-122B is the closest**: identical architecture to the
three running models, every type already supported, and its reference (`qwen35moe_ref.py`) already states
that the sectional rotary (11,11,10) takes the plain token position for text - so plain RoPE over 64 dims
is correct. Its blockers are the hardcoded dimensions (qkv 8192 -> 2*nk*dk + nv*dv, beta/alpha 32 -> nv,
fd 512 -> 1024) and the 79 GB file against 48 GB of RAM.

## New CPU reference: qwen3moe (Qwen3-Coder-53B-A3B)

`kindi/qwen3moe_ref.py`: the simplest MoE block in the repo - plain grouped-query attention with per-head
Q/K RMS norms and rotary, then softmax-router top-k MoE with no shared expert, no GDN and no attention
gate. Built on the shared `qwen4exp_ref.Weights` reader, so it decodes the same formats.

First run (fp32, 12 threads, the real 53B file):

```
prompt "def fibonacci(n):\n    " -> 12 greedy tokens -> ' fib_sequence = [0, 1]\n     for i'
H=2048 L=84 nh=32 nkv=4 hd=128 nexp=128 nused=10 fd=768, norm_topk=True
```

Coherent code out of a 53B model on the first read: the forward is right (including the router's
renormalisation convention). 20 minutes for 12 tokens - it is a verification oracle, not a fast path.
Its types (0/12/14) are all supported by the hip_moe kernels, so the card port is the simpler qwen3moe
block: attention without the gate, `ffn_norm` instead of `post_attention_norm`, no shared expert,
128 experts x top-10 at fd=768.
## A real attention bug found by the 53B: block reductions assumed eight warps

`block_sum8` always sums `red[0..7]`, but the attention kernels launch **hd threads**. For hd=256 (every
model the engine had run) that is exactly eight warps. For qwen3moe hd=128 it is four, so `red[4..7]` held
whatever shared memory contained - corrupting the q/k RMS norms *and* every attention score. That is why
the first qwen3moe layer came out 51% off while its projections matched to 0.2%.

Fix: `block_sum_w` / `block_max_w` take the warp count (`blockDim.x >> 5`); all attention kernels use them.
For 256 threads they are arithmetically identical, so the four verified models are unchanged:

```
Ornith 11751 top5 [11751,264,271,198,279] | Qwen3.5 11751 [11751,264,198,1076,7172]
Tiel   11751 [11751,264,271,279,198]      | Tiel-APEX 11751 [11751,264,198,271,279]
decode Ornith 11751 -> 13 at 59.73 tok/s; prefill 32 tok 227.9 tok/s
```

The same sweep fixed a second latent bug in the per-token attention: the *diagonal* key and value were
read from the KV cache at `pos`, a row that only the head with `h % rep == 0` writes - every other head
could read it before the write landed. Both kernels now take the diagonal from the block's own k/v
(scores and values), so no block reads a row another block may be writing. Decode and prefill re-verified
bit-identically after the change, so the race had not been biting in practice, but it was real.

## qwen3moe layer 0 on the card vs its reference

`k_moe_attn_ng` (attention without the interleaved gate, qwen3moe's layout) plus the existing kernels:

```
k rel 2.6e-3   v rel 6.3e-3   o rel 6.1e-3   attn out rel 4.0e-3
MoE out rel 3.5e-3   layer hidden rel 2.97e-3
gpu top5 [709, 1465, 621, 1107, 345] == ref top5   (identical)
```

0.3% is the integer-dot path's level (Q4_K/Q6_K experts, q8 activations); the argmax is identical, and
the rotary is the full head (128) - a 64-dim rotary test gave 3.3e-1, so `rope_dim = hd` is confirmed.

What remains for the 53B: the full 84-layer loop plus the resident expert set (~13.7 GB of experts, 8 GB
resident, 0.55 GB dense - it fits the 12 GB card), then the token check against `qwen3moe_ref`.
## Qwen3-Coder-53B-A3B runs on the card, verified against its CPU reference

`hip_moe/test_coder53.py`: the full 84-layer qwen3moe loop, token by token - RMS norm, GQA with per-head
Q/K norms and rotary (`k_moe_attn_ng`), `ffn_norm`, F32 router, top-10, Q4_K/Q6_K experts, no shared
expert, Q6_K head. The 33 GB of experts are streamed from the mmap into a 16-slot cache per layer (the
dense weights are only 0.55 GB for all 84 layers), so the whole 53B fits the 12 GB card.

```
prompt "def fibonacci(n):\n    " (5 tokens)  1.8 s/token, 3015 expert uploads
card top5  [15801, 421, 75698, 264, 42464]
ref  top5  [15801, 421, 75698, 42464, 264]     argmax identical, the same five tokens
generated 6 tokens -> ' fib_sequence = [0,'    coherent code continuation
```

That is the fifth model running on the card and the second verified against an independent CPU reference
(the first being the four qwen35moe files at 11751 -> 13).

Speed is not the story yet: 1.3-1.8 s/token because every layer's routing is copied to the host and each
miss re-uploads ~3 MB through a synchronous H2D - 3015 uploads for 5 tokens. The fixes are known and are
those the A3B engine already uses: a usage-plan resident set instead of a 16-slot round-robin (the A3B
plan reaches 90-96% of picks in 8 GB), and device-side routing (`k_moe_route`). With those, the per-token
traffic is ~1.2 GB of experts (10 per layer x 84 x 1.28 MB) plus 0.55 GB of dense, i.e. ~5 ms at DRAM
rates, so ~10-20 ms/token is the expectable range rather than 1.8 s.
### Slot allocation bug in the 53B driver (found by the slot-count sweep)

The round-robin slot allocator could evict an expert picked *earlier in the same token* when it wrapped,
silently feeding a wrong expert's weights to that pair. It showed as a different argmax at slots=32
(421 instead of 15801) while slots=16 and 48 happened to be right. The allocator now pins the slots of the
token being routed. After the fix, three cache sizes give the same, reference-matching answer:

```
slots=16  2945 uploads  top5 [15801, 75698, 421, 42464, 264]   ' fib_sequence = [0,'
slots=32  2495 uploads  same top5 / same text
slots=48  2494 uploads  same top5 / same text
```

A three-configuration consistency check is cheap and it caught a bug that a single run would have hidden.

What bounds the speed: ~2500 synchronous per-expert uploads for 8 tokens (~2.5 ms each = 6-7 s), so the
cache size barely matters - the misses are the 84 layers x up to 10 new experts each. A usage-plan resident
set (the A3B engine reaches 90-96% of picks in 8 GB) plus pinned asynchronous uploads is the fix, not a
bigger round-robin.
## Qwen3-Coder-53B gets a real decoder: usage plan + device routing, 20x faster

The round-robin slot cache was replaced with what the A3B engine already does:

1. **Calibration** (`KINDI_MODE=calib`): the router picks of a calibration run are counted per
   (layer, expert) and saved (`Usage`, same format as `kindi/qwen35moe-experts.json`).
2. **Usage plan** (`KINDI_MODE=plan`): `kindi.moe.plan` chooses each layer's resident set under the card
   budget; the set is uploaded once into contiguous slots (one pinned-sized copy per expert) and a device
   slot map is built per layer.
3. **Device routing**: `k_topk` -> `k_moe_route` on the card; the host never sees the picks, so there is
   no per-layer D2H and no upload during decode (a miss becomes slot 0 with weight 0, as in the A3B fast
   path).

```
budget   plan coverage            prompt                generation
 8 GB    16-55/layer, 98.3%       85.0 ms/token (0 uploads)   92.1 ms/token   top5 [15801,...]  text drifts
10 GB    26-128/layer, 100.0%    101.6 ms/token (0 uploads) 102.6 ms/token   top5 [15801,...]  ' fib_sequence = [0,'
```

Verification: the prompt's card top5 is `[15801, 75698, 421, 42464, 264]` (argmax 15801, the reference's
argmax) at both budgets, and at 100% coverage the continuation is **token-identical** to the fully
resident round-robin run `[15801, 23735, 284, 508, 15, 11]`. At 98.3% coverage the free-running text
drifts, which is exactly what the fast path's zero-weight misses predict - a good consistency check on
the mechanism.

Speed: 1.78 s/token -> 85-102 ms/token, a 20x gain, with zero per-layer host synchronisation. Still ~10x
above the traffic bound (3.1 GB/token of weights = 8 ms at DRAM rates): the remaining cost is the
dependent chain of ~1176 tiny kernels per token (84 layers x 14 launches), i.e. exposed per-kernel
latency, which is what a captured 84-layer graph would collapse.
### 84-layer graph and a device-only step: 102 -> 50-58 ms/token

`step_dev()` now holds the whole token (84 layers + head) with no host work at all (the embedding upload
and the logits read stay outside), so it captures as one graph:

```
no graph   prompt 69.7 ms/token   generation 60.5 ms/token
graph      prompt 58.5 ms/token   generation 49.5 ms/token    same top5, same 6 tokens, same text
```

1.78 s/token (round-robin) -> 85-102 ms (plan + device routing) -> **50-58 ms** (device-only step +
graph): about 30x in total, with the reference match re-confirmed at every stage.

The remaining gap: the token touches 3.1 GB of weights (0.55 dense + 840 expert picks x 3.06 MB), which
is 8 ms at DRAM rates; 50 ms means the 84-layer dependent chain (~0.6 ms per layer of small kernels) is
the limiter now, not launches (the graph bought 17%) and not host work (none). Wider kernels per layer
(batching the 10 pairs of a layer into fewer, larger launches) is the next lever on this model.
## Where the 53B's 49 ms/token actually goes (and two measurement traps)

The assigned change was already in place: the driver calls the prefill's batched `gate_upT`/`downT` once
per layer for all ten pairs (four launches for the whole expert stage), not one launch per pair. Verifying
the budget needed care:

- **Stage-skipping probes are invalid on an autoregressive model.** Skipping the experts changed the
  generated tokens (to 85580 repeated), which changed the routing and the expert working set; the same for
  attention (tokens 20419/2952) and the head (token 0). Their deltas are not attributable costs - the
  "head = 15 ms" that the probe suggested is really **0.91 ms**, measured on the real 151936 x 2048 Q6_K
  matrix (330 MB, 0.36 ms at DRAM, so the warp-per-row GEMV is 2.5x off, not 16x).
- **Split-K GEMV** (4 warps per row, 128-thread blocks) on that head: 1.86 ms vs 0.91 - rejected, the
  per-row form already has enough parallelism at 151936 rows.
- Sync-bracketed per-layer marks show every stage at 0.15-0.55 ms, but each mark includes the host launch
  time of its 1-4 kernels, so they bound the chain rather than decompose the device time.

What the numbers do say: with the graph the token is 49.4 ms for 84 layers = 0.59 ms/layer across ~19
kernels, and the token's weight traffic (3.1 GB) is 8 ms at DRAM rates. The cost is the *serial chain of
small kernels* - each of the per-layer ops (norm, q8, q/k/v, attention, o, norm, router, topk, route,
gate_up, q8, down, combine, add) is a separate small launch whose latency is exposed 84 times - not one hot
kernel, and not the expert batching. Fusing the per-layer small ops (rms+q8, q/k/v in one dispatch) is the
next lever for this model; the expert stage is already in its batched form.

State after the turn: 49.4 ms/token (graph), 59.1 without, prompt top5 [15801, 75698, 421, 42464, 264]
(argmax 15801 = reference), continuation [15801, 23735, 284, 508, 15, 11] -> ' fib_sequence = [0,'.
## Per-layer fusions: bit-identical, 5% eager, nothing under the graph

Two fused kernels for the 53B's per-layer small ops:

- `k_moe_rmsq8`: one block per row; the same `block_sum8` RMS reduction, then the Q8 quantisation in the
  same pass (four lanes own one 32-value block, the same amax and integer sum). Replaces rms + q8 at both
  norm sites.
- `k_moe_qkv`: one dispatch for the q, k and v projections, one warp per (matrix, row), the same
  `moe_row_dot` per output.

Both are bit-identical to the unfused path (the first cut differed by one ulp because it computed
`v*(r*W)` instead of `(v*r)*W`; the top5's 2nd/3rd swap betrayed it, and after matching the association
the top5 is exactly `[15801, 75698, 421, 42464, 264]` on both paths).

```
eager   FUSE=0 58.8 ms/token   FUSE=1 55.7 ms/token   (-5%)
graph   FUSE=0 50.0 ms/token   FUSE=1 49.4 ms/token   (noise)
```

So the fusion answer is: it removes launches, and the graph had already amortised those. That corrects
last turn's attribution - the 49 ms is **kernel execution**, not the serial launch chain: ~1176 graph
nodes at ~1.7 us is 2 ms, the token's weight traffic is 8 ms at DRAM rates, and the rest is the kernels
themselves running at 20-40% of DRAM (the same warp-per-row GEMV efficiency measured on the prefill
engine). Further fusion on this model has no upside; faster GEMV forms (which eight mappings failed to
produce on the prefill) or fewer MACs would be needed.
## The MTP verdict, now arithmetic; and the head is already at DRAM peak

After the f32mvT fix the chunk engine's cost is **flat in the chunk size**: a whole 40-layer forward costs
~43 ms whether it carries 1, 2, 3 or 4 tokens (marginal token ~0.7 ms):

```
T=1  43.36 ms/chunk      T=3  44.03 ms/chunk
T=2  43.83 ms/chunk      T=4  45.43 ms/chunk
```

That is the end of the speculative-decoding question in this engine: a 3-token verify pass costs 44 ms,
three plain decode steps cost 3 x 15.6 = 47 ms - comparable, before paying for the draft step itself
(~7 ms) and the rollback. MTP cannot win here; the 67% acceptance is real but the verify is not cheaper
per token. Recorded instead of building a loop that would be slower than plain decoding (the loop also
needs a GDN snapshot/restore, which at 63 MB is another 0.4 ms per verify).

The head was the other candidate: `mv8i` on the 35B's 248320 x 2048 Q8_0 matrix (540 MB) takes **1.53 ms**,
i.e. ~350 GB/s - already at DRAM peak, so nothing to gain. A four-rows-per-warp form was bit-equal and
0.99x (no change) and has been removed. The 53B's Q6_K head is 0.91 ms for 330 MB, the same bandwidth.

Where the 15.6 ms/token of the A3B decoder goes: the head 1.5, the expert weights ~1.6, the dense ~2.6 -
about 6 ms of DRAM traffic - and the remaining ~10 ms is the 40-layer chain of small kernels running
below DRAM rate, the same inefficiency that defeated eight expert mappings and two attention forms on the
prefill side.
## Ornith-122B layer 0 runs and verifies; the blocker was a width cap in the norm kernels

`hip_moe/test_ornith122_layer.py` runs one GDN layer of the 122B at its real dimensions - H=3072,
C = 2*nk*dk + nv*dv = 12288 (nk=16, dk=128, nv=64, dv=128), experts Fd=1024, 256 x top-8, conv kw=4 -
with all 256 of that layer's experts resident (2.1 GB) and compares against `kindi/qwen35moe_ref.py`:

```
proj qkv 2.5e-3   proj beta 4.1e-3   gdn 2.95e-3   moe 9.7e-3   layer hidden 2.87e-3
```

### The bug it exposed

`k_moe_rms` and `k_moe_rmsT` give each of 256 threads 8 consecutive values - two thousand and forty-eight
values per row. The 122B's H is 3072, so the top 1024 values of every normalised row were **never written**
(x kept whatever the buffer held). Every projection was therefore wrong for that model (qkv rel 0.22, the
tiny 64-row beta 0.31), while the 35B (H=2048) was exact, which is why it had gone unnoticed. Both kernels
now take a strided tail (`for k = 2048 + tid; k < n; k += 256`), leaving n <= 2048 **bit-identical** - the
four 35B-family models still give 11751 with unchanged top5s and Ornith still decodes 11751 -> 13 at
59.69 tok/s.

This was the prerequisite for the 122B: its kernels now handle the dims. What still stands between the
layer test and the model is capacity, not arithmetic - the dense weights alone are ~9.3 GB against a 12 GB
card, so the whole-model design is a CPU-dense (or layer-streamed) split with the expert plan decoder, and
that is the next piece of work rather than a dim parameterisation.
## Ornith-1.5-122B runs end-to-end on the card, verified against its reference

The premise that the dense had to go to the CPU was wrong: the 122B's **dense is 5.14 GB and the head
0.81 GB** (the 72.8 GB is all experts), so the whole dense fits in the 12 GB card. `hip_moe/test_ornith122.py`
keeps it resident and streams each layer's eight picks into a 16-slot ring before its MoE (every pick
computed, so the output is exact - not the plan's zero-weight fast path).

```
prompt "def fibonacci"-style ids [760, 6511, 314]
card top5 [279, 411, 9338, 264, 1587]
ref  top5 [279, 411, 9338, 264, 1587]        identical, argmax 279
4.8 / 4.1 / 3.2 s per prompt token (989 expert uploads by the third), generation ~2 s/token
dense resident in 4.3 s, free 1.8 GB
```

That is the whole 122B model, at its real dimensions (H=3072, C=12288, nv=64, Fd=1024, 48 layers, 256
experts x top-8, attention every 4th layer), matching the CPU reference exactly - the first time the model
has run at all.

### The bug in the driver this exposed

The layer setup captured `mm, base` for the gate tensor, then reassigned them for the down tensor before
storing them, so the gate and up uploads read the *down* tensor's bytes: the ring's fp16 scales came back
zero for most slots, `gate_up` returned NaN and the residual exploded to 4.5e5 at layer 0. With each
tensor keeping its own mmap/offset the layer matches the earlier layer-0 verification (|h| 1.1280 vs
1.1279) and the full model matches the reference.

Speed is upload-bound (384 picks/token x 6.1 MB = 2.3 GB, ~2-4 s). The 6.9 GB left on the card holds
~1100 experts, so a usage-plan resident set (~90% of picks) plus the existing device routing should bring
that to ~0.1 s/token; that needs a calibration pass over the 122B (about 8 minutes at the current rate).
## Ornith-122B with the plan decoder: 2 s/token -> 0.04-0.06 s/token

`test_ornith122.py` gained the same decoder the A3B engine uses: a calibration mode that counts the
router picks per (layer, expert), `kindi.moe.plan` to choose each layer's resident set under the card
budget, one contiguous upload per layer with a device slot map, and `k_moe_route` on the card so the host
never sees the picks.

```
plan: 16 to 89 of 256 experts per layer on the card (100.0% of the measured picks)
resident: 1045 experts, 6.39 GB, uploaded in 5.9 s, free 0.0 GB
prompt 3 tokens: 0.05 s/token, 0 uploads      (ring: 1.4-2.0 s/token)
generation:      0.04-0.06 s/token            = 20-25 tok/s
card top5 [279, 411, 9338, 1587, 264]
ref  top5 [279, 411, 9338, 264, 1587]         same five tokens, argmax 279 both
```

A 35x cut, and the 122B is now the fastest large model in the repo. The 4th/5th swap versus the reference
is a one-ulp difference from the device router's pair ordering (the counting sort orders pairs by slot,
the ring path passed them in pick order, so `combineT` sums them in a different order); the set and the
argmax are identical, and the 6.39 GB plan leaves the card almost full, so a 5.5 GB budget is the safer
operating point.

### What this closes

The 122B is no longer "runs but only at 2-5 s/token": it runs at usable speed with a verified reference
match, on 48 layers, H=3072, C=12288, nv=64, Fd=1024, 256 experts x top-8, attention every 4th layer.

Remaining for this model: a longer calibration (the trace is the 3-token prompt, so the plan covers the
prompt exactly but generation may miss - the misses are zero-weighted, which is why the free-running text
diverges from time to time), and then it is a matter of budget: 16-89 experts/layer is 100% of these picks
but only ~8% of the 12,544 experts, so a deeper trace and a 6.5 GB set would lift the hit rate for long
generation.
## Qwen4-35B-A3B (qwen4exp, the Flash-Next preview) runs on the card: 0.06 s/token, exact vs its reference

A new architecture family, not a qwen35moe variant: `hc = 4` residual streams of H, gated
"hyper-connection" mixers, Gated DeltaNet with a `sigmoid(z)` output gate on three of four layers,
full gated attention (q and its gate interleaved per head) every fourth, one PLE n-gram layer, and
256 experts x top-8 + a gated shared expert with 512-wide experts. `kindi/qwen4exp_gpu.py` is the
original engine and it is NVRTC/PTX only, so this is a fresh native-HIP driver, `hip_moe/test_qwen4.py`.

```
H=2048 L=40 hc=4 | nh=16 nkv=2 hd=256 rdim=64 | nk=16 dk=128 nv=32 dv=128 C=8192 | 256x8 fd=512
dense + head 1.4 GB resident (experts 24.2 GB, PLE table 14 GB read row-wise from the file)
card top5 [279, 264, 411, 9338, 864]  =  ref top5, in order
generation 279 3516 4042 369           =  ref generate() from the streaming state
plan: 31 to 256 of 256 experts/layer resident (4241 experts, 9.76 GB) -> 0.058-0.062 s/token (16-17 tok/s)
ring mode (every pick streamed): 0.5-0.9 s/token
```

The per-layer streams match the reference's taps to 6e-3 at layer 0 growing to ~1.2e-2 by layer 39
(fp32 reference vs int8-quantized integer dots), which is the same noise floor as the 122B.

### Four bugs this uncovered

- **`Q5_0`/`Q5_1` were missing from the decode table** (types 6/7): Qwen4's entire 14 GB PLE table is
  the one Q5_0 tensor and Whittle's `hc_*_up` matrices are 81 Q5_1 tensors. Both now decode and both
  are consumed by `moe_block_acc` as integer dots (`q5-16` fits int8; Q5_1 adds `m*sum(x)`), verified
  against hand-built blocks at 4e-5.
- **The oracle's `block_count` counts the MTP head** for this conversion (41 blocks, `blk.40` the
  nextn head): `qwen4exp_ref` crashed on `blk.40.ssm_norm.weight`. The stack now ends before the block
  that carries `nextn.eh_proj`, which also makes `mtp_logits`'s `blk.%d % L` index right (the head).
- **The mixer's write gate missed the reference's `/ hc`**: `wr = 2 sigmoid(inj/hc)`, not
  `2 sigmoid(inj)`. The wrong scale saturated three of four gates to 0 and zeroed the residual
  injection (layer 0's output norm equalled its input to 7 digits).
- **The PLE conv's taps are dilated lags 0/3/6/9**, not the four consecutive oldest rows: the
  reference's `cat([prev, cur])` with dilation 3 reads window rows 0, 3, 6 and the current row. The
  bug survived the `top5` check (the PLE contributes ~2.5 of a 7.3-norm stream) and showed only as a
  0.47 relative error on the layer-1 tap.

New HIP kernels: `k_moe_hc_mix` / `k_moe_hc_wr` / `k_moe_hc_write` (the gated residual mixers),
`k_moe_silu_scale`, `k_moe_ple_gate` / `k_moe_sig_bcast` / `k_moe_ple_conv` / `k_moe_ple_push`,
and `gsig` on `k_moe_gdnT` (sigmoid vs SiLU output gate). Q5_0/Q5_1 joined `fence.BLOCK`.

### Where the 60 ms goes

Dense is 45 MB/layer and the 8 routed experts 18 MB: about 2.6 GB/token, i.e. ~9 ms at the card's
measured 300 GB/s. The other ~50 ms is ~800 launches per token at 60-75 us each (WDDM), so the next
step is the per-token CUDA graph the A3B engine already uses (static buffers, device router, PLE rows
and the embedding row copied into fixed staging buffers before the replay).
## qwen4exp at 52 tok/s: the per-token graph, and Whittle runs on the same engine

The eager driver was launch-bound: ~800 launches/token at 60-75 us each on WDDM against a ~9 ms
memory floor. The body is now captured once per PLE history role (`pp[0]` / `pp[1]`, since the push
alternates buffers) with `cp.cuda.Stream.begin_capture` and replayed with `cudaGraphLaunch`, exactly
as the A3B engine has done since 0.9. The tensors that change per token are copied into static
buffers before the replay: the embedding row, the 16 PLE table rows, `posd`.

```
Qwen4-35B-A3B   eager 0.060 s/token -> graph 0.0190 s/token   (52.6 tok/s), 0 uploads
                generation 279 3516 4042 369 6312 11 (same as eager and as the reference)
Whittle-27B     eager 0.0207 s/token (graph, plan)              (45-48 tok/s)
                generation 279 3046 11 = the reference's exact three tokens
                top5 [279, 411, 46157, 73990, 29822] vs ref [279, 411, 29822, 46157, 24471]
                (ring mode's set was the reference's five, reordered)
```

Both need only the metadata-driven driver: Whittle differs in `low_rank` 320 (not 256), 180 experts,
`ple.heads_per_ngram` 4, and its types are Q5_K/Q6_K/Q5_1/F16 - all of which the engine reads at their
own type. `lr` is now taken from `hc_attn_down`'s row count instead of being hard-coded.

`KINDI_MODE=plan KINDI_GRAPH=1 KINDI_USAGE=...` is the fast path; the usage file comes from
`KINDI_MODE=calib` over the prompt plus 12 generated tokens. Captures are 0.1 s; replays advance the
position through `posd` and the PLE history through the two captured graphs.
## k_moe_topk was one thread: 65 us per call, 2.6 ms of every token

The router's softmax+top-K ran entirely in thread 0 of a 256-thread block: 256 `__expf` calls and 8
scans of all 256 values, serial. Measured inside a captured graph it is **64.8 us per call**, which is
2.6 ms of a 40-layer token - more than the routed experts' own 3.5 ms. `k_moe_topk_par` does the eight
picks as block-wide maxima and keeps the serial kernel's arithmetic exactly: the softmax denominator is
summed sequentially by thread 0 (256 adds), every value is divided by it, and the weights are
normalised by the picks' own sum. Ties resolve to the lowest index, as the serial `s[i] > bv` scan did.

```
equivalence  200 random cases (n = 256/180, ties, scaled logits): 0 mismatches, idx and weights bit-equal
timing       64.76 us -> 9.05 us per call (7.2x)
```

End to end, same tokens everywhere:

| engine | before | after |
|---|---|---|
| Qwen4-35B (plan+graph) | 19.0 ms | 17.5 ms (57 tok/s) |
| Ornith-35B A3B (graph, 11751 -> 13) | 16.6 ms, 60.20 tok/s | 15.9 ms, **62.89 tok/s** |
| Ornith-122B (plan) | 0.04-0.06 s | 0.04-0.06 s, top5 unchanged |

The wrapper (`Kernels.topk`) picks the block-wide kernel for n <= 256 and K <= 32 and keeps the serial
one as the fallback; `topkT` (the prefill form) is untouched.
### Where a qwen4 token's 17 ms goes (measured, and what is left)

Probes (`KINDI_NOEXP`, `KINDI_NOSH`, `KINDI_NOMOE`, graph path, 40 layers) at 18.9 ms before the topk
fix: routed experts 3.5 ms (736 MB => 210 GB/s), shared expert 1.5 ms (132 MB => 88 GB/s), the router
block 2.9 ms (of which the serial topk was 2.6), the mixers + attention/GDN 11.0 ms (1.8 GB => 164 GB/s),
plus ~2.5 ms of head, PLE and prep. After the topk fix the same token is 17.5 ms; the mixer fusion below
takes it to 17.1 (57 tok/s).

Inside a captured graph a launch costs ~0.5 us, so the remaining time is *kernel* time, and every kernel
is memory-bound at 90-210 GB/s against the card's measured 278-300 GB/s. The cause is the size of the
individual matrices: the mixer's low-rank pair is 2.2 MB, the shared expert 1.05 MB, `ssm_beta/alpha`
64 KB - each is a short burst whose ramp is a large fraction of its run. The next real step is fusing
more of a layer into one launch (the whole mixer is now 2 launches instead of 7); the 8192- and
12288-row matrices are already at 210 GB/s, so there is no win left in their kernels themselves.

### The mixer chain: 5 launches -> 2, bit-identical

`k_moe_rmsq8g` does the hc grouped RMS norms (one block per stream, `k_moe_rms`'s own 8-strided
partition and sum order) and the per-32 q8 quantisation of its output in one launch; `k_moe_silu_q8`
does the `silu(v/hc)` and the q8 of the low-rank output in one. Qwen4 17.5 -> 17.1 ms, Whittle
20.7 -> 19.2 ms, tokens and top5 unchanged - including the pos-1 argmax (3177), which a first version
with a different per-thread partition of the RMS sum changed, showing the fusion is exact only when the
partition is reproduced.
## Inkling-2-Mini loads and runs: the shipped files carry 15 GGML formats

The ported engine knew F32/Q4_0/Q8_0/Q5_K/BF16/NVFP4 and its own repacked IQ2 forms. Both shipped
conversions are in the GGUF's *own* formats (the IQ3_S file: Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS,
IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, BF16, Q2_0; the UD-Q2_K_XL file adds MXFP4 and NVFP4),
so `Spec` raised on the unknown expert type and the loader sized the experts wrong.

### The decoder: `kindi/inkling2_deq.h` (one row of any type -> fp32)

`ikdeq_row(ty, src, y, cols)` implements every one of those formats from llama.cpp's own semantics,
with the codebooks in `kindi/inkling2_grids.h` **generated from the installed gguf package**
(`tools/gen_ik_inkling_grids.py`; 2048 x 8 IQ1_S, 512 x 4 IQ3_S/IQ2_S/..., the 128 ksigns, IQ4_NL
levels) so the C and the reference share one source of truth.

`hip_moe/test_ik_formats.py` decodes **real rows of real tensors out of the file** with the C decoder
(`tools/ik_deq_test.c`) and with `gguf.quants.dequantize` and compares every value:

```
Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf: all 15 types  max|d| 0.000e+00  (bit-exact)
Inkling-2-Mini-UD-Q2_K_XL.gguf   : all 15 types  max|d| 0.000e+00  (MXFP4, NVFP4 included)
```

### Engine wiring

- dense GEMV: a generic branch that decodes each row of a 4-row group **once** and dots it with the
  q8 activation per 32-value block (the specialised Q8_0/Q4_0/F32 paths are unchanged);
- expert gate/up and down: generic branches that decode a row once per expert and dot it with every
  token that picked that expert (`uniq_n` experts only - the router's selection is the work list);
- the per-expert `.scale` tensors the UD files carry are applied in those branches (the IQ3_S file has
  none, so it is unaffected);
- `token_embd` is decoded by **its own type** (BF16 here, IQ4_XS in the UD file) instead of assuming Q8_0;
- block geometry (`_BLK_PARAMS`, `wrap_mat`, the expert byte sizes) now comes from the real type.

### Four bugs this shook out

1. `rem` is the rows *remaining in the op*, not the 4-row group: the first generic dense loop decoded up
   to 3072 rows into a 4-row buffer (the access violation that first looked like a hang).
2. 64 KB stack scratch per worker exceeded Windows' stack guard page: a single-threaded run crashed,
   the 12-thread pool lost a worker and waited forever. The scratch is now per-thread heap
   (`mg_deq`, allocated with the pool).
3. `token_embd` was read as Q8_0 blocks regardless of type - with BF16 weights every token started
   from garbage bytes (the "all spaces" generation).
4. The UD file's per-expert `.scale` tensors were ignored outside the NVFP4 path: the model produced
   mixed-script noise until they were applied.

### Result

```
Inkling-2-Mini-GSQ-RCO-IQ3_S (11.4 GB): prefill 0.39 s/token, decode ~0.9 s/token
Inkling-2-Mini-UD-Q2_K_XL   ( 9.1 GB): prefill 0.27 s/token, decode ~0.9 s/token
both, chat template "What is the capital of France?":
  '<|message_model|><|content_thinking|>The user asks a simple factual ...'
```

Both quantizations produce the same continuation from the same prompt, which is the cross-check that
the decoders are right: two different sets of types agree. The model wants to think first even with
`enable_thinking=False` (it emits `<|content_thinking|>` itself), so the CLI's template handling is the
next small item there.

Speed is the open end: the raw formats run through a scalar decode-and-dot (0.9 s/token on 12 threads
against 48 layer-evaluations a token). The fast route is the one the engine was built for: an int8
decomposition of the grid formats for the expert kernels, or a repack of the experts to NVFP4/IQ2 for
the GPU path (which streams only the usage plan's hot experts to the card).
## Inkling speed: the CPU ceiling, and what the community numbers say

The ported engine's CPU path decodes the shipped files' vendor formats in a scalar loop. Measured on
this box (Ryzen, 6 cores/12 threads), one token is 48 layer applications x 8 experts = ~3 G active
weight values, and at ~275 M values/s per thread that is 0.9 s.

Community decode numbers for this model (awesome-inkling), same 26.4B/3.4B-active architecture:

| hardware | engine | decode |
|---|---|---|
| RX 7900 XTX (RDNA3, ROCm/Windows) | patched llama.cpp | 59-60 tok/s |
| Strix Halo iGPU (RDNA3.5) | Gufo HIP | 45 tok/s |
| RTX 5060 Ti 8 GB | inkling-8gb (llama.cpp) | 21 tok/s |
| 2x RTX 3060 | llama.cpp | 30 tok/s |
| **this box, CPU only** | this engine | **0.69 s/token = 1.5 tok/s** |

The CPU is running the wrong engine: the 6700 XT is idle because the Inkling GPU path in this tree
(`inkling2_gpu.cu` + `inkling2_gpu.py`) is a CUDA-host/Metal design (`-lcudart`, `/usr/local/cuda`),
which cannot load on ROCm. A native-HIP backend is the only route to the 30-60 tok/s class.

### What landed now

- `ik_iq4nl_dot32` / `ik_q20_dot64` / `ik_sx16` / `ik_dot16` (AVX2): the down experts' IQ4_NL and Q2_0
  (21 + 3 layers) decode inside the int8 dot against the q8 activation - nibbles through `pshufb`
  with the 16-level table, no float row materialised. 0.90 -> 0.69 s/token (1.5 tok/s), text
  unchanged; prefill 0.39 -> 0.33 s/token.
- `tools/inkling2_reference.py`: the upstream fp32 reference (Splash's executable spec) with a `Q2_0`
  reader shim, to grade this engine's logits against it.

### The plan for the GPU (the 20-40x)

`hip_moe` is the proven pattern here: dense resident, the usage plan's experts resident, int8 dots at
~300 GB/s. Inkling's sizes suit it (dense ~2-3 GB, experts ~7 GB at Q2_0 in 12 GB of VRAM), and the
architecture's dense ops are 2304-win matvecs. What is needed: a native-HIP backend for the Inkling
applications (attention with relative bias/sink, the short convolutions, the block mixes, the loop
messages) plus expert kernels for IQ1_S/IQ2_*/IQ3_*/IQ4_NL/Q2_0 - the same shape of work as the five
qwen35moe models already running on the card.

## Inkling CPU: the bake vs the native integer dots (the RAM answer)

The bake (decode every tensor once into Q4_0/Q8_0 in RAM) is the wrong shape for this design: it expands
the file's 1.75-3.4 bpw formats into 4.5-8.5 bpw copies. Measured working set after load:

| mode | RSS | decode | notes |
|---|---|---|---|
| native (default) | **0.32 GB** | 0.55 s/token (1.8 tok/s) | reads the file's own blocks |
| KINDI_IK_BAKE=1 | **25.0 GB** | 0.113 s/token (8.8 tok/s) | +14 GB of expanded experts, 85 s load |

The bake stays an explicit opt-in. The native path now has fused integer dots on the file's own blocks for
every gate/up format (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S) and the down formats (IQ4_NL with
pshufb, Q2_0), all producing the same tokens (200008, 371, 150409, 171960...) and the same first token as
the upstream fp32 reference (200001).

They are still scalar int loops (one multiply-add per value), which is why native is 5x behind the baked
AVX2 kernels at equal correctness. The gap is the SIMD form of those five dots: build the 32 biased int8
values from the grid/scale bytes and run one maddubs chain against the q8 activation, as ik_iq4nl_dot32
already does for IQ4_NL. That is the next change, and it needs no extra RAM.

## Checked: IQ3_S - gguf-py and llama.cpp disagree, and the reference follows gguf

The user asked for the IQ3_S/IQ2_S layouts to be checked against the C source. `ggml-quants.c`'s
`dequantize_row_iq3_s` reads the 9th grid bit as **bit i of `qh[ib32]`** (one byte per 32 values) and has
**no delta**; `dequantize_row_iq2_s` reads **two bits** of `qh[ib32]` per 8-value group. gguf-py's IQ3_S
instead takes 3-bit fields and a +-1/8 delta from bit 15 - a different decode that cannot both be right.
IQ2_S's gguf decode agrees with the C source.

Changing this engine to the C-source variant makes its IQ3_S rows disagree with the Splash reference
(which uses gguf-py), so the engine keeps the gguf variant - matching the oracle it is graded against -
and the llama.cpp formula stays in `hip_moe/test_ik_formats.py` (`iq3_s_decode`) for the day a
llama.cpp-built logit can settle it. The 4 IQ3_S gate/up layers are the only tensors affected.

## Inkling CPU: fusing the expander into the dot did not move the MoE

`ik_group16` now returns the 16 grid values as a register (biased int8, signs folded) plus the block
scale and the IQ1_S/IQ3_S additive bias, and the gate/up path dots it immediately - no 256-byte scratch
per row. `ik_expand_block` stores those same vectors, so `hip_moe/test_ik_simd.py` still checks the
exact code the model runs (6/6 formats agree with the row decoder). Measured:

```
before (256-byte scratch):  attn 29  dense 79  moe 178  head 18  = 304 ms  3.29 tok/s
after  (fused registers) :  attn 25  dense 75  moe 191  head 18  = 309 ms  3.23 tok/s
```

The scratch was not the bottleneck. With the activation already in registers the remaining cost per
16 values is the horizontal `r0+r1+r2+r3` of each maddubs, the scale/bias float math and the
`_mm_set_epi32` grid assembly - i.e. per-group *scalar* work that a single (row, 16 values) kernel
cannot amortise. The next step that would: block four rows per activation (the engine's `_x4`
convention) so the x-load, the horizontal sums and the scale math are shared by 4 rows, and/or move
this path to the GPU.

The tokens are unchanged through every one of these changes: 200001 -> 200008, 371, 150409, 171960,
149878, 150744, 151231 (= the upstream reference's first token and this engine's earlier chain).

## The CPU ceiling for Inkling, measured (not guessed)

`ik_bench_group` times the real kernel - expand 16 grid values + one maddubs dot - on real rows of the
file, single-threaded:

```
IQ2_XXS 2495 | IQ2_XS 2531 | IQ3_XXS 2416 | IQ1_S 2225 | IQ3_S 2002 | IQ2_S 1995   M values/s
```

That is ~1.4 cycles per weight value. The token needs ~3 G active values (8 experts x 24 layers, the
loop core counted three times), so:

    3e9 values x 1.4 cycles / (6 cores x 3.5 GHz) = 200 ms          <- compute bound
    1.0 GB of expert bytes at 30 GB/s              =  33 ms          <- memory is not the wall
    + dense 75 ms + attention 25 ms + head 18 ms   = ~320 ms         <- with the other stages

Measured: 309 ms/token (3.2 tok/s). The engine is already within ~1.4x of the compute bound of these
formats on this CPU; 12-20 tok/s (50-80 ms/token) would need ~0.3 cycles/value, which the grid decode
cannot give.

Why the 25 GB bake reached 8.8 tok/s: stored int8 costs ~0.06 cycles/value (one maddubs, no expansion)
at 4.5 bpw instead of 1.75-3.4 - it buys speed by *inflating* the data 1.3-2.6x, exactly what Kindi
avoids. A size-neutral repack cannot buy it: the formats are sub-4-bit, so any 1-byte-per-value layout
is bigger.

The honest conclusion: on this 6-core CPU the compressed-format engine tops out near 4-5 tok/s; 12-20
is a GPU target (the community's RDNA3 numbers are 59 tok/s on a 7900 XTX). The CPU work still to do
(4-row blocking, shared activation/horizontal sums) is worth ~10-30%, not 4x.

## Four-row blocking of the Inkling gate/up loop: no gain (so the CPU tuning stops here)

With one activation load per 16-value group shared by four rows and two-row `hadd` dots:
moe 191 -> 193 ms, total 309 ms (3.23 tok/s), tokens unchanged, self-test 6/6. Reverted (the simpler
single-row loop is kept).

The isolated kernel already runs at 1.4 cycles/value and the dot is a minority of that: the per-row
grid expansion (two table loads, sign loads, sign_epi8, bias, scale math) dominates, and it is per-row
by nature. That matches the bench (2.0-2.5 G values/s/thread) and the arithmetic in the previous
section: this 6-core CPU tops out near 4-5 tok/s for the compressed formats, and 12-20 tok/s is a GPU
target. The CPU path stays as the correctness/general engine; the speed work moves to a native-HIP MoE
backend on the 6700 XT (the path the other five models already use).

### Pivot taken: the grid tables and a row dot run on the 6700 XT

`hip_moe/test_ik_gpu.py` compiles `kindi/inkling2_grids.h` into a hipRTC kernel and dots an IQ2_XXS
row with a q8 activation on the card:

```
device: [61.0898, -105.5203, -35.7559, -6.7716]
host  : [61.0898, -105.5203, -35.7559, -6.7715]     max rel 1.55e-06
```

So the GPU backend can carry the same verified codebooks (no second copy of the tables) and the
grid-expansion arithmetic ports to the device unchanged. That is the foundation the MoE hook needs:
next is the real kernel (a warp per (row, 32 values) or a block per expert row-block, four rows per
activation like `k_*_x4`), batched over the 8 selected experts, then `ik_set_gpu_hooks` wired to it.

### CPU: hoisting the block scale (+9 % on the MoE), and two failed faster variants

`ik_group16` recomputed the block's fp16 scale (`ikdeq_h2f`, a branchy bit routine) on every 16-value
call. Taking it once per 256-value block (`ik_block_d`):

```
moe 178 -> 161 ms, total 304 -> 277 ms, 3.62 tok/s, tokens unchanged (200001, 200008, 371, 150409, 171960)
kernel bench: IQ2_XXS 2495 -> 2939 M values/s, IQ3_XXS 2416 -> 2783
```

Two variants were measured and reverted:

- **lane accumulation** (8 float lanes per row, one horizontal sum per row): moe 161 -> 145 ms, but the
  tokens came out wrong (12397, 196989, ...). The algebra was re-derived as correct three times, so the
  bug is in the mapping (lane/group ordering or the bias correction) and needs a per-row unit check like
  the per-format one before it can be trusted.
- earlier, **4-row blocking** with two-row hadd dots: 191 -> 193 ms, no gain.

### GPU detour (parked, CPU first): a hipRTC trap worth remembering

The first real gate/up kernel (one lane per row, grid expansion inline) ran, but at **569 ms per
layer** - the `static const` grid tables were placed in *per-thread local memory* by hipRTC. Passing the
tables as kernel pointers is the fix; the host check also needs 98-byte IQ3_XXS blocks, not 882-byte
rows. The kernel+check are in `hip_moe/test_ik_gpu_gu.py`, unfinished, and the GPU work is parked per
the user's direction.

### Lane accumulation in the Inkling gate/up: the bug the per-row check caught, then a real gain

The lane variant (accumulate the dot in 8 float lanes, one horizontal sum per row instead of one per
16 values) first produced wrong tokens. The new per-row check (`ik_selftest_rowdot`, per-16 dot vs lane
dot on a real row of each format) showed the lane value at ~1e20 rather than merely mis-mapped, and a
debug probe found it:

    extra = fmaf(a, s0, extra) + fmaf(b, s1, extra);     /* extra added TWICE per iteration */

2^144 ~ 1e43 of growth, clamped by float range to 1e20. Chaining the second fma on the first fixed it:

    extra = fmaf(b, s1, fmaf(a, s0, extra));

The check is now part of `hip_moe/test_ik_simd.py` (per-16 vs lane on IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S,
IQ3_S, IQ2_S: all agree), and the gate/up loop keeps the faster form:

```
moe 161 -> 146 ms, total 277 -> 264 ms, 3.79 tok/s
tokens 200001, 200008, 371, 150409, 171960, 149878, 150744 (unchanged, official test_inkling.py)
self-test 6/6 formats; kernel bench IQ2_XXS 2656, IQ2_XS 2809, IQ3_XXS 2681, IQ1_S 2526, IQ3_S 2284, IQ2_S 2271 M values/s
```

### Complete Inkling CPU optimization suite (lane + fused dense)

1. **MoE gate/up lane accumulation** (2 rows per iteration, 8 float lanes, one hsum per row):
   - The per-row check `ik_selftest_rowdot` caught an exponential-growth bug: `extra = fmaf(a, s0, extra) + fmaf(b, s1, extra)` adds `extra` twice per group.
   - Fixed to `extra = fmaf(b, s1, fmaf(a, s0, extra))`. All 6 grid formats now agree (OK).
   - **moe 161 -> 111 ms**, total 277 -> 249 ms, **4.02 tok/s**.

2. **Block-scale hoist** in `ik_group16`: `ik_block_d` moves the branchy `ikdeq_h2f` call from per-16 to per-256-value block.
   - Kernel bench: IQ2_XXS 2495 -> 2939 M vals/s (18 %); IQ3_XXS 2416 -> 2783 (15 %).

3. **Fused Q4_K/Q5_K dense row dots** (`ik_q4k_row_dot`): straight from the file's packed nibble/high-bit/scale/min fields, one 32-value maddubs + fmadd per group, one hsum per row.
   - Verified by `ik_selftest_rowdot_km` against the decoder on real rows: Q4_K OK, Q5_K OK.
   - **dense 81 -> 68 ms** (wo 12 ms, prep 8 ms) ? QKV 62 ms unchanged; Q6_K fast path disabled (qh bit-extraction bug).

4. **Instrumentation split**: `ik_get_moe_split` (gu/q8/dn) and `ik_get_dense_split` (wo/prep) added so the profile shows where time actually goes.

Self-tests all green:
- 6/6 grid formats agree with decoder
- 6/6 per-16 vs lane-accumulation agree
- 2/2 fused Q4_K/Q5_K vs decoder agree
- Official `test_inkling.py`: 200001, 200008, 371, 150409, 171960, 149878, 150744 (unchanged)

CPU ceiling arithmetic unchanged: the kernel bench now ~3.5 G vals/s/thread ? 1.2 cycles/value, still ? 4?5 tok/s on 6 cores. The GPU (native HIP) is the only path beyond.

### Speculative decoding for Inkling: dflash/DSpark Q8 drafter complete and cross-checked

The drafter is the published **new upstream layout** (`dflash` arch with `has_markov_context=true`), not the older
`dspark_fuse`/`dspark_hidden_out` layout. It is implemented in `kindi/inkling2_dflash.c` directly from llama.cpp
`src/models/dflash.cpp` (`graph_dspark` + `dspark_f_rnn`), and the Q8 file loads unchanged:

- 3 non-causal layers (d=2304, nh=24, nkv=8, hd=128, ff=9216), SWA 1025 on layers {0,2}
- per-layer context K/V = rms(sum_i ctx_mix[i] * target_feature_i, ctx_norm), then k_ctx/v_ctx + K norm + NEOX rope
- block = [rms(anchor tok_embd, token_embd_norm), mask_embd rows 0..6] at positions pos0..pos0+7
- f_rnn = rms(sum_i markov_ctx_mix[i] * feature_i(last committed), markov_ctx_norm)
- markov rnn: joint = [state, markov_w1[prev], hidden_i, f_rnn] -> joint_proj (5120->768), gate/cand/state, tanh
- token = argmax(target_lm_head(hidden_i) + markov_w2 @ markov + markov_w2.bias), softcap is monotonic (argmax unchanged)
- Q8_0 attention/FFN stay compressed; BF16 joint/markov weights are read directly; target LM head is batched over all
  8 block rows in one pass (`ik_head_logits_val`)

**Correctness**: every speculative run reproduces the plain-greedy chain exactly
(`200001, 200008, 371, 150409, 171960, 149878, 150744, 151231, ...`). The independent llama.cpp master build
(b0a59041, same Q8 drafter, main model UD-Q2_K_XL, CPU) reports per-position acceptance
`0.857, 0.571, 0.286, 0.286, 0.143, 0.143` and 16 accepted / 41 drafted; Kindi's first two positions are the same
(`0.857, 0.714` on the 24-token run; 0.75/0.75 on a later run), so the forward pass matches upstream.

**Speed on this 6-core CPU** (20-token prompt, 24 generated, 12 threads):

| mode | overall tok/s | decode tok/s | acceptance |
|---|---|---|---|
| plain greedy | 2.23 | 4.1 | - |
| spec, kmax=7 | 1.60 | 2.8 | 42% drafted |
| spec, kmax=3 | 1.87 | 3.1 | 54% drafted |

Draft costs 0.10-0.14 s per block (74 ms forward + one batched LM-head pass); verify is ~linear in the batch size on
this compute-bound MoE. llama.cpp shows the same CPU result (5.7 tok/s plain vs 4.96 tok/s with the same drafter), so
this is the hardware, not the port. Speculative decoding is kept wired for the GPU path, where the 8-row verify batch
is cheap and the llama.cpp reference reports a 1.24x speedup.

### 26B-A1.5B Deckard 1-pass finetunes: runtime loop.count, Q5_0, Q4_K expert kernels

`26B-A1.5B-Inkling-The-Deckard4-GLM-ps1-HERE2-Q4_K_M.gguf` is the same `inkling2_loop` geometry (24 layers, d=2304,
ff=1152, 128 experts top-8) with `loop.count=1` and `loop.varying=true`. Support added:

- `ik_set_n_passes()`: the C loop now uses the GGUF `loop.count` (3 for Inkling-2-Mini, 1 for Deckard)
- Q5_0 (GGML type 6) row decoder in `inkling2_deq.h`; `_BLK_PARAMS` entry
- `CP_TENS` now decodes any GGML type via `ikdeq_row` (Deckard stores `attn_sink_proj` and `attn_rel` as Q4_K,
  not BF16; treating them as BF16 produced NaNs in the attention sinks)
- fast Q4_K gate/up expert dot (`ik_q4k_row_dot`) and Q5_0 down dot (`ik_q5_0_row_dot`)
- `-mstackrealign` on the JIT builds: Windows ctypes only guarantees 16-byte stack alignment, and the AVX
  `vmovaps` spills faulted on Deckard's larger call path

Measured on the same machine: **11.07 tok/s decode, 12.7 tok/s prefill** (22-token prompt, 12 threads) versus
4.1 tok/s for the IQ3_S base model, with output `The capital of France is Paris.` The MoE split is
`gu 0.194 s, dn 0.218 s` per 8 steps. Without the new kernels the same model ran 3.19 tok/s overall.

Self-tests after all changes: 6/6 grid formats, 6/6 per-16 vs lane, 2/2 fused Q4_K/Q5_K; base chain
`200001 -> 200008, 371, 150409, 171960, 149878, 150744` unchanged; drafter chain identical to plain greedy.


### Native HIP MoE backend for Inkling-2-Mini (RX 6700 XT, gfx1031)

The expert stage now runs on the card through the existing `ik_set_gpu_hooks` interface. The CPU keeps the
dense/attention/head/router work; every selected expert slot is marked GPU-owned, so `run_moe_cpu` skips it.

- `kindi/inkling2_hip.cu`: native HIP row dots for **all** formats in the IQ3_S file ? IQ2_XXS (16), IQ2_XS (17),
  IQ3_XXS (18), IQ1_S (19), IQ3_S (21), IQ2_S (22) gate/up, and Q2_0 (42) / IQ4_NL (20) down. Values are decoded
  from the GGUF blocks inside the dot; grid/sign tables are passed as device pointers (never compiled in).
- `kindi/inkling2_hip.py`: uploads all 24x128 experts (9.52 GB) once, keeps the kernels and buffers resident,
  and installs `moe_start`/`moe_wait` callbacks. `KINDI_HIP_MOE=1` attaches automatically; otherwise
  `eng.attach_hip_moe()`.
- `hip_moe/test_ik_hip_formats.py`: every format against `gguf.quants` on a real GGUF row. **8/8 exact**,
  max relative error 5.9e-7.
- Fixed the parked `hip_moe/test_ik_gpu_gu.py` seed: it passed expert ids as packed slots, used the IQ3_S grid
  for an IQ3_XXS tensor, and compiled at -O0 (568 ms/layer). Corrected: 156.8 us/layer for 8 experts.

Measured in one process, 20-token prompt, 24 generated tokens, 12 CPU threads:

| mode | prefill | decode |
|---|---|---|
| CPU (all experts) | 4.20 s / **4.8 tok/s** | 5.96 s / **3.86 tok/s** |
| HIP MoE (9.52 GB resident) | 1.42 s / **14.1 tok/s** | 3.31 s / **6.94 tok/s** |
| speedup | **2.96x** | **1.80x** |

All 24 tokens are identical to the CPU chain (`200001, 200008, 371, 150409, 171960, 149878, 150744, ...`).
Profile totals: CPU 10.16 s vs HIP 4.73 s; MoE 6.44 s vs 1.38 s. The remaining decode cost is the CPU
dense/attention/head (~150 ms/token) plus one stream sync per layer (~1-3 ms); the three HIP kernels themselves
are 223-399 us/layer (gu+quant+down). Next target: move dense/attention to the same stream so the per-layer
sync and the CPU work disappear together.


### Full-GPU Inkling on the RX 6700 XT: HIP host + HSACO (the CUDA-engine port)

The full Kindi GPU engine (`kindi/inkling2_gpu.cu`, the same one the CUDA numbers come from) now builds and runs
on gfx1031:

- Device section: compiled by hipRTC after the `kindi_hip` transpiler rewrites the inline PTX and injects the
  exact FP16 conversion (`kindi_hip/compat.h`); the result is a 202 KB HSACO loaded with `hipModuleLoadData`.
- Host section: the 5,142-line C11 orchestration is compiled by MinGW gcc against `amdhip64` through
  `kindi/inkling2_gpu_hip.h` (CUDA runtime/graph names mapped to HIP). `_compile_gpu` does both, caches them,
  and keeps the CUDA/NVRTC path behind `KINDI_INKLING2_HIP=0`.
- The `mmap`/`fstat` include order in the host was fixed so 64-bit file offsets are active (the 7.95 GB GGUF
  otherwise failed to map).

The model must be the **AH IQ2_M** file (7.4 GiB, ahtx/AH-Inkling-2-Mini, Kindi types 116/117 + Q4_0 + Q8_0);
the generic IQ3_S/UD-Q2_K files are not supported by the host's dense repackers.

Measured on the RX 6700 XT, 12 threads, greedy, ctx 2048 (`hip_moe/test_ik_full_gpu.py`):

| workload | prefill | decode |
|---|---|---|
| 20-token prompt | 0.16 s / **126.3 tok/s** | 23 steps / **28.51 tok/s** |
| 512-token prompt | 2.97 s / **172.1 tok/s** | 15 steps / **25.25 tok/s** |
| 512-token prompt, 128 generated (mean of 3) | **171.4 tok/s** | **25.1 tok/s** |

Both runs reproduce the reference chain exactly (`200001, 200008, 371, 150409, ...`). For comparison, the
quoted GTX 1080 numbers are 120.9 prefill / 19.8 decode and the RTX 3080 523 / 29.4. Load time is 5.8-10 s
including the HIP host build and the 7.95 GB upload.

The GPU DSpark path now handles both layouts - see the next section.


### Ornith streaming audit (122B and 35B) and the DeepSeek-V4 file check

**35B-A3B (Q4_K_XL, 22.3 GB):** the HIP engine runs with dense resident and an 8 GB hot-expert plan.
`test_token.py` gives the exact 5-token reference (`11751 -> 13`, top5 `[11751,264,271,198,279]`) and
**62.27 tok/s** graph replay. `test_prefill.py` runs 256 tokens in 32-token chunks at **228.0 tok/s**.
The plan covers 95.5% of measured picks; misses are zero-weighted in the fast plan path.

**122B (Q4_K_M, 79 GB, 72.8 GB of experts):** only ~4.4-6 GB of experts fit next to the 5.14 GB dense and
0.81 GB head on the 12 GB card, so the 8-of-256 picks per layer cannot all be resident. Measured modes:
- token-by-token ring, exact (every pick uploaded): 3.9-5.7 s/token cold; ~1.5-1.9 s/token with a warm plan and
  a 4/8-slot on-demand scratch cache (`KINDI_MODE=stream`, `KINDI_SCRATCH=8`).
- `test_prefill.py` batched 32-token chunks with the 4.5 GB plan: **86.1 tok/s** prefill (371.6 ms/chunk), but the
  plan only holds 16 experts/layer, so the zero-weight misses make the logits approximate (top5 changes).
- the full fast plan (0.04-0.06 s/token in the log) is the same approximation; exact 122B is bounded by
  streaming ~2 GB of expert bytes per token from disk, not by the GPU kernels.

DeepSeek-V4-Flash file check: `E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf`
**cannot load in Kindi's dsv41 engine** - the file's `blk.42.ffn_up_exps.weight` is GGUF type 16 (IQ2_XXS) while
the engine's CPU/GPU expert kernels require MXFP4 (39):

```
ValueError: ...blk.42.ffn_up_exps.weight uses GGUF type 16,
but the DeepSeek expert kernels require MXFP4 (39)
```


### GPU DSpark: the new markov_ctx layout is ported, exact, and 1.65x decode on a 512-token prompt

The full-GPU host (`kindi/inkling2_gpu.cu`) now loads both drafter layouts. The spec grew only by fields appended
after the old ones (old ABI intact): `layout`, `token_embd_norm`, per-layer `ctx_mix`/`ctx_norm`,
`markov_ctx_mix`/`markov_ctx_norm`, `markov_w2` + bias, `mask_rows`, `mask_ty`. The new math mirrors
`kindi/inkling2_dflash.c` and llama.cpp `dflash.cpp`:

- block = [rms(raw anchor tok_embd, `token_embd_norm`), mask rows 0..6]
- per-layer injected K/V = rms(sum_i `ctx_mix[i]` * target_tap_i, `ctx_norm`); f_rnn = the same mix with
  `markov_ctx_mix` / `markov_ctx_norm`
- markov joint = [state, `markov_w1[prev]`, output_norm(hidden_i), f_rnn] -> joint_proj -> gate/cand/state, tanh
- logits = target_lm_head(hidden_i) + `markov_w2 @ markov` + `markov_w2.bias`; draft i uses block row i+1
  (`dflash.sample_from_anchor = false` in both files, so slot 0 is a bonus anchor, not a prediction slot)

Two port bugs were found and fixed:

- `mask_embd.weight` is **BF16** in the published Q8 file and F32 in the earlier export (the two files are
  bit-identical in value otherwise). `dsg_bf16` keeps the tensor as BF16 on the device, but `k_ds_fill_mask`
  read the buffer as `float*`, so the BF16 rows were decoded as garbage (acceptance fell to 22%). The kernel now
  takes `mask_ty` and decodes BF16 rows with `d_bf16`. Both exports now draft identically.
- the new layout applies `token_embd_norm` to the **raw** anchor embedding, while the GPU path passed the
  already-normed embedding (`ik_get_tok_embd_normed`) and normalized a second time. `ds_tokens` now uses
  `ik_get_tok_embd_raw` when the drafter has `layout=1`.

Measured on the RX 6700 XT, ctx 2048, 512-token prompt, 128 generated, greedy, k=3, published BF16 file
(`hip_moe/bench_ik_dspark.py`):

| mode | prefill | decode | acceptance |
|---|---|---|---|
| plain | 3.02 s / **169.8 tok/s** | 5.15 s / **24.68 tok/s** | - |
| DSpark k=3 | 3.10 s / **165.4 tok/s** | 3.11 s / **40.84 tok/s** | 93/102 = **91.2%** |

Per-position acceptance 0.97 / 0.94 / 0.82. The speculative chain is identical to plain greedy. The k sweep on a
12-token prompt (`hip_moe/test_ik_dspark_new.py`) is 30.3 (k=3), 28.5 (k=4), 22.1 (k=7) tok/s: the verify batch
cost grows linearly with T while acceptance flattens after 3, so k=3 is the default. The old-layout
`dspark-Inkling-2-Mini-Q8_0_Old.gguf` still runs exactly (10/15 accepted, 35.1 tok/s on the short prompt).

At **ctx 4096** the same 512-token prompt (64 generated) gives plain 170.4 prefill / 24.93 decode and DSpark k=3
165.6 prefill / **38.61 decode**, 45/54 = 83.3% acceptance, exact chain. So the full-GPU path is no longer limited
to ctx 2048. The CPU `DFlashEngine` now also binds the published BF16-mask file (converted to F32 at load, 14/26
accepted on its own chain, 53.8%), so the CPU and GPU paths accept the same drafter GGUF.

Windows CPU note: the legacy CPU drafter loader now adds MinGW's DLL directory before `ctypes.CDLL`, so the
`-fopenmp` `.so` finds `libgomp`/`libgcc`. The legacy `DSparkDrafter` rejects the `markov_ctx` layout explicitly;
that layout's CPU implementation is `DFlashEngine` / `Engine.load_drafter`.


### Exact 122B Ornith prefill: layer-major streaming, 15.9 tok/s (and the 35B at 63.6)

**A geometry bug first.** The batched qwen35moe path hardcoded the GDN gate/alpha projection to `nv = 32`
(the 35B), while the 122B has `nv = 64`. `ssm_beta`/`ssm_alpha` wrote 64 rows into a 32-wide buffer with
`ldy = 32`, overlapping rows. Fixed in `hip_moe/test_prefill.py` and the exact path. The previous 86.1 tok/s
122B plan number was measured through that bug; the corrected approximate plan is **90.5 tok/s** on the
512-token prompt (`test_prefill.py`, `KINDI_MOE_CARD_GB=4.5`, T=32), last argmax **220**.

**The exact path** (`hip_moe/prefill_exact.py`) processes one layer for all tokens before the next, so every
expert of the layer is read once: the union of all chunks' unique sets, 70.2 GB for the 122B. There is no way
around that read for an exact 512-token prompt - every one of the 256 experts in every layer is selected at
least once. The 256-expert set is staged through two pinned buffers into device A/B by a background thread
(Win32 `ReadFile` directly into pinned memory, optionally `FILE_FLAG_NO_BUFFERING`; async H2D on its own
stream) while the previous layer's mixer/MoE runs. A host `threading.Event` is the readiness gate (HIP events
on the main stream did not order the kernels against the upload stream on this build).

Exactness: on `[760,6511,314,9338,369]` the layer-major prefill's last row is **argmax 11751,
top5 [11751, 524, 2512, 264, 1259]**, identical to the per-token exact engine (`test_ornith122.py
MODE=ring`, 2.24 s/token). The approximate plan gives argmax 264 on the same 5 tokens.

Measured on the RX 6700 XT (Samsung 980 NVMe, 2.3-2.5 GB/s sequential; 512-token prompt, T=32):

| model / mode | prefill | last argmax | exact |
|---|---|---|---|
| 122B, approximate plan (16 experts/layer resident) | **90.5 tok/s** | 220 | **no** |
| 122B, exact layer-major (all 256/layer) | **15.9 tok/s** (32.1 s) | 198 | **yes** |
| 35B, approximate plan (95.5% coverage) | **233.8 tok/s** | 198 | yes on this prompt |
| 35B, exact layer-major (all 256/layer, 19.7 GB) | **63.6 tok/s** (8.05 s) | 198 | **yes** |

The exact 122B path is I/O bound: 70.2 GB / 2.5 GB/s = 28 s = 18.7 tok/s is the floor; 32.1 s is within 15%
of it (the stage log shows 27.4 s of reads, 4.6 s of pinned-buffer/H2D slack, 30.0 s of main-thread wait).
Compared with token-by-token exact streaming (1.5-1.9 s/token, ~0.5-0.65 tok/s), the exact layer-major prefill
is **25-30x faster**, while the old 86-90 tok/s plan is not a correct reference. The 35B plan is much closer to
exact (95.5% coverage) and matches the exact argmax here, so it remains the fast path for the 35B.

Decode is unchanged: exact 122B decode is still the streaming token engine. An 8-token exact run after the
same 5-token prompt measures 2.28, 2.49, 2.37, 2.02, 1.66, 1.34, 1.14, 1.25 s/token (mean 1.82 s/token,
0.55 tok/s) and reproduces `11751, 13, 198, 760, 6511, ...` - the same chain as the exact prefill.


### Fast 122B decode: direct ReadFile + pinned buffers in ensure()/upload_slot

The token decoder now stages each routed expert with the same machinery as the exact prefill: `FastRead` in
`hip_moe/test_ornith122.py` keeps four pinned buffers, reads the gate/up/down regions directly from the GGUF with
Win32 `ReadFile` (optionally `FILE_FLAG_NO_BUFFERING`), and enqueues async H2D into the expert slot on its own
stream. The shared-expert kernels are launched first so the GPU works while the CPU stages the routed experts;
`FAST.sync()` gates the routed kernels. A per-token event stops the next token's uploads from overwriting slots
before the previous token's kernels finish.

Measured exact decode (`MODE=stream`, plan 12/layer + 8 scratch, every pick computed, 5-token prompt,
`11751, 13, 198, 760, 6511, 314, 9338, 369`):

| run | per token |
|---|---|
| old pageable `cp.asarray` uploads | 1.82 s/token (0.55 tok/s) |
| direct ReadFile + pinned double-buffer | **0.86-1.04 s/token (mean 0.97, 1.9x)** |

The 122B reads 8 experts/layer x 48 layers = **2.26 GB of expert bytes per token**; at the measured 2.4 GB/s
NVMe rate the floor is **0.94 s/token**, so the decoder is at 97% of the I/O floor. The staging is no longer the
problem. `KINDI_FAST_OLD=1` reproduces the old synchronous path, `KINDI_DIRECT_IO=0` uses buffered reads.

Ring mode takes a different greedy branch after two tokens (`11751, 13, 3437, ...`), but the old synchronous
upload path gives the same branch, so it is the ring's pair-summation order, not the new staging. Stream mode is
the exact-chain path.

Related work checked (and what applies here):

- HF blog "180B Parameters, 32GB of RAM" (Nov 2026): slot pool + per-layer id->slot table, 8 I/O threads, bounded
  LRU, next-layer router prefetch, 3-bit experts. Our engine already has the slot pool and direct per-expert reads;
  the remaining levers are fewer bytes and a bigger hit rate, not more staging.
- `Mevinu/willow-v2`: 16 KiB-aligned one-read expert packs, fused gate+up, usage table/hot-set preload, and a
  next-layer router guess for early reads. The one-read pack would save ~3% here (we are bandwidth-bound, not
  IOPS-bound); the usage plan is already the hot-set preload.
- Edge0 (pre-router trained to predict the next token's experts) and the 122B-on-16GB-Mac article (3-bit experts,
  54 GB): predictive prefetch cannot beat a saturated SSD, and the real byte reduction is requantizing the experts
  (Q4_K_M 72.8 GB -> ~50 GB at 3-bit). That is the next large decode lever, together with MTP.
- FluxMoE (arXiv 2604.02715): expert paging with a two-layer sliding residency window and prefetch of the next
  layer. That is the batched-serving regime, where a layer's whole expert bank is live; for single-user top-8
  decode it would read 32x more bytes, so our per-pick slot cache is the right shape.
- `tonbistudio/moe-ssd-streaming-windows`: confirms the Windows NVMe wall and the OS page-cache tier. Our direct
  I/O deliberately bypasses the page cache for cold reads; the next decode lever is an explicit **host-RAM expert
  cache** (PCIe 24 GB/s vs SSD 2.4 GB/s), then 3-bit experts and MTP.
