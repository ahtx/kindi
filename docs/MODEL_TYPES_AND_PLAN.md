# Model type contract, engine support and plan

Machine: RX 6700 XT (gfx1031, 12 GB) + Ryzen 5 5600X (6c/12t) + 48 GB DDR4, Windows, ROCm 10.1.
Engine under construction: `hip_moe/` (native HIP, CuPy RawModule; NVIDIA sources untouched).

Every number below was read from the GGUF headers on this machine, not assumed. Type ids are the GGUF
ones: 0 F32, 1 F16, 6 Q5_0, 7 Q5_1, 8 Q8_0, 10 Q2_K, 12 Q4_K, 13 Q5_K, 14 Q6_K, 16-23 I-quants,
26 ?, 30 BF16, 39 MXFP4, 40 NVFP4, 42 Q2_0, 142/143 Kindi ternary.

## What the HIP kernels support today

| type | block | decode | path |
|---|---|---|---|
| 0 F32 | 1 / 4 B | direct | `f32mv` (only when the tensor really is F32) |
| 8 Q8_0 | 32 / 34 B | fp16 scale + int8 | `sdot4` (dense GEMV or expert row) |
| 12/13/14 K-quants | 256 / 144,176,210 B | d*sc*q - dmin*mn | `sdot4` + per-block min correction |
| 39 MXFP4 | 32 / 17 B | E2M1 code x E8M0 `2^(e-127)` | `sdot4` on `code*2` (exact), 0.5 factor |

Missing for other models: 1 F16, 10 Q2_K, 16-23 I-quants, 26, 30 BF16, 40 NVFP4, 42 Q2_0,
142/143 Kindi ternary. F16 (1) and BF16 (30) are now implemented as row kernels (`f16mv`/`bf16mv`);
`ssm_beta`/`ssm_alpha` (2 x 2048 x 32) - add an `f16mv` row kernel (2 bytes/value, `h2f_bits`) and map
ty 1 in `dmv`. All other F16/BF16 dense tensors on this machine belong to engines not yet run here
(qwen4exp indexer/PLE in Qwen4 and Whittle, Inkling sink/k-conv, the MTP drafter files).

## The three models the engine is validated on

| role | Ornith-35B | Qwen3.5-35B | Tiel UD-Q5 |
|---|---|---|---|
| gdn qkv / agate | 8 | **39** | 8 |
| gdn ssm_out | 8 | **13** | 8 |
| attn q/k/v | 8 | **39** | 8 |
| attn_output | 8 | **14** | 8 |
| ssm_beta / alpha | 0 | **8** | 0 |
| router / sh_g | 0 | 0 | 0 |
| sh_gate / sh_up | 8 | **39** | 8 |
| sh_down | 8 | **14** | 8 |
| head | 8 | **14** | 8 |
| emb | 8 | **12** | 8 |
| experts | 12/12/13 x36, 13/13/14, 12/12/14 | **39/39/39 x28, 39/39/14 x12** | 13/13/14 x36, **down=8 x4** |

All cells are covered by the dispatcher (`dmv` + `moe_rb` + the kernel's per-type branches). The two
gaps this table exposed and the code now closes: Qwen's Q8_0 `ssm_beta`/`alpha` (were sent to the
F32-only kernel) and Tiel's `down = Q8_0` layers (K-quant stride).

## Every model on E: with its status

| model | arch | size | dims | types | engine status |
|---|---|---|---|---|---|
| Unsloth-Ornith-1.5-35B-A3B | qwen35moe | 22.4 GB | L40 H2048 Fd512 nv32 | 0,8,12,13,14 | **running: 58.67 tok/s, tokens 11751 -> 13**; exact path 9.14; streaming 3.18 |
| Qwen3.5-35B-A3B-UD-Q4_K_XL | qwen35moe | 19.7 GB | L40 H2048 Fd512 | 0,8,12,13,14,**39** | **running: 68.54 tok/s (14.6 ms), tokens 11751 -> 13**, 96.8% picks |
| Tiel-Coder-35B-A3B-UD-Q5_K_XL | qwen35moe | 26.6 GB | L40 H2048 Fd512 | 0,8,13,14 | **running: 57.93 tok/s (17.3 ms), tokens 11751 -> 13**, 91.6% picks |
| Tiel-Coder-35B-A3B-MTP-APEX | qwen35moe | 26.7 GB | L41 (L40 + MTP) | 1,8,13,14,30 | **running: 64.69 tok/s (15.5 ms), tokens 11751 -> 13, top5 matches the CPU oracle exactly**; F16 ssm_beta/alpha via `f16mv`, BF16 `blk.40` routers supported; MTP drafter not wired |
| Ornith-1.5-122B | qwen35moe | 79.4 GB | **L48 H3072 C12288 Fd1024 nv64** | 0,8,12,14 (all supported) | **running on the card at 0.04-0.06 s/token (20-25 tok/s)**: dense 5.14 GB + head 0.81 GB resident, usage-plan resident experts (1045 in 6.39 GB, 100% of the calibrated picks) with device routing; top5 set matches `qwen35moe_ref` (argmax 279). Ring mode (no plan, every pick streamed) also runs at 1.4-2 s/token |
| Qwen4-35B-A3B | **qwen4exp** | 38.6 GB | L40 H2048 hc4 | 0,6,8,12,13,14,30 | **running on the card**: `hip_moe/test_qwen4.py`, dense+head 1.4 GB resident, usage-plan experts (4241, 9.76 GB), plan+graph **0.019 s/token (52.6 tok/s)**; top5 and generation identical to `qwen4exp_ref` |
| Inkling-2-Mini (IQ3_S / UD-Q2_K_XL) | inkling2_loop | 11.4 / 9.1 GB | L24 H2304 | 0,8,12,13,14,16-23,30,39,40,42 | **running**: `kindi/inkling2_deq.h` decodes all 15 formats bit-exactly (verified against `gguf.quants` on real file rows, `hip_moe/test_ik_formats.py`); both files generate coherent text (prefill 0.27-0.39 s/token, decode ~0.9 s/token, CPU). Speed work left: int8 expert kernels for the grid formats or a repack to NVFP4/IQ2 for the GPU path |
| DeepSeek-V4-Flash-0731 (57.5 GB) | deepseek4 | 57.5 GB | L43 H4096 | 0,1,8,10,16,26 | needs the dsv41 engine (its own kernels + MXFP4 store); we already fixed its store's int64 on Windows |
| K2-Horizon-MoVA-36B-A4B | k2-horizon | 22.4 GB | L48 H2560 nh32 nkv8 hd128 | 0,12,14 (supported) | **running: real 64K prompt 18.2 tok/s** (65,536 tokens in 3,600.07 s; mixer 3,346.4 s, FFN 244.3 s; probes 4327/93/1888/739/222); 48 full-attention layers, MoVA 4/64, softplus beta=ln2 |
| Qwen3-Coder-53B-A3B | qwen3moe | 32.1 GB | L84 H2048 nh32 nkv4 hd128 fd768 nexp128/10 | 0,12,14 (supported) | **running on the card**: usage-plan resident set + device routing, 85-102 ms/token, prompt top5 matches `kindi/qwen3moe_ref.py` and at 100% plan coverage the continuation is token-identical to the fully resident run. Next: capture the 84-layer loop as one graph |
| Qwen2.5-Coder-32B | qwen2 | 19.9 GB | L64 H5120 | 0,12,14 | dense engine (`spec`/`tc`) family, not this one |
| Whittle-Next-27B-A3B | qwen4exp | 19.6 GB | L40 H2048 lr320 | 0,1,7,13,14,30 | **running on the card**: same `hip_moe/test_qwen4.py` (Q5_1 added), plan+graph **0.021 s/token (45-48 tok/s)**, generation [279, 3046, 11] identical to `qwen4exp_ref` |
| MiniCPM5-2B | llama | 1.6 GB | L42 H2048 | 0,12,14 | the `kq` engine supports it (Kindi docs) |
| Ternary-Bonsai-2-27B (PQ2_0 / PTQ1_0) | qwen35 | 6.2-7.2 GB | L64-65 H5120 | 0,2,30,142/143 | **already the tuned ternary engine (43.1 tok/s)** |
| bitnet-b1.58-2B | bitnet | 0.9 GB | L30 H2560 | 0,8,35 | ternary engine |
| dspark-Inkling | dflash | 0.5 GB | L3 | 0,8,30 | Inkling drafter |

## The validation ladder (mandatory, no exceptions)

The GPU hangs fatally on an illegal access here (719 -> device gone -> reboot). The process that avoids
that:

1. **Host fence** (`hip_moe/fence.py`): every byte extent a launch will touch is checked against the real
   buffer, including expert-slot divisibility (`nbytes % (row_bytes*rows) == 0`).
2. **In-kernel fence** (`moe_row_dot`): a block whose offset exceeds the row's true byte length is skipped.
3. **32x256 probes** of every type and every kernel family (dense row, gate_up, down, glue), device query
   after each launch.
4. **One layer with real tensors at full width**, device query; then 2 layers; then all 40; then the graph.
5. Never launch a full model first.

## Order of work

1. Reboot; run the probes; run **Qwen3.5** (MXFP4 + dispatch complete) and **Tiel UD-Q5** (down=8 fixed).
   Both are the same 35B shape, so the token engine applies unchanged.
2. Tiel MTP-APEX: **base model done** (f16mv/bf16mv, oracle-verified). **Drafter forward done**
   (drafter verified; **engine-state acceptance 4/6 = 67%**; the T=3 verify chunk is bit-identical to 3
   single steps at every position after fixing `gdnT`'s history for chunks shorter than kw-1).
   Next: the K-draft + verify loop with state snapshot/rollback, then end-to-end tok/s.
   `mtp_logits`; identical top5 on a random h; single-step acceptance 4/6 = 67%). Next: the K-draft +
   T=3 verify loop inside the decode engine and its end-to-end tok/s.
   `mtp_logits`; identical top5 on a random h). Next: the K-draft + T=3 verify loop and its acceptance rate.
3. Parameterise the engine from the GGUF (H, L, Fd, nv, heads, rope sections) and implement the
   **sectional RoPE [11,11,10,0]**; then Ornith-122B with the disk tier.
4. Batched prefill: `gdnT` (exact, T=1..8 verified), the T-batched expert kernels (exact, 5x on a
   concentrated layer), `gemm8c` (exact); attention over T is written but writes wrong K/V — fix before
   the 4K/900+ measurement.
5. ~~qwen4exp engine (Qwen4, Whittle)~~ **done**: `hip_moe/test_qwen4.py`, 57 / 52 tok/s, both verified
   against `qwen4exp_ref` (top5 and generation). The remaining qwen4exp gap is batched prefill (the driver
   runs the prompt token by token) and the QSA indexer past 2048 tokens.
6. Inkling's missing quant formats (IQ1_S, IQ3_XXS, IQ2_S, IQ4_NL, IQ3_S, IQ4_XS, Q2_0, NVFP4) are the next
   engine-sized item; `kindi/inkling2_quant.py` has the block table to extend, IQ1_S being a 2048-entry grid.
## Prefill status (verified) and the next kernel design

### Verified numbers (batched prefill, 32-token chunks, 8 GB resident)

| model | 5-id check | 256/32-token read |
|---|---|---|
| Ornith-35B Q4_K/Q5_K | 11751, top5 [11751, 264, 271, 198, 279] | 176.9 tok/s |
| Qwen3.5-35B MXFP4 | 11751, top5 [11751, 264, 198, 1076, 7172] | 106.7 tok/s (dense on the per-row typed path) |
| Tiel-35B Q5_K | 11751, top5 [11751, 264, 271, 279, 198] | 152.0 tok/s |

Progress: 25.1 -> 63.6 -> 76.0 -> 110.0 -> 153.9 -> 177.9 tok/s, every step re-verified at 11751.

### Where the remaining 180 ms goes (Ornith)

experts ~95 ms (gate_up 47.5, down 75.1 -> 53 with the half-warp form, q8 0.3, combine 2.0), dense 14.8,
gdn 14.0, norms 6.3, head 4.4, routing 2.5, attention 0.9, ~40 ms of unattributed launches.

Expert time is **issue-bound, not traffic-bound**: np=256 over 8 slots (0.6 GB) and over 183 slots
(19.4 GB) both take ~90-125 ms per 40 layers. It scales with np*rows = number of (pair,row) products.

### Why the lane-per-row expert kernels lost (measured, do not repeat)

One lane per (pair,row) with a serial block scan and no cross-lane reduce: exact (2.7e-7) but 143.6 vs
110.6 ms concentrated and 680.3 vs 123.7 ms spread. Failure mode: 32 different weight rows per warp,
scattered 4-byte loads, no broadcast of a row block to the lanes that share it, and no lane to hide the
dependent block chain. Four rows per warp: also slower (163.5 vs 123.7) because 32-thread workgroups cap
the CU at ~16 resident warps, so fewer/longer warps lower occupancy.

### Tried and rejected: gemm8c-form (slot-major) expert kernels

`k_moe_gate_upX`/`k_moe_downX` (8 rows of one slot x 4 of its pairs per warp, lane per (row,pair),
SSTART/SLEN pair ranges) were implemented, verified correct (11751; gate 2.8e-7, down 0) and measured at
np=256..2048 (1.4..11.2 pairs/slot): **2-3.4x slower** than the per-pair kernels at every size, and
112.0 vs 178.9 tok/s in the full engine at T=128. The dynamic pair-group loop indexes `acc[8]` at
runtime (scratch memory) and the idle lanes at low concentration never repay it. Removed.

### Attention done: tiled warp-per-key kernel

`k_moe_attnT2` (one warp per key, score tile in shared, KV rows written by `k_moe_attnKV` in their own
launch) replaced the per-key block reduction: 99.3 -> 36.6 ms per 10 layers at pos 4064, verified to
1.5e-6 against the per-token kernel to the top of the 4096 context. It also exposed and fixed a real bug:
`k_moe_attn` had `sc[512]` and `k_moe_attnT` `sc[1024]`, so decode past position 512 and prefill past
1024 were writing past the score array. 4K read: 153.4 -> 166.6 tok/s.

### Current 4K chunk budget (Ornith, measured by omission, before the f32mvT fix)

```
chunk with experts    180.5 ms (177.3 tok/s)   -> now 142.5 ms (224.5 tok/s) at T=32
routed experts         77.1 ms
shared expert          25.0 ms   (7 ms of GEMMs + ~18 ms of the F32 gate row through gemmT32)
head                    6.8 ms
attention              36.6 ms at a 4K prefix
```

`k_moe_gemmT32` spent ~0.24 ms per call regardless of rows (dynamic `acc[32]` in scratch) and every F32
product used it: router, shared gate, ssm_beta/alpha. Replaced by `k_moe_f32mvT` (one warp per
(row, token), bit-identical to f32mv), which took the 4K read from 182.5 to **243.3 tok/s** (T=128) and
the 256-token read from 192 to 250.9 tok/s.

MTP: the verify-chunk break-even was measured (T=1 45.7 / T=2 57.3 / T=3 67.3 / T=8 116.0 ms against
15.6 ms per decoded token); even after this fix a 3-token chunk (~50 ms) is above 3 x 15.6 ms, so the loop
only pays as a batched verify inside the weight-resident decode engine (~20% ceiling). Drafter and the
bit-exact T=3 verify chunk are ready for that.

Next in cost order: the routed experts (77 ms), attention (36.6 ms at 4K), the shared expert's remaining
~18 ms, then the wider open items (122B, qwen4exp, Inkling IQ1_S, DSV4/K2).
