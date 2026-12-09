# The Kindi CUDA dsv41 engine: what makes it efficient, and how DeepSeek-V4 K160 uses it

The original Kindi `dsv41` engine runs **DeepSeek-V4.1-Flash (552B, 510 GB)** on a 12 GB
RTX 3060 + a Quadro M4000 + two Xeon E5 CPUs with the model in RAM, at **18.7 tok/s with
DSpark**. It is the efficiency reference. Source: `kindi/dsv41_gpu.cu` (849 lines),
`kindi/dsv41_gpu_fwd.cuh` (3,160), `kindi/dsv41_cpu.c` (3,265), `kindi/dsv41_gpu2.cu`,
`kindi/dsv41.py`.

## The orchestration (GPU forward API)

| function | role |
|---|---|
| `dg_forward(pos, T, ...)` | one chunk through all layers: dense/Q8 + mHC + attention + compress/indexer + route + MoE |
| `dg_forward2(pos, T, inA, inB, ...)` | **two chunks pipelined**: the card runs chunk B's layer L while the host computes chunk A's |
| `dg_forward_split(pos, ta, tb, ...)` | a DSpark verify batch as two halves, pipelined |
| `dg_set_expert_src(l, gate, up, down)` + `dg_hot_commit` | install the layer's expert matrices and commit the **hot expert map** |
| `dg_set_combine` / `dg_set_combine_alt` | the routed-expert combine function |
| `dg_dspark_init/push/draft` | the DSpark drafter (Markov/confidence kernels) |
| `dg_ring_save/load`, `dg_state_save/load`, `dg_ckv4` | KV/state snapshots, compressed KV |
| `dg_tprof_print` | per-phase profiling |

## The kernels that matter

- **Dense**: `k_f32_gemm`, `k_q8_gemm`, `k_q8_mma`, `k_q8p`, `k_q8t` — Q8 weights with
  packed-activation GEMV/GEMM; on NVIDIA the MMA path; the non-MMA
  (`k_q8p`/`k_q8t`) is the portable one.
- **mHC**: `k_hcmix`, `k_mix`, `k_mixw`, `k_rinv`, `k_collapse`, `k_post` — the fused
  pre/post mix (one launch per stage, no separate norm/collapse round trips).
- **Attention**: `k_att_scores8x4`, `k_att_split_*`, `k_att_fa_out8` (flash, 8 heads x 4
  keys per block), `k_kv_win`, `k_compress`, `k_lat`, `k_iq_prep`, `k_idx_score`,
  `k_blockmax`, `k_topk` — the SWA window + compressed KV + indexer top-k.
- **Router/MoE**: `k_route`, `k_hot_mx`/`k_mx_mma` (MXFP4 hot experts), `k_moe_combine`,
  `k_relayout_mx`, `k_act_pairs`, `k_swiglu`.
- **CPU cold experts**: `host_experts_split` / `host_experts`, the `copier` and
  `pf_thread` prefetch threads, `PipeCtx` double buffers; `dg_forward2` overlaps the
  card's chunk with the host's chunk.
- **DSpark**: `k_ds_kv`, `k_ds_attn`, `k_ds_route`, `k_markov`, `k_conf`, `k_argmax`.

## Why it is fast at 510 GB

1. The dense weights live on the card; the **hot experts** are pinned in VRAM
   (`hotmap`/`DHot`), the **cold experts** are computed by the CPU from RAM (`xstore`
   slots), and the two run concurrently (`dg_forward2`).
2. Every layer is a small number of fused kernels (mHC/attention/indexer/route/MoE);
   there is no per-op Python.
3. The CPU/GPU split is calibrated (`dsv41_xcal.py`) against the card and the CPU share.
4. DSpark verifies drafts in the same forward (`dg_forward_split`), amortising the weight
   reads over accepted tokens.

## Adaptation to DeepSeek-V4-Flash K160 on the RX 6700 XT

The K160 is 57.46 GB (dense 8.77, experts 48.70) and the same family of math (mHC,
CSA/HCA + indexer, MoE). The mapping:

| dsv41 | K160 (this repo) |
|---|---|
| Q8 dense kernels | `gemmT8B`/`gemmF16B`/`gemmKB` in `moe_mv.cu` (already validated) |
| mHC kernels | the `deepseek4_ref` mHC math (pre/post/head, sinkhorn 20) |
| compress/indexer | V4 ratios 0/4/128 + indexer top-512 (the V4.1 kernels are the closest reference) |
| MXFP4 hot MMA | IQ2_XXS gate/up + Q2_K down via `gate_upT`/`downT` (validated 2.9e-7/2.2e-7) |
| `host_experts_split` | CPU cold experts from the **xstore 36 GB** slots |
| hotmap | per-layer top-31 expert slots in the 12 GB card (dense 8.77 + ~3.2 GB experts) |
| `dg_forward2` | layer-major 2K-token slabs, GPU chunk B while the host prefetches chunk A |
| DSpark | the 1.3 GB `deepseek4-dspark` file |

The first engine runs the whole model one token at a time as the correctness base
(argmax 201, 4/5 top-5 vs the oracle); the fast path is the dsv41 orchestration:
hot experts + CPU cold + pipeline + graph, then the sparse/low-bit reduction.

## Reducing the RAM requirement with the papers

The 48 GB host cannot hold the 57.46 GB file; the engine must not need it to. In order of
effort/benefit:

1. **Hot plan + cold streaming (now)**: 36 GB xstore cache (5,077/6,880 experts, 0
   fallbacks, byte-identical), the active 6/160 per layer, the cold 26% streamed. The
   dense goes to the card (8.77 GB), so the RAM budget is experts only.
2. **Dense Q8 -> Q6_K/Q4_K (cheap, testable)**: the 8.77 GB dense is 6.60 GB of Q8
   attention + 2.16 GB embedding; re-quantising the attention to Q6/Q4 frees 2-5 GB of
   VRAM/RAM. Validate the top-5 before adopting.
3. **MoESQ-style paired-4:8 sparsity + low-bit experts** (arXiv:2610.02241): keep 4 of
   every 8 expert weights, low-bit code; the paper stores ~0.65x dense FP4. On our IQ2
   experts the sparse storage would be ~0.5x + masks, taking the 48.7 GB expert set to
   ~24-30 GB, which fits the host + card. The serving kernel is Blackwell-only; on
   RDNA2 the 4:8 pattern is a custom int8/int4 sparse dot (the card has INT4/INT8
   vector ops, no sparse tensor cores), so the compute win is the 50% zero skip, not
   tensor cores.
4. **Calibration data selection**: `IST-DASLab/influence_distillation` (arXiv:2505.19051)
   picks the most influential calibration samples for the sparse/quant masks; `MicroAdam`
   (memory-efficient optimizer) and `DarwinLM` (structured pruning) are the fine-tune /
   prune tools if the 160-expert set is pruned further (160 -> 128/96).
5. **KV**: the V4 CSA/HCA already compresses the KV; the V4.1 CED/CSA2 paper
   (arXiv:2609.19969) is the newer KV-reduction design, but at 64K our rot4/compressed
   KV is only ~0.3 GB, so the experts, not the KV, are the RAM problem.

Acceptance for the RAM work: the 64K top-5 chain on the compressed/sparse model, and the
measured RSS/VRAM; no claim until both are shown.

## Borrow list (what to port first)

1. `dg_forward2` pipeline + `host_experts_split` + `copier`/`pf_thread` (the CPU/GPU
   overlap is the biggest structural win).
2. The fused mHC and attention/indexer kernels (the V4.1 `k_compress`/`k_lat`/
   `k_idx_score`/`k_topk` are the closest reference for our V4 4/128 + top-512).
3. `dg_forward_split`/DSpark (amortise the expert reads).
4. `k_q8p`/`k_q8t` (the portable Q8 GEMV) as the shape reference for our `gemmT8B`.
5. The hotmap sizing/calibration (`dsv41_xcal`) for the 12 GB card.
