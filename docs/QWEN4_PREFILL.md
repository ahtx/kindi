# Qwen4 / Qwen3.8-Flash-Next batched prefill (qwen4exp)

This is the batched prefill path for the `qwen4exp` family (Qwen4-35B-A3B, Qwen3.8-Flash-Next
REAP). It replaces the token-at-a-time prefill (12-15 tok/s) with a layer-major, slab-batched
engine. The token engine (`hip_moe/test_qwen4.py`) remains the decode path and the correctness
oracle.

## Files

| file | role |
|---|---|
| `hip_moe/prefill_qwen4.py` | chunked (T=32/64) layer-major prefill, all 256 experts, rot4 + QSA rows; the reference implementation |
| `hip_moe/prefill_qwen4_slab.py` | slab prefill: one launch per matrix per 4K-token slab, GPU QSA selection |
| `hip_moe/test_qwen4_batch.py` | unit tests: every batched kernel against its token oracle |
| `hip_moe/moe.py` | wrappers (`gemmT8B`, `gemmT32B`, `rmsq8gT`, `hc_*T`, `ple_*T`, `attnKV_rot4`, `attn_rows_rot4T`, `route_list`, `combineT_list`) |
| `hip_moe/moe_mv.cu` | the kernels |

## Design

- **Layer-major.** For each layer the whole prompt's slabs are run before the next layer. The
  layer's 256-expert set is read from the GGUF once (two device buffers, uploaded one layer
  ahead by `LayerStreamer`) and every token of the layer runs against it. No expert is read
  during decode from disk.
- **Slabs.** The dense path is one big-T GEMM launch per matrix per slab (`gemmT8B` for Q8_0,
  `gemmT32B` for F32; grid `(rows, ceil(T/32))`, one weight row read per 32 tokens). The chunk
  engine used `gemmT8` with T<=32, i.e. one launch per 32 tokens, which made the prefill
  host-launch-bound (~0.3 ms/launch on this box).
- **Experts.** `route` produces slot-sorted (slot, token, weight) pairs; `gate_upT`/`downT`
  run one launch for the whole slab. `route_list` additionally stores each token's pair
  positions and `combineT_list` sums a token's picks in ascending slot order, so the slab path
  is bit-equal to the chunk path. `downT` uses the 8-row/256-thread kernel for large pair
  counts (the 16-lane `downT16` form is 5x slower above ~32 pairs; it stays for decode's 8).
- **GDN.** One `gdnT` launch per slab advances the delta-rule state and conv history across the
  slab. Verified bit-identical to T=1 calls.
- **Attention.** `attnKV_rot4` writes the slab's K/V rows (norm+RoPE+rotation+3-bit
  quantisation), `attn_rows_rot4T` attends the per-token row lists. The self token is taken
  from the block's full-precision rotated K/V, exactly as the token kernel does; taking it from
  the 3-bit cache was a 14-18% error.
- **QSA selection.** Up to 2,048 visible tokens the mask is dense causal (NR=0). Above it the
  indexer keys are kept in a device `[CTX, dk]` buffer per attention layer; block keys are
  `mean` of 4 raw keys, RMS, RoPE at the block start; scores are
  `sum_heads relu(q . bk) / sqrt(dk)`; `torch.topk(512)` gives the selected 4-token blocks;
  the tail (0-2 tokens) is appended and the self token is added by the attention kernel. This
  is the reference `qsa_mask` selection. It runs on the GPU through torch views of the CuPy
  buffers (`torch.as_tensor(cupy, device='cuda')` shares memory; this CuPy build has no
  DLPack import, so `torch.as_tensor` is the interop path).
- **Shared-expert gate is F32.** `ffn_gate_inp_shexp` is F32, so `gmv` reads the fp32 branch
  input, not the q8. In a layer-major pass the fp32 x2 must be computed in the mixer pass (and
  stored per token); reading it later from a single-chunk buffer silently corrupts every token
  but the last chunk. This was the 21% divergence at layer 0.

## Verification

- `test_qwen4_batch.py`: all glue kernels bit-exact; rot4 rows attention 1.4e-7 (dense) and
  2.4e-7 (QSA) vs the token kernels; KV cache bit-exact.
- `prefill_qwen4.py` with T=32 and with T=1 chunks: **bit-identical at every one of the 40
  layers and in the logits** on a 64-token prompt (after the F32 shared-gate fix).
- 2,100-token prompt: argmax **279** at pos 2099, the same token the verified token engine
  produced, with the QSA path active above 2,048. After the self-row fix below, the slab and
  the chunk engines (both fixed) agree on argmax 279 and top-4 `279, 430, 1782, 198`; their
  logits have cos 0.995 (the residual is GPU `torch.topk` vs CPU `argpartition` selecting a
  few different blocks, not a math difference).
- Self-row test: the QSA unit test now adds the query's own position to the row list and
  still matches the token kernel (2.4e-7).
- 64-token prompt vs the fp32 CPU reference (`KINDI_TAP`): top-1 **1203** and top-3
  (1203, 6645, 9966) match; layer-0 relative error 1.1e-2, growing to ~2e-1 by layer 39 as the
  q8/int8 trajectory separates from fp32. The token engine's *plan* mode was 1.9e-1 at layer 0
  and 7.4e-1 at layer 39 (it drops experts outside its resident set), so the all-expert
  prefill is the faithful path.

## Measured (RX 6700 XT 12 GB, Ryzen 5 5600X, 48 GB, NVMe)

| path | 64 tokens | 2,100 tokens | 64K |
|---|---:|---:|---:|
| token engine (prefill) | ~0.05 s/token | ~12-15 tok/s | not runnable in reasonable time |
| chunk T=32 | 7.5 tok/s (stream-bound) | 58.6 tok/s | stopped at layer 6 (~50 s/layer, CPU QSA) |
| chunk T=64 | - | 59.7 tok/s | - |
| chunk T=64, downT fix | - | 66.6 tok/s | - |
| slab 4096, GPU QSA (BF16 fixed), 32-token MoE | - | **89.6 tok/s** (mixer 16.6 s, moe 2.6 s) | **258.6 tok/s in 253.4 s** (mixer 171.0 s, moe 80.0 s, wait 2.3 s) |

The 64K run (65,536 ids from `docs/A3B.md`, 4,096-token slabs) uses 8.8 GB of the 12 GB card
(3.1 GB free): H_all 2.15 GB, slab buffers ~1.6 GB, dense weights ~1.4 GB, the two expert
buffers 1.18 GB, indexer keys 335 MB, rot4 KV 294 MB. With the 32-token factored MoE it is
**253.4 s = 258.6 tok/s** (mixer 171.0 s, MoE 80.0 s; MoE 242 s per-pair, 180.6 s at 8 tokens),
probes pos 2099 **279**, pos 4095 **6481**, pos 65535 **321**. The mixer (attention + dense) is
now the larger half; the 32-token MoE decodes each weight block once for 32 pairs.

At 2,100 tokens the slab mixer is 11.5 s and the MoE 7.7 s. The remaining prefill cost is
(a) the per-pair expert kernels (about 48 TB of expert-tile reads for 64K because every pair
re-reads its expert tile; a merged-expert GEMM that reads each expert once per layer is the
next big win) and (b) the rot4 rows kernel re-reading the same 2K rows once per token
(a multi-token K/V tile would share the dequantisation across tokens).

## REAP-288 64K

`qwen3.8-flash-next-reap-288-Q4_K_M.gguf` (83.8 GB) is the same `qwen4exp` engine with
48 layers, H2560, 24 heads / 2 KV, hd256, **288 experts top-10**, fd640, and 262K
context. Its types are Q4_K (568), Q6_K (49), Q8_0 (48), Q5_0 (146) and F32/BF16;
`gemmKB`/`moe_block_acc` already decode Q5_0 (6), and the 32-token `k_moe_gemm_k32` /
`r2` path covers the expert types 8/12/14. The slab run is:

```
KINDI_MOE_MODEL=C:\models\qwen3.8-flash-next-reap-288-Q4_K_M.gguf
KINDI_PREFILL_N=65536 KINDI_SLAB=2048 KINDI_MOE_K32=1 KINDI_MOE_RT=2
KINDI_PROBE=63,511,2099,4095,65535
```

**Measured: 65,536 tokens in 1,079.93 s = 60.7 tok/s** (mixer 698.0 s, MoE 380.2 s,
wait 1.6 s), probes **1203/198/279/6481/321** ? the same chain as the other engines and
slightly faster than REAP-320 (58.5). The per-expert bytes are 0.92 MB gate + 0.92 MB up +
1.74 MB down = 3.58 MB; 288 experts/layer is 1.03 GB, so the two resident expert buffers
fit like the REAP-320 ones (1.18 GB).

## Flash-Next / REAP-320 coverage

The slab engine also runs the 48-layer, 320-expert top-10 Flash-Next REAP file: the attention
kernel now supports `rep=16` (32 q heads, 2 KV heads) with a 512-thread block and a 16-warp
reduction, and `moe_block_acc` has IQ4_NL (20) and Q2_K (10) decoders. `qwen4exp_quant` gained
the Python Q2_K decoder for the Q2_K token embedding. Both decoders are 1.9e-7 against their
references (IQ4_NL vs the repo decoder, Q2_K vs the `gemma4.cu` layout); the rep=16 attention
is 1.4e-7 against the token kernel. A 64-token REAP-320 prefill gives argmax 1203.

## Merged-expert pass: 8 tokens per warp

The 32-token `k_moe_gemm_k32` decodes one 32-value block of a Q4_K/Q5_K/Q6_K/Q8_0 row **once**
(`moe_kdecode32`) and applies it to 32 pairs with 32 independent accumulators. It is bit-equal to
`moe_block_acc` per token (tests: gate/up/silu maxabs 0, down maxabs 0) and cut the 64K MoE to
77.4 s. The 8-token `k_moe_gate_up_multi8`/`k_moe_down_multi8` remain the fallback for other
types (IQ1/IQ2/IQ3/IQ4). The pair list is slot-sorted, so a tile is (expert, pair offset); the
weight row is read once for up to 8 pairs and the 16 independent accumulator chains give the
sdot4 chains ILP. On fixed inputs the kernels are **bit-equal** to `gate_upT`/`downT`
(`gate_up maxabs 0`, `down maxabs 0`), and the MoE on the 2,100-token prompt drops
**8.4 -> 5.8 s**. `KINDI_MOE_MERGE8=0` keeps the expert-batched per-pair kernels as a fallback.

A 32-token version was tried first and was slower (7.7 -> 9.0 s): 64 live floats/lane spill.
The 8-token form is the usable point without a shared-memory tile. A shared 32x32 weight x
activation tile with K slicing remains the next step for the full weight-once-per-expert pass.

## Row-tiled 16-token expert kernel (bit-equal, 1.3-1.8x)

The 32-token form keeps one row per warp and reloads the activation block for every row, so
each `sdot4` consumes one activation load. The raw `sdot4` ceiling measured on the 6700 XT is
**16.6 TMAC/s**; the k32 kernel runs at ~1.1 TMAC/s, so the activation loads/issue dominate.
`k_moe_gemm_k32r2` gives a warp **two rows x 16 tokens**: each lane decodes its block b for
both rows once and applies it to the 16 tokens, so one activation word feeds two rows. The
per-lane block order and the warp reduction are unchanged, so the output is **bit-equal** to
the per-pair path (maxabs 0 for a Q5_K gate and a Q6_K down, `per_pair` 0 and 1). The tile
builder uses step 16 and `KINDI_MOE_RT=2` selects it; `0` keeps the 32-token form.

Measured on one real Qwen4 layer-0 expert, 2,048 pairs, GPU otherwise idle:

| matrix | k32 32-token | k32 16-token | r2 16-token | speedup |
|---|---:|---:|---:|---:|
| gate Q5_K 512x2048 | 1.94 ms | 3.36 ms | **1.08 ms** | **1.80x** |
| down Q6_K 2048x512 | 3.02 ms | 5.98 ms | **2.28 ms** | **1.32x** |

The end-to-end 64K re-run with `KINDI_MOE_RT=2` is the remaining measurement; the 16-token
tiles double the number of (expert, tile) groups, which the L2 absorbs because the tiles of
one expert are adjacent in the list.

Run-to-run note: the GPU QSA selection (`torch.topk`) is not bit-stable across runs when
several blocks tie near the cutoff; the argmax/top-4 have been stable, but the last logits can
move by ~1e-1. The kernel-level tests use fixed inputs and are bit-exact.

## Bugs found and fixed

- Split-K rot4 combine must unrotate V once (was NaN/garbage for 512-token chains).
- `k_moe_attn_rows_rot4T` must use the full-precision self K/V, not the quantised cache row.
- The shared F32 expert gate must be computed where x2 is live (see above).
- `downT16` is a decode-only shape; using it for prefill pairs cost 5x on the down projection.
- The slab QSA hardcoded `gemmT8B` for the indexer q/k projections, but Qwen4's indexer is
  **BF16 (30)**, so the selection above 2,048 was reading the wrong bytes. Fixed with
  `k_moe_gemmBF16B` (bit-equal to `bf16mv`) and routing the indexer through `gmv`; the fixed
  slab at 2,100 matches the chunk engine's top5 (`279,430,1782,198,1040`, cos 0.9959).
- The shared expert is now computed in the MoE pass from the q8 x2 (the F32 `sh_g` gate is
  stored in the mixer), so the full-prompt `YSH` buffer is gone; that is the 655 MB that lets
  REAP-320 (H=2560, hc=4) fit at 64K.
- QSA `rows` exclude the self token; the tail ends at `pos-1` and the kernel adds the diagonal.
  A selected block can contain the query itself (when `pos+1` is divisible by 4); the rows
  kernel now skips any row `>= pos`, so the exact diagonal is added once, not twice.
- Qwen4's `ple` conv history is a virtual `cat(prev, cur)` with dilation `ngram_size`; the
  batched `ple_convT`/`ple_pushT` were verified bit-exact against the per-token kernels.
