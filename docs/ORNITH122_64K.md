# Ornith-1.5-122B: real 64K prompt on 12 GB

The 122B is a `qwen35moe` model (H=3072, 48 layers, 256 experts top-8, 12 full-attention
layers every 4th). This note covers the 64K prefill path and its verification. The decode
engine (`test_ornith122.py`) is separate.

## Why the old prefill could not run 64K

`hip_moe/prefill_exact.py` stored the attention K/V as fp32 `[CTX, nkv, hd]` and used
`k_moe_attnT2`, whose score array is capped at `MOE_CTX_MAX = 4096`. At 64K the fp32 cache is
6.3 GB (12 layers) and the kernel is capped, so the allocation tests and the synthetic split-K
kernel were the only 64K evidence.

## The 64K path

`KINDI_PREFILL_ROT4=1` selects:

- `attnKV_rot4` writes the chunk's K/V rows into a 3-bit rotated cache (`(hd/32)*14` bytes per
  32 values). At 64K the cache is **352 MB for all 12 attention layers** (KC+VC); 64K depth is
  no longer a memory question.
- `attn_rows_rot4T` (rep = 32/2 = 16, 512-thread block) runs dense causal attention for the
  chunk: each token reads rows `0 .. pos-1` from the cache and adds its own diagonal from the
  full-precision rotated K/V, exactly as the token engine's `attn_rot4`.
- `gemmKB` (new) runs every dense matrix whose type is not Q8_0/F32 as one launch per matrix
  per 32-token chunk (one warp per row, 8 tokens per weight row). The 122B's dense `qkv`,
  `attn_gate`, `ssm_out` are Q4_K and its shared expert is IQ4_XS; the old per-token `mv4k`
  fallback would have been ~19M launches at 64K.

The layer-major state (`X_all`, `H_all`, `HN_all`) is 3 x 64K x 3072 x 4 = 2.36 GB. With the
two 256-expert buffers (2.1 GB), the dense weights and the 0.35 GB rot4 cache the run fits in
12 GB: after the expert sets at `CTX=4096` the tool reports 7.0 GB free; 64K adds the state
and 0.33 GB of extra KV.

## Verification

- 512 tokens with `KINDI_PREFILL_ROT4=1`: **pos 63 argmax 1203, pos 511 argmax 198** — the exact
  token-engine chain — in 22.25 s (23.0 tok/s, 35.6 GB staged at 1.60 GB/s).
- The rot4 K/V writer and rows kernel are the same ones verified bit-exactly against the token
  oracle in `hip_moe/test_qwen4_batch.py` (1.4e-7), including the rep=16 case (1.4e-7).

## Running it

```
KINDI_MOE_MODEL=E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf \
KINDI_PREFILL_N=65536 KINDI_PREFILL_T=32 KINDI_CTX=65536 \
KINDI_PREFILL_ROT4=1 KINDI_PROBE=63,511,2099,4095,65535 \
python hip_moe/prefill_exact.py
```

The log records the exact layer-major time, the staged GB/s and the probe argmax/top5. The
remaining costs are the 12 full-attention layers (O(N^2) at 64K) and the per-pair expert
kernels; the tiled merged-expert GEMM is the next optimisation.
