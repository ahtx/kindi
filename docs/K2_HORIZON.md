# K2-Horizon (k2-horizon) port

K2-Horizon is IFM's model family (0.9B/3.7B/7B/32B/36B MoVA). The 36B GGUF in this repo is
`E:\K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf` (22.4 GB, Q4_K/Q6_K/F32 only). The architecture is a
Llama-style decoder with three changes:

- **group RMSNorm**: reshape the hidden dim into `attention.group_norm_groups` (2) slices, RMS
  each slice, then multiply by the one full-length weight;
- **softplus output gate**: `gate = log2(1 + 2^(attn_gate x))` (softplus with beta = ln2),
  applied to the attention output before `o_proj`;
- **MoVA** in the sparse layers: `V = Σ_k w_k · silu(W_k x)` over 4 of 64 value experts, Q/K
  untouched. The router is sigmoid, the bias affects selection only, and the weights are the
  unbiased sigmoids normalized and scaled by 2.5 (llama.cpp `build_routed_value`).

The FFN is 3 dense layers then 100-expert top-8 sigmoid MoE (normalized, ×2.5) plus one shared
expert. KV layout is the standard GQA cache (32 q heads, 8 KV, head 128), so the rot4 codec
applies unchanged.

## Files

| file | role |
|---|---|
| `kindi/k2horizon_ref.py` | fp32 CPU oracle (the llama.cpp `k2-horizon.cpp` semantics) |
| `hip_moe/test_k2horizon.py` | token engine on the HIP kernels (fp32 KV, short context) |
| `hip_moe/moe_mv.cu` | `k_moe_attn_plain` (no QK norm), `k_moe_softplus_mul` (`log2(1+2^x)`) |

## Tiled attention plan (RDNA2, no matrix units)

The rows kernel is bandwidth- and latency-bound because one token per block re-reads the
prefix K/V: ~1.9 TB (K+V) per layer at 64K, ~10 s just at 384 GB/s, plus ~3.4 s of FP32
compute at 13.21 TFLOP/s, against 70 s measured. The fix is a flash-style tile, not a
wider bus:

- 16-32 queries per block, K/V tiles of 64-128 positions in **LDS** (64 KB/block; a 128 x
  128 fp32 K/V tile is 128 KB, so use 64-position tiles or fp16), rot4-dequantised once
  and shared by the block's query heads; online softmax in registers.
- HIP wave32 only (gfx10 does not support 64-thread HIP waves); `sdot4` for the int8 path,
  `V_FMA_F32` (or packed FP16 at 26.43 TFLOP/s) for the dot products.
- Global->LDS via the RDNA2 buffer-load builtins to avoid VGPR round-trips; 96 MB Infinity
  Cache holds the 2.8 GB 64K KV only as a stream, but a 2K-token slab's K/V (1.8 MB) fits
  L2, so slab-local tiles are cache-resident.
- Target: 3-5 TFLOP/s effective -> 64K in 6-12 min (vs 56 min), a 5-10x improvement; this
  is the prerequisite for any 512K attempt, not a quant change.

## Measured real 64K prompt

The first full run finished on the 12 GB card:

```
k2 slab: 65536 tokens in 3600.07 s = 18.2 tok/s (mixer 3346.4 s, ffn 244.3 s, 0.00 GB staged)
row 63    4327  top5 [4327, 3778, 64, 51623, 46]
row 511     93  top5 [93, 200, 645, 4, 293]
row 2099  1888  top5 [1888, 2820, 2141, 84034, 795]
row 4095   739  top5 [739, 384, 1085, 330, 525]
row 65535  222  top5 [222, 19, 6553, 293, 1685]
```

The mixer is 93% of the time (48 full-attention layers; the FFN is 244 s), which is
exactly the kernel-bound profile in the roofline: ~0.5 TFLOP/s against 13.21 TFLOP/s FP32.
The 18.2 tok/s is the faithful Q4_K_M 64K prefill; the IQ2_M/Q2_K quants are for decode
where the whole model fits, not for this 64K KV. The tiled attention is the next 5-10x.

## Attention roofline at 64K

QK + AV over 64K is ~1.7 PFLOP for the 48 layers (32 q heads x 128 dims x N^2/2 x 2 x 48).
At the card's ~13 TFLOP/s fp32 the floor is ~130 s; the current rows kernel runs ~0.5
TFLOP/s (70 s/layer, ~56 min) because it processes one token per block and dequantises the
rot4 K/V for every block. The 192-bit/384 GB/s bus is not the limit; the kernel is. A
flash-style tiled kernel (16-32 queries per block, shared K/V rot4 tiles, online softmax)
at 3-5 TFLOP/s would put 64K at 6-12 min, a 5-10x improvement. 512K is 64x the 64K
attention work (~109 PFLOP) and the KV is 22.4 GB; it is a 24 GB+ card or host-KV project,
not a 12 GB target.

## Canonical source and model card

The GGUF on disk (`E:\K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf`) is from
`NANI-Nithin/K2-Horizon-MoVA-36B-A4B-GGUF`, quantized from the IFM BF16 GGUF. Its
metadata matches the model card exactly: `k2-horizon`, 48 layers, H2560, 32 heads / 8 KV,
head 128, 100 routed experts top-8 + 1 shared, 64 value experts top-4, 3 leading dense
layers, 512K context, rope base 1e7, group RMSNorm 2, softplus beta=ln2 gate, untied
embeddings (`output.weight` present). The card confirms the architecture and notes the
MBZUAI-IFM llama.cpp fork (`model/K2Horizon`) as the loader; the semantics in this repo
were taken from that fork's `k2-horizon.cpp`.

Quant choice on the 12 GB card: Q4_K_M is 22.4 GB and must stream/split; the repo's
**IQ2_M (~11 GB) and Q2_K (~10 GB) fit entirely in 12 GB VRAM**, which is the fast decode
option (all experts resident). The 64K correctness chain is quant-independent at the
top-5 level; the Q4_K_M run is the faithful one. The chat template is in the GGUF
(`tokenizer.chat_template`); generation uses temperature 1.0, top_p 0.95 and high reasoning.

The native context is **524,288**. At 64K the rot4 KV is 2.8 GB; at 512K it is ~22.4 GB
(48 layers x 8 KV x 128 dims x 56 B / 32 values x 2), which does not fit next to the
weights in 12 GB. A 512K path therefore keeps the raw ring/host KV in the 48 GB of RAM and
lets the rows kernel read host tiles, or uses a smaller quant and a 24 GB+ card. 64K is the
current verified target; 512K is the next memory-engineering step, not a kernel change.

## Validation

Token `[4]` through the token engine vs the CPU oracle:

```
gpu  top5 [13, 15, 27, 19, 200]
ref  top5 [13, 15, 27, 19, 17]
rel 8.78e-2   cos 0.996963
```

The top-4 is identical; the residual is the engine's q8 activations over 48 layers. The first
comparison used plain `log(1+e^x)`; the reference code (`gate = log2(1+2^x)`) exposed that my
gate was missing the beta=ln2 scaling, which flips the output (at x=0 the gate is 1.0, not
0.693). Both the oracle and the kernel now use the beta=ln2 form.

## Slab prefill and validation

`hip_moe/prefill_k2.py` is the layer-major slab prefill: the MoVA value experts and the 100 FFN
experts are loaded once per layer and the routed pairs are batched through the same 32-token
`gemm_k32`/`combineT_list` path Qwen4 uses (`combineT_list_silu` for the value experts). The
`hd=128` plain rot4 writer/rows pair (`attnKV_rot4_plain`, `attn_rows_rot4_plain`) has a
4-values-per-lane warp rotation and a 4-row shared K/V tile; its accuracy on random input is
rel 0.122 vs the fp32 attention, the same order as the established hd=256 rot4 codec (0.161).

On token [4] the slab gives **top5 `[13, 15, 27, 19, 17]` ? exactly the CPU oracle** (the token
engine's fifth was 200; the slab's batching is closer to the fp32 reference).

The first 64K attempt hung before the layer loop: the embedding loader sliced the model mmap
with an open end (`mm_[off:]`), which copies the whole remaining 22 GB file for every unique
token (8.5 s for a single token). The read is now bounded to the row
(`mm_[off:off + row_bytes]`); the 65,536-token prompt embeds in **12.0 s**. A 128-token slab
through the tokenizer path (all 48 layers) runs in **11.92 s** (mixer 0.6 s, FFN 0.7 s,
the rest the first per-layer MoVA/expert loads); the slab is 10.7 tok/s there because the
2,048-token slab is almost empty, not because of the kernels. The real 64K run is in flight.

## 64K path

- The 36B has **48 full-attention layers** (no GDN/MoE hybrid), so a 64K prefill is
  O(N²): ~830 TFLOP for attention plus ~340 TFLOP for the active experts. At the current rows
  kernel's ~0.1-0.2 TFLOP/s that is a multi-hour run; a faster full-attention kernel is needed
  before claiming 64K.
- The rot4 cache is 2.8 GB at 64K (8 KV heads × 56 B/32 × 2 × 48 layers).
- The existing `attn_rows_rot4T`/`attnKV_rot4` assume `hd=256`; K2 has `hd=128, rep=4`, so a
  plain (no QK norm) `hd=128` variant of both is the next kernel.
- The token engine's 9.8 s/token is per-token expert uploads; a layer-major slab engine that
  keeps the 100 FFN experts (380 MB) and 64 value experts (94 MB) resident per layer, with the
  routed pairs batched through `gemm_k32`/`combineT_list` (the same path Qwen4 uses), is the
  prefill design.

## Status

The engine's semantics are ported and validated against the fp32 oracle at cos 0.997. The 64K
prefill needs the `hd=128` plain rot4 attention and a layer-major slab, then a multi-hour run.
