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
