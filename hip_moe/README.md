# hip_moe — the MoE engines' native HIP kernels (RDNA2 first)

This folder is HIP-only. It does not modify or replace any NVIDIA source: `kindi/*.cu`, `kindi/spec.py`
and the CUDA engines are untouched. Kernels here are compiled with **CuPy `RawModule`** — the same
substrate the ternary 27B uses (`kindi/spec.py:195-203`) — never through the CUDA transpiler shim.

Why this folder exists: the CUDA-shaped `qx_gpu.cu` path decodes fp16 block scales through a
`union { unsigned short; _Float16 }` that hipRTC compiles to **0.0** on gfx1031, so every Q8_0/K-quant
product is zero. That is a shim artifact, not the card. `tc_hip.cu` (the 27B) already proves the card
decodes and dots correctly when the HIP source is written for it.

## Status

| kernel | shape | format | result |
|---|---|---|---|
| `k_moe_mv8` | 8192×2048 | Q8_0 | exact, 0.078 ms, 229 GB/s |
| `k_moe_mv8` | 2048×4096 | Q8_0 | exact, 0.054 ms, 165 GB/s |
| `k_moe_mv8` | 248320×2048 (head) | Q8_0 | 1.943 ms, 278 GB/s |
| `k_moe_q8` + `k_moe_mv4k` | 512×2048 expert | Q4_K | **integer dot, exact with quantized x**, 0.035 ms |
| `k_moe_q8` + `k_moe_mv4k` | 2048×512 expert | Q5_K | **integer dot, exact with quantized x**, 0.038 ms |
| `k_moe_gate_up` (8 experts, one launch) | 8×(512×2048) + silu·up | Q4_K | **rel 0.000000, max abs 0** |
| `k_moe_down` (8 experts + combine) | 8×(2048×512) | Q5_K | **rel 0.000000, max abs 0** |
| `k_moe_gdn` | 30 GDN layers, one block per V head | fp32 | **rel 0.0000002 over two stateful steps (conv history + recurrent state)**, 41 µs eager launch |
| `k_moe_attn` | 10 attention layers: q/k norms, RoPE(64), KV cache, softmax, output gate | fp32 | **rel 0.0000002 over 5 positions**, 5e-7 after `attn_output`; 23.4 µs/launch at pos 4, 72.3 µs at pos 128 |

A full routed-expert layer (gate+up → q8(h) → down+combine, 4 launches): **0.196 ms, 77.8 GB/s**
over 15.20 MB (the 300 GB/s budget is 0.051 ms) → 7.82 ms/token over 40 layers.

**The gap is launch overhead, measured: 28–31 µs per kernel launch, independent of payload**
(`k_moe_q8` on 8 KB and on 1 KB: 28.0 and 30.9 µs). Four launches per expert layer is ~120 µs of the
196 µs. The fix is the one the 27B already uses: **capture the per-token decode into a HIP graph and
replay it** (the CUDA-graph decoder is what crashes on Windows; hipGraph is not).

Measured with `hip_moe/test_graph.py` (fixed buffers, `hipStreamBeginCapture` → `hipGraphInstantiate`
→ `hipGraphLaunch`):

```
eager layer : 0.126 ms
graph layer : 0.091 ms   (1.4x faster; 167.2 GB/s over 15.20 MB)
graph output vs eager: rel = 0.000000000
40 layers   : eager 5.05 ms/token, graph 3.64 ms/token
```

The graph also removes the eager path's run-to-run variance (0.196 → 0.126 ms between runs). Expert
work is now 3.64 ms/token; the remaining budget for dense + GDN + attention + head at 55–60 tok/s is
~13–14 ms.

Exact = `rel(quant-x) = 0.000000` against the dequantized GGUF tensor dotted with the same
quantized activations; the 0.005 rel against float x is the int8 activation quantization itself.
One expert matrix is only 0.59 MB over 512 warps, so these single-matrix timings are launch/latency
bound — the fused all-experts launch is the next step. Q6_K (type 14) needs a per-16 activation sum;
it is not used by this file's experts.

## How the CUDA engine does it (what the HIP path must match or beat)

Read from `kindi/qwen4exp_gpu.py` + `kindi/qwen4exp_cache.py`:

- `layer()`: mixer(attn pre-norm) → **GDN** (30 layers) or **attention** (10) → residual write;
  mixer(ffn pre-norm) → `moe()` → residual write.
- `moe()`: router GEMV (`ffn_gate_inp`) → softmax → top-8 → renormalize → `experts()`; shared expert
  (`ffn_gate_shexp`/`up`/`down`) with a sigmoid gate; `out + sg * sh`.
- `experts()` (host-grouped): hot/CPU split, per-expert descriptors, int8 activations, expert GEMMs,
  combine in slot order.
- `_experts_dev()` (P4, the design to beat): `k_moe_sort` groups `(token, slot)` pairs on the card into
  a tile list → `quant256` → two `xmm_tile` (gate, up) → `silu_mul` → `quant_dn` → `xmm_tile` (down) →
  `combine`. No host round trip; ~9 launches per layer.
- `mv()`: T=1 → `k_dense8`/`k_dv8`; prompt → dequant + GEMM.
- `head()`: mixer + `mv("output.weight")`.

Mapping to this folder:

| CUDA | HIP (here) |
|---|---|
| `k_dense8` / `k_dv8` (Q8_0 dense) | `k_moe_mv8` — **done, exact** |
| `k_moe_sort` + `xmm_tile` gate/up + `silu_mul` | `k_moe_gate_up` — next (Q4_K/Q6_K + `sdot4`, fused) |
| `xmm_tile` down + `combine` | `k_moe_down` — next (weighted combine in the epilogue) |
| `k_gdn` | `k_moe_gdn` — next (one block per V head) |
| `k_att_*` | reuse the ternary engine's `k_att_p8`/`k_att_pro` |

## RDNA2 levers (audit of the box: gfx1031, 40 CUs / 20 WGPs, wave32, 128 KB LDS/WGP, 384 GB/s)

Source: `6700xt box and ref.txt` (hipcc 7.16, clang 23, `HSA_OVERRIDE_GFX_VERSION=10.3.1`, 5600X + 48 GB DDR4-3000).

- **Signed/unsigned dots, measured on this toolchain (hipcc 7.16 / clang 23, gfx1031)**: `udot4`,
  `sdot4` and `sudot4` all compile and give the right answer (probe: bytes 1..4 · 1,1,1,1 = 10);
  **`sudot8` does not compile** with the documented signature. Throughput measured in the ternary work:
  `udot4` 11.9 T MAC/s, `sdot4` 7.8 T MAC/s. So the kernels use **`udot4` with the +128 bias and the
  digit-sum correction** (`tc_hip.cu`'s `td_dot4u`), and `sdot4` as the fallback. The audit's
  "`sdot4` not listed" does not apply to this compiler: it works.
- **Buffer-load-to-LDS (RDNA2 only)**: `__builtin_amdgcn_raw_ptr_buffer_load_lds` /
  `struct_ptr_buffer_load_lds` move global data straight into LDS, skipping VGPR staging. Use it for
  prefill GEMM tiles, Q4/Q8 weight staging and attention K/V; **not** for batch-1 GEMV, where each
  weight byte is consumed once.
- **Cache policy** via the buffer-load `aux` argument: streaming (SLC=1) for the weight stream, normal
  LRU for scales and KV pages. Never force non-temporal on everything; measure each.
- **Wave32 compaction**: `ballot_w32` + `mbcnt_lo` pack active `(token, slot)` pairs without LDS or a
  barrier — fold the CUDA engine's `k_moe_sort` into the expert kernel's prologue.
- **LDS budget**: 64 KB/block, 128 KB/WGP, 256 VGPRs/thread. Tile sizes are chosen against these, not
  against the theoretical LDS total.

## Plan (targets: 55–60 tok/s decode, 900+ tok/s prefill, original Q4_K/Q6_K weights)

1. `k_moe_mv8` — done. Q8_0 dense GEMV.
2. `k_moe_mv4k` / `k_moe_mv6k` — Q4_K/Q6_K expert GEMV (8 routed experts/layer), decoded with the
   `qwen4exp_quant.py` block formulas and `sdot4` (int8 activations, +128 bias correction as in
   `tc_hip.cu`'s `td_dot4u`).
3. `k_moe_gdn` — Gated DeltaNet recurrence, one block per V head, state in registers (30 of 40 layers).
4. Attention for the 10 full-attention layers, reusing the ternary engine's `k_att_p8`/`k_att_pro`.
5. Placement with `kindi/moe.py`: `min_card = 8` experts/layer resident, the rest fetched per layer
   into `CardCache`-style slots from the mmap; `disk` only when RAM cannot hold the file. **No
   preloading the whole expert set.** No ternary conversion.
6. MTP k=2 from the in-file `blk.40`.
7. Every step goes through `tools/flow_trace.py` (device / idle / host per kernel) before it is kept.
