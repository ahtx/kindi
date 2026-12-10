# DeepSeek-V4-Flash (`deepseek4`) port

Model on disk: `E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf`
(57.5 GB, 1,328 tensors). Reference implementation: llama.cpp `c81901a57`,
`src/models/deepseek4.cpp` (1,501 lines) and `src/llama-graph.cpp:2060` (`build_moe_ffn`).
The drafter file is `E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-...-ROCm.gguf`
(`general.architecture: deepseek4-dspark`, 32 tensors, 1.3 GB).

Published architecture: **DeepSeek-V4: Towards Highly Efficient Million-Token Context
Intelligence**, arXiv:2606.19348 (V4-Flash: 284B total, 13B activated, 1M context, CSA+HCA,
mHC, sqrtsoftplus, hash routing, FP4 routed experts, MTP). The V4.1 report
(arXiv:2609.19969) is a different, newer architecture (CED/CSA2) and does not describe this
file. The V4 report's MoE kernel "fully overlaps computation, communication, and memory
access"; that is the streaming contract this engine has to implement.

## Memory: stream, never resident

The 57.5 GB file must **never** be loaded fully into RAM or VRAM on this machine. The engine
keeps only:

- the dense trunk resident: attention q/kv/output projections, HC matrices, norms,
  embeddings and the output head (roughly 6-10 GB at the file's Q8/F16 mix), and
- one layer's routed-expert slot set on the GPU (6 of 256 experts, ~2.2 GB per layer at
  IQ2_XXS/Q2_K; the 12 GB card holds the dense part plus the current/next layer's slots),
- a bounded host expert cache (a few GB) that is refilled by streaming.

Every routed expert tensor is read once per (layer, token) from the NVMe at 2.4 GB/s
(~2.2 GB/token, ~0.9 s/token floor) into a double-buffered slot while the GPU computes the
previous layer. No `mmap` residency of the whole file, no page-cache dependence and no
`--no-mmap` load: the loader must use explicit reads (direct I/O on Windows/Linux or the
existing `kindi/xstore.c` store) into fixed slots, with eviction, so the resident set is
bounded by design. This is the same contract as the 122B Kindi engine: layer-major slabs,
hot/shared weights resident, only the routed experts streamed.

At 64K the KV-side state is tiny (raw ring 128, one compressed row per 4 or 128 tokens), so
the streaming experts, not the cache, are the memory problem. The `dsv41` engine's `stream`
mode (`xstore.c`, direct I/O into a RAM cache) is the reusable piece; the `deepseek41`
architecture in that engine is not.

## Why the dsv41 engine is not this model

`kindi/dsv41.py` / `dsv41_cpu.c` implement **DeepSeek-V4.1-Flash (552B)** with engram/PLE
tables and MXFP4 (type 39) experts. This file is the smaller **DeepSeek-V4-Flash**:

- GGUF type 16 (IQ2_XXS) expert tensors and type 26 in places, not MXFP4. The dsv41 loader
  rejects it (`docs/MOE_AMD_FINDINGS.md:2614`).
- Different tensors: `hc_*` hyper-connections, `attn_compressor_*`, `indexer*`,
  `ffn_gate_tid2eid`, `exp_probs_b`, no engram/PLE.
- `dsv41` reads `deepseek41.*` metadata keys; this file is `deepseek4.*`.

It needs its own engine. The llama.cpp graph above is the semantic reference.

## External code assessment (2026-12)

| repo | what it is | useful here? |
|---|---|---|
| `IST-DASLab/MoESQ` (Apache-2.0) | joint paired-4:8 sparsity + NVFP4 W4A4, compressed-tensors checkpoints + patched vLLM, SM100/SM120 sparse tensor cores; supports Qwen3.8-Flash-Next | **not runnable on the 6700 XT** (no Blackwell sparse tensor cores, no CUDA, no GGUF); useful as a compression reference only. It does not wrap K2-Horizon or DeepSeek-V4. |
| `IST-DASLab/influence_distillation` | influence-function data selection for training | no (training data curation) |
| `IST-DASLab/ScalableMNN` | linear-time mechanistic neural network ODE solver | no (scientific ML, not LLM inference) |
| `IST-DASLab/DarwinLM` | evolutionary structured pruning + post-training | no (training/compression; our checkpoints are already pruned/quantized) |
| `IST-DASLab/MicroAdam` | memory-efficient adaptive optimizer | no (training) |
| `oldnordic/ROCmForge` (GPL-3.0) | Rust HIP inference engine: RDNA2 DP4A, flash attention, KV cache, GPU decode graph, MoE VRAM paging, Q4_0/Q4_K/Q6_K/Q8_0, Qwen/Gemma | **yes as a reference** for the K2 tiled attention and the DeepSeek decode graph. No Q5_0, no DeepSeek/K2, and GPL-3.0 means study/port ideas, not copy wholesale. |
| `HiImSunny/ROCmForge` | agentic multi-agent CUDA-to-HIP porting swarm (Python, no license, 0 stars) | not a runtime; an optional porting assistant, not on the critical path |

The only directly useful inference reference is `oldnordic/ROCmForge`; the DeepSeek/K2
kernels still have to be ours (types, layouts and the streaming store are model-specific).

## Council verdict on the 60 tok/s / 2,000 tok/s contract

Three independent voices (Skeptic, Pragmatist, Critic) plus the architect, with the real
RDNA2 data (no matrix units; wave32; 64 KB LDS/block, 128 KB/WGP; 16 KB L0/CU, 128 KB L1,
3 MB L2, 96 MB Infinity Cache; 192-bit/384 GB/s; PCIe 4.0 x16 = 256 Gbit/s = 32 GB/s;
FP32 13.21 TFLOP/s, FP16 26.43): the **60 tok/s single-stream decode target is not
physical** on a 12 GB card with this dense trunk.

- All-VRAM floor is 4.8 ms/token (208 tok/s), but the dense attention + output head (~7.7 GB)
  must stay on the card; ~4.3 GB of experts fit (~14 of 160 per layer), so 70-80% of the
  1.83 GB/token must cross PCIe/RAM.
- 100% PCIe at 32 GB/s is 57 ms/token (17.5 tok/s); at a realistic 30-50% hot residency it
  is 31-44 ms (23-32 tok/s) with zero compute and zero misses. The voices put the honest
  base at **15-20 tok/s**, 25-35 only with a perfect hot plan, and 30-50 only as
  **DSpark-amortised** throughput.
- The 2,000 tok/s prefill target needs ~26 TFLOP/s int8 for the 850 TFLOP of MoE; the
  measured 2 TMAC/s gives ~300 tok/s. 400-800 tok/s is the realistic slab target; 2,000 is
  the stretch that requires the shared-memory 32x32 tiled GEMM near the int8 dot peak
  (measured 16.6 TMAC/s on this card).
- The 60/2,000 figures stay as **stretch/upper-bound**, not acceptance numbers. Acceptance:
  base decode >=15 tok/s at 64K, >=30 tok/s with DSpark, prefill >=400 tok/s, all
  top-5-validated; then measure the hot-plan hit rate and scale.

## Performance contract (beat the starters)

The community streaming engines are the floor, not the target:

| engine | decode | prefill | notes |
|---|---:|---:|---|
| colibri, 284B official | 0.93-1.24 tok/s (32-63 GB CPU), 1.5-1.6 tok/s (CUDA) | 3,324-token prompt in 90 s (~37 tok/s) | per-token expert streaming, CPU/Vulkan/CUDA; no layer-major slab |
| deepseek-v4-in-c | 1.62-1.74 s/token with GPU (~0.6 tok/s) | n/a in the README | 3.2 GB RSS, correctness-first |
| existing CPU methods | 12+ tok/s | 400+ tok/s | the bar on the CPU side |
| **this engine on the 6700 XT** | **>= 60 tok/s (5x the CPU bar)** | **>= 2,000 tok/s (5x)** | dense + hot plan in VRAM, warm in 48 GB RAM, cold on NVMe; layer-major slab + 32-token HIP MoE |

The exact split measured from the GGUF (not guessed):

| part | bytes | detail |
|---|---:|---|
| dense trunk | **8.77 GB** | Q8_0 attention 6.60 GB, F16 token_embd 2.16 GB, F32/I32 11 MB |
| experts | **48.70 GB** | gate+up IQ2_XXS 29.76 GB, down Q2_K 18.94 GB |
| total | **57.46 GB** | 1,328 tensors; `tid2eid` values are 0..159 |

The routed experts are 6 of **160** per layer, 43 layers. Gate/up are IQ2_XXS (2.16 MB per
expert each), down is Q2_K (2.75 MB), so one token's route is 6 x 7.08 MB x 43 = **~1.83 GB
of expert bytes**. The full expert set is 43 x 160 x 7.08 MB = **48.70 GB**. RAM 48 GB +
VRAM 12 GB = 60 GB, so the file fits with ~2.5 GB headroom: 8.77 GB of dense in RAM leaves
~39 GB of RAM for experts, and the card holds the remaining ~9.5 GB of experts (about **31
experts per layer**) as the hot plan, plus workspace and the KV state. The alternative split
(dense on the card, 11 experts/layer hot) is worse for the MoE; measure both.

12 tok/s is ~22 GB/s; the 5x target (60 tok/s) is ~110 GB/s. The card's ~384 GB/s HBM plus
PCIe 4.0 x16 (~32 GB/s) can serve that only if most active bytes come from VRAM, so the
hot-expert plan is the whole game: calibrate the routing on the prompt, pin the top ~31
experts per layer on the card, keep the rest in RAM, and let only the cold tail hit the
NVMe. 2,000 tok/s prefill is 64K in 33 s; layer-major slabs read each expert once per layer
and apply it to every routed pair, so the 48.7 GB of experts is read about once per prompt
instead of once per token. The measured hit rate and tok/s are the acceptance test.

How the numbers are reached:

1. **Layer-major slab prefill** (2K-4K tokens): route all tokens of the slab, then run each
   expert once over all its pairs with the 32-token `k_moe_gemm_k32`/`r2` kernels. This is
   the same structure that gives the 35B 258 tok/s at 64K and the 122B 16 tok/s at 64K; the
   per-token streaming engines re-read each expert for every token.
2. **Hot-expert plan**: a calibration prompt records the routing histogram; the top experts
   by use are pinned in RAM (and the hottest in VRAM), the rest are served by `xstore.c`'s
   direct-I/O slot cache with prefetch of the next layer. 48 GB holds most of the 57.5 GB
   file, so the miss path is the exception, not the rule.
3. **Decode batching**: one token routes 6 experts per layer; acquire them as a union, run
   the fused gate/up/down GEMM, prefetch layer L+1 while layer L computes, release.
4. **Compressed attention**: raw 128-token ring + one compressed row per 4 (CSA) or 128
   (HCA) tokens, indexer top-512. No O(N^2) at 64K; the KV state is a few hundred MB.
5. **Validation**: top-5 against llama.cpp `deepseek4` (runnable here) and colibri's
   satetensors engine where it loads; the CPU reference (`deepseek-v4-in-c`'s
   `tools/dsv4_ref.py`, Apache-2.0) is the per-op oracle.

## Reference implementations

| source | what it gives us | can it run here? |
|---|---|---|
| llama.cpp `c81901a57` `src/models/deepseek4.cpp` | the exact V4-Flash graph, tensor names, HC/compressor/indexer math, MTP | yes (HIP/CPU build on this box); used as the top-5 oracle |
| DeepSeek `DeepInfer` (github.com/deepseek-ai/DeepInfer, Apache-2.0, commit 68f0edb) | official production modules: `v4_modules/hc.py`, `mhc_ops.py` (pre/post/sinkhorn/head), `attn.py` (CSA/HCA/SWA), `compress.py`, `index_attn.py` (LID), `mlp.py` (MoE), `dflash.py`/`sampler` (DSpark), SWA replay, EPLB | **no**: SM100 CUDA 13.2 or Ascend 950 only, HF safetensors (not GGUF), V4.1-Flash modules; the custom kernels are CUDA/TileLang |
| arXiv:2606.19348 (V4) | architecture, FP4 experts, mHC, CSA/HCA, efficiency | paper |

DeepInfer is useful as a second, production-grade semantic reference for the parts that are
shared with V4-Flash (mHC pre/post/sinkhorn, the compressor and indexer, DSpark scheduling,
SWA-bounded replay) and confirms the llama.cpp formulas (the `mhc_pre_norm_fn` RMS group is
the flattened `hc_mult*hidden`, `mhc_pre_split_mixes` produces 4 pre + 4 post + 16 comb,
`mhc_post` is the same `x*post + residual@comb`). It is **not** a drop-in: it does not
implement the V4.1-only engram/cross-layer/CED parts that this 0731 file does not have
either, it cannot load a GGUF, and it cannot execute on gfx1031. Do not port its CUDA/TileLang
kernels; port the formulas into `moe_mv.cu`-style HIP kernels and keep the streaming in
`kindi/xstore.c` (the store is format-agnostic and the direct-I/O slot cache is exactly the
"never resident" contract).

The V4.1 report (arXiv:2609.19969) and DeepInfer's V4.1 modules are a **different model**:
our file's metadata has no engram/PLE, no CED, per-layer indexer and ratio 4/128 CSA/HCA.
Use them only where a formula is explicitly shared.

## Dimensions (from the GGUF metadata)

| field | value |
|---|---|
| blocks | 43 (plus 1 MTP block, `blk.43.nextn.*`) |
| hidden | 4096 |
| heads | 64, KV heads 1, head dim 512 (rope 64 + nope 448) |
| q LoRA | `wq_a` 4096→1024, `attn_q_a_norm` 1024, `wq_b` 1024→64×512 |
| KV | `wkv` 4096→512, `attn_kv_norm` 512 |
| output LoRA | 8 groups, `wo_a` per group 4096→1024, `wo_b` 8192→4096 |
| experts | **160 in this file** (K160; metadata says 256, the tensors are 160), top-6, shared 1, FFN 2048, SwiGLU clamp 10 |
| gating | `sqrtsoftplus` (type 4), `expert_weights_norm`, scale 1.5 |
| hash layers | 0, 1, 2 (`ffn_gate_tid2eid` [6, vocab]) |
| compress ratios | `[0, 0, 4, 128, 4, 128, ...]` (layer 0/1 raw, even ≥2 CSA, odd ≥3 HCA) |
| SWA | 128 for every layer |
| indexer | 64 heads × 128, top-512 compressed rows |
| hyper-connections | 4, Sinkhorn 20 iterations, eps 1e-6 |
| rope | yarn, base 10000, factor 16, orig ctx 65536, beta fast 32 / slow 1; compressed paths base 160000 |
| vocab | 129280 |
| max ctx | 1,048,576 |

## Tensor names (trunk)

```
token_embd.weight, output_norm.weight, output.weight,
output_hc_base.weight (4), output_hc_fn.weight (16384,4), output_hc_scale.weight (1)
blk.N.attn_norm.weight
blk.N.attn_sinks.weight (64)
blk.N.attn_q_a.weight (4096,1024), blk.N.attn_q_a_norm.weight (1024)
blk.N.attn_q_b.weight (1024,32768), blk.N.attn_kv.weight (4096,512), blk.N.attn_kv_a_norm.weight (512)
blk.N.attn_output_a.weight (4096,1024,8), blk.N.attn_output_b.weight (8192,4096)
blk.N.hc_attn_{fn (16384,24), base (24), scale (3)}
blk.N.hc_ffn_{fn,base,scale}
blk.N.ffn_norm.weight
blk.N.ffn_gate_inp.weight (4096,160)
blk.N.exp_probs_b.bias (160)            # layers >= hash_layer_count
blk.N.ffn_gate_tid2eid.weight (6,vocab, I32) # layers <  hash_layer_count
blk.N.ffn_{gate,up,down}_exps.weight (160 experts; gate/up IQ2_XXS=16, down Q2_K=10)
blk.N.ffn_{gate,up,down}_shexp.weight (shared expert)
# ratio 4 layers only
blk.N.indexer.proj.weight (4096,64)
blk.N.indexer.attn_q_b.weight (1024,8192)
blk.N.indexer_compressor_{kv,gate}.weight (4096,256)
blk.N.indexer_compressor_ape.weight (256,4), blk.N.indexer_compressor_norm.weight (128)
# ratio 4 and 128 layers
blk.N.attn_compressor_{kv,gate}.weight (4096,1024 / 512)
blk.N.attn_compressor_ape.weight (1024,4 / 512,128), blk.N.attn_compressor_norm.weight (512)
# MTP
blk.43.nextn.{eh_proj (8192,4096), enorm (4096), hnorm (4096),
             embed_tokens, shared_head_head, shared_head_norm}
```

## Hyper-connections (HC)

The residual stream is `x` of shape `[4096, hc=4, n_tokens]`, initialised by repeating the
embedding 4 times. Each attention/FFN sublayer wraps in `hc_pre` / `hc_post`
(`deepseek4.cpp:353` and `:411`):

```
flat      = x.reshape(16384, nt)
flat_norm = rms_norm(flat, eps)                  # one norm over the 4 streams
mixes     = hc_fn @ flat_norm                    # [24, nt]
scale = hc_scale (3 values), base = hc_base (24 values)
pre  = sigmoid(mixes[0:4]  * scale[0] + base[0:4])  + eps
post = 2 * sigmoid(mixes[4:8] * scale[1] + base[4:8])
comb = mixes[8:24] * scale[2] + base[8:24]       # [4,4] per token
comb = sinkhorn(comb, eps, 20)
cur  = sum_h pre[h] * x[:, h]                    # [4096, nt]
```

`hc_post` writes the next residual stream:

```
out[dst] = cur * post[dst] + sum_src residual[src] * comb[dst, src]
```

Sinkhorn (`deepseek4.cpp:316`): `comb = softmax(comb, axis=dst) + eps`; then column
normalise (`/ (sum over dst + eps)`), then 19 times row-normalise and column-normalise.
Column normalisation is over the destination axis; row normalisation over the source axis
(the code permutes ne0/ne1, so mirror it with a test).

Output head (`deepseek4.cpp:448`): `mixes = hc_head_fn @ rms_norm(flat)` (4 values),
`pre = sigmoid(mixes * hc_head_scale + hc_head_base) + eps`,
`cur = sum_h pre[h] * x[:, h]`; then `output_norm` (RMS) and `output` matmul.

## Attention

`deepseek4.cpp:878`. Scale is `1/sqrt(512)`; all layers use the 128-token sliding window,
and layers with a non-zero compress ratio add compressed rows.

```
qr = wq_a @ x                       # 1024
qr = rms_norm(qr, attn_q_a_norm)
q  = wq_b @ qr                      # [512, 64]
q  = rms_norm(q, eps)               # per head, no weight
q  = rope(q, pos, 64 of 512, base 10000 or 160000 for compressed layers, offset 448)
kv = wkv @ x                        # 512
kv = rms_norm(kv, attn_kv_norm)
kv = rope(kv, pos, ...)             # one KV head
# attention over raw cache (last <=128 tokens) and compressed rows
out = attn(q, k_all, v_all, mask, sinks) * ...
out = derope(out, ...)              # inverse rope, same parameters
out = reshape(out, [4096, 8 groups])
oa  = wo_a[group] @ out[group]      # 4096 -> 1024 per group
out = wo_b @ concat(oa)             # 8192 -> 4096
```

`attn_sinks` is one learned logit per head added to the softmax denominator (a virtual
always-visible key). The Hadamard `k_rot` (`llama_mul_mat_hadamard`) is applied to q and k
before the dot and inverted on the output; it is orthogonal, so an fp32 reference can omit
it (verify against llama.cpp before relying on that).

## Compression state

Every layer has a raw 128-token KV ring. Layers with ratio `r != 0` also keep compressed
rows:

- **HCA, r=128** (`build_hca_compressed_kv_from_state`, `:470`): per token
  `state_kv = attn_compressor_kv @ x` (512), `state_score = attn_compressor_gate @ x +
  attn_compressor_ape[:, pos % 128]` (512). Every 128 tokens:
  `w = softmax(state_score over the 128 rows)`, `comp = sum_r w[r] * state_kv[r]`,
  `comp = rms_norm(comp, attn_compressor_norm)`,
  `comp = rope(comp, block_pos, 64, base 160000, offset 448)`.
- **CSA, r=4, overlap** (`build_overlap_compressed_kv_from_state`, `:517`): the state is
  2×512 = 1024 (`coff=2`), APE is [1024,4]. A compressed row is produced from 8 consecutive
  state rows: the previous 4 (`kv_prev`, `score_prev`) and the current 4 (`kv_cur`,
  `score_cur`), concatenated to 8, softmax over the 8 scores, weighted sum of the 8 kv
  halves -> 512, RMS norm, rope with base 160000 at the block position. The next block's
  "previous" is this block's "current", hence the overlap.
- **Indexer compressor, r=4** (same overlap code, `:1054`): `indexer_compressor_{kv,gate}`
  4096→256 (2×128), APE [256,4], norm 128; produces a 128-d compressed key per 4 tokens.
- **LID/indexer top-k** (`build_lid_top_k`, `:590`):
  `indexer_q = indexer_attn_q_b @ qr` (64×128), rope 64 (base 160000, offset 64),
  Hadamard; `indexer_weights = indexer_proj @ cur` (64) / sqrt(8192);
  `score = sum_h ReLU(indexer_q[h] · indexer_k[h]) * indexer_weights[h]`;
  top-512 compressed rows; the CSA attention mask allows the raw window plus only those
  top-512 compressed rows.
- Layers with ratio 0 (0 and 1) use the raw SWA cache only.

At 64K the state is small: raw ring 128×512×43, CSA rows 16,384×512×21, HCA rows 512×512×21,
indexer rows 16,384×128×21 (~0.3 GB fp32, less quantised). The per-token attention is over
~640 keys, not 64K.

## FFN

`deepseek4.cpp:1279` and `llama-graph.cpp:2060`:

```
cur = rms_norm(hc_cur, ffn_norm)
if layer < 3:  selected = tid2eid[token]                 # [6], no router, no bias
else:
    logits   = ffn_gate_inp @ cur                        # 160
    scores   = sqrt(softplus(logits))
    selection= scores + exp_probs_b                      # bias only for selection
    selected = top-6(selection)
    weights  = scores[selected]; normalise (clamp sum 6.1e-5); *= 1.5
moe = sum_e weights[e] * down_e( silu(min(gate_e,10)) * clamp(up_e,-10,10) )
shexp = down_s( silu(min(gate_s,10)) * clamp(up_s,-10,10) )
ffn = moe + shexp
```

The shared expert is added unweighted. `exp_probs_b` is only a selection bias; the weights
come from the unbiased scores. The SwiGLU clamp is `min(gate, 10)` and
`clamp(up, -10, 10)` (`ggml-cpu/ops.cpp:3613`).

## MTP block (DSpark candidate)

`deepseek4.cpp:1361`. Block 43 is a full decoder layer with `nextn` glue:

```
e = rms_norm(token_embd[token], nextn.enorm)          # [4096], repeated 4x
h = rms_norm(h_state, nextn.hnorm)                    # [16384]
x = nextn.eh_proj @ concat(e, h)                      # 16384 -> 16384
x = HC(attn/ffn as a normal layer)                    # ratio from compress_ratios[43]
y = HC_head(x) -> shared_head_norm (or output_norm) -> shared_head_head (or output)
```

## Roofline with the real bus (192-bit, 384 GB/s; PCIe 4.0 x16 = 256 Gbit/s = 32 GB/s)

The RX 6700 XT has a **192-bit** GDDR6 bus at 16 Gbps = **384 GB/s**, not 256-bit. The
PCIe 4.0 x16 link is 256 Gbit/s total, ~32 GB/s in each direction. With 1.83 GB of expert
bytes per token:

| hot-plan hit fraction f (bytes from VRAM) | time/token | decode |
|---:|---:|---:|
| 0.25 | 44.1 ms | 22.7 tok/s |
| 0.50 | 31.0 ms | 32.3 tok/s |
| 0.70 | 20.5 ms | 48.8 tok/s |
| 0.80 | 15.3 ms | 65.6 tok/s |

`t = 1.83 GB * (f / 384 + (1-f) / 32)`. The dense attention + output head (~7.7 GB) must
stay in VRAM for speed, leaving ~4.3 GB = **~14 experts/layer** on the card; the other 146
experts/layer live in the 48 GB of RAM. 14/160 is 8.75% if routing is uniform, so 60 tok/s
requires a **prompt-calibrated hot plan covering 70-80% of the routed bytes**, or
speculative decoding (DSpark) to amortise the miss cost over accepted tokens. A 25-35 tok/s
base plus 2x DSpark acceptance is the realistic path to 50-60 tok/s; the plain 60 tok/s
claim needs the hot plan to be exceptionally concentrated.

Prefill is different: layer-major slabs read the 48.7 GB expert set **once per prompt**
(18.4 s at 2.65 GB/s) and the MoE compute is ~850 TFLOP for 64K. At the measured 2 TMAC/s
(4 TFLOP/s) that is ~212 s -> ~300 tok/s; at 10 TMAC/s it is ~85 s -> ~770 tok/s; 2000
tok/s needs ~26 TFLOP/s (near the int8 peak) or the shared-memory tiled GEMM. The 400
tok/s CPU bar is the first target; 2000 tok/s is the stretch that depends on the tiled
kernel. These numbers are the contract the engine must be measured against, not promises.

## Resident RAM plan: MoE hot set first, then shrink

The first non-test budget is the **whole RAM**, not a 0.3 GB cache. With
`KINDI_XS_GB=36` the store fits **5,077 of 6,880 experts** (74%) and, with the page
cache warm:

```
pass 1: 258 misses, 1914 MB, 0.196 s   (all six experts of all 43 layers)
pass 2: 251 misses (7 hits), 1780 MB, 0.195 s, resident 521, fallbacks 0, rfail 0
```

At 40 GB it fits 5,641 of 6,880 (82%), but 40 GB + the dense + the process is at the
48 GB commit limit (the 40 GB pass hit a memory-pressure failure); 36 GB is the safe
initial budget and still leaves ~12 GB of headroom for the dense/page cache. The MoE
only needs the **active 6 of 160 per layer**; the 36 GB cache + the hot plan covers the
routed set, and the cold 26% streams from the NVMe at 2.65 GB/s (0.48 GB/token worst
case). The engine will start with this full-RAM plan and shrink the cache only after the
routing histogram says which experts are actually cold.

CPU ceiling on this box: the dense 8.77 GB (7.6 GB excluding the one-row embedding) is
read per token; at the measured DDR4 ~45 GB/s that is ~5 tok/s **before** any expert or
compute cost. That is consistent with llama.cpp CPU at 1.2-1.7 tok/s (its page cache
cannot hold the 57.5 GB file). The CPU-first target is therefore the ~5 tok/s memory
ceiling with the 36 GB hot cache and a CPU expert kernel; the GPU (384 GB/s dense +
hot experts in VRAM) is what takes decode to the 15-60 tok/s range and prefill to the
slab/tiled-GEMM numbers. The RAM plan is the base the GPU path will reuse (the same
xstore slots, copied to the GPU slots per layer).

## Streaming store verified on Windows

`tools/test_xstore_dsv4.py` registers all 43 expert layers (160 experts each) of the K160
GGUF with `kindi/xstore.c`, starts a **0.30 GB** RAM budget (42 slots of 6.8 MB) and
acquires six real experts of layer 0, then prefetches layer 1:

```
xstore: 42 of 6880 experts fit the cache (0.30 GB, 6.8 MB per slot), 8 I/O threads, 1024 KB reads
acquire layer 0: miss 6, 0.016 s, 2651.9 MB/s
byte-identical: True            # KINDI_XS_CHECK=1 compares every read with the mapping
acquire again: miss 0 (cache hit), 0.0000 s
prefetch layer 1: 6 reads
acquire layer 1 after prefetch: miss 0, 0.017 s
stats: experts_read 6 bytes 48.0 MB slots 42 resident 6
```

The 48.7 GB expert set is never resident; the store reads only the routed experts, with
the 48 GB RAM cache and the 12 GB VRAM hot plan as the tiers above it. 2.65 GB/s is the
NVMe's measured rate with the K2 64K run still reading the same disk.

The Windows port had a real bug this exposed: MinGW's `open()` creates a **synchronous**
handle, so `ReadFile` ignores the `OVERLAPPED` offset and the store would read from the
file pointer. `kindi/windows_port.h` now provides `kindi_open_overlapped` (CreateFile with
`FILE_FLAG_OVERLAPPED`) and `xstore.c` uses it for expert files on Windows. The read is
still buffered (no `O_DIRECT` on Windows), but at 4 KB-aligned offsets and with the correct
64-bit file position. Linux keeps the existing `O_DIRECT` path.

## GPU resident engine: 4.53 s -> 0.85 s/token (validated)

`hip_moe/dsv4_gpu_resident.py` keeps the dense in VRAM, takes the six routed experts
from the 28 GB xstore (host RAM, no disk), stages them with a parallel host copy into
pinned memory + an async H2D into a persistent device slab, and uses pooled device
buffers and the numpy attention. Same top-5 as the CPU/GPU references:

```
pos 0 tok 100 -> argmax 201 top5 [201, 271, 20, 12403, 539]  (5.20 s cold)
pos 1 tok 200 -> argmax 982 top5 [982, 200, 1778, 1718, 835]  (0.85 s; upload 0.24, experts 0.10)
```

The reference engine was 4.53 s/token; the FFN dropped from 3.91 s to 0.34 s
(0.24 staging + 0.10 kernels). Remaining 0.85 s: expert staging 0.24 (1.8 GB at
7.5 GB/s through host memcpy + PCIe), expert kernels 0.10, dense gmvs 0.28 (7.7 GB at
135 GB/s, plus ~0.2 s of per-call overhead), mHC 0.07, torch/cupy glue ~0.16.

The 1.8 GB/token expert stream is the structural wall on a 12 GB card: with the 4 GB
left after the 7.7 GB dense, a VRAM cache holds ~2.2 tokens of experts, and a 6-token
verify pass needs a 6.3 GB union. Pinned source or PCIe cannot fix 1.8 GB/token to
60 tok/s (that needs 108 GB/s of expert traffic); the byte reductions in the plan
(4:8-sparse/low-bit experts, dense Q6/Q4) are the route, not more plumbing. The
measured GPU decode ceiling with the current bytes is ~2-5 tok/s single-token and
similar with the MTP verify (the union's 3.5x expert bytes offset the dense read
amortisation).

## GPU resident-engine cost model (measured, RX 6700 XT 12 GB)

`tools/bench_gpu_dense.py` uploads the dense (attention q_a/q_b/kv/o_a/o_b, shared
experts + the 129,280-row head = **7.70 GB in 5.5 s**) as the GGUF's own bytes and
times a full 43-layer dense pass device-side with one sync:

```
T=1   dense 0.057 s  (135 GB/s effective weight read)  -> 17.5 tok/s dense-only
T=6   dense 0.120 s                                     -> 50.2 tok/s dense-only
T=32  dense 0.234 s                                     -> 136.6 tok/s dense-only
expert layer (6 experts, 42 MB): 0.40 ms -> x43 = 17 ms/token compute
1000 launches: 9.6 ms (9.6 us/launch)
```

Measured steady-state split of the existing engine (token 2): total **4.53 s** =
FFN **3.91 s** + attention 0.51 s + head 0.28 s. The FFN is not the kernels: the
routed experts are staged per layer through pageable `bytes` + `cp.asarray`
(~42 MB/layer at ~2 GB/s) instead of pinned async copies; a sync is only 0.08 ms and
a launch 9.6 us, so the 5.5 s is expert staging + per-call cupy buffers. Fixes, in
order: pinned `upload_pinned` staging (or a VRAM expert hot cache), reusable device
buffers per shape, then the device small math.

The existing `hip_moe/test_deepseek4.py` is 5.5 s/token because every `gmv` does a
`cp.asnumpy` D2H (about 1300 syncs/token), not because of the model: the same kernels
run the whole dense in 57 ms device-side. The GPU plan, in order:

1. **Resident dense** (7.7 GB VRAM) + one D2H per token (logits only).
2. **Expert hot cache in VRAM** (~4 GB after the dense) + the 36 GB xstore as the
   host backing; a 6-token verify pass needs the union (890 experts, 6.3 GB) which
   does not fit, so hits are pinned by routing frequency and misses stream at
   PCIe 32 GB/s (1.8 GB/token = 56 ms if nothing is resident).
3. **GPU small math** (mHC/rope/rmsnorm/attention/compressor; the kernels already
   exist in `moe_mv.cu` / `dsv41_gpu_fwd.cuh`) to remove the ~0.1 s/token CPU math.
4. **MTP verify pass** at T=6: 120 ms dense + ~60 ms expert union (resident) + ~15 ms
   launches = ~0.2 s/pass -> 30 tok/s raw, 7-13 tok/s at the measured acceptance.
5. The 60 tok/s decode target needs the expert stream and/or dense below their
   current bytes (4:8-sparse/low-bit experts, dense Q8->Q6/Q4) plus better MTP
   acceptance; 2000 tok/s prefill is above this GPU's FLOPs for the 5.7 GMAC/token
   dense alone and is not an achievable contract here.

## CPU AVX2 kernels + MTP speculative decode (measured)

### Kernels (`kindi/dsv4_cpu.c`)

Q8_0/Q2_K/IQ2_XXS integer dots (vpmaddubsw + vpmaddwd, no dequantisation), with
tight 1-token and 6-token register paths and `dsv4_mv_batch` (one weight load for
N rows, the MTP verify kernel). Validated against the Python decoder:

```
dense q_a        Q8_0 1024x4096  rel 4.6e-07 cos 1.000000
gate expert 136  IQ2  2048x4096  rel 4.4e-07 cos 1.000000
down expert 136  Q2_K 4096x2048  rel 3.1e-07 cos 1.000000
batch6 vs 6x single: maxdiff 0.0 (Q8), 1e-6 (IQ2/Q2K)
q8_rows C vs numpy: q identical, scale identical
```

Hot-matrix micro-benchmark: Q8 1024x4096 **42.8 GMAC/s** single-token, **148 GMAC/s**
for 6 tokens (a 4 MB matrix in L3); IQ2 expert 22 GMAC/s, Q2_K 18 GMAC/s. The engine
per token is 0.9 s steady (dense Q8 0.52 s, experts 0.32 s, mHC 0.07 s), because the
5.72 GB dense + 1.8 GB expert read per token is the floor; top-5 unchanged:
token 100 [201,271,20,539,12403] (oracle [201,20,271,19,12403]) and token 200
[982,200,1778,1718,835] identical to the GPU engine.

### MTP drafter (`hip_moe/dsv4_mtp.py`)

The 1.31 GB `deepseek4-dspark` file is a single DeepSeek-V3-style MTP block with the
split eh_proj: `x[j] = e_proj(rms(emb,enorm)) + h_proj(rms(h[j],hnorm))`, one full
K160 decoder layer (HC, raw SWA window 128 + sink, 160-expert MoE top6), then
`hc_head` + the target norm/head. Tensor order checked by swapping e_proj/h_proj:
correct 4/7 top-1 vs 0/5 swapped.

```
draft step 0.048-0.070 s (vs 0.90-1.00 s target token)
teacher-forced top-1 50-57%, top-5 71-80% on natural text / greedy sequences
```

### Batched verify + TPP (`hip_moe/dsv4_tpp.py`)

One verify pass runs `[token, d1..dK]` through the target with `dsv4_mv_batch`
(dense read once) and groups tokens per expert (union 890/1548 = 57.5% for 6 tokens,
mean 20.7/layer). Gate results:

```
6-token batch 2.37 s vs 6 serial 4.43 s = 1.87x   (batch per token 0.40 s vs 0.74 s)
argmax parity 6/6, top5 overlap 4-5/5
FFN with identical input: serial vs batch 5.03e-08
oracle-draft verify: 6/6 argmax, stream identical
compressor snapshot+replay is exact for committed prefixes
```

Greedy stream vs serial diverges only at near-ties: the batch's per-token float
accumulation order re-quantises q8 activations (the engine's established 1e-2
end-to-end noise vs the oracle), flipping occasional argmaxes. The batch engine is
self-consistent (causal, same arithmetic for n>=2), so the speculative output is
exact for *that* engine; it is not bit-identical to the serial engine.

TPP economics on the CPU (14-token prompt, K drafts, measured):

```
K=5: 2.37 s/pass, 0.62 accepted/round -> 0.51 tok/s
K=1: 1.11 s/pass, 0.50 accepted/round -> 1.25 tok/s   (serial 1.27 tok/s)
```

The pass pays the 5.72 GB dense read, but the CPU also pays 6x the *compute*, and
the IQ2/Q2K expert kernels are 18-22 GMAC/s. On the CPU the TPP therefore breaks
even. On the GPU the same pass reads 6.6 GB of dense at ~384 GB/s (17-19 ms) while
46 GMAC at int8 is ~1 ms, so the batched read dominates and K+1 tokens per pass is
the 40-60 tok/s lever; the MTP (0.05 s/step on CPU) is 1/20th of a target token.

## CPU-first engine validated (28 GB xstore)

`hip_moe/test_deepseek4_cpu.py` runs the whole 43-layer K160 on the CPU: the int8 kernels
for every dense/expert matrix, the reference mHC/rope/attention, and the 28 GB xstore
resident cache. Two real tokens:

```
xstore: 3,949 of 6,880 experts (28 GB, 6.8 MB/slot), 8 I/O threads
pos 0 tok 100 -> argmax 201 top5 [201,271,20,539,12403]  3.3 s  miss 258, 0 fallbacks, 0 rfail
pos 1 tok 200 -> argmax 982 top5 [982,200,1778,1718,835]  2.9 s  miss 217, 0 fallbacks, 0 rfail
```

Token 100 has the oracle's argmax and 4/5 top-5 (`[201,20,271,19,12403]`); token 200 is
identical to the GPU engine. The 28 GB budget is clean (the 31 GB first token was clean,
the second token hit the 48 GB commit limit; 36 GB showed 40 fallbacks/305 read failures).
Making `mv` point directly into the model mapping (zero copy, no `W.raw` bytes) cut the
first token from 8.3-8.9 s to 3.3 s; the steady state is 2.9 s (0.34 tok/s) with the
scalar int8 dot.

## The MTP drafter: the `deepseek4-dspark` 1.3 GB file

The main K160 GGUF has **no** `blk.43`/nextn/dspark tensors; the drafter is the separate
`E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf`:

```
arch deepseek4-dspark, 32 tensors, 1.3 GB
dspark.block_size 5, markov_rank 256, noise_token_id 128799,
dspark.target_layer_ids [40, 41, 42], stage_count 1, n_layers 1
```

Tensors: a full MTP decoder layer (`mtp.0.attn_q_a/q_b/kv`, `attn_output_a/b`, `attn_sinks`,
q/kv norms, `hc_attn_*`, `hc_ffn_*`, `ffn_{gate,up,down}_exps` 160 experts IQ2/Q2K,
`ffn_{gate,up,down}_shexp`, `ffn_gate_inp`, `exp_probs_b`, norms) plus the MTP glue
`e_proj` [4096,4096], `h_proj` [4096,4096], `enorm`/`hnorm` [4096], `norm` [4096],
`hc_head_fn/base/scale`. The `e_proj`/`h_proj` are the split of the main MTP's `eh_proj`
(concat of the token-embedding norm and the hidden norm).

Forward (llama.cpp `graph_mtp` + the split):

```
x = e_proj(rms(emb[token], enorm)) + h_proj(rms(h_state, hnorm))
x = HC attn pre/norm -> attention (raw SWA + target-layer 40-42 context) -> HC post
x = HC ffn pre/norm  -> 160-expert MoE + shared (SwiGLU clamp 10) -> HC post
x = hc_head -> norm -> the main output head -> draft logits
```

The DSpark block is 5 tokens; the target verifies the drafts in one `dg_forward_split`
style pass (the dsv41 pipeline). The `target_layer_ids` [40,41,42] are the target's
attention inputs used to condition the draft.

## CPU TPP with the MTP batch

The verify pass of K+1 tokens through the target reads the 8.77 GB dense matrix **once**
and applies it to K+1 activations; the batch MV (`dsv4_mv_batch`: one weight row, K
activations) amortises the dense read. A 5-token pass at ~3 accepted tokens costs
~0.2 s dense read + (K+1) x compute instead of (K+1) x the serial 2.9 s. At the current
scalar int8 (~0.3 s/token compute) the pass is ~2 s vs ~17 s serial, and the AVX2/batch
makes the compute ~0.1 s/token. The MTP layer itself is one extra decoder layer per
draft (the 1.3 GB `mtp.0` weights, IQ2/Q2K) and is computed on the same batch path.

## MTP / batch: the dense read is the CPU wall, the verify pass amortises it

The 8.77 GB dense is read per token; at 2.9 s/token the CPU engine is compute-bound on
the scalar int8 dot now, but the dense read (8.77 GB at DDR4 ~45 GB/s = 0.2 s) is the
floor. The model's **MTP head** (the nextn layer / the 1.3 GB `deepseek4-dspark` file)
is the lever: a speculative verify pass of K+1 tokens through the target reads the dense
matrix **once** and applies it to K+1 activations, so the batch kernel amortises the
dense read while the compute grows K+1. A 5-token pass at ~3 accepted tokens is ~1.5-2x
the serial per-token time instead of 5x, i.e. the tokens-per-pass (TPP) gain the user
asked for. The order is: AVX2 int8 (the 2 ms/matrix scalar dot to ~0.3 ms), the K-token
batch MV (one weight row, K activations), then the MTP/DSpark verify pass and acceptance
measurement; the GPU dense/hot path and the CSA/HCA+indexer for 64K follow.

## CPU int8 kernels validated (no weight dequantisation)

`kindi/dsv4_cpu.c` does the integer dot **directly on the stored GGUF blocks** for
Q8_0 (34 B/32), Q2_K (84 B/256) and IQ2_XXS (66 B/256); only the native F16/F32 dense
values are read as floats. On real matrices (`tools/test_dsv4_cpu.py`, 6-core CPU):

```
gate expert 136  IQ2_XXS 2048x4096  C 0.0020 s  python 0.097 s  rel 4.5e-07  cos 1.000000
down expert 136  Q2_K    4096x2048  C 0.0013 s  python 0.139 s  rel 3.2e-07  cos 1.000000
dense q_a        Q8_0    1024x4096  C 0.0006 s  python 0.012 s  rel 4.5e-07  cos 1.000000
```

The C is 25-100x the Python dequant+matmul because it never materialises the float
matrix. This is the CPU-first engine's kernel: a token is 258 expert matrices + ~43
layers of dense Q8; the 2 ms/1.3 ms per expert gives ~0.9 s/token single-threaded
before AVX2/threads, with the hot 36 GB cache feeding the slots. The remaining CPU
wall is the 8.77 GB dense read at DDR4 (~5 tok/s); the GPU dense/hot path is the next
tier.

`lyogavin/airllm` is a useful reference for the layer-wise loading + prefetch/overlap
(load a layer, compute, free, prefetch the next); its whole-layer granularity re-reads
the 57.5 GB per token, so our expert-level hot plan is the finer version. The prefetch
pattern maps to the xstore `xs_prefetch`/copier design already in the repo.

## GPU expert path validated

`hip_moe/test_dsv4_moe.py` runs layer 0's real six routed experts (IQ2_XXS gate/up,
Q2_K down) through the per-token GPU kernels and compares against the CPU reference:

```
gate/up vs ref:            rel 2.9016e-07  cos 1.000000
down vs GPU-he ref:        rel 2.2228e-07  cos 1.000000
gate/up clamp(10) vs ref:  rel 2.9476e-07  cos 1.000001  (gate_max 16.65, up_max 15.92)
GPU vs float32 ref:        rel 1.0202e-02  cos 0.999948
```

The 0.009 of the end-to-end float32 comparison is the q8 activation (the engine's
chosen path), not the kernels: with the intermediate `he` quantised exactly as the
engine does, both kernels agree to 2e-7. The DeepSeek SwiGLU clamp is implemented in
`k_moe_gate_upT` / `k_moe_gate_up_multi8` (default `limit=0` keeps Qwen4/122B exactly
as before) and in a new `k_moe_silu_mul_clamp` for the slab path; the scaled test above
has gate/up above 10 and still matches at 2.9e-7.

## The K160 metadata bug and the mature-engine baselines

The file says `deepseek4.expert_count = 256` while every expert tensor is 160
(`ffn_gate_inp` [4096,160], gate/up/down [..,160]). llama.cpp refuses it:

```
check_tensor_dims: tensor 'blk.0.ffn_gate_inp.weight' has wrong shape;
expected 4096, 256, got 4096, 160
```

`tools/fix_dsv4_expert_count.py` patches the uint32 (offset 1723) from 256 to the tensor
shape (160) after backing up the whole 5,334,719-byte metadata prefix; `--restore` puts it
back. With the fix, llama.cpp `c81901a57` loads and runs the K160 file. Measured on this
box, 8 generated tokens, greedy:

| path | prompt | generation |
|---|---:|---:|
| llama.cpp CPU (`-ngl 0`) | 1.3 tok/s | **1.7 tok/s** |
| dense on GPU + experts on CPU (`-ngl 99 --cpu-moe`) | 0.9 | 1.5 |
| 41 CPU MoE layers, 2 GPU (`-ngl 99 --n-cpu-moe 41`) | 0.9 | 1.5 |

The generic loader has no per-expert hot plan: `--cpu-moe`/`--n-cpu-moe` are per layer, so
the 12 GB card cannot keep the 48.7 GB expert set and the CPU experts dominate. Our
per-expert engine is the only path to the 60/2000 contract:
1.83 GB of active expert bytes per token; the hot plan must put 26-31 experts/layer
(~6-7.5 GB) in VRAM, with the dense on the card too. If the Q8 attention (6.6 GB) is
re-quantised to Q6/Q4, 6-8 GB is freed for experts; that plus a 70-80% hot hit rate is
what makes >60 tok/s possible. 2000 tok/s prefill needs the 850 TFLOP of MoE at ~26
TFLOP/s int8 and the 48.7 GB expert set read once per prompt, which is the shared-memory
tiled GEMM + layer-major slab. The generic 1.5 tok/s results do not test either.

## First full-token engine vs the CPU oracle

`hip_moe/test_deepseek4.py` ran all 43 layers of token 100 (dense Q8/F16 bytes on the GPU,
the validated IQ2_XXS/Q2_K expert path, CPU mHC/rope/attention):

```
engine:   argmax 201  top5 [201, 271, 20, 12403, 539]   37.5 s (incl. first load/JIT)
oracle:   argmax 201  top5 [201, 20, 271, 19, 12403]    181.1 s (kindi/deepseek4_ref.py)
```

Same argmax, 4/5 of the top-5, and the two swapped positions are the q8 activation noise
already quantified above (1.0e-2 on the expert half). The engine is correct end to end at
the first-token level; the next work is speed (it is a per-token prototype, not the 15-20
tok/s path) and the compressor/indexer for positions >= 4 / 128.

## Reference loader smoke test (real weights)

`kindi/deepseek4_ref.py` loads the K160 GGUF lazily. A real layer-0 pass (token 100,
hash routing, dense attention with the sink, six routed experts, shared expert) gives
attention |x| 127.0, FFN |x| 16.9, layer-0 |h| 16.1, no NaNs, in 6.6 s on the CPU. The
router/hash table returns `[136, 152, 73, 151, 55, 112]` for that token. The adapted
hc_pre/hc_post/route/compress functions are bit-identical to the upstream
`deepseek-v4-in-c/tools/dsv4_ref.py` on synthetic tensors (0.0 max diff). The full
43-layer top-5 oracle run is the next step when the K2 64K run frees RAM.

The K2 run itself is on the HIP **compute** engine (`eng_3_compute`), not the 3D engine:
the process-level counter showed pid 700 at 132.5% compute utilization, while the 3D
engine samples belong to the desktop/UI. The card was at 72 C and 7.2/12 GB, so the 64K
prefill is not overwhelming it; Task Manager's engine graphs are misleading on Windows.

## Porting plan

1. **CPU oracle** `kindi/deepseek4_ref.py`: mmap the GGUF, decode IQ2_XXS/Q2_K experts with
   the existing `moe_iq`/`qwen4exp_quant` decoders, implement HC + attention + hash routing
   for a short prompt. A 2-token prompt exercises everything except the compressors (raw
   window only); 128/129 tokens exercise HCA and the CSA/indexer.
2. **Oracle logits** from llama.cpp `c81901a57` CPU (`--n-gpu-layers 0 -c 256 -n 1`, default
   mmap = demand paging, no `--no-mmap`, no `--mlock`) on the same token ids; it already has
   `deepseek4` and the local HIP build confirms the file is loadable. The oracle is only for
   top-5 validation, not the engine design.
3. **HIP kernels**: reuse `moe_block_acc` (types 8, 10, 16 already decode), the q8
   activation path, `gemm_k32` for the 6-expert pairs, and add the small dense ops (HC,
   compressor, indexer top-k, sinks) as CUDA/HIP kernels.
4. **Caches**: raw ring 128; per-layer CSA/HCA compressed rows and indexer keys; then 64K
   and beyond.
5. **MTP/DSpark** after the trunk matches.

The absolute floor on the 12 GB card is the expert streaming: 6 of 256 experts per layer,
43 layers, IQ2_XXS/Q2_K, about 2.2 GB of expert bytes per token. At 2.4 GB/s that is
~0.9 s/token if no byte is reused; the engine's job is to overlap the read of layer L+1
with the compute of layer L, as the V4 report's fused MoE kernel does, and to keep the
dense trunk and the current slot set resident. At no point is the 57.5 GB file resident in
RAM or VRAM.

## Validation notes

- The 57.5 GB file's tensors are types `0,1,8,10,16,26`; `moe_block_acc` already has
  Q2_K (10) and IQ2_XXS (16) branches, and the 122B/REAP work exercised them.
- `dsv41` must not be used for this file (engram/PLE keys + MXFP4 assumption).
- The GGUF metadata keys above were read from this exact file, not from the 552B model.

## Device engine: T-batched verify path (measured)

`hip_moe/dsv4_gpu_device.py` `verify(T)` runs a chunk layer-major: per-token
attention/cache writes (the KV cache is the only cross-token dependency), then one
router round trip, one expert upload and the grouped MoE pair list (`PSLOT`/`PTOK`)
for the whole chunk, with `gemmT8B`/`gemmF16B` batched over T rows and a batched
output head. Validated on ids 100..231 against the CPU oracle: top-5 exact at pos
0-2, top-1 8/8 at pos 124-131 (the sequential path missed pos 129).

| chunk | s/token (8 tokens) | 132 tokens |
|-------|--------------------|------------|
| 1 (sequential) | 0.51 | 0.45-0.48 |
| 2 | 0.40 | |
| 4 | 0.34 | 0.27-0.28 |
| 8 | 0.91 | |

Expert staging split (per token, 4-token run): host copy 0.13 s, H2D ~0, stream
sync 0.08 s. Copying on a non-blocking side stream changed nothing: the expert
kernels are queued behind attention on stream 0, so the host round trip - not the
copy - is the critical path. That is what the chunk path amortises. T=8 regresses
because the expert slab grows to ~40 experts (~283 MB) and the grouped kernels
become memory-bound; the fix is the shared-memory tiled expert GEMM.

## Where the T=8 chunk time actually goes (measured, synced)

Per-chunk attribution with `KINDI_SYNC=1` (8 tokens, cold xstore):

| phase | s | note |
|-------|---|------|
| expert upload (copy+H2D) | 0.96 | ~306 MB at ~320 MB/s |
| xstore acquire wait | 0.86 | cold misses |
| attention (per token) | 0.69 | 8 x 43 layers |
| FFN shared/rest | 0.75 | |
| head (vocab GEMM) | 0.34 | |
| MoE kernels | 0.03 | gate_upT 361 Gop/s, downT 422 Gop/s |

`tools/bench_moe_chunk.py` times the grouped kernels in isolation: T=8 (48
pairs, 45 experts) gate_upT 2.2 ms + q8 0.1 + downT 1.0 + combineT 0.1 =
3.4 ms. **The expert kernels are not the bottleneck** - a shared-memory tiled
GEMM would optimise 0.5% of the chunk. The cost is the expert path itself:
staging 40+ experts per layer through the pinned buffer at only ~320 MB/s
(the same copy runs at 8-9 GB/s when the GPU is idle), plus cold-cache
acquire waits. Next lever is the staging path (copies under GPU load and
prefetch distance), not the compute.

## Staging-path experiments (measured, negative results included)

Goal: shrink the 0.96 s expert upload / 0.86 s acquire wait at chunk 8.

1. **Pageable-H2D staging** (`KINDI_STAGE=pageable`): gather to a plain host
   buffer then `slab.set()`. Slower in-engine - upload 1.19 s vs 0.94 s pinned.
   The driver bounce path serialises against the queued kernels even though it
   measures 9-12 GB/s on an idle device. Default reverted to pinned.
2. **Cross-chunk prefetch** (`xs_prefetch`, previous chunk's routing): works
   and cuts cold misses (4109 -> 3021) and acquire wait (2.8 -> 2.3 s) over
   132 tokens, but wall time is unchanged (0.26 s/token both ways) because at
   chunk 4 the acquire wait is already 0.04 s.
3. **Batched numpy router** (`_route_np`, T rows at once instead of T torch
   `route()` calls): correctness unchanged (top-1 identical at pos 124-131),
   no wall-time change - the torch calls were not on the critical path.
4. **xstore read failures**: `pread` returns a spurious 0 bytes on valid
   mid-file offsets under load (~5-10k per 132-token run), so those experts
   fall back to the 57 GB mapping. The Windows port now sets errno on every
   failure path and `KINDI_XS_FAILDUMP=N` prints the first N with offset,
   length and error. A 4x retry made it far worse (acquire 2.7 -> 17.7 s) and
   was reverted.

**The T=8 chunk regression is not fixed and not explained by staging.** At
chunk 8 the phase split is attn 0.69 s, rest 0.75 s, head 0.34 s for 8 tokens,
against 0.14 / 0.01 / 0.00 at chunk 4 - i.e. those three phases grow 5-75x
faster than the token count, while the expert upload grows linearly. Next
step is to instrument attention, shared-expert GEMM and head separately at
T=8 (VRAM pressure is the leading hypothesis: the dense trunk is 7.7 GB of
the 12 GB card and the chunk buffers/slab grow with T).

## The "T=8 regression" is cold-cache I/O, not compute (fixed conclusion)

Same 16-token workload, same ids, both chunk sizes, identical outputs
(argmax 415 at pos 7, 201 at pos 15 in both runs):

| chunk | chunk 1 (cold) | chunk 2 (warm) |
|-------|----------------|----------------|
| 4 | 0.27 s/token (upload 0.40) | 0.24 s/token (upload 0.37) |
| 8 | 0.88-1.11 s/token (upload 0.83-3.16) | **0.19 s/token (upload 0.55)** |

The earlier 0.91 s/token figure was a single cold 8-token chunk: 8 x 43 x 6 =
2064 expert acquisitions with almost no reuse, ~12 GB of reads. Once the
xstore is warm, **chunk 8 is the fastest configuration** (0.19 vs 0.24 at
chunk 4), because the router round trip and the upload are amortised over
more tokens. The grouped kernels were never the problem (3.4 ms measured),
and the staging path is linear in bytes. The cold-chunk floor is the disk:
~1.5 GB of expert bytes per token at 2.65 GB/s.

Practical consequence: chunk 8 (or larger) for prefill, with the prefetcher
warming the next chunk; single-token decode is unaffected.

## Long-context runs (beyond the window, validated)

Ran the chunked verify path (chunk 8, `--maxpos 65536`) over 512 and 1024
tokens, i.e. 4x and 8x the 128-token window, with the CSA/HCA compressor
active in both ratio-4 and ratio-128 layers.

Throughput, from the per-chunk timers (8 tokens per chunk):

| tokens | s/token (range) | attention s per chunk | notes |
|--------|-----------------|----------------------|-------|
| 512 | 0.20-0.24 | 0.27-0.31 | flat from pos 8 to 511 |
| 1024 | 0.22-0.25 | 0.27-0.31 | flat from pos 255 to 1023 |

No degradation as the compressed caches grow, and the window ring wraps
correctly at 128/256/384/512/768/1024.

**Tail parity vs the CPU oracle at 512 tokens** (positions 504-511): top-1
matches at 6/8 (505, 506, 507, 509, 510, 511 exactly); the two misses are
near-ties where the oracle's top-1 is the GPU's rank 2 (504: 79 vs 74;
508: 234 vs 232), and every oracle top-1 is inside the GPU top-5. The CPU
oracle needs 414 s for those 512 tokens (0.81 s/token), so the device path is
3.6x faster end-to-end.

**64K feasibility.** At the measured rate a literal 64K prompt is ~4 h. The
compressor gives 64K/4 = 16384 slots on ratio-4 layers, and `k160_attn`
walks every one sequentially (one `__syncthreads` per slot), so attention
scales linearly with the prompt on those layers. That is exactly what the
model's indexer exists to bound (`indexer.top_k`, `candidate.topk_blocks`).
A real 64K run therefore wants the indexer's top-k selection implemented
first; a run without it is possible but slow and unrepresentative.

## Determinism fixed (verified: two identical runs are byte-identical)

Two causes:
1. `xs_worker` treated a **short read as success** (`bad = r < 0 || got == 0`), so a
   request that stopped early was marked ready and the rest of the slot kept the
   previous expert's bytes. Now any short read mid-file is a failure; only the
   aligned tail at EOF is legitimate.
2. The **multi-threaded overlapped read path races**: with 8 I/O threads two
   identical runs differed in expert bytes (and produced different rank-4/5
   orderings). With one thread the same workload is byte-identical and still
   reads 21 GB in ~15 s (~1.4 GB/s). `KINDI_XS_THREADS` selects the count; the
   **default is 1**.

   Re-confirmed on 2026-12-11 at 160 tokens: two identical baseline runs (same
   ids 100..259, `--chunk 160 --xs 4`) differed at **159/160 positions,
   max|diff| 4.96** while the engine still defaulted to 8 threads. The doc said 1
   but `hip_moe/test_deepseek4_cpu.py:129` still passed `"8"`; it now passes `"1"`.
   Any bit-exact gate on this engine must run single-threaded, or it is measuring
   the race.

Evidence (512 tokens, chunk 8, identical command twice):

    pos 504 [74, 79, 4269, 73, 86]      pos 507 [1171, 80, 328, 261, 1200]
    pos 504 [74, 79, 4269, 73, 86]      pos 507 [1171, 80, 328, 261, 1200]
    pos 511 [71, 1171, 436, 411, 223]   rfail 0 fallbacks 0 miss 5036 bytes 35706 MB

Both runs also reproduce the clean pre-indexer tail exactly, so the earlier
74->73 / 71->1171 drift was this corruption, not the indexer.

## Indexer active beyond ncomp=512 (4096 tokens, measured)

4096 tokens, chunk 8, `--maxpos 65536`, deterministic xstore path:

    indexer: 42945 selections of top-512        (tokens 2047..4095 x 21 ratio-4 layers)
    rfail 0, fallbacks 0, miss 16396, bytes 116251 MB

Attention seconds per 8-token chunk (nk = compressed slots on a ratio-4 layer):

| pos | nk | attention/chunk | mode |
|-----|----|-----------------|------|
| 511 | 128 | 0.28 | full attention |
| 1023 | 256 | 0.28 | full |
| 2040 | 510 | 0.32 | full |
| 2048 | 513 | 0.38 | **selection active** |
| 2560 | 641 | 0.31 | selection |
| 3071 | 768 | 0.40 | selection |
| 4095 | 1024 | 0.30 | selection |

Attention is now **bounded** (~0.30-0.40 s per chunk) while the compressed
cache doubles from 512 to 1024 slots. The earlier 0.79-0.84 s figures were the
host-side top-k readback, removed by `k160_topk` (device, bit-identical to the
host path). At 64K (nk = 16384) the attended rows stay capped at 128 + 512
instead of 128 + 16384 - a 25x reduction in attention work.

Wall clock: 4096 tokens in ~18 min = **3.7 tok/s prefill**, still dominated by
the expert path (upload 0.79 s + moe 1.84 s per 8-token chunk) rather than
attention (0.30 s).

## Light-expert skipping with CPU deferral (implemented, measured - net loss here)

`KINDI_SKIP=tau` splits each token's routed pairs at `tau x max weight`: heavy
pairs go to the GPU (one upload, grouped kernels), light pairs run on the CPU
from the mapped file in a thread pool, overlapped with the queued GPU kernels,
and their weighted sum is added to the MoE output.

512 tokens, chunk 8:

| | tau=0 | tau=0.3 (29% skipped) |
|---|---|---|
| s/token | **0.24** | 0.27-0.30 |
| upload (s/chunk) | 0.64-0.77 | 0.41-0.78 |
| disk wait (s/chunk) | 0.19-0.43 | 0.11-0.28 |
| top-1 at pos 255 | 992 | 275 |
| top-1 at pos 383 | 126 | 235 |

What the skip does do: staging drops (upload -35%, acquire wait -60% at
128 tokens). What it costs: the CPU expert path is ~9.5 ms/layer even with
6 worker threads, against 3.4 ms for the grouped GPU kernels, so the CPU
becomes the critical path; and at 29% the top-1 changes at half the checked
positions.

This is the opposite balance to the Strata fork's 5070 result, where the GPU
expert path is the bottleneck. Here the GPU MoE is already 3.4 ms and staging
is the cost, so the trick only pays if the CPU path gets much faster (batched
AVX2 across experts via `dsv4_mv_batch`, which measured 148 GMAC/s vs 42.8
single) or if the threshold is kept low enough to be quality-neutral.
Default is off (`KINDI_SKIP=0`), so the validated path is unchanged.

## JEPA-style routing prediction: tested, does not beat the temporal baseline

`KINDI_TRACE=1` dumps (router logits, pre-FFN x) per layer; `tools/jepa_route_predict.py`
fits ridge predictors on half of a 128-token trace and evaluates on the other half,
measuring how much of layer l+1's true top-6 is recovered:

| predictor | recall@6 | coverage of true top-6 by top-12 |
|---|---|---|
| ridge from layer l's router logits | 0.478 | 0.622 |
| ridge from a random projection of x_l | 0.435 | 0.571 |
| temporal (same layer, previous token) | **0.596** | - |
| cross-layer (layer l's top-6, same token) | **0.030** | 0.030 |

- Cross-layer routing is essentially uncorrelated (3%): predicting layer l+1
  from layer l is not viable on this model.
- The learned predictors lose to the trivial temporal baseline.
- The temporal signal is what `xs_prefetch` already uses, unioned over an
  8-token chunk, which is why the measured hit rate is ~91%.

Mixture-of-Recursions (arXiv 2507.10524) routes recursion depth per token with
routers trained end-to-end, so it needs a retrained checkpoint; it cannot be
applied to a frozen DeepSeek-V4.

## Strata fork (latest README) - what it says about our bottlenecks

Reading `midokino/kuu-Strata-fork` (v0.2.12 engine, Dec 8 settings) gave three
directly relevant facts:

- **Prefill chunking**: they read prompts in `--prefill-chunk 8192` so each
  layer's experts cross PCIe once per 8K tokens. We were chunking at 8.
  Measured here on 512 tokens (identical outputs): chunk 8 = 0.24 s/token,
  32 = 0.17, 64 = 0.16, 128 = 0.14, 256 = 0.13 - a 1.85x prefill gain from a
  flag. The same applies to `hip_moe/prefill_exact.py` (Ornith-122B/35B),
  which still streams in 8-token chunks; K2 and Qwen4 already have slab
  prefills (`prefill_k2.py` KINDI_SLAB=2048, `prefill_qwen4_slab.py`).
- **`STRATA_DS4_PROMPT_SKIP=2`**: past layer 20, only the last 128 rows compute
  experts during long prompts. Not implemented here; it is the next big
  prefill lever.
- **`STRATA_DS4_DROP_SHARDS=1`**: on Windows a mapped file makes unbuffered
  reads of the same file slow. Tested in isolation
  (`tools/stress_mapped_read.py`): zero-byte completions appeared WITHOUT the
  mapping (864/1200) and vanished with it, so it is not our failure mode.

Their engine's balance is different from ours: decode is two thirds CPU-lane
expert compute at 43-48 GB/s of RAM, SSD wait is only 6-15%. Ours is
staging-bound with 4-8 tok/s, so the chunk and prompt-skip levers matter more
here than their kernel-level tuning.

## xstore read race: fixed (verified at 8 I/O threads)

The race was the failed-read path: `xs_acquire` released an expert's slot as
soon as one chunk reported state 3, while other chunk requests for the same
expert could still be in flight - they then wrote into a slot already given to
another expert. Fixed with `drop_slot`, which releases the slot only when
`pend == 0` (every chunk done).

Verified: 256 tokens, chunk 64, 8 I/O threads, two runs - **256/256 positions
identical** (top-1 and top-5), so concurrency is now safe and the default is
back to 8 threads. A zero-byte-read retry was tried and reverted: retrying
races the still-in-flight original and corrupts (24/128 identical).

## PROMPT_SKIP (Strata's `STRATA_DS4_PROMPT_SKIP=2`) - implemented

`KINDI_PROMPT_SKIP=L`: past layer L, only the last 128 rows of a chunk run the
FFN; older rows keep their attention output (they are outside every later
token's 128-row window). 512 tokens, chunk 256:

| | off | L=20 |
|---|---|---|
| s/token (pos 511 chunk) | 0.15 | **0.12** |
| rows skipped | 0 | 5888 (23 layers x 128 x 2) |
| top-1 at pos 511 | 71 | 71 |
| top-1 at pos 255 | 992 | 295 (992 at rank 2) |

About 20% off prefill for a small quality drift - the same trade Strata
reports (they measure it by KL). Off by default (`KINDI_PROMPT_SKIP=0`).

## Are we staging bound? (measured at chunk 256, 512 tokens)

Per-token split at chunk 256 (two runs, 512/512 identical):

| phase | s/token | share |
|---|---|---|
| expert staging (copy + H2D) | 0.039 | 28% |
| MoE compute (router, grouped kernels, combine) | 0.062 | 44% |
| attention | 0.037 | 26% |
| FFN rest + head | 0.004 | 3% |
| **total** | **0.14** | |

At chunk 8 staging was 0.10 of 0.24 s/token (42%); large chunks amortise it.
So the bound has moved off staging and onto MoE compute and attention.

Two bugs found while measuring this:
- `_upload_experts` overwrote the expert slab on the copy stream while the
  previous layer's kernels were still reading it (the removed `xn` readback had
  been serialising it by accident). It now waits for the default stream first.
- `xn_host` (4 MB) was being read back every layer even with skipping off; it
  is now fetched only when the light-expert path runs.

Ways off the remaining bound, in expected order: a VRAM expert cache (about
4 GB free = ~600 slots, and the xstore hit rate is ~91%), fewer expert bytes
(4:8-sparse / lower-bit), and only then more kernel work.

## Prefill vs decode: two different levers (byte arithmetic)

Expert traffic for a prompt depends entirely on ordering:

| ordering | bytes for a 64K prompt | staging @2.65 GB/s |
|---|---|---|
| token-major, chunk 8 | 115 TB | 12 h |
| token-major, chunk 256 | 11.7 TB | 74 min |
| token-major, chunk 2048 | 1.5 TB | 9 min |
| layer-major (one pass per layer) | **47 GB** | **18 s** |

Token-major re-uploads every layer's expert set once per chunk, so traffic
scales with prompt/chunk; layer-major uploads each layer's <=160 experts once
for the whole prompt and is constant. This is why `hip_moe/prefill_exact.py`
(Ornith) and Strata's slab prefill are layer-major, and why the chunk sweep
kept improving - it is the same lever pushed asymptotically.

A VRAM expert cache does not help prefill: at chunk 256 each layer needs
~1.06 GB and the cache would have to hold all 43 layers (45 GB) to avoid a
re-upload. It does help decode: at T=1 the routed set is 1.75 GB/token and a
4 GB cache (~14 experts x 43 layers) with the 91% RAM hit rate removes most of
that traffic.

Plan: layer-major prefill for the device engine (upload each layer's union
once, then run its token chunks), and a VRAM expert cache for decode.

### Chunk sweet spot (measured)

| chunk | s/token | note |
|---|---|---|
| 128 | 0.14 | |
| 256 | 0.13-0.14 | best; union ~160 experts/layer |
| 512 | 0.16 | worse: the slab (1.06 GB/layer) and the 3949-slot store thrash, `resident 0`, every expert falls back to the mapping |

Token-major saturates at chunk ~256 because each layer's union is already the
whole layer. Beyond that only layer-major ordering reduces traffic.

## VRAM expert cache (fixed, bit-identical, +44% decode)

`KINDI_EXPERT_CACHE_MB=N` keeps expert slabs in VRAM keyed by (layer, expert):
an admitted expert is a device-to-device copy into the per-layer slab, so a hit
never touches PCIe.

Two bugs and one policy fault, all fixed:

1. **Shared pin buffer clobbered by the async H2D.** The first version reused one
   pinned staging buffer while `hipMemcpyAsync` was still reading it, so each
   next expert overwrote the in-flight copy -> garbage logits. The working path
   stages every expert at its own offset and syncs once. Fixed; identical now.
2. **Eviction wrote into a rotating slot, not the evicted key's slot.** Under a
   non-sequential access order that would alias a live key and return the wrong
   expert. Eviction now reuses the evicted entry's own slot.
3. **It filled every miss and could exceed VRAM.** 6-10 GB requests silently
   paged (worse: 0.309-0.362 s/token than 4 GB at 0.297). Now:
   - an expert enters VRAM only on its **second** selection; one-shot experts go
     straight into the slab (1977 one-shot selections skipped in the 48-token run)
   - the cache is capped at `total VRAM - dense bytes - 1 GiB` (the dense trunk
     uploads lazily, so init-time "free" is misleading); the cap kept 1.16 GiB
     free and made 4/10 GB requests all resolve to the same 3076 MB, same speed.

Measured, 48 greedy tokens from the 167-token prompt (decode `--chunk 1`), RX 6700 XT:

| cache | slots | hits | fills | s/token | tok/s |
|---|---|---|---|---|---|
| off | - | - | - | 0.407 | 2.46 |
| 2 GB | 289 | 59% | 3114 | 0.308 | 3.25 |
| 4 GB (capped 3.0 GB) | 434 | 69% | 1903 | **0.282** | **3.55** |

Correctness: full logits dumped for 48 positions, cache on vs off ->
`array_equal True`, max |diff| 0.000e+00, argmax 48/48 (also 64/64 on a
chunk-64 prefill run). The win is real and cannot move the output.

An oversized cache is not free even inside VRAM: DwarfStar's own SSD-streaming
guide warns "an oversized expert cache can displace those weights and slow
decoding. More cache helps only while the rest of the working set still fits" -
measured here as the 6-10 GB slowdown.

Next lever for this cache is not more slots but a **per-layer hot list** (top-N
by selection frequency, shipped statically) instead of a global LRU, which is
what DwarfStar ships (`ds4_streaming_hotlist.inc`, "sorted by hits/weight").
The online router is not a predictor: it selects, it does not look ahead.
Hash-routed layers 0-2 are the exception - their expert set is a deterministic
function of the token id (`ffn_gate_tid2eid`), so for prefill their union is
known before the forward, and in decode the next token's hash-layer experts are
known the moment the token is sampled. That is exact prefetch, not prediction.

## Public sources (checked 2026-12) and what they change

Primary sources: the official `deepseek-ai/DeepSeek-V4-Flash-0731` model card
(arXiv 2606.19348), `0xSero/DeepSeek-V4-Flash-180B` (the REAP K160 recipe),
`shi0203/DeepSeek-V4-Flash-0731-K160-REAP-GGUF` (the exact compact-GGUF
conversion path), and `antirez/ds4` (DwarfStar, a standalone V4/V4.1 engine with
ROCm/CUDA/Metal backends).

Confirmed facts:

- V4-Flash-0731: 43 layers, hidden 4096, 1 shared + **6 routed** experts per
  token, 1M context, and **DSpark MTP attached to the same checkpoint**
  (`--speculative-config '{"method":"dspark","num_speculative_tokens":7}'` in
  the official vLLM recipe; SGLang `--speculative-algorithm DSPARK`).
- Our file is REAP K160 (`reap.enabled True`, `keep_count 160` on all 43
  layers, `reap.layout ds4-compact-v1`): 256 -> 160 routed experts, top-6
  unchanged, expert ids remapped. The hash layers 0-2 carry a remapped
  `ffn_gate_tid2eid` (verified max value 159, no stale 256-space indices), so
  their deterministic routing is intact. **No engram keys, no engram tensors.**
- The routed experts are natively MXFP4 in the official checkpoint (96% of the
  weights); community GGUFs that requantize them introduce 5-30% weight error,
  and this Q2_XXS file is a heavy requant. Quality must be judged against the
  same file on another engine, not against the BF16/MXFP4 original.
- Engram is a separate DeepSeek paper/module and is **not** in V4-Flash. It is
  in V4.1: 2 layers (1 and 14), 4-gram hashing, 8 heads x 24 columns x 256 dim,
  264-byte rows. The tables are external files referenced by path/offset, not
  GGUF payload; DwarfStar reads them through an uncached fd, one row at a time
  ("no whole table allocation", tables stay on disk in every mode) and has an
  explicit dead/masked path (`DS4_ENGRAM_DEAD = -1`, "the graph must suppress
  Engram at masked positions"). So running 4.1 without engram is supported by
  construction: mask every position, skip the lookups, accept the loss on
  static-memory patterns. Our 96 GB 4.1 file does not ship the tables, and its
  in-file tensor names differ from dsv41.py's (`engram_wkv`/`engram_q`/`engram_k`
  vs `engram_kv`/`engram_gate`), so the CPU-first 4.1 track should start with
  the engram module off until those tables exist.
- DwarfStar's SSD-streaming guidance matches our measurements: "an oversized
  expert cache can displace those weights and slow decoding"; it ships a
  measured per-layer hot list instead of a plain LRU; and for prefill it reads
  selected experts in *file order*, combining adjacent reads, while single-token
  decode keeps its original read order "which avoids a slowdown with small
  expert caches". The read-order sort is a cheap change for our xstore.
- DwarfStar's MTP evidence: MTP2 roughly doubles decode at long context on a
  DGX Spark (24.4 tok/s at 200K), and `--mtp` raised Qwen4-35B from 71 -> 105
  tok/s on an M5 Max. On our CPU track the measured acceptance was lower
  (0.50-0.62 accepted per round, K=1..5); on the GPU the question is whether
  drafting cost (0.07 s/step, CPU) stays below the accepted-token saving, so it
  needs a direct measurement before it becomes a default.

## MTP (DSpark) drafter on the GPU path: measured, currently a loss

The drafter file works: on the CPU target it accepts **0.45 drafts/round at k=4
(11.4% of drafts)** and ~50% top-1, matching the earlier TPP numbers. Two things
stop it paying on the GPU path:

1. **The target hidden state drifts.** The MTP consumes the target's HC state
   before the output head. GPU vs CPU on the same 14-token prompt: all four HC
   rows are cos 0.987-0.997 at pos 13 (max |d| 9.4 on a norm of 1091), while the
   target's own logits argmax matches at every position. Feeding the MTP the CPU
   hidden puts the target's next token at rank 2; feeding it the GPU hidden drops
   that token out of the top 5 and the draft becomes noise. Measured GPU
   acceptance over 12 rounds: **0/12**. This is not a wiring bug - MTP logits on
   the CPU and GPU hidden were bit-comparable (top-5 identical, cos 0.99992) when
   given the same input, and the output-head matvec is bit-identical.
2. **Batched verify is expensive**: T=2 measured 1.16 s vs 0.505 s for a plain
   token at the same position, so even 50% acceptance is marginal unless the
   verify path gets cheaper or the drafts share the token's expert set.

What would change the verdict: numerical parity work on the GPU attention /
compressor (to keep the drafter's input on the CPU trajectory), or a drafter
that does not consume hidden states at all. The latter is what
the DRAFTER-SPEC design describes (external design note, not in this tree; the
contract is restated in `speculate()`'s docstring): suffix/trie over committed
token ids, exact target verification, checkpoint/replay on rejection. Its own
Qwen measurements were
1.17-1.19x aggregate, 1.84-2.03x on repetitive prompts, and it is insensitive to
GPU/CPU numerical drift. The verification contract in that spec (compare each
proposal to the preceding input position's greedy prediction; checkpoint KV and
recurrent state before the block, restore on rejection; never continue on stale
state) is what any speculative loop here must implement.

The 1.22 GB `DeepSeek-V4-Flash-0731-K160-REAP-MTP-...gguf` is a plain MTP block
(32 tensors, `dspark.stage_count 1`, no markov/selector tensors), so there is no
extra DSpark head to enable; the 50% top-1 is the file's ceiling.

## Memory split and the 31-experts/layer plan (measured)

Exact bytes from the GGUF: one expert = **7.08 MB** (gate 2.16 + up 2.16 + down
2.75), 160 experts/layer x 43 = **48.70 GB** of experts; one token's route is
6 x 7.08 x 43 = **1.83 GB** of expert bytes. Dense trunk 8.77 GB, of which the
F16 token embedding (1.06 GB) is already host-side (only a row is read per
token) and the Q8 attention + output head (7.2 GB) is what actually sits in VRAM.

That is why the current engine is at ~11.9 GB: 7.2 GB dense + 2.6 GB cache +
overhead. The repo's own 31-experts/layer plan (commit dd2011b) reaches 9.5 GB of
experts on the card only by putting the **dense trunk in RAM** - the opposite of
what this engine does. With 12 GB there are two honest splits:

| split | dense | expert cache | decode |
|---|---|---|---|
| dense on card (today) | 7.2 GB | 2.6-4 GB (~10-14/layer) | 3.5 tok/s |
| dense on CPU, experts on card | 0 GB | ~9.5 GB (31/layer) | ~3 tok/s (CPU dense ~0.2-0.3 s/token) |
| Q6 dense on card | ~5.0 GB | ~4.5 GB (~16/layer) | ~3.5 tok/s, quality gate |

## Per-layer hot set (implemented, measured)

`KINDI_HOT=1` counts real decode selections for `KINDI_HOT_REPIN` steps, then
pins each layer's top-N to its own slot block. At 1.2 GB it rescues the cache
(2.02 -> 2.50 tok/s, 100% of pinned selections hit); at 2.56 GB it loses to the
adaptive LRU (3.17 vs 3.52) because 8/layer only covers ~48% of selections and
the rest take the direct path. A predictor is not needed: the router output is
already exact and free.

## Speculative decode (suffix/trie)

`speculate()` implements the DRAFTER-SPEC contract: suffix proposals over
committed ids, one `verify` block, compare each draft with the preceding input
position, checkpoint/restore the window ring + compressor/indexer rings on
rejection, replay the accepted prefix. A 12-token run is token-exact (11/11);
a 64-token run still diverges at id 49 (49/63), which is either the compressor
ring rollback or batched-vs-serial logits and is under investigation. Speed is
not yet a win: the proposer fires on 6 of 54 rounds on that prompt.

## Mapped mode (Strata-style): no arena, OS page cache (measured)

`--xs 0` returns expert pointers straight from the GGUF mapping; there is no
slot arena and no `pread` scratch, so the OS page cache owns residency and the
memory is reclaimable. Same 48 decode tokens, 3 GB VRAM cache:

| host holding | decode |
|---|---|
| 28 GB arena | 3.52 tok/s |
| 6 GB arena | 3.25 tok/s |
| none (mapped) | **3.16 tok/s** |

3% slower than the 6 GB arena, with 6 GB less committed RAM and no second copy
of anything. This is now the default (`--xs 0`).

The `arxiv-ML-Techs` corpus has a normative expert-cache spec
(`EXPERT_CACHE_V0_1.md`) that explains our cache results: the papers' working
range is 25-50% of experts resident, and below n_experts/8 (12.5%) it expects
protected evictions and hit-rate collapse. Our 3 GB cache is 10/160 = 6% and the
1.2 GB cache (4/layer) collapsed to 2% hits, exactly as the spec predicts. It
also defers retention/hysteresis as a state machine that needs its own gate
(our pinning lost to the LRU at the same size), and specifies the adjacent-layer
gate predictor (layer l+1's gate on layer l's hidden, no training, ~82.5%
coverage) as the correct prefetch signal instead of a learned JEPA predictor.

## Host I/O paths measured (negative results kept)

Isolated with the expert cache off (48 decode tokens, same prompt):

| path | decode |
|---|---|
| mapped file + pinned gather -> H2D | **2.39 tok/s** (0.418 s/token) |
| mapped file + direct `hipMemcpyAsync` from the mapping (no CPU copy) | 2.11 tok/s (0.474 s/token) |

Direct HIP DMA from the mapped file is 13% slower: the driver's pageable
pin/copy path costs more than the engine's own gather into pinned memory. The
pinned staging path stays.

Arena size, cache on: 0.25 GB = 2.34 tok/s, 1 GB = 2.74, mapped/no arena = 3.16,
6 GB = 3.25, 28 GB = 3.52. A small explicit ring loses to the OS page cache,
which is the best small-RAM holding because it is elastic and reclaimable.

Why GPUDirect Storage is not the next step here: uGDS/GDS is NVMe -> VRAM
peer-to-peer and is Linux (user-space NVMe + kernel module). The Windows path is
DirectStorage (D3D12), which would require importing a D3D12 buffer into HIP via
`hipImportExternalMemory`/shared fences (unproven on Windows HIP). The reported
12x batch gain is for 4-8 KiB requests at batch 128; our reads are 2.16 MB per
tensor, so it does not transfer, and the host copy it would remove is only about
0.06 s/token.

## Windows NVMe -> VRAM: DirectStorage + HIP interop proven (measured)

The bridge works on this box: NVMe -> DirectStorage 1.4 -> shared `ID3D12Resource`
-> `hipImportExternalMemory` (`hipExternalMemoryHandleTypeD3D12Resource`) ->
HIP pointer. Probes in `tools/`:

- `hip_d3d12_probe.cpp`: D3D12 shared buffer imported into HIP, HIP kernel writes
  a pattern, D3D12 readback matches (`40 41 42 43`).
- `dstorage_hip_probe.cpp`: DirectStorage reads 64 MiB of the GGUF into the
  shared buffer, HIP copies it out: **0/67,108,864 bytes differ**; sustained
  **2.65 GB/s** over 8 x 64 MiB reads.

Why it is not the default path: DirectStorage uses bypass I/O, so it cannot use
the OS page cache. Our page-cache + pinned-gather staging runs at ~6.7 GB/s when
warm (0.09 s for the ~0.6 GB/token that misses the VRAM cache); DirectStorage at
2.65 GB/s would take ~0.21 s/token. It is the right path only when RAM is tight
or the working set is cold. The interop itself is proven and reusable.

Build notes: the HIP/DirectStorage DLLs must sit beside the exe
(`amdhip64_7.dll`, `amd_comgr.dll`, `rocm_kpack.dll`, `dstorage.dll`,
`dstoragecore.dll`), otherwise `C:\Windows\System32`'s runtime loads and reports
0 devices; queue capacity must be >= 128 (0x80).

## Prefill chunk sweep (1024 tokens, mapped mode)

chunk 256: 0.13 s/token; chunk 512: **0.12 s/token**; chunk 1024: 0.16 s/token.
The 1024 regression is the attention term (T x ncomp); 512 is the largest chunk
before it. Still token-major, so the layer-major rewrite remains the big lever.

## Verify/forward parity: canonical expert order (fixed, bit-identical)

The speculative loop needs `verify(T)` to leave exactly the state of T serial forwards.
It did not: 16 tokens, serial vs `--chunk 1`, **10/16 argmax, max|d| 2.68**; deterministic
(two identical runs byte-identical). Two seeds, both fixed:

1. **Pair accumulation order.** `forward` summed the six experts in route order, `verify`
   in ascending expert-id order. Both now sort ascending (EXPERT_CACHE INV-7).
2. **The two routers were 1 ulp apart.** `R.route` (torch) vs `_route_np` (numpy) on the
   normalised weights differ by 1 ulp on 10/20 random rows. `forward` now uses `_route_np`.

Measured after: **16/16 bit-equal at T=1 and T=4** (`array_equal`, max|d| 0); 64-token
speculative run **PARITY EXACT (63/63 ids)**. Layers 0-2 were already bit-identical; the
first divergence was layer 3 (first non-hash layer) before the fix, then monotone growth.

## Gate-predictor slab prefetch: measured loss (negative, stashed)

The Fate-style next-layer gate predictor with double-buffered slabs was measured at
**1028/2016 prefetches used, 0.580-0.797 s/token vs 0.277 (3.61 tok/s)** off; logits
bit-identical. It is structurally dominated: at ~51% coverage it moves 10 prefetched +
6 x 49% re-uploaded experts per layer (~12.9) instead of 6, and the shared pinned staging
buffer forces a copy-stream sync per layer. The VRAM expert cache (69% hit) already
covers the same bytes without the extra reads. Stashed, not committed.

## TPP rollback: the window ring is restored (fixed)

`rollback_compressor` restored the compressor ring and replayed the committed prefix, but
the 128-row raw KV ring kept the rejected block's rows; a later token reads them as older
positions (slot `p%128` is read at `q` whenever `p = q - r + 128`). Now the rejected tail's
rows are restored and the committed rows are kept: rejected rows max|d| **0.0**, committed
rows 11.69 (real KV kept). The bug is latent below 128 tokens, which is why the 14-token
parity run passed.

## VRAM reserve now includes the KV cache

The cache cap subtracted a fixed 512 MB for KV+workspaces; KV is context-sized (measured:
**58 MB at 4K, 375 MB at 32K, 738 MB at 64K fp32**). The reserve now includes it: at an
11 GB total budget the expert cache is 1662 / 1344 / 981 MB for 4K / 32K / 64K. At 64K the
cache drops below the n_experts/8 regime - rot4 KV (81 MB) would give back ~650 MB.

## Batched CPU expert lane: the light-expert skip now pays (measured)

`_cpu_experts` ran one row per kernel call; each expert's pairs are now one
`dsv4_mv_batch` pass (the measured 148 vs 42.8 GMAC/s path). 512 tokens, chunk 8,
mapped mode:

| tau | s/token | light experts on CPU |
|---|---:|---:|
| 0 | 0.2419 | 0 |
| **0.3** | **0.2260** | 35,605 |
| 0.5 | 0.2313 | 62,617 |

Previously tau=0.3 was a loss (0.27-0.30 vs 0.24); the batched lane flips the
sign. Quality drift is unchanged and still keeps the default at 0: top-1 at
pos 511 is 71 in both, ranks 4-5 of the top-5 differ.

## Reference/CPU caches sized by context

The reference and the CpuModel/TPP compressed caches were fixed at
`window + 4096` rows, which caps them at ~16K tokens. They now size from
`KINDI_DSV4_MAXPOS` (default 16384): r=4 layers get `maxpos/4 + 16` rows. A
full 32K oracle run is ~7 h, so long-context validation remains the device's
self-consistency gates plus the oracle at the largest feasible prefix.

## rot4 KV on real DS4 rows: the codec error is measured before the port

Numpy port of the `moe_mv.cu` codec (seeded signs + normalized Hadamard, per-32
f16 RMS scale, 3-bit Lloyd-Max) on the real layer-2 KV row of the d2 dump:

| format | B / 512 values | rel err | cos | max abs |
|---|---:|---:|---:|---:|
| f16 | 1024 | 2.0e-04 | 1.0000001 | 7.6e-04 |
| q8 per 32 | 544 | 5.1e-03 | 0.9999874 | 8.6e-03 |
| **rot4 (3-bit)** | **224** | **1.70e-01** | 0.9853787 | 2.8e-01 |

The rotation round-trip itself is exact (2.2e-07), so the 17% is the 3-bit
quantization. On the 64 real q heads the score error is max 0.275 against
|s| max 5.37 (worst-case attention weight ratio 32%). rot4 is still the right
9.1x compression to *aim* for - the K2/Qwen engines ship it - but for DS4 the
first step should be f16 KV (2x, negligible error) with rot4 behind an
end-to-end KL gate, not assumed. At 64K: 738 MB fp32 -> 369 f16 -> 81 rot4.

## f16 KV path: the write and the read are exact; the 0.098 KL is the rounding itself

`KINDI_KV_F16=1` stores the KV cache rows as f16: `k160_cache_write`/`k160_row_write`
encode, `k160_attn`/`k160_attn_idx` decode (the kernels take `void*` + a `kvh` flag, so
the f32 path stays selectable for the comparison). The indexer key array stays f32.
Measured cost model: 738 MB fp32 -> 369 MB at 64K (375 -> 188 at 32K); the codec probe
puts the row error at 2.0e-4 (vs 1.7e-1 for rot4).

Three measurements settle the P1-2 question (16 tokens, ids 100..115, layer 2
unless stated; hooks: `--kv-dump PREFIX --kv-layer 0,2` and
`KINDI_DSV4_KV_SRC=1`, tools `tools/kv_f16_diff.py`, `tools/ds4_attn_ref.py`):

1. **The write is exact rounding.** With `KINDI_DSV4_KV_SRC=1` the engine saves
   the pre-write source rows *and* the stored row in the same run; the f16 store
   equals `cast(source)` bit for bit on 16/16 attention rows and 4/4 compressed
   rows. Cross-run, layer 0's 128 attention rows - one per position, each written
   before any f16 read could feed back - are 128/128 bit-identical after casting.
   A difference between the two runs' later layers is inherited from upstream
   attention, not a corrupted write.
2. **The read is exact.** `tools/ds4_attn_ref.py` recomputes `k160_attn` in
   NumPy from the same dumped cache rows (MQA, k doubles as v, the per-head sink,
   window order newest-first then the compressed rows). GPU `o_pre` vs NumPy:
   max|diff| 4.9e-07 on max|o| 2.53, i.e. 1.9e-07 relative.
3. **The cost is the rounding, accumulated.** At one layer/position the f16 cache
   changes the attention output by 5.7e-04 absolute (2.3e-04 relative). End to
   end, f32 vs f16 KV on the same 16 ids: **mean KL 9.83e-2, max 3.58e-1,
   argmax agreement 7/16 (43.75%)** - exactly the recorded "GPU KL 0.098 / 0.358 /
   43.8%", reproduced.

So there is no GPU bug in the f16 path: it stores `round(f32)` and reads it
correctly. The 0.098 is what f16 KV costs *this* model at 16 tokens (one 512-dim
KV head, IQ2XXS experts, so the residual stream is sensitive). The CPU oracle's
6.4e-7 is not a reference for it: at layer 0 / pos 0 the oracle's f32 KV row and
the GPU's f32 row share **0/512** bits and differ by **6.887e-3** (the oracle
runs dense weights in f16, the GPU uses the file's Q8_0/F16 bytes), while the
f16 rounding itself is only ~2e-4. Both implementations round exactly - the
oracle's store is `stored == cast(src)` on 512/512 bits - but they are two
different numerical models, and the two KL numbers measure each model's own
sensitivity. Compare codecs within one implementation, and by median/tail rather
than mean KL (an independent engine, Radiance, reports the same thing on Qwen4:
int8 KV mean KL 0.1366 against stable-position 0.00146).

Decision unchanged until a rot4/turbo3 codec is measured the same way: **f16
stays opt-in**, rot4 stays behind the same gate. A codec now has to beat 0.098
mean KL, not 6.4e-7.

## The serial forward path does not implement the indexer (found in the T1 parity work)

`verify()` writes the indexer keys and, past 512 compressed rows (2048 tokens), attends
to the raw window plus only the top-512 compressed rows - the model's mask. `forward()`
never touches the indexer (`_lid` is unused there) and attends to every compressed row.
Below 2048 tokens the two agree (proven bit-exact in T1); beyond it `forward` is a
different, fuller attention than the model specifies. The target-only arm should run
`verify()`, or `forward()` should get the same indexer block.

## Part 15 research set (MoE streaming, DeepSeek V4, Qwen): what changes here

Read from `part-15-filtered-moe-streaming-deepseek-v4-qwen.md` (77 rows). Numbers are
author-reported; none was re-measured here. Only the rows that touch this engine:

| paper | claim | our status | action |
|---|---|---|---|
| 2609.15627 V4-Flash on gfx90a | routed-expert **W2 layout** fix restores correctness on AMD | our downT path validated 2.2e-7 vs the q8 ref | keep `test_dsv4_moe` down-layout as a regression gate |
| 2606.21868 WiSP | prefetching does not help under one VRAM budget | matches our measured slab-prefetch loss (0.58-0.80 vs 0.277 s/tok) | prefetch stays stashed |
| 2608.12103 Who Owns the Expert Cache | the OS page cache as the expert tier is 1.09-1.10x faster steady decode | matches mapped mode beating small arenas (3.16 vs 3.25 tok/s at 6 GB) | mapped stays default for small RAM budgets |
| 2602.03921 SpecMD / 2511.05814 | least-stale eviction; LFU beats LRU on real traces | we run LRU + second-touch admission | candidate eviction upgrade after the 32K run |
| 2605.02568 StreamIndex / 2611.02508 AttentionIndex | indexer top-k without materialising scores; inverted index selection | `k160_topk` materialises `Dlscore` (nk) and does k sequential scans; at 64K nk=16384 | attention-side hot spot for 64K - next kernel after KV |
| 2609.24698 Tree SD for V4 | tree verify under online compression, accepted length 2.83-3.41 | suffix spec accepts 0.09/round (16.7% of drafts) | the spec upgrade path, with the 2610.34440 byte model |
| 2606.26744 HyperDFlash | condition the drafter on **pre-collapse residual** states | our MTP consumes the post-HC state and accepts 0/12 on GPU | addresses the measured hidden drift |
| 2606.09079 FlashMemory V4 | KV placement 3.73 -> 0.37 GB, 2.8x | our 64K KV is 0.74 GB fp32 (0.37 f16) | f16 KV path is implemented (opt-in); rot4 gated |
| 2608.08081 RotaryQuant | bit-width per architectural role + fused 3-bit KV | rot4 codec measured at 17% row error | supports f16 first, rot4 only behind the KL gate |
| 2609.13537 Dynamic HBM Repartitioning | move the weight/KV boundary at runtime | our reserve is static per maxpos | future: one pool for weights+KV |
| 2612.15161 Expert Tiering on Unified Memory | 30 tok/s at 82 GiB with 60% experts resident | our tiers: VRAM cache + RAM page cache + file | validates the tier design; the gap is residency, not plumbing |

The two with near-term value here are **StreamIndex-style indexer top-k** (it removes a
k-scan over nk at 64K) and **tree verification** (our suffix drafter is exact but rarely
accepted). Both need the GPU.

## f16 KV gate: FAILED on logits (default stays f32)

Same 16 tokens, `KINDI_KV_F16=0` vs `1`, dumped logits compared
(`--max 16 --maxpos 4096`, mapped mode). Control: f32 vs f32 rerun is
**bit-identical** (max|d| 0.0), so the engine is deterministic and the
difference is the KV dtype alone.

| positions | max abs logit diff | argmax agreement |
|---|---|---|
| 0 (1 KV row) | 0.149 (|logit|max 42) | same |
| 1 | 1.229 | flipped |
| 2 | 1.746 | same |
| 3 | 3.719 | flipped |
| all 16 | 4.588 (mean 0.320) | 43.8% |

The codec row error is 2e-4 relative (measured), so the model amplifies a
tiny KV perturbation about 1000x by the logits - this is model
sensitivity, not a codec bug (the same amplification explains why rot4 at
1.7e-1 would be unusable). f16 KV stays opt-in for memory-limited runs
only; it is not an exactness-preserving option and the default remains
f32. 64K KV stays 738 MB.

## Radix top-k gate: PASSED (now the default)

`KINDI_GPU_TESTS=1 python hip_moe/test_topk_radix.py` on the 6700 XT at
the real 64K indexer size (n=16384, k=512): the selected index set is
exactly equal to the legacy kernel's, and the kernel is **31x faster**
(2.928 ms -> 0.094 ms; normal 24.7x). `KINDI_TOPK_RADIX` now defaults to 1;
set it to 0 for the old scan kernel.

## Prefill split (T6 groundwork, 512-token chunk, maxpos 4096)

Per chunk, warm page cache: upload 9.1 s, moe 9.6 s, attn 38.7 s, rest 9.2 s, head 0.4 s
(~0.13 s/token). Cold cache the upload/moe buckets are ~5x larger (50/51 s); attn is
stable across runs, so it is the one genuinely restructurable cost (~24% warm).
Sub-timers on the per-token loop (last layer): q 0.08 kv 0.03 comp 0.04 idx 0.04
core 0.02 o 0.14 s - spread over launches, not one kernel. Launch cost itself is
~8 us (measured), so the win is in batching the per-token launches, i.e. T6.

## f16 KV: CPU oracle vs GPU gate disagree - open question

The CPU reference with f16-rounded KV writes (KINDI_REF_KV_F16=1, same code path,
shares no GPU code) gives KL(f32||f16) 6.4e-7 mean, 1.3e-6 max, argmax 16/16 agree
on 8 tokens. The GPU engine gives KL 0.098 mean / 0.358 max, argmax 43.8% on 16.
The kernel-level test proves the f16 attention kernels are exact given the cache
contents, and the engine is deterministic, so the GPU-side difference is NOT the
codec rounding the oracle models - something else in the GPU path reacts to the
f16 cache. Unresolved; f16 stays opt-in until it is explained.

## >2048-token forward/verify parity: PASSED (after the attn_idx row fix)

2100-token prompt (indexer engaged), 4 generated tokens, k=4:
PARITY(k=4): EXACT (3/3 ids). Both arms run the corrected win+cidx row
mapping (6601c1c); below 2048 tokens the indexer never engages, which is
why the earlier 64-token parity could not see the bug.

## LFU vs LRU on the real engine: inconclusive at 2 GB cache (recorded)

128 prompt + 128 decode tokens, KINDI_EXPERT_CACHE_MB=2000 (282 slots, 6.5 per
layer): both policies report 0 hits / 3671 misses, 0 fills, 3671 one-shot.
With 6.5 slots per layer and 6 experts per token, no expert survives to a
second selection, so admission never fires and eviction never chooses. At this
residency the policy question is moot; the CPU policy test (e01cbf4) covers the
mechanics, and a meaningful comparison needs a residency the 12 GB card cannot
give (the dense trunk takes 8.77 GB). LFU stays opt-in and unclaimed.

## k staircase (code prompt, 16 tokens): k=2 is the efficient point

k=2: 2.23 tok/s, 2 accepted (100% of drafts), verify 1.08 s
k=4: 2.26 tok/s, 2 accepted (50%), verify 2.31 s
k=8: 2.08 tok/s, 2 accepted (25%), verify 2.83 s

The same 15 ids come out at every k (exactness holds), but the accepted
count does not grow with k: the suffix drafter yields ~2 acceptable tokens
on this prompt. Larger k is pure verify overhead - so tree verification is
not worth building until the drafter improves (the HyperDFlash pre-collapse
residual idea), and the default k should stay small.
