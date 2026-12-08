# Expert streaming method for Kindi (Ornith-1.5, 8-12 GB GPUs)

This is the three-way design (memory hierarchy / IQ kernels / scheduling skeptic) reduced to one
buildable method. The target is not "run a 79 GB model slowly"; it is "run a 42 GB IQ2 model with
only the routed experts crossing PCIe, hot experts in VRAM, the rest in host RAM, and only the
cold tail on disk".

## 1. Why the current 0.97 s/token is expected

| item | current Q4_K_M | target UD-IQ2_XXS |
|---|---|---|
| file | 79.4 GB | 42.0 GB |
| experts | 72.8 GB | ~37 GB |
| active expert bytes/token (8/256 x 48 layers) | 2.26 GB | ~0.93 GB |
| what fits in 12 GB VRAM + 48 GB RAM | ~46 GB | all of it |
| source of a miss | SSD 2.4 GB/s | host RAM -> PCIe 24 GB/s |
| floor | 2.26 / 2.4 = 0.94 s/token | 0.93 / 24 = 39 ms/token |

The 79 GB file cannot fit, so ~60% of every token is read from the SSD. No cache policy fixes that.
The 42 GB file fits; then the SSD is used once to fill RAM, and decode is a PCIe/host-RAM problem.

## 2. The debate, resolved

**Memory architect** wanted a host pinned arena with an LRU, a small VRAM slot pool, and prefetch.
**Kernel engineer** wanted IQ2/IQ1/IQ3 decoded inline from the GGUF so the weights are never expanded.
**Skeptic** pointed out that (a) the 16 GB tier cannot hold 122B no matter the cache, (b) PCIe is
24 GB/s so 0.93 GB/token is a 39 ms floor, and (c) any prefetch that displaces a real miss is a loss.

Resolution:

- Host RAM is the **expert store**, not a cache of a file that does not fit.
- VRAM is a **small LRU slot pool** (dense/head/KV first), not a static 3.5 GB plan.
- Expert weights stay **IQ2/IQ1/IQ3 compressed**; decode inline with int8 dots. Do not expand to Q8/F16.
- Only the routed 8/layer are copied/loaded. A guessed prefetch is allowed only into a free slot.
- CPU computation is a **second lane** for the fraction of misses that would otherwise wait on PCIe.
- 16 GB systems run the 35B fast and the 122B at ~1 tok/s; that is the honest tier.

## 3. Memory layout

### 12 GB VRAM + 48 GB RAM (max tier)

| VRAM | GB |
|---|---|
| dense + head (Q4/Q8) | 5.9 |
| GDN state (36 layers, 64 heads x 128 x 128) | 0.15 |
| attention KV, rot4, 4K | 0.05 |
| activations / logits / scratch | 0.8 |
| **expert slots (LRU)** | **~4.5-5.0** |

At ~3.0 MB/expert (IQ2 mix) that is ~35-40 slots/layer. Host store: 37 GB experts (30-32 GB
pinned + page cache tail). Disk: only the cold tail and the initial fill.

### 8 GB VRAM tiers

| tier | dense+head | state+KV+act | expert slots | host store | expected |
|---|---|---|---|---|---|
| 8+48 | 5.9 | 1.0 | ~1.0 GB (10-15/layer) | 37 GB (30 pinned + 7 page) | 30-40 tok/s |
| 8+32 | 5.9 | 1.0 | ~1.0 GB | ~28 GB (24 pinned + 4 page), ~9 GB SSD | 8-12 tok/s |
| 8+16 | 5.9 | 1.0 | ~1.0 GB | ~10 GB, ~27 GB SSD | ~1 tok/s for 122B; 35B 40-60 |

### rot4 KV

`kindi/kv_turbo.py` already provides rot4: seeded block-diagonal Hadamard rotation, one RMS scale
per 32 values, 14 B/32 values, ~4.57x smaller than f16. For Ornith-122B (12 attention layers,
nkv=2, hd=256):

- fp32 KV at 4K: ~0.20 GB; rot4: ~0.02 GB.
- fp32 KV at 32K: ~1.6 GB; rot4: ~0.17 GB -> frees ~1.4 GB for expert slots or context.
- GDN state is constant (~0.15 GB) and does not grow with context.

The codec is done; the missing piece is a qwen35moe HIP attention store/dot for rot4 rows.

## 4. Per-token dataflow (decode)

1. Router picks 8 experts/layer (already on GPU).
2. For each pick:
   - VRAM LRU hit -> compute immediately.
   - miss -> host slot lookup; if host miss, read the expert from SSD into the host slot.
   - enqueue H2D from the host slot to a free VRAM slot (2-4 copy streams).
3. Launch the shared-expert kernels while the copies are in flight.
4. Compute gate/up/down from the IQ2 blocks inline (int8 dot; no expansion).
5. Optional CPU lane: for picks that would wait, compute from the same host slot with the
   existing `moe_cpu.c` kernels; balance the fraction from measured PCIe vs CPU throughput.
6. Combine and continue. Only the next layer's top-1/2 guessed expert may be prefetched into a
   slot that is otherwise free.

Every expert is read **once** from disk into host RAM; after that, a token costs only the routed
experts' PCIe copies.

## 5. Prefill

Layer-major over all tokens (the exact prefill already in `prefill_exact.py`), but the expert source
is host RAM, not the SSD:

- 512 tokens x all 256 experts/layer = the same 37 GB host set, read once.
- 37 GB over PCIe at 24 GB/s = 1.5 s -> ~340 tok/s ceiling; compute-bound expectation 150-250.
- On 8+32, the 9 GB SSD tail adds ~4 s -> ~80-120 tok/s.
- On 16 GB, 37 GB from SSD at 2.4 GB/s = 15 s -> ~30-50 tok/s.

## 6. Build order

1. **IQ types** (blocking): add 11 (**Q3_K**, not Q4_1), 16, 17, 19, 23 to `qwen4exp_quant.py`; add
   11/16/17/18/19/21/22/23 to `moe_rb`/`moe_block_acc`/`k_moe_mv4k`; validate every type on a real GGUF row.
2. **Host store + VRAM LRU**: explicit pinned/page host arena, per-layer slot pools, LRU, no arbitrary
   preload; use the usage table for the hot seed.
3. **Scheduler**: async H2D, shared-expert overlap, per-token event, optional CPU lane, prefetch-into-free.
4. **rot4 KV**: store/dot in the HIP attention path; logits-KL gate at 4K/32K.
5. **MTP**: nextn draft + batched verify, sharing expert reads.

## 7. Acceptance

- Every IQ type matches the CPU decoder (max relative error, same row).
- IQ2 5-token and 32-token chains match the IQ2 CPU/llama.cpp reference.
- Decode: 12+48 and 8+48 >= 30 tok/s (stretch 40); 8+32 >= 8; 8+16 35B >= 40, 122B ~1.
- Prefill: 12+48 >= 150 tok/s; 8+32 >= 80; 16 GB 122B >= 30.
- rot4: logits KL < 0.01 at 4K and 32K; VRAM savings reported.
- Every run reports host/VRAM hit rates, PCIe GB/s, SSD bytes/token, CPU split.


## Status (this pass)

- `E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf` (41.97 GB) is downloaded.
- CPU decoders for **Q3_K (11), IQ2_XXS (16), IQ2_XS (17), IQ1_S (19), IQ4_XS (23)** were added to
  `kindi/qwen4exp_quant.py`; all eight IQ types plus Q3_K now match the `gguf` package's dequantizer
  **bit-exactly** on real rows. `qwen35moe_ref.Model` loads the 42 GB file's metadata.
- The host-arena prototype in `hip_moe/test_ornith122.py` is not the final policy; it will be reworked
  into the all-experts-in-RAM store with a small VRAM LRU before it is committed.
- GPU IQ dot kernels in `hip_moe/moe_mv.cu` are the next gating item.


## Measured IQ2 pass on the RX 6700 XT

The 42 GB file now runs on the GPU. `moe_block_acc` decodes Q3_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S,
IQ3_S, IQ2_S and IQ4_XS inline; `hip_moe/test_iq_gpu.py` validates each type on real GGUF rows against
the q8-exact CPU dot (max rel <= 1.2e-6). `fence.BLOCK` carries the row sizes.

Prompt `[760, 6511, 314, 9338, 369]` gives `314, 279, 369, 11751`, and `11751 -> 13`; the Q4_K chain
matches. Per-token bytes are **4.369 GB** (experts 1.112, dense 2.543, shared 0.285, head 0.429),
versus 8.15 GB for Q4_K_M.

A 64-token calibration (`kindi/ornith122-experts.json`) shows the routing skew that makes the host
arena work:

| top-K/layer | 8 | 16 | 24 | 32 | 48 | 64 | 96 | 128 | 158 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mean pick coverage | 35.7% | 52.1% | 62.6% | 70.1% | 80.4% | 87.3% | 95.3% | 98.5% | 99.9% | 100% |

Measured decode with `MODE=stream`, a 7 GB VRAM plan (4.8 GB resident, 83.6% of picks) and a 28 GB
pinned host arena (200 experts/layer): **0.25-0.33 s/token** (3.1-4 tok/s). Windows refuses a 32 GB
pinned allocation; 28 GB is the ceiling (this box). Cold experts now stream through scratch instead
of evicting the hot set.

The 0.3 s/token is engine overhead, not bandwidth. `KINDI_NOEXP=1` removes only the IQ expert kernels:
0.28-0.33 -> 0.20-0.22 s/token, so the scalar IQ dot is **60-80 ms/token**. The rest is the per-layer
`cp.asnumpy` router round-trip plus per-layer `FAST.sync()` and eager launches (~55 ms), dense ~18 ms,
and ~35 ms of cold-expert SSD for the prompt-specific experts outside the calibrated top-200.

The three specialist memos converge on this target table for the 12/8 GB tiers (after the integer dot,
the async router mailbox and graph replay):

| tier | IQ2 decode | note |
|---|---:|---|
| 12+48 | **30-33 tok/s** | 8.6 GB VRAM hot set (h 0.6-0.8), 28 GB pinned host |
| 8+48 | **26-28 tok/s** | 4.3 GB VRAM hot set, 28 GB pinned host |
| 8+32 | **20-26 tok/s** | 22 GB pinned host covers top-158 (99.9% of picks) |
| 8+16 | **~7-12 tok/s** | 9 GB pinned host covers top-64 (87.3%); cold tail on SSD |
| 8+16, 35B | **40-60 tok/s** | the 16 GB fast model |

40 tok/s is a 24 GB-VRAM (or >85-90% hot-set) corner, not a 12 GB guarantee. The unorthodox route to
it on 12 GB is base 30-33 plus MTP (only if the 4-token expert union <=2.2x), measured, not assumed.

Next engine work, in order: (1) integer sdot4 IQ dot (60-80 ms -> 4-9 ms), (2) async pinned router
mailbox and two HIP graphs per layer (remove the 48 full-stream syncs), (3) all-experts host tier with
the cold tail in the OS page cache (no SSD per token), (4) rot4 KV and expert-major prefill.
