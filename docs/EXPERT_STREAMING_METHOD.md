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
