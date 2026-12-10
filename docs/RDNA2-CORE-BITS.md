# RDNA2 core bits - RX 6700 XT (gfx1031), measured

`tools/rdna2_hw_probe.py`, ROCm 10.4 / HIP 7.18, Windows. These are the numbers
every kernel decision should be made against; the engines' achieved rates are
quoted beside them so the gap is visible.

## The machine

| property | value | note |
|---|---|---|
| compute units | **40** (20 WGP x 2) | HIP reports 20 - it counts WGPs |
| wavefront | **32** | wave32, so a "warp" is 32 lanes |
| tensor cores | **none** | no WMMA on gfx1031; packed math only |
| core clock | 2.42 GHz | |
| memory clock | 1.00 GHz, 192-bit bus | GDDR6 + 96 MB Infinity Cache |
| L2 cache | **3.0 MB** | one expert (1.7 MB) nearly fills it |
| VRAM | 12.9 GB reported, 12.0 GiB usable | |

## The ceilings (measured, same stack the engines use)

| operation | measured | theoretical / context |
|---|---:|---|
| device-to-device copy | **160 GB/s** | the expert-streaming ceiling |
| host pageable -> device | 15.0 GB/s | |
| host pinned -> device | **28.0 GB/s** | 1.9x pageable |
| fp32 GEMM | **10.89 TFLOP/s** | ~12.4 peak at 40 CU x 64 SP x 2.42 GHz |
| fp16 GEMM | **18.41 TFLOP/s** | 1.7x fp32 (packed math, no tensor cores) |
| int8 elementwise dot | 46.6 Gop/s | torch's path, *not* `sdot4`; the engine's int8 kernels are faster |

## What the engines achieve against those ceilings

| workload | measured | ceiling | fraction |
|---|---:|---:|---:|
| Kindi prefill, 1024-token prompt | 68.9 tok/s (14.9 s) | expert math 1.45 TFLOP / 18.4 TFLOP/s = **79 ms** | ~0.5% |
| Kindi decode | 74-79 ms/token | 32.7 ms device (profiled) | device share 43% |
| Kraken prefill (62 GB model) | 103.5 tok/s | 36.4 GiB routed set / 160 GB/s = **228 ms** | ~0.15% |
| Kraken promotions | 0.4-0.5 GB/s | 160 GB/s D2D / 28 GB/s pinned | **1-3%** |

So both engines are 1-3% of the memory ceiling and well under 1% of the compute
ceiling. The work is not arithmetic; it is moving bytes and waiting on latency.

## The three hard facts this gives the kernel work

1. **3 MB of L2 against 1.7 MB experts.** An expert's three slices are 1.86 MB
   (gate/up 589,824 B + down 720,896 B on the 35B file), so one expert almost
   fills L2 and a layer's 256 experts (476 MB) cannot be reused from cache at
   all. Any scheme that re-reads the same expert for a second token pays DRAM
   again - which is why grouping by expert (the `mats` arrays the kernels take)
   is the only way to amortise a read.
2. **Copies are latency-bound below ~4 MB.** 160 GB/s is reached at 64 MiB
   chunks; a 1.7 MB expert gets ~12.6 GB/s from the same engine. Promotion
   paths must batch many experts per submission, or the per-copy latency
   dominates - exactly the `0 coalesced` finding in Kraken's counters.
3. **Pinned host memory is worth 1.9x** (28.0 vs 15.0 GB/s). That is the whole
   argument for a page-locked expert staging area, and it is also why the
   19.7 GB pinned copy was a bad trade on a 48 GB host: the bandwidth gain is
   real, the RAM cost is not payable twice.

## What "hack it to the core bits" means here, concretely

- **fp16 for prefill math** (18.4 vs 10.9 TFLOP/s): the rocBLAS probe already
  measured 12-15 TFLOP/s on the real expert shapes at T>=128, i.e. 57-71% of
  the fp16 ceiling. That is the one place where the card is close to its limit
  and where a resident FP16 expert copy would pay.
- **int8 for decode** (the expert kernels' `sdot4` path): 3 bits more per byte
  moved than fp16, and decode is transfer-bound, so keep weights packed.
- **batch every copy**: the 160 GB/s / 12.6 GB/s split says a 1.7 MB transfer
  costs mostly fixed latency. Gather 32-64 experts per submission.
- **keep wave32 in mind**: 8 elements per thread is one wave's worth of an
  expert row at K=2048, so row tiles of 32x8 map cleanly onto a 256-thread
  block; the existing kernels already do this.
- **compute in the compute queue**: measured `engtype_compute 1 -> 100%`, 3D 1%.
  Copy/blit traffic is what shows up as "3D" in Task Manager; if 3D is high
  while the engine is idle, the traffic is copies, not math.
