# Radiance (Codeberg): what is borrowable

[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) 2.9.0,
last commit 2026-12-10, Apache-2.0, 1,328 commits, 177 MiB. C++20 + HIP, served
from Linux/Docker (ROCm 10.1), plugins as `.so` with a stable C ABI.

It is the closest external match to what this port is doing, and the first project
seen with an explicit RDNA2 kernel library.

## Why it matters here

- `libr2d` is a **dedicated RDNA2 kernel library** for `gfx1030`..`gfx1036` and
  `gfx10-3-generic`, described as *"wave32 VALU, since the family has no matrix
  cores"* - the same constraint measured on this card (no WMMA, 40 CU, wave32).
- It supports the families in our matrix: Qwen4-35B-A3B (`qwen4exp`), DeepSeek-V4.1
  Flash (DSpark), Inkling 2 Mini, MiniCPM5-2B, Gemma 4, Ling, LFM, Hy.
- It has a host reference kernel library (`libref`) and `rad-kbench`, which checks
  every kernel against that oracle and benches with `hipEventElapsedTime`, plus
  64 KiB red zones for out-of-bounds writes. That is the instrumentation shape the
  standing rule asks for, and worth comparing with `tools/rdna2_hw_probe.py`.

## Numbers worth reusing

- **Qwen4-35B PLE is the file.** In their IQ4R-V4 export the n-gram table is
  19.07 GiB of a 39.27 GiB container; the IQ5R/IQ6R builds keep the PLE in
  **BF16** while the experts are 5/6-bit. Our AD-Q4_K_M has the PLE as Q5_0 at
  14.08 GB inside shard 1 - the table dominates the model, and its precision is a
  quality lever they treat separately from the experts.
- **Mean KL is the wrong single number for this model.** BF16 weights with only the
  KV cache in int8: mean KL **0.1366**, median 0.00309, top-1 91.95%, and
  **stable-position mean KL 0.00146**. They state it plainly: *"Over long
  sequences the model amplifies any perturbation... compare quants by median,
  tail, top-1 or stable-position KL rather than mean KL alone."* Our DS4 f16-KV
  mean 0.098 over 16 positions is the same regime.
- **Drafting is worth more than a few percent when the drafter is good.** On one
  R9700 with Qwen4 IQ4R-V4, MTP depth 2 gives 215 tok/s against 138 without
  (depth 3: 204, 4: 192, 5: 173). Our built-in MTP measured only +4% on the
  6700 XT (13.1 vs 12.6 tok/s), which points at drafter quality (they bundle
  DFlash2) rather than at the mechanism.
- **KV:** int8 KV plus four-token QSA pages for Qwen4; separate docs for
  host-streamed KV (`KV-STREAMING.md`) and YaRN. Their int8-KV KL above is the
  number our f16 gate should be compared with.

## Name collision: `ucb-bar/radiance` is a chip-design platform

There is a second project called Radiance:
[ucb-bar/radiance](https://github.com/ucb-bar/radiance), Apache-2.0/Berkeley
licenses, 1,937 commits. It is **not** an inference engine. It is a Chipyard-based
SoC for GPU/NPU research:

- **Muon**, a clean-slate SIMT core: 16-wide warp, 8 warp slots, 128
  architectural registers per thread (ISA allows 256), 4 source operands per
  instruction, predication; 4 KiB L0I, 16 KiB L0D per core, 64 KiB L1 per
  cluster, 512 KiB L2, 128 KiB SMEM per cluster; 1 warp-inst/cycle and
  0.5 FP32 FLOP/thread/cycle.
- **Neutrino**, task-orchestration instructions in the ISA (`nu.invoke`,
  `nu.payload`, `nu.complete`) with dependency counters - a hardware work queue.
- Chipyard/Chisel RTL, simulated with VCS and the Cyclotron memory model,
  targeting FPGA prototyping or an ASIC shuttle.

What that means:

- It **can** host an NPU: Chipyard is designed for adding accelerators (RoCC
  coprocessors or TileLink peripherals with DMA), and Radiance supplies the SoC,
  memory hierarchy and orchestration around them. That is a legitimate
  months-long hardware project: Linux + Chisel/Verilator/VCS, an FPGA with HBM
  (or a shuttle), plus a compiler/runtime for the Muon ISA.
- It **cannot** make this card faster or run our GGUF models. At ~1 GHz and
  0.5 FP32 FLOP/thread/cycle the core is orders of magnitude below the 6700 XT,
  and there is no ROCm, HIP or Windows path.
- What is borrowable **today** is the reasoning, not the code: 256 registers and
  4-operand instructions exist to hold large per-thread GEMM tiles (the same
  trade the Codeberg `libr2d` makes with 32 accumulators per lane), and the
  Neutrino task model is the hardware version of batching many expert copies per
  submission instead of one launch each.

Do not confuse the two when reading links: the Codeberg engine (`libr2d`,
`rad-kbench`, `.rad` containers) is the one that runs on gfx1031.


## What to borrow, in order

1. **The metric** (analysis only, no code): report median, tail, top-1 and
   stable-position KL for DS4 KV codecs, not just the mean. This is the missing
   half of the P1-2 gate and costs nothing to adopt.
2. **`libr2d` kernels** (Apache-2.0, with NOTICE): wave32 quantized GEMM tiles for
   a part with no matrix cores, to compare against the `sdot4` path measured here.
3. **BF16-PLE for Qwen4**: keep the table at higher precision and quantize experts
   harder; our Q5_0 PLE may be the wrong trade.
4. **CPU-tail expert execution** (`docs/CPU-TAIL.md`): our decode is CPU-expert
   bound (80% of prefill, 27 ms of a 76 ms token), which is exactly that design.
5. **DFlash2 drafter bundling** rather than the model's built-in MTP.

## Constraints

Linux + Docker + ROCm 10.1; there is no Windows path, and the build wants the
ROCm clang and CMake 3.21+. It cannot run as-is on this host. Borrow code and
designs under Apache-2.0 with the NOTICE, and re-measure anything adopted - their
numbers are from an R9700 (RDNA4), not a 6700 XT.
