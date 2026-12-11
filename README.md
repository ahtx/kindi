<p align="center"><img src="assets/kindi-banner.svg?v=0.9.6" alt="Kindi 0.9.6: language models on low-cost GPUs, from a 1 GB Quadro K420 to the RTX 50 series, the CMP 170HX and Radeon graphics. Ternary Bonsai 2B to 27B, AH-Nanbeige4.3-33B, Nemotron 3.5 Lightning 30B-A3B, DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, Qwen4-35B-A3B and Inkling 2 Mini." width="100%"></p>

# Kindi 0.9.6

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Commercial licenses available](https://img.shields.io/badge/commercial%20licenses-available-green.svg)](COMMERCIAL-LICENSE.md)
[![Release v0.9.6](https://img.shields.io/badge/release-v0.9.6-lightgrey.svg)](https://github.com/ahtx/kindi/releases/tag/v0.9.6)

Kindi is a custom inference engine for language models on low-cost GPUs. It runs Prism ML's ternary
Bonsai models (2B, 4B, 9B and 27B), Ternary Bonsai 2.5 27B, AH-Nanbeige4.3-33B,
Nemotron 3.5 Lightning 30B-A3B, DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, Qwen4-35B-A3B and Ornith-1.5-35B-A3B.
Kindi supports NVIDIA cards from the 1 GB Quadro K420 (Kepler) to the RTX 50 series and the CMP 170HX. It also
supports AMD Radeon 780M, 840M and 8060S graphics, and x86-64 CPUs. The OpenAI-compatible server has a prompt
cache, tool calls, a thinking mode and speculative decoding. With the exact head, the greedy output is the same as
the output of llama.cpp for the same model file, token for token. Version 0.7.0 adds Qwen3.8-Flash-Next, a 125B mixture-of-experts
model for one 8 GB card, AMD RDNA2 support, native Windows with a tray monitor, several requests at once and card placement. Kindi 0.8 adds Bonsai 2.5 27B and a CPU path for Flash-Next. It speeds up prompt reads for Flash-Next, DeepSeek and
Nemotron 3.5 Lightning on tested configurations. [Kindi 0.8 benchmarks](docs/SPEED.md) lists the settings and results.

**Kindi 0.9.6** fixes Qwen tool calls (argument values lost their newlines), logs engine errors in the server and handles a CUDA out-of-memory error while a prompt is read ([CHANGELOG](CHANGELOG.md)).
**Kindi 0.9.5** adds Qwen4-35B-A3B (Qwen, Apache-2.0; text, [docs/A3B.md](docs/A3B.md#qwen4-35b-a3b)).
**Kindi 0.9** adds Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B (ornith-ai, MIT) on one card with the CPU for the experts, and on the CPU alone, both with an MTP head
([docs/A3B.md](docs/A3B.md)). Bonsai 4B and 9B use the tensor cores by default and write 2.0 to 2.2 times faster on an
RTX 3080. Experimental: Qwen3.8-27B dense ([docs/QWEN27B-DENSE.md](docs/QWEN27B-DENSE.md)), LoRA adapters
([docs/LORA.md](docs/LORA.md)), MiniCPM5-2B and LFM3-1.7B ([docs/NEW-MODELS-0.9.md](docs/NEW-MODELS-0.9.md)). The server
adds the OpenAI Responses API, structured output and chat sessions (`kindi chat` saves sessions in `~/.kindi/state/sessions/` by default; `--no-record` turns this off). The CPU
engine runs on CPUs without AVX. See the [CHANGELOG](CHANGELOG.md) and the [0.9 speed tests](docs/SPEED.md).

### 2026-12-11 fixes

- Qwen4's Q5_0 PLE table now decodes on the CPU (`fncpu.c` type 6). The CPU
  run used to spin forever on the first PLE lookup: `decode_block` returned 0
  values and `block_bytes` 0, so `decode_row` never advanced. The CPU path is
  covered by `tools/test_fn_q5.c` (builds a known 22-byte block, checks every
  code and weight; prints `ok`) and by `hip_moe/test_ik_formats.py` on four
  real `per_layer_token_embd` rows: **0.000e+00 max|d|** against
  `gguf.quants.dequantize` (the same run is also 0.000e+00 on Q4_K, Q5_K and
  Q6_K expert rows).
- `KINDI_QX_DN=32` is no longer forced on gfx8/9/10. K-quant files take 256
  (`row_dot256_kq`); other files keep 64 on sm_80+ and 32 on RDNA2/low-cost
  cards, where 32 is valid for Q2_0/IQ4_NL. At 32, `row_dot`/`codes4` has no
  Q4_K/Q5_K case and decodes those down projections as Q2_0 (measured 0.87
  relative error against 0.017, silently), which is why the K-quant branch
  pins 256 before the library is loaded.
- The NVIDIA `sm80` gates are off on HIP: `torch.cuda.get_device_capability()`
  reports (10, 3) for gfx1031, so the tensor-core expert, QSA fp16 and pinned
  stream paths were lighting up on RDNA2. One `_is_sm80()` helper now answers it.
- The 256-expert qwen4exp calibration profile points at the existing
  `kindi/qwen4-experts.json` (40 layers x 256). The old name
  `qwen4moe-experts.json` never existed, so placement fell back to uniform --
  the cold 3.9 tok/s path, not a kernel limit.

DeepSeek V4.1-Flash-1017 GSQ-RCO (the local 170 GB six-shard IQ2_XXS release)
now **runs end-to-end**:

```
python -m kindi.dsv41 generate C:\models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf --prompt "Hello" -n 2
  -> TOKENS 43862 100652; load 0.7 s; prefill 1.66 s; 2 tokens in 3.00 s

The Q5_K dense matrices stay in their 176-byte blocks and are read by a
direct Q5_K-by-Q8 kernel (`k_q5k`): `sum(q*x)` and `sum(x)` in int32, one f32
step per sub-block. There is no tensor dequant and no Q8 requant of the dense
weights; the 0.7 s load is the mapped file's headers. The expert blocks stay
IQ1_M/IQ2_XXS/IQ2_XS. The earlier f32 expansion ran 6.68 s prefill / 1.59 s per
token; the Q8 requant arm ran 1.70 s / 1.12 s per token but is no longer the
dense path.
```

Its routed experts are **mixed IQ1_M (29), IQ2_XXS (16) and IQ2_XS (17)**
across layers, and all three block decoders are bit-exact against
`gguf.quants.dequantize` on real file blocks (0/256 differ; see
`tools/test_iq1m.c`, `test_iq2xxs.c`, `test_iq2xs.c`). The dense side adds
Q5_K, BF16 and F8_E4M3 decode; `token_embd` and `output.weight` are Q5_K and
are expanded to f32. The file has **192 experts** (the catalog row is 384);
`KINDI_DSV_NE` is read from the file and the native library is built for it.
The expert pool decodes a block into f32 registers and never materializes a
tensor.

Still open: the card Q5_0 decoder (`qx_gpu.cu`) has no direct GPU test yet; the
CPU decoder that shares its formula is bit-exact on real PLE rows. MXFP4 experts
are CPU-only. The 54.8 GB V4-Flash `deepseek4` file also runs
(`hip_moe/test_deepseek4.py --ids 100` -> argmax 201, top5 [201, 271, 20, 12403,
539], 43.5 s). qwen3moe now runs too: the Qwen3-Coder-53B-A3B Q4_K_M in
`C:\models` gives `' fib_sequence = [0,'` at **53.5 ms/token (18.7 tok/s)** on
the calibrated plan, against 2.4 s/token round-robin, with byte-identical
tokens; the usage file is `kindi/qwen3moe-coder53-experts.json`. llama.cpp
`c81901a57` on the same file and card measures **tg16 7.36 tok/s** (pp64
80.02), so the plan's decode is **2.54x llama**; round-robin is 3x slower.
The plan needs its picks covered (the 8 GB run, 87.9%, produced wrong text);
the default is the 10.8 GB set on the 12 GiB card. The V4.1/Qwen4 CPU prefill still has the
f32-expensive path; its Q5_K dense is now requantized to Q8 for the int8 kernels
(prefill 1.70 s, 1.12 s/token).


### Measured speed

Every comparison uses the same hardware, the same model file and the same context for both engines. Tokens per
second, one request at a time. Kindi numbers use the defaults of the version named in each table. The method and every run:
[docs/SPEED.md](docs/SPEED.md) (0.8 and 0.9) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) (all cards).

### kindi-AMDx on AMD: RX 6700 XT (12 GB), Ryzen 5 5600X, 48 GB, Windows

Native HIP port (`kindi-hip` + `hip_moe`), ROCm 10.1, gfx1031. Prefill for qwen35moe is the exact
layer-major pass (every routed expert computed); decode is greedy. Full method, conditions and the
recorded rows: [docs/BENCHMARKS_AMD.md](docs/BENCHMARKS_AMD.md).

| model | quant / size | prefill | decode | max context | mode |
|---|---|---:|---:|---:|---|
| Ornith-1.5-122B | IQ2_XXS, 42.0 GB | **25.0 tok/s** (512, batched exact); **16.1 tok/s** (real 64K prompt, rot4) | **8–10 tok/s** (generation; 14–16 unbatched prompt path) | **256K** (rot4, native max; real 64K prompt) | 7.4 GB card + 9.9 GB pinned host, 0 disk bytes |
| Ornith-1.5-122B | Q4_K_M, 79.4 GB | 15.9 tok/s | 20–25 tok/s | 4K (fp32) | plan + device routing, calibrated prompt |
| Ornith-1.5-35B | Q4_K/Q5_K, 22.4 GB | 176.9 tok/s | 58.7 tok/s | 128K (rot4) | plan + graph |
| Qwen3.5-35B | MXFP4, 19.7 GB | 106.7 tok/s | 68.5 tok/s | 128K (rot4) | plan + graph |
| Tiel-Coder-35B | Q5_K, 26.6 GB | 152.0 tok/s | 57.9 tok/s | 128K (rot4) | plan + graph |
| Qwen4-35B-A3B | Q4_K_M, 38.6 GB | **258.6 tok/s** (real 64K prompt, 4K slabs; 32-token factored MoE) | **13.0 tok/s** (2.1K, QSA rows, rot4 KV); 52.6 ≤2K graph | **64K** (real 65,536-token prompt) | slab prefill + GPU QSA |
| Qwen3.8-Flash-Next REAP-320 | Q4_K/Q6_K mixed, 67.0 GB | **58.5 tok/s** (real 64K prompt, 2K slabs) | not measured | **64K** (real 65,536-token prompt) | slab + GPU QSA |
| Qwen3.8-Flash-Next REAP-288 | Q4_K/Q6_K/Q8_0/Q5_0, 83.8 GB | **60.7 tok/s** (real 64K prompt, 2K slabs) | not measured | **64K** (real 65,536-token prompt) | slab + GPU QSA |
| K2-Horizon-MoVA-36B-A4B | Q4_K_M, 22.4 GB | **18.2 tok/s** (real 64K prompt, 2K slabs; 48 full-attention layers) | not measured | **64K** (real 65,536-token prompt) | slab, MoVA, softplus beta=ln2 |
| Qwen3-Coder-53B | Q4_K_M, 32.1 GB | token-by-token | 9.8–11.8 tok/s | ~12K (rot4) | plan + device routing |
| Inkling-2-Mini | IQ2_M, 8.0 GB | **125.7 tok/s** | **27.5 tok/s** | **64K** | full-GPU HIP (`test_ik_full_gpu.py`) |

Ternary Bonsai (separate ternary engine; not the HIP MoE port): Bonsai 2B **56.1 read / 71.9 write tok/s** on a GTX 1080 with a 2,048-token prompt; Bonsai 27B **43.1 tok/s decode** on this RX 6700 XT (recorded), 489 tok/s read on an RTX 3090, and 135–167 tok/s with the two-token MTP head. The HIP port does not run PTQ1/ternary formats.

Every family also runs on the CPU; Inkling-2-Mini measures 8.0 tok/s prefill and 5.7 tok/s decode on
the CPU path. The 122B IQ2 prefill is disk-bound (35.6 GB of experts per 512-token pass at 1.74 GB/s).
The Qwen4 row now runs a real 65,536-token prompt end-to-end through the slab prefill (one launch per matrix per 4K-token slab, GPU QSA selection): **408.7 s = 160.4 tok/s**, and 89.4 tok/s at 2.1K. The 52.6 tok/s figure is the ≤2K graph path; decode is the separate token engine. The 122B decode row uses a **rot4** (3-bit rotated) KV cache: 448 B/position/layer versus 4 KB for fp32,
so a 32K cache is 176 MB instead of 1.6 GB, with no speed penalty at the depths tested
(0.28 s/token at pos 511 for both fp32 and rot4). Rot4 is a 3-bit-class quality trade (KL 8.8e-4 to
1.8e-2); `KINDI_ROT4=0` selects fp32. Generation is 8–10 tok/s because generated routing drifts
outside the calibrated card set.

**Kindi 0.9: Qwen3.6-35B-A3B.** Same Q4_K_M file and a context of 20,480 tokens for both engines. Write: 8 chats of 200
tokens, greedy. Reads ran without the MTP head. llama.cpp (ec92815) used its fastest setting that fits (`--n-cpu-moe 21`, 40 threads).

| Hardware | Measure | Kindi 0.9 | llama.cpp |
|---|---|---:|---:|
| RTX 3060 12 GB, 40 physical CPU cores | Write, plain | 47.7 | 44.8 |
| | Write, MTP head, 2 drafted tokens (fast mode, the default) | **65.3** | - |
| | Read, 4,096-token prompt | **1,594** | 333 |
| | Read, 16,384-token prompt | **1,421** | 269 |
| Intel Core i5-8400, 6 threads, no card | Write, plain | 8.92 | 7.68 |
| | Write, MTP head, 2 drafted tokens (same tokens as plain) | **12.64** | - |
| | Read, 4,096-token prompt | **53.6** | 47.0 |

**Kindi 0.9: Ornith-1.5-35B-A3B.** RTX 3060 12 GB with CPU experts, same file and context for both engines (llama.cpp
ec92815, `--n-cpu-moe 20`). Write, plain: Kindi **61.2**, llama.cpp 50.9. Write with the MTP block, 2 drafted tokens: **74.4**
in fast mode (the default; the output is not token-identical to plain) and **74.4** on the exact path (`KINDI_FAST=0`,
token-identical to plain). Read, 4,096-token prompt: **1,548** against 307. [docs/A3B.md](docs/A3B.md) has the details.

**Kindi 0.9: Bonsai on the tensor cores.** On an RTX 3080 10 GB, same card, file and context (about 512 tokens), write
speed from the 0.8 default to the 0.9 default: Bonsai 4B 139 to **301** tokens/s (2.2 times), Bonsai 9B 105 to
**207** (2.0 times). The output is exact. [docs/SPEED.md](docs/SPEED.md) lists the conditions.

**Qwen3.8-Flash-Next on the CPU alone.** Dual Xeon E5-2673 v4, 40 threads, 8,192 context, the same GSQ-RCO IQ3_S
GGUF file and the same HTTP harness for both engines:

| | Kindi 0.8 | ik_llama.cpp |
|---|---:|---:|
| Read, 5,870-token prompt | **82-86** | 78-81 |
| Write, greedy | **14.5-15.1** | 9.5-10.1 |
| Write, T=0.7 | **14.4-14.8** | 9.8-10.2 |

Kindi drafts with the MTP head by default; its greedy tokens match plain decoding, and `kindi verify` passes with
173 of 174 reference tokens.

**Faster in 0.8, with the defaults.** Same card, model file and context; before is the same build with the new
setting off.

| Model and hardware | Measure | Before | 0.8 |
|---|---|---:|---:|
| Qwen3.8-Flash-Next, RTX 3060 12 GB | Read, 14,064-token prompt | 361 | **870** |
| DeepSeek V4.1 Flash, RTX 3060 12 GB + Quadro M4000 8 GB | Sampled write, 13,779-token prompt | 12.84 | **16.49** |
| Ternary Bonsai 2.5 27B, RTX 3090 24 GB | Greedy write, two-token MTP (head imported into the pack) | 85-87 | **135-167** |
| Ternary Bonsai 2B, GTX 1080 8 GB | Write, 2,048-token prompt | 56.09 | **71.91** |
| Nemotron 3.5 Lightning, GTX 1080 8 GB | Read, 2,048-token prompt | 647.21 | **758.19** |

Turbo (`kindi serve --turbo`, slightly different output): DeepSeek reads 13,779-token prompts at 97.2 tokens/s
instead of 92.7 on the same cards ([docs/TURBO.md](docs/TURBO.md)).

**All same-card comparisons together.** Across 262 same-card measurements against llama.cpp, ik_llama.cpp and
Strata, on 29 hardware setups and 8 models, Kindi's speed is 1.55 times the other engine's (geometric mean of the
per-row ratios). Kindi is faster in 218 of them. Every measured row is included, and older rows keep the Kindi
version that was measured. In four more configurations only Kindi finished (llama.cpp crashed, ran out of memory or
did not finish in one hour).

**Other cards.** Kindi and llama.cpp, same card, model file and context:

| Card | Model | Context | Kindi read / write | llama.cpp read / write |
|---|---|---:|---:|---:|
| Quadro K420, 1 GB | Bonsai 2B | 512 | **33.3 / 20.8** | 1.2 / 1.65 |
| Quadro M4000, 8 GB, with two Xeon E5-2673 v4 | Qwen3.8-Flash-Next | 4K / short chats | **54.7 / 13.1** | 34.2 / 5.4 |
| GeForce GTX 1080, 8 GB | Nemotron 3.5 Lightning 30B-A3B | 8,192 | **687 / 89.5** | 615 / 4.7 |
| GeForce RTX 2070 SUPER, 8 GB | Nemotron 3.5 Lightning 30B-A3B | 8,192 | **2,129 / 120.3** | 1,137 / 111.8 |
| Tesla P100, 16 GB | Nemotron 3.5 Lightning 30B-A3B | 8,192 | **702 / 144.8** | 506 / 118.4 |
| GeForce RTX 3080, 10 GB, 190 W | Nemotron 3.5 Lightning 30B-A3B | 32,768 | **3,777 / 276.6** | 2,138 / 182.4 |
| Two GeForce RTX 3080 | AH-Nanbeige4.3-33B IQ3_XXS | 8,192 | **1,267 / 40.9** | 1,249 / 33.3 |
| Radeon 8060S (Strix Halo) | Bonsai 27B | 8,192 | **333 / 28.42** | 292 / 24.34 |

On the 8 GB cards, the Lightning model does not fit on the card. Both engines keep some experts in host memory
(llama.cpp: `-ncmoe 9` on the GTX 1080 and `-ncmoe 12` on the RTX 2070 SUPER). On these two cards the write test
uses a real text as the prompt.

Two more results:

- **The 27B with DSpine.** On an RTX 3080 at 190 W and a context of 32,768 tokens, the 27B writes 115.5 tokens/s
  with the DSpine drafter, with the same output as plain decoding ([docs/DSPINE.md](docs/DSPINE.md)).
- **DeepSeek-V4.1-Flash (552B).** On one RTX 3060 12 GB, a Quadro M4000 for the most used experts and two Xeon
  E5-2673 v4 CPUs with the model in RAM, Kindi writes 18.7 tokens/s with its built-in DSpark drafter
  ([docs/DEEPSEEK.md](docs/DEEPSEEK.md)).

### AMD Radeon RX 6700 XT (RDNA2)

Kindi runs the same 5-trit packs on gfx1031 on ROCm 10 for Windows, and produces the same hashes as the
CUDA path. Greedy, one request, context 1024:

| Model | Measure | RX 6700 XT 12 GB |
|---|---|---:|
| Ternary Bonsai 2B | Read | 5,242 tok/s |
| | Write, plain | **326.7** tok/s |
| | Write, MTP head, 1 drafted token | 268.6 |
| | `kindi verify` against llama.cpp | token-exact, 277.6 tok/s |
| Ternary Bonsai 27B | Read | 489 |
| | Write, plain | 43.1 |
| | Write, MTP head, 1 drafted token | 48.7 |
| | **Write, MTP head, 2 drafted tokens** | **51.6** |
| | Write, row path (`KINDI_TC=0`) | ~35 |

The hashes match the CUDA path exactly (2B `6c9d6ed0cffe9370`, 27B `60ebf830c5839e57`) and the MTP output is
token-identical to plain decoding. On the 27B, two drafted tokens are worth **+20%** over plain; on the 2B the
draft costs more than it returns (279 against 323), so plain is the faster default there.

What is specific to RDNA2, all measured on the card:

- **The 243-entry 5-trit table lives in L1, not in shared memory.** Its 12 lookups per group were 45% of the
  decode (removing them took 27B plain from 31.6 to 45.8 tok/s). Moving it to a module constant, deleting the
  shared copy and its barrier, took the real 27B from 32.3 to 33.2 and MTP K=2 from 38.0 to 39.1.
- **`udot4` (`v_dot4_u32_u8`) runs every T>=2 product.** On RDNA2 it is a different and faster instruction
  than the signed `v_dot4c_i32_i8`: 2974 against 1947 G inst/s, 11.9 T MAC/s. It stays exact: the activations
  are XORed with `0x80` and the row's digit sum, carried in the table's spare byte, replaces the bias, so the
  integer result is identical.
- **The output head runs 8 warps per block.** It is the tallest product in the model (248,320 rows) and the
  tuner gave it the small-matvec width: 182 to 240 GB/s, 2B plain 271 to 283 tok/s.
- **The MTP head layer is one HIP graph.** On Windows a launch costs about 49 us of host time, so the layer
  (27 launches around 70 us of work) was submission-bound: the draft fell from 2.24 to 1.21 ms and k=7 from
  16.04 to 8.51 ms.
- **The prompt GEMM uses 128 x BT tiles** (`k_mm_g5q8/4/2`) with a three-deep prefetch: T=8 223.2 to 72.5 ms,
  T=2 211.3 to 46.5 ms, bit-exact over 72 arrays.

Measured limits on this card: DRAM 373-376 GB/s (a 28-byte-row stream reaches 371), exact int8 dot
11.9 T MAC/s. There is no WMMA or MFMA on gfx1031 (the compiler rejects `wmma_*` with "needs target feature
wmma-256b-insts"), so `dot8` is the only wider multiply and it needs int4 operands on both sides; the exact
split costs two `dot8` per eight weights, the same two instructions as today's `udot4`, so it cannot win
without changing the activation precision. [docs/MTP.md](docs/MTP.md) keeps the engineering log, including the
rejected experiments (2-bit repack at +21% bytes, the table left in shared memory, and a lane-tile bandwidth
probe that turned out to under-read its buffer).

### Supported cards and models

Run `kindi use bonsai25-27b` to download and select Prism ML's Bonsai 2.5 27B PTQ1_0 text
checkpoint. `kindi verify` checks the selected model against its own Prism runtime reference.
The default OpenAI-compatible model ID is `bonsai25-27b`.

On NVIDIA Ampere or newer, Kindi drafts two tokens at a time for greedy requests with the publisher's
MTP head once the head is in the pack. Download `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` and extract
its head into the selected pack; `KINDI_SPEC=0` turns drafting off. [Prism ML model files](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/tree/main)

```sh
python -m kindi.bonsai25_mtp Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
kindi serve
```

| Hardware | Models |
|---|---|
| NVIDIA Kepler: Quadro K420 (1 and 2 GB), Quadro K6000 (12 GB) | Bonsai 2B and 4B; on the K6000, the 27B and Lightning |
| NVIDIA Maxwell: Quadro K1200, one or two cards | Bonsai 2B, 4B, 9B; 27B on two cards |
| NVIDIA Pascal: GeForce GTX 1080, Tesla P100 | Bonsai 2B to 27B, Lightning |
| NVIDIA GeForce RTX 20, 30, 40 and 50 series | Bonsai 2B to 27B (DSpine for the 27B on tensor-core cards), Lightning, AH-Nanbeige4.3-33B (RTX 30 and later) |
| NVIDIA CMP 170HX, 40 GB | Bonsai 27B, AH-Nanbeige4.3-33B |
| AMD Radeon 780M, 840M, 8060S | Bonsai 2B to 27B (the 27B needs 32 GB of system memory or more) |
| x86-64 CPU | Bonsai 2B, 4B and 9B, Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B (the CPU engine; AVX2 for the fast path, and CPUs without AVX also work) |
| One NVIDIA card (4 GB or more) and 32 GB of RAM or more | Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B ([docs/A3B.md](docs/A3B.md)) |
| One NVIDIA card (8 GB or more) and 48 GB of RAM or more | Qwen4-35B-A3B ([docs/A3B.md](docs/A3B.md#qwen4-35b-a3b)) |
| Experimental, NVIDIA cards | Qwen3.8-27B dense, MiniCPM5-2B, LFM3-1.7B, LoRA adapters |
| One NVIDIA card with 12 GB or more and 512 GB of RAM (or less RAM and an NVMe drive) | DeepSeek-V4.1-Flash |

Cards that pass, by model (0.9 models):

| Model | NVIDIA families |
|---|---|
| Qwen3.6-35B-A3B | Pascal, Turing, Ampere, Ada, Blackwell; AVX2 CPUs (CPU only) |
| Ornith-1.5-35B-A3B | Pascal, Turing, Ampere, Ada, Blackwell; AVX2 CPUs (CPU only) |
| Qwen3.8-27B dense (experimental) | Pascal, Ampere, Ada, Blackwell |
| LFM3-1.7B (experimental) | Pascal, Turing, Ampere, Ada, Blackwell |
| MiniCPM5-2B (experimental) | Pascal, Turing, Ampere, Ada |

The measured cards and the per-card settings: [docs/CARDS.md](docs/CARDS.md).

### Install

Linux x86-64:

```bash
curl -fsSL https://amirhusain.com/kindi/install.sh | bash
```

Windows 10 and 11 (PowerShell; the installer sets up WSL2):

```powershell
irm https://amirhusain.com/kindi/install.ps1 | iex
```

The installer finds your cards and shows the setups that they support, the recommended setup first. It downloads
the model, checks its sha256, runs `kindi verify` and starts the server on `127.0.0.1:8093`. Add `--dry-run` to see
each step first ([docs/INSTALL.md](docs/INSTALL.md), [docs/WINDOWS.md](docs/WINDOWS.md)). DeepSeek-V4.1-Flash has
its own installer ([docs/DEEPSEEK.md](docs/DEEPSEEK.md)).

### Links

- [CHANGELOG.md](CHANGELOG.md): what changed in each version
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/CARDS.md](docs/CARDS.md): the measurements and the settings
- [WHY.md](WHY.md): the one-page summary
- The manual: [How to get work done with Kindi](https://amirhusain.com/software/kindi/How-To-Get-Work-Done-with-Kindi-0.9.0.pdf)
- Project page: [amirhusain.com/kindi](https://amirhusain.com/kindi/)

By [Amir Husain](https://www.amirhusain.com).

## Contents

- [First steps after the install](#first-steps-after-the-install)
- [Requirements](#requirements)
- [Install](#install) - with Docker, or natively
- [Get the model and convert it](#get-the-model-and-convert-it)
- [Run the server](#run-the-server)
- [Use it](#use-it) - curl, Python, streaming, tools, agents
- [Exact and fast output heads](#exact-and-fast-output-heads)
- [The prompt cache](#the-prompt-cache)
- [Commands](#commands)
- [Configuration](#configuration)
- [Performance](#performance)
- [Agent benchmark](#agent-benchmark)
- [Limits](#limits)
- [Troubleshooting](#troubleshooting)
- [License](#license)
- [Inkling 2 Mini (experimental)](#inkling-2-mini-experimental)
- [Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B and Qwen4-35B-A3B](docs/A3B.md)
- [LoRA adapters (experimental)](docs/LORA.md)
- [Qwen3.8-27B dense (experimental)](docs/QWEN27B-DENSE.md)
- [MiniCPM5 and LFM3 (experimental)](docs/NEW-MODELS-0.9.md)
- [Acknowledgements](#acknowledgements)

## First steps after the install

1. Find the port of the server. At the end, the installer shows the port of each server. The first server uses
   port 8093, the second server uses 8094, and so on.
2. Make sure that the server runs. Open `http://localhost:8093/health` in a browser, or use
   `curl -s localhost:8093/health`. The answer shows the model, the context size and the server state.
3. Connect a chat client. Kindi uses the OpenAI API at `http://localhost:8093/v1`. In Open WebUI, LM Studio, Jan or
   pi, add an "OpenAI-compatible" connection with this address. The API key can be any text, unless you set an
   `api_key`. The model id is in `/health` (for example `bonsai2-2b`).
4. Send a test request with curl:

```sh
curl -s localhost:8093/v1/chat/completions -H "Content-Type: application/json"   -d '{"model": "bonsai2-2b", "messages": [{"role": "user", "content": "Say hello."}]}'
```

5. Or send it with Python (`pip install openai`):

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8093/v1", api_key="none")
r = client.chat.completions.create(model="bonsai2-2b", messages=[{"role": "user", "content": "Say hello."}])
print(r.choices[0].message.content)
```

If the server is on a different computer, use its address in place of `localhost`. By default, the server accepts
connections only from the same computer (see [Run the server](#run-the-server)). For more about clients, see
[Use it](#use-it) and [docs/AGENTS.md](docs/AGENTS.md).

## Requirements

| | |
|---|---|
| GPU | NVIDIA, compute capability 3.0 (Kepler) or later. Tested: Quadro K420 (1 GB and 2 GB), Quadro K1200 (one card, or two in tensor parallel), Quadro K6000, Tesla P100 16 GB, GeForce GTX 1080, GeForce RTX 3080. Supported, and `kindi verify` passes: the GeForce RTX 20, 30, 40 and 50 series (speed numbers are only for the cards in the tables below). AMD: Radeon 780M (RDNA3, gfx1103) with 32 GB of computer memory or more; Radeon 840M and Radeon 8060S (RDNA 3.5, gfx1152 and gfx1151); see [docs/AMD.md](docs/AMD.md). With no GPU, the CPU engine runs on x86-64 with AVX2. |
| Driver | Kepler: the NVIDIA **470** series (the last driver branch with Kepler support). Later cards: a current driver. The image has CUDA 10.2; the host needs only the driver. AMD: the `amdgpu` driver of Linux and the kernel option `amdgpu.cwsr_enable=0`; ROCm 6.3 is in the `kindi-rocm` image, and ROCm 7 (for RDNA 3.5) is in the `kindi-rocm7` image. |
| OS | Linux x86-64 (developed on Ubuntu 24.04 with Docker; the image itself is Ubuntu 18.04) |
| RAM / disk | 2B: 4 GB RAM, ~1.5 GB disk. 27B: ~14 GB of free RAM for its first start (two K1200 cards: ~5 GB) and ~19 GB of disk. The Docker image takes ~4 GB more. |
| Software | Docker with the NVIDIA Container Toolkit (or the installer's device passthrough) - **or** CUDA 10.2 + Python 3.6 + CuPy 9.6 (see below) |

[docs/CARDS.md](docs/CARDS.md) gives the model and the settings for each card. The card must be free: Kindi fits the
context to the free card memory. On the K420 1 GB, Kindi uses about 870 MB of its 980 MB with the default
24,576-token context. A desktop session on the same card takes a few MB and is fine.

## Install

### Containers: ready-made images

The images are on GitHub's container registry: `ghcr.io/ahtx/kindi:cuda` (NVIDIA and the CPU engine; also `latest`), `:rocm6` (AMD RDNA3), `:rocm7` (AMD RDNA 3.5). With Docker Compose or podman-compose, no clone and no build:

```sh
curl -fsSLO https://raw.githubusercontent.com/ahtx/kindi/main/compose.yaml
KINDI_MODEL=bonsai-4b docker compose up -d
```

The first start downloads the model (or uses a GGUF file in the volume), builds its pack once and starts the server
on `127.0.0.1:8093`. AMD, Podman, users and all the settings: [docs/CONTAINERS.md](docs/CONTAINERS.md).

### Build the Docker image yourself

CUDA 10.2 and CuPy 9.6 are the last releases that support Kepler, and they need the Ubuntu 18.04 userland; the image packages
exactly that.

```sh
git clone https://github.com/ahtx/kindi.git && cd kindi
docker build -t kindi:0.9.6 -f docker/Dockerfile .   # downloads the CUDA 10.2 toolkit (~2.5 GB), ~15 minutes
```

For AMD RDNA3 graphics, build `docker/Dockerfile.rocm` instead (`kindi-rocm:0.9.6`, about 6 GB to download). For
RDNA 3.5 graphics, build `docker/Dockerfile.rocm7` (`kindi-rocm7:0.9.6`, about 9 GB to download). See
[docs/AMD.md](docs/AMD.md).

You can also use the release archive. Download `kindi-0.9.6.tar.gz` from the
[v0.9.6 release](https://github.com/ahtx/kindi/releases/tag/v0.9.6), then run
`tar xzf kindi-0.9.6.tar.gz && cd kindi-0.9.6` and build the image with the same `docker build` command.

Check that Docker sees the GPU (create `~/.kindi` first, so it belongs to you and not to root):

```sh
mkdir -p ~/.kindi
docker run --rm --gpus all -u $(id -u):$(id -g) -v ~/.kindi:/data kindi:0.9.6 info
```

More in [docs/DOCKER.md](docs/DOCKER.md).

### Natively

You need CUDA 10.2 (toolkit with NVRTC and cuBLAS), Python 3.6 or later that CuPy 9.6 supports, and:

```sh
pip install "numpy==1.19.5" "fastrlock==0.8.3" "cupy-cuda102==9.6.0" "fastapi==0.79.1" "uvicorn==0.16.0" "pydantic==1.9.2"
```

Then run Kindi from the repository root with `python3 -m kindi ...` (put the repository on `PYTHONPATH` to run it
from elsewhere).

## Get the model and convert it

These steps use the 2B. For the 4B, 9B and 27B, use their PTQ1_0 files from the same publisher. The installer
selects and downloads the right one; [docs/INSTALL.md](docs/INSTALL.md) lists the files and their sha256. Download
Prism ML's PTQ1_0 file (430 MB, Apache 2.0) from Hugging Face:

```sh
mkdir -p ~/.kindi && cd ~/.kindi
wget https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/Ternary-Bonsai-2-2B-PTQ1_0.gguf
```

Convert it once into Kindi's weight pack (about a minute; exact - the same weights, re-laid out):

```sh
# Docker
docker run --rm -u $(id -u):$(id -g) -v ~/.kindi:/data kindi:0.4.0 convert /data/Ternary-Bonsai-2-2B-PTQ1_0.gguf
# native
python3 -m kindi convert ~/.kindi/Ternary-Bonsai-2-2B-PTQ1_0.gguf          # writes ~/.kindi/pack
```

Check the engine against llama.cpp's reference output:

```sh
docker run --rm --gpus all -u $(id -u):$(id -g) -v ~/.kindi:/data kindi:0.4.0 verify
```

```
prompt 1 'The sky is blue because'          PASS  40/40 tokens match
prompt 2 'The capital of France is'         PASS  40/40 tokens match
prompt 3 'Water boils at a lower temper...' PASS  40/40 tokens match
prompt 4 'def add_two_numbers('             PASS  40/40 tokens match
ALL PASS: token-exact with llama.cpp - 22.1 tokens/s over the run
```

The speed in the last line includes the prompt tokens, so it is not the generation speed. It also depends on the
fast-head file of the next step. Without this file, `verify` uses a plain layout of the exact head and shows about 20
tokens/s. With the file, `verify` shows about 22 tokens/s. In both cases, the output is token-exact. `kindi bench`
measures the generation speed (see [Performance](#performance)).

Optional - build the cluster file for the fast output head (about 2 minutes):

```sh
docker run --rm --gpus all -u $(id -u):$(id -g) -v ~/.kindi:/data kindi:0.4.0 fast-head
```

## Run the server

```sh
docker run -d --name kindi --restart unless-stopped --gpus all -u $(id -u):$(id -g) \
    -p 127.0.0.1:8093:8093 -v ~/.kindi:/data kindi:0.4.0
# native:  python3 -m kindi serve
```

The first start compiles Kindi's CUDA kernels for your card (about 1.5 minutes on the K420). Kindi caches them under
`state_dir`, and later starts take about 10 seconds. Then:

```sh
curl -s localhost:8093/health
```

The server listens on `127.0.0.1:8093` (natively) or on the port you publish (Docker). To serve your network, run the
installer with `--lan` (it sets an API key; see [docs/INSTALL.md](docs/INSTALL.md)), or publish `-p 8093:8093`
(Docker) or set `host = 0.0.0.0`, and set an `api_key`.

## Use it

The endpoint is `http://localhost:8093/v1`, the model id `bonsai2-2b` (configurable).

```sh
curl -s localhost:8093/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "bonsai2-2b",
  "messages": [{"role": "user", "content": "Write a bash one-liner that counts the .txt files here."}]
}'
```

Python (`pip install openai`):

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8093/v1", api_key="none")   # your api_key if you set one
r = client.chat.completions.create(model="bonsai2-2b",
                                   messages=[{"role": "user", "content": "What is the capital of Italy?"}])
print(r.choices[0].message.content)
```

Kindi supports these request fields: `messages` (system / user / assistant / tool, text content), `tools` and
`tool_choice` (`"none"` disables tools), and `stream` and `stream_options.include_usage`. It also supports
`temperature` (0 = greedy), `top_p`, `top_k`, `min_p`, `repeat_penalty` and `repeat_last_n` (as in llama.cpp; see
[docs/CONFIGURATION.md](docs/CONFIGURATION.md)), `max_tokens` / `max_completion_tokens`, `stop` and `seed`. It also
supports `chat_template_kwargs.enable_thinking` (off by default). When thinking is on, the thinking comes back as
`reasoning_content` (also streamed as `delta.reasoning_content`). `thinking_budget_tokens` caps the thinking. At the
budget, the server closes the thinking and the model then gives its answer.
Responses carry OpenAI `usage` (with `prompt_tokens_details.cached_tokens`) and a `timing` block.

**Tool calls** come back as OpenAI `tool_calls` with `finish_reason: "tool_calls"`; send the results back as
`role: "tool"` messages.

**Agents and chat UIs.** Point any OpenAI-compatible client at `http://localhost:8093/v1` with model `bonsai2-2b`.
Two settings matter on the smaller cards - see [docs/AGENTS.md](docs/AGENTS.md):
- Give the client a **long request timeout**. An agent's first prompt of 5,000+ tokens takes a few minutes to read the
  first time. The cache makes later turns fast. Do not use automatic retries, because they queue behind the current
  request.
- Tell the client the context window that `/health` shows (on the K420 1 GB: **24,576** tokens).

`kindi chat` is a terminal chat that needs no server.

## Exact and fast output heads

The output layer scores all 248,320 vocabulary entries for every generated token - about 9 ms of a 46 ms step.

- **exact** (default): the full head. Greedy output is token-for-token identical to llama.cpp.
- **fast**: a shortlist head. `kindi fast-head` clusters the vocabulary once. For each token, Kindi scores the 1,024
  cluster centres. Then it computes exact scores only for the 256 clusters with the best scores (~13 % of the
  vocabulary). Generation is about 15 % faster. On 310 measured steps, it chose the same token as the full head
  99.4 % of the time.

To change the head while the server runs, with no restart, use `kindi head fast` / `kindi head exact` (Docker:
`docker exec kindi python3 -m kindi head fast`). `/health` shows the current mode.

## The prompt cache

Bonsai mixes attention with recurrent Gated-DeltaNet layers, whose state cannot be rewound. Kindi caches anyway,
exactly:

- **checkpoints** of the recurrent state every 256 tokens. A request that shares a start with the previous request
  resumes at the last checkpoint before the first difference.
- **parked conversations**: Kindi keeps up to 3 other conversations in host RAM. It resumes each conversation when its
  next turn comes. (Agents alternate between their main prompt and side prompts.)
- **saved openings** on disk. When two requests share an opening of 512+ tokens and then differ, Kindi saves the
  state of that opening under `state_dir`. Typically, this opening is a system prompt with tool definitions. Later
  sessions load it in a fraction of a second, also after restarts.

With the Bonsai models, resumed output is identical to the output when Kindi reads the prompt from scratch. With
Nemotron, the cache reads the new part in other batch sizes, so a reply can take the other token on a near tie (283
of 295 agent turns were the same). The details are in [docs/PROMPT-CACHE.md](docs/PROMPT-CACHE.md).

## Commands

| | |
|---|---|
| `kindi convert MODEL.gguf [--out DIR] [--force]` | build the weight pack (default: the configured `pack`) |
| `kindi fast-head [--clusters N]` | build the fast-head cluster file (stop the server first: needs ~300 MB of GPU memory) |
| `kindi verify` | check greedy output against llama.cpp's reference |
| `kindi bench` | speed at several context positions, prompt read speed, GPU memory |
| `kindi serve [--host H] [--port P] [--api-key K] [--head exact\|fast]` | the OpenAI-compatible server |
| `kindi chat [--system TEXT]` | terminal chat |
| `kindi head exact\|fast` | set the output head while the server runs |
| `kindi info` | configuration, pack and GPU |

Global options: `--config FILE`, `--pack DIR`, `--state-dir DIR`, `--ctx N`.

## Configuration

Defaults, then a config file (`--config`, `$KINDI_CONFIG`, `./kindi.conf` or `~/.kindi/kindi.conf`), then
environment variables `KINDI_<KEY>`, then command-line flags. Copy [kindi.conf.example](kindi.conf.example) and edit
it. The file [docs/CONFIGURATION.md](docs/CONFIGURATION.md) describes the keys: paths, server address, API key, context length,
head mode, cache sizes and generation defaults.

## Performance

Quadro K420, Ternary-Bonsai-2-2B, `kindi bench` (dev build de83d2f, blocking sync off, the installer's setting):

| | exact head | fast head |
|---|---|---|
| generation, short context | 20.9 tokens/s | 24.1 tokens/s |
| generation at 2,000 tokens of context | 20.0 | **22.9** |
| generation at 8,000 tokens of context | 18.5 | 20.9 |
| generation at 16,000 | 16.7 | 18.6 |
| generation at 24,000 | 15.2 | 16.8 |

Prompt reading on the same card (Kindi 0.2.0, exact head): 33.3 tokens/s at 512 tokens, 24.2 at 24,000.

The other cards, at a short context, exact head:

| Card | Model | Generation | Prompt reading (512 tokens) |
|---|---|---|---|
| Quadro K1200 | 2B / 4B / 9B | 81.0 / 39.2 / 23.4 tokens/s | 194.5 / 77.4 / 41.7 tokens/s |
| 2x Quadro K1200 | 27B | 12.6 | 19.5 |
| Quadro K6000 | 27B | 20.4 | 36.2 |
| Tesla P100 16 GB (SXM2, 300 W) | 27B | 36.0 | 167.6 |
| GeForce GTX 1080 | 27B | 29.4 | 256.7 |
| GeForce RTX 3080 (190 W) | 27B | 115.5 (DSpine drafter, 32K context) | 1,093 |
| AMD Radeon 780M | 27B | 10.6 | 103.7 |

llama.cpp on the same card, with the same model file and the same context: on the K420, it generates 1.65
tokens/s and reads prompts at 1.2 tokens/s (512 tokens). The tables for each card, with their method, are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).
How Kindi works: [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).
The settings for each tested card (K420, K1200, K6000, Tesla P100, GTX 1080, RTX 3080, RTX 20/30/40/50, Radeon 780M, CPU): [docs/CARDS.md](docs/CARDS.md).

## Agent benchmark

[kbench](https://github.com/ahtx/kindi-bench) has 65 agent tasks with hidden tests and a runner. It also has
the results of our runs with Kindi on the K420. kbench works with any OpenAI-compatible server.

## AH-Nanbeige4.3-33B IQ3_XXS

Kindi has a backend for AH-Nanbeige4.3-33B IQ3_XXS (our IQ3_XXS quantization of Nanbeige4.3-33B, made with bartowski's imatrix), 13.1 GB. This model
is a separate download from Hugging Face. It is not a part of Kindi. Model card: https://huggingface.co/ahtx/AH-Nanbeige4.3-33B-IQ3_XXS-GGUF

It is a strong model for coding work, and it can do even better on a slightly faster GPU.

- Cards: one card with 16 GB or more (for example an RTX 3090), or several cards with about 17 GB in total (for
  example two RTX 3080 10 GB cards or two Tesla P100 cards). The engine puts the layers on the cards in order. On a
  Quadro K6000 (12 GB), it keeps 13 layers in host memory and computes part of them on the CPU.
- Get the model: `kindi use nanbeige-33b`, or `install.sh --model nanbeige`. Both check the sha256 of the file after
  the download.
- `kindi verify` compares the output with llama.cpp. A prompt can end at a llama.cpp tie; that is not a failure.
  See [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for the near-tie rule.
- Prompt lookup is on by default. When the model copies or edits text, it writes about 2 times as fast.

Speed, same cards and same file as llama.cpp. On two RTX 3080 cards (190 W, PCIe x1), Kindi writes 45.5, 44.3, 40.7
and 37.0 tokens/s at 0, 2K, 8K and 16K of context. llama.cpp writes 32.3, 35.3, 33.3 and 31.0. On two Tesla P100
cards, Kindi writes 21.0 tokens/s at 512 tokens and 19.6 at 8K; llama.cpp writes 9.6 and 8.9 (about 2.2 times). On
one Quadro K6000, Kindi writes 3.56 tokens/s at 8K of context, and llama.cpp writes 1.52 (2.3 times). The tables are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Agent test: in an initial test of 115 tasks (the 65 tasks of kbench and 50 LiveCodeBench problems, one run of each
task), the 33B solved 98 and the 27B solved 96.

Both models run on Kindi's OpenAI-compatible server, so an agent tool such as opencode can use both. For example,
use the 27B for fast steps and the 33B for harder coding steps.

## Limits

- **One request at a time.** Concurrent requests queue (the card holds one engine).
- **On the K420, Kindi reads prompts at about 25-33 tokens/s**, so a long new prompt takes time. A new prompt of
  5,000 tokens takes about 3 minutes there. The cache makes repeated prompts fast. Kindi reads text that is not in
  the cache (for example, a large file or long command output) at this speed.
- **The Ternary-Bonsai-2 models** (the PTQ1_0 GGUFs: 2B, 4B, 9B, 27B), Nemotron 3.5 Bolt E4B and AH-Nanbeige4.3-33B
  IQ3_XXS only. The 27B needs 8 GB of card memory (GTX
  1080, RTX 3080) or two 4 GB cards (2x K1200).
- **At most two GPUs per model.** Two cards run one model in tensor parallel. More cards run more servers.
- **Small models make mistakes.** The 2B is good at short code, shell and factual questions, tool calls and
  summaries. Check what it writes.

## Troubleshooting

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). The usual causes are:

- Another program uses the card (out of memory at start).
- On Kepler, the driver is not the 470 branch.
- A client timed out while it waited for a long first prompt.
- On rootless Docker, the commands must not have `-u $(id -u):$(id -g)` (see [docs/DOCKER.md](docs/DOCKER.md)).

## About

[Amir Husain](https://www.amirhusain.com). The [Deep Tech with Amir](https://www.youtube.com/@DeepTechWithAmir)
series on VectorFall covers this work. The [Kindi launch video](https://youtu.be/ddAnghj8HpE) shows Kindi on the K420. More broadly, it also shows how to get the most from inexpensive GPUs.

## License

**AGPL-3.0; commercial licenses available.**

Kindi is free software under the [GNU Affero General Public License v3.0](LICENSE). If you distribute Kindi or a
changed version, the AGPL says that you must give the source code to the recipients. This is also true when users
use your version over a network. For use in a closed product or a hosted service, a paid commercial license is
available. See [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md).

The model is Prism ML's Ternary-Bonsai-2-2B under Apache 2.0. You download it from its publisher. The third-party
notices are in [NOTICE](NOTICE).

## Inkling 2 Mini (experimental)

Kindi runs Thinking Machines Lab's Inkling 2 Mini from the IQ2_M GGUF (about 7.5 GiB). `kindi convert` writes a small
pack, and `kindi serve` then serves the model with its chat template, streaming, thinking levels, tool calls, the
sampling values of the GGUF and prompt reuse. All 3,072 experts fit in VRAM on an 8 GB card. The server answers one
request at a time for this model. `kindi verify` has no check for Inkling 2 Mini in 0.9. Its engine has its own test
suite, which compares tokens with llama.cpp.

```
kindi convert Inkling-2-Mini-IQ2_M.gguf
kindi serve
```

On a GTX 1080 (8 GB, full VRAM, 2,048-token context), a 512-token prompt reads at 120.9 tokens/s and the model writes
at 19.8 tokens/s. A context of 14,336 tokens fits in 8 GB. On an RTX 3080 10 GB, a context of 32,768 tokens fits.

Kindi 0.9 decodes Inkling 2 Mini with CUDA graphs on one card. It also drafts with the DSpark head on the GPU when
`dspark-Inkling-2-Mini-Q8_0.gguf` is beside the model. Drafting covers greedy requests only. On an RTX 3080 10 GB
(IQ2_M, the whole model in VRAM, 12,288 context, greedy, 256 tokens), the write speeds are:

| Prompt | 0.8 | 0.9, CUDA graphs | 0.9, graphs and drafting (3 tokens) |
|---|---:|---:|---:|
| Code | 36.3 | 41.9 | **56.3** |
| Prose | 37.3 | 41.3 | **46.0** |
| Code after a 7,832-token prompt | 25.9 | 28.2 | **42.2** |

Through `kindi serve`, an agent tool call wrote at 82.5 tokens/s with drafting and at 39.9 without it (same card).

## Acknowledgements

Kindi exists because of the models it runs. Thank you to the teams that release their models openly:

- [DeepSeek](https://huggingface.co/deepseek-ai) for
  [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) under the MIT License.
  Kindi's DSpark drafter uses the model's own MTP stages. Thank you also to
  [unsloth](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) for the GGUF conversion.
- [Prism ML](https://huggingface.co/prism-ml) for the Ternary Bonsai models, including Bonsai 2.5 27B, and the
  Qwen team at Alibaba Cloud for the Qwen base models of Ternary Bonsai.
- NVIDIA for Nemotron 3.5 Lightning 30B-A3B, Nota AI for its ternary version, and
  [boro64](https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF) for the GGUF conversion.
- NVIDIA for Nemotron 3.5 Bolt E4B and
  [Unsloth](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF) for its GGUF conversion.
- [Tencent](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16) for the DSpine drafter of the 27B, under
  Apache 2.0.
- The Nanbeige team for Nanbeige4.3-33B, the base model of AH-Nanbeige4.3-33B.
- The [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) team at Alibaba Cloud for Qwen3.8-Flash-Next and its
  MTP head (Qwen Community License 1.0), and [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
  for the GSQ-RCO IQ3_S GGUF that Kindi runs.
- Thinking Machines Lab for Inkling 2 Mini and its DSpark drafter, and Unsloth for the Inkling 2 Mini GGUF conversion.

- The [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) team at Alibaba Cloud for Qwen4-35B-A3B (Apache-2.0),
  [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) (Apache-2.0) and Qwen3.8-27B, and for the MTP head of
  Qwen3.6-35B-A3B. Thank you to [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) and
  [lmstudio-community](https://huggingface.co/lmstudio-community) for the GGUF conversions of these models.
- [ornith-ai](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF) for Ornith-1.5-35B-A3B (MIT).
- [OpenBMB](https://huggingface.co/openbmb/MiniCPM5-2B) for MiniCPM5-2B and
  [Liquid AI](https://huggingface.co/LiquidAI/LFM3-1.7B) for LFM3-1.7B.
- [harness-hub](https://huggingface.co/harness-hub) for the OpenCode LoRA adapter that we test LoRA support with.

Thank you to slavalevski-tech, who first ran Nemotron 3.5 Lightning on Kindi, on a Quadro K6000. Thank you to
atimelessrage for the contributions in 0.7.0: the container RAM limit (#48), the tokenizer pack check (#49), one MTP
draft by default (#72) and exact tensor-core activations for Hadamard-4096 packs (#76). Thank you also for the
0.7.2 fixes for JSON file handles (#50) and OpenAI API errors (#58). Thank you for the 0.9 contributions: #52, #54, #56, #57, #59, #60, #61, #62, #65, #73 and #74. Thank you to everyone whose
reports and tests shaped 0.7.0: epscheel, JugglerMaster, vntgeai, rojecas, kidkal, scuderiapk, ggeorgovassilis,
Immac, exolvo, Rares14324, maximhausleiter and PlagaMedicum. Thank you also to
the [llama.cpp](https://github.com/ggml-org/llama.cpp) authors. Their implementation is the reference that we check
Kindi's output against.

## Contributors

- [atimelessrage](https://github.com/atimelessrage): server admission limits, the Anthropic Messages API, OpenAI error
  format, VRAM sampling in bench, Turing tensor-core path (experimental); in 0.9, the Responses API, structured
  output, chat sessions, `kindi caps`, `kindi io`, BF16 and FP8 codecs, the Ollama GGUF linker and the stock-parity gate

## Contributions

See [CONTRIBUTING.md](CONTRIBUTING.md) for bug reports, submitted work and the
[Contributor License Agreement](CLA.md). AI-assisted work is welcome on the same terms.
