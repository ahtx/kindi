<p align="center"><img src="assets/kindi-banner.svg?v=1.3.1" alt="Kindi 1.3.1: the world's fastest software inference engine for low-cost GPUs, from a 1 GB Quadro K420 to the RTX 50 series, the CMP 170HX and Radeon graphics. Ternary Bonsai 2B to 27B, AH-Nanbeige4.3-33B, Nemotron 3.5 Lightning 30B-A3B, DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.6-35B-A3B, Qwen3.5 with image input and Inkling 2 Mini." width="100%"></p>

# Kindi 1.3.1: the world's fastest software inference engine for low-cost GPUs

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Commercial licenses available](https://img.shields.io/badge/commercial%20licenses-available-green.svg)](COMMERCIAL-LICENSE.md)
[![Release v1.3.1](https://img.shields.io/badge/release-v1.3.1-lightgrey.svg)](https://github.com/ahtx/kindi/releases/tag/v1.3.1)

Kindi runs language models on the GPU you already have, from a 1 GB Quadro K420 to the RTX 50 series,
Radeon integrated graphics and plain x86-64 CPUs.
It serves an OpenAI-compatible API with tool calls, a thinking mode, a prompt cache and, new in 1.3, image input.
Every comparison in this README uses the same card, model file and context for both engines.

## Quick start

Linux:

```bash
curl -fsSL https://amirhusain.com/kindi/install.sh | bash
```

Windows 10 or 11 (PowerShell; the installer sets up WSL2):

```powershell
irm https://amirhusain.com/kindi/install.ps1 | iex
```

The installer finds your card, picks a model that fits, checks the download, runs `kindi verify` and starts the
server on `http://localhost:8093/v1`. Then:

```bash
curl -s localhost:8093/health       # the model, context and state
```

Point Open WebUI, Jan or a coding agent at `http://localhost:8093/v1` (any API key). See
[First steps after the install](#first-steps-after-the-install).

## New in Kindi 1.3

| Result | What you need |
|---|---|
| **Qwen4-35B-A3B TableFree on an RTX 3090:** reads 2,048- and 8,192-token prompts at **2,729 and 2,633 tokens/s**, and writes at **93.3 tokens/s** with built-in drafting on (`KINDI_MTP_BUILTIN=1`; same file, 20,480-token context, 180 W cap) | RTX 3090 24 GB · 64 GB RAM · Core i9-10900 · Qwen4-35B-A3B TableFree Q3_K_XL |
| **Adaptive expert cache:** Qwen4-35B-A3B writes **10% faster** on an RTX 3060 12 GB when its experts do not all fit on the card. It is on by default | RTX 3060 12 GB · RAM for the experts that do not fit (test system: 768 GB) · two Xeon E5-2673 v4 · Qwen4-35B-A3B Q4_K_M |
| **Image input** for Qwen3.5-0.8B, Qwen3.5-2B and Ternary Bonsai 2B (Linux, WSL, Docker): on a 60-question image test, Qwen3.5-0.8B and 2B answer **54 and 51** correctly, on par with or above the comparison on the same files and card | RTX 3080 10 GB · 64 GB RAM · Core i9-13900K · Qwen3.5 Q8_0 + F16 mmproj |
| **4-bit KV cache:** longer context on the same card. Qwen3 8B on a GTX 1080 8 GB fits **49,152** positions instead of 16,384. Fast mode turns it on by itself when the fp16 cache does not fit | NVIDIA cards · dense models (Qwen3, Llama 3.x and the others in [docs/DENSE.md](docs/DENSE.md)) · fast mode (the default) |

The same-card comparison tables are in [docs/SPEED-1.3.md](docs/SPEED-1.3.md). The changes are in [CHANGELOG.md](CHANGELOG.md).
Earlier releases: [History](#history).

## What runs where

| Your hardware | What you need | Start with |
|---|---|---|
| Quadro K420 1 GB (Kepler) | NVIDIA 470 driver · 4 GB RAM · any x86-64 CPU | Ternary Bonsai 2B: 33.3 read / 20.8 write tokens/s |
| GeForce GTX 1080 8 GB | 48 GB RAM in the test system · 2-core Xeon W3503 | Nemotron 3.5 Lightning 30B-A3B: 687 read / 89.5 write at 8K |
| Quadro M4000 8 GB | system RAM for the experts (test: 768 GB) · two Xeon E5-2673 v4 | Qwen4-35B-A3B: 62.6 tokens/s reading a 256,044-token prompt |
| RTX 3060 12 GB | RAM for the experts (test: 102 GB available) · Xeon E5-2673 v4 | Qwen4-35B-A3B: 1,559 tokens/s reading a 16,384-token prompt |
| RTX 3080 10 GB | 32 GB RAM · 4-core desktop CPU | Qwen3 8B: 2,702 read / 101.4 write at 4K |
| Radeon 780M (integrated) | shared memory · the same Ryzen APU | Ternary Bonsai 2 2B (Vulkan): 1,581 read / 128.4 write |
| No GPU | x86-64 with AVX2 (Bonsai also runs on CPUs without AVX) | Bonsai 2B, 4B, 9B, Qwen3.6-35B-A3B |

Full card list and settings: [docs/CARDS.md](docs/CARDS.md). The manual:
[How to get work done with Kindi](https://github.com/ahtx/kindi/releases/download/v1.3.1/How-To-Get-Work-Done-with-Kindi-1.3.1.pdf).

### Measured speed

**Kindi 1.3.** Kindi and llama.cpp on the same card, with the same model file and the same context. Tokens per
second, one request at a time, Kindi 1.3 defaults (fast mode). Read = prompt reading; write = generation.

| Hardware | Model (file) | Measure | Kindi 1.3 | llama.cpp |
|---|---|---|---:|---:|
| RTX 3090 24 GB, 180 W [L] | Qwen4-35B-A3B-TableFree (Q3_K_XL) | Read, 2,048 / 8,192-token prompt (20,480 context) | **2,729 / 2,633** | 1,637 / 1,770 |
| | | Write (built-in drafting on, `KINDI_MTP_BUILTIN=1`) | **93.3** | 77.4 |

On an RTX 3060 12 GB [A], the adaptive expert cache makes Qwen4-35B-A3B (Q4_K_M) write 10% faster than a fixed set
of experts on the card. On a GTX 1080 8 GB [D], the 4-bit attention cache holds 49,152 positions of Qwen3 8B
(Q4_K_M), against 16,384 with the fp16 cache. [docs/SPEED-1.3.md](docs/SPEED-1.3.md) lists the conditions and the
image-input results.

**Kindi 1.2.** Kindi and llama.cpp on the same card, with the same model file and the same context. Tokens per
second, one request at a time, Kindi 1.2 defaults (fast mode). Read = prompt reading; write = generation.

| Hardware | Model (file) | Measure | Kindi 1.2 | llama.cpp |
|---|---|---|---:|---:|
| RTX 3090 24 GB, 350 W [I] | Qwen4-35B-A3B (Q4_K_M) | Read, 16,384-token prompt | **4,338** | 3,800 |
| | | Write, short prompt / after 16,384 tokens | **127 / 122** | 123 / 116 |
| RTX 3060 12 GB, 170 W [J] | Qwen4-35B-A3B (Q4_K_M) | Read, 16,384-token prompt | **1,559** | 331 |
| Quadro M4000 8 GB [A] | Qwen4-35B-A3B (Q4_K_M) | Read, 4,096 / 16,384-token prompt | **174 / 156** | 70 / 65 |
| | | Read, 256,044-token prompt (262,144 context) | **62.6** | 25.2 |
| | | Write, short prompt / after 4,096 tokens | **18.2 / 16.4** | 14.2 / 13.7 |
| RTX 3080 10 GB, 190 W [E] | Qwen3 8B (Q4_K_M) | Read, 4,096 / 16,384-token prompt | **2,702 / 2,568** | 1,289 / 1,191 |
| | | Write, after 4,096 / 16,384 tokens | **101.4 / 82.1** | 86.5 / 71.2 |
| 2x RTX 3080 10 GB, 190 W [E] | DeepSeek-R1-Distill-Qwen-14B (Q4_K_M) | Read, 4,096 / 16,384-token prompt | **2,052 / 2,159** | 978 / 944 |
| | | Write, after 4,096 / 16,384 tokens | **65.3 / 54.4** | 57.2 / 48.3 |
| Radeon 780M (Vulkan) [K] | Ternary Bonsai 2 2B | Read, 512-token prompt / write after 512 | **1,581 / 128.4** | 908 / 85.7 |
| GeForce GTX 1080, 100 W [D] | Qwen3 8B (Q4_K_M) | Write | **36.3** | 28.4 |

On the Quadro M4000, a coding-agent benchmark (two runs each) gave a pass rate on par with llama.cpp, with about 25%
less time per task. [docs/SPEED-1.2.md](docs/SPEED-1.2.md) lists the conditions, the other models and the hardware.

**Kindi 1.1 agent prompts.** With 8,192 input tokens and 128 generated tokens,
Qwen4 35B A3B on Arc B70 measured **2,957 read / 75.82 write tok/s** in the
tuned profile. DeepSeek V4.1 Flash on an RTX 3060 plus Quadro M4000 measured
**205.9–207.5 effective read / 12.48–12.85 write tok/s** with DSpark,
32 streamed experts and an 81,920-token context. Inkling on two Quadro K6000s
measured **191.2 read / 20.32 write tok/s**. Effective read uses time to first
text. See the [1.1 results](docs/SPEED-1.1.md) for quantization, profiles and
other cards.

### Earlier measurements

Every comparison uses the same hardware, the same model file and the same context for both engines. Tokens per
second, one request at a time. Kindi numbers use the defaults of the version named in each table. The method and every run:
[docs/SPEED.md](docs/SPEED.md) (0.8 and 0.9) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) (all cards).

**Kindi 0.9: Qwen3.6-35B-A3B.** Same Q4_K_M file and a context of 20,480 tokens for both engines. Write: 8 chats of 200
tokens, greedy. Reads ran without the MTP head. llama.cpp (ec92815) used its fastest setting that fits (`--n-cpu-moe 21`, 40 threads).

| Hardware | Measure | Kindi 0.9 | llama.cpp |
|---|---|---:|---:|
| RTX 3060 12 GB, 40 physical CPU cores [A] | Write, plain | 47.7 | 44.8 |
| | Write, MTP head, 2 drafted tokens (fast mode, the default) | **65.3** | - |
| | Read, 4,096-token prompt | **1,594** | 333 |
| | Read, 16,384-token prompt | **1,421** | 269 |
| Intel Core i5-8400, 6 threads, no card [B] | Write, plain | 8.92 | 7.68 |
| | Write, MTP head, 2 drafted tokens (same tokens as plain) | **12.64** | - |
| | Read, 4,096-token prompt | **53.6** | 47.0 |

**Kindi 0.9: Ornith-1.5-35B-A3B.** RTX 3060 12 GB [A] with CPU experts, same file and context for both engines (llama.cpp
ec92815, `--n-cpu-moe 20`). Write, plain: Kindi **61.2**, llama.cpp 50.9. Write with the MTP block, 2 drafted tokens: **74.4**
in fast mode (the default; the output is not token-identical to plain) and **74.4** on the exact path (`KINDI_FAST=0`,
token-identical to plain). Read, 4,096-token prompt: **1,548** against 307. [docs/A3B.md](docs/A3B.md) has the details.

**Kindi 0.9: Bonsai on the tensor cores.** On an RTX 3080 10 GB [C], same card, file and context (about 512 tokens), write
speed from the 0.8 default to the 0.9 default: Bonsai 4B 139 to **301** tokens/s (2.2 times), Bonsai 9B 105 to
**207** (2.0 times). The output is exact. [docs/SPEED.md](docs/SPEED.md) lists the conditions.

**Qwen3.8-Flash-Next on the CPU alone.** Dual Xeon E5-2673 v4, 40 threads, 768 GB DDR4 [A], 8,192 context, the same GSQ-RCO IQ3_S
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
| Qwen3.8-Flash-Next, RTX 3060 12 GB [A] | Read, 14,064-token prompt | 361 | **870** |
| DeepSeek V4.1 Flash, RTX 3060 12 GB + Quadro M4000 8 GB [A] | Sampled write, 13,779-token prompt | 12.84 | **16.49** |
| Ternary Bonsai 2.5 27B, RTX 3090 24 GB [F] | Greedy write, two-token MTP (head imported into the pack) | 85-87 | **135-167** |
| Ternary Bonsai 2B, GTX 1080 8 GB [D] | Write, 2,048-token prompt | 56.09 | **71.91** |
| Nemotron 3.5 Lightning, GTX 1080 8 GB [D] | Read, 2,048-token prompt | 647.21 | **758.19** |

In the 0.8 Turbo test (`kindi serve --turbo`, slightly different output), DeepSeek read 13,779-token prompts at 97.2 tokens/s
instead of 92.7 on the same cards [A] ([docs/TURBO.md](docs/TURBO.md)).

**All same-card comparisons together.** Across 262 same-card measurements against llama.cpp, ik_llama.cpp and
Strata, on 29 hardware setups and 8 models, Kindi's speed is 1.55 times the other engine's (geometric mean of the
per-row ratios). Kindi is faster in 218 of them. Every measured row is included, and older rows keep the Kindi
version that was measured. In four more configurations only Kindi finished (llama.cpp crashed, ran out of memory or
did not finish in one hour).

**Other cards.** Kindi and llama.cpp, same card, model file and context:

| Card | Model | Context | Kindi read / write | llama.cpp read / write |
|---|---|---:|---:|---:|
| Quadro K420, 1 GB [D] | Bonsai 2B | 512 | **33.3 / 20.8** | 1.2 / 1.65 |
| Quadro M4000, 8 GB, with two Xeon E5-2673 v4 [A] | Qwen3.8-Flash-Next | 4K / short chats | **54.7 / 13.1** | 34.2 / 5.4 |
| GeForce GTX 1080, 8 GB [D] | Nemotron 3.5 Lightning 30B-A3B | 8,192 | **687 / 89.5** | 615 / 4.7 |
| GeForce RTX 2070 SUPER, 8 GB [G] | Nemotron 3.5 Lightning 30B-A3B | 8,192 | **2,129 / 120.3** | 1,137 / 111.8 |
| Tesla P100, 16 GB [F] | Nemotron 3.5 Lightning 30B-A3B | 8,192 | **702 / 144.8** | 506 / 118.4 |
| GeForce RTX 3080, 10 GB, 190 W [E] | Nemotron 3.5 Lightning 30B-A3B | 32,768 | **3,777 / 276.6** | 2,138 / 182.4 |
| Two GeForce RTX 3080 [E] | AH-Nanbeige4.3-33B IQ3_XXS | 8,192 | **1,267 / 40.9** | 1,249 / 33.3 |
| Radeon 8060S (Strix Halo) [H] | Bonsai 27B | 8,192 | **333 / 28.42** | 292 / 24.34 |

On the 8 GB cards, the Lightning model does not fit on the card. Both engines keep some experts in host memory
(llama.cpp: `-ncmoe 9` on the GTX 1080 and `-ncmoe 12` on the RTX 2070 SUPER). On these two cards the write test
uses a real text as the prompt.

- **The 27B with DSpine.** On an RTX 3080 at 190 W [E] and a context of 32,768 tokens, the 27B writes 115.5 tokens/s
  with the DSpine drafter, with the same output as plain decoding ([docs/DSPINE.md](docs/DSPINE.md)).

Test systems (the letter after each card). Models that do not fit on the card keep weights or experts in host RAM.

| System | Card(s) | CPU | RAM | Model files on |
|---|---|---|---|---|
| A | RTX 3060 12 GB; Quadro M4000 8 GB | two Xeon E5-2673 v4, 40 cores | 768 GB DDR4-2400 | hard disk |
| B | none | Core i5-8400, 6 cores | 32 GB | NVMe SSD |
| C | RTX 3080 10 GB | Core i9-13900K | 64 GB DDR5-4800 | NVMe SSD |
| D | GTX 1080 8 GB; Quadro K420 1 GB | Xeon W3503, 2 cores | 48 GB DDR3 | SATA SSD |
| E | one or two RTX 3080 10 GB at 190 W | 4-core desktop CPU | 32 GB | SSD |
| F | RTX 3090 24 GB; Tesla P100 16 GB | the model is on the card | | |
| G | RTX 2070 SUPER 8 GB | not recorded | not recorded | |
| H | Radeon 8060S (Strix Halo) | Ryzen AI MAX+ 395 | LPDDR5X, shared with the GPU (64 GiB for the GPU) | |
| I | RTX 3090 24 GB at 350 W, PCIe 4.0 x16 | Ryzen 9 5950X | | |
| J | RTX 3060 12 GB at 170 W, PCIe 3.0 x16 | Xeon E5-2673 v4 | 102 GB available | |
| K | Radeon 780M (integrated, Vulkan) | the same Ryzen APU | shared with the GPU | |
| L | RTX 3090 24 GB at 180 W | Core i9-10900, 10 cores | 64 GB | |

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
| x86-64 CPU | Bonsai 2B, 4B and 9B (CPUs without AVX also work), Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B (the CPU engine; it needs AVX, and AVX2 for the fast path) |
| Apple silicon CPU (macOS) | Bonsai 2B, 4B and 9B (the CPU engine; [docs/INSTALL.md](docs/INSTALL.md#macos-apple-silicon-cpu-engine)) |
| One NVIDIA card (4 GB or more) and 32 GB of RAM or more | Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B ([docs/A3B.md](docs/A3B.md)) |
| One NVIDIA card (4 GB or more) and 24 GB of RAM or more | Qwen4-35B-A3B-TableFree (`install.sh --model qwen4tf`, [docs/A3B.md](docs/A3B.md#qwen4-35b-a3b-tablefree)) |
| NVIDIA cards; x86-64 CPUs for Bonsai 2B (Linux, WSL and Docker; not the Windows ZIP) | Image input: Qwen3.5-0.8B, Qwen3.5-2B and Ternary Bonsai 2B with their vision tower files ([docs/IMAGES.md](docs/IMAGES.md)) |
| NVIDIA cards (measured: RTX 3080, two RTX 3080 cards for the 14B, GTX 1080) | Qwen3, Qwen2.5, Llama 3.x, Mistral, Gemma 2 and 3, Phi-3, DeepSeek-R1-Distill-Qwen ([docs/DENSE.md](docs/DENSE.md)) |
| Experimental, NVIDIA cards | Qwen3.8-27B dense, MiniCPM5-2B, LFM3-1.7B, LoRA adapters |
| One NVIDIA card with 12 GB or more and 512 GB of RAM (or less RAM and an NVMe drive) | DeepSeek-V4.1-Flash |

Cards that pass, by model (0.9 models):

| Model | NVIDIA families |
|---|---|
| Qwen3.6-35B-A3B | Pascal, Turing, Ampere, Ada, Blackwell; AVX2 or AVX CPUs (CPU only) |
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
- The manual: [How to get work done with Kindi](https://github.com/ahtx/kindi/releases/download/v1.3.1/How-To-Get-Work-Done-with-Kindi-1.3.1.pdf)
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
- [Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B](docs/A3B.md)
- [LoRA adapters (experimental)](docs/LORA.md)
- [Qwen3.8-27B dense (experimental)](docs/QWEN27B-DENSE.md)
- [Dense models: Qwen3, Qwen2.5, Llama 3.x, Mistral, Gemma 2 and 3, Phi-3, DeepSeek-R1-Distill-Qwen](docs/DENSE.md)
- [Vulkan engine (experimental)](docs/VULKAN.md)
- [Image input: Bonsai 2B, Qwen3.5 0.8B and 2B](docs/IMAGES.md)
- [MiniCPM5 and LFM3 (experimental)](docs/NEW-MODELS-0.9.md)
- [History](#history)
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
| GPU | NVIDIA, compute capability 3.0 (Kepler) or later. Tested: Quadro K420 (1 GB and 2 GB), Quadro K1200 (one card, or two in tensor parallel), Quadro K6000, Tesla P100 16 GB, GeForce GTX 1080, GeForce RTX 3080. Supported, and `kindi verify` passes: the GeForce RTX 20, 30, 40 and 50 series (speed numbers are only for the cards in the tables below). AMD: Radeon 780M (RDNA3, gfx1103) with 32 GB of computer memory or more; Radeon 840M and Radeon 8060S (RDNA 3.5, gfx1152 and gfx1151); see [docs/AMD.md](docs/AMD.md). With no GPU, the CPU engine runs on x86-64 with AVX2, and on Apple silicon. |
| Driver | Kepler: the NVIDIA **470** series (the last driver branch with Kepler support). Later cards: a current driver. The image has CUDA 10.2; the host needs only the driver. AMD: the `amdgpu` driver of Linux and the kernel option `amdgpu.cwsr_enable=0`; ROCm 6.3 is in the `kindi-rocm` image, and ROCm 7 (for RDNA 3.5) is in the `kindi-rocm7` image. |
| OS | Linux x86-64 (developed on Ubuntu 24.04 with Docker; the image itself is Ubuntu 18.04). macOS on Apple silicon for the CPU engine. |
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
docker build -t kindi:1.3.1 -f docker/Dockerfile .   # downloads the CUDA 10.2 toolkit (~2.5 GB), ~15 minutes
```

For AMD RDNA3 graphics, build `docker/Dockerfile.rocm` instead (`kindi-rocm:1.3.1`, about 6 GB to download). For
RDNA 3.5 graphics, build `docker/Dockerfile.rocm7` (`kindi-rocm7:1.3.1`, about 9 GB to download). See
[docs/AMD.md](docs/AMD.md).

You can also use the release archive. Download `kindi-1.3.1.tar.gz` from the
[v1.3.1 release](https://github.com/ahtx/kindi/releases/tag/v1.3.1), then run
`tar xzf kindi-1.3.1.tar.gz && cd kindi-1.3.1` and build the image with the same `docker build` command.

Check that Docker sees the GPU (create `~/.kindi` first, so it belongs to you and not to root):

```sh
mkdir -p ~/.kindi
docker run --rm --gpus all -u $(id -u):$(id -g) -v ~/.kindi:/data kindi:1.3.1 info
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
docker run --rm -u $(id -u):$(id -g) -v ~/.kindi:/data kindi:1.3.1 convert /data/Ternary-Bonsai-2-2B-PTQ1_0.gguf
# native
python3 -m kindi convert ~/.kindi/Ternary-Bonsai-2-2B-PTQ1_0.gguf          # writes ~/.kindi/pack
```

Check the engine against llama.cpp's reference output:

```sh
docker run --rm --gpus all -u $(id -u):$(id -g) -v ~/.kindi:/data kindi:1.3.1 verify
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
docker run --rm --gpus all -u $(id -u):$(id -g) -v ~/.kindi:/data kindi:1.3.1 fast-head
```

## Run the server

```sh
docker run -d --name kindi --restart unless-stopped --gpus all -u $(id -u):$(id -g) \
    -p 127.0.0.1:8093:8093 -v ~/.kindi:/data kindi:1.3.1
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

**Images.** Bonsai 2B and Qwen3.5 0.8B and 2B read images when their vision tower file (`*mmproj*.gguf`) is next
to the model file. Images come as `image_url` parts (Chat Completions), `input_image` (Responses) or `image` blocks
(Messages API, `/v1/messages`). In the terminal chat, use `kindi chat --image FILE`. Setup, sizes and limits:
[docs/IMAGES.md](docs/IMAGES.md).

**Tool calls** come back as OpenAI `tool_calls` with `finish_reason: "tool_calls"`; send the results back as
`role: "tool"` messages.

**Agents and chat UIs.** Point any OpenAI-compatible client at `http://localhost:8093/v1` with model `bonsai2-2b`.
Two settings matter on the smaller cards - see [docs/AGENTS.md](docs/AGENTS.md):
- Give the client a **long request timeout**. An agent's first prompt of 5,000+ tokens takes a few minutes to read the
  first time. The cache makes later turns fast. Do not use automatic retries, because they queue behind the current
  request.
- Tell the client the context window that `/health` shows (on the K420 1 GB: **24,576** tokens).

**Coding agents.** `kindi connect AGENT` writes the settings that point OpenCode, Claude Code, Codex CLI, pi, Hermes
Agent or OpenClaw at the running server: the base URL, the model id, and the context and output limits that the server
reports. It changes only those keys, keeps a backup of the old file next to it and prints the difference.
`--dry-run` shows the change without writing it, and `kindi connect --undo AGENT` puts the old file back. `kindi
connect` with no agent lists the agents on this computer and whether each one uses Kindi. Run it on the computer where
the agent runs; beside a container, run `python3 -m kindi connect AGENT` from the Kindi source folder. Details:
[docs/AGENTS.md](docs/AGENTS.md#connect-a-coding-agent-kindi-connect).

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
| `kindi connect [AGENT] [--dry-run] [--undo]` | point a coding agent at the running server ([docs/AGENTS.md](docs/AGENTS.md#connect-a-coding-agent-kindi-connect)) |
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
- **Qwen4-35B-A3B with a long context on a small card.** The installer's default context fits: 8,192 tokens, or 16,384
  tokens on a card with about 11 GB free or more. When a larger context that you set does not fit in the card's
  memory together with the model, Kindi keeps the attention cache in RAM if the RAM allows it (a Quadro M4000 8 GB
  served a 262,144-token context this way). Otherwise Kindi starts with the largest context that fits and logs the
  setting to use.
- **Images** (1.3) on Bonsai 2B and Qwen3.5 0.8B and 2B only, on NVIDIA cards and, for Bonsai 2B, the CPU.
  1.3: Linux, WSL and Docker; the Windows ZIP is text-only. Not with decode slots or tandem mode. The installer does not download the vision tower file (see
  [docs/IMAGES.md](docs/IMAGES.md)).
- **RK3588 boards.** With a context above 8K, set `KINDI_NPU=0` or `KINDI_NPU_MB=2600`.
- **Native tokenizers on Windows.** Kindi builds them with a C compiler on first use. Without a compiler, Kindi uses
  the Python tokenizers: the tokens are the same and the long-prompt tokenizing is slower.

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

## History

The introduction of the 1.2.2 README, kept for reference. The changes of every release are in [CHANGELOG.md](CHANGELOG.md).

**Kindi 1.2** makes Qwen4-35B-A3B faster on RTX 30 cards and on 12 GB cards, runs it on the Quadro M4000 with contexts
up to 256K tokens, and keeps its experts in RAM and on the disk when the RAM is small. Dense models (Qwen3, Qwen2.5,
Llama 3.1, Mistral, Gemma 2, Gemma 3, Phi-3, DeepSeek-R1-Distill-Qwen-14B) read and write faster than llama.cpp on RTX
3080 cards. The Vulkan engine is faster and runs Ternary Bonsai 2 9B and Intel integrated graphics. Fast mode is the
default for every model file. See the [1.2 measurements](docs/SPEED-1.2.md) and the [changelog](CHANGELOG.md).
Kindi 1.2.2 fixes the start on RTX 30 and RTX 40 cards with the CUDA 10.2 image, long prompts that share their start
with an earlier prompt on that image (Python 3.6), and six other faults. Kindi 1.2.1 fixed the AMD (HIP) kernels and Qwen3.8-27B prompts longer than 256 tokens. See the
[changelog](CHANGELOG.md).

Kindi is a custom inference engine for language models on low-cost GPUs. It runs Prism ML's ternary
Bonsai models (2B, 4B, 9B and 27B), Ternary Bonsai 2.5 27B, AH-Nanbeige4.3-33B,
Nemotron 3.5 Lightning 30B-A3B, DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next, Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B.
Kindi supports NVIDIA cards from the 1 GB Quadro K420 (Kepler) to the RTX 50 series and the CMP 170HX. It also
supports AMD Radeon 780M, 840M and 8060S graphics, and x86-64 CPUs. The OpenAI-compatible server has a prompt
cache, tool calls, a thinking mode and speculative decoding. With the exact head, the greedy output is the same as
the output of llama.cpp for the same model file, token for token. Version 0.7.0 adds Qwen3.8-Flash-Next, a 125B mixture-of-experts
model for one 8 GB card, AMD RDNA2 support, native Windows with a tray monitor, several requests at once and card placement. Kindi 0.8 adds Bonsai 2.5 27B and a CPU path for Flash-Next. It speeds up prompt reads for Flash-Next, DeepSeek and
Nemotron 3.5 Lightning on tested configurations. [Kindi 0.8 benchmarks](docs/SPEED.md) lists the settings and results.

**Kindi 0.9** adds Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B (ornith-ai, MIT) on one card with the CPU for the experts, and on the CPU alone, both with an MTP head
([docs/A3B.md](docs/A3B.md)). Bonsai 4B and 9B use the tensor cores by default and write 2.0 to 2.2 times faster on an
RTX 3080. Experimental: Qwen3.8-27B dense ([docs/QWEN27B-DENSE.md](docs/QWEN27B-DENSE.md)), LoRA adapters
([docs/LORA.md](docs/LORA.md)), MiniCPM5-2B and LFM3-1.7B ([docs/NEW-MODELS-0.9.md](docs/NEW-MODELS-0.9.md)). The server
adds the OpenAI Responses API, structured output and chat sessions (`kindi chat` saves sessions in `~/.kindi/state/sessions/` by default; `--no-record` turns this off). Bonsai's CPU
engine runs on CPUs without AVX. See the [CHANGELOG](CHANGELOG.md) and the [0.9 speed tests](docs/SPEED.md).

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
- [inco.ai](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) for the DFlash 2 draft model of Inkling 2 Mini, under the
  Apache-2.0 License.
- [Z Lab](https://github.com/z-lab/dflash) for DFlash, the block-diffusion drafting method behind it.

- The [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) team at Alibaba Cloud for Qwen4-35B-A3B (Apache-2.0),
  [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) (Apache-2.0) and Qwen3.8-27B, and for the MTP head of
  Qwen3.6-35B-A3B. Thank you to [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) and
  [lmstudio-community](https://huggingface.co/lmstudio-community) for the GGUF conversions of these models.
- [ornith-ai](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF) for Ornith-1.5-35B-A3B (MIT).
- [wolledotai](https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree-GGUF) for Qwen4-35B-A3B-TableFree and its
  Q3_K_XL GGUF (Apache-2.0).
- Meta for Llama 3.1 and Llama 3.2, Mistral AI for Mistral 7B, Google for Gemma 2 and Gemma 3, Microsoft for Phi-3,
  and the Qwen team at Alibaba Cloud for Qwen2.5 and Qwen3, the dense model families that Kindi runs from their GGUF
  files, and [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B) for
  DeepSeek-R1-Distill-Qwen-14B (MIT). Thank you to [bartowski](https://huggingface.co/bartowski),
  [ggml-org](https://huggingface.co/ggml-org) and the [Qwen](https://huggingface.co/Qwen/Qwen3-8B-GGUF) team for the
  GGUF conversions of these models.
- [OpenBMB](https://huggingface.co/openbmb/MiniCPM5-2B) for MiniCPM5-2B and
  [Liquid AI](https://huggingface.co/LiquidAI/LFM3-1.7B) for LFM3-1.7B.
- The [Qwen](https://huggingface.co/Qwen/Qwen3.5-2B) team at Alibaba Cloud for the Qwen3.5 vision towers that Kindi's
  image input runs (Qwen3.5-0.8B and Qwen3.5-2B, Apache-2.0), [Prism ML](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf)
  for the Ternary Bonsai 2 2B vision tower file, and [Unsloth](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) for the
  Qwen3.5 GGUF and mmproj conversions.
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
  output, chat sessions, `kindi caps`, `kindi io`, BF16 and FP8 codecs, the Ollama GGUF linker and the stock-parity gate;
  in 1.1, the Intel probe `kindi intel-info`; in 1.2, the dense CPU+GPU layer split (#77-#79; in the source, not yet
  documented)
- [nealrauhauser](https://github.com/nealrauhauser): in 1.1, the AVX and AVX-512 kernels of the CPU engine, the
  Qwen3.6-35B-A3B CPU expert engine on AVX-only CPUs, and the macOS build with the NEON kernel
- [slavalevski-tech](https://github.com/slavalevski-tech): the first Nemotron 3.5 Lightning backend on Kindi, which set
  the scope of the Lightning engine
- [kidkal](https://github.com/kidkal): the GTX 1650 SUPER benchmarks
- [escherrer](https://github.com/escherrer): Bonsai 2.5 27B in the installer (`install.sh --model bonsai25-27b`, from #91
  and #93)
- [ggeorgovassilis](https://github.com/ggeorgovassilis): HTTP 400 `context_length_exceeded` for a prompt longer than the
  context (#18), and the Tesla K80 user report in [docs/CARDS.md](docs/CARDS.md)
- [rojecas](https://github.com/rojecas): the Quadro M5000 user report in [docs/CARDS.md](docs/CARDS.md), the Quadro
  K4000 profile and benchmarks that they offered (#5), and the finding behind blocking sync off by default on 580 and
  later drivers (#30)
- [kvasirasia](https://github.com/kvasirasia): the ARM64 ternary kernel proposal (#42)
- [Maxritz](https://github.com/Maxritz): the Radeon RX 6700 XT support work with HIP (#109)
- [dareljohnson](https://github.com/dareljohnson): in 1.2.2, the Python 3.6 fix for long prompts that share their start
  with an earlier prompt, and its tests (#125)

## Contributions

See [CONTRIBUTING.md](CONTRIBUTING.md) for bug reports, submitted work and the
[Contributor License Agreement](CLA.md). AI-assisted work is welcome on the same terms.
