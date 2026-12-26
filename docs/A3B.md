# Qwen3.6-35B-A3B

Qwen3.6-35B-A3B is Qwen's mixture-of-experts model of about 35B parameters. Each token uses about 3B of them.
Kindi runs ggml-org's Q4_K_M GGUF of it (one file, 20.5 GB) with the engine of [Flash-Next](FLASHNEXT.md). The graphics
card holds the dense layers, the output head and the most used experts. The CPU runs the other experts from host RAM.
The card's and the CPU's expert kernels give the same bits, so where an expert runs changes the speed, not the output.

The model has 40 layers: 30 Gated DeltaNet layers and 10 gated attention layers (one in four). Each layer has 256
experts, of which the router picks 8, and one shared expert. Kindi runs the text model; the image input of the release
is not supported.

Cards that pass the gate and the server test for this model: NVIDIA Pascal, Turing, Ampere, Ada and Blackwell cards, and
x86-64 CPUs with AVX2 or with AVX alone (CPU only). Ornith-1.5-35B-A3B (below) uses the same engine; its gate passes on Pascal, Turing,
Ampere, Ada and Blackwell cards and on AVX2 CPUs.

## Requirements

| Part | Requirement |
|---|---|
| Graphics card | NVIDIA, compute capability 5.0 or later. 4 GB free on the card; 8 GB or more is better (more experts on the card). The fast prompt path (int8 tensor cores) needs compute capability 8.0 or later (RTX 30 series and later) |
| RAM | The file is read from host RAM. 32 GB or more is recommended; with 64 GB or more the installer page-locks the experts, which the fast prompt path needs |
| CPU | x86-64. The CPU runs the experts that are not on the card: more cores give more speed. AVX2 is fastest; with a card, CPUs with AVX alone or SSE4.2 also work and give the same tokens |
| Disk | about 24 GB free |
| Software | Linux, the NVIDIA driver, Python 3.10 or newer with `venv`, gcc |

## Install

```bash
bash install.sh --model a3b
```

The installer checks the computer and picks the card (`kindi plan --model a3b`), makes a Python environment in
`~/.kindi/a3b/venv`, downloads the file and checks its sha256, runs `kindi verify`, and installs and starts the service
`kindi-a3b.service`: Kindi's OpenAI server on `127.0.0.1:8103`. `tools/install_flashnext.sh --model a3b --help` lists
the other options.

The file: `ggml-org/Qwen3.6-35B-A3B-GGUF`, `Qwen3.6-35B-A3B-Q4_K_M.gguf`, 20,542,732,576 bytes, sha256
`f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8`.

`kindi verify` reads 9 prompts (one of 2,003 tokens) and 194 generated tokens teacher-forced against a reference run of
llama.cpp on the same file. Each token must be the reference's top token or a near-tie (the reference's or Kindi's top two within 0.35 nats). The
release file gives 191 of 194, and the 3 misses are near-ties.

## Using it

The server is the same OpenAI API as for the other Kindi models (`/v1/chat/completions`, streaming, `/v1/models`,
`/health`). The model id is `qwen36-35b-a3b`. Thinking is on by default; `"chat_template_kwargs":
{"enable_thinking": false}` turns it off. Tool calls use the model's chat template; Kindi returns them as OpenAI
`tool_calls`.

## The MTP head

The release has a multi-token prediction (MTP) head: one more decoder layer that drafts the next token. It is not in
the GGUF file. The installer fetches its 19 tensors (1.7 GB) from Qwen's release, `Qwen/Qwen3.6-35B-A3B` on Hugging
Face (Apache-2.0), by byte range, and converts them on your computer with Kindi's importer
(`kindi/qwen35moe_mtp_import.py`) to `qwen35moe-mtp.gguf` (0.53 GB) next to the model. The server drafts with it by
default (2 tokens a step) on one card of compute capability 5.0 or later; on compute capability 8.0 and later the
drafted output is the same as plain output. `--no-mtp` (or `KINDI_MTP=0`) leaves it out. On Turing cards (compute capability 7.5) the head is off by default,
because drafting gave no gain there; `KINDI_MTP=1` turns it on.

## Speed

Writing: 8 chats, 200 tokens each, greedy, thinking off. Reading: one prompt of 4,096 or 16,384 tokens.
llama.cpp (build ec92815) ran with the same file and a context of 20,480 tokens, at its fastest setting that fits.

**RTX 3060 12 GB with 40 physical CPU cores for the experts.** llama.cpp options: `-ngl 99 --n-cpu-moe 21 -fa on -t 40`.

| | Kindi 0.9 | llama.cpp |
|---|---|---|
| Writing with the MTP head, 2 drafted tokens, fast mode (tokens/s) | 65.3 | - |
| Writing without the head (tokens/s) | 47.7 | 44.8 |
| Reading a 4,096-token prompt (tokens/s) | 1,594 | 333 |
| Reading a 16,384-token prompt (tokens/s) | 1,421 | 269 |

The read rows ran without the MTP head (KINDI_MTP=0). The head uses about 1.4 GB of card memory, so without it more experts stay on the card. In fast mode (the default), drafted output can differ from plain output at near-tie tokens. Set KINDI_FAST=0 for the exact path.

**CPU only.** Intel Core i5-8400 (6 cores, AVX2), 31 GB of RAM, the same file, 6 threads. llama.cpp is its CPU build.

| | Kindi 0.9 | llama.cpp |
|---|---|---|
| Writing without the head (tokens/s) | 8.92 | 7.68 |
| Writing with the MTP head, 2 drafted tokens (tokens/s) | 12.64 | - |
| Reading a 4,096-token prompt (tokens/s) | 53.6 | 47.0 |

Fast mode is on by default (see [FLASHNEXT.md](FLASHNEXT.md)). `KINDI_FAST=0` gives the exact path, which
`kindi verify` checks. On the exact path the prompt read uses fp32 GEMMs and is slower than in fast mode.

## CPU only (no graphics card)

Kindi 0.9 runs the model on the CPU alone. The CPU engine reads the experts in place from the GGUF file. It drafts with
the MTP head on the CPU. The CPU must support AVX2, or AVX alone; CPUs without AVX run these models only with an
NVIDIA card. Use 32 GB of RAM or more. `kindi verify` passes with
191 of 194 reference tokens, the same as on a card.

On a CPU with AVX but not AVX2, FMA or F16C (Sandy Bridge and Ivy Bridge, such as the Xeon E5-4640), the same kernels
are built from AVX and SSE4.1 (`kindi/avx2_compat.h`). The integer products are the same; a multiply-add is a multiply,
then an add, so the floats can differ in the last bit. `KINDI_CPU_ISA=avx-only` builds that form on any x86-64 CPU.

| Xeon E5-4640, 4 cores of a VM with 40 GB, CPU only, `kindi bench` | Reading (tok/s) | Writing (tok/s) |
|---|---|---|
| Context 512 | 13.1 | 2.42 |
| Context 4,096 | 12.9 | 1.88 |

`kindi verify` there: 191 of 194, the 3 misses at near-ties.

## Ornith-1.5-35B-A3B

Ornith-1.5-35B-A3B is ornith-ai's fine-tune of the same architecture (`qwen35moe`: 40 layers, 256 experts with 8
chosen per token). Kindi runs it with the same engine as Qwen3.6-35B-A3B. The MTP block is inside the GGUF file
(layer `blk.40`), so the installer fetches no separate head.

```bash
bash install.sh --model ornith
```

The installer picks the card (`kindi plan --model ornith`), makes a Python environment in `~/.kindi/ornith/venv`,
downloads the file and checks its sha256, runs `kindi verify`, and installs and starts `kindi-ornith.service` on
`127.0.0.1:8104`. The model id is `ornith-1.5-35b-a3b`. The requirements for RAM, card memory, CPU and disk are the
same as in the table above; the file is a little larger.

The file: `ornith-ai/Ornith-1.5-35B-A3B-GGUF`, `Ornith-1.5-35B-Q4_K_M.gguf`, 21.7 GB, sha256
`42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f`. `kindi verify` reads 9 prompts and 206 generated
tokens, teacher-forced against llama.cpp on the same file, with the same near-tie rule as above.

Cards that pass: NVIDIA Pascal, Turing, Ampere and Blackwell cards, and x86-64 CPUs with AVX2 (CPU only).

The MTP block is off by default on Turing cards (compute capability 7.5), because drafting gave no gain there;
`KINDI_MTP=1` turns it on. On the exact path (`KINDI_FAST=0`) the prompt read uses fp32 GEMMs and is slower than in
fast mode.

**Speed.** RTX 3060 12 GB with CPU experts, the same file and the same context for both engines. llama.cpp (build
ec92815) ran at its fastest setting that fits (`--n-cpu-moe 20`).

| | Kindi 0.9 | llama.cpp |
|---|---|---|
| Writing without the MTP block (tokens/s) | 61.2 | 50.9 |
| Writing with the MTP block, 2 drafted tokens, fast mode, the default (tokens/s) | 74.4 | - |
| Writing with the MTP block, 2 drafted tokens, exact path (`KINDI_FAST=0`) (tokens/s) | 74.4 | - |
| Reading a 4,096-token prompt (tokens/s) | 1,548 | 307 |

In fast mode the drafted output is not token-identical to plain output. On the exact path it is token-identical.

## Qwen4-35B-A3B

Kindi runs Qwen4-35B-A3B (Qwen, Apache-2.0), text only. It has the architecture of Qwen3.8-Flash-Next at a
smaller size: 40 layers (30 Gated DeltaNet, 10 sparse attention), four residual streams of 2,048, an n-gram embedding
table, and 256 experts of which the router picks 8, plus a shared expert. Kindi runs it with the Flash-Next engine.

```bash
bash install.sh --model qwen4
```

The file: `ggml-org/Qwen4-35B-A3B-GGUF`, the Q4_K_M GGUF in 3 shards (32.9 GB in all). The installer checks each
shard's sha256, runs `kindi verify`, and installs the service `kindi-qwen4.service` on `127.0.0.1:8105`. The model id
is `qwen4-35b-a3b`. Use 48 GB of RAM or more: the n-gram table (12 GB) stays in host memory. On a machine with an
NVIDIA card of 6 GB or more and 48 GB of RAM, the installer's list shows this model after the card's own models,
with the setup that Kindi will use (see below).

Kindi 1.0 uses higher-precision math for the experts. This applies to NVIDIA RTX 30-series and newer cards, AMD RDNA3
and RDNA4 cards, Intel Arc and the CPU. We ran an agent test with 62 tasks on one RTX 3090. Tool-call errors fell from
11.5 to 7.5 a run, and no run went into a loop.

`kindi verify` reads 9 prompts and 194 generated tokens teacher-forced against a reference run of llama.cpp on the same
file. Kindi 1.0 gives 186 of 194 on an RTX 3090 and 186 of 194 on an RTX 3060; every miss is a near-tie.

Speeds are in tokens per second. Both engines use the same `Q4_K_M` file and a context of 20,480 tokens, on
cloud-based test systems. llama.cpp is build 66f43d5; on the RTX 3060 it uses `--n-cpu-moe 22`.

- RTX 3090 24 GB: Kindi writes at 117.6 (llama.cpp 114.6). It reads a 2,048-token prompt at 3,444 (llama.cpp 3,289).
- RTX 3060 12 GB with 40 CPU threads for the experts: Kindi writes at 56.1 (llama.cpp 51.8). It reads a
  2,048-token prompt at 1,114 (llama.cpp 584) and an 8,192-token prompt at 1,270 (llama.cpp 673).
- AMD Radeon AI PRO R9700: Kindi writes at 67.0 (llama.cpp ROCm 63.3). AMD Radeon 780M: 17.9 (llama.cpp 17.2).
- Intel Arc B70 32 GB, context of 32,768 tokens: Kindi writes at 68.0 (llama.cpp SYCL 49.1).
Thinking is on by default. `"chat_template_kwargs": {"enable_thinking": false}` turns it off. Tool calls use the
model's chat template; Kindi returns them as OpenAI `tool_calls`.

Not in 1.0: image input and the MTP head.

## Qwen4-35B-A3B-TableFree

Qwen4-35B-A3B-TableFree (wolledotai, Apache-2.0) is Qwen4-35B-A3B without the n-gram embedding table. It is one
GGUF file of 15.5 GB (Q3_K_XL: the routed experts in IQ3_XXS, IQ4_XS and Q3_K; the dense layers in Q6_K, Q8_0 and
BF16). The MTP head is built into the file. Kindi runs it with the same engine as Qwen4-35B-A3B.

```bash
bash install.sh --model qwen4tf
```

The file: `wolledotai/Qwen4-35B-A3B-TableFree-GGUF`, `wolle-one-checkpoint-Q3_K_XL.gguf` at revision `eb9b58eb`. The
installer checks its sha256, runs `kindi verify`, and installs the service `kindi-qwen4tf.service` on
`127.0.0.1:8106`. The model id is `qwen4-35b-a3b-tablefree`. `kindi plan --model qwen4tf` shows the setup for your
cards. On a machine with an NVIDIA card of 4 GB or more (compute capability 5.0 or later) and 24 GB of RAM, the
installer's list also shows this model after the card's own models. Each line names the setup that Kindi will use:

- every expert on the card: the card holds the whole model (18 GB or more for this file, 23 GB for Qwen4-35B-A3B);
- hot experts on the card, the others on the CPU: a Maxwell or Pascal card, such as a Quadro M4000 8 GB;
- hot experts on the card, prompt experts streamed from page-locked RAM: an RTX 30-series or newer card, with RAM
  for every expert plus about 16 GB;
- hot experts on the card, prompt experts streamed through RAM stages: as above, with RAM for every expert in the
  page cache but not for the page lock;
- hot experts on the card, prompt experts on the CPU: less RAM than that. Prompt reads are slower.

`--model qwen4tf` installs this model without the list.

Requirements: one NVIDIA card with 4 GB or more, and 24 GB of RAM or more. There is no 12 GB table to keep in RAM, so
it needs about half the RAM of Qwen4-35B-A3B. The dense layers take 1.7 GB of card memory; the experts that do not fit
on the card run on the CPU. The CPU expert kernels have AVX2, AVX and SSE4.2 builds. All three give the same tokens.
Without a card, the model runs on the CPU engine, which needs AVX.

`kindi verify` reads 9 prompts and 242 generated tokens teacher-forced against a reference run of llama.cpp on the
same file. On an RTX 3090, Kindi gives 236 of 242 on the exact path and 237 of 242 in fast mode; every miss is a
near-tie.

Speeds are in tokens per second. Both engines use the same file and a context of 20,480 tokens, with every expert on
the card. The RTX 3090 ran at a 180 W power limit. Write speeds come from eight chats of 200 tokens, greedy.

| RTX 3090 24 GB, 180 W | Kindi | llama.cpp |
|---|---|---|
| Read, 2,048-token prompt | **2,729** | 1,637 |
| Read, 8,192-token prompt | **2,633** | 1,770 |
| Write, with built-in drafting | **93.3** | 77.4 |
| Write, without drafting | **78.0** | 77.4 |

On smaller cards, the hot experts go on the card and the others run on the CPU. A Quadro M4000 8 GB writes at 12.3
(context of 16,384 tokens) and 11.3 (32,768). A Quadro K1200 4 GB runs it with every expert on the CPU.

In the agent benchmark (kbench, 65 tasks, two runs, context of 32,768 tokens, RTX 3090), TableFree solved 121 of 130
tasks and Qwen4-35B-A3B solved 122. TableFree used more turns, more output tokens and more tool calls with errors to
get there; llama.cpp showed the same on the same file. For agent work on a computer with 48 GB of RAM or more,
Qwen4-35B-A3B remains the better choice. TableFree suits computers with less RAM.

Qwen4-35B-A3B-TableFree's built-in MTP head is off by default. With built-in drafting on (`KINDI_MTP_BUILTIN=1`),
Kindi drafts two tokens a step and writes at 93.3 tokens a second on an RTX 3090, against 78.0 without the head and
77.4 for llama.cpp on the same file, card and context of 20,480 tokens. The drafted replies were the same tokens as
plain decoding in 8 of 8 chats. Drafting does not reuse the prompt cache between turns, so in the agent benchmark it
took as long as plain decoding. `KINDI_MTP_BUILTIN=auto` turns it on only in fast mode on a single CUDA card that
holds the whole file with the head, such as a 24 GB RTX 3090. On smaller cards the head takes card memory from the
experts and prompt reading is slower.

## Licenses

- Qwen4-35B-A3B and its GGUF file: Apache-2.0 (Qwen's release; ggml-org's conversion).
- Qwen4-35B-A3B-TableFree and its GGUF file: Apache-2.0 (wolledotai).
- Qwen3.6-35B-A3B and its GGUF file: Apache-2.0 (Qwen's release; ggml-org's conversion).
- Ornith-1.5-35B-A3B and its GGUF file: MIT (ornith-ai).
- Kindi: AGPL-3.0 (LICENSE).
