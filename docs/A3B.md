# Qwen3.6-35B-A3B

Qwen3.6-35B-A3B is Qwen's mixture-of-experts model of about 35B parameters. Each token uses about 3B of them.
Kindi runs ggml-org's Q4_K_M GGUF of it (one file, 20.5 GB) with the engine of [Flash-Next](FLASHNEXT.md). The graphics
card holds the dense layers, the output head and the most used experts. The CPU runs the other experts from host RAM.
The card's and the CPU's expert kernels give the same bits, so where an expert runs changes the speed, not the output.

The model has 40 layers: 30 Gated DeltaNet layers and 10 gated attention layers (one in four). Each layer has 256
experts, of which the router picks 8, and one shared expert. Kindi runs the text model; the image input of the release
is not supported.

Cards that pass the gate and the server test for this model: NVIDIA Pascal, Turing, Ampere, Ada and Blackwell cards, and
x86-64 CPUs with AVX2 (CPU only). Ornith-1.5-35B-A3B (below) uses the same engine; its gate passes on Pascal, Turing,
Ampere, Ada and Blackwell cards and on AVX2 CPUs.

## Requirements

| Part | Requirement |
|---|---|
| Graphics card | NVIDIA, compute capability 5.0 or later. 4 GB free on the card; 8 GB or more is better (more experts on the card). The fast prompt path (int8 tensor cores) needs compute capability 8.0 or later (RTX 30 series and later) |
| RAM | The file is read from host RAM. 32 GB or more is recommended; with 64 GB or more the installer page-locks the experts, which the fast prompt path needs |
| CPU | x86-64 with AVX2. The CPU runs the experts that are not on the card: more cores give more speed |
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
the MTP head on the CPU. The CPU must support AVX2. Use 32 GB of RAM or more. `kindi verify` passes with 191 of 194
reference tokens, the same as on a card.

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

Kindi 0.9.5 runs Qwen4-35B-A3B (Qwen, Apache-2.0), text only. It has the architecture of Qwen3.8-Flash-Next at a
smaller size: 40 layers (30 Gated DeltaNet, 10 sparse attention), four residual streams of 2,048, an n-gram embedding
table, and 256 experts of which the router picks 8, plus a shared expert. Kindi runs it with the Flash-Next engine.

```bash
bash install.sh --model qwen4
```

The file: `ggml-org/Qwen4-35B-A3B-GGUF`, the Q4_K_M GGUF in 3 shards (32.9 GB in all). The installer checks each
shard's sha256, runs `kindi verify`, and installs the service `kindi-qwen4.service` on `127.0.0.1:8105`. The model id
is `qwen4-35b-a3b`. Use 48 GB of RAM or more: the n-gram table (12 GB) stays in host memory.

`kindi verify` reads 9 prompts and 194 generated tokens teacher-forced against a reference run of llama.cpp on the same
file. The release file gives 185 of 194 on an RTX 3090 and 186 of 194 on an RTX 3060; every miss is a near-tie.

Speeds, in tokens per second, from the same `Q4_K_M` file in both engines at 20,480 context, on cloud-based test systems (llama.cpp on the RTX 3060 uses `--n-cpu-moe 22`):

| | RTX 3060 12 GB, 40 CPU threads: Kindi | llama.cpp | RTX 3090 24 GB: Kindi | llama.cpp |
|---|---|---|---|---|
| Writing | 57.4 | 50.6 | 122.0 | 112.4 |
| Reading a 2,048-token prompt | 1,165 | 583 | 3,777 | 3,296 |
| Reading an 8,192-token prompt | 1,257 | 672 | 3,860 | 3,678 |

Known limit: greedy output can differ from other engines after the first tokens on some prompts; higher-precision expert math is planned for 1.0.

Thinking is on by default. `"chat_template_kwargs": {"enable_thinking": false}` turns it off. Tool calls use the
model's chat template; Kindi returns them as OpenAI `tool_calls`.

Not in 0.9.5: image input, the MTP head (drafting), and AMD and Intel cards.

## Licenses

- Qwen4-35B-A3B and its GGUF file: Apache-2.0 (Qwen's release; ggml-org's conversion).
- Qwen3.6-35B-A3B and its GGUF file: Apache-2.0 (Qwen's release; ggml-org's conversion).
- Ornith-1.5-35B-A3B and its GGUF file: MIT (ornith-ai).
- Kindi: AGPL-3.0 (LICENSE).

## AMD / RX 6700 XT (12 GB): status of this model

The size arithmetic says the model should fit at a small context: the pack is 11.25 GB of weights
(`quant.bin` 10.68 GB + `f32.bin` 0.05 GB) against 11.85-12.1 GB free on the card, leaving ~0.6-0.8 GB for
KV and activations (at 512 tokens the KV is ~25 MB for 48 layers with grouped heads). It is tight but not
obviously impossible.

It cannot be measured here yet, because the only A3B-class pack on this machine (`~/.kindi/qwen3-30b`,
"Qwen3 30B A3B", qwen3moe, 48 layers, n_embd 2048, converted from an i1-Q2_K GGUF) is **incomplete**:
`engine.py:146` and `tp.py:1135` load `bcodes_index.json` unconditionally, and the directory has only
`quant.bin`, `f32.bin`, `index.json`, `kindi_pack.json`, `vocab.json` and `merges.txt` - no `bcodes.bin`,
no `bcodes_index.json`, no `dpm.bin`. The source GGUF is not on the machine either, so the pack cannot be
regenerated with `kindi convert`.

To start the VRAM-fit investigation the model data has to be provided: either the original
`Qwen3-30B-A3B-...i1-Q2_K.gguf` (so the current converter can make a complete pack) or a complete pack in
the current format (a sibling `bonsai2b` pack shows the expected files).
