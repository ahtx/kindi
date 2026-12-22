# How to run Kindi on each card

The installer ([INSTALL.md](INSTALL.md)) uses these settings. It selects them from the cards that it finds.

Blocking sync (`KINDI_BLOCKING_SYNC`) lets the host thread sleep while it waits for the card. It costs 2-3% of the
decode speed on the GTX 1080 and 5 to 15% of the write speed on the NVIDIA 580 driver. It is on by default before the
580 driver and off from 580 on. With one server on its own card, set `KINDI_BLOCKING_SYNC=0` (the installer does
this). The RTX 3080 profile sets it to 1: there, many servers share few CPU cores.

This page gives the settings for each tested card. It also gives the speeds that we measured with these settings.
All the cards use the same Docker image (CUDA 10.2, CuPy 9.6). The `kindi` folder of this repository is the code.

To make a pack, use `kindi convert` (see the README). Put the pack in `$HOME/.kindi/<pack>`. In the container, it
is at `/data/<pack>`. The examples serve on `127.0.0.1:8093`.

```
docker run -d --name kindi --restart unless-stopped --gpus all -u $(id -u):$(id -g) \
  -p 127.0.0.1:8093:8093 -v $HOME/.kindi:/data -e HOME=/tmp \
  -e KINDI_PACK=/data/pack -e KINDI_STATE_DIR=/data/state ... kindi:1.2.1
```

Replace `...` with the variables in the section for your card. To use one card of two, set `--gpus device=N`.

## Will my card work?

One line per card family. "Measured" means our measurements or a user report on this page; nothing here is
estimated. The card memory that each model needs at the installer's default context (`kindi models` shows it for
your machine): 2B 0.9 GB, 4B 1.9 GB, 9B 3.8 GB, Nemotron E4B 3.3 GB, Nemotron Lightning 30B 5.8 GB (less with experts
in host memory), 27B 7.6 GB on one card or 3.8 GB on each of two, AH-Nanbeige4.3-33B 16.2 GB on one card or about
17 GB over several. A larger card gives the same model a longer context.

| family | compute capability | cards measured (memory) | largest model measured | notes |
|---|---|---|---|---|
| Kepler | 3.0, 3.5, 3.7 | Quadro K420 (1 GB, 2 GB), Quadro K6000 (12 GB), two Tesla K80 GPUs (12 GB each, user report) | 27B on the K6000 and on two K80 GPUs; 4B on 2 GB; 2B on 1 GB | the NVIDIA 470 driver |
| Maxwell | 5.0, 5.2 | Quadro K1200 (4 GB), Quadro M5000 (8 GB, user report) | 27B on the M5000 (24K to 28K context); 9B on 4 GB; 27B on two K1200 | |
| Pascal | 6.0, 6.1 | GeForce GTX 1080 (8 GB), GTX 1070 (8 GB, user report), Tesla P100 (16 GB), Tesla P40 (24 GB, user report) | 27B on 8 GB; AH-Nanbeige4.3-33B on two P100 | |
| Volta | 7.0 | Tesla V100 (16 GB and 32 GB), V100S (32 GB, user report) | AH-Nanbeige4.3-33B on one V100 32 GB; 27B on 16 GB at 65,536 context | |
| Turing | 7.5 | GeForce GTX 1650 SUPER (4 GB, user report), RTX 2060 (12 GB) | Nemotron Lightning 30B on the RTX 2060 12 GB; 9B on 4 GB | |
| Ampere | 8.0, 8.6 | RTX 3080 (10 GB), RTX 3060 (12 GB), RTX 3090 (24 GB), CMP 170HX (40 GB) | AH-Nanbeige4.3-33B on one CMP 170HX or two RTX 3080; 27B and Lightning 30B on 10 GB | the tensor-core path and speculative decoding start here |
| Ada, Blackwell | 8.9, 12.0 | RTX 40 and 50 series; RTX 4060 Ti (16 GB, modified card, user report) | supported, `kindi verify` passes | speeds from one user report |
| AMD RDNA 3, 3.5 | gfx1103, gfx1152, gfx1151 | Radeon 780M, 840M, 8060S (graphics in the processor, host memory) | 27B on all three | the `kindi-rocm` images ([AMD.md](AMD.md)) |
| Intel Arc A770 16 GB (Alchemist) | OpenCL 3.0 | Arc A770 16 GB | Bonsai 2 2B and Bonsai 2.5 27B | the `kindi arc` OpenCL path ([ARC-A770.md](ARC-A770.md)) |
| CPU | x86-64 with AVX2 | | 9B | the CPU engine (`KINDI_DEVICE=cpu`) |

## The 0.9 models by card family

The families on which each model passed its token gate and server test in 0.9.

| Model | NVIDIA families |
|---|---|
| Qwen3.6-35B-A3B | Pascal, Turing, Ampere, Ada, Blackwell; AVX2 CPUs (CPU only) |
| Ornith-1.5-35B-A3B | Pascal, Turing, Ampere, Ada, Blackwell; AVX2 CPUs (CPU only) |
| Qwen3.8-27B dense (experimental) | Pascal, Ampere, Ada, Blackwell |
| LFM3-1.7B (experimental) | Pascal, Turing, Ampere, Ada, Blackwell |
| MiniCPM5-2B (experimental) | Pascal, Turing, Ampere, Ada |

## Quadro K420, 1 GB (Kepler, sm_30)

| item | value |
|---|---|
| model | Ternary-Bonsai-2-2B |
| variables | `KINDI_CTX=24576` (the default) |
| generation | 22.9 tokens/s (fast head, 2,000 tokens of context); 20.8 tokens/s (exact head, 512 tokens) |
| prompt reading | 31.6 tokens/s at 3K tokens, 28.1 at 12K (one token at a time: 25.3 and 23.4; dev build of 10-21) |

- The prompt path uses chunks of 128 tokens on this card. Then the context stays at 24,576 tokens.
- To read prompts one token at a time, set `KINDI_CHUNK=0`.

## Quadro K420, 2 GB (Kepler, sm_30)

| item | value |
|---|---|
| model | Ternary-Bonsai-2-4B (the installer's choice), or the 2B |
| variables | `KINDI_CTX=23808` for the 4B (the context that fits), `KINDI_CTX=65536` for the 2B |
| generation | 2B: 21.2 tokens/s (exact head), 24.8 (fast head); 4B: 9.8 tokens/s |

## Quadro K1200, 4 GB (Maxwell, sm_50)

| item | value |
|---|---|
| models | 2B (`/data/pack`), 4B (`/data/pack4b`) or 9B (`/data/pack9b`) |
| variables | `KINDI_CTX=24576` |
| generation (exact / fast head) | 2B 71.6 / 88.3 tokens/s, 4B 35.0 / 42.2, 9B 20.7 / 24.9 |
| prompt reading at 3K tokens | 2B 186.6 tokens/s, 4B 74.5, 9B 40.0 |

- The card in an x16 slot is faster than the card in an x4 slot.

## Two Quadro K1200 cards (tensor parallel)

| item | value |
|---|---|
| model | Ternary-Bonsai-2-27B (`/data/pack27b`) |
| variables | `KINDI_PACK=/data/pack27b`, `KINDI_CTX=24576`, `KINDI_HEAD=exact`, `KINDI_CHECKPOINT_BUDGET_MB=4096`, `KINDI_REPEAT_STOP=1` |
| docker | `--gpus all` (the engine uses both cards), `--memory 12g` |
| generation | 12.6 tokens/s |
| prompt reading | 20.9 tokens/s at 512 tokens, 18.4 at 22K (dev code of 10-21, the chunk-path copy) |

- The K/V cache is q8_0. The output matches llama.cpp with `-ctk q8_0 -ctv q8_0`.
- 1.1.0 install check (12-11, driver 580.196, `install.sh --auto --model 27b`): the installer and `kindi plan` find
  the two matching cards and recommend the split; `kindi verify` passes 4 of 4 prompts token for token. Write 13.0
  tokens/s at position 100 and 10.6 at 24,000; reading 16 tokens/s for a 402-token prompt and 18.5 for 3,000 tokens.
  llama.cpp (the Prism ML build with CUDA for sm_50, `-ngl 99 -sm layer -fa 1 -ctk q8_0 -ctv q8_0`, the same file):
  write 1.77 tokens/s, reading 14.5 tokens/s at 512 tokens; `-sm row` does not load the file.
- `--no-pair` (or `KINDI_NO_PAIR=1`, also for `kindi plan`) keeps one server per card.
- Set the host to text mode. A desktop session turns on the CUDA watchdog, and the watchdog stops the exchange
  kernels.

## Quadro K6000, 12 GB (Kepler, sm_35)

| item | value |
|---|---|
| model | Ternary-Bonsai-2-27B |
| variables | `KINDI_PACK=/data/pack27b`, `KINDI_CARDS=1`, `KINDI_CTX=65536`, `KINDI_HEAD=exact`, `KINDI_REPEAT_STOP=1`, `KINDI_MAX_TOKENS=65536` |
| generation | 20.4 tokens/s at 512 tokens, 16.4 at 8K, 13.1 at 24K |
| prompt reading | 36.2 tokens/s at 512 tokens, 30.2 at 8K, 26.2 at 24K |

- The card needs the NVIDIA 470 driver. The 470 driver does not report the compute capability, so the installer
  reads it from the card name.
- With all of the 12 GB, the engine fits a context of 156,672 tokens. The installer sets 65,536.
- Nemotron also runs on this card (experimental): 20.1 tokens/s of generation at 512 tokens. The installer does not
  offer it on Kepler cards.

## GeForce GTX 1080, 8 GB (Pascal, sm_61)

| item | value |
|---|---|
| model | Ternary-Bonsai-2-27B |
| variables | `KINDI_PACK=/data/pack27b`, `KINDI_CARDS=1`, `KINDI_CTX=65536`, `KINDI_HEAD=exact`, `KINDI_REPEAT_STOP=1`, `KINDI_MAX_TOKENS=65536` |
| generation | 28.4 tokens/s at a short context, 16.0 at 60K |
| prompt reading | 249 tokens/s at 512 tokens, 237 at 3K, 213 at 12K, 188 at 22K |

- The first start writes the 5-trit weights into the pack (`g5n_*.bin`, 5.6 GB). This takes about 12 minutes.
  Later starts take about 30 seconds.
- The prompt products use int8 activations on this card. For fp32, set `KINDI_CHUNK_Q8=0` (110 tokens/s at 512
  tokens).
- On a host with more than one GPU, set `CUDA_VISIBLE_DEVICES` to the GTX 1080.
- On Windows (WSL2 or native), the WDDM driver keeps part of the card memory. Kindi fits the context to the free
  memory, so an 8 GB card gets a smaller context. A GTX 1070 with no monitor connected got 43,008 tokens for the 27B.
  `KINDI_MEM_RESERVE_MB` sets the memory that the fit keeps free. A smaller value gives more context, but the
  risk of an out-of-memory error is higher.
- The 43,008-token limit comes from the WDDM driver, not from Kindi or the card. On the same GTX 1070 in TCC mode
  (a driver change that Kindi does not need or support), the 27B got 66,560 tokens. `kindi verify` passed in both
  modes, and the write speed was the same (22.0 to 22.9 tokens/s). Report: epscheel (GitHub), issue #33.

## GeForce GTX 1070, 8 GB (Pascal, sm_61): user report

| item | value |
|---|---|
| model | 27B (Kindi 0.6.0, exact head) |
| card and computer | GTX 1070 8 GB, driver 582.78, no monitor on the card; Core i5-8500, 16 GB; Windows 11, native (no WSL) |
| generation, 27B, `kindi bench` | default settings: 20.4 tokens/s at position 100, 18.7 at 24K; with `KINDI_TC=1`: 27.7 and 23.0 |
| prompt reading, 27B | 107 tokens/s at 530 tokens, 140 at 9.8K, 114 at 33K (Kindi 0.3.0, int8 prompt products, the default) |
| context, 27B | 24,576 tokens by default; with `KINDI_TC=1`, 33,536 under the WDDM driver and 57,344 in TCC mode |

- `kindi verify` passed (Kindi 0.2.0 and 0.3.0, 4 of 4).
- The write speed is the same under the WDDM driver and in TCC mode; only the context changes.
- Kindi ran natively on Windows with one local change: `nvcuda.dll` in place of `libcuda.so.1`. Kindi 0.7.0 loads
  `nvcuda.dll` itself.
- Report: epscheel (GitHub), issues #4 and #33. We did not measure this card ourselves.

## GeForce RTX 3080, 10 GB (Ampere, sm_86)

| item | value |
|---|---|
| model | Ternary-Bonsai-2-27B |
| variables | `KINDI_PACK=/data/pack27b`, `KINDI_CARDS=1`, `KINDI_CTX=131072`, `KINDI_MEM_RESERVE_MB=128`, `KINDI_HEAD=exact`, `KINDI_CHECKPOINT_BUDGET_MB=1024`, `KINDI_PARK_MAX=1`, `KINDI_REPEAT_STOP=1` |
| docker | `--memory 14g` (the first load needs it) |
| context | 110,592 tokens (the fit to the free memory) |
Tensor cores and speculative decoding (sm_80 and later). This is the profile of the RTX 3080 cluster servers, and
the installer uses it:

| variable | value | |
|---|---|---|
| `KINDI_TC` | `1` | int8 tensor-core products and CUDA graphs for the decode |
| `KINDI_FD` | `1` | split flash-decode attention: the K/V is read once per query, in chunks of 512 positions |
| `KINDI_ATT_TC` | `1` | the attention of the prompt chunks on the tensor cores |
| `KINDI_SPEC` | `draft2b` | speculative decoding with the 2B as the draft model (also `ngram` or `both`). Off by default |
| `KINDI_SPEC_K` | `3` | the draft tokens per verify pass (default 4) |
| `KINDI_SPEC_PACK` | the 2B pack | for `draft2b` (for example `/data/pack2b`) |
| `KINDI_SPEC_WINDOW` | `8192` | the context of the draft model |
| `KINDI_TC_TMAX` | `4` | the most tokens in one verify pass |
| `KINDI_CKPT_VRAM` | `1` | a checkpoint is a copy in card memory; its copy to the host waits until the server is idle |
| `KINDI_MEM_RESERVE_MB` | `160` | the memory that the CUDA graphs need after the context fit |
| `KINDI_DENSE_SPACING` | `2048` | the spacing of the checkpoints in the opening of a conversation |
| `KINDI_CHECKPOINT_BUDGET_MB` | `1280` | the host memory for checkpoints and parked conversations (`1024` on the agent servers) |
| `KINDI_PARK_MAX` | `1` | parked conversations (`0` on the agent servers: one conversation each) |
| `KINDI_PREFIX_MAX` | `2` | saved openings on disk |

With this profile: context 84,992 tokens; at 190 W on agent prompts 99.9 tokens/s greedy and 91.3 sampled; prompt
reading 1,093 tokens/s at 512 to 855 at 22K.

- With `KINDI_TC=1`, the server reads prompts in passes of up to `KINDI_TC_TMAX` tokens.
- Speculative greedy output is the same as the output without speculation.
- `KINDI_TC=1` is not token-exact with llama.cpp at near-ties (#31). Its products quantize each token's activations to
  8 bits per 128 columns; the default path keeps them in fp32. On the 27B this moves the logits by 0.07 (median) and
  at most 0.15 from the default path. `kindi verify` on an RTX 3080 then ends prompt 1 at token 14, where llama.cpp's
  own top two differ by 0.0064, and the verify reports a tie. On other cards the first difference can come at token 5,
  where llama.cpp's top two differ by 0.0105 and the default path's by 0.0123. `KINDI_TC_HP=1` (about 14 bits) moves
  the logits by 0.010 (median) and passes `kindi verify` on all four prompts.
- The cluster runs seven servers on one 4-core host with `--memory 6g`. One server on a computer of its own can use
  the default budgets.

## Tesla P100, 16 GB (Pascal, sm_60)

The Tesla P100 is a supported card in Kindi 0.4.0. A Tesla P100 costs $78 to $160. It has 16 GB of HBM2 memory with a
bandwidth of 732 GB/s. Photo: GP100 chip of a Tesla P100, by Fritzchens Fritz, Wikimedia Commons (CC0).

| item | value |
|---|---|
| models | 2B, 4B, 9B, 27B; the 33B on two cards (`kindi use nanbeige-33b`) |
| variables | `KINDI_CARDS=1`, `KINDI_REPEAT_STOP=1`, `KINDI_MAX_TOKENS=65536` (the installer sets them) |
| docker | `--memory 14g` |
| generation, 27B, one card (SXM2, 300 W) | 36.0 tokens/s at 512 tokens, 34.6 at 8K (llama.cpp: 18.7 and 17.7) |
| generation, 27B, two cards | 39.7 at 512 tokens, 39.0 at 8K |
| prompt reading, 27B, one card | 167.6 tokens/s at 512 tokens, 159.6 at 8K (llama.cpp: 146.4 and 142.7) |
| generation, 33B, two cards (PCIe, 200 W) | 21.0 tokens/s at 512 tokens, 19.6 at 8K, 15.7 at 32K, 12.3 at 64K (llama.cpp: 9.6 at 512, 8.9 at 8K) |

- On the same P100, Kindi writes the 27B 1.9 to 2.7 times as fast as llama.cpp (one card, SXM2 box: 1.9; PCIe box: 2.0
  on one card and 2.5 to 2.7 on two cards).
- The fp16 prompt path is on by default for sm_60 (`KINDI_P100_FP16_PROMPT=0` turns it off). With it, Kindi reads a
  prompt 14% (512 tokens) and 12% (8K) faster than llama.cpp on the same card.
- Two P100 cards (PCIe, 200 W) hold the full 262,144-token context of the 27B, with 8.6 GB free on each card. Kindi reads a prompt of 262,016 tokens at 67.6 tokens/s and writes 15.8 tokens/s at that depth. Two cards also run the 33B.
- Speculative decoding is off on the P100. On this card, a verify pass over several tokens costs about as much as the
  same number of single steps, so a draft cannot save time.
- `kindi verify` passes on one P100 for the 2B, 4B and 27B (token-exact), and on two P100 cards for the 33B.
- The numbers come from two rented machines (SXM2 with NVLink, and PCIe). `docs/dev/bench-0.4.0/p100.md` has the
  conditions of each row.
- `KINDI_CHUNK_Q8` stays off on the P100, and setting it to 1 does not turn it on. The int8 prompt path uses the
  `dp4a` instruction, which starts at sm_61. The fp16 prompt path above replaces it on sm_60.
- A user report (Kindi 0.3.0, one P100-PCIE-16GB at 125 W): the 9B fitted 426,752 tokens of context and wrote
  41.3 tokens/s at that context; two 9B servers on one card gave 65.8 tokens/s in total (1.64 times one server).
  Report: scuderiapk (GitHub), issue #22.

## Tesla P40, 24 GB (Pascal, sm_61): user report

| item | value |
|---|---|
| models | Bonsai 2.5 27B and Bonsai 2 27B (Kindi 0.8.1 container, exact head, `KINDI_TC=1`, K/V q8_0, 65,536-token context) |
| card and computer | Tesla P40 24 GB (PCIe), driver 580.196.07, Linux x86-64, rootless Podman; another program held about 7.3 GB of the card |
| generation, `kindi bench`, one slot | 31.9 tokens/s at position 100, 29.9 at 8K, 26.2 at 24K, 19.5 at 65.5K (both models) |
| generation, `kindi bench`, `KINDI_SLOTS=2` | 31.9 tokens/s at position 100, 29.6 at 8K, 25.5 at 24K, 18.8 at 65.5K |
| prompt reading, `kindi bench` | 33.1 tokens/s (both models) |
| agent test, kindi-bench 0.1.1, 65 tasks, think, one seed | Bonsai 2.5 27B 65 of 65; Bonsai 2 27B 63 of 65 |

- `kindi verify` passed on the Bonsai 2.5 pack (4 of 4, token-exact).
- The two models gave the same speeds within 0.1 tokens/s.
- With the server running, `kindi bench` stopped with "not enough GPU memory": the bench loads its own engine. Stop
  the server before you run `kindi bench`.
- Report: Immac (GitHub), issue #92, December 2, 2026. We did not measure this card ourselves.

## Tesla V100, 16 GB (Volta, sm_70): user report

| item | value |
|---|---|
| model | 27B (Kindi 0.6.0, exact head, context 65,536) |
| card | Tesla V100-PCIE-16GB at 120 W, driver 550.163.01, in a desktop board |
| generation, 27B | 48.2 tokens/s at 10K tokens of context, 43.6 at 20K, 39.9 at 30K, 35.0 at 40K, 32.4 at 50K |
| prompt reading, 27B (new tokens) | about 228 tokens/s for a 44,285-token prompt, 187 for a 61,483-token prompt |

- The card held the 27B with a 65,536-token context; about 8.3 GB of its memory was in use.
- With prompts near 60K tokens, the container ran out of host memory and restarted; the card memory did not. Give the
  container more memory (`--memory`) for long prompts.
- Report: JugglerMaster (GitHub), issue #35. We did not measure this card ourselves.

## Tesla V100S, 32 GB (Volta, sm_70): user report

| item | value |
|---|---|
| models | 2B, 27B (Kindi 0.3.0, the stock Docker image, `KINDI_BLOCKING_SYNC=0`, exact head, context 24,576) |
| generation, 27B | 58.5 tokens/s at a short context, 52.0 at 16K, 48.2 at 24K; 56.6 over 512-token replies |
| prompt reading, 27B | 282 tokens/s on a 1,732-token prompt |
| generation, 2B | about 160 to 170 tokens/s at all depths to 16K |

- `kindi verify` passed. The card was capped at 185 W (its default is 250 W).
- Report: vntgeai (GitHub), issue #25. We did not measure this card ourselves. Our own Volta measurements are in the
  next section.

## Tesla V100, 32 GB (Volta, sm_70)

Measured on a 2x V100 32 GB test machine (SXM2, 300 W, NVIDIA 580 driver), Kindi 0.7.0-rc with CUDA 12.4 and
CuPy 13.6. llama.cpp: build 900f01b, the same cards, the same GGUF file and the same prompt lengths (`llama-bench -ngl 99`).

| item | value |
|---|---|
| `kindi verify` | 2B: passed (1 card). 27B: passed on 1 card and on 2 cards. 33B: passed on 1 card and on 2 cards (8 of 11 prompts token-exact, 3 at a llama.cpp tie) |
| generation, 27B (1 card) | 56.4 tokens/s at position 100, 55.6 at 2K, 54.4 at 8K, 50.3 at 16K, 46.7 at 24K |
| generation, 33B (1 card) | 45.2 tokens/s at a short context, 44.6 at 2K, 40.3 at 8K, 36.3 at 16K |

Prompt reading of the 33B (AH-Nanbeige4.3-33B IQ3_XXS), tokens/s:

| prompt tokens | Kindi 0.7.0, 1 card | llama.cpp, 1 card | Kindi 0.7.0, 2 cards | llama.cpp, 2 cards |
|---:|---:|---:|---:|---:|
| 512 | 566 | 624 | 751 | 631 |
| 2,048 | 550 | 624 | 968 | 954 |
| 8,192 | 548 | 566 | 1,015 | 1,004 |
| 16,384 | 474 | 499 | 908 | 913 |

- Volta has fp16 tensor cores but no int8 tensor-core instructions. Before 0.7.0 the 33B read the prompt in check
  passes of 8 tokens on Volta: 144, 140, 123 and 106 tokens/s at these four lengths on one card. Kindi 0.7.0 has its
  own Volta prompt path (`KINDI_NB_VOLTA`, see [CONFIGURATION.md](CONFIGURATION.md)).
- The 33B's `kindi verify` failed on Volta before 0.7.0 (issue #25): the prompt "Once upon a time, ..." differed
  from llama.cpp at token 27, where llama.cpp's top two tokens are 0.0839 apart. The check passes add the products
  in a different order than a whole-prompt pass, and at such a close margin the order decides. The new prompt path
  gives the same matrix products, bit for bit, as the sm_80 and later cards, and the prompt now ends at a llama.cpp
  tie, as on those cards.
- The 2B is too small to split over two cards.

## Quadro M5000, 8 GB (Maxwell, sm_52): user report

| item | value |
|---|---|
| models | 2B, 4B, 9B, 27B, Nemotron (Kindi 0.4.0, the packs of a K4000 reused without conversion) |
| generation | 2B 139, 4B 72, 9B 50, 27B 17.8 tokens/s at 512 tokens |
| prompt reading | 2B 695, 4B 264, 9B 142, 27B 39.0 tokens/s at 512 tokens |
| context | Nemotron at its full 131,072 tokens; the 27B at 24K to 28K |

- `kindi verify` passed on the 2B, 4B, 9B and 27B.
- With the NVIDIA 580 driver, blocking sync cost 5 to 15% of the write speed (2B: 117 instead of 137 tokens/s). The
  470 driver did not show this. Since 0.7.0 it is off by default on 580+ drivers.
- The 580 driver also uses 29 MiB more card memory, so the 27B at 28,672 tokens was fitted down to 27,904.
- Report: rojecas (GitHub), issue #30. Installers before 0.6.0 showed this card as sm_50 on the 470 driver; it is
  sm_52.

## GeForce GTX 1650 SUPER, 4 GB (Turing, sm_75): user report

| item | value |
|---|---|
| models | 2B, 4B, 9B (Kindi 0.3.0, a local Docker image, CUDA 10.2, driver 565.57.01, exact head, context 24,576) |
| generation at 100 tokens | 2B 119.7, 4B 67.6, 9B 54.2 tokens/s |
| generation at 16K | 2B 115.0, 4B 53.4, 9B 45.7 tokens/s |
| prompt reading (`kindi bench`, one-token feeds) | 2B 143.1, 4B 76.5, 9B 61.6 tokens/s |
| context (asked for 131,072, 96 MB reserve) | 2B 131,072; 4B 58,112; 9B 19,200 |

- `kindi verify` passed on the 2B, 4B and 9B. CUDA showed 3,716 MiB, and the desktop ran on the card.
- `kindi models` showed the 9B as too large for the card, but it loaded and passed at the smaller context.
- Report: kidkal (GitHub), pull request #24. We did not measure this card ourselves.

## GeForce RTX 4060 Ti, 16 GB (Ada, sm_89, modified card): user report

| item | value |
|---|---|
| card | RTX 4060 Ti 16 GB with a third-party unlock module loaded (a modified card, not a stock one), power cap 140 W, in a virtual machine with 4 CPUs |
| models | Bonsai 2B, 4B, 9B and 27B (PTQ1_0), Nemotron 3.5 Bolt E4B (Kindi 0.4.0, context 24,576, exact head) |
| prompt reading, 2,048-token prompt | 2B 2,620.8, 4B 1,031.6, 9B 626.2, 27B 425.0, Nemotron E4B 2,838.7 tokens/s |
| generation after a 2,048-token prompt (128 tokens) | 2B 176.0, 4B 119.0, 9B 85.3, 27B 34.7, Nemotron E4B 76.6 tokens/s |

- `kindi verify` passed on the 2B, 4B, 9B and 27B with the default settings.
- Report: PlagaMedicum (GitHub), issue #29. We did not measure this card ourselves.

## NVIDIA CMP 170HX, 40 GB (GA100, sm_80)

The CMP 170HX is a GA100 mining card. The boards that we measured have 40 GB of HBM2e (device id 0x2082, VBIOS
92.00.6D.00.0A), PCIe gen4 x16 and no limit on the FP32 FMA rate. Other CMP 170HX boards have 8 GB and a slower PCIe
link. We did not test the 8 GB board. Check `nvidia-smi` before you buy one. Measured bandwidth: 1,821 GB/s (read).

| item | value |
|---|---|
| models | 2B, 4B, 9B, 27B (one or two cards), AH-Nanbeige4.3-33B IQ3_XXS (one or two cards) |
| variables | `KINDI_TC=1`, `KINDI_FD=1`, `KINDI_ATT_TC=1`, `KINDI_TC_TMAX=4` (plus `KINDI_TP=1` for the 2B, 4B and 9B; `KINDI_CARDS=2` for two cards) |
| generation, 27B, one card | 113.4 tokens/s at 512 tokens, 110.1 at 8K, 92.9 at 32K, 77.2 at 64K (llama.cpp: 106.1, 96.3, 74.1, 56.1) |
| generation, 27B, two cards | 121.2 at 512 tokens, 118.8 at 8K, 107.8 at 32K, 93.4 at 64K (llama.cpp: 107.3, 97.8, 76.1, 58.2) |
| generation, 33B, one card | 59.7 at 512 tokens, 55.5 at 8K, 42.0 at 32K, 32.6 at 64K (llama.cpp: 48.5, 45.9, 40.0, 34.3) |
| generation, 33B, two cards | 64.0 at 512 tokens, 59.1 at 8K, 45.0 at 32K, 35.3 at 64K (llama.cpp: 53.1, 50.2, 43.2, 37.0) |
| prompt reading, 27B, one card | 1,785 tokens/s at 512 tokens, 1,607 at 8K (llama.cpp: 1,398 and 1,381) |

- On sm_80 cards with 20 GB or more, the decode products use the b2 weight copy. On this card the five-trit decode,
  not the memory, limited the products.
- `kindi verify` passes on one and two cards for the 27B and the 33B. On two cards, the 27B ends one prompt at a
  llama.cpp tie (gap 0.0064 nats).

## Two Tesla K80 GPUs, 12 GB each (Kepler, sm_37): user report

| item | value |
|---|---|
| model | Bonsai 2.5 27B on two GPUs (Kindi 0.8.1 container, exact head, K/V q8_0, 65,536-token context) |
| card and computer | Tesla K80 GPUs, 12 GB each, driver 470.256.02 (CUDA 11.4), each GPU capped at 100 W; about 14 GB of host RAM free |
| generation, `kindi bench`, median of three runs | 8.0 tokens/s at position 100, 7.8 at 2K, 6.8 at 24K, 6.0 at 65.5K |
| prompt reading, `kindi bench`, median of three runs | 9.2 tokens/s |

- `kindi verify` passed (4 of 4, token-exact, 8.3 tokens/s over the run).
- 6,728 MiB of each GPU stayed free at the 65,536-token context.
- Kindi 0.7.2 gave the same speeds within the spread between runs.
- Kindi uses each GPU of a K80 board as one card (`kindi cards` lists both). The K80 needs the NVIDIA 470 driver and,
  as a passively cooled server card, the airflow of a server chassis.
- Report: ggeorgovassilis (GitHub), issue #82, December 2, 2026. We did not measure this card ourselves.

## Cards that nobody has run yet: Tesla M10, Quadro P400, P106-100, Tesla T4

Users asked about these four cards. We have no measurements and no user report for them, so this section has no
speeds. The models in the table are what the installer offers on each card. It decides from the compute capability
and the memory, with the same rules as for the tested cards of the same family. Nothing here has been run.

| card | chip, compute capability | memory | the installer offers | notes |
|---|---|---|---|---|
| Tesla M10 | 4 x GM107, sm_50 (Maxwell) | 4 GPUs of 8 GB on one board | 9B, Nemotron Bolt E4B, 4B, 2B on each GPU | Same class as the tested Quadro K1200 and M5000. The four GPUs are four cards for Kindi. The M10 is a virtual-desktop card with low memory bandwidth per GPU, so expect low write speed |
| Quadro P400 | GP107, sm_61 (Pascal) | 2 GB | 4B, 2B | Uses the Pascal dp4a paths like the tested GTX 1080. 2 GB is enough for the 4B at a short context only |
| P106-100 | GP106, sm_61 (Pascal) | 6 GB | 9B, Nemotron Bolt E4B, 4B, 2B | A mining card with no display output. It shows in `nvidia-smi` as `P106-100`. Same chip class as the GTX 1060 |
| Tesla T4 | TU104, sm_75 (Turing) | 16 GB | 27B, Nemotron Lightning 30B, Nemotron Bolt E4B, 9B, 4B, 2B | Same class as the tested RTX 2060 (sm_75). Without tensor-core speculative decoding (that starts at sm_80). A 70 W card |

The installer prints one "will it work" line for each card before it downloads anything (`kindi cards` prints the
same line). A card that is not in the tested list is marked "untested". After the install, run `kindi verify`: it
checks the output against the reference. If you run one of these cards, tell us the numbers of `kindi bench`; we add
reports with the name of the person and the date, as for the other user reports on this page.

## GeForce RTX 20, 30, 40 and 50 series

Kindi 0.4.0 supports all four series. The tensor-core path and speculative decoding use cards of compute capability
8.0 and later (RTX 30, 40 and 50). The RTX 20 series (Turing, sm_75) uses the default engine.

| card | what we measured |
|---|---|
| RTX 3080 (190 W) | 27B with DSpine: 115.5 tokens/s at 32K ([DSPINE.md](DSPINE.md)). The same output as without the drafter. Against llama.cpp: see [BENCHMARKS.md](BENCHMARKS.md) |
| RTX 3060 12 GB | 27B with the 2B draft model: 60.6 tokens/s at 512 tokens, 73.5 at 8K, 66.7 at 24K |
| other RTX 20, 40 and 50 cards | supported; `kindi verify` passes. We give no speed numbers |

## AH-Nanbeige4.3-33B IQ3_XXS

| item | value |
|---|---|
| model | AH-Nanbeige4.3-33B IQ3_XXS (our IQ3_XXS quantization of Nanbeige4.3-33B, made with bartowski's imatrix): AH-Nanbeige4.3-33B-IQ3_XXS.gguf (`kindi use nanbeige-33b`); model card: https://huggingface.co/ahtx/AH-Nanbeige4.3-33B-IQ3_XXS-GGUF |
| cards | one card with 16 GB or more (for example an RTX 3090), or several cards with about 17 GB in total (measured: 2x RTX 3080, 2x Tesla P100); a Quadro K6000 with layers in host memory |
| variables | `KINDI_CTX=16384`, `KINDI_REPEAT_STOP=1`, `CUDA_VISIBLE_DEVICES=<the two cards>` |
| docker | `--memory 10g` |
| generation | 2x RTX 3080 (190 W): 45.5 tokens/s at a short context, 44.3 at 2K, 40.7 at 8K, 37.0 at 16K |
| generation | 2x Tesla P100: 21.0 tokens/s at 512 tokens, 19.6 at 8K. Quadro K6000: 3.56 tokens/s at 8K |
| prompt reading | 1,047 tokens/s at 512 tokens, 1,209 at 16K (2x RTX 3080) |

It is a strong model for coding work, and it can do even better on a slightly faster GPU.

The backend puts the layers in order on the cards. Only the hidden state goes between the cards, so PCIe x1 is
sufficient. The GGUF file has no MTP head. Prompt lookup is on by default: when the model copies or edits text, it
writes about 2 times as fast (91.6 against 45.1 tokens/s on two RTX 3080 cards at 8K).

On one Quadro K6000 (12 GB), 13 layers stay in host memory (at a context of 8,448 tokens). The card copies them in
while it computes, and the CPU computes 55% of the FFN rows of each host layer. Kindi writes 3.9 tokens/s at 480
tokens and 3.56 at 8,160 tokens, and llama.cpp (the same card, 10 layers on the CPU) writes 2.19 and 1.52.

An agent tool such as opencode can use the 27B and the 33B together, because both run on Kindi's OpenAI-compatible
server. Use the 27B for fast steps and the 33B for harder coding steps.

## Nemotron 3.5 Lightning 30B-A3B (ternary)

| item | value |
|---|---|
| model | Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf (`kindi use lightning-30b`): Nota AI's ternary version of NVIDIA Nemotron 3.5 Lightning 30B-A3B, as GGUF by boro64; model card: https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF |
| licence | the weights are not part of Kindi; their licence is OpenMDW 1.1 (https://openmdw.ai/license/1-1/) |
| cards | one card with 10 GB or more holds the full model. On cards with 6 GB or 8 GB, the least used experts stay in host memory |
| variables | `KINDI_CTX` (0: the largest context that fits; 60,416 positions on an RTX 3080 10 GB) |
| RTX 3080 (190 W) | write: 310 tokens/s at 512 tokens, 299 at 8K, 277 at 32K. Read: 4,260 tokens/s at 512, 3,780 at 32K |
| RTX 3090 (220 W) | write: 341 tokens/s at 512 tokens, 326 at 8K, 295 at 32K. Read: 4,790 tokens/s at 512, 4,010 at 32K |
| RTX 2060 12 GB | write: 164 tokens/s at 512 tokens, 155 at 8K, 135 at 32K. Read: 1,950 tokens/s at 512, 1,730 at 32K |
| RTX 2060, 6 GB held back | 60 of 128 experts per layer on the card. Write after a text prompt: 53 tokens/s at 512 tokens, 57 at 32K. Read: 1,415 tokens/s |
| GTX 1080 8 GB | 95 of 128 experts per layer on the card. Write after a text prompt: 75 tokens/s at 512 tokens, 89 at 8K, 74 at 32K. Read: 745 tokens/s at 512, 536 at 32K |
| Tesla P100 16 GB | write: 155 tokens/s at 512 tokens, 145 at 8K, 118 at 32K. Read: 654 tokens/s at 512, 605 at 32K |
| Quadro K6000 | write: 61.9 tokens/s at 512 tokens, 48.3 at 8K, 32.8 at 32K. Read: 206 tokens/s at 512, 192 at 8K |

The model has 52 layers: Mamba-2 layers, mixture-of-experts layers (128 experts, 6 for each token) and attention
layers. The engine reads the weights from the GGUF file. `kindi convert` writes only a small manifest. The
products use int8 activations in runs of 32, as llama.cpp does. `kindi verify` compares the output with llama.cpp.
Where the output is different, verify shows that llama.cpp's top two tokens were almost equal there.

Prompt reuse: the Mamba state cannot go back to an earlier position. So the server keeps a copy of the state at
the start of the last assistant turn of each prompt. The next turn of the same chat starts from that copy.

The Nemotron 3.5 Lightning backend was started by the work of slavalevski-tech
([github.com/slavalevski-tech/kindi](https://github.com/slavalevski-tech/kindi)). slavalevski-tech first ran this model on Kindi
and shared that backend under the Kindi CLA 1.1. The Kindi code is a new implementation. Thank you.

Tool calls use the XML form of the chat template. After a tool result, the model often calls the same tool again.
llama.cpp does the same with the same file. This is the behaviour of the model.

## AMD Radeon 780M (RDNA3, gfx1103)

The Radeon 780M is the graphics unit of the Ryzen 7 7840HS and Ryzen 9 7940HS. It has no memory of its own and uses the
memory of the computer (32 GB or more for the 27B). Kindi runs it through ROCm, in the `kindi-rocm` image, with the kernel
option `amdgpu.cwsr_enable=0`. [AMD.md](AMD.md) gives the settings.

| item | value |
|---|---|
| model | Ternary-Bonsai-2-27B, Nemotron or the 2B |
| generation | 10.6 tokens/s at 512 tokens (27B) |
| prompt reading | 103.7 tokens/s at 512 tokens (27B) |

## AMD Radeon 840M (RDNA 3.5, gfx1152)

The Radeon 840M is the graphics unit of the Ryzen AI 5 340. It has 4 compute units and uses the memory of the computer.
ROCm runs it natively (no `HSA_OVERRIDE_GFX_VERSION`). We measured it in a container with 2 GB of host memory: Kindi
loads the 27B there, because it copies the weights to the card one tensor at a time.

| item | value |
|---|---|
| model | Ternary-Bonsai-2 2B, 4B, 9B or 27B |
| generation | 104.7 (2B), 49.1 (4B), 25.5 (9B), 7.90 (27B) tokens/s at 512 tokens |
| prompt reading | 265 (2B), 105 (4B), 56 (9B), 30.2 (27B) tokens/s at 512 tokens |

The installer builds the `kindi-rocm7` image (ROCm 7, HIP 7.16) for the 840M.

## AMD Radeon 8060S (Strix Halo, RDNA 3.5, gfx1151)

The Radeon 8060S is the graphics unit of the Ryzen AI MAX+ 395. It has 40 compute units and uses the memory of the
computer (256-bit LPDDR5X, measured read 240 GB/s). ROCm runs it natively. The installer builds the `kindi-rocm7`
image for it.

| item | value |
|---|---|
| model | Ternary-Bonsai-2 2B, 4B, 9B or 27B |
| generation | 260.0 (2B), 143.2 (4B), 88.8 (9B), 30.59 (27B) tokens/s at 512 tokens (llama.cpp: 236.1, 128.6, 86.0, 28.31) |
| prompt reading | 3,985 (2B), 1,952 (4B), 1,174 (9B), 375 (27B) tokens/s at 512 tokens (llama.cpp: 3,153, 1,642, 746, 301) |

- Kindi writes and reads faster than llama.cpp for all four models, at 512 and 8K tokens.
- All four models use the plan engine. Kindi waits for the unit in a loop (`KINDI_BLOCKING_SYNC=1` keeps the blocking
  wait).
- The AH-Nanbeige4.3-33B backend of Kindi needs CUDA. It does not run on AMD graphics.

## CPU (x86-64 with AVX2)

| item | value |
|---|---|
| models | 2B, 4B or 9B |
| variables | `KINDI_DEVICE=cpu`, `OMP_NUM_THREADS=<cores of one socket>`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores` |

- The CPU engine needs gcc with OpenMP. It builds `libkcpu.so` at the first start (`KINDI_CPU_CACHE`).
- The output is token-exact with llama.cpp.
