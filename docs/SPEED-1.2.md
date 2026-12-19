# Kindi 1.2 measurements

Every comparison uses the same card, the same model file and the same context for Kindi and llama.cpp, one request
at a time. Kindi ran with the 1.2 defaults (fast mode) unless a row says otherwise. Read = prompt reading, write =
generation, both in tokens per second. The letters after the cards name the test systems in the
[README](../README.md#measured-speed).

## Qwen4-35B-A3B on RTX 30 cards

File: ggml-org Qwen4-35B-A3B Q4_K_M (3 parts). Context 16,384 tokens. llama.cpp b13171 built for the card,
`llama-server -m <file> -c 16384 -fa on` with its automatic fit. Kindi 1.2 development build, `kindi serve --ctx 16384`.

| Card | Engine | Read 512 | Read 4,096 | Read 16,384 | Write, short prompt | Write after 16,384 |
|---|---|---:|---:|---:|---:|---:|
| RTX 3090 24 GB, 350 W [I] | Kindi 1.2 | | | **4,338** | **127** | **122** |
| | llama.cpp | | | 3,800 | 123 | 116 |
| RTX 3060 12 GB, 170 W [J] | Kindi 1.2 | | | **1,559** | | |
| | llama.cpp | | | 331 | | |

On the RTX 3060, the experts that do not fit on the card stay in RAM for both engines.

The RTX 3060 write speed of Qwen4-35B-A3B is given in the 1.1.0 measurements (40 CPU threads for the experts).

Edit-style requests on an RTX 3090 (60 prompts, 256 tokens each): up to 1.2 times faster writing with drafting on by
default; the output is the same as without drafting on all 60 prompts. Chat and code requests write at the same speed
as without drafting.

## Qwen4-35B-A3B on the Quadro M4000 8 GB [A]

Card at its base clock (772 MHz) on every row, 120 W limit. The experts that do not fit on the card run on the two
Xeon E5-2673 v4 CPUs. File: Qwen4-35B-A3B Q4_K_M (3 parts). llama.cpp 5e2a182 built for sm_52, `llama-server -ngl 99
-fa on --n-cpu-moe 30 -t 20 -ub 512 -b 2048` (the fastest setting of a sweep); at 262,144 tokens with `-nkvo`, because
its attention cache does not fit on the card. Rows alternate between the engines.

| Measure | Context | Kindi 1.2 | llama.cpp |
|---|---:|---:|---:|
| Read, 4,096-token prompt | 20,480 | **170-174** | 68-70 |
| Read, 16,384-token prompt | 20,480 (llama.cpp 16,384) | **156** | 65 |
| Read, 256,044-token prompt | 262,144 | **62.6** | 25.2 |
| Write, short prompt | 20,480 | **18.2** | 14.0-14.2 |
| Write after a 4,096-token prompt | 20,480 | **15.9-16.4** | 13.3-13.7 |

At 262,144 tokens Kindi keeps the attention cache in RAM. The 256,044-token read took 4,087 s with Kindi and
10,150 s with llama.cpp.

Coding-agent benchmark (kbench 0.1.1 with the pi agent, context 16,384, the same sampling settings on both
engines, two runs each, alternating): the pass rate was on par with llama.cpp, and Kindi took about 25% less time per
task (62-66 s against 84-86 s).

## Qwen4-35B-A3B with experts on the disk

RTX 3090 24 GB, 4 GB of the card for experts, 10 GiB of RAM for the experts, WD SN850X NVMe SSD,
Qwen4-35B-A3B Q4_K_M, 512- and 8,192-token prompts. Write: 49.0 tokens/s with Kindi's RAM store, 30.7 tokens/s when
the experts are read from the page cache, 52.4 with every expert in RAM. Tokens and prompt logits are the same in
all three. With the shipped usage profile, a cold 10 GiB store writes 43.8 tokens/s (14.2 without a profile).

## Dense models on the RTX 3080 10 GB, 190 W [E]

Measured on the 1.2.0 release code. One card, the same file and context for both engines, server read and write,
greedy, 256 tokens written, median of 3, two alternating rounds; the table gives the better round of each engine.
Prompts of 512, 4,096 and 16,384 tokens at a context of 16,384 (Gemma 2 9B: 512, 4,096 and 8,192 at 8,192, the
training context; Phi-3 mini: 512 and 3,000 at 4,096). Files: Q4_K_M from Qwen (Qwen3 8B), ggml-org (Gemma 3 4B) and
bartowski (the others).

| Model | Kindi read | llama.cpp read | Kindi write | llama.cpp write |
|---|---|---|---|---|
| Qwen3 8B | 1,954 / 2,702 / 2,568 | 1,002 / 1,289 / 1,191 | 109.9 / 101.4 / 82.1 | 92.2 / 86.5 / 71.2 |
| Llama 3.1 8B | 1,712 / 2,681 / 2,667 | 1,187 / 1,425 / 1,302 | 120.4 / 111.6 / 90.1 | 96.4 / 90.9 / 75.9 |
| Qwen2.5 7B | 2,315 / 3,053 / 2,903 | 1,911 / 2,156 / 1,909 | 106.0 / 102.9 / 94.0 | 99.1 / 96.7 / 87.5 |
| Mistral 7B v0.3 | 2,016 / 2,803 / 2,668 | 1,176 / 1,413 / 1,284 | 127.8 / 118.4 / 93.4 | 110.2 / 103.2 / 84.0 |
| Gemma 2 9B | 1,535 / 1,447 / 1,205 | 357 / 348 / 560 | 76.9 / 68.9 / 65.1 | 68.2 / 61.3 / 57.5 |
| Gemma 3 4B | 3,491 / 4,009 / 4,032 | 688 / 1,891 / 2,861 | 161.1 / 156.8 / 147.9 | 109.2 / 106.2 / 101.6 |
| Phi-3 mini 4K | 3,043 / 4,505 | 543 / 699 | 196.7 / 156.9 | 160.2 / 127.2 |

Each model passes Kindi's logit check against llama.cpp at prompt lengths from 600 to 16,000 tokens (Gemma 2 9B: to
8,000; Phi-3 mini: to 4,000).

## DeepSeek-R1-Distill-Qwen-14B on two RTX 3080 10 GB cards, 190 W [E]

The same Q4_K_M file and the same two cards for both engines, context 16,384, server read and write, greedy, 256
tokens written, median of 3. Kindi splits the layers over the two cards (24 + 24).

| Prompt | Kindi read | llama.cpp read | Kindi write | llama.cpp write |
|---|---:|---:|---:|---:|
| 512 | **1,202** | 633 | **69.3** | 60.6 |
| 4,096 | **2,052** | 978 | **65.3** | 57.2 |
| 16,384 | **2,159** | 944 | **54.4** | 48.3 |

The first token agrees with llama.cpp's reference at all ten checked prompt lengths from 600 to 16,000 tokens.

## Qwen3 8B on the GeForce GTX 1080, 100 W [D]

Same Qwen3-8B Q4_K_M file. Kindi (CUDA 11.8 image, dense engine): 128 tokens written after a 16-token prompt, best of
3: **36.3** tokens/s. llama.cpp: `llama-bench -p 0 -n 128 -d 0 -r 3`: 28.4 tokens/s. Peak power 103 W.

## Vulkan engine

AMD Radeon 780M [K] (RADV), the same GGUF files for both engines; llama.cpp's Vulkan backend (Prism ML's fork, which
runs the ternary Bonsai files) with flash attention on.

| Model | Kindi read 512 / 4,096 | llama.cpp read 512 / 4,096 | Kindi write after 512 / 4,096 | llama.cpp write after 512 / 4,096 |
|---|---|---|---|---|
| Ternary Bonsai 2 2B | **1,581 / 1,389** | 908 / 881 | **128.4 / 87.5** | 85.7 / 70.9 |
| Ternary Bonsai 2 4B | **644 / 566** | 334 / 332 | **52.5 / 40.9** | 34.1 / 31.4 |
| Ternary Bonsai 2 9B | **355 / 332** | 190 / 186 | **32.8 / 29.8** | 24.3 / 23.0 |

Reference tokens: 2B 192 of 192 on the Radeon 780M, GTX 1080, RTX 3080 and Intel HD Graphics 630; 4B 190 of 192 (two
near-ties) on the Radeon 780M and GTX 1080; 9B 165 of 165 on the Radeon 780M. Prompt reading of the 2B at 512 tokens:
802 tokens/s on a GTX 1080 and 2,698 on an RTX 3080.
