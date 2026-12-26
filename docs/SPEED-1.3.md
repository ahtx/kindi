# Kindi 1.3 measurements

Every comparison uses the same card, the same model file and the same context for Kindi and llama.cpp, one request
at a time. Kindi ran with the 1.3 defaults (fast mode) unless a row says otherwise. Read = prompt reading, write =
generation, both in tokens per second. The letters after the cards name the test systems in the
[README](../README.md#earlier-measurements).

## Qwen4-35B-A3B-TableFree on an RTX 3090 24 GB [L]

File: wolledotai Qwen4-35B-A3B-TableFree Q3_K_XL (revision eb9b58eb). The card ran at a 180 W power limit. Context
20,480 tokens. llama.cpp build 9aeaa88 held the whole model on the card. Eight chats of 200 tokens each, greedy,
thinking off.

| Engine | Read 2,048 | Read 8,192 | Write |
|---|---:|---:|---:|
| Kindi 1.3 (built-in drafting on, `KINDI_MTP_BUILTIN=1`) | **2,729** | **2,633** | **93.3** |
| llama.cpp | 1,637 | 1,770 | 77.4 |

With built-in drafting, the text was the same as without drafting in 8 of 8 chats. The highest card temperature was
61 C.

## Adaptive expert cache: Qwen4-35B-A3B on an RTX 3060 12 GB [A]

File: ggml-org Qwen4-35B-A3B Q4_K_M. The card holds 23% of the experts; the other experts stay in RAM. Seven
prompts: three prose prompts, three code prompts and one agent turn with a 5,700-token prompt. The write speed is
weighted 3:3:1 over the three kinds.

| Card cache | Write | Compared with a fixed set of experts |
|---|---:|---:|
| Kindi 1.3 adaptive cache (the default) | **48.6** | **+10.0%** |
| Kindi 1.2 adaptive cache | 46.0 | +4.3% |
| Fixed set of experts on the card | 44.1 | 0 |

By kind of prompt, the 1.3 adaptive cache writes 12% to 19% faster on prose, 4% to 11% faster on code and 3.8%
faster on the agent turn than the fixed set. In the exact mode (`KINDI_FAST=0`), the tokens are the same with and
without the adaptive cache on all seven prompts.

## 4-bit attention cache: dense models

The 4-bit cache (`KINDI_KVQ=4`) applies to the dense engine on NVIDIA cards. In fast mode, Kindi uses it by itself
when the fp16 cache does not fit the context.

Largest context that fits, GeForce GTX 1080 8 GB [D], Qwen3 8B Q4_K_M:

| Attention cache | Largest context |
|---|---:|
| fp16 | 16,384 |
| 4-bit (`KINDI_KVQ=4`) | **49,152** |

With the 4-bit cache, the GTX 1080 holds the full 40,960-token training context of Qwen3 8B.

Speed on the GTX 1080 [D], Qwen3 8B Q4_K_M:

| Attention cache | Read 1,024 | Read 4,096 | Write after 1,024 | Write after 4,096 |
|---|---:|---:|---:|---:|
| fp16 | 249.2 | 222.7 | 34.2 | 31.5 |
| 4-bit | 239.8 | 212.7 | 33.8 | 31.3 |

Speed on an RTX 3080 10 GB [C], Qwen3 8B Q4_K_M (read / write):

| Prompt length | fp16 | 4-bit |
|---|---:|---:|
| 4,096 | 4,184 / 115.0 | 4,049 / 113.9 |
| 16,384 | 3,289 / 90.0 | 3,176 / 94.7 |
| 32,768 | does not fit | 2,456 / 76.9 |

Quality on the RTX 3080, Qwen3 8B: with the 4-bit cache, the next token is the same as with the fp16 cache at 98.0%
of the positions at depths of 8,192 and 16,000 tokens. A passkey hidden at 10%, 50% and 90% of the prompt is found 3
of 3 times at 16,384 and at 32,768 tokens. On a coding-agent benchmark (65 tasks, 3 runs each), the 4-bit cache passed
61.0% of the runs and the fp16 cache 64.1%. For this reason, Kindi uses the 4-bit cache by itself only when the fp16
cache does not fit.

## Image input: RTX 3080 10 GB [C]

A 60-question image test: 12 questions each on chart reading, colour and position, counting, reading text, and
locating items in a user interface. Every image of the test was made for Kindi. The table gives the correct answers
as raw / tie-adjusted, with the same Q8_0 model file, the same F16 vision tower file (mmproj) and the same card for
both engines.

| Model | Kindi 1.3 | llama.cpp |
|---|---:|---:|
| Qwen3.5-0.8B (Q8_0) | **54 / 55** | 49-50 / 51 |
| Qwen3.5-2B (Q8_0) | **51 / 54** | 50 / 50 |

Ternary Bonsai 2B (PTQ1_0) with its Q8_0 vision tower file answers 50 of the 60 questions on the RTX 3080 and 53 on
the CPU engine (256-token image budget). For text-only prompts, Bonsai 2B on the card writes the same text with the
vision tower loaded as without it.

Image input runs on Linux, WSL and Docker. The Windows ZIP of 1.3 is text-only. See [IMAGES.md](IMAGES.md).
