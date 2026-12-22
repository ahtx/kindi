# Arc A770: Kindi `kindi arc` (OpenCL) vs llama.cpp Vulkan (2026-12-22)

Host: Windows 10, i7-8086K, 32 GiB RAM, Intel Arc A770 16 GB, graphics
driver `32.0.101.9261`, OpenCL 3.0, CPython 3.13. Kindi: branch
`arc/a770-bonsai-27b` (stacked on `arc/a770-bonsai-2b`) on 1.2.1
(`22c143f1`). Both packs use the 4-trit PTQ1_0 layout and their manifest
selects the A770 OpenCL engine (`backend: kindi_arc_a770`). No prebuilt
kernels and no ocloc step are involved: the installed Intel OpenCL
driver compiles the kernels at engine load.

| model | source GGUF | SHA-256 | pack provenance |
|---|---|---|---|
| Ternary Bonsai 2 2B | `Ternary-Bonsai-2-2B-PTQ1_0.gguf` | `36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa` | fresh `python -m kindi arc pack`, 506 MB in 22 s ([`pack-2b.log`](pack-2b.log)) |
| Ternary Bonsai 2.5 27B | `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` | `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` | existing 4-trit pack of the same file (10 files, 7.25 GB), manifest marked `backend: kindi_arc_a770` |

The 27B pack was not re-converted in this session: the host had about
4.1 GB free and a fresh pack needs 7.25 GB next to the 6 GB GGUF. The
same upstream `convert.convert` writer produced it, and `kindi verify`
checked all 10 pack files by size and SHA-256. The fresh
`kindi arc pack` path is logged for 2B and accepts both source SHA-256
values through the same gate.

llama.cpp: PrismML-Eng/llama.cpp `prism-b12387-38ae4ab` (`build:
38ae4abd3 (12387)`), Vulkan backend, `llama-bench` on `Vulkan0`
(Intel Arc A770), `-ngl 99 -t 12`, same PTQ1_0 GGUF files. The official
llama.cpp b13065 and the local SYCL build reject GGUF type 143
(PTQ1_0); the Prism Vulkan release runs the same files on the same card.

## Kindi verification (Bonsai 2 2B)

Command: `KINDI_PACK=<pack> python -m kindi verify` (exact head, full
logits, f16 K/V, device attention, 3,072-token context).

| check | result |
|---|---|
| pack files | 9 checked (size and sha256) |
| short prompts | 4/4 passed, 40/40 tokens each |
| 3,014-token prompt | 32/32 tokens |
| overall | `ALL PASS: token-exact with llama.cpp` |
| verify average | 174.1 tokens/s over the run |

The verify average covers prompt and generated tokens over the whole run
and is not a decode-speed claim. Raw log: [`verify-2b.log`](verify-2b.log).

## Served speed (Kindi, Bonsai 2 2B)

Method: `kindi serve` on loopback HTTP, one server process per cell,
three requests per cell, greedy (`temperature` 0, `top_p` 1, `top_k` 0),
`max_tokens` 32. `server_bench.py` trims the prompt to exactly 512 or
2,048 prompt tokens using dry-run token counts. Run 1 is cold (fresh
state directory); runs 2 and 3 reuse the prompt cache.

| prompt tokens | cold TTFT s | warm TTFT s (runs 2-3) | median decode tok/s | per-run decode tok/s | reply SHA-256 |
|---:|---:|---|---:|---|---|
| 512 | **2.93** | 0.11, 0.11 | **149.04** | 149.04, 148.22, 149.66 | `f74fe175...fefca0` |
| 2,048 | **11.68** | 0.18, 0.13 | **144.44** | 145.79, 143.74, 144.44 | `6ec2e051...38eae6` |

All three runs of each cell returned the same reply (one content SHA-256
per cell), including the cold run and the prompt-cache-resumed runs.
Raw JSON: [`server-2b-512.json`](server-2b-512.json),
[`server-2b-2048.json`](server-2b-2048.json). Server logs:
[`server-2b-512.log`](server-2b-512.log),
[`server-2b-2048.log`](server-2b-2048.log).

## Kindi verification (Bonsai 2.5 27B)

The same `kindi verify` command with the 27B pack: exact head, full
logits, f16 K/V, device attention, 1,024-token context.

| check | result |
|---|---|
| pack files | 10 checked (size and sha256) |
| short prompts | 4/4 passed (40/40, 3/3, 40/40, 40/40 tokens) |
| overall | `ALL PASS: token-exact with llama.cpp` |
| verify average | 27.3 tokens/s over the run |

Raw log: [`verify-27b.log`](verify-27b.log). The 27B reference has four
short prompts and no 3,014-token row.

## Served speed (Kindi, Bonsai 2.5 27B)

Same method as 2B: one server process per cell, fresh state directory
for run 1, three requests per cell, greedy, `max_tokens` 32, 4,096-token
context for the 512-token cell and 8,192-token context for the 2,048-token
cell.

| prompt tokens | cold TTFT s | warm TTFT s (runs 2-3) | median decode tok/s | per-run decode tok/s | reply SHA-256 |
|---:|---:|---|---:|---|---|
| 512 | **18.16** | 0.60, 0.64 | **28.75** | 28.77, 28.75, 28.74 | `19238869...f277a40` |
| 2,048 | **72.10** | 1.04, 0.76 | **28.04** | 28.07, 27.98, 28.04 | `89537ceb...d6ab47` |

All three runs of each cell returned the same reply. Raw JSON:
[`server-27b-512.json`](server-27b-512.json),
[`server-27b-2048.json`](server-27b-2048.json). Server logs:
[`server-27b-512.log`](server-27b-512.log),
[`server-27b-2048.log`](server-27b-2048.log).

## Same-card llama.cpp comparison (Bonsai 2 2B PTQ1_0)

`llama-bench` rows (median ± standard deviation over the listed reps):

| test | reps | llama.cpp Vulkan tok/s |
|---|---:|---:|
| `tg32` (decode, standalone) | 5 | 115.23 ± 1.36 |
| `pp512` (prompt processing only) | 3 | 1,401.45 ± 5.43 |
| `pp2048` (prompt processing only) | 3 | 1,346.70 ± 0.97 |

Raw log: [`llamacpp-2b.log`](llamacpp-2b.log). The log also keeps the
combined `-p 512 -n 32` and `-p 2048 -n 32` rows; those reported a lower
decode (79.15 ± 9.00 and 79.78 ± 15.79 tok/s), so the comparison uses the
standalone `tg32` row.

| measurement | Kindi A770 | llama.cpp Vulkan A770 | ratio |
|---|---:|---:|---:|
| 2B decode | 144.44-149.04 tok/s | 115.23 ± 1.36 tok/s | Kindi 1.25-1.29x |
| 512-token prompt | 2.93 s cold TTFT (175 tok/s) | 0.365 s (1,401.45 tok/s) | llama.cpp 8.0x |
| 2,048-token prompt | 11.68 s cold TTFT (175 tok/s) | 1.52 s (1,346.70 tok/s) | llama.cpp 7.7x |

## Same-card llama.cpp comparison (Bonsai 2.5 27B PTQ1_0)

`llama-bench` rows for the 27B file:

| test | reps | llama.cpp Vulkan tok/s |
|---|---:|---:|
| `tg32` (decode, standalone) | 3 | 21.71 ± 0.79 |
| `pp512` (prompt processing only) | 2 | 84.65 ± 0.02 |
| `pp2048` (prompt processing only) | 1 | 83.76 ± 0.00 |

Raw log: [`llamacpp-27b.log`](llamacpp-27b.log). The 27B prompt rows have
only 1-2 repetitions, so treat their ratios as indicative rather than
tight.

| measurement | Kindi A770 | llama.cpp Vulkan A770 | ratio |
|---|---:|---:|---:|
| 27B decode | 28.04-28.75 tok/s | 21.71 ± 0.79 tok/s | Kindi 1.29-1.32x |
| 512-token prompt | 18.16 s cold TTFT (28.2 tok/s) | 6.05 s (84.65 tok/s) | llama.cpp 3.0x |
| 2,048-token prompt | 72.10 s cold TTFT (28.4 tok/s) | 24.45 s (83.76 tok/s) | llama.cpp 2.95x |

The comparisons are same card, same model and same source file and
quantization, but not a controlled harness: Kindi's cold TTFT includes
HTTP/chat-template work, cache checkpoints and the first generated token;
`llama-bench pp` measures prompt processing without generation. The
decode comparisons are the more direct ones: both measure tokens
generated after the prompt. These are the only A770 numbers measured for
this change.

## Reproduce

[`run.sh`](run.sh) loops over both models, regenerates the prompt,
converts each pack with `kindi arc pack`, runs `kindi verify`, starts one
server per cell and records both Kindi and (when `LLAMA_BENCH` points at
the Prism Vulkan `llama-bench` binary) the llama.cpp rows. It writes logs
with the home, temp and llama.cpp paths replaced by `<home>`, `<tmp>` and
`<prism>`. A fresh 27B conversion needs about 14 GB free (GGUF plus
4-trit pack); set `GGUF_2B` and `GGUF_27B` to use existing model files.
