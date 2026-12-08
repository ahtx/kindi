# Qwen4-35B-A3B on one Arc A770 with llama.cpp Vulkan: 25.4-26.2 tok/s generation

**Result (2026-12-08):** the local Unsloth `Qwen4-35B-A3B-UD-IQ4_NL` two-shard file runs on
one Intel Arc A770 with llama.cpp build **b13065** (`5bc3f57a4`, Vulkan backend). With 12
expert layers on the CPU and 28 on the card, two independent 64-token sessions measured
**25.43 ± 0.57** and **26.18 ± 0.52 tok/s** generation. Warm OpenAI requests measured
**25.95 and 26.20 tok/s** at 2,048 context, and a later server session measured
**20.36-21.89 tok/s** warm. The warm server range across sessions is **20.36-26.20 tok/s**.
This meets the 20-25 tok/s target for this model on this card.

Prefill is reported separately because it is **not** stable across sessions: the first
session measured **65.79 ± 2.32 tok/s at 512 tokens** and **70.30 tok/s at 2,048**, while a
second session measured **186.03 ± 9.67** and **199.80 tok/s**. The cause of the difference
was not isolated. The generation rows are the reproducible headline; the prefill range is
recorded rather than averaged.

This is an **external llama.cpp Vulkan path**, not Kindi's native Arc engine. Kindi's own
Qwen4 Arc reference is still the host-heavy path at about **1.3-1.4 tok/s** and is unchanged.
No `kindi serve`, `kindi` pack, catalog entry or support claim is added here.

## Hardware and model

| Part | Value |
|---|---|
| CPU | Intel Core i7-8086K (6 cores / 12 threads) |
| Card | Intel Arc A770 16 GB, driver 101.9175, `Vulkan0` (the UHD 630 is `Vulkan1` and is not used) |
| Runtime | llama.cpp b13065, commit `5bc3f57a4`, official Windows x64 Vulkan build |
| Model | `Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` + `...-00002-of-00002.gguf`, Unsloth IQ4_NL, 30.82 GiB, 56.38 B parameters |
| Server context | 2,048 tokens, one slot |
| Build asset | `llama-b13065-bin-win-vulkan-x64.zip`, SHA-256 `facb79388575c4ebec51f78b570627956d55ca35ad5d7e8ddb66b42c6b068321` |

The model has 40 trunk layers plus `blk.40`, the in-file MTP block. This llama.cpp path does
not run MTP: the server log warns that the `blk.40` tensors are unused. The 40 trunk layers
are what the numbers below measure.

## Placement that fits

The A770 cannot hold all 17.0 GiB of routed experts plus the dense tensors and the
10.7 GiB PLE table at 2K. The working split is:

```text
-dev Vulkan0 -ngl 99 -ncmoe 12
-ot per_layer_token_embd=CPU
-lm mmap -lzm on -fa on
```

`-ncmoe 12` keeps 12 layers' experts on the CPU and the other 28 on the A770. The PLE table
stays in host memory through the override, and `mmap`/`lzm on` let the file be read lazily.
`Vulkan0` is pinned because this host also exposes the integrated UHD 630.

`-ncmoe` is a cliff, not a smooth knob at this size. On the 16-token test, which is
startup-heavy and has a wide repeat spread:

| `-ncmoe` | 16-token generation |
|---:|---:|
| 11 | 7.82 tok/s |
| **12** | **15.22 ± 5.49 tok/s** |

`ncmoe 11` was about half the 16-token rate, so 12 is the fit boundary on this 16 GB card.
The cause of the 16-token spread was not isolated; the 64-token rows above are the stable
measurement.

## Results

All rows use the same two-shard file and the same flags above unless noted.

| Measurement | Tokens/s | Notes |
|---|---:|---|
| Generation, 64 tokens, session 1 | **25.43 ± 0.57** | `llama-bench`, `-p 0`, `-n 64`, 3 repetitions |
| Generation, 64 tokens, session 2 | **26.18 ± 0.52** | same command, a later process/session |
| Generation, 16 tokens | 15.22 ± 5.49 | `llama-bench`, `-n 16`, 3 repetitions; startup-heavy short run |
| Generation after a 2K prefill, session 1 | 25.76 | `llama-bench`, `-p 2048`, `-n 16` |
| Generation after a 2K prefill, session 2 | 25.68 | same shape, later session |
| Prefill, 512 tokens, session 1 | **65.79 ± 2.32** | `llama-bench`, `-p 512`, 3 repetitions |
| Prefill, 512 tokens, session 2 | **186.03 ± 9.67** | same command, later session; cause not isolated |
| Prefill, 2,048 tokens, session 1 | **70.30** | `llama-bench`, `-p 2048`, one repetition |
| Prefill, 2,048 tokens, session 2 | **199.80** | same shape, later session; cause not isolated |
| OpenAI request, first session, cold | 10.19 | cold prompt (6.34 s prompt processing), 24 completion tokens, 8.60 s wall |
| OpenAI request, first session, warm | **25.95 / 26.20** | 31 cached prompt tokens, 24 completion tokens, 1.016 / 1.008 s wall |
| OpenAI request, later session, cold | 20.53 | 1.23 s prompt processing, 2.35 s wall |
| OpenAI request, later session, warm | **21.89 / 20.36** | 31 cached prompt tokens, 1.20 / 1.27 s wall |
| CLI generation | 15.9 | one 16-token run; prompt 18.0 tok/s |

The warm server rows are the closest to normal use: the first request pays prompt processing,
and the next two reuse the 31-token prefix. The first server session generated at about 26
tok/s and the later session at about 20-22 tok/s; both ranges are recorded. The 24-token
replies were complete in about one second.

The two prefill sessions differ by roughly 2.7-2.9x. The evidence records both and does not
attribute the difference to a cause; the two sessions bound the observed behavior instead of
pretending it is a single stable rate.

## Correctness spot check

The same prompt through the CLI:

```text
The capital of France is
The capital of France is **Paris**.
```

Through the OpenAI-compatible server, all three requests returned HTTP 200 with:

```json
"The capital of France is Paris."
```

The response also contains the model's `reasoning_content`; the final content is the sentence
above. This is a spot check of one prompt, not a token-exact gate. It does show that the
placement and quantization load the model and produce the expected answer.

## Commands

Set `LLAMA_DIR` to the extracted `llama-b13065` directory and `QWEN4_GGUF` to the first
shard. The second shard is found from the `-00001-of-00002` name.

Stable generation and prefill measurement (session 1 and 2 used this command):

```bash
"$LLAMA_DIR/llama-bench.exe" -m "$QWEN4_GGUF" \
  -dev Vulkan0 -ngl 99 -ncmoe 12 \
  -ot "per_layer_token_embd=CPU" \
  -lm mmap -lzm on -fa on \
  -p 0,512 -n 64 -r 3
```

The 2K prefill row:

```bash
"$LLAMA_DIR/llama-bench.exe" -m "$QWEN4_GGUF" \
  -dev Vulkan0 -ngl 99 -ncmoe 12 \
  -ot "per_layer_token_embd=CPU" \
  -lm mmap -lzm on -fa on \
  -p 2048 -n 16 -r 1
```

The server used for the warm rows:

```bash
"$LLAMA_DIR/llama-server.exe" -m "$QWEN4_GGUF" \
  -dev Vulkan0 -ngl 99 -ncmoe 12 \
  -ot "per_layer_token_embd=CPU" \
  -lm mmap -lzm on -fa on \
  -c 2048 -np 1 --host 127.0.0.1 --port 8080 --no-webui
```

The exact request body is in [`request.json`](request.json). With `curl`:

```bash
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data @request.json
```

The first request is cold; repeat it to reproduce the cached-prompt rows. The raw responses
are in `server.jsonl`.

The CLI spot check:

```bash
"$LLAMA_DIR/llama-cli.exe" -m "$QWEN4_GGUF" \
  -dev Vulkan0 -ngl 99 -ncmoe 12 \
  -ot "per_layer_token_embd=CPU" \
  -lm mmap -lzm on -fa on -c 2048 -n 16 \
  -st --no-display-prompt -rea off \
  -p "The capital of France is"
```

## Raw evidence

- [`bench-stable.txt`](bench-stable.txt): session 1 `pp512` / `tg64` at `ncmoe 12`, 3 repetitions.
- [`bench-stable-2.txt`](bench-stable-2.txt): session 2, same command and repetitions.
- [`bench-tg.txt`](bench-tg.txt): `ncmoe 11`, the `ncmoe 12` 16-token repeat, and the first
  2K prefill + generation row.
- [`bench-2k-2.txt`](bench-2k-2.txt): the second 2K prefill + generation row.
- [`server.jsonl`](server.jsonl): the first three HTTP responses with prompt/cache counts and
  llama.cpp timings.
- [`server-session3.jsonl`](server-session3.jsonl): the later three-response session.
- [`request.json`](request.json): the exact chat request body.
- [`cli.txt`](cli.txt): CLI banner, model, and the generated Paris answer with its rates.
- [`results.json`](results.json): derived from the raw files by
  [`tools/qwen4_vulkan_results.py`](../../../tools/qwen4_vulkan_results.py); `--check` fails if
  it drifts.

## Limits

- **External path.** This is llama.cpp, not Kindi's native Arc engine. It does not add a
  Kindi backend, pack, catalog entry, server route or `kindi verify` gate.
- **No MTP.** The build ignores the file's `blk.40` MTP tensors, so the speed is plain
  autoregressive decoding. MTP is not part of these numbers.
- **Fit-specific.** `ncmoe 12` is the measured boundary on this 16 GB A770 and 2K context.
  A different driver, build, context or card can move the boundary; re-run the ladder rather
  than assuming 12 applies elsewhere.
- **Short-run, prefill and server variance is real.** The 16-token repeat is 15.22 ± 5.49 and
  its cause was not isolated. Prefill moved from 65.79-70.30 in session 1 to 186.03-199.80 in
  session 2, and warm server generation moved from 25.95-26.20 to 20.36-21.89 in a later
  session; neither cause was isolated. Do not quote any one of these as a single stable rate.
- **One prompt, one context.** Correctness here is the Paris answer, not a token-exact
  comparison across a prompt set, and the server was measured at 2,048 context with one slot.
  Long-context behavior, concurrent requests and reasoning quality are not measured.
- **No Kindi speed claim.** The native Kindi Qwen4 Arc reference remains at roughly
  1.3-1.4 tok/s. This page records a fast external path; it does not turn that reference into
  a serving engine.
