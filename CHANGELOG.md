# Changelog

## 1.3.7 (2026-12-30)

- Faster: Qwen4-35B-A3B-TableFree writes faster on Maxwell cards. On a Quadro M4000 8 GB, it writes 19% faster after
  a 512-token prompt and 18% faster after 4,096 tokens. The output does not change.

## 1.3.6 (2026-12-30)

- Fixed (Windows): Ctrl+C in the window running `kindi serve` (or `kindi route`) did not stop the server, which kept
  answering on its port. Ctrl+C now stops Python, closes the port and ends `kindi.exe` with Python's exit code.
  `windows/tests/launcher-kill.ps1` checks this too.
- Fixed (Windows): stopping `kindi.exe` by its PID (Task Manager, `Stop-Process`, a script) left its `python.exe`
  running, so a stopped `kindi serve` still answered on its port. kindi.exe now runs Python in a Windows job that
  ends with the launcher: when kindi.exe stops for any reason (stopped, crashed, window closed), Python stops with it
  and the port closes. Ctrl+C, Kindi Monitor's stop and `kindi uninstall` work as before. Programs that Kindi starts
  to keep running on their own (the window that finishes `kindi uninstall`, Kindi Bridge's agents) are not part of
  the job. `windows/tests/launcher-kill.ps1` checks both directions within 5 seconds.
- Fixed: a native install (Qwen4-35B-A3B and TableFree, the rest of the Flash-Next family, DeepSeek V4.1 Flash,
  Intel Arc, Vulkan and AMD without Docker) put no `kindi` command on the PATH, so `kindi bench` was not found (#138).
  Each native install now writes `~/.local/bin/<service>`, for example `kindi-qwen4tf`, which runs `kindi` with the
  settings of the service. When you have no `kindi` command, `kindi` runs it too. While the service runs,
  `bench` and `verify` tell you to stop it first, because they need the card. The installer names the command and
  says when `~/.local/bin` is not on the PATH.
- Fixed: `kindi info` said "GPU: not available" on installs that run the card through torch without CuPy, such as
  the Flash-Next family, while `kindi bench` ran on the card (#138). It now names the card that torch sees.
- Fixed: docs/INSTALL.md listed only five of the model files that the installers pin. Its model table now has
  the file, size and sha256 of every model the installers download, including Qwen4-35B-A3B-TableFree,
  Qwen4-35B-A3B, Qwen3.8-Flash-Next, DeepSeek V4.1 Flash, Inkling 2 Mini and the AMD and Intel Arc models.
- Fixed: Qwen4-35B-A3B-TableFree on a 32 GB host warned that "part of the experts is read from the drive for each
  token" when they all stayed in RAM (#138). The check now counts the experts, the copies the engine actually makes
  and a 6 GB system margin, instead of a fixed 16 GB. With 28 GB available and 6 expert cores, the engine read
  nothing from the drive while writing, and the warning no longer appears there.
- Fixed: on Windows, `setup.ps1 -Dir` with a relative folder, such as `-Dir Kindi` run from the folder above the
  unpacked one, deleted the unpacked folder, and `-Dir` naming a folder that holds the unpacked one (for example
  Downloads) deleted that folder. Setup now makes `-Dir` absolute once and never replaces or deletes a folder that
  holds the setup folder or lies inside it, a drive root, the profile or a well-known folder (Desktop, Documents,
  Downloads, AppData), or a folder that is not empty and is not a Kindi install. It stops with one line and changes
  nothing. `-CheckOnly` shows what setup would do. A double-clicked `Install Kindi.cmd` uses the default folder and
  was not affected.
- Fixed: on Windows, setup stopped when Kindi Monitor could not start (for example "Access is denied" from a folder
  that does not allow running programs), after it had written the Run and Settings > Apps entries and the PATH
  entry. Setup now finishes the install and says how to start Kindi Monitor later. When another step fails after
  the copy, setup prints the exact `setup.ps1 -Uninstall -Dir` command that removes what it wrote. When setup ran
  from the folder it was unpacked to, the command adds the new `-KeepFiles` option, which keeps that folder.
- Fixed: on a Windows PC with no visible NVIDIA card, `kindi serve` stopped with a cudaErrorNoDevice traceback. It
  now says that the Windows package needs an NVIDIA card and how to run the CPU engine in WSL2
  (`install.ps1 -LinuxArgs '--gpu cpu'`).
- Fixed: Nemotron 3.5 Lightning 30B answered a request whose message content is a list of parts
  (`[{"type": "text", "text": ...}]`, as OpenHands sends it) with a 400 "the Lightning chat template failed:
  must be str, not list" (#147). Before the chat template, Kindi now joins the text parts of each system, user,
  assistant and tool message into one text, so the prompt is the same as for the text sent as a string. Gemma 4 and
  Inkling-2, whose templates read the parts themselves, are unchanged.

## 1.3.5 (2026-12-28)

- Inkling 2 Mini writes faster on NVIDIA cards from the GTX 10 series on and on AMD cards: the Q4_0 projections
  use a split-K matrix-vector kernel when writing, as the Q8_0 ones already did. With the IQ2_M file at a 448-token
  context on Linux, writing went from 51.0 to 104.2 tokens/s on an RTX 3080, from 27.6 to 44.0 on a GTX 1080 and from
  23.4 to 26.2 on a Radeon 780M; prompt reading is unchanged. Older cards keep the previous kernel.
  `KINDI_INKLING_Q4MV=0` restores it everywhere.
- Fixed: `install.sh --runtime podman` (or `docker`) with a native install ignored the flag without a word. Native
  installs are Qwen4-35B-A3B, Qwen4-35B-A3B-TableFree and the rest of the Flash-Next family, DeepSeek V4.1 Flash,
  Intel Arc and Vulkan, and they run as a systemd user service with no container. The installer now prints one line
  that says the flag has no effect for that model (#138).

## 1.3.4 (2026-12-27)

- Fixed: on a card with less than 11 GB free, such as a Quadro M4000 8 GB, installing Qwen4-35B-A3B or
  Qwen4-35B-A3B-TableFree stopped with "CUDA out of memory" during `kindi verify` (#138). The installer sets the
  service's context to 8,192 tokens on such a card, and the check still read its 32,768-token reference prompt.
  `kindi verify` now leaves out reference prompts longer than the engine's context and says so.
- Fixed: on Linux, loading Qwen4-35B-A3B or Qwen4-35B-A3B-TableFree with page-locked experts (`KINDI_QXG_PIN=1`)
  could be stopped by systemd-oomd right after another program freed its memory. The copy of the experts now runs in
  256 MB slices, waits while memory pressure is high, and uses huge pages only where the kernel does not compact
  memory synchronously. On an RTX 3090 with 60 GB of RAM, the load that was stopped now finishes, with memory pressure
  at about 1% (it was 82-97%), and read and write speeds stay within 1%. When free RAM is too short to page-lock the
  experts, the server uses staging copies instead and says so in its log; `KINDI_QXG_PIN_COPY=force` locks them anyway.

## 1.3.3 (2026-12-26)

- Fixed: exact mode (`KINDI_FAST=0`) on the CPU engine now gives the same output as reading the prompt one token at a
  time, bit for bit. Before, it read prompts with the faster approximate method, which can change the reply. Exact mode
  now reads prompts one token at a time, so it reads long prompts more slowly on the CPU.
- Fixed: on Windows, `kindi verify` of Bonsai 2B on the CPU engine failed. On Windows and macOS the CPU engine now
  reads prompts with the more precise 16-bit method by default; `KINDI_CPU_PREFILL_I8=1` selects the 8-bit method.
- Fixed: `kindi bench` stopped with an error on Gemma 4 and Nemotron models (issue #135). It now measures their prompt
  reading and generation speed.
- Fixed: `kindi verify` on Gemma 4 and Nemotron stopped with a bare memory error when the card was busy, for example
  while your own Kindi server was running (issue #135). It now says how much memory is free on the card, and
  `kindi verify` and `kindi bench` tell you to stop a running Kindi server first.

## 1.3.2 (2026-12-26)

- New: `kindi check`, `kindi logs`, `kindi reset` and `kindi uninstall`; one log folder for every Kindi program.
- Fixed: the Windows package did not include msvcp140.dll, so CuPy did not load on a PC without the Visual C++
  redistributable.

## 1.3.1 (2026-12-26)

- The installer's list now shows Qwen4-35B-A3B-TableFree on NVIDIA cards with 4 GB or more (compute capability 5.0
  or later) and 24 GB of RAM, and Qwen4-35B-A3B on cards with 6 GB or more and 48 GB of RAM. Before, the list never
  showed them on an NVIDIA card, so a Quadro M4000 8 GB with 32 GB of RAM did not find Qwen4. Each line names the
  setup that Kindi will use, such as "hot experts on the card, the others on the CPU". The lines come after the card's
  own models, so the recommended setup does not change. See [docs/A3B.md](docs/A3B.md#qwen4-35b-a3b-tablefree).
- Fixed: installing Qwen4-35B-A3B or Qwen4-35B-A3B-TableFree showed the step as "Qwen3.8-Flash-Next (native
  install)" and printed Flash-Next's RAM check ("what fits: Flash-Next, ... less than the 66 GB ..."). This text did
  not apply to those models. The step now names the model, and the check states that model's own setup for the
  chosen card and this RAM, the same text as the list. Qwen3.6-35B-A3B and Ornith-1.5 no longer print the Flash-Next
  check.
- Fixed: long-prompt checks of Qwen4-35B-A3B and Qwen4-35B-A3B-TableFree, such as `kindi verify` and benchmark runs that
  read about 32,000 tokens past the engine's planned context, could stop with "CUDA driver error: device not ready" when
  Kindi streamed the prompt's experts through page-locked host stages (a card that does not hold every expert, with too
  little RAM to page-lock them, or where the page lock is refused). A normal server stays inside its planned context.
  This happened in 1.2 and 1.3.0 too. That path now uses the plain card memory allocator (`KINDI_QXG_EXPSEG=1` keeps the
  old one), with the same prompt read speed. With the old allocator (`KINDI_QXG_EXPSEG=1`), the error now says to
  restart Kindi with `KINDI_QXG_EXPSEG=0`. See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).
- Fixed: the 1.3.0 notes said TableFree's built-in drafting is on by default. It is off by default
  (`KINDI_MTP_BUILTIN=1` turns it on).
- Fixed in 1.3.0 (not in the 1.3.0 notes): with the CUDA 10.2 image and some CuPy installs, the int8 decode
  kernel of the Bonsai 4B and 9B models did not load, and Kindi used a slower kernel. On NVIDIA cards with compute
  capability 7.0 and later (RTX 20, 30 and 40 series), Kindi now uses the int8 kernel (#123, #124). On an RTX 3080
  with the CUDA 10.2 image, Bonsai 9B writes about 157 tokens/s (before: 121) and Bonsai 4B about 225 tokens/s
  (before: 179), with the same card, pack and context. On GTX 10 series cards, Kindi keeps the previous kernel, and
  the output does not change.

## 1.3.0 (2026-12-26)

- New: image input on Linux, WSL and Docker, for Qwen3.5-0.8B, Qwen3.5-2B and Ternary Bonsai 2B with a vision tower
  file (mmproj GGUF). Chat Completions (`image_url`), Responses (`input_image`) and Anthropic Messages (`image`
  blocks) accept images. `kindi serve` and `kindi chat` take `--mmproj FILE` and `--no-vision`. `kindi chat` takes
  `--image FILE`, or `/image FILE` during a chat. Image input needs PyTorch and Pillow 12.1 or later. The Docker
  images have both. The Windows ZIP is text-only in 1.3. On a 60-question image test with the same files and card,
  Kindi answers 54 (Qwen3.5-0.8B) and 51 (Qwen3.5-2B) correctly. See [docs/IMAGES.md](docs/IMAGES.md).
- Changed: a request with images to a model without a vision tower now gets an HTTP 400 error. The error says
  that the model has no image input. Before, the server dropped the images and the model answered without them.
  `KINDI_IMAGES=ignore` keeps the old behaviour. A server without PyTorch or Pillow answers image requests with an
  HTTP 400 error that names the package to install. Text requests work as before.
- New: the dense engine can store its attention cache in about 4.2 or 3.2 bits a value (`KINDI_KVQ=4` or `3`).
  Long contexts then fit on small cards. Qwen3 8B Q4_K_M on a GTX 1080 8 GB fits 49,152 positions with `KINDI_KVQ=4` and 16,384
  without it. Read and write speed stay within 5%.
- When the context you set does not fit on the card with the normal cache, the dense engine now uses the 4-bit cache
  by itself and logs one line. Before, it stopped with an out-of-memory error. When the 4-bit cache does not fit
  either, it stops at start and names the largest context that fits. `KINDI_KVQ=0` turns this off. `KINDI_FAST=0`
  never changes the cache. This applies to NVIDIA cards only in 1.3. On AMD cards the cache stays as before. Other
  engines log one line for `KINDI_KVQ` and ignore it. See [docs/DENSE.md](docs/DENSE.md).
- New model: Qwen4-35B-A3B-TableFree (wolledotai, Apache-2.0), Qwen4-35B-A3B without the n-gram table, one file of
  15.5 GB. It needs one NVIDIA card with 4 GB or more and 24 GB of RAM, about half the RAM of Qwen4-35B-A3B. Install it
  with `install.sh --model qwen4tf`; `kindi plan --model qwen4tf` shows the setup. The server runs on
  `127.0.0.1:8106` as `kindi-qwen4tf.service`, model id `qwen4-35b-a3b-tablefree`. `kindi verify` passes on an RTX
  3090 (236 of 242 exact, 237 of 242 fast; the misses are near-ties). On an RTX 3090 at a 180 W power limit with a
  20,480-token context, Kindi reads a 2,048-token prompt at 2,729 tokens/s (llama.cpp 1,637) and an 8,192-token prompt
  at 2,633 (llama.cpp 1,770), with the same file. See [docs/A3B.md](docs/A3B.md#qwen4-35b-a3b-tablefree).
- New: Qwen4-35B-A3B-TableFree can draft with its built-in MTP head. `KINDI_MTP_BUILTIN=1` turns the head on; by
  default it is off. With built-in drafting on, an RTX 3090 at a 180 W power limit with a 20,480-token context writes
  93.3 tokens/s (llama.cpp 77.4 with the same file). The drafted replies were the same tokens as plain decoding.
- Qwen4-35B-A3B on a card that cannot hold every expert: the adaptive card cache now starts only as many expert
  swaps as the link between the computer and the card can move in the time of a few tokens. On a fast link this
  changes nothing. On a slow link, such as a card on a x1 riser, the cache no longer removes experts from the card
  long before their replacements arrive. `KINDI_QXG_ADAPT_BUDGET=0` restores the 1.2 behaviour, in which each round
  starts up to 64 swaps for each expert size.
- The adaptive card cache spends less time between tokens. On an RTX 3060 12 GB, Qwen4-35B-A3B Q4_K_M writes 10%
  faster with the adaptive cache than with a fixed set of experts on the card. `KINDI_QXG_ADAPT_C=0` selects the 1.2
  behaviour. The tokens are the same either way.
- DeepSeek-V4.1-Flash: the adaptive card expert cache now turns on only after a measurement shows that it is faster.
  `KINDI_XC_ADAPT` still sets it directly.
- The Flash-Next installer (`tools/install_flashnext.sh`) accepts CPUs without AVX2. The CPU experts then use the AVX
  or SSE4.2 build. The tokens are the same.
- On a CPU without AVX, the CPU-alone Qwen3.6-35B-A3B engine now stops with a clear message. Bonsai's CPU engine and
  the CPU experts beside a card still run on these CPUs.

## 1.2.2 (2026-12-25)

- Fixed: on the CUDA 10.2 image, Kindi stopped at start on NVIDIA cards with compute capability 8.0 or later, such
  as the RTX 30 and RTX 40 series. The error was CUDA_ERROR_INVALID_PTX (#113). The int8 prompt kernels now load on
  these cards, and `KINDI_CHUNK_MMA=0` is no longer needed. Thanks to LakerNetman for the report.
- Fixed: on the CUDA 10.2 image (Python 3.6), prompts failed with HTTP 500 when they started with the same 4 KB as an
  earlier prompt. Agent sessions and repeated long prompts hit it (#123). Thanks to Immac for the report and to
  dareljohnson for the fix and its tests (#125). Each release is now checked on Python 3.6.
- Fixed: on Python 3.6, Kindi could not read the timestamps of saved chat sessions.
- Fixed: Qwen4-35B-A3B on NVIDIA cards: the check of drafts of 6 to 8 tokens used wrong values in the K-quant layers.
- Fixed: Qwen4-35B-A3B on NVIDIA cards: a draft window that changed size could stop the request with "window pass:
  layer 1 failed or timed out".
- Fixed: Qwen3.8-Flash-Next: `/v1/tokenize` counted 0 tokens, and the context check before a stream did not see the
  prompt.
- Fixed: on Windows without WSL, the disk speed test of the expert tier reported a speed for reads that did not run.
  The tier placement used that speed.
- Fixed: a dry run (`dry_run`), `/v1/messages/count_tokens` and `/v1/tokenize` returned 0 tokens with HTTP 200 when
  the prompt count failed with an internal error. They now return HTTP 500 with the error.

## 1.2.1 (2026-12-20)

- Fixed: AMD (HIP) kernels failed to compile in 1.2.0. On Radeon cards, `kindi verify` stopped and the installer
  started no server for the models on the HIP engines. Kindi 1.2.1 installs Qwen3.8-27B on a Radeon 780M and passes
  `kindi verify`.
- Fixed: in 1.2.0, Qwen3.8-27B stopped with an error on prompts longer than 256 tokens, on every card, and
  `kindi verify` did not pass for it.
- Fixed: the Inkling 2 Mini kernels compile for AMD cards again. They did not compile for AMD since 1.1.0.

## 1.2.0 (2026-12-19)

Each comparison with llama.cpp uses the same card, model file and context for both engines. One request runs at a
time. [docs/SPEED-1.2.md](docs/SPEED-1.2.md) gives the conditions and the test systems.

- Fast mode is the default for every model file. Before, a file without a reference in Kindi used the exact path
  until it passed `kindi verify` on the computer. Now it uses the fast paths, and the log tells you. `KINDI_FAST=0`
  selects the exact path. `kindi verify` checks the exact path.
- Qwen4-35B-A3B reads and writes faster on NVIDIA cards (tokens/s, prompts of 4,096 and 16,384 tokens; write after a
  short prompt and after 16,384 tokens):

  | Card | Kindi read | llama.cpp read | Kindi write | llama.cpp write |
  |---|---|---|---|---|
  | RTX 3090 24 GB, 350 W | - / 4,338 | - / 3,800 | 127 / 122 | 123 / 116 |
  | RTX 3060 12 GB, 170 W | - / 1,559 | - / 331 | | |

- Qwen4-35B-A3B writes up to 1.2 times faster on edit requests on an RTX 3090. Kindi drafts by default. The reply
  stays the same.
- Qwen4-35B-A3B runs on the Quadro M4000 8 GB. The experts that do not fit on the card stay in the RAM. Tokens/s:

  | Measure | Kindi | llama.cpp |
  |---|---|---|
  | Read, prompts of 4,096 and 16,384 tokens | 174 / 156 | 70 / 65 |
  | Read, prompt of 256,044 tokens (context 262,144) | 62.6 | 25.2 |
  | Write after a short prompt and after 4,096 tokens | 18.2 / 16.4 | 14.2 / 13.7 |

  We also ran a benchmark of agent tasks twice on each engine. The pass rate was on par with llama.cpp. Kindi used
  about 25% less time per task.
- When the context does not fit in the card memory, Qwen4-35B-A3B keeps the attention cache in RAM. Kindi makes the
  context smaller only when the RAM is not sufficient.
- When the RAM is smaller than the experts of Qwen4-35B-A3B, Kindi keeps the experts that it uses most in RAM. It
  reads the other experts from the disk. An RTX 3090 with 10 GiB of RAM for the experts writes 49.0 tokens/s. With the
  page cache, it writes 30.7 tokens/s. The tokens are the same. Kindi has a usage profile for Qwen4-35B-A3B, and it
  learns from the requests that it serves.
- Some computers do not let Kindi lock the model file in memory. Qwen4-35B-A3B on a 12 GB card in such a computer
  now also gets the fast prompt and decode settings.
- Dense models read and write faster than llama.cpp on an RTX 3080 10 GB at 190 W. Tokens/s at prompts of 512,
  4,096 and 16,384 tokens (Gemma 2: 512, 4,096 and 8,192 at a context of 8,192; Phi-3: 512 and 3,000):

  | Model (Q4_K_M) | Kindi read | llama.cpp read | Kindi write | llama.cpp write |
  |---|---|---|---|---|
  | Qwen3 8B | 1,954 / 2,702 / 2,568 | 1,002 / 1,289 / 1,191 | 109.9 / 101.4 / 82.1 | 92.2 / 86.5 / 71.2 |
  | Llama 3.1 8B | 1,712 / 2,681 / 2,667 | 1,187 / 1,425 / 1,302 | 120.4 / 111.6 / 90.1 | 96.4 / 90.9 / 75.9 |
  | Qwen2.5 7B | 2,315 / 3,053 / 2,903 | 1,911 / 2,156 / 1,909 | 106.0 / 102.9 / 94.0 | 99.1 / 96.7 / 87.5 |
  | Mistral 7B v0.3 | 2,016 / 2,803 / 2,668 | 1,176 / 1,413 / 1,284 | 127.8 / 118.4 / 93.4 | 110.2 / 103.2 / 84.0 |
  | Gemma 2 9B | 1,535 / 1,447 / 1,205 | 357 / 348 / 560 | 76.9 / 68.9 / 65.1 | 68.2 / 61.3 / 57.5 |
  | Gemma 3 4B | 3,491 / 4,009 / 4,032 | 688 / 1,891 / 2,861 | 161.1 / 156.8 / 147.9 | 109.2 / 106.2 / 101.6 |
  | Phi-3 mini 4K | 3,043 / 4,505 | 543 / 699 | 196.7 / 156.9 | 160.2 / 127.2 |

  Each model passes Kindi's logit check against llama.cpp up to 16,000 tokens of prompt (Gemma 2: 8,000; Phi-3:
  4,000).
- DeepSeek-R1-Distill-Qwen-14B runs on Kindi, and it agrees with the llama.cpp reference up to 16,000 tokens of
  prompt. A Qwen2 K-quant file that is too large for one card now uses the K-quant engine, which splits the layers
  over the cards. Before, such a file ran out of memory on a 10 GB card. On two RTX 3080 10 GB cards at 190 W, with
  the same two cards for llama.cpp (Q4_K_M, tokens/s at prompts of 512, 4,096 and 16,384 tokens):

  | Model (Q4_K_M) | Kindi read | llama.cpp read | Kindi write | llama.cpp write |
  |---|---|---|---|---|
  | DeepSeek-R1-Distill-Qwen-14B | 1,202 / 2,052 / 2,159 | 633 / 978 / 944 | 69.3 / 65.3 / 54.4 | 60.6 / 57.2 / 48.3 |

- Gemma 2 9B starts with a 16,384-token context on a 10 GB card. By default, Kindi refuses a request that is longer
  than the context that the model was trained for. llama.cpp does the same.
- On a GeForce GTX 1080 at 100 W, Qwen3 8B Q4_K_M writes 36.3 tokens/s. llama.cpp writes 28.4 tokens/s.
- The Vulkan engine is faster. Tokens/s on an AMD Radeon 780M, with the same files for both engines (llama.cpp
  Vulkan, flash attention on). Read at prompts of 512 and 4,096 tokens; write after them:

  | Model | Kindi read | llama.cpp read | Kindi write | llama.cpp write |
  |---|---|---|---|---|
  | Ternary Bonsai 2 2B | 1,581 / 1,389 | 908 / 881 | 128.4 / 87.5 | 85.7 / 70.9 |
  | Ternary Bonsai 2 4B | 644 / 566 | 334 / 332 | 52.5 / 40.9 | 34.1 / 31.4 |
  | Ternary Bonsai 2 9B | 355 / 332 | 190 / 186 | 32.8 / 29.8 | 24.3 / 23.0 |

  In 1.1.0, Bonsai 2 2B read at 108 tokens/s on this card. On a GTX 1080, 2B now reads a 512-token prompt at 802
  tokens/s (1.1.0: 91). On an RTX 3080, it reads at 2,698 tokens/s (1.1.0: 264).
- Ternary Bonsai 2 9B runs on the Vulkan engine. It agrees with the llama.cpp reference tokens at all 165 checked
  positions.
- Intel integrated graphics run the Vulkan engine. On an Intel HD Graphics 630, Bonsai 2 2B agrees with the
  reference tokens at all 192 checked positions.
- New native tokenizers give the same token ids as before. They read long prompts faster. Kindi builds them on first
  use. `KINDI_FASTTOK=0` selects the Python tokenizers. A computer without a C compiler keeps the Python tokenizers.
- The CPU experts also run on x86 CPUs without AVX2. The output is the same. Before, Kindi stopped with a compiler
  error on these CPUs.
- Nemotron E4B runs from the Windows package. Before, it stopped with "DLL load failed", because the package had no
  NVIDIA cuBLAS and no Jinja2. `kindi use nemotron-e4b` now downloads cuBLAS once (553 MB from PyPI, sha256
  checked) and keeps only its two DLLs in `~\.kindi\runtime`. Other models download nothing. Without internet,
  `kindi runtime cublas --from FILE` takes the wheel from another computer. Until you install cuBLAS, E4B runs on
  Kindi's own GEMM kernel, and it reads prompts more slowly. Kindi also adds the folders of the CUDA wheels to the DLL
  search path, so a venv with `nvidia-cublas-cu12` works.
- Inkling 2 Mini on NVIDIA cards: `install.sh` now downloads the DSpark draft head of the model (384 MiB, sha256
  checked) and puts it beside the model. `--no-dspark` leaves it out. On cards with 24 GB or more, `install.sh` also
  downloads the DFlash 2 draft model by inco.ai (990 MB, Apache License 2.0). Kindi drafts with DFlash 2 when the
  context keeps 16,384 tokens, and with DSpark when it does not. `--dflash` gets DFlash 2 on smaller cards too, and
  `--no-dflash` never gets it. Drafting covers greedy requests.
- Qwen4-35B-A3B sometimes writes a tool call with the tool name in the tag (`<tool_call>bash>`). Kindi now reads
  it as a tool call when the name and the parameters are those of a tool in the request. Before, the call was
  returned as text, and an agent could stop its task.
- If `uv` is not installed, the native AMD installer (`tools/install_amd_native.sh`, without Docker) installs it.
  It installs a pinned uv version into `~/.local/bin` and checks the sha256 of the installer. Before, it stopped
  and showed the command. `--no-uv-install` stops as before.

### Thanks

- Thank you to atimelessrage for the dense CPU+GPU layer split (#77, #78 and #79). We wrote this change again in
  Kindi's code from their pull requests. It is in the source and is not yet documented.
- Thank you to escherrer for Bonsai 2.5 27B in the installer (#91 and #93), and to ggeorgovassilis for the HTTP 400
  error for a prompt longer than the context (#18) and the Tesla K80 user report.
- Thank you to rojecas for the Quadro M5000 user report, the Quadro K4000 profile and benchmarks (#5), and the
  report behind blocking sync off by default on 580 and later drivers (#30).
- Thank you to kvasirasia for the ARM64 ternary kernel proposal (#42), and to Maxritz for the Radeon RX 6700 XT
  support work (#109).
- The README lists all contributors.

### Known issues

- On RK3588 boards with a context above 8K, set `KINDI_NPU=0` or `KINDI_NPU_MB=2600`.
- On Windows without a C compiler, Kindi uses the Python tokenizers. The tokens are the same. Long prompts take
  more time to tokenize.

## 1.1.6 (2026-12-19)

- Qwen3.8-Flash-Next, Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B on the CPU alone, with the MTP head: a reply that
  reaches the context limit now ends normally, with the finish reason "length". In 1.1.5 such a request could end with an
  engine error.
- DeepSeek V4.1 Flash writes about 5% faster on short replies.

## 1.1.5 (2026-12-18)

- Qwen4-35B-A3B: when the context does not fit in the card's memory, the server now starts with the largest context
  that fits and logs that context. In 1.1.4 the server stopped at start-up with "CUDA out of memory". If less than
  4,096 tokens fit, the server stops with a message.
- `kindi verify` now finds the reference answers from the sha256 of the model file, not from its name. A renamed file
  gets the correct reference. For a file that Kindi has no reference for, verify stops with a message that names the
  file. In 1.1.4 such a file got the reference of a different model, and every prompt failed.

## 1.1.4 (2026-12-16)

- Qwen4-35B-A3B now starts and serves on Maxwell cards such as the Quadro M4000. In 1.1.3 the server stopped at
  start-up with "Flash-Next self-check failed".

## 1.1.3 (2026-12-14)

- The native installers for Intel Arc, AMD without Docker and Flash-Next stopped in 1.1.2 because a file was missing.
  They work again. If the service exists, run the installer again to add the reply limit of 65,536 tokens (#112).

## 1.1.2 (2026-12-14)

- Qwen4-35B-A3B reads prompts up to the default 32,768-token context on 24 GB cards. Before, an RTX 3090 ran out of
  card memory on a 29,069-token prompt, and the request got an error. The tokens are the same as before.
- Inkling 2 Mini starts on 12 GB cards. Before, it ran out of card memory at start. If a context cannot fit, Kindi
  refuses it and names the largest context that fits.
- Windows download: DSpine works when you turn it on. Before, it stopped because Kindi could not find the CUDA
  headers.
- The native installers for Intel Arc, AMD without Docker and Flash-Next set a reply limit of 65,536 tokens, as the
  container installs do. Before, a request without `max_tokens` stopped after 1,024 tokens. Then a long reply could
  stop before its answer (#112).
- To add the limit to a native install from an earlier release, run the installer again. If the service has no limit,
  the installer adds it. A value that you set stays. The installer makes a backup of the service file first.

## 1.1.1 (2026-12-14)

- A reply can hold several tool calls when the request does not send `parallel_tool_calls`, as the OpenAI API
  defines it. In 1.1.0, Kindi ended each reply after its first call unless the client sent
  `parallel_tool_calls: true`. An agent that does not send it (pi) needed more turns for the same task.
  `parallel_tool_calls: false` (on `/v1/messages`: `tool_choice.disable_parallel_tool_use`) still allows one call, and
  a call that repeats an earlier one still ends the reply. This applies to the Chat Completions, Responses and
  Messages APIs on every engine.
- Qwen4-35B-A3B on a 12 GB card now turns on its fast prompt and decode settings by itself. It does this when the
  computer has enough free RAM to lock the experts. In 1.1.0, you had to set them by hand. On an RTX 3060 12 GB at
  16K context, it reads prompts at up to 1,190 tokens per second. Where Kindi cannot lock the experts, it keeps the
  1.1.0 settings.

## 1.1.0 (2026-12-13)

- `kindi connect AGENT` points OpenCode, Claude Code, Codex CLI, pi, Hermes Agent or OpenClaw at the running server.
  It writes the base URL, the model and the server's context and output limits into the agent's own config file,
  changes only those keys, keeps a backup and prints the difference. `--dry-run` shows the change and `--undo` puts the
  old file back. A server key stays in an environment variable. See [docs/AGENTS.md](docs/AGENTS.md).
- The Responses API accepts the `reasoning` summary request and `include: ["reasoning.encrypted_content"]` that
  Codex CLI sends on every turn.
- Experimental Vulkan engine for Ternary Bonsai 2 (2B and 4B) on cards without CUDA or ROCm support. Install with
  `install.sh --gpu vulkan`. On Bonsai 2 2B it matches the llama.cpp reference tokens on all 192 checked positions on an
  RTX 3080, an AMD Radeon 780M and a GTX 1080. It reads the prompt and writes at 264 and 276 tokens/s on the RTX 3080,
  108 and 110 on the Radeon 780M, and 91 and 94 on the GTX 1080. Bonsai 2 4B on the RTX 3080: 142 and 147 tokens/s
  (191 of 192 reference tokens, one near-tie). See [docs/VULKAN.md](docs/VULKAN.md).
- Qwen4-35B-A3B on Tesla P40 and other Pascal cards writes about 4x faster (4.4 to 14-17.5 tokens per second) and reads
  4096-token prompts about 1.2x faster, and matches the reference tokens at 186 of 194 with no real misses (#102).
- Intel Arc Pro B70 uses packed Qwen4 queries and faster Inkling 2 Mini decode
  settings when the packaged kernels are available.
- Inkling reuses verified prompts on eligible Ampere cards and holds fewer
  checkpoint rows on the card. Dual Quadro K6000 systems use the two-card
  prompt path and offer device checkpoints for exact repeats.
- Pinned Inkling deployments can set both the prompt chunk and the graphics card
  memory reserve.
- DeepSeek can restore DSpark state for exact repeats and can combine expert
  results on the card in the tested layer-major prompt profile.
- `KINDI_CTX=0` on the Bonsai and Qwen dense engines stops with a message that asks for a context size. It
  used to crash in the prompt cache (#106).
- On SELinux hosts such as Fedora, `install.sh` mounts the data folder with `:z`, so Podman containers can read it
  (#110).
- The container image build waits up to 300 seconds for each download and retries the PyTorch download three
  times (#111).
- Code comments no longer cite design notes that are not in the repository (#90).
- `install.sh --model bonsai25-27b` installs Ternary-Bonsai-2.5 27B on the cards that run the 27B, and the setup list
  offers it after the 27B. The installer names an RTX 50 series card when the driver gives no compute capability, instead
  of sm_61 (#91).
- `kindi bench --sample-vram` and the CPU and GPU probes run under the Python 3.6 that the container uses by default.
  `kindi bench` on a missing pack names the missing file and the command that makes it (#102).
- The CPU engine has an AVX kernel for CPUs with AVX but not AVX2 (Sandy Bridge and Ivy Bridge), with the same tokens as the other kernels (`KINDI_CPU_KERNEL=avx`). Contributed by nealrauhauser (PR #104).
- The CPU engine has an AVX-512 kernel for the ternary matrices (`KINDI_CPU_KERNEL=avx512`), picked at run time on CPUs with AVX-512 F and DQ, with the same tokens as the AVX2 kernel. Contributed by nealrauhauser (PR #103).
- The Qwen3.6-35B-A3B CPU expert engine builds and runs on CPUs with AVX but not AVX2 (Sandy Bridge and Ivy Bridge Xeons). Contributed by nealrauhauser (PR #107).
- The CPU engine builds on macOS with Apple clang and Homebrew libomp (`KINDI_LIBOMP`), and uses a NEON kernel for the ternary matrices on AArch64, with the same tokens as the plain kernel. Contributed by nealrauhauser (PR #100).
- `kindi intel-info` reads the Intel CPU, display adapters, NPU, Level Zero and OpenVINO without loading an engine, and `KINDI_DEVICE=intel` stops with a message that points to `kindi arc`. Contributed by atimelessrage (PR #53).
- On CPUs with AVX-512, the prompt and attention fast paths of the CPU engine stay on (they were tied to the AVX2 kernel name). Bonsai 2B `kindi verify` on a Ryzen 9 7940HS, 4 threads, CPU only: 176.9 tokens/s over the run with the AVX-512 kernel and 143.2 with the AVX2 kernel; the two kernels give the same tokens.
- `install.sh` reuses a model file that is already in the models folder, also a link to a file elsewhere: the size of the target counts, and the sha256 of a file without a check mark is verified (then marked) before any download.
- The install summary leaves out the tokens/s figure when the check did not report one, instead of printing "?".
- The `curl` example at the end of the install allows 512 tokens, so models that think before they answer are not cut off.
- `curl ... | bash` no longer prints "curl: Failed writing body" when the installer ends: the installer reads the whole
  script before it runs. When a setup choice asks for more servers than there are free cards of a kind, the message
  names the choice that took them and how to ask for one server on each card (#111, #112).
- Tool calls written as JSON are read more leniently: escaped quotes and `$`, unescaped quotes inside strings and
  closing brackets in the wrong order are repaired. A call cut off by the token limit or by the repeat stop now returns
  its name with finish "length", so the agent asks again instead of ending the session.
- Qwen4-35B-A3B files whose experts are in other formats than Q4_K, Q5_K or Q6_K (for example IQ3_XXS, IQ4_XS, Q3_K
  or Q8_0) now run with the same expert settings as Q4_K_M. Before, their expert outputs were wrong on the card and
  on the CPU. The Q4_K_M file the installer downloads was not affected.
- The CUDA container image includes CuPy in its second Python, so the dense models (Llama, Mistral, Qwen2, Qwen3,
  Gemma, Phi-3) start in the container. Before, they stopped at engine start with "No module named 'cupy'".
- Kindi keeps its compiled card programs on disk (`<state dir>/kernels`), so a restart no longer recompiles them.
  Each container start or first prompt took 70 to 85 seconds before; from the second start on it takes under a
  second. `KINDI_KERNEL_CACHE=0` turns the cache off.
- A Qwen4 server recovers after a prompt that does not fit in card memory. Before, every later request failed with
  "no room" until a restart.
- Kindi runs standard GGUF files of Llama 3.x, Mistral, Qwen2, Qwen3, Gemma 2, Gemma 3 and Phi-3 on NVIDIA cards,
  Pascal (GTX 1080) and later. Experimental; no speed figures yet.
  `kindi convert` recognizes them, and `kindi serve` answers on the OpenAI-compatible API with the chat template of the
  file, thinking blocks, streaming and prompt reuse. The weights can be Q8_0, Q4_K, Q6_K, F16 or F32; Q8_0, Q4_K
  and Q6_K matrices stay as the file's blocks on the card, so 7B and 8B Q4_K_M files fit a 10 GB card. Tested files:
  Llama 3.2 1B and Llama 3.1 8B, Mistral 7B v0.3, Qwen2.5 0.5B, Qwen3 0.6B, Gemma 2 2B, Gemma 3 1B, Phi-3 mini 4k.
- With two matching NVIDIA cards, `install.sh` and `kindi plan` offer to split one model across both, wherever the
  two cards sit in the list, and rank the choices by score. On two Quadro K1200 cards, Ternary-Bonsai-2-27B passes
  `kindi verify` 4 of 4 and writes 13.0 tokens/s. `--no-pair` (or `KINDI_NO_PAIR=1`) keeps one server per card.
- `install.sh` and `kindi plan` leave out a card whose memory another program mostly holds (more than half in use,
  or less than 1 GB free on a card over 2 GB) and say why. `KINDI_BUSY_SHARE` sets the share; `--gpu N` and
  `kindi plan --use N` still take the card.
- The Vulkan engine chooses its card on its own: never a software device, never an NVIDIA card on NVIDIA's driver
  (the CUDA engine runs those; `KINDI_VULKAN_DEVICE` picks one), never a busy card. A GPU wait longer than
  `KINDI_VK_TIMEOUT` seconds (default 20) stops with an error that names the card.
- See [the agent-prompt measurements](docs/SPEED-1.1.md) for the tested model
  files, request sizes and settings.

## 1.0.0 (2026-12-10)

### New hardware

- Intel Arc B-series cards run Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B, Qwen3.8-27B and Inkling 2 Mini. Install with `install.sh --gpu arc`. The installer downloads the kernel binaries from the release (`kindi-arc-bin-1.0.0.tar.gz`) and checks them against their `.sha256`. You do not need `ocloc`. Our tests ran on the B70. The release also has builds for the B580, B570 and B60, without tests. Kindi refuses Alchemist cards with a clear message. See [docs/INSTALL.md](docs/INSTALL.md).
- AMD cards run Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B, Qwen3.8-27B and Inkling 2 Mini. RDNA4 cards (gfx1200 and gfx1201) run them too. `install.sh` builds a slim container image for them (16,384-token context). See [docs/AMD.md](docs/AMD.md).
- Arm boards with the Rockchip RK3588 NPU (Orange Pi 5 class) run Ternary Bonsai 2 with the NPU. On an Orange Pi 5 (RK3588S, 8 GB), Bonsai 2 4B reads a 4,096-token prompt at 80.59 tokens/s and writes at 13.21. llama.cpp on the same board and file reads at 5.94 and writes at 3.85. Prompt reading is 6x faster than 0.9.0 on the same board (12.52). Bonsai 2 9B reads at 20.21 and writes at 7.62 (llama.cpp: 3.17 and 2.44).

### Qwen4-35B-A3B

- Qwen4-35B-A3B now uses higher-precision math for its experts. This applies to NVIDIA RTX 30-series and newer cards, AMD RDNA3 and RDNA4 cards, Intel Arc and the CPU. On the exact path, the reply now agrees token by token with a second read of the same text. We ran an agent test with 62 tasks on one RTX 3090 (32,768-token context, two runs each). Tool-call errors fell from 11.5 to 7.5 a run. No run went into a loop (before: one run of 880 turns).
- On an RTX 3090, `kindi verify` matches 186 of 194 reference tokens (0.9.5: 185). The 8 differences are near-ties.
- Intel Arc B70 32 GB cards run Qwen4-35B-A3B, and the Arc installer offers it (`--model qwen4`). At 32,768 tokens of context, it writes at 68.0 tokens/s (llama.cpp SYCL on the same card and file: 49.1). `kindi verify` matches 187 of 194 (7 near-ties).
- AMD cards with 23 GB or more of card memory and 48 GB of RAM run Qwen4-35B-A3B, and `install.sh` offers it. On a Radeon AI PRO R9700, it writes at 67.0 tokens/s (llama.cpp ROCm on the same card and file: 63.3). On a Radeon 780M, it writes at 17.9 (llama.cpp 17.2). `kindi verify` matches 184 of 194 on both cards (186 on the exact path).

### Speed

Same file, same context and same card or CPU for each pair of numbers. Tokens per second.

- Qwen4-35B-A3B on an RTX 3090 24 GB (20,480 context): write 117.6 (llama.cpp 114.6). Read 3,444 for a 2,048-token prompt (llama.cpp 3,289).
- Qwen4-35B-A3B on an RTX 3060 12 GB with 40 CPU threads for the experts (20,480 context): write 56.1 (llama.cpp 51.8, with `--n-cpu-moe 22`). Read 1,114 for a 2,048-token prompt (llama.cpp 584) and 1,270 for an 8,192-token prompt (llama.cpp 673).
- On one RTX 3090, Qwen3.8-27B Q4_K_M reads a prompt at 971 tokens/s (2,048 tokens), 1,035 (8,192) and 971 (16,384). 0.9.0 read at about 25 to 28. The token gate matches 204 of 206 (the 2 differences are near-ties).
- On an Intel Arc B70 32 GB, Qwen3.8-27B Q4_K_M reads at 889 tokens/s (2,048 tokens), 905 (4,096), 766 (16,384) and 635 (32,768). It writes at 56.5 (2,048 context), 47.9 (16,384) and 43.7 (32,768). llama.cpp SYCL on the same card writes at 28.6, 25.9 and 22.9. The gate matches 301 of 302.
- Ornith-1.5-35B-A3B on two Quadro K1200 4 GB cards with the CPU for the experts reads a 16,384-token prompt at 96.2 tokens/s. The gate matches 188 of 194 (6 near-ties).
- Inkling 2 Mini Q4_K_M on an RTX 3090 (cloud-based test system) writes at 99 tokens/s plain and 92.7 after an 11,000-token prompt. tqLLM 1.9.4 on the same system writes at 91 and 78.5. It reads an 11,000-token prompt at 3,025 tokens/s (tqLLM 2,794). The engine suite matches 526 of 528 tokens.
- DeepSeek V4.1 Flash reads an 8,192-token prompt at about 309 tokens/s through the server. The system has an RTX 3060 12 GB, a Quadro M4000 8 GB and two Xeon E5-2673 v4. 0.9.0 on the same system and path read at 110 to 124.
- Ternary Bonsai 2 4B writes at 206 tokens/s and 9B at 133 on an RTX 3080 (before the new decode kernel: 161 and 99).

See [docs/SPEED.md](docs/SPEED.md) for the conditions.

### Checks

- On an RTX 3090, `kindi verify` matches 192 of 194 tokens for Qwen3.6-35B-A3B and 204 of 206 for Qwen3.8-27B. It matches 198 of 206 for Ornith-1.5-35B-A3B and 174 of 174 for Qwen3.8-Flash-Next. The differences are near-ties. Inkling 2 Mini matches 527 of 528. Ternary Bonsai 2B and 9B match token for token. The 4B matches 4 of 5 prompts token for token and ends the fifth at a llama.cpp tie. The same Bonsai checks pass on an RTX 3080.
- Intel Arc B70: Qwen3.6-35B-A3B 189 of 194, Ornith-1.5 198 of 206, Inkling 2 Mini 521 of 528.
- AMD Radeon 780M: Qwen3.6-35B-A3B 193 of 194, Ornith-1.5 197 of 206, Qwen3.8-27B 204 of 206, Inkling 2 Mini 524 of 528 (2 near-ties).
- A gate can have a third reference, an fp32 witness. It counts a miss as a near-tie when the fp32 margin is below 0.35 and Kindi's token is in the fp32 top two. Gates without a witness file stay the same.

### Fixes

- The server read Qwen-family prompts (Qwen3.6-35B-A3B, Ornith-1.5, Qwen3.8-Flash-Next and Qwen4-35B-A3B) with the wrong word split. It cut words at case changes, so `toLowerCase` became three pieces. The model then read its own code back in pieces that it never wrote, and it changed text that had no error. The server now splits words as these models expect.
- Kindi 1.0.0 includes every fix of 0.9.6. Tool-call values keep their newlines. A reply cut inside a tool call keeps the call. The server logs every engine error. A CUDA out-of-memory error during a prompt read frees the kept state, and the server reads the prompt again.
- An AMD install on a machine without a `render` or `video` group no longer exits with code 2.
- The context fit counts the card memory that the tensor-core decode graphs use (#92). A start with too many decode slots now lowers the slot count and writes a log line. Before, it ran out of memory.

### Usability

- `kindi use` takes precedence over the `KINDI_PACK` environment variable (#91).
- The installer works on Arch and Manjaro (python3 check).
- The card table lists the Tesla P40 and K80.
- `kindi bench` runs while a server is up.
- Kindi Monitor 1.0.0 (Windows) shows the Kindi servers on your network in one dashboard. It shows read and write speeds with their peaks, and the use, memory, temperature and power of each card. `/health` now gives these card values (the `gpu_*` fields) and an id for each server process.
- `--slots` (`KINDI_SLOTS`) on an engine without decode slots now writes one log line that says that the engine ignores the setting (#89).
- Kindi reports a model or card that it does not support with a clear message.
- The code generates `docs/CONFIGURATION-REFERENCE.md`, as in 0.9.0.

### Known limits

- Qwen3.8-27B on two or more cards: up to 2,048 tokens of context in 1.0; longer in 1.0.1.
- Qwen4-35B-A3B on NVIDIA cards older than the RTX 30 series and on AMD cards without WMMA (RDNA2 and older) keeps the expert math of 0.9.5.
- Qwen4-35B-A3B on Pascal and Turing NVIDIA cards (for example the Tesla P40) is not yet tuned.
- Qwen4-35B-A3B in fast mode (the default): the reply can differ from a second read of the same text at near-ties. `KINDI_FAST=0` gives the exact path.

## 0.9.6 (2026-12-05)

### Fixes

- Qwen tool calls kept or lost newlines in argument values. Files that a tool call wrote lost their last newline, and edit texts changed, so edits failed to match and agents looped. The values now keep their newlines.
- A reply that ran out of tokens inside a tool call returned the raw `<tool_call>` text as the answer. The server now keeps the call when every required argument is present.
- The server logs every engine error, with the end of the traceback. A CUDA out-of-memory error went to the client with no log line.
- Fixes out-of-memory errors when a long prompt follows a long conversation.
- A CUDA out-of-memory error while a prompt is read now frees the kept state and reads the prompt once more. A second error returns a clear message.

### Unchanged

Everything else is Kindi 0.9.5.

## 0.9.5 (2026-12-04)

### New models

- Qwen4-35B-A3B (Qwen, Apache-2.0) generates text on one card with the CPU for the experts, from the `Q4_K_M` file (32.9 GB). `kindi verify` matches 185 of 194 reference tokens. Install it with `install.sh --model qwen4`. See [docs/A3B.md](docs/A3B.md).

### Speeds

Same file, same context and same card for each pair of numbers. Tokens per second.

- Qwen4-35B-A3B on an RTX 3060 12 GB with 40 CPU threads (20,480 context): write 57.4 (llama.cpp 50.6, with `--n-cpu-moe 22`). Read 1,165 for a 2,048-token prompt (llama.cpp 583) and 1,257 for an 8,192-token prompt (llama.cpp 672).
- Qwen4-35B-A3B on an RTX 3090 24 GB (20,480 context): write 122.0 (llama.cpp 112.4). Read 3,777 for a 2,048-token prompt (llama.cpp 3,296) and 3,860 for an 8,192-token prompt (llama.cpp 3,678).

The tests used the same `Q4_K_M` file for both engines, on cloud-based test systems.

### Known limit

Qwen4-35B-A3B: greedy output can differ from other engines after the first tokens on some prompts; higher-precision expert math is planned for 1.0.

### Unchanged

Everything else is Kindi 0.9.0: the models, cards, commands and API features of that release work as before.

## 0.9.0 (2026-12-01)

### New models

- Qwen3.6-35B-A3B (Qwen, Apache-2.0) runs on one card with the CPU for the experts, with the standard `Qwen3.6-35B-A3B-Q4_K_M.gguf` file. The installer imports Qwen's MTP head. `kindi verify` matches 191 of 194 reference tokens, and the 3 differences are near-ties. See [docs/A3B.md](docs/A3B.md).
- Qwen3.6-35B-A3B runs on the CPU alone (AVX2), with the experts read in place from the GGUF file and MTP drafting on the CPU. The gate matches 191 of 194 tokens.
- Ornith-1.5-35B-A3B (ornith-ai, MIT) runs with the same engine as Qwen3.6-35B-A3B, on one card with the CPU for the experts and on the CPU alone. Its MTP block is inside the GGUF file. Install it with `install.sh --model ornith`. See [docs/A3B.md](docs/A3B.md).
- Experimental: Qwen3.8-27B dense from the lmstudio-community Q4_K_M file runs on cards. The token gate matches 204 of 206. See [docs/QWEN27B-DENSE.md](docs/QWEN27B-DENSE.md).
- Experimental: LoRA adapters. `kindi serve --lora name=FILE[:scale]` loads GGUF LoRA files. A request chooses one with the `adapter` field or the `MODEL+NAME` alias. An unknown name gives HTTP 400, and scale 0 gives the base output. See [docs/LORA.md](docs/LORA.md).
- Experimental: MiniCPM5-2B (OpenBMB) and LFM3-1.7B (Liquid AI). Their token gates pass. See [docs/NEW-MODELS-0.9.md](docs/NEW-MODELS-0.9.md).
- Inkling 2 Mini parks conversations in host memory and restores them. This is off by default.

### Speed

- Qwen3.6-35B-A3B on an RTX 3060 12 GB with 40 physical CPU cores (20,480 context, same file): 65.3 tokens/s written with the MTP head in fast mode, 47.7 without it (llama.cpp 44.8). It reads a 4,096-token prompt at 1,594 tokens/s (llama.cpp 333) and a 16,384-token prompt at 1,421 (llama.cpp 269).
- Qwen3.6-35B-A3B on an Intel Core i5-8400 with no card (6 threads, same file): 12.64 tokens/s written with the MTP head, 8.92 without it (llama.cpp 7.68). It reads a 4,096-token prompt at 53.6 tokens/s (llama.cpp 47.0).
- Bonsai 4B and 9B use the tensor cores by default on cards that have them. The output is exact. On an RTX 3080 10 GB, write speed rose from 139 to 301 tokens/s for 4B and from 105 to 207 for 9B (context of about 512 tokens).
- Qwen3.8-Flash-Next reads a prompt of up to 8,192 tokens in one expert batch. On an RTX 3060 12 GB, a 4,601-token prompt now reads at 628 tokens/s greedy (0.8: 454) and 776 at T=0.7 (0.8: 504). The output is exact. Longer prompts read at the same speed as in 0.8.

- Ornith-1.5-35B-A3B on an RTX 3060 12 GB with CPU experts (20,480 context, same file; llama.cpp ec92815 with `--n-cpu-moe 20`): 61.2 tokens/s written plain (llama.cpp 50.9), 74.4 with the MTP block in fast mode (the default; the output is not token-identical to plain) and 74.4 on the exact path. It reads a 4,096-token prompt at 1,548 tokens/s (llama.cpp 307).

See [docs/SPEED.md](docs/SPEED.md) for the conditions.
- Inkling 2 Mini drafts with its DSpark head on the GPU and decodes with CUDA graphs on one card. Drafting covers greedy requests only and needs `dspark-Inkling-2-Mini-Q8_0.gguf` beside the model (or `KINDI_INKLING_DRAFT`). On an RTX 3080 10 GB (IQ2_M, 12,288 context, greedy), code writes at 56.3 tokens/s with drafting, 41.9 with graphs only and 36.3 in 0.8.

### Server and API

- The server answers the OpenAI Responses API at `/v1/responses`.
- Structured output: `response_format` accepts `json_schema` and `json_object`. A grammar engine with Kindi's own JSON grammar enforces them.
- Chat sessions over HTTP (`/sessions`) and `kindi chat --resume`. `kindi chat` now records sessions by default. It saves each session as one JSON file in `~/.kindi/state/sessions/` (the `state_dir` setting). Use `kindi chat --no-record` to turn it off.
- `kindi caps` reports CPU and GPU capabilities. `kindi io` probes the memory tiers.
- BF16 and FP8 codecs, an Ollama GGUF linker and a stock-parity gate.
- `docs/CONFIGURATION-REFERENCE.md` comes from the code.

### Usability

- The cuda container image runs Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, Ornith-1.5 and the Qwen3.8-27B dense model on Pascal and newer cards with a CUDA 12 driver (525 or newer). These models use a second Python with PyTorch and NVRTC 12.4 in the image. The other models keep the CUDA 10.2 path, which also runs on 470 drivers and Kepler cards. The image is larger: about 3.9 GB compressed (0.8: about 0.8 GB).
- `kindi plan FILE` tells what a GGUF file is before it is downloaded or converted. It reads only the header and the
  tensor table, from a local file or from Hugging Face (`kindi plan ORG/REPO/FILE.gguf`, HTTP range requests). It
  prints the model-family fingerprint (architecture, layer pattern, heads, RoPE, experts, tensor shapes and quant
  types, tokenizer, chat template, MTP and mmproj), the differences from the family's release file, the kernel
  coverage of the family's engine on the card and the CPU, the llama.cpp reference and `kindi verify` status, the
  acceleration level, and the cards that passed the family's gates. `kindi plan --model ...` still places models on
  the cards.
- `kindi convert` stops with the list of tensor types that have no kernel, instead of failing later.
- `kindi verify` keeps its result per file (sha256) in `~/.kindi/verified.json` (`KINDI_VERIFY_CACHE`). On the
  Qwen3.6 / Ornith / Flash-Next / Qwen3.8-27B engine, `kindi serve` runs a file without a llama.cpp reference that
  has not passed `kindi verify` here on the exact path (`KINDI_FAST=0`) unless `KINDI_FAST` is set, and turns MTP
  drafting off when only the MTP block has a tensor type without a kernel.
- The CPU engine runs on CPUs without AVX, AVX2 or F16C (issue #88). The tokens are the same on every tier.
- When another program holds the card memory, Kindi stops with a message that names the program.
- CARDS.md has rows for the K80, M10, P400, P106 and T4 (untested). The installer and `kindi cards` show a "will it work" line for each card.
- RAM fit report for each model ([docs/MACHINES.md](docs/MACHINES.md)).
- Podman works as a second container runtime. New [docs/TUTORIAL.md](docs/TUTORIAL.md). The agent checklist for "cannot connect" and a note on append-only prompts are new.
- `kindi bench` shows the CPU cores and the drafted and accepted counts beside tokens/s.
- Native CuPy needs `cupy-cuda12x[ctk]`.

### Fixes

- A prompt-cache cleanup no longer blocks a request.
- The sampler runs on the card that holds its buffers.
- The Flash-Next self-check no longer fails on a near-tie at the first token.
- `kindi serve` starts in the CUDA image (the 0.8.1 fix).
- The CPU expert kernel for Q6_K down projections gave wrong results. We fixed it.
- The drafter's window cache gave a garbled reply after a long prompt. We fixed it.
- CPU logits no longer depend on the number of threads.
- The exact path (`KINDI_FAST=0`) reads prompts with fp32 GEMMs, so it is slower than fast mode at prompt reads.
- The MTP head or block is off by default on Turing cards (compute capability 7.5), because the drafts gave no gain there. `KINDI_MTP=1` turns it on.
- Kindi now picks the newest NVRTC that the driver supports, and it tries the next one if a kernel build or load fails. Before, some hosts with several NVRTC libraries could not start Qwen3.6-35B-A3B, Ornith or Flash-Next on the card. They stopped with CUDA error 218.
- Flash-Next and the A3B models no longer stop on hosts with about 128 GB of RAM. Kindi now makes the CPU copies of the experts only when they fit. It counts the page-locked experts and tables and keeps 16 GB free. `python -m kindi.memfit flashnext` shows the choice.
- `kindi serve` lists a fine-tune of the Qwen3.6 or Qwen3.8 family under its own name from the GGUF file, not under the release name.
- Inkling 2 Mini: an attention kernel read past a shared table, and the expert buffers were not cleared before the repack. We fixed both. On a second card, 8K prompts gave the same tokens on 20 of 20 runs.
- Long chats with Qwen3.8-Flash-Next, Qwen3.6-35B-A3B and Ornith-1.5 no longer run out of card memory. On a 12 GB RTX 3060, an 11-turn chat with Qwen3.6-35B-A3B grew to 60,256 tokens without an error.
- `/v1/messages` turns thinking off when the request has no `thinking` field or sets `{"type": "disabled"}`, as the Messages API means. `"enabled"` and `"adaptive"` turn it on. Before, a model that thinks by default (Qwen3.6-35B-A3B, Ornith-1.5) thought on every reply to Anthropic API clients.
- Windows: one left click on the tray icon opens or closes the window once, the Server panel shows the full calibration row, `setup.ps1` finds its paths in more install layouts, and `setup.ps1 -Uninstall` without `-Dir` removes the recorded install folder.


### Contributors

Thank you to atimelessrage for #52, #54, #56, #57, #59, #60, #61, #62, #65, #73 and #74. We wrote these changes again in Kindi's code from their pull requests.

## 0.8.1 (2026-11-28)

- Fixes `kindi serve` failing to start in the CUDA image (issue #88).

## 0.8.0 (2026-11-27)

The speed settings below are on by default. Each one keeps an environment variable to turn it off.

- Bonsai 2B, 4B and 9B fuse the Gated DeltaNet and attention setup kernels on one card. In 2,048-token tests, write speed rose from 56.09 to 71.91 tokens/s on the GTX 1080, from 79.52 to 82.55 on the Quadro K1200 and from 220.77 to 241.29 on an RTX 3080. The tokens and final logits matched. `KINDI_DENSE_FUSE=0` turns fusion off.
- Qwen3.8-Flash-Next reads long prompts faster on one Ampere or newer card when its experts are page-locked. On an RTX 3060 server, a 14,064-token prompt read at 870 tokens/s, up from 361 with the 0.8 settings before this change. A 4,601-token prompt read at 454 tokens/s greedy and 504 at T=0.7, up from 345. Write speed changed by -5% to +3%. The profile stages experts early, coalesces uploads and sizes the expert batch to the free card memory. In the default fast mode it also uses fp16 prompt GEMMs, the fused prompt kernels and causal key limits. `KINDI_QXG_PROFILE=0` turns the profile off. `KINDI_FAST=0` keeps the exact prompt arithmetic.
- DeepSeek V4.1 Flash uses a partial sort for top-p sampling. On the RTX 3060 and M4000, sampled write speed rose from 12.37 to 15.61 tokens/s at 4,284 prompt tokens and from 12.84 to 16.49 at 13,779. Read speed and the seeded answers were unchanged. `KINDI_DSV_TOPP_PARTIAL=0` uses the full sort.
- Nemotron 3.5 Lightning batches up to 1,024 prompt tokens on cards that otherwise use 512-token chunks. The GTX 1080 read a 2,048-token prompt at 758.19 tokens/s, up from 647.21. Write speed moved from 86.77 to 85.99. The tokens matched. `KINDI_LT_ADAPT_PREFILL=0` keeps 512-token chunks.
- Run Ternary Bonsai 2.5 27B with its PTQ1_0 GGUF. After `python -m kindi.bonsai25_mtp Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` writes the head into the pack, Ampere and newer cards draft two tokens with it by default. On the RTX 3090, greedy write speed rose from 85-87 to 135-167 tokens/s across two documents at 512 and 4,096 prompt tokens. The tokens matched. `KINDI_SPEC=0` turns drafting off.
- Nanbeige uses an MTP head saved in the pack as `nanbeige-mtp.npz` by default. The output is unchanged. No head is published yet. Set `mtp_head = none` to turn it off.
- Serve and verify Qwen3.8-Flash-Next on the CPU. Prompt chunks of 16 tokens or more use fp32 matrix products and tiled attention, the per-layer embedding table warms in the background, and the thread pool synchronizes per NUMA node. MTP drafting is on for the CPU too and gives the same greedy tokens as plain decoding. On dual Xeon E5-2673 v4 CPUs (20 cores per socket, 40 threads, 8,192 context), 5,870-token prompts read at 82 to 86 tokens/s over HTTP, against 78 to 81 for ik_llama.cpp with the same GGUF file and harness. Write speed is 14.5 to 15.1 tokens/s greedy and 14.4 to 14.8 at T=0.7, against 9.5 to 10.1 and 9.8 to 10.2. `kindi verify` passes with 173 of 174 reference tokens.
- Inkling 2 Mini avoids a host copy when all experts fit on the card. The GTX 1080 test gained 3.9 to 4.7% in greedy write speed against 0.7.2, with the same output.
- The Flash-Next planner accepts Maxwell cards with 8 GB free. The release archive includes the Flash-Next installer and its MTP helpers. The general installer accepts a successful model verification without a speed line.

- Kindi serve answers the Anthropic Messages API at `POST /v1/messages` and `/v1/messages/count_tokens`, on the same
  chat path as `/v1/chat/completions` (text, tools, thinking, streaming, `x-api-key`). Images and documents get HTTP 400.
- Admission limits: `queue_max` (64) waiting requests, then HTTP 429 `server_busy`; `max_body_mb` (32), then HTTP 413;
  an optional per-client `rate_limit_per_min`. `/health` shows them.
- `kindi bench --sample-vram` logs each card's VRAM peak during the run.
- Turing (RTX 20, T4) tensor cores on the `KINDI_TC=1` path with `KINDI_TC_TURING=1`. Off by default.
- The DeepSeek card calibration loads the CUDA driver through the same code as the rest of Kindi.
- Thanks to atimelessrage for #47, #51, #63, #64 and #75. We wrote these changes again in Kindi's code from their
  pull requests. Their #50 and #58 shipped in 0.7.2.

See the [0.8 benchmarks](docs/SPEED.md) for model files, settings and baselines.

## 0.7.2 (2026-11-24)

Everything in 0.7.1 and 0.7.0 stays. This includes Qwen3.8-Flash-Next, AMD RDNA2 support, native Windows, several
requests at once and card placement. Kindi 0.7.2 adds LoRA adapters for the ternary Bonsai models and two fixes from
atimelessrage.

### New

- **LoRA adapters.** `kindi --lora FOLDER serve` loads a PEFT adapter and runs the model with it. The folder holds
  `adapter_config.json` and `adapter_model.safetensors`. The tensor names can be Hugging Face Qwen3.5 names or GGUF
  names. Kindi folds the adapter into the rotated activations once, at load. No extra rotation runs for each token.
  Kindi stores the converted adapter in the pack, and you can name it again by its hash. An adapter on a projection
  adds one small kernel after each adapted product. Kindi merges adapters on `ssm_alpha` and `ssm_beta` into the
  float weights at load. They cost nothing for each token. The embeddings and the output head are not adapted.
  - On a Quadro K1200 with the 4B and a rank-16 adapter, the adapter costs 2.15 ms for each token. The model writes
    35.9 tokens/s. Without an adapter it writes 39.6 tokens/s.
  - The K420 test used a random rank-32 adapter on all 12 module types. Kindi gave the same tokens as the float
    Hugging Face and PEFT reference in 240 of 240 teacher-forced tests. The largest logit difference was 0.003.

### Fixed

- Kindi reads pack and cache JSON files with `kindi.jsonio.load_json`, which closes the file. On Windows, an open file
  could block a `kindi convert` or a cache rewrite that ran at the same time. Thank you to atimelessrage (PR #50).
- Every error from `kindi serve` and `kindi route` has the OpenAI error body (`{"error": {"message", "type", "param",
  "code"}}`), also in streams. The 404, 405 and 422 answers of the web framework use it too. A `messages` value of the
  wrong type gives a 400 with `param` `messages`, in place of an HTTP 500. Thank you to atimelessrage (PR #58).

## 0.7.1 (2026-11-23)

0.7.1 keeps everything in 0.7.0 (Qwen3.8-Flash-Next, AMD RDNA2, native Windows, several requests at once and card
placement) and adds three changes and one model. Flash-Next now drafts for sampled requests. The CPU engines use one
thread for each physical core. A new check finds the warp-shuffle mistakes that hung kernels on RTX 20, 30 and 40
cards. Kindi also runs Inkling 2 Mini.

### New

- **Inkling 2 Mini** (Thinking Machines Lab), experimental. `kindi convert` accepts the IQ2_M GGUF (about 7.5 GiB),
  and `kindi serve` runs it with its chat template, streaming, thinking levels, tool calls, the sampling values from
  the GGUF and prompt reuse. All 3,072 experts fit in VRAM on an 8 GB card. The
  server answers one request at a time for this model: a second request waits for the first. On a GTX 1080 (8 GB,
  full VRAM) it reads a 512-token prompt at 120.9 tokens/s and writes at 19.8 tokens/s with a 2,048-token context.
  On an RTX 3080 10 GB, a context of 32,768 tokens fits.
- **Drafting for sampled requests in Flash-Next.** A request with temperature above 0, top-k, top-p, min-p or a
  repeat penalty now drafts with the MTP head. Each draft is kept with the probability that plain sampling gives
  that token, so the distribution of the output does not change. Greedy requests keep the 0.7.0 stream exactly.
  `KINDI_FN_DRAFT_SAMPLED=0` turns it off.
- **One CPU thread for each physical core.** Where Kindi picks CPU threads itself (the dense CPU engines, the
  Flash-Next expert pool, the DeepSeek expert pools), it takes one logical CPU for each physical core. Environment
  settings still override it. On a Ryzen 9 7940HS, 8 threads decode at 11.5 tokens/s and 16 threads at 10.0 to 10.8.

### Fixed

- Inkling 2 Mini hung on RTX 20, 30 and 40 cards (compute capability 7.0 and later) because two warp shuffles named
  lanes that never reach them. Both shuffles now name the lanes that run.
- `tools/check_warp_masks.py` lists every warp shuffle and barrier under a condition that changes inside a warp and
  fails on any that is not reviewed. The release checks run it. The expert kernels now stop with a clear error when
  a model has a shape they cannot handle, in place of a hang.
- The native Windows package stays at 0.7.0: 0.7.1 has no new Windows build.
- `install.sh` and `kindi cards` stop with a clear message when the NVIDIA driver and library versions differ, and
  `install.sh` names the package when `apt-get` cannot install Docker or the NVIDIA container toolkit. It no longer
  takes an `nvidia` runtime entry in `daemon.json` for an installed toolkit.


## 0.7.0 (2026-11-22)

0.7.0 adds Qwen3.8-Flash-Next, a 125B mixture-of-experts model that runs on one 8 GB card. It also adds AMD RDNA2
support, native Windows with a tray monitor, several requests at once and card placement. Every number is from the
default install. Each comparison uses the same card, model file and context.

### New

- **Qwen3.8-Flash-Next** (about 125B parameters, about 6B used for each token;
  [docs/FLASHNEXT.md](docs/FLASHNEXT.md)). `install.sh --model flashnext` installs ISTA-DASLab's GSQ-RCO IQ3_S file.
  The dense layers, the output head and the most used experts run on the card. The other experts run on the CPU from
  host RAM, and the card's and the CPU's expert kernels give the same bits. Most experts stay in host RAM, so about
  96 GB of RAM or more is recommended. On hosts with less than about 128 GB, set `KINDI_QXG_PLE_LOCK=0`. The server is
  Kindi's OpenAI server with streaming, thinking, tool calls and prompt reuse. `/health` reports the experts on the
  card and the card hit rate. The installer fetches the MTP head from Qwen's release by byte range and converts it on
  your computer (Qwen Community License 1.0; `--no-mtp` leaves it out). `kindi verify` checks the exact path against
  a reference run of the same file (174 of 174 tokens).
  - Speed on one RTX 3060 12 GB with two Xeon E5-2673 v4: it writes 39.4 tokens/s (three runs, new chats). It reads
    489 tokens/s at 4K and 465 at 16K.
  - Three speed features are on by default. Fast mode skips the lowest-ranked CPU expert picks; `KINDI_FAST=0` gives
    exact output, and kbench gives 62 of 65 tasks in both modes. Drafting with the MTP head can differ from plain
    decoding at near-ties below compute capability 8.0; `KINDI_FN_DRAFT=0` gives exact output. The dense layers use
    8-bit integer inputs; `KINDI_QXG_IDENSE=0` gives the float path (kbench: 62 of 65 against 61 of 65).
  - Maxwell and Pascal cards work from compute capability 5.0. Where a card has no `dp4a`, the kernels use exact byte
    products. Kindi loads a cubin for the card, with a PTX fallback. Below compute capability 7.5 the installer picks
    a CUDA 12.x PyTorch build.
  - A Quadro M4000 8 GB (Maxwell) as the only card, with the same CPUs, writes 13.1 tokens/s and reads 4K at 54.7.
    llama.cpp on the same card and file writes 5.4 and reads 4K at 34.2.
- **AMD RDNA2** (gfx1030 to gfx1036; #28). The int8 dot product uses gfx103x's signed dot4, which is exact. The HIP
  kernels compile for gfx1030, and the plan engine runs there. On a Radeon PRO W6800 32 GB, `kindi verify` passes on
  the Ternary Bonsai 2B, 9B and 27B. At 8,192 tokens of context the 27B reads 506 tokens/s and writes 38.8.
  llama.cpp with the same file and q8_0 K/V reads 263 and writes 33.4.
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md) has all the rows.
- **Kindi for Windows.** `kindi.exe` runs natively with its own Python, CuPy and NVRTC. It needs no WSL and no
  `CUDA_PATH`. Kindi Monitor is a tray app with a dashboard window. It shows write and read speed, prompt progress,
  cache hits, context, slots, card memory, utilisation, power, temperature, clocks, host RAM and CPU. It also starts,
  stops and restarts the servers on the PC and selects the model. We tested it on Windows 11 with an RTX 3080, and
  `kindi verify` passed on the 2B and the 27B from the package. `/health` has `slots`, `last` and the card's id.
  Native Kindi loads `nvcuda.dll` itself (#4).
- **More than one request at a time** (`kindi serve --slots N`, config `slots`; #22). The plan engine with the
  tensor-core plans keeps N conversations on one card. Each has its own K/V cache, recurrent state and prompt cache.
  One pass writes one token for every writing conversation, so they share the weight reads. Prompts are read one
  chunk at a time between the passes. Greedy output is the same as when a conversation runs alone (checked token for
  token on the 2B and the 27B). The default stays one request at a time.
  - On an RTX 3080 with `--slots 8`, one pass writes 396 tokens/s in all with the 27B (one slot: 70). It writes 2,852
    with the 2B (one slot: 481).
  - Through the server with `--slots 8`, the 27B finishes 16 requests of 256 tokens at 134 tokens/s in all. The
    default gives 52. One request alone runs as fast as without slots.
  - It works on one card with `KINDI_TC=1` for now ([docs/CONFIGURATION.md](docs/CONFIGURATION.md)).
- **VRAM auto-split on two cards** (`KINDI_TP_SPLIT`, default `auto`). Sometimes the halves of the 27B leave less room
  for the context on one card. Then the other card takes a larger part of the FFN and the output head, so both cards
  keep the same room. On two RTX 3080s with 5 GB taken on one, the context grows from 75,008 to 166,656 tokens
  (tensor cores: 66,816 to 147,968). Cards that fit the context with the halves keep them.
- **Card inventory, placement and one front door** ([docs/INSTALL.md](docs/INSTALL.md)). `kindi cards` lists every
  card with its compute capability, memory, free memory, PCIe link, bandwidth and driver. It says whether Kindi can
  use the card, or why not. `kindi plan` places models on the cards and writes `~/.kindi/plan.json`, so no card is in
  two servers. It uses the fastest card as DeepSeek's main card. It splits a model over two cards by free memory when
  one card is too small. It puts DeepSeek's hot experts on all spare VRAM. `install.sh --place "dsv41:0+" "27b:3"`
  and `--plan FILE` install a placement. With two or more servers, `kindi route` is one OpenAI endpoint. It sends
  each request to the server of its `model`.
- **DeepSeek V4.1 Flash: streamed experts** (`KINDI_DSV_EXPERTS=stream`, the installer's nvme profile). Kindi reads
  only the routed experts of each call from the model file. It uses direct I/O with many reads in flight and a RAM
  expert cache of fixed size. The cache pins the most used experts and prefetches the predicted experts of the next
  two layers. The results are the same bits as the mmap mode. We have not measured speeds on NVMe drives yet
  ([docs/DEEPSEEK.md](docs/DEEPSEEK.md#streamed-experts)).
- **DeepSeek V4.1 Flash: edits far back in a conversation.** The engine copies the window ring to host RAM every
  1,024 positions (about 11 MB each). A request that changes the conversation more than one prompt chunk back
  resumes at the nearest copy. Before, it read the whole prompt again
  ([docs/DEEPSEEK.md](docs/DEEPSEEK.md#edits-far-back-in-a-conversation)). On a 24,386-token conversation with
  message 6 edited, the read takes 228.2 s instead of 256.1 s, and the answers are the same. The first build crashed
  in the ring save, and we fixed it (`tools/dsv41_ring_test.cu`).
- **`tool_choice` and `response_format`** (#38). Kindi now honours them or refuses them with a clear 400 error.
  `required` and a named function force a tool call on Ternary Bonsai. The other engines, `json_object` and
  `json_schema` return the 400. `KINDI_RESPONSE_FORMAT=ignore` gives the old behaviour.

### Fixed

- `install.sh` checks for `tmux` and prints the install commands. Before, a missing `tmux` ended it silently (#41).
- `install.sh --model` is not case sensitive. The CPU engine offers the 4B and the 9B with RAM checks, not only the
  2B (#45).
- Docker no longer runs out of memory with a long context (#40). Kindi counts the container's cgroup RAM limit and the
  parent limits. It does not count clean page cache as used. It skips a saved turn whose K/V copy does not fit in
  host RAM. (PR #48 by atimelessrage, plus our changes.)
- Gemma-4 gives pinned host memory back after the weight upload and when the prompt cache drops copies (#44).
- A tokenizer pack with a missing piece fails at load with a clear error (PR #49, atimelessrage).
- MTP mode A drafts one token by default (PR #72, atimelessrage). Hadamard-4096 packs use the exact tensor-core
  activations by default (the `tc_hp_for` default of PR #76, atimelessrage).
- A container started without `--gpus` ran the CPU engine without a word. It now prints a warning, and `/health` has
  `device`. DOCKER.md has recipes for LAN access (B11), Podman and NAS.
- Kindi Bridge says "For Kindi 0.7.0" and lists DeepSeek, Lightning and DSpark as supported. It takes a server for
  Kindi only when `/health` or `/v1/models` says so (B9).
- The DeepSeek server stops cleanly on SIGTERM and SIGINT. The request in progress finishes, then the exit handlers
  run (B17).
- A new tokenizer test covers Cyrillic, Greek, Arabic, Hebrew, Devanagari, Thai, CJK, Korean and emoji. It found no
  fault (B13).
- Not fixed: B1 (the web UI sends the locale `en_US`). We found no locale code in Kindi or Bridge, and we wait for the
  reporter's request. B12 (pi did not connect) does not reproduce with the `models.json` provider. pi's built-in
  OpenAI provider sends to api.openai.com, as DOCKER.md says.
- A weight pack whose files change after `kindi convert` is now caught (B16). `kindi convert` records each file's size,
  a fast hash and its sha256 in `kindi_pack.json`; every start checks the sizes, `kindi verify` and every build of the
  5-trit cache check the sha256, and a mismatch names the file. A cache made from other weights is made again. On a
  test host a pack's `bcodes.bin` had changed in place, and every new cache made from it gave wrong tokens with no
  message. Packs made before 0.7.0 have no record and are used as before (`kindi convert --force` adds it).
- The 2B on tensor-core cards with its MTP head (the installer's profile for RTX 30 cards and later) stopped at start
  with `cuGraphAddKernelNode failed (1)` since 0.5.0: the head's fold launch missed one argument (B18). It starts and
  passes `kindi verify` again.
- Two cards (27B, tensor parallel) on cards with many SMs (an RTX 3080): with the 2-bit weights (`KINDI_G5=0`), the
  output head was split into column parts that were never added, so every token was 0 and `kindi verify` failed.
- The installer asks each NVIDIA card on its own. A card whose `nvidia-smi` query fails (exit 14, "infoROM is corrupted")
  gets a warning and its compute capability from the card name; the other cards stay. Before, one such card made the
  installer report no NVIDIA GPU and install for the CPU.
- The DeepSeek installer (`tools/install_dsv41.sh`) picks the ram profile from 496 GiB of RAM, the measured need (the
  466 GiB model in the page cache, the server's 11 GiB and 18 GiB for the system). Before, it asked for 560 GiB, so a
  512 GB build got the nvme profile. It now prints the RAM it found and the RAM the profile needs.
- Blocking sync is off by default with the 580 driver (CUDA 13.0) and later, where it cost 5 to 15% of the write
  speed (#30). On an RTX 3080 with the 580 driver, the 2B writes about 11% faster. `KINDI_BLOCKING_SYNC=1` or `0`
  still decides. The installer's tensor-core profile keeps blocking sync on, as before.
- On native Windows, Kindi loads the CUDA driver from `nvcuda.dll` (#4). The prompt buffer of the 5-trit models is
  sized from the card's own weights, which gives back context that 0.4.0 took (#4). Not tested on native Windows yet.
- `kindi bench` logs the positions it measures and the ones that do not fit the context, and it measures the deepest
  position that fits. Before, positions past the context were dropped without a word (#33).
- `KINDI_P100_FP16_PROMPT=1` on a card whose cuBLAS cannot run the fp16 product (an RTX 3080 with CUDA 10.2) keeps
  the normal prompt path, with one warning. Before, a long prompt gave HTTP 500.
- Nemotron 3.5 Lightning reads `<think>`, `</think>`, `<tool_call>` and `<tool_response>` (and its closing tag) as
  one token each, as the model was trained (B19). Before, they were split into text pieces, as llama.cpp does with this
  GGUF. Prompts are 3 to 21 tokens shorter, and thinking replies follow the model's usual form. `KINDI_LT_ADDED_TAGS=0`
  restores the old split.
- A new test checks the tokenizer and the streamed text on Cyrillic, Greek, Arabic, Hebrew, Devanagari, Thai, CJK,
  Korean and emoji. No fault was found.

- **AH-Nanbeige4.3-33B on Volta (Tesla V100, sm_70)**: a prompt path of its own (#25). The prompt products run on the
  fp16 tensor cores (mma m8n8k4) and give the int32 dots of the int8 tensor-core kernels, so the products are the same
  bits as on sm_80 and later cards; the prompt attention also runs on the tensor cores. On one V100 32 GB the 33B reads
  566 tokens/s at 512 tokens and 474 at 16K (before: 144 and 106), and on two cards 1,015 at 8K. `kindi verify` of the
  33B now passes on Volta; before, one prompt differed from llama.cpp at a close margin. `KINDI_NB_VOLTA=0` gives the
  old path ([docs/CARDS.md](docs/CARDS.md)).

### Thanks

- atimelessrage contributed four pull requests to 0.7.0. They add the container RAM limit (#48), the tokenizer pack
  check (#49), one MTP draft by default (#72) and exact tensor-core activations for Hadamard-4096 packs (#76).
- The reports and tests that shaped this release came from epscheel, JugglerMaster, vntgeai, rojecas, kidkal,
  scuderiapk, ggeorgovassilis, Immac, exolvo, Rares14324, maximhausleiter and PlagaMedicum.
- Thank you to the Qwen team at Alibaba Cloud for Qwen3.8-Flash-Next and its MTP head. Thank you to ISTA-DASLab for
  the GSQ-RCO IQ3_S GGUF that Kindi runs. The README Acknowledgements name the other model sources.
### Docs

- CARDS.md: why `KINDI_TC=1` can end `kindi verify` prompt 1 early (#31). Its 8-bit activations move the logits by up
  to 0.15, and llama.cpp's own top two at those tokens differ by 0.0064 and 0.0105, so it is a near-tie.
  `KINDI_TC_HP=1` passes all four prompts (on an RTX 3080 it writes about 4% slower).
- CARDS.md: the GeForce GTX 1650 SUPER, 4 GB (Turing, sm_75), a user report (PR #24).
- CARDS.md: the Tesla V100 32 GB (Volta, sm_70), measured on one and two cards, with llama.cpp on the same cards.

## 0.6.1 (2026-11-16)

### Fixed

- The 2B with its MTP head on tensor-core cards stopped at start with `cuGraphAddKernelNode failed (1)`, and
  `kindi verify` failed. A kernel that the MTP head uses got one more argument in 0.5.0, and the MTP head did not pass
  it. Affected: 0.5.0 and 0.6.0, the installer's setup "Ternary-Bonsai-2 2B" on an NVIDIA card of compute capability
  8.0 or later with 9.5 GB or more (RTX 3060 12 GB, 3080, 3090, 40 series, A100), chosen with `--model 2b`,
  `--config` or the setup list (the recommended setup on these cards is the 27B, which does not use the MTP head), and
  any setup that sets `KINDI_MTP_HEAD` or `KINDI_SPEC_DRAFT_HEAD` by hand. The 2B, 4B, 9B and 27B without an MTP head
  were not affected.
- When a CUDA graph cannot be built, the error names the node, its grid and block, and the number of arguments.

## 0.6.0 (2026-11-12)

### New

- **DeepSeek V4.1 Flash is a supported model** ([docs/DEEPSEEK.md](docs/DEEPSEEK.md)). It uses one CUDA card with
  12 GB or more and host RAM for the experts. A second card can hold hot experts. It drafts with DSpark and saves its
  prompt cache.
  - On one RTX 3060 12 GB, a Quadro M4000 as the expert card and two Xeon E5-2673 v4 CPUs, Kindi writes 18.7
    tokens/s with DSpark (the default). It reads a real-text prompt at about 95 to 100 tokens/s.
  - `tools/install_dsv41.sh` checks the host and picks a profile. The big-RAM profile is measured. The NVMe profile is
    experimental, and we did not measure it yet.
  - The script downloads the files and checks their sha256. It writes a systemd service. It does not replace an
    existing service without `--force`.
  - `python -m kindi.dsv41 verify` checks 20 prompts of 64 tokens against the reference. The gate is 98.5% top-1
    agreement. Each miss must be a near-tie, with a top-2 gap of 0.75 or less.
  - The default numerics are DeepSeek's own FP8/FP4 rounding. `--flags 160` uses the rounding of the reference.
- **Nemotron 3.5 Lightning 30B-A3B (ternary).** Kindi has a backend for Nota AI's ternary version of NVIDIA
  Nemotron 3.5 Lightning 30B-A3B (GGUF by boro64, Q2_0). Use `kindi use lightning-30b`. The model has Mamba-2,
  mixture-of-experts and attention layers. On an RTX 3080 at 190 W, Kindi writes 310 tokens/s at 512 tokens and
  277 at 32K (llama.cpp 202 and 182). It reads a 32K prompt at 3,777 tokens/s (llama.cpp 2,138). On an RTX 3090
  at 220 W, it writes 341 tokens/s at 512 tokens (llama.cpp 284). On a GTX 1080 with 8 GB, 95 of the 128 experts
  of each layer are on the card, and Kindi writes 75 tokens/s after a text prompt of 512 tokens (llama.cpp, with the experts of 9 layers on
  the CPU: 4.7). On a Quadro K6000, it writes 61.9
  tokens/s and reads 206 tokens/s at 512 tokens (llama.cpp 35.1 and 165). The server supports chat, streaming, the thinking block and tool calls.
  [docs/CARDS.md](docs/CARDS.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) give the numbers. The weights are
  not part of Kindi; their licence is OpenMDW 1.1.
- **Host-memory experts.** On cards with less than 10 GB, the least used experts of the Lightning model stay in
  host memory. The card reads them over PCIe. During generation, each layer keeps its last used host experts in 10
  slots on the card (`KINDI_LT_DCACHE`), so an expert that the next token uses again is
  not read again. On an RTX 2070 SUPER (8 GB, PCIe 3.0 x16), Kindi writes 116.4 tokens/s after a 512-token text
  prompt and 120.3 after 8K (llama.cpp on the same card, with the experts of 12 layers on the CPU: 113.5 and
  111.8), and reads 2,121 tokens/s (llama.cpp 1,137).
- **Nemotron 3.5 Lightning is a supported model.** The installer offers it (`--model lightning`) on NVIDIA cards
  with 6 GB or more from the GTX 10 series on, on the Tesla P100 and on the 12 GB Kepler cards, after the 27B. The
  default context is 32K.
- **One mixture-of-experts placement for every MoE engine** (`kindi/moe.py`). It decides which experts of which
  layer go to the card, to host memory and (for the DeepSeek engine on hosts with little RAM) to the disk, from
  measured pick counts (`kindi/lightning-experts.json` now has them). With host experts, the card slots go to the
  most used experts over all layers. `KINDI_MOE_WEIGHTED=0` keeps the same count in each layer.
- **The DSpine drafter for the 27B** ([docs/DSPINE.md](docs/DSPINE.md)). It is a block drafter that reads five
  layers of the 27B. Its weights are Apache-2.0. The output is the same as plain decoding.
  - RTX 3080 at 190 W, context 32768: DSpine writes 115.5 tokens/s and accepts 3.10 tokens per pass.
  - The installer downloads DSpine for the 27B on tensor-core cards. `KINDI_SPEC=auto` uses it. `--no-dspine` keeps
    the 2B drafter.
- **Exact token counts and the real context.** New endpoints: `/v1/tokenize` and `/v1/detokenize`. With
  `"dry_run": true`, a request gives the exact `prompt_tokens` and does not generate. `/v1/models` gives the context
  limit (`max_model_len`, `meta.n_ctx`). A prompt that does not fit gets an HTTP 400 at once, with the code
  `context_length_exceeded`.
- **Progress during long reads.** A stream gets a `: kindi progress {...}` comment every 10 s. A client that does not
  stream can ask for keep-alive spaces with `kindi_keepalive`.
- **A save after each turn.** The server writes the state to the disk in the background after each answer. A restart
  does not lose the turn. DeepSeek in thinking mode saves the state before `<think>`.
- **Conversations by session.** Send the `X-Kindi-Session` header, or `kindi_session` or `user`. When the cache is
  full, older states of a session go before the newest states of other sessions. The DeepSeek server keeps 2 to 4
  conversations in RAM with `--slots N`.
- **Priority.** A request is chat (the default) or background (`kindi_priority`, `X-Kindi-Priority`). Chat goes
  first. A background read stops between chunks for a chat request. Then it continues from the cache, and the answer
  does not change.
- **DeepSeek sampling.** The server uses temperature, top_p, top_k and min_p. DSpark drafts for sampled requests too,
  and the output has the distribution of plain sampling. A repeat guard is on by default.
- **`/health` reports drafting:** the method, the drafter, and the drafted and accepted tokens of the last request.
- **`install.sh --lan`** serves the local network. It makes an API key in `~/.kindi/api-key` and gives the key to the
  container in an env file. `--api-key K` sets the key. `--lan` is off by default.
- **Kindi Bridge in the installer.** It is optional: `--with-bridge`, `--no-bridge` and `--bridge-source D`, and
  `-WithBridge` on Windows. Bridge 0.6.0 shows the Kindi servers and their features. Its menus are Agents, Schedule,
  Kindi, Files, System, View and Help. The manual has a Kindi Bridge chapter. Bridge is AGPL-3.0, as Kindi is.
- **AH-Nanbeige4.3-33B with an 8-bit K/V cache.** The new default is `kv_cache auto`. It uses f16 when the model and
  the f16 cache fit at the chosen context. Otherwise it uses q8_0. Both caches pass `kindi verify`. The q8_0 check
  counts the tokens up to the first difference from the f16 reference. Kindi keeps 475 of 586 tokens.
- **Kindi on Windows 10 and 11 with one PowerShell command** (`install.ps1`, [docs/WINDOWS.md](docs/WINDOWS.md)).
  - The installer checks the PC: x86-64, the Windows build, virtualization, RAM, the GPU driver and the proxy.
  - It turns on WSL2 if it is off. After the restart, it continues by itself.
  - It makes a WSL2 distribution only for Kindi (Ubuntu 24.04 from Canonical, sha256-checked). It does not change your
    other distributions.
  - It uses Docker Desktop if you have it. If not, it installs Docker Engine and the NVIDIA container toolkit in the
    Kindi distribution.
  - It checks that the GPU reaches WSL2, and it runs `install.sh` inside. Then it checks the server on
    `http://localhost:8093` from Windows.
  - It adds the Kindi Console (status, chat, logs, API settings), a shell item, an uninstall item and a Settings > Apps
    entry.
  - AMD GPUs use the CPU engine on Windows, because WSL2 has no `/dev/kfd`. A native Windows build is not in 0.6.0.
- **`install.sh` under WSL2.** It finds `nvidia-smi` in `/usr/lib/wsl/lib`. It says that the RAM is the RAM of the
  WSL virtual machine. It does not make kernel changes (gpu-unlock, the 780M option). It uses the GPU support of
  Docker Desktop.
- **The model on the first start of a Kindi container.** Set `KINDI_MODEL` to a model id or to a GGUF file in the volume. The container
  downloads the model and checks its sha256. It builds the pack once into `/data/packs/<name>` and uses it again at
  the next starts. Two containers on the same volume build it once. `KINDI_VERIFY_ON_START=1` runs `kindi verify`
  once for each pack and kind of card.
### Changed

- DeepSeek: the card does its part of each layer in fewer steps, and some kernels run at the same time. The card
  time for each token goes from 34.6 to 24.1 ms. The output does not change, bit for bit.
- DeepSeek: DSpark calculates the cost of a draft from the experts that all the drafted tokens use together. This
  is on by default. The output does not change.
- The images run as the user 1000:1000, not as root. With rootless Docker, the installer now uses `-u 0:0`.
- The CUDA image does not have the CUDA static libraries, NPP and nvJPEG. Kindi does not use them.
- Drafting on the tensor-core path uses `KINDI_FD=1` when `KINDI_FD` is not set. With `0`, a drafted answer could be
  different from plain decoding at near-ties. 0.5.0 had this too. The profiles of the installer already set `1`.
- The installer names more cards correctly with the 470 driver. The Maxwell Quadro M cards are compute 5.2 (it
  printed sm_50). The Tesla P100 is sm_60 (it guessed 6.1). The A100 is sm_80 (it matched a Maxwell pattern).

### Fixed

- DeepSeek: when `max_tokens` or the context stopped a reply in its tool calls, the server sent the raw tool-call
  markup as text. Now the reply has `finish_reason` "length", the complete calls, and the cut call with the start
  of its arguments, as in the OpenAI API. A request without `max_tokens` can use the remaining context (the limit
  was 4096 tokens).
- Lightning on 8 GB cards with host experts stopped with "out of memory" at the decode slots (an RTX 2070 SUPER):
  the plan's reserve of 350 MB did not cover what the plan does not count. The engine now frees everything, keeps
  free what the failed allocation was short of (plus 96 MB), and plans again (up to 3 times). `kindi verify` passes
  on the RTX 2070 SUPER.
- Tool calls of the Lightning server: one call per reply unless the request asks for `parallel_tool_calls` (the
  model could write the same call 20 times, 3,000+ tokens), a repeated call ends a parallel reply, a call cut by a
  stop token is closed and parsed (a call without a required parameter is still dropped), the slips
  `<parameter=name=value>` and `</function_call>` are read, a `<tool_call>` quoted in backticks is text, and a call
  of a tool that the request did not offer (the chat template's example call) is not returned. 57 of 60 test
  requests come back as correct calls (`tools/lt_tooltest.py`, 5 rounds), without the long repeated-call replies.
- Sampled speculation used the temperature before top-p, and it did not use min_p. So the server turned drafting
  off for min_p requests. Now plain and speculative sampling use one distribution (#32).
- On native Windows, the host RAM read 8 GiB, so the checkpoint budget was too small (#4).
- A parked conversation was removed at once when the cache was full (#26).
- `install.sh --dry-run --yes` waited for a sudo password on a computer without Docker.
- The sampled DeepSeek path gave HTTP 500.

### Thanks

- The Nemotron 3.5 Lightning backend was started by the work of slavalevski-tech
  ([github.com/slavalevski-tech/kindi](https://github.com/slavalevski-tech/kindi)). slavalevski-tech first ran this model on Kindi
  and shared that backend under the Kindi CLA 1.1. That work set the scope of the backend. The Kindi code is a new
  implementation ([docs/dev/LIGHTNING-CLEANROOM.md](docs/dev/LIGHTNING-CLEANROOM.md)). Thank you.

### Not in 0.6.0

- Gemma 4 31B Dense: Kindi was not faster on the same cards (two RTX 3080s).
- Qwen3.8-Flash-Next on many cards: moved to 0.7.0.
- The RTX 20 speed work: moved to 0.8.0.

### Container images (added on 2026-11-12)

- Ready-made images are on GitHub's container registry ([docs/CONTAINERS.md](docs/CONTAINERS.md)): `ghcr.io/ahtx/kindi:0.6.0-cuda`, `ghcr.io/ahtx/kindi:0.6.0-rocm6`, `ghcr.io/ahtx/kindi:0.6.0-rocm7`, and the
  moving tags `cuda`, `latest`, `rocm6`, `rocm7`. Each image passed `kindi verify` on a real card before it was published: `0.6.0-cuda` on NVIDIA GeForce RTX 3080; `0.6.0-rocm6` on AMD Radeon Graphics (with HSA_OVERRIDE_GFX_VERSION=11.0.2); `0.6.0-rocm7` on AMD Radeon 780M Graphics (RDNA3, run with HSA_OVERRIDE_GFX_VERSION=11.0.2).
- `compose.yaml` and `compose.amd.yaml` start a server with Docker Compose or podman-compose, without a clone or a build.

## 0.5.0 (2026-11-09)

### New

- **The NVIDIA CMP 170HX (GA100, sm_80) is a supported card.** The board that we measured has 40 GB of HBM2e
  (device id 0x2082) on PCIe gen4 x16, and its FP32 FMA rate is not limited. Kindi writes faster than llama.cpp on
  the same card for the 27B (one and two cards) and for AH-Nanbeige4.3-33B IQ3_XXS (one and two cards, up to 32K
  tokens of context). We did not test the CMP 170HX board with 8 GB.
  [docs/CARDS.md](docs/CARDS.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) have the numbers.
- **The b2 weight copy (sm_80).** On sm_80 cards with 20 GB or more, the decode products read a second copy of the
  ternary weights with 2 bits for each digit. Each mma register then needs one logic operation instead of the
  five-trit decode. The products are bit-identical. The copy is 1.29 times the size of the weights. `KINDI_TC_B2=0`
  turns it off.
- **The 4B on the tensor-core path.** Widths that are not a multiple of 1024 (the 4B: 2560) use padded units. On an
  RTX 3080 at 190 W, the 4B writes 258 tokens/s at 512 tokens (the single-card engine: 118).
- **The AMD Radeon 840M (RDNA 3.5, gfx1152) is a supported graphics unit.** It is the graphics unit of the Ryzen AI 5
  340. ROCm runs it natively, without `HSA_OVERRIDE_GFX_VERSION`. On the same computer and with the same model files,
  Kindi writes faster than llama.cpp for the 2B, 4B, 9B and 27B, at 512 and 8K tokens, and it reads the 27B faster.
  [docs/CARDS.md](docs/CARDS.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) have the numbers.
- **AMD Radeon 8060S (Strix Halo, Ryzen AI MAX+ 395, gfx1151).** Kindi runs the 2B, 4B, 9B and 27B on it, and
  `kindi verify` passes on all four. On the same computer and with the same model files, Kindi writes and reads
  faster than llama.cpp for all four models, at 512 and 8K tokens. [docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the
  numbers.
- **The `kindi-rocm7` image for RDNA 3.5.** The installer finds gfx1150, gfx1151 and gfx1152 graphics and builds
  `kindi-rocm7:0.5.0` (`docker/Dockerfile.rocm7`: ROCm 7 with HIP 7.16 and CuPy 14.2.0). These graphics units do not
  need `HSA_OVERRIDE_GFX_VERSION`. The installer offers the 27B, 9B, 4B and 2B on them. We did not measure Strix Point
  (gfx1150). RDNA3 graphics (gfx1100-gfx1103, the Radeon 780M) keep the `kindi-rocm` image (ROCm 6.3.3).

### Changed

- The new decode defaults (128-position flash-decode chunks, 4-warp product blocks and the one-pass RMS fold on
  cards with 80 SMs or more, the thread-per-element SiLU fold, NVRTC's own `expf` in the tensor-core kernels) are on
  for sm_80 and sm_86 only. Other cards keep the 0.4.0 behaviour until we measure them. `KINDI_TESTED_CC` adds a
  compute capability (for example `8.9`).
- The bank-free IQ3_XXS codebook of the 33B decode is on for sm_80 only (on an RTX 3090 it was 14% slower).
- `kindi verify` counts a first difference as a tie when llama.cpp's own top-2 gap there is under 0.01 nats, or when
  another llama.cpp run of the same file gives Kindi's token. This is the rule of the 33B backend. The 4B and 27B
  references have the gaps (`tools/bonsai_gaps.py` makes them from a running llama-server).
- Weights go to the card with a plain synchronous copy (a large pinned staging buffer failed on hosts with little
  free memory).
- On AMD graphics, the GEMV configurations are set for each graphics unit (the Radeon 780M and the Radeon 840M).
  Kindi times the configurations at start on other AMD graphics units. On AMD, a row-parallel product uses 8 column
  splits at most, because 16 splits changed the 27B output on the 840M.
- On the Radeon 8060S (gfx1151), the 2B, 4B and 9B use the plan engine, with GEMV kernels and settings for this
  unit. Kindi waits for the graphics unit in a loop instead of a blocking wait (the blocking wait woke late at
  random). `KINDI_BLOCKING_SYNC=1` keeps the blocking wait.
- The installer finds AMD graphics on computers and containers without `lspci`.
- Kindi copies the weights to the card in pieces, one tensor at a time. The host does not keep a full copy of the
  weights. A computer or container with 2 GB of free memory can load the 9B and the 27B.

### Fixed

- The 9B on the tensor-core path stopped with an illegal memory access (the embedding fold had a 1024-value buffer
  for Hadamard blocks of 4096).
- The 9B on the tensor-core path differed from llama.cpp at prompt 1 token 36 with Kindi's own `expf`; it is
  token-exact with NVRTC's `expf`.
- The 9B on AMD graphics gave wrong output (`kindi verify` FAIL). A barrier in the embedding kernel was inside a
  condition, so on AMD the waves did not wait for each other. The 9B is now token-exact on the Radeon 780M and 840M.
- On AMD graphics, prompts were read one token at a time when the weight cache had no lane-layout copy (Radeon 780M,
  27B: 10.8 tokens/s). Kindi now makes the missing copy (105 tokens/s).

## 0.4.0 (2026-11-04)

### New

- **Speculative decoding by default on tensor-core cards.** On NVIDIA sm_80 and later, the installer sets
  `KINDI_SPEC=auto`. The 27B uses the 2B as its draft model: k=2 below 1K tokens of context, k=3 from 1K. On an
  RTX 3080 at 190 W, the 27B writes 1.46 times as fast at 512 tokens of context and 1.82 times as fast at 8K. The
  output is the same as without speculation. [docs/MTP.md](docs/MTP.md) gives the measurements.
- **An MTP head for the 2B.** `kindi-mtp-2b-v1.npz` drafts tokens for Ternary-Bonsai-2-2B, up to 8K tokens of context
  (about 1.1 times as fast). The installer downloads it from
  [Hugging Face](https://huggingface.co/ahtx/kindi-mtp-heads) and checks its sha256.
- **The Tesla P100 (sm_60) is a supported card.** The 27B writes 36.0 tokens/s on one P100 (SXM2, 300 W) at 512 tokens, against
  18.7 for llama.cpp on the same card. A new fp16 prompt path is on by default for sm_60 (`KINDI_P100_FP16_PROMPT=0`
  turns it off). With it, Kindi reads prompts 12% to 14% faster than llama.cpp. Speculation is off on the P100. The
  33B runs on two P100 cards at about 2.2 times the speed of llama.cpp. [docs/CARDS.md](docs/CARDS.md) has the numbers.
- **The GeForce RTX 20, 30, 40 and 50 series.** All four series are supported. `kindi verify` passes on them. The
  speed numbers are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the cards that we measured.
- **AH-Nanbeige4.3-33B IQ3_XXS.** Kindi has a backend for AH-Nanbeige4.3-33B IQ3_XXS (our IQ3_XXS quantization of Nanbeige4.3-33B, made with bartowski's imatrix). It puts the layers on one or more NVIDIA
  cards (two RTX 3080, two Tesla P100, one RTX 3090), and on a Quadro K6000 with layers in host memory (3.56 tokens/s at 8K, 1.52 for llama.cpp). Use `kindi use nanbeige-33b` or `install.sh --model nanbeige`. On two RTX 3080 cards, it writes 45.5
  tokens/s, and llama.cpp writes 32.3 with the same file. Prompt lookup is on by default (2 times as fast on copy and edit
  work). In an initial test of 115 tasks, the 33B solves 98 and the 27B solves 96. Model card:
  https://huggingface.co/ahtx/AH-Nanbeige4.3-33B-IQ3_XXS-GGUF
- **A start-up self-check for the 33B.** The AH-Nanbeige4.3-33B server checks itself at start-up. If the check
  fails, the server stops, so the service restarts it before it gives a wrong reply.
- **Sampler settings.** Requests can set `min_p`, `repeat_penalty` and `repeat_last_n` (#4).
- **Pinned checkpoints.** `KINDI_CKPT_PINNED` keeps the host copies of the prompt-cache checkpoints in pinned
  memory. It is on by default under WSL2 (#4).

### Changed

- The speculation guard works from 32K tokens of context (`KINDI_SPEC_GUARD_FROM`). Below 32K, speculation was
  faster on each card that we measured.
- The installer works with rootless Docker, and it checks `--gpus` before `kindi verify` (#8).
- The README tells what to do after the install: the port, `/health`, clients, curl and Python (#11).

### Fixed

- The CPU engine restores a cached state in place (#9).
- `kindi bench` times the CPU engine with the host clock when there is no CuPy (#10).
- A streaming request with a prompt that is too long gets HTTP 400 (`context_length_exceeded`) before the first
  byte. Before, the server sent HTTP 200 and then an error in the stream (#18).
- `kindi fast-head` works on a model with more than 4,096 hidden values, for example the 27B (1,280 threads in one
  block was more than the limit of 1,024) (#4).
- `/health` shows the head that runs. A model that has no fast head (the 27B, Nanbeige) shows `exact` also when
  `kindi head fast` was set (#4).
- The installer finds the compute capability of the Tesla K10 and K20 (Kepler) and of the GTX TITAN X (Maxwell,
  sm_52) from the card name. The Quadro K2000 and K4000 are no longer taken for a K20 and a K40 (#19).

## 0.3.0 (2026-10-28)

### New

- **AMD Radeon 780M graphics.** A ROCm image (`docker/Dockerfile.rocm`) runs the 2B, the 27B and Nemotron on the
  780M. The installer finds the card and builds the image. [docs/AMD.md](docs/AMD.md) gives the settings.
- **Quadro K6000.** The installer runs the 27B on this 12 GB Kepler card. [docs/CARDS.md](docs/CARDS.md) gives the
  settings.
- **NVIDIA Nemotron 3.5 Bolt E4B (experimental).** Kindi has its own decoder for this model, with tool calls and
  thinking. It runs on one card, or on two cards of the same kind in tensor parallel. Use `--model nemotron` with
  the installer.
- **More prompt cache.** Nemotron has its own prompt cache (`KINDI_G4_PROMPT_CACHE`). With the Bonsai models, the
  server can also resume a request inside a parked conversation (`KINDI_PARK_BRANCH`, on by default on ROCm).
  `KINDI_PROMPT_CACHE=0` turns the Bonsai cache off. [docs/PROMPT-CACHE.md](docs/PROMPT-CACHE.md) gives the
  results, and `examples/prompt_cache_bench.py` is the test.
- **A setup menu.** The installer shows each setup that the machine supports, the recommended setup first.
  `--auto` takes the recommended setup. `--config N,M` runs several setups side by side, and `--config NxK` runs
  one setup on K cards of the same kind. Each server gets its own container and port.
- **CPU servers next to GPU servers.** The installer offers a 2B server on the CPU on each machine.
- **gpu-unlock.** The installer finds the GeForce RTX 30 cards that NVIDIA limits to half-rate 16-bit arithmetic.
  It offers to unlock them with the [gpu-unlock](https://github.com/Zagitta/gpu-unlock) module by Zagitta. It never
  does this without a question.
- **`kindi models` and `kindi use`.** A model catalog, the models that fit this machine, and a resumable download
  with a sha256 check.

### Changed

- Sampling uses the order of llama.cpp by default: top-k, top-p, then temperature.
- The server returns OpenAI `logprobs` and `top_logprobs` for Nemotron.
- With the 2B draft model, a guard stops speculation when it is slower than plain steps (`KINDI_SPEC_GUARD=0` turns
  the guard off).
- The installer detects a server that restarts in a loop, and it checks that the Kindi modules load after the build.
- The installer makes one pi provider for each server.
- On a 2 GB Kepler card, the installer asks for a context of 23,808 tokens for the 4B. This is the context that fits.

### Fixed

- `model_name = auto` also reads the model size from the GGUF file name. Before, a 27B pack could report
  `bonsai2-2b`.
- `/health` shows a git commit only for a Kindi checkout. Before, a copy of Kindi in another git folder showed the
  commit of that folder.
- The installer works on machines with one GPU and with Kepler workstation cards.
- The cache brings a parked conversation back in place, and the server continues after an engine error.
- The tensor-core path starts on cards after the RTX 30 series (RTX 40, RTX 50 and Hopper). Before, the 27B
  with the installer's tensor-core profile and the Nemotron model stopped at start-up with `CUDA_ERROR_INVALID_PTX`.
- Kindi starts on RTX 50 cards. Before, no kernel compiled on these cards, because CuPy compared the card versions
  as text.

## 0.2.0 (2026-10-22)

### New

- **More models and cards.** Kindi runs Ternary-Bonsai-2-2B, -4B, -9B and -27B (the PTQ1_0 GGUFs). Tested on the
  Quadro K420 (1 GB and 2 GB), the Quadro K1200 (one card, or two in tensor parallel), the GeForce GTX 1080, the
  GeForce RTX 3080 and the CPU. [docs/CARDS.md](docs/CARDS.md) gives the settings for each card.
- **A one-command installer** (`install.sh`, [docs/INSTALL.md](docs/INSTALL.md)). It finds the cards, selects the
  model and the settings, downloads the model and checks its sha256, converts it, runs `kindi verify` and starts the
  server as a Docker service. It works with the NVIDIA Container Toolkit or without it. `--dry-run` shows each
  command. A re-run upgrades or repairs, and `--uninstall [--purge]` removes Kindi.
- **The 27B.** A plan engine (`kindi/tp.py`) runs it on one card (GTX 1080 8 GB, RTX 3080) or on two cards (2x
  Quadro K1200, tensor parallel). The K/V cache is q8_0, as llama.cpp `-ctk q8_0 -ctv q8_0`.
- **Prompts in chunks.** The engine reads up to 256 prompt tokens in one pass. The tokens are the same as with one
  token at a time. `KINDI_CHUNK=0` turns it off.
- **5-trit weights** on Pascal and later (1.75 bits per weight). The GTX 1080 holds the 27B with a context of 65,536
  tokens.
- **RTX 3080 (sm_80 and later):** int8 tensor-core products and CUDA graphs (`KINDI_TC=1`), split flash-decode
  attention (`KINDI_FD=1`) and tensor-core attention for the prompt chunks (`KINDI_ATT_TC=1`). `KINDI_SPEC=draft2b`
  uses the 2B as a draft model; the greedy output is the same as without it.
- **A CPU engine** (`KINDI_DEVICE=cpu`) for the 2B, 4B and 9B. It is token-exact with llama.cpp and needs no CUDA.
- **Checkpoints in card memory** (`KINDI_CKPT_VRAM=1`, one card): the copy to the host waits until the server is
  idle.
- **`/health` shows the version and the source commit.** `kindi verify` uses the reference of the pack's model.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** compares Kindi and llama.cpp on the same card, with the same model
  file and the same context.

### Changed

- The context length fits the free card memory (`KINDI_MEM_RESERVE_MB`).
- The prompt cache: the memory budget counts every checkpoint and every parked conversation, and there is a
  checkpoint at the end of the opening. Saved openings belong to one engine configuration, and the server does not
  resume an opening of another configuration. A damaged opening file does not stop a request.
- Blocking sync: while it waits for the card, the host thread sleeps and does not keep a CPU core busy. It is on by
  default on CUDA (`KINDI_BLOCKING_SYNC=0` turns it off). It costs 1-3% of the decode speed, so the installer turns
  it off for one server on its own card.
- Before the 27B loads on two cards, the engine checks the free host RAM and stops with a clear message when it is
  too small (`KINDI_HOST_RAM_CHECK=0` skips the check).
- `model_name = auto` (the default) takes the model id from the pack.
- The K420 comparison in the documentation now uses the same model file for llama.cpp (PTQ1_0). The 0.1.0 page used
  llama.cpp's Q2_0 file. With the PTQ1_0 file, llama.cpp generates 1.65 tokens/s on the K420; Kindi generates 20.8.

### Fixed

- The fast head always scores the special tokens (`</think>` and the end tokens). Before, it could fail to close
  the thinking.
- Host memory: the server frees the CuPy pinned-memory pool after the load, and freed checkpoints go back to the
  system. Before, a server grew with each request.

## 0.1.0 - first public release

- License: GNU AGPL-3.0. Commercial licenses are available (see COMMERCIAL-LICENSE.md).
- An engine for Ternary-Bonsai-2-2B on the NVIDIA Quadro K420. It generates 20.8 tokens/s with the exact head and
  23 tokens/s with the fast head. It reads prompts at 26.5 tokens/s. The context is 24,576 tokens in 1 GB.
- With the exact head, the output is token-for-token identical to llama.cpp (`kindi verify`).
- `kindi convert` makes an exact conversion from the PTQ1_0 GGUF.
- An OpenAI-compatible server with chat completions, streams, tool calls, an optional API key and live progress in
  `/health`.
- Thinking mode: the server sends the thinking as `reasoning_content` (in a stream, as `delta.reasoning_content`).
  `thinking_budget_tokens` sets a limit. At the limit, the server closes the thinking and the model gives its answer.
- When `max_tokens` stops a reply in the middle of a tool call, the server returns that text. The client can then
  see that the reply is not complete.
- A prompt cache: checkpoints of the recurrent state, parked conversations in RAM and saved openings on disk.
- An optional fast (shortlist) output head. You can change the head at run time (`kindi head`).
- A Docker image with the CUDA 10.2 / CuPy 9.6 stack that Kepler needs.
- When a client disconnects (timeout, Ctrl-C), the server stops the request at the next token. This is also true
  during a long prompt read.
