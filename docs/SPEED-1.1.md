# Kindi 1.1 performance measurements

Kindi 1.1 improves prompt reads and reuse on Intel Arc and NVIDIA cards.
Read speed measures new prompt tokens. Write speed measures tokens streamed
after the first output. The tests generated 128 tokens unless noted.

## Agent prompts

| Graphics card | Model file | Input tokens | Read (tok/s) | Write (tok/s) | Test profile |
| --- | --- | ---: | ---: | ---: | --- |
| Arc Pro B70 32 GB | Qwen4-35B-A3B Q4_K_M | 8,192 | 2,946.8 | 75.415 | Packaged default with compilation disabled, query-packing override unset |
| Arc Pro B70 32 GB | Qwen4-35B-A3B Q4_K_M | 8,192 | 2,957 | 75.82 | Tuned Arc profile with vector residual writes |
| Arc Pro B70 32 GB | Inkling 2 Mini UD-Q4_K_M | 7,887 | 1,799 | 51.56 | Packaged 48-key profile, compilation disabled |
| RTX 3090 24 GB at 180 W | Qwen4-35B-A3B Q4_K_M | 8,192 | 1,338 | 58.17 | Measured CUDA serving profile |
| RTX 3090 24 GB at 180 W | Inkling 2 Mini UD-Q4_K_M | 8,192 | 985 | 43.75 | Byte permutation and exact-prompt checkpoint |
| RTX 3090 24 GB | Qwen3.8-Flash-Next IQ3_S | about 8,600 | 355.4 | 21.39 | Staged experts and matched long warm-up |
| RTX 3060 12 GB | Qwen3.8-Flash-Next IQ3_S | 8,192 | 577–588 | 25.18–32.04 | Two prompts, effective read through first text |
| RTX 3060 12 GB and Quadro M4000 8 GB | DeepSeek V4.1 Flash 1017 UD-Q4_K_XL | 8,192 | 205.9–207.5 | 12.48–12.85 | DSpark, 32 streamed experts, effective read through first text |
| Two Quadro K6000 12 GB cards | Inkling 2 Mini UD-Q4_K_M | 8,192 | 191.2 | 20.32 | Wavefront prefill and direct Q8 byte conversion |

Effective read is input tokens divided by time to first text. The other read
figures come from the inference engine. The RTX 3090 Inkling byte permutation is
opt-in. The DeepSeek test used an 81,920-token context. Its 32-expert profile
matched all 128 checked token choices and all six served replies from the
24-expert controls. Those controls reached first text in 46.0–47.7 seconds.
The 32-expert profile reached first text in 39.5–39.8 seconds.

These records describe individual serving runs and their settings. The 1.0
short-chat and synthetic prompt measurements used different workloads.
The [benchmark records](benchmarks/1.1-agent-serving.json) provide the same
rates with hardware, quantization, and timing fields for downstream tables.

## Repeat response time

| Graphics card and model | Exact repeat | Reference | Condition |
| --- | ---: | ---: | --- |
| Arc Pro B70, Inkling 2 Mini | 2.536 s | 7.203 s, Strata | 7,887 input tokens, 48-key packaged profile, 128 output tokens |
| RTX 3090, Inkling 2 Mini | 3.215 s | 3.796 s, checkpoint disabled | 180 W, greedy, 128 output tokens |
| RTX 3060 and Quadro M4000, DeepSeek V4.1 Flash | 9.925 s | 13.809–13.887 s, production controls | DSpark, 81,920-token context, 128 output tokens |
| Two Quadro K6000 cards, Inkling 2 Mini | 6.413 s | 7.141–7.152 s, pre-last checkpoint | Opt-in device checkpoint, 65,536-token context, 128 output tokens |

The RTX 3090 compact Inkling checkpoint also reduces device allocation by
640 MiB for the tested sliding-window state. The test overwrote all 4,095
physical ring rows, restored the cached state, and reproduced all 32
continuation logit rows bit-for-bit.

The dual K6000 serving arms matched on cold, exact-repeat and edited prompts
when the device checkpoint was toggled. The separate RC5 quality test matched
32 of 32 cold top tokens and 30 of 32 after a cached edit, with two near ties
and no hard misses. The edited prompt reused 6,144 tokens.
