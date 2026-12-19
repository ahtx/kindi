# Dense models: Qwen3, Qwen2.5, Llama 3.x, Mistral, Gemma 2 and 3, Phi-3, DeepSeek-R1-Distill-Qwen

Kindi 1.2 runs the common dense model families from their GGUF files. The weights stay in the GGUF file.

| Family | GGUF architecture | Measured file (Q4_K_M) |
|---|---|---|
| Qwen3 | qwen3 | Qwen3 8B |
| Qwen2.5 | qwen2 | Qwen2.5 7B Instruct, Qwen2.5 14B Instruct |
| DeepSeek-R1-Distill-Qwen | qwen2 | DeepSeek-R1-Distill-Qwen-14B |
| Llama 3.1 and 3.2 | llama | Llama 3.1 8B Instruct |
| Mistral | llama | Mistral 7B Instruct v0.3 |
| Gemma 2 and Gemma 3 | gemma2, gemma3 | Gemma 2 9B, Gemma 3 4B |
| Phi-3 | phi3 | Phi-3 mini 4K Instruct |

Tensor types: Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16 and F32.

## Run a model

Download the GGUF file, then build the pack and start the server:

    kindi convert Qwen3-8B-Q4_K_M.gguf --out ~/.kindi/packs/qwen3-8b
    kindi --pack ~/.kindi/packs/qwen3-8b --ctx 16384 serve

`kindi convert` names the family and the engine that runs the file. The pack holds only a small manifest. The
server has the same API as with the other models ([First steps](../README.md#first-steps-after-the-install)).

## The engine for each file

Kindi chooses the engine when it builds the pack:

- **Dense-family engine.** It runs Qwen3, Qwen2.5 7B, Gemma 2, Gemma 3 and Phi-3 on one card, with PyTorch. It needs
  a Maxwell or later NVIDIA card. Without a card it runs on the CPU.
- **K-quant engine.** It runs the Llama 3.x and Mistral K-quant files. These files ran faster on this engine. It
  also runs a Qwen2.5 or DeepSeek-R1-Distill-Qwen K-quant file in two cases: when the weights and 4 GiB do not fit on
  the first card, and on Kepler cards. It splits the layers over the cards. For example, DeepSeek-R1-Distill-Qwen-14B
  Q4_K_M (about 8.4 GiB of weights) runs on two RTX 3080 10 GB cards.

`kindi convert --backend NAME` selects another engine.

## Context

A request cannot be longer than the context that the model was trained for. For example, Gemma 2 9B was trained
for 8,192 tokens. llama.cpp has the same limit. `KINDI_ALLOW_OVER_TRAIN_CTX=1` keeps the context that you set.

## Speed and accuracy

[docs/SPEED-1.2.md](SPEED-1.2.md) gives the read and write speeds against llama.cpp on the same card, file and
context, and the logit check against llama.cpp for each model. These files have no reference in `kindi verify`.
Kindi runs them on the fast paths, which is the default. `KINDI_FAST=0` selects the exact path.
