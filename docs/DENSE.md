# Dense models: Qwen3, Qwen2.5, Llama 3.x, Mistral, Gemma 2 and 3, Phi-3, DeepSeek-R1-Distill-Qwen, OLMo 3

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
| OLMo 3 and OLMo 3.1 (Instruct, Think) | olmo2 | Olmo-3-7B-Instruct, Olmo-3-7B-Think |
| Molmo3 4B (text + image input) | qwen3 + clip mmproj (`molmo2`) | Molmo3-4B text Q4_K_M + `molmo3-4b-mmproj-f16.gguf` |

Tensor types: Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16 and F32.

**OLMo 3 / OLMo 3.1** (Ai2, Apache-2.0): GGUF architecture `olmo2`, pre-tokenizer `dbrx`; the Unsloth Q4_K_M
builds are in the catalog (`kindi models`: `olmo-3-7b-instruct`, `olmo-3-7b-think`, `olmo-3.1-32b-instruct`,
`olmo-3.1-32b-think`). The layer has no learnable pre-norm (the attention and FFN read the residual stream),
RMSNorm after each sublayer, full-width q/k RMSNorm, 3 sliding layers (window 4,096, ring K/V) + 1 full layer,
YaRN on the full layers only; context 65,536. `kindi verify` compares against a llama.cpp reference
(`tools/olmo3_reference.py` generates it with `llama-server --no-jinja`: the Unsloth chat template fails
llama.cpp's parser generation). Tool calls `<function_calls>name(key=value)</function_calls>` and the Think
variants' `reasoning_content` are parsed for the dense engine. On a 12 GB card the 7B Q4_K_M fits with a
context of about 32K (65,536 needs ~15 GB); the 32B needs a 24 GB card or larger.

OLMo 3 runtime support (validated with `kindi verify` / `nanbeige_cli.verify` on Olmo-3-7B-Instruct Q4_K_M against
the llama.cpp reference; "implemented" = code path present, not run by the author):

| Runtime | Engine | Status |
|---|---|---|
| NVIDIA sm_80+ (RTX 4080 Laptop, sm_89, CUDA 12): `kindi_dense` (PyTorch) | dense | validated: ALL PASS, 3 of 4 prompts token-exact, 1 near-tie |
| NVIDIA sm_80+ (RTX 4080 Laptop): `kindi_kq` (CuPy, tensor-core prompt path + decode graph) | k-quant | validated: PASS, 130 of 131 tokens agree (1 near-tie) |
| Non-tensor-core K-quant prompt path (Pascal / Volta code path, `KINDI_NB_TC=0`) | k-quant | validated on the RTX 4080 by forcing the path: PASS, 131 of 131 tokens agree; not run on Pascal/Volta cards |
| NVIDIA Kepler (sm_30): `kindi_kq` | k-quant | implemented, not validated (needs an sm_30 card) |
| AMD ROCm / HIP: `kindi_kq` | k-quant | implemented, not validated (needs a ROCm card) |
| Two cards (layer split): `kindi_kq` | k-quant | implemented, not validated (needs two GPUs) |
| OLMo 3.1 32B (7B 32B / Think variants) | dense, k-quant | not run for 32B (needs a 24 GB card or two cards); 7B Think not run |
| Molmo3 4B text: RTX 4080 Laptop, `kindi_dense` (PyTorch) | dense | validated vs HF Transformers 5.27.1 greedy oracle: prompts identical (13 / 20 tokens); "Count 1 to 5" identical; "The capital of France is" near-tie (HF top-2 gap 0.11 nats, the same two tokens, order flipped) |
| Molmo3 4B image input (mmproj f16 + `kindi_dense`): RTX 4080 Laptop | dense | validated vs HF Transformers 5.27.1: 427-token prompt identical to HF, "Blue" identical, top-1 "Red" on a red square (HF Red 3.22 / Blue -2.19); red reply differs only after "Red" |
| Molmo3 8B | dense | not run: no GGUF published (shape support unit-tested with an 8B-width adapter) |
| Molmo3 on CPU / AMD PyTorch image | dense | not run |
| CPU (PyTorch fp32) | dense | not run for the 7B file (unit-tested on a synthetic model) |
| Intel Arc (OpenCL), Vulkan | - | not covered |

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

## Longer contexts on small cards (KINDI_KVQ)

`KINDI_KVQ=4` stores the attention cache in about 4.2 bits a value instead of 16. `KINDI_KVQ=3` uses about 3.2 bits.
A card then holds about 3.8 or 4.9 times as many positions.

When the context you set does not fit on the card with the normal fp16 cache, the dense engine uses the 4-bit cache
by itself and logs one line with the context, the memory the fp16 cache needs, the free memory, and the choice.
`KINDI_KVQ=0` keeps the fp16 cache, and the engine stops with an out-of-memory error as before. `KINDI_KVQ=4` or `3`
selects the quantized cache at every context. When the fp16 cache fits, nothing changes. When the 4-bit cache does not
fit either, the engine stops at start and names the largest context that fits with it. The 3-bit cache is never
chosen by itself; set `KINDI_KVQ=3` for it.

The quantized cache works only in the fast mode (the default), and in 1.3 only on the dense engine and on NVIDIA cards. On AMD cards it is off: the engine keeps the fp16 cache, and logs one line when `KINDI_KVQ` is set. `KINDI_FAST=0` never
changes the cache, so the exact path gives the same tokens as before. Other engines and models with sliding-window
layers (Gemma 2) keep the normal cache and log one line when `KINDI_KVQ` is set. Speculative decoding (`draft_model`) is
off while the quantized cache is in use.

Qwen3 8B Q4_K_M, the same file on each card:

| Card | Normal cache | `KINDI_KVQ=4` | `KINDI_KVQ=3` |
|---|---|---|---|
| GTX 1080 8 GB: largest context that fits | 16,384 | 49,152 | 65,536 |
| RTX 3080 10 GB: read / write tok/s at 16,384 tokens | 3,289 / 90.0 | 3,176 / 94.7 | 3,169 / 92.5 |
| RTX 3080 10 GB: read / write tok/s at 32,768 tokens | does not fit | 2,456 / 76.9 | 2,446 / 72.4 |

With `KINDI_KVQ=4`, the 1080 holds the full 40,960-token training context of Qwen3 8B. On a passkey test at 16,384 and
32,768 tokens, both settings found 3 of 3 keys. The next-token choice matched the normal cache on 96-98% of steps with
`KINDI_KVQ=4`, and on 94-95% with `KINDI_KVQ=3` (Qwen3 8B and Llama 3.1 8B, contexts of 1,024 to 16,000 tokens). On
the kbench agent tasks (Qwen3 8B, seed 1), `KINDI_KVQ=4` passed 40 of 65 and the normal cache 41 of 65.

## Speed and accuracy

[docs/SPEED-1.2.md](SPEED-1.2.md) gives the read and write speeds against llama.cpp on the same card, file and
context, and the logit check against llama.cpp for each model. These files have no reference in `kindi verify`.
Kindi runs them on the fast paths, which is the default. `KINDI_FAST=0` selects the exact path.
