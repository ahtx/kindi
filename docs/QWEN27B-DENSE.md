# Qwen3.8-27B, dense (experimental)

Kindi 0.9 runs the dense Qwen3.8-27B model on NVIDIA cards. This feature is experimental. This page states no speed
result.

## The file

Use the standard Q4_K_M GGUF from lmstudio-community: `Qwen3.8-27B-Q4_K_M.gguf` (16,810,714,336 bytes). Kindi reads
the file as it is. The file must fit in card memory. The weights split over the cards by size.

## Correctness

The token gate compares Kindi with llama.cpp on the same file. 204 of 206 reference tokens match, and the 2 misses
are near-ties. The check teacher-forces the reference tokens and accepts a near-tie as a match.

## Adapters

You can use this model with a [LoRA adapter](LORA.md). An OpenCode adapter at scale 1 matches the reference on 205 of
206 tokens in the same gate. A scale of 0 gives the same tokens as the base model.

## Limits

- Prompt reading is slow in 0.9 (about 25 tokens/s).
- Cards that pass: NVIDIA Pascal, Ampere, Ada and Blackwell cards.
- Experimental. The server path for this model has had less testing than the Bonsai models.
- The model runs on cards only. Keep some host RAM free.
