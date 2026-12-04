# Dory1.0-4B: intake and loop map

Status: **metadata intake only. Kindi recognizes a Dory GGUF, validates its
recurrence contract, prints the virtual layer order for any loop count, and
refuses `kindi convert` with the reason. There is no Dory converter, nGPT
sublayer, looped engine, pack, catalog entry or inference support claim.**

## Model contract

Read from the released `config.json` and the Q5_K_M GGUF's own `dory.*` block.
Anything not listed must be checked against the pinned reference before an
engine implements it; do not infer it from a dense model.

| item | value |
|---|---|
| architecture | looped (latent-recurrent) normalized-GPT, `model_type: dory` |
| physical layers | **72**: 16 input + 40 shared recurrent + 16 output |
| loops | `dory.num_loops`, **1-4**; the file declares 4, NVIDIA recommends 2 |
| virtual layers | `32 + 40k`: **72, 112, 152, 192** for k = 1..4 |
| attention | 27 sliding-window + 9 full-attention layers, a 3:1 pattern per eight-layer group |
| sliding window | 1,024 tokens |
| RoPE | sliding theta 1e4, full theta 1e7, applied to all Q/K dimensions |
| heads | 16 query / 4 KV (GQA), `head_dim` 256 |
| hidden / FFN | 2,560 / 7,168, SwiGLU, no biases |
| vocab | 131,072, untied embeddings and LM head |
| context | 262,144 tokens |
| normalization | nGPT L2 (`justnorm`) only; no LayerNorm or RMSNorm |
| KV modes | `per_loop` (exact default) or `last_loop` (lossy opt-in) |

## Execution model

`k` is the loop count. `N` is a per-token L2 normalization; `x` is the input
block's output, re-injected before every loop and never updated:

```text
x = input_block(embed(tokens))        # 16 physical layers, one pass
s = x
for t in 1..k:
    u = N(s + x)                      # loop-boundary add + normalize
    s = N(recurrent_block(u))         # 40 physical layers, weights shared
out = output_block(s)                 # 16 physical layers, one pass
logits = lm_head(out)                 # untied
```

Exactness is always relative to the reference at the **same** k. The file's
stored block index is the identity; the loop is an order over blocks, not a
second name for one block. A loader that walks `range(block_count)` runs 72
layers at every k and silently ignores the recurrence.

## Validation and refusal

`kindi/dory.py` checks the metadata the pinned reference enforces before it
builds a graph:

- positive integer input, recurrent, output and loop counts;
- `block_count == input + recurrent + output`;
- the virtual count at the file's loop count is at most 512;
- `layer_pattern` has one `S`, `*` or `-` per physical layer, with both an
  `S` and a `*` present;
- `rope.profile` has one entry per physical layer, each 1 or 2;
- the KV mode is `per_loop` or `last_loop`.

`kindi convert` refuses a recognized Dory file **before** the destination or
generic-architecture check, so a directory that already holds a pack cannot
hide the real reason.

## Commands

```text
kindi loop-info dory-q5_k_m.gguf
kindi loop-info dory-q5_k_m.gguf --loops 2
kindi loop-info dory-q5_k_m.gguf --json
kindi convert dory-q5_k_m.gguf --out pack/
```

`loop-info` reads the GGUF header only, never tensor data. It prints the
physical map, one line per virtual layer application, the per-layer attention
kind and RoPE base, and the per-token KV envelope for both modes at the file's
context length.

## References

- [Dory1.0-4B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
- [Dory1.0-4B GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF)
- [Dory1.0-4B: A Looped Normalized-GPT](https://arxiv.org/abs/2611.03998)
- llama.cpp PR 30306, `src/models/dory.cpp` at `1c3cdd2` (contract reference)

## Reference forward

`tools/dory_reference.py` is a streaming NumPy transcription of the pinned
`dory.cpp` graph: Q5_K/Q6_K dequantization, the nGPT L2 and residual rules, the
loop schedule, NeoX split-half RoPE, F16 K/V and CPU flash-attention emulation.
It re-runs the prefix per token and is deliberately slow.

The acceptance gate is **4/4 greedy prompts token-exact at the same loop
count**. The fork's Arc run reached **3/4 at k=1** and **3/4 at k=2**; the host
path reached 15/32 on p4. The gate is therefore **open**, and this reference is
a diagnostic only. It is not an engine, a converter, or a support claim. This
tree does not include the fork's Arc Q5_K/Q6_K device path; it is NumPy-only.
The tracked goldens and the exact commands are in
[benchmarks/dory-d0](benchmarks/dory-d0/README.md).

```text
python tools/dory_reference.py --model dory-q5_k_m.gguf --ids 1784,8961,1307,5498,1395
python tools/dory_reference.py --model dory-q5_k_m.gguf \
  --goldens docs/benchmarks/dory-d0/goldens/goldens.json --k 1
```
