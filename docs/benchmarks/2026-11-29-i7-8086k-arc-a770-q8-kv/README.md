# q8_0 K/V on the Arc A770 host attention path (2026-11-29)

Status: **measured probe, not a support claim.** The 27B decode step's host-attention K/V
cache can now be stored q8_0 instead of f16, halving its memory. The ARC-1 device-attention
path stays f16 and refuses the combination instead of falling back.

## What changed

`kindi/intel_step.py` gains `q8_0_encode`/`q8_0_decode` and a `KINDI_KV` mode for `ArcStep`
(same variable the CUDA plain engine uses). The layout is the cache the CUDA path and
llama.cpp already use: **int8 values plus one fp16 scale per 32 values**, `d = amax / 127`,
round to nearest with ties to even, an all-zero block stores a zero scale. `f16` stays the
default; `q8_0` is refused with `KINDI_INTEL_ATTN=1`, because the ARC-1 kernels read f16 K/V,
and for a head dim that is not a multiple of 32.

The report names the mode and its footprint, so a run shows what the cache costs:
`kv = {"mode": "q8_0", "bytes": 285212672, "cells": 134217728}` at 8,192 context.

## Run

```bat
python -m kindi intel-run --pack <PACK>/bonsai-2.5-27b --device-name Arc ^
  --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 16 --ctx 8192 --json
```

with `KINDI_KV=f16` and `KINDI_KV=q8_0`. Greedy, one prompt, 16 tokens; the same pack,
prompt and context, only the cache mode differs.

| context | mode | K/V bytes | tokens | median ms/step |
|---|---|---:|---|---:|
| 2,048 | f16 | 134,217,728 | 16/16 the same | 220.143 |
| 2,048 | q8_0 | 71,303,168 | 16/16 the same | 229.695 |
| 8,192 | f16 | 536,870,912 | 16/16 the same | 222.747 |
| 8,192 | q8_0 | 285,212,672 | 16/16 the same | 229.532 |

The q8_0 cache is **53.1%** of the f16 size at both contexts (17 bytes per 32 values against
32). The 16-token continuation is identical at both contexts:

`[220, 22, 11, 220, 16, 16, 11, 220, 16, 18, 11, 220, 16, 22, 11, 220]`

so on this prompt the quantization did not move a token. That is not a general exactness
claim: q8_0 is lossy in the last bit, and a longer run or another prompt can diverge. The
step costs ~3-4% more (quantize/dequantize on the host), which is the price of the saving on
this path; the device kernels are untouched.

## Limits

- **Host attention only.** With `KINDI_INTEL_ATTN=1` the step exits and says why; the ARC-1
  kernels read f16 K/V, so a q8 device cache needs its own store/attention kernels.
- **No CPU engine change.** `kindi/cpu.py` keeps f16 K/V in `kcpu.c`; a q8 CPU cache is a
  separate kernel change.
- **No CUDA change needed.** `KINDI_KV=q8_0`/`k8v4` already exist there; this page is the Arc
  step's host path.
- One prompt, one pack, greedy; not a Kindi backend or support claim.

Artifacts: [`run-2048-f16.json`](run-2048-f16.json), [`run-2048-q8_0.json`](run-2048-q8_0.json),
[`run-8192-f16.json`](run-8192-f16.json), [`run-8192-q8_0.json`](run-8192-q8_0.json)
(16 step rows each, pack and home paths sanitised).
