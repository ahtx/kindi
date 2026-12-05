# Arc A770: Bonsai 2.5 27B server/cache check and model readiness (2026-12-04)

Status: **measured**. This is a server-path hardware check and a metadata report, not an Intel
support claim. M3 (`kindi verify`, the 2B server path and the installer) remains open.

## Environment

- Intel Arc A770 16 GB, OpenCL 3.0 NEO driver 32.0.101.9175, 15,932 MiB, 4,095 MiB max
  allocation, 64 KiB local memory.
- Windows 11 test rig, i7-8086K, Python 3.13.
- Pack: the released dense Bonsai 2.5 27B pack (64 layers, width 5,120, 24 heads, 4 KV heads,
  head dim 256, full-attention interval 4).
- Dory file: the released `dory-q5_k_m.gguf` (3.5 GB).

## 1. The 27B server/cache tests

```text
KINDI_ARC_PACK=<HOME>/.kindi/packs/bonsai-2.5-27b \
  python -m pytest -q tests/test_intel_server.py
..                                                                       [100%]
2 passed, 1 warning in 151.99s (0:02:31)
```

Re-run after the shared 2.5-only server gate was added: the same two tests passed in **158.18 s**;
the gate rejects a same-shaped Bonsai 2 27B pack (pinned by a fake-manifest test), so the timing
change is not a different model.

What the two tests cover:

1. Three teacher-forced tokens after a four-token prefix are token-identical to `cpu.Engine`, and
   the full logits row is within `atol=rtol=2e-3`; then the engine is reset, a saved opening is
   restored through `cache.Openings`, and the restored state's next token is the same as the CPU's.
2. `cache.Runner` restores a branch's boundary checkpoint, including the device-side recurrent
   `M` and convolution state, and agrees with a fresh CPU read of the same branch.

The tests skip without `KINDI_ARC_PACK`; no claim is made for a missing pack or another card.

## 2. The actual HTTP server on the A770

```text
KINDI_DEVICE=intel python -m kindi --pack <HOME>/.kindi/packs/bonsai-2.5-27b --ctx 2048 \
  serve --host 127.0.0.1 --port 8099
[kindi] kindi-arc ready: Intel(R) Arc(TM) A770 Graphics, ctx 2048, f16 K/V, host attention, full logits for sampling
[kindi] serving on http://127.0.0.1:8099/v1 (model bonsai2.5-27b)
```

```text
GET /v1/models -> {"data":[{"id":"bonsai2.5-27b",...,"context_length":2048}]}
POST /v1/chat/completions  prompt "The capital of France is", max_tokens 1, temperature 0
-> choices[0].message.content = "The", finish_reason = "length", usage.prompt_tokens = 17
```

This is the real `kindi serve` route through `make_engine`, not only the `ArcEngine` class the
pytest file builds directly. In the fork that route went through `BonsaiBackend`; this PR keeps
the `make_engine` Arc branch and does not include the `backends` package. It is a smoke request:
one token is not a throughput measurement, and the request was stopped by `max_tokens`.

## 3. `kindi intel-step` on the 27B

```text
python -m kindi intel-step --pack <HOME>/.kindi/packs/bonsai-2.5-27b --steps 1 --json
```

Selected report fields (the full report is local, not committed):

```json
{"ok": true, "fp16": true, "attn_half8": true,
 "ms_per_step": 240.569, "enqueues_per_step": 1959.0, "nsteps": 1,
 "kv": {"mode": "f16", "bytes": 134217728, "cells": 33554432, "device_bytes": 0},
 "steps": [{"pos": 3, "tok": 31823, "got_tok": 9624, "ref_tok": 9624,
            "match": true, "enqueues": 1959, "ms": 240.569}]}
```

The `match: true` line is the step's own CPU comparison; 240.569 ms is one measured step, not a
throughput claim (the tracked page's 27B medians are in the 214-240 ms range).

## 4. The unused device K/V allocation

`ArcStep` is the default `ArcEngine` step. Its attention is host-side by default
(`KINDI_INTEL_ATTN=0`), so `Kdev`/`Vdev` were never read or written on that path, yet both full
f16 vectors were allocated at startup. They are now allocated only when the opt-in device
attention path is selected:

| context | f16 device K/V not reserved |
|---:|---:|
| 2,048 | 128 MiB |
| 8,192 | 512 MiB |
| 24,576 | 1.5 GiB |

The host K/V cache (`kv.bytes`, 128 MiB at 2,048 f16) is unchanged, and the token/cache tests
above pass. The device-attention path still allocates both vectors, at `CL_MEM_READ_WRITE`:
`KINDI_INTEL_ATTN=1` on the 2B step reports `device_bytes: 25165824`, `ok: true`, and the same
token (`match: true`, 67.609 ms), so the conditional allocation did not break the opt-in path.

## 5. `kindi intel-support`: one answer for the three families

```text
python -m kindi intel-support <HOME>/.kindi/packs/bonsai-2.5-27b --ctx 8192
Intel Arc model readiness (metadata only; not a support claim)
device: Intel(R) Arc(TM) A770 Graphics, 15932 MiB, max allocation 4095 MiB
Ternary-Bonsai-2.5-27B [server]: ArcEngine serves the measured Bonsai 2.5 27B pack (width 5120, 64 layers)
  weights: 6.75 GiB (codes 6.26 + scales 0.39 + f32 0.10), codes chunked
  host K/V at 8192: f16 0.50 GiB, q8_0 0.27 GiB, k8v4 0.20 GiB
  fit: yes, headroom 8.31 GiB
  command: KINDI_DEVICE=intel python -m kindi --pack <HOME>/.kindi/packs/bonsai-2.5-27b --ctx 8192 serve
```

The global `--pack`/`--ctx` come before `serve`; the earlier draft printed
`serve --pack`, which exits 2, and the report now emits the runnable order (quoted for the host
shell by the same helper `kindi plan` uses).

```text
python -m kindi intel-support <HOME>/.kindi/models/dory-q5_k_m.gguf --ctx 4096 --loops 2
Dory1.0-4B [reference]: Dory has the Q5_K/Q6_K reference forward on the card; there is no serving engine or KV-cached decode yet
  device: Q5_K 1.87 GiB + Q6_K ffn_down 0.25 GiB (252 + 18 tensors)
  host: wide 1.25 GiB, Q6_K attention-V 0.04 GiB (host by default)
  KV envelope at 2 loops: 98.0 KiB average bytes/token across all attention layers (4.0 KiB per layer), 0.38 GiB total
  fit: yes, headroom 12.93 GiB
  warning: the fit line covers the 2.13 GiB of device weights only; the host K/V is separate and is not counted against card memory
  command: python <REPO>/tools/dory_reference.py --model <HOME>/.kindi/models/dory-q5_k_m.gguf --device Arc --loops 2 --n-new 1
```

A loop count above the file's 4-loop contract is refused (`Dory loops must be 1..4`), and a
context above the declared 262,144 is reported with both the device-only fit warning and an
explicit "not valid at this size" warning instead of a clean `fit: yes`.

The command now carries an absolute `tools/dory_reference.py` path, so it does not depend on the
caller's cwd. The old line said `4.0 KiB/token, 392.00 MiB total`: `bytes_per_token` from `kv_envelope` is one
attention layer's row, not the whole model, and `392.00 MiB` did not match the tool's total. The
JSON keeps both numbers (`bytes_per_token` is now the average across all attention layers and
`per_layer_token_bytes` the old one), and the command carries the requested `--loops`.

Inkling 2 Mini is reported as `[none]`: the GPU kernels are CUDA/NVRTC, the device-resident
weights are ~16.6 GB before a KV cache, and the only runnable path on this host is the CPU engine.
The report says that rather than presenting a CUDA mode as an Arc path. No Inkling GGUF is
present here, so the live report was not run; the family path is covered by a CPU test with a
synthetic `inkling2_loop` header.

`kindi cards` now shows the card (`intel0`, 15,932 MiB, OpenCL 3.0; no bandwidth is invented
because the caps probe does not report one). A non-Arc Intel GPU is labelled `not supported`.
The CUDA `fits` arithmetic does not count the Arc, so an Arc host cannot make a CUDA row claim
it fits. The fork's `kindi models` Arc line is not part of this PR.

## 6. Dory output-buffer reuse

`Q5KMatVec.matmul` no longer allocates and releases the output buffer on every call; it keeps a
reusable output buffer per kernel family and reallocates only when the output grows (the input is
still a fresh `CL_MEM_COPY_HOST_PTR` upload, which measured faster than host-writing a reused
input). A synthetic 2,048 x 2,048 Q5_K tensor, 100 matvecs of one token, three runs:
**0.457-0.493 ms/call** against **0.501 ms/call** in one pre-change run, with the Q5_K/Q6_K CPU
reference tests (22 passed) and the real-file run below unchanged in output. The ranges overlap and
the difference is a few percent: this is recorded as an allocation reduction, not a speed claim.

The released Dory file through `--device Arc`, five-id prompt plus one token, loops 4:

```text
kquant device: Intel(R) Arc(TM) A770 Graphics, 270 Q5_K/Q6_K tensors, 2176.5 MiB, upload 8.1 s (Q6 V host)
step 1/1: token 6993 over 5 ids in 4.7 s
first token 6993; top5 [6993, 2549, 1957, 1603, 1605]
```

This remains the reference tool, not a Dory engine; the 3/4 k=1 golden gate is unchanged, and
the Q6_K attention-V path stays host by default because `--device-q6v` loses goldens (2/4).

## Limits

- One card, one driver, one pack; no 2B server run, no `kindi verify`, no installer.
- The `intel-support` fit is an arithmetic estimate with a 512 MiB reserve, not a run.
- Inkling is reported unsupported on Arc; no Inkling GGUF or Arc kernel exists here.
- The Dory synthetic timing is a kernel microbenchmark; it is not a model throughput claim.
- The device-attention check ran on the 2B pack, not the 27B (the 27B server path is host
  attention); the 27B device-attention path is unchanged but was not re-run this turn.
