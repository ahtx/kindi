# Bonsai 2 2B on the Arc A770: exact verify and server/cache

Date: 2026-12-07. Host: Windows test rig, Intel Arc A770 16 GB (driver
32.0.101.9175, OpenCL C 1.2), CPU-only Python 3.13. Pack:
`~/.kindi/packs/bonsai-2b` (Ternary-Bonsai-2-2B, PTQ1_0, width 2048, 24 layers).
No CUDA device was used.

This closes **REQ-0020 M3** (`kindi verify` 4/4 token-exact with the exact head)
and **M4** (non-stream/stream, prompt cache, health/metrics) for the measured
2B artifact. It is not M8: the installer, the Linux target and the support
claim remain open.

## Exactness: `kindi verify`

Command:

```
KINDI_DEVICE=intel python -m kindi --pack ~/.kindi/packs/bonsai-2b verify
```

The engine logs `kindi-arc ready ... full logits for sampling`, route
`ArcEngine`, and exact head. All four bundled llama.cpp prompts pass:

| prompt | result | tokens |
|---|---|---|
| `The sky is blue because` | PASS | 40/40 |
| `The capital of France is` | PASS | 40/40 |
| `Water boils at a lower temperature on mountains because` | PASS | 40/40 |
| `def add_two_numbers(` | PASS | 40/40 |

`ALL PASS: token-exact with llama.cpp (speculation off) - 21.9 tokens/s over the
run` (23.4 tokens/s in the first run of the same gate). Full log:
[`verify.log`](verify.log).

Before this change the Arc server gate accepted only the Bonsai 2.5 27B, so
`kindi verify` on the 2B failed at construction. `kindi/intel_gate.py` now also
accepts the measured PTQ1_0 2B artifact; a same-shaped Bonsai 2 27B and 2B packs
converted from `PQ2_0`/`Q2_0` or the five-trit layout remain `intel-step`
probes. `ArcEngine.generate`
supplies the greedy contract `verify` calls.

## Server and cache

Hardware cache tests:

```
KINDI_ARC_PACK=~/.kindi/packs/bonsai-2b python -m pytest -q tests/test_intel_server.py
```

**3 passed in 17.12 s** in the linked `server-cache.log`; reruns measured 16.46 s
and 21.14 s:
teacher-forced tokens and logits against `cpu.Engine`,
saved-opening resume, branch/checkpoint restore including the device-side
recurrent state, and the real HTTP app streaming the same content as the
non-stream reply while `/metrics` reports the request/token counters. Full log:
[`server-cache.log`](server-cache.log).

The real HTTP route (`kindi serve`, ctx 1024) reported:

```
runtime.engine  ArcEngine
runtime.kv_cache f16
health          ok, model bonsai2-2b, ctx 1024
metrics         kindi_up 1, kindi_model_info{model="bonsai2-2b",ctx="1024",head="exact"} 1
```

The same request twice, then streamed:

| request | content | finish | cached_tokens | prompt |
|---|---|---|---|---|
| non-stream | `The capital of France is **Paris**.` | `length` | 0 | 0.83 s |
| repeat | same | `length` | **10** | **0.35 s** |
| stream | same concatenated deltas | `length` | - | - |

A CPU server started with the same pack, context and request returned the same
content and usage (`17` prompt / `8` completion, `length`) as the Arc server;
raw rows: [`arc-http.json`](arc-http.json), [`cpu-http.json`](cpu-http.json).
This is a one-off comparison, not a repeatable hardware test.

After a separate single request, `/health` reported `requests: 1`, `prompt_tokens: 17`,
`completion_tokens: 8`, `errors: 0` and `/metrics` reported the same counters
(`kindi_requests_total 1`, `kindi_prompt_tokens_total 17`,
`kindi_completion_tokens_total 8`). Raw rows: [`health-after.json`](health-after.json),
[`metrics-after.txt`](metrics-after.txt), [`nonstream-after.json`](nonstream-after.json).

Raw rows: [`nonstream.json`](nonstream.json),
[`nonstream-cached.json`](nonstream-cached.json),
[`stream.sse`](stream.sse), [`metrics.txt`](metrics.txt). `/health` and
`/metrics` both answered; no request errored (`stats.errors: 0`).

## Verification

The full CPU suite after the gate tightening was **2,676 passed / 65 skipped in
419.44 s**.

## Limits

- Windows host, OpenCL path, 1024-token check; this does not test Linux,
  `libksycl.so`, the installer, M8 or a support claim.
- Exact head and f16 K/V/host attention, matching the server's cache contract;
  q8_0/k8v4 and device attention remain `intel-step` probes.
- No 4B/9B/M5 result and no two-card/tandem (M6/M7) result.
- The repeated prompt's cache hit is a prefix-cache measurement, not a tok/s
  claim; generation remained 25.8 tok/s in both non-stream rows.
