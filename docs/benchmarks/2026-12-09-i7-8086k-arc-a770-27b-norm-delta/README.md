# Bonsai 2.5 27B resident decode on the Arc A770: 16.11 -> 17.63 (4-trit) and 18.17 -> 20.08 tok/s (5-trit)

This page records a measured decode pass over the resident 27B path on the installed Intel Arc A770.
Two kernels changed and one earlier idea was measured and reverted. The default/server output is
unchanged; only `intel-run --resident` / `intel-step --resident` were re-benchmarked.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 16 GiB, driver 32.0.101.9175, OpenCL C 1.2 |
| packs | `bonsai-2.5-27b` (4-trit) and `bonsai25-27b-5trit` (5-trit), both 64 layers / D 5120 / FFN 17408 |
| prompt | `The capital of France is`, 8 greedy tokens at ctx 2048 |
| 4-trit start | **16.11 tok/s, 62.05 ms/token**, 645 enqueues/token |
| 4-trit result | **17.63 tok/s, 56.77 ms/token**, 645 enqueues/token |
| 5-trit result | **20.08 tok/s, 49.69 ms/token (median of five)**, 645 enqueues/token |

The 5-trit pack was already on the host at `~/.kindi/packs/bonsai25-27b-5trit`
(5,457,920,000 code bytes, `trit_pack: 5`, source `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`, manifest
source SHA `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`); this pass did not
reconvert it. The earlier 5-trit page measured **55.025 ms / 18.17 tok/s** for the same pack and
prompt, so the same three tokens now run **1.107x** faster. Against the 4-trit start above
(16.11 tok/s, 62.05 ms) the 5-trit resident path is **1.249x** faster.

## Results

4-trit, three configs in order (one run each):

| run | tok/s | ms/token (raw) | tokens |
|---|---:|---:|---|
| start | 16.11 | 62.05 | `[11751, 13, 248046]` |
| after `norm_fold` batching | 16.88 | 59.07 | identical |
| after `gdn_delta` batching | 17.73 | 56.18 | identical |
| final code (audit fixes) | **17.63** | **56.77** | identical |

5-trit, five runs after both changes (r1-r3 before the audit's fence/helper change, r4-r5 on the
final code; the tokens and speed band are unchanged):

| run | tok/s | ms/token (raw) | tokens |
|---|---:|---:|---|
| r1 | 19.91 | 49.91 | `[11751, 13, 248046]` |
| r2 | 20.13 | 49.66 | identical |
| r3 | 20.17 | 49.57 | identical |
| r4 (final code) | 19.92 | 49.99 | identical |
| r5 (final code) | 20.08 | 49.69 | identical |
| median of five | **20.08** | **49.69** | identical |

All four-trit and five-trit runs emitted the same three tokens `[11751, 13, 248046]` =
`" Paris.<|im_end|>"` under the 8-token limit, matching the earlier pages and the CPU pack.

## What changed

| change | effect |
|---|---|
| `norm_fold` stages every Hadamard block in local memory | one set of stage barriers for the whole 5,120-wide vector instead of one set per block; the per-block pair order is unchanged |
| `gdn_delta`/`gdn_delta_l2` load `M` in batches of eight rows | eight independent loads per iteration while `sk` and `o` still accumulate in i-ascending order; the serial 128-load chain per lane is gone |
| 5-trit pack on the new kernels | 5.46 GB of code bytes instead of 7.14 GB; the encoder and its arithmetic are unchanged |
| order-preserving audit fixes | the norm phase's cross-lane `h` read now uses a local+global fence, and both delta kernels share one `gdn_delta_cell` helper | no arithmetic change; removes a local-fence-only visibility hazard and the duplicate loops |

The queue profile covers all **7 full model passes** of the profiled run (4 prompt passes without
the head and 3 decode passes with it); profiling adds overhead, so this run is slower than the plain
ones. The events sum to **250.15 ms, 35.7 ms per pass**:

| kernel | calls/run | ms/pass |
|---|---:|---:|
| `clEnqueueGemv` | 257 | 24.85 |
| `clEnqueueNormFold` | 129 | 5.29 |
| `clEnqueueGdnDelta` | 48 | 2.63 |
| `clEnqueueSiluFold` | 64 | 0.80 |
| `clEnqueueGdnMixFold` | 48 | 0.61 |
| `clEnqueueSsmGatesConv` | 48 | 0.52 |
| `clEnqueueQkNormRope` | 16 | 0.44 |
| `clEnqueueAttnDecode` | 16 | 0.23 |
| `clEnqueueFoldResident` | 16 | 0.19 |
| `clEnqueueArgmax` | 1 | 0.17 |

`NormFold` falls from 7.70 to 5.29 ms/pass and `GdnDelta` from 5.19 to 2.63 ms/pass. The GEMV is
**24.85 ms for 5.46 GB of code bytes, about 220 GB/s**, in line with the 220 GB/s top row of the
4-trit pack probe (`docs/benchmarks/2026-11-25-i7-8086k-arc-a770-pack/`); the 5-trit pack's own
earlier probe projected 56.173 ms for one 5-trit ternary pass. The remainder between the event sum
and the plain 49.7 ms step is not split into host and launch-gap components on this page; a no-op
enqueue measured about 12 us on this host, so per-launch cost is part of it.

## Correctness

Every run listed above produced the same 8-token greedy list as the previous 5-trit and 4-trit pages
and the CPU pack. Both changed kernels keep each block's (or row's) operation order, so they are
expected to be bit-identical, not an approximation; the 8-token list is not a full-logit check.

The teacher-forced `intel-step --steps 1` comparison was started but did not finish within a
15-minute budget on this host (the 27B CPU reference held 21 GiB), so this pass does **not** claim a
new `max |dlogit|` number. Both changes keep every `sk`/`o` addition and every Hadamard pair in the
same order, and the identical 8-token list is the observed gate; the last completed logit check for
this pack remains the previous page's teacher-forced 1/1 exact, `max |dlogit| 1.69e-04`.

## Tried and rejected

- **Eight rows per work item in the grouped GEMV.** The grouped kernel was changed to load
  `vload8` per slot and halve its row blocks. Three runs per arm gave **20.00 tok/s against
  19.96** for the four-row kernel (same `[11751, 13, 248046]` tokens, 645 enqueues), i.e. inside
  run noise, so the change and its tests were reverted. The phase count is still the lever: on the
  same eight-row kernel `KINDI_INTEL_PARTS=16/12/1` gave **17.74/15.73/2.55 tok/s**, so the measured
  28-part default stays. `arc-27b-gemv8-summary.json` is derived from those local arms; the
  four- and eight-row raw reports are tracked here, while the 1/12/16-part raw runs were local and
  are not.
- **One `float4` x-window load per slot, reused by the four rows.** Measured GEMV 221.54 ->
  222.41 ms over 7 profiled steps, i.e. no gain (the compiler already reuses the scalar loads).
  The change and its test were reverted.
- **Fused attention (`KINDI_INTEL_ATTN_FUSED=1`).** 17.90 tok/s against 20.10 for the split path;
  the split kernels stay the default.
- **24 phase parts instead of 28.** 20.18 against 20.10 tok/s, inside run noise; the measured
  28-part default stays.

## Scope

Qwen4 35B-A3B was not touched in this pass. Its native Arc path is still dominated by host dense/PLE
work at about 1.3-1.4 tok/s; the fast external path is llama.cpp Vulkan on the IQ1_S file (about 50
tok/s, documented on the 2026-12-09 IQ1_Vulkan page). No 27B llama.cpp/Vulkan control was run here,
so this page does not claim a win over that baseline.

## What is not claimed

- One A770, one Windows host, one driver, one prompt, eight tokens; no Linux/oneAPI, server,
  second-Arc or long-context measurement.
- `--resident` is opt-in. The default `intel-run` and server output are unchanged but were not
  re-benchmarked; this page moves no support claim.
- The 5-trit pack and its 1.5625-times-smaller code file existed before this pass; only the kernel
  changes are new here.
- The phase split (28) and the 5-trit layout are tuned/tested on this card and pack;
  `KINDI_INTEL_PARTS` still overrides the split.

## Commands

```text
python -m kindi intel-run --resident --pack <PACK> --prompt "The capital of France is" \
  --tokens 8 --ctx 2048 --device-name Arc --json

KINDI_INTEL_PROFILE=queue python -m kindi intel-run --resident --pack <PACK> \
  --prompt "The capital of France is" --tokens 8 --ctx 2048 --device-name Arc --json

KINDI_INTEL_ARGMAX=0 python -m kindi intel-step --resident --pack <5-TRIT PACK> \
  --steps 1 --device-name Arc --json
```

Raw reports in this directory: `arc-27b-base.json`, `arc-27b-normbatched.json`,
`arc-27b-delta8.json`, `arc-27b-delta8-profile.json`, `arc-27b-5trit-r1.json` through
`arc-27b-5trit-r3.json`, `arc-27b-5trit-final-r1.json`, `arc-27b-5trit-final-r2.json`,
`arc-27b-5trit-profile.json`, `arc-27b-gemv8-four-row-r1.json` through `r3`,
`arc-27b-gemv8-eight-row-r1.json` through `r3` and `arc-27b-gemv8-summary.json`.
