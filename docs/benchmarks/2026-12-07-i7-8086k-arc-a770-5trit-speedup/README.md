# Bonsai 2.5 27B 5-trit resident decode: 8.40 -> 18.17 tok/s on the Arc A770 (2026-12-07)

This page records a measured decode-speed pass over the 5-trit Bonsai 2.5 27B pack on the installed
Intel Arc A770. The resident path (`intel-run --resident`, i.e. `KINDI_INTEL_RESIDENT=1`) is the one
measured; the default/server output is unchanged, but that path was not re-benchmarked. The baseline is the same host, pack and resident
path before this pass: **119.012 ms/token (8.40 tok/s)**, 1,286 enqueues per token.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 16 GiB, driver 32.0.101.9175, OpenCL C 1.2 |
| pack | `bonsai-2.5-27b-trit5`, 5-trit layout, 64 layers / D 5120 / FFN 17408 |
| prompt | `The capital of France is`, 8 greedy tokens at ctx 2048 |
| baseline | 119.012 ms/token, 8.40 tok/s, 1,286 enqueues/token |
| result | **55.025 ms/token median, 18.17 tok/s, 645 enqueues/token** |

## Result

Three runs of the same command after the pass:

| run | ms/token | tok/s | enqueues/token | tokens |
|---|---:|---:|---:|---|
| r1 | 55.241 | 18.10 | 645 | `[11751, 13, 248046]` |
| r2 | 55.025 | 18.17 | 645 | `[11751, 13, 248046]` |
| r3 | 54.904 | 18.21 | 645 | `[11751, 13, 248046]` |
| median | **55.025** | **18.17** | **645** | identical |

`119.012 / 55.025 = 2.163x`, so the 5-trit resident path is **2.16x** its measured starting speed.
The same 8-token prompt on the 4-trit pack went from 123.380 to a **62.379 ms/token median
(16.03 tok/s, 1.979x; individual runs 61.73-71.16)**; the 4-trit pack moves 7.14 GB of ternary bytes against the 5-trit pack's
5.88 GB, so it lands just below 2x and is reported as context, not as the headline. All runs emitted
the same three tokens `[11751, 13, 248046]` = `" Paris.<|im_end|>"` under the 8-token limit.

## What changed

| change | effect |
|---|---|
| four-row work-group GEMV with the phase sum in local memory | removes the 401 reduce launches and the 39.7 MB partial buffer per token |
| reusable kernel argument slot and per-tensor cached kernels | ~8 ms/token of host argument setup removed before this pass; the pass keeps one kernel per tensor with only the output pointer rewritten |
| 28 phase parts (was 32) | measured best after the launch-count cuts: 61.4 ms vs 64.7 ms at 32 |
| one GEMV group launch for qkv+gate, q/k/v and gate+up | 144 launches removed; the host concatenates the row blocks and the kernel selects each tensor from cumulative bounds |
| one `ssm_gates_conv` launch for SSM gates and conv | 48 launches removed; the two kernels were already independent |
| L2 normalization folded into `gdn_delta` | 48 launches removed; each delta work-group normalizes its one q/k head with the same sequential Kahan sum and epsilon |
| one work-group per q/k row in `qk_norm_rope_wg` | the 28 serial row work-items become 28 x `HD` lanes, with lane 0 keeping the exact Kahan RMS sum |
| one work-group per head in `attn_decode_wg` for n <= 2048 | 16 single-item work-items become 16 x 256 lanes; lane 0 keeps the serial t order and every score/V order is unchanged, so the result is bit-identical. Longer contexts keep `attn_decode` |

Enqueues per token fall from **1,286 to 645 (-49.8%)**. The queue profile's kernel table sums to
643 of the 645 enqueues: 257 GEMV (was 401), 129 norm/fold, 64 silu/fold, 48 GdnMixFold, 48 GdnDelta,
48 SsmGatesConv, 16 attention, 16 qk/rope, 16 FoldResident and 1 argmax (the two writes are not
kernel launches). The output is not changed by the group kernel: each row keeps the same four-row,
ascending-part sum as the per-tensor work-group kernel, and the 8-token token list is identical.

The queue profile (events, one run; profiling adds overhead, so its wall time is higher than the
plain runs) splits the step into **41.638 ms GPU** and **17.133 ms host/launch gap**, 58.770 ms wall,
with the GEMV at 25.494 ms over 257 launches, norm/fold at 7.748 ms over 129, GdnDelta at 5.193 ms
over 48 and attention down from 3.392 to **0.247 ms** over 16 launches. `queue-profile.json` holds
the per-kernel table.

## Correctness

The 8-token greedy output is identical to the baseline and to the CPU pack (` Paris.<|im_end|>`).
The short-context attention kernel is checked against the old one on the same 4-token prefix:
both return token 9624 and **bit-identical full logits (max |Δ| 0.0)**, recorded in `attn-ab.json`.
At the 2,048-position boundary on the 2B pack both kernels also return token 98 and
**bit-identical full logits (max |Δ| 0.0)**, recorded in `attn-2048.json`.
The 27B teacher-forced `intel-step --resident --steps 1` comparison against `cpu.Engine` is
**1/1 token-exact at pos 3** (`ref_tok == got_tok == 9624`), max |Δlogit| **1.69e-04** (max relative
9.16e-01 at a near-zero logit), **70.488 ms** and **645 enqueues** for the compared step. The packed
bytes are unchanged: this pass changes kernels and launch grouping, not the 5-trit encoding or its
scales.

## What is not claimed

- One A770, one Windows host, one driver, one prompt; no second Arc, Linux/oneAPI, server or
  multi-user measurement.
- `--resident` is opt-in. The default `intel-run`/server output is unchanged, but its grouping and
  28-part changes were not re-benchmarked; this page does not move a support claim.
- The 4-trit pack is 1.979x on the same prompt, below 2x; only the 5-trit resident path
  reaches 2.16x.
- The 28-part choice is tuned on this card and pack; `KINDI_INTEL_PARTS` still overrides it.
- The fast attention path covers up to 2,048 decode positions; longer contexts use the old
  kernel (not measured here). A 300-token 2B run with the fast kernel matched the earlier
  300-token output exactly; `b300-old.json` is that earlier mixed-threshold run, not a pure
  old-kernel run. The 2,049-position fallback was not compared against the fast path.

## Commands

```text
python -m kindi intel-run --resident --pack <PACK> --prompt "The capital of France is" \
  --tokens 8 --ctx 2048 --device-name Arc --json

KINDI_INTEL_ARGMAX=0 python -m kindi intel-step --resident --pack <PACK> \
  --steps 1 --device-name Arc --json
```

Raw reports: `base-27b-5trit.json`, `base-27b-4trit.json`, `run-27b-5trit-r1.json` through
`run-27b-5trit-r3.json`, `run-27b-4trit.json`, `run-27b-4trit-r1.json` through
`run-27b-4trit-r3.json`, `step-27b-5trit-resident-1.json`, `attn-ab.json`, `queue-profile.json`,
`b300-old.json`, `b300-fast.json`, `attn-2048.json` and `full-gate.json` in this directory.
