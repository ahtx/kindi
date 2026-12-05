# Dory p2 trace and Q6_K attention-V on the Arc A770 (2026-12-04)

Status: **measured experiment, not a support claim.** The p2 near-tie was traced host-versus-device
at k=1, then Q6_K attention-V was routed through the tested compensated Q6 kernel behind
`--device-q6v`. The opt-in path **narrows p2's gap from 0.1082 to 0.0128 nats but breaks p3**, so
the k=1 gate falls from **3/4 to 2/4**. Q6 V remains host-side by default.

## Result

Released file: `dory-q5_k_m.gguf`, 3,673,288,864 bytes, sha256
`96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0`. A770, OpenCL, six BLAS
threads, `--emulate all`, `--loops 1`.

| path | p1 | p2 | p3 | p4 | gate |
|---|---|---|---|---|---|
| Q6 V host (default) | 32/32 | miss token 4, rank 2, gap **0.1082** | 32/32 | 32/32 | **3/4** |
| Q6 V device (`--device-q6v`) | 32/32 | miss token 4, rank 2, gap **0.0128** | **miss token 8**, rank 2, gap **0.3389** | 32/32 | **2/4** |

The p2 token is still `11525 ' village'` against `8256 ' town'`, with the same top-5
`[11525, 8256, 5718, 1010, 14897]`; only the margin changes. Q6 V does not close the p2 near-tie
at k=1. The p3 regression is new: token 8 becomes `1850 ' return'` (16.7957) instead of `2849 ' else'`
(16.4568), rank 2, top-5 `[1850, 2849, 6421, 1059, 16445]`. The default path reproduces p3 at
32/32 in a separate run, so the regression is attributable to the V routing, not to a flaky gate.

At k=2, p2 changes in the opposite direction but still misses. The current default host-V path
stops at token 0 (`1894 ' man'`, 11.1684, golden `3709 ' small'` at 11.1330; gap 0.0355). Device
V picks the golden `3709` first and then stops at token 1 (`1044 ','` 13.0343 vs `11525 ' village'`
12.9448; gap 0.0895), so matched tokens go **0 -> 1** but the prompt still does not close. The
older 0.0839 k=2 row was recorded before the Q6 `ffn_down` device routing; the current default is
0.0355. This k=2 comparison is p2-only; the full four-prompt gate was not rerun at k=2.

## Commands

```sh
# default host V, p2 only
python tools/dory_reference.py --model <MODEL>/dory-q5_k_m.gguf \
  --goldens docs/benchmarks/dory-d0/goldens/goldens.json --k 1 --device Arc --only k1-p2

# opt-in device V, all four prompts
python tools/dory_reference.py --model <MODEL>/dory-q5_k_m.gguf \
  --goldens docs/benchmarks/dory-d0/goldens/goldens.json --k 1 --device Arc --device-q6v

# p2 prefix trace: prompt plus the four golden-matched tokens, host vs device
python tools/dory_reference.py --model <MODEL>/dory-q5_k_m.gguf \
  --ids 23322,6610,1261,2142,1044,2156,1486,1261,3709,1044,1457,93651 \
  --loops 1 --device Arc --device-q6v --trace-compare
```

The opt-in upload is **288 Q5_K/Q6_K tensors, 2,213.4 MiB, 7.5 s**; the default remains 270
tensors, 2,176.5 MiB.

## Layer trace

`--trace-compare` runs the host and device forwards over the same 12-token p2 prefix and compares
the hidden state at the last token position. Node 0 is the embedding; `l_out-N` is the state after
virtual layer N.

| node | host vs device, Q6 V device | host vs device, Q6 V host |
|---|---:|---:|
| `embd` | 0 | 0 |
| `l_out-0` | **3.3528e-07** (first non-zero) | 3.3528e-07 |
| `l_out-1` | 6.4075e-07 | 6.4075e-07 |
| `l_out-2` | **2.5633e-04** (first above 1e-6) | 2.5633e-04 |
| `l_out-4` | 1.8657e-03 | 1.8655e-03 |
| `l_out-71` (worst) | 1.0219e-02 | 7.6413e-03 |
| final logits, max abs | 5.3944e-01 | 4.8568e-01 |

The first non-zero host/device node is **`l_out-0` at 3.35e-07**; the first amplified node is
**`l_out-2` at 2.56e-04**. That is the same `l_out-2` boundary the existing p4 trace reported
(4.1e-04). The host/device divergence therefore starts **before** V: the first four rows are
identical to printed precision whether V is on the host or the device. V still materially changes
the final margin (0.1082 -> 0.0128), so this is not a claim that V is unimportant; it is a claim
that V is not where the host/device separation begins.

To isolate V itself, the same script ran the device with Q6 V off and on and compared the two
traces:

| node | device V off vs on |
|---|---:|
| `embd` .. `l_out-3` | 0 (bit-identical) |
| `l_out-4` | **1.1921e-07** (first non-zero) |
| `l_out-8` | **4.0979e-04** (first above 1e-6) |
| `l_out-69` (worst) | 9.1709e-03 |
| final logits, max abs | 4.2402e-01 |

The early V differences are consistent with being erased by the emulated F16 K/V rounding, which is
why the first surviving V-only difference is `l_out-4`, not the first attention layer. A control
with F16 K/V and flash disabled (`DORY_EMULATE=q8k,bf16-head`) puts the first V-only difference back
at `l_out-0` (2.98e-08), consistent with that masking mechanism; the control disables both stages
and changes the attention arithmetic, so it cannot separate F16 from flash and is not a candidate
gate. Once the values cross a rounding boundary the
difference is amplified at `l_out-8` and carried to the logits. The exact k=1 p2 ranking still does
not change; p3's does.

## What this does not establish

- **No binary node dump for p2.** The trace above compares the host reference with the device
  reference. It names the first layer where the device path separates from the host path; it does
  not name the first layer where either differs from the pinned llama.cpp binary. The p4 node trace
  was produced by a patched callback build that is not present in this tree; the available
  `llama-eval-callback.exe` in `<KINDI>/prism-llama/bin` rejects the `dory` architecture, so the
  binary comparison remains open.
- **k=1 gate, k=2 p2 spot check.** The full four-prompt gate was not rerun at k=2; only p2 was
  compared there.
- **One host, one card, one prompt for the trace.** The gate covers all four prompts, but the trace
  is the p2 prefix only.
- **Not a speed measurement.** Q6 V adds 18 tensors (36.9 MiB) and is opt-in; the timings in the
  run logs are incidental.

## Tests

```sh
python -m pytest -q tests/test_dory_reference.py tests/test_intel_q5k.py tests/test_intel_q6k.py
```

**86 passed** after adding the opt-in upload test, the Q6-V routing test, the trace-comparison
tests, and the golden-name filter test. The default upload test still pins that Q6 attention-V stays
on the host.

Artifacts: [`p2-hostv-k1.txt`](p2-hostv-k1.txt), [`p2-devicev-k1.txt`](p2-devicev-k1.txt),
[`p3-hostv-k1.txt`](p3-hostv-k1.txt), [`gate-k1-devicev.txt`](gate-k1-devicev.txt),
[`p2-trace-host-vs-device-k1.txt`](p2-trace-host-vs-device-k1.txt),
[`p2-trace-host-vs-devicev-k1.txt`](p2-trace-host-vs-devicev-k1.txt),
[`p2-trace-device-q6v-diff.txt`](p2-trace-device-q6v-diff.txt),
[`p2-trace-device-q6v-diff-nof16.txt`](p2-trace-device-q6v-diff-nof16.txt),
[`p2-hostv-k2.txt`](p2-hostv-k2.txt), [`p2-devicev-k2.txt`](p2-devicev-k2.txt), and the trace
helper [`trace_q6v_diff.py`](trace_q6v_diff.py). The helper runs from the repository root with
`DORY_MODEL=<MODEL>/dory-q5_k_m.gguf python docs/benchmarks/2026-12-04-i7-8086k-arc-a770-dory-p2-q6v/trace_q6v_diff.py`;
`DORY_EMULATE` selects the control.
