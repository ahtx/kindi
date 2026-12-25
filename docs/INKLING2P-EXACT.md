# Inkling-2-Mini exact mode

`kindi --pack PACK --inkling-engine p4 --exact serve` (or `exact = 1` in `kindi.conf`, `KINDI_EXACT=1`, `KINDI_FAST=0`, `INK2_EXACT=1`)
forces every default that changes the computed function off. Precedence: config file < environment < `--exact`.
Unset, the engine runs its defaults (what `--inkling-engine p4` does without `--exact`): see "Default and exact" in docs/INKLING2P.md.

Exact mode is slower and uses more VRAM per KV row. It is for checking the engine against a reference, not for serving.

## What `--exact` forces

The environment is set before any engine module is imported, so nothing applied later can undo it. A conflicting `INK2_*` value you set is overwritten (the log names each one). The list is
`EXACT_SET` in `kindi/inkling2p/exact.py`.

| Variable forced | Value | Why |
|---|---|---|
| `INK2_DP4A`, `INK2_DECODE_SHAREQ` | 0 | int8 activations (two terms) change the function; SHAREQ only memoises them |
| `INK2_KV` | f16 | k8v4 is a lossy KV format |
| `INK2_ROUTE_MODE`, `INK2_ROUTE_EXP` | off, 0 | p95 / loops886 drop experts at decode |
| `INK2_REQ4_EXPERTS`, `_DENSE`, `_HEAD` | 0 | Q8_0 weights re-encoded as NVFP4 (Q4_K_XL blocks 20-23) |
| `INK2_PREFILL_ATTN_DP4A`, `INK2_PREFILL_ATTN_SPLIT` | 0 | int8 QK in prefill attention (k8v4 only) |
| `INK2_PREFILL_DENSE_GEMM` | 0 | unsure (fp32 sgemm of dequantised weights vs the fp16 kernels): forced off |
| `INK2_DECODE_SPLITKV`, `INK2_DECODE_SWA` | 0 | order-only / bitwise claims, k8v4 only: forced off where unsure |
| `INK2_BLOCK_UNSPLIT` | 0 | window boundaries: a cached prefix equals an uncached prefill |
| `INK2_PREFILL_ROWS` | 512 | fixed prefill windows |

Kept on because they are reorders or fusions that do not change the function: tiled prefill kernels, `DECODE_SMALL`,
`RESV2`, `EPI`, `EMB_HOST`, `SKVF`. The block cache is still allowed; its fingerprint carries an `exact` marker, so
exact and default modes never share blocks (the default fingerprint is unchanged).

`/health` reports `"exact": true` only while the process still holds the whole exact set. `set_route_mode` refuses a routing trim while exact mode is on.

`INK2_EXACT_KEEP=VAR,VAR` keeps the named variables at the value you set (for bisecting); `/health` then reports
`exact: false`.

## Measured, 2026-12-04, Tesla P4, Q4_K_XL, reference `kindi/reference-inkling2.json`

Reference: llama-server answers (top-1 and top-2 gap) for 10 probes and 429 paragraph positions (439), teacher-forced
through the decode graph.
The paragraph is stored one character per token (430 tokens), which is unusual input for the model. Both programs got the same
ids, so the comparison is fair, but the mismatch rate may differ on normally tokenised text (not measured).

Two gates are reported on every `kindi verify`:

- ours: every probe matches, at least 90% of paragraph positions, tie gap 0.01 (kindi/inkling2p/verify.py);
- upstream's: zero non-tie mismatches, tie gap 0.08, over all positions. Upstream's rule also lets a mismatch pass when
  the engine gives the reference's second token; this reference does not record that token, so here a gap under 0.08 is
  the whole tie test (same or looser than upstream's).

In exact mode `kindi verify` is decided by upstream's rule on the decode positions and on the prefill path (every 8th
paragraph position prefilled through the server's `_prepare_prompt`). `INK2_VERIFY_PREFILL=1` adds the prefill pass to any
run; `INK2_VERIFY_PREFILL_STRIDE=n` sets its spacing.

| Configuration | Mismatches / non-tie (of 439 decode positions) | Ours (90%) | Prefill path (mismatch / non-tie) |
|---|---|---|---|
| `--exact` | 43 / 32 | PASS (386 of 429) | 9 / 8 of 53 |
| production (k8v4, p95, dp4a) | 100 / 88 | FAIL (329 of 429) | 4 / 4 of 13 |
| exact + `INK2_DP4A=1` | 48 / 38 | FAIL (381 of 429) | 1 / 1 of 13 |
| exact + `INK2_KV=k8v4` | 84 / 70 | FAIL (345 of 429) | 2 / 2 of 13 |
| exact + `INK2_ROUTE_MODE=p95` | 52 / 45 | FAIL (377 of 429) | not run (routing is decode-only) |
| exact + `INK2_REQ4_EXPERTS=1` | 56 / 46 | FAIL (373 of 429) | 1 / 1 of 13 |
| exact + k8v4 + `INK2_PREFILL_ATTN_DP4A=1` | 84 / 70 | FAIL (345 of 429) | 2 / 2 of 13 (one at gap 2.66) |

The prefill column of the first row used every 8th position (53), the others every 32nd (13): not comparable
row to row. The single-flag rows are one run each.

Reading: each of the five suspect flags, alone, moves the result away from the reference (k8v4 most: +27 non-tie; p95
+13; REQ4 +14; dp4a +6), and production is the worst (88 non-tie). Exact mode removes most of the gap and **does not
reach upstream's gate**: 32 non-tie mismatches remain (7%). It reproduces the 386-of-429 rate this engine has had since
the oracle test was first green, so the remainder is not a default-on flag. Turning the fusions and the host embedding off as well
(`INK2_DECODE_SMALL=0 INK2_DECODE_RESV2=0 INK2_DECODE_EPI=0 INK2_EMB_HOST=0` on top of `--exact`) gives the identical
43 / 32: they are not the cause. See the open items below.

## Speed cost (P4, ctx 24576, greedy, three short prompts, 200 tokens max; 512-row prefill best of 3)

| | decode tok/s | 512-row prefill |
|---|---|---|
| production (k8v4, p95) | 15.83 | 7.01 s (73 tok/s) |
| `--exact` | 10.84 (-32%) | 9.35 s (55 tok/s, +33%) |

Exact mode also keeps 32 Q8 experts on the card instead of requantised NVFP4 ones, so 173 NVFP4 + 32 Q8 resident
experts instead of 234 NVFP4; with the f16 KV that leaves fewer decode slots (646 vs 926 at this ctx).

## Running the gate

    python3 -m kindi --pack ~/.kindi/pack --inkling-engine p4 --exact verify

Needs the Q4_K_XL pack (the reference's `model_sha256` must match the pack) and the whole card (stop the server first).
Exit code 0 only when upstream's rule holds on both paths. **Status: not met** against the old reference (above); measured against an f16-KV llama.cpp oracle, see "Update 2026-12-04 (full-distribution oracle)" below. Nothing is committed as a
passing gate test for that reason; the CPU tests (`tests/inkling2p/test_inkling2_exact.py`) cover the switch, the verdict logic
and the prefill-path comparison.

## What is and is not covered

- Covered: Q4_K_XL, against one llama-server capture (439 positions, 10 probes). Decode graph and prefill path.
- Not covered: the GSQ-RCO Q2_K_XL pack (production). No llama.cpp reference exists for it; `exact` there means "the
  same function as our own f16-KV, all-expert baseline", which this document does not measure.
- Not covered: upstream's own reference (`reference-inkling2-mini.json`, Q4_K_M): another file, not run.
- llama-server's own fp16 arithmetic moves its logits by a few tenths of a nat on flat distributions (see
  `kindi/inkling2p/verify.py`); a zero-non-tie result against it may not be reachable by any engine that is not bitwise llama.cpp.

## Update 2026-12-04 (P4, Q4_K_XL, teacher-forced decode graph, 429 paragraph positions, 10 of 10 probes in every run)

- Default flags (INK2_DP4A=0 only): 373 of 429 (87.4%). `INK2_REQ4_EXPERTS=0` alone: 386. The whole exact set: 386 (43 / 32
  non-tie, first divergence position 1). So the rate has not regressed: the 386 -> 373 move is `INK2_REQ4_EXPERTS` (default on).
  Tests: `OracleAgreement` (default flags, floor 85%) and `OracleAgreementExact` (child process, exact set, 90%).
- The reference was captured with llama-server `-ctv q4_0` (K type unrecorded); exact mode keeps f16 K/V, so
  part of the residual 32 non-tie positions may be the oracle's own V-cache rounding. It cannot be separated without a
  llama.cpp run with an f16 cache.
- Prompt path vs decode (8-token prompt): 1.8e-4 default flags, 1.1e-2 with `INK2_PREFILL_DENSE_GEMM=0` (and so in exact mode).
  Not a kernel bug: every op agrees to ~5e-4 until the router's 8th and 9th expert (margins 1e-5..8e-5) swap in one row
  (visit 5 row 6), which moves that row by 1e-2 and the rows after it. With `INK2_PREFILL_ATTN=0` the same prompt is 1.6e-4.
  Over 16 prompts the error is 1.9e-4 .. 8.6e-2 (default) and up to 4e-2 (exact) with the same top-1 in 15 of 16 and 16 of 16.
  The exact-mode prefill-path mismatches in the table above are therefore this sensitivity, not a wrong kernel.

## Update 2026-12-04 (full-distribution oracle)

- The old reference was captured with a q8_0 K / q4_0 V cache; re-capturing it reproduces it exactly (429 of 429 top-1). The same
  llama.cpp with an f16 KV cache differs from it on 46 positions (36 non-tie): the reference's own KV quantisation is as large as
  our whole exact-mode gap.
- `--exact` vs the f16-KV oracle on the 429-position paragraph: 26 mismatches, 18 non-tie (was 43 / 32), KL(oracle||engine) 2.5e-2.
  On three other fixed texts (tool-call JSON, code, prose; 1875 positions): KL 2.4-2.5e-3, top-1 98.3-98.7%, 6-11 non-tie.
  Order-only changes of our own engine (prefill-vs-decode path, fp32 attention split, dense GEMM) move KL by 1e-3..4e-3 on the
  same texts, so on low-entropy text exact mode is within reorder noise of llama.cpp; on the high-entropy paragraph it is
  about 3.5x above the in-engine path noise. It is not bitwise and not zero-non-tie; "exact" means "as close as an
  order change", not "reproduces llama.cpp".
- Flag cost over exact (mean KL, prefill / decode): `INK2_KV=k8v4` 1.1e-2 / 1.2e-2; ROUTE p95 0 / 2.9e-3; REQ4_EXPERTS
  8e-4 / 9e-4; DP4A 0 / 6e-4; production flags 1.2e-2 / 1.4e-2.
- The GSQ pack has no llama.cpp oracle: b12588 refuses `inkling2_loop`. (Superseded by the CPU reference below.)
- Found on the way: `kindi/tokenizer.py` splits digits one at a time (Qwen3.5 pattern); the model's tokenizer.json and llama.cpp use
  `\p{N}{1,3}`, so token ids differ for any text with digit runs (`call_01` -> `0`,`1` vs `01`). **Fixed** (commit 227941d):
  Inkling-2-Mini now tokenizes with its own pattern (`kindi/inkling2p/pretok.py`, `Tok(pre="inkling2")`); the tool_json text is 1070
  ids, identical to `llama-tokenize --no-escape` (the "1033" quoted earlier came from llama-tokenize unescaping the text's literal `\n`).

## Open items

- A per-layer diff against llama.cpp needs its activations; the oracle (llama-server in container 102) was not started.
- Prefill-flag rows should be repeated with a common stride and more than one run.
