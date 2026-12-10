# Intel Arc A770 support on Kindi 0.9.6

Status: **experimental Arc path with one measured Bonsai gate.** This branch rebases the measured
Arc work onto Kindi 0.9.6 and carries the latest resident/5-trit speed pass. The Bonsai 2 2B passes
the measured M3 `kindi verify` and M4 server/cache gate. The Bonsai 2.5 27B server and resident
paths are measured but remain experimental. The installer, multi-card/tandem path, backend
registry/catalog integration and M8 remain open.

The existing CUDA/ROCm and CPU paths are unchanged unless `KINDI_DEVICE=intel` is set.

## What this branch adds

- **Device probes** (`kindi intel-*`): `intel-info`, `intel-smoke` (Level Zero), `intel-cl`,
  `intel-caps`, `intel-sycl`, `intel-tier`, `intel-gemm`, `intel-ternary`, `intel-pack`,
  `intel-norm`, `intel-step` and `intel-run`. Each command is read-only or probe-only unless it
  says it runs a pack.
- **Readiness report**: `kindi intel-support MODEL` reads a Kindi pack, a Dory GGUF or an Inkling
  GGUF and reports the path, resident bytes and context fit without loading weights.
- **Arc decode engine**: `kindi/intel_engine.py` presents `ArcStep` with the CPU engine's
  `feed`/`step`/`reset` and `M`/`conv`/`Kc`/`Vc` contract. `engine.make_engine` routes
  `KINDI_DEVICE=intel` to `ArcEngine` for dense Bonsai packs and refuses other families instead of
  silently falling back to the CPU.
- **Bonsai 2 2B server**: the gate accepts the measured PTQ1_0 2B artifact and `ArcEngine.generate`
  supplies the greedy contract `kindi verify` calls. A same-shaped Bonsai 2 27B and 2B packs from
  other quantizations stay `intel-step` probes.
- **Resident server path**: the server builds the resident layer loop by default
  (`KINDI_INTEL_SERVER_RESIDENT=1`) with device attention and a lazy host f16 K/V mirror. Saved
  openings and turns work through `begin_restore`/`state_restored`; `KINDI_INTEL_SERVER_RESIDENT=0`
  keeps the older host-attention path.
- **5-trit pack**: `kindi convert --trit-pack 5` writes 26 code bytes per 128 weights; `pack_gemv5`
  reads it directly. The server gate accepts the measured base-source 5-trit 27B pack and refuses
  other 5-trit sources. The resident pass adds the fused norm/silu/GDN folds, four-row work-group
  GEMV, grouped launches, the 28-part phase split and short-context attention work-groups.
- **Prompt cache hand-off**: `kindi/cache.py` calls an engine's optional `state_restored` hook after
  restoring an opening, turn, branch or parked state, so the Arc engine uploads its device-side
  recurrent state before the next token.
- **Dory**: `kindi/dory.py` maps and validates the released looped normalized-GPT file and refuses
  conversion with a specific message while there is no Dory engine. `tools/dory_reference.py`
  provides the host reference and the A770 Q5_K/Q6_K device path.
- **Q5_K / Q6_K and MTP**: `intel_q5k.py`, `intel_q6k.py`, `intel_mtp.py`, `mtp_cpu.py` and
  `mtp_heads.py` carry the dequantising GEMV kernels and the 27B draft head. `phase_bytes` now
  handles tensor widths other than 128 columns, which the MTP head's smaller matrices need. The
  MTP acceptance evidence page is deliberately not claimed here: its own integrity note says the
  stored drafts do not reproduce the published table.
- **Inventory**: `kindi cards` adds an Intel row from the same OpenCL probe; Intel is never counted
  as CUDA.

## Measured on the A770 (earlier runs, committed here as evidence)

| Area | Measurement | Page |
|---|---|---|
| Hardware / Level Zero / OpenCL qualification | 16,384 MiB A770, driver 32.0.101.9175, 1 Level Zero device, exact vector-add/GEMM | [2026-11-22](benchmarks/2026-11-22-i7-8086k-arc-a770/README.md) |
| Four-row packed ternary GEMV | 1.357x the one-row-per-work-item kernel at 4096x8192 | [2026-11-25 rows4](benchmarks/2026-11-25-i7-8086k-arc-a770-gemv-rows4/README.md) |
| Full 2B decode step | 8/8 greedy tokens vs `cpu.Engine`, max abs logit delta 2.63e-04 | [2026-11-26 step](benchmarks/2026-11-26-i7-8086k-arc-a770-step/README.md) |
| Bonsai 2 2B server | 4/4 prompts token-exact, 40/40 tokens, **21.9-23.4 tok/s**; 3 server/cache tests | [2026-12-07 2B](benchmarks/2026-12-07-i7-8086k-arc-a770-2b-server/RESULTS.md) |
| q8_0 K/V | 285,212,672 bytes vs 536,870,912 at 8,192 context (53.1%), same 16 tokens, ~3-4% more ms/step | [2026-11-29 q8 K/V](benchmarks/2026-11-29-i7-8086k-arc-a770-q8-kv/README.md) |
| Dory Q5_K + Q6_K | 2.0 s at loops=1 and 4.6 s at loops=4 vs 61.6/163.1 s host; k=1 gate 3/4 | [2026-11-30 Dory Q6](benchmarks/2026-11-30-i7-8086k-arc-a770-dory-q6/README.md) |
| 27B server/cache | 2/2 A770 tests passed in 151.99 s; real HTTP `/v1/models` and one-token completion | [2026-12-04 server](benchmarks/2026-12-04-i7-8086k-arc-a770-bonsai27b-server/README.md) |
| 27B resident decode | **20.08 tok/s** median of five, 49.69 ms/token at 5-trit; 17.63 tok/s at 4-trit | [2026-12-09 resident](benchmarks/2026-12-09-i7-8086k-arc-a770-27b-norm-delta/README.md) |
| 27B resident start | 55.025 ms/token median, 18.17 tok/s, 2.16x the measured starting speed | [2026-12-07 resident](benchmarks/2026-12-07-i7-8086k-arc-a770-5trit-speedup/README.md) |
| 27B 5-trit server | 20.34 tok/s median (6 x 8-token: 1 cold, 5 warm), 0.93-0.95 s warm prompt read; 16.95 tok/s sustained over 64 tokens | [2026-12-08 server](benchmarks/2026-12-08-i7-8086k-arc-a770-5trit-096/README.md) |
| Dory Q6_V reference | latest shared-context trace and gate | [2026-12-04 Dory P2](benchmarks/2026-12-04-i7-8086k-arc-a770-dory-p2-q6v/README.md) |

Rows through 2026-12-04 are earlier evidence from the fork's A770 test rig. The 2026-12-07 2B row
is the measured M3/M4 gate, the 2026-12-09 resident row is the latest speed pass, and the
2026-12-08 server row is a fresh run of this head. None is a support promise for another card or
driver.

## Commands

```bash
# Read-only probes
python -m kindi intel-info
python -m kindi intel-caps --device-name Arc
python -m kindi intel-support /path/to/pack-or-model.gguf --ctx 8192

# Device kernels / one step (requires an Intel OpenCL device)
python -m kindi intel-cl --device-name Arc
python -m kindi intel-ternary --rows 2048 --cols 2048 --device-name Arc
python -m kindi intel-step --pack /path/to/pack --steps 4 --device-name Arc
python -m kindi intel-run --pack /path/to/pack --prompt "The first primes are" --tokens 16 --device-name Arc
```

`kindi intel-step` and `intel-run` need a converted dense Bonsai pack. `intel-support` also accepts
the Dory and Inkling GGUF shapes and reports the honest CPU-only limit for families with no Arc
kernels.

## Limits

- The rebase itself was CPU-only and no A770 was attached then; the 2026-12-08 server run later
  ran on the A770 at this head. The earlier rows remain prior evidence, not a re-run by this
  rebase.
- `kindi/models`, the fork's `kindi/backends` registry and the installer are **not** part of this
  PR. The Arc path is reached through `engine.make_engine` directly, not through a `BonsaiBackend`
  adapter.
- Dory still has no engine: the reference tool and metadata refusal are present, not a served Dory.
- Multi-card and CPU+Arc tandem are not implemented; `KINDI_INTEL_DEVICES` must name one device.
- The server path requires f16 K/V. The default resident path uses device attention with a host
  K/V mirror; q8_0/k8v4 caches remain `intel-step` probe modes.
- Qwen4-35B-A3B is not a native Arc server here. Its native reference path is about 1.3-1.4 tok/s;
  the 25.43-26.18 tok/s Vulkan result is an external llama.cpp path and stays in PR #108.

## Validation

```text
python -m pytest -q
371 passed, 13 skipped
```

A real A770 server run on the 5-trit pack is recorded in the
[2026-12-08 page](benchmarks/2026-12-08-i7-8086k-arc-a770-5trit-096/README.md): 20.34 tok/s median
over six eight-token requests (one cold, five warm) and 16.95 tok/s over four 64-token requests, with a 0.93-0.95 s warm
prompt read. The Bonsai 2 2B gate is recorded in the
[2026-12-07 page](benchmarks/2026-12-07-i7-8086k-arc-a770-2b-server/RESULTS.md): 4/4 prompts
token-exact at 21.9-23.4 tok/s. The skips are the hardware-gated A770 tests (`KINDI_ARC_PACK` and
`KINDI_DORY_GGUF`) and the platform-specific probes; no model weights or secrets are included in
this branch.
