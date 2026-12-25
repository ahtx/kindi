# Inkling-2-Mini on small cards: the `p4` engine

`kindi/inkling2p/` is a second engine for Inkling-2-Mini, aimed at cards with about 8 GB (built and measured on a Tesla P4,
Pascal sm_61). It sits beside Kindi's own Inkling engine (`kindi/inkling2*.py`, backend `kindi_inkling2`) and changes
nothing in it: without `--inkling-engine p4` no `inkling2p` module is imported and every other model behaves as before.

What it does differently:

- **Expert slot cache.** The model's 24 stored blocks hold 128 experts each (visited 48 times per token). Hot experts stay
  on the card, a pool of slots holds recently used ones, the rest sit in pinned host memory (optionally capped, with the
  remainder read from disk). A router pick that misses is copied into a slot inside the captured decode graph.
- **Native quantised weights.** Experts and dense weights stay in the file's own ggml types (IQ1_S, IQ2_*, IQ3_XXS, Q2_0,
  IQ4_NL, Q4_K, Q5_K, Q6_K, Q8_0, NVFP4) and are multiplied with dp4a kernels over int8 activations.
- **KV.** `k8v4` (int8 K, 4-bit V, fp16 block scales) or fp16; sliding-window layers use a ring.
- **Block prefix cache.** Any earlier conversation's longest block-aligned prefix is restored (RAM, then disk).
- **Optional** CPU expert tier and DSpark drafter (experimental, off by default), split-KV and SWA decode kernels.

It reads the GGUF in place. The Q4_K_XL file (`general.architecture = inkling2`) and the GSQ-RCO Q2_K_XL file
(`inkling2_loop`) both load.

## Selecting it

Upstream's engine stays the default. The p4 engine is chosen by `--inkling-engine p4`, `inkling_engine = p4` in
`kindi.conf`, or `KINDI_INKLING_ENGINE=p4`:

    kindi --inkling-engine p4 --pack ~/.kindi/pack-p4 convert Inkling-2-Mini-UD-Q4_K_XL.gguf
    kindi --inkling-engine p4 --pack ~/.kindi/pack-p4 serve --port 8093

`convert --inkling-engine p4` writes a pack whose manifest says `backend: kindi_inkling2p`; such a pack always runs on the
p4 engine. A pack converted without the flag (`kindi_inkling2`) runs on upstream's engine unless `--inkling-engine p4` is
given at `serve`/`verify` time (the GGUF path is in the manifest).

## Default and exact

The engine's defaults trade exactness for speed and memory; `--exact` turns every default that changes the computed
function off. They are two named modes, not a gradient:

| | default (`--inkling-engine p4`) | `--exact` |
|---|---|---|
| activations | int8 dp4a (two int8 terms) | fp16/fp32 paths |
| KV | `INK2_KV`, engine default fp16, production k8v4 | f16 |
| routing | all experts unless `INK2_ROUTE_MODE=p95` is set | all experts |
| requantised weights (`INK2_REQ4_*`) | on for Q8_0 experts | off |
| prefill windows | adaptive | fixed 512 rows |
| speed (P4) | fastest | about 30% slower decode, 33% slower prefill |
| `kindi verify` gate | probes match + at least 90% of paragraph positions (tie gap 0.01 nats) | zero non-tie mismatches at tie gap 0.08 on decode and prefill paths |

Both gates are printed on every `verify`; the mode only chooses which one sets the exit code.

**Exact mode is not bitwise and does not currently pass the zero-non-tie gate against the available llama.cpp captures.**
It is within the noise of order-only changes against an f16-KV llama.cpp on low-entropy text and about 3.5x above that noise
on a high-entropy paragraph. Numbers, flags and the open items are in [INKLING2P-EXACT.md](INKLING2P-EXACT.md).
`KINDI_FAST=0` (the convention of Kindi's other engines) is read as `--exact` only when the p4 engine is selected.

## Configuration

Config keys (all inert for other models): `inkling_engine`, `exact`, `conv_block`, `conv_ram_mb`, `conv_disk_mb`,
`conv_dir`; see `docs/CONFIGURATION-REFERENCE.md`. The engine's own switches are `INK2_*` environment variables read at
start-up (they are not `KINDI_*` and are not in the generated reference); the ones that decide a run:

| Variable | Meaning |
|---|---|
| `INK2_KV` | `f16` or `k8v4` |
| `INK2_ROUTE_MODE` | `off`, `p95`: keep fewer experts per visit at decode (lossy) |
| `INK2_EXPERT_PROFILE` | routing-count `.npz` (layers x experts) ranking which experts stay on the card; unset: `~/.kindi/expert-profile.npz`; no such file: every expert counts the same; empty: no card experts |
| `INK2_HOST_RAM_MB` | cap the pinned host expert tier (the rest is read from disk) |
| `INK2_CONV_DIR`, `INK2_CONV_RAM_MB`, `INK2_CONV_DISK_MB` | block cache location and budgets |
| `INK2_ARENA_CACHE_DIR` | where arena caches are kept (unset: `~/.kindi/arena-cache`; up to a few GB) |
| `INK2_SPEC=dspark`, `INK2_DSPARK` | DSpark drafter and its GGUF (default: `dspark-Inkling-2-Mini-Q8_0.gguf` beside the model); experimental, greedy only |

## Tests

    python3 -m unittest discover -s tests/inkling2p -t . -p 'test_*.py'

CPU-only tests run anywhere. Tests that need a GPU are gated by `INK2_GPU_TESTS=1` (and a pack in `INK2_TEST_PACK`,
default `~/.kindi/pack-gsq`); tests that need model files read `INK2_TEST_GSQ`, `INK2_TEST_Q4XL`, `INK2_TEST_DSPARK`,
`INK2_TEST_TEMPLATE`, `INK2_TEST_PROFILE` and skip with a reason when the path is unset or missing. Run one GPU class per
process and stop any server holding the card first. Without `INK2_EXPERT_PROFILE` (the routing profile; `INK2_TEST_PROFILE` is passed on by the
tests that need one) no expert arenas are built and some tests (slot pools, warm slot cache, host cap) fail or skip; tests of Q8 experts, `req4`
and the llama.cpp oracle need the Q4_K_XL pack (`INK2_TEST_PACK=~/.kindi/pack`), the others the GSQ pack.

## Not covered

Not run on any card other than the Tesla P4 (sm_61); kernels use warp-synchronous code (84 sync shuffles/ballots; two with a partial mask) that has never run on
independent-thread-scheduling hardware (sm_70+) and has not been through Kindi's own warp-mask check (its script is not in the public tree). Not run on Python 3.6. Provenance and
licence notes: [dev/INKLING2P-PROVENANCE.md](dev/INKLING2P-PROVENANCE.md).

## AI assistance

Contributed by Alex <alex@dynovo.ai>. AI tools wrote most of the code, tests and docs, directed by the contributor: Claude Code (Claude Sonnet, Opus and Fable models) and, through the Oh-My-Pi agent harness, GLM-5.3, GLM-5.3-Flash, GLM-5.4, GLM-4.7-Flash, GPT-6 Luna, DeepSeek V4.1 and other hosted models (session logs name `hy4-flash-free`, `hungerg-free` and a router alias, `agent-default`, whose model was not recorded).
