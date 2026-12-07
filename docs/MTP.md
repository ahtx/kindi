# MTP: multi-token prediction

## What it is

An MTP head is a small extra layer that predicts the token after the next one. Kindi uses it to draft tokens.
The main model then checks all the drafted tokens in one pass. Kindi keeps the drafted tokens that equal the
main model's own tokens, and adds one token of its own.

The output is exactly the same as without MTP. MTP changes only the speed.

Kindi has one head: `kindi-mtp-2b-v1.npz` (61 MB), for Ternary-Bonsai-2-2B. It is our own work.

- Download: https://huggingface.co/ahtx/kindi-mtp-heads (the installer downloads it and checks its sha256).
- Base model: Ternary-Bonsai-2-2B by Prism ML (Apache-2.0).
- The head contains weights derived from Qwen3.5-2B by the Qwen team at Alibaba Cloud (Apache-2.0).
- The manifest is `kindi/mtp_heads.json`.

## The modes

| Mode | Setting | Drafts |
|---|---|---|
| A | `KINDI_SPEC=mtp`, `KINDI_MTP_HEAD=<file>` | The model's own head drafts k tokens (`KINDI_SPEC_K`). |
| B0 | `KINDI_SPEC=draft2b`, `KINDI_SPEC_PACK=<2B pack>` | The 2B model drafts k tokens for the 27B. |
| B2 | B0 and `KINDI_SPEC_DRAFT_HEAD=<file>` | The 2B does one step; then the 2B's head drafts the other k - 1 tokens. |
| auto | `KINDI_SPEC=auto` | Kindi selects the mode for each step (see below). |

For explicit mode A, `KINDI_SPEC_K` now defaults to **1**; the model drafter modes keep the
previous default of 4. An explicit `KINDI_SPEC_K` still wins. The depth run below is why: k=1
measured 1.12-1.13x at 512/24K and 1.01x at 8K, while the old k=4 default measured 0.66-0.89x.

## Which cards

MTP runs only on the tensor-core path: NVIDIA sm_80 and later, with `KINDI_TC=1`.

On cards before sm_80 (for example the Quadro K1200 and the GTX 1080), Kindi does not use MTP. On these cards, a pass over T tokens costs almost T single steps, so a
draft cannot save time. These are the measurements for T = 2, 3 and 4 tokens per pass (pass time / step time):

| Card | T = 2 | T = 3 | T = 4 | Mode A, predicted |
|---|---|---|---|---|
| Quadro K1200 (sm_50), 2B | 1.80 | 2.61 | 3.42 | 0.80x (k=1) |
| GTX 1080 (sm_61), 27B | 1.82 | 2.81 | 3.65 | 0.95x (k=1) |

## Measured speed

These measurements used greedy decoding, 128 tokens (2B: 512 tokens, the median of 3 runs), and the same text on
each card. The cells give tok/s in auto mode (the default). On the RTX 3080, the 27B now drafts with DSpine:
115.5 tok/s at 32K ([DSPINE.md](DSPINE.md)).

| Card | Model | 512 tokens of context | 8K | 24K |
|---|---|---|---|---|
| RTX 3060 | 27B (the 2B drafter) | 60.6 | 73.5 | 66.7 |
| RTX 3080 (190 W) | 2B (its own head up to 8K) | 409.0 | 395.5 | 349.0 |
| RTX 3060 | 2B (its own head up to 8K) | 350.7 | 340.3 | 287.0 |

The output of every mode was the same as without speculation.

## How auto mode selects

- A model with its own head (the 2B with `KINDI_MTP_HEAD`): the head, greedy requests only.
  - Up to 8K tokens of context (`KINDI_SPEC_MTP_K2_MAX`, default 8192): k=2.
  - Above that: no speculation.
- A model with the 2B drafter (the 27B): B0.
  - Below 1K tokens of context (`KINDI_SPEC_B0_K2_MAX`, default 1024): k=2.
  - At 1K and above: k=3.
  - Sampled requests use B0 with speculative sampling.
  - B2 is off (`KINDI_SPEC_B2_MAX`, default 0). Set it to a context length to use B2 below that length.
- Every other case: no speculation.

The speculation guard (`KINDI_SPEC_GUARD`, on by default) pauses speculation when it is slower than plain
decoding. It works from 32K tokens of context (`KINDI_SPEC_GUARD_FROM`, default 32768). Below 32K, its pauses cost
9-12% on the RTX 3060.

## How to turn it off

Set `KINDI_SPEC=0` to turn off all speculation. To keep the 2B drafter and stop only the head, set
`KINDI_SPEC=draft2b` and remove `KINDI_SPEC_DRAFT_HEAD`. On the 2B, remove `KINDI_MTP_HEAD`.

The installer turns on `KINDI_SPEC=auto` only on tensor-core profiles. For the 27B, auto needs only the 2B
drafter. For the 2B, the installer downloads the head file and checks its sha256. If that fails, it prints one
line, and the 2B runs without MTP.

## AMD / HIP (RDNA2, one card)

The tensor-core plans also run on HIP: `kindi/tc_hip.cu` is the same plan interface on the
dp4a instruction (`__builtin_amdgcn_sdot4`; RDNA2 has no `mma.sync`, `kindi/tc_hip.cu` was
written for exactly this). With `KINDI_TC=1` the products are int8 dp4a, not tensor cores.

The Bonsai 2.5 27B head is extracted from the checkpoint's `blk.64` NextN block:

```
python -m kindi.bonsai25_mtp Ternary-Bonsai-2-...-MTP-Q4_0.gguf ~/.kindi/<pack>/bonsai25-mtp.npz
```

The head records the sha256 of the file it was read from (`base_sha256`), so it is only
accepted by a pack converted from that same checkpoint. The 65-block checkpoints declare 65
layers in the manifest but ship `blk.64` as the head, so the engine plans `layers - 1`
layers (taken from the pack's tensors, not from a setting).

Measured on an RX 6700 XT (gfx1031, 12 GB, ROCm 10), greedy, same prompt, same tokens:

| model | configuration | decode | prefill |
|---|---|---:|---:|
| 27B | row 5-trit, no TC (best decode) | **41.1 tok/s** | 54 tok/s |
| 27B | lane 5-trit, `KINDI_G5L=1` (best prefill) | 35.6 tok/s | **474 tok/s** |
| 27B | TC dp4a plans, no head | 31.0 tok/s | 104 tok/s |
| 27B | TC dp4a + MTP, `KINDI_SPEC=mtp KINDI_SPEC_K=1` | **33.9 tok/s** | 104 tok/s |
| 27B | TC dp4a + MTP, k=2 / k=3 | 29.1 / 24.7 tok/s | 104 tok/s |
| 2B | row 5-trit | **268.7 tok/s** | 54 tok/s |
| 2B | TC dp4a, no head | 261.6 tok/s | 1168 tok/s |
| 2B | TC dp4a + MTP, k=1 | 221.0 tok/s | 1168 tok/s |

The MTP draft is exact: with `KINDI_FD=1` (which `KINDI_SPEC` sets) plain decoding and MTP
produce the same tokens, because the verify pass is bit-identical to a single-token pass.
Verified on the 27B: T = 1 .. 4 rows equal the sequential tokens, and `verify + commit(n)`
leaves `M`, `conv` and the K/V cache bit-identical to n plain steps.

Acceptance (greedy): 2B head 55% on chat text; 27B head 47-62% on chat text (a 54-token reply:
34 passes, 21 of 34 drafts accepted = 61.8%, 2.32 s plain against 2.01 s with k=1, the same text),
36% on a prose paragraph. Drafting pays only where a verify pass is cheap relative to a token: on RDNA2 the
27B's dp4a plan token is 31 ms and a T = 2 pass is 36.8 ms, so k=1 is +9%; k>=2 is slower.
The 2B's plan token is 3.8 ms and the head plus verify overhead exceeds one draft's worth, so
MTP is off by default there. `KINDI_SPEC=mtp` stays opt-in on this card (the installer enables
it only on sm_80+ NVIDIA profiles).

### Checked against llama.cpp's `draft-mtp` (PrismML-Eng/llama.cpp, branch `prism`)

`common/speculative.cpp` (`common_speculative_impl_draft_mtp`) and `src/models/qwen3next.cpp`
(`graph_mtp`) are the reference for the single-head qwen35 path. Point for point:

| reference | kindi |
|---|---|
| input `h_embd` = the target's `t_h_nextn` (the hidden **after `output_norm`**) | `tcb["XN"]` rows |
| pair `(h_p, x_{p+1})`, MTP position `p+1`; the head's own past rows are its context | same pair at position `p` (a uniform shift: RoPE only sees differences, and every head row shifts alike) |
| `concat([e_norm(embed), h_norm(h)])` | `X2 = [e_norm | h_norm]` |
| one decoder block: q (with the gate interleaved per head, `2*HD` row stride), k, v, q/k norms, RoPE, causal attention on the head's own KV, sigmoid gate, o | `m_gemv8`/`k_h8`, `m_rms`, `m_rope`, `m_attn` |
| dense FFN (`build_ffn` SILU) for a checkpoint without expert tensors | gate/up/silu/down |
| `nextn.shared_head_norm`, else `output_norm`; `nextn.shared_head_head`, else `output` | `out_norm` from `nextn.shared_head_norm`; the main output head (this checkpoint has neither `nextn.embed_tokens` nor `nextn.shared_head_head`) |
| the head keeps a full-context KV; `accept()` trims it to the accepted prefix | its own ring, rejected rows masked/overwritten; rows fed per accepted prefix |
| verify = one target batch of `[last, drafts...]`, logits per row | the T = k+1 plan (bit-identical to T = 1 here) |

The one place the reference is more generous is context: its head sees the whole sequence. On the
27B head this made no difference up to the window measured: top-1 draft accuracy 45.8% with a
64-position ring and 45.8% with 256 (48 greedy steps, prose). `KINDI_MTP_W` raises the ring (up to
`MTP_WMAX = 256`); the default stays at the npz's 64. The cost profile is also the reference's: a
draft costs one full-vocabulary projection (`shared_head_head`), which is why k >= 2 loses here
while llama.cpp's default `--spec-draft-n-max 3` pays on its own hardware.

### Depth and the stopping rule (measured, 27B, greedy, same 32 tokens)

| setting | decode |
|---|---:|
| plain (no head) | 31.2 tok/s |
| `KINDI_SPEC_K=1` | **33.7 tok/s** (+8%) |
| `KINDI_SPEC_K=2` | 29.2 tok/s |
| `KINDI_SPEC_K=2`, `KINDI_MTP_HEAD_MARGIN=1.0` | 32.5 tok/s |
| `KINDI_SPEC_K=3` | 24.7 tok/s |

`KINDI_MTP_HEAD_MARGIN` is llama.cpp's `--spec-draft-p-min` in the form this head can use. The
head's softmax is flat (top-1 probability 0.002-0.03 while its top-1 token is right 46-49% of the
time), so a probability threshold rejects almost every draft: `KINDI_MTP_PMIN=0.1`, which the
ROCm profile sets for the A3B drafter, would silently stop this head. The **top-2 logit margin**
ranks drafts well instead: 31% accepted below 0.25, 41% at 0.25-0.5, 53% at 0.75-1.0, 71% at
1.0-1.5, 85% at 1.5-2, 100% above 2 (160 drafts). It truncates deeper drafts only, because the
first draft's head call is already spent and even a 30% draft beats a plain step; at k=1 it is a
no-op, and k=1 stays the best depth on this card. The margin kernel (`m_top2`) is in
`kindi/mtp.py`; the default is 0 (off).

## The T-token verify GEMM on RDNA2 (measured Dec 2026, RX 6700 XT)

The chunk plan's 5-trit GEMM (`k_mm_g5q`) computes an `MM_BT` (128) token tile whatever the token
count is, which is 16x the dot products at 8 tokens and 32x when the chunk is built for 256. A
speculative verify therefore paid for 128 tokens per pass. `k_mm_g5q8/4/2` are the same arithmetic
on a 128-row x BT-token tile, BT chosen from the chunk capacity (`KINDI_MM_T8=0` restores the old
tile for an A/B). Every output is bit-identical: the group sums are int32 and the scale is applied
once per group, exactly as before. Verified with `t8_ab.py`, which SHA-256s the pass output over 72
arrays (8 chunk scratch + 64 K/V).

| pass | 128-token tile | BT tile | speedup |
|---|---|---|---|
| T=2 (K=1 verify) | 211.3 ms | **46.5 ms** | 4.55x |
| T=4 | 213.7 ms | 54.7 ms | 3.91x |
| T=8 (K=7 verify) | 213.9 ms | **72.5 ms** | 2.95x |

Three measured facts shaped the tile:

- **Occupancy.** `MQShared` is 38 KB, so one 256-thread block (8 warps) fits a CU. The BT tile needs
  21-25 KB, so two blocks share a CU (16 warps): 93.9 -> 76.4 ms at T=8.
- **Memory-level parallelism.** One group of loads in flight runs at 171 GB/s with this addressing;
  two at 237, **three at 338**, four at 337, eight at 311. The tile keeps three groups (3.5 KB each)
  in registers, which is what 46.5 ms at T=2 depends on.
- **Operand mapping.** lane = row, so one B word feeds all BT tokens (4 bytes per BT dots instead of
  16 bytes per 4), an 8x cut in shared-memory traffic; four warps own the 128 rows and four take the
  second half of the columns, and the two int32 halves are added before the scale.

Rejected on measurement, kept out of the tree:

- **Byte->5-trit LUT for the decode** (2 KB table replacing the division chain): exact, but each byte
  becomes a dependent LDS->LDS lookup and the tile got slower (T=2 46.0 -> 54.3 ms, T=8 72.6 -> 78.6).
- **2-bit weight repack (R67-T2).** 2 bits/weight is 4 trits per byte versus 5 today, so the pack
  grows from 5.6 to ~6.9 GB (+23%). The plain decode reads the same pack, so at the row kernel's
  measured 230 GB/s it would go from 24.3 to 30 ms/token, i.e. **41 -> 33 tok/s** on the most
  important number. Not worth it for a verify-only gain.
- **sdot8 without a repack.** `V_DOT8_I32_I4` is the only path with more MACs per cycle (measured
  24,586 vs 10,882 GMAC/s, 2.26x), but it needs int4 activations. Splitting an int8 activation across
  two nibble planes costs 3 sdot8 per 8 weights versus 2 sdot4, which measured out at 1.33x *slower*.
  So sdot8 is a precision trade (int4 activations), not a free win.

## K sweep on the current tree (measured Dec 2026, `tools/mtp_ksweep.py`)

24 greedy tokens of the same text, each depth checked against the plain hash (`60ebf830c5839e57`);
three runs, all token-exact, values reproducible to 0.1 tok/s:

| mode | tok/s | passes | drafted | accepted |
|---|---|---|---|---|
| plain | 31.2-31.3 | - | - | - |
| K=1 | 33.8-33.9 | 16 | 15 | 9 |
| **K=2** | **34.5-34.6** | 13 | 24 | 12 |
| K=3 | 29.4 | 13 | 36 | 12 |
| K=4 | 25.6 | 13 | 48 | 12 |

`accepted` is 12 at K=2 and still 12 at K=3 and K=4 while `drafted` grows 24 -> 36 -> 48: the head's
third and later drafts are never accepted on this model, so deeper verify passes are pure cost. **K=2
is the optimum (+10.6% over plain); K=7 is a regression.**

### Where the pass time goes (`mtp_split.py`)

| component | ms |
|---|---|
| plain step (TC plans) | 32.0 |
| verify pass T=2 | 37.0 |
| verify pass T=4 | 47.9 |
| verify pass T=8 | 70.8 |
| one draft (head layer 2.39 + shared LM head 1.63) | 4.27 |

The verify already amortises the weight read over tokens: `tc_mv<NW>` stages `TD_NB 8` tokens per
weight tile, so a verify pass costs 32 ms (weights) plus about 6 ms per extra token rather than a
full 32 ms per token. The chunk plan's T-token tile is not better here (T=2 46.5 ms, T=8 72.5 ms),
so routing the verify through it would not help.

The binding constraint is the **fixed cost of a verify pass**: 42 ms in the chunk plan and 36.8 ms
in the TC plan, against 24.3 ms for a plain row-decode step. Break-even for a 1.6-token pass needs
the pass to cost at most 1.6 x the plain step; both paths are 1.5x a plain step for one token. Until
a verify pass costs about 1.2x a plain step, MTP cannot beat the row decode (41 tok/s), only the TC
decode (31 tok/s) it currently runs against.

### The plan's node overhead (`tc_chain.py`, corrected)

Same pass measured three ways, all GPU-span (hip events, host enqueue excluded):

| | T=1 | T=2 | T=8 |
|---|---|---|---|
| real replay | 30.45 ms | 35.76 ms | 69.76 ms |
| same nodes back to back | 29.72 ms | 35.12 ms | 68.89 ms |
| isolated kernel times | 23.9 ms | 32.7 ms | 61.8 ms |

The HIP graph/native replay costs 0.7-0.9 ms (2.4%), so the replay machinery is not the problem.

An earlier reading of this data put the residual at ~9 us per node (6.6 ms, 22% of decode). **That was
wrong**: the per-launch floor measured directly (one tiny kernel launched 2000 times, GPU-span) is
**0.88 us**, not 9. 724 nodes therefore cost about **0.64 ms, 2% of the decode**, and the isolated-sum
column above is biased low by an unstable sync floor, not by real gaps. Fusing the small nodes would
recover well under a millisecond; the project is not worth its risk.

GPU-timestamped timeline (events between every node; the instrumentation inflates the span to 48.7 ms,
so only the shares are meaningful):

| kernel | calls | share |
|---|---|---|
| `k_tc_mv3_8` / `mv8` / `mv4` / `mv2` | 256 | 84.5% |
| `k_sgdn_deltan_T` | 48 | 7.6% |
| `k_rmsw_s_T`, `k_fd_q8_6`, `k_store_q8_T`, `k_fold_fwht_qT` | 64 | ~7% |
| everything else (norms, rope, q8row, argmax) | ~350 | <1% |

So the decode is ~85% GEMM at ~230 GB/s, and the one genuine outlier in the rest of the code is the GDN
delta-rule update: 48 calls at **77 us each**. `sgdn_deltan` runs one 128-thread block per value head with
the whole 128-column state in registers (128 VGPRs/thread), i.e. 48 blocks x 128 threads = 6144
independent threads, about 6% occupancy on 40 CUs; it moves 6 MB per call at 78 GB/s. Fixing it means
splitting the key dimension across two thread groups, which changes the reduction order, so it is a
token-exactness-tested change, not a free one.

### Full flow trace (`tools/flow_trace.py`, always available)

    python tools/flow_trace.py 1 3 8

For each pass: the real graph span (hip events) and host wall, then every distinct kernel launched 200x
back to back (throughput, no per-node sync) times its call count. Device = that sum; idle = span - device.

| T | nodes | span | device | idle | host outside GPU |
|---|---|---|---|---|---|
| 1 | 724 | 30.35 ms | 24.81 ms | 5.54 ms (18.2%) | 1.45 ms |
| 3 | 726 | 40.85 ms | 33.64 ms | 7.20 ms (17.6%) | 1.46 ms |
| 8 | 763 | 69.26 ms | 55.56 ms | 13.70 ms (19.8%) | 1.78 ms |

Device split at T=1: GEMM (tc_mv) 21.4 ms / 86.7%, norms+rope+fold 2.2 ms / 8.9%, GDN state 0.76 ms /
3.1%, quant+head+embed 0.33 ms / 1.3%. At T=8 the GEMM is 90.4% of device time.

So the decode is ~71% GEMM by wall time (86.7% of device), ~11% other kernels, and **18-20% idle**.
Three candidate explanations for the idle were each measured and rejected:

- **launch overhead.** 724 independent launches of a tiny kernel cost 0.88 us each, and the marginal
  fit t(K) = a*K + b gives a fixed part of 8-10 us for the big GEMM and ~0 (negative, i.e. under the
  resolution) for the small norms. 724 x 0.88 us = 0.64 ms, not 5.5.
- **wave quantisation.** 129 blocks on 40 CUs takes 99.99 us against 94.83 us for 120 blocks: the last
  partial wave overlaps the drain of the previous one, so quantisation is worth about 5%, not 18%.
- **the small nodes' boundaries.** Their fixed cost measures ~0, so fusing the ~470 small nodes would
  recover well under a millisecond.

What is left is the dependent-chain cost at the **GEMM boundaries**: 257 GEMM launches at roughly 20 us
of exposed store-visibility/stall each is 5.1 ms, which is the idle. A chain of dependent GEMMs cannot
overlap that away, so the remaining levers are the GEMM's own per-weight efficiency (measured ~22% behind
the row GEMV: 175 vs 230 GB/s) and the int8 dot width (`sdot8` needs int4 activations, a precision
trade), not launch plumbing.

The 256-thread `sgdn_deltan` (two 64-element key halves) was implemented and measured: 9.69 -> 8.87 us
per call, i.e. 0.04 ms of a 30.5 ms token, and it changes the float reduction order, so it was reverted.
An "outlier at 77 us" reading for that kernel came from event instrumentation and is wrong; its real cost
is 8.6-9.7 us.

### Two more measured-and-rejected exact attempts (TC GEMM inner loop)

- **`td_sum` vector reads.** The activation row for a token is warp-uniform, so its 15-17 scalar LDS
  reads were already broadcasts and the compiler had vectorised them; replacing them with 5 uint4 loads
  plus h-selects made the pass slower (K=2 34.5-34.7 -> 33.6-33.8 tok/s, hash unchanged) and it was
  reverted. The TC path's 175 vs the row kernel's 230 GB/s is therefore not the activation reads.
- **`sgdn_deltan` 256-thread split** (two 64-element key halves): token-exact, 9.69 -> 8.87 us per call,
  i.e. 0.04 ms of a 30.5 ms token. Reverted; not worth an arithmetic change.

### The two ceilings, with the arithmetic

Decode reads 5.6 GB per token. DRAM at 375 GB/s is 14.9 ms = 67 tok/s, but the kernel needs ~2.25
instructions per weight byte (1 LUT read + 1.25 `sdot4`) and a CU issues about 2 wave32
instructions/cycle, which caps this encoding at ~230 GB/s = 24.3 ms = 41 tok/s. Measured: row 41.1,
lane 35.6, TC 36.0. The row path is at the ceiling; 67 tok/s is not reachable with 5-trit + `sdot4`.

Prefill is MAC-bound (weights amortised over 256 tokens): 489 tok/s x 28 G weights = 3.4e12 dp4a/s
against a measured peak of 4.78e12, i.e. 71% of the int8 dot ceiling.

So both numbers are at hardware limits for this format. The measured ways past them:

| lever | gain | exact? |
|---|---|---|
| `sdot8` (`v_dot8_i32_i4`, 24.6 vs 10.9 TMAC/s) | 2.26x on the dot pipe | no: needs int4 activations |
| fp32 FMA co-issue with dp4a (measured independent units) | ~1.22x, rows split between the pipes | yes, but a rewrite |

Also worth stating plainly: enabling spec forces the TC plans, and TC decodes at 36.0 where the row
path does 41.1, so an MTP gain of +10% over TC never beats the best plain configuration (-12%). Closing
the TC gap to the row path is worth more to MTP than any deeper draft.

### The 2B regressions (measured Dec 2026)

Both were reproduced with the same tokens and checked against plain (hash `6c9d6ed0cffe9370`):

| config | tok/s | note |
|---|---|---|
| 2B plain, no TC | 269.6 | 3.67 ms/token |
| 2B plain, TC plans | 272.2 | TC is **not** a penalty on the 2B |
| 2B MTP K=1 | 232.1 | -15%; 38 passes for 64 tokens (1.68/pass) |
| 2B MTP K=2 | 194.0 | -29% |

All four are token-exact. The graph regression (236.8 vs 258.5) **does not reproduce**: eager 250.2 /
250.4 against graph 249.0 ms/token, and the replay's per-token refresh costs nothing (346 nodes, 37
dynamic, -0.016 ms). That item is closed.

Where the 2B MTP time goes (`b2_split.py`):

| component | ms |
|---|---|
| plain step | 3.82 |
| verify pass T=2 | 3.83 |
| verify pass T=3 | 4.20 |
| one draft (head layer 1.42 + shared LM head 0.73) | 2.43 |

For the 2B the **verify is nearly free** (T=2 costs what one plain step costs, because the weights are
read once), so the whole regression is the drafter: 2.43 ms at about 21-53 GB/s where 230 GB/s is
available. Break-even is draft < p x plain = 0.71 x 3.82 = 2.71 ms, and the draft is 2.43, so it is
marginal by construction - then ~1 ms of per-pass overhead turns it negative. Per-draft headroom:

| drafter part | now | at 230 GB/s | saving/draft |
|---|---|---|---|
| head layer (2B) | 1.42 ms | ~0.13 ms | 1.3 ms |
| shared LM head (2B) | 0.73 ms | ~0.17 ms | 0.56 ms |
| head layer (27B) | 2.39 ms | ~1.2 ms | 1.2 ms |

Removing that would put 2B MTP K=1 near 330-350 tok/s against plain 262 (+26-34%), and the 27B MTP
proportionally, with no precision change: it is the same "small GEMV runs at 20-50 GB/s" problem in the
drafter's per-token kernels (`k_h8` / `m_gemv8`), not the encoding.

### Reading the whole drafter: why MTP cannot get its speed

`kindi/mtp.py` runs, per draft token, one full head-layer pass plus the main model's output head, and
that path is structurally expensive:

1. **Redundant quantisation.** `_gemv` ran `k_q8row` on the *same* activation row once per matrix, so
   q/k/v quantised the same row three times and gate/up twice - three extra 4-block launches per draft
   whose only work was already done. Fixed: `_gemv3` quantises once and runs the three heads
   (`_layer` now calls it for q/k/v and gate/up). Measured 2B MTP K=1 232.1 -> 234.0-236.3 tok/s
   (+1%), 27B unchanged (34.6), both hashes exact.
2. **A blocking device-to-host sync per draft.** `_call` ends with `self.aout.get()[0]` (and another
   `self.marg.get()[0]` when a margin is set) because the next draft's `k_deq_emb4` takes the token id
   as a host scalar. Seven drafts means seven pipeline drains per pass; at T=1 nothing hides them.
3. **~20 latency-bound launches per draft.** The head layer at T=1 is 8 mats x (kq8 + k_h8) plus norms,
   rope, kvstore, attention, silu-mul and three adds. `k_q8row` for C=4096 is a 4-block grid; the
   attention is `(NH, 1)` = 16 blocks. Measured: the head layer is 1.42 ms on the 2B and 2.39 ms on the
   27B, while all eight of its GEMVs together are only ~0.24 ms - the launch-bound remainder dominates.
4. **Small-matrix GEMV efficiency.** At the drafter's shapes the products run at 21-53 GB/s (2B) and
   113 GB/s (27B) against 230 available.

Break-even for MTP is `draft < p x plain_step`: 2.71 ms against 2.43 ms on the 2B (marginal),
19 ms against 4.27 ms on the 27B (comfortable). The 2B loses because factor 3 and 4 together make the
draft cost 64% of a plain step while only ~71% of drafts survive.

### What the ROCm kernel packs offer (`C:\Rocm10\.kpack`)

The directory holds ROCm's prebuilt Tensile kernel packs, one per architecture (`blas_lib_gfx1031.kpack`,
45 MB, plus prim/fft/rand). They are AMD's own tuned GEMM kernels for this exact card, and rocBLAS uses
them instead of JIT. Measured through `rocblas-bench.exe` on this RX 6700 XT:

| datatype | shape | GFLOP/s |
|---|---|---|
| fp32 | 4096^3 | 11,753 (89% of the 13.2 TFLOPS peak) |
| fp16 | 4096^3 | 23,689 |
| int8 | 4096^3 | 28,090 |
| int8 | 5120 x 256 x 5120 | **40,023** |
| int8 | 17408 x 256 x 5120 | 17,053 |
| bf16 | any | falls back to the CPU reference (no gfx1031 kernels) |

(`rocblas-bench` needs single-dash `-m/-n/-k`; with `--m` it prints a reference-library line and then
errors, which reads like "int8 unsupported" but is only a parse failure.)

**Nothing here is usable as a speedup, and it settles the prefill question.** The 27B prefill at 489 tok/s
is 489 x 28 G weights x 2 = **27.4 TFLOP/s** of int8 work. AMD's tuned int8 GEMM gives 40 TFLOP/s on the
5120x256x5120 (down-projection) shape but only 17 TFLOP/s on the 17408x256x5120 (up/gate) shape, so the
library is 1.45x faster on one shape and 0.61x on the other - our blended 27.4 sits inside its own
shape-dependent range. And it could not be used anyway: rocBLAS int8 wants int8 weights, 8.4 GB against
our 5.6 GB 5-trit pack, which does not fit beside the KV cache; converting per pass would add 14 GB of
traffic per pass, far more than it saves. fp16 would need 56 GB.

So the prefill's 489 tok/s is at the practical int8 ceiling of this card, confirmed by AMD's own kernels.

### Infinity Cache on this card, and why the drafter cannot use it

Measured with stride-1 uint4 streams (one pass, cold, `l3_sweep.py`):

| working set | GB/s |
|---|---|
| 32 MB | 451 |
| 64 MB | **625** (L3-resident peak) |
| 96 MB | 187 (the cliff) |
| 128-256 MB | 338-359 |
| 1-4 GB | 373-376 (DRAM) |

The 96 MB Infinity Cache is worth 1.66x over DRAM inside 64 MB - a real advantage the RTX 3060 (3 MB
L2) and 3080 (5 MB) do not have. And it is not being used:

| workload | set | measured | ceiling | gap |
|---|---|---|---|---|
| 2B drafter, per draft | ~61 MB, fits L3 | 2.43 ms = 29 GB/s | 0.11 ms at 625 GB/s | 22x |
| 2B decode, per token | 410 MB | 3.82 ms = 107 GB/s | 1.09 ms at 376 | 3.5x |
| 27B decode, per token | 5.6 GB | 32 ms = 175 GB/s | 14.9 ms at 376 | 2.1x |

The drafter's weights fit entirely in L3, so its data movement should be nearly free; at 29 GB/s it is
not reaching even DRAM rate, which means the kernel is **latency-bound: too few concurrent requests**,
not bandwidth-bound. That also explains the CUDA comparison - a 3060 must fetch all 61 MB from DRAM on
every draft and still records 350 tok/s (the 3080 in docs/MTP.md: 409), so its advantage is request
concurrency and per-kernel latency, not cache.

Consequence for the next step: the drafter cannot be fixed by fusing adjacent launches (four of ~27
were merged, measured slower: K=1 234.9 -> 224.8, and the drafts changed so it was rejected). It needs
a kernel that issues the whole head layer's work with many independent loads in flight - i.e. batch
the layer over rows/warps so the L3 can actually be read at rate.

### The drafter was 95% host submission - fixed with one graph

Measured on the 2B: the head layer took **1.40 ms, of which 1.33 ms was host submission** (27 launches at
~49 us each) and 0.07 ms GPU work. That is why its 61 MB working set - which fits the 96 MB Infinity
Cache - was read at 29 GB/s: the GPU was never given the work. It also explains the CUDA comparison: the
same 27-launch chain costs a fraction of that under CUDA, so the drafter was never compute-bound on AMD.

Fix: the whole head layer is one HIP graph (`_layer_plan` + `_sp.Graph`, the machinery `headg` already
uses), replayed per draft on the default stream. Two things were needed to make it graphable:

- `m_rope` now takes theta from a device scalar (`const double* th`): `Plan.add` has no float64 argument
  type, and passing a float would change the rotation constants.
- the layer's two CuPy ops became kernels: `m_add` for the residual `cp.add` and `m_silumul` for the
  ElementwiseKernel, so every node is a raw launch.

The plan is rebuilt only when the window start changes (m_attn bakes it), i.e. once per sequence.

| | before | after |
|---|---|---|
| head layer, host submission | 1.33 ms | one graph launch |
| draft k=1 | 2.24 ms | **1.21 ms** |
| draft k=7 | 16.04 ms | 8.51 ms |
| 2B MTP K=1 | 234.9 tok/s | **243.8** |
| 27B MTP K=2 | 34.5 tok/s | **35.5** (+13% over plain 31.3) |
| 27B MTP K=3 | 29.4 tok/s | 30.7 |

Hashes unchanged (`6c9d6ed0cffe9370` 2B, `60ebf830c5839e57` 27B) and the pass/accept counts identical
(38/27, 13/12), so the drafts are bit-identical. full_test 9/9 PASS.

What is left on the 2B: with the draft at 1.21 ms, break-even (2.71 ms) is comfortably met, yet K=1 is
still 243.8 against plain 271.4, so ~1.4 ms of every pass is now overhead outside both the verify and the
draft - the two host round trips (`aout.get()` in `_call`, `argmaxes` in the verify) plus queue handling.
Removing one of them (a device-side embedding row gather so the draft loop needs no host token) is the
next measured target.

### The output head was tuned as if it were a small matvec

Exact MTP accounting on the 2B (`b2_account.py`): verify T=1 3.63 ms, verify T=2 4.07 ms, draft 1.22 ms,
plain step 3.67 ms, pass 5.79 ms at 1.45-1.68 tokens per pass. The head then measured **111.2 MB
(248320 rows x 448 B) at 182 GB/s with the width `tune` picks**:

| warps/block | grid | ms | GB/s |
|---|---|---|---|
| 2 (what tune picked) | 7760 | 0.611 | 182.0 |
| 4 | 3880 | 0.472 | 235.5 |
| 8 | 1940 | 0.458 | 239.8 |

The cause is the fixed rule: `rowpar = (R == s.D)` is false for the head, so it fell to the small-R default
`nw = 2` - but the head is the tallest product in the model (15520 row tiles), where 8 warps per block is
32% faster. Fixed in `tune`: when `not rowpar and R // 16 >= 4096`, use 8 warps per block. Only the warps
per block change, so the tiles, the splits and the bits are untouched.

| | before | after |
|---|---|---|
| 2B plain decode | 271.1 tok/s | **283.2** (+4.5%) |
| 2B MTP K=1 | 243.1 tok/s | **257.7** (+6.0%) |
| 27B plain decode | 31.3 tok/s | 31.6 |
| 27B MTP K=2 | 35.5 tok/s | **36.0** |
| 2B verify (full_test) | - | 287.2 tokens/s |

Hashes unchanged (`6c9d6ed0cffe9370`, `60ebf830c5839e57`) with identical pass/accept counts. full_test 9/9.

### The decode is not memory-bound: the byte LUT is 45% of it (measured)

The 5-trit row layout was blamed for years of "230 GB/s is the encoding's ceiling". It is not.
Measured on the 6700 XT (Dec 2026), scrolling the real 5.6 GB with each access pattern:

| pattern | GB/s |
|---|---|
| A contiguous 16 B | 374.9 |
| **B 28-byte rows (the TC row layout)** | **371.1-373.3** |
| C "lane tiles" (1299.8 GB/s) | **invalid: reads 22% of the buffer** |

C is not usable as evidence: `k_streamlane` (tools scratch `rdna_bw.py`) advances `m` by the whole grid
step, so it reads one tile in four, and only lanes 0-27 of each warp load at all:
1299.8 x (28/32) x (1/4) = 284 GB/s, below A and B. It must not be quoted as a ceiling.

Then, with tc_mv2's exact grid, block and divergent dwordx4/dwordx3 loads on the same 5.6 GB, and no
decode (pure load + XOR): **373.5 GB/s**, prefetch 2 groups ahead changes nothing, 3 and 7 dwords per
row are the same. So the layout, the half-warp divergence and the memory-level parallelism are all
fine; the kernel's 176 GB/s has to come from the decode block.

Stubbing the real kernel and timing the real 27B decode (24 greedy tokens, identical shapes/launches):

| variant | tok/s | note |
|---|---|---|
| full | 31.6 | hash 60ebf830c5839e57 |
| **no LUT (12 shifts + ors instead)** | **45.8** | +45%, hash changes (stub) |
| no LUT, no dots | 45.7 | the 17 `sdot4` per group cost nothing |
| no dots only | 31.6 | confirms it is the LUT, not the dots |
| restored | 31.6 | hash exact again |

The per-group ISA (136 `v_dot4c`, 136 `v_mov`, 78 `s_waitcnt`, 24 `ds_read_b128` + 20 `ds_read_b64`)
shows why: 12 `ds_read_b64` lookups, 12 waits and ~28 register moves per group, around only 17 dots.

Three fixes were tried and measured; none recovered it:

- **Two-group double-buffered decode** (decode g+1 while g dots): 31.6 -> 28.4 plain, 36.0 -> 33.3 K=2.
  Register pressure cost more than the overlap gained. Reverted.
- **1-token staging (`TD_NB 8 -> 1`, only valid at T=1)**: 31.6 -> **33.0** plain, hash exact. The 8 KB
  staging buffer was capping occupancy at 11 blocks/CU; the gain is real but small, so the LUT is not
  occupancy-limited either.
- **nw=4 for every non-row-parallel shape**: 27B 31.6 unchanged, 2B decode 265 -> 259, MTP 257.7 ->
  255.2. Not kept; only the very tall head (nw=8) has a measured end-to-end win.

**What did work: the 243-entry table lives in L1, not shared memory.** The ISA's `ds_read_b64` per
weight byte was the cost, and the table is only 1944 B, so it does not need to be in LDS at all. Moving
it to a module `__device__` constant (one `global_load_dwordx2`, L1-resident) and deleting the shared
copy and its build barrier:

| | before | after |
|---|---|---|
| 27B plain | 31.6 | **32.3** (+2.2%) |
| **27B MTP K=2** | 36.1 | **38.0** (+5.3%) |
| 2B plain | 283.2 | **291.8** (+3.0%) |
| 2B MTP K=1 | 257.7 | **262.7** (+1.9%) |

Then bounding the activation staging to the tokens the pass actually has (`ns = min(TD_NB, T - n0)`,
instead of running all 8 slots with 7 predicated off):

| | L1 table | + staging bounded |
|---|---|---|
| 27B plain | 32.3 | **33.2** |
| **27B MTP K=2** | 38.0 | **39.1** |
| 2B plain | 291.8 | **292.5** |
| 2B MTP K=1 | 262.7 | **266.3** |

Both hashes unchanged (`6c9d6ed0cffe9370`, `60ebf830c5839e57`) and the pass/accept counts identical
(38/27 and 13/24/12), so the results are bit-identical; full_test 9/9. The gain is larger at T=3
because the LDS port there also carries 3x the activation reads. **MTP K=2 at 39.1 now beats the best
plain configuration (row path 36.4) by 7.4%**, which closes the "MTP never beats plain" gap.
The 2B "verify (llama.cpp)" figure moves 242-281 tok/s between identical runs on this machine, so it is
not usable as a 1%-level signal.

### The dot instructions gfx1031 actually has: udot4 is 1.52x sdot4 and exact

Every dot builtin was compiled for gfx1031 and measured with 8 live accumulator chains
(320 blocks x 256, 20k iterations), so availability and rate are both facts, not guesses:

| builtin | instruction | G inst/s | MACs/inst | T MAC/s | usable exactly? |
|---|---|---|---|---|---|
| sdot4 (before) | `v_dot4c_i32_i8` | 1947 | 4 | 7.8 | yes, baseline |
| **udot4** | `v_dot4_u32_u8` | **2974** | 4 | **11.9** | **yes: +128 activation bias + digit-sum correction** |
| sdot8 | `v_dot8_i32_i4` | 2978 | 8 | 23.8 | no: needs int4 activations |
| udot8 | `v_dot8_i32_u4` | 2992 | 8 | 23.9 | no: same |
| sdot2 | `v_dot2_i32_i16` | - | 2 | - | slower than dot4 |
| fdot2 | `v_dot2_f32_f16` | - | 2 | - | needs fp16 weights (9x bytes) |
| sudot4 / sudot8 | - | - | - | - | **not present on gfx1031** (`dot8-insts`) |

The unsigned variant is a different, faster instruction on RDNA2, and it is exact: with the
activations XORed by `0x80` (signed -> biased unsigned) and digits 0..2,
`sum d (x + 128) = sum d x + 128 sum d`, so subtracting `128 D` per row-group (D = the row's digit
sum, carried in the LUT's spare byte 5) reproduces the identical integer. Implementation:
`td_digits/td_stage/td_sum/td_rows/tc_mv/tc_mv3` templated on `BIAS`, new `k_tc_mv{2,4,8}u` and
`k_tc_mv3_{2,4,8}u`, used for T >= 2 only (at T = 1 the correction costs more than the dots save:
33.2 vs 43.2 tok/s measured). The ISA confirms 816 `v_dot4_u32_u8` in the built module.

Two measured consequences, both new:

- **T = 1 got 30% faster from the decode restructure, with sdot4 unchanged**: 33.2 -> **43.2**
  tok/s, same hash. The GEMM device time fell 15.6 -> 9.6 ms per token (`flow_trace`), because the
  rewrite let the compiler schedule the 12 L1 lookups around the dots instead of in front of them.
- **The K optimum moved**: plain 43.2 > K=2 42.0 > K=1 38.2 > K=3 37.4. MTP is now ~3% *behind*
  plain, because the verify's 3x dots are the cost and the decode it used to amortise is gone.
- **A HIP graph does not touch the idle**: `KINDI_HIP_GRAPH=1` gives exactly 43.2, so the 8.1 ms of
  boundary (11.2 us x 724 nodes) is GPU-side drain, not host submission.

### wave64 buys nothing, and 2-bit is now arithmetically dead

`gfx1031` is 4x SIMD32 per CU with wave32 native. Compiling the same kernels with
`-mwavefrontsize64` and measuring 8 independent `v_dot4` chains and an 8-lookup+8-dot loop:

| build | dot chains | L1 lookup + dots |
|---|---|---|
| wave32 | 2071.3 G lane-inst/s | 815.5 G/s |
| wave64 | 2052.4 G lane-inst/s | 806.0 G/s |

Wave64 is one pass per 2 cycles over the same 32-wide SIMD, not two issues, so there is no dual-issue
gain to harvest (and the kernel is at ~9% of issue capacity anyway).

A 2-bit repack is 128 weights = 32 B of digits + 2 B scale = 34 B/row against today's 28, i.e. +21.6%
(5.57 -> 6.77 GB), and its SWAR unpack costs ~7 ALU per 4 weights against one L1 load today. The
measured decode-free ceiling at 28 B is 45.8 tok/s, so a *free* 2-bit unpack tops out at
45.8 x 28/34 = **37.7 tok/s** - below the 39.1 the 5-trit path now reaches. Not worth building.

`sdot8` is real on gfx1031 (`v_dot8_i32_i4`, emitted by the compiler) and issues 1.43x faster than
`v_dot4` for 2.86x the MACs (23.6 vs 8.3 T MAC/s, 8 independent accumulators). It still cannot help:
at T=1 the dots are free (see the stub above), and for exact int8 activations the hi/lo nibble split
needs 2 `sdot8` per 8 weights, cancelling the rate (measured earlier at 1.33x slower with 3).

So the next real step is a **decode-free pack**: either 4 trits/byte (base 81, +14% bytes, one u32 LUT
entry per dot and no fifth-digit assembly) or 2 bits/weight (shift/mask, +14-23% bytes). The measured
ceiling for "no decode at all" is 45.8 tok/s, so that is what a format change is playing for.

### The epilogue fusion: completed, bit-identical, and still not worth it

The earlier XQ mismatch is solved, and the answer was not an index bug. `k_rmsfold_qT` takes tcf.cu's
**fallback** path (`d_k_rmsfold` + `tcq_chunk`), whose quantiser writes the **5-column order** (word e < 24
holds columns 5e..5e+3), while `ff_rmsfold` ends in `ff_q8_row`, which groups 4-column quads. Reconstructing
`qi` from the identical `XO`/`XS` and asking which columns each word holds made it explicit: in the separate
launch word 4 holds columns 20..23, in the fused one word 4 holds 16..19. Putting `tcq_chunk` in the fused
epilogue (after `ff_rmsfold` with its q8 skipped, `rq=1`) makes **every** output identical: Y, XQ, XS, XA, XN,
XO and xw, at T=1 and at T=3, with `add=0` and `add=1`.

Wired as: the GEMM's last `chunks x tokens` blocks run the norm, fold and quantise after an atomic completion
counter (the `k_g5r*s` idiom), each doing one (token, chunk) so the work stays parallel. Measured:

| T=1 plan | before | fused |
|---|---|---|
| nodes | 724 | **596** |
| norms/rope/fold ops | 305 | 177 |
| device | 13.28 ms | 12.22 |
| **idle** | 9.64 ms | **9.44** |
| idle per boundary | 11.2 us | 15.8 |
| plain decode | 43.1 | 43.3 |

The 128 saved launches did not remove the idle: the boundary cost rose from 11.2 to 15.8 us because the
epilogue's own drain replaced the launch it saved. At T=3 it is a clear loss (41.0 against 42.2 tok/s: 15
chunk-token tails cost more than one 11 us boundary), and three repeats produced one **wrong hash** from a
stale read between the writing and the reading blocks. The wiring was therefore reverted; the kernel
(`k_tc_mv16p/up`, `tcq_chunk` path, completion counter) and the `rq` flag stay in the tree, inert.

What this closes: the 8.1 ms of idle is the drain of each kernel's last waves, not launch overhead, and it
cannot be removed by folding a producer into its consumer at these node sizes. The remaining lever there is
fewer, larger kernels (a fused attention/norm block), not fusion of adjacent 8-20 us stages.

### T13 codec: validated on real weights

`tools/t13_codec.py` implements and checks the codec this port would use for an int4/dot8 profile:
128 ternary weights as **16 x 13-bit codes** (`3^8 = 6561 < 8192`) plus the fp16 scale = 26 + 2 = **the same 28-byte
row** as the 5-trit layout, so the weight stream does not grow. It packs from the engine's own row layout,
decodes each code through an 8192-entry LUT held in shared memory, and compares the digits:

```
blk.0.ffn_down.weight: 5120 rows x 136 groups = 696320 row-groups, 19.5 MB
round-trip over 20000 row-groups: EXACT
pack13 over the whole tensor: 0.26 ms (one-time, at load)
```

Together with the decode benchmark (14.92 ms / **328 GB/s** for T13 with the LUT in shared memory, against
18.39 ms / 266 GB/s for T5 with its 1.9 KB LUT in L1; the L1 variant of T13 was 78 GB/s), the storage and the
decoder are settled. What remains for `KINDI_TC_I4=1` is the kernel itself: an int4 activation quantiser in
the dot8 nibble order, the `v_dot8_i32_i4` inner loop over the T13 codes, and the plan wiring — and it changes
the numerical contract (15 activation levels instead of 127), so it must be measured for token agreement
against the exact path before it is anything but a flag.

### int4 activations: the quality cost, measured before any kernel work

`KINDI_TC_I4=1` sets a device flag that makes the quantisers the plans actually use (`tcq_chunk` in the fused
norms, and `ff_q8_row`; the standalone `k_tc_q8` is not in the 27B decode plan at all) quantise to 15 levels
with `amax/7`. The integers are then exactly what a `v_dot8` kernel would consume, so this measures the
profile's quality with none of its speed:

| | tok/s | hash | agreement |
|---|---|---|---|
| exact q8 | 43.11 | 2422d0d66f5151f7 | — |
| int4 | 43.10 | 5296cb0603564d40 | **15/48, first divergence at token 14** |

So the 2x dot pipe costs the continuation after 14 tokens and keeps 31% of it. That is a model-quality
decision, not a performance one, and it is why the int4 profile stays behind a flag: the exact profile and
its hashes are untouched by default. Anyone who wants the speed can have the numbers above and choose.

### Why MTP K=2 loses to plain on the 27B, measured

Direct accounting on the real engine (K=2, the shipped verify depth):

| | ms |
|---|---|
| verify T=1 (= a plain step) | 23.17 |
| verify T=2 | 32.58 (+9.4) |
| verify T=3 | 35.79 (+3.2) |
| draft, one token | 2.41 |
| pass (verify 35.8 + 2 drafts 4.8 + 0.8 residual) | **39.1 at 1.60 tokens/pass** |
| per emitted token | 24.4 against plain 23.17 (43.2 tok/s) |

Break-even needs the pass below `1.60 x 23.17 = 37.1 ms`; it is 39.1, so MTP is 5% short. The split says
where the 2 ms must come from:

- The verify's dots scale with T (3x) while the weight read does not, so its first token costs a whole plain
  step and the next two only 12.6 ms together. Nothing exact can shrink that: it is the udot4 pipe.
- The drafts cost 4.8 ms because the 27B head reads its 425 MB at **176 GB/s** (2.41 ms). At the measured
  375 GB/s ceiling the same read is 1.13 ms, i.e. **2.4 ms/pass**, which would put the pass at ~36.7 ms and
  MTP at ~43.6 tok/s, just above plain.

So on this card the MTP break-even is a drafter-bandwidth problem, not a verify-arithmetic one: the drafter
is at 47% of the achievable stream rate while everything else in the pass is at its measured limit.

### Correction: the drafter is at 82% of the bandwidth ceiling, and a free drafter still only ties plain

The "176 GB/s" figure above compared the whole draft (2.41 ms) with the 425 MB it reads, which credits every
other kernel's time to bandwidth. Measured per kernel instead:

| | ms | rate |
|---|---|---|
| `m_gemv8` over all drafter tensors, cold (a full 425 MB pass) | **1.38** | **307 GB/s** |
| the same, per tensor with the tensor hot in the 96 MB Infinity Cache | 0.73 | 584 GB/s |
| whole draft | 2.36 | - |

So the GEMMs are at 82% of the 375 GB/s ceiling, and the remaining ~1.0 ms of a draft is the shared LM head
(~0.3) plus attention, norms, rope, kv-store, top-2 and the graph's node boundaries (~0.7). Recovering the
GEMMs to the ceiling is worth 0.25 ms/draft, not 2.4.

The arithmetic that this closes: a K=2 pass is verify 35.8 + 2 drafts + 0.8 residual. **Even with a free
drafter the pass would be 36.6 ms against the 37.1 ms break-even** - MTP K=2 could at best tie plain on this
card. The binding constraint is the verify (35.8 ms for 3 tokens against 23.2 for one), whose 10.2 ms of idle
is the per-kernel drain and whose extra tokens cost the exact `udot4` pipe. So MTP K=2 is closed for exact
arithmetic on the 27B; the only lever left there is int4 activations, measured at 15/48 agreement.

`m_gemv8` now unrolls its column loop by two (draft 2.41 -> 2.36 ms, K=2 42.0 -> 42.2, hashes and 13/24/12
unchanged) - the 2% that was left in it.
p = "README.md"
s = open(p, encoding="utf-8").read()
old = """- **`udot4` (`v_dot4_u32_u8`) runs every T>=2 product.** On RDNA2 it is a different and faster instruction
  than the signed `v_dot4c_i32_i8`: 2974 against 1947 G inst/s, 11.9 T MAC/s. It stays exact: the activations
  are XORed with `0x80` and the row's digit sum, carried in the table's spare byte, replaces the bias, so the
  integer result is identical."""
new = """- **`udot4` is faster per instruction but was a net loss, and is opt-in.** On RDNA2 `v_dot4_u32_u8` is a
  different instruction from the signed `v_dot4c_i32_i8` (2974 against 1947 G inst/s), and it can be kept
  exact with a +128 activation bias and the row's digit sum. But the digit-sum extraction and the XOR
  staging cost about 5 ms per pass, more than the dots they speed up: MTP K=2 measured 42.2 with it and
  **51.6** without. It stays behind `KINDI_TC_UDOT4=1` for the record."""
assert s.count(old) == 1
s = s.replace(old, new, 1)
open(p, "w", encoding="utf-8", newline="\n").write(s)

@'

### The udot4 bias path was a regression, not a win

`udot4` is 1.52x the signed dot's instruction rate, and the +128 activation bias with the digit-sum correction
keeps it exact. It also costs a **fixed ~4.9 ms per pass**: 12 digit-sum extractions per group per half, a
shuffle, and the XOR applied to every staged activation word. flow_trace showed it before the A/B did: the
GEMM device time is 10.08 / 17.59 / 20.23 ms for T=1/2/3, i.e. a marginal token of 2.64 ms plus a constant
4.9 ms that only appears on the T>=2 path.

| | udot4 for T>=2 | sdot4 everywhere |
|---|---|---|
| 27B plain | 43.0 | 43.1 |
| 27B MTP K=1 | 38.2 | **48.7** |
| **27B MTP K=2** | 42.2 | **51.6** |
| 27B MTP K=3 | 37.4 | 43.7 |
| 2B MTP K=1 | 268.6 | **279.4** |

`udot4` is now opt-in (`KINDI_TC_UDOT4=1`). The lesson is the one this project keeps repeating: the
instruction rate was measured correctly and still did not survive contact with the kernel - the extra work
that exactness demanded outweighed it. **MTP K=2 at 51.6 is now the fastest 27B configuration, +20% over
plain**, with the hash and the 13/24/12 counts unchanged.

### 2B MTP K=1: the remaining gap is 0.35 ms of host residual, spread thin

With the current tree the 2B accounting is: verify T=2 **3.20 ms** (only +0.18 over T=1), draft **0.91 ms**
(the head is 61 MB, so it stays in the 96 MB Infinity Cache across passes), pass **4.80 ms** at 1.45
tokens/pass, plain **3.07**. Break-even is `1.45 x 3.07 = 4.45`, so the gap is **0.35 ms**. Where it lives:

| per pass | ms |
|---|---|
| verify T=2 | 3.20 (of which the plan is 2.881 and the argmax ~0.32) |
| draft | 0.91 |
| commit graph (KV/GDN state) | 0.105 |
| AOUT read | 0.081 |
| bookkeeping (history, accept loop, flush) | ~0.4 |

No single item is the 0.35 ms; it is spread across four host-side steps, and each is already a graph
launch or a single int read. Note also that a 24-token cold run reads 279 tok/s where the warmed loop reads
303 - the first pass pays for plans the 61 MB drafter then keeps in the Infinity Cache - so the fair
steady-state comparison is 303 against 326, i.e. 7% behind, not 14%.

### The 2B residual is GPU waits, not host round trips

cProfile over 16 MTP K=1 steps (69 ms total): **51 ms is `copy_to_host`** (42 calls, 2.6 per step) and that
call blocks until the GPU has finished - it is a wait, not a copy. Everything else Python does in a step
(replay dispatch, plan set, history, accept loop) totals ~4 ms, and the copy itself is microseconds. So the
0.69 ms/pass residual outside verify and draft is the tail of the GPU work (the verify's argmax, the draft's
last kernels, the 0.105 ms commit), and removing the AOUT read would not recover the 0.35 ms that MTP K=1 is
short. The 2B gap is structural in the same way as the idle: it is GPU time at the end of each dependent
chain.

### 4-byte table: measured, slower, reverted

The exact path's 12 lookups per group read 8-byte entries, of which only the low 4 are used (the fifth trit
and the digit sum are extra). Halving the entry and deriving the fifth trit arithmetically -
`d4 = (c >= 81) + (c >= 162)` - was measured on the full model:

| | 8-byte entries | 4-byte + arithmetic d4 |
|---|---|---|
| 27B plain | **43.1** | 39.2 |
| 27B MTP K=2 | **51.5** | 46.2 |

Both exact (hash unchanged). The narrower load does not pay for the two compares and the extra dependency
per byte: the lookups are latency-bound, not L1-bandwidth-bound. That closes the decode-gap experiments -
L1 instead of LDS (+2.5%), 4-byte entries (-9%), two-group prefetch (-3%), double-buffered decode (-10%) -
so the 43.1 against the 45.8 stub ceiling is the cost of any 5-trit decode, and the stub was never a
reachable target.

### The T=1 one-token variant is no longer worth building

With the table still in shared memory, staging one token instead of eight measured +4.4% (31.6 -> 33.0).
Re-measured now that the table lives in L1:

| | plain |
|---|---|
| TD_NB=8 (shipped) | 43.0 |
| TD_NB=1 (one token staged) | **43.4** |

+0.9%, inside the run-to-run spread. The occupancy the smaller staging buffer bought is no longer the
limit - the decode is bound by the L1 lookups, not by shared memory or registers. A separate T=1 kernel
family (a template refactor of TDS/td_stage/td_rows/tc_mv plus three entry points) is therefore not
justified for 0.4 tok/s of noise, and was not landed. This closes the decode items: with L1-instead-of-LDS
(+2.5%, kept), 4-byte entries (-9%), two-group prefetch (-3%), double-buffered decode (-10%) and the
one-token variant (+0.9%) all measured, the exact 5-trit decode is at 43.1 and the 45.8 stub ceiling is not
reachable by any of them.

### T13/int4 dot8 GEMM: built, numerically verified, and slower than exact

The kernels are in `tc_hip.cu`: `k_tc_pack13` (in-place 28 B row -> 16 x 13-bit codes + the unchanged
scale), `k_td_lut13` (8192-entry decoder), `k_tc_q8_i4n` (nibble activations, 8 consecutive columns per
word) and `k_tc_mv_i4_{2,4,8}` (`sdot8` over the codes, LUT in 32 KB of shared memory).

Correctness: on `blk.0.ffn_down` (5120 x 17408), four rows match a Python decode of the 13-bit codes and
the nibble activations to within 2e-3 (`reference check on 4 rows: OK`).

Speed, same tensor, T=1, nw=4:

| | ms | GB/s |
|---|---|---|
| exact `sdot4` | 0.106 | 183.8 |
| int4 `sdot8` | 0.268 | **72.7** |

So the dot pipe halves and the kernel still loses 2.5x, because the 32 KB table has to be filled into
shared memory in every block (64 iterations per thread at 128 threads) and is then read with random 4-byte
accesses - the bank/latency problem the L1 table solved for the exact path. The 328 GB/s in the earlier
microbenchmark came from one thread per row with 256-thread blocks, which the real 2-threads-per-row
layout does not reproduce.

What it would take to make it competitive: split the 13-bit code as `lo + 81 * hi` and use two 81-entry
tables (324 B each, L1-resident, conflict-free) - two lookups and a shift instead of one big lookup - and
re-measure. Until that wins, the int4 path is not wired into any plan, and the default stays exact.

Note for the wiring that would follow: the decode plan's activations come from the fused norms
(`tcq_chunk`), not from `k_tc_q8`, so an int4 profile also needs a nibble-order variant of that quantiser
in `tcf.cu`; `k_tc_q8_i4n` alone only serves the standalone path.

### The int4 path loses where it was supposed to win

Splitting the 13-bit code as `lo + 81*hi` with two 81-entry nibble tables (324 B, L1-resident, no shared
fill) replaced the 32 KB table and took the dot8 kernel from 0.268 to 0.146 ms at T=1. The comparison on
`blk.0.ffn_down`, same tensor, same nw=4:

| | T=1 | T=3 |
|---|---|---|
| exact `sdot4` | 0.106 ms (183.9 GB/s) | 0.147 ms (132.9) |
| int4 `sdot8` | 0.146 ms (133.2) | 0.166 ms (117.4) |

The dots behave exactly as predicted: going from one token to three adds 0.041 ms on the exact kernel and
only 0.020 on the int4 one, because `sdot8` halves that part. But the int4 **decode** costs about 0.040 ms
more per tensor - the 13-bit funnel plus `% 81` / `/ 81` plus two lookups per code - which is more than the
halved dots save. So the int4 path is 38% slower at T=1 and 13% slower at T=3: it loses at the depth where
it was supposed to win.

That closes T13/int4 on measurement rather than projection: exact dot8 is impossible on this chip, and the
int4 version is both slower than exact and 15/48 in token agreement. The kernels stay in the tree behind
`KINDI_TC_I4` (never wired into a plan), and the default stays exact.

### The attention chain: what can fuse and what cannot

The 27B plan emits eight kernels per attention layer (16 layers, 128 of the 724 nodes): `k_rmsw_T`,
`k_rmsw_s_T`, `k_rope2_T`, `k_store_q8_T`, `k_q8row_T`, `k_fd_q8_6`, `k_fd_comb`, `k_fold_fwht_qT`.
They cannot all become one launch: `k_fd_comb` merges parts that `k_fd_q8_6`'s blocks wrote, so the
combine needs a grid-wide dependency - the same wall the resid-epilogue fusion hit. That part of the
proposal is not achievable without a cooperative launch.

The prefix, however, is already fused **in the engine**: `k_att_pro` (kindi.cu:2514) does
q-head norm + k-head norm + rope + the K/V store in one launch, grid `NH + NHKV`, block 256, with the
same arithmetic as the three kernels the TC plan emits. It cannot be reused verbatim because it writes
the K/V cache as **fp16** (`unsigned short`), while the TC path stores **q8 with per-block scales**
(`k_store_q8_T`) - a different cache format and therefore different numerics.

So the concrete fusion that is both possible and exact is a `k_att_pro8`: the same prologue but ending in
`k_store_q8_T`'s q8 write. That replaces `k_rmsw_T` + `k_rmsw_s_T` + `k_rope2_T` + `k_store_q8_T`
(4 nodes) with 1 per layer - 48 fewer boundaries, about **0.54 ms** of the 8-10 ms drain (2.5% of the
T=1 pass) - and it does not touch the full-row dependency that defeated the epilogue fusion, because each
head's norm and rope are 256 values inside one block.

### The attention prologue fusion is exact and slower

`k_att_pro8` was built: `k_att_pro`'s q/k norm + rope prologue ending in `q8_block`'s exact q8 store for Q, K
and V, one block per head, replacing `k_rmsw_T` + `k_rmsw_s_T` + `k_rope2_T` + `k_store_q8_T` + `k_q8row_T`
(five nodes -> one per attention layer, 64 fewer boundaries, about 0.7 ms of the drain). It is bit-exact -
hash `60ebf830c5839e57` and 13/24/12 unchanged - and slower:

| | five kernels | fused |
|---|---|---|
| 27B plain | 43.1 | 42.8 |
| 27B MTP K=2 | 50.4-51.6 | 50.8 |

The reason is the same phenomenon as the resid-epilogue attempt from the other side: the separate kernels
are *wider* than the fusion can be. `k_store_q8_T` runs 2 blocks of 1024 threads over the whole K/V row and
`k_q8row_T` 6 blocks of 1024 over Q, while the fused prologue has one 256-thread block per head doing five
phases in sequence. Trading four 11 us boundaries for a 4x narrower store costs more than it saves. Reverted;
the kernel and its wiring are gone from the tree.
