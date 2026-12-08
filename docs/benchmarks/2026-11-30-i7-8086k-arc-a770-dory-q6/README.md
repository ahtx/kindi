# Dory Q6_K `ffn_down` on the Arc A770 (2026-11-30)

Status: **measured device path, not a Dory support claim.** The released Q5_K_M file's 18 Q6_K
`ffn_down` matrices now stay in their GGUF blocks on the A770 and run in a dequantizing OpenCL
GEMV. The k=1 golden gate remains **3/4** (p1/p3/p4 exact; p2's pre-existing rank-2 near-tie), and
the five-id prompt plus one greedy token falls from 61.6 s on the host to 2.0 s at loops=1 and from
163.1 s to 4.6 s at loops=4.

The timings and gate on this page are the 2026-11-30 pre-shared-session measurements. The
2026-12-04 shared-context/queue refactor was not benchmarked; the kernel math and gate are unchanged.

## What changed

`kindi/intel_q6k.py` adds the 210-byte Q6_K block layout to the Q5_K kernel family:

- 128 low-nibble bytes, 64 two-bit high-part bytes, 16 signed 8-bit scales, one fp16 block scale;
- one work-group per `(row, token)`, one lane per one of the 256 values;
- the low nibble comes from the low or high half of the 64-byte `ql` slice, the two high bits from
  bits `0/2/4/6` of `qh`, and the scale from the corresponding 16-value group;
- a compensated float sum per lane, because the near-ties in the Dory goldens are decided by a few
  1e-5 nats after 72 layers. The accepted configuration keeps compensation; p1/p3/p4 are exact.

`Q5KMatVec` exposes its block size, kernel name and source as class attributes, and owns the OpenCL
session; `Q6KMatVec` compiles its own program and kernel on that same context and command queue
instead of opening a second device session, while reusing the upload, launch and error paths.

`tools/dory_reference.py --device Arc` uploads 252 Q5_K matrices plus the 18 Q6_K `ffn_down`
matrices: **270 tensors, 2,176.5 MiB, 7.6 s upload**. Only the 18 `ffn_down` tensor roles are routed;
the 18 Q6_K attention-V matrices stay on the host and are not part of this measured gate. The Q6_K
kernel itself is checked against the repo's decoder by `tests/test_intel_q6k.py`; the BF16
embeddings/head and nGPT arithmetic remain host-side.

## Measured, same prompt and emulation

Command (the released file, sha256 `96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0`):

```bat
python tools/dory_reference.py --model dory-q5_k_m.gguf --ids 1784,8961,1307,5498,1395 ^
  --n-new 1 --device Arc --emulate all
```

| loops | host step | Q5-only device (2026-11-29) | Q5+Q6 device | vs host |
|---:|---:|---:|---:|---:|
| 1 | 61.6 s | 8.6 s | **2.0 s** | **30.8x** |
| 4 (file default) | 163.1 s | 18.6 s | **4.6 s** | **35.5x** |

The host and device rows use the same five prompt ids and one greedy step. Both device rows produce
first token **6993** (`' Paris'`) and top-5 `[6993, 2549, 1957, 1603, 1605]`, the same as the current
host path; the old Q5-only page's 1395/top-5 was captured before the flash-emulation correction.
Peak RSS is 4,617 MiB device / 4,543 MiB host. The gate reports 13.8 s `model loaded`, which includes
device setup and upload; the timing rows report 8.2 s load and 7.3 s upload separately. Those are
different runs, not additive phases of one run.

## Golden gate

`python tools/dory_reference.py --model dory-q5_k_m.gguf --goldens
docs/benchmarks/dory-d0/goldens/goldens.json --k 1 --device Arc --emulate all`

| prompt | Q5+Q6 Arc | previous Q5-only Arc | first miss |
|---|---|---|---|
| The capital of France is | **32/32** | 32/32 | - |
| Once upon a time, there was a | 4/32 | 4/32 | token 4, `11525 ' village'` vs `8256 ' town'`, rank 2, 0.1082 behind |
| def fibonacci(n): | **32/32** | 32/32 | - |
| The sky appears blue because | **32/32** | 32/32 | - |

**3/4**, the same gate result as Q5-only. The near-tie gap on p2 moved from 0.0247 to 0.1082, but
the golden token remains rank 2 and no exact row changed. The gate is not closed: p2 at k=1 and the
k=2 exactness row still need the remaining Q5_K/Q6_K integer-dot, RoPE-trigram and L2-order work.

## Tests

```sh
python -m pytest -q tests/test_intel_q5k.py tests/test_intel_q6k.py tests/test_dory_reference.py
```

**73 passed**. `tests/test_intel_q6k.py` compares the Arc kernel against the repo's verified Q6_K
decoder at three shapes, checks a full row sum, refuses shapes the blocks cannot fill, and covers
subnormal/negative fp16 scales. `tests/test_dory_reference.py` pins the device seam and the policy
that Q6 V stays on the host.

## Limits

- **Q6 `ffn_down` only.** Q6 V has a tested kernel but is deliberately not uploaded. The
  2026-12-04 follow-up measured the opt-in `--device-q6v`: p2's gap narrowed from 0.1082 to
  0.0128 but p3 stopped matching at token 8, so the k=1 gate fell from 3/4 to 2/4 and host V
  remains the default. See
  [`../2026-12-04-i7-8086k-arc-a770-dory-p2-q6v/`](../2026-12-04-i7-8086k-arc-a770-dory-p2-q6v/).
- **Not a support claim.** The Dory engine, pack, server and 4/4 gate do not exist; this is the
  reference tool's device path.
- **No KV cache.** Every forward re-runs the prefix, as before.
- **One host, one prompt for the timing rows.** The golden gate runs all four prompts; the speed
  rows are the five-id prompt plus one token.
- **One A770, Windows, OpenCL C 1.2.** Not measured on Linux or another card.

Artifacts: [`device-k1.txt`](device-k1.txt), [`device-k4.txt`](device-k4.txt),
[`host-k1.txt`](host-k1.txt), [`host-k4.txt`](host-k4.txt), [`gate-k1.txt`](gate-k1.txt).
