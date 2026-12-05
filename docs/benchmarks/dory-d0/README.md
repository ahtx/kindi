# Dory1.0-4B D0 reference goldens

Status: **diagnostic reference evidence, not a Kindi support claim.** The
pinned llama.cpp build (PR 30306, `1c3cdd2`) produced these greedy token
goldens from the released Q5_K_M GGUF. The streaming NumPy reference is
compared against them token for token at the same loop count.

## Pinned inputs

- GGUF: `NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf`
- size: `3,673,288,864` bytes
- SHA-256: `96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0`
- reference: llama.cpp PR 30306, `src/models/dory.cpp` at
  `1c3cdd23787750814aa21a070dc4d6dc451af871`
- harness: `dory_golden.cpp` prints prompt ids, generated ids and decoded text;
  it is reference evidence, not part of Kindi.

`goldens.json` holds four prompts at k=1 with their prompt ids and 32 greedy
reference ids. The model path is recorded as a basename; no local model path is
tracked.

## Comparison

```text
python tools/dory_reference.py --model dory-q5_k_m.gguf \
  --goldens docs/benchmarks/dory-d0/goldens/goldens.json --k 1
```

The gate is **4/4 prompts matching all reference tokens at the same k**. The
fork's Arc run reached **3/4 at k=1** and **3/4 at k=2**; the host path reached
15/32 tokens on the fourth prompt. Both are diagnostic, not a pass: p2 still
diverges, and the gate remains open.

## Scope

This page carries no timing or throughput claim. The reference is a validation
tool for a future engine, not a serving path.
