# Dory 1.0-4B: map, refusal and reference path

Status: **metadata/reference only.** Kindi can read and validate the released Dory GGUF and run a
host or Arc reference path, but it has no Dory engine and does not convert the file into a Kindi
pack. `kindi convert dory-q5_k_m.gguf` refuses with the reason rather than falling through to a
generic architecture error.

## What the file is

Dory is a looped normalized-GPT: 16 input layers, 40 recurrent layers applied for `num_loops`, and
16 output layers. The released file has 72 physical blocks and four loops by default, which is 192
layer applications per token. Its metadata also defines the per-loop K/V mode, the layer pattern and
two RoPE profiles.

`kindi/dory.py` owns the contract:

- `is_dory(g)` recognises the architecture;
- `problems(g)` / `mismatch(g)` name the first metadata contradiction;
- `spec_from_gguf(g)` builds the map;
- `refusal(g)` is the user-facing refusal used by `kindi convert`;
- `report_dict` / `render` print the layer map and K/V envelope.

`kindi loop-info FILE.gguf --loops K` inspects the map without loading tensor data.

## Reference path

`tools/dory_reference.py` is the pinned, slow reference used for the D1 golden gate. It can run the
released Q5_K_M file on the host, or route the 252 Q5_K matrices and the 18 Q6_K `ffn_down` matrices
to the A770 through OpenCL. The measured Q6_K path is 2.0 s at one loop and 4.6 s at four loops,
against 61.6 s and 163.1 s on the host; the k=1 golden gate is 3/4 (p1/p3/p4 exact, p2 a pre-existing
near-tie). See
[the Q6_K run](benchmarks/2026-11-30-i7-8086k-arc-a770-dory-q6/README.md) and the latest
[Q6_V trace](benchmarks/2026-12-04-i7-8086k-arc-a770-dory-p2-q6v/README.md).

The nGPT arithmetic, the BF16 embeddings/head and the attention-V matrices remain host-side. That
makes this a reference measurement, not a Dory backend.

## Limits

- No looped engine, sliding/per-loop K/V implementation or pack format; `kindi serve` cannot serve
  Dory.
- The reference tool's per-loop KV cache is future D3 work.
- No A770 was attached during the 0.9.0 rebase; the timings above are the earlier measured runs.

For the Arc probe and server scope, see [INTEL-ARC.md](INTEL-ARC.md).
