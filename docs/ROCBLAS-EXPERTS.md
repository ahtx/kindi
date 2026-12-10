# rocBLAS for MoE experts on gfx1031: what is measured, and the A/B

The question: replace the packed expert kernels with `rocblas_gemm_ex` on an
FP16 expansion of gate+up, one fused call per expert with
`(m, n, k) = (2*fd, T, K)`.

## The card supports it (verified, not assumed)

The tagged rocBLAS presets list gfx1030, so support was checked on the
machine rather than inferred:

- the installed package carries **`Kernels.so-000-gfx1031.hsaco`** and
  **`TensileLibrary_lazy_gfx1031.dat`** beside the gfx1030 ones
  (`C:\Rocm10\bin\rocblas\library`);
- `torch.version.hip` 7.16.26323, `hipblasLt` available;
- an expert-sized GEMM matches a float64 CPU reference to **3.8e-3 max abs /
  2.3e-3 max rel**, i.e. fp16 arithmetic, not a fallback.

## Throughput (RX 6700 XT, 12 GiB, gfx1031)

| shape | T | time | TFLOP/s |
|---|---:|---:|---:|
| 4096^3 (card ceiling) | - | 6.46 ms | **21.28** |
| expert gate+up [2304, 2304] (Inkling) | 1 | 0.094 ms | 0.11 (launch-bound) |
| | 8 | 0.113 ms | 0.75 |
| | 32 | 0.117 ms | 2.90 |
| | 128 | 0.112 ms | **12.11** |
| | 512 | 0.362 ms | **15.03** |
| expert gate+up [1024, 2048] (Qwen3.5) | 1 | 0.067 ms | 0.06 (launch-bound) |
| | 128 | 0.095 ms | 5.65 |
| | 512 | 0.267 ms | 8.03 |

Two facts follow directly:

1. **Decode cannot use it.** At T=1 the call is a flat 67-94 us - launch and
   latency, not math - against a decode budget of 40 ms/token (Kindi) or
   60 ms/step (Kraken). Packed HIP stays the decode path.
2. **Grouped prefill can.** At T>=128 the same call is 12-15 TFLOP/s
   (57-71% of the card's 21.3 TFLOP/s ceiling). A 1024-token chunk with 256
   distinct experts gives about T=32 rows a expert, and 256 fused calls
   measure **15.6 ms per layer** (65.7k tok/s ceiling for the GEMM alone).

## The trap: fused is not bit-identical

`W[:fd] @ X` and `W[fd:] @ X` against `W @ X` differ by **3.9e-3 max** - the
output-row tiling and the fp16 reduction order change with the stacked
matrix. The A/B therefore cannot use bit-exactness as its gate; it must be
the logits/KL gate the engine already uses for KV codecs. If an exact arm is
needed, the two calls have to stay separate.

## The byte arithmetic

One expert's gate+up at fd 1152 / K 2304 is 5.31M weights:

| form | bytes | vs packed |
|---|---:|---:|
| Q4_K (4.5 bits) | 2.99 MiB | 1.00x |
| FP16 | 10.62 MiB | **3.55x** |

Measured H2D on this card (pinned): 20.25 MiB at **25.9 GB/s** (0.76 ms).
So expanding on the host before the transfer costs 3.55x the PCIe bytes,
which is why the proposal keeps weights packed over SSD, RAM and PCIe and
expands once on the device.

## The A/B to run

Stock packed expert execution versus: packed transfer -> one-time GPU
expansion -> one fused rocBLAS call per expert, with expansion time and peak
VRAM counted.

Both arms on the same file, prompt, chunk and expert plan:

1. Baseline: the current packed kernels, all experts.
2. Treated: expand the *plan's resident set* (about 2000 experts at the Qwen
   shape = 8.4 GB FP16) once, then run fused rocBLAS GEMMs for resident
   picks and the packed kernels for the rest.
3. Report: prompt logits KL against the baseline (gate), prefill tok/s,
   decode tok/s (expected unchanged, and that is a result), peak VRAM,
   expansion bytes and seconds.

Decision rule, from the numbers above: the treated arm wins only to the
extent that an expert's FP16 copy is **reused while resident**. Streaming
0.29 GB of packed weights per layer and expanding them each time buys
nothing - the expansion traffic is 3.55x the packed bytes, and a 16K prompt
would re-stream the whole routed set several times. Resident and reused is
the only regime where 12-15 TFLOP/s beats the packed path.
