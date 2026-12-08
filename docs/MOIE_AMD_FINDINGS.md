## Inkling CPU: the bake vs the native integer dots (the RAM answer)

The bake (decode every tensor once into Q4_0/Q8_0 in RAM) is the wrong shape for this design: it expands
the file's 1.75-3.4 bpw formats into 4.5-8.5 bpw copies. Measured working set after load:

| mode | RSS | decode | notes |
|---|---|---|---|
| native (default) | **0.32 GB** | 0.55 s/token (1.8 tok/s) | reads the file's own blocks |
| `KINDI_IK_BAKE=1` | **25.0 GB** | 0.113 s/token (8.8 tok/s) | +14 GB of expanded experts, 85 s load |

The bake stays as an explicit opt-in only. The native path now has fused integer dots on the file's own
blocks for every gate/up format (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S) and the down formats
(IQ4_NL with `pshufb`, Q2_0), all producing the same tokens as before (200008, 371, 150409, 171960...) and
the same first token as the upstream fp32 reference (200001).

They are still **scalar** int loops (one multiply-add per value), which is why native is 5x behind the
baked AVX2 kernels at equal correctness. The gap is the SIMD form of those five dots - build the 32
biased int8 values from the grid/scale bytes and run one `maddubs` chain against the q8 activation, as
`ik_iq4nl_dot32` already does for IQ4_NL. That is the next change, and it needs no extra RAM.
