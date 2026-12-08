# Arc kernel plan: cheapest-first order

This is the working order for the A770 decode path, not a support claim. The current probes and
their measured results are summarised in [INTEL-ARC.md](INTEL-ARC.md).

## K1 - norm + fold

The RMS norm and the Hadamard fold that feeds every ternary GEMV. `kindi/intel_layer.py` implements
both in OpenCL C and checks them against a NumPy transcription of `kcpu.c`. The driver has no fp64;
the two-float sum reproduces the CPU's float on most vectors and moves the folded vector by at most
one ulp, so the gate is `kindi verify`, not bit equality.

## K2 - embedding row

One `token_embd.weight` row is 16 phase groups of base-3 trits plus one fp16 scale per group. It is
a host read plus K1's fold with unit weight and scale; no separate device kernel is needed.

## K3 - ternary GEMV wiring

`kindi/intel_ternary.py` and `kindi/intel_pack.py` run the pack's 4-trit/byte layout on the device.
The kernel must accumulate in float32: an earlier version truncated the folded input to int32 and
looked bit-exact only because its validation input was integer-valued. The current probes use
fractional inputs and compare against a float host model.

`kindi/intel_step.py` wires the layer loop: device norm/fold and every ternary GEMV, host conv,
delta rule, attention, FFN elementwise math and argmax. The measured 2B step matches the CPU engine
8/8 tokens; see [the step run](benchmarks/2026-11-26-i7-8086k-arc-a770-step/README.md).

## K4 - FFN elementwise

`silu(gate) * up` and the in-place fold run on the device so gate/up never return to the host. This
removes a blocking read and keeps the FFN's intermediate vector resident.

## K5 - Q5_K / Q6_K

`kindi/intel_q5k.py` and `kindi/intel_q6k.py` dequantise Q5_K and Q6_K blocks inside the OpenCL
GEMV. Q6_K uses 128 low-nibble bytes, 64 two-bit high-part bytes, 16 signed scales and one fp16
block scale; a compensated float sum is kept because the Dory near-ties are decided by a few 1e-5
nats. See [the Q6_K run](benchmarks/2026-11-30-i7-8086k-arc-a770-dory-q6/README.md).

## K6 - MTP head

`kindi/intel_mtp.py` reuses the sidecar's Q4_0 weights and the pack's device output head. The CPU
reference is `kindi/mtp_cpu.py`. The stored acceptance evidence has an integrity caveat, so this
branch makes no acceptance claim; the head plumbing and CPU exactness are tested.

## Next gates

The 27B server/cache path is checked earlier on the A770 (2/2 tests, 151.99 s); see
[the server run](benchmarks/2026-12-04-i7-8086k-arc-a770-bonsai27b-server/README.md). The 2B server
path, installer and `kindi verify` M3 gate remain open.
