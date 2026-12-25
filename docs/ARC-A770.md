# Intel Arc A770 (Alchemist) on `kindi/arc`

`kindi/arc` runs Battlemage (Xe2) cards with Level Zero kernels that use
2-D block reads and DPAS. The Arc A770 (Alchemist, PCI `0x56a0`) cannot
compile those kernels. This path brings the A770 into the same
`kindi/arc` command and installer for Ternary Bonsai 2 2B:

```text
python -m kindi arc pack Ternary-Bonsai-2-2B-PTQ1_0.gguf ~/.kindi/packs/bonsai-2b
KINDI_PACK=~/.kindi/packs/bonsai-2b python -m kindi verify
KINDI_PACK=~/.kindi/packs/bonsai-2b KINDI_CTX=8192 python -m kindi serve --port 8118
```

The installer detects the A770 (`0x56a0`) and selects the A770 model:

```text
bash install.sh --gpu arc --model 2b
# or directly:
bash tools/install_arc.sh --model 2b --dir ~/.kindi/arc-2b
```

## What changed

- `kindi/arc/a770/` holds the OpenCL kernel set compiled at load time by
  the installed Intel OpenCL driver (`cl.py`, `layer.py`, `gemv.py`,
  `ternary.py`, `trit5.py`, `step.py`, `engine.py`, `gate.py`,
  `build.py`). No `ocloc` step and no prebuilt Arc binaries are needed.
- `kindi arc pack` uses the same 4-trit pack layout that `kindi convert`
  writes and records `backend: kindi_arc_a770` in `kindi_pack.json`.
  `kindi/engine.py` routes that manifest to the A770 engine, so
  `kindi verify` and `kindi serve` use their existing reference and
  OpenAI-compatible server paths without a new command.
- `kindi/cache.py` calls the engine's `begin_restore` / `state_restored` /
  `restore_failed` hooks (and skips `feed_batch` when `batch_max` is 1),
  because the A770 engine keeps its recurrent and K/V state on the card.
  Without the restore hooks, a resumed prompt diverged from a cold read.
- `install.sh` and `tools/install_arc.sh` accept `0x56a0` with `--model
  2b`, install the Intel OpenCL runtime (`intel-opencl-icd` and
  `ocl-icd-libopencl1` on Ubuntu/Debian), skip the Battlemage prebuilt
  kernels and run `kindi arc pack`, `kindi verify` and the systemd user
  service. `kindi/cards.py` reports the A770 as supported by this path.
  Pass `KINDI_ARC_A770=1` to `kindi arc pack` to force the A770 path on
  a machine where OpenCL does not enumerate the card during conversion.

## Measured

Host: Windows 10, i7-8086K, 32 GiB RAM, Intel Arc A770 16 GB, driver
`32.0.101.9261`. The full evidence, logs and same-card llama.cpp Vulkan
comparison are in
[`docs/benchmarks/2026-12-22-i7-8086k-arc-a770-kindi-vs-llamacpp`](benchmarks/2026-12-22-i7-8086k-arc-a770-kindi-vs-llamacpp/README.md).

- `kindi verify`: 9 pack files checked (size and sha256), 4/4 short
  prompts 40/40 tokens, 3,014-token prompt 32/32, `ALL PASS`, 174.1
  tokens/s verify average.
- Served 2B: 512-token prompt cold TTFT 2.93 s, warm 0.11 s, median
  decode 149.04 tok/s; 2,048-token prompt cold TTFT 11.68 s, warm 0.16 s,
  median decode 144.44 tok/s. Each cell returned one identical reply
  across cold and prompt-cached runs.
- Same A770, same 2B PTQ1_0 file, PrismML-Eng/llama.cpp Vulkan
  `38ae4abd3`: `tg32` 115.23 ± 1.36 tok/s, `pp512` 1,401.45 ± 5.43
  tok/s, `pp2048` 1,346.70 ± 0.97 tok/s. Kindi decodes 1.25-1.29x faster
  and reads long prompts about 8x slower in this comparison.

## Limits

- One model is wired and measured here: Ternary Bonsai 2 2B PTQ1_0,
  4-trit pack. Other packs are refused by the engine gate with a clear
  message.
- One card, f16 K/V only, no MTP drafting.
- Tested on Windows with the installed Intel OpenCL driver. The Linux
  installer path is covered by shell syntax and `--dry-run` in WSL; it
  has not been run end to end on a native Linux A770 host in this
  change.
