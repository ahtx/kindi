# Intel Arc A770 (Alchemist) on `kindi/arc`

`kindi/arc` runs Battlemage (Xe2) cards with Level Zero kernels that use
2-D block reads and DPAS. The Arc A770 (Alchemist, PCI `0x56a0`) cannot
compile those kernels. This path brings the A770 into the same
`kindi/arc` command and installer for Ternary Bonsai 2 2B and Bonsai 2.5
27B:

```text
python -m kindi arc pack Ternary-Bonsai-2-2B-PTQ1_0.gguf ~/.kindi/packs/bonsai-2b
KINDI_PACK=~/.kindi/packs/bonsai-2b python -m kindi verify
KINDI_PACK=~/.kindi/packs/bonsai-2b KINDI_CTX=8192 python -m kindi serve --port 8118

python -m kindi arc pack Ternary-Bonsai-2.5-27B-PTQ1_0.gguf ~/.kindi/packs/bonsai-2.5-27b
KINDI_PACK=~/.kindi/packs/bonsai-2.5-27b python -m kindi verify
KINDI_PACK=~/.kindi/packs/bonsai-2.5-27b KINDI_CTX=8192 python -m kindi serve --port 8119
```

The installer detects the A770 (`0x56a0`) and selects an A770 model
(`--model 2b` is the default; `--model bonsai25-27b` selects the 27B):

```text
bash install.sh --gpu arc --model 2b
bash install.sh --gpu arc --model bonsai25-27b
# or directly:
bash tools/install_arc.sh --model 2b --dir ~/.kindi/arc-2b
bash tools/install_arc.sh --model bonsai25-27b --dir ~/.kindi/arc-bonsai25-27b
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
- `kindi/arc/a770/gate.py` accepts the two measured PTQ1_0 source files
  (Bonsai 2 2B and Bonsai 2.5 27B, 4-trit layout) by model tag,
  dimensions and source SHA-256. Other packs are refused with a clear
  message.
- `kindi/cache.py` has one restore path that calls the engine's
  `begin_restore` / `state_restored` / `restore_failed` hooks for openings,
  turns, parked state and saved sessions (and skips `feed_batch` when
  `batch_max` is 1),
  because the A770 engine keeps its recurrent and K/V state on the card.
  Without the restore hooks, a resumed prompt diverged from a cold read.
- `install.sh` and `tools/install_arc.sh` accept `0x56a0` with `--model
  2b` or `--model bonsai25-27b`, install the Intel OpenCL runtime
  (`intel-opencl-icd` and `ocl-icd-libopencl1` on Ubuntu/Debian), skip
  the Battlemage prebuilt kernels and run `kindi arc pack`, `kindi
  verify` and the systemd user service. The 27B check reserves disk for
  both the GGUF and its 4-trit pack. `kindi/cards.py` reports the A770 as
  supported by this path. Pass `KINDI_ARC_A770=1` to `kindi arc pack` to
  force the A770 path on a machine where OpenCL does not enumerate the
  card during conversion; `KINDI_ARC_A770=0` forces the Battlemage path.

## Measured

Host: Windows 10, i7-8086K, 32 GiB RAM, Intel Arc A770 16 GB, driver
`32.0.101.9261`. The full evidence, logs and same-card llama.cpp Vulkan
comparisons are in
[`docs/benchmarks/2026-12-22-i7-8086k-arc-a770-kindi-vs-llamacpp`](benchmarks/2026-12-22-i7-8086k-arc-a770-kindi-vs-llamacpp/README.md).

| model | `kindi verify` | served decode (512 / 2,048-token prompt) | cold TTFT (512 / 2,048) | llama.cpp Vulkan decode / prompt |
|---|---:|---:|---:|---|
| Bonsai 2 2B | ALL PASS, 174.1 tok/s verify average | 149.04 / 144.44 tok/s | 2.93 / 11.68 s | 115.23 tok/s; pp512 1,401.45, pp2048 1,346.70 tok/s |
| Bonsai 2.5 27B | ALL PASS, 27.3 tok/s verify average | 28.75 / 28.04 tok/s | 18.16 / 72.10 s | 21.71 tok/s; pp512 84.65 (2 reps), pp2048 83.76 (1 rep) tok/s |

Each Kindi cell returned one identical reply across cold and
prompt-cached runs. On 2B, Kindi decode is 1.25-1.29x faster than
llama.cpp Vulkan and prompt reads are about 8x slower. On 27B, Kindi
decode is 1.29-1.32x faster and prompt reads are about 3x slower.

## Limits

- Two source artifacts are wired and measured: Ternary Bonsai 2 2B and
  Ternary Bonsai 2.5 27B, PTQ1_0 4-trit packs. Other packs are refused
  by the engine gate with a clear message.
- The fresh `kindi arc pack` conversion was exercised for 2B. The 27B
  verify and served rows used an existing upstream 4-trit pack of the
  same GGUF SHA-256 with its manifest marked `backend: kindi_arc_a770`,
  because this host had about 4.1 GB free and a fresh 7.25 GB pack did
  not fit next to the 6 GB GGUF.
- One card, f16 K/V only, no MTP drafting.
- Tested on Windows with the installed Intel OpenCL driver. The Linux
  installer path is covered by shell syntax and `--dry-run` in WSL; it
  has not been run end to end on a native Linux A770 host in this
  change.
