# kindi-AMDx measurements on AMD RDNA2

Machine: **RX 6700 XT (gfx1031, 12 GB, 96 MB Infinity Cache)**, Ryzen 5 5600X (6C/12T), 48 GB DDR4,
Samsung 980 NVMe (~2.4 GB/s), Windows, ROCm 10.1. Engine: the native HIP port (`kindi-hip` +
`hip_moe`, CuPy RawModule kernels); no NVIDIA code is used.

All numbers are one request, greedy, measured on this machine. Prefill for qwen35moe is the exact
**layer-major** pass (every routed expert is computed, `hip_moe/prefill_exact.py`). Decode is the
token path named in the mode column. The 122B IQ2 rows are from this session; the 35B / Qwen4 /
Whittle / Coder rows are recorded plan+graph runs from
[`docs/MODEL_TYPES_AND_PLAN.md`](MODEL_TYPES_AND_PLAN.md); they were not re-run for this table.

## Supported and measured

| model | arch | file | prefill | decode | mode / notes |
|---|---|---|---:|---:|---|
| Ornith-1.5-122B | qwen35moe | UD-IQ2_XXS, 42.0 GB | **25.0 tok/s** (512 tok) | **14–16 tok/s** (prompt path), 8–10 (generation) | stream: 7.4 GB card + 9.9 GB pinned host, 0 disk bytes during decode |
| Ornith-1.5-122B | qwen35moe | Q4_K_M, 79.4 GB | 15.9 tok/s (512 tok) | 20–25 tok/s | plan + device routing, 1045 resident experts, 100% of the calibrated picks |
| Ornith-1.5-35B | qwen35moe | Q4_K/Q5_K, 22.4 GB | 176.9 tok/s (32-token chunks) | 58.7 tok/s | plan + graph |
| Qwen3.5-35B | qwen35moe | UD-Q4_K_XL, 19.7 GB | 106.7 tok/s | 68.5 tok/s | plan + graph |
| Tiel-Coder-35B | qwen35moe | UD-Q5_K_XL, 26.6 GB | 152.0 tok/s | 57.9 tok/s | plan + graph |
| Tiel-Coder-35B MTP | qwen35moe | MTP-APEX, 26.7 GB | 152.0 tok/s | 64.7 tok/s (base; drafter not wired) | plan + graph |
| Qwen4-35B-A3B | qwen4exp | Q4_K_M, 38.6 GB | token-by-token | 52.6 tok/s | plan + graph |
| Whittle-Next-27B-A3B | qwen4exp | Q5_K_M, 19.6 GB | token-by-token | 45–48 tok/s | plan + graph |
| Qwen3-Coder-53B-A3B | qwen3moe | Q4_K_M, 32.1 GB | token-by-token | 9.8–11.8 tok/s | plan + device routing |
| Inkling-2-Mini | inkling2_loop | IQ3_S / UD-Q2_K_XL, 9.1–11.4 GB | 2.6–3.7 tok/s (CPU) | 1.1 tok/s (CPU) | CPU path; GPU expert kernels still to do |
| Ternary-Bonsai-2-27B | qwen35 | PQ2_0 / PTQ1_0, 6.2–7.2 GB | not run | 43.1 tok/s | tuned ternary engine |

### 122B IQ2 details

- Prefill: 512 tokens in 20.47 s = **25.0 tok/s**, 35.6 GB staged at **1.74 GB/s** (NVMe-bound;
  the exact pass reads every routed expert once). Last argmax 198, top5 `[198, 11, 271, 28, 13]`.
- Decode: 7.40 GB card plan (2,743 experts, 85.1% of the calibrated picks), 9.92 GB pinned host
  (3,740 experts, the residual active union), disk 0 bytes. 0.06–0.07 s/token on the prompt path;
  generation runs 8–10 tok/s because generated tokens route ~74% into the calibrated card set.
- Chain: generated `1203, 9966, 1954, 314` from the A3B 64-token prompt, identical across the
  integer-dot, mailbox, launch-shape and record-packing changes.

### 122B Q4_K_M details

- Plan + device routing with 1,045 experts in 6.39 GB (100% of the calibrated picks for that run).
  Dense 5.14 GB + head 0.81 GB resident. Recorded in `docs/MODEL_TYPES_AND_PLAN.md`; the exact
  stream path for the same file is 0.97 s/token (disk-bound, 2.26 GB/token).

## Present on this machine, not runnable on this port yet

| model | why |
|---|---|
| DeepSeek-V4-Flash-0731, 57.5 GB | needs the `dsv41` engine (its own kernels + MXFP4 store); the Windows int64 store path is fixed |
| K2-Horizon-MoVA-36B-A4B | no engine or reference semantics for `k2-horizon` / MoVA in the repo |
| MiniCPM5-2B, Qwen2.5-Coder-32B | dense `kq` engine, not the HIP MoE path |
| Ternary-Bonsai 4B / 9B, Bitnet 2B | ternary engine; not re-run here |
| DFlash2 drafts (Ornith-122B) | draft forward not ported; at 30% acceptance / n-max 4 the GDN verify is a likely loss |
| qwen35moe-mtp.gguf | 35B-family drafter; not wired into the HIP decode loop |

## Reproduce

```powershell
# 122B IQ2 exact prefill (512 tokens, all experts once)
$env:KINDI_MOE_MODEL="E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf"
$env:KINDI_PREFILL_N="512"; $env:KINDI_PREFILL_T="32"; $env:KINDI_CTX="1024"
python hip_moe/prefill_exact.py

# 122B IQ2 decode (calibrated placement + stream)
$env:KINDI_MODE="stream"; $env:KINDI_EXPERT_GB="7.4"; $env:KINDI_SCRATCH="4"
$env:KINDI_HOST_CACHE_GB="0"; $env:KINDI_CTX="256"; $env:KINDI_GEN="16"
python hip_moe/test_ornith122.py
```

35B plan+graph and the qwen4exp measurements use `hip_moe/test_qwen4.py` / the plan path described
in [`docs/MODEL_TYPES_AND_PLAN.md`](MODEL_TYPES_AND_PLAN.md).
