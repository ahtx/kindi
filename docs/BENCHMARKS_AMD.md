# kindi-AMDx measurements on AMD RDNA2

Machine: **RX 6700 XT (gfx1031, 12 GB, 96 MB Infinity Cache)**, Ryzen 5 5600X (6C/12T), 48 GB DDR4,
Samsung 980 NVMe (~2.4 GB/s), Windows, ROCm 10.1. Engine: the native HIP port (`kindi-hip` +
`hip_moe`, CuPy RawModule kernels); no NVIDIA code is used.

All numbers are one request, greedy, measured on this machine. Prefill for qwen35moe is the exact
**layer-major** pass (every routed expert is computed, `hip_moe/prefill_exact.py`). Decode is the
token path named in the mode column. The 122B IQ2 rows are from this session; the 35B / Qwen4 /
Whittle / Coder rows are recorded plan+graph runs from
[`docs/MODEL_TYPES_AND_PLAN.md`](MODEL_TYPES_AND_PLAN.md); they were not re-run for this table.

## GPU and CPU paths

Every supported family runs on both the HIP GPU and the CPU; "CPU" below means the engine's own CPU
path (the `kindi` CPU kernels), except where the reference implementation is named.

| family | GPU (HIP) | CPU | notes |
|---|---|---|---|
| qwen35moe (Ornith 35/122, Qwen3.5/3.6, Tiel) | ✓ | ✓ | decode in `hip_moe`; CPU reference `kindi/qwen35moe_ref.py` |
| qwen4exp (Qwen4-35B, Whittle) | ✓ | ✓ | `hip_moe/test_qwen4.py`; CPU reference `kindi/qwen4exp_ref.py` |
| qwen3moe (Coder53) | ✓ | ✓ | `hip_moe/test_coder53.py`; CPU reference `kindi/qwen3moe_ref.py` |
| inkling2_loop (Inkling-2-Mini) | ✓ **125.7 / 27.5 tok/s** | ✓ **8.0 / 5.7 tok/s** | GPU `test_ik_full_gpu.py`, CPU `test_inkling.py` (IQ2_M, ctx 64K GPU) |
| ternary Bonsai / Bitnet | ✓ | ✓ | the tuned ternary engine |
| dense kq (MiniCPM5, Qwen2.5) | ✓ | ✓ | the dense `kq` engine |

## Max context on 12 GB

`rot4` is the 3-bit rotated KV codec (`kindi/kv_turbo_gpu.cu`): 14 B per 32 values, **448 B per
position per layer** (K+V) for the 122B against 4 KB for fp32, i.e. **9.1x smaller** and 4.6x smaller
than f16. The decode attention kernel now runs an online softmax, so the old `sc[4096]` score cap is
gone; the cache size is the limit again.

| model | fp32 KV / pos | rot4 KV / pos | 32K rot4 cache | max context (memory) | depth tested |
|---|---:|---:|---:|---:|---:|
| Ornith-122B | 49.2 KB | 5.4 KB | 352 MB (64K, rot4) | **256K allocation** (native max; plan 6.85 GB, 82.9% picks, KV 1.41 GB); **real 64K prompt 16.1 tok/s** (4,061 s; probes 1203/198/279/6481/321) | 65,536 |
| Ornith/Qwen 35B | 40.0 KB | 4.5 KB | 143 MB | 128K (native 256K) | not depth-tested |
| Qwen4-35B / Whittle | 40.0 KB | 4.5 KB | 287 MB (64K) | **64K real prompt** (QSA + rot4 rows) | 65,536 |
| Qwen3.8-Flash-Next REAP-320 | 40.0 KB | 4.5 KB | 352 MB (64K) | **64K real prompt** (QSA + rot4 rows; 320 experts top-10) | 65,536 |
| Qwen3-Coder-53B | 336 KB | 37.6 KB | 1.2 GB | ~12K | not depth-tested |
| Inkling-2-Mini | - | - | - | **64K tested** (native engine) | 64K |
| Bonsai-2-27B | 128 KB | 14.3 KB | 459 MB | ~32K | not depth-tested |

Measured depth (122B IQ2, rot4): 0.07 s/token at pos 63, 0.21 at 127, 0.28 at 511; the fp32 path is
the same 0.28 at 511, so the earlier online kernel was cost-neutral and the depth cost is the host
staging of the card misses (151/token at pos 511). Both paths give argmax 198 at pos 511 and 1203 at
pos 63. The split-K GQA kernel is the long-context form: **3.7 ms/layer at 64K, 5.7 at 128K, 12.0 at
256K** (12 attention layers: 45 / 69 / 145 ms/token of attention), and the 256K allocation was run
end-to-end (0.07-0.11 s/token on an 8-token prompt, argmax 63263 -> 15).

rot4 is a quality trade: the codec's measured KL is 8.8e-4 to 1.8e-2 on the KV, the 3-bit class. The
exact prefill (`prefill_exact.py`) stays fp32; the decode path uses rot4 by default
(`KINDI_ROT4=1`; `KINDI_ROT4=0` selects fp32).

Qwen4/Whittle now run a real 64K prompt end-to-end. The slab prefill
(`hip_moe/prefill_qwen4_slab.py`) processes 4,096-token slabs layer-major, with one big-T GEMM
launch per matrix per slab, one GDN launch, and the QSA selection on the GPU (raw indexer keys ->
block keys -> scores -> top512 via torch.topk -> per-token rows), then
`k_moe_attn_rows_rot4T` over the rot4 cache. Measured on Qwen4-35B with 65,536 tokens from
`docs/A3B.md`: **253.4 s = 258.6 tok/s** (mixer 171.0 s, MoE 80.0 s with the 32-token
factored MoE, expert streaming wait 2.3 s; 8.8 GB of the 12 GB card used, 3.1 GB free). The
probes are from the fixed BF16-QSA run: pos 2099 279, pos 4095 6481, pos 65535 321. Probe argmax: pos 2099 **279** (the same
token the verified token engine gives), pos 4095 **6481**, pos 65535 **321**. At 2,100 tokens
the same slab engine is 90.3 tok/s (mixer 16.4 s, MoE 2.5 s vs 8.4 per-pair); the chunk
T=32 path is 66.1 tok/s. The MoE's per-pair expert reads are now the largest cost; a merged-expert GEMM that
reads each expert once per layer is the next step. The Qwen4 decode row is the separate token
engine (13.0 tok/s at 2.1K; 52.6 tok/s is its ≤2K graph path).

## Inventory and remaining engine gaps

Files on `E:` and `C:\models`, measured from their GGUF headers:

| file | arch | size | types | status |
|---|---|---:|---|---|
| `qwen3.8-flash-next-reap-288-Q4_K_M.gguf` | qwen4exp | 83.8 GB | 12/8/14/6/0/1/30 | **runs; real 64K prompt 60.7 tok/s** (65,536 tokens in 1,079.93 s; mixer 698.0 s, MoE 380.2 s; probes 1203/198/279/6481/321), 48 layers, 288 experts top-10, 12 QSA layers, Q4_K/Q6_K/Q8_0 + Q5_0 dense |
| `Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf` | qwen4exp | 67.0 GB | 13/14/20/17/18/10/8/7/1/0 | **runs; real 64K prompt 58.5 tok/s** (1,120 s; probes 1203/198/279/6481/321), 48 layers, 320 experts top-10, 32-head (rep=16) attention. IQ4_NL/Q2_K decoders 1.9e-7. |
| `K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf` | k2-horizon | 22.4 GB | 0/12/14 | **runs; real 64K prompt 18.2 tok/s** (65,536 tokens in 3,600.07 s; mixer 3,346.4 s, FFN 244.3 s; probes 4327/93/1888/739/222), 48 full-attention layers, 100 experts top-8 + MoVA 4/64, softplus beta=ln2 |
| `DeepSeek-V4-Flash-...-IQ2XXS...imatrix.gguf` | deepseek4 | 57.5 GB | 0/1/8/10/16/26 | **K160**: 160 experts top-6 (metadata says 256, tensors are 160), 43 layers, dense 8.77 GB + experts 48.70 GB, compressed CSA/HCA + indexer, mHC; CPU reference + xstore streaming verified (2.65 GB/s, byte-identical); engine in progress |
| `DeepSeek-V4-Flash-...-REAP-MTP-...-ROCm.gguf` | deepseek4-dspark | 1.3 GB | - | the drafter head for the row above; needs the dspark loop |

The three families with engines today are qwen35moe, qwen4exp and qwen3moe plus Inkling and the
ternary/dense engines. REAP-288 is the closest win: the expert types are all supported, so it needs
the 48-layer streamed plan (84 GB, zero disk only if the active union fits) and the QSA rows path.

## Ternary Bonsai (separate tuned ternary engine, recorded)

These rows are from the ternary engine, not the HIP MoE port, so the hardware is named. The HIP port
does not run the ternary/PTQ1 formats (its kernels cover Q4_K/Q5_K/Q6_K/Q8_0 and the IQ/Q3 family).

| model | hardware | prefill | decode | note |
|---|---|---:|---:|---|
| Ternary Bonsai 2B | GTX 1080 8 GB | 56.09 tok/s | 71.91 tok/s | 2,048-token prompt; write |
| Ternary Bonsai 27B | RX 6700 XT (recorded, tuned ternary engine) | not measured | 43.1 tok/s | the pack in `~/.kindi/pack_bonsai27*` |
| Ternary Bonsai 27B | RTX 3090 24 GB | 489 tok/s read | 31.6-45.8 tok/s write | two-token MTP: 135-167 tok/s |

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
| DeepSeek-V4-Flash-0731, 57.5 GB | needs the new `deepseek4` engine; the CPU reference and the xstore streaming store are verified, the GPU token engine is in progress |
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
