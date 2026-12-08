# Bonsai 2.5 27B 5-trit on the Arc A770 server: 20.34 tok/s (2026-12-08)

This page records the server path on the **0.9.6 + latest Arc speed tuning** tree. It is the
same measured 5-trit Bonsai 2.5 27B pack used by the earlier resident and server passes, with
the resident layer loop and the host f16 K/V mirror on by default.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows 11 |
| device | Intel(R) Arc(TM) A770 Graphics, 16 GiB, driver 32.0.101.9175, OpenCL C 1.2 |
| pack | `bonsai25-27b-5trit`, 5-trit, 64 layers / D 5120 / FFN 17408 |
| source | `Ternary-Bonsai-2.5-27B-PTQ1_0`, SHA-256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` |
| server | `KINDI_DEVICE=intel python -m kindi --pack <PACK> --ctx 2048 serve` |
| request | `List the integers from 1 to 200 separated by commas.` |

The server used `--ctx 2048`, one request at a time, and the default resident decode path
(`KINDI_INTEL_SERVER_RESIDENT=1`). The first request is cold; the later requests reuse the
20-token prompt prefix and report `cached_tokens: 20`.

## Eight-token decode, temperature 0

| run | prompt_s | decode_s | tokens | tok/s |
|---|---:|---:|---:|---:|
| 0 cold | 2.18 | 0.39 | 8 | **20.39** |
| 1 warm | 0.93 | 0.40 | 8 | **20.19** |
| 2 warm | 0.94 | 0.39 | 8 | **20.34** |
| 3 warm | 0.95 | 0.39 | 8 | **20.37** |
| 4 warm | 0.94 | 0.39 | 8 | **20.33** |
| 5 warm | 0.95 | 0.39 | 8 | **20.31** |

Median of the six runs: **20.34 tok/s** (range 20.19-20.39). Warm prompt read: **0.93-0.95 s**
for 7 new tokens; cold prompt read: **2.18 s** for 27 tokens. All six runs returned the same
eight-token prefix, `1, 2, 3,`.

## Sustained 64-token decode

The same prompt with `max_tokens: 64`, `temperature: 0.7`, `top_p: 0.8`, `top_k: 20`:

| run | prompt_s | decode_s | tokens | tok/s |
|---|---:|---:|---:|---:|
| 1 warm | 1.03 | 3.81 | 64 | **16.79** |
| 2 warm | 0.97 | 3.76 | 64 | **17.03** |
| 3 warm | 1.01 | 3.77 | 64 | **16.97** |
| 4 warm | 1.20 | 3.78 | 64 | **16.93** |

Median: **16.95 tok/s** (range 16.79-17.03). Decode time is **3.76-3.81 s for 64 tokens**, so the
rate falls as the context grows from 35 to 91 positions. This is a short-context server sample,
not a long-context benchmark.

## What this covers

The branch carries the measured speed pass: the 5-trit pack and `pack_gemv5`, the fused resident
norm/silu/GDN folds, the four-row work-group GEMV with local-memory phase sums, the grouped
launches, the 28-part GEMV, the short-context attention work-groups, the resident server default,
the host K/V mirror, the declarative gate and the pack-aware cache fingerprint. The earlier
engine-only pass measured **18.17 tok/s** (55.025 ms/token vs 119.012 ms/token, **2.16x**) on the
same pack; this page measures the HTTP server, not that probe.

## Raw evidence

`results.json` aggregates the two tables. `runs/run-list8-*.json` holds the six eight-token
responses; `sustained-64/list*.json` holds the four 64-token responses. Each file is the response
body with `timing`, `usage` and the returned text.

## What is not claimed

- One A770, one Windows host, one driver, one prompt and one server process.
- Short-context only (2,048-token server context; the measured requests end below 100 positions).
- No multi-user, long-context, Linux/oneAPI or second-card measurement.
- The 30 tok/s usable floor and the 150 tok/s target remain unmet.
- This is not an M3 `kindi verify` support claim.
