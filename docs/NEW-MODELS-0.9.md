# New experimental models in 0.9

MiniCPM5-2B and LFM3-1.7B are experimental in Kindi 0.9. Their token gates pass. This page states no speed result.

| Model | Maker | License | File | Command |
|---|---|---|---|---|
| MiniCPM5-2B | OpenBMB | Apache-2.0 | `MiniCPM5-2B-Q4_K_M.gguf` (1,561,318,368 bytes) | `kindi use minicpm5-2b` |
| LFM3-1.7B | Liquid AI | LFM Open License v1.0 | `LFM3-1.7B-Q4_K_M.gguf` (1,099,627,808 bytes) | `kindi use lfm3-1.7b` |

Cards that pass: LFM3-1.7B on NVIDIA Pascal, Turing, Ampere, Ada and Blackwell cards. MiniCPM5-2B on Pascal, Turing,
Ampere and Ada cards (Blackwell: not confirmed yet).

Both models use the maker's own Q4_K_M GGUF file. `kindi use` downloads the file and checks its sha256.
`kindi verify` compares the output with a reference run of llama.cpp on the same file.

The LFM Open License v1.0 is not Apache-2.0. Read the license before you use LFM3 in a product.

See also [Qwen3.6-35B-A3B](A3B.md) and [Qwen3.8-27B, dense](QWEN27B-DENSE.md) (experimental).
