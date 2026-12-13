"""Qwen4-35B-A3B (GGUF qwen4exp: ggml-org's Q4_K_M conversion, Q4_K experts, Q8_0 / bf16 dense matrices) on an Intel
Arc card.

The model is the qwen4exp architecture (kindi/qwen4exp_ref.py, the fp32 reference): 40 layers in groups of three
Gated DeltaNet layers and one attention layer, each followed by a 256-expert MoE (top 8 + a gated shared expert).
The engine is the Qwen3.6 MoE engine (kindi/arc/qwen35moe.py: Gated DeltaNet, gated attention, the experts, the
recorded Level Zero command lists) with the parts of kindi/arc/qwen4.cl:

  - the residual is HC = 4 streams of H (R4 [T][HC H]); a layer's branch reads x = mixer(R4) (rms per stream,
    low-rank gates: silu(hn down / HC) up -> sigmoid, the mean over the streams of gate * hn) and writes
    R4 += y * wr (wr = 2 sigmoid(hn inject / HC), one gate per stream); the output head reads mixer(R4) without
    norm (output_hc_*);
  - layer 1 adds the n-gram embeddings (PLE): 16 rows of the 160M-row table per token (looked up and decoded on the
    host: the table stays in the file, 11.5 GB), a key / value product, a per-stream gate and a causal convolution;
  - attention: the QSA indexer keeps a raw key per position and a key per block of 4 positions; once a call sees more
    than 2,048 positions, every query attends its best 512 blocks plus the tail (k_qsa_*), else the engine's dense
    attention (the same result: with at most 2,048 visible positions the selection is every position);
  - Gated DeltaNet's gated norm multiplies by sigmoid(z) (qwen35: silu);
  - the token rows come from the host (Q8_0 rows decoded per call: no 0.5 GB table on the card).

Every weight except the two embedding tables is on the card: about 21 GB. No MTP head (the file has none).

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import ctypes
import mmap
import os
import re
import time

import numpy as np

from kindi import qwen4exp_quant as QQ
from kindi.arc import ze
from kindi.arc import fitctx
from kindi.arc import kquant as KQ
from kindi.arc import qwen35 as Q
from kindi.arc import qwen35moe as M
from kindi.gguf import GGUF

Q4_CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4.cl")
HC_WRITE_CL = os.path.join(os.path.dirname(Q4_CL), "qwen4_hc_write.cl")
EMB_CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4_embed.cl")
MOEI_CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "moei.cl")
SWIGLU_GATHER_CL = os.path.join(os.path.dirname(Q4_CL), "qwen_swiglu_gather.cl")
Q8_CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4q8.cl")
Q8_SHAPE_CL = os.path.join(os.path.dirname(Q8_CL), "qwen4q8_tiles.cl")
QSA_SCORE_CL = os.path.join(os.path.dirname(Q4_CL), "qsa_score_rows.cl")
QP_CL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4p.cl")
# the precise path (default; qwen4p.cl): every product on fp32 activations (decode) or hi + lo activations with the
# exact weight codes (prompt chunks), prompt attention hi + lo, the QSA kernels at every length: a prompt read gives
# the decode calls' logits to fp32 rounding (the decode-vs-prefill rule of 1.0). KINDI_ARC_Q4FAST=1: the lossy
# products (int8 decode activations, bf16-rounded weights in the prompt products, fp16 attention; faster reads)
PREC = os.environ.get("KINDI_ARC_Q4FAST", "0") != "1"
# the precise path's items, each switchable to its fast form (the rest stays precise): KINDI_ARC_PDENSE=0 the dense
# products (attention / Gated DeltaNet / mixer / shared expert / n-gram: int8 decode activations, bf16 prompt
# products), KINDI_ARC_PEXP: 1 = the prompt chunks' routed experts precise too; default 0, their fast bf16 products
# (decode keeps fp32 activations; q4-w5: precise dense + fast experts passes the decode-vs-prefill check with 0 real
# differences, gates 187/194 and 71/72, reads 1.35K; all precise reads 0.9K at 8K; fast dense fails the gate)
PDENSE = os.environ.get("KINDI_ARC_PDENSE", "1") != "0"
PEXP = os.environ.get("KINDI_ARC_PEXP", "0") == "1"
BF16 = 30
HC_IN = "hc"                  # the norm weight of a branch whose input rows the mixer makes (see _norm_in)
NS_DEC, NS_PF = 16, 4         # QSA attention: splits of the 512 selected blocks per query (decode, prompt chunk)
SCORE_DEC, SCORE_PF = 64, 4   # QSA scores: work-groups (4 sub-groups each) per token (decode, prompt chunk)
# KINDI_ARC_Q4FAST=1 only: the QSA attention on the matrix units, the 8 query heads of a KV head per sub-group
# (k_qsa_attn8; q4-w3: 3.7 / 8.2 ms a layer per 1,024-token chunk at 8K / 32K, k_qsa_attn 26 / 34); 0: k_qsa_attn
QSA8 = os.environ.get("KINDI_ARC_QSA8", "1") != "0"
# KINDI_ARC_Q4FAST=1 only: QSA block scores by fp16 DPAS (k_qsa_score8); 0: fp32 (k_qsa_score; the precise path)
QSC8 = os.environ.get("KINDI_ARC_QSC8", "1") != "0"
# decode calls: the Q4_K experts on fp32 activations (moe_q4kf, as the CUDA engine's KINDI_QXG_FACT for Qwen4);
# 0: int8 activations (moe.cl moe_q4k)
FACT = os.environ.get("KINDI_ARC_FACT", "1") != "0"
LRF = "-ze-opt-large-register-file"
Q8_SHAPE_OPTIONS = {(tokens, rows): f"{LRF} -DQ8_TILE_TOKENS={tokens} -DQ8_TILE_ROWS={rows}"
                    for tokens, rows in ((64, 64), (128, 128))}


def shards(path):
    """the files of a split GGUF (NAME-00001-of-0000N.gguf -> all N), or [path]"""
    m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    return ["%s-%05d-of-%05d.gguf" % (m.group(1), i, int(m.group(3))) for i in range(1, int(m.group(3)) + 1)]


def ngram_rows(ids, prev, eos, n, mult, heads, off, size):
    """the rows of the n-gram (PLE) table that tokens ids read: [T, heads x (n - 1)] (int64). prev: the n - 1 tokens
    before ids, None at the start of a sequence (read as eos). Token t's key of order k (2 .. n) is the xor of
    tok[t - j] * mult[j] over j < k (int64, wrapping), where a token before t's segment (a segment starts after each
    eos token) reads as eos; head i of order k reads row off[i] + key mod size[i]. (The fp32 reference's
    Model.ple_rows, kindi/qwen4exp_ref.py; NumPy only, so the card host needs no torch.)"""
    lead = [eos] * (n - 1) if prev is None else [int(v) for v in prev]
    toks = np.asarray(lead + [int(v) for v in ids], dtype=np.int64)
    t = np.arange(len(toks))
    last = np.maximum.accumulate(np.where(toks == eos, t, -1))
    seg = np.zeros_like(t)
    seg[1:] = last[:-1] + 1
    lag = [np.where(t - j >= seg, toks[np.maximum(t - j, 0)], eos) for j in range(n)]
    cols = []
    with np.errstate(over="ignore"):
        key = lag[0] * mult[0]
        for k in range(2, n + 1):
            key = key ^ (lag[k - 1] * mult[k - 1])
            f = (k - 2) * heads
            cols.append(off[None, f:f + heads] + np.mod(key[:, None], size[None, f:f + heads]))
    return np.concatenate(cols, axis=1)[n - 1:]


class MatBF(object):
    """bf16 matrices of the same width stacked by rows (the qwen35.Mat interface), on the card in kq.cl gemm_bf16's
    layout ([K / 2][R] words of two bf16 values): gemm_bf16 for prompt chunks, qwen4.cl gemv_bf16p_* for decode"""

    def __init__(self, dev, parts, K, k4, kqb):
        self.ty, self.K = BF16, K
        W = np.concatenate([np.frombuffer(raw, np.uint16).reshape(r, K) for raw, r in parts])
        self.rows = W.shape[0]
        self.wp = dev.to_dev(np.ascontiguousarray(W.view(np.uint32).T))
        self.nbytes = self.wp.nbytes
        self.k4, self.kqb = k4, kqb

    def append(self, cl, nc, xq, xs, y, ystride, acc=0, rpw=None):
        getattr(self.k4, "gemv_bf16p_%d" % nc).append(cl, ((self.rows + 15) // 16,), (128,), [
            self.wp, self.rows, self.K, xq, xs, y, ystride, acc])

    def gemmb(self, cl, T, xb, y, ystride, acc=0, *_base_args):
        self.kqb.gemm_bf16.append(cl, ((T + 63) // 64, (self.rows + 255) // 256), (128,), [
            self.wp, self.rows, self.K, xb, T, T, y, ystride, acc])

    def fgemv(self, kp, cl, nc, x, y, ystride, acc=0):
        getattr(kp, "gemvf_bf16p_%d" % nc).append(cl, ((self.rows + 15) // 16,), (128,), [
            self.wp, self.rows, self.K, x, y, ystride, acc])

    def pgemm(self, kp, cl, T, X, y, ystride, acc=0):
        kp.gemmp_bf16.append(cl, ((T + 63) // 64, (self.rows + 127) // 128), (128,), [
            self.wp, self.rows, self.K, X, T, y, ystride, acc])


class Mat8P(M.Mat8):
    """Q8_0 matrices (qwen35moe.Mat8) with the precise products of qwen4p.cl"""

    def __init__(self, dev, ty, parts, K, pack_prompt="0"):
        super().__init__(dev, ty, parts, K)
        self.dual_decode = (self.rows >= 2048 and self.rows % 2 == 0
                            and os.environ.get("KINDI_ARC_Q4_DUAL_DECODE", "0") == "1")
        self.prompt_qs, self.prompt_d, self.prompt_rows = self.p["QS"], self.p["D"], 0
        if pack_prompt != "0" and K % 32 == 0:
            self.pack_prompt(dev, parts, pack_prompt)

    def pack_prompt(self, dev, parts, pack_prompt):
        K = self.K
        packed_rows = (self.rows + 15) // 16 * 16
        if pack_prompt in ("scale", "fp16-scale"):
            scales = np.zeros((K // 32, packed_rows), dtype=np.uint16)
            first = 0
            for raw, rows in parts:
                blocks = np.frombuffer(raw, np.uint8).reshape(rows, K // 32, M.BLOCK8)
                planes = np.ascontiguousarray(blocks[..., :2]).view(np.uint16).reshape(rows, -1)
                scales[:, first:first + rows] = planes.T
                first += rows
            self.prompt_d = dev.to_dev(scales)
            self.nbytes += self.prompt_d.nbytes
            if pack_prompt == "scale":
                self.prompt_rows = packed_rows
                return
        half_codes = pack_prompt in ("fp16", "fp16-scale")
        codes_per_word = 2 if half_codes else 4
        qs = np.zeros((K // codes_per_word, packed_rows), dtype=np.uint32)
        first = 0
        for raw, rows in parts:
            codes = np.ascontiguousarray(M.planes8(raw, rows, K)["QS"])
            if half_codes:
                codes = codes.view(np.int8).astype(np.float16)
            qs[:, first:first + rows] = codes.view(np.uint32).reshape(rows, -1).T
            first += rows
        prompt_qs = dev.alloc(qs.nbytes)
        try:
            dev.upload(prompt_qs, qs)
        except (ze.ZeError, MemoryError):
            dev.free(prompt_qs)
            raise
        self.prompt_qs, self.prompt_rows = prompt_qs, packed_rows
        self.nbytes += prompt_qs.nbytes

    def fgemv(self, kp, cl, nc, x, y, ystride, acc=0):
        if nc == 1 and self.dual_decode:
            kernel, rows_per_group = kp.gemvf_q80_dual, 8
        else:
            kernel, rows_per_group = getattr(kp, "gemvf_q80_%d" % nc), 4
        groups = (self.rows + rows_per_group - 1) // rows_per_group
        kernel.append(cl, (groups,), (64,), [self.p["QS"], self.p["D"], self.rows, self.K, x, y, ystride, acc])

    def pgemm(self, kp, cl, T, X, y, ystride, acc=0):
        kp.gemmp_q80.append(cl, ((T + 63) // 64, (self.rows + 127) // 128), (128,), [
            self.p["QS"], self.p["D"], self.rows, self.K, X, T, y, ystride, acc])


class _GDNKernels(object):
    """gdn.cl's kernels with the gated norm replaced by qwen4.cl's sigmoid one"""

    def __init__(self, kg, k4):
        self._kg, self._k4 = kg, k4

    def __getattr__(self, name):
        if name == "k_gdn_norm":
            return self._k4.k_gdn_norm_sig
        return getattr(self._kg, name)


class _Snap(list):
    """a copy of the recurrent states (the device buffers) and the n-gram context ids"""
    ctx = None


class Model(M.Model):
    def _convpf(self):
        if Q.CONVPF_ENV is not None:
            return Q.CONVPF_ENV == "1"
        return getattr(self.dev, "device_id", None) == 0xe223

    def __init__(self, path, ctx=65536, dev=None, mtp=False, log=print):
        t0 = time.time()
        self.dev = dev = dev or ze.Device()
        files = shards(path)
        gs = [GGUF(p) for p in files]
        self.g = gs[0]
        kv = self.g.kv
        if kv.get("general.architecture") != "qwen4exp":
            raise ValueError("not a qwen4exp file")
        a = lambda k: kv["qwen4exp." + k]             # noqa: E731
        self.nextn = 0
        self.L = a("block_count")
        self.H = a("embedding_length")
        self.E, self.NU = a("expert_count"), a("expert_used_count")
        self.FE, self.FS = a("expert_feed_forward_length"), a("expert_shared_feed_forward_length")
        self.F = max(self.FE, self.FS)
        self.interval = a("full_attention_interval")
        self.NH, self.NKV, self.HD = a("attention.head_count"), a("attention.head_count_kv"), a("attention.key_length")
        self.RD, self.base = a("rope.dimension_count"), a("rope.freq_base")
        self.eps = float(a("attention.layer_norm_rms_epsilon"))
        self.NK, self.DK, self.NV = a("ssm.group_count"), a("ssm.state_size"), a("ssm.time_step_rank")
        self.DV = a("ssm.inner_size") // self.NV
        self.C = 2 * self.NK * self.DK + self.NV * self.DV
        self.HC, self.LR = a("hyper_connection.count"), a("hyper_connection.low_rank")
        self.NI, self.DI = a("attention.indexer.head_count"), a("attention.indexer.key_length")
        self.QSA = int(a("attention.indexer.top_k"))
        ratios = [int(r) for r in a("attention.compress_ratios") if int(r)]
        self.RA = ratios[0] if ratios else 4
        self.KB = self.QSA // self.RA
        self.ple_layers = [int(x) for x in a("ple.layers")]
        self.ple_n, self.ple_heads = a("ple.ngram_size"), a("ple.heads_per_ngram")
        self.ple_eos, self.ple_kernel = a("ple.eos_token_id"), a("ple.conv_kernel")
        self.ple_mult = np.array(a("ple.layer_multipliers"), dtype=np.int64)
        self.ple_off = np.array(a("ple.head_offsets"), dtype=np.int64)
        self.ple_size = np.array(a("ple.head_vocab_sizes"), dtype=np.int64)
        assert self.HD == 256 and self.DI == 128 and self.DK == 128 and self.DV == 128, "head sizes"
        assert self.H % 256 == 0 and self.LR % 256 == 0 and self.FE % 256 == 0 and self.FS % 256 == 0
        assert self.NI <= 8 and self.RD % 16 == 0 and self.NH % self.NKV == 0
        assert all(r == self.RA for r in ratios), ratios
        assert Q.GDN_SCAN, "the Qwen4 engine needs the Gated DeltaNet scan kernels (KINDI_ARC_GDN=scan)"
        self.HCH = self.HC * self.H
        self.ctx = ctx
        chunk_override = os.environ.get("KINDI_ARC_TP")
        self.prompt_chunk = M.MOE_TP if chunk_override is None else int(chunk_override)
        b70 = getattr(dev, "device_id", None) == 0xe223
        self.fhs = [open(p, "rb") for p in files]
        self.mms = [mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) for f in self.fhs]
        self.mm = self.mms[0]
        self.t = {}
        for i, g in enumerate(gs):
            self.t.update({n: (ne, ty, g.data_start + off, i) for n, ne, ty, off in g.tensors})
        self.k = dev.build(Q.CL, "-DMAXQ=%d" % (Q.TMAX * self.NH // self.NKV))
        self.kqm = dev.build(KQ.KQ_CL)
        self.kqb = dev.build(KQ.KQ_CL, "-ze-opt-large-register-file")
        self.ka = dev.build(Q.ATTN_CL, Q.attn_options(fax=self._fax()))
        self.k4 = dev.build(Q4_CL)
        self.hc_write4 = None
        write4 = os.environ.get("KINDI_ARC_Q4_HC_WRITE4")
        if b70 and write4 in (None, "1"):
            try:
                self.hc_write4 = dev.build(HC_WRITE_CL).k_hc_write4
            except ze.ZeError:
                if write4 == "1":
                    raise
            if log and self.hc_write4 is not None:
                log("arc: Qwen4 prompt residual writes use four-value vectors")
        self.k4l = dev.build(Q4_CL, LRF) if QSA8 else None
        self.kp = dev.build(QP_CL, LRF) if PREC else None
        self._xa = None                # the precise path: the fp32 rows the next product reads
        self.kg = _GDNKernels(dev.build(Q.GDN_CL, LRF), self.k4)
        fuse_gdn = os.environ.get("KINDI_ARC_Q4_GDN_CONV_PREP")
        self.gdn_conv_prep = None
        if self._convpf() and (fuse_gdn == "1" or (fuse_gdn is None and b70)):
            try:
                self.gdn_conv_prep = self.kg.k_gdn_conv_prep
            except ze.ZeError:
                if fuse_gdn == "1":
                    raise
        self.expert_int8 = os.environ.get("KINDI_ARC_Q4_EXPERT_INT8", "0")
        if self.expert_int8 not in ("0", "up", "down", "both"):
            raise ValueError("KINDI_ARC_Q4_EXPERT_INT8 must be 0, up, down, or both")
        if self.expert_int8 != "0" and (not PREC or PEXP or M.BTE != 32):
            raise ValueError("Qwen4 INT8 experts require precise dense, fast experts and 32-row tiles")
        wide_experts = os.environ.get("KINDI_ARC_Q4_BTE64", "0") == "1"
        if wide_experts and (not PREC or PEXP or self.expert_int8 != "0"):
            raise ValueError("Qwen4 64-row expert tiles require precise dense and BF16 expert products")
        self.expert_pairs = 64 if wide_experts else M.BTE
        self.moe_options = (M.MOE_OPT + " -DBTE=64").strip() if wide_experts else M.MOE_OPT
        self.km = dev.build(M.MOE_CL, self.moe_options)
        self.kmi = dev.build(MOEI_CL, LRF) if self.expert_int8 != "0" else None
        self.swiglu_gather = None
        gather = os.environ.get("KINDI_ARC_Q4_SWIGLU_GATHER", "auto")
        auto_gather = gather == "auto" and b70 and PREC and self.expert_int8 == "0"
        if not PEXP and self.expert_int8 not in ("down", "both") and (gather == "1" or auto_gather):
            try:
                self.swiglu_gather = dev.build(SWIGLU_GATHER_CL).k_swiglu_gather_b
            except ze.ZeError:
                if gather == "1":
                    raise
            if log and self.swiglu_gather is not None:
                log("arc: Qwen4 fused BF16 expert activation gather enabled")
        q8_override = os.environ.get("KINDI_ARC_Q4_Q8_SPLIT")
        bf16_override = os.environ.get("KINDI_ARC_Q4_BF16_SPLIT")
        auto_split = b70 and PREC and PDENSE
        self.q8_split = q8_override == "1" or (q8_override is None and auto_split)
        self.q8_pack = os.environ.get("KINDI_ARC_Q4_Q8_PACK", "0") if self.q8_split else "0"
        if self.q8_pack not in ("0", "1", "fp16", "scale", "fp16-scale"):
            raise ValueError("KINDI_ARC_Q4_Q8_PACK must be 0, 1, fp16, scale, or fp16-scale")
        self.bf16_split = bf16_override == "1" or (bf16_override is None and auto_split)
        self.q4_split_rows = 64 if os.environ.get("KINDI_ARC_Q4_SPLIT_WG64", "0") == "1" else 128
        split_options = LRF + " -DQ4_SPLIT_SUBGROUPS=4" if self.q4_split_rows == 64 else LRF
        block2_override = os.environ.get("KINDI_ARC_Q4_SPLIT_BLOCK2")
        tile_override = os.environ.get("KINDI_ARC_Q4_Q8_TILE64")
        auto_wide = (auto_split and self.q8_split and self.q4_split_rows == 128 and self.q8_pack == "0"
                     and block2_override is None and tile_override is None)
        hi_option = (" -DQ4_Q8_HI_ONLY=1" if self.q8_split
                     and os.environ.get("KINDI_ARC_Q4_Q8_HI_ONLY", "0") == "1" else "")
        split_options += hi_option
        if block2_override == "1":
            split_options += " -DQ4_SPLIT_BLOCK2=1"
        self.q8_tile_tokens = 64 if self.q8_split and tile_override == "1" else 32
        if self.q8_tile_tokens == 64:
            split_options += " -DQ4_Q8_TOKENS=64"
        if self.q8_pack in ("fp16", "fp16-scale"):
            split_options += " -DQ4_Q8_PACK_HALF=1"
        if self.q8_pack in ("scale", "fp16-scale"):
            split_options += " -DQ4_Q8_PACK_SCALE=1"
        if (self.q8_pack in ("fp16", "fp16-scale")
                and os.environ.get("KINDI_ARC_Q4_Q8_WIDE_WEIGHT_LOAD", "0") == "1"):
            split_options += " -DQ4_Q8_WIDE_WEIGHT_LOAD=1"
        self.kq8 = None
        if auto_wide:
            try:
                self.kq8 = dev.build(Q8_CL, LRF + " -DQ4_SPLIT_BLOCK2=1 -DQ4_Q8_TOKENS=64" + hi_option)
                self.q8_tile_tokens = 64
            except ze.ZeError:
                pass  # Older binary sets may only contain the 32-token product.
        if self.kq8 is None and (self.q8_split or self.bf16_split):
            try:
                self.kq8 = dev.build(Q8_CL, split_options)
            except ze.ZeError:
                if q8_override == "1" or bf16_override == "1" or self.q8_pack != "0" or split_options != LRF:
                    raise
                self.q8_split = self.bf16_split = False
        self.q8_shape_products = {}
        self.q8_shape_exact_tiles = os.environ.get("KINDI_ARC_Q4_Q8_EXACT_TILES", "0") == "1"
        if (b70 and self.q8_pack == "fp16" and block2_override == "1" and self.q8_tile_tokens == 64
                and self.q4_split_rows == 128 and not hi_option):
            self._load_q8_shape_products(log)
        auto_pack = (auto_wide and self.kq8 is not None and not hi_option
                     and "KINDI_ARC_Q4_Q8_PACK" not in os.environ
                     and os.environ.get("KINDI_ARC_Q4_Q8_WIDE_WEIGHT_LOAD", "0") != "1")
        self._prompt_pack_plan = [] if auto_pack else None
        # With at most KB complete blocks, selection keeps all of them and ignores their scores.
        skip_prefix = os.environ.get("KINDI_ARC_Q4_QSA_SKIP_PREFIX", "0") == "1"
        self.first_scored_pos = (self.KB + 1) * self.RA - 1 if skip_prefix else 0
        histogram = os.environ.get("KINDI_ARC_Q4_QSA_HISTOGRAM")
        self.qsa_topk = self.k4.k_qsa_topk
        if histogram == "1" or (histogram is None and b70):
            try:
                self.qsa_topk = self.k4.k_qsa_topk_split
            except ze.ZeError:
                if histogram == "1":
                    raise
        self.qsa_score_rows = {}
        if b70 and PREC and self.NI == 4 and os.environ.get("KINDI_ARC_Q4_QSA_SCORE_ROWS", "1") == "1":
            for width in (1, 2):
                try:
                    self.qsa_score_rows[width] = dev.build(QSA_SCORE_CL, "-DSCORE_ROWS=%d" % width).k_qsa_score_rows
                except ze.ZeError:
                    continue
            if log and self.qsa_score_rows:
                log("arc: Qwen4 four-head QSA score kernels for %s rows" % sorted(self.qsa_score_rows))

        # the two tables that stay in the file: token rows (Q8_0) and the n-gram rows (IQ4_NL), decoded per call
        self.V = self.t["output.weight"][0][1]
        self.emb = self._table("token_embd.weight")
        self.ple_tab = self._table("per_layer_token_embd.weight") if self.ple_layers else None
        packed_override = os.environ.get("KINDI_ARC_Q4_EMB_GPU")
        self.ke = None
        if packed_override == "1" or (packed_override is None and b70):
            try:
                self.ke = dev.build(EMB_CL)
            except ze.ZeError:
                if packed_override == "1":
                    raise
        self.out = self.mat(["output.weight"])
        self.ohc = self._hc("output_hc")
        self.layers = []
        for l in range(self.L):
            self.layers.append(self.layer(l))
            if log and (l + 1) % 10 == 0:
                log("arc: %d / %d layers, %.2f GB on the card, %.0f s" % (l + 1, self.L, dev.allocated / 1e9,
                                                                          time.time() - t0))
        self.mtp = None
        self.ple_ctx = None
        self._sparse = False
        self._try_q8_pack(chunk_override, log)
        if (auto_split and self.kq8 is not None and self.q8_pack == "0"
                and (q8_override is None or bf16_override is None) and not fitctx.fits_buffers(self)):
            # Allow the original context plan whenever automatically selected scratch will not fit it.
            self.q8_split, self.bf16_split = q8_override == "1", bf16_override == "1"
            if not (self.q8_split or self.bf16_split):
                self.kq8 = None
        self.ctx = fitctx.fit(self, self.ctx, log=log, name=os.path.basename(path))
        split_queries = os.environ.get("KINDI_ARC_Q4_QSA_SPLIT_Q", "auto")
        self.qsa_split_q = (PREC and self.kq8 is not None and self.NH == 8 * self.NKV
                            and self.NH * self.HD <= self.HCH
                            and (split_queries == "1" or split_queries == "auto" and b70))
        if b70 and chunk_override is None:
            preferred = 3072 if self.q8_split and self.bf16_split else 2048
            fitted = fitctx.fit_prompt_chunk(self, preferred)
            if fitted == self.prompt_chunk and preferred == 3072:
                fitted = fitctx.fit_prompt_chunk(self, 2048)
            self.prompt_chunk = fitted
        self._buffers()
        self._decode_io = None
        if (getattr(dev, "device_id", None) == 0xe223 and
                os.environ.get("KINDI_ARC_Q4_DECODE_IO", "0") == "1"):
            self._init_decode_io()
        if log and self._decode_io is not None:
            log("arc: Qwen4 single-token input and output use the recorded command list")
        self.graphs = {}
        if log:
            if self.qsa_split_q:
                log("arc: Qwen4 split attention reuses packed queries")
            if self._convpf():
                log("arc: Qwen4 parallel prompt convolution enabled")
                if self.gdn_conv_prep is not None:
                    log("arc: Qwen4 fused Gated DeltaNet convolution and preparation enabled")
            log("arc: %s loaded: %.2f GB on the card in %.0f s (Qwen4: %d streams, QSA over %d positions, "
                "prompt chunk %d, packed embeddings %s, Q8_0 split tile %d, BF16 split %s)" % (
                    os.path.basename(path), dev.allocated / 1e9, time.time() - t0, self.HC, self.QSA, self.prompt_chunk,
                    "on" if self.ke is not None else "off", self.q8_tile_tokens if self.q8_split else 0,
                    "on" if self.bf16_split else "off"))

    def _load_q8_shape_products(self, log):
        if os.environ.get("KINDI_ARC_Q4_Q8_SHAPE_TILES", "1") == "0":
            return
        for shape, options in Q8_SHAPE_OPTIONS.items():
            try:
                self.q8_shape_products[shape] = self.dev.build(Q8_SHAPE_CL, options).gemmp_q80_split
            except ze.ZeError:
                continue  # An older binary package may omit one or both optional shapes.
        if log and self.q8_shape_products:
            log("arc: Qwen4 shape-specific packed Q8 prompt tiles enabled")

    def _try_q8_pack(self, chunk_override, log):
        planned, self._prompt_pack_plan = self._prompt_pack_plan, None
        if not planned:
            return
        extra = sum(2 * matrix.K * ((matrix.rows + 15) // 16 * 16) for matrix, _ in planned)
        original_chunk = self.prompt_chunk
        if chunk_override is None:
            self.prompt_chunk = max(original_chunk, 3072)
        try:
            fits = fitctx.fits_buffers(self, extra)
        finally:
            self.prompt_chunk = original_chunk
        if not fits:
            if log:
                log("arc: FP16-packed Q8 would exceed the requested context and workspace budget")
            return
        try:
            options = LRF + " -DQ4_SPLIT_BLOCK2=1 -DQ4_Q8_TOKENS=64 -DQ4_Q8_PACK_HALF=1"
            module = self.dev.build(Q8_CL, options)
            for matrix, names in planned:
                matrix.pack_prompt(self.dev, [(self.raw(n), self.t[n][0][1]) for n in names], "fp16")
        except (ze.ZeError, MemoryError):
            for matrix, _ in planned:
                buf = matrix.prompt_qs
                if buf is not matrix.p["QS"]:
                    self.dev.free(buf)
                    matrix.nbytes -= buf.nbytes
                    matrix.prompt_qs, matrix.prompt_rows = matrix.p["QS"], 0
            if log:
                log("arc: using the original Q8 prompt weights after packed Q8 setup failed")
            return
        self.kq8 = module
        self.q8_pack, self.q8_tile_tokens = "fp16", 64
        self._load_q8_shape_products(log)
        if log:
            log("arc: FP16-packed Q8 selected after preserving the requested context")

    # ---------------------------------------------------------------- loading
    def raw(self, name):
        ne, ty, off, f = self.t[name]
        return self.mms[f][off:off + QQ.nbytes(ty, int(np.prod(ne)))]

    def f32(self, name):
        ne, ty, off, f = self.t[name]
        n = int(np.prod(ne))
        return self.dev.to_dev(np.ascontiguousarray(QQ.decode(ty, self.raw(name), n), np.float32))

    def _table(self, name):
        """(rows as a uint8 view [rows][row bytes] of the file, type, row values)"""
        ne, ty, off, f = self.t[name]
        rb = QQ.nbytes(ty, ne[0])
        return np.frombuffer(self.mms[f], np.uint8, count=rb * ne[1], offset=off).reshape(ne[1], rb), ty, ne[0]

    @staticmethod
    def _rows(tab, idx):
        """rows idx of a table, decoded to fp32 [len(idx), row values]"""
        rows, ty, n = tab
        idx = np.asarray(idx, np.int64).reshape(-1)
        return QQ.decode(ty, np.ascontiguousarray(rows[idx]), n * len(idx)).reshape(len(idx), n)

    def mat(self, names):
        groups, out, col = [], [], 0
        for n in names:
            ne, ty = self.t[n][:2]
            if groups and groups[-1][0] == ty:
                groups[-1][1].append(n)
            else:
                groups.append((ty, [n], col))
            col += ne[1]
        K = self.t[names[0]][0][0]
        prompt_eligible = names != ["output.weight"] and K <= self.HCH
        for ty, group, c0 in groups:
            parts = [(self.raw(n), self.t[n][0][1]) for n in group]
            if ty == BF16:
                m = MatBF(self.dev, parts, K, self.k4, self.kqb)
            elif ty == M.Q8_0:
                pack_prompt = self.q8_pack if prompt_eligible else "0"
                m = Mat8P(self.dev, ty, parts, K, pack_prompt=pack_prompt)
                if self._prompt_pack_plan is not None and prompt_eligible and K % 32 == 0:
                    self._prompt_pack_plan.append((m, group))
            else:
                m = Q.Mat(self.dev, ty, parts, K)
            out.append((m, c0))
        return out if len(names) > 1 else out[0]

    def _hc(self, pre):
        """a mixer's weights: (norm [HC H], down (| inject) product, up product)"""
        down = pre + ("_down_inject.weight" if pre + "_down_inject.weight" in self.t else "_down.weight")
        d, u = self.mat([down]), self.mat([pre + "_up.weight"])
        assert d[0].K == self.HCH and u[0].K == self.LR and u[0].rows == self.HCH, pre
        assert d[0].rows in (self.LR, self.LR + self.HC), (pre, d[0].rows)
        return (self.f32(pre + "_norm.weight"), d, u)

    def layer(self, l, attn=None):
        p = "blk.%d." % l
        Lr = {"attn_norm": HC_IN, "ffn_norm": HC_IN,
              "attn": (l + 1) % self.interval == 0 if attn is None else attn}
        Lr["hca"], Lr["hcf"] = self._hc(p + "hc_attn"), self._hc(p + "hc_ffn")
        if Lr["attn"]:
            names = [p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "indexer.q_proj.weight",
                     p + "indexer.k_proj.weight"]
            assert self.t[names[0]][0][1] == self.NH * 2 * self.HD, "attn_q: q | gate per head"
            assert self.t[names[3]][0][1] == self.NI * self.DI and self.t[names[4]][0][1] == self.DI
            Lr["qn"], Lr["kn"] = self.f32(p + "attn_q_norm.weight"), self.f32(p + "attn_k_norm.weight")
            Lr["iqn"], Lr["ikn"] = self.f32(p + "indexer.q_norm.weight"), self.f32(p + "indexer.k_norm.weight")
            Lr["o"] = self.mat([p + "attn_output.weight"])
        else:
            # attn_qkv_gate = qkv | z, ssm_beta_alpha = beta | alpha: the qwen35 engine's qkv | z | beta | alpha
            names = [p + "attn_qkv_gate.weight", p + "ssm_beta_alpha.weight"]
            assert self.t[names[0]][0][1] == self.C + self.NV * self.DV and self.t[names[1]][0][1] == 2 * self.NV
            Lr["cw"] = self.f32(p + "ssm_conv1d.weight")
            Lr["ssm_a"], Lr["dtb"] = self.f32(p + "ssm_a"), self.f32(p + "ssm_dt.bias")
            Lr["nw"] = self.f32(p + "ssm_norm.weight")
            Lr["o"] = self.mat([p + "ssm_out.weight"])
        Lr["in"] = self.mat(names)
        Lr["ws"] = sum(m.rows for m, _ in Lr["in"])
        rw = QQ.decode(self.t[p + "ffn_gate_inp.weight"][1], self.raw(p + "ffn_gate_inp.weight"),
                       self.E * self.H).reshape(self.E, self.H)
        sg = QQ.decode(self.t[p + "ffn_gate_inp_shexp.weight"][1], self.raw(p + "ffn_gate_inp_shexp.weight"),
                       self.H).reshape(1, self.H)
        Lr["router"] = self.dev.to_dev(np.ascontiguousarray(np.concatenate([rw, sg]), np.float32))
        ng, nu, nd = (self.t[p + n] for n in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"))
        assert ng[1] == nu[1], (ng[1], nu[1])
        assert tuple(ng[0]) == (self.H, self.FE, self.E) and tuple(nd[0]) == (self.FE, self.H, self.E)
        Lr["egu"] = M.ExpMat(self.dev, ng[1], [self.raw(p + "ffn_gate_exps.weight"),
                                               self.raw(p + "ffn_up_exps.weight")], self.FE, self.H, self.E,
                             self.moe_options)
        Lr["edn"] = M.ExpMat(self.dev, nd[1], [self.raw(p + "ffn_down_exps.weight")], self.H, self.FE, self.E,
                             self.moe_options)
        Lr["sgu"] = self.mat([p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"])
        Lr["sdn"] = self.mat([p + "ffn_down_shexp.weight"])
        if l in self.ple_layers:
            q = p + "ple_"
            assert self.t[q + "key.weight"][0][1] == self.HCH and self.t[q + "value.weight"][0][1] == self.H
            cne = self.t[q + "conv1d.weight"][0]
            assert tuple(cne) == (self.ple_kernel, self.HCH), cne
            Lr["ple"] = {"kv": self.mat([q + "key.weight", q + "value.weight"]), "nk": self.f32(q + "norm_key.weight"),
                         "nq": self.f32(q + "norm_query.weight"), "nc": self.f32(q + "norm_conv.weight"),
                         "cw": self.f32(q + "conv1d.weight"), "K": self.t[q + "key.weight"][0][0]}
        return Lr

    def _buffers(self):
        super()._buffers(swiglu_buffer=self.swiglu_gather is None)
        d, H, HCH = self.dev, self.H, self.HCH
        T = self.TB
        f = lambda n: d.alloc(4 * n)                  # noqa: E731
        # the product inputs are as wide as the streams (HC H) here
        for b in (self.xq, self.xs, self.xb):
            d.free(b)
        self.xq, self.xs, self.xb = d.alloc(T * HCH), f(T * HCH // 256), d.alloc(2 * T * HCH)
        self.R4, self.hn, self.U = f(T * HCH), f(T * HCH), f(T * HCH)
        self.D, self.wr, self.yb, self.ein = f(T * (self.LR + self.HC)), f(T * self.HC), f(T * H), f(T * H)
        self.eraw = self._embedding_buffer(self.emb, T)
        if self.ple_layers:
            P = next(Lr["ple"] for Lr in self.layers if "ple" in Lr)
            self.PK = P["K"]
            self.pein, self.kvo = f(T * self.PK), f(T * (HCH + H))
            self.peraw = self._embedding_buffer(self.ple_tab, T * (self.PK // self.ple_tab[2]))
            self.gv, self.gvn = f(T * HCH), f(T * HCH)
            self.plest = f((self.ple_kernel - 1) * self.ple_n * HCH)
            d.fill(self.plest, 0)
            self.cs.append(self.plest)                 # (saved, loaded and reset with the conv states)
        nA = sum(1 for Lr in self.layers if Lr["attn"])
        nbk = self.ctx // self.RA + 1
        self.qi = f(T * self.NI * self.DI)
        self.RK = [f(self.ctx * self.DI) for _ in range(nA)]
        self.BK = [f(nbk * self.DI) for _ in range(nA)]
        for b in self.RK + self.BK:
            d.fill(b, 0)
        self.scs = nbk
        self.sc = f(T * nbk)
        self.sel = d.alloc(4 * T * self.KB)
        self.qpart = f(max(Q.TMAX * NS_DEC, T * NS_PF) * self.NH * (self.HD + 2))
        self.ef = f((T if PREC else Q.TMAX) * self.NU * self.FE)   # the experts' SwiGLU rows in fp32
        if PREC:
            self.mid = f(T * self.LR)                  # the mixers' low-rank rows (fp32)
            self.sswf = f(T * self.FS)                 # the shared expert's SwiGLU rows (fp32)
            self.xgf = f(T * self.NU * max(self.H, self.FE))   # the experts' gathered fp32 rows (prompt chunks)
        if self.kmi is not None:
            self.exsums = d.alloc(4 * max(T * H, T * self.NU * self.FE) // 32)
        if self.kq8 is not None:
            self.q8_lo = d.alloc(2 * T * HCH)
        if self.bf16_split:
            self.bf16_lo2 = d.alloc(2 * T * HCH)

    def reset(self):
        super().reset()
        self.ple_ctx = None

    def save_states(self, snap=None):
        s = super().save_states(snap)
        s = s if isinstance(s, _Snap) else _Snap(s)
        s.ctx = None if self.ple_ctx is None else np.array(self.ple_ctx)
        return s

    def load_states(self, snap):
        super().load_states(snap)
        self.ple_ctx = None if snap.ctx is None else np.array(snap.ctx)

    # ---------------------------------------------------------------- recording
    def _acts(self, cl, T, x, n):
        if PREC:
            self._xa = x               # the precise products read the fp32 rows themselves
            return
        super()._acts(cl, T, x, n)

    def _mm(self, cl, m, T, y, ystride, acc=0):
        if not PREC:
            return super()._mm(cl, m, T, y, ystride, acc)
        assert hasattr(m, "pgemm"), "no precise product for weight type %r" % (m.ty,)
        if not PDENSE:                 # the fast product on the fp32 rows _xa, converted for it
            n = T * m.K
            if T > Q.TMAX:
                self.kqm.k_tobf16.append(cl, ((n + 255) // 256,), (256,), [self._xa, np.int64(n), self.xb])
                m.gemmb(cl, T, self.xb, y, ystride, acc)
            else:
                self.k.k_quant.append(cl, ((n // 256 + 3) // 4,), (64,), [self._xa, n // 256, self.xq, self.xs])
                m.append(cl, T, self.xq, self.xs, y, ystride, acc)
            return
        if T > Q.TMAX and self.q8_split and isinstance(m, Mat8P) and m.K % 32 == 0 and m.K <= self.HCH:
            n = T * m.K
            self.kq8.k_q80_split.append(cl, ((n + 255) // 256,), (256,), [self._xa, n, self.xb, self.q8_lo])
            rows = self.q4_split_rows
            tile = self.q8_tile_tokens
            product = self.kq8.gemmp_q80_split
            wide_tail = self.q8_shape_exact_tiles and T in (2043, 2048)
            if self.q8_shape_products and m.prompt_rows and (T >= 2048 or wide_tail):
                shape = (m.rows, m.K)
                candidate = None
                if shape == (260, 8192):
                    candidate = (64, 64)
                elif shape == (8192, 256) or (T >= 3072 and shape in ((9216, 2048), (12288, 2048), (2048, 4096))):
                    candidate = (128, 128)
                elif self.q8_shape_exact_tiles:
                    if wide_tail and ((not acc and shape in ((9216, 2048), (12288, 2048))) or (
                            acc and shape == (2048, 4096))):
                        candidate = (128, 128)
                    elif not acc and (wide_tail or T == 3072) and shape == (8192, 2048):
                        candidate = (128, 128)
                if candidate in self.q8_shape_products:
                    tile, rows = candidate
                    product = self.q8_shape_products[candidate]
            product.append(cl, ((T + tile - 1) // tile, (m.rows + rows - 1) // rows), (rows,),
                [m.prompt_qs, m.prompt_d, m.rows, m.K, self.xb, self.q8_lo, T, y, ystride, acc, m.prompt_rows])
        elif T > Q.TMAX and self.bf16_split and isinstance(m, MatBF) and m.K % 32 == 0 and m.K <= self.HCH:
            n = T * m.K
            self.kq8.k_bf16_split.append(cl, ((n + 255) // 256,), (256,),
                [self._xa, n, self.xb, self.q8_lo, self.bf16_lo2])
            rows = self.q4_split_rows
            self.kq8.gemmp_bf16_split.append(cl, ((T + 31) // 32, (m.rows + rows - 1) // rows), (rows,),
                [m.wp, m.rows, m.K, self.xb, self.q8_lo, self.bf16_lo2, T, y, ystride, acc])
        elif T > Q.TMAX:
            m.pgemm(self.kp, cl, T, self._xa, y, ystride, acc)
        else:
            m.fgemv(self.kp, cl, T, self._xa, y, ystride, acc)

    def _norm_in(self, cl, T, h, w, prompt=True):
        if w is HC_IN:                 # the branch input rows are already in xq / xs / xb / xf (k_hc_mix)
            self._xa = self.xf
            return
        super()._norm_in(cl, T, h, w, prompt)

    def _ffn_in(self, cl, Lr, T, h, xb):
        return                         # (k_hc_mix made them)

    def _hc_pre(self, cl, hcw, T, src, inject=True, prompt=True):
        """the mixer of a branch on the streams src [T][HC H]: the branch input rows -> xf, xq / xs (and xb for a
        prompt chunk); with inject the write gates -> wr and yb = 0 (the branch writes its output there)"""
        k4, H, HC, HCH = self.k4, self.H, self.HC, self.HCH
        nw, (down, _), (up, _) = hcw
        if PREC:
            k4.k_hc_rms.append(cl, (T * HC,), (H // 16,), [src, nw, self.eps, H, HC, self.hn, None, None, None])
            self._xa = self.hn
            self._mm(cl, down, T, self.D, down.rows)
            k4.k_hc_midf.append(cl, ((T * self.LR + 255) // 256,), (256,), [self.D, down.rows, self.LR, HC, T,
                                                                            self.mid, self.wr if inject else None])
            self._xa = self.mid
            self._mm(cl, up, T, self.U, HCH)
            nb = H // 256
            k4.k_hc_mix.append(cl, ((T * nb + 3) // 4,), (64,), [self.U, self.hn, H, HC, T, self.xf, None, None,
                                                                 None, self.yb if inject else None])
            self._xa = self.xf
            return
        xb = self._xb(T) if prompt else None
        k4.k_hc_rms.append(cl, (T * HC,), (H // 16,), [src, nw, self.eps, H, HC, self.hn, self.xq, self.xs, xb])
        self._mm(cl, down, T, self.D, down.rows)
        nbr = self.LR // 256
        k4.k_hc_mid.append(cl, ((T * nbr + 3) // 4,), (64,), [self.D, down.rows, self.LR, HC, T, self.xq, self.xs,
                                                              xb, self.wr if inject else None])
        self._mm(cl, up, T, self.U, HCH)
        nb = H // 256
        k4.k_hc_mix.append(cl, ((T * nb + 3) // 4,), (64,), [self.U, self.hn, H, HC, T, self.xf, self.xq, self.xs,
                                                             xb, self.yb if inject else None])

    def _ffn(self, cl, Lr, T, h):
        """the MoE (h += its output); decode calls with FACT: the Q4_K experts on fp32 activations"""
        if PREC:
            return self._ffn_p(cl, Lr, T, h)
        if T > Q.TMAX or not FACT or Lr["egu"].ty != KQ.Q4_K or Lr["edn"].ty != KQ.Q4_K:
            return super()._ffn(cl, Lr, T, h)
        k, km, k4, H, FE = self.k, self.km, self.k4, self.H, self.FE
        km.k_gemv_f32t.append(cl, ((self.LS + 3) // 4, (T + 7) // 8), (64,), [Lr["router"], self.LS, H, self.xf,
                                                                           T, self.lg, self.LS])
        km.k_topk.append(cl, (T,), (self.E,), [self.lg, self.LS, self.E, self.NU, self.eids, self.ewts])
        for m, c0 in Lr["sgu"]:
            self._mm(cl, m, T, self.sgu.at(4 * c0), 2 * self.FS)
        P = T * self.NU
        eg, ed = Lr["egu"], Lr["edn"]
        k4.moe_q4kf.append(cl, ((eg.R + 3) // 4, P), (64,), [eg.p["QS"], eg.p["HD"], eg.R, eg.K, self.eids, self.NU,
                                                            self.xf, self.egu, 2 * FE])
        k4.k_swiglu_f.append(cl, ((P * FE + 255) // 256,), (256,), [self.egu, FE, P, self.ef])
        k4.moe_q4kf.append(cl, ((ed.R + 3) // 4, P), (64,), [ed.p["QS"], ed.p["HD"], ed.R, ed.K, self.eids, 1,
                                                            self.ef, self.ey, H])
        nb = T * self.FS // 256
        k.k_swiglu_q.append(cl, ((nb + 3) // 4,), (64,), [self.sgu, self.FS, T, self.sxq, self.sxs])
        self._mm_s(cl, Lr["sdn"][0], T, self.sy, H)
        km.k_moe_comb.append(cl, ((T * H + 255) // 256,), (256,), [self.ey, self.ewts, self.NU, self.sy, self.lg,
                                                                   self.LS, self.E, H, T, h])

    def _expert_product_i8(self, cl, mat, tiles, pairs, repeats, activation, scales, out, stride):
        n32 = pairs // repeats * (mat.K // 32)
        self.kqm.k_sx32.append(cl, ((n32 + 255) // 256,), (256,), [activation, n32, self.exsums])
        self.kmi.k_moe_gather_i8.append(cl, (pairs,), (128,), [self.plist, repeats, activation, mat.K, self.xg])
        self.kmi.moe_gemmi_q4k.append(cl, (tiles, (mat.R + 127) // 128), (128,),
            [mat.p["QS"], mat.p["HD"], mat.R, mat.K, self.tiles, self.plist, repeats, self.xg, scales,
             self.exsums, out, stride])

    def _ffn_p(self, cl, Lr, T, h):
        """the MoE on the precise path: fp32 router (as always), the shared expert and the Q4_K experts on fp32 rows
        (decode: moe_q4kf; prompt chunks: the pairs sorted by expert, gathered fp32 rows, moe_gemmp_q4k)"""
        km, k4, kp, H, FE, FS = self.km, self.k4, self.kp, self.H, self.FE, self.FS
        eg, ed = Lr["egu"], Lr["edn"]
        assert eg.ty == KQ.Q4_K and ed.ty == KQ.Q4_K, "the precise path has Q4_K experts only"
        if T > Q.TMAX and M.ROUTER_TILED:
            km.k_gemv_f32r.append(cl, ((self.LS + 31) // 32, (T + 7) // 8), (64,), [Lr["router"], self.LS, H, self.xf,
                                                                                 T, self.lg, self.LS])
        else:
            km.k_gemv_f32t.append(cl, ((self.LS + 3) // 4, (T + 7) // 8), (64,), [Lr["router"], self.LS, H, self.xf,
                                                                               T, self.lg, self.LS])
        km.k_topk.append(cl, (T,), (self.E,), [self.lg, self.LS, self.E, self.NU, self.eids, self.ewts])
        self._xa = self.xf
        for m, c0 in Lr["sgu"]:
            self._mm(cl, m, T, self.sgu.at(4 * c0), 2 * FS)
        P = T * self.NU
        if T > Q.TMAX and not PEXP:   # the fast prompt experts (moe.cl gather + bf16 products)
            mt = (P + self.expert_pairs - 1) // self.expert_pairs + self.E
            km.k_moe_tiles.append(cl, (1,), (self.E,), [self.eids, P, self.E, self.plist, self.tiles])
            if self.expert_int8 in ("up", "both"):
                nb = T * H // 256
                self.kqm.k_quant256.append(cl, ((nb + 3) // 4,), (64,), [self.xf, nb, self.xq, self.xs])
                self._expert_product_i8(cl, eg, mt, P, self.NU, self.xq, self.xs, self.egu, 2 * FE)
            else:
                n = T * H
                self.kqm.k_tobf16.append(cl, ((n + 255) // 256,), (256,), [self.xf, np.int64(n), self.xb])
                km.k_moe_gather.append(cl, (P,), (128,), [self.plist, P, self.NU, self.xb, H, self.xg])
                eg.gemmg(cl, mt, self.tiles, self.plist, self.xg, self.egu, 2 * FE)
            if self.expert_int8 in ("down", "both"):
                nb = P * FE // 256
                k = self.k
                k.k_swiglu_q.append(cl, ((nb + 3) // 4,), (64,), [self.egu, FE, P, self.exq, self.exs])
                self._expert_product_i8(cl, ed, mt, P, 1, self.exq, self.exs, self.ey, H)
            else:
                if self.swiglu_gather is None:
                    self.k.k_swiglu_b.append(cl, ((P * FE // 16 + 255) // 256,), (256,), [self.egu, FE, P, self.exb])
                    km.k_moe_gather.append(cl, (P,), (128,), [self.plist, P, 1, self.exb, FE, self.xg])
                else:
                    self.swiglu_gather.append(cl, (P,), (128,), [self.egu, FE, self.plist, self.xg])
                ed.gemmg(cl, mt, self.tiles, self.plist, self.xg, self.ey, H)
        elif T > Q.TMAX:
            mt = (P + M.BTE - 1) // M.BTE + self.E
            km.k_moe_tiles.append(cl, (1,), (self.E,), [self.eids, P, self.E, self.plist, self.tiles])
            kp.k_gather_f.append(cl, (P,), (128,), [self.plist, P, self.NU, self.xf, H, self.xgf])
            kp.moe_gemmp_q4k.append(cl, (mt, (eg.R + 127) // 128), (128,), [eg.p["QS"], eg.p["HD"], eg.R, eg.K,
                                                                           self.tiles, self.plist, self.xgf, self.egu,
                                                                           2 * FE])
            k4.k_swiglu_f.append(cl, ((P * FE + 255) // 256,), (256,), [self.egu, FE, P, self.ef])
            kp.k_gather_f.append(cl, (P,), (128,), [self.plist, P, 1, self.ef, FE, self.xgf])
            kp.moe_gemmp_q4k.append(cl, (mt, (ed.R + 127) // 128), (128,), [ed.p["QS"], ed.p["HD"], ed.R, ed.K,
                                                                           self.tiles, self.plist, self.xgf, self.ey,
                                                                           H])
        else:
            k4.moe_q4kf.append(cl, ((eg.R + 3) // 4, P), (64,), [eg.p["QS"], eg.p["HD"], eg.R, eg.K, self.eids,
                                                                self.NU, self.xf, self.egu, 2 * FE])
            k4.k_swiglu_f.append(cl, ((P * FE + 255) // 256,), (256,), [self.egu, FE, P, self.ef])
            k4.moe_q4kf.append(cl, ((ed.R + 3) // 4, P), (64,), [ed.p["QS"], ed.p["HD"], ed.R, ed.K, self.eids, 1,
                                                                self.ef, self.ey, H])
        k4.k_swiglu_f.append(cl, ((T * FS + 255) // 256,), (256,), [self.sgu, FS, T, self.sswf])
        self._xa = self.sswf
        self._mm(cl, Lr["sdn"][0], T, self.sy, H)
        km.k_moe_comb.append(cl, ((T * H + 255) // 256,), (256,), [self.ey, self.ewts, self.NU, self.sy, self.lg,
                                                                   self.LS, self.E, H, T, h])

    def _hc_write(self, cl, T, h):
        if self.hc_write4 is not None and T > Q.TMAX:
            self.hc_write4.append(cl, ((self.H + 255) // 256, T, self.HC), (64, 1, 1),
                                  [h, self.yb, self.wr, self.H, self.HC])
            return
        n = T * self.HCH
        self.k4.k_hc_write.append(cl, ((n + 255) // 256,), (256,), [h, self.yb, self.wr, self.H, self.HC, T])

    def _ple(self, cl, Lr, T, h):
        """h += the n-gram embeddings of layer Lr (their rows are in pein, written by the host)"""
        P, k4, H, HC, HCH = Lr["ple"], self.k4, self.H, self.HC, self.HCH
        KS = HCH + H
        self._acts(cl, T, self.pein, self.PK)
        for m, c0 in P["kv"]:
            self._mm(cl, m, T, self.kvo.at(4 * c0), KS)
        k4.k_ple_gate.append(cl, (T * HC,), (H // 16,), [self.kvo, KS, h, P["nk"], P["nq"], P["nc"], self.eps, H, HC,
                                                         self.gv, self.gvn])
        k4.k_ple_conv.append(cl, ((HCH + 255) // 256, T), (256, 1), [self.gvn, self.gv, T, HCH, self.ple_kernel,
                                                                     self.ple_n, self.plest, P["cw"], h])
        k4.k_ple_state.append(cl, ((HCH + 255) // 256,), (256,), [self.gvn, T, HCH, self.ple_kernel, self.ple_n,
                                                                  self.plest])

    def _layer(self, cl, Lr, T, h, prm, ai, gi, hist):
        """one layer on the streams h = R4 [T][HC H]"""
        if "ple" in Lr:
            self._ple(cl, Lr, T, h)
        self._hc_pre(cl, Lr["hca"], T, h)
        self._mixer(cl, Lr, T, self.yb, prm, ai, gi, hist)
        self._hc_write(cl, T, h)
        self._hc_pre(cl, Lr["hcf"], T, h)
        self._ffn(cl, Lr, T, self.yb)
        self._hc_write(cl, T, h)

    def _qsa_keys(self, cl, Lr, T, ai, prm):
        """the indexer of attention layer Lr: its queries -> qi, the raw keys -> RK, the touched blocks' keys -> BK"""
        k4 = self.k4
        qoff = self.NH * 2 * self.HD + 2 * self.NKV * self.HD
        koff = qoff + self.NI * self.DI
        nu = T * (self.NI + 1)
        k4.k_qsa_prep.append(cl, ((nu + 3) // 4,), (64,), [self.proj, Lr["ws"], qoff, koff, self.NI, T, Lr["iqn"],
                                                          self.eps, self.RD, self.rope, prm, self.qi, self.RK[ai],
                                                          self.first_scored_pos])
        nbt = (T + self.RA - 1) // self.RA + 1
        k4.k_qsa_bkey.append(cl, ((nbt + 3) // 4,), (64,), [self.RK[ai], Lr["ikn"], self.eps, self.RD, self.rope, prm,
                                                           T, self.RA, self.BK[ai]])

    def _mixer(self, cl, Lr, T, h, prm, ai, gi, hist):
        if not Lr["attn"]:
            return super()._mixer(cl, Lr, T, h, prm, ai, gi, hist)
        if not self._sparse:            # at most QSA visible positions for every query: the dense attention
            super()._mixer(cl, Lr, T, h, prm, ai, gi, hist)
            self._qsa_keys(cl, Lr, T, ai, prm)
            return
        k, k4, H, ws = self.k, self.k4, self.H, Lr["ws"]
        self._xa = self.xf
        self._proj_in(cl, Lr, T, ws)
        koff = self.NH * 2 * self.HD
        voff = koff + self.NKV * self.HD
        nu = T * (self.NH + 2 * self.NKV)
        k.k_attn_prep.append(cl, ((nu + 3) // 4,), (64,), [
            self.proj, ws, koff, voff, self.NH, self.NKV, T, Lr["qn"], Lr["kn"], self.eps, self.RD,
            self.rope, prm, self.qr, self.Kc[ai], self.Vc[ai]])
        self._qsa_keys(cl, Lr, T, ai, prm)
        dec = T <= Q.TMAX
        ng = SCORE_DEC if dec else SCORE_PF
        if QSC8 and self.NI == 4 and not PREC:
            k4.k_qsa_score8.append(cl, (16 if dec else 8, (T + 1) // 2), (16, 1), [
                self.qi, self.BK[ai], self.NI, T, self.RA, prm, self.sc, self.scs, self.first_scored_pos])
        else:
            width = 2 if T >= 1024 and 2 in self.qsa_score_rows else 1
            score = self.qsa_score_rows.get(width)
            if score is not None:
                score.append(cl, (ng, (T + width - 1) // width), (64, 1),
                             [self.qi, self.BK[ai], T, self.RA, prm, self.sc, self.scs, self.first_scored_pos])
            else:
                k4.k_qsa_score.append(cl, (ng, T), (64, 1), [self.qi, self.BK[ai], self.NI, T, self.RA, prm, self.sc,
                                                            self.scs, self.first_scored_pos])
        self.qsa_topk.append(cl, (T,), (256,), [self.sc, self.scs, T, self.RA, self.KB, prm, self.sel])
        ns = NS_DEC if dec else NS_PF
        a8 = QSA8 and self.NH // self.NKV == 8
        ap = PREC and not dec and self.NH // self.NKV == 8
        prog = self.kp if ap else (self.k4l if a8 else k4)
        name = "k_qsa_attn8p" if ap else ("k_qsa_attn8" if a8 else "k_qsa_attn")
        a8 = a8 or ap
        grid = (ns, self.NKV if a8 else self.NH, T)
        scale = 1.0 / np.sqrt(self.HD)
        if ap and self.qsa_split_q:
            values = T * self.NH * self.HD
            prog.k_qsa_split_q.append(cl, ((values + 255) // 256,), (256,),
                [self.qr, values, scale, self.xb, self.q8_lo])
            prog.k_qsa_attn8p_split.append(cl, grid, (16, 1, 1), [self.xb, self.q8_lo,
                self.Kc[ai], self.Vc[ai], self.sel, self.NH, self.NKV, T, self.RA, self.KB, ns, prm, self.qpart])
        else:
            getattr(prog, name).append(cl, grid, (16, 1, 1), [
                self.qr, self.Kc[ai], self.Vc[ai], self.sel, self.NH, self.NKV, T, self.RA, self.KB, ns, prm,
                scale, self.qpart])
        k4.k_qsa_merge.append(cl, (T * self.NH,), (self.HD,), [self.qpart, self.proj, ws, self.NH, T, ns, self.o])
        no = self.NH * self.HD
        self._acts(cl, T, self.o, no)
        self._mm(cl, Lr["o"][0], T, h, H, acc=1)

    def record(self, T, hist=False, taps=None, sparse=False, head=True, staged=False):
        """the model on T tokens (their rows in ein / pein, positions and ids in prm), logits + argmax (ids);
        sparse: some query sees more than QSA positions (the QSA selection); taps (a buffer [L + 1][T][HC H]): the
        streams at the start of every layer and after the last one"""
        assert not hist, "the Qwen4 engine keeps no per-token state history (no MTP head)"
        d, k, HCH = self.dev, self.k, self.HCH
        self._sparse = sparse
        g = d.graph()
        cl = g.cl
        if staged:
            host, copies, _, _, _ = self._decode_io
            for dst, offset, size in copies:
                d.copy(dst, host, size, src_off=offset, cl=cl)
        self._record_embedding(cl, self.emb, self.eraw, self.ein, T)
        if self.ple_tab is not None:
            self._record_embedding(cl, self.ple_tab, self.peraw, self.pein, T * (self.PK // self.ple_tab[2]))
        n = T * HCH
        self.k4.k_hc_embed.append(cl, ((n + 255) // 256,), (256,), [self.ein, self.H, self.HC, T, self.R4])
        gi = ai = 0
        for l, Lr in enumerate(self.layers):
            if taps is not None:
                d.copy(taps, self.R4, 4 * n, dst_off=4 * l * n, cl=cl)
            self._layer(cl, Lr, T, self.R4, self.prm, ai, gi, hist)
            ai, gi = (ai + 1, gi) if Lr["attn"] else (ai, gi + 1)
        if taps is not None:
            d.copy(taps, self.R4, 4 * n, dst_off=4 * self.L * n, cl=cl)
        if not head:
            g.end()
            self._sparse = False
            return g
        To, src = (T, self.R4) if T <= Q.TMAX else (1, self.R4.at(4 * (T - 1) * HCH))
        self._hc_pre(cl, self.ohc, To, src, inject=False, prompt=False)
        m, _ = self.out
        if PREC:
            m.fgemv(self.kp, cl, To, self.xf, self.logits, self.V)
        else:
            m.append(cl, To, self.xq, self.xs, self.logits, self.V)
        k.k_argmax.append(cl, (To,), (1024,), [self.logits, self.V, self.ids])
        if staged:
            d.copy(host, self.ids, 4, dst_off=8, cl=cl)
        g.end()
        self._sparse = False
        return g

    # ---------------------------------------------------------------- calls
    def ple_rows(self, ids, prev=None):
        return ngram_rows(ids, prev, self.ple_eos, self.ple_n, self.ple_mult, self.ple_heads, self.ple_off,
                          self.ple_size)

    def _embedding_buffer(self, table, rows):
        if table is not None and self.ke is not None and table[1] in (QQ.Q8_0, QQ.IQ4_NL):
            return self.dev.alloc(rows * table[0].shape[1])
        return None

    def _record_embedding(self, cl, table, raw, out, rows):
        if raw is not None:
            n = rows * table[2]
            self.ke.k_q4_embedding.append(cl, ((n + 255) // 256,), (256,),
                                          [raw, n, int(table[1] == QQ.IQ4_NL), out])

    def _upload_embedding(self, table, ids, raw, out):
        if raw is None:
            self.dev.upload(out, self._rows(table, ids))
        else:
            index = np.asarray(ids, np.int64).reshape(-1)
            self.dev.upload(raw, table[0][index])

    def _upload_rows(self, ids):
        """the token rows (ein) and the n-gram rows (pein) of ids at the current position"""
        self._upload_embedding(self.emb, ids, self.eraw, self.ein)
        if self.ple_tab is not None:
            r = self.ple_rows(ids, self.ple_ctx)
            self._upload_embedding(self.ple_tab, r, self.peraw, self.pein)

    def _init_decode_io(self):
        if self.eraw is None or (self.ple_tab is not None and self.peraw is None):
            return
        upload = [(self.eraw, self.emb[0].shape[1])]
        if self.ple_tab is not None:
            ple_rows = self.PK // self.ple_tab[2]
            upload.append((self.peraw, ple_rows * self.ple_tab[0].shape[1]))
        copies = [(self.prm, 0, 8)]
        size = 64
        for buf, length in upload:
            copies.append((buf, size, length))
            size += (length + 63) & ~63
        try:
            host = self.dev.alloc_host(size)
        except ze.ZeError:
            return
        data = np.ctypeslib.as_array((ctypes.c_uint8 * size).from_address(host.ptr))
        params = data[:8].view(np.int32)
        top = data[8:12].view(np.int32)
        rows = [data[offset:offset + length] for _, offset, length in copies[1:]]
        self._decode_io = host, copies, params, top, rows

    def _stage_decode_io(self, tok):
        _, _, params, _, rows = self._decode_io
        params[:] = self.pos, tok
        rows[0][:] = self.emb[0][tok]
        if self.ple_tab is not None:
            ids = self.ple_rows([tok], self.ple_ctx).reshape(-1)
            rows[1][:] = self.ple_tab[0][ids].reshape(-1)

    def _advance(self, ids):
        n = self.ple_n - 1
        prev = [int(v) for v in self.ple_ctx] if self.ple_ctx is not None else [self.ple_eos] * n
        self.ple_ctx = np.asarray((prev + [int(v) for v in ids])[-n:], np.int64)

    def forward(self, ids, logits=False, hist=False, head=True):
        """run tokens ids (at most TP) at the current position; returns their argmax ids (and the logits)"""
        T = len(ids)
        assert 1 <= T <= self.prompt_chunk and not hist
        if self.pos + T > self.ctx:
            raise ValueError("context full")
        sparse = PREC or self.pos + T > self.QSA
        staged = T == 1 and head and self._decode_io is not None
        if staged:
            self._stage_decode_io(ids[0])
        else:
            self._upload_rows(ids)
        g = self.graph(("main", T, False, sparse, head, staged),
                       lambda: self.record(T, sparse=sparse, head=head, staged=staged))
        if not staged:
            self.dev.upload(self.prm, np.asarray([self.pos] + list(ids), np.int32))
        g.run()
        self.pos += T
        self._advance(ids)
        if not head:
            return None
        To = T if T <= Q.TMAX else 1
        top = self._decode_io[3].copy() if staged else self.dev.download(self.ids, np.int32, To)
        if logits:
            return top, self.dev.download(self.logits, np.float32, To * self.V).reshape(To, self.V)
        return top

    def prefill(self, ids, logits_last=False, kd=0, *, head_last=True):
        """Read the prompt and optionally compute its final chunk's output."""
        out = None
        for i in range(0, len(ids), self.prompt_chunk):
            last = head_last and i + self.prompt_chunk >= len(ids)
            out = self.forward(ids[i:i + self.prompt_chunk], logits=logits_last and last, head=last)
        return out

    def prefill_body(self, ids):
        self.prefill(ids, head_last=False)

    def taps(self, ids):
        """the streams [L + 1, T, HC H] of tokens ids from position 0 (a debugging aid; T <= TP)"""
        T = len(ids)
        buf = self.dev.alloc(4 * (self.L + 1) * T * self.HCH)
        self.reset()
        sparse = PREC or T > self.QSA
        self._upload_rows(ids)
        g = self.record(T, taps=buf, sparse=sparse)
        self.dev.upload(self.prm, np.asarray([0] + list(ids), np.int32))
        g.run()
        out = self.dev.download(buf).reshape(self.L + 1, T, self.HCH)
        self.dev.free(buf)
        self.reset()
        return out


def open_model(path, **kw):
    return Model(path, **kw)
