"""Qwen3.8-Flash-Next (qwen4exp) on cards: the layer split over one or more CUDA cards, the hot routed experts on the
cards and the other experts on the CPU (kindi/qx_cpu.c), with the card kernels of kindi/qx_gpu.cu.

This is the Flash-Next GPU engine (docs/FLASHNEXT.md): the kernels are Kindi's own (qx_gpu.cu); PyTorch (CUDA) is
the glue for memory, the small element-wise steps, attention and the causal convolutions. It follows
kindi/qwen4exp_ref.py step by step and keeps the same cached state, so the two can be compared layer by layer.

Routed experts: a card computes the (token, slot) pairs of the experts it holds, the CPU the others, and the value
rows combine in slot order. Both use the same integer-dot arithmetic, so a value row has the same bits on either
side, and the result does not depend on how the experts are placed.

Placement: layers are split over the cards by bytes; each card then takes the most used experts of its own layers
(kindi/moe.py plan() with the routing counts of kindi/qwen4exp-experts.json) into the VRAM left after its dense
weights and a reserve."""
import ctypes
import json
import math
import time
import os
import weakref
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack

# the caching allocator in expandable segments (KINDI_QXG_EXPSEG, 1; before torch makes its first card allocation):
# the layer-major prompt's large, short-lived buffers otherwise leave reserved but unusable blocks behind, and the
# drafted long read peaked above the plain one (B62, 3060: 11.39 against 11.07 GB). Rented RTX 3080 test machine: the drafted read
# peak 9.53 -> 9.31 GiB, reads and bits unchanged. A PYTORCH_CUDA_ALLOC_CONF set by the caller is kept.
if os.environ.get("KINDI_QXG_EXPSEG", "1") == "1":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F

from kindi import moe
from kindi import qwen4exp_quant as Q
from kindi import qwen4exp_ref as R
from kindi import qx_gpu as _qxg

HERE = os.path.dirname(os.path.abspath(__file__))
# the prompt's dense GEMMs: tf32 (default; B4 gate 174/174), fp32,
# AMD default fp16 (rocBLAS/hipBLASLt fp16 in, fp32 out; TF32 does not exist there, so tf32 meant plain fp32: R9700
# 2.7 against 46 TFLOPS)
PGEMM = os.environ.get("KINDI_QXG_PGEMM") or ("fp16" if _qxg.is_hip() else "tf32")
# or fp16 (weights and inputs rounded to fp16, fp32 accumulation and output, cuBLAS GemmEx: about 1.5-2x TF32)
# prompt chunks of at least this many tokens use dequantize + GEMM (KINDI_QXG_GEMM_T; 0 = never); matrices of up to
# this many values (the output head is bigger and runs on the last row only)
GEMM_MIN_T = int(os.environ.get("KINDI_QXG_GEMM_T", "32")) or 1 << 30
# AMD: Q8_0 prompt matrices on the int8 WMMA GEMM (k_q8_wt) instead of a dequantized fp16 copy and a BLAS GEMM; a fast
# item (another rounding of the prompt's products): on with the fast mode, KINDI_QXG_Q8W=0/1 decides alone
# the formats the expert kernels decode (qx_gpu.cu codes4 / kq_codes4): Q3_K, Q4_K, Q5_K, Q6_K, IQ2_S, IQ3_XXS,
# IQ3_S, IQ4_XS (256-value blocks)
_WT_TYPES = (11, 12, 13, 14, 18, 21, 22, 23)
_WT_AUX = {}
Q8W = (os.environ.get("KINDI_QXG_Q8W") or ("0" if os.environ.get("KINDI_FAST", "1") == "0" else "1")) == "1"
# with every expert on the cards: the decode of a token is one CUDA graph per card for all its layers (and no copy
# of the picks to the host), as the A3B engine has done since 0.9 (kindi/qwen35moe_gpu.py CARDGRAPH);
# KINDI_QXG_CARDGRAPH=0: the per-layer graphs. The same kernels in the same order: the same bits.
CARDGRAPH = os.environ.get("KINDI_QXG_CARDGRAPH", "1") != "0"
# KINDI_QXG_Q8R (auto, q4perf): the card copies of the dense Q8_0 matrices regrouped (Q8R, type 108: per 8 blocks
# their 256 int8 values, then their 8 scales; the same 34 bytes a block, the same rows) so the one-token products load
# them 16 bytes at a time (k_dv8: Qwen4-35B-A3B's Q8_0 rows went at 370-500 GB/s as 34-byte blocks on a 3090). Every
# value decodes the same (deq, k_deq16), so the prompt keeps its bits and k_dv8 its sums. auto: with k_dv8 (Kernels
# dv8_model, no MTP head, KINDI_QXG_DV8 not 0); 1 / 0.
Q8R = 108


def _q8r_on(mtp):
    from kindi.qx_gpu import Kernels
    v = os.environ.get("KINDI_QXG_Q8R", "auto")
    if _qxg.is_hip():
        return False
    if v != "auto":
        return v == "1"
    return bool(Kernels.dv8_model) and not mtp and Kernels.DV8 != "0"


def q8r_regroup(raw):
    """Q8_0 blocks (34 bytes: f16 scale, 32 int8) -> Q8R: per 8 consecutive blocks their 8 x 32 values, then their 8
    scales (272 bytes). The rows are whole groups (cols a multiple of 256), so row r stays at r * row bytes."""
    b = np.asarray(raw, np.uint8).reshape(-1, 8, 34)
    g = np.concatenate([b[:, :, 2:].reshape(-1, 256), b[:, :, :2].reshape(-1, 16)], axis=1)
    return np.ascontiguousarray(g).reshape(-1)


GEMM_MAX_VALUES = 64 << 20
# KINDI_QXG_HGWT (default on AMD WMMA cards; 0 off): the prompt's fp16 dense GEMMs on k_hg_wt instead of hipBLAS (780M,
# Qwen4-35B-A3B's shapes at T=2048: 74 against 146 ms; the 4-stream mixers' 8,192 x 260 product 2.6 against 18.5 ms)
HGWT = os.environ.get("KINDI_QXG_HGWT", "1") != "0"
# KINDI_QXG_HLGEMM (default on AMD WMMA cards; 0 off): the exact path's dense prompt products (PGEMM fp32) on the
# precise hi + lo WMMA kernels (k_q8h_wt, k_hgx_wt) instead of rocBLAS fp32 (780M: read 110 tok/s with rocBLAS)
HLGEMM = os.environ.get("KINDI_QXG_HLGEMM", "1") != "0"
# KINDI_QXG_HXXATT (default on AMD WMMA cards): the exact path's prompt attention products on k_hgxx_wt (precise, at
# the matrix units' rate; rocBLAS's fp32 batched GEMMs took 2.1 s of a 780M 4K read)
HXXATT = os.environ.get("KINDI_QXG_HXXATT", "1") != "0"
# KINDI_QXG_Q8I3=1 (AMD, precise candidate for gfx12): the exact path's Q8_0 products on three int8 levels (k_q8i3_wt4)
Q8I3 = os.environ.get("KINDI_QXG_Q8I3", "0") == "1"
# KINDI_QXG_PFUSE=1: the prompt's gated-residual mixers and residual writes on the fused T-row kernels (k_rms_gT,
# k_silu_s, k_mix_outT, k_writeT: the window's kernels) instead of PyTorch's element-wise ops; changes the prompt's
# bits (as TF32 does), so the gate decides
# AMD: off by default too. On the 780M it reads A3B at 4K 215 -> 247 tok/s and passes A3B's gate, but Ornith's gate
# fails with it (the long row's first token, reference gap 0.96: not a near-tie); open item, KINDI_QXG_PFUSE=1 to try
PFUSE = os.environ.get("KINDI_QXG_PFUSE", "0") == "1"
# KINDI_PF_MOE (P4, default on; 0 off): a layer whose experts are all on an sm_80+ card groups its routed pairs on
# the card (no host round trip; the same rows, bit for bit). A3B on a 24 GB Ampere card: about +16-18% read (12-02)
PF_MOE = os.environ.get("KINDI_PF_MOE", "1") != "0"
QCHUNK = int(os.environ.get("KINDI_QXG_QCHUNK") or (256 if _qxg.is_hip() else 64))   # AMD 256 (780M +3%); queries per attention step of a prompt chunk (B24: 64
# gives 256's bits and speed with a quarter of the scores' memory)
# KINDI_QXG_QCHUNK_LONG (default 49152): past that many stored positions the prompt's attention steps take half of
# QCHUNK queries (the scores' blocks grow with the positions; a query's row does not depend on the step size)
QCHUNK_LONG = int(os.environ.get("KINDI_QXG_QCHUNK_LONG", "49152"))


def qchunk_for(npos):
    """queries per attention step for a cache of npos positions"""
    return max(1, QCHUNK // 2) if 0 < QCHUNK_LONG < npos and QCHUNK >= 2 else QCHUNK


# KINDI_QXG_Q4FA (AMD, default on in the fast mode): Qwen4-35B-A3B's causal prompt attention (every key visible, up to
# the indexer's 2,048-token budget) on pf_core's tiled WMMA kernel; 0: the PyTorch score blocks
Q4FA = os.environ.get("KINDI_QXG_Q4FA", "1" if os.environ.get("KINDI_FAST", "1") == "1" else "0") == "1"
# Limit each prompt attention GEMM to keys visible to its last query. Different GEMM shapes
# may change rounding. Keep this opt-in until the matched prompt and token checks pass.
CAUSAL_PREFILL = os.environ.get("KINDI_QXG_CAUSAL_PREFILL", "0") == "1"

# The 0.8 prompt-read profile of the streamed prefill (one sm_80+ card with the experts page-locked: the RTX 3060
# replays in docs/TURBO.md). Model._g_defaults turns it on for those cards (KINDI_QXG_PROFILE=0: off);
# every variable set in the environment still wins. Scheduling and upload items (the same bits):
PROFILE_BASE = {"KINDI_QXG_COMPACT_STREAM": "1", "KINDI_QXG_STREAM_UPLOAD": "packed-pipeline", "KINDI_QXG_RING": "64",
                "KINDI_QXG_PREFETCH_PHASES": "1", "KINDI_MTP_STAGE_PROMPT": "1"}
# by prompt length and read (plain / drafted with the MTP head); the expert batch is then limited by the prompt and
# the free memory. Prompts up to PROFILE_LONG read in one batch (S1, 0.9: 4,096 split a 4,601-token read in two, and
# each batch streams the experts it uses)
PROFILE_PLAIN = ({"KINDI_QXG_LM_TOK": "8192", "KINDI_QXG_PREFETCH_PREFIX": "400", "KINDI_QXG_PREFETCH_ORDER": "usage",
                  "KINDI_QXG_PREFETCH_SLICE": "0"},
                 {"KINDI_QXG_LM_TOK": "16384", "KINDI_QXG_PREFETCH_PREFIX": "512", "KINDI_QXG_PREFETCH_ORDER": "index",
                  "KINDI_QXG_PREFETCH_SLICE": "8192", "KINDI_QXG_PREFETCH_COMPUTE_GROUP": "128",
                  "KINDI_QXG_TENSOR_QSA": "fp16", "KINDI_QXG_DEQ_REUSE": "1"})
PROFILE_DRAFT = ({"KINDI_QXG_LM_TOK_DRAFT": "8192", "KINDI_QXG_PREFETCH_PREFIX": "320",
                  "KINDI_QXG_PREFETCH_ORDER": "usage", "KINDI_QXG_PREFETCH_SLICE": "0",
                  "KINDI_QXG_PREFETCH_COMPUTE_GROUP": "128", "KINDI_QXG_TENSOR_QSA": "fp16"},
                 {"KINDI_QXG_LM_TOK_DRAFT": "8192", "KINDI_QXG_PREFETCH_PREFIX": "400",
                  "KINDI_QXG_PREFETCH_ORDER": "index", "KINDI_QXG_PREFETCH_SLICE": "4096",
                  "KINDI_QXG_PREFETCH_COMPUTE_GROUP": "128", "KINDI_QXG_TENSOR_QSA": "fp16"})
PROFILE_LONG = 8192          # prompts above this many tokens use the long-prompt profile
_PROFILE = {}                # the items in force now (empty: the profile is off)


def env(key, default=None):
    """a setting: the environment's value, else the prompt-read profile's, else default"""
    v = os.environ.get(key)
    if v is not None:
        return v
    return _PROFILE.get(key, default)


class _CopyAttributes(ctypes.Structure):
    # CUDA CUmemcpyAttributes_v1 with two CUmemLocation fields.
    _fields_ = [("source_order", ctypes.c_int), ("source_location", ctypes.c_int * 2),
                ("destination_location", ctypes.c_int * 2), ("flags", ctypes.c_uint)]


def _submit_weight_copies(cu, stream, origins, destinations, sizes):
    batch = getattr(cu, "cuMemcpyBatchAsync_v2", None)
    if batch is not None:
        p = ctypes.c_void_p
        batch.argtypes = [p, p, p, ctypes.c_size_t, ctypes.POINTER(_CopyAttributes), p, ctypes.c_size_t, p]
        batch.restype = ctypes.c_int
        # CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
        attr = _CopyAttributes(source_order=1)
        attr_offset = ctypes.c_size_t(0)
        rc = batch(destinations.ctypes.data, origins.ctypes.data, sizes.ctypes.data, origins.size,
                   ctypes.byref(attr), ctypes.byref(attr_offset), 1, stream)
        if rc != 0:
            raise RuntimeError(f"cuMemcpyBatchAsync_v2 failed ({rc})")
        return
    for d, s, size in zip(destinations.flat, origins.flat, sizes.flat):
        rc = cu.cuMemcpyHtoDAsync_v2(ctypes.c_uint64(int(d)), ctypes.c_void_p(int(s)), ctypes.c_size_t(int(size)), stream)
        if rc != 0:
            raise RuntimeError(f"cuMemcpyHtoDAsync_v2 failed ({rc})")


def _pack_weight_rows(table, view, experts, spans):
    if spans is None:
        np.take(table, experts, axis=0, out=view, mode="clip")
        return
    for start, end, source in spans:
        np.copyto(view[start:end], table[source:source + end - start])


def _weight_spans(experts):
    cuts = np.flatnonzero(np.diff(experts) != 1) + 1
    if cuts.size + 1 > max(1, experts.size // 2):
        return None
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, experts.size]
    return [(int(start), int(end), int(experts[start])) for start, end in zip(starts, ends)]


def _fast_config():
    """the fast mode (lossy, ON by default since 11-22, Amir: defaults give speed unless a high quality risk; kbench
    B27 62/65 fast = 62/65 exact): KINDI_FAST=0 is the exact path. KINDI_FAST=1 (default) turns on the items marked (on); each item's own variable
    wins (0 leaves it out; set alone it works without KINDI_FAST). The exact path is untouched when off.
    - KINDI_FAST_TAIL=R (on, 7): decode drops a CPU expert pick at router rank >= R (0-based; not on the card, not
      fetched): not computed, its value row zero, the router weights not renormalised. B21-B22 on the 3060: decode
      +7%; teacher-forced top-1 agreement 0.961 on 48 chats, but only 12 of 48 greedy answers the same over 64 tokens
    - KINDI_FAST_ATTN=tf32 (on) | fp16 (opt-in only): the prompt's attention products in TF32 (16K read +3.6%), or
      fp16 inputs with an fp32 softmax (+2.9%); qsafa (the default of Qwen4-35B-A3B on one card, q4perf): k_qsa_fa,
      tensor-core attention over the QSA mask, fp16 inputs (sm_80+, head size 256, 8 query heads a KV head; other
      shapes take tf32)
    Measured and left out (B22): fp16 dense prompt GEMMs (slower on the 3060), attention over the union of a query
    block's QSA selections (+1.5%: the union is nearly every key; a per-query sparse kernel is a 0.8 item)."""
    on = os.environ.get("KINDI_FAST", "1") == "1"
    item = lambda k, d: os.environ.get(k) or (d if on else "0")  # noqa: E731
    # AMD: fp16 (TF32 does not exist there: "tf32" is plain fp32; 780M A3B read 4K 195 -> 212 tok/s with fp16)
    f = {"tail": int(item("KINDI_FAST_TAIL", "7")),
         "attn": item("KINDI_FAST_ATTN", "fp16" if _qxg.is_hip() else "tf32")}
    f["attn"] = f["attn"] if f["attn"] in ("tf32", "fp16", "qsafa") else ""
    return f


FAST = _fast_config()


def fast_summary():
    """one line for the start-up log: which fast items are on"""
    it = (["tail skip at rank >= %d" % FAST["tail"]] if FAST["tail"] > 0 else []) + \
        (["%s prompt attention" % FAST["attn"]] if FAST["attn"] else [])
    return "fast mode ON (lossy): " + ", ".join(it) if it else "fast mode off (exact)"


H = R.H
_lib = None
import threading as _threading
_lib_lock = _threading.RLock()


def hotset_path(model_path):
    """where the adaptive cache keeps its decode set between sessions: KINDI_QXG_HOTSET (a path, or 0: off), else
    beside the CPU kernels' cache, one file per model file"""
    v = os.environ.get("KINDI_QXG_HOTSET", "")
    if v == "0":
        return None
    if v:
        return v
    d = os.environ.get("KINDI_CPU_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "kindi")
    try:
        size = os.path.getsize(model_path)
    except OSError:
        return None
    return os.path.join(d, "qwen4exp-hot-%s-%d.json" % (os.path.basename(model_path), size))


def load_hotset(path, n_exp):
    """{layer: [experts]} from a saved decode set, or None"""
    if not path or not os.path.exists(path):
        return None
    try:
        import json
        d = json.load(open(path))
        return {int(l): [int(e) for e in es if 0 <= int(e) < n_exp] for l, es in d["hot"].items()}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def lib():
    """the card kernels (kindi/qx_gpu.cu through kindi/qx_gpu.py: NVRTC + the driver API)"""
    global _lib
    if _lib is None:
        with _lib_lock:             # the page-lock thread and the main thread both come here first: one Kernels only
            if _lib is None:        # (a second one drops the settings made on the first: KINDI_QX_DN 256 became 32)
                from kindi.qx_gpu import Kernels
                _lib = Kernels(os.environ.get("KINDI_QXG_ARCH") or None)
    return _lib


def xtiles(pstart, bn=64):
    """the tile list of the tiled expert GEMM (k_xtile_*): int32 [n, 4] rows (expert, first pair, end pair, 0) of at
    most bn pairs, experts in order, and tstart (expert u's tiles are tstart[u] .. tstart[u + 1] - 1)"""
    pstart = np.asarray(pstart, np.int64)
    cnt = np.diff(pstart)
    nt = (cnt + bn - 1) // bn
    tstart = np.concatenate([[0], np.cumsum(nt)]).astype(np.int64)
    u = np.repeat(np.arange(len(cnt)), nt)
    p0 = pstart[u] + (np.arange(int(tstart[-1])) - tstart[u]) * bn
    p1 = np.minimum(p0 + bn, pstart[u + 1])
    return np.stack([u, p0, p1, np.zeros_like(u)], 1).astype(np.int32), tstart


def _xmm(L, d_, st, ty, cols, rows, ab, part, mats_d, pstart_d, ptok_d, pslot_d, n, in_pair, xq, xs, out, ldo, xt,
         u0, u1):
    """the prompt's experts u0 .. u1 - 1 on int8 tensor cores (mats_d, pstart_d: of expert 0): the tiled GEMM when
    xt = (tiles on the card, tstart) is given and it takes the matrix, else k_xmm_tc; the same bits either way"""
    if u1 <= u0:
        return
    if xt is not None and _qxg.wmma(d_):              # AMD: the tiled WMMA GEMM over the same tile list
        a, b = int(xt[1][u0]), int(xt[1][u1])
        L.xmm_wt(d_, st, ty, cols, rows, ab, _p(mats_d), part, _p(xt[0]) + 16 * a, b - a, _p(ptok_d), _p(pslot_d), n,
                 in_pair, xq, xs, out, ldo)
        return
    if xt is not None:
        a, b = int(xt[1][u0]), int(xt[1][u1])
        if L.xtile_ok(ty, cols, rows, b - a):
            L.xmm_tile(d_, st, ty, cols, rows, ab, _p(mats_d), part, 0, _p(xt[0]) + 16 * a, b - a, _p(ptok_d),
                       _p(pslot_d), n, in_pair, xq, xs, out, ldo)
            return
    f = L.xmm_wm if _qxg.wmma(d_) else L.xmm_tc
    f(d_, st, ty, cols, rows, ab, u1 - u0, _p(mats_d) + 24 * u0, part, _p(pstart_d) + 4 * u0, _p(ptok_d),
      _p(pslot_d), n, in_pair, xq, xs, out, ldo)


def _xmmf(L, d_, st, cols, rows, part, mats_d, ptok_d, pslot_d, n, in_pair, bufs, out, ldo, xt, u0, u1):
    """_xmm on float activations (KINDI_QXG_FACT, Q4_K): the tiled k_xf_q4k over the same tile list"""
    if u1 <= u0:
        return
    a, b = int(xt[1][u0]), int(xt[1][u1])
    L.ftile(d_, st, cols, rows, _p(mats_d), part, _p(xt[0]) + 16 * a, b - a, _p(ptok_d), _p(pslot_d), n, in_pair,
            bufs, out, ldo)


def _upload(dv, *arrays):
    """numpy arrays to card dv in one copy: packed (16-byte aligned) into one page-locked staging tensor from
    PyTorch's caching host allocator (kept until the copy is done), one asynchronous copy on the current stream;
    returns card views with the arrays' dtypes and shapes"""
    offs, n = [], 0
    for a in arrays:
        offs.append(n)
        n += (a.nbytes + 15) // 16 * 16
    host = torch.empty(max(n, 16), dtype=torch.uint8, pin_memory=True)
    hb = host.numpy()
    for a, o in zip(arrays, offs):
        hb[o:o + a.nbytes] = np.ascontiguousarray(a).view(np.uint8).reshape(-1)
    card = host.to(dv, non_blocking=True)
    tdt = {np.dtype(np.int64): torch.int64, np.dtype(np.int32): torch.int32}
    return [card[o:o + a.nbytes].view(tdt[a.dtype]).view(*a.shape) for a, o in zip(arrays, offs)]



# KINDI_QXG_GDN_CHUNK=C (> 0): the prompt's gated delta rule in chunks of C tokens as matrix products (the chunked
# form of the recurrence from the Gated DeltaNet paper: within a chunk the corrections solve a unit lower-triangular
# system, the outputs and the next state are GEMMs), in place of k_gdn's token-serial scan. The same recurrence, other
# sums: not the scan's bits (the token gate decides; outputs within 1e-6 relative of the scan). auto: 64 on AMD gfx11
# (780M, T=2034: scan 361 ms, chunked 37 ms), else the scan (R9700 gfx1201: scan 39 ms, chunked 65 ms); 0 = the scan.
def gdn_chunk(dev):
    v = os.environ.get("KINDI_QXG_GDN_CHUNK", "auto")
    if v != "auto":
        return int(v)
    try:
        return 64 if _qxg.is_hip() and _qxg._gfx(dev).startswith("gfx11") else 0
    except Exception:
        return 0


# KINDI_QXG_GDN_FUSED=1 (opt-in, AMD): the prompt's gated delta rule on pf_core's k_gdn_chunk (the chunked form in one
# launch a layer call, fp32) in place of both k_gdn's scan and gdn_chunked's PyTorch steps
def gdn_fused(dev):
    if os.environ.get("KINDI_QXG_GDN_FUSED", "0") != "1":
        return False
    from kindi import pf_core
    try:
        return pf_core.gdn_ok(dev)
    except Exception:  # noqa: BLE001
        return False


def gdn_chunked(q, k, v, g, beta, S, out, C=64):
    """q, k [T, nk, dk]; v, out [T, nv, dv]; g (log decay), beta [T, nv]; S [nv, dk, dv], updated in place.
    Per token (k_gdn): S = e^g S; d = beta (v - S^T k); S += k d^T; o = S^T q. V head h reads q/k head h % nk.
    The heads are laid out [nv, T, d] once per call (not per chunk: the copies were 13% of a 780M prompt read)."""
    T, nk, dk = q.shape
    nv, dv = v.shape[1], v.shape[2]
    dev = q.device
    hk = torch.arange(nv, device=dev) % nk
    qa = q.index_select(1, hk).transpose(0, 1).contiguous()     # [nv, T, dk]
    ka = k.index_select(1, hk).transpose(0, 1).contiguous()
    va = v.transpose(0, 1)                                     # [nv, T, dv] (a view; bmm takes it strided)
    ga = g.t().contiguous()                                    # [nv, T]
    ba = beta.t().contiguous()
    oa = torch.empty((nv, T, dv), dtype=out.dtype, device=dev)
    tri = torch.tril(torch.ones(C, C, dtype=torch.bool, device=dev))
    low = torch.tril(tri, -1)
    eye = torch.eye(C, device=dev)
    st = S
    for t0 in range(0, T, C):
        n = min(C, T - t0)
        qc, kc, vc = qa[:, t0:t0 + n], ka[:, t0:t0 + n], va[:, t0:t0 + n]
        gam = torch.cumsum(ga[:, t0:t0 + n], dim=1)             # [nv, n], gamma_t = sum_{r <= t} g_r
        bc = ba[:, t0:t0 + n]
        dec = torch.exp(gam[:, :, None] - gam[:, None, :])     # [nv, n, n], e^(gamma_t - gamma_s)
        lo, inc = (low, tri) if n == C else (low[:n, :n], tri[:n, :n])
        kkt = torch.bmm(kc, kc.transpose(1, 2))                 # k_t . k_s
        A = torch.where(lo, bc[:, :, None] * dec * kkt, 0.0) + (eye if n == C else eye[:n, :n])
        eg = torch.exp(gam)[:, :, None]                         # [nv, n, 1]
        rhs = bc[:, :, None] * (vc - eg * torch.bmm(kc, st))    # beta (V - e^gamma K S0)
        D = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)   # [nv, n, dv]
        qk = torch.where(inc, torch.bmm(qc, kc.transpose(1, 2)) * dec, 0.0)
        oa[:, t0:t0 + n] = eg * torch.bmm(qc, st) + torch.bmm(qk, D)
        tail = torch.exp(gam[:, -1:, None] - gam[:, :, None])  # e^(gamma_C - gamma_s), [nv, n, 1]
        st = torch.exp(gam[:, -1])[:, None, None] * st + torch.bmm((kc * tail).transpose(1, 2), D)
    out.copy_(oa.transpose(0, 1))
    S.copy_(st)

_HGEMM = {}


class _HipBlas(object):
    """hipblasGemmEx from PyTorch's own libhipblas (the copy the process loaded): fp16 inputs, fp32 output and
    accumulation, one handle per card, on the current stream"""
    def __init__(self):
        import ctypes as C
        path = None
        for line in open("/proc/self/maps"):
            f = line.split()[-1]
            if os.path.basename(f).startswith("libhipblas.so"):
                path = f
                break
        if path is None:
            path = os.path.join(os.path.dirname(torch.__file__), "lib", "libhipblas.so")
        self.lib = C.CDLL(path)
        self.h = {}

    def gemm(self, x16, w16, y):
        import ctypes as C
        d = x16.device.index or 0
        if d not in self.h:
            h = C.c_void_p()
            if self.lib.hipblasCreate(C.byref(h)):
                raise RuntimeError("hipblasCreate failed")
            self.h[d] = h
        h = self.h[d]
        self.lib.hipblasSetStream(h, C.c_void_p(torch.cuda.current_stream(x16.device).cuda_stream))
        T, K = x16.shape
        N = w16.shape[0]
        one, zero = C.c_float(1.0), C.c_float(0.0)
        # column-major: y^T [N, T] = w16 [N, K] (stored K-major: op T) x x16^T [K, T]
        # the enum values of the hipBLAS v2 API (hipDataType, hipblasComputeType_t), else of the older one
        # (hipblasDatatype_t for both); the first that the library takes is kept
        r = 1
        for t16, t32, cmp in ([self.enums] if hasattr(self, "enums") else [(2, 0, 2), (150, 151, 151)]):
            r = self.lib.hipblasGemmEx(h, 112, 111, N, T, K, C.byref(one), C.c_void_p(w16.data_ptr()), t16, K,
                                       C.c_void_p(x16.data_ptr()), t16, K, C.byref(zero), C.c_void_p(y.data_ptr()),
                                       t32, y.stride(0), cmp, 160)
            if r == 0:
                self.enums = (t16, t32, cmp)
                break
        if r:
            raise RuntimeError("hipblasGemmEx failed (%d)" % r)


def _hgemm(x16, w16):
    """x16 [T, K] . w16 [N, K]^T in fp32 from fp16 inputs on AMD (fp32 accumulation and output): torch.mm with
    out_dtype=float32 when it gives the right values on this PyTorch (ROCm 6.4 wheels), else hipblasGemmEx directly
    (the ROCm 6.3 wheel's out_dtype returns garbage; an fp16 output, even with the input scaled down, failed
    Ornith's long gate row: precision, not range).
    Checked once per card on a small product."""
    d = x16.device.index or 0
    ok = _HGEMM.get(d)
    if ok is None and os.environ.get("KINDI_QXG_HGEMM", "blas") == "blas":
        # default: hipblasGemmEx on every PyTorch (the path the AMD gates passed with; PyTorch 6.4's out_dtype product
        # rounds differently and tipped Ornith's long gate row). KINDI_QXG_HGEMM=torch: torch.mm(out_dtype=float32)
        # when it checks out
        _HGEMM.setdefault("blas", _HipBlas())
        ok = _HGEMM[d] = False
    if ok is None:
        g = torch.Generator(device="cpu").manual_seed(0)
        a = torch.randn(64, 256, generator=g).half().to(x16.device)
        b = torch.randn(128, 256, generator=g).half().to(x16.device)
        ref = a.float() @ b.float().t()
        try:
            ok = bool(((torch.mm(a, b.t(), out_dtype=torch.float32) - ref).abs().max() < 1e-2).item())
        except Exception:
            ok = False
        if not ok:
            hb = _HGEMM.setdefault("blas", _HipBlas())
            y = torch.empty(64, 128, device=x16.device)
            hb.gemm(a, b, y)
            if not bool(((y - ref).abs().max() < 1e-2).item()):
                raise RuntimeError("no fp16 GEMM with fp32 output on this card (set KINDI_QXG_PGEMM=fp32)")
        _HGEMM[d] = ok
    if ok:
        return torch.mm(x16, w16.t(), out_dtype=torch.float32)
    y = torch.empty((x16.shape[0], w16.shape[0]), dtype=torch.float32, device=x16.device)
    _HGEMM["blas"].gemm(x16.contiguous(), w16.contiguous(), y)
    return y


def cuda_sm(dv, major=8):
    """an NVIDIA card (a CUDA build of PyTorch, not ROCm/HIP) of compute capability major or newer. ROCm builds report
    their own architecture numbers through get_device_capability (11, 12 on RDNA3/4), which must not select the
    NVIDIA-only kernels (AMD's WMMA paths test qx_gpu.wmma instead)"""
    if getattr(torch.version, "hip", None):
        return False
    return torch.cuda.get_device_capability(dv)[0] >= major


def _st(t):
    """(card, PyTorch stream) of a tensor"""
    return t.device.index, torch.cuda.current_stream(t.device).cuda_stream


def _p(t):
    return t.data_ptr()


class RemoteExperts(object):
    """the CPU experts of another process (tools/qx_cpu_serve.py), e.g. in WSL when the cards run on Windows:
    the same forward_parts() as kindi.qx_cpu.Experts, over a TCP socket"""

    def __init__(self, addr):
        import socket
        host, port = addr.rsplit(":", 1)
        self.s = socket.create_connection((host, int(port)))
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.K = H
        self.sec = 0.0

    def _recv(self, n):
        buf = bytearray(n)
        mv = memoryview(buf)
        got = 0
        while got < n:
            k = self.s.recv_into(mv[got:], n - got)
            if not k:
                raise ConnectionError("qx_cpu_serve closed the connection")
            got += k
        return buf

    def forward_parts(self, l, x, ids, skip, parts):
        import struct
        import time
        t0 = time.time()
        T, n = ids.shape
        x = np.ascontiguousarray(x, np.float32)
        hdr = struct.pack("<4i", l, T, n, x.shape[1])
        self.s.sendall(hdr + x.tobytes() + np.ascontiguousarray(ids, np.int32).tobytes() +
                       np.ascontiguousarray(skip, np.uint8).tobytes())
        r = struct.unpack("<i", self._recv(4))[0]
        if r < 0:
            raise ValueError("qx_cpu_serve: layer %d failed (%d)" % (l, r))
        rows = np.frombuffer(self._recv(4 * T * n * x.shape[1]), np.float32).reshape(T, n, -1)
        cold = ~skip.astype(bool)
        parts[cold] = rows[cold]
        self.sec += time.time() - t0
        return r

    def forward_sum(self, l, x, ids, skip, w):
        """the CPU's slots of layer l weighted and summed per token -> [T, K] (a tenth of forward_parts' bytes; the
        order of the sum differs from the card's combine: for routing traces, not for exact decoding)"""
        import struct
        import time
        t0 = time.time()
        T, n = ids.shape
        x = np.ascontiguousarray(x, np.float32)
        hdr = struct.pack("<4i", -l - 1, T, n, x.shape[1])
        self.s.sendall(hdr + x.tobytes() + np.ascontiguousarray(ids, np.int32).tobytes() +
                       np.ascontiguousarray(skip, np.uint8).tobytes() + np.ascontiguousarray(w, np.float32).tobytes())
        r = struct.unpack("<i", self._recv(4))[0]
        if r < 0:
            raise ValueError("qx_cpu_serve: layer %d failed (%d)" % (l, r))
        out = np.frombuffer(self._recv(4 * T * x.shape[1]), np.float32).reshape(T, -1)
        self.sec += time.time() - t0
        return out

    def stats(self):
        return {"seconds": self.sec, "bytes": 0}


def rms(x, w, eps, group=None):
    if group is not None:
        s = x.shape
        x = x.reshape(*s[:-1], -1, group)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        return x.reshape(s) * w
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


# whether KINDI_QXG_LMAX came from the environment (True) or from the configured ctx (False) when the server set it up;
# None: not known (the model was opened directly), then its presence in the environment decides. Set by qwen4exp_gen.
LMAX_FROM_ENV = None


class Model(object):
    """devices: CUDA device numbers; the layers are split over them in this order (the output head on the last).
    expert_gb: VRAM for hot experts on each card (None: what is free after the dense weights and reserve_gb).
    cpu_experts: the cores of the CPU expert pool ("" with every expert on the cards).
    mtp: the MTP head file (kindi/qwen4exp_mtp_import.py) or None; its layer and all its experts go on the last card."""

    def __init__(self, path, devices=(0,), expert_gb=None, reserve_gb=1.2, usage=None, cpu_experts=None,
                 split=None, log=print, mtp=None):
        # the MTP head: the given file, else KINDI_MTP_FILE, else next to the model the compact head
        # (qwen4exp-mtp-q2.gguf, Q2_0 experts, tools/qwen4exp_mtp_compact.py; KINDI_MTP_COMPACT=0 skips it) or
        # qwen4exp-mtp.gguf; KINDI_MTP=0 leaves it out
        if os.environ.get("KINDI_MTP", "1") == "0":
            mtp = None
        elif mtp is None:
            here = os.path.dirname(os.path.abspath(path))
            names = ["qwen4exp-mtp.gguf"]
            if os.environ.get("KINDI_MTP_COMPACT", "1") != "0":
                names.insert(0, "qwen4exp-mtp-q2.gguf")
            near = os.environ.get("KINDI_MTP_FILE") or next(
                (os.path.join(here, n) for n in names if os.path.exists(os.path.join(here, n))), "")
            mtp = near if near and os.path.exists(near) else None
        # KINDI_QXG_KVSHARE (1.2, default 1): one copy of the attention K/V and indexer keys. The prompt writes its rows
        # into the decoder's caches (kv_buffers, ik_buffer) and its state holds views of them, so the decoder's load()
        # copies nothing and the plan counts the context's K/V once: the same values (fp32), the same bits. 3090,
        # 32K context: the second fp32 copy (about 1.5 GB) left 450 of 10,240 experts on the CPU (served write 97-103
        # against 112-120 tok/s with every expert on the card, a 4K read 4.4 s against 1.1 s). A state that is not
        # such a view (a copied state) keeps its own tensors and is copied as before. (qwen35moe sets its own: fp16)
        if "kv_share" not in self.__dict__:
            self.kv_share = os.environ.get("KINDI_QXG_KVSHARE", "1") == "1"
            self._kvbuf = {}
        self._ikbuf = {}
        from kindi.qwen35moe_ref import open_model
        self.ref = open_model(path, mtp=mtp)     # the config, the file's tensors, and the host-side helpers
        self.ref.gdn_heads = "tile"
        m = self.ref
        global H, PGEMM, PFUSE, CAUSAL_PREFILL
        H = m.H                                  # the stream width from the file (Flash-Next 2560, Qwen4-35B-A3B 2048)
        ety = m.w.t["blk.0.ffn_gate_exps.weight"][3]
        kquant = ety in (Q.Q4_K, Q.Q5_K, Q.Q6_K)
        # Qwen4-35B-A3B's shapes (256 experts of 512 rows) take these settings with any expert format: with the
        # default 64-value down input blocks, Qwen4-35B-A3B-TableFree's IQ3_XXS / IQ4_XS experts were wrong on the
        # card and the CPU alike (rel. error 0.44-1.3 against the fp32 decode; 0.017 with 256-value blocks), and its
        # kindi verify gave 190 of 242 against llama.cpp
        if getattr(m, "arch", "qwen4exp") != "qwen35moe" and (kquant or getattr(m, "n_exp", 0) == 256):
            # a qwen4exp file with K-quant experts (Qwen4-35B-A3B Q4_K_M): the A3B engine's K-quant settings
            # (kindi/qwen35moe_gpu.py): 256-value activation blocks for the down input too (with the default 64 the
            # card's Q4_K down products are wrong: one expert rel. error 0.87 against 0.017), 1,024-token prompt
            # chunks, the card cache as large as it fits, and fp32 prompt GEMMs on the exact path
            os.environ.setdefault("KINDI_QX_DN", "256")
            from kindi.qx_gpu import Kernels as _K
            _K.dv8_model = not _qxg.is_hip() and getattr(m, "n_exp", 0) == 256   # Qwen4-35B-A3B: its Q8_0 decode products on k_dv8
            # KINDI_QXG_FACT (default on for Qwen4-35B-A3B, q4perf 1.0): its Q4_K experts on float activations; the
            # int8 blocks made the decode and prompt paths disagree by 0.4-2.7 logits (tools/qwen4exp_decode_check.py).
            # NVIDIA: every card. sm_80+: the prompt's float kernels k_xr_q4k / k_xf_q4k (tensor-core code); an older card
            # (Pascal) runs the prompt's hot experts on the one-token float kernels (k_gus4f / k_dns4f, a slot a pick:
            # the card's rows have the decode's bits; an Tesla P40 gave 183 of 194 reference tokens, with a real miss, on
            # int8 blocks, and 186 of 194 with float ones). AMD (q4-amdpf): RDNA3 / RDNA4 WMMA cards (prompt
            # k_xf_wt* / k_xr_wt*, decode k_gus4f / k_dns4f); cards without WMMA keep the int8 forms
            q4 = getattr(m, "n_exp", 0) == 256
            # (Q4_K experts only: the float-activation kernels read Q4_K blocks)
            _K.FACT = (q4 and kquant and os.environ.get("KINDI_QXG_FACT", "1") != "0"
                       and (all(_qxg.wmma(d) for d in devices) if _qxg.is_hip()
                            else _K.dv8_model))
            os.environ["KINDI_QXG_FACT_CPU"] = "1" if _K.FACT else "0"     # the CPU experts alike (kindi/qx_cpu.c)
            if _K.dv8_model and self._q4_one_card(m, devices) and os.environ.get("KINDI_QXG_Q4CARD", "1") != "0":
                # Qwen4-35B-A3B with every expert on one card (a 24 GB card; KINDI_QXG_Q4CARD=0: off), q4perf: the
                # prompt in 2,048-token chunks layer by layer (each layer's matrices dequantized once, its experts
                # for up to 8,192 tokens in one call); in the fast mode also Gated DeltaNet on k_gdn4 (4x the blocks
                # of k_gdn's scan), fp16 prompt GEMMs, the fused prompt kernels and the causal key prefix (the 0.8
                # prompt profile's items). 3090: read 2K 2,082 -> 3,411, 8K 1,910 -> 3,230 tok/s (1.0 engine).
                # Every variable set in the environment wins.
                os.environ.setdefault("KINDI_QXG_CHUNK", "2048")
                os.environ.setdefault("KINDI_QXG_LAYER_MAJOR", "1")
                os.environ.setdefault("KINDI_QXG_LM_TOK", "8192")
                if os.environ.get("KINDI_FAST", "1") == "1":
                    if "KINDI_QXG_GDN4" not in os.environ:
                        _K.GDN4 = True                    # (other sums than k_gdn's: the fast mode only)
                    if "KINDI_FAST_ATTN" not in os.environ:
                        FAST["attn"] = "qsafa"            # the prompt's attention on k_qsa_fa
                    PGEMM = os.environ.get("KINDI_QXG_PGEMM", "fp16")
                    PFUSE = os.environ.get("KINDI_QXG_PFUSE", "1") == "1"
                    CAUSAL_PREFILL = os.environ.get("KINDI_QXG_CAUSAL_PREFILL", "1") == "1"
            elif (q4 and _qxg.is_hip() and _K.FACT and self._q4_one_card(m, devices)
                  and os.environ.get("KINDI_QXG_Q4CARD", "1") != "0"):
                # AMD RDNA3 / RDNA4 (q4-amdpf, 1.0): Qwen4-35B-A3B with every expert on one card, the prompt as on
                # NVIDIA: 2,048-token chunks layer by layer, experts for up to 8,192 tokens in one call (k_xr_wt's
                # tiles full: 780M T=4096 80 ms a layer); Gated DeltaNet on k_gdn_chunk on gfx11 (one launch a layer
                # call); in the fast mode the fused prompt kernels and the causal key prefix. 780M read 4K 174 -> 331
                # tok/s with k_hg_wt. Every variable set in the environment wins.
                os.environ.setdefault("KINDI_QXG_CHUNK", "2048")
                os.environ.setdefault("KINDI_QXG_LAYER_MAJOR", "1")
                os.environ.setdefault("KINDI_QXG_LM_TOK", "8192")
                # Gated DeltaNet on pf_core (k_gdn_chunk / two-pass k_gdn_wy): the 128-token scan launches took 69% of
                # an R9700 4K read (2.3 s)
                os.environ.setdefault("KINDI_QXG_GDN_FUSED", "1")
                # The precise prompt (default; KINDI_QXG_Q4FAST=1 brings back the lossy fast items): the shipped
                # default must keep decode and prompt within 1e-4 (tools/qwen4exp_decode_check.py), and every int8 or
                # fp16 step in the prompt broke that (diffs 1-6). So: dense products on the hi + lo WMMA kernels
                # (PGEMM fp32 -> k_q8h_wt / k_hgx_wt), experts on hi + lo (k_xf_wt), fp32 attention, no int8 dense
                # (Q8W) or XR8 experts; the fp32 fused prompt kernels and the causal key prefix stay on (fp32 rounding
                # only). Every variable set in the environment wins.
                global Q8W, Q4FA
                fast = os.environ.get("KINDI_FAST", "1") == "1"
                if os.environ.get("KINDI_QXG_Q4FAST", "0") != "1":
                    # 780M decode_check (12-05, no top-token change allowed): XR8 experts and fp16 attention each and
                    # together keep 9/9; any int8 (Q8W) or fp16 (PGEMM fp16) dense product changes a top token. So
                    # the default: precise dense, XR8 experts, fp16 causal attention (in the fast mode)
                    PGEMM = os.environ.get("KINDI_QXG_PGEMM", "fp32")
                    Q8W = os.environ.get("KINDI_QXG_Q8W", "0") == "1"
                    Q4FA = os.environ.get("KINDI_QXG_Q4FA", "1" if fast else "0") == "1"
                    _K.FR8 = os.environ.get("KINDI_QXG_XR8", "1" if fast else "0") == "1"
                    if "KINDI_FAST_ATTN" not in os.environ:
                        # past the indexer's 2,048 keys (QSA) the precise k_hgxx_wt products: faster than the PyTorch
                        # fp16 score blocks (R9700 4K read 1,863 with those against 2,849)
                        FAST["attn"] = ""
                    fast = True                           # (the fp32 items below)
                if fast:
                    PFUSE = os.environ.get("KINDI_QXG_PFUSE", "1") == "1"
                    CAUSAL_PREFILL = os.environ.get("KINDI_QXG_CAUSAL_PREFILL", "1") == "1"
            os.environ.setdefault("KINDI_QXG_CHUNK", "1024")
            os.environ.setdefault("KINDI_QXG_CAL", "0")
            if os.environ.get("KINDI_FAST", "1") == "0" and "KINDI_QXG_PGEMM" not in os.environ:
                PGEMM = "fp32"
        W = m.w
        self.devices = [torch.device("cuda", d) for d in devices]
        self.L = m.L
        self.log = log
        if cpu_experts is None:                  # one thread per physical core (kindi.cores)
            from .cores import default_cpu_list
            cpu_experts = default_cpu_list()
        self.flash_stream = (os.environ.get("KINDI_QXG_FLASH_STREAM", "0") == "1"
                             and getattr(m, "arch", "qwen4exp") == "qwen4exp"
                             and (m.H, m.L) == (2560, 48) and len(self.devices) == 1
                             and _qxg.tensor_cores(self.devices[0]) and not cpu_experts.startswith("tcp:"))
        if self.flash_stream:
            # The staged Flash-Next profile retains individual overrides for placement and cache experiments.
            for key, value in {"KINDI_QXG_STREAM_STAGE": "1", "KINDI_QXG_RING": "64", "KINDI_QXG_HOST_STAGES": "2",
                               "KINDI_QXG_COMPACT_STREAM": "1", "KINDI_QXG_LM_TOK": "9216",
                               "KINDI_QXG_PREFETCH_PREFIX": "128", "KINDI_QXG_PREFETCH_ORDER": "usage",
                               "KINDI_QXG_PROFILE": "0", "KINDI_QXG_WILLNEED": "0", "KINDI_QXG_PLE_LOCK": "0",
                               "KINDI_QX_DNCOPY": "0", "KINDI_QX_NIB": "0", "KINDI_QX_NUMA": "0"}.items():
                os.environ.setdefault(key, value)
            self.log("Flash-Next: staged prompt expert profile selected")
        self._pre_g = (PGEMM, PFUSE, CAUSAL_PREFILL)   # the prompt settings before the stream's profile (B6)
        self.autopin = self._auto_pin(m, devices, cpu_experts, path)
        self._willneed()
        self._g_defaults(cpu_experts)
        lib()
        # layer split by dense bytes (the experts are placed after it)
        dense = {l: sum(self._nbytes(n) for n in W.t if n.startswith("blk.%d." % l) and "_exps." not in n)
                 for l in range(self.L)}
        if split is None:
            n = len(self.devices)
            tot, acc, split, cur = sum(dense.values()), 0, [], 0
            for l in range(self.L):
                acc += dense[l]
                split.append(cur)
                if cur < n - 1 and acc >= tot * (cur + 1) / n:
                    cur += 1
        self.dev_of = list(split)
        # dense weights to the cards: raw blocks for the matrices, fp32 for the vectors
        self.mat, self.vec = {}, {}
        q8r = _q8r_on(mtp)
        for name in W.t:
            if "_exps." in name or name in ("token_embd.weight", "per_layer_token_embd.weight"):
                continue
            d = self._dev_of_name(name)
            mm, base, ne, ty = W.t[name]
            if len(ne) == 2 and ne[1] > 1 and not name.endswith("conv1d.weight"):
                raw = np.frombuffer(mm, np.uint8, self._nbytes(name), base)
                if q8r and ty == Q.Q8_0 and ne[0] % 256 == 0:
                    self.mat[name] = (torch.from_numpy(q8r_regroup(raw)).to(d), Q8R, ne[1], ne[0])
                    continue
                self.mat[name] = (torch.from_numpy(raw.copy()).to(d), ty, ne[1], ne[0])
            else:
                self.vec[name] = W.get(name).float().to(d)
        torch.cuda.synchronize()
        self.mtp = bool(mtp)
        lib().tc_drafting = self.mtp            # KINDI_QXG_TC=auto: with the head, every decode product on tensor cores
        self.cache_of = {}                     # layer -> its card's CardCache
        self.slot = {}                         # layer -> int32 array [n_exp]: slot on the card or -1
        self.hot = {}                          # layer -> uint8 tensor [n_hot][gate|up|down]
        self.hot_count = {}
        if self.mtp:                           # the head's 512 experts (IQ4_NL 1.41 GB, Q2_0 0.71 GB), on the last card
            # KINDI_MTP_HEAD_N (default: all): only the head's N most-used experts on the card, by the counts in
            # KINDI_MTP_USAGE (a JSON list of n_exp counts, written by a run with KINDI_MTP_USAGE_OUT; without it the
            # first N); a pick of an expert not on the card adds nothing to the draft (drafts only: the verifying
            # pass is the main model's, so the output stays exact; acceptance may drop)
            hn = int(os.environ.get("KINDI_MTP_HEAD_N", "0") or 0)
            hexp = list(range(m.n_exp))
            if 0 < hn < m.n_exp:
                uf = os.environ.get("KINDI_MTP_USAGE")
                cnt = np.asarray(json.load(open(uf)), np.int64) if uf else np.zeros(m.n_exp, np.int64)
                hexp = sorted(int(e) for e in np.argsort(-cnt, kind="stable")[:hn])
            self._load_hot(self.L, hexp, self.devices[-1])
            self.head_counts = None
            if os.environ.get("KINDI_MTP_USAGE_OUT"):
                # every pick of every head step (drafts and cache rows alike), written to the file at exit (made
                # here, before any graph capture, so the graphs keep a fixed buffer)
                import atexit
                self.head_counts = torch.zeros(m.n_exp, dtype=torch.int32, device=self.devices[-1])
                out_path = os.environ["KINDI_MTP_USAGE_OUT"]
                atexit.register(lambda: json.dump(self.head_counts.cpu().tolist(), open(out_path, "w")))
            self.log("MTP head: layer %d on %s, %d experts %s (%.2f GB)" % (
                self.L, self.devices[-1], m.n_exp, Q.NAMES.get(W.t["blk.%d.ffn_gate_exps.weight" % self.L][3]),
                self.hot[self.L].numel() / 1e9))
            self._load_draft_vocab(W)
        # hot experts
        eb = {}
        for l in range(self.L):
            eb[l] = sum(self._nbytes("blk.%d.ffn_%s_exps.weight" % (l, k)) for k in ("gate", "up", "down")) // m.n_exp
        self.eb = eb
        spec = moe.MoESpec(range(self.L), m.n_exp, m.n_used, eb)
        # the seed profile: the given one, else KINDI_QXG_USAGE (a routing trace's OUT.json), else the shipped one
        use = moe.Usage.load(spec, usage or os.environ.get("KINDI_QXG_USAGE")
                             or os.path.join(HERE, getattr(m, "usage_file", "qwen4exp-experts.json")))
        self._prefetch_priority = {
            l: np.argsort(-np.asarray(counts, dtype=np.float64), kind="stable") for l, counts in use.counts.items()
        }
        # the last session's decode set (written by the adaptive cache, kindi/qwen4exp_cache.py save_hot): those
        # experts first, so a fresh start decodes like a warmed-up one (B23: card hits 0.10 -> 0.38 over the first
        # ~100 tokens of a cold start; the first run's decode 14.6-18.3 against 19.9-20.1). Placement only: no bits.
        self.hotset_path = hotset_path(path)
        saved = load_hotset(self.hotset_path, m.n_exp)
        if saved and use.has_counts():
            top = max(max(c) for c in use.counts.values()) + 1.0
            for l, es in saved.items():
                if l in use.counts:
                    for e in es:
                        use.counts[l][e] += top
            self.log("card cache seeded from the last session's decode set (%d experts, %s)" % (
                sum(len(v) for v in saved.values()), self.hotset_path))
        for di, dv in enumerate(self.devices):
            layers = [l for l in range(self.L) if self.dev_of[l] == di]
            if expert_gb is not None:
                room = expert_gb[di] * 1e9 if isinstance(expert_gb, (list, tuple)) else expert_gb * 1e9
            else:
                # what is free after the dense weights, less what grows with the context on this card: the
                # decoder's caches, the prompt state and one prompt chunk's attention scores (at the decode cache
                # length KINDI_QXG_LMAX), and the fixed reserve (CUDA context, graphs, work buffers)
                free, _ = torch.cuda.mem_get_info(dv)
                # B12 (11-16, 3060): decode is not limited by the card's expert cache when the CPU experts are fast
                # (no cache at all decodes at the same speed), and a cache 2.1 GB smaller than the free memory decodes
                # 9% faster (the card's own expert work is on the token's critical path). That holds where the CPU
                # pool's measured rate is a fair share of the card's bandwidth: _cache_cal decides, the old reserve
                # otherwise; KINDI_QXG_RESERVE_GB sets the whole reserve
                cal_gb = 0.0 if os.environ.get("KINDI_QXG_RESERVE_GB") else self._cache_cal(dv, path, cpu_experts)
                reserve_gb = float(os.environ.get("KINDI_QXG_RESERVE_GB") or (reserve_gb + cal_gb))
                self._draft_bytes = 0.0
                self._fit_context(layers, free - reserve_gb * 1e9, dv)
                room = free - reserve_gb * 1e9 - self._context_bytes(layers)
                # the drafter's decode-time buffers (window states, value rows, margin) come out of the calibration's
                # reserve first, only the rest out of the expert cache; they and the layer-major prefill's buffers
                # are never held at once, so the cache gives up the larger of the two rests, not their sum
                draft_take = max(0.0, self._draft_bytes - cal_gb * 1e9)
                if self._draft_bytes:
                    self.log("drafting buffers: %.2f GB, %.2f GB of it from the calibration's reserve" % (
                        self._draft_bytes / 1e9, min(self._draft_bytes, cal_gb * 1e9) / 1e9))
                lm_take = 0.0
                lmb = 0.0
                if self.layer_major in ("auto", True):
                    Fd = m.w.t["blk.0.ffn_gate_exps.weight"][2][1]
                    lmb = self._lm_bytes(getattr(self, "prompt_chunk", 1024), Fd,
                                         int(os.environ.get("KINDI_QXG_LMAX", "8192")))
                    # the calibration's reserve (memory the decode does not want for experts, B12) holds the
                    # layer-major prefill's memory first: only the rest comes out of the expert cache (B23, 3060:
                    # layer-major forced took it all from the cache, card hits 0.38 -> 0.01, decode 20 -> 17.5)
                    take = max(0.0, lmb - cal_gb * 1e9)
                    if self.layer_major is True:         # forced: _context_bytes counted all of it already
                        room += lmb
                    if self.layer_major == "auto":
                        # on where its memory leaves the experts a real share of the card (KINDI_QXG_LM_MIN_HOT_GB,
                        # 3), or comes out of the calibration's reserve alone
                        self.layer_major = take == 0 or room - take >= float(
                            os.environ.get("KINDI_QXG_LM_MIN_HOT_GB", "3")) * 1e9
                    if self.layer_major:
                        lm_take = take
                    self.log("layer-major prompt %s: %.2f GB it needs, %.2f GB of it from the calibration's reserve; "
                             "%.2f GB for the experts" % ("on" if self.layer_major else "off (not enough card memory)",
                                                          lmb / 1e9, min(lmb, cal_gb * 1e9) / 1e9,
                                                          (room - max(lm_take, draft_take)) / 1e9))
                room -= max(lm_take, draft_take)
                # KINDI_QXG_FIT_MARGIN_GB (1.0 with the layer-major prompt on, else 0): card memory the plan does not
                # see. 0.9.5 on a 3090 (Qwen4, 20,480 context, every expert on the card, the plan "18.83 GB for the
                # experts" against 18.12 used): the decoder's full-context buffers (0.98 GiB, made at the first
                # decode) stay while a later long prompt's layer-major read peaks 1.76 GiB on top, and about 0.55 GB of
                # allocations made after this measurement plus the allocator's slack left 0.15 GiB; a 15K agent
                # prompt beside a load test then ran out of memory. With the margin the least used experts (1-2%)
                # run on the CPU instead.
                margin = float(os.environ.get("KINDI_QXG_FIT_MARGIN_GB") or (1.0 if self.layer_major else 0.0)) * 1e9
                if margin:
                    room -= margin
                    self.log("fit margin: %.2f GB of card memory kept out of the expert plan (KINDI_QXG_FIT_MARGIN_GB)"
                             % (margin / 1e9))
            room = max(0.0, room)
            sp = moe.MoESpec(layers, m.n_exp, m.n_used, {l: eb[l] for l in layers})
            u = moe.Usage(sp, {l: use.counts[l] for l in layers}) if use.has_counts() else moe.Usage(sp)
            pl = moe.plan(sp, u, room, min_card=0)
            place = {l: pl.on(l, "card") for l in layers}
            # KINDI_QXG_EXT (auto: on with the MTP head, on one card with a measured plan, Linux; 1 also without the
            # head, 0 off): the elastic tail. Without drafting a bigger cache decodes slower on the 3060 (B28 R3: 17.4
            # against 19.3; B55: plain decode after a long read 14 tok/s with the tails). What the prompt's
            # buffers take (the stream's chunk buffers, the scores, layer-major's) sits idle while the decode runs
            # (B26: peak 8.1 of 12 GB); that much (less the drafter's window buffers and a margin,
            # KINDI_QXG_EXT_MARGIN_GB 0.25; KINDI_QXG_EXT_GB sets it) of the plan's next experts gets slots in tails of
            # the class buffers that have card memory only between prompt reads (CardCache.ext_on / ext_off)
            ext = None
            ext_mode = os.environ.get("KINDI_QXG_EXT", "auto")
            if (expert_gb is None and len(self.devices) == 1 and (ext_mode == "1" or ext_mode == "auto" and self.mtp)
                    and os.name != "nt"):
                xb = float(os.environ.get("KINDI_QXG_EXT_GB", "0") or 0) * 1e9
                self._ext_keep = None
                if not xb:
                    # rc7: sized from the free card memory when the decode starts (CardCache.ext_on): the plan's next
                    # experts up to KINDI_QXG_EXT_MAX_GB (4) get tail slots (address space only), and each decode start
                    # backs as many as leave KINDI_QXG_EXT_KEEP_GB (1.5) of the card free (B64-B65, 3060: a 2.5-3 GB
                    # tail, 34.2-34.5 tok/s against 31.6 with the 1.35 GB of the reserve rule)
                    xb = float(os.environ.get("KINDI_QXG_EXT_MAX_GB", "4")) * 1e9
                    self._ext_keep = float(os.environ.get("KINDI_QXG_EXT_KEEP_GB", "1.5")) * 1e9
                self.log("elastic cache: up to %.2f GB of tail slots, %s" % (
                    xb / 1e9, "backed while %.2f GB of the card stays free" % (self._ext_keep / 1e9)
                    if self._ext_keep is not None else "all backed (KINDI_QXG_EXT_GB)"))
                if xb > 0:
                    pl2 = moe.plan(sp, u, room + xb, min_card=0)
                    ext = {l: [e for e in pl2.on(l, "card") if e not in set(place[l])] for l in layers}
                    self.log("elastic cache: %.2f GB of tail slots (card memory only during the decode)" % (xb / 1e9))
            from kindi.qwen4exp_cache import CardCache
            cc = CardCache(self, dv, layers, place, ext=ext)     # slots by expert size; the slot tables and buffers
            cc.ext_keep = getattr(self, "_ext_keep", None)
            if os.environ.get("KINDI_QXG_ADAPT", "0") == "1" and not cc.start_adaptive():
                self.log("KINDI_QXG_ADAPT=1: the adaptive cache needs the qx_cpu library (Linux); static cache")
            for l in layers:
                self.cache_of[l] = cc
            n_hot = sum(len(place[l]) for l in layers)
            self.log("card %s: layers %d-%d, dense %.2f GB, %d hot experts (%.2f GB)" % (
                dv, layers[0], layers[-1], sum(dense[l] for l in layers) / 1e9, n_hot,
                sum(len(place[l]) * eb[l] for l in layers) / 1e9))
        if self.layer_major == "auto":             # a given expert_gb: no room was measured, so chunked
            self.layer_major = False
        self._autopin_verify()
        self.all_on_cards = all(self.hot_count[l] == m.n_exp for l in range(self.L))
        # drafting pays only while the head leaves enough of the card to the main model's experts (B4, 3060: the
        # head and its reserves halved the card's share of the picks and drafting lost): draft_ok when the hot set
        # is at least KINDI_MTP_MIN_HOT_GB (0 since B38: drafting pays with the head's small cache); logged
        hot_gb = sum(self.hot_count[l] * eb[l] for l in range(self.L)) / 1e9
        self.draft_ok = bool(self.mtp) and hot_gb >= float(os.environ.get("KINDI_MTP_MIN_HOT_GB", "0"))
        if self.mtp:
            self.log("drafting %s: %.2f GB of experts on the cards beside the head (KINDI_MTP_MIN_HOT_GB %s)" % (
                "pays (draft_ok)" if self.draft_ok else "would not pay (draft_ok false)", hot_gb,
                os.environ.get("KINDI_MTP_MIN_HOT_GB", "0")))
        self.cpu = getattr(self, "cpu", None)              # made by the cache calibration, or below
        if not self.all_on_cards and self.cpu is None:
            if cpu_experts.startswith("tcp:"):
                self.cpu = RemoteExperts(cpu_experts[4:])
            else:
                from kindi.qx_cpu import Experts
                self.cpu = Experts(path, cpu_experts, locked=self._locked_ram())
        self.times = {"cpu_experts": 0.0}

    # ---------------------------------------------------------------- setup helpers
    @staticmethod
    def _q4_one_card(m, devices):
        """one card that holds the dense matrices, every expert and 3 GB for the prompt and the context"""
        if len(devices) != 1:
            return False
        try:
            total = torch.cuda.get_device_properties(devices[0]).total_memory
        except Exception:  # noqa: BLE001 (no card)
            return False
        need = 0
        for name, (_mm, _off, ne, ty) in m.w.t.items():
            if name in ("token_embd.weight", "per_layer_token_embd.weight") or name.startswith("mtp."):
                continue
            n = 1
            for d in ne[1:]:
                n *= int(d)
            need += Q.nbytes(ty, int(ne[0])) * n
        return total >= need + (3 << 30)

    def _auto_pin(self, m, devices, cpu_experts, path):
        """1.1.1: KINDI_QXG_PIN=auto (default). Qwen4-35B-A3B on one NVIDIA sm_80+ card that cannot hold every expert
        (a 12 GB card), CPU experts in this process: when the RAM allows the lock (kindi.memfit.plan_pin, swap-aware),
        page-lock the experts (KINDI_QXG_PIN=1, which turns on the streamed prompt and its read profile), and turn on
        the mailbox pass (KINDI_QXG_PASS=1, which also enables MTP drafting) and the adaptive card cache
        (KINDI_QXG_ADAPT=1). 1.1 left them off: an RTX 3060 host with 62 GB read and wrote at 25-31 tok/s, against
        57 write with them. KINDI_QXG_PIN=0 keeps the 1.1 behaviour; any of the three set in the environment wins.
        Returns the decision (logged)."""
        for k in os.environ.pop("_KINDI_AUTOPIN_SET", "").split(","):    # an earlier load's choice: not given
            if k:
                os.environ.pop(k, None)
        if os.environ.get("KINDI_QXG_PIN", "auto") != "auto":
            return {"pin": os.environ.get("KINDI_QXG_PIN") == "1", "why": "KINDI_QXG_PIN=%s set" % os.environ["KINDI_QXG_PIN"]}
        why = None
        if getattr(m, "n_exp", 0) != 256 or getattr(m, "arch", "qwen4exp") != "qwen4exp":
            why = "not Qwen4-35B-A3B"
        elif _qxg.is_hip() or len(devices) != 1 or not _qxg.tensor_cores(torch.device("cuda", devices[0])):
            why = "needs one NVIDIA sm_80+ card"
        elif cpu_experts.startswith("tcp:"):
            why = "CPU experts in another process"
        elif self._q4_one_card(m, devices):
            why = "every expert fits on the card"
        if why:
            os.environ.pop("KINDI_QXG_PIN", None)              # ("auto": off, as 1.1)
            return {"pin": False, "why": why}
        from kindi import hostram, memfit
        exp = sum(Q.nbytes(ty, int(np.prod(ne))) for name, (mm_, b_, ne, ty) in m.w.t.items() if "_exps." in name)
        avail = hostram.available() or 0
        d = memfit.plan_pin(avail, exp, swap=memfit.swap_on())
        os.environ.pop("KINDI_QXG_PIN", None)
        if d["pin"]:
            # page-locking file pages can be refused (CUDA error 801 in some rented containers): try one page first,
            # and on a refusal keep the 1.1.0 behaviour (nothing set, nothing left locked)
            err = self._pin_probe(m, devices[0])
            if err:
                self.log("12 GB-card fast path (KINDI_QXG_PIN=auto): page-locking is not available here (CUDA error "
                         "%d): the 1.1.0 settings" % err)
                return {"pin": False, "why": "page-locking refused (CUDA error %d)" % err}
        if d["pin"]:
            set_ = [k for k in ("KINDI_QXG_PIN", "KINDI_QXG_PASS", "KINDI_QXG_ADAPT") if k not in os.environ]
            for k in set_:
                os.environ[k] = "1"
            os.environ["_KINDI_AUTOPIN_SET"] = ",".join(set_)
        self.log("12 GB-card fast path (KINDI_QXG_PIN=auto): %s" % d["note"])
        d["why"] = d["note"]
        return d

    def _autopin_verify(self):
        """B6: KINDI_QXG_PIN=auto chose the lock and the one-page probe passed, but locking the experts themselves
        failed (the probe cannot see every limit): the streamed prompt read through staging copies is slower than
        the 1.1.0 path (3060: 98-107 tok/s, and a 16K prompt out of card memory), so turn the stream, the layer-major
        prompt and the read profile off and drop the settings the auto path made; one log line"""
        if not (getattr(self, "autopin", None) or {}).get("pin") or not getattr(self, "stream", False):
            return
        if getattr(self, "_staged_stream", False):
            return
        caches = list({id(c): c for c in self.cache_of.values()}.values())
        ok = bool(caches)
        for cc in caches:
            if not getattr(cc, "pinned", False):
                cc.pinned = cc._pin()                  # (rolls back its own registrations when it fails)
            ok = ok and cc.pinned
        if ok:
            return
        global PGEMM, PFUSE, CAUSAL_PREFILL
        self.stream = False
        self.layer_major = False
        self.profile = False
        _PROFILE.clear()
        PGEMM, PFUSE, CAUSAL_PREFILL = self._pre_g
        for k in os.environ.pop("_KINDI_AUTOPIN_SET", "").split(","):
            if k:
                os.environ.pop(k, None)
        self.autopin = {"pin": False, "why": "page-locking the experts failed after the probe"}
        self.log("12 GB-card fast path (KINDI_QXG_PIN=auto): page-locking the experts failed after the probe passed: "
                 "streamed prompt off, the 1.1.0 settings")

    @staticmethod
    def _pin_probe(m, device):
        """page-lock one page of the first routed-expert tensor and release it: 0, or the CUDA error"""
        name = next((n for n in m.w.t if "_exps." in n), None)
        if name is None:
            return 0
        mm, base, ne, ty = m.w.t[name]
        page = 4096
        a = np.frombuffer(mm, np.uint8).ctypes.data
        lo = (a + base + page - 1) // page * page
        if lo + page > a + len(mm):
            return 0
        try:
            torch.zeros(1, device=torch.device("cuda", device))      # the primary context current on this thread
            cu = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
            r = cu.cuMemHostRegister_v2(ctypes.c_void_p(lo), ctypes.c_size_t(page), 0x08 | 0x02)
        except (OSError, AttributeError, RuntimeError):
            return -1
        if r == 0:
            cu.cuMemHostUnregister(ctypes.c_void_p(lo))
        return int(r)

    def _locked_ram(self):
        """bytes of RAM the engine has page-locked or will: the experts (KINDI_QXG_PIN=1, the prompt stream or
        KINDI_QXG_FETCH page-lock them) and the embedding tables (the PLE lock, decided in _willneed). The CPU experts'
        copies are budgeted beside them (kindi.memfit.qx_copies; rc3: a 125 GB host stalled after the lock)"""
        pin = (os.environ.get("KINDI_QXG_PIN", "0") == "1"
               or (getattr(self, "stream", False) and not getattr(self, "_staged_stream", False))
               or (os.environ.get("KINDI_QXG_FETCH", "0") or "0") != "0")
        exp = sum(Q.nbytes(ty, int(np.prod(ne))) for name, (mm_, b_, ne, ty) in self.ref.w.t.items()
                  if "_exps." in name) if pin else 0
        return exp + getattr(self, "_ple_locked", 0)

    def _cache_cal(self, dv, path, cpu_experts):
        """the extra reserve (GB) that shrinks the card's expert cache: 2.1 when the CPU experts' rate (one token, ten
        picks of real experts already in memory, the pool as configured) is at least KINDI_QXG_CAL_RATIO (0.05) of the
        card's memory bandwidth (B12: the 3060 host, about 30 of 334 GB/s), else 0 (the cache as large as it fits).
        The decision is kept per host, card, CPU set and model in ~/.cache/kindi/qwen4exp-cal.json and reused at
        every start (11-17: measuring at every start flipped it: a cold page cache made the CPU look disk-bound);
        a new measurement only replaces it when it lands clearly on the other side (below half or above twice the
        threshold). Logged. KINDI_QXG_CAL=0: no measurement, 0; KINDI_QXG_CAL=new: measure and store again."""
        mode = os.environ.get("KINDI_QXG_CAL", "1")
        if mode == "0" or cpu_experts.startswith("tcp:"):
            return 0.0
        if "extra_gb" in getattr(self, "cache_cal", {}):    # measured once (several cards)
            return self.cache_cal["extra_gb"]
        import json
        import socket
        import time
        ratio = float(os.environ.get("KINDI_QXG_CAL_RATIO", "0.05"))
        store = os.path.join(os.environ.get("KINDI_CPU_CACHE") or os.path.join(os.path.expanduser("~"), ".cache",
                                                                                      "kindi"), "qwen4exp-cal.json")
        key = "%s|%s|%s|%s|%d" % (socket.gethostname(), torch.cuda.get_device_name(dv), cpu_experts,
                                  os.path.basename(path), os.path.getsize(path))
        try:
            known = json.load(open(store))
        except (OSError, ValueError):
            known = {}
        prev = known.get(key) if mode != "new" else None
        m = self.ref
        try:
            if getattr(self, "cpu", None) is None:          # the CPU experts, made now (the plan needs their rate)
                from kindi.qx_cpu import Experts
                self.cpu = Experts(path, cpu_experts, locked=self._locked_ram())
            rng = np.random.default_rng(0)
            K = H
            ts, nb = [], 0
            for l in (1, m.L // 2, m.L - 2):
                eb = sum(self._nbytes("blk.%d.ffn_%s_exps.weight" % (l, k)) for k in ("gate", "up", "down")) // m.n_exp
                x = rng.standard_normal((1, K)).astype(np.float32)
                ids = rng.choice(m.n_exp, m.n_used, replace=False).astype(np.int32)[None]
                for rep in range(5):                         # the same experts: the first call reads their pages
                    parts = np.zeros((1, m.n_used, K), np.float32)    # in, the rest time the CPU's own rate
                    t = time.perf_counter()
                    self.cpu.forward_parts(l, x, ids, np.zeros((1, m.n_used), np.uint8), parts)
                    dt = time.perf_counter() - t
                    if rep:
                        ts.append(dt)
                        nb += m.n_used * eb
            cpu_gbs = nb / sorted(ts)[len(ts) // 2] / len(ts) / 1e9      # the median call
            a = torch.empty(64 << 20, dtype=torch.float32, device=dv)
            b = torch.empty_like(a)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            b.copy_(a)
            e0.record()
            for _ in range(5):
                b.copy_(a)
            e1.record()
            e1.synchronize()
            card_gbs = 5 * 2 * a.numel() * 4 / (e0.elapsed_time(e1) / 1e3) / 1e9
            del a, b
            torch.cuda.empty_cache()
        except Exception as e:                               # the old reserve
            self.log("cache calibration failed (%r): the cache as large as it fits" % (e,))
            return float(prev["extra_gb"]) if prev else 0.0
        r = cpu_gbs / card_gbs
        if prev is not None and (prev["extra_gb"] > 0) != (r >= ratio) and ratio / 2 <= r <= ratio * 2:
            extra, how = float(prev["extra_gb"]), "kept from %s (this run is near the threshold)" % prev["when"]
        else:
            extra, how = (2.1 if r >= ratio else 0.0), "measured"
            known[key] = {"extra_gb": extra, "ratio": round(r, 4), "when": time.strftime("%Y-%m-%d %H:%M")}
            try:
                os.makedirs(os.path.dirname(store), exist_ok=True)
                with open(store + ".tmp", "w") as f:
                    json.dump(known, f, indent=1)
                os.replace(store + ".tmp", store)
            except OSError:
                pass
        self.log("cache calibration: CPU experts %.1f GB/s, card %.0f GB/s (ratio %.3f, threshold %.3f), %s: %s" % (
            cpu_gbs, card_gbs, r, ratio, how,
            "the cache 2.1 GB smaller (decode is not cache-bound here)" if extra else "the cache as large as it fits"))
        self.cache_cal = {"cpu_gbs": round(cpu_gbs, 2), "card_gbs": round(card_gbs, 1), "extra_gb": extra}
        return extra

    def _g_defaults(self, cpu_experts):
        """phase G's defaults (B3: the DN 64 gate 174/174, prompt 63 -> 169 tok/s), where the cards support them:
        - KINDI_QX_DN (the down input's blocks): 64 when every card is sm_80+ and the CPU experts are in this process
          (a remote CPU server reads its own environment, so it stays 32 there unless set on both sides); set into
          the environment so the CPU library uses the same blocks (card rows == CPU rows needs both)
        - KINDI_QXG_TCX (the prompt's experts on int8 tensor cores): auto = sm_80+
        - KINDI_QXG_STREAM (the prompt's experts all on the card): auto = sm_80+, one card, in-process CPU experts and
          the experts page-locked (KINDI_QXG_PIN=1: all routed experts locked, Flash-Next about 50 GB, Qwen4-35B-A3B
          Q4_K_M 18.1 GB; KINDI_QXG_PIN=auto decides from their real size, Model._auto_pin)
        - prompt_chunk: the chunk the callers should feed (4096 with the stream, else 256)
        Any of them set explicitly wins."""
        sm80 = all(_qxg.tensor_cores(d) for d in self.devices)
        local = not cpu_experts.startswith("tcp:")
        dn = int(os.environ.get("KINDI_QX_DN") or (64 if sm80 and local else 32))
        os.environ["KINDI_QX_DN"] = str(dn)
        lib().DN = dn
        try:
            from kindi import qx_cpu
            if qx_cpu._lib is not None:                # already loaded: set its copy of the switch too
                ctypes.c_int.in_dll(qx_cpu._lib, "qx_dn").value = dn
        except Exception:
            pass
        tcx = os.environ.get("KINDI_QXG_TCX", "auto")
        # auto: NVIDIA sm_80+ (mma.sync) or AMD RDNA3 (WMMA, k_xmm_wm), on every card
        self.tcx = (all(_qxg.tensor_cores(d) or _qxg.wmma(d) for d in self.devices) if tcx == "auto"
                    else tcx == "1")
        stream = os.environ.get("KINDI_QXG_STREAM", "auto")
        can_stream = sm80 and local and len(self.devices) == 1
        self._staged_stream = can_stream and os.environ.get("KINDI_QXG_STREAM_STAGE", "0") == "1"
        direct = os.environ.get("KINDI_QXG_PIN", "0") == "1"
        self.stream = can_stream and (direct or self._staged_stream) if stream == "auto" else stream == "1"
        # 1024 with the stream: as fast as 4096 on the 3060 (B3: 131 against 126 tok/s at 4K), and its chunk buffers
        # (reserved in the expert plan) are a quarter, so about 0.8 GB more of the card holds experts while decoding
        self.prompt_chunk = int(os.environ.get("KINDI_QXG_CHUNK") or (1024 if self.stream else 256))
        # the prompt layer by layer (each expert streamed once per KINDI_QXG_LM_TOK tokens, not once per chunk):
        # KINDI_QXG_LAYER_MAJOR: auto (default with the stream: on when the card memory allows, decided in the
        # expert plan), 1, 0
        lm = os.environ.get("KINDI_QXG_LAYER_MAJOR", "auto")
        self.layer_major = (False if not self.stream else "auto") if lm == "auto" else lm == "1"
        # the 0.8 prompt-read profile (PROFILE_*): on with the stream (KINDI_QXG_PROFILE=0: off). With the fast mode
        # on (the default) it also takes the fp16 prompt GEMMs, the fused prompt kernels and the causal key prefix
        # (KINDI_QXG_PGEMM, KINDI_QXG_PFUSE, KINDI_QXG_CAUSAL_PREFILL; they change the prompt's rounding, as TF32 does)
        global PGEMM, PFUSE, CAUSAL_PREFILL
        self.profile = bool(self.stream) and os.environ.get("KINDI_QXG_PROFILE", "1") != "0"
        if self.profile:
            _PROFILE.update(PROFILE_BASE)
            if os.environ.get("KINDI_FAST", "1") == "1":
                PGEMM = os.environ.get("KINDI_QXG_PGEMM", "fp16")
                PFUSE = os.environ.get("KINDI_QXG_PFUSE", "1") == "1"
                CAUSAL_PREFILL = os.environ.get("KINDI_QXG_CAUSAL_PREFILL", "1") == "1"
        self.log("phase G: down blocks %d, prompt experts on tensor cores %s, streamed %s, prompt chunk %d, "
                 "prompt-read profile %s" % (dn, "on" if self.tcx else "off", "on" if self.stream else "off",
                                             self.prompt_chunk, "on (%s prompt GEMMs)" % PGEMM if self.profile else "off"))
        self.log(fast_summary())

    def _willneed(self):
        """the token and per-layer token embedding tables are read row by row on the host for every token (about 17
        random rows a token from a 29 GB table): on a spinning disk each row not in the page cache is a seek (B3:
        about 110 ms of every draft window). Ask the kernel to read them in the background now: KINDI_QXG_WILLNEED
        auto (default: only when the available RAM covers them with a margin), 1 (always), 0 (never)."""
        mode = os.environ.get("KINDI_QXG_WILLNEED", "auto")
        if mode == "0":
            return
        import mmap as _mm
        if not hasattr(_mm, "MADV_WILLNEED"):
            return
        tabs = []
        for name in ("per_layer_token_embd.weight", "token_embd.weight"):
            if name in self.ref.w.t:
                mm, base, ne, ty = self.ref.w.t[name]
                tabs.append((mm, base, Q.nbytes(ty, int(np.prod(ne)))))
        need = sum(n for _, _, n in tabs)
        avail = 0
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        avail = int(line.split()[1]) * 1024
        except OSError:
            pass
        # auto: only when the RAM that is available covers the tables with room to spare (16 GB + a quarter of the
        # tables); otherwise the read-ahead would push out pages worth more than these rows
        if mode == "auto" and avail < need * 1.25 + 16e9:
            self.log("embedding tables: %.1f GB, %.1f GB of RAM available: no read-ahead (KINDI_QXG_WILLNEED=1 forces it)"
                     % (need / 1e9, avail / 1e9))
            return
        tot = 0
        for mm, base, n in tabs:
            lo = base // _mm.PAGESIZE * _mm.PAGESIZE
            try:
                mm.madvise(_mm.MADV_WILLNEED, lo, min(len(mm) - lo, n + base - lo))
                tot += n
            except (OSError, ValueError):
                pass
        if tot:
            self.log("embedding tables: %.1f GB asked into the page cache (read ahead in the background; %.0f GB of RAM "
                     "available)" % (tot / 1e9, avail / 1e9))
        # KINDI_QXG_PLE_LOCK (auto: when the RAM covers them after the experts' page lock): the tables' pages locked (read
        # in, then never evicted), on a background thread. B30 (3060 host, spinning disk): with DeepSeek's page
        # cache beside it, 7 of the 29 GB per-layer table had been evicted, and decode on new text ran at 14.3 tok/s
        # against 19.3 on text whose rows were cached. Same bytes: no bits change.
        lock = os.environ.get("KINDI_QXG_PLE_LOCK", "auto")
        if lock == "0":
            return
        if lock == "auto" and _qxg.is_hip():
            # AMD: registering file-backed pages (hipHostRegister) while kernels run makes the KFD driver evict the
            # process's queues; on the 780M that preemption failed (MES msg=3) and the GPU reset (f091-amd, 11-29).
            # The read-ahead above stays; KINDI_QXG_PLE_LOCK=1 forces the lock.
            self.log("embedding tables: not locked in RAM on AMD (KINDI_QXG_PLE_LOCK=1 forces it)")
            return
        if lock == "auto":
            # what stays available once the experts are page-locked too (KINDI_QXG_PIN=1: all of them), with the same
            # headroom as the read-ahead: smaller hosts keep the read-ahead only
            # C1a: the experts count whether or not they are locked: they have to stay cached for the speed, and the
            # table lock next to them took a 92 GB host into 77 minutes of thrash (C3; kindi.memfit)
            from . import memfit
            exp = sum(Q.nbytes(ty, int(np.prod(ne))) for name, (mm_, b_, ne, ty) in self.ref.w.t.items()
                      if "_exps." in name)
            pin = exp if os.environ.get("KINDI_QXG_PIN", "0") == "1" else 0
            fit = memfit.plan_flashnext(avail, experts=exp, tables=need, pinned=pin)
            self.log("host RAM %.0f GB available: %s" % (avail / 1e9, fit["note"]))
            if not fit["lock_tables"]:
                self.log("embedding tables: not locked in RAM (KINDI_QXG_PLE_LOCK=1 forces it)")
                return
        self._ple_locked = need                            # counted by the CPU experts' copies (_locked_ram)
        import threading

        dv0 = self.devices[0]

        def run():
            torch.cuda.set_device(dv0)                   # the primary context current on this thread
            torch.cuda.synchronize(dv0)
            cu, done, t0 = lib().cu, 0, time.time()
            for mm, base, n in tabs:
                a0 = np.frombuffer(mm, np.uint8).ctypes.data
                # the whole pages inside the table only: a page it shares with a neighbouring tensor may be locked by
                # the experts' page lock too (KINDI_QXG_PIN), and a second registration of a page fails (CUDA error
                # 712: Qwen4-35B-A3B's per-layer table sits next to expert tensors, and the experts were then left
                # unlocked, so the streamed prompt read went through staging copies). Its edge rows stay cached.
                lo = (base + _mm.PAGESIZE - 1) // _mm.PAGESIZE * _mm.PAGESIZE
                hi = min(len(mm), (base + n) // _mm.PAGESIZE * _mm.PAGESIZE)
                if hi <= lo:
                    continue
                r = cu.cuMemHostRegister_v2(ctypes.c_void_p(a0 + lo), ctypes.c_size_t(hi - lo), 0x08 | 0x02)
                if r == 0:
                    done += hi - lo
                else:
                    self.log("embedding tables: page-locking failed (CUDA error %d); read ahead only" % r)
            if done:
                self.log("embedding tables: %.1f GB locked in RAM in %.0f s (KINDI_QXG_PLE_LOCK)" % (
                    done / 1e9, time.time() - t0))
        self._ple_lock = threading.Thread(target=run, daemon=True)
        self._ple_lock.start()

    def _lm_bytes(self, T, Fd, lmax):
        """the layer-major prefill's extra card memory: the experts of KINDI_QXG_LM_TOK tokens at once (beyond one
        chunk's), and every prompt row's streams (4 x H fp32) and its shared-expert rows kept through the layers"""
        m = self.ref
        Tl = max(T, int(os.environ.get("KINDI_QXG_LM_TOK", "4096")))
        return (Tl - T) * m.n_used * (Fd * 13 + H * 4) + lmax * (m.hc * H * 4 + 2 * H * 4)

    def _lm_fit(self, lm_tok, pc, floor):
        """the profile's expert batch, halved until its extra buffers fit the card's free memory now (the elastic
        tails are released for a prompt read) with 1 GB to spare; never below floor (the batch the plan reserves)"""
        m, dv = self.ref, self.devices[0]
        Fd = m.w.t["blk.0.ffn_gate_exps.weight"][2][1]
        free = torch.cuda.mem_get_info(dv)[0] + torch.cuda.memory_reserved(dv) - torch.cuda.memory_allocated(dv)
        row = m.n_used * (Fd * 13 + H * 4)
        while lm_tok > floor and (lm_tok - floor) * row > free - (1 << 30):
            lm_tok = max(floor, lm_tok // 2 // pc * pc)
        return lm_tok

    def _fit_context(self, layers, room_bytes, dv):
        """the context fit (1.1.5): when the context's caches leave less than KINDI_QXG_CTX_MIN_EXPERT_GB (0.5) of
        room_bytes (free card memory less the reserve) for the experts, KINDI_QXG_LMAX comes down to the largest
        multiple of 1,024 that leaves it, with a message naming it and the setting; below 4,096 positions the engine
        stops with that message. 1.1.4 planned 0 hot experts and ran out of card memory at start-up (Qwen4-35B-A3B,
        Quadro M4000 8 GB, 128K context: 6.1 GB of fp32 caches beside 2.16 GB of dense layers). Returns the context."""
        lmax = int(os.environ.get("KINDI_QXG_LMAX", "8192"))
        keep = float(os.environ.get("KINDI_QXG_CTX_MIN_EXPERT_GB", "0.5")) * 1e9
        need = self._context_bytes(layers, lmax=lmax)
        if room_bytes - need >= keep:
            return lmax
        b0 = self._context_bytes(layers, lmax=0)
        slope = (self._context_bytes(layers, lmax=1 << 20) - b0) / float(1 << 20)
        fit = int((room_bytes - keep - b0) / slope) // 1024 * 1024 if slope > 0 else 0
        fit = min(fit, lmax)
        while fit >= 4096 and room_bytes - self._context_bytes(layers, lmax=fit) < keep:
            fit -= 1024
        if fit < 4096:
            raise SystemExit("kindi: a %d-token context needs %.2f GB of card memory on %s for its attention caches "
                             "and state, and %.2f GB is free after the dense layers and the reserve: less than 4,096 "
                             "tokens fit. Free card memory or use a card with more" % (lmax, need / 1e9, dv,
                                                                                    room_bytes / 1e9))
        from_env = LMAX_FROM_ENV if LMAX_FROM_ENV is not None else "KINDI_QXG_LMAX" in os.environ
        if from_env:   # the installer's service units set KINDI_QXG_LMAX, and it wins over KINDI_CTX and --ctx
            how = ("Set KINDI_QXG_LMAX=%d in the server's environment to start with it (for a service that the "
                   "installer made: the Environment= line of its unit in ~/.config/systemd/user/, then systemctl --user "
                   "daemon-reload and restart the service)" % fit)
        else:
            how = "Set KINDI_CTX=%d (kindi serve --ctx %d) to start with it" % (fit, fit)
        self.log("context reduced from %d to %d tokens, the largest that fits the card (%s): the %d-token caches need "
                 "%.2f GB of the %.2f GB free after the dense layers and the reserve. %s" % (
                     lmax, fit, dv, lmax, need / 1e9, room_bytes / 1e9, how))
        os.environ["KINDI_QXG_LMAX"] = str(fit)
        return fit

    def _context_bytes(self, layers, chunk=256, lmax=None):
        """VRAM that grows with the context for these layers: per attention layer the decoder's K/V and indexer
        caches and the prompt's K/V state (both lmax positions), the scores of one prompt chunk; per Gated
        DeltaNet layer its state. lmax: the context (default KINDI_QXG_LMAX)"""
        m = self.ref
        if lmax is None:
            lmax = int(os.environ.get("KINDI_QXG_LMAX", "8192"))
        att = [l for l in layers if (l + 1) % m.interval == 0]
        kvb = 2 if getattr(self, "kv_dtype", torch.float32) == torch.float16 else 4
        per_att = (1 if getattr(self, "kv_share", False) else 2) * (2 * lmax * m.nkv * m.hd * kvb + lmax * 128 * 4 * 1.25)
        # one query sub-chunk's scores over the whole context, three times: the scores, the masked copy and the softmax
        # (B5: the 16K prompt ran out of card memory in attn once the stream's reserve shrank)
        scores = 3 * m.nh * min(chunk, QCHUNK) * lmax * 4 if att else 0
        gdn = (len(layers) - len(att)) * m.ssm_heads * m.ssm_state * m.ssm_state * 4
        extra = 0
        if getattr(self, "mtp", None) and self.L in getattr(self, "hot", {}):
            # drafting: the head's own attention caches (layer L, not in `layers`), and the window buffers made at
            # the first window (k + 1 <= 5 tokens: the delta-rule state after each token, the value rows of every
            # pick, the conv states): these come after the expert plan, so they are reserved here (B2: the 16K
            # drafted row ran out of card memory)
            # the window buffers: for windows of the drafter's k + 1 tokens (KINDI_FN_DRAFT_K, 2), at most 5
            tw, nsel = min(5, int(os.environ.get("KINDI_FN_DRAFT_K", "2")) + 1), m.n_used
            extra = per_att
            # B3: the 16K drafted row was still 312 MB short with the above; cc2 (memprobe.py) puts the drafter's
            # growth over the plain path at about 0.27 GB a doubling of the prompt: a measured margin.
            # B25 (3060): the window buffers and this margin, counted on top of the calibration's reserve, left the
            # main model no experts (card hits 0.37 -> 0.01). They are decode-time memory, made after the prompt's
            # (layer-major) buffers are released, so they live in the calibration's reserve like those: kept apart
            # here (self._draft_bytes) and placed by the plan
            self._draft_bytes = (tw * gdn + 2 * tw * nsel * H * 4 * len(layers) + 64e6
                                 + float(os.environ.get("KINDI_MTP_RESERVE_GB", "0.6")) * 1e9)
        if getattr(self, "stream", False):
            # the prompt stream (phase G) works on whole chunks of prompt_chunk tokens: per pick the gate, up and h rows
            # (fp32), h quantized, and the value rows, plus the chunk's QSA mask over the context and a margin (B4:
            # the 16K rows ran out of card memory in the stream's buffers at chunk 4096)
            T = getattr(self, "prompt_chunk", 4096)
            Fd = m.w.t["blk.0.ffn_gate_exps.weight"][2][1]
            extra += T * m.n_used * (Fd * 13 + H * 4) + T * lmax + 3e8
            self._prompt_bytes = T * m.n_used * (Fd * 13 + H * 4) + T * lmax + scores
            if getattr(self, "layer_major", False) is True:
                extra += self._lm_bytes(T, Fd, lmax)
        return len(att) * per_att + scores + gdn + extra


    def _slotmap_dev(self, l, dv):
        """the card copy of layer l's slot table for the prompt's slot kernels (k_gus4f / k_dns4f), uploaded again
        whenever the table has changed since the last upload. The card cache moves experts between prompt reads
        (KINDI_QXG_ADAPT swaps, the elastic tail, a decode's fetches); a copy made once and kept (1.0-1.1.3) pointed
        later prompt reads at slots that by then held other experts, and the CPU computed the experts the current
        table had moved off the card as well (Maxwell / Pascal fast mode: the second self-check run read the prompt
        wrong and the server did not start, Quadro M4000 12-16). A new tensor per change: kernels still queued
        may read the old one"""
        cache = self.__dict__.setdefault("_slotmap_d", {})
        cur = np.asarray(self.slot[l])
        got = cache.get(l)
        if got is None or got[1] != dv or not np.array_equal(got[0], cur):
            got = cache[l] = (cur.copy(), dv, torch.from_numpy(cur.copy()).to(dv))
        return got[2]

    def _nbytes(self, name):
        mm, base, ne, ty = self.ref.w.t[name]
        return Q.nbytes(ty, int(np.prod(ne)))

    def _dev_of_name(self, name):
        if name.startswith("blk.") and int(name.split(".")[1]) < self.L:
            return self.devices[self.dev_of[int(name.split(".")[1])]]
        return self.devices[-1]                # output head and output mixer, the MTP head

    def _load_draft_vocab(self, W):
        """the drafter's reduced output head: the first KINDI_MTP_VOCAB_N (32768; 0: none) tokens of the draft
        vocabulary (kindi/qwen4exp-draft-vocab.json, by count in our own corpus, tools/qwen4exp_draft_vocab.py), as
        the matching rows of output.weight ("mtp.draft_out") and of token_embd (draft_emb, raw), plus the map from a
        row to its token. The draft chain then runs on the card without the host (GraphDecoder.draft_chain)."""
        self.draft_map = None
        n = int(os.environ.get("KINDI_MTP_VOCAB_N", "32768"))
        path = os.environ.get("KINDI_MTP_VOCAB") or os.path.join(HERE, "qwen4exp-draft-vocab.json")
        if n <= 0 or not os.path.exists(path):
            return
        if path.endswith(".npy"):
            ids = np.load(path)[:n].astype(np.int64)
        else:
            with open(path, encoding="utf-8") as f:
                ids = np.asarray(json.load(f)["ids"][:n], np.int64)
        dv = self.devices[-1]
        w, ty, rows, cols = self.mat["output.weight"]
        rb = Q.nbytes(ty, cols)
        sel = torch.from_numpy(ids).to(w.device)
        self.mat["mtp.draft_out"] = (w.view(rows, rb)[sel].contiguous().view(-1).to(dv), ty, len(ids), cols)
        mm, base, ne, ety = W.t["token_embd.weight"]
        erb = Q.nbytes(ety, ne[0])
        allr = np.frombuffer(mm, np.uint8, ne[1] * erb, base).reshape(ne[1], erb)
        self.draft_emb = (torch.from_numpy(allr[ids]).to(dv).view(-1), ety, ne[0], erb)
        self.draft_map = torch.from_numpy(ids.astype(np.int32)).to(dv)
        self.log("MTP draft vocabulary: %d tokens (%.0f MB on %s)" % (
            len(ids), (self.mat["mtp.draft_out"][0].numel() + self.draft_emb[0].numel()) / 1e6, dv))

    def _load_hot(self, l, experts, dv):
        W = self.ref.w
        slot = np.full(self.ref.n_exp, -1, np.int32)
        if experts:
            parts = []
            for k in ("gate", "up", "down"):
                mm, base, ne, ty = W.t["blk.%d.ffn_%s_exps.weight" % (l, k)]
                parts.append((mm, base, self._nbytes("blk.%d.ffn_%s_exps.weight" % (l, k)) // ne[2]))
            buf = torch.empty((len(experts), sum(p[2] for p in parts)), dtype=torch.uint8, device=dv)
            for s, e in enumerate(experts):
                row = np.concatenate([np.frombuffer(mm, np.uint8, n, base + e * n) for mm, base, n in parts])
                buf[s].copy_(torch.from_numpy(row))
                slot[e] = s
            self.hot[l] = buf
        self.slot[l] = slot
        self.hot_count[l] = len(experts)

    # ---------------------------------------------------------------- the shared K/V (KINDI_QXG_KVSHARE)
    def kv_buffers(self, l, n):
        """the shared K/V caches of attention layer l (the decoder's kc / vc), at least n positions"""
        b = self._kvbuf.get(l)
        if b is None or b[0].shape[0] < n:
            dv = self.devices[self.dev_of[l]]
            shp = (n, self.ref.nkv, self.ref.hd)
            kvd = getattr(self, "kv_dtype", torch.float32)
            b = self._kvbuf[l] = (torch.zeros(shp, dtype=kvd, device=dv), torch.zeros(shp, dtype=kvd, device=dv))
        return b

    def ik_buffer(self, l, n):
        """the shared indexer-key cache of attention layer l (the decoder's rk), at least n positions"""
        b = self._ikbuf.get(l)
        if b is None or b.shape[0] < n:
            dv = self.devices[self.dev_of[l]]
            di = self.mat["blk.%d.indexer.k_proj.weight" % l][2]
            b = self._ikbuf[l] = torch.zeros((n, di), dtype=torch.float32, device=dv)
        return b

    def _share_rows(self, l, st, p0, k, v, kr):
        """KINDI_QXG_KVSHARE: a chunk's K/V and indexer keys written at p0 into the shared caches; the state then holds
        views of their first p0 + T rows. False (nothing written) when the state is not such a view of p0 rows or the
        rows pass the decode cache length"""
        lm = int(os.environ.get("KINDI_QXG_LMAX", "8192"))
        n = p0 + k.shape[0]
        if not getattr(self, "kv_share", False) or l >= self.ref.L or n > lm or k.dtype != torch.float32:
            return False
        b, ib = self._kvbuf.get(l), self._ikbuf.get(l)
        if l in st["k"]:
            if (b is None or ib is None or st["k"][l].data_ptr() != b[0].data_ptr()
                    or st["v"][l].data_ptr() != b[1].data_ptr() or st["ik"].get(l) is None
                    or st["ik"][l].data_ptr() != ib.data_ptr() or st["k"][l].shape[0] != p0
                    or st["ik"][l].shape[0] != p0):
                return False
        elif p0 != 0:
            return False
        kb, vb = self.kv_buffers(l, lm)
        ib = self.ik_buffer(l, lm)
        kb[p0:n].copy_(k)
        vb[p0:n].copy_(v)
        ib[p0:n].copy_(kr)
        st["k"][l], st["v"][l], st["ik"][l] = kb[:n], vb[:n], ib[:n]
        return True

    # ---------------------------------------------------------------- pieces
    def mv(self, name, x):
        """x [T, cols] fp32 on the tensor's card -> [T, rows]"""
        w, ty, rows, cols = self.mat[name]
        x = x.contiguous()
        dv, st = _st(w)
        if x.shape[0] >= GEMM_MIN_T and PGEMM == "int8" and self._i8_ok(ty, rows, cols, w.device):
            return self._mv_i8(w, ty, rows, cols, x)
        if (x.shape[0] >= GEMM_MIN_T and HLGEMM and PGEMM == "fp32" and cols % 32 == 0 and ty == 0 and HXXATT
                and _qxg.wmma(w.device)):
            # an F32 matrix (the router) on k_hgxx_wt: both operands as hi + lo
            T = x.shape[0]
            y = torch.empty((T, rows), dtype=torch.float32, device=w.device)
            lib().hgxx_wt(dv, st, _p(x), cols, _p(w), cols, _p(y), rows, T, rows, cols)
            return y
        if (x.shape[0] >= GEMM_MIN_T and HLGEMM and PGEMM == "fp32" and cols % 32 == 0 and ty in (1, 8, 30)
                and not (ty == 8 and Q8W) and _qxg.wmma(w.device)):
            # AMD, the exact path's dense products at the matrix units' rate: x as hi + lo fp16 (k_q8h_wt on the Q8_0
            # codes, one float step per block; k_hgx_wt on the exact fp16 copy of a BF16 / F16 matrix), fp32 rounding
            # level (decode_check within 1e-4); the F32 router stays on the fp32 GEMM
            T = x.shape[0]
            y = torch.empty((T, rows), dtype=torch.float32, device=w.device)
            if ty == 8 and Q8I3:
                # three int8 levels on iu8 WMMA (k_q8i3_wt4), the levels made once per input
                key = (x.data_ptr(), tuple(x.shape), x._version)
                memo = getattr(self, "_x24", None)
                if memo is not None and memo[0] == key:
                    x3 = memo[1]
                else:
                    x3 = lib().xres24(dv, st, _p(x), T, cols)
                    self._x24 = (key, x3, x)
                lib().q8i3_wt(dv, st, _p(w), rows, cols, x3, T, _p(y), rows)
                return y
            if ty == 8:
                lib().hgx_wt(dv, st, _p(x), _p(w), _p(y), T, rows, cols, rows, q8=True)
                return y
            dq = getattr(self, "_dq", None)
            wd = dq.get(name) if dq is not None else None
            if wd is None:
                wd = torch.empty((rows, cols), dtype=torch.float16, device=w.device)
                lib().deq16(dv, st, ty, _p(w), rows, cols, Q.nbytes(ty, cols), _p(wd))
                if dq is not None:
                    dq[name] = wd
            lib().hgx_wt(dv, st, _p(x), _p(wd), _p(y), T, rows, cols, rows)
            return y
        if x.shape[0] >= GEMM_MIN_T and ty == 8 and Q8W and cols % 32 == 0 and _qxg.wmma(w.device):
            # AMD (KINDI_QXG_Q8W=1, default on WMMA cards): a Q8_0 matrix against the inputs as 8-bit integers per
            # 32 (k_qx8) on WMMA, no dequantized copy (k_q8_wt)
            T = x.shape[0]
            n32 = T * cols // 32
            # the same input often goes to several Q8_0 matrices in a row (q/k/v, the shared expert's gate and up):
            # its 8-bit form is made once
            key = (x.data_ptr(), tuple(x.shape), x._version)
            memo = getattr(self, "_xqx8", None)
            if memo is not None and memo[0] == key:
                buf = memo[1]
            else:
                buf = torch.empty(T * cols + 4 * n32, dtype=torch.uint8, device=w.device)
                lib().launch(dv, st, "k_qx8", ((n32 + 7) // 8,), 256,
                             [("p", _p(x)), ("i", n32), ("p", _p(buf)), ("p", _p(buf) + T * cols)])
                self._xqx8 = (key, buf, x)                # x kept alive: its address cannot be reused meanwhile
            y = torch.empty((T, rows), dtype=torch.float32, device=w.device)
            lib().q8_wt(dv, st, _p(w), rows, cols, _p(buf), _p(buf) + T * cols, T, _p(y), rows)
            return y
        if x.shape[0] >= GEMM_MIN_T and ty in _WT_TYPES and Q8W and cols % 256 == 0 and _qxg.wmma(w.device):
            # AMD: a K-quant / IQ matrix as one "expert" on the tiled WMMA expert GEMM (k_xmm_wt) with every token a
            # pair: the inputs as 8-bit integers per 256 (k_quant256), the rows' integer sums and k_xmm_tc's float
            # steps (the decode's rounding of these products, not the dequantized GEMM's)
            T = x.shape[0]
            L = lib()
            xq = torch.empty((T, cols), dtype=torch.int8, device=w.device)
            xd = torch.empty((T, cols // 256), dtype=torch.float32, device=w.device)
            L.quant256(dv, st, _p(x), T * cols, _p(xq), _p(xd))
            key = (w.device.index, T)
            aux = _WT_AUX.get(key)
            if aux is None:
                t0 = torch.arange(0, T, 64, dtype=torch.int32)
                tiles = torch.stack([torch.zeros_like(t0), t0, torch.clamp(t0 + 64, max=T), torch.zeros_like(t0)], 1)
                aux = _WT_AUX[key] = (tiles.contiguous().to(w.device), torch.arange(T, dtype=torch.int32, device=w.device))
            tiles, ptok = aux
            mats = _WT_AUX.get(("m", _p(w)))
            if mats is None:
                mats = _WT_AUX[("m", _p(w))] = torch.tensor([_p(w)] * 3, dtype=torch.int64).to(w.device)
            y = torch.empty((T, rows), dtype=torch.float32, device=w.device)
            L.xmm_wt(dv, st, ty, cols, rows, 256, _p(mats), 0, _p(tiles), tiles.shape[0], _p(ptok), _p(ptok), 1, 0,
                     _p(xq), _p(xd), _p(y), rows)
            return y
        if x.shape[0] >= GEMM_MIN_T:
            # a prompt chunk: the matrix as fp32 (fp16) into a scratch buffer, then a GEMM. A matrix of more than
            # GEMM_MAX_VALUES values (the 27B's FFN, the head) goes through the scratch buffer in row blocks: the
            # same products, bounded scratch memory. In the layer-major prompt (_logits_lm) the layer's matrices of
            # up to GEMM_MAX_VALUES values may stay dequantized for all its chunks (self._dq: the same values, so
            # the same bits; only the dequantization is not repeated)
            half = PGEMM == "fp16"
            dty = torch.float16 if half else torch.float32
            T = x.shape[0]
            rb = Q.nbytes(ty, cols)
            whole = rows * cols <= GEMM_MAX_VALUES
            # self._dq_any: the layer-major dense prompt (qwen35dense) keeps every matrix of the layer, any size
            allow = getattr(self, "_dq_allow", None)        # (the layer-major dense prompt: the matrices it keeps)
            dq = getattr(self, "_dq", None) if ((whole or getattr(self, "_dq_any", False))
                                                and (allow is None or name in allow)) else None
            whole = whole or dq is not None
            blk = rows if whole else max(64, GEMM_MAX_VALUES // cols // 64 * 64)
            wd = dq.get(name) if dq is not None else None
            if wd is None and dq is not None:
                wd = torch.empty((rows, cols), dtype=dty, device=w.device)
                dq[name] = wd
                (lib().deq16 if half else lib().deq)(dv, st, ty, _p(w), rows, cols, rb, _p(wd))
            hgwt = half and HGWT and cols % 32 == 0 and _qxg.wmma(w.device)
            if hgwt:
                y = torch.empty((T, rows), dtype=torch.float32, device=w.device)
            elif half:
                # the same input often goes to several matrices in a row (q/k/v, the mixer's down and inject, the
                # router and the shared expert): its fp16 copy is made once
                key = (x.data_ptr(), tuple(x.shape), x._version)
                memo = getattr(self, "_xh", None)
                if memo is not None and memo[0] == key:
                    xh = memo[1]
                else:
                    xh = x.half()
                    self._xh = (key, xh, x)                  # x kept alive: its address cannot be reused meanwhile
                y = torch.empty((T, rows), dtype=torch.float32, device=w.device)
            elif not whole:
                y = torch.empty((T, rows), dtype=torch.float32, device=w.device)
            buf = None
            for r0 in range(0, rows, blk):
                n = min(blk, rows - r0)
                if wd is None or not whole:
                    if buf is None:
                        scr = self.__dict__.setdefault("_scratch16" if half else "_scratch", {})
                        buf = scr.get(w.device)
                        if buf is None or buf.numel() < blk * cols:
                            buf = scr[w.device] = torch.empty(max(blk * cols, 1 << 24), device=w.device, dtype=dty)
                    wb = buf[:n * cols].view(n, cols)
                    (lib().deq16 if half else lib().deq)(dv, st, ty, _p(w) + r0 * rb, n, cols, rb, _p(wb))
                else:
                    wb = wd
                if hgwt:                    # AMD WMMA: k_hg_wt (fp32 inputs rounded to fp16 as loaded)
                    lib().hg_wt(dv, st, _p(x), _p(wb), _p(y) + 4 * r0, T, n, cols, rows)
                    continue
                if half:
                    if _qxg.is_hip():       # no cuBLAS: PyTorch's fp16 GEMM (rocBLAS / hipBLASLt), see _hgemm
                        y[:, r0:r0 + n] = _hgemm(xh, wb)
                    else:
                        lib().gemm16(st, _p(xh), _p(wb), _p(y) + 4 * r0, T, n, cols, rows)
                    continue
                # KINDI_QXG_PGEMM=tf32 (phase G): the prompt's GEMMs on tensor cores with TF32 inputs (fp32 in and
                # out, about 2x on Ampere); the prompt's arithmetic changes (decode does not), so the gate decides
                prev = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = PGEMM == "tf32" or prev
                try:
                    if whole:
                        return x @ wb.T
                    y[:, r0:r0 + n] = x @ wb.T
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev
            return y
        y = torch.empty((x.shape[0], rows), dtype=torch.float32, device=w.device)
        lib().dense(dv, st, ty, _p(w), rows, cols, Q.nbytes(ty, cols), _p(x), x.shape[0], _p(y))
        return y

    def _i8_ok(self, ty, rows, cols, dv):
        """KINDI_QXG_PGEMM=int8 (P3, sm_80+): this matrix on the tiled int8 tensor-core GEMM (k_xtile_*)?"""
        L = lib()
        return (ty in L.XT_KERNEL_D and cols % 256 == 0 and rows % L.XT_BM_D == 0 and cuda_sm(dv))

    def _mv_i8(self, w, ty, rows, cols, x):
        """a prompt chunk through a dense matrix without dequantizing it: the inputs quantized to int8 per 256 values
        (k_quant_w, the experts' quant256), the products on int8 tensor cores (k_xtile_*: the matrix as one expert
        whose pairs are the chunk's tokens, exact integer sums, one float step per weight block)"""
        L = lib()
        T = x.shape[0]
        dv = w.device
        d_, st = _st(x)
        key = (x.data_ptr(), tuple(x.shape), x._version)
        memo = getattr(self, "_xq8", None)
        if memo is not None and memo[0] == key:
            xq, xd = memo[1], memo[2]
        else:
            xq = torch.empty((T, cols), dtype=torch.int8, device=dv)
            xd = torch.empty((T, cols // 256), dtype=torch.float32, device=dv)
            L.quant256(d_, st, _p(x), T * cols, _p(xq), _p(xd))
            self._xq8 = (key, xq, xd, x)
        tc = self.__dict__.setdefault("_i8_tiles", {})
        tk = (T, dv)
        if tk not in tc:
            tl, _ = xtiles(np.array([0, T]), L.XT_BN_D)
            ptok = np.arange(T, dtype=np.int32)
            tc[tk] = (_upload(dv, ptok, tl), len(tl))
        (ptok_d, tl_d), nt = tc[tk]
        mats = self.__dict__.setdefault("_i8_mats", {})
        md = mats.get(w.data_ptr())
        if md is None:
            md = mats[w.data_ptr()] = _upload(dv, np.array([w.data_ptr()] * 3, np.int64))[0]
        y = torch.empty((T, rows), dtype=torch.float32, device=dv)
        L.xmm_tile_d(d_, st, ty, cols, rows, 256, _p(md), 0, _p(tl_d), nt, _p(ptok_d), _p(xq), _p(xd), _p(y), rows)
        return y

    def mv_multi(self, names, x):
        """one token through several matrices of one card in one launch (k_dense8m); returns their outputs. The
        outputs and the descriptor are made once per name list and reused (static: the decode graphs capture them)"""
        cache = self.__dict__.setdefault("_mvm", {})
        tc = lib().tc_on(x.device.index)
        dv8 = not tc and all(lib().dv8_on(self.mat[n][1]) and
                             lib().dv8_shape_ok(self.mat[n][1], self.mat[n][3])
                             for n in names)                               # (k_dv8m, KINDI_QXG_DV8)
        # below sm_70: k_dense8mT2_1 (k_dense8m's bits, faster there) for the lists k_dv8m does not take; a Pascal card
        # (sm_61) runs a Q8_0 list on k_dv8m about 4 times faster
        t1 = not tc and not dv8 and lib().t1_on(x.device.index)
        key = (tuple(names), x.device, tc, t1, dv8)
        if key not in cache:
            from kindi.qx_gpu import Kernels
            outs, rows8, first = [], [], 0
            for n in names:
                w, ty, rows, cols = self.mat[n]
                split, rpb = (0, 16) if tc else Kernels.planT(rows, cols, 1) if t1 else (
                    Kernels.dv8_plan(ty, rows, cols) if dv8 else Kernels.dense8_plan(rows, cols))
                y = torch.empty((1, rows), dtype=torch.float32, device=x.device)
                outs.append(y)
                rows8 += [w.data_ptr(), y.data_ptr(), Q.nbytes(ty, cols), ty, rows, cols, split, first]
                first += (rows + rpb - 1) // rpb
            desc = torch.tensor(rows8, dtype=torch.int64).to(x.device)
            cache[key] = (outs, desc, first)
        outs, desc, nblocks = cache[key]
        if tc:
            lib().dense_tcm(*_st(x), _p(desc), len(names), nblocks, _p(x.contiguous()), 1)
        elif t1:
            lib().dense8mT(*_st(x), _p(desc), len(names), nblocks, _p(x.contiguous()), 1, x.shape[-1])
        else:
            lib().dense8m(*_st(x), _p(desc), len(names), nblocks, _p(x.contiguous()), x.shape[-1], dv8=dv8)
        return outs

    def mixer(self, h, pre, inject=True):
        m = self.ref
        T = h.shape[0]
        if PFUSE:
            return self._mixer_fused(h, pre, inject)
        hn = rms(h, self.vec[pre + "_norm.weight"], m.eps, group=H)
        x = F.silu(self.mv(pre + "_down.weight", hn) / m.hc)
        x = torch.sigmoid(self.mv(pre + "_up.weight", x)).view(T, m.hc, H)
        x = (x * hn.view(T, m.hc, H)).mean(1)
        if not inject:
            return x
        wr = 2 * torch.sigmoid(self.mv(pre + "_inject.weight", hn) / m.hc)
        return x, h, wr

    def _mixer_fused(self, h, pre, inject=True):
        """mixer() on the fused T-row kernels (KINDI_QXG_PFUSE=1)"""
        m, L = self.ref, lib()
        T, hc = h.shape[0], m.hc
        h = h.contiguous()
        d_, st = _st(h)
        hn = torch.empty_like(h)
        L.rms_gT(d_, st, _p(h), _p(self.vec[pre + "_norm.weight"]), _p(hn), hc, H, m.eps, T)
        dd = self.mv(pre + "_down.weight", hn).contiguous()
        L.silu_s(d_, st, _p(dd), dd.numel(), 1.0 / hc)
        u = self.mv(pre + "_up.weight", dd).contiguous()
        x = torch.empty((T, H), dtype=torch.float32, device=h.device)
        if not inject:
            L.mix_outT(d_, st, _p(u), _p(hn), 0, _p(x), 0, hc, H, hc, T, hc * H, hc * H, 0, H, 0)
            return x
        j = self.mv(pre + "_inject.weight", hn).contiguous()
        wr = torch.empty((T, hc), dtype=torch.float32, device=h.device)
        L.mix_outT(d_, st, _p(u), _p(hn), _p(j), _p(x), _p(wr), hc, H, hc, T, hc * H, hc * H, hc, H, hc)
        return x, h, wr

    def write(self, hin, y, wr):
        """the residual write (R.Model.write); on the fused T-row kernel with KINDI_QXG_PFUSE=1"""
        if not PFUSE:
            return R.Model.write(hin, y, wr)
        T, hc = hin.shape[0], self.ref.hc
        hin, y, wr = hin.contiguous(), y.contiguous(), wr.contiguous()
        out = torch.empty_like(hin)
        lib().writeT(*_st(hin), _p(hin), _p(y), 0, 0, _p(wr), _p(out), hc, H, T, hc * H, H, hc)
        return out

    def write_moe(self, hin, y, sh, sd, wr):
        """the MoE residual write: hin + (y + sigmoid(sd) sh) wr, sd the shared expert's gate logit [T]; one fused
        T-row kernel (k_writeT's y2 / sdot) with KINDI_QXG_PFUSE=1 on AMD (NVIDIA keeps its bits: the PyTorch gate and
        sum, then the write)"""
        if not (PFUSE and _qxg.is_hip()):
            return self.write(hin, y + torch.sigmoid(sd)[:, None] * sh, wr)
        T, hc = hin.shape[0], self.ref.hc
        hin, y, sh, sd, wr = hin.contiguous(), y.contiguous(), sh.contiguous(), sd.contiguous(), wr.contiguous()
        out = torch.empty_like(hin)
        lib().writeT(*_st(hin), _p(hin), _p(y), _p(sh), _p(sd), _p(wr), _p(out), hc, H, T, hc * H, H, hc)
        return out

    def _ple_emb(self, ids, prev, device):
        rows = np.asarray(self.ref.ple_rows(ids, prev)).reshape(-1)
        table = "per_layer_token_embd.weight"
        if len(ids) >= 32 and env("KINDI_QXG_PLE_UNIQUE", "0") == "1":
            # The same n-gram always addresses the same immutable embedding row.
            # Gather sorted unique rows and reconstruct their original order on the card.
            unique, order = np.unique(rows, return_inverse=True)
            if len(unique) * 4 <= len(rows) * 3:
                emb = self.emb_rows(unique, device, table)
                index = torch.from_numpy(order.astype(np.int32)).to(emb.device)
                return emb.index_select(0, index).view(len(ids), -1)
        return self.emb_rows(rows, device, table).view(len(ids), -1)

    def _stage_ple_chunks(self, chunks, device, stream):
        with torch.no_grad(), torch.cuda.device(device), torch.cuda.stream(stream):
            return [self._ple_emb(ids, preceding, device) for ids, _, preceding in chunks]

    def ple(self, l, h, ids, st, emb=None):
        m = self.ref
        T = h.shape[0]
        if emb is None:
            emb = self._ple_emb(ids, st["ids"] if st else None, h.device)
        p = "blk.%d.ple_" % l
        key = rms(self.mv(p + "key.weight", emb), self.vec[p + "norm_key.weight"], m.eps, group=H).view(T, m.hc, H)
        val = self.mv(p + "value.weight", emb)
        qry = rms(h, self.vec[p + "norm_query.weight"], m.eps, group=H).view(T, m.hc, H)
        gate = (key * qry).sum(-1, keepdim=True) / math.sqrt(H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * val[:, None, :]).reshape(T, -1)
        gvn = rms(gv, self.vec[p + "norm_conv.weight"], m.eps, group=H)
        k, dil = m.ple_kernel, m.ple_n
        cw = self.vec[p + "conv1d.weight"]
        pad = (k - 1) * dil
        prev = st["ple"].get(l) if st else None
        x = torch.cat([torch.zeros(pad, gvn.shape[1], device=h.device) if prev is None else prev, gvn])
        if st is not None:
            st["ple"][l] = x[-pad:].clone()
        if PFUSE and _qxg.is_hip():
            # AMD fast mode: the dilated depthwise convolution as k shifted multiply-adds on the [T, C] rows (the
            # conv1d output is [C, T]: the transposed add after it took 177 ms of a 780M 4K read)
            y = x[0:T] * cw[:, 0]
            for i in range(1, k):
                y.addcmul_(x[i * dil:i * dil + T], cw[:, i])
            return gv + F.silu(y)
        y = F.silu(F.conv1d(x.T[None], cw[:, None, :], groups=cw.shape[0], dilation=dil))[0].T
        return gv + y

    def gdn(self, l, x, st):
        m = self.ref
        p = "blk.%d." % l
        T = x.shape[0]
        nk, nv, dk = m.ssm_groups, m.ssm_heads, m.ssm_state
        dv = self.vec[p + "ssm_norm.weight"].numel()
        qkv = self.mv(p + "attn_qkv.weight", x)
        z = self.mv(p + "attn_gate.weight", x)
        b = self.mv(p + "ssm_beta.weight", x)
        a = self.mv(p + "ssm_alpha.weight", x)
        cw = self.vec[p + "ssm_conv1d.weight"]
        k = cw.shape[1]
        prev = st["conv"].get(l) if st else None
        if PFUSE and dk == 128 and dv == 128:
            return self._gdn_fused(l, x, st, qkv, z, b, a, cw, prev)
        qkv = torch.cat([torch.zeros(k - 1, qkv.shape[1], device=x.device) if prev is None else prev, qkv])
        if st is not None:
            st["conv"][l] = qkv[-(k - 1):].clone()
        if _qxg.is_hip() and os.environ.get("KINDI_QXG_CONVSHIFT") == "1":
            # opt-in: the depthwise causal convolution as k shifted multiply-adds (MIOpen's depthwise conv1d is a
            # naive kernel on AMD, 6% of a 780M prompt read); its rounding tipped Ornith's fast gate (195/206, one
            # miss at a 0.49 gap), so it is not the default
            y = qkv[0:T] * cw[:, 0]
            for i in range(1, k):
                y = y + qkv[i:i + T] * cw[:, i]
            qkv = F.silu(y)
        else:
            qkv = F.silu(F.conv1d(qkv.T[None], cw[:, None, :], groups=cw.shape[0]))[0].T
        q, kk, v = torch.split(qkv, [nk * dk, nk * dk, nv * dv], dim=-1)
        q = q.reshape(T, nk, dk)
        kk = kk.reshape(T, nk, dk)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(dk)
        kk = kk * torch.rsqrt((kk * kk).sum(-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(b).contiguous()
        g = (self.vec[p + "ssm_a"] * F.softplus(a + self.vec[p + "ssm_dt.bias"])).contiguous()
        S = st["S"].get(l) if st else None
        if S is None:
            S = torch.zeros(nv, dk, dv, device=x.device)
        out = torch.empty(T, nv, dv, device=x.device)
        q, kk, v = q.contiguous(), kk.contiguous(), v.contiguous()
        gc = gdn_chunk(x.device.index or 0)
        if T > 1 and dk == 128 and dv == 128 and gdn_fused(x.device.index or 0):
            from kindi import pf_core
            pf_core.gdn_chunk(*_st(out), T, nk, nv, q, kk, v, g, beta, S, out)
        elif gc > 0 and T > 1:
            gdn_chunked(q, kk, v.view(T, nv, -1), g, beta, S, out, gc)
        else:
            lib().gdn(*_st(out), T, nk, nv, _p(q), _p(kk), _p(v), _p(g), _p(beta), _p(S), _p(out))
        if st is not None:
            st["S"][l] = S
        o = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + m.eps) * self.vec[p + "ssm_norm.weight"]
        o = o * R.gdn_gate(m, z.view(T, nv, dv))
        return self.mv(p + "ssm_out.weight", o.reshape(T, -1))

    def _gdn_fused(self, l, x, st, qkv, z, b, a, cw, prev):
        """gdn() after its projections on fused kernels (KINDI_QXG_PFUSE=1): conv + silu + q/k norms + beta/g in
        three launches, the recurrence, then the gated norm (k_gnormT)"""
        m, L = self.ref, lib()
        p = "blk.%d." % l
        T = x.shape[0]
        nk, nv = m.ssm_groups, m.ssm_heads
        C, kw = cw.shape
        cqk = 2 * nk * 128
        dvc = x.device
        d_, s_ = _st(qkv)
        qkv, b, a = qkv.contiguous(), b.contiguous(), a.contiguous()
        qk = torch.empty((T, cqk), dtype=torch.float32, device=dvc)
        v = torch.empty((T, C - cqk), dtype=torch.float32, device=dvc)
        state = torch.empty((kw - 1, C), dtype=torch.float32, device=dvc) if st is not None else None
        beta = torch.empty((T, nv), dtype=torch.float32, device=dvc)
        g = torch.empty((T, nv), dtype=torch.float32, device=dvc)
        L.gdn_pre(d_, s_, _p(qkv), _p(prev) if prev is not None else 0, _p(cw), _p(qk), _p(v),
                  _p(state) if state is not None else 0, T, C, kw, cqk, nk, _p(b), _p(a), _p(self.vec[p + "ssm_a"]),
                  _p(self.vec[p + "ssm_dt.bias"]), _p(beta), _p(g), nv)
        if st is not None:
            st["conv"][l] = state
        S = st["S"].get(l) if st else None
        if S is None:
            S = torch.zeros(nv, 128, 128, device=dvc)
        out = torch.empty(T, nv, 128, device=dvc)
        gc = gdn_chunk(dvc.index or 0)
        if T > 1 and gdn_fused(dvc.index or 0):
            from kindi import pf_core
            pf_core.gdn_chunk(d_, s_, T, nk, nv, _p(qk), _p(qk) + T * nk * 128 * 4, v, g, beta, S, out)
        elif gc > 0 and T > 1:
            qf = qk.view(-1)
            gdn_chunked(qf[:T * nk * 128].view(T, nk, 128), qf[T * nk * 128:].view(T, nk, 128), v.view(T, nv, 128),
                        g, beta, S, out, gc)
        else:
            L.gdn(d_, s_, T, nk, nv, _p(qk), _p(qk) + T * nk * 128 * 4, _p(v), _p(g), _p(beta), _p(S), _p(out))
        if st is not None:
            st["S"][l] = S
        o = torch.empty((T, nv * 128), dtype=torch.float32, device=dvc)
        z = z.contiguous()
        L.gnormT(d_, s_, _p(out), _p(z), _p(self.vec[p + "ssm_norm.weight"]), _p(o), nv, m.eps, T, nv * 128, nv * 128,
                 silu=getattr(m, "gdn_gate", "") == "silu")
        return self.mv(p + "ssm_out.weight", o)

    def attn(self, l, x, st):
        m = self.ref
        p = "blk.%d." % l
        T = x.shape[0]
        p0 = st["pos"] if st else 0
        nh, nkv, hd = m.nh, m.nkv, m.hd
        qg = self.mv(p + "attn_q.weight", x).view(T, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(T, nh * hd)
        q = rms(q, self.vec[p + "attn_q_norm.weight"], m.eps)
        k = rms(self.mv(p + "attn_k.weight", x).view(T, nkv, hd), self.vec[p + "attn_k_norm.weight"], m.eps)
        v = self.mv(p + "attn_v.weight", x).view(T, nkv, hd)
        pos = torch.arange(p0, p0 + T, device=x.device)
        q, k = self._rope(q, pos), self._rope(k, pos)
        kr = self.mv(p + "indexer.k_proj.weight", x)
        if st is not None:
            if self._share_rows(l, st, p0, k, v, kr):
                k, v, kr = st["k"][l], st["v"][l], st["ik"][l]
            else:
                if l in st["k"]:
                    k, v = torch.cat([st["k"][l], k]), torch.cat([st["v"][l], v])
                st["k"][l], st["v"][l] = k, v
                if l in st["ik"]:
                    kr = torch.cat([st["ik"][l], kr])
                st["ik"][l] = kr
        if (env("KINDI_QXG_TENSOR_QSA") == "fp16" and kr.shape[0] >= 2 * R.QSA_TOKENS
                and hd in (128, 256) and nh // nkv <= 16 and _qxg.tensor_cores(x.device.index)):
            try:
                from kindi.qx_prefill_qsa import selected_attention
            except ModuleNotFoundError as error:
                if error.name != "triton":
                    raise
            else:
                selected, valid = R.qsa_positions(self._index_q(l, x, pos), kr, pos,
                                                   self.vec[p + "indexer.k_norm.weight"], m.eps, self._rope)
                attended = selected_attention(q, k, v, selected, valid)
                return self.mv(p + "attn_output.weight", attended.reshape(T, -1) * torch.sigmoid(gate))
        if (Q4FA and CAUSAL_PREFILL and kr.shape[0] <= R.QSA_TOKENS and T >= 32 and hd in (64, 128, 256)
                and _qxg.is_hip() and nh % nkv == 0):
            # AMD (q4-amdpf; fast mode, KINDI_QXG_Q4FA): every visible key is selected, so the attention is causal:
            # pf_core's tiled prompt attention on WMMA (k_fa_f*: fp32 K/V read as stored, fp16 products, the gate
            # fused) instead of the PyTorch score blocks (fp16 copies, masks, softmax: about 0.5 s of a 780M 4K read)
            from kindi import pf_core
            if pf_core.attn_ok(x.device.index, hd):
                qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
                o = torch.empty((T, nh, hd), dtype=torch.float32, device=x.device)
                gc = gate.contiguous()
                pf_core.attn_prefill(x.device.index, torch.cuda.current_stream(x.device).cuda_stream, qc, kc, vc, o,
                                     T=T, Hq=nh, Hkv=nkv, D=hd, pos0=kc.shape[0] - T, scale=1.0 / math.sqrt(hd),
                                     q_strides=(nh * hd, hd), kv_strides=(nkv * hd, hd), o_strides=(nh * hd, hd),
                                     kv_fp32=kc.dtype == torch.float32, gate=gc, gate_stride_t=nh * hd)
                return self.mv(p + "attn_output.weight", o.view(T, -1))
        if CAUSAL_PREFILL and kr.shape[0] <= R.QSA_TOKENS:
            # Every visible key fits. Keep the raw index keys above for future chunks.
            mask = torch.arange(kr.shape[0], device=x.device)[None, :] <= pos[:, None]
        else:
            mask = R.qsa_mask(self._index_q(l, x, pos), kr, pos, self.vec[p + "indexer.k_norm.weight"], m.eps, self._rope)
        # grouped: Q head h reads KV head h // rep, without copying K and V out to every Q head (at 16K positions
        # those copies took about 800 MB)
        rep = nh // nkv
        qg = q.reshape(T, nkv, rep, hd)
        if FAST["attn"]:
            o = self._attn_fast(qg, k, v, mask, hd).reshape(T, -1)
            return self.mv(p + "attn_output.weight", o * torch.sigmoid(gate))
        if HXXATT and _qxg.wmma(x.device) and hd % 32 == 0:
            o = self._attn_precise(qg, k, v, mask, hd, p0)
            return self.mv(p + "attn_output.weight", o * torch.sigmoid(gate))
        outs = []
        for a in range(0, T, QCHUNK):                 # queries in sub-chunks: the scores stay QCHUNK x keys
            end = min(k.shape[0], p0 + a + QCHUNK) if CAUSAL_PREFILL else k.shape[0]
            s = torch.einsum("tgrd,sgd->grts", qg[a:a + QCHUNK], k[:end]) / math.sqrt(hd)
            s = s.masked_fill(~mask[None, None, a:a + QCHUNK, :end], float("-inf"))
            outs.append(torch.einsum("grts,sgd->tgrd", torch.softmax(s, -1), v[:end]))
        o = torch.cat(outs).reshape(T, -1)
        return self.mv(p + "attn_output.weight", o * torch.sigmoid(gate))

    def _attn_precise(self, qg, k, v, mask, hd, p0):
        """the exact path's attention on AMD WMMA (KINDI_QXG_HXXATT): the same blocks as the PyTorch loop (QCHUNK
        queries, the causal key prefix), the scores q . k and the values p . v on k_hgxx_wt (fp32 operands as hi + lo
        fp16, fp32 rounding level) instead of rocBLAS's fp32 batched GEMMs; the softmax and the mask in PyTorch fp32.
        qg [T, nkv, rep, hd], k / v [S, nkv, hd] fp32; returns [T, nkv * rep * hd]"""
        T, nkv, rep, _ = qg.shape
        S = k.shape[0]
        dv = qg.device
        L = lib()
        d_, st = _st(qg)
        k, v = k.contiguous(), v.contiguous()
        spad = (S + 31) // 32 * 32
        vt = torch.zeros((nkv, hd, spad), dtype=torch.float32, device=dv)   # V transposed, zero past the keys
        vt[:, :, :S] = v.permute(1, 2, 0)
        o = torch.empty((T, nkv, rep, hd), dtype=torch.float32, device=dv)
        for a in range(0, T, QCHUNK):
            qc = min(QCHUNK, T - a)
            end = min(S, p0 + a + QCHUNK) if CAUSAL_PREFILL else S
            epad = (end + 31) // 32 * 32
            mk = mask[a:a + qc, :end] if mask.dim() == 2 else \
                torch.arange(end, device=dv)[None, :] <= mask[a:a + qc, None]
            for g in range(nkv):
                xq = qg[a:a + qc, g].reshape(qc * rep, hd).contiguous()
                sc = torch.empty((qc * rep, end), dtype=torch.float32, device=dv)
                L.hgxx_wt(d_, st, _p(xq), hd, _p(k) + 4 * g * hd, nkv * hd, _p(sc), end, qc * rep, end, hd)
                sc = (sc / math.sqrt(hd)).view(qc, rep, end).masked_fill_(~mk[:, None, :], float("-inf"))
                pr = torch.zeros((qc * rep, epad), dtype=torch.float32, device=dv)
                pr[:, :end] = torch.softmax(sc, -1).view(qc * rep, end)
                og = torch.empty((qc * rep, hd), dtype=torch.float32, device=dv)
                L.hgxx_wt(d_, st, _p(pr), epad, _p(vt[g]), spad, _p(og), hd, qc * rep, hd, epad)
                o[a:a + qc, g] = og.view(qc, rep, hd)
        return o.reshape(T, -1)

    def _attn_fast(self, qg, k, v, mask, hd):
        """the prompt's attention in the fast mode (lossy, see _fast_config): KINDI_FAST_ATTN=tf32, the products in
        TF32; fp16, fp16 inputs with an fp32 softmax. mask: [T, positions] bool, or the queries' positions [T] (the
        mask rows of each query block are made from them: no [T, positions] tensor at long contexts)"""
        fa = FAST["attn"]
        T, nkv, rep, _ = qg.shape
        if fa == "qsafa" and hd == 256 and rep == 8 and _qxg.tensor_cores(qg.device):
            S = k.shape[0]
            words = (S + 31) // 32
            dv = qg.device
            q = qg.reshape(T, nkv * rep, hd).contiguous()
            k16, v16 = k.contiguous().half(), v.contiguous().half()
            m8 = mask.contiguous().view(torch.uint8)
            mb = torch.empty((T, words), dtype=torch.int32, device=dv)
            out = torch.empty_like(q)
            L = lib()
            d_, st = _st(q)
            L.mask_bits(d_, st, _p(m8), T, S, words, _p(mb))
            L.qsa_fa(d_, st, _p(q), _p(k16), _p(v16), _p(mb), _p(out), T, S, nkv, words, 1.0 / math.sqrt(hd))
            return out.view(T, nkv, rep, hd)
        if fa == "qsafa":
            fa = "fp16" if _qxg.is_hip() else "tf32"
        prev = torch.backends.cuda.matmul.allow_tf32
        prevh = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_tf32 = fa == "tf32" or prev
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        try:
            outs = []
            p0 = k.shape[0] - qg.shape[0]
            qc = qchunk_for(k.shape[0])
            for a in range(0, qg.shape[0], qc):
                end = min(k.shape[0], p0 + a + qc) if CAUSAL_PREFILL else k.shape[0]
                mk = (mask[a:a + qc, :end] if mask.dim() == 2 else
                      torch.arange(end, device=mask.device)[None, :] <= mask[a:a + qc, None])
                qq = qg[a:a + qc] / math.sqrt(hd)
                if fa == "fp16":
                    s = torch.einsum("tgrd,sgd->grts", qq.half(), k[:end].half()).float()
                else:
                    s = torch.einsum("tgrd,sgd->grts", qq, k[:end])
                pr = torch.softmax(s.masked_fill_(~mk[None, None], float("-inf")), -1)    # (in place: s is new)
                if fa == "fp16":
                    outs.append(torch.einsum("grts,sgd->tgrd", pr.half(), v[:end].half()).float())
                else:
                    outs.append(torch.einsum("grts,sgd->tgrd", pr, v[:end]))
            return torch.cat(outs)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prevh

    def _index_q(self, l, x, pos):
        """the QSA indexer queries [T, heads, d] (normed, RoPE at pos)"""
        m = self.ref
        p = "blk.%d." % l
        di = self.mat[p + "indexer.k_proj.weight"][2]
        qi = self.mv(p + "indexer.q_proj.weight", x).view(x.shape[0], -1, di)
        return self._rope(rms(qi, self.vec[p + "indexer.q_norm.weight"], m.eps), pos)

    def _rope(self, x, pos):
        m = self.ref
        half = m.rope_dim // 2
        inv = getattr(self, "_inv", None)
        if inv is None:
            inv = self._inv = {}
        if x.device not in inv:                     # cached per card (no host copy inside a graph capture)
            inv[x.device] = m.inv_freq.to(x.device)
        ang = (pos[:, None].double() * inv[x.device][None, :]).float()
        c, s = ang.cos()[:, None, :], ang.sin()[:, None, :]
        x1, x2, rest = x[..., :half], x[..., half:m.rope_dim], x[..., m.rope_dim:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, rest], dim=-1)

    def _stream_ok(self, l, T):
        """KINDI_QXG_STREAM=1 (phase G): a prompt chunk of at least KINDI_QXG_STREAM_MIN tokens (64) gets all its
        experts on the card: the cached ones in place, the others copied from the page-locked file pages into a ring
        of card rows and computed there (int8 tensor cores, the CPU's bits), so no value rows come back from the CPU.
        Needs one CUDA tensor-core card and pinned file pages or a bounded pinned host buffer."""
        if not getattr(self, "stream", False) or T < int(os.environ.get("KINDI_QXG_STREAM_MIN", "64")):
            return None
        cc = self.cache_of.get(l)
        if cc is None or len(self.devices) != 1 or not _qxg.tensor_cores(self.devices[0]):
            return None
        if self._staged_stream:
            if not hasattr(self, "_stream_host_ring"):
                half = max(1, int(env("KINDI_QXG_RING", "32")) // 2)
                host_stages = int(env("KINDI_QXG_HOST_STAGES", "2"))
                if host_stages not in (2, 3, 4):
                    raise ValueError("KINDI_QXG_HOST_STAGES must be 2, 3, or 4")
                pack_threads = int(env("KINDI_QXG_HOST_PACK_THREADS", "0"))
                if pack_threads not in (0, 2, 3):
                    raise ValueError("KINDI_QXG_HOST_PACK_THREADS must be 0, 2, or 3")
                max_row_bytes = max(sum(nb for _, _, nb in parts) for parts in cc.src.values())
                try:
                    self._stream_host_ring = torch.empty((host_stages, half * max_row_bytes), dtype=torch.uint8,
                                                         pin_memory=True)
                except RuntimeError as exc:
                    self.log("expert prompt staging unavailable: %s" % exc)
                    self._stream_host_ring = None
                self._stream_host_ready = [None] * host_stages
                self._stream_host_pack_pool = (ThreadPoolExecutor(max_workers=pack_threads)
                                               if pack_threads and self._stream_host_ring is not None else None)
            return cc if self._stream_host_ring is not None else None
        if not getattr(cc, "pinned", False):
            cc.pinned = cc._pin()
            if not cc.pinned:
                return None
        return cc

    def _prefetch_expert_prefix(self, l, tokens, limit):
        self._prefetched = None
        cc = self._stream_ok(l, tokens)
        if cc is None:
            return
        missing = self.slot[l] < 0
        priority = self._prefetch_priority.get(l)
        if env("KINDI_QXG_PREFETCH_ORDER") == "usage" and priority is not None:
            cold = np.sort(priority[missing[priority]][:limit])
        else:
            cold = np.flatnonzero(missing)[:limit]
        if not cold.size:
            return
        source = cc.src[l]
        if self._staged_stream:
            self._readahead_experts(source, cold)
            return
        widths = np.array([width for _, _, width in source], np.uintp)
        total = int(widths.sum()) * cold.size
        dv = self.devices[0]
        bank = getattr(self, "_prefetch_bank", None)
        new_bank = bank is None or bank.numel() < total
        if new_bank:
            available = torch.cuda.mem_get_info(dv)[0] + torch.cuda.memory_reserved(dv) - torch.cuda.memory_allocated(dv)
            if available < total + (384 << 20):
                return
            try:
                bank = torch.empty(total, dtype=torch.uint8, device=dv)
            except torch.OutOfMemoryError:
                return
            self._prefetch_bank = bank
        side = getattr(self, "_ring_stream", None)
        if side is None:
            side = self._ring_stream = torch.cuda.Stream(dv)
        if new_bank:
            # The main stream may still use the caching allocator's previous occupant.
            side.wait_stream(torch.cuda.current_stream(dv))
        reusable = getattr(self, "_prefetch_reusable", None)
        if reusable is not None:
            side.wait_event(reusable)
        hosts = np.array([np.frombuffer(mm, np.uint8).ctypes.data + base for mm, base, _ in source], np.uintp)
        planes = cold.size * np.array([0, widths[0], widths[0] + widths[1]], np.uintp)
        entries = np.uintp(bank.data_ptr()) + np.arange(cold.size, dtype=np.uintp)[:, None] * widths + planes
        starts = np.concatenate(([0], np.flatnonzero(np.diff(cold) != 1) + 1))
        lengths = np.diff(np.append(starts, cold.size)).astype(np.uintp)
        origins = hosts + cold[starts, None].astype(np.uintp) * widths
        sizes = lengths[:, None] * widths
        destinations = entries[starts]
        cu, copy_stream = lib().cu, ctypes.c_void_p(side.cuda_stream)
        early = None
        if env("KINDI_QXG_PREFETCH_PHASES") == "1":
            _submit_weight_copies(cu, copy_stream, np.ascontiguousarray(origins[:, :2]),
                                  np.ascontiguousarray(destinations[:, :2]), np.ascontiguousarray(sizes[:, :2]))
            early = torch.cuda.Event()
            early.record(side)
            origins, destinations, sizes = (np.ascontiguousarray(a[:, 2:3]) for a in (origins, destinations, sizes))
        _submit_weight_copies(cu, copy_stream, origins, destinations, sizes)
        bank.record_stream(side)
        ready = torch.cuda.Event()
        ready.record(side)
        slots = np.full(self.ref.n_exp, -1, np.int32)
        slots[cold] = np.arange(cold.size)
        self._prefetched = l, slots, entries, early if early is not None else ready, ready if early is not None else None
        self._prefetch_reusable = ready      # no consumer is also a valid reuse case
        self.times["stream_bytes"] = self.times.get("stream_bytes", 0) + total
        self.times["stream_copies"] = self.times.get("stream_copies", 0) + len(starts) * len(widths)
        self.times["prefetch_experts"] = self.times.get("prefetch_experts", 0) + cold.size

    def _readahead_experts(self, sources, experts):
        """Request the likely cold experts' file pages while GPU work can proceed."""
        import mmap
        if not hasattr(mmap, "MADV_WILLNEED"):
            return
        cuts = np.append(np.flatnonzero(np.diff(experts) != 1) + 1, len(experts))
        start = 0
        for cut in cuts:
            first, last = int(experts[start]), int(experts[cut - 1])
            for mm, base, width in sources:
                begin = base + first * width
                page = begin // mmap.PAGESIZE * mmap.PAGESIZE
                try:
                    mm.madvise(mmap.MADV_WILLNEED, page, base + (last + 1) * width - page)
                except (AttributeError, OSError):
                    return                         # staging can fetch the same bytes on demand
            start = cut

    def _experts_stream(self, l, cc, x, idx_h, parts):
        """every pick of the chunk on the card (see _stream_ok): experts grouped as in experts(); the cached ones in
        one pass; the others in batches of KINDI_QXG_RING / 2 experts, each batch's copies (a side stream, direct
        from the page-locked pages) landing in one half of the ring while the other half computes"""
        m, L = self.ref, lib()
        T, n = idx_h.shape
        K, Fd = H, m.w.t["blk.%d.ffn_gate_exps.weight" % l][2][1]
        gty = m.w.t["blk.%d.ffn_gate_exps.weight" % l][3]
        dty = m.w.t["blk.%d.ffn_down_exps.weight" % l][3]
        dv = x.device
        flat = idx_h.reshape(-1)
        staged = self._staged_stream
        coalesce = staged or env("KINDI_QXG_STREAM_UPLOAD") == "packed-pipeline"
        uq, fi = np.unique(flat, return_index=True)
        cached = self.slot[l][uq] >= 0
        prefetched = getattr(self, "_prefetched", None)
        ahead = prefetched[1][uq] >= 0 if prefetched is not None and prefetched[0] == l else np.zeros_like(cached)
        ahead &= ~cached
        # Keep cached experts in first-use order. Sort cold experts by index for contiguous copies.
        absent = ~(cached | ahead)
        misses = uq[absent] if coalesce else uq[absent][np.argsort(fi[absent])]
        order = np.concatenate([uq[cached][np.argsort(fi[cached])], uq[ahead], misses])
        n_hot = int(cached.sum())
        n_ready = n_hot + int(ahead.sum())
        ready_group = max(1, int(env("KINDI_QXG_PREFETCH_COMPUTE_GROUP", str(n_ready - n_hot))))
        ready_ranges = [(u, min(u + ready_group, n_ready)) for u in range(n_hot, n_ready, ready_group)]
        umap = np.full(m.n_exp, -1, np.int64)
        umap[order] = np.arange(len(order))
        u_of = umap[flat]
        perm = np.argsort(u_of, kind="stable")
        ptok = (np.arange(T * n) // n)[perm].astype(np.int32)
        pslot = (np.arange(T * n) % n)[perm].astype(np.int32)
        pstart = np.concatenate([[0], np.cumsum(np.bincount(u_of, minlength=len(order)))]).astype(np.int32)
        src = cc.src[l]                                      # (mm, base, bytes per expert) of gate, up, down
        nbs = [nb for _, _, nb in src]
        rowb = sum(nbs)
        R = max(2, int(env("KINDI_QXG_RING", "32")) // 2 * 2)
        ring = getattr(self, "_ring", None)
        if ring is None or ring.shape[0] < R or ring.device != dv:   # rows of the largest expert of any layer
            wmax = max(sum(nb for _, _, nb in parts_) for parts_ in cc.src.values())
            self._ring = ring = torch.empty((R, wmax), dtype=torch.uint8, device=dv)
        buf = self.hot[l]
        mats = np.empty(3 * len(order), np.int64)
        for u, e in enumerate(order[:n_hot]):
            a = buf.data_ptr() + int(self.slot[l][e]) * buf.shape[1]
            mats[3 * u], mats[3 * u + 1], mats[3 * u + 2] = a, a + nbs[0], a + nbs[0] + nbs[1]
        if n_ready > n_hot:
            mats.reshape(-1, 3)[n_hot:n_ready] = prefetched[2][prefetched[1][uq[ahead]]]
        half = R // 2
        compact = env("KINDI_QXG_COMPACT_STREAM") == "1"
        if coalesce:
            widths = np.array(nbs, dtype=np.uintp)
            planes = R * np.array([0, nbs[0], nbs[0] + nbs[1]], dtype=np.uintp)
            rows = np.arange(len(misses), dtype=np.uintp) % R
            destinations = np.uintp(ring.data_ptr()) + rows[:, None] * widths + planes
            mats.reshape(-1, 3)[n_ready:] = destinations
        else:
            for i in range(len(misses)):
                a = ring.data_ptr() + (i % R) * ring.shape[1]
                u = n_ready + i
                mats[3 * u], mats[3 * u + 1], mats[3 * u + 2] = a, a + nbs[0], a + nbs[0] + nbs[1]
        xt = None
        group_start = {}
        npair = int(pstart[-1])
        if compact:
            # One group consumes its scratch before the next group reuses it on the compute stream.
            groups = [(0, n_hot)] if n_hot else []
            groups += ready_ranges
            groups += [(n_ready + b, n_ready + min(b + half, len(misses))) for b in range(0, len(misses), half)]
            boundaries = []
            offset = 0
            for u0, u1 in groups:
                p0, p1 = int(pstart[u0]), int(pstart[u1])
                boundaries.append(pstart[u0:u1 + 1] - p0)
                group_start[u0] = offset
                offset += u1 - u0 + 1
            npair = max(int(pstart[u1] - pstart[u0]) for u0, u1 in groups)
            packed_start = np.concatenate(boundaries)
        else:
            packed_start = pstart
        if L.XTILE:                                          # the tiled expert GEMM's tile list
            tl, tstart = xtiles(pstart, L.XT_BN)
            if compact:
                for u0, u1 in groups:
                    tiles = tl[tstart[u0]:tstart[u1]]
                    tiles[:, 0] -= u0
                    tiles[:, 1:3] -= pstart[u0]
            mats_d, pstart_d, ptok_d, pslot_d, tl_d = _upload(dv, mats, packed_start, ptok, pslot, tl)
            xt = (tl_d, tstart)
        else:
            mats_d, pstart_d, ptok_d, pslot_d = _upload(dv, mats, packed_start, ptok, pslot)
        xc = x.contiguous()
        xq = torch.empty((T, K), dtype=torch.int8, device=dv)
        xd = torch.empty((T, K // 256), dtype=torch.float32, device=dv)
        gg = torch.empty((npair, Fd), dtype=torch.float32, device=dv)
        vv = torch.empty((npair, Fd), dtype=torch.float32, device=dv)
        h = gg if compact else torch.empty((npair, Fd), dtype=torch.float32, device=dv)
        hq = torch.empty((npair, Fd), dtype=torch.int8, device=dv)
        hd = torch.empty((npair, Fd // L.DN), dtype=torch.float32, device=dv)
        main = torch.cuda.current_stream(dv)
        d_, st = _st(xc)
        fact = L.FACT and gty == 12 and dty == 12 and xt is not None and getattr(self, "tcx", True)
        if fact:                                             # float activations: hi / lo / sums of x and of h
            fx = L.fpack(d_, st, _p(xc), T, K)
            fh = L.fpack_alloc(d_, npair, Fd)
        else:
            L.quant256(d_, st, _p(xc), T * K, _p(xq), _p(xd))

        def run(u0, u1, down_ready=None):                    # experts u0 .. u1 - 1 (their pairs are contiguous)
            if u1 <= u0:
                return
            p0, p1 = int(pstart[u0]), int(pstart[u1])
            count = (p1 - p0) * Fd
            md, pd = mats_d, pstart_d
            tk, sk, tiles = ptok_d, pslot_d, xt
            lo, hi = u0, u1
            gp, vp, hp, hqp, hdp = gg[p0:], vv[p0:], h[p0:], hq[p0:], hd[p0:]
            if compact:
                md, pd = mats_d[3 * u0:], pstart_d[group_start[u0]:]
                tk, sk = ptok_d[p0:], pslot_d[p0:]
                if xt is not None:
                    first_tile = int(xt[1][u0])
                    tiles = (xt[0][first_tile:], xt[1][u0:u1 + 1] - first_tile)
                lo, hi = 0, u1 - u0
                gp, vp, hp, hqp, hdp = gg, vv, h, hq, hd
            if fact:
                q0 = 0 if compact else p0
                for part, o in ((0, gg), (1, vv)):
                    _xmmf(L, d_, st, K, Fd, part, md, tk, sk, n, 0, fx, _p(o), Fd, tiles, lo, hi)
                L.silu_mul(d_, st, _p(gp), _p(vp), _p(hp), count)
                L.fpack_into(d_, st, _p(hp), p1 - p0, Fd, fh, q0)
                if down_ready is not None:
                    main.wait_event(down_ready)
                _xmmf(L, d_, st, Fd, K, 2, md, tk, sk, n, 1, fh, _p(parts), K, tiles, lo, hi)
                return
            if getattr(self, "tcx", True):
                for part, o in ((0, gg), (1, vv)):
                    _xmm(L, d_, st, gty, K, Fd, 256, part, md, pd, tk, sk, n, 0, _p(xq), _p(xd), _p(o),
                         Fd, tiles, lo, hi)
                L.silu_mul(d_, st, _p(gp), _p(vp), _p(hp), count)
            else:
                # without the int8 tensor-core kernels (KINDI_QXG_TCX=0; the K-quant experts of qwen35moe files):
                # gate, up and silu on the CUDA-core rows (k_gate_up: the bits of the decode and the CPU)
                L.gate_up(d_, st, gty, K, Fd, hi - lo, _p(md[3 * lo:]), _p(pd[lo:]), _p(tk), _p(xq), _p(xd), _p(h))
            L.quant_dn(d_, st, _p(hp), count, _p(hqp), _p(hdp))
            if down_ready is not None:
                main.wait_event(down_ready)
            if L.DN in (64, 256) and getattr(self, "tcx", True):
                _xmm(L, d_, st, dty, Fd, K, L.DN, 2, md, pd, tk, sk, n, 1, _p(hq), _p(hd), _p(parts),
                     K, tiles, lo, hi)
            else:
                L.down(d_, st, dty, K, Fd, n, hi - lo, _p(md[3 * lo:]), _p(pd[lo:]), _p(tk), _p(sk), _p(hq), _p(hd),
                       _p(parts))

        side = getattr(self, "_ring_stream", None)
        if side is None:
            side = self._ring_stream = torch.cuda.Stream(dv)
        side.wait_stream(main)                               # the ring's last users (the previous layer) come first
        run(0, n_hot)
        if n_ready > n_hot:
            main.wait_event(prefetched[3])
            for start, end in ready_ranges:
                run(start, end, prefetched[4])
            self._prefetch_reusable = torch.cuda.Event()
            self._prefetch_reusable.record(main)
            self.times["prefetch_hits"] = self.times.get("prefetch_hits", 0) + n_ready - n_hot
        cu, ss = L.cu, ctypes.c_void_p(side.cuda_stream)
        hosts = [(np.frombuffer(mm, np.uint8).ctypes.data + base, nb) for mm, base, nb in src]
        if staged:
            tables = [np.ndarray((m.n_exp, nb), dtype=np.uint8, buffer=mm, offset=base) for mm, base, nb in src]
            flat_ring = ring.view(-1)
            pack_pool = self._stream_host_pack_pool
            pack_spans = env("KINDI_QXG_HOST_PACK_SPANS", "1" if self.flash_stream else "0") == "1"
        elif coalesce:
            sources = np.array([a for a, _ in hosts], dtype=np.uintp) + misses.astype(np.uintp)[:, None] * widths

            def upload(starts, lengths, columns):
                origin = np.ascontiguousarray(sources[starts, columns])
                dest = np.ascontiguousarray(destinations[starts, columns])
                sizes = np.ascontiguousarray(lengths[:, None] * widths[columns])
                _submit_weight_copies(cu, ss, origin, dest, sizes)

        done = [None, None]                                  # per ring half: the event after its last compute
        copy_ops = 0
        for b0 in range(0, len(misses), half):
            hf = (b0 // half) % 2
            if done[hf] is not None:
                side.wait_event(done[hf])                    # that half's previous batch has been computed
            end = min(b0 + half, len(misses))
            if staged:
                # Host slots only wait for their own DMA. Extra slots let the
                # CPU pack the next batch while both device halves are busy.
                hs = (b0 // half) % len(self._stream_host_ready)
                host = self._stream_host_ring[hs]
                reused = self._stream_host_ready[hs]
                if reused is not None:
                    reused.synchronize()                    # the DMA must finish before the CPU overwrites the half
                count = end - b0
                inputs, outputs, views = [], [], []
                offset = 0
                for plane, size in zip(planes, nbs):
                    length = count * size
                    data = host[offset:offset + length]
                    start = int(plane) + hf * half * size
                    inputs.append(data)
                    views.append(data.numpy().reshape(count, size))
                    outputs.append(flat_ring[start:start + length])
                    offset += length
                experts = misses[b0:end]
                spans = _weight_spans(experts) if pack_spans else None
                landed, down_ready = torch.cuda.Event(), torch.cuda.Event()
                copies = []
                with torch.cuda.stream(side):
                    try:
                        for table, view in zip(tables, views):
                            if pack_pool is None:
                                _pack_weight_rows(table, view, experts, spans)
                            else:
                                copies.append(pack_pool.submit(_pack_weight_rows, table, view, experts, spans))
                        for part in (0, 1):
                            if copies:
                                copies[part].result()
                            outputs[part].copy_(inputs[part], non_blocking=True)
                        landed.record(side)
                        if copies:
                            copies[2].result()
                        outputs[2].copy_(inputs[2], non_blocking=True)
                    finally:
                        if copies:
                            wait(copies)
                        down_ready.record(side)
                        self._stream_host_ready[hs] = down_ready
                copy_ops += len(inputs)
            elif coalesce:
                # Both index order and ring layout are contiguous within each run.
                starts = np.concatenate(([b0], np.flatnonzero(np.diff(misses[b0:end]) != 1) + b0 + 1))
                lengths = np.diff(np.append(starts, end)).astype(np.uintp)
                upload(starts, lengths, slice(0, 2))
                copy_ops += len(starts) * len(hosts)
            else:
                for i in range(b0, end):
                    e = int(misses[i])
                    dst = ring.data_ptr() + (i % R) * ring.shape[1]
                    for a, nb in hosts:
                        cu.cuMemcpyHtoDAsync_v2(ctypes.c_uint64(dst), ctypes.c_void_p(a + e * nb), ctypes.c_size_t(nb), ss)
                        dst += nb
                copy_ops += (end - b0) * len(hosts)
            if not staged:
                landed = torch.cuda.Event()
                landed.record(side)
                down_ready = None
                if coalesce:
                    upload(starts, lengths, slice(2, 3))
                    down_ready = torch.cuda.Event()
                    down_ready.record(side)
            main.wait_event(landed)
            run(n_ready + b0, n_ready + end, down_ready)
            done[hf] = torch.cuda.Event()
            done[hf].record(main)
        self.times["stream_bytes"] = self.times.get("stream_bytes", 0) + len(misses) * rowb
        self.times["stream_experts"] = self.times.get("stream_experts", 0) + len(misses)
        self.times["stream_copies"] = self.times.get("stream_copies", 0) + copy_ops

    def experts(self, l, x, idx, top, idx_h=None, defer=False):
        """the routed experts: the card's hot experts here, the others on the CPU, combined in slot order.
        defer: the CPU's part runs in a thread; returns a callable that waits for it and gives (out, parts), so the
        card can go on with other work meanwhile (KINDI_QXG_LM_OVERLAP). The same rows and combine either way."""
        m = self.ref
        T, n = idx.shape
        cc = self._stream_ok(l, T)
        if cc is not None:                                   # phase G: every pick on the card
            K = H
            parts = torch.empty((T, n, K), dtype=torch.float32, device=x.device)
            self._experts_stream(l, cc, x, idx.int().cpu().numpy() if idx_h is None else idx_h, parts)
            out = torch.empty((T, K), dtype=torch.float32, device=x.device)
            w = top.float().contiguous()
            lib().combine(*_st(out), T, n, K, _p(w), _p(parts), _p(out))
            return out, parts
        K, Fd = H, m.w.t["blk.%d.ffn_gate_exps.weight" % l][2][1]
        dv = x.device
        if PF_MOE and idx_h is None and self.hot_count.get(l, 0) == m.n_exp:
            r = self._experts_dev(l, x, idx, top, K, Fd)
            if r is not None:
                return (lambda: r) if defer else r
        idx_h = idx.int().cpu().numpy()
        hot = self.slot[l][idx_h] >= 0                         # [T, n]
        parts = torch.empty((T, n, K), dtype=torch.float32, device=dv)
        L = lib()
        if hot.any():
            gty = m.w.t["blk.%d.ffn_gate_exps.weight" % l][3]
            dty = m.w.t["blk.%d.ffn_down_exps.weight" % l][3]
            hp = np.nonzero(hot.reshape(-1))[0]                 # the card's (token, slot) pairs, in order
            e_hot = idx_h.reshape(-1)[hp]
            uq, fi = np.unique(e_hot, return_index=True)
            uexp = uq[np.argsort(fi)]                           # experts in first-use order
            umap = np.full(m.n_exp, -1, np.int64)
            umap[uexp] = np.arange(len(uexp))
            u_of = umap[e_hot]
            perm = np.argsort(u_of, kind="stable")             # grouped by expert, (token, slot) order kept
            ptok = (hp // n)[perm].astype(np.int32)
            pslot = (hp % n)[perm].astype(np.int32)
            pstart = np.concatenate([[0], np.cumsum(np.bincount(u_of, minlength=len(uexp)))]).astype(np.int32)
            buf = self.hot[l]
            gb = self._nbytes("blk.%d.ffn_gate_exps.weight" % l) // m.n_exp
            base = buf.data_ptr()
            rowb = buf.shape[1]
            mats = np.empty(3 * len(uexp), np.int64)
            for u, e in enumerate(uexp):
                a = base + int(self.slot[l][e]) * rowb
                mats[3 * u], mats[3 * u + 1], mats[3 * u + 2] = a, a + gb, a + 2 * gb
            tcx = getattr(self, "tcx", False) and (_qxg.tensor_cores(dv) or _qxg.wmma(dv))
            # a card without tensor cores or WMMA (Pascal, Maxwell): the tiled float-FMA expert GEMM (k_xmm_mxf, the
            # same integer sums and float steps as the CUDA-core rows); KINDI_QXG_MXF=0: the rows
            mxf = _qxg.mxf_experts_on(dv, tcx)
            xt = None
            if tcx and ((L.XTILE and _qxg.tensor_cores(dv)) or (L.XWT and _qxg.wmma(dv))):   # the tiled GEMM's tiles
                tl, tstart = xtiles(pstart, L.XT_BN)
                mats_d, pstart_d, ptok_d, pslot_d, tl_d = _upload(dv, mats, pstart, ptok, pslot, tl)
                xt = (tl_d, tstart)
            else:
                mats_d, pstart_d, ptok_d, pslot_d = _upload(dv, mats, pstart, ptok, pslot)
            xc = x.contiguous()
            xq = torch.empty((T, K), dtype=torch.int8, device=dv)
            xd = torch.empty((T, K // 256), dtype=torch.float32, device=dv)
            npair = int(pstart[-1])
            h = torch.empty((npair, Fd), dtype=torch.float32, device=dv)
            hq = torch.empty((npair, Fd), dtype=torch.int8, device=dv)
            hd = torch.empty((npair, Fd // L.DN), dtype=torch.float32, device=dv)
            d_, st = _st(xc)
            fact = L.FACT and gty == 12 and dty == 12 and xt is not None
            slotf = (L.FACT and gty == 12 and dty == 12 and xt is None and K % 256 == 0 and Fd % 256 == 0
                     and not tcx)
            if slotf:                                        # float activations on a card without tensor cores
                sm = self._slotmap_dev(l, dv)
                ix = idx.int().contiguous()
                ns = T * n
                _xh, _xl, xs = L.xsplit(d_, st, _p(xc), T, K)
                hh = torch.empty((ns, Fd), dtype=torch.float32, device=dv)
                L.gate_up_slots_f(d_, st, K, Fd, ns, _p(ix), _p(sm), _p(buf), buf.shape[1], _p(xc), _p(xs), _p(hh),
                                  tok_nsel=n)
                _hh, _hl, hs = L.xsplit(d_, st, _p(hh), ns, Fd)
                L.down_slots_f(d_, st, K, Fd, ns, _p(ix), _p(sm), _p(buf), buf.shape[1], _p(hh), _p(hs), _p(parts))
                del hh, _xh, _xl, _hh, _hl
            elif fact:                                       # float activations (k_xf_q4k)
                fx = L.fpack(d_, st, _p(xc), T, K)
                gg = torch.empty((npair, Fd), dtype=torch.float32, device=dv)
                vv = torch.empty((npair, Fd), dtype=torch.float32, device=dv)
                for part, o in ((0, gg), (1, vv)):
                    _xmmf(L, d_, st, K, Fd, part, mats_d, ptok_d, pslot_d, n, 0, fx, _p(o), Fd, xt, 0, len(uexp))
                L.silu_mul(d_, st, _p(gg), _p(vv), _p(h), npair * Fd)
                del gg, vv, fx
                fh = L.fpack(d_, st, _p(h), npair, Fd)
                _xmmf(L, d_, st, Fd, K, 2, mats_d, ptok_d, pslot_d, n, 1, fh, _p(parts), K, xt, 0, len(uexp))
            else:
                L.quant256(d_, st, _p(xc), T * K, _p(xq), _p(xd))
                # KINDI_QXG_TCX=1 (item G, sm_80+): gate/up, and the down on KINDI_QX_DN=64, on int8 tensor cores
                # (the CPU's bits); otherwise the CUDA-core rows
                if tcx:
                    gg = torch.empty((npair, Fd), dtype=torch.float32, device=dv)
                    vv = torch.empty((npair, Fd), dtype=torch.float32, device=dv)
                    for part, o in ((0, gg), (1, vv)):
                        _xmm(L, d_, st, gty, K, Fd, 256, part, mats_d, pstart_d, ptok_d, pslot_d, n, 0, _p(xq),
                             _p(xd), _p(o), Fd, xt, 0, len(uexp))
                    L.silu_mul(d_, st, _p(gg), _p(vv), _p(h), npair * Fd)
                    del gg, vv
                elif mxf:
                    gg = torch.empty((npair, Fd), dtype=torch.float32, device=dv)
                    vv = torch.empty((npair, Fd), dtype=torch.float32, device=dv)
                    for part, o in ((0, gg), (1, vv)):
                        L.xmm_mxf(d_, st, gty, K, Fd, 256, len(uexp), _p(mats_d), part, _p(pstart_d), _p(ptok_d),
                                  _p(pslot_d), n, 0, _p(xq), _p(xd), _p(o), Fd)
                    L.silu_mul(d_, st, _p(gg), _p(vv), _p(h), npair * Fd)
                    del gg, vv
                else:
                    L.gate_up(d_, st, gty, K, Fd, len(uexp), _p(mats_d), _p(pstart_d), _p(ptok_d), _p(xq), _p(xd),
                              _p(h))
                L.quant_dn(d_, st, _p(h), npair * Fd, _p(hq), _p(hd))
                if mxf and not tcx and L.DN in (64, 256):
                    L.xmm_mxf(d_, st, dty, Fd, K, L.DN, len(uexp), _p(mats_d), 2, _p(pstart_d), _p(ptok_d),
                              _p(pslot_d), n, 1, _p(hq), _p(hd), _p(parts), K)
                elif tcx and L.DN in (64, 256):
                    _xmm(L, d_, st, dty, Fd, K, L.DN, 2, mats_d, pstart_d, ptok_d, pslot_d, n, 1, _p(hq), _p(hd),
                         _p(parts), K, xt, 0, len(uexp))
                else:
                    L.down(d_, st, dty, K, Fd, n, len(uexp), _p(mats_d), _p(pstart_d), _p(ptok_d), _p(pslot_d),
                           _p(hq), _p(hd), _p(parts))
        if not hot.all() and os.environ.get("KINDI_QXG_PROMPT_SUM") == "1" and hasattr(self.cpu, "forward_sum"):
            # tracing: the CPU's slots come back summed per token (not the exact slot-order combine)
            out = torch.empty((T, K), dtype=torch.float32, device=dv)
            w = top.float().contiguous()
            parts[torch.from_numpy(~hot).to(dv)] = 0.0
            L.combine(*_st(out), T, n, K, _p(w), _p(parts), _p(out))
            cs = self.cpu.forward_sum(l, x.float().cpu().numpy(), idx_h, hot.astype(np.uint8),
                                      top.float().cpu().numpy())
            return out + torch.from_numpy(cs).to(dv), parts
        if not hot.all() and defer:
            import threading
            import time
            xh = x.float().cpu().numpy()
            ph = np.zeros((T, n, K), np.float32)
            t0 = time.time()
            # P5: a helper card takes the routed experts with the most picks, up to its share of the cold picks; the
            # CPU skips them (the same rows either way: k_xmm_mxf has the CPU's bits)
            sides = self._p5_split(l, idx_h, hot) if getattr(self, "p5_devs", None) else []
            skip = hot.copy()
            for sd in sides:
                skip |= sd[1]
            th = threading.Thread(target=self.cpu.forward_parts, args=(l, xh, idx_h, skip.astype(np.uint8), ph),
                                  daemon=True)
            th.start()
            ress, ths = [], []
            for sd in sides:
                ress.append({})
                ths.append(threading.Thread(target=self._p5_run, args=(l, xh, idx_h, sd, ress[-1]), daemon=True))
                ths[-1].start()

            def finish():
                th.join()
                t_cpu = time.time() - t0
                for t_ in ths:
                    t_.join()
                for r_ in ress:
                    if "err" in r_:
                        raise r_["err"]
                self.times["cpu_experts"] += t_cpu
                with torch.cuda.device(dv):
                    cold = torch.from_numpy(~skip).to(dv)
                    parts[cold] = torch.from_numpy(ph[~skip]).to(dv)
                    for r_ in ress:
                        parts.view(T * n, K)[torch.from_numpy(r_["picks"]).to(dv)] = r_["rows"].to(dv)
                    if sides:
                        self._p5_tune(int((~skip).sum()), t_cpu, [(sd[0], len(r_["picks"]), r_["t"])
                                                                   for sd, r_ in zip(sides, ress)])
                    out = torch.empty((T, K), dtype=torch.float32, device=dv)
                    L.combine(*_st(out), T, n, K, _p(top.float().contiguous()), _p(parts), _p(out))
                return out, parts
            return finish
        if not hot.all():
            import time
            t0 = time.time()
            ph = np.zeros((T, n, K), np.float32)
            self.cpu.forward_parts(l, x.float().cpu().numpy(), idx_h, hot.astype(np.uint8), ph)
            cold = torch.from_numpy(~hot).to(dv)
            parts[cold] = torch.from_numpy(ph[~hot]).to(dv)   # only the CPU's rows cross the link
            self.times["cpu_experts"] += time.time() - t0
        out = torch.empty((T, K), dtype=torch.float32, device=dv)
        w = top.float().contiguous()
        L.combine(*_st(out), T, n, K, _p(w), _p(parts), _p(out))
        if defer:
            return lambda: (out, parts)
        return out, parts

    # ---------------------------------------------------------------- P5: a helper card's share of the CPU experts
    # KINDI_QXG_P5=N (card N; qwen35moe sets it for the two-card TP decode): in the deferred (layer-major) read the
    # card takes the routed experts with the most picks, up to its share of the CPU's picks (the share follows the
    # measured rates: both sides finish together); their weights go up from the mapped file, the rows come back by
    # pick, and the combine is the same. k_xmm_mxf has the CPU's bits, so the logits keep theirs.
    def _p5_split(self, l, idx_h, hot):
        """-> [(card, mask [T, n] of the picks it takes, its experts in order)]: the experts with the most picks go to
        the cards in turn, each up to its share of the cold picks (self.p5_share[card], measured rates)"""
        cold = ~hot
        if not cold.any():
            return []
        shares = self.__dict__.setdefault("p5_share", {d: 0.6 / len(self.p5_devs) for d in self.p5_devs})
        cnt = np.bincount(idx_h[cold], minlength=self.ref.n_exp)
        order = np.argsort(-cnt, kind="stable")
        order = order[cnt[order] > 0]
        total, out, i = cnt.sum(), [], 0
        for d in self.p5_devs:
            want, got, sel = shares[d] * total, 0, []
            while i < len(order) and got < want:
                sel.append(order[i])
                got += cnt[order[i]]
                i += 1
            if sel:
                on = np.zeros(self.ref.n_exp, bool)
                on[sel] = True
                out.append((d, on[idx_h] & cold, np.asarray(sel)))
        return out

    def _p5_tune(self, n_cpu, t_cpu, cards):
        """the shares for the next call: picks a second of each worker (the CPU and each card), so all finish
        together"""
        if not (n_cpu and t_cpu > 0):
            return
        rates = {"cpu": n_cpu / t_cpu}
        for d, n_, t_ in cards:
            if n_ and t_ > 0:
                rates[d] = n_ / t_
        tot = sum(rates.values())
        for d in self.p5_devs:
            if d in rates:
                self.p5_share[d] = min(0.9, max(0.02, 0.5 * self.p5_share[d] + 0.5 * rates[d] / tot))

    def _p5_run(self, l, xh, idx_h, side, res):
        """on the helper card: upload the experts' weights and the inputs, gate / up, SiLU x up, down; res["rows"]
        [picks, K] in res["picks"] order (flat t * n + slot), on the host"""
        import time
        try:
            t0 = time.time()
            m = self.ref
            dv, mask, sel = side
            T, n = idx_h.shape
            K = H
            p = "blk.%d.ffn_%s_exps.weight"
            tg, tu, td = (self.cpu.tensors[p % (l, k)] for k in ("gate", "up", "down"))
            Fd = tg[1][1]
            gty, dty = tg[2], td[2]
            gb, db = Q.nbytes(gty, K) * Fd, Q.nbytes(dty, Fd) * K
            flat = np.flatnonzero(mask.reshape(-1))
            e_of = idx_h.reshape(-1)[flat]
            emap = np.full(m.n_exp, -1, np.int64)
            emap[sel] = np.arange(len(sel))
            r = emap[e_of]
            perm = np.argsort(r, kind="stable")
            picks = flat[perm]                                   # grouped by expert in sel order
            ptok = (picks // n).astype(np.int32)
            cnt = np.bincount(r, minlength=len(sel))
            pstart = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int32)
            L = lib()
            with torch.cuda.device(dv):
                st_ = self.__dict__.setdefault("_p5_streams", {}).get(dv)
                if st_ is None:
                    st_ = self._p5_streams[dv] = torch.cuda.Stream(dv)
                with torch.cuda.stream(st_):
                    need = len(sel) * (2 * gb + db)
                    buf = self.__dict__.setdefault("_p5_bufs", {}).get(dv)
                    if buf is None or buf.numel() < need:
                        buf = self._p5_bufs[dv] = torch.empty(need, dtype=torch.uint8, device=dv)
                    L.make_current(dv.index)          # (this thread's driver calls: the card's context)
                    cu = L.cu
                    s_ = ctypes.c_void_p(st_.cuda_stream)
                    mats = np.empty(3 * len(sel), np.int64)
                    base = buf.data_ptr()
                    for i, e in enumerate(sel):
                        e = int(e)
                        a = base + i * (2 * gb + db)
                        for j, (src, nb, off) in enumerate(((tg[0], gb, e * gb), (tu[0], gb, e * gb),
                                                             (td[0], db, e * db))):
                            dst = a + (0 if j == 0 else gb if j == 1 else 2 * gb)
                            L._chk(cu.cuMemcpyHtoDAsync_v2(ctypes.c_uint64(dst), ctypes.c_void_p(src + off),
                                                           ctypes.c_size_t(nb), s_), "P5 expert upload")
                        mats[3 * i], mats[3 * i + 1], mats[3 * i + 2] = a, a + gb, a + 2 * gb
                    mats_d, pstart_d, ptok_d = (torch.from_numpy(v).to(dv, non_blocking=False)
                                                for v in (mats, pstart, ptok))
                    npair = len(picks)
                    pid = torch.arange(npair, dtype=torch.int32, device=dv)
                    zero = torch.zeros(npair, dtype=torch.int32, device=dv)
                    x = torch.from_numpy(xh).to(dv)
                    xq = torch.empty((T, K), dtype=torch.int8, device=dv)
                    xs = torch.empty((T, K // 256), dtype=torch.float32, device=dv)
                    d_ = dv.index
                    st = st_.cuda_stream
                    L.quant256(d_, st, _p(x), T * K, _p(xq), _p(xs))
                    gg = torch.empty((npair, Fd), dtype=torch.float32, device=dv)
                    uu = torch.empty((npair, Fd), dtype=torch.float32, device=dv)
                    L.xmm_mxf(d_, st, gty, K, Fd, 256, len(sel), _p(mats_d), 0, _p(pstart_d), _p(ptok_d), _p(zero), 1,
                              0, _p(xq), _p(xs), _p(gg), Fd)
                    L.xmm_mxf(d_, st, gty, K, Fd, 256, len(sel), _p(mats_d), 1, _p(pstart_d), _p(ptok_d), _p(zero), 1,
                              0, _p(xq), _p(xs), _p(uu), Fd)
                    h = torch.empty((npair, Fd), dtype=torch.float32, device=dv)
                    L.silu_mul(d_, st, _p(gg), _p(uu), _p(h), npair * Fd)
                    del gg, uu
                    hq = torch.empty((npair, Fd), dtype=torch.int8, device=dv)
                    hd = torch.empty((npair, Fd // L.DN), dtype=torch.float32, device=dv)
                    L.quant_dn(d_, st, _p(h), npair * Fd, _p(hq), _p(hd))
                    rows = torch.empty((npair, K), dtype=torch.float32, device=dv)
                    # the down rows by pair: ptok = the pair's own number, one slot
                    L.xmm_mxf(d_, st, dty, Fd, K, L.DN, len(sel), _p(mats_d), 2, _p(pstart_d), _p(pid), _p(zero), 1, 1,
                              _p(hq), _p(hd), _p(rows), K)
                    res["rows"] = rows.to("cpu")
                    st_.synchronize()
            res["picks"] = picks.astype(np.int64)
            res["t"] = time.time() - t0
        except Exception as e:                               # noqa: BLE001 (raised in finish())
            res["err"] = e

    def _experts_dev(self, l, x, idx, top, K, Fd):
        """P4 (KINDI_PF_MOE=1, sm_80+, every expert of the layer on the card): the routed pairs grouped on the card
        (pf_core.moe_sort), then the tiled int8 expert GEMMs (k_xtile_*) over a tile list padded to its bound, so no
        host round trip and no host-made descriptors. The same rows as the host-grouped path: each pair's value is
        made from its own input with the same integer sums and float steps. None when a kernel does not take this
        layer (the caller falls back)."""
        from kindi import pf_core
        m, L = self.ref, lib()
        dv = x.device
        # AMD RDNA3 / RDNA4 (wm): k_xmm_wt (the tiled WMMA expert GEMM) over the device tile list; NVIDIA sm_80+: k_xtile_*. (The
        # compute capability alone is not the test: ROCm reports the gfx number there, and k_xtile_* are empty on AMD)
        wm = _qxg.wmma(dv)
        if not getattr(self, "tcx", False) or not (wm or (_qxg.tensor_cores(dv) and L.XTILE)):
            return None
        gty = m.w.t["blk.%d.ffn_gate_exps.weight" % l][3]
        dty = m.w.t["blk.%d.ffn_down_exps.weight" % l][3]
        if L.DN not in (64, 256) or not (wm or (L.xtile_ok(gty, K, Fd) and L.xtile_ok(dty, Fd, K))):
            return None
        T, n = idx.shape
        cache = self.__dict__.setdefault("_pf_mats", {})
        buf = self.hot[l]
        key = (l, buf.data_ptr())
        if key not in cache:
            gb = self._nbytes("blk.%d.ffn_gate_exps.weight" % l) // m.n_exp
            base, rowb = buf.data_ptr(), buf.shape[1]
            mats = np.empty(3 * m.n_exp, np.int64)
            for e in range(m.n_exp):
                a = base + int(self.slot[l][e]) * rowb
                mats[3 * e], mats[3 * e + 1], mats[3 * e + 2] = a, a + gb, a + 2 * gb
            cache[key] = _upload(dv, mats)[0]
        mats_d = cache[key]
        bn = L.XT_BN                                           # 64 pairs a tile (k_xtile_*, k_xmm_wt)
        fact = L.FACT and gty == 12 and dty == 12 and K % 256 == 0 and Fd % 256 == 0
        prompt_i8 = env("KINDI_QXG_PROMPT_EXPERT_INT8", "0") if fact and not wm and T >= 32 else "0"
        if prompt_i8 == "last-half":
            prompt_i8 = "both" if l >= m.L // 2 else "0"
        block = env("KINDI_QXG_PROMPT_EXPERT_INT8_AB", "256")
        fine_scale = prompt_i8 in ("up", "down", "both") and block in ("32", "64")
        up_block, down_block = (int(block),) * 2 if fine_scale else (256, L.DN)
        float_up = fact and prompt_i8 not in ("up", "both")
        float_down = fact and prompt_i8 not in ("down", "both")
        fuse_int8_activation = (fine_scale and not float_down
                                and env("KINDI_QXG_INT8_SILU_QUANT", "0") == "1")
        half_input = float_up and float_down and not wm and not (L.FRES or L.FR8 or L.FR24)
        gate_up = env("KINDI_QXG_XF_GATE_UP", "0") if half_input and T >= 32 else "0"
        compact = env("KINDI_QXG_XF_N32", "0") if half_input else "0"
        fuse_width = {"1": 32, "64": 64, "pack64": 64}.get(gate_up)
        if fact and wm and bn == 64 and "KINDI_QXG_XR_BN" not in os.environ:
            # AMD float experts: 32-pair tiles, 16 when the experts have few pairs each (512 tokens: 16 an expert on
            # average). The real routing is uneven, so 64-pair tiles are mostly padding: 780M kernel time at 2K
            # 1.74 s with 64, 1.45 with 32, 1.52 with 16; at 4K 2.92 / 2.66 / 2.94 s. The same rows, other tiles
            avg = T * n / float(m.n_exp)
            bn = 32 if avg >= 20 else 16
        elif fact and wm:
            bn = int(os.environ.get("KINDI_QXG_XR_BN", bn))
        elif fuse_width:
            bn = fuse_width
        elif compact == "compact-auto":
            bn = 16 if T * n <= 16 * m.n_exp else 32
        elif compact in ("1", "compact"):
            bn = 32
        wide_pairs = (prompt_i8 == "both" and up_block != 32 and T * n >= 96 * m.n_exp
                      and env("KINDI_QXG_PROMPT_EXPERT_INT8_TILE", "64") == "128")
        if wide_pairs:
            bn = L.XT_BN_D
            if not getattr(self, "_reported_wide_expert_pairs", False):
                self.log("resident INT8 prompt experts: %d routed pairs per tile" % bn)
                self._reported_wide_expert_pairs = True
        # AMD: the tiled WMMA expert GEMM k_xmm_wt over the device tile list (KINDI_QXG_XWT=0: k_xmm_wm over the
        # on-card pstart, one block row per expert); the same bits either way
        wt = wm and L.XWT
        xmm = L.xmm_wt if wt else L.xmm_wm if wm else L.xmm_tile
        np_ = T * n
        maxt = (np_ + bn - 1) // bn + m.n_exp
        if maxt > 65535:
            return None
        o = m.n_exp + 1 + 2 * np_
        o4 = (o + 3) // 4 * 4                                  # 16-byte aligned int4 tiles
        ib = torch.empty(o4 + 4 * maxt + 2, dtype=torch.int32, device=dv)
        pstart, ptok = ib[:m.n_exp + 1], ib[m.n_exp + 1:m.n_exp + 1 + np_]
        pslot = ib[m.n_exp + 1 + np_:o]
        tiles, info = ib[o4:o4 + 4 * maxt], ib[o4 + 4 * maxt:o4 + 4 * maxt + 2]
        xc = x.contiguous()
        d_, st = _st(xc)
        ix = idx.int().contiguous()
        pf_core.moe_sort(d_, st, ix, T, n, m.n_exp, bn, maxt, pstart, ptok, pslot, tiles, info)
        strips = None
        expert_mats = mats_d
        half_layer = env("KINDI_QXG_EXPERT_HALF_LAYER", "0")
        if half_layer in ("inline-last-half", "inline-last-three-quarters"):
            start = m.L // (2 if half_layer == "inline-last-half" else 4)
            half_layer = "inline" if l >= start else "0"
        half_layer_modes = ("1", "inline", "inline-residual", "inline-gate-up", "inline-down-only")
        precise_strips = (half_input and bn == 64 and not fuse_width and half_layer not in half_layer_modes
                          and env("KINDI_QXG_XF_EXPERT_STRIPS", "0") == "1")
        int8_strips = (prompt_i8 == "both" and up_block == 64 and not wide_pairs
                       and env("KINDI_QXG_INT8_EXPERT_STRIPS", "0") == "1")
        if T >= 4096 and (precise_strips or int8_strips):
            strip_bytes = m.n_exp * Fd * (K // 256) * 144
            reclaimable = torch.cuda.memory_reserved(dv) - torch.cuda.memory_allocated(dv)
            if torch.cuda.mem_get_info(dv)[0] + reclaimable >= strip_bytes + 4 * np_ * K:
                try:
                    strips = torch.empty(strip_bytes, dtype=torch.uint8, device=dv)
                    strip_ptrs = torch.empty_like(mats_d)
                except torch.cuda.OutOfMemoryError:
                    strips = None
                if strips is not None:
                    expert_mats = strip_ptrs
                    if not getattr(self, "_reported_expert_strips", False):
                        self.log("resident %s prompt experts: coalesced Q4_K weight strips for %d tokens (%.0f MiB)"
                                 % ("precise" if precise_strips else "INT8", T, strip_bytes / (1 << 20)))
                        self._reported_expert_strips = True
        if half_input and bn == 64 and T >= 1024 and half_layer in half_layer_modes:
            result = self._experts_half_layer(L, d_, st, xc, top, mats_d, tiles, maxt, ptok, pslot, m.n_exp, Fd,
                                              mode=half_layer)
            if result is not None:
                return result
        short_tiles = None
        up_pack = (gate_up == "up-pack" and T <= 2304 and bn == 64 and strips is None and not _qxg.is_hip())
        if (half_input and bn == 64 and not (fuse_width or up_pack) and strips is None
                and env("KINDI_QXG_XF_MIXED_TILE", "0") == "1"):
            short_tiles = torch.zeros(4 * m.n_exp, dtype=tiles.dtype, device=dv)
            L.xf_split_short_tiles(d_, st, _p(tiles), _p(short_tiles), maxt)
            if not getattr(self, "_reported_mixed_tiles", False):
                self.log("resident prompt experts: compact tiles for tails of at most 32 pairs")
                self._reported_mixed_tiles = True
        short_product = (_p(short_tiles), m.n_exp) if short_tiles is not None else None
        if float_up:
            fx = L.fpack(d_, st, _p(xc), T, K)
        else:
            xq = torch.empty((T, K), dtype=torch.int8, device=dv)
            xd = torch.empty((T, K // up_block), dtype=torch.float32, device=dv)
            L.quant_w(d_, st, _p(xc), T * K, _p(xq), _p(xd), up_block)
        if gate_up == "pack64":
            fh = L.fpack_alloc(d_, np_, Fd)
            L.xf_gate_up_pack(d_, st, K, Fd, _p(mats_d), _p(tiles), maxt, _p(ptok), fx, fh)
        elif up_pack:
            gate = torch.empty((np_, Fd), dtype=torch.float32, device=dv)
            L.ftile(d_, st, K, Fd, _p(mats_d), 0, _p(tiles), maxt, _p(ptok), _p(pslot), n, 0, fx,
                    _p(gate), Fd, bn)
            fh = L.fpack_alloc(d_, np_, Fd)
            L.xf_up_pack(d_, st, K, Fd, _p(mats_d), _p(tiles), maxt, _p(ptok), fx, gate, fh)
            del gate
            if not getattr(self, "_reported_up_pack", False):
                self.log("resident prompt experts: up projection writes the packed down activation for %d tokens" % T)
                self._reported_up_pack = True
        elif fuse_width:
            h = torch.empty((np_, Fd), dtype=torch.float32, device=dv)
            L.xf_gate_up(d_, st, K, Fd, _p(mats_d), _p(tiles), maxt, _p(ptok), fx, _p(h), bn)
        else:
            gg = torch.empty((np_, Fd), dtype=torch.float32, device=dv)
            vv = torch.empty_like(gg)
            for part, out_ in ((0, gg), (1, vv)):
                if float_up:
                    if strips is not None:
                        L.pack_q4k_strips(d_, st, _p(mats_d), _p(strips), _p(expert_mats), m.n_exp, part, K, Fd)
                    L.ftile(d_, st, K, Fd, _p(expert_mats), part, _p(tiles), maxt, _p(ptok), _p(pslot), n, 0, fx,
                            _p(out_), Fd, bn, strip_weights=strips is not None, short_tiles=short_product)
                elif wt:
                    xmm(d_, st, gty, K, Fd, 256, _p(mats_d), part, _p(tiles), maxt, _p(ptok), _p(pslot), n, 0, _p(xq),
                        _p(xd), _p(out_), Fd)
                elif wm:
                    xmm(d_, st, gty, K, Fd, 256, m.n_exp, _p(mats_d), part, _p(pstart), _p(ptok), _p(pslot), n, 0,
                        _p(xq), _p(xd), _p(out_), Fd)
                else:
                    if strips is not None:
                        L.pack_q4k_strips(d_, st, _p(mats_d), _p(strips), _p(expert_mats), m.n_exp, part, K, Fd)
                    xmm(d_, st, gty, K, Fd, up_block, _p(expert_mats), part, 0, _p(tiles), maxt, _p(ptok), _p(pslot), n, 0,
                        _p(xq), _p(xd), _p(out_), Fd, fine_scale=fine_scale, wide_pairs=wide_pairs,
                        strip_weights=strips is not None)
            if not fuse_int8_activation:
                h = torch.empty_like(gg)
                L.silu_mul(d_, st, _p(gg), _p(vv), _p(h), np_ * Fd)
                del gg, vv
        if float_up:
            del fx
        parts = torch.empty((T, n, K), dtype=torch.float32, device=dv)
        if float_down:
            if gate_up != "pack64" and not up_pack:
                fh = L.fpack(d_, st, _p(h), np_, Fd)
            if strips is not None:
                L.pack_q4k_strips(d_, st, _p(mats_d), _p(strips), _p(expert_mats), m.n_exp, 2, Fd, K)
            L.ftile(d_, st, Fd, K, _p(expert_mats), 2, _p(tiles), maxt, _p(ptok), _p(pslot), n, 1, fh,
                    _p(parts), K, bn, strip_weights=strips is not None, short_tiles=short_product)
            out = torch.empty((T, K), dtype=torch.float32, device=dv)
            L.combine(d_, st, T, n, K, _p(top.float().contiguous()), _p(parts), _p(out))
            return out, parts
        hq = torch.empty((np_, Fd), dtype=torch.int8, device=dv)
        hd = torch.empty((np_, Fd // down_block), dtype=torch.float32, device=dv)
        if fuse_int8_activation:
            L.silu_quant_w(d_, st, _p(gg), _p(vv), np_ * Fd, _p(hq), _p(hd), down_block)
            del gg, vv
        elif fine_scale:
            L.quant_w(d_, st, _p(h), np_ * Fd, _p(hq), _p(hd), down_block)
        else:
            L.quant_dn(d_, st, _p(h), np_ * Fd, _p(hq), _p(hd))
        if wt:
            xmm(d_, st, dty, Fd, K, L.DN, _p(mats_d), 2, _p(tiles), maxt, _p(ptok), _p(pslot), n, 1, _p(hq), _p(hd),
                _p(parts), K)
        elif wm:
            xmm(d_, st, dty, Fd, K, L.DN, m.n_exp, _p(mats_d), 2, _p(pstart), _p(ptok), _p(pslot), n, 1, _p(hq),
                _p(hd), _p(parts), K)
        else:
            if strips is not None:
                L.pack_q4k_strips(d_, st, _p(mats_d), _p(strips), _p(expert_mats), m.n_exp, 2, Fd, K)
            xmm(d_, st, dty, Fd, K, down_block, _p(expert_mats), 2, 0, _p(tiles), maxt, _p(ptok), _p(pslot), n, 1, _p(hq),
                _p(hd), _p(parts), K, fine_scale=fine_scale, wide_pairs=wide_pairs, strip_weights=strips is not None)
        out = torch.empty((T, K), dtype=torch.float32, device=dv)
        L.combine(d_, st, T, n, K, _p(top.float().contiguous()), _p(parts), _p(out))
        return out, parts

    def _experts_half_layer(self, kernels, dev, stream, x, top, weights, tiles, count, ptok, pslot, experts, width,
                            *, mode):
        """Try FP16 projections for a long, fully resident Q4_K expert batch."""
        tokens, hidden = x.shape
        routes = top.shape[1]
        pairs = tokens * routes
        device = x.device
        free, _ = torch.cuda.mem_get_info(device)
        idle = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        use_residual = mode == "inline-residual"
        precise_up = mode == "inline-down-only"
        precise_down = mode == "inline-gate-up"
        elements = experts * hidden * width if mode == "1" else 0
        fuse_silu = (mode == "inline" and env("KINDI_QXG_XF_HALF_REUSE_CODES", "0") == "header"
                     and env("KINDI_QXG_XF_HALF_FUSE_SILU", "0") == "1")
        activation_bytes = (6 if fuse_silu else 12) * pairs * width
        workspace = 2 * elements + activation_bytes + 4 * pairs * hidden + 6 * tokens * hidden
        if use_residual:
            workspace += 4 * pairs * width + 2 * tokens * hidden
        if precise_up:
            workspace += 3 * tokens * hidden
        if precise_down:
            workspace += 5 * pairs * width
        if free + idle < workspace + (128 << 20):
            return None
        try:
            dequant = torch.empty(elements, dtype=torch.float16, device=device) if elements else None
        except torch.cuda.OutOfMemoryError:
            return None
        if not getattr(self, "_reported_half_layer", False):
            if not elements:
                self.log("experimental prompt experts: FP16 weights expanded in the routed tile on %s%s" %
                         (device, {"inline-residual": " with activation residuals",
                                   "inline-gate-up": " for gate and up",
                                   "inline-down-only": " for down"}.get(mode, "")))
            else:
                self.log("experimental prompt experts: one FP16 projection buffer (%.0f MiB) on %s"
                         % (2 * elements / (1 << 20), device))
            self._reported_half_layer = True
        packed = _p(dequant) if dequant is not None else None
        def pack_activation(values):
            if not use_residual:
                return values.half(), None
            hi = torch.empty_like(values, dtype=torch.float16)
            lo = torch.empty_like(hi)
            kernels.xsplit_into(dev, stream, _p(values), *values.shape, _p(hi), _p(lo), 0)
            return hi, lo

        gate = torch.empty((pairs, width), dtype=torch.float32, device=device)
        value = torch.empty_like(gate, dtype=torch.float16 if fuse_silu else torch.float32)
        projections = ((0, gate), (1, value))
        if precise_up:
            inp = kernels.fpack(dev, stream, _p(x), tokens, hidden)
            inp_residual = None
            for part, target in projections:
                kernels.ftile(dev, stream, hidden, width, _p(weights), part, _p(tiles), count, _p(ptok),
                              _p(pslot), routes, 0, inp, _p(target), width)
        else:
            inp, inp_residual = pack_activation(x)
            residual_ptr = _p(inp_residual) if use_residual else None
            for part, target in projections:
                kernels.xf_half_layer(dev, stream, experts, hidden, width, _p(weights), part, _p(tiles), count,
                                      _p(ptok), _p(pslot), routes, packed, _p(inp), _p(target),
                                      gate=_p(gate) if fuse_silu and part == 1 else None,
                                      activation_residual=residual_ptr)
        del projections, target, inp, inp_residual
        down_residual = None
        if fuse_silu:
            down_input = value
            del value
        else:
            activated = torch.empty_like(gate)
            kernels.silu_mul(dev, stream, _p(gate), _p(value), _p(activated), pairs * width)
            del value
            if precise_down:
                down_input = kernels.fpack(dev, stream, _p(activated), pairs, width)
            else:
                down_input, down_residual = pack_activation(activated)
            del activated
        del gate
        parts = torch.empty((tokens, routes, hidden), dtype=torch.float32, device=device)
        if precise_down:
            kernels.ftile(dev, stream, width, hidden, _p(weights), 2, _p(tiles), count, _p(ptok),
                          _p(pslot), routes, 1, down_input, _p(parts), hidden)
        else:
            kernels.xf_half_layer(dev, stream, experts, width, hidden, _p(weights), 2, _p(tiles), count, _p(ptok),
                                  _p(pslot), routes, packed, _p(down_input), _p(parts),
                                  activation_residual=_p(down_residual) if use_residual else None)
        out = torch.empty((tokens, hidden), dtype=torch.float32, device=device)
        kernels.combine(dev, stream, tokens, routes, hidden, _p(top.float().contiguous()), _p(parts), _p(out))
        return out, parts


    def moe(self, l, x):
        m = self.ref
        p = "blk.%d." % l
        probs = torch.softmax(self.mv(p + "ffn_gate_inp.weight", x), dim=-1)
        top, idx = probs.topk(m.n_used, dim=-1)
        top = top / top.sum(-1, keepdim=True)
        out, _ = self.experts(l, x, idx, top)
        sh = self.mv(p + "ffn_down_shexp.weight",
                     F.silu(self.mv(p + "ffn_gate_shexp.weight", x)) * self.mv(p + "ffn_up_shexp.weight", x))
        sg = torch.sigmoid(x @ self.vec[p + "ffn_gate_inp_shexp.weight"])
        return out + sg[:, None] * sh

    # ---------------------------------------------------------------- forward
    def layer(self, l, h, ids, st=None):
        """one layer on its card: h [T, 4 x 2560] (moved to the card) -> h after the layer"""
        m = self.ref
        dv = self.devices[self.dev_of[l]]
        h = h.to(dv)
        with torch.cuda.device(dv):
            if l in m.ple_layers:
                h = h + self.ple(l, h, ids, st)
            x, hin, wr = self.mixer(h, "blk.%d.hc_attn" % l)
            y = self.attn(l, x, st) if (l + 1) % m.interval == 0 else self.gdn(l, x, st)
            h = self.write(hin, y, wr)
            x, hin, wr = self.mixer(h, "blk.%d.hc_ffn" % l)
            return self.write(hin, self.moe(l, x), wr)

    def head(self, h, last_n=None):
        dv = self.devices[-1]
        h = h.to(dv)
        with torch.cuda.device(dv):
            x = self.mixer(h, "output_hc", inject=False)
            if last_n:
                x = x[-last_n:]
            return self.mv("output.weight", x)

    def emb_rows(self, ids, dv, name="token_embd.weight", min_rows=32):
        """rows ids [n] of an embedding table as fp32 on card dv. A prompt's rows (n >= 32) are gathered raw on the
        host and decoded on the card (KINDI_QXG_EMB_GPU, 1): the host decode took 1.0 s per 4,096 tokens of the
        token table on the 3060 host, paid by the prompt and again by the drafter's head rows (B53-B54), and the
        per-layer table's rows (about 17 a token) the same way. Fewer rows: the host decode."""
        m = self.ref
        if len(ids) < min_rows or os.environ.get("KINDI_QXG_EMB_GPU", "1") != "1":
            return m.w.rows(name, list(ids)).to(dv)
        mm, base, ne, ty = m.w.t[name]
        rb = Q.nbytes(ty, ne[0])
        tab = np.frombuffer(mm, np.uint8, rb * ne[1], base).reshape(ne[1], rb)
        index = np.asarray(ids, np.int64)
        pinned = None
        # Gather straight into the CUDA pinned allocator. Its storage stays alive
        # until the asynchronous copy completes on the current stream.
        if (index.ndim == 1 and 32 <= len(index) <= (32 * 1024 * 1024) // rb
                and env("KINDI_QXG_EMB_PIN", "0") == "1" and cuda_sm(dv)
                and index.min() >= 0 and index.max() < len(tab)):
            try:
                pinned = torch.empty((len(index), rb), dtype=torch.uint8, pin_memory=True)
            except RuntimeError:
                pass
        if pinned is None:
            raw = torch.from_numpy(tab[index]).to(dv)
        else:
            # NumPy's default bounds mode uses a temporary even with an output
            # array. The checked indices above make clip mode an exact gather.
            np.take(tab, index, axis=0, out=pinned.numpy(), mode="clip")
            raw = pinned.to(dv, non_blocking=True)
        out = torch.empty((len(ids), ne[0]), dtype=torch.float32, device=dv)
        d_, st = _st(out)
        lib().deq(d_, st, ty, _p(raw), len(ids), ne[0], rb, _p(out))
        return out

    def ext_off(self, keep_windows=None):
        """the elastic tails' memory back to the driver (a long prompt read is next), and the drafter's window
        buffers and graphs with it (KINDI_QXG_WIN_FREE, 1): the plan gives the layer-major prompt and the drafter's
        windows the same reserve, so they must not be held at once (B51, 3060: the second drafted long prompt read
        with the windows still allocated, 4K 360 / 16K 319 against 400 / 351 plain, peak 11.54 GB). Staged short
        reads can keep warm graphs when there is enough room. Freed windows are captured before the next decode."""
        dec = getattr(self, "_dec", None)
        for cc in set(self.cache_of.values()):
            cc.ext_off(dec)
        if keep_windows is None:
            keep_windows = os.environ.get("KINDI_QXG_WIN_FREE", "1") != "1"
        if dec is not None and not keep_windows:
            dec.free_windows()

    def logits(self, ids, last_n=None, state=None, tap=None, draft_prefill_retry=False, *, _emit_head=True,
               _draft_prefix=None, _prompt_checkpoints=()):
        m = self.ref
        ids = list(ids)
        if len(ids) > int(os.environ.get("KINDI_QXG_EXT_PROMPT", "256")):
            keep_windows = False if draft_prefill_retry else None
            if (not draft_prefill_retry and tap is not None and state is not None and state["pos"] + len(ids) <= 4096
                    and env("KINDI_MTP_STAGE_PROMPT") == "1" and "KINDI_QXG_WIN_FREE" not in os.environ
                    and getattr(getattr(self, "_dec", None), "_wins", None)):
                dv = self.devices[0]
                free, _ = torch.cuda.mem_get_info(dv)
                keep_windows = free + torch.cuda.memory_reserved(dv) - torch.cuda.memory_allocated(dv) >= (2 << 30)
            self.ext_off(keep_windows)
        st = state
        pc = getattr(self, "prompt_chunk", 0)
        if st is not None and pc and len(ids) > pc and last_n and last_n <= pc and getattr(self, "layer_major", False) \
                and len(self.devices) == 1 and len(ids) <= getattr(self, "lm_cap", 1 << 30):
            if getattr(self, "profile", False):
                _PROFILE.update((PROFILE_DRAFT if tap is not None else PROFILE_PLAIN)[
                    int(st["pos"] + len(ids) > PROFILE_LONG)])
            try:
                return self._logits_lm(ids, last_n, st, pc, tap, draft_prefill_retry, _draft_prefix, _prompt_checkpoints)
            finally:
                if getattr(self, "profile", False):
                    _PROFILE.clear()
                    _PROFILE.update(PROFILE_BASE)
                self._dq = None
                self._prefetched = None
                self._prefetch_bank = None
                self._prefetch_reusable = None
        if st is not None and tap is None and pc and len(ids) > pc and last_n and last_n <= pc:
            # a long prompt in the engine's chunks (the memory plan reserves one chunk's buffers), whatever the caller
            # passes; the state carries over, the last chunk's rows are returned
            for i in range(0, len(ids), pc):
                part = ids[i:i + pc]
                out = self.logits(part, last_n=min(last_n, len(part)), state=st,
                                  _emit_head=_emit_head and i + pc >= len(ids))
            return out
        with torch.no_grad():
            # the hc copies of the row are made on the card (1 / hc of the bytes cross the link)
            h = self.emb_rows(ids, self.devices[0]).repeat(1, m.hc)
            for l in range(self.L):
                if tap is not None:
                    tap(l, h)
                h = self.layer(l, h, ids, st)
            if tap is not None:
                tap(self.L, h)
            out = self.head(h, last_n) if _emit_head else None
        if st is not None:
            st["pos"] += len(ids)
            ctx = m.ple_n - 1
            prev = list(st["ids"]) if st["ids"] is not None else [m.ple_eos] * ctx
            st["ids"] = np.asarray((prev + ids)[-ctx:], np.int64)
        return out

    def _logits_lm(self, ids, last_n, st, pc, tap=None, draft_prefill_retry=False, draft_prefix=None,
                   prompt_checkpoints=()):
        """the prompt layer by layer (KINDI_QXG_LAYER_MAJOR, phase G): for each layer every chunk of pc tokens runs its
        mixers, attention or Gated DeltaNet, router and shared expert exactly as logits() would chunk by chunk (the
        same shapes, the state as it would be at that chunk), then the routed experts of up to KINDI_QXG_LM_TOK
        tokens go in one call (each expert streamed and decoded once for them, not once per chunk; a pick's row
        does not depend on its batch), then each chunk's combine and write. So the logits have the chunked path's
        bits. tap(l, h) sees each chunk's rows (as the chunked path's calls would)."""
        m = self.ref
        dv = self.devices[0]
        ctx = m.ple_n - 1
        chunks, pos, prev = [], st["pos"], list(st["ids"]) if st["ids"] is not None else None
        checkpoints = {state["pos"]: state for state in prompt_checkpoints}
        if prompt_checkpoints and not getattr(self, "_reported_prompt_checkpoints", False):
            self.log("layer-major prompt: capturing %d checkpoints during prefill" % len(checkpoints))
            self._reported_prompt_checkpoints = True
        if draft_prefix is not None:
            checkpoints[draft_prefix["pos"]] = draft_prefix
        starts = list(range(0, len(ids), pc))
        nominal_chunks = len(starts)
        last_chunk = starts[-1]
        starts.extend(sorted(prefix - pos for prefix in checkpoints if last_chunk < prefix - pos < len(ids)))
        split_tail = len(starts) > nominal_chunks
        for i, end in zip(starts, starts[1:] + [len(ids)]):
            c = ids[i:end]
            chunks.append((c, pos, None if prev is None else np.asarray(prev, np.int64)))
            if pos in checkpoints:
                checkpoints[pos]["ids"] = chunks[-1][2]
            pos += len(c)
            prev = ((prev if prev is not None else [m.ple_eos] * ctx) + c)[-ctx:]
        # a drafted read (tap: the drafter's head rows) holds the drafter's head and its buffers beside layer-major's,
        # so its expert batch is smaller (KINDI_QXG_LM_TOK_DRAFT, 3072): B66 (3060) drafted 16K read peaked at 11.20
        # GB with 4096 against the 11.07 cap (B67: 2048 gave 10.60 GB, reads 433 / 389). A pick's row does not depend
        # on its batch: the same bits. Plain reads keep KINDI_QXG_LM_TOK (4096).
        key = "KINDI_QXG_LM_TOK_DRAFT" if tap is not None else "KINDI_QXG_LM_TOK"
        flash_checkpoint = (tap is not None and getattr(self, "flash_stream", False) and st["pos"] == 0
                            and len(ids) == PROFILE_LONG and env("KINDI_MTP_STAGE_PROMPT") == "1"
                            and key not in os.environ and not draft_prefill_retry)
        lm_tok = PROFILE_LONG if flash_checkpoint else int(env(key, "3072" if tap is not None else "4096"))
        if draft_prefill_retry:
            lm_tok = min(lm_tok, 3072)
        batch_budget = max(pc, lm_tok)
        lm_tok = max(pc, lm_tok // pc * pc)
        if flash_checkpoint or (key not in os.environ and key in _PROFILE and not draft_prefill_retry):
            # the profile's batch, no larger than this prompt's chunks (S1, 0.9: a 4,601-token read in one batch
            # streams each expert once, not twice: 77.8 -> 46.4 GB, 500 -> 760 tok/s on the 3060), then fitted to the
            # card's free memory
            lm_tok = min(lm_tok, nominal_chunks * pc)
            lm_tok = self._lm_fit(lm_tok, pc, min(lm_tok, 3072 if tap is not None else 4096))
            batch_budget = min(batch_budget, lm_tok)
        if flash_checkpoint and lm_tok >= len(ids) and not getattr(self, "_reported_flash_checkpoint", False):
            self.log("Flash-Next: one expert batch for the %d-token draft checkpoint" % len(ids))
            self._reported_flash_checkpoint = True
        per = max(1, lm_tok // pc)                       # chunks per experts call
        batches = [(start, min(start + per, nominal_chunks)) for start in range(0, nominal_chunks, per)]
        if split_tail:
            # The two pieces of the last attention chunk share its original routed expert batch.
            batches[-1] = (batches[-1][0], len(chunks))
        if (len(batches) > 1 and batches[-1][1] - batches[-1][0] == 1 and not draft_prefill_retry
                and per * pc + len(chunks[-1][0]) <= batch_budget
                and env("KINDI_QXG_LM_ACTUAL_TAIL", "0") == "1"):
            # The final short attention chunk fits in the preceding expert batch.
            batches[-2:] = [(batches[-2][0], len(chunks))]
            if not getattr(self, "_reported_lm_actual_tail", False):
                self.log("layer-major prompt: combined the %d-token tail with its preceding expert batch"
                         % len(chunks[-1][0]))
                self._reported_lm_actual_tail = True
        with torch.no_grad(), torch.cuda.device(dv), ExitStack() as jobs:
            hs = [self.emb_rows(c, dv).repeat(1, m.hc) for c, _, _ in chunks]
            ple_future = ple_inputs = None
            last_ple = -1
            if m.ple_layers and cuda_sm(dv) and env("KINDI_QXG_LM_PLE_STAGE", "0") == "1":
                # Token history determines the table rows independently of the preceding layers.
                width = m.w.t["per_layer_token_embd.weight"][2][0]
                size = 4 * len(ids) * (m.ple_n - 1) * m.ple_heads * width
                free, _ = torch.cuda.mem_get_info(dv)
                if size <= (256 << 20) and free >= size + (1 << 30):
                    ple_stream = torch.cuda.Stream(device=dv)
                    pool = jobs.enter_context(ThreadPoolExecutor(max_workers=1))
                    ple_future = pool.submit(self._stage_ple_chunks, chunks, dv, ple_stream)
                    last_ple = max(m.ple_layers)
            reuse = env("KINDI_QXG_DEQ_REUSE", "auto")
            prefetch = 0 if draft_prefill_retry else max(0, int(env("KINDI_QXG_PREFETCH_PREFIX", "0")))
            min_stage = 4096
            if tap is not None and env("KINDI_MTP_STAGE_PROMPT") == "1":
                min_stage = max(1024, min(4096, lm_tok))
            route_slice = int(env("KINDI_QXG_PREFETCH_SLICE", "0"))
            slice_chunks = min(per, max(1, route_slice // pc)) if prefetch and route_slice > 0 else per
            for l in range(self.L):
                if ple_future is not None and l in m.ple_layers:
                    try:
                        ple_inputs = ple_future.result()
                    except torch.cuda.OutOfMemoryError:
                        pass  # The original per-chunk gather requires less device memory.
                    else:
                        main_stream = torch.cuda.current_stream(dv)
                        main_stream.wait_stream(ple_stream)
                        for rows in ple_inputs:
                            rows.record_stream(main_stream)
                        if not getattr(self, "_reported_lm_ple_stage", False):
                            self.log("layer-major prompt: staged %.1f MiB of decoded PLE rows" % (size / (1 << 20)))
                            self._reported_lm_ple_stage = True
                    ple_future = None
                p = "blk.%d." % l
                # KINDI_QXG_DEQ_REUSE (auto: when the card has the room): the layer's dense matrices dequantized once
                # for all its chunks, not once per chunk
                self._dq = None
                if len(chunks) > 1 and reuse != "0":
                    need = sum(r * c for n, (_, _, r, c) in self.mat.items() if n.startswith(p)
                               and r * c <= GEMM_MAX_VALUES) * (2 if PGEMM == "fp16" else 4)
                    if reuse == "1" or torch.cuda.mem_get_info(dv)[0] >= need + (1 << 30):
                        self._dq = {}
                for b0, b1 in batches:
                    if prefetch:
                        tokens = sum(len(c) for c, _, _ in chunks[b0:b1])
                        if tokens >= min_stage:
                            self._prefetch_expert_prefix(l, tokens, prefetch)
                    part = []
                    # KINDI_QXG_LM_OVERLAP=G (G chunks a CPU call; 0 off): while the CPU runs the routed experts of
                    # the last G chunks, the card does the next chunks' mixers, attention / GDN, router and shared
                    # expert. A pick's row does not depend on its batch and each chunk's write is the same, so the
                    # logits keep their bits. 1.0 K1 (Ornith on a K1200, 6 cores): the read alternated card and CPU.
                    ov = int(env("KINDI_QXG_LM_OVERLAP", "0") or 0) if tap is None and self._stream_ok(l, pc) is None \
                        else 0
                    pend = None

                    def _drain(pnd):
                        fin, work = pnd
                        out, _ = fin()
                        a = 0
                        for ci_, x_, idx_, top_, sh_, sg_, hin_, wr_ in work:
                            T_ = x_.shape[0]
                            hs[ci_] = self.write_moe(hin_, out[a:a + T_], sh_, sg_, wr_)
                            a += T_
                    for ci in range(b0, b1):
                        c, p0, ctx_ids = chunks[ci]
                        st["pos"], st["ids"] = p0, ctx_ids
                        h = hs[ci]
                        if tap is not None:
                            tap(l, h)
                        if l in m.ple_layers:
                            h = h + self.ple(l, h, c, st, emb=None if ple_inputs is None else ple_inputs[ci])
                        x, hin, wr = self.mixer(h, "blk.%d.hc_attn" % l)
                        y = self.attn(l, x, st) if (l + 1) % m.interval == 0 else self.gdn(l, x, st)
                        checkpoint = checkpoints.get(p0 + len(c))
                        if checkpoint is not None:
                            # The next chunk updates the recurrent state in place. Attention rows are append-only.
                            for name in ("S", "conv", "ple"):
                                if l in st[name]:
                                    checkpoint[name][l] = st[name][l].clone()
                        h = self.write(hin, y, wr)
                        x, hin, wr = self.mixer(h, "blk.%d.hc_ffn" % l)
                        probs = torch.softmax(self.mv(p + "ffn_gate_inp.weight", x), dim=-1)
                        top, idx = probs.topk(m.n_used, dim=-1)
                        top = top / top.sum(-1, keepdim=True)
                        sh = self.mv(p + "ffn_down_shexp.weight", F.silu(self.mv(p + "ffn_gate_shexp.weight", x)) *
                                     self.mv(p + "ffn_up_shexp.weight", x))
                        sg = x @ self.vec[p + "ffn_gate_inp_shexp.weight"]        # (the logit: write_moe)
                        part.append((ci, x, idx, top, sh, sg, hin, wr))
                        if ov and (len(part) == ov or ci == b1 - 1):
                            work = part
                            part = []
                            if pend is not None:         # one CPU call at a time: the last one ends first
                                _drain(pend)
                            fin = self.experts(l, torch.cat([q[1] for q in work]), torch.cat([q[2] for q in work]),
                                               torch.cat([q[3] for q in work]), defer=True)
                            pend = (fin, work)
                    if pend is not None:
                        _drain(pend)
                        pend = None
                    if b1 == len(chunks):
                        self._dq = None
                    step = slice_chunks if route_slice > 0 and getattr(self, "_prefetched", None) is not None else b1 - b0
                    routing = torch.cat([q[2] for q in part]).int().cpu().numpy() if step < len(part) else None
                    for group in range(0, len(part), step):
                        work = part[group:group + step]
                        idx = torch.cat([q[2] for q in work])
                        # Only the last two chunks can be short. Their group can start at the split tail.
                        offset = sum(q[2].shape[0] for q in part[:group]) if routing is not None else 0
                        picks = None if routing is None else routing[offset:offset + idx.shape[0]]
                        route_args = {"idx_h": picks} if picks is not None else {}
                        out, _ = self.experts(l, torch.cat([q[1] for q in work]), idx,
                                              torch.cat([q[3] for q in work]), **route_args)
                        a = 0
                        for ci, x, idx, top, sh, sg, hin, wr in work:
                            T = x.shape[0]
                            hs[ci] = self.write_moe(hin, out[a:a + T], sh, sg, wr)
                            a += T
                        del out, _, work
                    del part
                    self._prefetched = None
                if l == last_ple:
                    ple_inputs = None
            self._dq = None
            if tap is not None:
                for h in hs:
                    tap(self.L, h)
            out = self.head(hs[-1], last_n)
        st["pos"] = pos
        st["ids"] = np.asarray(prev[-ctx:], np.int64)
        for prefix, checkpoint in checkpoints.items():
            for name in ("k", "v", "ik"):
                checkpoint[name] = {l: rows[:prefix] for l, rows in st[name].items()}
        return out

    new_state = staticmethod(R.Model.new_state)

    def mtp_logits(self, hc, ids, state=None):
        """the MTP head on the last card (as kindi.qwen4exp_ref.Model.mtp_logits): hc [T, 4 x 2560] the streams after
        the last layer at positions p (or the head's own streams), ids [T] the tokens at p + 1 -> (draft logits
        [T, vocab], the head's streams). state: the head's own new_state() (its attention cache; "pos" is the
        position of the first row)."""
        m = self.ref
        L, dv = self.L, self.devices[-1]
        T = hc.shape[0]
        with torch.no_grad(), torch.cuda.device(dv):
            hc = hc.to(dv)
            e = rms(m.w.rows("token_embd.weight", list(ids)).to(dv), self.vec["mtp.norm_emb.weight"], m.eps)
            e = self.mv("mtp.fc_emb.weight", e)
            hn = rms(hc, self.vec["mtp.norm_hid.weight"], m.eps).view(T * m.hc, H)
            h = (self.mv("mtp.fc_hid.weight", hn).view(T, m.hc, H) + e[:, None, :]).reshape(T, m.hc * H)
            x, hin, wr = self.mixer(h, "blk.%d.hc_attn" % L)
            h = R.Model.write(hin, self.attn(L, x, state), wr)
            x, hin, wr = self.mixer(h, "blk.%d.hc_ffn" % L)
            h = R.Model.write(hin, self.moe(L, x), wr)
            out = self.mv("output.weight", self.mixer(h, "mtp.output_hc", inject=False))
        if state is not None:
            state["pos"] += T
        return out, h

    def mtp_kv(self, hc, ids, state, chunk=512):
        """the head's attention cache rows for prompt positions (streams hc [T, 4H] at p, the tokens at p + 1): only
        the fusion, the attention mixer and the K / V / indexer-key projections run, not the head's experts or its
        output head (a prompt row is never drafted from). Chunked, so long prompts fit."""
        m = self.ref
        L, dv = self.L, self.devices[-1]
        p = "blk.%d." % L
        nkv, hd = m.nkv, m.hd
        with torch.no_grad(), torch.cuda.device(dv):
            for a in range(0, hc.shape[0], chunk):
                h_, ids_ = hc[a:a + chunk].to(dv), list(ids[a:a + chunk])
                T = h_.shape[0]
                e = rms(self.emb_rows(ids_, dv), self.vec["mtp.norm_emb.weight"], m.eps)
                e = self.mv("mtp.fc_emb.weight", e)
                hn = rms(h_, self.vec["mtp.norm_hid.weight"], m.eps).view(T * m.hc, H)
                h = (self.mv("mtp.fc_hid.weight", hn).view(T, m.hc, H) + e[:, None, :]).reshape(T, m.hc * H)
                x, _, _ = self.mixer(h, "blk.%d.hc_attn" % L)
                p0 = state["pos"]
                k = rms(self.mv(p + "attn_k.weight", x).view(T, nkv, hd), self.vec[p + "attn_k_norm.weight"], m.eps)
                v = self.mv(p + "attn_v.weight", x).view(T, nkv, hd)
                k = self._rope(k, torch.arange(p0, p0 + T, device=dv))
                kr = self.mv(p + "indexer.k_proj.weight", x) if p + "indexer.k_proj.weight" in self.mat else None
                for d, t_ in (("k", k), ("v", v), ("ik", kr)):
                    if t_ is None:
                        continue
                    state[d][L] = torch.cat([state[d][L], t_]) if L in state[d] else t_
                state["pos"] += T

    def generate_drafted(self, ids, n, k=3):
        """greedy with MTP drafts checked in multi-token windows (kindi.qwen4exp_mtp.GraphDrafter); the same tokens
        as generate(). Needs the head and the mailbox pass (KINDI_QXG_PASS=1)."""
        from kindi.qwen4exp_mtp import GraphDrafter
        return GraphDrafter(self, k=k).generate(ids, n)

    def generate(self, ids, n, on_token=None, graphs=None):
        """greedy: the prompt (prefill path), then n - 1 one-token steps (the CUDA-graph decode path unless
        graphs=False or KINDI_QXG_GRAPH=0)"""
        import time
        if graphs is None:
            graphs = os.environ.get("KINDI_QXG_GRAPH", "1") != "0"
        st = self.new_state()
        t0 = time.time()
        nxt = int(self.logits(ids, last_n=1, state=st)[-1].argmax())
        torch.cuda.synchronize()
        t_prompt = time.time() - t0
        if graphs:
            dec = self.decoder()
            dec.load(st)
        out, times = [nxt], []
        for _ in range(n - 1):
            t1 = time.time()
            if graphs:
                nxt = int(dec.step(nxt).argmax())
            else:
                nxt = int(self.logits([nxt], last_n=1, state=st)[-1].argmax())
            times.append(time.time() - t1)
            out.append(nxt)
            if on_token:
                on_token(nxt, times[-1])
        return out, t_prompt, times

    def stats(self):
        """a stable summary for a server's /health (cumulative since load; nothing is reset): hot experts per card,
        the MTP head, the decode steps' tokens, ms a token, CPU-expert ms a token and the card's share of the
        picks, the PCIe share's counters when on"""
        by = {str(dv): int(sum(self.hot_count[l] for l in range(self.L) if self.devices[self.dev_of[l]] == dv))
              for dv in self.devices}
        out = {"hot_experts": sum(by.values()), "hot_experts_by_card": by,
               "mtp": bool(self.mtp), "lmax": int(os.environ.get("KINDI_QXG_LMAX", "8192"))}
        dec = getattr(self, "_dec", None)
        t = getattr(dec, "totals", None) if dec is not None else None
        if t and t["tokens"]:
            out.update(decode_steps=t["steps"], decode_tokens=t["tokens"],
                       ms_per_token=round(1e3 * t["wall_s"] / t["tokens"], 2),
                       cpu_ms_per_token=round(1e3 * t["cpu_s"] / t["tokens"], 2),
                       card_hit=round(t["card_picks"] / max(1, t["picks"]), 4))
        if dec is not None and getattr(dec, "fetch", None) is not None:
            out["fetch_on"] = True
        return out

    def decoder(self, lmax=None):
        if getattr(self, "_dec", None) is None:
            self._dec = GraphDecoder(self, lmax or int(os.environ.get("KINDI_QXG_LMAX", "8192")))
        return self._dec


class GraphDecoder(object):
    """One-token decode with CUDA graphs. Each layer is two graphs over static buffers: "pre" (mixers, attention or
    Gated DeltaNet, the router, the card's hot experts and the shared expert; the picks and the expert input are
    copied to pinned host memory) and "post" (the CPU's value rows in, the combine, the residual write). Between
    them the host waits for the picks only if some expert of this token is not on the card; with every expert on
    the cards a layer needs no host step at all. The head is a third graph.

    The state of the prefill (kindi.qwen4exp_ref new_state() dict) is copied into the static buffers by load():
    the attention K/V go into caches of lmax positions (scored with a mask up to the position), the conv and
    delta-rule states into fixed buffers that the graphs update in place."""

    def __init__(self, gm, lmax):
        self.g, self.m, self.lmax = gm, gm.ref, lmax
        m = self.m
        self.K, self.nsel = H, m.n_used
        self.pos = {dv: torch.zeros((), dtype=torch.long, device=dv) for dv in gm.devices}
        self.hin, self.hout = {}, {}
        self.S, self.conv, self.kc, self.vc, self.plec, self.rk, self.bk = {}, {}, {}, {}, {}, {}, {}
        self.idx, self.top, self.x2, self.hin2, self.wr2, self.sh, self.hotp, self.coldp = ({} for _ in range(8))
        self.idx_h, self.x_h, self.cold_h, self.slotmap = {}, {}, {}, {}
        self._xb = {}                          # layer -> the expert pass's buffers (the PCIe share's own pass)
        self.ev = {}
        self.sdot = {}
        self._gsus = {}
        self.ple_emb = None
        self.graphs = None
        # the fused one-token kernels of qx_gpu.cu for the steps between the matrix products (KINDI_QXG_FUSED=0:
        # the PyTorch steps, as before; both are checked against the plain decode)
        self.fused = os.environ.get("KINDI_QXG_FUSED", "1") != "0"
        # KINDI_QXG_COLDSUM=1: the CPU sends the sum of its slots (one row) instead of one row per slot; for cards
        # behind narrow links. The decode bits then depend on the placement (off: they do not).
        self.coldsum = os.environ.get("KINDI_QXG_COLDSUM", "0") == "1"
        # KINDI_QXG_PASS=1: the whole pass (48 layers and the head) is one CUDA graph; each layer's CPU experts go
        # through a mailbox in mapped host memory (kindi/moeaccel.cuh, moeaccel.c): no Python and no driver call
        # per layer. One card and the in-process CPU experts (kindi.qx_cpu.Experts) only.
        self.passmode = (os.environ.get("KINDI_QXG_PASS", "0") == "1" and len(gm.devices) == 1
                         and gm.cpu is not None and hasattr(gm.cpu, "layer") and not self.coldsum)
        self.resident_window = (os.environ.get("KINDI_QXG_RESIDENT_WINDOW") == "1" and len(gm.devices) == 1
                                and getattr(gm, "all_on_cards", False) and not _qxg.is_hip() and not self.passmode)
        self.top_h, self.csum, self.csum_h = {}, {}, {}
        nv, dk = m.ssm_heads, m.ssm_state
        for l in range(m.L):
            dv = gm.devices[gm.dev_of[l]]
            z = lambda *s, dt=torch.float32: torch.zeros(s, dtype=dt, device=dv)   # noqa: E731
            self.hin[l] = z(1, m.hc * H) if l == 0 or gm.dev_of[l] != gm.dev_of[l - 1] else None
            if (l + 1) % m.interval == 0:
                kvd = getattr(gm, "kv_dtype", torch.float32)        # (qwen35moe: fp16 with KINDI_QXG_KV16)
                if getattr(gm, "kv_share", False):                  # (qwen35moe: the prompt's caches too)
                    kb, vb = gm.kv_buffers(l, lmax)
                    self.kc[l], self.vc[l] = kb[:lmax], vb[:lmax]
                else:
                    self.kc[l], self.vc[l] = z(lmax, m.nkv, m.hd, dt=kvd), z(lmax, m.nkv, m.hd, dt=kvd)
                if "blk.%d.indexer.k_proj.weight" % l in gm.mat:      # QSA (qwen4exp); qwen35moe has none
                    di = gm.mat["blk.%d.indexer.k_proj.weight" % l][2]
                    self.rk[l] = gm.ik_buffer(l, lmax)[:lmax] if getattr(gm, "kv_share", False) else z(lmax, di)
                    self.bk[l] = z(lmax // R.QSA_RATIO, di)
            else:
                dvv = gm.vec["blk.%d.ssm_norm.weight" % l].numel()
                self.S[l] = z(nv, dk, dvv)
                C = gm.vec["blk.%d.ssm_conv1d.weight" % l].shape[0]
                self.conv[l] = z(gm.vec["blk.%d.ssm_conv1d.weight" % l].shape[1] - 1, C)
            if l in m.ple_layers:
                self.plec[l] = z((m.ple_kernel - 1) * m.ple_n, m.hc * H)
                self.ple_emb = z(1, gm.mat["blk.%d.ple_key.weight" % l][3])
            self.idx[l] = z(self.nsel, dt=torch.int32)
            self.top[l] = z(self.nsel)
            self.hotp[l] = z(self.nsel, H)
            self.coldp[l] = z(self.nsel, H)
            self.slotmap[l] = torch.from_numpy(gm.slot[l]).to(dv)
            self.idx_h[l] = torch.zeros(self.nsel, dtype=torch.int32).pin_memory()
            self.x_h[l] = torch.zeros(1, H).pin_memory()
            self.cold_h[l] = torch.zeros(1, self.nsel, H).pin_memory()
            self.top_h[l] = torch.zeros(self.nsel).pin_memory()
            self.csum[l] = z(1, H)
            self.csum_h[l] = torch.zeros(1, H).pin_memory()
        if gm.mtp:                                   # the MTP head (layer L): its own attention caches and slots
            l = m.L
            dv = gm.devices[-1]
            z = lambda *s, dt=torch.float32: torch.zeros(s, dtype=dt, device=dv)   # noqa: E731
            kvd = getattr(gm, "kv_dtype", torch.float32)
            self.kc[l], self.vc[l] = z(lmax, m.nkv, m.hd, dt=kvd), z(lmax, m.nkv, m.hd, dt=kvd)
            if "blk.%d.indexer.k_proj.weight" % l in gm.mat:
                di = gm.mat["blk.%d.indexer.k_proj.weight" % l][2]
                self.rk[l], self.bk[l] = z(lmax, di), z(lmax // R.QSA_RATIO, di)
            self.idx[l], self.top[l] = z(self.nsel, dt=torch.int32), z(self.nsel)
            self.hotp[l], self.coldp[l] = z(self.nsel, H), z(self.nsel, H)
            self.slotmap[l] = torch.from_numpy(gm.slot[l]).to(dv)
            self.hpos = {dv: torch.zeros((), dtype=torch.long, device=dv)}
            self.mtp_hc, self.mtp_e = z(1, m.hc * H), z(1, H)
            self.ghead_draft = None

    # ------------------------------------------------------------ the MTP head as one-token graphs
    def _head_input(self):
        g, m = self.g, self.m
        e = g.mv("mtp.fc_emb.weight", rms(self.mtp_e, g.vec["mtp.norm_emb.weight"], m.eps))
        hn = rms(self.mtp_hc, g.vec["mtp.norm_hid.weight"], m.eps).view(m.hc, H)
        return (g.mv("mtp.fc_hid.weight", hn) + e).reshape(1, m.hc * H)

    def _head_body(self, with_logits, out="output.weight"):
        g, m = self.g, self.m
        l, dv = m.L, g.devices[-1]
        h = self._head_input()
        keep = self.pos[dv]
        self.pos[dv] = self.hpos[dv]                 # the head's attention runs at its own position
        try:
            self._pre_a(l, h)
            if getattr(g, "head_counts", None) is not None:   # KINDI_MTP_USAGE_OUT: the head's routing counts
                lib().count(*_st(self.idx[l]), _p(self.idx[l]), self.nsel, _p(g.head_counts))
            self._pre_b(l)
            h2 = self._post(l)
        finally:
            self.pos[dv] = keep
        self.mtp_hout = h2
        if with_logits:
            self.mtp_lg = g.mv(out, self._mixer(h2, "mtp.output_hc", inject=False))

    def _head_commit_cache(self):
        """Commit a true prefix row to the draft head's QSA cache."""
        g, m = self.g, self.m
        l, dv = m.L, g.devices[-1]
        p = "blk.%d." % l
        x, _, _ = self._mixer(self._head_input(), p + "hc_attn")
        _, key, value, index_key, _ = g.mv_multi(self._attn_names(p), x)
        if not hasattr(g, "_inv") or dv not in g._inv:
            g._rope(torch.zeros(1, 1, m.rope_dim, device=dv), torch.zeros(1, dtype=torch.long, device=dv))
        key, value, index_key = (row.contiguous() for row in (key, value, index_key))
        lib().qsa_update(*_st(key), _p(self.hpos[dv]), _p(key), _p(value), _p(index_key),
                         _p(g.vec[p + "attn_k_norm.weight"]), _p(g.vec[p + "indexer.k_norm.weight"]), _p(g._inv[dv]),
                         m.rope_dim // 2, m.eps, m.nkv, m.hd, self.rk[l].shape[1], R.QSA_RATIO,
                         _p(self.kc[l]), _p(self.vc[l]), _p(self.rk[l]), _p(self.bk[l]))

    # ------------------------------------------------------------ the draft chain as one graph per accepted count
    def _capture_chain(self, k):
        """graphs ch[j], j = 0..k: the head's cache rows of j accepted places (inputs upd_hc / upd_e, the head's
        streams and token embeddings), then k draft steps from (ch_hc0, ch_e0): each step's logits over the draft
        vocabulary, its pick on the card (k_pick: token, index, probability into ch_tok / ch_sel / ch_pr), the next
        step's token embedding on the card (k_deq_row) and its streams. The head's position runs on the card (hpos,
        set once before the replay). One replay and one small read per pass, instead of 2k + j launches and syncs."""
        g, m = self.g, self.m
        dv = g.devices[-1]
        z = lambda *s, dt=torch.float32: torch.zeros(s, dtype=dt, device=dv)   # noqa: E731
        self.upd_hc, self.upd_e = z(k, m.hc * H), z(k, H)
        self.ch_hc0, self.ch_e0 = z(1, m.hc * H), z(1, H)
        self.ch_tok, self.ch_sel, self.ch_pr = z(k, dt=torch.int32), z(k, dt=torch.int32), z(k)
        if self.ghead_draft is None:
            self._capture_head()                      # the multi-matrix descriptors
        commit_mode = os.environ.get("KINDI_QXG_MTP_COMMIT_CACHE", "auto")
        commit_enabled = (commit_mode == "1" or (commit_mode == "auto" and g.flash_stream and cuda_sm(dv)
                                                  and torch.cuda.get_device_capability(dv) == (8, 6)))
        commit_cache = (commit_enabled and self.fused and lib().QSAK
                        and m.L not in m.ple_layers and "blk.%d.indexer.k_proj.weight" % m.L in g.mat
                        and getattr(g, "head_counts", None) is None)
        if commit_cache:
            g.log("MTP draft chain commits accepted rows directly to its QSA cache")
        g.mv("mtp.draft_out", torch.zeros(1, H, device=dv))
        ew, ety, ecols, erb = g.draft_emb
        nv = g.mat["mtp.draft_out"][2]
        torch.cuda.synchronize(dv)
        cap = torch.cuda.Stream(dv)
        pool = torch.cuda.graph_pool_handle()
        self.gchain = []
        keep = self.mtp_lg, self.mtp_hout             # the one-step head graphs' outputs (head_step returns them)
        self._in_pass = True
        try:
            with torch.cuda.device(dv):
                for j in range(k + 1):
                    gc = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gc, pool=pool, stream=cap):
                        L = lib()
                        hp = self.hpos[dv]
                        for r in range(j):
                            self.mtp_hc.copy_(self.upd_hc[r:r + 1])
                            self.mtp_e.copy_(self.upd_e[r:r + 1])
                            if commit_cache:
                                self._head_commit_cache()
                            else:
                                self._head_body(False)
                            hp.add_(1)
                        self.mtp_hc.copy_(self.ch_hc0)
                        self.mtp_e.copy_(self.ch_e0)
                        for i in range(k):
                            self._head_body(True, "mtp.draft_out")
                            d_, st = _st(self.mtp_lg)
                            L.pick(d_, st, _p(self.mtp_lg), nv, _p(g.draft_map), _p(self.ch_tok[i:]),
                                   _p(self.ch_sel[i:]), _p(self.ch_pr[i:]))
                            hp.add_(1)
                            if i < k - 1:
                                self.mtp_hc.copy_(self.mtp_hout)
                                L.deq_row(d_, st, ety, _p(ew), ecols, erb, _p(self.ch_sel[i:]), _p(self.mtp_e))
                    self.gchain.append(gc)
            self.chain_k = k
        finally:
            self._in_pass = False
            self.mtp_lg, self.mtp_hout = keep

    def draft_chain(self, start, upd_hc, upd_toks, hc0, tok0, k):
        """the head's rows for the accepted places (upd_hc [j, 4H] on the card, upd_toks their tokens), from
        position start, then k drafts from streams hc0 and token tok0 -> (tokens, probabilities) as lists. The
        head's position ends at start + j + k (the drafting rows after start + j are written again later)."""
        m, dv = self.m, self.g.devices[-1]
        if getattr(self, "chain_k", None) != k:
            self._capture_chain(k)
        j = len(upd_toks)
        self.hpos[dv].fill_(start)
        if j:
            self.upd_hc[:j].copy_(upd_hc)
            self.upd_e[:j].copy_(self._erows("token_embd.weight", list(upd_toks)))
        self.ch_hc0.copy_(hc0)
        self.ch_e0.copy_(self._erows("token_embd.weight", [tok0]))
        self.gchain[j].replay()
        r = torch.cat([self.ch_tok.float(), self.ch_pr]).cpu()   # token ids < 2^24: exact as fp32
        self.hp = start + j + k
        return [int(t) for t in r[:k]], r[k:].tolist()

    def _capture_head(self):
        g, m = self.g, self.m
        dv = g.devices[-1]
        p = "blk.%d." % m.L
        with torch.cuda.device(dv):                  # the multi-matrix descriptors, made outside the capture
            x4, x1 = torch.zeros(1, m.hc * H, device=dv), torch.zeros(1, H, device=dv)
            for pre in ("hc_attn", "hc_ffn"):
                if p + pre + "_down.weight" in g.mat:
                    g.mv_multi([p + pre + "_down.weight", p + pre + "_inject.weight"], x4)
            g.mv_multi(self._attn_names(p), x1)
            g.mv_multi([p + "ffn_gate_inp.weight", p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"], x1)
            torch.cuda.synchronize(dv)
        cap = torch.cuda.Stream(dv)
        self._in_pass = True
        try:
            with torch.cuda.device(dv):
                gd, gu = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                with torch.cuda.graph(gd, pool=torch.cuda.graph_pool_handle(), stream=cap):
                    self._head_body(True)
                hout_d = self.mtp_hout
                with torch.cuda.graph(gu, pool=torch.cuda.graph_pool_handle(), stream=cap):
                    self._head_body(False)
            # each graph writes its own output streams: head_step returns the replayed graph's (the draft graph's
            # streams feed the next draft step)
            self._hout = {True: hout_d, False: self.mtp_hout}
            self.ghead_draft, self.ghead_upd = gd, gu
        finally:
            self._in_pass = False

    def load_head(self, hst, *, prefix_key=None):
        """the head's cache from its plain-path state (Model.mtp_logits over the prompt)"""
        m, l = self.m, self.m.L
        T = hst["pos"]
        prior = getattr(self, "_head_prefix_key", None)
        self._head_prefix_key = None
        reuse = prefix_key is not None and prior is not None and prior() is prefix_key
        n = hst["k"][l].shape[0] if l in hst["k"] else 0
        nb, ra = T // R.QSA_RATIO, R.QSA_RATIO
        tail = n if reuse else 0
        self.kc[l][tail:].zero_(); self.vc[l][tail:].zero_()
        if l in self.rk:
            self.rk[l][tail:].zero_(); self.bk[l][nb if reuse else 0:].zero_()
        if n and not reuse:
            self.kc[l][:n].copy_(hst["k"][l]); self.vc[l][:n].copy_(hst["v"][l])
            if l in self.rk:
                self.rk[l][:n].copy_(hst["ik"][l])
            if nb and l in self.rk:
                p = "blk.%d." % l
                pooled = hst["ik"][l][:nb * ra].view(nb, ra, -1).float().mean(1)
                bk = self.g._rope(rms(pooled, self.g.vec[p + "indexer.k_norm.weight"], m.eps)[:, None, :],
                                  torch.arange(nb, device=pooled.device) * ra)[:, 0, :]
                self.bk[l][:nb].copy_(bk)
        self.hp = T
        if self.ghead_draft is None:
            self._capture_head()
        self._head_prefix_key = weakref.ref(prefix_key) if prefix_key is not None else None
        return reuse

    def head_step(self, hc, tok, logits=True):
        """one head step at the head's position hp: streams hc [1, 4H] (on the card), token tok -> (draft logits or
        None, the head's streams); the head's position moves one"""
        m, dv = self.m, self.g.devices[-1]
        self.hpos[dv].fill_(self.hp)
        if hc is not self.mtp_hc:
            self.mtp_hc.copy_(hc)
        self.mtp_e.copy_(self._erows("token_embd.weight", [tok]))
        (self.ghead_draft if logits else self.ghead_upd).replay()
        self.hp += 1
        return (self.mtp_lg if logits else None), self._hout[bool(logits)]

    # ------------------------------------------------------------ the pieces with static state
    def _attn_names(self, p):
        """the projections of an attention layer's input, in one multi-matrix launch (q with its gate, k, v, and the
        QSA indexer's k and q where the model has them)"""
        names = [p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"]
        if p + "indexer.k_proj.weight" in self.g.mat:
            names += [p + "indexer.k_proj.weight", p + "indexer.q_proj.weight"]
        return names

    def _gdn(self, l, x):
        g, m = self.g, self.m
        p = "blk.%d." % l
        nk, nv, dk = m.ssm_groups, m.ssm_heads, m.ssm_state
        dv = g.vec[p + "ssm_norm.weight"].numel()
        if self.fused:
            qkv, z, b, a = g.mv_multi([p + "attn_qkv.weight", p + "attn_gate.weight", p + "ssm_beta.weight",
                                       p + "ssm_alpha.weight"], x)
        else:
            qkv = g.mv(p + "attn_qkv.weight", x)
            z = g.mv(p + "attn_gate.weight", x)
            b = g.mv(p + "ssm_beta.weight", x)
            a = g.mv(p + "ssm_alpha.weight", x)
        cw = g.vec[p + "ssm_conv1d.weight"]
        if self.fused and dk == 128 and dv == 128:
            return g.mv(p + "ssm_out.weight", self._gdn_rest(l, qkv, z, b, a))
        full = torch.cat([self.conv[l], qkv])
        self.conv[l].copy_(full[1:])
        qkv = F.silu((full * cw.T).sum(0, keepdim=True))           # the causal conv for the one new position
        q, kk, v = torch.split(qkv, [nk * dk, nk * dk, nv * dv], dim=-1)
        q = q.reshape(1, nk, dk)
        kk = kk.reshape(1, nk, dk)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(dk)
        kk = kk * torch.rsqrt((kk * kk).sum(-1, keepdim=True) + 1e-6)
        beta = torch.sigmoid(b).contiguous()
        gg = (g.vec[p + "ssm_a"] * F.softplus(a + g.vec[p + "ssm_dt.bias"])).contiguous()
        out = torch.empty(1, nv, dv, device=x.device)
        q, kk, v = q.contiguous(), kk.contiguous(), v.contiguous()
        S = self.S[l]
        lib().gdn(*_st(out), 1, nk, nv, _p(q), _p(kk), _p(v), _p(gg), _p(beta), _p(S), _p(out))
        o = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + m.eps) * g.vec[p + "ssm_norm.weight"]
        o = o * R.gdn_gate(m, z.view(1, nv, dv))
        return g.mv(p + "ssm_out.weight", o.reshape(1, -1))

    def _gdn_rest(self, l, qkv, z, b, a):
        """one token's Gated DeltaNet step after its projections (fused kernels): the conv and delta-rule states
        move one position; returns the gated, normed output [1, nv * dv] (before ssm_out)"""
        g, m = self.g, self.m
        p = "blk.%d." % l
        nk, nv = m.ssm_groups, m.ssm_heads
        dv = g.vec[p + "ssm_norm.weight"].numel()
        cw = g.vec[p + "ssm_conv1d.weight"]
        L = lib()
        d_, st = _st(qkv)
        C, kw = cw.shape
        y = torch.empty(C, device=qkv.device)
        L.conv1(d_, st, _p(qkv), _p(self.conv[l]), _p(cw), _p(y), C, kw)
        raw = torch.empty(nv * dv, device=qkv.device)
        L.gdn1(d_, st, nk, nv, _p(y), _p(b), _p(a), _p(g.vec[p + "ssm_a"]), _p(g.vec[p + "ssm_dt.bias"]),
               _p(self.S[l]), _p(raw))
        o = torch.empty(1, nv * dv, device=qkv.device)
        L.gnorm(d_, st, _p(raw), _p(z), _p(g.vec[p + "ssm_norm.weight"]), _p(o), nv, m.eps,
                silu=getattr(m, "gdn_gate", "") == "silu")
        return o

    def _attn(self, l, x):
        g, m = self.g, self.m
        p = "blk.%d." % l
        nh, nkv, hd = m.nh, m.nkv, m.hd
        pos = self.pos[x.device]
        if self.fused:
            qg, kx, vx, self._ik, self._iq = g.mv_multi(
                [p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "indexer.k_proj.weight",
                 p + "indexer.q_proj.weight"], x)
        else:
            qg, kx, vx = g.mv(p + "attn_q.weight", x), g.mv(p + "attn_k.weight", x), g.mv(p + "attn_v.weight", x)
            self._ik = self._iq = None
        return g.mv(p + "attn_output.weight", self._attn_rest(l, x, qg, kx, vx, pos))

    def _qsa(self, l, qg, kx, vx, ik, iq, pos, T):
        """KINDI_QXG_QSAK=1: _attn_rest for T tokens at positions pos [T] on the k_qsa_* kernels (the same for one
        token and a window); returns o * sigmoid(gate) [T, nh * hd]"""
        g, m = self.g, self.m
        p = "blk.%d." % l
        nh, nkv, hd = m.nh, m.nkv, m.hd
        dv = qg.device
        di = self.rk[l].shape[1]
        nih = iq.shape[1] // di
        ra = R.QSA_RATIO
        nb = self.bk[l].shape[0]
        nk = R.QSA_TOKENS // ra
        S = min(nk, nb) * ra + ra - 1
        if not hasattr(g, "_inv") or dv not in g._inv:
            g._rope(torch.zeros(1, 1, m.rope_dim, device=dv), torch.zeros(1, dtype=torch.long, device=dv))
        inv = g._inv[dv]
        f32 = torch.float32
        qo = torch.empty((T, nh, hd), dtype=f32, device=dv)
        qi = torch.empty((T, nih, di), dtype=f32, device=dv)
        sc = torch.empty((T, nb), dtype=f32, device=dv)
        sel = torch.empty((T, S), dtype=torch.int32, device=dv)
        ok = torch.empty((T, S), dtype=torch.uint8, device=dv)
        part = torch.empty((T, nh, 16, hd + 2), dtype=f32, device=dv)
        out = torch.empty((T, nh * hd), dtype=f32, device=dv)
        qg, kx, vx, ik, iq = (t.contiguous() for t in (qg, kx, vx, ik, iq))
        lib().qsa(*_st(qg), T, _p(pos), _p(qg), _p(kx), _p(vx), _p(ik), _p(iq), _p(g.vec[p + "attn_q_norm.weight"]),
                  _p(g.vec[p + "attn_k_norm.weight"]), _p(g.vec[p + "indexer.q_norm.weight"]),
                  _p(g.vec[p + "indexer.k_norm.weight"]), _p(inv), m.rope_dim // 2, m.eps, nh, nkv, nih, hd, di, ra,
                  nk, nb, self.lmax, _p(self.kc[l]), _p(self.vc[l]), _p(self.rk[l]), _p(self.bk[l]), _p(qo), _p(qi),
                  _p(sc), _p(sel), _p(ok), _p(part), _p(out))
        return out

    def _attn_rest(self, l, x, qg, kx, vx, pos):
        """one token's attention after its projections: norms, RoPE, the caches at pos, the QSA selection, the
        attention; returns o * sigmoid(gate) [1, nh * hd] (before attn_output)"""
        g, m = self.g, self.m
        if lib().QSAK and self._ik is not None:
            return self._qsa(l, qg, kx, vx, self._ik, self._iq, pos.reshape(1), 1)
        p = "blk.%d." % l
        nh, nkv, hd = m.nh, m.nkv, m.hd
        qg = qg.view(1, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(1, nh * hd)
        q = rms(q, g.vec[p + "attn_q_norm.weight"], m.eps)
        k = rms(kx.view(1, nkv, hd), g.vec[p + "attn_k_norm.weight"], m.eps)
        v = vx.view(1, nkv, hd)
        pv = pos.view(1)
        q, k = g._rope(q, pv), g._rope(k, pv)
        self.kc[l].index_copy_(0, pv, k)
        self.vc[l].index_copy_(0, pv, v)
        sel, ok = self._select(l, x, pos, pv)                  # at most budget + ratio - 1 positions
        kk, vv = self.kc[l].index_select(0, sel), self.vc[l].index_select(0, sel)
        rep = nh // nkv
        qr = q.view(nkv, rep, hd)
        s = torch.einsum("grd,sgd->grs", qr, kk) / math.sqrt(hd)
        s = s.masked_fill(~ok[None, None, :], float("-inf"))
        o = torch.einsum("grs,sgd->grd", torch.softmax(s, -1), vv).reshape(1, -1)
        return o * torch.sigmoid(gate)

    def _select(self, l, x, pos, pv):
        """the QSA selection for the one new token, on the card (R.qsa_mask with the block keys kept up to date):
        the raw key goes into the cache, the block holding the position gets its key rewritten (it is used only
        once it is complete), the best budget / ratio visible blocks and the tail are kept. Returns the positions to
        attend (a fixed count: budget + ratio - 1, so attention costs the same at any context length) and which of
        them are real (a block not visible yet, or a tail slot past the position, is not)"""
        g, m = self.g, self.m
        p = "blk.%d." % l
        ra = R.QSA_RATIO
        dev = x.device
        if self._ik is not None:
            self.rk[l].index_copy_(0, pv, self._ik)
            di = self._ik.shape[1]
            qi = g._rope(rms(self._iq.view(1, -1, di), g.vec[p + "indexer.q_norm.weight"], m.eps), pv)[0]
        else:
            self.rk[l].index_copy_(0, pv, g.mv(p + "indexer.k_proj.weight", x))
            qi = g._index_q(l, x, pv)[0]                               # [heads, d]
        b = torch.div(pos, ra, rounding_mode="floor")
        pooled = self.rk[l].index_select(0, b * ra + torch.arange(ra, device=dev)).mean(0, keepdim=True)
        bkey = g._rope(rms(pooled, g.vec[p + "indexer.k_norm.weight"], m.eps)[:, None, :], (b * ra).view(1))[:, 0, :]
        self.bk[l].index_copy_(0, b.view(1), bkey)
        nb = self.bk[l].shape[0]
        nvis = torch.div(pos + 1, ra, rounding_mode="floor")
        sc = torch.relu(qi @ self.bk[l].T).sum(0) / math.sqrt(qi.shape[-1])
        sc = sc.masked_fill(torch.arange(nb, device=dev) >= nvis, float("-inf"))
        top = sc.topk(min(R.QSA_TOKENS // ra, nb))
        ar = torch.arange(ra, device=dev)
        toks = (top.indices[:, None] * ra + ar[None, :]).reshape(-1)
        tok_ok = (top.values > float("-inf")).repeat_interleave(ra)
        tail = nvis * ra + ar[:ra - 1]
        sel = torch.cat([toks, tail]).clamp(max=self.lmax - 1)
        ok = torch.cat([tok_ok, tail <= pos])
        return sel, ok

    def _ple(self, l, h):
        g, m = self.g, self.m
        p = "blk.%d.ple_" % l
        emb = self.ple_emb
        return self._ple_rest(l, h, g.mv(p + "key.weight", emb), g.mv(p + "value.weight", emb))

    def _ple_rest(self, l, h, kraw, val):
        """one token's n-gram embedding step after its two projections (the conv state moves one position)"""
        g, m = self.g, self.m
        p = "blk.%d.ple_" % l
        key = rms(kraw, g.vec[p + "norm_key.weight"], m.eps, group=H).view(1, m.hc, H)
        qry = rms(h, g.vec[p + "norm_query.weight"], m.eps, group=H).view(1, m.hc, H)
        gate = (key * qry).sum(-1, keepdim=True) / math.sqrt(H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * val[:, None, :]).reshape(1, -1)
        gvn = rms(gv, g.vec[p + "norm_conv.weight"], m.eps, group=H)
        cw = g.vec[p + "conv1d.weight"]                                # (channels, k), taps every ple_n rows
        full = torch.cat([self.plec[l], gvn])
        self.plec[l].copy_(full[1:])
        taps = full[torch.arange(0, full.shape[0], m.ple_n, device=h.device)]
        return gv + F.silu((taps * cw.T).sum(0, keepdim=True))

    def _mixer(self, h, pre, inject=True):
        """the gated-residual mixer (Model.mixer) with the fused kernels"""
        g, m = self.g, self.m
        if not self.fused:
            return g.mixer(h, pre, inject)
        L = lib()
        d_, st = _st(h)
        hn = torch.empty_like(h)
        L.rms_g(d_, st, _p(h), _p(g.vec[pre + "_norm.weight"]), _p(hn), m.hc, H, m.eps)
        if inject:
            dd, j = g.mv_multi([pre + "_down.weight", pre + "_inject.weight"], hn)
        else:
            dd = g.mv(pre + "_down.weight", hn)
        L.silu_s(d_, st, _p(dd), dd.numel(), 1.0 / m.hc)
        u = g.mv(pre + "_up.weight", dd)
        x = torch.empty(1, H, device=h.device)
        if not inject:
            L.mix_out(d_, st, _p(u), _p(hn), 0, _p(x), 0, m.hc, H, m.hc)
            return x
        wr = torch.empty(1, m.hc, device=h.device)
        L.mix_out(d_, st, _p(u), _p(hn), _p(j), _p(x), _p(wr), m.hc, H, m.hc)
        return x, h, wr

    def _write(self, hin, y, wr, y2=None, sdot=None):
        """the residual write (Model.write), with an optional second term sigmoid(sdot) * y2 (the shared expert)"""
        if not self.fused:
            if y2 is not None:
                y = y + torch.sigmoid(sdot)[:, None] * y2
            return R.Model.write(hin, y, wr)
        out = torch.empty_like(hin)
        lib().write(*_st(hin), _p(hin), _p(y), _p(y2) if y2 is not None else 0, _p(sdot) if sdot is not None else 0,
                    _p(wr), _p(out), self.m.hc, H)
        return out

    def _pre(self, l, h):
        """layer l up to its routed experts: the mixers, attention or Gated DeltaNet, the router (_pre_a);
        then _pre_b: the card's hot experts and the shared expert"""
        self._pre_a(l, h)
        self._pre_b(l)

    def _pre_a(self, l, h):
        g, m = self.g, self.m
        L = lib()
        if l in m.ple_layers:
            h = h + self._ple(l, h)
        x, hin, wr = self._mixer(h, "blk.%d.hc_attn" % l)
        y = self._attn(l, x) if (l + 1) % m.interval == 0 or l == m.L else self._gdn(l, x)
        h = self._write(hin, y, wr)
        x, hin, wr = self._mixer(h, "blk.%d.hc_ffn" % l)
        p = "blk.%d." % l
        if self.fused:
            logit, gs, us = g.mv_multi([p + "ffn_gate_inp.weight", p + "ffn_gate_shexp.weight",
                                        p + "ffn_up_shexp.weight"], x)
            L.router(*_st(x), _p(logit), logit.shape[1], m.n_used, _p(self.idx[l]), _p(self.top[l]))
        else:
            probs = torch.softmax(g.mv(p + "ffn_gate_inp.weight", x), dim=-1)
            top, idx = probs.topk(m.n_used, dim=-1)
            top = top / top.sum(-1, keepdim=True)
            self.idx[l].copy_(idx[0].int())
            self.top[l].copy_(top[0])
        self.hin2[l], self.wr2[l] = hin, wr
        self.x2[l] = x
        if self.fused:
            self._gsus[l] = (gs, us)
        if getattr(self, "_in_pass", False):
            return                            # the pass graph posts them to the mailbox instead
        # the picks and the expert input to the host (for the CPU experts): first, so the CPU can start while the
        # card does the hot experts and the shared expert (_pre_b)
        if getattr(self, "_cardg", None) is not None:
            return                            # every expert on the cards: no CPU step reads them
        self.idx_h[l].copy_(self.idx[l], non_blocking=True)
        self.x_h[l].copy_(x, non_blocking=True)
        if self.coldsum:
            self.top_h[l].copy_(self.top[l], non_blocking=True)

    def _pre_b(self, l):
        """the card's part of layer l's routed experts (its hot experts) and the shared expert"""
        g, m = self.g, self.m
        L = lib()
        p = "blk.%d." % l
        x = self.x2[l]
        if self.fused:
            gs, us = self._gsus[l]
        # the card's hot experts, picked on the card
        if l in g.hot:
            K, Fd = H, m.w.t[p + "ffn_gate_exps.weight"][2][1]
            gty, dty = m.w.t[p + "ffn_gate_exps.weight"][3], m.w.t[p + "ffn_down_exps.weight"][3]
            xc = x.contiguous()
            xq = torch.empty((1, K), dtype=torch.int8, device=x.device)
            xd = torch.empty((1, K // 256), dtype=torch.float32, device=x.device)
            hh = torch.empty((self.nsel, Fd), dtype=torch.float32, device=x.device)
            hq = torch.empty((self.nsel, Fd), dtype=torch.int8, device=x.device)
            hd = torch.empty((self.nsel, Fd // L.DN), dtype=torch.float32, device=x.device)
            d_, st = _st(xc)
            buf = g.hot[l]
            if L.FACT and gty == 12 and dty == 12:
                # float activations: the inputs' sub-block sums (k_xsplit), the rows on k_gus4f / k_dns4f
                _xh, _xl, xs = L.xsplit(d_, st, _p(xc), 1, K)
                L.gate_up_slots_f(d_, st, K, Fd, self.nsel, _p(self.idx[l]), _p(self.slotmap[l]), _p(buf),
                                  buf.shape[1], _p(xc), _p(xs), _p(hh))
                _hh, _hl, hs = L.xsplit(d_, st, _p(hh), self.nsel, Fd)
                self._xb[l] = ("fact", xc, xs, hh, hs, self.idx[l], self.hotp[l], self.nsel, self.nsel)
                L.down_slots_f(d_, st, K, Fd, self.nsel, _p(self.idx[l]), _p(self.slotmap[l]), _p(buf),
                               buf.shape[1], _p(hh), _p(hs), _p(self.hotp[l]))
            else:
                L.quant256(d_, st, _p(xc), K, _p(xq), _p(xd))
                L.gate_up_slots(d_, st, gty, K, Fd, self.nsel, _p(self.idx[l]), _p(self.slotmap[l]), _p(buf),
                                buf.shape[1], _p(xq), _p(xd), _p(hh))
                L.quant_dn(d_, st, _p(hh), self.nsel * Fd, _p(hq), _p(hd))
                self._xb[l] = (xq, xd, hh, hq, hd, self.idx[l], self.hotp[l], self.nsel, self.nsel)
                L.down_slots(d_, st, gty, dty, K, Fd, self.nsel, _p(self.idx[l]), _p(self.slotmap[l]), _p(buf),
                             buf.shape[1], _p(hq), _p(hd), _p(self.hotp[l]))
        if not self.fused:
            gs, us = g.mv(p + "ffn_gate_shexp.weight", x), g.mv(p + "ffn_up_shexp.weight", x)
        if self.fused:
            hs = torch.empty_like(gs)
            L.swiglu(*_st(gs), _p(gs), _p(us), _p(hs), gs.numel())
            self.sh[l] = g.mv(p + "ffn_down_shexp.weight", hs)
            self.sdot[l] = torch.empty(1, device=x.device)
            L.dot(*_st(x), _p(x), _p(g.vec[p + "ffn_gate_inp_shexp.weight"]), H, _p(self.sdot[l]))
        else:
            self.sh[l] = g.mv(p + "ffn_down_shexp.weight", F.silu(gs) * us)
            self.sdot[l] = (x @ g.vec[p + "ffn_gate_inp_shexp.weight"]).view(1)

    def _post(self, l):
        dv = self.idx[l].device
        out = torch.empty((1, H), dtype=torch.float32, device=dv)
        if self.coldsum:
            lib().combine_hot(*_st(out), self.nsel, H, _p(self.top[l]), _p(self.idx[l]), _p(self.slotmap[l]),
                              _p(self.hotp[l]), _p(self.csum[l]), _p(out))
        else:
            lib().combine_sel(*_st(out), self.nsel, H, _p(self.top[l]), _p(self.idx[l]), _p(self.slotmap[l]),
                              _p(self.hotp[l]), _p(self.coldp[l]), _p(out))
        return self._write(self.hin2[l], out, self.wr2[l], y2=self.sh[l], sdot=self.sdot[l])

    # ------------------------------------------------------------ capture and run
    def _cardgraph_on(self):
        g = self.g
        return (CARDGRAPH and not _qxg.is_hip() and getattr(g, "all_on_cards", False) and not self.passmode and not self.coldsum
                and getattr(self.m, "arch", "qwen4exp") == "qwen4exp")

    def _capture_cards(self):
        """every expert on the cards: one graph per card for all its layers (pre, card experts, post of each layer),
        then the head's graph"""
        g, m = self.g, self.m
        self.graphs, self.hout, self._cardg = [], {}, []
        groups = []
        for l in range(m.L):
            if not groups or g.dev_of[l] != g.dev_of[groups[-1][-1]]:
                groups.append([])
            groups[-1].append(l)
        pools = {}
        for layers in groups:
            dv = g.devices[g.dev_of[layers[0]]]
            with torch.cuda.device(dv):
                s = torch.cuda.Stream(dv)
                s.wait_stream(torch.cuda.current_stream(dv))
                with torch.cuda.stream(s):                    # warm-up outside the graph
                    h = self.hin[layers[0]]
                    for l in layers:
                        self._pre(l, h)
                        h = self._post(l)
                torch.cuda.current_stream(dv).wait_stream(s)
                pools[dv] = torch.cuda.graph_pool_handle()
                cap = torch.cuda.Stream(dv)
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, pool=pools[dv], stream=cap):
                    h = self.hin[layers[0]]
                    for l in layers:
                        self._pre(l, h)
                        h = self._post(l)
                        self.hout[l] = h
                self._cardg.append((dv, layers[0], gr))
        dv = g.devices[-1]
        with torch.cuda.device(dv):
            hl = self.hout[m.L - 1]
            self.hhead = hl if g.dev_of[m.L - 1] == len(g.devices) - 1 else torch.zeros_like(hl, device=dv)
            gh = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gh, pool=pools[dv], stream=torch.cuda.Stream(dv)):
                x = self._mixer(self.hhead, "output_hc", inject=False)
                self.logits = g.mv("output.weight", x)
            self.ghead = gh

    def _step_cards(self, tok):
        """step() with every expert on the cards (_capture_cards)"""
        t_step = time.time()
        g, m = self.g, self.m
        for dv in g.devices:
            self.pos[dv].fill_(self.T)
        self.hin[0].copy_(self._erows("token_embd.weight", [tok]).repeat(1, m.hc))
        if self.ple_emb is not None:
            rows = m.ple_rows([tok], np.asarray(self.ctx, np.int64))
            self.ple_emb.copy_(self._erows("per_layer_token_embd.weight", rows.reshape(-1)).view(1, -1))
        for dv, l0, gr in self._cardg:
            with torch.cuda.device(dv):
                if l0 > 0:
                    self.hin[l0].copy_(self.hout[l0 - 1])
                gr.replay()
        with torch.cuda.device(g.devices[-1]):
            if self.hhead is not self.hout[m.L - 1]:
                self.hhead.copy_(self.hout[m.L - 1])
            self.ghead.replay()
        n = m.L * self.nsel                          # every pick is on a card
        wall = time.time() - t_step
        self.__dict__.setdefault("_log", []).append(("step", 1, wall, 0.0, n, n))
        tot = self.__dict__.setdefault("totals", {"steps": 0, "tokens": 0, "wall_s": 0.0, "cpu_s": 0.0, "picks": 0,
                                                  "card_picks": 0})
        tot["steps"] += 1; tot["tokens"] += 1; tot["wall_s"] += wall
        tot["picks"] += n; tot["card_picks"] += n
        self.T += 1
        self.ctx = (self.ctx + [tok])[-(m.ple_n - 1):]
        return self.logits[0]

    def _capture(self):
        g, m = self.g, self.m
        if self._cardgraph_on():
            self._cardg = []                          # (set first: _pre_a then makes no host copies)
            return self._capture_cards()
        self._cardg = None
        self.graphs, self.hout = [], {}
        # one memory pool per card for all the graphs: they replay in the order they were captured, so the
        # temporaries of one graph can reuse those of the previous ones (separate pools took gigabytes)
        pools, cap = {}, {}
        h = None
        for l in range(m.L):
            dv = g.devices[g.dev_of[l]]
            with torch.cuda.device(dv):
                if self.hin[l] is not None:
                    h = self.hin[l]
                s = torch.cuda.Stream(dv)
                s.wait_stream(torch.cuda.current_stream(dv))
                with torch.cuda.stream(s):                  # warm-up outside the graph (allocations, autotuning)
                    self._pre(l, h)
                    self._post(l)
                torch.cuda.current_stream(dv).wait_stream(s)
                gp, gb, gq = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                if dv not in pools:
                    # a pool and a capture stream per card (torch's default capture stream lives on one card)
                    pools[dv] = torch.cuda.graph_pool_handle()
                    cap[dv] = torch.cuda.Stream(dv)
                with torch.cuda.graph(gp, pool=pools[dv], stream=cap[dv]):
                    self._pre_a(l, h)
                with torch.cuda.graph(gb, pool=pools[dv], stream=cap[dv]):
                    self._pre_b(l)
                with torch.cuda.graph(gq, pool=pools[dv], stream=cap[dv]):
                    hout = self._post(l)
                self.hout[l] = hout
                self.graphs.append((dv, gp, gb, gq))
                self.ev[l] = torch.cuda.Event()
                h = hout
        dv = g.devices[-1]
        with torch.cuda.device(dv):
            hl = self.hout[m.L - 1]
            self.hhead = hl if g.dev_of[m.L - 1] == len(g.devices) - 1 else torch.zeros_like(hl, device=dv)
            gh = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gh, pool=pools[dv], stream=cap[dv]):
                x = self._mixer(self.hhead, "output_hc", inject=False)
                self.logits = g.mv("output.weight", x)
            self.ghead = gh
        if self.passmode:
            self._capture_pass(pools, cap)

    def _capture_pass(self, pools, cap):
        """the pass graph: the pass number, then per layer the mixers and attention or Gated DeltaNet and the
        router (_pre_a), the card's experts and the shared expert (_pre_b), the mailbox post and wait, the combine and
        write (_post), then the head"""
        from kindi import qx_cpu
        g, m = self.g, self.m
        dv = g.devices[0]
        C = qx_cpu.lib()
        off = (ctypes.c_long * 4)()
        C.ma_box_layout(1, self.nsel, H * 4, H * 4, 1, off)
        self.box_off = list(off)
        self.box_h, self.box_d = lib().host_mapped(dv.index, self.box_off[3] * m.L)
        self.seq_d = torch.zeros(1, dtype=torch.int32, device=dv)
        self.seq_h = 0
        self.ma_handles = np.array([g.cpu.layer[l] for l in range(m.L)], np.int32)
        self.ma_oncard = np.ascontiguousarray(np.stack([g.slot[l] >= 0 for l in range(m.L)]).astype(np.uint8))
        self.ma_ctx = C.qx_ma_ctx_new(m.L, m.n_exp, self.nsel, self.ma_handles.ctypes.data, self.ma_oncard.ctypes.data)
        self.ma_fn = C.qx_ma_fn_ptr()
        if FAST["tail"] > 0:
            C.qx_ma_ctx_set_tail(self.ma_ctx, FAST["tail"], H)
        caches = [c for c in g.cache_of.values() if c.adapt is not None]
        if caches:                                        # the mailbox step notes the picks itself (no Python)
            C.qx_ma_ctx_set_note(self.ma_ctx, caches[0].note_table(m.L))
            self.ma_noted = True
        self._fetch_setup(dv)
        self._head2_setup()
        self._in_pass = True
        try:
            with torch.cuda.device(dv):
                gpass = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gpass, pool=torch.cuda.graph_pool_handle(), stream=cap[dv]):
                    L = lib()
                    d_, st = _st(self.seq_d)
                    L.ma_seq(d_, st, _p(self.seq_d))
                    h = self.hin[0]
                    for l in range(m.L):
                        self._pre_a(l, h)
                        box = self.box_d + l * self.box_off[3]
                        # posted right after the router: the CPU starts while the card does its own experts
                        L.ma_post(d_, st, box, _p(self.seq_d), _p(self.idx[l]), _p(self.x2[l]), 1, self.nsel, H,
                                  self.box_off[1])
                        self._fetch(l, self.idx[l], self.nsel, d_, st)
                        self._pre_b(l)
                        self._fetch_join(l, d_, st)
                        L.ma_wait(d_, st, box, _p(self.seq_d), _p(self.coldp[l]), _p(self.idx[l]),
                                  _p(self.slotmap[l]), 1, self.nsel, H, self.box_off[2])
                        h = self._post(l)
                        self._fetch_reset(l, d_, st)
                    x = self._mixer(h, "output_hc", inject=False)
                    if self.head2 is None:
                        self.logits_pass = g.mv("output.weight", x)
                    else:
                        self.head_x = x
                self.gpass = gpass
            if self.head2 is not None:
                self._capture_head2(dv, cap)
        finally:
            self._in_pass = False

    # KINDI_QXG_HEAD2=N (card N, not one of the model's; the mailbox pass only): the output head's rows split over
    # the model's card and card N, the two halves at once after the pass (1.0 K1: Ornith-1.5's 248,320-row Q6_K head
    # is about 13.5 of the 72 ms a token of a Quadro K1200's own work). The first half is a view of the model's matrix
    # (the prompt path keeps the whole head on its card); card N holds a copy of the second half. The same products
    # per row as the one-card head (each row is one k_dense8T2 row), so the same logits.
    def _head2_setup(self):
        h2 = os.environ.get("KINDI_QXG_HEAD2", "")
        self.head2 = None
        if not (self.passmode and h2):
            return
        g = self.g
        d1 = torch.device("cuda", int(h2))
        if d1 in g.devices:
            raise ValueError("KINDI_QXG_HEAD2: card %d already holds the model" % d1.index)
        w, ty, rows, cols = g.mat["output.weight"]
        rb = Q.nbytes(ty, cols)
        r0 = (rows // 2 + 63) // 64 * 64
        g.mat["output.weight#0"] = (w[:r0 * rb], ty, r0, cols)
        g.mat["output.weight#1"] = (w[r0 * rb:].to(d1), ty, rows - r0, cols)
        self.head2 = (d1, r0, rows)
        self.logits_pass = torch.empty((1, rows), dtype=torch.float32, device=w.device)
        self.head_x1 = torch.zeros((1, cols), dtype=torch.float32, device=d1)

    def _capture_head2(self, dv, cap):
        g = self.g
        d1, r0, rows = self.head2
        with torch.cuda.device(dv):
            gh0 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gh0, pool=torch.cuda.graph_pool_handle(), stream=cap[dv]):
                self.logits_pass[:, :r0].copy_(g.mv("output.weight#0", self.head_x))
        with torch.cuda.device(d1):
            s1 = torch.cuda.Stream(d1)
            with torch.cuda.stream(s1):                  # warm-up outside the graph
                g.mv("output.weight#1", self.head_x1)
            torch.cuda.current_stream(d1).wait_stream(s1)
            gh1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gh1, pool=torch.cuda.graph_pool_handle(), stream=torch.cuda.Stream(d1)):
                self.head_l1 = g.mv("output.weight#1", self.head_x1)
        self.ghead2 = (gh0, gh1)

    def _head2_run(self):
        """after the pass: the two halves at once, the second half's logits into the model card's row"""
        d1, r0, rows = self.head2
        gh0, gh1 = self.ghead2
        with torch.cuda.device(d1):
            self.head_x1.copy_(self.head_x)              # (ordered after the pass by the copy's stream sync)
            gh1.replay()
        gh0.replay()
        self.logits_pass[:, r0:].copy_(self.head_l1)

    # ------------------------------------------------------------ the PCIe share of the misses (item 7)
    # KINDI_QXG_FETCH = S > 0: in the mailbox pass and the windows, right after a layer's picks are posted, the card
    # copies up to S of the layer's missed experts from the page-locked expert pages (KINDI_QXG_PIN's mapping) into
    # the spare rows of the layer's class buffer and computes them with its cached ones; the CPU skips them (the
    # same rule in k_fetch_plan and qx_ma_fn). The share per layer, nf[l] <= S, lives in mapped host memory and
    # changes between passes only: set_fetch_share() (KINDI_QXG_FETCH_N, default S). Exact: card rows == CPU rows.
    def set_tail(self, r):
        """the fast mode's tail skip for this decoder's mailbox pass (rank >= r dropped; 0 off). The per-layer path
        reads FAST["tail"] at every step."""
        if getattr(self, "ma_ctx", None) is not None:
            from kindi import qx_cpu
            qx_cpu.lib().qx_ma_ctx_set_tail(self.ma_ctx, int(r), H)

    def _fetch_setup(self, dv):
        from kindi import qx_cpu
        g, m = self.g, self.m
        self.fetch = None
        S = int(os.environ.get("KINDI_QXG_FETCH", "0") or 0)
        if S <= 0:
            return
        cc = [c for c in {id(c): c for c in g.cache_of.values()}.values()]
        if len(cc) != 1 or len(g.devices) != 1 or cc[0].nspare <= 0:
            g.log("KINDI_QXG_FETCH: needs one card and its cache made with the spare rows; off")
            return
        cc = cc[0]
        if not getattr(cc, "pinned", False):
            cc.pinned = cc._pin()
        src = {l: cc.device_src(l) for l in range(m.L)}
        if not cc.pinned or any(v is None for v in src.values()):
            g.log("KINDI_QXG_FETCH: the expert pages are not page-locked and mapped; off")
            return
        S = cc.nspare
        nf_h, nf_d = lib().host_mapped(dv.index, 4 * m.L)
        nf = np.ctypeslib.as_array(ctypes.cast(nf_h, ctypes.POINTER(ctypes.c_int32)), (m.L,))
        lst = torch.zeros(S + 1, dtype=torch.int32, device=dv)
        self.fetch = {"S": S, "cc": cc, "src": src, "nf": nf, "nf_d": nf_d, "lst": lst,
                      "side": torch.cuda.Stream(dv)}
        qx_cpu.lib().qx_ma_ctx_set_fetch(self.ma_ctx, nf_h, S)
        # the share: a fixed count a layer (default 1: B2 showed the CPU's time per layer is mostly fixed, so each
        # fetched expert saves less than its copy costs past the first one or two), or auto (the rate model)
        mode = os.environ.get("KINDI_QXG_FETCH_N", "1")
        if mode == "auto":
            # the share per layer from the two rates: the link's (timed here: one copy from the page-locked pages)
            # and the CPU's per missed expert (qx_stats, step by step); a layer's misses split so both finish together
            f = self.fetch
            f["auto"], f["miss"], f["cpu_ms"], f["qx"] = True, np.zeros(m.L), None, None
            lo, (sz, dptr) = next(iter(cc._addr.items()))
            nb = min(sz, 64 << 20)
            tmp = torch.empty(nb, dtype=torch.uint8, device=dv)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ms = []
            for _ in range(3):
                e0.record()
                lib().cu.cuMemcpyHtoDAsync_v2(ctypes.c_uint64(tmp.data_ptr()), ctypes.c_void_p(lo), ctypes.c_size_t(nb),
                                              ctypes.c_void_p(torch.cuda.current_stream(dv).cuda_stream))
                e1.record()
                e1.synchronize()
                ms.append(e0.elapsed_time(e1))
            del tmp
            f["gbs"] = nb / (min(ms) / 1e3) / 1e9
            f["link_ms"] = np.array([sum(f["src"][l][1]) / (f["gbs"] * 1e6) for l in range(m.L)])
            self.set_fetch_share(0)
            g.log("KINDI_QXG_FETCH: %d spare slots a class, share auto (link %.1f GB/s, %.2f ms an expert)" % (
                S, f["gbs"], float(f["link_ms"].mean())))
        else:
            self.set_fetch_share(int(mode))
            g.log("KINDI_QXG_FETCH: %d spare slots a class, share %s experts a layer" % (S, int(nf[0])))

    def _fetch_tune(self, picks_of, T):
        """auto share, after a pass or window: the missed experts per layer (moving average), the CPU's ms per
        expert from this step, then nf[l] = misses * cpu / (cpu + link)"""
        f = getattr(self, "fetch", None)
        if f is None or not f.get("auto"):
            return
        from kindi import qx_cpu
        m = self.m
        P = np.stack([np.asarray(picks_of(l)) for l in range(m.L)])          # [L, T * nsel]
        miss = self.ma_oncard[np.arange(m.L)[:, None], P] == 0
        Ps = np.where(miss, P, -1)
        Ps.sort(axis=1)
        distinct = ((Ps[:, 1:] != Ps[:, :-1]) & (Ps[:, 1:] >= 0)).sum(1) + (Ps[:, 0] >= 0)
        f["miss"] = 0.8 * f["miss"] + 0.2 * distinct
        a, sec = (ctypes.c_longlong * 4)(), ctypes.c_double()
        qx_cpu.lib().qx_stats(a, ctypes.byref(sec))
        now = (a[1], sec.value)
        if f["qx"] is not None and now[0] > f["qx"][0]:
            c = 1e3 * (now[1] - f["qx"][1]) / (now[0] - f["qx"][0])
            f["cpu_ms"] = c if f["cpu_ms"] is None else 0.7 * f["cpu_ms"] + 0.3 * c
        f["qx"] = now
        if f["cpu_ms"] is not None:
            c = f["cpu_ms"]
            self.set_fetch_share(np.rint(f["miss"] * c / (c + f["link_ms"])).astype(np.int32))

    def set_fetch_share(self, n):
        """missed experts a layer the card fetches (an int, or one per layer); only between passes"""
        f = getattr(self, "fetch", None)
        if f is None:
            return
        f["nf"][:] = np.clip(np.asarray(n, np.int32), 0, f["S"])

    def fetch_stats(self):
        """picks, picks on the card's cache, picks of fetched experts, fetched experts since the last call"""
        from kindi import qx_cpu
        if getattr(self, "fetch", None) is None or getattr(self, "ma_ctx", None) is None:
            return None
        a = (ctypes.c_longlong * 4)()
        qx_cpu.lib().qx_ma_ctx_stats(self.ma_ctx, a)
        return {"picks": a[0], "cache": a[1], "fetched_picks": a[2], "fetched": a[3]}

    def _fetch(self, l, idx, n, d_, st):
        """the plan and the copies on the side stream, beside the card's own experts and the shared expert (the
        slot table is not touched until _fetch_join)"""
        f = getattr(self, "fetch", None)
        if f is None:
            return
        cc, L = f["cc"], lib()
        ci = cc.cls_of[l]
        s3, nb = f["src"][l]
        dv = self.g.devices[0]
        main = torch.cuda.current_stream(dv)
        side = f["side"]
        ea = torch.cuda.Event()
        ea.record(main)
        side.wait_event(ea)
        ss = side.cuda_stream
        L.fetch_plan(d_, ss, _p(idx), n, _p(self.slotmap[l]), f["nf_d"], l, f["S"], cc.spare0[ci], _p(f["lst"]))
        L.fetch_copy(d_, ss, _p(f["lst"]), f["S"], s3, nb, _p(cc.buf[ci]), cc.buf[ci].shape[1], cc.spare0[ci])
        f["landed"] = torch.cuda.Event()
        f["landed"].record(side)

    def _fetch_join(self, l, d_, st):
        """after the card's own experts: wait for the copies, mark the fetched experts in the slot table, and run
        gate/up and down for their picks only (their spare rows); the picks' quantized input is the expert pass's"""
        f = getattr(self, "fetch", None)
        if f is None or l not in self.g.hot:
            return
        cc, L, m = f["cc"], lib(), self.m
        ci = cc.cls_of[l]
        sp0 = cc.spare0[ci]
        end_slot = sp0 + f["S"]
        torch.cuda.current_stream(self.g.devices[0]).wait_event(f["landed"])
        L.fetch_apply(d_, st, _p(f["lst"]), f["S"], _p(self.slotmap[l]), sp0)
        xb = self._xb[l]
        p = "blk.%d." % l
        K, Fd = H, m.w.t[p + "ffn_gate_exps.weight"][2][1]
        gty, dty = m.w.t[p + "ffn_gate_exps.weight"][3], m.w.t[p + "ffn_down_exps.weight"][3]
        buf = self.g.hot[l]
        if xb[0] == "fact":                                # float activations (k_gus4f / k_dns4f)
            _, xc, xs, hh, _hs, idx, hotp, n, tok_nsel = xb
            L.gate_up_slots_f(d_, st, K, Fd, n, _p(idx), _p(self.slotmap[l]), _p(buf), buf.shape[1], _p(xc), _p(xs),
                              _p(hh), tok_nsel=tok_nsel, min_slot=sp0, end_slot=end_slot)
            _h1, _h2, hs = L.xsplit(d_, st, _p(hh), n, Fd)
            L.down_slots_f(d_, st, K, Fd, n, _p(idx), _p(self.slotmap[l]), _p(buf), buf.shape[1], _p(hh), _p(hs),
                           _p(hotp), min_slot=sp0, end_slot=end_slot)
            return
        xq, xd, hh, hq, hd, idx, hotp, n, tok_nsel = xb
        L.gate_up_slots(d_, st, gty, K, Fd, n, _p(idx), _p(self.slotmap[l]), _p(buf), buf.shape[1], _p(xq), _p(xd),
                        _p(hh), tok_nsel=tok_nsel, min_slot=sp0, end_slot=end_slot)
        L.quant_dn(d_, st, _p(hh), n * Fd, _p(hq), _p(hd))          # the same rows again, and the fetched ones
        L.down_slots(d_, st, gty, dty, K, Fd, n, _p(idx), _p(self.slotmap[l]), _p(buf), buf.shape[1], _p(hq), _p(hd),
                     _p(hotp), min_slot=sp0, end_slot=end_slot)

    def _fetch_reset(self, l, d_, st):
        f = getattr(self, "fetch", None)
        if f is not None:
            lib().fetch_reset(d_, st, _p(f["lst"]), f["S"], _p(self.slotmap[l]))

    # ------------------------------------------------------------ the multi-token window (the drafter's check)
    # T tokens through the 48 layers in one graph (one card, the mailbox pass): every matrix is read once for the
    # T tokens (k_dense8T / k_dense8mT: each token's row with the bits of a one-token launch), and every step that
    # carries state (the n-gram conv, the attention caches, the QSA blocks, the Gated DeltaNet conv and delta rule)
    # runs token after token with the one-token code. So token t of a window has the bits of the t-th of T one-token
    # steps. The conv and delta-rule states after each token are kept, so a window can be cut back to its first
    # n tokens (refused drafts).
    def mvT(self, name, X):
        g = self.g
        w, ty, rows, cols = g.mat[name]
        T = X.shape[0]
        Y = torch.empty((T, rows), dtype=torch.float32, device=X.device)
        if lib().tc_on(X.device.index, X.shape[0]):
            lib().dense_tc(*_st(X), ty, _p(w), rows, cols, Q.nbytes(ty, cols), _p(X.contiguous()), T, _p(Y))
        else:
            lib().dense8T(*_st(X), ty, _p(w), rows, cols, Q.nbytes(ty, cols), _p(X.contiguous()), T, _p(Y))
        return Y

    def mv_multiT(self, names, X):
        self._prep_multiT(names, X.shape[0], X.device)
        tc = lib().tc_on(X.device.index, X.shape[0])
        outs, desc, nblocks = self._mvmT[(tuple(names), X.shape[0], X.device, tc)][:3]
        if tc:
            lib().dense_tcm(*_st(X), _p(desc), len(names), nblocks, _p(X.contiguous()), X.shape[0])
        else:
            lib().dense8mT(*_st(X), _p(desc), len(names), nblocks, _p(X.contiguous()), X.shape[0], X.shape[1])
        return outs

    def _prep_multiT(self, names, T, device):
        """the outputs and the descriptor of a multi-matrix launch for T tokens (made before a graph capture)"""
        from kindi.qx_gpu import Kernels
        g = self.g
        cache = self.__dict__.setdefault("_mvmT", {})
        tc = lib().tc_on(device.index, T)
        key = (tuple(names), T, device, tc)
        X = torch.empty(1, device=device)
        if key not in cache:
            outs, rows8, first = [], [], 0
            for n in names:
                w, ty, rows, cols = g.mat[n]
                split, rpb = (0, 16) if tc else Kernels.planT(rows, cols, T)
                y = torch.empty((T, rows), dtype=torch.float32, device=X.device)
                outs.append(y)
                rows8 += [w.data_ptr(), y.data_ptr(), Q.nbytes(ty, cols), ty, rows, cols, split, first]
                first += (rows + rpb - 1) // rpb
            cache[key] = (outs, torch.tensor(rows8, dtype=torch.int64).to(X.device), first)

    def _mixerT(self, h, pre, inject=True):
        g, m = self.g, self.m
        L = lib()
        d_, st = _st(h)
        T = h.shape[0]
        hn = torch.empty_like(h)
        L.rms_gT(d_, st, _p(h), _p(g.vec[pre + "_norm.weight"]), _p(hn), m.hc, H, m.eps, T)
        if inject:
            dd, j = self.mv_multiT([pre + "_down.weight", pre + "_inject.weight"], hn)
        else:
            dd = self.mvT(pre + "_down.weight", hn)
        L.silu_s(d_, st, _p(dd), dd.numel(), 1.0 / m.hc)
        u = self.mvT(pre + "_up.weight", dd)
        x = torch.empty(T, H, device=h.device)
        if not inject:
            L.mix_outT(d_, st, _p(u), _p(hn), 0, _p(x), 0, m.hc, H, m.hc, T, u.shape[1], hn.shape[1], 0, H, 0)
            return x
        wr = torch.empty(T, m.hc, device=h.device)
        L.mix_outT(d_, st, _p(u), _p(hn), _p(j), _p(x), _p(wr), m.hc, H, m.hc, T, u.shape[1], hn.shape[1], j.shape[1],
                   H, m.hc)
        return x, h, wr

    def _writeT(self, hin, y, wr, y2=None, sdot=None):
        out = torch.empty_like(hin)
        d_, st = _st(hin)
        lib().writeT(d_, st, _p(hin), _p(y), _p(y2) if y2 is not None else 0, _p(sdot) if sdot is not None else 0,
                     _p(wr), _p(out), self.m.hc, H, hin.shape[0], hin.shape[1], H, self.m.hc)
        return out

    def _pre_aT(self, l, h):
        g, m = self.g, self.m
        L = lib()
        p = "blk.%d." % l
        T = h.shape[0]
        if l in m.ple_layers:
            # one launch for both (the same input; each row with the bits of its own launch)
            kraw, val = self.mv_multiT(["blk.%d.ple_key.weight" % l, "blk.%d.ple_value.weight" % l], self.pleT)
            rows = []
            for t in range(T):
                rows.append(self._ple_rest(l, h[t:t + 1], kraw[t:t + 1], val[t:t + 1]))
                self.plec_hist[l][t].copy_(self.plec[l])
            h = h + torch.cat(rows)
        x, hin, wr = self._mixerT(h, "blk.%d.hc_attn" % l)
        outs = []
        dv = x.device
        if (l + 1) % m.interval == 0:
            pr = self.mv_multiT(self._attn_names(p), x)
            qg, kx, vx = pr[:3]
            ik, iq = (pr[3], pr[4]) if len(pr) > 3 else (None, None)
            if lib().QSAK and ik is not None:
                y = self.mvT(p + "attn_output.weight", self._qsa(l, qg, kx, vx, ik, iq, self.posw[dv], T))
            else:
                for t in range(T):
                    self._ik, self._iq = (ik[t:t + 1], iq[t:t + 1]) if ik is not None else (None, None)
                    outs.append(self._attn_rest(l, x[t:t + 1], qg[t:t + 1], kx[t:t + 1], vx[t:t + 1],
                                                self.posw[dv][t]))
                y = self.mvT(p + "attn_output.weight", torch.cat(outs))
        else:
            qkv, z, b, a = self.mv_multiT([p + "attn_qkv.weight", p + "attn_gate.weight", p + "ssm_beta.weight",
                                           p + "ssm_alpha.weight"], x)
            # the T tokens' conv and delta rule in one launch each, in token order, keeping the states after each
            nk, nv = m.ssm_groups, m.ssm_heads
            dvv = g.vec[p + "ssm_norm.weight"].numel()
            cw = g.vec[p + "ssm_conv1d.weight"]
            C, kw = cw.shape
            d_, st = _st(x)
            yc = torch.empty(T, C, device=dv)
            L.conv1T(d_, st, _p(qkv), _p(self.conv[l]), _p(cw), _p(yc), C, kw, T, qkv.shape[1], _p(self.conv_hist[l]))
            raw = torch.empty(T, nv * dvv, device=dv)
            L.gdn1T(d_, st, nk, nv, _p(yc), _p(b), _p(a), _p(g.vec[p + "ssm_a"]), _p(g.vec[p + "ssm_dt.bias"]),
                    _p(self.S[l]), _p(raw), T, C, b.shape[1], nv * dvv, _p(self.S_hist[l]),
                    compact=self._wbuf["compact_gdn"])
            o = torch.empty(T, nv * dvv, device=dv)
            L.gnormT(d_, st, _p(raw), _p(z), _p(g.vec[p + "ssm_norm.weight"]), _p(o), nv, m.eps, T, nv * dvv,
                     z.shape[1], silu=getattr(m, "gdn_gate", "") == "silu")
            y = self.mvT(p + "ssm_out.weight", o)
        h = self._writeT(hin, y, wr)
        x, hin, wr = self._mixerT(h, "blk.%d.hc_ffn" % l)
        logit, gs, us = self.mv_multiT([p + "ffn_gate_inp.weight", p + "ffn_gate_shexp.weight",
                                        p + "ffn_up_shexp.weight"], x)
        d_, st = _st(x)
        L.routerT(d_, st, _p(logit), logit.shape[1], m.n_used, _p(self.idxT[l]), _p(self.topT[l]), T)
        self.hin2T[l], self.wr2T[l], self.x2T[l], self.gsusT[l] = hin, wr, x, (gs, us)

    def _pre_bT(self, l):
        g, m = self.g, self.m
        L = lib()
        p = "blk.%d." % l
        x = self.x2T[l]
        T = x.shape[0]
        gs, us = self.gsusT[l]
        n = T * self.nsel
        if l in g.hot:
            K, Fd = H, m.w.t[p + "ffn_gate_exps.weight"][2][1]
            gty, dty = m.w.t[p + "ffn_gate_exps.weight"][3], m.w.t[p + "ffn_down_exps.weight"][3]
            xc = x.contiguous()
            xq = torch.empty((T, K), dtype=torch.int8, device=x.device)
            xd = torch.empty((T, K // 256), dtype=torch.float32, device=x.device)
            hh = torch.empty((n, Fd), dtype=torch.float32, device=x.device)
            hq = torch.empty((n, Fd), dtype=torch.int8, device=x.device)
            hd = torch.empty((n, Fd // L.DN), dtype=torch.float32, device=x.device)
            d_, st = _st(xc)
            buf = g.hot[l]
            L.quant256(d_, st, _p(xc), T * K, _p(xq), _p(xd))
            L.gate_up_slots(d_, st, gty, K, Fd, n, _p(self.idxT[l]), _p(self.slotmap[l]), _p(buf),
                            buf.shape[1], _p(xq), _p(xd), _p(hh), tok_nsel=self.nsel)
            L.quant_dn(d_, st, _p(hh), n * Fd, _p(hq), _p(hd))
            self._xb[l] = (xq, xd, hh, hq, hd, self.idxT[l], self.hotpT[l], n, self.nsel)
            L.down_slots(d_, st, gty, dty, K, Fd, n, _p(self.idxT[l]), _p(self.slotmap[l]), _p(buf),
                         buf.shape[1], _p(hq), _p(hd), _p(self.hotpT[l]))
        hs = torch.empty_like(gs)
        L.swiglu(*_st(gs), _p(gs), _p(us), _p(hs), gs.numel())
        self.shT[l] = self.mvT(p + "ffn_down_shexp.weight", hs)
        self.sdotT[l] = torch.empty(T, device=x.device)
        L.dotT(*_st(x), _p(x), _p(g.vec[p + "ffn_gate_inp_shexp.weight"]), H, _p(self.sdotT[l]), T, H)

    def _postT(self, l):
        T = self.x2T[l].shape[0]
        dv = self.x2T[l].device
        out = torch.empty((T, H), dtype=torch.float32, device=dv)
        d_, st = _st(out)
        lib().combine_selT(d_, st, self.nsel, H, _p(self.topT[l]), _p(self.idxT[l]), _p(self.slotmap[l]),
                           _p(self.hotpT[l]), _p(self.coldpT[l]), _p(out), T)
        return self._writeT(self.hin2T[l], out, self.wr2T[l], y2=self.shT[l], sdot=self.sdotT[l])

    def _erows(self, name, ids):
        """a decode step's embedding rows on the card (KINDI_QXG_EMB_STEP, 1: the raw rows gathered on the host and
        decoded by k_deq, bit-equal to the host decode, which took about 0.25 ms a token row on the 3060 host and
        sat on every window's host prep; 0: the host decode)"""
        g = self.g
        if os.environ.get("KINDI_QXG_EMB_STEP", "1") == "1":
            return g.emb_rows(ids, g.devices[-1], name, min_rows=1)
        return g.ref.w.rows(name, list(ids)).to(g.devices[-1])

    def free_windows(self):
        """the window buffers and graphs back to the driver (captured again on the next window)"""
        if getattr(self, "_wbuf", None) is None and not getattr(self, "_wins", None):
            return
        self._wbuf = self._wins = self.gwin = None
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def _window_restore_tiles(self, buffers, device):
        """Each descriptor copies at most 256 vectors from a history row to a live state tensor."""
        tiles = []
        for live, key in ((self.S, "S"), (self.conv, "conv"), (self.plec, "plec")):
            for layer, dst in live.items():
                history = buffers[key][layer]
                nbytes = dst.numel() * dst.element_size()
                if not dst.is_contiguous() or not history.is_contiguous() or nbytes % 16:
                    return None
                src_ptr, dst_ptr = history.data_ptr(), dst.data_ptr()
                if src_ptr % 16 or dst_ptr % 16:
                    return None
                for offset in range(0, nbytes, 4096):
                    tiles.append((dst_ptr + offset, src_ptr + offset, nbytes, min(4096, nbytes - offset) // 16))
        return torch.tensor(tiles, dtype=torch.int64, device=device) if tiles else None

    def _capture_window(self, T):
        """Capture a one-card window with either resident weights or the CPU mailbox."""
        from kindi import qx_cpu
        g, m = self.g, self.m
        if not (self.passmode or self.resident_window):
            raise RuntimeError("the multi-token window needs one CUDA card with resident experts or the CPU mailbox")
        dv = g.devices[0]
        if getattr(self, "_wbuf", None) is not None and self.boxT_max < T:   # a longer window: new buffers, new graphs
            self._wbuf = self._wins = self.gwin = None
            torch.cuda.empty_cache()
        TW = max(T, getattr(self, "win_max", 4))       # the most tokens a window holds (drafts + 1; 5 at most)
        if getattr(self, "_wbuf", None) is None:       # the buffers, made once for TW tokens and shared by all sizes
            z = lambda *s, dt=torch.float32: torch.zeros(s, dtype=dt, device=dv)   # noqa: E731
            wb = self._wbuf = {}
            wb["idx"] = {l: z(TW, self.nsel, dt=torch.int32) for l in range(m.L)}
            wb["top"] = {l: z(TW, self.nsel) for l in range(m.L)}
            wb["hotp"] = {l: z(TW * self.nsel, H) for l in range(m.L)}
            wb["coldp"] = {l: z(TW * self.nsel, H) for l in range(m.L)}
            wb["compact_gdn"] = os.environ.get("KINDI_QXG_WINDOW_GDN_REG", "0") == "1"
            # keep() restores only a strict prefix; the full window already left its state live.
            history_tokens = TW - int(wb["compact_gdn"])
            wb["S"] = {l: z(history_tokens, *self.S[l].shape) for l in self.S}
            if wb["compact_gdn"] and not getattr(self, "_logged_compact_window_gdn", False):
                g.log("Flash-Next: compact verification GDN state (%d history slots)" % history_tokens)
                self._logged_compact_window_gdn = True
            wb["conv"] = {l: z(TW, *self.conv[l].shape) for l in self.conv}
            wb["plec"] = {l: z(TW, *self.plec[l].shape) for l in self.plec}
            if os.environ.get("KINDI_QXG_WINDOW_RESTORE", "0") == "1":
                wb["restore_tiles"] = self._window_restore_tiles(wb, dv)
            wb["pos"] = torch.zeros(TW, dtype=torch.long, device=dv)
            wb["hin"] = z(TW, m.hc * H)
            wb["ple"] = z(TW, self.ple_emb.shape[1]) if self.ple_emb is not None else None
            if self.passmode:
                C = qx_cpu.lib()
                off = (ctypes.c_long * 4)()
                C.ma_box_layout(TW, self.nsel, H * 4, H * 4, 1, off)
                wb["boff"] = list(off)
                wb["bh"], wb["bd"] = lib().host_mapped(dv.index, wb["boff"][3] * m.L)
            self._wins = {}
        wb = self._wbuf
        self.idxT = {l: t[:T] for l, t in wb["idx"].items()}
        self.topT = {l: t[:T] for l, t in wb["top"].items()}
        self.hotpT = {l: t[:T * self.nsel] for l, t in wb["hotp"].items()}
        self.coldpT = {l: t[:T * self.nsel] for l, t in wb["coldp"].items()}
        self.hin2T, self.wr2T, self.x2T, self.gsusT, self.shT, self.sdotT = {}, {}, {}, {}, {}, {}
        self.S_hist, self.conv_hist, self.plec_hist = wb["S"], wb["conv"], wb["plec"]
        self.posw = {dv: wb["pos"][:T]}
        self.hinT = wb["hin"][:T]
        self.pleT = wb["ple"][:T] if wb["ple"] is not None else None
        self.boxT_max = TW
        if self.passmode:
            self.boxT_off, self.boxT_h, self.boxT_d = wb["boff"], wb["bh"], wb["bd"]
        for l in range(m.L):                          # the multi-matrix launches' descriptors, before the capture
            p = "blk.%d." % l
            for pre in ("hc_attn", "hc_ffn"):
                if p + pre + "_down.weight" in g.mat:
                    self._prep_multiT([p + pre + "_down.weight", p + pre + "_inject.weight"], T, dv)
            if (l + 1) % m.interval == 0:
                self._prep_multiT(self._attn_names(p), T, dv)
            else:
                self._prep_multiT([p + "attn_qkv.weight", p + "attn_gate.weight", p + "ssm_beta.weight",
                                   p + "ssm_alpha.weight"], T, dv)
            self._prep_multiT([p + "ffn_gate_inp.weight", p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"],
                              T, dv)
            if l in m.ple_layers:
                self._prep_multiT([p + "ple_key.weight", p + "ple_value.weight"], T, dv)
        torch.cuda.synchronize(dv)
        cap = torch.cuda.Stream(dv)
        self._in_pass = True
        try:
            with torch.cuda.device(dv):
                gw = torch.cuda.CUDAGraph()
                if not self._wins:                     # one memory pool for the window graphs (replayed one at a time)
                    self._wpool = torch.cuda.graph_pool_handle()
                # KINDI_QXG_TIMELINE=1: the card's global timer per layer at 5 points (start, after the post, after
                # the card's experts and the shared expert, after the CPU's rows, end) into self.tl[T] (ns)
                tl = None
                if os.environ.get("KINDI_QXG_TIMELINE") == "1":
                    tl = self.__dict__.setdefault("tl", {}).setdefault(
                        T, torch.zeros(5 * m.L + 1, dtype=torch.int64, device=g.devices[0]))
                with torch.cuda.graph(gw, pool=self._wpool, stream=cap):
                    L = lib()
                    h = self.hinT
                    d_, st = _st(self.seq_d if self.passmode else h)
                    if self.passmode:
                        L.ma_seq(d_, st, _p(self.seq_d))
                    for l in range(m.L):
                        if tl is not None:
                            L.ts(d_, st, _p(tl), 5 * l)
                        self._pre_aT(l, h)
                        if self.passmode:
                            box = self.boxT_d + l * self.boxT_off[3]
                            L.ma_post(d_, st, box, _p(self.seq_d), _p(self.idxT[l]), _p(self.x2T[l]), T, self.nsel, H,
                                      self.boxT_off[1])
                        if tl is not None:
                            L.ts(d_, st, _p(tl), 5 * l + 1)
                        if self.passmode:
                            self._fetch(l, self.idxT[l], T * self.nsel, d_, st)
                        self._pre_bT(l)
                        if self.passmode:
                            self._fetch_join(l, d_, st)
                        if tl is not None:
                            L.ts(d_, st, _p(tl), 5 * l + 2)
                        if self.passmode:
                            L.ma_wait(d_, st, box, _p(self.seq_d), _p(self.coldpT[l]), _p(self.idxT[l]),
                                      _p(self.slotmap[l]), T, self.nsel, H, self.boxT_off[2])
                        if tl is not None:
                            L.ts(d_, st, _p(tl), 5 * l + 3)
                        h = self._postT(l)
                        if self.passmode:
                            self._fetch_reset(l, d_, st)
                        if tl is not None:
                            L.ts(d_, st, _p(tl), 5 * l + 4)
                    self.hlastT = h
                    x = self._mixerT(h, "output_hc", inject=False)
                    self.logitsT = self.mvT("output.weight", x)
                    if tl is not None:
                        L.ts(d_, st, _p(tl), 5 * m.L)
                self.gwin, self.winT = gw, T
                self._wins[T] = (gw, self.hlastT, self.logitsT)
        finally:
            self._in_pass = False

    def window(self, toks):
        """len(toks) tokens at once -> (logits [T, vocab], the streams after the last layer [T, 4 x 2560]); the
        state moves len(toks) positions (cut it back with keep())"""
        from kindi import qx_cpu
        g, m = self.g, self.m
        T = len(toks)
        t_in = time.time()
        if not 1 <= T <= 5:
            raise ValueError("a window holds 1 to 5 tokens (k_dense8T)")
        if T not in (getattr(self, "_wins", None) or {}):
            self._capture_window(T)
        else:                                         # the graph of this size, and the views of the shared buffers
            self.gwin, self.hlastT, self.logitsT = self._wins[T]
            wb = self._wbuf
            self.posw = {g.devices[0]: wb["pos"][:T]}
            self.hinT = wb["hin"][:T]
            self.pleT = wb["ple"][:T] if wb["ple"] is not None else None
            self.winT = T
        if self.T + T > self.lmax:
            raise ValueError("the decode caches hold %d positions (KINDI_QXG_LMAX)" % self.lmax)
        self._ext_on()
        dv = g.devices[0]
        batch_prep = os.environ.get("KINDI_QXG_WINDOW_PREP", "0") == "1"
        if batch_prep:
            torch.arange(self.T, self.T + T, out=self.posw[dv])
            emb = self._erows("token_embd.weight", list(toks))
            self.hinT.view(T, m.hc, -1).copy_(emb[:, None, :])
        else:
            self.posw[dv].copy_(torch.arange(self.T, self.T + T))
            self.hinT.copy_(self._erows("token_embd.weight", list(toks)).repeat(1, m.hc))
        if self.pleT is not None:
            if batch_prep:
                r = m.ple_rows(toks, np.asarray(self.ctx, np.int64))
            else:
                ctx = list(self.ctx)
                rows = []
                for t in toks:
                    rows.append(m.ple_rows([t], np.asarray(ctx, np.int64)))
                    ctx = (ctx + [t])[-(m.ple_n - 1):]
                r = np.concatenate(rows)
            self.pleT.copy_(self._erows("per_layer_token_embd.weight", r.reshape(-1)).view(T, -1))
        if self.passmode:
            self.seq_h += 1
        t_win = time.time()
        self.t_prep = getattr(self, "t_prep", 0.0) + t_win - t_in        # the window's host split (drafter log)
        self.gwin.replay()
        t_srv = time.time()
        self.t_launch = t_srv - t_win                 # the replay call's host time (timeline)
        if self.passmode:
            rr = qx_cpu.lib().ma_box_serve_pass(self.boxT_h, m.L, self.boxT_max, self.nsel, H * 4, H * 4, 1,
                                               self.seq_h, self.ma_fn, self.ma_ctx, 60.0)
            t_srv = time.time() - t_srv
            if rr != 0:
                raise RuntimeError("window pass: layer %d failed or timed out" % (-rr - 1))
            if batch_prep:
                # Views stay valid for the lifetime of these captured windows and their mapped mailbox.
                by_size = self._wbuf.setdefault("pick_views", {})
                if T not in by_size:
                    by_size[T] = tuple(self._window_pick_row(l, T) for l in range(m.L))
                picks_of = by_size[T].__getitem__
            else:
                picks_of = lambda l: self._window_pick_row(l, T)       # noqa: E731
            self._note_step("window", T, t_win, t_srv, picks_of)
        t_c = time.time()
        if self.passmode:
            self._fetch_tune(picks_of, T)
            self._cache_step(picks_of)
            self.t_cache = getattr(self, "t_cache", 0.0) + time.time() - t_c   # host work after the window
        self.t_run = getattr(self, "t_run", 0.0) + t_c - t_win
        self._win_toks, self._win_T0, self._ctx_at_window = list(toks), self.T, list(self.ctx)
        self.T += T
        self.ctx = (self.ctx + list(toks))[-(m.ple_n - 1):]
        return self.logitsT, self.hlastT

    def _window_pick_row(self, layer, tokens):
        address = self.boxT_h + layer * self.boxT_off[3] + self.boxT_off[0]
        return np.ctypeslib.as_array(ctypes.cast(address, ctypes.POINTER(ctypes.c_int32)), (tokens * self.nsel,))

    def keep(self, n):
        """keep the first n tokens of the last window (1 <= n <= T): the positions and the conv, delta-rule and
        n-gram states go back to those after token n - 1 (the attention caches need nothing: later positions are
        written again before they are read)"""
        T = len(self._win_toks)
        if n == T:
            return
        tiles = self._wbuf.get("restore_tiles")
        if tiles is None:
            for l in self.S:
                self.S[l].copy_(self.S_hist[l][n - 1])
                self.conv[l].copy_(self.conv_hist[l][n - 1])
            for l in self.plec:
                self.plec[l].copy_(self.plec_hist[l][n - 1])
        else:
            lib().launch(*_st(tiles), "k_window_restore", (len(tiles),), 256, [("p", _p(tiles)), ("i", n - 1)])
            if not getattr(self, "_logged_window_restore", False):
                self.g.log("Flash-Next: batched verification state restore (%d tiles)" % len(tiles))
                self._logged_window_restore = True
        self.T = self._win_T0 + n
        self.ctx = (self._ctx_at_window + self._win_toks[:n])[-(self.m.ple_n - 1):]

    def _cache_step(self, picks_of):
        """the adaptive card cache: this step's picks, then the swaps (between steps, on the card's stream)"""
        caches = {id(c): c for c in self.g.cache_of.values() if c.adapt is not None}
        if not caches:
            return
        if not getattr(self, "ma_noted", False):
            for l in range(self.m.L):
                c = self.g.cache_of.get(l)
                if c is not None and c.adapt is not None:
                    c.note(l, picks_of(l))
        for c in caches.values():
            with torch.cuda.device(c.dv):
                c.after_step(self)

    def load(self, st, *, prefix_key=None):
        """copy a prefill state (new_state() dict, filled by Model.logits) into the static buffers"""
        m = self.m
        # Shared prefill buffers can be overwritten outside load(). The Flash-Next private decode caches cannot.
        if getattr(self.g, "kv_share", False):
            prefix_key = None
        prior = getattr(self, "_main_prefix_key", None)
        self._main_prefix_key = None
        reuse = prefix_key is not None and prior is not None and prior() is prefix_key
        if getattr(self, "fetch", None) is not None:
            self.fetch["qx"] = None                   # the prompt's CPU work is not a decode rate
        T = st["pos"]
        if T + 1 > self.lmax:
            raise ValueError("the decode caches hold %d positions (KINDI_QXG_LMAX)" % self.lmax)
        for l in range(m.L):
            if l in self.kc:
                if reuse:
                    # Decode writes at or after T. Clear tentative rows and the incomplete QSA block.
                    self.kc[l][T:].zero_(); self.vc[l][T:].zero_()
                    if l in self.rk:
                        self.rk[l][T:].zero_(); self.bk[l][T // R.QSA_RATIO:].zero_()
                elif T and st["k"][l].data_ptr() == self.kc[l].data_ptr() and l not in self.rk:
                    continue                         # the state's K/V are views of these caches (qwen35moe kv_share)
                else:
                    shared = (T and st["k"][l].data_ptr() == self.kc[l].data_ptr()
                              and st["v"][l].data_ptr() == self.vc[l].data_ptr()
                              and st["ik"][l].data_ptr() == self.rk[l].data_ptr())
                    if shared:
                        # qwen4exp KINDI_QXG_KVSHARE: the rows are in place; what lies past them (an earlier, longer
                        # sequence's rows) is cleared as the copy below would leave it
                        self.kc[l][T:].zero_()
                        self.vc[l][T:].zero_()
                    else:
                        # (a state partly in these caches: its rows copied out before the caches are cleared)
                        sk, sv = st["k"][l], st["v"][l]
                        si = st["ik"][l] if l in self.rk else None
                        if sk.data_ptr() == self.kc[l].data_ptr() or sv.data_ptr() == self.vc[l].data_ptr() or (
                                si is not None and si.data_ptr() == self.rk[l].data_ptr()):
                            sk, sv = sk.clone(), sv.clone()
                            si = si.clone() if si is not None else None
                        self.kc[l].zero_()
                        self.vc[l].zero_()
                        self.kc[l][:T].copy_(sk)
                        self.vc[l][:T].copy_(sv)
                    if l in self.rk:
                        if shared:
                            self.rk[l][T:].zero_()
                        else:
                            self.rk[l].zero_()
                            self.rk[l][:T].copy_(si)
                        nb, ra = T // R.QSA_RATIO, R.QSA_RATIO
                        self.bk[l].zero_()
                        if nb:
                            p = "blk.%d." % l
                            pooled = st["ik"][l][:nb * ra].view(nb, ra, -1).float().mean(1)
                            bk = self.g._rope(rms(pooled, self.g.vec[p + "indexer.k_norm.weight"], m.eps)[:, None, :],
                                              torch.arange(nb, device=pooled.device) * ra)[:, 0, :]
                            self.bk[l][:nb].copy_(bk)
                if l not in self.rk:
                    continue
            else:
                self.S[l].copy_(st["S"][l])
                self.conv[l].copy_(st["conv"][l])
            if l in self.plec:
                self.plec[l].copy_(st["ple"][l])
        self.T, self.ctx = T, list(st["ids"])
        for dv in self.g.devices:                    # give the prefill's cached blocks back before the graphs
            with torch.cuda.device(dv):              # (on a shared card, VRAM over-commit makes the driver page)
                torch.cuda.empty_cache()
        if self.graphs is None:
            saved = [(l, self.S[l].clone()) for l in self.S] + [(l, self.conv[l].clone()) for l in self.conv]
            # the warm-ups write the attention caches only at the current position and at position 0: keep those
            # rows (a copy of the whole caches is 2x their memory at a long context)
            ra = R.QSA_RATIO
            lo, hi = T - T % ra, min(self.lmax, T + 64)
            spans = [(0, ra), (lo, hi)] if lo >= ra else [(0, hi)]
            savedk = {l: [(a, b, self.kc[l][a:b].clone(), self.vc[l][a:b].clone(),
                           self.rk[l][a:b].clone() if l in self.rk else None,
                           self.bk[l][a // ra:b // ra + 1].clone() if l in self.rk else None) for a, b in spans]
                      for l in self.kc}
            savedp = {l: self.plec[l].clone() for l in self.plec}
            self._capture()                                  # the warm-up runs moved the states: put them back
            for l, t in saved[:len(self.S)]:
                self.S[l].copy_(t)
            for l, t in saved[len(self.S):]:
                self.conv[l].copy_(t)
            for l, spans_l in savedk.items():
                for a, b, k, v, rk, bk in spans_l:
                    self.kc[l][a:b].copy_(k)
                    self.vc[l][a:b].copy_(v)
                    if rk is None:
                        continue
                    self.rk[l][a:b].copy_(rk)
                    self.bk[l][a // ra:a // ra + bk.shape[0]].copy_(bk)
            for l, t in savedp.items():
                self.plec[l].copy_(t)
            for dv in self.g.devices:
                with torch.cuda.device(dv):
                    torch.cuda.empty_cache()
        self._main_prefix_key = weakref.ref(prefix_key) if prefix_key is not None else None
        return reuse

    def step_log(self):
        """the steps since the last call: [(kind, tokens, wall s, CPU-expert s, picks, picks on a card)] (each step
        and window logs itself: the timings and hit rates of every run); the pool's timers restart too"""
        out, self._log = getattr(self, "_log", []), []
        if hasattr(getattr(self.g, "cpu", None), "pool_profile") and not out:
            self.g.cpu.pool_profile()
        return out

    def step_summary(self):
        """a summary of step_log(): ms a token (wall, CPU experts), the card's share of the picks"""
        rows = self.step_log()
        if not rows:
            return {}
        tok = sum(r[1] for r in rows)
        picks = sum(r[4] for r in rows)
        pool = self.g.cpu.pool_profile() if hasattr(getattr(self.g, "cpu", None), "pool_profile") else {}
        out = {"steps": len(rows), "tokens": tok, "ms_per_token": round(1000 * sum(r[2] for r in rows) / tok, 2),
               "cpu_ms_per_token": round(1000 * sum(r[3] for r in rows) / tok, 2),
               "card_hit": round(sum(r[5] for r in rows) / picks, 4) if picks else None, "pool": pool}
        fs = self.fetch_stats()
        if fs is not None:                             # the PCIe share: the picks it took from the CPU
            out["fetch"] = dict(fs, share_of_misses=round(fs["fetched_picks"] / max(1, fs["picks"] - fs["cache"]), 4))
            f = self.fetch
            if f.get("auto"):
                out["fetch"].update(link_gbs=round(f["gbs"], 2), nf_mean=round(float(f["nf"].mean()), 2),
                                    cpu_ms_per_expert=None if f["cpu_ms"] is None else round(f["cpu_ms"], 3))
        return out

    def _note_step(self, kind, ntok, t0, cpu_s, picks_of):
        g, m = self.g, self.m
        picks = hits = 0
        for l in range(m.L):
            ids = np.asarray(picks_of(l)).reshape(-1)
            picks += ids.size
            hits += int((g.slot[l][ids] >= 0).sum())
        wall = time.time() - t0
        self.__dict__.setdefault("_log", []).append((kind, ntok, wall, cpu_s, picks, hits))
        tot = self.__dict__.setdefault("totals", {"steps": 0, "tokens": 0, "wall_s": 0.0, "cpu_s": 0.0, "picks": 0,
                                                  "card_picks": 0})
        tot["steps"] += 1; tot["tokens"] += ntok; tot["wall_s"] += wall; tot["cpu_s"] += cpu_s
        tot["picks"] += picks; tot["card_picks"] += hits

    def _ext_on(self):
        """KINDI_QXG_EXT: the elastic tails get their card memory back before the decode's next replay"""
        g = self.g
        ccs = [cc for cc in set(g.cache_of.values()) if cc.vbuf and not cc.ext_live and not cc.ext_dead]
        if not ccs:
            return
        torch.cuda.synchronize(g.devices[0])
        torch.cuda.empty_cache()
        n = sum(cc.ext_on(self) for cc in ccs)
        if not getattr(self, "_ext_logged", False):
            self._ext_logged = True
            g.log("elastic cache: %d experts in the decode-time tails (%.2f GB free after)" % (
                n, torch.cuda.mem_get_info(g.devices[0])[0] / 1e9))

    def step(self, tok):
        """one token -> its logits [vocab] (on the last card); the state moves one position"""
        t_step = time.time()
        g, m = self.g, self.m
        if self.T + 1 > self.lmax:
            raise ValueError("the decode caches hold %d positions (KINDI_QXG_LMAX)" % self.lmax)
        self._ext_on()
        if getattr(self, "_cardg", None):
            return self._step_cards(tok)
        for dv in g.devices:
            self.pos[dv].fill_(self.T)
        emb = self._erows("token_embd.weight", [tok]).repeat(1, m.hc)
        self.hin[0].copy_(emb)
        if self.ple_emb is not None:
            rows = m.ple_rows([tok], np.asarray(self.ctx, np.int64))
            self.ple_emb.copy_(self._erows("per_layer_token_embd.weight", rows.reshape(-1)).view(1, -1))
        cpu = g.cpu
        cpu_s = 0.0
        if self.passmode:
            from kindi import qx_cpu
            self.seq_h += 1
            self.gpass.replay()
            t_srv = time.time()
            r = qx_cpu.lib().ma_box_serve_pass(self.box_h, m.L, 1, self.nsel, H * 4, H * 4, 1, self.seq_h,
                                               self.ma_fn, self.ma_ctx, 60.0)
            t_srv = time.time() - t_srv
            if r != 0:
                raise RuntimeError("mailbox pass: layer %d failed or timed out" % (-r - 1))
            picks_of = lambda l: np.ctypeslib.as_array(   # noqa: E731
                ctypes.cast(self.box_h + l * self.box_off[3] + self.box_off[0], ctypes.POINTER(ctypes.c_int32)),
                (self.nsel,))
            self._note_step("pass", 1, t_step, t_srv, picks_of)
            self._fetch_tune(picks_of, 1)
            self._cache_step(picks_of)
            self.T += 1
            self.ctx = (self.ctx + [tok])[-(m.ple_n - 1):]
            if self.head2 is not None:
                self._head2_run()
            return self.logits_pass[0]
        for l, (dv, gp, gb, gq) in enumerate(self.graphs):
            with torch.cuda.device(dv):
                if self.hin[l] is not None and l > 0:
                    self.hin[l].copy_(self.hout[l - 1])
                gp.replay()
                need_cpu = cpu is not None and g.hot_count[l] < m.n_exp
                if need_cpu:
                    self.ev[l].record(torch.cuda.current_stream(dv))
                gb.replay()                          # the card's experts run while the CPU does its own
                if need_cpu:
                    self.ev[l].synchronize()
                    ids = self.idx_h[l].numpy()[None, :]
                    hot = (g.slot[l][ids] >= 0)
                    if not hot.all():
                        t0 = time.time()
                        skip = hot.astype(np.uint8)
                        if FAST["tail"] > 0:     # fast mode: missed picks at rank >= tail dropped, rows zero
                            drop = ~hot[0] & (np.arange(hot.shape[1]) >= FAST["tail"])
                            skip[0, drop] = 1
                            self.cold_h[l].numpy()[0, drop] = 0.0
                        cpu.forward_parts(l, self.x_h[l].numpy(), ids, skip, self.cold_h[l].numpy())
                        g.times["cpu_experts"] += time.time() - t0
                        cpu_s += time.time() - t0
                    if self.coldsum:
                        # the CPU's slots summed in slot order (acc = acc + w * value, fp32), one row to the card
                        acc = np.zeros(H, np.float32)
                        w, rows = self.top_h[l].numpy(), self.cold_h[l].numpy()[0]
                        for s_ in np.nonzero(~hot[0])[0]:
                            acc = acc + np.float32(w[s_]) * rows[s_]
                        self.csum_h[l].numpy()[0] = acc
                        self.csum[l].copy_(self.csum_h[l], non_blocking=True)
                    else:
                        # the CPU's rows go to the card in one copy: from its first to its last slot (the card's
                        # own rows in between are not read)
                        cs = np.nonzero(~hot[0])[0]
                        if len(cs):
                            a_, b_ = int(cs[0]), int(cs[-1]) + 1
                            self.coldp[l][a_:b_].copy_(self.cold_h[l][0][a_:b_], non_blocking=True)
                gq.replay()
        with torch.cuda.device(g.devices[-1]):
            if self.hhead is not self.hout[m.L - 1]:
                self.hhead.copy_(self.hout[m.L - 1])
            self.ghead.replay()
        self._note_step("step", 1, t_step, cpu_s, lambda l: self.idx_h[l].numpy())
        self._cache_step(lambda l: self.idx_h[l].numpy())
        self.T += 1
        self.ctx = (self.ctx + [tok])[-(m.ple_n - 1):]
        return self.logits[0]
