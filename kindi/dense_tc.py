"""Prompt products of the dense engine on int8 tensor cores: the activations go to int8 runs of 32 (one scale for each), the
weights stay in the file's Q4_K / Q6_K blocks, and the prompt kernels of the K-quant engine (nbq_mm.cu, compiled here from
the same source) do 128 rows x 128 tokens a block with mma.sync m16n8k32 (Ampere and later). Pascal to Turing (sm_61-75)
run the same GEMM with dp4a in place of the int8 MMA (NBQ_SIMT, as the K-quant engine's Volta mode): the same int32 dots,
so the same output; the n <= 8 check pass of speculative decoding (nbq_tcv) stays sm_80+. Other cards, other quant types
and the decode path keep the fp16 route (dequantize to fp16, cuBLAS)."""
import os

import numpy as np
import torch

NULL = np.uint64(0)
_mod = {}
_MM = {12: "nbq_mm_q4k", 14: "nbq_mm_q6k"}
_TCV = {12: "nbq_tcv_q4k", 14: "nbq_tcv_q6k"}


def _cc():
    a, b = torch.cuda.get_device_capability()
    return a * 10 + b


def simt():
    """sm_61-75: the prompt GEMMs on dp4a tiles, opt-in (KINDI_DENSE_SIMT=1). Off by default: on the GTX 1080 (2026-12-11)
    the dp4a tiles ran at 2.3-3.9 TOPS against 5-7 TFLOPS for the fp16 cuBLAS route, and prompts past about 1536 tokens
    gave wrong logits through this chunk path (tools/dense_tc_long_check.py), so sm_61-75 keep the fp16 route"""
    return 61 <= _cc() < 80 and os.environ.get("KINDI_DENSE_SIMT", "0") == "1"


def enabled():
    """the int8 prompt GEMMs run here (int8 tensor cores, or dp4a tiles on sm_61-75)"""
    if os.environ.get("KINDI_DENSE_TC", "1") == "0" or not torch.cuda.is_available():
        return False
    return _cc() >= 80 or simt()


def check_pass():
    """the n <= 8 products (nbq_tcv: speculative decoding's check pass) run here: int8 tensor cores only"""
    return enabled() and _cc() >= 80


def _module():
    import cupy as cp
    from . import nanbeige as nb
    dev = torch.cuda.current_device()
    if dev not in _mod:
        src = nb.source()                     # (nbq.cu brings __dp4a as the instruction itself: PyTorch's NVRTC lacks its definition)
        tc = _cc() >= 80
        m = nb.module(cp, src) if tc else nb.module(cp, src, tc=False, extra=("-DNBQ_SIMT=1",))
        f = {n: m.get_function(n) for n in ("nbq_q8_rows", "nbq_repack_q6k", "nbq_add_rms_q8_rows", "nbq_swiglu_q8_rows") + tuple(_MM.values())
             + (("nbq_tcv_sum",) + tuple(_TCV.values()) if tc else ())}
        for n in _MM.values():
            nb._smem(cp, f[n], nb.GEMM_SMEM)
        _mod[dev] = (nb, f)
    return _mod[dev]


def _stream():
    import cupy as cp
    return cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)


def usable(ty, cols):
    return ty in _MM and cols % 256 == 0 and enabled()


_Q6 = {}                    # device -> (body, d): the scratch of the Q6_K repacks done at each use
_Q6_FROZEN = set()          # devices where a captured graph holds the scratch's address: it may not move any more


def freeze_q6():
    _Q6_FROZEN.add(torch.cuda.current_device())


def reserve_q6(nblk):
    """make the Q6_K repack scratch of this card hold nblk blocks (before a graph that repacks into it is captured)"""
    dev = torch.cuda.current_device()
    have = _Q6.get(dev)
    if have is None or have[1].numel() < nblk:
        if torch.cuda.is_current_stream_capturing() or (have is not None and dev in _Q6_FROZEN):
            raise RuntimeError("dense_tc: the Q6_K scratch must be reserved before a graph capture")
        _Q6[dev] = (torch.empty(nblk * 208, dtype=torch.uint8, device="cuda"), torch.empty(nblk, dtype=torch.float16, device="cuda"))
    return _Q6[dev]


def prepare(q):
    """the arrays the prompt kernel reads for a QMatrix (Q4_K: the file's blocks; Q6_K: the 208-byte body and the fp16 d).
    A Q6_K matrix is repacked at each use into one scratch of the card (about 1 ms a GB, against a prompt chunk of hundreds
    of ms) instead of keeping a second copy of every Q6_K matrix (1.3 GB for Llama 3.1 8B Q4_K_M). A matrix marked
    q.tc_keep (the head of a check pass) keeps its own copy. The repack and the product that reads it go to the same
    stream, so one scratch serves every matrix in turn; KINDI_DENSE_Q6_KEEP=1 keeps a copy of each (the old layout)."""
    if getattr(q, "_tc", None) is not None:
        return q._tc
    from . import dense_q
    if q.ty != 14:
        q._tc = (q.raw, q.raw)
        return q._tc
    nblk = q.rows * q.cols // 256
    if getattr(q, "tc_keep", False) or os.environ.get("KINDI_DENSE_Q6_KEEP") == "1":
        body = torch.empty(nblk * 208, dtype=torch.uint8, device=q.raw.device)
        d = torch.empty(nblk, dtype=torch.float16, device=q.raw.device)
    else:
        body, d = reserve_q6(nblk)
    _, f = _module()
    with _stream():
        f["nbq_repack_q6k"](((nblk + 7) // 8,), (32, 8), (dense_q._cu(q.raw), dense_q._cu(body), dense_q._cu(d), np.int64(nblk)))
    if getattr(q, "tc_keep", False) or os.environ.get("KINDI_DENSE_Q6_KEEP") == "1":
        q._tc = (body, d)
    return body, d


def mm(q, x):
    """x (T, cols) fp32 -> (T, rows) fp32 through int8 tensor cores"""
    from . import dense_q
    nb, f = _module()
    T = x.shape[0]
    body, d = prepare(q)
    x = x.contiguous().float()
    xq = torch.empty(T, q.cols, dtype=torch.int8, device=x.device)
    xs = torch.empty(T, q.cols // 32, dtype=torch.float32, device=x.device)
    y = torch.empty(T, q.rows, dtype=torch.float32, device=x.device)
    cu = dense_q._cu
    with _stream():
        f["nbq_q8_rows"](((q.cols // 32 + 7) // 8, T), (256,), (cu(x), np.int32(q.cols), cu(xq), cu(xs)))
        nblk = (q.rows + 127) // 128
        f[_MM[q.ty]]((nblk, (T + 127) // 128), (256,), (
            cu(body), cu(d), np.int32(q.rows), np.int32(0), NULL, NULL, np.int32(0), np.int32(0), NULL, NULL, np.int32(0),
            np.int32(0), cu(xq), cu(xs), cu(y), np.int32(q.cols), np.int32(T), np.int32(q.rows)), shared_mem=nb.GEMM_SMEM)
    return y


def quant(xc, cols, T, xq_c, xs_c):
    """fp32 rows (T, cols) -> int8 runs of 32 and their scales, into fixed buffers (rows of the buffers' own width)"""
    _, f = _module()
    with _stream():
        f["nbq_q8_rows"](((cols // 32 + 7) // 8, T), (256,), (xc, np.int32(cols), xq_c, xs_c))


def gemm(q, xq_c, xs_c, yc, T, ldy):
    """y[t * ldy + r] = W[r] . x[t] for the T quantized rows (a graph-safe launch: no allocation)"""
    from . import dense_q
    nb, f = _module()
    body, d = prepare(q)
    with _stream():
        f[_MM[q.ty]](((q.rows + 127) // 128, (T + 127) // 128), (256,), (
            dense_q._cuc(body), dense_q._cuc(d), np.int32(q.rows), np.int32(0), NULL, NULL, np.int32(0), np.int32(0), NULL, NULL,
            np.int32(0), np.int32(0), xq_c, xs_c, yc, np.int32(q.cols), np.int32(T), np.int32(ldy)), shared_mem=nb.GEMM_SMEM)


def add_rms_q8(xc, addc, wc, T, cols, eps, xq_c, xs_c):
    """x += add (when add is given), then x -> RMS norm * w -> int8 runs: one launch (the layer's norm and the Q8 conversion)"""
    _, f = _module()
    with _stream():
        f["nbq_add_rms_q8_rows"]((T,), (1024,), (xc, NULL if addc is None else addc, wc, np.int32(cols), np.float32(eps), xq_c, xs_c))


def swiglu_q8(guc, ff, T, xq_c, xs_c):
    """gu rows (gate | up) -> SiLU(gate) * up -> int8 runs"""
    _, f = _module()
    with _stream():
        f["nbq_swiglu_q8_rows"](((ff // 32 + 7) // 8, T), (256,), (guc, np.int32(ff), xq_c, xs_c))


def tcv(q, xq_c, xs_c, yc, n, ldy, part):
    """y[t * ldy + r] = W[r] . x[t] for n <= 8 quantized rows (the check pass of speculative decoding: the weights are read
    once for all n tokens). part: a torch float32 scratch (ns * 8 * rows) or None; returns the scratch size it needs"""
    if not check_pass():
        raise RuntimeError("the n <= 8 int8 products need int8 tensor cores (sm_80+)")
    from . import dense_q
    nb, f = _module()
    body, d = prepare(q)
    tiles = (q.rows + 15) // 16
    want = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count * 24
    ns = max(1, min((want + tiles - 1) // tiles, q.cols // 32 // 16))
    if ns > 1 and (part is None or part.numel() < ns * 8 * q.rows):
        return ns * 8 * q.rows
    pc = dense_q._cuc(part) if ns > 1 else NULL
    with _stream():
        f[_TCV[q.ty]](((tiles + 3) // 4, ns), (128,), (dense_q._cuc(body), dense_q._cuc(d), xq_c, xs_c, yc, np.int32(q.rows),
                                                      np.int32(q.cols), np.int32(n), np.int32(ldy), np.int32(0), pc))
        if ns > 1:
            f["nbq_tcv_sum"](((q.rows + 255) // 256, n), (256,), (pc, np.int32(ns), np.int32(q.rows), np.int32(n), yc, np.int32(ldy), np.int32(0)))
    return 0
