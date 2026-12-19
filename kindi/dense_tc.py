"""Prompt products of the dense engine on int8 tensor cores: the activations go to int8 runs of 32 (one scale for each), the
weights stay in the file's Q4_K / Q5_K / Q6_K blocks, and the prompt kernels of the K-quant engine (nbq_mm.cu, compiled here from
the same source) do 128 rows x 128 tokens a block with mma.sync m16n8k32 (Ampere and later). Pascal to Turing (sm_61-75)
run the same GEMM with dp4a in place of the int8 MMA (NBQ_SIMT, as the K-quant engine's Volta mode): the same int32 dots,
so the same output; the n <= 8 check pass of speculative decoding (nbq_tcv) stays sm_80+. Other cards, other quant types
and the decode path keep the fp16 route (dequantize to fp16, cuBLAS)."""
import os

import numpy as np
import torch

NULL = np.uint64(0)
_mod = {}
_MM = {12: "nbq_mm_q4k", 13: "nbq_mm_q5k", 14: "nbq_mm_q6k"}
MMP_SMEM = 2 * (2 * 128 * 144 + 128 * 8 * 4 + 3 * 128 * 4 * 4)      # nbq_mmp.cu: the two stages of the pipelined GEMM


def _mmp():
    """the pipelined prompt GEMMs (nbq_mmp.cu, bit-identical output): sm_80+, opt-in with KINDI_DENSE_MMP=1 (no faster than nbq_mm on the 3080, 12-12)"""
    return _cc() >= 80 and os.environ.get("KINDI_DENSE_MMP", "0") == "1"


def _gemm_kernel(name):
    """(kernel name, dynamic shared memory) for an nbq_mm_* product name"""
    if _mmp() and name != "nbq_mm_q5k":                  # (nbq_mmp.cu has no Q5_K kernel)
        return name.replace("nbq_mm_", "nbq_mmp_"), MMP_SMEM
    from . import nanbeige as nb
    return name, nb.GEMM_SMEM
_TCV = {12: "nbq_tcv_q4k", 13: "nbq_tcv_q5k", 14: "nbq_tcv_q6k"}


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
        if tc:
            src += "".join("#define %s %s\n" % (k, os.environ[k]) for k in ("MMP_PF", "MMP_UNROLL") if os.environ.get(k))
            src += open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nbq_mmp.cu"), encoding="utf-8").read()
        src += MV_SRC
        m = nb.module(cp, src) if tc else nb.module(cp, src, tc=False, extra=("-DNBQ_SIMT=1",))
        f = {n: m.get_function(n) for n in ("nbq_q8_rows", "nbq_repack_q6k", "nbq_add_rms_q8_rows", "nbq_swiglu_q8_rows", "nbq_mm_q4k_q6k",
                                            "nbq_mv_q4k", "nbq_mv_q5k", "dense_mv_q4k", "dense_mv_q6k", "dense_geglu_q8_rows", "dense_rms_rows") + tuple(_MM.values())
             + (("nbq_tcv_sum",) + tuple(_TCV.values()) if tc else ())}
        for n in tuple(_MM.values()) + ("nbq_mm_q4k_q6k",):
            nb._smem(cp, f[n], nb.GEMM_SMEM)
        if tc:
            for n in ("nbq_mmp_q4k", "nbq_mmp_q6k", "nbq_mmp_q4k_q6k"):
                f[n] = m.get_function(n)
                nb._smem(cp, f[n], MMP_SMEM)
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
    """the arrays the prompt kernel reads for a QMatrix (Q4_K, Q5_K: the file's blocks; Q6_K: the 208-byte body and the fp16 d).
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


# One token, a Q6_K matrix in the file's own 210-byte blocks (2-byte aligned: 16-bit loads) against an input in int8 runs of
# 32 (quant()). Block layout (GGUF): ql[128], qh[64], int8 scales[16], fp16 d. Weight 128 h + 32 j + l of a block is
# d * sc[8 h + 2 j + l / 16] * (q - 32), q = 4 low bits of ql[64 h + 32 (j & 1) + l] (high nibble for j >= 2) and bits 2 j,
# 2 j + 1 of qh[32 h + l]; run g of the input = block g / 8, sub-run g % 8 = 4 h + j. One warp a row, lane l takes runs
# l, l + 32, ...
MV_SRC = r"""
__device__ __forceinline__ unsigned int dmv_ld32(const unsigned char* p) {     /* 2-byte aligned, read-only cache */
    return (unsigned int)__ldg((const unsigned short*)p) | ((unsigned int)__ldg((const unsigned short*)(p + 2)) << 16);
}
// One token, a Q4_K matrix in the file's 144-byte blocks against an input in int8 runs of 32: eight lanes a block, each a
// 16-byte read-only load of the nibbles (bytes 32 j + 16 h .. + 15: the low nibbles are values 16 h .. of sub-block 2 j,
// the high nibbles the same values of sub-block 2 j + 1) and two 16-byte loads of the input; four blocks a warp at a time.
// Block (GGUF): fp16 d, fp16 dmin, 12 bytes of 6-bit sub-scales and mins, 128 bytes of nibbles; weight = d sc q - dmin m.
// Every load goes through the read-only cache (Pascal does not keep plain global loads in L1).
extern "C" __global__ void __launch_bounds__(256) dense_mv_q4k(const unsigned char* __restrict__ w,
        const signed char* __restrict__ xq, const float* __restrict__ xs, float* y, const float* add, int rows, int cols) {
    const int lane = threadIdx.x & 31, nb = cols >> 8;
    const int g = lane & 7, j = g >> 1, h = g & 1, sb0 = lane >> 3;
    for (int r = blockIdx.x * 8 + (threadIdx.x >> 5); r < rows; r += gridDim.x * 8) {
        const unsigned char* row = w + (size_t)r * nb * 144;
        float acc = 0.0f;
#pragma unroll 2
        for (int sb = sb0; sb < nb; sb += 4) {
            const unsigned char* b = row + (size_t)sb * 144;
            const uint4 qv = __ldg(reinterpret_cast<const uint4*>(b + 16 + 32 * j + 16 * h));
            const signed char* xb = xq + (size_t)sb * 256 + 64 * j + 16 * h;
            const int4 xl = __ldg(reinterpret_cast<const int4*>(xb)), xh = __ldg(reinterpret_cast<const int4*>(xb + 32));
            const float2 s2 = __ldg(reinterpret_cast<const float2*>(xs + sb * 8 + 2 * j));
            const unsigned int dd = __ldg(reinterpret_cast<const unsigned int*>(b));
            const unsigned int s0 = __ldg(reinterpret_cast<const unsigned int*>(b + 4)),
                               s1 = __ldg(reinterpret_cast<const unsigned int*>(b + 8)),
                               s2w = __ldg(reinterpret_cast<const unsigned int*>(b + 12));
            const unsigned int sc[12] = {s0 & 255u, (s0 >> 8) & 255u, (s0 >> 16) & 255u, s0 >> 24,
                                         s1 & 255u, (s1 >> 8) & 255u, (s1 >> 16) & 255u, s1 >> 24,
                                         s2w & 255u, (s2w >> 8) & 255u, (s2w >> 16) & 255u, s2w >> 24};
            int scl, ml, sch, mh;
            {   /* sub-blocks 2 j and 2 j + 1: 6-bit scale and min (the GGUF packing of the 12 bytes) */
                const int a = 2 * j, c = 2 * j + 1;
                scl = a < 4 ? (int)(sc[a] & 63u) : (int)((sc[a + 4] & 15u) | ((sc[a - 4] >> 6) << 4));
                ml  = a < 4 ? (int)(sc[a + 4] & 63u) : (int)((sc[a + 4] >> 4) | ((sc[a] >> 6) << 4));
                sch = c < 4 ? (int)(sc[c] & 63u) : (int)((sc[c + 4] & 15u) | ((sc[c - 4] >> 6) << 4));
                mh  = c < 4 ? (int)(sc[c + 4] & 63u) : (int)((sc[c + 4] >> 4) | ((sc[c] >> 6) << 4));
            }
            const unsigned int qw[4] = {qv.x, qv.y, qv.z, qv.w};
            const int xlw[4] = {xl.x, xl.y, xl.z, xl.w}, xhw[4] = {xh.x, xh.y, xh.z, xh.w};
            int sl = 0, sh = 0, sxl = 0, sxh = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                sl = __dp4a((int)(qw[k] & 0x0f0f0f0fu), xlw[k], sl);
                sh = __dp4a((int)((qw[k] >> 4) & 0x0f0f0f0fu), xhw[k], sh);
                sxl = __dp4a(0x01010101, xlw[k], sxl);
                sxh = __dp4a(0x01010101, xhw[k], sxh);
            }
            const float d = __half2float(__ushort_as_half((unsigned short)(dd & 0xffffu)));
            const float dm = __half2float(__ushort_as_half((unsigned short)(dd >> 16)));
            acc = __fmaf_rn(s2.x, d * (float)(scl * sl) - dm * (float)(ml * sxl), acc);
            acc = __fmaf_rn(s2.y, d * (float)(sch * sh) - dm * (float)(mh * sxh), acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) y[r] = add ? add[r] + acc : acc;
    }
}
extern "C" __global__ void __launch_bounds__(256) dense_mv_q6k(const unsigned char* w, const int* xq, const float* xs,
                                                               float* y, const float* add, int rows, int cols) {
    const int lane = threadIdx.x & 31, nb = cols >> 8;
    for (int r = blockIdx.x * 8 + (threadIdx.x >> 5); r < rows; r += gridDim.x * 8) {
        const unsigned char* row = w + (size_t)r * nb * 210;
        float acc = 0.0f;
#pragma unroll 2
        for (int g = lane; g < nb * 8; g += 32) {
            const unsigned char* b = row + (size_t)(g >> 3) * 210;
            const int sub = g & 7, h = sub >> 2, j = sub & 3;
            const unsigned char* ql = b + 64 * h + 32 * (j & 1);
            const unsigned char* qh = b + 128 + 32 * h;
            const int shl = 4 * (j >> 1), shh = 2 * j;
            const int4* xp = reinterpret_cast<const int4*>(xq + 8 * g);
            const int4 a = __ldg(xp), c = __ldg(xp + 1);
            const int xa[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
            int lo = 0, hi = 0;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const unsigned int q = ((dmv_ld32(ql + 4 * k) >> shl) & 0x0f0f0f0fu) |
                                       (((dmv_ld32(qh + 4 * k) >> shh) & 0x03030303u) << 4);
                const int v = (int)__vsub4(q, 0x20202020u);
                if (k < 4) lo = __dp4a(v, xa[k], lo); else hi = __dp4a(v, xa[k], hi);
            }
            const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b + 208))));
            const unsigned short scw = __ldg(reinterpret_cast<const unsigned short*>(b + 192 + 8 * h + 2 * j));
            const float sc0 = (float)(signed char)(scw & 255u), sc1 = (float)(signed char)(scw >> 8);
            acc = __fmaf_rn(__ldg(xs + g), d * __fmaf_rn(sc1, (float)hi, sc0 * (float)lo), acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) y[r] = add ? add[r] + acc : acc;
    }
}
/* Gemma: GeGLU (tanh GELU of the gate times up) of gu [nt][2n] -> int8 runs [nt][n]; grid (n / 256, nt) */
extern "C" __global__ void dense_geglu_q8_rows(const float* gu, int n, signed char* xq, float* xs) {
    int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    if (g >= n / 32) return;
    const float* p = gu + (size_t)t * 2 * n;
    int i = 32 * g + lane;
    float a = p[i], b = p[n + i];
    float ge = 0.5f * a * (1.f + tanhf(0.7978845608028654f * (a + 0.044715f * a * a * a)));
    nbq_q8_run(ge * b, g, lane, xq + (size_t)t * n, xs + (size_t)t * (n / 32));
}
/* Gemma: the norm after a sub-layer, in place: x[t] = RMS-norm(x[t]) * w; one block of 1024 a row */
extern "C" __global__ void __launch_bounds__(1024) dense_rms_rows(float* x, const float* w, int n, float eps) {
    __shared__ float red[32];
    float* r = x + (size_t)blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += r[i] * r[i];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        ss = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (threadIdx.x == 0) red[0] = ss;
    }
    __syncthreads();
    const float scale = rsqrtf(red[0] / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) r[i] = __fmul_rn(__fmul_rn(scale, r[i]), w[i]);
}
"""


def mvq_ok():
    """one-token Q4_K products from int8 inputs (dp4a, nbq_mv_q4k) in the dense decoder; KINDI_DENSE_MVQ=0: fp32 inputs"""
    return _cc() >= 61 and os.environ.get("KINDI_DENSE_MVQ", "1") != "0"


MVQ_TYPES = (12, 14)


def mv_q(q, xq_c, xs_c, yc, add):
    """y = W x (or y += W x with add) for one token whose input is in int8 runs (quant(): xq_c, xs_c); Q4_K, Q5_K or Q6_K"""
    _, f = _module()
    with _stream():
        if q.ty == 12 and os.environ.get("KINDI_DENSE_MVQ_KERNEL", "dense") == "dense":
            f["dense_mv_q4k"](((q.rows + 7) // 8,), (256,), (q._raw_cu, xq_c, xs_c, yc, yc if add else NULL,
                                                             np.int32(q.rows), np.int32(q.cols)))
        elif q.ty == 12:
            f["nbq_mv_q4k"](((q.rows + 7) // 8,), (256,), (q._raw_cu, q._raw_cu, xq_c, xs_c, yc, yc if add else NULL,
                                                           np.int32(q.rows), np.int32(q.cols)))
        elif q.ty == 13:
            f["nbq_mv_q5k"](((q.rows + 7) // 8,), (256,), (q._raw_cu, q._raw_cu, xq_c, xs_c, yc, yc if add else NULL,
                                                           np.int32(q.rows), np.int32(q.cols)))
        else:
            f["dense_mv_q6k"](((q.rows + 7) // 8,), (256,), (q._raw_cu, xq_c, xs_c, yc, yc if add else NULL,
                                                             np.int32(q.rows), np.int32(q.cols)))


def gemm(q, xq_c, xs_c, yc, T, ldy):
    """y[t * ldy + r] = W[r] . x[t] for the T quantized rows (a graph-safe launch: no allocation)"""
    from . import dense_q
    nb, f = _module()
    body, d = prepare(q)
    kn, sm = _gemm_kernel(_MM[q.ty])
    with _stream():
        f[kn](((q.rows + 127) // 128, (T + 127) // 128), (256,), (
            dense_q._cuc(body), dense_q._cuc(d), np.int32(q.rows), np.int32(0), NULL, NULL, np.int32(0), np.int32(0), NULL, NULL,
            np.int32(0), np.int32(0), xq_c, xs_c, yc, np.int32(q.cols), np.int32(T), np.int32(ldy)), shared_mem=sm)


_MULTI = {(12, 12, 12): "nbq_mm_q4k", (12, 12, 14): "nbq_mm_q4k_q6k", (12, 12): "nbq_mm_q4k"}   # (at most one Q6_K: the
# repack scratch holds one matrix)


def multi_ok(ws):
    """the matrices ws (2 or 3, the same columns) go to one launch (q/k/v, gate/up): more blocks per wave than three small
    launches (a K or V product alone is 32 blocks on a card of 68 SMs)"""
    return (len(ws) in (2, 3) and tuple(w.ty for w in ws) in _MULTI and len({w.cols for w in ws}) == 1
            and os.environ.get("KINDI_DENSE_MULTI", "1") != "0")


def gemm_multi(ws, offs, xq_c, xs_c, yc, T, ldy):
    """y[t * ldy + offs[i] + r] = W_i[r] . x[t] for the 2 or 3 matrices ws in one launch (the same arithmetic per matrix)"""
    from . import dense_q
    nb, f = _module()
    args, nblk = [], 0
    for i in range(3):
        if i < len(ws):
            body, d = prepare(ws[i])
            args += [dense_q._cuc(body), dense_q._cuc(d), np.int32(ws[i].rows), np.int32(offs[i])]
            nblk += (ws[i].rows + 127) // 128
        else:
            args += [NULL, NULL, np.int32(0), np.int32(0)]
    kn, sm = _gemm_kernel(_MULTI[tuple(w.ty for w in ws)])
    with _stream():
        f[kn]((nblk, (T + 127) // 128), (256,), tuple(args) + (
            xq_c, xs_c, yc, np.int32(ws[0].cols), np.int32(T), np.int32(ldy)), shared_mem=sm)


def add_rms_q8(xc, addc, wc, T, cols, eps, xq_c, xs_c):
    """x += add (when add is given), then x -> RMS norm * w -> int8 runs: one launch (the layer's norm and the Q8 conversion)"""
    _, f = _module()
    with _stream():
        f["nbq_add_rms_q8_rows"]((T,), (1024,), (xc, NULL if addc is None else addc, wc, np.int32(cols), np.float32(eps), xq_c, xs_c))


def swiglu_q8(guc, ff, T, xq_c, xs_c, gelu=False):
    """gu rows (gate | up) -> SiLU(gate) * up (gelu: tanh GELU, Gemma's GeGLU) -> int8 runs"""
    _, f = _module()
    with _stream():
        f["dense_geglu_q8_rows" if gelu else "nbq_swiglu_q8_rows"](((ff // 32 + 7) // 8, T), (256,), (guc, np.int32(ff), xq_c, xs_c))


def rms_rows(xc, wc, T, cols, eps):
    """x[t] = RMS-norm(x[t]) * w in place for T rows (Gemma's norms after the attention and the FFN)"""
    _, f = _module()
    with _stream():
        f["dense_rms_rows"]((T,), (1024,), (xc, wc, np.int32(cols), np.float32(eps)))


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
