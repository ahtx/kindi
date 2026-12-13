"""One-token decode of the dense families as a single CUDA graph (kindi.dense_ref.DenseRef on a card).

A step is the embedding of the token, then per layer: RMS norm, the q/k/v products, (bias,) q/k norm, rotary and the K/V
store, attention over the cache, the output product added into the residual stream, RMS norm, gate/up products,
SwiGLU or GeGLU, the down product added into the residual stream (Gemma: a norm after the attention and after the FFN
output); then the final norm, the output product, the soft cap (Gemma 2) and the arg-max. All of it runs on buffers of
fixed addresses, with the token and the position in a device array, so the whole step is one graph launch.

Matrices are the engine's: Q4_K / Q6_K / Q8_0 blocks (kindi/dense_q.py) or dense fp16. The K/V cache is fp16,
(kv head, position, dim), the one the prompt path of DenseRef fills. Attention is one block a head, online softmax over
the keys (a window for the local layers, the soft cap for Gemma 2)."""
import math
import os

import numpy as np
import torch

from . import dense_q

SRC = r"""
#include <cuda_fp16.h>
typedef unsigned char u8;

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float block_sum(float v, float* red) {      // red: 32 floats of shared memory
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    v = (l < (blockDim.x >> 5)) ? red[l] : 0.f;
    return warp_sum(v);
}

// split attention for decode steps and check passes: a block is one K/V head (its REP query heads share every key and
// value load), one token (blockIdx.y) and one chunk of ch keys (blockIdx.z); 4 warps, 8 halves a lane, G = HD / 8 lanes
// a key, 32 / G keys a warp at a time. Each block leaves (max, sum, unnormalized output) per query head in part;
// k_attn_merge combines the chunks in a fixed order. The chunks are fixed by absolute position, so a token gets the same
// sums in a decode step and in a check pass. Blocks of chunks outside [window start, pos] return at once.
template <int HD, int REP>
__device__ __forceinline__ void attn_part(const float* q, const __half* kc, const __half* vc, float* part, const int* in,
                                          int nh, int cap, float scale, int window, float softcap, int ch, int nch) {
    constexpr int G = HD / 8, KPW = 32 / G;
    __shared__ float sm[4][REP], sl[4][REP];
    __shared__ float sacc[4][REP][HD];
    const int kh = blockIdx.x, t = blockIdx.y, c = blockIdx.z;
    const int pos = in[8] + t;
    const int start = (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
    const int lo = max(c * ch, start), hi = min((c + 1) * ch, pos + 1);
    if (lo >= hi) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, sub = lane / G, gl = lane % G;
    float qr[REP][8], acc[REP][8], m[REP], l[REP];
#pragma unroll
    for (int r = 0; r < REP; r++) {
        const float* qq = q + ((size_t)t * nh + kh * REP + r) * HD + gl * 8;
#pragma unroll
        for (int e = 0; e < 8; e++) { qr[r][e] = qq[e] * scale; acc[r][e] = 0.f; }
        m[r] = -1e30f; l[r] = 0.f;
    }
    const __half* kb = kc + (size_t)kh * cap * HD + gl * 8;
    const __half* vb = vc + (size_t)kh * cap * HD + gl * 8;
    for (int base = lo + warp * KPW; base < hi; base += 4 * KPW) {
        const int tt = base + sub;
        const bool ok = tt < hi;
        uint4 kr = make_uint4(0, 0, 0, 0), vr = make_uint4(0, 0, 0, 0);
        if (ok) { kr = *(const uint4*)(kb + (size_t)tt * HD); vr = *(const uint4*)(vb + (size_t)tt * HD); }
        float kf[8], vf[8];
        const __half2* k2 = (const __half2*)&kr;
        const __half2* v2 = (const __half2*)&vr;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 a = __half22float2(k2[i]), b = __half22float2(v2[i]);
            kf[2 * i] = a.x; kf[2 * i + 1] = a.y; vf[2 * i] = b.x; vf[2 * i + 1] = b.y;
        }
#pragma unroll
        for (int r = 0; r < REP; r++) {
            float s = 0.f;
#pragma unroll
            for (int e = 0; e < 8; e++) s += qr[r][e] * kf[e];
#pragma unroll
            for (int o = G / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (!ok) continue;
            if (softcap > 0.f) s = softcap * tanhf(s / softcap);
            const float mn = fmaxf(m[r], s);
            const float a = __expf(m[r] - mn), p = __expf(s - mn);
            l[r] = l[r] * a + p;
#pragma unroll
            for (int e = 0; e < 8; e++) acc[r][e] = acc[r][e] * a + p * vf[e];
            m[r] = mn;
        }
    }
#pragma unroll
    for (int o = G; o < 32; o <<= 1) {                            // the key slots of a warp, merged
#pragma unroll
        for (int r = 0; r < REP; r++) {
            const float mo = __shfl_xor_sync(0xffffffffu, m[r], o), lo2 = __shfl_xor_sync(0xffffffffu, l[r], o);
            const float M = fmaxf(m[r], mo), a = __expf(m[r] - M), b = __expf(mo - M);
            l[r] = l[r] * a + lo2 * b;
#pragma unroll
            for (int e = 0; e < 8; e++) acc[r][e] = acc[r][e] * a + __shfl_xor_sync(0xffffffffu, acc[r][e], o) * b;
            m[r] = M;
        }
    }
    if (sub == 0) {
#pragma unroll
        for (int r = 0; r < REP; r++) {
#pragma unroll
            for (int e = 0; e < 8; e++) sacc[warp][r][gl * 8 + e] = acc[r][e];
            if (gl == 0) { sm[warp][r] = m[r]; sl[warp][r] = l[r]; }
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < REP * HD; idx += blockDim.x) {
        const int r = idx / HD, i = idx % HD;
        float M = -1e30f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, sm[w][r]);
        float L = 0.f, o = 0.f;
        for (int w = 0; w < 4; w++) { const float f = __expf(sm[w][r] - M); L += sl[w][r] * f; o += sacc[w][r][i] * f; }
        float* pp = part + (((size_t)t * nh + kh * REP + r) * nch + c) * (HD + 2);
        if (i == 0) { pp[0] = M; pp[1] = L; }
        pp[2 + i] = o;
    }
}

#define ATTN_PART(HD, REP) extern "C" __global__ void __launch_bounds__(128) k_attn_part_##HD##_##REP( \
    const float* q, const __half* kc, const __half* vc, float* part, const int* in, int nh, int cap, float scale, \
    int window, float softcap, int ch, int nch) { attn_part<HD, REP>(q, kc, vc, part, in, nh, cap, scale, window, softcap, ch, nch); }
ATTN_PART(64, 1) ATTN_PART(64, 2) ATTN_PART(64, 4) ATTN_PART(64, 8)
ATTN_PART(128, 1) ATTN_PART(128, 2) ATTN_PART(128, 4) ATTN_PART(128, 8)
ATTN_PART(256, 1) ATTN_PART(256, 2) ATTN_PART(256, 4) ATTN_PART(256, 8)

extern "C" {

// the chunks of k_attn_part for query head blockIdx.x of token blockIdx.y, combined in chunk order
__global__ void k_attn_merge(const float* part, float* out, const int* in, int nh, int hd, int ch, int nch, int window) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int pos = in[8] + t;
    const int start = (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
    const int c0 = start / ch, c1 = pos / ch;
    const float* p = part + ((size_t)t * nh + h) * nch * (hd + 2);
    float M = -1e30f;
    for (int c = c0; c <= c1; c++) M = fmaxf(M, p[(size_t)c * (hd + 2)]);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float L = 0.f, o = 0.f;
        for (int c = c0; c <= c1; c++) {
            const float* pc = p + (size_t)c * (hd + 2);
            const float f = __expf(pc[0] - M);
            L += pc[1] * f; o += pc[2 + i] * f;
        }
        out[((size_t)t * nh + h) * hd + i] = o / L;
    }
}

// rows of x (n of them, blockIdx.y): out = x * rsqrt(mean(x^2) + eps) * w
__global__ void k_rms(const float* x, const float* w, float* out, int n, float eps) {
    __shared__ float red[32];
    x += (size_t)blockIdx.y * n; out += (size_t)blockIdx.y * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    s = block_sum(s, red);
    const float r = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * r * w[i];
}

// x += rms(y) * w   (Gemma: the norm after the attention / FFN output, then the residual)
__global__ void k_rms_add(float* x, const float* y, const float* w, int n, float eps) {
    __shared__ float red[32];
    x += (size_t)blockIdx.y * n; y += (size_t)blockIdx.y * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += y[i] * y[i];
    s = block_sum(s, red);
    const float r = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] += y[i] * r * w[i];
}

// x[i] += y[i] over n values
__global__ void k_add(float* x, const float* y, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) x[i] += y[i];
}

// the q / k / v heads of token t = blockIdx.y at position in[8] + t: bias, optional per-head RMS norm (q, k), rotary
// (q, k), K/V stored as fp16. blocks x: nh q heads, then nkv k heads, then nkv v heads. The three products sit at
// (base, row stride): q, k, v. cs: (cap, rd/2) cos and sin tables.
__global__ void k_rope_store(const float* bq, int sq, const float* bk, int sk, const float* bv, int sv, const float* bias,
                             float* qout, __half* kc, __half* vc, const int* in,
                             const float* cosv, const float* sinv, const float* qw, const float* kw,
                             int nh, int nkv, int hd, int rd, int neox, int cap, float eps) {
    __shared__ float v[256];
    __shared__ float red[32];
    const int t = blockIdx.y;
    const int pos = in[8] + t;
    const int b = blockIdx.x;
    const int kind = b < nh ? 0 : (b < nh + nkv ? 1 : 2);
    const int h = kind == 0 ? b : (kind == 1 ? b - nh : b - nh - nkv);
    const float* src = (kind == 0 ? bq + (size_t)t * sq : (kind == 1 ? bk + (size_t)t * sk : bv + (size_t)t * sv)) + h * hd;
    const int boff = kind == 0 ? h * hd : (kind == 1 ? (nh + h) * hd : (nh + nkv + h) * hd);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) v[i] = src[i] + (bias ? bias[boff + i] : 0.f);
    __syncthreads();
    if (kind < 2) {
        const float* nw = kind == 0 ? qw : kw;
        if (nw) {
            float s = 0.f;
            for (int i = threadIdx.x; i < hd; i += blockDim.x) s += v[i] * v[i];
            s = block_sum(s, red);
            const float r = rsqrtf(s / hd + eps);
            __syncthreads();
            for (int i = threadIdx.x; i < hd; i += blockDim.x) v[i] = v[i] * r * nw[i];
            __syncthreads();
        }
    }
    const int half = rd >> 1;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float o = v[i];
        if (kind < 2 && i < rd) {
            int pr; float partner; bool first;
            if (neox) { first = i < half; pr = first ? i : i - half; partner = first ? v[i + half] : v[i - half]; }
            else { pr = i >> 1; first = (i & 1) == 0; partner = first ? v[i + 1] : v[i - 1]; }
            const float c = cosv[(size_t)pos * half + pr], s = sinv[(size_t)pos * half + pr];
            o = first ? v[i] * c - partner * s : v[i] * c + partner * s;
        }
        if (kind == 0) qout[((size_t)t * nh + h) * hd + i] = o;
        else if (kind == 1) kc[((size_t)h * cap + pos) * hd + i] = __float2half(o);
        else vc[((size_t)h * cap + pos) * hd + i] = __float2half(o);
    }
}

// attention of token t = blockIdx.y: block x = a q head, 8 warps over the keys, online softmax, merged through shared memory
__global__ void k_attn(const float* q, const __half* kc, const __half* vc, float* out, const int* in,
                       int nh, int nkv, int hd, int cap, float scale, int window, float softcap) {
    __shared__ float ms[8], ls[8];
    __shared__ float accs[8][256];
    const int t = blockIdx.y;
    const int pos = in[8] + t;
    const int h = blockIdx.x, kh = h / (nh / nkv);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int per = hd >> 5;                                      // elements a lane holds: hd/32 (2 .. 8)
    q += (size_t)t * nh * hd; out += (size_t)t * nh * hd;
    float qr[8], acc[8];
    for (int j = 0; j < per; j++) { qr[j] = q[h * hd + lane + 32 * j]; acc[j] = 0.f; }
    float m = -1e30f, l = 0.f;
    const int start = (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
    const __half* kb = kc + (size_t)kh * cap * hd;
    const __half* vb = vc + (size_t)kh * cap * hd;
    for (int tt = start + warp; tt <= pos; tt += 8) {
        float s = 0.f;
        for (int j = 0; j < per; j++) s += qr[j] * __half2float(kb[(size_t)tt * hd + lane + 32 * j]);
        s = warp_sum(s) * scale;
        if (softcap > 0.f) s = softcap * tanhf(s / softcap);
        const float mn = fmaxf(m, s);
        const float a = __expf(m - mn), p = __expf(s - mn);
        l = l * a + p;
        for (int j = 0; j < per; j++) acc[j] = acc[j] * a + p * __half2float(vb[(size_t)tt * hd + lane + 32 * j]);
        m = mn;
    }
    if (lane == 0) { ms[warp] = m; ls[warp] = l; }
    for (int j = 0; j < per; j++) accs[warp][lane + 32 * j] = acc[j];
    __syncthreads();
    float M = -1e30f;
    for (int w = 0; w < 8; w++) M = fmaxf(M, ms[w]);
    float L = 0.f;
    for (int w = 0; w < 8; w++) L += ls[w] * __expf(ms[w] - M);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float o = 0.f;
        for (int w = 0; w < 8; w++) o += accs[w][i] * __expf(ms[w] - M);
        out[h * hd + i] = o / L;
    }
}

// act[t][i] = f(gate[t][i]) * up[t][i]: SiLU (gelu = 0) or GELU with the tanh form; t = blockIdx.y
__global__ void k_glu(const float* g, int sg, const float* u, int su, float* act, int ff, int gelu) {
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ff; i += gridDim.x * blockDim.x) {
        const float x = g[(size_t)t * sg + i];
        const float a = gelu ? 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))) : x / (1.f + __expf(-x));
        act[(size_t)t * ff + i] = a * u[(size_t)t * su + i];
    }
}

__global__ void k_softcap(float* z, long long n, float cap) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) z[i] = cap * tanhf(z[i] / cap);
}

// after a decode step: out[i] = the token it chose, which is also the next input; the position moves on
// speculative round: S = [cur, pos]; the draft and the check pass start from it
__global__ void k_round_init(const int* S, int* din, int* vin) {
    din[8] = S[1]; din[32] = S[0]; vin[8] = S[1]; vin[32] = S[0];
}
// the drafted tokens become the check pass's inputs
__global__ void k_to_verify(int* vin, const int* dout, int k) {
    for (int i = 0; i < k; i++) vin[33 + i] = dout[i];
}
// the accept loop: m = the drafted tokens the check pass agrees with; res = [m, g0 .. gm]; S moves on by m + 1
__global__ void k_accept(const int* vin, const int* dout, int* S, int* res, int k) {
    int m = 0;
    while (m < k && dout[m] == vin[9 + m]) m++;
    res[0] = m;
    for (int j = 0; j <= m; j++) res[1 + j] = vin[9 + j];
    S[0] = vin[9 + m];
    S[1] += m + 1;
}
__global__ void k_feed(int* in, int* out, int i) {
    out[i] = in[9];
    in[32] = in[9];
    in[8] += 1;
}

// arg-max of row blockIdx.x of z (first on ties) into in[9 + row]
__global__ void k_argmax(const float* z, int n, int* in) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    z += (size_t)blockIdx.x * n;
    float best = -3.4e38f; int bidx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (z[i] > best) { best = z[i]; bidx = i; }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bidx, o);
        if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) { bv[w] = best; bi[w] = bidx; }
    __syncthreads();
    if (w == 0) {
        best = l < (blockDim.x >> 5) ? bv[l] : -3.4e38f; bidx = l < (blockDim.x >> 5) ? bi[l] : 0;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bidx, o);
            if (ov > best || (ov == best && oi < bidx)) { best = ov; bidx = oi; }
        }
        if (l == 0) in[9 + blockIdx.x] = bidx;
    }
}
}
"""

_mod = {}


def _kern(name):
    import cupy as cp
    dev = torch.cuda.current_device()
    m = _mod.get(dev)
    if m is None:
        m = _mod[dev] = cp.RawModule(code=SRC, options=("-std=c++14", "--use_fast_math"))
    return m.get_function(name)


def _run(name, grid, block, args):
    import cupy as cp
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        _kern(name)(grid if isinstance(grid, tuple) else (grid,), (block,), args)


def _cu(t):
    return dense_q._cuc(t)


def _i(v):
    return np.int32(v)


def _f(v):
    return np.float32(v)


MAXN = 8                      # tokens of one pass (the layout of the device array: tokens 0-7, position 8, arg-max 9-16)


class Decoder(object):
    """the graph of one pass of n tokens (n = 1: a decode step; n up to 8: the check of a drafted run) for a DenseRef on
    a card and its state (K/V cache of fixed capacity). The weights are read once for all n tokens."""

    def __init__(self, m, st, n=1, graph=True, tc=False, head=True):
        self.m, self.st, self.n = m, st, n
        self.part = None
        self.tc, self.head_on = tc, head                      # tc: the products of a prompt chunk on int8 tensor cores (n > 8)
        dev = m.dev
        H, nh, nkv, hd = m.H, m.nh, m.nkv, m.hd
        self.cap = int(st["cap"])
        for l in range(m.L):                                   # (the K/V rows of every layer exist before the graph)
            for kv in ("k", "v"):
                if l not in st[kv]:
                    st[kv][l] = torch.zeros(m.nkv, self.cap, m.hd, device=dev, dtype=torch.float16)
        assert hd % 32 == 0 and hd <= 256, "the decode kernels take head sizes of 32 to 256 in steps of 32"
        z = lambda k: torch.zeros(k, device=dev, dtype=torch.float32)       # noqa: E731
        ff = int(m.w.t["blk.0.ffn_down.weight"][2][0])
        self.ff = ff
        self.qd, self.kd = nh * hd, nkv * hd
        self.x, self.xn, self.tmp = z(n * H), z(n * H), z(n * H)
        self.qkv, self.qo, self.ao = z(n * (nh + 2 * nkv) * hd), z(n * nh * hd), z(n * nh * hd)
        self.gu, self.act = z(n * 2 * ff), z(n * ff)
        self.logits = z((n if head else 1) * m.vocab)
        self.dev_in = torch.zeros(32 + max(n, 8), device=dev, dtype=torch.int32)        # 0-7 free, 8 position, 9-16 arg-max, 32.. tokens
        self.host_in = torch.zeros(32 + max(n, 8), dtype=torch.int32).pin_memory()
        self._in_ev = None                      # recorded after each copy of host_in (run())
        if tc:
            mc = max(H, self.qd, ff)
            self.xq = torch.zeros(n, mc, device=dev, dtype=torch.int8)
            self.xs = torch.zeros(n, mc // 32, device=dev, dtype=torch.float32)
            self.xq_c, self.xs_c = _cu(self.xq), _cu(self.xs)
        for nm in ("x", "xn", "tmp", "qkv", "qo", "ao", "gu", "act", "logits"):
            setattr(self, nm + "_c", _cu(getattr(self, nm)))
        self.in_c = _cu(self.dev_in)
        self.tok_c = self.in_c[32:]
        pos = torch.arange(self.cap, dtype=torch.float64)

        def table(inv):
            ang = pos[:, None] * inv[None, :]
            return ang.cos().float().contiguous().to(dev), ang.sin().float().contiguous().to(dev)

        self.cs_g = table(m.inv_freq.double())
        self.cs_l = self.cs_g if m.inv_local is m.inv_freq else table(m.inv_local.double())
        self.cs_c = {id(t): (_cu(t[0]), _cu(t[1])) for t in (self.cs_g, self.cs_l)}
        self.layers = [self._layer(l) for l in range(m.L)]
        self.out_norm = _cu(m.t("output_norm.weight"))
        self.head = m.qt("token_embd.weight" if m.tied else "output.weight")
        self.embd = self.head if m.tied else m.qt("token_embd.weight")
        if tc:                                  # the Q6_K repack scratch of the prompt / check products (before any capture)
            from . import dense_tc
            q6 = [w for d in self.layers for k in ("qkv", "gu") for w in d[k]] + [d[k] for d in self.layers for k in ("o", "down")]
            q6 = [w.rows * w.cols // 256 for w in q6 if getattr(w, "ty", None) == 14]
            if q6:
                dense_tc.reserve_q6(max(q6))
            if head and getattr(self.head, "ty", None) == 14:
                self.head.tc_keep = True        # (read at every check pass: its own copy)
        rep = nh // nkv
        self.split = n <= MAXN and hd in (64, 128, 256) and rep in (1, 2, 4, 8) and os.environ.get("KINDI_DENSE_SPLIT_ATTN", "1") != "0"
        if self.split:                          # split attention: chunks of ch keys, at most 128 chunks
            self.ch = 256 * max(1, -(-self.cap // (256 * 128)))
            self.nch = -(-self.cap // self.ch)
            self.apart = z(n * nh * self.nch * (hd + 2))
            self.apart_c = _cu(self.apart)
        self.graph = None
        self.use_graph = graph
        self._built = False

    def _chunk_attn(self, l, scale):
        """a prompt chunk (n > 8 tokens): memory-efficient fp16 attention over the cache, one K/V head at a time with its
        rows expanded (not copied) to its query heads, so the transient memory does not grow with the context"""
        m, n = self.m, self.n
        nh, nkv, hd = m.nh, m.nkv, m.hd
        S, rep = self._pos0 + n, nh // nkv
        q = self.qo.view(n, nh, hd).transpose(0, 1).half()
        ao = self.ao.view(n, nh, hd)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
            for g in range(nkv):
                kk = self.st["k"][l][g, :S][None, None].expand(1, rep, S, hd)
                vv = self.st["v"][l][g, :S][None, None].expand(1, rep, S, hd)
                o = torch.nn.functional.scaled_dot_product_attention(q[None, g * rep:(g + 1) * rep], kk, vv,
                                                                     attn_mask=self._mask, scale=scale)
                ao[:, g * rep:(g + 1) * rep].copy_(o[0].transpose(0, 1))

    def _attn(self, kc, vc, scale, window, softcap):
        """attention of the pass's n tokens over the cache (their own K/V rows written): split over chunks of keys and
        merged, or one block a query head (head sizes / grouping without a split kernel)"""
        m, n = self.m, self.n
        nh, nkv, hd = m.nh, m.nkv, m.hd
        if self.split:
            _run("k_attn_part_%d_%d" % (hd, nh // nkv), (nkv, n, self.nch), 128, (
                self.qo_c, kc, vc, self.apart_c, self.in_c, _i(nh), _i(self.cap), _f(scale), _i(window), _f(softcap),
                _i(self.ch), _i(self.nch)))
            _run("k_attn_merge", (nh, n), 128, (self.apart_c, self.ao_c, self.in_c, _i(nh), _i(hd), _i(self.ch), _i(self.nch),
                                               _i(window)))
        else:
            _run("k_attn", (nh, n), 256, (self.qo_c, kc, vc, self.ao_c, self.in_c, _i(nh), _i(nkv), _i(hd), _i(self.cap),
                                          _f(scale), _i(window), _f(softcap)))

    # ------------------------------------------------------------------ build
    def _layer(self, l):
        m = self.m
        p = "blk.%d." % l
        d = {"an": _cu(m.t(p + "attn_norm.weight")), "fn": _cu(m.t(p + "ffn_norm.weight")), "local": m.is_local(l)}
        d["q_norm"] = _cu(m.t(p + "attn_q_norm.weight")) if m.qk_norm else None
        d["k_norm"] = _cu(m.t(p + "attn_k_norm.weight")) if m.qk_norm else None
        if m.w.has(p + "attn_qkv.weight"):
            d["qkv"] = [m.qt(p + "attn_qkv.weight")]
        else:
            d["qkv"] = [m.qt(p + "attn_q.weight"), m.qt(p + "attn_k.weight"), m.qt(p + "attn_v.weight")]
        if m.bias:
            d["bias"] = _cu(torch.cat([m.t(p + "attn_q.bias"), m.t(p + "attn_k.bias"), m.t(p + "attn_v.bias")]).contiguous())
        d["o"] = m.qt(p + "attn_output.weight")
        d["gu"] = [m.qt(p + "ffn_gate.weight"), m.qt(p + "ffn_up.weight")] if m.w.has(p + "ffn_gate.weight") else [m.qt(p + "ffn_up.weight")]
        d["down"] = m.qt(p + "ffn_down.weight")
        if m.gemma:
            d["pan"] = _cu(m.t(p + "post_attention_norm.weight"))
            d["pfn"] = _cu(m.t(p + "post_ffw_norm.weight"))
        return d

    def _mv(self, w, xc, yc, add=0):
        if hasattr(w, "launch"):
            w.launch(xc, yc, add, self.n)
        else:
            dense_q.launch_f16(w, xc, yc, add, self.n)

    def _q8(self, xc, cols):
        from . import dense_tc
        dense_tc.quant(xc, cols, self.n, self.xq_c, self.xs_c)

    def _tc(self, w, yc, ldy):
        from . import dense_tc
        if self.n > 8:
            dense_tc.gemm(w, self.xq_c, self.xs_c, yc, self.n, ldy)
            return
        need = dense_tc.tcv(w, self.xq_c, self.xs_c, yc, self.n, ldy, self.part)      # a check pass: n <= 8 tokens
        if need:                                                                      # (grown in the warm-up pass, before the capture)
            self.part = torch.zeros(need, device=self.m.dev, dtype=torch.float32)
            dense_tc.tcv(w, self.xq_c, self.xs_c, yc, self.n, ldy, self.part)

    # ------------------------------------------------------------------ a prompt chunk on the tensor cores
    def _step_tc(self):
        """the layers of a chunk with the norm, the residual add and the Q8 conversion in one launch each (the add of a layer's
        output happens in the next norm; the last layer's is not needed, a chunk gives no logits)"""
        from . import dense_tc
        m, n = self.m, self.n
        H, nh, nkv, hd, ff, qd, kd = m.H, m.nh, m.nkv, m.hd, self.ff, self.qd, self.kd
        scale = 1.0 / math.sqrt(hd)
        tot = qd + 2 * kd
        zero = np.uint64(0)
        self.embd.embed(self.tok_c, self.x_c, 1.0, n)
        for l, d in enumerate(self.layers):
            dense_tc.add_rms_q8(self.x_c, None if l == 0 else self.tmp_c, d["an"], n, H, m.eps, self.xq_c, self.xs_c)
            for w, off in zip(d["qkv"], (0, qd, qd + kd)):
                self._tc(w, self.qkv_c[off:], tot)
            cc, sc = self.cs_c[id(self.cs_l if d["local"] else self.cs_g)]
            kc, vc = _cu(self.st["k"][l]), _cu(self.st["v"][l])
            _run("k_rope_store", (nh + 2 * nkv, n), 128, (
                self.qkv_c, _i(tot), self.qkv_c[qd:], _i(tot), self.qkv_c[qd + kd:], _i(tot), d["bias"] if "bias" in d else zero,
                self.qo_c, kc, vc, self.in_c, cc, sc,
                d["q_norm"] if d["q_norm"] is not None else zero, d["k_norm"] if d["k_norm"] is not None else zero,
                _i(nh), _i(nkv), _i(hd), _i(m.rope_dim), _i(1 if m.rope_style == "neox" else 0), _i(self.cap), _f(m.eps)))
            if n <= 8:                          # a check pass: the graph's own attention over the cache
                self._attn(kc, vc, scale, 0, 0.0)
            else:
                self._chunk_attn(l, scale)
            self._q8(self.ao_c, qd)
            self._tc(d["o"], self.tmp_c, H)
            dense_tc.add_rms_q8(self.x_c, self.tmp_c, d["fn"], n, H, m.eps, self.xq_c, self.xs_c)
            self._tc(d["gu"][0], self.gu_c, 2 * ff)
            self._tc(d["gu"][1], self.gu_c[ff:], 2 * ff)
            dense_tc.swiglu_q8(self.gu_c, ff, n, self.xq_c, self.xs_c)
            self._tc(d["down"], self.tmp_c, H)
        if self.head_on:                        # the final norm (adding the last layer's output), the head, the arg-max
            dense_tc.add_rms_q8(self.x_c, self.tmp_c, self.out_norm, n, H, m.eps, self.xq_c, self.xs_c)
            self._tc(self.head, self.logits_c, m.vocab)
            _run("k_argmax", n, 1024, (self.logits_c, _i(m.vocab), self.in_c))

    # ------------------------------------------------------------------ one pass (the body of the graph)
    def _step(self):
        if self.tc:
            return self._step_tc()
        m, n = self.m, self.n
        H, nh, nkv, hd, ff, qd, kd = m.H, m.nh, m.nkv, m.hd, self.ff, self.qd, self.kd
        scale = 1.0 / math.sqrt(hd)
        scl = math.sqrt(H) if m.gemma else 1.0
        tokc = self.tok_c
        if hasattr(self.embd, "embed"):
            self.embd.embed(tokc, self.x_c, scl, n)
        else:
            dense_q.embed_f16(self.embd, tokc, self.x_c, scl, n)
        zero = np.uint64(0)
        for l, d in enumerate(self.layers):
            _run("k_rms", (1, n), 1024, (self.x_c, d["an"], self.xn_c, _i(H), _f(m.eps)))
            if self.tc:                                              # tensor cores: rows (n, q|k|v)
                self._q8(self.xn_c, H)
                tot = qd + 2 * kd
                for w, off in zip(d["qkv"], (0, qd, qd + kd)):
                    self._tc(w, self.qkv_c[off:], tot)
                bq, sq, bk, sk, bv, sv = self.qkv_c, tot, self.qkv_c[qd:], tot, self.qkv_c[qd + kd:], tot
            elif len(d["qkv"]) == 1:                                 # Phi-3: one fused product, (n, q|k|v) rows
                self._mv(d["qkv"][0], self.xn_c, self.qkv_c)
                tot = qd + 2 * kd
                bq, sq, bk, sk, bv, sv = self.qkv_c, tot, self.qkv_c[qd:], tot, self.qkv_c[qd + kd:], tot
            else:
                self._mv(d["qkv"][0], self.xn_c, self.qkv_c)
                self._mv(d["qkv"][1], self.xn_c, self.qkv_c[n * qd:])
                self._mv(d["qkv"][2], self.xn_c, self.qkv_c[n * (qd + kd):])
                bq, sq, bk, sk, bv, sv = self.qkv_c, qd, self.qkv_c[n * qd:], kd, self.qkv_c[n * (qd + kd):], kd
            cc, sc = self.cs_c[id(self.cs_l if d["local"] else self.cs_g)]
            kc, vc = _cu(self.st["k"][l]), _cu(self.st["v"][l])
            _run("k_rope_store", (nh + 2 * nkv, n), 128, (
                bq, _i(sq), bk, _i(sk), bv, _i(sv), d["bias"] if "bias" in d else zero,
                self.qo_c, kc, vc, self.in_c, cc, sc,
                d["q_norm"] if d["q_norm"] is not None else zero, d["k_norm"] if d["k_norm"] is not None else zero,
                _i(nh), _i(nkv), _i(hd), _i(m.rope_dim), _i(1 if m.rope_style == "neox" else 0), _i(self.cap), _f(m.eps)))
            if self.tc:                  # a prompt chunk: memory-efficient fp16 attention over the cache (no graph: S changes)
                self._chunk_attn(l, scale)
            else:
                self._attn(kc, vc, scale, m.window if d["local"] else 0, m.attn_cap)
            if self.tc:
                self._q8(self.ao_c, qd)
                self._tc(d["o"], self.tmp_c, H)
                _run("k_add", 256, 256, (self.x_c, self.tmp_c, np.int64(n * H)))
            elif m.gemma:
                self._mv(d["o"], self.ao_c, self.tmp_c, 0)
                _run("k_rms_add", (1, n), 1024, (self.x_c, self.tmp_c, d["pan"], _i(H), _f(m.eps)))
            else:
                self._mv(d["o"], self.ao_c, self.x_c, 1)
            _run("k_rms", (1, n), 1024, (self.x_c, d["fn"], self.xn_c, _i(H), _f(m.eps)))
            if self.tc:
                self._q8(self.xn_c, H)
                self._tc(d["gu"][0], self.gu_c, 2 * ff)
                self._tc(d["gu"][1], self.gu_c[ff:], 2 * ff)
                g, sg, u, su = self.gu_c, 2 * ff, self.gu_c[ff:], 2 * ff
            elif len(d["gu"]) == 1:                                  # fused gate / up rows (Phi-3): gate first
                self._mv(d["gu"][0], self.xn_c, self.gu_c)
                g, sg, u, su = self.gu_c, 2 * ff, self.gu_c[ff:], 2 * ff
            else:
                self._mv(d["gu"][0], self.xn_c, self.gu_c)
                self._mv(d["gu"][1], self.xn_c, self.gu_c[n * ff:])
                g, sg, u, su = self.gu_c, ff, self.gu_c[n * ff:], ff
            _run("k_glu", (64, n), 256, (g, _i(sg), u, _i(su), self.act_c, _i(ff), _i(1 if m.gemma else 0)))
            if self.tc:
                self._q8(self.act_c, ff)
                self._tc(d["down"], self.tmp_c, H)
                _run("k_add", 256, 256, (self.x_c, self.tmp_c, np.int64(n * H)))
            elif m.gemma:
                self._mv(d["down"], self.act_c, self.tmp_c, 0)
                _run("k_rms_add", (1, n), 1024, (self.x_c, self.tmp_c, d["pfn"], _i(H), _f(m.eps)))
            else:
                self._mv(d["down"], self.act_c, self.x_c, 1)
        if not self.head_on:
            return
        _run("k_rms", (1, n), 1024, (self.x_c, self.out_norm, self.xn_c, _i(H), _f(m.eps)))
        self._mv(self.head, self.xn_c, self.logits_c, 0)
        if m.final_cap:
            _run("k_softcap", 1024, 256, (self.logits_c, np.int64(n * m.vocab), _f(m.final_cap)))
        _run("k_argmax", n, 1024, (self.logits_c, _i(m.vocab), self.in_c))

    def _build(self):
        self.host_in.zero_()
        self.host_in[8] = self.cap - self.n         # (the warm-up pass writes the last positions, none live)
        self.dev_in.copy_(self.host_in)
        torch.cuda.synchronize()
        self._step()                                # (loads every kernel before the capture)
        torch.cuda.synchronize()
        if self.use_graph:
            if self.tc:
                from . import dense_tc
                dense_tc.freeze_q6()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._step()
            self.graph = g

    def run(self, toks, pos):
        """toks (n of them) at positions pos .. pos + n - 1 (the K/V rows before pos are in the cache); returns the greedy
        token after each of them and leaves the logits (n, vocab) in self.logits"""
        if pos + self.n > self.cap:
            raise OverflowError("context full")
        if self.tc and self.n > 8:
            self._pos0 = int(pos)
            kp = torch.arange(pos + self.n, device=self.m.dev)[None, :]
            ok = (kp <= (torch.arange(self.n, device=self.m.dev) + pos)[:, None])
            self._mask = torch.zeros(1, 1, self.n, pos + self.n, device=self.m.dev, dtype=torch.float16).masked_fill_(~ok, float("-inf"))
            self.use_graph = False
        elif not self._built:
            self._built = True
            self._build()
        if self._in_ev is not None:             # the copy of the last call reads host_in when the stream reaches it: a prompt
            self._in_ev.synchronize()           # chunk returns at once, and the next chunk's tokens must not overwrite it
        self.host_in.zero_()
        for i, t in enumerate(toks):
            self.host_in[32 + i] = int(t)
        self.host_in[8] = int(pos)
        self.dev_in.copy_(self.host_in, non_blocking=True)
        if self._in_ev is None:
            self._in_ev = torch.cuda.Event()
        self._in_ev.record()
        if self.graph is not None:
            self.graph.replay()
        else:
            self._step()
        if not self.head_on:
            return None
        return self.dev_in[9:9 + self.n].tolist()

    def _ensure(self):
        if not self._built:
            self._built = True
            self._build()

    def chain(self, tok, pos, k, out):
        """k decode steps in a row, each fed with the token the one before chose, without a host read in between: the
        chosen tokens go to out (a device int32 tensor of k); the K/V rows of tok and of the first k - 1 chosen are written"""
        self._ensure()
        self.dev_in[8:9].fill_(int(pos))
        self.dev_in[32:33].fill_(int(tok))
        oc = _cu(out)
        for i in range(k):
            self.graph.replay() if self.graph is not None else self._step()
            _run("k_feed", 1, 1, (self.in_c, oc, _i(i)))

    def round_graph(self, draft, k):
        """one CUDA graph for a whole speculative round: the draft's k + 1 steps (the last writes the K/V of the final drafted
        token), the check pass of this decoder (n = k + 1) and the accept loop, all on the device. Returns run() -> (m, tokens)."""
        assert self.n == k + 1 and self.tc and draft._built is not None
        self._ensure()
        draft._ensure()
        dev = self.m.dev
        S = torch.zeros(2, dtype=torch.int32, device=dev)
        dout = torch.zeros(k + 1, dtype=torch.int32, device=dev)
        res = torch.zeros(k + 2, dtype=torch.int32, device=dev)
        Sc, dc, rc = _cu(S), _cu(dout), _cu(res)

        def body():
            _run("k_round_init", 1, 1, (Sc, draft.in_c, self.in_c))
            for i in range(k + 1):
                draft._step()
                _run("k_feed", 1, 1, (draft.in_c, dc, _i(i)))
            _run("k_to_verify", 1, 1, (self.in_c, dc, _i(k)))
            self._step()
            _run("k_accept", 1, 1, (self.in_c, dc, Sc, rc, _i(k)))
        body()
        torch.cuda.synchronize()
        from . import dense_tc
        dense_tc.freeze_q6()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body()
        host = torch.zeros(k + 2, dtype=torch.int32).pin_memory()

        def run(cur=None, pos=None):
            if cur is not None:
                S[0], S[1] = int(cur), int(pos)
            g.replay()
            host.copy_(res, non_blocking=False)
            r = host.tolist()
            return r[0], r[1:2 + r[0]]
        return run

    def check(self, cur, pos, drafted):
        """the pass over [cur] + drafted (a device int32 tensor of n - 1) at pos: the greedy token after each; one host read"""
        self._ensure()
        self.dev_in[8:9].fill_(int(pos))
        self.dev_in[32:33].fill_(int(cur))
        self.dev_in[33:33 + self.n - 1].copy_(drafted)
        self.graph.replay() if self.graph is not None else self._step()
        return self.dev_in[9:9 + self.n].tolist()

    def step(self, tok, pos):
        return self.run([tok], pos)[0]
