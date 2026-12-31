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

// the cache row of position t: rows = cap (every position its own row) or a ring of a sliding-window layer (t % rows)
__device__ __forceinline__ int krow(int t, int rows) { return t < rows ? t : t % rows; }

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
// nw > 0 (workers): blockIdx.z is a worker that takes the chunks w, w + nw, w + 2 nw, ... in order and leaves one partial
// (nch = nw): as many blocks as the cache has chunks of keys up to nw, none that only return, and a merge of nw partials.
// The chunks and their order are still fixed by absolute position.
// E halves of a K or V row into floats: one 16-byte load for 8, 4-byte loads otherwise (head size 96: 16 lanes x 6)
template <int E>
__device__ __forceinline__ void attn_ld(const __half* p, float* f) {
    if (E == 8) {
        const uint4 r = *(const uint4*)p;
        const __half2* h = (const __half2*)&r;
#pragma unroll
        for (int i = 0; i < 4; i++) { const float2 a = __half22float2(h[i]); f[2 * i] = a.x; f[2 * i + 1] = a.y; }
    } else {
#pragma unroll
        for (int i = 0; i < E / 2; i++) { const float2 a = __half22float2(((const __half2*)p)[i]); f[2 * i] = a.x; f[2 * i + 1] = a.y; }
    }
}

template <int HD, int REP>
__device__ __forceinline__ void attn_part(const float* q, const __half* kc, const __half* vc, float* part, const int* in,
                                          int nh, int cap, float scale, int window, float softcap, int ch, int nch, int nw) {
    constexpr int G = HD == 96 ? 16 : HD / 8, E = HD / G, KPW = 32 / G;     // G lanes a key, E values a lane
    __shared__ float sm[4][REP], sl[4][REP];
    __shared__ float sacc[4][REP][HD];
    const int kh = blockIdx.x, t = blockIdx.y, c = blockIdx.z;
    const int pos = in[8] + t;
    const int start = (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
    if (nw == 0 && max(c * ch, start) >= min((c + 1) * ch, pos + 1)) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, sub = lane / G, gl = lane % G;
    float qr[REP][E], acc[REP][E], m[REP], l[REP];
#pragma unroll
    for (int r = 0; r < REP; r++) {
        const float* qq = q + ((size_t)t * nh + kh * REP + r) * HD + gl * E;
#pragma unroll
        for (int e = 0; e < E; e++) { qr[r][e] = qq[e] * scale; acc[r][e] = 0.f; }
        m[r] = -1e30f; l[r] = 0.f;
    }
    const __half* kb = kc + (size_t)kh * cap * HD + gl * E;
    const __half* vb = vc + (size_t)kh * cap * HD + gl * E;
    for (int cc = c; cc * ch <= pos; cc += nw) {
    const int lo = max(cc * ch, start), hi = min((cc + 1) * ch, pos + 1);
#pragma unroll 2
    for (int base = lo + warp * KPW; base < hi; base += 4 * KPW) {
        const int tt = base + sub;
        const bool ok = tt < hi;
        float kf[E], vf[E];
        if (ok) {
            const size_t rw = (size_t)krow(tt, cap) * HD;
            attn_ld<E>(kb + rw, kf); attn_ld<E>(vb + rw, vf);
        } else {
#pragma unroll
            for (int e = 0; e < E; e++) kf[e] = vf[e] = 0.f;
        }
#pragma unroll
        for (int r = 0; r < REP; r++) {
            float s = 0.f;
#pragma unroll
            for (int e = 0; e < E; e++) s += qr[r][e] * kf[e];
#pragma unroll
            for (int o = G / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (!ok) continue;
            if (softcap > 0.f) s = softcap * tanhf(s / softcap);
            const float mn = fmaxf(m[r], s);
            const float a = __expf(m[r] - mn), p = __expf(s - mn);
            l[r] = l[r] * a + p;
#pragma unroll
            for (int e = 0; e < E; e++) acc[r][e] = acc[r][e] * a + p * vf[e];
            m[r] = mn;
        }
    }
    if (nw == 0) break;
    }
#pragma unroll
    for (int o = G; o < 32; o <<= 1) {                            // the key slots of a warp, merged
#pragma unroll
        for (int r = 0; r < REP; r++) {
            const float mo = __shfl_xor_sync(0xffffffffu, m[r], o), lo2 = __shfl_xor_sync(0xffffffffu, l[r], o);
            const float M = fmaxf(m[r], mo), a = __expf(m[r] - M), b = __expf(mo - M);
            l[r] = l[r] * a + lo2 * b;
#pragma unroll
            for (int e = 0; e < E; e++) acc[r][e] = acc[r][e] * a + __shfl_xor_sync(0xffffffffu, acc[r][e], o) * b;
            m[r] = M;
        }
    }
    if (sub == 0) {
#pragma unroll
        for (int r = 0; r < REP; r++) {
#pragma unroll
            for (int e = 0; e < E; e++) sacc[warp][r][gl * E + e] = acc[r][e];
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
    int window, float softcap, int ch, int nch, int nw) { attn_part<HD, REP>(q, kc, vc, part, in, nh, cap, scale, window, softcap, ch, nch, nw); }
ATTN_PART(64, 1) ATTN_PART(64, 2) ATTN_PART(64, 4) ATTN_PART(64, 8)
ATTN_PART(128, 1) ATTN_PART(128, 2) ATTN_PART(128, 4) ATTN_PART(128, 8)
// (groups of 3, 5, 6 and 7 query heads a K/V head: Qwen2.5 0.5B / 7B have 7, 1.5B 6, 14B / 32B 5)
ATTN_PART(64, 3) ATTN_PART(64, 5) ATTN_PART(64, 6) ATTN_PART(64, 7)
ATTN_PART(128, 3) ATTN_PART(128, 5) ATTN_PART(128, 6) ATTN_PART(128, 7)
ATTN_PART(256, 1) ATTN_PART(256, 2) ATTN_PART(256, 4) ATTN_PART(256, 8)
ATTN_PART(96, 1) ATTN_PART(96, 2) ATTN_PART(96, 4) ATTN_PART(96, 8)          // (Phi-3 mini: head size 96)

// The split attention for large query groups (REP >= 5 by default: Qwen2.5 7B has 7 query heads a K/V head): the same
// chunks, workers and partials as attn_part, in three phases a tile of 64 keys so the group's scores need no shuffles:
// (1) a thread a key and half the head: the REP scores against Q in shared memory; (2) a warp a query head: the tile's
// max, the probabilities and the running max and sum; (3) a thread a pair of output values and every KG-th key: P V.
template <int HD, int REP>
__device__ __forceinline__ void attn_part2(const float* q, const __half* kc, const __half* vc, float* part, const int* in,
                                           int nh, int cap, float scale, int window, float softcap, int ch, int nch, int nw) {
    constexpr int T = 64, DP = HD / 2, KG = 128 / DP;
    __shared__ float qs[REP][HD];
    __shared__ float ss[2][REP][T];
    __shared__ float sm_m[REP], sm_l[REP], sm_a[REP];
    __shared__ float so[KG][REP][HD];
    const int kh = blockIdx.x, t = blockIdx.y, c = blockIdx.z, tid = threadIdx.x;
    const int pos = in[8] + t;
    const int start = (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
    if (nw == 0 && max(c * ch, start) >= min((c + 1) * ch, pos + 1)) return;
    for (int i = tid; i < REP * HD; i += 128) qs[i / HD][i % HD] = q[((size_t)t * nh + kh * REP + i / HD) * HD + i % HD] * scale;
    if (tid < REP) { sm_m[tid] = -1e30f; sm_l[tid] = 0.f; }
    const int dp = tid % DP, kg = tid / DP, warp = tid >> 5, lane = tid & 31;
    float acc[REP][2];
#pragma unroll
    for (int r = 0; r < REP; r++) acc[r][0] = acc[r][1] = 0.f;
    const __half* kb = kc + (size_t)kh * cap * HD;
    const __half* vb = vc + (size_t)kh * cap * HD;
    __syncthreads();
    for (int cc = c; cc * ch <= pos; cc += nw) {
    const int lo = max(cc * ch, start), hi = min((cc + 1) * ch, pos + 1);
    for (int base = lo; base < hi; base += T) {
        {                                                          // (1) scores: key tid & 63, half tid >> 6 of the head
            const int k = tid & (T - 1), h = tid >> 6, tt = base + k;
            float s[REP];
#pragma unroll
            for (int r = 0; r < REP; r++) s[r] = 0.f;
            if (tt < hi) {
                const __half* kr = kb + (size_t)krow(tt, cap) * HD + h * (HD / 2);
#pragma unroll
                for (int d = 0; d < HD / 2; d += 8) {
                    float f[8];
                    attn_ld<8>(kr + d, f);
#pragma unroll
                    for (int r = 0; r < REP; r++) {
#pragma unroll
                        for (int e = 0; e < 8; e++) s[r] += qs[r][h * (HD / 2) + d + e] * f[e];
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < REP; r++) ss[h][r][k] = s[r];
        }
        __syncthreads();
        for (int r = warp; r < REP; r += 4) {                     // (2) a warp a query head: probabilities, max and sum
            float v[2], p[2];
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int k = lane + 32 * j;
                float x = ss[0][r][k] + ss[1][r][k];
                if (softcap > 0.f) x = softcap * tanhf(x / softcap);
                v[j] = base + k < hi ? x : -1e30f;
            }
            float mx = fmaxf(v[0], v[1]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float mo = sm_m[r], mn = fmaxf(mo, mx);
#pragma unroll
            for (int j = 0; j < 2; j++) p[j] = base + lane + 32 * j < hi ? __expf(v[j] - mn) : 0.f;
            ss[0][r][lane] = p[0]; ss[0][r][lane + 32] = p[1];
            float sum = p[0] + p[1];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (lane == 0) { const float a = __expf(mo - mn); sm_a[r] = a; sm_l[r] = sm_l[r] * a + sum; sm_m[r] = mn; }
        }
        __syncthreads();
        {                                                          // (3) P V: values 2 dp, 2 dp + 1, keys kg, kg + KG, ...
            const int kn = min(T, hi - base);
#pragma unroll
            for (int r = 0; r < REP; r++) { const float a = sm_a[r]; acc[r][0] *= a; acc[r][1] *= a; }
            __half2 vv[T / KG];                                    // (all loads first: one memory latency a tile)
#pragma unroll
            for (int j = 0; j < T / KG; j++) {
                const int k = kg + j * KG;
                vv[j] = k < kn ? *(const __half2*)(vb + (size_t)krow(base + k, cap) * HD + 2 * dp) : __floats2half2_rn(0.f, 0.f);
            }
#pragma unroll
            for (int j = 0; j < T / KG; j++) {
                const int k = kg + j * KG;
                if (k < kn) {
                    const float2 v = __half22float2(vv[j]);
#pragma unroll
                    for (int r = 0; r < REP; r++) { const float pk = ss[0][r][k]; acc[r][0] += pk * v.x; acc[r][1] += pk * v.y; }
                }
            }
        }
        __syncthreads();
    }
    if (nw == 0) break;
    }
#pragma unroll
    for (int r = 0; r < REP; r++) { so[kg][r][2 * dp] = acc[r][0]; so[kg][r][2 * dp + 1] = acc[r][1]; }
    __syncthreads();
    for (int idx = tid; idx < REP * HD; idx += 128) {
        const int r = idx / HD, i = idx % HD;
        float o = 0.f;
#pragma unroll
        for (int g = 0; g < KG; g++) o += so[g][r][i];
        float* pp = part + (((size_t)t * nh + kh * REP + r) * nch + c) * (HD + 2);
        if (i == 0) { pp[0] = sm_m[r]; pp[1] = sm_l[r]; }
        pp[2 + i] = o;
    }
}
#define ATTN_PART2(HD, REP) extern "C" __global__ void __launch_bounds__(128) k_attn_p2_##HD##_##REP( \
    const float* q, const __half* kc, const __half* vc, float* part, const int* in, int nh, int cap, float scale, \
    int window, float softcap, int ch, int nch, int nw) { attn_part2<HD, REP>(q, kc, vc, part, in, nh, cap, scale, window, softcap, ch, nch, nw); }
ATTN_PART2(64, 3) ATTN_PART2(64, 4) ATTN_PART2(64, 5) ATTN_PART2(64, 6) ATTN_PART2(64, 7) ATTN_PART2(64, 8)
ATTN_PART2(128, 3) ATTN_PART2(128, 4) ATTN_PART2(128, 5) ATTN_PART2(128, 6) ATTN_PART2(128, 7) ATTN_PART2(128, 8)

// prompt-chunk attention on fp16 tensor cores (sm_80+): the nt tokens of a chunk at positions pos .. pos + nt - 1
// (pos = in[8], so a captured graph serves every chunk) against the cache rows [0, pos + t], causal. Query rows are
// r = t * G + j (the G query heads of K/V head blockIdx.y); a block of 4 warps takes 64 rows (16 a warp) against key
// tiles of 64 positions with a running max and sum per row. Q is scaled and rounded to fp16, P is rounded to fp16 for
// P V, the sums and the output are fp32. The blocks with the longest rows start first. Shared memory: K and V tiles,
// 64 x (HD + 8) halves each.
__device__ __forceinline__ unsigned fa_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<unsigned*>(&h);
}
#define FA_MMA(c, a0, a1, a2, a3, b0, b1) \
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))

template <int HD, int G>
__device__ __forceinline__ void fa_chunk(const float* q, const __half* kc, const __half* vc, float* out, const int* in,
                                         int nh, int nt, int cap, float scale) {
#if __CUDA_ARCH__ >= 800
    constexpr int LD = HD + 8, KS = HD / 16, NS = HD / 8;
    extern __shared__ __align__(16) unsigned char fsm[];
    __half* Ks = reinterpret_cast<__half*>(fsm);
    __half* Vs = Ks + 64 * LD;
    const int hk = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, t4 = lane & 3;
    const int pos0 = in[8];
    const int R = G * nt, r0 = (gridDim.x - 1 - blockIdx.x) * 64;
    const int ra = r0 + 16 * warp + gid, rb = ra + 8;
    const int ca = min(ra, R - 1), cb = min(rb, R - 1);
    const int ta = ca / G, tb = cb / G;
    const int la = pos0 + ta, lb = pos0 + tb;               // the last position each row sees
    const int lmax = pos0 + min(r0 + 63, R - 1) / G;
    unsigned qa[KS][4];
    {
        const float* pa = q + ((size_t)ta * nh + hk * G + ca % G) * HD;
        const float* pb = q + ((size_t)tb * nh + hk * G + cb % G) * HD;
#pragma unroll
        for (int k = 0; k < KS; k++) {
            const int d = 16 * k + 2 * t4;
            qa[k][0] = fa_h2(pa[d] * scale, pa[d + 1] * scale);
            qa[k][1] = fa_h2(pb[d] * scale, pb[d + 1] * scale);
            qa[k][2] = fa_h2(pa[d + 8] * scale, pa[d + 9] * scale);
            qa[k][3] = fa_h2(pb[d + 8] * scale, pb[d + 9] * scale);
        }
    }
    float o[NS][4];
#pragma unroll
    for (int n = 0; n < NS; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float ma = -1e30f, mb = -1e30f, sa = 0.0f, sb = 0.0f;
    const __half* kb = kc + (size_t)hk * cap * HD;
    const __half* vb = vc + (size_t)hk * cap * HD;
    for (int p0 = 0; p0 <= lmax; p0 += 64) {
        __syncthreads();
#pragma unroll
        for (int h = 0; h < HD / 16; h++) {                 // 64 positions x HD / 8 pieces of 8 halves, K and V
            const int idx = tid + 128 * h, p = idx / (HD / 8), pc = idx % (HD / 8);
            const size_t row = (size_t)min(p0 + p, cap - 1) * HD + 8 * pc;
            *reinterpret_cast<uint4*>(Ks + p * LD + 8 * pc) = *reinterpret_cast<const uint4*>(kb + row);
            *reinterpret_cast<uint4*>(Vs + p * LD + 8 * pc) = *reinterpret_cast<const uint4*>(vb + row);
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; n++) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            const __half* kr = Ks + (8 * n + gid) * LD + 2 * t4;
#pragma unroll
            for (int k = 0; k < KS; k++) {
                const unsigned b0 = *reinterpret_cast<const unsigned*>(kr + 16 * k), b1 = *reinterpret_cast<const unsigned*>(kr + 16 * k + 8);
                FA_MMA(s[n], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b0, b1);
            }
        }
        float mxa = -1e30f, mxb = -1e30f;
#pragma unroll
        for (int n = 0; n < 8; n++) {
            const int pc = p0 + 8 * n + 2 * t4;
            if (pc > la) s[n][0] = -1e30f;
            if (pc + 1 > la) s[n][1] = -1e30f;
            if (pc > lb) s[n][2] = -1e30f;
            if (pc + 1 > lb) s[n][3] = -1e30f;
            mxa = fmaxf(mxa, fmaxf(s[n][0], s[n][1]));
            mxb = fmaxf(mxb, fmaxf(s[n][2], s[n][3]));
        }
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 1)); mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 2));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 1)); mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 2));
        const float na = fmaxf(ma, mxa), nb = fmaxf(mb, mxb);
        const float fa = __expf(ma - na), fb = __expf(mb - nb);
        ma = na; mb = nb;
        sa *= fa; sb *= fb;
#pragma unroll
        for (int n = 0; n < NS; n++) { o[n][0] *= fa; o[n][1] *= fa; o[n][2] *= fb; o[n][3] *= fb; }
        unsigned pf[4][4];
#pragma unroll
        for (int n = 0; n < 8; n++) {
            const float e0 = __expf(s[n][0] - na), e1 = __expf(s[n][1] - na), e2 = __expf(s[n][2] - nb), e3 = __expf(s[n][3] - nb);
            sa += e0 + e1; sb += e2 + e3;
            pf[n >> 1][(n & 1) * 2] = fa_h2(e0, e1);
            pf[n >> 1][(n & 1) * 2 + 1] = fa_h2(e2, e3);
        }
        const int m8 = lane >> 3, r8 = lane & 7;            // O += P V: 16 positions a step; V fragments by ldmatrix.trans
#pragma unroll
        for (int k = 0; k < 4; k++) {
#pragma unroll
            for (int n = 0; n < NS; n += 2) {
                const __half* addr = Vs + (16 * k + (m8 & 1) * 8 + r8) * LD + 8 * n + (m8 >> 1) * 8;
                unsigned b0, b1, b2, b3;
                const unsigned sad = (unsigned)__cvta_generic_to_shared(addr);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(sad));
                FA_MMA(o[n], pf[k][0], pf[k][1], pf[k][2], pf[k][3], b0, b1);
                FA_MMA(o[n + 1], pf[k][0], pf[k][1], pf[k][2], pf[k][3], b2, b3);
            }
        }
    }
    sa += __shfl_xor_sync(0xffffffffu, sa, 1); sa += __shfl_xor_sync(0xffffffffu, sa, 2);
    sb += __shfl_xor_sync(0xffffffffu, sb, 1); sb += __shfl_xor_sync(0xffffffffu, sb, 2);
    const float ia = 1.0f / sa, ib = 1.0f / sb;
    float* oa = out + ((size_t)ta * nh + hk * G + ca % G) * HD;
    float* ob = out + ((size_t)tb * nh + hk * G + cb % G) * HD;
#pragma unroll
    for (int n = 0; n < NS; n++) {
        const int d = 8 * n + 2 * t4;
        if (ra < R) { oa[d] = o[n][0] * ia; oa[d + 1] = o[n][1] * ia; }
        if (rb < R) { ob[d] = o[n][2] * ib; ob[d + 1] = o[n][3] * ib; }
    }
#endif
}
#define FA_CHUNK(HD, G) extern "C" __global__ void __launch_bounds__(128) k_fa_chunk_##HD##_##G(const float* q, \
    const __half* kc, const __half* vc, float* out, const int* in, int nh, int nt, int cap, float scale) { \
    fa_chunk<HD, G>(q, kc, vc, out, in, nh, nt, cap, scale); }
FA_CHUNK(64, 1) FA_CHUNK(64, 2) FA_CHUNK(64, 4) FA_CHUNK(64, 8)
FA_CHUNK(128, 1) FA_CHUNK(128, 2) FA_CHUNK(128, 4) FA_CHUNK(128, 8)
FA_CHUNK(96, 1) FA_CHUNK(96, 2) FA_CHUNK(96, 4) FA_CHUNK(96, 8)
FA_CHUNK(64, 3) FA_CHUNK(64, 5) FA_CHUNK(64, 6) FA_CHUNK(64, 7)
FA_CHUNK(128, 3) FA_CHUNK(128, 5) FA_CHUNK(128, 6) FA_CHUNK(128, 7)

// Decode attention on fp16 tensor cores for a group of REP <= 8 query heads a K/V head (the same chunks, workers and
// partials as attn_part): the group's rows (padded to 16) are the A operand, each warp takes 16 keys of every 64 of a
// chunk (S = Q K^T: two m16n8k16 tiles a k-step; O += P V: one k-step, V fragments by ldmatrix.trans), with its own
// running max and sum; the 4 warps are combined at the end. Q is scaled and rounded to fp16 and P is rounded to fp16
// (as k_fa_chunk); the sums and the output are fp32. No block-wide barrier in the key loop.
template <int HD, int REP>
__device__ __forceinline__ void attn_tc(const float* q, const __half* kc, const __half* vc, float* part, const int* in,
                                        int nh, int cap, float scale, int window, float softcap, int ch, int nch, int nw) {
#if __CUDA_ARCH__ >= 800
    constexpr int LD = HD + 8, KS = HD / 16, NS = HD / 8, PC = HD / 8;
    __shared__ __align__(16) __half kvs[4][2][16 * LD];      // (after the key loop: the warps' outputs, 4 x 8 x HD floats)
    __shared__ float wm[4][8], wl[4][8];
    float* wo = reinterpret_cast<float*>(&kvs[0][0][0]);
    const int kh = blockIdx.x, t = blockIdx.y, c = blockIdx.z, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, gid = lane >> 2, t4 = lane & 3;
    const int pos = in[8] + t;
    const int start = (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
    if (nw == 0 && max(c * ch, start) >= min((c + 1) * ch, pos + 1)) return;
    unsigned qa[KS][4];
    {
        const float* pa = q + ((size_t)t * nh + kh * REP + min(gid, REP - 1)) * HD;
        const float sa_ = gid < REP ? scale : 0.f;
#pragma unroll
        for (int k = 0; k < KS; k++) {
            const int d = 16 * k + 2 * t4;
            qa[k][0] = fa_h2(pa[d] * sa_, pa[d + 1] * sa_);
            qa[k][1] = 0u;                                          // (rows 8-15: none; REP <= 8)
            qa[k][2] = fa_h2(pa[d + 8] * sa_, pa[d + 9] * sa_);
            qa[k][3] = 0u;
        }
    }
    float o[NS][4];
#pragma unroll
    for (int n = 0; n < NS; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float ma = -1e30f, sa = 0.0f;
    const __half* kb = kc + (size_t)kh * cap * HD;
    const __half* vb = vc + (size_t)kh * cap * HD;
    __half* Ks = kvs[warp][0];
    __half* Vs = kvs[warp][1];
    for (int cc = c; cc * ch <= pos; cc += nw) {
    const int lo = max(cc * ch, start), hi = min((cc + 1) * ch, pos + 1);
    for (int b0 = cc * ch; b0 < hi; b0 += 64) {
        const int base = b0 + 16 * warp;
        if (base + 16 <= lo || base >= hi) continue;
        uint4 kr[16 * PC / 32], vr[16 * PC / 32];                   // 16 keys x HD / 8 pieces of 8 halves, K and V
#pragma unroll
        for (int h = 0; h < 16 * PC / 32; h++) {
            const int idx = lane + 32 * h, p = idx / PC, pc = idx % PC, kk = base + p;
            if (kk >= lo && kk < hi) {
                const size_t row = (size_t)krow(kk, cap) * HD + 8 * pc;
                kr[h] = *reinterpret_cast<const uint4*>(kb + row);
                vr[h] = *reinterpret_cast<const uint4*>(vb + row);
            } else {
                kr[h] = vr[h] = make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int h = 0; h < 16 * PC / 32; h++) {
            const int idx = lane + 32 * h, p = idx / PC, pc = idx % PC;
            *reinterpret_cast<uint4*>(Ks + p * LD + 8 * pc) = kr[h];
            *reinterpret_cast<uint4*>(Vs + p * LD + 8 * pc) = vr[h];
        }
        __syncwarp();
        float s[2][4];
#pragma unroll
        for (int n = 0; n < 2; n++) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            const __half* kp = Ks + (8 * n + gid) * LD + 2 * t4;
#pragma unroll
            for (int k = 0; k < KS; k++) {
                const unsigned c0 = *reinterpret_cast<const unsigned*>(kp + 16 * k), c1 = *reinterpret_cast<const unsigned*>(kp + 16 * k + 8);
                FA_MMA(s[n], qa[k][0], qa[k][1], qa[k][2], qa[k][3], c0, c1);
            }
        }
        float mx = -1e30f;
#pragma unroll
        for (int n = 0; n < 2; n++) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int kk = base + 8 * n + 2 * t4 + j;
                float x = s[n][j];
                if (softcap > 0.f) x = softcap * tanhf(x / softcap);
                s[n][j] = (kk >= lo && kk < hi) ? x : -1e30f;
                mx = fmaxf(mx, s[n][j]);
            }
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float na = fmaxf(ma, mx), fa = __expf(ma - na);
        ma = na; sa *= fa;
#pragma unroll
        for (int n = 0; n < NS; n++) { o[n][0] *= fa; o[n][1] *= fa; }
        unsigned pf[4];
#pragma unroll
        for (int n = 0; n < 2; n++) {
            const float e0 = s[n][0] > -1e29f ? __expf(s[n][0] - na) : 0.f, e1 = s[n][1] > -1e29f ? __expf(s[n][1] - na) : 0.f;
            sa += e0 + e1;
            pf[n * 2] = fa_h2(e0, e1);
            pf[n * 2 + 1] = 0u;
        }
        const int m8 = lane >> 3, r8 = lane & 7;
#pragma unroll
        for (int n = 0; n < NS; n += 2) {
            const __half* addr = Vs + ((m8 & 1) * 8 + r8) * LD + 8 * n + (m8 >> 1) * 8;
            unsigned v0, v1, v2, v3;
            const unsigned sad = (unsigned)__cvta_generic_to_shared(addr);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(sad));
            FA_MMA(o[n], pf[0], pf[1], pf[2], pf[3], v0, v1);
            FA_MMA(o[n + 1], pf[0], pf[1], pf[2], pf[3], v2, v3);
        }
        __syncwarp();
    }
    if (nw == 0) break;
    }
    sa += __shfl_xor_sync(0xffffffffu, sa, 1); sa += __shfl_xor_sync(0xffffffffu, sa, 2);
    __syncthreads();                                               // (every warp is out of the key loop: wo reuses kvs)
    if (t4 == 0) { wm[warp][gid] = ma; wl[warp][gid] = sa; }
#pragma unroll
    for (int n = 0; n < NS; n++) {
        wo[(warp * 8 + gid) * HD + 8 * n + 2 * t4] = o[n][0]; wo[(warp * 8 + gid) * HD + 8 * n + 2 * t4 + 1] = o[n][1];
    }
    __syncthreads();
    for (int idx = tid; idx < REP * HD; idx += 128) {
        const int r = idx / HD, i = idx % HD;
        float M = -1e30f;
#pragma unroll
        for (int w = 0; w < 4; w++) M = fmaxf(M, wm[w][r]);
        float L = 0.f, ov = 0.f;
#pragma unroll
        for (int w = 0; w < 4; w++) { const float f = __expf(wm[w][r] - M); L += wl[w][r] * f; ov += wo[(w * 8 + r) * HD + i] * f; }
        float* pp = part + (((size_t)t * nh + kh * REP + r) * nch + c) * (HD + 2);
        if (i == 0) { pp[0] = M; pp[1] = L; }
        pp[2 + i] = ov;
    }
#endif
}
#define ATTN_TC(HD, REP) extern "C" __global__ void __launch_bounds__(128) k_attn_tc_##HD##_##REP( \
    const float* q, const __half* kc, const __half* vc, float* part, const int* in, int nh, int cap, float scale, \
    int window, float softcap, int ch, int nch, int nw) { attn_tc<HD, REP>(q, kc, vc, part, in, nh, cap, scale, window, softcap, ch, nch, nw); }
ATTN_TC(64, 2) ATTN_TC(64, 3) ATTN_TC(64, 4) ATTN_TC(64, 5) ATTN_TC(64, 6) ATTN_TC(64, 7) ATTN_TC(64, 8)
ATTN_TC(128, 2) ATTN_TC(128, 3) ATTN_TC(128, 4) ATTN_TC(128, 5) ATTN_TC(128, 6) ATTN_TC(128, 7) ATTN_TC(128, 8)

extern "C" {

// the chunks of k_attn_part for query head blockIdx.x of token blockIdx.y, combined in chunk order
__global__ void k_attn_merge(const float* part, float* out, const int* in, int nh, int hd, int ch, int nch, int window,
                             int nw) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int pos = in[8] + t;
    const int start = (window > 0 && pos + 1 > window) ? pos + 1 - window : 0;
    const int c0 = nw ? 0 : start / ch, c1 = nw ? min(nw - 1, pos / ch) : pos / ch;
    const float* p = part + ((size_t)t * nh + h) * nch * (hd + 2);
    // the chunks' maxima and weights are taken once by the block (independent loads), then each value of the head
    __shared__ float sf[1024], red[32];
    float M = -1e30f;
    for (int c = c0 + threadIdx.x; c <= c1; c += blockDim.x) M = fmaxf(M, p[(size_t)c * (hd + 2)]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = M;
    __syncthreads();
    M = -1e30f;
    for (int w = 0; w < (int)(blockDim.x >> 5); w++) M = fmaxf(M, red[w]);
    __syncthreads();
    float L = 0.f;
    for (int c = c0 + threadIdx.x; c <= c1; c += blockDim.x) {
        const float f = __expf(p[(size_t)c * (hd + 2)] - M);
        sf[c - c0] = f;
        L += p[(size_t)c * (hd + 2) + 1] * f;
    }
    L = block_sum(L, red);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        float o = 0.f;
        for (int c = c0; c <= c1; c++) o += p[(size_t)c * (hd + 2) + 2 + i] * sf[c - c0];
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

// rows of x at a stride (one per token, blockIdx.y): x[row] = x[row] * rsqrt(mean(x[row]^2) + eps) * w, in place.
// OLMo 3: the full-width q/k RMSNorm (nh*hd and nkv*hd) over the q/ k rows of the qkv buffer before the head split
__global__ void k_rms_s(float* x, const float* w, int len, int stride, float eps) {
    __shared__ float red[32];
    x += (size_t)blockIdx.y * stride;
    float s = 0.f;
    for (int i = threadIdx.x; i < len; i += blockDim.x) s += x[i] * x[i];
    s = block_sum(s, red);
    const float r = rsqrtf(s / len + eps);
    for (int i = threadIdx.x; i < len; i += blockDim.x) x[i] = x[i] * r * w[i];
}

// x[t] = src[idx[t]] for the rows idx[t] >= 0 (Molmo3 image rows over the token embeddings of the chunk's tokens)
__global__ void k_emb_rows(float* x, const float* src, const int* idx, int n, int H) {
    const int t = blockIdx.y;
    const int r = idx[t];
    if (r < 0) return;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += gridDim.x * blockDim.x)
        x[(long long)t * H + i] = src[(long long)r * H + i];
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
        else if (kind == 1) kc[((size_t)h * cap + krow(pos, cap)) * hd + i] = __float2half(o);
        else vc[((size_t)h * cap + krow(pos, cap)) * hd + i] = __float2half(o);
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
        const size_t rw = (size_t)krow(tt, cap) * hd;
        for (int j = 0; j < per; j++) s += qr[j] * __half2float(kb[rw + lane + 32 * j]);
        s = warp_sum(s) * scale;
        if (softcap > 0.f) s = softcap * tanhf(s / softcap);
        const float mn = fmaxf(m, s);
        const float a = __expf(m - mn), p = __expf(s - mn);
        l = l * a + p;
        for (int j = 0; j < per; j++) acc[j] = acc[j] * a + p * __half2float(vb[rw + lane + 32 * j]);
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


_RUNS = [0]                 # kernels launched through _run (an input quantized for the Q4_K products is stale after any)


def _run(name, grid, block, args, smem=0):
    _RUNS[0] += 1
    import cupy as cp
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        _kern(name)(grid if isinstance(grid, tuple) else (grid,), (block,), args, shared_mem=smem)


def _cu(t):
    return dense_q._cuc(t)


def _i(v):
    return np.int32(v)


def _f(v):
    return np.float32(v)


def chunk_fa(m, dev=None):
    """a prompt chunk's attention runs k_fa_chunk (sm_80+, these head sizes / groupings, not Gemma): it builds no mask and
    reads the cache in place, so its memory does not grow with the context"""
    hd, rep = m.hd, m.nh // m.nkv
    return (not m.gemma and (hd in (64, 128) and 1 <= rep <= 8 or hd == 96 and rep in (1, 2, 4, 8))
            and torch.cuda.is_available() and torch.cuda.get_device_capability(dev or m.dev)[0] >= 8
            and os.environ.get("KINDI_DENSE_FA", "1") != "0")


def chunk_scratch(m, cap, n, fa=None):
    """bytes a prompt chunk of n tokens allocates while it runs at the end of a context of cap positions, in the parts that
    grow with the position (DenseRef.kv_fit adds them to its reserve). The larger of the two prompt routes:
    the card's chunk graph without k_fa_chunk (Decoder.run / _chunk_attn: the fp16 mask (n, cap) built while the previous
    one is alive, its two bool masks, and copies of the K and V rows of a K/V head for its query heads in the
    memory-efficient attention), and DenseRef.attn (fp32 K and V rows of a K/V head, the bool mask, and three fp32 score
    blocks of 4M values). With k_fa_chunk the graph adds nothing."""
    fa = chunk_fa(m) if fa is None else fa
    rep, hd = m.nh // m.nkv, m.hd
    graph = 0 if fa else 2 * n * cap * 2 + 2 * n * cap + 8 * cap + 2 * rep * cap * hd * 2
    ref = 2 * cap * hd * 4 + n * cap + 3 * (4 << 20) * 4
    return max(graph, ref)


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
        # the quantized cache (kindi/kvq.py, KINDI_KVQ): k_rope_store writes a pass's rows into its fp16 ring, k_kvq_store
        # rotates the V rows there and writes their codes, k_kvq_kgrp codes the key groups the pass completes; the
        # attention reads the ring and the codes (_kvq_attn)
        self.kvq = st.get("kvq")
        if self.kvq is not None:
            if n > self.kvq.rr - self.kvq.win:
                raise ValueError("the quantized K/V ring serves passes of at most %d tokens" % (self.kvq.rr - self.kvq.win))
            for l in range(m.L):
                st["k"][l], st["v"][l] = self.kvq.kr[l], self.kvq.vr[l]
        for l in range(m.L):                                   # (the K/V rows of every layer exist before the graph;
            for kv in ("k", "v"):                              #  a sliding-window layer keeps a ring: DenseRef.kv_rows)
                if l not in st[kv]:
                    st[kv][l] = torch.zeros(m.nkv, m.kv_rows(l, self.cap), m.hd, device=dev, dtype=torch.float16)
        self.rows = [int(st["k"][l].shape[1]) for l in range(m.L)]
        self.ring = [l for l in range(m.L) if self.rows[l] < self.cap]
        if self.ring and n > self.rows[self.ring[0]] - m.window:
            raise ValueError("a K/V ring serves passes of at most %d tokens" % (self.rows[self.ring[0]] - m.window))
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
        from . import dense_tc
        # one token: the Q4_K products read the input as int8 runs (dp4a), quantized once for the products that share it
        self.mvq = (n == 1 and not tc and str(dev).startswith("cuda") and dense_tc.mvq_ok())
        self._qsrc = None
        self.mvq_types = tuple(int(t) for t in os.environ.get("KINDI_DENSE_MVQ_TYPES", "12").split(","))
        if tc or self.mvq:
            mc = max(H, self.qd, ff)
            self.xq = torch.zeros(n, mc, device=dev, dtype=torch.int8)
            self.xs = torch.zeros(n, mc // 32, device=dev, dtype=torch.float32)
            self.xq_c, self.xs_c = _cu(self.xq), _cu(self.xs)
        for nm in ("x", "xn", "tmp", "qkv", "qo", "ao", "gu", "act", "logits"):
            setattr(self, nm + "_c", _cu(getattr(self, nm)))
        self.in_c = _cu(self.dev_in)
        self.tok_c = self.in_c[32:]
        self.eb_rows_c = None                   # (Molmo3) the image rows on the card; None: the token embeddings only
        self.eb_idx_t = torch.full((n,), -1, device=dev, dtype=torch.int32)     # row per token of the chunk (-1: none)
        self.eb_idx_c = _cu(self.eb_idx_t)
        pos = torch.arange(self.cap, dtype=torch.float64)

        def table(inv, scale=1.0):              # scale: YaRN attention_factor (cos/sin * mscale, OLMo 3 full layers)
            ang = pos[:, None] * inv[None, :]
            return (ang.cos() * scale).float().contiguous().to(dev), (ang.sin() * scale).float().contiguous().to(dev)

        self.cs_g = table(m.inv_freq.double(), getattr(m, "rope_scale", 1.0))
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
        self.split = n <= MAXN and (rep in (1, 2, 4, 8) and hd in (64, 96, 128, 256) or 1 <= rep <= 8 and hd in (64, 128)) and os.environ.get("KINDI_DENSE_SPLIT_ATTN", "1") != "0"
        if self.kvq is not None:
            self.split = n <= MAXN
        if self.split:                          # split attention: chunks of ch keys, at most 128 chunks
            # keys a block of the split attention takes: chunks fixed by absolute position (one formula for a decode step and a
            # check pass), at most 128 of them a token
            # workers (KINDI_DENSE_ATTN_NW, 0 = one block a chunk): each takes every nw-th chunk of 64 keys, so a short
            # context runs as many blocks as it has chunks and a long one nw blocks a K/V head
            self.nw = min(1024, int(os.environ.get("KINDI_DENSE_ATTN_NW", "32")))
            ch0 = int(os.environ.get("KINDI_DENSE_ATTN_CH", "64" if self.nw else "256"))
            if self.nw:
                self.ch, self.nch = ch0, self.nw
            else:
                self.ch = ch0 * max(1, -(-self.cap // (ch0 * 128)))
                self.nch = -(-self.cap // self.ch)
            self.apart = z(n * nh * self.nch * (hd + 2))
            # KINDI_DENSE_ATTN2: the three-phase kernel for groups of at least this many query heads (default 5; 0 = never)
            a2 = int(os.environ.get("KINDI_DENSE_ATTN2", "5"))
            self.part_kernel = ("k_attn_p2_%d_%d" if a2 and rep >= max(3, a2) and hd in (64, 128) else "k_attn_part_%d_%d") % (hd, rep)
            # KINDI_DENSE_ATTN_TC: the tensor-core kernel (sm_80+) for groups of at least this many query heads (default 4)
            atc = int(os.environ.get("KINDI_DENSE_ATTN_TC", "4"))
            if atc and max(2, atc) <= rep <= 8 and hd in (64, 128) and str(dev).startswith("cuda") and \
                    torch.cuda.get_device_capability(dev)[0] >= 8:
                self.part_kernel = "k_attn_tc_%d_%d" % (hd, rep)
            self.apart_c = _cu(self.apart)
        # a prompt chunk's attention on fp16 tensor cores (k_fa_chunk: graph-safe, the position is read on the card); other
        # head sizes / groupings and cards before sm_80 keep PyTorch's memory-efficient attention with a mask (no graph)
        self.fa = tc and n > MAXN and chunk_fa(m, dev)
        self.graph = None
        self.use_graph = graph
        self._built = False

    def _chunk_attn_win(self, l, scale, window, softcap):
        """a prompt chunk of a model with sliding windows or an attention soft cap (Gemma): the keys the chunk sees, read by
        position (a ring's rows too); scores in fp32 in query blocks (DenseRef.attn's form), so the transient memory stays
        near 16 MB at any context"""
        m, n = self.m, self.n
        nh, nkv, hd = m.nh, m.nkv, m.hd
        p0, rows = self._pos0, self.rows[l]
        S = p0 + n
        lo = max(0, p0 - window + 1) if window else 0
        kidx = torch.arange(lo, S, device=m.dev)
        if rows < self.cap:
            K, V = self.st["k"][l][:, kidx % rows], self.st["v"][l][:, kidx % rows]
        else:
            K, V = self.st["k"][l][:, lo:S], self.st["v"][l][:, lo:S]
        q = self.qo.view(n, nh, hd)
        ao = self.ao.view(n, nh, hd)
        qpos = torch.arange(p0, S, device=m.dev)[:, None]
        rep = nh // nkv
        # KINDI_DENSE_GATTN: sdpa (fp16 memory-efficient attention, no soft cap; the default without one), tf32 (scores
        # with TF32 products; the default with a soft cap), fp32
        mode = os.environ.get("KINDI_DENSE_GATTN") or ("tf32" if softcap else "sdpa")
        if mode == "sdpa" and not softcap:       # fp16 memory-efficient attention with the window as a mask
            ok = kidx[None, :] <= qpos
            if window:
                ok = ok & (kidx[None, :] > qpos - window)
            mask = torch.zeros(ok.shape, device=m.dev, dtype=torch.float16).masked_fill_(~ok, float("-inf"))[None, None]
            qh = q.transpose(0, 1).half()
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
                for g in range(nkv):
                    kk = K[g][None, None].expand(1, rep, K.shape[1], hd)
                    vv = V[g][None, None].expand(1, rep, K.shape[1], hd)
                    o = torch.nn.functional.scaled_dot_product_attention(qh[None, g * rep:(g + 1) * rep], kk, vv,
                                                                         attn_mask=mask, scale=scale)
                    ao[:, g * rep:(g + 1) * rep].copy_(o[0].transpose(0, 1))
            return
        tb = max(16, min(n, (1 << 22) // max(1, rep * K.shape[1])))
        tf = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = mode == "tf32"     # (TF32 products: inputs rounded as fp16 K/V already are)
        try:
            for g in range(nkv):
                kk, vv = K[g].float(), V[g].float()
                for t0 in range(0, n, tb):
                    t1 = min(n, t0 + tb)
                    s = torch.einsum("thd,sd->hts", q[t0:t1, g * rep:(g + 1) * rep], kk) * scale
                    if softcap:
                        s = softcap * torch.tanh(s / softcap)
                    ok = kidx[None, :] <= qpos[t0:t1]
                    if window:
                        ok = ok & (kidx[None, :] > qpos[t0:t1] - window)
                    s = s.masked_fill(~ok[None], float("-inf"))
                    ao[t0:t1, g * rep:(g + 1) * rep] = torch.einsum("hts,sd->thd", torch.softmax(s, -1), vv)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf

    def _chunk_attn(self, l, scale):
        """a prompt chunk (n > 8 tokens): memory-efficient fp16 attention over the cache, one K/V head at a time with its
        rows expanded (not copied) to its query heads, so the transient memory does not grow with the context"""
        m, n = self.m, self.n
        nh, nkv, hd = m.nh, m.nkv, m.hd
        if m.gemma:
            loc = m.is_local(l)
            return self._chunk_attn_win(l, scale, m.window if loc else 0, m.attn_cap)
        if m.window and m.is_local(l):           # OLMo 3's sliding layers: the windowed path (k_fa_chunk has no window)
            return self._chunk_attn_win(l, scale, m.window, m.attn_cap)
        if self.fa:
            _run("k_fa_chunk_%d_%d" % (hd, nh // nkv), ((nh // nkv * n + 63) // 64, nkv), 128,
                 (self.qo_c, _cu(self.st["k"][l]), _cu(self.st["v"][l]), self.ao_c, self.in_c, _i(nh), _i(n), _i(self.cap),
                  _f(scale)), smem=4 * 64 * (hd + 8))
            return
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

    def _kvq_attn(self, l, scale):
        """the attention of the pass over the quantized cache (kindi/kvq.py): its new rows stored (V codes and rotated ring
        rows, the completed key groups' codes), the split decode kernel over ring and codes (n <= 8) or a prompt chunk's
        attention over the layer's rows expanded to fp16 in the shared scratch; the output (in V's rotated space) rotated
        back"""
        from . import kvq
        m, n, c = self.m, self.n, self.kvq
        nh, nkv, hd = m.nh, m.nkv, m.hd
        P = kvq._p
        i32 = np.int32
        c.store_dev(l, self.in_c, n)
        if n <= MAXN:
            kvq._run("k_kvq_attn_%d_%d_%d" % (hd, nh // nkv, c.bits), (nkv, n, self.nch), 128, (
                self.qo_c, P(c.kr[l]), P(c.vr[l]), P(c.kq[l]), P(c.vq[l]), P(c.kz[l]), P(c.vs[l]), self.apart_c, self.in_c,
                i32(nh), i32(c.rr), i32(c.cap), _f(scale), i32(max(1, c.win)), i32(self.ch), i32(self.nch), i32(self.nw),
                P(c.lut)))
            _run("k_attn_merge", (nh, n), 128, (self.apart_c, self.ao_c, self.in_c, _i(nh), _i(hd), _i(self.ch), _i(self.nch),
                                               _i(0), _i(self.nw)))
        else:
            ko, vo = c.scratch()
            rpb = 256 // (hd // 8)
            kvq._run("k_kvq_deq_%d_%d" % (hd, c.bits), ((c.cap + rpb - 1) // rpb, nkv, 2), 256, (
                P(c.kq[l]), P(c.vq[l]), P(c.kz[l]), P(c.vs[l]), P(c.kr[l]), P(c.vr[l]), P(ko), P(vo), self.in_c, i32(n),
                i32(c.rr), i32(c.cap), i32(c.win), P(c.lut)))
            if self.fa:
                _run("k_fa_chunk_%d_%d" % (hd, nh // nkv), ((nh // nkv * n + 63) // 64, nkv), 128,
                     (self.qo_c, _cu(ko), _cu(vo), self.ao_c, self.in_c, _i(nh), _i(n), _i(c.cap), _f(scale)),
                     smem=4 * 64 * (hd + 8))
            else:
                S, rep = self._pos0 + n, nh // nkv
                q = self.qo.view(n, nh, hd).transpose(0, 1).half()
                ao = self.ao.view(n, nh, hd)
                with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
                    for g in range(nkv):
                        kk = ko[g, :S][None, None].expand(1, rep, S, hd)
                        vv = vo[g, :S][None, None].expand(1, rep, S, hd)
                        o = torch.nn.functional.scaled_dot_product_attention(q[None, g * rep:(g + 1) * rep], kk, vv,
                                                                             attn_mask=self._mask, scale=scale)
                        ao[:, g * rep:(g + 1) * rep].copy_(o[0].transpose(0, 1))
        kvq._run("k_kvq_rot_%d" % hd, n * nh, hd, (self.ao_c, i32(1), P(c.lut)))

    def _attn(self, kc, vc, scale, window, softcap, rows=None):
        """attention of the pass's n tokens over the cache (their own K/V rows written): split over chunks of keys and
        merged, or one block a query head (head sizes / grouping without a split kernel)"""
        m, n = self.m, self.n
        nh, nkv, hd = m.nh, m.nkv, m.hd
        if self.split:
            _run(self.part_kernel, (nkv, n, self.nch), 128, (
                self.qo_c, kc, vc, self.apart_c, self.in_c, _i(nh), _i(rows or self.cap), _f(scale), _i(window), _f(softcap),
                _i(self.ch), _i(self.nch), _i(self.nw)))
            _run("k_attn_merge", (nh, n), 128, (self.apart_c, self.ao_c, self.in_c, _i(nh), _i(hd), _i(self.ch), _i(self.nch),
                                               _i(window), _i(self.nw)))
        else:
            _run("k_attn", (nh, n), 256, (self.qo_c, kc, vc, self.ao_c, self.in_c, _i(nh), _i(nkv), _i(hd), _i(rows or self.cap),
                                          _f(scale), _i(window), _f(softcap)))

    # ------------------------------------------------------------------ build
    def _layer(self, l):
        m = self.m
        p = "blk.%d." % l
        pre = getattr(m, "pre_norm", True)            # False (OLMo 3): the sublayers read the residual stream
        d = {"an": _cu(m.t(p + "attn_norm.weight")) if pre else None,
             "fn": _cu(m.t(p + "ffn_norm.weight")) if pre else None, "local": m.is_local(l)}
        d["q_norm"] = _cu(m.t(p + "attn_q_norm.weight")) if m.qk_norm is True else None     # Qwen3: per-head
        d["k_norm"] = _cu(m.t(p + "attn_k_norm.weight")) if m.qk_norm is True else None
        d["q_full"] = _cu(m.t(p + "attn_q_norm.weight")) if m.qk_norm == "full" else None   # OLMo 3: full width
        d["k_full"] = _cu(m.t(p + "attn_k_norm.weight")) if m.qk_norm == "full" else None
        if m.w.has(p + "attn_qkv.weight"):
            d["qkv"] = [m.qt(p + "attn_qkv.weight")]
        else:
            d["qkv"] = [m.qt(p + "attn_q.weight"), m.qt(p + "attn_k.weight"), m.qt(p + "attn_v.weight")]
        if m.bias:
            d["bias"] = _cu(torch.cat([m.t(p + "attn_q.bias"), m.t(p + "attn_k.bias"), m.t(p + "attn_v.bias")]).contiguous())
        d["o"] = m.qt(p + "attn_output.weight")
        d["gu"] = [m.qt(p + "ffn_gate.weight"), m.qt(p + "ffn_up.weight")] if m.w.has(p + "ffn_gate.weight") else [m.qt(p + "ffn_up.weight")]
        d["down"] = m.qt(p + "ffn_down.weight")
        if m.gemma or getattr(m, "post_norm", False):
            d["pan"] = _cu(m.t(p + "post_attention_norm.weight"))
            d["pfn"] = _cu(m.t(p + "post_ffw_norm.weight"))
        return d

    def _mv(self, w, xc, yc, add=0):
        if getattr(w, "ty", None) == 13 and (self.n > 1 or not self.mvq):
            self._mv_rows(w, xc, yc, add)
            return
        if self.mvq and getattr(w, "ty", None) in self.mvq_types + (13,):
            from . import dense_tc
            key = (xc.data.ptr, _RUNS[0])
            if self._qsrc != key:
                dense_tc.quant(xc, w.cols, 1, self.xq_c, self.xs_c)
                self._qsrc = key
            dense_tc.mv_q(w, self.xq_c, self.xs_c, yc, add)
            return
        if hasattr(w, "launch"):
            w.launch(xc, yc, add, self.n)
        else:
            dense_q.launch_f16(w, xc, yc, add, self.n)

    def _mv_rows(self, w, xc, yc, add):
        """a Q5_K matrix (int8-input products only) for the n tokens of this pass, one token at a time"""
        from . import dense_tc
        if getattr(self, "_q5x", None) is None:
            self._q5x = torch.zeros(max(self.m.H, self.qd, self.ff), device=self.m.dev, dtype=torch.int8)
            self._q5s = torch.zeros(self._q5x.numel() // 32, device=self.m.dev, dtype=torch.float32)
        qx, qs = _cu(self._q5x), _cu(self._q5s)
        for t in range(self.n):
            dense_tc.quant(xc[t * w.cols:], w.cols, 1, qx, qs)
            dense_tc.mv_q(w, qx, qs, yc[t * w.rows:], add)
        self._qsrc = None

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
        self.embd.embed(self.tok_c, self.x_c, math.sqrt(H) if m.gemma else 1.0, n)
        if self.eb_rows_c is not None:
            _run("k_emb_rows", (64, n), 256, (self.x_c, self.eb_rows_c, self.eb_idx_c, _i(n), _i(H)))
        for l, d in enumerate(self.layers):
            if m.pre_norm:
                dense_tc.add_rms_q8(self.x_c, None if l == 0 else self.tmp_c, d["an"], n, H, m.eps, self.xq_c, self.xs_c)
            else:                       # OLMo 3: x += the last layer's output, then the sublayers read x itself
                if l > 0:
                    _run("k_add", 256, 256, (self.x_c, self.tmp_c, np.int64(n * H)))
                self._q8(self.x_c, H)
            if n > 8 and dense_tc.multi_ok(d["qkv"]):
                dense_tc.gemm_multi(d["qkv"], (0, qd, qd + kd), self.xq_c, self.xs_c, self.qkv_c, n, tot)
            else:
                for w, off in zip(d["qkv"], (0, qd, qd + kd)):
                    self._tc(w, self.qkv_c[off:], tot)
            if d["q_full"] is not None:     # OLMo 3: full-width q/k RMSNorm over the q/ k rows, before the head split
                _run("k_rms_s", (1, n), 1024, (self.qkv_c, d["q_full"], _i(qd), _i(tot), _f(m.eps)))
                _run("k_rms_s", (1, n), 1024, (self.qkv_c[qd:], d["k_full"], _i(kd), _i(tot), _f(m.eps)))
            cc, sc = self.cs_c[id(self.cs_l if d["local"] else self.cs_g)]
            kc, vc = _cu(self.st["k"][l]), _cu(self.st["v"][l])
            _run("k_rope_store", (nh + 2 * nkv, n), 128, (
                self.qkv_c, _i(tot), self.qkv_c[qd:], _i(tot), self.qkv_c[qd + kd:], _i(tot), d["bias"] if "bias" in d else zero,
                self.qo_c, kc, vc, self.in_c, cc, sc,
                d["q_norm"] if d["q_norm"] is not None else zero, d["k_norm"] if d["k_norm"] is not None else zero,
                _i(nh), _i(nkv), _i(hd), _i(m.rope_dim), _i(1 if m.rope_style == "neox" else 0), _i(self.rows[l]), _f(m.eps)))
            if self.kvq is not None:
                self._kvq_attn(l, scale)
            elif n <= 8:                        # a check pass: the graph's own attention over the cache
                self._attn(kc, vc, scale, m.window if d["local"] else 0, m.attn_cap, self.rows[l])
            else:
                self._chunk_attn(l, scale)
            self._q8(self.ao_c, qd)
            self._tc(d["o"], self.tmp_c, H)
            if m.gemma or getattr(m, "post_norm", False):   # the norm after the attention, before the residual add
                dense_tc.rms_rows(self.tmp_c, d["pan"], n, H, m.eps)
            if m.pre_norm:
                dense_tc.add_rms_q8(self.x_c, self.tmp_c, d["fn"], n, H, m.eps, self.xq_c, self.xs_c)
            else:
                _run("k_add", 256, 256, (self.x_c, self.tmp_c, np.int64(n * H)))
                self._q8(self.x_c, H)
            if n > 8 and dense_tc.multi_ok(d["gu"]):
                dense_tc.gemm_multi(d["gu"], (0, ff), self.xq_c, self.xs_c, self.gu_c, n, 2 * ff)
            else:                               # (Phi-3: one fused matrix, gate rows then up rows)
                for w, off in zip(d["gu"], (0, ff)):
                    self._tc(w, self.gu_c[off:], 2 * ff)
            dense_tc.swiglu_q8(self.gu_c, ff, n, self.xq_c, self.xs_c, gelu=m.gemma)
            self._tc(d["down"], self.tmp_c, H)
            if m.gemma or getattr(m, "post_norm", False):   # the norm after the FFN (the add is in the next layer's norm)
                dense_tc.rms_rows(self.tmp_c, d["pfn"], n, H, m.eps)
        if self.head_on:                        # the final norm (adding the last layer's output), the head, the arg-max
            if m.pre_norm:
                dense_tc.add_rms_q8(self.x_c, self.tmp_c, self.out_norm, n, H, m.eps, self.xq_c, self.xs_c)
            else:
                _run("k_add", 256, 256, (self.x_c, self.tmp_c, np.int64(n * H)))
                dense_tc.rms_rows(self.x_c, self.out_norm, n, H, m.eps)
                self._q8(self.x_c, H)
            self._tc(self.head, self.logits_c, m.vocab)
            if m.final_cap:
                _run("k_softcap", 1024, 256, (self.logits_c, np.int64(n * m.vocab), _f(m.final_cap)))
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
        if self.eb_rows_c is not None:
            _run("k_emb_rows", (64, n), 256, (self.x_c, self.eb_rows_c, self.eb_idx_c, _i(n), _i(H)))
        zero = np.uint64(0)
        post_norm = m.gemma or getattr(m, "post_norm", False)
        for l, d in enumerate(self.layers):
            if m.pre_norm:
                _run("k_rms", (1, n), 1024, (self.x_c, d["an"], self.xn_c, _i(H), _f(m.eps)))
                src_c = self.xn_c
            else:                                                    # OLMo 3: the products read the residual stream itself
                src_c = self.x_c
            if self.tc:                                              # tensor cores: rows (n, q|k|v)
                self._q8(src_c, H)
                tot = qd + 2 * kd
                for w, off in zip(d["qkv"], (0, qd, qd + kd)):
                    self._tc(w, self.qkv_c[off:], tot)
                bq, sq, bk, sk, bv, sv = self.qkv_c, tot, self.qkv_c[qd:], tot, self.qkv_c[qd + kd:], tot
            elif len(d["qkv"]) == 1:                                 # Phi-3: one fused product, (n, q|k|v) rows
                self._mv(d["qkv"][0], src_c, self.qkv_c)
                tot = qd + 2 * kd
                bq, sq, bk, sk, bv, sv = self.qkv_c, tot, self.qkv_c[qd:], tot, self.qkv_c[qd + kd:], tot
            else:
                self._mv(d["qkv"][0], src_c, self.qkv_c)
                self._mv(d["qkv"][1], src_c, self.qkv_c[n * qd:])
                self._mv(d["qkv"][2], src_c, self.qkv_c[n * (qd + kd):])
                bq, sq, bk, sk, bv, sv = self.qkv_c, qd, self.qkv_c[n * qd:], kd, self.qkv_c[n * (qd + kd):], kd
            if d["q_full"] is not None:     # OLMo 3: full-width q/k RMSNorm over the q/ k rows, before the head split
                _run("k_rms_s", (1, n), 1024, (bq, d["q_full"], _i(qd), _i(sq), _f(m.eps)))
                _run("k_rms_s", (1, n), 1024, (bk, d["k_full"], _i(kd), _i(sk), _f(m.eps)))
            cc, sc = self.cs_c[id(self.cs_l if d["local"] else self.cs_g)]
            kc, vc = _cu(self.st["k"][l]), _cu(self.st["v"][l])
            _run("k_rope_store", (nh + 2 * nkv, n), 128, (
                bq, _i(sq), bk, _i(sk), bv, _i(sv), d["bias"] if "bias" in d else zero,
                self.qo_c, kc, vc, self.in_c, cc, sc,
                d["q_norm"] if d["q_norm"] is not None else zero, d["k_norm"] if d["k_norm"] is not None else zero,
                _i(nh), _i(nkv), _i(hd), _i(m.rope_dim), _i(1 if m.rope_style == "neox" else 0), _i(self.rows[l]), _f(m.eps)))
            if self.kvq is not None:
                self._kvq_attn(l, scale)
            elif self.tc:                # a prompt chunk: memory-efficient fp16 attention over the cache (no graph: S changes)
                self._chunk_attn(l, scale)
            else:
                self._attn(kc, vc, scale, m.window if d["local"] else 0, m.attn_cap, self.rows[l])
            if self.tc:
                self._q8(self.ao_c, qd)
                self._tc(d["o"], self.tmp_c, H)
                if post_norm:                    # the norm after the attention, before the residual add
                    from . import dense_tc
                    dense_tc.rms_rows(self.tmp_c, d["pan"], n, H, m.eps)
                _run("k_add", 256, 256, (self.x_c, self.tmp_c, np.int64(n * H)))
            elif post_norm:                  # Gemma / OLMo 3: the norm after the attention, before the residual add
                self._mv(d["o"], self.ao_c, self.tmp_c, 0)
                _run("k_rms_add", (1, n), 1024, (self.x_c, self.tmp_c, d["pan"], _i(H), _f(m.eps)))
            else:
                self._mv(d["o"], self.ao_c, self.x_c, 1)
            if m.pre_norm:
                _run("k_rms", (1, n), 1024, (self.x_c, d["fn"], self.xn_c, _i(H), _f(m.eps)))
                src_c = self.xn_c
            else:
                src_c = self.x_c
            if self.tc:
                self._q8(src_c, H)
                self._tc(d["gu"][0], self.gu_c, 2 * ff)
                self._tc(d["gu"][1], self.gu_c[ff:], 2 * ff)
                g, sg, u, su = self.gu_c, 2 * ff, self.gu_c[ff:], 2 * ff
            elif len(d["gu"]) == 1:                                  # fused gate / up rows (Phi-3): gate first
                self._mv(d["gu"][0], src_c, self.gu_c)
                g, sg, u, su = self.gu_c, 2 * ff, self.gu_c[ff:], 2 * ff
            else:
                self._mv(d["gu"][0], src_c, self.gu_c)
                self._mv(d["gu"][1], src_c, self.gu_c[n * ff:])
                g, sg, u, su = self.gu_c, ff, self.gu_c[n * ff:], ff
            _run("k_glu", (64, n), 256, (g, _i(sg), u, _i(su), self.act_c, _i(ff), _i(1 if m.gemma else 0)))
            if self.tc:
                self._q8(self.act_c, ff)
                self._tc(d["down"], self.tmp_c, H)
                if post_norm:                    # the norm after the FFN, before the residual add
                    from . import dense_tc
                    dense_tc.rms_rows(self.tmp_c, d["pfn"], n, H, m.eps)
                _run("k_add", 256, 256, (self.x_c, self.tmp_c, np.int64(n * H)))
            elif post_norm:                  # Gemma / OLMo 3: the norm after the FFN, before the residual add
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
        self.host_in[8] = self.cap - self.n         # (the warm-up pass writes the last positions, none live in full rows;
        self.dev_in.copy_(self.host_in)             #  a ring's rows for them may be live: kept and put back)
        keep = {}
        for l in self.ring:
            sl = torch.arange(self.cap - self.n, self.cap, device=self.m.dev) % self.rows[l]
            keep[l] = (sl, self.st["k"][l][:, sl].clone(), self.st["v"][l][:, sl].clone())
        torch.cuda.synchronize()
        self._step()                                # (loads every kernel before the capture)
        torch.cuda.synchronize()
        for l, (sl, kk, vv) in keep.items():
            self.st["k"][l][:, sl], self.st["v"][l][:, sl] = kk, vv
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
        if self.tc and self.n > 8 and not self.fa and self.m.gemma:
            self._pos0 = int(pos)                       # (Gemma: _chunk_attn_win builds its own masks)
            self.use_graph = False
        elif self.tc and self.n > 8 and not self.fa:
            self._pos0 = int(pos)
            kp = torch.arange(pos + self.n, device=self.m.dev)[None, :]
            ok = (kp <= (torch.arange(self.n, device=self.m.dev) + pos)[:, None])
            self._mask = torch.zeros(1, 1, self.n, pos + self.n, device=self.m.dev, dtype=torch.float16).masked_fill_(~ok, float("-inf"))
            self.use_graph = False
        elif self.tc and self.n > 8:
            self._pos0 = int(pos)                       # (OLMo 3: sliding layers take _chunk_attn_win with self.fa on)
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
        if getattr(self, "_async", False):
            return None
        return self.dev_in[9:9 + self.n].tolist()

    def run_async(self, toks, pos):
        """run() without waiting for the card: returns a function that waits and gives run()'s tokens"""
        self._async = True
        try:
            self.run(toks, pos)
        finally:
            self._async = False
        return lambda: self.dev_in[9:9 + self.n].tolist()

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

    def set_rows(self, rows_c, idx):
        """(Molmo3) rows_c: the engine's image rows (cupy view of a torch float32 [R, H] buffer); idx: this chunk's
        row per token (n host indices, -1: the token embedding). Written before run(), on the card."""
        self.eb_rows_c = rows_c
        self.eb_idx_t.copy_(torch.tensor(list(idx), dtype=torch.int32))
