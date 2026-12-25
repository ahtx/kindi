"""Fused sliding-window decode attention (INK2_DECODE_SWA, default ON; =0 selects the shipped three-kernel chain).

k8v4 KV, one query row (the captured decode graph), hd=128.  Replaces the three shipped launches of a sliding-window layer
(attn_scores_q, attn_bias_softmax, attn_out_q) by two kernels (scores with the K rows shared by the rep=3 heads; softmax + values).  It is BITWISE equal to the three: every
per-element expression and every reduction order is the shipped one, only the work is spread over many more blocks (the shipped chain
uses 24 blocks for the softmax and values) and the rep=3 heads share K and V reads:
  scores   stage 1 (grid over key tiles x KV heads): a warp reads each K row once for the rep=3 heads; the per-key lane sum is the
           shipped shuffle-down tree evaluated as a reduce-scatter (same pairs, fp add commutes); logit = fl(fl(acc * rsqrt(hd)) + prof)
  softmax  stage 2 (grid kv x 4 channel quarters): max (order free), thread tid sums its keys tid, tid+256, ... in order, thread 0 adds
           the 256 partials in order on top of exp(sink - m); p = e / S   (every quarter recomputes the same p)
  values   warp s sums keys s, s+8, ... in order for its channel, the 8 partials add in warp order (V nibbles staged in shared memory)
Masked keys (outside the window / not yet written) have p == 0 in the shipped kernels and are skipped here (adding 0 * v is the identity).
The multiply and add of `att*scale + prof` stay separate roundings (__fmul_rn / __fadd_rn) so the compiler cannot fuse them into
an FMA, which would differ from the stored-then-reloaded shipped value.
"""

import os


def default_enabled(environ=None):
    """INK2_DECODE_SWA: ON unless set to 0 (the shipped three-kernel chain stays selectable as the off switch)."""
    return (os.environ if environ is None else environ).get("INK2_DECODE_SWA", "1") != "0"


SWA_TMAX = 1088                        # ring capacity bound (window 1024 + VERIFY_ROWS - 1 = 1031 in the engine)

SWA_SRC = r"""
#include <cuda_fp16.h>
#define KQ_ROW 136
#define VQ_ROW 72
#define SWA_TMAX 1088
#define AOQ_S 8
#define SWA_REP 3
#define SWA_KT 32                 // keys per scores block
#define SWA_KJ 8                  // keys per warp in flight
#define SWA_LDG 5                 // staged V rows per thread (SWA_TMAX / 256 rounded up)

// shipped kq_dot with the K word / scale already loaded (same expression, same order)
__device__ __forceinline__ float kq_dotw(const float* __restrict__ qf, unsigned int w, float d) {
    float acc = (float)(signed char)(w & 255) * d * qf[0];
    acc += (float)(signed char)((w >> 8) & 255) * d * qf[1];
    acc += (float)(signed char)((w >> 16) & 255) * d * qf[2];
    acc += (float)(signed char)(w >> 24) * d * qf[3];
    return acc;
}
// distance of ring slot t from the newest key (pm = pos % T): shipped (pos - t + T) % T without the integer modulo
__device__ __forceinline__ bool swa_valid(int t, int pos, int pm, int T, int window, int* dist_out) {
    const int dist = t <= pm ? pm - t : pm - t + T;
    *dist_out = dist;
    return pos - dist >= 0 && dist < window;
}

// stage 1: grid (ceil(T / SWA_KT), nkv), block 128 (4 warps x SWA_KJ keys).  A warp reads each K row once and scores its SWA_REP query heads.
// The per-key lane sum is the shipped shuffle-down tree (pairs i, i+16; then i, i+8; ... ) evaluated as a reduce-scatter over the 8 keys of a
// warp (xor partners, fp add is commutative): the same sums bit for bit, with 1/4 of the shuffles.
// lg[h][t] = (q.k) * rsqrt(hd) + prof[h][dist]  (two roundings, as the shipped store-then-add); only valid keys are written.
extern "C" __global__ void __launch_bounds__(128) attn_swa_scores_q(
        const __half* __restrict__ q, const unsigned char* __restrict__ K, const float* __restrict__ prof,
        const int* __restrict__ pos_dev, int nkv, int T, int extent, int window, int hd, int Tpad,
        float* __restrict__ lg) {
    const int kv = blockIdx.y, t0 = blockIdx.x * SWA_KT, wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = pos_dev[0], pm = pos % T;
    const float scale = rsqrtf((float)hd);       // runtime value: a folded constant would be the exactly-rounded rsqrt, not the shipped hardware one
    float qf[SWA_REP][4];
    #pragma unroll
    for (int r = 0; r < SWA_REP; ++r) {
        const __half* qh = q + (long long)(kv * SWA_REP + r) * 128 + lane * 4;
        #pragma unroll
        for (int d = 0; d < 4; ++d) qf[r][d] = __half2float(qh[d]);
    }
    const int kb = t0 + wp * SWA_KJ;
    unsigned int w[SWA_KJ];
    float dd[SWA_KJ];
    #pragma unroll
    for (int j = 0; j < SWA_KJ; ++j) {
        const int t = min(kb + j, T - 1);
        const unsigned char* kr = K + ((long long)t * nkv + kv) * KQ_ROW;
        w[j] = *(const unsigned int*)(kr + lane * 4);
        dd[j] = __half2float(((const __half*)(kr + 128))[lane >> 3]);
    }
    #pragma unroll
    for (int r = 0; r < SWA_REP; ++r) {
        float v[SWA_KJ];
        #pragma unroll
        for (int j = 0; j < SWA_KJ; ++j) v[j] = kq_dotw(qf[r], w[j], dd[j]);
        // reduce-scatter: lane (b4,b3,b2) ends with the sum of key j = 4*b4 + 2*b3 + b2
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const bool up = (lane & 16) != 0;
            const float send = up ? v[i] : v[i + 4], keep = up ? v[i + 4] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const bool up = (lane & 8) != 0;
            const float send = up ? v[i] : v[i + 2], keep = up ? v[i + 2] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
        }
        {
            const bool up = (lane & 4) != 0;
            const float send = up ? v[0] : v[1], keep = up ? v[1] : v[0];
            v[0] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
        }
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2);
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
        if ((lane & 3) == 0) {
            const int j = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);
            const int t = kb + j;
            int dist;
            if (t < T && swa_valid(t, pos, pm, T, window, &dist)) {
                const int h = kv * SWA_REP + r;
                lg[(long long)h * Tpad + t] = __fadd_rn(__fmul_rn(v[0], scale), (dist < extent ? prof[(long long)h * extent + dist] : 0.f));
            }
        }
    }
}

// stage 2: grid (nkv, 4), block 256.  Block (kv, qd) owns channels 32*qd .. 32*qd+31 of the SWA_REP heads of KV head kv.  It replays the
// shipped 256-thread softmax for each head (sums in the shipped order), stages its V nibbles + scales in shared memory while that runs,
// then warp s sums keys s, s+8, ... for lane = channel (the shipped per-channel partial; masked keys have p == 0 exactly, adding
// 0 * v is the identity) and the 8 partials add in warp order.  The dequantised value is shared by the 3 heads.
extern "C" __global__ void __launch_bounds__(256) attn_swa_out_q(
        const unsigned char* __restrict__ V, const float* __restrict__ lg, const float* __restrict__ sink,
        const int* __restrict__ pos_dev, int nkv, int T, int window, int Tpad, float* __restrict__ o) {
    __shared__ float sc[SWA_REP][SWA_TMAX];
    __shared__ float red[SWA_REP][256];
    __shared__ float sm[AOQ_S][SWA_REP][32];
    __shared__ float sh[SWA_REP][2];
    __shared__ unsigned char vb[SWA_TMAX][16];
    __shared__ float dvs[SWA_TMAX];
    const int kv = blockIdx.x, qd = blockIdx.y, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
    const int pos = pos_dev[0], pm = pos % T;
    int dist_unused;
    // V rows of this (kv, quarter): 16 nibble bytes + 1 scale per key, loaded now (independent), stored to smem after the softmax
    uint2 st0[SWA_LDG], st1[SWA_LDG];
    unsigned short stdv[SWA_LDG];
    #pragma unroll
    for (int i = 0; i < SWA_LDG; ++i) {
        const int t = min(tid + 256 * i, T - 1);
        const unsigned char* vr = V + ((long long)t * nkv + kv) * VQ_ROW;
        st0[i] = *(const uint2*)(vr + 16 * qd);
        st1[i] = *(const uint2*)(vr + 16 * qd + 8);
        stdv[i] = *(const unsigned short*)(vr + 64 + 2 * qd);
    }
    // ---- softmax (shipped order), the 3 heads in lockstep
    float mx[SWA_REP];
    #pragma unroll
    for (int r = 0; r < SWA_REP; ++r) mx[r] = -1e30f;
    float lgv[SWA_LDG][SWA_REP];                           // this thread's keys tid, tid + 256, ... (loaded once)
    #pragma unroll
    for (int i = 0; i < SWA_LDG; ++i) {
        const int t = tid + 256 * i;
        const bool ok = t < T && swa_valid(t, pos, pm, T, window, &dist_unused);
        #pragma unroll
        for (int r = 0; r < SWA_REP; ++r) {
            lgv[i][r] = ok ? lg[(long long)(kv * SWA_REP + r) * Tpad + t] : 0.f;
            if (ok) mx[r] = fmaxf(mx[r], lgv[i][r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < SWA_REP; ++r) {                    // max is order free: warp shuffle, then the 8 warp maxima
        float v = mx[r];
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o2));
        if (lane == 0) red[r][wp] = v;
    }
    __syncthreads();
    if (tid < SWA_REP) {
        float v = red[tid][0];
        #pragma unroll
        for (int w = 1; w < AOQ_S; ++w) v = fmaxf(v, red[tid][w]);
        red[tid][8] = v;
    }
    __syncthreads();
    if (tid < SWA_REP) {
        const float sk = sink[kv * SWA_REP + tid];
        const float m = fmaxf(red[tid][8], sk);
        sh[tid][0] = m;
        sh[tid][1] = expf(sk - m);
    }
    __syncthreads();
    float sp[SWA_REP];
    #pragma unroll
    for (int r = 0; r < SWA_REP; ++r) sp[r] = 0.f;
    #pragma unroll
    for (int i = 0; i < SWA_LDG; ++i) {
        const int t = tid + 256 * i;
        if (t < T) {
            const bool ok = swa_valid(t, pos, pm, T, window, &dist_unused);
            #pragma unroll
            for (int r = 0; r < SWA_REP; ++r) {
                float e = 0.f;
                if (ok) e = expf(lgv[i][r] - sh[r][0]);
                sc[r][t] = e;
                sp[r] += e;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < SWA_REP; ++r) red[r][tid] = sp[r];
    __syncthreads();
    if (tid < SWA_REP) {                                   // shipped serial sum of the 256 partials on top of exp(sink - m)
        float tot = sh[tid][1];
        for (int w = 0; w < 256; w += 16) {
            float v[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = red[tid][w + i];
            #pragma unroll
            for (int i = 0; i < 16; ++i) tot += v[i];
        }
        sh[tid][1] = tot;
    }
    #pragma unroll
    for (int i = 0; i < SWA_LDG; ++i) {
        const int t = tid + 256 * i;
        if (t < T) {
            *(uint2*)&vb[t][0] = st0[i];
            *(uint2*)&vb[t][8] = st1[i];
            dvs[t] = __half2float(__ushort_as_half(stdv[i]));
        }
    }
    __syncthreads();
    for (int t = tid; t < T; t += 256) {
        #pragma unroll
        for (int r = 0; r < SWA_REP; ++r) sc[r][t] /= sh[r][1];
    }
    __syncthreads();
    // ---- values
    float acc[SWA_REP];
    #pragma unroll
    for (int r = 0; r < SWA_REP; ++r) acc[r] = 0.f;
    const int sh4 = 4 * (lane & 1), bi = lane >> 1;
    #pragma unroll 4
    for (int t = wp; t < T; t += AOQ_S) {
        const float x = (float)((int)((vb[t][bi] >> sh4) & 15u) - 8) * dvs[t];
        #pragma unroll
        for (int r = 0; r < SWA_REP; ++r) acc[r] += sc[r][t] * x;
    }
    #pragma unroll
    for (int r = 0; r < SWA_REP; ++r) sm[wp][r][lane] = acc[r];
    __syncthreads();
    if (tid < SWA_REP * 32) {
        const int r = tid >> 5, c = tid & 31;
        float v = sm[0][r][c];
        #pragma unroll
        for (int w = 1; w < AOQ_S; ++w) v += sm[w][r][c];
        o[(long long)(kv * SWA_REP + r) * 128 + 32 * qd + c] = v;
    }
}
"""


class SwaDecode:
    """Compiled kernels + launcher; one instance per engine (or per test)."""

    def __init__(self, xp, nh, nkv, hd, rep, window=1024):
        if hd != 128 or rep != 3 or nh != nkv * rep:
            raise ValueError("fused SWA decode supports hd=128, rep=3 only")
        self.xp, self.nh, self.nkv, self.rep, self.window = xp, nh, nkv, rep, int(window)
        mod = xp.RawModule(code=SWA_SRC)
        self.k_sc = mod.get_function("attn_swa_scores_q")
        self.k_out = mod.get_function("attn_swa_out_q")
        self.lg = {}

    def __call__(self, q16, K, V, prof, sink, pos_dev, T, out):
        """q16 (nh*hd,) f16; K/V (T, nkv, row) ring; prof (nh, extent) f32; sink (nh,) f32; out (nh, hd) f32 (written whole)."""
        xp = self.xp
        if T > SWA_TMAX:
            raise ValueError("fused SWA decode: ring of %d keys exceeds %d" % (T, SWA_TMAX))
        Tpad = (T + 31) // 32 * 32
        lg = self.lg.get(T)
        if lg is None:
            lg = self.lg[T] = xp.empty((self.nh, Tpad), xp.float32)
        self.k_sc(((T + 31) // 32, self.nkv), (128,), (q16, K, prof, pos_dev, xp.int32(self.nkv), xp.int32(T), xp.int32(prof.shape[1]),
                                                       xp.int32(self.window), xp.int32(128), xp.int32(Tpad), lg))
        self.k_out((self.nkv, 4), (256,), (V, lg, sink, pos_dev, xp.int32(self.nkv), xp.int32(T), xp.int32(self.window),
                                          xp.int32(Tpad), out))
        return out
