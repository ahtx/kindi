"""Split-KV (flash-decoding style) decode attention for the full-attention layers (INK2_DECODE_SPLITKV, default ON; =0 selects the shipped kernel).

k8v4 KV only, one query row (the captured decode graph), nkv KV heads x rep=3 query heads, hd=128.

Why: the shipped decode kernel (attn_split_online_q) is built for a FIXED key range (the cache capacity, 81920 slots), cut
into P=10 splits of 8192 keys, one block per (head, split): at depth d only ceil(d/8192) splits hold real keys, each walked
serially by 4 warps (one key per warp-iteration, 5+1 shuffles, 2 expf, a loop-carried online-softmax), and every masked slot still
costs a loop iteration.  K/V rows are re-read once per query head (rep=3).  Measured on the P4: 1.17 ms/layer at 2k, 2.6 ms at 30k.

This kernel: grid (S chunks of CH keys, nkv); a block owns one KV head and one chunk and serves the rep=3 query heads from a
single read of the K/V rows.  Chunks past pos_dev exit immediately (fixed grid, so CUDA-graph capturable; the number of chunks is a
function of the cache capacity only).  Scores: lane owns 4 channels (one 32-bit K load + scale), the per-key lane reductions are done
as a reduce-scatter over 8 keys at a time (9 shuffles per 8 keys per head instead of 40).  Softmax over the chunk in shared memory,
V accumulated in FP32 (nibble load + scale per lane), per-chunk partials (m, l, acc) in FP32, then one combine kernel that also folds in
the attention sink.  No FP16 arithmetic anywhere (scales are FP16 storage, converted).
"""

import os


def default_enabled(environ=None):
    """INK2_DECODE_SPLITKV: ON unless set to 0 (the shipped kernel stays selectable as the off switch)."""
    return (os.environ if environ is None else environ).get("INK2_DECODE_SPLITKV", "1") != "0"


SPLITKV_CH = 256                       # keys per chunk (block of 128 threads: 4 warps x 64 keys)
SPLITKV_MAX_S = 1024                   # combine kernel smem bound: chunks per layer

SPLITKV_SRC = r"""
#include <cuda_fp16.h>
#define KQ_ROW 136
#define VQ_ROW 72
#define SK_REP 3
#define SK_CHMAX 256
#define SK_SMAX 1024

__device__ __forceinline__ float sk_wmax(float v) {
    #pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float sk_wsum(float v) {
    #pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// grid (S, nkv) (SK_KVF: (nkv, S)), block 128.  part: (nh, S, hd + 2) = [m, l, acc[hd]] per (query head, chunk); only chunks <= pos/ch are written.
extern "C" __global__ void __launch_bounds__(128) attn_dec_sk_q(
        const __half* __restrict__ q,            // (nh, hd)
        const unsigned char* __restrict__ K,     // (T, nkv, KQ_ROW)
        const unsigned char* __restrict__ V,     // (T, nkv, VQ_ROW)
        const float* __restrict__ prof,          // (nh, extent)
        const int* __restrict__ pos_dev,
        int nh, int nkv, int T, int extent, int ch, int S, float* __restrict__ part) {
    __shared__ float sc[SK_REP][SK_CHMAX];
    __shared__ float red[4][SK_REP][128];
    __shared__ float sm_m[SK_REP], sm_l[SK_REP];
    const int s = SK_KVF ? blockIdx.y : blockIdx.x, kv = SK_KVF ? blockIdx.x : blockIdx.y;   // SK_KVF: the nkv blocks of one chunk are adjacent in launch order
    const int pos = pos_dev[0];
    const int t0 = s * ch;
    if (t0 > pos) return;
    const int t1 = min(min(t0 + ch, pos + 1), T);
    const int n = t1 - t0;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kpw = ch >> 2;                       // keys per warp (multiple of 8)
    const float scale = rsqrtf(128.0f);
    float qf[SK_REP][4];
    #pragma unroll
    for (int r = 0; r < SK_REP; ++r) {
        const __half* qh = q + (long long)(kv * SK_REP + r) * 128 + lane * 4;
        #pragma unroll
        for (int d = 0; d < 4; ++d) qf[r][d] = __half2float(qh[d]);
    }
    const int kbeg = warp * kpw;
    for (int b = 0; b < kpw; b += 8) {
        if (kbeg + b >= n) break;
        float a[8][SK_REP];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = kbeg + b + j;
            #pragma unroll
            for (int r = 0; r < SK_REP; ++r) a[j][r] = 0.f;
            if (i < n) {
                const unsigned char* kr = K + ((long long)(t0 + i) * nkv + kv) * KQ_ROW;
                const unsigned int w = *(const unsigned int*)(kr + lane * 4);
                const float dd = __half2float(((const __half*)(kr + 128))[lane >> 3]);
                const float k0 = (float)(signed char)(w & 255) * dd, k1 = (float)(signed char)((w >> 8) & 255) * dd;
                const float k2 = (float)(signed char)((w >> 16) & 255) * dd, k3 = (float)(signed char)(w >> 24) * dd;
                #pragma unroll
                for (int r = 0; r < SK_REP; ++r)
                    a[j][r] = k0 * qf[r][0] + k1 * qf[r][1] + k2 * qf[r][2] + k3 * qf[r][3];
            }
        }
        #pragma unroll
        for (int r = 0; r < SK_REP; ++r) {
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = a[j][r];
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
                const int i = kbeg + b + j;
                if (i < n) {
                    const int dist = pos - (t0 + i);
                    const int h = kv * SK_REP + r;
                    sc[r][i] = v[0] * scale + (dist < extent ? prof[(long long)h * extent + dist] : 0.f);
                }
            }
        }
    }
    __syncthreads();
    if (warp < SK_REP) {
        float m = -1e30f;
        for (int i = lane; i < n; i += 32) m = fmaxf(m, sc[warp][i]);
        m = sk_wmax(m);
        float l = 0.f;
        for (int i = lane; i < n; i += 32) { const float p = expf(sc[warp][i] - m); sc[warp][i] = p; l += p; }
        l = sk_wsum(l);
        if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    }
    __syncthreads();
    float acc[SK_REP][4];
    #pragma unroll
    for (int r = 0; r < SK_REP; ++r)
        #pragma unroll
        for (int d = 0; d < 4; ++d) acc[r][d] = 0.f;
    const int kend = min(n, kbeg + kpw);
    for (int i = kbeg; i < kend; ++i) {
        const unsigned char* vr = V + ((long long)(t0 + i) * nkv + kv) * VQ_ROW;
        const unsigned int pr = *(const unsigned short*)(vr + lane * 2);
        const float dv = __half2float(((const __half*)(vr + 64))[lane >> 3]);
        float x[4];
        #pragma unroll
        for (int d = 0; d < 4; ++d) x[d] = (float)((int)((pr >> (4 * d)) & 15u) - 8) * dv;
        #pragma unroll
        for (int r = 0; r < SK_REP; ++r) {
            const float p = sc[r][i];
            #pragma unroll
            for (int d = 0; d < 4; ++d) acc[r][d] += p * x[d];
        }
    }
    #pragma unroll
    for (int r = 0; r < SK_REP; ++r)
        #pragma unroll
        for (int d = 0; d < 4; ++d) red[warp][r][lane * 4 + d] = acc[r][d];
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < SK_REP; ++r) {
        const float o = red[0][r][tid] + red[1][r][tid] + red[2][r][tid] + red[3][r][tid];
        float* pp = part + ((long long)(kv * SK_REP + r) * S + s) * 130;
        pp[2 + tid] = o;
        if (tid == 0) { pp[0] = sm_m[r]; pp[1] = sm_l[r]; }
    }
}

// grid (nh), block 128.  out: (nh, hd).  Sink: one extra logit with a zero value.
extern "C" __global__ void __launch_bounds__(128) attn_dec_sk_combine(
        const float* __restrict__ sink, const float* __restrict__ part, const int* __restrict__ pos_dev,
        int ch, int S, float* __restrict__ out) {
    __shared__ float wgt[SK_SMAX];
    __shared__ float rm[4], rl[4];
    const int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nact = min(S, pos_dev[0] / ch + 1);
    const float* pp = part + (long long)h * S * 130;
    float M = -1e30f;
    for (int p = tid; p < nact; p += 128) M = fmaxf(M, pp[(long long)p * 130]);
    M = sk_wmax(M);
    if (lane == 0) rm[warp] = M;
    __syncthreads();
    M = fmaxf(fmaxf(fmaxf(rm[0], rm[1]), fmaxf(rm[2], rm[3])), sink[h]);
    float den = 0.f;
    for (int p = tid; p < nact; p += 128) {
        const float w = expf(pp[(long long)p * 130] - M);
        wgt[p] = w;
        den += pp[(long long)p * 130 + 1] * w;
    }
    den = sk_wsum(den);
    if (lane == 0) rl[warp] = den;
    __syncthreads();
    den = rl[0] + rl[1] + rl[2] + rl[3] + expf(sink[h] - M);
    float acc = 0.f;
    for (int p = 0; p < nact; ++p) acc += wgt[p] * pp[(long long)p * 130 + 2 + tid];
    out[(long long)h * 128 + tid] = acc / den;
}
"""


def n_splits(cap, ch=SPLITKV_CH):
    s = (int(cap) + ch - 1) // ch
    if s > SPLITKV_MAX_S:
        raise ValueError("split-KV decode: %d chunks exceed %d (raise INK2 chunk size)" % (s, SPLITKV_MAX_S))
    return s


class SplitKV:
    """Compiled kernels + launcher; one instance per engine (or per test)."""

    def __init__(self, xp, nh, nkv, hd, rep, cap, extent, ch=SPLITKV_CH, kvf=None):
        if (hd, rep) != (128, 3) or nh != nkv * rep:
            raise ValueError("split-KV decode supports hd=128, rep=3 only")
        self.xp, self.nh, self.nkv, self.cap, self.extent, self.ch = xp, nh, nkv, int(cap), int(extent), int(ch)
        self.S = n_splits(cap, ch)
        if kvf is None:
            kvf = os.environ.get("INK2_DECODE_SKVF", "1") != "0"
        self.kvf = bool(kvf)
        mod = xp.RawModule(code="#define SK_KVF %d\n" % self.kvf + SPLITKV_SRC)
        self.k_main = mod.get_function("attn_dec_sk_q")
        self.k_comb = mod.get_function("attn_dec_sk_combine")
        self.part = xp.empty((nh, self.S, 130), xp.float32)

    def __call__(self, q16, K, V, prof, sink, pos_dev, out):
        """q16 (nh*hd,) f16; K/V full-layer cache; prof (nh, extent) f32; sink (nh,) f32; out (nh, hd) f32."""
        xp = self.xp
        self.k_main(((self.nkv, self.S) if self.kvf else (self.S, self.nkv)), (128,),
                    (q16, K, V, prof, pos_dev, xp.int32(self.nh), xp.int32(self.nkv), xp.int32(self.cap),
                     xp.int32(self.extent), xp.int32(self.ch), xp.int32(self.S), self.part))
        self.k_comb((self.nh,), (128,), (sink, self.part, pos_dev, xp.int32(self.ch), xp.int32(self.S), out))
        return out
