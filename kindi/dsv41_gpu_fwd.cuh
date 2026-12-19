/* dsv41_gpu_fwd.cuh - the whole DeepSeek-V4.1-Flash layer on the GPU except the routed experts (included by
   dsv41_gpu.cu). Every kernel repeats the CPU engine's arithmetic (dsv41_cpu.c), operation for operation, with three
   deliberate exceptions that can move a result by one ulp in rare cases: expf / log1pf are computed in double and
   rounded (glibc's float functions are not correctly rounded in every case), and the fp64 sums of squares and of the
   engram gate are tree sums instead of the CPU's 4-lane sequential sums (the sums are fp64, so the float results are
   equal except in rare near-ties). The token gate is the test that counts; per-layer comparisons with the CPU
   engine (dg_debug) show how close the two are.

   Per layer: engram (layers 1, 14), the attention sub-layer, the FFN sub-layer up to the router and the shared
   expert; then the normalized FFN input and the routing go to the host, the host's routed experts (moe_cpu.c)
   come back, and the layer ends on the card. One round trip per layer. */

#define D 5120
#define NL 40
#define NH 64
#define HD 512
#define RD 64
#define QR 1280
#define OR 1024
#define OG 8
#define NE 384
#define NS 6
#define FF 2304
#define WIN 128
#define IH 32
#define IHD 128
#define ITOPK 512
#define HC 4
#define MIX 24
#define VOCAB 129280
#define CBLK 8
#define CTOPK 2048
#define CAND_SRC 20
#define ENG_COLS 24
#define ENG_HD 256
#define ACS 160
#define AGH 8
#define HKC 8
#define ANCH ((WIN + ITOPK + ACS - 1) / ACS)
#define MAXE (WIN + ITOPK)
#define RPARTS 8                  /* parts (blocks) of the fp64 sum of squares of the stream per token */
#define CRING 16                  /* compressor input ring (see dsv41_cpu.c) */

enum { F_FP8_KV = 1, F_FP8_O = 2, F_FP4_IDX = 4, F_FP4_CKV = 8, F_BF16_ENG = 16, F_F16_CACHE = 32, F_F16_Q = 64,
       F_LLAMA_FA = 128 };

/* ---------------------------------------------------------------- numerics */
__device__ __forceinline__ float d_expf(float x) { return (float)exp((double)x); }
__device__ __forceinline__ float d_log1pf(float x) { return (float)log1p((double)x); }
__device__ __forceinline__ float f16r(float x) { return __half2float(__float2half_rn(x)); }

/* hsum8 of 8 lane values in the CPU order */
__device__ __forceinline__ float hsum8v(const float* s) { return ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7])); }

__device__ __forceinline__ float v_rne_e4m3(float x) {      /* the AVX2 bit form in dsv41_cpu.c */
    float a = fabsf(x);
    uint32_t u = __float_as_uint(x);
    uint32_t r = u + 0x7ffffu + ((u >> 20) & 1u);
    float vn = __uint_as_float(r & 0xfff00000u);
    float vs = rintf(x * 512.f) * (1.f / 512.f);
    return a < 0x1p-6f ? vs : vn;
}
__device__ __forceinline__ float v_rne_e2m1(float x) {
    float a = fabsf(x);
    bool lt2 = a < 2.f, lt4 = a < 4.f;
    float iq = lt2 ? 2.f : (lt4 ? 1.f : 0.5f), q = lt2 ? 0.5f : (lt4 ? 1.f : 2.f);
    return rintf(x * iq) * q;
}
__device__ __forceinline__ float rne_e4m3_s(float x) {      /* scalar form (frexpf / ldexpf) */
    float a = fabsf(x);
    if (a == 0.f) return x;
    float q;
    if (a < 0x1p-6f) q = 0x1p-9f;
    else { int e; frexpf(a, &e); q = ldexpf(1.f, e - 1 - 3); }
    return rintf(x / q) * q;
}
__device__ __forceinline__ float pow2_ceil(float v) {
    uint32_t b = __float_as_uint(v);
    int e = (int)((b >> 23) & 0xff) - 127 + ((b & 0x7fffff) != 0);
    return ldexpf(1.f, e);
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ double warp_sumd(double v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
/* fp64 sum over a thread block (blockDim.x multiple of 32, <= 1024); all threads get the result */
__device__ double block_sumd(double v) {
    __shared__ double sh[32];
    v = warp_sumd(v);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    double r = l < nw ? sh[l] : 0.0;
    r = warp_sumd(r);
    return r;
}

/* ---------------------------------------------------------------- simple kernels */
/* in-place rounding of rows: n values per row (multiple of the block), rows = gridDim.x; one warp per 32-block
   (FP8 E4M3 with power-of-2 scales per 32, FP4 with power-of-2 scales per 32, FP4 with E4M3 scales per 16) */
__global__ void k_sim_fp8(float* x, int n, int stride) {      /* grid (n / blockDim.x, rows) */
    float* r = x + (size_t)blockIdx.y * stride + (size_t)blockIdx.x * blockDim.x;
    int lane = threadIdx.x & 31;
    for (int b = (threadIdx.x >> 5) * 32; b < (int)blockDim.x && blockIdx.x * blockDim.x + b < n; b += (blockDim.x >> 5) * 32) {
        float v = r[b + lane];
        float am = warp_max(fabsf(v));
        float s = pow2_ceil(fmaxf(am, 1e-4f) * (1.f / 448.f)), is = 1.f / s;
        float u = fminf(fmaxf(v * is, -448.f), 448.f);
        r[b + lane] = v_rne_e4m3(u) * s;
    }
}
__global__ void k_sim_fp4p2(float* x, int n, int stride) {
    float* r = x + (size_t)blockIdx.x * stride;
    int lane = threadIdx.x & 31;
    for (int b = (threadIdx.x >> 5) * 32; b < n; b += (blockDim.x >> 5) * 32) {
        float v = r[b + lane];
        float am = warp_max(fabsf(v));
        float s = pow2_ceil(fmaxf(am, 6.f * 0x1p-126f) * (1.f / 6.f)), is = 1.f / s;
        float u = fminf(fmaxf(v * is, -6.f), 6.f);
        r[b + lane] = v_rne_e2m1(u) * s;
    }
}
__device__ void sim_fp4e4_16(float* r, int n) {             /* one warp, n % 32 == 0: two 16-blocks per step */
    int lane = threadIdx.x & 31;
    for (int b = 0; b < n; b += 32) {
        float v = r[b + lane];
        float am = fabsf(v);
        for (int o = 8; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));   /* within 16 lanes */
        float s = rne_e4m3_s(fmaxf(am, 6.f * 0x1p-9f) / 6.f);
        float u = fminf(fmaxf(v / s, -6.f), 6.f);
        r[b + lane] = v_rne_e2m1(u) * s;
    }
}

/* Q8 quantization of rows (the llama.cpp rounding); n values per row, rows = gridDim.x; one warp per 32-block */
__global__ void k_quant(const float* x, int n, int xstride, int8_t* q, float* d) {
    const float* r = x + (size_t)blockIdx.x * xstride;
    int8_t* qr = q + (size_t)blockIdx.x * n;
    float* dr = d + (size_t)blockIdx.x * (n / QK);
    int lane = threadIdx.x & 31;
    for (int b = (threadIdx.x >> 5) * 32; b < n; b += (blockDim.x >> 5) * 32) {
        float v = r[b + lane];
        float am = warp_max(fabsf(v));
        float id = am != 0.f ? 127.f / am : 0.f;
        int i = __float2int_rn(v * id);
        i = i > 127 ? 127 : (i < -128 ? -128 : i);
        qr[b + lane] = (int8_t)i;
        if (lane == 0) dr[b / QK] = f16r(am / 127.f);
    }
}

/* k_quant with a warp per 32-block over many thread blocks (grid (n / 256, rows), 256 threads): the same arithmetic
   per block, so the same bits, without one thread block walking the whole row */
__global__ void k_quantm(const float* x, int n, int xstride, int8_t* q, float* d) {
    const int b = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 32, lane = threadIdx.x & 31;
    if (b >= n) return;
    const float* r = x + (size_t)blockIdx.y * xstride;
    float v = r[b + lane];
    float am = warp_max(fabsf(v));
    float id = am != 0.f ? 127.f / am : 0.f;
    int i = __float2int_rn(v * id);
    i = i > 127 ? 127 : (i < -128 ? -128 : i);
    q[(size_t)blockIdx.y * n + b + lane] = (int8_t)i;
    if (lane == 0) d[(size_t)blockIdx.y * (n / QK) + b / QK] = f16r(am / 127.f);
}

/* RMS norm of rows in place (or to y), weights w (may be NULL); rows = gridDim.x */
__global__ void k_rmsnorm(float* y, int ystride, const float* x, int xstride, const float* w, int n) {
    const float* r = x + (size_t)blockIdx.x * xstride;
    float* o = y + (size_t)blockIdx.x * ystride;
    double s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += (double)r[i] * (double)r[i];
    s = block_sumd(s);
    float rr = 1.f / sqrtf((float)(s / n) + 1e-20f);
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = (w ? w[i] : 1.f) * (r[i] * rr);
}

/* k_rmsnorm + k_quant in two short kernels over many thread blocks, with k_rmsnorm's exact fp64 tree: k_rmsnorm's
   1024 threads become 1024 virtual threads in 8 blocks of 128 (thread v sums elements v, v + 1024, ... in order, then
   the butterfly of its warp); k_rmsq takes the 32 warp sums (block_sumd's second stage), normalizes its part of the
   row and quantizes it as k_quant (a warp per 32-block). wsum [rows][32]. */
__global__ void __launch_bounds__(128) k_rms_part(const float* x, int xstride, int n, double* wsum) {
    const float* r = x + (size_t)blockIdx.y * xstride;
    const int v = blockIdx.x * 128 + threadIdx.x;
    double s = 0;
    for (int i = v; i < n; i += 1024) s += (double)r[i] * (double)r[i];
    s = warp_sumd(s);
    if ((threadIdx.x & 31) == 0) wsum[(size_t)blockIdx.y * 32 + (v >> 5)] = s;
}
__global__ void __launch_bounds__(256) k_rmsq(float* y, int ystride, const float* x, int xstride, const float* w, int n,
                                              const double* wsum, int8_t* q, float* d) {
    __shared__ float rrs;
    const int lane = threadIdx.x & 31;
    if (threadIdx.x < 32) {
        double r = warp_sumd(wsum[(size_t)blockIdx.y * 32 + lane]);
        if (lane == 0) rrs = 1.f / sqrtf((float)(r / n) + 1e-20f);
    }
    __syncthreads();
    const float rr = rrs;
    const int b = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 32;
    if (b >= n) return;
    const int i = b + lane;
    const float o = (w ? w[i] : 1.f) * (x[(size_t)blockIdx.y * xstride + i] * rr);
    y[(size_t)blockIdx.y * ystride + i] = o;
    float am = warp_max(fabsf(o));
    float id = am != 0.f ? 127.f / am : 0.f;
    int qi = __float2int_rn(o * id);
    qi = qi > 127 ? 127 : (qi < -128 ? -128 : qi);
    q[(size_t)blockIdx.y * n + i] = (int8_t)qi;
    if (lane == 0) d[(size_t)blockIdx.y * (n / QK) + b / QK] = f16r(am / 127.f);
}

/* RoPE on the last RD dims of nv vectors of length len per token; cs [T][cstride] (32 cos/sin pairs at csoff) */
__global__ void k_rope(float* x, int nv, int len, const float* cs, int cstride, int csoff, int inverse) {
    int t = blockIdx.x, v = blockIdx.y * blockDim.y + threadIdx.y, i = threadIdx.x;   /* i < RD / 2 */
    if (v >= nv) return;
    const float* c2 = cs + (size_t)t * cstride + csoff;
    float c = c2[2 * i], s = inverse ? -c2[2 * i + 1] : c2[2 * i + 1];
    float* p = x + ((size_t)t * nv + v) * len + len - RD;
    float x0 = p[2 * i], x1 = p[2 * i + 1];
    p[2 * i] = x0 * c - x1 * s;
    p[2 * i + 1] = x0 * s + x1 * c;
}

__global__ void k_round_f16(float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) x[i] = f16r(x[i]);
}
__global__ void k_scale(float* x, size_t n, float s) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) x[i] *= s;
}
__global__ void k_add(float* y, const float* x, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) y[i] += x[i];
}

/* ---------------------------------------------------------------- hyper-connections */
/* the 24 x 20480 F32 mix projection: thread (t, row, chunk, lane 0..15), lane j sums w[k + j] * x[k + j] for
   k = 0, 16, ... of its chunk; the chunk value = hsum8 of (lane l + lane l + 8); part [HKC][T][MIX] */
__global__ void k_hcmix(const float* W, const float* h, int T, float* part) {
    int t = blockIdx.x, r = blockIdx.y, c = threadIdx.x >> 4, j = threadIdx.x & 15;   /* 128 threads */
    const int kc = HC * D / HKC;
    const float* w = W + (size_t)r * HC * D + (size_t)c * kc;
    const float* x = h + (size_t)t * HC * D + (size_t)c * kc;
    float a = 0.f;
#pragma unroll 8
    for (int k = 0; k < kc; k += 16) a = __fmaf_rn(w[k + j], x[k + j], a);
    float b = __shfl_down_sync(0xffffffffu, a, 8, 16);
    __shared__ float s[HKC][8];
    if (j < 8) s[c][j] = a + b;
    __syncthreads();
    if (j == 0) part[((size_t)c * T + t) * MIX + r] = hsum8v(s[c]);
}

/* k_hcmix's values with the token's row read once (prefill P6, KINDI_DSV_HCMIX2, default on): a block per token,
   each thread keeps all MIX partial sums of its lane (the same fma chain per (row r, chunk c, lane j) as k_hcmix:
   k = j, j + 16, ... in order), then the same shuffle and hsum8v per (c, r). k_hcmix's grid (token, r) read the
   token's HC * D values once per r (24 times). */
__global__ void __launch_bounds__(128) k_hcmix2(const float* W, const float* h, int T, float* part) {
    const int t = blockIdx.x, c = threadIdx.x >> 4, j = threadIdx.x & 15;
    const int kc = HC * D / HKC;
    const float* x = h + (size_t)t * HC * D + (size_t)c * kc;
    float a[MIX];
#pragma unroll
    for (int r = 0; r < MIX; r++) a[r] = 0.f;
#pragma unroll 2
    for (int k = 0; k < kc; k += 16) {
        const float xv = x[k + j];
#pragma unroll
        for (int r = 0; r < MIX; r++) a[r] = __fmaf_rn(W[(size_t)r * HC * D + (size_t)c * kc + k + j], xv, a[r]);
    }
    __shared__ float s[HKC][MIX][8];
#pragma unroll
    for (int r = 0; r < MIX; r++) {
        const float b = __shfl_down_sync(0xffffffffu, a[r], 8, 16);
        if (j < 8) s[c][r][j] = a[r] + b;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < HKC * MIX; i += blockDim.x) {
        const int cc = i / MIX, r = i % MIX;
        part[((size_t)cc * T + t) * MIX + r] = hsum8v(s[cc][r]);
    }
}
static int hcmix2_on() {
    static int v = -1;
    if (v < 0) v = !getenv("KINDI_DSV_HCMIX2") || atoi(getenv("KINDI_DSV_HCMIX2")) != 0;
    return v;
}

/* per token: the mixes -> pre / post / comb (Sinkhorn), as mix_tok; one thread per token; rs = 1 / rms of h */
__global__ void k_mix(const float* part, const float* h, int T, const float* scale, const float* base, float* pre,
                      float* post, float* comb, const double* rsv) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const float eps = 1e-6f;
    double ss = 0;
    for (int c = 0; c < RPARTS; c++) ss += rsv[t * RPARTS + c];
    float r = 1.f / sqrtf((float)(ss / (HC * D)) + 1e-20f);
    float m[MIX];
    for (int i = 0; i < MIX; i++) {
        float v = part[(size_t)t * MIX + i];
        for (int c = 1; c < HKC; c++) v += part[((size_t)c * T + t) * MIX + i];
        m[i] = v * r;
    }
    float *pr = pre + t * HC, *po = post + t * HC, *c = comb + t * 16;
    for (int j = 0; j < HC; j++) pr[j] = 1.f / (1.f + d_expf(-(m[j] * scale[0] + base[j]))) + eps;
    for (int j = 0; j < HC; j++) po[j] = 2.f / (1.f + d_expf(-(m[j + HC] * scale[1] + base[j + HC])));
    for (int j = 0; j < HC; j++)
        for (int k = 0; k < HC; k++) c[j * HC + k] = m[j * HC + k + 2 * HC] * scale[2] + base[j * HC + k + 2 * HC];
    for (int j = 0; j < HC; j++) {
        float mx = c[j * HC];
        for (int k = 1; k < HC; k++) mx = fmaxf(mx, c[j * HC + k]);
        float s2 = 0;
        for (int k = 0; k < HC; k++) { c[j * HC + k] = d_expf(c[j * HC + k] - mx); s2 += c[j * HC + k]; }
        for (int k = 0; k < HC; k++) c[j * HC + k] = c[j * HC + k] / s2 + eps;
    }
    for (int it = 0; it < 20; it++) {
        if (it > 0)
            for (int j = 0; j < HC; j++) {
                float s2 = 0;
                for (int k = 0; k < HC; k++) s2 += c[j * HC + k];
                for (int k = 0; k < HC; k++) c[j * HC + k] /= s2 + eps;
            }
        for (int k = 0; k < HC; k++) {
            float s2 = 0;
            for (int j = 0; j < HC; j++) s2 += c[j * HC + k];
            for (int j = 0; j < HC; j++) c[j * HC + k] /= s2 + eps;
        }
    }
}

/* the same as k_mix with a warp per token: lane i < 24 makes mix i; lanes 0-3 pre, 4-7 post, 8-23 the 4 x 4 comb
   entry (lane - 8) = (j, k); every sum is gathered by shuffles and added in the CPU's order (left to right) */
__global__ void k_mixw(const float* part, int T, const float* scale, const float* base, float* pre, float* post,
                       float* comb, const double* rsv, int which) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const float eps = 1e-6f;
    double ss = 0;
    for (int c = 0; c < RPARTS; c++) ss += rsv[t * RPARTS + c];
    const float r = 1.f / sqrtf((float)(ss / (HC * D)) + 1e-20f);
    float m = 0.f;
    if (lane < MIX) {
        float v = part[(size_t)t * MIX + lane];
        for (int c = 1; c < HKC; c++) v += part[((size_t)c * T + t) * MIX + lane];
        m = v * r;
    }
    if (which != 2) {
        if (lane < HC) pre[t * HC + lane] = 1.f / (1.f + d_expf(-(m * scale[0] + base[lane]))) + eps;
        else if (lane < 2 * HC) post[t * HC + lane - HC] = 2.f / (1.f + d_expf(-(m * scale[1] + base[lane])));
        if (which == 1) return;
    }
    /* comb: lane 8 + j * 4 + k */
    const bool cl = lane >= 2 * HC && lane < MIX;
    const int ci = lane - 2 * HC, j = ci >> 2, k = ci & 3;
    float c = cl ? m * scale[2] + base[lane] : 0.f;
    /* row softmax: max over k, exp, sum in k order, then / sum + eps */
    const int rb = 2 * HC + j * 4;                 /* lane of (j, 0) */
    float mx = __shfl_sync(0xffffffffu, c, cl ? rb : 0);
    for (int q = 1; q < HC; q++) mx = fmaxf(mx, __shfl_sync(0xffffffffu, c, cl ? rb + q : 0));
    c = cl ? d_expf(c - mx) : 0.f;
    float s2 = 0.f;
    for (int q = 0; q < HC; q++) s2 += __shfl_sync(0xffffffffu, c, cl ? rb + q : 0);
    c = c / s2 + eps;
    for (int it = 0; it < 20; it++) {
        if (it > 0) {
            float a = 0.f;
            for (int q = 0; q < HC; q++) a += __shfl_sync(0xffffffffu, c, cl ? rb + q : 0);
            c /= a + eps;
        }
        float b = 0.f;
        for (int q = 0; q < HC; q++) b += __shfl_sync(0xffffffffu, c, cl ? 2 * HC + q * 4 + k : 0);
        c /= b + eps;
    }
    if (cl) comb[t * 16 + ci] = c;
}

/* fp64 sums of squares of HC * D values per token in RPARTS parts (blocks), for the mix */
__global__ void k_rinv(const float* x, int n, double* out) {
    const float* r = x + (size_t)blockIdx.x * n + (size_t)blockIdx.y * (n / RPARTS);
    double s = 0;
    for (int i = threadIdx.x; i < n / RPARTS; i += blockDim.x) s += (double)r[i] * (double)r[i];
    s = block_sumd(s);
    if (threadIdx.x == 0) out[blockIdx.x * RPARTS + blockIdx.y] = s;
}

/* x[t] = sum_c pre_in[t][c] * h[t][c] (v = p0 * h0, then v = v + pc * hc) */
__global__ void k_collapse(const float* h, const float* pin, float* x) {
    int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    const float* ht = h + (size_t)t * HC * D;
    const float* p = pin + t * HC;
    float v = p[0] * ht[d];
    for (int k = 1; k < HC; k++) v = v + p[k] * ht[k * D + d];
    x[(size_t)t * D + d] = v;
}
/* the final collapse before the head: v = 0, v += pc * hc */
__global__ void k_collapse0(const float* h, const float* pin, float* x) {
    int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    const float* ht = h + (size_t)t * HC * D;
    const float* p = pin + t * HC;
    float v = 0;
    for (int k = 0; k < HC; k++) v += p[k] * ht[k * D + d];
    x[(size_t)t * D + d] = v;
}

/* h[t][j] = post[j] * y + sum_i comb[i][j] * h[t][i] */
__global__ void k_post(float* h, const float* y, const float* post, const float* comb) {
    int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    float* ht = h + (size_t)t * HC * D;
    const float *po = post + t * HC, *c = comb + t * 16;
    float v = y[(size_t)t * D + d], r[HC], o[HC];
    for (int i = 0; i < HC; i++) r[i] = ht[i * D + d];
    for (int j = 0; j < HC; j++) {
        float s = c[j] * r[0];
        for (int i = 1; i < HC; i++) s = s + c[i * HC + j] * r[i];
        o[j] = po[j] * v + s;
    }
    for (int j = 0; j < HC; j++) ht[j * D + d] = o[j];
}

/* embeddings: h[t][c] = e[t] for the 4 copies, pre = (1, 0, 0, 0) */
__global__ void k_embed(const float* e, float* h, float* pre) {
    int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    float v = e[(size_t)t * D + d];
    for (int c = 0; c < HC; c++) h[((size_t)t * HC + c) * D + d] = v;
    if (d < HC) pre[t * HC + d] = d == 0;
}

/* engram gate: block per (token, copy c): dt from fp64 sums, then h[c] += g * val */
__global__ void k_eng_gate(float* h, const float* ekv, const float* gw) {
    int t = blockIdx.x, c = blockIdx.y;
    float* hc = h + ((size_t)t * HC + c) * D;
    const float* key = ekv + (size_t)t * (HC + 1) * D;
    const float *kc = key + (size_t)c * D, *val = key + (size_t)HC * D, *wc = gw + (size_t)c * D;
    double sh = 0, sk = 0, dot = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        sh += (double)hc[d] * hc[d];
        sk += (double)kc[d] * kc[d];
        dot += (double)hc[d] * wc[d] * kc[d];
    }
    sh = block_sumd(sh); __syncthreads();
    sk = block_sumd(sk); __syncthreads();
    dot = block_sumd(dot);
    float rstd = (1.f / sqrtf((float)(sh / D) + 1e-20f)) * (1.f / sqrtf((float)(sk / D) + 1e-20f));
    float dt = (float)dot * rstd * (1.f / sqrtf((float)D));
    float g = sqrtf(fmaxf(fabsf(dt), 1e-6f));
    g = 1.f / (1.f + d_expf(-(dt < 0 ? -g : g)));
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += blockDim.x) hc[d] += g * val[d];
}

/* ---------------------------------------------------------------- attention pieces */
/* kv of the new tokens: rms norm, RoPE, FP8 rounding, fp16; into the window ring. Block per token (HD threads). */
__global__ void k_kv_win(const float* kvw, const float* kvnorm, const float* cs, int csoff, float* win, int W, const int* ctl,
                         int flags) {
    const int pos = ctl[0];
    int t = blockIdx.x, d = threadIdx.x;
    __shared__ float v[HD];
    const float* x = kvw + (size_t)t * HD;
    double s = (double)x[d] * (double)x[d];
    s = block_sumd(s);
    float rr = 1.f / sqrtf((float)(s / HD) + 1e-20f);
    v[d] = kvnorm[d] * (x[d] * rr);
    __syncthreads();
    if (d < RD / 2) {
        const float* c2 = cs + (size_t)t * 2 * RD + csoff;
        float c = c2[2 * d], sn = c2[2 * d + 1];
        float x0 = v[HD - RD + 2 * d], x1 = v[HD - RD + 2 * d + 1];
        v[HD - RD + 2 * d] = x0 * c - x1 * sn;
        v[HD - RD + 2 * d + 1] = x0 * sn + x1 * c;
    }
    __syncthreads();
    float y = v[d];
    if (flags & F_FP8_KV) {
        float am = warp_max(fabsf(y));
        float sc = pow2_ceil(fmaxf(am, 1e-4f) * (1.f / 448.f)), is = 1.f / sc;
        y = v_rne_e4m3(fminf(fmaxf(y * is, -448.f), 448.f)) * sc;
    }
    if (flags & F_F16_CACHE) y = f16r(y);
    win[(size_t)((pos + t) % W) * HD + d] = y;
}

/* compressor of a kv source layer: one block of HD threads, tokens in order (the pooling state carries over between
   calls); writes the latents of the completed groups, rms-normed, to lat [nl][HD] and quantized */
__global__ void k_compress(const float* ck, const float* cg, int T, const int* ctl, int r, float* cst_kv, float* cst_sc,
                           const float* cnorm, float* lat, int8_t* latq, float* latd) {
    const int pos = ctl[0];
    int d = threadIdx.x, nl = 0;
    for (int t = 0; t < T; t++) {
        int p = pos + t;
        float x;
        if (r == 1) x = ck[(size_t)t * HD + d];
        else {
            int slot = p % CRING, s0 = (p + CRING - 1) % CRING;
            cst_kv[slot * HD + d] = ck[(size_t)t * HD + d];
            cst_sc[slot * HD + d] = cg[(size_t)t * HD + d];
            if ((p + 1) % r) continue;
            float a = cst_sc[s0 * HD + d], b = cst_sc[slot * HD + d], m = fmaxf(a, b);
            float ea = d_expf(a - m), eb = d_expf(b - m), s = ea + eb;
            x = cst_kv[s0 * HD + d] * (ea / s) + cst_kv[slot * HD + d] * (eb / s);
        }
        double q = (double)x * (double)x;
        q = block_sumd(q);
        float rr = 1.f / sqrtf((float)(q / HD) + 1e-20f);
        float y = cnorm[d] * (x * rr);
        lat[(size_t)nl * HD + d] = y;
        float am = warp_max(fabsf(y));
        float id = am != 0.f ? 127.f / am : 0.f;
        int i = __float2int_rn(y * id);
        latq[(size_t)nl * HD + d] = (int8_t)(i > 127 ? 127 : (i < -128 ? -128 : i));
        if ((d & 31) == 0) latd[(size_t)nl * (HD / QK) + d / QK] = f16r(am / 127.f);
        nl++;
        __syncthreads();
    }
}

/* the latents -> index keys ik[g] and compressed kv ckv[g]; block per latent (HD threads); cs_lat [nl][RD] */
#define CKV4_ROW (HD / 2 + HD / 16)    /* KINDI_DSV_CKV4: bytes of a packed compressed-KV entry (see KRow) */
__device__ int g_ckv4;
/* FP4 E2M1 value (one of 0, 0.5, 1, 1.5, 2, 3, 4, 6 with a sign) -> its 4-bit code (bit 3 = sign) */
__device__ __forceinline__ int e2m1_code(float v) {
    const float a = fabsf(v);
    const int m = a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3 : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.f ? 6 : 7;
    return m | (v < 0.f || (v == 0.f && signbit(v)) ? 8 : 0);
}
/* a positive E4M3 value (as rne_e4m3_s returns) -> its byte */
__device__ __forceinline__ int e4m3_code(float v) {
    int ex;
    const float fr = frexpf(v, &ex);                 /* v = fr * 2^ex, fr in [0.5, 1) */
    int e = ex - 1 + 7;                              /* biased exponent of 1.m form */
    if (e >= 1) return (e << 3) | (int)lrintf((fr * 2.f - 1.f) * 8.f);
    return (int)lrintf(v * 512.f);                   /* subnormal: mt x 2^-9 */
}
__global__ void k_lat(const float* lat, const float* latk, const int* latg, const float* cs_lat, const float* iknorm,
                      float* ik, float* ckv, int flags, const int* nlp) {
    if ((int)blockIdx.x >= *nlp) return;
    int i = blockIdx.x, d = threadIdx.x, g = latg[i];
    __shared__ float kn[IHD], lv[HD];
    __shared__ double ws[HD / 32];
    const float* cs = cs_lat + (size_t)i * RD;
    double s = d < IHD ? (double)latk[(size_t)i * IHD + d] * (double)latk[(size_t)i * IHD + d] : 0.0;
    s = warp_sumd(s);
    if ((d & 31) == 0) ws[d >> 5] = s;
    __syncthreads();
    s = (ws[0] + ws[1]) + (ws[2] + ws[3]);
    if (d < IHD) {
        float rr = 1.f / sqrtf((float)(s / IHD) + 1e-20f);
        kn[d] = iknorm[d] * (latk[(size_t)i * IHD + d] * rr);
    }
    lv[d] = lat[(size_t)i * HD + d];
    __syncthreads();
    if (d < RD / 2) {
        float c = cs[2 * d], sn = cs[2 * d + 1];
        float x0 = kn[IHD - RD + 2 * d], x1 = kn[IHD - RD + 2 * d + 1];
        kn[IHD - RD + 2 * d] = x0 * c - x1 * sn;
        kn[IHD - RD + 2 * d + 1] = x0 * sn + x1 * c;
        x0 = lv[HD - RD + 2 * d]; x1 = lv[HD - RD + 2 * d + 1];
        lv[HD - RD + 2 * d] = x0 * c - x1 * sn;
        lv[HD - RD + 2 * d + 1] = x0 * sn + x1 * c;
    }
    __syncthreads();
    if (d < IHD) {
        float y = kn[d];
        if (flags & F_FP4_IDX) {
            float am = warp_max(fabsf(y));
            float sc = pow2_ceil(fmaxf(am, 6.f * 0x1p-126f) * (1.f / 6.f)), is = 1.f / sc;
            y = v_rne_e2m1(fminf(fmaxf(y * is, -6.f), 6.f)) * sc;
        }
        if (flags & F_F16_CACHE) y = f16r(y);
        ik[(size_t)g * IHD + d] = y;
    }
    float y = lv[d];
    if ((flags & F_FP4_CKV) || g_ckv4) {      /* the packed layout holds only FP4-rounded values (KINDI_DSV_CKV4) */
        float am = fabsf(y);
        for (int o = 8; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        float sc = rne_e4m3_s(fmaxf(am, 6.f * 0x1p-9f) / 6.f);
        const float qv = v_rne_e2m1(fminf(fmaxf(y / sc, -6.f), 6.f));
        y = qv * sc;
        if (g_ckv4) {
            const int c = e2m1_code(qv);
            const int c1 = __shfl_down_sync(0xffffffffu, c, 1);
            uint8_t* row = (uint8_t*)ckv + (size_t)g * CKV4_ROW;
            if (!(d & 1)) row[d >> 1] = (uint8_t)(c | (c1 << 4));
            if (!(d & 15)) row[HD / 2 + (d >> 4)] = (uint8_t)e4m3_code(sc);
            return;
        }
    }
    if (flags & F_F16_CACHE) y = f16r(y);
    ckv[(size_t)g * HD + d] = y;
}

/* index query prep: RoPE on the 32 heads (compressed frequencies), FP4 rounding; weights scaled. 32 warps. */
__global__ void k_iq_prep(float* iq, float* iw, const float* cs, int flags) {
    int t = blockIdx.x, hh = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float* q = iq + ((size_t)t * IH + hh) * IHD;
    const float* c2 = cs + (size_t)t * 2 * RD + RD;
    float c = c2[2 * lane], sn = c2[2 * lane + 1];
    float x0 = q[IHD - RD + 2 * lane], x1 = q[IHD - RD + 2 * lane + 1];
    __syncwarp();
    q[IHD - RD + 2 * lane] = x0 * c - x1 * sn;
    q[IHD - RD + 2 * lane + 1] = x0 * sn + x1 * c;
    __syncwarp();
    if (flags & F_FP4_IDX)
        for (int b = 0; b < IHD; b += 32) {
            float v = q[b + lane];
            float am = warp_max(fabsf(v));
            float s = pow2_ceil(fmaxf(am, 6.f * 0x1p-126f) * (1.f / 6.f)), is = 1.f / s;
            q[b + lane] = v_rne_e2m1(fminf(fmaxf(v * is, -6.f), 6.f)) * s;
        }
    if (lane == 0) iw[t * IH + hh] *= (1.f / sqrtf((float)IHD)) * (1.f / sqrtf((float)IH));
}

/* indexer scores: thread per (token, group); sc [T][scs]; n_t = (pos + t + 1) / r; cand masks above CAND_SRC */
__global__ void k_idx_score(const float* iq, const float* iw, const float* ik, const int* ctl, int r, int use_cand,
                            const uint8_t* cand, int cands, float* sc, int scs) {
    const int pos = ctl[0];
    int t = blockIdx.y;
    int n = (pos + t + 1) / r;
    if (blockIdx.x * blockDim.x >= n) return;
    __shared__ float qt[IHD][IH];
    __shared__ float w[IH];
    for (int i = threadIdx.x; i < IH * IHD; i += blockDim.x) {
        int hh = i / IHD, d = i % IHD;
        qt[d][hh] = iq[(size_t)t * IH * IHD + i];
    }
    if (threadIdx.x < IH) w[threadIdx.x] = iw[t * IH + threadIdx.x];
    __syncthreads();
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n) return;
    float* out = sc + (size_t)t * scs;
    if (use_cand && !cand[(size_t)t * cands + g / CBLK]) { out[g] = -INFINITY; return; }
    const float* k = ik + (size_t)g * IHD;
    float acc[IH];
#pragma unroll
    for (int j = 0; j < IH; j++) acc[j] = 0.f;
    for (int d = 0; d < IHD; d++) {
        float kb = k[d];
#pragma unroll
        for (int j = 0; j < IH; j++) acc[j] = __fmaf_rn(qt[d][j], kb, acc[j]);
    }
    float s8[8];
#pragma unroll
    for (int l = 0; l < 8; l++) s8[l] = 0.f;
#pragma unroll
    for (int j = 0; j < IH / 8; j++)
#pragma unroll
        for (int l = 0; l < 8; l++) s8[l] = __fmaf_rn(fmaxf(acc[8 * j + l], 0.f), w[8 * j + l], s8[l]);
    out[g] = hsum8v(s8);
}

/* layer-20 block scores: max over each block of CBLK; the newest (partial) block +inf */
__global__ void k_blockmax(const float* sc, int scs, const int* ctl, int r, float* bs, int bss) {
    const int pos = ctl[0];
    int t = blockIdx.y, b = blockIdx.x * blockDim.x + threadIdx.x;
    int n = (pos + t + 1) / r, nb = (n + CBLK - 1) / CBLK;
    if (b >= nb) return;
    float m = -INFINITY;
    for (int g = b * CBLK; g < (b + 1) * CBLK && g < n; g++) m = fmaxf(m, sc[(size_t)t * scs + g]);
    if (b == (n - 1) / CBLK) m = INFINITY;
    bs[(size_t)t * bss + b] = m;
}

/* Top-k of a row (the k largest; ties at the threshold: the lowest indices; output ascending), as topk_idx. One
   block (1024 threads) per row: radix select on order-preserving keys, then an ordered compaction. n = (pos + t + 1)
   / r, or the number of CBLK blocks of that (blocks = 1, then cand[b] = 1 for the selected finite blocks). */
__device__ __forceinline__ uint32_t fkey(float f) {
    uint32_t u = __float_as_uint(f == 0.f ? 0.f : f);      /* -0 == +0 as in the float comparisons */
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void k_topk(const float* sc, int scs, const int* ctl, int r, int blocks, int k, int* out, int outs, int* nout,
                       uint8_t* cand, int cands) {
    const int pos = ctl[0];
    int t = blockIdx.x;
    int n = (pos + t + 1) / r;
    if (blocks) n = (n + CBLK - 1) / CBLK;
    const float* s = sc + (size_t)t * scs;
    int* o = out + (size_t)t * outs;
    __shared__ unsigned hist[256];
    __shared__ uint32_t sprefix, smask;
    __shared__ int sk, wsum[32];
    __shared__ unsigned sabove;
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    int cnt;
    if (n <= k) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = i;
        cnt = n;
        if (cand) {
            for (int i = threadIdx.x; i < n; i += blockDim.x) cand[(size_t)t * cands + i] = 1;
            if (threadIdx.x == 0 && nout) nout[t] = cnt;
            return;
        }
    } else {
        if (threadIdx.x == 0) { sprefix = 0; smask = 0; sk = k; sabove = 0; }
        __syncthreads();
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
            __syncthreads();
            uint32_t pre = sprefix, msk = smask;
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                uint32_t kk = fkey(s[i]);
                if ((kk & msk) == pre) atomicAdd(&hist[(kk >> shift) & 255], 1u);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                int need = sk, b = 255;
                for (; b > 0; b--) { if ((int)hist[b] >= need) break; need -= hist[b]; }
                sk = need;
                sprefix = pre | ((uint32_t)b << shift);
                smask = msk | (255u << shift);
            }
            __syncthreads();
        }
        const uint32_t th = sprefix;
        unsigned above = 0;
        for (int i = threadIdx.x; i < n; i += blockDim.x) above += fkey(s[i]) > th;
        for (int off = 16; off; off >>= 1) above += __shfl_xor_sync(0xffffffffu, above, off);
        if (lane == 0) atomicAdd(&sabove, above);
        __syncthreads();
        const int neq = k - (int)sabove;
        int base = 0, eqbase = 0;
        const unsigned lm = (1u << lane) - 1;
        for (int i0 = 0; i0 < n; i0 += blockDim.x) {
            int i = i0 + threadIdx.x;
            uint32_t kk = i < n ? fkey(s[i]) : 0;
            int isgt = i < n && kk > th, iseq = i < n && kk == th;
            unsigned beq = __ballot_sync(0xffffffffu, iseq);
            if (lane == 0) wsum[wid] = __popc(beq);
            __syncthreads();
            int peq = 0, teq = 0;
            for (int w = 0; w < nw; w++) { if (w < wid) peq += wsum[w]; teq += wsum[w]; }
            int take = isgt || (iseq && eqbase + peq + __popc(beq & lm) < neq);
            __syncthreads();
            unsigned bt = __ballot_sync(0xffffffffu, take);
            if (lane == 0) wsum[wid] = __popc(bt);
            __syncthreads();
            int pt = 0, tt = 0;
            for (int w = 0; w < nw; w++) { if (w < wid) pt += wsum[w]; tt += wsum[w]; }
            if (take) o[base + pt + __popc(bt & lm)] = i;
            base += tt;
            eqbase += teq;
            __syncthreads();
        }
        cnt = base;
    }
    if (threadIdx.x == 0 && nout) nout[t] = cnt;
    if (cand) {
        uint8_t* cr = cand + (size_t)t * cands;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) cr[i] = 0;
        __syncthreads();
        for (int j = threadIdx.x; j < cnt; j += blockDim.x) { int b = o[j]; if (s[b] > -INFINITY) cr[b] = 1; }
    }
}

/* attention entries of token t: window positions, then the selected compressed positions (ascending) */
__device__ __forceinline__ int attn_n(int p, int ratio, const int* ntop, int t) {
    int w0 = p - WIN + 1 < 0 ? 0 : p - WIN + 1;
    return (p - w0 + 1) + (ratio ? ntop[t] : 0);
}
/* KINDI_DSV_CKV4=1 (F9 option B): the compressed KV is stored as its FP4 codes and E4M3 scales (one per 16 values),
   CKV4_ROW = 288 bytes per entry instead of 2,048. The values are those of the F_FP4_CKV rounding (code value x
   scale, an exact product in fp32), so a reader gets the same float bits from either layout. A row handle: f = fp32
   row, or q = packed row (f unused). */
struct KRow { const float* f; const uint8_t* q; };
__device__ __forceinline__ float e2m1_val(int c) {
    const float m = (c & 7) < 4 ? 0.5f * (c & 7) : (float)(1 << (((c & 7) >> 1) - 1)) * (1.f + 0.5f * (c & 1));
    return c & 8 ? -m : m;
}
__device__ __forceinline__ float e4m3_val(int b) {       /* positive E4M3 (bias 7, subnormals below exponent 1) */
    const int ex = (b >> 3) & 15, mt = b & 7;
    return ex ? ldexpf(1.f + mt * 0.125f, ex - 7) : ldexpf(mt * 0.125f, -6);
}
__device__ __forceinline__ float kat(const KRow r, int d) {
    if (!r.q) return r.f[d];
    const int b = r.q[d >> 1];
    return e2m1_val(d & 1 ? b >> 4 : b & 15) * e4m3_val(r.q[HD / 2 + (d >> 4)]);
}
__device__ __forceinline__ KRow attn_ent(int e, int p, int W, const float* win, const int* topk, int t,
                                         const float* ckv) {
    int w0 = p - WIN + 1 < 0 ? 0 : p - WIN + 1, nw = p - w0 + 1;
    KRow r;
    r.q = NULL;
    if (e < nw) { r.f = win + (size_t)((w0 + e) % W) * HD; return r; }
    const size_t g = (size_t)topk[(size_t)t * ITOPK + e - nw];
    if (g_ckv4) { r.f = NULL; r.q = (const uint8_t*)ckv + g * CKV4_ROW; }
    else r.f = ckv + g * HD;
    return r;
}

/* scores q.k * scale for (token, head, entry): 8 lane chains over d (step 8), hsum8; thread per entry.
   qf16: the query rounded to fp16 first (llama.cpp mode) */
__global__ void k_att_scores(const float* q, int qf16, const float* win, int W, const int* ctl, int ratio, const int* topk,
                             const int* ntop, const float* ckv, float* S) {
    const int pos = ctl[0];
    int t = blockIdx.z, h = blockIdx.y, e = blockIdx.x * blockDim.x + threadIdx.x, p = pos + t;
    int n = attn_n(p, ratio, ntop, t);
    if (e >= n) return;
    const KRow k = attn_ent(e, p, W, win, topk, t, ckv);
    const float* qh = q + ((size_t)t * NH + h) * HD;
    float a[8];
#pragma unroll
    for (int l = 0; l < 8; l++) a[l] = 0.f;
    for (int d = 0; d < HD; d += 8)
#pragma unroll
        for (int l = 0; l < 8; l++) a[l] = __fmaf_rn(qf16 ? f16r(qh[d + l]) : qh[d + l], kat(k, d + l), a[l]);
    S[((size_t)t * NH + h) * MAXE + e] = hsum8v(a) * (1.f / sqrtf((float)HD));
}

/* Attention with each entry read once for 8 heads (as the CPU's split items). Scores: block per (chunk of ACS
   entries, group of 8 heads, token); thread = (entry, lane); lane l sums q[h][d + l] * k[d + l] over d = 0, 8, ...
   for the 8 heads, hsum8 by shuffles (the same order per head as k_att_scores). */
__global__ void __launch_bounds__(256) k_att_scores8(const float* q, int qf16, const float* win, int W, const int* ctl,
        int ratio, const int* topk, const int* ntop, const float* ckv, float* S) {
    const int pos = ctl[0];
    const int c = blockIdx.x, h0 = blockIdx.y * 8, t = blockIdx.z, p = pos + t;
    const int n = attn_n(p, ratio, ntop, t), e0 = c * ACS;
    if (e0 >= n) return;
    const int ne = n - e0 < ACS ? n - e0 : ACS;
    __shared__ float qs[8][HD];
    for (int i = threadIdx.x; i < 8 * HD; i += blockDim.x) {
        float v = q[((size_t)t * NH + h0) * HD + i];
        qs[i / HD][i % HD] = qf16 ? f16r(v) : v;
    }
    __syncthreads();
    const float scale = 1.f / sqrtf((float)HD);
    for (int i0 = 0; i0 < ne * 8; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x, el = i >> 3, l = i & 7;
        const bool live = el < ne;
        const KRow k = attn_ent(e0 + (live ? el : 0), p, W, win, topk, t, ckv);
        float a[8];
#pragma unroll
        for (int h = 0; h < 8; h++) a[h] = 0.f;
        for (int d = 0; d < HD; d += 8) {
            const float kv = kat(k, d + l);
#pragma unroll
            for (int h = 0; h < 8; h++) a[h] = __fmaf_rn(qs[h][d + l], kv, a[h]);
        }
#pragma unroll
        for (int h = 0; h < 8; h++) {
            float v = red8l(a[h]);
            if (live && l == 0) S[((size_t)t * NH + h0 + h) * MAXE + e0 + el] = v * scale;
        }
    }
}
/* token count from which the attention uses the kernels with more work per thread (KINDI_ATT_X_MIN, default 1: verify batches too) */
static int att_x_min() {
    static int v = -1;
    if (v < 0) v = getenv("KINDI_ATT_X_MIN") ? atoi(getenv("KINDI_ATT_X_MIN")) : 1;
    return v;
}
/* the same scores for prompt chunks: each thread makes 4 entries x 8 heads (a query value from shared memory feeds 4
   FMAs instead of 1); per score the lane chain and the reduction are k_att_scores8's (the same bits) */
__global__ void __launch_bounds__(256) k_att_scores8x4(const float* q, int qf16, const float* win, int W, const int* ctl,
        int ratio, const int* topk, const int* ntop, const float* ckv, float* S) {
    const int pos = ctl[0];
    const int c = blockIdx.x, h0 = blockIdx.y * 8, t = blockIdx.z, p = pos + t;
    const int n = attn_n(p, ratio, ntop, t), e0 = c * ACS;
    if (e0 >= n) return;
    const int ne = n - e0 < ACS ? n - e0 : ACS;
    __shared__ float qs[8][HD];
    for (int i = threadIdx.x; i < 8 * HD; i += blockDim.x) {
        float v = q[((size_t)t * NH + h0) * HD + i];
        qs[i / HD][i % HD] = qf16 ? f16r(v) : v;
    }
    __syncthreads();
    const float scale = 1.f / sqrtf((float)HD);
    const int eg = threadIdx.x >> 3, l = threadIdx.x & 7, ng = blockDim.x >> 3;   /* 32 entry groups */
    for (int b0 = 0; b0 < ne; b0 += 4 * ng) {
        KRow k[4]; bool live[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int el = b0 + eg + j * ng;
            live[j] = el < ne;
            k[j] = attn_ent(e0 + (live[j] ? el : 0), p, W, win, topk, t, ckv);
        }
        float a[4][8];
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int h = 0; h < 8; h++) a[j][h] = 0.f;
        for (int d = 0; d < HD; d += 8) {
            float kv[4];
#pragma unroll
            for (int j = 0; j < 4; j++) kv[j] = kat(k[j], d + l);
#pragma unroll
            for (int h = 0; h < 8; h++) {
                const float qv = qs[h][d + l];
#pragma unroll
                for (int j = 0; j < 4; j++) a[j][h] = __fmaf_rn(qv, kv[j], a[j][h]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int h = 0; h < 8; h++) {
                float v = red8l(a[j][h]);
                if (live[j] && l == 0) S[((size_t)t * NH + h0 + h) * MAXE + e0 + b0 + eg + j * ng] = v * scale;
            }
    }
}

/* split output: block per (chunk, group of 8 heads, token), thread per dim; ap[t][h][c][d] = sum_e p[h][e] * k_e[d] */
__global__ void __launch_bounds__(HD) k_att_split_out8(const float* S, const float* win, int W, const int* ctl, int ratio,
        const int* topk, const int* ntop, const float* ckv, float* ap) {
    const int pos = ctl[0];
    const int c = blockIdx.x, h0 = blockIdx.y * 8, t = blockIdx.z, d = threadIdx.x, p = pos + t;
    const int n = attn_n(p, ratio, ntop, t), e0 = c * ACS;
    if (e0 >= n) return;
    const int ne = n - e0 < ACS ? n - e0 : ACS;
    __shared__ float ps[8][ACS];
    for (int i = threadIdx.x; i < 8 * ACS; i += blockDim.x)
        ps[i / ACS][i % ACS] = (i % ACS) < ne ? S[((size_t)t * NH + h0 + i / ACS) * MAXE + e0 + i % ACS] : 0.f;
    __syncthreads();
    float o[8];
#pragma unroll
    for (int h = 0; h < 8; h++) o[h] = 0.f;
    for (int e = 0; e < ne; e++) {
        const float kv = kat(attn_ent(e0 + e, p, W, win, topk, t, ckv), d);
#pragma unroll
        for (int h = 0; h < 8; h++) o[h] = __fmaf_rn(ps[h][e], kv, o[h]);
    }
#pragma unroll
    for (int h = 0; h < 8; h++) ap[(((size_t)t * NH + h0 + h) * ANCH + c) * HD + d] = o[h];
}
/* the split output for prompt chunks: 256 threads, dims d and d + 256 per thread (a probability from shared memory
   feeds 2 FMAs); per (head, dim) the entry order is k_att_split_out8's (the same bits) */
__global__ void __launch_bounds__(HD / 2) k_att_split_out8x2(const float* S, const float* win, int W, const int* ctl, int ratio,
        const int* topk, const int* ntop, const float* ckv, float* ap) {
    const int pos = ctl[0];
    const int c = blockIdx.x, h0 = blockIdx.y * 8, t = blockIdx.z, d = threadIdx.x, p = pos + t;
    const int n = attn_n(p, ratio, ntop, t), e0 = c * ACS;
    if (e0 >= n) return;
    const int ne = n - e0 < ACS ? n - e0 : ACS;
    __shared__ float ps[8][ACS];
    for (int i = threadIdx.x; i < 8 * ACS; i += blockDim.x)
        ps[i / ACS][i % ACS] = (i % ACS) < ne ? S[((size_t)t * NH + h0 + i / ACS) * MAXE + e0 + i % ACS] : 0.f;
    __syncthreads();
    float o[8], o2[8];
#pragma unroll
    for (int h = 0; h < 8; h++) o[h] = o2[h] = 0.f;
    for (int e = 0; e < ne; e++) {
        const KRow kr = attn_ent(e0 + e, p, W, win, topk, t, ckv);
        const float kv = kat(kr, d), kv2 = kat(kr, d + HD / 2);
#pragma unroll
        for (int h = 0; h < 8; h++) { o[h] = __fmaf_rn(ps[h][e], kv, o[h]); o2[h] = __fmaf_rn(ps[h][e], kv2, o2[h]); }
    }
#pragma unroll
    for (int h = 0; h < 8; h++) {
        ap[(((size_t)t * NH + h0 + h) * ANCH + c) * HD + d] = o[h];
        ap[(((size_t)t * NH + h0 + h) * ANCH + c) * HD + d + HD / 2] = o2[h];
    }
}
/* llama.cpp-mode output for prompt chunks: dims d and d + 256 per thread, the same per-element sequence */
__global__ void __launch_bounds__(HD / 2) k_att_fa_out8x2(const float* S, const float* MS, const float* den, const float* win,
        int W, const int* ctl, int ratio, const int* topk, const int* ntop, const float* ckv, float* o) {
    const int pos = ctl[0];
    const int h0 = blockIdx.x * 8, t = blockIdx.y, d = threadIdx.x, p = pos + t;
    const int n = attn_n(p, ratio, ntop, t);
    float acc[8], acc2[8];
#pragma unroll
    for (int h = 0; h < 8; h++) acc[h] = acc2[h] = 0.f;
    for (int e = 0; e < n; e++) {
        const KRow kr = attn_ent(e, p, W, win, topk, t, ckv);
        const float kv = kat(kr, d), kv2 = kat(kr, d + HD / 2);
#pragma unroll
        for (int h = 0; h < 8; h++) {
            const size_t ix = ((size_t)t * NH + h0 + h) * MAXE + e;
            const float ms = MS[ix], sv = S[ix];
            if (ms != 1.f) { acc[h] = f16r(acc[h] * ms); acc2[h] = f16r(acc2[h] * ms); }
            acc[h] = f16r(acc[h] + sv * kv); acc2[h] = f16r(acc2[h] + sv * kv2);
        }
    }
#pragma unroll
    for (int h = 0; h < 8; h++) {
        const float dn = den[(size_t)t * NH + h0 + h];
        o[((size_t)t * NH + h0 + h) * HD + d] = acc[h] / dn;
        o[((size_t)t * NH + h0 + h) * HD + d + HD / 2] = acc2[h] / dn;
    }
}

/* llama.cpp-mode output: block per (group of 8 heads, token), thread per dim, all entries in order */
__global__ void __launch_bounds__(HD) k_att_fa_out8(const float* S, const float* MS, const float* den, const float* win,
        int W, const int* ctl, int ratio, const int* topk, const int* ntop, const float* ckv, float* o) {
    const int pos = ctl[0];
    const int h0 = blockIdx.x * 8, t = blockIdx.y, d = threadIdx.x, p = pos + t;
    const int n = attn_n(p, ratio, ntop, t);
    float acc[8];
#pragma unroll
    for (int h = 0; h < 8; h++) acc[h] = 0.f;
    for (int e = 0; e < n; e++) {
        const float kv = kat(attn_ent(e, p, W, win, topk, t, ckv), d);
#pragma unroll
        for (int h = 0; h < 8; h++) {
            const size_t ix = ((size_t)t * NH + h0 + h) * MAXE + e;
            const float ms = MS[ix];
            if (ms != 1.f) acc[h] = f16r(acc[h] * ms);
            acc[h] = f16r(acc[h] + S[ix] * kv);
        }
    }
#pragma unroll
    for (int h = 0; h < 8; h++) o[((size_t)t * NH + h0 + h) * HD + d] = acc[h] / den[(size_t)t * NH + h0 + h];
}

/* e^x for x <= 0 as exp256 in dsv41_cpu.c (Cephes polynomial), the same operations */
__device__ __forceinline__ float exp_poly(float x) {
    x = fmaxf(x, -87.f);
    float n = floorf(x * 1.44269504088896341f + 0.5f);
    x = x - n * 0.693359375f;
    x = x - n * -2.12194440e-4f;
    float y = 1.9875691500e-4f;
    y = y * x + 1.3981999507e-3f;
    y = y * x + 8.3334519073e-3f;
    y = y * x + 4.1665795894e-2f;
    y = y * x + 1.6666665459e-1f;
    y = y * x + 5.0000001201e-1f;
    y = ((y * x) * x + x) + 1.f;
    return y * __int_as_float(((int)n + 127) << 23);
}

/* Split attention (reference numerics), step 1: per (token, head, chunk of ACS entries): max, exp (polynomial in
   groups of 8 from the chunk start, expf for the tail), sum; probabilities in place of the scores */
__global__ void k_att_split_soft(float* S, const int* ctl, int ratio, const int* ntop, float* am, float* as) {
    const int pos = ctl[0];
    int t = blockIdx.y, h = blockIdx.x, c = threadIdx.x, p = pos + t;   /* threads = ANCH */
    int n = attn_n(p, ratio, ntop, t), nch = (n + ACS - 1) / ACS;
    if (c >= nch) return;
    float* sc = S + ((size_t)t * NH + h) * MAXE + c * ACS;
    int ne = n - c * ACS < ACS ? n - c * ACS : ACS;
    float mx = -1e30f;
    for (int j = 0; j < ne; j++) mx = fmaxf(mx, sc[j]);
    int j = 0, nv = ne & ~7;            /* the CPU's 8-wide vectors from the chunk start, then the scalar tail */
    for (; j < nv; j++) sc[j] = exp_poly(sc[j] - mx);
    for (; j < ne; j++) sc[j] = d_expf(sc[j] - mx);
    float sum = 0;
    for (j = 0; j < ne; j++) sum += sc[j];
    size_t pi = ((size_t)t * NH + h) * ANCH + c;
    am[pi] = mx;
    as[pi] = sum;
}
/* step 2: unnormalized outputs per chunk, ap[t][h][c][d] = sum_e p_e * k_e[d] (fma chain over e) */
__global__ void k_att_split_out(const float* S, const float* win, int W, const int* ctl, int ratio, const int* topk,
                                const int* ntop, const float* ckv, float* ap) {
    const int pos = ctl[0];
    int t = blockIdx.z, h = blockIdx.y, c = blockIdx.x, d = threadIdx.x, p = pos + t;   /* HD threads */
    int n = attn_n(p, ratio, ntop, t), nch = (n + ACS - 1) / ACS;
    if (c >= nch) return;
    int ne = n - c * ACS < ACS ? n - c * ACS : ACS;
    const float* sc = S + ((size_t)t * NH + h) * MAXE + c * ACS;
    float o = 0.f;
    for (int e = 0; e < ne; e++) o = __fmaf_rn(sc[e], kat(attn_ent(c * ACS + e, p, W, win, topk, t, ckv), d), o);
    ap[(((size_t)t * NH + h) * ANCH + c) * HD + d] = o;
}
/* step 3: merge the chunks of each head with the sink, into o[t][h] */
__global__ void k_att_combine(const float* ap, const float* am, const float* as, const float* sinks, const int* ctl, int ratio,
                              const int* ntop, float* o) {
    const int pos = ctl[0];
    int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x, p = pos + t;
    int n = attn_n(p, ratio, ntop, t), nch = (n + ACS - 1) / ACS;
    size_t pi = ((size_t)t * NH + h) * ANCH;
    __shared__ float wS[ANCH];
    if (d == 0) {
        float mx = am[pi];
        for (int c = 1; c < nch; c++) mx = fmaxf(mx, am[pi + c]);
        float w[ANCH], S = 0;
        for (int c = 0; c < nch; c++) { w[c] = d_expf(am[pi + c] - mx); S += as[pi + c] * w[c]; }
        S += d_expf(sinks[h] - mx);
        for (int c = 0; c < nch; c++) wS[c] = w[c] / S;
    }
    __syncthreads();
    float v = wS[0] * ap[pi * HD + d];
    for (int c = 1; c < nch; c++) v = v + wS[c] * ap[(pi + c) * HD + d];
    o[((size_t)t * NH + h) * HD + d] = v;
}

/* KINDI_DSV_ATT_TC=1 (prefill P1 for dsv41, sm_80+, opt-in: its rounding is not the CPU's): a prompt token's sparse
   attention in one kernel on the tensor cores, in place of scores / split_soft / split_out / combine. Every head of
   a token reads the same entries (its window rows, then its top-k compressed rows; a key row is also its value
   row), so a block takes one token and all NH = 64 heads as the rows of the products: the token's entries are loaded
   once per tile of 16 into shared memory as fp16 (fp32 rows or the packed FP4 rows, decoded as kat does), the
   scores S = Q K^T and the output P K run on mma.sync m16n8k16 (fp16 in, fp32 accumulation), with an online
   softmax in base 2 (fp32) and the head's sink in the final sum; no score matrix in memory. 8 warps: warp w takes
   heads 16 (w & 3) .. + 15 and the output dims 256 (w >> 2) .. + 255; its two halves of a score (each over 256 dims)
   are added through shared memory in the same order in both warps of a head group, so both see the same scores.
   Written from the published tiled-attention method (online softmax over key tiles); no engine's code. */
#define ATC_BK 16
#define ATC_LD (HD + 8)
static __device__ __forceinline__ uint32_t atc_pk2(float a, float b) {
    unsigned short ha, hb;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
    return (uint32_t)ha | ((uint32_t)hb << 16);
}
static __device__ __forceinline__ uint32_t atc_sa(const void* p) {
    unsigned long long a;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p));
    return (uint32_t)a;
}
static __device__ __forceinline__ void atc_ldsm4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(atc_sa(p)));
}
static __device__ __forceinline__ void atc_ldsm2(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(atc_sa(p)));
}
static __device__ __forceinline__ void atc_ldsm2t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1])
                 : "r"(atc_sa(p)));
}
static __device__ __forceinline__ void atc_mma(float* c, const uint32_t* a, const uint32_t* b) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
#define ATC_SMEM ((NH + ATC_BK) * ATC_LD * 2 + 2 * NH * ATC_BK * 4)
__global__ void __launch_bounds__(256) k_att_tc(const float* q, const float* win, int W, const int* ctl, int ratio,
        const int* topk, const int* ntop, const float* ckv, const float* sinks, float* o) {
    extern __shared__ __align__(16) unsigned char atc_sm[];
    uint16_t* Qs = (uint16_t*)atc_sm;
    uint16_t* Ks = Qs + NH * ATC_LD;
    float* Sx = (float*)(Ks + ATC_BK * ATC_LD);           /* [2 dim halves][NH][ATC_BK] partial scores */
    const int t = blockIdx.x, p = ctl[0] + t, n = attn_n(p, ratio, ntop, t);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, hg = w & 3, dh = w >> 2, fr = lane & 15;
    const float LOG2E_ = 1.4426950408889634f, qs = LOG2E_ / sqrtf((float)HD);
    for (int i = tid; i < NH * HD / 4; i += 256) {
        const int h = i / (HD / 4), c = (i % (HD / 4)) * 4;
        const float4 x = *(const float4*)(q + ((size_t)t * NH + h) * HD + c);
        uint32_t* dst = (uint32_t*)(Qs + h * ATC_LD + c);
        dst[0] = atc_pk2(x.x * qs, x.y * qs);
        dst[1] = atc_pk2(x.z * qs, x.w * qs);
    }
    float O[32][4];
#pragma unroll
    for (int i = 0; i < 32; i++) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;
    float ma = -INFINITY, mb = -INFINITY, la = 0.f, lb = 0.f;
    const int ra = 16 * hg + (lane >> 2), rb = ra + 8;
    for (int e0 = 0; e0 < n; e0 += ATC_BK) {
        __syncthreads();                                   /* the last tile is consumed (and Q is written) */
        for (int i = tid; i < ATC_BK * HD / 8; i += 256) {
            const int j = i / (HD / 8), c = (i % (HD / 8)) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (e0 + j < n) {
                const KRow kr = attn_ent(e0 + j, p, W, win, topk, t, ckv);
                if (!kr.q) {
                    const float4 a = *(const float4*)(kr.f + c), b = *(const float4*)(kr.f + c + 4);
                    v = make_uint4(atc_pk2(a.x, a.y), atc_pk2(a.z, a.w), atc_pk2(b.x, b.y), atc_pk2(b.z, b.w));
                } else {
                    float f[8];
#pragma unroll
                    for (int k = 0; k < 8; k++) f[k] = kat(kr, c + k);
                    v = make_uint4(atc_pk2(f[0], f[1]), atc_pk2(f[2], f[3]), atc_pk2(f[4], f[5]), atc_pk2(f[6], f[7]));
                }
            }
            *(uint4*)(Ks + j * ATC_LD + c) = v;
        }
        __syncthreads();
        /* partial scores of this warp's 16 heads x 16 entries over its 256 dims */
        float S[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 4
        for (int ks = 0; ks < HD / 32; ks++) {
            const int c0 = 256 * dh + 16 * ks;
            uint32_t a[4];
            atc_ldsm4(a, Qs + (16 * hg + fr) * ATC_LD + c0 + (lane >> 4) * 8);
#pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                uint32_t b[2];
                atc_ldsm2(b, Ks + (8 * nt + (fr & 7)) * ATC_LD + c0 + (fr >> 3) * 8);
                atc_mma(S[nt], a, b);
            }
        }
        float* sx = Sx + dh * NH * ATC_BK;
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            const int col = 8 * nt + 2 * (lane & 3);
            sx[ra * ATC_BK + col] = S[nt][0]; sx[ra * ATC_BK + col + 1] = S[nt][1];
            sx[rb * ATC_BK + col] = S[nt][2]; sx[rb * ATC_BK + col + 1] = S[nt][3];
        }
        __syncthreads();
        float mxa = -INFINITY, mxb = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int row = e < 2 ? ra : rb, col = 8 * nt + 2 * (lane & 3) + (e & 1);
                float s = __fadd_rn(Sx[row * ATC_BK + col], Sx[NH * ATC_BK + row * ATC_BK + col]);
                s = e0 + col < n ? s : -INFINITY;
                S[nt][e] = s;
                if (e < 2) mxa = fmaxf(mxa, s); else mxb = fmaxf(mxb, s);
            }
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 1));
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 2));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 1));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 2));
        const float na = fmaxf(ma, mxa), nb = fmaxf(mb, mxb);   /* entry 0 is in every first tile: never all masked */
        const float aa = exp2f(ma - na), ab = exp2f(mb - nb);
        ma = na; mb = nb;
        float sa = 0.f, sb = 0.f;
        uint32_t P[2][2];
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            const float p0 = exp2f(S[nt][0] - na), p1 = exp2f(S[nt][1] - na);
            const float p2 = exp2f(S[nt][2] - nb), p3 = exp2f(S[nt][3] - nb);
            sa += p0 + p1; sb += p2 + p3;
            P[nt][0] = atc_pk2(p0, p1); P[nt][1] = atc_pk2(p2, p3);
        }
        la = la * aa + sa; lb = lb * ab + sb;
        const uint32_t pa[4] = {P[0][0], P[0][1], P[1][0], P[1][1]};
#pragma unroll
        for (int i = 0; i < 32; i++) {
            O[i][0] *= aa; O[i][1] *= aa; O[i][2] *= ab; O[i][3] *= ab;
            uint32_t b[2];
            atc_ldsm2t(b, Ks + fr * ATC_LD + 256 * dh + 8 * i);
            atc_mma(O[i], pa, b);
        }
    }
    la += __shfl_xor_sync(0xffffffffu, la, 1); la += __shfl_xor_sync(0xffffffffu, la, 2);
    lb += __shfl_xor_sync(0xffffffffu, lb, 1); lb += __shfl_xor_sync(0xffffffffu, lb, 2);
#pragma unroll
    for (int half = 0; half < 2; half++) {
        const int h = half ? rb : ra;
        const float m = half ? mb : ma, sk = sinks[h] * LOG2E_, mf = fmaxf(m, sk);
        const float f = exp2f(m - mf), l = (half ? lb : la) * f + exp2f(sk - mf), inv = f / l;
        float* orow = o + ((size_t)t * NH + h) * HD + 256 * dh;
#pragma unroll
        for (int i = 0; i < 32; i++) {
            const int c = 8 * i + 2 * (lane & 3);
            *(float2*)(orow + c) = make_float2(O[i][2 * half] * inv, O[i][2 * half + 1] * inv);
        }
    }
}
/* the main card is sm_80 or newer: the P5 prompt defaults (window 7, 12-02: 8K read 143.7 -> 208.5 tok/s on the 3060,
   the greedy gate's splits all near-ties, verify 1266/1280) are on there: KINDI_DSV_ATT_TC 1, KINDI_DSV_LM 4,
   KINDI_SPLIT_COPIERS 2, KINDI_SPLIT_PMAX 0.85, KINDI_SPLIT_CARD 24; each variable set explicitly wins */
static int p5_sm80(void) {
    static int v = -1;
    if (v < 0) {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        v = major >= 8;
    }
    return v;
}
/* VRAM kept free after the layer-major buffers (long contexts, cuBLAS and the drafter allocate while serving) */
#define DSV_VRAM_KEEP_MB 150
#define SPLIT_PAIRS_MAX 24576       /* (token, slot) pairs of one split step: K = 8 groups of 4 x 1,024 tokens */
/* KINDI_SPLIT_PMAX's default: 0.85 on sm_80+, 0.75 there with KINDI_DSV_LM >= 6 (the card's pair buffers grow with the
   group: three chunks' pairs at 0.75 take 2.25 tmax NS rows against 1.7 at LM 4), else 2/3 */
static double split_pmax_frac(void) {
    const char* le = getenv("KINDI_DSV_LM");
    const double d = !p5_sm80() ? 2.0 / 3.0 : le && atoi(le) >= 6 ? 0.75 : 0.85;
    const double pf = getenv("KINDI_SPLIT_PMAX") ? atof(getenv("KINDI_SPLIT_PMAX")) : d;
    return pf > 0 && pf <= 1 ? pf : 2.0 / 3.0;
}
static int att_tc_on() {
    static int v = -1;
    if (v < 0) {
        v = getenv("KINDI_DSV_ATT_TC") ? atoi(getenv("KINDI_DSV_ATT_TC")) == 1 : p5_sm80();
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        if (major < 8) v = 0;
        if (v) cudaFuncSetAttribute(k_att_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, ATC_SMEM);
    }
    return v;
}

/* Attention of up to KINDI_ATT_WIDE tokens (default 8; 0 off) with more thread blocks. Every score, probability and output
   element is computed by the same operation sequence as k_att_scores8 / k_att_split_soft / k_att_split_out8 (the same
   bits); only the work per thread block is smaller. */
#define ACS1 32                   /* entries per thread block of the scores */
__global__ void __launch_bounds__(256) k_att_scores8w(const float* q, int qf16, const float* win, int W, const int* ctl,
        int ratio, const int* topk, const int* ntop, const float* ckv, float* S) {
    const int pos = ctl[0];
    const int h0 = blockIdx.y * 8, t = blockIdx.z, p = pos + t;
    const int n = attn_n(p, ratio, ntop, t), e0 = blockIdx.x * ACS1;
    if (e0 >= n) return;
    __shared__ float qs[8][HD];
    for (int i = threadIdx.x; i < 8 * HD; i += blockDim.x) {
        float v = q[((size_t)t * NH + h0) * HD + i];
        qs[i / HD][i % HD] = qf16 ? f16r(v) : v;
    }
    __syncthreads();
    const float scale = 1.f / sqrtf((float)HD);
    const int el = threadIdx.x >> 3, l = threadIdx.x & 7;      /* 32 entries x 8 lanes */
    const bool live = e0 + el < n;
    const KRow k = attn_ent(live ? e0 + el : e0, p, W, win, topk, t, ckv);
    float a[8];
#pragma unroll
    for (int h = 0; h < 8; h++) a[h] = 0.f;
#pragma unroll 4
    for (int d = 0; d < HD; d += 8) {
        const float kv = kat(k, d + l);
#pragma unroll
        for (int h = 0; h < 8; h++) a[h] = __fmaf_rn(qs[h][d + l], kv, a[h]);
    }
#pragma unroll
    for (int h = 0; h < 8; h++) {
        float v = red8l(a[h]);
        if (live && l == 0) S[((size_t)t * NH + h0 + h) * MAXE + e0 + el] = v * scale;
    }
}
/* the split softmax with a warp per (token, head, chunk): max and exps in parallel (each element's own operation),
   the sum in entry order by lane 0 */
__global__ void k_att_split_softw(float* S, const int* ctl, int ratio, const int* ntop, float* am, float* as) {
    const int pos = ctl[0];
    const int t = blockIdx.y, h = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31, p = pos + t;
    const int n = attn_n(p, ratio, ntop, t), nch = (n + ACS - 1) / ACS;
    if (c >= nch) return;
    float* sc = S + ((size_t)t * NH + h) * MAXE + c * ACS;
    const int ne = n - c * ACS < ACS ? n - c * ACS : ACS;
    float mx = -1e30f;
    for (int j = lane; j < ne; j += 32) mx = fmaxf(mx, sc[j]);
    mx = warp_max(mx);
    const int nv = ne & ~7;
    for (int j = lane; j < ne; j += 32) sc[j] = j < nv ? exp_poly(sc[j] - mx) : d_expf(sc[j] - mx);
    __syncwarp();
    if (lane == 0) {
        float sum = 0;
        for (int j = 0; j < ne; j++) sum += sc[j];
        size_t pi = ((size_t)t * NH + h) * ANCH + c;
        am[pi] = mx;
        as[pi] = sum;
    }
}
/* the split output with the dims over ATT_DS thread blocks: block (chunk, group of 8 heads, token * ATT_DS + part),
   HD / ATT_DS threads; per (head, dim) the fma chain over the chunk's entries in order */
#define ATT_DS 4
__global__ void __launch_bounds__(HD / ATT_DS) k_att_split_out8w(const float* S, const float* win, int W, const int* ctl,
        int ratio, const int* topk, const int* ntop, const float* ckv, float* ap) {
    const int pos = ctl[0];
    const int c = blockIdx.x, h0 = blockIdx.y * 8, t = blockIdx.z / ATT_DS, p = pos + t;
    const int d = (blockIdx.z % ATT_DS) * (HD / ATT_DS) + threadIdx.x;
    const int n = attn_n(p, ratio, ntop, t), e0 = c * ACS;
    if (e0 >= n) return;
    const int ne = n - e0 < ACS ? n - e0 : ACS;
    __shared__ float ps[8][ACS];
    __shared__ KRow kp[ACS];
    for (int i = threadIdx.x; i < 8 * ACS; i += blockDim.x)
        ps[i / ACS][i % ACS] = (i % ACS) < ne ? S[((size_t)t * NH + h0 + i / ACS) * MAXE + e0 + i % ACS] : 0.f;
    for (int e = threadIdx.x; e < ne; e += blockDim.x) kp[e] = attn_ent(e0 + e, p, W, win, topk, t, ckv);
    __syncthreads();
    float o[8];
#pragma unroll
    for (int h = 0; h < 8; h++) o[h] = 0.f;
    int e = 0;
    for (; e + 4 <= ne; e += 4) {
        const float k0 = kat(kp[e], d), k1 = kat(kp[e + 1], d), k2 = kat(kp[e + 2], d), k3 = kat(kp[e + 3], d);
#pragma unroll
        for (int h = 0; h < 8; h++) {
            o[h] = __fmaf_rn(ps[h][e], k0, o[h]);
            o[h] = __fmaf_rn(ps[h][e + 1], k1, o[h]);
            o[h] = __fmaf_rn(ps[h][e + 2], k2, o[h]);
            o[h] = __fmaf_rn(ps[h][e + 3], k3, o[h]);
        }
    }
    for (; e < ne; e++) {
        const float kv = kat(kp[e], d);
#pragma unroll
        for (int h = 0; h < 8; h++) o[h] = __fmaf_rn(ps[h][e], kv, o[h]);
    }
#pragma unroll
    for (int h = 0; h < 8; h++) ap[(((size_t)t * NH + h0 + h) * ANCH + c) * HD + d] = o[h];
}
static int att_wide(void) {
    static int v = -1;
    if (v < 0) v = getenv("KINDI_ATT_WIDE") ? atoi(getenv("KINDI_ATT_WIDE")) : 8;
    return v;
}

/* llama.cpp flash-attention numerics (flag 128): online softmax in entry order with the output accumulator rounded
   to fp16 after every rescale and every added entry. Step 1 (thread per (t, h)): running max; per entry the
   rescale factor ms and weight vs; S. Step 2 (thread per (t, h, d)): the accumulator. */
__global__ void k_att_fa_soft(float* S, float* MS, const int* ctl, int ratio, const int* ntop, const float* sinks, float* den) {
    const int pos = ctl[0];
    int t = blockIdx.y, h = blockIdx.x * blockDim.x + threadIdx.x, p = pos + t;
    if (h >= NH) return;
    int n = attn_n(p, ratio, ntop, t);
    float* sc = S + ((size_t)t * NH + h) * MAXE;
    float* ms = MS + ((size_t)t * NH + h) * MAXE;
    float mx = -INFINITY, s2 = 0.f;
    for (int e = 0; e < n; e++) {
        float s = sc[e], m = 1.f, v = 1.f;
        if (s > mx) { m = mx == -INFINITY ? 0.f : d_expf(mx - s); mx = s; }
        else v = d_expf(s - mx);
        ms[e] = m; sc[e] = v;
        s2 = s2 * m + v;
    }
    den[(size_t)t * NH + h] = s2 + d_expf(sinks[h] - mx);
}
__global__ void k_att_fa_out(const float* S, const float* MS, const float* den, const float* win, int W, const int* ctl,
                             int ratio, const int* topk, const int* ntop, const float* ckv, float* o) {
    const int pos = ctl[0];
    int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x, p = pos + t;
    int n = attn_n(p, ratio, ntop, t);
    const float* vs = S + ((size_t)t * NH + h) * MAXE;
    const float* ms = MS + ((size_t)t * NH + h) * MAXE;
    float acc = 0.f;
    for (int e = 0; e < n; e++) {
        if (ms[e] != 1.f) acc = f16r(acc * ms[e]);
        acc = f16r(acc + vs[e] * kat(attn_ent(e, p, W, win, topk, t, ckv), d));
    }
    o[((size_t)t * NH + h) * HD + d] = acc / den[(size_t)t * NH + h];
}

/* attention output: remove the query rotation (per head, inverse RoPE) — done with k_rope inverse=1 — then FP8
   rounding per group of 8 heads (32-blocks are inside a group, so per row of NH * HD is the same) */

/* the expert inputs of layer l are on the host: write (token sequence * 64 + l) to the host-mapped flag (after the
   copies in stream order); the host spins on it. Works inside CUDA graphs (an event inside a graph does not). */
__global__ void k_signal(volatile int* flag, const int* ctl, int l) {
    __threadfence_system();
    *flag = ctl[1 + NL] * 64 + l;
    __threadfence_system();
}

/* the expert inputs of a small forward straight into the mapped host buffers */
__global__ void k_pack_out(const float* x, const int* sel, const float* wsel, int T, float* hx, int* hsel, float* hwsel) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * D; i += gridDim.x * blockDim.x) hx[i] = x[i];
    if (blockIdx.x == 0 && threadIdx.x < T * NS) { hsel[threadIdx.x] = sel[threadIdx.x]; hwsel[threadIdx.x] = wsel[threadIdx.x]; }
}

/* ---------------------------------------------------------------- router and shared expert */
/* block per token (NE threads): sqrt(softplus) scores, biased top-6 (ties: the lowest expert) by six block argmax
   rounds, weights normalized x 1.5 (thread 0, in selection order) */
__global__ void k_route(const float* glog, const float* bias, int T, int* sel, float* wsel) {
    int t = blockIdx.x, e = threadIdx.x;
    __shared__ float bv[NE / 32];
    __shared__ int bi[NE / 32];
    __shared__ float ssel[NS];
    __shared__ int isel[NS];
    float v = glog[(size_t)t * NE + e];
    float sp = v > 20.f ? v : d_log1pf(d_expf(v));
    float se = sqrtf(sp), be = se + bias[e];
    bool used = false;
    for (int k = 0; k < NS; k++) {
        float mv = used ? -INFINITY : be; int mi = used ? 0x7fffffff : e;
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, mv, o); int oi = __shfl_xor_sync(0xffffffffu, mi, o);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if ((e & 31) == 0) { bv[e >> 5] = mv; bi[e >> 5] = mi; }
        __syncthreads();
        if (e == 0) {
            float m2 = bv[0]; int i2 = bi[0];
            for (int w = 1; w < NE / 32; w++) if (bv[w] > m2 || (bv[w] == m2 && bi[w] < i2)) { m2 = bv[w]; i2 = bi[w]; }
            isel[k] = i2;
        }
        __syncthreads();
        if (isel[k] == e) { used = true; ssel[k] = se; }
        __syncthreads();
    }
    if (e == 0) {
        int* sl = sel + t * NS;
        float* w = wsel + t * NS;
        float sum = 0;
        for (int k = 0; k < NS; k++) { sl[k] = isel[k]; w[k] = ssel[k]; sum += w[k]; }
        for (int k = 0; k < NS; k++) w[k] = w[k] / (sum + 1e-20f) * 1.5f;
    }
}

/* shared expert SwiGLU with the clamp, in place in sg */
__global__ void k_swiglu(float* sg, const float* su, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float gt = fminf(sg[i], 10.f), up = fminf(fmaxf(su[i], -10.f), 10.f);
        sg[i] = gt / (1.f + d_expf(-gt)) * up;
    }
}


/* ---------------------------------------------------------------- hot experts in VRAM (G4) */
/* A static set of routed experts lives on the card in MXFP4 (the GGUF codes and E8M0 scales, re-laid out in groups
   of 16 rows: codes [group][block][16 rows][16 bytes], scales [group][block][16 rows]). For single tokens and
   speculation batches the card computes the slots whose expert is cached, the host computes the others
   (moe_forward_parts) and sends their row values; one kernel then adds w * value over each token's slots in order.
   The cached slots use moe_cpu.c's arithmetic per lane (codes -> doubled int8 weights, 8 int32 lanes of 4 products
   per block, fma with scale/2 * activation scale, hsum8), so the result does not depend on which experts are cached
   (up to expf in the SwiGLU, double-rounded here). */
#define MAXHOT 1024
typedef struct { const uint8_t *gq, *gs, *uq, *us, *dq, *ds; } DHot;
__constant__ float c_e8m0_half[256];
__constant__ int8_t c_fp4x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

/* 4 FP4 codes of lane l (weights 4l .. 4l+3 of the block) -> 4 doubled int8 weights packed in an int */
__device__ __forceinline__ int fp4_lane(const uint8_t* codes, int l) {
    uint32_t v = *(const uint32_t*)(codes + (l & 3) * 4);
    if (l >= 4) v >>= 4;
    int r = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) r |= ((int)(uint8_t)c_fp4x2[(v >> (8 * i)) & 15]) << (8 * i);
    return r;
}

/* which: 0 gate, 1 up (input x [T][K], output gu[t][s][0 .. F) or [F .. 2F)), 2 down (input hq [t][s][F], output
   vg[t][s][K]). Grid (row groups, NS, T); a block returns at once when the slot's expert is not cached. */
__global__ void __launch_bounds__(128) k_hot_mx(int which, const int* hotmap, const int* sel, const DHot* hot,
        const int8_t* xq, const float* xd, const int8_t* hq, const float* hd, float* gu, float* vg) {
    const int s = blockIdx.y, t = blockIdx.z;
    const int hi = hotmap[sel[t * NS + s]];
    if (hi < 0) return;
    const int rows = which == 2 ? D : FF, cols = which == 2 ? FF : D, nb = cols / QK;
    const uint8_t* W = which == 0 ? hot[hi].gq : which == 1 ? hot[hi].uq : hot[hi].dq;
    const uint8_t* S = which == 0 ? hot[hi].gs : which == 1 ? hot[hi].us : hot[hi].ds;
    const int8_t* X = which == 2 ? hq + ((size_t)t * NS + s) * FF : xq + (size_t)t * D;
    const float* XD = which == 2 ? hd + ((size_t)t * NS + s) * (FF / QK) : xd + (size_t)t * (D / QK);
    const int g = blockIdx.x, rr = threadIdx.x >> 3, l = threadIdx.x & 7, row = g * 16 + rr;
    const uint8_t* w = W + ((size_t)g * nb * 16 + rr) * 16;
    const uint8_t* sc = S + (size_t)g * nb * 16 + rr;
    float acc = 0.f;
    for (int b = 0; b < nb; b++) {
        const int wv = fp4_lane(w + (size_t)b * 16 * 16, l);
        const int xv = *(const int*)(X + (size_t)b * QK + l * 4);
        const float sa = c_e8m0_half[sc[(size_t)b * 16]] * XD[b];
        acc = __fmaf_rn((float)__dp4a(wv, xv, 0), sa, acc);
    }
    acc = red8l(acc);
    if (l == 0 && row < rows) {
        if (which == 2) vg[((size_t)t * NS + s) * D + row] = acc;
        else gu[((size_t)t * NS + s) * 2 * FF + which * FF + row] = acc;
    }
}
/* h = silu(min(gate, 10)) * clamp(up, -10, 10), quantized (Q8, the llama.cpp rounding), for cached slots */
__global__ void k_hot_act(const int* hotmap, const int* sel, const float* gu, int8_t* hq, float* hd) {
    const int s = blockIdx.x, t = blockIdx.y;
    if (hotmap[sel[t * NS + s]] < 0) return;
    const float* g = gu + ((size_t)t * NS + s) * 2 * FF;
    int8_t* q = hq + ((size_t)t * NS + s) * FF;
    float* d = hd + ((size_t)t * NS + s) * (FF / QK);
    const int lane = threadIdx.x & 31;
    for (int b = (threadIdx.x >> 5) * 32; b < FF; b += (blockDim.x >> 5) * 32) {
        float gt = g[b + lane], up = g[FF + b + lane];
        if (gt > 10.f) gt = 10.f;
        if (up > 10.f) up = 10.f;
        if (up < -10.f) up = -10.f;
        float v = gt / (1.f + d_expf(-gt)) * up;
        float am = warp_max(fabsf(v));
        float id = am != 0.f ? 127.f / am : 0.f;
        int i = __float2int_rn(v * id);
        q[b + lane] = (int8_t)(i > 127 ? 127 : (i < -128 ? -128 : i));
        if (lane == 0) d[b / QK] = f16r(am / 127.f);
    }
}
/* mo[t][d] = sum over slots in order of w * value (cached slots from vg, the others from the host's vc) */
__global__ void k_moe_combine(const int* hotmap, const int* sel, const float* wsel, const float* vg, const float* vc,
                              float* mo) {
    const int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.f;
    for (int s = 0; s < NS; s++) {
        const size_t ix = ((size_t)t * NS + s) * D + d;
        const float v = wsel[t * NS + s] * (hotmap[sel[t * NS + s]] >= 0 ? vg[ix] : vc[ix]);
        acc = acc + v;
    }
    mo[(size_t)t * D + d] = acc;
}


/* ---------------------------------------------------------------- prompt chunks: experts split CPU / GPU (G7) */
/* For a prompt chunk (T > HOTT) the card computes the routed experts that carry the most pairs: the cached hot
   experts, and up to KINDI_SPLIT_STREAM others streamed over PCIe (raw GGUF bytes into a ring of VRAM slots,
   re-laid out on the card), while the host computes the remaining pairs. Each pair's row values come back to the
   host, which adds them in slot order (moe_combine). The card's per-expert GEMM sums each block in one int32 (tensor
   cores), not the CPU's 8 lanes, so a prompt chunk can differ from single steps in the last bits (as the dense GEMM). */
#define SPLIT_SLOTS 6             /* VRAM ring of streamed experts */

/* one GGUF MXFP4 matrix (rows x cols, 17-byte blocks) into the 16-row layout of the hot experts */
__global__ void k_relayout_mx(const uint8_t* raw, int rows, int cols, uint8_t* oq, uint8_t* os) {
    const int nb = cols / QK;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (size_t)rows * nb; i += (size_t)gridDim.x * blockDim.x) {
        const size_t r = i / nb, b = i % nb;
        const uint8_t* B = raw + i * 17;
        const size_t gi = ((r / 16) * nb + b) * 16 + r % 16;
        os[gi] = B[0];
        uint32_t w[4];
#pragma unroll
        for (int q = 0; q < 4; q++)
            w[q] = (uint32_t)B[1 + 4 * q] | ((uint32_t)B[2 + 4 * q] << 8) | ((uint32_t)B[3 + 4 * q] << 16) | ((uint32_t)B[4 + 4 * q] << 24);
        *(uint4*)(oq + gi * 16) = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

/* A streamed expert has three equal-size matrices. The grid keeps each matrix's
   block stride constant so the row/column split needs no runtime division. */
__global__ void k_relayout_mx_expert(const uint8_t* raw, uint8_t* oq, uint8_t* os) {
    constexpr int matrix_blocks = FF * (D / QK);
    const int matrix = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = matrix == 2 ? i / (FF / QK) : i / (D / QK);
    const int block = matrix == 2 ? i % (FF / QK) : i % (D / QK);
    const int blocks_per_row = matrix == 2 ? FF / QK : D / QK;
    const int output = matrix * matrix_blocks + ((row / 16) * blocks_per_row + block) * 16 + row % 16;
    const int input = 17 * (matrix * matrix_blocks + i);
    const int code = input + 1;
    const int shift = (code & 3) * 8;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(raw + (code & ~3));
    uint4 packed = make_uint4(words[0], words[1], words[2], words[3]);
    if (shift) {
        packed.x = __funnelshift_r(packed.x, packed.y, shift);
        packed.y = __funnelshift_r(packed.y, packed.z, shift);
        packed.z = __funnelshift_r(packed.z, packed.w, shift);
        packed.w = __funnelshift_r(packed.w, words[4], shift);
    }
    os[output] = raw[input];
    reinterpret_cast<uint4*>(oq)[output] = packed;
}

static void relayout_streamed_expert(cudaStream_t stream, const uint8_t* raw, uint8_t* oq, uint8_t* os) {
    constexpr int matrix_blocks = FF * (D / QK);
    constexpr int threads = 256;
    static_assert(matrix_blocks % threads == 0, "the layout grid covers whole thread blocks");
    static const bool fused = [] {
        const char* setting = getenv("KINDI_DSV_FUSED_EXPERT_LAYOUT");
        const bool enabled = setting ? !strcmp(setting, "1") : p5_sm80();
        if (enabled) fprintf(stderr, "dsv41_gpu: fused streamed expert relayout\n");
        return enabled;
    }();
    if (fused) {
        k_relayout_mx_expert<<<dim3(matrix_blocks / threads, 3), threads, 0, stream>>>(raw, oq, os);
        return;
    }
    k_relayout_mx<<<matrix_blocks / threads, threads, 0, stream>>>(raw, FF, D, oq, os);
    k_relayout_mx<<<matrix_blocks / threads, threads, 0, stream>>>(
        raw + matrix_blocks * 17, FF, D, oq + matrix_blocks * 16, os + matrix_blocks);
    k_relayout_mx<<<matrix_blocks / threads, threads, 0, stream>>>(
        raw + matrix_blocks * 34, D, FF, oq + matrix_blocks * 32, os + matrix_blocks * 2);
}

#include "dsv41_mx_mma.cuh"           /* fp4_word, k_mx_mma, k_mx_mma2 */

/* one expert matrix's pairs: k_mx_mma2 (staged inputs, permute decode; the same bits), KINDI_DSV_MX2=0: k_mx_mma */
static int mx2_on = -1;
static void mx_gemm(cudaStream_t s, const uint8_t* W, const uint8_t* S, int rows, int cols, const int8_t* X,
                    const float* XD, int xs, const int* xrow, int np, float* Y, int ys, int ycol) {
    if (mx2_on < 0) mx2_on = !getenv("KINDI_DSV_MX2") || atoi(getenv("KINDI_DSV_MX2")) != 0;
    if (mx2_on) k_mx_mma2<<<dim3((rows + MX2_R - 1) / MX2_R, (np + MX2_P - 1) / MX2_P), MX2_THREADS, 0, s>>>(W, S, rows, cols, X, XD, xs, xrow, np, Y, ys, ycol);
    else k_mx_mma<<<dim3((rows / 16 + 3) / 4, (np + MMA_TOK - 1) / MMA_TOK), 128, 0, s>>>(W, S, rows, cols, X, XD, xs, xrow, np, Y, ys, ycol);
}

/* SwiGLU (clamp 10) and Q8 quantization of np pairs: gu [p][2F] -> hq [p][F], hd */
__global__ void k_act_pairs(const float* gu, int np, int8_t* hq, float* hd) {
    const int p = blockIdx.x;
    if (p >= np) return;
    const float* g = gu + (size_t)p * 2 * FF;
    const int lane = threadIdx.x & 31;
    for (int b = (threadIdx.x >> 5) * 32; b < FF; b += (blockDim.x >> 5) * 32) {
        float gt = g[b + lane], up = g[FF + b + lane];
        if (gt > 10.f) gt = 10.f;
        if (up > 10.f) up = 10.f;
        if (up < -10.f) up = -10.f;
        float v = gt / (1.f + d_expf(-gt)) * up;
        float am = warp_max(fabsf(v));
        float id = am != 0.f ? 127.f / am : 0.f;
        int i = __float2int_rn(v * id);
        hq[(size_t)p * FF + b + lane] = (int8_t)(i > 127 ? 127 : (i < -128 ? -128 : i));
        if (lane == 0) hd[(size_t)p * (FF / QK) + b / QK] = f16r(am / 127.f);
    }
}

/* mean over the 4 copies of h (the attention input) for layer j = l - 37: mainh[t][j][d] */
__global__ void k_hmean(const float* h, float* mainh, int j) {
    int t = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    const float* ht = h + (size_t)t * HC * D;
    mainh[((size_t)t * 3 + j) * D + d] = ((ht[d] + ht[D + d]) + (ht[2 * D + d] + ht[3 * D + d])) * 0.25f;
}

/* ---------------------------------------------------------------- the model on the card */
typedef struct {
    int ratio, kv_src, idx_src, ks, is, eng;    /* ks / is: the kv source and index source layers */
    int m_qa, m_qb, m_kv, m_oa, m_ob, m_shg, m_shu, m_shd, m_gate, m_ckv, m_cg, m_ik, m_iqb, m_ip, m_ekv;  /* -1 none */
    const float *hc_attn_fn, *hc_ffn_fn;        /* host F32 [MIX][HC * D] */
    const float *sinks, *kv_norm, *q_norm, *attn_norm, *ffn_norm, *bias, *hc_attn_base, *hc_attn_scale, *hc_ffn_base,
        *hc_ffn_scale, *cmp_norm, *idx_k_norm, *eng_gate;   /* host vectors (eng_gate [HC][D]) */
} DgLayerDesc;

typedef struct {
    DgLayerDesc h;
    float *hc_attn_fn, *hc_ffn_fn, *sinks, *kv_norm, *q_norm, *attn_norm, *ffn_norm, *bias, *hc_attn_base,
        *hc_attn_scale, *hc_ffn_base, *hc_ffn_scale, *cmp_norm, *idx_k_norm, *eng_gate;
    float* win;                                 /* [W][HD] */
    float *ckv, *ik, *cst_kv, *cst_sc;          /* kv sources */
    int *topk, *ntop;                           /* index sources: [tmax][ITOPK], [tmax] */
} DLayer;

typedef int (*dg_moe_fn)(int l, int T, const float* x, const int* sel, const float* wsel, float* mo);
typedef int (*dg_parts_fn)(int l, int T, const float* x, const int* sel, const uint8_t* skip, float* parts);
#define HOTT 8                    /* the hot-expert path serves forwards of up to HOTT tokens (decode, verify) */
typedef int (*dg_combine_fn)(int T, const float* wsel, const float* parts, float* out);
typedef int (*dg_combine_alt_fn)(int T, const float* wsel, const float* parts, const int* row, const float* alt, float* out);

static struct {
    int cap, tmax, W, m_out, cands, scs;
    DLayer L[NL];
    float* out_norm;
    /* scratch [tmax][...] */
    float *h, *x, *part, *rinv, *pre, *apre, *post, *comb, *qa, *q, *kvw, *ck, *cg, *iq, *iw, *o, *oa, *ao, *glog, *sg,
        *su, *mo, *fo, *ekv, *lat, *latk, *sc, *bs, *S, *MS, *den, *ap, *am, *as;
    int* blk;                     /* [att_ta][cands]: k_topk's block list (CAND_SRC layer) */
    int8_t *xq, *qaq, *oq, *oaq, *suq, *latq, *lq;
    float *xd, *qad, *od, *oad, *sud, *latd, *ld;
    int *sel, *latg;
    float* wsel;
    uint8_t* cand;
    /* per-forward inputs (one upload) */
    uint8_t* din; uint8_t* hin; size_t incap;
    /* host side of the expert round trip (pinned) */
    float *hx, *hmo, *hwsel; int* hsel;
    float *hlog, *lg;
    int* ctl;                     /* device: [0] = pos of the forward, [1 + l] = latents of layer l (upload) */
    int* ctlb;                    /* device: ctl with [0] moved to a query block's first position (tiled attention) */
    int att_ta;                   /* query tokens the attention scratch holds (KINDI_DSV_ATT_TILE, or tmax) */
    int ckv4;                     /* the compressed KV in FP4 codes (KINDI_DSV_CKV4) */
    int graphing;                 /* 1 while a decode graph is captured: grids at their maxima */
    cudaGraphExec_t seg[NL + 1];  /* decode (T = 1) graphs: [embed + A0], [B(l-1) + A(l)], [B(39) + head] */
    int seg_flags, seg_ok;
    cudaEvent_t ev;
    volatile int *hflag; int* dflag;   /* host-mapped completion flag (k_signal) */
    float *dhx, *dhmo, *dhwsel, *dhparts; int* dhsel;   /* device views of the mapped hand-off buffers */
    int prof;                     /* KINDI_DSV_PROF=1: phase times of single-token forwards (no graphs) */
    cudaEvent_t pev[NL][12];
    double pt[12], hwait, hmoe; long pn;
    int seq;
    int cur_t;
    float* mainh;                 /* [tmax][3][D]: mean of the stream copies at the attention input of layers 37-39 */
    float* ekv_e[2];              /* [HOTT][(HC + 1) * D]: engram slot e's projection, made early (see layer_a) */
    int eng_l[2];                 /* the layer of engram slot e (-1 none) */
    cudaStream_t sb;              /* side stream of the independent branches (KINDI_DSV_BRANCH) */
    cudaEvent_t evf[4], evj[4];
    double* wsum;                 /* [tmax][32] warp sums of k_rms_part */
    /* hot experts */
    int nhot, hotmap_h[NL][NE];
    int* hotmap_d;                /* [NL][NE] */
    DHot* hot_d; DHot hot_h[MAXHOT];
    float *gu, *vg, *vc, *hparts; int8_t* hq; float* hd; uint8_t* hskip;
    dg_parts_fn parts;
    size_t hot_bytes;
    long hhit, hslot;             /* cached slots / all slots served by the hot path */
    /* prompt-chunk expert split (G7) */
    int split, nstream, pmax, d2h_early;
    int pf_hold;                  /* pipelined chunk pair: the first chunk keeps the prefetch set (the second follows) */
    const uint8_t *src_g[NL], *src_u[NL], *src_d[NL];   /* host GGUF expert tensors (page cache) */
    uint8_t *raw_d[2 * 3], *raw_h[2 * 3];                 /* PCIe staging: pinned host, device (2 per copy thread) */
    int ncopy;                                            /* copy threads (KINDI_SPLIT_COPIERS: 1, 2 or 3) */
    int pmax_alloc;                                       /* the pair buffers' size (>= pmax: a layer-major group's) */
    cudaStream_t st2x[3];                                 /* their streams (0: st2) */
    uint8_t *slot_q[SPLIT_SLOTS], *slot_s[SPLIT_SLOTS];  /* re-laid streamed experts: gate, up, down back to back */
    cudaEvent_t raw_ev[2 * 3];
    cudaStream_t st2;
    int* xrow_d; int* xrow_h; int* ident_d;
    float *gup, *vp, *hpart_big, *vp_h; int8_t* hqp; float* hdp;
    dg_combine_fn combine;
    dg_combine_alt_fn combine_alt;
    double sp_cpu, sp_gpu, sp_wait; long sp_n, sp_gpairs, sp_pairs, sp_prefetched, sp_streamed, sp_reused;
} G;

static float* dvec(const float* h, size_t n) {
    float* d = NULL;
    if (!h) return NULL;
    if (cudaMalloc(&d, n * 4) != cudaSuccess) return NULL;
    cudaMemcpy(d, h, n * 4, cudaMemcpyHostToDevice);
    vram_used += n * 4;
    return d;
}
static void* dz(size_t n) {
    void* d = NULL;
    if (cudaMalloc(&d, n ? n : 4) != cudaSuccess) { fprintf(stderr, "dsv41_gpu: out of VRAM (%zu bytes)\n", n); return NULL; }
    cudaMemset(d, 0, n ? n : 4);
    vram_used += n;
    return d;
}

/* internal GEMV on device buffers (the same kernels as dg_gemv) */
static void gemv_d(int mat, const int8_t* xq, const float* xd, const float* xf, int xs, int seg_rows, int seg_cols,
                   int T, float* y, int ys) {
    const GMat* m = &GM[mat];
    int grid = (m->rows + 15) / 16;
    if (m->type == 8) q8_launch(m, xq, xd, xs, seg_rows, seg_cols, T, y, ys);
    else if (T > GEMM_MIN_T && (!getenv("KINDI_DSV_GEMM") || atoi(getenv("KINDI_DSV_GEMM")) != 0)) k_f32_gemm<<<dim3((m->rows + 63) / 64, (T + 63) / 64), 256, 0, st>>>(m->f, m->rows, m->cols, xf, xs, T, y, ys);
    else if (T >= 2 && T <= 8 && env_on("KINDI_DSV_F32T"))
        k_f32t<<<(m->rows + 3) / 4, dim3(32, T), 0, st>>>(m->f, m->rows, m->cols, xf, xs, y, ys);
    else { if (T == 1) k_f32<1><<<grid, 128, 0, st>>>(m->f, m->rows, m->cols, xf, xs, T, y, ys); else if (T > TTN) k_f32<8><<<grid, 128, 0, st>>>(m->f, m->rows, m->cols, xf, xs, T, y, ys); else k_f32<TTN><<<grid, 128, 0, st>>>(m->f, m->rows, m->cols, xf, xs, T, y, ys); }
}

static const char* PNAME[11] = {"engram", "hc_attn", "q/kv proj", "compress+index", "attention", "o proj",
                                 "hc_ffn", "router+gate", "shared exp", "expert hand-off", "end (add+post)"};
#define PMARK(l, k) do { if (G.prof && G.cur_t == 1 && !G.graphing) cudaEventRecord(G.pev[l][k], st); } while (0)

/* same-input small matrices: one launch (decode); prompt chunks go one by one through the GEMM */
static void gemv_multi(const int* mats, float* const* ys_ptr, const int* ys, int n, const int8_t* xq, const float* xd,
                       int xs, int T) {
    static int multi = -1;
    if (multi < 0) multi = getenv("KINDI_DSV_MULTI") && atoi(getenv("KINDI_DSV_MULTI")) != 0;   /* off: slower than separate launches */
    if (T > GEMM_MIN_T || n == 1 || !multi) {
        for (int i = 0; i < n; i++) gemv_d(mats[i], xq, xd, NULL, xs, 0, 0, T, ys_ptr[i], ys[i]);
        return;
    }
    QMulti M;
    M.n = n; M.first[0] = 0;
    for (int i = 0; i < n; i++) {
        const GMat* m = &GM[mats[i]];
        M.W[i] = m->q; M.S[i] = m->s; M.rows[i] = m->rows; M.Y[i] = ys_ptr[i]; M.ys[i] = ys[i];
        M.first[i + 1] = M.first[i] + (m->rows + 15) / 16;
    }
    { if (T == 1) k_q8_multi<1><<<M.first[n], 128, GM[mats[0]].cols + GM[mats[0]].cols / QK * 4, st>>>(M, GM[mats[0]].cols, xq, xd, xs, T); else k_q8_multi<TTN><<<M.first[n], 128, TTN * (GM[mats[0]].cols + GM[mats[0]].cols / QK * 4), st>>>(M, GM[mats[0]].cols, xq, xd, xs, T); }
}

static inline int ew_grid(size_t n) { size_t g = (n + 255) / 256; return (int)(g > 4096 ? 4096 : g); }

extern "C" {

/* KINDI_DSV_ATT_TILE: see att_core */
static int att_tile(void) {
    static int v = -1;
    if (v < 0) v = getenv("KINDI_DSV_ATT_TILE") ? atoi(getenv("KINDI_DSV_ATT_TILE")) : 128;
    return v;
}
int dg_model_init(int cap, int tmax, int m_out, const float* out_norm, const DgLayerDesc* desc) {
    /* the verify-batch GEMV may need more than 48 KB of shared memory (set before any graph capture) */
    CK(cudaFuncSetAttribute(k_q8ws<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
    CK(cudaFuncSetAttribute(k_q8ws<TTN>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
    G.cap = cap; G.tmax = tmax; G.W = WIN + tmax; G.m_out = m_out;
    G.ckv4 = getenv("KINDI_DSV_CKV4") && atoi(getenv("KINDI_DSV_CKV4")) != 0;
    CK(cudaMemcpyToSymbol(g_ckv4, &G.ckv4, sizeof(int)));
    G.cands = cap / CBLK + 1; G.scs = cap + 8;
    G.out_norm = dvec(out_norm, D);
    for (int l = 0; l < NL; l++) {
        DLayer* L = &G.L[l];
        L->h = desc[l];
        const DgLayerDesc* d = &desc[l];
        L->hc_attn_fn = dvec(d->hc_attn_fn, (size_t)MIX * HC * D); L->hc_ffn_fn = dvec(d->hc_ffn_fn, (size_t)MIX * HC * D);
        L->sinks = dvec(d->sinks, NH); L->kv_norm = dvec(d->kv_norm, HD); L->q_norm = dvec(d->q_norm, QR);
        L->attn_norm = dvec(d->attn_norm, D); L->ffn_norm = dvec(d->ffn_norm, D); L->bias = dvec(d->bias, NE);
        L->hc_attn_base = dvec(d->hc_attn_base, MIX); L->hc_attn_scale = dvec(d->hc_attn_scale, 3);
        L->hc_ffn_base = dvec(d->hc_ffn_base, MIX); L->hc_ffn_scale = dvec(d->hc_ffn_scale, 3);
        L->cmp_norm = dvec(d->cmp_norm, HD); L->idx_k_norm = dvec(d->idx_k_norm, IHD);
        L->eng_gate = dvec(d->eng_gate, (size_t)HC * D);
        L->win = (float*)dz((size_t)G.W * HD * 4);
        if (d->kv_src) {
            size_t ng = (size_t)cap / d->ratio + 1;
            L->ckv = (float*)dz(ng * (G.ckv4 ? CKV4_ROW : HD * 4)); L->ik = (float*)dz(ng * IHD * 4);
            L->cst_kv = (float*)dz(CRING * HD * 4); L->cst_sc = (float*)dz(CRING * HD * 4);
        }
        if (d->idx_src) { L->topk = (int*)dz((size_t)tmax * ITOPK * 4); L->ntop = (int*)dz((size_t)tmax * 4); }
        if (!L->win) return -1;
    }
    size_t T = tmax;
    G.h = (float*)dz(T * HC * D * 4); G.x = (float*)dz(T * D * 4); G.part = (float*)dz(T * HKC * MIX * 4);
    G.rinv = (float*)dz(T * RPARTS * 8);
    G.pre = (float*)dz(T * HC * 4); G.apre = (float*)dz(T * HC * 4); G.post = (float*)dz(T * HC * 4);
    G.comb = (float*)dz(T * 16 * 4);
    G.qa = (float*)dz(T * QR * 4); G.q = (float*)dz(T * NH * HD * 4); G.kvw = (float*)dz(T * HD * 4);
    G.ck = (float*)dz(T * HD * 4); G.cg = (float*)dz(T * HD * 4); G.iq = (float*)dz(T * IH * IHD * 4);
    G.iw = (float*)dz(T * IH * 4); G.o = (float*)dz(T * NH * HD * 4); G.oa = (float*)dz(T * OG * OR * 4);
    G.ao = (float*)dz(T * D * 4); G.glog = (float*)dz(T * NE * 4); G.sg = (float*)dz(T * FF * 4);
    G.su = (float*)dz(T * FF * 4); G.mo = (float*)dz(T * D * 4); G.fo = (float*)dz(T * D * 4);
    G.ekv = (float*)dz(T * (HC + 1) * D * 4);
    CK(cudaStreamCreateWithFlags(&G.sb, cudaStreamNonBlocking));
    for (int i = 0; i < 4; i++) {
        CK(cudaEventCreateWithFlags(&G.evf[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&G.evj[i], cudaEventDisableTiming));
    }
    G.wsum = (double*)dz((size_t)tmax * 32 * 8);
    G.eng_l[0] = G.eng_l[1] = -1;
    for (int l = 0; l < NL; l++) if (desc[l].eng >= 0 && desc[l].eng < 2) G.eng_l[desc[l].eng] = l;
    for (int e = 0; e < 2; e++) G.ekv_e[e] = (float*)dz((size_t)HOTT * (HC + 1) * D * 4);
    G.lat = (float*)dz(T * HD * 4); G.latk = (float*)dz(T * IHD * 4);
    {   /* the attention scratch for att_ta query tokens: a prompt chunk's attention runs in blocks of that many */
        const int tile = att_tile();
        G.att_ta = tile > 0 && (size_t)tile < T ? tile : (int)T;
        const size_t TA = G.att_ta;
        G.sc = (float*)dz(TA * G.scs * 4); G.bs = (float*)dz(TA * G.cands * 4);
        /* G.S, G.MS, G.den, G.ap, G.am, G.as (about 110 MB at 128 tokens) feed only the score/softmax paths: allocated
           by att_scratch_ensure the first time a forward needs them (flag 128, KINDI_DSV_ATT_TC=0 or ATT_SKIPSC=0) */
        G.S = G.MS = G.den = G.ap = G.am = G.as = NULL;
        G.blk = (int*)dz(TA * G.cands * 4);
        G.ctlb = (int*)dz(256 * 4);
    }
    G.xq = (int8_t*)dz(T * D); G.xd = (float*)dz(T * D / QK * 4);
    G.qaq = (int8_t*)dz(T * QR); G.qad = (float*)dz(T * QR / QK * 4);
    G.oq = (int8_t*)dz(T * NH * HD); G.od = (float*)dz(T * NH * HD / QK * 4);
    G.oaq = (int8_t*)dz(T * OG * OR); G.oad = (float*)dz(T * OG * OR / QK * 4);
    G.suq = (int8_t*)dz(T * FF); G.sud = (float*)dz(T * FF / QK * 4);
    G.latq = (int8_t*)dz(T * HD); G.latd = (float*)dz(T * HD / QK * 4);
    G.lq = (int8_t*)dz(T * D); G.ld = (float*)dz(T * D / QK * 4);
    G.sel = (int*)dz(T * NS * 4); G.wsel = (float*)dz(T * NS * 4); G.latg = (int*)dz(T * 4 * NL);
    G.cand = (uint8_t*)dz(T * G.cands);
    G.lg = (float*)dz((size_t)8 * VOCAB * 4);
    G.mainh = (float*)dz(T * 3 * D * 4);
    /* inputs of one forward: cs [T][2 RD], emb [T][D], engram q8 [2][T][6144] + scales, latents cs/g per layer */
    /* the upload layout of dg_forward / pc_upload for tmax tokens (it was sized at 5 bytes per engram value, 92.8 KB per
       token for 45.2 KB used: 48 MB per context at 1,024 tokens); the drafter's upload (DS_BLOCK tokens) fits too */
    {
        const size_t neq = (size_t)2 * T * ENG_COLS * ENG_HD, ab = ~(size_t)255;
        const size_t lay = (size_t)T * 2 * RD * 4 + (size_t)T * D * 4 + ((neq + 255) & ab) + ((neq / QK * 4 + 255) & ab) +
                           (size_t)NL * T * RD * 4 + (((size_t)NL * T * 4 + 255) & ab) + 256;
        const size_t ds = (size_t)8 * (D + RD) * 4;
        G.incap = (lay > ds ? lay : ds) + 4096;
    }
    G.din = (uint8_t*)dz(G.incap);
    CK(cudaMallocHost(&G.hin, G.incap));
    /* the expert hand-off buffers are host memory mapped into the card: for single tokens and speculation batches
       the kernels write the expert inputs and read the host's results there directly (no copies to launch) */
    CK(cudaHostAlloc((void**)&G.hx, T * D * 4, cudaHostAllocMapped)); CK(cudaHostAlloc((void**)&G.hmo, T * D * 4, cudaHostAllocMapped));
    CK(cudaHostAlloc((void**)&G.hsel, T * NS * 4, cudaHostAllocMapped)); CK(cudaHostAlloc((void**)&G.hwsel, T * NS * 4, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&G.dhx, G.hx, 0)); CK(cudaHostGetDevicePointer((void**)&G.dhmo, G.hmo, 0));
    CK(cudaHostGetDevicePointer((void**)&G.dhsel, G.hsel, 0)); CK(cudaHostGetDevicePointer((void**)&G.dhwsel, G.hwsel, 0));
    CK(cudaMallocHost(&G.hlog, (size_t)8 * VOCAB * 4));
    CK(cudaEventCreateWithFlags(&G.ev, cudaEventDisableTiming));
    G.prof = getenv("KINDI_DSV_PROF") && atoi(getenv("KINDI_DSV_PROF"));
    if (G.prof)
        for (int l = 0; l < NL; l++)
            for (int k = 0; k < 12; k++) CK(cudaEventCreate(&G.pev[l][k]));
    CK(cudaHostAlloc((void**)&G.hflag, 64, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&G.dflag, (void*)G.hflag, 0));
    *G.hflag = -1;
    if (!G.h || !G.cand || !G.din || !G.lg) return -1;
    G.split = getenv("KINDI_SPLIT") && atoi(getenv("KINDI_SPLIT")) && tmax > HOTT;
    if (G.split) {
        G.nstream = getenv("KINDI_SPLIT_STREAM") ? atoi(getenv("KINDI_SPLIT_STREAM")) : 12;   /* best of 12/14/16/24 at 2K */
        /* at most this share of a chunk's pairs on the card (KINDI_SPLIT_PMAX, default 2/3); a fixed setting, so which pairs
           the card computes stays a function of the chunk */
        G.pmax = (int)(tmax * NS * split_pmax_frac());
        G.d2h_early = getenv("KINDI_SPLIT_D2H_EARLY") ? atoi(getenv("KINDI_SPLIT_D2H_EARLY")) : 1;
        const size_t eb = (size_t)3 * FF * D / QK * 17;   /* one expert, GGUF bytes */
        /* KINDI_SPLIT_COPIERS (P5): streamed experts are staged by 1 to 3 threads (the pageable -> pinned copy is the
           bound), each with its own staging pair and stream; thread t takes the experts i = t, t + n, ... and with them
           the slots i % SPLIT_SLOTS (n divides SPLIT_SLOTS, so a slot always belongs to one thread and stream). Which
           experts the card computes does not change; nor does the arithmetic. */
        G.ncopy = getenv("KINDI_SPLIT_COPIERS") ? atoi(getenv("KINDI_SPLIT_COPIERS")) : (p5_sm80() ? 2 : 1);
        if (G.ncopy < 1 || G.ncopy > 3) G.ncopy = 1;
        { const char* ru = getenv("KINDI_DSV_PREFILL_REUSE_UPLOADS"); if (ru && !strcmp(ru, "1")) G.ncopy = 1; }  /* its own slots */
        for (int i = 0; i < 2 * G.ncopy; i++) {
            G.raw_d[i] = (uint8_t*)dz(eb);
            CK(cudaMallocHost(&G.raw_h[i], eb));
            CK(cudaEventCreateWithFlags(&G.raw_ev[i], cudaEventDisableTiming));
        }
        for (int i = 0; i < SPLIT_SLOTS; i++) { G.slot_q[i] = (uint8_t*)dz(eb / 17 * 16); G.slot_s[i] = (uint8_t*)dz(eb / 17); }
        CK(cudaStreamCreateWithFlags(&G.st2, cudaStreamNonBlocking));
        G.st2x[0] = G.st2;
        for (int t = 1; t < G.ncopy; t++) CK(cudaStreamCreateWithFlags(&G.st2x[t], cudaStreamNonBlocking));
        /* the card's pair buffers: sized for a layer-major group (KINDI_DSV_LM / 2 chunks, dg_forwardK) when that is the
           default, so the group step uses these same buffers instead of a second set */
        {
            const char* le = getenv("KINDI_DSV_LM");
            const int lm = le && atoi(le) ? atoi(le) : (p5_sm80() ? 4 : 2);
            G.pmax_alloc = lm >= 4 ? (int)((double)(lm / 2) * tmax * NS * split_pmax_frac()) : G.pmax;
            if (G.pmax_alloc < G.pmax) G.pmax_alloc = G.pmax;
        }
        const size_t pa = (size_t)G.pmax_alloc;
        G.xrow_d = (int*)dz(pa * 4);
        {
            int* id = (int*)malloc(pa * 4);
            for (size_t i = 0; i < pa; i++) id[i] = (int)i;
            G.ident_d = (int*)dz(pa * 4);
            CK(cudaMemcpy(G.ident_d, id, pa * 4, cudaMemcpyHostToDevice));
            free(id);
        }
        CK(cudaMallocHost(&G.xrow_h, pa * 4));
        G.gup = (float*)dz(pa * 2 * FF * 4); G.vp = (float*)dz(pa * D * 4);
        G.hqp = (int8_t*)dz(pa * FF); G.hdp = (float*)dz(pa * FF / QK * 4);
        CK(cudaMallocHost(&G.hpart_big, (size_t)tmax * NS * D * 4));
        CK(cudaMallocHost(&G.vp_h, pa * D * 4));
        if (!G.vp || !G.gup) return -1;
    }
    G.hotmap_d = (int*)dz((size_t)NL * NE * 4);
    for (int l = 0; l < NL; l++) for (int e = 0; e < NE; e++) G.hotmap_h[l][e] = -1;
    CK(cudaMemcpy(G.hotmap_d, G.hotmap_h, sizeof G.hotmap_h, cudaMemcpyHostToDevice));
    G.hot_d = (DHot*)dz(sizeof(DHot) * MAXHOT);
    G.gu = (float*)dz((size_t)HOTT * NS * 2 * FF * 4); G.vg = (float*)dz((size_t)HOTT * NS * D * 4);
    G.vc = (float*)dz((size_t)HOTT * NS * D * 4);
    G.hq = (int8_t*)dz((size_t)HOTT * NS * FF); G.hd = (float*)dz((size_t)HOTT * NS * FF / QK * 4);
    CK(cudaHostAlloc((void**)&G.hparts, (size_t)HOTT * NS * D * 4, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&G.dhparts, G.hparts, 0));
    CK(cudaMallocHost(&G.hskip, (size_t)HOTT * NS));
    {
        float tab[256];
        for (int e = 0; e < 256; e++) tab[e] = ldexpf(1.f, e - 128);
        CK(cudaMemcpyToSymbol(c_e8m0_half, tab, sizeof tab));
    }
    return 0;
}

/* one routed expert into the VRAM cache (GGUF MXFP4 rows: gate, up [FF][D / 32] blocks of 17 bytes, down [D][FF / 32]);
   returns 0, or -1 when fewer than reserve bytes would stay free */
static int hot_mat(const uint8_t* src, int rows, int cols, const uint8_t** dq, const uint8_t** ds) {
    int nb = cols / QK;
    size_t nq = (size_t)rows * nb * 16, ns = (size_t)rows * nb;
    uint8_t* hq = (uint8_t*)malloc(nq + ns);
    uint8_t* hs = hq + nq;
    for (size_t r = 0; r < (size_t)rows; r++)
        for (int b = 0; b < nb; b++) {
            const uint8_t* B = src + (r * nb + b) * 17;
            size_t gi = ((r / 16) * nb + b) * 16 + r % 16;
            hs[gi] = B[0];
            memcpy(hq + gi * 16, B + 1, 16);
        }
    uint8_t* d = NULL;
    if (cudaMalloc(&d, nq + ns) != cudaSuccess) { free(hq); return -1; }
    cudaMemcpy(d, hq, nq + ns, cudaMemcpyHostToDevice);
    free(hq);
    *dq = d; *ds = d + nq;
    G.hot_bytes += nq + ns; vram_used += nq + ns;
    return 0;
}

extern "C" {

int dg_hot_add(int l, int e, const uint8_t* gate, const uint8_t* up, const uint8_t* down, size_t reserve) {
    if (G.nhot >= MAXHOT || G.hotmap_h[l][e] >= 0) return -1;
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    size_t need = (size_t)3 * FF * D / QK * 17;
    if (fr < need + reserve) return -1;
    DHot* h = &G.hot_h[G.nhot];
    if (hot_mat(gate, FF, D, &h->gq, &h->gs) || hot_mat(up, FF, D, &h->uq, &h->us) || hot_mat(down, D, FF, &h->dq, &h->ds))
        return -1;
    G.hotmap_h[l][e] = G.nhot++;
    return 0;
}
int dg_hot_commit(dg_parts_fn fn) {
    G.parts = fn;
    CK(cudaMemcpy(G.hot_d, G.hot_h, sizeof(DHot) * MAXHOT, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(G.hotmap_d, G.hotmap_h, sizeof G.hotmap_h, cudaMemcpyHostToDevice));
    G.seg_ok = 0;                 /* recapture the decode graphs */
    return G.nhot;
}
size_t dg_hot_bytes(void) { return G.hot_bytes; }
void dg_set_expert_src(int l, const uint8_t* gate, const uint8_t* up, const uint8_t* down) {
    G.src_g[l] = gate; G.src_u[l] = up; G.src_d[l] = down;
}
void dg_set_combine(dg_combine_fn fn, dg_parts_fn pf) { G.combine = fn; if (!G.parts) G.parts = pf; }
void dg_set_combine_alt(dg_combine_alt_fn fn) { G.combine_alt = fn; }

}  /* extern "C" */

}  /* extern "C" */

/* KINDI_DSV_BRANCH (default 1): independent kernels of a layer on a side stream (a fork and a join by events; in a
   graph capture they become parallel branches), so small latency-bound kernels overlap. The same kernels on the same
   inputs, and no two branches write the same buffer: the bits do not change. */
static int branch_on(void) {
    static int v = -1;
    if (v < 0) v = !getenv("KINDI_DSV_BRANCH") || atoi(getenv("KINDI_DSV_BRANCH")) != 0;
    return v;
}
static void br_fork(int i) { cudaEventRecord(G.evf[i], st); cudaStreamWaitEvent(G.sb, G.evf[i], 0); }
static void br_join(int i) { cudaEventRecord(G.evj[i], G.sb); cudaStreamWaitEvent(st, G.evj[i], 0); }
/* run the launches of the statement on the side stream (all launch helpers use the global st) */
#define ON_SIDE(br, ...) do { cudaStream_t keep_ = st; if (br) st = G.sb; __VA_ARGS__; st = keep_; } while (0)

static void br_mark(int i) { cudaEventRecord(G.evj[i], G.sb); }
static void br_wait(int i) { cudaStreamWaitEvent(st, G.evj[i], 0); }
/* KINDI_DSV_RMSQ (default 1): k_rms_part + k_rmsq instead of k_rmsnorm + k_quant (the same bits) */
static int rmsq_on(void) {
    static int v = -1;
    if (v < 0) v = !getenv("KINDI_DSV_RMSQ") || atoi(getenv("KINDI_DSV_RMSQ")) != 0;
    return v;
}
static void rms_quant(float* x, int n, const float* w, int T, int8_t* q, float* dq) {
    if (rmsq_on()) {
        k_rms_part<<<dim3(8, T), 128, 0, st>>>(x, n, n, G.wsum);
        k_rmsq<<<dim3((n + 255) / 256, T), 256, 0, st>>>(x, n, x, n, w, n, G.wsum, q, dq);
    } else {
        k_rmsnorm<<<T, 1024, 0, st>>>(x, n, x, n, w, n);
        k_quantm<<<dim3((n + 255) / 256, T), 256, 0, st>>>(x, n, n, q, dq);
    }
}
/* comb_ev >= 0 (with branches): the Sinkhorn mix (comb, used only by k_post) runs on the side stream and the caller
   waits for event comb_ev before k_post */
static void hc_in_d(const float* fn, const float* scale, const float* base, const float* pre_in, const float* norm_w,
                    float* pre, int T, int comb_ev = -1) {
    const int br = branch_on();
    if (br) br_fork(0);
    ON_SIDE(br, (k_rinv<<<dim3(T, RPARTS), 512, 0, st>>>(G.h, HC * D, (double*)G.rinv)));
    /* Decode and short verification windows need the parallelism of one block per mix row. */
    if (T > HOTT && hcmix2_on()) k_hcmix2<<<T, 128, 0, st>>>(fn, G.h, T, G.part);
    else k_hcmix<<<dim3(T, MIX), 128, 0, st>>>(fn, G.h, T, G.part);
    if (br) br_join(0);
    if (br && comb_ev >= 0) {
        br_fork(comb_ev);
        ON_SIDE(br, (k_mixw<<<T, 32, 0, st>>>(G.part, T, scale, base, pre, G.post, G.comb, (const double*)G.rinv, 2)));
        br_mark(comb_ev);
        k_mixw<<<T, 32, 0, st>>>(G.part, T, scale, base, pre, G.post, G.comb, (const double*)G.rinv, 1);
    } else
        k_mixw<<<T, 32, 0, st>>>(G.part, T, scale, base, pre, G.post, G.comb, (const double*)G.rinv, 0);
    k_collapse<<<dim3(D / 256, T), 256, 0, st>>>(G.h, pre_in, G.x);
    rms_quant(G.x, D, norm_w, T, G.xq, G.xd);
}

/* KINDI_DSV_ATT_TILE (default 128; 0 = off): a prompt chunk's sparse attention (index scores, top-k, the attention
   itself) runs in blocks of this many query tokens, so its scratch (scores over the whole context, softmax, anchors:
   about 0.6 GB for 512 tokens at an 81,920 context) is sized for one block, not for tmax. Every kernel here computes
   each query token on its own, from its own position (ctl[0] + t) and its own rows; a block gets a copy of ctl with
   [0] moved to its first position and the pointers of its rows, so every token gets the same bits as without blocks.
   The kernel variants are chosen from the whole chunk's T, as before. */
__global__ void k_ctl_shift(const int* src, int* dst, int n, int t0) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i] + (i == 0 ? t0 : 0);
}
static int att_skip_sc(void) {             /* KINDI_DSV_ATT_SKIPSC=0: compute the score kernels anyway (comparisons) */
    static int v = -1;
    if (v < 0) v = !getenv("KINDI_DSV_ATT_SKIPSC") || atoi(getenv("KINDI_DSV_ATT_SKIPSC")) != 0;
    return v;
}
/* the score/softmax scratch, allocated outside graph capture the first time a forward's flags need it */
static int att_scratch_ensure(int flags) {
    if (G.S) return 0;
    if (!(flags & F_LLAMA_FA) && att_tc_on() && att_skip_sc()) return 0;
    const size_t TA = G.att_ta;
    G.S = (float*)dz(TA * NH * MAXE * 4); G.MS = (float*)dz(TA * NH * MAXE * 4); G.den = (float*)dz(TA * NH * 4);
    G.ap = (float*)dz(TA * NH * ANCH * HD * 4); G.am = (float*)dz(TA * NH * ANCH * 4); G.as = (float*)dz(TA * NH * ANCH * 4);
    if (G.S && G.MS && G.den && G.ap && G.am && G.as) return 0;
    float** p[6] = {&G.S, &G.MS, &G.den, &G.ap, &G.am, &G.as};
    for (int i = 0; i < 6; i++) if (*p[i]) { cudaFree(*p[i]); *p[i] = NULL; }
    fprintf(stderr, "dsv41_gpu: no VRAM for the attention score scratch\n");
    return -1;
}
static void att_core(int l, int T, int pos, int flags) {
    DLayer* L = &G.L[l];
    const DgLayerDesc* d = &L->h;
    const DLayer *KS = d->ratio ? &G.L[d->ks] : NULL, *IS = d->ratio ? &G.L[d->is] : NULL;
    const int TB = !G.graphing && T > G.att_ta ? G.att_ta : T;
    const int wide = T <= att_wide(), xmin = T > att_x_min();
    const int ratio = d->ratio;
    const int fa = (flags & F_LLAMA_FA) != 0;
    const int nmaxe = G.graphing ? WIN + ITOPK : (pos + T < WIN ? pos + T : WIN) + (ratio ? ITOPK : 0);
    for (int t0 = 0; t0 < T; t0 += TB) {
        const int nb = T - t0 < TB ? T - t0 : TB;
        const int* ctl = G.ctl;
        if (t0) { k_ctl_shift<<<1, 64, 0, st>>>(G.ctl, G.ctlb, 2 + NL, t0); ctl = G.ctlb; }
        uint8_t* cand = G.cand + (size_t)t0 * G.cands;
        if (ratio && d->idx_src) {
            int* ltopk = L->topk + (size_t)t0 * ITOPK;
            int* lntop = L->ntop + t0;
            int r = ratio, nmax = G.graphing ? G.cap / r : (pos + T) / r;
            if (nmax > 0) {
                k_idx_score<<<dim3((nmax + 127) / 128, nb), 128, 0, st>>>(G.iq + (size_t)t0 * IH * IHD, G.iw + (size_t)t0 * IH,
                                                                          KS->ik, ctl, r, l > CAND_SRC, cand, G.cands,
                                                                          G.sc, G.scs);
                if (l == CAND_SRC) {
                    int nbm = (nmax + CBLK - 1) / CBLK;
                    k_blockmax<<<dim3((nbm + 255) / 256, nb), 256, 0, st>>>(G.sc, G.scs, ctl, r, G.bs, G.cands);
                    /* the block list goes to its own bs-sized scratch */
                    k_topk<<<nb, 1024, 0, st>>>(G.bs, G.cands, ctl, r, 1, CTOPK, G.blk, G.cands, NULL, cand, G.cands);
                }
            }
            k_topk<<<nb, 1024, 0, st>>>(G.sc, G.scs, ctl, r, 0, ITOPK, ltopk, ITOPK, lntop, NULL, 0);
        }
        PMARK(l, 4);
        const int* topk = IS ? IS->topk + (size_t)t0 * ITOPK : NULL;
        const int* ntop = IS ? IS->ntop + t0 : NULL;
        const float* ckv = KS ? KS->ckv : NULL;
        const float* q = G.q + (size_t)t0 * NH * HD;
        float* o = G.o + (size_t)t0 * NH * HD;
        /* k_att_tc computes its own scores: the separate score kernels only feed the other paths (they took 25% of the
           3060's prompt time while their output went unused, window W13) */
        const bool tc = !fa && att_tc_on();
        if (tc && att_skip_sc()) {}
        else if (wide)
            k_att_scores8w<<<dim3((nmaxe + ACS1 - 1) / ACS1, NH / 8, nb), 256, 0, st>>>(q, fa, L->win, G.W, ctl, ratio, topk,
                                                                                      ntop, ckv, G.S);
        else if (xmin)
            k_att_scores8x4<<<dim3((nmaxe + ACS - 1) / ACS, NH / 8, nb), 256, 0, st>>>(q, fa, L->win, G.W, ctl, ratio, topk,
                                                                                     ntop, ckv, G.S);
        else
            k_att_scores8<<<dim3((nmaxe + ACS - 1) / ACS, NH / 8, nb), 256, 0, st>>>(q, fa, L->win, G.W, ctl, ratio, topk,
                                                                                    ntop, ckv, G.S);
        if (tc) {
            k_att_tc<<<nb, 256, ATC_SMEM, st>>>(q, L->win, G.W, ctl, ratio, topk, ntop, ckv, L->sinks, o);
        } else if (fa) {
            k_att_fa_soft<<<dim3(1, nb), NH, 0, st>>>(G.S, G.MS, ctl, ratio, ntop, L->sinks, G.den);
            if (xmin) k_att_fa_out8x2<<<dim3(NH / 8, nb), HD / 2, 0, st>>>(G.S, G.MS, G.den, L->win, G.W, ctl, ratio, topk, ntop, ckv, o);
            else k_att_fa_out8<<<dim3(NH / 8, nb), HD, 0, st>>>(G.S, G.MS, G.den, L->win, G.W, ctl, ratio, topk, ntop, ckv, o);
        } else {
            if (wide) k_att_split_softw<<<dim3(NH, nb), 32 * ANCH, 0, st>>>(G.S, ctl, ratio, ntop, G.am, G.as);
            else k_att_split_soft<<<dim3(NH, nb), 32, 0, st>>>(G.S, ctl, ratio, ntop, G.am, G.as);
            if (wide) k_att_split_out8w<<<dim3(ANCH, NH / 8, nb * ATT_DS), HD / ATT_DS, 0, st>>>(G.S, L->win, G.W, ctl, ratio,
                                                                                               topk, ntop, ckv, G.ap);
            else if (xmin) k_att_split_out8x2<<<dim3(ANCH, NH / 8, nb), HD / 2, 0, st>>>(G.S, L->win, G.W, ctl, ratio, topk, ntop, ckv, G.ap);
            else k_att_split_out8<<<dim3(ANCH, NH / 8, nb), HD, 0, st>>>(G.S, L->win, G.W, ctl, ratio, topk, ntop, ckv, G.ap);
            k_att_combine<<<dim3(NH, nb), HD, 0, st>>>(G.ap, G.am, G.as, L->sinks, ctl, ratio, ntop, o);
        }
    }
}

static void attention_d(int l, int T, int pos, int flags, const float* cs, const float* cs_lat, const int* latg, int nl) {
    DLayer* L = &G.L[l];
    const DgLayerDesc* d = &L->h;
    const int br = branch_on();
    int csoff = d->ratio ? RD : 0;
    /* the kv path (window kv, compressor, indexer weights) beside the query path (q_a, norm, q_b, RoPE) */
    if (br) br_fork(1);
    ON_SIDE(br, {
        int mats[4], ys[4], n = 0;
        float* yp[4];
        mats[n] = d->m_kv; yp[n] = G.kvw; ys[n++] = HD;
        if (d->kv_src) {
            mats[n] = d->m_ckv; yp[n] = G.ck; ys[n++] = HD;
            if (d->ratio > 1) { mats[n] = d->m_cg; yp[n] = G.cg; ys[n++] = HD; }
        }
        if (d->idx_src) { mats[n] = d->m_ip; yp[n] = G.iw; ys[n++] = IH; }
        gemv_multi(mats, yp, ys, n, G.xq, G.xd, D, T);
        k_kv_win<<<T, HD, 0, st>>>(G.kvw, L->kv_norm, cs, csoff, L->win, G.W, G.ctl, flags);
        if (d->ratio && d->kv_src) {
            k_compress<<<1, HD, 0, st>>>(G.ck, G.cg, T, G.ctl, d->ratio, L->cst_kv, L->cst_sc, L->cmp_norm, G.lat, G.latq, G.latd);
            if (nl || G.graphing) {
                int n2 = G.graphing ? T : nl;     /* graphs: the most a chunk of T can complete; k_lat reads nl */
                gemv_d(d->m_ik, G.latq, G.latd, NULL, HD, 0, 0, n2, G.latk, IHD);
                k_lat<<<n2, HD, 0, st>>>(G.lat, G.latk, latg, cs_lat, L->idx_k_norm, L->ik, L->ckv, flags, G.ctl + 1 + l);
            }
        }
    });
    gemv_d(d->m_qa, G.xq, G.xd, NULL, D, 0, 0, T, G.qa, QR);
    rms_quant(G.qa, QR, L->q_norm, T, G.qaq, G.qad);
    gemv_d(d->m_qb, G.qaq, G.qad, NULL, QR, 0, 0, T, G.q, NH * HD);
    if (d->idx_src) gemv_d(d->m_iqb, G.qaq, G.qad, NULL, QR, 0, 0, T, G.iq, IH * IHD);
    PMARK(l, 3);
    k_rope<<<dim3(T, NH / 8), dim3(RD / 2, 8), 0, st>>>(G.q, NH, HD, cs, 2 * RD, csoff, 0);
    if (flags & F_F16_Q) k_round_f16<<<ew_grid((size_t)T * NH * HD), 256, 0, st>>>(G.q, (size_t)T * NH * HD);
    if (br) br_join(1);
    if (d->idx_src) k_iq_prep<<<T, IH * 32, 0, st>>>(G.iq, G.iw, cs, flags);
    att_core(l, T, pos, flags);
    PMARK(l, 5);
    k_rope<<<dim3(T, NH / 8), dim3(RD / 2, 8), 0, st>>>(G.o, NH, HD, cs, 2 * RD, csoff, 1);
    if (flags & F_FP8_O) k_sim_fp8<<<dim3(NH * HD / 256, T), 256, 0, st>>>(G.o, NH * HD, NH * HD);
    k_quantm<<<dim3((NH * HD + 255) / 256, T), 256, 0, st>>>(G.o, NH * HD, NH * HD, G.oq, G.od);
    gemv_d(d->m_oa, G.oq, G.od, NULL, NH * HD, OR, NH * HD / OG, T, G.oa, OG * OR);
    k_quantm<<<dim3((OG * OR + 255) / 256, T), 256, 0, st>>>(G.oa, OG * OR, OG * OR, G.oaq, G.oad);
    gemv_d(d->m_ob, G.oaq, G.oad, NULL, OG * OR, 0, 0, T, G.ao, D);
}

extern "C" {

/* the first part of layer l: engram, attention, the FFN input, router; the expert inputs go to the host (event), the
   shared expert is queued behind them */
/* KINDI_DSV_EARLY (default 1), forwards of <= HOTT tokens: the engram projection of layer l + 1 (it reads only the
   token's engram rows) and the shared expert run after layer l's hand-off signal, while the host computes the routed
   experts, instead of on the path to the signal. The same kernels on the same inputs (the same bits). */
static int early_on(int T) {
    static int v = -1;
    if (v < 0) v = !getenv("KINDI_DSV_EARLY") || atoi(getenv("KINDI_DSV_EARLY")) != 0;
    return v && T <= HOTT;
}
static void eng_proj(int l, int T, size_t o_eq, size_t o_ed, float* y) {
    const DgLayerDesc* d = &G.L[l].h;
    const int8_t* q = (const int8_t*)(G.din + o_eq) + (size_t)d->eng * T * ENG_COLS * ENG_HD;
    const float* qd = (const float*)(G.din + o_ed) + (size_t)d->eng * T * ENG_COLS * ENG_HD / QK;
    gemv_d(d->m_ekv, q, qd, NULL, ENG_COLS * ENG_HD, 0, 0, T, y, (HC + 1) * D);
}

static int layer_a(int l, int T, int pos, int flags, size_t o_eq, size_t o_ed, size_t o_csl, size_t o_lg, int nl) {
    if (!G.graphing && att_scratch_ensure(flags)) return -1;
    DLayer* L = &G.L[l];
    const DgLayerDesc* d = &L->h;
    G.cur_t = T;
    const int early = early_on(T);
    PMARK(l, 0);
    if (d->eng >= 0) {
        if (early && l > 0) k_eng_gate<<<dim3(T, HC), 512, 0, st>>>(G.h, G.ekv_e[d->eng], L->eng_gate);
        else {
            eng_proj(l, T, o_eq, o_ed, G.ekv);
            k_eng_gate<<<dim3(T, HC), 512, 0, st>>>(G.h, G.ekv, L->eng_gate);
        }
    }
    PMARK(l, 1);
    if (l >= NL - 3) k_hmean<<<dim3(D / 256, T), 256, 0, st>>>(G.h, G.mainh, l - (NL - 3));
    hc_in_d(L->hc_attn_fn, L->hc_attn_scale, L->hc_attn_base, G.pre, L->attn_norm, G.apre, T, 2);
    PMARK(l, 2);
    attention_d(l, T, pos, flags, (const float*)G.din, (const float*)(G.din + o_csl) + (size_t)l * T * RD,
                (const int*)(G.din + o_lg) + (size_t)l * T, nl);
    PMARK(l, 6);
    if (branch_on()) br_wait(2);
    k_post<<<dim3(D / 256, T), 256, 0, st>>>(G.h, G.ao, G.post, G.comb);
    hc_in_d(L->hc_ffn_fn, L->hc_ffn_scale, L->hc_ffn_base, G.apre, L->ffn_norm, G.pre, T, 3);
    PMARK(l, 7);
    gemv_d(d->m_gate, NULL, NULL, G.x, D, 0, 0, T, G.glog, NE);
    if (!early) {
        int mats[2] = {d->m_shg, d->m_shu}, ys[2] = {FF, FF};
        float* yp[2] = {G.sg, G.su};
        gemv_multi(mats, yp, ys, 2, G.xq, G.xd, D, T);
    }
    k_route<<<T, NE, 0, st>>>(G.glog, L->bias, T, G.sel, G.wsel);
    if (T <= HOTT) k_pack_out<<<20, 256, 0, st>>>(G.x, G.sel, G.wsel, T, G.dhx, G.dhsel, G.dhwsel);
    else {
        CK(cudaMemcpyAsync(G.hx, G.x, (size_t)T * D * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(G.hsel, G.sel, (size_t)T * NS * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(G.hwsel, G.wsel, (size_t)T * NS * 4, cudaMemcpyDeviceToHost, st));
    }
    k_signal<<<1, 1, 0, st>>>(G.dflag, G.ctl, l);
    if (branch_on()) br_wait(3);            /* the FFN's comb (used by layer_b's k_post) */
    PMARK(l, 8);
    if (early) {
        int mats[2] = {d->m_shg, d->m_shu}, ys[2] = {FF, FF};
        float* yp[2] = {G.sg, G.su};
        gemv_multi(mats, yp, ys, 2, G.xq, G.xd, D, T);
    }
    k_swiglu<<<ew_grid((size_t)T * FF), 256, 0, st>>>(G.sg, G.su, (size_t)T * FF);
    k_quantm<<<dim3((FF + 255) / 256, T), 256, 0, st>>>(G.sg, FF, FF, G.suq, G.sud);
    gemv_d(d->m_shd, G.suq, G.sud, NULL, FF, 0, 0, T, G.fo, D);
    if (G.nhot && T <= HOTT) {
        const int* hm = G.hotmap_d + (size_t)l * NE;
        k_hot_mx<<<dim3(FF / 16, NS, T), 128, 0, st>>>(0, hm, G.sel, G.hot_d, G.xq, G.xd, NULL, NULL, G.gu, NULL);
        k_hot_mx<<<dim3(FF / 16, NS, T), 128, 0, st>>>(1, hm, G.sel, G.hot_d, G.xq, G.xd, NULL, NULL, G.gu, NULL);
        k_hot_act<<<dim3(NS, T), 256, 0, st>>>(hm, G.sel, G.gu, G.hq, G.hd);
        k_hot_mx<<<dim3(D / 16, NS, T), 128, 0, st>>>(2, hm, G.sel, G.hot_d, NULL, NULL, G.hq, G.hd, NULL, G.vg);
    }
    if (early)
        for (int e = 0; e < 2; e++)
            if (G.eng_l[e] == l + 1) eng_proj(l + 1, T, o_eq, o_ed, G.ekv_e[e]);
    PMARK(l, 9);
    return 0;
}
/* the end of layer l: the host's routed-expert output back, added, hyper-connection post */
static int layer_b(int l, int T, float* dbg, const float* expert_rows = NULL) {
    PMARK(l, 10);
    if (expert_rows) {
        k_add<<<ew_grid((size_t)T * D), 256, 0, st>>>(G.fo, expert_rows, (size_t)T * D);
    } else if (G.nhot && T <= HOTT) {        /* cached slots on the card + the host's values (mapped), in slot order */
        k_moe_combine<<<dim3(D / 256, T), 256, 0, st>>>(G.hotmap_d + (size_t)l * NE, G.sel, G.wsel, G.vg, G.dhparts, G.mo);
        k_add<<<ew_grid((size_t)T * D), 256, 0, st>>>(G.fo, G.mo, (size_t)T * D);
    } else if (T <= HOTT) {                  /* the host's sum read from mapped memory */
        k_add<<<ew_grid((size_t)T * D), 256, 0, st>>>(G.fo, G.dhmo, (size_t)T * D);
    } else {
        CK(cudaMemcpyAsync(G.mo, G.hmo, (size_t)T * D * 4, cudaMemcpyHostToDevice, st));
        k_add<<<ew_grid((size_t)T * D), 256, 0, st>>>(G.fo, G.mo, (size_t)T * D);
    }
    k_post<<<dim3(D / 256, T), 256, 0, st>>>(G.h, G.fo, G.post, G.comb);
    if (dbg) CK(cudaMemcpyAsync(dbg + (size_t)l * T * HC * D, G.h, (size_t)T * HC * D * 4, cudaMemcpyDeviceToHost, st));
    PMARK(l, 11);
    return 0;
}
static int head_d(int T, int nlog) {
    int t0 = T - nlog;
    k_collapse0<<<dim3(D / 256, nlog), 256, 0, st>>>(G.h + (size_t)t0 * HC * D, G.pre + t0 * HC, G.x);
    k_rmsnorm<<<nlog, 1024, 0, st>>>(G.x, D, G.x, D, G.out_norm, D);
    k_quant<<<nlog, 1024, 0, st>>>(G.x, D, D, G.lq, G.ld);
    return 0;
}
static int head_part(int a, int n) {
    gemv_d(G.m_out, G.lq + (size_t)a * D, G.ld + (size_t)a * D / QK, NULL, D, 0, 0, n, G.lg, VOCAB);
    CK(cudaMemcpyAsync(G.hlog, G.lg, (size_t)n * VOCAB * 4, cudaMemcpyDeviceToHost, st));
    return 0;
}

#include <time.h>
static double wall(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

#include <pthread.h>
/* one expert's three matrices (GGUF bytes, back to back) from the page cache into pinned staging k; the copier
   thread does this while the main thread computes experts with the CPU pool */
typedef struct {
    int l, n, e[64], slot[64], already_loaded[64], j0, pairs; const int* off; cudaEvent_t hot_ev;
    cudaEvent_t start_ev, done_ev[3];                     /* the pair lists are up; thread t's last work (t >= 1) */
    volatile int ndone;                                   /* threads 1 .. n - 1 that have enqueued everything */
} CopyJob2;
static CopyJob2 CJ2;
/* the streamed experts, all on st2 from this thread: wait until the staging buffer's previous DMA is done, copy the
   expert from the page cache into it, DMA, re-layout into a VRAM slot, compute its pairs */
/* the copy threads run on idle hyper-thread siblings (KINDI_SPLIT_COPY_CPU, default 59 = node 0's core 19), not
   on the expert pool's cores: there a copy thread pre-empts a pool thread and the whole job waits for it */
static void pin_copy_thread(int dflt) {
    const int cpu = getenv("KINDI_SPLIT_COPY_CPU") ? atoi(getenv("KINDI_SPLIT_COPY_CPU")) + (dflt - 59) : dflt;
    if (cpu < 0) return;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpu, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
}
static void* copier(void* a) {
    const int t = (int)(intptr_t)a, nt = G.ncopy;
    pin_copy_thread(t == 0 ? 59 : 57 - (t - 1));
    cudaStream_t sx = G.st2x[t];
    if (t > 0) cudaStreamWaitEvent(sx, CJ2.start_ev, 0);    /* after the pair lists' upload on st2 */
    const size_t gb = (size_t)FF * (D / QK) * 17, db = (size_t)D * (FF / QK) * 17;
    const size_t gq = (size_t)FF * (D / QK) * 16, gs = (size_t)FF * (D / QK);
    int cnt = 0;
    for (int i = t; i < CJ2.n; i += nt) {
        const int k = 2 * t + (cnt++ & 1), e = CJ2.e[i], l = CJ2.l, q = CJ2.slot[i], j = CJ2.j0 + i;
        const int o = CJ2.off[j], n = CJ2.off[j + 1] - o;
        uint8_t *q0 = G.slot_q[q], *s0 = G.slot_s[q];
        if (!CJ2.already_loaded[i]) {
            cudaEventSynchronize(G.raw_ev[k]);       /* the same host buffer is reusable after its last DMA */
            memcpy(G.raw_h[k], G.src_g[l] + e * gb, gb);
            memcpy(G.raw_h[k] + gb, G.src_u[l] + e * gb, gb);
            memcpy(G.raw_h[k] + 2 * gb, G.src_d[l] + e * db, db);
            cudaMemcpyAsync(G.raw_d[k], G.raw_h[k], 2 * gb + db, cudaMemcpyHostToDevice, sx);
            cudaEventRecord(G.raw_ev[k], sx);
            relayout_streamed_expert(sx, G.raw_d[k], q0, s0);
        }
        mx_gemm(sx, q0, s0, FF, D, G.xq, G.xd, D, G.xrow_d + o, n, G.gup + (size_t)o * 2 * FF, 2 * FF, 0);
        mx_gemm(sx, q0 + gq, s0 + gs, FF, D, G.xq, G.xd, D, G.xrow_d + o, n, G.gup + (size_t)o * 2 * FF, 2 * FF, FF);
        k_act_pairs<<<n, 256, 0, sx>>>(G.gup + (size_t)o * 2 * FF, n, G.hqp + (size_t)o * FF, G.hdp + (size_t)o * (FF / QK));
        mx_gemm(sx, q0 + 2 * gq, s0 + 2 * gs, D, FF, G.hqp + (size_t)o * FF, G.hdp + (size_t)o * (FF / QK), FF,
                G.ident_d, n, G.vp + (size_t)o * D, D, 0);
    }
    if (t > 0) {                                  /* thread 0 joins this stream into st2 */
        cudaEventRecord(CJ2.done_ev[t], sx);
        __sync_fetch_and_add(&CJ2.ndone, 1);
        return NULL;
    }
    while (CJ2.ndone < nt - 1) sched_yield();
    for (int u = 1; u < nt; u++) cudaStreamWaitEvent(G.st2, CJ2.done_ev[u], 0);
    /* the card's values to the host as soon as its last expert is done (overlaps the host's experts) */
    if (CJ2.pairs) cudaStreamWaitEvent(G.st2, CJ2.hot_ev, 0);   /* and the hot experts on st */
    if (CJ2.pairs) cudaMemcpyAsync(G.vp_h, G.vp, (size_t)CJ2.pairs * D * 4, cudaMemcpyDeviceToHost, G.st2);
    return NULL;
}

/* Predicted-expert prefetch for prompt chunks (KINDI_SPLIT_PF = file of per-layer expert lists, most used first;
   KINDI_SPLIT_PF_N experts per layer). The experts that carry the most pairs of a prompt chunk are mostly the same
   ones in every prompt (a static list from routing traces covers ~90 % of the ideal top-12 pairs), so they need no
   routing result: a thread streams layer l + 2's list into one of two VRAM sets (page cache -> pinned staging -> DMA
   -> re-layout, on its own stream) while layers l and l + 1 run, and the card's experts of a chunk are the listed
   ones its tokens use. The PCIe time leaves the critical path; which experts the card computes changes nothing in
   the arithmetic of either side. */
#define PF_MAX 40
static struct {
    int n, list[NL][PF_MAX], nl[NL];   /* per layer: the list, its valid length */
    int adapt;                    /* the lists follow the previous chunk's routing (KINDI_SPLIT_PF=prev) */
    uint8_t *q[2][PF_MAX], *sc[2][PF_MAX];
    uint8_t *raw_h[2], *raw_d[2];
    cudaEvent_t raw_ev[2], ready[2], free_[2];
    cudaStream_t st3;
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int want[2], done[2];         /* per set: layer requested, layer loaded (-1: none) */
    int on;
} PF;
static void* pf_thread(void* a) {
    (void)a;
    pin_copy_thread(58);
    const size_t gb = (size_t)FF * (D / QK) * 17, db = (size_t)D * (FF / QK) * 17;
    int kk = 0;
    for (;;) {
        int s = -1, l = -1;
        pthread_mutex_lock(&PF.mu);
        while (s < 0) {
            for (int i = 0; i < 2; i++) if (PF.want[i] >= 0 && PF.done[i] != PF.want[i]) { s = i; l = PF.want[i]; break; }
            if (s < 0) pthread_cond_wait(&PF.cv, &PF.mu);
        }
        PF.done[s] = -1;
        pthread_mutex_unlock(&PF.mu);
        cudaEventSynchronize(PF.free_[s]);           /* the set's last layer is computed */
        const int ne = PF.nl[l] < PF.n ? PF.nl[l] : PF.n;
        for (int i = 0; i < ne; i++) {
            const int e = PF.list[l][i], k = kk++ & 1;
            cudaEventSynchronize(PF.raw_ev[k]);
            memcpy(PF.raw_h[k], G.src_g[l] + e * gb, gb);
            memcpy(PF.raw_h[k] + gb, G.src_u[l] + e * gb, gb);
            memcpy(PF.raw_h[k] + 2 * gb, G.src_d[l] + e * db, db);
            cudaMemcpyAsync(PF.raw_d[k], PF.raw_h[k], 2 * gb + db, cudaMemcpyHostToDevice, PF.st3);
            cudaEventRecord(PF.raw_ev[k], PF.st3);
            uint8_t *q0 = PF.q[s][i], *s0 = PF.sc[s][i];
            relayout_streamed_expert(PF.st3, PF.raw_d[k], q0, s0);
        }
        cudaEventRecord(PF.ready[s], PF.st3);
        pthread_mutex_lock(&PF.mu);
        if (PF.want[s] == l) PF.done[s] = l;
        pthread_cond_broadcast(&PF.cv);
        pthread_mutex_unlock(&PF.mu);
    }
    return NULL;
}
static void pf_request(int l) {
    const int s = l & 1;
    pthread_mutex_lock(&PF.mu);
    if (PF.want[s] != l) { PF.want[s] = l; pthread_cond_broadcast(&PF.cv); }
    pthread_mutex_unlock(&PF.mu);
}
static int pf_init(void) {
    static int tried = 0;
    if (tried) return 0;
    tried = 1;
    const char* path = getenv("KINDI_SPLIT_PF") ? getenv("KINDI_SPLIT_PF") : "prev";   /* default: adaptive */
    if (!strcmp(path, "0") || !path[0]) return 0;
    PF.n = getenv("KINDI_SPLIT_PF_N") ? atoi(getenv("KINDI_SPLIT_PF_N")) : 16;
    if (PF.n > PF_MAX) PF.n = PF_MAX;
    PF.adapt = !strcmp(path, "prev");
    if (!PF.adapt) {                         /* a static list file: "layer e1 e2 ..." per line */
        FILE* f = fopen(path, "r");
        if (!f) { fprintf(stderr, "dsv41_gpu: cannot read %s\n", path); return 0; }
        int got = 0;
        for (int l; fscanf(f, "%d", &l) == 1;) {
            int k = 0;
            for (int e; k < PF_MAX && fscanf(f, "%d", &e) == 1; k++) if (l >= 0 && l < NL) PF.list[l][k] = e;
            if (l >= 0 && l < NL) { PF.nl[l] = k; got += k >= PF.n; }
            if (k == PF_MAX) { int c; while ((c = fgetc(f)) != '\n' && c != EOF) {} }
        }
        fclose(f);
        if (got < NL) { fprintf(stderr, "dsv41_gpu: %s: lists for %d of %d layers, prefetch off\n", path, got, NL); return 0; }
    }
    const size_t eb = (size_t)3 * FF * D / QK * 17;
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < PF.n; i++) {
            PF.q[s][i] = (uint8_t*)dz(eb / 17 * 16); PF.sc[s][i] = (uint8_t*)dz(eb / 17);
            if (!PF.q[s][i] || !PF.sc[s][i]) { fprintf(stderr, "dsv41_gpu: no VRAM for the prefetch sets\n"); return 0; }
        }
        PF.raw_d[s] = (uint8_t*)dz(eb);
        CK(cudaMallocHost(&PF.raw_h[s], eb));
        CK(cudaEventCreateWithFlags(&PF.raw_ev[s], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&PF.ready[s], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&PF.free_[s], cudaEventDisableTiming));
        PF.want[s] = PF.done[s] = -1;
    }
    CK(cudaStreamCreateWithFlags(&PF.st3, cudaStreamNonBlocking));
    pthread_mutex_init(&PF.mu, NULL); pthread_cond_init(&PF.cv, NULL);
    pthread_create(&PF.th, NULL, pf_thread, NULL);
    PF.on = 1;
    fprintf(stderr, "dsv41_gpu: predicted-expert prefetch on (%d experts per layer, %.0f MB of VRAM)\n", PF.n,
            2.0 * PF.n * eb / 1048576.0);
    return 0;
}

/* the experts of a prompt chunk, split: the card takes the hot experts, the prefetched experts its tokens use, and
   the nstream most used other experts of this layer (streamed now), the host the rest (moe_forward_parts); the host
   adds all row values in slot order (combine) */
struct GroupExpertOutput {
    int* host_rows;
    const float* cpu_parts;
    int* device_rows;
    float* weights;
    float* output;
    cudaEvent_t consumed;
};

__global__ void k_group_expert_output(const int* rows, const float* weights, const float* cpu_parts,
                                      const float* gpu_parts, float* output) {
    const int token = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
#pragma unroll
    for (int slot = 0; slot < NS; ++slot) {
        const int pair = token * NS + slot;
        const int row = rows[pair];
        const float* src = row < 0 ? cpu_parts + (size_t)pair * D : gpu_parts + (size_t)row * D;
        sum = __fadd_rn(sum, __fmul_rn(weights[pair], src[col]));
    }
    output[(size_t)token * D + col] = sum;
}

static int host_experts_split(int l, int T, bool paired_second, const GroupExpertOutput* group_output) {
    pf_init();
    const double t0 = wall();
    const int np_all = T * NS;
    static int cnt[NE], gpu_e[NE], off[NE + 1], fill[NE];
    for (int e = 0; e < NE; e++) cnt[e] = 0;
    for (int i = 0; i < np_all; i++) cnt[G.hsel[i]]++;
    /* the card's experts: hot ones with pairs, then the most used others (stream order = most pairs first) */
    int ng = 0, nst = 0, pairs = 0;
    int stream_e[64];
    for (int e = 0; e < NE; e++) if (cnt[e] && G.hotmap_h[l][e] >= 0 && pairs + cnt[e] <= G.pmax) { gpu_e[ng++] = e; pairs += cnt[e]; }
    const int nhot_used = ng;
    /* the card's other experts: the ncard most used ones of this chunk (>= 8 pairs, ties to the lower index). The choice
       depends on this chunk alone, so the bits do not depend on earlier chunks; the prefetch only decides which of
       them are already on the card (the others are streamed now). */
    int npf = 0, pf_i[PF_MAX];
    const int pfs = l & 1;
    static int ncard_env = -2;
    if (ncard_env == -2) ncard_env = getenv("KINDI_SPLIT_CARD") ? atoi(getenv("KINDI_SPLIT_CARD")) : -1;
    /* KINDI_SPLIT_CARD; default 24 on sm_80+ (P5), else KINDI_SPLIT_STREAM (12) */
    const int ncard = ncard_env >= 0 ? ncard_env : (p5_sm80() && !getenv("KINDI_SPLIT_STREAM") ? 24 : G.nstream);
    int want[64], nw = 0;
    {
        static int taken[NE];
        for (int e = 0; e < NE; e++) taken[e] = G.hotmap_h[l][e] >= 0;
        while (nw < ncard && nw < 64) {
            int best = -1;
            for (int e = 0; e < NE; e++) if (cnt[e] >= 8 && !taken[e] && (best < 0 || cnt[e] > cnt[best])) best = e;
            if (best < 0 || pairs + cnt[best] > G.pmax) break;
            taken[best] = 1; want[nw++] = best; pairs += cnt[best];
        }
    }
    if (PF.on) {                             /* wait until the set holds this layer */
        pf_request(l);
        pthread_mutex_lock(&PF.mu);
        while (PF.done[pfs] != l) pthread_cond_wait(&PF.cv, &PF.mu);
        pthread_mutex_unlock(&PF.mu);
    }
    const int ne = PF.on ? (PF.nl[l] < PF.n ? PF.nl[l] : PF.n) : 0;
    for (int w = 0; w < nw; w++) {           /* prefetched first (hot, prefetched, streamed: the card order) */
        int i = 0;
        while (i < ne && PF.list[l][i] != want[w]) i++;
        if (i < ne) { pf_i[npf++] = i; gpu_e[ng++] = want[w]; want[w] = -1; }
    }
    for (int w = 0; w < nw; w++) if (want[w] >= 0) { stream_e[nst++] = want[w]; gpu_e[ng++] = want[w]; }
    /* pair lists of the card's experts, in expert order; the skip mask of the host */
    static int ismap[NE];
    for (int e = 0; e < NE; e++) ismap[e] = -1;
    for (int j = 0; j < ng; j++) ismap[gpu_e[j]] = j;
    off[0] = 0;
    for (int j = 0; j < ng; j++) { off[j + 1] = off[j] + cnt[gpu_e[j]]; fill[j] = off[j]; }
    static int pts[SPLIT_PAIRS_MAX];          /* (token, slot) of each card pair */
    for (int i = 0; i < np_all; i++) {
        const int j = ismap[G.hsel[i]];
        G.hskip[i] = 0;
        if (j < 0) continue;
        const int p = fill[j]++;
        G.xrow_h[p] = i / NS; pts[p] = i;
    }
    uint8_t* skip = (uint8_t*)G.vp_h;        /* reuse: T * NS bytes (the card's values come later) */
    static uint8_t skipbuf[SPLIT_PAIRS_MAX];
    skip = skipbuf;
    for (int i = 0; i < np_all; i++) skip[i] = ismap[G.hsel[i]] >= 0;
    /* the pair lists go up on st2: the host has seen this layer's flag, so the chunk's inputs (xq) are on the card; st
       may already run the other pipelined chunk's layer */
    CK(cudaMemcpyAsync(G.xrow_d, G.xrow_h, (size_t)pairs * 4, cudaMemcpyHostToDevice, G.st2));
    cudaEvent_t xr_ev; cudaEventCreateWithFlags(&xr_ev, cudaEventDisableTiming);
    cudaEventRecord(xr_ev, G.st2);
    if (nhot_used) cudaStreamWaitEvent(st, xr_ev, 0);
    /* hot experts on st */
    for (int j = 0; j < nhot_used; j++) {
        const DHot* h = &G.hot_h[G.hotmap_h[l][gpu_e[j]]];
        const int n = off[j + 1] - off[j];
        mx_gemm(st, h->gq, h->gs, FF, D, G.xq, G.xd, D, G.xrow_d + off[j], n, G.gup + (size_t)off[j] * 2 * FF, 2 * FF, 0);
        mx_gemm(st, h->uq, h->us, FF, D, G.xq, G.xd, D, G.xrow_d + off[j], n, G.gup + (size_t)off[j] * 2 * FF, 2 * FF, FF);
        k_act_pairs<<<n, 256, 0, st>>>(G.gup + (size_t)off[j] * 2 * FF, n, G.hqp + (size_t)off[j] * FF, G.hdp + (size_t)off[j] * (FF / QK));
        /* down: the inputs are this expert's own pairs, rows 0 .. n of hq (identity gather) */
        mx_gemm(st, h->dq, h->ds, D, FF, G.hqp + (size_t)off[j] * FF, G.hdp + (size_t)off[j] * (FF / QK), FF,
                                     G.ident_d, n, G.vp + (size_t)off[j] * D, D, 0);
    }
    /* prefetched experts on st2 (the set is loaded: wait for its re-layout), then the set is free for layer l + 2 */
    if (PF.on) {
        cudaStreamWaitEvent(G.st2, PF.ready[pfs], 0);
        const size_t gq = (size_t)FF * (D / QK) * 16, gs = (size_t)FF * (D / QK);
        for (int jj = 0; jj < npf; jj++) {
            const int j = nhot_used + jj, n = off[j + 1] - off[j];
            const uint8_t *q0 = PF.q[pfs][pf_i[jj]], *s0 = PF.sc[pfs][pf_i[jj]];
            mx_gemm(G.st2, q0, s0, FF, D, G.xq, G.xd, D, G.xrow_d + off[j], n, G.gup + (size_t)off[j] * 2 * FF, 2 * FF, 0);
            mx_gemm(G.st2, q0 + gq, s0 + gs, FF, D, G.xq, G.xd, D, G.xrow_d + off[j], n, G.gup + (size_t)off[j] * 2 * FF, 2 * FF, FF);
            k_act_pairs<<<n, 256, 0, G.st2>>>(G.gup + (size_t)off[j] * 2 * FF, n, G.hqp + (size_t)off[j] * FF, G.hdp + (size_t)off[j] * (FF / QK));
            mx_gemm(G.st2, q0 + 2 * gq, s0 + 2 * gs, D, FF, G.hqp + (size_t)off[j] * FF, G.hdp + (size_t)off[j] * (FF / QK), FF,
                                            G.ident_d, n, G.vp + (size_t)off[j] * D, D, 0);
        }
        if (!G.pf_hold) cudaEventRecord(PF.free_[pfs], G.st2);
        if (PF.adapt && !G.pf_hold) {                      /* this chunk's most used experts: the list of layer l for the next chunk */
            static int used[NE];
            for (int e = 0; e < NE; e++) used[e] = 0;
            int k = 0;
            for (; k < PF.n; k++) {
                int best = -1;
                for (int e = 0; e < NE; e++) if (!used[e] && cnt[e] && (best < 0 || cnt[e] > cnt[best])) best = e;
                if (best < 0) break;
                used[best] = 1;
                PF.list[l][k] = best;
            }
            pthread_mutex_lock(&PF.mu); PF.nl[l] = k; pthread_mutex_unlock(&PF.mu);
        }
        if (!G.pf_hold) {
            pf_request((l + 2) % NL);
            pf_request((l + 1) % NL);                /* cold start: the next layer's set (no-op when requested) */
        }
    }
    /* streamed experts on st2: copier thread fills pinned staging, DMA, re-layout, compute */
    pthread_t cth;
    CJ2.l = l; CJ2.n = nst; CJ2.j0 = nhot_used + npf; CJ2.off = off; CJ2.pairs = 0;
    // Keep the first chunk's most-used streamed experts until the second chunk. The last slot serves all misses.
    static const bool reuse_uploads = [] {
        const char* setting = getenv("KINDI_DSV_PREFILL_REUSE_UPLOADS");
        return setting && !strcmp(setting, "1");
    }();
    const bool keep_uploads = reuse_uploads && (G.pf_hold || paired_second);
    constexpr int kept = SPLIT_SLOTS - 1;
    static int retained[kept];
    if (keep_uploads && G.pf_hold) for (int& e : retained) e = -1;
    int reused = 0;
    for (int i = 0; i < nst; i++) {
        const int e = stream_e[i];
        int slot = i % SPLIT_SLOTS, loaded = 0;
        if (keep_uploads) {
            slot = kept;
            if (G.pf_hold && i < kept) {
                retained[i] = e;
                slot = i;
            } else if (paired_second) {
                for (int j = 0; j < kept; j++) if (retained[j] == e) { slot = j; loaded = 1; break; }
            }
        }
        CJ2.e[i] = e; CJ2.slot[i] = slot; CJ2.already_loaded[i] = loaded;
        reused += loaded;
    }
    if (!group_output && pairs && G.d2h_early) {     /* the D2H goes on st2 after the card's last expert */
        if (nst) {
            if (!CJ2.hot_ev) CK(cudaEventCreateWithFlags(&CJ2.hot_ev, cudaEventDisableTiming));
            cudaEventRecord(CJ2.hot_ev, st);
            CJ2.pairs = pairs;
        } else {
            cudaEvent_t eh; cudaEventCreateWithFlags(&eh, cudaEventDisableTiming);
            cudaEventRecord(eh, st); cudaStreamWaitEvent(G.st2, eh, 0); cudaEventDestroy(eh);
            CK(cudaMemcpyAsync(G.vp_h, G.vp, (size_t)pairs * D * 4, cudaMemcpyDeviceToHost, G.st2));
        }
    }
    pthread_t cthx[3];
    if (nst) {
        if (!CJ2.start_ev) {
            CK(cudaEventCreateWithFlags(&CJ2.start_ev, cudaEventDisableTiming));
            for (int u = 0; u < 3; u++) CK(cudaEventCreateWithFlags(&CJ2.done_ev[u], cudaEventDisableTiming));
        }
        cudaEventRecord(CJ2.start_ev, G.st2);
        CJ2.ndone = 0;
        for (int u = 1; u < G.ncopy; u++) pthread_create(&cthx[u], NULL, copier, (void*)(intptr_t)u);
        pthread_create(&cth, NULL, copier, (void*)(intptr_t)0);
    }
    /* the host's pairs meanwhile (the main thread is thread 0 of the expert pool) ... */
    const double t1 = wall();
    int r = 0;
    if (pairs < np_all) r = G.parts(l, T, G.hx, G.hsel, skip, G.hpart_big);
    const double t2 = wall();
    if (nst) {
        pthread_join(cth, NULL);
        for (int u = 1; u < G.ncopy; u++) pthread_join(cthx[u], NULL);
    }
    /* the card's values to the host, into their (token, slot) places; then the combine */
    cudaEvent_t e2; cudaEventCreateWithFlags(&e2, cudaEventDisableTiming);
    cudaEventRecord(e2, G.st2);
    cudaStreamWaitEvent(st, e2, 0);
    if (!group_output && pairs) {
        if (G.d2h_early) CK(cudaStreamSynchronize(G.st2));
        else {
            CK(cudaMemcpyAsync(G.vp_h, G.vp, (size_t)pairs * D * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
        }
        if (!G.combine_alt)
            for (int p = 0; p < pairs; p++) memcpy(G.hpart_big + (size_t)pts[p] * D, G.vp_h + (size_t)p * D, D * 4);
    }
    static int crow[SPLIT_PAIRS_MAX];         /* (token, slot) -> card row, or -1 */
    /* Each group has its own pinned row map. Its next layer flag arrives
       after this kernel has read both the map and the CPU expert rows. */
    int* rows = group_output ? group_output->host_rows : crow;
    if (group_output || G.combine_alt) {
        for (int i = 0; i < np_all; i++) rows[i] = -1;
        for (int p = 0; p < pairs; p++) rows[pts[p]] = p;
    }
    cudaEventDestroy(e2); cudaEventDestroy(xr_ev);
    const double t3 = wall();
    if (!r && group_output) {
        CK(cudaMemcpyAsync(group_output->device_rows, rows, (size_t)np_all * sizeof(*rows), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(group_output->weights, G.hwsel, (size_t)np_all * sizeof(float), cudaMemcpyHostToDevice, st));
        k_group_expert_output<<<dim3(D / 256, T), 256, 0, st>>>(group_output->device_rows, group_output->weights,
                        group_output->cpu_parts, G.vp, group_output->output);
        CK(cudaGetLastError());
        CK(cudaEventRecord(group_output->consumed, st));
        CK(cudaStreamWaitEvent(G.st2, group_output->consumed, 0));  /* wait before reusing G.vp */
    } else if (!r) {
        r = G.combine_alt ? G.combine_alt(T, G.hwsel, G.hpart_big, crow, G.vp_h, G.hmo)
                          : G.combine(T, G.hwsel, G.hpart_big, G.hmo);
    }
    G.sp_cpu += t2 - t1; G.sp_wait += t3 - t2; G.sp_gpu += t1 - t0; G.sp_n++; G.sp_gpairs += pairs; G.sp_pairs += np_all;
    G.sp_prefetched += npf; G.sp_streamed += nst - reused; G.sp_reused += reused;
    if (getenv("KINDI_SPLIT_LOG") && G.sp_n % 40 == 0)
        fprintf(stderr, "dsv41_gpu split: %ld layer chunks, card pairs %.1f%%, host experts %.1f ms, wait for card %.1f ms, setup %.1f ms per layer chunk (last: %d hot + %d prefetched + %d streamed, totals %ld prefetched + %ld streamed + %ld reused)\n",
                G.sp_n, 100.0 * G.sp_gpairs / G.sp_pairs, G.sp_cpu * 1e3 / G.sp_n, G.sp_wait * 1e3 / G.sp_n,
                G.sp_gpu * 1e3 / G.sp_n, nhot_used, npf, nst - reused, G.sp_prefetched, G.sp_streamed, G.sp_reused);
    return r;
}

/* the host's part of layer l's routed experts: all of them, or the uncached slots when the hot path is on */
static int host_experts(int l, int T, dg_moe_fn moe, bool paired_second = false,
                        const GroupExpertOutput* group_output = NULL) {
    if (G.split && T > HOTT && G.combine) return host_experts_split(l, T, paired_second, group_output);
    if (G.nhot && T <= HOTT) {
        int any = 0;
        for (int i = 0; i < T * NS; i++) { G.hskip[i] = G.hotmap_h[l][G.hsel[i]] >= 0; any |= !G.hskip[i]; G.hhit += G.hskip[i]; }
        G.hslot += T * NS;
        return any ? G.parts(l, T, G.hx, G.hsel, G.hskip, G.hparts) : 0;
    }
    return moe(l, T, G.hx, G.hsel, G.hwsel, G.hmo);
}

static void wait_flag(int l) {
    const int want = G.seq * 64 + l;
    while (*G.hflag != want) {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }
}

/* KINDI_DSV_PPROF=1: where a prompt chunk's time goes (forwards of more than HOTT tokens; measurement only, no value
   changes). Host clock: waiting for the card's layer flags, the host-expert step (host_experts, which includes the
   split's card experts and its wait for them), the rest. Card clock (events on st): every layer_b + next layer_a
   segment (the dense layers and attention, with no host work queued between). Printed per forward call. */
static struct { int on; cudaEvent_t ev[2][NL + 1][2]; int nev[2]; double wait, host, wall; long tok; double sp0[3]; } PP = {-1};
static void pp_mark(int c, int k, int which) { if (PP.on == 1 && k <= NL) cudaEventRecord(PP.ev[c][k][which], st); }
static void pp_begin(void) {
    if (PP.on < 0) {
        PP.on = getenv("KINDI_DSV_PPROF") && atoi(getenv("KINDI_DSV_PPROF")) != 0;
        if (PP.on)
            for (int c = 0; c < 2; c++) for (int k = 0; k <= NL; k++) for (int w = 0; w < 2; w++) cudaEventCreate(&PP.ev[c][k][w]);
    }
    PP.wait = PP.host = 0; PP.wall = wall(); PP.sp0[0] = G.sp_cpu; PP.sp0[1] = G.sp_wait; PP.sp0[2] = G.sp_gpu;
}
static void pp_end(int T, int nchunks) {
    if (PP.on != 1) return;
    cudaStreamSynchronize(st);
    double card = 0;
    for (int c = 0; c < nchunks; c++)
        for (int k = 0; k <= NL; k++) { float ms = 0; if (cudaEventElapsedTime(&ms, PP.ev[c][k][0], PP.ev[c][k][1]) == cudaSuccess) card += ms; }
    cudaGetLastError();
    const double w = wall() - PP.wall;
    fprintf(stderr, "dsv41 pprof: %d x %d tokens %.0f ms (%.1f tok/s) | host: wait for card flags %.0f, expert step %.0f "
            "[CPU experts %.0f, wait for card experts %.0f, split setup + card hot %.0f], other %.0f | card dense+attention %.0f ms\n",
            nchunks, T, w * 1e3, nchunks * T / w, PP.wait * 1e3, PP.host * 1e3, (G.sp_cpu - PP.sp0[0]) * 1e3,
            (G.sp_wait - PP.sp0[1]) * 1e3, (G.sp_gpu - PP.sp0[2]) * 1e3, (w - PP.wait - PP.host) * 1e3, card);
}
static inline void pp_wait_flag(int l) { const double t = PP.on == 1 ? wall() : 0; wait_flag(l); if (PP.on == 1) PP.wait += wall() - t; }

/* the decode graphs (T = 1, logits of the token), captured on first use and when the flags change */
static int capture_segments(int flags, size_t o_eq, size_t o_ed, size_t o_csl, size_t o_lg) {
    for (int i = 0; i <= NL; i++) {
        if (G.seg_ok) cudaGraphExecDestroy(G.seg[i]);
    }
    G.seg_ok = 0;
    if (att_scratch_ensure(flags)) return -1;
    G.graphing = 1;
    for (int i = 0; i <= NL; i++) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        if (i == 0) k_embed<<<dim3(D / 256, 1), 256, 0, st>>>((const float*)(G.din + (size_t)2 * RD * 4), G.h, G.pre);
        else layer_b(i - 1, 1, NULL);
        if (i < NL) layer_a(i, 1, 0, flags, o_eq, o_ed, o_csl, o_lg, 1);
        else { head_d(1, 1); head_part(0, 1); }
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&G.seg[i], g, 0));
        cudaGraphDestroy(g);
    }
    G.graphing = 0;
    G.seg_ok = 1; G.seg_flags = flags;
    return 0;
}

/* One forward of T tokens at positions pos.. (the host keeps the token map, the engram rows and the RoPE tables):
   cs [T][2 RD] (window, compressed), emb [T][D] dequantized embeddings, eq/ed [2][T][6144] engram rows (Q8),
   cs_lat [NL][T][RD] and latg [NL][T] the latents each kv source layer completes (nlat [NL]). moe(l, ...) computes the
   routed experts on the host. logits: [nlog][VOCAB] for the last nlog tokens (nlog 0: none). dbg: when not NULL,
   h after every layer [NL][T][HC][D]. A single decode token (T = 1, nlog = 1, no dbg) replays CUDA graphs when
   KINDI_DSV_GRAPH is not 0. */
/* Two prompt chunks in a pipeline (dg_forward2): the card runs chunk B's layer l while the host computes chunk A's
   layer-l experts, and chunk A's layer l + 1 while the host computes B's. B's attention at layer l reads A's caches of
   layer l, written before on the same stream. Each chunk has its own activations and hand-off buffers (a context,
   swapped into G); the kernels and the experts are those of two dg_forward calls, so the bits are the same. */
typedef struct {
    float *h, *pre, *apre, *post, *comb, *x, *fo, *mo, *mainh, *wsel, *hx, *hmo, *hwsel, *dhx, *dhmo, *dhwsel;
    int8_t* xq; float* xd; int *sel, *hsel, *dhsel, *ctl, *dflag, seq;
    uint8_t *din, *hin; volatile int* hflag;
    float* hpart_big; uint8_t* hskip;
    uint8_t* cand;                /* the indexer's block candidates (made at one layer, used by the later ones) */
    float* ekv_e[2];              /* the early engram projections (layer_a of the previous layer makes them) */
    int *topk[NL], *ntop[NL];     /* the indexer source layers' selections (used by the layers that share them) */
} PipeCtx;
#define DG_KMAX 8                  /* prompt chunks per layer-major forward (dg_forwardK) */
static PipeCtx PC[DG_KMAX];
static int pc_cur = 0;
static void pc_save(PipeCtx* c) {
    c->h = G.h; c->pre = G.pre; c->apre = G.apre; c->post = G.post; c->comb = G.comb; c->x = G.x; c->fo = G.fo;
    c->mo = G.mo; c->mainh = G.mainh; c->wsel = G.wsel; c->hx = G.hx; c->hmo = G.hmo; c->hwsel = G.hwsel;
    c->dhx = G.dhx; c->dhmo = G.dhmo; c->dhwsel = G.dhwsel; c->xq = G.xq; c->xd = G.xd; c->sel = G.sel;
    c->hsel = G.hsel; c->dhsel = G.dhsel; c->ctl = G.ctl; c->dflag = G.dflag; c->seq = G.seq; c->din = G.din;
    c->hin = G.hin; c->hflag = G.hflag; c->hpart_big = G.hpart_big; c->hskip = G.hskip; c->cand = G.cand;
    c->ekv_e[0] = G.ekv_e[0]; c->ekv_e[1] = G.ekv_e[1];
    for (int l = 0; l < NL; l++) { c->topk[l] = G.L[l].topk; c->ntop[l] = G.L[l].ntop; }
}
static void pc_load(const PipeCtx* c) {
    G.h = c->h; G.pre = c->pre; G.apre = c->apre; G.post = c->post; G.comb = c->comb; G.x = c->x; G.fo = c->fo;
    G.mo = c->mo; G.mainh = c->mainh; G.wsel = c->wsel; G.hx = c->hx; G.hmo = c->hmo; G.hwsel = c->hwsel;
    G.dhx = c->dhx; G.dhmo = c->dhmo; G.dhwsel = c->dhwsel; G.xq = c->xq; G.xd = c->xd; G.sel = c->sel;
    G.hsel = c->hsel; G.dhsel = c->dhsel; G.ctl = c->ctl; G.dflag = c->dflag; G.seq = c->seq; G.din = c->din;
    G.hin = c->hin; G.hflag = c->hflag; G.hpart_big = c->hpart_big; G.hskip = c->hskip; G.cand = c->cand;
    G.ekv_e[0] = c->ekv_e[0]; G.ekv_e[1] = c->ekv_e[1];
    for (int l = 0; l < NL; l++) { G.L[l].topk = c->topk[l]; G.L[l].ntop = c->ntop[l]; }
}
static void pc_use(int i) {
    if (i == pc_cur) return;
    pc_save(&PC[pc_cur]);
    pc_load(&PC[i]);
    pc_cur = i;
}
/* the buffers of contexts 1 .. n - 1 (once each; context 0 is G's own) */
static int pc_alloc(PipeCtx* c) {
    const size_t T = G.tmax;
    const int share_mainh = c != &PC[1];      /* contexts 2 ..: the DSpark rows (mainh) are read from context 0 only */
    *c = PC[0];
    c->h = (float*)dz(T * HC * D * 4); c->pre = (float*)dz(T * HC * 4); c->apre = (float*)dz(T * HC * 4);
    c->post = (float*)dz(T * HC * 4); c->comb = (float*)dz(T * 16 * 4);
    /* x (layer_a's FFN input, copied to the host in stream order) and mo (layer_b's routed sum) are used within one
       layer step: contexts 2 .. share context 1's */
    c->x = share_mainh ? PC[1].x : (float*)dz(T * D * 4);
    c->fo = (float*)dz(T * D * 4); c->mo = share_mainh ? PC[1].mo : (float*)dz(T * D * 4);
    c->mainh = share_mainh ? PC[1].mainh : (float*)dz(T * 3 * D * 4);
    c->wsel = (float*)dz(T * NS * 4); c->sel = (int*)dz(T * NS * 4);
    c->xq = (int8_t*)dz(T * D); c->xd = (float*)dz(T * D / QK * 4);
    c->din = (uint8_t*)dz(G.incap);
    c->cand = (uint8_t*)dz(T * G.cands);
    for (int e = 0; e < 2; e++) c->ekv_e[e] = (float*)dz((size_t)HOTT * (HC + 1) * D * 4);
    for (int l = 0; l < NL; l++)
        if (PC[0].topk[l]) { c->topk[l] = (int*)dz(T * ITOPK * 4); c->ntop[l] = (int*)dz(T * 4); }
    if (!c->h || !c->din || !c->mainh || !c->xd || !c->cand) return -1;
    CK(cudaMallocHost(&c->hin, G.incap));
    CK(cudaHostAlloc((void**)&c->hx, T * D * 4, cudaHostAllocMapped)); CK(cudaHostAlloc((void**)&c->hmo, T * D * 4, cudaHostAllocMapped));
    CK(cudaHostAlloc((void**)&c->hsel, T * NS * 4, cudaHostAllocMapped)); CK(cudaHostAlloc((void**)&c->hwsel, T * NS * 4, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&c->dhx, c->hx, 0)); CK(cudaHostGetDevicePointer((void**)&c->dhmo, c->hmo, 0));
    CK(cudaHostGetDevicePointer((void**)&c->dhsel, c->hsel, 0)); CK(cudaHostGetDevicePointer((void**)&c->dhwsel, c->hwsel, 0));
    CK(cudaHostAlloc((void**)&c->hflag, 64, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&c->dflag, (void*)c->hflag, 0));
    *c->hflag = -1;
    if (G.split) {
        CK(cudaMallocHost(&c->hpart_big, T * NS * D * 4));
        c->hskip = (uint8_t*)malloc(T * NS);
    }
    return 0;
}
static int pc_n = 1, pc_failed = 0;
static size_t pc_meas = 0;                   /* context 2+'s VRAM measured from context 1's allocation (0: not yet) */
static size_t pc_bytes(void) {               /* one context's VRAM (pc_alloc's buffers; contexts 2 .. share mainh, x, mo) */
    if (pc_meas) return pc_meas;
    const size_t T = G.tmax;
    size_t b = T * HC * D * 4 + 3 * T * HC * 4 + T * 16 * 4 + 1 * T * D * 4 + 2 * T * NS * 4 + T * D +
               T * D / QK * 4 + G.incap + T * G.cands + 2 * (size_t)HOTT * (HC + 1) * D * 4;
    for (int l = 0; l < NL; l++) if (PC[0].topk[l]) b += T * ITOPK * 4 + T * 4;
    return b;
}
/* contexts 1 .. n - 1. -1 (nothing allocated) when the card's free VRAM cannot hold them with 32 MB to spare; a
   larger K refused once leaves the smaller counts (n = 2: the pairs path) working */
static int pc_init_n(int n) {
    if (n > DG_KMAX) return -1;
    if (n <= pc_n) return 0;
    if (pc_failed && n >= pc_failed) return -1;
    if (pc_n == 1) {
        /* context 1 (the pairs path's) first, alone: its measured size (less the buffers contexts 2.. share) sizes the rest */
        pc_save(&PC[0]);
        size_t f0 = 0, f1 = 0, t0 = 0;
        cudaMemGetInfo(&f0, &t0);
        if (f0 < pc_bytes() + (size_t)G.tmax * 5 * D * 4 + ((size_t)32 << 20) || pc_alloc(&PC[1])) {
            pc_failed = 2;
            fprintf(stderr, "dsv41_gpu: no VRAM for prompt context 1\n");
            return -1;
        }
        pc_n = 2;
        cudaMemGetInfo(&f1, &t0);
        const size_t own = (size_t)G.tmax * 5 * D * 4;   /* context 1's own mainh, x and mo */
        if (f0 > f1 + own) pc_meas = f0 - f1 - own;
        if (n <= pc_n) return 0;
    }
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    if (fr < (size_t)(n - pc_n) * pc_bytes() + (pc_n < 2 ? (size_t)G.tmax * 5 * D * 4 : 0) + ((size_t)32 << 20)) {
        pc_failed = n;
        fprintf(stderr, "dsv41_gpu: %d prompt contexts: %.0f MB of VRAM free, %.0f MB needed with 32 MB kept\n", n,
                fr / 1048576.0, ((double)(n - pc_n) * pc_bytes() + (32 << 20)) / 1048576.0);
        return -1;
    }
    for (; pc_n < n; pc_n++)
        if (pc_alloc(&PC[pc_n])) { pc_failed = pc_n + 1; fprintf(stderr, "dsv41_gpu: no VRAM for prompt context %d\n", pc_n); return -1; }
    return 0;
}
/* the second context's buffers (once) */
static int pc_init(void) { return pc_init_n(2); }
/* inputs of one chunk into its context: the upload layout of dg_forward */
typedef struct { const float *cs, *emb; const int8_t* eq; const float *ed, *cs_lat; const int *latg, *nlat; } DgIn;
static int pc_upload(int pos, int T, const DgIn* in, size_t* oo) {
    size_t o_cs = 0, o_emb = o_cs + (size_t)T * 2 * RD * 4, o_eq = o_emb + (size_t)T * D * 4;
    size_t neq = (size_t)2 * T * ENG_COLS * ENG_HD, o_ed = o_eq + ((neq + 255) & ~(size_t)255);
    size_t o_csl = o_ed + ((neq / QK * 4 + 255) & ~(size_t)255), o_lg = o_csl + (size_t)NL * T * RD * 4;
    size_t o_ctl = o_lg + (((size_t)NL * T * 4 + 255) & ~(size_t)255);
    size_t tot = o_ctl + 256;
    memcpy(G.hin + o_cs, in->cs, (size_t)T * 2 * RD * 4);
    memcpy(G.hin + o_emb, in->emb, (size_t)T * D * 4);
    memcpy(G.hin + o_eq, in->eq, neq);
    memcpy(G.hin + o_ed, in->ed, neq / QK * 4);
    memcpy(G.hin + o_csl, in->cs_lat, (size_t)NL * T * RD * 4);
    memcpy(G.hin + o_lg, in->latg, (size_t)NL * T * 4);
    int* hctl = (int*)(G.hin + o_ctl);
    hctl[0] = pos;
    for (int l = 0; l < NL; l++) hctl[1 + l] = in->nlat[l];
    G.seq = (G.seq + 2) & 0xffffff;          /* distinct from the other context's sequence */
    hctl[1 + NL] = G.seq;
    G.ctl = (int*)(G.din + o_ctl);
    CK(cudaMemcpyAsync(G.din, G.hin, tot, cudaMemcpyHostToDevice, st));
    oo[0] = o_eq; oo[1] = o_ed; oo[2] = o_csl; oo[3] = o_lg; oo[4] = o_emb;
    return 0;
}

/* KINDI_DSV_TPROF=1: host-clock split of every forward of <= 8 tokens (graph and non-graph): the card's segments
   (from the end of the previous host work to the layer's completion flag: launch + layer_b(l - 1) + layer_a(l)),
   the host experts, the head (last launch to logits), by T; printed every 256 forwards and by dg_tprof_print() */
static struct { int on; double seg[9], host[9], head[9], up[9]; long n[9]; long tot; } TP = {-1};
extern "C" void dg_tprof_print(void) {
    if (TP.on != 1) return;
    for (int t = 1; t <= 8; t++) {
        if (!TP.n[t]) continue;
        double n = (double)TP.n[t];
        fprintf(stderr, "dsv41_gpu tprof T=%d: %ld forwards, ms per forward: upload %.2f, card segments %.2f, host experts %.2f, "
                "head %.2f (sum %.2f)\n", t, TP.n[t], TP.up[t] * 1e3 / n, TP.seg[t] * 1e3 / n, TP.host[t] * 1e3 / n,
                TP.head[t] * 1e3 / n, (TP.up[t] + TP.seg[t] + TP.host[t] + TP.head[t]) * 1e3 / n);
    }
}

int dg_forward(int pos, int T, int flags, const float* cs, const float* emb, const int8_t* eq, const float* ed,
               const float* cs_lat, const int* latg, const int* nlat, dg_moe_fn moe, float* logits, int nlog, float* dbg) {
    if (TP.on < 0) { TP.on = getenv("KINDI_DSV_TPROF") && atoi(getenv("KINDI_DSV_TPROF")) != 0; if (TP.on) atexit(dg_tprof_print); }
    const int tp = TP.on == 1 && T <= 8;
    double tp0 = tp ? wall() : 0, tpa = 0, tpb = 0;
    pc_use(0);
    if (T < 1 || T > G.tmax || pos + T > G.cap) return -1;
    static int use_graph = -1;
    if (use_graph < 0) use_graph = !getenv("KINDI_DSV_GRAPH") || atoi(getenv("KINDI_DSV_GRAPH")) != 0;
    int graph = use_graph && T == 1 && nlog == 1 && !dbg;
    /* one upload of the inputs; for the graphs the layout is the one of T = 1 */
    size_t o_cs = 0, o_emb = o_cs + (size_t)T * 2 * RD * 4, o_eq = o_emb + (size_t)T * D * 4;
    size_t neq = (size_t)2 * T * ENG_COLS * ENG_HD, o_ed = o_eq + ((neq + 255) & ~(size_t)255);
    size_t o_csl = o_ed + ((neq / QK * 4 + 255) & ~(size_t)255), o_lg = o_csl + (size_t)NL * T * RD * 4;
    size_t o_ctl = o_lg + (((size_t)NL * T * 4 + 255) & ~(size_t)255);
    size_t tot = o_ctl + 256;
    memcpy(G.hin + o_cs, cs, (size_t)T * 2 * RD * 4);
    memcpy(G.hin + o_emb, emb, (size_t)T * D * 4);
    memcpy(G.hin + o_eq, eq, neq);
    memcpy(G.hin + o_ed, ed, neq / QK * 4);
    memcpy(G.hin + o_csl, cs_lat, (size_t)NL * T * RD * 4);
    memcpy(G.hin + o_lg, latg, (size_t)NL * T * 4);
    int* hctl = (int*)(G.hin + o_ctl);
    hctl[0] = pos;
    for (int l = 0; l < NL; l++) hctl[1 + l] = nlat[l];
    G.seq = (G.seq + 1) & 0xffffff;
    hctl[1 + NL] = G.seq;
    G.ctl = (int*)(G.din + o_ctl);
    CK(cudaMemcpyAsync(G.din, G.hin, tot, cudaMemcpyHostToDevice, st));
    if (tp) { tpa = wall(); TP.up[T] += tpa - tp0; }
    if (graph) {
        if (!G.seg_ok || G.seg_flags != flags) if (capture_segments(flags, o_eq, o_ed, o_csl, o_lg)) return -4;
        for (int i = 0; i <= NL; i++) {
            CK(cudaGraphLaunch(G.seg[i], st));
            if (i == NL) break;
            wait_flag(i);
            if (tp) { tpb = wall(); TP.seg[T] += tpb - tpa; }
            if (host_experts(i, 1, moe)) return -2;
            if (tp) { tpa = wall(); TP.host[T] += tpa - tpb; }
        }
        CK(cudaStreamSynchronize(st));
        memcpy(logits, G.hlog, (size_t)VOCAB * 4);
        if (tp) TP.head[T] += wall() - tpa;
    } else {
        const int pp = T > HOTT;
        if (pp) pp_begin();
        k_embed<<<dim3(D / 256, T), 256, 0, st>>>((const float*)(G.din + o_emb), G.h, G.pre);
        for (int l = 0; l < NL; l++) {
            if (pp) pp_mark(0, l, 0);
            if (l && layer_b(l - 1, T, dbg)) return -3;
            if (layer_a(l, T, pos, flags, o_eq, o_ed, o_csl, o_lg, nlat[l])) return -3;
            if (pp) pp_mark(0, l, 1);
            double h0 = G.prof ? wall() : 0;
            if (pp) pp_wait_flag(l); else wait_flag(l);
            double h1 = G.prof ? wall() : 0;
            if (tp) { tpb = wall(); TP.seg[T] += tpb - tpa; }
            const double th = pp && PP.on == 1 ? wall() : 0;
            if (host_experts(l, T, moe)) return -2;
            if (pp && PP.on == 1) PP.host += wall() - th;
            if (tp) { tpa = wall(); TP.host[T] += tpa - tpb; }
            if (G.prof && T == 1) { G.hwait += h1 - h0; G.hmoe += wall() - h1; }
        }
        if (pp) pp_mark(0, NL, 0);
        if (layer_b(NL - 1, T, dbg)) return -3;
        if (pp) pp_mark(0, NL, 1);
        if (nlog > 0) {
            head_d(T, nlog);
            for (int a = 0; a < nlog; a += 8) {
                int n = nlog - a < 8 ? nlog - a : 8;
                head_part(a, n);
                CK(cudaStreamSynchronize(st));
                memcpy(logits + (size_t)a * VOCAB, G.hlog, (size_t)n * VOCAB * 4);
            }
        }
        CK(cudaStreamSynchronize(st));
        if (pp) pp_end(T, 1);
        if (tp) TP.head[T] += wall() - tpa;
        if (G.prof && T == 1) {
            for (int l = 0; l < NL; l++)
                for (int k = 0; k < 11; k++) {
                    float ms = 0;
                    cudaEventElapsedTime(&ms, G.pev[l][k], G.pev[l][k + 1]);
                    G.pt[k] += ms;
                }
            if (++G.pn % 16 == 0) {
                fprintf(stderr, "dsv41_gpu prof (ms per token, %ld tokens): host wait %.2f, host experts %.2f, hot hits %.1f%% |",
                        G.pn, G.hwait * 1e3 / G.pn, G.hmoe * 1e3 / G.pn, G.hslot ? 100.0 * G.hhit / G.hslot : 0.0);
                for (int k = 0; k < 11; k++) fprintf(stderr, " %s %.2f", PNAME[k], G.pt[k] / G.pn);
                fprintf(stderr, "\n");
            }
        }
    }
    if (tp) { TP.n[T]++; if (++TP.tot % 256 == 0) dg_tprof_print(); }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "dsv41_gpu: %s\n", cudaGetErrorString(e)); return -3; }
    return 0;
}

/* chunks A (positions pos .. pos + T - 1) and B (pos + T .. pos + 2T - 1); logits of B's last token if nlog. After
   it, G holds B's activations (B runs in context 0, A in context 1; the DSpark push reads B's rows). */
int dg_forward2(int pos, int T, int flags, const DgIn* inA, const DgIn* inB, dg_moe_fn moe, float* logits, int nlog) {
    if (T <= HOTT || T > G.tmax || pos + 2 * T > G.cap || pc_init()) return -1;
    pp_begin();
    size_t oa[5], ob[5];
    pc_use(1); if (pc_upload(pos, T, inA, oa)) return -1;
    k_embed<<<dim3(D / 256, T), 256, 0, st>>>((const float*)(G.din + oa[4]), G.h, G.pre);
    pc_use(0); if (pc_upload(pos + T, T, inB, ob)) return -1;
    k_embed<<<dim3(D / 256, T), 256, 0, st>>>((const float*)(G.din + ob[4]), G.h, G.pre);
    pc_use(1); pp_mark(1, 0, 0); if (layer_a(0, T, pos, flags, oa[0], oa[1], oa[2], oa[3], inA->nlat[0])) return -3; pp_mark(1, 0, 1);
    pc_use(0); pp_mark(0, 0, 0); if (layer_a(0, T, pos + T, flags, ob[0], ob[1], ob[2], ob[3], inB->nlat[0])) return -3; pp_mark(0, 0, 1);
    for (int l = 0; l < NL; l++) {
        pc_use(1);
        pp_wait_flag(l);
        G.pf_hold = 1;
        double th = PP.on == 1 ? wall() : 0;
        const int r = host_experts(l, T, moe);
        if (PP.on == 1) PP.host += wall() - th;
        G.pf_hold = 0;
        if (r) return -2;
        pp_mark(1, l + 1, 0);
        if (layer_b(l, T, NULL)) return -3;
        if (l + 1 < NL && layer_a(l + 1, T, pos, flags, oa[0], oa[1], oa[2], oa[3], inA->nlat[l + 1])) return -3;
        pp_mark(1, l + 1, 1);
        pc_use(0);
        pp_wait_flag(l);
        th = PP.on == 1 ? wall() : 0;
        if (host_experts(l, T, moe, true)) return -2;
        if (PP.on == 1) PP.host += wall() - th;
        pp_mark(0, l + 1, 0);
        if (layer_b(l, T, NULL)) return -3;
        if (l + 1 < NL && layer_a(l + 1, T, pos + T, flags, ob[0], ob[1], ob[2], ob[3], inB->nlat[l + 1])) return -3;
        pp_mark(0, l + 1, 1);
    }
    if (nlog > 0) {
        head_d(T, 1);
        head_part(0, 1);
        CK(cudaStreamSynchronize(st));
        memcpy(logits, G.hlog, (size_t)VOCAB * 4);
    }
    CK(cudaStreamSynchronize(st));            /* B ran in context 0: G holds its state (DSpark push, next forward) */
    pp_end(T, 2);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "dsv41_gpu: %s\n", cudaGetErrorString(e)); return -3; }
    return 0;
}

/* K prompt chunks of T tokens (K even, 4 .. DG_KMAX), layer-major in two groups (P5 lever 1, KINDI_DSV_LM): chunks
   0 .. K/2 - 1 (group 0) and K/2 .. K - 1 (group 1). At every layer the host computes the routed experts of a whole
   group at once (K/2 x T tokens: every expert's weights are read once for the group, not once per chunk), while the
   card runs the other group's layer, as dg_forward2 does with single chunks. Chunk i runs in context i + 1, the last
   chunk in context 0 (G holds its state afterwards, as after dg_forward2). For the group's host step the chunks' D2H /
   H2D hand-off copies go to slices of one group buffer (x, sel, wsel, mo: contiguous over the group) and the split's
   per-group buffers (pair lists, card values) are sized for the group. The card's share of a group is a function of the
   group's tokens, so the bits depend on K (not on timing). */
static struct {
    int k, gt;                    /* K and the group's tokens it was sized for */
    float *hx[2], *hmo[2], *hwsel[2], *hpart[2], *xd[2];
    int* hsel[2];
    int8_t* xq[2];                /* the group's Q8 expert inputs on the card (the split's card experts gather from it) */
    uint8_t* hskip[2];
    /* the split's card-side pair buffers for a group (G.pmax etc. swapped in for the call) */
    int pmax, shared, *xrow_d, *ident_d, *xrow_h;
    float *gup, *vp, *hdp, *vp_h;
    int8_t* hqp;
    GroupExpertOutput combine[2];
} GK;
static void gk_combine_free(void) {
    if (GK.combine[0].device_rows) cudaFree(GK.combine[0].device_rows);
    if (GK.combine[0].weights) cudaFree(GK.combine[0].weights);
    if (GK.combine[0].output) cudaFree(GK.combine[0].output);
    if (GK.combine[0].consumed) cudaEventDestroy(GK.combine[0].consumed);
    for (auto& group : GK.combine) {
        if (group.host_rows) cudaFreeHost(group.host_rows);
        group = {};
    }
}
static void gk_combine_init(int gt) {
    const char* setting = getenv("KINDI_DSV_GROUP_EXPERT_GPU_SUM");
    if (!G.split || !G.combine || !setting || strcmp(setting, "1")) return;
    const size_t entries = (size_t)gt * NS;
    auto& first = GK.combine[0];
    auto& second = GK.combine[1];
    float* mapped_parts[2] = {};
    first.device_rows = (int*)dz(entries * sizeof(int));
    first.weights = (float*)dz(entries * sizeof(float));
    first.output = (float*)dz((size_t)gt * D * sizeof(float));
    if (!first.device_rows || !first.weights || !first.output ||
        cudaEventCreateWithFlags(&first.consumed, cudaEventDisableTiming) != cudaSuccess ||
        cudaHostGetDevicePointer((void**)&mapped_parts[0], GK.hpart[0], 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**)&mapped_parts[1], GK.hpart[1], 0) != cudaSuccess ||
        cudaMallocHost(&first.host_rows, entries * sizeof(int)) != cudaSuccess ||
        cudaMallocHost(&second.host_rows, entries * sizeof(int)) != cudaSuccess) {
        gk_combine_free();
        cudaGetLastError();
        fprintf(stderr, "dsv41_gpu: using host expert sum, GPU group buffers unavailable\n");
        return;
    }
    first.cpu_parts = mapped_parts[0];
    second.cpu_parts = mapped_parts[1];
    second.device_rows = first.device_rows;
    second.weights = first.weights;
    second.output = first.output;
    second.consumed = first.consumed;
    fprintf(stderr, "dsv41_gpu: layer-major expert sums on GPU\n");
}
static void gk_free(void) {                  /* a failed gk_init gives back what it took (the card stays usable) */
    gk_combine_free();
    for (int g = 0; g < 2; g++) {
        if (GK.hx[g]) cudaFreeHost(GK.hx[g]);
        if (GK.hmo[g]) cudaFreeHost(GK.hmo[g]);
        if (GK.hwsel[g]) cudaFreeHost(GK.hwsel[g]);
        if (GK.hsel[g]) cudaFreeHost(GK.hsel[g]);
        if (GK.hpart[g]) cudaFreeHost(GK.hpart[g]);
        if (GK.xq[g]) cudaFree(GK.xq[g]);
        if (GK.xd[g]) cudaFree(GK.xd[g]);
        free(GK.hskip[g]);
    }
    if (!GK.shared) {
        if (GK.xrow_d) cudaFree(GK.xrow_d);
        if (GK.ident_d) cudaFree(GK.ident_d);
        if (GK.gup) cudaFree(GK.gup);
        if (GK.vp) cudaFree(GK.vp);
        if (GK.hqp) cudaFree(GK.hqp);
        if (GK.hdp) cudaFree(GK.hdp);
        if (GK.xrow_h) cudaFreeHost(GK.xrow_h);
        if (GK.vp_h) cudaFreeHost(GK.vp_h);
    }
    memset(&GK, 0, sizeof GK);
    cudaGetLastError();
}
static int gk_init(int K, int T) {
    (void)T;
    const int gt = K / 2 * G.tmax;                    /* sized for full chunks (a tail group's are shorter) */
    static int failed = 0;
    if (GK.k == K && gt <= GK.gt) return 0;          /* (a tail group of shorter chunks uses the same buffers) */
    if (GK.k || failed) return -1;               /* one K per process (the buffers stay); no retry after a failure */
    failed = 1;
#define GK_TRY(x) do { if ((x) != cudaSuccess) goto fail; } while (0)
    for (int g = 0; g < 2; g++) {
        GK_TRY(cudaMallocHost(&GK.hx[g], (size_t)gt * D * 4)); GK_TRY(cudaMallocHost(&GK.hmo[g], (size_t)gt * D * 4));
        GK_TRY(cudaMallocHost(&GK.hwsel[g], (size_t)gt * NS * 4)); GK_TRY(cudaMallocHost(&GK.hsel[g], (size_t)gt * NS * 4));
        GK.xq[g] = (int8_t*)dz((size_t)gt * D); GK.xd[g] = (float*)dz((size_t)gt * D / QK * 4);
        if (!GK.xq[g] || !GK.xd[g]) goto fail;
        if (G.split) {
            GK_TRY(cudaMallocHost(&GK.hpart[g], (size_t)gt * NS * D * 4));
            GK.hskip[g] = (uint8_t*)malloc((size_t)gt * NS);
        }
    }
    if (G.split) {
        GK.pmax = (int)((double)gt * NS * split_pmax_frac());
        if (GK.pmax <= G.pmax_alloc) {           /* G's own buffers are sized for the group: use them */
            GK.shared = 1;
            GK.xrow_d = G.xrow_d; GK.ident_d = G.ident_d; GK.xrow_h = G.xrow_h; GK.gup = G.gup; GK.vp = G.vp;
            GK.hqp = G.hqp; GK.hdp = G.hdp; GK.vp_h = G.vp_h;
        } else {
        GK.xrow_d = (int*)dz((size_t)GK.pmax * 4); GK.ident_d = (int*)dz((size_t)GK.pmax * 4);
        GK.gup = (float*)dz((size_t)GK.pmax * 2 * FF * 4); GK.vp = (float*)dz((size_t)GK.pmax * D * 4);
        GK.hqp = (int8_t*)dz((size_t)GK.pmax * FF); GK.hdp = (float*)dz((size_t)GK.pmax * FF / QK * 4);
        if (!GK.xrow_d || !GK.ident_d || !GK.gup || !GK.vp || !GK.hqp || !GK.hdp) goto fail;
        {
            int* id = (int*)malloc((size_t)GK.pmax * 4);
            for (int i = 0; i < GK.pmax; i++) id[i] = i;
            const cudaError_t e = cudaMemcpy(GK.ident_d, id, (size_t)GK.pmax * 4, cudaMemcpyHostToDevice);
            free(id);
            GK_TRY(e);
        }
        GK_TRY(cudaMallocHost(&GK.xrow_h, (size_t)GK.pmax * 4));
        GK_TRY(cudaMallocHost(&GK.vp_h, (size_t)GK.pmax * D * 4));
        }
    }
#undef GK_TRY
    gk_combine_init(gt);
    GK.k = K; GK.gt = gt;
    failed = 0;
    return 0;
fail:
    fprintf(stderr, "dsv41_gpu: no memory for the layer-major group buffers (K=%d): reading by pairs\n", K);
    gk_free();
    return -1;
}
/* the split's pair buffers: the group's (on) or the chunk's own (off) */
static struct { int pmax, *xrow_d, *ident_d, *xrow_h; float *gup, *vp, *hdp, *vp_h; int8_t* hqp; } GK_SAVE;
static void gk_split_bufs(int on) {
    if (!G.split) return;
    if (on) {
        GK_SAVE.pmax = G.pmax; GK_SAVE.xrow_d = G.xrow_d; GK_SAVE.ident_d = G.ident_d; GK_SAVE.xrow_h = G.xrow_h;
        GK_SAVE.gup = G.gup; GK_SAVE.vp = G.vp; GK_SAVE.hdp = G.hdp; GK_SAVE.vp_h = G.vp_h; GK_SAVE.hqp = G.hqp;
        G.pmax = GK.pmax; G.xrow_d = GK.xrow_d; G.ident_d = GK.ident_d; G.xrow_h = GK.xrow_h;
        G.gup = GK.gup; G.vp = GK.vp; G.hdp = GK.hdp; G.vp_h = GK.vp_h; G.hqp = GK.hqp;
    } else {
        G.pmax = GK_SAVE.pmax; G.xrow_d = GK_SAVE.xrow_d; G.ident_d = GK_SAVE.ident_d; G.xrow_h = GK_SAVE.xrow_h;
        G.gup = GK_SAVE.gup; G.vp = GK_SAVE.vp; G.hdp = GK_SAVE.hdp; G.vp_h = GK_SAVE.vp_h; G.hqp = GK_SAVE.hqp;
    }
}
static inline int kctx(int i, int K) { return i == K - 1 ? 0 : i + 1; }

/* KINDI_DSV_LM's default: 4 on sm_80+ with the whole layer on the card (P5), else 2 (pairs) */
int dg_lm_default(void) { return p5_sm80() ? 4 : 2; }

int dg_forwardK(int pos, int T, int K, int flags, const DgIn* in, dg_moe_fn moe, float* logits, int nlog) {
    if (K == 2) return dg_forward2(pos, T, flags, &in[0], &in[1], moe, logits, nlog);
    /* 1: not available (the caller uses the pairs path instead); nothing has run yet */
    if (K < 4 || K > DG_KMAX || (K & 1) || T <= HOTT || T > G.tmax || pos + K * T > G.cap) return 1;
    if ((size_t)K / 2 * T * NS > SPLIT_PAIRS_MAX) return 1;    /* host_experts_split's static pair tables */
    if (pc_init_n(2)) return 1;                   /* context 1 (the pairs path needs it anyway): measures a context */
    if (!GK.k) {                                  /* first use: the contexts and the group buffers must both fit */
        const size_t gt = (size_t)K / 2 * G.tmax;
        size_t pm = G.split ? (size_t)((double)gt * NS * split_pmax_frac()) : 0;
        if (pm <= (size_t)G.pmax_alloc) pm = 0;      /* the group uses G's pair buffers */
        const size_t need = (size_t)(K - pc_n) * pc_bytes() + (pc_n < 2 ? (size_t)G.tmax * 5 * D * 4 : 0) + 2 * (gt * D + gt * D / QK * 4) +
                            pm * ((size_t)2 * FF * 4 + (size_t)D * 4 + FF + FF / QK * 4 + 8) + ((size_t)DSV_VRAM_KEEP_MB << 20);
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        if (fr < need) {
            static int said = 0;
            if (!said++) fprintf(stderr, "dsv41_gpu: layer-major K=%d needs %.0f MB of VRAM, %.0f MB free: reading by pairs\n",
                                 K, need / 1048576.0, fr / 1048576.0);
            return 1;
        }
    }
    /* the group buffers first (a failure gives them back), then the contexts (checked before they are made) */
    if (gk_init(K, T) || pc_init_n(K)) { cudaGetLastError(); return 1; }
    pp_begin();
    const int H = K / 2;
    size_t oo[DG_KMAX][5];
    /* every context's host hand-off pointers -> its slice of its group's buffers (restored at the end) */
    PipeCtx keep[DG_KMAX];
    pc_use(0);
    pc_save(&PC[0]);
    for (int i = 0; i < K; i++) {
        PipeCtx* c = &PC[kctx(i, K)];
        keep[i] = *c;
        const int g = i / H, j = i % H;
        c->hx = GK.hx[g] + (size_t)j * T * D; c->hmo = GK.hmo[g] + (size_t)j * T * D;
        c->hsel = GK.hsel[g] + (size_t)j * T * NS; c->hwsel = GK.hwsel[g] + (size_t)j * T * NS;
        c->xq = GK.xq[g] + (size_t)j * T * D; c->xd = GK.xd[g] + (size_t)j * T * D / QK;
        if (G.split) { c->hpart_big = GK.hpart[g] + (size_t)j * T * NS * D; c->hskip = GK.hskip[g] + (size_t)j * T * NS; }
    }
    pc_load(&PC[0]);
    int r = 0;
    for (int i = 0; i < K && !r; i++) {
        pc_use(kctx(i, K));
        if (pc_upload(pos + i * T, T, &in[i], oo[i])) r = -1;
        else k_embed<<<dim3(D / 256, T), 256, 0, st>>>((const float*)(G.din + oo[i][4]), G.h, G.pre);
    }
    for (int i = 0; i < K && !r; i++) {
        pc_use(kctx(i, K));
        if (i % H == 0) pp_mark(i / H, 0, 0);
        if (layer_a(0, T, pos + i * T, flags, oo[i][0], oo[i][1], oo[i][2], oo[i][3], in[i].nlat[0])) r = -3;
        if (i % H == H - 1) pp_mark(i / H, 0, 1);
    }
    gk_split_bufs(1);
    if (G.split) G.pmax = (int)((double)H * T * NS * split_pmax_frac());   /* this group's cap (a tail's is smaller) */
    for (int l = 0; l < NL && !r; l++) {
        for (int g = 0; g < 2 && !r; g++) {
            for (int i = g * H; i < g * H + H; i++) { pc_use(kctx(i, K)); pp_wait_flag(l); }
            pc_use(kctx(g * H, K));                /* the group's first chunk: its slices start the group buffers */
            G.pf_hold = g == 0;
            const double th = PP.on == 1 ? wall() : 0;
            const GroupExpertOutput* output = GK.combine[g].output ? &GK.combine[g] : NULL;
            if (host_experts(l, H * T, moe, g == 1, output)) r = -2;
            if (PP.on == 1) PP.host += wall() - th;
            G.pf_hold = 0;
            for (int i = g * H; i < g * H + H && !r; i++) {
                pc_use(kctx(i, K));
                if (i == g * H) pp_mark(g, l + 1, 0);
                const float* experts = output ? output->output + (size_t)(i - g * H) * T * D : NULL;
                if (layer_b(l, T, NULL, experts)) r = -3;
                else if (l + 1 < NL && layer_a(l + 1, T, pos + i * T, flags, oo[i][0], oo[i][1], oo[i][2], oo[i][3], in[i].nlat[l + 1])) r = -3;
                if (i == g * H + H - 1) pp_mark(g, l + 1, 1);
            }
        }
    }
    gk_split_bufs(0);
    pc_use(0);
    if (!r && nlog > 0) {
        head_d(T, 1);
        head_part(0, 1);
        CK(cudaStreamSynchronize(st));
        memcpy(logits, G.hlog, (size_t)VOCAB * 4);
    }
    CK(cudaStreamSynchronize(st));
    /* the hand-off pointers back (context 0's mapped buffers serve the decode path) */
    pc_save(&PC[0]);
    for (int i = 0; i < K; i++) {
        PipeCtx* c = &PC[kctx(i, K)];
        c->hx = keep[i].hx; c->hmo = keep[i].hmo; c->hsel = keep[i].hsel; c->hwsel = keep[i].hwsel;
        c->hpart_big = keep[i].hpart_big; c->hskip = keep[i].hskip; c->xq = keep[i].xq; c->xd = keep[i].xd;
    }
    pc_load(&PC[0]);
    if (!r) pp_end(H * T, 2);                  /* (printed as 2 groups of H x T tokens) */
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "dsv41_gpu: %s\n", cudaGetErrorString(e)); return -3; }
    return r;
}

/* A verify batch as two halves A (ta tokens at pos) and B (tb tokens after them), pipelined like dg_forward2: the
   card runs B's layer l while the host computes A's layer-l experts, and A's layer l + 1 while the host computes B's.
   B's attention at layer l reads A's caches of layer l, written before on the same stream. logits [ta + tb][VOCAB].
   B runs in context 0 (G holds its state after), A in context 1; the mean rows for the DSpark push (mainh) are written
   at rows 0 .. ta - 1 (A) and ta .. (B) of context 0's buffer. */
int dg_forward_split(int pos, int ta, int tb, int flags, const DgIn* inA, const DgIn* inB, dg_moe_fn moe, float* logits) {
    if (ta < 1 || tb < 1 || ta + tb > HOTT || pos + ta + tb > G.cap || pc_init()) return -1;
    if (TP.on < 0) { TP.on = getenv("KINDI_DSV_TPROF") && atoi(getenv("KINDI_DSV_TPROF")) != 0; if (TP.on) atexit(dg_tprof_print); }
    const int T = ta + tb, tp = TP.on == 1;
    double tpa = tp ? wall() : 0, tpb = 0;
    size_t oa[5], ob[5];
    pc_use(0);
    float* mbase = G.mainh;
    float* m1 = PC[1].mainh;
    pc_use(1); G.mainh = mbase;
    if (pc_upload(pos, ta, inA, oa)) return -1;
    k_embed<<<dim3(D / 256, ta), 256, 0, st>>>((const float*)(G.din + oa[4]), G.h, G.pre);
    pc_use(0); G.mainh = mbase + (size_t)ta * 3 * D;
    if (pc_upload(pos + ta, tb, inB, ob)) return -1;
    k_embed<<<dim3(D / 256, tb), 256, 0, st>>>((const float*)(G.din + ob[4]), G.h, G.pre);
    pc_use(1); if (layer_a(0, ta, pos, flags, oa[0], oa[1], oa[2], oa[3], inA->nlat[0])) return -3;
    pc_use(0); if (layer_a(0, tb, pos + ta, flags, ob[0], ob[1], ob[2], ob[3], inB->nlat[0])) return -3;
    for (int l = 0; l < NL; l++) {
        pc_use(1);
        wait_flag(l);
        if (tp) { tpb = wall(); TP.seg[T] += tpb - tpa; }
        if (host_experts(l, ta, moe)) return -2;
        if (tp) { tpa = wall(); TP.host[T] += tpa - tpb; }
        if (layer_b(l, ta, NULL)) return -3;
        if (l + 1 < NL && layer_a(l + 1, ta, pos, flags, oa[0], oa[1], oa[2], oa[3], inA->nlat[l + 1])) return -3;
        pc_use(0);
        wait_flag(l);
        if (tp) { tpb = wall(); TP.seg[T] += tpb - tpa; }
        if (host_experts(l, tb, moe)) return -2;
        if (tp) { tpa = wall(); TP.host[T] += tpa - tpb; }
        if (layer_b(l, tb, NULL)) return -3;
        if (l + 1 < NL && layer_a(l + 1, tb, pos + ta, flags, ob[0], ob[1], ob[2], ob[3], inB->nlat[l + 1])) return -3;
    }
    pc_use(1);
    head_d(ta, ta);
    head_part(0, ta);
    CK(cudaStreamSynchronize(st));
    memcpy(logits, G.hlog, (size_t)ta * VOCAB * 4);
    G.mainh = m1;
    pc_use(0);
    head_d(tb, tb);
    head_part(0, tb);
    CK(cudaStreamSynchronize(st));
    memcpy(logits + (size_t)ta * VOCAB, G.hlog, (size_t)tb * VOCAB * 4);
    G.mainh = mbase;
    if (tp) { TP.head[T] += wall() - tpa; TP.n[T]++; if (++TP.tot % 256 == 0) dg_tprof_print(); }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "dsv41_gpu: %s\n", cudaGetErrorString(e)); return -3; }
    return 0;
}

}  /* extern "C" */

/* ---------------------------------------------------------------- DSpark drafter (G6) */
/* The drafter of the original checkpoint (mtp.0-2): it reads the mean of the 4 stream copies at the attention input of
   layers 37-39 (saved by the main forward, G.mainh), keeps a 128-slot ring of KV made from those of the accepted
   positions, and drafts a block of 5 tokens: [next token, 4 noise tokens] through 3 blocks (attention over the ring
   + the block, non-causal within the block; MoE 128 experts top-3 on the host + a shared expert), the main head, then
   token by token with a Markov bias from the previous token, and a confidence logit per position. Its output only
   proposes tokens: the main model verifies every one. */
#define DS_STAGES 3
#define DS_BLOCK 5
#define DS_NE 128
#define DS_NS 3
#define DS_WIN 128
#define DS_MR 256                 /* Markov rank */

typedef int (*dg_dsmoe_fn)(int stage, int T, const float* x, const int* sel, const float* wsel, float* mo);

typedef struct {
    int m_qa, m_qb, m_kv, m_oa, m_ob, m_shg, m_shu, m_shd, m_gate;
    float *sinks, *kv_norm, *q_norm, *attn_norm, *ffn_norm, *bias, *hc_attn_fn, *hc_attn_base, *hc_attn_scale,
        *hc_ffn_fn, *hc_ffn_base, *hc_ffn_scale;
    float* ring;                  /* [DS_WIN][HD] */
} DSStage;

static struct {
    int on, m_proj;
    DSStage S[DS_STAGES];
    float *main_norm, *norm, *conf, *membed, *mhead;
    __nv_bfloat16* mhead16;      /* the Markov head as BF16 (exact), else mhead (F32) */
    float *mainx, *kvb, *xpre, *sc, *me; int* tok_d;
    int8_t* mq; float* md;
    float* cs_d; float* cs_h;     /* RoPE (window frequencies) of the pushed / block positions */
    int *posd, *posh;
    dg_dsmoe_fn moe;
    int* hout; float* hconf;
} DS;

/* kv rows -> rms norm, RoPE at position pos[t], FP8 rounding; into ring[pos % DS_WIN] (ring) or out[t] */
__global__ void k_ds_kv(const float* kvw, const float* kvnorm, const float* cs, const int* pos, float* ring, float* out,
                        int flags) {
    int t = blockIdx.x, d = threadIdx.x;
    __shared__ float v[HD];
    const float* x = kvw + (size_t)t * HD;
    double s = (double)x[d] * (double)x[d];
    s = block_sumd(s);
    float rr = 1.f / sqrtf((float)(s / HD) + 1e-20f);
    v[d] = kvnorm[d] * (x[d] * rr);
    __syncthreads();
    if (d < RD / 2) {
        const float* c2 = cs + (size_t)t * RD;
        float c = c2[2 * d], sn = c2[2 * d + 1];
        float x0 = v[HD - RD + 2 * d], x1 = v[HD - RD + 2 * d + 1];
        v[HD - RD + 2 * d] = x0 * c - x1 * sn;
        v[HD - RD + 2 * d + 1] = x0 * sn + x1 * c;
    }
    __syncthreads();
    float y = v[d];
    if (flags & F_FP8_KV) {
        float am = warp_max(fabsf(y));
        float sc = pow2_ceil(fmaxf(am, 1e-4f) * (1.f / 448.f)), is = 1.f / sc;
        y = v_rne_e4m3(fminf(fmaxf(y * is, -448.f), 448.f)) * sc;
    }
    if (ring) ring[(size_t)(pos[t] % DS_WIN) * HD + d] = y;
    else out[(size_t)t * HD + d] = y;
}

/* drafter attention: block per (block token, head): the nr ring slots (storage order) + the DS_BLOCK block entries,
   softmax with the head's sink; o[t][h] */
__global__ void k_ds_attn(const float* q, const float* ring, int nr, const float* kvb, const float* sinks, float* o) {
    const int t = blockIdx.y, h = blockIdx.x, n = nr + DS_BLOCK;
    __shared__ float sc[DS_WIN + DS_BLOCK];
    __shared__ float qs[HD];
    for (int d = threadIdx.x; d < HD; d += blockDim.x) qs[d] = q[((size_t)t * NH + h) * HD + d];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int e = warp; e < n; e += nw) {
        const float* k = e < nr ? ring + (size_t)e * HD : kvb + (size_t)(e - nr) * HD;
        float a = 0.f;
        for (int d = lane; d < HD; d += 32) a += qs[d] * k[d];
        for (int off = 16; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0) sc[e] = a * (1.f / sqrtf((float)HD));
    }
    __syncthreads();
    __shared__ float smx, ssum;
    if (threadIdx.x == 0) {
        float mx = sinks[h];
        for (int e = 0; e < n; e++) mx = fmaxf(mx, sc[e]);
        float s = expf(sinks[h] - mx);
        for (int e = 0; e < n; e++) { sc[e] = expf(sc[e] - mx); s += sc[e]; }
        smx = mx; ssum = s;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float a = 0.f;
        for (int e = 0; e < n; e++) a += sc[e] * (e < nr ? ring[(size_t)e * HD + d] : kvb[(size_t)(e - nr) * HD + d]);
        o[((size_t)t * NH + h) * HD + d] = a / ssum;
    }
}

/* drafter router: block per token (DS_NE threads), sqrt(softplus), biased top-3, weights normalized x 1.5 */
__global__ void k_ds_route(const float* glog, const float* bias, int* sel, float* wsel) {
    int t = blockIdx.x, e = threadIdx.x;
    __shared__ float bv[DS_NE / 32]; __shared__ int bi[DS_NE / 32];
    __shared__ float ssel[DS_NS]; __shared__ int isel[DS_NS];
    float v = glog[(size_t)t * DS_NE + e];
    float sp = v > 20.f ? v : log1pf(expf(v));
    float se = sqrtf(sp), be = se + bias[e];
    bool used = false;
    for (int k = 0; k < DS_NS; k++) {
        float mv = used ? -INFINITY : be; int mi = used ? 0x7fffffff : e;
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, mv, o); int oi = __shfl_xor_sync(0xffffffffu, mi, o);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if ((e & 31) == 0) { bv[e >> 5] = mv; bi[e >> 5] = mi; }
        __syncthreads();
        if (e == 0) {
            float m2 = bv[0]; int i2 = bi[0];
            for (int w = 1; w < DS_NE / 32; w++) if (bv[w] > m2 || (bv[w] == m2 && bi[w] < i2)) { m2 = bv[w]; i2 = bi[w]; }
            isel[k] = i2;
        }
        __syncthreads();
        if (isel[k] == e) { used = true; ssel[k] = se; }
        __syncthreads();
    }
    if (e == 0) {
        float sum = 0;
        for (int k = 0; k < DS_NS; k++) { sel[t * DS_NS + k] = isel[k]; wsel[t * DS_NS + k] = ssel[k]; sum += ssel[k]; }
        for (int k = 0; k < DS_NS; k++) wsel[t * DS_NS + k] = wsel[t * DS_NS + k] / (sum + 1e-20f) * 1.5f;
    }
}

/* Markov step i: score[v] = logits[i][v] + mhead[v] . membed[tok[i]]; then the argmax -> tok[i + 1] */
template <typename TH>
__global__ void k_markov(const float* logits, const TH* mhead, const float* membed, const int* tok, int i, float* sc) {
    __shared__ float me[DS_MR];
    const int prev = tok[i];
    for (int k = threadIdx.x; k < DS_MR; k += blockDim.x) me[k] = membed[(size_t)prev * DS_MR + k];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int v = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;   /* a warp per vocabulary row */
    if (v >= VOCAB) return;
    const TH* hr = mhead + (size_t)v * DS_MR;
    float a = 0.f;
    for (int k = lane; k < DS_MR; k += 32) a += (float)hr[k] * me[k];
    for (int off = 16; off; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    (void)warp;
    if (lane == 0) sc[v] = logits[(size_t)i * VOCAB + v] + a;
}
__global__ void k_argmax(const float* sc, int n, int* tok, int i) {
    __shared__ float bv[32]; __shared__ int bi[32];
    float mv = -INFINITY; int mi = 0x7fffffff;
    for (int v = threadIdx.x; v < n; v += blockDim.x) if (sc[v] > mv) { mv = sc[v]; mi = v; }
    for (int o = 16; o; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, mv, o); int oi = __shfl_xor_sync(0xffffffffu, mi, o);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = mv; bi[threadIdx.x >> 5] = mi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int)(blockDim.x >> 5); w++) if (bv[w] > mv || (bv[w] == mv && bi[w] < mi)) { mv = bv[w]; mi = bi[w]; }
        mv = bv[0]; mi = bi[0];
        for (int w = 1; w < (int)(blockDim.x >> 5); w++) if (bv[w] > mv || (bv[w] == mv && bi[w] < mi)) { mv = bv[w]; mi = bi[w]; }
        tok[i + 1] = mi;
    }
}
/* confidence logit of block position i: proj . [x_pre[i], membed[tok[i]]] */
__global__ void k_conf(const float* proj, const float* xpre, const float* membed, const int* tok, float* conf) {
    const int i = blockIdx.x;
    float a = 0.f;
    for (int k = threadIdx.x; k < D + DS_MR; k += blockDim.x)
        a += proj[k] * (k < D ? xpre[(size_t)i * D + k] : membed[(size_t)tok[i] * DS_MR + k - D]);
    a = (float)block_sumd((double)a);
    if (threadIdx.x == 0) conf[i] = a;
}

/* ---------------------------------------------------------------- DSpark: host side */
typedef struct {
    const uint8_t *qa, *qb, *kv, *oa, *ob, *shg, *shu, *shd;           /* GGUF Q8_0 rows */
    const float *gate, *sinks, *kv_norm, *q_norm, *attn_norm, *ffn_norm, *bias, *hc_attn_fn, *hc_attn_base, *hc_attn_scale,
        *hc_ffn_fn, *hc_ffn_base, *hc_ffn_scale;
} DSStageDesc;
typedef struct {
    const uint8_t* main_proj;
    const float *main_norm, *norm, *conf, *membed, *mhead;
    DSStageDesc s[DS_STAGES];
} DSDesc;

extern "C" {

int dg_dspark_init(const DSDesc* d, dg_dsmoe_fn moe) {
    DS.m_proj = dg_mat_q8(d->main_proj, D, 3 * D);
    DS.main_norm = dvec(d->main_norm, D); DS.norm = dvec(d->norm, D); DS.conf = dvec(d->conf, D + DS_MR);
    DS.membed = dvec(d->membed, (size_t)VOCAB * DS_MR);
    {   /* the Markov head is BF16 in the checkpoint: kept as BF16 on the card (the same values, half the bytes to read
           per draft position) when every value is exactly a BF16 */
        const size_t n = (size_t)VOCAB * DS_MR;
        int exact = 1;
        for (size_t i = 0; i < n && exact; i++) { uint32_t u; memcpy(&u, d->mhead + i, 4); exact = (u & 0xffff) == 0; }
        if (exact) {
            __nv_bfloat16* hb = (__nv_bfloat16*)malloc(n * 2);
            for (size_t i = 0; i < n; i++) { uint32_t u; memcpy(&u, d->mhead + i, 4); uint16_t h = (uint16_t)(u >> 16); memcpy(hb + i, &h, 2); }
            DS.mhead16 = (__nv_bfloat16*)dz(n * 2);
            if (DS.mhead16) CK(cudaMemcpy(DS.mhead16, hb, n * 2, cudaMemcpyHostToDevice));
            free(hb);
        }
        if (!DS.mhead16) DS.mhead = dvec(d->mhead, n);
    }
    for (int s = 0; s < DS_STAGES; s++) {
        const DSStageDesc* e = &d->s[s];
        DSStage* S = &DS.S[s];
        S->m_qa = dg_mat_q8(e->qa, QR, D); S->m_qb = dg_mat_q8(e->qb, NH * HD, QR); S->m_kv = dg_mat_q8(e->kv, HD, D);
        S->m_oa = dg_mat_q8(e->oa, OG * OR, NH * HD / OG); S->m_ob = dg_mat_q8(e->ob, D, OG * OR);
        S->m_shg = dg_mat_q8(e->shg, FF, D); S->m_shu = dg_mat_q8(e->shu, FF, D); S->m_shd = dg_mat_q8(e->shd, D, FF);
        S->m_gate = dg_mat_f32(e->gate, DS_NE, D);
        S->sinks = dvec(e->sinks, NH); S->kv_norm = dvec(e->kv_norm, HD); S->q_norm = dvec(e->q_norm, QR);
        S->attn_norm = dvec(e->attn_norm, D); S->ffn_norm = dvec(e->ffn_norm, D); S->bias = dvec(e->bias, DS_NE);
        S->hc_attn_fn = dvec(e->hc_attn_fn, (size_t)MIX * HC * D); S->hc_attn_base = dvec(e->hc_attn_base, MIX);
        S->hc_attn_scale = dvec(e->hc_attn_scale, 3);
        S->hc_ffn_fn = dvec(e->hc_ffn_fn, (size_t)MIX * HC * D); S->hc_ffn_base = dvec(e->hc_ffn_base, MIX);
        S->hc_ffn_scale = dvec(e->hc_ffn_scale, 3);
        S->ring = (float*)dz((size_t)DS_WIN * HD * 4);
        if (S->m_qa < 0 || S->m_gate < 0 || !S->ring) return -1;
    }
    DS.mainx = (float*)dz((size_t)DS_WIN * D * 4); DS.kvb = (float*)dz((size_t)DS_BLOCK * HD * 4);
    DS.xpre = (float*)dz((size_t)DS_BLOCK * D * 4); DS.sc = (float*)dz((size_t)VOCAB * 4);
    DS.tok_d = (int*)dz(64); DS.mq = (int8_t*)dz((size_t)DS_WIN * 3 * D); DS.md = (float*)dz((size_t)DS_WIN * 3 * D / QK * 4);
    DS.cs_d = (float*)dz((size_t)DS_WIN * RD * 4); DS.posd = (int*)dz((size_t)DS_WIN * 4);
    CK(cudaMallocHost(&DS.cs_h, (size_t)DS_WIN * RD * 4)); CK(cudaMallocHost(&DS.posh, (size_t)DS_WIN * 4));
    CK(cudaMallocHost(&DS.hout, 64)); CK(cudaMallocHost(&DS.hconf, 64));
    if (!(DS.mhead || DS.mhead16) || !DS.membed || !DS.sc) return -1;
    DS.moe = moe; DS.on = 1;
    return 0;
}

/* the accepted positions pos0 .. pos0 + n - 1 are rows row0 .. row0 + n - 1 of the last forward: their main_x into
   every stage's ring (cs: their window RoPE, [n][RD]) */
int dg_dspark_push(int row0, int n, int pos0, const float* cs, int flags) {
    if (!DS.on || n <= 0) return 0;
    if (n > DS_WIN) { row0 += n - DS_WIN; pos0 += n - DS_WIN; cs += (size_t)(n - DS_WIN) * RD; n = DS_WIN; }
    memcpy(DS.cs_h, cs, (size_t)n * RD * 4);
    for (int i = 0; i < n; i++) DS.posh[i] = pos0 + i;
    CK(cudaMemcpyAsync(DS.cs_d, DS.cs_h, (size_t)n * RD * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(DS.posd, DS.posh, (size_t)n * 4, cudaMemcpyHostToDevice, st));
    k_quant<<<n, 1024, 0, st>>>(G.mainh + (size_t)row0 * 3 * D, 3 * D, 3 * D, DS.mq, DS.md);
    gemv_d(DS.m_proj, DS.mq, DS.md, NULL, 3 * D, 0, 0, n, DS.mainx, D);
    k_rmsnorm<<<n, 1024, 0, st>>>(DS.mainx, D, DS.mainx, D, DS.main_norm, D);
    k_quant<<<n, 1024, 0, st>>>(DS.mainx, D, D, G.xq, G.xd);
    for (int s = 0; s < DS_STAGES; s++) {
        gemv_d(DS.S[s].m_kv, G.xq, G.xd, NULL, D, 0, 0, n, G.kvw, HD);
        k_ds_kv<<<n, HD, 0, st>>>(G.kvw, DS.S[s].kv_norm, DS.cs_d, DS.posd, DS.S[s].ring, NULL, flags);
    }
    CK(cudaStreamSynchronize(st));
    return 0;
}

/* Draft DS_BLOCK tokens after position pos_last (the last accepted position; its main_x is in the rings). y = the
   main model's next token (position pos_last + 1); emb [DS_BLOCK][D] = embeddings of [y, noise x 4]; cs [DS_BLOCK][RD]
   = window RoPE of positions pos_last + 1 .. + DS_BLOCK. out_tok [DS_BLOCK + 1] = y, drafts; conf [DS_BLOCK]. */
int dg_dspark_draft(int pos_last, int y, const float* emb, const float* cs, int flags, int* out_tok, float* conf) {
    if (!DS.on) return -1;
    const int T = DS_BLOCK;
    memcpy(G.hin, emb, (size_t)T * D * 4);
    memcpy(G.hin + (size_t)T * D * 4, cs, (size_t)T * RD * 4);
    DS.hout[0] = y;
    CK(cudaMemcpyAsync(G.din, G.hin, (size_t)T * (D + RD) * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(DS.tok_d, DS.hout, 4, cudaMemcpyHostToDevice, st));
    const float* csd = (const float*)(G.din + (size_t)T * D * 4);
    k_embed<<<dim3(D / 256, T), 256, 0, st>>>((const float*)G.din, G.h, G.pre);
    const int nr = pos_last + 1 < DS_WIN ? pos_last + 1 : DS_WIN;
    for (int s = 0; s < DS_STAGES; s++) {
        const DSStage* S = &DS.S[s];
        hc_in_d(S->hc_attn_fn, S->hc_attn_scale, S->hc_attn_base, G.pre, S->attn_norm, G.apre, T);
        gemv_d(S->m_qa, G.xq, G.xd, NULL, D, 0, 0, T, G.qa, QR);
        k_rmsnorm<<<T, 1024, 0, st>>>(G.qa, QR, G.qa, QR, S->q_norm, QR);
        k_quantm<<<dim3((QR + 255) / 256, T), 256, 0, st>>>(G.qa, QR, QR, G.qaq, G.qad);
        gemv_d(S->m_qb, G.qaq, G.qad, NULL, QR, 0, 0, T, G.q, NH * HD);
        k_rope<<<dim3(T, NH / 8), dim3(RD / 2, 8), 0, st>>>(G.q, NH, HD, csd, RD, 0, 0);
        gemv_d(S->m_kv, G.xq, G.xd, NULL, D, 0, 0, T, G.kvw, HD);
        k_ds_kv<<<T, HD, 0, st>>>(G.kvw, S->kv_norm, csd, NULL, NULL, DS.kvb, flags);
        k_ds_attn<<<dim3(NH, T), 256, 0, st>>>(G.q, S->ring, nr, DS.kvb, S->sinks, G.o);
        k_rope<<<dim3(T, NH / 8), dim3(RD / 2, 8), 0, st>>>(G.o, NH, HD, csd, RD, 0, 1);
        if (flags & F_FP8_O) k_sim_fp8<<<dim3(NH * HD / 256, T), 256, 0, st>>>(G.o, NH * HD, NH * HD);
        k_quantm<<<dim3((NH * HD + 255) / 256, T), 256, 0, st>>>(G.o, NH * HD, NH * HD, G.oq, G.od);
        gemv_d(S->m_oa, G.oq, G.od, NULL, NH * HD, OR, NH * HD / OG, T, G.oa, OG * OR);
        k_quantm<<<dim3((OG * OR + 255) / 256, T), 256, 0, st>>>(G.oa, OG * OR, OG * OR, G.oaq, G.oad);
        gemv_d(S->m_ob, G.oaq, G.oad, NULL, OG * OR, 0, 0, T, G.ao, D);
        k_post<<<dim3(D / 256, T), 256, 0, st>>>(G.h, G.ao, G.post, G.comb);
        hc_in_d(S->hc_ffn_fn, S->hc_ffn_scale, S->hc_ffn_base, G.apre, S->ffn_norm, G.pre, T);
        gemv_d(S->m_gate, NULL, NULL, G.x, D, 0, 0, T, G.glog, DS_NE);
        k_ds_route<<<T, DS_NE, 0, st>>>(G.glog, S->bias, G.sel, G.wsel);
        CK(cudaMemcpyAsync(G.hx, G.x, (size_t)T * D * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(G.hsel, G.sel, (size_t)T * DS_NS * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(G.hwsel, G.wsel, (size_t)T * DS_NS * 4, cudaMemcpyDeviceToHost, st));
        cudaEvent_t ev; cudaEventCreateWithFlags(&ev, cudaEventDisableTiming); cudaEventRecord(ev, st);
        gemv_d(S->m_shg, G.xq, G.xd, NULL, D, 0, 0, T, G.sg, FF);
        gemv_d(S->m_shu, G.xq, G.xd, NULL, D, 0, 0, T, G.su, FF);
        k_swiglu<<<ew_grid((size_t)T * FF), 256, 0, st>>>(G.sg, G.su, (size_t)T * FF);
        k_quantm<<<dim3((FF + 255) / 256, T), 256, 0, st>>>(G.sg, FF, FF, G.suq, G.sud);
        gemv_d(S->m_shd, G.suq, G.sud, NULL, FF, 0, 0, T, G.fo, D);
        CK(cudaEventSynchronize(ev)); cudaEventDestroy(ev);
        if (DS.moe(s, T, G.hx, G.hsel, G.hwsel, G.hmo)) return -2;
        CK(cudaMemcpyAsync(G.mo, G.hmo, (size_t)T * D * 4, cudaMemcpyHostToDevice, st));
        k_add<<<ew_grid((size_t)T * D), 256, 0, st>>>(G.fo, G.mo, (size_t)T * D);
        k_post<<<dim3(D / 256, T), 256, 0, st>>>(G.h, G.fo, G.post, G.comb);
    }
    k_collapse0<<<dim3(D / 256, T), 256, 0, st>>>(G.h, G.pre, DS.xpre);
    k_rmsnorm<<<T, 1024, 0, st>>>(G.x, D, DS.xpre, D, DS.norm, D);
    k_quant<<<T, 1024, 0, st>>>(G.x, D, D, G.lq, G.ld);
    gemv_d(G.m_out, G.lq, G.ld, NULL, D, 0, 0, T, G.lg, VOCAB);
    for (int i = 0; i < T; i++) {
        if (DS.mhead16) k_markov<<<(VOCAB * 32 + 255) / 256, 256, 0, st>>>(G.lg, DS.mhead16, DS.membed, DS.tok_d, i, DS.sc);
        else k_markov<<<(VOCAB * 32 + 255) / 256, 256, 0, st>>>(G.lg, DS.mhead, DS.membed, DS.tok_d, i, DS.sc);
        k_argmax<<<1, 1024, 0, st>>>(DS.sc, VOCAB, DS.tok_d, i);
    }
    float* confd = DS.sc;                    /* reuse: T floats after the last argmax */
    k_conf<<<T, 256, 0, st>>>(DS.conf, DS.xpre, DS.membed, DS.tok_d, confd);
    CK(cudaMemcpyAsync(DS.hout, DS.tok_d, (T + 1) * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(DS.hconf, confd, T * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    memcpy(out_tok, DS.hout, (T + 1) * 4);
    memcpy(conf, DS.hconf, T * 4);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "dsv41_gpu dspark: %s\n", cudaGetErrorString(e)); return -3; }
    return 0;
}

}  /* extern "C" */

/* ---------------------------------------------------------------- prompt cache: state checkpoints (G8) */
/* The state that the positions 0 .. pos - 1 leave on the card: every layer's window ring, the compressed KV and index
   keys of the kv source layers up to pos / ratio, the compressor input rings and the drafter's rings. Saved to / loaded
   from host memory (the host writes it to disk with the token map); everything is indexed by position, so a restored
   state continues exactly as the original. */
extern "C" {

static size_t state_parts(int pos, void* host, int load) {
    size_t off = 0;
    uint8_t* h = (uint8_t*)host;
#define PART(dptr, bytes) do { size_t b_ = (bytes); if (h) { if (load) cudaMemcpy((dptr), h + off, b_, cudaMemcpyHostToDevice); \
                                                         else cudaMemcpy(h + off, (dptr), b_, cudaMemcpyDeviceToHost); } off += b_; } while (0)
    for (int l = 0; l < NL; l++) {
        DLayer* L = &G.L[l];
        PART(L->win, (size_t)G.W * HD * 4);
        if (L->h.kv_src) {
            const size_t ng = (size_t)pos / L->h.ratio + 1;
            PART(L->ckv, ng * (G.ckv4 ? CKV4_ROW : HD * 4));
            PART(L->ik, ng * IHD * 4);
            PART(L->cst_kv, (size_t)CRING * HD * 4);
            PART(L->cst_sc, (size_t)CRING * HD * 4);
        }
    }
    if (DS.on)
        for (int s = 0; s < DS_STAGES; s++) PART(DS.S[s].ring, (size_t)DS_WIN * HD * 4);
#undef PART
    return off;
}

/* Ring checkpoints (0.7.0, rewind past the window ring): only the parts of the state that later positions overwrite
   in place - the WIN window-ring rows of positions pos - WIN .. pos - 1 in every layer, the compressor input rings and
   the drafter's rings. The compressed KV and index keys are indexed by position: their entries below pos stay valid
   while the tokens before pos are unchanged, so a checkpoint plus those entries on the card is the full state at pos
   (about 11 MB, against 400 MB for a full state at 32K). */
static size_t ring_parts(int pos, void* host, int load) {
    size_t off = 0;
    uint8_t* h = (uint8_t*)host;
#define PART(dptr, bytes) do { size_t b_ = (bytes); if (h) { if (load) cudaMemcpy((dptr), h + off, b_, cudaMemcpyHostToDevice);                                                          else cudaMemcpy(h + off, (dptr), b_, cudaMemcpyDeviceToHost); } off += b_; } while (0)
    for (int l = 0; l < NL; l++) {
        DLayer* L = &G.L[l];
        for (int p = pos - WIN; p < pos; ) {             /* the slots of positions pos - WIN .. pos - 1, in runs */
            if (p < 0) { off += (size_t)(-p) * HD * 4; p = 0; continue; }
            const int s = p % G.W, n = (pos - p) < (G.W - s) ? (pos - p) : (G.W - s);
            PART(L->win + (size_t)s * HD, (size_t)n * HD * 4);
            p += n;
        }
        if (L->h.kv_src) {
            PART(L->cst_kv, (size_t)CRING * HD * 4);
            PART(L->cst_sc, (size_t)CRING * HD * 4);
        }
    }
    /* the drafter's rings have their place whether DSpark is on or not: the size is asked once, when the model
       loads, and DSpark is loaded after that (with the place only while on, a save after dspark_load wrote 768 KB
       past the host buffer: the 11-15 crash in dsv_ring_save) */
    for (int s = 0; s < DS_STAGES; s++) {
        if (DS.on) PART(DS.S[s].ring, (size_t)DS_WIN * HD * 4);
        else off += (size_t)DS_WIN * HD * 4;
    }
#undef PART
    return off;
}

size_t dg_ring_size(void) { return ring_parts(WIN, NULL, 0); }
int dg_ring_save(int pos, void* host) { CK(cudaStreamSynchronize(st)); ring_parts(pos, host, 0); return 0; }
int dg_ring_load(int pos, const void* host) { CK(cudaStreamSynchronize(st)); ring_parts(pos, (void*)host, 1); CK(cudaDeviceSynchronize()); return 0; }

size_t dg_state_size(int pos) { return state_parts(pos, NULL, 0); }
/* the layout of the saved state: 1 when the compressed KV is in FP4 codes (a different checkpoint format) */
int dg_ckv4(void) { return G.ckv4; }
int dg_state_save(int pos, void* host) { CK(cudaStreamSynchronize(st)); state_parts(pos, host, 0); return 0; }
int dg_state_load(int pos, const void* host) { CK(cudaStreamSynchronize(st)); state_parts(pos, (void*)host, 1); CK(cudaDeviceSynchronize()); return 0; }

}  /* extern "C" */
