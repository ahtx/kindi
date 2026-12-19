/* qx_aux.cu - kernels of kindi/qx_gpu.py kept out of qx_gpu.cu, in their own module. Copyright (c) 2026 Amir Husain.
   SPDX-License-Identifier: AGPL-3.0-only.

   Why a second module: adding k_rms_gT16 to qx_gpu.cu, without ever launching it, made one-token decode about 3%
   slower on a 3090 (350 W: 134.0 / 127.5 -> 129.7 / 125.2 tok/s), and qx_gpu.cu without it restored the speed. The
   decode kernels are sensitive to how the module is built, so prompt-only kernels go here and qx_gpu.cu keeps its
   decode build. Loaded on first use (Kernels.launch), NVIDIA only; built with NVRTC like qx_gpu.cu (no system
   header; extern "C" names). */
#if defined(__HIPCC_RTC__) || defined(__HIP__)
#define QX_HIP 1
#else
#define QX_HIP 0
#endif

static __device__ __forceinline__ float aux_warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
/* sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets the result. The same order as
   qx_gpu.cu's block_sum, so k_rms_gT16's fp32 rows have k_rms_gT's bits */
static __device__ __forceinline__ float aux_block_sum(float v, float* sh32) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = aux_warp_sum(v);
    __syncthreads();
    if (lane == 0) sh32[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; i++) t += sh32[i];
    return t;
}

/* k_rms_gT that also writes the rows as fp16 (round to nearest even: the bits of a separate fp32 -> fp16 cast), the
   input of the fp16 prompt GEMMs (Model._mixer_fused): one pass instead of a cast that reads the fp32 rows again */
extern "C" __global__ void k_rms_gT16(const float* h, const float* w, float* out, unsigned short* out16, int n,
                                      float eps, long long ld) {
    __shared__ float sh32[32];
    const long long o = (long long)blockIdx.z * ld;
    const float* x = h + o + (size_t)blockIdx.x * n;
    float v = 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) v += x[c] * x[c];
    const float r = rsqrtf(aux_block_sum(v, sh32) / n + eps);
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        const float y = x[c] * r * w[(size_t)blockIdx.x * n + c];
        const size_t i = o + (size_t)blockIdx.x * n + c;
        out[i] = y;
        unsigned short hv;
#if QX_HIP
        hv = __builtin_bit_cast(unsigned short, (_Float16)y);
#else
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hv) : "f"(y));
#endif
        out16[i] = hv;
    }
}

#if !QX_HIP
/* ---- k_xf_f32: the prompt's Q4_K expert rows on fp32 FMA, for NVIDIA cards without tensor cores (Maxwell, Pascal;
   KINDI_QXG_STREAM_SIMT, fast mode). The interface of k_xf_q4k_h16_reuse_header (qx_gpu.cu), with fp32 activations:
   one block is 128 rows x one tile of at most 64 routed pairs of one expert (the tile list of xtiles, 64 pairs);
   in_pair 0: the input row of pair p is x[ptok[p]] and the output out[p]; in_pair 1: the input row is x[p] and the
   output out[ptok[p] * nsel + pslot[p]] (the down product into the slot rows). Each 32-value sub-block of a weight
   row is expanded to fp32 in shared memory (d sc q - dmin mn) and multiplied in fp32: not the CPU's or the decode's
   rounding, so fast mode only. 256 threads: thread (ty, tx) holds rows 8 ty .. 8 ty + 7 and pairs 4 tx .. 4 tx + 3. */
static __device__ __forceinline__ float aux_h2f(const unsigned char* p) {
    const unsigned short h = (unsigned short)(p[0] | (p[1] << 8));
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
#define XS_A 132                                 /* shared row stride (floats) of the weights: 128 rows + 4 */
#define XS_B 68                                  /* of the inputs: 64 pairs + 4 */
static __device__ __forceinline__ void xf_f32_body(int cols, const unsigned char* const* mats, int part,
                                                          const int4* tiles, const int* ptok, const int* pslot,
                                                          int nsel, int in_pair, const float* x, float* out,
                                                          int ldo) {
    __shared__ __align__(16) float As[32 * XS_A];
    __shared__ __align__(16) float Bs[32 * XS_B];
    __shared__ int prow[64];
    const int4 tl = tiles[blockIdx.y];
    if (tl.z <= tl.y) return;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int p0 = tl.y, np = tl.z - tl.y, rw0 = blockIdx.x * 128;
    const long long rb = (long long)(cols / 256) * 144;
    const unsigned char* W = mats[3 * tl.x + part];
    if (tid < 64) prow[tid] = tid < np ? (in_pair ? p0 + tid : ptok[p0 + tid]) : -1;
    __syncthreads();
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    const int lr = tid >> 1, hf = tid & 1;           /* weight load: row lr, codes 16 hf .. 16 hf + 15 */
    const unsigned char* arow = W + (size_t)(rw0 + lr) * rb;
    const int bp = tid >> 2, bk = (tid & 3) * 8;     /* input load: pair bp, values bk .. bk + 7 */
    const int pr = prow[bp];
    const float* xrow = pr >= 0 ? x + (size_t)pr * cols : 0;
    const int nsub = cols / 32;
    /* the next sub-block's weight bytes, scales and inputs are loaded into registers while this one multiplies */
    uint4 q;
    float ds, dm;
    float4 v0, v1;
#define XS_LOAD(js_) do {                                                                                           \
        const int j_ = (js_) & 7;                                                                                  \
        const unsigned char* b_ = arow + (size_t)((js_) >> 3) * 144;                                               \
        const int k4_ = j_ & 3, u_ = j_ >> 2;                                                                      \
        const int s0_ = __ldg(b_ + 4 + k4_), s1_ = __ldg(b_ + 8 + k4_), s2_ = __ldg(b_ + 12 + k4_);                \
        const int sc_ = ((u_ ? s2_ : s0_) & 15) | ((s0_ >> (2 * u_)) & 48);                                        \
        const int mn_ = ((u_ ? (s2_ >> 4) : s1_) & 15) | ((s1_ >> (2 * u_)) & 48);                                 \
        ds = aux_h2f(b_) * (float)sc_;                                                                             \
        dm = aux_h2f(b_ + 2) * (float)mn_;                                                                         \
        q = __ldg((const uint4*)(b_ + 16 + 32 * (j_ >> 1) + 16 * hf));                                             \
        if (xrow) {                                                                                                \
            v0 = __ldg((const float4*)(xrow + 32 * (js_) + bk));                                                   \
            v1 = __ldg((const float4*)(xrow + 32 * (js_) + bk + 4));                                               \
        } else {                                                                                                   \
            v0 = make_float4(0.f, 0.f, 0.f, 0.f);                                                                  \
            v1 = v0;                                                                                               \
        }                                                                                                          \
    } while (0)
    XS_LOAD(0);
    for (int js = 0; js < nsub; js++) {
        const int sh = 4 * (js & 1);
        __syncthreads();                             /* the previous sub-block's products are done */
        const unsigned w4[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
            for (int e = 0; e < 4; e++)
                As[(16 * hf + 4 * k + e) * XS_A + lr] = ds * (float)((w4[k] >> (8 * e + sh)) & 15) - dm;
        Bs[(bk + 0) * XS_B + bp] = v0.x; Bs[(bk + 1) * XS_B + bp] = v0.y;
        Bs[(bk + 2) * XS_B + bp] = v0.z; Bs[(bk + 3) * XS_B + bp] = v0.w;
        Bs[(bk + 4) * XS_B + bp] = v1.x; Bs[(bk + 5) * XS_B + bp] = v1.y;
        Bs[(bk + 6) * XS_B + bp] = v1.z; Bs[(bk + 7) * XS_B + bp] = v1.w;
        __syncthreads();
        if (js + 1 < nsub) XS_LOAD(js + 1);
#pragma unroll 8
        for (int k = 0; k < 32; k++) {
            const float4 a0 = *(const float4*)(As + k * XS_A + 8 * ty);
            const float4 a1 = *(const float4*)(As + k * XS_A + 8 * ty + 4);
            const float4 bb = *(const float4*)(Bs + k * XS_B + 4 * tx);
            const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float bv[4] = {bb.x, bb.y, bb.z, bb.w};
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int jj = 0; jj < 4; jj++) acc[i][jj] = fmaf(av[i], bv[jj], acc[i][jj]);
        }
    }
#undef XS_LOAD
#pragma unroll
    for (int jj = 0; jj < 4; jj++) {
        const int p = 4 * tx + jj;
        if (p >= np) continue;
        const int n = p0 + p;
        float* o = in_pair ? out + ((size_t)ptok[n] * nsel + pslot[n]) * ldo : out + (size_t)n * ldo;
#pragma unroll
        for (int i = 0; i < 8; i++) o[rw0 + 8 * ty + i] = acc[i][jj];
    }
}
/* k_xf_f32: at most 80 registers (three blocks a Maxwell SM, a few bytes spilled); k_xf_f32b: the compiler's choice
   (94 registers, two blocks). KINDI_QXG_SIMT_KERNEL picks (dev A/B) */
extern "C" __global__ void __launch_bounds__(256, 3) k_xf_f32(
    int cols, const unsigned char* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const float* x, float* out, int ldo) {
    xf_f32_body(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, x, out, ldo);
}
extern "C" __global__ void __launch_bounds__(256) k_xf_f32b(
    int cols, const unsigned char* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const float* x, float* out, int ldo) {
    xf_f32_body(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, x, out, ldo);
}
/* k_xf_f32c: the same products with 128 threads of 8 rows x 8 pairs each (64 sums a thread, four float4 shared
   loads for 64 FMA instead of three for 32); dev A/B against k_xf_f32 / k_xf_f32b (KINDI_QXG_SIMT_KERNEL) */
extern "C" __global__ void __launch_bounds__(128) k_xf_f32c(
    int cols, const unsigned char* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const float* x, float* out, int ldo) {
    __shared__ __align__(16) float As[32 * XS_A];
    __shared__ __align__(16) float Bs[32 * XS_B];
    __shared__ int prow[64];
    const int4 tl = tiles[blockIdx.y];
    if (tl.z <= tl.y) return;
    const int tid = threadIdx.x, ty = tid >> 3, tx = tid & 7;
    const int p0 = tl.y, np = tl.z - tl.y, rw0 = blockIdx.x * 128;
    const long long rb = (long long)(cols / 256) * 144;
    const unsigned char* W = mats[3 * tl.x + part];
    if (tid < 64) prow[tid] = tid < np ? (in_pair ? p0 + tid : ptok[p0 + tid]) : -1;
    __syncthreads();
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.f;
    const unsigned char* arow = W + (size_t)(rw0 + tid) * rb;   /* weight load: row tid, all 32 codes */
    const int bp = tid >> 1, bk = (tid & 1) * 16;              /* input load: pair bp, values bk .. bk + 15 */
    const int pr = prow[bp];
    const float* xrow = pr >= 0 ? x + (size_t)pr * cols : 0;
    const int nsub = cols / 32;
    for (int js = 0; js < nsub; js++) {
        const int j = js & 7;
        const unsigned char* b = arow + (size_t)(js >> 3) * 144;
        const int k4 = j & 3, u = j >> 2;
        const int s0 = __ldg(b + 4 + k4), s1 = __ldg(b + 8 + k4), s2 = __ldg(b + 12 + k4);
        const int sc = ((u ? s2 : s0) & 15) | ((s0 >> (2 * u)) & 48);
        const int mn = ((u ? (s2 >> 4) : s1) & 15) | ((s1 >> (2 * u)) & 48);
        const float ds = aux_h2f(b) * (float)sc, dm = aux_h2f(b + 2) * (float)mn;
        const uint4 qa = __ldg((const uint4*)(b + 16 + 32 * (j >> 1)));
        const uint4 qb = __ldg((const uint4*)(b + 16 + 32 * (j >> 1) + 16));
        const int sh = 4 * (j & 1);
        float4 v[4];
#pragma unroll
        for (int t = 0; t < 4; t++)
            v[t] = xrow ? __ldg((const float4*)(xrow + 32 * js + bk + 4 * t)) : make_float4(0.f, 0.f, 0.f, 0.f);
        __syncthreads();
        const unsigned w8[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
#pragma unroll
        for (int k = 0; k < 8; k++)
#pragma unroll
            for (int e = 0; e < 4; e++)
                As[(4 * k + e) * XS_A + tid] = ds * (float)((w8[k] >> (8 * e + sh)) & 15) - dm;
#pragma unroll
        for (int t = 0; t < 4; t++) {
            Bs[(bk + 4 * t + 0) * XS_B + bp] = v[t].x; Bs[(bk + 4 * t + 1) * XS_B + bp] = v[t].y;
            Bs[(bk + 4 * t + 2) * XS_B + bp] = v[t].z; Bs[(bk + 4 * t + 3) * XS_B + bp] = v[t].w;
        }
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < 32; k++) {
            const float4 a0 = *(const float4*)(As + k * XS_A + 8 * ty);
            const float4 a1 = *(const float4*)(As + k * XS_A + 8 * ty + 4);
            const float4 b0 = *(const float4*)(Bs + k * XS_B + 8 * tx);
            const float4 b1 = *(const float4*)(Bs + k * XS_B + 8 * tx + 4);
            const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int jj = 0; jj < 8; jj++) acc[i][jj] = fmaf(av[i], bv[jj], acc[i][jj]);
        }
    }
#pragma unroll
    for (int jj = 0; jj < 8; jj++) {
        const int p = 8 * tx + jj;
        if (p >= np) continue;
        const int n = p0 + p;
        float* o = in_pair ? out + ((size_t)ptok[n] * nsel + pslot[n]) * ldo : out + (size_t)n * ldo;
        *(float4*)(o + rw0 + 8 * ty) = make_float4(acc[0][jj], acc[1][jj], acc[2][jj], acc[3][jj]);
        *(float4*)(o + rw0 + 8 * ty + 4) = make_float4(acc[4][jj], acc[5][jj], acc[6][jj], acc[7][jj]);
    }
}
#endif
