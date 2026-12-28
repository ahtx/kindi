/* Kindi GPU & Hetero CUDA C + NVRTC engine for Thinking Machines Inkling-2-Mini (inkling2_loop).
 * Single-source dual compilation so containers without g++ (cc1plus) compile cleanly:
 *   1. Device section (#ifdef __CUDACC__) compiles to PTX via libnvrtc (cupy.cuda.nvrtc) with zero headers.
 *   2. Host section (#else) compiles as pure C11 via gcc -x c -O3 -std=gnu11 -shared -fPIC -lcudart -ldl.
 * Clean across CUDA 10.2+ and sm_30 (K420) / sm_50 (K1200) / sm_61 (GTX 1080) / sm_75+ / sm_120.
 */

#define IK_NL_PHYS     24
#define IK_CORE_START  6
#define IK_CORE_END    18
#define IK_N_PASS      3
#define IK_NL_VIRT     48
#define IK_D           2304
#define IK_NH          24
#define IK_NKV         8
#define IK_HD          128
#define IK_QDIM        (IK_NH * IK_HD)
#define IK_GQADIM      (IK_NKV * IK_HD)
#define IK_NREL        16
#define IK_RDIM        (IK_NH * IK_NREL)
#define IK_RELEXT      1024
#define IK_NCONV       4
#define IK_SWA         1024
#define IK_BLOCK_SZ    6
#define IK_GRANK       64
#define IK_FF          1152
#define IK_FF2         2304
#define IK_NE          128
#define IK_NU          8
#define IK_PROMPT_BUCKET_TILE 256
#define IK_V_UNPAD     200058
#define IK_MAXB        4096  /* (= IK_MAXB of inkling2.py and of the CPU build the whole-GPU modes use) */
#define IK_MAX_LOGIT_T 4
#define IK_LOGIT_ROWS 8          /* logits rows one forward returns (sampled drafting checks up to 8 tokens) */
#define IK_CHSCONV     (IK_GQADIM + IK_GQADIM + IK_D + IK_D)

#define IK_RMS_EPS     1e-6f
#define IK_EXP_SCALE   8.0f
#define IK_SITU_BETA   4.0f
#define IK_SITU_LBETA  25.0f
#define IK_QK_CLIP     22.627416610717773f
#define IK_REL_CLIP    8.0f
#define IK_LOG_FLOOR   8192.0f
#define IK_LOG_ALPHA   0.1f
#define IK_LOGIT_CAP   30.0f

#define QK_Q4    32
#define BQ4      18
#define QK_Q8    32
#define BQ8      34
#define QK_NV    64
#define BNV      36
#define QK_K     256
#define BQ5K     176
#define QK_IQ2   128
#define BIQ2_XXS 34
#define BIQ2_XS  38

#define TY_F32         0
#define TY_Q4_0        2
#define TY_Q8          8
#define TY_Q5K         13
#define TY_BF16        30
#define TY_NVFP4       40
#define TY_IQ2XXS_128  116
#define TY_IQ2XS_128   117

#define IK_MAX_DEV 4
#define IK_GU_ROWS 16
#define IK_GU_TOKENS 32
#define IK_GU_K 32
#define IK_BLAS_EXPERTS 16
#define IK_BLAS_TOKENS 256
#define IK_ATTN_BLAS_KEYS 4096
#define IK_ATTN_PEER_KEYS 32768
#define IK_DECODE_PEER_KEYS 32768
#define IK_INT8_OWNER_BEGIN (IK_DECODE_PEER_KEYS - 2048)
#define IK_INT8_KV_ROW (2 * IK_HD + 2 * 4)
#define IK_ATTN_BLAS_QUERIES 128

typedef struct { int tok; float m1, m2; } IkTop2;

#define IK_SLOT_MAX_JOBS 64
typedef struct {
    const unsigned char* src;
    unsigned char* dst;
    unsigned long long bytes;
} IkSlotCopyJob;

/* the jobs of one k_q8g16_mv_multi launch (shared by the device and host halves: plain C types only) */
#define MV_MAXJOB 6
typedef struct {
    const unsigned short* sc[MV_MAXJOB];
    const signed char* qs[MV_MAXJOB];
    const float* xf[MV_MAXJOB];
    const int* xq4[MV_MAXJOB];
    const float* xd[MV_MAXJOB];
    float* y[MV_MAXJOB];
    int rows[MV_MAXJOB];
    int ys[MV_MAXJOB];
    int g0[MV_MAXJOB + 1];
    int n, K, T;
} MvJobs;

/* ================================================================
 * PART 1: NVRTC Device Kernels (#ifdef __CUDACC__) â€” header-free!
 * ================================================================ */
#if defined(__CUDACC__) || defined(__HIPCC_RTC__)

/* AMD (hipRTC, kindi/inkling2_gpu.py on a ROCm host): IK_HIP. The kernels below are the CUDA text; the HIP
   spellings of the warp intrinsics, the fp16 conversions and dp4a as the card's int8 dot instruction (exact, the
   same integer) are here. IK_ARCH stands for __CUDA_ARCH__ in the kernels' choices: the dp4a forms on AMD.
   Wave32 (RDNA): a warp of 32 lanes as on NVIDIA. */
#if defined(__HIPCC_RTC__)
#define IK_HIP 1
#define IK_ARCH 610
#else
#define IK_HIP 0
#define IK_ARCH __CUDA_ARCH__
#endif

typedef signed char        int8_t;
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef int                int32_t;     /* hipRTC: the same types as its own (ROCm 6.3 declares them globally,
                                           later versions only in a namespace), so no conflict either way */
typedef unsigned int       uint32_t;
typedef long long          int64_t;
typedef unsigned long long uint64_t;
#if IK_HIP
#define __shfl_xor_sync(m, v, o) __shfl_xor((v), (o))
#define __shfl_sync(m, v, l) __shfl((v), (l))
#define __ballot_sync(m, p) ((unsigned int)__ballot(p))    /* wave32: the warp's lanes in the low 32 bits */
#define __ldg(p) (*(p))
#endif
#ifndef NULL
#define NULL 0
#endif

#include "inkling2_iq2_tables.h"

static __device__ __forceinline__ int32_t q4_unpack4(uint32_t u, int h) {
    uint32_t n = h ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    uint32_t t = n ^ 0x08080808u;
    return (int32_t)(t | ((t & 0x08080808u) * 30u));
}

static __device__ __forceinline__ int32_t iq2_apply_signs4(uint32_t g4, uint32_t m4) {
    uint32_t b = (m4 & 1u) | ((m4 & 2u) << 7) | ((m4 & 4u) << 14) | ((m4 & 8u) << 21);
    uint32_t mask = b * 255u;
    return (int32_t)((g4 ^ mask) + b);
}

static __device__ __forceinline__ float iq2_dot4_f32(uint32_t g4, uint32_t m4, float4 xf) {
    float s0 = (m4 & 1u) ? -xf.x : xf.x;
    float s1 = (m4 & 2u) ? -xf.y : xf.y;
    float s2 = (m4 & 4u) ? -xf.z : xf.z;
    float s3 = (m4 & 8u) ? -xf.w : xf.w;
    return (float)(g4 & 255u) * s0 + (float)((g4 >> 8) & 255u) * s1
         + (float)((g4 >> 16) & 255u) * s2 + (float)(g4 >> 24) * s3;
}

__device__ __forceinline__ float d_ldg(const float* p) {
#if IK_HIP || __CUDA_ARCH__ >= 320
    return __ldg(p);
#else
    return *p;
#endif
}

#if IK_HIP
static __device__ __forceinline__ int ik_dp4a(int a, int b, int c) {     /* four signed byte products added to c */
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) ||               \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
    return __builtin_amdgcn_sdot4(a, b, c, false);                       /* RDNA2: v_dot4_i32_i8 */
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||             \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1200__) ||        \
    defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);         /* RDNA3 / 3.5: v_dot4_i32_iu8 */
#else
    return c + (a << 24 >> 24) * (b << 24 >> 24) + (a << 16 >> 24) * (b << 16 >> 24) + (a << 8 >> 24) * (b << 8 >> 24)
             + (a >> 24) * (b >> 24);
#endif
}
#define __dp4a ik_dp4a
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
static __device__ __forceinline__ int __dp4a(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
#elif defined(__CUDA_ARCH__)
/* sm_5x (no dp4a instruction): the same four signed byte products in integer arithmetic, so the same result; the
   Q5_K int8 decode experts (k_q5k_moe_*_q, on by default) call __dp4a outside the sm_61 guards */
static __device__ __forceinline__ int __dp4a(int a, int b, int c) {
    return c + (a << 24 >> 24) * (b << 24 >> 24) + (a << 16 >> 24) * (b << 16 >> 24) + (a << 8 >> 24) * (b << 8 >> 24)
             + (a >> 24) * (b >> 24);
}
#endif

__device__ __forceinline__ float d_ue4m3(uint8_t x) {
#if defined(IK_KEPLER_E4M3_BITS) && __CUDA_ARCH__ == 350
    const uint32_t magnitude = x & 127u;
    // The seven magnitude bits already have the exponent and mantissa in FP32 order.
    const float normal = __uint_as_float((119u << 23) + (magnitude << 20));
    const float value = magnitude < 8u ? (float)magnitude * (1.0f / 1024.0f) : normal;
    return x == 0x7Fu ? 0.f : value;
#else
    if (x == 0 || x == 0x7Fu) return 0.0f;
    uint32_t e = (x >> 3) & 0xFu;
    uint32_t m = x & 7u;
    if (e == 0) return (float)m * (1.0f / 1024.0f);
    return __uint_as_float(((e + 119u) << 23) | (m << 20));
#endif
}

__device__ __forceinline__ float d_bf16(uint16_t u) {
    return __uint_as_float(((uint32_t)u) << 16);
}

#if IK_HIP
__device__ __forceinline__ float d_h2f(uint16_t h) {
    return (float)__builtin_bit_cast(_Float16, h);                    /* exact */
}

__device__ __forceinline__ uint16_t d_f2h(float x) {
    return __builtin_bit_cast(uint16_t, (_Float16)x);                 /* v_cvt_f16_f32: round to nearest even */
}
#else
__device__ __forceinline__ float d_h2f(uint16_t h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

__device__ __forceinline__ uint16_t d_f2h(float x) {
    uint16_t r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}
#endif

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v) {
    __shared__ float sm[8];
    int tid = threadIdx.x;
    v = warp_sum(v);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    __syncthreads();
    if (tid < 8) {
        /* only lanes 0-7 are here: the mask names exactly them. A full mask waits for lanes that never arrive and
           hangs on sm_70+ (independent thread scheduling); sm_61 and older did not notice. */
        float x = sm[tid];
        x += __shfl_xor_sync(0x000000FFu, x, 4);
        x += __shfl_xor_sync(0x000000FFu, x, 2);
        x += __shfl_xor_sync(0x000000FFu, x, 1);
        sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}

__device__ __forceinline__ float d_situ(float g, float u) {
    float sig = 1.0f / (1.0f + expf(-g));
    float act = IK_SITU_BETA * tanhf(g / IK_SITU_BETA) * sig;
    float upv = IK_SITU_LBETA * tanhf(u / IK_SITU_LBETA);
    return act * upv;
}

/* ---------------------------------------------------------------- Repack Kernels */
extern "C" __global__ void k_repack_q8_to_g16(const uint8_t* __restrict__ raw, int rows, int nb,
                                              uint16_t* __restrict__ d_sc, int8_t* __restrict__ d_qs) {
    int g = blockIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    int t = threadIdx.x;
    if (b >= nb) return;
    int r = t >> 1;
    int h = t & 1;
    int rr = g * 16 + r;
    size_t goff_b = ((size_t)g * nb + b);
    if (h == 0) {
        uint16_t sc = 0;
        if (rr < rows) {
            const uint8_t* src = raw + ((size_t)rr * nb + b) * BQ8;
            sc = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
        }
        d_sc[goff_b * 16 + r] = sc;
    }
    int4 qv = make_int4(0, 0, 0, 0);
    if (rr < rows) {
        const uint8_t* src = raw + ((size_t)rr * nb + b) * BQ8 + 2 + h * 16;
        uint32_t w0 = (uint32_t)src[0]  | ((uint32_t)src[1] << 8)  | ((uint32_t)src[2] << 16)  | ((uint32_t)src[3] << 24);
        uint32_t w1 = (uint32_t)src[4]  | ((uint32_t)src[5] << 8)  | ((uint32_t)src[6] << 16)  | ((uint32_t)src[7] << 24);
        uint32_t w2 = (uint32_t)src[8]  | ((uint32_t)src[9] << 8)  | ((uint32_t)src[10] << 16) | ((uint32_t)src[11] << 24);
        uint32_t w3 = (uint32_t)src[12] | ((uint32_t)src[13] << 8) | ((uint32_t)src[14] << 16) | ((uint32_t)src[15] << 24);
        qv = make_int4((int)w0, (int)w1, (int)w2, (int)w3);
    }
    ((int4*)(d_qs + goff_b * 512))[t] = qv;
}

extern "C" __global__ void k_repack_nvfp4_to_g16(const uint8_t* __restrict__ raw, int rows, int nb64,
                                                 uint8_t* __restrict__ d_sc, uint8_t* __restrict__ d_qs) {
    int g = blockIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    int t = threadIdx.x;
    if (b >= nb64) return;
    int r = t >> 1;
    int h = t & 1;
    int rr = g * 16 + r;
    size_t goff_b = ((size_t)g * nb64 + b);
    uint16_t sc2 = 0;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (rr < rows) {
        const uint8_t* src = raw + ((size_t)rr * nb64 + b) * BNV;
        sc2 = (uint16_t)src[h * 2] | ((uint16_t)src[h * 2 + 1] << 8);
        const uint8_t* p = src + 4 + h * 16;
        uint32_t w0 = (uint32_t)p[0]  | ((uint32_t)p[1] << 8)  | ((uint32_t)p[2] << 16)  | ((uint32_t)p[3] << 24);
        uint32_t w1 = (uint32_t)p[4]  | ((uint32_t)p[5] << 8)  | ((uint32_t)p[6] << 16)  | ((uint32_t)p[7] << 24);
        uint32_t w2 = (uint32_t)p[8]  | ((uint32_t)p[9] << 8)  | ((uint32_t)p[10] << 16) | ((uint32_t)p[11] << 24);
        uint32_t w3 = (uint32_t)p[12] | ((uint32_t)p[13] << 8) | ((uint32_t)p[14] << 16) | ((uint32_t)p[15] << 24);
        qv = make_uint4(w0, w1, w2, w3);
    }
    ((uint16_t*)(d_sc + goff_b * 64))[t] = sc2;
    ((uint4*)(d_qs + goff_b * 512))[t] = qv;
}

extern "C" __global__ void k_repack_q4_to_g16(const uint8_t* __restrict__ raw, int rows, int nb,
                                              uint16_t* __restrict__ d_sc, uint8_t* __restrict__ d_qs) {
    int g = blockIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    int t = threadIdx.x;
    if (b >= nb || t >= 16) return;
    int r = t;
    int rr = g * 16 + r;
    size_t goff_b = (size_t)g * nb + b;
    uint16_t sc = 0;
    uint4 qv = make_uint4(0, 0, 0, 0);
    if (rr < rows) {
        const uint8_t* src = raw + ((size_t)rr * nb + b) * BQ4;
        sc = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
        const uint8_t* p = src + 2;
        uint32_t w0 = (uint32_t)p[0]  | ((uint32_t)p[1] << 8)  | ((uint32_t)p[2] << 16)  | ((uint32_t)p[3] << 24);
        uint32_t w1 = (uint32_t)p[4]  | ((uint32_t)p[5] << 8)  | ((uint32_t)p[6] << 16)  | ((uint32_t)p[7] << 24);
        uint32_t w2 = (uint32_t)p[8]  | ((uint32_t)p[9] << 8)  | ((uint32_t)p[10] << 16) | ((uint32_t)p[11] << 24);
        uint32_t w3 = (uint32_t)p[12] | ((uint32_t)p[13] << 8) | ((uint32_t)p[14] << 16) | ((uint32_t)p[15] << 24);
        qv = make_uint4(w0, w1, w2, w3);
    }
    d_sc[goff_b * 16 + r] = sc;
    ((uint4*)(d_qs + goff_b * 256))[r] = qv;
}

extern "C" __global__ void k_repack_iq2xxs128(const uint8_t* __restrict__ raw, int rows, int nb128,
                                              uint8_t* __restrict__ d_sc, uint8_t* __restrict__ d_qs) {
    int g = blockIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    int t = threadIdx.x;
    if (b >= nb128 || t >= 16) return;
    int r = t;
    int rr = g * 16 + r;
    size_t goff_b = (size_t)g * nb128 + b;
    uint16_t* sc16 = (uint16_t*)(d_sc + goff_b * 32);
    uint32_t* qs32 = (uint32_t*)(d_qs + goff_b * 512);
    uint16_t hd = 0;
    uint32_t q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (rr < rows) {
        const uint8_t* src = raw + ((size_t)rr * nb128 + b) * BIQ2_XXS;
        hd = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
        const uint8_t* p = src + 2;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            q[w] = (uint32_t)p[4 * w + 0] | ((uint32_t)p[4 * w + 1] << 8)
                 | ((uint32_t)p[4 * w + 2] << 16) | ((uint32_t)p[4 * w + 3] << 24);
        }
    }
    sc16[r] = hd;
    #pragma unroll
    for (int w = 0; w < 8; w++) qs32[w * 16 + r] = q[w];
}

extern "C" __global__ void k_repack_iq2xs128(const uint8_t* __restrict__ raw, int rows, int nb128,
                                             uint8_t* __restrict__ d_sc, uint8_t* __restrict__ d_qs) {
    int g = blockIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    int t = threadIdx.x;
    if (b >= nb128 || t >= 16) return;
    int r = t;
    int rr = g * 16 + r;
    size_t goff_b = (size_t)g * nb128 + b;
    uint16_t* sc_hd  = (uint16_t*)(d_sc + goff_b * 96);
    uint32_t* sc_sub = (uint32_t*)(d_sc + goff_b * 96 + 32);
    uint32_t* qs32   = (uint32_t*)(d_qs + goff_b * 512);
    uint16_t hd = 0;
    uint32_t ssub = 0;
    uint32_t q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (rr < rows) {
        const uint8_t* src = raw + ((size_t)rr * nb128 + b) * BIQ2_XS;
        hd = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
        const uint8_t* p = src + 2;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            q[w] = (uint32_t)p[4 * w + 0] | ((uint32_t)p[4 * w + 1] << 8)
                 | ((uint32_t)p[4 * w + 2] << 16) | ((uint32_t)p[4 * w + 3] << 24);
        }
        const uint8_t* sp = src + 34;
        ssub = (uint32_t)sp[0] | ((uint32_t)sp[1] << 8) | ((uint32_t)sp[2] << 16) | ((uint32_t)sp[3] << 24);
    }
    sc_hd[r] = hd;
    sc_sub[r] = ssub;
    #pragma unroll
    for (int w = 0; w < 8; w++) qs32[w * 16 + r] = q[w];
}

extern "C" __global__ void k_quant_q8(const float* __restrict__ x, int K, int32_t* __restrict__ xq4, float* __restrict__ xd) {
    int t = blockIdx.y;
    int b = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    int nb = K >> 5;
    if (b >= nb) return;
    float v = x[(size_t)t * K + b * 32 + lane];
    float am = warp_max(fabsf(v));
    float sc = am * (1.0f / 127.0f);
    float is = sc != 0.0f ? (127.0f / am) : 0.0f;
    if (lane == 0) xd[(size_t)t * nb + b] = d_h2f(d_f2h(sc));
    int q = __float2int_rn(v * is);
    if (q > 127) q = 127; else if (q < -127) q = -127;
    uint32_t ub = (uint32_t)(q & 0xFF);
    uint32_t b0 = __shfl_sync(0xFFFFFFFFu, ub, (lane & ~3) + 0);
    uint32_t b1 = __shfl_sync(0xFFFFFFFFu, ub, (lane & ~3) + 1);
    uint32_t b2 = __shfl_sync(0xFFFFFFFFu, ub, (lane & ~3) + 2);
    uint32_t b3 = __shfl_sync(0xFFFFFFFFu, ub, (lane & ~3) + 3);
    if ((lane & 3) == 0) {
        xq4[((size_t)t * nb + b) * 8 + (lane >> 2)] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
}

/* P4 prompt experts: the activation of the gate and up pair rows and its int8 quantization in one pass (k_xt_situ then
   k_quant_q8 wrote and re-read the float rows; the same bits) */
extern "C" __global__ void k_xt_situ_q(const float* __restrict__ gr, const float* __restrict__ ur, int32_t* __restrict__ xq4,
                                       float* __restrict__ xd) {
    int t = blockIdx.y;
    int b = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    const int K = IK_FF, nb = IK_FF >> 5;
    if (b >= nb) return;
    size_t i = (size_t)t * K + b * 32 + lane;
    float v = d_situ(gr[i], ur[i]);
    float am = warp_max(fabsf(v));
    float sc = am * (1.0f / 127.0f);
    float is = sc != 0.0f ? (127.0f / am) : 0.0f;
    if (lane == 0) xd[(size_t)t * nb + b] = d_h2f(d_f2h(sc));
    int q = __float2int_rn(v * is);
    if (q > 127) q = 127; else if (q < -127) q = -127;
    uint32_t ub = (uint32_t)(q & 0xFF);
    uint32_t b0 = __shfl_sync(0xFFFFFFFFu, ub, (lane & ~3) + 0);
    uint32_t b1 = __shfl_sync(0xFFFFFFFFu, ub, (lane & ~3) + 1);
    uint32_t b2 = __shfl_sync(0xFFFFFFFFu, ub, (lane & ~3) + 2);
    uint32_t b3 = __shfl_sync(0xFFFFFFFFu, ub, (lane & ~3) + 3);
    if ((lane & 3) == 0) xq4[((size_t)t * nb + b) * 8 + (lane >> 2)] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

/* Expand the same g16 scales and signed weights consumed by the Kepler FP32 path. */
extern "C" __global__ void k_q8g16_unpack_blas(const uint16_t* sc, const int8_t* qs,
                                                int rows, int width, float* unpacked) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= width || r >= rows) return;
    size_t slab = (size_t)(r >> 4) * (width >> 5) + (k >> 5);
    float scale = d_h2f(sc[slab * 16 + (r & 15)]);
    unpacked[(size_t)r * width + k] =
        scale * (float)qs[slab * 512 + (r & 15) * 32 + (k & 31)];
}

extern "C" __global__ void k_q8g16_mm(const uint16_t* __restrict__ w_sc, const int8_t* __restrict__ w_qs,
                                      int rows, int K, int T,
                                      const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
                                      float* __restrict__ y, int ys) {
    int g = blockIdx.x * blockDim.y + threadIdx.y;
    int t = threadIdx.x;
    int r = t >> 1;
    int h = t & 1;
    int rr = g * 16 + r;
    if (g * 16 >= rows) return;
    int nb = K >> 5;
    int t0 = blockIdx.z * 4;
    int nt = T - t0;
    if (nt > 4) nt = 4;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

#if IK_ARCH >= 610
    const int xoff = h * 4;
    for (int b = 0; b < nb; b++) {
        size_t boff = (size_t)g * nb + b;
        float ws = d_h2f(w_sc[boff * 16 + r]);
        int4 wv = ((const int4*)(w_qs + boff * 512))[t];
        int xb = b * 8 + xoff;
        int db = b;
        {
            const int32_t* xp0 = xq4 + ((size_t)t0 * nb) * 8 + xb;
            int4 xv0 = *(const int4*)xp0;
            int isum = __dp4a(wv.x, xv0.x, 0);
            isum = __dp4a(wv.y, xv0.y, isum);
            isum = __dp4a(wv.z, xv0.z, isum);
            isum = __dp4a(wv.w, xv0.w, isum);
            acc0 = fmaf((float)isum, ws * xd[(size_t)t0 * nb + db], acc0);
        }
        if (nt > 1) {
            const int32_t* xp1 = xq4 + ((size_t)(t0 + 1) * nb) * 8 + xb;
            int4 xv1 = *(const int4*)xp1;
            int isum = __dp4a(wv.x, xv1.x, 0);
            isum = __dp4a(wv.y, xv1.y, isum);
            isum = __dp4a(wv.z, xv1.z, isum);
            isum = __dp4a(wv.w, xv1.w, isum);
            acc1 = fmaf((float)isum, ws * xd[(size_t)(t0 + 1) * nb + db], acc1);
        }
        if (nt > 2) {
            const int32_t* xp2 = xq4 + ((size_t)(t0 + 2) * nb) * 8 + xb;
            int4 xv2 = *(const int4*)xp2;
            int isum = __dp4a(wv.x, xv2.x, 0);
            isum = __dp4a(wv.y, xv2.y, isum);
            isum = __dp4a(wv.z, xv2.z, isum);
            isum = __dp4a(wv.w, xv2.w, isum);
            acc2 = fmaf((float)isum, ws * xd[(size_t)(t0 + 2) * nb + db], acc2);
        }
        if (nt > 3) {
            const int32_t* xp3 = xq4 + ((size_t)(t0 + 3) * nb) * 8 + xb;
            int4 xv3 = *(const int4*)xp3;
            int isum = __dp4a(wv.x, xv3.x, 0);
            isum = __dp4a(wv.y, xv3.y, isum);
            isum = __dp4a(wv.z, xv3.z, isum);
            isum = __dp4a(wv.w, xv3.w, isum);
            acc3 = fmaf((float)isum, ws * xd[(size_t)(t0 + 3) * nb + db], acc3);
        }
    }
#else
    (void)xq4; (void)xd;
    if (nt == 1) {
        const float* xp0 = xf + (size_t)t0 * K;
        for (int b = 0; b < nb; b++) {
            size_t boff = (size_t)g * nb + b;
            float ws = d_h2f(w_sc[boff * 16 + r]);
            int4 wv = ((const int4*)(w_qs + boff * 512))[t];
            int k0 = b * 32 + h * 16;
            uint32_t u[4] = {(uint32_t)wv.x, (uint32_t)wv.y, (uint32_t)wv.z, (uint32_t)wv.w};
            float d = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t p = u[j];
                float4 xv = *(const float4*)(xp0 + k0 + j * 4);
                d = fmaf((float)((int32_t)(p << 24) >> 24), xv.x, d);
                d = fmaf((float)((int32_t)(p << 16) >> 24), xv.y, d);
                d = fmaf((float)((int32_t)(p << 8)  >> 24), xv.z, d);
                d = fmaf((float)((int32_t)p >> 24),         xv.w, d);
            }
            acc0 = fmaf(d, ws, acc0);
        }
    } else {
        for (int b = 0; b < nb; b++) {
            size_t boff = (size_t)g * nb + b;
            float ws = d_h2f(w_sc[boff * 16 + r]);
            int4 wv = ((const int4*)(w_qs + boff * 512))[t];
            int k0 = b * 32 + h * 16;
            uint32_t u[4] = {(uint32_t)wv.x, (uint32_t)wv.y, (uint32_t)wv.z, (uint32_t)wv.w};
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t p = u[j];
                float f0 = (float)((int32_t)(p << 24) >> 24);
                float f1 = (float)((int32_t)(p << 16) >> 24);
                float f2 = (float)((int32_t)(p << 8)  >> 24);
                float f3 = (float)((int32_t)p >> 24);
                float4 xv0 = *(const float4*)(xf + (size_t)t0 * K + k0 + j * 4);
                d0 = fmaf(f0, xv0.x, fmaf(f1, xv0.y, fmaf(f2, xv0.z, fmaf(f3, xv0.w, d0))));
                float4 xv1 = *(const float4*)(xf + (size_t)(t0 + 1) * K + k0 + j * 4);
                d1 = fmaf(f0, xv1.x, fmaf(f1, xv1.y, fmaf(f2, xv1.z, fmaf(f3, xv1.w, d1))));
                if (nt > 2) {
                    float4 xv2 = *(const float4*)(xf + (size_t)(t0 + 2) * K + k0 + j * 4);
                    d2 = fmaf(f0, xv2.x, fmaf(f1, xv2.y, fmaf(f2, xv2.z, fmaf(f3, xv2.w, d2))));
                }
                if (nt > 3) {
                    float4 xv3 = *(const float4*)(xf + (size_t)(t0 + 3) * K + k0 + j * 4);
                    d3 = fmaf(f0, xv3.x, fmaf(f1, xv3.y, fmaf(f2, xv3.z, fmaf(f3, xv3.w, d3))));
                }
            }
            acc0 = fmaf(d0, ws, acc0);
            acc1 = fmaf(d1, ws, acc1);
            if (nt > 2) acc2 = fmaf(d2, ws, acc2);
            if (nt > 3) acc3 = fmaf(d3, ws, acc3);
        }
    }
#endif

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    if (nt > 1) acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    if (nt > 2) acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, 1);
    if (nt > 3) acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, 1);
    if (h == 0 && rr < rows) {
        y[(size_t)t0 * ys + rr] = acc0;
        if (nt > 1) y[(size_t)(t0 + 1) * ys + rr] = acc1;
        if (nt > 2) y[(size_t)(t0 + 2) * ys + rr] = acc2;
        if (nt > 3) y[(size_t)(t0 + 3) * ys + rr] = acc3;
    }
}

extern "C" __global__ void k_q4g16_mm(const uint16_t* __restrict__ w_sc, const int8_t* __restrict__ w_qs,
                                      int rows, int K, int T,
                                      const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
                                      float* __restrict__ y, int ys) {
    int g = blockIdx.x * blockDim.y + threadIdx.y;
    int t = threadIdx.x;
    int r = t >> 1;
    int h = t & 1;
    int rr = g * 16 + r;
    if (g * 16 >= rows) return;
    int nb = K >> 5;
    int t0 = blockIdx.z * 4;
    int nt = T - t0;
    if (nt > 4) nt = 4;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

#if IK_ARCH >= 610
    (void)xf;
    const int xoff = h * 4;
    for (int b = 0; b < nb; b++) {
        size_t boff = (size_t)g * nb + b;
        float ws = d_h2f(w_sc[boff * 16 + r]);
        uint4 wv = ((const uint4*)((const uint8_t*)w_qs + boff * 256))[r];
        int32_t p0 = q4_unpack4(wv.x, h), p1 = q4_unpack4(wv.y, h), p2 = q4_unpack4(wv.z, h), p3 = q4_unpack4(wv.w, h);
        int xb = b * 8 + xoff;
        for (int i = 0; i < nt; i++) {
            const int32_t* xp = xq4 + ((size_t)(t0 + i) * nb) * 8 + xb;
            int4 xv = *(const int4*)xp;
            int isum = __dp4a(p0, xv.x, 0);
            isum = __dp4a(p1, xv.y, isum);
            isum = __dp4a(p2, xv.z, isum);
            isum = __dp4a(p3, xv.w, isum);
            float dx = ws * xd[(size_t)(t0 + i) * nb + b];
            if (i == 0) acc0 = fmaf((float)isum, dx, acc0);
            else if (i == 1) acc1 = fmaf((float)isum, dx, acc1);
            else if (i == 2) acc2 = fmaf((float)isum, dx, acc2);
            else acc3 = fmaf((float)isum, dx, acc3);
        }
    }
#else
    (void)xq4; (void)xd;
    if (nt == 1) {
        const float* xp0 = xf + (size_t)t0 * K;
        for (int b = 0; b < nb; b++) {
            size_t boff = (size_t)g * nb + b;
            float ws = d_h2f(w_sc[boff * 16 + r]);
            uint4 wv = ((const uint4*)((const uint8_t*)w_qs + boff * 256))[r];
            uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
            int k0 = b * 32 + h * 16;
            float d = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t n = h ? ((u[j] >> 4) & 0x0F0F0F0Fu) : (u[j] & 0x0F0F0F0Fu);
                float4 xv = *(const float4*)(xp0 + k0 + j * 4);
                d = fmaf((float)((int)(n & 15u) - 8), xv.x, d);
                d = fmaf((float)((int)((n >> 8) & 15u) - 8), xv.y, d);
                d = fmaf((float)((int)((n >> 16) & 15u) - 8), xv.z, d);
                d = fmaf((float)((int)(n >> 24) - 8), xv.w, d);
            }
            acc0 = fmaf(d, ws, acc0);
        }
    } else {
        for (int b = 0; b < nb; b++) {
            size_t boff = (size_t)g * nb + b;
            float ws = d_h2f(w_sc[boff * 16 + r]);
            uint4 wv = ((const uint4*)((const uint8_t*)w_qs + boff * 256))[r];
            uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
            int k0 = b * 32 + h * 16;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t n = h ? ((u[j] >> 4) & 0x0F0F0F0Fu) : (u[j] & 0x0F0F0F0Fu);
                float f0 = (float)((int)(n & 15u) - 8);
                float f1 = (float)((int)((n >> 8) & 15u) - 8);
                float f2 = (float)((int)((n >> 16) & 15u) - 8);
                float f3 = (float)((int)(n >> 24) - 8);
                float4 xv0 = *(const float4*)(xf + (size_t)t0 * K + k0 + j * 4);
                d0 = fmaf(f0, xv0.x, fmaf(f1, xv0.y, fmaf(f2, xv0.z, fmaf(f3, xv0.w, d0))));
                float4 xv1 = *(const float4*)(xf + (size_t)(t0 + 1) * K + k0 + j * 4);
                d1 = fmaf(f0, xv1.x, fmaf(f1, xv1.y, fmaf(f2, xv1.z, fmaf(f3, xv1.w, d1))));
                if (nt > 2) {
                    float4 xv2 = *(const float4*)(xf + (size_t)(t0 + 2) * K + k0 + j * 4);
                    d2 = fmaf(f0, xv2.x, fmaf(f1, xv2.y, fmaf(f2, xv2.z, fmaf(f3, xv2.w, d2))));
                }
                if (nt > 3) {
                    float4 xv3 = *(const float4*)(xf + (size_t)(t0 + 3) * K + k0 + j * 4);
                    d3 = fmaf(f0, xv3.x, fmaf(f1, xv3.y, fmaf(f2, xv3.z, fmaf(f3, xv3.w, d3))));
                }
            }
            acc0 = fmaf(d0, ws, acc0);
            acc1 = fmaf(d1, ws, acc1);
            if (nt > 2) acc2 = fmaf(d2, ws, acc2);
            if (nt > 3) acc3 = fmaf(d3, ws, acc3);
        }
    }
#endif

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    if (nt > 1) acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    if (nt > 2) acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, 1);
    if (nt > 3) acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, 1);
    if (h == 0 && rr < rows) {
        y[(size_t)t0 * ys + rr] = acc0;
        if (nt > 1) y[(size_t)(t0 + 1) * ys + rr] = acc1;
        if (nt > 2) y[(size_t)(t0 + 2) * ys + rr] = acc2;
        if (nt > 3) y[(size_t)(t0 + 3) * ys + rr] = acc3;
    }
}

extern "C" __global__ void k_f32_mm(const float* __restrict__ w, int rows, int K, int T,
                                    const float* __restrict__ x, int xs, float* __restrict__ y, int ys) {
    int rr = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    if (rr >= rows) return;
    int t0 = blockIdx.z * 4;
    int nt = T - t0;
    if (nt > 4) nt = 4;
    const float* wr = w + (size_t)rr * K;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = lane; k < K; k += 32) {
        float wv = wr[k];
        a0 = fmaf(wv, x[(size_t)t0 * xs + k], a0);
        if (nt > 1) a1 = fmaf(wv, x[(size_t)(t0 + 1) * xs + k], a1);
        if (nt > 2) a2 = fmaf(wv, x[(size_t)(t0 + 2) * xs + k], a2);
        if (nt > 3) a3 = fmaf(wv, x[(size_t)(t0 + 3) * xs + k], a3);
    }
    a0 = warp_sum(a0);
    if (nt > 1) a1 = warp_sum(a1);
    if (nt > 2) a2 = warp_sum(a2);
    if (nt > 3) a3 = warp_sum(a3);
    if (lane == 0) {
        y[(size_t)t0 * ys + rr] = a0;
        if (nt > 1) y[(size_t)(t0 + 1) * ys + rr] = a1;
        if (nt > 2) y[(size_t)(t0 + 2) * ys + rr] = a2;
        if (nt > 3) y[(size_t)(t0 + 3) * ys + rr] = a3;
    }
}

/* fp32 products for prompt chunks (the router, the loop-control down projection): a tiled GEMM, y[t][r] =
   sum_k w[r][k] x[t][k]. A block computes 64 tokens x 64 rows from 32-wide K tiles in shared memory, each of its 256
   threads 4 x 4 outputs (k in order per output). k_f32_mm16 reads every weight once per 16 tokens from L2 and every
   x row once per weight row. */
#define F32T_M 64
#define F32T_N 64
#define F32T_K 32
extern "C" __global__ void __launch_bounds__(256) k_f32_gemm_t(const float* __restrict__ w, int rows, int K, int T,
                                                              const float* __restrict__ x, int xs,
                                                              float* __restrict__ y, int ys) {
    __shared__ float Ws[F32T_K][F32T_N + 4], Xs[F32T_K][F32T_M + 4];
    int r0 = blockIdx.x * F32T_N, t0 = blockIdx.y * F32T_M, tid = threadIdx.x;
    int tr = (tid & 15) * 4, tt = (tid >> 4) * 4;   /* this thread's 4 rows and 4 tokens inside the tile */
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < K; k0 += F32T_K) {
        for (int i = tid; i < F32T_K * F32T_N; i += 256) {
            int rr = i / F32T_K, kk = i % F32T_K;          /* coalesced along k */
            int r = r0 + rr, k = k0 + kk;
            Ws[kk][rr] = (r < rows && k < K) ? w[(size_t)r * K + k] : 0.f;
        }
        for (int i = tid; i < F32T_K * F32T_M; i += 256) {
            int ti = i / F32T_K, kk = i % F32T_K;
            int t = t0 + ti, k = k0 + kk;
            Xs[kk][ti] = (t < T && k < K) ? x[(size_t)t * xs + k] : 0.f;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < F32T_K; kk++) {
            float4 wv = *(const float4*)&Ws[kk][tr];
            float4 xv = *(const float4*)&Xs[kk][tt];
            float wr[4] = {wv.x, wv.y, wv.z, wv.w}, xr[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(wr[i], xr[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int t = t0 + tt + j;
        if (t >= T) continue;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = r0 + tr + i;
            if (r < rows) y[(size_t)t * ys + r] = acc[i][j];
        }
    }
}

/* the same with 32 x 32 tiles (2 x 2 outputs per thread): four times the blocks, for few rows or few tokens */
extern "C" __global__ void __launch_bounds__(256) k_f32_gemm_s(const float* __restrict__ w, int rows, int K, int T,
                                                              const float* __restrict__ x, int xs,
                                                              float* __restrict__ y, int ys) {
    __shared__ float Ws[F32T_K][32 + 4], Xs[F32T_K][32 + 4];
    int r0 = blockIdx.x * 32, t0 = blockIdx.y * 32, tid = threadIdx.x;
    int tr = (tid & 15) * 2, tt = (tid >> 4) * 2;
    float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
    for (int k0 = 0; k0 < K; k0 += F32T_K) {
        for (int i = tid; i < F32T_K * 32; i += 256) {
            int rr = i / F32T_K, kk = i % F32T_K;
            int r = r0 + rr, k = k0 + kk, t = t0 + rr;
            Ws[kk][rr] = (r < rows && k < K) ? w[(size_t)r * K + k] : 0.f;
            Xs[kk][rr] = (t < T && k < K) ? x[(size_t)t * xs + k] : 0.f;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < F32T_K; kk++) {
            float2 wv = *(const float2*)&Ws[kk][tr];
            float2 xv = *(const float2*)&Xs[kk][tt];
            a00 = fmaf(wv.x, xv.x, a00); a01 = fmaf(wv.x, xv.y, a01);
            a10 = fmaf(wv.y, xv.x, a10); a11 = fmaf(wv.y, xv.y, a11);
        }
        __syncthreads();
    }
    int r = r0 + tr, t = t0 + tt;
    if (t < T) {
        if (r < rows) y[(size_t)t * ys + r] = a00;
        if (r + 1 < rows) y[(size_t)t * ys + r + 1] = a10;
    }
    if (t + 1 < T) {
        if (r < rows) y[(size_t)(t + 1) * ys + r] = a01;
        if (r + 1 < rows) y[(size_t)(t + 1) * ys + r + 1] = a11;
    }
}

/* k_f32_mm for prompt chunks: 16 tokens per warp (each weight read once per 16 tokens, not 4); per token the same
   lane-strided sum and warp_sum as k_f32_mm, so the same bits (the router's choices do not move) */
extern "C" __global__ void k_f32_mm16(const float* __restrict__ w, int rows, int K, int T,
                                      const float* __restrict__ x, int xs, float* __restrict__ y, int ys) {
    int rr = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    if (rr >= rows) return;
    int t0 = blockIdx.z * 16;
    int nt = T - t0;
    if (nt > 16) nt = 16;
    const float* wr = w + (size_t)rr * K;
    float a[16];
#pragma unroll
    for (int i = 0; i < 16; i++) a[i] = 0.f;
    for (int k = lane; k < K; k += 32) {
        float wv = wr[k];
#pragma unroll
        for (int i = 0; i < 16; i++)
            if (i < nt) a[i] = fmaf(wv, x[(size_t)(t0 + i) * xs + k], a[i]);
    }
#pragma unroll
    for (int i = 0; i < 16; i++) {
        if (i < nt) {
            float v = warp_sum(a[i]);
            if (lane == 0) y[(size_t)(t0 + i) * ys + rr] = v;
        }
    }
}

extern "C" __global__ void k_bf16_mm(const uint16_t* __restrict__ w, int rows, int K, int T,
                                     const float* __restrict__ x, int xs, float* __restrict__ y, int ys) {
    int rr = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    if (rr >= rows) return;
    const uint16_t* wr = w + (size_t)rr * K;
    for (int t = blockIdx.z; t < T; t += gridDim.z) {
        const float* xt = x + (size_t)t * xs;
        float a = 0.f;
        for (int k = lane; k < K; k += 32) a = fmaf(d_bf16(wr[k]), xt[k], a);
        a = warp_sum(a);
        if (lane == 0) y[(size_t)t * ys + rr] = a;
    }
}

/* ---------------------------------------------------------------- NVFP4G16 & Q5_K MoE Kernels */
__device__ __forceinline__ float init_fp4_lut_f(int lane) {
    int m = (lane < 16) ? (int)((0xC8643210u >> ((lane & 7) << 2)) & 0xFu) : 0;
    return (float)((lane & 8) ? -m : m);
}

__device__ __forceinline__ uint32_t init_fp4_lut_i(int lane) {
    int m = (lane < 16) ? (int)((0xC8643210u >> ((lane & 7) << 2)) & 0xFu) : 0;
    return (uint32_t)(uint8_t)((lane & 8) ? -m : m);
}

template<bool Shared>
__device__ __forceinline__ float nvfp4_lookup(unsigned int code, float lane_value, const float* table) {
    return Shared ? table[code] : __shfl_sync(0xFFFFFFFFu, lane_value, code);
}

__device__ __forceinline__ float nvfp4_word_1(
        uint32_t v, float lut_f, const float* __restrict__ xp, int k_lo, int k_hi, float p) {
    float4 xlo = *(const float4*)(xp + k_lo);
    float4 xhi = *(const float4*)(xp + k_hi);
    p = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 0)  & 15u)), xlo.x, p);
    p = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 8)  & 15u)), xlo.y, p);
    p = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 16) & 15u)), xlo.z, p);
    p = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 24) & 15u)), xlo.w, p);
    p = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 4)  & 15u)), xhi.x, p);
    p = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 12) & 15u)), xhi.y, p);
    p = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 20) & 15u)), xhi.z, p);
    p = fmaf(__shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 28) & 15u)), xhi.w, p);
    return p;
}

template<bool Shared>
__device__ __forceinline__ float nvfp4_word_1_special(
        uint32_t v, float lut_f, const float* __restrict__ xp, int k_lo, int k_hi, float p,
        const float* table) {
    float4 xlo = *(const float4*)(xp + k_lo);
    float4 xhi = *(const float4*)(xp + k_hi);
    p = fmaf(nvfp4_lookup<Shared>((v >> 0)  & 15u, lut_f, table), xlo.x, p);
    p = fmaf(nvfp4_lookup<Shared>((v >> 8)  & 15u, lut_f, table), xlo.y, p);
    p = fmaf(nvfp4_lookup<Shared>((v >> 16) & 15u, lut_f, table), xlo.z, p);
    p = fmaf(nvfp4_lookup<Shared>((v >> 24) & 15u, lut_f, table), xlo.w, p);
    p = fmaf(nvfp4_lookup<Shared>((v >> 4)  & 15u, lut_f, table), xhi.x, p);
    p = fmaf(nvfp4_lookup<Shared>((v >> 12) & 15u, lut_f, table), xhi.y, p);
    p = fmaf(nvfp4_lookup<Shared>((v >> 20) & 15u, lut_f, table), xhi.z, p);
    p = fmaf(nvfp4_lookup<Shared>((v >> 28) & 15u, lut_f, table), xhi.w, p);
    return p;
}

__device__ __forceinline__ void nvfp4_word_n(
        uint32_t v, float lut_f, const float* xp0, const float* xp1, const float* xp2, const float* xp3,
        int nt, int k_lo, int k_hi, float* p) {
    float f0 = __shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 0)  & 15u));
    float f1 = __shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 8)  & 15u));
    float f2 = __shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 16) & 15u));
    float f3 = __shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 24) & 15u));
    float f4 = __shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 4)  & 15u));
    float f5 = __shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 12) & 15u));
    float f6 = __shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 20) & 15u));
    float f7 = __shfl_sync(0xFFFFFFFFu, lut_f, (int)((v >> 28) & 15u));
    const float* xps[4] = {xp0, xp1, xp2, xp3};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        if (i >= nt) break;
        float4 xlo = *(const float4*)(xps[i] + k_lo);
        float4 xhi = *(const float4*)(xps[i] + k_hi);
        p[i] = fmaf(f0, xlo.x, fmaf(f1, xlo.y, fmaf(f2, xlo.z, fmaf(f3, xlo.w,
               fmaf(f4, xhi.x, fmaf(f5, xhi.y, fmaf(f6, xhi.z, fmaf(f7, xhi.w, p[i]))))))));
    }
}

__device__ __forceinline__ float nvfp4_step_1_f(
        uint32_t s2, const uint4& qv, float lut_f, const float* __restrict__ xp, int k0, float acc) {
    float d0 = d_ue4m3((uint8_t)(s2 & 0xFFu));
    float d1 = d_ue4m3((uint8_t)(s2 >> 8));
    float p0 = nvfp4_word_1(qv.x, lut_f, xp, k0 + 0,  k0 + 8,  0.f);
    p0       = nvfp4_word_1(qv.y, lut_f, xp, k0 + 4,  k0 + 12, p0);
    float p1 = nvfp4_word_1(qv.z, lut_f, xp, k0 + 16, k0 + 24, 0.f);
    p1       = nvfp4_word_1(qv.w, lut_f, xp, k0 + 20, k0 + 28, p1);
    acc = fmaf(p0, d0, acc);
    return fmaf(p1, d1, acc);
}

template<bool Shared>
__device__ __forceinline__ float nvfp4_step_1_f_special(
        uint32_t s2, const uint4& qv, float lut_f, const float* __restrict__ xp, int k0, float acc,
        const float* table) {
    float d0 = d_ue4m3((uint8_t)(s2 & 0xFFu));
    float d1 = d_ue4m3((uint8_t)(s2 >> 8));
    float p0 = nvfp4_word_1_special<Shared>(qv.x, lut_f, xp, k0 + 0,  k0 + 8,  0.f, table);
    p0       = nvfp4_word_1_special<Shared>(qv.y, lut_f, xp, k0 + 4,  k0 + 12, p0, table);
    float p1 = nvfp4_word_1_special<Shared>(qv.z, lut_f, xp, k0 + 16, k0 + 24, 0.f, table);
    p1       = nvfp4_word_1_special<Shared>(qv.w, lut_f, xp, k0 + 20, k0 + 28, p1, table);
    acc = fmaf(p0, d0, acc);
    return fmaf(p1, d1, acc);
}

__device__ __forceinline__ void nvfp4_step_paired_f(
        uint32_t gate_scale, const uint4& gate_codes, uint32_t up_scale, const uint4& up_codes,
        float lut, const float* __restrict__ xp, int k0, float& gate, float& up) {
    const uint32_t packed_gate[4] = {gate_codes.x, gate_codes.y, gate_codes.z, gate_codes.w};
    const uint32_t packed_up[4] = {up_codes.x, up_codes.y, up_codes.z, up_codes.w};
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        float sum_gate = 0.f, sum_up = 0.f;
        #pragma unroll
        for (int word = 0; word < 2; ++word) {
            int offset = k0 + half * 16 + word * 4;
            float4 lo = *(const float4*)(xp + offset);
            float4 hi = *(const float4*)(xp + offset + 8);
            const float activations[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            uint32_t g = packed_gate[2 * half + word], u = packed_up[2 * half + word];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int shift = (j & 3) * 8 + (j >> 2) * 4;
                unsigned int gi = (g >> shift) & 15u, ui = (u >> shift) & 15u;
                float g_weight = __shfl_sync(0xFFFFFFFFu, lut, gi);
                float u_weight = __shfl_sync(0xFFFFFFFFu, lut, ui);
                sum_gate = fmaf(g_weight, activations[j], sum_gate);
                sum_up = fmaf(u_weight, activations[j], sum_up);
            }
        }
        gate = fmaf(sum_gate, d_ue4m3((uint8_t)(gate_scale >> (8 * half))), gate);
        up = fmaf(sum_up, d_ue4m3((uint8_t)(up_scale >> (8 * half))), up);
    }
}

__device__ __forceinline__ void nvfp4_step_n_f(
        uint32_t s2, const uint4& qv, float lut_f,
        const float* xp0, const float* xp1, const float* xp2, const float* xp3,
        int nt, int k0, float* acc) {
    float d0 = d_ue4m3((uint8_t)(s2 & 0xFFu));
    float d1 = d_ue4m3((uint8_t)(s2 >> 8));
    float p0[4] = {0.f, 0.f, 0.f, 0.f};
    float p1[4] = {0.f, 0.f, 0.f, 0.f};
    nvfp4_word_n(qv.x, lut_f, xp0, xp1, xp2, xp3, nt, k0 + 0,  k0 + 8,  p0);
    nvfp4_word_n(qv.y, lut_f, xp0, xp1, xp2, xp3, nt, k0 + 4,  k0 + 12, p0);
    nvfp4_word_n(qv.z, lut_f, xp0, xp1, xp2, xp3, nt, k0 + 16, k0 + 24, p1);
    nvfp4_word_n(qv.w, lut_f, xp0, xp1, xp2, xp3, nt, k0 + 20, k0 + 28, p1);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        if (i < nt) {
            acc[i] = fmaf(p0[i], d0, acc[i]);
            acc[i] = fmaf(p1[i], d1, acc[i]);
        }
    }
}

#if IK_ARCH >= 610
#if defined(IK_NVFP4_BYTE_PERM) && !IK_HIP && IK_ARCH >= 800
/* Decode four signed FP4 codes, one in the low nibble of each input byte. */
__device__ __forceinline__ int32_t nvfp4_permute_bytes(uint32_t nibbles) {
    const uint32_t codes = nibbles & 0x07070707u;
    const uint32_t selectors = (codes & 7u) | ((codes >> 4) & 0x70u)
                             | ((codes >> 8) & 0x700u) | ((codes >> 12) & 0x7000u);
    const uint32_t positive = __byte_perm(0x03020100u, 0x0c080604u, selectors);
    const uint32_t negative = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, selectors);
    const uint32_t signs = ((nibbles & 0x08080808u) >> 3) * 255u;
    return (int32_t)((positive & ~signs) | (negative & signs));
}
#endif

__device__ __forceinline__ int32_t pack4_fp4_lo(uint32_t w, uint32_t lut_i) {
#if defined(IK_NVFP4_BYTE_PERM) && !IK_HIP && IK_ARCH >= 800
    return nvfp4_permute_bytes(w);
#else
    uint32_t b0 = __shfl_sync(0xFFFFFFFFu, lut_i, (int)((w >> 0)  & 15u));
    uint32_t b1 = __shfl_sync(0xFFFFFFFFu, lut_i, (int)((w >> 8)  & 15u));
    uint32_t b2 = __shfl_sync(0xFFFFFFFFu, lut_i, (int)((w >> 16) & 15u));
    uint32_t b3 = __shfl_sync(0xFFFFFFFFu, lut_i, (int)((w >> 24) & 15u));
    return (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
#endif
}

__device__ __forceinline__ int32_t pack4_fp4_hi(uint32_t w, uint32_t lut_i) {
#if defined(IK_NVFP4_BYTE_PERM) && !IK_HIP && IK_ARCH >= 800
    return nvfp4_permute_bytes(w >> 4);
#else
    uint32_t b0 = __shfl_sync(0xFFFFFFFFu, lut_i, (int)((w >> 4)  & 15u));
    uint32_t b1 = __shfl_sync(0xFFFFFFFFu, lut_i, (int)((w >> 12) & 15u));
    uint32_t b2 = __shfl_sync(0xFFFFFFFFu, lut_i, (int)((w >> 20) & 15u));
    uint32_t b3 = __shfl_sync(0xFFFFFFFFu, lut_i, (int)((w >> 28) & 15u));
    return (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
#endif
}

__device__ __forceinline__ float nvfp4_step_1_dp4a(
        uint32_t s2, const uint4& qv, uint32_t lut_i, int h, int b,
        const int32_t* __restrict__ xq4, const float* __restrict__ xd, float acc) {
    float xds = xd[b * 2 + h];
    int x0 = (b * 2 + h) * 8;
    int is0 = __dp4a(pack4_fp4_lo(qv.x, lut_i), xq4[x0 + 0], 0);
    is0 =     __dp4a(pack4_fp4_lo(qv.y, lut_i), xq4[x0 + 1], is0);
    is0 =     __dp4a(pack4_fp4_hi(qv.x, lut_i), xq4[x0 + 2], is0);
    is0 =     __dp4a(pack4_fp4_hi(qv.y, lut_i), xq4[x0 + 3], is0);
    int is1 = __dp4a(pack4_fp4_lo(qv.z, lut_i), xq4[x0 + 4], 0);
    is1 =     __dp4a(pack4_fp4_lo(qv.w, lut_i), xq4[x0 + 5], is1);
    is1 =     __dp4a(pack4_fp4_hi(qv.z, lut_i), xq4[x0 + 6], is1);
    is1 =     __dp4a(pack4_fp4_hi(qv.w, lut_i), xq4[x0 + 7], is1);
    acc = fmaf((float)is0, d_ue4m3((uint8_t)(s2 & 0xFFu)) * xds, acc);
    return fmaf((float)is1, d_ue4m3((uint8_t)(s2 >> 8)) * xds, acc);
}

__device__ __forceinline__ void nvfp4_step_n_dp4a(
        uint32_t s2, const uint4& qv, uint32_t lut_i, int h, int b, int nt,
        const int32_t* const* xq4s, const float* const* xds, float* acc) {
    float d0 = d_ue4m3((uint8_t)(s2 & 0xFFu));
    float d1 = d_ue4m3((uint8_t)(s2 >> 8));
    int x0 = (b * 2 + h) * 8;
    int32_t p0 = pack4_fp4_lo(qv.x, lut_i);
    int32_t p1 = pack4_fp4_lo(qv.y, lut_i);
    int32_t p2 = pack4_fp4_hi(qv.x, lut_i);
    int32_t p3 = pack4_fp4_hi(qv.y, lut_i);
    int32_t p4 = pack4_fp4_lo(qv.z, lut_i);
    int32_t p5 = pack4_fp4_lo(qv.w, lut_i);
    int32_t p6 = pack4_fp4_hi(qv.z, lut_i);
    int32_t p7 = pack4_fp4_hi(qv.w, lut_i);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        if (i >= nt) break;
        const int32_t* xp = xq4s[i] + x0;
        float xd_val = xds[i][b * 2 + h];
        int is0 = __dp4a(p0, xp[0], 0);
        is0 =     __dp4a(p1, xp[1], is0);
        is0 =     __dp4a(p2, xp[2], is0);
        is0 =     __dp4a(p3, xp[3], is0);
        int is1 = __dp4a(p4, xp[4], 0);
        is1 =     __dp4a(p5, xp[5], is1);
        is1 =     __dp4a(p6, xp[6], is1);
        is1 =     __dp4a(p7, xp[7], is1);
        acc[i] = fmaf((float)is0, d0 * xd_val, acc[i]);
        acc[i] = fmaf((float)is1, d1 * xd_val, acc[i]);
    }
}
#endif

extern "C" __global__ void k_bucket_moe(int T, const int* __restrict__ sel, const void* const* __restrict__ exp_sc_gu,
                                        const uint8_t* __restrict__ is_cached_or_gpu,
                                        int* __restrict__ d_uniq_e, int* __restrict__ d_u_off,
                                        int* __restrict__ d_tok_idx, int* __restrict__ d_tok_slot,
                                        int* __restrict__ d_uniq_n, uint8_t* __restrict__ d_has_cold) {
    __shared__ int cnt[IK_NE];
    __shared__ int off[IK_NE + 1];
    __shared__ int seen[IK_NE];
    __shared__ int nuniq;
    __shared__ int cold;
    int tid = threadIdx.x;
    if (tid < IK_NE) { cnt[tid] = 0; seen[tid] = -1; }
    if (tid == 0) { nuniq = 0; cold = 0; }
    __syncthreads();
    if (tid == 0) {
        int tot = T * IK_NU;
        for (int i = 0; i < tot; i++) {
            int e = sel[i];
            if (e < 0) continue;
            int ok = is_cached_or_gpu ? (is_cached_or_gpu[i] != 0) : (exp_sc_gu[e] != NULL);
            if (!ok) { cold = 1; continue; }
            if (seen[e] < 0) {
                int u = nuniq++;
                seen[e] = u;
                d_uniq_e[u] = e;
            }
            cnt[seen[e]]++;
        }
        off[0] = 0;
        for (int u = 0; u < nuniq; u++) { off[u + 1] = off[u] + cnt[u]; cnt[u] = 0; }
        for (int u = 0; u <= nuniq; u++) d_u_off[u] = off[u];
        /* pad to the launch size the host uses without reading nuniq back: empty slots past nuniq */
        int maxu = tot < IK_NE ? tot : IK_NE;
        for (int u = nuniq; u < maxu; u++) { d_uniq_e[u] = nuniq > 0 ? d_uniq_e[0] : 0; d_u_off[u + 1] = off[nuniq]; }
        for (int i = 0; i < tot; i++) {
            int e = sel[i];
            if (e < 0) continue;
            int ok = is_cached_or_gpu ? (is_cached_or_gpu[i] != 0) : (exp_sc_gu[e] != NULL);
            if (!ok) continue;
            int u = seen[e];
            int pos = off[u] + cnt[u]++;
            d_tok_idx[pos] = i / IK_NU;
            d_tok_slot[pos] = i % IK_NU;
        }
        *d_uniq_n = nuniq;
        *d_has_cold = (uint8_t)cold;
    }
}

/* Compute stable prompt expert buckets in independent tiles, preserving the
   reference order of both first-seen experts and each expert's routed pairs. */
extern "C" __global__ void k_bucket_prompt_histogram(
        int total, const int* sel, const void* const* resident,
        int* tile_counts, int* tile_first) {
    __shared__ int counts[IK_NE], first[IK_NE];
    int tid = threadIdx.x;
    if (tid < IK_NE) { counts[tid] = 0; first[tid] = total; }
    __syncthreads();
    int item = blockIdx.x * IK_PROMPT_BUCKET_TILE + tid;
    if (item < total) {
        int expert = sel[item];
        if (expert >= 0 && resident[expert]) {
            atomicAdd(&counts[expert], 1);
            atomicMin(&first[expert], item);
        }
    }
    __syncthreads();
    if (tid < IK_NE) {
        int at = blockIdx.x * IK_NE + tid;
        tile_counts[at] = counts[tid];
        tile_first[at] = first[tid];
    }
}

extern "C" __global__ void k_bucket_mask_resident_shard(
        const void* const* resident, const void** masked, int shard) {
    int expert = threadIdx.x;
    if (expert < IK_NE)
        masked[expert] = (expert & 1) == shard ? resident[expert] : NULL;
}

extern "C" __global__ void k_bucket_prompt_prefix(
        int total, int tiles, int* tile_counts, const int* tile_first,
        int* expert_start, int* uniq, int* offsets, int* unique_count, uint8_t* has_cold) {
    __shared__ int counts[IK_NE], first[IK_NE], present, resident_total;
    int expert = threadIdx.x;
    int count = 0, earliest = total;
    for (int tile = 0; tile < tiles; ++tile) {
        int at = tile * IK_NE + expert;
        int new_count = tile_counts[at];
        tile_counts[at] = count;
        count += new_count;
        earliest = min(earliest, tile_first[at]);
    }
    counts[expert] = count;
    first[expert] = earliest;
    __syncthreads();
    if (count) {
        int rank = 0, base = 0;
        for (int other = 0; other < IK_NE; ++other) {
            if (first[other] < earliest) {
                ++rank;
                base += counts[other];
            }
        }
        expert_start[expert] = base;
        uniq[rank] = expert;
        offsets[rank] = base;
    }
    if (expert == 0) {
        int n = 0, kept = 0;
        for (int other = 0; other < IK_NE; ++other) {
            n += counts[other] != 0;
            kept += counts[other];
        }
        present = n;
        resident_total = kept;
        offsets[n] = kept;
        *unique_count = n;
        *has_cold = (uint8_t)(kept != total);
    }
    __syncthreads();
    if (expert >= present && expert < min(total, IK_NE)) {
        uniq[expert] = present ? uniq[0] : 0;
        offsets[expert + 1] = resident_total;
    }
}

extern "C" __global__ void k_bucket_prompt_scatter(
        int total, const int* sel, const void* const* resident,
        const int* tile_prefix, const int* expert_start, int* tokens, int* slots) {
    enum { warps = IK_PROMPT_BUCKET_TILE / 32 };
    __shared__ unsigned int hits[IK_NE][warps];
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    for (int at = tid; at < IK_NE * warps; at += IK_PROMPT_BUCKET_TILE)
        hits[at / warps][at % warps] = 0;
    __syncthreads();
    int item = blockIdx.x * IK_PROMPT_BUCKET_TILE + tid;
    int expert = item < total ? sel[item] : -1;
    bool routed = expert >= 0 && resident[expert];
    if (routed) atomicOr(&hits[expert][warp], 1u << lane);
    __syncthreads();
    if (!routed) return;
    int rank = __popc(hits[expert][warp] & ((1u << lane) - 1));
    for (int w = 0; w < warp; ++w) rank += __popc(hits[expert][w]);
    int offset = expert_start[expert] + tile_prefix[blockIdx.x * IK_NE + expert] + rank;
    tokens[offset] = item / IK_NU;
    slots[offset] = item % IK_NU;
}

/* k_bucket_moe for decode / verify (T * IK_NU <= 64 pairs): the same outputs in parallel, one thread per pair (thread 0
   of k_bucket_moe walked the pairs alone: ~18 us at T = 8). A pair's unique expert is its expert's first appearance
   (counted in order), its place the number of earlier pairs of the same expert, so the order is k_bucket_moe's. */
extern "C" __global__ void k_bucket_moe_p(int T, const int* __restrict__ sel, const void* const* __restrict__ exp_sc_gu,
                                          int* __restrict__ d_uniq_e, int* __restrict__ d_u_off,
                                          int* __restrict__ d_tok_idx, int* __restrict__ d_tok_slot,
                                          int* __restrict__ d_uniq_n, uint8_t* __restrict__ d_has_cold) {
    __shared__ int s_e[64], s_ok[64], s_first[64], s_uid[64], s_cnt[64], s_off[65];
    __shared__ int s_nu, s_u0;
    int i = threadIdx.x, tot = T * IK_NU;
    int e = -1, ok = 0;
    if (i < tot) { e = sel[i]; ok = e >= 0 && exp_sc_gu[e] != NULL; }
    s_e[i] = e; s_ok[i] = ok;
    __syncthreads();
    int first = 0, rank = 0, fj = -1;
    if (ok) {
        first = 1;
        for (int j = 0; j < i; j++) if (s_ok[j] && s_e[j] == e) { if (first) fj = j; first = 0; rank++; }
        if (first) fj = i;
    }
    s_first[i] = first;
    __syncthreads();
    if (first) {                                    /* this pair opens a unique expert: its number = earlier openers */
        int u = 0;
        for (int j = 0; j < i; j++) u += s_first[j];
        s_uid[i] = u;
        int c = 0;
        for (int j = i; j < tot; j++) c += (s_ok[j] && s_e[j] == e);
        s_cnt[u] = c;
        d_uniq_e[u] = e;
        if (u == 0) s_u0 = e;
    }
    if (i == 0) {
        int nu = 0, cold = 0;
        for (int j = 0; j < tot; j++) { nu += s_first[j]; cold |= s_e[j] >= 0 && !s_ok[j]; }
        s_nu = nu;
        *d_uniq_n = nu;
        *d_has_cold = (uint8_t)cold;
    }
    __syncthreads();
    if (i == 0) {
        s_off[0] = 0;
        for (int u = 0; u < s_nu; u++) s_off[u + 1] = s_off[u] + s_cnt[u];
    }
    __syncthreads();
    int nu = s_nu, maxu = tot < IK_NE ? tot : IK_NE;
    if (i < nu) d_u_off[i] = s_off[i];
    if (i == 0) d_u_off[nu] = s_off[nu];
    if (i >= nu && i < maxu) { d_uniq_e[i] = nu > 0 ? s_u0 : 0; d_u_off[i + 1] = s_off[nu]; }   /* padded slots */
    if (ok) {
        int u = s_uid[fj];
        int pos = s_off[u] + rank;
        d_tok_idx[pos] = i / IK_NU;
        d_tok_slot[pos] = i % IK_NU;
    }
}

/* In-graph device LRU expert slot cache for gpu_pinned mode (supports NVFP4, IQ2XXS/XS_128, Q5_K, Q8_0).
   Runs 100% inside the captured CUDA decode graph with zero host syncs: hits reuse VRAM slots at full
   bandwidth; misses evict the least-recently-used slot not touched by this layer, restore the evicted
   expert's live pointer table to its mapped host copy, point the incoming expert at the VRAM slot, and
   enqueue a vectorized PCIe->VRAM copy for k_slot_fill. */
extern "C" __global__ void k_slot_lookup(
        int ip, const int* __restrict__ d_uniq_e, const int* __restrict__ d_uniq_n,
        const uint8_t* __restrict__ d_static_mask,
        int n_slots, uint64_t slot_stride, uint8_t* __restrict__ d_slot_slab,
        int* __restrict__ d_slot_key, uint64_t* __restrict__ d_slot_lu,
        uint64_t* __restrict__ d_clock, uint64_t* __restrict__ d_stats,
        const uint8_t*** __restrict__ d_live_gu_sc, const uint8_t*** __restrict__ d_live_gu_qs,
        const uint8_t*** __restrict__ d_live_dn_sc, const uint8_t*** __restrict__ d_live_dn_qs,
        const uint8_t* const* __restrict__ d_prist_gu_sc, const uint8_t* const* __restrict__ d_prist_gu_qs,
        const uint8_t* const* __restrict__ d_prist_dn_sc, const uint8_t* const* __restrict__ d_prist_dn_qs,
        const uint64_t* __restrict__ d_exp_layout,
        IkSlotCopyJob* __restrict__ d_jobs, int* __restrict__ d_njobs) {
    __shared__ int s_hit;
    __shared__ uint64_t s_lu[32];
    __shared__ int s_idx[32];
    __shared__ uint64_t s_batch_clk;

    int lane = threadIdx.x;
    int nu = *d_uniq_n;
    if (nu > IK_SLOT_MAX_JOBS) nu = IK_SLOT_MAX_JOBS;
    if (lane == 0) {
        *d_njobs = 0;
        s_batch_clk = ++(*d_clock);
    }
    __syncthreads();
    uint64_t batch_clk = s_batch_clk;

    for (int u = 0; u < nu; u++) {
        int e = d_uniq_e[u];
        if (e < 0 || e >= IK_NE) continue;
        int key = ip * IK_NE + e;
        if (d_static_mask[key]) continue;

        if (lane == 0) s_hit = -1;
        __syncthreads();
        for (int idx = lane; idx < n_slots; idx += 32) {
            if (d_slot_key[idx] == key) s_hit = idx;
        }
        __syncthreads();
        if (s_hit >= 0) {
            if (lane == 0) {
                d_slot_lu[s_hit] = ++(*d_clock);
                d_stats[0]++;
            }
            __syncthreads();
            continue;
        }

        uint64_t best_lu = ~((uint64_t)0);
        int best_idx = -1;
        for (int idx = lane; idx < n_slots; idx += 32) {
            uint64_t lu = d_slot_lu[idx];
            if (lu < batch_clk && (best_idx < 0 || lu < best_lu)) {
                best_lu = lu;
                best_idx = idx;
            }
        }
        s_lu[lane] = best_lu;
        s_idx[lane] = best_idx;
        __syncthreads();

        if (lane == 0) {
            int victim = -1;
            uint64_t vlu = ~((uint64_t)0);
            for (int k = 0; k < 32; k++) {
                if (s_idx[k] >= 0 && (victim < 0 || s_lu[k] < vlu)) {
                    vlu = s_lu[k];
                    victim = s_idx[k];
                }
            }
            if (victim >= 0) {
                int old_key = d_slot_key[victim];
                if (old_key >= 0) {
                    int oip = old_key / IK_NE;
                    int oe = old_key - oip * IK_NE;
                    d_live_gu_sc[oip][oe] = d_prist_gu_sc[old_key];
                    d_live_gu_qs[oip][oe] = d_prist_gu_qs[old_key];
                    d_live_dn_sc[oip][oe] = d_prist_dn_sc[old_key];
                    d_live_dn_qs[oip][oe] = d_prist_dn_qs[old_key];
                }
                d_slot_key[victim] = key;
                d_slot_lu[victim] = ++(*d_clock);
                d_stats[1]++;
                uint8_t* dst = d_slot_slab + (size_t)victim * (size_t)slot_stride;
                uint64_t gs = d_exp_layout[ip * 4 + 0];
                uint64_t gq = d_exp_layout[ip * 4 + 1];
                uint64_t ds = d_exp_layout[ip * 4 + 2];
                uint64_t dq = d_exp_layout[ip * 4 + 3];
                d_live_gu_sc[ip][e] = dst;
                d_live_gu_qs[ip][e] = gq ? (dst + gs) : NULL;
                d_live_dn_sc[ip][e] = dst + gs + gq;
                d_live_dn_qs[ip][e] = dq ? (dst + gs + gq + ds) : NULL;
                int j = (*d_njobs)++;
                d_jobs[j].src = d_prist_gu_sc[key];
                d_jobs[j].dst = dst;
                d_jobs[j].bytes = gs + gq + ds + dq;
            } else {
                /* No slot evictable in this layer: bind live pointers to the freshly-updated pristine copy */
                d_live_gu_sc[ip][e] = d_prist_gu_sc[key];
                d_live_gu_qs[ip][e] = d_prist_gu_qs[key];
                d_live_dn_sc[ip][e] = d_prist_dn_sc[key];
                d_live_dn_qs[ip][e] = d_prist_dn_qs[key];
            }
        }
        __syncthreads();
    }
}

/* Bind non-static, non-cached experts to their current pristine pointers (used after hostcap
   populates ring entries on prefill chunks where k_slot_lookup is not run). */
extern "C" __global__ void k_hc_bind_live(
        int ip, const int* __restrict__ d_uniq_e, const int* __restrict__ d_uniq_n,
        const uint8_t* __restrict__ d_static_mask,
        int n_slots, const int* __restrict__ d_slot_key,
        const uint8_t*** __restrict__ d_live_gu_sc, const uint8_t*** __restrict__ d_live_gu_qs,
        const uint8_t*** __restrict__ d_live_dn_sc, const uint8_t*** __restrict__ d_live_dn_qs,
        const uint8_t* const* __restrict__ d_prist_gu_sc, const uint8_t* const* __restrict__ d_prist_gu_qs,
        const uint8_t* const* __restrict__ d_prist_dn_sc, const uint8_t* const* __restrict__ d_prist_dn_qs) {
    __shared__ int s_hit;
    int lane = threadIdx.x;
    int nu = *d_uniq_n;
    if (nu > IK_NE) nu = IK_NE;
    for (int u = 0; u < nu; u++) {
        int e = d_uniq_e[u];
        if (e < 0 || e >= IK_NE) continue;
        int key = ip * IK_NE + e;
        if (d_static_mask[key]) continue;
        if (lane == 0) s_hit = 0;
        __syncthreads();
        for (int idx = lane; idx < n_slots; idx += 32) {
            if (d_slot_key[idx] == key) s_hit = 1;
        }
        __syncthreads();
        if (!s_hit && lane == 0) {
            d_live_gu_sc[ip][e] = d_prist_gu_sc[key];
            d_live_gu_qs[ip][e] = d_prist_gu_qs[key];
            d_live_dn_sc[ip][e] = d_prist_dn_sc[key];
            d_live_dn_qs[ip][e] = d_prist_dn_qs[key];
        }
        __syncthreads();
    }
}

extern "C" __global__ void k_slot_fill(const IkSlotCopyJob* __restrict__ jobs, const int* __restrict__ n_jobs) {
    int j = blockIdx.x;
    if (j >= *n_jobs) return;
    const uint4* src = (const uint4*)jobs[j].src;
    uint4* dst = (uint4*)jobs[j].dst;
    size_t n16 = (size_t)(jobs[j].bytes >> 4);
    size_t tid = (size_t)blockIdx.y * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.y * blockDim.x;
    for (size_t i = tid; i < n16; i += stride) dst[i] = src[i];
}

/* A single token's top-k routes are distinct and already in reduction order. */
extern "C" __global__ void k_bucket_moe_one(const int* __restrict__ selected,
                                            const void* const* __restrict__ experts,
                                            int* __restrict__ unique, int* __restrict__ offsets,
                                            int* __restrict__ tokens, int* __restrict__ slots,
                                            int* __restrict__ count, uint8_t* __restrict__ has_cold) {
    int lane = threadIdx.x;
    int expert = lane < IK_NU ? selected[lane] : 0;
    bool resident = lane < IK_NU && expert >= 0 && experts[expert] != NULL;
    unsigned int resident_mask = __ballot_sync(0xFFFFFFFFu, resident);
    int total = __popc(resident_mask);
    int first_lane = resident_mask ? __ffs(resident_mask) - 1 : 0;
    int first_expert = __shfl_sync(0xFFFFFFFFu, expert, first_lane);

    if (resident) {
        int rank = __popc(resident_mask & ((1u << lane) - 1));
        unique[rank] = expert;
        tokens[rank] = 0;
        slots[rank] = lane;
    }
    if (lane >= total && lane < IK_NU) unique[lane] = total ? first_expert : 0;
    if (lane <= IK_NU) offsets[lane] = lane < total ? lane : total;
    unsigned int selected_mask = __ballot_sync(0xFFFFFFFFu, lane < IK_NU && expert >= 0);
    if (lane == 0) {
        *count = total;
        *has_cold = (uint8_t)(total != __popc(selected_mask));
    }
}

template<bool Shared, bool Paired = false>
__device__ __forceinline__ void nvfp4g16_moe_gu(
        const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off, const int* __restrict__ d_tok_idx,
        const uint8_t* const* __restrict__ exp_gu_sc, const uint8_t* const* __restrict__ exp_gu_qs,
        const float* __restrict__ exp_scales,
        const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
        float* __restrict__ d_moe_h, int uniq_n) {
    int u = blockIdx.y;
    if (u >= uniq_n || d_u_off[u] == d_u_off[u + 1]) return;   /* padded slots (sync-free launch) are empty */
#if __CUDA_ARCH__ < 610
    __shared__ float table[16];
    if (Shared) {
        if (threadIdx.y == 0 && threadIdx.x < 16)
            table[threadIdx.x] = init_fp4_lut_f(threadIdx.x);
        __syncthreads();
    }
#endif
    int g_row = blockIdx.x * blockDim.y + threadIdx.y;
    int t = threadIdx.x;
    int r = t >> 1;
    int h = t & 1;
    int rr = g_row * 16 + r;
    if (g_row * 16 >= IK_FF) return;
    int e = d_uniq_e[u];
    const uint8_t* sc = exp_gu_sc[e];
    const uint8_t* qs = exp_gu_qs[e];
    if (!sc || !qs) return;

    int p0 = d_u_off[u];
    float ws = exp_scales ? exp_scales[e] : 1.0f;
    const int nb64 = IK_D / QK_NV;
    const size_t up_g_off = (size_t)(IK_FF / 16) * nb64;

#if __CUDA_ARCH__ >= 610
    (void)xf;
    uint32_t lut_i = init_fp4_lut_i(t);
    int nb32 = IK_D >> 5;
    int tk0 = d_tok_idx[p0];
    const int32_t* xq0 = xq4 + (size_t)tk0 * nb32 * 8;
    const float*   xd0 = xd  + (size_t)tk0 * nb32;
    float ag = 0.f, au = 0.f;
    for (int b = 0; b < nb64; b++) {
        size_t og = (size_t)g_row * nb64 + b;
        size_t ou = up_g_off + og;
        uint32_t sg = ((const uint16_t*)(sc + og * 64))[t];
        uint4    qg = ((const uint4*)(qs + og * 512))[t];
        ag = nvfp4_step_1_dp4a(sg, qg, lut_i, h, b, xq0, xd0, ag);
        uint32_t su = ((const uint16_t*)(sc + ou * 64))[t];
        uint4    qu = ((const uint4*)(qs + ou * 512))[t];
        au = nvfp4_step_1_dp4a(su, qu, lut_i, h, b, xq0, xd0, au);
    }
    ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 1);
    au += __shfl_xor_sync(0xFFFFFFFFu, au, 1);
    if (h == 0 && rr < IK_FF) d_moe_h[(size_t)p0 * IK_FF + rr] = d_situ(ag * ws, au * ws);
#else
    (void)xq4; (void)xd;
    float lut_f = init_fp4_lut_f(t);
    const float* xp0 = xf + (size_t)d_tok_idx[p0] * IK_D;
    float ag = 0.f, au = 0.f;
    for (int b = 0; b < nb64; b++) {
        size_t og = (size_t)g_row * nb64 + b;
        size_t ou = up_g_off + og;
        int k0 = b * 64 + h * 32;
        uint32_t sg = ((const uint16_t*)(sc + og * 64))[t];
        uint4    qg = ((const uint4*)(qs + og * 512))[t];
        uint32_t su = ((const uint16_t*)(sc + ou * 64))[t];
        uint4    qu = ((const uint4*)(qs + ou * 512))[t];
        if (Paired)
            nvfp4_step_paired_f(sg, qg, su, qu, lut_f, xp0, k0, ag, au);
        else {
            ag = nvfp4_step_1_f_special<Shared>(sg, qg, lut_f, xp0, k0, ag, table);
            au = nvfp4_step_1_f_special<Shared>(su, qu, lut_f, xp0, k0, au, table);
        }
    }
    ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 1);
    au += __shfl_xor_sync(0xFFFFFFFFu, au, 1);
    if (h == 0 && rr < IK_FF) d_moe_h[(size_t)p0 * IK_FF + rr] = d_situ(ag * ws, au * ws);
#endif
}

extern "C" __global__ void k_nvfp4g16_moe_gu(
        const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off, const int* __restrict__ d_tok_idx,
        const uint8_t* const* __restrict__ exp_gu_sc, const uint8_t* const* __restrict__ exp_gu_qs,
        const float* __restrict__ exp_scales,
        const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
        float* __restrict__ d_moe_h, int uniq_n) {
    int u = blockIdx.y;
    if (u >= uniq_n || d_u_off[u] == d_u_off[u + 1]) return;   /* padded slots (sync-free launch) are empty */
    int g_row = blockIdx.x * blockDim.y + threadIdx.y;
    int t = threadIdx.x;
    int r = t >> 1;
    int h = t & 1;
    int rr = g_row * 16 + r;
    if (g_row * 16 >= IK_FF) return;
    int e = d_uniq_e[u];
    const uint8_t* sc = exp_gu_sc[e];
    const uint8_t* qs = exp_gu_qs[e];
    if (!sc || !qs) return;

    int p0 = d_u_off[u], p1 = d_u_off[u + 1];
    float ws = exp_scales ? exp_scales[e] : 1.0f;
    const int nb64 = IK_D / QK_NV;
    const size_t up_g_off = (size_t)(IK_FF / 16) * nb64;

#if IK_ARCH >= 610
    (void)xf;
    uint32_t lut_i = init_fp4_lut_i(t);
    int nb32 = IK_D >> 5;
    if (p1 - p0 == 1) {
        int tk0 = d_tok_idx[p0];
        const int32_t* xq0 = xq4 + (size_t)tk0 * nb32 * 8;
        const float*   xd0 = xd  + (size_t)tk0 * nb32;
        float ag = 0.f, au = 0.f;
        for (int b = 0; b < nb64; b++) {
            size_t og = (size_t)g_row * nb64 + b;
            size_t ou = up_g_off + og;
            uint32_t sg = ((const uint16_t*)(sc + og * 64))[t];
            uint4    qg = ((const uint4*)(qs + og * 512))[t];
            ag = nvfp4_step_1_dp4a(sg, qg, lut_i, h, b, xq0, xd0, ag);
            uint32_t su = ((const uint16_t*)(sc + ou * 64))[t];
            uint4    qu = ((const uint4*)(qs + ou * 512))[t];
            au = nvfp4_step_1_dp4a(su, qu, lut_i, h, b, xq0, xd0, au);
        }
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 1);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 1);
        if (h == 0 && rr < IK_FF) d_moe_h[(size_t)p0 * IK_FF + rr] = d_situ(ag * ws, au * ws);
    } else {
        for (int base_p = p0; base_p < p1; base_p += 4) {
            int nt = p1 - base_p; if (nt > 4) nt = 4;
            const int32_t* xq4s[4] = {NULL, NULL, NULL, NULL};
            const float*   xds[4]  = {NULL, NULL, NULL, NULL};
            for (int i = 0; i < nt; i++) {
                int tk = d_tok_idx[base_p + i];
                xq4s[i] = xq4 + (size_t)tk * nb32 * 8;
                xds[i]  = xd  + (size_t)tk * nb32;
            }
            float ag[4] = {0.f, 0.f, 0.f, 0.f};
            float au[4] = {0.f, 0.f, 0.f, 0.f};
            for (int b = 0; b < nb64; b++) {
                size_t og = (size_t)g_row * nb64 + b;
                size_t ou = up_g_off + og;
                uint32_t sg = ((const uint16_t*)(sc + og * 64))[t];
                uint4    qg = ((const uint4*)(qs + og * 512))[t];
                nvfp4_step_n_dp4a(sg, qg, lut_i, h, b, nt, xq4s, xds, ag);
                uint32_t su = ((const uint16_t*)(sc + ou * 64))[t];
                uint4    qu = ((const uint4*)(qs + ou * 512))[t];
                nvfp4_step_n_dp4a(su, qu, lut_i, h, b, nt, xq4s, xds, au);
            }
            for (int i = 0; i < nt; i++) {
                ag[i] += __shfl_xor_sync(0xFFFFFFFFu, ag[i], 1);
                au[i] += __shfl_xor_sync(0xFFFFFFFFu, au[i], 1);
                if (h == 0 && rr < IK_FF) d_moe_h[(size_t)(base_p + i) * IK_FF + rr] = d_situ(ag[i] * ws, au[i] * ws);
            }
        }
    }
#else
    (void)xq4; (void)xd;
    float lut_f = init_fp4_lut_f(t);
    if (p1 - p0 == 1) {
        const float* xp0 = xf + (size_t)d_tok_idx[p0] * IK_D;
        float ag = 0.f, au = 0.f;
        for (int b = 0; b < nb64; b++) {
            size_t og = (size_t)g_row * nb64 + b;
            size_t ou = up_g_off + og;
            int k0 = b * 64 + h * 32;
            uint32_t sg = ((const uint16_t*)(sc + og * 64))[t];
            uint4    qg = ((const uint4*)(qs + og * 512))[t];
            ag = nvfp4_step_1_f(sg, qg, lut_f, xp0, k0, ag);
            uint32_t su = ((const uint16_t*)(sc + ou * 64))[t];
            uint4    qu = ((const uint4*)(qs + ou * 512))[t];
            au = nvfp4_step_1_f(su, qu, lut_f, xp0, k0, au);
        }
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 1);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 1);
        if (h == 0 && rr < IK_FF) d_moe_h[(size_t)p0 * IK_FF + rr] = d_situ(ag * ws, au * ws);
    } else {
        for (int base_p = p0; base_p < p1; base_p += 4) {
            int nt = p1 - base_p; if (nt > 4) nt = 4;
            const float* xp[4] = {NULL, NULL, NULL, NULL};
            for (int i = 0; i < nt; i++) xp[i] = xf + (size_t)d_tok_idx[base_p + i] * IK_D;
            float ag[4] = {0.f, 0.f, 0.f, 0.f};
            float au[4] = {0.f, 0.f, 0.f, 0.f};
            for (int b = 0; b < nb64; b++) {
                size_t og = (size_t)g_row * nb64 + b;
                size_t ou = up_g_off + og;
                int k0 = b * 64 + h * 32;
                uint32_t sg = ((const uint16_t*)(sc + og * 64))[t];
                uint4    qg = ((const uint4*)(qs + og * 512))[t];
                nvfp4_step_n_f(sg, qg, lut_f, xp[0], xp[1], xp[2], xp[3], nt, k0, ag);
                uint32_t su = ((const uint16_t*)(sc + ou * 64))[t];
                uint4    qu = ((const uint4*)(qs + ou * 512))[t];
                nvfp4_step_n_f(su, qu, lut_f, xp[0], xp[1], xp[2], xp[3], nt, k0, au);
            }
            for (int i = 0; i < nt; i++) {
                ag[i] += __shfl_xor_sync(0xFFFFFFFFu, ag[i], 1);
                au[i] += __shfl_xor_sync(0xFFFFFFFFu, au[i], 1);
                if (h == 0 && rr < IK_FF) d_moe_h[(size_t)(base_p + i) * IK_FF + rr] = d_situ(ag[i] * ws, au[i] * ws);
            }
        }
    }
#endif
}

extern "C" __global__ void k_nvfp4g16_moe_gu_shared_lut(
        const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off, const int* __restrict__ d_tok_idx,
        const uint8_t* const* __restrict__ exp_gu_sc, const uint8_t* const* __restrict__ exp_gu_qs,
        const float* __restrict__ exp_scales,
        const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
        float* __restrict__ d_moe_h, int uniq_n) {
    nvfp4g16_moe_gu<true>(d_uniq_e, d_u_off, d_tok_idx, exp_gu_sc, exp_gu_qs, exp_scales,
        xf, xq4, xd, d_moe_h, uniq_n);
}

extern "C" __global__ void k_nvfp4g16_moe_gu_single(
        const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off, const int* __restrict__ d_tok_idx,
        const uint8_t* const* __restrict__ exp_gu_sc, const uint8_t* const* __restrict__ exp_gu_qs,
        const float* __restrict__ exp_scales,
        const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
        float* __restrict__ d_moe_h, int uniq_n) {
    nvfp4g16_moe_gu<false>(d_uniq_e, d_u_off, d_tok_idx, exp_gu_sc, exp_gu_qs, exp_scales,
        xf, xq4, xd, d_moe_h, uniq_n);
}

extern "C" __global__ void k_nvfp4g16_moe_gu_paired(
        const int* d_uniq_e, const int* d_u_off, const int* d_tok_idx,
        const uint8_t* const* exp_gu_sc, const uint8_t* const* exp_gu_qs, const float* exp_scales,
        const float* xf, const int32_t* xq4, const float* xd, float* d_moe_h, int uniq_n) {
    nvfp4g16_moe_gu<false, true>(d_uniq_e, d_u_off, d_tok_idx, exp_gu_sc, exp_gu_qs, exp_scales,
                                 xf, xq4, xd, d_moe_h, uniq_n);
}

template<bool Shared>
__device__ __forceinline__ void nvfp4g16_moe_dn(
        const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off,
        const int* __restrict__ d_tok_idx, const int* __restrict__ d_tok_slot,
        const uint8_t* const* __restrict__ exp_dn_sc, const uint8_t* const* __restrict__ exp_dn_qs,
        const float* __restrict__ exp_scales,
        const float* __restrict__ d_moe_h, const int32_t* __restrict__ hq4, const float* __restrict__ hd,
        float* __restrict__ slot_outs, int uniq_n) {
    int u = blockIdx.y;
    if (u >= uniq_n || d_u_off[u] == d_u_off[u + 1]) return;   /* padded slots (sync-free launch) are empty */
#if __CUDA_ARCH__ < 610
    __shared__ float table[16];
    if (Shared) {
        if (threadIdx.y == 0 && threadIdx.x < 16)
            table[threadIdx.x] = init_fp4_lut_f(threadIdx.x);
        __syncthreads();
    }
#endif
    int g_row = blockIdx.x * blockDim.y + threadIdx.y;
    int t = threadIdx.x;
    int r = t >> 1;
    int h = t & 1;
    int rr = g_row * 16 + r;
    if (g_row * 16 >= IK_D) return;
    int e = d_uniq_e[u];
    const uint8_t* sc = exp_dn_sc[e];
    const uint8_t* qs = exp_dn_qs[e];
    if (!sc || !qs) return;

    int p0 = d_u_off[u];
    float ws = exp_scales ? exp_scales[e] : 1.0f;
    const int nb64 = IK_FF / QK_NV;

#if __CUDA_ARCH__ >= 610
    (void)d_moe_h;
    uint32_t lut_i = init_fp4_lut_i(t);
    int nb32 = IK_FF >> 5;
    const int32_t* hq0 = hq4 + (size_t)p0 * nb32 * 8;
    const float*   hd0 = hd  + (size_t)p0 * nb32;
    float a0 = 0.f;
    for (int b = 0; b < nb64; b++) {
        size_t ob = (size_t)g_row * nb64 + b;
        uint32_t sd = ((const uint16_t*)(sc + ob * 64))[t];
        uint4    qd = ((const uint4*)(qs + ob * 512))[t];
        a0 = nvfp4_step_1_dp4a(sd, qd, lut_i, h, b, hq0, hd0, a0);
    }
    a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1);
    if (h == 0 && rr < IK_D) {
        int tk = d_tok_idx[p0], sl = d_tok_slot[p0];
        slot_outs[((size_t)tk * IK_NU + sl) * IK_D + rr] = a0 * ws;
    }
#else
    (void)hq4; (void)hd;
    float lut_f = init_fp4_lut_f(t);
    const float* hp0 = d_moe_h + (size_t)p0 * IK_FF;
    float a0 = 0.f;
    for (int b = 0; b < nb64; b++) {
        size_t ob = (size_t)g_row * nb64 + b;
        uint32_t sd = ((const uint16_t*)(sc + ob * 64))[t];
        uint4    qd = ((const uint4*)(qs + ob * 512))[t];
        a0 = nvfp4_step_1_f_special<Shared>(sd, qd, lut_f, hp0, b * 64 + h * 32, a0, table);
    }
    a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1);
    if (h == 0 && rr < IK_D) {
        int tk = d_tok_idx[p0], sl = d_tok_slot[p0];
        slot_outs[((size_t)tk * IK_NU + sl) * IK_D + rr] = a0 * ws;
    }
#endif
}

extern "C" __global__ void k_nvfp4g16_moe_dn(
        const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off,
        const int* __restrict__ d_tok_idx, const int* __restrict__ d_tok_slot,
        const uint8_t* const* __restrict__ exp_dn_sc, const uint8_t* const* __restrict__ exp_dn_qs,
        const float* __restrict__ exp_scales,
        const float* __restrict__ d_moe_h, const int32_t* __restrict__ hq4, const float* __restrict__ hd,
        float* __restrict__ slot_outs, int uniq_n) {
    int u = blockIdx.y;
    if (u >= uniq_n || d_u_off[u] == d_u_off[u + 1]) return;   /* padded slots (sync-free launch) are empty */
    int g_row = blockIdx.x * blockDim.y + threadIdx.y;
    int t = threadIdx.x;
    int r = t >> 1;
    int h = t & 1;
    int rr = g_row * 16 + r;
    if (g_row * 16 >= IK_D) return;
    int e = d_uniq_e[u];
    const uint8_t* sc = exp_dn_sc[e];
    const uint8_t* qs = exp_dn_qs[e];
    if (!sc || !qs) return;

    int p0 = d_u_off[u], p1 = d_u_off[u + 1];
    float ws = exp_scales ? exp_scales[e] : 1.0f;
    const int nb64 = IK_FF / QK_NV;

#if IK_ARCH >= 610
    (void)d_moe_h;
    uint32_t lut_i = init_fp4_lut_i(t);
    int nb32 = IK_FF >> 5;
    if (p1 - p0 == 1) {
        const int32_t* hq0 = hq4 + (size_t)p0 * nb32 * 8;
        const float*   hd0 = hd  + (size_t)p0 * nb32;
        float a0 = 0.f;
        for (int b = 0; b < nb64; b++) {
            size_t ob = (size_t)g_row * nb64 + b;
            uint32_t sd = ((const uint16_t*)(sc + ob * 64))[t];
            uint4    qd = ((const uint4*)(qs + ob * 512))[t];
            a0 = nvfp4_step_1_dp4a(sd, qd, lut_i, h, b, hq0, hd0, a0);
        }
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1);
        if (h == 0 && rr < IK_D) {
            int tk = d_tok_idx[p0], sl = d_tok_slot[p0];
            slot_outs[((size_t)tk * IK_NU + sl) * IK_D + rr] = a0 * ws;
        }
    } else {
        for (int base_p = p0; base_p < p1; base_p += 4) {
            int nt = p1 - base_p; if (nt > 4) nt = 4;
            const int32_t* hq4s[4] = {NULL, NULL, NULL, NULL};
            const float*   hds[4]  = {NULL, NULL, NULL, NULL};
            for (int i = 0; i < nt; i++) {
                hq4s[i] = hq4 + (size_t)(base_p + i) * nb32 * 8;
                hds[i]  = hd  + (size_t)(base_p + i) * nb32;
            }
            float a[4] = {0.f, 0.f, 0.f, 0.f};
            for (int b = 0; b < nb64; b++) {
                size_t ob = (size_t)g_row * nb64 + b;
                uint32_t sd = ((const uint16_t*)(sc + ob * 64))[t];
                uint4    qd = ((const uint4*)(qs + ob * 512))[t];
                nvfp4_step_n_dp4a(sd, qd, lut_i, h, b, nt, hq4s, hds, a);
            }
            for (int i = 0; i < nt; i++) {
                a[i] += __shfl_xor_sync(0xFFFFFFFFu, a[i], 1);
                if (h == 0 && rr < IK_D) {
                    int tk = d_tok_idx[base_p + i], sl = d_tok_slot[base_p + i];
                    slot_outs[((size_t)tk * IK_NU + sl) * IK_D + rr] = a[i] * ws;
                }
            }
        }
    }
#else
    (void)hq4; (void)hd;
    float lut_f = init_fp4_lut_f(t);
    if (p1 - p0 == 1) {
        const float* hp0 = d_moe_h + (size_t)p0 * IK_FF;
        float a0 = 0.f;
        for (int b = 0; b < nb64; b++) {
            size_t ob = (size_t)g_row * nb64 + b;
            uint32_t sd = ((const uint16_t*)(sc + ob * 64))[t];
            uint4    qd = ((const uint4*)(qs + ob * 512))[t];
            a0 = nvfp4_step_1_f(sd, qd, lut_f, hp0, b * 64 + h * 32, a0);
        }
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1);
        if (h == 0 && rr < IK_D) {
            int tk = d_tok_idx[p0], sl = d_tok_slot[p0];
            slot_outs[((size_t)tk * IK_NU + sl) * IK_D + rr] = a0 * ws;
        }
    } else {
        for (int base_p = p0; base_p < p1; base_p += 4) {
            int nt = p1 - base_p; if (nt > 4) nt = 4;
            const float* hp[4] = {NULL, NULL, NULL, NULL};
            for (int i = 0; i < nt; i++) hp[i] = d_moe_h + (size_t)(base_p + i) * IK_FF;
            float a[4] = {0.f, 0.f, 0.f, 0.f};
            for (int b = 0; b < nb64; b++) {
                size_t ob = (size_t)g_row * nb64 + b;
                uint32_t sd = ((const uint16_t*)(sc + ob * 64))[t];
                uint4    qd = ((const uint4*)(qs + ob * 512))[t];
                nvfp4_step_n_f(sd, qd, lut_f, hp[0], hp[1], hp[2], hp[3], nt, b * 64 + h * 32, a);
            }
            for (int i = 0; i < nt; i++) {
                a[i] += __shfl_xor_sync(0xFFFFFFFFu, a[i], 1);
                if (h == 0 && rr < IK_D) {
                    int tk = d_tok_idx[base_p + i], sl = d_tok_slot[base_p + i];
                    slot_outs[((size_t)tk * IK_NU + sl) * IK_D + rr] = a[i] * ws;
                }
            }
        }
    }
#endif
}

extern "C" __global__ void k_nvfp4g16_moe_dn_shared_lut(
        const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off,
        const int* __restrict__ d_tok_idx, const int* __restrict__ d_tok_slot,
        const uint8_t* const* __restrict__ exp_dn_sc, const uint8_t* const* __restrict__ exp_dn_qs,
        const float* __restrict__ exp_scales,
        const float* __restrict__ d_moe_h, const int32_t* __restrict__ hq4, const float* __restrict__ hd,
        float* __restrict__ slot_outs, int uniq_n) {
    nvfp4g16_moe_dn<true>(d_uniq_e, d_u_off, d_tok_idx, d_tok_slot, exp_dn_sc, exp_dn_qs, exp_scales,
        d_moe_h, hq4, hd, slot_outs, uniq_n);
}

extern "C" __global__ void k_nvfp4g16_moe_dn_single(
        const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off,
        const int* __restrict__ d_tok_idx, const int* __restrict__ d_tok_slot,
        const uint8_t* const* __restrict__ exp_dn_sc, const uint8_t* const* __restrict__ exp_dn_qs,
        const float* __restrict__ exp_scales,
        const float* __restrict__ d_moe_h, const int32_t* __restrict__ hq4, const float* __restrict__ hd,
        float* __restrict__ slot_outs, int uniq_n) {
    nvfp4g16_moe_dn<false>(d_uniq_e, d_u_off, d_tok_idx, d_tok_slot, exp_dn_sc, exp_dn_qs, exp_scales,
        d_moe_h, hq4, hd, slot_outs, uniq_n);
}

__device__ __forceinline__ float q5k_row_dot_warp(const uint8_t* __restrict__ wr, int nbk,
                                                  const float* __restrict__ x, int lane) {
    float sumf = 0.0f;
    for (int b = 0; b < nbk; b++) {
        const uint8_t* w = wr + (size_t)b * BQ5K;
        uint16_t hd = (uint16_t)w[0] | ((uint16_t)w[1] << 8);
        uint16_t hm = (uint16_t)w[2] | ((uint16_t)w[3] << 8);
        float d = d_h2f(hd), dmin = d_h2f(hm);
        const uint8_t* sc_ptr = w + 4;
        const uint8_t* qh_ptr = w + 16;
        const uint8_t* qs_ptr = w + 48;
        uint8_t qhb = qh_ptr[lane];
        uint8_t hbit = 1;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            int j0 = 2 * n, j1 = 2 * n + 1;
            uint8_t sc0 = (j0 < 4) ? (sc_ptr[j0] & 63u) : ((sc_ptr[j0 + 4] & 0xFu) | ((sc_ptr[j0 - 4] >> 6) << 4));
            uint8_t mn0 = (j0 < 4) ? (sc_ptr[j0 + 4] & 63u) : ((sc_ptr[j0 + 4] >> 4) | ((sc_ptr[j0] >> 6) << 4));
            uint8_t sc1 = (j1 < 4) ? (sc_ptr[j1] & 63u) : ((sc_ptr[j1 + 4] & 0xFu) | ((sc_ptr[j1 - 4] >> 6) << 4));
            uint8_t mn1 = (j1 < 4) ? (sc_ptr[j1 + 4] & 63u) : ((sc_ptr[j1 + 4] >> 4) | ((sc_ptr[j1] >> 6) << 4));
            uint8_t qb = qs_ptr[n * 32 + lane];
            float q0 = (float)((qb & 15u) + ((qhb & hbit) ? 16u : 0u));
            float q1 = (float)((qb >> 4)  + ((qhb & (hbit << 1)) ? 16u : 0u));
            float x0 = x[b * 256 + n * 64 + lane];
            float x1 = x[b * 256 + n * 64 + 32 + lane];
            sumf += (d * (float)sc0 * q0 - dmin * (float)mn0) * x0;
            sumf += (d * (float)sc1 * q1 - dmin * (float)mn1) * x1;
            hbit <<= 2;
        }
    }
    return warp_sum(sumf);
}

__device__ __forceinline__ float2 q5k_paired_weights(const uint8_t* w, int n, int lane,
                                                      float d, float dmin, uint8_t qhb) {
    const uint8_t* sc = w + 4;
    int j0 = 2 * n, j1 = j0 + 1;
    int sc0 = (j0 < 4) ? (sc[j0] & 63u) : ((sc[j0 + 4] & 15u) | ((sc[j0 - 4] >> 6) << 4));
    int mn0 = (j0 < 4) ? (sc[j0 + 4] & 63u) : ((sc[j0 + 4] >> 4) | ((sc[j0] >> 6) << 4));
    int sc1 = (j1 < 4) ? (sc[j1] & 63u) : ((sc[j1 + 4] & 15u) | ((sc[j1 - 4] >> 6) << 4));
    int mn1 = (j1 < 4) ? (sc[j1 + 4] & 63u) : ((sc[j1 + 4] >> 4) | ((sc[j1] >> 6) << 4));
    uint8_t qb = w[48 + n * 32 + lane];
    float q0 = (float)((qb & 15u) + ((qhb & (1u << j0)) ? 16u : 0u));
    float q1 = (float)((qb >> 4) + ((qhb & (1u << j1)) ? 16u : 0u));
    return make_float2(d * (float)sc0 * q0 - dmin * (float)mn0,
                       d * (float)sc1 * q1 - dmin * (float)mn1);
}

/* The routes in one decode step are distinct. Reuse each activation load for
   both projections while retaining each row's FP32 accumulation order. */
extern "C" __global__ void k_q5k_moe_gu_paired(
        const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off,
        const int* __restrict__ d_tok_idx, const uint8_t* const* __restrict__ exp_q5_gu,
        const float* __restrict__ xf, float* __restrict__ d_moe_h, int uniq_n) {
    int u = blockIdx.y;
    if (u >= uniq_n || d_u_off[u] == d_u_off[u + 1]) return;
    const uint8_t* w = exp_q5_gu[d_uniq_e[u]];
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (!w || row >= IK_FF) return;
    int p = d_u_off[u];
    int lane = threadIdx.x;
    const int nb = IK_D / QK_K;
    const size_t row_bytes = (size_t)nb * BQ5K;
    const float* input = xf + (size_t)d_tok_idx[p] * IK_D;
    const uint8_t* gate = w + (size_t)row * row_bytes;
    const uint8_t* up = gate + (size_t)IK_FF * row_bytes;
    float sum_gate = 0.0f, sum_up = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* g = gate + (size_t)b * BQ5K;
        const uint8_t* up_block = up + (size_t)b * BQ5K;
        float dg = d_h2f((uint16_t)g[0] | ((uint16_t)g[1] << 8));
        float mg = d_h2f((uint16_t)g[2] | ((uint16_t)g[3] << 8));
        float du = d_h2f((uint16_t)up_block[0] | ((uint16_t)up_block[1] << 8));
        float mu = d_h2f((uint16_t)up_block[2] | ((uint16_t)up_block[3] << 8));
        uint8_t high_gate = g[16 + lane], high_up = up_block[16 + lane];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int at = b * 256 + n * 64 + lane;
            float x0 = input[at], x1 = input[at + 32];
            float2 wg = q5k_paired_weights(g, n, lane, dg, mg, high_gate);
            float2 wu = q5k_paired_weights(up_block, n, lane, du, mu, high_up);
            sum_gate += wg.x * x0;
            sum_gate += wg.y * x1;
            sum_up += wu.x * x0;
            sum_up += wu.y * x1;
        }
    }
    sum_gate = warp_sum(sum_gate);
    sum_up = warp_sum(sum_up);
    if (lane == 0) d_moe_h[(size_t)p * IK_FF + row] = d_situ(sum_gate, sum_up);
}

__device__ __forceinline__ void q5k_row_dot_n_warp(
        const uint8_t* __restrict__ wr, int nbk,
        const float* const* xptrs, int nt, float* out_acc, int lane) {
    float sumf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < nbk; b++) {
        const uint8_t* w = wr + (size_t)b * BQ5K;
        uint16_t hd = (uint16_t)w[0] | ((uint16_t)w[1] << 8);
        uint16_t hm = (uint16_t)w[2] | ((uint16_t)w[3] << 8);
        float d = d_h2f(hd), dmin = d_h2f(hm);
        const uint8_t* sc_ptr = w + 4;
        const uint8_t* qh_ptr = w + 16;
        const uint8_t* qs_ptr = w + 48;
        uint8_t qhb = qh_ptr[lane];
        uint8_t hbit = 1;
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            int j0 = 2 * n, j1 = 2 * n + 1;
            uint8_t sc0 = (j0 < 4) ? (sc_ptr[j0] & 63u) : ((sc_ptr[j0 + 4] & 0xFu) | ((sc_ptr[j0 - 4] >> 6) << 4));
            uint8_t mn0 = (j0 < 4) ? (sc_ptr[j0 + 4] & 63u) : ((sc_ptr[j0 + 4] >> 4) | ((sc_ptr[j0] >> 6) << 4));
            uint8_t sc1 = (j1 < 4) ? (sc_ptr[j1] & 63u) : ((sc_ptr[j1 + 4] & 0xFu) | ((sc_ptr[j1 - 4] >> 6) << 4));
            uint8_t mn1 = (j1 < 4) ? (sc_ptr[j1 + 4] & 63u) : ((sc_ptr[j1 + 4] >> 4) | ((sc_ptr[j1] >> 6) << 4));
            uint8_t qb = qs_ptr[n * 32 + lane];
            float w0 = d * (float)sc0 * (float)((qb & 15u) + ((qhb & hbit) ? 16u : 0u)) - dmin * (float)mn0;
            float w1 = d * (float)sc1 * (float)((qb >> 4)  + ((qhb & (hbit << 1)) ? 16u : 0u)) - dmin * (float)mn1;
            int off0 = b * 256 + n * 64 + lane;
            int off1 = off0 + 32;
            for (int t = 0; t < nt; t++) {
                const float* xt = xptrs[t];
                sumf[t] = fmaf(w0, xt[off0], fmaf(w1, xt[off1], sumf[t]));
            }
            hbit <<= 2;
        }
    }
    for (int t = 0; t < nt; t++) out_acc[t] = warp_sum(sumf[t]);
}

/* Q5_K expert gate/up with int8 activations (dp4a): lane L of a row's warp takes qs bytes 32n + 4(L&7) .. +3 of each
   256-value block (n = L >> 3): the low nibbles are 4 values of sub-block 2n, the high ones 4 of sub-block 2n + 1, the
   fifth bits from qh bytes 4(L&7) .. +3 (bits 2n and 2n + 1). Per sub-block: d * sc * sum(q * x8) - dmin * m * sum(x8),
   times the activation step. All of an expert's tokens (up to 8 per pass) share the weight loads. */
#if IK_ARCH >= 610
__device__ __forceinline__ void q5k_sub_scale(const uint8_t* sc, int j, int* s_out, int* m_out) {
    if (j < 4) { *s_out = sc[j] & 63; *m_out = sc[j + 4] & 63; }
    else { *s_out = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); *m_out = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
}
__device__ __forceinline__ void q5k_row_dot_q(const uint8_t* __restrict__ wr, int nbk, int nt,
                                              const int32_t* const* xq, const float* const* xd, int lane, float* acc) {
    const int n = lane >> 3, l4 = (lane & 7) * 4;
    for (int b = 0; b < nbk; b++) {
        const uint8_t* w = wr + (size_t)b * BQ5K;
        float d = d_h2f((uint16_t)w[0] | ((uint16_t)w[1] << 8));
        float dmin = d_h2f((uint16_t)w[2] | ((uint16_t)w[3] << 8));
        int s0, m0, s1, m1;
        q5k_sub_scale(w + 4, 2 * n, &s0, &m0);
        q5k_sub_scale(w + 4, 2 * n + 1, &s1, &m1);
        uint32_t qsw = *(const uint32_t*)(w + 48 + n * 32 + l4);
        uint32_t qhw = *(const uint32_t*)(w + 16 + l4);
        uint32_t lo = qsw & 0x0F0F0F0Fu, hi = (qsw >> 4) & 0x0F0F0F0Fu;
        uint32_t hl = (qhw >> (2 * n)) & 0x01010101u, hh = (qhw >> (2 * n + 1)) & 0x01010101u;
        int qlo = (int)(lo | (hl << 4)), qhi = (int)(hi | (hh << 4));
        float c0 = d * (float)s0, c1 = d * (float)s1, k0 = dmin * (float)m0, k1 = dmin * (float)m1;
        int sb0 = b * 8 + 2 * n, sb1 = sb0 + 1;
#pragma unroll
        for (int t = 0; t < 8; t++) {
            if (t < nt) {
                int x0 = xq[t][sb0 * 8 + (lane & 7)], x1 = xq[t][sb1 * 8 + (lane & 7)];
                int i0 = __dp4a(qlo, x0, 0), i1 = __dp4a(qhi, x1, 0);
                int z0 = __dp4a(0x01010101, x0, 0), z1 = __dp4a(0x01010101, x1, 0);
                acc[t] += xd[t][sb0] * (c0 * (float)i0 - k0 * (float)z0) + xd[t][sb1] * (c1 * (float)i1 - k1 * (float)z1);
            }
        }
    }
}
#endif
extern "C" __global__ void k_q5k_moe_gu_q(const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off,
                                          const int* __restrict__ d_tok_idx, const uint8_t* const* __restrict__ exp_q5_gu,
                                          const int32_t* __restrict__ xq4, const float* __restrict__ xd,
                                          float* __restrict__ d_moe_h, int uniq_n) {
#if IK_ARCH >= 610
    int u = blockIdx.y;
    if (u >= uniq_n || d_u_off[u] == d_u_off[u + 1]) return;
    int e = d_uniq_e[u];
    const uint8_t* w = exp_q5_gu[e];
    if (!w) return;
    int rr = blockIdx.x * blockDim.y + threadIdx.y;
    if (rr >= IK_FF) return;
    int lane = threadIdx.x;
    const int nbk = IK_D / QK_K, nb32 = IK_D >> 5;
    const size_t rb = (size_t)nbk * BQ5K;
    int p0 = d_u_off[u], p1 = d_u_off[u + 1];
    const uint8_t* wg = w + (size_t)rr * rb;
    const uint8_t* wu = w + (size_t)(IK_FF + rr) * rb;
    for (int base_p = p0; base_p < p1; base_p += 8) {
        int nt = p1 - base_p; if (nt > 8) nt = 8;
        const int32_t* xqs[8];
        const float* xds[8];
        for (int i = 0; i < 8; i++) {
            int tk = d_tok_idx[base_p + (i < nt ? i : 0)];
            xqs[i] = xq4 + (size_t)tk * nb32 * 8;
            xds[i] = xd + (size_t)tk * nb32;
        }
        float g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, up[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        q5k_row_dot_q(wg, nbk, nt, xqs, xds, lane, g);
        q5k_row_dot_q(wu, nbk, nt, xqs, xds, lane, up);
        for (int i = 0; i < nt; i++) {
            float gs = warp_sum(g[i]), us = warp_sum(up[i]);
            if (lane == 0) d_moe_h[(size_t)(base_p + i) * IK_FF + rr] = d_situ(gs, us);
        }
    }
#endif
}

extern "C" __global__ void k_q5k_moe_gu(const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off,
                                        const int* __restrict__ d_tok_idx, const uint8_t* const* __restrict__ exp_q5_gu,
                                        const float* __restrict__ xf, float* __restrict__ d_moe_h, int uniq_n) {
    int u = blockIdx.y;
    if (u >= uniq_n || d_u_off[u] == d_u_off[u + 1]) return;   /* padded slots (sync-free launch) are empty */
    int e = d_uniq_e[u];
    const uint8_t* w = exp_q5_gu[e];
    if (!w) return;
    int rr = blockIdx.x * blockDim.y + threadIdx.y;
    if (rr >= IK_FF) return;
    int lane = threadIdx.x;
    const int nbk = IK_D / QK_K;
    const size_t rb = (size_t)nbk * BQ5K;
    int p0 = d_u_off[u], p1 = d_u_off[u + 1];
    const uint8_t* wg = w + (size_t)rr * rb;
    const uint8_t* wu = w + (size_t)(IK_FF + rr) * rb;
    if (p1 - p0 == 1) {
        int tk = d_tok_idx[p0];
        float g = q5k_row_dot_warp(wg, nbk, xf + (size_t)tk * IK_D, lane);
        float up = q5k_row_dot_warp(wu, nbk, xf + (size_t)tk * IK_D, lane);
        if (lane == 0) d_moe_h[(size_t)p0 * IK_FF + rr] = d_situ(g, up);
    } else {
        for (int base_p = p0; base_p < p1; base_p += 8) {
            int nt = p1 - base_p; if (nt > 8) nt = 8;
            const float* xptrs[8];
            for (int i = 0; i < nt; i++) xptrs[i] = xf + (size_t)d_tok_idx[base_p + i] * IK_D;
            float g_acc[8], u_acc[8];
            q5k_row_dot_n_warp(wg, nbk, xptrs, nt, g_acc, lane);
            q5k_row_dot_n_warp(wu, nbk, xptrs, nt, u_acc, lane);
            if (lane == 0) {
                for (int i = 0; i < nt; i++) d_moe_h[(size_t)(base_p + i) * IK_FF + rr] = d_situ(g_acc[i], u_acc[i]);
            }
        }
    }
}

/* Kepler gate/up prefill: expand a weight tile once for 32 routed tokens.
   CUDA cores accumulate both projections before applying the expert gate. */
__device__ __forceinline__ float q5k_weight(const uint8_t* w, int row, int k) {
    const uint8_t* block = w + ((size_t)row * (IK_D / QK_K) + k / QK_K) * BQ5K;
    int col = k % QK_K;
    int group = col / 32;
    const uint8_t* sc = block + 4;
    int scale = group < 4 ? sc[group] & 63 : (sc[group + 4] & 15) | ((sc[group - 4] >> 6) << 4);
    int min_scale = group < 4 ? sc[group + 4] & 63 : (sc[group + 4] >> 4) | ((sc[group] >> 6) << 4);
    int packed = block[48 + (col / 64) * 32 + (col & 31)];
    int low = ((group & 1) ? packed >> 4 : packed & 15);
    int value = low | (((block[16 + (col & 31)] >> group) & 1) << 4);
    float d = d_h2f((uint16_t)block[0] | ((uint16_t)block[1] << 8));
    float dmin = d_h2f((uint16_t)block[2] | ((uint16_t)block[3] << 8));
    return d * (float)scale * (float)value - dmin * (float)min_scale;
}

__device__ __forceinline__ float nvfp4g16_weight(
        const uint8_t* sc, const uint8_t* qs, int width, int row, int k) {
    int lane = (row % 16) * 2 + ((k / 32) & 1);
    size_t block = (size_t)(row / 16) * (width / QK_NV) + k / QK_NV;
    int col = k & 31;
    int byte = ((col & 16) >> 1) + (col & 7);
    int nibble = qs[block * 512 + lane * 16 + byte];
    nibble = (nibble >> ((col & 8) >> 1)) & 15;
    float value = init_fp4_lut_f(nibble);
    return value * d_ue4m3(sc[block * 64 + lane * 2 + ((col & 16) >> 4)]);
}

template<bool Nvfp4>
__device__ __forceinline__ void moe_gu_cuda(
        const int* d_uniq_e, const int* d_u_off, const int* d_tok_idx,
        const uint8_t* const* exp_sc, const uint8_t* const* exp_qs,
        const float* exp_scale, const float* xf, float* out, int uniq_n) {
    int u = blockIdx.y;
    if (u >= uniq_n) return;
    int first = d_u_off[u] + blockIdx.z * IK_GU_TOKENS;
    int end = d_u_off[u + 1];
    if (first >= end) return;
    int e = d_uniq_e[u];
    const uint8_t* sc = exp_sc[e];
    const uint8_t* qs = Nvfp4 ? exp_qs[e] : 0;
    if (!sc || (Nvfp4 && !qs)) return;
    float scale = Nvfp4 && exp_scale ? exp_scale[e] : 1.0f;

    __shared__ float activations[IK_GU_K][IK_GU_TOKENS + 1];
    __shared__ float gate_weights[IK_GU_ROWS][IK_GU_K + 1];
    __shared__ float up_weights[IK_GU_ROWS][IK_GU_K + 1];
    __shared__ int tokens[IK_GU_TOKENS];
    int tid = threadIdx.x;
    int row0 = blockIdx.x * IK_GU_ROWS;
    int row = tid / 8;
    int tok = tid % 8;

    for (int start = first; start < end; start += gridDim.z * IK_GU_TOKENS) {
        if (tid < IK_GU_TOKENS) tokens[tid] = start + tid < end ? d_tok_idx[start + tid] : -1;
        __syncthreads();
        float gate[4] = {}, up[4] = {};
        for (int k0 = 0; k0 < IK_D; k0 += IK_GU_K) {
            int col = tid % IK_GU_K;
            for (int i = tid / IK_GU_K; i < IK_GU_TOKENS; i += 4) {
                int src = tokens[i];
                activations[col][i] = src >= 0 ? xf[(size_t)src * IK_D + k0 + col] : 0.0f;
            }
            for (int i = tid / IK_GU_K; i < IK_GU_ROWS; i += 4) {
                int r = row0 + i;
                gate_weights[i][col] = Nvfp4 ? nvfp4g16_weight(sc, qs, IK_D, r, k0 + col)
                                              : q5k_weight(sc, r, k0 + col);
                up_weights[i][col] = Nvfp4 ? nvfp4g16_weight(sc, qs, IK_D, r + IK_FF, k0 + col)
                                            : q5k_weight(sc, r + IK_FF, k0 + col);
            }
            __syncthreads();
            #pragma unroll 8
            for (int k = 0; k < IK_GU_K; ++k) {
                float g = gate_weights[row][k], v = up_weights[row][k];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float a = activations[k][tok + i * 8];
                    gate[i] = fmaf(g, a, gate[i]);
                    up[i] = fmaf(v, a, up[i]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int at = start + tok + i * 8;
            if (at < end) out[(size_t)at * IK_FF + row0 + row] = d_situ(gate[i] * scale, up[i] * scale);
        }
    }
}

extern "C" __global__ void k_q5k_moe_gu_cuda(
        const int* d_uniq_e, const int* d_u_off, const int* d_tok_idx,
        const uint8_t* const* exp_sc, const float* xf, float* out, int uniq_n) {
    moe_gu_cuda<false>(d_uniq_e, d_u_off, d_tok_idx, exp_sc, 0, 0, xf, out, uniq_n);
}

extern "C" __global__ void k_nvfp4_moe_gu_cuda(
        const int* d_uniq_e, const int* d_u_off, const int* d_tok_idx,
        const uint8_t* const* exp_sc, const uint8_t* const* exp_qs, const float* exp_scale,
        const float* xf, const int32_t* xq4, const float* xd, float* out, int uniq_n) {
    moe_gu_cuda<true>(d_uniq_e, d_u_off, d_tok_idx, exp_sc, exp_qs, exp_scale, xf, out, uniq_n);
}

/* Down projections use the same token tile as gate/up, with contiguous
   bucketed hidden activations and a scatter back to the original slots. */
template<bool Nvfp4>
__device__ __forceinline__ void moe_dn_cuda(
        const int* d_uniq_e, const int* d_u_off, const int* d_tok_idx, const int* d_tok_slot,
        const uint8_t* const* exp_sc, const uint8_t* const* exp_qs,
        const float* exp_scale, const float* hidden, float* out, int uniq_n) {
    int u = blockIdx.y;
    if (u >= uniq_n) return;
    int first = d_u_off[u] + blockIdx.z * IK_GU_TOKENS;
    int end = d_u_off[u + 1];
    if (first >= end) return;
    int e = d_uniq_e[u];
    const uint8_t* sc = exp_sc[e];
    const uint8_t* qs = exp_qs[e];
    if (!sc || !qs) return;
    float scale = Nvfp4 && exp_scale ? exp_scale[e] : 1.0f;

    __shared__ float activations[IK_GU_K][IK_GU_TOKENS + 1];
    __shared__ float weights[IK_GU_ROWS][IK_GU_K + 1];
    __shared__ int slots[IK_GU_TOKENS];
    int tid = threadIdx.x;
    int row0 = blockIdx.x * IK_GU_ROWS;
    int row = tid / 8;
    int tok = tid % 8;
    int col = tid % IK_GU_K;

    for (int start = first; start < end; start += gridDim.z * IK_GU_TOKENS) {
        if (tid < IK_GU_TOKENS && start + tid < end) {
            int p = start + tid;
            slots[tid] = d_tok_idx[p] * IK_NU + d_tok_slot[p];
        }
        float acc[4] = {};
        for (int k0 = 0; k0 < IK_FF; k0 += IK_GU_K) {
            for (int i = tid / IK_GU_K; i < IK_GU_TOKENS; i += 4) {
                int p = start + i;
                activations[col][i] = p < end ? hidden[(size_t)p * IK_FF + k0 + col] : 0.0f;
            }
            for (int i = tid / IK_GU_K; i < IK_GU_ROWS; i += 4) {
                int r = row0 + i;
                int k = k0 + col;
                float w;
                if (Nvfp4) {
                    w = nvfp4g16_weight(sc, qs, IK_FF, r, k);
                } else {
                    size_t b = (size_t)(r / 16) * (IK_FF / QK_Q8) + k / QK_Q8;
                    float s = d_h2f(((const uint16_t*)sc)[b * 16 + (r & 15)]);
                    w = (float)((const int8_t*)qs)[b * 512 + (r & 15) * 32 + (k & 31)] * s;
                }
                weights[i][col] = w;
            }
            __syncthreads();
            #pragma unroll 8
            for (int k = 0; k < IK_GU_K; ++k) {
                float w = weights[row][k];
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] = fmaf(w, activations[k][tok + i * 8], acc[i]);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int local = tok + i * 8;
            if (start + local < end) out[(size_t)slots[local] * IK_D + row0 + row] = acc[i] * scale;
        }
        __syncthreads();
    }
}

extern "C" __global__ void k_q8_moe_dn_cuda(
        const int* d_uniq_e, const int* d_u_off, const int* d_tok_idx, const int* d_tok_slot,
        const uint8_t* const* exp_sc, const uint8_t* const* exp_qs, const float* hidden,
        const int32_t* hq4, const float* hd, float* out, int uniq_n) {
    moe_dn_cuda<false>(d_uniq_e, d_u_off, d_tok_idx, d_tok_slot, exp_sc, exp_qs, 0, hidden, out, uniq_n);
}

extern "C" __global__ void k_nvfp4_moe_dn_cuda(
        const int* d_uniq_e, const int* d_u_off, const int* d_tok_idx, const int* d_tok_slot,
        const uint8_t* const* exp_sc, const uint8_t* const* exp_qs, const float* exp_scale, const float* hidden,
        const int32_t* hq4, const float* hd, float* out, int uniq_n) {
    moe_dn_cuda<true>(d_uniq_e, d_u_off, d_tok_idx, d_tok_slot, exp_sc, exp_qs, exp_scale, hidden, out, uniq_n);
}

/* Gather and scatter the same expert buckets as the quantized kernels.
   The dense scratch covers only the current batch of experts. */
extern "C" __global__ void k_moe_blas_unpack(
        const int* experts, const int* offsets, const uint8_t* const* scales,
        const uint8_t* const* codes, const int* order, int group, int kind, int rows, int width, float* matrix) {
    int e = blockIdx.z, index = group + e;
    int u = order ? order[index] : index;
    int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    float weight = 0.0f;
    if (offsets[u] < offsets[u + 1]) {
        int expert = experts[u];
        const uint8_t* sc = scales[expert];
        if (kind == TY_Q5K) {
            weight = q5k_weight(sc, row, col);
        } else if (kind == TY_NVFP4) {
            weight = nvfp4g16_weight(sc, codes[expert], width, row, col);
        } else {
            size_t b = (size_t)(row / 16) * (width / QK_Q8) + col / QK_Q8;
            float scale = d_h2f(((const uint16_t*)sc)[b * 16 + (row & 15)]);
            const int8_t* qs = (const int8_t*)codes[expert];
            weight = (float)qs[b * 512 + (row & 15) * 32 + (col & 31)] * scale;
        }
    }
    matrix[((size_t)e * rows + row) * width + col] = weight;
}

extern "C" __global__ void k_moe_blas_unpack4(
        const int* experts, const int* offsets, const uint8_t* const* scales,
        const uint8_t* const* codes, const int* order, int group, int kind, int rows, int width, float* matrix) {
    int e = blockIdx.z, index = group + e;
    int u = order ? order[index] : index;
    int row = blockIdx.y, k = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (k >= width) return;
    float value[4] = {};
    if (offsets[u] < offsets[u + 1]) {
        int expert = experts[u];
        const uint8_t* sc = scales[expert];
        if (kind == TY_Q5K) {
            const uint8_t* block = sc + ((size_t)row * (IK_D / QK_K) + k / QK_K) * BQ5K;
            int col = k & (QK_K - 1), quant_group = col / 32;
            const uint8_t* s = block + 4;
            int scale = quant_group < 4 ? s[quant_group] & 63
                : (s[quant_group + 4] & 15) | ((s[quant_group - 4] >> 6) << 4);
            int minimum = quant_group < 4 ? s[quant_group + 4] & 63
                : (s[quant_group + 4] >> 4) | ((s[quant_group] >> 6) << 4);
            float mul = d_h2f((uint16_t)block[0] | ((uint16_t)block[1] << 8)) * (float)scale;
            float sub = d_h2f((uint16_t)block[2] | ((uint16_t)block[3] << 8)) * (float)minimum;
            uint32_t low = *(const uint32_t*)(block + 48 + (col / 64) * 32 + (col & 31));
            uint32_t high = *(const uint32_t*)(block + 16 + (col & 31));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int nibble = (low >> (j * 8 + (quant_group & 1) * 4)) & 15;
                int bit = (high >> (j * 8 + quant_group)) & 1;
                value[j] = mul * (float)(nibble | (bit << 4)) - sub;
            }
        } else if (kind == TY_NVFP4) {
            int lane = (row % 16) * 2 + ((k / 32) & 1);
            size_t block = (size_t)(row / 16) * (width / QK_NV) + k / QK_NV;
            int col = k & 31;
            int byte = ((col & 16) >> 1) + (col & 7);
            uint32_t packed = *(const uint32_t*)(codes[expert] + block * 512 + lane * 16 + byte);
            float scale = d_ue4m3(sc[block * 64 + lane * 2 + ((col & 16) >> 4)]);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                value[j] = init_fp4_lut_f((packed >> (j * 8 + ((col & 8) >> 1))) & 15) * scale;
        } else {
            size_t block = (size_t)(row / 16) * (width / QK_Q8) + k / QK_Q8;
            float scale = d_h2f(((const uint16_t*)sc)[block * 16 + (row & 15)]);
            uint32_t packed = *(const uint32_t*)(codes[expert] + block * 512 + (row & 15) * 32 + (k & 31));
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                value[j] = (float)(int8_t)(packed >> (j * 8)) * scale;
        }
    }
    float4* target = (float4*)(matrix + ((size_t)e * rows + row) * width + k);
    *target = make_float4(value[0], value[1], value[2], value[3]);
}


extern "C" __global__ void k_moe_blas_gather(
        const int* offsets, const int* tokens, const int* order, int group, int first, int n,
        int width, int down, const float* input, float* gathered) {
    int e = blockIdx.z, index = group + e;
    int u = order ? order[index] : index;
    int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    int p = offsets[u] + first + row;
    float a = 0.0f;
    if (p < offsets[u + 1]) {
        int input_row = down ? p : tokens[p];
        a = input[(size_t)input_row * width + col];
    }
    gathered[((size_t)e * n + row) * width + col] = a;
}

extern "C" __global__ void k_moe_blas_scatter(
        const int* experts, const int* offsets, const int* tokens, const int* slots,
        const float* expert_scale, const int* order, int group, int first, int n, int down,
        const float* projected, float* output) {
    int e = blockIdx.z, index = group + e;
    int u = order ? order[index] : index;
    int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    int p = offsets[u] + first + row;
    if (p >= offsets[u + 1]) return;
    int width = down ? IK_D : IK_FF;
    if (col >= width) return;
    float scale = expert_scale ? expert_scale[experts[u]] : 1.0f;
    const float* y = projected + ((size_t)e * n + row) * (down ? IK_D : IK_FF2);
    if (down) {
        size_t slot = (size_t)tokens[p] * IK_NU + slots[p];
        output[slot * IK_D + col] = y[col] * scale;
    } else {
        output[(size_t)p * IK_FF + col] = d_situ(y[col] * scale, y[col + IK_FF] * scale);
    }
}

extern "C" __global__ void k_q8g16_moe_dn(const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off,
                                          const int* __restrict__ d_tok_idx, const int* __restrict__ d_tok_slot,
                                          const uint16_t* const* __restrict__ exp_dn_sc, const int8_t* const* __restrict__ exp_dn_qs,
                                          const float* __restrict__ d_moe_h, const int32_t* __restrict__ hq4, const float* __restrict__ hd,
                                          float* __restrict__ slot_outs, int uniq_n) {
    int u = blockIdx.y;
    if (u >= uniq_n || d_u_off[u] == d_u_off[u + 1]) return;   /* padded slots (sync-free launch) are empty */
    int g_row = blockIdx.x * blockDim.y + threadIdx.y;
    int t = threadIdx.x;
    int r = t >> 1;
    int h = t & 1;
    int rr = g_row * 16 + r;
    if (g_row * 16 >= IK_D) return;
    int e = d_uniq_e[u];
    const uint16_t* wsc = exp_dn_sc[e];
    const int8_t*   wqs = exp_dn_qs[e];
    if (!wsc || !wqs) return;
    int p0 = d_u_off[u], p1 = d_u_off[u + 1];
    const int nb = IK_FF / QK_Q8;

    for (int base_p = p0; base_p < p1; base_p += 4) {
        int nt = p1 - base_p; if (nt > 4) nt = 4;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int b = 0; b < nb; b++) {
            size_t ob = (size_t)g_row * nb + b;
            float ws = d_h2f(wsc[ob * 16 + r]);
            int4 wv = ((const int4*)(wqs + ob * 512))[t];
#if IK_ARCH >= 610
            int xb = b * 8 + h * 4;
            #define DO_Q8DP(PI, AC) do { \
                int4 xv = *(const int4*)(hq4 + (size_t)(PI) * nb * 8 + xb); \
                int is = __dp4a(wv.x, xv.x, 0); is = __dp4a(wv.y, xv.y, is); is = __dp4a(wv.z, xv.z, is); is = __dp4a(wv.w, xv.w, is); \
                AC = fmaf((float)is, ws * hd[(size_t)(PI) * nb + b], AC); \
            } while (0)
            DO_Q8DP(base_p + 0, a0);
            if (nt > 1) DO_Q8DP(base_p + 1, a1);
            if (nt > 2) DO_Q8DP(base_p + 2, a2);
            if (nt > 3) DO_Q8DP(base_p + 3, a3);
            #undef DO_Q8DP
#else
            (void)hq4; (void)hd;
            uint32_t w[4] = {(uint32_t)wv.x, (uint32_t)wv.y, (uint32_t)wv.z, (uint32_t)wv.w};
            int k0 = b * 32 + h * 16;
            const float* xp0 = d_moe_h + (size_t)(base_p + 0) * IK_FF + k0;
            const float* xp1 = (nt > 1) ? (d_moe_h + (size_t)(base_p + 1) * IK_FF + k0) : NULL;
            const float* xp2 = (nt > 2) ? (d_moe_h + (size_t)(base_p + 2) * IK_FF + k0) : NULL;
            const float* xp3 = (nt > 3) ? (d_moe_h + (size_t)(base_p + 3) * IK_FF + k0) : NULL;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                uint32_t p = w[j];
                float f0 = (float)((int32_t)(p << 24) >> 24);
                float f1 = (float)((int32_t)(p << 16) >> 24);
                float f2 = (float)((int32_t)(p << 8)  >> 24);
                float f3 = (float)((int32_t)p >> 24);
                float4 xv0 = *(const float4*)(xp0 + j * 4);
                d0 = fmaf(f0, xv0.x, fmaf(f1, xv0.y, fmaf(f2, xv0.z, fmaf(f3, xv0.w, d0))));
                if (nt > 1) {
                    float4 xv1 = *(const float4*)(xp1 + j * 4);
                    d1 = fmaf(f0, xv1.x, fmaf(f1, xv1.y, fmaf(f2, xv1.z, fmaf(f3, xv1.w, d1))));
                }
                if (nt > 2) {
                    float4 xv2 = *(const float4*)(xp2 + j * 4);
                    d2 = fmaf(f0, xv2.x, fmaf(f1, xv2.y, fmaf(f2, xv2.z, fmaf(f3, xv2.w, d2))));
                }
                if (nt > 3) {
                    float4 xv3 = *(const float4*)(xp3 + j * 4);
                    d3 = fmaf(f0, xv3.x, fmaf(f1, xv3.y, fmaf(f2, xv3.z, fmaf(f3, xv3.w, d3))));
                }
            }
            a0 = fmaf(d0, ws, a0);
            if (nt > 1) a1 = fmaf(d1, ws, a1);
            if (nt > 2) a2 = fmaf(d2, ws, a2);
            if (nt > 3) a3 = fmaf(d3, ws, a3);
#endif
        }
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1);
        if (nt > 1) a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 1);
        if (nt > 2) a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, 1);
        if (nt > 3) a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, 1);
        if (h == 0 && rr < IK_D) {
            for (int i = 0; i < nt; i++) {
                float val = (i == 0 ? a0 : i == 1 ? a1 : i == 2 ? a2 : a3);
                int tk = d_tok_idx[base_p + i], sl = d_tok_slot[base_p + i];
                slot_outs[((size_t)tk * IK_NU + sl) * IK_D + rr] = val;
            }
        }
    }
}

/* Q8_0 gate/up experts (UD-Q4_K_XL keeps layers 20-23 in Q8_0), repacked to the g16 layout like the dense weights:
   gate rows 0..IK_FF-1, up rows IK_FF..2*IK_FF-1. One warp per 16-row group of gate (and the same group of up),
   2 lanes per row, up to 4 token slots per pass. */
extern "C" __global__ void k_q8g16_moe_gu(const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off,
                                          const int* __restrict__ d_tok_idx,
                                          const uint16_t* const* __restrict__ exp_gu_sc, const int8_t* const* __restrict__ exp_gu_qs,
                                          const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
                                          float* __restrict__ d_moe_h, int uniq_n) {
    int u = blockIdx.y;
    if (u >= uniq_n || d_u_off[u] == d_u_off[u + 1]) return;   /* padded slots (sync-free launch) are empty */
    int g_row = blockIdx.x * blockDim.y + threadIdx.y;
    int t = threadIdx.x;
    int r = t >> 1;
    int h = t & 1;
    int rr = g_row * 16 + r;
    if (g_row * 16 >= IK_FF) return;
    int e = d_uniq_e[u];
    const uint16_t* wsc = exp_gu_sc[e];
    const int8_t*   wqs = exp_gu_qs[e];
    if (!wsc || !wqs) return;
    int p0 = d_u_off[u], p1 = d_u_off[u + 1];
    const int nb = IK_D / QK_Q8;
    const int g_up = g_row + IK_FF / 16;                    /* the up rows' group */

    for (int base_p = p0; base_p < p1; base_p += 4) {
        int nt = p1 - base_p; if (nt > 4) nt = 4;
        int tk[4];
        for (int i = 0; i < 4; i++) tk[i] = d_tok_idx[base_p + (i < nt ? i : 0)];
        float ag[4] = {0.f, 0.f, 0.f, 0.f}, au[4] = {0.f, 0.f, 0.f, 0.f};
        for (int b = 0; b < nb; b++) {
            size_t obg = (size_t)g_row * nb + b, obu = (size_t)g_up * nb + b;
            float wsg = d_h2f(wsc[obg * 16 + r]), wsu = d_h2f(wsc[obu * 16 + r]);
            int4 wg = ((const int4*)(wqs + obg * 512))[t];
            int4 wu = ((const int4*)(wqs + obu * 512))[t];
#if IK_ARCH >= 610
            (void)xf;
            int xb = b * 8 + h * 4;
            for (int i = 0; i < nt; i++) {
                int4 xv = *(const int4*)(xq4 + (size_t)tk[i] * nb * 8 + xb);
                float dx = xd[(size_t)tk[i] * nb + b];
                int sg = __dp4a(wg.x, xv.x, 0); sg = __dp4a(wg.y, xv.y, sg); sg = __dp4a(wg.z, xv.z, sg); sg = __dp4a(wg.w, xv.w, sg);
                int su = __dp4a(wu.x, xv.x, 0); su = __dp4a(wu.y, xv.y, su); su = __dp4a(wu.z, xv.z, su); su = __dp4a(wu.w, xv.w, su);
                ag[i] = fmaf((float)sg, wsg * dx, ag[i]);
                au[i] = fmaf((float)su, wsu * dx, au[i]);
            }
#else
            (void)xq4; (void)xd;
            uint32_t pg[4] = {(uint32_t)wg.x, (uint32_t)wg.y, (uint32_t)wg.z, (uint32_t)wg.w};
            uint32_t pu[4] = {(uint32_t)wu.x, (uint32_t)wu.y, (uint32_t)wu.z, (uint32_t)wu.w};
            int k0 = b * 32 + h * 16;
            for (int i = 0; i < nt; i++) {
                const float* xp = xf + (size_t)tk[i] * IK_D + k0;
                float dg = 0.f, du = 0.f;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    float4 xv = *(const float4*)(xp + j * 4);
                    dg = fmaf((float)((int32_t)(pg[j] << 24) >> 24), xv.x, dg);
                    dg = fmaf((float)((int32_t)(pg[j] << 16) >> 24), xv.y, dg);
                    dg = fmaf((float)((int32_t)(pg[j] << 8) >> 24), xv.z, dg);
                    dg = fmaf((float)((int32_t)pg[j] >> 24), xv.w, dg);
                    du = fmaf((float)((int32_t)(pu[j] << 24) >> 24), xv.x, du);
                    du = fmaf((float)((int32_t)(pu[j] << 16) >> 24), xv.y, du);
                    du = fmaf((float)((int32_t)(pu[j] << 8) >> 24), xv.z, du);
                    du = fmaf((float)((int32_t)pu[j] >> 24), xv.w, du);
                }
                ag[i] = fmaf(dg, wsg, ag[i]);
                au[i] = fmaf(du, wsu, au[i]);
            }
#endif
        }
        for (int i = 0; i < nt; i++) {
            float g = ag[i] + __shfl_xor_sync(0xFFFFFFFFu, ag[i], 1);
            float up = au[i] + __shfl_xor_sync(0xFFFFFFFFu, au[i], 1);
            if (h == 0 && rr < IK_FF) d_moe_h[(size_t)(base_p + i) * IK_FF + rr] = d_situ(g, up);
        }
    }
}

/* ---------------------------------------------------------------- small-T kernels (k10-inkling S2)
   Decode and verify forwards (T <= 8) are bound by how many memory requests are in flight, not by launches: the
   matrix kernels below give each 16-row group (q8) or row (f32/bf16) a whole block and split K across its warps,
   so a 3072 x 2304 matvec runs on ~190 blocks of 8 warps instead of 48 blocks of 4 warps walking K alone. */
#define MV_TMAX 8

template<int TokenLimit, bool StreamWeights, int BlockUnroll = 1, bool ByteFloat = false>
__device__ __forceinline__ void q8_mv_group(const uint16_t* __restrict__ w_sc, const int8_t* __restrict__ w_qs,
                                            int rows, int K, int T,
                                            const float* __restrict__ xf, const int32_t* __restrict__ xq4,
                                            const float* __restrict__ xd, float* __restrict__ y, int ys, int g) {
    __shared__ float sm[8][TokenLimit][16];
    int tokens = TokenLimit == 1 ? 1 : T;
    int t = threadIdx.x, w = threadIdx.y, nw = blockDim.y;
    int r = t >> 1, h = t & 1;
    int nb = K >> 5;
    float acc[TokenLimit];
#pragma unroll
    for (int i = 0; i < TokenLimit; i++) acc[i] = 0.f;
#pragma unroll BlockUnroll
    for (int b = w; b < nb; b += nw) {
        size_t boff = (size_t)g * nb + b;
        float ws = d_h2f(w_sc[boff * 16 + r]);
        const int4* packed = (const int4*)(w_qs + boff * 512) + t;
        int4 wv;
#if !defined(__HIPCC__) && !defined(__HIPCC_RTC__)
        if (StreamWeights) {
            /* The packed weights are read once; leave the read-only cache for activations. */
            asm("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];"
                : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w) : "l"(packed));
        } else
#endif
        wv = *packed;
#if IK_ARCH >= 610
        if (xq4) {
        int xb = b * 8 + h * 4;
#pragma unroll
        for (int i = 0; i < TokenLimit; i++) {
            if (i < tokens) {
                int4 xv = *(const int4*)(xq4 + (size_t)i * nb * 8 + xb);
                int s = __dp4a(wv.x, xv.x, 0);
                s = __dp4a(wv.y, xv.y, s);
                s = __dp4a(wv.z, xv.z, s);
                s = __dp4a(wv.w, xv.w, s);
                acc[i] = fmaf((float)s, ws * xd[(size_t)i * nb + b], acc[i]);
            }
        }
        continue;
        }
#endif
        {
        uint32_t u[4] = {(uint32_t)wv.x, (uint32_t)wv.y, (uint32_t)wv.z, (uint32_t)wv.w};
        int k0 = b * 32 + h * 16;
#pragma unroll
        for (int i = 0; i < TokenLimit; i++) {
            if (i < tokens) {
                const float* xp = xf + (size_t)i * K + k0;
                float d = 0.f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float4 xv = *(const float4*)(xp + j * 4);
#if !defined(__HIPCC__) && !defined(__HIPCC_RTC__)
                    if (ByteFloat) {
                        // Embed the biased byte in the FP32 significand. The
                        // bias subtraction recovers every signed byte exactly.
                        uint32_t v = u[j] ^ 0x80808080u;
                        uint32_t f0, f1, f2, f3;
                        asm("{ .reg .b32 packed; mov.b32 packed, %4;\n"
                            "prmt.b32 %0, packed, 0x4b000000, 0x7650;\n"
                            "prmt.b32 %1, packed, 0x4b000000, 0x7651;\n"
                            "prmt.b32 %2, packed, 0x4b000000, 0x7652;\n"
                            "prmt.b32 %3, packed, 0x4b000000, 0x7653; }"
                            : "=r"(f0), "=r"(f1), "=r"(f2), "=r"(f3) : "r"(v));
                        d = fmaf(__uint_as_float(f0) - 8388736.f, xv.x, d);
                        d = fmaf(__uint_as_float(f1) - 8388736.f, xv.y, d);
                        d = fmaf(__uint_as_float(f2) - 8388736.f, xv.z, d);
                        d = fmaf(__uint_as_float(f3) - 8388736.f, xv.w, d);
                    } else
#endif
                    {
                        d = fmaf((float)((int32_t)(u[j] << 24) >> 24), xv.x, d);
                        d = fmaf((float)((int32_t)(u[j] << 16) >> 24), xv.y, d);
                        d = fmaf((float)((int32_t)(u[j] << 8) >> 24), xv.z, d);
                        d = fmaf((float)((int32_t)u[j] >> 24), xv.w, d);
                    }
                }
                acc[i] = fmaf(d, ws, acc[i]);
            }
        }
        }
    }
#pragma unroll
    for (int i = 0; i < TokenLimit; i++) {
        if (i < tokens) {
            float a = acc[i] + __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
            if (h == 0) sm[w][i][r] = a;
        }
    }
    __syncthreads();
    if (w == 0 && t < 16) {
        int row = g * 16 + t;
        if (row < rows) {
            for (int i = 0; i < tokens; i++) {
                float s = 0.f;
                for (int ww = 0; ww < nw; ww++) s += sm[ww][i][t];
                y[(size_t)i * ys + row] = s;
            }
        }
    }
}

extern "C" __global__ void k_q8g16_mv(const uint16_t* __restrict__ w_sc, const int8_t* __restrict__ w_qs,
                                      int rows, int K, int T,
                                      const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
                                      float* __restrict__ y, int ys) {
    q8_mv_group<MV_TMAX, false>(w_sc, w_qs, rows, K, T, xf, xq4, xd, y, ys, blockIdx.x);
}

extern "C" __global__ void k_q8g16_mv_single(const uint16_t* __restrict__ w_sc, const int8_t* __restrict__ w_qs,
                                      int rows, int K, int T,
                                      const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
                                      float* __restrict__ y, int ys) {
    q8_mv_group<1, false>(w_sc, w_qs, rows, K, T, xf, xq4, xd, y, ys, blockIdx.x);
}

extern "C" __global__ void k_q8g16_mv_stream_weights(const uint16_t* w_sc, const int8_t* w_qs, int rows,
        int K, int T, const float* xf, const int32_t* xq4, const float* xd, float* y, int ys) {
    q8_mv_group<1, true>(w_sc, w_qs, rows, K, T, xf, xq4, xd, y, ys, blockIdx.x);
}

extern "C" __global__ void k_q8g16_mv_stream2_weights(const uint16_t* w_sc, const int8_t* w_qs, int rows,
        int K, int T, const float* xf, const int32_t* xq4, const float* xd, float* y, int ys) {
    q8_mv_group<1, true, 2>(w_sc, w_qs, rows, K, T, xf, xq4, xd, y, ys, blockIdx.x);
}

extern "C" __global__ void k_q8g16_mv_bytefloat(const uint16_t* w_sc, const int8_t* w_qs, int rows,
        int K, int T, const float* xf, const int32_t* xq4, const float* xd, float* y, int ys) {
    q8_mv_group<1, true, 2, true>(w_sc, w_qs, rows, K, T, xf, xq4, xd, y, ys, blockIdx.x);
}

/* Q4_0 matrices (16-row g16 groups, 256 bytes of nibbles per 32-column block) at small T: the q8_mv_group
   scheme, one block per 16-row group with K split across its warps. k_q4g16_mm walks K alone in one warp per group,
   so a decode matvec ran on a few dozen blocks; Q4_0 projections were most of an Inkling 2 Mini token.
   ForceF32 takes the fp32 form (the pre-Pascal one) on any card, so that form can be checked on newer cards. */
template<int TokenLimit, bool ForceF32 = false>
__device__ __forceinline__ void q4_mv_group(const uint16_t* __restrict__ w_sc, const int8_t* __restrict__ w_qs,
                                            int rows, int K, int T,
                                            const float* __restrict__ xf, const int32_t* __restrict__ xq4,
                                            const float* __restrict__ xd, float* __restrict__ y, int ys, int g) {
    __shared__ float sm[8][TokenLimit][16];
    int tokens = TokenLimit == 1 ? 1 : T;
    int t = threadIdx.x, w = threadIdx.y, nw = blockDim.y;
    int r = t >> 1, h = t & 1;
    int nb = K >> 5;
    float acc[TokenLimit];
#pragma unroll
    for (int i = 0; i < TokenLimit; i++) acc[i] = 0.f;
    for (int b = w; b < nb; b += nw) {
        size_t boff = (size_t)g * nb + b;
        float ws = d_h2f(w_sc[boff * 16 + r]);
        uint4 wv = ((const uint4*)((const uint8_t*)w_qs + boff * 256))[r];
#if IK_ARCH >= 610
        if (xq4 && !ForceF32) {
            int32_t p0 = q4_unpack4(wv.x, h), p1 = q4_unpack4(wv.y, h), p2 = q4_unpack4(wv.z, h), p3 = q4_unpack4(wv.w, h);
            int xb = b * 8 + h * 4;
#pragma unroll
            for (int i = 0; i < TokenLimit; i++) {
                if (i < tokens) {
                    int4 xv = *(const int4*)(xq4 + (size_t)i * nb * 8 + xb);
                    int s = __dp4a(p0, xv.x, 0);
                    s = __dp4a(p1, xv.y, s);
                    s = __dp4a(p2, xv.z, s);
                    s = __dp4a(p3, xv.w, s);
                    acc[i] = fmaf((float)s, ws * xd[(size_t)i * nb + b], acc[i]);
                }
            }
            continue;
        }
#endif
        {
            uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
            int k0 = b * 32 + h * 16;
#pragma unroll
            for (int i = 0; i < TokenLimit; i++) {
                if (i < tokens) {
                    const float* xp = xf + (size_t)i * K + k0;
                    float d = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        uint32_t n = h ? ((u[j] >> 4) & 0x0F0F0F0Fu) : (u[j] & 0x0F0F0F0Fu);
                        float4 xv = *(const float4*)(xp + j * 4);
                        d = fmaf((float)((int)(n & 15u) - 8), xv.x, d);
                        d = fmaf((float)((int)((n >> 8) & 15u) - 8), xv.y, d);
                        d = fmaf((float)((int)((n >> 16) & 15u) - 8), xv.z, d);
                        d = fmaf((float)((int)(n >> 24) - 8), xv.w, d);
                    }
                    acc[i] = fmaf(d, ws, acc[i]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < TokenLimit; i++) {
        if (i < tokens) {
            float a = acc[i] + __shfl_xor_sync(0xFFFFFFFFu, acc[i], 1);
            if (h == 0) sm[w][i][r] = a;
        }
    }
    __syncthreads();
    if (w == 0 && t < 16) {
        int row = g * 16 + t;
        if (row < rows) {
            for (int i = 0; i < tokens; i++) {
                float s = 0.f;
                for (int ww = 0; ww < nw; ww++) s += sm[ww][i][t];
                y[(size_t)i * ys + row] = s;
            }
        }
    }
}

extern "C" __global__ void k_q4g16_mv(const uint16_t* __restrict__ w_sc, const int8_t* __restrict__ w_qs,
                                      int rows, int K, int T,
                                      const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
                                      float* __restrict__ y, int ys) {
    q4_mv_group<MV_TMAX>(w_sc, w_qs, rows, K, T, xf, xq4, xd, y, ys, blockIdx.x);
}

extern "C" __global__ void k_q4g16_mv_single(const uint16_t* __restrict__ w_sc, const int8_t* __restrict__ w_qs,
                                             int rows, int K, int T,
                                             const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
                                             float* __restrict__ y, int ys) {
    q4_mv_group<1>(w_sc, w_qs, rows, K, T, xf, xq4, xd, y, ys, blockIdx.x);
}

extern "C" __global__ void k_q4g16_mv_f32(const uint16_t* __restrict__ w_sc, const int8_t* __restrict__ w_qs,
                                          int rows, int K, int T,
                                          const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
                                          float* __restrict__ y, int ys) {
    q4_mv_group<MV_TMAX, true>(w_sc, w_qs, rows, K, T, xf, xq4, xd, y, ys, blockIdx.x);
}

extern "C" __global__ void k_q4g16_mv_single_f32(const uint16_t* __restrict__ w_sc, const int8_t* __restrict__ w_qs,
                                                 int rows, int K, int T,
                                                 const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
                                                 float* __restrict__ y, int ys) {
    q4_mv_group<1, true>(w_sc, w_qs, rows, K, T, xf, xq4, xd, y, ys, blockIdx.x);
}

/* several matvecs of one forward step in one launch (the attention projections, the loop-control gates): the
   blocks of job j are g0[j] .. g0[j+1]-1, each block computes exactly what k_q8g16_mv computes for that group, so
   the results are bit-identical; small matrices (1,024 rows = 64 blocks) no longer leave most SMs idle */
template<int TokenLimit, bool StreamWeights, int BlockUnroll = 1, bool ByteFloat = false>
__device__ __forceinline__ void q8_mv_multi(const MvJobs& J) {
    int g = blockIdx.x, j = 0;
    while (j + 1 < J.n && g >= J.g0[j + 1]) j++;
    q8_mv_group<TokenLimit, StreamWeights, BlockUnroll, ByteFloat>(J.sc[j], J.qs[j], J.rows[j], J.K, J.T, J.xf[j], J.xq4[j],
                                                       J.xd[j], J.y[j], J.ys[j], g - J.g0[j]);
}

extern "C" __global__ void k_q8g16_mv_multi(MvJobs J) {
    q8_mv_multi<MV_TMAX, false>(J);
}

extern "C" __global__ void k_q8g16_mv_multi_single(MvJobs J) {
    q8_mv_multi<1, false>(J);
}

extern "C" __global__ void k_q8g16_mv_multi_stream_weights(MvJobs J) {
    q8_mv_multi<1, true>(J);
}

extern "C" __global__ void k_q8g16_mv_multi_stream2_weights(MvJobs J) {
    q8_mv_multi<1, true, 2>(J);
}

extern "C" __global__ void k_q8g16_mv_multi_bytefloat(MvJobs J) {
    q8_mv_multi<1, true, 2, true>(J);
}

/* one block per output row; threads stride K (float4 / 4 x bf16), then one block reduction per token */
__device__ __forceinline__ void mv_block_store(float* acc, int T, float* __restrict__ y, int ys, int row) {
    __shared__ float sm[8][MV_TMAX];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int i = 0; i < MV_TMAX; i++) {
        if (i < T) {
            float a = warp_sum(acc[i]);
            if (lane == 0) sm[wid][i] = a;
        }
    }
    __syncthreads();
    if (tid < T) {
        float s = 0.f;
        for (int ww = 0; ww < (int)(blockDim.x >> 5); ww++) s += sm[ww][tid];
        y[(size_t)tid * ys + row] = s;
    }
}

extern "C" __global__ void k_f32_mv(const float* __restrict__ w, int rows, int K, int T,
                                    const float* __restrict__ x, int xs, float* __restrict__ y, int ys) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* wr = w + (size_t)row * K;
    float acc[MV_TMAX];
#pragma unroll
    for (int i = 0; i < MV_TMAX; i++) acc[i] = 0.f;
    for (int k = threadIdx.x * 4; k < K; k += blockDim.x * 4) {
        float4 wv = *(const float4*)(wr + k);
#pragma unroll
        for (int i = 0; i < MV_TMAX; i++) {
            if (i < T) {
                float4 xv = *(const float4*)(x + (size_t)i * xs + k);
                acc[i] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[i]))));
            }
        }
    }
    mv_block_store(acc, T, y, ys, row);
}

extern "C" __global__ void k_bf16_mv(const uint16_t* __restrict__ w, int rows, int K, int T,
                                     const float* __restrict__ x, int xs, float* __restrict__ y, int ys) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const uint16_t* wr = w + (size_t)row * K;
    float acc[MV_TMAX];
#pragma unroll
    for (int i = 0; i < MV_TMAX; i++) acc[i] = 0.f;
    for (int k = threadIdx.x * 4; k < K; k += blockDim.x * 4) {
        uint2 p = *(const uint2*)(wr + k);
        float w0 = d_bf16((uint16_t)(p.x & 0xFFFFu)), w1 = d_bf16((uint16_t)(p.x >> 16));
        float w2 = d_bf16((uint16_t)(p.y & 0xFFFFu)), w3 = d_bf16((uint16_t)(p.y >> 16));
#pragma unroll
        for (int i = 0; i < MV_TMAX; i++) {
            if (i < T) {
                float4 xv = *(const float4*)(x + (size_t)i * xs + k);
                acc[i] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[i]))));
            }
        }
    }
    mv_block_store(acc, T, y, ys, row);
}

/* k_mix in one pass over the sources: every rms and every query dot product of a token at once, reduced together */
extern "C" __global__ void k_mix2(const float* __restrict__ b0, const float* __restrict__ b1,
                                  const float* __restrict__ b2, const float* __restrict__ b3,
                                  int nblk, const float* __restrict__ cur,
                                  const float* __restrict__ query, int nq, int T, float* __restrict__ out) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nwarp = blockDim.x >> 5;
    const float* ptrs[5] = {NULL, NULL, NULL, NULL, NULL};
    if (nblk > 0) ptrs[0] = b0 + (size_t)t * IK_D;
    if (nblk > 1) ptrs[1] = b1 + (size_t)t * IK_D;
    if (nblk > 2) ptrs[2] = b2 + (size_t)t * IK_D;
    if (nblk > 3) ptrs[3] = b3 + (size_t)t * IK_D;
    ptrs[nblk] = cur + (size_t)t * IK_D;
    int ns = nblk + 1;
    float ss[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    float dq[4][5];
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
        for (int s = 0; s < 5; s++) dq[q][s] = 0.f;
    for (int i = tid; i < IK_D; i += blockDim.x) {
        float wq[4];
#pragma unroll
        for (int q = 0; q < 4; q++) wq[q] = (q < nq) ? query[(size_t)q * IK_D + i] : 0.f;
#pragma unroll
        for (int s = 0; s < 5; s++) {
            if (s < ns) {
                float v = ptrs[s][i];
                ss[s] = fmaf(v, v, ss[s]);
#pragma unroll
                for (int q = 0; q < 4; q++) dq[q][s] = fmaf(v, wq[q], dq[q][s]);
            }
        }
    }
    __shared__ float red[32][25];
    __shared__ float s_inv[5], s_w[4][5];
#pragma unroll
    for (int s = 0; s < 5; s++) {
        float a = warp_sum(ss[s]);
        if (lane == 0) red[wid][s] = a;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            float b = warp_sum(dq[q][s]);
            if (lane == 0) red[wid][5 + q * 5 + s] = b;
        }
    }
    __syncthreads();
    /* the 25 sums across the warps in parallel (one thread each; was one thread for all 25 x nwarp: 6 us) */
    __shared__ float tot[25];
    if (tid < 25) {
        float a = 0.f;
        for (int ww = 0; ww < nwarp; ww++) a += red[ww][tid];
        tot[tid] = a;
    }
    __syncthreads();
    if (tid == 0) {
        for (int s = 0; s < ns; s++) s_inv[s] = rsqrtf(tot[s] / (float)IK_D + IK_RMS_EPS);
        const float inv_sqrt_d = 1.0f / 48.0f;
        for (int q = 0; q < nq; q++) {
            float mx = -1e30f;
            for (int s = 0; s < ns; s++) {
                s_w[q][s] = tot[5 + q * 5 + s] * s_inv[s] * inv_sqrt_d;
                if (s_w[q][s] > mx) mx = s_w[q][s];
            }
            float sum = 0.f;
            for (int s = 0; s < ns; s++) { s_w[q][s] = expf(s_w[q][s] - mx); sum += s_w[q][s]; }
            float inv = 1.0f / sum;
            for (int s = 0; s < ns; s++) s_w[q][s] *= inv;
        }
    }
    __syncthreads();
    for (int q = 0; q < nq; q++) {
        float* dst = out + ((size_t)t * nq + q) * IK_D;
        for (int i = tid; i < IK_D; i += blockDim.x) {
            float acc = 0.f;
            for (int s = 0; s < ns; s++) acc = fmaf(s_w[q][s] * s_inv[s], ptrs[s][i], acc);
            dst[i] = acc;
        }
    }
}

/* k_mix for decode / verify in two short kernels over MIX_S slices of 256 values (k_mix2 runs one block per token: a
   decode step's 130 calls cost ~14 us each, latency-bound on one SM). k_mix_part: per (token, slice) the 5 rms sums and
   20 query dots of the slice -> part[t][slice][25]; k_mix_out: per (token, slice) the slices' sums in slice order, the
   softmax weights (as k_mix2), and the slice's outputs. */
#define MIX_S (IK_D / 256)
extern "C" __global__ void k_mix_part(const float* __restrict__ b0, const float* __restrict__ b1,
                                      const float* __restrict__ b2, const float* __restrict__ b3,
                                      int nblk, const float* __restrict__ cur,
                                      const float* __restrict__ query, int nq, int T, float* __restrict__ part) {
    int t = blockIdx.x, sl = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int i = sl * 256 + tid;
    const float* ptrs[5] = {NULL, NULL, NULL, NULL, NULL};
    if (nblk > 0) ptrs[0] = b0 + (size_t)t * IK_D;
    if (nblk > 1) ptrs[1] = b1 + (size_t)t * IK_D;
    if (nblk > 2) ptrs[2] = b2 + (size_t)t * IK_D;
    if (nblk > 3) ptrs[3] = b3 + (size_t)t * IK_D;
    ptrs[nblk] = cur + (size_t)t * IK_D;
    int ns = nblk + 1;
    float v[25];
    float wq[4];
#pragma unroll
    for (int q = 0; q < 4; q++) wq[q] = (q < nq) ? query[(size_t)q * IK_D + i] : 0.f;
#pragma unroll
    for (int s = 0; s < 5; s++) {
        float x = (s < ns) ? ptrs[s][i] : 0.f;
        v[s] = x * x;
#pragma unroll
        for (int q = 0; q < 4; q++) v[5 + q * 5 + s] = x * wq[q];
    }
    __shared__ float red[8][25];
#pragma unroll
    for (int j = 0; j < 25; j++) {
        float a = warp_sum(v[j]);
        if (lane == 0) red[wid][j] = a;
    }
    __syncthreads();
    if (tid < 25) {
        float a = 0.f;
        for (int w = 0; w < 8; w++) a += red[w][tid];
        part[((size_t)t * MIX_S + sl) * 25 + tid] = a;
    }
}
extern "C" __global__ void k_mix_out(const float* __restrict__ b0, const float* __restrict__ b1,
                                     const float* __restrict__ b2, const float* __restrict__ b3,
                                     int nblk, const float* __restrict__ cur, int nq, int T,
                                     const float* __restrict__ part, float* __restrict__ out) {
    int t = blockIdx.x, sl = blockIdx.y, tid = threadIdx.x;
    int i = sl * 256 + tid;
    const float* ptrs[5] = {NULL, NULL, NULL, NULL, NULL};
    if (nblk > 0) ptrs[0] = b0 + (size_t)t * IK_D;
    if (nblk > 1) ptrs[1] = b1 + (size_t)t * IK_D;
    if (nblk > 2) ptrs[2] = b2 + (size_t)t * IK_D;
    if (nblk > 3) ptrs[3] = b3 + (size_t)t * IK_D;
    ptrs[nblk] = cur + (size_t)t * IK_D;
    int ns = nblk + 1;
    __shared__ float tot[25], s_inv[5], s_w[4][5];
    if (tid < 25) {
        float a = 0.f;
        for (int k = 0; k < MIX_S; k++) a += part[((size_t)t * MIX_S + k) * 25 + tid];
        tot[tid] = a;
    }
    __syncthreads();
    if (tid == 0) {
        for (int s = 0; s < ns; s++) s_inv[s] = rsqrtf(tot[s] / (float)IK_D + IK_RMS_EPS);
        const float inv_sqrt_d = 1.0f / 48.0f;
        for (int q = 0; q < nq; q++) {
            float mx = -1e30f;
            for (int s = 0; s < ns; s++) {
                s_w[q][s] = tot[5 + q * 5 + s] * s_inv[s] * inv_sqrt_d;
                if (s_w[q][s] > mx) mx = s_w[q][s];
            }
            float sum = 0.f;
            for (int s = 0; s < ns; s++) { s_w[q][s] = expf(s_w[q][s] - mx); sum += s_w[q][s]; }
            float inv = 1.0f / sum;
            for (int s = 0; s < ns; s++) s_w[q][s] *= inv;
        }
    }
    __syncthreads();
    for (int q = 0; q < nq; q++) {
        float acc = 0.f;
        for (int s = 0; s < ns; s++) acc = fmaf(s_w[q][s] * s_inv[s], ptrs[s][i], acc);
        out[((size_t)t * nq + q) * IK_D + i] = acc;
    }
}

/* the loop-control gates, one warp per output row (the rows' 64 weights are read coalesced) */
extern "C" __global__ void k_ctrl_apply2(const float* __restrict__ w_gain, const float* __restrict__ w_forget,
                                         const float* __restrict__ g, float* __restrict__ cur,
                                         const float* __restrict__ msg, int msg_stride, int T) {
    int rr = blockIdx.x * blockDim.y + threadIdx.y;
    int t = blockIdx.y, lane = threadIdx.x;
    if (rr >= IK_D || t >= T) return;
    float g0 = g[(size_t)t * IK_GRANK + lane], g1 = g[(size_t)t * IK_GRANK + 32 + lane];
    const float* wg = w_gain + (size_t)rr * IK_GRANK;
    const float* wf = w_forget + (size_t)rr * IK_GRANK;
    float ag = warp_sum(fmaf(wg[lane], g0, wg[32 + lane] * g1));
    float af = warp_sum(fmaf(wf[lane], g0, wf[32 + lane] * g1));
    if (lane == 0) {
        float c = cur[(size_t)t * IK_D + rr];
        float m = msg[(size_t)t * msg_stride + rr];
        cur[(size_t)t * IK_D + rr] = (1.0f - tanhf(af)) * c + tanhf(ag) * m;
    }
}

/* ---------------------------------------------------------------- prompt GEMM on int8 tensor cores (k10-inkling S4)
   y[t][row] = sum_b ws[row,b] * xd[t,b] * sum_{k<32} wq[row, 32b+k] * xq[t, 32b+k] for the g16-repacked Q8 weights
   and the q8-quantized activations (k_quant_q8). A block holds 4 groups of 16 rows and 64 tokens; each warp one
   group: per 32-wide k block it stages the group's 16x32 int8 tile and the 64x32 activation tile in shared memory,
   runs 8 mma.m16n8k32 (s8 x s8 -> s32), and folds the block's int32 result into float with the two scales.
   Each weight byte is read once per 64 tokens (the matvec kernels read it once per 4). sm_80+. */
#define MMA_TOK 64
template <bool Pipeline>
static __device__ __forceinline__ void q8g16_mma_body(const uint16_t* __restrict__ w_sc, const int8_t* __restrict__ w_qs,
                                                      int rows, int K, int T,
                                                      const int32_t* __restrict__ xq4, const float* __restrict__ xd,
                                                      float* __restrict__ y, int ys) {
#if __CUDA_ARCH__ >= 800
    constexpr int Stages = Pipeline ? 2 : 1, BStride = Pipeline ? 8 : 9;
    __shared__ __align__(16) int32_t sA[Stages][4][16][8];
    __shared__ __align__(16) int32_t sB[Stages][MMA_TOK][BStride];
    __shared__ float sXd[Stages][MMA_TOK];
    int lane = threadIdx.x, w = threadIdx.y;
    int g = blockIdx.x * 4 + w;               /* this warp's 16-row group */
    int t0 = blockIdx.y * MMA_TOK;
    int nb = K >> 5;
    int gid = lane >> 2, tig = lane & 3;
    int ngroups = (rows + 15) >> 4;
    bool active = g < ngroups;
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++) { acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f; }
    int tid = w * 32 + lane;
    auto issue = [&](int b, int stage) {
        const int tt = tid >> 1, tok = t0 + tt, half = tid & 1;
        const int src_half = 4 * half;
        // Swap 16-byte halves on alternating token pairs to spread the matrix operands across banks.
        const int dst_half = 4 * (half ^ ((tt >> 1) & 1));
        const int32_t* x = tok < T ? xq4 + ((size_t)tok * nb + b) * 8 + src_half : xq4;
        const int8_t* weight = active ? w_qs + ((size_t)g * nb + b) * 512 + lane * 16 : w_qs;
        const unsigned av = (unsigned)__cvta_generic_to_shared(&sA[stage][w][lane >> 1][4 * (lane & 1)]);
        const unsigned bv = (unsigned)__cvta_generic_to_shared(&sB[stage][tt][dst_half]);
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::
                     "r"(av), "l"(weight), "r"(active ? 16 : 0) : "memory");
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::
                     "r"(bv), "l"(x), "r"(tok < T ? 16 : 0) : "memory");
        if (tid < MMA_TOK) {
            const int t = t0 + tid;
            sXd[stage][tid] = t < T ? xd[(size_t)t * nb + b] : 0.f;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    if (Pipeline && nb) issue(0, 0);
    for (int b = 0; b < nb; b++) {
        const int stage = Pipeline ? b & 1 : 0;
        if (Pipeline) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            // All warps have finished reading the other stage before it is reused.
            __syncthreads();
            if (b + 1 < nb) issue(b + 1, stage ^ 1);
        }
        /* activations: 64 tokens x 8 ints, 128 threads -> 4 ints each */
        for (int i = tid; !Pipeline && i < MMA_TOK * 8; i += 128) {
            int tt = i >> 3, q = i & 7, tok = t0 + tt;
            sB[stage][tt][q] = (tok < T) ? xq4[((size_t)tok * nb + b) * 8 + q] : 0;
        }
        if (!Pipeline && tid < MMA_TOK) {
            int tok = t0 + tid;
            sXd[stage][tid] = (tok < T) ? xd[(size_t)tok * nb + b] : 0.f;
        }
        float ws_lo = 0.f, ws_hi = 0.f;
        if (active) {
            size_t boff = (size_t)g * nb + b;
            if (!Pipeline) {
                int4 wv = ((const int4*)(w_qs + boff * 512))[lane];
                int rr = lane >> 1, hh = lane & 1;
                sA[stage][w][rr][hh * 4 + 0] = wv.x; sA[stage][w][rr][hh * 4 + 1] = wv.y;
                sA[stage][w][rr][hh * 4 + 2] = wv.z; sA[stage][w][rr][hh * 4 + 3] = wv.w;
            }
            ws_lo = d_h2f(w_sc[boff * 16 + gid]);
            ws_hi = d_h2f(w_sc[boff * 16 + gid + 8]);
        }
        if (!Pipeline) __syncthreads();
        if (active) {
            uint32_t a0 = (uint32_t)sA[stage][w][gid][tig], a1 = (uint32_t)sA[stage][w][gid + 8][tig];
            uint32_t a2 = (uint32_t)sA[stage][w][gid][4 + tig], a3 = (uint32_t)sA[stage][w][gid + 8][4 + tig];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int n = j * 8 + gid;                                     /* the token column this thread loads */
                const int half = Pipeline ? 4 * ((n >> 1) & 1) : 0;
                uint32_t b0 = (uint32_t)sB[stage][n][tig + half], b1 = (uint32_t)sB[stage][n][tig + (4 ^ half)];
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                             "{%0,%1,%2,%3};\n"
                             : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                int cn = j * 8 + tig * 2;                                /* the token columns of c0/c1 (and c2/c3) */
                float x0 = sXd[stage][cn], x1 = sXd[stage][cn + 1];
                acc[j][0] = fmaf((float)c0, ws_lo * x0, acc[j][0]);
                acc[j][1] = fmaf((float)c1, ws_lo * x1, acc[j][1]);
                acc[j][2] = fmaf((float)c2, ws_hi * x0, acc[j][2]);
                acc[j][3] = fmaf((float)c3, ws_hi * x1, acc[j][3]);
            }
        }
        if (!Pipeline) __syncthreads();
    }
    if (!active) return;
    int row_lo = g * 16 + gid, row_hi = row_lo + 8;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int tok = t0 + j * 8 + tig * 2;
        if (tok < T) {
            if (row_lo < rows) y[(size_t)tok * ys + row_lo] = acc[j][0];
            if (row_hi < rows) y[(size_t)tok * ys + row_hi] = acc[j][2];
        }
        if (tok + 1 < T) {
            if (row_lo < rows) y[(size_t)(tok + 1) * ys + row_lo] = acc[j][1];
            if (row_hi < rows) y[(size_t)(tok + 1) * ys + row_hi] = acc[j][3];
        }
    }
#else
    (void)w_sc; (void)w_qs; (void)rows; (void)K; (void)T; (void)xq4; (void)xd; (void)y; (void)ys;
#endif
}

#define Q8G16_MMA(name, pipeline)                                                                                  \
    extern "C" __global__ void name(const uint16_t* w_sc, const int8_t* w_qs, int rows, int K, int T,               \
                                   const int32_t* xq4, const float* xd, float* y, int ys) {                          \
        q8g16_mma_body<pipeline>(w_sc, w_qs, rows, K, T, xq4, xd, y, ys);                                         \
    }
Q8G16_MMA(k_q8g16_mma, false)
Q8G16_MMA(k_q8g16_mma_pipeline, true)
#undef Q8G16_MMA

/* ---------------------------------------------------------------- DFlash 2 drafter kernels (k10-inkling S3)
   The math of the DFlash 2 draft model (inco.ai weights, Z Lab's DFlash): grouped two-tap dynamic convolution over
   the block positions, 32-head attention over the cached context and the block, top-16 candidates per position and
   the bilinear path selector. */
#define DF2_D 2304
#define DF2_NDYN 576            /* kernel_projection rows: 2 (prepare / finish) x 2 taps x 144 groups */

/* out[p][c] = sum_{o<2} (base[which][o][c] + dyn[p][which][o][c/16]) * x[p-o][c], x[-1] = 0 */
extern "C" __global__ void k_df2_conv(const float* __restrict__ x, const float* __restrict__ dyn, int which,
                                      const float* __restrict__ base, float* __restrict__ out) {
    int p = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= DF2_D) return;
    int g = c >> 4;
    const float* dp = dyn + (size_t)p * DF2_NDYN + which * 288;
    const float* bp = base + (size_t)which * 2 * DF2_D;
    float v = (bp[c] + dp[g]) * x[(size_t)p * DF2_D + c];
    if (p > 0) v += (bp[DF2_D + c] + dp[144 + g]) * x[(size_t)(p - 1) * DF2_D + c];
    out[(size_t)p * DF2_D + c] = v;
}

extern "C" __global__ void k_df2_rope(float* __restrict__ x, int nh, int rows, int pos0, float theta) {
    int r = blockIdx.x / nh, h = blockIdx.x % nh, j = threadIdx.x;
    if (r >= rows || j >= 64) return;
    float* v = x + ((size_t)r * nh + h) * 128;
    float ang = (float)(pos0 + r) * powf(theta, -2.0f * (float)j / 128.0f);
    float s, c;
    sincosf(ang, &s, &c);
    float a = v[j], b = v[j + 64];
    v[j] = a * c - b * s;
    v[j + 64] = a * s + b * c;
}

/* block queries (nrow x nh heads) over the cached context keys inside the window and the block's own keys (not
   causal). Context keys live in a ring of `ring` slots; query i sits at pos0 + i and sees context positions
   (pos0 + i - win, pos0). One block of 4 warps per (row, head). */
/* (DF2_AW warps per (row, head): the window's 2,048 keys in 16 interleaved strands; 4 left a long context's draft
   latency-bound) */
#define DF2_AW 16
extern "C" __global__ void k_df2_attn(const float* __restrict__ q, const float* __restrict__ kb,
                                      const float* __restrict__ vb, const uint16_t* __restrict__ ck,
                                      const uint16_t* __restrict__ cv, int nh, int nkv, int nrow, int pos0,
                                      int ring, int win, float* __restrict__ out) {
    int i = blockIdx.x / nh, h = blockIdx.x % nh, kh = h / (nh / nkv);
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31, c0 = lane * 4;
    int kvd = nkv * 128;
    const float* qv = q + ((size_t)i * nh + h) * 128 + c0;
    float q0 = qv[0], q1 = qv[1], q2 = qv[2], q3 = qv[3];
    const float scale = 0.08838834764831845f;
    float m = -1e30f, den = 0.f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    int qpos = pos0 + i;
    int k_start = qpos - win + 1 > 0 ? qpos - win + 1 : 0;
    int npast = pos0 > k_start ? pos0 - k_start : 0;
    int nkeys = npast + nrow;
    for (int idx = w; idx < nkeys; idx += DF2_AW) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (idx < npast) {
            int kp = k_start + idx;
            size_t off = (size_t)(kp % ring) * kvd + kh * 128 + c0;
            k0 = d_h2f(ck[off]); k1 = d_h2f(ck[off + 1]); k2 = d_h2f(ck[off + 2]); k3 = d_h2f(ck[off + 3]);
            v0 = d_h2f(cv[off]); v1 = d_h2f(cv[off + 1]); v2 = d_h2f(cv[off + 2]); v3 = d_h2f(cv[off + 3]);
        } else {
            size_t off = (size_t)(idx - npast) * kvd + kh * 128 + c0;
            k0 = kb[off]; k1 = kb[off + 1]; k2 = kb[off + 2]; k3 = kb[off + 3];
            v0 = vb[off]; v1 = vb[off + 1]; v2 = vb[off + 2]; v3 = vb[off + 3];
        }
        float s = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * scale;
        float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
        den = den * eo + en;
        o0 = o0 * eo + en * v0; o1 = o1 * eo + en * v1; o2 = o2 * eo + en * v2; o3 = o3 * eo + en * v3;
        m = mn;
    }
    __shared__ float sm_m[DF2_AW], sm_d[DF2_AW], sm_o[DF2_AW][128];
    if (lane == 0) { sm_m[w] = m; sm_d[w] = den; }
    sm_o[w][c0] = o0; sm_o[w][c0 + 1] = o1; sm_o[w][c0 + 2] = o2; sm_o[w][c0 + 3] = o3;
    __syncthreads();
    if (w == 0) {
        float M = sm_m[0];
        for (int ww = 1; ww < DF2_AW; ww++) M = fmaxf(M, sm_m[ww]);
        float Dn = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int ww = 0; ww < DF2_AW; ww++) {
            float f = __expf(sm_m[ww] - M);
            Dn += sm_d[ww] * f;
            a0 += sm_o[ww][c0] * f; a1 += sm_o[ww][c0 + 1] * f; a2 += sm_o[ww][c0 + 2] * f; a3 += sm_o[ww][c0 + 3] * f;
        }
        float inv = 1.0f / Dn;
        float* ov = out + ((size_t)i * nh + h) * 128 + c0;
        ov[0] = a0 * inv; ov[1] = a1 * inv; ov[2] = a2 * inv; ov[3] = a3 * inv;
    }
}

/* the 16 largest logits of each row (ties: the lower token id), softcapped: one block of 1024 threads per row */
extern "C" __global__ void k_df2_topk(const float* __restrict__ logits, int ldl, int V, float softcap,
                                      int* __restrict__ cand, float* __restrict__ unary) {
    int row = blockIdx.x, tid = threadIdx.x;
    const float* lg = logits + (size_t)row * ldl;
    float tv[16];
    int ti[16];
#pragma unroll
    for (int j = 0; j < 16; j++) { tv[j] = -1e30f; ti[j] = 0x7fffffff; }
    for (int i = tid; i < V; i += blockDim.x) {
        float v = lg[i];
        if (v > tv[15]) {
            int j = 15;
            while (j > 0 && tv[j - 1] < v) { tv[j] = tv[j - 1]; ti[j] = ti[j - 1]; j--; }
            tv[j] = v; ti[j] = i;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32], st[32];
    __shared__ int win_t;
    int hp = 0, lane = tid & 31, wid = tid >> 5;
    for (int r = 0; r < 16; r++) {
        float v = hp < 16 ? tv[hp] : -1e30f;
        int id = hp < 16 ? ti[hp] : 0x7fffffff;
        int t = tid;
        for (int o = 16; o > 0; o >>= 1) {
            float v2 = __shfl_xor_sync(0xFFFFFFFFu, v, o);
            int id2 = __shfl_xor_sync(0xFFFFFFFFu, id, o), t2 = __shfl_xor_sync(0xFFFFFFFFu, t, o);
            if (v2 > v || (v2 == v && id2 < id)) { v = v2; id = id2; t = t2; }
        }
        if (lane == 0) { sv[wid] = v; si[wid] = id; st[wid] = t; }
        __syncthreads();
        if (tid == 0) {
            float bv = sv[0]; int bi = si[0], bt = st[0];
            for (int ww = 1; ww < (int)(blockDim.x >> 5); ww++)
                if (sv[ww] > bv || (sv[ww] == bv && si[ww] < bi)) { bv = sv[ww]; bi = si[ww]; bt = st[ww]; }
            cand[row * 16 + r] = bi;
            unary[row * 16 + r] = softcap > 0.f ? softcap * tanhf(bv / softcap) : bv;
            win_t = bt;
        }
        __syncthreads();
        if (tid == win_t) hp++;
        __syncthreads();
    }
}

/* the selector's path: position i takes the candidate k with the largest
   unary[i][k] + sum_r pred_cb[prev][r] * hproj[i][r] * succ_cb[cand[i][k]][r]; prev starts at the anchor.
   One block of 16 warps (warp k = candidate k). */
extern "C" __global__ void k_df2_select(const float* __restrict__ unary, const int* __restrict__ cand,
                                        const float* __restrict__ hproj, const uint16_t* __restrict__ pred_cb,
                                        const uint16_t* __restrict__ succ_cb, int n, int* __restrict__ prev,
                                        int* __restrict__ toks) {
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float score[16];
    __shared__ int cur;
    if (threadIdx.x == 0) cur = prev[0];
    __syncthreads();
    for (int i = 0; i < n; i++) {
        int ck = cand[i * 16 + w];
        const uint16_t* pc = pred_cb + (size_t)cur * 256;
        const uint16_t* sc = succ_cb + (size_t)ck * 256;
        const float* hp = hproj + (size_t)i * 256;
        float a = 0.f;
        for (int r = lane; r < 256; r += 32) a = fmaf(d_bf16(pc[r]) * hp[r], d_bf16(sc[r]), a);
        a = warp_sum(a);
        if (lane == 0) score[w] = unary[i * 16 + w] + a;
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 0;
            for (int k = 1; k < 16; k++) if (score[k] > score[b]) b = k;
            float sec = -1e30f;
            for (int k = 0; k < 16; k++) if (k != b && score[k] > sec) sec = score[k];
            cur = cand[i * 16 + b];
            toks[i] = cur;
            toks[8 + i] = __float_as_int(score[b] - sec);   /* the selector's margin (adaptive draft length) */
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) prev[0] = cur;
}

/* ---------------------------------------------------------------- Core Transformer Kernels */
extern "C" __global__ void k_rmsnorm(float* __restrict__ dst, const float* __restrict__ src,
                                     const float* __restrict__ w, int n, int T) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    const float* xs = src + (size_t)t * n;
    float* yd = dst + (size_t)t * n;
    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = xs[i];
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(block_reduce_sum_256(ss) / (float)n + IK_RMS_EPS);
    if (w) {
        for (int i = tid; i < n; i += 256) yd[i] = xs[i] * inv * w[i];
    } else {
        for (int i = tid; i < n; i += 256) yd[i] = xs[i] * inv;
    }
}

extern "C" __global__ void k_mix(const float* __restrict__ b0, const float* __restrict__ b1,
                                 const float* __restrict__ b2, const float* __restrict__ b3,
                                 int nblk, const float* __restrict__ cur,
                                 const float* __restrict__ query, int nq, int T, float* __restrict__ out) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    const float* ptrs[5] = {NULL, NULL, NULL, NULL, NULL};
    if (nblk > 0) ptrs[0] = b0 + (size_t)t * IK_D;
    if (nblk > 1) ptrs[1] = b1 + (size_t)t * IK_D;
    if (nblk > 2) ptrs[2] = b2 + (size_t)t * IK_D;
    if (nblk > 3) ptrs[3] = b3 + (size_t)t * IK_D;
    ptrs[nblk] = cur + (size_t)t * IK_D;
    int ns = nblk + 1;

    __shared__ float s_inv[6];
    __shared__ float s_w[4][6];

    for (int s = 0; s < ns; s++) {
        float ss = 0.0f;
        const float* p = ptrs[s];
        for (int i = tid; i < IK_D; i += 256) {
            float v = p[i];
            ss = fmaf(v, v, ss);
        }
        float tot = block_reduce_sum_256(ss);
        if (tid == 0) s_inv[s] = rsqrtf(tot / (float)IK_D + IK_RMS_EPS);
        __syncthreads();
    }

    float inv_sqrt_d = 1.0f / 48.0f;
    for (int q = 0; q < nq; q++) {
        const float* wq = query + (size_t)q * IK_D;
        for (int s = 0; s < ns; s++) {
            const float* p = ptrs[s];
            float d = 0.0f;
            for (int i = tid; i < IK_D; i += 256) d = fmaf(p[i], wq[i], d);
            float tot = block_reduce_sum_256(d);
            if (tid == 0) s_w[q][s] = tot * s_inv[s] * inv_sqrt_d;
            __syncthreads();
        }
        if (tid == 0) {
            float mx = -1e30f;
            for (int s = 0; s < ns; s++) if (s_w[q][s] > mx) mx = s_w[q][s];
            float sum = 0.0f;
            for (int s = 0; s < ns; s++) { s_w[q][s] = expf(s_w[q][s] - mx); sum += s_w[q][s]; }
            float inv = 1.0f / sum;
            for (int s = 0; s < ns; s++) s_w[q][s] *= inv;
        }
        __syncthreads();
        float* dst = out + ((size_t)t * nq + q) * IK_D;
        for (int i = tid; i < IK_D; i += 256) {
            float acc = 0.0f;
            for (int s = 0; s < ns; s++) acc = fmaf(s_w[q][s] * s_inv[s], ptrs[s][i], acc);
            dst[i] = acc;
        }
    }
}

extern "C" __global__ void k_split3(const float* __restrict__ src, float* __restrict__ a,
                                    float* __restrict__ b, float* __restrict__ c, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= IK_D || t >= T) return;
    const float* s = src + (size_t)t * 3 * IK_D;
    a[(size_t)t * IK_D + i] = s[i];
    b[(size_t)t * IK_D + i] = s[IK_D + i];
    c[(size_t)t * IK_D + i] = s[2 * IK_D + i];
}

extern "C" __global__ void k_ctrl_concat_norm(const float* __restrict__ cur, const float* __restrict__ msg,
                                              int msg_stride, int T, float* __restrict__ ctrl_in) {
    int t = blockIdx.y;
    int which = blockIdx.x;
    int tid = threadIdx.x;
    const float* src = (which == 0) ? (cur + (size_t)t * IK_D) : (msg + (size_t)t * msg_stride);
    float* dst = ctrl_in + (size_t)t * (2 * IK_D) + which * IK_D;
    float ss = 0.0f;
    for (int i = tid; i < IK_D; i += 256) {
        float v = src[i];
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(block_reduce_sum_256(ss) / (float)IK_D + IK_RMS_EPS);
    for (int i = tid; i < IK_D; i += 256) dst[i] = src[i] * inv;
}

extern "C" __global__ void k_ctrl_apply(const float* __restrict__ w_gain, const float* __restrict__ w_forget,
                                        const float* __restrict__ g, float* __restrict__ cur,
                                        const float* __restrict__ msg, int msg_stride, int T) {
    int rr = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    __shared__ float sg[IK_GRANK];
    if (threadIdx.x < IK_GRANK) sg[threadIdx.x] = g[(size_t)t * IK_GRANK + threadIdx.x];
    __syncthreads();
    if (rr >= IK_D) return;
    const float* wg = w_gain + (size_t)rr * IK_GRANK;
    const float* wf = w_forget + (size_t)rr * IK_GRANK;
    float ag = 0.0f, af = 0.0f;
    #pragma unroll
    for (int k = 0; k < IK_GRANK; k++) {
        float gv = sg[k];
        ag = fmaf(wg[k], gv, ag);
        af = fmaf(wf[k], gv, af);
    }
    float c = cur[(size_t)t * IK_D + rr];
    float m = msg[(size_t)t * msg_stride + rr];
    cur[(size_t)t * IK_D + rr] = (1.0f - tanhf(af)) * c + tanhf(ag) * m;
}

/* the loop-control gates for a prompt chunk (T > 8): a block takes 32 rows and 32 tokens; the rows' gain and forget
   weights (2 x 32 x 64) and the tokens' g (32 x 64) sit in shared memory, so each weight is read once per 32 tokens
   (k_ctrl_apply2 reads it once per token). Thread (row j, token group i) does 4 tokens, k in order (as k_ctrl_apply). */
#define CTA_R 32
#define CTA_T 32
extern "C" __global__ void k_ctrl_apply_t(const float* __restrict__ w_gain, const float* __restrict__ w_forget,
                                          const float* __restrict__ g, float* __restrict__ cur,
                                          const float* __restrict__ msg, int msg_stride, int T) {
    __shared__ float swg[CTA_R][IK_GRANK + 1], swf[CTA_R][IK_GRANK + 1], sgt[CTA_T][IK_GRANK + 1];
    int r0 = blockIdx.x * CTA_R, t0 = blockIdx.y * CTA_T, tid = threadIdx.x;
    for (int i = tid; i < CTA_R * IK_GRANK; i += blockDim.x) {
        int r = i / IK_GRANK, k = i % IK_GRANK;
        swg[r][k] = r0 + r < IK_D ? w_gain[(size_t)(r0 + r) * IK_GRANK + k] : 0.f;
        swf[r][k] = r0 + r < IK_D ? w_forget[(size_t)(r0 + r) * IK_GRANK + k] : 0.f;
    }
    for (int i = tid; i < CTA_T * IK_GRANK; i += blockDim.x) {
        int t = i / IK_GRANK, k = i % IK_GRANK;
        sgt[t][k] = t0 + t < T ? g[(size_t)(t0 + t) * IK_GRANK + k] : 0.f;
    }
    __syncthreads();
    int j = tid & (CTA_R - 1), tg = tid >> 5;            /* 256 threads: 32 rows x 8 groups of 4 tokens */
    int rr = r0 + j;
    float ag[4] = {0.f, 0.f, 0.f, 0.f}, af[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 8
    for (int k = 0; k < IK_GRANK; k++) {
        float wg = swg[j][k], wf = swf[j][k];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float gv = sgt[tg * 4 + i][k];
            ag[i] = fmaf(wg, gv, ag[i]);
            af[i] = fmaf(wf, gv, af[i]);
        }
    }
    if (rr >= IK_D) return;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int t = t0 + tg * 4 + i;
        if (t >= T) break;
        float c = cur[(size_t)t * IK_D + rr];
        float m = msg[(size_t)t * msg_stride + rr];
        cur[(size_t)t * IK_D + rr] = (1.0f - tanhf(af[i])) * c + tanhf(ag[i]) * m;
    }
}

extern "C" __global__ void k_ctrl_apply_pre(const float* __restrict__ gn, const float* __restrict__ fg,
                                            float* __restrict__ cur, const float* __restrict__ msg,
                                            int msg_stride, int T) {
    int rr = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (rr >= IK_D || t >= T) return;
    float c = cur[(size_t)t * IK_D + rr];
    float m = msg[(size_t)t * msg_stride + rr];
    float gnv = gn[(size_t)t * IK_D + rr];
    float fgv = fg[(size_t)t * IK_D + rr];
    cur[(size_t)t * IK_D + rr] = (1.0f - tanhf(fgv)) * c + tanhf(gnv) * m;
}

extern "C" __global__ void k_convolve(float* __restrict__ cur, int C, int T,
                                      const float* __restrict__ weight, const float* __restrict__ dyn,
                                      float* __restrict__ hist_slot, float* __restrict__ trace_slot, int ch_off) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float* h0 = hist_slot + ch_off;
    float* h1 = hist_slot + IK_CHSCONV + ch_off;
    float* h2 = hist_slot + 2 * IK_CHSCONV + ch_off;
    float x0 = h0[c], x1 = h1[c], x2 = h2[c];
    if (trace_slot && T <= 8) {
        trace_slot[0 * IK_CHSCONV + ch_off + c] = x0;
        trace_slot[1 * IK_CHSCONV + ch_off + c] = x1;
        trace_slot[2 * IK_CHSCONV + ch_off + c] = x2;
    }
    const float* w = weight + c * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float sc = dyn ? (1.0f / 3.0f) : rsqrtf(5.0f);
    int n_dyn_heads = dyn ? (C / IK_HD) : 0;
    int h = dyn ? (c / IK_HD) : 0;
    for (int t = 0; t < T; t++) {
        float x3 = cur[(size_t)t * C + c];
        if (trace_slot && T <= 8) {
            trace_slot[(size_t)(3 + t) * IK_CHSCONV + ch_off + c] = x3;
        }
        float o = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        if (dyn) {
            const float* dt = dyn + ((size_t)t * n_dyn_heads + h) * 4;
            o += x3 * dt[0] + x2 * dt[1] + x1 * dt[2] + x0 * dt[3];
        }
        cur[(size_t)t * C + c] = (x3 + o) * sc;
        x0 = x1; x1 = x2; x2 = x3;
    }
    h0[c] = x0; h1[c] = x1; h2[c] = x2;
}

/* prompt chunks (T > 8): k_convolve walks all T tokens of a channel in one thread (8-18 blocks: latency-bound). Here
   the tokens go in tiles of CONV_TT: k_conv_halo saves each tile's three preceding inputs (from cur or the history)
   before any output is written, then k_conv_tiles runs one thread per (channel, tile), the same arithmetic in the
   same order as k_convolve, and the last tile's thread stores the history. */
#define CONV_TT 16
extern "C" __global__ void k_conv_halo(const float* __restrict__ cur, int C, int T, const float* __restrict__ hist_slot,
                                       int ch_off, float* __restrict__ halo) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
    if (c >= C) return;
    int t0 = j * CONV_TT;
    for (int k = 0; k < 3; k++) {
        int t = t0 - 3 + k;
        float v = t >= 0 ? cur[(size_t)t * C + c] : hist_slot[(size_t)(3 + t) * IK_CHSCONV + ch_off + c];
        halo[((size_t)j * 3 + k) * C + c] = v;
    }
}
extern "C" __global__ void k_conv_tiles(float* __restrict__ cur, int C, int T,
                                        const float* __restrict__ weight, const float* __restrict__ dyn,
                                        float* __restrict__ hist_slot, int ch_off, const float* __restrict__ halo) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
    if (c >= C) return;
    float x0 = halo[((size_t)j * 3 + 0) * C + c], x1 = halo[((size_t)j * 3 + 1) * C + c], x2 = halo[((size_t)j * 3 + 2) * C + c];
    const float* w = weight + c * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float sc = dyn ? (1.0f / 3.0f) : rsqrtf(5.0f);
    int n_dyn_heads = dyn ? (C / IK_HD) : 0;
    int h = dyn ? (c / IK_HD) : 0;
    int t1 = (j + 1) * CONV_TT < T ? (j + 1) * CONV_TT : T;
    for (int t = j * CONV_TT; t < t1; t++) {
        float x3 = cur[(size_t)t * C + c];
        float o = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        if (dyn) {
            const float* dt = dyn + ((size_t)t * n_dyn_heads + h) * 4;
            o += x3 * dt[0] + x2 * dt[1] + x1 * dt[2] + x0 * dt[3];
        }
        cur[(size_t)t * C + c] = (x3 + o) * sc;
        x0 = x1; x1 = x2; x2 = x3;
    }
    if (t1 == T) {
        hist_slot[ch_off + c] = x0;
        hist_slot[IK_CHSCONV + ch_off + c] = x1;
        hist_slot[2 * IK_CHSCONV + ch_off + c] = x2;
    }
}

extern "C" __global__ void k_rollback_conv(float* __restrict__ hist_slot, const float* __restrict__ trace_slot, int k_acc) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= IK_CHSCONV) return;
    hist_slot[0 * IK_CHSCONV + c] = trace_slot[(size_t)(k_acc + 0) * IK_CHSCONV + c];
    hist_slot[1 * IK_CHSCONV + c] = trace_slot[(size_t)(k_acc + 1) * IK_CHSCONV + c];
    hist_slot[2 * IK_CHSCONV + c] = trace_slot[(size_t)(k_acc + 2) * IK_CHSCONV + c];
}

extern "C" __global__ void k_clip_vnorm_kvstore(
        float* __restrict__ Q, float* __restrict__ K, float* __restrict__ V, float* __restrict__ R,
        const float* __restrict__ q_clip, const float* __restrict__ rel_clip,
        uint16_t* __restrict__ kv_k, uint16_t* __restrict__ kv_v,
        int kv_cap, int is_swa, const int* __restrict__ pos0p, int T) {
    int pos0 = *pos0p;
    int blk = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    float ratio = (float)(pos0 + t + 1) / IK_LOG_FLOOR;
    float tau = is_swa ? 1.0f : (1.0f + IK_LOG_ALPHA * logf(ratio > 1.0f ? ratio : 1.0f));
    int slot = is_swa ? ((pos0 + t) % kv_cap) : (pos0 + t);

    if (blk < 24) {
        int h = blk;
        float* p = Q + ((size_t)t * IK_NH + h) * IK_HD;
        float v = p[tid] * q_clip[(size_t)h * IK_HD + tid];
        float ss = v * v;
        ss = warp_sum(ss);
        __shared__ float sm[4];
        if ((tid & 31) == 0) sm[tid >> 5] = ss;
        __syncthreads();
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        float fac = IK_QK_CLIP / (sqrtf(tot) + 1e-6f);
        if (fac > 1.0f) fac = 1.0f;
        p[tid] = v * fac * tau;
    } else if (blk < 32) {
        int h = blk - 24;
        float* p = K + ((size_t)t * IK_NKV + h) * IK_HD;
        float v = p[tid];
        float ss = warp_sum(v * v);
        __shared__ float sm[4];
        if ((tid & 31) == 0) sm[tid >> 5] = ss;
        __syncthreads();
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        float fac = IK_QK_CLIP / (sqrtf(tot) + 1e-6f);
        if (fac > 1.0f) fac = 1.0f;
        float outv = v * fac;
        p[tid] = outv;
        kv_k[((size_t)slot * IK_NKV + h) * IK_HD + tid] = d_f2h(outv);
    } else if (blk < 40) {
        int h = blk - 32;
        float* p = V + ((size_t)t * IK_NKV + h) * IK_HD;
        float v = p[tid];
        float ss = warp_sum(v * v);
        __shared__ float sm[4];
        if ((tid & 31) == 0) sm[tid >> 5] = ss;
        __syncthreads();
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        float inv = rsqrtf(tot / (float)IK_HD + IK_RMS_EPS);
        float outv = v * inv;
        p[tid] = outv;
        kv_v[((size_t)slot * IK_NKV + h) * IK_HD + tid] = d_f2h(outv);
    } else {
        int h = blk - 40;
        if (tid < IK_NREL) {
            float* p = R + ((size_t)t * IK_NH + h) * IK_NREL;
            float v = p[tid] * rel_clip[(size_t)h * IK_NREL + tid];
            float ss = v * v;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0x0000FFFFu, ss, o);   /* lanes 0-15 only */
            float fac = IK_REL_CLIP / (sqrtf(ss) + 1e-6f);
            if (fac > 1.0f) fac = 1.0f;
            p[tid] = v * fac * tau;
        }
    }
}

template<bool FastExp, bool Cursor = false, bool Prefetch = false, bool Raw = false>
__device__ __forceinline__ void attn_table(
        const float* __restrict__ Q, const float* __restrict__ R,
        const float* __restrict__ sinks, const float* __restrict__ rel_bias,
        const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
        const float* __restrict__ gate,
        int kv_cap, int is_swa, const int* __restrict__ pos0p, int T, float* __restrict__ out, int query_offset = 0) {
    int pos0 = *pos0p + query_offset;
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int pq = pos0 + t;
    int k_start = is_swa ? (pq + 1 > IK_SWA ? pq - IK_SWA + 1 : 0) : 0;
    int max_dist = pq - k_start;
    int max_tbl = max_dist < IK_RELEXT ? max_dist : (IK_RELEXT - 1);

    __shared__ float s_table[IK_RELEXT + 1];
    __shared__ __align__(16) float s_R[IK_NREL];   /* 16-aligned: its 128-bit loads never touch s_table[IK_RELEXT] */
    __shared__ float s_mw[4], s_sw[4], s_acc[4][IK_HD];

    float sink = sinks[(size_t)t * IK_NH + h];
    if (tid < IK_NREL) s_R[tid] = R[((size_t)t * IK_NH + h) * IK_NREL + tid];
    __syncthreads();

    for (int d = tid; d <= max_tbl; d += 128) {
        const float* rb = rel_bias + (size_t)d * IK_NREL;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < IK_NREL; k++) s = fmaf(rb[k], s_R[k], s);
        s_table[d] = s - sink;
    }
    if (tid == 0) s_table[IK_RELEXT] = -sink;
    __syncthreads();

    int hkv = h / (IK_NH / IK_NKV);
    const float* Qh = Q + ((size_t)t * IK_NH + h) * IK_HD + lane * 4;
    float q0 = Qh[0], q1 = Qh[1], q2 = Qh[2], q3 = Qh[3];
    float inv_s = rsqrtf((float)IK_HD);

    float m = (warp_id == 0) ? 0.0f : -1e30f;
    float sum = (warp_id == 0) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    int cursor = Cursor ? (k_start + warp_id) % kv_cap : 0;
    uint2 prefetched_k, prefetched_v;
    const size_t lane_offset = (size_t)hkv * IK_HD + lane * 4;
    if (Prefetch && k_start + warp_id <= pq) {
        size_t offset = (size_t)cursor * IK_GQADIM + lane_offset;
        prefetched_k = *(const uint2*)(kv_k + offset);
        prefetched_v = *(const uint2*)(kv_v + offset);
    }
    for (int pk = k_start + warp_id; pk <= pq; pk += 4) {
        int slot = Cursor ? cursor : is_swa ? pk % kv_cap : pk;
        if (Cursor) {
            cursor += 4;
            if (cursor >= kv_cap) cursor -= kv_cap;
        }
        uint2 kpack, vpack;
        if (Prefetch) {
            kpack = prefetched_k;
            vpack = prefetched_v;
            if (pk + 4 <= pq) {
                size_t offset = (size_t)cursor * IK_GQADIM + lane_offset;
                prefetched_k = *(const uint2*)(kv_k + offset);
                prefetched_v = *(const uint2*)(kv_v + offset);
            }
        } else {
            size_t offset = (size_t)slot * IK_GQADIM + lane_offset;
            kpack = *(const uint2*)(kv_k + offset);
            vpack = *(const uint2*)(kv_v + offset);
        }
        float k0 = d_h2f((uint16_t)(kpack.x & 0xFFFFu));
        float k1 = d_h2f((uint16_t)(kpack.x >> 16));
        float k2 = d_h2f((uint16_t)(kpack.y & 0xFFFFu));
        float k3 = d_h2f((uint16_t)(kpack.y >> 16));
        float dot = q0*k0 + q1*k1 + q2*k2 + q3*k3;
        dot = warp_sum(dot);
        int dist = pq - pk;
        if (dist > IK_RELEXT) dist = IK_RELEXT;
        float sc = dot * inv_s + s_table[dist];
        float w;
        if (sc > m) {
            float f = FastExp ? __expf(m - sc) : expf(m - sc);
            sum = sum * f + 1.0f;
            m = sc;
            w = 1.0f;
            a0 *= f; a1 *= f; a2 *= f; a3 *= f;
        } else {
            w = FastExp ? __expf(sc - m) : expf(sc - m);
            sum += w;
        }
        float v0 = d_h2f((uint16_t)(vpack.x & 0xFFFFu));
        float v1 = d_h2f((uint16_t)(vpack.x >> 16));
        float v2 = d_h2f((uint16_t)(vpack.y & 0xFFFFu));
        float v3 = d_h2f((uint16_t)(vpack.y >> 16));
        a0 = fmaf(v0, w, a0);
        a1 = fmaf(v1, w, a1);
        a2 = fmaf(v2, w, a2);
        a3 = fmaf(v3, w, a3);
    }

    if (lane == 0) { s_mw[warp_id] = m; s_sw[warp_id] = sum; }
    s_acc[warp_id][lane * 4 + 0] = a0;
    s_acc[warp_id][lane * 4 + 1] = a1;
    s_acc[warp_id][lane * 4 + 2] = a2;
    s_acc[warp_id][lane * 4 + 3] = a3;
    __syncthreads();

    float M_all = s_mw[0];
    for (int w = 1; w < 4; w++) if (s_mw[w] > M_all) M_all = s_mw[w];
    float f0 = (s_sw[0] > 0.f) ? expf(s_mw[0] - M_all) : 0.f;
    float f1 = (s_sw[1] > 0.f) ? expf(s_mw[1] - M_all) : 0.f;
    float f2 = (s_sw[2] > 0.f) ? expf(s_mw[2] - M_all) : 0.f;
    float f3 = (s_sw[3] > 0.f) ? expf(s_mw[3] - M_all) : 0.f;
    float S_all = s_sw[0]*f0 + s_sw[1]*f1 + s_sw[2]*f2 + s_sw[3]*f3;
    float inv = 1.0f / S_all;
    float val = (s_acc[0][tid]*f0 + s_acc[1][tid]*f1 + s_acc[2][tid]*f2 + s_acc[3][tid]*f3) * inv;
    size_t ooff = ((size_t)t * IK_NH + h) * IK_HD + tid;
    if (Raw) out[ooff] = val;
    else out[ooff] = val * (1.0f / (1.0f + expf(-gate[ooff])));
}

extern "C" __global__ void k_attn_table(
        const float* __restrict__ Q, const float* __restrict__ R,
        const float* __restrict__ sinks, const float* __restrict__ rel_bias,
        const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
        const float* __restrict__ gate,
        int kv_cap, int is_swa, const int* __restrict__ pos0p, int T, float* __restrict__ out) {
    attn_table<false>(Q, R, sinks, rel_bias, kv_k, kv_v, gate, kv_cap, is_swa, pos0p, T, out);
}

extern "C" __global__ void k_attn_swa_prefill_prefetch(
        const float* __restrict__ Q, const float* __restrict__ R,
        const float* __restrict__ sinks, const float* __restrict__ rel_bias,
        const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
        const float* __restrict__ gate,
        int kv_cap, int is_swa, const int* __restrict__ pos0p, int T, float* __restrict__ out) {
    attn_table<false, true, true>(Q, R, sinks, rel_bias, kv_k, kv_v, gate, kv_cap, is_swa, pos0p, T, out);
}

extern "C" __global__ void k_attn_swa_prefill_peer(
        const float* Q, const float* R, const float* sinks, const float* rel_bias,
        const uint16_t* kv_k, const uint16_t* kv_v, int kv_cap, const int* pos0p,
        int T, float* out, int query_offset) {
    attn_table<false, true, true, true>(Q, R, sinks, rel_bias, kv_k, kv_v,
                                      NULL, kv_cap, 1, pos0p, T, out, query_offset);
}

extern "C" __global__ void k_attn_swa_prefill_gate(float* out, const float* gate, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

extern "C" __global__ void k_attn_table_fast_exp(
        const float* __restrict__ Q, const float* __restrict__ R,
        const float* __restrict__ sinks, const float* __restrict__ rel_bias,
        const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
        const float* __restrict__ gate,
        int kv_cap, int is_swa, const int* __restrict__ pos0p, int T, float* __restrict__ out) {
    attn_table<true>(Q, R, sinks, rel_bias, kv_k, kv_v, gate, kv_cap, is_swa, pos0p, T, out);
}

/* Share decoded K/V across a group of query warps on Kepler. Each warp owns
   its online softmax and all 128 output dimensions for one query. */
extern "C" __global__ void k_attn_table_kepler_tile(
        const float* Q, const float* R, const float* sinks, const float* rel_bias,
        const uint16_t* kv_k, const uint16_t* kv_v, const float* gate,
        int kv_cap, int is_swa, const int* pos0p, int T, float* out) {
    const int Warps = 8, Keys = 16;
    __shared__ float keys[Keys][4][32];
    __shared__ float values[Keys][4][32];

    int head = blockIdx.x;
    int kv_head = head / (IK_NH / IK_NKV);
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int first = blockIdx.y * Warps;
    int query = first + warp;
    int pos0 = *pos0p;
    int position = pos0 + query;
    int stop = pos0 + min(T, first + Warps);
    size_t qh = (size_t)query * IK_NH + head;
    float q[4] = {};
    float sink = 0.0f;
    if (query < T) {
        const float* q_ptr = Q + qh * IK_HD + lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) q[j] = q_ptr[j];
        sink = sinks[qh];
    }
    float maximum = 0.0f, sum = 1.0f;
    float accumulator[4] = {};
    float scale = rsqrtf((float)IK_HD);

    for (int tile = 0; tile < stop; tile += Keys) {
        int count = min(Keys, stop - tile);
        for (int i = tid; i < count * 32; i += Warps * 32) {
            int row = i >> 5, col = i & 31;
            size_t off = ((size_t)(tile + row) * IK_NKV + kv_head) * IK_HD + col * 4;
            uint2 k = *(const uint2*)(kv_k + off);
            uint2 v = *(const uint2*)(kv_v + off);
            keys[row][0][col] = d_h2f((uint16_t)k.x);
            keys[row][1][col] = d_h2f((uint16_t)(k.x >> 16));
            keys[row][2][col] = d_h2f((uint16_t)k.y);
            keys[row][3][col] = d_h2f((uint16_t)(k.y >> 16));
            values[row][0][col] = d_h2f((uint16_t)v.x);
            values[row][1][col] = d_h2f((uint16_t)(v.x >> 16));
            values[row][2][col] = d_h2f((uint16_t)v.y);
            values[row][3][col] = d_h2f((uint16_t)(v.y >> 16));
        }
        __syncthreads();

        if (query < T) {
            int available = min(count, position - tile + 1);
            for (int i = 0; i < available; ++i) {
                float dot = q[0]*keys[i][0][lane] + q[1]*keys[i][1][lane]
                          + q[2]*keys[i][2][lane] + q[3]*keys[i][3][lane];
                dot = warp_sum(dot);
                int distance = position - (tile + i);
                float bias = 0.0f;
                if (distance < IK_RELEXT) {
                    if (lane == 0) {
                        const float* row = rel_bias + (size_t)distance * IK_NREL;
                        const float* query_rel = R + qh * IK_NREL;
                        #pragma unroll
                        for (int j = 0; j < IK_NREL; ++j) bias = fmaf(row[j], query_rel[j], bias);
                    }
                    bias = __shfl_sync(0xffffffffu, bias, 0);
                }
                float score = dot * scale + (bias - sink);
                float weight;
                if (score > maximum) {
                    float f = __expf(maximum - score);
                    sum = sum * f + 1.0f;
                    maximum = score;
                    weight = 1.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) accumulator[j] *= f;
                } else {
                    weight = __expf(score - maximum);
                    sum += weight;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    accumulator[j] = fmaf(values[i][j][lane], weight, accumulator[j]);
            }
        }
        __syncthreads();
    }
    if (query < T) {
        size_t off = qh * IK_HD + lane * 4;
        float inv = 1.0f / sum;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            out[off + j] = (accumulator[j] * inv) * (1.0f / (1.0f + expf(-gate[off + j])));
    }
}

extern "C" __global__ void k_attn_blas_q(const float* Q, int T, float* packed) {
    int hkv = blockIdx.z, row = blockIdx.y;
    int t = row / 3, head = hkv * 3 + row % 3;
    int col = threadIdx.x;
    packed[((size_t)hkv * T * 3 + row) * IK_HD + col] = Q[((size_t)t * IK_NH + head) * IK_HD + col];
}

extern "C" __global__ void k_attn_blas_kv(
        const uint16_t* K, const uint16_t* V, int first, int count, int ring, float* k, float* v) {
    int hkv = blockIdx.z, row = blockIdx.y;
    int col = threadIdx.x;
    int pos = first + row;
    int slot = ring ? pos % ring : pos;
    size_t src = ((size_t)slot * IK_NKV + hkv) * IK_HD + col;
    size_t dst = ((size_t)hkv * count + row) * IK_HD + col;
    k[dst] = d_h2f(K[src]);
    v[dst] = d_h2f(V[src]);
}

template<bool KeepScores>
static __device__ __forceinline__ void attn_blas_softmax(
        float* scores, const float* R, const float* sinks, const float* rel_bias,
        int T, int qfirst, int rows, int pos0, int first, int count, int init, int include_sink, int window,
        float* maxima, float* mass, float* previous, const float* packed_bias) {
    int hkv = blockIdx.z, row = blockIdx.y;
    int t = qfirst + row / 3, head = hkv * 3 + row % 3;
    int i = hkv * T * 3 + qfirst * 3 + row;
    int tid = threadIdx.x;
    int position = pos0 + t;
    int warp = tid >> 5, lane = tid & 31;
    size_t qh = (size_t)t * IK_NH + head;
    float* data = scores + ((size_t)hkv * rows + row) * count;
    float sink = sinks[qh], scale = rsqrtf((float)IK_HD), thread_max = -1e30f;
    __shared__ float reduce[16], next_max, retain;
    float local_scores[KeepScores ? IK_ATTN_BLAS_KEYS / 512 : 1];
    const int items = KeepScores ? IK_ATTN_BLAS_KEYS / 512 : (count + 511) / 512;
    #pragma unroll
    for (int item = 0; item < items; ++item) {
        int k = tid + 512 * item;
        if (k >= count) continue;
        int distance = position - (first + k);
        float score = -1e30f;
        if (distance >= 0 && (!window || distance < window)) {
            float bias = 0.0f;
            if (distance < IK_RELEXT) {
                if (packed_bias) {
                    bias = packed_bias[qh * IK_RELEXT + distance];
                } else {
                    const float* query_rel = R + qh * IK_NREL;
                    const float* key_rel = rel_bias + (size_t)distance * IK_NREL;
                    #pragma unroll
                    for (int j = 0; j < IK_NREL; ++j) bias = fmaf(query_rel[j], key_rel[j], bias);
                }
            }
            score = data[k] * scale + (bias - sink);
        }
        if (KeepScores)
            local_scores[item] = score;
        else
            data[k] = score;
        thread_max = fmaxf(thread_max, score);
    }
    for (int delta = 16; delta; delta >>= 1)
        thread_max = fmaxf(thread_max, __shfl_xor_sync(0xffffffffu, thread_max, delta));
    if (lane == 0) reduce[warp] = thread_max;
    __syncthreads();
    if (tid == 0) {
        float old = init ? (include_sink ? 0.0f : -1e30f) : maxima[i];
        float bound = old;
        #pragma unroll
        for (int j = 0; j < 16; ++j) bound = fmaxf(bound, reduce[j]);
        next_max = bound;
        retain = expf(old - bound);
        previous[i] = retain;
        maxima[i] = bound;
    }
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int item = 0; item < items; ++item) {
        int k = tid + 512 * item;
        if (k >= count) continue;
        int distance = position - (first + k);
        const float score = KeepScores ? local_scores[item] : data[k];
        float w = distance >= 0 && (!window || distance < window) ? __expf(score - next_max) : 0.0f;
        data[k] = w;
        sum += w;
    }
    sum = warp_sum(sum);
    if (lane == 0) reduce[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float total = (init ? (include_sink ? 1.0f : 0.0f) : mass[i]) * retain;
        #pragma unroll
        for (int j = 0; j < 16; ++j) total += reduce[j];
        mass[i] = total;
    }
}

extern "C" __global__ void k_attn_blas_softmax(
        float* scores, const float* R, const float* sinks, const float* rel_bias,
        int T, int qfirst, int rows, int pos0, int first, int count, int init, int include_sink, int window,
        float* maxima, float* mass, float* previous, const float* packed_bias) {
    attn_blas_softmax<false>(scores, R, sinks, rel_bias, T, qfirst, rows, pos0, first, count, init, include_sink,
                             window, maxima, mass, previous, packed_bias);
}

extern "C" __global__ void k_attn_blas_softmax_local(
        float* scores, const float* R, const float* sinks, const float* rel_bias,
        int T, int qfirst, int rows, int pos0, int first, int count, int init, int include_sink, int window,
        float* maxima, float* mass, float* previous, const float* packed_bias) {
    attn_blas_softmax<true>(scores, R, sinks, rel_bias, T, qfirst, rows, pos0, first, count, init, include_sink,
                            window, maxima, mass, previous, packed_bias);
}

extern "C" __global__ void k_attn_blas_rescale(float* out, const float* previous, int T, int qfirst) {
    int row = blockIdx.y * T * 3 + qfirst * 3 + blockIdx.x, col = threadIdx.x;
    out[(size_t)row * IK_HD + col] *= previous[row];
}

extern "C" __global__ void k_attn_blas_finish(
        const float* result, const float* mass, const float* gate, int T, float* out) {
    int hkv = blockIdx.z, row = blockIdx.y, col = threadIdx.x;
    int t = row / 3, head = hkv * 3 + row % 3;
    size_t dst = ((size_t)t * IK_NH + head) * IK_HD + col;
    int group_row = hkv * T * 3 + row;
    float v = result[(size_t)group_row * IK_HD + col] / mass[group_row];
    out[dst] = v * (1.0f / (1.0f + expf(-gate[dst])));
}

/* Merge the two online reductions before applying the per-channel gate. */
extern "C" __global__ void k_attn_blas_merge(
        const float* left, const float* left_max, const float* left_mass,
        const float* right, const float* right_max, const float* right_mass,
        const float* gate, int T, float* out) {
    int hkv = blockIdx.z, row = blockIdx.y, col = threadIdx.x;
    int t = row / 3, head = hkv * 3 + row % 3;
    int i = hkv * T * 3 + row;
    size_t at = (size_t)i * IK_HD + col;
    float value;
    if (right_mass[i] > 0.0f) {
        float peak = fmaxf(left_max[i], right_max[i]);
        float a = expf(left_max[i] - peak);
        float b = expf(right_max[i] - peak);
        value = (left[at] * a + right[at] * b) / (left_mass[i] * a + right_mass[i] * b);
    } else {
        value = left[at] / left_mass[i];
    }
    size_t dst = ((size_t)t * IK_NH + head) * IK_HD + col;
    out[dst] = value * (1.0f / (1.0f + expf(-gate[dst])));
}

/* decode / verify on the global (full-context) layers: k_attn_table gives a (head, token) one block that walks every key,
   24 blocks at T = 1, so at 11K context one step's attention is latency-bound. Here the keys go in ATT_NSPLIT ranges, one
   block per (head, token, range) with k_attn_table's per-key arithmetic (the sink joins range 0), and k_attn_combine
   merges the ranges' (max, sum, accumulator) and applies the gate. The position comes from the device (graph-safe). */
#define ATT_NSPLIT 32
template<int Ranges, bool Fast, bool Lookahead>
__device__ __forceinline__ void attn_split(
        const float* __restrict__ Q, const float* __restrict__ R,
        const float* __restrict__ sinks, const float* __restrict__ rel_bias,
        const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
        int kv_cap, int is_swa, const int* __restrict__ pos0p, int T, float* __restrict__ part, int range_begin) {
    int h = blockIdx.x, t = blockIdx.y, sp = blockIdx.z + range_begin;
    int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    int pq = *pos0p + t;
    int k_start = is_swa ? (pq + 1 > IK_SWA ? pq - IK_SWA + 1 : 0) : 0;   /* (as k_attn_table) */
    int nk = pq - k_start + 1;
    int per = (nk + Ranges - 1) / Ranges;
    int kb = k_start + sp * per, ke = kb + per - 1;
    if (ke > pq) ke = pq;
    float* P = part + (((size_t)t * IK_NH + h) * Ranges + sp) * (IK_HD + 2);
    __shared__ float s_table[IK_RELEXT + 1];
    __shared__ __align__(16) float s_R[IK_NREL];
    __shared__ float s_mw[4], s_sw[4], s_acc[4][IK_HD];
    float sink = sinks[(size_t)t * IK_NH + h];
    if (tid < IK_NREL) s_R[tid] = R[((size_t)t * IK_NH + h) * IK_NREL + tid];
    __syncthreads();
    /* the table rows this range uses: distances pq - ke .. pq - kb (capped below IK_RELEXT) */
    int dlo = pq - ke, dhi = pq - kb;
    if (dhi > IK_RELEXT - 1) dhi = IK_RELEXT - 1;
    for (int d = dlo + tid; d <= dhi; d += 128) {
        const float* rb = rel_bias + (size_t)d * IK_NREL;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < IK_NREL; k++) s = fmaf(rb[k], s_R[k], s);
        s_table[d] = s - sink;
    }
    if (tid == 0) s_table[IK_RELEXT] = -sink;
    __syncthreads();
    int hkv = h / (IK_NH / IK_NKV);
    const float* Qh = Q + ((size_t)t * IK_NH + h) * IK_HD + lane * 4;
    float q0 = Qh[0], q1 = Qh[1], q2 = Qh[2], q3 = Qh[3];
    float inv_s = rsqrtf((float)IK_HD);
    float m = (warp_id == 0 && sp == 0) ? 0.0f : -1e30f;
    float sum = (warp_id == 0 && sp == 0) ? 1.0f : 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint2 next_k, next_v;
    if (Lookahead && kb + warp_id <= ke) {
        size_t first = ((size_t)(kb + warp_id) * IK_NKV + hkv) * IK_HD + lane * 4;
        next_k = *(const uint2*)(kv_k + first);
        next_v = *(const uint2*)(kv_v + first);
    }
    for (int pk = kb + warp_id; pk <= ke; pk += 4) {
        uint2 kpack, vpack;
        if (Lookahead) {
            kpack = next_k;
            vpack = next_v;
            /* Issue the next full-context loads before updating this key's softmax. */
            if (pk + 4 <= ke) {
                size_t ahead = ((size_t)(pk + 4) * IK_NKV + hkv) * IK_HD + lane * 4;
                next_k = *(const uint2*)(kv_k + ahead);
                next_v = *(const uint2*)(kv_v + ahead);
            }
        } else {
            int slot = is_swa ? (pk % kv_cap) : pk;
            size_t koff = ((size_t)slot * IK_NKV + hkv) * IK_HD + lane * 4;
            kpack = *(const uint2*)(kv_k + koff);
            vpack = *(const uint2*)(kv_v + koff);
        }
        float k0 = d_h2f((uint16_t)(kpack.x & 0xFFFFu));
        float k1 = d_h2f((uint16_t)(kpack.x >> 16));
        float k2 = d_h2f((uint16_t)(kpack.y & 0xFFFFu));
        float k3 = d_h2f((uint16_t)(kpack.y >> 16));
        float dot = q0*k0 + q1*k1 + q2*k2 + q3*k3;
        dot = warp_sum(dot);
        int dist = pq - pk;
        if (dist > IK_RELEXT) dist = IK_RELEXT;
        float sc = dot * inv_s + s_table[dist];
        float w;
        if (sc > m) {
            float f = (Fast ? __expf(m - sc) : expf(m - sc));
            sum = sum * f + 1.0f;
            m = sc;
            w = 1.0f;
            a0 *= f; a1 *= f; a2 *= f; a3 *= f;
        } else {
            w = (Fast ? __expf(sc - m) : expf(sc - m));
            sum += w;
        }
        float v0 = d_h2f((uint16_t)(vpack.x & 0xFFFFu));
        float v1 = d_h2f((uint16_t)(vpack.x >> 16));
        float v2 = d_h2f((uint16_t)(vpack.y & 0xFFFFu));
        float v3 = d_h2f((uint16_t)(vpack.y >> 16));
        a0 = fmaf(v0, w, a0); a1 = fmaf(v1, w, a1); a2 = fmaf(v2, w, a2); a3 = fmaf(v3, w, a3);
    }
    if (lane == 0) { s_mw[warp_id] = m; s_sw[warp_id] = sum; }
    s_acc[warp_id][lane * 4 + 0] = a0;
    s_acc[warp_id][lane * 4 + 1] = a1;
    s_acc[warp_id][lane * 4 + 2] = a2;
    s_acc[warp_id][lane * 4 + 3] = a3;
    __syncthreads();
    float M_all = s_mw[0];
    for (int w = 1; w < 4; w++) if (s_mw[w] > M_all) M_all = s_mw[w];
    float f0 = (s_sw[0] > 0.f) ? expf(s_mw[0] - M_all) : 0.f;
    float f1 = (s_sw[1] > 0.f) ? expf(s_mw[1] - M_all) : 0.f;
    float f2 = (s_sw[2] > 0.f) ? expf(s_mw[2] - M_all) : 0.f;
    float f3 = (s_sw[3] > 0.f) ? expf(s_mw[3] - M_all) : 0.f;
    P[tid] = s_acc[0][tid]*f0 + s_acc[1][tid]*f1 + s_acc[2][tid]*f2 + s_acc[3][tid]*f3;
    if (tid == 0) { P[IK_HD] = M_all; P[IK_HD + 1] = s_sw[0]*f0 + s_sw[1]*f1 + s_sw[2]*f2 + s_sw[3]*f3; }
}

template<int Ranges>
__device__ __forceinline__ void attn_combine(const float* __restrict__ part, const float* __restrict__ gate, int T,
                                          float* __restrict__ out) {
    int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* P = part + ((size_t)t * IK_NH + h) * Ranges * (IK_HD + 2);
    float M = -1e30f;
    for (int s = 0; s < Ranges; s++) {
        const float* Ps = P + (size_t)s * (IK_HD + 2);
        if (Ps[IK_HD + 1] > 0.f && Ps[IK_HD] > M) M = Ps[IK_HD];
    }
    float S = 0.f, acc = 0.f;
    for (int s = 0; s < Ranges; s++) {
        const float* Ps = P + (size_t)s * (IK_HD + 2);
        if (Ps[IK_HD + 1] > 0.f) {
            float f = expf(Ps[IK_HD] - M);
            S += Ps[IK_HD + 1] * f;
            acc += Ps[tid] * f;
        }
    }
    size_t ooff = ((size_t)t * IK_NH + h) * IK_HD + tid;
    out[ooff] = (acc / S) * (1.0f / (1.0f + expf(-gate[ooff])));
}

extern "C" __global__ void k_attn_split(
        const float* __restrict__ Q, const float* __restrict__ R,
        const float* __restrict__ sinks, const float* __restrict__ rel_bias,
        const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
        int kv_cap, int is_swa, const int* __restrict__ pos0p, int T, float* __restrict__ part) {
    attn_split<ATT_NSPLIT, false, false>(Q, R, sinks, rel_bias, kv_k, kv_v, kv_cap, is_swa, pos0p, T, part, 0);
}

extern "C" __global__ void k_attn_split_fast4(
        const float* __restrict__ Q, const float* __restrict__ R,
        const float* __restrict__ sinks, const float* __restrict__ rel_bias,
        const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
        int kv_cap, int is_swa, const int* __restrict__ pos0p, int T, float* __restrict__ part) {
    attn_split<4, true, false>(Q, R, sinks, rel_bias, kv_k, kv_v, kv_cap, is_swa, pos0p, T, part, 0);
}

extern "C" __global__ void k_attn_split_fast8(
        const float* __restrict__ Q, const float* __restrict__ R,
        const float* __restrict__ sinks, const float* __restrict__ rel_bias,
        const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
        int kv_cap, int is_swa, const int* __restrict__ pos0p, int T, float* __restrict__ part) {
    attn_split<8, true, false>(Q, R, sinks, rel_bias, kv_k, kv_v, kv_cap, is_swa, pos0p, T, part, 0);
}

extern "C" __global__ void k_attn_split_fast16(
        const float* __restrict__ Q, const float* __restrict__ R,
        const float* __restrict__ sinks, const float* __restrict__ rel_bias,
        const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
        int kv_cap, int is_swa, const int* __restrict__ pos0p, int T, float* __restrict__ part) {
    attn_split<16, true, false>(Q, R, sinks, rel_bias, kv_k, kv_v, kv_cap, is_swa, pos0p, T, part, 0);
}

extern "C" __global__ void k_attn_split_fast32(
        const float* __restrict__ Q, const float* __restrict__ R,
        const float* __restrict__ sinks, const float* __restrict__ rel_bias,
        const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
        int kv_cap, int is_swa, const int* __restrict__ pos0p, int T, float* __restrict__ part) {
    attn_split<32, true, false>(Q, R, sinks, rel_bias, kv_k, kv_v, kv_cap, is_swa, pos0p, T, part, 0);
}

extern "C" __global__ void k_attn_split_fast64(
        const float* __restrict__ Q, const float* __restrict__ R,
        const float* __restrict__ sinks, const float* __restrict__ rel_bias,
        const uint16_t* __restrict__ kv_k, const uint16_t* __restrict__ kv_v,
        int kv_cap, int is_swa, const int* __restrict__ pos0p, int T, float* __restrict__ part) {
    attn_split<64, true, false>(Q, R, sinks, rel_bias, kv_k, kv_v, kv_cap, is_swa, pos0p, T, part, 0);
}

extern "C" __global__ void k_attn_split_fast64_lookahead(
        const float* Q, const float* R, const float* sinks, const float* rel_bias,
        const uint16_t* kv_k, const uint16_t* kv_v, int kv_cap, int is_swa,
        const int* pos0p, int T, float* part) {
    attn_split<64, true, true>(Q, R, sinks, rel_bias, kv_k, kv_v, kv_cap, is_swa, pos0p, T, part, 0);
}

extern "C" __global__ void k_attn_split_decode_span(
        const float* Q, const float* R, const float* sinks, const float* rel_bias,
        const uint16_t* kv_k, const uint16_t* kv_v, int kv_cap, int is_swa,
        const int* pos0p, int T, float* part, int begin) {
    attn_split<64, true, false>(Q, R, sinks, rel_bias, kv_k, kv_v, kv_cap, is_swa, pos0p, T, part, begin);
}

extern "C" __global__ void k_attn_split_decode_span_lookahead(
        const float* Q, const float* R, const float* sinks, const float* rel_bias,
        const uint16_t* kv_k, const uint16_t* kv_v, int kv_cap, int is_swa,
        const int* pos0p, int T, float* part, int begin) {
    attn_split<64, true, true>(Q, R, sinks, rel_bias, kv_k, kv_v, kv_cap, is_swa, pos0p, T, part, begin);
}

/* Store two scaled signed-byte vectors per KV head. Only rows before
   the relative-bias window use this representation during decode. */
extern "C" __global__ void k_pack_old_kv_int8(
        const uint16_t* k, const uint16_t* v, uint8_t* out, float* scale_plane,
        int head_stride) {
    int token = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    size_t input_row = (size_t)token * IK_NKV + head;
    size_t row = head_stride ? (size_t)head * head_stride + token : input_row;
    const uint16_t* input[2] = {k, v};
    uint8_t* packed = out + row * (scale_plane ? 2 * IK_HD : IK_INT8_KV_ROW);
    float* scales = scale_plane ? scale_plane + 2 * row : (float*)(packed + 2 * IK_HD);
    #pragma unroll
    for (int kind = 0; kind < 2; ++kind) {
        const uint16_t* src = input[kind] + input_row * IK_HD + lane * 4;
        float x[4] = {d_h2f(src[0]), d_h2f(src[1]), d_h2f(src[2]), d_h2f(src[3])};
        float peak = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
        #pragma unroll
        for (int bit = 16; bit > 0; bit >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, bit));
        float inverse = peak > 0.0f ? 127.0f / peak : 0.0f;
        uint32_t word = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            word |= (uint32_t)(uint8_t)__float2int_rn(x[i] * inverse) << (8 * i);
        ((uint32_t*)(packed + kind * IK_HD))[lane] = word;
        if (lane == 0) scales[kind] = peak / 127.0f;
    }
}

template<bool Aligned, bool HeadMajor = false>
__device__ __forceinline__ void attn_decode_span_int8(
        const float* __restrict__ q, const float* __restrict__ sinks,
        const uint8_t* __restrict__ kv, const int* __restrict__ position,
        float* __restrict__ part, int first, int stored_begin,
        const float* __restrict__ scale_plane, int head_stride = 0) {
    const int ranges = 64, warps = 4;
    int head = blockIdx.x, range = blockIdx.z + first;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int span = (*position + ranges) / ranges;
    int begin = range * span - stored_begin, end = begin + span;
    int hkv = head / (IK_NH / IK_NKV);
    const float* query = q + head * IK_HD + lane * 4;
    float q0 = query[0], q1 = query[1], q2 = query[2], q3 = query[3];
    float inv = rsqrtf((float)IK_HD), sink = sinks[head];
    float peak = (warp == 0 && range == 0) ? 0.f : -1e30f;
    float mass = (warp == 0 && range == 0) ? 1.f : 0.f;
    float a = 0.f, b = 0.f, c = 0.f, d = 0.f;
    __shared__ float peaks[warps], masses[warps], values[warps][IK_HD];
    for (int i = begin + warp; i < end; i += warps) {
        const size_t index = HeadMajor ? (size_t)hkv * head_stride + i : (size_t)i * IK_NKV + hkv;
        const uint8_t* row = kv + index * (Aligned ? 2 * IK_HD : IK_INT8_KV_ROW);
        uint32_t keys = ((const uint32_t*)row)[lane];
        uint32_t vals = ((const uint32_t*)(row + IK_HD))[lane];
        const float* scale = Aligned ? scale_plane + 2 * index : (const float*)(row + 2 * IK_HD);
        float dot = q0*(signed char)keys + q1*(signed char)(keys >> 8)
                  + q2*(signed char)(keys >> 16) + q3*(signed char)(keys >> 24);
        float score = (warp_sum(dot) * scale[0]) * inv + (-sink);
        float weight;
        if (score > peak) {
            float factor = __expf(peak - score);
            mass = mass * factor + 1.f;
            peak = score;
            a *= factor; b *= factor; c *= factor; d *= factor;
            weight = 1.f;
        } else {
            weight = __expf(score - peak);
            mass += weight;
        }
        weight *= scale[1];
        a = fmaf((float)(signed char)(vals >> 0), weight, a);
        b = fmaf((float)(signed char)(vals >> 8), weight, b);
        c = fmaf((float)(signed char)(vals >> 16), weight, c);
        d = fmaf((float)(signed char)(vals >> 24), weight, d);
    }
    if (lane == 0) { peaks[warp] = peak; masses[warp] = mass; }
    values[warp][lane * 4] = a;
    values[warp][lane * 4 + 1] = b;
    values[warp][lane * 4 + 2] = c;
    values[warp][lane * 4 + 3] = d;
    __syncthreads();
    float best = fmaxf(fmaxf(peaks[0],peaks[1]), fmaxf(peaks[2],peaks[3]));
    float f0 = masses[0] > 0.f ? expf(peaks[0]-best) : 0.f;
    float f1 = masses[1] > 0.f ? expf(peaks[1]-best) : 0.f;
    float f2 = masses[2] > 0.f ? expf(peaks[2]-best) : 0.f;
    float f3 = masses[3] > 0.f ? expf(peaks[3]-best) : 0.f;
    float* output = part + ((size_t)head * ranges + range) * (IK_HD + 2);
    output[tid] = values[0][tid]*f0 + values[1][tid]*f1 + values[2][tid]*f2 + values[3][tid]*f3;
    if (tid == 0) {
        output[IK_HD] = best;
        output[IK_HD + 1] = masses[0]*f0 + masses[1]*f1 + masses[2]*f2 + masses[3]*f3;
    }
}

extern "C" __global__ void k_attn_decode_span_int8(
        const float* q, const float* sinks, const uint8_t* kv, const int* position,
        float* part, int first, int stored_begin, const float*) {
    attn_decode_span_int8<false>(q, sinks, kv, position, part, first, stored_begin, NULL);
}

extern "C" __global__ void k_attn_decode_span_int8_aligned(
        const float* q, const float* sinks, const uint8_t* kv, const int* position,
        float* part, int first, int stored_begin, const float* scale_plane) {
    attn_decode_span_int8<true>(q, sinks, kv, position, part, first, stored_begin, scale_plane);
}

extern "C" __global__ void k_attn_decode_span_int8_head_major(
        const float* q, const float* sinks, const uint8_t* kv, const int* position,
        float* part, int first, int stored_begin, const float* scale_plane, int head_stride) {
    attn_decode_span_int8<true, true>(q, sinks, kv, position, part, first, stored_begin,
                                      scale_plane, head_stride);
}

extern "C" __global__ void k_attn_combine(const float* __restrict__ part, const float* __restrict__ gate, int T,
                                          float* __restrict__ out) {
    attn_combine<ATT_NSPLIT>(part, gate, T, out);
}

extern "C" __global__ void k_attn_combine16(const float* __restrict__ part, const float* __restrict__ gate, int T,
                                          float* __restrict__ out) {
    attn_combine<16>(part, gate, T, out);
}

extern "C" __global__ void k_attn_combine4(const float* __restrict__ part, const float* __restrict__ gate, int T,
                                          float* __restrict__ out) {
    attn_combine<4>(part, gate, T, out);
}

extern "C" __global__ void k_attn_combine8(const float* __restrict__ part, const float* __restrict__ gate, int T,
                                          float* __restrict__ out) {
    attn_combine<8>(part, gate, T, out);
}

extern "C" __global__ void k_attn_combine64(const float* __restrict__ part, const float* __restrict__ gate, int T,
                                          float* __restrict__ out) {
    attn_combine<64>(part, gate, T, out);
}

/* Each CTA handles one KV head for a key range. Query heads keep their
   own online softmax while the CTA loads K/V just once. */
template<int Keys, int Ranges>
__device__ __forceinline__ void attn_gqa_split(
        const float* Q, const float* R, const float* sinks, const float* rel_bias,
        const uint16_t* kv_k, const uint16_t* kv_v, const int* pos0p, float* part) {
    const int heads = IK_NH / IK_NKV, shards = 4, threads = heads * shards * 32;
    const int hkv = blockIdx.x, t = blockIdx.y, range = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int local_head = warp / shards, slice = warp % shards;
    const int position = *pos0p + t;
    const int span = (position + Ranges) / Ranges;
    const int start = range * span, end = min(position + 1, start + span);
    const size_t qh = (size_t)t * IK_NH + hkv * heads + local_head;

    __shared__ float keys[Keys][4][32], values[Keys][4][32];
    __shared__ float maxima[heads][shards], masses[heads][shards];
    __shared__ float partial[heads][shards][IK_HD];

    float q[4], acc[4] = {};
    #pragma unroll
    for (int j = 0; j < 4; ++j) q[j] = Q[qh * IK_HD + lane * 4 + j];
    float m = slice == 0 && range == 0 ? 0.0f : -1e30f;
    float sum = slice == 0 && range == 0 ? 1.0f : 0.0f;
    float sink = sinks[qh], scale = rsqrtf((float)IK_HD);

    for (int first = start; first < end; first += Keys) {
        int count = min(Keys, end - first);
        for (int i = tid; i < count * 32; i += threads) {
            int row = i >> 5, col = i & 31;
            size_t off = ((size_t)(first + row) * IK_NKV + hkv) * IK_HD + col * 4;
            uint2 k = *(const uint2*)(kv_k + off);
            uint2 v = *(const uint2*)(kv_v + off);
            keys[row][0][col] = d_h2f((uint16_t)k.x);
            keys[row][1][col] = d_h2f((uint16_t)(k.x >> 16));
            keys[row][2][col] = d_h2f((uint16_t)k.y);
            keys[row][3][col] = d_h2f((uint16_t)(k.y >> 16));
            values[row][0][col] = d_h2f((uint16_t)v.x);
            values[row][1][col] = d_h2f((uint16_t)(v.x >> 16));
            values[row][2][col] = d_h2f((uint16_t)v.y);
            values[row][3][col] = d_h2f((uint16_t)(v.y >> 16));
        }
        __syncthreads();
        for (int i = slice; i < count; i += shards) {
            float dot = q[0]*keys[i][0][lane] + q[1]*keys[i][1][lane]
                      + q[2]*keys[i][2][lane] + q[3]*keys[i][3][lane];
            int distance = position - (first + i);
            float bias = 0.0f;
            if (distance < IK_RELEXT) {
                if (lane == 0) {
                    const float* rel = rel_bias + (size_t)distance * IK_NREL;
                    const float* r = R + qh * IK_NREL;
                    #pragma unroll
                    for (int j = 0; j < IK_NREL; ++j) bias = fmaf(rel[j], r[j], bias);
                }
                bias = __shfl_sync(0xffffffffu, bias, 0);
            }
            float score = warp_sum(dot) * scale + (bias - sink);
            float weight;
            if (score > m) {
                float retain = __expf(m - score);
                sum = sum * retain + 1.0f;
                m = score;
                weight = 1.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[j] *= retain;
            } else {
                weight = __expf(score - m);
                sum += weight;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = fmaf(values[i][j][lane], weight, acc[j]);
        }
        __syncthreads();
    }

    if (lane == 0) {
        maxima[local_head][slice] = m;
        masses[local_head][slice] = sum;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) partial[local_head][slice][lane * 4 + j] = acc[j];
    __syncthreads();

    int group_head = tid / IK_HD, dim = tid % IK_HD;
    const float* maxes = maxima[group_head];
    const float* totals = masses[group_head];
    float best = fmaxf(fmaxf(maxes[0], maxes[1]), fmaxf(maxes[2], maxes[3]));
    float f[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = totals[i] > 0.0f ? expf(maxes[i] - best) : 0.0f;
    float* out = part + (((size_t)t * IK_NH + hkv * heads + group_head) * Ranges + range) * (IK_HD + 2);
    out[dim] = partial[group_head][0][dim]*f[0] + partial[group_head][1][dim]*f[1]
             + partial[group_head][2][dim]*f[2] + partial[group_head][3][dim]*f[3];
    if (dim == 0) {
        out[IK_HD] = best;
        out[IK_HD + 1] = totals[0]*f[0] + totals[1]*f[1] + totals[2]*f[2] + totals[3]*f[3];
    }
}

#define IK_ATTN_GQA_KERNEL(name, tile, ranges) \
extern "C" __global__ void name( \
        const float* Q, const float* R, const float* sinks, const float* rel_bias, \
        const uint16_t* kv_k, const uint16_t* kv_v, int kv_cap, int is_swa, \
        const int* pos0p, int T, float* part) { \
    attn_gqa_split<tile, ranges>(Q, R, sinks, rel_bias, kv_k, kv_v, pos0p, part); \
}
IK_ATTN_GQA_KERNEL(k_attn_gqa_split8, 8, 64)
IK_ATTN_GQA_KERNEL(k_attn_gqa_split16, 16, 64)
IK_ATTN_GQA_KERNEL(k_attn_gqa_split8_short, 8, 32)
IK_ATTN_GQA_KERNEL(k_attn_gqa_split16_short, 16, 32)

/* Reduce the peer's prefix on its own GPU. Transfer one FP32 accumulator
   and two softmax statistics per head and query instead of every range. */
extern "C" __global__ void k_attn_reduce_peer(const float* part, int end, float* reduced) {
    size_t row = (size_t)blockIdx.y * IK_NH + blockIdx.x;
    const int lane = threadIdx.x;
    const float* ranges = part + row * 64 * (IK_HD + 2);
    float* out = reduced + row * (IK_HD + 2);
    __shared__ float scales[32];
    __shared__ float peak, mass;
    if (lane == 0) {
        peak = -1e30f;
        for (int s = 0; s < end; ++s) {
            const float* r = ranges + s * (IK_HD + 2);
            if (r[IK_HD + 1] > 0.0f) peak = fmaxf(peak, r[IK_HD]);
        }
        mass = 0.0f;
        for (int s = 0; s < end; ++s) {
            const float* r = ranges + s * (IK_HD + 2);
            scales[s] = r[IK_HD + 1] > 0.0f ? expf(r[IK_HD] - peak) : 0.0f;
            mass += r[IK_HD + 1] * scales[s];
        }
        out[IK_HD] = peak;
        out[IK_HD + 1] = mass;
    }
    __syncthreads();
    float value = 0.0f;
    for (int s = 0; s < end; ++s)
        value += ranges[s * (IK_HD + 2) + lane] * scales[s];
    out[lane] = value;
}

extern "C" __global__ void k_attn_merge_peer(const float* part, const float* reduced,
                                            const float* gate, int first, float* out) {
    size_t row = (size_t)blockIdx.y * IK_NH + blockIdx.x;
    const int lane = threadIdx.x;
    const float* local = part + row * 64 * (IK_HD + 2);
    const float* peer = reduced + row * (IK_HD + 2);
    __shared__ float scales[64], peer_scale, mass;
    if (lane == 0) {
        float peak = peer[IK_HD];
        for (int s = first; s < 64; ++s) {
            const float* r = local + s * (IK_HD + 2);
            if (r[IK_HD + 1] > 0.0f) peak = fmaxf(peak, r[IK_HD]);
        }
        peer_scale = peer[IK_HD + 1] > 0.0f ? expf(peer[IK_HD] - peak) : 0.0f;
        mass = peer[IK_HD + 1] * peer_scale;
        for (int s = first; s < 64; ++s) {
            const float* r = local + s * (IK_HD + 2);
            scales[s] = r[IK_HD + 1] > 0.0f ? expf(r[IK_HD] - peak) : 0.0f;
            mass += r[IK_HD + 1] * scales[s];
        }
    }
    __syncthreads();
    float value = peer[lane] * peer_scale;
    for (int s = first; s < 64; ++s)
        value += local[s * (IK_HD + 2) + lane] * scales[s];
    size_t at = row * IK_HD + lane;
    out[at] = (value / mass) * (1.0f / (1.0f + expf(-gate[at])));
}


extern "C" __global__ void k_residual_add_or_copy(float* __restrict__ cur, const float* __restrict__ a,
                                                  const float* __restrict__ b, int n, int do_add) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n) return;
    cur[i] = do_add ? (a[i] + b[i]) : a[i];
}

extern "C" __global__ void k_route_topk(const float* __restrict__ logits, const float* __restrict__ exp_bias,
                                        int T, int* __restrict__ sel, float* __restrict__ wsel,
                                        float route_mass_budget) {
    int t = blockIdx.x;
    if (t >= T) return;
    int e = threadIdx.x;
    __shared__ float sp[IK_NE], ssc[IK_NE];
    float p = 1.0f / (1.0f + expf(-logits[(size_t)t * IK_NE + e]));
    sp[e] = p;
    ssc[e] = p + exp_bias[e];
    __syncthreads();
    /* the expert's rank among all scores (ties: the lower index first, as a serial scan with a strict > picks):
       every thread at once instead of thread 0 scanning 128 scores 8 times (~11 us per call) */
    __shared__ int s_sel[IK_NU];
    float my = ssc[e];
    int rank = 0;
    for (int i = 0; i < IK_NE; i++) {
        float o = ssc[i];
        rank += (o > my || (o == my && i < e)) ? 1 : 0;
    }
    if (rank < IK_NU) s_sel[rank] = e;
    __syncthreads();
    if (e == 0) {
        float sumw = 0.0f;
        for (int k = 0; k < IK_NU; k++) {
            int bi = s_sel[k];
            sel[t * IK_NU + k] = bi;
            wsel[t * IK_NU + k] = sp[bi];
            sumw += sp[bi];
        }
        float fac = IK_EXP_SCALE / (sumw + 1e-20f);
        for (int k = 0; k < IK_NU; k++) wsel[t * IK_NU + k] *= fac;
        if (route_mass_budget > 0.f) {
            float remaining = route_mass_budget * sumw;
            unsigned int skipped = 0;
            /* Keep the original slot order and weights. Only contributions whose
               combined gate mass is below the budget are eligible for omission. */
            for (int removed = 0; removed < IK_NU / 2; ++removed) {
                float smallest = 2.f;
                int slot = 0;
                for (int s = 0; s < IK_NU; ++s) {
                    float weight = sp[s_sel[s]];
                    if (!(skipped & (1u << s)) && weight < smallest) {
                        smallest = weight;
                        slot = s;
                    }
                }
                if (smallest > remaining) break;
                remaining -= smallest;
                skipped |= 1u << slot;
                sel[t * IK_NU + slot] = -1;
                wsel[t * IK_NU + slot] = 0.f;
            }
        }
    }
}

extern "C" __global__ void k_moe_reduce(const float* __restrict__ slot_outs, const float* __restrict__ wsel,
                                        int T, float* __restrict__ out, const int* __restrict__ selected) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= IK_D || t >= T) return;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < IK_NU; s++) {
        int slot = t * IK_NU + s;
        if (selected && selected[slot] < 0) continue;
        sum = fmaf(wsel[slot], slot_outs[(size_t)slot * IK_D + i], sum);
    }
    out[(size_t)t * IK_D + i] = sum;
}

extern "C" __global__ void k_moe_reduce_shard(
        const float* slot_outs, const int* selected, const float* wsel,
        int T, int shard, float* out) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (col >= IK_D || t >= T) return;
    size_t base = (size_t)t * IK_NU;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < IK_NU; ++s) {
        if ((selected[base + s] & 1) == shard)
            sum = fmaf(wsel[base + s], slot_outs[(base + s) * IK_D + col], sum);
    }
    out[(size_t)t * IK_D + col] = sum;
}

/* Copy peer expert outputs once per selected slot, in original routing order. */
extern "C" __global__ void k_moe_pack_peer(const float* slots, const int* map, float* packed) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int p = blockIdx.y;
    int dst = map[p];
    if (col < IK_D && dst >= 0) packed[(size_t)dst * IK_D + col] = slots[(size_t)p * IK_D + col];
}

extern "C" __global__ void k_moe_reduce_peer(
        const float* local, const float* peer, const int* map, const float* wsel, float* out) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (col >= IK_D) return;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < IK_NU; ++s) {
        int slot = t * IK_NU + s;
        int p = map[slot];
        if (p == -2) continue;
        float value = p < 0 ? local[(size_t)slot * IK_D + col] : peer[(size_t)p * IK_D + col];
        sum = fmaf(wsel[slot], value, sum);
    }
    out[(size_t)t * IK_D + col] = sum;
}

extern "C" __global__ void k_softcap(float* __restrict__ logits, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    logits[i] = IK_LOGIT_CAP * tanhf(logits[i] / IK_LOGIT_CAP);
}

extern "C" __global__ void k_top2_stage1(const float* __restrict__ lg, int n, int r_offset, IkTop2* __restrict__ blk_out) {
    int tid = threadIdx.x;
    int b0 = blockIdx.x * blockDim.x + tid;
    int step = gridDim.x * blockDim.x;
    int bt = -1; float m1 = -1e30f, m2 = -1e30f;
    for (int i = b0; i < n; i += step) {
        float x = lg[i];
        int id = r_offset + i;
        if (x > m1 || (x == m1 && id < bt)) { m2 = m1; m1 = x; bt = id; }
        else if (x > m2) m2 = x;
    }
    __shared__ IkTop2 sm[256];
    sm[tid].tok = bt; sm[tid].m1 = m1; sm[tid].m2 = m2;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            IkTop2 a = sm[tid], b = sm[tid + s];
            if (b.tok >= 0 && (a.tok < 0 || b.m1 > a.m1 || (b.m1 == a.m1 && b.tok < a.tok))) {
                float nm2 = fmaxf(a.m1, b.m2);
                sm[tid].tok = b.tok; sm[tid].m1 = b.m1; sm[tid].m2 = nm2;
            } else if (b.tok >= 0) {
                if (b.m1 > a.m2) sm[tid].m2 = b.m1;
            }
        }
        __syncthreads();
    }
    if (tid == 0) blk_out[blockIdx.x] = sm[0];
}

extern "C" __global__ void k_top2_stage2(const IkTop2* __restrict__ blk_in, int nblk, IkTop2* __restrict__ out) {
    __shared__ IkTop2 sm[256];
    int tid = threadIdx.x;
    if (tid < nblk) {
        sm[tid] = blk_in[tid];
    } else {
        sm[tid].tok = -1; sm[tid].m1 = -1e30f; sm[tid].m2 = -1e30f;
    }
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            IkTop2 a = sm[tid], b = sm[tid + s];
            if (b.tok >= 0 && (a.tok < 0 || b.m1 > a.m1 || (b.m1 == a.m1 && b.tok < a.tok))) {
                float nm2 = fmaxf(a.m1, b.m2);
                sm[tid].tok = b.tok; sm[tid].m1 = b.m1; sm[tid].m2 = nm2;
            } else if (b.tok >= 0) {
                if (b.m1 > a.m2) sm[tid].m2 = b.m1;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[0] = sm[0];
}

/* ---------------------------------------------------------------- IQ2_XXS_128 & IQ2_XS_128 MoE Kernels */
#if IK_ARCH >= 610
static __device__ __forceinline__ int iq2_dp4a_8words(
        uint32_t ax0, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
        uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3,
        const int32_t* __restrict__ xp) {
    (void)ax0;
    int32_t w0 = iq2_apply_signs4((uint32_t)g0,         s0 & 15u);
    int32_t w1 = iq2_apply_signs4((uint32_t)(g0 >> 32), s0 >> 4);
    int32_t w2 = iq2_apply_signs4((uint32_t)g1,         s1 & 15u);
    int32_t w3 = iq2_apply_signs4((uint32_t)(g1 >> 32), s1 >> 4);
    int32_t w4 = iq2_apply_signs4((uint32_t)g2,         s2 & 15u);
    int32_t w5 = iq2_apply_signs4((uint32_t)(g2 >> 32), s2 >> 4);
    int32_t w6 = iq2_apply_signs4((uint32_t)g3,         s3 & 15u);
    int32_t w7 = iq2_apply_signs4((uint32_t)(g3 >> 32), s3 >> 4);
    int4 xv0 = *(const int4*)xp;
    int4 xv1 = *(const int4*)(xp + 4);
    int s = __dp4a(w0, xv0.x, 0);
    s = __dp4a(w1, xv0.y, s);
    s = __dp4a(w2, xv0.z, s);
    s = __dp4a(w3, xv0.w, s);
    s = __dp4a(w4, xv1.x, s);
    s = __dp4a(w5, xv1.y, s);
    s = __dp4a(w6, xv1.z, s);
    s = __dp4a(w7, xv1.w, s);
    return s;
}

static __device__ __forceinline__ float iq2xxs_step_1_dp4a(
        size_t boff, int r, int b, const uint8_t* __restrict__ sc, const uint8_t* __restrict__ qs,
        const uint8_t* s_signs, const uint64_t* s_grid,
        const int32_t* __restrict__ xq0, const float* __restrict__ xd0, float acc) {
    float d = d_h2f(((const uint16_t*)(sc + boff * 32))[r]) * 0.25f;
    const uint32_t* qs32 = (const uint32_t*)(qs + boff * 512);
    #pragma unroll
    for (int ib = 0; ib < 4; ib++) {
        uint32_t ax0 = qs32[(2 * ib + 0) * 16 + r];
        uint32_t ax1 = qs32[(2 * ib + 1) * 16 + r];
        float lsc = d * (0.5f + (float)(ax1 >> 28));
        uint32_t s0 = s_signs[ax1 & 127u],        s1 = s_signs[(ax1 >> 7)  & 127u];
        uint32_t s2 = s_signs[(ax1 >> 14) & 127u], s3 = s_signs[(ax1 >> 21) & 127u];
        uint64_t g0 = s_grid[ax0 & 255u],          g1 = s_grid[(ax0 >> 8)  & 255u];
        uint64_t g2 = s_grid[(ax0 >> 16) & 255u],  g3 = s_grid[(ax0 >> 24) & 255u];
        int isum = iq2_dp4a_8words(ax0, s0, s1, s2, s3, g0, g1, g2, g3, xq0 + (b * 4 + ib) * 8);
        acc = fmaf((float)isum, lsc * xd0[b * 4 + ib], acc);
    }
    return acc;
}

static __device__ __forceinline__ void iq2xxs_step_n_dp4a(
        size_t boff, int r, int b, int nt, const uint8_t* __restrict__ sc, const uint8_t* __restrict__ qs,
        const uint8_t* s_signs, const uint64_t* s_grid,
        const int32_t* const xqs[4], const float* const xds[4], float acc[4]) {
    float d = d_h2f(((const uint16_t*)(sc + boff * 32))[r]) * 0.25f;
    const uint32_t* qs32 = (const uint32_t*)(qs + boff * 512);
    #pragma unroll
    for (int ib = 0; ib < 4; ib++) {
        uint32_t ax0 = qs32[(2 * ib + 0) * 16 + r];
        uint32_t ax1 = qs32[(2 * ib + 1) * 16 + r];
        float lsc = d * (0.5f + (float)(ax1 >> 28));
        uint32_t s0 = s_signs[ax1 & 127u],        s1 = s_signs[(ax1 >> 7)  & 127u];
        uint32_t s2 = s_signs[(ax1 >> 14) & 127u], s3 = s_signs[(ax1 >> 21) & 127u];
        uint64_t g0 = s_grid[ax0 & 255u],          g1 = s_grid[(ax0 >> 8)  & 255u];
        uint64_t g2 = s_grid[(ax0 >> 16) & 255u],  g3 = s_grid[(ax0 >> 24) & 255u];
        int32_t w0 = iq2_apply_signs4((uint32_t)g0,         s0 & 15u);
        int32_t w1 = iq2_apply_signs4((uint32_t)(g0 >> 32), s0 >> 4);
        int32_t w2 = iq2_apply_signs4((uint32_t)g1,         s1 & 15u);
        int32_t w3 = iq2_apply_signs4((uint32_t)(g1 >> 32), s1 >> 4);
        int32_t w4 = iq2_apply_signs4((uint32_t)g2,         s2 & 15u);
        int32_t w5 = iq2_apply_signs4((uint32_t)(g2 >> 32), s2 >> 4);
        int32_t w6 = iq2_apply_signs4((uint32_t)g3,         s3 & 15u);
        int32_t w7 = iq2_apply_signs4((uint32_t)(g3 >> 32), s3 >> 4);
        int qoff = (b * 4 + ib) * 8, doff = b * 4 + ib;
        for (int i = 0; i < nt; i++) {
            const int32_t* xp = xqs[i] + qoff;
            int4 xv0 = *(const int4*)xp, xv1 = *(const int4*)(xp + 4);
            int isum = __dp4a(w0, xv0.x, 0);
            isum = __dp4a(w1, xv0.y, isum); isum = __dp4a(w2, xv0.z, isum); isum = __dp4a(w3, xv0.w, isum);
            isum = __dp4a(w4, xv1.x, isum); isum = __dp4a(w5, xv1.y, isum);
            isum = __dp4a(w6, xv1.z, isum); isum = __dp4a(w7, xv1.w, isum);
            acc[i] = fmaf((float)isum, lsc * xds[i][doff], acc[i]);
        }
    }
}

static __device__ __forceinline__ float iq2xs_step_1_dp4a(
        size_t boff, int r, int b, const uint8_t* __restrict__ sc, const uint8_t* __restrict__ qs,
        const uint8_t* s_signs, const uint64_t* s_grid,
        const int32_t* __restrict__ xq0, const float* __restrict__ xd0, float acc) {
    float d = d_h2f(((const uint16_t*)(sc + boff * 96))[r]) * 0.25f;
    uint32_t ssub = ((const uint32_t*)(sc + boff * 96 + 32))[r];
    const uint32_t* qs32 = (const uint32_t*)(qs + boff * 512);
    #pragma unroll
    for (int ib = 0; ib < 4; ib++) {
        uint8_t sc8 = (uint8_t)((ssub >> (8 * ib)) & 0xFFu);
        float lsc0 = d * (0.5f + (float)(sc8 & 15u));
        float lsc1 = d * (0.5f + (float)(sc8 >> 4));
        uint32_t pk01 = qs32[(2 * ib + 0) * 16 + r];
        uint32_t pk23 = qs32[(2 * ib + 1) * 16 + r];
        uint32_t q0 = pk01 & 0xFFFFu, q1 = pk01 >> 16, q2 = pk23 & 0xFFFFu, q3 = pk23 >> 16;
        uint32_t s0 = s_signs[q0 >> 9], s1 = s_signs[q1 >> 9], s2 = s_signs[q2 >> 9], s3 = s_signs[q3 >> 9];
        uint64_t g0 = s_grid[q0 & 511u], g1 = s_grid[q1 & 511u], g2 = s_grid[q2 & 511u], g3 = s_grid[q3 & 511u];
        const int32_t* xp = xq0 + (b * 4 + ib) * 8;
        int4 xv0 = *(const int4*)xp, xv1 = *(const int4*)(xp + 4);
        int is0 = __dp4a(iq2_apply_signs4((uint32_t)g0, s0 & 15u), xv0.x, 0);
        is0 = __dp4a(iq2_apply_signs4((uint32_t)(g0 >> 32), s0 >> 4), xv0.y, is0);
        is0 = __dp4a(iq2_apply_signs4((uint32_t)g1, s1 & 15u), xv0.z, is0);
        is0 = __dp4a(iq2_apply_signs4((uint32_t)(g1 >> 32), s1 >> 4), xv0.w, is0);
        int is1 = __dp4a(iq2_apply_signs4((uint32_t)g2, s2 & 15u), xv1.x, 0);
        is1 = __dp4a(iq2_apply_signs4((uint32_t)(g2 >> 32), s2 >> 4), xv1.y, is1);
        is1 = __dp4a(iq2_apply_signs4((uint32_t)g3, s3 & 15u), xv1.z, is1);
        is1 = __dp4a(iq2_apply_signs4((uint32_t)(g3 >> 32), s3 >> 4), xv1.w, is1);
        acc = fmaf((lsc0 * (float)is0 + lsc1 * (float)is1), xd0[b * 4 + ib], acc);
    }
    return acc;
}

static __device__ __forceinline__ void iq2xs_step_n_dp4a(
        size_t boff, int r, int b, int nt, const uint8_t* __restrict__ sc, const uint8_t* __restrict__ qs,
        const uint8_t* s_signs, const uint64_t* s_grid,
        const int32_t* const xqs[4], const float* const xds[4], float acc[4]) {
    float d = d_h2f(((const uint16_t*)(sc + boff * 96))[r]) * 0.25f;
    uint32_t ssub = ((const uint32_t*)(sc + boff * 96 + 32))[r];
    const uint32_t* qs32 = (const uint32_t*)(qs + boff * 512);
    #pragma unroll
    for (int ib = 0; ib < 4; ib++) {
        uint8_t sc8 = (uint8_t)((ssub >> (8 * ib)) & 0xFFu);
        float lsc0 = d * (0.5f + (float)(sc8 & 15u));
        float lsc1 = d * (0.5f + (float)(sc8 >> 4));
        uint32_t pk01 = qs32[(2 * ib + 0) * 16 + r];
        uint32_t pk23 = qs32[(2 * ib + 1) * 16 + r];
        uint32_t q0 = pk01 & 0xFFFFu, q1 = pk01 >> 16, q2 = pk23 & 0xFFFFu, q3 = pk23 >> 16;
        uint32_t s0 = s_signs[q0 >> 9], s1 = s_signs[q1 >> 9], s2 = s_signs[q2 >> 9], s3 = s_signs[q3 >> 9];
        uint64_t g0 = s_grid[q0 & 511u], g1 = s_grid[q1 & 511u], g2 = s_grid[q2 & 511u], g3 = s_grid[q3 & 511u];
        int32_t w0 = iq2_apply_signs4((uint32_t)g0,         s0 & 15u);
        int32_t w1 = iq2_apply_signs4((uint32_t)(g0 >> 32), s0 >> 4);
        int32_t w2 = iq2_apply_signs4((uint32_t)g1,         s1 & 15u);
        int32_t w3 = iq2_apply_signs4((uint32_t)(g1 >> 32), s1 >> 4);
        int32_t w4 = iq2_apply_signs4((uint32_t)g2,         s2 & 15u);
        int32_t w5 = iq2_apply_signs4((uint32_t)(g2 >> 32), s2 >> 4);
        int32_t w6 = iq2_apply_signs4((uint32_t)g3,         s3 & 15u);
        int32_t w7 = iq2_apply_signs4((uint32_t)(g3 >> 32), s3 >> 4);
        int qoff = (b * 4 + ib) * 8, doff = b * 4 + ib;
        for (int i = 0; i < nt; i++) {
            const int32_t* xp = xqs[i] + qoff;
            int4 xv0 = *(const int4*)xp, xv1 = *(const int4*)(xp + 4);
            int is0 = __dp4a(w0, xv0.x, 0);
            is0 = __dp4a(w1, xv0.y, is0); is0 = __dp4a(w2, xv0.z, is0); is0 = __dp4a(w3, xv0.w, is0);
            int is1 = __dp4a(w4, xv1.x, 0);
            is1 = __dp4a(w5, xv1.y, is1); is1 = __dp4a(w6, xv1.z, is1); is1 = __dp4a(w7, xv1.w, is1);
            acc[i] = fmaf((lsc0 * (float)is0 + lsc1 * (float)is1), xds[i][doff], acc[i]);
        }
    }
}
#else
static __device__ __forceinline__ void iq2_acc4_n_f(
        uint32_t g4, uint32_t m4, int k4, int nt,
        const float* __restrict__ xp0, const float* __restrict__ xp1,
        const float* __restrict__ xp2, const float* __restrict__ xp3,
        float& d0, float& d1, float& d2, float& d3) {
    float f0 = (float)(g4 & 255u);
    float f1 = (float)((g4 >> 8) & 255u);
    float f2 = (float)((g4 >> 16) & 255u);
    float f3 = (float)(g4 >> 24);
    float w0 = (m4 & 1u) ? -f0 : f0;
    float w1 = (m4 & 2u) ? -f1 : f1;
    float w2 = (m4 & 4u) ? -f2 : f2;
    float w3 = (m4 & 8u) ? -f3 : f3;
    float4 xv0 = *(const float4*)(xp0 + k4);
    d0 = fmaf(w0, xv0.x, fmaf(w1, xv0.y, fmaf(w2, xv0.z, fmaf(w3, xv0.w, d0))));
    if (nt > 1) {
        float4 xv1 = *(const float4*)(xp1 + k4);
        d1 = fmaf(w0, xv1.x, fmaf(w1, xv1.y, fmaf(w2, xv1.z, fmaf(w3, xv1.w, d1))));
    }
    if (nt > 2) {
        float4 xv2 = *(const float4*)(xp2 + k4);
        d2 = fmaf(w0, xv2.x, fmaf(w1, xv2.y, fmaf(w2, xv2.z, fmaf(w3, xv2.w, d2))));
    }
    if (nt > 3) {
        float4 xv3 = *(const float4*)(xp3 + k4);
        d3 = fmaf(w0, xv3.x, fmaf(w1, xv3.y, fmaf(w2, xv3.z, fmaf(w3, xv3.w, d3))));
    }
}

static __device__ __forceinline__ float iq2xxs_step_1_f(
        size_t boff, int r, int b, const uint8_t* __restrict__ sc, const uint8_t* __restrict__ qs,
        const uint8_t* s_signs, const uint64_t* s_grid, const float* __restrict__ xf, float acc) {
    float d = d_h2f(((const uint16_t*)(sc + boff * 32))[r]) * 0.25f;
    const uint32_t* qs32 = (const uint32_t*)(qs + boff * 512);
    for (int ib = 0; ib < 4; ib++) {
        uint32_t ax0 = qs32[(2 * ib + 0) * 16 + r];
        uint32_t ax1 = qs32[(2 * ib + 1) * 16 + r];
        float lsc = d * (0.5f + (float)(ax1 >> 28));
        float s = 0.f;
        const float* xp = xf + b * 128 + ib * 32;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            uint64_t gq = s_grid[(ax0 >> (8 * q)) & 255u];
            uint32_t sq = s_signs[(ax1 >> (7 * q)) & 127u];
            s += iq2_dot4_f32((uint32_t)gq,         sq & 15u, *(const float4*)(xp + q * 8 + 0))
               + iq2_dot4_f32((uint32_t)(gq >> 32), sq >> 4,  *(const float4*)(xp + q * 8 + 4));
        }
        acc = fmaf(s, lsc, acc);
    }
    return acc;
}

static __device__ __forceinline__ void iq2xxs_step_n_f(
        size_t boff, int r, int b, int nt, const uint8_t* __restrict__ sc, const uint8_t* __restrict__ qs,
        const uint8_t* s_signs, const uint64_t* s_grid,
        const float* __restrict__ xp0, const float* __restrict__ xp1,
        const float* __restrict__ xp2, const float* __restrict__ xp3,
        float& acc0, float& acc1, float& acc2, float& acc3) {
    float d = d_h2f(((const uint16_t*)(sc + boff * 32))[r]) * 0.25f;
    const uint32_t* qs32 = (const uint32_t*)(qs + boff * 512);
    for (int ib = 0; ib < 4; ib++) {
        uint32_t ax0 = qs32[(2 * ib + 0) * 16 + r];
        uint32_t ax1 = qs32[(2 * ib + 1) * 16 + r];
        float lsc = d * (0.5f + (float)(ax1 >> 28));
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        int kbase = b * 128 + ib * 32;
        for (int q = 0; q < 4; q++) {
            uint64_t gq = s_grid[(ax0 >> (8 * q)) & 255u];
            uint32_t sq = s_signs[(ax1 >> (7 * q)) & 127u];
            iq2_acc4_n_f((uint32_t)gq,         sq & 15u, kbase + q * 8 + 0, nt, xp0, xp1, xp2, xp3, d0, d1, d2, d3);
            iq2_acc4_n_f((uint32_t)(gq >> 32), sq >> 4,  kbase + q * 8 + 4, nt, xp0, xp1, xp2, xp3, d0, d1, d2, d3);
        }
        acc0 = fmaf(d0, lsc, acc0);
        if (nt > 1) acc1 = fmaf(d1, lsc, acc1);
        if (nt > 2) acc2 = fmaf(d2, lsc, acc2);
        if (nt > 3) acc3 = fmaf(d3, lsc, acc3);
    }
}

static __device__ __forceinline__ float iq2xs_step_1_f(
        size_t boff, int r, int b, const uint8_t* __restrict__ sc, const uint8_t* __restrict__ qs,
        const uint8_t* s_signs, const uint64_t* s_grid, const float* __restrict__ xf, float acc) {
    float d = d_h2f(((const uint16_t*)(sc + boff * 96))[r]) * 0.25f;
    uint32_t ssub = ((const uint32_t*)(sc + boff * 96 + 32))[r];
    const uint32_t* qs32 = (const uint32_t*)(qs + boff * 512);
    for (int ib = 0; ib < 4; ib++) {
        uint8_t sc8 = (uint8_t)((ssub >> (8 * ib)) & 0xFFu);
        for (int half = 0; half < 2; half++) {
            float lsc = d * (0.5f + (float)(half ? (sc8 >> 4) : (sc8 & 15u)));
            uint32_t pk = qs32[(2 * ib + half) * 16 + r];
            uint32_t qa = pk & 0xFFFFu, qb = pk >> 16;
            uint32_t sa = s_signs[qa >> 9], sb = s_signs[qb >> 9];
            uint64_t ga = s_grid[qa & 511u], gb = s_grid[qb & 511u];
            const float* xp = xf + b * 128 + ib * 32 + half * 16;
            float sum = iq2_dot4_f32((uint32_t)ga,         sa & 15u, *(const float4*)(xp + 0))
                      + iq2_dot4_f32((uint32_t)(ga >> 32), sa >> 4,  *(const float4*)(xp + 4))
                      + iq2_dot4_f32((uint32_t)gb,         sb & 15u, *(const float4*)(xp + 8))
                      + iq2_dot4_f32((uint32_t)(gb >> 32), sb >> 4,  *(const float4*)(xp + 12));
            acc = fmaf(sum, lsc, acc);
        }
    }
    return acc;
}

static __device__ __forceinline__ void iq2xs_step_n_f(
        size_t boff, int r, int b, int nt, const uint8_t* __restrict__ sc, const uint8_t* __restrict__ qs,
        const uint8_t* s_signs, const uint64_t* s_grid,
        const float* __restrict__ xp0, const float* __restrict__ xp1,
        const float* __restrict__ xp2, const float* __restrict__ xp3,
        float& acc0, float& acc1, float& acc2, float& acc3) {
    float d = d_h2f(((const uint16_t*)(sc + boff * 96))[r]) * 0.25f;
    uint32_t ssub = ((const uint32_t*)(sc + boff * 96 + 32))[r];
    const uint32_t* qs32 = (const uint32_t*)(qs + boff * 512);
    for (int ib = 0; ib < 4; ib++) {
        uint8_t sc8 = (uint8_t)((ssub >> (8 * ib)) & 0xFFu);
        for (int half = 0; half < 2; half++) {
            float lsc = d * (0.5f + (float)(half ? (sc8 >> 4) : (sc8 & 15u)));
            uint32_t pk = qs32[(2 * ib + half) * 16 + r];
            uint32_t q0 = pk & 0xFFFFu, q1 = pk >> 16;
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            int kbase = b * 128 + ib * 32 + half * 16;
            uint64_t g0 = s_grid[q0 & 511u];
            uint32_t s0 = s_signs[q0 >> 9];
            iq2_acc4_n_f((uint32_t)g0,         s0 & 15u, kbase + 0, nt, xp0, xp1, xp2, xp3, d0, d1, d2, d3);
            iq2_acc4_n_f((uint32_t)(g0 >> 32), s0 >> 4,  kbase + 4, nt, xp0, xp1, xp2, xp3, d0, d1, d2, d3);
            uint64_t g1 = s_grid[q1 & 511u];
            uint32_t s1 = s_signs[q1 >> 9];
            iq2_acc4_n_f((uint32_t)g1,         s1 & 15u, kbase + 8,  nt, xp0, xp1, xp2, xp3, d0, d1, d2, d3);
            iq2_acc4_n_f((uint32_t)(g1 >> 32), s1 >> 4,  kbase + 12, nt, xp0, xp1, xp2, xp3, d0, d1, d2, d3);
            acc0 = fmaf(d0, lsc, acc0);
            if (nt > 1) acc1 = fmaf(d1, lsc, acc1);
            if (nt > 2) acc2 = fmaf(d2, lsc, acc2);
            if (nt > 3) acc3 = fmaf(d3, lsc, acc3);
        }
    }
}
#endif

extern "C" __global__ void k_iq2xxs128_moe_gu(
        const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off, const int* __restrict__ d_tok_idx,
        const uint8_t* const* __restrict__ exp_gu_sc, const uint8_t* const* __restrict__ exp_gu_qs,
        const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
        float* __restrict__ d_moe_h, int uniq_n) {
    __shared__ uint8_t s_signs[128];
    __shared__ uint64_t s_grid[256];
    int tid = threadIdx.y * 32 + threadIdx.x;
    s_signs[tid] = ik_ksigns_iq2xs[tid];
    s_grid[tid] = ik_iq2xxs_grid[tid];
    s_grid[tid + 128] = ik_iq2xxs_grid[tid + 128];
    __syncthreads();

    int u = blockIdx.y;
    if (u >= uniq_n || d_u_off[u] == d_u_off[u + 1]) return;   /* padded slots (sync-free launch) are empty */
    int g_row = blockIdx.x * blockDim.y + threadIdx.y;
    if (g_row * 16 >= IK_FF) return;
    int t = threadIdx.x, r = t & 15, h = t >> 4, rr = g_row * 16 + r;
    int e = d_uniq_e[u];
    const uint8_t* sc = exp_gu_sc[e];
    const uint8_t* qs = exp_gu_qs[e];
    if (!sc || !qs) return;
    int p0 = d_u_off[u], p1 = d_u_off[u + 1];
    const int nb128 = IK_D / QK_IQ2;
    const size_t up_g_off = (size_t)(IK_FF / 16) * nb128;

#if IK_ARCH >= 610
    (void)xf;
    int nb32 = IK_D >> 5;
    if (p1 - p0 == 1) {
        int tk0 = d_tok_idx[p0];
        const int32_t* xq0 = xq4 + (size_t)tk0 * nb32 * 8;
        const float* xd0 = xd + (size_t)tk0 * nb32;
        float ag = 0.f, au = 0.f;
        for (int b = h; b < nb128; b += 2) {
            size_t og = (size_t)g_row * nb128 + b;
            ag = iq2xxs_step_1_dp4a(og, r, b, sc, qs, s_signs, s_grid, xq0, xd0, ag);
            au = iq2xxs_step_1_dp4a(up_g_off + og, r, b, sc, qs, s_signs, s_grid, xq0, xd0, au);
        }
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 16);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 16);
        if (h == 0 && rr < IK_FF) d_moe_h[(size_t)p0 * IK_FF + rr] = d_situ(ag, au);
    } else {
        for (int base_p = p0; base_p < p1; base_p += 4) {
            int nt = p1 - base_p; if (nt > 4) nt = 4;
            const int32_t* xqs[4] = {NULL, NULL, NULL, NULL};
            const float* xds[4] = {NULL, NULL, NULL, NULL};
            for (int i = 0; i < nt; i++) {
                int tk = d_tok_idx[base_p + i];
                xqs[i] = xq4 + (size_t)tk * nb32 * 8;
                xds[i] = xd + (size_t)tk * nb32;
            }
            float ag[4] = {0.f, 0.f, 0.f, 0.f}, au[4] = {0.f, 0.f, 0.f, 0.f};
            for (int b = h; b < nb128; b += 2) {
                size_t og = (size_t)g_row * nb128 + b;
                iq2xxs_step_n_dp4a(og, r, b, nt, sc, qs, s_signs, s_grid, xqs, xds, ag);
                iq2xxs_step_n_dp4a(up_g_off + og, r, b, nt, sc, qs, s_signs, s_grid, xqs, xds, au);
            }
            for (int i = 0; i < nt; i++) {
                ag[i] += __shfl_xor_sync(0xFFFFFFFFu, ag[i], 16);
                au[i] += __shfl_xor_sync(0xFFFFFFFFu, au[i], 16);
                if (h == 0 && rr < IK_FF) d_moe_h[(size_t)(base_p + i) * IK_FF + rr] = d_situ(ag[i], au[i]);
            }
        }
    }
#else
    (void)xq4; (void)xd;
    if (p1 - p0 == 1) {
        const float* xp0 = xf + (size_t)d_tok_idx[p0] * IK_D;
        float ag = 0.f, au = 0.f;
        for (int b = h; b < nb128; b += 2) {
            size_t og = (size_t)g_row * nb128 + b;
            ag = iq2xxs_step_1_f(og, r, b, sc, qs, s_signs, s_grid, xp0, ag);
            au = iq2xxs_step_1_f(up_g_off + og, r, b, sc, qs, s_signs, s_grid, xp0, au);
        }
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 16);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 16);
        if (h == 0 && rr < IK_FF) d_moe_h[(size_t)p0 * IK_FF + rr] = d_situ(ag, au);
    } else {
        for (int base_p = p0; base_p < p1; base_p += 4) {
            int nt = p1 - base_p; if (nt > 4) nt = 4;
            const float* xp0 = xf + (size_t)d_tok_idx[base_p + 0] * IK_D;
            const float* xp1 = (nt > 1) ? (xf + (size_t)d_tok_idx[base_p + 1] * IK_D) : xp0;
            const float* xp2 = (nt > 2) ? (xf + (size_t)d_tok_idx[base_p + 2] * IK_D) : xp0;
            const float* xp3 = (nt > 3) ? (xf + (size_t)d_tok_idx[base_p + 3] * IK_D) : xp0;
            float ag0 = 0.f, ag1 = 0.f, ag2 = 0.f, ag3 = 0.f;
            float au0 = 0.f, au1 = 0.f, au2 = 0.f, au3 = 0.f;
            for (int b = h; b < nb128; b += 2) {
                size_t og = (size_t)g_row * nb128 + b;
                iq2xxs_step_n_f(og, r, b, nt, sc, qs, s_signs, s_grid, xp0, xp1, xp2, xp3, ag0, ag1, ag2, ag3);
                iq2xxs_step_n_f(up_g_off + og, r, b, nt, sc, qs, s_signs, s_grid, xp0, xp1, xp2, xp3, au0, au1, au2, au3);
            }
            ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, 16); au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, 16);
            if (h == 0 && rr < IK_FF) d_moe_h[(size_t)(base_p + 0) * IK_FF + rr] = d_situ(ag0, au0);
            if (nt > 1) {
                ag1 += __shfl_xor_sync(0xFFFFFFFFu, ag1, 16); au1 += __shfl_xor_sync(0xFFFFFFFFu, au1, 16);
                if (h == 0 && rr < IK_FF) d_moe_h[(size_t)(base_p + 1) * IK_FF + rr] = d_situ(ag1, au1);
            }
            if (nt > 2) {
                ag2 += __shfl_xor_sync(0xFFFFFFFFu, ag2, 16); au2 += __shfl_xor_sync(0xFFFFFFFFu, au2, 16);
                if (h == 0 && rr < IK_FF) d_moe_h[(size_t)(base_p + 2) * IK_FF + rr] = d_situ(ag2, au2);
            }
            if (nt > 3) {
                ag3 += __shfl_xor_sync(0xFFFFFFFFu, ag3, 16); au3 += __shfl_xor_sync(0xFFFFFFFFu, au3, 16);
                if (h == 0 && rr < IK_FF) d_moe_h[(size_t)(base_p + 3) * IK_FF + rr] = d_situ(ag3, au3);
            }
        }
    }
#endif
}

extern "C" __global__ void k_iq2xxs128_moe_dn(
        const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off,
        const int* __restrict__ d_tok_idx, const int* __restrict__ d_tok_slot,
        const uint8_t* const* __restrict__ exp_dn_sc, const uint8_t* const* __restrict__ exp_dn_qs,
        const float* __restrict__ d_moe_h, const int32_t* __restrict__ hq4, const float* __restrict__ hd,
        float* __restrict__ slot_outs, int uniq_n) {
    __shared__ uint8_t s_signs[128];
    __shared__ uint64_t s_grid[256];
    int tid = threadIdx.y * 32 + threadIdx.x;
    s_signs[tid] = ik_ksigns_iq2xs[tid];
    s_grid[tid] = ik_iq2xxs_grid[tid];
    s_grid[tid + 128] = ik_iq2xxs_grid[tid + 128];
    __syncthreads();

    int u = blockIdx.y;
    if (u >= uniq_n || d_u_off[u] == d_u_off[u + 1]) return;   /* padded slots (sync-free launch) are empty */
    int g_row = blockIdx.x * blockDim.y + threadIdx.y;
    if (g_row * 16 >= IK_D) return;
    int t = threadIdx.x, r = t & 15, h = t >> 4, rr = g_row * 16 + r;
    int e = d_uniq_e[u];
    const uint8_t* sc = exp_dn_sc[e];
    const uint8_t* qs = exp_dn_qs[e];
    if (!sc || !qs) return;
    int p0 = d_u_off[u], p1 = d_u_off[u + 1];
    const int nb128 = IK_FF / QK_IQ2;

#if IK_ARCH >= 610
    (void)d_moe_h;
    int nb32 = IK_FF >> 5;
    if (p1 - p0 == 1) {
        const int32_t* hq0 = hq4 + (size_t)p0 * nb32 * 8;
        const float* hd0 = hd + (size_t)p0 * nb32;
        float a0 = 0.f;
        for (int b = h; b < nb128; b += 2) {
            a0 = iq2xxs_step_1_dp4a((size_t)g_row * nb128 + b, r, b, sc, qs, s_signs, s_grid, hq0, hd0, a0);
        }
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 16);
        if (h == 0 && rr < IK_D) {
            int tk = d_tok_idx[p0], sl = d_tok_slot[p0];
            slot_outs[((size_t)tk * IK_NU + sl) * IK_D + rr] = a0;
        }
    } else {
        for (int base_p = p0; base_p < p1; base_p += 4) {
            int nt = p1 - base_p; if (nt > 4) nt = 4;
            const int32_t* hqs[4] = {NULL, NULL, NULL, NULL};
            const float* hds[4] = {NULL, NULL, NULL, NULL};
            for (int i = 0; i < nt; i++) {
                hqs[i] = hq4 + (size_t)(base_p + i) * nb32 * 8;
                hds[i] = hd + (size_t)(base_p + i) * nb32;
            }
            float a[4] = {0.f, 0.f, 0.f, 0.f};
            for (int b = h; b < nb128; b += 2) {
                iq2xxs_step_n_dp4a((size_t)g_row * nb128 + b, r, b, nt, sc, qs, s_signs, s_grid, hqs, hds, a);
            }
            for (int i = 0; i < nt; i++) {
                a[i] += __shfl_xor_sync(0xFFFFFFFFu, a[i], 16);
                if (h == 0 && rr < IK_D) {
                    int tk = d_tok_idx[base_p + i], sl = d_tok_slot[base_p + i];
                    slot_outs[((size_t)tk * IK_NU + sl) * IK_D + rr] = a[i];
                }
            }
        }
    }
#else
    (void)hq4; (void)hd;
    if (p1 - p0 == 1) {
        const float* hp0 = d_moe_h + (size_t)p0 * IK_FF;
        float a0 = 0.f;
        for (int b = h; b < nb128; b += 2) {
            a0 = iq2xxs_step_1_f((size_t)g_row * nb128 + b, r, b, sc, qs, s_signs, s_grid, hp0, a0);
        }
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 16);
        if (h == 0 && rr < IK_D) {
            int tk = d_tok_idx[p0], sl = d_tok_slot[p0];
            slot_outs[((size_t)tk * IK_NU + sl) * IK_D + rr] = a0;
        }
    } else {
        for (int base_p = p0; base_p < p1; base_p += 4) {
            int nt = p1 - base_p; if (nt > 4) nt = 4;
            const float* hp0 = d_moe_h + (size_t)(base_p + 0) * IK_FF;
            const float* hp1 = (nt > 1) ? (d_moe_h + (size_t)(base_p + 1) * IK_FF) : hp0;
            const float* hp2 = (nt > 2) ? (d_moe_h + (size_t)(base_p + 2) * IK_FF) : hp0;
            const float* hp3 = (nt > 3) ? (d_moe_h + (size_t)(base_p + 3) * IK_FF) : hp0;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int b = h; b < nb128; b += 2) {
                iq2xxs_step_n_f((size_t)g_row * nb128 + b, r, b, nt, sc, qs, s_signs, s_grid, hp0, hp1, hp2, hp3, a0, a1, a2, a3);
            }
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 16);
            if (h == 0 && rr < IK_D) slot_outs[((size_t)d_tok_idx[base_p + 0] * IK_NU + d_tok_slot[base_p + 0]) * IK_D + rr] = a0;
            if (nt > 1) {
                a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 16);
                if (h == 0 && rr < IK_D) slot_outs[((size_t)d_tok_idx[base_p + 1] * IK_NU + d_tok_slot[base_p + 1]) * IK_D + rr] = a1;
            }
            if (nt > 2) {
                a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, 16);
                if (h == 0 && rr < IK_D) slot_outs[((size_t)d_tok_idx[base_p + 2] * IK_NU + d_tok_slot[base_p + 2]) * IK_D + rr] = a2;
            }
            if (nt > 3) {
                a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, 16);
                if (h == 0 && rr < IK_D) slot_outs[((size_t)d_tok_idx[base_p + 3] * IK_NU + d_tok_slot[base_p + 3]) * IK_D + rr] = a3;
            }
        }
    }
#endif
}

extern "C" __global__ void k_iq2xs128_moe_gu(
        const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off, const int* __restrict__ d_tok_idx,
        const uint8_t* const* __restrict__ exp_gu_sc, const uint8_t* const* __restrict__ exp_gu_qs,
        const float* __restrict__ xf, const int32_t* __restrict__ xq4, const float* __restrict__ xd,
        float* __restrict__ d_moe_h, int uniq_n) {
    __shared__ uint8_t s_signs[128];
    __shared__ uint64_t s_grid[512];
    int tid = threadIdx.y * 32 + threadIdx.x;
    s_signs[tid] = ik_ksigns_iq2xs[tid];
    for (int i = tid; i < 512; i += 128) s_grid[i] = ik_iq2xs_grid[i];
    __syncthreads();

    int u = blockIdx.y;
    if (u >= uniq_n || d_u_off[u] == d_u_off[u + 1]) return;   /* padded slots (sync-free launch) are empty */
    int g_row = blockIdx.x * blockDim.y + threadIdx.y;
    if (g_row * 16 >= IK_FF) return;
    int t = threadIdx.x, r = t & 15, h = t >> 4, rr = g_row * 16 + r;
    int e = d_uniq_e[u];
    const uint8_t* sc = exp_gu_sc[e];
    const uint8_t* qs = exp_gu_qs[e];
    if (!sc || !qs) return;
    int p0 = d_u_off[u], p1 = d_u_off[u + 1];
    const int nb128 = IK_D / QK_IQ2;
    const size_t up_g_off = (size_t)(IK_FF / 16) * nb128;

#if IK_ARCH >= 610
    (void)xf;
    int nb32 = IK_D >> 5;
    if (p1 - p0 == 1) {
        int tk0 = d_tok_idx[p0];
        const int32_t* xq0 = xq4 + (size_t)tk0 * nb32 * 8;
        const float* xd0 = xd + (size_t)tk0 * nb32;
        float ag = 0.f, au = 0.f;
        for (int b = h; b < nb128; b += 2) {
            size_t og = (size_t)g_row * nb128 + b;
            ag = iq2xs_step_1_dp4a(og, r, b, sc, qs, s_signs, s_grid, xq0, xd0, ag);
            au = iq2xs_step_1_dp4a(up_g_off + og, r, b, sc, qs, s_signs, s_grid, xq0, xd0, au);
        }
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 16);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 16);
        if (h == 0 && rr < IK_FF) d_moe_h[(size_t)p0 * IK_FF + rr] = d_situ(ag, au);
    } else {
        for (int base_p = p0; base_p < p1; base_p += 4) {
            int nt = p1 - base_p; if (nt > 4) nt = 4;
            const int32_t* xqs[4] = {NULL, NULL, NULL, NULL};
            const float* xds[4] = {NULL, NULL, NULL, NULL};
            for (int i = 0; i < nt; i++) {
                int tk = d_tok_idx[base_p + i];
                xqs[i] = xq4 + (size_t)tk * nb32 * 8;
                xds[i] = xd + (size_t)tk * nb32;
            }
            float ag[4] = {0.f, 0.f, 0.f, 0.f}, au[4] = {0.f, 0.f, 0.f, 0.f};
            for (int b = h; b < nb128; b += 2) {
                size_t og = (size_t)g_row * nb128 + b;
                iq2xs_step_n_dp4a(og, r, b, nt, sc, qs, s_signs, s_grid, xqs, xds, ag);
                iq2xs_step_n_dp4a(up_g_off + og, r, b, nt, sc, qs, s_signs, s_grid, xqs, xds, au);
            }
            for (int i = 0; i < nt; i++) {
                ag[i] += __shfl_xor_sync(0xFFFFFFFFu, ag[i], 16);
                au[i] += __shfl_xor_sync(0xFFFFFFFFu, au[i], 16);
                if (h == 0 && rr < IK_FF) d_moe_h[(size_t)(base_p + i) * IK_FF + rr] = d_situ(ag[i], au[i]);
            }
        }
    }
#else
    (void)xq4; (void)xd;
    if (p1 - p0 == 1) {
        const float* xp0 = xf + (size_t)d_tok_idx[p0] * IK_D;
        float ag = 0.f, au = 0.f;
        for (int b = h; b < nb128; b += 2) {
            size_t og = (size_t)g_row * nb128 + b;
            ag = iq2xs_step_1_f(og, r, b, sc, qs, s_signs, s_grid, xp0, ag);
            au = iq2xs_step_1_f(up_g_off + og, r, b, sc, qs, s_signs, s_grid, xp0, au);
        }
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 16);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 16);
        if (h == 0 && rr < IK_FF) d_moe_h[(size_t)p0 * IK_FF + rr] = d_situ(ag, au);
    } else {
        for (int base_p = p0; base_p < p1; base_p += 4) {
            int nt = p1 - base_p; if (nt > 4) nt = 4;
            const float* xp0 = xf + (size_t)d_tok_idx[base_p + 0] * IK_D;
            const float* xp1 = (nt > 1) ? (xf + (size_t)d_tok_idx[base_p + 1] * IK_D) : xp0;
            const float* xp2 = (nt > 2) ? (xf + (size_t)d_tok_idx[base_p + 2] * IK_D) : xp0;
            const float* xp3 = (nt > 3) ? (xf + (size_t)d_tok_idx[base_p + 3] * IK_D) : xp0;
            float ag0 = 0.f, ag1 = 0.f, ag2 = 0.f, ag3 = 0.f;
            float au0 = 0.f, au1 = 0.f, au2 = 0.f, au3 = 0.f;
            for (int b = h; b < nb128; b += 2) {
                size_t og = (size_t)g_row * nb128 + b;
                iq2xs_step_n_f(og, r, b, nt, sc, qs, s_signs, s_grid, xp0, xp1, xp2, xp3, ag0, ag1, ag2, ag3);
                iq2xs_step_n_f(up_g_off + og, r, b, nt, sc, qs, s_signs, s_grid, xp0, xp1, xp2, xp3, au0, au1, au2, au3);
            }
            ag0 += __shfl_xor_sync(0xFFFFFFFFu, ag0, 16); au0 += __shfl_xor_sync(0xFFFFFFFFu, au0, 16);
            if (h == 0 && rr < IK_FF) d_moe_h[(size_t)(base_p + 0) * IK_FF + rr] = d_situ(ag0, au0);
            if (nt > 1) {
                ag1 += __shfl_xor_sync(0xFFFFFFFFu, ag1, 16); au1 += __shfl_xor_sync(0xFFFFFFFFu, au1, 16);
                if (h == 0 && rr < IK_FF) d_moe_h[(size_t)(base_p + 1) * IK_FF + rr] = d_situ(ag1, au1);
            }
            if (nt > 2) {
                ag2 += __shfl_xor_sync(0xFFFFFFFFu, ag2, 16); au2 += __shfl_xor_sync(0xFFFFFFFFu, au2, 16);
                if (h == 0 && rr < IK_FF) d_moe_h[(size_t)(base_p + 2) * IK_FF + rr] = d_situ(ag2, au2);
            }
            if (nt > 3) {
                ag3 += __shfl_xor_sync(0xFFFFFFFFu, ag3, 16); au3 += __shfl_xor_sync(0xFFFFFFFFu, au3, 16);
                if (h == 0 && rr < IK_FF) d_moe_h[(size_t)(base_p + 3) * IK_FF + rr] = d_situ(ag3, au3);
            }
        }
    }
#endif
}

extern "C" __global__ void k_iq2xs128_moe_dn(
        const int* __restrict__ d_uniq_e, const int* __restrict__ d_u_off,
        const int* __restrict__ d_tok_idx, const int* __restrict__ d_tok_slot,
        const uint8_t* const* __restrict__ exp_dn_sc, const uint8_t* const* __restrict__ exp_dn_qs,
        const float* __restrict__ d_moe_h, const int32_t* __restrict__ hq4, const float* __restrict__ hd,
        float* __restrict__ slot_outs, int uniq_n) {
    __shared__ uint8_t s_signs[128];
    __shared__ uint64_t s_grid[512];
    int tid = threadIdx.y * 32 + threadIdx.x;
    s_signs[tid] = ik_ksigns_iq2xs[tid];
    for (int i = tid; i < 512; i += 128) s_grid[i] = ik_iq2xs_grid[i];
    __syncthreads();

    int u = blockIdx.y;
    if (u >= uniq_n || d_u_off[u] == d_u_off[u + 1]) return;   /* padded slots (sync-free launch) are empty */
    int g_row = blockIdx.x * blockDim.y + threadIdx.y;
    if (g_row * 16 >= IK_D) return;
    int t = threadIdx.x, r = t & 15, h = t >> 4, rr = g_row * 16 + r;
    int e = d_uniq_e[u];
    const uint8_t* sc = exp_dn_sc[e];
    const uint8_t* qs = exp_dn_qs[e];
    if (!sc || !qs) return;
    int p0 = d_u_off[u], p1 = d_u_off[u + 1];
    const int nb128 = IK_FF / QK_IQ2;

#if IK_ARCH >= 610
    (void)d_moe_h;
    int nb32 = IK_FF >> 5;
    if (p1 - p0 == 1) {
        const int32_t* hq0 = hq4 + (size_t)p0 * nb32 * 8;
        const float* hd0 = hd + (size_t)p0 * nb32;
        float a0 = 0.f;
        for (int b = h; b < nb128; b += 2) {
            a0 = iq2xs_step_1_dp4a((size_t)g_row * nb128 + b, r, b, sc, qs, s_signs, s_grid, hq0, hd0, a0);
        }
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 16);
        if (h == 0 && rr < IK_D) {
            int tk = d_tok_idx[p0], sl = d_tok_slot[p0];
            slot_outs[((size_t)tk * IK_NU + sl) * IK_D + rr] = a0;
        }
    } else {
        for (int base_p = p0; base_p < p1; base_p += 4) {
            int nt = p1 - base_p; if (nt > 4) nt = 4;
            const int32_t* hqs[4] = {NULL, NULL, NULL, NULL};
            const float* hds[4] = {NULL, NULL, NULL, NULL};
            for (int i = 0; i < nt; i++) {
                hqs[i] = hq4 + (size_t)(base_p + i) * nb32 * 8;
                hds[i] = hd + (size_t)(base_p + i) * nb32;
            }
            float a[4] = {0.f, 0.f, 0.f, 0.f};
            for (int b = h; b < nb128; b += 2) {
                iq2xs_step_n_dp4a((size_t)g_row * nb128 + b, r, b, nt, sc, qs, s_signs, s_grid, hqs, hds, a);
            }
            for (int i = 0; i < nt; i++) {
                a[i] += __shfl_xor_sync(0xFFFFFFFFu, a[i], 16);
                if (h == 0 && rr < IK_D) {
                    int tk = d_tok_idx[base_p + i], sl = d_tok_slot[base_p + i];
                    slot_outs[((size_t)tk * IK_NU + sl) * IK_D + rr] = a[i];
                }
            }
        }
    }
#else
    (void)hq4; (void)hd;
    if (p1 - p0 == 1) {
        const float* hp0 = d_moe_h + (size_t)p0 * IK_FF;
        float a0 = 0.f;
        for (int b = h; b < nb128; b += 2) {
            a0 = iq2xs_step_1_f((size_t)g_row * nb128 + b, r, b, sc, qs, s_signs, s_grid, hp0, a0);
        }
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 16);
        if (h == 0 && rr < IK_D) {
            int tk = d_tok_idx[p0], sl = d_tok_slot[p0];
            slot_outs[((size_t)tk * IK_NU + sl) * IK_D + rr] = a0;
        }
    } else {
        for (int base_p = p0; base_p < p1; base_p += 4) {
            int nt = p1 - base_p; if (nt > 4) nt = 4;
            const float* hp0 = d_moe_h + (size_t)(base_p + 0) * IK_FF;
            const float* hp1 = (nt > 1) ? (d_moe_h + (size_t)(base_p + 1) * IK_FF) : hp0;
            const float* hp2 = (nt > 2) ? (d_moe_h + (size_t)(base_p + 2) * IK_FF) : hp0;
            const float* hp3 = (nt > 3) ? (d_moe_h + (size_t)(base_p + 3) * IK_FF) : hp0;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int b = h; b < nb128; b += 2) {
                iq2xs_step_n_f((size_t)g_row * nb128 + b, r, b, nt, sc, qs, s_signs, s_grid, hp0, hp1, hp2, hp3, a0, a1, a2, a3);
            }
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 16);
            if (h == 0 && rr < IK_D) slot_outs[((size_t)d_tok_idx[base_p + 0] * IK_NU + d_tok_slot[base_p + 0]) * IK_D + rr] = a0;
            if (nt > 1) {
                a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 16);
                if (h == 0 && rr < IK_D) slot_outs[((size_t)d_tok_idx[base_p + 1] * IK_NU + d_tok_slot[base_p + 1]) * IK_D + rr] = a1;
            }
            if (nt > 2) {
                a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, 16);
                if (h == 0 && rr < IK_D) slot_outs[((size_t)d_tok_idx[base_p + 2] * IK_NU + d_tok_slot[base_p + 2]) * IK_D + rr] = a2;
            }
            if (nt > 3) {
                a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, 16);
                if (h == 0 && rr < IK_D) slot_outs[((size_t)d_tok_idx[base_p + 3] * IK_NU + d_tok_slot[base_p + 3]) * IK_D + rr] = a3;
            }
        }
    }
#endif
}

/* ---------------------------------------------------------------- DSpark draft head on the GPU (k09-inkling)
   The 3-layer block drafter of thinkingmachines/Inkling-2-Mini mtp.safetensors (dflash GGUF), the same math as
   inkling2_dspark.c: drafts only, so its numerics need not match the CPU drafter (the verify pass decides). */
extern "C" __global__ void k_ds_mix(const float* __restrict__ feats, float w0, float w1, float w2, float w3,
                                    int T, float* __restrict__ out) {
    int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || i >= IK_D) return;
    const float* f = feats + (size_t)t * 4 * IK_D;
    out[(size_t)t * IK_D + i] = w0 * f[i] + w1 * f[IK_D + i] + w2 * f[2 * IK_D + i] + w3 * f[3 * IK_D + i];
}

extern "C" __global__ void k_ds_rope(float* __restrict__ x, int nh, int rows, int pos0) {
    int r = blockIdx.x / nh, h = blockIdx.x % nh, j = threadIdx.x;
    if (r >= rows || j >= IK_HD / 2) return;
    float* v = x + ((size_t)r * nh + h) * IK_HD;
    float ang = (float)(pos0 + r) * powf(1000000.0f, -2.0f * (float)j / (float)IK_HD);
    float s, c;
    sincosf(ang, &s, &c);
    float a = v[j], b = v[j + IK_HD / 2];
    v[j] = a * c - b * s;
    v[j + IK_HD / 2] = a * s + b * c;
}

extern "C" __global__ void k_ds_kv_store(const float* __restrict__ k, const float* __restrict__ v,
                                         uint16_t* __restrict__ ck, uint16_t* __restrict__ cv, int p0, int ring) {
    int t = blockIdx.x;
    int pos = p0 + t;
    size_t slot = (size_t)(ring > 0 ? pos % ring : pos);
    for (int i = threadIdx.x; i < IK_GQADIM; i += blockDim.x) {
        ck[slot * IK_GQADIM + i] = d_f2h(k[(size_t)t * IK_GQADIM + i]);
        cv[slot * IK_GQADIM + i] = d_f2h(v[(size_t)t * IK_GQADIM + i]);
    }
}

/* non-causal block attention: 8 block queries over the cached keys [k_start, pos0) and the 8 block keys.
   One block of 4 warps per (query row, head); each lane holds 4 of the 128 dims. */
extern "C" __global__ void k_ds_attn(const float* __restrict__ q, const float* __restrict__ kb,
                                     const float* __restrict__ vb, const uint16_t* __restrict__ ck,
                                     const uint16_t* __restrict__ cv, int k_start, int pos0, int ring,
                                     float* __restrict__ out) {
    int i = blockIdx.x / IK_NH, h = blockIdx.x % IK_NH, kh = h / (IK_NH / IK_NKV);
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31, c0 = lane * 4;
    const float* qv = q + ((size_t)i * IK_NH + h) * IK_HD + c0;
    float q0 = qv[0], q1 = qv[1], q2 = qv[2], q3 = qv[3];
    const float scale = 0.08838834764831845f;   /* 1/sqrt(128) */
    float m = -1e30f, den = 0.f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    int npast = pos0 - k_start;
    int nkeys = npast + 8;
    for (int idx = w; idx < nkeys; idx += 4) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (idx < npast) {
            int kp = k_start + idx;
            size_t off = (size_t)(ring > 0 ? kp % ring : kp) * IK_GQADIM + kh * IK_HD + c0;
            k0 = d_h2f(ck[off]); k1 = d_h2f(ck[off + 1]); k2 = d_h2f(ck[off + 2]); k3 = d_h2f(ck[off + 3]);
            v0 = d_h2f(cv[off]); v1 = d_h2f(cv[off + 1]); v2 = d_h2f(cv[off + 2]); v3 = d_h2f(cv[off + 3]);
        } else {
            size_t off = (size_t)(idx - npast) * IK_GQADIM + kh * IK_HD + c0;
            k0 = kb[off]; k1 = kb[off + 1]; k2 = kb[off + 2]; k3 = kb[off + 3];
            v0 = vb[off]; v1 = vb[off + 1]; v2 = vb[off + 2]; v3 = vb[off + 3];
        }
        float s = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3) * scale;
        float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
        den = den * eo + en;
        o0 = o0 * eo + en * v0; o1 = o1 * eo + en * v1; o2 = o2 * eo + en * v2; o3 = o3 * eo + en * v3;
        m = mn;
    }
    __shared__ float sm_m[4], sm_d[4], sm_o[4][IK_HD];
    if (lane == 0) { sm_m[w] = m; sm_d[w] = den; }
    sm_o[w][c0] = o0; sm_o[w][c0 + 1] = o1; sm_o[w][c0 + 2] = o2; sm_o[w][c0 + 3] = o3;
    __syncthreads();
    if (w == 0) {
        float M = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float Dn = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int ww = 0; ww < 4; ww++) {
            float f = __expf(sm_m[ww] - M);
            Dn += sm_d[ww] * f;
            a0 += sm_o[ww][c0] * f; a1 += sm_o[ww][c0 + 1] * f; a2 += sm_o[ww][c0 + 2] * f; a3 += sm_o[ww][c0 + 3] * f;
        }
        float inv = 1.0f / Dn;
        float* ov = out + ((size_t)i * IK_NH + h) * IK_HD + c0;
        ov[0] = a0 * inv; ov[1] = a1 * inv; ov[2] = a2 * inv; ov[3] = a3 * inv;
    }
}

/* P4: activations as int8 with one step per 256 values (the K-quant experts' grouped kernel): block (256 threads) per
   (256-value block, token); step = amax / 127, codes rounded to nearest */
extern "C" __global__ void k_quant_ab256(const float* __restrict__ x, int K, int8_t* __restrict__ q, float* __restrict__ st) {
    int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    float v = x[(size_t)t * K + b * 256 + i];
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, o));
    __shared__ float sm[8];
    if ((i & 31) == 0) sm[i >> 5] = a;
    __syncthreads();
    float m = sm[0];
    for (int w = 1; w < 8; w++) m = fmaxf(m, sm[w]);
    float d = m / 127.0f;
    float id = d > 0.f ? 1.0f / d : 0.f;
    q[(size_t)t * K + b * 256 + i] = (int8_t)__float2int_rn(v * id);
    if (i == 0) st[(size_t)t * (K / 256) + b] = d;
}

extern "C" __global__ void k_ds_silu_mul(float* __restrict__ g, const float* __restrict__ u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float a = g[i]; g[i] = (a / (1.0f + __expf(-a))) * u[i]; }
}

/* y = a + b (+ c when c is set) */
extern "C" __global__ void k_ds_add(float* __restrict__ y, const float* __restrict__ a, const float* __restrict__ b,
                                    const float* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i] + (c ? c[i] : 0.f);
}

/* rows 1..7 of the block = the mask embedding */
extern "C" __global__ void k_ds_fill_mask(float* __restrict__ h, const float* __restrict__ mask) {
    int r = blockIdx.y + 1, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < IK_D) h[(size_t)r * IK_D + i] = mask[i];
}

/* joint input [state 256 | markov_w1[prev] 256 | hidden row 2304 | ctx_last 2304] */
extern "C" __global__ void k_ds_markov_in(float* __restrict__ jin, const float* __restrict__ state,
                                          const uint16_t* __restrict__ w1, const int* __restrict__ prev,
                                          const float* __restrict__ row, const float* __restrict__ ctx_last) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 256) jin[i] = state[i];
    else if (i < 512) jin[i] = d_bf16(w1[(size_t)prev[0] * 256 + (i - 256)]);
    else if (i < 512 + IK_D) jin[i] = row[i - 512];
    else if (i < 512 + 2 * IK_D) jin[i] = ctx_last[i - 512 - IK_D];
}

extern "C" __global__ void k_ds_markov_upd(float* __restrict__ jo, const float* __restrict__ bias,
                                           float* __restrict__ state) {
    int j = threadIdx.x;
    if (j >= 256) return;
    float g = 1.0f / (1.0f + __expf(-(jo[j] + bias[j])));
    float cand = tanhf(jo[256 + j] + bias[256 + j]);
    state[j] = cand + g * (state[j] - cand);
    jo[512 + j] = tanhf(jo[512 + j] + bias[512 + j]);
}

extern "C" __global__ void k_ds_take(const IkTop2* __restrict__ res, int* __restrict__ prev, int* __restrict__ toks,
                                     int i) {
    if (threadIdx.x == 0) { prev[0] = res->tok; toks[i] = res->tok; }
}

/* ================================================================
 * PART 2: Pure C11 Host Orchestration (#else) â€” compiled with gcc -x c
 * ================================================================ */
#else

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifdef IK_HIP_HOST
#include "inkling2_hip_host.h"     /* the CUDA runtime and driver names of this part on HIP (AMD) */
#else
#include <cuda.h>
#include <cuda_runtime_api.h>
#define IK_DEVPROP struct cudaDeviceProp
#endif
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* every failed CUDA allocation/copy call is named on stderr with its source line and size (the first 40), so a failure
   that only shows up later as a sticky "invalid argument" or "the state copy failed" can be traced to its call */
static int g_cuda_fail_n = 0;
static cudaError_t ik_cuda_note(cudaError_t e, const char* what, size_t sz, int line) {
    if (e != cudaSuccess && g_cuda_fail_n++ < 40) {
        int dev = -1;
        size_t f = 0, t = 0;
        cudaGetDevice(&dev);
        cudaMemGetInfo(&f, &t);
        fprintf(stderr, "inkling2_gpu: %s(%zu bytes) failed at line %d on device %d (free %.1f / %.1f MiB): %s\n",
                what, sz, line, dev, f / 1048576.0, t / 1048576.0, cudaGetErrorString(e));
    }
    return e;
}
static inline cudaError_t ik_cudaMalloc(void** p, size_t n, int line) { return ik_cuda_note(cudaMalloc(p, n), "cudaMalloc", n, line); }
static inline cudaError_t ik_cudaMemset(void* p, int v, size_t n, int line) { return ik_cuda_note(cudaMemset(p, v, n), "cudaMemset", n, line); }
static inline cudaError_t ik_cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t st, int line) { return ik_cuda_note(cudaMemsetAsync(p, v, n, st), "cudaMemsetAsync", n, line); }
static inline cudaError_t ik_cudaMemcpy(void* d, const void* s, size_t n, enum cudaMemcpyKind k, int line) { return ik_cuda_note(cudaMemcpy(d, s, n, k), "cudaMemcpy", n, line); }
static inline cudaError_t ik_cudaMemcpyAsync(void* d, const void* s, size_t n, enum cudaMemcpyKind k, cudaStream_t st, int line) { return ik_cuda_note(cudaMemcpyAsync(d, s, n, k, st), "cudaMemcpyAsync", n, line); }
static inline cudaError_t ik_cudaHostAlloc(void** p, size_t n, unsigned int fl, int line) { return ik_cuda_note(cudaHostAlloc(p, n, fl), "cudaHostAlloc", n, line); }
#define cudaMalloc(p, n) ik_cudaMalloc((void**)(p), (n), __LINE__)
#define cudaMemset(p, v, n) ik_cudaMemset((p), (v), (n), __LINE__)
#define cudaMemsetAsync(p, v, n, st) ik_cudaMemsetAsync((p), (v), (n), (st), __LINE__)
#define cudaMemcpy(d, s, n, k) ik_cudaMemcpy((d), (s), (n), (k), __LINE__)
#define cudaMemcpyAsync(d, s, n, k, st) ik_cudaMemcpyAsync((d), (s), (n), (k), (st), __LINE__)
#define cudaHostAlloc(p, n, fl) ik_cudaHostAlloc((void**)(p), (n), (fl), __LINE__)
#include <float.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <pthread.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "inkling2_gpu: CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    return -1; } } while (0)

#define CKV(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "inkling2_gpu: CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    } } while (0)

typedef CUresult (CUDAAPI *pfn_cuModuleLoadData)(CUmodule*, const void*);
typedef CUresult (CUDAAPI *pfn_cuModuleUnload)(CUmodule);
typedef CUresult (CUDAAPI *pfn_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
typedef CUresult (CUDAAPI *pfn_cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                               unsigned int, unsigned int, unsigned int,
                                               unsigned int, CUstream, void**, void**);

static void* g_libcuda = NULL;
static pfn_cuModuleLoadData    fn_cuModuleLoadData    = NULL;
static pfn_cuModuleUnload      fn_cuModuleUnload      = NULL;
static pfn_cuModuleGetFunction fn_cuModuleGetFunction = NULL;
static pfn_cuLaunchKernel      fn_cuLaunchKernel      = NULL;
typedef CUresult (CUDAAPI *pfn_cuFuncGetAttribute)(int*, CUfunction_attribute, CUfunction);
static pfn_cuFuncGetAttribute  fn_cuFuncGetAttribute  = NULL;

static int load_cuda_driver_api(void) {
    if (fn_cuLaunchKernel) return 0;
#ifdef IK_HIP_HOST
    fn_cuModuleLoadData = hipModuleLoadData;
    fn_cuModuleUnload = hipModuleUnload;
    fn_cuModuleGetFunction = hipModuleGetFunction;
    fn_cuLaunchKernel = hipModuleLaunchKernel;
    fn_cuFuncGetAttribute = NULL;                   /* no PTX version on AMD: the sm_80 MMA kernels stay off */
    return 0;
#endif
    g_libcuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_GLOBAL);
    if (!g_libcuda) g_libcuda = dlopen("libcuda.so", RTLD_LAZY | RTLD_GLOBAL);
    if (!g_libcuda) { fprintf(stderr, "inkling2_gpu: dlopen libcuda.so.1 failed\n"); return -1; }
    fn_cuModuleLoadData    = (pfn_cuModuleLoadData)dlsym(g_libcuda, "cuModuleLoadData");
    fn_cuModuleUnload      = (pfn_cuModuleUnload)dlsym(g_libcuda, "cuModuleUnload");
    fn_cuModuleGetFunction = (pfn_cuModuleGetFunction)dlsym(g_libcuda, "cuModuleGetFunction");
    fn_cuLaunchKernel      = (pfn_cuLaunchKernel)dlsym(g_libcuda, "cuLaunchKernel");
    fn_cuFuncGetAttribute  = (pfn_cuFuncGetAttribute)dlsym(g_libcuda, "cuFuncGetAttribute");
    if (!fn_cuModuleLoadData || !fn_cuModuleGetFunction || !fn_cuLaunchKernel) {
        fprintf(stderr, "inkling2_gpu: dlsym CUDA driver symbols failed\n");
        return -1;
    }
    return 0;
}

/* KINDI_INKLING_TRACE=1: every launch waits for its kernel and logs its name, grid, block and time (stderr), so a
   kernel that does not finish is the last one named */
static int g_trace = -1;
static CUfunction g_trace_fn[256];
static const char* g_trace_name[256];
static int g_trace_n = 0;
static long long g_launch_n = 0;      /* launches and host time spent launching (ik_gpu_launch_stats) */
static double g_launch_ms = 0.0;
static _Thread_local int g_prefill_worker, g_prefill_launch_failed;

static void kl_trace_name(CUfunction fn, const char* name) {
    if (g_trace_n < 256) { g_trace_fn[g_trace_n] = fn; g_trace_name[g_trace_n] = name; g_trace_n++; }
}

static inline void kl_launch(CUfunction fn, unsigned int gx, unsigned int gy, unsigned int gz,
                             unsigned int bx, unsigned int by, unsigned int bz,
                             cudaStream_t st, void** args) {
    if (gx == 0 || gy == 0 || gz == 0) return;
    if (g_trace < 0) { const char* e = getenv("KINDI_INKLING_TRACE"); g_trace = (e && *e && *e != '0'); }
    const char* name = "?";
    struct timespec t0, t1;
    if (g_trace) {
        for (int i = 0; i < g_trace_n; i++) if (g_trace_fn[i] == fn) { name = g_trace_name[i]; break; }
        fprintf(stderr, "[ik trace] %s grid %u,%u,%u block %u,%u,%u: earlier work ...", name, gx, gy, gz, bx, by, bz);
        fflush(stderr);
        cudaStreamSynchronize(st);
        fprintf(stderr, " done; kernel ...");
        fflush(stderr);
        clock_gettime(CLOCK_MONOTONIC, &t0);
    }
    struct timespec l0, l1;
    clock_gettime(CLOCK_MONOTONIC, &l0);
    CUresult r = fn_cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, (CUstream)st, args, NULL);
    clock_gettime(CLOCK_MONOTONIC, &l1);
    if (!g_prefill_worker) {
        g_launch_n++;
        g_launch_ms += (l1.tv_sec - l0.tv_sec) * 1e3 + (l1.tv_nsec - l0.tv_nsec) / 1e6;
    }
    if (r != CUDA_SUCCESS) {
        if (g_prefill_worker) g_prefill_launch_failed = 1;
        fprintf(stderr, "inkling2_gpu: cuLaunchKernel failed with CUresult=%d\n", (int)r);
    }
    if (g_trace) {
        cudaError_t ce = cudaStreamSynchronize(st);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        fprintf(stderr, " %.3f ms%s%s\n", (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6,
                ce == cudaSuccess ? "" : " ERROR ", ce == cudaSuccess ? "" : cudaGetErrorString(ce));
    }
}

#define IK_MV_TMAX 8              /* (= MV_TMAX of the device section) */
/* tokens per forward call, set before ik_gpu_init (ik_gpu_set_max_batch: the caller sizes it to the card's free memory);
   IK_MAXB is the most it can be */
static int g_maxb = IK_MAXB;
int ik_gpu_set_max_batch(int maxb) {
    if (maxb < 16 || maxb > IK_MAXB) return -1;
    g_maxb = maxb;
    return 0;
}
#define CONV_TT_H 16              /* (= CONV_TT of the device section) */
#define ATT_NSPLIT_H 32           /* (= ATT_NSPLIT of the device section) */
/* KINDI_INKLING_MV=0: the 0.9 kernels for small T (A/B); read once at the first launch helper call */
static int g_mv_off = -1;
static int g_mma_off = 0;          /* KINDI_INKLING_MMA=0: prompt chunks on the dp4a kernels (A/B) */
/* Q4_0 matrices at small T, per card (ik_gpu_set_q4mv, from inkling2_gpu.q4mv_modes): 0 k_q4g16_mm, 1 k_q4g16_mv,
   2 its fp32 form (test only). Unset (an older caller) keeps k_q4g16_mm. */
static int g_q4mv_dev[IK_MAX_DEV];
static int g_q8_mma_pipeline = 0;
static int g_mvm_off = 0;          /* KINDI_INKLING_MVM=0: one launch per matvec instead of k_q8g16_mv_multi (A/B) */
static int g_q8_single = 0;
static int g_f32t_off = 0;         /* KINDI_INKLING_F32T=0: prompt chunks' fp32 products on k_f32_mm16 (A/B) */
static int g_q5q_on = 1;           /* KINDI_INKLING_Q5Q=0: Q5_K decode experts on float activations (A/B) */
static int g_bucketp_off = 0;      /* KINDI_INKLING_BUCKETP=0: decode buckets on k_bucket_moe (A/B) */
static int g_prompt_bucket = 0;   /* KINDI_INKLING_PROMPT_BUCKET=1: parallel prompt routing on Kepler */
static int g_local_expert_parity = 0;
static int g_mix3_off = 0;         /* KINDI_INKLING_MIX3=0: decode k_mix on k_mix2 (A/B) */
static int g_atts_swa = 1;         /* KINDI_INKLING_ATTS_SWA=0: the sliding-window layers keep k_attn_table (A/B) */
static int g_cross_batch = 0;     /* KINDI_INKLING_CROSS_BATCH=1: batch staged multi-GPU state copies */
static int g_expert_q5 = 0;         /* KINDI_INKLING_EXPERT_Q5=1: also stripe Q5_K/Q8 experts */
static int g_bucket_one = 0;
static int g_expert_exact = 0;      /* KINDI_INKLING_EXPERT_EXACT=1: merge slots in original route order */
#define IK_EXPERT_COPY_EVENTS 128
static int g_expert_pipeline = 0;
static int g_expert_pipeline_copy_stream = 0;
static int g_expert_parallel = 0; /* KINDI_INKLING_EXPERT_PARALLEL=1: stripe resident NVFP4 experts */
static int g_moe_blas_unpack4 = 0;
static int g_moe_blas_prune = 0;
static int g_moe_blas_order = 0;  /* KINDI_INKLING_MOE_BATCH_ORDER=1: group experts by token count */
static int g_dense_blas = 0;      /* KINDI_INKLING_DENSE_BLAS=1: FP32 Kepler prompt projections */
static int g_moe_blas = 0;        /* KINDI_INKLING_MOE_BLAS=1: bounded FP32 batched experts on Kepler */
static int g_moe_dn_cuda = 0;     /* KINDI_INKLING_MOE_DN_CUDA=1: tiled Kepler expert down prefill */
static int g_moe_gu_cuda = 0;     /* KINDI_INKLING_MOE_GU_CUDA=1: tiled Kepler gate/up prefill */
static int g_decode_peer_reduce = 0;
static int g_decode_reclaim = 0; /* KINDI_INKLING_DECODE_RECLAIM=1: reuse prompt scratch VRAM for peer decoding */
static int g_decode_reclaim_int8 = 0;
static int g_decode_parallel = 0; /* KINDI_INKLING_DECODE_PARALLEL=1: split one-token global attention */
static int g_prefill_mirror = 0;  /* KINDI_INKLING_PREFILL_MIRROR=1 */
static int g_attn_parallel = 0;   /* KINDI_INKLING_ATTN_PARALLEL=1: both cards process each late key range */
static int g_swa_blas_panel = 0;  /* KINDI_INKLING_SWA_BLAS=512 or 1024 */
static int g_swa_rel_blas = 0;    /* KINDI_INKLING_SWA_REL_BLAS=1 */
static int g_swa_trim_padding = 0;
static int g_attn_blas = 0;       /* KINDI_INKLING_ATTN_BLAS=1: blocked FP32 Kepler attention */
static int g_attn_blas_early = 0;
static int g_attn_blas_local_scores = 0;
static int g_attn_tile = 0;       /* KINDI_INKLING_ATTN_TILE=1: late Kepler full attention */
static int g_attn_gqa_tile = 0;   /* KINDI_INKLING_ATTN_GQA=8 or 16: shared KV tiles for decode */
static int g_attn_gqa_short = 0;  /* Use shared KV with the ordinary 32-range decode partition. */
static int g_attn_lookahead = 0;
static int g_swa_prefill_prefetch = 0;
static int g_attn_setup_graph = 0;
static int g_ffn_setup_graph = 0;
static int g_swa_prefill_peer = 0;
static int g_attn_fast_split = 0; /* KINDI_INKLING_ATTN_FAST_SPLIT=1: Kepler decode partition sizes */
static int g_attn_swa_splits = 0;  /* explicit single-token sliding-window range count */
static int g_attn_fast_exp = 0;   /* KINDI_INKLING_ATTN_FAST_EXP=1: experimental Kepler prompt softmax */
static int g_atts_off = 0;         /* KINDI_INKLING_ATTS=0: global layers' decode attention on k_attn_table (A/B) */
static int g_cta_off = 0;          /* KINDI_INKLING_CTA=0: prompt chunks on the per-token kernels (loop gates, short conv, f32 matmul; A/B) */
static void mv_init(void) {
    { const char* e = getenv("KINDI_INKLING_Q8_SINGLE"); int mode = e ? atoi(e) : 0;
      g_q8_single = (mode >= 1 && mode <= 4) ? mode : 0; }
    if (g_mv_off < 0) { const char* e = getenv("KINDI_INKLING_MV"); g_mv_off = (e && *e == '0') ? 1 : 0; }
    { const char* e = getenv("KINDI_INKLING_MMA"); g_mma_off = (e && *e == '0') ? 1 : 0; }
    { const char* e = getenv("KINDI_INKLING_Q8_MMA_PIPELINE"); g_q8_mma_pipeline = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_MVM"); g_mvm_off = (e && *e == '0') ? 1 : 0; }
    { const char* e = getenv("KINDI_INKLING_CTA"); g_cta_off = (e && *e == '0') ? 1 : 0; }
    { const char* e = getenv("KINDI_INKLING_CROSS_BATCH"); g_cross_batch = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_EXPERT_Q5"); g_expert_q5 = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_EXPERT_EXACT"); g_expert_exact = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_BUCKET_ONE"); g_bucket_one = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_EXPERT_PIPELINE"); g_expert_pipeline = e ? atoi(e) : 0; }
    { const char* e = getenv("KINDI_INKLING_EXPERT_COPY_STREAM"); g_expert_pipeline_copy_stream = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_EXPERT_PARALLEL"); g_expert_parallel = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_MOE_UNPACK4"); g_moe_blas_unpack4 = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_MOE_PRUNE"); g_moe_blas_prune = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_MOE_BATCH_ORDER"); g_moe_blas_order = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_DENSE_BLAS"); g_dense_blas = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_MOE_BLAS"); g_moe_blas = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_MOE_DN_CUDA"); g_moe_dn_cuda = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_MOE_GU_CUDA"); g_moe_gu_cuda = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_DECODE_PEER_REDUCE"); g_decode_peer_reduce = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_DECODE_RECLAIM"); g_decode_reclaim = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_DECODE_RECLAIM_INT8"); g_decode_reclaim_int8 = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_DECODE_PARALLEL"); g_decode_parallel = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_PREFILL_MIRROR"); g_prefill_mirror = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_ATTN_PARALLEL"); g_attn_parallel = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_SWA_BLAS"); g_swa_blas_panel = e ? atoi(e) : 0; }
    { const char* e = getenv("KINDI_INKLING_SWA_REL_BLAS"); g_swa_rel_blas = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_SWA_TRIM_PADDING"); g_swa_trim_padding = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_ATTN_BLAS"); g_attn_blas = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_ATTN_BLAS_EARLY"); g_attn_blas_early = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_ATTN_BLAS_LOCAL_SCORES"); g_attn_blas_local_scores = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_ATTN_TILE"); g_attn_tile = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_ATTN_GQA"); g_attn_gqa_tile = e ? atoi(e) : 0; }
    { const char* e = getenv("KINDI_INKLING_ATTN_GQA_SHORT"); g_attn_gqa_short = e ? atoi(e) : 0; }
    { const char* e = getenv("KINDI_INKLING_ATTN_SWA_DECODE_SPLITS"); int n = e ? atoi(e) : 0;
      g_attn_swa_splits = n == 4 || n == 8 || n == 16 || n == 32 || n == 64 ? n : 0; }
    { const char* e = getenv("KINDI_INKLING_ATTN_LOOKAHEAD"); g_attn_lookahead = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_SWA_PREFILL_PREFETCH"); g_swa_prefill_prefetch = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_ATTN_SETUP_GRAPH"); g_attn_setup_graph = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_FFN_SETUP_GRAPH"); g_ffn_setup_graph = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_SWA_PREFILL_PEER"); g_swa_prefill_peer = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_ATTN_FAST_SPLIT"); g_attn_fast_split = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_ATTN_FAST_EXP"); g_attn_fast_exp = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_ATTS"); g_atts_off = (e && *e == '0') ? 1 : 0; }
    { const char* e = getenv("KINDI_INKLING_ATTS_SWA"); g_atts_swa = (e && *e == '0') ? 0 : 1; }
    { const char* e = getenv("KINDI_INKLING_MIX3"); g_mix3_off = (e && *e == '0') ? 1 : 0; }
    { const char* e = getenv("KINDI_INKLING_BUCKETP"); g_bucketp_off = (e && *e == '0') ? 1 : 0; }
    { const char* e = getenv("KINDI_INKLING_PROMPT_BUCKET"); g_prompt_bucket = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_LOCAL_EXPERT_PARITY"); g_local_expert_parity = (e && *e == '1'); }
    { const char* e = getenv("KINDI_INKLING_Q5Q"); g_q5q_on = (e && *e == '0') ? 0 : 1; }
    { const char* e = getenv("KINDI_INKLING_F32T"); g_f32t_off = (e && *e == '0') ? 1 : 0; }
}

typedef enum {
    FN_REPACK_Q8 = 0,
    FN_REPACK_NVFP4,
    FN_REPACK_Q4,
    FN_REPACK_IQ2XXS,
    FN_REPACK_IQ2XS,
    FN_QUANT_Q8,
    FN_Q8G16_MM,
    FN_Q8G16_UNPACK_BLAS,
    FN_Q4G16_MM,
    FN_F32_MM,
    FN_BF16_MM,
    FN_BUCKET_MOE,
    FN_BUCKET_PROMPT_HISTOGRAM,
    FN_BUCKET_MASK_RESIDENT_SHARD,
    FN_BUCKET_PROMPT_PREFIX,
    FN_BUCKET_PROMPT_SCATTER,
    FN_NVFP4_GU,
    FN_NVFP4_DN,
    FN_NVFP4_GU_SHARED_LUT,
    FN_NVFP4_DN_SHARED_LUT,
    FN_NVFP4_GU_SINGLE,
    FN_NVFP4_GU_PAIRED,
    FN_NVFP4_DN_SINGLE,
    FN_Q5K_GU,
    FN_Q5K_GU_PAIRED,
    FN_Q5K_GU_CUDA,
    FN_Q8_DN_CUDA,
    FN_NVFP4_DN_CUDA,
    FN_MOE_BLAS_UNPACK,
    FN_MOE_BLAS_UNPACK4,
    FN_MOE_BLAS_GATHER,
    FN_MOE_BLAS_SCATTER,
    FN_NVFP4_GU_CUDA,
    FN_Q8_DN,
    FN_IQ2XXS_GU,
    FN_IQ2XXS_DN,
    FN_IQ2XS_GU,
    FN_IQ2XS_DN,
    FN_RMSNORM,
    FN_MIX,
    FN_SPLIT3,
    FN_CTRL_CONCAT,
    FN_CTRL_APPLY,
    FN_CTRL_APPLY_PRE,
    FN_CONVOLVE,
    FN_ROLLBACK_CONV,
    FN_CLIP_KV,
    FN_ATTN_TABLE, FN_ATTN_SWA_PREFILL_PREFETCH,
    FN_ATTN_SWA_PREFILL_PEER, FN_ATTN_SWA_PREFILL_GATE,
    FN_ATTN_TABLE_FAST_EXP,
    FN_ATTN_TILE,
    FN_ATTN_BLAS_Q,
    FN_ATTN_BLAS_KV,
    FN_ATTN_BLAS_SOFTMAX,
    FN_ATTN_BLAS_SOFTMAX_LOCAL,
    FN_ATTN_BLAS_RESCALE,
    FN_ATTN_BLAS_FINISH,
    FN_ATTN_BLAS_MERGE,
    FN_RESIDUAL,
    FN_ROUTE_TOPK,
    FN_MOE_REDUCE,
    FN_MOE_REDUCE_SHARD,
    FN_MOE_PACK_PEER,
    FN_MOE_REDUCE_PEER,
    FN_SOFTCAP,
    FN_TOP2_S1,
    FN_TOP2_S2,
    FN_DS_MIX,
    FN_DS_ROPE,
    FN_DS_KV_STORE,
    FN_DS_ATTN,
    FN_DS_SILU_MUL,
    FN_CTRL_APPLY_T,
    FN_QUANT_AB256,
    FN_CONV_HALO,
    FN_CONV_TILES,
    FN_F32_MM16,
    FN_ATTN_SPLIT,
    FN_ATTN_FAST4,
    FN_ATTN_FAST8,
    FN_ATTN_FAST16,
    FN_ATTN_FAST32,
    FN_ATTN_FAST64,
    FN_ATTN_FAST64_LOOKAHEAD,
    FN_ATTN_REDUCE_PEER,
    FN_ATTN_MERGE_PEER,
    FN_ATTN_DECODE_SPAN,
    FN_ATTN_DECODE_SPAN_LOOKAHEAD, FN_PACK_OLD_KV_INT8, FN_ATTN_DECODE_SPAN_INT8,
    FN_ATTN_DECODE_SPAN_INT8_ALIGNED, FN_ATTN_DECODE_SPAN_INT8_HEAD_MAJOR,
    FN_ATTN_GQA8,
    FN_ATTN_GQA16,
    FN_ATTN_GQA8_SHORT,
    FN_ATTN_GQA16_SHORT,
    FN_ATTN_COMBINE4,
    FN_ATTN_COMBINE8,
    FN_ATTN_COMBINE16,
    FN_ATTN_COMBINE64,
    FN_ATTN_COMBINE,
    FN_MIX_PART,
    FN_MIX_OUT,
    FN_F32_GEMM_T,
    FN_F32_GEMM_S,
    FN_XT_SITU_Q,
    FN_BUCKET_P, FN_BUCKET_ONE,
    FN_Q5K_GU_Q,
    FN_DS_ADD,
    FN_DS_FILL_MASK,
    FN_DS_MARKOV_IN,
    FN_DS_MARKOV_UPD,
    FN_DS_TAKE,
    FN_Q8_GU,
    FN_Q8_MV,
    FN_Q8_MV_SINGLE,
    FN_Q8_MV_STREAM_WEIGHTS,
    FN_Q8_MV_STREAM2_WEIGHTS,
    FN_Q8_MV_BYTEFLOAT,
    FN_Q8_MV_MULTI,
    FN_Q8_MV_MULTI_SINGLE,
    FN_Q8_MV_MULTI_STREAM_WEIGHTS,
    FN_Q8_MV_MULTI_STREAM2_WEIGHTS,
    FN_Q8_MV_MULTI_BYTEFLOAT,
    FN_F32_MV,
    FN_BF16_MV,
    FN_MIX2,
    FN_CTRL_APPLY2,
    FN_Q8_MMA,
    FN_Q8_MMA_PIPELINE,
    FN_DF2_CONV,
    FN_DF2_ROPE,
    FN_DF2_ATTN,
    FN_DF2_TOPK,
    FN_DF2_SELECT,
    FN_Q4_MV,
    FN_Q4_MV_SINGLE,
    FN_Q4_MV_F32,
    FN_Q4_MV_SINGLE_F32,
    FN_SLOT_LOOKUP,
    FN_SLOT_FILL,
    FN_HC_BIND_LIVE,
    FN_COUNT
} IkKernelId;

static const char* k_kernel_names[FN_COUNT] = {
    "k_repack_q8_to_g16",
    "k_repack_nvfp4_to_g16",
    "k_repack_q4_to_g16",
    "k_repack_iq2xxs128",
    "k_repack_iq2xs128",
    "k_quant_q8",
    "k_q8g16_mm",
    "k_q8g16_unpack_blas",
    "k_q4g16_mm",
    "k_f32_mm",
    "k_bf16_mm",
    "k_bucket_moe",
    "k_bucket_prompt_histogram",
    "k_bucket_mask_resident_shard",
    "k_bucket_prompt_prefix",
    "k_bucket_prompt_scatter",
    "k_nvfp4g16_moe_gu",
    "k_nvfp4g16_moe_dn",
    "k_nvfp4g16_moe_gu_shared_lut",
    "k_nvfp4g16_moe_dn_shared_lut",
    "k_nvfp4g16_moe_gu_single",
    "k_nvfp4g16_moe_gu_paired",
    "k_nvfp4g16_moe_dn_single",
    "k_q5k_moe_gu",
    "k_q5k_moe_gu_paired",
    "k_q5k_moe_gu_cuda",
    "k_q8_moe_dn_cuda",
    "k_nvfp4_moe_dn_cuda",
    "k_moe_blas_unpack",
    "k_moe_blas_unpack4",
    "k_moe_blas_gather",
    "k_moe_blas_scatter",
    "k_nvfp4_moe_gu_cuda",
    "k_q8g16_moe_dn",
    "k_iq2xxs128_moe_gu",
    "k_iq2xxs128_moe_dn",
    "k_iq2xs128_moe_gu",
    "k_iq2xs128_moe_dn",
    "k_rmsnorm",
    "k_mix",
    "k_split3",
    "k_ctrl_concat_norm",
    "k_ctrl_apply",
    "k_ctrl_apply_pre",
    "k_convolve",
    "k_rollback_conv",
    "k_clip_vnorm_kvstore",
    "k_attn_table",
    "k_attn_swa_prefill_prefetch",
    "k_attn_swa_prefill_peer",
    "k_attn_swa_prefill_gate",
    "k_attn_table_fast_exp",
    "k_attn_table_kepler_tile",
    "k_attn_blas_q",
    "k_attn_blas_kv",
    "k_attn_blas_softmax",
    "k_attn_blas_softmax_local",
    "k_attn_blas_rescale",
    "k_attn_blas_finish",
    "k_attn_blas_merge",
    "k_residual_add_or_copy",
    "k_route_topk",
    "k_moe_reduce",
    "k_moe_reduce_shard",
    "k_moe_pack_peer",
    "k_moe_reduce_peer",
    "k_softcap",
    "k_top2_stage1",
    "k_top2_stage2",
    "k_ds_mix",
    "k_ds_rope",
    "k_ds_kv_store",
    "k_ds_attn",
    "k_ds_silu_mul",
    "k_ctrl_apply_t",
    "k_quant_ab256",
    "k_conv_halo",
    "k_conv_tiles",
    "k_f32_mm16",
    "k_attn_split",
    "k_attn_split_fast4",
    "k_attn_split_fast8",
    "k_attn_split_fast16",
    "k_attn_split_fast32",
    "k_attn_split_fast64",
    "k_attn_split_fast64_lookahead",
    "k_attn_reduce_peer",
    "k_attn_merge_peer",
    "k_attn_split_decode_span",
    "k_attn_split_decode_span_lookahead",
    "k_pack_old_kv_int8",
    "k_attn_decode_span_int8",
    "k_attn_decode_span_int8_aligned",
    "k_attn_decode_span_int8_head_major",
    "k_attn_gqa_split8",
    "k_attn_gqa_split16",
    "k_attn_gqa_split8_short",
    "k_attn_gqa_split16_short",
    "k_attn_combine4",
    "k_attn_combine8",
    "k_attn_combine16",
    "k_attn_combine64",
    "k_attn_combine",
    "k_mix_part",
    "k_mix_out",
    "k_f32_gemm_t",
    "k_f32_gemm_s",
    "k_xt_situ_q",
    "k_bucket_moe_p",
    "k_bucket_moe_one",
    "k_q5k_moe_gu_q",
    "k_ds_add",
    "k_ds_fill_mask",
    "k_ds_markov_in",
    "k_ds_markov_upd",
    "k_ds_take",
    "k_q8g16_moe_gu",
    "k_q8g16_mv",
    "k_q8g16_mv_single",
    "k_q8g16_mv_stream_weights",
    "k_q8g16_mv_stream2_weights",
    "k_q8g16_mv_bytefloat",
    "k_q8g16_mv_multi",
    "k_q8g16_mv_multi_single",
    "k_q8g16_mv_multi_stream_weights",
    "k_q8g16_mv_multi_stream2_weights",
    "k_q8g16_mv_multi_bytefloat",
    "k_f32_mv",
    "k_bf16_mv",
    "k_mix2",
    "k_ctrl_apply2",
    "k_q8g16_mma",
    "k_q8g16_mma_pipeline",
    "k_df2_conv",
    "k_df2_rope",
    "k_df2_attn",
    "k_df2_topk",
    "k_df2_select",
    "k_q4g16_mv",
    "k_q4g16_mv_single",
    "k_q4g16_mv_f32",
    "k_q4g16_mv_single_f32",
    "k_slot_lookup",
    "k_slot_fill",
    "k_hc_bind_live"
};

typedef int (*ik_cpu_moe_fn)(int il, int ip, int T, const float* x_in, const int* sel, const uint8_t* skip_mask, float* slot_outs);

typedef struct {
    void* ctx;
    int (*forward_step)(void* ctx, int T, const int* toks, const int* poss, float* logits, int need_logits,
                        int* out_tok, float* out_gap);
    int (*qkvg_start)(void* ctx, int ip, int T, const float* in0, const float* in1, const float* in2,
                      const int8_t* xq0, const float* xd0, const int8_t* xq1, const float* xd1,
                      const int8_t* xq2, const float* xd2);
    void (*qkvg_wait)(void* ctx, int ip, int T, float* q, float* k, float* v, float* g, float* r);
    int (*o_start)(void* ctx, int ip, int T, const float* x, const int8_t* xq, const float* xd);
    void (*o_wait)(void* ctx, int ip, int T, float* out);
    int (*moe_start)(void* ctx, int ip, int T, const float* x, const int8_t* xq, const float* xd,
                     const int* sel, const float* wsel, uint8_t* on_gpu_mask);
    void (*moe_wait)(void* ctx, int ip, int T, float* out);
    int (*head_start)(void* ctx, int T, const float* x, const int8_t* xq, const float* xd);
    void (*head_wait)(void* ctx, int T, float* logits);
    void (*reset)(void* ctx);
    void (*on_roll)(void* ctx, int pos);
    int split_q, split_k, split_v, split_g, split_o, split_head;
} IkGpuHooks;

/* ---------------------------------------------------------------- GPU Model State & Upload */
typedef struct {
    int dev;
    int ty;
    int split_off;
    int rows, cols, nb;
    uint16_t* sc;
    int8_t*   qs;
} GpuQ8Mat;

typedef struct GpuPhysLayer {
    GpuQ8Mat wq, wk, wv, wo, wgate, wrel;
    uint16_t *sink_proj, *k_conv_proj, *v_conv_proj;
    float *q_clip, *rel_bias, *rel_clip;
    float *k_conv, *v_conv, *attn_post_conv, *ffn_post_conv;
    float *attn_norm, *q_inp_norm, *k_inp_norm, *v_inp_norm;
    float *attn_res_q, *ffn_res_q, *ffn_norm;
    float *ffn_gate_inp, *exp_bias;
    float *loop_msg_q;
    float *loop_down[4], *loop_gain[4], *loop_forget[4];
    int loop_is_q8;
    GpuQ8Mat loop_down_q8[4], loop_gain_q8[4], loop_forget_q8[4];

    int exp_gu_type, exp_dn_type, has_exp_scale;
    float *d_exp_gu_scale, *d_exp_dn_scale;
    const uint8_t* h_exp_gu_sc[IK_NE];
    const uint8_t* h_exp_gu_qs[IK_NE];
    const uint8_t* h_exp_dn_sc[IK_NE];
    const uint8_t* h_exp_dn_qs[IK_NE];
    const uint8_t* d_exp_gu_sc[IK_NE];
    const uint8_t* d_exp_gu_qs[IK_NE];
    const uint8_t* d_exp_dn_sc[IK_NE];
    const uint8_t* d_exp_dn_qs[IK_NE];
    const uint8_t** d_ptrs_gu_sc;
    const uint8_t** d_ptrs_gu_qs;
    const uint8_t** d_ptrs_dn_sc;
    const uint8_t** d_ptrs_dn_qs;
    uint8_t on_dev[IK_NE];
    int n_resident_experts;
    struct GpuPhysLayer* expert_peer;
    const uint8_t** d_xt_mats;   /* P4: 3 pointers (scales, codes, expert scale) per (expert, part); built on first use */
    const uint8_t** d_xt_mats_q5;   /* Q5_K gate/up (row-major GGUF rows): gate and up per expert (3 per expert) */
    int xt_state;                /* 0 not tried, 1 ready, -1 not supported (types) */
} GpuPhysLayer;

typedef struct {
    uint8_t *gu_sc, *gu_qs, *dn_sc, *dn_qs;
    int cur_ip, cur_e;
    uint64_t last_use;
} DcacheSlot;

typedef struct {
    int n_dev, mode, max_batch;
    int devs[IK_MAX_DEV], cc[IK_MAX_DEV];
    CUmodule cu_mod[IK_MAX_DEV];
    CUfunction fn[IK_MAX_DEV][FN_COUNT];
    cudaStream_t stream[IK_MAX_DEV], xfer_stream[IK_MAX_DEV];
    cudaEvent_t expert_copy_ready[IK_MAX_DEV][IK_EXPERT_COPY_EVENTS];
    int expert_copy_event_count[IK_MAX_DEV], expert_pipeline_disabled;
    uint64_t expert_pipeline_calls, expert_pipeline_bytes;
    cudaEvent_t ev_done[IK_MAX_DEV];
    int ctx_cap;
    int layer_dev[IK_NL_PHYS];

    uint8_t* d_stage[IK_MAX_DEV];
    size_t stage_cap;

    GpuPhysLayer L[IK_NL_PHYS];
    GpuQ8Mat head_shard[IK_MAX_DEV];
    float *d_output_norm, *d_output_res_q;
    int head_dev_pos;

    uint16_t* kv_k[IK_NL_VIRT];
    uint16_t* kv_v[IK_NL_VIRT];
    int kv_cap[IK_NL_VIRT];
    float* d_conv_hist[IK_NL_VIRT];
    float* d_conv_trace[IK_NL_VIRT];
    int trace_active;
    int context_npass, draft_conv_valid;
    uint8_t* draft_conv[IK_MAX_DEV];

    float *cur[IK_MAX_DEV], *pre[IK_MAX_DEV], *bank_out[IK_MAX_DEV], *msg[IK_MAX_DEV];
    float *blk[IK_MAX_DEV][4], *blk_pre[IK_MAX_DEV][4], *bank[IK_MAX_DEV][4];
    float *in0[IK_MAX_DEV], *in1[IK_MAX_DEV], *in2[IK_MAX_DEV], *tmp3[IK_MAX_DEV], *inpsa[IK_MAX_DEV], *ffninp[IK_MAX_DEV];
    float *q[IK_MAX_DEV], *k[IK_MAX_DEV], *v[IK_MAX_DEV], *g[IK_MAX_DEV], *r[IK_MAX_DEV];
    float *sinks[IK_MAX_DEV], *kcp[IK_MAX_DEV], *vcp[IK_MAX_DEV];
    float *attn[IK_MAX_DEV], *o[IK_MAX_DEV], *ffnin[IK_MAX_DEV], *probs[IK_MAX_DEV];
    float *exps_out[IK_MAX_DEV], *moe_h[IK_MAX_DEV];
    float *ctrl_in[IK_MAX_DEV], *ctrl_g[IK_MAX_DEV], *ctrl_gn[IK_MAX_DEV], *ctrl_fg[IK_MAX_DEV];
    int32_t *xq4[IK_MAX_DEV], *xq4_b[IK_MAX_DEV], *xq4_c[IK_MAX_DEV], *hq4[IK_MAX_DEV];
    float *xd[IK_MAX_DEV], *xd_b[IK_MAX_DEV], *xd_c[IK_MAX_DEV], *hd[IK_MAX_DEV];
    int *d_sel[IK_MAX_DEV], *d_uniq_e[IK_MAX_DEV], *d_u_off[IK_MAX_DEV], *d_tok_idx[IK_MAX_DEV], *d_tok_slot[IK_MAX_DEV];
    int* prompt_bucket_scratch[IK_MAX_DEV];
    const void** expert_local_parity_mask[IK_MAX_DEV];
    unsigned int expert_local_parity_calls[IK_MAX_DEV];
    int prompt_bucket_enabled;
    unsigned int prompt_bucket_calls[IK_MAX_DEV];
    int *d_uniq_n[IK_MAX_DEV];
    float *d_wsel[IK_MAX_DEV];
    uint8_t *d_has_cold[IK_MAX_DEV], *d_gpu_mask[IK_MAX_DEV];
    const uint8_t **d_act_gu_sc[IK_MAX_DEV], **d_act_gu_qs[IK_MAX_DEV], **d_act_dn_sc[IK_MAX_DEV], **d_act_dn_qs[IK_MAX_DEV];
    float *d_logits[IK_MAX_DEV];
    IkTop2 *d_top2_blk[IK_MAX_DEV], *d_top2_res[IK_MAX_DEV];

    struct IkMoeBlas* moe_blas[IK_MAX_DEV];
    int dense_blas_failed[IK_MAX_DEV];
    struct IkAttnBlas* attn_blas[IK_MAX_DEV];
    int attn_blas_failed[IK_MAX_DEV], attn_parallel_failed[IK_MAX_DEV];
    int peer_prefix_tokens[IK_NL_VIRT];
    uint64_t peer_prefill_kv_bytes[IK_MAX_DEV];
    int peer_prefill_mirror_calls[IK_MAX_DEV];
    unsigned int swa_prefill_prefetch_calls[IK_MAX_DEV], swa_prefill_peer_calls[IK_MAX_DEV];
    uint16_t* swa_peer_scratch[IK_MAX_DEV];
    cudaEvent_t swa_peer_input_ready[IK_MAX_DEV];
    uint8_t* decode_replica[IK_NL_VIRT];
    int decode_replica_ready, decode_replica_disabled, decode_peer_calls;
    uint8_t* decode_int8_rows[2][IK_NL_VIRT];
    int decode_int8_enabled, decode_int8_valid, decode_int8_aligned;
    int decode_int8_head_major;
    unsigned int decode_int8_head_major_calls[IK_MAX_DEV];
    unsigned int decode_int8_calls[IK_MAX_DEV];
    unsigned int decode_int8_aligned_calls[IK_MAX_DEV];
    int nvfp4_single_mode;
    int nvfp4_gu_warps;
    int nvfp4_dn_warps;
    int q5_single_paired;
    unsigned int q5_paired_calls[IK_MAX_DEV];
    unsigned int nvfp4_single_calls[IK_MAX_DEV];
    unsigned int nvfp4_paired_calls[IK_MAX_DEV];
    unsigned int nvfp4_shared_lut_calls[IK_MAX_DEV];
    unsigned int decode_lookahead_calls[IK_MAX_DEV];
    int decode_reclaimed_workspace, decode_reclaim_count;
    unsigned int q8_single_calls[IK_MAX_DEV];
    int q8_single_mode;
    int attn_swa_decode_splits;
    int moe_blas_failed[IK_MAX_DEV];
    int expert_parallel_calls, expert_q5_calls, expert_exact_calls;
    float route_mass_budget;
    uint64_t route_total_slots, route_skipped_slots;
    int parallel_bucket_calls;
    float* cross_expert[IK_MAX_DEV];
    int* cross_expert_map[IK_MAX_DEV];
    int* h_cross_expert_map;
    unsigned int bucket_one_calls[IK_MAX_DEV];
    int bucket_one;
    float *h_pin_f, *h_pin_exps, *h_pin_logits, *h_pin_wsel, *h_pin_qkv;
    int *h_pin_sel, *h_pin_uniq_n, *h_pin_moe_meta;
    uint8_t *h_pin_cold_flag, *h_pin_gpu_mask;
    IkTop2 *h_pin_top2;

    int use_dcache, n_dcache;
    uint64_t dcache_clock;
    DcacheSlot* dcache;
    uint8_t* d_dcache_slab;
    int use_slot_cache, n_slot_cache;
    uint64_t slot_stride;
    uint8_t* d_slot_slab;
    int* d_slot_key;
    uint64_t* d_slot_lu;
    uint64_t* d_slot_clock;
    uint64_t* d_slot_stats;
    IkSlotCopyJob* d_slot_jobs;
    int* d_slot_njobs;
    const uint8_t*** d_all_live_gu_sc;
    const uint8_t*** d_all_live_gu_qs;
    const uint8_t*** d_all_live_dn_sc;
    const uint8_t*** d_all_live_dn_qs;
    const uint8_t** d_prist_gu_sc;
    const uint8_t** d_prist_gu_qs;
    const uint8_t** d_prist_dn_sc;
    const uint8_t** d_prist_dn_qs;
    uint8_t* d_static_mask;
    uint64_t* d_exp_layout;
    int prefill_stage;
    struct IkHostCap* hc;
    uint8_t* d_static_slab[IK_MAX_DEV];
    void* h_cold_mapped_slab;
    void* h_cold_k20_slab;
    const uint8_t* cold_h_gu_sc[IK_NL_PHYS][IK_NE];
    const uint8_t* cold_h_gu_qs[IK_NL_PHYS][IK_NE];
    const uint8_t* cold_h_dn_sc[IK_NL_PHYS][IK_NE];
    const uint8_t* cold_h_dn_qs[IK_NL_PHYS][IK_NE];
    const uint8_t* cold_d_gu_sc[IK_NL_PHYS][IK_NE];
    const uint8_t* cold_d_gu_qs[IK_NL_PHYS][IK_NE];
    const uint8_t* cold_d_dn_sc[IK_NL_PHYS][IK_NE];
    const uint8_t* cold_d_dn_qs[IK_NL_PHYS][IK_NE];

    int split_q, split_k, split_v, split_g, split_o, split_head;
    int mmap_fd;
    void* mmap_ptr;
    size_t mmap_sz;
    const uint8_t* cpu_tok_embd;
    const float* cpu_tok_norm;
    float* cpu_conv_hist_ptr;
    ik_cpu_moe_fn cpu_moe_fn;
    uint8_t last_moe_mask[IK_MAXB * IK_NU];
    int last_moe_any;
    int dspark_n;
    int dspark_ids[4];
    float* h_dspark_feat;
    uint8_t* h_state;       /* ik_gpu_save_state: conv history + sliding-window KV rings, on the host */
    size_t h_state_sz, h_state_capacity;
    int h_state_pos;
    uint8_t* d_repeat_state[IK_MAX_DEV];  /* prompt-end conv history and sliding-window rings per device */
    int repeat_state_pos, repeat_window;
    struct IkDsGpu* ds;     /* the DSpark drafter on the GPU (ik_gpu_ds_init), or NULL */
    struct IkDf2* df2;      /* the DFlash 2 drafter (ik_gpu_df2_init), or NULL; when set it serves the ik_gpu_ds_* calls */
    int ptx_ver[IK_MAX_DEV];  /* PTX virtual arch of each device's module (86 = compute_86) */
    CUfunction fa_fn[IK_MAX_DEV];   /* the shared tiled prefill attention (pf_core k_fa_h128), set by ik_gpu_set_fa */
    CUfunction xt_sort[IK_MAX_DEV], xt_nv[IK_MAX_DEV], xt_q8[IK_MAX_DEV], xt_q5[IK_MAX_DEV];   /* P4 kernels */
    int8_t* xt_xq256[IK_MAX_DEV];
    float* conv_halo[IK_MAX_DEV];   /* k_conv_halo's saved inputs (prompt chunks) */
    float* att_part[IK_MAX_DEV];    /* k_attn_split's per-range partials (global layers, T <= 8) */
    float* mix_part[IK_MAX_DEV];    /* k_mix_part's per-slice sums (T <= 8) */
    float* xt_xs256[IK_MAX_DEV];
    int *xt_pstart[IK_MAX_DEV], *xt_ptok[IK_MAX_DEV], *xt_pslot[IK_MAX_DEV], *xt_info[IK_MAX_DEV];
    void* xt_tiles[IK_MAX_DEV];
    float *xt_g[IK_MAX_DEV], *xt_u[IK_MAX_DEV];
    int fa_smem[IK_MAX_DEV];         /* its dynamic shared memory (the attribute is set by the caller) */
    int* d_pos[IK_MAX_DEV]; /* the forward's first position, read by the attention kernels (graph-safe) */
    int* h_pos;             /* pinned source of d_pos */
    int inflight;           /* a forward was enqueued and not yet waited for (host input buffers busy) */
    unsigned int prefill_wavefront_jobs, prefill_wavefront_overlaps;
    int graphs_off, all_resident;
    struct IkGraphSlot* graphs;
    struct IkLayerSetupGraph* attn_setup_graphs;
    struct IkLayerSetupGraph* ffn_setup_graphs;
    unsigned int attn_setup_replays[IK_MAX_DEV], ffn_setup_replays[IK_MAX_DEV];
    int layer_setup_graphs_off;
} GpuState;

static inline int lphys(int il) {
    if (il < IK_NL_PHYS) return il;
    return IK_CORE_START + ((il - IK_NL_PHYS) % (IK_CORE_END - IK_CORE_START));
}

static void h_dequant_tok(const GpuState* G, int tok, float* dst) {
    size_t rb = (size_t)(IK_D / QK_Q8) * BQ8;
    const uint8_t* er = G->cpu_tok_embd + (size_t)tok * rb;
    float ss = 0.0f;
    for (int b = 0; b < IK_D / QK_Q8; b++) {
        const uint8_t* B = er + (size_t)b * BQ8;
        uint16_t hs; memcpy(&hs, B, 2);
        uint32_t s = ((uint32_t)(hs & 0x8000u)) << 16;
        uint32_t e = (hs >> 10) & 0x1Fu, m = hs & 0x3FFu;
        uint32_t u = (e == 0) ? (m ? 0 : s) : ((e == 31) ? (s | 0x7F800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13)));
        float d;
        if (e == 0 && m != 0) d = ((hs & 0x8000u) ? -1.0f : 1.0f) * ldexpf((float)m, -24);
        else memcpy(&d, &u, 4);
        const int8_t* qs = (const int8_t*)(B + 2);
        for (int j = 0; j < QK_Q8; j++) {
            float v = (float)qs[j] * d;
            dst[b * QK_Q8 + j] = v;
            ss += v * v;
        }
    }
    float inv = 1.0f / sqrtf(ss / (float)IK_D + IK_RMS_EPS);
    for (int i = 0; i < IK_D; i++) dst[i] *= inv * G->cpu_tok_norm[i];
}

static int upload_dense_slice(GpuState* G, int d, const uint8_t* raw_row0, int ty, int row_start, int rows, int K, GpuQ8Mat* out) {
    CK(cudaSetDevice(G->devs[d]));
    int nb = K >> 5;
    int rows16 = (rows + 15) & ~15;
    int is_q4 = (ty == TY_Q4_0);
    size_t qs_grp_bytes = is_q4 ? 256u : 512u;
    size_t row_bytes = (size_t)nb * (is_q4 ? BQ4 : BQ8);
    int fn_id = is_q4 ? FN_REPACK_Q4 : FN_REPACK_Q8;

    out->dev = d; out->ty = ty; out->split_off = row_start; out->rows = rows; out->cols = K; out->nb = nb;
    CK(cudaMalloc((void**)&out->sc, (size_t)(rows16 / 16) * nb * 16 * sizeof(uint16_t)));
    CK(cudaMalloc((void**)&out->qs, (size_t)(rows16 / 16) * nb * qs_grp_bytes));
    CK(cudaMemsetAsync(out->sc, 0, (size_t)(rows16 / 16) * nb * 16 * sizeof(uint16_t), G->stream[d]));
    CK(cudaMemsetAsync(out->qs, 0, (size_t)(rows16 / 16) * nb * qs_grp_bytes, G->stream[d]));

    int max_chunk = (int)(G->stage_cap / row_bytes);
    max_chunk = (max_chunk / 16) * 16;
    if (max_chunk < 16) max_chunk = 16;
    for (int r = 0; r < rows; r += max_chunk) {
        int n = rows - r; if (n > max_chunk) n = max_chunk;
        size_t bytes = (size_t)n * row_bytes;
        if (bytes > G->stage_cap) {
            CK(cudaFree(G->d_stage[d]));
            CK(cudaMalloc((void**)&G->d_stage[d], bytes));
            G->stage_cap = bytes;
        }
        CK(cudaMemcpyAsync(G->d_stage[d], raw_row0 + (size_t)(row_start + r) * row_bytes, bytes, cudaMemcpyHostToDevice, G->stream[d]));
        uint16_t* p_sc = out->sc + (size_t)(r / 16) * nb * 16;
        int8_t*   p_qs = out->qs + (size_t)(r / 16) * nb * qs_grp_bytes;
        void* args[5] = { &G->d_stage[d], &n, &nb, &p_sc, &p_qs };
        kl_launch(G->fn[d][fn_id], (unsigned)((n + 15) / 16), (unsigned)((nb + 7) / 8), 1, 32, 8, 1, G->stream[d], args);
    }
    CK(cudaStreamSynchronize(G->stream[d]));
    return 0;
}

static int upload_f32_or_bf16(int dev, cudaStream_t st, const void* src, int ty, size_t n_elem, float** dst) {
    if (!src) { *dst = NULL; return 0; }
    CK(cudaSetDevice(dev));
    CK(cudaMalloc((void**)dst, n_elem * sizeof(float)));
    if (ty == TY_F32) {
        CK(cudaMemcpyAsync(*dst, src, n_elem * sizeof(float), cudaMemcpyHostToDevice, st));
    } else {
        float* tmp = (float*)malloc(n_elem * sizeof(float));
        const uint16_t* s = (const uint16_t*)src;
        for (size_t i = 0; i < n_elem; i++) {
            uint32_t u = ((uint32_t)s[i]) << 16;
            memcpy(&tmp[i], &u, 4);
        }
        CK(cudaMemcpy(*dst, tmp, n_elem * sizeof(float), cudaMemcpyHostToDevice));
        free(tmp);
    }
    return 0;
}

static int upload_raw_bf16(int dev, cudaStream_t st, const void* src, size_t n_elem, uint16_t** dst) {
    if (!src) { *dst = NULL; return 0; }
    CK(cudaSetDevice(dev));
    CK(cudaMalloc((void**)dst, n_elem * sizeof(uint16_t)));
    CK(cudaMemcpyAsync(*dst, src, n_elem * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
    return 0;
}

static int upload_nvfp4_g16(GpuState* G, int d, const uint8_t* raw, int rows, int K, uint8_t** out_sc, uint8_t** out_qs) {
    CK(cudaSetDevice(G->devs[d]));
    int nb64 = K / QK_NV;
    int rows16 = (rows + 15) & ~15;
    if (*out_sc == NULL) {
        CK(cudaMalloc((void**)out_sc, (size_t)(rows16 / 16) * nb64 * 64));
    }
    if (*out_qs == NULL) {
        CK(cudaMalloc((void**)out_qs, (size_t)(rows16 / 16) * nb64 * 512));
    }
    /* the repack writes every byte; the clear (as upload_dense_slice does) keeps compute-sanitizer initcheck exact */
    CK(cudaMemsetAsync(*out_sc, 0, (size_t)(rows16 / 16) * nb64 * 64, G->stream[d]));
    CK(cudaMemsetAsync(*out_qs, 0, (size_t)(rows16 / 16) * nb64 * 512, G->stream[d]));
    size_t raw_bytes = (size_t)rows * nb64 * BNV;
    if (raw_bytes > G->stage_cap) {
        CK(cudaFree(G->d_stage[d]));
        CK(cudaMalloc((void**)&G->d_stage[d], raw_bytes));
        G->stage_cap = raw_bytes;
    }
    CK(cudaMemcpyAsync(G->d_stage[d], raw, raw_bytes, cudaMemcpyHostToDevice, G->stream[d]));
    uint8_t *p_sc = *out_sc, *p_qs = *out_qs;
    void* args[5] = { &G->d_stage[d], &rows, &nb64, &p_sc, &p_qs };
    kl_launch(G->fn[d][FN_REPACK_NVFP4], (unsigned)(rows16 / 16), (unsigned)((nb64 + 7) / 8), 1, 32, 8, 1, G->stream[d], args);
    CK(cudaStreamSynchronize(G->stream[d]));
    return 0;
}

static int upload_iq2_g16(GpuState* G, int d, const uint8_t* raw, int ty, int rows, int K, uint8_t** out_sc, uint8_t** out_qs) {
    CK(cudaSetDevice(G->devs[d]));
    int nb128 = K / QK_IQ2;
    int rows16 = (rows + 15) & ~15;
    int is_xs = (ty == TY_IQ2XS_128);
    size_t sc_b = is_xs ? 96u : 32u;
    size_t bblk = is_xs ? BIQ2_XS : BIQ2_XXS;
    if (*out_sc == NULL) CK(cudaMalloc((void**)out_sc, (size_t)(rows16 / 16) * nb128 * sc_b));
    if (*out_qs == NULL) CK(cudaMalloc((void**)out_qs, (size_t)(rows16 / 16) * nb128 * 512));
    CK(cudaMemsetAsync(*out_sc, 0, (size_t)(rows16 / 16) * nb128 * sc_b, G->stream[d]));   /* (see upload_nvfp4_g16) */
    CK(cudaMemsetAsync(*out_qs, 0, (size_t)(rows16 / 16) * nb128 * 512, G->stream[d]));
    size_t raw_bytes = (size_t)rows * nb128 * bblk;
    if (raw_bytes > G->stage_cap) {
        CK(cudaFree(G->d_stage[d]));
        CK(cudaMalloc((void**)&G->d_stage[d], raw_bytes));
        G->stage_cap = raw_bytes;
    }
    CK(cudaMemcpyAsync(G->d_stage[d], raw, raw_bytes, cudaMemcpyHostToDevice, G->stream[d]));
    uint8_t *p_sc = *out_sc, *p_qs = *out_qs;
    void* args[5] = { &G->d_stage[d], &rows, &nb128, &p_sc, &p_qs };
    kl_launch(G->fn[d][is_xs ? FN_REPACK_IQ2XS : FN_REPACK_IQ2XXS],
              (unsigned)(rows16 / 16), (unsigned)((nb128 + 7) / 8), 1, 32, 8, 1, G->stream[d], args);
    CK(cudaStreamSynchronize(G->stream[d]));
    return 0;
}

static int launch_q8g16_blas(GpuState* G, int d, cudaStream_t st, const GpuQ8Mat* m,
                             int T, const float* x, float* y, int ys);

static void launch_q8g16(GpuState* G, int d, cudaStream_t st, const GpuQ8Mat* m, int T,
                         const float* xf, const int32_t* xq4, const float* xd,
                         float* y, int ys) {
    if (m->rows <= 0) return;
    int g = (m->rows + 15) >> 4;
    int warps = 4;
    int rows = m->rows, cols = m->cols;
    uint16_t* sc = m->sc;
    int8_t*   qs = m->qs;
    void* args[10] = { &sc, &qs, &rows, &cols, &T, &xf, &xq4, &xd, &y, &ys };
    int q4mv = (d >= 0 && d < IK_MAX_DEV) ? g_q4mv_dev[d] : 0;
    if (m->ty == TY_Q4_0 && T <= IK_MV_TMAX && !g_mv_off && q4mv) {   /* decode / verify, Q4_0 */
        int fn = q4mv == 2 ? (T == 1 ? FN_Q4_MV_SINGLE_F32 : FN_Q4_MV_F32) : (T == 1 ? FN_Q4_MV_SINGLE : FN_Q4_MV);
        kl_launch(G->fn[d][fn], (unsigned)g, 1, 1, 32, 8, 1, st, args);
        return;
    }
    if (m->ty != TY_Q4_0 && T <= IK_MV_TMAX && !g_mv_off) {   /* decode / verify: split-K matvec */
        int mode = G->cc[d] == 35 && T == 1 ? G->q8_single_mode : 0;
        const int variants[] = {FN_Q8_MV, FN_Q8_MV_SINGLE, FN_Q8_MV_STREAM_WEIGHTS, FN_Q8_MV_STREAM2_WEIGHTS, FN_Q8_MV_BYTEFLOAT};
        int fn = variants[mode];
        kl_launch(G->fn[d][fn], (unsigned)g, 1, 1, 32, 8, 1, st, args);
        if (mode) G->q8_single_calls[d]++;
        return;
    }
    if (m->ty != TY_Q4_0 && T > IK_MV_TMAX && G->ptx_ver[d] >= 80 && !g_mma_off) {   /* prompt chunks: int8 tensor cores */
        void* a2[9] = { &sc, &qs, &rows, &cols, &T, &xq4, &xd, &y, &ys };
        int fn = g_q8_mma_pipeline && T >= 128 ? FN_Q8_MMA_PIPELINE : FN_Q8_MMA;
        kl_launch(G->fn[d][fn], (unsigned)((g + 3) / 4), (unsigned)((T + 63) / 64), 1, 32, 4, 1, st, a2);
        return;
    }
    if (g_dense_blas && G->cc[d] == 35 && m->ty == TY_Q8 && T >= 64 &&
        launch_q8g16_blas(G, d, st, m, T, xf, y, ys)) return;
    int fn_id = (m->ty == TY_Q4_0) ? FN_Q4G16_MM : FN_Q8G16_MM;
    kl_launch(G->fn[d][fn_id], (unsigned)((g + warps - 1) / warps), 1, (unsigned)((T + 3) >> 2), 32, (unsigned)warps, 1, st, args);
}

/* several q8 matvecs of a decode/verify step (same K) in one launch; any other case runs them one by one */
static void launch_q8g16_multi(GpuState* G, int d, cudaStream_t st, int n, const GpuQ8Mat* const* m, int T,
                               const float* const* xf, const int32_t* const* xq4, const float* const* xd,
                               float* const* y, const int* ys) {
    MvJobs J;
    int ok = (T <= IK_MV_TMAX && !g_mv_off && !g_mvm_off && n <= MV_MAXJOB);
    memset(&J, 0, sizeof(J));
    J.T = T;
    J.K = -1;
    J.n = 0;
    for (int i = 0; ok && i < n; i++) {
        if (m[i]->rows <= 0) continue;
        if (m[i]->ty == TY_Q4_0 || (J.K >= 0 && m[i]->cols != J.K)) { ok = 0; break; }
        int j = J.n++;
        J.K = m[i]->cols;
        J.sc[j] = m[i]->sc; J.qs[j] = (const signed char*)m[i]->qs;
        J.xf[j] = xf[i]; J.xq4[j] = xq4[i]; J.xd[j] = xd[i]; J.y[j] = y[i];
        J.rows[j] = m[i]->rows; J.ys[j] = ys[i];
        J.g0[j + 1] = J.g0[j] + ((m[i]->rows + 15) >> 4);
    }
    if (!ok || J.n < 2) {
        for (int i = 0; i < n; i++) launch_q8g16(G, d, st, m[i], T, xf[i], xq4[i], xd[i], y[i], ys[i]);
        return;
    }
    void* args[1] = { &J };
    int mode = G->cc[d] == 35 && T == 1 ? G->q8_single_mode : 0;
    const int variants[] = {FN_Q8_MV_MULTI, FN_Q8_MV_MULTI_SINGLE, FN_Q8_MV_MULTI_STREAM_WEIGHTS,
                            FN_Q8_MV_MULTI_STREAM2_WEIGHTS, FN_Q8_MV_MULTI_BYTEFLOAT};
    int fn = variants[mode];
    kl_launch(G->fn[d][fn], (unsigned)J.g0[J.n], 1, 1, 32, 8, 1, st, args);
    if (mode) G->q8_single_calls[d]++;
}

unsigned int ik_gpu_q8_single_launches(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->q8_single_calls[d] : 0;
}

static void launch_quant_if_dp4a(const GpuState* G, int d, const float* xf, int K, int T,
                                 int32_t* xq4, float* xd);

typedef int (*IkBlasGemm)(
    void*, int, int, int, int, int, const float*, const float*, int, long long,
    const float*, int, long long, const float*, float*, int, long long, int);

struct IkMoeBlas {
    void* lib;
    void* handle;
    int (*destroy)(void*);
    IkBlasGemm gemm;
    float *weights, *input, *output;
    float* dense_weights;
    size_t dense_capacity;
    int dense_launches;
    int* offsets;
    int *order, *d_order;
    uint64_t routed_columns, scheduled_columns;
    int launches;
};

static void free_moe_workspace(struct IkMoeBlas* B) {
    if (B->dense_weights) cudaFree(B->dense_weights);
    if (B->weights) cudaFree(B->weights);
    if (B->input) cudaFree(B->input);
    if (B->output) cudaFree(B->output);
    if (B->offsets) cudaFreeHost(B->offsets);
    B->weights = B->input = B->output = B->dense_weights = NULL;
    B->offsets = NULL;
    B->dense_capacity = 0;
}

static void free_moe_blas(struct IkMoeBlas* B) {
    if (!B) return;
    if (B->handle) B->destroy(B->handle);
    free_moe_workspace(B);
    if (B->order) cudaFreeHost(B->order);
    if (B->d_order) cudaFree(B->d_order);
    if (B->lib) dlclose(B->lib);
    free(B);
}

static struct IkMoeBlas* init_blas_handle(cudaStream_t st) {
    struct IkMoeBlas* B = calloc(1, sizeof(*B));
    if (!B) return NULL;
    B->lib = dlopen("libcublas.so.10", RTLD_NOW | RTLD_LOCAL);
    if (B->lib) {
        int (*create)(void**) = dlsym(B->lib, "cublasCreate_v2");
        int (*set_stream)(void*, cudaStream_t) = dlsym(B->lib, "cublasSetStream_v2");
        B->destroy = dlsym(B->lib, "cublasDestroy_v2");
        B->gemm = dlsym(B->lib, "cublasSgemmStridedBatched");
        if (create && set_stream && B->destroy && B->gemm &&
            create(&B->handle) == 0 && set_stream(B->handle, st) == 0) return B;
    }
    free_moe_blas(B);
    cudaGetLastError();
    return NULL;
}

static struct IkMoeBlas* get_blas_handle(GpuState* G, int d, cudaStream_t st) {
    if (!G->moe_blas[d]) G->moe_blas[d] = init_blas_handle(st);
    return G->moe_blas[d];
}

static int launch_q8g16_blas(GpuState* G, int d, cudaStream_t st, const GpuQ8Mat* m,
                             int T, const float* x, float* y, int ys) {
    int rows = m->rows, width = m->cols;
    size_t bytes = (size_t)rows * width * sizeof(float);
    if (G->dense_blas_failed[d] || !x || ys < rows || bytes > (64u << 20)) return 0;

    struct IkMoeBlas* B = get_blas_handle(G, d, st);
    if (!B) {
        G->dense_blas_failed[d] = 1;
        return 0;
    }
    if (B->dense_capacity < bytes) {
        float* weights = NULL;
        if (cudaMalloc((void**)&weights, bytes) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        if (B->dense_weights) cudaFree(B->dense_weights);
        B->dense_weights = weights;
        B->dense_capacity = bytes;
    }
    uint16_t* sc = m->sc;
    int8_t* qs = m->qs;
    void* unpack[] = { &sc, &qs, &rows, &width, &B->dense_weights };
    kl_launch(G->fn[d][FN_Q8G16_UNPACK_BLAS], (width + 31) / 32, (rows + 3) / 4,
              1, 32, 4, 1, st, unpack);

    const float alpha = 1.0f, beta = 0.0f;
    if (B->gemm(B->handle, 1, 0, rows, T, width, &alpha, B->dense_weights, width, (long long)rows * width,
                x, width, (long long)T * width, &beta, y, ys, (long long)T * ys, 1) != 0) {
        G->dense_blas_failed[d] = 1;
        return 0;
    }
    B->dense_launches++;
    return 1;
}

int ik_gpu_dense_blas_launches(void* ctx, int d) {
    GpuState* G = ctx;
    struct IkMoeBlas* B = G && d >= 0 && d < G->n_dev ? G->moe_blas[d] : NULL;
    return B ? B->dense_launches : 0;
}

static int init_moe_workspace(struct IkMoeBlas* B) {
    size_t weights = (size_t)IK_BLAS_EXPERTS * IK_FF2 * IK_D * sizeof(float);
    size_t values = (size_t)IK_BLAS_EXPERTS * IK_BLAS_TOKENS * IK_D * sizeof(float);
    if (cudaMalloc((void**)&B->weights, weights) == cudaSuccess &&
        cudaMalloc((void**)&B->input, values) == cudaSuccess &&
        cudaMalloc((void**)&B->output, values) == cudaSuccess &&
        cudaHostAlloc((void**)&B->offsets, (IK_NE + 1) * sizeof(int), cudaHostAllocDefault) == cudaSuccess)
        return 1;
    if (B->weights) cudaFree(B->weights);
    if (B->input) cudaFree(B->input);
    if (B->output) cudaFree(B->output);
    if (B->offsets) cudaFreeHost(B->offsets);
    B->weights = B->input = B->output = NULL;
    B->offsets = NULL;
    cudaGetLastError();
    return 0;
}

static int order_moe_experts(struct IkMoeBlas* B, int uniq_n, cudaStream_t st) {
    size_t bytes = IK_NE * sizeof(int);
    if (!B->order) {
        if (cudaHostAlloc((void**)&B->order, bytes, cudaHostAllocDefault) != cudaSuccess) return -1;
        if (cudaMalloc((void**)&B->d_order, bytes) != cudaSuccess) {
            cudaFreeHost(B->order);
            B->order = NULL;
            cudaGetLastError();
            return -1;
        }
    }

    int active = 0;
    for (int u = 0; u < uniq_n; ++u) {
        int n = B->offsets[u + 1] - B->offsets[u];
        if (!n) continue;
        int i = active;
        while (i > 0) {
            int previous = B->order[i - 1];
            if (B->offsets[previous + 1] - B->offsets[previous] >= n) break;
            B->order[i] = previous;
            --i;
        }
        B->order[i] = u;
        ++active;
    }
    if (active && cudaMemcpyAsync(B->d_order, B->order, (size_t)active * sizeof(int),
                                  cudaMemcpyHostToDevice, st) != cudaSuccess)
        return -1;
    return active;
}

void ik_gpu_moe_blas_padding(void* ctx, int d, uint64_t* routed, uint64_t* scheduled) {
    GpuState* G = ctx;
    struct IkMoeBlas* B = G && d >= 0 && d < G->n_dev ? G->moe_blas[d] : NULL;
    if (routed) *routed = B ? B->routed_columns : 0;
    if (scheduled) *scheduled = B ? B->scheduled_columns : 0;
}

static int run_moe_blas_group(GpuState* G, int d, cudaStream_t st, struct IkMoeBlas* B,
                             GpuPhysLayer* gl, int group, int batch, int longest, int down, const int* order) {
    int kind = down ? gl->exp_dn_type : gl->exp_gu_type;
    int rows = down ? IK_D : IK_FF2, width = down ? IK_FF : IK_D;
    const uint8_t* const* sc = down ? gl->d_ptrs_dn_sc : gl->d_ptrs_gu_sc;
    const uint8_t* const* qs = down ? gl->d_ptrs_dn_qs : gl->d_ptrs_gu_qs;
    const float* scale = kind != TY_NVFP4 ? NULL : down ? gl->d_exp_dn_scale : gl->d_exp_gu_scale;
    float* input = down ? G->moe_h[d] : G->ffnin[d];
    float* output = down ? G->exps_out[d] : G->moe_h[d];
    void* unpack[] = { &G->d_uniq_e[d], &G->d_u_off[d], &sc, &qs,
                       &order, &group, &kind, &rows, &width, &B->weights };
    int vector_unpack = g_moe_blas_unpack4 && width % 4 == 0;
    int unpack_width = vector_unpack ? 512 : 128;
    int unpack_kernel = vector_unpack ? FN_MOE_BLAS_UNPACK4 : FN_MOE_BLAS_UNPACK;
    kl_launch(G->fn[d][unpack_kernel], (width + unpack_width - 1) / unpack_width,
              rows, batch, 128, 1, 1, st, unpack);
    for (int first = 0; first < longest; first += IK_BLAS_TOKENS) {
        int n = longest - first;
        if (n > IK_BLAS_TOKENS) n = IK_BLAS_TOKENS;
        int active = batch;
        if (order) {
            while (active > 1) {
                int u = B->order[group + active - 1];
                if (B->offsets[u + 1] - B->offsets[u] > first) break;
                --active;
            }
        }
        void* gather[] = { &G->d_u_off[d], &G->d_tok_idx[d], &order, &group, &first, &n,
                           &width, &down, &input, &B->input };
        kl_launch(G->fn[d][FN_MOE_BLAS_GATHER], (width + 127) / 128, n, active, 128, 1, 1, st, gather);
        const float alpha = 1.0f, beta = 0.0f;
        int gemm_batch = g_moe_blas_prune ? active : batch;
        /* cuBLAS sees row-major weights as a transposed column-major matrix. */
        if (B->gemm(B->handle, 1, 0, rows, n, width, &alpha, B->weights, width, (long long)rows * width,
                    B->input, width, (long long)n * width, &beta, B->output, rows, (long long)n * rows, gemm_batch) != 0)
            return 0;
        void* scatter[] = { &G->d_uniq_e[d], &G->d_u_off[d], &G->d_tok_idx[d], &G->d_tok_slot[d],
                            &scale, &order, &group, &first, &n, &down, &B->output, &output };
        kl_launch(G->fn[d][FN_MOE_BLAS_SCATTER], ((down ? IK_D : IK_FF) + 127) / 128,
                  n, active, 128, 1, 1, st, scatter);
        if (!down) B->scheduled_columns += (uint64_t)n * gemm_batch;
    }
    return 1;
}

static int launch_moe_blas(GpuState* G, int d, cudaStream_t st, GpuPhysLayer* gl, int uniq_n) {
    if (G->moe_blas_failed[d]) return 0;
    struct IkMoeBlas* B = get_blas_handle(G, d, st);
    if (!B || (!B->weights && !init_moe_workspace(B))) {
        G->moe_blas_failed[d] = 1;
        return 0;
    }
    if (cudaMemcpyAsync(B->offsets, G->d_u_off[d], (size_t)(uniq_n + 1) * sizeof(int),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) return 0;

    int routed = B->offsets[uniq_n] - B->offsets[0];
    const int* order = NULL;
    if (g_moe_blas_order) {
        int active = order_moe_experts(B, uniq_n, st);
        if (active < 0) {
            G->moe_blas_failed[d] = 1;
            return 0;
        }
        uniq_n = active;
        order = B->d_order;
    }
    for (int group = 0; group < uniq_n; group += IK_BLAS_EXPERTS) {
        int batch = uniq_n - group;
        if (batch > IK_BLAS_EXPERTS) batch = IK_BLAS_EXPERTS;
        int longest = 0;
        for (int i = group; i < group + batch; ++i) {
            int u = order ? B->order[i] : i;
            int tokens = B->offsets[u + 1] - B->offsets[u];
            if (tokens > longest) longest = tokens;
        }
        if (!longest) continue;
        if (!run_moe_blas_group(G, d, st, B, gl, group, batch, longest, 0, order) ||
            !run_moe_blas_group(G, d, st, B, gl, group, batch, longest, 1, order)) {
            G->moe_blas_failed[d] = 1;
            return 0;
        }
    }
    B->routed_columns += routed;
    B->launches++;
    return 1;
}

int ik_gpu_moe_blas_launches(void* ctx, int d) {
    GpuState* G = (GpuState*)ctx;
    if (!G || d < 0 || d >= G->n_dev || !G->moe_blas[d]) return 0;
    return G->moe_blas[d]->launches;
}

static void launch_static_moe_kernels(GpuState* G, int d, cudaStream_t st,
                                      GpuPhysLayer* gl, int T, int tot_p, int uniq_n) {
    if (uniq_n <= 0) return;
    int tiled = G->cc[d] == 35 && tot_p >= 256 * IK_NU;
    int tiled_gu = tiled && g_moe_gu_cuda;
    int tiled_dn = tiled && g_moe_dn_cuda;
    if (tiled && g_moe_blas && gl->n_resident_experts == IK_NE &&
        (gl->exp_gu_type == TY_Q5K || gl->exp_gu_type == TY_NVFP4) &&
        (gl->exp_dn_type == TY_Q8 || gl->exp_dn_type == TY_NVFP4) &&
        !G->moe_blas_failed[d] && launch_moe_blas(G, d, st, gl, uniq_n)) return;
    if (gl->exp_gu_type == TY_NVFP4) {
        const int mode = T == 1 && G->cc[d] == 35 ? G->nvfp4_single_mode : 0;
        int fn_gu = FN_NVFP4_GU, fn_dn = FN_NVFP4_DN;
        if (mode == 1) {
            fn_gu = FN_NVFP4_GU_SINGLE;
            fn_dn = FN_NVFP4_DN_SINGLE;
        } else if (mode == 2) {
            fn_gu = FN_NVFP4_GU_SHARED_LUT;
            fn_dn = FN_NVFP4_DN_SHARED_LUT;
        } else if (mode > 2) {
            fn_gu = FN_NVFP4_GU_PAIRED;
            fn_dn = FN_NVFP4_DN_SINGLE;
        }
        void* a_gu[11] = { &G->d_uniq_e[d], &G->d_u_off[d], &G->d_tok_idx[d],
                           &gl->d_ptrs_gu_sc, &gl->d_ptrs_gu_qs, &gl->d_exp_gu_scale,
                           &G->ffnin[d], &G->xq4[d], &G->xd[d], &G->moe_h[d], &uniq_n };
        if (tiled_gu)
            kl_launch(G->fn[d][FN_NVFP4_GU_CUDA], IK_FF / IK_GU_ROWS, (unsigned)uniq_n, 4, 128, 1, 1, st, a_gu);
        else {
            const int warps = mode == 3 ? G->nvfp4_gu_warps : 4;
            kl_launch(G->fn[d][fn_gu], (unsigned)((IK_FF / 16 + warps - 1) / warps),
                      (unsigned)uniq_n, 1, 32, warps, 1, st, a_gu);
        }
        launch_quant_if_dp4a(G, d, G->moe_h[d], IK_FF, tot_p, G->hq4[d], G->hd[d]);
        void* a_dn[12] = { &G->d_uniq_e[d], &G->d_u_off[d], &G->d_tok_idx[d], &G->d_tok_slot[d],
                           &gl->d_ptrs_dn_sc, &gl->d_ptrs_dn_qs, &gl->d_exp_dn_scale,
                           &G->moe_h[d], &G->hq4[d], &G->hd[d], &G->exps_out[d], &uniq_n };
        if (tiled_dn)
            kl_launch(G->fn[d][FN_NVFP4_DN_CUDA], IK_D / IK_GU_ROWS, (unsigned)uniq_n, 4, 128, 1, 1, st, a_dn);
        else {
            const int warps = mode == 3 ? G->nvfp4_dn_warps : 4;
            kl_launch(G->fn[d][fn_dn], (unsigned)((IK_D / 16 + warps - 1) / warps),
                      (unsigned)uniq_n, 1, 32, warps, 1, st, a_dn);
        }
        if (mode == 1) G->nvfp4_single_calls[d]++;
        if (mode > 2) G->nvfp4_paired_calls[d]++;
        if (mode == 2) G->nvfp4_shared_lut_calls[d]++;
    } else if (gl->exp_gu_type == TY_IQ2XXS_128 || gl->exp_gu_type == TY_IQ2XS_128) {
        int fn_gu = (gl->exp_gu_type == TY_IQ2XS_128) ? FN_IQ2XS_GU : FN_IQ2XXS_GU;
        int fn_dn = (gl->exp_dn_type == TY_IQ2XS_128) ? FN_IQ2XS_DN : FN_IQ2XXS_DN;
        void* a_gu[10] = { &G->d_uniq_e[d], &G->d_u_off[d], &G->d_tok_idx[d],
                           &gl->d_ptrs_gu_sc, &gl->d_ptrs_gu_qs,
                           &G->ffnin[d], &G->xq4[d], &G->xd[d], &G->moe_h[d], &uniq_n };
        kl_launch(G->fn[d][fn_gu], (unsigned)(((IK_FF / 16) + 3) / 4), (unsigned)uniq_n, 1, 32, 4, 1, st, a_gu);
        launch_quant_if_dp4a(G, d, G->moe_h[d], IK_FF, tot_p, G->hq4[d], G->hd[d]);
        void* a_dn[11] = { &G->d_uniq_e[d], &G->d_u_off[d], &G->d_tok_idx[d], &G->d_tok_slot[d],
                           &gl->d_ptrs_dn_sc, &gl->d_ptrs_dn_qs,
                           &G->moe_h[d], &G->hq4[d], &G->hd[d], &G->exps_out[d], &uniq_n };
        kl_launch(G->fn[d][fn_dn], (unsigned)(((IK_D / 16) + 3) / 4), (unsigned)uniq_n, 1, 32, 4, 1, st, a_dn);
    } else {
        if (gl->exp_gu_type == TY_Q8) {      /* Q8_0 gate/up (UD-Q4_K_XL layers 20-23), g16-repacked */
            void* a_gu[10] = { &G->d_uniq_e[d], &G->d_u_off[d], &G->d_tok_idx[d], &gl->d_ptrs_gu_sc, &gl->d_ptrs_gu_qs,
                               &G->ffnin[d], &G->xq4[d], &G->xd[d], &G->moe_h[d], &uniq_n };
            kl_launch(G->fn[d][FN_Q8_GU], (unsigned)(((IK_FF / 16) + 3) / 4), (unsigned)uniq_n, 1, 32, 4, 1, st, a_gu);
        } else {
            if (G->cc[d] >= 61 && g_q5q_on) {   /* int8 activations (dp4a) */
                void* a8[8] = { &G->d_uniq_e[d], &G->d_u_off[d], &G->d_tok_idx[d],
                                &gl->d_ptrs_gu_sc, &G->xq4[d], &G->xd[d], &G->moe_h[d], &uniq_n };
                kl_launch(G->fn[d][FN_Q5K_GU_Q], (unsigned)((IK_FF + 3) / 4), (unsigned)uniq_n, 1, 32, 4, 1, st, a8);
            } else {
                void* a_gu[7] = { &G->d_uniq_e[d], &G->d_u_off[d], &G->d_tok_idx[d],
                                  &gl->d_ptrs_gu_sc, &G->ffnin[d], &G->moe_h[d], &uniq_n };
                if (tiled_gu && gl->exp_gu_type == TY_Q5K)
                    kl_launch(G->fn[d][FN_Q5K_GU_CUDA], IK_FF / IK_GU_ROWS, (unsigned)uniq_n, 4, 128, 1, 1, st, a_gu);
                else {
                    int paired = G->q5_single_paired && T == 1 && G->cc[d] == 35 && gl->exp_gu_type == TY_Q5K;
                    int fn = paired ? FN_Q5K_GU_PAIRED : FN_Q5K_GU;
                    kl_launch(G->fn[d][fn], (unsigned)((IK_FF + 3) / 4), (unsigned)uniq_n, 1, 32, 4, 1, st, a_gu);
                    if (paired) G->q5_paired_calls[d]++;
                }
            }
        }
        launch_quant_if_dp4a(G, d, G->moe_h[d], IK_FF, tot_p, G->hq4[d], G->hd[d]);
        void* a_dn[11] = { &G->d_uniq_e[d], &G->d_u_off[d], &G->d_tok_idx[d], &G->d_tok_slot[d],
                           &gl->d_ptrs_dn_sc, &gl->d_ptrs_dn_qs,
                           &G->moe_h[d], &G->hq4[d], &G->hd[d], &G->exps_out[d], &uniq_n };
        if (tiled_dn && gl->exp_dn_type == TY_Q8)
            kl_launch(G->fn[d][FN_Q8_DN_CUDA], IK_D / IK_GU_ROWS, (unsigned)uniq_n, 4, 128, 1, 1, st, a_dn);
        else
            kl_launch(G->fn[d][FN_Q8_DN], (unsigned)(((IK_D / 16) + 3) / 4), (unsigned)uniq_n, 1, 32, 4, 1, st, a_dn);
    }
}

static void launch_f32(const GpuState* G, int d, cudaStream_t st, const float* w, int rows, int K, int T,
                       const float* x, int xs, float* y, int ys) {
    int warps = 4;
    void* args[8] = { &w, &rows, &K, &T, &x, &xs, &y, &ys };
    if (T <= IK_MV_TMAX && (K & 3) == 0 && (xs & 3) == 0 && !g_mv_off) {
        kl_launch(G->fn[d][FN_F32_MV], (unsigned)rows, 1, 1, 256, 1, 1, st, args);
        return;
    }
    if (T > 16 && !g_cta_off && !g_f32t_off) {   /* prompt chunks: a tiled GEMM (3080 bench: 2.2-3.8x at T = 2,048) */
        if (rows >= 128 && T >= 1024)              /* (64 x 64 tiles; 32 x 32 when that leaves too few blocks) */
            kl_launch(G->fn[d][FN_F32_GEMM_T], (unsigned)((rows + 63) / 64), (unsigned)((T + 63) / 64), 1, 256, 1, 1, st, args);
        else
            kl_launch(G->fn[d][FN_F32_GEMM_S], (unsigned)((rows + 31) / 32), (unsigned)((T + 31) / 32), 1, 256, 1, 1, st, args);
        return;
    }
    if (T > 16 && !g_cta_off) {        /* prompt chunks: weights read once per 16 tokens, the same bits */
        kl_launch(G->fn[d][FN_F32_MM16], (unsigned)((rows + warps - 1) / warps), 1, (unsigned)((T + 15) >> 4), 32, (unsigned)warps, 1, st, args);
        return;
    }
    kl_launch(G->fn[d][FN_F32_MM], (unsigned)((rows + warps - 1) / warps), 1, (unsigned)((T + 3) >> 2), 32, (unsigned)warps, 1, st, args);
}

static void launch_bf16(const GpuState* G, int d, cudaStream_t st, const uint16_t* w, int rows, int K, int T,
                        const float* x, int xs, float* y, int ys) {
    int warps = 4;
    void* args[8] = { &w, &rows, &K, &T, &x, &xs, &y, &ys };
    if (T <= IK_MV_TMAX && (K & 3) == 0 && (xs & 3) == 0 && !g_mv_off) {
        kl_launch(G->fn[d][FN_BF16_MV], (unsigned)rows, 1, 1, 256, 1, 1, st, args);
        return;
    }
    kl_launch(G->fn[d][FN_BF16_MM], (unsigned)((rows + warps - 1) / warps), 1, (unsigned)T, 32, (unsigned)warps, 1, st, args);
}

static void launch_quant_if_dp4a(const GpuState* G, int d, const float* xf, int K, int T,
                                 int32_t* xq4, float* xd) {
    if (G->cc[d] < 61 || T <= 0) return;
    int nb = K >> 5;
    int warps = 4;
    void* args[4] = { &xf, &K, &xq4, &xd };
    kl_launch(G->fn[d][FN_QUANT_Q8], (unsigned)((nb + warps - 1) / warps), (unsigned)T, 1, 32, (unsigned)warps, 1, G->stream[d], args);
}

/* ---------------------------------------------------------------- DCACHE Manager (gpu_pinned) */
static void dcache_prepare_cold_q8g16(const uint8_t* raw, int rows, int K, uint16_t* h_sc, int8_t* h_qs) {
    int nb = K >> 5;
    int rows16 = (rows + 15) & ~15;
    size_t row_b = (size_t)nb * BQ8;
    for (int g = 0; g < rows16 / 16; g++) {
        for (int b = 0; b < nb; b++) {
            uint16_t* ds = h_sc + ((size_t)g * nb + b) * 16;
            int8_t*   dq = h_qs + ((size_t)g * nb + b) * 512;
            for (int r = 0; r < 16; r++) {
                int rr = g * 16 + r;
                if (rr < rows) {
                    const uint8_t* src = raw + (size_t)rr * row_b + (size_t)b * BQ8;
                    uint16_t sc = (uint16_t)src[0] | ((uint16_t)src[1] << 8);
                    ds[r] = sc;
                    memcpy(dq + r * 32, src + 2, 32);
                } else {
                    ds[r] = 0;
                    memset(dq + r * 32, 0, 32);
                }
            }
        }
    }
}

static void dcache_prepare_cold_nvfp4(GpuState* G, int d, const uint8_t* raw, int rows, int K,
                                      uint8_t* h_sc, uint8_t* h_qs) {
    int nb64 = K / QK_NV;
    int rows16 = (rows + 15) & ~15;
    size_t row_b = (size_t)nb64 * BNV;
    for (int g = 0; g < rows16 / 16; g++) {
        for (int b = 0; b < nb64; b++) {
            uint8_t* dst_s = h_sc + ((size_t)g * nb64 + b) * 64;
            uint8_t* dst_q = h_qs + ((size_t)g * nb64 + b) * 512;
            for (int r = 0; r < 16; r++) {
                int rr = g * 16 + r;
                if (rr < rows) {
                    const uint8_t* src = raw + (size_t)rr * row_b + (size_t)b * BNV;
                    memcpy(dst_s + r * 4, src, 4);
                    memcpy(dst_q + r * 32, src + 4, 16);
                    memcpy(dst_q + r * 32 + 16, src + 20, 16);
                } else {
                    memset(dst_s + r * 4, 0, 4);
                    memset(dst_q + r * 32, 0, 32);
                }
            }
        }
    }
    (void)G; (void)d;
}

static int dcache_resolve_experts(GpuState* G, int d, int ip, int T, const int* sel,
                                  int* uniq_e_out, int* u_off_out, int* tok_idx_out, int* tok_slot_out) {
    GpuPhysLayer* gl = &G->L[ip];
    int seen[IK_NE], cnt[IK_NE];
    for (int i = 0; i < IK_NE; i++) seen[i] = -1;
    int uniq_n = 0;
    for (int i = 0; i < T * IK_NU; i++) {
        int e = sel[i];
        if (seen[e] < 0) {
            seen[e] = uniq_n;
            uniq_e_out[uniq_n] = e;
            cnt[uniq_n++] = 0;
        }
        cnt[seen[e]]++;
    }
    u_off_out[0] = 0;
    for (int u = 0; u < uniq_n; u++) {
        u_off_out[u + 1] = u_off_out[u] + cnt[u];
        cnt[u] = 0;
    }
    for (int i = 0; i < T * IK_NU; i++) {
        int u = seen[sel[i]];
        int k = u_off_out[u] + cnt[u]++;
        tok_idx_out[k] = i / IK_NU;
        tok_slot_out[k] = i % IK_NU;
    }

    const uint8_t* h_ptrs_gu_sc[IK_NE];
    const uint8_t* h_ptrs_gu_qs[IK_NE];
    const uint8_t* h_ptrs_dn_sc[IK_NE];
    const uint8_t* h_ptrs_dn_qs[IK_NE];

    size_t gu_sc_sz = (size_t)(IK_FF2 / 16) * (IK_D / QK_NV) * 64;
    size_t gu_qs_sz = (size_t)(IK_FF2 / 16) * (IK_D / QK_NV) * 512;
    size_t dn_sc_sz = (size_t)(IK_D / 16) * (IK_FF / QK_NV) * 64;
    size_t dn_qs_sz = (size_t)(IK_D / 16) * (IK_FF / QK_NV) * 512;

    uint64_t batch_clock = G->dcache_clock;
    for (int u = 0; u < uniq_n; u++) {
        int e = uniq_e_out[u];
        if (gl->on_dev[e]) {
            h_ptrs_gu_sc[e] = gl->d_exp_gu_sc[e];
            h_ptrs_gu_qs[e] = gl->d_exp_gu_qs[e];
            h_ptrs_dn_sc[e] = gl->d_exp_dn_sc[e];
            h_ptrs_dn_qs[e] = gl->d_exp_dn_qs[e];
        } else {
            int hit = -1;
            uint64_t best_lu = UINT64_MAX;
            int victim = -1;
            for (int c = 0; c < G->n_dcache; c++) {
                if (G->dcache[c].cur_ip == ip && G->dcache[c].cur_e == e) { hit = c; break; }
                if (G->dcache[c].last_use <= batch_clock && G->dcache[c].last_use < best_lu) {
                    best_lu = G->dcache[c].last_use;
                    victim = c;
                }
            }
            if (hit < 0 && G->n_dcache > 0 && victim >= 0) {
                hit = victim;
                DcacheSlot* s = &G->dcache[hit];
                s->cur_ip = ip; s->cur_e = e;
                cudaMemcpyAsync(s->gu_sc, G->cold_h_gu_sc[ip][e], gu_sc_sz + gu_qs_sz + dn_sc_sz + dn_qs_sz, cudaMemcpyHostToDevice, G->stream[d]);
            }
            if (hit >= 0) {
                G->dcache[hit].last_use = ++G->dcache_clock;
                h_ptrs_gu_sc[e] = G->dcache[hit].gu_sc;
                h_ptrs_gu_qs[e] = G->dcache[hit].gu_qs;
                h_ptrs_dn_sc[e] = G->dcache[hit].dn_sc;
                h_ptrs_dn_qs[e] = G->dcache[hit].dn_qs;
            } else {
                h_ptrs_gu_sc[e] = G->cold_d_gu_sc[ip][e];
                h_ptrs_gu_qs[e] = G->cold_d_gu_qs[ip][e];
                h_ptrs_dn_sc[e] = G->cold_d_dn_sc[ip][e];
                h_ptrs_dn_qs[e] = G->cold_d_dn_qs[ip][e];
            }
        }
    }
    cudaMemcpyAsync(G->d_act_gu_sc[d], h_ptrs_gu_sc, sizeof(h_ptrs_gu_sc), cudaMemcpyHostToDevice, G->stream[d]);
    cudaMemcpyAsync(G->d_act_gu_qs[d], h_ptrs_gu_qs, sizeof(h_ptrs_gu_qs), cudaMemcpyHostToDevice, G->stream[d]);
    cudaMemcpyAsync(G->d_act_dn_sc[d], h_ptrs_dn_sc, sizeof(h_ptrs_dn_sc), cudaMemcpyHostToDevice, G->stream[d]);
    cudaMemcpyAsync(G->d_act_dn_qs[d], h_ptrs_dn_qs, sizeof(h_ptrs_dn_qs), cudaMemcpyHostToDevice, G->stream[d]);
    cudaMemcpyAsync(G->d_uniq_e[d], uniq_e_out, (size_t)uniq_n * sizeof(int), cudaMemcpyHostToDevice, G->stream[d]);
    cudaMemcpyAsync(G->d_u_off[d], u_off_out, (size_t)(uniq_n + 1) * sizeof(int), cudaMemcpyHostToDevice, G->stream[d]);
    cudaMemcpyAsync(G->d_tok_idx[d], tok_idx_out, (size_t)(T * IK_NU) * sizeof(int), cudaMemcpyHostToDevice, G->stream[d]);
    cudaMemcpyAsync(G->d_tok_slot[d], tok_slot_out, (size_t)(T * IK_NU) * sizeof(int), cudaMemcpyHostToDevice, G->stream[d]);
    return uniq_n;
}

/* ---------------------------------------------------------------- Kernel Launch Wrappers */
static void run_k_rmsnorm(const GpuState* G, int d, cudaStream_t st, float* dst, const float* src, const float* w, int n, int T) {
    void* args[5] = { &dst, &src, &w, &n, &T };
    kl_launch(G->fn[d][FN_RMSNORM], (unsigned)T, 1, 1, 256, 1, 1, st, args);
}

static void run_k_mix(const GpuState* G, int d, cudaStream_t st,
                      const float* b0, const float* b1, const float* b2, const float* b3,
                      int nblk, const float* cur, const float* query, int nq, int T, float* out) {
    void* args[10] = { &b0, &b1, &b2, &b3, &nblk, &cur, &query, &nq, &T, &out };
    if (g_mv_off) kl_launch(G->fn[d][FN_MIX], (unsigned)T, 1, 1, 256, 1, 1, st, args);
    else if (T <= IK_MV_TMAX && !g_mix3_off && G->mix_part[d]) {   /* decode / verify: two short kernels */
        float* part = G->mix_part[d];
        void* a1[10] = { &b0, &b1, &b2, &b3, &nblk, &cur, &query, &nq, &T, &part };
        kl_launch(G->fn[d][FN_MIX_PART], (unsigned)T, IK_D / 256, 1, 256, 1, 1, st, a1);
        void* a2[10] = { &b0, &b1, &b2, &b3, &nblk, &cur, &nq, &T, &part, &out };
        kl_launch(G->fn[d][FN_MIX_OUT], (unsigned)T, IK_D / 256, 1, 256, 1, 1, st, a2);
    } else kl_launch(G->fn[d][FN_MIX2], (unsigned)T, 1, 1, 512, 1, 1, st, args);
}

static void run_k_split3(const GpuState* G, int d, cudaStream_t st, const float* src, float* a, float* b, float* c, int T) {
    void* args[5] = { &src, &a, &b, &c, &T };
    kl_launch(G->fn[d][FN_SPLIT3], (unsigned)((IK_D + 255) / 256), (unsigned)T, 1, 256, 1, 1, st, args);
}

static void run_k_ctrl_concat_norm(const GpuState* G, int d, cudaStream_t st,
                                   const float* cur, const float* msg, int msg_stride, int T, float* ctrl_in) {
    void* args[5] = { &cur, &msg, &msg_stride, &T, &ctrl_in };
    kl_launch(G->fn[d][FN_CTRL_CONCAT], 2, (unsigned)T, 1, 256, 1, 1, st, args);
}

static void run_k_ctrl_apply(const GpuState* G, int d, cudaStream_t st,
                             const float* w_gain, const float* w_forget, const float* g,
                             float* cur, const float* msg, int msg_stride, int T) {
    void* args[7] = { &w_gain, &w_forget, &g, &cur, &msg, &msg_stride, &T };
    if (g_mv_off) kl_launch(G->fn[d][FN_CTRL_APPLY], (unsigned)((IK_D + 127) / 128), (unsigned)T, 1, 128, 1, 1, st, args);
    else if (T > IK_MV_TMAX && !g_cta_off)               /* prompt chunks: weights read once per 32 tokens */
        kl_launch(G->fn[d][FN_CTRL_APPLY_T], (unsigned)((IK_D + 31) / 32), (unsigned)((T + 31) / 32), 1, 256, 1, 1, st, args);
    else kl_launch(G->fn[d][FN_CTRL_APPLY2], (unsigned)((IK_D + 7) / 8), (unsigned)T, 1, 32, 8, 1, st, args);
}

static void run_gpu_ctrl(GpuState* G, int d, cudaStream_t st, const GpuPhysLayer* gl, int c,
                         float* target_vec, const float* mp, int T) {
    run_k_ctrl_concat_norm(G, d, st, target_vec, mp, 4 * IK_D, T, G->ctrl_in[d]);
    if (gl->loop_is_q8) {
        launch_quant_if_dp4a(G, d, G->ctrl_in[d], 2 * IK_D, T, G->xq4[d], G->xd[d]);
        launch_q8g16(G, d, st, &gl->loop_down_q8[c], T, G->ctrl_in[d], G->xq4[d], G->xd[d], G->ctrl_g[d], IK_GRANK);
        launch_quant_if_dp4a(G, d, G->ctrl_g[d], IK_GRANK, T, G->xq4[d], G->xd[d]);
        {
            const GpuQ8Mat* mm[2] = { &gl->loop_gain_q8[c], &gl->loop_forget_q8[c] };
            const float* xfs[2] = { G->ctrl_g[d], G->ctrl_g[d] };
            const int32_t* xqs[2] = { G->xq4[d], G->xq4[d] };
            const float* xds[2] = { G->xd[d], G->xd[d] };
            float* ys[2] = { G->ctrl_gn[d], G->ctrl_fg[d] };
            int yss[2] = { IK_D, IK_D };
            launch_q8g16_multi(G, d, st, 2, mm, T, xfs, xqs, xds, ys, yss);
        }
        int stride = 4 * IK_D;
        float* gn = G->ctrl_gn[d];
        float* fg = G->ctrl_fg[d];
        void* args[6] = { &gn, &fg, &target_vec, &mp, &stride, &T };
        kl_launch(G->fn[d][FN_CTRL_APPLY_PRE], (unsigned)((IK_D + 127) / 128), (unsigned)T, 1, 128, 1, 1, st, args);
    } else {
        launch_f32(G, d, st, gl->loop_down[c], IK_GRANK, 2 * IK_D, T, G->ctrl_in[d], 2 * IK_D, G->ctrl_g[d], IK_GRANK);
        run_k_ctrl_apply(G, d, st, gl->loop_gain[c], gl->loop_forget[c], G->ctrl_g[d], target_vec, mp, 4 * IK_D, T);
    }
}

static void run_k_convolve(const GpuState* G, int d, cudaStream_t st,
                           float* cur, int C, int T, const float* weight, const float* dyn,
                           float* hist_slot, float* trace_slot, int ch_off) {
    if (T > IK_MV_TMAX && !g_cta_off && hist_slot) {
        GpuState* GG = (GpuState*)G;
        if (!GG->conv_halo[d]) {
            cudaSetDevice(G->devs[d]);
            if (cudaMalloc((void**)&GG->conv_halo[d], (size_t)((G->max_batch + CONV_TT_H - 1) / CONV_TT_H) * 3 * IK_D * sizeof(float))
                != cudaSuccess) GG->conv_halo[d] = NULL;
        }
        if (G->conv_halo[d]) {
            unsigned nt = (unsigned)((T + CONV_TT_H - 1) / CONV_TT_H);
            float* halo = G->conv_halo[d];
            void* a1[6] = { &cur, &C, &T, &hist_slot, &ch_off, &halo };
            kl_launch(G->fn[d][FN_CONV_HALO], (unsigned)((C + 127) / 128), nt, 1, 128, 1, 1, st, a1);
            void* a2[8] = { &cur, &C, &T, &weight, &dyn, &hist_slot, &ch_off, &halo };
            kl_launch(G->fn[d][FN_CONV_TILES], (unsigned)((C + 127) / 128), nt, 1, 128, 1, 1, st, a2);
            return;
        }
    }
    void* args[8] = { &cur, &C, &T, &weight, &dyn, &hist_slot, &trace_slot, &ch_off };
    kl_launch(G->fn[d][FN_CONVOLVE], (unsigned)((C + 127) / 128), 1, 1, 128, 1, 1, st, args);
}

static void run_k_residual(const GpuState* G, int d, cudaStream_t st,
                           float* cur, const float* a, const float* b, int n, int do_add) {
    void* args[5] = { &cur, &a, &b, &n, &do_add };
    kl_launch(G->fn[d][FN_RESIDUAL], (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, st, args);
}

/* ---------------------------------------------------------------- GPU Layer Forward & Hooks */
static void gpu_sync_copy_vec(GpuState* G, int src_d, const float* d_src, int dst_d, float* d_dst, size_t n_floats) {
    if (src_d == dst_d) {
        if (d_src != d_dst) {
            cudaSetDevice(G->devs[dst_d]);
            cudaMemcpyAsync(d_dst, d_src, n_floats * sizeof(float), cudaMemcpyDeviceToDevice, G->stream[dst_d]);
        }
        return;
    }
    size_t bytes = n_floats * sizeof(float);
    cudaSetDevice(G->devs[src_d]);
    cudaMemcpyAsync(G->h_pin_f, d_src, bytes, cudaMemcpyDeviceToHost, G->stream[src_d]);
    cudaStreamSynchronize(G->stream[src_d]);
    cudaSetDevice(G->devs[dst_d]);
    cudaMemcpyAsync(d_dst, G->h_pin_f, bytes, cudaMemcpyHostToDevice, G->stream[dst_d]);
    cudaStreamSynchronize(G->stream[dst_d]);
}

/* the argument block of pf_core's k_fa_* kernels (kindi/pf_core.cu struct FaArgs, same field order and types) */
typedef struct {
    const float* q; long long qst, qsh;
    const void* k; const void* v; long long kst, ksh;
    float* o; long long ost, osh;
    int T, Hq, Hkv;
    long long pos0;
    int cap, window;
    float scale;
    const float* btab; int bn;
    const float* br; long long brst, brsh;
    const float* sink; long long sst, ssh;
    const float* gate; long long gst;
} IkFaArgs;
#define IK_FA_ROWS 64             /* (PF_ROWS of pf_core: query rows per block) */

/* ---- P4: prompt chunks' experts on the shared grouped int8 tensor-core kernel (qx_gpu.cu k_xtile_ink_*, sorted by
   pf_core k_moe_sort on the card: no host round trip). KINDI_INKLING_XT=0: the per-expert dp4a kernels (A/B). */
static int g_xt_off = -1;
static int xt_type_ok(int ty) { return ty == TY_NVFP4 || ty == TY_Q8; }

static int xt_build_mats(GpuState* G, int d, GpuPhysLayer* gl) {
    if (gl->xt_state) return gl->xt_state;
    gl->xt_state = -1;
    int q5 = gl->exp_gu_type == TY_Q5K;
    if (!(xt_type_ok(gl->exp_gu_type) || q5) || !xt_type_ok(gl->exp_dn_type) || gl->n_resident_experts != IK_NE)
        return -1;
    if (q5) {   /* gate rows 0 .. FF - 1 then up rows, (K / 256) * 176 bytes each, in the gate/up "scales" slab */
        const uint8_t** h5 = (const uint8_t**)calloc((size_t)IK_NE * 3, sizeof(void*));
        if (!h5) return -1;
        size_t rb = (size_t)(IK_D / 256) * 176;
        for (int e = 0; e < IK_NE; e++) {
            if (!gl->d_exp_gu_sc[e]) { free(h5); return -1; }
            h5[3 * e] = gl->d_exp_gu_sc[e];
            h5[3 * e + 1] = gl->d_exp_gu_sc[e] + (size_t)IK_FF * rb;
        }
        cudaSetDevice(G->devs[d]);
        if (cudaMalloc((void**)&gl->d_xt_mats_q5, (size_t)IK_NE * 3 * sizeof(void*)) != cudaSuccess) { free(h5); return -1; }
        cudaMemcpy((void*)gl->d_xt_mats_q5, h5, (size_t)IK_NE * 3 * sizeof(void*), cudaMemcpyHostToDevice);
        free(h5);
    }
    const uint8_t** h = (const uint8_t**)calloc((size_t)IK_NE * 9, sizeof(void*));
    if (!h) return -1;
    int gnv = gl->exp_gu_type == TY_NVFP4;
    /* up rows follow the gate rows: FF / 16 row groups of K / 64 (NVFP4) or K / 32 (Q8) blocks */
    size_t upg = (size_t)(IK_FF / 16) * (gnv ? IK_D / 64 : IK_D / 32);
    size_t scb = gnv ? 64 : 32;
    for (int e = 0; e < IK_NE; e++) {
        const uint8_t** m = h + (size_t)e * 9;
        m[0] = gl->d_exp_gu_sc[e]; m[1] = q5 ? gl->d_exp_gu_sc[e] : gl->d_exp_gu_qs[e];   /* (Q5_K: unused) */
        m[2] = (gl->has_exp_scale && gl->d_exp_gu_scale) ? (const uint8_t*)(gl->d_exp_gu_scale + e) : NULL;
        m[3] = gl->d_exp_gu_sc[e] ? gl->d_exp_gu_sc[e] + upg * scb : NULL;
        m[4] = gl->d_exp_gu_qs[e] ? gl->d_exp_gu_qs[e] + upg * 512 : NULL;
        m[5] = m[2];
        m[6] = gl->d_exp_dn_sc[e]; m[7] = gl->d_exp_dn_qs[e];
        m[8] = (gl->has_exp_scale && gl->d_exp_dn_scale) ? (const uint8_t*)(gl->d_exp_dn_scale + e) : NULL;
        if (!m[0] || !m[1] || !m[6] || !m[7]) { free(h); return -1; }
    }
    cudaSetDevice(G->devs[d]);
    if (cudaMalloc((void**)&gl->d_xt_mats, (size_t)IK_NE * 9 * sizeof(void*)) != cudaSuccess) { free(h); return -1; }
    cudaMemcpy((void*)gl->d_xt_mats, h, (size_t)IK_NE * 9 * sizeof(void*), cudaMemcpyHostToDevice);
    free(h);
    gl->xt_state = 1;
    return 1;
}

static int launch_xt_moe(GpuState* G, int d, cudaStream_t st, GpuPhysLayer* gl, int T) {
    if (g_xt_off < 0) { const char* e = getenv("KINDI_INKLING_XT"); g_xt_off = (e && *e == '0') ? 1 : 0; }
    if (g_xt_off || T <= IK_MV_TMAX || !G->xt_sort[d] || !G->xt_tiles[d]) return 0;
    if (xt_build_mats(G, d, gl) != 1) return 0;
    int q5 = gl->exp_gu_type == TY_Q5K;
    CUfunction fgu = q5 ? G->xt_q5[d] : gl->exp_gu_type == TY_NVFP4 ? G->xt_nv[d] : G->xt_q8[d];
    CUfunction fdn = gl->exp_dn_type == TY_NVFP4 ? G->xt_nv[d] : G->xt_q8[d];
    if (!fgu || !fdn) return 0;
    int nsel = IK_NU, n_exp = IK_NE, bn = 64, np = T * IK_NU;
    int maxtiles = (np + 63) / 64 + IK_NE;
    CUresult r;
    {
        void* a[11] = { &G->d_sel[d], &T, &nsel, &n_exp, &bn, &maxtiles, &G->xt_pstart[d], &G->xt_ptok[d],
                        &G->xt_pslot[d], &G->xt_tiles[d], &G->xt_info[d] };
        r = fn_cuLaunchKernel(G->xt_sort[d], 1, 1, 1, 1024, 1, 1, 0, (CUstream)st, a, NULL);
        if (r != CUDA_SUCCESS) goto fail;
    }
    if (q5) {   /* the K-quant kernel takes one activation step per 256 values */
        int K = IK_D;
        void* a[4] = { &G->ffnin[d], &K, &G->xt_xq256[d], &G->xt_xs256[d] };
        kl_launch(G->fn[d][FN_QUANT_AB256], (unsigned)(IK_D / 256), (unsigned)T, 1, 256, 1, 1, st, a);
    }
    {
        int cols = IK_D, ab = q5 ? 256 : 32, ubase = 0, in_pair = 0, ldo = IK_FF;
        const uint8_t* const* mats = q5 ? gl->d_xt_mats_q5 : gl->d_xt_mats;
        const void* xq = q5 ? (const void*)G->xt_xq256[d] : (const void*)G->xq4[d];
        const float* xs = q5 ? G->xt_xs256[d] : G->xd[d];
        for (int part = 0; part < 2; part++) {
            float* out = part ? G->xt_u[d] : G->xt_g[d];
            void* a[14] = { &cols, &ab, &mats, &part, &ubase, &G->xt_tiles[d], &G->xt_ptok[d], &G->xt_pslot[d], &nsel,
                            &in_pair, &xq, &xs, &out, &ldo };
            r = fn_cuLaunchKernel(fgu, IK_FF / 128, (unsigned)maxtiles, 1, 256, 1, 1, 0, (CUstream)st, a, NULL);
            if (r != CUDA_SUCCESS) goto fail;
        }
    }
    {   /* the activation and its int8 rows in one pass */
        void* a[4] = { &G->xt_g[d], &G->xt_u[d], &G->hq4[d], &G->hd[d] };
        kl_launch(G->fn[d][FN_XT_SITU_Q], (unsigned)(((IK_FF >> 5) + 3) / 4), (unsigned)np, 1, 32, 4, 1, st, a);
    }
    {
        int cols = IK_FF, ab = 32, ubase = 0, in_pair = 1, ldo = IK_D, part = 2;
        const uint8_t* const* mats = gl->d_xt_mats;
        void* a[14] = { &cols, &ab, &mats, &part, &ubase, &G->xt_tiles[d], &G->xt_ptok[d], &G->xt_pslot[d], &nsel,
                        &in_pair, &G->hq4[d], &G->hd[d], &G->exps_out[d], &ldo };
        r = fn_cuLaunchKernel(fdn, IK_D / 128, (unsigned)maxtiles, 1, 256, 1, 1, 0, (CUstream)st, a, NULL);
        if (r != CUDA_SUCCESS) goto fail;
    }
    g_launch_n += 4;
    return 1;
fail:
    fprintf(stderr, "inkling2_gpu: grouped expert kernel launch failed (CUresult=%d); per-expert kernels from now on\n",
            (int)r);
    G->xt_sort[d] = NULL;
    return 0;   /* (the per-expert path recomputes every pair) */
}

/* P4 kernels for device index d (pf_core k_moe_sort; qx_gpu k_xtile_ink_nvfp4 / k_xtile_ink_q8), with the buffers */
int ik_gpu_set_xtile(void* ctx, int d, void* sort_fn, void* nv_fn, void* q8_fn, void* q5_fn) {
    GpuState* G = (GpuState*)ctx;
    if (!G || d < 0 || d >= G->n_dev) return -1;
    cudaSetDevice(G->devs[d]);
    size_t np = (size_t)G->max_batch * IK_NU, maxtiles = (np + 63) / 64 + IK_NE;
    if (!G->xt_tiles[d]) {
        if (cudaMalloc((void**)&G->xt_pstart[d], (IK_NE + 1) * sizeof(int)) != cudaSuccess ||
            cudaMalloc((void**)&G->xt_ptok[d], np * sizeof(int)) != cudaSuccess ||
            cudaMalloc((void**)&G->xt_pslot[d], np * sizeof(int)) != cudaSuccess ||
            cudaMalloc((void**)&G->xt_info[d], 4 * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&G->xt_tiles[d], maxtiles * 4 * sizeof(int)) != cudaSuccess ||
            cudaMalloc((void**)&G->xt_g[d], np * IK_FF * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&G->xt_u[d], np * IK_FF * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**)&G->xt_xq256[d], (size_t)G->max_batch * IK_D) != cudaSuccess ||
            cudaMalloc((void**)&G->xt_xs256[d], (size_t)G->max_batch * (IK_D / 256) * sizeof(float)) != cudaSuccess) {
            G->xt_tiles[d] = NULL;
            return -2;
        }
    }
    G->xt_sort[d] = (CUfunction)sort_fn;
    G->xt_nv[d] = (CUfunction)nv_fn;
    G->xt_q8[d] = (CUfunction)q8_fn;
    G->xt_q5[d] = (CUfunction)q5_fn;
    return 0;
}

/* k_attn_split's partials, allocated once per device (before any graph capture: ik_gpu_init calls it) */
static int att_part_ready(GpuState* G, int d) {
    if (G->att_part[d]) return 1;
    return 0;
}
static void att_part_alloc(GpuState* G, int d) {
    if (G->att_part[d]) return;
    cudaSetDevice(G->devs[d]);
    int ranges = (g_attn_fast_split || g_attn_gqa_tile || g_decode_parallel) && G->n_dev > 1 && G->cc[d] == 35 ? 64 : ATT_NSPLIT_H;
    size_t rows = (size_t)IK_MV_TMAX * IK_NH * ranges;
    if (g_decode_peer_reduce && g_decode_parallel && ranges == 64) rows += IK_NH;
    if (cudaMalloc((void**)&G->att_part[d], rows * (IK_HD + 2) * sizeof(float))
        != cudaSuccess) G->att_part[d] = NULL;
    if (!G->mix_part[d] && cudaMalloc((void**)&G->mix_part[d], (size_t)IK_MV_TMAX * (IK_D / 256) * 25 * sizeof(float))
        != cudaSuccess) G->mix_part[d] = NULL;
}

/* KINDI_INKLING_FA=0: prompt chunks on k_attn_table (A/B) */
static int g_fa_off = -1;

/* a prompt chunk's attention on the shared tiled kernel (P1): T > 8 only (no graph holds a host position) */
static int launch_fa_prefill(GpuState* G, int d, cudaStream_t st, int il, const GpuPhysLayer* gl, int is_swa,
                             int T, int pos0) {
    if (g_fa_off < 0) { const char* e = getenv("KINDI_INKLING_FA"); g_fa_off = (e && *e == '0') ? 1 : 0; }
    if (g_fa_off || !G->fa_fn[d] || T <= IK_MV_TMAX || !gl->rel_bias) return 0;
    IkFaArgs A;
    memset(&A, 0, sizeof(A));
    A.q = G->q[d]; A.qst = IK_NH * IK_HD; A.qsh = IK_HD;
    A.k = G->kv_k[il]; A.v = G->kv_v[il]; A.kst = IK_NKV * IK_HD; A.ksh = IK_HD;
    A.o = G->attn[d]; A.ost = IK_NH * IK_HD; A.osh = IK_HD;
    A.T = T; A.Hq = IK_NH; A.Hkv = IK_NKV;
    A.pos0 = pos0;
    A.cap = is_swa ? G->kv_cap[il] : 0;
    A.window = is_swa ? IK_SWA : 0;
    A.scale = 1.0f / sqrtf((float)IK_HD);
    A.btab = gl->rel_bias; A.bn = IK_RELEXT + 1;          /* (row IK_RELEXT is zero: no bias from 1,024 on) */
    A.br = G->r[d]; A.brst = IK_NH * IK_NREL; A.brsh = IK_NREL;
    A.sink = G->sinks[d]; A.sst = IK_NH; A.ssh = 1;
    A.gate = G->g[d]; A.gst = IK_QDIM;
    int tpb = IK_FA_ROWS / (IK_NH / IK_NKV);
    void* args[1] = { &A };
    CUresult r = fn_cuLaunchKernel(G->fa_fn[d], (unsigned)((T + tpb - 1) / tpb), (unsigned)IK_NKV, 1, 128, 1, 1,
                                   (unsigned)G->fa_smem[d], (CUstream)st, args, NULL);
    g_launch_n++;
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "inkling2_gpu: tiled prefill attention launch failed (CUresult=%d); k_attn_table from now on\n",
                (int)r);
        G->fa_fn[d] = NULL;
        return 0;
    }
    return 1;
}

static void launch_moe_bucket(GpuState* G, int d, cudaStream_t st, GpuPhysLayer* expert, int T,
                              const void* const* resident_override) {
    const void* const* resident = resident_override ? resident_override :
        (const void* const*)expert->d_ptrs_gu_sc;
    if (G->bucket_one && T == 1 && G->n_dev == 2 && G->cc[d] == 35) {
        void* args[] = { &G->d_sel[d], &resident, &G->d_uniq_e[d],
                         &G->d_u_off[d], &G->d_tok_idx[d], &G->d_tok_slot[d],
                         &G->d_uniq_n[d], &G->d_has_cold[d] };
        kl_launch(G->fn[d][FN_BUCKET_ONE], 1, 1, 1, 32, 1, 1, st, args);
        G->bucket_one_calls[d]++;
        return;
    }
    if (T * IK_NU <= 64 && !g_bucketp_off) {
        void* args[] = { &T, &G->d_sel[d], &resident,
                         &G->d_uniq_e[d], &G->d_u_off[d], &G->d_tok_idx[d], &G->d_tok_slot[d],
                         &G->d_uniq_n[d], &G->d_has_cold[d] };
        kl_launch(G->fn[d][FN_BUCKET_P], 1, 1, 1, 64, 1, 1, st, args);
        G->parallel_bucket_calls++;
        return;
    }
    int total = T * IK_NU;
    if (G->prompt_bucket_enabled && G->cc[d] == 35 && T <= G->max_batch &&
        total >= IK_PROMPT_BUCKET_TILE * 4) {
        int capacity = (G->max_batch * IK_NU + IK_PROMPT_BUCKET_TILE - 1) / IK_PROMPT_BUCKET_TILE;
        int** scratch = &G->prompt_bucket_scratch[d];
        if (*scratch || cudaMalloc((void**)scratch, (size_t)(2 * capacity + 1) * IK_NE * sizeof(int)) == cudaSuccess) {
            int tiles = (total + IK_PROMPT_BUCKET_TILE - 1) / IK_PROMPT_BUCKET_TILE;
            int* counts = *scratch;
            int* first = counts + capacity * IK_NE;
            int* expert_start = first + capacity * IK_NE;
            void* hist[] = { &total, &G->d_sel[d], &resident, &counts, &first };
            void* prefix[] = { &total, &tiles, &counts, &first, &expert_start, &G->d_uniq_e[d],
                               &G->d_u_off[d], &G->d_uniq_n[d], &G->d_has_cold[d] };
            void* scatter[] = { &total, &G->d_sel[d], &resident, &counts, &expert_start,
                                &G->d_tok_idx[d], &G->d_tok_slot[d] };
            kl_launch(G->fn[d][FN_BUCKET_PROMPT_HISTOGRAM], tiles, 1, 1, IK_PROMPT_BUCKET_TILE, 1, 1, st, hist);
            kl_launch(G->fn[d][FN_BUCKET_PROMPT_PREFIX], 1, 1, 1, IK_NE, 1, 1, st, prefix);
            kl_launch(G->fn[d][FN_BUCKET_PROMPT_SCATTER], tiles, 1, 1, IK_PROMPT_BUCKET_TILE, 1, 1, st, scatter);
            G->prompt_bucket_calls[d]++;
            return;
        }
        cudaGetLastError();
    }
    const uint8_t* null_mask = NULL;
    void* table[] = { &T, &G->d_sel[d], &resident, &null_mask,
                      &G->d_uniq_e[d], &G->d_u_off[d], &G->d_tok_idx[d], &G->d_tok_slot[d],
                      &G->d_uniq_n[d], &G->d_has_cold[d] };
    kl_launch(G->fn[d][FN_BUCKET_MOE], 1, 1, 1, IK_NE, 1, 1, st, table);
}

void ik_gpu_set_bucket_one(void* ctx, int enabled) {
    GpuState* G = ctx;
    if (G) G->bucket_one = enabled != 0;
}

unsigned int ik_gpu_one_token_bucket_calls(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->bucket_one_calls[d] : 0;
}

int ik_gpu_parallel_bucket_calls(void* ctx) {
    GpuState* G = ctx;
    return G ? G->parallel_bucket_calls : 0;
}

void ik_gpu_set_prompt_bucket(void* ctx, int enabled) {
    GpuState* G = ctx;
    if (G) G->prompt_bucket_enabled = enabled != 0;
}

unsigned int ik_gpu_prompt_bucket_calls(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->prompt_bucket_calls[d] : 0;
}

static void launch_layer_expert_shard(GpuState* G, int d, cudaStream_t st,
                                      GpuPhysLayer* expert, int T, int shard, int exact) {
    launch_moe_bucket(G, d, st, expert, T, NULL);
    int pairs = T * IK_NU;
    int slots = pairs < IK_NE ? pairs : IK_NE;
    if (!(g_moe_blas && pairs >= 256 * IK_NU && !G->moe_blas_failed[d] &&
          launch_moe_blas(G, d, st, expert, slots))) {
        launch_static_moe_kernels(G, d, st, expert, T, pairs, slots);
    }
    if (!exact) {
        void* reduce[] = { &G->exps_out[d], &G->d_sel[d], &G->d_wsel[d], &T, &shard, &G->o[d] };
        kl_launch(G->fn[d][FN_MOE_REDUCE_SHARD], (IK_D + 255) / 256, T, 1, 256, 1, 1, st, reduce);
    }
}

static int launch_local_expert_parity(GpuState* G, int d, cudaStream_t st, GpuPhysLayer* gl, int T) {
    if (!g_local_expert_parity || G->n_dev != 2 || G->cc[d] != 35 || T < 256 ||
        G->use_dcache || gl->n_resident_experts != IK_NE || !g_moe_blas ||
        (gl->exp_gu_type != TY_NVFP4 && gl->exp_gu_type != TY_Q5K) ||
        (gl->exp_dn_type != TY_NVFP4 && gl->exp_dn_type != TY_Q8))
        return 0;
    const void*** masked = &G->expert_local_parity_mask[d];
    if (!*masked && cudaMalloc((void**)masked, IK_NE * sizeof(void*)) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    /* Preserve the packed expert batches of the parity-striped path while
       computing both shards on the owner, then reduce in original slot order. */
    for (int shard = 0; shard < 2; ++shard) {
        void* mask[] = { &gl->d_ptrs_gu_sc, masked, &shard };
        kl_launch(G->fn[d][FN_BUCKET_MASK_RESIDENT_SHARD], 1, 1, 1, IK_NE, 1, 1, st, mask);
        launch_moe_bucket(G, d, st, gl, T, *masked);
        if (G->moe_blas_failed[d] || !launch_moe_blas(G, d, st, gl, IK_NE))
            launch_static_moe_kernels(G, d, st, gl, T, T * IK_NU, IK_NE);
    }
    G->expert_local_parity_calls[d]++;
    return 1;
}

unsigned int ik_gpu_expert_local_parity_calls(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->expert_local_parity_calls[d] : 0;
}

/* Each upload waits only for its corresponding download. The pinned slab
   remains owned by this transfer until the last upload finishes. */
static int copy_expert_pipeline(GpuState* G, int src_d, int dst_d,
                             size_t bytes) {
    int mib = g_expert_pipeline;
    if (G->expert_pipeline_disabled || src_d == dst_d ||
        (mib != 2 && mib != 4 && mib != 8 && mib != 16)) return 0;
    size_t chunk = (size_t)mib << 20;
    size_t capacity = (size_t)G->max_batch * IK_NU * IK_D * sizeof(float);
    if (bytes < 2 * chunk || bytes > capacity) return 0;
    size_t segments = (bytes + chunk - 1) / chunk;
    if (segments > IK_EXPERT_COPY_EVENTS) return 0;

    cudaStream_t source_stream = G->stream[src_d];
    cudaStream_t target_stream = g_expert_pipeline_copy_stream ? G->xfer_stream[dst_d] : G->stream[dst_d];
    uint8_t* pinned = (uint8_t*)G->h_pin_exps;
    const uint8_t* source = (const uint8_t*)G->cross_expert[src_d];
    uint8_t* target = (uint8_t*)G->cross_expert[dst_d];
    if (cudaSetDevice(G->devs[src_d]) != cudaSuccess) goto failed;
    while ((size_t)G->expert_copy_event_count[src_d] < segments) {
        cudaEvent_t event = NULL;
        if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) goto failed;
        G->expert_copy_ready[src_d][G->expert_copy_event_count[src_d]++] = event;
    }
    for (size_t j = 0, at = 0; at < bytes; ++j, at += chunk) {
        size_t length = bytes - at < chunk ? bytes - at : chunk;
        if (cudaMemcpyAsync(pinned + at, source + at,
                            length, cudaMemcpyDeviceToHost, source_stream) != cudaSuccess ||
            cudaEventRecord(G->expert_copy_ready[src_d][j],
                            source_stream) != cudaSuccess) goto failed;
    }

    if (cudaSetDevice(G->devs[dst_d]) != cudaSuccess) goto failed;
    for (size_t j = 0, at = 0; at < bytes; ++j, at += chunk) {
        size_t length = bytes - at < chunk ? bytes - at : chunk;
        if (cudaStreamWaitEvent(target_stream, G->expert_copy_ready[src_d][j], 0)
            != cudaSuccess ||
            cudaMemcpyAsync(target + at, pinned + at,
                            length, cudaMemcpyHostToDevice, target_stream) != cudaSuccess) goto failed;
    }
    if (cudaStreamSynchronize(target_stream) != cudaSuccess) goto failed;
    G->expert_pipeline_calls++;
    G->expert_pipeline_bytes += bytes;
    return 1;

failed:
    cudaSetDevice(G->devs[src_d]);
    cudaStreamSynchronize(source_stream);
    cudaSetDevice(G->devs[dst_d]);
    cudaStreamSynchronize(target_stream);
    cudaGetLastError();
    G->expert_pipeline_disabled = 1;
    return 0;
}

void ik_gpu_expert_pipeline_stats(void* ctx, uint64_t* calls, uint64_t* bytes) {
    GpuState* G = ctx;
    if (calls) *calls = G ? G->expert_pipeline_calls : 0;
    if (bytes) *bytes = G ? G->expert_pipeline_bytes : 0;
}

static int run_expert_parallel(GpuState* G, int d, GpuPhysLayer* gl, int T) {
    int peer = d ^ 1;
    cudaStream_t local = G->stream[d], worker = G->stream[peer];
    size_t vectors = (size_t)T * IK_D * sizeof(float);
    size_t selected = (size_t)T * IK_NU * sizeof(int);
    size_t scores = (size_t)T * IK_NU * sizeof(float);
    int exact = G->h_cross_expert_map != NULL;
    const int blocks = (IK_D + 255) / 256;

    CK(cudaSetDevice(G->devs[d]));
    CK(cudaMemcpyAsync(G->h_pin_f, G->ffnin[d], vectors, cudaMemcpyDeviceToHost, local));
    CK(cudaMemcpyAsync(G->h_pin_sel, G->d_sel[d], selected, cudaMemcpyDeviceToHost, local));
    if (!exact)
        CK(cudaMemcpyAsync(G->h_pin_wsel, G->d_wsel[d], scores, cudaMemcpyDeviceToHost, local));
    CK(cudaStreamSynchronize(local));
    int remote_count = 0;
    if (exact) {
        G->route_total_slots += (uint64_t)T * IK_NU;
        for (int slot = 0; slot < T * IK_NU; ++slot) {
            int expert = G->h_pin_sel[slot];
            if (expert < 0) {
                G->h_cross_expert_map[slot] = -2;
                G->route_skipped_slots++;
            } else {
                G->h_cross_expert_map[slot] = (expert & 1) ? remote_count++ : -1;
            }
        }
    }
    CK(cudaSetDevice(G->devs[peer]));
    CK(cudaMemcpyAsync(G->ffnin[peer], G->h_pin_f, vectors, cudaMemcpyHostToDevice, worker));
    CK(cudaMemcpyAsync(G->d_sel[peer], G->h_pin_sel, selected, cudaMemcpyHostToDevice, worker));
    if (exact)
        CK(cudaMemcpyAsync(G->cross_expert_map[peer], G->h_cross_expert_map, selected, cudaMemcpyHostToDevice, worker));
    else
        CK(cudaMemcpyAsync(G->d_wsel[peer], G->h_pin_wsel, scores, cudaMemcpyHostToDevice, worker));

    CK(cudaSetDevice(G->devs[d]));
    if (exact)
        CK(cudaMemcpyAsync(G->cross_expert_map[d], G->h_cross_expert_map, selected, cudaMemcpyHostToDevice, local));
    launch_layer_expert_shard(G, d, local, gl, T, 0, exact);
    CK(cudaSetDevice(G->devs[peer]));
    launch_layer_expert_shard(G, peer, worker, gl->expert_peer, T, 1, exact);
    size_t peer_bytes = (size_t)remote_count * IK_D * sizeof(float);
    int transferred = 0;
    if (exact) {
        if (peer_bytes) {
            void* pack[] = { &G->exps_out[peer], &G->cross_expert_map[peer], &G->cross_expert[peer] };
            kl_launch(G->fn[peer][FN_MOE_PACK_PEER], blocks, T * IK_NU, 1, 256, 1, 1, worker, pack);
            transferred = copy_expert_pipeline(G, peer, d, peer_bytes);
            if (!transferred) {
                CK(cudaSetDevice(G->devs[peer]));
                CK(cudaMemcpyAsync(G->h_pin_exps, G->cross_expert[peer], peer_bytes, cudaMemcpyDeviceToHost, worker));
            }
        }
    } else {
        CK(cudaMemcpyAsync(G->h_pin_exps, G->o[peer], vectors, cudaMemcpyDeviceToHost, worker));
    }
    if (!transferred) CK(cudaStreamSynchronize(worker));

    CK(cudaSetDevice(G->devs[d]));
    if (exact) {
        if (peer_bytes && !transferred)
            CK(cudaMemcpyAsync(G->cross_expert[d], G->h_pin_exps, peer_bytes, cudaMemcpyHostToDevice, local));
        void* reduce[] = { &G->exps_out[d], &G->cross_expert[d], &G->cross_expert_map[d], &G->d_wsel[d], &G->o[d] };
        kl_launch(G->fn[d][FN_MOE_REDUCE_PEER], blocks, T, 1, 256, 1, 1, local, reduce);
        G->expert_exact_calls++;
    } else {
        CK(cudaMemcpyAsync(G->tmp3[d], G->h_pin_exps, vectors, cudaMemcpyHostToDevice, local));
        run_k_residual(G, d, local, G->o[d], G->o[d], G->tmp3[d], T * IK_D, 1);
    }
    /* The next layer may use the same pinned output staging area from the other card. */
    CK(cudaStreamSynchronize(local));
    G->expert_parallel_calls++;
    if (gl->exp_gu_type == TY_Q5K) G->expert_q5_calls++;
    return 0;
}

int ik_gpu_expert_parallel_calls(void* ctx) {
    GpuState* G = (GpuState*)ctx;
    return G ? G->expert_parallel_calls : 0;
}

void ik_gpu_set_route_mass_budget(void* ctx, int basis_points) {
    GpuState* G = ctx;
    if (G && basis_points >= 0 && basis_points <= 3000)
        G->route_mass_budget = basis_points / 10000.0f;
}

void ik_gpu_route_mass_stats(void* ctx, uint64_t* slots, uint64_t* skipped) {
    GpuState* G = ctx;
    if (slots) *slots = G ? G->route_total_slots : 0;
    if (skipped) *skipped = G ? G->route_skipped_slots : 0;
}

void ik_gpu_expert_shard_counts(void* ctx, int* q5, int* exact) {
    GpuState* G = ctx;
    if (q5) *q5 = G ? G->expert_q5_calls : 0;
    if (exact) *exact = G ? G->expert_exact_calls : 0;
}

static int upload_expert_table(GpuPhysLayer* layer) {
    size_t size = IK_NE * sizeof(void*);
    CK(cudaMalloc((void**)&layer->d_ptrs_gu_sc, size));
    CK(cudaMalloc((void**)&layer->d_ptrs_gu_qs, size));
    CK(cudaMalloc((void**)&layer->d_ptrs_dn_sc, size));
    CK(cudaMalloc((void**)&layer->d_ptrs_dn_qs, size));
    CK(cudaMemcpy(layer->d_ptrs_gu_sc, layer->d_exp_gu_sc, size, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(layer->d_ptrs_gu_qs, layer->d_exp_gu_qs, size, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(layer->d_ptrs_dn_sc, layer->d_exp_dn_sc, size, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(layer->d_ptrs_dn_qs, layer->d_exp_dn_qs, size, cudaMemcpyHostToDevice));
    return 0;
}

static void free_sharded_expert_table(GpuPhysLayer* layer) {
    /* Q5 and Q8 have individual allocations. NVFP4 pointers refer into the static slab. */
    if (layer->exp_gu_type == TY_Q5K) {
        for (int e = 0; e < IK_NE; ++e) {
            if (layer->d_exp_gu_sc[e]) cudaFree((void*)layer->d_exp_gu_sc[e]);
            if (layer->d_exp_dn_sc[e]) cudaFree((void*)layer->d_exp_dn_sc[e]);
            if (layer->d_exp_dn_qs[e]) cudaFree((void*)layer->d_exp_dn_qs[e]);
        }
    }
    cudaFree((void*)layer->d_ptrs_gu_sc);
    cudaFree((void*)layer->d_ptrs_gu_qs);
    cudaFree((void*)layer->d_ptrs_dn_sc);
    cudaFree((void*)layer->d_ptrs_dn_qs);
    cudaFree(layer->d_exp_gu_scale);
    cudaFree(layer->d_exp_dn_scale);
}

struct IkAttnBlas {
    float* storage;
    float *q, *y, *k, *v, *score, *maxima, *mass, *prev;
    uint16_t* peer_kv;
    float* relative_scores;
    int relative_failed, relative_calls;
    uint64_t swa_gemm_pairs;
    int launches, parallel_calls, swa_calls;
};

static int alloc_attn_workspace(struct IkAttnBlas* A, int max_batch) {
    size_t rows = (size_t)max_batch * IK_NH;
    size_t query = rows * IK_HD;
    size_t panel = (size_t)IK_ATTN_BLAS_KEYS * IK_NKV * IK_HD;
    size_t score = (size_t)IK_ATTN_BLAS_QUERIES * IK_NH * IK_ATTN_BLAS_KEYS;
    if (cudaMalloc((void**)&A->storage, (2 * query + 2 * panel + score + 3 * rows) * sizeof(float))
        != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    A->q = A->storage;
    A->y = A->q + query;
    A->k = A->y + query;
    A->v = A->k + panel;
    A->score = A->v + panel;
    A->maxima = A->score + score;
    A->mass = A->maxima + rows;
    A->prev = A->mass + rows;
    return 1;
}

static void free_attn_workspace(struct IkAttnBlas* A) {
    if (A->peer_kv) cudaFree(A->peer_kv);
    if (A->relative_scores) cudaFree(A->relative_scores);
    if (A->storage) cudaFree(A->storage);
    A->peer_kv = NULL;
    A->relative_scores = A->storage = NULL;
    A->relative_failed = 0;
}

static void free_attn_blas(struct IkAttnBlas* A) {
    if (!A) return;
    free_attn_workspace(A);
    free(A);
}

/* A SWA query uses each relative distance at most once, across potentially
   several key panels. Compute the whole short projection as one GEMM. */
static const float* swa_relative_projection(GpuState* G, int d, int T, const float* rel_bias) {
    struct IkAttnBlas* A = G->attn_blas[d];
    struct IkMoeBlas* B = G->moe_blas[d];
    if (!g_swa_rel_blas || A->relative_failed) return NULL;
    if (!A->relative_scores) {
        size_t bytes = (size_t)G->max_batch * IK_NH * IK_RELEXT * sizeof(float);
        if (cudaMalloc((void**)&A->relative_scores, bytes) != cudaSuccess) {
            cudaGetLastError();
            A->relative_failed = 1;
            return NULL;
        }
    }
    int queries = T * IK_NH;
    const float one = 1.0f, zero = 0.0f;
    if (B->gemm(B->handle, 1, 0, IK_RELEXT, queries, IK_NREL, &one,
                rel_bias, IK_NREL, (long long)IK_RELEXT * IK_NREL,
                G->r[d], IK_NREL, (long long)queries * IK_NREL, &zero,
                A->relative_scores, IK_RELEXT, (long long)queries * IK_RELEXT, 1) != 0) {
        A->relative_failed = 1;
        return NULL;
    }
    A->relative_calls++;
    return A->relative_scores;
}

static int run_attn_blas_span(GpuState* G, int d, cudaStream_t st, const uint16_t* kv_k,
                              const uint16_t* kv_v, const float* rel_bias, int T, int pos0,
                              int begin, int end, int ring) {
    struct IkMoeBlas* B = G->moe_blas[d];
    struct IkAttnBlas* A = G->attn_blas[d];
    int rows = T * (IK_NH / IK_NKV);
    int q_per_head = IK_NH / IK_NKV;
    long long query_stride = (long long)rows * IK_HD;
    const float one = 1.0f, zero = 0.0f;
    void* pack_q[] = { &G->q[d], &T, &A->q };
    kl_launch(G->fn[d][FN_ATTN_BLAS_Q], 1, rows, IK_NKV, IK_HD, 1, 1, st, pack_q);

    /* Visit each key panel once, before iterating over its causal query tiles. */
    if (begin && !ring) {
        if (cudaMemsetAsync(A->mass, 0, (size_t)T * IK_NH * sizeof(float), st) != cudaSuccess) return 0;
    }
    int include_sink = ring || begin == 0;
    int window = ring ? IK_SWA : 0;
    int panel = ring ? g_swa_blas_panel : IK_ATTN_BLAS_KEYS;
    const float* packed_bias = ring ? swa_relative_projection(G, d, T, rel_bias) : NULL;
    for (int first = begin; first < end; first += panel) {
        int keys = end - first;
        if (keys > panel) keys = panel;
        int src_first = ring ? first : first - begin;
        void* pack_kv[] = { &kv_k, &kv_v, &src_first, &keys, &ring, &A->k, &A->v };
        kl_launch(G->fn[d][FN_ATTN_BLAS_KV], 1, keys, IK_NKV, IK_HD, 1, 1, st, pack_kv);
        for (int qfirst = 0; qfirst < T; qfirst += IK_ATTN_BLAS_QUERIES) {
            int queries = T - qfirst;
            if (queries > IK_ATTN_BLAS_QUERIES) queries = IK_ATTN_BLAS_QUERIES;
            int last_visible = pos0 + qfirst + queries;
            if (last_visible <= first) continue;
            int first_visible = pos0 + qfirst - window + 1;
            if (ring && first + keys <= first_visible) continue;
            /* A later query tile may start after the initial key panel. Initialize it
               on the first panel that reaches any query in that tile. */
            int init = first == begin || (ring && first <= first_visible);
            int n = queries * q_per_head;
            int score_first = first;
            int score_keys = keys;
            if (ring && g_swa_trim_padding) {
                // Keep the strides of the packed key and value panels.
                if (first_visible > score_first) score_first = first_visible;
                int score_end = first + keys < last_visible ? first + keys : last_visible;
                score_keys = score_end - score_first;
            }
            if (ring) A->swa_gemm_pairs += (uint64_t)score_keys * queries * IK_NH;
            size_t key_offset = (size_t)(score_first - first) * IK_HD;
            float* packed_q = A->q + (size_t)qfirst * q_per_head * IK_HD;
            float* result = A->y + (size_t)qfirst * q_per_head * IK_HD;
            long long scores = (long long)score_keys * n;
            long long kv_stride = (long long)keys * IK_HD;
            if (B->gemm(B->handle, 1, 0, score_keys, n, IK_HD, &one, A->k + key_offset, IK_HD, kv_stride,
                        packed_q, IK_HD, query_stride, &zero, A->score, score_keys, scores, IK_NKV) != 0) {
                G->attn_blas_failed[d] = 1;
                return 0;
            }
            void* softmax[] = { &A->score, &G->r[d], &G->sinks[d], &rel_bias, &T,
                                &qfirst, &n, &pos0, &score_first, &score_keys, &init, &include_sink, &window,
                                &A->maxima, &A->mass, &A->prev, &packed_bias };
            int softmax_kernel = g_attn_blas_local_scores ? FN_ATTN_BLAS_SOFTMAX_LOCAL : FN_ATTN_BLAS_SOFTMAX;
            kl_launch(G->fn[d][softmax_kernel], 1, n, IK_NKV, 512, 1, 1, st, softmax);
            if (!init) {
                void* rescale[] = { &A->y, &A->prev, &T, &qfirst };
                kl_launch(G->fn[d][FN_ATTN_BLAS_RESCALE], n, IK_NKV, 1, IK_HD, 1, 1, st, rescale);
            }
            const float* beta = init ? &zero : &one;
            if (B->gemm(B->handle, 0, 0, IK_HD, n, score_keys, &one, A->v + key_offset, IK_HD, kv_stride,
                        A->score, score_keys, scores, beta, result, IK_HD, query_stride, IK_NKV) != 0) {
                G->attn_blas_failed[d] = 1;
                return 0;
            }
        }
    }

    return 1;
}

static int ensure_attn_workspace(GpuState* G, int d, cudaStream_t st) {
    if (G->attn_blas_failed[d]) return 0;
    struct IkMoeBlas* B = get_blas_handle(G, d, st);
    if (B && !G->attn_blas[d]) G->attn_blas[d] = calloc(1, sizeof(*G->attn_blas[d]));
    struct IkAttnBlas* A = G->attn_blas[d];
    if (!B || !A || (!A->storage && !alloc_attn_workspace(A, G->max_batch))) {
        G->attn_blas_failed[d] = 1;
        return 0;
    }
    return 1;
}

/* Fill only the new part of a linear K/V prefix. Both callers keep the original
   on its owner. A restore or overwrite reduces the valid position explicitly. */
static int stage_attn_peer_prefix(GpuState* G, int d, int il, const float* bias, int tokens) {
    int first = G->peer_prefix_tokens[il];
    if (first >= tokens) return 0;
    if (tokens > IK_DECODE_PEER_KEYS || !bias) return -1;

    int peer = d ^ 1;
    size_t key_bytes = (size_t)IK_NKV * IK_HD * sizeof(uint16_t);
    size_t capacity = IK_DECODE_PEER_KEYS * key_bytes;
    size_t offset = first * key_bytes;
    size_t bytes = (tokens - first) * key_bytes;
    size_t bias_bytes = (size_t)IK_RELEXT * IK_NREL * sizeof(float);
    cudaStream_t owner_stream = G->stream[d], peer_stream = G->stream[peer];
    uint8_t* staging = (uint8_t*)G->h_pin_f;
    if (bytes + bias_bytes > (size_t)G->max_batch * IK_NU * IK_D * sizeof(float)) return -1;
    uint8_t* staging_bias = staging + bytes;

    CK(cudaSetDevice(G->devs[peer]));
    if (!G->decode_replica[il])
        CK(cudaMalloc((void**)&G->decode_replica[il], 2 * capacity + bias_bytes));
    uint8_t* copy = G->decode_replica[il];
    CK(cudaSetDevice(G->devs[d]));
    CK(cudaMemcpyAsync(staging, (const uint8_t*)G->kv_k[il] + offset, bytes, cudaMemcpyDeviceToHost, owner_stream));
    CK(cudaMemcpyAsync(G->h_pin_exps, (const uint8_t*)G->kv_v[il] + offset, bytes, cudaMemcpyDeviceToHost, owner_stream));
    if (!first)
        CK(cudaMemcpyAsync(staging_bias, bias, bias_bytes, cudaMemcpyDeviceToHost, owner_stream));
    CK(cudaStreamSynchronize(owner_stream));

    CK(cudaSetDevice(G->devs[peer]));
    CK(cudaMemcpyAsync(copy + offset, staging, bytes, cudaMemcpyHostToDevice, peer_stream));
    CK(cudaMemcpyAsync(copy + capacity + offset, G->h_pin_exps, bytes, cudaMemcpyHostToDevice, peer_stream));
    if (!first)
        CK(cudaMemcpyAsync(copy + 2 * capacity, staging_bias, bias_bytes, cudaMemcpyHostToDevice, peer_stream));
    CK(cudaStreamSynchronize(peer_stream));
    G->peer_prefix_tokens[il] = tokens;
    return 0;
}

/* This path retains the original K/V cache on its owner. Stage one
   contiguous key range to the second card and merge the two reductions. */
static int run_attn_blas_parallel(GpuState* G, int d, int il, const GpuPhysLayer* gl,
                                  int T, int pos0) {
    int peer = d ^ 1;
    int end = pos0 + T;
    int mid = ((end / 2) / IK_ATTN_BLAS_KEYS) * IK_ATTN_BLAS_KEYS;
    int mirrored = g_prefill_mirror && G->kv_cap[il] >= end && gl->rel_bias;
    int keys = end - mid;
    if (mirrored) {
        if (mid > IK_DECODE_PEER_KEYS) mid = IK_DECODE_PEER_KEYS;
        keys = mid;
    } else if (keys > IK_ATTN_PEER_KEYS) {
        keys = IK_ATTN_PEER_KEYS;
        mid = end - keys;
    }
    if (mid <= 0) return 0;
    cudaStream_t owner_stream = G->stream[d], peer_stream = G->stream[peer];
    CK(cudaSetDevice(G->devs[peer]));
    if (!ensure_attn_workspace(G, peer, peer_stream)) return 0;
    struct IkAttnBlas* A = G->attn_blas[d];
    struct IkAttnBlas* P = G->attn_blas[peer];

    const size_t kv_dim = (size_t)IK_NKV * IK_HD;
    const size_t kv_cap = (size_t)(mirrored ? IK_DECODE_PEER_KEYS : IK_ATTN_PEER_KEYS) * kv_dim;
    const size_t bias_bytes = (size_t)IK_RELEXT * IK_NREL * sizeof(float);
    const size_t kv_bytes = mirrored ? 0 : (size_t)keys * kv_dim * sizeof(uint16_t);
    const size_t q_bytes = (size_t)T * IK_QDIM * sizeof(float);
    const size_t r_bytes = (size_t)T * IK_RDIM * sizeof(float);
    const size_t stats_bytes = (size_t)T * IK_NH * sizeof(float);
    if (kv_bytes + q_bytes + r_bytes + stats_bytes + bias_bytes >
        (size_t)G->max_batch * IK_NU * IK_D * sizeof(float)) return 0;
    if (!mirrored && !P->peer_kv) {
        if (cudaMalloc((void**)&P->peer_kv, 2 * kv_cap * sizeof(uint16_t) + bias_bytes)
            != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
    }

    if (mirrored) {
        int previous = G->peer_prefix_tokens[il];
        if (stage_attn_peer_prefix(G, d, il, gl->rel_bias, keys) != 0) return -1;
        G->peer_prefill_kv_bytes[d] += (size_t)(G->peer_prefix_tokens[il] - previous) * kv_dim * 2 * sizeof(uint16_t);
    }
    uint16_t* peer_k = mirrored ? (uint16_t*)G->decode_replica[il] : P->peer_kv;
    uint16_t* peer_v = peer_k + kv_cap;
    float* peer_bias = (float*)(peer_v + kv_cap);
    unsigned char* staging = (unsigned char*)G->h_pin_f;
    unsigned char* hq = staging + kv_bytes;
    unsigned char* hr = hq + q_bytes;
    unsigned char* hs = hr + r_bytes;
    unsigned char* hb = hs + stats_bytes;
    size_t kv_offset = (size_t)mid * kv_dim;

    CK(cudaSetDevice(G->devs[d]));
    if (!mirrored) {
        CK(cudaMemcpyAsync(staging, G->kv_k[il] + kv_offset, kv_bytes, cudaMemcpyDeviceToHost, owner_stream));
        CK(cudaMemcpyAsync(G->h_pin_exps, G->kv_v[il] + kv_offset, kv_bytes, cudaMemcpyDeviceToHost, owner_stream));
        CK(cudaMemcpyAsync(hb, gl->rel_bias, bias_bytes, cudaMemcpyDeviceToHost, owner_stream));
        G->peer_prefill_kv_bytes[d] += 2 * kv_bytes;
    }
    CK(cudaMemcpyAsync(hq, G->q[d], q_bytes, cudaMemcpyDeviceToHost, owner_stream));
    CK(cudaMemcpyAsync(hr, G->r[d], r_bytes, cudaMemcpyDeviceToHost, owner_stream));
    CK(cudaMemcpyAsync(hs, G->sinks[d], stats_bytes, cudaMemcpyDeviceToHost, owner_stream));
    CK(cudaStreamSynchronize(owner_stream));

    CK(cudaSetDevice(G->devs[peer]));
    if (!mirrored) {
        CK(cudaMemcpyAsync(peer_k, staging, kv_bytes, cudaMemcpyHostToDevice, peer_stream));
        CK(cudaMemcpyAsync(peer_v, G->h_pin_exps, kv_bytes, cudaMemcpyHostToDevice, peer_stream));
        CK(cudaMemcpyAsync(peer_bias, hb, bias_bytes, cudaMemcpyHostToDevice, peer_stream));
    }
    CK(cudaMemcpyAsync(G->q[peer], hq, q_bytes, cudaMemcpyHostToDevice, peer_stream));
    CK(cudaMemcpyAsync(G->r[peer], hr, r_bytes, cudaMemcpyHostToDevice, peer_stream));
    CK(cudaMemcpyAsync(G->sinks[peer], hs, stats_bytes, cudaMemcpyHostToDevice, peer_stream));

    CK(cudaSetDevice(G->devs[d]));
    int owner_begin = mirrored ? mid : 0, owner_end = mirrored ? end : mid;
    int peer_begin = mirrored ? 0 : mid, peer_end = mirrored ? mid : end;
    size_t owner_offset = (size_t)owner_begin * kv_dim;
    if (!run_attn_blas_span(G, d, owner_stream, G->kv_k[il] + owner_offset, G->kv_v[il] + owner_offset,
                            gl->rel_bias, T, pos0, owner_begin, owner_end, 0)) return -1;
    CK(cudaSetDevice(G->devs[peer]));
    if (!run_attn_blas_span(G, peer, peer_stream, peer_k, peer_v, peer_bias, T, pos0, peer_begin, peer_end, 0)) return -1;

    CK(cudaMemcpyAsync(G->h_pin_exps, P->y, q_bytes, cudaMemcpyDeviceToHost, peer_stream));
    CK(cudaMemcpyAsync(staging, P->maxima, stats_bytes, cudaMemcpyDeviceToHost, peer_stream));
    CK(cudaMemcpyAsync(staging + stats_bytes, P->mass, stats_bytes, cudaMemcpyDeviceToHost, peer_stream));
    CK(cudaStreamSynchronize(peer_stream));

    CK(cudaSetDevice(G->devs[d]));
    /* The packed queries, scores and retention factors are consumed by the
       owner's last panel, so the merge can use those buffers on its stream. */
    CK(cudaMemcpyAsync(A->q, G->h_pin_exps, q_bytes, cudaMemcpyHostToDevice, owner_stream));
    CK(cudaMemcpyAsync(A->score, staging, stats_bytes, cudaMemcpyHostToDevice, owner_stream));
    CK(cudaMemcpyAsync(A->prev, staging + stats_bytes, stats_bytes, cudaMemcpyHostToDevice, owner_stream));
    void* merge[] = { &A->y, &A->maxima, &A->mass, &A->q, &A->score, &A->prev, &G->g[d], &T, &G->attn[d] };
    kl_launch(G->fn[d][FN_ATTN_BLAS_MERGE], 1, T * (IK_NH / IK_NKV), IK_NKV, IK_HD, 1, 1, owner_stream, merge);
    CK(cudaStreamSynchronize(owner_stream));
    A->parallel_calls++;
    if (mirrored) G->peer_prefill_mirror_calls[d]++;
    A->launches++;
    return 1;
}

void ik_gpu_attn_peer_traffic(void* ctx, int d, uint64_t* kv_bytes, int* mirrored_calls) {
    GpuState* G = ctx;
    int valid = G && d >= 0 && d < G->n_dev;
    if (kv_bytes) *kv_bytes = valid ? G->peer_prefill_kv_bytes[d] : 0;
    if (mirrored_calls) *mirrored_calls = valid ? G->peer_prefill_mirror_calls[d] : 0;
}

int ik_gpu_attn_parallel_launches(void* ctx, int d) {
    GpuState* G = (GpuState*)ctx;
    if (!G || d < 0 || d >= G->n_dev || !G->attn_blas[d]) return 0;
    return G->attn_blas[d]->parallel_calls;
}

static int launch_attn_blas(GpuState* G, int d, cudaStream_t st, int il,
                            const GpuPhysLayer* gl, int is_swa, int T, int pos0) {
    if (G->n_dev != 2 || G->cc[d] != 35 || !gl->rel_bias) return 0;
    int ring = is_swa ? G->kv_cap[il] : 0;
    int begin = ring && pos0 >= IK_SWA ? pos0 - IK_SWA + 1 : 0;
    int end = pos0 + T;
    if (is_swa) {
        if ((g_swa_blas_panel != 512 && g_swa_blas_panel != 1024) || T < 128 || end - begin > ring)
            return 0;
    } else if (!g_attn_blas || T < 32 || (!g_attn_blas_early && pos0 < 8192) || end > G->kv_cap[il]) {
        return 0;
    }
    if (!ensure_attn_workspace(G, d, st)) return 0;
    if (!is_swa && g_attn_parallel && G->cc[d ^ 1] == 35 && pos0 >= 16384 && !G->attn_parallel_failed[d]) {
        int result = run_attn_blas_parallel(G, d, il, gl, T, pos0);
        if (result > 0) return 1;
        G->attn_parallel_failed[d] = 1;
        if (result < 0) {
            for (int dd = 0; dd < G->n_dev; ++dd) {
                cudaSetDevice(G->devs[dd]);
                cudaStreamSynchronize(G->stream[dd]);
            }
        }
        cudaSetDevice(G->devs[d]);
    }

    if (!run_attn_blas_span(G, d, st, G->kv_k[il], G->kv_v[il], gl->rel_bias, T, pos0, begin, end, ring))
        return 0;
    struct IkAttnBlas* A = G->attn_blas[d];
    void* finish[] = { &A->y, &A->mass, &G->g[d], &T, &G->attn[d] };
    kl_launch(G->fn[d][FN_ATTN_BLAS_FINISH], 1, T * (IK_NH / IK_NKV), IK_NKV, IK_HD, 1, 1, st, finish);
    A->launches++;
    if (is_swa) A->swa_calls++;
    return 1;
}

int ik_gpu_swa_blas_launches(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev && G->attn_blas[d] ? G->attn_blas[d]->swa_calls : 0;
}

int ik_gpu_swa_relative_launches(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev && G->attn_blas[d] ? G->attn_blas[d]->relative_calls : 0;
}

uint64_t ik_gpu_swa_gemm_pairs(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev && G->attn_blas[d] ? G->attn_blas[d]->swa_gemm_pairs : 0;
}

int ik_gpu_attn_blas_launches(void* ctx, int d) {
    GpuState* G = (GpuState*)ctx;
    if (!G || d < 0 || d >= G->n_dev || !G->attn_blas[d]) return 0;
    return G->attn_blas[d]->launches;
}

static void free_decode_int8(GpuState* G) {
    for (int il = 0; il < IK_NL_VIRT; ++il) {
        for (int remote = 0; remote < 2; ++remote) {
            uint8_t* p = G->decode_int8_rows[remote][il];
            if (!p) continue;
            cudaSetDevice(G->devs[G->layer_dev[lphys(il)] ^ remote]);
            cudaFree(p);
            G->decode_int8_rows[remote][il] = NULL;
        }
    }
    G->decode_int8_valid = 0;
}

static void free_decode_replicas(GpuState* G) {
    free_decode_int8(G);
    for (int il = 0; il < IK_NL_VIRT; ++il) {
        if (!G->decode_replica[il]) continue;
        cudaSetDevice(G->devs[G->layer_dev[lphys(il)] ^ 1]);
        cudaFree(G->decode_replica[il]);
        G->decode_replica[il] = NULL;
        G->peer_prefix_tokens[il] = 0;
    }
    G->decode_replica_ready = 0;
    G->decode_reclaimed_workspace = 0;
}

static void reclaim_decode_workspace(GpuState* G, int pos) {
    size_t replica = (size_t)IK_DECODE_PEER_KEYS * IK_GQADIM * 2 * sizeof(uint16_t)
                   + (size_t)IK_RELEXT * IK_NREL * sizeof(float);
    size_t needed[IK_MAX_DEV] = {0};
    for (int il = 0; il < IK_NL_VIRT; ++il) {
        int ip = lphys(il);
        if (ip % IK_BLOCK_SZ != 5 || !G->kv_k[il] || G->kv_cap[il] < pos) continue;
        int owner = G->layer_dev[ip], peer = owner ^ 1;
        if (!G->decode_replica[il]) needed[peer] += replica;
        if (g_decode_reclaim_int8 && G->decode_int8_enabled && !G->decode_int8_valid) {
            size_t row_bytes = (size_t)IK_NKV * IK_INT8_KV_ROW;
            if (!G->decode_int8_rows[0][il]) needed[owner] += (G->kv_cap[il] - IK_INT8_OWNER_BEGIN) * row_bytes;
            if (!G->decode_int8_rows[1][il]) needed[peer] += IK_DECODE_PEER_KEYS * row_bytes;
        }
    }
    for (int d = 0; d < G->n_dev; ++d) {
        struct IkMoeBlas* B = G->moe_blas[d];
        struct IkAttnBlas* A = G->attn_blas[d];
        int moe_scratch = B && (B->weights || B->dense_weights);
        int attn_scratch = g_decode_reclaim_int8 && A && A->storage;
        if (!needed[d] || (!moe_scratch && !attn_scratch)) continue;
        size_t free_bytes, total_bytes;
        if (cudaSetDevice(G->devs[d]) != cudaSuccess ||
            cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || free_bytes >= needed[d] ||
            cudaStreamSynchronize(G->stream[d]) != cudaSuccess) continue;
        if (moe_scratch) free_moe_workspace(B);
        if (attn_scratch && (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || free_bytes < needed[d]))
            free_attn_workspace(A);
        G->decode_reclaimed_workspace = 1;
        G->decode_reclaim_count++;
    }
}

static void prepare_decode_int8(GpuState* G, int pos) {
    if (!G->decode_int8_enabled || G->decode_int8_valid) return;
    for (int il = 0; il < IK_NL_VIRT; ++il) {
        if (!G->decode_replica[il]) continue;
        int owner = G->layer_dev[lphys(il)];
        for (int remote = 0; remote < 2; ++remote) {
            int d = owner ^ remote;
            int start = remote ? 0 : IK_INT8_OWNER_BEGIN;
            int count = remote ? IK_DECODE_PEER_KEYS : pos - start;
            int capacity = remote ? IK_DECODE_PEER_KEYS : G->kv_cap[il] - start;
            if (count > capacity || cudaSetDevice(G->devs[d]) != cudaSuccess) goto failed;
            uint8_t** rows = &G->decode_int8_rows[remote][il];
            if (!*rows && cudaMalloc((void**)rows, (size_t)capacity * IK_NKV * IK_INT8_KV_ROW) != cudaSuccess)
                goto failed;
            const uint16_t* k = remote ? (const uint16_t*)G->decode_replica[il] : G->kv_k[il] + (size_t)start * IK_GQADIM;
            const uint16_t* v = remote ? k + (size_t)IK_DECODE_PEER_KEYS * IK_GQADIM :
                                        G->kv_v[il] + (size_t)start * IK_GQADIM;
            float* scale_plane = G->decode_int8_aligned ?
                (float*)(*rows + (size_t)capacity * IK_NKV * 2 * IK_HD) : NULL;
            int head_stride = scale_plane && G->decode_int8_head_major ? capacity : 0;
            void* args[] = { &k, &v, rows, &scale_plane, &head_stride };
            kl_launch(G->fn[d][FN_PACK_OLD_KV_INT8], count, IK_NKV, 1, 32, 1, 1, G->stream[d], args);
            if (cudaStreamSynchronize(G->stream[d]) != cudaSuccess) goto failed;
        }
    }
    G->decode_int8_valid = pos;
    return;

failed:
    free_decode_int8(G);
    G->decode_int8_enabled = 0;
    cudaGetLastError();
}

void ik_gpu_set_decode_int8(void* ctx, int on) {
    GpuState* G = ctx;
    if (G) G->decode_int8_enabled = on != 0;
}

void ik_gpu_set_decode_int8_aligned(void* ctx, int on) {
    GpuState* G = ctx;
    int aligned = on != 0;
    if (G && G->decode_int8_aligned != aligned) {
        G->decode_int8_aligned = aligned;
        G->decode_int8_valid = 0;
    }
}

unsigned int ik_gpu_decode_int8_aligned_calls(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->decode_int8_aligned_calls[d] : 0;
}

void ik_gpu_set_decode_int8_head_major(void* ctx, int on) {
    GpuState* G = ctx;
    int enabled = on != 0;
    if (G && G->decode_int8_head_major != enabled) {
        G->decode_int8_head_major = enabled;
        G->decode_int8_valid = 0;
    }
}

unsigned int ik_gpu_decode_int8_head_major_calls(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->decode_int8_head_major_calls[d] : 0;
}

unsigned int ik_gpu_decode_int8_calls(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->decode_int8_calls[d] : 0;
}

void ik_gpu_set_nvfp4_single_mode(void* ctx, int mode) {
    GpuState* G = ctx;
    if (G && mode >= 0 && mode <= 3) G->nvfp4_single_mode = mode;
}

void ik_gpu_set_q5_single_paired(void* ctx, int enabled) {
    GpuState* G = ctx;
    if (G) G->q5_single_paired = enabled != 0;
}

unsigned int ik_gpu_q5_paired_calls(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->q5_paired_calls[d] : 0;
}

unsigned int ik_gpu_nvfp4_single_calls(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->nvfp4_single_calls[d] : 0;
}

unsigned int ik_gpu_nvfp4_paired_calls(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->nvfp4_paired_calls[d] : 0;
}

unsigned int ik_gpu_nvfp4_shared_lut_calls(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->nvfp4_shared_lut_calls[d] : 0;
}

int ik_gpu_prepare_decode_peer(void* ctx, int pos) {
    GpuState* G = ctx;
    if (!G || !g_decode_parallel || G->decode_replica_disabled || G->n_dev != 2 ||
        G->cc[0] != 35 || G->cc[1] != 35 || pos < 49152) return 0;
    if (G->decode_replica_ready) {
        if (g_decode_reclaim && g_decode_reclaim_int8 && !G->decode_int8_valid) reclaim_decode_workspace(G, pos);
        prepare_decode_int8(G, pos);
        return G->decode_replica_ready;
    }
    if (g_decode_reclaim) reclaim_decode_workspace(G, pos);

    int copied = 0;
    for (int il = 0; il < IK_NL_VIRT; ++il) {
        int ip = lphys(il);
        if (ip % IK_BLOCK_SZ != 5 || !G->kv_k[il] || G->kv_cap[il] < pos) continue;
        if (stage_attn_peer_prefix(G, G->layer_dev[ip], il, G->L[ip].rel_bias, IK_DECODE_PEER_KEYS) != 0)
            goto disable;
        copied++;
    }
    G->decode_replica_ready = copied;
    if (copied) prepare_decode_int8(G, pos);
    return copied;

disable:
    for (int d = 0; d < G->n_dev; ++d) {
        cudaSetDevice(G->devs[d]);
        cudaStreamSynchronize(G->stream[d]);
    }
    free_decode_replicas(G);
    G->decode_replica_disabled = 1;
    cudaGetLastError();
    return 0;
}

static void launch_decode_span(GpuState* G, int d, int il, int remote, int pos0, int span,
                               int begin, int count, cudaStream_t st, void** args) {
    uint8_t* kv = G->decode_int8_rows[remote][il];
    int stored_begin = remote ? 0 : IK_INT8_OWNER_BEGIN;
    int int8_count = 0;
    if (G->decode_int8_enabled && G->decode_int8_valid && kv && begin * span >= stored_begin) {
        int end = pos0 - IK_RELEXT + 1;
        if (end > G->decode_int8_valid) end = G->decode_int8_valid;
        int available = end / span - begin;
        if (available > 0) int8_count = available < count ? available : count;
    }
    if (int8_count) {
        const int aligned = G->decode_int8_aligned;
        int capacity = remote ? IK_DECODE_PEER_KEYS : G->kv_cap[il] - stored_begin;
        const float* scale_plane = aligned ? (const float*)(kv + (size_t)capacity * IK_NKV * 2 * IK_HD) : NULL;
        const int head_major = aligned && G->decode_int8_head_major;
        void* quant_args[] = { args[0], args[2], &kv, args[8], args[10], &begin, &stored_begin,
                               &scale_plane, &capacity };
        int fn = aligned ? FN_ATTN_DECODE_SPAN_INT8_ALIGNED : FN_ATTN_DECODE_SPAN_INT8;
        if (head_major) fn = FN_ATTN_DECODE_SPAN_INT8_HEAD_MAJOR;
        kl_launch(G->fn[d][fn], IK_NH, 1, int8_count, 128, 1, 1, st, quant_args);
        G->decode_int8_calls[d]++;
        if (aligned) G->decode_int8_aligned_calls[d]++;
        if (head_major) G->decode_int8_head_major_calls[d]++;
    }
    if (int8_count < count) {
        int tail = begin + int8_count;
        args[11] = &tail;
        int split = g_attn_lookahead ? FN_ATTN_DECODE_SPAN_LOOKAHEAD : FN_ATTN_DECODE_SPAN;
        kl_launch(G->fn[d][split], IK_NH, 1, count-int8_count, 128, 1, 1, st, args);
    }
}

/* Partials are merged in the same order as the single-card split. */
static int launch_decode_parallel(GpuState* G, int d, cudaStream_t local, int il,
                                  const GpuPhysLayer* gl, int is_swa, int T, int pos0) {
    if (!G->decode_replica_ready || !G->decode_replica[il] || is_swa || T != 1 || pos0 < 49152) return 0;
    int peer = d ^ 1;
    if (!G->att_part[d] || !G->att_part[peer]) return 0;
    const int ranges = 64;
    int span = (pos0 + ranges) / ranges;
    int first = IK_DECODE_PEER_KEYS / span;
    if (first > ranges / 2) first = ranges / 2;
    if (first == 0) return 0;
    cudaStream_t worker = G->stream[peer];
    size_t half = (size_t)IK_DECODE_PEER_KEYS * IK_NKV * IK_HD;
    const uint16_t* pk = (const uint16_t*)G->decode_replica[il];
    const uint16_t* pv = pk + half;
    const float* pb = (const float*)(pv + half);
    const float* bias = gl->rel_bias;
    int cap = G->kv_cap[il], zero = 0;
    size_t q_bytes = IK_QDIM * sizeof(float), r_bytes = IK_RDIM * sizeof(float), s_bytes = IK_NH * sizeof(float);
    size_t pitch = (size_t)ranges * (IK_HD + 2) * sizeof(float);
    size_t width = (size_t)first * (IK_HD + 2) * sizeof(float);
    size_t reduced_offset = (size_t)IK_MV_TMAX * IK_NH * ranges * (IK_HD + 2);
    size_t reduced_bytes = IK_NH * (IK_HD + 2) * sizeof(float);
    uint8_t* hq = (uint8_t*)G->h_pin_f;
    uint8_t* hr = hq + q_bytes;
    uint8_t* hs = hr + r_bytes;
    int* hpos = G->h_pin_sel;
    *hpos = pos0;

    CK(cudaMemcpyAsync(hq, G->q[d], q_bytes, cudaMemcpyDeviceToHost, local));
    CK(cudaMemcpyAsync(hr, G->r[d], r_bytes, cudaMemcpyDeviceToHost, local));
    CK(cudaMemcpyAsync(hs, G->sinks[d], s_bytes, cudaMemcpyDeviceToHost, local));
    CK(cudaStreamSynchronize(local));

    CK(cudaSetDevice(G->devs[peer]));
    CK(cudaMemcpyAsync(G->q[peer], hq, q_bytes, cudaMemcpyHostToDevice, worker));
    CK(cudaMemcpyAsync(G->r[peer], hr, r_bytes, cudaMemcpyHostToDevice, worker));
    CK(cudaMemcpyAsync(G->sinks[peer], hs, s_bytes, cudaMemcpyHostToDevice, worker));
    CK(cudaMemcpyAsync(G->d_pos[peer], hpos, sizeof(int), cudaMemcpyHostToDevice, worker));
    void* pa[] = { &G->q[peer], &G->r[peer], &G->sinks[peer], &pb, &pk, &pv,
                   &cap, &zero, &G->d_pos[peer], &T, &G->att_part[peer], &zero };
    launch_decode_span(G, peer, il, 1, pos0, span, 0, first, worker, pa);
    if (g_decode_peer_reduce) {
        float* reduced = G->att_part[peer] + reduced_offset;
        void* reduce[] = { &G->att_part[peer], &first, &reduced };
        kl_launch(G->fn[peer][FN_ATTN_REDUCE_PEER], IK_NH, 1, 1, IK_HD, 1, 1, worker, reduce);
        CK(cudaMemcpyAsync(G->h_pin_exps, reduced, reduced_bytes, cudaMemcpyDeviceToHost, worker));
    } else {
        CK(cudaMemcpy2DAsync(G->h_pin_exps, width, G->att_part[peer], pitch, width, IK_NH,
                             cudaMemcpyDeviceToHost, worker));
    }

    CK(cudaSetDevice(G->devs[d]));
    void* la[] = { &G->q[d], &G->r[d], &G->sinks[d], &bias, &G->kv_k[il], &G->kv_v[il],
                   &cap, &zero, &G->d_pos[d], &T, &G->att_part[d], &first };
    launch_decode_span(G, d, il, 0, pos0, span, first, ranges-first, local, la);
    CK(cudaSetDevice(G->devs[peer]));
    CK(cudaStreamSynchronize(worker));
    CK(cudaSetDevice(G->devs[d]));
    if (g_decode_peer_reduce) {
        float* reduced = G->att_part[d] + reduced_offset;
        CK(cudaMemcpyAsync(reduced, G->h_pin_exps, reduced_bytes, cudaMemcpyHostToDevice, local));
        void* merge[] = { &G->att_part[d], &reduced, &G->g[d], &first, &G->attn[d] };
        kl_launch(G->fn[d][FN_ATTN_MERGE_PEER], IK_NH, 1, 1, IK_HD, 1, 1, local, merge);
    } else {
        CK(cudaMemcpy2DAsync(G->att_part[d], pitch, G->h_pin_exps, width, width, IK_NH,
                             cudaMemcpyHostToDevice, local));
        void* merge[] = { &G->att_part[d], &G->g[d], &T, &G->attn[d] };
        kl_launch(G->fn[d][FN_ATTN_COMBINE64], IK_NH, 1, 1, 128, 1, 1, local, merge);
    }
    /* Later layers also stage data in these pinned host buffers. */
    CK(cudaStreamSynchronize(local));
    G->decode_peer_calls++;
    if (g_attn_lookahead) {
        G->decode_lookahead_calls[d]++;
        G->decode_lookahead_calls[peer]++;
    }
    return 1;
}

int ik_gpu_decode_parallel_launches(void* ctx) {
    GpuState* G = ctx;
    return G ? G->decode_peer_calls : 0;
}

unsigned int ik_gpu_swa_prefill_peer_calls(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->swa_prefill_peer_calls[d] : 0;
}

static int launch_swa_prefill_peer(GpuState* G, int d, int il, int T, int pos0, const float* bias) {
    if (!g_swa_prefill_peer || !g_swa_prefill_prefetch || !bias || g_attn_fast_exp ||
        G->n_dev != 2 || G->cc[0] != 35 || G->cc[1] != 35 || T < 1024) return 0;
    int peer = d ^ 1, half = T / 2, tail = T - half, is_swa = 1;
    int cap = G->kv_cap[il];
    int oldest = pos0 + half - IK_SWA + 1;
    if (oldest < 0) oldest = 0;
    int count = pos0 + T - oldest;
    if (count > cap || cap > IK_SWA + G->max_batch) return 0;
    size_t ring_items = (size_t)cap * IK_GQADIM;
    size_t ring_row_bytes = IK_GQADIM * sizeof(uint16_t);
    size_t bias_bytes = IK_RELEXT * IK_NREL * sizeof(float);
    size_t q_bytes = (size_t)tail * IK_QDIM * sizeof(float);
    size_t r_bytes = (size_t)tail * IK_RDIM * sizeof(float);
    size_t sink_bytes = (size_t)tail * IK_NH * sizeof(float);
    size_t all_bytes = 2 * count * ring_row_bytes + q_bytes + r_bytes + sink_bytes + bias_bytes;
    if (all_bytes > (size_t)G->max_batch * IK_NU * IK_D * sizeof(float)) return 0;
    cudaStream_t local = G->stream[d], worker = G->stream[peer];
    if (!G->swa_peer_input_ready[d]) {
        if (cudaEventCreateWithFlags(&G->swa_peer_input_ready[d], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
    }
    if (!G->swa_peer_scratch[peer]) {
        CK(cudaSetDevice(G->devs[peer]));
        size_t max_ring_bytes = (size_t)(IK_SWA + G->max_batch) * ring_row_bytes;
        cudaError_t status = cudaMalloc((void**)&G->swa_peer_scratch[peer], 2 * max_ring_bytes + bias_bytes);
        CK(cudaSetDevice(G->devs[d]));
        if (status != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
    }
    uint16_t* pk = G->swa_peer_scratch[peer];
    uint16_t* pv = pk + ring_items;
    float* pb = (float*)(pv + ring_items);
    int slot = oldest % cap;
    int first = count < cap - slot ? count : cap - slot;
    size_t row = (size_t)slot * IK_GQADIM;
    const void* source[] = {
        G->kv_k[il] + row, G->kv_k[il], G->kv_v[il] + row, G->kv_v[il],
        G->q[d] + (size_t)half * IK_QDIM, G->r[d] + (size_t)half * IK_RDIM,
        G->sinks[d] + (size_t)half * IK_NH, bias
    };
    void* dest[] = {pk + row, pk, pv + row, pv, G->q[peer], G->r[peer], G->sinks[peer], pb};
    size_t bytes[] = {first * ring_row_bytes, (count-first) * ring_row_bytes,
                      first * ring_row_bytes, (count-first) * ring_row_bytes,
                      q_bytes, r_bytes, sink_bytes, bias_bytes};
    uint8_t* host = (uint8_t*)G->h_pin_f;
    for (int i = 0; i < 8; ++i) {
        if (!bytes[i]) continue;
        CK(cudaMemcpyAsync(host, source[i], bytes[i], cudaMemcpyDeviceToHost, local));
        host += bytes[i];
    }
    CK(cudaEventRecord(G->swa_peer_input_ready[d], local));
    void* owner[] = { &G->q[d], &G->r[d], &G->sinks[d], &bias, &G->kv_k[il], &G->kv_v[il],
                      &G->g[d], &cap, &is_swa, &G->d_pos[d], &half, &G->attn[d] };
    kl_launch(G->fn[d][FN_ATTN_SWA_PREFILL_PREFETCH], IK_NH, half, 1, 128, 1, 1, local, owner);

    CK(cudaSetDevice(G->devs[peer]));
    CK(cudaStreamWaitEvent(worker, G->swa_peer_input_ready[d], 0));
    host = (uint8_t*)G->h_pin_f;
    for (int i = 0; i < 8; ++i) {
        if (!bytes[i]) continue;
        CK(cudaMemcpyAsync(dest[i], host, bytes[i], cudaMemcpyHostToDevice, worker));
        host += bytes[i];
    }
    void* remote[] = { &G->q[peer], &G->r[peer], &G->sinks[peer], &pb, &pk, &pv, &cap,
                       &G->d_pos[peer], &tail, &G->attn[peer], &half };
    kl_launch(G->fn[peer][FN_ATTN_SWA_PREFILL_PEER], IK_NH, tail, 1, 128, 1, 1, worker, remote);
    CK(cudaMemcpyAsync(G->h_pin_exps, G->attn[peer], q_bytes, cudaMemcpyDeviceToHost, worker));
    CK(cudaStreamSynchronize(worker));

    CK(cudaSetDevice(G->devs[d]));
    float* out = G->attn[d] + (size_t)half * IK_QDIM;
    const float* gate = G->g[d] + (size_t)half * IK_QDIM;
    int elements = tail * IK_QDIM;
    CK(cudaMemcpyAsync(out, G->h_pin_exps, q_bytes, cudaMemcpyHostToDevice, local));
    void* finish[] = { &out, &gate, &elements };
    kl_launch(G->fn[d][FN_ATTN_SWA_PREFILL_GATE], (elements + 255) / 256, 1, 1, 256, 1, 1, local, finish);
    CK(cudaStreamSynchronize(local));
    G->swa_prefill_peer_calls[d]++;
    return 1;
}

unsigned int ik_gpu_swa_prefill_prefetch_launches(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->swa_prefill_prefetch_calls[d] : 0;
}

unsigned int ik_gpu_decode_lookahead_launches(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->decode_lookahead_calls[d] : 0;
}

int ik_gpu_decode_workspace_reclaims(void* ctx) {
    GpuState* G = ctx;
    return G ? G->decode_reclaim_count : 0;
}

static void launch_attention_setup(GpuState* G, int d, int il, int ip, int T, int nblk,
                                   int has_msg, float* hist_slot, float* trace_slot) {
    GpuPhysLayer* gl = &G->L[ip];
    cudaStream_t st = G->stream[d];

    cudaMemcpyAsync(G->inpsa[d], G->cur[d], (size_t)T * IK_D * sizeof(float), cudaMemcpyDeviceToDevice, st);

    if (gl->attn_res_q) {
        int nq = (ip % IK_BLOCK_SZ != 5) ? 1 : 3;
        const float* b0 = nblk > 0 ? G->blk[d][0] : NULL;
        const float* b1 = nblk > 1 ? G->blk[d][1] : NULL;
        const float* b2 = nblk > 2 ? G->blk[d][2] : NULL;
        const float* b3 = nblk > 3 ? G->blk[d][3] : NULL;
        if (nq == 1) {
            run_k_mix(G, d, st, b0, b1, b2, b3, nblk, G->cur[d], gl->attn_res_q, 1, T, G->in0[d]);
            cudaMemcpyAsync(G->in1[d], G->in0[d], (size_t)T * IK_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(G->in2[d], G->in0[d], (size_t)T * IK_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
        } else {
            run_k_mix(G, d, st, b0, b1, b2, b3, nblk, G->cur[d], gl->attn_res_q, 3, T, G->tmp3[d]);
            run_k_split3(G, d, st, G->tmp3[d], G->in0[d], G->in1[d], G->in2[d], T);
        }
    } else {
        cudaMemcpyAsync(G->in0[d], G->cur[d], (size_t)T * IK_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(G->in1[d], G->cur[d], (size_t)T * IK_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(G->in2[d], G->cur[d], (size_t)T * IK_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }

    if (has_msg) {
        float* ins[3] = {G->in0[d], G->in1[d], G->in2[d]};
        for (int c = 0; c < 3; c++) run_gpu_ctrl(G, d, st, gl, c, ins[c], G->msg[d] + c * IK_D, T);
    }

    int is_swa = ((ip % IK_BLOCK_SZ) != 5);
    int same_12 = (is_swa && !has_msg);
    if (is_swa && has_msg) {
        run_k_rmsnorm(G, d, st, G->in0[d], G->in0[d], gl->attn_norm, IK_D, T);
        run_k_rmsnorm(G, d, st, G->in1[d], G->in1[d], gl->attn_norm, IK_D, T);
        run_k_rmsnorm(G, d, st, G->in2[d], G->in2[d], gl->attn_norm, IK_D, T);
    } else if (is_swa) {
        run_k_rmsnorm(G, d, st, G->in0[d], G->in0[d], gl->attn_norm, IK_D, T);
        cudaMemcpyAsync(G->in1[d], G->in0[d], (size_t)T * IK_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(G->in2[d], G->in0[d], (size_t)T * IK_D * sizeof(float), cudaMemcpyDeviceToDevice, st);
    } else {
        run_k_rmsnorm(G, d, st, G->in0[d], G->in0[d], gl->q_inp_norm, IK_D, T);
        run_k_rmsnorm(G, d, st, G->in1[d], G->in1[d], gl->k_inp_norm, IK_D, T);
        run_k_rmsnorm(G, d, st, G->in2[d], G->in2[d], gl->v_inp_norm, IK_D, T);
    }

    launch_quant_if_dp4a(G, d, G->in0[d], IK_D, T, G->xq4[d], G->xd[d]);
    if (!same_12) {
        launch_quant_if_dp4a(G, d, G->in1[d], IK_D, T, G->xq4_b[d], G->xd_b[d]);
        launch_quant_if_dp4a(G, d, G->in2[d], IK_D, T, G->xq4_c[d], G->xd_c[d]);
    }
    const int32_t* q1 = same_12 ? G->xq4[d] : G->xq4_b[d];
    const float*   d1 = same_12 ? G->xd[d]  : G->xd_b[d];
    const int32_t* q2 = same_12 ? G->xq4[d] : G->xq4_c[d];
    const float*   d2 = same_12 ? G->xd[d]  : G->xd_c[d];

    {
        const GpuQ8Mat* mm[5] = { &gl->wq, &gl->wk, &gl->wv, &gl->wgate, &gl->wrel };
        const float* xfs[5] = { G->in0[d], G->in1[d], G->in2[d], G->in0[d], G->in0[d] };
        const int32_t* xqs[5] = { G->xq4[d], q1, q2, G->xq4[d], G->xq4[d] };
        const float* xds[5] = { G->xd[d], d1, d2, G->xd[d], G->xd[d] };
        float* ys[5] = { G->q[d], G->k[d], G->v[d], G->g[d], G->r[d] };
        int yss[5] = { IK_QDIM, IK_GQADIM, IK_GQADIM, IK_QDIM, IK_RDIM };
        launch_q8g16_multi(G, d, st, 5, mm, T, xfs, xqs, xds, ys, yss);
    }

    launch_bf16(G, d, st, gl->sink_proj, IK_NH, IK_D, T, G->in0[d], IK_D, G->sinks[d], IK_NH);
    if (!is_swa) {
        launch_bf16(G, d, st, gl->k_conv_proj, IK_NCONV * IK_NKV, IK_D, T, G->in1[d], IK_D, G->kcp[d], IK_NCONV * IK_NKV);
        launch_bf16(G, d, st, gl->v_conv_proj, IK_NCONV * IK_NKV, IK_D, T, G->in2[d], IK_D, G->vcp[d], IK_NCONV * IK_NKV);
    }

    run_k_convolve(G, d, st, G->k[d], IK_GQADIM, T, gl->k_conv, is_swa ? NULL : G->kcp[d], hist_slot, trace_slot, 0);
    run_k_convolve(G, d, st, G->v[d], IK_GQADIM, T, gl->v_conv, is_swa ? NULL : G->vcp[d], hist_slot, trace_slot, IK_GQADIM);

    {
        int kv_cap = G->kv_cap[il];
        void* args[12] = { &G->q[d], &G->k[d], &G->v[d], &G->r[d], &gl->q_clip, &gl->rel_clip,
                           &G->kv_k[il], &G->kv_v[il], &kv_cap, &is_swa, &G->d_pos[d], &T };
        kl_launch(G->fn[d][FN_CLIP_KV], 64, (unsigned)T, 1, 128, 1, 1, st, args);
    }
}

static float local_route_budget(const GpuState* G, int d, const GpuPhysLayer* gl) {
    return !gl->expert_peer && g_local_expert_parity && G->n_dev == 2 && G->cc[d] == 35 &&
        !G->use_dcache && gl->n_resident_experts == IK_NE ? G->route_mass_budget : 0.f;
}

static void launch_ffn_setup(GpuState* G, int d, int ip, int T, int nblk, int has_msg,
                             float* hist_slot, float* trace_slot) {
    GpuPhysLayer* gl = &G->L[ip];
    cudaStream_t st = G->stream[d];

    launch_quant_if_dp4a(G, d, G->attn[d], IK_QDIM, T, G->xq4[d], G->xd[d]);
    launch_q8g16(G, d, st, &gl->wo, T, G->attn[d], G->xq4[d], G->xd[d], G->o[d], IK_D);

    run_k_convolve(G, d, st, G->o[d], IK_D, T, gl->attn_post_conv, NULL, hist_slot, trace_slot, 2 * IK_GQADIM);

    int total_d = T * IK_D;
    if (ip % IK_BLOCK_SZ == 0) {
        int bi = nblk++;
        cudaMemcpyAsync(G->blk[d][bi], G->inpsa[d], (size_t)total_d * sizeof(float), cudaMemcpyDeviceToDevice, st);
        run_k_residual(G, d, st, G->cur[d], G->o[d], NULL, total_d, 0);
    } else {
        run_k_residual(G, d, st, G->cur[d], G->inpsa[d], G->o[d], total_d, 1);
    }

    cudaMemcpyAsync(G->ffninp[d], G->cur[d], (size_t)total_d * sizeof(float), cudaMemcpyDeviceToDevice, st);
    {
        const float* b0 = nblk > 0 ? G->blk[d][0] : NULL;
        const float* b1 = nblk > 1 ? G->blk[d][1] : NULL;
        const float* b2 = nblk > 2 ? G->blk[d][2] : NULL;
        const float* b3 = nblk > 3 ? G->blk[d][3] : NULL;
        run_k_mix(G, d, st, b0, b1, b2, b3, nblk, G->cur[d], gl->ffn_res_q, 1, T, G->ffnin[d]);
    }
    if (has_msg) run_gpu_ctrl(G, d, st, gl, 3, G->ffnin[d], G->msg[d] + 3 * IK_D, T);
    run_k_rmsnorm(G, d, st, G->ffnin[d], G->ffnin[d], gl->ffn_norm, IK_D, T);

    launch_f32(G, d, st, gl->ffn_gate_inp, IK_NE, IK_D, T, G->ffnin[d], IK_D, G->probs[d], IK_NE);
    {
        float route_mass_budget = gl->expert_peer && G->h_cross_expert_map && G->cc[d] == 35
            ? G->route_mass_budget : local_route_budget(G, d, gl);
        void* args[] = { &G->probs[d], &gl->exp_bias, &T, &G->d_sel[d], &G->d_wsel[d], &route_mass_budget };
        kl_launch(G->fn[d][FN_ROUTE_TOPK], (unsigned)T, 1, 1, IK_NE, 1, 1, st, args);
    }
    launch_quant_if_dp4a(G, d, G->ffnin[d], IK_D, T, G->xq4[d], G->xd[d]);

}

struct IkLayerSetupGraph {
    cudaGraphExec_t exec;
    int nblk;
    int has_msg;
    int disabled;
};

unsigned int ik_gpu_attn_setup_graph_replays(void* ctx, int d) {
    GpuState* G = (GpuState*)ctx;
    return G && d >= 0 && d < G->n_dev ? G->attn_setup_replays[d] : 0;
}

unsigned int ik_gpu_ffn_setup_graph_replays(void* ctx, int d) {
    GpuState* G = ctx;
    return G && d >= 0 && d < G->n_dev ? G->ffn_setup_replays[d] : 0;
}

static int replay_layer_setup(GpuState* G, int d, int il, int ip, int T, int nblk,
                              int has_msg, float* hist_slot, float* trace_slot, int ffn) {
    if (!(ffn ? g_ffn_setup_graph : g_attn_setup_graph) || (ffn && G->route_mass_budget > 0.f) ||
        G->layer_setup_graphs_off ||
        T != 1 || G->n_dev != 2 || G->cc[d] != 35 || g_trace != 0 ||
        G->trace_active || G->h_dspark_feat)
        return 0;
    struct IkLayerSetupGraph** slots = ffn ? &G->ffn_setup_graphs : &G->attn_setup_graphs;
    if (!*slots) {
        *slots = calloc(IK_NL_VIRT, sizeof(**slots));
        if (!*slots) return 0;
    }
    struct IkLayerSetupGraph* slot = &(*slots)[il];
    if (slot->disabled) return 0;
    if (slot->exec && (slot->nblk != nblk || slot->has_msg != has_msg)) return 0;

    cudaStream_t st = G->stream[d];
    if (!slot->exec) {
        cudaGraph_t graph = NULL;
        cudaError_t status = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
        if (status == cudaSuccess) {
            if (ffn) launch_ffn_setup(G, d, ip, T, nblk, has_msg, hist_slot, trace_slot);
            else launch_attention_setup(G, d, il, ip, T, nblk, has_msg, hist_slot, trace_slot);
            status = cudaStreamEndCapture(st, &graph);
        }
        if (status == cudaSuccess && graph) {
#if CUDART_VERSION >= 11040
            status = cudaGraphInstantiateWithFlags(&slot->exec, graph, 0);
#else
            status = cudaGraphInstantiate(&slot->exec, graph, NULL, NULL, 0);
#endif
        }
        if (graph) cudaGraphDestroy(graph);
        if (status != cudaSuccess || !slot->exec) {
            if (slot->exec) cudaGraphExecDestroy(slot->exec);
            slot->exec = NULL;
            slot->disabled = 1;
            cudaGetLastError();
            fprintf(stderr, "inkling2_gpu: %s setup graph failed for layer %d (%s)\n",
                    ffn ? "feed-forward" : "attention", il, cudaGetErrorString(status));
            return 0;
        }
        slot->nblk = nblk;
        slot->has_msg = has_msg;
    }

    if (cudaGraphLaunch(slot->exec, st) != cudaSuccess) return -1;
    if (ffn) G->ffn_setup_replays[d]++;
    else G->attn_setup_replays[d]++;
    return 1;
}

static void hc_enqueue_visit(GpuState* G, int d, cudaStream_t st, int il, int uniq_n);

static int gpu_run_layer(GpuState* G, int il, int ip, int T, int pos0,
                         int* p_nblk, int has_msg, int nbank, int use_msg_mix) {
    /* the kernels read the position from G->d_pos (graph-safe); pos0 only for the tiled prompt attention (T > 8) */
    int nblk = *p_nblk;
    int d = G->layer_dev[ip];
    GpuPhysLayer* gl = &G->L[ip];
    cudaSetDevice(G->devs[d]);
    cudaStream_t st = G->stream[d];
    if (!g_prefill_worker && pos0 < IK_DECODE_PEER_KEYS) G->decode_replica_ready = G->decode_int8_valid = 0;
    if (pos0 < G->peer_prefix_tokens[il]) G->peer_prefix_tokens[il] = pos0;
    float* hist_slot = G->d_conv_hist[il];
    float* trace_slot = (G->trace_active && G->context_npass == 0 && G->d_conv_trace[il] && T <= 8) ? G->d_conv_trace[il] : NULL;

    if (use_msg_mix && gl->loop_msg_q) {
        const float* b0 = nbank > 0 ? G->bank[d][0] : NULL;
        const float* b1 = nbank > 1 ? G->bank[d][1] : NULL;
        const float* b2 = nbank > 2 ? G->bank[d][2] : NULL;
        const float* b3 = nbank > 3 ? G->bank[d][3] : NULL;
        run_k_mix(G, d, st, b0, b1, b2, b3, nbank, G->bank_out[d], gl->loop_msg_q, 4, T, G->msg[d]);
        has_msg = 1;
    }

    int is_swa = (ip % IK_BLOCK_SZ != 5);
    int setup = replay_layer_setup(G, d, il, ip, T, nblk, has_msg, hist_slot, trace_slot, 0);
    if (setup < 0) return -1;
    if (!setup) launch_attention_setup(G, d, il, ip, T, nblk, has_msg, hist_slot, trace_slot);

    {
        int kv_cap = G->kv_cap[il];
        void* args[12] = { &G->q[d], &G->r[d], &G->sinks[d], &gl->rel_bias,
                           &G->kv_k[il], &G->kv_v[il], &G->g[d], &kv_cap, &is_swa, &G->d_pos[d], &T, &G->attn[d] };
        int peer_decode = launch_decode_parallel(G, d, st, il, gl, is_swa, T, pos0);
        if (!peer_decode && is_swa)
            peer_decode = launch_swa_prefill_peer(G, d, il, T, pos0, gl->rel_bias);
        if (peer_decode < 0) return -1;
        if (peer_decode || launch_fa_prefill(G, d, st, il, gl, is_swa, T, pos0) ||
            launch_attn_blas(G, d, st, il, gl, is_swa, T, pos0)) {
        } else if ((!is_swa || g_atts_swa) && T <= IK_MV_TMAX && !g_atts_off && att_part_ready(G, d)) {
            /* decode / verify: the keys in ATT_NSPLIT ranges, then the merge (global layers; the sliding-window
               layers too unless KINDI_INKLING_ATTS_SWA=0) */
            void* a1[11] = { &G->q[d], &G->r[d], &G->sinks[d], &gl->rel_bias, &G->kv_k[il], &G->kv_v[il],
                             &kv_cap, &is_swa, &G->d_pos[d], &T, &G->att_part[d] };
            int split = FN_ATTN_SPLIT, merge = FN_ATTN_COMBINE, ranges = ATT_NSPLIT_H;
            if (g_attn_fast_split && G->n_dev > 1 && G->cc[d] == 35) {
                split = FN_ATTN_FAST32;
                if (T == 1 && is_swa) {
                    ranges = G->attn_swa_decode_splits;
                    if (ranges == 4) {
                        split = FN_ATTN_FAST4;
                        merge = FN_ATTN_COMBINE4;
                    } else if (ranges == 8) {
                        split = FN_ATTN_FAST8;
                        merge = FN_ATTN_COMBINE8;
                    } else if (ranges == 16) {
                        split = FN_ATTN_FAST16;
                        merge = FN_ATTN_COMBINE16;
                    } else if (ranges == 64) {
                        split = FN_ATTN_FAST64;
                        merge = FN_ATTN_COMBINE64;
                    }
                } else if (T == 1 && pos0 >= 32768) {
                    split = g_attn_lookahead ? FN_ATTN_FAST64_LOOKAHEAD : FN_ATTN_FAST64;
                    merge = FN_ATTN_COMBINE64;
                    ranges = 64;
                }
            }
            int blocks = IK_NH, threads = 128;
            if (G->n_dev > 1 && G->cc[d] == 35 && !is_swa && T == 1) {
                if (pos0 >= 32768 && (g_attn_gqa_tile == 8 || g_attn_gqa_tile == 16)) {
                    split = g_attn_gqa_tile == 8 ? FN_ATTN_GQA8 : FN_ATTN_GQA16;
                    merge = FN_ATTN_COMBINE64;
                    ranges = 64;
                    blocks = IK_NKV;
                } else if (g_attn_fast_split && pos0 >= 4096 && pos0 < 32768 &&
                           (g_attn_gqa_short == 8 || g_attn_gqa_short == 16)) {
                    split = g_attn_gqa_short == 8 ? FN_ATTN_GQA8_SHORT : FN_ATTN_GQA16_SHORT;
                    blocks = IK_NKV;
                }
                if (blocks == IK_NKV) threads = (IK_NH / IK_NKV) * 128;
            }
            kl_launch(G->fn[d][split], blocks, (unsigned)T, ranges, threads, 1, 1, st, a1);
            if (split == FN_ATTN_FAST64_LOOKAHEAD) G->decode_lookahead_calls[d]++;
            void* a2[4] = { &G->att_part[d], &G->g[d], &T, &G->attn[d] };
            kl_launch(G->fn[d][merge], (unsigned)IK_NH, (unsigned)T, 1, 128, 1, 1, st, a2);
        } else if (g_attn_tile && G->n_dev > 1 && G->cc[d] == 35 && !is_swa && pos0 >= 32768 && T >= 32) {
            kl_launch(G->fn[d][FN_ATTN_TILE], IK_NH, (unsigned)((T + 7) / 8), 1, 256, 1, 1, st, args);
        } else {
            int fn = g_attn_fast_exp && G->cc[d] == 35 && T > IK_MV_TMAX
                ? FN_ATTN_TABLE_FAST_EXP : FN_ATTN_TABLE;
            if (fn == FN_ATTN_TABLE && g_swa_prefill_prefetch && is_swa &&
                G->cc[d] == 35 && T > IK_MV_TMAX) {
                fn = FN_ATTN_SWA_PREFILL_PREFETCH;
                G->swa_prefill_prefetch_calls[d]++;
            }
            kl_launch(G->fn[d][fn], (unsigned)IK_NH, (unsigned)T, 1, 128, 1, 1, st, args);
        }
    }

    setup = replay_layer_setup(G, d, il, ip, T, nblk, has_msg, hist_slot, trace_slot, 1);
    if (setup < 0) return -1;
    if (!setup) launch_ffn_setup(G, d, ip, T, nblk, has_msg, hist_slot, trace_slot);
    if (ip % IK_BLOCK_SZ == 0) nblk++;
    int total_d = T * IK_D;
    float local_budget = local_route_budget(G, d, gl);

    if (gl->expert_peer) {
        CK(run_expert_parallel(G, d, gl, T) == 0 ? cudaSuccess : cudaErrorUnknown);
    } else if (G->use_slot_cache) {
        /* Unified in-graph LRU slot cache (+ optional HostCap O_DIRECT disk ring and prefill staging):
           every expert is GPU-accessible, so zero CPU MoE fallbacks; decode / verify (T <= 8) runs
           inside the captured CUDA graph (with cudaLaunchHostFunc when hostcap is active). */
        launch_moe_bucket(G, d, st, gl, T, NULL);
        int uniq_n = T * IK_NU < IK_NE ? T * IK_NU : IK_NE;
        if (G->hc) hc_enqueue_visit(G, d, st, il, uniq_n);
        int run_slots = (G->n_slot_cache > 0) && (T <= IK_MV_TMAX || G->prefill_stage);
        if (run_slots) {
            void* la[22] = {
                &ip, &G->d_uniq_e[d], &G->d_uniq_n[d], &G->d_static_mask,
                &G->n_slot_cache, &G->slot_stride, &G->d_slot_slab,
                &G->d_slot_key, &G->d_slot_lu, &G->d_slot_clock, &G->d_slot_stats,
                &G->d_all_live_gu_sc, &G->d_all_live_gu_qs, &G->d_all_live_dn_sc, &G->d_all_live_dn_qs,
                &G->d_prist_gu_sc, &G->d_prist_gu_qs, &G->d_prist_dn_sc, &G->d_prist_dn_qs,
                &G->d_exp_layout, &G->d_slot_jobs, &G->d_slot_njobs
            };
            kl_launch(G->fn[d][FN_SLOT_LOOKUP], 1, 1, 1, 32, 1, 1, st, la);
            int max_jobs = uniq_n < IK_SLOT_MAX_JOBS ? uniq_n : IK_SLOT_MAX_JOBS;
            void* fa[2] = { &G->d_slot_jobs, &G->d_slot_njobs };
            kl_launch(G->fn[d][FN_SLOT_FILL], (unsigned)max_jobs, 4, 1, 256, 1, 1, st, fa);
        }
        if (G->hc && (!run_slots || uniq_n > IK_SLOT_MAX_JOBS)) {
            void* ba[14] = {
                &ip, &G->d_uniq_e[d], &G->d_uniq_n[d], &G->d_static_mask,
                &G->n_slot_cache, &G->d_slot_key,
                &G->d_all_live_gu_sc, &G->d_all_live_gu_qs, &G->d_all_live_dn_sc, &G->d_all_live_dn_qs,
                &G->d_prist_gu_sc, &G->d_prist_gu_qs, &G->d_prist_dn_sc, &G->d_prist_dn_qs
            };
            kl_launch(G->fn[d][FN_HC_BIND_LIVE], 1, 1, 1, 32, 1, 1, st, ba);
        }
        launch_static_moe_kernels(G, d, st, gl, T, T * IK_NU, uniq_n);
    } else if (G->use_dcache && gl->exp_gu_type == TY_NVFP4) {
        cudaMemcpyAsync(G->h_pin_sel, G->d_sel[d], (size_t)T * IK_NU * sizeof(int), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        int uniq_e[IK_NE], u_off[IK_NE + 1], tok_idx[IK_MAXB * IK_NU], tok_slot[IK_MAXB * IK_NU];
        int uniq_n = dcache_resolve_experts(G, d, ip, T, G->h_pin_sel, uniq_e, u_off, tok_idx, tok_slot);
        {
            void* args[11] = { &G->d_uniq_e[d], &G->d_u_off[d], &G->d_tok_idx[d],
                               &G->d_act_gu_sc[d], &G->d_act_gu_qs[d], &gl->d_exp_gu_scale,
                               &G->ffnin[d], &G->xq4[d], &G->xd[d], &G->moe_h[d], &uniq_n };
            kl_launch(G->fn[d][FN_NVFP4_GU], (unsigned)(((IK_FF / 16) + 3) / 4), (unsigned)uniq_n, 1, 32, 4, 1, st, args);
        }
        int tot_p = u_off[uniq_n];
        launch_quant_if_dp4a(G, d, G->moe_h[d], IK_FF, tot_p, G->hq4[d], G->hd[d]);
        {
            void* args[12] = { &G->d_uniq_e[d], &G->d_u_off[d], &G->d_tok_idx[d], &G->d_tok_slot[d],
                               &G->d_act_dn_sc[d], &G->d_act_dn_qs[d], &gl->d_exp_dn_scale,
                               &G->moe_h[d], &G->hq4[d], &G->hd[d], &G->exps_out[d], &uniq_n };
            kl_launch(G->fn[d][FN_NVFP4_DN], (unsigned)(((IK_D / 16) + 3) / 4), (unsigned)uniq_n, 1, 32, 4, 1, st, args);
        }
    } else if (launch_local_expert_parity(G, d, st, gl, T)) {
        /* Both expert shards wrote their disjoint original routing slots. */
    } else if (!local_budget && gl->n_resident_experts == IK_NE && !G->use_dcache && launch_xt_moe(G, d, st, gl, T)) {
        /* (prompt chunk: the grouped tensor-core experts wrote every pair's row into exps_out) */
    } else {
        launch_moe_bucket(G, d, st, gl, T, NULL);
        /* One token routes to IK_NU distinct experts. If all are resident, both
           counts are known and the kernels can consume the bucket on this stream. */
        int uniq_n = IK_NU, has_cold = 0;
        if (gl->n_resident_experts == IK_NE) {
            /* all resident: launch over min(T*IK_NU, IK_NE) slots; slots past the bucket's count are empty and exit
               (no read-back, no host sync) */
            uniq_n = T * IK_NU < IK_NE ? T * IK_NU : IK_NE;
        } else {
            cudaMemcpyAsync(G->h_pin_uniq_n, G->d_uniq_n[d], sizeof(int), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(G->h_pin_cold_flag, G->d_has_cold[d], 1, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            uniq_n = *G->h_pin_uniq_n;
            has_cold = (*G->h_pin_cold_flag) != 0;
        }

        if (has_cold) {
            cudaMemcpyAsync(G->h_pin_sel, G->d_sel[d], (size_t)T * IK_NU * sizeof(int), cudaMemcpyDeviceToHost, G->xfer_stream[d]);
            cudaMemcpyAsync(G->h_pin_f, G->ffnin[d], (size_t)T * IK_D * sizeof(float), cudaMemcpyDeviceToHost, G->xfer_stream[d]);
        }

        if (uniq_n > 0) {
            launch_static_moe_kernels(G, d, st, gl, T, T * IK_NU, uniq_n);
        }

        if (has_cold && G->cpu_moe_fn) {
            cudaStreamSynchronize(G->xfer_stream[d]);
            for (int i = 0; i < T * IK_NU; i++) G->h_pin_gpu_mask[i] = gl->on_dev[G->h_pin_sel[i]];
            G->cpu_moe_fn(il, ip, T, G->h_pin_f, G->h_pin_sel, G->h_pin_gpu_mask, G->h_pin_exps);
            if (uniq_n > 0) cudaStreamSynchronize(st);
            int i = 0, tot_slots = T * IK_NU;
            while (i < tot_slots) {
                if (G->h_pin_gpu_mask[i]) { i++; continue; }
                int j = i + 1;
                while (j < tot_slots && !G->h_pin_gpu_mask[j]) j++;
                cudaMemcpyAsync(G->exps_out[d] + (size_t)i * IK_D, G->h_pin_exps + (size_t)i * IK_D,
                                (size_t)(j - i) * IK_D * sizeof(float), cudaMemcpyHostToDevice, st);
                i = j;
            }
        }
    }

    if (!gl->expert_peer) {
        const int* selected = local_budget > 0.f ? G->d_sel[d] : NULL;
        void* args[] = { &G->exps_out[d], &G->d_wsel[d], &T, &G->o[d], &selected };
        kl_launch(G->fn[d][FN_MOE_REDUCE], (unsigned)((IK_D + 255) / 256), (unsigned)T, 1, 256, 1, 1, st, args);
    }
    run_k_convolve(G, d, st, G->o[d], IK_D, T, gl->ffn_post_conv, NULL, hist_slot, trace_slot, 2 * IK_GQADIM + IK_D);
    run_k_residual(G, d, st, G->cur[d], G->ffninp[d], G->o[d], total_d, 1);
    *p_nblk = nblk;
    return 0;
}

static void transfer_blk_state_if_needed(GpuState* G, int src_d, int dst_d, int T, int nblk, int copy_bank, int nbank) {
    if (src_d == dst_d) return;
    size_t vf = (size_t)T * IK_D;
    const float* src[10] = { G->cur[src_d] };
    float* dst[10] = { G->cur[dst_d] };
    int count = 1;
    for (int b = 0; b < nblk; b++) {
        src[count] = G->blk[src_d][b];
        dst[count++] = G->blk[dst_d][b];
    }
    if (copy_bank) {
        for (int b = 0; b < nbank; b++) {
            src[count] = G->bank[src_d][b];
            dst[count++] = G->bank[dst_d][b];
        }
        src[count] = G->bank_out[src_d];
        dst[count++] = G->bank_out[dst_d];
    }

    /* The host slab is also the embedding input. Finish both streams before its next use. */
    if (!g_cross_batch || count == 1 || (size_t)count * T > (size_t)G->max_batch * IK_NU) {
        for (int i = 0; i < count; i++) gpu_sync_copy_vec(G, src_d, src[i], dst_d, dst[i], vf);
        return;
    }
    size_t bytes = vf * sizeof(float);
    cudaSetDevice(G->devs[src_d]);
    for (int i = 0; i < count; i++)
        cudaMemcpyAsync(G->h_pin_f + (size_t)i * vf, src[i], bytes, cudaMemcpyDeviceToHost, G->stream[src_d]);
    cudaStreamSynchronize(G->stream[src_d]);

    cudaSetDevice(G->devs[dst_d]);
    for (int i = 0; i < count; i++)
        cudaMemcpyAsync(dst[i], G->h_pin_f + (size_t)i * vf, bytes, cudaMemcpyHostToDevice, G->stream[dst_d]);
    cudaStreamSynchronize(G->stream[dst_d]);
}

/* the Q4_0 small-T kernel of each card (index = device slot of ik_gpu_init): see g_q4mv_dev; call before init */
void ik_gpu_set_q4mv(int n, const int* modes) {
    for (int d = 0; d < IK_MAX_DEV; d++) g_q4mv_dev[d] = (d < n && modes && modes[d] >= 0 && modes[d] <= 2) ? modes[d] : 0;
}

void ik_gpu_set_dspark_targets(void* ctx, int n, const int* ids, float* h_feat) {
    if (!ctx) return;
    GpuState* G = (GpuState*)ctx;
    if (n < 0) n = 0;
    if (n > 4) n = 4;
    G->dspark_n = n;
    for (int i = 0; i < n; i++) G->dspark_ids[i] = ids[i];
    G->h_dspark_feat = h_feat;
}

static float* gpu_ds_tap_buffer(GpuState* G, int* owner);
static int df2_inject(GpuState* G, int pos0, int T);
static int df2_draft(GpuState* G, int anchor_tok, int pos0, int n_draft, const float* anchor_embd, int* out_toks);
static int df2_state(GpuState* G, int save);
static void df2_set_tap(GpuState* G, int on);
void ik_gpu_df2_free(void* ctx);
void ik_gpu_ds_free(void* ctx);

static int gpu_maybe_tap_dspark(GpuState* G, int visit, int d, int T, const float* d_src) {
    if (G->dspark_n <= 0) return 0;
    int owner = d;
    float* dev_feat = gpu_ds_tap_buffer(G, &owner);
    if (!G->h_dspark_feat && !dev_feat) return 0;
    const size_t width = IK_D * sizeof(float);
    for (int i = 0; i < G->dspark_n; i++) {
        if (G->dspark_ids[i] != visit) continue;
        CK(cudaSetDevice(G->devs[d]));
        if (dev_feat && owner == d) {
            CK(cudaMemcpy2DAsync(dev_feat + (size_t)i * IK_D, 4 * width, d_src, width,
                                 width, (size_t)T, cudaMemcpyDeviceToDevice, G->stream[d]));
            continue;
        }
        CK(cudaMemcpyAsync(G->h_pin_f, d_src, (size_t)T * width, cudaMemcpyDeviceToHost, G->stream[d]));
        CK(cudaStreamSynchronize(G->stream[d]));
        if (dev_feat) {
            CK(cudaSetDevice(G->devs[owner]));
            CK(cudaMemcpy2DAsync(dev_feat + (size_t)i * IK_D, 4 * width, G->h_pin_f, width,
                                 width, (size_t)T, cudaMemcpyHostToDevice, G->stream[owner]));
            CK(cudaStreamSynchronize(G->stream[owner]));
            CK(cudaSetDevice(G->devs[d]));
        } else {
            for (int t = 0; t < T; t++) {
                memcpy(G->h_dspark_feat + ((size_t)t * G->dspark_n + i) * IK_D,
                       G->h_pin_f + (size_t)t * IK_D, width);
            }
        }
    }
    return 0;
}

static int g_df2_last = -1;        /* KINDI_DF2_LAST: which state the drafters' last tap reads (measurement) */
static int g_ik_npass = IK_N_PASS;   /* global default for existing benchmark callers */

static int gpu_context_npass(const GpuState* G) {
    return G->context_npass ? G->context_npass : g_ik_npass;
}

static int gpu_forward_head(GpuState* G, int cur_d, int nblk, int visit, int T,
                            float* logits_out, int need_logits, int* out_tok, int* out_all_toks);
static int gpu_forward_finish(GpuState* G, int T, float* logits_out, int need_logits,
                              int* out_tok, float* out_gap, int* out_all_toks);

enum { IK_WAVEFRONT_MAX = 3, IK_WAVEFRONT_VECTORS = 9 };

typedef struct {
    int chunk, next_stage, busy, nblk, nbank;
    float* buffer;
} IkPrefillPacket;

typedef struct {
    int owner, begin, end;
} IkPrefillStage;

/* The host checkpoint stores each virtual layer in the same order as park_copy. */
static void park_layer_ranges(GpuState* G, int il, int pos, int rings_only, void** device, size_t* bytes) {
    device[0] = G->d_conv_hist[il];
    device[1] = G->kv_k[il];
    device[2] = G->kv_v[il];
    bytes[0] = device[0] ? (size_t)3 * IK_CHSCONV * sizeof(float) : 0;
    int global = lphys(il) % IK_BLOCK_SZ == 5;
    int rows = global ? (rings_only ? 0 : pos) : G->kv_cap[il];
    bytes[1] = device[1] ? (size_t)rows * IK_GQADIM * sizeof(uint16_t) : 0;
    bytes[2] = device[2] ? (size_t)rows * IK_GQADIM * sizeof(uint16_t) : 0;
}

typedef struct {
    GpuState* G;
    const int* tokens;
    int chunks, width, tail, pos0, window;
    int ready, failed, finished, next_chunk, stages, active_workers, final_nblk;
    int physical[IK_NL_VIRT], virtual_layer[IK_NL_VIRT];
    int last_completed[IK_NL_VIRT];
    IkPrefillStage stage[IK_NL_VIRT];
    IkPrefillPacket packets[IK_WAVEFRONT_MAX];
    unsigned int jobs, overlaps;
    uint64_t* stage_timings;
    uint8_t* checkpoint;
    int checkpoint_chunk;
    size_t checkpoint_off[IK_NL_VIRT];
    pthread_mutex_t lock;
    pthread_cond_t wake;
} IkPrefillWavefront;

typedef struct {
    IkPrefillWavefront* plan;
    int device;
} IkPrefillWorker;

/* Packet slots are the activation, four residual blocks, the pre-core snapshot
   and its residual block, then the repeated core's bank and output. */
static int prefill_wavefront_stage(IkPrefillWorker* worker, IkPrefillPacket* packet) {
    IkPrefillWavefront* P = worker->plan;
    GpuState* G = P->G;
    IkPrefillStage stage = P->stage[packet->next_stage];
    int d = worker->device, pos0 = P->pos0 + packet->chunk * P->width;
    int T = packet->chunk == P->chunks - 1 ? P->tail : P->width;
    size_t values = (size_t)T * IK_D, bytes = values * sizeof(float);
    float* host = packet->buffer;
    int nblk = packet->nblk, nbank = packet->nbank;
    CK(cudaSetDevice(G->devs[d]));
    cudaStream_t st = G->stream[d];
    if (!stage.begin) {
        const int* ids = P->tokens + packet->chunk * P->width;
        for (int t = 0; t < T; ++t) h_dequant_tok(G, ids[t], host + (size_t)t * IK_D);
    }
    CK(cudaMemcpyAsync(G->d_pos[d], &pos0, sizeof(pos0), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(G->cur[d], host, bytes, cudaMemcpyHostToDevice, st));
    for (int b = 0; b < nblk; ++b)
        CK(cudaMemcpyAsync(G->blk[d][b], host + (b + 1) * values, bytes, cudaMemcpyHostToDevice, st));
    if (nbank) {
        CK(cudaMemcpyAsync(G->bank[d][0], host + 7 * values, bytes, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(G->bank_out[d], host + 8 * values, bytes, cudaMemcpyHostToDevice, st));
    }
    for (int v = stage.begin; v < stage.end; ++v) {
        int ip = P->physical[v], il = P->virtual_layer[v];
        if (v == IK_CORE_END || v == IK_CORE_END + IK_CORE_END - IK_CORE_START) {
            if (nblk != 3) return -1;
            CK(cudaMemcpyAsync(G->bank[d][0], G->blk[d][2], bytes, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(G->bank_out[d], G->cur[d], bytes, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(G->cur[d], host + 5 * values, bytes, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(G->blk[d][0], host + 6 * values, bytes, cudaMemcpyHostToDevice, st));
            nblk = nbank = 1;
        }
        int repeated_core = v >= IK_CORE_END && ip < IK_CORE_END;
        if (gpu_run_layer(G, il, ip, T, pos0, &nblk, 0, nbank, repeated_core) != 0 ||
            g_prefill_launch_failed)
            return -1;
        if (P->checkpoint && packet->chunk == P->checkpoint_chunk) {
            void* source[3];
            size_t size[3], at = P->checkpoint_off[il];
            park_layer_ranges(G, il, 0, 1, source, size);
            for (int j = 0; j < 3; ++j) {
                if (!size[j]) continue;
                CK(cudaMemcpyAsync(P->checkpoint + at, source[j], size[j], cudaMemcpyDeviceToHost, st));
                at += size[j];
            }
        }
        if (v + 1 == IK_CORE_START) {
            if (nblk != 1) return -1;
            CK(cudaMemcpyAsync(host + 5 * values, G->cur[d], bytes, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(host + 6 * values, G->blk[d][0], bytes, cudaMemcpyDeviceToHost, st));
        }
    }
    if (packet->next_stage + 1 < P->stages) {
        CK(cudaMemcpyAsync(host, G->cur[d], bytes, cudaMemcpyDeviceToHost, st));
        for (int b = 0; b < nblk; ++b)
            CK(cudaMemcpyAsync(host + (b + 1) * values, G->blk[d][b], bytes, cudaMemcpyDeviceToHost, st));
        if (nbank) {
            CK(cudaMemcpyAsync(host + 7 * values, G->bank[d][0], bytes, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(host + 8 * values, G->bank_out[d], bytes, cudaMemcpyDeviceToHost, st));
        }
    }
    CK(cudaStreamSynchronize(st));
    packet->nblk = nblk;
    packet->nbank = nbank;
    return 0;
}

static IkPrefillPacket* prefill_wavefront_next(IkPrefillWavefront* P, int d) {
    IkPrefillPacket* best = NULL;
    if (!P->ready) return NULL;
    for (int i = 0; i < P->window; ++i) {
        IkPrefillPacket* p = &P->packets[i];
        int stage = p->next_stage;
        if (p->chunk < 0 || p->busy || P->stage[stage].owner != d ||
            P->last_completed[stage] != p->chunk - 1)
            continue;
        if (!best || p->chunk < best->chunk) best = p;
    }
    return best;
}

static uint64_t prefill_wavefront_now(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000000000 + now.tv_nsec;
}

static void* prefill_wavefront_worker(void* arg) {
    IkPrefillWorker* worker = arg;
    IkPrefillWavefront* P = worker->plan;
    g_prefill_worker = 1;
    pthread_mutex_lock(&P->lock);
    while (!P->failed && P->finished < P->chunks) {
        IkPrefillPacket* packet = prefill_wavefront_next(P, worker->device);
        if (!packet) {
            pthread_cond_wait(&P->wake, &P->lock);
            continue;
        }
        packet->busy = 1;
        P->jobs++;
        if (P->active_workers++ > 0) P->overlaps++;
        pthread_mutex_unlock(&P->lock);
        uint64_t* timing = P->stage_timings
            ? P->stage_timings + 2 * ((size_t)packet->chunk * P->stages + packet->next_stage) : NULL;
        if (timing) timing[0] = prefill_wavefront_now();
        int rc = prefill_wavefront_stage(worker, packet);
        if (timing) timing[1] = prefill_wavefront_now();
        pthread_mutex_lock(&P->lock);
        P->active_workers--;
        packet->busy = 0;
        if (rc) {
            P->failed = 1;
        } else {
            P->last_completed[packet->next_stage++] = packet->chunk;
            if (packet->next_stage == P->stages) {
                if (packet->chunk == P->chunks - 1) P->final_nblk = packet->nblk;
                P->finished++;
                packet->chunk = P->next_chunk < P->chunks ? P->next_chunk++ : -1;
                packet->next_stage = packet->nblk = packet->nbank = 0;
            }
        }
        pthread_cond_broadcast(&P->wake);
    }
    pthread_mutex_unlock(&P->lock);
    return NULL;
}

static int prefill_wavefront(void* ctx, const int* ids, int chunks, int T, int tail, int pos0, int window,
                             uint64_t* timings, size_t timing_count, int (*progress)(int),
                             int* out_tok, float* out_gap, uint8_t* checkpoint, int checkpoint_pos,
                             size_t checkpoint_bytes) {
    GpuState* G = ctx;
    if (!G || !ids || !G->mode || G->n_dev != 2 || G->cc[0] != 35 || G->cc[1] != 35 ||
        g_expert_parallel || g_attn_parallel || g_swa_prefill_peer || G->use_dcache ||
        G->trace_active || G->dspark_n || G->fa_fn[0] || G->fa_fn[1] ||
        gpu_context_npass(G) != 3 || T < 256 || T > G->max_batch || chunks < 1 ||
        tail <= 0 || tail > T || (out_tok && tail <= IK_MV_TMAX) ||
        pos0 < 0 || pos0 >= G->ctx_cap || (int64_t)(chunks - 1) * T + tail > G->ctx_cap - pos0 ||
        window < 1 || window > IK_WAVEFRONT_MAX)
        return -2;
    for (int ip = 0; ip < IK_NL_PHYS; ++ip)
        if (G->L[ip].expert_peer || G->L[ip].n_resident_experts != IK_NE) return -2;
    if (g_trace < 0) {
        const char* e = getenv("KINDI_INKLING_TRACE");
        g_trace = e && *e && *e != '0';
    }
    if (g_trace) return -2;
    if (g_fa_off < 0) {
        const char* e = getenv("KINDI_INKLING_FA");
        g_fa_off = e && *e == '0';
    }
    IkPrefillWavefront P = {0};
    P.G = G; P.tokens = ids; P.chunks = chunks; P.width = T; P.tail = tail; P.pos0 = pos0;
    if (checkpoint) {
        int prefix = checkpoint_pos - pos0;
        if (prefix <= 0 || prefix % T || prefix / T >= chunks || tail <= IK_MV_TMAX) return -2;
        P.checkpoint = checkpoint;
        P.checkpoint_chunk = prefix / T - 1;
        size_t offset = 0;
        for (int il = 0; il < IK_NL_VIRT; ++il) {
            void* source[3];
            size_t size[3];
            park_layer_ranges(G, il, 0, 1, source, size);
            P.checkpoint_off[il] = offset;
            offset += size[0] + size[1] + size[2];
        }
        if (offset != checkpoint_bytes) return -2;
    }
    P.window = window < chunks ? window : chunks;
    for (int v = 0; v < IK_NL_VIRT; ++v) {
        int il = v < IK_CORE_END ? v :
            v < IK_NL_VIRT - (IK_NL_PHYS - IK_CORE_END) ? IK_NL_PHYS + v - IK_CORE_END :
            v - (IK_NL_VIRT - IK_NL_PHYS);
        int ip = lphys(il), d = G->layer_dev[ip];
        P.virtual_layer[v] = il;
        P.physical[v] = ip;
        if (!P.stages || P.stage[P.stages - 1].owner != d) {
            P.last_completed[P.stages] = -1;
            P.stage[P.stages++] = (IkPrefillStage){d, v, v + 1};
        } else P.stage[P.stages - 1].end = v + 1;
    }
    if (timings && (size_t)chunks > timing_count / (2 * P.stages)) return -2;
    P.stage_timings = timings;
    if (pthread_mutex_init(&P.lock, NULL)) return -1;
    if (pthread_cond_init(&P.wake, NULL)) {
        pthread_mutex_destroy(&P.lock);
        return -1;
    }
    for (int i = 0; i < P.window; ++i) {
        P.packets[i].chunk = P.next_chunk++;
        size_t bytes = (size_t)IK_WAVEFRONT_VECTORS * T * IK_D * sizeof(float);
        if (cudaHostAlloc((void**)&P.packets[i].buffer, bytes, cudaHostAllocPortable) != cudaSuccess) {
            P.failed = 1;
            break;
        }
    }
    pthread_t threads[2];
    IkPrefillWorker workers[2] = {{&P, 0}, {&P, 1}};
    int started = 0;
    if (!P.failed) {
        for (int d = 0; d < 2; ++d) {
            cudaSetDevice(G->devs[d]);
            if (cudaStreamSynchronize(G->stream[d]) != cudaSuccess) P.failed = 1;
        }
    }
    for (; !P.failed && started < 2; ++started)
        if (pthread_create(&threads[started], NULL, prefill_wavefront_worker, &workers[started])) break;
    pthread_mutex_lock(&P.lock);
    if (started != 2) P.failed = 1;
    if (!P.failed) {
        if (G->decode_reclaimed_workspace) free_decode_replicas(G);
        G->inflight = G->decode_replica_ready = G->decode_int8_valid = 0;
        memset(G->peer_prefix_tokens, 0, sizeof(G->peer_prefix_tokens));
        P.ready = 1;
    }
    pthread_cond_broadcast(&P.wake);
    int reported = 0;
    while (progress && !P.failed) {
        if (P.finished == reported) {
            if (reported == P.chunks) break;
            pthread_cond_wait(&P.wake, &P.lock);
            continue;
        }
        reported = P.finished;
        pthread_mutex_unlock(&P.lock);
        int done = reported == chunks ? (chunks - 1) * T + tail : reported * T;
        int canceled = progress(done);
        pthread_mutex_lock(&P.lock);
        if (canceled) {
            P.failed = 1;
            pthread_cond_broadcast(&P.wake);
        }
    }
    pthread_mutex_unlock(&P.lock);
    for (int d = 0; d < started; ++d) pthread_join(threads[d], NULL);
    if (P.failed) {
        for (int d = 0; d < G->n_dev; ++d) {
            cudaSetDevice(G->devs[d]);
            cudaStreamSynchronize(G->stream[d]);
        }
    }
    for (int i = 0; i < P.window; ++i)
        if (P.packets[i].buffer) cudaFreeHost(P.packets[i].buffer);
    pthread_cond_destroy(&P.wake);
    pthread_mutex_destroy(&P.lock);
    G->prefill_wavefront_jobs = P.jobs;
    G->prefill_wavefront_overlaps = P.overlaps;
    if (P.failed || P.finished != chunks) return -1;
    if (out_tok) {
        /* The last stage ran the final chunk with its original width and left
           its residuals on the owner. Only the ordinary output head remains. */
        int owner = P.stage[P.stages - 1].owner;
        if (gpu_forward_head(G, owner, P.final_nblk, IK_NL_VIRT, tail, NULL, 0, out_tok, NULL) != 0) return -1;
        return gpu_forward_finish(G, tail, NULL, 0, out_tok, out_gap, NULL);
    }
    return 0;
}

int ik_gpu_prefill_wavefront(void* ctx, const int* ids, int chunks, int T, int pos0, int window) {
    return prefill_wavefront(ctx, ids, chunks, T, T, pos0, window, NULL, 0, NULL, NULL, NULL, NULL, 0, 0);
}

int ik_gpu_prefill_wavefront_timed(void* ctx, const int* ids, int chunks, int T, int pos0, int window,
                                  uint64_t* timings, size_t timing_count) {
    return prefill_wavefront(ctx, ids, chunks, T, T, pos0, window, timings, timing_count, NULL, NULL, NULL, NULL, 0, 0);
}

int ik_gpu_prefill_wavefront_report(void* ctx, const int* ids, int chunks, int T, int pos0, int window,
                                    int (*progress)(int)) {
    return prefill_wavefront(ctx, ids, chunks, T, T, pos0, window, NULL, 0, progress, NULL, NULL, NULL, 0, 0);
}

int ik_gpu_prefill_wavefront_greedy(void* ctx, const int* ids, int n, int T, int pos0, int window,
                                   int (*progress)(int), int* out_tok, float* out_gap) {
    if (n <= 0 || T <= 0 || !out_tok) return -2;
    int chunks = 1 + (n - 1) / T;
    int tail = n - (chunks - 1) * T;
    return prefill_wavefront(ctx, ids, chunks, T, tail, pos0, window, NULL, 0, progress, out_tok, out_gap, NULL, 0, 0);
}

int ik_gpu_prefill_wavefront_checkpoint(void* ctx, const int* ids, int n, int T, int pos0, int window,
                                        int (*progress)(int), uint8_t* checkpoint, int checkpoint_pos,
                                        size_t checkpoint_bytes) {
    if (n <= 0 || T <= 0 || !checkpoint) return -2;
    int chunks = 1 + (n - 1) / T;
    int tail = n - (chunks - 1) * T;
    return prefill_wavefront(ctx, ids, chunks, T, tail, pos0, window, NULL, 0, progress, NULL, NULL,
                             checkpoint, checkpoint_pos, checkpoint_bytes);
}

void ik_gpu_prefill_wavefront_stats(void* ctx, unsigned int* jobs, unsigned int* overlaps) {
    GpuState* G = ctx;
    if (jobs) *jobs = G ? G->prefill_wavefront_jobs : 0;
    if (overlaps) *overlaps = G ? G->prefill_wavefront_overlaps : 0;
}

/* the host inputs of a forward: token rows in h_pin_f and the position in h_pos (after the last forward that
   read them is done) */
static void gpu_forward_prep(GpuState* G, int T, const int* toks, int pos0) {
    if (G->inflight) {
        for (int d = 0; d < G->n_dev; d++) { cudaSetDevice(G->devs[d]); cudaStreamSynchronize(G->stream[d]); }
        G->inflight = 0;
    }
    for (int t = 0; t < T; t++) h_dequant_tok(G, toks[t], G->h_pin_f + (size_t)t * IK_D);
    *G->h_pos = pos0;
}

static int gpu_forward_enqueue(void* ctx, int T, const int* toks, const int* poss,
                               float* logits_out, int need_logits, int* out_tok, float* out_gap, int* out_all_toks) {
    GpuState* G = (GpuState*)ctx;
    int pos0 = poss[0];
    (void)toks; (void)out_gap;
    int d0 = G->layer_dev[0];
    for (int dd = 0; dd < G->n_dev; dd++) {
        cudaSetDevice(G->devs[dd]);
        cudaMemcpyAsync(G->d_pos[dd], G->h_pos, sizeof(int), cudaMemcpyHostToDevice, G->stream[dd]);
    }
    cudaSetDevice(G->devs[d0]);
    cudaMemcpyAsync(G->cur[d0], G->h_pin_f, (size_t)T * IK_D * sizeof(float), cudaMemcpyHostToDevice, G->stream[d0]);

    int nblk = 0;
    int cur_d = d0;
    int visit = 0;
    for (int il = 0; il < IK_CORE_START; il++) {
        int nd = G->layer_dev[il];
        transfer_blk_state_if_needed(G, cur_d, nd, T, nblk, 0, 0);
        cur_d = nd;
        if (gpu_maybe_tap_dspark(G, visit++, cur_d, T, G->cur[cur_d]) != 0) return -1;
        if (gpu_run_layer(G, il, il, T, pos0, &nblk, 0, 0, 0) != 0) return -1;
    }

    cudaSetDevice(G->devs[cur_d]);
    cudaMemcpyAsync(G->pre[cur_d], G->cur[cur_d], (size_t)T * IK_D * sizeof(float), cudaMemcpyDeviceToDevice, G->stream[cur_d]);
    int nblk_pre = nblk;
    for (int b = 0; b < nblk_pre; b++)
        cudaMemcpyAsync(G->blk_pre[cur_d][b], G->blk[cur_d][b], (size_t)T * IK_D * sizeof(float), cudaMemcpyDeviceToDevice, G->stream[cur_d]);

    int d_core0 = G->layer_dev[IK_CORE_START];
    if (cur_d != d_core0) {
        size_t vf = (size_t)T * IK_D;
        gpu_sync_copy_vec(G, cur_d, G->pre[cur_d], d_core0, G->pre[d_core0], vf);
        for (int b = 0; b < nblk_pre; b++)
            gpu_sync_copy_vec(G, cur_d, G->blk_pre[cur_d][b], d_core0, G->blk_pre[d_core0][b], vf);
        transfer_blk_state_if_needed(G, cur_d, d_core0, T, nblk, 0, 0);
        cur_d = d_core0;
    }

    int nbank = 0;
    for (int pass = 0; pass < gpu_context_npass(G); pass++) {
        if (pass == 0) {
            for (int ip = IK_CORE_START; ip < IK_CORE_END; ip++) {
                int nd = G->layer_dev[ip];
                transfer_blk_state_if_needed(G, cur_d, nd, T, nblk, 0, 0);
                cur_d = nd;
                if (gpu_maybe_tap_dspark(G, visit++, cur_d, T, G->cur[cur_d]) != 0) return -1;
                if (gpu_run_layer(G, ip, ip, T, pos0, &nblk, 0, 0, 0) != 0) return -1;
            }
        } else {
            nbank = 0;
            size_t vf = (size_t)T * IK_D;
            for (int b = nblk_pre + 1; b < nblk; b++) {
                gpu_sync_copy_vec(G, cur_d, G->blk[cur_d][b], d_core0, G->bank[d_core0][nbank], vf);
                nbank++;
            }
            gpu_sync_copy_vec(G, cur_d, G->cur[cur_d], d_core0, G->bank_out[d_core0], vf);

            cudaSetDevice(G->devs[d_core0]);
            cudaMemcpyAsync(G->cur[d_core0], G->pre[d_core0], vf * sizeof(float), cudaMemcpyDeviceToDevice, G->stream[d_core0]);
            nblk = nblk_pre;
            for (int b = 0; b < nblk_pre; b++)
                cudaMemcpyAsync(G->blk[d_core0][b], G->blk_pre[d_core0][b], vf * sizeof(float), cudaMemcpyDeviceToDevice, G->stream[d_core0]);
            cur_d = d_core0;

            for (int ip = IK_CORE_START; ip < IK_CORE_END; ip++) {
                int il = IK_NL_PHYS + (pass - 1) * (IK_CORE_END - IK_CORE_START) + (ip - IK_CORE_START);
                int nd = G->layer_dev[ip];
                if (nd != cur_d) {
                    transfer_blk_state_if_needed(G, cur_d, nd, T, nblk, 1, nbank);
                    cur_d = nd;
                }
                if (gpu_maybe_tap_dspark(G, visit++, cur_d, T, G->cur[cur_d]) != 0) return -1;
                if (gpu_run_layer(G, il, ip, T, pos0, &nblk, 0, nbank, 1) != 0) return -1;
            }
        }
    }

    for (int il = IK_CORE_END; il < IK_NL_PHYS; il++) {
        int nd = G->layer_dev[il];
        transfer_blk_state_if_needed(G, cur_d, nd, T, nblk, 0, 0);
        cur_d = nd;
        if (gpu_maybe_tap_dspark(G, visit++, cur_d, T, G->cur[cur_d]) != 0) return -1;
        if (gpu_run_layer(G, il, il, T, pos0, &nblk, 0, 0, 0) != 0) return -1;
    }

    if (gpu_forward_head(G, cur_d, nblk, visit, T, logits_out, need_logits, out_tok, out_all_toks) != 0) return -1;
    G->inflight = 1;
    return 0;
}

static int gpu_forward_head(GpuState* G, int cur_d, int nblk, int visit, int T,
                            float* logits_out, int need_logits, int* out_tok, int* out_all_toks) {
    if (need_logits || out_tok || out_all_toks || G->dspark_n > 0) {
        int hd = G->head_dev_pos;
        transfer_blk_state_if_needed(G, cur_d, hd, T, nblk, 0, 0);
        cudaSetDevice(G->devs[hd]);
        const float* b0 = nblk > 0 ? G->blk[hd][0] : NULL;
        const float* b1 = nblk > 1 ? G->blk[hd][1] : NULL;
        const float* b2 = nblk > 2 ? G->blk[hd][2] : NULL;
        const float* b3 = nblk > 3 ? G->blk[hd][3] : NULL;
        /* the drafters' last tap: the final normed state (default), or for measurement (KINDI_DF2_LAST) the last
           layer's output before the output mix ("premix") or the mixed state before the norm ("mixed") */
        if (g_df2_last < 0) {
            const char* e = getenv("KINDI_DF2_LAST");
            g_df2_last = (e && !strcmp(e, "premix")) ? 1 : (e && !strcmp(e, "mixed")) ? 2 : 0;
        }
        if (g_df2_last == 1 && gpu_maybe_tap_dspark(G, visit, hd, T, G->cur[hd]) != 0) return -1;
        run_k_mix(G, hd, G->stream[hd], b0, b1, b2, b3, nblk, G->cur[hd], G->d_output_res_q, 1, T, G->in0[hd]);
        if (g_df2_last == 2 && gpu_maybe_tap_dspark(G, visit, hd, T, G->in0[hd]) != 0) return -1;
        run_k_rmsnorm(G, hd, G->stream[hd], G->in0[hd], G->in0[hd], G->d_output_norm, IK_D, T);
        if (g_df2_last == 0 && gpu_maybe_tap_dspark(G, visit, hd, T, G->in0[hd]) != 0) return -1;

        if (need_logits || out_tok || out_all_toks) {
            for (int s = 0; s < G->n_dev; s++) {
                if (G->head_shard[s].rows <= 0) continue;
                if (s != hd) gpu_sync_copy_vec(G, hd, G->in0[hd], s, G->in0[s], (size_t)T * IK_D);
            }
        }

        if (out_all_toks && !need_logits) {
            for (int s = 0; s < G->n_dev; s++) {
                if (G->head_shard[s].rows <= 0) continue;
                cudaSetDevice(G->devs[s]);
                int rows = G->head_shard[s].rows, off = G->head_shard[s].split_off, nblk_t2 = 128;
                for (int tc0 = 0; tc0 < T; tc0 += IK_MAX_LOGIT_T) {
                    int nt = T - tc0;
                    if (nt > IK_MAX_LOGIT_T) nt = IK_MAX_LOGIT_T;
                    const float* xchunk = G->in0[s] + (size_t)tc0 * IK_D;
                    launch_quant_if_dp4a(G, s, xchunk, IK_D, nt, G->xq4[s], G->xd[s]);
                    launch_q8g16(G, s, G->stream[s], &G->head_shard[s], nt, xchunk, G->xq4[s], G->xd[s], G->d_logits[s], rows);
                    for (int k = 0; k < nt; k++) {
                        float* d_log_k = G->d_logits[s] + (size_t)k * rows;
                        IkTop2* d_res_k = G->d_top2_res[s] + tc0 + k;
                        void* a1[4] = { &d_log_k, &rows, &off, &G->d_top2_blk[s] };
                        kl_launch(G->fn[s][FN_TOP2_S1], 128, 1, 1, 256, 1, 1, G->stream[s], a1);
                        void* a2[3] = { &G->d_top2_blk[s], &nblk_t2, &d_res_k };
                        kl_launch(G->fn[s][FN_TOP2_S2], 1, 1, 1, 256, 1, 1, G->stream[s], a2);
                    }
                }
                cudaMemcpyAsync(&G->h_pin_top2[s * IK_MAXB], G->d_top2_res[s], (size_t)T * sizeof(IkTop2),
                                cudaMemcpyDeviceToHost, G->stream[s]);
            }
        } else if (out_tok && !need_logits) {
            for (int s = 0; s < G->n_dev; s++) {
                if (G->head_shard[s].rows <= 0) continue;
                cudaSetDevice(G->devs[s]);
                const float* xt = G->in0[s] + (size_t)(T - 1) * IK_D;
                launch_quant_if_dp4a(G, s, xt, IK_D, 1, G->xq4[s], G->xd[s]);
                launch_q8g16(G, s, G->stream[s], &G->head_shard[s], 1, xt, G->xq4[s], G->xd[s], G->d_logits[s], G->head_shard[s].rows);
                int rows = G->head_shard[s].rows, off = G->head_shard[s].split_off, nblk_t2 = 128;
                void* a1[4] = { &G->d_logits[s], &rows, &off, &G->d_top2_blk[s] };
                kl_launch(G->fn[s][FN_TOP2_S1], 128, 1, 1, 256, 1, 1, G->stream[s], a1);
                void* a2[3] = { &G->d_top2_blk[s], &nblk_t2, &G->d_top2_res[s] };
                kl_launch(G->fn[s][FN_TOP2_S2], 1, 1, 1, 256, 1, 1, G->stream[s], a2);
                cudaMemcpyAsync(&G->h_pin_top2[s * IK_MAXB], G->d_top2_res[s], sizeof(IkTop2), cudaMemcpyDeviceToHost, G->stream[s]);
            }
        } else if (need_logits) {
            for (int tc0 = 0; tc0 < T; tc0 += IK_LOGIT_ROWS) {
                int nt = T - tc0;
                if (nt > IK_LOGIT_ROWS) nt = IK_LOGIT_ROWS;
                for (int s = 0; s < G->n_dev; s++) {
                    if (G->head_shard[s].rows <= 0) continue;
                    cudaSetDevice(G->devs[s]);
                    const float* xchunk = G->in0[s] + (size_t)tc0 * IK_D;
                    launch_quant_if_dp4a(G, s, xchunk, IK_D, nt, G->xq4[s], G->xd[s]);
                    launch_q8g16(G, s, G->stream[s], &G->head_shard[s], nt, xchunk, G->xq4[s], G->xd[s], G->d_logits[s], G->head_shard[s].rows);
                    size_t sz = (size_t)nt * G->head_shard[s].rows;
                    void* asc[2] = { &G->d_logits[s], &sz };
                    kl_launch(G->fn[s][FN_SOFTCAP], (unsigned)((sz + 255) / 256), 1, 1, 256, 1, 1, G->stream[s], asc);
                    cudaMemcpyAsync(G->h_pin_logits + (size_t)s * IK_LOGIT_ROWS * IK_V_UNPAD, G->d_logits[s], sz * sizeof(float), cudaMemcpyDeviceToHost, G->stream[s]);
                }
                if (T <= IK_LOGIT_ROWS) break;       /* one chunk: gpu_forward_finish copies it out */
                /* more chunks share the pinned buffer: wait and copy each (never inside a graph) */
                for (int s = 0; s < G->n_dev; s++) {
                    if (G->head_shard[s].rows <= 0) continue;
                    cudaSetDevice(G->devs[s]);
                    cudaStreamSynchronize(G->stream[s]);
                    const float* src = G->h_pin_logits + (size_t)s * IK_LOGIT_ROWS * IK_V_UNPAD;
                    int rows = G->head_shard[s].rows, off = G->head_shard[s].split_off;
                    for (int t = 0; t < nt; t++)
                        memcpy(logits_out + (size_t)(tc0 + t) * IK_V_UNPAD + off, src + (size_t)t * rows, (size_t)rows * sizeof(float));
                }
            }
        }
    }
    return 0;
}

/* wait for the forward's results and turn them into tokens / logits on the host */
static int gpu_forward_finish(GpuState* G, int T, float* logits_out, int need_logits, int* out_tok, float* out_gap,
                              int* out_all_toks) {
    int waited = 0;
    if (out_all_toks && !need_logits) {
        for (int s = 0; s < G->n_dev; s++) {
            if (G->head_shard[s].rows <= 0) continue;
            cudaSetDevice(G->devs[s]);
            cudaStreamSynchronize(G->stream[s]);
        }
        waited = 1;
        for (int t = 0; t < T; t++) {
            int bt = 0;
            float m1 = -1e30f;
            for (int s = 0; s < G->n_dev; s++) {
                if (G->head_shard[s].rows <= 0) continue;
                IkTop2 r = G->h_pin_top2[s * IK_MAXB + t];
                if (r.m1 > m1 || (r.m1 == m1 && r.tok < bt)) {
                    m1 = r.m1;
                    bt = r.tok;
                }
            }
            out_all_toks[t] = bt;
        }
    } else if (out_tok && !need_logits) {
        int bt = 0; float m1 = -1e30f, m2 = -1e30f;
        for (int s = 0; s < G->n_dev; s++) {
            if (G->head_shard[s].rows <= 0) continue;
            cudaSetDevice(G->devs[s]);
            cudaStreamSynchronize(G->stream[s]);
            IkTop2 r = G->h_pin_top2[s * IK_MAXB];
            if (r.m1 > m1 || (r.m1 == m1 && r.tok < bt)) {
                float old = m1; m1 = r.m1; bt = r.tok;
                if (old > m2) m2 = old;
                if (r.m2 > m2) m2 = r.m2;
            } else if (r.m1 > m2) {
                m2 = r.m1;
            }
        }
        waited = 1;
        *out_tok = bt;
        if (out_gap) *out_gap = IK_LOGIT_CAP * (tanhf(m1 / IK_LOGIT_CAP) - tanhf(m2 / IK_LOGIT_CAP));
    } else if (need_logits) {
        int tc0 = ((T - 1) / IK_LOGIT_ROWS) * IK_LOGIT_ROWS;   /* the last chunk (the only one when T <= 8) */
        int nt = T - tc0;
        for (int s = 0; s < G->n_dev; s++) {
            if (G->head_shard[s].rows <= 0) continue;
            cudaSetDevice(G->devs[s]);
            cudaStreamSynchronize(G->stream[s]);
            const float* src = G->h_pin_logits + (size_t)s * IK_LOGIT_ROWS * IK_V_UNPAD;
            int rows = G->head_shard[s].rows, off = G->head_shard[s].split_off;
            for (int t = 0; t < nt; t++)
                memcpy(logits_out + (size_t)(tc0 + t) * IK_V_UNPAD + off, src + (size_t)t * rows, (size_t)rows * sizeof(float));
        }
        waited = 1;
    }
    if (waited && G->n_dev == 1) G->inflight = 0;
    return 0;
}

/* ---------------------------------------------------------------- CUDA graphs (k09-inkling)
   A decode step launches about 2,200 kernels; on one card that holds every expert, the step (T = 1) and the
   speculative verify (T <= 8) are captured once per shape and replayed. Positions come from d_pos, token rows from
   h_pin_f, so a graph serves every position. KINDI_INKLING_GRAPHS=0 turns them off. */
#define IK_NGRAPH 32
struct IkGraphSlot {
    int used, T, mode, taps, trace, npass;
    cudaGraph_t g;
    cudaGraphExec_t e;
};

static void gpu_graphs_clear(GpuState* G) {
    if (!G || !G->graphs) return;
    for (int i = 0; i < IK_NGRAPH; i++) {
        struct IkGraphSlot* sl = &G->graphs[i];
        if (!sl->used) continue;
        cudaGraphExecDestroy(sl->e);
        cudaGraphDestroy(sl->g);
        sl->used = 0;
    }
}

static void clear_layer_setup_graphs(GpuState* G) {
    if (!G->attn_setup_graphs && !G->ffn_setup_graphs) return;
    int device = -1;
    cudaGetDevice(&device);
    for (int il = 0; il < IK_NL_VIRT; il++) {
        cudaGraphExec_t attn = G->attn_setup_graphs ? G->attn_setup_graphs[il].exec : NULL;
        cudaGraphExec_t ffn = G->ffn_setup_graphs ? G->ffn_setup_graphs[il].exec : NULL;
        if (!attn && !ffn) continue;
        cudaSetDevice(G->devs[G->layer_dev[lphys(il)]]);
        if (attn) cudaGraphExecDestroy(attn);
        if (ffn) cudaGraphExecDestroy(ffn);
    }
    free(G->attn_setup_graphs);
    free(G->ffn_setup_graphs);
    G->attn_setup_graphs = G->ffn_setup_graphs = NULL;
    if (device >= 0) cudaSetDevice(device);
}

void ik_gpu_graph_reset(void* ctx) {
    GpuState* G = ctx;
    if (!G) return;
    gpu_graphs_clear(G);
    clear_layer_setup_graphs(G);
}

void ik_gpu_set_q8_single_mode(void* ctx, int mode) {
    GpuState* G = ctx;
    if (!G || mode < 0 || mode > 4 || G->q8_single_mode == mode) return;
    /* Captured kernels retain the projection variant selected during capture. */
    ik_gpu_graph_reset(G);
    G->q8_single_mode = mode;
}

/* on: use graphs where allowed (re-checked); off: drop them and run every forward directly */
void ik_gpu_set_graphs(void* ctx, int on) {
    GpuState* G = (GpuState*)ctx;
    if (!G) return;
    gpu_graphs_clear(G);
    free(G->graphs);
    G->graphs = NULL;
    G->graphs_off = on ? 0 : 1;
    G->layer_setup_graphs_off = on ? 0 : 1;
    clear_layer_setup_graphs(G);
}

static int gpu_graphs_allowed(GpuState* G, int T, int need_logits) {
    if (G->graphs_off) return 0;
    if (!G->graphs) {
        const char* e = getenv("KINDI_INKLING_GRAPHS");
        if ((e && *e == '0') || G->n_dev != 1 || (G->use_dcache && !G->use_slot_cache)) { G->graphs_off = 1; return 0; }
        G->all_resident = 1;
        for (int ip = 0; ip < IK_NL_PHYS; ip++)
            if (G->L[ip].n_resident_experts != IK_NE && !G->use_slot_cache) G->all_resident = 0;
        if (!G->all_resident) { G->graphs_off = 1; return 0; }
        G->graphs = (struct IkGraphSlot*)calloc(IK_NGRAPH, sizeof(struct IkGraphSlot));
        if (!G->graphs) { G->graphs_off = 1; return 0; }
    }
    if (g_trace < 0) { const char* e = getenv("KINDI_INKLING_TRACE"); g_trace = (e && *e && *e != '0'); }
    if (g_trace || G->h_dspark_feat) return 0;
    if (T > 8 || (need_logits && T > IK_LOGIT_ROWS)) return 0;
    return 1;
}

static int gpu_forward_core(void* ctx, int T, const int* toks, const int* poss,
                            float* logits_out, int need_logits, int* out_tok, float* out_gap, int* out_all_toks) {
    GpuState* G = (GpuState*)ctx;
    if (T <= 0 || T > G->max_batch) return -1;
    if (G->decode_reclaimed_workspace && T > IK_MV_TMAX) free_decode_replicas(G);
    gpu_forward_prep(G, T, toks, poss[0]);
    int rc;
    if (gpu_graphs_allowed(G, T, need_logits)) {
        int mode = (out_all_toks && !need_logits) ? 2 : (out_tok && !need_logits) ? 1 : need_logits ? 3 : 0;
        int taps = (G->dspark_n > 0 && gpu_ds_tap_buffer(G, NULL) != NULL);
        int trace = (G->trace_active && T <= 8);
        struct IkGraphSlot* sl = NULL;
        for (int i = 0; i < IK_NGRAPH && !sl; i++) {
            struct IkGraphSlot* c = &G->graphs[i];
            if (c->used && c->T == T && c->mode == mode && c->taps == taps && c->trace == trace && c->npass == gpu_context_npass(G))
                sl = c;
        }
        cudaStream_t st = G->stream[0];
        cudaSetDevice(G->devs[0]);
        if (!sl) {
            struct IkGraphSlot* fr = NULL;
            for (int i = 0; i < IK_NGRAPH && !fr; i++) if (!G->graphs[i].used) fr = &G->graphs[i];
            if (!fr) { gpu_graphs_clear(G); fr = &G->graphs[0]; }
            cudaGraph_t g = NULL;
            cudaGraphExec_t e = NULL;
            cudaError_t ce = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
            if (ce == cudaSuccess) {
                rc = gpu_forward_enqueue(ctx, T, toks, poss, logits_out, need_logits, out_tok, out_gap, out_all_toks);
                ce = cudaStreamEndCapture(st, &g);
                if (rc == 0 && ce == cudaSuccess && g) {
#if CUDART_VERSION >= 11040
                    ce = cudaGraphInstantiateWithFlags(&e, g, 0);
#else
                    ce = cudaGraphInstantiate(&e, g, NULL, NULL, 0);
#endif
                }
            }
            if (ce == cudaSuccess && e) {
                fr->used = 1; fr->T = T; fr->mode = mode; fr->taps = taps; fr->trace = trace; fr->npass = gpu_context_npass(G);
                fr->g = g; fr->e = e;
                sl = fr;
            } else {
                if (g) cudaGraphDestroy(g);
                cudaGetLastError();
                fprintf(stderr, "inkling2_gpu: CUDA graph capture failed (%s); graphs off\n", cudaGetErrorString(ce));
                gpu_graphs_clear(G);
                G->graphs_off = 1;
                G->inflight = 0;
                rc = gpu_forward_enqueue(ctx, T, toks, poss, logits_out, need_logits, out_tok, out_gap, out_all_toks);
                if (rc) return rc;
                return gpu_forward_finish(G, T, logits_out, need_logits, out_tok, out_gap, out_all_toks);
            }
        }
        if (cudaGraphLaunch(sl->e, st) != cudaSuccess) return -1;
        G->inflight = 1;
        rc = 0;
    } else {
        rc = gpu_forward_enqueue(ctx, T, toks, poss, logits_out, need_logits, out_tok, out_gap, out_all_toks);
    }
    if (rc) return rc;
    return gpu_forward_finish(G, T, logits_out, need_logits, out_tok, out_gap, out_all_toks);
}

static int ik_gpu_forward_step(void* ctx, int T, const int* toks, const int* poss,
                               float* logits_out, int need_logits, int* out_tok, float* out_gap) {
    return gpu_forward_core(ctx, T, toks, poss, logits_out, need_logits, out_tok, out_gap, NULL);
}

int ik_gpu_forward_greedy_batch(void* ctx, int T, int pos0, const int* toks, int* out_toks) {
    if (!ctx || !toks || !out_toks || T <= 0) return -1;
    GpuState* G = (GpuState*)ctx;
    if (G->mode == 0 || T > G->max_batch) return -1;
    int poss[IK_MAXB];
    for (int t = 0; t < T; t++) poss[t] = pos0 + t;
    return gpu_forward_core(ctx, T, toks, poss, NULL, 0, NULL, NULL, out_toks);
}

void ik_gpu_launch_stats(long long* n, double* ms, int reset) {
    if (n) *n = g_launch_n;
    if (ms) *ms = g_launch_ms;
    if (reset) { g_launch_n = 0; g_launch_ms = 0.0; }
}

void ik_gpu_set_npass(int n) { g_ik_npass = (n < 1 || n > IK_N_PASS) ? IK_N_PASS : n; }

int ik_gpu_set_context_npass(void* ctx, int n) {
    GpuState* G = ctx;
    if (!G || n < 0 || n > IK_N_PASS) return -1;
    G->context_npass = n;
    return 0;
}

/* A short self-draft only writes future KV positions. The SWA rings
   have space for those tentative positions plus the full lookback. */
int ik_gpu_draft_conv_state(void* ctx, int save) {
    GpuState* G = ctx;
    if (!G || G->mode == 0 || (!save && !G->draft_conv_valid)) return -1;
    size_t stride = (size_t)3 * IK_CHSCONV * sizeof(float);
    if (save) {
        G->draft_conv_valid = 0;
        int counts[IK_MAX_DEV] = {0};
        for (int il = 0; il < IK_NL_VIRT; ++il) {
            if (G->kv_k[il] && lphys(il) % IK_BLOCK_SZ != 5 &&
                G->kv_cap[il] < IK_SWA + IK_MV_TMAX) return -1;
            if (G->d_conv_hist[il]) counts[G->layer_dev[lphys(il)]]++;
        }
        for (int d = 0; d < G->n_dev; ++d) {
            if (counts[d] > 0 && !G->draft_conv[d]) {
                CK(cudaSetDevice(G->devs[d]));
                CK(cudaMalloc((void**)&G->draft_conv[d], (size_t)counts[d] * stride));
            }
        }
    }

    size_t offset[IK_MAX_DEV] = {0};
    for (int il = 0; il < IK_NL_VIRT; ++il) {
        if (!G->d_conv_hist[il]) continue;
        int d = G->layer_dev[lphys(il)];
        uint8_t* saved = G->draft_conv[d] + offset[d];
        uint8_t* current = (uint8_t*)G->d_conv_hist[il];
        CK(cudaSetDevice(G->devs[d]));
        CK(cudaMemcpyAsync(save ? saved : current, save ? current : saved, stride,
                           cudaMemcpyDeviceToDevice, G->stream[d]));
        offset[d] += stride;
    }
    G->draft_conv_valid = save != 0;
    return 0;
}

void ik_gpu_enable_conv_trace(void* ctx, int on) {
    if (!ctx) return;
    GpuState* G = (GpuState*)ctx;
    if (G->mode == 0) return;
    if (on) {
        for (int il = 0; il < IK_NL_VIRT; il++) {
            if (G->d_conv_hist[il] && !G->d_conv_trace[il]) {
                int d = G->layer_dev[lphys(il)];
                cudaSetDevice(G->devs[d]);
                cudaMalloc((void**)&G->d_conv_trace[il], (size_t)11 * IK_CHSCONV * sizeof(float));
            }
        }
    }
    G->trace_active = on ? 1 : 0;
}

void ik_gpu_rollback_conv(void* ctx, int k_acc) {
    if (!ctx || k_acc < 1 || k_acc > 8) return;
    GpuState* G = (GpuState*)ctx;
    if (G->mode == 0) return;
    for (int il = 0; il < IK_NL_VIRT; il++) {
        if (!G->d_conv_hist[il] || !G->d_conv_trace[il]) continue;
        int d = G->layer_dev[lphys(il)];
        cudaSetDevice(G->devs[d]);
        void* a[3] = { &G->d_conv_hist[il], &G->d_conv_trace[il], &k_acc };
        kl_launch(G->fn[d][FN_ROLLBACK_CONV], (unsigned)((IK_CHSCONV + 255) / 256), 1, 1, 256, 1, 1, G->stream[d], a);
    }
}

/* kindi serve: a host copy of the state that the positions alone do not give back (the short-conv history and the
   sliding-window KV rings), taken at the end of a prompt, so that the next request of the conversation can go back
   there after the reply. save = 1 copies to the host, 0 back to the card. Returns 0, or -1 (nothing saved, no
   memory, or a CUDA error). */
static void gpu_state_ranges(GpuState* G, int il, int pos, void* dev[5], size_t sz[5]) {
    park_layer_ranges(G, il, 0, 1, dev, sz);
    dev[3] = dev[4] = NULL;
    sz[3] = sz[4] = 0;
    if (pos < 0 || !sz[1] || !sz[2]) return;

    /* Only these earlier rows can be read after restoring pos. Old rows outside the window will be overwritten. */
    const int cap = G->kv_cap[il];
    const int live = pos < IK_SWA ? pos : IK_SWA;
    const int first = (pos - live) % cap;
    const int head = live < cap - first ? live : cap - first;
    const size_t stride = (size_t)IK_GQADIM * sizeof(uint16_t);
    if (head < live) {
        dev[3] = dev[1];
        dev[4] = dev[2];
        sz[3] = sz[4] = (size_t)(live - head) * stride;
    }
    dev[1] = (uint8_t*)dev[1] + (size_t)first * stride;
    dev[2] = (uint8_t*)dev[2] + (size_t)first * stride;
    sz[1] = sz[2] = (size_t)head * stride;
}

static int gpu_state_copy(GpuState* G, int save, int pos) {
    size_t need = 0;
    if (save) G->h_state_sz = 0;
    for (int il = 0; il < IK_NL_VIRT; il++) {
        void* dev[5];
        size_t sz[5];
        gpu_state_ranges(G, il, pos, dev, sz);
        for (int j = 0; j < 5; ++j) need += sz[j];
    }
    if (!need || (!save && (G->h_state_sz != need || G->h_state_pos != pos))) return -1;
    {   /* an earlier failed call elsewhere leaves its error to be read later: report it here, do not blame the copy */
        cudaError_t old = cudaGetLastError();
        if (old != cudaSuccess) fprintf(stderr, "inkling2_gpu: (an earlier CUDA call failed: %s)\n", cudaGetErrorString(old));
    }
    int rc = 0;
    if (save && need > G->h_state_capacity) {
        uint8_t* resized = (uint8_t*)realloc(G->h_state, need);
        if (!resized) return -1;
        G->h_state = resized;
        G->h_state_capacity = need;
    }
    size_t off = 0;
    for (int il = 0; il < IK_NL_VIRT; il++) {
        int d = G->layer_dev[lphys(il)];
        cudaSetDevice(G->devs[d]);
        cudaStream_t st = G->stream[d];
        void* dev[5];
        size_t sz[5];
        gpu_state_ranges(G, il, pos, dev, sz);
        for (int j = 0; j < 5; j++) {
            if (!sz[j]) continue;
            cudaError_t e = save ? cudaMemcpyAsync(G->h_state + off, dev[j], sz[j], cudaMemcpyDeviceToHost, st)
                                 : cudaMemcpyAsync(dev[j], G->h_state + off, sz[j], cudaMemcpyHostToDevice, st);
            if (e != cudaSuccess) rc = -1;
            off += sz[j];
        }
    }
    for (int d = 0; d < G->n_dev; d++) {
        cudaSetDevice(G->devs[d]);
        if (cudaStreamSynchronize(G->stream[d]) != cudaSuccess) rc = -1;
    }
    if (rc != 0) { G->h_state_sz = 0; return -1; }
    if (save) {
        G->h_state_sz = need;
        G->h_state_pos = pos;
    }
    return 0;
}

int ik_gpu_save_state(void* ctx) {
    GpuState* G = (GpuState*)ctx;
    if (!G || G->mode == 0) return -1;
    return gpu_state_copy(G, 1, -1);
}

int ik_gpu_load_state(void* ctx) {
    GpuState* G = (GpuState*)ctx;
    if (!G || G->mode == 0) return -1;
    return gpu_state_copy(G, 0, -1);
}

int ik_gpu_prompt_window_state(void* ctx, int pos, int save) {
    GpuState* G = (GpuState*)ctx;
    if (!G || G->mode == 0 || pos < 0) return -1;
    return gpu_state_copy(G, save, pos);
}

/* ---- parked conversations (Kindi 0.9): a conversation's whole state in a host buffer, so that a second conversation can
   use the engine and the first one come back without reading its prompt again.
   An image holds, for each layer: the short-conv history; the sliding-window K/V ring (all of it); and, for a global-
   attention layer, the K and V rows 0 .. pos - 1 (rows are indexed by position, so they are what the engine wrote).
   rings_only leaves the global rows out: the image of an earlier point of the same conversation (the end of the
   prompt) shares the rows of the image of its end. */
static size_t park_layout(GpuState* G, int pos, int rings_only, size_t* part, int* nparts, int il_filter) {
    (void)il_filter;
    size_t tot = 0;
    for (int il = 0; il < IK_NL_VIRT; il++) {
        void* device[3];
        size_t bytes[3];
        park_layer_ranges(G, il, pos, rings_only, device, bytes);
        tot += bytes[0] + bytes[1] + bytes[2];
    }
    (void)part; (void)nparts;
    return tot;
}

size_t ik_gpu_park_bytes(void* ctx, int pos, int rings_only) {
    GpuState* G = (GpuState*)ctx;
    if (!G || G->mode == 0 || pos < 0) return 0;
    return park_layout(G, pos, rings_only, NULL, NULL, 0);
}

static int park_copy(GpuState* G, uint8_t* host, int pos, int rings_only, int save) {
    if (pos < 0) return -1;
    if (!save) {
        G->decode_replica_ready = 0;
        G->decode_int8_valid = 0;
        memset(G->peer_prefix_tokens, 0, sizeof(G->peer_prefix_tokens));
    }
    for (int il = 0; il < IK_NL_VIRT; il++) if (G->kv_k[il] && (lphys(il) % IK_BLOCK_SZ) == 5 && !rings_only && pos > G->kv_cap[il]) return -1;
    size_t off = 0;
    for (int il = 0; il < IK_NL_VIRT; il++) {
        int d = G->layer_dev[lphys(il)];
        cudaSetDevice(G->devs[d]);
        cudaStream_t st = G->stream[d];
        void* dev[3];
        size_t sz[3];
        park_layer_ranges(G, il, pos, rings_only, dev, sz);
        for (int j = 0; j < 3; j++) {
            if (!dev[j] || !sz[j]) continue;
            if (save) cudaMemcpyAsync(host + off, dev[j], sz[j], cudaMemcpyDeviceToHost, st);
            else cudaMemcpyAsync(dev[j], host + off, sz[j], cudaMemcpyHostToDevice, st);
            off += sz[j];
        }
    }
    for (int d = 0; d < G->n_dev; d++) { cudaSetDevice(G->devs[d]); cudaStreamSynchronize(G->stream[d]); }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int ik_gpu_park(void* ctx, void* dst, int pos, int rings_only) {
    GpuState* G = (GpuState*)ctx;
    if (!G || G->mode == 0 || !dst) return -1;
    return park_copy(G, (uint8_t*)dst, pos, rings_only, 1);
}

int ik_gpu_unpark(void* ctx, const void* src, int pos, int rings_only) {
    GpuState* G = (GpuState*)ctx;
    if (!G || G->mode == 0 || !src) return -1;
    return park_copy(G, (uint8_t*)src, pos, rings_only, 0);
}

/* Exact-repeat state shares the unchanged global KV prefix with the running conversation. */
static void gpu_repeat_state_free(GpuState* G) {
    for (int d = 0; d < G->n_dev; ++d) {
        if (!G->d_repeat_state[d]) continue;
        cudaSetDevice(G->devs[d]);
        cudaFree(G->d_repeat_state[d]);
        G->d_repeat_state[d] = NULL;
    }
    G->repeat_state_pos = 0;
}

int ik_gpu_repeat_state(void* ctx, int pos, int save) {
#ifdef IK_HIP_HOST
    return -1;
#else
    GpuState* G = (GpuState*)ctx;
    if (!G || !G->mode || pos <= 0) return -1;
    const int supported = (G->n_dev == 1 && G->cc[0] >= 80) ||
                          (G->n_dev == 2 && G->cc[0] == 35 && G->cc[1] == 35);
    if (!supported) return -1;
    const int reserve_pos = G->repeat_window ? IK_SWA : -1;
    const int state_pos = G->repeat_window ? pos : -1;
    if (save) {
        G->repeat_state_pos = 0;
        size_t allocated_bytes = 0;
        for (int d = 0; d < G->n_dev; ++d) {
            if (G->d_repeat_state[d]) continue;
            size_t total = 0;
            for (int il = 0; il < IK_NL_VIRT; ++il) {
                if (G->layer_dev[lphys(il)] != d) continue;
                void* ranges[5];
                size_t bytes[5];
                gpu_state_ranges(G, il, reserve_pos, ranges, bytes);
                for (int j = 0; j < 5; ++j) total += bytes[j];
            }
            if (!total) continue;
            if (cudaSetDevice(G->devs[d]) != cudaSuccess ||
                cudaMalloc((void**)&G->d_repeat_state[d], total) != cudaSuccess) {
                (void)cudaGetLastError();
                gpu_repeat_state_free(G);
                return -1;
            }
            allocated_bytes += total;
        }
        if (G->repeat_window && allocated_bytes)
            fprintf(stderr, "inkling2_gpu: compact exact-repeat checkpoint allocated %.1f MiB\n",
                    (double)allocated_bytes / (1024 * 1024));
    } else if (G->repeat_state_pos != pos) {
        return -1;
    } else {
        G->decode_replica_ready = 0;
        G->decode_int8_valid = 0;
        memset(G->peer_prefix_tokens, 0, sizeof(G->peer_prefix_tokens));
    }
    int ok = 1;
    for (int d = 0; d < G->n_dev; ++d) {
        if (!G->d_repeat_state[d]) continue;
        if (cudaSetDevice(G->devs[d]) != cudaSuccess) { ok = 0; continue; }
        size_t offset = 0;
        for (int il = 0; il < IK_NL_VIRT; ++il) {
            if (G->layer_dev[lphys(il)] != d) continue;
            void* ranges[5];
            size_t bytes[5];
            gpu_state_ranges(G, il, state_pos, ranges, bytes);
            for (int j = 0; j < 5; ++j) {
                if (!bytes[j]) continue;
                void* slot = G->d_repeat_state[d] + offset;
                if (cudaMemcpyAsync(save ? slot : ranges[j], save ? ranges[j] : slot,
                                    bytes[j], cudaMemcpyDeviceToDevice, G->stream[d]) != cudaSuccess) ok = 0;
                offset += bytes[j];
            }
        }
    }
    for (int d = 0; d < G->n_dev; ++d) {
        if (!G->d_repeat_state[d]) continue;
        if (cudaSetDevice(G->devs[d]) != cudaSuccess || cudaStreamSynchronize(G->stream[d]) != cudaSuccess) ok = 0;
    }
    G->repeat_state_pos = ok ? pos : 0;
    return ok ? 0 : -1;
#endif
}

int ik_gpu_head_argmax(void* ctx, const float* x_2304, int* out_tok) {
    if (!ctx || !x_2304 || !out_tok) return -1;
    GpuState* G = (GpuState*)ctx;
    if (G->mode == 0) return -1;
    for (int s = 0; s < G->n_dev; s++) {
        if (G->head_shard[s].rows <= 0) continue;
        CK(cudaSetDevice(G->devs[s]));
        cudaStream_t st = G->stream[s];
        CK(cudaMemcpyAsync(G->in0[s], x_2304, (size_t)IK_D * sizeof(float), cudaMemcpyHostToDevice, st));
        launch_quant_if_dp4a(G, s, G->in0[s], IK_D, 1, G->xq4[s], G->xd[s]);
        launch_q8g16(G, s, st, &G->head_shard[s], 1, G->in0[s], G->xq4[s], G->xd[s], G->d_logits[s], G->head_shard[s].rows);
        int rows = G->head_shard[s].rows, off = G->head_shard[s].split_off, nblk_t2 = 128;
        void* a1[4] = { &G->d_logits[s], &rows, &off, &G->d_top2_blk[s] };
        kl_launch(G->fn[s][FN_TOP2_S1], 128, 1, 1, 256, 1, 1, st, a1);
        void* a2[3] = { &G->d_top2_blk[s], &nblk_t2, &G->d_top2_res[s] };
        kl_launch(G->fn[s][FN_TOP2_S2], 1, 1, 1, 256, 1, 1, st, a2);
        CK(cudaMemcpyAsync(&G->h_pin_top2[s * IK_MAXB], G->d_top2_res[s], sizeof(IkTop2), cudaMemcpyDeviceToHost, st));
    }
    int bt = 0;
    float m1 = -1e30f;
    for (int s = 0; s < G->n_dev; s++) {
        if (G->head_shard[s].rows <= 0) continue;
        CK(cudaSetDevice(G->devs[s]));
        CK(cudaStreamSynchronize(G->stream[s]));
        IkTop2 r = G->h_pin_top2[s * IK_MAXB];
        if (r.m1 > m1 || (r.m1 == m1 && r.tok < bt)) {
            m1 = r.m1;
            bt = r.tok;
        }
    }
    *out_tok = bt;
    return 0;
}

int ik_gpu_head_argmax_val(void* ctx, const float* x_2304) {
    int tok = -1;
    if (ik_gpu_head_argmax(ctx, x_2304, &tok) != 0) return -1;
    return tok;
}

/* ---------------------------------------------------------------- Concurrent Split Hooks (hetero_k420) */
static void scatter_rows(const float* h_pin, int T, int gpu_rows, float* dst, int dst_off, int dst_stride) {
    if (gpu_rows <= 0) return;
    for (int t = 0; t < T; t++)
        memcpy(dst + (size_t)t * dst_stride + dst_off, h_pin + (size_t)t * gpu_rows, (size_t)gpu_rows * sizeof(float));
}

static int ik_gpu_qkvg_start(void* ctx, int ip, int T, const float* in0, const float* in1, const float* in2,
                             const int8_t* xq0, const float* xd0, const int8_t* xq1, const float* xd1,
                             const int8_t* xq2, const float* xd2) {
    (void)xq0; (void)xd0; (void)xq1; (void)xd1; (void)xq2; (void)xd2;
    GpuState* G = (GpuState*)ctx;
    GpuPhysLayer* gl = &G->L[ip];
    cudaSetDevice(G->devs[0]);
    cudaStream_t st = G->stream[0];
    int same = (in0 == in1 && in0 == in2);
    size_t vf = (size_t)T * IK_D;
    size_t sz = vf * sizeof(float);
    float* hp0 = G->h_pin_f;
    memcpy(hp0, in0, sz);
    cudaMemcpyAsync(G->in0[0], hp0, sz, cudaMemcpyHostToDevice, st);
    if (!same) {
        float* hp1 = hp0 + vf;
        float* hp2 = hp1 + vf;
        memcpy(hp1, in1, sz);
        memcpy(hp2, in2, sz);
        cudaMemcpyAsync(G->in1[0], hp1, sz, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(G->in2[0], hp2, sz, cudaMemcpyHostToDevice, st);
    }
    const float* p1 = same ? G->in0[0] : G->in1[0];
    const float* p2 = same ? G->in0[0] : G->in2[0];
    launch_quant_if_dp4a(G, 0, G->in0[0], IK_D, T, G->xq4[0], G->xd[0]);
    if (!same) {
        launch_quant_if_dp4a(G, 0, p1, IK_D, T, G->xq4_b[0], G->xd_b[0]);
        launch_quant_if_dp4a(G, 0, p2, IK_D, T, G->xq4_c[0], G->xd_c[0]);
    }
    const int32_t* q1 = same ? G->xq4[0] : G->xq4_b[0];
    const float*   d1 = same ? G->xd[0]  : G->xd_b[0];
    const int32_t* q2 = same ? G->xq4[0] : G->xq4_c[0];
    const float*   d2 = same ? G->xd[0]  : G->xd_c[0];
    if (gl->wq.rows > 0)    launch_q8g16(G, 0, st, &gl->wq,    T, G->in0[0], G->xq4[0], G->xd[0], G->q[0], gl->wq.rows);
    if (gl->wk.rows > 0)    launch_q8g16(G, 0, st, &gl->wk,    T, p1,        q1,        d1,       G->k[0], gl->wk.rows);
    if (gl->wv.rows > 0)    launch_q8g16(G, 0, st, &gl->wv,    T, p2,        q2,        d2,       G->v[0], gl->wv.rows);
    if (gl->wgate.rows > 0) launch_q8g16(G, 0, st, &gl->wgate, T, G->in0[0], G->xq4[0], G->xd[0], G->g[0], gl->wgate.rows);
    return 0;
}

static void copy_back_rows(cudaStream_t st, const float* d_src, float* h_pin, int T, int gpu_rows, float* dst, int dst_off, int dst_stride) {
    if (gpu_rows <= 0) return;
    cudaMemcpyAsync(h_pin, d_src, (size_t)T * gpu_rows * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    scatter_rows(h_pin, T, gpu_rows, dst, dst_off, dst_stride);
}

static void ik_gpu_qkvg_wait(void* ctx, int ip, int T, float* q, float* k, float* v, float* g, float* r) {
    (void)r;
    GpuState* G = (GpuState*)ctx;
    GpuPhysLayer* gl = &G->L[ip];
    if (gl->wq.rows <= 0 && gl->wk.rows <= 0 && gl->wv.rows <= 0 && gl->wgate.rows <= 0) return;
    cudaSetDevice(G->devs[0]);
    cudaStream_t st = G->stream[0];
    float* p = G->h_pin_qkv;
    float* pq = p; if (gl->wq.rows > 0) { cudaMemcpyAsync(pq, G->q[0], (size_t)T * gl->wq.rows * sizeof(float), cudaMemcpyDeviceToHost, st); p += (size_t)T * gl->wq.rows; }
    float* pk = p; if (gl->wk.rows > 0) { cudaMemcpyAsync(pk, G->k[0], (size_t)T * gl->wk.rows * sizeof(float), cudaMemcpyDeviceToHost, st); p += (size_t)T * gl->wk.rows; }
    float* pv = p; if (gl->wv.rows > 0) { cudaMemcpyAsync(pv, G->v[0], (size_t)T * gl->wv.rows * sizeof(float), cudaMemcpyDeviceToHost, st); p += (size_t)T * gl->wv.rows; }
    float* pg = p; if (gl->wgate.rows > 0) { cudaMemcpyAsync(pg, G->g[0], (size_t)T * gl->wgate.rows * sizeof(float), cudaMemcpyDeviceToHost, st); }
    cudaStreamSynchronize(st);
    scatter_rows(pq, T, gl->wq.rows,    q, gl->wq.split_off,    IK_QDIM);
    scatter_rows(pk, T, gl->wk.rows,    k, gl->wk.split_off,    IK_GQADIM);
    scatter_rows(pv, T, gl->wv.rows,    v, gl->wv.split_off,    IK_GQADIM);
    scatter_rows(pg, T, gl->wgate.rows, g, gl->wgate.split_off, IK_QDIM);
}

static int ik_gpu_o_start(void* ctx, int ip, int T, const float* x, const int8_t* xq, const float* xd) {
    (void)xq; (void)xd;
    GpuState* G = (GpuState*)ctx;
    GpuPhysLayer* gl = &G->L[ip];
    if (gl->wo.rows <= 0) return 0;
    cudaSetDevice(G->devs[0]);
    cudaStream_t st = G->stream[0];
    size_t sz = (size_t)T * IK_QDIM * sizeof(float);
    memcpy(G->h_pin_f, x, sz);
    cudaMemcpyAsync(G->attn[0], G->h_pin_f, sz, cudaMemcpyHostToDevice, st);
    launch_quant_if_dp4a(G, 0, G->attn[0], IK_QDIM, T, G->xq4[0], G->xd[0]);
    launch_q8g16(G, 0, st, &gl->wo, T, G->attn[0], G->xq4[0], G->xd[0], G->o[0], gl->wo.rows);
    return 0;
}

static void ik_gpu_o_wait(void* ctx, int ip, int T, float* out) {
    GpuState* G = (GpuState*)ctx;
    GpuPhysLayer* gl = &G->L[ip];
    cudaSetDevice(G->devs[0]);
    copy_back_rows(G->stream[0], G->o[0], G->h_pin_qkv, T, gl->wo.rows, out, gl->wo.split_off, IK_D);
}

static int ik_gpu_moe_start(void* ctx, int ip, int T, const float* x, const int8_t* xq, const float* xd,
                            const int* sel, const float* wsel, uint8_t* on_gpu_mask) {
    (void)xq; (void)xd; (void)wsel;
    GpuState* G = (GpuState*)ctx;
    GpuPhysLayer* gl = &G->L[ip];
    int seen[IK_NE], cnt[IK_NE];
    for (int i = 0; i < IK_NE; i++) seen[i] = -1;
    int* uniq_e   = G->h_pin_moe_meta;
    int* u_off    = uniq_e + IK_NE;
    int* tok_idx  = u_off + (IK_NE + 1);
    int* tok_slot = tok_idx + G->max_batch * IK_NU;
    int uniq_n = 0;
    for (int i = 0; i < T * IK_NU; i++) {
        int e = sel[i];
        uint8_t og = gl->on_dev[e];
        on_gpu_mask[i] = og;
        G->last_moe_mask[i] = og;
        if (!og) continue;
        if (seen[e] < 0) { seen[e] = uniq_n; uniq_e[uniq_n] = e; cnt[uniq_n++] = 0; }
        cnt[seen[e]]++;
    }
    G->last_moe_any = (uniq_n > 0);
    if (uniq_n == 0) return 0;
    u_off[0] = 0;
    for (int u = 0; u < uniq_n; u++) { u_off[u + 1] = u_off[u] + cnt[u]; cnt[u] = 0; }
    for (int i = 0; i < T * IK_NU; i++) {
        if (!on_gpu_mask[i]) continue;
        int u = seen[sel[i]];
        int k = u_off[u] + cnt[u]++;
        tok_idx[k] = i / IK_NU;
        tok_slot[k] = i % IK_NU;
    }
    cudaSetDevice(G->devs[0]);
    cudaStream_t st = G->stream[0];
    memcpy(G->h_pin_f, x, (size_t)T * IK_D * sizeof(float));
    cudaMemcpyAsync(G->ffnin[0], G->h_pin_f, (size_t)T * IK_D * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(G->d_uniq_e[0], uniq_e, (size_t)uniq_n * sizeof(int), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(G->d_u_off[0], u_off, (size_t)(uniq_n + 1) * sizeof(int), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(G->d_tok_idx[0], tok_idx, (size_t)u_off[uniq_n] * sizeof(int), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(G->d_tok_slot[0], tok_slot, (size_t)u_off[uniq_n] * sizeof(int), cudaMemcpyHostToDevice, st);
    {
        launch_quant_if_dp4a(G, 0, G->ffnin[0], IK_D, T, G->xq4[0], G->xd[0]);
        launch_static_moe_kernels(G, 0, st, gl, T, u_off[uniq_n], uniq_n);
    }
    return 0;
}

static void ik_gpu_moe_wait(void* ctx, int ip, int T, float* out) {
    (void)ip;
    GpuState* G = (GpuState*)ctx;
    if (!G->last_moe_any) return;
    cudaSetDevice(G->devs[0]);
    cudaMemcpyAsync(G->h_pin_exps, G->exps_out[0], (size_t)T * IK_NU * IK_D * sizeof(float), cudaMemcpyDeviceToHost, G->stream[0]);
    cudaStreamSynchronize(G->stream[0]);
    for (int i = 0; i < T * IK_NU; i++) {
        if (G->last_moe_mask[i]) memcpy(out + (size_t)i * IK_D, G->h_pin_exps + (size_t)i * IK_D, IK_D * sizeof(float));
    }
}

static int ik_gpu_head_start(void* ctx, int T, const float* x, const int8_t* xq, const float* xd) {
    (void)xq; (void)xd;
    GpuState* G = (GpuState*)ctx;
    if (G->head_shard[0].rows <= 0) return 0;
    cudaSetDevice(G->devs[0]);
    cudaStream_t st = G->stream[0];
    cudaMemcpyAsync(G->in0[0], x, (size_t)T * IK_D * sizeof(float), cudaMemcpyHostToDevice, st);
    if (T <= IK_MAX_LOGIT_T) {
        launch_quant_if_dp4a(G, 0, G->in0[0], IK_D, T, G->xq4[0], G->xd[0]);
        launch_q8g16(G, 0, st, &G->head_shard[0], T, G->in0[0], G->xq4[0], G->xd[0], G->d_logits[0], G->head_shard[0].rows);
    }
    return 0;
}

static void ik_gpu_head_wait(void* ctx, int T, float* logits) {
    GpuState* G = (GpuState*)ctx;
    if (G->head_shard[0].rows <= 0) return;
    cudaSetDevice(G->devs[0]);
    cudaStream_t st = G->stream[0];
    if (T <= IK_MAX_LOGIT_T) {
        copy_back_rows(st, G->d_logits[0], G->h_pin_logits, T,
                       G->head_shard[0].rows, logits, G->head_shard[0].split_off, IK_V_UNPAD);
    } else {
        for (int tc0 = 0; tc0 < T; tc0 += IK_MAX_LOGIT_T) {
            int nt = T - tc0; if (nt > IK_MAX_LOGIT_T) nt = IK_MAX_LOGIT_T;
            const float* xc = G->in0[0] + (size_t)tc0 * IK_D;
            launch_quant_if_dp4a(G, 0, xc, IK_D, nt, G->xq4[0], G->xd[0]);
            launch_q8g16(G, 0, st, &G->head_shard[0], nt, xc, G->xq4[0], G->xd[0], G->d_logits[0], G->head_shard[0].rows);
            copy_back_rows(st, G->d_logits[0], G->h_pin_logits, nt,
                           G->head_shard[0].rows, logits + (size_t)tc0 * IK_V_UNPAD, G->head_shard[0].split_off, IK_V_UNPAD);
        }
    }
}

static void ik_gpu_reset(void* ctx) {
    GpuState* G = (GpuState*)ctx;
    G->decode_replica_ready = 0;
    G->decode_int8_valid = 0;
    memset(G->peer_prefix_tokens, 0, sizeof(G->peer_prefix_tokens));
    for (int il = 0; il < IK_NL_VIRT; il++) {
        int d = G->layer_dev[lphys(il)];
        cudaSetDevice(G->devs[d]);
        if (G->d_conv_hist[il]) CKV(cudaMemsetAsync(G->d_conv_hist[il], 0, (size_t)3 * IK_CHSCONV * sizeof(float), G->stream[d]));
        if (G->kv_k[il]) {
            size_t kvb = (size_t)G->kv_cap[il] * IK_GQADIM * sizeof(uint16_t);
            CKV(cudaMemsetAsync(G->kv_k[il], 0, kvb, G->stream[d]));
            CKV(cudaMemsetAsync(G->kv_v[il], 0, kvb, G->stream[d]));
        }
    }
    for (int d = 0; d < G->n_dev; d++) { cudaSetDevice(G->devs[d]); cudaStreamSynchronize(G->stream[d]); }
}

static void ik_gpu_on_roll(void* ctx, int pos) {
    (void)pos;
    GpuState* G = (GpuState*)ctx;
    if (!G->cpu_conv_hist_ptr) return;
    for (int il = 0; il < IK_NL_VIRT; il++) {
        if (!G->d_conv_hist[il]) continue;
        int d = G->layer_dev[lphys(il)];
        cudaSetDevice(G->devs[d]);
        const float* src = G->cpu_conv_hist_ptr + (size_t)il * 3 * IK_CHSCONV;
        CKV(cudaMemcpyAsync(G->d_conv_hist[il], src, (size_t)3 * IK_CHSCONV * sizeof(float), cudaMemcpyHostToDevice, G->stream[d]));
    }
    for (int d = 0; d < G->n_dev; d++) { cudaSetDevice(G->devs[d]); cudaStreamSynchronize(G->stream[d]); }
}

void ik_gpu_free(void* ctx);

static void mat_slab_bytes(int rows, int cols, int ty, size_t* out_sc, size_t* out_qs) {
    if (ty == TY_NVFP4) {
        *out_sc = (size_t)(rows / 16) * (cols / QK_NV) * 64u;
        *out_qs = (size_t)(rows / 16) * (cols / QK_NV) * 512u;
    } else if (ty == TY_IQ2XXS_128) {
        *out_sc = (size_t)(rows / 16) * (cols / QK_IQ2) * 32u;
        *out_qs = (size_t)(rows / 16) * (cols / QK_IQ2) * 512u;
    } else if (ty == TY_IQ2XS_128) {
        *out_sc = (size_t)(rows / 16) * (cols / QK_IQ2) * 96u;
        *out_qs = (size_t)(rows / 16) * (cols / QK_IQ2) * 512u;
    } else {
        *out_sc = 0; *out_qs = 0;
    }
}

static size_t raw_exp_bytes(int rows, int cols, int ty) {
    if (ty == TY_NVFP4)      return (size_t)rows * (cols / QK_NV) * BNV;
    if (ty == TY_IQ2XXS_128) return (size_t)rows * (cols / QK_IQ2) * BIQ2_XXS;
    if (ty == TY_IQ2XS_128)  return (size_t)rows * (cols / QK_IQ2) * BIQ2_XS;
    if (ty == TY_Q5K)        return (size_t)rows * (cols / QK_K) * BQ5K;
    return (size_t)rows * (cols / QK_Q8) * BQ8;
}

/* ---------------------------------------------------------------- Host RAM Cap + O_DIRECT Disk Ring (hostcap) */
#define IK_HC_ALIGN 4096u
#define IK_HC_QSIZE 256
#define IK_HC_MAX_THREADS 16

typedef struct {
    int ring_idx;
    uint64_t file_off;
    size_t read_bytes;
} IkHcJob;

typedef struct {
    GpuState* G;
    int il;
    int ip;
} IkHcVisitCtx;

typedef struct IkHostCap {
    int fd;
    int use_odirect;
    int n_ring;
    int lookahead;
    int n_threads;
    size_t ent_stride;
    size_t ring_off;
    size_t arena_bytes;
    uint8_t* arena_h;
    uint8_t* arena_d;
    uint64_t exp_layout[IK_NL_PHYS * 4];
    uint8_t is_disk[IK_NL_PHYS * IK_NE];
    uint64_t file_off[IK_NL_PHYS * IK_NE];
    size_t read_bytes[IK_NL_PHYS * IK_NE];
    int n_resident;
    int n_disk;

    /* Mapped pinned pristine pointer tables (updated by hc_visit_cb, read by k_slot_lookup/k_hc_bind_live) */
    const uint8_t** h_prist_gu_sc;
    const uint8_t** h_prist_gu_qs;
    const uint8_t** h_prist_dn_sc;
    const uint8_t** h_prist_dn_qs;

    /* Per-virtual-layer pinned D2H buffers & callback contexts (CUDA-graph safe) */
    int* sel_buf[IK_NL_VIRT];
    int* nu_buf;
    IkHcVisitCtx visit_ctx[IK_NL_VIRT];

    /* Ring bookkeeping (protected by mu) */
    int* ring_key;
    uint64_t* ring_lu;
    int* ring_busy;
    int key_ring[IK_NL_PHYS * IK_NE];
    uint64_t visit_no;
    int cur_picks[IK_NL_VIRT][IK_NE];
    int cur_n[IK_NL_VIRT];
    int prev_picks[IK_NL_VIRT][IK_NE];
    int prev_n[IK_NL_VIRT];

    /* Telemetry */
    uint64_t ring_hits;
    uint64_t sync_reads;
    uint64_t prefetch_reads;
    int io_err;

    /* Background O_DIRECT pread worker pool */
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    IkHcJob queue[IK_HC_QSIZE];
    int q_head, q_tail, q_count;
    int shutdown;
    pthread_t threads[IK_HC_MAX_THREADS];
    int threads_started;
} IkHostCap;

static size_t hc_align_up(size_t x) {
    return (x + IK_HC_ALIGN - 1u) & ~(size_t)(IK_HC_ALIGN - 1u);
}

static void* hc_worker_main(void* arg) {
    IkHostCap* hc = (IkHostCap*)arg;
    for (;;) {
        pthread_mutex_lock(&hc->mu);
        while (hc->q_count == 0 && !hc->shutdown) {
            pthread_cond_wait(&hc->cv_work, &hc->mu);
        }
        if (hc->shutdown && hc->q_count == 0) {
            pthread_mutex_unlock(&hc->mu);
            return NULL;
        }
        IkHcJob job = hc->queue[hc->q_head];
        hc->q_head = (hc->q_head + 1) % IK_HC_QSIZE;
        hc->q_count--;
        pthread_mutex_unlock(&hc->mu);

        uint8_t* dst = hc->arena_h + hc->ring_off + (size_t)job.ring_idx * hc->ent_stride;
        size_t done = 0;
        int err = 0;
        while (done < job.read_bytes) {
            ssize_t r = pread(hc->fd, dst + done, job.read_bytes - done, (off_t)(job.file_off + done));
            if (r <= 0) { err = 1; break; }
            done += (size_t)r;
        }
        if (!hc->use_odirect) {
            posix_fadvise(hc->fd, (off_t)job.file_off, (off_t)job.read_bytes, POSIX_FADV_DONTNEED);
        }

        pthread_mutex_lock(&hc->mu);
        if (err) hc->io_err = 1;
        hc->ring_busy[job.ring_idx] = 0;
        pthread_cond_broadcast(&hc->cv_done);
        pthread_mutex_unlock(&hc->mu);
    }
}

/* Caller holds hc->mu. Returns ring index >= 0 or -1 if none evictable without waiting. */
static int hc_pick_victim_locked(IkHostCap* hc, uint64_t protect_after) {
    int best = -1;
    uint64_t best_lu = ~((uint64_t)0);
    for (int r = 0; r < hc->n_ring; r++) {
        if (hc->ring_busy[r]) continue;
        if (hc->ring_key[r] < 0) return r;
        if (hc->ring_lu[r] < protect_after && (best < 0 || hc->ring_lu[r] < best_lu)) {
            best = r;
            best_lu = hc->ring_lu[r];
        }
    }
    return best;
}

/* Caller holds hc->mu. Binds ring entry r to key and enqueues its pread job. */
static void hc_submit_locked(IkHostCap* hc, int r, int key, uint64_t touch) {
    int old = hc->ring_key[r];
    if (old >= 0) hc->key_ring[old] = -1;
    hc->ring_key[r] = key;
    hc->key_ring[key] = r;
    hc->ring_lu[r] = touch;
    hc->ring_busy[r] = 1;

    int ip = key / IK_NE;
    uint64_t gs = hc->exp_layout[ip * 4 + 0];
    uint64_t gq = hc->exp_layout[ip * 4 + 1];
    uint64_t ds = hc->exp_layout[ip * 4 + 2];
    uint64_t dq = hc->exp_layout[ip * 4 + 3];
    const uint8_t* devp = hc->arena_d + hc->ring_off + (size_t)r * hc->ent_stride;
    hc->h_prist_gu_sc[key] = devp;
    hc->h_prist_gu_qs[key] = gq ? (devp + gs) : NULL;
    hc->h_prist_dn_sc[key] = devp + gs + gq;
    hc->h_prist_dn_qs[key] = dq ? (devp + gs + gq + ds) : NULL;

    while (hc->q_count >= IK_HC_QSIZE) {
        pthread_cond_wait(&hc->cv_done, &hc->mu);
    }
    hc->queue[hc->q_tail].ring_idx = r;
    hc->queue[hc->q_tail].file_off = hc->file_off[key];
    hc->queue[hc->q_tail].read_bytes = hc->read_bytes[key];
    hc->q_tail = (hc->q_tail + 1) % IK_HC_QSIZE;
    hc->q_count++;
    pthread_cond_signal(&hc->cv_work);
}

static void hc_visit_cb(void* arg) {
    IkHcVisitCtx* ctx = (IkHcVisitCtx*)arg;
    GpuState* G = ctx->G;
    IkHostCap* hc = G->hc;
    if (!hc) return;
    int il = ctx->il;
    int ip = ctx->ip;
    int nu = hc->nu_buf[il];
    if (nu > IK_NE) nu = IK_NE;
    const int* ids = hc->sel_buf[il];

    pthread_mutex_lock(&hc->mu);
    uint64_t V = ++hc->visit_no;
    if (il == 0) {
        for (int l = 0; l < IK_NL_VIRT; l++) {
            hc->prev_n[l] = hc->cur_n[l];
            if (hc->cur_n[l] > 0) memcpy(hc->prev_picks[l], hc->cur_picks[l], (size_t)hc->cur_n[l] * sizeof(int));
            hc->cur_n[l] = 0;
        }
    }

    int waits[IK_NE];
    int n_waits = 0;
    int n_disk_picks = 0;
    for (int u = 0; u < nu; u++) {
        int e = ids[u];
        if (e < 0 || e >= IK_NE) continue;
        int key = ip * IK_NE + e;
        if (!hc->is_disk[key]) continue;
        hc->cur_picks[il][n_disk_picks++] = e;
        int r = hc->key_ring[key];
        if (r >= 0) {
            if (hc->ring_lu[r] < V) hc->ring_lu[r] = V;
            hc->ring_hits++;
            waits[n_waits++] = r;
        } else {
            int victim = hc_pick_victim_locked(hc, V);
            while (victim < 0) {
                /* Wait for an in-flight prefetch on an older entry to complete */
                int any_busy = 0;
                for (int k = 0; k < hc->n_ring; k++) {
                    if (hc->ring_busy[k] && hc->ring_lu[k] < V) { any_busy = 1; break; }
                }
                if (!any_busy) break;
                pthread_cond_wait(&hc->cv_done, &hc->mu);
                victim = hc_pick_victim_locked(hc, V);
            }
            if (victim >= 0) {
                hc_submit_locked(hc, victim, key, V);
                hc->sync_reads++;
                waits[n_waits++] = victim;
            }
        }
    }
    hc->cur_n[il] = n_disk_picks;

    /* Wait until every disk-tier expert needed by this visit is resident in the ring */
    for (;;) {
        int pending = 0;
        for (int i = 0; i < n_waits; i++) {
            if (hc->ring_busy[waits[i]]) { pending = 1; break; }
        }
        if (!pending) break;
        pthread_cond_wait(&hc->cv_done, &hc->mu);
    }

    /* Loop-aware lookahead prefetch for the next few virtual layer visits */
    for (int step = 1; step <= hc->lookahead; step++) {
        int il2 = il + step;
        if (il2 >= IK_NL_VIRT) break;
        int ip2 = lphys(il2);
        const int* pred = NULL;
        int pn = 0;
        if (il2 >= 18 && il2 < 42 && hc->cur_n[il2 - 12] > 0) {
            pred = hc->cur_picks[il2 - 12];
            pn = hc->cur_n[il2 - 12];
        } else if (hc->prev_n[il2] > 0) {
            pred = hc->prev_picks[il2];
            pn = hc->prev_n[il2];
        }
        for (int i = 0; i < pn; i++) {
            int key2 = ip2 * IK_NE + pred[i];
            if (!hc->is_disk[key2]) continue;
            int r2 = hc->key_ring[key2];
            if (r2 >= 0) {
                if (hc->ring_lu[r2] < V + (uint64_t)step) hc->ring_lu[r2] = V + (uint64_t)step;
                continue;
            }
            int v2 = hc_pick_victim_locked(hc, V);
            if (v2 < 0) break;
            hc_submit_locked(hc, v2, key2, V + (uint64_t)step);
            hc->prefetch_reads++;
        }
    }
    __sync_synchronize();
    pthread_mutex_unlock(&hc->mu);
}

static void hc_enqueue_visit(GpuState* G, int d, cudaStream_t st, int il, int uniq_n) {
    IkHostCap* hc = G->hc;
    if (!hc) return;
    cudaMemcpyAsync(hc->sel_buf[il], G->d_uniq_e[d], (size_t)uniq_n * sizeof(int), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(&hc->nu_buf[il], G->d_uniq_n[d], sizeof(int), cudaMemcpyDeviceToHost, st);
#ifndef IK_HIP_HOST
    cudaLaunchHostFunc(st, hc_visit_cb, &hc->visit_ctx[il]);
#else
    cudaStreamSynchronize(st);
    hc_visit_cb(&hc->visit_ctx[il]);
#endif
}

static void hc_free(GpuState* G) {
    IkHostCap* hc = G ? G->hc : NULL;
    if (!hc) return;
    if (hc->threads_started > 0) {
        pthread_mutex_lock(&hc->mu);
        hc->shutdown = 1;
        pthread_cond_broadcast(&hc->cv_work);
        pthread_cond_broadcast(&hc->cv_done);
        pthread_mutex_unlock(&hc->mu);
        for (int i = 0; i < hc->threads_started; i++) pthread_join(hc->threads[i], NULL);
    }
    pthread_mutex_destroy(&hc->mu);
    pthread_cond_destroy(&hc->cv_work);
    pthread_cond_destroy(&hc->cv_done);
    if (hc->fd >= 0) close(hc->fd);
    if (hc->arena_h) cudaFreeHost(hc->arena_h);
    if (hc->h_prist_gu_sc) cudaFreeHost((void*)hc->h_prist_gu_sc);
    if (hc->h_prist_gu_qs) cudaFreeHost((void*)hc->h_prist_gu_qs);
    if (hc->h_prist_dn_sc) cudaFreeHost((void*)hc->h_prist_dn_sc);
    if (hc->h_prist_dn_qs) cudaFreeHost((void*)hc->h_prist_dn_qs);
    if (hc->sel_buf[0]) cudaFreeHost(hc->sel_buf[0]);
    if (hc->nu_buf) cudaFreeHost(hc->nu_buf);
    free(hc->ring_key);
    free(hc->ring_lu);
    free(hc->ring_busy);
    free(hc);
    G->hc = NULL;
    G->d_prist_gu_sc = NULL;
    G->d_prist_gu_qs = NULL;
    G->d_prist_dn_sc = NULL;
    G->d_prist_dn_qs = NULL;
}

int ik_gpu_hostcap_stats(void* ctx, uint64_t* out7) {
    GpuState* G = (GpuState*)ctx;
    if (!G || !G->hc || !out7) return -1;
    IkHostCap* hc = G->hc;
    pthread_mutex_lock(&hc->mu);
    out7[0] = (uint64_t)hc->n_resident;
    out7[1] = (uint64_t)hc->n_disk;
    out7[2] = (uint64_t)hc->n_ring;
    out7[3] = (uint64_t)hc->arena_bytes;
    out7[4] = hc->ring_hits;
    out7[5] = hc->sync_reads;
    out7[6] = hc->prefetch_reads;
    pthread_mutex_unlock(&hc->mu);
    return 0;
}

static void ik_gpu_slot_stats_reset(GpuState* G) {
    if (!G || !G->d_slot_stats) return;
    cudaSetDevice(G->devs[0]);
    cudaMemset(G->d_slot_stats, 0, 2 * sizeof(uint64_t));
}

int ik_gpu_slot_stats(void* ctx, uint64_t* hits, uint64_t* misses) {
    GpuState* G = (GpuState*)ctx;
    if (!G || !G->use_slot_cache || !G->d_slot_stats) return -1;
    uint64_t tmp[2] = {0, 0};
    cudaSetDevice(G->devs[0]);
    if (cudaMemcpy(tmp, G->d_slot_stats, sizeof(tmp), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    if (hits) *hits = tmp[0];
    if (misses) *misses = tmp[1];
    return 0;
}

static size_t layer_exp_layout(int gu_ty, int dn_ty, uint64_t out[4]) {
    size_t gs = 0, gq = 0, ds = 0, dq = 0;
    mat_slab_bytes(IK_FF2, IK_D, gu_ty, &gs, &gq);
    mat_slab_bytes(IK_D, IK_FF, dn_ty, &ds, &dq);
    if (gu_ty == TY_Q5K) { gs = raw_exp_bytes(IK_FF2, IK_D, TY_Q5K); gq = 0; }
    if (gu_ty == TY_Q8)  { gs = (size_t)(IK_FF2 / 16) * (IK_D / QK_Q8) * 32u; gq = (size_t)(IK_FF2 / 16) * (IK_D / QK_Q8) * 512u; }
    if (dn_ty == TY_Q8)  { ds = (size_t)(IK_D / 16) * (IK_FF / QK_Q8) * 32u; dq = (size_t)(IK_D / 16) * (IK_FF / QK_Q8) * 512u; }
    out[0] = (uint64_t)gs; out[1] = (uint64_t)gq; out[2] = (uint64_t)ds; out[3] = (uint64_t)dq;
    return gs + gq + ds + dq;
}

void* ik_gpu_init(const char* gguf_path, size_t data_start,
                  const uint64_t* g_offs, const int* g_tys,
                  const uint64_t* l_offs, const int* l_tys,
                  int ctx, int mode, int n_dev, const int* devs, const int* layer_dev,
                  const uint8_t* exp_plan, int n_dcache,
                  int split_q, int split_k, int split_v, int split_g, int split_o, int split_head,
                  float* cpu_conv_hist, ik_cpu_moe_fn cpu_moe_fn,
                  const char* const* ptx_per_dev, IkGpuHooks* out_hooks) {
    mv_init();
    if (load_cuda_driver_api() != 0) return NULL;
    int fd = open(gguf_path, O_RDONLY);
    if (fd < 0) { perror("ik_gpu_init open"); return NULL; }
    struct stat st_f;
    if (fstat(fd, &st_f) != 0) { close(fd); return NULL; }
    uint8_t* mmap_ptr = (uint8_t*)mmap(NULL, (size_t)st_f.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (mmap_ptr == MAP_FAILED) { close(fd); return NULL; }
    const uint8_t* base = mmap_ptr + data_start;

    GpuState* G = (GpuState*)calloc(1, sizeof(GpuState));
    G->q8_single_mode = g_q8_single;
    G->prompt_bucket_enabled = g_prompt_bucket;
    G->bucket_one = g_bucket_one;
    G->mode = mode;
    G->n_dev = n_dev;
    G->max_batch = g_maxb;
    G->ctx_cap = ctx;
    G->cpu_conv_hist_ptr = cpu_conv_hist;
    G->cpu_moe_fn = cpu_moe_fn;
    G->split_q = split_q; G->split_k = split_k; G->split_v = split_v;
    G->split_g = split_g; G->split_o = split_o; G->split_head = split_head;
    for (int i = 0; i < IK_NL_PHYS; i++) G->layer_dev[i] = layer_dev ? layer_dev[i] : 0;

    G->stage_cap = 4u << 20;
    for (int d = 0; d < n_dev; d++) {
        G->devs[d] = devs[d];
        cudaSetDevice(G->devs[d]);
        cudaFree(0); /* Force primary context initialization on device devs[d] */
        IK_DEVPROP prop;
        cudaGetDeviceProperties(&prop, G->devs[d]);
        G->cc[d] = prop.major * 10 + prop.minor;
        cudaStreamCreate(&G->stream[d]);
        cudaStreamCreate(&G->xfer_stream[d]);
        cudaEventCreateWithFlags(&G->ev_done[d], cudaEventDisableTiming);
        cudaMalloc((void**)&G->d_stage[d], G->stage_cap);

        CUresult cr = fn_cuModuleLoadData(&G->cu_mod[d], ptx_per_dev[d]);
        if (cr != CUDA_SUCCESS) {
            fprintf(stderr, "inkling2_gpu: cuModuleLoadData failed on dev %d (CUresult=%d)\n", G->devs[d], (int)cr);
            return NULL;
        }
        for (int k = 0; k < FN_COUNT; k++) {
            cr = fn_cuModuleGetFunction(&G->fn[d][k], G->cu_mod[d], k_kernel_names[k]);
            if (cr == CUDA_SUCCESS) kl_trace_name(G->fn[d][k], k_kernel_names[k]);
            if (cr != CUDA_SUCCESS) {
                fprintf(stderr, "inkling2_gpu: cuModuleGetFunction(%s) failed (CUresult=%d)\n", k_kernel_names[k], (int)cr);
                return NULL;
            }
        }
    }

    G->nvfp4_gu_warps = 4;
    G->nvfp4_dn_warps = 4;
    const char* kepler_decode = getenv("KINDI_INKLING_KEPLER_DECODE");
    const int dual_kepler_decode = kepler_decode && kepler_decode[0] == '1' && mode != 0 && n_dev == 2 &&
                                  G->cc[0] == 35 && G->cc[1] == 35;
    const char* repeat_window = getenv("KINDI_INKLING_REPEAT_WINDOW");
    const int compact_repeat = (mode == 1 && n_dev == 1 && G->cc[0] == 86) || dual_kepler_decode;
    G->repeat_window = repeat_window ? *repeat_window == '1' : compact_repeat;
    G->attn_swa_decode_splits = g_attn_swa_splits ? g_attn_swa_splits : (dual_kepler_decode ? 8 : 16);
    if (dual_kepler_decode) {
        G->decode_int8_enabled = g_decode_parallel;
        G->decode_int8_aligned = 1;
        G->decode_int8_head_major = 1;
        G->nvfp4_single_mode = 3;
        const char* kepler_gu_warps = getenv("KINDI_INKLING_KEPLER_GU_WARPS");
        G->nvfp4_gu_warps = kepler_gu_warps && strcmp(kepler_gu_warps, "4") == 0 ? 4 : 8;
        const char* kepler_dn_warps = getenv("KINDI_INKLING_KEPLER_DN_WARPS");
        if (kepler_dn_warps) {
            int warps = atoi(kepler_dn_warps);
            if (warps == 2 || warps == 8) {
                G->nvfp4_dn_warps = warps;
                fprintf(stderr, "inkling2_gpu: Kepler NVFP4 decode down projection uses %d warps\n", warps);
            }
        }
        G->q5_single_paired = 1;
        if (!getenv("KINDI_INKLING_Q8_SINGLE")) G->q8_single_mode = 4;
        if (G->q8_single_mode == 4)
            fprintf(stderr, "inkling2_gpu: Kepler Q8 byte conversion enabled\n");
        if (g_attn_fast_split && g_atts_swa && !g_atts_off)
            fprintf(stderr, "inkling2_gpu: Kepler sliding-window decode uses %d ranges\n", G->attn_swa_decode_splits);
    }

    for (int d = 0; d < n_dev; d++) {   /* the PTX arch of each module: tensor-core kernels need compute_80+ */
        G->ptx_ver[d] = 0;
        if (fn_cuFuncGetAttribute) fn_cuFuncGetAttribute(&G->ptx_ver[d], CU_FUNC_ATTRIBUTE_PTX_VERSION, G->fn[d][FN_Q8_MMA]);
    }
    G->mmap_fd = fd;
    G->mmap_ptr = mmap_ptr;
    G->mmap_sz = (size_t)st_f.st_size;
    G->cpu_tok_embd = base + g_offs[0];
    float* tnorm = (float*)malloc(IK_D * sizeof(float));
    memcpy(tnorm, base + g_offs[1], IK_D * sizeof(float));
    G->cpu_tok_norm = tnorm;

    cudaHostAlloc((void**)&G->h_pin_f, (size_t)G->max_batch * IK_NU * IK_D * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc((void**)&G->h_pin_exps, (size_t)G->max_batch * IK_NU * IK_D * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc((void**)&G->h_pin_logits, (size_t)n_dev * IK_LOGIT_ROWS * IK_V_UNPAD * sizeof(float), cudaHostAllocDefault);
    if (mode == 0) {
        cudaHostAlloc((void**)&G->h_pin_qkv, (size_t)G->max_batch * (2 * IK_QDIM + 2 * IK_GQADIM) * sizeof(float), cudaHostAllocDefault);
    }
    cudaHostAlloc((void**)&G->h_pin_sel, (size_t)G->max_batch * IK_NU * sizeof(int), cudaHostAllocDefault);
    cudaHostAlloc((void**)&G->h_pin_wsel, (size_t)G->max_batch * IK_NU * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc((void**)&G->h_pin_uniq_n, sizeof(int), cudaHostAllocDefault);
    cudaHostAlloc((void**)&G->h_pin_moe_meta, (size_t)(2 * IK_NE + 1 + 2 * G->max_batch * IK_NU) * sizeof(int), cudaHostAllocDefault);
    cudaHostAlloc((void**)&G->h_pin_cold_flag, 1, cudaHostAllocDefault);
    cudaHostAlloc((void**)&G->h_pin_gpu_mask, (size_t)G->max_batch * IK_NU, cudaHostAllocDefault);
    cudaHostAlloc((void**)&G->h_pin_top2, (size_t)n_dev * IK_MAXB * sizeof(IkTop2), cudaHostAllocDefault);
    cudaHostAlloc((void**)&G->h_pos, sizeof(int), cudaHostAllocDefault);

    for (int d = 0; d < n_dev; d++) {
        cudaSetDevice(G->devs[d]);
        cudaMalloc((void**)&G->cur[d], (size_t)G->max_batch * IK_D * 4);
        cudaMalloc((void**)&G->pre[d], (size_t)G->max_batch * IK_D * 4);
        cudaMalloc((void**)&G->bank_out[d], (size_t)G->max_batch * IK_D * 4);
        cudaMalloc((void**)&G->msg[d], (size_t)G->max_batch * 4 * IK_D * 4);
        for (int b = 0; b < 4; b++) {
            cudaMalloc((void**)&G->blk[d][b], (size_t)G->max_batch * IK_D * 4);
            cudaMalloc((void**)&G->blk_pre[d][b], (size_t)G->max_batch * IK_D * 4);
            cudaMalloc((void**)&G->bank[d][b], (size_t)G->max_batch * IK_D * 4);
        }
        cudaMalloc((void**)&G->in0[d], (size_t)G->max_batch * IK_D * 4);
        cudaMalloc((void**)&G->in1[d], (size_t)G->max_batch * IK_D * 4);
        cudaMalloc((void**)&G->in2[d], (size_t)G->max_batch * IK_D * 4);
        cudaMalloc((void**)&G->tmp3[d], (size_t)G->max_batch * 3 * IK_D * 4);
        cudaMalloc((void**)&G->inpsa[d], (size_t)G->max_batch * IK_D * 4);
        cudaMalloc((void**)&G->ffninp[d], (size_t)G->max_batch * IK_D * 4);
        cudaMalloc((void**)&G->q[d], (size_t)G->max_batch * IK_QDIM * 4);
        cudaMalloc((void**)&G->k[d], (size_t)G->max_batch * IK_GQADIM * 4);
        cudaMalloc((void**)&G->v[d], (size_t)G->max_batch * IK_GQADIM * 4);
        cudaMalloc((void**)&G->g[d], (size_t)G->max_batch * IK_QDIM * 4);
        cudaMalloc((void**)&G->r[d], (size_t)G->max_batch * IK_RDIM * 4);
        cudaMalloc((void**)&G->sinks[d], (size_t)G->max_batch * IK_NH * 4);
        cudaMalloc((void**)&G->kcp[d], (size_t)G->max_batch * 4 * IK_NKV * 4);
        cudaMalloc((void**)&G->vcp[d], (size_t)G->max_batch * 4 * IK_NKV * 4);
        cudaMalloc((void**)&G->attn[d], (size_t)G->max_batch * IK_QDIM * 4);
        cudaMalloc((void**)&G->o[d], (size_t)G->max_batch * IK_D * 4);
        cudaMalloc((void**)&G->ffnin[d], (size_t)G->max_batch * IK_D * 4);
        cudaMalloc((void**)&G->probs[d], (size_t)G->max_batch * IK_NE * 4);
        cudaMalloc((void**)&G->exps_out[d], (size_t)G->max_batch * IK_NU * IK_D * 4);
        cudaMalloc((void**)&G->moe_h[d], (size_t)G->max_batch * IK_NU * IK_FF * 4);
        cudaMalloc((void**)&G->ctrl_in[d], (size_t)G->max_batch * 2 * IK_D * 4);
        cudaMalloc((void**)&G->ctrl_g[d], (size_t)G->max_batch * IK_GRANK * 4);
        cudaMalloc((void**)&G->ctrl_gn[d], (size_t)G->max_batch * IK_D * 4);
        cudaMalloc((void**)&G->ctrl_fg[d], (size_t)G->max_batch * IK_D * 4);
        cudaMalloc((void**)&G->xq4[d], (size_t)G->max_batch * ((2 * IK_D) / 4) * 4);
        cudaMalloc((void**)&G->xq4_b[d], (size_t)G->max_batch * (IK_D / 4) * 4);
        cudaMalloc((void**)&G->xq4_c[d], (size_t)G->max_batch * (IK_D / 4) * 4);
        cudaMalloc((void**)&G->hq4[d], (size_t)G->max_batch * IK_NU * (IK_FF / 4) * 4);
        cudaMalloc((void**)&G->xd[d], (size_t)G->max_batch * ((2 * IK_D) / QK_Q8) * 4);
        cudaMalloc((void**)&G->xd_b[d], (size_t)G->max_batch * (IK_D / QK_Q8) * 4);
        cudaMalloc((void**)&G->xd_c[d], (size_t)G->max_batch * (IK_D / QK_Q8) * 4);
        cudaMalloc((void**)&G->hd[d], (size_t)G->max_batch * IK_NU * (IK_FF / QK_Q8) * 4);
        cudaMalloc((void**)&G->d_sel[d], (size_t)G->max_batch * IK_NU * sizeof(int));
        cudaMalloc((void**)&G->d_uniq_e[d], IK_NE * sizeof(int));
        cudaMalloc((void**)&G->d_u_off[d], (IK_NE + 1) * sizeof(int));
        cudaMalloc((void**)&G->d_tok_idx[d], (size_t)G->max_batch * IK_NU * sizeof(int));
        cudaMalloc((void**)&G->d_tok_slot[d], (size_t)G->max_batch * IK_NU * sizeof(int));
        cudaMalloc((void**)&G->d_uniq_n[d], sizeof(int));
        cudaMalloc((void**)&G->d_wsel[d], (size_t)G->max_batch * IK_NU * sizeof(float));
        cudaMalloc((void**)&G->d_has_cold[d], 1);
        cudaMalloc((void**)&G->d_gpu_mask[d], (size_t)G->max_batch * IK_NU);
        cudaMalloc((void**)&G->d_act_gu_sc[d], IK_NE * sizeof(void*));
        cudaMalloc((void**)&G->d_act_gu_qs[d], IK_NE * sizeof(void*));
        cudaMalloc((void**)&G->d_act_dn_sc[d], IK_NE * sizeof(void*));
        cudaMalloc((void**)&G->d_act_dn_qs[d], IK_NE * sizeof(void*));
        cudaMalloc((void**)&G->d_top2_blk[d], 128 * sizeof(IkTop2));
        cudaMalloc((void**)&G->d_top2_res[d], (size_t)G->max_batch * sizeof(IkTop2));
        cudaMalloc((void**)&G->d_pos[d], sizeof(int));
        cudaMemset(G->d_pos[d], 0, sizeof(int));
    }

    int n_cold_nv = 0, n_cold_k20 = 0;
    uint64_t h_exp_layout[IK_NL_PHYS * 4];
    memset(h_exp_layout, 0, sizeof(h_exp_layout));
    uint8_t* d_iq2_tmp = NULL;
    uint8_t* hc_bounce = NULL;
    uint64_t hc_disk_cur = 0;
    {
        const char* sc_env = getenv("KINDI_INKLING_SLOT_CACHE");
        const char* hc_env = getenv("KINDI_INKLING_HOST_RAM_MB");
        const char* ps_env = getenv("KINDI_INKLING_PREFILL_STAGE");
        int hc_cap_mb = (hc_env && *hc_env) ? atoi(hc_env) : 0;
        int sc_on = (mode == 1 && n_dev == 1) && ((sc_env && *sc_env && strcmp(sc_env, "0") != 0) || hc_cap_mb > 0);
        G->prefill_stage = (ps_env && *ps_env == '1') ? 1 : 0;
        if (sc_on) {
            int n_cold_ram = 0, n_cold_disk = 0;
            size_t ram_total = 0, max_exp = 0;
            for (int ip = 0; ip < IK_NL_PHYS; ip++) {
                size_t eb = layer_exp_layout(l_tys[ip * 42 + 25], l_tys[ip * 42 + 27], &h_exp_layout[ip * 4]);
                if (eb > max_exp) max_exp = eb;
                for (int e = 0; e < IK_NE; e++) {
                    uint8_t pv = exp_plan[ip * IK_NE + e];
                    if (pv == 1) {
                        n_cold_ram++;
                        ram_total += (eb + 15u) & ~(size_t)15u;
                    } else if (pv == 3) {
                        n_cold_disk++;
                    }
                }
            }
            int n_cold_all = n_cold_ram + n_cold_disk;
            if (n_cold_all > 0 && max_exp > 0) {
                int want = (sc_env && *sc_env && strcmp(sc_env, "1") != 0 && strcmp(sc_env, "0") != 0)
                    ? atoi(sc_env) : (n_dcache > 0 ? n_dcache : 128);
                if (want < 8) want = 8;
                if (want > n_cold_all) want = n_cold_all;
                G->use_slot_cache = 1;
                G->n_slot_cache = want;
                G->slot_stride = (uint64_t)((max_exp + 15u) & ~(size_t)15u);
                cudaSetDevice(G->devs[0]);
                if (cudaMalloc((void**)&G->d_slot_slab, (size_t)want * (size_t)G->slot_stride) != cudaSuccess) {
                    fprintf(stderr, "inkling2_gpu: slot cache slab OOM (%d slots = %.1f MiB)\n",
                            want, ((size_t)want * (size_t)G->slot_stride) / 1048576.0);
                    ik_gpu_free(G);
                    return NULL;
                }
                if (n_cold_disk > 0) {
                    IkHostCap* hc = (IkHostCap*)calloc(1, sizeof(IkHostCap));
                    if (!hc) { ik_gpu_free(G); return NULL; }
                    G->hc = hc;
                    hc->fd = -1;
                    hc->n_resident = n_cold_ram;
                    hc->n_disk = n_cold_disk;
                    memcpy(hc->exp_layout, h_exp_layout, sizeof(h_exp_layout));
                    const char* r_env = getenv("KINDI_INKLING_HOST_RING");
                    int n_ring = (r_env && *r_env) ? atoi(r_env) : 64;
                    if (n_ring < 16) n_ring = 16;
                    if (n_ring > n_cold_disk) n_ring = n_cold_disk;
                    hc->n_ring = n_ring;
                    const char* la_env = getenv("KINDI_INKLING_HOST_LOOKAHEAD");
                    hc->lookahead = (la_env && *la_env) ? atoi(la_env) : 3;
                    if (hc->lookahead < 0) hc->lookahead = 0;
                    const char* th_env = getenv("KINDI_INKLING_HOST_IO_THREADS");
                    hc->n_threads = (th_env && *th_env) ? atoi(th_env) : 8;
                    if (hc->n_threads < 1) hc->n_threads = 1;
                    if (hc->n_threads > IK_HC_MAX_THREADS) hc->n_threads = IK_HC_MAX_THREADS;

                    hc->ent_stride = hc_align_up(max_exp);
                    hc->ring_off = hc_align_up(IK_HC_ALIGN + ram_total);
                    hc->arena_bytes = hc->ring_off + (size_t)n_ring * hc->ent_stride;
                    if (cudaHostAlloc((void**)&hc->arena_h, hc->arena_bytes, cudaHostAllocMapped) != cudaSuccess) {
                        fprintf(stderr, "inkling2_gpu: hostcap arena OOM (%.1f MiB)\n", hc->arena_bytes / 1048576.0);
                        ik_gpu_free(G);
                        return NULL;
                    }
                    memset(hc->arena_h, 0, IK_HC_ALIGN);
                    cudaHostGetDevicePointer((void**)&hc->arena_d, hc->arena_h, 0);

                    /* Open unlinked backing file for O_DIRECT reads of disk-tier cold experts */
                    char dir_buf[1024], path_buf[1200];
                    const char* cdir = getenv("KINDI_INKLING_HOST_CACHE_DIR");
                    if (cdir && *cdir) {
                        snprintf(dir_buf, sizeof(dir_buf), "%s", cdir);
                    } else {
                        const char* sl = strrchr(gguf_path, '/');
                        if (sl && (size_t)(sl - gguf_path) < sizeof(dir_buf)) {
                            size_t dl = (size_t)(sl - gguf_path);
                            memcpy(dir_buf, gguf_path, dl);
                            dir_buf[dl] = '\0';
                        } else {
                            snprintf(dir_buf, sizeof(dir_buf), ".");
                        }
                    }
                    snprintf(path_buf, sizeof(path_buf), "%s/.kindi_hc_%d_%llu.bin",
                             dir_buf, (int)getpid(), (unsigned long long)time(NULL));
                    int flags = O_RDWR | O_CREAT | O_TRUNC;
#ifdef O_DIRECT
                    if (((uintptr_t)hc->arena_h & (IK_HC_ALIGN - 1u)) == 0) {
                        hc->fd = open(path_buf, flags | O_DIRECT, 0600);
                        if (hc->fd >= 0) hc->use_odirect = 1;
                    }
#endif
                    if (hc->fd < 0) {
                        hc->fd = open(path_buf, flags, 0600);
                        hc->use_odirect = 0;
                    }
                    if (hc->fd < 0) {
                        /* Fall back to ~/.cache/kindi if model directory is read-only */
                        const char* home = getenv("HOME");
                        snprintf(path_buf, sizeof(path_buf), "%s/.cache/kindi/.kindi_hc_%d_%llu.bin",
                                 home ? home : "/tmp", (int)getpid(), (unsigned long long)time(NULL));
#ifdef O_DIRECT
                        if (((uintptr_t)hc->arena_h & (IK_HC_ALIGN - 1u)) == 0) {
                            hc->fd = open(path_buf, flags | O_DIRECT, 0600);
                            if (hc->fd >= 0) hc->use_odirect = 1;
                        }
#endif
                        if (hc->fd < 0) {
                            hc->fd = open(path_buf, flags, 0600);
                            hc->use_odirect = 0;
                        }
                    }
                    if (hc->fd < 0) {
                        perror("inkling2_gpu: hostcap backing file open");
                        ik_gpu_free(G);
                        return NULL;
                    }
                    unlink(path_buf);

                    if (posix_memalign((void**)&hc_bounce, IK_HC_ALIGN, hc->ent_stride) != 0) {
                        ik_gpu_free(G);
                        return NULL;
                    }
                    memset(hc_bounce, 0, hc->ent_stride);

                    size_t ptr_sz = (size_t)IK_NL_PHYS * IK_NE * sizeof(void*);
                    int* sel_all = NULL;
                    if (cudaHostAlloc((void**)&hc->h_prist_gu_sc, ptr_sz, cudaHostAllocMapped) != cudaSuccess ||
                        cudaHostAlloc((void**)&hc->h_prist_gu_qs, ptr_sz, cudaHostAllocMapped) != cudaSuccess ||
                        cudaHostAlloc((void**)&hc->h_prist_dn_sc, ptr_sz, cudaHostAllocMapped) != cudaSuccess ||
                        cudaHostAlloc((void**)&hc->h_prist_dn_qs, ptr_sz, cudaHostAllocMapped) != cudaSuccess ||
                        cudaHostAlloc((void**)&sel_all, (size_t)IK_NL_VIRT * IK_NE * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
                        cudaHostAlloc((void**)&hc->nu_buf, IK_NL_VIRT * sizeof(int), cudaHostAllocDefault) != cudaSuccess) {
                        free(hc_bounce);
                        ik_gpu_free(G);
                        return NULL;
                    }
                    cudaHostGetDevicePointer((void**)&G->d_prist_gu_sc, (void*)hc->h_prist_gu_sc, 0);
                    cudaHostGetDevicePointer((void**)&G->d_prist_gu_qs, (void*)hc->h_prist_gu_qs, 0);
                    cudaHostGetDevicePointer((void**)&G->d_prist_dn_sc, (void*)hc->h_prist_dn_sc, 0);
                    cudaHostGetDevicePointer((void**)&G->d_prist_dn_qs, (void*)hc->h_prist_dn_qs, 0);
                    for (int il = 0; il < IK_NL_VIRT; il++) {
                        hc->sel_buf[il] = sel_all + (size_t)il * IK_NE;
                        hc->visit_ctx[il].G = G;
                        hc->visit_ctx[il].il = il;
                        hc->visit_ctx[il].ip = lphys(il);
                    }
                    hc->ring_key = (int*)malloc((size_t)n_ring * sizeof(int));
                    hc->ring_lu = (uint64_t*)calloc((size_t)n_ring, sizeof(uint64_t));
                    hc->ring_busy = (int*)calloc((size_t)n_ring, sizeof(int));
                    for (int r = 0; r < n_ring; r++) hc->ring_key[r] = -1;
                    for (int k = 0; k < IK_NL_PHYS * IK_NE; k++) hc->key_ring[k] = -1;
                    pthread_mutex_init(&hc->mu, NULL);
                    pthread_cond_init(&hc->cv_work, NULL);
                    pthread_cond_init(&hc->cv_done, NULL);
                    for (int i = 0; i < hc->n_threads; i++) {
                        if (pthread_create(&hc->threads[i], NULL, hc_worker_main, hc) == 0)
                            hc->threads_started++;
                    }
                } else {
                    if (cudaHostAlloc(&G->h_cold_mapped_slab, ram_total, cudaHostAllocMapped) != cudaSuccess) {
                        fprintf(stderr, "inkling2_gpu: cold mapped slab OOM (%.1f MiB)\n", ram_total / 1048576.0);
                        ik_gpu_free(G);
                        return NULL;
                    }
                    if (cudaMalloc((void**)&G->d_prist_gu_sc, (size_t)IK_NL_PHYS * IK_NE * sizeof(void*)) != cudaSuccess ||
                        cudaMalloc((void**)&G->d_prist_gu_qs, (size_t)IK_NL_PHYS * IK_NE * sizeof(void*)) != cudaSuccess ||
                        cudaMalloc((void**)&G->d_prist_dn_sc, (size_t)IK_NL_PHYS * IK_NE * sizeof(void*)) != cudaSuccess ||
                        cudaMalloc((void**)&G->d_prist_dn_qs, (size_t)IK_NL_PHYS * IK_NE * sizeof(void*)) != cudaSuccess) {
                        ik_gpu_free(G);
                        return NULL;
                    }
                }
                if (cudaMalloc((void**)&G->d_slot_key, (size_t)want * sizeof(int)) != cudaSuccess ||
                    cudaMalloc((void**)&G->d_slot_lu, (size_t)want * sizeof(uint64_t)) != cudaSuccess ||
                    cudaMalloc((void**)&G->d_slot_clock, sizeof(uint64_t)) != cudaSuccess ||
                    cudaMalloc((void**)&G->d_slot_stats, 2 * sizeof(uint64_t)) != cudaSuccess ||
                    cudaMalloc((void**)&G->d_slot_jobs, IK_SLOT_MAX_JOBS * sizeof(IkSlotCopyJob)) != cudaSuccess ||
                    cudaMalloc((void**)&G->d_slot_njobs, sizeof(int)) != cudaSuccess ||
                    cudaMalloc((void**)&G->d_all_live_gu_sc, IK_NL_PHYS * sizeof(void*)) != cudaSuccess ||
                    cudaMalloc((void**)&G->d_all_live_gu_qs, IK_NL_PHYS * sizeof(void*)) != cudaSuccess ||
                    cudaMalloc((void**)&G->d_all_live_dn_sc, IK_NL_PHYS * sizeof(void*)) != cudaSuccess ||
                    cudaMalloc((void**)&G->d_all_live_dn_qs, IK_NL_PHYS * sizeof(void*)) != cudaSuccess ||
                    cudaMalloc((void**)&G->d_static_mask, (size_t)IK_NL_PHYS * IK_NE) != cudaSuccess ||
                    cudaMalloc((void**)&G->d_exp_layout, sizeof(h_exp_layout)) != cudaSuccess ||
                    cudaMalloc((void**)&d_iq2_tmp, (size_t)G->slot_stride) != cudaSuccess) {
                    free(hc_bounce);
                    ik_gpu_free(G);
                    return NULL;
                }
                cudaMemset(G->d_slot_key, 0xFF, (size_t)want * sizeof(int));   /* -1 */
                cudaMemset(G->d_slot_lu, 0, (size_t)want * sizeof(uint64_t));
                cudaMemset(G->d_slot_clock, 0, sizeof(uint64_t));
                ik_gpu_slot_stats_reset(G);
                cudaMemcpy(G->d_exp_layout, h_exp_layout, sizeof(h_exp_layout), cudaMemcpyHostToDevice);
            }
        }
    }
    if (n_dcache > 0 && !G->use_slot_cache) {
        /* the cache slots serve NVFP4 experts only (dcache_resolve_experts); a file without them (UD-Q4_K_M: Q5_K)
           still needs use_dcache for its cold-expert layout, but no slots (12-13: 557 MiB unused on a 12 GB card) */
        int any_nv = 0;
        for (int ip = 0; ip < IK_NL_PHYS; ip++) any_nv |= (l_tys[ip * 42 + 25] == TY_NVFP4);
        if (!any_nv) n_dcache = 0;
        for (int ip = 0; ip < IK_NL_PHYS; ip++) {
            int is_nv = (l_tys[ip * 42 + 25] == TY_NVFP4);
            for (int e = 0; e < IK_NE; e++) {
                if (exp_plan[ip * IK_NE + e] == 1) {
                    if (is_nv) n_cold_nv++;
                    else n_cold_k20++;
                }
            }
        }
        G->use_dcache = 1;
        G->n_dcache = n_dcache;
        G->dcache = (DcacheSlot*)calloc(n_dcache > 0 ? n_dcache : 1, sizeof(DcacheSlot));
        size_t gu_sc_sz = (size_t)(IK_FF2 / 16) * (IK_D / QK_NV) * 64;
        size_t gu_qs_sz = (size_t)(IK_FF2 / 16) * (IK_D / QK_NV) * 512;
        size_t dn_sc_sz = (size_t)(IK_D / 16) * (IK_FF / QK_NV) * 64;
        size_t dn_qs_sz = (size_t)(IK_D / 16) * (IK_FF / QK_NV) * 512;
        size_t exp_slot_bytes = gu_sc_sz + gu_qs_sz + dn_sc_sz + dn_qs_sz;
        cudaSetDevice(G->devs[0]);
        if (n_dcache > 0 && cudaMalloc((void**)&G->d_dcache_slab, (size_t)n_dcache * exp_slot_bytes) != cudaSuccess) {
            fprintf(stderr, "inkling2_gpu: dcache slab OOM (%d slots = %.1f MiB)\n",
                    n_dcache, ((size_t)n_dcache * exp_slot_bytes) / 1048576.0);
            ik_gpu_free(G);
            return NULL;
        }
        for (int c = 0; c < n_dcache; c++) {
            uint8_t* sp = G->d_dcache_slab + (size_t)c * exp_slot_bytes;
            G->dcache[c].cur_ip = -1; G->dcache[c].cur_e = -1;
            G->dcache[c].gu_sc = sp;
            G->dcache[c].gu_qs = sp + gu_sc_sz;
            G->dcache[c].dn_sc = sp + gu_sc_sz + gu_qs_sz;
            G->dcache[c].dn_qs = sp + gu_sc_sz + gu_qs_sz + dn_sc_sz;
        }
        if (n_cold_nv > 0) {
            cudaHostAlloc(&G->h_cold_mapped_slab, (size_t)n_cold_nv * exp_slot_bytes, cudaHostAllocMapped);
        }
        if (n_cold_k20 > 0) {
            size_t k20_gu_b = (size_t)IK_FF2 * (IK_D / QK_K) * BQ5K;
            size_t k20_sc_b = (size_t)(IK_D / 16) * (IK_FF / QK_Q8) * 16 * 2;
            size_t k20_qs_b = (size_t)(IK_D / 16) * (IK_FF / QK_Q8) * 512;
            cudaHostAlloc(&G->h_cold_k20_slab, (size_t)n_cold_k20 * (k20_gu_b + k20_sc_b + k20_qs_b), cudaHostAllocMapped);
        }
    }

    size_t slab_cur = 0, k20_cur = 0;
    size_t k20_gu_b = (size_t)IK_FF2 * (IK_D / QK_K) * BQ5K;
    size_t k20_sc_b = (size_t)(IK_D / 16) * (IK_FF / QK_Q8) * 16 * 2;
    size_t k20_qs_b = (size_t)(IK_D / 16) * (IK_FF / QK_Q8) * 512;

    if (g_expert_parallel && mode != 0 && n_dev == 2 && G->cc[0] == 35 && G->cc[1] == 35 && !G->use_dcache) {
        for (int ip = 0; ip < IK_NL_PHYS; ++ip) {
            int gu = l_tys[ip * 42 + 25], dn = l_tys[ip * 42 + 27];
            if (!((gu == TY_NVFP4 && dn == TY_NVFP4) ||
                  (g_expert_q5 && gu == TY_Q5K && dn == TY_Q8))) continue;
            int resident = 0;
            for (int e = 0; e < IK_NE; ++e) resident += exp_plan[ip * IK_NE + e] == 2;
            if (resident != IK_NE) continue;
            G->L[ip].expert_peer = calloc(1, sizeof(GpuPhysLayer));
            if (!G->L[ip].expert_peer) {
                ik_gpu_free(G);
                return NULL;
            }
        }
    }

    if (g_expert_exact && g_expert_parallel && n_dev == 2 && G->cc[0] == 35 && G->cc[1] == 35) {
        size_t map_bytes = (size_t)G->max_batch * IK_NU * sizeof(int);
        size_t output_bytes = (size_t)G->max_batch * IK_NU * IK_D * sizeof(float);
        if (cudaHostAlloc((void**)&G->h_cross_expert_map, map_bytes, cudaHostAllocDefault) != cudaSuccess) {
            ik_gpu_free(G);
            return NULL;
        }
        for (int d = 0; d < n_dev; ++d) {
            if (cudaSetDevice(G->devs[d]) != cudaSuccess ||
                cudaMalloc((void**)&G->cross_expert[d], output_bytes) != cudaSuccess ||
                cudaMalloc((void**)&G->cross_expert_map[d], map_bytes) != cudaSuccess) {
                ik_gpu_free(G);
                return NULL;
            }
        }
    }

    size_t stat_bytes[IK_MAX_DEV] = {0};
    for (int ip = 0; ip < IK_NL_PHYS; ip++) {
        size_t gsc, gqs, dsc, dqs;
        mat_slab_bytes(IK_FF2, IK_D, l_tys[ip * 42 + 25], &gsc, &gqs);
        mat_slab_bytes(IK_D, IK_FF, l_tys[ip * 42 + 27], &dsc, &dqs);
        size_t per_e = gsc + gqs + dsc + dqs;
        if (per_e > 0) {
            int d = G->layer_dev[ip];
            for (int e = 0; e < IK_NE; e++) {
                if (exp_plan[ip * IK_NE + e] == 2) {
                    int ed = G->L[ip].expert_peer ? (d ^ (e & 1)) : d;
                    stat_bytes[ed] += per_e;
                }
            }
        }
    }
    size_t stat_off[IK_MAX_DEV] = {0};
    for (int d = 0; d < n_dev; d++) {
        if (stat_bytes[d] > 0) {
            cudaSetDevice(G->devs[d]);
            cudaError_t se = cudaMalloc((void**)&G->d_static_slab[d], stat_bytes[d]);
            if (se != cudaSuccess) {
                size_t f_b = 0, t_b = 0;
                cudaMemGetInfo(&f_b, &t_b);
                fprintf(stderr, "inkling2_gpu: static slab OOM on dev %d (need %.1f MiB, free %.1f / %.1f MiB): %s\n",
                        G->devs[d], stat_bytes[d] / 1048576.0,
                        f_b / 1048576.0, t_b / 1048576.0, cudaGetErrorString(se));
                ik_gpu_free(G);
                return NULL;
            }
        }
    }

    for (int ip = 0; ip < IK_NL_PHYS; ip++) {
        GpuPhysLayer* gl = &G->L[ip];
        int d = G->layer_dev[ip];
        cudaSetDevice(G->devs[d]);
        cudaStream_t st = G->stream[d];
        const uint64_t* lo = l_offs + ip * 42;
        const int* lt = l_tys + ip * 42;

        if (mode == 0) {
            if (ip >= IK_CORE_START && ip < IK_CORE_END) {
                if (split_q < IK_QDIM)   upload_dense_slice(G, d, base + lo[0], lt[0], split_q, IK_QDIM - split_q, IK_D, &gl->wq);
                if (split_k < IK_GQADIM) upload_dense_slice(G, d, base + lo[1], lt[1], split_k, IK_GQADIM - split_k, IK_D, &gl->wk);
                if (split_v < IK_GQADIM) upload_dense_slice(G, d, base + lo[2], lt[2], split_v, IK_GQADIM - split_v, IK_D, &gl->wv);
                if (split_o < IK_D)      upload_dense_slice(G, d, base + lo[3], lt[3], split_o, IK_D - split_o, IK_QDIM, &gl->wo);
                if (split_g < IK_QDIM)   upload_dense_slice(G, d, base + lo[4], lt[4], split_g, IK_QDIM - split_g, IK_D, &gl->wgate);
            }
        } else {
            upload_dense_slice(G, d, base + lo[0], lt[0], 0, IK_QDIM,   IK_D,    &gl->wq);
            upload_dense_slice(G, d, base + lo[1], lt[1], 0, IK_GQADIM, IK_D,    &gl->wk);
            upload_dense_slice(G, d, base + lo[2], lt[2], 0, IK_GQADIM, IK_D,    &gl->wv);
            upload_dense_slice(G, d, base + lo[3], lt[3], 0, IK_D,      IK_QDIM, &gl->wo);
            upload_dense_slice(G, d, base + lo[4], lt[4], 0, IK_QDIM,   IK_D,    &gl->wgate);
            upload_dense_slice(G, d, base + lo[5], lt[5], 0, IK_RDIM,   IK_D,    &gl->wrel);

            upload_raw_bf16(G->devs[d], st, base + lo[6], IK_D * IK_NH, &gl->sink_proj);
            upload_f32_or_bf16(G->devs[d], st, base + lo[7], lt[7], IK_HD * IK_NH, &gl->q_clip);
            upload_f32_or_bf16(G->devs[d], st, base + lo[8], lt[8], IK_NREL * IK_RELEXT, &gl->rel_bias);
            if (gl->rel_bias) {   /* one more row of zeros (distance >= 1,024: no bias) for the tiled prompt attention */
                float* rb = NULL;
                cudaSetDevice(G->devs[d]);
                cudaStreamSynchronize(st);
                if (cudaMalloc((void**)&rb, (size_t)IK_NREL * (IK_RELEXT + 1) * sizeof(float)) == cudaSuccess) {
                    cudaMemcpy(rb, gl->rel_bias, (size_t)IK_NREL * IK_RELEXT * sizeof(float), cudaMemcpyDeviceToDevice);
                    cudaMemset(rb + (size_t)IK_NREL * IK_RELEXT, 0, IK_NREL * sizeof(float));
                    cudaFree(gl->rel_bias);
                    gl->rel_bias = rb;
                }
            }
            upload_f32_or_bf16(G->devs[d], st, base + lo[9], lt[9], IK_NREL * IK_NH, &gl->rel_clip);
            upload_f32_or_bf16(G->devs[d], st, base + lo[10], lt[10], 4 * IK_GQADIM, &gl->k_conv);
            upload_f32_or_bf16(G->devs[d], st, base + lo[11], lt[11], 4 * IK_GQADIM, &gl->v_conv);
            upload_f32_or_bf16(G->devs[d], st, base + lo[12], lt[12], 4 * IK_D, &gl->attn_post_conv);
            upload_f32_or_bf16(G->devs[d], st, base + lo[13], lt[13], 4 * IK_D, &gl->ffn_post_conv);
            upload_f32_or_bf16(G->devs[d], st, lt[14] >= 0 ? base + lo[14] : NULL, lt[14], IK_D, &gl->attn_norm);
            upload_f32_or_bf16(G->devs[d], st, lt[15] >= 0 ? base + lo[15] : NULL, lt[15], IK_D, &gl->q_inp_norm);
            upload_f32_or_bf16(G->devs[d], st, lt[16] >= 0 ? base + lo[16] : NULL, lt[16], IK_D, &gl->k_inp_norm);
            upload_f32_or_bf16(G->devs[d], st, lt[17] >= 0 ? base + lo[17] : NULL, lt[17], IK_D, &gl->v_inp_norm);
            if (lt[18] >= 0) upload_raw_bf16(G->devs[d], st, base + lo[18], IK_D * 4 * IK_NKV, &gl->k_conv_proj);
            if (lt[19] >= 0) upload_raw_bf16(G->devs[d], st, base + lo[19], IK_D * 4 * IK_NKV, &gl->v_conv_proj);
            int rq_n = ((ip % IK_BLOCK_SZ) != 5) ? IK_D : 3 * IK_D;
            upload_f32_or_bf16(G->devs[d], st, lt[20] >= 0 ? base + lo[20] : NULL, lt[20], rq_n, &gl->attn_res_q);
            upload_f32_or_bf16(G->devs[d], st, lt[21] >= 0 ? base + lo[21] : NULL, lt[21], IK_D, &gl->ffn_res_q);
            upload_f32_or_bf16(G->devs[d], st, base + lo[22], lt[22], IK_D, &gl->ffn_norm);
            upload_f32_or_bf16(G->devs[d], st, base + lo[23], lt[23], IK_NE * IK_D, &gl->ffn_gate_inp);
            upload_f32_or_bf16(G->devs[d], st, base + lo[24], lt[24], IK_NE, &gl->exp_bias);
            if (ip >= IK_CORE_START && ip < IK_CORE_END) {
                upload_f32_or_bf16(G->devs[d], st, base + lo[29], lt[29], 4 * IK_D, &gl->loop_msg_q);
                int di[4] = {30, 33, 36, 39}, gi[4] = {31, 34, 37, 40}, fi[4] = {32, 35, 38, 41};
                gl->loop_is_q8 = (lt[di[0]] == TY_Q8);
                for (int c = 0; c < 4; c++) {
                    if (lt[di[c]] == TY_Q8) {
                        upload_dense_slice(G, d, base + lo[di[c]], TY_Q8, 0, IK_GRANK, 2 * IK_D, &gl->loop_down_q8[c]);
                        upload_dense_slice(G, d, base + lo[gi[c]], TY_Q8, 0, IK_D, IK_GRANK, &gl->loop_gain_q8[c]);
                        upload_dense_slice(G, d, base + lo[fi[c]], TY_Q8, 0, IK_D, IK_GRANK, &gl->loop_forget_q8[c]);
                    } else {
                        upload_f32_or_bf16(G->devs[d], st, base + lo[di[c]], lt[di[c]], (size_t)IK_GRANK * 2 * IK_D, &gl->loop_down[c]);
                        upload_f32_or_bf16(G->devs[d], st, base + lo[gi[c]], lt[gi[c]], (size_t)IK_D * IK_GRANK, &gl->loop_gain[c]);
                        upload_f32_or_bf16(G->devs[d], st, base + lo[fi[c]], lt[fi[c]], (size_t)IK_D * IK_GRANK, &gl->loop_forget[c]);
                    }
                }
            }
        }

        gl->exp_gu_type = lt[25]; gl->exp_dn_type = lt[27];
        gl->has_exp_scale = (gl->exp_gu_type == TY_NVFP4 && lt[26] >= 0);
        if (gl->has_exp_scale) {
            upload_f32_or_bf16(G->devs[d], st, base + lo[26], TY_F32, IK_NE, &gl->d_exp_gu_scale);
            upload_f32_or_bf16(G->devs[d], st, base + lo[28], TY_F32, IK_NE, &gl->d_exp_dn_scale);
        }

        if (gl->expert_peer) {
            GpuPhysLayer* peer = gl->expert_peer;
            int ed = d ^ 1;
            peer->exp_gu_type = gl->exp_gu_type;
            peer->exp_dn_type = gl->exp_dn_type;
            peer->has_exp_scale = gl->has_exp_scale;
            if (peer->has_exp_scale &&
                (upload_f32_or_bf16(G->devs[ed], G->stream[ed], base + lo[26], TY_F32, IK_NE, &peer->d_exp_gu_scale) != 0 ||
                 upload_f32_or_bf16(G->devs[ed], G->stream[ed], base + lo[28], TY_F32, IK_NE, &peer->d_exp_dn_scale) != 0)) {
                ik_gpu_free(G);
                return NULL;
            }
            cudaSetDevice(G->devs[d]);
        }

        size_t gu_sc_sz, gu_qs_sz, dn_sc_sz, dn_qs_sz;
        mat_slab_bytes(IK_FF2, IK_D, gl->exp_gu_type, &gu_sc_sz, &gu_qs_sz);
        mat_slab_bytes(IK_D, IK_FF, gl->exp_dn_type, &dn_sc_sz, &dn_qs_sz);
        size_t gu_eb = raw_exp_bytes(IK_FF2, IK_D, gl->exp_gu_type);
        size_t dn_eb = raw_exp_bytes(IK_D, IK_FF, gl->exp_dn_type);
        const uint8_t* gu_raw0 = base + lo[25];
        const uint8_t* dn_raw0 = base + lo[27];

        for (int e = 0; e < IK_NE; e++) {
            uint8_t plan_v = exp_plan[ip * IK_NE + e];
            if (plan_v == 2) {
                int ed = gl->expert_peer ? (d ^ (e & 1)) : d;
                GpuPhysLayer* shard = ed == d ? gl : gl->expert_peer;
                shard->on_dev[e] = 1;
                shard->n_resident_experts++;
                if (gu_sc_sz > 0) {
                    if (G->d_static_slab[ed]) {
                        uint8_t* sp = G->d_static_slab[ed] + stat_off[ed];
                        stat_off[ed] += gu_sc_sz + gu_qs_sz + dn_sc_sz + dn_qs_sz;
                        shard->d_exp_gu_sc[e] = sp;
                        shard->d_exp_gu_qs[e] = sp + gu_sc_sz;
                        shard->d_exp_dn_sc[e] = sp + gu_sc_sz + gu_qs_sz;
                        shard->d_exp_dn_qs[e] = sp + gu_sc_sz + gu_qs_sz + dn_sc_sz;
                    }
                    if (gl->exp_gu_type == TY_NVFP4) {
                        if (upload_nvfp4_g16(G, ed, gu_raw0 + (size_t)e * gu_eb, IK_FF2, IK_D,
                                             (uint8_t**)&shard->d_exp_gu_sc[e], (uint8_t**)&shard->d_exp_gu_qs[e]) != 0) {
                            ik_gpu_free(G);
                            return NULL;
                        }
                    }
                    else
                        upload_iq2_g16(G, ed, gu_raw0 + (size_t)e * gu_eb, gl->exp_gu_type, IK_FF2, IK_D, (uint8_t**)&shard->d_exp_gu_sc[e], (uint8_t**)&shard->d_exp_gu_qs[e]);
                    if (gl->exp_dn_type == TY_NVFP4) {
                        if (upload_nvfp4_g16(G, ed, dn_raw0 + (size_t)e * dn_eb, IK_D, IK_FF,
                                             (uint8_t**)&shard->d_exp_dn_sc[e], (uint8_t**)&shard->d_exp_dn_qs[e]) != 0) {
                            ik_gpu_free(G);
                            return NULL;
                        }
                    }
                    else
                        upload_iq2_g16(G, ed, dn_raw0 + (size_t)e * dn_eb, gl->exp_dn_type, IK_D, IK_FF, (uint8_t**)&shard->d_exp_dn_sc[e], (uint8_t**)&shard->d_exp_dn_qs[e]);
                } else if (gl->exp_gu_type == TY_Q8) {
                    GpuQ8Mat tg;                     /* Q8_0 gate/up: the dense g16 layout (k_q8g16_moe_gu) */
                    upload_dense_slice(G, d, gu_raw0 + (size_t)e * gu_eb, TY_Q8, 0, IK_FF2, IK_D, &tg);
                    gl->d_exp_gu_sc[e] = (const uint8_t*)tg.sc;
                    gl->d_exp_gu_qs[e] = (const uint8_t*)tg.qs;
                    GpuQ8Mat tmpq;
                    upload_dense_slice(G, d, dn_raw0 + (size_t)e * dn_eb, gl->exp_dn_type, 0, IK_D, IK_FF, &tmpq);
                    gl->d_exp_dn_sc[e] = (const uint8_t*)tmpq.sc;
                    gl->d_exp_dn_qs[e] = (const uint8_t*)tmpq.qs;
                } else {
                    if (cudaSetDevice(G->devs[ed]) != cudaSuccess ||
                        cudaMalloc((void**)&shard->d_exp_gu_sc[e], gu_eb) != cudaSuccess ||
                        cudaMemcpy((void*)shard->d_exp_gu_sc[e], gu_raw0 + (size_t)e * gu_eb,
                                   gu_eb, cudaMemcpyHostToDevice) != cudaSuccess) {
                        ik_gpu_free(G);
                        return NULL;
                    }
                    GpuQ8Mat tmpq = {0};
                    int status = upload_dense_slice(G, ed, dn_raw0 + (size_t)e * dn_eb, gl->exp_dn_type,
                                                    0, IK_D, IK_FF, &tmpq);
                    shard->d_exp_dn_sc[e] = (const uint8_t*)tmpq.sc;
                    shard->d_exp_dn_qs[e] = (const uint8_t*)tmpq.qs;
                    if (status != 0) {
                        ik_gpu_free(G);
                        return NULL;
                    }
                }
            } else if ((plan_v == 1 || plan_v == 3) && G->use_slot_cache) {
                uint64_t gs = h_exp_layout[ip * 4 + 0];
                uint64_t gq = h_exp_layout[ip * 4 + 1];
                uint64_t ds = h_exp_layout[ip * 4 + 2];
                uint64_t dq = h_exp_layout[ip * 4 + 3];
                size_t raw_e = (size_t)(gs + gq + ds + dq);
                size_t total_e = (raw_e + 15u) & ~(size_t)15u;
                uint8_t* p = NULL;
                if (plan_v == 3 && G->hc) {
                    p = hc_bounce;
                } else if (G->hc) {
                    p = G->hc->arena_h + IK_HC_ALIGN + slab_cur;
                    slab_cur += total_e;
                } else {
                    p = (uint8_t*)G->h_cold_mapped_slab + slab_cur;
                    slab_cur += total_e;
                }
                uint8_t* h_gs = p;
                uint8_t* h_gq = gq ? (p + gs) : NULL;
                uint8_t* h_ds = p + gs + gq;
                uint8_t* h_dq = dq ? (p + gs + gq + ds) : NULL;
                if (gl->exp_gu_type == TY_NVFP4) {
                    dcache_prepare_cold_nvfp4(G, d, gu_raw0 + (size_t)e * gu_eb, IK_FF2, IK_D, h_gs, h_gq);
                    dcache_prepare_cold_nvfp4(G, d, dn_raw0 + (size_t)e * dn_eb, IK_D, IK_FF, h_ds, h_dq);
                } else if (gl->exp_gu_type == TY_IQ2XXS_128 || gl->exp_gu_type == TY_IQ2XS_128) {
                    uint8_t* tg_sc = d_iq2_tmp;
                    uint8_t* tg_qs = d_iq2_tmp + gs;
                    uint8_t* td_sc = d_iq2_tmp + gs + gq;
                    uint8_t* td_qs = d_iq2_tmp + gs + gq + ds;
                    if (upload_iq2_g16(G, d, gu_raw0 + (size_t)e * gu_eb, gl->exp_gu_type, IK_FF2, IK_D, &tg_sc, &tg_qs) != 0 ||
                        upload_iq2_g16(G, d, dn_raw0 + (size_t)e * dn_eb, gl->exp_dn_type, IK_D, IK_FF, &td_sc, &td_qs) != 0 ||
                        cudaMemcpy(p, d_iq2_tmp, raw_e, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        cudaFree(d_iq2_tmp);
                        free(hc_bounce);
                        ik_gpu_free(G);
                        return NULL;
                    }
                } else if (gl->exp_gu_type == TY_Q8) {
                    dcache_prepare_cold_q8g16(gu_raw0 + (size_t)e * gu_eb, IK_FF2, IK_D, (uint16_t*)h_gs, (int8_t*)h_gq);
                    dcache_prepare_cold_q8g16(dn_raw0 + (size_t)e * dn_eb, IK_D, IK_FF, (uint16_t*)h_ds, (int8_t*)h_dq);
                } else {
                    memcpy(h_gs, gu_raw0 + (size_t)e * gu_eb, (size_t)gs);
                    dcache_prepare_cold_q8g16(dn_raw0 + (size_t)e * dn_eb, IK_D, IK_FF, (uint16_t*)h_ds, (int8_t*)h_dq);
                }
                if (plan_v == 3 && G->hc) {
                    size_t wlen = hc_align_up(raw_e);
                    if (wlen > raw_e) memset(p + raw_e, 0, wlen - raw_e);
                    size_t wd = 0;
                    while (wd < wlen) {
                        ssize_t r = pwrite(G->hc->fd, p + wd, wlen - wd, (off_t)(hc_disk_cur + wd));
                        if (r <= 0) {
                            perror("inkling2_gpu: hostcap pwrite");
                            cudaFree(d_iq2_tmp);
                            free(hc_bounce);
                            ik_gpu_free(G);
                            return NULL;
                        }
                        wd += (size_t)r;
                    }
                    int key = ip * IK_NE + e;
                    G->hc->is_disk[key] = 1;
                    G->hc->file_off[key] = hc_disk_cur;
                    G->hc->read_bytes[key] = wlen;
                    hc_disk_cur += wlen;
                    /* Non-NULL sentinel pointing to zero page so k_bucket_moe_p marks it GPU-accessible */
                    gl->d_exp_gu_sc[e] = G->hc->arena_d;
                    gl->d_exp_gu_qs[e] = gq ? G->hc->arena_d : NULL;
                    gl->d_exp_dn_sc[e] = G->hc->arena_d;
                    gl->d_exp_dn_qs[e] = dq ? G->hc->arena_d : NULL;
                } else {
                    cudaHostGetDevicePointer((void**)&gl->d_exp_gu_sc[e], h_gs, 0);
                    if (h_gq) cudaHostGetDevicePointer((void**)&gl->d_exp_gu_qs[e], h_gq, 0);
                    cudaHostGetDevicePointer((void**)&gl->d_exp_dn_sc[e], h_ds, 0);
                    if (h_dq) cudaHostGetDevicePointer((void**)&gl->d_exp_dn_qs[e], h_dq, 0);
                }
            } else if (plan_v == 1 && G->use_dcache && gl->exp_gu_type == TY_NVFP4) {
                uint8_t* p = (uint8_t*)G->h_cold_mapped_slab + slab_cur;
                slab_cur += gu_sc_sz + gu_qs_sz + dn_sc_sz + dn_qs_sz;
                uint8_t *hs = p, *hq = p + gu_sc_sz, *ds = hq + gu_qs_sz, *dq = ds + dn_sc_sz;
                dcache_prepare_cold_nvfp4(G, d, gu_raw0 + (size_t)e * gu_eb, IK_FF2, IK_D, hs, hq);
                dcache_prepare_cold_nvfp4(G, d, dn_raw0 + (size_t)e * dn_eb, IK_D, IK_FF, ds, dq);
                G->cold_h_gu_sc[ip][e] = hs; G->cold_h_gu_qs[ip][e] = hq;
                G->cold_h_dn_sc[ip][e] = ds; G->cold_h_dn_qs[ip][e] = dq;
                cudaHostGetDevicePointer((void**)&G->cold_d_gu_sc[ip][e], hs, 0);
                cudaHostGetDevicePointer((void**)&G->cold_d_gu_qs[ip][e], hq, 0);
                cudaHostGetDevicePointer((void**)&G->cold_d_dn_sc[ip][e], ds, 0);
                cudaHostGetDevicePointer((void**)&G->cold_d_dn_qs[ip][e], dq, 0);
            } else if (plan_v == 1 && G->use_dcache && gl->exp_gu_type != TY_NVFP4) {
                uint8_t* p = (uint8_t*)G->h_cold_k20_slab + k20_cur;
                k20_cur += k20_gu_b + k20_sc_b + k20_qs_b;
                uint8_t* hg = p;
                uint16_t* hds = (uint16_t*)(p + k20_gu_b);
                int8_t* hdq = (int8_t*)(p + k20_gu_b + k20_sc_b);
                memcpy(hg, gu_raw0 + (size_t)e * gu_eb, k20_gu_b);
                dcache_prepare_cold_q8g16(dn_raw0 + (size_t)e * dn_eb, IK_D, IK_FF, hds, hdq);
                cudaHostGetDevicePointer((void**)&gl->d_exp_gu_sc[e], hg, 0);
                cudaHostGetDevicePointer((void**)&gl->d_exp_dn_sc[e], hds, 0);
                cudaHostGetDevicePointer((void**)&gl->d_exp_dn_qs[e], hdq, 0);
            }
        }
        cudaSetDevice(G->devs[d]);
        if (upload_expert_table(gl) != 0) {
            ik_gpu_free(G);
            return NULL;
        }
        if (gl->expert_peer) {
            cudaSetDevice(G->devs[d ^ 1]);
            if (upload_expert_table(gl->expert_peer) != 0) {
                ik_gpu_free(G);
                return NULL;
            }
            cudaSetDevice(G->devs[d]);
        }
        if ((ip & 1) == 1) madvise(G->mmap_ptr, G->mmap_sz, MADV_DONTNEED);
    }

    if (d_iq2_tmp) { cudaSetDevice(G->devs[0]); cudaFree(d_iq2_tmp); d_iq2_tmp = NULL; }
    if (hc_bounce) { free(hc_bounce); hc_bounce = NULL; }
    if (G->hc && !G->hc->use_odirect) {
        posix_fadvise(G->hc->fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    if (G->use_slot_cache) {
        const uint8_t** h_live_gs[IK_NL_PHYS];
        const uint8_t** h_live_gq[IK_NL_PHYS];
        const uint8_t** h_live_ds[IK_NL_PHYS];
        const uint8_t** h_live_dq[IK_NL_PHYS];
        const uint8_t* h_prist_gs[IK_NL_PHYS * IK_NE];
        const uint8_t* h_prist_gq[IK_NL_PHYS * IK_NE];
        const uint8_t* h_prist_ds[IK_NL_PHYS * IK_NE];
        const uint8_t* h_prist_dq[IK_NL_PHYS * IK_NE];
        uint8_t h_stat[IK_NL_PHYS * IK_NE];
        for (int ip = 0; ip < IK_NL_PHYS; ip++) {
            GpuPhysLayer* gl = &G->L[ip];
            h_live_gs[ip] = gl->d_ptrs_gu_sc;
            h_live_gq[ip] = gl->d_ptrs_gu_qs;
            h_live_ds[ip] = gl->d_ptrs_dn_sc;
            h_live_dq[ip] = gl->d_ptrs_dn_qs;
            for (int e = 0; e < IK_NE; e++) {
                int k = ip * IK_NE + e;
                h_prist_gs[k] = gl->d_exp_gu_sc[e];
                h_prist_gq[k] = gl->d_exp_gu_qs[e];
                h_prist_ds[k] = gl->d_exp_dn_sc[e];
                h_prist_dq[k] = gl->d_exp_dn_qs[e];
                h_stat[k] = gl->on_dev[e] ? 1 : 0;
            }
        }
        cudaSetDevice(G->devs[0]);
        cudaMemcpy(G->d_all_live_gu_sc, h_live_gs, sizeof(h_live_gs), cudaMemcpyHostToDevice);
        cudaMemcpy(G->d_all_live_gu_qs, h_live_gq, sizeof(h_live_gq), cudaMemcpyHostToDevice);
        cudaMemcpy(G->d_all_live_dn_sc, h_live_ds, sizeof(h_live_ds), cudaMemcpyHostToDevice);
        cudaMemcpy(G->d_all_live_dn_qs, h_live_dq, sizeof(h_live_dq), cudaMemcpyHostToDevice);
        if (G->hc) {
            memcpy(G->hc->h_prist_gu_sc, h_prist_gs, sizeof(h_prist_gs));
            memcpy(G->hc->h_prist_gu_qs, h_prist_gq, sizeof(h_prist_gq));
            memcpy(G->hc->h_prist_dn_sc, h_prist_ds, sizeof(h_prist_ds));
            memcpy(G->hc->h_prist_dn_qs, h_prist_dq, sizeof(h_prist_dq));
        } else {
            cudaMemcpy(G->d_prist_gu_sc, h_prist_gs, sizeof(h_prist_gs), cudaMemcpyHostToDevice);
            cudaMemcpy(G->d_prist_gu_qs, h_prist_gq, sizeof(h_prist_gq), cudaMemcpyHostToDevice);
            cudaMemcpy(G->d_prist_dn_sc, h_prist_ds, sizeof(h_prist_ds), cudaMemcpyHostToDevice);
            cudaMemcpy(G->d_prist_dn_qs, h_prist_dq, sizeof(h_prist_dq), cudaMemcpyHostToDevice);
        }
        cudaMemcpy(G->d_static_mask, h_stat, sizeof(h_stat), cudaMemcpyHostToDevice);
    }

    if (mode == 0) {
        if (split_head < IK_V_UNPAD) {
            upload_dense_slice(G, 0, base + g_offs[2], g_tys[2], split_head, IK_V_UNPAD - split_head, IK_D, &G->head_shard[0]);
            cudaSetDevice(G->devs[0]);
            cudaMalloc((void**)&G->d_logits[0], (size_t)IK_LOGIT_ROWS * G->head_shard[0].rows * sizeof(float));
        }
        if (G->d_stage[0]) { cudaSetDevice(G->devs[0]); cudaFree(G->d_stage[0]); G->d_stage[0] = NULL; }
    } else {
        G->head_dev_pos = G->layer_dev[IK_NL_PHYS - 1];
        cudaSetDevice(G->devs[G->head_dev_pos]);
        upload_f32_or_bf16(G->devs[G->head_dev_pos], G->stream[G->head_dev_pos], base + g_offs[3], TY_F32, IK_D, &G->d_output_norm);
        upload_f32_or_bf16(G->devs[G->head_dev_pos], G->stream[G->head_dev_pos], base + g_offs[4], TY_F32, IK_D, &G->d_output_res_q);

        if (n_dev == 1) {
            upload_dense_slice(G, 0, base + g_offs[2], g_tys[2], 0, IK_V_UNPAD, IK_D, &G->head_shard[0]);
            cudaSetDevice(G->devs[0]);
            cudaMalloc((void**)&G->d_logits[0], (size_t)IK_LOGIT_ROWS * IK_V_UNPAD * sizeof(float));
        } else {
            int mid = ((IK_V_UNPAD / n_dev) + 15) & ~15;
            int off = 0;
            for (int d = 0; d < n_dev; d++) {
                int len = (d == n_dev - 1) ? (IK_V_UNPAD - off) : mid;
                upload_dense_slice(G, d, base + g_offs[2], g_tys[2], off, len, IK_D, &G->head_shard[d]);
                cudaSetDevice(G->devs[d]);
                cudaMalloc((void**)&G->d_logits[d], (size_t)IK_LOGIT_ROWS * len * sizeof(float));
                off += len;
            }
        }

        for (int d = 0; d < n_dev; d++) {
            if (G->d_stage[d]) { cudaSetDevice(G->devs[d]); cudaFree(G->d_stage[d]); G->d_stage[d] = NULL; }
        }

        for (int il = 0; il < IK_NL_VIRT; il++) {
            int ip = lphys(il);
            int d = G->layer_dev[ip];
            int is_swa = ((ip % IK_BLOCK_SZ) != 5);
            int cap = is_swa ? (IK_SWA + G->max_batch) : ctx;
            G->kv_cap[il] = cap;
            cudaSetDevice(G->devs[d]);
            size_t kvb = (size_t)cap * IK_GQADIM * sizeof(uint16_t);
            cudaMalloc((void**)&G->kv_k[il], kvb);
            cudaMalloc((void**)&G->kv_v[il], kvb);
            cudaMemset(G->kv_k[il], 0, kvb);
            cudaMemset(G->kv_v[il], 0, kvb);
            cudaMalloc((void**)&G->d_conv_hist[il], (size_t)3 * IK_CHSCONV * sizeof(float));
            cudaMemset(G->d_conv_hist[il], 0, (size_t)3 * IK_CHSCONV * sizeof(float));
        }
    }

    for (int d = 0; d < n_dev; d++) {
        cudaSetDevice(G->devs[d]);
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            size_t f_b = 0, t_b = 0;
            cudaMemGetInfo(&f_b, &t_b);
            fprintf(stderr, "inkling2_gpu: init failed on dev %d (free %.1f / %.1f MiB): %s\n",
                    G->devs[d], f_b / 1048576.0, t_b / 1048576.0, cudaGetErrorString(ce));
            ik_gpu_free(G);
            return NULL;
        }
        cudaDeviceSynchronize();
    }
    madvise(G->mmap_ptr, G->mmap_sz, MADV_DONTNEED);

    memset(out_hooks, 0, sizeof(*out_hooks));
    out_hooks->ctx = G;
    out_hooks->reset = ik_gpu_reset;
    out_hooks->on_roll = ik_gpu_on_roll;
    if (mode == 0) {
        out_hooks->qkvg_start = ik_gpu_qkvg_start;
        out_hooks->qkvg_wait  = ik_gpu_qkvg_wait;
        out_hooks->o_start    = ik_gpu_o_start;
        out_hooks->o_wait     = ik_gpu_o_wait;
        out_hooks->moe_start  = ik_gpu_moe_start;
        out_hooks->moe_wait   = ik_gpu_moe_wait;
        out_hooks->head_start = ik_gpu_head_start;
        out_hooks->head_wait  = ik_gpu_head_wait;
        out_hooks->split_q    = split_q;
        out_hooks->split_k    = split_k;
        out_hooks->split_v    = split_v;
        out_hooks->split_g    = split_g;
        out_hooks->split_o    = split_o;
        out_hooks->split_head = split_head;
    } else {
        out_hooks->forward_step = ik_gpu_forward_step;
    }
    for (int d = 0; d < G->n_dev; d++) att_part_alloc(G, d);   /* (before any CUDA graph is captured) */
    return G;
}

void ik_gpu_free(void* ctx) {
    if (!ctx) return;
    GpuState* G = (GpuState*)ctx;
    if (G->ds) ik_gpu_ds_free(ctx);
    if (G->df2) ik_gpu_df2_free(ctx);
    free_decode_replicas(G);
    gpu_graphs_clear(G);
    free(G->graphs);
    G->graphs = NULL;
    clear_layer_setup_graphs(G);
    for (int d = 0; d < G->n_dev; d++) if (G->d_pos[d]) { cudaSetDevice(G->devs[d]); cudaFree(G->d_pos[d]); }
    if (G->h_pos) cudaFreeHost(G->h_pos);
    free(G->h_state);
    G->h_state = NULL;
    gpu_repeat_state_free(G);
    if (G->d_dcache_slab) {
        cudaSetDevice(G->devs[0]);
        cudaFree(G->d_dcache_slab);
    }
    if (G->hc) hc_free(G);
    if (G->d_slot_slab || G->d_slot_key) {
        cudaSetDevice(G->devs[0]);
        void* sb[17] = {
            G->d_slot_slab, G->d_slot_key, G->d_slot_lu, G->d_slot_clock, G->d_slot_stats,
            G->d_slot_jobs, G->d_slot_njobs,
            G->d_all_live_gu_sc, G->d_all_live_gu_qs, G->d_all_live_dn_sc, G->d_all_live_dn_qs,
            G->d_prist_gu_sc, G->d_prist_gu_qs, G->d_prist_dn_sc, G->d_prist_dn_qs,
            G->d_static_mask, G->d_exp_layout
        };
        for (int i = 0; i < 17; i++) if (sb[i]) cudaFree(sb[i]);
    }
    for (int il = 0; il < IK_NL_VIRT; il++) {
        if (G->d_conv_trace[il]) {
            cudaSetDevice(G->devs[G->layer_dev[lphys(il)]]);
            cudaFree(G->d_conv_trace[il]);
        }
    }
    for (int d = 0; d < G->n_dev; d++) {
        cudaSetDevice(G->devs[d]);
        if (G->swa_peer_scratch[d]) cudaFree(G->swa_peer_scratch[d]);
        if (G->swa_peer_input_ready[d]) cudaEventDestroy(G->swa_peer_input_ready[d]);
        if (G->draft_conv[d]) cudaFree(G->draft_conv[d]);
        for (int i = 0; i < G->expert_copy_event_count[d]; ++i)
            cudaEventDestroy(G->expert_copy_ready[d][i]);
        free_attn_blas(G->attn_blas[d]);
        free_moe_blas(G->moe_blas[d]);
        if (G->d_stage[d]) cudaFree(G->d_stage[d]);
        if (G->d_static_slab[d]) cudaFree(G->d_static_slab[d]);
        if (G->cross_expert[d]) cudaFree(G->cross_expert[d]);
        if (G->cross_expert_map[d]) cudaFree(G->cross_expert_map[d]);
        if (G->prompt_bucket_scratch[d]) cudaFree(G->prompt_bucket_scratch[d]);
        if (G->expert_local_parity_mask[d]) cudaFree((void*)G->expert_local_parity_mask[d]);
        if (G->cu_mod[d] && fn_cuModuleUnload) fn_cuModuleUnload(G->cu_mod[d]);
        /* the P4 / prompt-chunk buffers (ik_gpu_set_xtile, run_k_convolve) */
        void* pb[12] = { G->xt_pstart[d], G->xt_ptok[d], G->xt_pslot[d], G->xt_info[d], G->xt_tiles[d], G->xt_g[d],
                         G->xt_u[d], G->xt_xq256[d], G->xt_xs256[d], G->conv_halo[d], G->att_part[d], G->mix_part[d] };
        for (int i = 0; i < 12; i++) if (pb[i]) cudaFree(pb[i]);
    }
    for (int ip = 0; ip < IK_NL_PHYS; ip++) {
        GpuPhysLayer* gl = &G->L[ip];
        cudaSetDevice(G->devs[G->layer_dev[ip]]);
        if (gl->d_xt_mats) cudaFree((void*)gl->d_xt_mats);
        if (gl->d_xt_mats_q5) cudaFree((void*)gl->d_xt_mats_q5);
        if (gl->expert_peer) {
            free_sharded_expert_table(gl);
            cudaSetDevice(G->devs[G->layer_dev[ip] ^ 1]);
            free_sharded_expert_table(gl->expert_peer);
            free(gl->expert_peer);
        }
    }
    if (G->mmap_ptr && G->mmap_ptr != MAP_FAILED) munmap(G->mmap_ptr, G->mmap_sz);
    if (G->mmap_fd > 0) close(G->mmap_fd);
    free((void*)G->cpu_tok_norm);
    if (G->h_cold_mapped_slab) cudaFreeHost(G->h_cold_mapped_slab);
    if (G->h_cold_k20_slab) cudaFreeHost(G->h_cold_k20_slab);
    if (G->h_pin_f) cudaFreeHost(G->h_pin_f);
    if (G->h_pin_exps) cudaFreeHost(G->h_pin_exps);
    if (G->h_cross_expert_map) cudaFreeHost(G->h_cross_expert_map);
    if (G->h_pin_logits) cudaFreeHost(G->h_pin_logits);
    if (G->h_pin_qkv) cudaFreeHost(G->h_pin_qkv);
    if (G->h_pin_sel) cudaFreeHost(G->h_pin_sel);
    if (G->h_pin_wsel) cudaFreeHost(G->h_pin_wsel);
    if (G->h_pin_uniq_n) cudaFreeHost(G->h_pin_uniq_n);
    if (G->h_pin_moe_meta) cudaFreeHost(G->h_pin_moe_meta);
    if (G->h_pin_cold_flag) cudaFreeHost(G->h_pin_cold_flag);
    if (G->h_pin_gpu_mask) cudaFreeHost(G->h_pin_gpu_mask);
    if (G->h_pin_top2) cudaFreeHost(G->h_pin_top2);
    free(G->dcache);
    free(G);
}

/* ---------------------------------------------------------------- DSpark draft head on the GPU (k09-inkling)
   ik_gpu_ds_init uploads the dflash GGUF tensors (the same spec struct as inkling2_dspark.c), ik_gpu_ds_inject
   reads the target features tapped by the last forward (kept on the device), ik_gpu_ds_draft drafts n tokens
   with the target head for the argmax. One device (the head device); no host sync until the drafts are read. */
typedef struct {
    const uint8_t *attn_k_ctx, *attn_v_ctx;
    const float *attn_k_ctx_norm, *dflare_norm, *attn_norm;
    const uint8_t *attn_q, *attn_k, *attn_v;
    const float *attn_q_norm, *attn_k_norm;
    const uint8_t* attn_output;
    const float* ffn_norm;
    const uint8_t *ffn_gate, *ffn_up, *ffn_down;
} IkDsLayerSpec;

typedef struct {
    const float *fuse, *dspark_norm, *mask_embd, *output_norm;
    const uint16_t* hidden_out_w;
    const float* hidden_out_b;
    const uint16_t* joint_proj_w;
    const float* joint_proj_b;
    const uint16_t* markov_w1;
    int vocab_pad, max_ctx;
    IkDsLayerSpec layers[3];
} IkDsModelSpec;

#define DSG_B 8
#define DSG_FF 9216
#define DSG_NA 160

struct IkDsGpu {
    int d, max_ctx, tap, ready;
    GpuQ8Mat kc[3], vc[3], q[3], k[3], v[3], o[3], gate[3], up[3], down[3];
    float *kcn[3], *dfn[3], *an[3], *qn[3], *kn[3], *ffn[3];
    float fuse[4][4];
    float *dspark_norm, *mask_embd, *output_norm, *hidden_out_b, *joint_proj_b;
    uint16_t *hidden_out_w, *joint_proj_w, *markov_w1;
    uint16_t *ck[3], *cv[3];
    uint16_t *bk[3], *bv[3];   /* copies of the sliding-window rings (and ctx_last below) kept with the engine snapshot */
    float* b_ctx_last;
    int ring[3];
    float *feat, *ctx_last, *h, *x, *hid, *qb, *kb, *vb, *att, *ffg, *ffu, *ffo, *jin, *jout, *state, *eff, *xb;
    int32_t* xq4;
    float* xd;
    int *prev, *toks, *h_toks;
    void* allocs[DSG_NA];
    int n_alloc;
};

static int dsg_alloc(struct IkDsGpu* S, void** p, size_t bytes) {
    if (S->n_alloc >= DSG_NA) return -1;
    CK(cudaMalloc(p, bytes));
    S->allocs[S->n_alloc++] = *p;
    CK(cudaMemset(*p, 0, bytes));
    return 0;
}

void ik_gpu_ds_free(void* ctx) {
    GpuState* G = (GpuState*)ctx;
    if (!G || !G->ds) return;
    struct IkDsGpu* S = G->ds;
    cudaSetDevice(G->devs[S->d]);
    cudaStreamSynchronize(G->stream[S->d]);
    GpuQ8Mat* mats[9] = { S->kc, S->vc, S->q, S->k, S->v, S->o, S->gate, S->up, S->down };
    for (int m = 0; m < 9; m++)
        for (int l = 0; l < 3; l++) {
            if (mats[m][l].sc) cudaFree(mats[m][l].sc);
            if (mats[m][l].qs) cudaFree(mats[m][l].qs);
        }
    for (int i = 0; i < S->n_alloc; i++) cudaFree(S->allocs[i]);
    if (S->h_toks) cudaFreeHost(S->h_toks);
    free(S);
    G->ds = NULL;
    gpu_graphs_clear(G);
}

static int dsg_f32(struct IkDsGpu* S, const float* src, size_t n, float** dst) {
    if (dsg_alloc(S, (void**)dst, n * sizeof(float))) return -1;
    CK(cudaMemcpy(*dst, src, n * sizeof(float), cudaMemcpyHostToDevice));
    return 0;
}

static int dsg_bf16(struct IkDsGpu* S, const uint16_t* src, size_t n, uint16_t** dst) {
    if (dsg_alloc(S, (void**)dst, n * sizeof(uint16_t))) return -1;
    CK(cudaMemcpy(*dst, src, n * sizeof(uint16_t), cudaMemcpyHostToDevice));
    return 0;
}

int ik_gpu_ds_init(void* ctx, const IkDsModelSpec* sp, int max_ctx) {
    GpuState* G = (GpuState*)ctx;
    if (!G || !sp || G->mode == 0) return -1;
    if (G->ds) ik_gpu_ds_free(ctx);
    gpu_graphs_clear(G);
    struct IkDsGpu* S = (struct IkDsGpu*)calloc(1, sizeof(struct IkDsGpu));
    if (!S) return -1;
    G->ds = S;
    S->d = G->head_dev_pos;
    S->max_ctx = max_ctx;
    int d = S->d;
    if (cudaSetDevice(G->devs[d]) != cudaSuccess) { ik_gpu_ds_free(ctx); return -1; }
    for (int r = 0; r < 4; r++) {
        const float* fr = sp->fuse + r * 4;
        float mx = fr[0], s = 0.f;
        for (int k = 1; k < 4; k++) if (fr[k] > mx) mx = fr[k];
        for (int k = 0; k < 4; k++) { S->fuse[r][k] = expf(fr[k] - mx); s += S->fuse[r][k]; }
        for (int k = 0; k < 4; k++) S->fuse[r][k] /= s;
    }
    int rc = 0, own_stage = 0;
    if (!G->d_stage[d]) {                 /* the model upload frees its staging buffer when it is done */
        if (cudaMalloc((void**)&G->d_stage[d], G->stage_cap) != cudaSuccess) { ik_gpu_ds_free(ctx); return -1; }
        own_stage = 1;
    }
    for (int l = 0; l < 3 && rc == 0; l++) {
        const IkDsLayerSpec* L = &sp->layers[l];
        rc |= upload_dense_slice(G, d, L->attn_k_ctx, TY_Q8, 0, IK_GQADIM, IK_D, &S->kc[l]);
        rc |= upload_dense_slice(G, d, L->attn_v_ctx, TY_Q8, 0, IK_GQADIM, IK_D, &S->vc[l]);
        rc |= upload_dense_slice(G, d, L->attn_q, TY_Q8, 0, IK_QDIM, IK_D, &S->q[l]);
        rc |= upload_dense_slice(G, d, L->attn_k, TY_Q8, 0, IK_GQADIM, IK_D, &S->k[l]);
        rc |= upload_dense_slice(G, d, L->attn_v, TY_Q8, 0, IK_GQADIM, IK_D, &S->v[l]);
        rc |= upload_dense_slice(G, d, L->attn_output, TY_Q8, 0, IK_D, IK_QDIM, &S->o[l]);
        rc |= upload_dense_slice(G, d, L->ffn_gate, TY_Q8, 0, DSG_FF, IK_D, &S->gate[l]);
        rc |= upload_dense_slice(G, d, L->ffn_up, TY_Q8, 0, DSG_FF, IK_D, &S->up[l]);
        rc |= upload_dense_slice(G, d, L->ffn_down, TY_Q8, 0, IK_D, DSG_FF, &S->down[l]);
        rc |= dsg_f32(S, L->attn_k_ctx_norm, IK_HD, &S->kcn[l]);
        rc |= dsg_f32(S, L->dflare_norm, IK_D, &S->dfn[l]);
        rc |= dsg_f32(S, L->attn_norm, IK_D, &S->an[l]);
        rc |= dsg_f32(S, L->attn_q_norm, IK_HD, &S->qn[l]);
        rc |= dsg_f32(S, L->attn_k_norm, IK_HD, &S->kn[l]);
        rc |= dsg_f32(S, L->ffn_norm, IK_D, &S->ffn[l]);
        S->ring[l] = (l == 1) ? 0 : IK_SWA;              /* layers 0 and 2 slide over 1024 positions */
        size_t slots = (size_t)(S->ring[l] ? S->ring[l] : max_ctx);
        rc |= dsg_alloc(S, (void**)&S->ck[l], slots * IK_GQADIM * sizeof(uint16_t));
        rc |= dsg_alloc(S, (void**)&S->cv[l], slots * IK_GQADIM * sizeof(uint16_t));
        if (S->ring[l]) {
            rc |= dsg_alloc(S, (void**)&S->bk[l], slots * IK_GQADIM * sizeof(uint16_t));
            rc |= dsg_alloc(S, (void**)&S->bv[l], slots * IK_GQADIM * sizeof(uint16_t));
        }
    }
    rc |= dsg_f32(S, sp->dspark_norm, IK_D, &S->dspark_norm);
    rc |= dsg_f32(S, sp->mask_embd, IK_D, &S->mask_embd);
    rc |= dsg_f32(S, sp->output_norm, IK_D, &S->output_norm);
    rc |= dsg_f32(S, sp->hidden_out_b, IK_D, &S->hidden_out_b);
    rc |= dsg_f32(S, sp->joint_proj_b, 768, &S->joint_proj_b);
    rc |= dsg_bf16(S, sp->hidden_out_w, (size_t)IK_D * 256, &S->hidden_out_w);
    rc |= dsg_bf16(S, sp->joint_proj_w, (size_t)768 * 5120, &S->joint_proj_w);
    rc |= dsg_bf16(S, sp->markov_w1, (size_t)sp->vocab_pad * 256, &S->markov_w1);
    rc |= dsg_alloc(S, (void**)&S->feat, (size_t)G->max_batch * 4 * IK_D * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->ctx_last, IK_D * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->b_ctx_last, IK_D * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->h, DSG_B * IK_D * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->hid, DSG_B * IK_D * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->x, (size_t)G->max_batch * IK_D * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->xb, DSG_B * IK_D * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->qb, DSG_B * IK_QDIM * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->kb, (size_t)G->max_batch * IK_GQADIM * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->vb, (size_t)G->max_batch * IK_GQADIM * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->att, DSG_B * IK_QDIM * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->ffg, DSG_B * DSG_FF * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->ffu, DSG_B * DSG_FF * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->ffo, DSG_B * IK_D * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->jin, 5120 * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->jout, 768 * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->state, 256 * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->eff, IK_D * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->xq4, (size_t)G->max_batch * DSG_FF / 4 * sizeof(int32_t));
    rc |= dsg_alloc(S, (void**)&S->xd, (size_t)G->max_batch * (DSG_FF / 32) * sizeof(float));
    rc |= dsg_alloc(S, (void**)&S->prev, sizeof(int));
    rc |= dsg_alloc(S, (void**)&S->toks, DSG_B * sizeof(int));
    if (rc == 0 && cudaHostAlloc((void**)&S->h_toks, DSG_B * sizeof(int), cudaHostAllocDefault) != cudaSuccess) rc = -1;
    if (rc == 0 && cudaStreamSynchronize(G->stream[d]) != cudaSuccess) rc = -1;
    if (own_stage) { cudaFree(G->d_stage[d]); G->d_stage[d] = NULL; }
    if (rc != 0) { ik_gpu_ds_free(ctx); return -1; }
    S->ready = 1;
    return 0;
}

/* the drafter state that positions alone do not give back (its sliding-window rings and the last context vector),
   saved and restored with the engine snapshot (save=1 / 0); the full-attention layer is indexed by position */
int ik_gpu_ds_state(void* ctx, int save) {
    GpuState* G = (GpuState*)ctx;
    if (G && G->df2) return df2_state(G, save);
    if (!G || !G->ds || !G->ds->ready) return 0;
    struct IkDsGpu* S = G->ds;
    cudaSetDevice(G->devs[S->d]);
    cudaStream_t st = G->stream[S->d];
    for (int l = 0; l < 3; l++) {
        if (!S->ring[l]) continue;
        size_t n = (size_t)S->ring[l] * IK_GQADIM * sizeof(uint16_t);
        if (cudaMemcpyAsync(save ? S->bk[l] : S->ck[l], save ? S->ck[l] : S->bk[l], n, cudaMemcpyDeviceToDevice, st) != cudaSuccess) return -1;
        if (cudaMemcpyAsync(save ? S->bv[l] : S->cv[l], save ? S->cv[l] : S->bv[l], n, cudaMemcpyDeviceToDevice, st) != cudaSuccess) return -1;
    }
    if (cudaMemcpyAsync(save ? S->b_ctx_last : S->ctx_last, save ? S->ctx_last : S->b_ctx_last, IK_D * sizeof(float),
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) return -1;
    return 0;
}

/* taps of the next forwards go to the device feature buffer (on) or nowhere (off) */
/* the shared tiled prefill attention (kindi/pf_core.py k_fa_h128, loaded into this device's primary context by the
   caller, with its dynamic shared memory attribute set) for device index d; fn NULL turns it off */
int ik_gpu_set_fa(void* ctx, int d, void* fn, int smem) {
    GpuState* G = (GpuState*)ctx;
    if (!G || d < 0 || d >= G->n_dev) return -1;
    G->fa_fn[d] = (CUfunction)fn;
    G->fa_smem[d] = smem;
    return 0;
}

void ik_gpu_ds_tap(void* ctx, int on) {
    GpuState* G = (GpuState*)ctx;
    if (G && G->df2) { df2_set_tap(G, on); return; }
    if (G && G->ds) G->ds->tap = on;
}

static void dsg_quant(GpuState* G, struct IkDsGpu* S, const float* x, int K, int T) {
    launch_quant_if_dp4a(G, S->d, x, K, T, S->xq4, S->xd);
}

static void dsg_mm(GpuState* G, struct IkDsGpu* S, const GpuQ8Mat* m, int T, const float* x, float* y) {
    launch_q8g16(G, S->d, G->stream[S->d], m, T, x, S->xq4, S->xd, y, m->rows);
}

static void dsg_launch(GpuState* G, struct IkDsGpu* S, int fn, unsigned gx, unsigned gy, unsigned bx, void** args) {
    kl_launch(G->fn[S->d][fn], gx, gy, 1, bx, 1, 1, G->stream[S->d], args);
}

static void dsg_rope(GpuState* G, struct IkDsGpu* S, float* x, int nh, int rows, int pos0) {
    void* a[4] = { &x, &nh, &rows, &pos0 };
    dsg_launch(G, S, FN_DS_ROPE, (unsigned)(rows * nh), 1, 64, a);
}

static void dsg_mix(GpuState* G, struct IkDsGpu* S, const float* feats, int row, int T, float* out) {
    float w0 = S->fuse[row][0], w1 = S->fuse[row][1], w2 = S->fuse[row][2], w3 = S->fuse[row][3];
    void* a[7] = { &feats, &w0, &w1, &w2, &w3, &T, &out };
    dsg_launch(G, S, FN_DS_MIX, (unsigned)((IK_D + 255) / 256), (unsigned)T, 256, a);
}

static void dsg_add(GpuState* G, struct IkDsGpu* S, float* y, const float* a, const float* b, const float* c, int n) {
    void* p[5] = { &y, &a, &b, &c, &n };
    dsg_launch(G, S, FN_DS_ADD, (unsigned)((n + 255) / 256), 1, 256, p);
}

/* the target features of the first T rows of the last forward -> the drafter K/V at pos0..pos0+T-1 */
int ik_gpu_ds_inject(void* ctx, int pos0, int T) {
    GpuState* G = (GpuState*)ctx;
    if (G && G->df2) return df2_inject(G, pos0, T);
    if (!G || !G->ds || !G->ds->ready || T <= 0 || T > G->max_batch || pos0 < 0 || pos0 + T > G->ds->max_ctx) return -1;
    struct IkDsGpu* S = G->ds;
    cudaSetDevice(G->devs[S->d]);
    cudaStream_t st = G->stream[S->d];
    for (int l = 0; l < 3; l++) {
        dsg_mix(G, S, S->feat, l, T, S->x);
        run_k_rmsnorm(G, S->d, st, S->x, S->x, S->dfn[l], IK_D, T);
        dsg_quant(G, S, S->x, IK_D, T);
        dsg_mm(G, S, &S->kc[l], T, S->x, S->kb);
        dsg_mm(G, S, &S->vc[l], T, S->x, S->vb);
        run_k_rmsnorm(G, S->d, st, S->kb, S->kb, S->kcn[l], IK_HD, T * IK_NKV);
        dsg_rope(G, S, S->kb, IK_NKV, T, pos0);
        int ring = S->ring[l];
        void* a[6] = { &S->kb, &S->vb, &S->ck[l], &S->cv[l], &pos0, &ring };
        dsg_launch(G, S, FN_DS_KV_STORE, (unsigned)T, 1, 256, a);
    }
    dsg_mix(G, S, S->feat + (size_t)(T - 1) * 4 * IK_D, 3, 1, S->ctx_last);
    run_k_rmsnorm(G, S->d, st, S->ctx_last, S->ctx_last, S->dspark_norm, IK_D, 1);
    return 0;
}

/* n_draft (<= 7) tokens after anchor_tok at pos0; anchor_embd = the target normed embedding of anchor_tok */
int ik_gpu_ds_draft(void* ctx, int anchor_tok, int pos0, int n_draft, const float* anchor_embd, int* out_toks) {
    GpuState* G = (GpuState*)ctx;
    if (G && G->df2) return df2_draft(G, anchor_tok, pos0, n_draft, anchor_embd, out_toks);
    if (!G || !G->ds || !G->ds->ready || n_draft <= 0 || n_draft > DSG_B - 1 || pos0 < 0) return -1;
    struct IkDsGpu* S = G->ds;
    int d = S->d;
    cudaSetDevice(G->devs[d]);
    cudaStream_t st = G->stream[d];
    cudaMemcpyAsync(S->h, anchor_embd, IK_D * sizeof(float), cudaMemcpyHostToDevice, st);
    {
        void* a[2] = { &S->h, &S->mask_embd };
        dsg_launch(G, S, FN_DS_FILL_MASK, (unsigned)((IK_D + 255) / 256), DSG_B - 1, 256, a);
    }
    for (int l = 0; l < 3; l++) {
        run_k_rmsnorm(G, d, st, S->xb, S->h, S->an[l], IK_D, DSG_B);
        dsg_quant(G, S, S->xb, IK_D, DSG_B);
        dsg_mm(G, S, &S->q[l], DSG_B, S->xb, S->qb);
        dsg_mm(G, S, &S->k[l], DSG_B, S->xb, S->kb);
        dsg_mm(G, S, &S->v[l], DSG_B, S->xb, S->vb);
        run_k_rmsnorm(G, d, st, S->qb, S->qb, S->qn[l], IK_HD, DSG_B * IK_NH);
        run_k_rmsnorm(G, d, st, S->kb, S->kb, S->kn[l], IK_HD, DSG_B * IK_NKV);
        dsg_rope(G, S, S->qb, IK_NH, DSG_B, pos0);
        dsg_rope(G, S, S->kb, IK_NKV, DSG_B, pos0);
        int ring = S->ring[l];
        int k_start = (ring && pos0 >= IK_SWA) ? pos0 - (IK_SWA - 1) : 0;
        int kv_pos = pos0;
        if (!ring && kv_pos > S->max_ctx) kv_pos = S->max_ctx;   /* (not reached: inject refuses past max_ctx) */
        {
            void* a[9] = { &S->qb, &S->kb, &S->vb, &S->ck[l], &S->cv[l], &k_start, &kv_pos, &ring, &S->att };
            dsg_launch(G, S, FN_DS_ATTN, (unsigned)(DSG_B * IK_NH), 1, 128, a);
        }
        dsg_quant(G, S, S->att, IK_QDIM, DSG_B);
        dsg_mm(G, S, &S->o[l], DSG_B, S->att, S->xb);
        dsg_add(G, S, S->h, S->h, S->xb, NULL, DSG_B * IK_D);
        run_k_rmsnorm(G, d, st, S->xb, S->h, S->ffn[l], IK_D, DSG_B);
        dsg_quant(G, S, S->xb, IK_D, DSG_B);
        dsg_mm(G, S, &S->gate[l], DSG_B, S->xb, S->ffg);
        dsg_mm(G, S, &S->up[l], DSG_B, S->xb, S->ffu);
        {
            int n = DSG_B * DSG_FF;
            void* a[3] = { &S->ffg, &S->ffu, &n };
            dsg_launch(G, S, FN_DS_SILU_MUL, (unsigned)((n + 255) / 256), 1, 256, a);
        }
        dsg_quant(G, S, S->ffg, DSG_FF, DSG_B);
        dsg_mm(G, S, &S->down[l], DSG_B, S->ffg, S->ffo);
        dsg_add(G, S, S->h, S->h, S->ffo, NULL, DSG_B * IK_D);
    }
    run_k_rmsnorm(G, d, st, S->hid, S->h, S->output_norm, IK_D, DSG_B);

    cudaMemsetAsync(S->state, 0, 256 * sizeof(float), st);
    S->h_toks[DSG_B - 1] = anchor_tok;
    cudaMemcpyAsync(S->prev, &S->h_toks[DSG_B - 1], sizeof(int), cudaMemcpyHostToDevice, st);
    const GpuQ8Mat* head = &G->head_shard[d];
    int hrows = head->rows, hoff = head->split_off, nblk_t2 = 128;
    for (int i = 0; i < n_draft; i++) {
        float* row = S->hid + (size_t)(i + 1) * IK_D;
        {
            void* a[6] = { &S->jin, &S->state, &S->markov_w1, &S->prev, &row, &S->ctx_last };
            dsg_launch(G, S, FN_DS_MARKOV_IN, (5120 + 255) / 256, 1, 256, a);
        }
        launch_bf16(G, d, st, S->joint_proj_w, 768, 5120, 1, S->jin, 5120, S->jout, 768);
        {
            void* a[3] = { &S->jout, &S->joint_proj_b, &S->state };
            dsg_launch(G, S, FN_DS_MARKOV_UPD, 1, 1, 256, a);
        }
        float* jt = S->jout + 512;
        launch_bf16(G, d, st, S->hidden_out_w, IK_D, 256, 1, jt, 256, S->eff, IK_D);
        dsg_add(G, S, S->eff, S->eff, S->hidden_out_b, row, IK_D);
        if (G->n_dev > 1) {
            CK(cudaMemcpyAsync(G->h_pin_f, S->eff, IK_D * sizeof(float), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (ik_gpu_head_argmax(G, G->h_pin_f, &S->h_toks[i]) != 0) return -1;
            CK(cudaSetDevice(G->devs[d]));
            if (i + 1 < n_draft)
                CK(cudaMemcpyAsync(S->prev, &S->h_toks[i], sizeof(int), cudaMemcpyHostToDevice, st));
            continue;
        }
        dsg_quant(G, S, S->eff, IK_D, 1);
        launch_q8g16(G, d, st, head, 1, S->eff, S->xq4, S->xd, G->d_logits[d], hrows);
        {
            void* a1[4] = { &G->d_logits[d], &hrows, &hoff, &G->d_top2_blk[d] };
            kl_launch(G->fn[d][FN_TOP2_S1], 128, 1, 1, 256, 1, 1, st, a1);
            void* a2[3] = { &G->d_top2_blk[d], &nblk_t2, &G->d_top2_res[d] };
            kl_launch(G->fn[d][FN_TOP2_S2], 1, 1, 1, 256, 1, 1, st, a2);
            void* a3[4] = { &G->d_top2_res[d], &S->prev, &S->toks, &i };
            dsg_launch(G, S, FN_DS_TAKE, 1, 1, 32, a3);
        }
    }
    if (G->n_dev == 1)
        CK(cudaMemcpyAsync(S->h_toks, S->toks, (size_t)n_draft * sizeof(int), cudaMemcpyDeviceToHost, st));
    if (cudaStreamSynchronize(st) != cudaSuccess) return -2;
    for (int i = 0; i < n_draft; i++) out_toks[i] = S->h_toks[i];
    return n_draft;
}

/* ---------------------------------------------------------------- DFlash 2 drafter on the GPU (k10-inkling S3)
   ik_gpu_df2_init uploads the drafter (Q8_0 matrices from kindi/inkling2_df2.py, BF16 codebooks); once it is
   attached, the ik_gpu_ds_* entry points (tap, inject, draft, state) drive it instead of the DSpark head, so the
   engine's speculative loop is the same for both. */
typedef struct {
    const uint8_t *q, *k, *v, *o, *gate, *up, *down, *kpa, *kpm;
    const float *in_ln, *post_ln, *qn, *kn, *base_a, *base_m;
} IkDf2LayerSpec;

typedef struct {
    const uint8_t *fc, *hproj;
    const float *hidden_norm, *norm;
    const uint16_t *pred_cb, *succ_cb;
    int vocab, block, window, mask_token, top_k;
    float rope_theta, softcap;
    IkDf2LayerSpec layers[5];
} IkDf2Spec;

#define DF2_NA 200
struct IkDf2 {
    int d, max_ctx, tap, ready, window, vocab;
    float theta, softcap;
    GpuQ8Mat q[5], k[5], v[5], o[5], gate[5], up[5], down[5], kpa[5], kpm[5], fc, hproj;
    float *in_ln[5], *post_ln[5], *qn[5], *kn[5], *base_a[5], *base_m[5], *hidden_norm, *norm;
    uint16_t *pred_cb, *succ_cb;
    uint16_t *ck[5], *cv[5], *bk[5], *bv[5];
    float *feat, *mask, *h, *xb, *x2, *dyn, *qb, *kb, *vb, *att, *ob, *ffg, *ffu, *mo, *hid, *th, *logits, *unary, *hp;
    int *cand, *prev, *toks, *h_toks;
    int32_t* xq4;
    float* xd;
    void* allocs[DF2_NA];
    int n_alloc;
};

static int df2_alloc(struct IkDf2* S, void** p, size_t bytes) {
    if (S->n_alloc >= DF2_NA) return -1;
    CK(cudaMalloc(p, bytes));
    S->allocs[S->n_alloc++] = *p;
    CK(cudaMemset(*p, 0, bytes));
    return 0;
}

static int df2_f32(struct IkDf2* S, const float* src, size_t n, float** dst) {
    if (df2_alloc(S, (void**)dst, n * sizeof(float))) return -1;
    CK(cudaMemcpy(*dst, src, n * sizeof(float), cudaMemcpyHostToDevice));
    return 0;
}

void ik_gpu_df2_free(void* ctx) {
    GpuState* G = (GpuState*)ctx;
    if (!G || !G->df2) return;
    struct IkDf2* S = G->df2;
    cudaSetDevice(G->devs[S->d]);
    cudaStreamSynchronize(G->stream[S->d]);
    GpuQ8Mat* mats[9] = { S->q, S->k, S->v, S->o, S->gate, S->up, S->down, S->kpa, S->kpm };
    for (int m = 0; m < 9; m++)
        for (int l = 0; l < 5; l++) { if (mats[m][l].sc) cudaFree(mats[m][l].sc); if (mats[m][l].qs) cudaFree(mats[m][l].qs); }
    if (S->fc.sc) { cudaFree(S->fc.sc); cudaFree(S->fc.qs); }
    if (S->hproj.sc) { cudaFree(S->hproj.sc); cudaFree(S->hproj.qs); }
    for (int i = 0; i < S->n_alloc; i++) cudaFree(S->allocs[i]);
    if (S->h_toks) cudaFreeHost(S->h_toks);
    free(S);
    G->df2 = NULL;
    gpu_graphs_clear(G);
}

int ik_gpu_df2_init(void* ctx, const IkDf2Spec* sp, int max_ctx) {
    GpuState* G = (GpuState*)ctx;
    if (!G || !sp || G->mode == 0 || sp->block != 8 || sp->top_k != 16) return -1;
    if (G->df2) ik_gpu_df2_free(ctx);
    gpu_graphs_clear(G);
    struct IkDf2* S = (struct IkDf2*)calloc(1, sizeof(struct IkDf2));
    if (!S) return -1;
    G->df2 = S;
    S->d = G->head_dev_pos;
    S->max_ctx = max_ctx;
    S->window = sp->window;
    S->vocab = sp->vocab;
    S->theta = sp->rope_theta;
    S->softcap = sp->softcap;
    int d = S->d, rc = 0, own_stage = 0;
    if (cudaSetDevice(G->devs[d]) != cudaSuccess) { ik_gpu_df2_free(ctx); return -1; }
    if (!G->d_stage[d]) {
        if (cudaMalloc((void**)&G->d_stage[d], G->stage_cap) != cudaSuccess) { ik_gpu_df2_free(ctx); return -1; }
        own_stage = 1;
    }
    for (int l = 0; l < 5 && rc == 0; l++) {
        const IkDf2LayerSpec* L = &sp->layers[l];
        rc |= upload_dense_slice(G, d, L->q, TY_Q8, 0, 4096, 2304, &S->q[l]);
        rc |= upload_dense_slice(G, d, L->k, TY_Q8, 0, 1024, 2304, &S->k[l]);
        rc |= upload_dense_slice(G, d, L->v, TY_Q8, 0, 1024, 2304, &S->v[l]);
        rc |= upload_dense_slice(G, d, L->o, TY_Q8, 0, 2304, 4096, &S->o[l]);
        rc |= upload_dense_slice(G, d, L->gate, TY_Q8, 0, 6912, 2304, &S->gate[l]);
        rc |= upload_dense_slice(G, d, L->up, TY_Q8, 0, 6912, 2304, &S->up[l]);
        rc |= upload_dense_slice(G, d, L->down, TY_Q8, 0, 2304, 6912, &S->down[l]);
        rc |= upload_dense_slice(G, d, L->kpa, TY_Q8, 0, 576, 2304, &S->kpa[l]);
        rc |= upload_dense_slice(G, d, L->kpm, TY_Q8, 0, 576, 2304, &S->kpm[l]);
        rc |= df2_f32(S, L->in_ln, 2304, &S->in_ln[l]);
        rc |= df2_f32(S, L->post_ln, 2304, &S->post_ln[l]);
        rc |= df2_f32(S, L->qn, 128, &S->qn[l]);
        rc |= df2_f32(S, L->kn, 128, &S->kn[l]);
        rc |= df2_f32(S, L->base_a, 4 * 2304, &S->base_a[l]);
        rc |= df2_f32(S, L->base_m, 4 * 2304, &S->base_m[l]);
        size_t ring = (size_t)S->window * 1024 * sizeof(uint16_t);
        rc |= df2_alloc(S, (void**)&S->ck[l], ring);
        rc |= df2_alloc(S, (void**)&S->cv[l], ring);
        rc |= df2_alloc(S, (void**)&S->bk[l], ring);
        rc |= df2_alloc(S, (void**)&S->bv[l], ring);
    }
    rc |= upload_dense_slice(G, d, sp->fc, TY_Q8, 0, 2304, 9216, &S->fc);
    rc |= upload_dense_slice(G, d, sp->hproj, TY_Q8, 0, 256, 2304, &S->hproj);
    rc |= df2_f32(S, sp->hidden_norm, 2304, &S->hidden_norm);
    rc |= df2_f32(S, sp->norm, 2304, &S->norm);
    if (rc == 0 && df2_alloc(S, (void**)&S->pred_cb, (size_t)sp->vocab * 256 * 2) == 0)
        rc |= (cudaMemcpy(S->pred_cb, sp->pred_cb, (size_t)sp->vocab * 256 * 2, cudaMemcpyHostToDevice) != cudaSuccess);
    else rc = -1;
    if (rc == 0 && df2_alloc(S, (void**)&S->succ_cb, (size_t)sp->vocab * 256 * 2) == 0)
        rc |= (cudaMemcpy(S->succ_cb, sp->succ_cb, (size_t)sp->vocab * 256 * 2, cudaMemcpyHostToDevice) != cudaSuccess);
    else rc = -1;
    rc |= df2_alloc(S, (void**)&S->feat, (size_t)G->max_batch * 4 * 2304 * sizeof(float));
    rc |= df2_alloc(S, (void**)&S->mask, 2304 * sizeof(float));
    float** b8[] = { &S->h, &S->xb, &S->x2, &S->ob, &S->mo, &S->hid };
    for (int i = 0; i < 6; i++) rc |= df2_alloc(S, (void**)b8[i], 8 * 2304 * sizeof(float));
    rc |= df2_alloc(S, (void**)&S->dyn, 8 * 576 * sizeof(float));
    rc |= df2_alloc(S, (void**)&S->qb, 8 * 4096 * sizeof(float));
    rc |= df2_alloc(S, (void**)&S->att, 8 * 4096 * sizeof(float));
    rc |= df2_alloc(S, (void**)&S->kb, (size_t)G->max_batch * 1024 * sizeof(float));
    rc |= df2_alloc(S, (void**)&S->vb, (size_t)G->max_batch * 1024 * sizeof(float));
    rc |= df2_alloc(S, (void**)&S->ffg, 8 * 6912 * sizeof(float));
    rc |= df2_alloc(S, (void**)&S->ffu, 8 * 6912 * sizeof(float));
    rc |= df2_alloc(S, (void**)&S->th, (size_t)G->max_batch * 2304 * sizeof(float));
    rc |= df2_alloc(S, (void**)&S->logits, (size_t)8 * G->head_shard[d].rows * sizeof(float));
    rc |= df2_alloc(S, (void**)&S->unary, 8 * 16 * sizeof(float));
    rc |= df2_alloc(S, (void**)&S->hp, 8 * 256 * sizeof(float));
    rc |= df2_alloc(S, (void**)&S->cand, 8 * 16 * sizeof(int));
    rc |= df2_alloc(S, (void**)&S->prev, sizeof(int));
    rc |= df2_alloc(S, (void**)&S->toks, 16 * sizeof(int));   /* 8 tokens, then 8 selector margins (float bits) */
    rc |= df2_alloc(S, (void**)&S->xq4, (size_t)G->max_batch * 9216 / 4 * sizeof(int32_t));
    rc |= df2_alloc(S, (void**)&S->xd, (size_t)G->max_batch * (9216 / 32) * sizeof(float));
    if (rc == 0 && cudaHostAlloc((void**)&S->h_toks, 16 * sizeof(int), cudaHostAllocDefault) != cudaSuccess) rc = -1;
    if (rc == 0 && cudaStreamSynchronize(G->stream[d]) != cudaSuccess) rc = -1;
    if (own_stage) { cudaFree(G->d_stage[d]); G->d_stage[d] = NULL; }
    if (rc != 0) { ik_gpu_df2_free(ctx); return -1; }
    S->ready = 1;
    return 0;
}

/* the embedding of the mask token that fills block positions 1..7 (computed by the caller like the anchor's) */
int ik_gpu_df2_set_mask(void* ctx, const float* emb) {
    GpuState* G = (GpuState*)ctx;
    if (!G || !G->df2) return -1;
    cudaSetDevice(G->devs[G->df2->d]);
    return cudaMemcpy(G->df2->mask, emb, 2304 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
}

static void df2_quant(GpuState* G, struct IkDf2* S, const float* x, int K, int T) {
    launch_quant_if_dp4a(G, S->d, x, K, T, S->xq4, S->xd);
}

/* KINDI_DF2_FP=fc / all (measurement): the drafter's products with float activations (Q8 weights) for the fc layer
   only or for every product, in chunks of 8 rows on k_q8g16_mv's float path, instead of int8 activations */
static int g_df2_fp = -1;
static void df2_mm(GpuState* G, struct IkDf2* S, const GpuQ8Mat* m, int T, const float* x, float* y) {
    if (g_df2_fp < 0) {
        const char* e = getenv("KINDI_DF2_FP");
        g_df2_fp = (e && !strcmp(e, "all")) ? 2 : (e && !strcmp(e, "fc")) ? 1 : 0;
    }
    if (g_df2_fp == 2 || (g_df2_fp == 1 && m == &S->fc)) {
        int rows = m->rows, cols = m->cols, g = (m->rows + 15) >> 4;
        uint16_t* sc = m->sc;
        int8_t* qs = m->qs;
        const int32_t* nq = NULL;
        const float* nd = NULL;
        for (int c0 = 0; c0 < T; c0 += IK_MV_TMAX) {
            int t = T - c0 < IK_MV_TMAX ? T - c0 : IK_MV_TMAX;
            const float* xc = x + (size_t)c0 * cols;
            float* yc = y + (size_t)c0 * rows;
            void* args[10] = { &sc, &qs, &rows, &cols, &t, &xc, &nq, &nd, &yc, &rows };
            kl_launch(G->fn[S->d][FN_Q8_MV], (unsigned)g, 1, 1, 32, 8, 1, G->stream[S->d], args);
        }
        return;
    }
    launch_q8g16(G, S->d, G->stream[S->d], m, T, x, S->xq4, S->xd, y, m->rows);
}

static void df2_launch(GpuState* G, struct IkDf2* S, int fn, unsigned gx, unsigned gy, unsigned bx, void** args) {
    kl_launch(G->fn[S->d][fn], gx, gy, 1, bx, 1, 1, G->stream[S->d], args);
}

static void df2_conv(GpuState* G, struct IkDf2* S, const float* x, const float* base, int which, float* out) {
    void* a[5] = { &x, &S->dyn, &which, &base, &out };
    df2_launch(G, S, FN_DF2_CONV, (2304 + 255) / 256, 8, 256, a);
}

static void df2_rope(GpuState* G, struct IkDf2* S, float* x, int nh, int rows, int pos0) {
    float th = S->theta;
    void* a[5] = { &x, &nh, &rows, &pos0, &th };
    df2_launch(G, S, FN_DF2_ROPE, (unsigned)(rows * nh), 1, 64, a);
}

static void df2_add(GpuState* G, struct IkDf2* S, float* y, const float* a, const float* b, int n) {
    const float* c = NULL;
    void* p[5] = { &y, &a, &b, &c, &n };
    df2_launch(G, S, FN_DS_ADD, (unsigned)((n + 255) / 256), 1, 256, p);
}

static int df2_inject(GpuState* G, int pos0, int T) {
    struct IkDf2* S = G->df2;
    if (!S->ready || T <= 0 || T > G->max_batch || pos0 < 0) return -1;
    int d = S->d;
    cudaSetDevice(G->devs[d]);
    cudaStream_t st = G->stream[d];
    df2_quant(G, S, S->feat, 9216, T);
    df2_mm(G, S, &S->fc, T, S->feat, S->th);
    run_k_rmsnorm(G, d, st, S->th, S->th, S->hidden_norm, 2304, T);
    df2_quant(G, S, S->th, 2304, T);
    for (int l = 0; l < 5; l++) {
        df2_mm(G, S, &S->k[l], T, S->th, S->kb);
        df2_mm(G, S, &S->v[l], T, S->th, S->vb);
        run_k_rmsnorm(G, d, st, S->kb, S->kb, S->kn[l], 128, T * 8);
        df2_rope(G, S, S->kb, 8, T, pos0);
        int ring = S->window;
        void* a[6] = { &S->kb, &S->vb, &S->ck[l], &S->cv[l], &pos0, &ring };
        df2_launch(G, S, FN_DS_KV_STORE, (unsigned)T, 1, 256, a);
    }
    return 0;
}

static int df2_draft(GpuState* G, int anchor_tok, int pos0, int n_draft, const float* anchor_embd, int* out_toks) {
    struct IkDf2* S = G->df2;
    if (!S->ready || n_draft <= 0 || n_draft > 7 || pos0 < 0) return -1;
    int d = S->d;
    cudaSetDevice(G->devs[d]);
    cudaStream_t st = G->stream[d];
    cudaMemcpyAsync(S->h, anchor_embd, 2304 * sizeof(float), cudaMemcpyHostToDevice, st);
    {
        void* a[2] = { &S->h, &S->mask };
        df2_launch(G, S, FN_DS_FILL_MASK, (2304 + 255) / 256, 7, 256, a);
    }
    const int B = 8;
    for (int l = 0; l < 5; l++) {
        run_k_rmsnorm(G, d, st, S->xb, S->h, S->in_ln[l], 2304, B);
        df2_quant(G, S, S->xb, 2304, B);
        df2_mm(G, S, &S->kpa[l], B, S->xb, S->dyn);
        df2_conv(G, S, S->xb, S->base_a[l], 0, S->x2);
        df2_quant(G, S, S->x2, 2304, B);
        df2_mm(G, S, &S->q[l], B, S->x2, S->qb);
        df2_mm(G, S, &S->k[l], B, S->x2, S->kb);
        df2_mm(G, S, &S->v[l], B, S->x2, S->vb);
        run_k_rmsnorm(G, d, st, S->qb, S->qb, S->qn[l], 128, B * 32);
        run_k_rmsnorm(G, d, st, S->kb, S->kb, S->kn[l], 128, B * 8);
        df2_rope(G, S, S->qb, 32, B, pos0);
        df2_rope(G, S, S->kb, 8, B, pos0);
        {
            int nh = 32, nkv = 8, nrow = B, ring = S->window, win = S->window;
            void* a[12] = { &S->qb, &S->kb, &S->vb, &S->ck[l], &S->cv[l], &nh, &nkv, &nrow, &pos0, &ring, &win, &S->att };
            df2_launch(G, S, FN_DF2_ATTN, (unsigned)(B * 32), 1, 32 * 16 /* DF2_AW warps */, a);
        }
        df2_quant(G, S, S->att, 4096, B);
        df2_mm(G, S, &S->o[l], B, S->att, S->ob);
        df2_conv(G, S, S->ob, S->base_a[l], 1, S->x2);
        df2_add(G, S, S->h, S->h, S->x2, B * 2304);
        run_k_rmsnorm(G, d, st, S->xb, S->h, S->post_ln[l], 2304, B);
        df2_quant(G, S, S->xb, 2304, B);
        df2_mm(G, S, &S->kpm[l], B, S->xb, S->dyn);
        df2_conv(G, S, S->xb, S->base_m[l], 0, S->x2);
        df2_quant(G, S, S->x2, 2304, B);
        df2_mm(G, S, &S->gate[l], B, S->x2, S->ffg);
        df2_mm(G, S, &S->up[l], B, S->x2, S->ffu);
        {
            int n = B * 6912;
            void* a[3] = { &S->ffg, &S->ffu, &n };
            df2_launch(G, S, FN_DS_SILU_MUL, (unsigned)((n + 255) / 256), 1, 256, a);
        }
        df2_quant(G, S, S->ffg, 6912, B);
        df2_mm(G, S, &S->down[l], B, S->ffg, S->mo);
        df2_conv(G, S, S->mo, S->base_m[l], 1, S->x2);
        df2_add(G, S, S->h, S->h, S->x2, B * 2304);
    }
    run_k_rmsnorm(G, d, st, S->hid, S->h, S->norm, 2304, B);
    float* rows1 = S->hid + 2304;
    const GpuQ8Mat* head = &G->head_shard[d];
    df2_quant(G, S, rows1, 2304, n_draft);
    launch_q8g16(G, d, st, head, n_draft, rows1, S->xq4, S->xd, S->logits, head->rows);
    {
        int ldl = head->rows, V = head->rows;
        float sc = S->softcap;
        void* a[6] = { &S->logits, &ldl, &V, &sc, &S->cand, &S->unary };
        df2_launch(G, S, FN_DF2_TOPK, (unsigned)n_draft, 1, 1024, a);
    }
    df2_mm(G, S, &S->hproj, n_draft, rows1, S->hp);     /* (rows1 is still quantized in xq4/xd) */
    S->h_toks[15] = anchor_tok;
    cudaMemcpyAsync(S->prev, &S->h_toks[15], sizeof(int), cudaMemcpyHostToDevice, st);
    {
        int n = n_draft;
        void* a[8] = { &S->unary, &S->cand, &S->hp, &S->pred_cb, &S->succ_cb, &n, &S->prev, &S->toks };
        df2_launch(G, S, FN_DF2_SELECT, 1, 1, 512, a);
    }
    cudaMemcpyAsync(S->h_toks, S->toks, 16 * sizeof(int), cudaMemcpyDeviceToHost, st);   /* (tokens + margins) */
    if (cudaStreamSynchronize(st) != cudaSuccess) return -2;
    for (int i = 0; i < n_draft; i++) out_toks[i] = S->h_toks[i];
    return n_draft;
}

/* the DFlash 2 selector's margins (best minus second score) of the last draft's positions, n of them */
int ik_gpu_df2_margins(void* ctx, float* out, int n) {
    GpuState* G = (GpuState*)ctx;
    if (!G || !G->df2 || !G->df2->h_toks || n < 0 || n > 8) return -1;
    for (int i = 0; i < n; i++) { int v = G->df2->h_toks[8 + i]; memcpy(&out[i], &v, sizeof(float)); }
    return 0;
}

static void df2_set_tap(GpuState* G, int on) {
    G->df2->tap = on;
}

static int df2_state(GpuState* G, int save) {
    struct IkDf2* S = G->df2;
    if (!S->ready) return 0;
    cudaSetDevice(G->devs[S->d]);
    cudaStream_t st = G->stream[S->d];
    size_t n = (size_t)S->window * 1024 * sizeof(uint16_t);
    for (int l = 0; l < 5; l++) {
        if (cudaMemcpyAsync(save ? S->bk[l] : S->ck[l], save ? S->ck[l] : S->bk[l], n, cudaMemcpyDeviceToDevice, st) != cudaSuccess) return -1;
        if (cudaMemcpyAsync(save ? S->bv[l] : S->cv[l], save ? S->cv[l] : S->bv[l], n, cudaMemcpyDeviceToDevice, st) != cudaSuccess) return -1;
    }
    return 0;
}

static float* gpu_ds_tap_buffer(GpuState* G, int* owner) {
    if (G->df2 && G->df2->ready && G->df2->tap) {
        if (owner) *owner = G->df2->d;
        return G->df2->feat;
    }
    if (G->ds && G->ds->ready && G->ds->tap) {
        if (owner) *owner = G->ds->d;
        return G->ds->feat;
    }
    return NULL;
}

#endif /* __CUDACC__ */
