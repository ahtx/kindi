/* qx_gpu.cu - Qwen3.8-Flash-Next (GGUF qwen4exp) on a card: the routed experts of the five expert formats, the
   dense matrix-vector products of every weight type of the file, the activation quantization and the Gated
   DeltaNet recurrence. Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only.

   Routed experts: the same arithmetic as kindi/qx_cpu.c, so a (token, expert) value row has the same bits on a card
   and on the CPU, and the hot experts of a card and the CPU experts combine into the same result:
   - activations: per 32 values dx = fp16(amax / 127), q = rint(x * 127 / amax) (IEEE division, no fast math);
   - per 32-value block, 8 lanes of 4 values: L = dp4a(codes, q) (exact), A_i = A_i + (float)(L * m) * (dw * dx);
   - per row: ((A0 + A4) + (A2 + A6)) + ((A1 + A5) + (A3 + A7));
   - h = silu(gate) * up with qx_expf (the same float operations as qx_cpu.c);
   - out[t] = sum over the token's slots in order of w * value.
   Every float operation is an explicit __fmul_rn / __fadd_rn / __fdiv_rn, so nvcc cannot contract it into an FMA.
   One row of one expert is computed by 8 threads (one per lane) for up to 8 (token, slot) pairs at once.

   Dense weights: one warp per row, each thread one value of a 32-value block (dequantized with the formulas of
   kindi/qwen4exp_quant.py), fp32 accumulation for up to 16 tokens, a warp sum at the end. Not bit-matched to the
   CPU reference (its PyTorch fp32 sums use another order); checked against it with a tolerance.

   Gated DeltaNet: one block of 128 threads per V head; thread j keeps column j of the 128 x 128 state in registers.
   V head h reads QK head h % 16 (the tile order of the GGUF file). Tokens run in order inside the kernel.

   Build: at run time with NVRTC (kindi/qx_gpu.py), so no CUDA toolkit is needed: the file includes no system
   header, and the kernels are extern "C" so the launcher finds them by name. dp4a on sm_61+, byte products before. */
/* AMD (hipRTC, kindi/qx_gpu.py's _HipDriver): QX_HIP. The CUDA text below is unchanged; the HIP spellings of its
   warp and load intrinsics, and dp4a as the card's int8 dot instruction (exact, the same integer). Wave32 (RDNA):
   a warp of 32 lanes as on NVIDIA. */
#if defined(__HIPCC_RTC__) || defined(__HIP__)
#define QX_HIP 1
#else
#define QX_HIP 0
#endif
#if !QX_HIP
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef decltype(sizeof(0)) size_t;      /* what the compiler uses (unsigned long on Linux NVRTC) */
#else
typedef unsigned char uint8_t;           /* hipRTC declares the 32- and 64-bit ones, the narrow ones only in a namespace */
typedef signed char int8_t;
typedef unsigned short uint16_t;
#define __shfl_xor_sync(m, v, o) __shfl_xor((v), (o))
#define __shfl_sync(m, v, l) __shfl((v), (l))
#define __ldg(p) (*(p))
#define __activemask() 0xffffffffu      /* only the shuffles' masks take it, and those drop the mask here */
/* the lanes of a wave run together; the fences order their shared-memory accesses as __syncwarp does */
#define __syncwarp(...)                                                                                          \
    do {                                                                                                         \
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");                                                   \
        __builtin_amdgcn_wave_barrier();                                                                         \
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");                                                   \
    } while (0)
static __device__ __forceinline__ int qx_dp4a(int a, int b, int c) {     /* four signed byte products added to c */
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
#define __dp4a qx_dp4a
static __device__ __forceinline__ unsigned int __vsub4(unsigned int a, unsigned int b) {   /* per-byte a - b, wrapping (CUDA's) */
    return ((a | 0x80808080u) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & 0x80808080u);
}
static __device__ __forceinline__ float4 __ldcv(const float4* p) {      /* fine-grained (coherent) host memory: */
    const volatile float* q = (const volatile float*)p;                  /* not cached, read fresh */
    return make_float4(q[0], q[1], q[2], q[3]);
}
/* CUDA's __ldcg (cache global, not L1) on a float: hipRTC declares it only for __half and __half2. The callers read the
   other blocks' partial sums after __threadfence(), so the load must see the device's writes: a relaxed agent-scope
   atomic load (not cached in the CU's L1). */
static __device__ __forceinline__ float __ldcg(const float* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#endif

/* cards before sm_61 (Maxwell sm_50/52, Pascal sm_60, Kepler sm_35/37) have no dp4a instruction: the same sum as
   four signed byte products (exact, so the output is the same bits as on the dp4a cards) */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
static __device__ __forceinline__ int xg_dp4a(int a, int b, int c) {
    return c + (a << 24 >> 24) * (b << 24 >> 24) + (a << 16 >> 24) * (b << 16 >> 24) + (a << 8 >> 24) * (b << 8 >> 24)
             + (a >> 24) * (b >> 24);
}
#define __dp4a xg_dp4a
#endif

#include "nbq_grids.h"
#include "moeaccel.cuh"

#if QX_HIP
static __device__ __forceinline__ float h2f(unsigned short h) {
    return (float)__builtin_bit_cast(_Float16, h);                    /* exact */
}
static __device__ __forceinline__ float f2h2f(float x) {       /* round to fp16 (nearest even) and back */
    return (float)(_Float16)x;                                  /* v_cvt_f16_f32: the mode's nearest even */
}
#else
static __device__ __forceinline__ float h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
static __device__ __forceinline__ float f2h2f(float x) {       /* round to fp16 (nearest even) and back */
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h2f(h);
}
#endif

enum { T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ1_S = 19, T_IQ1_M = 29 };
enum { T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ3_XXS = 18, T_IQ4_NL = 20,
       T_IQ3_S = 21, T_IQ2_S = 22, T_IQ4_XS = 23, T_BF16 = 30, T_Q2_0 = 42, T_Q8R = 108 };
#define PB 8
#define DTOK 16

__constant__ int8_t c_lv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static __device__ __forceinline__ float f16(const uint8_t* p) { return h2f((unsigned short)(p[0] | (p[1] << 8))); }
static __device__ __forceinline__ uint32_t u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static __device__ __forceinline__ int pack4(uint32_t mag, int sg) {     /* 4 magnitude bytes, 4 sign bits */
    uint32_t out = 0;
    for (int k = 0; k < 4; k++) {
        int v = (int)((mag >> (8 * k)) & 255);
        if ((sg >> k) & 1) v = -v;
        out |= (uint32_t)(uint8_t)(int8_t)v << (8 * k);
    }
    return (int)out;
}

/* bytes and values of a block of the formats */
static __device__ int blk_vals(int ty) {
    switch (ty) {
    case T_F32: case T_F16: case T_BF16: return 1;
    case T_Q8_0: case T_IQ4_NL: case T_Q8R: return 32;
    case T_Q2_0: return 64;
    default: return 256;
    }
}
static __device__ int blk_bytes(int ty) {
    switch (ty) {
    case T_F32: return 4; case T_F16: case T_BF16: return 2;
    case T_Q8_0: case T_Q8R: return 34; case T_IQ4_NL: return 18; case T_Q2_0: return 18;
    case T_Q3_K: return 110; case T_Q4_K: return 144; case T_Q5_K: return 176; case T_Q6_K: return 210;
    case T_IQ3_XXS: return 98; case T_IQ3_S: return 110; case T_IQ2_S: return 82; case T_IQ4_XS: return 136;
    case T_IQ2_XXS: return 66; case T_IQ2_XS: return 74; case T_IQ1_S: return 50; case T_IQ1_M: return 56;
    }
    return 0;
}

/* Q3_K: 6-bit scale s (0 .. 15) of the 12 scale bytes: the low 4 bits in byte s % 8 (s >= 8: its high nibble), the
   high 2 bits in byte 8 + s % 4 at bit 2 * (s / 4) */
static __device__ __forceinline__ int q3k_scale(const uint8_t* sc, int s) {
    return ((sc[s & 7] >> (4 * (s >> 3))) & 15) | (((sc[8 + (s & 3)] >> (2 * (s >> 2))) & 3) << 4);
}
/* the codes of values 4i .. 4i + 3 of 32-value sub-block j of block b (expert formats), with m and dw (qx_cpu.c) */
static __device__ __forceinline__ int codes4(int ty, const uint8_t* b, int j, int i, int* m, float* dw) {
    switch (ty) {
    case T_IQ2_XXS: {
        const int l = i >> 1;
        const uint32_t aux = u32(b + 6 + 8 * j);
        const uint64_t g = nbq_iq2xxs_grid[b[2 + 8 * j + l]];
        *m = 2 * (int)(aux >> 28) + 1;
        *dw = __fmul_rn(f16(b), 0.125f);
        return pack4((uint32_t)(g >> (32 * (i & 1))), nbq_ksigns_iq2xs[(aux >> (7 * l)) & 127] >> (4 * (i & 1)));
    }
    case T_IQ2_XS: {
        const int l = i >> 1, sc = b[66 + j], w = b[2 + 8 * j + 2 * l] | (b[3 + 8 * j + 2 * l] << 8);
        const uint64_t g = nbq_iq2xs_grid[w & 511];
        *m = i < 4 ? 2 * (sc & 15) + 1 : 2 * (sc >> 4) + 1;
        *dw = __fmul_rn(f16(b), 0.125f);
        return pack4((uint32_t)(g >> (32 * (i & 1))), nbq_ksigns_iq2xs[w >> 9] >> (4 * (i & 1)));
    }
    case T_IQ1_S: {                                      /* f16 d, qs[32], qh[8] u16: 4x3-bit high idx, 3-bit scale, 1-bit delta sign */
        const int l = i >> 1;
        const int qh = b[34 + 2 * j] | (b[35 + 2 * j] << 8);
        const uint64_t g = nbq_iq1s_grid[b[2 + 4 * j + l] | (((qh >> (3 * l)) & 7) << 8)];
        const int dl = (qh & 0x8000) ? -1 : 1;
        *m = 2 * ((qh >> 12) & 7) + 1;
        *dw = __fmul_rn(f16(b), 0.125f);
        uint32_t out = 0;
        for (int k = 0; k < 4; k++) {
            const int v = 8 * (int)(int8_t)(uint8_t)(g >> (8 * (4 * (i & 1) + k))) + dl;
            out |= (uint32_t)(uint8_t)(int8_t)v << (8 * k);
        }
        return (int)out;
    }
    case T_IQ1_M: {                                      /* codes 8 g + 8 delta = 8 g +- 1, dw = d / 8 (d spread over the scale words) */
        const int l = i >> 1, qh = b[32 + 2 * j + (l >> 1)];
        const uint64_t g = nbq_iq1s_grid[b[4 * j + l] | ((qh << (8 - 4 * (l & 1))) & 0x700)];
        const int dl = (qh >> (3 + 4 * (l & 1))) & 1 ? -1 : 1;
        const int w0 = b[48] | (b[49] << 8), w1 = b[50] | (b[51] << 8), w2 = b[52] | (b[53] << 8), w3 = b[54] | (b[55] << 8);
        const int sw = b[48 + 2 * (j >> 1)] | (b[49 + 2 * (j >> 1)] << 8), sh = 6 * (j & 1) + (i >= 4 ? 3 : 0);
        *m = 2 * ((sw >> sh) & 7) + 1;
        *dw = __fmul_rn(h2f((unsigned short)((w0 >> 12) | ((w1 >> 8) & 0xF0) | ((w2 >> 4) & 0xF00) | (w3 & 0xF000))), 0.125f);
        uint32_t out = 0;
        for (int k = 0; k < 4; k++) {
            const int v = 8 * (int)(int8_t)(uint8_t)(g >> (8 * (4 * (i & 1) + k))) + dl;
            out |= (uint32_t)(uint8_t)(int8_t)v << (8 * k);
        }
        return (int)out;
    }
    case T_IQ2_S: {
        const int l = i >> 1, qh = b[66 + j], sc = b[74 + j];
        const uint64_t g = nbq_iq2s_grid[b[2 + 4 * j + l] | (((qh >> (2 * l)) & 3) << 8)];
        *m = i < 4 ? 2 * (sc & 15) + 1 : 2 * (sc >> 4) + 1;
        *dw = __fmul_rn(f16(b), 0.125f);
        return pack4((uint32_t)(g >> (32 * (i & 1))), b[34 + 4 * j + l] >> (4 * (i & 1)));
    }
    case T_IQ3_XXS: {
        const uint32_t aux = u32(b + 66 + 4 * j);
        const int s7 = (aux >> (7 * (i >> 1))) & 127, sg = s7 | ((__popc(s7) & 1) << 7);
        *m = 2 * (int)(aux >> 28) + 1;
        *dw = __fmul_rn(f16(b), 0.25f);
        return pack4(nbq_iq3xxs_grid[b[2 + 8 * j + i]], sg >> (4 * (i & 1)));
    }
    case T_IQ3_S: {
        const int idx = b[2 + 8 * j + i] | (((b[66 + j] >> i) & 1) << 8);
        *m = 2 * ((b[106 + (j >> 1)] >> (4 * (j & 1))) & 15) + 1;
        *dw = f16(b);
        return pack4(nbq_iq3s_grid[idx], b[74 + 4 * j + (i >> 1)] >> (4 * (i & 1)));
    }
    case T_IQ4_XS: case T_IQ4_NL: {
        const uint8_t* q = ty == T_IQ4_XS ? b + 8 + 16 * j : b + 2;
        uint32_t out = 0;
        for (int k = 0; k < 4; k++) {
            const int byte = q[4 * (i & 3) + k], v = i < 4 ? byte & 15 : byte >> 4;
            out |= (uint32_t)(uint8_t)c_lv4[v] << (8 * k);
        }
        if (ty == T_IQ4_XS) {
            const int sh = b[2] | (b[3] << 8);
            *m = (((b[4 + j / 2] >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4)) - 32;
        } else
            *m = 1;
        *dw = f16(b);
        return (int)out;
    }
    case T_Q3_K: {         /* hmask [32], qs [64], 12 bytes of 6-bit scales, d: codes (q | h << 2) - 4, scale - 32 per 16 */
        const uint32_t lo = (u32(b + 32 + 32 * (j >> 2) + 4 * i) >> (2 * (j & 3))) & 0x03030303u;
        const uint32_t hb = ((u32(b + 4 * i) >> j) & 0x01010101u) << 2;
        *m = q3k_scale(b + 96, 2 * j + (i >= 4)) - 32;
        *dw = f16(b + 108);
        return (int)__vsub4(lo | hb, 0x04040404u);
    }
    case T_Q6_K: {                                        /* (q - 32) codes, an int8 scale per 16 values, d */
        const int n = j >> 2, p = j & 3;
        const uint32_t lo = u32(b + 64 * n + ((p & 1) ? 32 : 0) + 4 * i);
        const uint32_t nib = ((p & 2) ? (lo >> 4) : lo) & 0x0F0F0F0Fu;
        const uint32_t hb = (u32(b + 128 + 32 * n + 4 * i) >> (2 * p)) & 0x03030303u;
        *m = (int)(int8_t)b[192 + 8 * n + 2 * p + (i >= 4)];
        *dw = f16(b + 208);
        return (int)__vsub4(nib | (hb << 4), 0x20202020u);
    }
    default: {                                            /* Q2_0 */
        const int byte = b[2 + 8 * j + i];
        uint32_t out = 0;
        for (int k = 0; k < 4; k++) out |= (uint32_t)(uint8_t)(int8_t)(((byte >> (2 * k)) & 3) - 1) << (8 * k);
        *m = 1; *dw = f16(b);
        return (int)out;
    }
    }
}

/* qx_expf of qx_cpu.c, with the same operations */
static __device__ __forceinline__ float qx_expf(float x) {
    x = fminf(fmaxf(x, -88.f), 88.f);
    const float n = rintf(__fmul_rn(x, 1.44269504f));
    float r = __fadd_rn(x, -__fmul_rn(n, 0.693145752f));
    r = __fadd_rn(r, -__fmul_rn(n, 1.42860677e-06f));
    float p = 1.98412698e-4f;
    p = __fadd_rn(__fmul_rn(p, r), 1.38888889e-3f);
    p = __fadd_rn(__fmul_rn(p, r), 8.33333333e-3f);
    p = __fadd_rn(__fmul_rn(p, r), 4.16666667e-2f);
    p = __fadd_rn(__fmul_rn(p, r), 1.66666667e-1f);
    p = __fadd_rn(__fmul_rn(p, r), 0.5f);
    p = __fadd_rn(__fmul_rn(p, r), 1.f);
    p = __fadd_rn(__fmul_rn(p, r), 1.f);
    return ldexpf(p, (int)n);
}

/* ---------------------------------------------------------------- activations */
extern "C" __global__ void k_quant(const float* x, long long nblk, int8_t* q, float* d) {
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    const float* xb = x + 32 * b;
    float amax = 0.f;
    for (int k = 0; k < 32; k++) { const float a = fabsf(xb[k]); if (a > amax) amax = a; }
    d[b] = f2h2f(__fdiv_rn(amax, 127.f));
    const float id = amax != 0.f ? __fdiv_rn(127.f, amax) : 0.f;
    for (int k = 0; k < 32; k++) q[32 * b + k] = (int8_t)rintf(__fmul_rn(xb[k], id));
}

/* the expert input x in blocks of 256 values with one scale (qx_cpu.c qx_quant256) */
/* blocks of ab values (64: the down input on the DN64 path, item G) with k_quant256's steps */
extern "C" __global__ void k_quant_ab(const float* x, long long nblk, int8_t* q, float* d, int ab) {
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    const float* xb = x + ab * b;
    float amax = 0.f;
    for (int k = 0; k < ab; k++) { const float a = fabsf(xb[k]); if (a > amax) amax = a; }
    d[b] = f2h2f(__fdiv_rn(amax, 127.f));
    const float id = amax != 0.f ? __fdiv_rn(127.f, amax) : 0.f;
    for (int k = 0; k < ab; k++) q[ab * b + k] = (int8_t)rintf(__fmul_rn(xb[k], id));
}
static __device__ __forceinline__ float qx_silu_product(float gate, float up) {
    return __fmul_rn(__fdiv_rn(gate, __fadd_rn(1.f, qx_expf(-gate))), up);
}
static __device__ __forceinline__ float qx_situ_product(float gate, float up) {
    const float sig = __fdiv_rn(1.f, __fadd_rn(1.f, qx_expf(-gate)));
    const float act = __fmul_rn(__fmul_rn(4.f, tanhf(__fdiv_rn(gate, 4.f))), sig);
    const float upv = __fmul_rn(25.f, tanhf(__fdiv_rn(up, 25.f)));
    return __fmul_rn(act, upv);
}

/* One warp per block of ab values. Each lane reads i, i + 32, ... and uses the same scale and rounding as
   k_quant_ab. The optional SiLU epilogue keeps the FP32 product in registers until quantization. */
template<bool SwiGLU>
static __device__ __forceinline__ void quantize_warp(const float* x, const float* up, long long nblk,
                                                     int8_t* q, float* d, int ab) {
    const long long b = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, per = ab >> 5;
    if (b >= nblk) return;
    const float* xb = x + ab * b;
    float v[8];
    float amax = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++)
        if (k < per) {
            const int column = lane + 32 * k;
            v[k] = SwiGLU ? qx_silu_product(xb[column], up[ab * b + column]) : xb[column];
            const float magnitude = fabsf(v[k]);
            if (magnitude > amax) amax = magnitude;
        }
#pragma unroll
    for (int o = 16; o; o >>= 1) { const float a = __shfl_xor_sync(0xffffffffu, amax, o); if (a > amax) amax = a; }
    if (lane == 0) d[b] = f2h2f(__fdiv_rn(amax, 127.f));
    const float id = amax != 0.f ? __fdiv_rn(127.f, amax) : 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++)
        if (k < per) q[ab * b + lane + 32 * k] = (int8_t)rintf(__fmul_rn(v[k], id));
}
extern "C" __global__ void k_quant_w(const float* x, long long nblk, int8_t* q, float* d, int ab) {
    quantize_warp<false>(x, nullptr, nblk, q, d, ab);
}
extern "C" __global__ void k_silu_quant_w(const float* gate, const float* up, long long nblk,
                                           int8_t* q, float* d, int ab) {
    quantize_warp<true>(gate, up, nblk, q, d, ab);
}
extern "C" __global__ void k_quant256(const float* x, long long nblk, int8_t* q, float* d) {
    const long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    const float* xb = x + 256 * b;
    float amax = 0.f;
    for (int k = 0; k < 256; k++) { const float a = fabsf(xb[k]); if (a > amax) amax = a; }
    d[b] = f2h2f(__fdiv_rn(amax, 127.f));
    const float id = amax != 0.f ? __fdiv_rn(127.f, amax) : 0.f;
    for (int k = 0; k < 256; k++) q[256 * b + k] = (int8_t)rintf(__fmul_rn(xb[k], id));
}

/* ---------------------------------------------------------------- routed experts */
/* one row of one expert for np <= PB pairs, by the 8 threads of a group (lane = threadIdx.x & 7); lane 0 gets the
   results */
static __device__ __forceinline__ void row_dot(int ty, const uint8_t* row, int ncols, int np, const int8_t* const* xq,
                                               const float* const* xd, float* res) {
    const int lane = threadIdx.x & 7, per = blk_vals(ty), bytes = blk_bytes(ty), sub = per / 32;
    float A[PB];
    for (int p = 0; p < PB; p++) A[p] = 0.f;
    for (int blk = 0; blk < ncols / 32; blk++) {
        int m; float dw;
        const int c = codes4(ty, row + (size_t)(blk / sub) * bytes, blk % sub, lane, &m, &dw);
        for (int p = 0; p < np; p++) {
            const int L = __dp4a(c, *(const int*)(xq[p] + 32 * blk + 4 * lane), 0);
            const float s = __fmul_rn(dw, xd[p][blk]);
            A[p] = __fadd_rn(A[p], __fmul_rn((float)(L * m), s));
        }
    }
    const unsigned mask = __activemask();
    const int base = (threadIdx.x & 31) & ~7;
    for (int p = 0; p < np; p++) {
        float v[8];
        for (int i = 0; i < 8; i++) v[i] = __shfl_sync(mask, A[p], base + i);
        res[p] = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[4]), __fadd_rn(v[2], v[6])),
                           __fadd_rn(__fadd_rn(v[1], v[5]), __fadd_rn(v[3], v[7])));
    }
}

/* two rows (r0, r1: same format and width) for one activation vector, interleaved block by block: the same
   operations per row as row_dot, so the same bits, with two independent chains in flight */
static __device__ __forceinline__ void row_dot2(int ty, const uint8_t* row0, const uint8_t* row1, int ncols,
                                                const int8_t* xq, const float* xd, float* res0, float* res1) {
    const int lane = threadIdx.x & 7, per = blk_vals(ty), bytes = blk_bytes(ty), sub = per / 32;
    float A0 = 0.f, A1 = 0.f;
    for (int blk = 0; blk < ncols / 32; blk++) {
        int m0, m1; float dw0, dw1;
        const int c0 = codes4(ty, row0 + (size_t)(blk / sub) * bytes, blk % sub, lane, &m0, &dw0);
        const int c1 = codes4(ty, row1 + (size_t)(blk / sub) * bytes, blk % sub, lane, &m1, &dw1);
        const int xv = *(const int*)(xq + 32 * blk + 4 * lane);
        const float dx = xd[blk];
        const int L0 = __dp4a(c0, xv, 0), L1 = __dp4a(c1, xv, 0);
        A0 = __fadd_rn(A0, __fmul_rn((float)(L0 * m0), __fmul_rn(dw0, dx)));
        A1 = __fadd_rn(A1, __fmul_rn((float)(L1 * m1), __fmul_rn(dw1, dx)));
    }
    const unsigned mask = __activemask();
    const int base = (threadIdx.x & 31) & ~7;
    float v[8];
    for (int i = 0; i < 8; i++) v[i] = __shfl_sync(mask, A0, base + i);
    *res0 = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[4]), __fadd_rn(v[2], v[6])),
                      __fadd_rn(__fadd_rn(v[1], v[5]), __fadd_rn(v[3], v[7])));
    for (int i = 0; i < 8; i++) v[i] = __shfl_sync(mask, A1, base + i);
    *res1 = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[4]), __fadd_rn(v[2], v[6])),
                      __fadd_rn(__fadd_rn(v[1], v[5]), __fadd_rn(v[3], v[7])));
}

/* gate/up rows on 256-value activation blocks (qx_cpu.c qx_row_dot256_n): per weight block, the integer sum of
   its sub-blocks (each lane's dp4a products times m, then the 8 lanes summed: exact, any order), then
   A = A + (float)I * (dw * xs[block * per / 256]). Every lane ends with the same A. */
static __device__ __forceinline__ int lane_isum(int v) {
    v += __shfl_xor_sync(__activemask(), v, 1);
    v += __shfl_xor_sync(__activemask(), v, 2);
    v += __shfl_xor_sync(__activemask(), v, 4);
    return v;
}
/* ---- K-quant experts (Q4_K, Q5_K: qwen35moe files). A 256-value block holds d, dmin (fp16), 8 six-bit sub-scales sc
   and mins mn (one each per 32 values) and 4-bit (Q5_K: 5-bit) codes q >= 0: w = d * sc * q - dmin * mn. With the
   block's activations x (int8, one scale dx per 256 values) the block's dot product is two exact integer sums,
     I = sum_j sc_j * sum(q * x),   N = sum_j mn_j * sum(x),
   then two float steps: A = A + (float)I * (d * dx);  A = A - (float)N * (dmin * dx). qx_cpu.c does the same. */
static __device__ __forceinline__ bool kq(int ty) { return ty == T_Q4_K || ty == T_Q5_K; }
/* codes of values 4i .. 4i + 3 of sub-block j (as 4 bytes, each 0 .. 31) and the sub-block's sc and mn */
static __device__ __forceinline__ int kq_codes4(int ty, const uint8_t* b, int j, int i, int* sc, int* mn) {
    const int k = j & 3, u = j >> 2;
    const int x = b[4 + k], y = b[4 + k + 4], z = b[4 + k + 8];
    *sc = ((u ? z : x) & 15) | ((x >> (2 * u)) & 48);
    *mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
    const uint32_t w = u32(b + (ty == T_Q4_K ? 16 : 48) + 32 * (j >> 1) + 4 * i);
    uint32_t q = ((j & 1) ? (w >> 4) : w) & 0x0F0F0F0Fu;
    if (ty == T_Q5_K) q |= ((u32(b + 16 + 4 * i) >> j) & 0x01010101u) << 4;
    return (int)q;
}
static __device__ __forceinline__ void row_dot256_kq(int ty, const uint8_t* row, int ncols, int np,
                                                     const int8_t* const* xq, const float* const* xs, float* res) {
    const int lane = threadIdx.x & 7, bytes = blk_bytes(ty);
    float A[PB];
    for (int p = 0; p < PB; p++) A[p] = 0.f;
    for (int bk = 0; bk < ncols / 256; bk++) {
        const uint8_t* b = row + (size_t)bk * bytes;
        int I[PB], N[PB];
        for (int p = 0; p < PB; p++) I[p] = N[p] = 0;
        for (int j = 0; j < 8; j++) {
            int sc, mn;
            const int c = kq_codes4(ty, b, j, lane, &sc, &mn);
            const int off = 32 * (bk * 8 + j) + 4 * lane;
            for (int p = 0; p < np; p++) {
                const int xv = *(const int*)(xq[p] + off);
                I[p] += __dp4a(c, xv, 0) * sc;
                N[p] += __dp4a(0x01010101, xv, 0) * mn;
            }
        }
        const float d = f16(b), dm = f16(b + 2);
        for (int p = 0; p < np; p++) {
            const float dx = xs[p][bk];
            A[p] = __fadd_rn(A[p], __fmul_rn((float)lane_isum(I[p]), __fmul_rn(d, dx)));
            A[p] = __fsub_rn(A[p], __fmul_rn((float)lane_isum(N[p]), __fmul_rn(dm, dx)));
        }
    }
    for (int p = 0; p < np; p++) res[p] = A[p];
}
static __device__ __forceinline__ void row_dot256(int ty, const uint8_t* row, int ncols, int np, const int8_t* const* xq,
                                                  const float* const* xs, float* res, int ab = 256) {
    if (kq(ty)) { row_dot256_kq(ty, row, ncols, np, xq, xs, res); return; }
    const int lane = threadIdx.x & 7, per = blk_vals(ty), bytes = blk_bytes(ty), sub = per / 32;
    float A[PB];
    for (int p = 0; p < PB; p++) A[p] = 0.f;
    for (int bk = 0; bk < ncols / per; bk++) {
        int I[PB];
        for (int p = 0; p < PB; p++) I[p] = 0;
        float dw = 0.f;
        for (int j = 0; j < sub; j++) {
            int m;
            const int c = codes4(ty, row + (size_t)bk * bytes, j, lane, &m, &dw);
            const int off = 32 * (bk * sub + j) + 4 * lane;
            for (int p = 0; p < np; p++) I[p] += __dp4a(c, *(const int*)(xq[p] + off), 0) * m;
        }
        const int xb = bk * per / ab;
        for (int p = 0; p < np; p++)
            A[p] = __fadd_rn(A[p], __fmul_rn((float)lane_isum(I[p]), __fmul_rn(dw, xs[p][xb])));
    }
    for (int p = 0; p < np; p++) res[p] = A[p];
}
/* two rows for one activation vector (the decode slots): the same steps per row */
static __device__ __forceinline__ void row_dot2_256(int ty, const uint8_t* row0, const uint8_t* row1, int ncols,
                                                    const int8_t* xq, const float* xs, float* res0, float* res1,
                                                    int ab = 256) {
    if (kq(ty)) {                                         /* two rows: the steps of row_dot256_kq per row */
        const int8_t* q1[1] = {xq};
        const float* s1[1] = {xs};
        row_dot256_kq(ty, row0, ncols, 1, q1, s1, res0);
        row_dot256_kq(ty, row1, ncols, 1, q1, s1, res1);
        return;
    }
    const int lane = threadIdx.x & 7, per = blk_vals(ty), bytes = blk_bytes(ty), sub = per / 32;
    float A0 = 0.f, A1 = 0.f;
    for (int bk = 0; bk < ncols / per; bk++) {
        int I0 = 0, I1 = 0;
        float dw0 = 0.f, dw1 = 0.f;
        for (int j = 0; j < sub; j++) {
            int m0, m1;
            const int c0 = codes4(ty, row0 + (size_t)bk * bytes, j, lane, &m0, &dw0);
            const int c1 = codes4(ty, row1 + (size_t)bk * bytes, j, lane, &m1, &dw1);
            const int xv = *(const int*)(xq + 32 * (bk * sub + j) + 4 * lane);
            I0 += __dp4a(c0, xv, 0) * m0;
            I1 += __dp4a(c1, xv, 0) * m1;
        }
        const float dx = xs[bk * per / ab];
        A0 = __fadd_rn(A0, __fmul_rn((float)lane_isum(I0), __fmul_rn(dw0, dx)));
        A1 = __fadd_rn(A1, __fmul_rn((float)lane_isum(I1), __fmul_rn(dw1, dx)));
    }
    *res0 = A0;
    *res1 = A1;
}

/* the pairs of one call: union expert u has pairs [pstart[u], pstart[u + 1]); pair p is (ptok[p], pslot[p]);
   mats[3u + 0/1/2] = gate/up/down of the expert (row-major blocks as in the file) */
extern "C" __global__ void k_gate_up(int ty, int K, int F, const uint8_t* const* mats, const int* pstart, const int* ptok,
                          const int8_t* xq, const float* xd, float* h) {
    const int u = blockIdx.y, r = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    if (r >= F) return;
    const long long rb = (long long)(K / blk_vals(ty)) * blk_bytes(ty);
    const uint8_t* gr = mats[3 * u] + r * rb;
    const uint8_t* ur = mats[3 * u + 1] + r * rb;
    for (int p0 = pstart[u]; p0 < pstart[u + 1]; p0 += PB) {
        const int np = min(PB, pstart[u + 1] - p0);
        const int8_t* q[PB]; const float* d[PB];
        for (int i = 0; i < np; i++) { const int t = ptok[p0 + i]; q[i] = xq + (size_t)t * K; d[i] = xd + (size_t)t * (K / 256); }
        float g[PB], v[PB];
        row_dot256(ty, gr, K, np, q, d, g);
        row_dot256(ty, ur, K, np, q, d, v);
        if ((threadIdx.x & 7) == 0)
            for (int i = 0; i < np; i++) {
                const float sl = __fdiv_rn(g[i], __fadd_rn(1.f, qx_expf(-g[i])));
                h[(size_t)(p0 + i) * F + r] = __fmul_rn(sl, v[i]);
            }
    }
}

/* down rows; the value of pair p goes to parts[(ptok[p] * nsel + pslot[p]) * K + r] */
/* dab: the down input's activation block (32: per 32-value sub-block float steps; 64: the DN64 path, integer sums
   per weight block and one float step, as gate/up on 256) */
extern "C" __global__ void k_down(int ty, int K, int F, int nsel, const uint8_t* const* mats, const int* pstart, const int* ptok,
                       const int* pslot, const int8_t* hq, const float* hd, float* parts, int dab) {
    const int u = blockIdx.y, r = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    if (r >= K) return;
    const long long rb = (long long)(F / blk_vals(ty)) * blk_bytes(ty);
    const uint8_t* dr = mats[3 * u + 2] + r * rb;
    for (int p0 = pstart[u]; p0 < pstart[u + 1]; p0 += PB) {
        const int np = min(PB, pstart[u + 1] - p0);
        const int8_t* q[PB]; const float* d[PB];
        for (int i = 0; i < np; i++) { q[i] = hq + (size_t)(p0 + i) * F; d[i] = hd + (size_t)(p0 + i) * (F / dab); }
        float v[PB];
        if (dab >= 64) row_dot256(ty, dr, F, np, q, d, v, dab);
        else row_dot(ty, dr, F, np, q, d, v);
        if ((threadIdx.x & 7) == 0)
            for (int i = 0; i < np; i++) parts[((size_t)ptok[p0 + i] * nsel + pslot[p0 + i]) * K + r] = v[i];
    }
}

/* Inkling-2-Mini GSQ prefill MoE: per-expert pointer table (VRAM or mapped pinned host) + SiTU activation,
   consuming inkling2_gpu.cu's bucket arrays (uniq_e, u_off, tok_idx, tok_slot, uniq_n) with zero host sync. */
extern "C" __global__ void k_gate_up_ik_situ(int ty, int K, int F, const uint8_t* const* ptrs, const int* uniq_e,
                                             const int* u_off, const int* tok_idx, const int* uniq_n,
                                             const int8_t* xq, const float* xd, float* h) {
    const int u = blockIdx.y, r = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    if (u >= *uniq_n || r >= F) return;
    const uint8_t* base = ptrs[uniq_e[u]];
    if (!base) return;
    const long long rb = (long long)(K / blk_vals(ty)) * blk_bytes(ty);
    const uint8_t* gr = base + (size_t)r * rb;
    const uint8_t* ur = base + (size_t)(F + r) * rb;
    for (int p0 = u_off[u]; p0 < u_off[u + 1]; p0 += PB) {
        const int np = min(PB, u_off[u + 1] - p0);
        const int8_t* q[PB]; const float* d[PB];
        for (int i = 0; i < np; i++) { const int t = tok_idx[p0 + i]; q[i] = xq + (size_t)t * K; d[i] = xd + (size_t)t * (K / 256); }
        float g[PB], v[PB];
        row_dot256(ty, gr, K, np, q, d, g);
        row_dot256(ty, ur, K, np, q, d, v);
        if ((threadIdx.x & 7) == 0)
            for (int i = 0; i < np; i++)
                h[(size_t)(p0 + i) * F + r] = qx_situ_product(g[i], v[i]);
    }
}

extern "C" __global__ void k_down_ik(int ty, int K, int F, int nsel, const uint8_t* const* ptrs, const int* uniq_e,
                                     const int* u_off, const int* tok_idx, const int* tok_slot, const int* uniq_n,
                                     const int8_t* hq, const float* hd, float* parts, int dab) {
    const int u = blockIdx.y, r = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    if (u >= *uniq_n || r >= K) return;
    const uint8_t* base = ptrs[uniq_e[u]];
    if (!base) return;
    const long long rb = (long long)(F / blk_vals(ty)) * blk_bytes(ty);
    const uint8_t* dr = base + (size_t)r * rb;
    for (int p0 = u_off[u]; p0 < u_off[u + 1]; p0 += PB) {
        const int np = min(PB, u_off[u + 1] - p0);
        const int8_t* q[PB]; const float* d[PB];
        for (int i = 0; i < np; i++) { q[i] = hq + (size_t)(p0 + i) * F; d[i] = hd + (size_t)(p0 + i) * (F / dab); }
        float v[PB];
        if (dab >= 64) row_dot256(ty, dr, F, np, q, d, v, dab);
        else row_dot(ty, dr, F, np, q, d, v);
        if ((threadIdx.x & 7) == 0)
            for (int i = 0; i < np; i++) parts[((size_t)tok_idx[p0 + i] * nsel + tok_slot[p0 + i]) * K + r] = v[i];
    }
}

extern "C" __global__ void k_combine(int T, int nsel, int K, const float* w, const float* parts, float* out) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * K) return;
    const int t = (int)(i / K), c = (int)(i % K);
    float acc = 0.f;
    for (int s = 0; s < nsel; s++) acc = __fadd_rn(acc, __fmul_rn(w[t * nsel + s], parts[((size_t)t * nsel + s) * K + c]));
    out[i] = acc;
}

/* ---------------------------------------------------------------- one-token decode, slot by slot */
/* For a decode step (one token): slot s of the router's picks reads expert idx[s]; if slotmap[idx[s]] >= 0 the
   expert is on this card, at hot + slot * rowbytes (gate | up | down); otherwise the block exits (the CPU computes
   it). No host work: the picks stay on the card. Same arithmetic as k_gate_up / k_down. */
static __device__ __forceinline__ bool qx_in_slot_range(int slot, int first, int end) {
    return (unsigned)(slot - first) < (unsigned)(end - first);
}

extern "C" __global__ void k_gate_up_slots(int ty, int K, int F, const int* idx, const int* slotmap, const uint8_t* hot,
                                           long long rowbytes, const int8_t* xq, const float* xd, float* h,
                                           int tok_nsel, int min_slot, int end_slot) {
    /* slot s belongs to token s / tok_nsel (several tokens: the verify window); its input row is that token's */
    const int s = blockIdx.y, r = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    xq += (size_t)(s / tok_nsel) * K;
    xd += (size_t)(s / tok_nsel) * (K / 256);
    const int sl = slotmap[idx[s]];
    if (!qx_in_slot_range(sl, min_slot, end_slot) || r >= F) return;
    const long long rb = (long long)(K / blk_vals(ty)) * blk_bytes(ty);
    const uint8_t* base = hot + (size_t)sl * rowbytes;
    float g, v;
    row_dot2_256(ty, base + r * rb, base + (size_t)F * rb + r * rb, K, xq, xd, &g, &v);
    if ((threadIdx.x & 7) == 0) {
        const float sl_ = __fdiv_rn(g, __fadd_rn(1.f, qx_expf(-g)));
        h[(size_t)s * F + r] = __fmul_rn(sl_, v);
    }
}
extern "C" __global__ void k_down_slots(int tyg, int ty, int K, int F, const int* idx, const int* slotmap,
                                        const uint8_t* hot, long long rowbytes, const int8_t* hq, const float* hd,
                                        float* parts, int dab, int min_slot, int end_slot) {
    /* each group of 8 threads does rows r and r + K / 2 together; dab as in k_down */
    const int s = blockIdx.y, r = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8, half = K / 2;
    const int sl = slotmap[idx[s]];
    if (!qx_in_slot_range(sl, min_slot, end_slot) || r >= half) return;
    const long long rbg = (long long)(K / blk_vals(tyg)) * blk_bytes(tyg);
    const long long rb = (long long)(F / blk_vals(ty)) * blk_bytes(ty);
    const uint8_t* dn = hot + (size_t)sl * rowbytes + 2 * (size_t)F * rbg;
    float v0, v1;
    if (dab >= 64)
        row_dot2_256(ty, dn + r * rb, dn + (size_t)(r + half) * rb, F, hq + (size_t)s * F, hd + (size_t)s * (F / dab),
                     &v0, &v1, dab);
    else
        row_dot2(ty, dn + r * rb, dn + (size_t)(r + half) * rb, F, hq + (size_t)s * F, hd + (size_t)s * (F / 32), &v0, &v1);
    if ((threadIdx.x & 7) == 0) {
        parts[(size_t)s * K + r] = v0;
        parts[(size_t)s * K + r + half] = v1;
    }
}
/* out[c] = sum over slots in order of w[s] * (the card's row if the expert is here, else the CPU's row) */
extern "C" __global__ void k_combine_sel(int nsel, int K, const float* w, const int* idx, const int* slotmap,
                                         const float* hotp, const float* coldp, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    float acc = 0.f;
    for (int s = 0; s < nsel; s++) {
        const float v = slotmap[idx[s]] >= 0 ? hotp[(size_t)s * K + c] : coldp[(size_t)s * K + c];
        acc = __fadd_rn(acc, __fmul_rn(w[s], v));
    }
    out[c] = acc;
}

/* KINDI_QXG_COLDSUM: out[c] = (sum over the card's slots in order of w * value) + coldsum[c], where coldsum is the
   CPU's sum over its slots in order (one row crosses the link instead of one per CPU slot). Deterministic, but the
   bits then depend on the placement (which slots are on the card). */
extern "C" __global__ void k_combine_hot(int nsel, int K, const float* w, const int* idx, const int* slotmap,
                                         const float* hotp, const float* coldsum, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    float acc = 0.f;
    for (int s = 0; s < nsel; s++)
        if (slotmap[idx[s]] >= 0) acc = __fadd_rn(acc, __fmul_rn(w[s], hotp[(size_t)s * K + c]));
    out[c] = __fadd_rn(acc, coldsum[c]);
}

/* ---------------------------------------------------------------- dense weights */
/* value v (0 .. 31) of 32-value block blk of a row, fp32 (the formulas of qwen4exp_quant.py) */
static __device__ __forceinline__ float deq(int ty, const uint8_t* row, int blk, int v) {
    switch (ty) {
    case T_F32: return ((const float*)row)[32 * blk + v];
    case T_F16: return h2f(((const uint16_t*)row)[32 * blk + v]);
    case T_BF16: return __uint_as_float((uint32_t)((const uint16_t*)row)[32 * blk + v] << 16);
    case T_Q8_0: { const uint8_t* b = row + 34 * blk; return f16(b) * (float)(int8_t)b[2 + v]; }
    case T_Q8R: {               /* Q8_0 regrouped (q4perf): per 8 blocks their 256 int8 values, then their 8 scales */
        const uint8_t* b = row + 272 * (blk >> 3);
        return f16(b + 256 + 2 * (blk & 7)) * (float)(int8_t)b[32 * (blk & 7) + v];
    }
    case T_Q2_0: {
        const uint8_t* b = row + 18 * (blk >> 1);
        const int i = 32 * (blk & 1) + v;
        return f16(b) * (float)(((b[2 + i / 4] >> (2 * (i % 4))) & 3) - 1);
    }
    case T_Q4_K: case T_Q5_K: {
        const uint8_t* b = row + (size_t)(blk >> 3) * (ty == T_Q4_K ? 144 : 176);
        const int j = blk & 7, k = j & 3, u = j >> 2;
        const int x = b[4 + k], y = b[4 + k + 4], z = b[4 + k + 8];
        const int sc = ((u ? z : x) & 15) | ((x >> (2 * u)) & 48);
        const int mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
        const uint8_t* qs = b + (ty == T_Q4_K ? 16 : 48) + 32 * (j >> 1);
        int q = (j & 1) ? qs[v] >> 4 : qs[v] & 15;
        if (ty == T_Q5_K) q |= ((b[16 + v] >> j) & 1) << 4;
        return f16(b) * (float)sc * (float)q - f16(b + 2) * (float)mn;
    }
    case T_Q6_K: {
        const uint8_t* b = row + (size_t)(blk >> 3) * 210;
        const int n = (blk & 7) >> 2, p = blk & 3;
        const uint8_t* ql = b + 64 * n; const uint8_t* qh = b + 128 + 32 * n;
        const int lo = (p & 1) ? ql[32 + v] : ql[v];
        const int q = ((p & 2) ? lo >> 4 : lo & 15) | (((qh[v] >> (2 * p)) & 3) << 4);
        const float s = (float)(int8_t)b[192 + 8 * n + 2 * p + (v >= 16)];
        return f16(b + 208) * s * (float)(q - 32);
    }
    default: {                                            /* the expert formats: the code times m times dw */
        const int per = blk_vals(ty), sub = per / 32;
        int m; float dw;
        const int c = codes4(ty, row + (size_t)(blk / sub) * blk_bytes(ty), blk % sub, v >> 2, &m, &dw);
        return dw * (float)m * (float)(int8_t)(c >> (8 * (v & 3)));
    }
    }
}

/* Y[t][r] = sum_c W[r][c] X[t][c], t < T <= DTOK. A block of 8 warps holds 8 / split rows; the split warps of a row
   take its 32-value blocks in turn (split 8 for matrices with few rows and long rows), and their sums are added in
   warp order, so the result does not depend on the timing. */
extern "C" __global__ void k_dense(int ty, const uint8_t* W, int rows, int cols, long long rb, const float* X, int T,
                                   float* Y, int ldy, int split) {
    __shared__ float part[8][DTOK];
    const int warp = threadIdx.x / 32, v = threadIdx.x & 31, rpb = 8 / split;
    const int r = blockIdx.x * rpb + warp / split, ws = warp % split;
    float acc[DTOK];
    for (int t = 0; t < DTOK; t++) acc[t] = 0.f;
    if (r < rows) {
        const uint8_t* row = W + (size_t)r * rb;
        for (int blk = ws; blk < cols / 32; blk += split) {
            const float w = deq(ty, row, blk, v);
            for (int t = 0; t < T; t++) acc[t] += w * X[(size_t)t * cols + 32 * blk + v];
        }
    }
    for (int t = 0; t < T; t++) {
        float x = acc[t];
        for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        if (v == 0) part[warp][t] = x;
    }
    __syncthreads();
    if (r < rows && ws == 0 && v < T) {
        float x = 0.f;
        for (int k = 0; k < split; k++) x += part[warp + k][v];
        Y[(size_t)v * ldy + r] = x;
    }
}

/* One token: y[r] = sum_c W[r][c] x[c]. One warp per row (split > 1: that many warps per row, summed in warp
   order); lane l takes the 32-value sub-blocks l, l + 32, ... of its part of the row, decodes each one with its scale
   read once, and adds its 32 products in order; the lanes are summed by a shuffle tree. */
static __device__ __forceinline__ float sub_dot(int ty, const uint8_t* row, int blk, const float* x) {
    float acc = 0.f;
    switch (ty) {
    case T_BF16: {
        const uint16_t* w = (const uint16_t*)row + 32 * blk;
        for (int v = 0; v < 32; v++) acc += __uint_as_float((uint32_t)w[v] << 16) * x[v];
        return acc;
    }
    case T_F16: {
        const uint16_t* w = (const uint16_t*)row + 32 * blk;
        for (int v = 0; v < 32; v++) acc += h2f(w[v]) * x[v];
        return acc;
    }
    case T_F32: {
        const float* w = (const float*)row + 32 * blk;
        for (int v = 0; v < 32; v++) acc += w[v] * x[v];
        return acc;
    }
    case T_Q8_0: {
        const uint8_t* b = row + 34 * blk;
        for (int v = 0; v < 32; v++) acc += (float)(int8_t)b[2 + v] * x[v];
        return f16(b) * acc;
    }
    case T_IQ4_NL: {
        const uint8_t* b = row + 18 * blk;
        for (int v = 0; v < 16; v++) acc += (float)c_lv4[b[2 + v] & 15] * x[v] + (float)c_lv4[b[2 + v] >> 4] * x[v + 16];
        return f16(b) * acc;
    }
    case T_IQ4_XS: {
        const uint8_t* b = row + (size_t)(blk >> 3) * 136;
        const int j = blk & 7, sh = b[2] | (b[3] << 8);
        const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4);
        const uint8_t* q = b + 8 + 16 * j;
        for (int v = 0; v < 16; v++) acc += (float)c_lv4[q[v] & 15] * x[v] + (float)c_lv4[q[v] >> 4] * x[v + 16];
        return f16(b) * (float)(ls - 32) * acc;
    }
    case T_Q4_K: case T_Q5_K: {
        const uint8_t* b = row + (size_t)(blk >> 3) * (ty == T_Q4_K ? 144 : 176);
        const int j = blk & 7, k = j & 3, u = j >> 2;
        const int xx = b[4 + k], y = b[4 + k + 4], z = b[4 + k + 8];
        const int sc = ((u ? z : xx) & 15) | ((xx >> (2 * u)) & 48);
        const int mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
        const uint8_t* qs = b + (ty == T_Q4_K ? 16 : 48) + 32 * (j >> 1);
        float xs = 0.f;
        for (int v = 0; v < 32; v++) {
            int q = (j & 1) ? qs[v] >> 4 : qs[v] & 15;
            if (ty == T_Q5_K) q |= ((b[16 + v] >> j) & 1) << 4;
            acc += (float)q * x[v];
            xs += x[v];
        }
        return f16(b) * (float)sc * acc - f16(b + 2) * (float)mn * xs;
    }
    case T_Q6_K: {
        const uint8_t* b = row + (size_t)(blk >> 3) * 210;
        const int n = (blk & 7) >> 2, p = blk & 3;
        const uint8_t* ql = b + 64 * n + ((p & 1) ? 32 : 0);
        const uint8_t* qh = b + 128 + 32 * n;
        float a0 = 0.f, a1 = 0.f;
        for (int v = 0; v < 32; v++) {
            const int q = ((p & 2) ? ql[v] >> 4 : ql[v] & 15) | (((qh[v] >> (2 * p)) & 3) << 4);
            if (v < 16) a0 += (float)(q - 32) * x[v]; else a1 += (float)(q - 32) * x[v];
        }
        const float d = f16(b + 208);
        return d * (float)(int8_t)b[192 + 8 * n + 2 * p] * a0 + d * (float)(int8_t)b[192 + 8 * n + 2 * p + 1] * a1;
    }
    default: {
        for (int v = 0; v < 32; v++) acc += deq(ty, row, blk, v) * x[v];
        return acc;
    }
    }
}

extern "C" __global__ void k_dense1(int ty, const uint8_t* W, int rows, int cols, long long rb, const float* X,
                                    float* Y, int split) {
    __shared__ float part[8];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, rpb = 8 / split;
    const int r = blockIdx.x * rpb + warp / split, ws = warp % split;
    float acc = 0.f;
    if (r < rows) {
        const uint8_t* row = W + (size_t)r * rb;
        for (int blk = ws * 32 + lane; blk < cols / 32; blk += 32 * split) acc += sub_dot(ty, row, blk, X + 32 * blk);
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (r < rows && ws == 0 && lane == 0) {
        float x = 0.f;
        for (int k = 0; k < split; k++) x += part[warp + k];
        Y[r] = x;
    }
}

/* 8 bytes at p (any alignment) as two words, from aligned 32-bit loads and a funnel shift (the quant blocks of the
   file are only 2-byte aligned, so vector loads are not allowed; single-byte loads cost 8 instructions). May read up
   to 3 bytes past p + 8, inside the same allocation. */
static __device__ __forceinline__ uint2 ld8(const uint8_t* p) {
    const size_t a = (size_t)p;
    const uint32_t* w = (const uint32_t*)(a & ~(size_t)3);
    const int sh = (int)(a & 3) * 8;
    const uint32_t w0 = w[0], w1 = w[1], w2 = sh ? w[2] : 0u;
    uint2 r;
    r.x = __funnelshift_r(w0, w1, sh);
    r.y = __funnelshift_r(w1, w2, sh);
    return r;
}
static __device__ __forceinline__ int byte_of(uint2 v, int k) { return (int)(((k < 4 ? v.x : v.y) >> (8 * (k & 3))) & 255); }

/* One token, coalesced: a warp step covers 8 sub-blocks of 32 values (one 256-value superblock, or 8 blocks of the
   32-value formats); lane l decodes the 8 values 8 (l & 3) .. + 7 of sub-block (l >> 2), so neighbouring lanes read
   neighbouring bytes. Returns the sum over those 8 values of w * x. */
/* small non-negative ints to float without the I2F unit (a quarter of the FMA rate on sm_86): 2^23 + q has q in
   its mantissa, so (2^23 + q) - (2^23 + off) = q - off exactly (|q|, off < 2^22): the same floats as (float)(q - off).
   KINDI_QXG_I2F=0 (XG_I2F 0): the plain conversions (A/B). */
#ifndef XG_I2F
#define XG_I2F 1
#endif
#if XG_I2F
#define QX_UF(q, off) __fsub_rn(__int_as_float(0x4B000000 | (int)(q)), 8388608.f + (float)(off))
#define QX_SF8(b) __fsub_rn(__int_as_float(0x4B000000 | (int)((b) ^ 0x80u)), 8388736.f)
#else
#define QX_UF(q, off) ((float)((int)(q) - (off)))
#define QX_SF8(b) ((float)(int8_t)(b))
#endif
/* byte k of a packed word of small ints q as the float q - off, exactly: PRMT builds 0x4B0000qq (2^23 + q), then
   one subtraction (the same value as QX_UF(q, off) / (float)(q - off)) */
static __device__ __forceinline__ float kq_f(uint32_t w, int k, float off) {
    return __fsub_rn(__int_as_float(__byte_perm(w, 0x4B000000u, 0x7440u | k)), 8388608.f + off);
}
/* the 16 IQ4 levels as int8 bytes in 4 words (xg_lv4's table) */
static __device__ __forceinline__ uint32_t kq_lv4(uint32_t nb) {
    uint32_t t[4];
#pragma unroll
    for (int k = 0; k < 4; k++)
        t[k] = (uint32_t)(uint8_t)c_lv4[4 * k] | ((uint32_t)(uint8_t)c_lv4[4 * k + 1] << 8) |
               ((uint32_t)(uint8_t)c_lv4[4 * k + 2] << 16) | ((uint32_t)(uint8_t)c_lv4[4 * k + 3] << 24);
    uint32_t u = nb & 0x07070707u;
    u |= u >> 4;
    const uint32_t sel = (u & 0xFFu) | ((u >> 8) & 0xFF00u);
    const uint32_t lo = __byte_perm(t[0], t[1], sel), hi = __byte_perm(t[2], t[3], sel);
    const uint32_t mk = ((nb >> 3) & 0x01010101u) * 255u;
    return (lo & ~mk) | (hi & mk);
}
static __device__ __forceinline__ float dot8(int ty, const uint8_t* row, int j, int part, const float* x,
                                             const float* lv) {
    const float4 xa = *(const float4*)x, xb = *(const float4*)(x + 4);
    const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    float acc = 0.f;
    switch (ty) {
    case T_BF16: {
        const uint4 w = *(const uint4*)((const uint16_t*)row + 32 * j + 8 * part);
        const uint32_t u[4] = {w.x, w.y, w.z, w.w};
        for (int k = 0; k < 4; k++) {
            acc += __uint_as_float(u[k] << 16) * xv[2 * k];
            acc += __uint_as_float(u[k] & 0xffff0000u) * xv[2 * k + 1];
        }
        return acc;
    }
    case T_Q8_0: {
        const uint8_t* b = row + 34 * j;
        const uint2 q = ld8(b + 2 + 8 * part);
        const uint32_t q0 = q.x ^ 0x80808080u, q1 = q.y ^ 0x80808080u;      /* int8 + 128 */
#pragma unroll
        for (int k = 0; k < 4; k++) acc += kq_f(q0, k, 128.f) * xv[k];
#pragma unroll
        for (int k = 0; k < 4; k++) acc += kq_f(q1, k, 128.f) * xv[4 + k];
        return __fmul_rn(f16(b), acc);       /* not fused with the caller's add (item 9: same bits as before) */
    }
    case T_IQ4_NL: {
        const uint2 q = ld8(row + 18 * j + 2 + 8 * (part & 1));
        const int sh4 = part < 2 ? 0 : 4;
        const uint32_t v0 = kq_lv4((q.x >> sh4) & 0x0F0F0F0Fu) ^ 0x80808080u, v1 = kq_lv4((q.y >> sh4) & 0x0F0F0F0Fu) ^ 0x80808080u;
#pragma unroll
        for (int k = 0; k < 4; k++) acc += kq_f(v0, k, 128.f) * xv[k];
#pragma unroll
        for (int k = 0; k < 4; k++) acc += kq_f(v1, k, 128.f) * xv[4 + k];
        return __fmul_rn(f16(row + 18 * j), acc);
    }
    case T_IQ4_XS: {
        const uint8_t* b = row + (size_t)(j >> 3) * 136;
        const int jj = j & 7, sh = b[2] | (b[3] << 8);
        const int ls = ((b[4 + jj / 2] >> (4 * (jj & 1))) & 15) | (((sh >> (2 * jj)) & 3) << 4);
        const uint2 q = ld8(b + 8 + 16 * jj + 8 * (part & 1));
        const int sh4 = part < 2 ? 0 : 4;
        const uint32_t v0 = kq_lv4((q.x >> sh4) & 0x0F0F0F0Fu) ^ 0x80808080u, v1 = kq_lv4((q.y >> sh4) & 0x0F0F0F0Fu) ^ 0x80808080u;
#pragma unroll
        for (int k = 0; k < 4; k++) acc += kq_f(v0, k, 128.f) * xv[k];
#pragma unroll
        for (int k = 0; k < 4; k++) acc += kq_f(v1, k, 128.f) * xv[4 + k];
        return __fmul_rn(f16(b) * (float)(ls - 32), acc);
    }
    case T_Q4_K: case T_Q5_K: {
        const uint8_t* b = row + (size_t)(j >> 3) * (ty == T_Q4_K ? 144 : 176);
        const int jj = j & 7, k4 = jj & 3, u = jj >> 2;
        const int xx = b[4 + k4], y = b[4 + k4 + 4], z = b[4 + k4 + 8];
        const int sc = ((u ? z : xx) & 15) | ((xx >> (2 * u)) & 48);
        const int mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
        const uint2 qv = ld8(b + (ty == T_Q4_K ? 16 : 48) + 32 * (jj >> 1) + 8 * part);
        const uint2 hv = ty == T_Q5_K ? ld8(b + 16 + 8 * part) : make_uint2(0u, 0u);
        const int sh4 = (jj & 1) ? 4 : 0;
        float xs = 0.f;
        uint32_t q0 = (qv.x >> sh4) & 0x0F0F0F0Fu, q1 = (qv.y >> sh4) & 0x0F0F0F0Fu;
        if (ty == T_Q5_K) { q0 |= ((hv.x >> jj) & 0x01010101u) << 4; q1 |= ((hv.y >> jj) & 0x01010101u) << 4; }
#pragma unroll
        for (int k = 0; k < 8; k++) {
            acc += kq_f(k < 4 ? q0 : q1, k & 3, 0.f) * xv[k];
            xs += xv[k];
        }
        return f16(b) * (float)sc * acc - f16(b + 2) * (float)mn * xs;
    }
    case T_Q6_K: {
        const uint8_t* b = row + (size_t)(j >> 3) * 210;
        const int jj = j & 7, n = jj >> 2, p = jj & 3;
        const uint2 lv8 = ld8(b + 64 * n + ((p & 1) ? 32 : 0) + 8 * part);
        const uint2 hv8 = ld8(b + 128 + 32 * n + 8 * part);
        const int sh4 = (p & 2) ? 4 : 0;
        const uint32_t q0 = ((lv8.x >> sh4) & 0x0F0F0F0Fu) | (((hv8.x >> (2 * p)) & 0x03030303u) << 4);
        const uint32_t q1 = ((lv8.y >> sh4) & 0x0F0F0F0Fu) | (((hv8.y >> (2 * p)) & 0x03030303u) << 4);
#pragma unroll
        for (int k = 0; k < 8; k++) acc += kq_f(k < 4 ? q0 : q1, k & 3, 32.f) * xv[k];
        return __fmul_rn(f16(b + 208) * (float)(int8_t)b[192 + 8 * n + 2 * p + (part >> 1)], acc);
    }
    default:
        for (int k = 0; k < 8; k++) acc += deq(ty, row, j, 8 * part + k) * xv[k];
        return acc;
    }
}

/* item 9: the body above inlined once per dense weight type (the type a constant: its decode without the switch,
   unrolled); the same operations in the same order, so the same bits */
#define DENSE_TYPES(F) F(T_Q6_K) F(T_Q4_K) F(T_Q5_K) F(T_IQ4_XS) F(T_BF16) F(T_Q8_0) F(T_IQ4_NL)

__device__ int qx_q6pf = 1;
__device__ int qx_d8pf = 1;
#ifndef XG_D8MINB
#define XG_D8MINB 1
#endif
static __device__ __forceinline__ void dense8_body_any(int ty, const uint8_t* W, int rows, int cols, long long rb,
                                                   const float* X, float* Y, int split, int bid) {
    __shared__ float part_[8];
    __shared__ float lv[16];                 /* the IQ4 levels: lanes index them at random (constant memory would
                                                serialize) */
    if (threadIdx.x < 16) lv[threadIdx.x] = (float)c_lv4[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, rpb = 8 / split;
    const int r = bid * rpb + warp / split, ws = warp % split;
    const int nsub = cols / 32;
    float acc = 0.f;
    if (r < rows && ty == T_Q6_K && qx_q6pf) {
        /* Q6_K, the next step's bytes loaded before this step's arithmetic (dot8's operations, in its order) */
        const uint8_t* row = W + (size_t)r * rb;
        const int pt = lane & 3;
        int j = 8 * ws + (lane >> 2);
        uint2 la = make_uint2(0u, 0u), ha = make_uint2(0u, 0u);
        int sa = 0, da = 0;
        float4 xa = make_float4(0.f, 0.f, 0.f, 0.f), xb = xa;
#define Q6_LOAD(J, L, Hh, S, D, XA, XB) do {                                                                                   const uint8_t* b_ = row + (size_t)((J) >> 3) * 210;                                                                const int jj_ = (J) & 7, n_ = jj_ >> 2, p_ = jj_ & 3;                                                              L = ld8(b_ + 64 * n_ + ((p_ & 1) ? 32 : 0) + 8 * pt);                                                              Hh = ld8(b_ + 128 + 32 * n_ + 8 * pt);                                                                             S = (int)(int8_t)b_[192 + 8 * n_ + 2 * p_ + (pt >> 1)];                                                            D = b_[208] | (b_[209] << 8);                                                                                      XA = *(const float4*)(X + 32 * (J) + 8 * pt); XB = *(const float4*)(X + 32 * (J) + 8 * pt + 4);                } while (0)
        if (j < nsub) Q6_LOAD(j, la, ha, sa, da, xa, xb);
        for (; j < nsub; j += 8 * split) {
            const int jn = j + 8 * split;
            uint2 lb = la, hb = ha;
            int sb = sa, db = da;
            float4 ya = xa, yb = xb;
            if (jn < nsub) Q6_LOAD(jn, lb, hb, sb, db, ya, yb);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const int p = (j & 7) & 3, sh4 = (p & 2) ? 4 : 0;
            float a = 0.f;
            for (int k = 0; k < 8; k++) {
                const int q = ((byte_of(la, k) >> sh4) & 15) | (((byte_of(ha, k) >> (2 * p)) & 3) << 4);
                a += QX_UF(q, 32) * xv[k];
            }
            acc += __fmul_rn(h2f((unsigned short)da) * (float)sa, a);
            la = lb; ha = hb; sa = sb; da = db; xa = ya; xb = yb;
        }
#undef Q6_LOAD
    } else if (r < rows && qx_d8pf) {
        /* two steps at a time: both steps' loads are issued before either's arithmetic (the second step's index is
           clamped to a valid one when it is past the end and its result is then not added); the sums are added in
           step order, so the same bits */
        const uint8_t* row = W + (size_t)r * rb;
        const int pt = lane & 3;
        for (int j0 = 8 * ws; j0 < nsub; j0 += 16 * split) {
            const int ja = j0 + (lane >> 2), jb0 = ja + 8 * split;
            const int jb = jb0 < nsub ? jb0 : (ja < nsub ? ja : 0);
            const int jac = ja < nsub ? ja : 0;
            const float ra = dot8(ty, row, jac, pt, X + 32 * jac + 8 * pt, lv);
            const float rb_ = dot8(ty, row, jb, pt, X + 32 * jb + 8 * pt, lv);
            if (ja < nsub) acc += ra;
            if (jb0 < nsub) acc += rb_;
        }
    } else if (r < rows) {
        const uint8_t* row = W + (size_t)r * rb;
        for (int j0 = 8 * ws; j0 < nsub; j0 += 8 * split) {
            const int j = j0 + (lane >> 2), pt = lane & 3;
            if (j < nsub) acc += dot8(ty, row, j, pt, X + 32 * j + 8 * pt, lv);
        }
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) part_[warp] = acc;
    __syncthreads();
    if (r < rows && ws == 0 && lane == 0) {
        float x = 0.f;
        for (int k = 0; k < split; k++) x += part_[warp + k];
        Y[r] = x;
    }
}
static __device__ __forceinline__ void dense8_body(int ty, const uint8_t* W, int rows, int cols, long long rb, const float* X, float* Y, int split, int bid) {
    switch (ty) {
#define DT_C(TYC) case TYC: dense8_body_any(TYC, W, rows, cols, rb, X, Y, split, bid); return;
    DENSE_TYPES(DT_C)
#undef DT_C
    default: dense8_body_any(ty, W, rows, cols, rb, X, Y, split, bid);
    }
}

#ifndef XG_IDENSE
#define XG_IDENSE 0
#endif
/* the one-token kernels' body: k_dense8's (float), or with KINDI_QXG_IDENSE the window kernels' with one row a warp
   (integer products of the 8-bit inputs: the same bits as every window size) */
static __device__ void dense8_body1(int ty, const uint8_t* W, int rows, int cols, long long rb, const float* X,
                                    const int8_t* XQ, float* Y, int split, int bid);
extern "C" __global__ void __launch_bounds__(256, XG_D8MINB) k_dense8(int ty, const uint8_t* W, int rows, int cols, long long rb, const float* X,
                                    float* Y, int split, const int8_t* XQ) {
    dense8_body1(ty, W, rows, cols, rb, X, XQ, Y, split, blockIdx.x);
}

/* dot8 for T tokens (x of token t at x + t * ldx): the 8 weights decoded once, then for each token the products
   and the final scaling written exactly as in dot8, so each token's value has dot8's bits */
/* the 8 weights of part `part` of 32-value sub-block j, as floats, with their scaling: kind 0: w; 1: s1 * w;
   2: s1 * w - s2 (K-quants with a minimum); 3: bf16 pairs (w). Shared by dot8T and the tensor-core path. */
static __device__ __forceinline__ void decode8(int ty, const uint8_t* row, int j, int part, const float* lv, float* w,
                                               float* s1o, float* s2o, int* kindo) {
    float s1 = 1.f, s2 = 0.f;
    int kind = 0;
    switch (ty) {
    case T_BF16: {
        const uint4 q = *(const uint4*)((const uint16_t*)row + 32 * j + 8 * part);
        const uint32_t u[4] = {q.x, q.y, q.z, q.w};
        for (int k = 0; k < 4; k++) { w[2 * k] = __uint_as_float(u[k] << 16); w[2 * k + 1] = __uint_as_float(u[k] & 0xffff0000u); }
        kind = 3;
        break;
    }
    case T_Q8_0: {
        const uint8_t* b = row + 34 * j;
        const uint2 q = ld8(b + 2 + 8 * part);
        const uint32_t q0 = q.x ^ 0x80808080u, q1 = q.y ^ 0x80808080u;
#pragma unroll
        for (int k = 0; k < 4; k++) { w[k] = kq_f(q0, k, 128.f); w[4 + k] = kq_f(q1, k, 128.f); }
        s1 = f16(b); kind = 1;
        break;
    }
    case T_IQ4_NL: {
        const uint2 q = ld8(row + 18 * j + 2 + 8 * (part & 1));
        const int sh4 = part < 2 ? 0 : 4;
        for (int k = 0; k < 8; k++) w[k] = lv[(byte_of(q, k) >> sh4) & 15];
        s1 = f16(row + 18 * j); kind = 1;
        break;
    }
    case T_IQ4_XS: {
        const uint8_t* b = row + (size_t)(j >> 3) * 136;
        const int jj = j & 7, sh = b[2] | (b[3] << 8);
        const int ls = ((b[4 + jj / 2] >> (4 * (jj & 1))) & 15) | (((sh >> (2 * jj)) & 3) << 4);
        const uint2 q = ld8(b + 8 + 16 * jj + 8 * (part & 1));
        const int sh4 = part < 2 ? 0 : 4;
        for (int k = 0; k < 8; k++) w[k] = lv[(byte_of(q, k) >> sh4) & 15];
        s1 = f16(b) * (float)(ls - 32); kind = 1;
        break;
    }
    case T_Q4_K: case T_Q5_K: {
        const uint8_t* b = row + (size_t)(j >> 3) * (ty == T_Q4_K ? 144 : 176);
        const int jj = j & 7, k4 = jj & 3, u = jj >> 2;
        const int xx = b[4 + k4], y = b[4 + k4 + 4], z = b[4 + k4 + 8];
        const int sc = ((u ? z : xx) & 15) | ((xx >> (2 * u)) & 48);
        const int mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
        const uint2 qv = ld8(b + (ty == T_Q4_K ? 16 : 48) + 32 * (jj >> 1) + 8 * part);
        const uint2 hv = ty == T_Q5_K ? ld8(b + 16 + 8 * part) : make_uint2(0u, 0u);
        const int sh4 = (jj & 1) ? 4 : 0;
        uint32_t q0 = (qv.x >> sh4) & 0x0F0F0F0Fu, q1 = (qv.y >> sh4) & 0x0F0F0F0Fu;
        if (ty == T_Q5_K) { q0 |= ((hv.x >> jj) & 0x01010101u) << 4; q1 |= ((hv.y >> jj) & 0x01010101u) << 4; }
#pragma unroll
        for (int k = 0; k < 4; k++) { w[k] = kq_f(q0, k, 0.f); w[4 + k] = kq_f(q1, k, 0.f); }
        s1 = f16(b) * (float)sc; s2 = f16(b + 2) * (float)mn; kind = 2;
        break;
    }
    case T_Q6_K: {
        const uint8_t* b = row + (size_t)(j >> 3) * 210;
        const int jj = j & 7, n = jj >> 2, p = jj & 3;
        const uint2 lv8 = ld8(b + 64 * n + ((p & 1) ? 32 : 0) + 8 * part);
        const uint2 hv8 = ld8(b + 128 + 32 * n + 8 * part);
        const int sh4 = (p & 2) ? 4 : 0;
        const uint32_t q0 = ((lv8.x >> sh4) & 0x0F0F0F0Fu) | (((hv8.x >> (2 * p)) & 0x03030303u) << 4);
        const uint32_t q1 = ((lv8.y >> sh4) & 0x0F0F0F0Fu) | (((hv8.y >> (2 * p)) & 0x03030303u) << 4);
#pragma unroll
        for (int k = 0; k < 4; k++) { w[k] = kq_f(q0, k, 32.f); w[4 + k] = kq_f(q1, k, 32.f); }
        s1 = f16(b + 208) * (float)(int8_t)b[192 + 8 * n + 2 * p + (part >> 1)]; kind = 1;
        break;
    }
    default:
        for (int k = 0; k < 8; k++) w[k] = deq(ty, row, j, 8 * part + k);
        kind = 0;
        break;
    }
    *s1o = s1; *s2o = s2; *kindo = kind;
}

static __device__ __forceinline__ void dot8T(int ty, const uint8_t* row, int j, int part, const float* x, int ldx,
                                             int T, const float* lv, float* accT) {
    float w[8];
    float s1, s2;
    int kind;
    decode8(ty, row, j, part, lv, w, &s1, &s2, &kind);
    for (int t = 0; t < T; t++) {
        const float4 xa = *(const float4*)(x + (size_t)t * ldx), xb = *(const float4*)(x + (size_t)t * ldx + 4);
        const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float acc = 0.f, r;
        if (kind == 3) {
            for (int k = 0; k < 4; k++) { acc += w[2 * k] * xv[2 * k]; acc += w[2 * k + 1] * xv[2 * k + 1]; }
            r = acc;
        } else if (kind == 2) {
            float xs = 0.f;
            for (int k = 0; k < 8; k++) { acc += w[k] * xv[k]; xs += xv[k]; }
            r = s1 * acc - s2 * xs;
        } else {
            for (int k = 0; k < 8; k++) acc += w[k] * xv[k];
            r = kind == 1 ? __fmul_rn(s1, acc) : acc;     /* not fused with the add below (item 9) */
        }
        accT[t] += r;
    }
}

/* ---------------------------------------------------------------- dense products on tensor cores (sm_80+)
   Y [T][ldy] = X [T][cols] W^T for T <= 8 tokens: a block of 4 warps takes 64 rows; per chunk of up to 256 columns
   each warp decodes its 16 rows (decode8) into fp16 in shared memory, the T inputs are staged in fp16 (columns past
   T are zeros), and mma.m16n8k16 (fp16 in, fp32 accumulate) runs over the chunk. A token's column never mixes with
   the others, so one token alone and the same token in a window give the same bits. */
#define TC_CH 64                               /* columns per step of a warp */
#define TC_LDW (TC_CH + 8)                      /* row stride in halves (padding: fewer bank conflicts) */
#define TC_WARPS 8                              /* warps per block: the columns are split among them */
static __device__ __forceinline__ unsigned short f2h_bits(float f) {
#if QX_HIP
    return __builtin_bit_cast(unsigned short, (_Float16)f);
#else
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
#endif
}
/* a block takes 16 rows; its 8 warps take the column steps w, w + 8, ... (each warp's own buffers, no block sync in
   the loop); each step: the warp decodes its 16 x 64 weights (decode8) and the T x 64 inputs into fp16 in shared
   memory, then 4 mma.m16n8k16 (fp16 in, fp32 accumulate). At the end the 8 warps' partial sums are added in warp
   order (a fixed order: the result does not depend on timing or on the other tokens). */
static __device__ __forceinline__ void dense_tc_body_any(int ty, const uint8_t* W, int rows, int cols, long long rb,
                                                     const float* X, int ldx, int T, float* Y, int ldy, int bid) {
    __shared__ __align__(16) unsigned short wh[TC_WARPS][16 * TC_LDW];
    __shared__ __align__(16) unsigned short xh[TC_WARPS][8 * TC_LDW];
    __shared__ float red[TC_WARPS][32][4];
    __shared__ float lv[16];
    if (threadIdx.x < 16) lv[threadIdx.x] = (float)c_lv4[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = bid * 16;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    unsigned short* wr = wh[warp];
    unsigned short* xr = xh[warp];
    const int ar = lane >> 2, ac = (lane & 3) * 2;
    for (int i = T * TC_LDW + lane; i < 8 * TC_LDW; i += 32) xr[i] = 0;   /* the token columns past T: zeros */
    for (int c0 = warp * TC_CH; c0 < cols; c0 += TC_WARPS * TC_CH) {
        const int kc = min(TC_CH, cols - c0);
        __syncwarp();
        for (int i = lane; i < T * kc; i += 32) {
            const int t = i / kc, k = i % kc;
            xr[t * TC_LDW + k] = f2h_bits(X[(size_t)t * ldx + c0 + k]);
        }
        const int ng = kc / 8;
        for (int u = lane; u < 16 * ng; u += 32) {
            const int rr = u / ng, g = u % ng, r = r0 + rr;
            unsigned short* o = wr + rr * TC_LDW + 8 * g;
            if (r < rows) {
                const int v0 = c0 + 8 * g;
                float w[8], s1, s2;
                int kind;
                decode8(ty, W + (size_t)r * rb, v0 >> 5, (v0 >> 3) & 3, lv, w, &s1, &s2, &kind);
                unsigned pk[4];
                for (int k = 0; k < 4; k++) {
                    const float v0 = kind == 1 ? s1 * w[2 * k] : kind == 2 ? s1 * w[2 * k] - s2 : w[2 * k];
                    const float v1 = kind == 1 ? s1 * w[2 * k + 1] : kind == 2 ? s1 * w[2 * k + 1] - s2 : w[2 * k + 1];
                    pk[k] = (unsigned)f2h_bits(v0) | ((unsigned)f2h_bits(v1) << 16);
                }
                *(uint4*)o = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            } else
                *(uint4*)o = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncwarp();
        for (int kk = 0; kk < kc; kk += 16) {
            const unsigned a0 = *(const unsigned*)(wr + ar * TC_LDW + kk + ac);
            const unsigned a1 = *(const unsigned*)(wr + (ar + 8) * TC_LDW + kk + ac);
            const unsigned a2 = *(const unsigned*)(wr + ar * TC_LDW + kk + ac + 8);
            const unsigned a3 = *(const unsigned*)(wr + (ar + 8) * TC_LDW + kk + ac + 8);
            const unsigned b0 = *(const unsigned*)(xr + ar * TC_LDW + kk + ac);
            const unsigned b1 = *(const unsigned*)(xr + ar * TC_LDW + kk + ac + 8);
#if __CUDA_ARCH__ >= 800
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                         "{%0,%1,%2,%3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
        }
    }
    for (int k = 0; k < 4; k++) red[warp][lane][k] = c[k];
    __syncthreads();
    if (warp == 0) {
        for (int k = 0; k < 4; k++) {
            float v = 0.f;
            for (int w2 = 0; w2 < TC_WARPS; w2++) v += red[w2][lane][k];
            c[k] = v;
        }
        const int ra = r0 + ar, n0 = ac;
        if (ra < rows) {
            if (n0 < T) Y[(size_t)n0 * ldy + ra] = c[0];
            if (n0 + 1 < T) Y[(size_t)(n0 + 1) * ldy + ra] = c[1];
        }
        if (ra + 8 < rows) {
            if (n0 < T) Y[(size_t)n0 * ldy + ra + 8] = c[2];
            if (n0 + 1 < T) Y[(size_t)(n0 + 1) * ldy + ra + 8] = c[3];
        }
    }
}
static __device__ __forceinline__ void dense_tc_body(int ty, const uint8_t* W, int rows, int cols, long long rb, const float* X, int ldx, int T, float* Y, int ldy, int bid) {
    switch (ty) {
#define DT_C(TYC) case TYC: dense_tc_body_any(TYC, W, rows, cols, rb, X, ldx, T, Y, ldy, bid); return;
    DENSE_TYPES(DT_C)
#undef DT_C
    default: dense_tc_body_any(ty, W, rows, cols, rb, X, ldx, T, Y, ldy, bid);
    }
}
extern "C" __global__ void k_dense_tc(int ty, const uint8_t* W, int rows, int cols, long long rb, const float* X,
                                      float* Y, int T) {
    dense_tc_body(ty, W, rows, cols, rb, X, cols, T, Y, rows, blockIdx.x);
}
/* several matrices of the same input in one launch: desc as k_dense8m (W, Y, row bytes, type, rows, cols, -,
   first block) */
extern "C" __global__ void k_dense_tcm(const long long* desc, int nm, const float* X, int T) {
    int i = 0;
    while (i + 1 < nm && (long long)blockIdx.x >= desc[(i + 1) * 8 + 7]) i++;
    const long long* d = desc + i * 8;
    dense_tc_body((int)d[3], (const uint8_t*)d[0], (int)d[4], (int)d[5], d[2], X, (int)d[5], T, (float*)d[1],
                  (int)d[4], (int)(blockIdx.x - d[7]));
}

/* dense8_body for T <= 8 tokens at once (X [T][cols], Y [T][ldy]): each token's row result goes through exactly
   the operations of dense8_body, in the same order, so it has the same bits as a one-token launch; the weights are
   read once for the T tokens (the multi-token verify window of the drafter) */
#define DT_MAX 5                                    /* k_dense8T / k_dense8mT: T <= 5 (the host sends 6-8 to the T2 kernels) */
static __device__ __forceinline__ void dense8_bodyT_any(int ty, const uint8_t* W, int rows, int cols, long long rb,
                                                    const float* X, float* Y, int ldy, int T, int split, int bid) {
    __shared__ float part_[DT_MAX][8];
    __shared__ float lv[16];
    if (threadIdx.x < 16) lv[threadIdx.x] = (float)c_lv4[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, rpb = 8 / split;
    const int r = bid * rpb + warp / split, ws = warp % split;
    const int nsub = cols / 32;
    float acc[DT_MAX];
    for (int t = 0; t < DT_MAX; t++) acc[t] = 0.f;
    if (r < rows) {
        const uint8_t* row = W + (size_t)r * rb;
        for (int j0 = 8 * ws; j0 < nsub; j0 += 8 * split) {
            const int j = j0 + (lane >> 2), pt = lane & 3;
            if (j < nsub) dot8T(ty, row, j, pt, X + 32 * j + 8 * pt, cols, T, lv, acc);
        }
    }
    for (int t = 0; t < T; t++) {
        float a = acc[t];
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) part_[t][warp] = a;
    }
    __syncthreads();
    if (r < rows && ws == 0 && lane == 0)
        for (int t = 0; t < T; t++) {
            float x = 0.f;
            for (int k = 0; k < split; k++) x += part_[t][warp + k];
            Y[(size_t)t * ldy + r] = x;
        }
}
static __device__ __forceinline__ void dense8_bodyT(int ty, const uint8_t* W, int rows, int cols, long long rb, const float* X, float* Y, int ldy, int T, int split, int bid) {
    switch (ty) {
#define DT_C(TYC) case TYC: dense8_bodyT_any(TYC, W, rows, cols, rb, X, Y, ldy, T, split, bid); return;
    DENSE_TYPES(DT_C)
#undef DT_C
    default: dense8_bodyT_any(ty, W, rows, cols, rb, X, Y, ldy, T, split, bid);
    }
}
extern "C" __global__ void k_dense8T(int ty, const uint8_t* W, int rows, int cols, long long rb, const float* X,
                                     float* Y, int split, int T) {
    dense8_bodyT(ty, W, rows, cols, rb, X, Y, rows, T, split, blockIdx.x);
}

/* several one-token products of the same input in one launch: desc holds 8 int64 per matrix (W, Y, row bytes,
   type, rows, cols, split, first block); the blocks of all matrices form one grid, so the small matrices run beside
   the big ones instead of one launch each */
extern "C" __global__ void __launch_bounds__(256, XG_D8MINB) k_dense8m(const long long* desc, int nm, const float* X,
                                                                        const int8_t* XQ) {
    int i = 0;
    while (i + 1 < nm && (long long)blockIdx.x >= desc[(i + 1) * 8 + 7]) i++;
    const long long* d = desc + i * 8;
    dense8_body1((int)d[3], (const uint8_t*)d[0], (int)d[4], (int)d[5], d[2], X, XQ, (float*)d[1], (int)d[6],
                 (int)(blockIdx.x - d[7]));
}
/* k_dense8m for T tokens (each output [T][rows] of its matrix) */
extern "C" __global__ void k_dense8mT(const long long* desc, int nm, const float* X, int T) {
    int i = 0;
    while (i + 1 < nm && (long long)blockIdx.x >= desc[(i + 1) * 8 + 7]) i++;
    const long long* d = desc + i * 8;
    dense8_bodyT((int)d[3], (const uint8_t*)d[0], (int)d[4], (int)d[5], d[2], X, (float*)d[1], (int)d[4], T,
                 (int)d[6], (int)(blockIdx.x - d[7]));
}

/* KINDI_QXG_D8T2 (default 1): k_dense8T / k_dense8mT with two rows a warp. The T tokens' 8 inputs of a step are
   loaded once for both rows (the inputs, not the weights, were most of the loads at T >= 2); each row goes through
   dot8T's operations in the same order and the same reductions, so every row keeps the bits of a one-token k_dense8
   launch. Rows per block: twice k_dense8's. */
#ifndef XG_RW
#define XG_RW 2
#endif
/* the raw bytes of one lane's 8 values of sub-block j (part pt) for the pipelined window path: kraw_fetch loads
   them, kraw_decode makes decode8's values, scales and kind from them (the same integer and float steps) */
struct KRaw { uint2 a, b; int c0, c1, c2, c3; };
static __device__ __forceinline__ void kraw_fetch(int ty, const uint8_t* row, int jb, int jj, int pt, KRaw& r) {
    /* jb: the superblock (the same for every lane of the warp), jj: the lane's sub-block in it (fixed for the loop) */
    if (ty == T_Q6_K) {
        /* a 210-byte block starts on a word or 2 bytes past one, and the lane's quants sit at multiples of 8 from its
           start: one word-aligned base and shift for the block, then read-only word loads (ld8's words and shifts) */
        const size_t a = (size_t)(row + (size_t)jb * 210);
        const int n = jj >> 2, p = jj & 3, sh = (int)(a & 2) * 8;
        const unsigned int* w = (const unsigned int*)(a & ~(size_t)3);
        const unsigned int* wl = w + 16 * n + ((p & 1) ? 8 : 0) + 2 * pt;
        const unsigned int* wh = w + 32 + 8 * n + 2 * pt;
        const unsigned int l0 = __ldg(wl), l1 = __ldg(wl + 1), l2 = sh ? __ldg(wl + 2) : 0u;
        const unsigned int h0 = __ldg(wh), h1 = __ldg(wh + 1), h2 = sh ? __ldg(wh + 2) : 0u;
        r.a.x = __funnelshift_r(l0, l1, sh); r.a.y = __funnelshift_r(l1, l2, sh);
        r.b.x = __funnelshift_r(h0, h1, sh); r.b.y = __funnelshift_r(h1, h2, sh);
        const uint8_t* b = (const uint8_t*)a;
        r.c0 = (int)__ldg((const signed char*)(b + 192 + 8 * n + 2 * p + (pt >> 1)));
        r.c1 = __ldg((const unsigned short*)(b + 208));    /* blocks and rows 2-byte aligned */
    } else if (ty == T_IQ4_XS) {
        /* every dense matrix is its own card allocation and an IQ4_XS row is a multiple of 136 bytes, so its blocks
           are 8-byte aligned: the 8-byte header in one load, the quants in one */
        const uint8_t* b = row + (size_t)jb * 136;
        const uint2 h = __ldg((const uint2*)b);
        r.a = __ldg((const uint2*)(b + 8 + 16 * jj + 8 * (pt & 1)));
        r.c0 = (h.y >> (8 * (jj >> 1))) & 255u;
        r.c1 = h.x >> 16;
        r.c2 = h.x & 0xFFFFu;
    } else {                                               /* Q4_K, Q5_K: 16-byte aligned blocks (144, 176) */
        const uint8_t* b = row + (size_t)jb * (ty == T_Q4_K ? 144 : 176);
        const int k4 = jj & 3;
        const uint4 h = __ldg((const uint4*)b);           /* d, dmin, the 12 scale bytes */
        r.c0 = (h.y >> (8 * k4)) & 255u; r.c1 = (h.z >> (8 * k4)) & 255u; r.c2 = (h.w >> (8 * k4)) & 255u;
        r.c3 = (int)h.x;
        r.a = __ldg((const uint2*)(b + (ty == T_Q4_K ? 16 : 48) + 32 * (jj >> 1) + 8 * pt));
        r.b = ty == T_Q5_K ? __ldg((const uint2*)(b + 16 + 8 * pt)) : make_uint2(0u, 0u);
    }
}
static __device__ __forceinline__ void kraw_decode(int ty, const KRaw& r, int jj, int pt, const float* lv, float* w,
                                                   float* s1o, float* s2o, int* kindo) {
    (void)lv;
    if (ty == T_Q6_K) {
        const int p = jj & 3, sh4 = (p & 2) ? 4 : 0;
        const uint32_t q0 = ((r.a.x >> sh4) & 0x0F0F0F0Fu) | (((r.b.x >> (2 * p)) & 0x03030303u) << 4);
        const uint32_t q1 = ((r.a.y >> sh4) & 0x0F0F0F0Fu) | (((r.b.y >> (2 * p)) & 0x03030303u) << 4);
#pragma unroll
        for (int k = 0; k < 4; k++) { w[k] = kq_f(q0, k, 32.f); w[4 + k] = kq_f(q1, k, 32.f); }
        *s1o = h2f((unsigned short)r.c1) * (float)r.c0; *s2o = 0.f; *kindo = 1;
    } else if (ty == T_IQ4_XS) {
        const int ls = ((r.c0 >> (4 * (jj & 1))) & 15) | (((r.c1 >> (2 * jj)) & 3) << 4);
        const int sh4 = pt < 2 ? 0 : 4;
        const uint32_t v0 = kq_lv4((r.a.x >> sh4) & 0x0F0F0F0Fu) ^ 0x80808080u;   /* level + 128 */
        const uint32_t v1 = kq_lv4((r.a.y >> sh4) & 0x0F0F0F0Fu) ^ 0x80808080u;
#pragma unroll
        for (int k = 0; k < 4; k++) { w[k] = kq_f(v0, k, 128.f); w[4 + k] = kq_f(v1, k, 128.f); }
        *s1o = h2f((unsigned short)r.c2) * (float)(ls - 32); *s2o = 0.f; *kindo = 1;
    } else {                                               /* Q4_K, Q5_K */
        const int u = jj >> 2, xx = r.c0, y = r.c1, z = r.c2;
        const int sc = ((u ? z : xx) & 15) | ((xx >> (2 * u)) & 48);
        const int mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
        const int sh4 = (jj & 1) ? 4 : 0;
        uint32_t q0 = (r.a.x >> sh4) & 0x0F0F0F0Fu, q1 = (r.a.y >> sh4) & 0x0F0F0F0Fu;
        if (ty == T_Q5_K) {
            q0 |= ((r.b.x >> jj) & 0x01010101u) << 4;
            q1 |= ((r.b.y >> jj) & 0x01010101u) << 4;
        }
#pragma unroll
        for (int k = 0; k < 4; k++) { w[k] = kq_f(q0, k, 0.f); w[4 + k] = kq_f(q1, k, 0.f); }
        *s1o = h2f((unsigned short)(r.c3 & 0xFFFF)) * (float)sc;
        *s2o = h2f((unsigned short)((unsigned)r.c3 >> 16)) * (float)mn; *kindo = 2;
    }
}
/* KINDI_QXG_IDENSE: the inputs as 8-bit integers per 32 values (k_qx8: q = round(x * 127 / max|x|), d = max|x| / 127,
   the same for every product of that input), the weights' packed small integers taken against them with dp4a; then
   per lane r = s1 * (d * isum) (minus s2 * (d * the inputs' integer sum) for the K-quants with minimums), in this
   order in every kernel: one token and every window size give a row the same bits */
extern "C" __global__ void k_qx8(const float* X, int n32, int8_t* Q, float* D) {
    const int b = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (b >= n32) return;
    const float x = X[(size_t)32 * b + lane];
    float m = fabsf(x);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float inv = m > 0.f ? __fdiv_rn(127.f, m) : 0.f;
    int q = __float2int_rn(__fmul_rn(x, inv));
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    Q[(size_t)32 * b + lane] = (int8_t)q;
    if (lane == 0) D[b] = __fdiv_rn(m, 127.f);
}
/* the float of a small int (|i| < 2^22), exactly, on the full-rate pipes (I2F is quarter rate) */
static __device__ __forceinline__ float i2f_small(int i) {
    return __fsub_rn(__int_as_float(0x4B400000 + i), 12582912.f);
}
/* unsigned bytes of a against signed bytes of b, plus c */
static __device__ __forceinline__ int dp4a_us(uint32_t a, uint32_t b, int c) {
#if QX_HIP && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||                   defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_sudot4(false, (int)a, true, (int)b, c, false);    /* RDNA3: v_dot4_i32_iu8, a unsigned */
#elif QX_HIP || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610)
    const int ib = (int)b;                       /* no dp4a: the four byte products (exact: the same sum) */
    return c + (int)(a & 255u) * (ib << 24 >> 24) + (int)((a >> 8) & 255u) * (ib << 16 >> 24) +
           (int)((a >> 16) & 255u) * (ib << 8 >> 24) + (int)(a >> 24) * (ib >> 24);
#else
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#endif
}
/* kraw_decode's integers, packed: the 8 weights as bytes (Q6_K: 0..63, its 32 taken off through the inputs' sum;
   Q4_K / Q5_K: unsigned; IQ4_XS: the signed levels), the scales as kraw_decode makes them; kind 1 Q6_K, 2 the
   K-quants with minimums, 3 IQ4_XS */
static __device__ __forceinline__ void kraw_ibytes(int ty, const KRaw& r, int jj, int pt, uint32_t* w0, uint32_t* w1,
                                                   float* s1o, float* s2o, int* kindo) {
    if (ty == T_Q6_K) {
        const int p = jj & 3, sh4 = (p & 2) ? 4 : 0;
        *w0 = ((r.a.x >> sh4) & 0x0F0F0F0Fu) | (((r.b.x >> (2 * p)) & 0x03030303u) << 4);
        *w1 = ((r.a.y >> sh4) & 0x0F0F0F0Fu) | (((r.b.y >> (2 * p)) & 0x03030303u) << 4);
        *s1o = h2f((unsigned short)r.c1) * (float)r.c0; *s2o = 0.f; *kindo = 1;
    } else if (ty == T_IQ4_XS) {
        const int ls = ((r.c0 >> (4 * (jj & 1))) & 15) | (((r.c1 >> (2 * jj)) & 3) << 4);
        const int sh4 = pt < 2 ? 0 : 4;
        *w0 = kq_lv4((r.a.x >> sh4) & 0x0F0F0F0Fu);
        *w1 = kq_lv4((r.a.y >> sh4) & 0x0F0F0F0Fu);
        *s1o = h2f((unsigned short)r.c2) * (float)(ls - 32); *s2o = 0.f; *kindo = 3;
    } else {
        const int u = jj >> 2, xx = r.c0, y = r.c1, z = r.c2;
        const int sc = ((u ? z : xx) & 15) | ((xx >> (2 * u)) & 48);
        const int mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
        const int sh4 = (jj & 1) ? 4 : 0;
        uint32_t q0 = (r.a.x >> sh4) & 0x0F0F0F0Fu, q1 = (r.a.y >> sh4) & 0x0F0F0F0Fu;
        if (ty == T_Q5_K) {
            q0 |= ((r.b.x >> jj) & 0x01010101u) << 4;
            q1 |= ((r.b.y >> jj) & 0x01010101u) << 4;
        }
        *w0 = q0; *w1 = q1;
        *s1o = h2f((unsigned short)(r.c3 & 0xFFFF)) * (float)sc;
        *s2o = h2f((unsigned short)((unsigned)r.c3 >> 16)) * (float)mn; *kindo = 2;
    }
}
template <int T>
static __device__ __forceinline__ void xt_load(const float* X, int cols, int j, int pt, float (*xa)[8]) {
#pragma unroll
    for (int t = 0; t < T; t++) {
        const float* x_ = X + (size_t)t * cols + 32 * j + 8 * pt;
        const float4 u_ = *(const float4*)x_, v_ = *(const float4*)(x_ + 4);
        xa[t][0] = u_.x; xa[t][1] = u_.y; xa[t][2] = u_.z; xa[t][3] = u_.w;
        xa[t][4] = v_.x; xa[t][5] = v_.y; xa[t][6] = v_.z; xa[t][7] = v_.w;
    }
}
#ifndef XG_Q6T
#define XG_Q6T 1
#endif
#ifndef XG_KQ5
#define XG_KQ5 3                                      /* Q5_K in the pipelined path for windows up to this many tokens */
#endif
template <int T, int RW>
static __device__ __forceinline__ void dense8_bodyT2_any(int ty, const uint8_t* W, int rows, int cols, long long rb,
                                                         const float* X, const int8_t* XQ, float* Y, int ldy,
                                                         int split, int bid) {
    __shared__ float part2[RW][T][8];
    __shared__ float lv[16];
    if (threadIdx.x < 16) lv[threadIdx.x] = (float)c_lv4[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, rpb = 8 / split;
    const int r0 = bid * RW * rpb + RW * (warp / split), ws = warp % split;
    const int nsub = cols / 32;
    float acc[RW][T];
#pragma unroll
    for (int q = 0; q < RW; q++)
#pragma unroll
        for (int t = 0; t < T; t++) acc[q][t] = 0.f;
#if XG_IDENSE
    if (r0 < rows && (ty == T_Q6_K || ty == T_Q4_K || ty == T_IQ4_XS || ty == T_Q5_K)) {
        const int pt = lane & 3, jj = lane >> 2, nsb = nsub >> 3;
        const uint8_t* rowp[RW];
#pragma unroll
        for (int q = 0; q < RW; q++) rowp[q] = W + (size_t)(r0 + q < rows ? r0 + q : r0) * rb;
        const float* DX = (const float*)(XQ + (size_t)T * cols);
        for (int jb = ws; jb < nsb; jb += split) {
            const int j = 8 * jb + jj;
            KRaw ra[RW];
#pragma unroll
            for (int q = 0; q < RW; q++) kraw_fetch(ty, rowp[q], jb, jj, pt, ra[q]);
            uint2 xq[T];
            float dx[T];
            int sx[T];
#pragma unroll
            for (int t = 0; t < T; t++) {
                xq[t] = __ldg((const uint2*)(XQ + (size_t)t * cols + 32 * j + 8 * pt));
                dx[t] = __ldg(DX + (size_t)t * nsub + j);
                sx[t] = __dp4a((int)xq[t].x, 0x01010101, __dp4a((int)xq[t].y, 0x01010101, 0));
            }
#pragma unroll
            for (int q = 0; q < RW; q++) {
                uint32_t w0, w1;
                float s1, s2;
                int kind;
                kraw_ibytes(ty, ra[q], jj, pt, &w0, &w1, &s1, &s2, &kind);
#pragma unroll
                for (int t = 0; t < T; t++) {
                    int is;
                    if (kind == 3) is = __dp4a((int)w0, (int)xq[t].x, __dp4a((int)w1, (int)xq[t].y, 0));
                    else is = dp4a_us(w0, xq[t].x, dp4a_us(w1, xq[t].y, 0));
                    if (kind == 1) is -= 32 * sx[t];
                    float r = __fmul_rn(s1, __fmul_rn(dx[t], i2f_small(is)));
                    if (kind == 2) r = __fsub_rn(r, __fmul_rn(s2, __fmul_rn(dx[t], i2f_small(sx[t]))));
                    acc[q][t] = __fadd_rn(acc[q][t], r);
                }
            }
        }
    } else
#endif
    if (r0 < rows && XG_Q6T && (ty == T_Q6_K || ty == T_Q4_K || ty == T_IQ4_XS || (T <= XG_KQ5 && ty == T_Q5_K))) {
        /* the K-quants and IQ4_XS: each step's raw bytes and inputs loaded, then the values, scales and sums made as
           decode8 and the branches below make them, in the same order: the same bits. The loop runs over superblocks
           (warp-uniform; nsub is a multiple of 8 for these types); each lane's sub-block and part stay fixed, and
           each row's start is made once. (Loading the next step's bytes ahead was slower: registers.) */
        const int pt = lane & 3, jj = lane >> 2, nsb = nsub >> 3;
        const uint8_t* rowp[RW];
#pragma unroll
        for (int q = 0; q < RW; q++) rowp[q] = W + (size_t)(r0 + q < rows ? r0 + q : r0) * rb;
        for (int jb = ws; jb < nsb; jb += split) {
            KRaw ra[RW];
            float xa[T][8];
#pragma unroll
            for (int q = 0; q < RW; q++) kraw_fetch(ty, rowp[q], jb, jj, pt, ra[q]);
            xt_load<T>(X, cols, 8 * jb + jj, pt, xa);
            /* the K-quants' x sums: the same adds in the same order for every row, so made once a step */
            float xsum[T];
            if (ty == T_Q4_K || ty == T_Q5_K) {
#pragma unroll
                for (int t = 0; t < T; t++) {
                    float xs = 0.f;
                    for (int k = 0; k < 8; k++) xs += xa[t][k];
                    xsum[t] = xs;
                }
            }
#pragma unroll
            for (int q = 0; q < RW; q++) {
                float w[8], s1, s2;
                int kind;
                kraw_decode(ty, ra[q], jj, pt, lv, w, &s1, &s2, &kind);
#pragma unroll
                for (int t = 0; t < T; t++) {
                    float a = 0.f, r;
                    if (kind == 2) {
                        const float xs = xsum[t];
                        for (int k = 0; k < 8; k++) a += w[k] * xa[t][k];
                        r = s1 * a - s2 * xs;
                    } else {
                        for (int k = 0; k < 8; k++) a += w[k] * xa[t][k];
                        r = __fmul_rn(s1, a);
                    }
                    acc[q][t] += r;
                }
            }
        }
    } else if (r0 < rows) {
        for (int j0 = 8 * ws; j0 < nsub; j0 += 8 * split) {
            const int j = j0 + (lane >> 2), pt = lane & 3;
            if (j >= nsub) continue;
            float xv[T][8];
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float* x = X + (size_t)t * cols + 32 * j + 8 * pt;
                const float4 xa = *(const float4*)x, xb = *(const float4*)(x + 4);
                xv[t][0] = xa.x; xv[t][1] = xa.y; xv[t][2] = xa.z; xv[t][3] = xa.w;
                xv[t][4] = xb.x; xv[t][5] = xb.y; xv[t][6] = xb.z; xv[t][7] = xb.w;
            }
#pragma unroll
            for (int q = 0; q < RW; q++) {
                float w[8], s1, s2;
                int kind;
                decode8(ty, W + (size_t)(r0 + q < rows ? r0 + q : r0) * rb, j, pt, lv, w, &s1, &s2, &kind);
#pragma unroll
                for (int t = 0; t < T; t++) {
                    float a = 0.f, r;
                    if (kind == 3) {
                        for (int k = 0; k < 4; k++) { a += w[2 * k] * xv[t][2 * k]; a += w[2 * k + 1] * xv[t][2 * k + 1]; }
                        r = a;
                    } else if (kind == 2) {
                        float xs = 0.f;
                        for (int k = 0; k < 8; k++) { a += w[k] * xv[t][k]; xs += xv[t][k]; }
                        r = s1 * a - s2 * xs;
                    } else {
                        for (int k = 0; k < 8; k++) a += w[k] * xv[t][k];
                        r = kind == 1 ? __fmul_rn(s1, a) : a;
                    }
                    acc[q][t] += r;
                }
            }
        }
    }
#pragma unroll
    for (int q = 0; q < RW; q++)
#pragma unroll
        for (int t = 0; t < T; t++) {
            float a = acc[q][t];
            for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) part2[q][t][warp] = a;
        }
    __syncthreads();
    if (ws == 0 && lane < RW * T) {
        const int q = lane / T, t = lane % T, r = r0 + q;
        if (r < rows) {
            float x = 0.f;
            for (int k = 0; k < split; k++) x += part2[q][t][warp + k];
            Y[(size_t)t * ldy + r] = x;
        }
    }
}
static __device__ __forceinline__ void dense8_bodyT2(int ty, const uint8_t* W, int rows, int cols, long long rb,
                                                     const float* X, const int8_t* XQ, float* Y, int ldy, int T,
                                                     int split, int bid) {
    switch (T) {
#define T2_C(TT) case TT: switch (ty) { \
        case T_Q6_K: dense8_bodyT2_any<TT, XG_RW>(T_Q6_K, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return; \
        case T_Q4_K: dense8_bodyT2_any<TT, XG_RW>(T_Q4_K, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return; \
        case T_Q5_K: dense8_bodyT2_any<TT, XG_RW>(T_Q5_K, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return; \
        case T_IQ4_XS: dense8_bodyT2_any<TT, XG_RW>(T_IQ4_XS, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return; \
        case T_BF16: dense8_bodyT2_any<TT, XG_RW>(T_BF16, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return; \
        case T_Q8_0: dense8_bodyT2_any<TT, XG_RW>(T_Q8_0, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return; \
        case T_IQ4_NL: dense8_bodyT2_any<TT, XG_RW>(T_IQ4_NL, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return; \
        default: dense8_bodyT2_any<TT, XG_RW>(ty, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return; }
    T2_C(1) T2_C(2) T2_C(3) T2_C(4) T2_C(5) T2_C(6) T2_C(7)
    default: T2_C(8)
#undef T2_C
    }
}
#ifndef XG_D8TMINB
#define XG_D8TMINB 1
#endif
extern "C" __global__ void __launch_bounds__(256, XG_D8TMINB) k_dense8T2(int ty, const uint8_t* W, int rows, int cols, long long rb, const float* X,
                                      float* Y, int split, int T, const int8_t* XQ) {
    dense8_bodyT2(ty, W, rows, cols, rb, X, XQ, Y, rows, T, split, blockIdx.x);
}
/* one kernel per window size (KINDI_QXG_T2FIX): each gets its own register budget (the all-sizes kernel holds the
   largest one's and spills under the 3-blocks launch bounds) */
template <int TT>
static __device__ __forceinline__ void dense8_bodyT2_fix(int ty, const uint8_t* W, int rows, int cols, long long rb,
                                                         const float* X, const int8_t* XQ, float* Y, int ldy,
                                                         int split, int bid) {
    switch (ty) {
    case T_Q6_K: dense8_bodyT2_any<TT, XG_RW>(T_Q6_K, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return;
    case T_Q4_K: dense8_bodyT2_any<TT, XG_RW>(T_Q4_K, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return;
    case T_Q5_K: dense8_bodyT2_any<TT, XG_RW>(T_Q5_K, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return;
    case T_IQ4_XS: dense8_bodyT2_any<TT, XG_RW>(T_IQ4_XS, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return;
    case T_BF16: dense8_bodyT2_any<TT, XG_RW>(T_BF16, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return;
    case T_Q8_0: dense8_bodyT2_any<TT, XG_RW>(T_Q8_0, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return;
    case T_IQ4_NL: dense8_bodyT2_any<TT, XG_RW>(T_IQ4_NL, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return;
    default: dense8_bodyT2_any<TT, XG_RW>(ty, W, rows, cols, rb, X, XQ, Y, ldy, split, bid); return;
    }
}
static __device__ void dense8_body1(int ty, const uint8_t* W, int rows, int cols, long long rb, const float* X,
                                    const int8_t* XQ, float* Y, int split, int bid) {
#if XG_IDENSE
    switch (ty) {
#define DT1_C(TYC) case TYC: dense8_bodyT2_any<1, 1>(TYC, W, rows, cols, rb, X, XQ, Y, rows, split, bid); return;
    DENSE_TYPES(DT1_C)
#undef DT1_C
    default: dense8_bodyT2_any<1, 1>(ty, W, rows, cols, rb, X, XQ, Y, rows, split, bid);
    }
#else
    (void)XQ;
    dense8_body(ty, W, rows, cols, rb, X, Y, split, bid);
#endif
}
#define T2FIX_K(TT) extern "C" __global__ void __launch_bounds__(256, XG_D8TMINB) k_dense8T2_##TT(int ty, const uint8_t* W, int rows,                                                                              int cols, long long rb, const float* X,                                                                              float* Y, int split, int T, const int8_t* XQ) {     dense8_bodyT2_fix<TT>(ty, W, rows, cols, rb, X, XQ, Y, rows, split, blockIdx.x); } extern "C" __global__ void __launch_bounds__(256, XG_D8TMINB) k_dense8mT2_##TT(const long long* desc, int nm,                                                                               const float* X, int T, const int8_t* XQ) {     int i = 0;     while (i + 1 < nm && (long long)blockIdx.x >= desc[(i + 1) * 8 + 7]) i++;     const long long* d = desc + i * 8;     dense8_bodyT2_fix<TT>((int)d[3], (const uint8_t*)d[0], (int)d[4], (int)d[5], d[2], X, XQ, (float*)d[1], (int)d[4],                           (int)d[6], (int)(blockIdx.x - d[7])); }
T2FIX_K(1) T2FIX_K(2) T2FIX_K(3)
#undef T2FIX_K
extern "C" __global__ void __launch_bounds__(256, XG_D8TMINB) k_dense8mT2(const long long* desc, int nm, const float* X,
                                                                         int T, const int8_t* XQ) {
    int i = 0;
    while (i + 1 < nm && (long long)blockIdx.x >= desc[(i + 1) * 8 + 7]) i++;
    const long long* d = desc + i * 8;
    dense8_bodyT2((int)d[3], (const uint8_t*)d[0], (int)d[4], (int)d[5], d[2], X, XQ, (float*)d[1], (int)d[4], T,
                  (int)d[6], (int)(blockIdx.x - d[7]));
}

/* ---------------------------------------------------------------- the prompt's QSA attention on tensor cores (q4perf)
   k_qsa_fa (sm_80+, head size 256, 8 query heads a KV head): out[t, h] = softmax over the keys whose bit is set in
   mb[t] (bit j of word w: key 32 w + j) of q[t, h] . k[key, h / 8] * scale, times v. One block per 8 queries and KV
   head: 64 rows (query, head), 4 warps of 16 rows (2 queries x 8 heads); a warp keeps its Q rows as fp16 mma
   fragments in registers and its 16 x 256 output in fp32; key tiles of 32 (K as [key][dim], V transposed as
   [dim][key], fp16, in shared memory) with the online softmax (FlashAttention-2's loop: Dao, 2023). Tiles where none of
   the block's 8 queries sees a key are skipped. fp16 inputs and probabilities, fp32 scores, sums and output: the
   fast mode's prompt attention (KINDI_QXG_QSAFA). The method, not code, follows the FlashAttention papers. */
/* the [T, S] visibility mask (bytes) as bits [T, words] for k_qsa_fa: one thread a word */
extern "C" __global__ void k_mask_bits(const unsigned char* m, int T, int S, int words, unsigned* out) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * words) return;
    const int t = (int)(i / words), w = (int)(i % words);
    const unsigned char* r = m + (size_t)t * S + 32 * w;
    unsigned b = 0;
    for (int j = 0; j < 32 && 32 * w + j < S; j++) b |= (unsigned)(r[j] != 0) << j;
    out[i] = b;
}
#define FQ_KT 32
#define FQ_KS (256 + 8)
#define FQ_VS (FQ_KT + 8)
#if !QX_HIP
static __device__ __forceinline__ uint32_t fq_pack(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
static __device__ __forceinline__ void fq_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
extern "C" __global__ void __launch_bounds__(128) k_qsa_fa(const float* Q, const unsigned short* K,
                                                           const unsigned short* V, const unsigned* MB, float* O,
                                                           int T, int S, int nkv, int words, float scale) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short Ks[FQ_KT * FQ_KS];
    __shared__ __align__(16) unsigned short Vt[256 * FQ_VS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int q0 = blockIdx.x * 8, kvh = blockIdx.y, nh = nkv * 8, head = kvh * 8 + g;
    const int qa = q0 + 2 * warp, qb = qa + 1;
    uint32_t qf[16][4];
    {
        const float* pa = Q + ((size_t)(qa < T ? qa : T - 1) * nh + head) * 256;
        const float* pb = Q + ((size_t)(qb < T ? qb : T - 1) * nh + head) * 256;
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            const int c = 16 * kk + 2 * t;
            qf[kk][0] = fq_pack(pa[c], pa[c + 1]);
            qf[kk][1] = fq_pack(pb[c], pb[c + 1]);
            qf[kk][2] = fq_pack(pa[c + 8], pa[c + 9]);
            qf[kk][3] = fq_pack(pb[c + 8], pb[c + 9]);
        }
    }
    float o[32][4];
#pragma unroll
    for (int d = 0; d < 32; d++) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    const float NINF = __int_as_float(0xff800000);
    float mA = NINF, mB = NINF, lA = 0.f, lB = 0.f;
    for (int k0 = 0; k0 < S; k0 += FQ_KT) {
        const int w = k0 >> 5;
        unsigned orr = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) orr |= (q0 + i < T) ? __ldg(MB + (size_t)(q0 + i) * words + w) : 0u;
        if (!orr) continue;                              /* the same for every thread of the block */
        const unsigned wA = qa < T ? __ldg(MB + (size_t)qa * words + w) : 0u;
        const unsigned wB = qb < T ? __ldg(MB + (size_t)qb * words + w) : 0u;
        __syncthreads();                                 /* the last tile's readers are done */
        for (int i = tid; i < FQ_KT * 32; i += 128) {    /* K: key i >> 5, 8 dims a chunk (coalesced) */
            const int key = i >> 5, c8 = i & 31;
            uint4 v4 = make_uint4(0u, 0u, 0u, 0u);
            if (k0 + key < S) v4 = __ldg((const uint4*)(K + ((size_t)(k0 + key) * nkv + kvh) * 256 + 8 * c8));
            *(uint4*)(Ks + key * FQ_KS + 8 * c8) = v4;
        }
        for (int i = tid; i < FQ_KT * 32; i += 128) {    /* V transposed: consecutive threads, consecutive keys */
            const int key = i & 31, c8 = i >> 5;
            uint4 v4 = make_uint4(0u, 0u, 0u, 0u);
            if (k0 + key < S) v4 = __ldg((const uint4*)(V + ((size_t)(k0 + key) * nkv + kvh) * 256 + 8 * c8));
            const unsigned short* e = (const unsigned short*)&v4;
#pragma unroll
            for (int j = 0; j < 8; j++) Vt[(8 * c8 + j) * FQ_VS + key] = e[j];
        }
        __syncthreads();
        float sc[4][4];
#pragma unroll
        for (int n = 0; n < 4; n++) {
            sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
            const unsigned short* kp = Ks + (8 * n + g) * FQ_KS + 2 * t;
#pragma unroll
            for (int kk = 0; kk < 16; kk++)
                fq_mma(sc[n], qf[kk], *(const uint32_t*)(kp + 16 * kk), *(const uint32_t*)(kp + 16 * kk + 8));
        }
        float xA = NINF, xB = NINF;
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int j = 8 * n + 2 * t + e;
                sc[n][e] = ((wA >> j) & 1u) ? sc[n][e] * scale : NINF;
                sc[n][2 + e] = ((wB >> j) & 1u) ? sc[n][2 + e] * scale : NINF;
                xA = fmaxf(xA, sc[n][e]);
                xB = fmaxf(xB, sc[n][2 + e]);
            }
#pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, off));
            xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, off));
        }
        const float nA = fmaxf(mA, xA), nB = fmaxf(mB, xB);
        const float fA = nA == NINF ? 1.f : __expf(mA - nA), fB = nB == NINF ? 1.f : __expf(mB - nB);
        const float sA = nA == NINF ? 0.f : nA, sB = nB == NINF ? 0.f : nB;
        mA = nA; mB = nB;
        lA *= fA; lB *= fB;
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                sc[n][e] = __expf(sc[n][e] - sA);         /* (-inf - finite: 0) */
                sc[n][2 + e] = __expf(sc[n][2 + e] - sB);
                lA += sc[n][e];
                lB += sc[n][2 + e];
            }
#pragma unroll
        for (int d = 0; d < 32; d++) { o[d][0] *= fA; o[d][1] *= fA; o[d][2] *= fB; o[d][3] *= fB; }
        uint32_t pf[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            pf[ks][0] = fq_pack(sc[2 * ks][0], sc[2 * ks][1]);
            pf[ks][1] = fq_pack(sc[2 * ks][2], sc[2 * ks][3]);
            pf[ks][2] = fq_pack(sc[2 * ks + 1][0], sc[2 * ks + 1][1]);
            pf[ks][3] = fq_pack(sc[2 * ks + 1][2], sc[2 * ks + 1][3]);
        }
#pragma unroll
        for (int d = 0; d < 32; d++) {
            const unsigned short* vp = Vt + (8 * d + g) * FQ_VS + 2 * t;
#pragma unroll
            for (int ks = 0; ks < 2; ks++)
                fq_mma(o[d], pf[ks], *(const uint32_t*)(vp + 16 * ks), *(const uint32_t*)(vp + 16 * ks + 8));
        }
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
        lA += __shfl_xor_sync(0xffffffffu, lA, off);
        lB += __shfl_xor_sync(0xffffffffu, lB, off);
    }
    const float iA = lA > 0.f ? 1.f / lA : 0.f, iB = lB > 0.f ? 1.f / lB : 0.f;
#pragma unroll
    for (int d = 0; d < 32; d++) {
        const int c = 8 * d + 2 * t;
        if (qa < T) *(float2*)(O + ((size_t)qa * nh + head) * 256 + c) = make_float2(o[d][0] * iA, o[d][1] * iA);
        if (qb < T) *(float2*)(O + ((size_t)qb * nh + head) * 256 + c) = make_float2(o[d][2] * iB, o[d][3] * iB);
    }
#endif
}

/* ---------------------------------------------------------------- one-token Q4_K expert slots (q4perf) */
/* ---------------------------------------------------------------- Q4_K experts on float activations (KINDI_QXG_FACT)
   Qwen4-35B-A3B (q4perf, 1.0): the expert inputs (x, and the down input h) stay float instead of int8 blocks. With int8
   any 1e-7 difference between two paths to the same row (a decode step and a prompt read, two batch sizes) flips some
   roundings by a quantization step, and Qwen4's four residual streams carried that to 0.4-2.7 logits; with float
   activations the paths agree to fp32 rounding. A Q4_K weight is d sc q - dmin mn (q 0..15), so per 32-value
   sub-block j of a row:
       c_j = sum q x (fp32),  acc = acc + c_j * (d * sc_j),  then acc = acc - (dmin * mn_j) * xs_j,
   with xs_j = sum x over the sub-block (k_xsplit, the same values on every path). The prompt's tiles compute c_j on
   fp16 tensor cores with x split as hi + lo (two fp16 values, x - hi - lo about 2^-22 |x|; q is exact in fp16, the
   products exact in fp32); the decode kernels compute it on CUDA cores from the fp32 x. The fold above is the same
   code order everywhere. */
/* x [n][K] fp32 -> hi, lo [n][K] fp16 (hi = fp16(x), lo = fp16(x - hi)) and xs [n][K / 32] = sum of each 32 x values */
extern "C" __global__ void k_xsplit(const float* x, long long n32, unsigned short* hi, unsigned short* lo, float* xs) {
    const long long b = (long long)blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (b >= n32) return;
    const float v = x[32 * b + lane];
    const unsigned short h = f2h_bits(v);                   /* (portable: AMD has no PTX cvt) */
    const float hf = h2f(h);
    const unsigned short l = f2h_bits(v - hf);
    hi[32 * b + lane] = h;
    lo[32 * b + lane] = l;
    if (xs) {
        float s_ = v;
        for (int o = 16; o; o >>= 1) s_ += __shfl_xor_sync(0xffffffffu, s_, o);
        if (lane == 0) xs[b] = s_;
    }
}
/* the Q4_K row scale and minimum of sub-block j (as kq_codes4 makes sc and mn) */
static __device__ __forceinline__ void xf_scales(const uint8_t* b, int j, float* rs, float* rm) {
    const int k = j & 3, u = j >> 2;
    const int x = b[4 + k], y = b[4 + k + 4], z = b[4 + k + 8];
    const int sc = ((u ? z : x) & 15) | ((x >> (2 * u)) & 48);
    const int mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
    *rs = f16(b) * (float)sc;
    *rm = f16(b + 2) * (float)mn;
}

/* decode: lane 4 bk + q of a row (bk: superblock of the chunk, q: its sub-blocks 2q, 2q + 1). xr: its 64 inputs
   (registers, shared by the gate and up rows); out: the two sub-blocks' terms c * (d sc) and (dmin mn) * xs, each
   product rounded as the prompt's fold rounds it */
static __device__ __forceinline__ void xf_part(const uint8_t* b, int q, const float* xr, const float* xs2,
                                               float* p0, float* m0, float* p1, float* m1) {
    const uint4 wa = __ldg((const uint4*)(b + 16 + 32 * q)), wb = __ldg((const uint4*)(b + 16 + 32 * q + 16));
    const uint32_t w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const uint32_t lo = w[k] & 0x0F0F0F0Fu, hi = (w[k] >> 4) & 0x0F0F0F0Fu;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            a0 = fmaf(kq_f(lo, e, 0.f), xr[4 * k + e], a0);
            a1 = fmaf(kq_f(hi, e, 0.f), xr[32 + 4 * k + e], a1);
        }
    }
    float rs0, rm0, rs1, rm1;
    xf_scales(b, 2 * q, &rs0, &rm0);
    xf_scales(b, 2 * q + 1, &rs1, &rm1);
    *p0 = __fmul_rn(a0, rs0); *m0 = __fmul_rn(rm0, xs2[0]);
    *p1 = __fmul_rn(a1, rs1); *m1 = __fmul_rn(rm1, xs2[1]);
}
static __device__ __forceinline__ void xf_ldx(const float* x, int q, float* xr) {
#pragma unroll
    for (int k = 0; k < 16; k++) {
        const float4 u = __ldg((const float4*)(x + 64 * q + 4 * k));
        xr[4 * k] = u.x; xr[4 * k + 1] = u.y; xr[4 * k + 2] = u.z; xr[4 * k + 3] = u.w;
    }
}
/* a lane's terms of the row: (p0 - m0) + (p1 - m1); the row's value is the tree sum over its lanes (xf_rsum) */
static __device__ __forceinline__ float xf_term(float p0, float m0, float p1, float m1) {
    return __fadd_rn(__fsub_rn(p0, m0), __fsub_rn(p1, m1));
}
template <int W>
static __device__ __forceinline__ float xf_rsum(float v) {
#pragma unroll
    for (int o = W / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
/* k_gus4 on float x: x [rows][K] fp32 (slot s reads row s / tok_nsel), xs its sub-block sums; a warp does the gate
   and up rows of 2 rows r, r + 1 with its lanes' inputs loaded once; 16 rows a block */
extern "C" __global__ void __launch_bounds__(256) k_gus4f(int K, int F, const int* idx, const int* slotmap,
                                                          const uint8_t* hot, long long rowbytes, const float* x,
                                                          const float* xs, float* h, int tok_nsel, int min_slot, int end_slot) {
    const int s = blockIdx.y, lane = threadIdx.x & 31, r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
    const int sl = slotmap[idx[s]];
    if (!qx_in_slot_range(sl, min_slot, end_slot) || r0 >= F) return;
    x += (size_t)(s / tok_nsel) * K;
    xs += (size_t)(s / tok_nsel) * (K / 32);
    const long long rb = (long long)(K / 256) * 144;
    const uint8_t* g0r = hot + (size_t)sl * rowbytes;
    const int nsb = K / 256, q = lane & 3;
    float g[2] = {0.f, 0.f}, v[2] = {0.f, 0.f};
    for (int c0 = 0; c0 < nsb; c0 += 8) {
        const int bk = c0 + (lane >> 2), nc = nsb - c0 < 8 ? nsb - c0 : 8;
        float xr[64];
        if (bk < nsb) xf_ldx(x + 256 * bk, q, xr);
        const float* x2 = xs + bk * 8 + 2 * q;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int r = r0 + i < F ? r0 + i : F - 1;
            const uint8_t* gr = g0r + r * rb;
            const uint8_t* ur = gr + (size_t)F * rb;
            float gp0 = 0.f, gm0 = 0.f, gp1 = 0.f, gm1 = 0.f, up0 = 0.f, um0 = 0.f, up1 = 0.f, um1 = 0.f;
            if (bk < nsb) {
                xf_part(gr + (size_t)bk * 144, q, xr, x2, &gp0, &gm0, &gp1, &gm1);
                xf_part(ur + (size_t)bk * 144, q, xr, x2, &up0, &um0, &up1, &um1);
            }
            g[i] += xf_term(gp0, gm0, gp1, gm1);
            v[i] += xf_term(up0, um0, up1, um1);
            (void)nc;
        }
    }
#pragma unroll
    for (int i = 0; i < 2; i++) { g[i] = xf_rsum<32>(g[i]); v[i] = xf_rsum<32>(v[i]); }
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < 2; i++)
            if (r0 + i < F) {
                const float sl_ = __fdiv_rn(g[i], __fadd_rn(1.f, qx_expf(-g[i])));
                h[(size_t)s * F + r0 + i] = __fmul_rn(sl_, v[i]);
            }
}
/* k_dns4 on float h: h [slots][F] fp32, hs its sub-block sums; 8 lanes a row group of 4 rows (the inputs loaded once
   for the 4), 4 groups a warp: 128 rows a block */
extern "C" __global__ void __launch_bounds__(256) k_dns4f(int K, int F, const int* idx, const int* slotmap,
                                                          const uint8_t* hot, long long rowbytes, long long dn_off,
                                                          const float* hx, const float* hs, float* parts,
                                                          int min_slot, int end_slot) {
    const int s = blockIdx.y, lane = threadIdx.x & 31, sub = lane >> 3, l8 = lane & 7;
    const int r0 = blockIdx.x * 128 + ((threadIdx.x >> 5) * 4 + sub) * 4;
    const int sl = slotmap[idx[s]];
    if (!qx_in_slot_range(sl, min_slot, end_slot)) return;
    const long long rb = (long long)(F / 256) * 144;
    const uint8_t* base = hot + (size_t)sl * rowbytes + dn_off;
    const float* x = hx + (size_t)s * F;
    const float* xs = hs + (size_t)s * (F / 32);
    const int nsb = F / 256, q = l8 & 3, g0 = sub * 8;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int c0 = 0; c0 < nsb; c0 += 2) {
        const int bk = c0 + (l8 >> 2), nc = nsb - c0 < 2 ? nsb - c0 : 2;
        float xr[64];
        if (bk < nsb) xf_ldx(x + 256 * bk, q, xr);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int rr = r0 + i < K ? r0 + i : K - 1;
            float p0 = 0.f, m0 = 0.f, p1 = 0.f, m1 = 0.f;
            if (bk < nsb) xf_part(base + (size_t)rr * rb + (size_t)bk * 144, q, xr, xs + bk * 8 + 2 * q, &p0, &m0, &p1, &m1);
            v[i] += xf_term(p0, m0, p1, m1);
            (void)nc; (void)g0;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = xf_rsum<8>(v[i]);
    if (l8 == 0)
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (r0 + i < K) parts[(size_t)s * K + r0 + i] = v[i];
}
/* k_gus4fl / k_dns4fl (AMD decode): k_gus4f / k_dns4f with the slot's inputs in shared memory, loaded once a block
   (the 64 input registers a lane held kept 4 waves a SIMD: R9700 write 71.7 -> 68.2 with float activations);
   the same per-lane products and sums, so the same bits */
extern "C" __global__ void __launch_bounds__(256) k_gus4fl(int K, int F, const int* idx, const int* slotmap,
                                                          const uint8_t* hot, long long rowbytes, const float* x,
                                                          const float* xs, float* h, int tok_nsel, int min_slot, int end_slot) {
    const int s = blockIdx.y, lane = threadIdx.x & 31, r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2;
    const int sl = slotmap[idx[s]];
    if (!qx_in_slot_range(sl, min_slot, end_slot)) return;                         /* (the whole block: same slot) */
    x += (size_t)(s / tok_nsel) * K;
    xs += (size_t)(s / tok_nsel) * (K / 32);
    const long long rb = (long long)(K / 256) * 144;
    const uint8_t* g0r = hot + (size_t)sl * rowbytes;
    const int nsb = K / 256, q = lane & 3;
    __shared__ __align__(16) float xsm[4096];        /* the slot's inputs (K <= 4096): read once a block */
    for (int i = threadIdx.x; i < K; i += 256) xsm[i] = x[i];
    __syncthreads();
    float g[2] = {0.f, 0.f}, v[2] = {0.f, 0.f};
    for (int c0 = 0; c0 < nsb; c0 += 8) {
        const int bk = c0 + (lane >> 2), nc = nsb - c0 < 8 ? nsb - c0 : 8;
        const float* xr = xsm + (bk < nsb ? 256 * bk + 64 * q : 0);
        const float* x2 = xs + bk * 8 + 2 * q;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int r = r0 + i < F ? r0 + i : F - 1;
            const uint8_t* gr = g0r + r * rb;
            const uint8_t* ur = gr + (size_t)F * rb;
            float gp0 = 0.f, gm0 = 0.f, gp1 = 0.f, gm1 = 0.f, up0 = 0.f, um0 = 0.f, up1 = 0.f, um1 = 0.f;
            if (bk < nsb) {
                xf_part(gr + (size_t)bk * 144, q, xr, x2, &gp0, &gm0, &gp1, &gm1);
                xf_part(ur + (size_t)bk * 144, q, xr, x2, &up0, &um0, &up1, &um1);
            }
            g[i] += xf_term(gp0, gm0, gp1, gm1);
            v[i] += xf_term(up0, um0, up1, um1);
            (void)nc;
        }
    }
#pragma unroll
    for (int i = 0; i < 2; i++) { g[i] = xf_rsum<32>(g[i]); v[i] = xf_rsum<32>(v[i]); }
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < 2; i++)
            if (r0 + i < F) {
                const float sl_ = __fdiv_rn(g[i], __fadd_rn(1.f, qx_expf(-g[i])));
                h[(size_t)s * F + r0 + i] = __fmul_rn(sl_, v[i]);
            }
}
extern "C" __global__ void __launch_bounds__(256) k_dns4fl(int K, int F, const int* idx, const int* slotmap,
                                                          const uint8_t* hot, long long rowbytes, long long dn_off,
                                                          const float* hx, const float* hs, float* parts,
                                                          int min_slot, int end_slot) {
    const int s = blockIdx.y, lane = threadIdx.x & 31, sub = lane >> 3, l8 = lane & 7;
    const int r0 = blockIdx.x * 128 + ((threadIdx.x >> 5) * 4 + sub) * 4;
    const int sl = slotmap[idx[s]];
    if (!qx_in_slot_range(sl, min_slot, end_slot)) return;
    const long long rb = (long long)(F / 256) * 144;
    const uint8_t* base = hot + (size_t)sl * rowbytes + dn_off;
    const float* x = hx + (size_t)s * F;
    const float* xs = hs + (size_t)s * (F / 32);
    const int nsb = F / 256, q = l8 & 3, g0 = sub * 8;
    __shared__ __align__(16) float xsm[4096];        /* the slot's inputs (F <= 4096): read once a block */
    for (int i = threadIdx.x; i < F; i += 256) xsm[i] = x[i];
    __syncthreads();
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int c0 = 0; c0 < nsb; c0 += 2) {
        const int bk = c0 + (l8 >> 2), nc = nsb - c0 < 2 ? nsb - c0 : 2;
        const float* xr = xsm + (bk < nsb ? 256 * bk + 64 * q : 0);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int rr = r0 + i < K ? r0 + i : K - 1;
            float p0 = 0.f, m0 = 0.f, p1 = 0.f, m1 = 0.f;
            if (bk < nsb) xf_part(base + (size_t)rr * rb + (size_t)bk * 144, q, xr, xs + bk * 8 + 2 * q, &p0, &m0, &p1, &m1);
            v[i] += xf_term(p0, m0, p1, m1);
            (void)nc; (void)g0;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = xf_rsum<8>(v[i]);
    if (l8 == 0)
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (r0 + i < K) parts[(size_t)s * K + r0 + i] = v[i];
}
/* the prompt's Q4_K expert rows on float activations (fp16 tensor cores, x as hi + lo). One block: 128 rows of expert
   tl.x's matrix `part` x the tile's pairs (at most 64); 8 warps of 32 rows x 32 pairs; per 32-value sub-block the
   rows' q (fp16) and the pairs' hi / lo (fp16) in shared memory, c from two k16 mma per half, then the fold per
   element. in_pair 0: pair p reads input row ptok[p] and writes out[p][row]; 1: reads row p, writes
   out[ptok[p] * nsel + pslot[p]][row]. Tiles with tl.z <= tl.y are empty (a padded list). */
#define XF_S 40                                   /* shared row stride in halves (32 + 8: no bank conflicts) */
#if !QX_HIP
template<bool Fused = false>
static __device__ __forceinline__ uint2 xf_dequant4(uint32_t codes, float scale, float minimum) {
    if (Fused) {
        // The scale originates in FP16 and has been multiplied by an integer <= 63.
        // Multiplying it by a four-bit code still fits exactly in the FP32 significand.
        const float w0 = __fmaf_rn(scale, (float)(codes & 15u), -minimum);
        const float w1 = __fmaf_rn(scale, (float)((codes >> 8) & 15u), -minimum);
        const float w2 = __fmaf_rn(scale, (float)((codes >> 16) & 15u), -minimum);
        const float w3 = __fmaf_rn(scale, (float)((codes >> 24) & 15u), -minimum);
        return make_uint2(fq_pack(w0, w1), fq_pack(w2, w3));
    }
    const float w0 = __fsub_rn(__fmul_rn(scale, (float)(codes & 15u)), minimum);
    const float w1 = __fsub_rn(__fmul_rn(scale, (float)((codes >> 8) & 15u)), minimum);
    const float w2 = __fsub_rn(__fmul_rn(scale, (float)((codes >> 16) & 15u)), minimum);
    const float w3 = __fsub_rn(__fmul_rn(scale, (float)((codes >> 24) & 15u)), minimum);
    return make_uint2(fq_pack(w0, w1), fq_pack(w2, w3));
}
static __device__ __forceinline__ void xf_store_codes(unsigned short* dst, const uint4 qv, const int shift) {
    const uint32_t packed[4] = {qv.x, qv.y, qv.z, qv.w};
    uint32_t out[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint32_t n4 = (packed[i] >> shift) & 0x0F0F0F0Fu;
        const uint32_t e0 = 0x64006400u | (n4 & 0xFFu) | ((n4 & 0xFF00u) << 8);
        const uint32_t e1 = 0x64006400u | ((n4 >> 16) & 0xFFu) | ((n4 >> 8) & 0xFF0000u);
        asm("sub.f16x2 %0, %1, %2;" : "=r"(out[2 * i]) : "r"(e0), "r"(0x64006400u));
        asm("sub.f16x2 %0, %1, %2;" : "=r"(out[2 * i + 1]) : "r"(e1), "r"(0x64006400u));
    }
    *(uint4*)dst = make_uint4(out[0], out[1], out[2], out[3]);
    *(uint4*)(dst + 8) = make_uint4(out[4], out[5], out[6], out[7]);
}

static __device__ __forceinline__ void xf_header_scales(uint4 header, int j, float scale, float minimum,
                                                       float* rs, float* rm) {
    const int shift = 8 * (j & 3), upper = j >> 2;
    const unsigned x = (header.y >> shift) & 255, y = (header.z >> shift) & 255;
    const unsigned z = (header.w >> shift) & 255;
    const unsigned sc = ((upper ? z : x) & 15) | ((x >> (2 * upper)) & 48);
    const unsigned mn = ((upper ? z >> 4 : y) & 15) | ((y >> (2 * upper)) & 48);
    *rs = scale * (float)sc;
    *rm = minimum * (float)mn;
}
#endif
template <bool SingleBuffer, int Pairs = 64, bool FuseGateUp = false, bool PackDown = false,
          bool LayerHalf = false, bool InlineHalf = false, bool ReuseCodes = false, bool ReuseHeader = false,
          bool StripWeights = false, bool ApplyGate = false, bool FourWarps = false,
          bool KeepActivationResidual = false, bool PackUp = false>
static __device__ __forceinline__ void xf_q4k(int cols, const uint8_t* const* mats, int part, const int4* tiles,
                                            const int* ptok, const int* pslot, int nsel, int in_pair,
                                            const unsigned short* xh, const unsigned short* xl, const float* xs,
                                            float* out, int ldo, unsigned short* down_hi = nullptr,
                                            unsigned short* down_lo = nullptr, float* down_sums = nullptr,
                                            const unsigned short* layer_weights = nullptr,
                                            const float* prepared_gate = nullptr) {
#if __CUDA_ARCH__ >= 800
    constexpr int stages = SingleBuffer ? 1 : 2;
    constexpr int row_groups = FourWarps ? 2 : Pairs / 32;
    constexpr int pair_groups = FourWarps ? Pairs / 8 : 4;
    __shared__ __align__(16) unsigned short As[stages][128 * XF_S], Bh[stages][Pairs * XF_S], Bl[stages][Pairs * XF_S];
    __shared__ float rs_[stages][128], rm_[stages][128], xs_[stages][Pairs];
    __shared__ int prow[Pairs];
    __shared__ float gate_values[FuseGateUp ? 64 * Pairs : 1];
    static_assert(!FuseGateUp || Pairs == 32 || SingleBuffer, "64-pair gate/up needs one shared stage");
    static_assert(!PackDown || FuseGateUp, "down input packing needs fused gate/up");
    static_assert(!LayerHalf || !FuseGateUp, "half layer buffer contains one expert projection");
    static_assert(!InlineHalf || LayerHalf, "inline expansion uses the FP16 product");
    static_assert(!StripWeights || (ReuseHeader && ReuseCodes && !LayerHalf && !FuseGateUp),
                  "the precise strip product reuses headers and packed codes");
    static_assert(!FourWarps || ((Pairs == 16 || Pairs == 32) && SingleBuffer && ReuseCodes && ReuseHeader &&
                                !LayerHalf && !FuseGateUp && !StripWeights),
                  "the four-warp product uses the precise single stage");
    static_assert(!ApplyGate || (InlineHalf && ReuseHeader), "the FP16 activation epilogue uses inline packed weights");
    static_assert(!KeepActivationResidual || (InlineHalf && ReuseHeader && !ApplyGate),
                  "the residual product uses inline FP16 weights and both terms of the activation");
    static_assert(!PackUp || (Pairs == 64 && !FuseGateUp && !LayerHalf && !FourWarps),
                  "the up epilogue packs the precise 64-pair product");
    const int4 tl = tiles[blockIdx.y];
    if (tl.z <= tl.y) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    // A warp owns 32 pairs, with either 16 or 32 output rows.
    const int row_base = FourWarps ? 32 * warp : Pairs == 32 ? 16 * warp :
                         FuseGateUp ? 64 * (warp >> 2) + 32 * (warp & 1) : 32 * (warp & 3);
    const int pair_base = (FourWarps || Pairs == 32) ? 0 : FuseGateUp ? 32 * ((warp >> 1) & 1) : 32 * (warp >> 2);
    const int p0 = tl.y, np = tl.z - tl.y, rw0 = blockIdx.x * (FuseGateUp ? 64 : 128);
    const long long rb = LayerHalf && !InlineHalf ? 2LL * cols : (long long)(cols / 256) * 144;
    if (tid < Pairs) prow[tid] = tid < np ? (in_pair ? p0 + tid : ptok[p0 + tid]) : -1;
    __syncthreads();
    float acc[row_groups][pair_groups][4];
#pragma unroll
    for (int a = 0; a < row_groups; a++)
#pragma unroll
        for (int b = 0; b < pair_groups; b++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[a][b][e] = 0.f;
    const int lr = tid >> 1, half = tid & 1;            /* loader: row / pair lr, values 16 half .. + 15 */
    const int nsub = cols / 32;
    const uint8_t* W = LayerHalf && !InlineHalf ? (const uint8_t*)(layer_weights + (size_t)tl.x * ldo * cols)
                                               : mats[3 * tl.x + (FuseGateUp ? lr / 64 : part)];
    const int weight_row = rw0 + (FuseGateUp ? lr % 64 : lr);
    const uint8_t* arow = W + (size_t)weight_row * rb;
    const uint4* strip_row = StripWeights ? (const uint4*)W + (size_t)(weight_row / 16) * (cols / 256) * 144
                                          + (weight_row % 16) : nullptr;
    const bool ldb = lr < Pairs;
    const int pr_l = ldb ? prow[lr] : -1;
    const unsigned short* bxh = xh + (size_t)(pr_l >= 0 ? pr_l : 0) * cols + 16 * half;
    const unsigned short* bxl = LayerHalf && !KeepActivationResidual ? nullptr :
                                xl + (size_t)(pr_l >= 0 ? pr_l : 0) * cols + 16 * half;
    /* the next sub-block's raw loads in registers, stored into the other buffer after this one's products */
    uint4 qv, a0, a1, h0, h1, l0, l1;
    uint4 header;
    // In the four-warp block, each loader also stages the weight row 64 positions later.
    uint4 qv_upper, header_upper;
    float block_scale = 0.f, block_minimum = 0.f, scale_upper = 0.f, minimum_upper = 0.f;
    float xsv = 0.f;
#define XF_LOAD(js_) do {                                                                                          \
        const int bk_ = (js_) >> 3, j_ = (js_) & 7;                                                                \
        if (LayerHalf && !InlineHalf) {                                                                            \
            const uint4* a_ = (const uint4*)(arow + (size_t)(js_) * 64 + 32 * half);                               \
            a0 = __ldg(a_); a1 = __ldg(a_ + 1);                                                                   \
        } else if (!ReuseCodes || (j_ & 1) == 0) {                                                                 \
            /* Each packed vector contains the codes for both adjoining sub-blocks. */                            \
            const int vector_ = 1 + 2 * (j_ >> 1) + half;                                                           \
            qv = StripWeights ? __ldg(strip_row + (size_t)bk_ * 144 + 16 * vector_)                                  \
                              : __ldg((const uint4*)(arow + (size_t)bk_ * 144) + vector_);                          \
        }                                                                                                         \
        if (ReuseHeader && (InlineHalf || half == 0) && j_ == 0) {                                                 \
            header = StripWeights ? __ldg(strip_row + (size_t)bk_ * 144)                                            \
                                  : __ldg((const uint4*)(arow + (size_t)bk_ * 144));                               \
            block_scale = h2f((unsigned short)header.x);                                                           \
            block_minimum = h2f((unsigned short)(header.x >> 16));                                                  \
        }                                                                                                         \
        if (FourWarps) {                                                                                          \
            const uint4* block_ = (const uint4*)(arow + 64 * rb + (size_t)bk_ * 144);                              \
            if ((j_ & 1) == 0) qv_upper = __ldg(block_ + 1 + 2 * (j_ >> 1) + half);                               \
            if (half == 0 && j_ == 0) {                                                                           \
                header_upper = __ldg(block_);                                                                     \
                scale_upper = h2f((unsigned short)header_upper.x);                                                \
                minimum_upper = h2f((unsigned short)(header_upper.x >> 16));                                      \
            }                                                                                                     \
        }                                                                                                         \
        if (pr_l >= 0) {                                                                                           \
            h0 = __ldg((const uint4*)(bxh + 32 * (js_))); h1 = __ldg((const uint4*)(bxh + 32 * (js_) + 8));        \
            if (!LayerHalf || KeepActivationResidual) {                                                           \
                l0 = __ldg((const uint4*)(bxl + 32 * (js_))); l1 = __ldg((const uint4*)(bxl + 32 * (js_) + 8));    \
                xsv = !LayerHalf && half == 0 ? xs[(size_t)pr_l * nsub + (js_)] : 0.f;                             \
            }                                                                                                     \
        } else { h0 = h1 = l0 = l1 = make_uint4(0u, 0u, 0u, 0u); xsv = 0.f; }                                     \
    } while (0)
#define XF_STORE(js_, bf_) do {                                                                                   \
        if (LayerHalf && !InlineHalf) {                                                                           \
            *(uint4*)(As[bf_] + lr * XF_S + 16 * half) = a0;                                                      \
            *(uint4*)(As[bf_] + lr * XF_S + 16 * half + 8) = a1;                                                  \
        } else {                                                                                                  \
            const int bk_ = (js_) >> 3, j_ = (js_) & 7, sh_ = (j_ & 1) ? 4 : 0;                                   \
            const uint32_t w_[4] = {qv.x, qv.y, qv.z, qv.w};                                                      \
            float scale_ = 0.f, minimum_ = 0.f;                                                                    \
            if (InlineHalf) {                                                                                     \
                if (ReuseHeader) xf_header_scales(header, j_, block_scale, block_minimum, &scale_, &minimum_);    \
                else xf_scales(arow + (size_t)bk_ * 144, j_, &scale_, &minimum_);                                  \
            }                                                                                                     \
            uint32_t o_[8];                                                                                       \
            _Pragma("unroll") for (int k_ = 0; k_ < 4; k_++) {                                                    \
                const uint32_t n4 = (w_[k_] >> sh_) & 0x0F0F0F0Fu;                                                \
                if (InlineHalf) {                                                                                 \
                    const uint2 q_ = xf_dequant4<ReuseCodes>(n4, scale_, minimum_);                                \
                    o_[2 * k_] = q_.x; o_[2 * k_ + 1] = q_.y;                                                     \
                } else {                                                                                          \
                    const uint32_t e0 = 0x64006400u | (n4 & 0xFFu) | ((n4 & 0xFF00u) << 8);                        \
                    const uint32_t e1 = 0x64006400u | ((n4 >> 16) & 0xFFu) | ((n4 >> 8) & 0xFF0000u);              \
                    uint32_t r0, r1;                                                                               \
                    asm("sub.f16x2 %0, %1, %2;" : "=r"(r0) : "r"(e0), "r"(0x64006400u));                           \
                    asm("sub.f16x2 %0, %1, %2;" : "=r"(r1) : "r"(e1), "r"(0x64006400u));                           \
                    o_[2 * k_] = r0; o_[2 * k_ + 1] = r1;                                                          \
                }                                                                                                 \
            }                                                                                                     \
            *(uint4*)(As[bf_] + lr * XF_S + 16 * half) = make_uint4(o_[0], o_[1], o_[2], o_[3]);                  \
            *(uint4*)(As[bf_] + lr * XF_S + 16 * half + 8) = make_uint4(o_[4], o_[5], o_[6], o_[7]);              \
            if (!InlineHalf && half == 0) {                                                                       \
                float a_, m_;                                                                                     \
                if (ReuseHeader) {                                                                                \
                    const int shift = 8 * (j_ & 3), upper = j_ >> 2;                                               \
                    const unsigned x = (header.y >> shift) & 255, y = (header.z >> shift) & 255;                   \
                    const unsigned z = (header.w >> shift) & 255;                                                 \
                    const unsigned sc = ((upper ? z : x) & 15) | ((x >> (2 * upper)) & 48);                        \
                    const unsigned mn = ((upper ? z >> 4 : y) & 15) | ((y >> (2 * upper)) & 48);                   \
                    a_ = block_scale * (float)sc;                                                                 \
                    m_ = block_minimum * (float)mn;                                                                \
                } else xf_scales(arow + (size_t)bk_ * 144, j_, &a_, &m_);                                         \
                rs_[bf_][lr] = a_; rm_[bf_][lr] = m_; if (ldb) xs_[bf_][lr] = xsv;                                 \
            }                                                                                                     \
        }                                                                                                         \
        if (ldb) {                                                                                                \
            *(uint4*)(Bh[bf_] + lr * XF_S + 16 * half) = h0; *(uint4*)(Bh[bf_] + lr * XF_S + 16 * half + 8) = h1; \
            if (!LayerHalf || KeepActivationResidual) {                                                           \
                *(uint4*)(Bl[bf_] + lr * XF_S + 16 * half) = l0; *(uint4*)(Bl[bf_] + lr * XF_S + 16 * half + 8) = l1; }\
        }                                                                                                         \
        if (FourWarps) {                                                                                          \
            const int j_ = (js_) & 7, row_ = lr + 64;                                                             \
            xf_store_codes(As[bf_] + row_ * XF_S + 16 * half, qv_upper, (j_ & 1) * 4);                            \
            if (half == 0) xf_header_scales(header_upper, j_, scale_upper, minimum_upper,                         \
                                             &rs_[bf_][row_], &rm_[bf_][row_]);                                    \
        }                                                                                                         \
    } while (0)
    XF_LOAD(0);
    XF_STORE(0, 0);
    if (nsub > 1) XF_LOAD(1);
    __syncthreads();
    for (int js = 0; js < nsub; js++) {
        const int bf = SingleBuffer ? 0 : js & 1;
        float partial[row_groups][pair_groups][4];
        auto& c = LayerHalf ? acc : partial;
        if (!LayerHalf) {
#pragma unroll
            for (int a = 0; a < row_groups; a++)
#pragma unroll
                for (int b = 0; b < pair_groups; b++) c[a][b][0] = c[a][b][1] = c[a][b][2] = c[a][b][3] = 0.f;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            uint32_t af[row_groups][4];
#pragma unroll
            for (int a = 0; a < row_groups; a++) {
                const unsigned short* ap = As[bf] + (row_base + 16 * a + g) * XF_S + 16 * ks + 2 * t;
                af[a][0] = *(const uint32_t*)ap;
                af[a][1] = *(const uint32_t*)(ap + 8 * XF_S);
                af[a][2] = *(const uint32_t*)(ap + 8);
                af[a][3] = *(const uint32_t*)(ap + 8 * XF_S + 8);
            }
#pragma unroll
            for (int b = 0; b < pair_groups; b++) {
                const int bo = (pair_base + 8 * b + g) * XF_S + 16 * ks + 2 * t;
                const uint32_t hh0 = *(const uint32_t*)(Bh[bf] + bo), hh1 = *(const uint32_t*)(Bh[bf] + bo + 8);
#pragma unroll
                for (int a = 0; a < row_groups; a++) {
                    fq_mma(c[a][b], af[a], hh0, hh1);
                    if (!LayerHalf || KeepActivationResidual) {
                        const uint32_t ll0 = *(const uint32_t*)(Bl[bf] + bo), ll1 = *(const uint32_t*)(Bl[bf] + bo + 8);
                        fq_mma(c[a][b], af[a], ll0, ll1);
                    }
                }
            }
        }
        if (!LayerHalf) {
            float rsv[row_groups][2], rmv[row_groups][2], xsq[pair_groups][2];
#pragma unroll
            for (int a = 0; a < row_groups; a++)
#pragma unroll
                for (int h_ = 0; h_ < 2; h_++) {
                    rsv[a][h_] = rs_[bf][row_base + 16 * a + g + 8 * h_];
                    rmv[a][h_] = rm_[bf][row_base + 16 * a + g + 8 * h_];
                }
#pragma unroll
            for (int b = 0; b < pair_groups; b++)
#pragma unroll
                for (int e = 0; e < 2; e++) xsq[b][e] = xs_[bf][pair_base + 8 * b + 2 * t + e];
#pragma unroll
            for (int a = 0; a < row_groups; a++)
#pragma unroll
                for (int b = 0; b < pair_groups; b++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        acc[a][b][e] = __fadd_rn(acc[a][b][e], __fmul_rn(c[a][b][e], rsv[a][e >> 1]));
                        acc[a][b][e] = __fsub_rn(acc[a][b][e], __fmul_rn(rmv[a][e >> 1], xsq[b][e & 1]));
                    }
        }
        if (js + 1 < nsub) {
            /* One shared stage leaves room for more resident blocks. The
               extra barrier protects this stage's readers before reuse. */
            if (SingleBuffer) __syncthreads();
            XF_STORE(js + 1, SingleBuffer ? 0 : bf ^ 1);
            if (js + 2 < nsub) XF_LOAD(js + 2);
        }
        __syncthreads();
    }
#undef XF_LOAD
#undef XF_STORE
    if (PackUp) {
        // Each lane owns rows g, g+8, g+16, g+24 of two routed pairs.
        // Reduce those rows in k_xsplit's XOR order before sharing across lanes.
#pragma unroll
        for (int b = 0; b < pair_groups; b++) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int pr = pair_base + 8 * b + 2 * t + e;
                const size_t base = (size_t)(p0 + pr) * ldo + rw0 + row_base + g;
                float values[4] = {};
                if (pr < np) {
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const size_t pos = base + 8 * j;
                        const float value = qx_silu_product(prepared_gate[pos], acc[j >> 1][b][e + 2 * (j & 1)]);
                        const unsigned short hi = f2h_bits(value);
                        down_hi[pos] = hi;
                        down_lo[pos] = f2h_bits(value - h2f(hi));
                        values[j] = value;
                    }
                }
                float sum = (values[0] + values[2]) + (values[1] + values[3]);
                for (int bit = 16; bit >= 4; bit >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, bit);
                if (g == 0 && pr < np) down_sums[base / 32] = sum;
            }
        }
        return;
    }
    if (FuseGateUp) {
        // The first four warps produce gate values. The other four use
        // those same rounded values to finish the SiLU product on the card.
        if (row_base < 64) {
#pragma unroll
            for (int a = 0; a < row_groups; a++)
#pragma unroll
                for (int b = 0; b < pair_groups; b++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int row = row_base + 16 * a + g + 8 * (e >> 1);
                        const int pr = pair_base + 8 * b + 2 * t + (e & 1);
                        const int slot = PackDown ? pr * 64 + row : row * Pairs + pr;
                        if (pr < np) gate_values[slot] = acc[a][b][e];
                    }
        }
        __syncthreads();
        if (row_base >= 64) {
#pragma unroll
            for (int a = 0; a < row_groups; a++)
#pragma unroll
                for (int b = 0; b < pair_groups; b++)
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int row = row_base - 64 + 16 * a + g + 8 * (e >> 1);
                        const int pr = pair_base + 8 * b + 2 * t + (e & 1);
                        if (pr >= np) continue;
                        const int slot = PackDown ? pr * 64 + row : row * Pairs + pr;
                        const float gate = gate_values[slot];
                        const float silu = __fdiv_rn(gate, __fadd_rn(1.f, qx_expf(-gate)));
                        const float value = __fmul_rn(silu, acc[a][b][e]);
                        if (PackDown) gate_values[slot] = value;
                        else out[(size_t)(p0 + pr) * ldo + rw0 + row] = value;
                    }
        }
        if (PackDown) {
            // Each warp packs one 32-value block with k_xsplit's butterfly order.
            __syncthreads();
            for (int block = warp; block < 2 * np; block += 8) {
                const float value = gate_values[32 * block + lane];
                const unsigned short hi = f2h_bits(value);
                const size_t offset = (size_t)(p0 + block / 2) * ldo + rw0 + 32 * (block & 1) + lane;
                down_hi[offset] = hi;
                down_lo[offset] = f2h_bits(value - h2f(hi));
                float sum = value;
                for (int bit = 16; bit; bit >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, bit);
                if (lane == 0) down_sums[offset / 32] = sum;
            }
        }
        return;
    }
#pragma unroll
    for (int a = 0; a < row_groups; a++)
#pragma unroll
        for (int b = 0; b < pair_groups; b++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int row = rw0 + row_base + 16 * a + g + 8 * (e >> 1);
                const int pr = pair_base + 8 * b + 2 * t + (e & 1);
                if (pr >= np) continue;
                const int n = p0 + pr;
                if (ApplyGate) {
                    const size_t offset = (size_t)n * ldo + row;
                    ((unsigned short*)out)[offset] = f2h_bits(qx_silu_product(prepared_gate[offset], acc[a][b][e]));
                } else if (in_pair) out[((size_t)ptok[n] * nsel + pslot[n]) * ldo + row] = acc[a][b][e];
                else out[(size_t)n * ldo + row] = acc[a][b][e];
            }
#endif
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k(int cols, const uint8_t* const* mats, int part,
                                                          const int4* tiles, const int* ptok, const int* pslot,
                                                          int nsel, int in_pair, const unsigned short* xh,
                                                          const unsigned short* xl, const float* xs, float* out,
                                                          int ldo) {
    xf_q4k<false>(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_reuse_codes(
    int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out, int ldo) {
    xf_q4k<false, 64, false, false, false, false, true>(
        cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_reuse_header(
    int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out, int ldo) {
    xf_q4k<false, 64, false, false, false, false, true, true>(
        cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_reuse_header_sb(
    int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out, int ldo) {
    xf_q4k<true, 64, false, false, false, false, true, true>(
        cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_up_pack(
    int cols, const uint8_t* const* mats, const int4* tiles, const int* ptok, const unsigned short* xh,
    const unsigned short* xl, const float* xs, const float* gate, unsigned short* down_hi,
    unsigned short* down_lo, float* down_sums, int width) {
    xf_q4k<false, 64, false, false, false, false, true, true, false, false, false, false, true>(
        cols, mats, 1, tiles, ptok, nullptr, 0, 0, xh, xl, xs, nullptr, width,
        down_hi, down_lo, down_sums, nullptr, gate);
}

/* A sorted expert has at most one short tail. Reserve one zeroed descriptor
   per expert so the compact product does not launch over the full tile list. */
extern "C" __global__ void k_xf_split_short_tiles(int4* large, int4* small, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int4 tile = large[i];
    const int pairs = tile.z - tile.y;
    if (pairs > 0 && pairs <= 32) {
        small[tile.x] = tile;
        large[i] = make_int4(0, 0, 0, 0);
    }
}

extern "C" __global__ void __launch_bounds__(128) k_xf_q4k_reuse_header_n32(
    int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out, int ldo) {
    xf_q4k<true, 32, false, false, false, false, true, true, false, false, true>(
        cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo);
}

extern "C" __global__ void __launch_bounds__(128) k_xf_q4k_reuse_header_n16(
    int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out, int ldo) {
    xf_q4k<true, 16, false, false, false, false, true, true, false, false, true>(
        cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_strips(
    int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out, int ldo) {
    xf_q4k<false, 64, false, false, false, false, true, true, true>(
        cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_sb(int cols, const uint8_t* const* mats, int part,
                                                             const int4* tiles, const int* ptok, const int* pslot,
                                                             int nsel, int in_pair, const unsigned short* xh,
                                                             const unsigned short* xl, const float* xs, float* out,
                                                             int ldo) {
    xf_q4k<true>(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_n32(int cols, const uint8_t* const* mats, int part,
                                                              const int4* tiles, const int* ptok, const int* pslot,
                                                              int nsel, int in_pair, const unsigned short* xh,
                                                              const unsigned short* xl, const float* xs, float* out,
                                                              int ldo) {
    xf_q4k<false, 32>(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_gu(int cols, const uint8_t* const* mats, const int4* tiles,
                                                            const int* ptok, const unsigned short* xh,
                                                            const unsigned short* xl, const float* xs, float* out,
                                                            int ldo) {
    xf_q4k<false, 32, true>(cols, mats, 0, tiles, ptok, nullptr, 0, 0, xh, xl, xs, out, ldo);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_gu64(int cols, const uint8_t* const* mats, const int4* tiles,
                                                              const int* ptok, const unsigned short* xh,
                                                              const unsigned short* xl, const float* xs, float* out,
                                                              int ldo) {
    xf_q4k<true, 64, true>(cols, mats, 0, tiles, ptok, nullptr, 0, 0, xh, xl, xs, out, ldo);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_gu64_pack(int cols, const uint8_t* const* mats,
    const int4* tiles, const int* ptok, const unsigned short* xh, const unsigned short* xl, const float* xs,
    unsigned short* down_hi, unsigned short* down_lo, float* down_sums, int ldo) {
    xf_q4k<true, 64, true, true>(cols, mats, 0, tiles, ptok, nullptr, 0, 0, xh, xl, xs, nullptr, ldo,
                                down_hi, down_lo, down_sums);
}

/* Expand one layer's projection once so all tiles of an expert reuse its FP16 rows. */
extern "C" __global__ void __launch_bounds__(256) k_xdeq_q4k(const uint8_t* const* mats, int part, int rows,
                                                           int cols, unsigned short* weights) {
#if __CUDA_ARCH__ >= 800
    const int j = blockIdx.x, expert = blockIdx.z;
    const int row = blockIdx.y * 32 + threadIdx.x / 8, lane = threadIdx.x % 8;
    const size_t rb = (size_t)(cols / 256) * 144;
    const uint8_t* src = mats[3 * expert + part] + row * rb + 144 * (j / 8);
    const int sub = j % 8;
    const uint32_t codes = *(const uint32_t*)(src + 16 + 32 * (sub / 2) + 4 * lane) >> (4 * (sub % 2));
    float scale, minimum;
    xf_scales(src, sub, &scale, &minimum);
    unsigned short* dst = weights + ((size_t)expert * rows + row) * cols + 32 * j + 4 * lane;
    *(uint2*)dst = xf_dequant4(codes, scale, minimum);
#endif
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_h16(int cols, const unsigned short* weights,
    const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const unsigned short* x,
    float* out, int ldo) {
    xf_q4k<false, 64, false, false, true>(cols, nullptr, 0, tiles, ptok, pslot, nsel, in_pair, x, nullptr,
                                         nullptr, out, ldo, nullptr, nullptr, nullptr, weights);
}

/* Expand the same rounded FP16 weights directly into the routed tile's shared memory. */
extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_h16_inline(int cols, const uint8_t* const* mats,
    int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair,
    const unsigned short* x, float* out, int ldo) {
    xf_q4k<false, 64, false, false, true, true>(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, x, nullptr,
                                              nullptr, out, ldo);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_h16_reuse_codes(
    int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const unsigned short* x, float* out, int ldo) {
    xf_q4k<false, 64, false, false, true, true, true>(
        cols, mats, part, tiles, ptok, pslot, nsel, in_pair, x, nullptr, nullptr, out, ldo);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_h16_reuse_header(
    int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const unsigned short* x, float* out, int ldo) {
    xf_q4k<false, 64, false, false, true, true, true, true>(
        cols, mats, part, tiles, ptok, pslot, nsel, in_pair, x, nullptr, nullptr, out, ldo);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_h16_up_silu(
    int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const unsigned short* x, float* out, int ldo, const float* gate) {
    xf_q4k<false, 64, false, false, true, true, true, true, false, true>(
        cols, mats, part, tiles, ptok, pslot, nsel, in_pair, x, nullptr, nullptr, out, ldo,
        nullptr, nullptr, nullptr, nullptr, gate);
}

extern "C" __global__ void __launch_bounds__(256) k_xf_q4k_h16_activation_residual(
    int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const unsigned short* xh, float* out, int ldo, const unsigned short* xl) {
    xf_q4k<false, 64, false, false, true, true, true, true, false, false, false, true>(
        cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, nullptr, out, ldo);
}

/* The prompt's Q4_K expert rows on float activations, faster form (KINDI_QXG_FACT, k_xr_q4k): x = sx q8 + r per 32
   values (q8 int8 with sx = max |x| / 127, r = x - sx q8 as fp16, |r| <= sx / 2), so per sub-block
   c = sx (q . q8) + q . r: the first on int8 tensor cores (exact integers), the second on fp16 ones; the sum is x's
   to about sx 2^-12 (a rounding step of q8 moves r by the same step, so the sum stays continuous in x, unlike int8
   alone). Then the fold of k_xf_q4k. One block: 128 rows x up to 64 pairs; 8 warps of 32 x 32. */
extern "C" __global__ void k_xres(const float* x, long long n32, int8_t* q8, float* sx, unsigned short* r, float* xs) {
    const long long b = (long long)blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (b >= n32) return;
    const float v = x[32 * b + lane];
    float m = fabsf(v), s_ = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        s_ += __shfl_xor_sync(0xffffffffu, s_, o);
    }
    const float sc = m / 127.f;
    int q = m > 0.f ? __float2int_rn(v / sc) : 0;
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    const unsigned short h = f2h_bits(v - sc * (float)q);
    q8[32 * b + lane] = (int8_t)q;
    r[32 * b + lane] = h;
    if (lane == 0) { sx[b] = sc; xs[b] = s_; }
}
#define XR_S8 48                                 /* int8 shared row stride (bytes) */
/* two small ints (bytes 0..15) as an fp16 pair, exactly: 1024 + n in the mantissa, minus 1024 */
static __device__ __forceinline__ uint32_t xr_h2(unsigned short v) {
    const uint32_t e = 0x64006400u | (v & 0xFFu) | ((uint32_t)(v & 0xFF00u) << 8);
    uint32_t r;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(e), "r"(0x64006400u));
    return r;
}
extern "C" __global__ void __launch_bounds__(256) k_xr_q4k(int cols, const uint8_t* const* mats, int part,
                                                          const int4* tiles, const int* ptok, const int* pslot,
                                                          int nsel, int in_pair, const int8_t* xq,
                                                          const float* sxg, const unsigned short* xr,
                                                          const float* xs, float* out, int ldo) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short Br[2][64 * XF_S];      /* (A as fp16 is made from Aq in registers) */
    __shared__ __align__(16) int8_t Aq[2][128 * XR_S8], Bq[2][64 * XR_S8];
    __shared__ float rs_[2][128], rm_[2][128], xs_[2][64], sx_[2][64];
    __shared__ int prow[64];
    const int4 tl = tiles[blockIdx.y];
    if (tl.z <= tl.y) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp & 3, wn = warp >> 2;
    const int p0 = tl.y, np = tl.z - tl.y, rw0 = blockIdx.x * 128;
    const long long rb = (long long)(cols / 256) * 144;
    const uint8_t* W = mats[3 * tl.x + part];
    if (tid < 64) prow[tid] = tid < np ? (in_pair ? p0 + tid : ptok[p0 + tid]) : -1;
    __syncthreads();
    float acc[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 4; b++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[a][b][e] = 0.f;
    const int lr = tid >> 1, half = tid & 1;
    const int nsub = cols / 32;
    const uint8_t* arow = W + (size_t)(rw0 + lr) * rb;
    const bool ldb = lr < 64;
    const int pr_l = ldb ? prow[lr] : -1;
    const size_t prb = (size_t)(pr_l >= 0 ? pr_l : 0);
    uint4 qv, b8, r0v, r1v;
    float xsv = 0.f, sxv = 0.f;
#define XR_LOAD(js_) do {                                                                                          \
        const int bk_ = (js_) >> 3, j_ = (js_) & 7;                                                                \
        qv = __ldg((const uint4*)(arow + (size_t)bk_ * 144 + 16 + 32 * (j_ >> 1) + 16 * half));                    \
        if (pr_l >= 0) {                                                                                           \
            b8 = __ldg((const uint4*)(xq + prb * cols + 32 * (js_) + 16 * half));                                  \
            r0v = __ldg((const uint4*)(xr + prb * cols + 32 * (js_) + 16 * half));                                 \
            r1v = __ldg((const uint4*)(xr + prb * cols + 32 * (js_) + 16 * half + 8));                             \
            xsv = xs[prb * nsub + (js_)]; sxv = sxg[prb * nsub + (js_)];                                           \
        } else { b8 = r0v = r1v = make_uint4(0u, 0u, 0u, 0u); xsv = sxv = 0.f; }                                  \
    } while (0)
#define XR_STORE(js_, bf_) do {                                                                                    \
        const int bk_ = (js_) >> 3, j_ = (js_) & 7, sh_ = (j_ & 1) ? 4 : 0;                                       \
        const uint32_t w_[4] = {qv.x, qv.y, qv.z, qv.w};                                                           \
        uint32_t n_[4];                                                                                            \
        _Pragma("unroll") for (int k_ = 0; k_ < 4; k_++) n_[k_] = (w_[k_] >> sh_) & 0x0F0F0F0Fu;                  \
        *(uint4*)(Aq[bf_] + lr * XR_S8 + 16 * half) = make_uint4(n_[0], n_[1], n_[2], n_[3]);                      \
        if (half == 0) { float a_, m_; xf_scales(arow + (size_t)bk_ * 144, j_, &a_, &m_);                          \
                         rs_[bf_][lr] = a_; rm_[bf_][lr] = m_; if (ldb) { xs_[bf_][lr] = xsv; sx_[bf_][lr] = sxv; } } \
        if (ldb) {                                                                                                 \
            *(uint4*)(Bq[bf_] + lr * XR_S8 + 16 * half) = b8;                                                      \
            *(uint4*)(Br[bf_] + lr * XF_S + 16 * half) = r0v; *(uint4*)(Br[bf_] + lr * XF_S + 16 * half + 8) = r1v; \
        }                                                                                                          \
    } while (0)
    XR_LOAD(0);
    XR_STORE(0, 0);
    if (nsub > 1) XR_LOAD(1);
    __syncthreads();
    for (int js = 0; js < nsub; js++) {
        const int bf = js & 1;
        int ci[2][4][4];
        float cf[2][4][4];
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < 4; b++)
#pragma unroll
                for (int e = 0; e < 4; e++) { ci[a][b][e] = 0; cf[a][b][e] = 0.f; }
        {   /* q . q8 on int8 tensor cores (m16n8k32) */
            uint32_t a8[2][4];
#pragma unroll
            for (int a = 0; a < 2; a++) {
                const int8_t* ap = Aq[bf] + (32 * wm + 16 * a + g) * XR_S8 + 4 * t;
                a8[a][0] = *(const uint32_t*)ap;
                a8[a][1] = *(const uint32_t*)(ap + 8 * XR_S8);
                a8[a][2] = *(const uint32_t*)(ap + 16);
                a8[a][3] = *(const uint32_t*)(ap + 8 * XR_S8 + 16);
            }
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const int8_t* bp = Bq[bf] + (32 * wn + 8 * b + g) * XR_S8 + 4 * t;
                const uint32_t b0 = *(const uint32_t*)bp, b1 = *(const uint32_t*)(bp + 16);
#pragma unroll
                for (int a = 0; a < 2; a++)
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                                 "{%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+r"(ci[a][b][0]), "+r"(ci[a][b][1]), "+r"(ci[a][b][2]), "+r"(ci[a][b][3])
                                 : "r"(a8[a][0]), "r"(a8[a][1]), "r"(a8[a][2]), "r"(a8[a][3]), "r"(b0), "r"(b1));
            }
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {    /* q . r on fp16 tensor cores */
            uint32_t af[2][4];
#pragma unroll
            for (int a = 0; a < 2; a++) {
                const int8_t* ap = Aq[bf] + (32 * wm + 16 * a + g) * XR_S8 + 16 * ks + 2 * t;
                af[a][0] = xr_h2(*(const unsigned short*)ap);
                af[a][1] = xr_h2(*(const unsigned short*)(ap + 8 * XR_S8));
                af[a][2] = xr_h2(*(const unsigned short*)(ap + 8));
                af[a][3] = xr_h2(*(const unsigned short*)(ap + 8 * XR_S8 + 8));
            }
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const int bo = (32 * wn + 8 * b + g) * XF_S + 16 * ks + 2 * t;
                const uint32_t rr0 = *(const uint32_t*)(Br[bf] + bo), rr1 = *(const uint32_t*)(Br[bf] + bo + 8);
#pragma unroll
                for (int a = 0; a < 2; a++) fq_mma(cf[a][b], af[a], rr0, rr1);
            }
        }
        float rsv[2][2], rmv[2][2], xsq[4][2], sxq[4][2];
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int h_ = 0; h_ < 2; h_++) {
                rsv[a][h_] = rs_[bf][32 * wm + 16 * a + g + 8 * h_];
                rmv[a][h_] = rm_[bf][32 * wm + 16 * a + g + 8 * h_];
            }
#pragma unroll
        for (int b = 0; b < 4; b++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                xsq[b][e] = xs_[bf][32 * wn + 8 * b + 2 * t + e];
                sxq[b][e] = sx_[bf][32 * wn + 8 * b + 2 * t + e];
            }
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < 4; b++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float c = __fadd_rn(__fmul_rn(sxq[b][e & 1], (float)ci[a][b][e]), cf[a][b][e]);
                    acc[a][b][e] = __fadd_rn(acc[a][b][e], __fmul_rn(c, rsv[a][e >> 1]));
                    acc[a][b][e] = __fsub_rn(acc[a][b][e], __fmul_rn(rmv[a][e >> 1], xsq[b][e & 1]));
                }
        if (js + 1 < nsub) {
            XR_STORE(js + 1, bf ^ 1);
            if (js + 2 < nsub) XR_LOAD(js + 2);
        }
        __syncthreads();
    }
#undef XR_LOAD
#undef XR_STORE
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 4; b++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int row = rw0 + 32 * wm + 16 * a + g + 8 * (e >> 1), pr = 32 * wn + 8 * b + 2 * t + (e & 1);
                if (pr >= np) continue;
                const int n = p0 + pr;
                if (in_pair) out[((size_t)ptok[n] * nsel + pslot[n]) * ldo + row] = acc[a][b][e];
                else out[(size_t)n * ldo + row] = acc[a][b][e];
            }
#endif
}

/* k_gus4 / k_dns4 (KINDI_QXG_KS4, default on): k_gate_up_slots / k_down_slots for Q4_K experts on 256-value input
   blocks with the same bits. k_gate_up_slots gives a row to 8 threads that read 4 bytes a step (sub-block by
   sub-block, about 270-310 GB/s on a 3090 for Qwen4-35B-A3B's experts). Here a row's superblock goes to 4 lanes,
   each with its two sub-blocks' 32 bytes as two 16-byte loads (and the inputs' 64 bytes likewise), all a row's
   loads issued before its products. A superblock's integer sums (sum of sc * q . x and of mn * sum x) are exact
   in any order; they are then added in superblock order with k_gate_up_slots' float steps, so the same values. */
template<int Bytes>
static __device__ __forceinline__ void ks_part(const uint8_t* b, int q, const int8_t* x, int* I, int* N) {
    /* superblock b (Q4_K or Q5_K), quarter q (sub-blocks 2q and 2q + 1): I = sc0 * q0.x0 + sc1 * q1.x1,
       N = mn0 * sum x0 + mn1 * sum x1 (x: the superblock's 256 int8 inputs) */
    const uint4 wa = __ldg((const uint4*)(b + Bytes - 128 + 32 * q)), wb = __ldg((const uint4*)(b + Bytes - 128 + 32 * q + 16));
    const uint4 xa = __ldg((const uint4*)(x + 64 * q)), xb = __ldg((const uint4*)(x + 64 * q + 16));
    const uint4 xc = __ldg((const uint4*)(x + 64 * q + 32)), xd = __ldg((const uint4*)(x + 64 * q + 48));
    const uint32_t s0 = u32(b + 4), s1 = u32(b + 8), s2 = u32(b + 12);
    const uint32_t w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    const uint32_t x0[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    const uint32_t x1[8] = {xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
    int S0 = 0, S1 = 0, X0 = 0, X1 = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        // Q5_K packs bit four of both sub-blocks in a shared 32-byte plane.
        const uint32_t hi = Bytes == 176 ? u32(b + 16 + k * 4) >> (2 * q) : 0;
        S0 = __dp4a((int)((w[k] & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4)), (int)x0[k], S0);
        S1 = __dp4a((int)(((w[k] >> 4) & 0x0F0F0F0Fu) | ((hi & 0x02020202u) << 3)), (int)x1[k], S1);
        X0 = __dp4a(0x01010101, (int)x0[k], X0);
        X1 = __dp4a(0x01010101, (int)x1[k], X1);
    }
    /* the scales of sub-blocks j = 2q, 2q + 1 as kq_codes4 makes them (k = j & 3, u = j >> 2) */
    int sc[2], mn[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
        const int j = 2 * q + e, k = j & 3, u = j >> 2;
        const int xx = (s0 >> (8 * k)) & 255, y = (s1 >> (8 * k)) & 255, z = (s2 >> (8 * k)) & 255;
        sc[e] = ((u ? z : xx) & 15) | ((xx >> (2 * u)) & 48);
        mn[e] = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
    }
    *I = S0 * sc[0] + S1 * sc[1];
    *N = X0 * mn[0] + X1 * mn[1];
}
/* the row's value from its lanes' superblock sums: lanes g0 + 4 bk (bk = 0 .. nsb - 1 of this chunk) hold the sums
   of superblock c0 + bk; acc carries the chunks in order */
template<int Bytes>
static __device__ __forceinline__ float ks_fold(float acc, int I, int N, const uint8_t* row, int c0, int nsb_c,
                                                 int g0, const float* xd) {
    for (int bk = 0; bk < nsb_c; bk++) {
        const int Ib = __shfl_sync(0xffffffffu, I, g0 + 4 * bk), Nb = __shfl_sync(0xffffffffu, N, g0 + 4 * bk);
        const uint8_t* b = row + (size_t)(c0 + bk) * Bytes;
        const float d = f16(b), dm = f16(b + 2), dx = xd[c0 + bk];
        acc = __fadd_rn(acc, __fmul_rn((float)Ib, __fmul_rn(d, dx)));
        acc = __fsub_rn(acc, __fmul_rn((float)Nb, __fmul_rn(dm, dx)));
    }
    return acc;
}
/* a warp a row (32 lanes = 8 superblocks of a chunk), gate and up rows r of slot s; grid (F / 8, nsel), 256 threads */
template<int Bytes>
static __device__ __forceinline__ void gus(int K, int F, const int* idx, const int* slotmap,
                                                         const uint8_t* hot, long long rowbytes, const int8_t* xq,
                                                         const float* xd, float* h, int tok_nsel, int min_slot, int end_slot) {
    const int s = blockIdx.y, lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int sl = slotmap[idx[s]];
    if (!qx_in_slot_range(sl, min_slot, end_slot) || r >= F) return;
    xq += (size_t)(s / tok_nsel) * K;
    xd += (size_t)(s / tok_nsel) * (K / 256);
    const long long rb = (long long)(K / 256) * Bytes;
    const uint8_t* gr = hot + (size_t)sl * rowbytes + r * rb;
    const uint8_t* ur = gr + (size_t)F * rb;
    const int nsb = K / 256, q = lane & 3, g0 = 0;
    float g = 0.f, v = 0.f;
    for (int c0 = 0; c0 < nsb; c0 += 8) {
        const int bk = c0 + (lane >> 2), nc = nsb - c0 < 8 ? nsb - c0 : 8;
        int Ig = 0, Ng = 0, Iu = 0, Nu = 0;
        if (bk < nsb) {
            ks_part<Bytes>(gr + (size_t)bk * Bytes, q, xq + 256 * bk, &Ig, &Ng);
            ks_part<Bytes>(ur + (size_t)bk * Bytes, q, xq + 256 * bk, &Iu, &Nu);
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) {
            Ig += __shfl_xor_sync(0xffffffffu, Ig, o); Ng += __shfl_xor_sync(0xffffffffu, Ng, o);
            Iu += __shfl_xor_sync(0xffffffffu, Iu, o); Nu += __shfl_xor_sync(0xffffffffu, Nu, o);
        }
        g = ks_fold<Bytes>(g, Ig, Ng, gr, c0, nc, g0, xd);
        v = ks_fold<Bytes>(v, Iu, Nu, ur, c0, nc, g0, xd);
    }
    if (lane == 0) {
        const float sl_ = __fdiv_rn(g, __fadd_rn(1.f, qx_expf(-g)));
        h[(size_t)s * F + r] = __fmul_rn(sl_, v);
    }
}
extern "C" __global__ void __launch_bounds__(256) k_gus4(int K, int F, const int* idx, const int* slotmap,
                                                         const uint8_t* hot, long long rowbytes, const int8_t* xq,
                                                         const float* xd, float* h, int tok_nsel, int min_slot, int end_slot) {
    gus<144>(K, F, idx, slotmap, hot, rowbytes, xq, xd, h, tok_nsel, min_slot, end_slot);
}
extern "C" __global__ void __launch_bounds__(256) k_gus5(int K, int F, const int* idx, const int* slotmap,
                                                         const uint8_t* hot, long long rowbytes, const int8_t* xq,
                                                         const float* xd, float* h, int tok_nsel, int min_slot, int end_slot) {
    gus<176>(K, F, idx, slotmap, hot, rowbytes, xq, xd, h, tok_nsel, min_slot, end_slot);
}

/* down rows of slot s: 8 lanes a row (2 superblocks of a chunk), 4 rows a warp; grid (K / 32, nsel), 256 threads */
template<int Bytes>
static __device__ __forceinline__ void dns(int K, int F, const int* idx, const int* slotmap,
                                                         const uint8_t* hot, long long rowbytes, long long dn_off,
                                                         const int8_t* hq, const float* hd, float* parts,
                                                         int min_slot, int end_slot) {
    const int s = blockIdx.y, lane = threadIdx.x & 31, sub = lane >> 3, l8 = lane & 7;
    const int r = blockIdx.x * 32 + (threadIdx.x >> 5) * 4 + sub;
    const int sl = slotmap[idx[s]];
    if (!qx_in_slot_range(sl, min_slot, end_slot)) return;                            /* (the whole block: r is per lane) */
    const long long rb = (long long)(F / 256) * Bytes;
    const int rr = r < K ? r : K - 1;
    const uint8_t* row = hot + (size_t)sl * rowbytes + dn_off + (size_t)rr * rb;
    const int8_t* x = hq + (size_t)s * F;
    const float* dx = hd + (size_t)s * (F / 256);
    const int nsb = F / 256, q = l8 & 3, g0 = sub * 8;
    float v = 0.f;
    for (int c0 = 0; c0 < nsb; c0 += 2) {
        const int bk = c0 + (l8 >> 2), nc = nsb - c0 < 2 ? nsb - c0 : 2;
        int I = 0, N = 0;
        if (bk < nsb) ks_part<Bytes>(row + (size_t)bk * Bytes, q, x + 256 * bk, &I, &N);
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) { I += __shfl_xor_sync(0xffffffffu, I, o); N += __shfl_xor_sync(0xffffffffu, N, o); }
        v = ks_fold<Bytes>(v, I, N, row, c0, nc, g0, dx);
    }
    if (l8 == 0 && r < K) parts[(size_t)s * K + r] = v;
}
extern "C" __global__ void __launch_bounds__(256) k_dns4(int K, int F, const int* idx, const int* slotmap,
                                                         const uint8_t* hot, long long rowbytes, long long dn_off,
                                                         const int8_t* hq, const float* hd, float* parts,
                                                         int min_slot, int end_slot) {
    dns<144>(K, F, idx, slotmap, hot, rowbytes, dn_off, hq, hd, parts, min_slot, end_slot);
}
extern "C" __global__ void __launch_bounds__(256) k_dns5(int K, int F, const int* idx, const int* slotmap,
                                                         const uint8_t* hot, long long rowbytes, long long dn_off,
                                                         const int8_t* hq, const float* hd, float* parts,
                                                         int min_slot, int end_slot) {
    dns<176>(K, F, idx, slotmap, hot, rowbytes, dn_off, hq, hd, parts, min_slot, end_slot);
}



/* Q6_K uses 210-byte blocks. Specialize the paired dot product to eliminate
   format dispatch while preserving the unaligned loads and reduction order. */
extern "C" __global__ void k_dns6(int K, int F, const int* idx, const int* slotmap,
                                   const uint8_t* hot, long long rowbytes, long long dn_off,
                                   const int8_t* hq, const float* hd, float* parts,
                                   int min_slot, int end_slot) {
    const int s = blockIdx.y, r = blockIdx.x * 16 + threadIdx.x / 8;
    const int sl = slotmap[idx[s]];
    if (!qx_in_slot_range(sl, min_slot, end_slot) || r >= K / 2) return;
    const size_t rb = (size_t)(F / 256) * 210;
    const uint8_t* row = hot + (size_t)sl * rowbytes + dn_off + r * rb;
    float a, b;
    row_dot2_256(T_Q6_K, row, row + (K / 2) * rb, F, hq + (size_t)s * F,
                 hd + (size_t)s * (F / 256), &a, &b);
    if ((threadIdx.x & 7) == 0) {
        parts[(size_t)s * K + r] = a;
        parts[(size_t)s * K + r + K / 2] = b;
    }
}

/* ---------------------------------------------------------------- one-token Q8_0 / BF16 / F32 products (q4perf) */
/* k_dv8 / k_dv8m (KINDI_QXG_DV8): one token through a Q8_0, BF16 or F32 matrix with float inputs, for the decode
   of models whose dense matrices are of these types (Qwen4-35B-A3B: 2.1 GB a token of them with the head). A lane
   takes whole units (Q8_0: a 34-byte block, as 9 aligned 32-bit loads; BF16: 8 values; F32: 4 values, 16-byte
   loads), two units in flight; LPR = min(32, units a row) lanes a row, so short rows share a warp (32 / LPR rows),
   and long rows of a matrix with few rows get split warps (as k_dense8). The products are k_dense8's; the order of
   the sums is not, so the bits differ from k_dense8's: used where no drafting window has to repeat a single step's
   bits. Rows of a Q8_0 matrix must be 4-byte aligned (272-byte multiples: the cols are multiples of 256). */
static __device__ __forceinline__ int dv8_units(int ty, int cols) {
    return (ty == T_Q8_0 || ty == T_Q8R) ? cols / 32 : ty == T_BF16 ? cols / 8 : cols / 4;
}
template <int TY> struct DvN { enum { N = TY == T_BF16 ? 8 : TY == T_F32 ? 4 : 32 }; };
template <int TY>
static __device__ __forceinline__ void dv8_ldx(const float* X, int u, float* xr) {
    const float4* p = (const float4*)(X + (size_t)DvN<TY>::N * u);
#pragma unroll
    for (int k = 0; k < DvN<TY>::N / 4; k++) {
        const float4 v = __ldg(p + k);
        xr[4 * k] = v.x; xr[4 * k + 1] = v.y; xr[4 * k + 2] = v.z; xr[4 * k + 3] = v.w;
    }
}
template <int TY>
static __device__ __forceinline__ float dv8_ux(const uint8_t* row, int j, const float* xr) {
    if (TY == T_Q8_0 || TY == T_Q8R) {
        uint32_t w[8];
        float d;
        if (TY == T_Q8R) {
            const uint8_t* b = row + 272 * (size_t)(j >> 3);
            const uint4 qa = __ldg((const uint4*)(b + 32 * (j & 7))), qb = __ldg((const uint4*)(b + 32 * (j & 7) + 16));
            d = h2f(__ldg((const unsigned short*)(b + 256 + 2 * (j & 7))));
            w[0] = qa.x; w[1] = qa.y; w[2] = qa.z; w[3] = qa.w; w[4] = qb.x; w[5] = qb.y; w[6] = qb.z; w[7] = qb.w;
        } else {
            const int off = 34 * j, sh = off & 2;
            const uint32_t* w32 = (const uint32_t*)(row + (off - sh));
            uint32_t v[9];
#pragma unroll
            for (int k = 0; k < 8; k++) v[k] = w32[k];
            v[8] = sh ? w32[8] : (uint32_t)*(const unsigned short*)(w32 + 8);
            d = h2f((unsigned short)(sh ? (v[0] >> 16) : (v[0] & 0xffffu)));
#pragma unroll
            for (int k = 0; k < 8; k++) w[k] = sh ? v[k + 1] : __byte_perm(v[k], v[k + 1], 0x5432);
        }
        float a = 0.f;
#if XG_DV8_ACC4
        float a1 = 0.f, a2 = 0.f, a3 = 0.f;
#endif
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t u = w[k] ^ 0x80808080u;
            a += kq_f(u, 0, 128.f) * xr[4 * k];
#if XG_DV8_ACC4
            a1 += kq_f(u, 1, 128.f) * xr[4 * k + 1];
            a2 += kq_f(u, 2, 128.f) * xr[4 * k + 2];
            a3 += kq_f(u, 3, 128.f) * xr[4 * k + 3];
#else
            a += kq_f(u, 1, 128.f) * xr[4 * k + 1];
            a += kq_f(u, 2, 128.f) * xr[4 * k + 2];
            a += kq_f(u, 3, 128.f) * xr[4 * k + 3];
#endif
        }
#if XG_DV8_ACC4
        a = (a + a1) + (a2 + a3);
#endif
        return d * a;
    }
    if (TY == T_BF16) {
        const uint4 q = __ldg((const uint4*)(row + 16 * (size_t)j));
        return __uint_as_float(q.x << 16) * xr[0] + __uint_as_float(q.x & 0xffff0000u) * xr[1]
             + __uint_as_float(q.y << 16) * xr[2] + __uint_as_float(q.y & 0xffff0000u) * xr[3]
             + __uint_as_float(q.z << 16) * xr[4] + __uint_as_float(q.z & 0xffff0000u) * xr[5]
             + __uint_as_float(q.w << 16) * xr[6] + __uint_as_float(q.w & 0xffff0000u) * xr[7];
    }
    const float4 w = __ldg((const float4*)(row + 16 * (size_t)j));
    return w.x * xr[0] + w.y * xr[1] + w.z * xr[2] + w.w * xr[3];
}
/* split warps a row group (split > 1 only with 32 lanes a row), LPR lanes a row group (32 / LPR groups a warp), RW
   rows a group sharing the lanes' inputs; rows a block (8 / split) * (32 / LPR) * RW. The plan's code (Kernels.dv8_plan)
   is split + 16 * RW (RW 1, 2 or 4). */
template <int TY, int RW>
static __device__ __forceinline__ void dv8_body(const uint8_t* W, int rows, int cols, long long rb, const float* X,
                                                float* Y, int split, int bid) {
    __shared__ float part_[8][RW];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int units = dv8_units(TY, cols), lpr = units >= 32 ? 32 : units, rpw = 32 / lpr;
    const int sub = lane / lpr, l = lane % lpr, ws = warp % split;
    const int r = (bid * (8 / split) * rpw + (warp / split) * rpw + sub) * RW;
    float acc[RW];
#pragma unroll
    for (int q = 0; q < RW; q++) acc[q] = 0.f;
    if (r < rows && sub < rpw) {
        const uint8_t* row = W + (size_t)r * rb;
        const int step = lpr * split;
        int u = ws * lpr + l;
        float xa[DvN<TY>::N], xb[DvN<TY>::N];
        for (; u + step < units; u += 2 * step) {
            dv8_ldx<TY>(X, u, xa);
            dv8_ldx<TY>(X, u + step, xb);
#pragma unroll
            for (int q = 0; q < RW; q++) {
                if (RW > 1 && r + q >= rows) break;
                const float a = dv8_ux<TY>(row + (size_t)q * rb, u, xa), b = dv8_ux<TY>(row + (size_t)q * rb, u + step, xb);
                acc[q] += a + b;
            }
        }
        if (u < units) {
            dv8_ldx<TY>(X, u, xa);
#pragma unroll
            for (int q = 0; q < RW; q++) {
                if (RW > 1 && r + q >= rows) break;
                acc[q] += dv8_ux<TY>(row + (size_t)q * rb, u, xa);
            }
        }
    }
#pragma unroll
    for (int q = 0; q < RW; q++)
        for (int o = lpr / 2; o; o >>= 1) acc[q] += __shfl_xor_sync(0xffffffffu, acc[q], o);
    if (split > 1) {
        if (lane == 0)
#pragma unroll
            for (int q = 0; q < RW; q++) part_[warp][q] = acc[q];
        __syncthreads();
        if (ws == 0 && lane == 0)
#pragma unroll
            for (int q = 0; q < RW; q++) {
                if (r + q >= rows) break;
                float x = 0.f;
                for (int k = 0; k < split; k++) x += part_[warp + k][q];
                Y[r + q] = x;
            }
    } else if (l == 0 && sub < rpw) {
#pragma unroll
        for (int q = 0; q < RW; q++)
            if (r + q < rows) Y[r + q] = acc[q];
    }
}
static __device__ __forceinline__ void dv8_any(int ty, const uint8_t* W, int rows, int cols, long long rb,
                                               const float* X, float* Y, int split, int bid) {
#define DV8_RW(TYC) do {                                                                                      \
        if (split >= 64) dv8_body<TYC, 4>(W, rows, cols, rb, X, Y, split & 15, bid);                               \
        else if (split >= 32) dv8_body<TYC, 2>(W, rows, cols, rb, X, Y, split & 15, bid);                          \
        else dv8_body<TYC, 1>(W, rows, cols, rb, X, Y, split & 15, bid);                                            \
    } while (0)
    if (ty == T_Q8_0) DV8_RW(T_Q8_0);
    else if (ty == T_Q8R) DV8_RW(T_Q8R);
    else if (ty == T_BF16) DV8_RW(T_BF16);
    else DV8_RW(T_F32);
#undef DV8_RW
}
extern "C" __global__ void __launch_bounds__(256, XG_DV8MINB) k_dv8(int ty, const uint8_t* W, int rows, int cols, long long rb,
                                                        const float* X, float* Y, int split) {
    dv8_any(ty, W, rows, cols, rb, X, Y, split, blockIdx.x);
}

/* k_dense8m's descriptors, every matrix Q8_0, BF16 or F32 (planned with Kernels.dv8_plan) */
extern "C" __global__ void __launch_bounds__(256, XG_DV8MINB) k_dv8m(const long long* desc, int nm, const float* X) {
    int i = 0;
    while (i + 1 < nm && (long long)blockIdx.x >= desc[(i + 1) * 8 + 7]) i++;
    const long long* d = desc + i * 8;
    dv8_any((int)d[3], (const uint8_t*)d[0], (int)d[4], (int)d[5], d[2], X, (float*)d[1], (int)d[6],
            (int)(blockIdx.x - d[7]));
}

/* k_dv8i (fast mode, 1.2 Maxwell dev; KINDI_QXG_DV8I): k_dv8 for Q8R matrices on integer products. The input is
   quantized once per token to int16 with one float scale per 32 values (k_xq16: Xq, Xs); a lane's unit is then 32
   int8 weights x 32 int16 inputs, two values per PRMT (sign-extended halves) and one XMAD (mad.wide.s16) each, an int32
   sum per unit (|127 * 32767| * 32 < 2^31), and one float multiply by the weight and input scales. Cards without dp4a
   (sm_5x) spent PRMT + FADD + FFMA per weight byte on the float path (948 instructions per 256 bytes in k_dv8's hot
   loop); here about 1.6. Not k_dv8's bits (the input is rounded to 16 bits a value): fast mode only. */
extern "C" __global__ void k_xq16(const float* X, int cols, short* Xq, float* Xs) {
    const int lane = threadIdx.x & 31, b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b * 32 >= cols) return;
    const float x = X[b * 32 + lane];
    float m = fabsf(x);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float s = m > 0.f ? m / 32767.f : 0.f;
    Xq[b * 32 + lane] = (short)(m > 0.f ? __float2int_rn(x / s) : 0);
    if (lane == 0) Xs[b] = s;
}
#if QX_HIP
/* AMD: the same integer sum as the PTX below (sign-extended weight bytes times the int16 input halves; exact) */
static __device__ __forceinline__ int dv8i_dot4(uint32_t w, uint32_t a01, uint32_t a23, int acc) {
    acc += (int)(signed char)(w & 0xFFu) * (int)(short)(a01 & 0xFFFFu);
    acc += (int)(signed char)((w >> 8) & 0xFFu) * (int)(short)(a01 >> 16);
    acc += (int)(signed char)((w >> 16) & 0xFFu) * (int)(short)(a23 & 0xFFFFu);
    return acc + (int)(signed char)(w >> 24) * (int)(short)(a23 >> 16);
}
#else
static __device__ __forceinline__ int dv8i_dot4(uint32_t w, uint32_t a01, uint32_t a23, int acc) {
    uint32_t w01, w23;
    asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(w01) : "r"(w));      /* bytes 0, 1 sign-extended to 16 bits */
    asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(w23) : "r"(w));      /* bytes 2, 3 */
    asm("{.reg .s16 p0, p1, q0, q1;\n\t"
        "mov.b32 {p0, p1}, %1;\n\tmov.b32 {q0, q1}, %2;\n\t"
        "mad.wide.s16 %0, p0, q0, %0;\n\tmad.wide.s16 %0, p1, q1, %0;\n\t}" : "+r"(acc) : "r"(w01), "r"(a01));
    asm("{.reg .s16 p0, p1, q0, q1;\n\t"
        "mov.b32 {p0, p1}, %1;\n\tmov.b32 {q0, q1}, %2;\n\t"
        "mad.wide.s16 %0, p0, q0, %0;\n\tmad.wide.s16 %0, p1, q1, %0;\n\t}" : "+r"(acc) : "r"(w23), "r"(a23));
    return acc;
}
#endif
struct Dv8iX { uint4 q[4]; float s; };
static __device__ __forceinline__ void dv8i_ldx(const short* Xq, const float* Xs, int u, Dv8iX& x) {
    const uint4* p = (const uint4*)(Xq + 32 * (size_t)u);
#pragma unroll
    for (int k = 0; k < 4; k++) x.q[k] = __ldg(p + k);
    x.s = __ldg(Xs + u);
}
struct Dv8iW { uint4 a, b; float d; };
static __device__ __forceinline__ void dv8i_ldw(const uint8_t* row, int j, Dv8iW& w) {
    const uint8_t* b = row + 272 * (size_t)(j >> 3);
    w.a = __ldg((const uint4*)(b + 32 * (j & 7)));
    w.b = __ldg((const uint4*)(b + 32 * (j & 7) + 16));
    w.d = h2f(__ldg((const unsigned short*)(b + 256 + 2 * (j & 7))));
}
/* one unit: exact int32 sums, then (d * s) * sum with explicit roundings (no contraction: k_dv8iT gives each token
   the bits of its own k_dv8i launch) */
static __device__ __forceinline__ float dv8i_dot(const Dv8iW& w, const Dv8iX& x) {
    int s0 = 0, s1 = 0;
    s0 = dv8i_dot4(w.a.x, x.q[0].x, x.q[0].y, s0);
    s1 = dv8i_dot4(w.a.y, x.q[0].z, x.q[0].w, s1);
    s0 = dv8i_dot4(w.a.z, x.q[1].x, x.q[1].y, s0);
    s1 = dv8i_dot4(w.a.w, x.q[1].z, x.q[1].w, s1);
    s0 = dv8i_dot4(w.b.x, x.q[2].x, x.q[2].y, s0);
    s1 = dv8i_dot4(w.b.y, x.q[2].z, x.q[2].w, s1);
    s0 = dv8i_dot4(w.b.z, x.q[3].x, x.q[3].y, s0);
    s1 = dv8i_dot4(w.b.w, x.q[3].z, x.q[3].w, s1);
    return __fmul_rn(__fmul_rn(w.d, x.s), (float)(s0 + s1));
}
static __device__ __forceinline__ float dv8i_ux(const uint8_t* row, int j, const Dv8iX& x) {
    Dv8iW w;
    dv8i_ldw(row, j, w);
    return dv8i_dot(w, x);
}
template <int RW>
static __device__ __forceinline__ void dv8i_body(const uint8_t* W, int rows, int cols, long long rb, const short* Xq,
                                                 const float* Xs, float* Y, int split, int bid) {
    __shared__ float part_[8][RW];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int units = cols / 32, lpr = units >= 32 ? 32 : units, rpw = 32 / lpr;
    const int sub = lane / lpr, l = lane % lpr, ws = warp % split;
    const int r = (bid * (8 / split) * rpw + (warp / split) * rpw + sub) * RW;
    float acc[RW];
#pragma unroll
    for (int q = 0; q < RW; q++) acc[q] = 0.f;
    if (r < rows && sub < rpw) {
        const uint8_t* row = W + (size_t)r * rb;
        const int step = lpr * split;
        int u = ws * lpr + l;
        Dv8iX xa, xb;
        for (; u + step < units; u += 2 * step) {
            dv8i_ldx(Xq, Xs, u, xa);
            dv8i_ldx(Xq, Xs, u + step, xb);
#pragma unroll
            for (int q = 0; q < RW; q++) {
                if (RW > 1 && r + q >= rows) break;
                acc[q] = __fadd_rn(acc[q], __fadd_rn(dv8i_ux(row + (size_t)q * rb, u, xa),
                                                     dv8i_ux(row + (size_t)q * rb, u + step, xb)));
            }
        }
        if (u < units) {
            dv8i_ldx(Xq, Xs, u, xa);
#pragma unroll
            for (int q = 0; q < RW; q++) {
                if (RW > 1 && r + q >= rows) break;
                acc[q] = __fadd_rn(acc[q], dv8i_ux(row + (size_t)q * rb, u, xa));
            }
        }
    }
#pragma unroll
    for (int q = 0; q < RW; q++)
        for (int o = lpr / 2; o; o >>= 1) acc[q] = __fadd_rn(acc[q], __shfl_xor_sync(0xffffffffu, acc[q], o));
    if (split > 1) {
        if (lane == 0)
#pragma unroll
            for (int q = 0; q < RW; q++) part_[warp][q] = acc[q];
        __syncthreads();
        if (ws == 0 && lane == 0)
#pragma unroll
            for (int q = 0; q < RW; q++) {
                if (r + q >= rows) break;
                float x = 0.f;
                for (int k = 0; k < split; k++) x = __fadd_rn(x, part_[warp + k][q]);
                Y[r + q] = x;
            }
    } else if (l == 0 && sub < rpw) {
#pragma unroll
        for (int q = 0; q < RW; q++)
            if (r + q < rows) Y[r + q] = acc[q];
    }
}
extern "C" __global__ void __launch_bounds__(256, XG_DV8MINB) k_dv8i(const uint8_t* W, int rows, int cols, long long rb,
                                                                      const short* Xq, const float* Xs, float* Y, int split) {
    if (split >= 64) dv8i_body<4>(W, rows, cols, rb, Xq, Xs, Y, split & 15, blockIdx.x);
    else if (split >= 32) dv8i_body<2>(W, rows, cols, rb, Xq, Xs, Y, split & 15, blockIdx.x);
    else dv8i_body<1>(W, rows, cols, rb, Xq, Xs, Y, split & 15, blockIdx.x);
}
/* k_dv8m's descriptors on k_dv8i: every matrix Q8R, one input (Xq, Xs from k_xq16) */
extern "C" __global__ void __launch_bounds__(256, XG_DV8MINB) k_dv8im(const long long* desc, int nm, const short* Xq,
                                                                       const float* Xs) {
    int i = 0;
    while (i + 1 < nm && (long long)blockIdx.x >= desc[(i + 1) * 8 + 7]) i++;
    const long long* d = desc + i * 8;
    const int split = (int)d[6], bid = (int)(blockIdx.x - d[7]);
    const uint8_t* W = (const uint8_t*)d[0];
    float* Y = (float*)d[1];
    if (split >= 64) dv8i_body<4>(W, (int)d[4], (int)d[5], d[2], Xq, Xs, Y, split & 15, bid);
    else if (split >= 32) dv8i_body<2>(W, (int)d[4], (int)d[5], d[2], Xq, Xs, Y, split & 15, bid);
    else dv8i_body<1>(W, (int)d[4], (int)d[5], d[2], Xq, Xs, Y, split & 15, bid);
}

/* k_dv8iT / k_dv8imT: k_dv8i / k_dv8im for T <= 8 tokens (Xq, Xs from k_xq16 over X [T][cols]; Y [T][rows]), for
   decode windows: each token's row has the bits of its own k_dv8i launch (the same lanes, units, pair sums, shuffle
   and split order; a Q8R row's bits do not depend on the plan's RW, so one row a warp group here: plan split + 16).
   Each weight unit is loaded once for the T tokens. */
static __device__ __forceinline__ void dv8iT_body(const uint8_t* W, int rows, int cols, long long rb, const short* Xq,
                                                  const float* Xs, float* Y, int split, int bid, int T) {
    __shared__ float part_[8][8];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int units = cols / 32, lpr = units >= 32 ? 32 : units, rpw = 32 / lpr;
    const int sub = lane / lpr, l = lane % lpr, ws = warp % split;
    const int r = bid * (8 / split) * rpw + (warp / split) * rpw + sub;
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; t++) acc[t] = 0.f;
    if (r < rows && sub < rpw) {
        const uint8_t* row = W + (size_t)r * rb;
        const int step = lpr * split;
        int u = ws * lpr + l;
        Dv8iW wa, wb;
        Dv8iX xa, xb;
        for (; u + step < units; u += 2 * step) {
            dv8i_ldw(row, u, wa);
            dv8i_ldw(row, u + step, wb);
#pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t >= T) break;
                dv8i_ldx(Xq + (size_t)t * cols, Xs + (size_t)t * units, u, xa);
                dv8i_ldx(Xq + (size_t)t * cols, Xs + (size_t)t * units, u + step, xb);
                acc[t] = __fadd_rn(acc[t], __fadd_rn(dv8i_dot(wa, xa), dv8i_dot(wb, xb)));
            }
        }
        if (u < units) {
            dv8i_ldw(row, u, wa);
#pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t >= T) break;
                dv8i_ldx(Xq + (size_t)t * cols, Xs + (size_t)t * units, u, xa);
                acc[t] = __fadd_rn(acc[t], dv8i_dot(wa, xa));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 8; t++)
        for (int o = lpr / 2; o; o >>= 1) acc[t] = __fadd_rn(acc[t], __shfl_xor_sync(0xffffffffu, acc[t], o));
    if (split > 1) {
        if (lane == 0)
#pragma unroll
            for (int t = 0; t < 8; t++) part_[warp][t] = acc[t];
        __syncthreads();
        if (ws == 0 && lane == 0 && r < rows)
            for (int t = 0; t < T; t++) {
                float x = 0.f;
                for (int k = 0; k < split; k++) x = __fadd_rn(x, part_[warp + k][t]);
                Y[(size_t)t * rows + r] = x;
            }
    } else if (l == 0 && sub < rpw && r < rows) {
        for (int t = 0; t < T; t++) Y[(size_t)t * rows + r] = acc[t];
    }
}
extern "C" __global__ void __launch_bounds__(256, XG_DV8MINB) k_dv8iT(const uint8_t* W, int rows, int cols, long long rb,
                                                                       const short* Xq, const float* Xs, float* Y,
                                                                       int split, int T) {
    dv8iT_body(W, rows, cols, rb, Xq, Xs, Y, split & 15, blockIdx.x, T);
}
extern "C" __global__ void __launch_bounds__(256, XG_DV8MINB) k_dv8imT(const long long* desc, int nm, const short* Xq,
                                                                        const float* Xs, int T) {
    int i = 0;
    while (i + 1 < nm && (long long)blockIdx.x >= desc[(i + 1) * 8 + 7]) i++;
    const long long* d = desc + i * 8;
    dv8iT_body((const uint8_t*)d[0], (int)d[4], (int)d[5], d[2], Xq, Xs, (float*)d[1], (int)d[6] & 15,
               (int)(blockIdx.x - d[7]), T);
}

/* k_dv8T / k_dv8mT: k_dv8 / k_dv8m for T <= 8 tokens (X [T][cols], Y [T][rows]), for decode windows that must
   give each token the bits of its own one-token step. A lane loads each weight unit once and applies it to every
   token; per token, the products, the unit pairs (a + b), the running sum, the lane tree and the split-warp sum are
   k_dv8's, in k_dv8's order. The weights are read once for the T tokens. */
template <int TY> struct DvU { uint32_t w[8]; float d; };
template <int TY>
static __device__ __forceinline__ void dv8_wl(const uint8_t* row, int j, DvU<TY>& u) {
    if (TY == T_Q8_0 || TY == T_Q8R) {
        if (TY == T_Q8R) {
            const uint8_t* b = row + 272 * (size_t)(j >> 3);
            const uint4 qa = __ldg((const uint4*)(b + 32 * (j & 7))), qb = __ldg((const uint4*)(b + 32 * (j & 7) + 16));
            u.d = h2f(__ldg((const unsigned short*)(b + 256 + 2 * (j & 7))));
            u.w[0] = qa.x; u.w[1] = qa.y; u.w[2] = qa.z; u.w[3] = qa.w; u.w[4] = qb.x; u.w[5] = qb.y; u.w[6] = qb.z; u.w[7] = qb.w;
        } else {
            const int off = 34 * j, sh = off & 2;
            const uint32_t* w32 = (const uint32_t*)(row + (off - sh));
            uint32_t v[9];
#pragma unroll
            for (int k = 0; k < 8; k++) v[k] = w32[k];
            v[8] = sh ? w32[8] : (uint32_t)*(const unsigned short*)(w32 + 8);
            u.d = h2f((unsigned short)(sh ? (v[0] >> 16) : (v[0] & 0xffffu)));
#pragma unroll
            for (int k = 0; k < 8; k++) u.w[k] = sh ? v[k + 1] : __byte_perm(v[k], v[k + 1], 0x5432);
        }
    } else if (TY == T_BF16) {
        const uint4 q = __ldg((const uint4*)(row + 16 * (size_t)j));
        u.w[0] = q.x; u.w[1] = q.y; u.w[2] = q.z; u.w[3] = q.w;
    } else {
        const uint4 q = __ldg((const uint4*)(row + 16 * (size_t)j));
        u.w[0] = q.x; u.w[1] = q.y; u.w[2] = q.z; u.w[3] = q.w;
    }
}
template <int TY>
static __device__ __forceinline__ float dv8_wd(const DvU<TY>& u, const float* xr) {
    if (TY == T_Q8_0 || TY == T_Q8R) {
        float a = 0.f;
#if XG_DV8_ACC4
        float a1 = 0.f, a2 = 0.f, a3 = 0.f;
#endif
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t w = u.w[k] ^ 0x80808080u;
            a += kq_f(w, 0, 128.f) * xr[4 * k];
#if XG_DV8_ACC4
            a1 += kq_f(w, 1, 128.f) * xr[4 * k + 1];
            a2 += kq_f(w, 2, 128.f) * xr[4 * k + 2];
            a3 += kq_f(w, 3, 128.f) * xr[4 * k + 3];
#else
            a += kq_f(w, 1, 128.f) * xr[4 * k + 1];
            a += kq_f(w, 2, 128.f) * xr[4 * k + 2];
            a += kq_f(w, 3, 128.f) * xr[4 * k + 3];
#endif
        }
#if XG_DV8_ACC4
        a = (a + a1) + (a2 + a3);
#endif
        return u.d * a;
    }
    if (TY == T_BF16) {
        return __uint_as_float(u.w[0] << 16) * xr[0] + __uint_as_float(u.w[0] & 0xffff0000u) * xr[1]
             + __uint_as_float(u.w[1] << 16) * xr[2] + __uint_as_float(u.w[1] & 0xffff0000u) * xr[3]
             + __uint_as_float(u.w[2] << 16) * xr[4] + __uint_as_float(u.w[2] & 0xffff0000u) * xr[5]
             + __uint_as_float(u.w[3] << 16) * xr[6] + __uint_as_float(u.w[3] & 0xffff0000u) * xr[7];
    }
    return __uint_as_float(u.w[0]) * xr[0] + __uint_as_float(u.w[1]) * xr[1] + __uint_as_float(u.w[2]) * xr[2]
         + __uint_as_float(u.w[3]) * xr[3];
}
#define DV8T_MAX 8
#ifndef XG_DV8T_RWMAX
#define XG_DV8T_RWMAX 4     /* the T kernels' most rows a warp (KINDI_QXG_DV8T_RW: the plan's rows a warp) */
#endif
#ifndef XG_DV8TSMINB
#define XG_DV8TSMINB 2
#endif
#ifndef XG_DV8T_COMB
#define XG_DV8T_COMB 1
#endif
#ifndef XG_DV8T_TAIL
#define XG_DV8T_TAIL 1
#endif
/* k_dv8's unit pair (a + b) and its lone last unit (acc + a) for Q8 units (a = d * s), written out as the compiler
   builds them in k_dv8 (the 3080 microbench found the one form that matches) */
static __device__ __forceinline__ float dv8T_pair(float acc, float da, float sa, float db, float sb) {
#if XG_DV8T_COMB == 0
    return __fadd_rn(acc, __fadd_rn(__fmul_rn(da, sa), __fmul_rn(db, sb)));
#elif XG_DV8T_COMB == 1
    return __fadd_rn(acc, __fmaf_rn(da, sa, __fmul_rn(db, sb)));
#else
    return __fadd_rn(acc, __fmaf_rn(db, sb, __fmul_rn(da, sa)));
#endif
}
static __device__ __forceinline__ float dv8T_one(float acc, float d, float s) {
#if XG_DV8T_TAIL == 0
    return __fadd_rn(acc, __fmul_rn(d, s));
#else
    return __fmaf_rn(d, s, acc);
#endif
}
/* the shared-memory window kernels (k_dv8Ts / k_dv8mTs) stage the T tokens' inputs of 32 units (a "chunk": one lane's
   unit each) at a time: xs[t][slot], 16-byte pieces, NP a unit (Q8R 8, BF16 2, F32 1), each unit's pieces at
   rotated slots so a quarter-warp's 16-byte reads hit distinct banks */
template <int TY> struct DvNP { enum { N = DvN<TY>::N / 4 }; };
template <int TY>
static __device__ __forceinline__ int dv8T_slot(int un, int k) {
    return TY == T_BF16 ? un * 2 + (k ^ ((un >> 2) & 1)) : TY == T_F32 ? un : un * 8 + (k ^ (un & 7));
}
template <int TY>
static __device__ __forceinline__ void dv8T_stage(const float* X, int cols, int ub, int nun, int T, float4 (*xs)[256]) {
    const float4* X4 = (const float4*)X;
    const int c4 = cols / 4, NP = DvNP<TY>::N, per = nun * NP;
    for (int i = threadIdx.x; i < T * per; i += blockDim.x) {
        const int t = i / per, j = i - t * per, un = j / NP, k = j - un * NP;
        xs[t][dv8T_slot<TY>(un, k)] = __ldg(X4 + (size_t)t * c4 + (size_t)ub * NP + j);
    }
}
/* one unit (index u of the row, slot un of the chunk) for the T tokens: k_dv8's products in dv8_ux's order. Q8R: the
   scale in d and the int8 sum in s[t] (dv8_ux returns d * s); BF16 / F32: d = 1 and the dot product in s[t] */
template <int TY>
static __device__ __forceinline__ void dv8T_unit(const uint8_t* row, int u, int un, int T, float4 (*xs)[256],
                                                 float& d, float (&s)[DV8T_MAX]) {
    DvU<TY> w;
    dv8_wl<TY>(row, u, w);
    if (TY == T_Q8R || TY == T_Q8_0) {
        d = w.d;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t uu = w.w[k] ^ 0x80808080u;
            const float f0 = kq_f(uu, 0, 128.f), f1 = kq_f(uu, 1, 128.f), f2 = kq_f(uu, 2, 128.f), f3 = kq_f(uu, 3, 128.f);
            const int kk = dv8T_slot<TY>(un, k);
#pragma unroll
            for (int t = 0; t < DV8T_MAX; t++)
                if (t < T) {
                    const float4 xv = xs[t][kk];
                    float v = k ? __fmaf_rn(f0, xv.x, s[t]) : __fmul_rn(f0, xv.x);
                    v = __fmaf_rn(f1, xv.y, v);
                    v = __fmaf_rn(f2, xv.z, v);
                    s[t] = __fmaf_rn(f3, xv.w, v);
                }
        }
    } else if (TY == T_BF16) {
        d = 1.f;
        const float w0 = __uint_as_float(w.w[0] << 16), w1 = __uint_as_float(w.w[0] & 0xffff0000u),
                    w2 = __uint_as_float(w.w[1] << 16), w3 = __uint_as_float(w.w[1] & 0xffff0000u),
                    w4 = __uint_as_float(w.w[2] << 16), w5 = __uint_as_float(w.w[2] & 0xffff0000u),
                    w6 = __uint_as_float(w.w[3] << 16), w7 = __uint_as_float(w.w[3] & 0xffff0000u);
        const int k0 = dv8T_slot<TY>(un, 0), k1 = dv8T_slot<TY>(un, 1);
#pragma unroll
        for (int t = 0; t < DV8T_MAX; t++)
            if (t < T) {
                const float4 x0 = xs[t][k0], x1 = xs[t][k1];
                s[t] = w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w + w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w;
            }
    } else {
        d = 1.f;
        const float w0 = __uint_as_float(w.w[0]), w1 = __uint_as_float(w.w[1]), w2 = __uint_as_float(w.w[2]),
                    w3 = __uint_as_float(w.w[3]);
        const int k0 = dv8T_slot<TY>(un, 0);
#pragma unroll
        for (int t = 0; t < DV8T_MAX; t++)
            if (t < T) {
                const float4 x0 = xs[t][k0];
                s[t] = w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w;
            }
    }
}
template <int TY>
static __device__ __forceinline__ float dv8T_pairT(float acc, float da, float sa, float db, float sb) {
    return (TY == T_Q8R || TY == T_Q8_0) ? dv8T_pair(acc, da, sa, db, sb) : __fadd_rn(acc, __fadd_rn(sa, sb));
}
template <int TY>
static __device__ __forceinline__ float dv8T_oneT(float acc, float d, float s) {
    return (TY == T_Q8R || TY == T_Q8_0) ? dv8T_one(acc, d, s) : __fadd_rn(acc, s);
}
/* a lane's units of one slice of RW rows (k_dv8: units ws * 32 + l + j * 32 S, pairs of even and odd j, a lone
   last unit) into acc, the block staging each chunk; S = 1 for rows without split warps. Every thread of the block
   calls it (the chunks are the block's). */
template <int TY, int RW>
static __device__ __forceinline__ void dv8T_slice(const uint8_t* row, long long rb, int rows, int r, int units,
                                                  int ws, int S, const float* X, int cols, int T, float4 (*xs)[256],
                                                  float (&acc)[RW][DV8T_MAX]) {
    const int l = threadIdx.x & 31, nch = (units + 31) / 32;
#pragma unroll
    for (int q = 0; q < RW; q++)
#pragma unroll
        for (int t = 0; t < DV8T_MAX; t++) acc[q][t] = 0.f;
    for (int ca = ws; ca < nch; ca += 2 * S) {
        float sa[RW][DV8T_MAX], da[RW];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int c = ca + h * S;
            if (h == 1 && c >= nch) break;                      /* (the block's choice: every thread the same) */
            const int ub = c * 32;
            __syncthreads();
            dv8T_stage<TY>(X, cols, ub, min(32, units - ub), T, xs);
            __syncthreads();
            if (ub + l >= units) continue;
#pragma unroll
            for (int q = 0; q < RW; q++) {
                if (r + q >= rows) break;
                float d, sv[DV8T_MAX];
                dv8T_unit<TY>(row + (size_t)q * rb, ub + l, l, T, xs, d, sv);
#pragma unroll
                for (int t = 0; t < DV8T_MAX; t++)
                    if (t < T) {
                        if (h == 0) sa[q][t] = sv[t];
                        else acc[q][t] = dv8T_pairT<TY>(acc[q][t], da[q], sa[q][t], d, sv[t]);
                    }
                if (h == 0) da[q] = d;
            }
        }
        const int ua = ca * 32 + l;
        if (ua < units && ua + 32 * S >= units)                  /* k_dv8's lone last unit */
#pragma unroll
            for (int q = 0; q < RW; q++) {
                if (r + q >= rows) break;
#pragma unroll
                for (int t = 0; t < DV8T_MAX; t++)
                    if (t < T) acc[q][t] = dv8T_oneT<TY>(acc[q][t], da[q], sa[q][t]);
            }
    }
#pragma unroll
    for (int q = 0; q < RW; q++)
#pragma unroll
        for (int t = 0; t < DV8T_MAX; t++)
            for (int o = 16; o; o >>= 1) acc[q][t] += __shfl_xor_sync(0xffffffffu, acc[q][t], o);
}
/* the T-token rows of a long-row matrix (32 lanes a row, no split warps): k_dv8 gives row r to one warp; here each
   warp takes RW rows (bid * 8 + warp) * RW, the block shares each staged chunk. (k_dv8's tree, then its write.) */
template <int TY, int RW>
static __device__ __forceinline__ void dv8T_smem(const uint8_t* W, int rows, int units, long long rb, const float* X,
                                                 int cols, float* Y, int bid, int T, float4 (*xs)[256]) {
    const int warp = threadIdx.x / 32, l = threadIdx.x & 31;
    const int r = (bid * 8 + warp) * RW;
    float acc[RW][DV8T_MAX];
    dv8T_slice<TY, RW>(W + (size_t)r * rb, rb, rows, r, units, 0, 1, X, cols, T, xs, acc);
    if (l == 0)
#pragma unroll
        for (int q = 0; q < RW; q++)
            if (r + q < rows)
#pragma unroll
                for (int t = 0; t < DV8T_MAX; t++)
                    if (t < T) Y[(size_t)t * rows + r + q] = acc[q][t];
}
/* the T-token rows of a split-warp matrix (S slices a row: k_dv8 sums each slice's warp, then adds the S sums in
   order from 0) across blocks: block b = row group b / S (8 * RW rows), slice b % S. Each warp's slice sums go to
   P[slice][t][row]; the row group's last block to finish (C[group] counts them) adds the S partials in k_dv8's order
   and writes Y, and leaves C at 0 for the next launch. */
template <int TY, int RW>
static __device__ __forceinline__ void dv8T_smem_split(const uint8_t* W, int rows, int units, long long rb,
                                                       const float* X, int cols, float* Y, int S, int bid, int T,
                                                       float4 (*xs)[256], float* P, int* C) {
    __shared__ int last_;
    const int warp = threadIdx.x / 32, l = threadIdx.x & 31;
    const int grp = bid / S, ws = bid - grp * S;
    const int r = (grp * 8 + warp) * RW;
    float acc[RW][DV8T_MAX];
    dv8T_slice<TY, RW>(W + (size_t)r * rb, rb, rows, r, units, ws, S, X, cols, T, xs, acc);
    if (l == 0)
#pragma unroll
        for (int q = 0; q < RW; q++)
            if (r + q < rows)
#pragma unroll
                for (int t = 0; t < DV8T_MAX; t++)
                    if (t < T) P[((size_t)ws * T + t) * rows + r + q] = acc[q][t];
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last_ = atomicAdd(C + grp, 1) == S - 1;
    __syncthreads();
    if (!last_) return;
    __threadfence();
    const int r0 = grp * 8 * RW, nr = min(8 * RW, rows - r0);
    for (int i = threadIdx.x; i < nr * T; i += blockDim.x) {
        const int t = i / nr, rr = r0 + i - t * nr;
        float x = 0.f;
        for (int k = 0; k < S; k++) x += __ldcg(P + ((size_t)k * T + t) * rows + rr);
        Y[(size_t)t * rows + rr] = x;
    }
    if (threadIdx.x == 0) C[grp] = 0;
}
/* the T-token rows of a short-row Q8R matrix (8 or 16 units a row: units lanes a row, 32 / units rows a warp, one
   unit a lane, no pairs in k_dv8): the block stages all T tokens' inputs once; k_dv8's rows a block and lane tree */
template <int TY, int RW>
static __device__ __forceinline__ void dv8T_smem_short(const uint8_t* W, int rows, int units, long long rb,
                                                       const float* X, int cols, float* Y, int bid, int T,
                                                       float4 (*xs)[256]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, lpr = units, rpw = 32 / lpr;
    const int sub = lane / lpr, l = lane % lpr;
    const int r = (bid * 8 * rpw + warp * rpw + sub) * RW;
    dv8T_stage<TY>(X, cols, 0, units, T, xs);
    __syncthreads();
    float acc[RW][DV8T_MAX];
#pragma unroll
    for (int q = 0; q < RW; q++)
#pragma unroll
        for (int t = 0; t < DV8T_MAX; t++) acc[q][t] = 0.f;
    const uint8_t* row = W + (size_t)r * rb;
#pragma unroll
    for (int q = 0; q < RW; q++) {
        if (r + q >= rows) break;
        float d, sv[DV8T_MAX];
        dv8T_unit<TY>(row + (size_t)q * rb, l, l, T, xs, d, sv);
#pragma unroll
        for (int t = 0; t < DV8T_MAX; t++)
            if (t < T) acc[q][t] = dv8T_oneT<TY>(acc[q][t], d, sv[t]);
    }
#pragma unroll
    for (int q = 0; q < RW; q++)
#pragma unroll
        for (int t = 0; t < DV8T_MAX; t++)
            for (int o = lpr / 2; o; o >>= 1) acc[q][t] += __shfl_xor_sync(0xffffffffu, acc[q][t], o);
    if (l == 0)
#pragma unroll
        for (int q = 0; q < RW; q++)
            if (r + q < rows)
#pragma unroll
                for (int t = 0; t < DV8T_MAX; t++)
                    if (t < T) Y[(size_t)t * rows + r + q] = acc[q][t];
}
template <int TY, int RW, bool SM = false>
static __device__ __forceinline__ void dv8T_body(const uint8_t* W, int rows, int cols, long long rb, const float* X,
                                                 float* Y, int split, int bid, int T, float4 (*xs)[256],
                                                 float* P = nullptr, int* C = nullptr) {
    __shared__ float part_[8][RW][DV8T_MAX];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int units = dv8_units(TY, cols), lpr = units >= 32 ? 32 : units, rpw = 32 / lpr;
    const int sub = lane / lpr, l = lane % lpr, ws = warp % split;
    const int r = (bid * (8 / split) * rpw + (warp / split) * rpw + sub) * RW;
    float acc[RW][DV8T_MAX];
#pragma unroll
    for (int q = 0; q < RW; q++)
#pragma unroll
        for (int t = 0; t < DV8T_MAX; t++) acc[q][t] = 0.f;
    if (SM) {                                    /* k_dv8Ts / k_dv8mTs: only matrices that dv8T_smem_ok */
        if (units < 32) dv8T_smem_short<TY, RW>(W, rows, units, rb, X, cols, Y, bid, T, xs);
        else if (split > 1) dv8T_smem_split<TY, RW>(W, rows, units, rb, X, cols, Y, split, bid, T, xs, P, C);
        else dv8T_smem<TY, RW>(W, rows, units, rb, X, cols, Y, bid, T, xs);
        return;
    }
    if (r < rows && sub < rpw) {
        const uint8_t* row = W + (size_t)r * rb;
        const int step = lpr * split;
        int u = ws * lpr + l;
        float xa[DvN<TY>::N], xb[DvN<TY>::N];
        /* k_dv8's loop with the tokens inside each unit pair: each token's inputs are loaded once for the RW rows
           and its products are k_dv8's own (dv8_ux); a unit's weights come from memory for the first token and
           from the L1 cache for the next ones (a warp's units: RW x 2 x 32 x 34 bytes) */
        for (; u + step < units; u += 2 * step) {
#pragma unroll
            for (int t = 0; t < DV8T_MAX; t++) {
                if (t >= T) break;
                dv8_ldx<TY>(X + (size_t)t * cols, u, xa);
                dv8_ldx<TY>(X + (size_t)t * cols, u + step, xb);
#pragma unroll
                for (int q = 0; q < RW; q++) {
                    if (RW > 1 && r + q >= rows) break;
                    const float a = dv8_ux<TY>(row + (size_t)q * rb, u, xa), b = dv8_ux<TY>(row + (size_t)q * rb, u + step, xb);
                    acc[q][t] += a + b;
                }
            }
        }
        if (u < units) {
#pragma unroll
            for (int t = 0; t < DV8T_MAX; t++) {
                if (t >= T) break;
                dv8_ldx<TY>(X + (size_t)t * cols, u, xa);
#pragma unroll
                for (int q = 0; q < RW; q++) {
                    if (RW > 1 && r + q >= rows) break;
                    acc[q][t] += dv8_ux<TY>(row + (size_t)q * rb, u, xa);
                }
            }
        }
    }
#pragma unroll
    for (int q = 0; q < RW; q++)
#pragma unroll
        for (int t = 0; t < DV8T_MAX; t++)
            for (int o = lpr / 2; o; o >>= 1) acc[q][t] += __shfl_xor_sync(0xffffffffu, acc[q][t], o);
    if (split > 1) {
        if (lane == 0)
#pragma unroll
            for (int q = 0; q < RW; q++)
#pragma unroll
                for (int t = 0; t < DV8T_MAX; t++) part_[warp][q][t] = acc[q][t];
        __syncthreads();
        if (ws == 0 && lane == 0)
#pragma unroll
            for (int q = 0; q < RW; q++) {
                if (r + q >= rows) break;
                for (int t = 0; t < T; t++) {
                    float x = 0.f;
                    for (int k = 0; k < split; k++) x += part_[warp + k][q][t];
                    Y[(size_t)t * rows + r + q] = x;
                }
            }
    } else if (l == 0 && sub < rpw) {
#pragma unroll
        for (int q = 0; q < RW; q++)
            if (r + q < rows)
#pragma unroll
                for (int t = 0; t < DV8T_MAX; t++)          /* unrolled: acc stays in registers */
                    if (t < T) Y[(size_t)t * rows + r + q] = acc[q][t];
    }
}
static __device__ __forceinline__ void dv8T_any(int ty, const uint8_t* W, int rows, int cols, long long rb,
                                                const float* X, float* Y, int split, int bid, int T,
                                                float4 (*xs)[256]) {
#define DV8T_RW(TYC) do {                                                                                     \
        if (split >= 64 && XG_DV8T_RWMAX >= 4) dv8T_body<TYC, 4>(W, rows, cols, rb, X, Y, split & 15, bid, T, xs);    \
        else if (split >= 32 && XG_DV8T_RWMAX >= 2) dv8T_body<TYC, 2>(W, rows, cols, rb, X, Y, split & 15, bid, T, xs);                      \
        else dv8T_body<TYC, 1>(W, rows, cols, rb, X, Y, split & 15, bid, T, xs);                                        \
    } while (0)
    if (ty == T_Q8_0) DV8T_RW(T_Q8_0);
    else if (ty == T_Q8R) DV8T_RW(T_Q8R);
    else if (ty == T_BF16) DV8T_RW(T_BF16);
    else DV8T_RW(T_F32);
#undef DV8T_RW
}
extern "C" __global__ void __launch_bounds__(256, XG_DV8MINB) k_dv8T(int ty, const uint8_t* W, int rows, int cols,
                                                                    long long rb, const float* X, float* Y, int split,
                                                                    int T) {
    float4 (*xs)[256] = nullptr;                                 /* (dv8T_smem: k_dv8Ts / k_dv8mTs) */
    dv8T_any(ty, W, rows, cols, rb, X, Y, split, blockIdx.x, T, xs);
}
extern "C" __global__ void __launch_bounds__(256, XG_DV8MINB) k_dv8mT(const long long* desc, int nm, const float* X,
                                                                     int T) {
    float4 (*xs)[256] = nullptr;
    int i = 0;
    while (i + 1 < nm && (long long)blockIdx.x >= desc[(i + 1) * 8 + 7]) i++;
    const long long* d = desc + i * 8;
    dv8T_any((int)d[3], (const uint8_t*)d[0], (int)d[4], (int)d[5], d[2], X, (float*)d[1], (int)d[6],
             (int)(blockIdx.x - d[7]), T, xs);
}

/* k_dv8Ts / k_dv8mTs: k_dv8T / k_dv8mT for the Q8R / BF16 / F32 matrices of the host's dv8T_smem_ok, on dv8T_smem
   (rows of 32+ units: 8 * RW rows a block), dv8T_smem_split (split-warp rows, k_dv8mTs only) and dv8T_smem_short
   (Q8R rows of 8 or 16 units: k_dv8's rows a block); their own kernels, so the other paths' registers do not limit
   their occupancy */
static __device__ __forceinline__ void dv8Ts_any(int ty, const uint8_t* W, int rows, int cols, long long rb,
                                                 const float* X, float* Y, int split, int bid, int T,
                                                 float4 (*xs)[256], float* P, int* C) {
    const int S = split & 15;
#define DV8TS_RW(TYC) do {                                                                                     \
        if (split >= 64 && XG_DV8T_RWMAX >= 4) dv8T_body<TYC, 4, true>(W, rows, cols, rb, X, Y, S, bid, T, xs, P, C);  \
        else if (split >= 32 && XG_DV8T_RWMAX >= 2) dv8T_body<TYC, 2, true>(W, rows, cols, rb, X, Y, S, bid, T, xs, P, C); \
        else dv8T_body<TYC, 1, true>(W, rows, cols, rb, X, Y, S, bid, T, xs, P, C);                                 \
    } while (0)
    if (ty == T_Q8R) DV8TS_RW(T_Q8R);
    else if (ty == T_BF16) DV8TS_RW(T_BF16);
    else DV8TS_RW(T_F32);
#undef DV8TS_RW
}
extern "C" __global__ void __launch_bounds__(256, XG_DV8TSMINB) k_dv8Ts(int ty, const uint8_t* W, int rows, int cols,
                                                                       long long rb, const float* X, float* Y,
                                                                       int split, int T) {
    __shared__ float4 xs[DV8T_MAX][256];
    dv8Ts_any(ty, W, rows, cols, rb, X, Y, split, blockIdx.x, T, xs, nullptr, nullptr);   /* (no split rows here) */
}
extern "C" __global__ void __launch_bounds__(256, XG_DV8TSMINB) k_dv8mTs(const long long* desc, int nm, const float* X,
                                                                        int T) {
    __shared__ float4 xs[DV8T_MAX][256];
    int i = 0;
    while (i + 1 < nm && (long long)blockIdx.x >= desc[(i + 1) * 10 + 7]) i++;
    const long long* d = desc + i * 10;          /* k_dv8mT's 8 fields, then the split rows' partials and counters */
    dv8Ts_any((int)d[3], (const uint8_t*)d[0], (int)d[4], (int)d[5], d[2], X, (float*)d[1], (int)d[6],
              (int)(blockIdx.x - d[7]), T, xs, (float*)d[8], (int*)d[9]);
}

/* ---------------------------------------------------------------- fused one-token steps (the decode graphs) */
/* The steps between the matrix products of one decode token, each as one kernel (they were 4-30 small PyTorch
   kernels each). Same formulas as kindi/qwen4exp_ref.py; fp32. */

static __device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
/* sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets the result */
static __device__ __forceinline__ float block_sum(float v, float* sh32) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh32[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; i++) t += sh32[i];
    return t;
}
static __device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
static __device__ __forceinline__ float silu_(float x) { return x / (1.f + expf(-x)); }

/* out[g][c] = h[g][c] * rsqrt(mean_c h[g][c]^2 + eps) * w[g * n + c]; one block per group g */
extern "C" __global__ void k_rms_g(const float* h, const float* w, float* out, int n, float eps) {
    __shared__ float sh32[32];
    const float* x = h + (size_t)blockIdx.x * n;
    float v = 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) v += x[c] * x[c];
    const float r = rsqrtf(block_sum(v, sh32) / n + eps);
    for (int c = threadIdx.x; c < n; c += blockDim.x)
        out[(size_t)blockIdx.x * n + c] = x[c] * r * w[(size_t)blockIdx.x * n + c];
}
/* x = silu(x * s) in place */
extern "C" __global__ void k_silu_s(float* x, int n, float s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu_(x[i] * s);
}
/* the gated-residual mixer's output: x[c] = mean_g sigmoid(u[g][c]) * hn[g][c]; wr[g] = 2 sigmoid(inj[g] / hc)
   (inj may be null: no write gates) */
extern "C" __global__ void k_mix_out(const float* u, const float* hn, const float* inj, float* x, float* wr, int G,
                                     int n, float hc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < n) {
        float acc = 0.f;
        for (int g = 0; g < G; g++) acc += sigm(u[(size_t)g * n + c]) * hn[(size_t)g * n + c];
        x[c] = acc / G;
    }
    if (inj && blockIdx.x == 0 && threadIdx.x < G) wr[threadIdx.x] = 2.f * sigm(inj[threadIdx.x] / hc);
}
/* the residual write: out[g][c] = hin[g][c] + (y[c] + sigmoid(sdot) * y2[c]) * wr[g]  (y2 null: no second term) */
extern "C" __global__ void k_write(const float* hin, const float* y, const float* y2, const float* sdot,
                                   const float* wr, float* out, int G, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= G * n) return;
    const int g = i / n, c = i % n;
    float v = y[c];
    if (y2) v += sigm(sdot[0]) * y2[c];
    out[i] = hin[i] + v * wr[g];
}
/* k_write_rms: k_write (y given) or k_combine_sel + k_write (hotp given: y[c] the routed experts' combine), then
   k_rms_g of the written streams: grid G (one block a stream), 1024 threads, n <= 4096. Each value is the same
   expression as in those kernels (the combine's rounded steps, the write's), and the norm's sum of squares is
   k_rms_g's: 256 threads, thread t over c = t, t + 256, ..., then the warp sums and the 8 warps' sum in order (its
   block_sum at 256 threads); so out and hn have their bits. One launch instead of two or three (1.2 decode). */
extern "C" __global__ void __launch_bounds__(1024) k_write_rms(int nsel, const float* w, const int* idx,
        const int* slotmap, const float* hotp, const float* coldp, const float* y, const float* hin, const float* y2,
        const float* sdot, const float* wr, float* out, const float* nw, float* hn, int n, float eps) {
    __shared__ float os[4096], ws[16], sh32[32];
    __shared__ const float* src[16];
    const int g = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    if (hotp && tid < nsel) {
        src[tid] = (slotmap[idx[tid]] >= 0 ? hotp : coldp) + (size_t)tid * n;
        ws[tid] = w[tid];
    }
    __syncthreads();
    const float sg = y2 ? sigm(sdot[0]) : 0.f, wg = wr[g];
    for (int c = tid; c < n; c += blockDim.x) {
        float yc;
        if (hotp) {
            float acc = 0.f;
            for (int s = 0; s < nsel; s++) acc = __fadd_rn(acc, __fmul_rn(ws[s], src[s][c]));
            yc = acc;
        } else {
            yc = y[c];
        }
        const int i = g * n + c;
        float t = yc;
        if (y2) t += sg * y2[c];
        const float o = hin[i] + t * wg;
        out[i] = o;
        os[c] = o;
    }
    __syncthreads();
    float v = 0.f;
    if (tid < 256)
        for (int c = tid; c < n; c += 256) v += os[c] * os[c];
    v = warp_sum(v);
    if (lane == 0 && wp < 8) sh32[wp] = v;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; i++) tot += sh32[i];
    const float r = rsqrtf(tot / n + eps);
    for (int c = tid; c < n; c += blockDim.x) hn[(size_t)g * n + c] = os[c] * r * nw[(size_t)g * n + c];
}
/* out[0] = sum x[c] v[c]; one block */
extern "C" __global__ void k_dot(const float* x, const float* v, int n, float* out) {
    __shared__ float sh32[32];
    float a = 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) a += x[c] * v[c];
    a = block_sum(a, sh32);
    if (threadIdx.x == 0) out[0] = a;
}
/* SwiGLU of the shared expert: out = silu(g) * u */
extern "C" __global__ void k_swiglu(const float* g, const float* u, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = silu_(g[i]) * u[i];
}
/* the router: softmax over n logits, the k largest (ties: the lower index), their probabilities renormalized to
   sum 1; one block of n threads (n <= 1024) */
/* the router's top k of pv[0..blockDim) (probabilities; -1 = none): the same choice and order as k rounds of a block
   argmax (the largest value, ties to the lower index), in two stages without k block barriers: each warp takes its
   own top k (warp argmax rounds, no barrier; the block's top k are among them), then warp 0 takes the top k of the
   warps' candidates. idx/top as the rounds wrote them. (KINDI_QXG_ROUTER2) */
#ifndef XG_ROUTER2
#define XG_ROUTER2 1
#endif
static __device__ __forceinline__ void router_topk2(const float* pv, int k, int* idx, float* top, float* cv, int* ci) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, nw = blockDim.x >> 5;
    float v = pv[t];
    for (int r = 0; r < k; r++) {
        float bv = v;
        int bi = t;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { cv[w * k + r] = bv; ci[w * k + r] = bi; }
        if (bi == t) v = -1.f;
    }
    __syncthreads();
    if (w == 0) {
        const int nc = nw * k;
        float mv[16];
        int mi[16];
        int cnt = 0;
        for (int j = lane; j < nc && cnt < 16; j += 32) { mv[cnt] = cv[j]; mi[cnt] = ci[j]; cnt++; }
        for (int r = 0; r < k; r++) {
            float bv = -2.f;
            int bi = 0x7fffffff;
            for (int j = 0; j < cnt; j++)
                if (mv[j] > bv || (mv[j] == bv && mi[j] < bi)) { bv = mv[j]; bi = mi[j]; }
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { idx[r] = bi; top[r] = bv; }
            for (int j = 0; j < cnt; j++)
                if (mi[j] == bi) mv[j] = -2.f;
        }
    }
    __syncthreads();
}
extern "C" __global__ void k_router(const float* logit, int n, int k, int* idx, float* top) {
    __shared__ float sh32[32], pv[1024], tv[32];
    __shared__ int ti[32];
    const int t = threadIdx.x;
    const float x = t < n ? logit[t] : __int_as_float(0xff800000);
    float m = x;                                           /* block max */
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads();
    if ((t & 31) == 0) sh32[t >> 5] = m;
    __syncthreads();
    m = __int_as_float(0xff800000);
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) m = fmaxf(m, sh32[i]);
    const float e = t < n ? expf(x - m) : 0.f;
    const float sum = block_sum(e, sh32);
    pv[t] = t < n ? e / sum : -1.f;
    __syncthreads();
    if (XG_ROUTER2 && k <= 32 && (int)(blockDim.x >> 5) * k <= 512) {
        __shared__ float cv_[512];
        __shared__ int ci_[512];
        router_topk2(pv, k, idx, top, cv_, ci_);
    } else
    for (int r = 0; r < k; r++) {                          /* k rounds of a block argmax */
        float bv = pv[t];
        int bi = t;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        __syncthreads();
        if ((t & 31) == 0) { tv[t >> 5] = bv; ti[t >> 5] = bi; }
        __syncthreads();
        if (t == 0) {
            float b = tv[0];
            int bi2 = ti[0];
            for (int i = 1; i < (int)(blockDim.x >> 5); i++)
                if (tv[i] > b || (tv[i] == b && ti[i] < bi2)) { b = tv[i]; bi2 = ti[i]; }
            idx[r] = bi2;
            top[r] = b;
            pv[bi2] = -1.f;
        }
        __syncthreads();
    }
    if (t == 0) {
        float s = 0.f;
        for (int r = 0; r < k; r++) s += top[r];
        for (int r = 0; r < k; r++) top[r] = top[r] / s;
    }
}
/* the causal conv of Gated DeltaNet for one new position, per channel c: y = silu(sum_j w[c][j] full[j]) with
   full = (state[0..kw-2][c], x[c]); the state shifts by one in place (each thread owns its channel) */
extern "C" __global__ void k_conv1(const float* x, float* state, const float* w, float* y, int C, int kw) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float acc = 0.f;
    for (int j = 0; j < kw - 1; j++) acc += w[(size_t)c * kw + j] * state[(size_t)j * C + c];
    acc += w[(size_t)c * kw + kw - 1] * x[c];
    for (int j = 0; j < kw - 2; j++) state[(size_t)j * C + c] = state[(size_t)(j + 1) * C + c];
    state[(size_t)(kw - 2) * C + c] = x[c];
    y[c] = silu_(acc);
}
/* the delta rule for one token. conv: the conv outputs [q (nk x 128) | k (nk x 128) | v (nv x 128)]; V head h uses
   QK head h % nk (the file's tile order). Block (h, cc): columns 32 cc .. + 31 of head h's 128 x 128 state; warp r
   of the 4 holds rows 32 r .. + 31 of those columns. out: the raw head outputs [nv][128] (the gated norm is k_gnorm). */
extern "C" __global__ void k_gdn1(int nk, const float* conv, const float* b, const float* a, const float* ssm_a,
                                  const float* dtb, float* S, float* out) {
    __shared__ float sq[128], sk[128], red[4][32], nrm[2];
    const int h = blockIdx.x, cc = blockIdx.y, t = threadIdx.x, jl = t & 31, r = t >> 5;
    const int j = cc * 32 + jl, kh = h % nk;
    sq[t] = conv[kh * 128 + t];
    sk[t] = conv[nk * 128 + kh * 128 + t];
    __syncthreads();
    if (r < 2) {
        const float* src = r == 0 ? sq : sk;
        float v = 0.f;
        for (int i = jl; i < 128; i += 32) v += src[i] * src[i];
        v = warp_sum(v);
        if (jl == 0) nrm[r] = v;
    }
    __syncthreads();
    const float qs = rsqrtf(nrm[0] + 1e-6f) / sqrtf(128.f), ks = rsqrtf(nrm[1] + 1e-6f);
    const float bt = sigm(b[h]);
    const float xa = a[h] + dtb[h];
    const float dec = expf(ssm_a[h] * (xa > 20.f ? xa : log1pf(expf(xa))));
    float* Sh = S + (size_t)h * 128 * 128;
    float sv[32], pm = 0.f;
    for (int ii = 0; ii < 32; ii++) {
        const int i = r * 32 + ii;
        sv[ii] = Sh[i * 128 + j] * dec;
        pm += sv[ii] * (sk[i] * ks);
    }
    red[r][jl] = pm;
    __syncthreads();
    const float mem = red[0][jl] + red[1][jl] + red[2][jl] + red[3][jl];
    const float delta = (conv[2 * nk * 128 + h * 128 + j] - mem) * bt;
    __syncthreads();
    float po = 0.f;
    for (int ii = 0; ii < 32; ii++) {
        const int i = r * 32 + ii;
        sv[ii] += (sk[i] * ks) * delta;
        po += sv[ii] * (sq[i] * qs);
        Sh[i * 128 + j] = sv[ii];
    }
    red[r][jl] = po;
    __syncthreads();
    if (r == 0) out[h * 128 + j] = red[0][jl] + red[1][jl] + red[2][jl] + red[3][jl];
}
/* the gated norm of Gated DeltaNet: o = x * rsqrt(mean x^2 + eps) * w * sigmoid(z), per head of 128; block per head */
extern "C" __global__ void k_gnorm(const float* x, const float* z, const float* w, float* o, float eps) {
    __shared__ float sh32[32];
    const int h = blockIdx.x, j = threadIdx.x;
    const float v = x[h * 128 + j];
    const float r = rsqrtf(block_sum(v * v, sh32) / 128.f + eps);
    o[h * 128 + j] = v * r * w[j] * sigm(z[h * 128 + j]);
}
/* k_gnorm with the SiLU gate of qwen35moe: o = x * rsqrt(mean x^2 + eps) * w * z * sigmoid(z) */
extern "C" __global__ void k_gnorm_silu(const float* x, const float* z, const float* w, float* o, float eps) {
    __shared__ float sh32[32];
    const int h = blockIdx.x, j = threadIdx.x;
    const float v = x[h * 128 + j];
    const float r = rsqrtf(block_sum(v * v, sh32) / 128.f + eps);
    const float g = z[h * 128 + j];
    o[h * 128 + j] = v * r * w[j] * (g * sigm(g));
}

/* ---------------------------------------------------------------- the multi-token window's steps, T tokens a launch
   Token t = blockIdx.z (or a loop inside, for the steps that carry state from token to token); each token's
   operations are those of the one-token kernel above, in the same order, so a window's token t has the bits of the
   t-th one-token step. ld*: the distance between two tokens' rows (floats). */
extern "C" __global__ void k_rms_gT(const float* h, const float* w, float* out, int n, float eps, long long ld) {
    __shared__ float sh32[32];
    const long long o = (long long)blockIdx.z * ld;
    const float* x = h + o + (size_t)blockIdx.x * n;
    float v = 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) v += x[c] * x[c];
    const float r = rsqrtf(block_sum(v, sh32) / n + eps);
    for (int c = threadIdx.x; c < n; c += blockDim.x)
        out[o + (size_t)blockIdx.x * n + c] = x[c] * r * w[(size_t)blockIdx.x * n + c];
}
extern "C" __global__ void k_mix_outT(const float* u, const float* hn, const float* inj, float* x, float* wr, int G,
                                      int n, float hc, long long ldu, long long ldhn, long long ldinj, long long ldx,
                                      long long ldwr) {
    const int t = blockIdx.z;
    u += t * ldu; hn += t * ldhn; x += t * ldx;
    if (inj) { inj += t * ldinj; wr += t * ldwr; }
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < n) {
        float acc = 0.f;
        for (int g = 0; g < G; g++) acc += sigm(u[(size_t)g * n + c]) * hn[(size_t)g * n + c];
        x[c] = acc / G;
    }
    if (inj && blockIdx.x == 0 && threadIdx.x < G) wr[threadIdx.x] = 2.f * sigm(inj[threadIdx.x] / hc);
}
extern "C" __global__ void k_writeT(const float* hin, const float* y, const float* y2, const float* sdot,
                                    const float* wr, float* out, int G, int n, long long ldh, long long ldy,
                                    long long ldwr) {
    const int t = blockIdx.z;
    hin += t * ldh; out += t * ldh; y += t * ldy; wr += t * ldwr;
    if (y2) { y2 += t * ldy; sdot += t; }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= G * n) return;
    const int g = i / n, c = i % n;
    float v = y[c];
    if (y2) v += sigm(sdot[0]) * y2[c];
    out[i] = hin[i] + v * wr[g];
}
extern "C" __global__ void k_dotT(const float* x, const float* v, int n, float* out, long long ldx) {
    __shared__ float sh32[32];
    x += blockIdx.z * ldx;
    float a = 0.f;
    for (int c = threadIdx.x; c < n; c += blockDim.x) a += x[c] * v[c];
    a = block_sum(a, sh32);
    if (threadIdx.x == 0) out[blockIdx.z] = a;
}
extern "C" __global__ void k_routerT(const float* logit, int n, int k, int* idx, float* top) {
    __shared__ float sh32[32], pv[1024], tv[32];
    __shared__ int ti[32];
    logit += (size_t)blockIdx.z * n; idx += (size_t)blockIdx.z * k; top += (size_t)blockIdx.z * k;
    const int t = threadIdx.x;
    const float x = t < n ? logit[t] : __int_as_float(0xff800000);
    float m = x;
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads();
    if ((t & 31) == 0) sh32[t >> 5] = m;
    __syncthreads();
    m = __int_as_float(0xff800000);
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) m = fmaxf(m, sh32[i]);
    const float e = t < n ? expf(x - m) : 0.f;
    const float sum = block_sum(e, sh32);
    pv[t] = t < n ? e / sum : -1.f;
    __syncthreads();
    if (XG_ROUTER2 && k <= 32 && (int)(blockDim.x >> 5) * k <= 512) {
        __shared__ float cv_[512];
        __shared__ int ci_[512];
        router_topk2(pv, k, idx, top, cv_, ci_);
    } else
    for (int r = 0; r < k; r++) {
        float bv = pv[t];
        int bi = t;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        __syncthreads();
        if ((t & 31) == 0) { tv[t >> 5] = bv; ti[t >> 5] = bi; }
        __syncthreads();
        if (t == 0) {
            float b = tv[0];
            int bi2 = ti[0];
            for (int i = 1; i < (int)(blockDim.x >> 5); i++)
                if (tv[i] > b || (tv[i] == b && ti[i] < bi2)) { b = tv[i]; bi2 = ti[i]; }
            idx[r] = bi2;
            top[r] = b;
            pv[bi2] = -1.f;
        }
        __syncthreads();
    }
    if (t == 0) {
        float s = 0.f;
        for (int r = 0; r < k; r++) s += top[r];
        for (int r = 0; r < k; r++) top[r] = top[r] / s;
    }
}
extern "C" __global__ void k_combine_selT(int nsel, int K, const float* w, const int* idx, const int* slotmap,
                                          const float* hotp, const float* coldp, float* out) {
    const int t = blockIdx.z;
    w += (size_t)t * nsel; idx += (size_t)t * nsel;
    hotp += (size_t)t * nsel * K; coldp += (size_t)t * nsel * K; out += (size_t)t * K;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    float acc = 0.f;
    for (int s = 0; s < nsel; s++) {
        const float v = slotmap[idx[s]] >= 0 ? hotp[(size_t)s * K + c] : coldp[(size_t)s * K + c];
        acc = __fadd_rn(acc, __fmul_rn(w[s], v));
    }
    out[c] = acc;
}
/* the causal conv for T tokens in order (each thread owns its channel); the state after token t -> hist[t] */
extern "C" __global__ void k_conv1T(const float* x, float* state, const float* w, float* y, int C, int kw, int T,
                                    long long ldx, float* hist) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int t = 0; t < T; t++) {
        const float* xt = x + t * ldx;
        float acc = 0.f;
        for (int j = 0; j < kw - 1; j++) acc += w[(size_t)c * kw + j] * state[(size_t)j * C + c];
        acc += w[(size_t)c * kw + kw - 1] * xt[c];
        for (int j = 0; j < kw - 2; j++) state[(size_t)j * C + c] = state[(size_t)(j + 1) * C + c];
        state[(size_t)(kw - 2) * C + c] = xt[c];
        y[(size_t)t * C + c] = silu_(acc);
        for (int j = 0; j < kw - 1; j++) hist[((size_t)t * (kw - 1) + j) * C + c] = state[(size_t)j * C + c];
    }
}
/* The delta rule for T tokens in order. In the compact layout only states that can be restored are written to history. */
template<bool Compact>
static __device__ __forceinline__ void gdn1_window(int nk, const float* conv, const float* b, const float* a,
                                                  const float* ssm_a, const float* dtb, float* S, float* out, int T,
                                                  long long ldconv, long long ldba, long long ldout, float* Shist) {
    __shared__ float sq[128], sk[128], red[4][32], nrm[2];
    const int h = blockIdx.x, cc = blockIdx.y, t = threadIdx.x, jl = t & 31, r = t >> 5;
    const int j = cc * 32 + jl, kh = h % nk;
    const int nv = gridDim.x;
    float* Sh = S + (size_t)h * 128 * 128;
    float sv[32];
    if (Compact)
        for (int ii = 0; ii < 32; ii++) sv[ii] = Sh[(r * 32 + ii) * 128 + j];
    for (int tok = 0; tok < T; tok++) {
        const float* cv = conv + tok * ldconv;
        __syncthreads();
        sq[t] = cv[kh * 128 + t];
        sk[t] = cv[nk * 128 + kh * 128 + t];
        __syncthreads();
        if (r < 2) {
            const float* src = r == 0 ? sq : sk;
            float v = 0.f;
            for (int i = jl; i < 128; i += 32) v += src[i] * src[i];
            v = warp_sum(v);
            if (jl == 0) nrm[r] = v;
        }
        __syncthreads();
        const float qs = rsqrtf(nrm[0] + 1e-6f) / sqrtf(128.f), ks = rsqrtf(nrm[1] + 1e-6f);
        const float bt = sigm(b[tok * ldba + h]);
        const float xa = a[tok * ldba + h] + dtb[h];
        const float dec = expf(ssm_a[h] * (xa > 20.f ? xa : log1pf(expf(xa))));
        float pm = 0.f;
        for (int ii = 0; ii < 32; ii++) {
            const int i = r * 32 + ii;
            sv[ii] = (Compact ? sv[ii] : Sh[i * 128 + j]) * dec;
            pm += sv[ii] * (sk[i] * ks);
        }
        red[r][jl] = pm;
        __syncthreads();
        const float mem = red[0][jl] + red[1][jl] + red[2][jl] + red[3][jl];
        const float delta = (cv[2 * nk * 128 + h * 128 + j] - mem) * bt;
        __syncthreads();
        float po = 0.f;
        const bool save = !Compact || tok + 1 < T;
        float* Hh = save ? Shist + ((size_t)tok * nv + h) * 128 * 128 : nullptr;
        for (int ii = 0; ii < 32; ii++) {
            const int i = r * 32 + ii;
            sv[ii] += (sk[i] * ks) * delta;
            po += sv[ii] * (sq[i] * qs);
            if (!Compact) Sh[i * 128 + j] = sv[ii];
            if (save) Hh[i * 128 + j] = sv[ii];
        }
        red[r][jl] = po;
        __syncthreads();
        if (r == 0) out[tok * ldout + h * 128 + j] = red[0][jl] + red[1][jl] + red[2][jl] + red[3][jl];
    }
    if (Compact)
        for (int ii = 0; ii < 32; ii++) Sh[(r * 32 + ii) * 128 + j] = sv[ii];
}
extern "C" __global__ void k_gdn1T(int nk, const float* conv, const float* b, const float* a, const float* ssm_a,
                                   const float* dtb, float* S, float* out, int T, long long ldconv, long long ldba,
                                   long long ldout, float* Shist) {
    gdn1_window<false>(nk, conv, b, a, ssm_a, dtb, S, out, T, ldconv, ldba, ldout, Shist);
}
extern "C" __global__ void k_gdn1T_compact(int nk, const float* conv, const float* b, const float* a,
                                           const float* ssm_a, const float* dtb, float* S, float* out, int T,
                                           long long ldconv, long long ldba, long long ldout, float* Shist) {
    gdn1_window<true>(nk, conv, b, a, ssm_a, dtb, S, out, T, ldconv, ldba, ldout, Shist);
}
extern "C" __global__ void k_gnormT(const float* x, const float* z, const float* w, float* o, float eps, long long ldx,
                                    long long ldz) {
    __shared__ float sh32[32];
    x += blockIdx.z * ldx; o += blockIdx.z * ldx; z += blockIdx.z * ldz;
    const int h = blockIdx.x, j = threadIdx.x;
    const float v = x[h * 128 + j];
    const float r = rsqrtf(block_sum(v * v, sh32) / 128.f + eps);
    o[h * 128 + j] = v * r * w[j] * sigm(z[h * 128 + j]);
}
extern "C" __global__ void k_gnormT_silu(const float* x, const float* z, const float* w, float* o, float eps,
                                         long long ldx, long long ldz) {
    __shared__ float sh32[32];
    x += blockIdx.z * ldx; o += blockIdx.z * ldx; z += blockIdx.z * ldz;
    const int h = blockIdx.x, j = threadIdx.x;
    const float v = x[h * 128 + j];
    const float r = rsqrtf(block_sum(v * v, sh32) / 128.f + eps);
    const float g = z[h * 128 + j];
    o[h * 128 + j] = v * r * w[j] * (g * sigm(g));
}

/* the whole matrix as fp32 (rows x cols, row-major), for prompt chunks: one dequantization, then a GEMM, instead of
   reading the quantized weights again for every 16 tokens */
extern "C" __global__ void k_deq(int ty, const uint8_t* W, int rows, int cols, long long rb, float* out) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * cols) return;
    const int r = (int)(i / cols), c = (int)(i % cols);
    out[i] = deq(ty, W + (size_t)r * rb, c >> 5, c & 31);
}

/* k_deq's values rounded to fp16 (round to nearest even): the weights of the fp16 prompt GEMMs */
extern "C" __global__ void k_deq16(int ty, const uint8_t* W, int rows, int cols, long long rb, unsigned short* out) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * cols) return;
    const int r = (int)(i / cols), c = (int)(i % cols);
    unsigned short hv;
#if QX_HIP
    hv = __builtin_bit_cast(unsigned short, (_Float16)deq(ty, W + (size_t)r * rb, c >> 5, c & 31));
#else
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hv) : "f"(deq(ty, W + (size_t)r * rb, c >> 5, c & 31)));
#endif
    out[i] = hv;
}

/* A block expands one contiguous Q8R group: 256 weights followed by eight FP16 scales. */
static __device__ __forceinline__ float q8r_expand(const uint8_t* weights) {
    const uint8_t* group = weights + (size_t)blockIdx.x * 272;
    return f16(group + 256 + 2 * (threadIdx.x >> 5)) * (float)(int8_t)group[threadIdx.x];
}

extern "C" __global__ void k_deq_q8r(const uint8_t* weights, float* out) {
    out[(size_t)blockIdx.x * 256 + threadIdx.x] = q8r_expand(weights);
}

extern "C" __global__ void k_deq16_q8r(const uint8_t* weights, unsigned short* out) {
    const float value = q8r_expand(weights);
    unsigned short rounded;
#if QX_HIP
    rounded = __builtin_bit_cast(unsigned short, (_Float16)value);
#else
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(rounded) : "f"(value));
#endif
    out[(size_t)blockIdx.x * 256 + threadIdx.x] = rounded;
}

/* Four consecutive codes share one scale. Load them as one word and store four rounded halves together. */
extern "C" __global__ void k_deq16_q8r_vec4(const uint8_t* weights, ushort4* out, size_t vectors) {
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= vectors) return;
    const uint8_t* group = weights + (index / 64) * 272;
    const unsigned word = index % 64;
    const float scale = f16(group + 256 + 2 * (word / 8));
    const uint32_t codes = reinterpret_cast<const uint32_t*>(group)[word];
    out[index] = make_ushort4(f2h_bits(scale * (float)(int8_t)codes),
                              f2h_bits(scale * (float)(int8_t)(codes >> 8)),
                              f2h_bits(scale * (float)(int8_t)(codes >> 16)),
                              f2h_bits(scale * (float)(int8_t)(codes >> 24)));
}

/* ---------------------------------------------------------------- the draft chain (MTP head, on the card) */
/* the draft's pick from logits [n] of the draft vocabulary: the largest (the lowest index on a tie), its softmax
   probability over the n, its index sel[0] and the token it stands for, tok[0] = map[sel[0]]. One block of 1024. */
extern "C" __global__ void k_pick(const float* x, int n, const int* map, int* tok, int* sel, float* prob) {
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float sh32[32];
    float bv = -3.0e38f;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x[i];
        if (v > bv) { bv = v; bi = i; }                   /* i grows: the first of equal values stays */
    }
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, bv, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, bi, o);
        if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    bv = sv[0]; bi = si[0];
    for (int k = 1; k < nw; k++)
        if (sv[k] > bv || (sv[k] == bv && si[k] < bi)) { bv = sv[k]; bi = si[k]; }
    float e = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) e += expf(x[i] - bv);
    e = block_sum(e, sh32);
    if (threadIdx.x == 0) {
        sel[0] = bi;
        tok[0] = map[bi];
        prob[0] = 1.f / e;
    }
}

/* row sel[0] of W (rows of rb bytes, cols values) as fp32: the next draft step's token embedding */
extern "C" __global__ void k_deq_row(int ty, const uint8_t* W, int cols, long long rb, const int* sel, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    out[c] = deq(ty, W + (size_t)sel[0] * rb, c >> 5, c & 31);
}

/* ---------------------------------------------------------------- Gated DeltaNet */
/* q, k [T][nk][128] (L2-normed, q scaled), v [T][nv][128], g, beta [T][nv]; S [nv][128][128] (in and out);
   out [T][nv][128]. Block h, thread j: column j of S of V head h. */
extern "C" __global__ void k_gdn(int T, int nk, int nv, const float* q, const float* k, const float* v, const float* g,
                      const float* beta, float* S, float* out) {
    const int h = blockIdx.x, j = threadIdx.x, kh = h % nk;
    __shared__ float sk[2][128], sq[2][128];
    float s[128];
    float* Sh = S + (size_t)h * 128 * 128;
    for (int i = 0; i < 128; i++) s[i] = Sh[i * 128 + j];
    /* the next token's inputs load during this token's work (the same operations in the same order as before) */
    float nk_ = 0.f, nq_ = 0.f, nv_ = 0.f, ng_ = 0.f, nb_ = 0.f;
    if (T > 0) { nk_ = k[(size_t)kh * 128 + j]; nq_ = q[(size_t)kh * 128 + j]; nv_ = v[(size_t)h * 128 + j]; ng_ = g[h]; nb_ = beta[h]; }
    for (int t = 0; t < T; t++) {
        const int pb = t & 1;
        sk[pb][j] = nk_;
        sq[pb][j] = nq_;
        const float vj = nv_, gg = ng_, bt = nb_;
        __syncthreads();
        if (t + 1 < T) {
            nk_ = k[((size_t)(t + 1) * nk + kh) * 128 + j];
            nq_ = q[((size_t)(t + 1) * nk + kh) * 128 + j];
            nv_ = v[((size_t)(t + 1) * nv + h) * 128 + j];
            ng_ = g[(size_t)(t + 1) * nv + h];
            nb_ = beta[(size_t)(t + 1) * nv + h];
        }
        const float dec = expf(gg);
        float mem = 0.f;
        for (int i = 0; i < 128; i++) { s[i] *= dec; mem += s[i] * sk[pb][i]; }
        const float delta = (vj - mem) * bt;
        float o = 0.f;
        for (int i = 0; i < 128; i++) { s[i] += sk[pb][i] * delta; o += s[i] * sq[pb][i]; }
        out[((size_t)t * nv + h) * 128 + j] = o;
    }
    for (int i = 0; i < 128; i++) Sh[i * 128 + j] = s[i];
}

/* k_gdn with each V head's 128 state columns split over 4 blocks (grid (nv, 4)): block (h, cc), thread t keeps
   column 32 cc + (t & 31) for rows 32 (t >> 5) .. + 31 in registers; the two row sums of a token (mem, o) are taken
   per 32 rows and then added in row-group order, as k_gdn1T does (the window's order, not k_gdn's). 4x the blocks
   and a quarter of the serial chain per token. Same inputs and outputs as k_gdn. */
template <int Columns>
static __device__ __forceinline__ void gdn_columns(int T, int nk, int nv, const float* q, const float* k, const float* v,
                                                   const float* g, const float* beta, float* S, float* out) {
    constexpr int threads = 4 * Columns;
    constexpr int loads = 128 / threads;
    __shared__ float sq[2][128], sk[2][128], red[2][4][Columns];
    const int h = blockIdx.x, t = threadIdx.x, jl = t % Columns, r = t / Columns;
    const int j = blockIdx.y * Columns + jl, kh = h % nk;
    float s[32];
    float* Sh = S + (size_t)h * 128 * 128;
#pragma unroll
    for (int ii = 0; ii < 32; ii++) s[ii] = Sh[(r * 32 + ii) * 128 + j];
    /* the next token's inputs are loaded during this token's work (registers), so their latency is hidden */
    float nk_[loads] = {}, nq_[loads] = {}, nv_ = 0.f, ng_ = 0.f, nb_ = 0.f;
    if (T > 0) {
#pragma unroll
        for (int u = 0; u < loads; u++) {
            const size_t qi = (size_t)kh * 128 + t + u * threads;
            nk_[u] = k[qi]; nq_[u] = q[qi];
        }
        nv_ = v[(size_t)h * 128 + j]; ng_ = g[h]; nb_ = beta[h];
    }
    for (int tok = 0; tok < T; tok++) {
        const int pb = tok & 1;
#pragma unroll
        for (int u = 0; u < loads; u++) {
            sk[pb][t + u * threads] = nk_[u];
            sq[pb][t + u * threads] = nq_[u];
        }
        const float vj = nv_, gg = ng_, bt = nb_;
        __syncthreads();
        if (tok + 1 < T) {
#pragma unroll
            for (int u = 0; u < loads; u++) {
                const size_t qi = ((size_t)(tok + 1) * nk + kh) * 128 + t + u * threads;
                nk_[u] = k[qi]; nq_[u] = q[qi];
            }
            nv_ = v[((size_t)(tok + 1) * nv + h) * 128 + j];
            ng_ = g[(size_t)(tok + 1) * nv + h];
            nb_ = beta[(size_t)(tok + 1) * nv + h];
        }
        const float dec = expf(gg);
        float pm = 0.f;
#pragma unroll
        for (int ii = 0; ii < 32; ii++) { s[ii] *= dec; pm += s[ii] * sk[pb][r * 32 + ii]; }
        red[0][r][jl] = pm;
        __syncthreads();
        const float mem = red[0][0][jl] + red[0][1][jl] + red[0][2][jl] + red[0][3][jl];
        const float delta = (vj - mem) * bt;
        float po = 0.f;
#pragma unroll
        for (int ii = 0; ii < 32; ii++) { s[ii] += sk[pb][r * 32 + ii] * delta; po += s[ii] * sq[pb][r * 32 + ii]; }
        red[1][r][jl] = po;
        __syncthreads();
        if (r == 0) out[((size_t)tok * nv + h) * 128 + j] = red[1][0][jl] + red[1][1][jl] + red[1][2][jl] + red[1][3][jl];
    }
#pragma unroll
    for (int ii = 0; ii < 32; ii++) Sh[(r * 32 + ii) * 128 + j] = s[ii];
}

extern "C" __global__ void k_gdn4(int T, int nk, int nv, const float* q, const float* k, const float* v,
                                   const float* g, const float* beta, float* S, float* out) {
    gdn_columns<32>(T, nk, nv, q, k, v, g, beta, S, out);
}

extern "C" __global__ void k_gdn8(int T, int nk, int nv, const float* q, const float* k, const float* v,
                                   const float* g, const float* beta, float* S, float* out) {
    gdn_columns<16>(T, nk, nv, q, k, v, g, beta, S, out);
}

/* the prompt's Gated DeltaNet inputs (KINDI_QXG_PFUSE=1), two launches instead of PyTorch's ~15 element-wise ops:
   k_gdn_conv: y[t][c] = silu(sum_j w[c][j] x[t - kw + 1 + j][c]) over the causal window (rows before the chunk from
   prev [kw - 1][C], zeros when prev is null); q channels to qk [T][nk 128], k channels to qk + T nk 128, v channels
   to v [T][C - 2 nk 128];
   the last kw - 1 input rows to state [kw - 1][C] (after all reads: state may not alias prev).
   k_gdn_norm: block (head, t): q heads (head < nk) L2-normed and / sqrt(128), k heads L2-normed, in place; block
   (0, t) also makes beta = sigmoid(b) and g = ssm_a * softplus(a + dt_bias) for the nv V heads. */
extern "C" __global__ void k_gdn_conv(const float* x, const float* prev, const float* w, float* qk, float* v,
                                      float* state, int T, int C, int kw, int cqk) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * C) return;
    const int t = (int)(i / C), c = (int)(i % C);
    float acc = 0.f;
    for (int j = 0; j < kw; j++) {
        const int tt = t - (kw - 1) + j;
        const float xv = tt >= 0 ? x[(size_t)tt * C + c] : (prev ? prev[(size_t)(kw - 1 + tt) * C + c] : 0.f);
        acc += w[(size_t)c * kw + j] * xv;
    }
    const float y = silu_(acc);
    const int hq = cqk / 2;                                  /* q channels, then k channels: separate [T][nk 128] */
    if (c < hq) qk[(size_t)t * hq + c] = y;
    else if (c < cqk) qk[(size_t)T * hq + (size_t)t * hq + c - hq] = y;
    else v[(size_t)t * (C - cqk) + c - cqk] = y;
}
extern "C" __global__ void k_gdn_state(const float* x, const float* prev, float* state, int T, int C, int kw) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)(kw - 1) * C) return;
    const int r = (int)(i / C), c = (int)(i % C), tt = T - (kw - 1) + r;
    state[i] = tt >= 0 ? x[(size_t)tt * C + c] : (prev ? prev[(size_t)(kw - 1 + tt) * C + c] : 0.f);
}
extern "C" __global__ void k_gdn_norm(float* qk, int nk, const float* b, const float* a, const float* ssm_a,
                                      const float* dtb, float* beta, float* g, int nv) {
    __shared__ float sh32[32];
    const int hd = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    float* p = hd < nk ? qk + ((size_t)t * nk + hd) * 128 : qk + (size_t)gridDim.y * nk * 128 + ((size_t)t * nk + hd - nk) * 128;
    const float v = p[j];
    const float r = rsqrtf(block_sum(v * v, sh32) + 1e-6f);
    p[j] = hd < nk ? v * r / sqrtf(128.f) : v * r;
    if (hd == 0 && j < nv) {
        beta[(size_t)t * nv + j] = sigm(b[(size_t)t * nv + j]);
        const float xa = a[(size_t)t * nv + j] + dtb[j];
        g[(size_t)t * nv + j] = ssm_a[j] * (xa > 20.f ? xa : log1pf(expf(xa)));
    }
}

/* ---------------------------------------------------------------- the PCIe share of the misses (item 7) */
/* A share of each layer's missed experts is copied from the page-locked expert pages (mapped into the card's
   address space) into spare slots of the layer's class buffer and computed on the card; the CPU computes the rest.
   The rule, the same on both sides (qx_ma_fn in qx_cpu.c): walk the picks in order (token by token, slot by slot);
   a missed expert not yet taken is taken while fewer than min(nf[l], smax) are; every pick of a taken expert is the
   card's. The card's and the CPU's expert rows have the same bits, so the share changes the speed only.
   k_fetch_plan: one thread; marks the taken experts in the slot table (spare0 + k) and lists them (count at
   list[smax]). k_fetch_copy: block (x, k, p) copies chunk x of part p (gate, up, down) of taken expert k.
   k_fetch_reset: the slot table back to -1 after the layer's combine. */
extern "C" __global__ void k_fetch_plan(const int* ids, int n, int* slotmap, const int* nf, int l, int smax, int spare0,
                                        int* list) {
    if (threadIdx.x || blockIdx.x) return;
    int want = *(volatile const int*)(nf + l);
    if (want > smax) want = smax;
    int c = 0;
    for (int i = 0; i < n && c < want; i++) {
        const int e = ids[i];
        if (slotmap[e] >= 0) continue;            /* on the card */
        int dup = 0;
        for (int q = 0; q < c && !dup; q++) dup = list[q] == e;
        if (!dup) list[c++] = e;                 /* a missed expert not taken yet */
    }
    list[smax] = c;
    (void)spare0;
    __threadfence();
}
/* the taken experts into the slot table (spare0 + k), once their copies have landed */
extern "C" __global__ void k_fetch_apply(const int* list, int smax, int* slotmap, int spare0) {
    const int k = threadIdx.x;
    if (k < list[smax]) slotmap[list[k]] = spare0 + k;
}
extern "C" __global__ void k_fetch_copy(const int* list, int smax, const uint8_t* s0, const uint8_t* s1,
                                        const uint8_t* s2, long long n0, long long n1, long long n2, uint8_t* buf,
                                        long long rowbytes, int spare0, long long chunk) {
    const int k = blockIdx.y, p = blockIdx.z;
    if (k >= list[smax]) return;
    const long long e = list[k];
    const long long n = p == 0 ? n0 : p == 1 ? n1 : n2;
    const uint8_t* src = (p == 0 ? s0 : p == 1 ? s1 : s2) + e * n;
    uint8_t* dst = buf + (long long)(spare0 + k) * rowbytes + (p == 0 ? 0 : p == 1 ? n0 : n0 + n1);
    const long long a = (long long)blockIdx.x * chunk;
    if (a >= n) return;
    const long long b = a + chunk < n ? a + chunk : n;
    if ((((size_t)src | (size_t)dst | (size_t)a | (size_t)b) & 15) == 0) {
        const uint4* s = (const uint4*)(src + a);
        uint4* d = (uint4*)(dst + a);
        for (long long i = threadIdx.x; i < (b - a) / 16; i += blockDim.x) d[i] = s[i];
    } else {
        for (long long i = a + threadIdx.x; i < b; i += blockDim.x) dst[i] = src[i];
    }
}
extern "C" __global__ void k_fetch_reset(const int* list, int smax, int* slotmap) {
    const int k = threadIdx.x;
    if (k < list[smax]) slotmap[list[k]] = -1;
}

/* Each block restores one contiguous tile from the retained verification row. */
extern "C" __global__ void k_window_restore(const long long* tiles, int row) {
    const long long* tile = tiles + 4 * (size_t)blockIdx.x;
    uint4* dst = (uint4*)tile[0];
    const uint4* src = (const uint4*)(tile[1] + row * tile[2]);
    if (threadIdx.x < tile[3]) dst[threadIdx.x] = src[threadIdx.x];
}

/* h = silu(g) * v for the pairs (k_gate_up's epilogue) */
extern "C" __global__ void k_silu_mul(const float* g, const float* v, float* h, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    h[i] = qx_silu_product(g[i], v[i]);
}
/* ---------------------------------------------------------------- experts on int8 tensor cores (item G, sm_80+)
   The prompt's expert rows with mma.m16n8k16 (s8 x s8 -> s32): a warp takes 16 rows of one expert, eight pairs at
   a time. Per 16 values the products are exact integers; each is times its row's sub-scale m (the two halves of an
   IQ2_S sub-block have their own m) and summed per weight block, then one float step per weight block,
   A = A + (float)I * (dw * xs[token][block * per / ab]), in block order: the steps of qx_cpu.c's 256-style rows
   (gate/up with ab = 256, down with ab = 64 on KINDI_QX_DN=64), so a pair's value has the CPU's bits.
   in_pair = 1 (the down): pair p's input is row p (its h), its value goes to out[(ptok[p] * nsel + pslot[p]) * ldo
   + r]; in_pair = 0 (gate/up): the input is the token's row ptok[p], the value goes to out[p * ldo + r].
   Block: 4 warps = 64 rows; grid (rows / 64, experts). */
#define XT_NG 8                                    /* groups of 8 pairs per pass over a row */
extern "C" __global__ void k_xmm_tc(int ty, int cols, int rows, int ab, const uint8_t* const* mats, int part,
                                    const int* pstart, const int* ptok, const int* pslot, int nsel, int in_pair,
                                    const int8_t* xq, const float* xs, float* out, int ldo) {
    __shared__ int tile[4][16][8];
    __shared__ int msm[4][16][2];
    __shared__ float dwsm[4][16];
    __shared__ float xsc[8 * XT_NG];                  /* their activation scales for this weight block */
    __shared__ int xt[8 * XT_NG][64 + 1];               /* the pass's inputs of this weight block (<= 256 values), as
                                                          words; loaded once for the block's 4 warps, coalesced */
    /* K-quant blocks (Q4_K, Q5_K): each row's mins and dmin, and each pair's sum of x per 32-value sub-block, for
       N = sum_j mn_j * sum(x_j) and the second float step (row_dot256_kq's steps, so the CPU's bits) */
    __shared__ int mnsm[4][16][8], xsum[8 * XT_NG][8];
    __shared__ float dmsm[4][16];
    const bool kqt = kq(ty);
    const int u = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int rw = blockIdx.x * 64 + 16 * w;            /* the warp's first row */
    const int per = blk_vals(ty), bytes = blk_bytes(ty), sub = per / 32, nbk = cols / per, nxs = cols / ab;
    const long long rb = (long long)(cols / per) * bytes;
    const uint8_t* M = mats[3 * u + part];
    const int p_lo = pstart[u], p_hi = pstart[u + 1];
#if __CUDA_ARCH__ >= 800
    for (int pp = p_lo; pp < p_hi; pp += 8 * XT_NG) {
        const int ng = min(XT_NG, (p_hi - pp + 7) / 8);    /* the groups of 8 this pass has (a prompt chunk of 1024
                                                           tokens gives about 20 pairs an expert: 3 of 8 groups) */
        float A[XT_NG][4];
        for (int G = 0; G < XT_NG; G++)
            for (int c = 0; c < 4; c++) A[G][c] = 0.f;
        for (int bk = 0; bk < nbk; bk++) {
            __syncthreads();                            /* the previous block's tile is no longer read */
            const int wpb = per / 4;                    /* words of a pair in this weight block */
            for (int q = threadIdx.x; q < 8 * ng * wpb; q += blockDim.x) {
                const int pr = q / wpb, wd = q % wpb, n = pp + pr;
                xt[pr][wd] = n < p_hi ? *(const int*)(xq + (size_t)(in_pair ? n : ptok[n]) * cols + bk * per + 4 * wd) : 0;
            }
            for (int q = threadIdx.x; q < 8 * XT_NG; q += blockDim.x) {
                const int n = pp + q;
                xsc[q] = n < p_hi ? xs[(size_t)(in_pair ? n : ptok[n]) * nxs + bk * per / ab] : 0.f;
            }
            __syncthreads();
            if (kqt) {
                for (int q = threadIdx.x; q < 8 * ng * 8; q += blockDim.x) {
                    const int pr = q >> 3, j = q & 7;
                    int sx = 0;
                    for (int k = 0; k < 8; k++) sx = __dp4a(xt[pr][8 * j + k], 0x01010101, sx);
                    xsum[pr][j] = sx;
                }
                __syncthreads();
            }
            int I[XT_NG][4];
            for (int G = 0; G < XT_NG; G++) for (int c = 0; c < 4; c++) I[G][c] = 0;
            for (int j = 0; j < sub; j++) {
                for (int k = 0; k < 4; k++) {           /* decode: 16 rows x 8 lanes of 4 codes */
                    const int idx = lane + 32 * k, row = idx >> 3, l8 = idx & 7;
                    int m = 0, c = 0; float dw = 0.f;
                    if (kqt) {
                        int mn = 0;
                        float dm = 0.f;
                        if (rw + row < rows) {
                            const uint8_t* b = M + (size_t)(rw + row) * rb + (size_t)bk * bytes;
                            c = kq_codes4(ty, b, j, l8, &m, &mn);
                            dw = f16(b); dm = f16(b + 2);
                        }
                        if (l8 == 0) { mnsm[w][row][j] = mn; dmsm[w][row] = dm; }
                    } else if (rw + row < rows)
                        c = codes4(ty, M + (size_t)(rw + row) * rb + (size_t)bk * bytes, j, l8, &m, &dw);
                    tile[w][row][l8] = c;
                    if ((l8 & 3) == 0) msm[w][row][l8 >> 2] = m;
                    if (l8 == 0) dwsm[w][row] = dw;
                }
                __syncwarp();
                for (int h = 0; h < 2; h++) {
                    const int a0 = tile[w][g][4 * h + t], a1 = tile[w][g + 8][4 * h + t];
                    const int m0 = msm[w][g][h], m1 = msm[w][g + 8][h];
#pragma unroll
                    for (int G = 0; G < XT_NG; G++) {
                        if (G >= ng) break;
                        const int b0 = xt[8 * G + g][8 * j + 4 * h + t];
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
                                     "{%0,%1,%2,%3};"
                                     : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3) : "r"(a0), "r"(a1), "r"(b0));
                        I[G][0] += m0 * d0; I[G][1] += m0 * d1; I[G][2] += m1 * d2; I[G][3] += m1 * d3;
                    }
                }
                __syncwarp();
            }
            /* the float step: element c is row g (c < 2) or g + 8, pair pp + 8G + 2t + (c & 1) */
            const float dw0 = dwsm[w][g], dw1 = dwsm[w][g + 8];
#pragma unroll
            for (int G = 0; G < XT_NG; G++)
                for (int c = 0; c < 4; c++) {
                    const int n = pp + 8 * G + 2 * t + (c & 1);
                    if (G >= ng || n >= p_hi) continue;
                    const float s = __fmul_rn(c < 2 ? dw0 : dw1, xsc[8 * G + 2 * t + (c & 1)]);
                    A[G][c] = __fadd_rn(A[G][c], __fmul_rn((float)I[G][c], s));
                    if (kqt) {
                        const int row = g + (c < 2 ? 0 : 8), pr = 8 * G + 2 * t + (c & 1);
                        int N = 0;
                        for (int j = 0; j < 8; j++) N += mnsm[w][row][j] * xsum[pr][j];
                        A[G][c] = __fsub_rn(A[G][c], __fmul_rn((float)N, __fmul_rn(dmsm[w][row], xsc[pr])));
                    }
                }
            __syncwarp();
        }
        for (int G = 0; G < XT_NG; G++)
            for (int c = 0; c < 4; c++) {
                const int n = pp + 8 * G + 2 * t + (c & 1), r = rw + g + (c < 2 ? 0 : 8);
                if (n >= p_hi || r >= rows) continue;
                if (in_pair) out[((size_t)ptok[n] * nsel + pslot[n]) * ldo + r] = A[G][c];
                else out[(size_t)n * ldo + r] = A[G][c];
            }
    }
#endif
}

/* ---------------------------------------------------------------- experts on RDNA3 WMMA (AMD gfx11, M3)
   k_xmm_tc's rows with v_wmma_i32_16x16x16_iu8 (wave32): a wave takes 16 rows of one expert and 16 pairs per
   WMMA; per 16 values the products are exact integers, times the row's sub-scale m (the two halves of an IQ2_S
   sub-block have their own m), summed per weight block, then one float step per weight block in block order: the
   same integer sums and the same float steps as k_xmm_tc and k_gate_up / k_down, so the same bits.
   Operands (wave32), lane l: row / column (l & 15) of A / B, hi = l >> 4.
   - gfx11 (RDNA3): A and B hold all 16 values (lanes 16-31 repeat lanes 0-15); result element i is row 2i + hi.
   - gfx12 (RDNA4): A and B hold values 8 hi .. 8 hi + 7; result element i is row i + 8 hi.
   Block: XW_W waves = 16 XW_W rows (KINDI_QXG_XWW, default 4); grid (rows / (16 XW_W), experts); arguments as k_xmm_tc. */
#define XW_NG 4                                    /* groups of 16 pairs per pass over a row */
#ifndef XW_W
#define XW_W 4                                     /* waves a block: 16 XW_W rows */
#endif
#if QX_HIP && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||     \
               defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
#define QX_WMMA 11
#define XW_ROW(i, hi) (2 * (i) + (hi))
typedef int xw_v4i __attribute__((ext_vector_type(4)));
typedef int xw_v8i __attribute__((ext_vector_type(8)));
#elif QX_HIP && (defined(__gfx1200__) || defined(__gfx1201__))
#define QX_WMMA 12
#define XW_ROW(i, hi) ((i) + 8 * (hi))
typedef int xw_v2i __attribute__((ext_vector_type(2)));
typedef int xw_v8i __attribute__((ext_vector_type(8)));
#else
#define QX_WMMA 0
#endif
extern "C" __global__ void k_xmm_wm(int ty, int cols, int rows, int ab, const uint8_t* const* mats, int part,
                                    const int* pstart, const int* ptok, const int* pslot, int nsel, int in_pair,
                                    const int8_t* xq, const float* xs, float* out, int ldo) {
#if QX_WMMA
    __shared__ int tile[XW_W][16][8];
    __shared__ int msm[XW_W][16][2];
    __shared__ float dwsm[XW_W][16];
    __shared__ float xsc[16 * XW_NG];
    __shared__ int xt[16 * XW_NG][64 + 1];
    __shared__ int mnsm[XW_W][16][8], xsum[16 * XW_NG][8];
    __shared__ float dmsm[XW_W][16];
    const bool kqt = kq(ty);
    const int u = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, cn = lane & 15, hi = lane >> 4;
    const int rw = blockIdx.x * (16 * XW_W) + 16 * w;
    const int per = blk_vals(ty), bytes = blk_bytes(ty), sub = per / 32, nbk = cols / per, nxs = cols / ab;
    const long long rb = (long long)(cols / per) * bytes;
    const uint8_t* M = mats[3 * u + part];
    const int p_lo = pstart[u], p_hi = pstart[u + 1];
    for (int pp = p_lo; pp < p_hi; pp += 16 * XW_NG) {
        const int ng = min(XW_NG, (p_hi - pp + 15) / 16);
        float A[XW_NG][8];
        for (int G = 0; G < XW_NG; G++)
            for (int c = 0; c < 8; c++) A[G][c] = 0.f;
        for (int bk = 0; bk < nbk; bk++) {
            __syncthreads();
            const int wpb = per / 4;
            {   /* 16-byte loads (per is 32, 64 or 256: a power of two, so shifts instead of divisions) */
                const int q4 = per >> 4, lg = 31 - __clz(q4);
                for (int q = threadIdx.x; q < (16 * ng) << lg; q += blockDim.x) {
                    const int pr = q >> lg, c = q & (q4 - 1), n = pp + pr;
                    int4 v = make_int4(0, 0, 0, 0);
                    if (n < p_hi)
                        v = *(const int4*)(xq + (size_t)(in_pair ? n : ptok[n]) * cols + bk * per + 16 * c);
                    int* d = &xt[pr][4 * c];
                    d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
                }
            }
            for (int q = threadIdx.x; q < 16 * XW_NG; q += blockDim.x) {
                const int n = pp + q;
                xsc[q] = n < p_hi ? xs[(size_t)(in_pair ? n : ptok[n]) * nxs + bk * per / ab] : 0.f;
            }
            __syncthreads();
            if (kqt) {
                for (int q = threadIdx.x; q < 16 * ng * 8; q += blockDim.x) {
                    const int pr = q >> 3, j = q & 7;
                    int sx = 0;
                    for (int k = 0; k < 8; k++) sx = __dp4a(xt[pr][8 * j + k], 0x01010101, sx);
                    xsum[pr][j] = sx;
                }
                __syncthreads();
            }
            int I[XW_NG][8];
            for (int G = 0; G < XW_NG; G++) for (int c = 0; c < 8; c++) I[G][c] = 0;
            for (int j = 0; j < sub; j++) {
                for (int k = 0; k < 4; k++) {           /* decode: 16 rows x 8 lanes of 4 codes */
                    const int idx = lane + 32 * k, row = idx >> 3, l8 = idx & 7;
                    int m = 0, c = 0; float dw = 0.f;
                    if (kqt) {
                        int mn = 0;
                        float dm = 0.f;
                        if (rw + row < rows) {
                            const uint8_t* b = M + (size_t)(rw + row) * rb + (size_t)bk * bytes;
                            c = kq_codes4(ty, b, j, l8, &m, &mn);
                            dw = f16(b); dm = f16(b + 2);
                        }
                        if (l8 == 0) { mnsm[w][row][j] = mn; dmsm[w][row] = dm; }
                    } else if (rw + row < rows)
                        c = codes4(ty, M + (size_t)(rw + row) * rb + (size_t)bk * bytes, j, l8, &m, &dw);
                    tile[w][row][l8] = c;
                    if ((l8 & 3) == 0) msm[w][row][l8 >> 2] = m;
                    if (l8 == 0) dwsm[w][row] = dw;
                }
                __syncwarp();
                for (int h = 0; h < 2; h++) {
#if QX_WMMA == 11
                    const xw_v4i a = {tile[w][cn][4 * h], tile[w][cn][4 * h + 1], tile[w][cn][4 * h + 2],
                                      tile[w][cn][4 * h + 3]};
#else
                    const xw_v2i a = {tile[w][cn][4 * h + 2 * hi], tile[w][cn][4 * h + 2 * hi + 1]};
#endif
#pragma unroll
                    for (int G = 0; G < XW_NG; G++) {
                        if (G >= ng) break;
                        const int* xr = xt[16 * G + cn] + 8 * j + 4 * h;
                        const xw_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
#if QX_WMMA == 11
                        const xw_v4i bv = {xr[0], xr[1], xr[2], xr[3]};
                        const xw_v8i d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, bv, z, false);
#else
                        const xw_v2i bv = {xr[2 * hi], xr[2 * hi + 1]};
                        const xw_v8i d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, bv, z, false);
#endif
#pragma unroll
                        for (int i = 0; i < 8; i++) I[G][i] += msm[w][XW_ROW(i, hi)][h] * d[i];
                    }
                }
                __syncwarp();
            }
            /* the float step: element i is row XW_ROW(i, hi), pair pp + 16G + cn */
#pragma unroll
            for (int G = 0; G < XW_NG; G++)
                for (int i = 0; i < 8; i++) {
                    const int row = XW_ROW(i, hi), pr = 16 * G + cn, n = pp + pr;
                    if (G >= ng || n >= p_hi) continue;
                    const float s = __fmul_rn(dwsm[w][row], xsc[pr]);
                    A[G][i] = __fadd_rn(A[G][i], __fmul_rn((float)I[G][i], s));
                    if (kqt) {
                        int N = 0;
                        for (int jj = 0; jj < 8; jj++) N += mnsm[w][row][jj] * xsum[pr][jj];
                        A[G][i] = __fsub_rn(A[G][i], __fmul_rn((float)N, __fmul_rn(dmsm[w][row], xsc[pr])));
                    }
                }
            __syncwarp();
        }
        for (int G = 0; G < XW_NG; G++)
            for (int i = 0; i < 8; i++) {
                const int n = pp + 16 * G + cn, r = rw + XW_ROW(i, hi);
                if (G >= ng || n >= p_hi || r >= rows) continue;
                if (in_pair) out[((size_t)ptok[n] * nsel + pslot[n]) * ldo + r] = A[G][i];
                else out[(size_t)n * ldo + r] = A[G][i];
            }
    }
#endif
}

/* ---------------------------------------------------------------- tiled expert GEMM on RDNA3/4 WMMA (k_xmm_wt)
   k_xmm_tc's rows (the CPU's bits) as a tiled GEMM: a block takes 128 rows of one expert and one tile of up to 64 of
   its pairs (the tile list of qwen4exp_gpu.xtiles: expert, first pair, end pair), 8 waves as 4 row groups of 32 x 2
   pair groups of 32, each wave 2 x 2 WMMA tiles. Per 32-value sub-block of a weight block:
   - the block's 128 rows are decoded once into shared memory (int8 codes, the row's m per 16-value half, dw, and
     for K-quants dmin and the sub-block mins), and the tile's 64 input rows of those 32 values are loaded once;
   - per 16-value half each wave does 4 WMMA (2 A fragments x 2 B fragments) and adds m x the exact integer sums.
   After a weight block, k_xmm_tc's float step per element in block order (and the K-quant min term). Integer sums
   are exact in any order, so the values equal k_xmm_tc's and k_xmm_wm's. */
#if QX_WMMA
extern "C" __global__ void __launch_bounds__(256) k_xmm_wt(int ty, int cols, int rows, int ab,
                                    const uint8_t* const* mats, int part, const int4* tiles, const int* ptok,
                                    const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* xs,
                                    float* out, int ldo) {
    __shared__ int wt[128][8 + 1];                    /* decoded codes of this sub-block: 128 rows x 32 values */
    __shared__ int xw[64][8 + 1];                     /* the tile's inputs of this sub-block: 64 pairs x 32 values */
    __shared__ int msub[128][2];                      /* m of each 16-value half */
    __shared__ float dws[128], dms[128], xsc[64];
    __shared__ int mns[128][8], xsm[64][8];           /* K-quants: the sub-block mins and the inputs' sums */
    const int4 tl = tiles[blockIdx.y];
    const int u = tl.x, p0 = tl.y, p1 = tl.z, np = p1 - p0;
    if (np <= 0) return;                               /* a padding entry of a device-built tile list */
    const bool kqt = kq(ty);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, cn = lane & 15, hi = lane >> 4;
    const int wr = (w & 3) * 32, wp = (w >> 2) * 32;   /* the wave's first row and first pair within the block */
    const int r0 = blockIdx.x * 128;
    const int per = blk_vals(ty), bytes = blk_bytes(ty), sub = per / 32, nbk = cols / per, nxs = cols / ab;
    const long long rb = (long long)(cols / per) * bytes;
    const uint8_t* M = mats[3 * u + part];
    float A[2][2][8];
    for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) for (int i = 0; i < 8; i++) A[a][b][i] = 0.f;
    for (int bk = 0; bk < nbk; bk++) {
        int I[2][2][8];
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) for (int i = 0; i < 8; i++) I[a][b][i] = 0;
        for (int j = 0; j < sub; j++) {
            __syncthreads();                           /* the previous sub-block's tiles are no longer read */
            /* decode: 128 rows x 8 groups of 4 codes = 1024 over 256 threads */
            for (int q = tid; q < 1024; q += 256) {
                const int row = q >> 3, l8 = q & 7, r = r0 + row;
                int m = 0, c = 0;
                float dw = 0.f;
                if (r < rows) {
                    const uint8_t* b = M + (size_t)r * rb + (size_t)bk * bytes;
                    if (kqt) {
                        int mn = 0;
                        c = kq_codes4(ty, b, j, l8, &m, &mn);
                        if (l8 == 0) {
                            dw = f16(b);
                            if (j == 0) { dws[row] = dw; dms[row] = f16(b + 2); }
                            mns[row][j] = mn;
                        }
                    } else {
                        c = codes4(ty, b, j, l8, &m, &dw);
                        if (l8 == 0 && j == 0) dws[row] = dw;
                    }
                } else if (l8 == 0) {
                    if (j == 0) { dws[row] = 0.f; dms[row] = 0.f; }
                    mns[row][j] = 0;
                }
                wt[row][l8] = c;
                if ((l8 & 3) == 0) msub[row][l8 >> 2] = m;
            }
            /* inputs: 64 pairs x 8 words of this sub-block (and, at the block's start, the activation steps) */
            for (int q = tid; q < 512; q += 256) {
                const int pr = q >> 3, wd = q & 7, n = p0 + pr;
                xw[pr][wd] = pr < np ? *(const int*)(xq + (size_t)(in_pair ? n : ptok[n]) * cols + bk * per + 32 * j
                                                      + 4 * wd) : 0;
            }
            if (j == 0 && tid < 64) {
                const int n = p0 + tid;
                xsc[tid] = tid < np ? xs[(size_t)(in_pair ? n : ptok[n]) * nxs + bk * per / ab] : 0.f;
            }
            __syncthreads();
            if (kqt && tid < 64) {                     /* the pair's sum of this sub-block's 32 inputs */
                int sx = 0;
                for (int k = 0; k < 8; k++) sx = __dp4a(xw[tid][k], 0x01010101, sx);
                xsm[tid][j] = sx;
            }
            for (int h = 0; h < 2; h++) {
#if QX_WMMA == 11
                xw_v4i fa[2], fb[2];
                for (int a = 0; a < 2; a++) {
                    const int* p = wt[wr + 16 * a + cn] + 4 * h;
                    fa[a] = (xw_v4i){p[0], p[1], p[2], p[3]};
                }
                for (int b = 0; b < 2; b++) {
                    const int* p = xw[wp + 16 * b + cn] + 4 * h;
                    fb[b] = (xw_v4i){p[0], p[1], p[2], p[3]};
                }
#else
                xw_v2i fa[2], fb[2];
                for (int a = 0; a < 2; a++) {
                    const int* p = wt[wr + 16 * a + cn] + 4 * h + 2 * hi;
                    fa[a] = (xw_v2i){p[0], p[1]};
                }
                for (int b = 0; b < 2; b++) {
                    const int* p = xw[wp + 16 * b + cn] + 4 * h + 2 * hi;
                    fb[b] = (xw_v2i){p[0], p[1]};
                }
#endif
                const xw_v8i z = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int a = 0; a < 2; a++)
                    for (int b = 0; b < 2; b++) {
#if QX_WMMA == 11
                        const xw_v8i d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa[a], true, fb[b], z, false);
#else
                        const xw_v8i d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa[a], true, fb[b], z,
                                                                                          false);
#endif
                        for (int i = 0; i < 8; i++) I[a][b][i] += msub[wr + 16 * a + XW_ROW(i, hi)][h] * d[i];
                    }
            }
        }
        __syncthreads();                               /* xsm of the last sub-block */
        /* the float step of this weight block: element (a, b, i) is row wr + 16a + XW_ROW(i, hi), pair wp + 16b + cn */
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++) {
                const int pr = wp + 16 * b + cn;
                for (int i = 0; i < 8; i++) {
                    const int row = wr + 16 * a + XW_ROW(i, hi);
                    const float s = __fmul_rn(dws[row], xsc[pr]);
                    A[a][b][i] = __fadd_rn(A[a][b][i], __fmul_rn((float)I[a][b][i], s));
                    if (kqt) {
                        int N = 0;
                        for (int jj = 0; jj < 8; jj++) N += mns[row][jj] * xsm[pr][jj];
                        A[a][b][i] = __fsub_rn(A[a][b][i], __fmul_rn((float)N, __fmul_rn(dms[row], xsc[pr])));
                    }
                }
            }
    }
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) {
            const int pr = wp + 16 * b + cn, n = p0 + pr;
            if (pr >= np) continue;
            for (int i = 0; i < 8; i++) {
                const int r = r0 + wr + 16 * a + XW_ROW(i, hi);
                if (r >= rows) continue;
                if (in_pair) out[((size_t)ptok[n] * nsel + pslot[n]) * ldo + r] = A[a][b][i];
                else out[(size_t)n * ldo + r] = A[a][b][i];
            }
        }
}
#else
extern "C" __global__ void k_xmm_wt(int ty, int cols, int rows, int ab, const uint8_t* const* mats, int part,
                                    const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair,
                                    const int8_t* xq, const float* xs, float* out, int ldo) {}
#endif

/* ---------------------------------------------------------------- Q8_0 dense prompt GEMM on RDNA3/4 WMMA (k_q8_wt)
   Y [T, rows] = X . W^T for a Q8_0 matrix W (34-byte blocks: fp16 d, 32 int8) and the inputs as 8-bit integers per
   32 values (k_qx8: q, d). A block takes 128 rows x 64 tokens, 8 waves as 4 x 2 groups of 32 x 32, 2 x 2 WMMA a wave
   per 16 values. Per 32-value block the exact integer sum I is taken, then y += (float)I * (dw * dx) in block order.
   The decode's integer-input products (KINDI_QXG_IDENSE) take the same q and d; the prompt's dequantized GEMM does
   not, so this is a different rounding of the same products (the token gate decides). */
#if QX_WMMA
extern "C" __global__ void __launch_bounds__(256) k_q8_wt(const uint8_t* W, int rows, int cols, const int8_t* Q,
                                                          const float* D, int T, float* Y, int ldy) {
    __shared__ int wt[128][8 + 1];
    __shared__ int xw[64][8 + 1];
    __shared__ float dws[128], dxs[64];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, cn = lane & 15, hi = lane >> 4;
    const int wr = (w & 3) * 32, wp = (w >> 2) * 32;
    const int r0 = blockIdx.x * 128, t0 = blockIdx.y * 64;
    const int nb = cols / 32;
    const long long rb = (long long)nb * 34;
    float A[2][2][8];
    for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) for (int i = 0; i < 8; i++) A[a][b][i] = 0.f;
    for (int bk = 0; bk < nb; bk++) {
        __syncthreads();
        for (int q = tid; q < 1024; q += 256) {        /* 128 rows x 8 words (2-byte aligned: two halves a word) */
            const int row = q >> 3, wd = q & 7, r = r0 + row;
            int v = 0;
            if (r < rows) {
                const uint8_t* b = W + (size_t)r * rb + (size_t)bk * 34;
                v = (int)((uint32_t)*(const unsigned short*)(b + 2 + 4 * wd) |
                          ((uint32_t)*(const unsigned short*)(b + 4 + 4 * wd) << 16));
                if (wd == 0) dws[row] = f16(b);
            } else if (wd == 0)
                dws[row] = 0.f;
            wt[row][wd] = v;
        }
        for (int q = tid; q < 512; q += 256) {
            const int tk = q >> 3, wd = q & 7, t = t0 + tk;
            xw[tk][wd] = t < T ? *(const int*)(Q + (size_t)t * cols + 32 * bk + 4 * wd) : 0;
        }
        if (tid < 64) dxs[tid] = t0 + tid < T ? D[(size_t)(t0 + tid) * nb + bk] : 0.f;
        __syncthreads();
        int I[2][2][8];
        for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) for (int i = 0; i < 8; i++) I[a][b][i] = 0;
        for (int h = 0; h < 2; h++) {
#if QX_WMMA == 11
            xw_v4i fa[2], fb[2];
            for (int a = 0; a < 2; a++) {
                const int* p = wt[wr + 16 * a + cn] + 4 * h;
                fa[a] = (xw_v4i){p[0], p[1], p[2], p[3]};
            }
            for (int b = 0; b < 2; b++) {
                const int* p = xw[wp + 16 * b + cn] + 4 * h;
                fb[b] = (xw_v4i){p[0], p[1], p[2], p[3]};
            }
#else
            xw_v2i fa[2], fb[2];
            for (int a = 0; a < 2; a++) {
                const int* p = wt[wr + 16 * a + cn] + 4 * h + 2 * hi;
                fa[a] = (xw_v2i){p[0], p[1]};
            }
            for (int b = 0; b < 2; b++) {
                const int* p = xw[wp + 16 * b + cn] + 4 * h + 2 * hi;
                fb[b] = (xw_v2i){p[0], p[1]};
            }
#endif
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < 2; b++) {
#if QX_WMMA == 11
                    const xw_v8i c = {I[a][b][0], I[a][b][1], I[a][b][2], I[a][b][3], I[a][b][4], I[a][b][5],
                                      I[a][b][6], I[a][b][7]};
                    const xw_v8i d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa[a], true, fb[b], c, false);
#else
                    const xw_v8i c = {I[a][b][0], I[a][b][1], I[a][b][2], I[a][b][3], I[a][b][4], I[a][b][5],
                                      I[a][b][6], I[a][b][7]};
                    const xw_v8i d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa[a], true, fb[b], c, false);
#endif
                    for (int i = 0; i < 8; i++) I[a][b][i] = d[i];
                }
        }
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++) {
                const float dx = dxs[wp + 16 * b + cn];
                for (int i = 0; i < 8; i++)
                    A[a][b][i] = __fadd_rn(A[a][b][i],
                                           __fmul_rn((float)I[a][b][i], __fmul_rn(dws[wr + 16 * a + XW_ROW(i, hi)], dx)));
            }
    }
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) {
            const int t = t0 + wp + 16 * b + cn;
            if (t >= T) continue;
            for (int i = 0; i < 8; i++) {
                const int r = r0 + wr + 16 * a + XW_ROW(i, hi);
                if (r < rows) Y[(size_t)t * ldy + r] = A[a][b][i];
            }
        }
}
#else
extern "C" __global__ void k_q8_wt(const uint8_t* W, int rows, int cols, const int8_t* Q, const float* D, int T,
                                   float* Y, int ldy) {}
#endif
/* ---------------------------------------------------------------- k_q8_wt4: k_q8_wt with 128 tokens a block
   The Q8_0 dense prompt GEMM of k_q8_wt (Y [T, rows] = X . W^T, X as k_qx8's int8 per 32 with steps D) with a block
   of 128 rows x 128 tokens (8 waves as 4 x 2 groups of 32 x 64, 2 x 4 WMMA tiles a wave: fewer fragment loads a
   product), the next weight block's loads in registers during this one's products (double-buffered shared memory),
   and the float step as one FMA: y = fma((float)I, dw dx, y) (k_q8_wt: y + I (dw dx), two roundings; a fast-mode
   item either way). For prompts of KINDI_QXG_Q8W4 tokens and more. */
#if QX_WMMA
extern "C" __global__ void __launch_bounds__(256) k_q8_wt4(const uint8_t* W, int rows, int cols, const int8_t* Q,
                                                           const float* D, int T, float* Y, int ldy) {
    __shared__ int wt[2][128][8 + 1];
    __shared__ int xw[2][128][8 + 1];
    __shared__ float dws[2][128], dxs[2][128];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, cn = lane & 15, hi = lane >> 4;
    const int wr = (w & 3) * 32, wp = (w >> 2) * 64;
    const int r0 = blockIdx.x * 128, t0 = blockIdx.y * 128;
    const int nb = cols / 32;
    const long long rb = (long long)nb * 34;
    /* loaders: weight words q = tid + 256 i (row q >> 3, word q & 7), i < 4; input row tid >> 1, 16 bytes (tid & 1) */
    int gw[4];
    float gd = 0.f, gx = 0.f;
    uint4 gq;
    const int xr = tid >> 1, xh = tid & 1;
    const bool vx = t0 + xr < T;
    auto load = [&](int bk) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int q = tid + 256 * i, row = q >> 3, wd = q & 7, r = r0 + row;
            int v = 0;
            if (r < rows) {
                const uint8_t* b = W + (size_t)r * rb + (size_t)bk * 34;
                v = (int)((uint32_t)*(const unsigned short*)(b + 2 + 4 * wd) |
                          ((uint32_t)*(const unsigned short*)(b + 4 + 4 * wd) << 16));
            }
            gw[i] = v;
        }
        if (tid < 128) gd = r0 + tid < rows ? f16(W + (size_t)(r0 + tid) * rb + (size_t)bk * 34) : 0.f;
        else gx = t0 + tid - 128 < T ? D[(size_t)(t0 + tid - 128) * nb + bk] : 0.f;
        gq = vx ? *(const uint4*)(Q + (size_t)(t0 + xr) * cols + 32 * bk + 16 * xh) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store = [&](int bf) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int q = tid + 256 * i;
            wt[bf][q >> 3][q & 7] = gw[i];
        }
        if (tid < 128) dws[bf][tid] = gd;
        else dxs[bf][tid - 128] = gx;
        int* d = &xw[bf][xr][4 * xh];
        d[0] = (int)gq.x; d[1] = (int)gq.y; d[2] = (int)gq.z; d[3] = (int)gq.w;
    };
    float A[2][4][8];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 4; b++)
#pragma unroll
            for (int i = 0; i < 8; i++) A[a][b][i] = 0.f;
    load(0);
    store(0);
    if (nb > 1) load(1);
    __syncthreads();
    for (int bk = 0; bk < nb; bk++) {
        const int bf = bk & 1;
        xw_v8i I[2][4];
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) I[a][b] = (xw_v8i){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int h = 0; h < 2; h++) {
#if QX_WMMA == 11
            xw_v4i fa[2], fb[4];
#pragma unroll
            for (int a = 0; a < 2; a++) {
                const int* p = wt[bf][wr + 16 * a + cn] + 4 * h;
                fa[a] = (xw_v4i){p[0], p[1], p[2], p[3]};
            }
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const int* p = xw[bf][wp + 16 * b + cn] + 4 * h;
                fb[b] = (xw_v4i){p[0], p[1], p[2], p[3]};
            }
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int b = 0; b < 4; b++)
                    I[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa[a], true, fb[b], I[a][b], false);
#else
            xw_v2i fa[2], fb[4];
#pragma unroll
            for (int a = 0; a < 2; a++) {
                const int* p = wt[bf][wr + 16 * a + cn] + 4 * h + 2 * hi;
                fa[a] = (xw_v2i){p[0], p[1]};
            }
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const int* p = xw[bf][wp + 16 * b + cn] + 4 * h + 2 * hi;
                fb[b] = (xw_v2i){p[0], p[1]};
            }
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int b = 0; b < 4; b++)
                    I[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa[a], true, fb[b], I[a][b], false);
#endif
        }
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const float dx = dxs[bf][wp + 16 * b + cn];
#pragma unroll
                for (int i = 0; i < 8; i++)
                    A[a][b][i] = fmaf((float)I[a][b][i], dws[bf][wr + 16 * a + XW_ROW(i, hi)] * dx, A[a][b][i]);
            }
        if (bk + 1 < nb) {
            store(bf ^ 1);
            if (bk + 2 < nb) load(bk + 2);
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 4; b++) {
            const int t = t0 + wp + 16 * b + cn;
            if (t >= T) continue;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int r = r0 + wr + 16 * a + XW_ROW(i, hi);
                if (r < rows) Y[(size_t)t * ldy + r] = A[a][b][i];
            }
        }
}
#else
extern "C" __global__ void k_q8_wt4(const uint8_t* W, int rows, int cols, const int8_t* Q, const float* D, int T,
                                    float* Y, int ldy) {}
#endif
/* ---------------------------------------------------------------- k_q8i3_wt4: precise Q8_0 GEMM, three int8 levels
   k_q8_wt4 with the inputs as three int8 levels per 32 values (k_xres24: x = d1 q1 + d2 q2 + d3 q3 + e, |e| about
   2^-24 of the block's largest value): per block c = d1 I1 + d2 I2 + d3 I3 (three exact integer sums on iu8 WMMA),
   y = fma(c, dw, y). The precise alternative to k_q8h_wt (hi + lo fp16, two fp16 products) for cards whose int8 matrix
   rate is twice their fp16 rate (gfx12). KINDI_QXG_Q8I3. */
#if QX_WMMA
extern "C" __global__ void __launch_bounds__(256) k_q8i3_wt4(const uint8_t* W, int rows, int cols, const int8_t* Q,
                                                           const float* D, const int8_t* Q2, const float* D2,
                                                           const int8_t* Q3, const float* D3, int T, float* Y, int ldy) {
    __shared__ int wt[2][128][8 + 1];
    __shared__ int xw[2][64][8 + 1], xw2[2][64][8 + 1], xw3[2][64][8 + 1];
    __shared__ float dws[2][128], dxs[2][64], dxs2[2][64], dxs3[2][64];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, cn = lane & 15, hi = lane >> 4;
    const int wr = (w & 3) * 32, wp = (w >> 2) * 32;
    const int r0 = blockIdx.x * 128, t0 = blockIdx.y * 64;
    const int nb = cols / 32;
    const long long rb = (long long)nb * 34;
    /* loaders: weight words q = tid + 256 i (row q >> 3, word q & 7), i < 4; input row tid >> 1, 16 bytes (tid & 1) */
    int gw[4];
    float gd = 0.f, gx = 0.f, gx2 = 0.f, gx3 = 0.f;
    uint4 gq, gq2, gq3;
    const int xr = tid >> 1, xh = tid & 1;
    const bool vx = xr < 64 && t0 + xr < T;
    auto load = [&](int bk) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int q = tid + 256 * i, row = q >> 3, wd = q & 7, r = r0 + row;
            int v = 0;
            if (r < rows) {
                const uint8_t* b = W + (size_t)r * rb + (size_t)bk * 34;
                v = (int)((uint32_t)*(const unsigned short*)(b + 2 + 4 * wd) |
                          ((uint32_t)*(const unsigned short*)(b + 4 + 4 * wd) << 16));
            }
            gw[i] = v;
        }
        if (tid < 128) gd = r0 + tid < rows ? f16(W + (size_t)(r0 + tid) * rb + (size_t)bk * 34) : 0.f;
        else if (tid < 192) {
            const bool ok = t0 + tid - 128 < T;
            const size_t o = (size_t)(t0 + tid - 128) * nb + bk;
            gx = ok ? D[o] : 0.f; gx2 = ok ? D2[o] : 0.f; gx3 = ok ? D3[o] : 0.f;
        }
        const size_t qo = (size_t)(t0 + xr) * cols + 32 * bk + 16 * xh;
        gq = vx ? *(const uint4*)(Q + qo) : make_uint4(0u, 0u, 0u, 0u);
        gq2 = vx ? *(const uint4*)(Q2 + qo) : make_uint4(0u, 0u, 0u, 0u);
        gq3 = vx ? *(const uint4*)(Q3 + qo) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store = [&](int bf) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int q = tid + 256 * i;
            wt[bf][q >> 3][q & 7] = gw[i];
        }
        if (tid < 128) dws[bf][tid] = gd;
        else if (tid < 192) { dxs[bf][tid - 128] = gx; dxs2[bf][tid - 128] = gx2; dxs3[bf][tid - 128] = gx3; }
        if (xr < 64) {
        int* d = &xw[bf][xr][4 * xh];
        d[0] = (int)gq.x; d[1] = (int)gq.y; d[2] = (int)gq.z; d[3] = (int)gq.w;
        int* d2 = &xw2[bf][xr][4 * xh];
        d2[0] = (int)gq2.x; d2[1] = (int)gq2.y; d2[2] = (int)gq2.z; d2[3] = (int)gq2.w;
        int* d3 = &xw3[bf][xr][4 * xh];
        d3[0] = (int)gq3.x; d3[1] = (int)gq3.y; d3[2] = (int)gq3.z; d3[3] = (int)gq3.w;
        }
    };
    float A[2][2][8];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 2; b++)
#pragma unroll
            for (int i = 0; i < 8; i++) A[a][b][i] = 0.f;
    load(0);
    store(0);
    if (nb > 1) load(1);
    __syncthreads();
    for (int bk = 0; bk < nb; bk++) {
        const int bf = bk & 1;
        xw_v8i I[2][2], I2[2][2], I3[2][2];
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < 2; b++) {
                I[a][b] = (xw_v8i){0, 0, 0, 0, 0, 0, 0, 0};
                I2[a][b] = I[a][b]; I3[a][b] = I[a][b];
            }
#pragma unroll
        for (int h = 0; h < 2; h++) {
#if QX_WMMA == 11
            xw_v4i fa[2], fb[2], fb2[2], fb3[2];
#pragma unroll
            for (int a = 0; a < 2; a++) {
                const int* p = wt[bf][wr + 16 * a + cn] + 4 * h;
                fa[a] = (xw_v4i){p[0], p[1], p[2], p[3]};
            }
#pragma unroll
            for (int b = 0; b < 2; b++) {
                const int* p = xw[bf][wp + 16 * b + cn] + 4 * h;
                fb[b] = (xw_v4i){p[0], p[1], p[2], p[3]};
                const int* p2 = xw2[bf][wp + 16 * b + cn] + 4 * h;
                fb2[b] = (xw_v4i){p2[0], p2[1], p2[2], p2[3]};
                const int* p3 = xw3[bf][wp + 16 * b + cn] + 4 * h;
                fb3[b] = (xw_v4i){p3[0], p3[1], p3[2], p3[3]};
            }
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int b = 0; b < 2; b++)
                {
                    I[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa[a], true, fb[b], I[a][b], false);
                    I2[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa[a], true, fb2[b], I2[a][b], false);
                    I3[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa[a], true, fb3[b], I3[a][b], false);
                }
#else
            xw_v2i fa[2], fb[2], fb2[2], fb3[2];
#pragma unroll
            for (int a = 0; a < 2; a++) {
                const int* p = wt[bf][wr + 16 * a + cn] + 4 * h + 2 * hi;
                fa[a] = (xw_v2i){p[0], p[1]};
            }
#pragma unroll
            for (int b = 0; b < 2; b++) {
                const int* p = xw[bf][wp + 16 * b + cn] + 4 * h + 2 * hi;
                fb[b] = (xw_v2i){p[0], p[1]};
                const int* p2 = xw2[bf][wp + 16 * b + cn] + 4 * h + 2 * hi;
                fb2[b] = (xw_v2i){p2[0], p2[1]};
                const int* p3 = xw3[bf][wp + 16 * b + cn] + 4 * h + 2 * hi;
                fb3[b] = (xw_v2i){p3[0], p3[1]};
            }
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int b = 0; b < 2; b++)
                {
                    I[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa[a], true, fb[b], I[a][b], false);
                    I2[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa[a], true, fb2[b], I2[a][b], false);
                    I3[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, fa[a], true, fb3[b], I3[a][b], false);
                }
#endif
        }
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < 2; b++) {
                const int pc = wp + 16 * b + cn;
                const float dx = dxs[bf][pc], dx2 = dxs2[bf][pc], dx3 = dxs3[bf][pc];
#pragma unroll
                for (int i = 0; i < 8; i++)
                    A[a][b][i] = fmaf(fmaf(dx, (float)I[a][b][i], fmaf(dx2, (float)I2[a][b][i], dx3 * (float)I3[a][b][i])),
                                      dws[bf][wr + 16 * a + XW_ROW(i, hi)], A[a][b][i]);
            }
        if (bk + 1 < nb) {
            store(bf ^ 1);
            if (bk + 2 < nb) load(bk + 2);
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 2; b++) {
            const int t = t0 + wp + 16 * b + cn;
            if (t >= T) continue;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int r = r0 + wr + 16 * a + XW_ROW(i, hi);
                if (r < rows) Y[(size_t)t * ldy + r] = A[a][b][i];
            }
        }
}

#else
extern "C" __global__ void k_q8i3_wt4(const uint8_t* W, int rows, int cols, const int8_t* Q, const float* D,
                                      const int8_t* Q2, const float* D2, const int8_t* Q3, const float* D3, int T,
                                      float* Y, int ldy) {}
#endif
/* ---------------------------------------------------------------- k_xr_q4k on RDNA3/4 WMMA (k_xr_wt)
   The prompt's Q4_K expert rows on float activations (KINDI_QXG_FACT) on AMD, with the arithmetic of k_xr_q4k. Per
   32-value sub-block, c = sx (q . q8) + q . r: q . q8 on v_wmma_i32_16x16x16_iu8 (exact integers, as the int8 mma),
   q . r on v_wmma_f32_16x16x16_f16 (q exact in fp16, products exact in fp32); then the fold of k_xr_q4k per element
   (acc + c (d sc), then - (dmin mn) xs) in sub-block order. One block: 128 rows of expert tl.x's matrix `part` x the
   tile's pairs (at most 64); 8 waves as 4 row groups of 32 x 2 pair groups of 32, 2 x 2 WMMA tiles a wave. The next
   sub-block's raw loads are issued before this one's products (double-buffered shared memory). Operand layouts as
   k_xmm_wt (gfx11: 16 values a lane, lanes 16-31 repeat; result element i is row 2i + hi. gfx12: values 8 hi ..
   8 hi + 7; element i is row i + 8 hi). Arguments as k_xr_q4k. */
#if QX_WMMA
typedef _Float16 xr_v16h __attribute__((ext_vector_type(16)));
typedef _Float16 xr_v8h __attribute__((ext_vector_type(8)));
typedef float xr_v8f __attribute__((ext_vector_type(8)));
#define XRW_SA 40                                  /* fp16 row stride (halves): 80 bytes, 16-byte aligned rows */
#define XRW_SQ 12                                  /* int8 row stride (ints): 48 bytes */
#ifndef XRW_RN
#define XRW_RN 0                                   /* 1: k_xr_q4k's separate roundings in the fold */
#endif
template <int NP>   /* pairs a tile: 64, 32 or 16 (short prompts: fewer pairs an expert, fewer empty columns) */
static __device__ __forceinline__ void xr_wt_body(int cols, const uint8_t* const* mats, int part, const int4* tiles,
                                                  const int* ptok, const int* pslot, int nsel, int in_pair,
                                                  const int8_t* xq, const float* sxg, const unsigned short* xr,
                                                  const float* xs, float* out, int ldo) {
    constexpr int WR = NP == 16 ? 8 : 4, WP = 8 / WR, AT = 128 / (16 * WR), BT = NP / (16 * WP);
    constexpr bool AR = NP == 128;                 /* 128 pairs: the rows' fp16 codes made in registers (shared memory) */
    __shared__ __align__(16) _Float16 Ah[2][AR ? 8 : 128 * XRW_SA], Bh[2][NP * XRW_SA];
    __shared__ __align__(16) int Aq[2][128 * XRW_SQ], Bq[2][NP * XRW_SQ];
    __shared__ float rs_[2][128], rm_[2][128], xs_[2][NP], sx_[2][NP];
    const int4 tl = tiles[blockIdx.y];
    if (tl.z <= tl.y) return;                         /* a padding entry of a device-built tile list */
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, cn = lane & 15, hi = lane >> 4;
    const int wr = (w % WR) * (16 * AT), wp = (w / WR) * (16 * BT);
    const int p0 = tl.y, np = tl.z - tl.y, rw0 = blockIdx.x * 128;
    const long long rb = (long long)(cols / 256) * 144;
    const uint8_t* W = mats[3 * tl.x + part];
    const int lr = tid >> 1, half = tid & 1;          /* loader: row lr (and pair lr < NP), values 16 half .. + 15 */
    const int nsub = cols / 32;
    const uint8_t* arow = W + (size_t)(rw0 + lr) * rb;
    const bool ldb = lr < NP;
    const int pr_l = ldb && lr < np ? (in_pair ? p0 + lr : ptok[p0 + lr]) : -1;
    const size_t prb = (size_t)(pr_l >= 0 ? pr_l : 0);
    uint4 qv, b8, r0v, r1v;
    float xsv = 0.f, sxv = 0.f;
    float acc[AT][BT][8];
#pragma unroll
    for (int a = 0; a < AT; a++)
#pragma unroll
        for (int b = 0; b < BT; b++)
#pragma unroll
            for (int i = 0; i < 8; i++) acc[a][b][i] = 0.f;
#define XRW_LOAD(js_) do {                                                                                         \
        const int bk_ = (js_) >> 3, j_ = (js_) & 7;                                                                \
        qv = *(const uint4*)(arow + (size_t)bk_ * 144 + 16 + 32 * (j_ >> 1) + 16 * half);                          \
        if (pr_l >= 0) {                                                                                           \
            b8 = *(const uint4*)(xq + prb * cols + 32 * (js_) + 16 * half);                                        \
            r0v = *(const uint4*)(xr + prb * cols + 32 * (js_) + 16 * half);                                       \
            r1v = *(const uint4*)(xr + prb * cols + 32 * (js_) + 16 * half + 8);                                   \
            xsv = xs[prb * nsub + (js_)]; sxv = sxg[prb * nsub + (js_)];                                           \
        } else { b8 = r0v = r1v = make_uint4(0u, 0u, 0u, 0u); xsv = sxv = 0.f; }                                  \
    } while (0)
#define XRW_STORE(js_, bf_) do {                                                                                   \
        const int bk_ = (js_) >> 3, j_ = (js_) & 7, sh_ = (j_ & 1) ? 4 : 0;                                       \
        const uint32_t w_[4] = {qv.x, qv.y, qv.z, qv.w};                                                           \
        int* aq_ = Aq[bf_] + lr * XRW_SQ + 4 * half;                                                               \
        _Float16* ah_ = Ah[bf_] + lr * XRW_SA + 16 * half;                                                         \
        _Pragma("unroll") for (int k_ = 0; k_ < 4; k_++) {                                                         \
            const uint32_t n4 = (w_[k_] >> sh_) & 0x0F0F0F0Fu;                                                     \
            aq_[k_] = (int)n4;                                                                                     \
            if (!AR) _Pragma("unroll") for (int e_ = 0; e_ < 4; e_++)                                                       \
                ah_[4 * k_ + e_] = (_Float16)(int)((n4 >> (8 * e_)) & 15u);                                        \
        }                                                                                                          \
        if (half == 0) { float a_, m_; xf_scales(arow + (size_t)bk_ * 144, j_, &a_, &m_);                          \
                         rs_[bf_][lr] = a_; rm_[bf_][lr] = m_; if (ldb) { xs_[bf_][lr] = xsv; sx_[bf_][lr] = sxv; } } \
        if (ldb) {                                                                                                 \
            *(uint4*)(Bq[bf_] + lr * XRW_SQ + 4 * half) = b8;                                                      \
            *(uint4*)(Bh[bf_] + lr * XRW_SA + 16 * half) = r0v;                                                    \
            *(uint4*)(Bh[bf_] + lr * XRW_SA + 16 * half + 8) = r1v;                                                \
        }                                                                                                          \
    } while (0)
    XRW_LOAD(0);
    XRW_STORE(0, 0);
    if (nsub > 1) XRW_LOAD(1);
    __syncthreads();
    for (int js = 0; js < nsub; js++) {
        const int bf = js & 1;
        xw_v8i ci[AT][BT];
        xr_v8f cf[AT][BT];
#pragma unroll
        for (int a = 0; a < AT; a++)
#pragma unroll
            for (int b = 0; b < BT; b++) {
                ci[a][b] = (xw_v8i){0, 0, 0, 0, 0, 0, 0, 0};
                cf[a][b] = (xr_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            }
#pragma unroll
        for (int h = 0; h < 2; h++) {
#if QX_WMMA == 11
            xw_v4i ia[AT], ib[BT];
            xr_v16h fa[AT], fb[BT];
#pragma unroll
            for (int a = 0; a < AT; a++) {
                const int* p = Aq[bf] + (wr + 16 * a + cn) * XRW_SQ + 4 * h;
                ia[a] = (xw_v4i){p[0], p[1], p[2], p[3]};
                if (AR) {
#pragma unroll
                    for (int e = 0; e < 16; e++) fa[a][e] = (_Float16)(int)(((uint32_t)p[e >> 2] >> (8 * (e & 3))) & 15u);
                } else
                    fa[a] = *(const xr_v16h*)(Ah[bf] + (wr + 16 * a + cn) * XRW_SA + 16 * h);
            }
#pragma unroll
            for (int b = 0; b < BT; b++) {
                const int* p = Bq[bf] + (wp + 16 * b + cn) * XRW_SQ + 4 * h;
                ib[b] = (xw_v4i){p[0], p[1], p[2], p[3]};
                fb[b] = *(const xr_v16h*)(Bh[bf] + (wp + 16 * b + cn) * XRW_SA + 16 * h);
            }
#pragma unroll
            for (int a = 0; a < AT; a++)
#pragma unroll
                for (int b = 0; b < BT; b++) {
#ifndef XRW_NOI
                    ci[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, ia[a], true, ib[b], ci[a][b], false);
#endif
#ifndef XRW_NOF
                    cf[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[a], fb[b], cf[a][b]);
#endif
                }
#else
            xw_v2i ia[AT], ib[BT];
            xr_v8h fa[AT], fb[BT];
#pragma unroll
            for (int a = 0; a < AT; a++) {
                const int* p = Aq[bf] + (wr + 16 * a + cn) * XRW_SQ + 4 * h + 2 * hi;
                ia[a] = (xw_v2i){p[0], p[1]};
                if (AR) {
#pragma unroll
                    for (int e = 0; e < 8; e++) fa[a][e] = (_Float16)(int)(((uint32_t)p[e >> 2] >> (8 * (e & 3))) & 15u);
                } else
                    fa[a] = *(const xr_v8h*)(Ah[bf] + (wr + 16 * a + cn) * XRW_SA + 16 * h + 8 * hi);
            }
#pragma unroll
            for (int b = 0; b < BT; b++) {
                const int* p = Bq[bf] + (wp + 16 * b + cn) * XRW_SQ + 4 * h + 2 * hi;
                ib[b] = (xw_v2i){p[0], p[1]};
                fb[b] = *(const xr_v8h*)(Bh[bf] + (wp + 16 * b + cn) * XRW_SA + 16 * h + 8 * hi);
            }
#pragma unroll
            for (int a = 0; a < AT; a++)
#pragma unroll
                for (int b = 0; b < BT; b++) {
                    ci[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, ia[a], true, ib[b], ci[a][b],
                                                                                false);
                    cf[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa[a], fb[b], cf[a][b]);
                }
#endif
        }
        /* the fold: element (a, b, i) is row wr + 16a + XW_ROW(i, hi), pair wp + 16b + cn */
#pragma unroll
        for (int a = 0; a < AT; a++)
#pragma unroll
            for (int b = 0; b < BT; b++) {
                const int pr = wp + 16 * b + cn;
                const float sxp = sx_[bf][pr], xsp = xs_[bf][pr];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int row = wr + 16 * a + XW_ROW(i, hi);
#if XRW_RN   /* k_xr_q4k's roundings (a product, then a sum) */
                    const float c = __fadd_rn(__fmul_rn(sxp, (float)ci[a][b][i]), cf[a][b][i]);
                    acc[a][b][i] = __fadd_rn(acc[a][b][i], __fmul_rn(c, rs_[bf][row]));
                    acc[a][b][i] = __fsub_rn(acc[a][b][i], __fmul_rn(rm_[bf][row], xsp));
#else        /* fused multiply-adds (one rounding each; fewer instructions) */
                    const float c = fmaf(sxp, (float)ci[a][b][i], cf[a][b][i]);
                    acc[a][b][i] = fmaf(c, rs_[bf][row], acc[a][b][i]);
                    acc[a][b][i] = fmaf(-rm_[bf][row], xsp, acc[a][b][i]);
#endif
                }
            }
        if (js + 1 < nsub) {
            XRW_STORE(js + 1, bf ^ 1);                 /* its last readers were sub-block js - 1 (synced below) */
            if (js + 2 < nsub) XRW_LOAD(js + 2);
        }
        __syncthreads();
    }
#undef XRW_LOAD
#undef XRW_STORE
#pragma unroll
    for (int a = 0; a < AT; a++)
#pragma unroll
        for (int b = 0; b < BT; b++) {
            const int pr = wp + 16 * b + cn;
            if (pr >= np) continue;
            const int n = p0 + pr;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int row = rw0 + wr + 16 * a + XW_ROW(i, hi);
                if (in_pair) out[((size_t)ptok[n] * nsel + pslot[n]) * ldo + row] = acc[a][b][i];
                else out[(size_t)n * ldo + row] = acc[a][b][i];
            }
        }
}
#define XRW_KERNEL(name, NP_)                                                                                            extern "C" __global__ void __launch_bounds__(256) name(int cols, const uint8_t* const* mats, int part,                 const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq,                     const float* sxg, const unsigned short* xr, const float* xs, float* out, int ldo) {                                 xr_wt_body<NP_>(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xq, sxg, xr, xs, out, ldo);                }
XRW_KERNEL(k_xr_wt, 64)
XRW_KERNEL(k_xr_wt32, 32)
XRW_KERNEL(k_xr_wt16, 16)
#else
#define XRW_STUB(name) extern "C" __global__ void name(int cols, const uint8_t* const* mats, int part,                    const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* sxg,      const unsigned short* xr, const float* xs, float* out, int ldo) {}
XRW_STUB(k_xr_wt)
XRW_STUB(k_xr_wt32)
XRW_STUB(k_xr_wt16)
#endif
/* ---------------------------------------------------------------- k_xf_wt*: k_xf_q4k on RDNA3/4 WMMA (hi + lo)
   The prompt's Q4_K expert rows on float activations with x split as hi + lo (k_xsplit: two fp16 values, x - hi - lo
   about 2^-22 |x|; the codes are exact in fp16, the products exact in fp32): per 32-value sub-block
   c = q . hi + q . lo on v_wmma_f32_16x16x16_f16 (one fp32 accumulator), then k_xf_q4k's fold
   (acc + c (d sc), then - (dmin mn) xs, each a product and a sum). The 1.0 float-activation default (KINDI_QXG_FRES=0,
   as on NVIDIA). Tiles as k_xr_wt (NP pairs: 64, 32, 16). Arguments as k_xf_q4k. */
#if QX_WMMA
template <int NP, int SB = 0>   /* SB 1: one shared buffer, two barriers a step */
static __device__ __forceinline__ void xf_wt_body(int cols, const uint8_t* const* mats, int part, const int4* tiles,
                                                  const int* ptok, const int* pslot, int nsel, int in_pair,
                                                  const unsigned short* xh, const unsigned short* xl,
                                                  const float* xs, float* out, int ldo) {
    constexpr int WR = NP == 16 ? 8 : 4, WP = 8 / WR, AT = 128 / (16 * WR), BT = NP / (16 * WP);
    constexpr int NB = SB ? 1 : 2;
    __shared__ __align__(16) _Float16 Ah[NB][128 * XRW_SA], Bh[NB][NP * XRW_SA], Bl[NB][NP * XRW_SA];
    __shared__ float rs_[NB][128], rm_[NB][128], xs_[NB][NP];
    const int4 tl = tiles[blockIdx.y];
    if (tl.z <= tl.y) return;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, cn = lane & 15, hi = lane >> 4;
    const int wr = (w % WR) * (16 * AT), wp = (w / WR) * (16 * BT);
    const int p0 = tl.y, np = tl.z - tl.y, rw0 = blockIdx.x * 128;
    const long long rb = (long long)(cols / 256) * 144;
    const uint8_t* W = mats[3 * tl.x + part];
    const int lr = tid >> 1, half = tid & 1;
    const int nsub = cols / 32;
    const uint8_t* arow = W + (size_t)(rw0 + lr) * rb;
    const bool ldb = lr < NP;
    const int pr_l = ldb && lr < np ? (in_pair ? p0 + lr : ptok[p0 + lr]) : -1;
    const size_t prb = (size_t)(pr_l >= 0 ? pr_l : 0);
    uint4 qv, h0, h1, l0, l1;
    float xsv = 0.f;
    float acc[AT][BT][8];
#pragma unroll
    for (int a = 0; a < AT; a++)
#pragma unroll
        for (int b = 0; b < BT; b++)
#pragma unroll
            for (int i = 0; i < 8; i++) acc[a][b][i] = 0.f;
    auto load = [&](int js) {
        const int bk = js >> 3, j = js & 7;
        qv = *(const uint4*)(arow + (size_t)bk * 144 + 16 + 32 * (j >> 1) + 16 * half);
        if (pr_l >= 0) {
            const size_t o = prb * cols + 32 * js + 16 * half;
            h0 = *(const uint4*)(xh + o); h1 = *(const uint4*)(xh + o + 8);
            l0 = *(const uint4*)(xl + o); l1 = *(const uint4*)(xl + o + 8);
            xsv = xs[prb * nsub + js];
        } else { h0 = h1 = l0 = l1 = make_uint4(0u, 0u, 0u, 0u); xsv = 0.f; }
    };
    auto store = [&](int js, int bf) {
        const int bk = js >> 3, j = js & 7, sh = (j & 1) ? 4 : 0;
        const uint32_t w4[4] = {qv.x, qv.y, qv.z, qv.w};
        _Float16* ah = Ah[bf] + lr * XRW_SA + 16 * half;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t n4 = (w4[k] >> sh) & 0x0F0F0F0Fu;
#pragma unroll
            for (int e = 0; e < 4; e++) ah[4 * k + e] = (_Float16)(int)((n4 >> (8 * e)) & 15u);
        }
        if (half == 0) {
            float a_, m_;
            xf_scales(arow + (size_t)bk * 144, j, &a_, &m_);
            rs_[bf][lr] = a_; rm_[bf][lr] = m_;
            if (ldb) xs_[bf][lr] = xsv;
        }
        if (ldb) {
            *(uint4*)(Bh[bf] + lr * XRW_SA + 16 * half) = h0; *(uint4*)(Bh[bf] + lr * XRW_SA + 16 * half + 8) = h1;
            *(uint4*)(Bl[bf] + lr * XRW_SA + 16 * half) = l0; *(uint4*)(Bl[bf] + lr * XRW_SA + 16 * half + 8) = l1;
        }
    };
    load(0);
    store(0, 0);
    if (nsub > 1) load(1);
    __syncthreads();
    for (int js = 0; js < nsub; js++) {
        const int bf = SB ? 0 : js & 1;
        if (SB && js > 0) {
            __syncthreads();
            store(js, 0);
            __syncthreads();
            if (js + 1 < nsub) load(js + 1);
        }
        xr_v8f cf[AT][BT];
#pragma unroll
        for (int a = 0; a < AT; a++)
#pragma unroll
            for (int b = 0; b < BT; b++) cf[a][b] = (xr_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; h++) {
#if QX_WMMA == 11
            xr_v16h fa[AT], fh[BT], fl[BT];
#pragma unroll
            for (int a = 0; a < AT; a++) fa[a] = *(const xr_v16h*)(Ah[bf] + (wr + 16 * a + cn) * XRW_SA + 16 * h);
#pragma unroll
            for (int b = 0; b < BT; b++) {
                fh[b] = *(const xr_v16h*)(Bh[bf] + (wp + 16 * b + cn) * XRW_SA + 16 * h);
                fl[b] = *(const xr_v16h*)(Bl[bf] + (wp + 16 * b + cn) * XRW_SA + 16 * h);
            }
#pragma unroll
            for (int a = 0; a < AT; a++)
#pragma unroll
                for (int b = 0; b < BT; b++) {
                    cf[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[a], fh[b], cf[a][b]);
                    cf[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[a], fl[b], cf[a][b]);
                }
#else
            xr_v8h fa[AT], fh[BT], fl[BT];
#pragma unroll
            for (int a = 0; a < AT; a++)
                fa[a] = *(const xr_v8h*)(Ah[bf] + (wr + 16 * a + cn) * XRW_SA + 16 * h + 8 * hi);
#pragma unroll
            for (int b = 0; b < BT; b++) {
                fh[b] = *(const xr_v8h*)(Bh[bf] + (wp + 16 * b + cn) * XRW_SA + 16 * h + 8 * hi);
                fl[b] = *(const xr_v8h*)(Bl[bf] + (wp + 16 * b + cn) * XRW_SA + 16 * h + 8 * hi);
            }
#pragma unroll
            for (int a = 0; a < AT; a++)
#pragma unroll
                for (int b = 0; b < BT; b++) {
                    cf[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa[a], fh[b], cf[a][b]);
                    cf[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa[a], fl[b], cf[a][b]);
                }
#endif
        }
#pragma unroll
        for (int a = 0; a < AT; a++)
#pragma unroll
            for (int b = 0; b < BT; b++) {
                const int pr = wp + 16 * b + cn;
                const float xsp = xs_[bf][pr];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int row = wr + 16 * a + XW_ROW(i, hi);
                    acc[a][b][i] = __fadd_rn(acc[a][b][i], __fmul_rn(cf[a][b][i], rs_[bf][row]));
                    acc[a][b][i] = __fsub_rn(acc[a][b][i], __fmul_rn(rm_[bf][row], xsp));
                }
            }
        if (!SB) {
            if (js + 1 < nsub) {
                store(js + 1, bf ^ 1);
                if (js + 2 < nsub) load(js + 2);
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int a = 0; a < AT; a++)
#pragma unroll
        for (int b = 0; b < BT; b++) {
            const int pr = wp + 16 * b + cn;
            if (pr >= np) continue;
            const int n = p0 + pr;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int row = rw0 + wr + 16 * a + XW_ROW(i, hi);
                if (in_pair) out[((size_t)ptok[n] * nsel + pslot[n]) * ldo + row] = acc[a][b][i];
                else out[(size_t)n * ldo + row] = acc[a][b][i];
            }
        }
}
#define XFW_KERNEL(name, NP_) extern "C" __global__ void __launch_bounds__(256) name(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out, int ldo) { xf_wt_body<NP_>(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo); }
#else
#define XFW_KERNEL(name, NP_) extern "C" __global__ void name(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out, int ldo) {}
#endif
XFW_KERNEL(k_xf_wt, 64)
XFW_KERNEL(k_xf_wt32, 32)
XFW_KERNEL(k_xf_wt16, 16)
#if QX_WMMA
extern "C" __global__ void __launch_bounds__(256) k_xf_wt16s(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out, int ldo) { xf_wt_body<16, 1>(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo); }
extern "C" __global__ void __launch_bounds__(256) k_xf_wt32s(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out, int ldo) { xf_wt_body<32, 1>(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo); }
#else
extern "C" __global__ void k_xf_wt16s(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out, int ldo) {}
extern "C" __global__ void k_xf_wt32s(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out, int ldo) {}
#endif
/* ---------------------------------------------------------------- fp16 dense prompt GEMM on RDNA3/4 WMMA (k_hg_wt)
   Y [T, N] fp32 (row stride ldy) = X [T, K] . W [N, K] fp16 ^T with fp32 accumulation (v_wmma_f32_16x16x16_f16),
   for the prompt's dequantized dense matrices on AMD: the shapes the BLAS library has no matrix-core kernel for
   (the 4-stream mixers' 8,192 x 260 and 256 x 8,192 products ran on plain kernels at about 2 TFLOPS on the 780M).
   A block: 128 rows of W x 32 BT tokens, 8 waves as 4 x 2 groups of 32 x 16 BT, 2 x BT WMMA tiles a wave per 16
   values (BT 2: 64 tokens a block, k_hg_wt; BT 4: 128, k_hg_wt4: fewer fragment loads a product for long prompts);
   32 values a step, double-buffered shared memory. X is fp32, rounded to fp16 as it is loaded (no separate fp16
   copy of the inputs). K a multiple of 32; N and T any. */
#if QX_WMMA
#define HG_S 40                                    /* shared row stride (halves) */
template <int BT>
static __device__ __forceinline__ void hg_body(const float* X, const unsigned short* W, float* Y, int T, int N, int K,
                                               int ldy) {
    constexpr int XR = 32 * BT, XP = XR / 64;      /* tokens a block; loader passes over them */
    __shared__ __align__(16) _Float16 As[2][128 * HG_S], Bs[2][XR * HG_S];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, cn = lane & 15, hi = lane >> 4;
    const int wr = (w & 3) * 32, wp = (w >> 2) * (16 * BT);
    const int r0 = blockIdx.x * 128, t0 = blockIdx.y * XR;
    /* loaders: W rows lr and 64 + lr, 8 halves (lq); X rows lr + 64 p, 8 values (lq) */
    const int lr = tid >> 2, lq = tid & 3;
    const bool va = r0 + lr < N, vb = r0 + 64 + lr < N;
    const unsigned short* wa = W + (size_t)(va ? r0 + lr : 0) * K + 8 * lq;
    const unsigned short* wb = W + (size_t)(vb ? r0 + 64 + lr : 0) * K + 8 * lq;
    bool vx[XP];
    const float* xa[XP];
#pragma unroll
    for (int p = 0; p < XP; p++) {
        vx[p] = t0 + lr + 64 * p < T;
        xa[p] = X + (size_t)(vx[p] ? t0 + lr + 64 * p : 0) * K + 8 * lq;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const float4 zf = make_float4(0.f, 0.f, 0.f, 0.f);
    uint4 ga, gb;
    float4 gx0[XP], gx1[XP];
    xr_v8f acc[2][BT];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < BT; b++) acc[a][b] = (xr_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#define HG_LOAD(k_) do {                                                                                           \
        ga = va ? *(const uint4*)(wa + (k_)) : z4; gb = vb ? *(const uint4*)(wb + (k_)) : z4;                      \
        _Pragma("unroll") for (int p = 0; p < XP; p++) {                                                           \
            gx0[p] = vx[p] ? *(const float4*)(xa[p] + (k_)) : zf; gx1[p] = vx[p] ? *(const float4*)(xa[p] + (k_) + 4) : zf; } \
    } while (0)
#define HG_STORE(bf_) do {                                                                                         \
        *(uint4*)(As[bf_] + lr * HG_S + 8 * lq) = ga; *(uint4*)(As[bf_] + (64 + lr) * HG_S + 8 * lq) = gb;          \
        _Pragma("unroll") for (int p = 0; p < XP; p++) {                                                           \
            _Float16* bx_ = Bs[bf_] + (lr + 64 * p) * HG_S + 8 * lq;                                               \
            bx_[0] = (_Float16)gx0[p].x; bx_[1] = (_Float16)gx0[p].y; bx_[2] = (_Float16)gx0[p].z;                 \
            bx_[3] = (_Float16)gx0[p].w; bx_[4] = (_Float16)gx1[p].x; bx_[5] = (_Float16)gx1[p].y;                 \
            bx_[6] = (_Float16)gx1[p].z; bx_[7] = (_Float16)gx1[p].w; }                                            \
    } while (0)
    const int nk = K / 32;
    HG_LOAD(0);
    HG_STORE(0);
    if (nk > 1) HG_LOAD(32);
    __syncthreads();
    for (int ks = 0; ks < nk; ks++) {
        const int bf = ks & 1;
#pragma unroll
        for (int h = 0; h < 2; h++) {
#if QX_WMMA == 11
            xr_v16h fa[2], fb[BT];
#pragma unroll
            for (int a = 0; a < 2; a++) fa[a] = *(const xr_v16h*)(As[bf] + (wr + 16 * a + cn) * HG_S + 16 * h);
#pragma unroll
            for (int b = 0; b < BT; b++) fb[b] = *(const xr_v16h*)(Bs[bf] + (wp + 16 * b + cn) * HG_S + 16 * h);
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int b = 0; b < BT; b++) acc[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[a], fb[b], acc[a][b]);
#else
            xr_v8h fa[2], fb[BT];
#pragma unroll
            for (int a = 0; a < 2; a++) fa[a] = *(const xr_v8h*)(As[bf] + (wr + 16 * a + cn) * HG_S + 16 * h + 8 * hi);
#pragma unroll
            for (int b = 0; b < BT; b++) fb[b] = *(const xr_v8h*)(Bs[bf] + (wp + 16 * b + cn) * HG_S + 16 * h + 8 * hi);
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int b = 0; b < BT; b++)
                    acc[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa[a], fb[b], acc[a][b]);
#endif
        }
        if (ks + 1 < nk) {
            HG_STORE(bf ^ 1);
            if (ks + 2 < nk) HG_LOAD(32 * (ks + 2));
        }
        __syncthreads();
    }
#undef HG_LOAD
#undef HG_STORE
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < BT; b++) {
            const int t = t0 + wp + 16 * b + cn;
            if (t >= T) continue;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int r = r0 + wr + 16 * a + XW_ROW(i, hi);
                if (r < N) Y[(size_t)t * ldy + r] = acc[a][b][i];
            }
        }
}
extern "C" __global__ void __launch_bounds__(256) k_hg_wt(const float* X, const unsigned short* W, float* Y, int T,
                                                          int N, int K, int ldy) {
    hg_body<2>(X, W, Y, T, N, K, ldy);
}
extern "C" __global__ void __launch_bounds__(256) k_hg_wt4(const float* X, const unsigned short* W, float* Y, int T,
                                                           int N, int K, int ldy) {
    hg_body<4>(X, W, Y, T, N, K, ldy);
}
#else
extern "C" __global__ void k_hg_wt(const float* X, const unsigned short* W, float* Y, int T, int N, int K, int ldy) {}
extern "C" __global__ void k_hg_wt4(const float* X, const unsigned short* W, float* Y, int T, int N, int K, int ldy) {}
#endif
/* ---------------------------------------------------------------- precise dense prompt GEMMs on WMMA (k_hgx_wt, k_q8h_wt)
   Y [T, N] = X [T, K] . W^T with X fp32 split as it is loaded into hi = fp16(x), lo = fp16(x - hi) (x - hi - lo about
   2^-22 |x|), two v_wmma_f32_16x16x16_f16 products a tile (W . hi + W . lo, one fp32 accumulator): the float path's
   values to about fp32 rounding, at the matrix units' rate (AMD default for Qwen4-35B-A3B, where any int8 or fp16 step
   in the prompt broke decode_check's 1e-4 rule). Q8 = 0: W fp16 [N, K] (k_deq16 of a BF16 / F16 matrix: exact for
   normal values). Q8 = 1: W Q8_0 blocks (the int8 codes exact in fp16), per 32 values c = q . hi + q . lo, then
   y = fma(c, d, y) in block order. A block: 128 rows x 64 tokens, 8 waves as 4 x 2 groups of 32 x 32, 2 x 2 tiles a
   wave; 32 values a step, double-buffered. K a multiple of 32; N, T any. */
#if QX_WMMA
template <int Q8, int SB = 0, int BT = 2>   /* SB 1: one shared buffer (more blocks a CU); BT: 16 BT tokens a wave */
static __device__ __forceinline__ void hgx_body(const float* X, const void* Wv, float* Y, int T, int N, int K, int ldy) {
    constexpr int NB = SB ? 1 : 2, XR = 32 * BT, XP = XR / 64;
    __shared__ __align__(16) _Float16 As[NB][128 * HG_S], Bh[NB][XR * HG_S], Bl[NB][XR * HG_S];
    __shared__ float dws[NB][128];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, cn = lane & 15, hi = lane >> 4;
    const int wr = (w & 3) * 32, wp = (w >> 2) * (16 * BT);
    const int r0 = blockIdx.x * 128, t0 = blockIdx.y * XR;
    const int lr = tid >> 2, lq = tid & 3;            /* rows lr and 64 + lr, values 8 lq .. 8 lq + 7 */
    const bool va = r0 + lr < N, vb = r0 + 64 + lr < N;
    bool vx[XP];
    const float* xa[XP];
    const long long rbq = (long long)(K / 32) * 34;
#pragma unroll
    for (int p = 0; p < XP; p++) {
        vx[p] = t0 + lr + 64 * p < T;
        xa[p] = X + (size_t)(vx[p] ? t0 + lr + 64 * p : 0) * K + 8 * lq;
    }
    uint4 ga, gb;
    unsigned long long qa = 0, qb = 0;
    float da = 0.f, db = 0.f;
    float4 gx0[XP], gx1[XP];
    auto load = [&](int ks) {
        if (Q8) {
            const uint8_t* W = (const uint8_t*)Wv;
            const uint8_t* ba = W + (size_t)(va ? r0 + lr : 0) * rbq + (size_t)ks * 34;
            const uint8_t* bb = W + (size_t)(vb ? r0 + 64 + lr : 0) * rbq + (size_t)ks * 34;
            /* 8 codes at byte 2 + 8 lq (2-byte aligned: four 16-bit loads) */
            qa = 0; qb = 0;
#pragma unroll
            for (int e = 0; e < 4; e++) {
                qa |= (unsigned long long)*(const unsigned short*)(ba + 2 + 8 * lq + 2 * e) << (16 * e);
                qb |= (unsigned long long)*(const unsigned short*)(bb + 2 + 8 * lq + 2 * e) << (16 * e);
            }
            if (!va) qa = 0;
            if (!vb) qb = 0;
            da = (va && lq == 0) ? f16(ba) : 0.f;
            db = (vb && lq == 0) ? f16(bb) : 0.f;
        } else {
            const unsigned short* W = (const unsigned short*)Wv;
            ga = va ? *(const uint4*)(W + (size_t)(r0 + lr) * K + 32 * ks + 8 * lq) : make_uint4(0u, 0u, 0u, 0u);
            gb = vb ? *(const uint4*)(W + (size_t)(r0 + 64 + lr) * K + 32 * ks + 8 * lq) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int p = 0; p < XP; p++) {
            if (vx[p]) { gx0[p] = *(const float4*)(xa[p] + 32 * ks); gx1[p] = *(const float4*)(xa[p] + 32 * ks + 4); }
            else gx0[p] = gx1[p] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store = [&](int bf) {
        if (Q8) {
            _Float16* pa = As[bf] + lr * HG_S + 8 * lq;
            _Float16* pb = As[bf] + (64 + lr) * HG_S + 8 * lq;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                pa[e] = (_Float16)(int)(signed char)(qa >> (8 * e));
                pb[e] = (_Float16)(int)(signed char)(qb >> (8 * e));
            }
            if (lq == 0) { dws[bf][lr] = da; dws[bf][64 + lr] = db; }
        } else {
            *(uint4*)(As[bf] + lr * HG_S + 8 * lq) = ga;
            *(uint4*)(As[bf] + (64 + lr) * HG_S + 8 * lq) = gb;
        }
#pragma unroll
        for (int p = 0; p < XP; p++) {
            const float xv[8] = {gx0[p].x, gx0[p].y, gx0[p].z, gx0[p].w, gx1[p].x, gx1[p].y, gx1[p].z, gx1[p].w};
            _Float16* ph = Bh[bf] + (lr + 64 * p) * HG_S + 8 * lq;
            _Float16* pl = Bl[bf] + (lr + 64 * p) * HG_S + 8 * lq;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                const _Float16 h = (_Float16)xv[e];
                ph[e] = h;
                pl[e] = (_Float16)(xv[e] - (float)h);
            }
        }
    };
    float acc[2][BT][8];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < BT; b++)
#pragma unroll
            for (int i = 0; i < 8; i++) acc[a][b][i] = 0.f;
    xr_v8f cacc[2][BT];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < BT; b++) cacc[a][b] = (xr_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nk = K / 32;
    load(0);
    store(0);
    if (nk > 1) load(1);
    __syncthreads();
    for (int ks = 0; ks < nk; ks++) {
        const int bf = SB ? 0 : ks & 1;
        if (SB && ks > 0) {
            __syncthreads();
            store(0);
            __syncthreads();
            if (ks + 1 < nk) load(ks + 1);
        }
        /* fresh matrix-unit sums each step, added into acc in fp32 (the units' own long sums lose low bits:
           k_hgx_wt carried over K = 2,048 was 1e-5 off the fp64 product, per step 1e-7) */
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < BT; b++) cacc[a][b] = (xr_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; h++) {
#if QX_WMMA == 11
            xr_v16h fa[2], fh[BT], fl[BT];
#pragma unroll
            for (int a = 0; a < 2; a++) fa[a] = *(const xr_v16h*)(As[bf] + (wr + 16 * a + cn) * HG_S + 16 * h);
#pragma unroll
            for (int b = 0; b < BT; b++) {
                fh[b] = *(const xr_v16h*)(Bh[bf] + (wp + 16 * b + cn) * HG_S + 16 * h);
                fl[b] = *(const xr_v16h*)(Bl[bf] + (wp + 16 * b + cn) * HG_S + 16 * h);
            }
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int b = 0; b < BT; b++) {
                    cacc[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[a], fh[b], cacc[a][b]);
                    cacc[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[a], fl[b], cacc[a][b]);
                }
#else
            xr_v8h fa[2], fh[BT], fl[BT];
#pragma unroll
            for (int a = 0; a < 2; a++) fa[a] = *(const xr_v8h*)(As[bf] + (wr + 16 * a + cn) * HG_S + 16 * h + 8 * hi);
#pragma unroll
            for (int b = 0; b < BT; b++) {
                fh[b] = *(const xr_v8h*)(Bh[bf] + (wp + 16 * b + cn) * HG_S + 16 * h + 8 * hi);
                fl[b] = *(const xr_v8h*)(Bl[bf] + (wp + 16 * b + cn) * HG_S + 16 * h + 8 * hi);
            }
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int b = 0; b < BT; b++) {
                    cacc[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa[a], fh[b], cacc[a][b]);
                    cacc[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fa[a], fl[b], cacc[a][b]);
                }
#endif
        }
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < BT; b++)
#pragma unroll
                for (int i = 0; i < 8; i++)
                    acc[a][b][i] = Q8 ? fmaf(cacc[a][b][i], dws[bf][wr + 16 * a + XW_ROW(i, hi)], acc[a][b][i])
                                      : acc[a][b][i] + cacc[a][b][i];
        if (!SB) {
            if (ks + 1 < nk) {
                store(bf ^ 1);
                if (ks + 2 < nk) load(ks + 2);
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < BT; b++) {
            const int t = t0 + wp + 16 * b + cn;
            if (t >= T) continue;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int r = r0 + wr + 16 * a + XW_ROW(i, hi);
                if (r < N) Y[(size_t)t * ldy + r] = acc[a][b][i];
            }
        }
}
extern "C" __global__ void __launch_bounds__(256) k_hgx_wt(const float* X, const unsigned short* W, float* Y, int T,
                                                           int N, int K, int ldy) {
    hgx_body<0>(X, W, Y, T, N, K, ldy);
}
extern "C" __global__ void __launch_bounds__(256) k_q8h_wt(const float* X, const uint8_t* W, float* Y, int T, int N,
                                                           int K, int ldy) {
    hgx_body<1>(X, W, Y, T, N, K, ldy);
}
extern "C" __global__ void __launch_bounds__(256) k_q8h_wts(const float* X, const uint8_t* W, float* Y, int T, int N,
                                                            int K, int ldy) {
    hgx_body<1, 1>(X, W, Y, T, N, K, ldy);
}
extern "C" __global__ void __launch_bounds__(256) k_q8h_wts4(const float* X, const uint8_t* W, float* Y, int T, int N,
                                                             int K, int ldy) {
    hgx_body<1, 1, 4>(X, W, Y, T, N, K, ldy);
}
extern "C" __global__ void __launch_bounds__(256) k_hgx_wts4(const float* X, const unsigned short* W, float* Y, int T,
                                                             int N, int K, int ldy) {
    hgx_body<0, 1, 4>(X, W, Y, T, N, K, ldy);
}
extern "C" __global__ void __launch_bounds__(256) k_hgx_wts(const float* X, const unsigned short* W, float* Y, int T,
                                                            int N, int K, int ldy) {
    hgx_body<0, 1>(X, W, Y, T, N, K, ldy);
}
#else
extern "C" __global__ void k_hgx_wt(const float* X, const unsigned short* W, float* Y, int T, int N, int K, int ldy) {}
extern "C" __global__ void k_q8h_wt(const float* X, const uint8_t* W, float* Y, int T, int N, int K, int ldy) {}
extern "C" __global__ void k_q8h_wts(const float* X, const uint8_t* W, float* Y, int T, int N, int K, int ldy) {}
extern "C" __global__ void k_q8h_wts4(const float* X, const uint8_t* W, float* Y, int T, int N, int K, int ldy) {}
extern "C" __global__ void k_hgx_wts4(const float* X, const unsigned short* W, float* Y, int T, int N, int K, int ldy) {}
extern "C" __global__ void k_hgx_wts(const float* X, const unsigned short* W, float* Y, int T, int N, int K, int ldy) {}
#endif
/* ---------------------------------------------------------------- k_hgxx_wt: precise fp32 x fp32 products on WMMA
   Y [M, N] (row stride ldy) = X [M, K] (row stride ldx) . W [N, K]^T (row stride ldw), both fp32, each split as it
   is loaded into hi + lo fp16; three v_wmma_f32_16x16x16_f16 products a tile (Wh Xh + Wh Xl + Wl Xh; the missing
   Wl Xl is about 2^-22 of the product), fresh matrix-unit sums each 32 values added in fp32. For the precise prompt
   attention (the scores q . k and the values p . v) where rocBLAS's fp32 GEMMs ran on plain kernels. A block:
   128 rows of W x 64 rows of X, 8 waves of 32 x 32, one shared buffer. K a multiple of 32. */
#if QX_WMMA
extern "C" __global__ void __launch_bounds__(256) k_hgxx_wt(const float* X, long long ldx, const float* W, long long ldw,
                                                            float* Y, long long ldy, int M, int N, int K) {
    __shared__ __align__(16) _Float16 Ah[128 * HG_S], Al[128 * HG_S], Bh[64 * HG_S], Bl[64 * HG_S];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, cn = lane & 15, hi = lane >> 4;
    const int wr = (w & 3) * 32, wp = (w >> 2) * 32;
    const int r0 = blockIdx.x * 128, t0 = blockIdx.y * 64;
    const int lr = tid >> 2, lq = tid & 3;
    const bool va = r0 + lr < N, vb = r0 + 64 + lr < N, vx = t0 + lr < M;
    const float* wa = W + (size_t)(va ? r0 + lr : 0) * ldw + 8 * lq;
    const float* wb = W + (size_t)(vb ? r0 + 64 + lr : 0) * ldw + 8 * lq;
    const float* xa = X + (size_t)(vx ? t0 + lr : 0) * ldx + 8 * lq;
    float acc[2][2][8];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 2; b++)
#pragma unroll
            for (int i = 0; i < 8; i++) acc[a][b][i] = 0.f;
    float4 a0, a1, b0, b1, x0, x1;
    const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
#define HXX_LD(k_) do { a0 = va ? *(const float4*)(wa + (k_)) : z; a1 = va ? *(const float4*)(wa + (k_) + 4) : z;      \
                        b0 = vb ? *(const float4*)(wb + (k_)) : z; b1 = vb ? *(const float4*)(wb + (k_) + 4) : z;      \
                        x0 = vx ? *(const float4*)(xa + (k_)) : z; x1 = vx ? *(const float4*)(xa + (k_) + 4) : z; } while (0)
#define HXX_SP(H_, L_, o_, v_) do { const _Float16 h_ = (_Float16)(v_); (H_)[o_] = h_; (L_)[o_] = (_Float16)((v_) - (float)h_); } while (0)
#define HXX_ST8(H_, L_, row_, p0_, p1_) do { _Float16* h8 = (H_) + (row_) * HG_S + 8 * lq; _Float16* l8 = (L_) + (row_) * HG_S + 8 * lq; \
        HXX_SP(h8, l8, 0, p0_.x); HXX_SP(h8, l8, 1, p0_.y); HXX_SP(h8, l8, 2, p0_.z); HXX_SP(h8, l8, 3, p0_.w);          \
        HXX_SP(h8, l8, 4, p1_.x); HXX_SP(h8, l8, 5, p1_.y); HXX_SP(h8, l8, 6, p1_.z); HXX_SP(h8, l8, 7, p1_.w); } while (0)
    const int nk = K / 32;
    HXX_LD(0);
    for (int ks = 0; ks < nk; ks++) {
        __syncthreads();
        HXX_ST8(Ah, Al, lr, a0, a1);
        HXX_ST8(Ah, Al, 64 + lr, b0, b1);
        HXX_ST8(Bh, Bl, lr, x0, x1);
        __syncthreads();
        if (ks + 1 < nk) HXX_LD(32 * (ks + 1));
        xr_v8f c[2][2];
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < 2; b++) c[a][b] = (xr_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; h++) {
#if QX_WMMA == 11
            xr_v16h fh[2], fl[2], gh[2], gl[2];
#pragma unroll
            for (int a = 0; a < 2; a++) {
                fh[a] = *(const xr_v16h*)(Ah + (wr + 16 * a + cn) * HG_S + 16 * h);
                fl[a] = *(const xr_v16h*)(Al + (wr + 16 * a + cn) * HG_S + 16 * h);
            }
#pragma unroll
            for (int b = 0; b < 2; b++) {
                gh[b] = *(const xr_v16h*)(Bh + (wp + 16 * b + cn) * HG_S + 16 * h);
                gl[b] = *(const xr_v16h*)(Bl + (wp + 16 * b + cn) * HG_S + 16 * h);
            }
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    c[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fh[a], gh[b], c[a][b]);
                    c[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fh[a], gl[b], c[a][b]);
                    c[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fl[a], gh[b], c[a][b]);
                }
#else
            xr_v8h fh[2], fl[2], gh[2], gl[2];
#pragma unroll
            for (int a = 0; a < 2; a++) {
                fh[a] = *(const xr_v8h*)(Ah + (wr + 16 * a + cn) * HG_S + 16 * h + 8 * hi);
                fl[a] = *(const xr_v8h*)(Al + (wr + 16 * a + cn) * HG_S + 16 * h + 8 * hi);
            }
#pragma unroll
            for (int b = 0; b < 2; b++) {
                gh[b] = *(const xr_v8h*)(Bh + (wp + 16 * b + cn) * HG_S + 16 * h + 8 * hi);
                gl[b] = *(const xr_v8h*)(Bl + (wp + 16 * b + cn) * HG_S + 16 * h + 8 * hi);
            }
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    c[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fh[a], gh[b], c[a][b]);
                    c[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fh[a], gl[b], c[a][b]);
                    c[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fl[a], gh[b], c[a][b]);
                }
#endif
        }
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int b = 0; b < 2; b++)
#pragma unroll
                for (int i = 0; i < 8; i++) acc[a][b][i] += c[a][b][i];
    }
#undef HXX_LD
#undef HXX_SP
#undef HXX_ST8
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 2; b++) {
            const int t = t0 + wp + 16 * b + cn;
            if (t >= M) continue;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int r = r0 + wr + 16 * a + XW_ROW(i, hi);
                if (r < N) Y[(size_t)t * ldy + r] = acc[a][b][i];
            }
        }
}
#else
extern "C" __global__ void k_hgxx_wt(const float* X, long long ldx, const float* W, long long ldw, float* Y,
                                     long long ldy, int M, int N, int K) {}
#endif
/* ---------------------------------------------------------------- k_xr8_wt: float activations as two int8 levels
   (KINDI_QXG_XR8, AMD, opt-in): per 32 values x = sx q8 + sr r8 + e with q8 = round(x / sx), sx = max |x| / 127, then
   r = x - sx q8 and r8 = round(r / sr), sr = max |r| / 127 (|e| <= sr / 2, about 2^-16 of the block's largest value;
   k_xr_wt's fp16 residual: about 2^-19). Both products on v_wmma_i32_16x16x16_iu8 (exact integers), so no fp16
   operands: c = sx (q . q8) + sr (q . r8), then k_xr_wt's fold. Same tiles and arguments as k_xr_wt, with r8 (int8)
   and its steps srg in place of the fp16 residual. k_xres8 makes q8, sx, r8, sr and xs (the sums of x). */
extern "C" __global__ void k_xres8(const float* x, long long n32, int8_t* q8, float* sx, int8_t* r8, float* sr,
                                   float* xs) {
    const long long b = (long long)blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (b >= n32) return;
    const float v = x[32 * b + lane];
    float m = fabsf(v), s_ = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        s_ += __shfl_xor_sync(0xffffffffu, s_, o);
    }
    const float sc = m / 127.f;
    int q = m > 0.f ? __float2int_rn(v / sc) : 0;
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    const float r = v - sc * (float)q;
    float m2 = fabsf(r);
#pragma unroll
    for (int o = 16; o; o >>= 1) m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, o));
    const float s2 = m2 / 127.f;
    int q2 = m2 > 0.f ? __float2int_rn(r / s2) : 0;
    q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
    q8[32 * b + lane] = (int8_t)q;
    r8[32 * b + lane] = (int8_t)q2;
    if (lane == 0) { sx[b] = sc; sr[b] = s2; xs[b] = s_; }
}
#if QX_WMMA
template <int NP, int SB = 0>   /* SB 1: one shared buffer (half the shared memory: more blocks a CU), two barriers a step */
static __device__ __forceinline__ void xr8_body(int cols, const uint8_t* const* mats, int part, const int4* tiles,
                                                const int* ptok, const int* pslot, int nsel, int in_pair,
                                                const int8_t* xq, const float* sxg, const int8_t* xr8,
                                                const float* srg, const float* xs, float* out, int ldo) {
    constexpr int WR = NP == 16 ? 8 : 4, WP = 8 / WR, AT = 128 / (16 * WR), BT = NP / (16 * WP);
    constexpr int NB = SB ? 1 : 2;
    __shared__ __align__(16) int Aq[NB][128 * XRW_SQ], Bq[NB][NP * XRW_SQ], Br[NB][NP * XRW_SQ];
    __shared__ float rs_[NB][128], rm_[NB][128], xs_[NB][NP], sx_[NB][NP], sr_[NB][NP];
    const int4 tl = tiles[blockIdx.y];
    if (tl.z <= tl.y) return;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, cn = lane & 15, hi = lane >> 4;
    const int wr = (w % WR) * (16 * AT), wp = (w / WR) * (16 * BT);
    const int p0 = tl.y, np = tl.z - tl.y, rw0 = blockIdx.x * 128;
    const long long rb = (long long)(cols / 256) * 144;
    const uint8_t* W = mats[3 * tl.x + part];
    const int lr = tid >> 1, half = tid & 1;
    const int nsub = cols / 32;
    const uint8_t* arow = W + (size_t)(rw0 + lr) * rb;
    const bool ldb = lr < NP;
    const int pr_l = ldb && lr < np ? (in_pair ? p0 + lr : ptok[p0 + lr]) : -1;
    const size_t prb = (size_t)(pr_l >= 0 ? pr_l : 0);
    uint4 qv, b8, c8;
    float xsv = 0.f, sxv = 0.f, srv = 0.f;
    float acc[AT][BT][8];
#pragma unroll
    for (int a = 0; a < AT; a++)
#pragma unroll
        for (int b = 0; b < BT; b++)
#pragma unroll
            for (int i = 0; i < 8; i++) acc[a][b][i] = 0.f;
#define XR8_LOAD(js_) do {                                                                                         \
        const int bk_ = (js_) >> 3, j_ = (js_) & 7;                                                                \
        qv = *(const uint4*)(arow + (size_t)bk_ * 144 + 16 + 32 * (j_ >> 1) + 16 * half);                          \
        if (pr_l >= 0) {                                                                                           \
            b8 = *(const uint4*)(xq + prb * cols + 32 * (js_) + 16 * half);                                        \
            c8 = *(const uint4*)(xr8 + prb * cols + 32 * (js_) + 16 * half);                                       \
            xsv = xs[prb * nsub + (js_)]; sxv = sxg[prb * nsub + (js_)]; srv = srg[prb * nsub + (js_)];            \
        } else { b8 = c8 = make_uint4(0u, 0u, 0u, 0u); xsv = sxv = srv = 0.f; }                                   \
    } while (0)
#define XR8_STORE(js_, bf_) do {                                                                                   \
        const int bk_ = (js_) >> 3, j_ = (js_) & 7, sh_ = (j_ & 1) ? 4 : 0;                                       \
        *(uint4*)(Aq[bf_] + lr * XRW_SQ + 4 * half) = make_uint4((qv.x >> sh_) & 0x0F0F0F0Fu,                      \
            (qv.y >> sh_) & 0x0F0F0F0Fu, (qv.z >> sh_) & 0x0F0F0F0Fu, (qv.w >> sh_) & 0x0F0F0F0Fu);                \
        if (half == 0) { float a_, m_; xf_scales(arow + (size_t)bk_ * 144, j_, &a_, &m_);                          \
                         rs_[bf_][lr] = a_; rm_[bf_][lr] = m_;                                                     \
                         if (ldb) { xs_[bf_][lr] = xsv; sx_[bf_][lr] = sxv; sr_[bf_][lr] = srv; } }                \
        if (ldb) {                                                                                                 \
            *(uint4*)(Bq[bf_] + lr * XRW_SQ + 4 * half) = b8;                                                      \
            *(uint4*)(Br[bf_] + lr * XRW_SQ + 4 * half) = c8;                                                      \
        }                                                                                                          \
    } while (0)
    XR8_LOAD(0);
    XR8_STORE(0, 0);
    if (nsub > 1) XR8_LOAD(1);
    __syncthreads();
    for (int js = 0; js < nsub; js++) {
        const int bf = SB ? 0 : js & 1;
        if (SB && js > 0) {
            __syncthreads();                           /* the previous step's tiles are consumed */
            XR8_STORE(js, 0);
            __syncthreads();
            if (js + 1 < nsub) XR8_LOAD(js + 1);
        }
        xw_v8i ci[AT][BT], cr[AT][BT];
#pragma unroll
        for (int a = 0; a < AT; a++)
#pragma unroll
            for (int b = 0; b < BT; b++) {
                ci[a][b] = (xw_v8i){0, 0, 0, 0, 0, 0, 0, 0};
                cr[a][b] = (xw_v8i){0, 0, 0, 0, 0, 0, 0, 0};
            }
#pragma unroll
        for (int h = 0; h < 2; h++) {
#if QX_WMMA == 11
            xw_v4i ia[AT], ib[BT], ir[BT];
#pragma unroll
            for (int a = 0; a < AT; a++) {
                const int* p = Aq[bf] + (wr + 16 * a + cn) * XRW_SQ + 4 * h;
                ia[a] = (xw_v4i){p[0], p[1], p[2], p[3]};
            }
#pragma unroll
            for (int b = 0; b < BT; b++) {
                const int* p = Bq[bf] + (wp + 16 * b + cn) * XRW_SQ + 4 * h;
                ib[b] = (xw_v4i){p[0], p[1], p[2], p[3]};
                const int* q = Br[bf] + (wp + 16 * b + cn) * XRW_SQ + 4 * h;
                ir[b] = (xw_v4i){q[0], q[1], q[2], q[3]};
            }
#pragma unroll
            for (int a = 0; a < AT; a++)
#pragma unroll
                for (int b = 0; b < BT; b++) {
                    ci[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, ia[a], true, ib[b], ci[a][b], false);
                    cr[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, ia[a], true, ir[b], cr[a][b], false);
                }
#else
            xw_v2i ia[AT], ib[BT], ir[BT];
#pragma unroll
            for (int a = 0; a < AT; a++) {
                const int* p = Aq[bf] + (wr + 16 * a + cn) * XRW_SQ + 4 * h + 2 * hi;
                ia[a] = (xw_v2i){p[0], p[1]};
            }
#pragma unroll
            for (int b = 0; b < BT; b++) {
                const int* p = Bq[bf] + (wp + 16 * b + cn) * XRW_SQ + 4 * h + 2 * hi;
                ib[b] = (xw_v2i){p[0], p[1]};
                const int* q = Br[bf] + (wp + 16 * b + cn) * XRW_SQ + 4 * h + 2 * hi;
                ir[b] = (xw_v2i){q[0], q[1]};
            }
#pragma unroll
            for (int a = 0; a < AT; a++)
#pragma unroll
                for (int b = 0; b < BT; b++) {
                    ci[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, ia[a], true, ib[b], ci[a][b],
                                                                                false);
                    cr[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, ia[a], true, ir[b], cr[a][b],
                                                                                false);
                }
#endif
        }
#pragma unroll
        for (int a = 0; a < AT; a++)
#pragma unroll
            for (int b = 0; b < BT; b++) {
                const int pr = wp + 16 * b + cn;
                const float sxp = sx_[bf][pr], srp = sr_[bf][pr], xsp = xs_[bf][pr];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int row = wr + 16 * a + XW_ROW(i, hi);
                    const float c = fmaf(sxp, (float)ci[a][b][i], srp * (float)cr[a][b][i]);
                    acc[a][b][i] = fmaf(c, rs_[bf][row], acc[a][b][i]);
                    acc[a][b][i] = fmaf(-rm_[bf][row], xsp, acc[a][b][i]);
                }
            }
        if (!SB) {
            if (js + 1 < nsub) {
                XR8_STORE(js + 1, bf ^ 1);
                if (js + 2 < nsub) XR8_LOAD(js + 2);
            }
            __syncthreads();
        }
    }
#undef XR8_LOAD
#undef XR8_STORE
#pragma unroll
    for (int a = 0; a < AT; a++)
#pragma unroll
        for (int b = 0; b < BT; b++) {
            const int pr = wp + 16 * b + cn;
            if (pr >= np) continue;
            const int n = p0 + pr;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int row = rw0 + wr + 16 * a + XW_ROW(i, hi);
                if (in_pair) out[((size_t)ptok[n] * nsel + pslot[n]) * ldo + row] = acc[a][b][i];
                else out[(size_t)n * ldo + row] = acc[a][b][i];
            }
        }
}
#define XR8_KERNEL(name, NP_) extern "C" __global__ void __launch_bounds__(256) name(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* sxg, const int8_t* xr8, const float* srg, const float* xs, float* out, int ldo) { xr8_body<NP_>(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xq, sxg, xr8, srg, xs, out, ldo); }
#else
#define XR8_KERNEL(name, NP_) extern "C" __global__ void name(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* sxg, const int8_t* xr8, const float* srg, const float* xs, float* out, int ldo) {}
#endif
XR8_KERNEL(k_xr8_wt, 64)
XR8_KERNEL(k_xr8_wt32, 32)
XR8_KERNEL(k_xr8_wt16, 16)
#if QX_WMMA
extern "C" __global__ void __launch_bounds__(256) k_xr8_wt16s(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* sxg, const int8_t* xr8, const float* srg, const float* xs, float* out, int ldo) { xr8_body<16, 1>(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xq, sxg, xr8, srg, xs, out, ldo); }
extern "C" __global__ void __launch_bounds__(256) k_xr8_wt32s(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* sxg, const int8_t* xr8, const float* srg, const float* xs, float* out, int ldo) { xr8_body<32, 1>(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xq, sxg, xr8, srg, xs, out, ldo); }
#else
extern "C" __global__ void k_xr8_wt16s(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* sxg, const int8_t* xr8, const float* srg, const float* xs, float* out, int ldo) {}
extern "C" __global__ void k_xr8_wt32s(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* sxg, const int8_t* xr8, const float* srg, const float* xs, float* out, int ldo) {}
#endif
/* ---------------------------------------------------------------- k_xr24_wt*: float activations as three int8 levels
   (AMD precise default candidate, KINDI_QXG_XR24): x = sx q8 + sr r8 + st t8 + e per 32 values, each level the
   rounding of the previous residual to int8 (|e| <= st / 2, about 2^-24 of the block's largest value: the fp32
   rounding level), all three products on iu8 WMMA (gfx12: twice the fp16 rate; hi + lo needs two fp16 products).
   xr24_body is xr8_body with the third level. k_xres24 makes the levels and xs. */
extern "C" __global__ void k_xres24(const float* x, long long n32, int8_t* q8, float* sx, int8_t* r8, float* sr,
                                    int8_t* t8, float* stv, float* xs) {
    const long long b = (long long)blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (b >= n32) return;
    float v = x[32 * b + lane];
    float s_ = v;
#pragma unroll
    for (int o = 16; o; o >>= 1) s_ += __shfl_xor_sync(0xffffffffu, s_, o);
    int8_t* outs[3] = {q8, r8, t8};
    float* scs[3] = {sx, sr, stv};
#pragma unroll
    for (int l = 0; l < 3; l++) {
        float m = fabsf(v);
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float sc = m / 127.f;
        int q = m > 0.f ? __float2int_rn(v / sc) : 0;
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        outs[l][32 * b + lane] = (int8_t)q;
        if (lane == 0) scs[l][b] = sc;
        v = v - sc * (float)q;
    }
    if (lane == 0) xs[b] = s_;
}
#if QX_WMMA
template <int NP, int SB = 0>   /* SB 1: one shared buffer (half the shared memory: more blocks a CU), two barriers a step */
static __device__ __forceinline__ void xr24_body(int cols, const uint8_t* const* mats, int part, const int4* tiles,
                                                const int* ptok, const int* pslot, int nsel, int in_pair,
                                                const int8_t* xq, const float* sxg, const int8_t* xr8,
                                                const float* srg, const int8_t* xt8, const float* stg,
                                                const float* xs, float* out, int ldo) {
    constexpr int WR = NP == 16 ? 8 : 4, WP = 8 / WR, AT = 128 / (16 * WR), BT = NP / (16 * WP);
    constexpr int NB = SB ? 1 : 2;
    __shared__ __align__(16) int Aq[NB][128 * XRW_SQ], Bq[NB][NP * XRW_SQ], Br[NB][NP * XRW_SQ], Bt[NB][NP * XRW_SQ];
    __shared__ float rs_[NB][128], rm_[NB][128], xs_[NB][NP], sx_[NB][NP], sr_[NB][NP], st_[NB][NP];
    const int4 tl = tiles[blockIdx.y];
    if (tl.z <= tl.y) return;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, cn = lane & 15, hi = lane >> 4;
    const int wr = (w % WR) * (16 * AT), wp = (w / WR) * (16 * BT);
    const int p0 = tl.y, np = tl.z - tl.y, rw0 = blockIdx.x * 128;
    const long long rb = (long long)(cols / 256) * 144;
    const uint8_t* W = mats[3 * tl.x + part];
    const int lr = tid >> 1, half = tid & 1;
    const int nsub = cols / 32;
    const uint8_t* arow = W + (size_t)(rw0 + lr) * rb;
    const bool ldb = lr < NP;
    const int pr_l = ldb && lr < np ? (in_pair ? p0 + lr : ptok[p0 + lr]) : -1;
    const size_t prb = (size_t)(pr_l >= 0 ? pr_l : 0);
    uint4 qv, b8, c8, t8;
    float xsv = 0.f, sxv = 0.f, srv = 0.f, stv = 0.f;
    float acc[AT][BT][8];
#pragma unroll
    for (int a = 0; a < AT; a++)
#pragma unroll
        for (int b = 0; b < BT; b++)
#pragma unroll
            for (int i = 0; i < 8; i++) acc[a][b][i] = 0.f;
#define XR24_LOAD(js_) do {                                                                                         \
        const int bk_ = (js_) >> 3, j_ = (js_) & 7;                                                                \
        qv = *(const uint4*)(arow + (size_t)bk_ * 144 + 16 + 32 * (j_ >> 1) + 16 * half);                          \
        if (pr_l >= 0) {                                                                                           \
            b8 = *(const uint4*)(xq + prb * cols + 32 * (js_) + 16 * half);                                        \
            c8 = *(const uint4*)(xr8 + prb * cols + 32 * (js_) + 16 * half);                                       \
            t8 = *(const uint4*)(xt8 + prb * cols + 32 * (js_) + 16 * half);                                       \
            stv = stg[prb * nsub + (js_)];                                                                          \
            xsv = xs[prb * nsub + (js_)]; sxv = sxg[prb * nsub + (js_)]; srv = srg[prb * nsub + (js_)];            \
        } else { b8 = c8 = t8 = make_uint4(0u, 0u, 0u, 0u); xsv = sxv = srv = stv = 0.f; }                                   \
    } while (0)
#define XR24_STORE(js_, bf_) do {                                                                                   \
        const int bk_ = (js_) >> 3, j_ = (js_) & 7, sh_ = (j_ & 1) ? 4 : 0;                                       \
        *(uint4*)(Aq[bf_] + lr * XRW_SQ + 4 * half) = make_uint4((qv.x >> sh_) & 0x0F0F0F0Fu,                      \
            (qv.y >> sh_) & 0x0F0F0F0Fu, (qv.z >> sh_) & 0x0F0F0F0Fu, (qv.w >> sh_) & 0x0F0F0F0Fu);                \
        if (half == 0) { float a_, m_; xf_scales(arow + (size_t)bk_ * 144, j_, &a_, &m_);                          \
                         rs_[bf_][lr] = a_; rm_[bf_][lr] = m_;                                                     \
                         if (ldb) { xs_[bf_][lr] = xsv; sx_[bf_][lr] = sxv; sr_[bf_][lr] = srv; st_[bf_][lr] = stv; } }                \
        if (ldb) {                                                                                                 \
            *(uint4*)(Bq[bf_] + lr * XRW_SQ + 4 * half) = b8;                                                      \
            *(uint4*)(Br[bf_] + lr * XRW_SQ + 4 * half) = c8;                                                      \
            *(uint4*)(Bt[bf_] + lr * XRW_SQ + 4 * half) = t8;                                                      \
        }                                                                                                          \
    } while (0)
    XR24_LOAD(0);
    XR24_STORE(0, 0);
    if (nsub > 1) XR24_LOAD(1);
    __syncthreads();
    for (int js = 0; js < nsub; js++) {
        const int bf = SB ? 0 : js & 1;
        if (SB && js > 0) {
            __syncthreads();                           /* the previous step's tiles are consumed */
            XR24_STORE(js, 0);
            __syncthreads();
            if (js + 1 < nsub) XR24_LOAD(js + 1);
        }
        xw_v8i ci[AT][BT], cr[AT][BT], ct[AT][BT];
#pragma unroll
        for (int a = 0; a < AT; a++)
#pragma unroll
            for (int b = 0; b < BT; b++) {
                ci[a][b] = (xw_v8i){0, 0, 0, 0, 0, 0, 0, 0};
                cr[a][b] = (xw_v8i){0, 0, 0, 0, 0, 0, 0, 0};
                ct[a][b] = (xw_v8i){0, 0, 0, 0, 0, 0, 0, 0};
            }
#pragma unroll
        for (int h = 0; h < 2; h++) {
#if QX_WMMA == 11
            xw_v4i ia[AT], ib[BT], ir[BT], it[BT];
#pragma unroll
            for (int a = 0; a < AT; a++) {
                const int* p = Aq[bf] + (wr + 16 * a + cn) * XRW_SQ + 4 * h;
                ia[a] = (xw_v4i){p[0], p[1], p[2], p[3]};
            }
#pragma unroll
            for (int b = 0; b < BT; b++) {
                const int* p = Bq[bf] + (wp + 16 * b + cn) * XRW_SQ + 4 * h;
                ib[b] = (xw_v4i){p[0], p[1], p[2], p[3]};
                const int* q = Br[bf] + (wp + 16 * b + cn) * XRW_SQ + 4 * h;
                ir[b] = (xw_v4i){q[0], q[1], q[2], q[3]};
                const int* u = Bt[bf] + (wp + 16 * b + cn) * XRW_SQ + 4 * h;
                it[b] = (xw_v4i){u[0], u[1], u[2], u[3]};
            }
#pragma unroll
            for (int a = 0; a < AT; a++)
#pragma unroll
                for (int b = 0; b < BT; b++) {
                    ci[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, ia[a], true, ib[b], ci[a][b], false);
                    cr[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, ia[a], true, ir[b], cr[a][b], false);
                    ct[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, ia[a], true, it[b], ct[a][b], false);
                }
#else
            xw_v2i ia[AT], ib[BT], ir[BT], it[BT];
#pragma unroll
            for (int a = 0; a < AT; a++) {
                const int* p = Aq[bf] + (wr + 16 * a + cn) * XRW_SQ + 4 * h + 2 * hi;
                ia[a] = (xw_v2i){p[0], p[1]};
            }
#pragma unroll
            for (int b = 0; b < BT; b++) {
                const int* p = Bq[bf] + (wp + 16 * b + cn) * XRW_SQ + 4 * h + 2 * hi;
                ib[b] = (xw_v2i){p[0], p[1]};
                const int* q = Br[bf] + (wp + 16 * b + cn) * XRW_SQ + 4 * h + 2 * hi;
                ir[b] = (xw_v2i){q[0], q[1]};
                const int* u = Bt[bf] + (wp + 16 * b + cn) * XRW_SQ + 4 * h + 2 * hi;
                it[b] = (xw_v2i){u[0], u[1]};
            }
#pragma unroll
            for (int a = 0; a < AT; a++)
#pragma unroll
                for (int b = 0; b < BT; b++) {
                    ci[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, ia[a], true, ib[b], ci[a][b],
                                                                                false);
                    cr[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, ia[a], true, ir[b], cr[a][b],
                                                                                false);
                    ct[a][b] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, ia[a], true, it[b], ct[a][b],
                                                                                false);
                }
#endif
        }
#pragma unroll
        for (int a = 0; a < AT; a++)
#pragma unroll
            for (int b = 0; b < BT; b++) {
                const int pr = wp + 16 * b + cn;
                const float sxp = sx_[bf][pr], srp = sr_[bf][pr], stp = st_[bf][pr], xsp = xs_[bf][pr];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int row = wr + 16 * a + XW_ROW(i, hi);
                    const float c = fmaf(sxp, (float)ci[a][b][i], fmaf(srp, (float)cr[a][b][i], stp * (float)ct[a][b][i]));
                    acc[a][b][i] = fmaf(c, rs_[bf][row], acc[a][b][i]);
                    acc[a][b][i] = fmaf(-rm_[bf][row], xsp, acc[a][b][i]);
                }
            }
        if (!SB) {
            if (js + 1 < nsub) {
                XR24_STORE(js + 1, bf ^ 1);
                if (js + 2 < nsub) XR24_LOAD(js + 2);
            }
            __syncthreads();
        }
    }
#undef XR24_LOAD
#undef XR24_STORE
#pragma unroll
    for (int a = 0; a < AT; a++)
#pragma unroll
        for (int b = 0; b < BT; b++) {
            const int pr = wp + 16 * b + cn;
            if (pr >= np) continue;
            const int n = p0 + pr;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int row = rw0 + wr + 16 * a + XW_ROW(i, hi);
                if (in_pair) out[((size_t)ptok[n] * nsel + pslot[n]) * ldo + row] = acc[a][b][i];
                else out[(size_t)n * ldo + row] = acc[a][b][i];
            }
        }
}
#define XR24_KERNEL(name, NP_, SB_) extern "C" __global__ void __launch_bounds__(256) name(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* sxg, const int8_t* xr8, const float* srg, const int8_t* xt8, const float* stg, const float* xs, float* out, int ldo) { xr24_body<NP_, SB_>(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xq, sxg, xr8, srg, xt8, stg, xs, out, ldo); }
#else
#define XR24_KERNEL(name, NP_, SB_) extern "C" __global__ void name(int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* sxg, const int8_t* xr8, const float* srg, const int8_t* xt8, const float* stg, const float* xs, float* out, int ldo) {}
#endif
XR24_KERNEL(k_xr24_wt, 64, 0)
XR24_KERNEL(k_xr24_wt32, 32, 0)
XR24_KERNEL(k_xr24_wt16, 16, 0)
XR24_KERNEL(k_xr24_wt16s, 16, 1)
XR24_KERNEL(k_xr24_wt32s, 32, 1)
/* k_xmm_tc's rows on float FMA (sm_5x / sm_6x: 1.0 K1 P5, the card's share of a prompt's routed experts). The
   codes (|c| <= 127) and the int8 inputs are small integers, so in fp32 every product is exact and every sum of 16
   of them (|sum| < 2^18 < 2^24) is exact too: a half sub-block's integer sum S comes out of FMA exactly, then
   I += m * (int)S as in k_xmm_tc. So I is k_xmm_tc's I, and the float step per weight block (in block order) is
   k_xmm_tc's: the same rows as the CPU (qx_cpu.c). A block: 128 rows of one expert and up to 64 of its pairs a pass;
   a thread: 8 rows x 4 pairs. Per 32-value sub-block the codes (128 rows) and the inputs (64 pairs) go to shared
   memory as floats, value-major, so a thread reads its 8 rows and 4 pairs of a value with three 16-byte loads. */
#ifndef MXF_R
#define MXF_R 64
#endif
#ifndef MXF_P
#define MXF_P 128
#endif
#define MXF_RT (MXF_R / 16)                              /* rows a thread (16 row groups, runs of 4) */
#define MXF_PT (MXF_P / 16)                              /* pairs a thread (16 pair groups, runs of 4, 64 apart) */
#define MXF_TPP (256 / MXF_P)                            /* threads loading one pair's 32 values */
#define MXF_VC (32 / MXF_TPP)                            /* values each of them loads */
/* k_xmm_mxf folds m into the codes (w = code * m, an exact small integer) and sums w * x in fp32 over FL values
   before taking the integer: FL is the longest run (a multiple of 32 that divides the block) with
   FL * max|code * m| * 127 < 2^24, so every partial sum is an exact integer. */
static __device__ __forceinline__ int mxf_fl(int ty) {
    switch (ty) {
    case T_Q6_K: case T_IQ4_XS: return 32;              /* 32 * 128 * 127 * 32;  127 * 32 * 127 * 32 */
    case T_IQ2_XXS: case T_IQ2_XS:                      /* 43 * 31 */
    case T_IQ2_S: case T_IQ3_XXS: case T_Q5_K: return 64; /* 43 * 31, 62 * 31, 31 * 63 (* 127 * 64) */
    case T_Q4_K: return 128;                            /* 15 * 63 * 127 * 128 */
    default: return 256;                                /* Q3_K 4 * 32, IQ3_S 15 * 31, m = 1 formats */
    }
}
/* WHOLE: the format's run is its whole block (mxf_fl >= block values: Q3_K, IQ3_S, Q8_0, IQ4_NL, Q2_0), so the
   block's integer is the run's (int)S and there is no I (fewer registers: two blocks an SM on Maxwell) */
template <bool WHOLE>
static __device__ __forceinline__ void xmm_mxf_body(int ty, int cols, int rows, int ab, const uint8_t* const* mats,
                                                     int part, const int* pstart, const int* ptok, const int* pslot,
                                                     int nsel, int in_pair, const int8_t* xq, const float* xs,
                                                     float* out, int ldo) {
    /* value-major tiles; 16-byte chunks swizzled by value (XOR) so the transposing stores have no bank conflicts */
    __shared__ __align__(16) float wf[32][MXF_R];       /* [value][row ^ (v & ~3)] */
    __shared__ __align__(16) float xf[32][MXF_P];       /* [value][pair ^ (v & ~(MXF_VC - 1))] */
    __shared__ int mnsm2[8][MXF_R], xsum2[8][MXF_P];
    __shared__ float dwsm2[MXF_R], dmsm2[MXF_R], xsc2[MXF_P];
    __shared__ int prow[MXF_P];                          /* the pass's input rows (token or pair) */
    const bool kqt = kq(ty);
    const int u = blockIdx.y, tid = threadIdx.x, r0 = blockIdx.x * MXF_R;
    const int tr = tid >> 4, tp = tid & 15;
    const int per = blk_vals(ty), bytes = blk_bytes(ty), sub = per / 32, nbk = cols / per, nxs = cols / ab;
    const int fl = min(mxf_fl(ty), per) / 32;           /* sub-blocks per exact fp32 run */
    const long long rb = (long long)(cols / per) * bytes;
    const uint8_t* M = mats[3 * u + part];
    const int p_lo = pstart[u], p_hi = pstart[u + 1];
    for (int pp = p_lo; pp < p_hi; pp += MXF_P) {
        const int np = min(MXF_P, p_hi - pp);
        __syncthreads();
        for (int q = tid; q < MXF_P; q += 256) prow[q] = q < np ? (in_pair ? pp + q : ptok[pp + q]) : -1;
        float A[MXF_RT][MXF_PT];
#pragma unroll
        for (int i = 0; i < MXF_RT; i++)
#pragma unroll
            for (int k = 0; k < MXF_PT; k++) A[i][k] = 0.f;
        for (int bk = 0; bk < nbk; bk++) {
            int I[WHOLE ? 1 : MXF_RT][WHOLE ? 1 : MXF_PT];
            float S[MXF_RT][MXF_PT];
            if (!WHOLE) {
#pragma unroll
                for (int i = 0; i < MXF_RT; i++)
#pragma unroll
                    for (int k = 0; k < MXF_PT; k++) I[WHOLE ? 0 : i][WHOLE ? 0 : k] = 0;
            }
            __syncthreads();
            for (int q = tid; q < MXF_P; q += 256)
                xsc2[q] = prow[q] >= 0 ? xs[(size_t)prow[q] * nxs + bk * per / ab] : 0.f;
            for (int j = 0; j < sub; j++) {
                __syncthreads();                        /* the previous sub-block's tiles are no longer read */
                /* inputs: MXF_P pairs x 32 values; MXF_TPP threads a pair, MXF_VC values each */
                {
                    const int pr = tid / MXF_TPP, c = tid % MXF_TPP;
                    int xw[MXF_VC / 4];
#pragma unroll
                    for (int ww = 0; ww < MXF_VC / 4; ww++) xw[ww] = 0;
                    if (prow[pr] >= 0) {
                        const int* src = (const int*)(xq + (size_t)prow[pr] * cols + (size_t)bk * per + 32 * j + MXF_VC * c);
#pragma unroll
                        for (int ww = 0; ww < MXF_VC / 4; ww++) xw[ww] = src[ww];
                    }
                    int sx = 0;
#pragma unroll
                    for (int ww = 0; ww < MXF_VC / 4; ww++)
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            const int v = (int)(int8_t)(xw[ww] >> (8 * k));
                            xf[MXF_VC * c + 4 * ww + k][pr ^ (MXF_VC * c)] = (float)v;
                            sx += v;
                        }
                    if (kqt) {                          /* the pass's x sums per sub-block */
#pragma unroll
                        for (int o = 1; o < MXF_TPP; o <<= 1) sx += __shfl_xor_sync(0xffffffffu, sx, o);
                        if (c == 0) xsum2[j][pr] = sx;
                    }
                }
                /* codes times m: MXF_R rows x 8 words of 4 codes */
                for (int q = tid; q < MXF_R * 8; q += 256) {
                    const int row = q >> 3, l8 = q & 7;
                    int m = 0, c = 0;
                    float dw = 0.f;
                    if (r0 + row < rows) {
                        const uint8_t* b = M + (size_t)(r0 + row) * rb + (size_t)bk * bytes;
                        if (kqt) {
                            int mn = 0;
                            c = kq_codes4(ty, b, j, l8, &m, &mn);
                            dw = f16(b);
                            if (l8 == 0) { mnsm2[j][row] = mn; dmsm2[row] = f16(b + 2); }
                        } else
                            c = codes4(ty, b, j, l8, &m, &dw);
                    } else if (kqt && l8 == 0) { mnsm2[j][row] = 0; dmsm2[row] = 0.f; }
#pragma unroll
                    for (int k = 0; k < 4; k++) wf[4 * l8 + k][row ^ (4 * l8)] = (float)((int)(int8_t)(c >> (8 * k)) * m);
                    if (l8 == 0) dwsm2[row] = dw;
                }
                __syncthreads();
                if (WHOLE ? j == 0 : j % fl == 0) {
#pragma unroll
                    for (int i = 0; i < MXF_RT; i++)
#pragma unroll
                        for (int k = 0; k < MXF_PT; k++) S[i][k] = 0.f;
                }
#pragma unroll 4
                for (int v = 0; v < 32; v++) {
                    const int sw = v & ~3, sx = v & ~(MXF_VC - 1);
                    float w[MXF_RT], x[MXF_PT];
#pragma unroll
                    for (int c = 0; c < MXF_RT / 4; c++) {
                        const float4 a = *(const float4*)&wf[v][(MXF_RT * tr + 4 * c) ^ sw];
                        w[4 * c] = a.x; w[4 * c + 1] = a.y; w[4 * c + 2] = a.z; w[4 * c + 3] = a.w;
                    }
#pragma unroll
                    for (int c = 0; c < MXF_PT / 4; c++) {
                        const float4 a = *(const float4*)&xf[v][(4 * tp + 64 * c) ^ sx];
                        x[4 * c] = a.x; x[4 * c + 1] = a.y; x[4 * c + 2] = a.z; x[4 * c + 3] = a.w;
                    }
#pragma unroll
                    for (int i = 0; i < MXF_RT; i++)
#pragma unroll
                        for (int k = 0; k < MXF_PT; k++) S[i][k] = fmaf(w[i], x[k], S[i][k]);
                }
                if (!WHOLE && (j + 1) % fl == 0) {
#pragma unroll
                    for (int i = 0; i < MXF_RT; i++)
#pragma unroll
                        for (int k = 0; k < MXF_PT; k++) I[WHOLE ? 0 : i][WHOLE ? 0 : k] += (int)S[i][k];
                }
            }
            /* k_xmm_tc's float step for this weight block */
#pragma unroll
            for (int i = 0; i < MXF_RT; i++) {
                const int row = MXF_RT * tr + i;
#pragma unroll
                for (int k = 0; k < MXF_PT; k++) {
                    const int pr = 4 * tp + 64 * (k >> 2) + (k & 3);
                    const float s = __fmul_rn(dwsm2[row], xsc2[pr]);
                    const int Ik = WHOLE ? (int)S[i][k] : I[WHOLE ? 0 : i][WHOLE ? 0 : k];
                    A[i][k] = __fadd_rn(A[i][k], __fmul_rn((float)Ik, s));
                    if (!WHOLE && kqt) {
                        int N = 0;
                        for (int jj = 0; jj < 8; jj++) N += mnsm2[jj][row] * xsum2[jj][pr];
                        A[i][k] = __fsub_rn(A[i][k], __fmul_rn((float)N, __fmul_rn(dmsm2[row], xsc2[pr])));
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < MXF_RT; i++)
#pragma unroll
            for (int k = 0; k < MXF_PT; k++) {
                const int lp = 4 * tp + 64 * (k >> 2) + (k & 3), n = pp + lp, r = r0 + MXF_RT * tr + i;
                if (lp >= np || r >= rows) continue;
                if (in_pair) out[((size_t)ptok[n] * nsel + pslot[n]) * ldo + r] = A[i][k];
                else out[(size_t)n * ldo + r] = A[i][k];
            }
    }
}

#define MXF_ARGS int ty, int cols, int rows, int ab, const uint8_t* const* mats, int part, const int* pstart, \
                 const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* xs, \
                 float* out, int ldo
extern "C" __global__ void __launch_bounds__(256, 2) k_xmm_mxf(MXF_ARGS) {
    xmm_mxf_body<false>(ty, cols, rows, ab, mats, part, pstart, ptok, pslot, nsel, in_pair, xq, xs, out, ldo);
}
extern "C" __global__ void __launch_bounds__(256, 2) k_xmm_mxf1(MXF_ARGS) {
    xmm_mxf_body<true>(ty, cols, rows, ab, mats, part, pstart, ptok, pslot, nsel, in_pair, xq, xs, out, ldo);
}

/* ---------------------------------------------------------------- tiled int8 expert GEMM (item G, sm_80+)
   The same value rows as k_xmm_tc (and so as qx_cpu.c), computed as a tiled GEMM. A block takes 128 rows of one
   expert and up to 64 of its pairs (one entry of a tile list made on the host: expert, first pair, end pair), so a
   ragged set of experts is one launch of (rows / 128) x tiles blocks. The k dimension runs in slices of 64 values:
   - the weights of a slice are decoded once per block into int8 rows in shared memory (a thread decodes one row's
     32-value sub-block; its raw bytes are loaded one slice ahead into registers; the grids are in shared memory);
   - the slice's inputs (64 pairs x 64 bytes) and activation steps arrive with cp.async, three slices deep;
   - both tiles have their 16-byte chunks swizzled by row, so ldmatrix reads them without bank conflicts;
   - 8 warps, each 32 rows x 32 pairs: per 32 values 2 A and 2 B ldmatrix.x4 feed 8 mma.
   Integer sums: per 16 values (IQ2_S, two m per sub-block) or per 32 (one m) the exact s8 x s8 sum is taken times the
   row's m; the formats without m (Q2_0, IQ4_NL) sum a whole weight block on the tensor cores. Integer sums are exact
   in any order, so I equals k_xmm_tc's I; then per weight block, in block order, k_xmm_tc's float step
   A = A + (float)I * (dw * xs[pair][block * per / ab]). Bits: k_xmm_tc's, i.e. the CPU's. */
#ifndef XG_PD_MAX
#define XG_PD_MAX 1     /* k_xtile weight prefetch depth in slices; 2 measured slower (Q4_K 1.17 vs 1.05 ms, 3090) */
#endif
#define XG_BM 128
#define XG_BN 64
static __device__ __forceinline__ uint32_t xg_sa(const void* p) {
#if QX_HIP                                      /* sm_80+ only (the tensor-core GEMM); not used on AMD */
    return 0;
#else
    uint64_t a;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p));
    return (uint32_t)a;
#endif
}
static __device__ __forceinline__ uint32_t xg_u16(const uint8_t* p) { return *(const uint16_t*)p; }
static __device__ __forceinline__ uint32_t xg_u32(const uint8_t* p) { return xg_u16(p) | (xg_u16(p + 2) << 16); }
/* 4 magnitude bytes (1 .. 127, never 0: true of all three grids) with the signs of the low 4 bits of s; the same
   bytes as pack4: a negative byte is 256 - v = (v ^ 255) + 1, and no carry leaves a byte since v >= 1 */
static __device__ __forceinline__ uint32_t xg_sign(uint32_t mag, uint32_t s) {
    const uint32_t lo = ((s & 15u) * 0x00204081u) & 0x01010101u;
    return (mag ^ (lo * 255u)) + lo;
}
/* 4 nibbles (one per byte) to the bytes of c_lv4: the low 8 entries from (t0, t1), the high 8 from (t2, t3) */
static __device__ __forceinline__ uint32_t xg_lv4(uint32_t nb, const uint32_t* t) {
    uint32_t u = nb & 0x07070707u;
    u |= u >> 4;
    const uint32_t sel = (u & 0xFFu) | ((u >> 8) & 0xFF00u);
    const uint32_t lo = __byte_perm(t[0], t[1], sel), hi = __byte_perm(t[2], t[3], sel);
    const uint32_t mk = ((nb >> 3) & 0x01010101u) * 255u;
    return (lo & ~mk) | (hi & mk);
}

/* per format: values and bytes of a weight block, how m goes (0: per 16, 1: per 32, 2: none), the grid words kept in
   shared memory; fetch() loads one 32-value sub-block's raw bytes (2-byte loads: blocks are only 2-aligned), decode()
   makes its 8 code words (codes4's for i = 0..7), the m of its two halves and dw */
template <int TY> struct XG;
template <> struct XG<T_IQ2_S> {
    enum { PER = 256, BYTES = 82, MODE = 0, GW = 2048, NR = 4 };
    static __device__ __forceinline__ const uint32_t* grid() { return (const uint32_t*)nbq_iq2s_grid; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) {
        r[0] = xg_u16(b); r[1] = xg_u32(b + 2 + 4 * j); r[2] = xg_u32(b + 34 + 4 * j);
        r[3] = b[66 + j] | ((uint32_t)b[74 + j] << 8);
    }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
        const uint32_t qh = r[3] & 255u, sc = (r[3] >> 8) & 255u;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t idx = ((r[1] >> (8 * l)) & 255u) | (((qh >> (2 * l)) & 3u) << 8), s = (r[2] >> (8 * l)) & 255u;
            const uint2 gg = *(const uint2*)&gt[2 * idx];
            q[2 * l] = xg_sign(gg.x, s);
            q[2 * l + 1] = xg_sign(gg.y, s >> 4);
        }
        m[0] = 2 * (int)(sc & 15u) + 1; m[1] = 2 * (int)(sc >> 4) + 1;
        *dw = __fmul_rn(h2f((unsigned short)r[0]), 0.125f);
    }
};
template <> struct XG<T_IQ3_XXS> {
    enum { PER = 256, BYTES = 98, MODE = 1, GW = 256, NR = 4 };
    static __device__ __forceinline__ const uint32_t* grid() { return nbq_iq3xxs_grid; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) {
        r[0] = xg_u16(b); r[1] = xg_u32(b + 2 + 8 * j); r[2] = xg_u32(b + 6 + 8 * j); r[3] = xg_u32(b + 66 + 4 * j);
    }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
        const uint32_t aux = r[3];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint32_t idx = (r[1 + (i >> 2)] >> (8 * (i & 3))) & 255u;
            const uint32_t s7 = (aux >> (7 * (i >> 1))) & 127u, sg = s7 | ((uint32_t)(__popc(s7) & 1) << 7);
            q[i] = xg_sign(gt[idx], sg >> (4 * (i & 1)));
        }
        m[0] = m[1] = 2 * (int)(aux >> 28) + 1;
        *dw = __fmul_rn(h2f((unsigned short)r[0]), 0.25f);
    }
};
template <> struct XG<T_IQ3_S> {
    enum { PER = 256, BYTES = 110, MODE = 1, GW = 512, NR = 4 };
    static __device__ __forceinline__ const uint32_t* grid() { return nbq_iq3s_grid; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) {
        r[0] = xg_u16(b) | ((uint32_t)b[106 + (j >> 1)] << 16) | ((uint32_t)b[66 + j] << 24);
        r[1] = xg_u32(b + 2 + 8 * j); r[2] = xg_u32(b + 6 + 8 * j); r[3] = xg_u32(b + 74 + 4 * j);
    }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
        const uint32_t qh = r[0] >> 24, sc = (r[0] >> 16) & 255u;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint32_t idx = ((r[1 + (i >> 2)] >> (8 * (i & 3))) & 255u) | (((qh >> i) & 1u) << 8);
            q[i] = xg_sign(gt[idx], (r[3] >> (8 * (i >> 1))) >> (4 * (i & 1)));
        }
        m[0] = m[1] = 2 * (int)((sc >> (4 * (j & 1))) & 15u) + 1;
        *dw = h2f((unsigned short)(r[0] & 0xFFFFu));
    }
};
/* IQ2_XXS (66 bytes: d, 32 x u16 = 4 grid bytes + 4 x 7-bit signs and a 4-bit scale per 32 values) and IQ2_XS (74 bytes:
   d, 32 x u16 = 9-bit grid + 7-bit signs, 8 scale bytes); the codes, m and dw of codes4(), eight words at once */
template <> struct XG<T_IQ2_XXS> {
    enum { PER = 256, BYTES = 66, MODE = 1, GW = 512, NR = 4 };
    static __device__ __forceinline__ const uint32_t* grid() { return (const uint32_t*)nbq_iq2xxs_grid; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) {
        r[0] = xg_u16(b); r[1] = xg_u32(b + 2 + 8 * j); r[2] = xg_u32(b + 6 + 8 * j); r[3] = 0;
    }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
        const uint32_t aux = r[2];
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t idx = (r[1] >> (8 * l)) & 255u, s7 = (aux >> (7 * l)) & 127u;
            const uint32_t sg = s7 | ((uint32_t)(__popc(s7) & 1) << 7);
            const uint2 gg = *(const uint2*)&gt[2 * idx];
            q[2 * l] = xg_sign(gg.x, sg);
            q[2 * l + 1] = xg_sign(gg.y, sg >> 4);
        }
        m[0] = m[1] = 2 * (int)(aux >> 28) + 1;
        *dw = __fmul_rn(h2f((unsigned short)r[0]), 0.125f);
    }
};
template <> struct XG<T_IQ2_XS> {
    enum { PER = 256, BYTES = 74, MODE = 0, GW = 1024, NR = 4 };
    static __device__ __forceinline__ const uint32_t* grid() { return (const uint32_t*)nbq_iq2xs_grid; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) {
        r[0] = xg_u16(b); r[1] = xg_u32(b + 2 + 8 * j); r[2] = xg_u32(b + 6 + 8 * j); r[3] = b[66 + j];
    }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t w = (r[1 + (l >> 1)] >> (16 * (l & 1))) & 0xFFFFu, s7 = w >> 9;
            const uint32_t sg = s7 | ((uint32_t)(__popc(s7) & 1) << 7);
            const uint2 gg = *(const uint2*)&gt[2 * (w & 511u)];
            q[2 * l] = xg_sign(gg.x, sg);
            q[2 * l + 1] = xg_sign(gg.y, sg >> 4);
        }
        m[0] = 2 * (int)(r[3] & 15u) + 1; m[1] = 2 * (int)(r[3] >> 4) + 1;
        *dw = __fmul_rn(h2f((unsigned short)r[0]), 0.125f);
    }
};
static __device__ __forceinline__ uint32_t xg_iq1_pack(uint32_t w, int dl) {
    uint32_t out = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int v = 8 * (int)(int8_t)(uint8_t)(w >> (8 * k)) + dl;
        out |= (uint32_t)(uint8_t)(int8_t)v << (8 * k);
    }
    return out;
}
template <> struct XG<T_IQ1_S> {
    enum { PER = 256, BYTES = 50, MODE = 0, GW = 4096, NR = 3 };
    static __device__ __forceinline__ const uint32_t* grid() { return (const uint32_t*)nbq_iq1s_grid; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) {
        r[0] = xg_u16(b); r[1] = xg_u32(b + 2 + 4 * j); r[2] = xg_u16(b + 34 + 2 * j);
    }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
        const int dl = (r[2] & 0x8000u) ? -1 : 1;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t idx = ((r[1] >> (8 * l)) & 255u) | (((r[2] >> (3 * l)) & 7u) << 8);
            const uint2 gg = *(const uint2*)&gt[2 * idx];
            q[2 * l] = xg_iq1_pack(gg.x, dl);
            q[2 * l + 1] = xg_iq1_pack(gg.y, dl);
        }
        m[0] = m[1] = 2 * (int)((r[2] >> 12) & 7u) + 1;
        *dw = __fmul_rn(h2f((unsigned short)r[0]), 0.125f);
    }
};
template <> struct XG<T_IQ1_M> {
    enum { PER = 256, BYTES = 56, MODE = 0, GW = 4096, NR = 4 };
    static __device__ __forceinline__ const uint32_t* grid() { return (const uint32_t*)nbq_iq1s_grid; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) {
        r[0] = xg_u32(b + 4 * j); r[1] = xg_u16(b + 32 + 2 * j);
        r[2] = xg_u16(b + 48 + 2 * (j >> 1));
        r[3] = (xg_u16(b + 48) >> 12) | ((xg_u16(b + 50) >> 8) & 0xF0u) | ((xg_u16(b + 52) >> 4) & 0xF00u) | (xg_u16(b + 54) & 0xF000u);
    }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t qh = (r[1] >> (8 * (l >> 1))) & 0xFFu;
            const uint32_t idx = ((r[0] >> (8 * l)) & 255u) | ((qh << (8 - 4 * (l & 1))) & 0x700u);
            const uint2 gg = *(const uint2*)&gt[2 * idx];
            const int dl = ((qh >> (3 + 4 * (l & 1))) & 1u) ? -1 : 1;
            q[2 * l] = xg_iq1_pack(gg.x, dl);
            q[2 * l + 1] = xg_iq1_pack(gg.y, dl);
        }
        const int sh = 6 * (j & 1);
        m[0] = 2 * (int)((r[2] >> sh) & 7u) + 1;
        m[1] = 2 * (int)((r[2] >> (sh + 3)) & 7u) + 1;
        *dw = __fmul_rn(h2f((unsigned short)r[3]), 0.125f);
    }
};
template <> struct XG<T_IQ4_XS> {
    enum { PER = 256, BYTES = 136, MODE = 1, GW = 1, NR = 6 };
    static __device__ __forceinline__ const uint32_t* grid() { return 0; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) {
        r[0] = xg_u16(b) | ((uint32_t)b[4 + (j >> 1)] << 16); r[1] = xg_u16(b + 2);
#pragma unroll
        for (int k = 0; k < 4; k++) r[2 + k] = xg_u32(b + 8 + 16 * j + 4 * k);
    }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            q[k] = xg_lv4(r[2 + k] & 0x0F0F0F0Fu, lv);
            q[4 + k] = xg_lv4((r[2 + k] >> 4) & 0x0F0F0F0Fu, lv);
        }
        const uint32_t sl = r[0] >> 16;
        m[0] = m[1] = (int)(((sl >> (4 * (j & 1))) & 15u) | (((r[1] >> (2 * j)) & 3u) << 4)) - 32;
        *dw = h2f((unsigned short)(r[0] & 0xFFFFu));
    }
};
template <> struct XG<T_IQ4_NL> {
    enum { PER = 32, BYTES = 18, MODE = 2, GW = 1, NR = 5 };
    static __device__ __forceinline__ const uint32_t* grid() { return 0; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) {
        r[0] = xg_u16(b);
#pragma unroll
        for (int k = 0; k < 4; k++) r[1 + k] = xg_u32(b + 2 + 4 * k);
    }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            q[k] = xg_lv4(r[1 + k] & 0x0F0F0F0Fu, lv);
            q[4 + k] = xg_lv4((r[1 + k] >> 4) & 0x0F0F0F0Fu, lv);
        }
        m[0] = m[1] = 1;
        *dw = h2f((unsigned short)r[0]);
    }
};
template <> struct XG<T_Q2_0> {
    enum { PER = 64, BYTES = 18, MODE = 2, GW = 1, NR = 3 };
    static __device__ __forceinline__ const uint32_t* grid() { return 0; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) {
        r[0] = xg_u16(b); r[1] = xg_u32(b + 2 + 8 * j); r[2] = xg_u32(b + 6 + 8 * j);
    }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint32_t x = (r[1 + (i >> 2)] >> (8 * (i & 3))) & 255u;
            const uint32_t v = (x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303u;   /* 2-bit field k -> byte k */
            q[i] = ((v | 0x80808080u) - 0x01010101u) ^ 0x80808080u;                 /* bytewise v - 1 */
        }
        m[0] = m[1] = 1;
        *dw = h2f((unsigned short)r[0]);
    }
};

/* Q6_K: (q - 32) codes, an int8 scale per 16 values (MODE 0), d at the end of the block */
template <> struct XG<T_Q6_K> {
    enum { PER = 256, BYTES = 210, MODE = 0, GW = 1, NR = 17 };
    static __device__ __forceinline__ const uint32_t* grid() { return 0; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) {
        const int n = j >> 2, p = j & 3;
        r[0] = xg_u16(b + 208) | ((uint32_t)b[192 + 8 * n + 2 * p] << 16) | ((uint32_t)b[193 + 8 * n + 2 * p] << 24);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            r[1 + k] = xg_u32(b + 64 * n + ((p & 1) ? 32 : 0) + 4 * k);
            r[9 + k] = xg_u32(b + 128 + 32 * n + 4 * k);
        }
    }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
        const int p = j & 3;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t nib = ((p & 2) ? (r[1 + k] >> 4) : r[1 + k]) & 0x0F0F0F0Fu;
            q[k] = __vsub4(nib | (((r[9 + k] >> (2 * p)) & 0x03030303u) << 4), 0x20202020u);
        }
        m[0] = (int)(int8_t)((r[0] >> 16) & 255u); m[1] = (int)(int8_t)(r[0] >> 24);
        *dw = h2f((unsigned short)(r[0] & 0xFFFFu));
    }
};
/* Q4_K: codes q >= 0 with a scale and a min per 32 values (MODE 3: as MODE 1, plus N = sum_j mn_j * sum(x_j) and the
   second float step A = A - (float)N * (dmin * xs) at the end of each block: row_dot256_kq's steps) */
template <> struct XG<T_Q4_K> {
    enum { PER = 256, BYTES = 144, MODE = 3, GW = 1, NR = 10 };
    static __device__ __forceinline__ const uint32_t* grid() { return 0; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) {
        const int k = j & 3, u = j >> 2;
        const int x = b[4 + k], y = b[8 + k], z = b[12 + k];
        const int sc = ((u ? z : x) & 15) | ((x >> (2 * u)) & 48);
        const int mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
        r[0] = xg_u32(b);
        r[1] = (uint32_t)sc | ((uint32_t)mn << 8);
#pragma unroll
        for (int i = 0; i < 8; i++) r[2 + i] = xg_u32(b + 16 + 32 * (j >> 1) + 4 * i);
    }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
#pragma unroll
        for (int i = 0; i < 8; i++) q[i] = ((j & 1) ? (r[2 + i] >> 4) : r[2 + i]) & 0x0F0F0F0Fu;
        m[0] = m[1] = (int)(r[1] & 255u);
        *dw = h2f((unsigned short)(r[0] & 0xFFFFu));
    }
};

/* Where a sub-block's raw words come from (P4 hook). Default: row-major rows of weight blocks, row r of expert u's
   part at mats[3u + part] + r * rb, sub-block js at block js / SUBS. A format kept in another layout (Inkling's
   repacked NVFP4: separate scale and code arrays per expert) specializes XGAt<XG<its type>> and reads its own
   pointers from mats. */
template <class D> struct XGAt {
    static __device__ __forceinline__ void fetch_at(const uint8_t* const* mats, int u, int part, int row, int js,
                                                    int cols, uint32_t* raw) {
        enum { SUBS = D::PER / 32 };
        const long long rb = (long long)(cols / D::PER) * D::BYTES;
        D::fetch(mats[3 * u + part] + (size_t)row * rb + (size_t)(js / SUBS) * D::BYTES, js % SUBS, raw);
    }
};

/* Keep one resident Q4_K projection in 16-row strips. A warp that
   reads the same 16-byte plane from neighboring rows now reads adjacent bytes.
   The nine vector planes retain the original block header and nibble order. */
enum { T_Q4_K_STRIP = 149 };
template <> struct XG<T_Q4_K_STRIP> : XG<T_Q4_K> {};
template <> struct XGAt<XG<T_Q4_K_STRIP> > {
    static __device__ __forceinline__ void fetch_at(const uint8_t* const* mats, int u, int part, int row, int js,
                                                    int cols, uint32_t* raw) {
        const size_t strip = (size_t)(row >> 4) * (cols >> 8) + (js >> 3);
        const uint4* src = (const uint4*)mats[3 * u + part] + strip * 144 + (row & 15);
        const uint4 header = *src;
        const int j = js & 7, k = j & 3, upper = j >> 2;
        const int x = (header.y >> (8 * k)) & 255, y = (header.z >> (8 * k)) & 255;
        const int z = (header.w >> (8 * k)) & 255;
        const int scale = ((upper ? z : x) & 15) | ((x >> (2 * upper)) & 48);
        const int minimum = ((upper ? z >> 4 : y) & 15) | ((y >> (2 * upper)) & 48);
        raw[0] = header.x;
        raw[1] = (uint32_t)scale | ((uint32_t)minimum << 8);
        const uint4 lo = src[16 * (1 + 2 * (j >> 1))], hi = src[16 * (2 + 2 * (j >> 1))];
        raw[2] = lo.x; raw[3] = lo.y; raw[4] = lo.z; raw[5] = lo.w;
        raw[6] = hi.x; raw[7] = hi.y; raw[8] = hi.z; raw[9] = hi.w;
    }
};

extern "C" __global__ void k_xpack_q4k_strips(const uint8_t* const* mats, uint4* dst, const uint8_t** packed,
                                             int part, int columns, int rows) {
    const int expert = blockIdx.y, index = 3 * expert + part;
    const int blocks = columns >> 8, vectors = rows * blocks * 9;
    uint4* out = dst + (size_t)expert * vectors;
    const uint4* in = (const uint4*)mats[index];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vectors) return;
    const int strip = i / 144, row = 16 * (strip / blocks) + (i & 15);
    out[i] = in[(row * blocks + strip % blocks) * 9 + (i >> 4) % 9];
    if (i == 0) packed[index] = (const uint8_t*)out;
}

/* ---- Inkling's experts in their repacked GPU layout (inkling2_gpu.cu, k10-inkling). Both keep 16-row groups:
   og = (row >> 4) * (cols / PER_BLOCK) + block, a row's bytes at an offset of (row & 15) inside the group's slab.
   mats holds three pointers per (expert u, part): [3 * (3u + part)] scales, [+1] codes, [+2] the expert's float
   scale (NVFP4; may be null). */
#define T_INK_NVFP4 140
#define T_INK_Q8 141
/* ue4m3 at half its value (the codes below are twice the E2M1 values), as inkling2_gpu.cu d_ue4m3 */
static __device__ __forceinline__ float xg_ue4m3h(uint32_t x) {
    if (x == 0 || x == 0x7Fu) return 0.0f;
    const uint32_t e = (x >> 3) & 0xFu, m = x & 7u;
    if (e == 0) return (float)m * (1.0f / 1024.0f);
    return __uint_as_float(((e + 119u) << 23) | (m << 20));
}
/* 4 E2M1 nibbles (one per byte, sign in bit 3) -> 4 int8 codes 2 * value: 0 1 2 3 4 6 8 12, negated by the sign */
static __device__ __forceinline__ uint32_t xg_fp4x4(uint32_t n) {
    const uint32_t sel = (n & 7u) | ((n >> 4) & 0x70u) | ((n >> 8) & 0x700u) | ((n >> 12) & 0x7000u);
    const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t mk = ((n >> 3) & 0x01010101u) * 255u;
    return (__vsub4(0u, mag) & mk) | (mag & ~mk);
}
/* Inkling NVFP4 (g16): per 64-value block and 16-row group, 64 bytes of scales (row r: 4 bytes, the ue4m3 of its 4
   groups of 16 values) and 512 bytes of codes (row r: 32 bytes; half h = 16 bytes = 32 values as words x y z w:
   values 0-3 = low nibbles of x, 4-7 of y, 8-11 = high nibbles of x, 12-15 of y, 16-31 the same from z, w).
   MODE 4: m = the two per-16 float scales (times the expert scale), dw = 1. */
template <> struct XG<T_INK_NVFP4> {
    enum { PER = 32, BYTES = 0, MODE = 4, GW = 1, NR = 6 };
    static __device__ __forceinline__ const uint32_t* grid() { return 0; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) { (void)b; (void)j; (void)r; }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
        (void)j; (void)gt; (void)lv;
#pragma unroll
        for (int w = 0; w < 2; w++) {                  /* (x, y) then (z, w) */
            const uint32_t a = r[1 + 2 * w], b = r[2 + 2 * w];
            q[4 * w + 0] = xg_fp4x4(a & 0x0F0F0F0Fu);
            q[4 * w + 1] = xg_fp4x4(b & 0x0F0F0F0Fu);
            q[4 * w + 2] = xg_fp4x4((a >> 4) & 0x0F0F0F0Fu);
            q[4 * w + 3] = xg_fp4x4((b >> 4) & 0x0F0F0F0Fu);
        }
        const float es = __uint_as_float(r[5]);
        m[0] = __float_as_int(__fmul_rn(xg_ue4m3h(r[0] & 255u), es));
        m[1] = __float_as_int(__fmul_rn(xg_ue4m3h((r[0] >> 8) & 255u), es));
        *dw = 1.0f;
    }
};
template <> struct XGAt<XG<T_INK_NVFP4> > {
    static __device__ __forceinline__ void fetch_at(const uint8_t* const* mats, int u, int part, int row, int js,
                                                    int cols, uint32_t* raw) {
        const int k = 3 * (3 * u + part);
        const size_t og = (size_t)(row >> 4) * (cols / 64) + (js >> 1);
        const int rr = row & 15, h = js & 1;
        raw[0] = *(const uint16_t*)(mats[k] + og * 64 + 4 * rr + 2 * h);
        const uint4 c = *(const uint4*)(mats[k + 1] + og * 512 + 32 * rr + 16 * h);
        raw[1] = c.x; raw[2] = c.y; raw[3] = c.z; raw[4] = c.w;
        const float* es = (const float*)mats[k + 2];
        raw[5] = __float_as_uint(es ? *es : 1.0f);
    }
};
/* Inkling Q8_0 (g16): per 32-value block and 16-row group, 16 fp16 scales (row r at [r]) and 512 code bytes (row r:
   32 bytes in order). A whole block on the tensor cores (MODE 2), dw = the fp16 scale. */
template <> struct XG<T_INK_Q8> {
    enum { PER = 32, BYTES = 0, MODE = 2, GW = 1, NR = 9 };
    static __device__ __forceinline__ const uint32_t* grid() { return 0; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) { (void)b; (void)j; (void)r; }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
        (void)j; (void)gt; (void)lv;
#pragma unroll
        for (int i = 0; i < 8; i++) q[i] = r[1 + i];
        m[0] = m[1] = 1;
        *dw = h2f((unsigned short)r[0]);
    }
};
template <> struct XGAt<XG<T_INK_Q8> > {
    static __device__ __forceinline__ void fetch_at(const uint8_t* const* mats, int u, int part, int row, int js,
                                                    int cols, uint32_t* raw) {
        const int k = 3 * (3 * u + part);
        const size_t og = (size_t)(row >> 4) * (cols / 32) + js;
        const int rr = row & 15;
        raw[0] = *(const uint16_t*)(mats[k] + og * 32 + 2 * rr);
        const uint4 a = *(const uint4*)(mats[k + 1] + og * 512 + 32 * rr);
        const uint4 b = *(const uint4*)(mats[k + 1] + og * 512 + 32 * rr + 16);
        raw[1] = a.x; raw[2] = a.y; raw[3] = a.z; raw[4] = a.w;
        raw[5] = b.x; raw[6] = b.y; raw[7] = b.z; raw[8] = b.w;
    }
};

/* Inkling NVFP4 on the integer path (MODE 0, pf-cuda): the two ue4m3 scales of a 32-value block written as exact
   integers over one power of two. A positive ue4m3 x at half its value is I * 2^(E - 11) with I = 8 + mantissa,
   E = exponent (normal) or I = mantissa, E = 1 (subnormal). With Eb = max(min E, max E - 11), m_i = I_i << (E_i - Eb)
   (or I_i >> (Eb - E_i) when the two exponents are more than 11 apart: the smaller group then keeps its top bits)
   and dw = expert scale * 2^(Eb - 11). The 16-value integer sums times m_i add exactly in int32 (|sum| <= 16 * 12 *
   127, m < 2^15), and one float step per 32 values replaces MODE 4's two float products per 16. */
#define T_INK_NVFP4I 142
static __device__ __forceinline__ void xg_ue4m3_ie(uint32_t x, int* I, int* E) {
    if (x == 0 || x == 0x7Fu) { *I = 0; *E = 1; return; }
    const int e = (int)((x >> 3) & 0xFu), m = (int)(x & 7u);
    *I = e ? 8 + m : m;
    *E = e ? e : 1;
}
template <> struct XG<T_INK_NVFP4I> {
    enum { PER = 32, BYTES = 0, MODE = 0, GW = 1, NR = 6 };
    static __device__ __forceinline__ const uint32_t* grid() { return 0; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) { (void)b; (void)j; (void)r; }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
        (void)j; (void)gt; (void)lv;
#pragma unroll
        for (int w = 0; w < 2; w++) {
            const uint32_t a = r[1 + 2 * w], b = r[2 + 2 * w];
            q[4 * w + 0] = xg_fp4x4(a & 0x0F0F0F0Fu);
            q[4 * w + 1] = xg_fp4x4(b & 0x0F0F0F0Fu);
            q[4 * w + 2] = xg_fp4x4((a >> 4) & 0x0F0F0F0Fu);
            q[4 * w + 3] = xg_fp4x4((b >> 4) & 0x0F0F0F0Fu);
        }
        int I0, E0, I1, E1;
        xg_ue4m3_ie(r[0] & 255u, &I0, &E0);
        xg_ue4m3_ie((r[0] >> 8) & 255u, &I1, &E1);
        const int lo = E0 < E1 ? E0 : E1, hi = E0 < E1 ? E1 : E0, eb = lo > hi - 11 ? lo : hi - 11;
        m[0] = E0 >= eb ? I0 << (E0 - eb) : I0 >> (eb - E0);
        m[1] = E1 >= eb ? I1 << (E1 - eb) : I1 >> (eb - E1);
        *dw = __fmul_rn(__uint_as_float(r[5]), __uint_as_float((uint32_t)(eb - 11 + 127) << 23));
    }
};
template <> struct XGAt<XG<T_INK_NVFP4I> > {
    static __device__ __forceinline__ void fetch_at(const uint8_t* const* mats, int u, int part, int row, int js,
                                                    int cols, uint32_t* raw) {
        XGAt<XG<T_INK_NVFP4> >::fetch_at(mats, u, part, row, js, cols, raw);
    }
};

/* Inkling NVFP4 on the integer path with 64-value weight blocks (MODE 0, PER = 64; inputs quantized per 64, ab = 64):
   the four ue4m3 scales of a 64-value group over one power of two Eb = max(min E, max E - 10) (int32 holds the
   sum of four 16-value products then), so the float step runs once per 64 values. Each 32-value sub-block reads all
   four scale bytes of its group (raw[0]) and keeps the multipliers of its own two halves; dw is the group's. */
#define T_INK_NVFP4I64 144
template <> struct XG<T_INK_NVFP4I64> {
    enum { PER = 64, BYTES = 0, MODE = 0, GW = 1, NR = 7 };
    static __device__ __forceinline__ const uint32_t* grid() { return 0; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) { (void)b; (void)j; (void)r; }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
        (void)gt; (void)lv;
#pragma unroll
        for (int w = 0; w < 2; w++) {
            const uint32_t a = r[1 + 2 * w], b = r[2 + 2 * w];
            q[4 * w + 0] = xg_fp4x4(a & 0x0F0F0F0Fu);
            q[4 * w + 1] = xg_fp4x4(b & 0x0F0F0F0Fu);
            q[4 * w + 2] = xg_fp4x4((a >> 4) & 0x0F0F0F0Fu);
            q[4 * w + 3] = xg_fp4x4((b >> 4) & 0x0F0F0F0Fu);
        }
        int I[4], E[4];
#pragma unroll
        for (int k = 0; k < 4; k++) xg_ue4m3_ie((r[0] >> (8 * k)) & 255u, &I[k], &E[k]);
        int lo = E[0], hi = E[0];
#pragma unroll
        for (int k = 1; k < 4; k++) { lo = min(lo, E[k]); hi = max(hi, E[k]); }
        const int eb = lo > hi - 10 ? lo : hi - 10;
        const int h = j & 1, a0 = 2 * h, a1 = 2 * h + 1;   /* this sub-block's two halves */
        m[0] = E[a0] >= eb ? I[a0] << (E[a0] - eb) : I[a0] >> (eb - E[a0]);
        m[1] = E[a1] >= eb ? I[a1] << (E[a1] - eb) : I[a1] >> (eb - E[a1]);
        *dw = __fmul_rn(__uint_as_float(r[5]), __uint_as_float((uint32_t)(eb - 11 + 127) << 23));
    }
};
template <> struct XGAt<XG<T_INK_NVFP4I64> > {
    static __device__ __forceinline__ void fetch_at(const uint8_t* const* mats, int u, int part, int row, int js,
                                                    int cols, uint32_t* raw) {
        const int k = 3 * (3 * u + part);
        const size_t og = (size_t)(row >> 4) * (cols / 64) + (js >> 1);
        const int rr = row & 15, h = js & 1;
        raw[0] = *(const uint32_t*)(mats[k] + og * 64 + 4 * rr);              /* the group's four scales */
        const uint4 c = *(const uint4*)(mats[k + 1] + og * 512 + 32 * rr + 16 * h);
        raw[1] = c.x; raw[2] = c.y; raw[3] = c.z; raw[4] = c.w;
        const float* es = (const float*)mats[k + 2];
        raw[5] = __float_as_uint(es ? *es : 1.0f);
        raw[6] = 0;
    }
};

/* Q5_K: Q4_K's scales, mins and 4-bit codes plus a fifth bit per value (qh: bit j of byte l is value l of 32-value
   sub-block j); codes 0 .. 31, MODE 3 as Q4_K (row_dot256_kq's steps) */
template <> struct XG<T_Q5_K> {
    enum { PER = 256, BYTES = 176, MODE = 3, GW = 1, NR = 18 };
    static __device__ __forceinline__ const uint32_t* grid() { return 0; }
    static __device__ __forceinline__ void fetch(const uint8_t* b, int j, uint32_t* r) {
        const int k = j & 3, u = j >> 2;
        const int x = b[4 + k], y = b[8 + k], z = b[12 + k];
        const int sc = ((u ? z : x) & 15) | ((x >> (2 * u)) & 48);
        const int mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
        r[0] = xg_u32(b);
        r[1] = (uint32_t)sc | ((uint32_t)mn << 8);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            r[2 + i] = xg_u32(b + 48 + 32 * (j >> 1) + 4 * i);
            r[10 + i] = xg_u32(b + 16 + 4 * i);
        }
    }
    static __device__ __forceinline__ void decode(const uint32_t* r, int j, const uint32_t* gt, const uint32_t* lv,
                                                  uint32_t* q, int* m, float* dw) {
#pragma unroll
        for (int i = 0; i < 8; i++)
            q[i] = (((j & 1) ? (r[2 + i] >> 4) : r[2 + i]) & 0x0F0F0F0Fu) | (((r[10 + i] >> j) & 0x01010101u) << 4);
        m[0] = m[1] = (int)(r[1] & 255u);
        *dw = h2f((unsigned short)(r[0] & 0xFFFFu));
    }
};

static __device__ __forceinline__ void xg_mma16(int* d, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}
static __device__ __forceinline__ void xg_mma32(int* d, const uint32_t* a, const uint32_t* b, int c0, int c1, int c2,
                                                int c3) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%10,%11,%12,%13};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c0), "r"(c1), "r"(c2),
                   "r"(c3));
}
static __device__ __forceinline__ void xg_ldm4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
static __device__ __forceinline__ void xg_cp16(uint32_t dst, const void* src, int n) {
#if !QX_HIP
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n));
#endif
}
static __device__ __forceinline__ void xg_cp4(uint32_t dst, const void* src, int n) {
#if !QX_HIP
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(dst), "l"(src), "r"(n));
#endif
}
static __device__ __forceinline__ void xg_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
static __device__ __forceinline__ void xg_wait1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
static __device__ __forceinline__ int xg_c4(const int4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }

template <bool Compact> struct XgMultiplier { typedef int Word; };
template <> struct XgMultiplier<true> { typedef short Word; };

template <int TY, int BM = XG_BM, int BN = XG_BN, int AB_FINE = 0, bool Compact = false>
static __device__ __forceinline__ void xtile_body(int cols, int ab, const uint8_t* const* mats, int part, int ubase,
                                                  const int4* tiles, const int* ptok, const int* pslot, int nsel,
                                                  int in_pair, const int8_t* xq, const float* xs, float* out, int ldo) {
#if __CUDA_ARCH__ >= 800
    typedef XG<TY> D;
    static_assert(!Compact || TY == T_INK_NVFP4I, "compact NVFP4 tile requires 15-bit nonnegative multipliers");
    enum { SUBS = D::PER / 32, SCALE_SUBS = AB_FINE ? AB_FINE / 32 : SUBS };
    constexpr int InputStages = Compact ? 2 : 3;
    typedef typename XgMultiplier<Compact>::Word Multiplier;
    __shared__ __align__(128) uint8_t As[2][BM * 64];
    __shared__ __align__(128) uint8_t Bs[InputStages][BN * 64];
    __shared__ __align__(16) Multiplier mts[2][BM][4];
    __shared__ float dws[2][BM][2];              /* dw of the row's two sub-blocks of the slice */
    __shared__ float xss[InputStages][BN][2];    /* the pairs' activation steps for the two sub-blocks */
    __shared__ int mns[2][D::MODE == 3 ? BM : 1][2];   /* MODE 3: the rows' mins of the slice's two sub-blocks */
    __shared__ float dms[2][D::MODE == 3 ? BM : 1][2]; /* and their dmin */
    __shared__ int xsum[D::MODE == 3 ? BN : 1][2];      /* the pairs' sums of x over the two sub-blocks */
    __shared__ __align__(16) uint32_t gts[D::GW];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int4 tl = tiles[blockIdx.y];
    if (tl.z <= tl.y) return;                       /* an empty tile (a device-made list padded to its bound) */
    const int u = tl.x - ubase, p0 = tl.y, np = tl.z - tl.y, rw0 = blockIdx.x * BM;
    const int S = cols / 64, nxs = cols / ab;
    if (D::GW > 1) {
        const uint32_t* gsrc = D::grid();
        for (int i = tid; i < D::GW; i += blockDim.x) gts[i] = gsrc[i];
    }
    uint32_t lv[4];
#pragma unroll
    for (int k = 0; k < 4; k++)
        lv[k] = (uint32_t)(uint8_t)c_lv4[4 * k] | ((uint32_t)(uint8_t)c_lv4[4 * k + 1] << 8) |
                ((uint32_t)(uint8_t)c_lv4[4 * k + 2] << 16) | ((uint32_t)(uint8_t)c_lv4[4 * k + 3] << 24);
    /* decode role: row drow, sub-block dh of each slice */
    const int drow = (tid >> 1) & (BM - 1), dh = tid & 1;
    /* input role: pair bp, 16-byte chunk bc of each slice; activation steps: pair tid >> 1, sub-block tid & 1 */
    enum { BPT = BN / 64 };                          /* pairs a thread loads (64-pair groups) */
    const int bp = tid >> 2, bc = tid & 3;
    const int8_t* bsrcv[BPT];
    int bnv[BPT];
    uint32_t bdstv[BPT];
#pragma unroll
    for (int k = 0; k < BPT; k++) {
        const int pp = bp + 64 * k;
        bsrcv[k] = xq;
        bnv[k] = 0;
        if (pp < np) {
            const int n = p0 + pp;
            bsrcv[k] = xq + (size_t)(in_pair ? n : ptok[n]) * cols + 16 * bc;
            bnv[k] = 16;
        }
        bdstv[k] = xg_sa(&Bs[0][0]) + pp * 64 + ((bc ^ ((pp >> 1) & 3)) << 4);
    }
    const float* xsrc = xs;
    int xn = 0;
    if (tid < 2 * BN && (tid >> 1) < np) {
        const int n = p0 + (tid >> 1);
        xsrc = xs + (size_t)(in_pair ? n : ptok[n]) * nxs;
        xn = 4;
    }
    const uint32_t xdst = xg_sa(&xss[0][0][0]) + 4 * tid;
    uint32_t raw[D::NR];
    /* the warp's tile: rows 32 wm .. + 32, pairs 32 wn .. + 32; nv of its 4 groups of 8 pairs have pairs */
    enum { WM = BM / 32 };                           /* warps along the rows (WM x (8 / WM) warps) */
    const int wm = warp % WM, wn = warp / WM;
    const int nv = min(4, max(0, (np - 32 * wn + 7) / 8));
    int I[2][4][4], N[2][4][4];
    float A[2][4][4], F[2][4][4];                   /* F: MODE 4's float sum of the block's scaled 16-value sums */
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 4; b++)
#pragma unroll
            for (int c = 0; c < 4; c++) { I[a][b][c] = 0; N[a][b][c] = 0; A[a][b][c] = 0.f; F[a][b][c] = 0.f; }
    const uint32_t as0 = xg_sa(&As[0][0]), bs0 = xg_sa(&Bs[0][0]);
    const int mi = lane >> 3, rr = lane & 7;
#define XG_ISSUE(s_) do {                                                                                          \
        const int st_ = (s_) % InputStages;                                                                         \
        for (int k_ = 0; k_ < BPT; k_++)                                                                           \
            xg_cp16(bdstv[k_] + st_ * (BN * 64), bsrcv[k_] + (bnv[k_] ? 64 * (s_) : 0), bnv[k_]);                \
        if (tid < 2 * BN) {                                                                                        \
            const int sub_ = 2 * (s_) + (tid & 1);                                                                  \
            const int scale_ = AB_FINE ? sub_ / SCALE_SUBS : (sub_ / SUBS) * D::PER / ab;                            \
            xg_cp4(xdst + st_ * (BN * 8), xsrc + (xn ? scale_ : 0), xn);                                            \
        }                                                                                                         \
    } while (0)
#define XG_FETCH(s_) do {                                                                                          \
        const int js_ = 2 * (s_) + dh;                                                                             \
        XGAt<D>::fetch_at(mats, u, part, rw0 + drow, js_, cols, raw);                                            \
    } while (0)
#define XG_DECODE(s_) do {                                                                                         \
        const int bf_ = (s_) & 1, js_ = 2 * (s_) + dh;                                                             \
        uint32_t q_[8]; int m_[2]; float dw_;                                                                      \
        D::decode(raw, js_ % SUBS, gts, lv, q_, m_, &dw_);                                                         \
        uint8_t* row_ = &As[bf_][drow * 64];                                                                       \
        const int sw_ = (drow >> 1) & 3;                                                                           \
        *(uint4*)(row_ + (((2 * dh) ^ sw_) << 4)) = make_uint4(q_[0], q_[1], q_[2], q_[3]);                        \
        *(uint4*)(row_ + (((2 * dh + 1) ^ sw_) << 4)) = make_uint4(q_[4], q_[5], q_[6], q_[7]);                    \
        if (Compact) *(short2*)&mts[bf_][drow][2 * dh] = make_short2((short)m_[0], (short)m_[1]);                  \
        else *(int2*)&mts[bf_][drow][2 * dh] = make_int2(m_[0], m_[1]);                                             \
        dws[bf_][drow][dh] = dw_;                                                                                  \
        if (D::MODE == 3) { mns[bf_][drow][dh] = (int)((raw[1] >> 8) & 255u);                                     \
                            dms[bf_][drow][dh] = h2f((unsigned short)(raw[0] >> 16)); }                           \
    } while (0)
#define XG_DECODE_FROM(s_, R_) do {                                                                                            \
        const int bf_ = (s_) & 1, js_ = 2 * (s_) + dh;                                                             \
        uint32_t q_[8]; int m_[2]; float dw_;                                                                      \
        D::decode(R_, js_ % SUBS   , gts, lv, q_, m_, &dw_);                                                         \
        uint8_t* row_ = &As[bf_][drow * 64];                                                                       \
        const int sw_ = (drow >> 1) & 3;                                                                           \
        *(uint4*)(row_ + (((2 * dh) ^ sw_) << 4)) = make_uint4(q_[0], q_[1], q_[2], q_[3]);                        \
        *(uint4*)(row_ + (((2 * dh + 1) ^ sw_) << 4)) = make_uint4(q_[4], q_[5], q_[6], q_[7]);                    \
        if (Compact) *(short2*)&mts[bf_][drow][2 * dh] = make_short2((short)m_[0], (short)m_[1]);                  \
        else *(int2*)&mts[bf_][drow][2 * dh] = make_int2(m_[0], m_[1]);                                             \
        dws[bf_][drow][dh] = dw_;                                                                                  \
        if (D::MODE == 3) { mns[bf_][drow][dh] = (int)((R_[1] >> 8) & 255u) ;                                     \
                            dms[bf_][drow][dh] = h2f((unsigned short)(R_[0] >> 16)) ; }                           \
    } while (0)
    /* XG_PD (2 for formats of at most 10 raw words): slice k's raw words are in register buffer k % XG_PD, loaded
       XG_PD iterations before their decode. The loop runs in steps of two so each buffer is named at compile time. */
    enum { XG_PD = XG_PD_MAX >= 2 && D::NR <= 10 ? 2 : 1 };
    uint32_t raw1[D::NR];
#define XG_FETCH_TO(s_, R_) do {                                                                                   \
        const int js_ = 2 * (s_) + dh;                                                                             \
        XGAt<D>::fetch_at(mats, u, part, rw0 + drow, js_, cols, R_);                                               \
    } while (0)
    XG_FETCH_TO(0, raw);
    if (XG_PD == 2 && S > 1) XG_FETCH_TO(1, raw1);
    XG_ISSUE(0);
    xg_commit();
    if (!Compact) {
        if (S > 1) XG_ISSUE(1);
        xg_commit();
    }
    if (D::GW > 1) __syncthreads();                  /* the grid is in shared memory */
    XG_DECODE(0);                                     /* from raw */
    if (XG_PD == 2) { if (S > 2) XG_FETCH_TO(2, raw); }
    else if (S > 1) XG_FETCH_TO(1, raw);
    auto slice = [&](int s) {
        if (Compact) asm volatile("cp.async.wait_group 0;" ::: "memory");
        else xg_wait1();
        __syncthreads();                            /* slice s decoded and landed; slice s - 1 no longer read */
        const int next = s + InputStages - 1;
        if (next < S) XG_ISSUE(next);
        xg_commit();
        const int bf = s & 1, st = s % InputStages;
        if (D::MODE == 3) {                         /* the landed slice's per-pair sums of x (two sub-blocks) */
            if (tid < 2 * BN) {
                const int pr = tid >> 1, h = tid & 1;
                const uint8_t* rowb = &Bs[st][pr * 64];
                int sx = 0;
#pragma unroll
                for (int c2 = 0; c2 < 2; c2++) {
                    const uint4 v = *(const uint4*)(rowb + (((2 * h + c2) ^ ((pr >> 1) & 3)) << 4));
                    sx = __dp4a((int)v.x, 0x01010101, sx); sx = __dp4a((int)v.y, 0x01010101, sx);
                    sx = __dp4a((int)v.z, 0x01010101, sx); sx = __dp4a((int)v.w, 0x01010101, sx);
                }
                xsum[pr][h] = sx;
            }
            __syncthreads();
        }
        if (nv > 0) {
            int4 mr[2][2];
#pragma unroll
            for (int a = 0; a < 2; a++) {
                if (Compact) {
                    const short4 lo = *(const short4*)&mts[bf][32 * wm + 16 * a + g][0];
                    const short4 hi = *(const short4*)&mts[bf][32 * wm + 16 * a + g + 8][0];
                    mr[a][0] = make_int4(lo.x, lo.y, lo.z, lo.w);
                    mr[a][1] = make_int4(hi.x, hi.y, hi.z, hi.w);
                } else {
                    mr[a][0] = *(const int4*)&mts[bf][32 * wm + 16 * a + g][0];
                    mr[a][1] = *(const int4*)&mts[bf][32 * wm + 16 * a + g + 8][0];
                }
            }
#pragma unroll
            for (int q = 0; q < 2; q++) {
                uint32_t af[2][4], bq[4][2];
#pragma unroll
                for (int a = 0; a < 2; a++) {
                    const int row = 32 * wm + 16 * a + 8 * (mi & 1) + rr, ch = 2 * q + (mi >> 1);
                    xg_ldm4(af[a], as0 + bf * (BM * 64) + row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
                }
#pragma unroll
                for (int pr = 0; pr < 2; pr++) {
                    const int row = 32 * wn + 8 * (2 * pr + (mi >> 1)) + rr, ch = 2 * q + (mi & 1);
                    uint32_t r4[4];
                    xg_ldm4(r4, bs0 + st * (BN * 64) + row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
                    bq[2 * pr][0] = r4[0]; bq[2 * pr][1] = r4[1]; bq[2 * pr + 1][0] = r4[2]; bq[2 * pr + 1][1] = r4[3];
                }
#pragma unroll
                for (int a = 0; a < 2; a++)
#pragma unroll
                    for (int b = 0; b < 4; b++) {
                        if (b < nv) {
                            int* Ib = I[a][b];
                            if (D::MODE == 2) {
                                xg_mma32(Ib, af[a], bq[b], Ib[0], Ib[1], Ib[2], Ib[3]);
                            } else if (D::MODE == 1 || D::MODE == 3) {
                                int d[4];
                                xg_mma32(d, af[a], bq[b], 0, 0, 0, 0);
                                const int m0 = xg_c4(mr[a][0], 2 * q), m1 = xg_c4(mr[a][1], 2 * q);
                                Ib[0] += m0 * d[0]; Ib[1] += m0 * d[1]; Ib[2] += m1 * d[2]; Ib[3] += m1 * d[3];
                                if (D::MODE == 3) {
#pragma unroll
                                    for (int c = 0; c < 4; c++) {
                                        const int row = 32 * wm + 16 * a + g + 8 * (c >> 1);
                                        const int pr = 32 * wn + 8 * b + 2 * t + (c & 1);
                                        N[a][b][c] += mns[bf][row][q] * xsum[pr][q];
                                    }
                                }
                            } else if (D::MODE == 4) {
                                /* MODE 4 (NVFP4-style): decode's m are fp32 scale bits per 16 values; per half
                                   F = F + (float)isum16 * s16, halves in order; the block step below uses F */
                                float* Fb = F[a][b];
#pragma unroll
                                for (int h = 0; h < 2; h++) {
                                    int d[4];
                                    xg_mma16(d, af[a][2 * h], af[a][2 * h + 1], bq[b][h]);
                                    const float s0 = __int_as_float(xg_c4(mr[a][0], 2 * q + h));
                                    const float s1 = __int_as_float(xg_c4(mr[a][1], 2 * q + h));
                                    Fb[0] = __fadd_rn(Fb[0], __fmul_rn((float)d[0], s0));
                                    Fb[1] = __fadd_rn(Fb[1], __fmul_rn((float)d[1], s0));
                                    Fb[2] = __fadd_rn(Fb[2], __fmul_rn((float)d[2], s1));
                                    Fb[3] = __fadd_rn(Fb[3], __fmul_rn((float)d[3], s1));
                                }
                            } else {
#pragma unroll
                                for (int h = 0; h < 2; h++) {
                                    int d[4];
                                    xg_mma16(d, af[a][2 * h], af[a][2 * h + 1], bq[b][h]);
                                    const int m0 = xg_c4(mr[a][0], 2 * q + h), m1 = xg_c4(mr[a][1], 2 * q + h);
                                    Ib[0] += m0 * d[0]; Ib[1] += m0 * d[1]; Ib[2] += m1 * d[2]; Ib[3] += m1 * d[3];
                                }
                            }
                        }
                    }
                if ((2 * s + q + 1) % SCALE_SUBS == 0) {  /* the activation or weight scale group ends */
#pragma unroll
                    for (int a = 0; a < 2; a++) {
                        const float dw0 = dws[bf][32 * wm + 16 * a + g][q], dw1 = dws[bf][32 * wm + 16 * a + g + 8][q];
#pragma unroll
                        for (int b = 0; b < 4; b++) {
                            if (b < nv) {
#pragma unroll
                                for (int c = 0; c < 4; c++) {
                                    const float sc = __fmul_rn(c < 2 ? dw0 : dw1, xss[st][32 * wn + 8 * b + 2 * t + (c & 1)][q]);
                                    A[a][b][c] = __fadd_rn(A[a][b][c],
                                                           __fmul_rn(D::MODE == 4 ? F[a][b][c] : (float)I[a][b][c], sc));
                                    I[a][b][c] = 0;
                                    F[a][b][c] = 0.f;
                                    if (D::MODE == 3) {
                                        const float dm = dms[bf][32 * wm + 16 * a + g + 8 * (c >> 1)][q];
                                        const float sm = __fmul_rn(dm, xss[st][32 * wn + 8 * b + 2 * t + (c & 1)][q]);
                                        A[a][b][c] = __fsub_rn(A[a][b][c], __fmul_rn((float)N[a][b][c], sm));
                                        N[a][b][c] = 0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };
    for (int s = 0; s < S; s += 2) {
        slice(s);
        if (s + 1 < S) {
            if (XG_PD == 2) {
                /* slice s + 1 from raw1; then raw1 takes slice s + 3 */
                XG_DECODE_FROM(s + 1, raw1);
                if (s + 3 < S) XG_FETCH_TO(s + 3, raw1);
            } else {
                XG_DECODE_FROM(s + 1, raw);
                if (s + 2 < S) XG_FETCH_TO(s + 2, raw);
            }
            slice(s + 1);
            if (s + 2 < S) {
                XG_DECODE_FROM(s + 2, raw);
                if (s + 2 + XG_PD < S) XG_FETCH_TO(s + 2 + XG_PD, raw);
            }
        }
    }
#undef XG_FETCH_TO
#undef XG_ISSUE
#undef XG_FETCH
#undef XG_DECODE
#undef XG_DECODE_FROM
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 4; b++) {
            if (b >= nv) continue;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const int pr = 32 * wn + 8 * b + 2 * t + (c & 1), r = rw0 + 32 * wm + 16 * a + g + 8 * (c >> 1);
                if (pr >= np) continue;
                const int n = p0 + pr;
                if (in_pair) out[((size_t)ptok[n] * nsel + pslot[n]) * ldo + r] = A[a][b][c];
                else out[(size_t)n * ldo + r] = A[a][b][c];
            }
        }
#endif
}
#ifndef XG_XTMINB
#define XG_XTMINB 2
#endif
#define XG_KERNEL(name, TY)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256, XG_XTMINB)                                                   \
    name(int cols, int ab, const uint8_t* const* mats, int part, int ubase, const int4* tiles, const int* ptok,    \
         const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* xs, float* out, int ldo) {        \
        xtile_body<TY>(cols, ab, mats, part, ubase, tiles, ptok, pslot, nsel, in_pair, xq, xs, out, ldo);          \
    }
XG_KERNEL(k_xtile_iq2s, T_IQ2_S)
XG_KERNEL(k_xtile_iq3xxs, T_IQ3_XXS)
XG_KERNEL(k_xtile_iq3s, T_IQ3_S)
XG_KERNEL(k_xtile_iq4xs, T_IQ4_XS)
XG_KERNEL(k_xtile_iq4nl, T_IQ4_NL)
XG_KERNEL(k_xtile_q20, T_Q2_0)
XG_KERNEL(k_xtile_q4k, T_Q4_K)
XG_KERNEL(k_xtile_q5k, T_Q5_K)
XG_KERNEL(k_xtile_q6k, T_Q6_K)
extern "C" __global__ void __launch_bounds__(256, XG_XTMINB)
k_xtile_q4k_a32(int cols, int ab, const uint8_t* const* mats, int part, int ubase, const int4* tiles,
               const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* xs,
               float* out, int ldo) {
    xtile_body<T_Q4_K, XG_BM, XG_BN, 32>(cols, ab, mats, part, ubase, tiles, ptok, pslot, nsel, in_pair,
                                        xq, xs, out, ldo);
}
extern "C" __global__ void __launch_bounds__(256, XG_XTMINB)
k_xtile_q4k_a64(int cols, int ab, const uint8_t* const* mats, int part, int ubase, const int4* tiles,
               const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* xs,
               float* out, int ldo) {
    xtile_body<T_Q4_K, XG_BM, XG_BN, 64>(cols, ab, mats, part, ubase, tiles, ptok, pslot, nsel, in_pair,
                                        xq, xs, out, ldo);
}
extern "C" __global__ void __launch_bounds__(256, XG_XTMINB)
k_xtile_q4k_a64_strip(int cols, int ab, const uint8_t* const* mats, int part, int ubase, const int4* tiles,
                    const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* xs,
                    float* out, int ldo) {
    xtile_body<T_Q4_K_STRIP, XG_BM, XG_BN, 64>(cols, ab, mats, part, ubase, tiles, ptok, pslot, nsel, in_pair,
                                              xq, xs, out, ldo);
}
/* 64 x 128 tiles (each weight slice decoded once per 128 tokens): the dense prompt GEMM (P3) */
#define XGD_KERNEL(name, TY)                                                                                           extern "C" __global__ void __launch_bounds__(256, 2)                                                               name(int cols, int ab, const uint8_t* const* mats, int part, int ubase, const int4* tiles, const int* ptok,             const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* xs, float* out, int ldo) {                xtile_body<TY, 64, 128>(cols, ab, mats, part, ubase, tiles, ptok, pslot, nsel, in_pair, xq, xs, out, ldo);     }
XGD_KERNEL(k_xtile_q4k_d, T_Q4_K)
XGD_KERNEL(k_xtile_q6k_d, T_Q6_K)
XGD_KERNEL(k_xtile_q5k_d, T_Q5_K)
extern "C" __global__ void __launch_bounds__(256, 2)
k_xtile_q4k_d_a64(int cols, int ab, const uint8_t* const* mats, int part, int ubase, const int4* tiles,
                 const int* ptok, const int* pslot, int nsel, int in_pair, const int8_t* xq, const float* xs,
                 float* out, int ldo) {
    xtile_body<T_Q4_K, 64, 128, 64>(cols, ab, mats, part, ubase, tiles, ptok, pslot, nsel, in_pair, xq, xs, out, ldo);
}
XG_KERNEL(k_xtile_ink_nvfp4, T_INK_NVFP4)
XG_KERNEL(k_xtile_ink_q8, T_INK_Q8)
XG_KERNEL(k_xtile_ink_nvfp4i, T_INK_NVFP4I)
extern "C" __global__ void __launch_bounds__(256, 2)
k_xtile_ink_nvfp4i_compact(int cols, int ab, const uint8_t* const* mats, int part, int ubase, const int4* tiles,
                           const int* ptok, const int* pslot, int nsel, int in_pair,
                           const int8_t* xq, const float* xs, float* out, int ldo) {
    xtile_body<T_INK_NVFP4I, XG_BM, XG_BN, 0, true>(cols, ab, mats, part, ubase, tiles, ptok, pslot, nsel, in_pair,
                                                   xq, xs, out, ldo);
}
XG_KERNEL(k_xtile_ink_nvfp4i64, T_INK_NVFP4I64)
#define QSA_NINF __int_as_float(0xff800000)
/* ---------------------------------------------------------------- decode attention (QSA) for T tokens (KINDI_QXG_QSAK)
   One-token steps and verify windows run the same four kernels (T = 1 or the window), so token t of a window has the
   bits of the t-th one-token step. A token's work does not depend on the other tokens: the caches at earlier
   positions are written first (k_qsa_prep), a block key is used only once its block is complete (and then every
   token computes it from the same rows), and the selection and attention of token t read only positions <= pos[t].
   k_qsa_prep: grid (T, nh + nkv + nih + 1), hd threads: the q heads normed and RoPE'd (qo), the k heads normed and
     RoPE'd into the cache at pos (with v), the indexer's query heads normed and RoPE'd (qi), the indexer key row.
   k_qsa_bkey: grid T: the key of the block holding pos (mean of its ra rows, normed, RoPE'd at its first position).
   k_qsa_sel: grid T: the block scores sum_h relu(qi_h . bk_b) / sqrt(di) over the visible blocks, the best nk of
     them (ties: the lower block), in block order, then the tail; positions and whether each is real.
   k_qsa_attn: grid (T, nkv): the rep query heads of a KV head over the selected positions (16 at a time, softmax
     kept running), times sigmoid(gate). */
static __device__ __forceinline__ float qsa_bsum(float v, float* sh) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < nw; i++) s += sh[i];
    return s;
}
/* x[d] normed (x * rsqrt(mean x^2 + eps) * w) and RoPE'd at position p on its first 2 * half values, n = blockDim */
static __device__ __forceinline__ float qsa_norm_rope(float x, const float* w, float eps, long long p,
                                                      const double* inv, int half, float* sx, float* sh) {
    const int d = threadIdx.x, n = blockDim.x;
    const float r = rsqrtf(qsa_bsum(x * x, sh) / (float)n + eps);
    const float y = x * r * w[d];
    sx[d] = y;
    __syncthreads();
    float o = y;
    if (d < 2 * half) {
        const int i = d < half ? d : d - half;
        const float a = (float)((double)p * inv[i]);
        const float c = cosf(a), s = sinf(a);
        o = d < half ? sx[d] * c - sx[d + half] * s : sx[d] * c + sx[d - half] * s;
    }
    __syncthreads();
    return o;
}
/* the attention caches as fp32 or fp16 (uint16_t: KINDI_QXG_KV16, the long contexts of qwen35moe and, in the fast
   mode, Qwen4-35B-A3B): loads give the float the fp32 kernel would read from a cache holding the fp16-rounded value,
   so an fp16 kernel computes the same bits as its fp32 twin over caches holding fp16-rounded values; stores round to
   nearest even */
static __device__ __forceinline__ float kvld(const float* p) { return *p; }
static __device__ __forceinline__ float kvld(const uint16_t* p) { return h2f(*p); }
static __device__ __forceinline__ float kvldg(const float* p) { return __ldg(p); }
static __device__ __forceinline__ float kvldg(const uint16_t* p) { return h2f(__ldg(p)); }
static __device__ __forceinline__ void kvst(float* p, float v) { *p = v; }
static __device__ __forceinline__ void kvst(uint16_t* p, float v) {
#if QX_HIP
    *p = __builtin_bit_cast(unsigned short, (_Float16)v);
#else
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    *p = h;
#endif
}
/* four adjacent cache values into shared memory (s 16-byte aligned) */
static __device__ __forceinline__ void kvld4(float* s, const float* g) {
#if __CUDA_ARCH__ >= 800
    xg_cp16(xg_sa(s), g, 16);
#else
    *reinterpret_cast<float4*>(s) = *reinterpret_cast<const float4*>(g);
#endif
}
static __device__ __forceinline__ void kvld4(float* s, const uint16_t* g) {
    const uint2 u = *reinterpret_cast<const uint2*>(g);
    float4 f;
    f.x = h2f((unsigned short)(u.x & 0xffffu)); f.y = h2f((unsigned short)(u.x >> 16));
    f.z = h2f((unsigned short)(u.y & 0xffffu)); f.w = h2f((unsigned short)(u.y >> 16));
    *reinterpret_cast<float4*>(s) = f;
}
template <typename CT>
static __device__ __forceinline__ void qsa_prep_body(const long long* pos, const float* qg, const float* kx,
    const float* vx, const float* ik, const float* iq, const float* qn, const float* kn, const float* iqn,
    const double* inv, int half, float eps, int nh, int nkv, int nih, int di, float* qo, CT* kc, CT* vc, CT* rk,
    float* qi) {
    __shared__ float sx[256], sh[32];
    const int t = blockIdx.x, y = blockIdx.y, d = threadIdx.x, hd = blockDim.x;
    const long long p = pos[t];
    if (y < nh) {
        const float v = qsa_norm_rope(qg[((size_t)t * nh + y) * 2 * hd + d], qn, eps, p, inv, half, sx, sh);
        qo[((size_t)t * nh + y) * hd + d] = v;
    } else if (y < nh + nkv) {
        const int g = y - nh;
        const float v = qsa_norm_rope(kx[((size_t)t * nkv + g) * hd + d], kn, eps, p, inv, half, sx, sh);
        kvst(kc + ((size_t)p * nkv + g) * hd + d, v);
        kvst(vc + ((size_t)p * nkv + g) * hd + d, vx[((size_t)t * nkv + g) * hd + d]);
    } else if (y < nh + nkv + nih) {
        const int h = y - nh - nkv;
        float x = d < di ? iq[((size_t)t * nih + h) * di + d] : 0.f;
        /* di < blockDim: the norm over di values only (the extra threads hold zeros) */
        const float r = rsqrtf(qsa_bsum(x * x, sh) / (float)di + eps);
        const float yv = d < di ? x * r * iqn[d] : 0.f;
        sx[d] = yv;
        __syncthreads();
        float o = yv;
        if (d < 2 * half) {
            const int i = d < half ? d : d - half;
            const float a = (float)((double)p * inv[i]);
            const float c = cosf(a), s = sinf(a);
            o = d < half ? sx[d] * c - sx[d + half] * s : sx[d] * c + sx[d - half] * s;
        }
        if (d < di) qi[((size_t)t * nih + h) * di + d] = o;
    } else if (d < di) {
        kvst(rk + (size_t)p * di + d, ik[(size_t)t * di + d]);
    }
}
#define QSA_PREP_ARGS const long long* pos, const float* qg, const float* kx, const float* vx, const float* ik, \
    const float* iq, const float* qn, const float* kn, const float* iqn, const double* inv, int half, float eps,   \
    int nh, int nkv, int nih, int di, float* qo
extern "C" __global__ void k_qsa_prep(QSA_PREP_ARGS, float* kc, float* vc, float* rk, float* qi) {
    qsa_prep_body<float>(pos, qg, kx, vx, ik, iq, qn, kn, iqn, inv, half, eps, nh, nkv, nih, di, qo, kc, vc, rk, qi);
}
extern "C" __global__ void k_qsa_prep_h(QSA_PREP_ARGS, uint16_t* kc, uint16_t* vc, uint16_t* rk, float* qi) {
    qsa_prep_body<uint16_t>(pos, qg, kx, vx, ik, iq, qn, kn, iqn, inv, half, eps, nh, nkv, nih, di, qo, kc, vc, rk,
                            qi);
}
template <typename CT>
static __device__ __forceinline__ void qsa_bkey_body(const long long* pos, const CT* rk, const float* kn,
                                                     const double* inv, int half, float eps, int ra, float* bk) {
    __shared__ float sx[256], sh[32];
    const int t = blockIdx.x, d = threadIdx.x, di = blockDim.x;
    const long long b = pos[t] / ra;
    float s = 0.f;
    for (int r = 0; r < ra; r++) s += kvld(rk + (size_t)(b * ra + r) * di + d);
    const float v = qsa_norm_rope(s / (float)ra, kn, eps, b * ra, inv, half, sx, sh);
    bk[(size_t)b * di + d] = v;
}
extern "C" __global__ void k_qsa_bkey(const long long* pos, const float* rk, const float* kn, const double* inv,
                                      int half, float eps, int ra, float* bk) {
    qsa_bkey_body<float>(pos, rk, kn, inv, half, eps, ra, bk);
}
/* (KINDI_QXG_KV16: the raw indexer keys in fp16 too) */
extern "C" __global__ void k_qsa_bkey_h(const long long* pos, const uint16_t* rk, const float* kn, const double* inv,
                                        int half, float eps, int ra, float* bk) {
    qsa_bkey_body<uint16_t>(pos, rk, kn, inv, half, eps, ra, bk);
}
/* the order key of a float: larger float -> larger unsigned (-inf lowest) */
static __device__ __forceinline__ unsigned qsa_key(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* Parallel score tiles for QSA selection. Each lane keeps the original
   dimension order for its dot products; shared rows coalesce the key loads. */
extern "C" __global__ void k_qsa_scores(const long long* pos, const float* qi, const float* bk, int nb, int nih, int di,
                                        int ra, int nk, float* sc) {
    constexpr int tile = 32, max_di = 128;
    __shared__ float keys[tile][max_di + 1], queries[4 * max_di];
    const int t = blockIdx.y, tid = threadIdx.x, b0 = blockIdx.x * tile;
    const int nvis = (int)((pos[t] + 1) / ra);
    if (nvis <= (nk < nb ? nk : nb)) return;
    float* scores = sc + (size_t)t * nb;
    if (b0 >= nvis) {
        if (tid < tile && b0 + tid < nb) scores[b0 + tid] = QSA_NINF;
        return;
    }
    for (int i = tid; i < nih * di; i += blockDim.x) queries[i] = qi[(size_t)t * nih * di + i];
    for (int i = tid; i < tile * di; i += blockDim.x) {
        const int row = i / di, col = i % di;
        if (b0 + row < nvis && b0 + row < nb) keys[row][col] = bk[(size_t)(b0 + row) * di + col];
    }
    __syncthreads();
    if (tid >= tile || b0 + tid >= nb) return;
    float score = QSA_NINF;
    if (b0 + tid < nvis) {
        float acc = 0.f;
        for (int h = 0; h < nih; h++) {
            float dt = 0.f;
            for (int k = 0; k < di; k++) dt += queries[h * di + k] * keys[tid][k];
            acc += fmaxf(dt, 0.f);
        }
        score = acc * (1.f / sqrtf((float)di));
    }
    scores[b0 + tid] = score;
}

static __device__ __forceinline__ int qsa_rank(int value, int* scratch, int& total, bool tiled) {
    const int tid = threadIdx.x;
#if !QX_HIP
    if (tiled) {
        const int lane = tid & 31, warp = tid >> 5;
        const unsigned vote = __ballot_sync(0xffffffffu, value != 0);
        if (lane == 0) scratch[warp] = __popc(vote);
        __syncthreads();
        if (warp == 0) {
            int sum = scratch[lane];
            for (int delta = 1; delta < 32; delta *= 2) {
                const int prior = __shfl_up_sync(0xffffffffu, sum, delta);
                if (lane >= delta) sum += prior;
            }
            scratch[lane] = sum;
        }
        __syncthreads();
        total = scratch[31];
        const int rank = (warp == 0 ? 0 : scratch[warp - 1]) + __popc(vote & ((1u << lane) - 1u));
        __syncthreads();
        return rank;
    }
#endif
    scratch[tid] = value;
    __syncthreads();
    for (int offset = 1; offset < blockDim.x; offset *= 2) {
        const int prior = tid >= offset ? scratch[tid - offset] : 0;
        __syncthreads();
        scratch[tid] += prior;
        __syncthreads();
    }
    const int rank = scratch[tid] - value;
    total = scratch[blockDim.x - 1];
    __syncthreads();
    return rank;
}

extern "C" __global__ void k_qsa_sel(const long long* pos, const float* qi, const float* bk, int nb, int nih, int di,
                                     int ra, int nk, long long lmax, float* sc, int* sel, unsigned char* ok,
                                     int prescored) {
    __shared__ float sq[4 * 128];
    __shared__ unsigned hist[256];
    __shared__ unsigned sh_pref, sh_want;
    __shared__ int scan[1024];
    const int t = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const long long p = pos[t];
    const int nvis = (int)((p + 1) / ra);
    if (nvis <= (nk < nb ? nk : nb)) {
        /* every visible block is among the best K (the others score -inf and tie: the lowest indices are taken), so
           the selection is blocks 0 .. K - 1 in block order, real below nvis: what the scores, the radix select and
           the scans below give, without them (a context of up to K blocks; q4perf). sc is not written here: the
           callers' scores are scratch. */
        const int K = nk < nb ? nk : nb;
        int* so = sel + (size_t)t * (K * ra + ra - 1);
        unsigned char* oo = ok + (size_t)t * (K * ra + ra - 1);
        for (int i = tid; i < K * ra; i += nt) {
            so[i] = (int)((long long)i < lmax - 1 ? (long long)i : lmax - 1);
            oo[i] = (unsigned char)(i / ra < nvis);
        }
        if (tid < ra - 1) {
            const long long q = (long long)nvis * ra + tid;
            so[K * ra + tid] = (int)(q < lmax - 1 ? q : lmax - 1);
            oo[K * ra + tid] = (unsigned char)(q <= p);
        }
        return;
    }
    float* s = sc + (size_t)t * nb;
    if (!prescored) {
        for (int i = tid; i < nih * di; i += nt) sq[i] = qi[(size_t)t * nih * di + i];
        __syncthreads();
        const float isq = 1.f / sqrtf((float)di);
        for (int b = tid; b < nb; b += nt) {
            float v = QSA_NINF;
            if (b < nvis) {
                float acc = 0.f;
                for (int h = 0; h < nih; h++) {
                    float dt = 0.f;
                    for (int k = 0; k < di; k++) dt += sq[h * di + k] * bk[(size_t)b * di + k];
                    acc += fmaxf(dt, 0.f);
                }
                v = acc * isq;
            }
            s[b] = v;
        }
        __syncthreads();
    }
    const int K = nk < nb ? nk : nb;
    int* so = sel + (size_t)t * (K * ra + ra - 1);
    unsigned char* oo = ok + (size_t)t * (K * ra + ra - 1);
    /* the K-th largest key among the nb scores (radix select, 8 bits a pass); then every b with a larger key, and the
       lowest-index b's with an equal key up to K, in block order */
    unsigned pref = 0, want = K;
    for (int sft = 24; sft >= 0; sft -= 8) {
        for (int i = tid; i < 256; i += nt) hist[i] = 0;
        __syncthreads();
        const unsigned hm = sft == 24 ? 0u : (0xFFFFFFFFu << (sft + 8));
        for (int b = tid; b < nb; b += nt) {
            const unsigned k = qsa_key(s[b]);
            if ((k & hm) == (pref & hm)) atomicAdd(&hist[(k >> sft) & 255], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned c = 0;
            int dgt = 255;
            for (; dgt > 0; dgt--) { if (c + hist[dgt] >= want) break; c += hist[dgt]; }
            sh_pref = pref | ((unsigned)dgt << sft);
            sh_want = want - c;
        }
        __syncthreads();
        pref = sh_pref; want = sh_want;
        __syncthreads();
    }
    const unsigned thr = pref;            /* the K-th largest key; want: how many of its ties to take */
    /* block order: a scan over b of "taken" (key > thr, or key == thr and among the first want equals) */
    int base = 0, eqbase = 0;
    for (int b0 = 0; b0 < nb; b0 += nt) {
        const int b = b0 + tid;
        unsigned k = b < nb ? qsa_key(s[b]) : 0u;
        const bool eq = b < nb && k == thr;
        int tot_eq, tot;
        const int eqrank = eqbase + qsa_rank(eq, scan, tot_eq, prescored);  /* equals before this b */
        const int take = b < nb && (k > thr || (eq && eqrank < (int)want));
        const int rank = qsa_rank(take, scan, tot, prescored);
        if (take) {
            const int i = base + rank;
            const int real = s[b] > QSA_NINF;
            for (int r = 0; r < ra; r++) {
                long long q = (long long)b * ra + r;
                so[i * ra + r] = (int)(q < lmax - 1 ? q : lmax - 1);
                oo[i * ra + r] = (unsigned char)real;
            }
        }
        base += tot; eqbase += tot_eq;
    }
    if (tid < ra - 1) {
        const long long q = (long long)nvis * ra + tid;
        so[K * ra + tid] = (int)(q < lmax - 1 ? q : lmax - 1);
        oo[K * ra + tid] = (unsigned char)(q <= p);
    }
}
#define QSA_TILE 16
#define QSA_NS 16                                  /* position splits of a (token, KV head): partial softmaxes */
/* grid (T, nkv, QSA_NS): split z takes positions [z S / NS, (z + 1) S / NS); per tile of 16: the rep x 16 scores
   (a warp each), the new running max and the exponentials once (shared), then each thread (one value dimension)
   updates the rep accumulators. Writes its partial (max, sum, acc) per head to part. */
template <int Repeats, typename CT>
static __device__ __forceinline__ void qsa_attn_body(const int* sel, const unsigned char* ok, int S, const float* qo,
    const CT* kc, const CT* vc, int nkv, int repeat, float* part, const long long* pos, int ra, int K) {
    constexpr int heads = Repeats ? Repeats : 12;
    const int rep = Repeats ? Repeats : repeat;
    __shared__ __align__(16) float Ks[QSA_TILE][256], Vs[QSA_TILE][256];
    __shared__ float Qs[heads][256], sc[heads][QSA_TILE], mf[heads][2];
    __shared__ int ps[QSA_TILE];
    __shared__ unsigned char po[QSA_TILE];
    const int t = blockIdx.x, g = blockIdx.y, z = blockIdx.z, d = threadIdx.x, hd = blockDim.x;
    const int lane = d & 31, warp = d >> 5, nw = hd >> 5, nh = nkv * rep;
#pragma unroll
    for (int r = 0; r < rep; r++) Qs[r][d] = qo[((size_t)t * nh + g * rep + r) * hd + d];
    if (d < rep) { mf[d][0] = QSA_NINF; mf[d][1] = 0.f; }      /* running max, running sum */
    float acc[heads] = {};
    const float isq = 1.f / sqrtf((float)hd);
    const int* st = sel + (size_t)t * S;
    const unsigned char* ot = ok + (size_t)t * S;
    /* the splits share the selection's real part: below K visible blocks (k_qsa_sel's short-context case) the
       selection is the visible blocks' positions, then padding, then the tail; the splits take the visible
       positions and the tail (A of the S), not S / NS of the S each (most splits were all padding, the rest held
       the whole context: 1.3 ms of a 12.8 ms Qwen4-35B-A3B step at a 250-token context; q4perf). From K visible
       blocks on, A = S: the splits of before. */
    const int nvis = (int)((pos[t] + 1) / ra);
    const int npre = (nvis < K ? nvis : K) * ra, A = npre + (S - K * ra);
    const int s0 = (int)((long long)z * A / QSA_NS), s1 = (int)((long long)(z + 1) * A / QSA_NS);
    for (int j0 = s0; j0 < s1; j0 += QSA_TILE) {
        const int nj = s1 - j0 < QSA_TILE ? s1 - j0 : QSA_TILE;
        __syncthreads();
        if (d < nj) {
            const int a = j0 + d, i = a < npre ? a : K * ra + (a - npre);
            ps[d] = st[i]; po[d] = ot[i];
        }
        /* a tile with no real position changes nothing (scores -inf: the max stays, the factor is exp(0) = 1, the
           exponentials 0, so sums and accumulators keep their bits): skipped. Short contexts select mostly padding
           (the blocks past the context, then the tail), so most tiles of the 16 splits are skipped. */
        if (!__syncthreads_or(d < nj && po[d])) continue;
        if (Repeats) {
            // Each lane copies four adjacent floats, preserving the on-card KV representation.
            for (int i = d; i < nj * 64; i += 256) {
                const int j = i >> 6, c = (i & 63) * 4;
                const size_t kv = ((size_t)ps[j] * nkv + g) * 256 + c;
                kvld4(&Ks[j][c], kc + kv);
                kvld4(&Vs[j][c], vc + kv);
            }
#if __CUDA_ARCH__ >= 800
            xg_commit();
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        } else {
            for (int j = 0; j < nj; j++) {
                Ks[j][d] = kvld(kc + ((size_t)ps[j] * nkv + g) * hd + d);
                Vs[j][d] = kvld(vc + ((size_t)ps[j] * nkv + g) * hd + d);
            }
        }
        __syncthreads();
        for (int i = warp; i < rep * nj; i += nw) {
            const int r = Repeats && nj == QSA_TILE ? i / QSA_TILE : i / nj;
            const int j = i - r * nj;
            float v = 0.f;
            for (int k = lane; k < hd; k += 32) v += Qs[r][k] * Ks[j][k];
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) sc[r][j] = po[j] ? v * isq : QSA_NINF;
        }
        __syncthreads();
        __shared__ float fac[heads], ex[heads][QSA_TILE];
        if (d < rep) {                                /* head d: new max, the old sum's factor, the new sum */
            float mx = mf[d][0];
            for (int j = 0; j < nj; j++) mx = fmaxf(mx, sc[d][j]);
            float f = 1.f, ls = mf[d][1];
            if (mx != QSA_NINF) {
                f = expf(mf[d][0] - mx);
                ls *= f;
                for (int j = 0; j < nj; j++) { const float e = expf(sc[d][j] - mx); ex[d][j] = e; ls += e; }
                mf[d][0] = mx;
            } else {
                for (int j = 0; j < nj; j++) ex[d][j] = 0.f;
            }
            mf[d][1] = ls; fac[d] = f;
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < rep; r++) {
            float a = acc[r] * fac[r];
            for (int j = 0; j < nj; j++) a += ex[r][j] * Vs[j][d];
            acc[r] = a;
        }
    }
    __syncthreads();
    /* part [T][nh][NS][hd + 2] */
#pragma unroll
    for (int r = 0; r < rep; r++) {
        float* pp = part + ((((size_t)t * nh + g * rep + r) * QSA_NS) + z) * (hd + 2);
        pp[d] = acc[r];
        if (d == 0) { pp[hd] = mf[r][0]; pp[hd + 1] = mf[r][1]; }
    }
}

extern "C" __global__ void k_qsa_attn(const int* sel, const unsigned char* ok, int S, const float* qo,
                                      const float* kc, const float* vc, int nkv, int rep, float* part,
                                      const long long* pos, int ra, int K) {
    qsa_attn_body<0, float>(sel, ok, S, qo, kc, vc, nkv, rep, part, pos, ra, K);
}
extern "C" __global__ void k_qsa_attn_h(const int* sel, const unsigned char* ok, int S, const float* qo,
                                        const uint16_t* kc, const uint16_t* vc, int nkv, int rep, float* part,
                                        const long long* pos, int ra, int K) {
    qsa_attn_body<0, uint16_t>(sel, ok, S, qo, kc, vc, nkv, rep, part, pos, ra, K);
}

extern "C" __global__ void k_qsa_attn8(const int* sel, const unsigned char* ok, int S, const float* qo,
                                       const float* kc, const float* vc, int nkv, int rep, float* part,
                                       const long long* pos, int ra, int K) {
    qsa_attn_body<8, float>(sel, ok, S, qo, kc, vc, nkv, rep, part, pos, ra, K);
}
extern "C" __global__ void k_qsa_attn8_h(const int* sel, const unsigned char* ok, int S, const float* qo,
                                         const uint16_t* kc, const uint16_t* vc, int nkv, int rep, float* part,
                                         const long long* pos, int ra, int K) {
    qsa_attn_body<8, uint16_t>(sel, ok, S, qo, kc, vc, nkv, rep, part, pos, ra, K);
}
/* k_qsa_attn8p2 / 4 / 8: k_qsa_attn8's partials in phases, HB (2, 4, 8) of the 8 query heads a block, grid
   (T, nkv, QSA_NS * 8 / HB). Each split's scores first (a warp a position, the key row from global memory; each
   score the same lane sums and tree as k_qsa_attn8's), then each head's running maxima and factors per tile of
   QSA_TILE, the exponentials, the sums in position order, and last the accumulators tile by tile in position order
   (the values from global memory). Every value is the same expression on the same operands in the same order as
   in k_qsa_attn8, tiles without a real position skipped as there: the same bits. The phases have no per-tile
   barriers, so the loads of many positions are in flight at once (k_qsa_attn8 waits on each tile). */
#define QSA_MJ 192                                  /* positions a split (host: S <= QSA_NS * QSA_MJ) */
template <int HB, typename CT>
static __device__ __forceinline__ void qsa_attn8p(const int* sel, const unsigned char* ok, int S, const float* qo,
                                                  const CT* kc, const CT* vc, int nkv, float* part,
                                                  const long long* pos, int ra, int K) {
    constexpr int R = 8, MT = QSA_MJ / QSA_TILE;
    __shared__ float Qs[HB][256], sc[HB][QSA_MJ], fac[HB][MT], mxt[HB][MT], mfin[HB][2];
    __shared__ int ps[QSA_MJ];
    __shared__ unsigned char po[QSA_MJ], live[MT];
    const int t = blockIdx.x, g = blockIdx.y, z = blockIdx.z % QSA_NS, h0 = (int)(blockIdx.z / QSA_NS) * HB;
    const int d = threadIdx.x, lane = d & 31, warp = d >> 5, nh = nkv * R;
#pragma unroll
    for (int r = 0; r < HB; r++) Qs[r][d] = qo[((size_t)t * nh + g * R + h0 + r) * 256 + d];
    const float isq = 1.f / sqrtf((float)blockDim.x);
    const int* st = sel + (size_t)t * S;
    const unsigned char* ot = ok + (size_t)t * S;
    const int nvis = (int)((pos[t] + 1) / ra);
    const int npre = (nvis < K ? nvis : K) * ra, A = npre + (S - K * ra);
    const int s0 = (int)((long long)z * A / QSA_NS), s1 = (int)((long long)(z + 1) * A / QSA_NS);
    const int n = s1 - s0, ntile = (n + QSA_TILE - 1) / QSA_TILE;
    for (int j = d; j < n; j += 256) {
        const int a = s0 + j, i = a < npre ? a : K * ra + (a - npre);
        ps[j] = st[i]; po[j] = ot[i];
    }
    __syncthreads();
    if (d < ntile) {
        unsigned char any = 0;
        for (int j = d * QSA_TILE; j < n && j < (d + 1) * QSA_TILE; j++) any |= po[j];
        live[d] = any;
    }
    __syncthreads();
    /* scores */
    for (int j = warp; j < n; j += 8) {
        if (!live[j / QSA_TILE]) continue;
        const CT* kr = kc + ((size_t)ps[j] * nkv + g) * 256;
        float kv[8];
#pragma unroll
        for (int m = 0; m < 8; m++) kv[m] = kvldg(kr + lane + 32 * m);
#pragma unroll
        for (int r = 0; r < HB; r++) {
            float v = 0.f;
#pragma unroll
            for (int m = 0; m < 8; m++) v += Qs[r][lane + 32 * m] * kv[m];
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) sc[r][j] = po[j] ? v * isq : QSA_NINF;
        }
    }
    __syncthreads();
    /* running maxima and factors (thread r: head r) */
    if (d < HB) {
        float m0 = QSA_NINF;
        for (int u = 0; u < ntile; u++) {
            if (!live[u]) continue;
            const int j1 = (u + 1) * QSA_TILE < n ? (u + 1) * QSA_TILE : n;
            float mx = m0;
            for (int j = u * QSA_TILE; j < j1; j++) mx = fmaxf(mx, sc[d][j]);
            mxt[d][u] = mx;
            if (mx != QSA_NINF) { fac[d][u] = expf(m0 - mx); m0 = mx; } else fac[d][u] = 1.f;
        }
        mfin[d][0] = m0;
    }
    __syncthreads();
    /* exponentials, in place */
    for (int i = d; i < HB * n; i += 256) {
        const int r = i / n, j = i - r * n, u = j / QSA_TILE;
        if (!live[u]) continue;
        const float mx = mxt[r][u];
        sc[r][j] = mx != QSA_NINF ? expf(sc[r][j] - mx) : 0.f;
    }
    __syncthreads();
    /* sums in position order */
    if (d < HB) {
        float ls = 0.f;
        for (int u = 0; u < ntile; u++) {
            if (!live[u] || mxt[d][u] == QSA_NINF) continue;
            const int j1 = (u + 1) * QSA_TILE < n ? (u + 1) * QSA_TILE : n;
            ls *= fac[d][u];
            for (int j = u * QSA_TILE; j < j1; j++) ls += sc[d][j];
        }
        mfin[d][1] = ls;
    }
    /* accumulators: value dimension d, tile by tile */
    float acc[HB];
#pragma unroll
    for (int r = 0; r < HB; r++) acc[r] = 0.f;
    for (int u = 0; u < ntile; u++) {
        if (!live[u]) continue;
        const int j0 = u * QSA_TILE, nj = n - j0 < QSA_TILE ? n - j0 : QSA_TILE;
        float a[HB];
#pragma unroll
        for (int r = 0; r < HB; r++) a[r] = acc[r] * fac[r][u];
        if (nj == QSA_TILE) {
            float v[QSA_TILE];
#pragma unroll
            for (int j = 0; j < QSA_TILE; j++) v[j] = kvldg(vc + ((size_t)ps[j0 + j] * nkv + g) * 256 + d);
#pragma unroll
            for (int r = 0; r < HB; r++)
#pragma unroll
                for (int j = 0; j < QSA_TILE; j++) a[r] += sc[r][j0 + j] * v[j];
        } else {
            for (int j = 0; j < nj; j++) {
                const float v = kvldg(vc + ((size_t)ps[j0 + j] * nkv + g) * 256 + d);
#pragma unroll
                for (int r = 0; r < HB; r++) a[r] += sc[r][j0 + j] * v;
            }
        }
#pragma unroll
        for (int r = 0; r < HB; r++) acc[r] = a[r];
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < HB; r++) {
        float* pp = part + ((((size_t)t * nh + g * R + h0 + r) * QSA_NS) + z) * 258;
        pp[d] = acc[r];
        if (d == 0) { pp[256] = mfin[r][0]; pp[257] = mfin[r][1]; }
    }
}
#define QSA8P(HB_) extern "C" __global__ void __launch_bounds__(256) k_qsa_attn8p##HB_(                              \
        const int* sel, const unsigned char* ok, int S, const float* qo, const float* kc, const float* vc, int nkv,  \
        int rep, float* part, const long long* pos, int ra, int K) {                                                  \
    qsa_attn8p<HB_, float>(sel, ok, S, qo, kc, vc, nkv, part, pos, ra, K);                                           \
}                                                                                                                     \
extern "C" __global__ void __launch_bounds__(256) k_qsa_attn8p##HB_##_h(                                             \
        const int* sel, const unsigned char* ok, int S, const float* qo, const uint16_t* kc, const uint16_t* vc,     \
        int nkv, int rep, float* part, const long long* pos, int ra, int K) {                                         \
    qsa_attn8p<HB_, uint16_t>(sel, ok, S, qo, kc, vc, nkv, part, pos, ra, K);                                        \
}
QSA8P(2)
QSA8P(4)
QSA8P(8)
/* KINDI_QXG_KV_HOST: rows idx[j] of the host-resident K and V caches (row16 16-byte units a row: nkv x hd values) to
   rows j of card buffers, one block a row, so the attention reads the selected positions from the card. A selection
   is blocks of 4 consecutive positions: contiguous PCIe reads of 4 rows, against 512-byte reads scattered over the
   splits when the attention reads host memory itself (K1200, 128K, fp16, T = 1: 2.7 against 0.48 ms a layer) */
extern "C" __global__ void k_row_gather2(const int* idx, const uint4* ksrc, const uint4* vsrc, uint4* kdst,
                                         uint4* vdst, int row16) {
    const size_t j = blockIdx.x, s = (size_t)idx[j];
    for (int i = threadIdx.x; i < row16; i += blockDim.x) {
        kdst[j * row16 + i] = ksrc[s * row16 + i];
        vdst[j * row16 + i] = vsrc[s * row16 + i];
    }
}
/* grid (T, nh): the NS partials of a head in split order, then times sigmoid(gate) */
extern "C" __global__ void k_qsa_comb(const float* part, const float* qg, int nh, float* out) {
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, hd = blockDim.x;
    const float* pp = part + ((size_t)t * nh + h) * QSA_NS * (hd + 2);
    float M = QSA_NINF;
    for (int z = 0; z < QSA_NS; z++) M = fmaxf(M, pp[z * (hd + 2) + hd]);
    float L = 0.f, O = 0.f;
    for (int z = 0; z < QSA_NS; z++) {
        const float mz = pp[z * (hd + 2) + hd];
        if (mz == QSA_NINF) continue;
        const float f = expf(mz - M);
        L += pp[z * (hd + 2) + hd + 1] * f;
        O += pp[z * (hd + 2) + d] * f;
    }
    const float gt = qg[((size_t)t * nh + h) * 2 * hd + hd + d];
    out[((size_t)t * nh + h) * hd + d] = (O / L) * (1.f / (1.f + expf(-gt)));
}

/* dense decode attention of one token (qwen35moe: no block selection): the positions 0 .. pos[0] of the caches, in
   QSA_NS splits of a (KV head), each split an online softmax over tiles of QSA_TILE positions, written as k_qsa_attn's
   partials (k_qsa_comb then joins them and applies the output gate). The position comes from the card, so the CUDA
   graph of a decode step reads only the filled part of the cache. grid (1, nkv, QSA_NS), block hd (256) threads. */
/* the caches as fp32 (k_attn_dense) or fp16 (k_attn_dense_h: KINDI_QXG_KV16, the qwen35moe decoder's long contexts);
   the same steps on the loaded floats */
template <typename CT>
static __device__ __forceinline__ void attn_dense_body(const long long* pos, const float* qo, const CT* kc,
                                                       const CT* vc, int nkv, int rep, float* part) {
    __shared__ float Ks[QSA_TILE][256], Vs[QSA_TILE][256], Qs[12][256], sc[12][QSA_TILE], mf[12][2];
    __shared__ float fac[12], ex[12][QSA_TILE];
    const int g = blockIdx.y, z = blockIdx.z, d = threadIdx.x, hd = blockDim.x;
    const int lane = d & 31, warp = d >> 5, nw = hd >> 5, nh = nkv * rep;
    for (int r = 0; r < rep; r++) Qs[r][d] = qo[(size_t)(g * rep + r) * hd + d];
    if (d < rep) { mf[d][0] = QSA_NINF; mf[d][1] = 0.f; }
    float acc[12];
    for (int r = 0; r < 12; r++) acc[r] = 0.f;
    const float isq = 1.f / sqrtf((float)hd);
    const int P = (int)pos[0] + 1;
    const int s0 = (int)((long long)z * P / QSA_NS), s1 = (int)((long long)(z + 1) * P / QSA_NS);
    for (int j0 = s0; j0 < s1; j0 += QSA_TILE) {
        const int nj = s1 - j0 < QSA_TILE ? s1 - j0 : QSA_TILE;
        __syncthreads();
        for (int j = 0; j < nj; j++) {
            Ks[j][d] = kvld(kc + ((size_t)(j0 + j) * nkv + g) * hd + d);
            Vs[j][d] = kvld(vc + ((size_t)(j0 + j) * nkv + g) * hd + d);
        }
        __syncthreads();
        for (int i = warp; i < rep * nj; i += nw) {
            const int r = i / nj, j = i % nj;
            float v = 0.f;
            for (int k = lane; k < hd; k += 32) v += Qs[r][k] * Ks[j][k];
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) sc[r][j] = v * isq;
        }
        __syncthreads();
        if (d < rep) {
            float mx = mf[d][0];
            for (int j = 0; j < nj; j++) mx = fmaxf(mx, sc[d][j]);
            const float f = mf[d][0] == QSA_NINF ? 0.f : expf(mf[d][0] - mx);
            float ls = mf[d][1] * f;
            for (int j = 0; j < nj; j++) { const float e = expf(sc[d][j] - mx); ex[d][j] = e; ls += e; }
            mf[d][0] = mx; mf[d][1] = ls; fac[d] = f;
        }
        __syncthreads();
        for (int r = 0; r < rep; r++) {
            float a = acc[r] * fac[r];
            for (int j = 0; j < nj; j++) a += ex[r][j] * Vs[j][d];
            acc[r] = a;
        }
    }
    __syncthreads();
    for (int r = 0; r < rep; r++) {
        float* pp = part + (((size_t)(g * rep + r)) * QSA_NS + z) * (hd + 2);
        pp[d] = acc[r];
        if (d == 0) { pp[hd] = mf[r][0]; pp[hd + 1] = mf[r][1]; }
    }
}
extern "C" __global__ void k_attn_dense(const long long* pos, const float* qo, const float* kc, const float* vc,
                                        int nkv, int rep, float* part) {
    attn_dense_body<float>(pos, qo, kc, vc, nkv, rep, part);
}
extern "C" __global__ void k_attn_dense_h(const long long* pos, const float* qo, const uint16_t* kc,
                                          const uint16_t* vc, int nkv, int rep, float* part) {
    attn_dense_body<uint16_t>(pos, qo, kc, vc, nkv, rep, part);
}

/* two-card tensor parallel (kindi/qwen35moe_tp.py): card c's partial sum to its slot in mapped host memory, then the
   other card's partial from its slot (a pass-number flag after the data), out = hin + (p0 + p1) on both cards: the same
   additions in the same order, so both cards keep the same residual. One block. */
extern "C" __global__ void k_tp_xadd(const float* hin, const float* mine, float* out, int n, int c, const unsigned* seq,
                                     float* slot_mine, unsigned* flag_mine, const float* slot_other,
                                     const unsigned* flag_other) {
    const unsigned s = seq[0];
    volatile float* sm = slot_mine;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sm[i] = mine[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile unsigned*)flag_mine = s;
        while ((int)(*(volatile const unsigned*)flag_other - s) < 0) { }
    }
    __syncthreads();
    __threadfence_system();
    volatile const float* so = slot_other;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float o = so[i], v = mine[i];
        out[i] = __fadd_rn(hin[i], c ? __fadd_rn(o, v) : __fadd_rn(v, o));
    }
}

/* counts[ids[i]] += 1 for the n picks (the MTP head's routing counts, KINDI_MTP_USAGE_OUT) */
extern "C" __global__ void k_count(const int* ids, int n, int* counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(counts + ids[i], 1);
}

/* buf[i] = the card's global timer (ns): the per-layer timeline of a window (KINDI_QXG_TIMELINE) */
extern "C" __global__ void k_ts(unsigned long long* buf, int i) {
    unsigned long long t;
#if QX_HIP
    t = wall_clock64() * 10ull;                                 /* the 100 MHz constant clock, in ns */
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    if (threadIdx.x == 0) buf[i] = t;
}

/* ---------------------------------------------------------------- decode experts on the card, fast (KINDI_QXG_FSLOTS)
   k_gate_up_slots / k_down_slots with whole 32-value sub-blocks a thread: the thread loads the sub-block's raw bytes,
   decodes its 32 codes (XG<TY>, the grids in shared memory) and takes the 8 dp4a sums against the input's 32 bytes,
   times m (per 16 or per 32 values; none for Q2_0 / IQ4_NL). The 8 (or 2, 1) threads of a weight block add their
   integers (exact in any order), and one thread per row then takes the float steps A = A + (float)I * (dw * dx) in
   block order: the integers and the float steps of row_dot2_256, so the same bits (card rows == CPU rows).
   Gate/up: XG_GL lanes per row (16, a half-warp; gate and up rows together), K / 32 sub-blocks over them in rounds;
   grid (F / (256 / XG_GL), slots), 256 threads. Down (DN 64): a half-warp per row, F / 32 sub-blocks over 16 lanes;
   grid (K / 16, slots), 256 threads. */
#ifndef XG_GL
#define XG_GL 16
#endif
template <int TY>
static __device__ __forceinline__ int fs_isum(const uint32_t* q, const int* xw, const int* m) {
    typedef XG<TY> D;
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) s0 = __dp4a((int)q[k], xw[k], s0);
#pragma unroll
    for (int k = 4; k < 8; k++) s1 = __dp4a((int)q[k], xw[k], s1);
    if (D::MODE == 2) return s0 + s1;
    return s0 * m[0] + s1 * m[1];
}
template <int TY, bool Situ = false, bool PtrTable = false>
static __device__ __forceinline__ void fs_gate_up(int K, int F, const int* idx, const int* slotmap, const uint8_t* hot,
                                                  long long rowbytes, const int8_t* xq, const float* xd, float* h,
                                                  int tok_nsel, int min_slot, int end_slot, uint32_t* gts, int (*Ig)[40],
                                                  int (*Iu)[40], float (*dg)[40], float (*du)[40],
                                                  const uint8_t* const* ptrs = nullptr) {
    typedef XG<TY> D;
    enum { SUBS = D::PER / 32 };
    enum { GL = XG_GL, NW = 256 / XG_GL };
    const int s = blockIdx.y, warp = threadIdx.x / GL, lane = threadIdx.x % GL, r = blockIdx.x * NW + warp;
    const uint8_t* exp_base;
    if (PtrTable) {
        exp_base = ptrs[idx[s]];
        if (!exp_base) return;
    } else {
        const int sl = slotmap[idx[s]];
        if (!qx_in_slot_range(sl, min_slot, end_slot)) return;                             /* the whole block: one slot */
        exp_base = hot + (size_t)sl * rowbytes;
    }
    if (D::GW > 1)
        for (int i = threadIdx.x; i < D::GW; i += blockDim.x) gts[i] = D::grid()[i];
    uint32_t lv[4];
#pragma unroll
    for (int k = 0; k < 4; k++)
        lv[k] = (uint32_t)(uint8_t)c_lv4[4 * k] | ((uint32_t)(uint8_t)c_lv4[4 * k + 1] << 8) |
                ((uint32_t)(uint8_t)c_lv4[4 * k + 2] << 16) | ((uint32_t)(uint8_t)c_lv4[4 * k + 3] << 24);
    __syncthreads();
    if (r >= F) return;
    const long long rb = (long long)(K / D::PER) * D::BYTES;
    const uint8_t* g_row = exp_base + (size_t)r * rb;
    const uint8_t* u_row = exp_base + (size_t)F * rb + (size_t)r * rb;
    const int8_t* x = xq + (size_t)(s / tok_nsel) * K;
    const float* xs = xd + (size_t)(s / tok_nsel) * (K / 256);
    const int nsb = K / 32, nblk = K / D::PER;
#pragma unroll 2
    for (int q0 = 0; q0 < nsb; q0 += GL) {
        const int qq = q0 + lane;
        int ig = 0, iu = 0;
        float dwg = 0.f, dwu = 0.f;
        if (qq < nsb) {
            const int b = qq / SUBS, j = qq % SUBS;
            uint32_t rg[D::NR], ru[D::NR], cg[8], cu[8];
            int mg[2], mu[2];
            D::fetch(g_row + (size_t)b * D::BYTES, j, rg);
            D::fetch(u_row + (size_t)b * D::BYTES, j, ru);
            const int4 xa = *(const int4*)(x + 32 * qq), xb = *(const int4*)(x + 32 * qq + 16);
            const int xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            D::decode(rg, j, gts, lv, cg, mg, &dwg);
            D::decode(ru, j, gts, lv, cu, mu, &dwu);
            ig = fs_isum<TY>(cg, xw, mg);
            iu = fs_isum<TY>(cu, xw, mu);
        }
#pragma unroll
        for (int o = 1; o < SUBS; o <<= 1) {                /* the block's sub-blocks: SUBS consecutive lanes */
            ig += __shfl_xor_sync(0xffffffffu, ig, o);
            iu += __shfl_xor_sync(0xffffffffu, iu, o);
        }
        if (qq < nsb && qq % SUBS == 0) {
            Ig[warp][qq / SUBS] = ig; Iu[warp][qq / SUBS] = iu;
            dg[warp][qq / SUBS] = dwg; du[warp][qq / SUBS] = dwu;
        }
    }
    __syncwarp();
    if (lane == 0) {
        float A0 = 0.f, A1 = 0.f;
        for (int bk = 0; bk < nblk; bk++) {
            const float dx = xs[bk * D::PER / 256];
            A0 = __fadd_rn(A0, __fmul_rn((float)Ig[warp][bk], __fmul_rn(dg[warp][bk], dx)));
            A1 = __fadd_rn(A1, __fmul_rn((float)Iu[warp][bk], __fmul_rn(du[warp][bk], dx)));
        }
        if (Situ) {
            h[(size_t)s * F + r] = qx_situ_product(A0, A1);
        } else {
            const float sl_ = __fdiv_rn(A0, __fadd_rn(1.f, qx_expf(-A0)));
            h[(size_t)s * F + r] = __fmul_rn(sl_, A1);
        }
    }
}
template <int TY, bool PtrTable = false>
static __device__ __forceinline__ void fs_down(int K, int F, const int* idx, const int* slotmap, const uint8_t* hot,
                                               long long rowbytes, long long dn_off, const int8_t* hq, const float* hd,
                                               float* parts, int min_slot, int end_slot,
                                               const uint8_t* const* ptrs = nullptr) {
    typedef XG<TY> D;
    enum { SUBS = D::PER / 32 };
    __shared__ int Id[16][40];
    __shared__ float dd[16][40];
    const int s = blockIdx.y, hw = threadIdx.x >> 4, ln = threadIdx.x & 15, r = blockIdx.x * 16 + hw;
    const uint8_t* exp_base;
    if (PtrTable) {
        exp_base = ptrs[idx[s]];
        if (!exp_base) return;
    } else {
        const int sl = slotmap[idx[s]];
        if (!qx_in_slot_range(sl, min_slot, end_slot)) return;
        exp_base = hot + (size_t)sl * rowbytes + dn_off;
    }
    uint32_t lv[4];
#pragma unroll
    for (int k = 0; k < 4; k++)
        lv[k] = (uint32_t)(uint8_t)c_lv4[4 * k] | ((uint32_t)(uint8_t)c_lv4[4 * k + 1] << 8) |
                ((uint32_t)(uint8_t)c_lv4[4 * k + 2] << 16) | ((uint32_t)(uint8_t)c_lv4[4 * k + 3] << 24);
    if (r >= K) return;
    const long long rb = (long long)(F / D::PER) * D::BYTES;
    const uint8_t* row = exp_base + (size_t)r * rb;
    const int8_t* x = hq + (size_t)s * F;
    const float* xs = hd + (size_t)s * (F / 64);
    const int nsb = F / 32, nblk = F / D::PER;
    for (int q0 = 0; q0 < nsb; q0 += 16) {
        const int qq = q0 + ln;
        int iv = 0;
        float dw = 0.f;
        if (qq < nsb) {
            const int b = qq / SUBS, j = qq % SUBS;
            uint32_t rr[D::NR], c[8];
            int m[2];
            D::fetch(row + (size_t)b * D::BYTES, j, rr);
            const int4 xa = *(const int4*)(x + 32 * qq), xb = *(const int4*)(x + 32 * qq + 16);
            const int xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            D::decode(rr, j, (const uint32_t*)0, lv, c, m, &dw);
            iv = fs_isum<TY>(c, xw, m);
        }
#pragma unroll
        for (int o = 1; o < SUBS; o <<= 1) iv += __shfl_xor_sync(0xffffffffu, iv, o);
        if (qq < nsb && qq % SUBS == 0) { Id[hw][qq / SUBS] = iv; dd[hw][qq / SUBS] = dw; }
    }
    __syncwarp();
    if (ln == 0) {
        float A = 0.f;
        for (int bk = 0; bk < nblk; bk++)
            A = __fadd_rn(A, __fmul_rn((float)Id[hw][bk], __fmul_rn(dd[hw][bk], xs[bk * D::PER / 64])));
        parts[(size_t)s * K + r] = A;
    }
}
extern "C" __global__ void k_fgu_iq1(int ty, int K, int F, const int* idx, const int* slotmap, const uint8_t* hot,
                                     long long rowbytes, const int8_t* xq, const float* xd, float* h, int tok_nsel,
                                     int min_slot, int end_slot) {
    /* dedicated shared grid (4096 uint32_t = 16 KB) so k_fgu keeps 8 KB and zero smem tax on IQ2/IQ3/IQ4 */
    __shared__ __align__(16) uint32_t gts[4096];
    __shared__ int Ig[256 / XG_GL][40], Iu[256 / XG_GL][40];
    __shared__ float dg[256 / XG_GL][40], du[256 / XG_GL][40];
#define FS_ARGS K, F, idx, slotmap, hot, rowbytes, xq, xd, h, tok_nsel, min_slot, end_slot, gts, Ig, Iu, dg, du
    if (ty == T_IQ1_S) fs_gate_up<T_IQ1_S>(FS_ARGS);
    else fs_gate_up<T_IQ1_M>(FS_ARGS);
#undef FS_ARGS
}
extern "C" __global__ void k_fgu(int ty, int K, int F, const int* idx, const int* slotmap, const uint8_t* hot,
                                 long long rowbytes, const int8_t* xq, const float* xd, float* h, int tok_nsel,
                                 int min_slot, int end_slot) {
    /* one copy of the shared arrays for all formats (each template's own would add up past 48 KB) */
    __shared__ __align__(16) uint32_t gts[2048];
    __shared__ int Ig[256 / XG_GL][40], Iu[256 / XG_GL][40];
    __shared__ float dg[256 / XG_GL][40], du[256 / XG_GL][40];
#define FS_ARGS K, F, idx, slotmap, hot, rowbytes, xq, xd, h, tok_nsel, min_slot, end_slot, gts, Ig, Iu, dg, du
    switch (ty) {
    case T_IQ2_S: fs_gate_up<T_IQ2_S>(FS_ARGS); return;
    case T_IQ2_XXS: fs_gate_up<T_IQ2_XXS>(FS_ARGS); return;
    case T_IQ2_XS: fs_gate_up<T_IQ2_XS>(FS_ARGS); return;
    case T_IQ3_XXS: fs_gate_up<T_IQ3_XXS>(FS_ARGS); return;
    case T_IQ3_S: fs_gate_up<T_IQ3_S>(FS_ARGS); return;
    default: fs_gate_up<T_IQ4_XS>(FS_ARGS); return;
    }
#undef FS_ARGS
}
extern "C" __global__ void k_fdn(int ty, int K, int F, const int* idx, const int* slotmap, const uint8_t* hot,
                                 long long rowbytes, long long dn_off, const int8_t* hq, const float* hd, float* parts,
                                 int min_slot, int end_slot) {
    if (ty == T_Q2_0) fs_down<T_Q2_0>(K, F, idx, slotmap, hot, rowbytes, dn_off, hq, hd, parts, min_slot, end_slot);
    else fs_down<T_IQ4_NL>(K, F, idx, slotmap, hot, rowbytes, dn_off, hq, hd, parts, min_slot, end_slot);
}

/* Inkling-2-Mini GSQ fast decode/verify kernels: per-expert pointer table + SiTU activation */
extern "C" __global__ void k_fgu_iq1_ptrs_situ(int ty, int K, int F, const int* idx, const uint8_t* const* ptrs,
                                               const int8_t* xq, const float* xd, float* h, int tok_nsel) {
    __shared__ __align__(16) uint32_t gts[4096];
    __shared__ int Ig[256 / XG_GL][40], Iu[256 / XG_GL][40];
    __shared__ float dg[256 / XG_GL][40], du[256 / XG_GL][40];
#define FSP_ARGS K, F, idx, nullptr, nullptr, 0LL, xq, xd, h, tok_nsel, 0, 0, gts, Ig, Iu, dg, du, ptrs
    if (ty == T_IQ1_S) fs_gate_up<T_IQ1_S, true, true>(FSP_ARGS);
    else fs_gate_up<T_IQ1_M, true, true>(FSP_ARGS);
#undef FSP_ARGS
}
extern "C" __global__ void k_fgu_ptrs_situ(int ty, int K, int F, const int* idx, const uint8_t* const* ptrs,
                                           const int8_t* xq, const float* xd, float* h, int tok_nsel) {
    __shared__ __align__(16) uint32_t gts[2048];
    __shared__ int Ig[256 / XG_GL][40], Iu[256 / XG_GL][40];
    __shared__ float dg[256 / XG_GL][40], du[256 / XG_GL][40];
#define FSP_ARGS K, F, idx, nullptr, nullptr, 0LL, xq, xd, h, tok_nsel, 0, 0, gts, Ig, Iu, dg, du, ptrs
    switch (ty) {
    case T_IQ2_S: fs_gate_up<T_IQ2_S, true, true>(FSP_ARGS); return;
    case T_IQ2_XXS: fs_gate_up<T_IQ2_XXS, true, true>(FSP_ARGS); return;
    case T_IQ2_XS: fs_gate_up<T_IQ2_XS, true, true>(FSP_ARGS); return;
    case T_IQ3_XXS: fs_gate_up<T_IQ3_XXS, true, true>(FSP_ARGS); return;
    case T_IQ3_S: fs_gate_up<T_IQ3_S, true, true>(FSP_ARGS); return;
    default: fs_gate_up<T_IQ4_XS, true, true>(FSP_ARGS); return;
    }
#undef FSP_ARGS
}
extern "C" __global__ void k_fdn_ptrs(int ty, int K, int F, const int* idx, const uint8_t* const* ptrs,
                                      const int8_t* hq, const float* hd, float* parts) {
    if (ty == T_Q2_0) fs_down<T_Q2_0, true>(K, F, idx, nullptr, nullptr, 0LL, 0LL, hq, hd, parts, 0, 0, ptrs);
    else fs_down<T_IQ4_NL, true>(K, F, idx, nullptr, nullptr, 0LL, 0LL, hq, hd, parts, 0, 0, ptrs);
}

#if !QX_HIP
/* k_xf_q4k_n16s2 / k_xf_q4k_n32s (1.2, moe12; KINDI_QXG_XF_STAGED): k_xf_q4k_reuse_header_n16 / _n32's products
   (the same bits) with the raw Q4_K bytes staged by cp.async: a stage is the 16-byte header and the code bytes of
   SUB 32-value sub-blocks of 128 rows, with those sub-blocks of the tile's pairs' hi / lo inputs; two stages in flight,
   one wait and two barriers a stage. The warps turn the codes into fp16 fragments as they read them (the old tiles
   staged one sub-block at a time through registers, two barriers each). Per sub-block the same products in the same
   order (ks 0 hi, lo, ks 1 hi, lo into a zeroed partial), then acc = acc + partial * scale - minimum * sum. */
static __device__ __forceinline__ uint32_t xs_codes(uint32_t two, int shift) {
    const uint32_t n = (two >> shift) & 0x0F0Fu;
    const uint32_t e = 0x64006400u | (n & 0xFFu) | ((n & 0xFF00u) << 8);
    uint32_t r;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(e), "r"(0x64006400u));
    return r;
}
static __device__ __forceinline__ void xs_cp8(uint32_t dst, const void* src, int n) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(dst), "l"(src), "r"(n));
}
/* NP pairs (16 or 32) a tile, SUB 32-value sub-blocks a stage (2 or 4); HiOnly (fast mode trial): the inputs' fp16
   rounding alone (no lo term), as the fast dense GEMMs take them */
template <int NP, int SUB, bool HiOnly>
static __device__ __forceinline__ void xf_q4k_s(
    int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,
    int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out, int ldo) {
#if __CUDA_ARCH__ >= 800
    constexpr int SW = 16 + 16 * SUB;           /* a weight row's stage: header 16 + code bytes */
    constexpr int SX = 32 * SUB + 8;            /* a pair's stage in halves (+ 8: no bank conflicts) */
    constexpr int NB = NP / 8, CP = 4 * SUB;    /* pair groups of 8; 16-byte pieces of a pair's stage */
    constexpr int PER = 8 / SUB;                /* stages a 256-value block */
    __shared__ __align__(16) uint8_t Ws[2][128 * SW];
    __shared__ __align__(16) unsigned short Bh[2][NP * SX], Bl[2][HiOnly ? 8 : NP * SX];
    __shared__ __align__(16) float Xs[2][NP][SUB];
    __shared__ int prow[NP];
    const int4 tl = tiles[blockIdx.y];
    if (tl.z <= tl.y) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row_base = 32 * warp, p0 = tl.y, np = tl.z - tl.y, rw0 = blockIdx.x * 128;
    const long long rb = (long long)(cols / 256) * 144;
    const int nsub = cols / 32, nst = cols / (32 * SUB);
    if (tid < NP) prow[tid] = tid < np ? (in_pair ? p0 + tid : ptok[p0 + tid]) : -1;
    __syncthreads();
    const uint8_t* W = mats[3 * tl.x + part] + (size_t)rw0 * rb;
    auto issue = [&](int s) {
        const int bf = s & 1, bk = s / PER, j0 = (s % PER) * SUB;
        const uint32_t wsb = (uint32_t)__cvta_generic_to_shared(Ws[bf]);
#pragma unroll
        for (int i = 0; i < 1 + SUB; i++) {
            const int e = tid + 128 * i, r = e / (1 + SUB), c = e % (1 + SUB);
            xg_cp16(wsb + r * SW + 16 * c, W + (size_t)r * rb + (size_t)bk * 144 + (c ? 16 + 16 * j0 + 16 * (c - 1) : 0),
                    16);
        }
        const uint32_t bhb = (uint32_t)__cvta_generic_to_shared(Bh[bf]);
        const uint32_t blb = (uint32_t)__cvta_generic_to_shared(Bl[bf]);
#pragma unroll
        for (int e = tid; e < NP * CP; e += 128) {
            const int p = e / CP, c = e % CP, pr = prow[p];
            const size_t off = (size_t)(pr >= 0 ? pr : 0) * cols + 32 * SUB * s + 8 * c;
            xg_cp16(bhb + (p * SX + 8 * c) * 2, xh + off, pr >= 0 ? 16 : 0);
            if (!HiOnly) xg_cp16(blb + (p * SX + 8 * c) * 2, xl + off, pr >= 0 ? 16 : 0);
        }
        if (tid < NP) {
            const int pr = prow[tid];
            const float* src = xs + (size_t)(pr >= 0 ? pr : 0) * nsub + SUB * s;
            const uint32_t dst = (uint32_t)__cvta_generic_to_shared(&Xs[bf][tid][0]);
            if (SUB == 4) xg_cp16(dst, src, pr >= 0 ? 16 : 0);
            else xs_cp8(dst, src, pr >= 0 ? 8 : 0);
        }
        xg_commit();
    };
    float acc[2][NB][4];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < NB; b++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[a][b][e] = 0.f;
    issue(0);
    for (int s = 0; s < nst; s++) {
        if (s + 1 < nst) { issue(s + 1); xg_wait1(); }
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int bf = s & 1, j0 = (s % PER) * SUB;
        const uint8_t* ws = Ws[bf];
        uint4 hd[2][2];
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int h = 0; h < 2; h++) hd[a][h] = *(const uint4*)(ws + (row_base + 16 * a + g + 8 * h) * SW);
#pragma unroll
        for (int pp = 0; pp < SUB / 2; pp++) {
            /* the code bytes of sub-blocks 2 pp, 2 pp + 1 (low, high nibbles): rows g, g + 8 of each a; bytes
               16 ks + 2 t (+1) and + 8 */
            uint32_t raw[2][2][2][2];           /* [a][h][ks][k + 0 / k + 8] */
#pragma unroll
            for (int a = 0; a < 2; a++)
#pragma unroll
                for (int h = 0; h < 2; h++)
#pragma unroll
                    for (int ks = 0; ks < 2; ks++)
#pragma unroll
                        for (int q = 0; q < 2; q++)
                            raw[a][h][ks][q] = *(const unsigned short*)(ws + (row_base + 16 * a + g + 8 * h) * SW + 16 +
                                                                       32 * pp + 16 * ks + 2 * t + 8 * q);
#pragma unroll
            for (int sb = 0; sb < 2; sb++) {
                const int jj = 2 * pp + sb, j = j0 + jj;
                float c[2][NB][4];
#pragma unroll
                for (int a = 0; a < 2; a++)
#pragma unroll
                    for (int b = 0; b < NB; b++) c[a][b][0] = c[a][b][1] = c[a][b][2] = c[a][b][3] = 0.f;
#pragma unroll
                for (int ks = 0; ks < 2; ks++) {
                    uint32_t af[2][4];
#pragma unroll
                    for (int a = 0; a < 2; a++) {
                        af[a][0] = xs_codes(raw[a][0][ks][0], 4 * sb);
                        af[a][1] = xs_codes(raw[a][1][ks][0], 4 * sb);
                        af[a][2] = xs_codes(raw[a][0][ks][1], 4 * sb);
                        af[a][3] = xs_codes(raw[a][1][ks][1], 4 * sb);
                    }
#pragma unroll
                    for (int b = 0; b < NB; b++) {
                        const int bo = (8 * b + g) * SX + 32 * jj + 16 * ks + 2 * t;
                        const uint32_t hh0 = *(const uint32_t*)(Bh[bf] + bo), hh1 = *(const uint32_t*)(Bh[bf] + bo + 8);
#pragma unroll
                        for (int a = 0; a < 2; a++) {
                            fq_mma(c[a][b], af[a], hh0, hh1);
                            if (!HiOnly) {
                                const uint32_t ll0 = *(const uint32_t*)(Bl[bf] + bo);
                                const uint32_t ll1 = *(const uint32_t*)(Bl[bf] + bo + 8);
                                fq_mma(c[a][b], af[a], ll0, ll1);
                            }
                        }
                    }
                }
                float rsv[2][2], rmv[2][2], xsq[NB][2];
#pragma unroll
                for (int a = 0; a < 2; a++)
#pragma unroll
                    for (int h = 0; h < 2; h++)
                        xf_header_scales(hd[a][h], j, h2f((unsigned short)hd[a][h].x),
                                         h2f((unsigned short)(hd[a][h].x >> 16)), &rsv[a][h], &rmv[a][h]);
#pragma unroll
                for (int b = 0; b < NB; b++)
#pragma unroll
                    for (int e = 0; e < 2; e++) xsq[b][e] = Xs[bf][8 * b + 2 * t + e][jj];
#pragma unroll
                for (int a = 0; a < 2; a++)
#pragma unroll
                    for (int b = 0; b < NB; b++)
#pragma unroll
                        for (int e = 0; e < 4; e++) {
                            acc[a][b][e] = __fadd_rn(acc[a][b][e], __fmul_rn(c[a][b][e], rsv[a][e >> 1]));
                            acc[a][b][e] = __fsub_rn(acc[a][b][e], __fmul_rn(rmv[a][e >> 1], xsq[b][e & 1]));
                        }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < NB; b++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int row = rw0 + row_base + 16 * a + g + 8 * (e >> 1);
                const int pr = 8 * b + 2 * t + (e & 1);
                if (pr >= np) continue;
                const int n = p0 + pr;
                if (in_pair) out[((size_t)ptok[n] * nsel + pslot[n]) * ldo + row] = acc[a][b][e];
                else out[(size_t)n * ldo + row] = acc[a][b][e];
            }
#endif
}
#define XFS(NAME, NP, SUB, HI)                                                                                       \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                          \
        int cols, const uint8_t* const* mats, int part, const int4* tiles, const int* ptok, const int* pslot,         \
        int nsel, int in_pair, const unsigned short* xh, const unsigned short* xl, const float* xs, float* out,       \
        int ldo) {                                                                                                    \
        xf_q4k_s<NP, SUB, HI>(cols, mats, part, tiles, ptok, pslot, nsel, in_pair, xh, xl, xs, out, ldo);           \
    }
XFS(k_xf_q4k_n16s2, 16, 2, false)
XFS(k_xf_q4k_n16s_hi, 16, 4, true)
XFS(k_xf_q4k_n32s, 32, 2, false)
XFS(k_xf_q4k_n32s_hi, 32, 2, true)
#undef XFS
#endif

/* k_fdn256: the one-token down rows on 256-value activation blocks (KINDI_QX_DN=256, the Qwen4-35B-A3B setting) for the
   grid formats: fs_gate_up's scheme for one matrix. A half-warp a row, a whole sub-block a lane, the 8 lanes of a weight
   block add their integers, then one lane takes row_dot2_256's float steps in block order: the same bits as k_down_slots.
   F <= 1024. Grid (K / 16, slots), 256 threads. */
template <int TY>
static __device__ __forceinline__ void fs_down256(int K, int F, const int* idx, const int* slotmap, const uint8_t* hot,
                                                  long long rowbytes, long long dn_off, const int8_t* hq,
                                                  const float* hd, float* parts, int min_slot, int end_slot,
                                                  uint32_t* gts, int (*Id)[4], float (*dd)[4]) {
    typedef XG<TY> D;
    enum { SUBS = D::PER / 32 };
    const int s = blockIdx.y, hw = threadIdx.x >> 4, ln = threadIdx.x & 15, r = blockIdx.x * 16 + hw;
    const int sl = slotmap[idx[s]];
    if (!qx_in_slot_range(sl, min_slot, end_slot)) return;   /* the whole block: one slot */
    for (int i = threadIdx.x; i < D::GW; i += blockDim.x) gts[i] = D::grid()[i];
    __syncthreads();
    if (r >= K) return;
    const long long rb = (long long)(F / D::PER) * D::BYTES;
    const uint8_t* row = hot + (size_t)sl * rowbytes + dn_off + (size_t)r * rb;
    const int8_t* x = hq + (size_t)s * F;
    const float* xs = hd + (size_t)s * (F / 256);
    const uint32_t lv[4] = {0, 0, 0, 0};
    const int nsb = F / 32, nblk = F / D::PER;
    for (int q0 = 0; q0 < nsb; q0 += 16) {
        const int qq = q0 + ln;
        int iv = 0;
        float dw = 0.f;
        if (qq < nsb) {
            const int b = qq / SUBS, j = qq % SUBS;
            uint32_t rr[D::NR], c[8];
            int m[2];
            D::fetch(row + (size_t)b * D::BYTES, j, rr);
            D::decode(rr, j, gts, lv, c, m, &dw);
            const int4 xa = *(const int4*)(x + 32 * qq), xb = *(const int4*)(x + 32 * qq + 16);
            const int xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            iv = fs_isum<TY>(c, xw, m);
        }
#pragma unroll
        for (int o = 1; o < SUBS; o <<= 1) iv += __shfl_xor_sync(0xffffffffu, iv, o);
        if (qq < nsb && qq % SUBS == 0) { Id[hw][qq / SUBS] = iv; dd[hw][qq / SUBS] = dw; }
    }
    __syncwarp();
    if (ln == 0) {
        float A = 0.f;
        for (int bk = 0; bk < nblk; bk++)
            A = __fadd_rn(A, __fmul_rn((float)Id[hw][bk], __fmul_rn(dd[hw][bk], xs[bk])));
        parts[(size_t)s * K + r] = A;
    }
}
extern "C" __global__ void k_fdn256(int ty, int K, int F, const int* idx, const int* slotmap, const uint8_t* hot,
                                    long long rowbytes, long long dn_off, const int8_t* hq, const float* hd,
                                    float* parts, int min_slot, int end_slot) {
    __shared__ __align__(16) uint32_t gts[2048];
    __shared__ int Id[16][4];
    __shared__ float dd[16][4];
#define FE_ARGS K, F, idx, slotmap, hot, rowbytes, dn_off, hq, hd, parts, min_slot, end_slot, gts, Id, dd
    switch (ty) {
    case T_IQ2_XXS: fs_down256<T_IQ2_XXS>(FE_ARGS); return;
    case T_IQ2_XS: fs_down256<T_IQ2_XS>(FE_ARGS); return;
    case T_IQ2_S: fs_down256<T_IQ2_S>(FE_ARGS); return;
    case T_IQ3_XXS: fs_down256<T_IQ3_XXS>(FE_ARGS); return;
    default: fs_down256<T_IQ3_S>(FE_ARGS); return;
    }
#undef FE_ARGS
}
