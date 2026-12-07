/* kindi_hip/compat.h — Standalone hipRTC device compatibility preamble for Kindi 0.9.6.
 *
 * Targets:
 *   - Primary:   AMD Radeon RX 6700 XT (gfx1031, RDNA2, wave32, sdot4/sdot8/fdot2, no sudot4, no WMMA)
 *   - Secondary: AMD Radeon RX 580     (gfx803,  Polaris, wave64, scalar int8, no sdot4/sudot4/WMMA)
 *   - Also works on RDNA3 (gfx11xx, sudot4/WMMA), RDNA4 (gfx12xx), RDNA1 (gfx101x), Vega (gfx900/906).
 *
 * Designed to require ZERO external CUDA headers and avoid symbol collisions across
 * ROCm 5.7 (HIP SDK 5.7.1 / gfx803), ROCm 6.x, ROCm 7.x, and ROCm 10.x (TheRock / Windows).
 * Copyright (c) 2026 — Standalone add-on for Kindi (AGPL-3.0-only).
 */
#ifndef KINDI_HIP_COMPAT_H
#define KINDI_HIP_COMPAT_H

#if defined(__HIPCC_RTC__) || defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)

/* -------------------------------------------------------------------- Architecture classification */
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
  #define KINDI_ARCH_RDNA2 1
#else
  #define KINDI_ARCH_RDNA2 0
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
  #define KINDI_ARCH_RDNA3_PLUS 1
#else
  #define KINDI_ARCH_RDNA3_PLUS 0
#endif

#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || \
    defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__)
  #define KINDI_ARCH_CDNA_OR_VEGA20 1
#else
  #define KINDI_ARCH_CDNA_OR_VEGA20 0
#endif

#if defined(__gfx1011__) || defined(__gfx1012__)
  #define KINDI_ARCH_RDNA1_DOT 1
#else
  #define KINDI_ARCH_RDNA1_DOT 0
#endif

#if KINDI_ARCH_RDNA3_PLUS
  #define KINDI_HAS_SUDOT4 1
  #define KINDI_HAS_SDOT4  0
#elif KINDI_ARCH_RDNA2 || KINDI_ARCH_CDNA_OR_VEGA20 || KINDI_ARCH_RDNA1_DOT
  #define KINDI_HAS_SUDOT4 0
  #define KINDI_HAS_SDOT4  1
#else
  /* gfx803 (RX 580 Polaris), gfx900 (Vega 10), gfx1010 (RX 5700 XT): no int8 dot4 instruction */
  #define KINDI_HAS_SUDOT4 0
  #define KINDI_HAS_SDOT4  0
#endif

#if defined(__gfx803__) || defined(__gfx801__) || defined(__gfx802__) || defined(__gfx900__) || \
    KINDI_ARCH_CDNA_OR_VEGA20
  #define KINDI_WAVE64 1
#else
  #define KINDI_WAVE64 0
#endif

/* -------------------------------------------------------------------- IEEE FP16 (__fp16 built-in)
 * Avoids requiring <cuda_fp16.h> or <hip/hip_fp16.h> under bare hipRTC on Windows & Linux.
 * Clang emits single hardware v_cvt_f32_f16 / v_cvt_f16_f32 instructions on both gfx1031 & gfx803.
 */
#if !defined(KINDI_HIP_HAS_FP16_HEADER)
#ifndef __HALF_TYPES_DEFINED__
#define __HALF_TYPES_DEFINED__
struct __kindi_half {
  unsigned short x;
  __device__ __host__ __kindi_half() = default;
  __device__ __host__ __kindi_half(unsigned short bits) : x(bits) {}
};
struct __kindi_half2 {
  unsigned short x;
  unsigned short y;
};
#endif

/* fp16 bits -> float by integer arithmetic. hipRTC on gfx1031 compiles both the
 * `union { unsigned short; _Float16 }` pun and the ROCm header's __half2float to
 * 0.0 (measured: every Q8_0/Q4_K scale decoded as 0). This form is exact for
 * normals, subnormals, inf and NaN and cannot be miscompiled. */
static __device__ __forceinline__ float __kindi_h2f_u16(unsigned short h) {
  unsigned int s = (unsigned int)(h & 0x8000u) << 16;
  unsigned int e = (h >> 10) & 0x1Fu;
  unsigned int m = h & 0x3FFu;
  if (e == 0) {
    if (m == 0) return __int_as_float((int)s);
    int sh = 0;
    while ((m & 0x400u) == 0) { m <<= 1; sh++; }
    m &= 0x3FFu;
    return __int_as_float((int)(s | ((unsigned int)(113 - sh) << 23) | (m << 13)));
  }
  if (e == 31) return __int_as_float((int)(s | 0x7F800000u | (m << 13)));
  return __int_as_float((int)(s | ((e + 112) << 23) | (m << 13)));
}

static __device__ __forceinline__ unsigned short __kindi_f2h_u16(float x) {
  _Float16 f = (_Float16)x;                    /* round to nearest even */
  unsigned short h;
  __builtin_memcpy(&h, &f, sizeof(h));
  return h;
}

static __device__ __forceinline__ unsigned int __kindi_f2h2_u32(float hi, float lo) {
  return ((unsigned int)__kindi_f2h_u16(hi) << 16) | (unsigned int)__kindi_f2h_u16(lo);
}

/* Under hipRTC (ROCm 6+/7+/10) the runtime header already provides __half/__half2 and the
 * conversion intrinsics. Redefining them causes conflicts (ROCm 10 hiprtc_runtime.h).
 * Only define our own minimal types when compiling standalone without hiprtc runtime. */
#if !defined(__HIPCC_RTC__)
#ifndef KINDI_NO_HALF_TYPEDEF
typedef __fp16 __half;
typedef __fp16 half;
typedef __fp16 __half2 __attribute__((ext_vector_type(2)));
typedef __half2 half2;
static __device__ __forceinline__ float __half2float(__half h) { return (float)h; }
static __device__ __forceinline__ __half __float2half(float f) { return (__half)f; }
static __device__ __forceinline__ __half __float2half_rn(float f) { return (__half)f; }
static __device__ __forceinline__ __half __ushort_as_half(unsigned short u) { union { unsigned short u; __half h; } cv; cv.u = u; return cv.h; }
static __device__ __forceinline__ unsigned short __half_as_ushort(__half h) { union { unsigned short u; __half h; } cv; cv.h = h; return cv.u; }
static __device__ __forceinline__ short __half_as_short(__half h) { return (short)__half_as_ushort(h); }
static __device__ __forceinline__ __half __short_as_half(short s) { return __ushort_as_half((unsigned short)s); }
static __device__ __forceinline__ int __half2int_rn(__half h) { return (int)rintf((float)h); }
static __device__ __forceinline__ __half __int2half_rn(int v) { return (__half)(float)v; }
static __device__ __forceinline__ __half2 __halves2half2(__half a, __half b) { __half2 r; r[0]=a; r[1]=b; return r; }
static __device__ __forceinline__ __half2 __float2half2_rn(float f) { __half h=(__half)f; __half2 r; r[0]=h; r[1]=h; return r; }
static __device__ __forceinline__ __half2 __floats2half2_rn(float a, float b) { __half2 r; r[0]=(__half)a; r[1]=(__half)b; return r; }
static __device__ __forceinline__ float2 __half22float2(__half2 v) { return make_float2((float)v[0], (float)v[1]); }
static __device__ __forceinline__ __half __low2half(__half2 v) { return v[0]; }
static __device__ __forceinline__ __half __high2half(__half2 v) { return v[1]; }
static __device__ __forceinline__ float __low2float(__half2 v) { return (float)v[0]; }
static __device__ __forceinline__ float __high2float(__half2 v) { return (float)v[1]; }
#endif /* KINDI_NO_HALF_TYPEDEF */
#else
/* hipRTC runtime provides __half/__half2 and conversions. Nothing to do. */
#endif
#else
#include <hip/hip_fp16.h>
/* The header's __half2float is a union pun of _Float16 (amd_hip_fp16.h:485) that
 * hipRTC compiles to zero on gfx1031; decode the bits by integer arithmetic. */
static __device__ __forceinline__ float __kindi_h2f_u16(unsigned short h) {
  unsigned int s = (unsigned int)(h & 0x8000u) << 16;
  unsigned int e = (h >> 10) & 0x1Fu;
  unsigned int m = h & 0x3FFu;
  if (e == 0) {
    if (m == 0) return __int_as_float((int)s);
    int sh = 0;
    while ((m & 0x400u) == 0) { m <<= 1; sh++; }
    m &= 0x3FFu;
    return __int_as_float((int)(s | ((unsigned int)(113 - sh) << 23) | (m << 13)));
  }
  if (e == 31) return __int_as_float((int)(s | 0x7F800000u | (m << 13)));
  return __int_as_float((int)(s | ((e + 112) << 23) | (m << 13)));
}
static __device__ __forceinline__ unsigned short __kindi_f2h_u16(float x) {
  _Float16 f = (_Float16)x;
  unsigned short h;
  __builtin_memcpy(&h, &f, sizeof(h));
  return h;
}
static __device__ __forceinline__ unsigned int __kindi_f2h2_u32(float hi, float lo) {
  return ((unsigned int)__kindi_f2h_u16(hi) << 16) | (unsigned int)__kindi_f2h_u16(lo);
}
#endif /* KINDI_HIP_HAS_FP16_HEADER */

/* -------------------------------------------------------------------- Exact INT8 dot4 (dp4a) */
static __device__ __forceinline__ int __kindi_dp4a_scalar(int a, int b, int c) {
  return c
    + (int)(signed char)(a & 0xff)         * (int)(signed char)(b & 0xff)
    + (int)(signed char)((a >> 8) & 0xff)  * (int)(signed char)((b >> 8) & 0xff)
    + (int)(signed char)((a >> 16) & 0xff) * (int)(signed char)((b >> 16) & 0xff)
    + (int)(signed char)((a >> 24) & 0xff) * (int)(signed char)((b >> 24) & 0xff);
}

static __device__ __forceinline__ int __kindi_dp4a_ss(int a, int b, int c) {
#if KINDI_HAS_SDOT4
  return __builtin_amdgcn_sdot4(a, b, c, false);                 /* v_dot4_i32_i8 */
#elif KINDI_HAS_SUDOT4
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);    /* v_dot4_i32_iu8 (s8 x s8) */
#else
  return __kindi_dp4a_scalar(a, b, c);
#endif
}

/* Unsigned byte x Signed byte dot4 (PTX dp4a.u32.s32):
 * Identity: for every u in [0..255], let u' = (int8_t)(u ^ 0x80) = u - 128 in [-128..127].
 * Then sum(u_i * s_i) = sum((u_i - 128) * s_i) + 128 * sum(s_i)
 *                     = sdot4(a ^ 0x80808080, b, c) + 128 * sdot4(0x01010101, b, 0).
 * Exact for all 2^16 byte pairs with zero intermediate overflow (2 sdot4 instructions on gfx1031).
 */
static __device__ __forceinline__ int __kindi_dp4a_us(unsigned int a, int b, int c) {
#if KINDI_HAS_SUDOT4
  return __builtin_amdgcn_sudot4(false, (int)a, true, b, c, false);
#elif KINDI_HAS_SDOT4
  int shifted = __builtin_amdgcn_sdot4((int)(a ^ 0x80808080u), b, c, false);
  int bsum    = __builtin_amdgcn_sdot4(0x01010101, b, 0, false);
  return shifted + (bsum << 7);
#else
  return c
    + (int)(unsigned char)(a & 0xffu)         * (int)(signed char)(b & 0xff)
    + (int)(unsigned char)((a >> 8) & 0xffu)  * (int)(signed char)((b >> 8) & 0xff)
    + (int)(unsigned char)((a >> 16) & 0xffu) * (int)(signed char)((b >> 16) & 0xff)
    + (int)(unsigned char)((a >> 24) & 0xffu) * (int)(signed char)((b >> 24) & 0xff);
#endif
}

/* Fast unsigned x signed dot4 when caller guarantees every byte of `a` is <= 127 (e.g. ternary 0/1/2,
 * Q4_K 0..15, Q5_K 0..31, Q6_K 0..63): single sdot4 on RDNA2! */
static __device__ __forceinline__ int __kindi_dp4a_u7s(unsigned int a, int b, int c) {
#if KINDI_HAS_SUDOT4
  return __builtin_amdgcn_sudot4(false, (int)a, true, b, c, false);
#elif KINDI_HAS_SDOT4
  return __builtin_amdgcn_sdot4((int)a, b, c, false);
#else
  return __kindi_dp4a_scalar((int)a, b, c);
#endif
}

/* -------------------------------------------------------------------- Byte permutation (prmt.b32)
 * PTX __byte_perm(x, y, s): bytes 0..3 from x, bytes 4..7 from y; s has 4 nibbles (bit 3 = sign-ext).
 * AMDGCN __builtin_amdgcn_perm(src0, src1, sel): bytes 0..3 from src1 (lo), bytes 4..7 from src0 (hi)!
 * Single v_perm_b32 instruction when (s & 0x8888u) == 0 (available on both gfx803 & gfx1031).
 */
static __device__ __forceinline__ unsigned int __kindi_byte_perm(unsigned int x, unsigned int y, unsigned int s) {
#if __has_builtin(__builtin_amdgcn_perm)
  if ((s & 0x8888u) == 0u) {
    unsigned int sel = (s & 7u)
                     | (((s >> 4) & 7u) << 8)
                     | (((s >> 8) & 7u) << 16)
                     | (((s >> 12) & 7u) << 24);
    return __builtin_amdgcn_perm(y, x, sel);
  }
#endif
  unsigned int r = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    unsigned int n = (s >> (4 * i)) & 15u;
    unsigned int idx = n & 7u;
    unsigned int src = (idx < 4u) ? x : y;
    unsigned int b = (src >> (8u * (idx & 3u))) & 0xffu;
    if (n & 8u) b = (b & 0x80u) ? 0xffu : 0x00u;
    r |= b << (8 * i);
  }
  return r;
}

/* -------------------------------------------------------------------- Funnel shift right
 * RX 6700 XT reports hasFunnelShift=0 in hipDeviceArch_t; __builtin_amdgcn_alignbit maps to v_alignbit_b32.
 */
static __device__ __forceinline__ unsigned int __kindi_fshr(unsigned int lo, unsigned int hi, unsigned int shift) {
  unsigned int s = shift & 31u;
#if __has_builtin(__builtin_amdgcn_alignbit)
  return __builtin_amdgcn_alignbit(hi, lo, s);
#else
  return s == 0u ? lo : ((lo >> s) | (hi << (32u - s)));
#endif
}

static __device__ __forceinline__ unsigned int __kindi_fshl(unsigned int lo, unsigned int hi, unsigned int shift) {
  unsigned int s = shift & 31u;
  return s == 0u ? hi : ((hi << s) | (lo >> (32u - s)));
}

/* -------------------------------------------------------------------- Uncached / streaming load */
template <typename T>
static __device__ __forceinline__ T __kindi_ldcv(const T* p) {
  T val;
  __builtin_memcpy(&val, p, sizeof(T));
  return val;
}

/* -------------------------------------------------------------------- Sleep & global timer */
static __device__ __forceinline__ void __kindi_nanosleep(unsigned int ns) {
  (void)ns;
#if __has_builtin(__builtin_amdgcn_s_sleep)
  __builtin_amdgcn_s_sleep(2);
#endif
}

static __device__ __forceinline__ unsigned long long __kindi_globaltimer(void) {
#if __has_builtin(__builtin_amdgcn_s_memrealtime)
  return (unsigned long long)__builtin_amdgcn_s_memrealtime();
#else
  return (unsigned long long)clock64();
#endif
}

/* -------------------------------------------------------------------- Wave32-semantics shuffles & votes
 * CRITICAL FOR RX 580 (gfx803, wave64): Kindi kernels partition blocks into 32-lane sub-warps
 * (lane = threadIdx.x & 31, stride 16->1, broadcast from lane 0). Passing explicit width=32 makes
 * lanes 32..63 reduce/broadcast within their OWN 32-lane half instead of reading lane 0..31!
 * On wave32 (gfx1031), width=32 is a zero-cost no-op.
 */
#ifndef __kindi_shfl_sync_defined
#define __kindi_shfl_sync_defined
#define __kindi_shfl(v, l)        __shfl((v), (l), 32)
#define __kindi_shfl_xor(v, o)    __shfl_xor((v), (o), 32)
#define __kindi_shfl_up(v, d)     __shfl_up((v), (d), 32)
#define __kindi_shfl_down(v, d)   __shfl_down((v), (d), 32)
#endif

#ifndef __shfl_xor_sync
#define __shfl_xor_sync(m, v, o)  __shfl_xor((v), (o), 32)
#endif
#ifndef __shfl_up_sync
#define __shfl_up_sync(m, v, d)   __shfl_up((v), (d), 32)
#endif
#ifndef __shfl_down_sync
#define __shfl_down_sync(m, v, d) __shfl_down((v), (d), 32)
#endif
#ifndef __shfl_sync
#define __shfl_sync(m, v, l)      __shfl((v), (l), 32)
#endif

#ifndef __ballot_sync
static __device__ __forceinline__ unsigned int __kindi_ballot32(unsigned int mask, int pred) {
  unsigned long long b = (unsigned long long)__ballot(pred);
#if KINDI_WAVE64
  unsigned int half = (threadIdx.x & 32) ? (unsigned int)(b >> 32) : (unsigned int)(b & 0xffffffffu);
  return half & mask;
#else
  return ((unsigned int)b) & mask;
#endif
}
#define __ballot_sync(m, p) __kindi_ballot32((m), (p))
#endif

#ifndef __any_sync
#define __any_sync(m, p) (__kindi_ballot32((m), (p)) != 0u)
#endif
#ifndef __all_sync
#define __all_sync(m, p) (__kindi_ballot32((m), (p)) == (m))
#endif
#ifndef __activemask
#define __activemask() __kindi_ballot32(0xffffffffu, 1)
#endif

/* Fallback __ldg when compiling CUDA-only kernels under hipRTC */
#ifndef KINDI_KEEP_LDG
template <typename T>
static __device__ __forceinline__ T __kindi_ldg(const T* p) { return *p; }
#endif

/* Signed 32-bit exact IEEE arithmetic aliases (ROCm provides __fmul_rn/__fadd_rn/__fdiv_rn/__fmaf_rn) */

#endif /* __HIPCC_RTC__ || __HIP_DEVICE_COMPILE__ || __HIP_PLATFORM_AMD__ */

/* ---- Windows/ROCm-10 extras: vsub4, cp.async ---- */
static __device__ __forceinline__ unsigned int __kindi_vsub4(unsigned int a, unsigned int b) {
  unsigned int r = 0;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    unsigned int ai = (a >> (8 * i)) & 0xffu;
    unsigned int bi = (b >> (8 * i)) & 0xffu;
    r |= ((ai - bi) & 0xffu) << (8 * i);
  }
  return r;
}

static __device__ __forceinline__ void __kindi_cp_async_cg(void* dst, const void* src, unsigned int n) {
  __builtin_memcpy(dst, src, n);
}
static __device__ __forceinline__ void __kindi_cp_async_ca(void* dst, const void* src, unsigned int n) {
  __builtin_memcpy(dst, src, n);
}
static __device__ __forceinline__ void __kindi_cp_async_commit(void) { }
static __device__ __forceinline__ void __kindi_cp_async_wait0(void) { }
#endif /* KINDI_HIP_COMPAT_H */
