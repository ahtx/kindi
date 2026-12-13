/* avx2_compat.h - the AVX2, FMA and F16C intrinsics the CPU expert kernels use (fncpu.c, moe_cpu.c, fnmodel.c), built
   from AVX and SSE4.1 for CPUs that have AVX but not AVX2 (Sandy Bridge and Ivy Bridge Xeons such as the E5-4640).
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only.

   Included after <immintrin.h>; with -march=native on an AVX2 CPU it defines nothing. The 256-bit integer operations
   act on the two 128-bit halves (every one used here works within a half, except permutevar8x32 and the variable
   shifts, done lane by lane), so the integer results are the same as with AVX2. Without FMA a multiply-add is a
   multiply, then an add (two roundings, as kcpu.c's avx2-f16c-no-fma build), so the floats can differ in the last bit
   from an FMA build; the integer products are the same. Without F16C the half-float conversions are kcpu.c's own,
   which give the same bits. */
#ifndef KINDI_AVX2_COMPAT_H
#define KINDI_AVX2_COMPAT_H
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVX__) && !defined(__AVX2__)
#define KX_INL static inline __attribute__((always_inline))
#define KX_LO(x) _mm256_castsi256_si128(x)
#define KX_HI(x) _mm256_extractf128_si256((x), 1)
#define KX_CAT(lo, hi) _mm256_insertf128_si256(_mm256_castsi128_si256(lo), (hi), 1)
#define KX_BIN(name, op) KX_INL __m256i kx_##name(__m256i a, __m256i b) { return KX_CAT(op(KX_LO(a), KX_LO(b)), op(KX_HI(a), KX_HI(b))); }
KX_BIN(add_epi32, _mm_add_epi32)
KX_BIN(sub_epi32, _mm_sub_epi32)
KX_BIN(sub_epi8, _mm_sub_epi8)
KX_BIN(hadd_epi32, _mm_hadd_epi32)
KX_BIN(madd_epi16, _mm_madd_epi16)
KX_BIN(maddubs_epi16, _mm_maddubs_epi16)
KX_BIN(packs_epi16, _mm_packs_epi16)
KX_BIN(packs_epi32, _mm_packs_epi32)
KX_BIN(shuffle_epi8, _mm_shuffle_epi8)
KX_BIN(sign_epi8, _mm_sign_epi8)
KX_BIN(unpacklo_epi8, _mm_unpacklo_epi8)
KX_BIN(unpackhi_epi8, _mm_unpackhi_epi8)
KX_BIN(unpacklo_epi16, _mm_unpacklo_epi16)
KX_BIN(unpackhi_epi16, _mm_unpackhi_epi16)
KX_BIN(unpacklo_epi32, _mm_unpacklo_epi32)
KX_BIN(unpackhi_epi32, _mm_unpackhi_epi32)
KX_BIN(unpacklo_epi64, _mm_unpacklo_epi64)
KX_BIN(unpackhi_epi64, _mm_unpackhi_epi64)
KX_INL __m256i kx_abs_epi8(__m256i a) { return KX_CAT(_mm_abs_epi8(KX_LO(a)), _mm_abs_epi8(KX_HI(a))); }
KX_INL __m256i kx_and_si256(__m256i a, __m256i b) { return _mm256_castps_si256(_mm256_and_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b))); }
KX_INL __m256i kx_or_si256(__m256i a, __m256i b) { return _mm256_castps_si256(_mm256_or_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b))); }
KX_INL __m256i kx_slli_epi16(__m256i a, int n) { return KX_CAT(_mm_slli_epi16(KX_LO(a), n), _mm_slli_epi16(KX_HI(a), n)); }
KX_INL __m256i kx_slli_epi32(__m256i a, int n) { return KX_CAT(_mm_slli_epi32(KX_LO(a), n), _mm_slli_epi32(KX_HI(a), n)); }
KX_INL __m256i kx_srli_epi16(__m256i a, int n) { return KX_CAT(_mm_srli_epi16(KX_LO(a), n), _mm_srli_epi16(KX_HI(a), n)); }
KX_INL __m256i kx_broadcastsi128_si256(__m128i a) { return KX_CAT(a, a); }
KX_INL __m256i kx_cvtepi8_epi32(__m128i a) { return KX_CAT(_mm_cvtepi8_epi32(a), _mm_cvtepi8_epi32(_mm_srli_si128(a, 4))); }
KX_INL __m256i kx_cvtepu8_epi32(__m128i a) { return KX_CAT(_mm_cvtepu8_epi32(a), _mm_cvtepu8_epi32(_mm_srli_si128(a, 4))); }
KX_INL __m256i kx_cvtepu16_epi32(__m128i a) { return KX_CAT(_mm_cvtepu16_epi32(a), _mm_cvtepu16_epi32(_mm_srli_si128(a, 8))); }
KX_INL __m256i kx_permutevar8x32_epi32(__m256i a, __m256i i) {
    int32_t x[8], k[8], r[8];
    _mm256_storeu_si256((__m256i*)x, a); _mm256_storeu_si256((__m256i*)k, i);
    for (int j = 0; j < 8; j++) r[j] = x[k[j] & 7];
    return _mm256_loadu_si256((const __m256i*)r);
}
KX_INL __m256i kx_srlv_epi32(__m256i a, __m256i n) {
    uint32_t x[8], k[8];
    _mm256_storeu_si256((__m256i*)x, a); _mm256_storeu_si256((__m256i*)k, n);
    for (int j = 0; j < 8; j++) x[j] = k[j] < 32 ? x[j] >> k[j] : 0;
    return _mm256_loadu_si256((const __m256i*)x);
}
KX_INL __m256i kx_srlv_epi64(__m256i a, __m256i n) {
    uint64_t x[4], k[4];
    _mm256_storeu_si256((__m256i*)x, a); _mm256_storeu_si256((__m256i*)k, n);
    for (int j = 0; j < 4; j++) x[j] = k[j] < 64 ? x[j] >> k[j] : 0;
    return _mm256_loadu_si256((const __m256i*)x);
}
#define _mm256_add_epi32 kx_add_epi32
#define _mm256_sub_epi32 kx_sub_epi32
#define _mm256_sub_epi8 kx_sub_epi8
#define _mm256_hadd_epi32 kx_hadd_epi32
#define _mm256_madd_epi16 kx_madd_epi16
#define _mm256_maddubs_epi16 kx_maddubs_epi16
#define _mm256_packs_epi16 kx_packs_epi16
#define _mm256_packs_epi32 kx_packs_epi32
#define _mm256_shuffle_epi8 kx_shuffle_epi8
#define _mm256_sign_epi8 kx_sign_epi8
#define _mm256_unpacklo_epi8 kx_unpacklo_epi8
#define _mm256_unpackhi_epi8 kx_unpackhi_epi8
#define _mm256_unpacklo_epi16 kx_unpacklo_epi16
#define _mm256_unpackhi_epi16 kx_unpackhi_epi16
#define _mm256_unpacklo_epi32 kx_unpacklo_epi32
#define _mm256_unpackhi_epi32 kx_unpackhi_epi32
#define _mm256_unpacklo_epi64 kx_unpacklo_epi64
#define _mm256_unpackhi_epi64 kx_unpackhi_epi64
#define _mm256_abs_epi8 kx_abs_epi8
#define _mm256_and_si256 kx_and_si256
#define _mm256_or_si256 kx_or_si256
#define _mm256_slli_epi16 kx_slli_epi16
#define _mm256_slli_epi32 kx_slli_epi32
#define _mm256_srli_epi16 kx_srli_epi16
#define _mm256_broadcastsi128_si256 kx_broadcastsi128_si256
#define _mm256_cvtepi8_epi32 kx_cvtepi8_epi32
#define _mm256_cvtepu8_epi32 kx_cvtepu8_epi32
#define _mm256_cvtepu16_epi32 kx_cvtepu16_epi32
#define _mm256_permutevar8x32_epi32 kx_permutevar8x32_epi32
#define _mm256_srlv_epi32 kx_srlv_epi32
#define _mm256_srlv_epi64 kx_srlv_epi64
#undef _mm256_extracti128_si256
#undef _mm256_permute2x128_si256
#undef _mm256_blend_epi32
#define _mm256_extracti128_si256(a, i) _mm256_extractf128_si256((a), (i))
#define _mm256_permute2x128_si256(a, b, i) _mm256_permute2f128_si256((a), (b), (i))
#define _mm256_blend_epi32(a, b, i) _mm256_castps_si256(_mm256_blend_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), (i)))
#endif

#if defined(__AVX__) && !defined(__FMA__)
#define _mm256_fmadd_ps(a, b, c) _mm256_add_ps(_mm256_mul_ps((a), (b)), (c))
#define _mm256_fmsub_ps(a, b, c) _mm256_sub_ps(_mm256_mul_ps((a), (b)), (c))
#define _mm256_fnmadd_ps(a, b, c) _mm256_sub_ps((c), _mm256_mul_ps((a), (b)))
#endif

#if !defined(__F16C__)
static inline float kx_h2f(uint16_t h){
  const uint32_t sg = (uint32_t)(h & 0x8000u) << 16; uint32_t e = (h >> 10) & 31u, m = h & 1023u, u;
  if(e == 31u) u = sg | 0x7f800000u | (m << 13);                       /* inf, NaN (payload kept) */
  else if(e) u = sg | ((e + 112u) << 23) | (m << 13);                   /* normal */
  else if(!m) u = sg;                                                   /* zero */
  else { e = 113u; while(!(m & 1024u)){ m <<= 1; e--; } u = sg | (e << 23) | ((m & 1023u) << 13); }   /* subnormal */
  float f; memcpy(&f, &u, 4); return f;
}
static inline uint16_t kx_f2h(float f){
  uint32_t x; memcpy(&x, &f, 4);
  const uint32_t sg = (x >> 16) & 0x8000u, a = x & 0x7fffffffu;
  if(a >= 0x7f800000u) return (uint16_t)(sg | 0x7c00u | (a > 0x7f800000u ? 0x200u | ((a >> 13) & 0x3ffu) : 0u));   /* inf, NaN */
  if(a >= 0x477ff000u) return (uint16_t)(sg | 0x7c00u);                 /* rounds to inf (65520 and above) */
  if(a < 0x33000001u) return (uint16_t)sg;                              /* at most half the smallest subnormal: zero (ties to even) */
  if(a < 0x38800000u){                                                  /* result is a half subnormal */
    const uint32_t m = (a & 0x7fffffu) | 0x800000u; const int sh = 126 - (int)(a >> 23);   /* 14..24 */
    uint32_t r = m >> sh; const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
    if(rem > half || (rem == half && (r & 1u))) r++;
    return (uint16_t)(sg | r);
  }
  uint32_t r = ((a >> 13) - (112u << 10)); const uint32_t rem = a & 0x1fffu;   /* normal: rebias, round to nearest even */
  if(rem > 0x1000u || (rem == 0x1000u && (r & 1u))) r++;
  return (uint16_t)(sg | r);
}
#undef _cvtsh_ss
#undef _cvtss_sh
#define _cvtsh_ss(h) kx_h2f((uint16_t)(h))
#define _cvtss_sh(f, r) kx_f2h(f)
#endif
#endif
