/* sse_compat.h - the 256-bit AVX2 / FMA intrinsics of the CPU expert kernels (qx_cpu.c, moe_cpu.c) for CPUs with SSE4.2
   and no AVX (Nehalem, Westmere: Xeon W3503, X5650), built from pairs of 128-bit registers.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only.

   Included by avx2_compat.h when the compiler targets SSE4.2 without AVX. __m256i and __m256 become structs of two
   128-bit halves; every intrinsic the kernels use acts on the halves, so the integer results are those of AVX2 (the
   operations used all work within a 128-bit lane, except the permutes, gathers and variable shifts, done lane by
   lane). A multiply-add is fused bit for bit by kx_fma_ps (the same algorithm as the AVX1 tier, on two doubles at a
   time); KINDI_CPUX_FASTFMA=1 takes a multiply and an add. */
#ifndef KINDI_SSE_COMPAT_H
#define KINDI_SSE_COMPAT_H
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

typedef struct { __m128i lo, hi; } kx_m256i;
typedef struct { __m128 lo, hi; } kx_m256;
#define __m256i kx_m256i
#define __m256 kx_m256
#define KX_INL static inline __attribute__((always_inline))
#define KXI(a, b) ((kx_m256i){(a), (b)})
#define KXF(a, b) ((kx_m256){(a), (b)})
#define KX_BIN(name, op) KX_INL kx_m256i kx_##name(kx_m256i a, kx_m256i b) { return KXI(op(a.lo, b.lo), op(a.hi, b.hi)); }
KX_BIN(and_si256, _mm_and_si128)
KX_BIN(or_si256, _mm_or_si128)
KX_BIN(xor_si256, _mm_xor_si128)
KX_BIN(add_epi8, _mm_add_epi8)
KX_BIN(add_epi32, _mm_add_epi32)
KX_BIN(sub_epi8, _mm_sub_epi8)
KX_BIN(sub_epi32, _mm_sub_epi32)
KX_BIN(cmpeq_epi8, _mm_cmpeq_epi8)
KX_BIN(sign_epi8, _mm_sign_epi8)
KX_BIN(shuffle_epi8, _mm_shuffle_epi8)
KX_BIN(maddubs_epi16, _mm_maddubs_epi16)
KX_BIN(madd_epi16, _mm_madd_epi16)
KX_BIN(hadd_epi32, _mm_hadd_epi32)
KX_BIN(packs_epi16, _mm_packs_epi16)
KX_BIN(packs_epi32, _mm_packs_epi32)
KX_INL kx_m256i kx_abs_epi8(kx_m256i a) { return KXI(_mm_abs_epi8(a.lo), _mm_abs_epi8(a.hi)); }
KX_INL kx_m256i kx_slli_epi16(kx_m256i a, int n) { return KXI(_mm_slli_epi16(a.lo, n), _mm_slli_epi16(a.hi, n)); }
KX_INL kx_m256i kx_slli_epi32(kx_m256i a, int n) { return KXI(_mm_slli_epi32(a.lo, n), _mm_slli_epi32(a.hi, n)); }
KX_INL kx_m256i kx_srli_epi16(kx_m256i a, int n) { return KXI(_mm_srli_epi16(a.lo, n), _mm_srli_epi16(a.hi, n)); }
KX_INL kx_m256i kx_srl_epi16(kx_m256i a, __m128i n) { return KXI(_mm_srl_epi16(a.lo, n), _mm_srl_epi16(a.hi, n)); }
KX_INL kx_m256i kx_loadu_si256(const kx_m256i* p) { return KXI(_mm_loadu_si128((const __m128i*)p), _mm_loadu_si128((const __m128i*)p + 1)); }
KX_INL void kx_storeu_si256(kx_m256i* p, kx_m256i v) { _mm_storeu_si128((__m128i*)p, v.lo); _mm_storeu_si128((__m128i*)p + 1, v.hi); }
KX_INL kx_m256 kx_loadu_ps(const float* p) { return KXF(_mm_loadu_ps(p), _mm_loadu_ps(p + 4)); }
KX_INL void kx_storeu_ps(float* p, kx_m256 v) { _mm_storeu_ps(p, v.lo); _mm_storeu_ps(p + 4, v.hi); }
KX_INL kx_m256i kx_set1_epi8(char c) { const __m128i v = _mm_set1_epi8(c); return KXI(v, v); }
KX_INL kx_m256i kx_set1_epi16(short c) { const __m128i v = _mm_set1_epi16(c); return KXI(v, v); }
KX_INL kx_m256i kx_set1_epi32(int c) { const __m128i v = _mm_set1_epi32(c); return KXI(v, v); }
KX_INL kx_m256i kx_set1_epi64x(long long c) { const __m128i v = _mm_set1_epi64x(c); return KXI(v, v); }
KX_INL kx_m256i kx_setzero_si256(void) { return KXI(_mm_setzero_si128(), _mm_setzero_si128()); }
KX_INL kx_m256 kx_setzero_ps(void) { return KXF(_mm_setzero_ps(), _mm_setzero_ps()); }
KX_INL kx_m256 kx_set1_ps(float c) { const __m128 v = _mm_set1_ps(c); return KXF(v, v); }
KX_INL kx_m256i kx_setr_epi32(int a, int b, int c, int d, int e, int f, int g, int h) { return KXI(_mm_setr_epi32(a, b, c, d), _mm_setr_epi32(e, f, g, h)); }
KX_INL kx_m256i kx_setr_epi64x(long long a, long long b, long long c, long long d) { return KXI(_mm_set_epi64x(b, a), _mm_set_epi64x(d, c)); }
KX_INL kx_m256i kx_setr_epi8(char a0, char a1, char a2, char a3, char a4, char a5, char a6, char a7, char a8, char a9, char a10, char a11,
                             char a12, char a13, char a14, char a15, char b0, char b1, char b2, char b3, char b4, char b5, char b6, char b7,
                             char b8, char b9, char b10, char b11, char b12, char b13, char b14, char b15) {
    return KXI(_mm_setr_epi8(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15),
               _mm_setr_epi8(b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15));
}
KX_INL kx_m256i kx_setr_m128i(__m128i lo, __m128i hi) { return KXI(lo, hi); }
KX_INL kx_m256i kx_set_m128i(__m128i hi, __m128i lo) { return KXI(lo, hi); }
KX_INL kx_m256i kx_broadcastsi128_si256(__m128i a) { return KXI(a, a); }
KX_INL __m128i kx_castsi256_si128(kx_m256i a) { return a.lo; }
KX_INL kx_m256i kx_castsi128_si256(__m128i a) { return KXI(a, _mm_setzero_si128()); }
KX_INL __m128 kx_castps256_ps128(kx_m256 a) { return a.lo; }
#define kx_extracti128_si256(v, i) ((i) ? (v).hi : (v).lo)
#define kx_extractf128_ps(v, i) ((i) ? (v).hi : (v).lo)
#define kx_insertf128_si256(v, a, i) ((i) ? KXI((v).lo, (a)) : KXI((a), (v).hi))
#define kx_extract_epi64(v, i) ((i) < 2 ? _mm_extract_epi64((v).lo, (i) & 1) : _mm_extract_epi64((v).hi, (i) & 1))
KX_INL kx_m256i kx_cvtepu8_epi32(__m128i a) { return KXI(_mm_cvtepu8_epi32(a), _mm_cvtepu8_epi32(_mm_srli_si128(a, 4))); }
KX_INL kx_m256i kx_cvtepi8_epi32(__m128i a) { return KXI(_mm_cvtepi8_epi32(a), _mm_cvtepi8_epi32(_mm_srli_si128(a, 4))); }
KX_INL kx_m256 kx_cvtepi32_ps(kx_m256i a) { return KXF(_mm_cvtepi32_ps(a.lo), _mm_cvtepi32_ps(a.hi)); }
KX_INL kx_m256i kx_cvtps_epi32(kx_m256 a) { return KXI(_mm_cvtps_epi32(a.lo), _mm_cvtps_epi32(a.hi)); }
KX_INL kx_m256 kx_mul_ps(kx_m256 a, kx_m256 b) { return KXF(_mm_mul_ps(a.lo, b.lo), _mm_mul_ps(a.hi, b.hi)); }
KX_INL kx_m256 kx_add_ps(kx_m256 a, kx_m256 b) { return KXF(_mm_add_ps(a.lo, b.lo), _mm_add_ps(a.hi, b.hi)); }
KX_INL kx_m256 kx_sub_ps(kx_m256 a, kx_m256 b) { return KXF(_mm_sub_ps(a.lo, b.lo), _mm_sub_ps(a.hi, b.hi)); }
KX_INL kx_m256 kx_max_ps(kx_m256 a, kx_m256 b) { return KXF(_mm_max_ps(a.lo, b.lo), _mm_max_ps(a.hi, b.hi)); }
KX_INL kx_m256 kx_andnot_ps(kx_m256 a, kx_m256 b) { return KXF(_mm_andnot_ps(a.lo, b.lo), _mm_andnot_ps(a.hi, b.hi)); }
#define kx_round_ps(a, m) KXF(_mm_round_ps((a).lo, (m)), _mm_round_ps((a).hi, (m)))
#define KX_EXP4(m) ((((m) & 1) * 3) | (((m) & 2) * 6) | (((m) & 4) * 12) | (((m) & 8) * 24))
#define kx_blend_epi32(a, b, i) KXI(_mm_blend_epi16((a).lo, (b).lo, KX_EXP4((i) & 15)), _mm_blend_epi16((a).hi, (b).hi, KX_EXP4(((i) >> 4) & 15)))
#define KX_SEL(a, b, n) ((n) == 0 ? (a).lo : (n) == 1 ? (a).hi : (n) == 2 ? (b).lo : (b).hi)
#define kx_permute2x128_si256(a, b, i) KXI(((i) & 8) ? _mm_setzero_si128() : KX_SEL(a, b, (i) & 3), \
                                           ((i) & 128) ? _mm_setzero_si128() : KX_SEL(a, b, ((i) >> 4) & 3))
KX_INL kx_m256i kx_permutevar8x32_epi32(kx_m256i a, kx_m256i i) {
    int32_t x[8], k[8], r[8];
    kx_storeu_si256((kx_m256i*)x, a); kx_storeu_si256((kx_m256i*)k, i);
    for (int j = 0; j < 8; j++) r[j] = x[k[j] & 7];
    return kx_loadu_si256((const kx_m256i*)r);
}
KX_INL kx_m256i kx_srlv_epi32(kx_m256i a, kx_m256i n) {
    uint32_t x[8], k[8];
    kx_storeu_si256((kx_m256i*)x, a); kx_storeu_si256((kx_m256i*)k, n);
    for (int j = 0; j < 8; j++) x[j] = k[j] < 32 ? x[j] >> k[j] : 0;
    return kx_loadu_si256((const kx_m256i*)x);
}
KX_INL __m128i kx_srlv_epi32_128(__m128i a, __m128i n) {
    uint32_t x[4], k[4];
    _mm_storeu_si128((__m128i*)x, a); _mm_storeu_si128((__m128i*)k, n);
    for (int j = 0; j < 4; j++) x[j] = k[j] < 32 ? x[j] >> k[j] : 0;
    return _mm_loadu_si128((const __m128i*)x);
}
KX_INL kx_m256i kx_i32gather_epi32(const int* base, kx_m256i idx, const int scale) {
    int32_t k[8], r[8];
    kx_storeu_si256((kx_m256i*)k, idx);
    for (int j = 0; j < 8; j++) memcpy(&r[j], (const char*)base + (int64_t)k[j] * scale, 4);
    return kx_loadu_si256((const kx_m256i*)r);
}
KX_INL kx_m256i kx_i32gather_epi64(const long long* base, __m128i idx, const int scale) {
    int32_t k[4]; int64_t r[4];
    _mm_storeu_si128((__m128i*)k, idx);
    for (int j = 0; j < 4; j++) memcpy(&r[j], (const char*)base + (int64_t)k[j] * scale, 8);
    return kx_loadu_si256((const kx_m256i*)r);
}

/* kx_fma_ps(a, b, c) = a * b + c with one rounding, on two doubles at a time (see avx2_compat.h for the algorithm) */
extern int kx_fast_fma;
#define KX_NEED_FAST_FMA 1
static __attribute__((noinline)) __m128 kx_fma_ps2_slow(__m128 a, __m128 b, __m128 c) {      /* lanes 0 and 1; round to odd */
    const __m128d p = _mm_mul_pd(_mm_cvtps_pd(a), _mm_cvtps_pd(b)), cc = _mm_cvtps_pd(c);
    const __m128d s = _mm_add_pd(p, cc);
    const __m128d bb = _mm_sub_pd(s, p);
    const __m128d e = _mm_add_pd(_mm_sub_pd(p, _mm_sub_pd(s, bb)), _mm_sub_pd(cc, bb));
    const __m128d nz = _mm_cmpneq_pd(e, _mm_setzero_pd());                        /* e != 0 (true for NaN: masked below) */
    const __m128d ord = _mm_cmpord_pd(e, e);
    const __m128i one = _mm_set1_epi64x(1);
    __m128i sb = _mm_castpd_si128(s);
    const __m128i odd = _mm_srai_epi32(_mm_shuffle_epi32(_mm_slli_epi64(sb, 63), 0xF5), 31);
    const __m128i neg = _mm_srai_epi32(_mm_shuffle_epi32(_mm_castpd_si128(_mm_xor_pd(e, s)), 0xF5), 31);
    const __m128i need = _mm_andnot_si128(odd, _mm_castpd_si128(_mm_and_pd(nz, ord)));
    sb = _mm_add_epi64(sb, _mm_and_si128(need, _mm_or_si128(neg, one)));
    return _mm_cvtpd_ps(_mm_castsi128_pd(sb));
}
KX_INL __m128d kx_fma_pair_exact(__m128d p, __m128d cc, __m128d* s_out) {              /* TwoSum error of p + cc */
    const __m128d s = _mm_add_pd(p, cc);
    const __m128d bb = _mm_sub_pd(s, p);
    *s_out = s;
    return _mm_add_pd(_mm_sub_pd(p, _mm_sub_pd(s, bb)), _mm_sub_pd(cc, bb));
}
KX_INL __m128 kx_fma_ps4(__m128 a, __m128 b, __m128 c) {
    __m128d s0, s1;
    const __m128d p0 = _mm_mul_pd(_mm_cvtps_pd(a), _mm_cvtps_pd(b)), c0 = _mm_cvtps_pd(c);
    const __m128d p1 = _mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(a, a)), _mm_cvtps_pd(_mm_movehl_ps(b, b))), c1 = _mm_cvtps_pd(_mm_movehl_ps(c, c));
    const __m128d e0 = kx_fma_pair_exact(p0, c0, &s0), e1 = kx_fma_pair_exact(p1, c1, &s1);
    const __m128d z = _mm_setzero_pd();
    const __m128d ix0 = _mm_cmpneq_pd(e0, z), ix1 = _mm_cmpneq_pd(e1, z);
    if (__builtin_expect(_mm_movemask_pd(_mm_or_pd(ix0, ix1)), 0)) {
        const __m128i lo29 = _mm_set1_epi64x(0x1FFFFFFFLL), mid = _mm_set1_epi64x(0x10000000LL);
        const __m128d abs_mask = _mm_set1_pd(-0.0), lim = _mm_set1_pd(0x1p-125);
        const __m128d h0 = _mm_castsi128_pd(_mm_cmpeq_epi64(_mm_and_si128(_mm_castpd_si128(s0), lo29), mid));
        const __m128d h1 = _mm_castsi128_pd(_mm_cmpeq_epi64(_mm_and_si128(_mm_castpd_si128(s1), lo29), mid));
        const __m128d t0 = _mm_cmplt_pd(_mm_andnot_pd(abs_mask, s0), lim), t1 = _mm_cmplt_pd(_mm_andnot_pd(abs_mask, s1), lim);
        const __m128d bad = _mm_or_pd(_mm_and_pd(ix0, _mm_or_pd(h0, t0)), _mm_and_pd(ix1, _mm_or_pd(h1, t1)));
        if (_mm_movemask_pd(bad)) {            /* the exact path, per pair of lanes (the NaN lanes and exact lanes are the same there) */
            const __m128 lo = kx_fma_ps2_slow(a, b, c), hi = kx_fma_ps2_slow(_mm_movehl_ps(a, a), _mm_movehl_ps(b, b), _mm_movehl_ps(c, c));
            return _mm_movelh_ps(lo, hi);
        }
    }
    return _mm_movelh_ps(_mm_cvtpd_ps(s0), _mm_cvtpd_ps(s1));
}
KX_INL kx_m256 kx_fma_ps(kx_m256 a, kx_m256 b, kx_m256 c) {
    if (__builtin_expect(kx_fast_fma, 0)) return kx_add_ps(kx_mul_ps(a, b), c);
    return KXF(kx_fma_ps4(a.lo, b.lo, c.lo), kx_fma_ps4(a.hi, b.hi, c.hi));
}
#define KX_RA_FMA(a, b, c) kx_add_ps(kx_mul_ps((a), (b)), (c))

#define _mm256_and_si256 kx_and_si256
#define _mm256_or_si256 kx_or_si256
#define _mm256_xor_si256 kx_xor_si256
#define _mm256_add_epi8 kx_add_epi8
#define _mm256_add_epi32 kx_add_epi32
#define _mm256_sub_epi8 kx_sub_epi8
#define _mm256_sub_epi32 kx_sub_epi32
#define _mm256_cmpeq_epi8 kx_cmpeq_epi8
#define _mm256_sign_epi8 kx_sign_epi8
#define _mm256_shuffle_epi8 kx_shuffle_epi8
#define _mm256_maddubs_epi16 kx_maddubs_epi16
#define _mm256_madd_epi16 kx_madd_epi16
#define _mm256_hadd_epi32 kx_hadd_epi32
#define _mm256_packs_epi16 kx_packs_epi16
#define _mm256_packs_epi32 kx_packs_epi32
#define _mm256_abs_epi8 kx_abs_epi8
#define _mm256_slli_epi16 kx_slli_epi16
#define _mm256_slli_epi32 kx_slli_epi32
#define _mm256_srli_epi16 kx_srli_epi16
#define _mm256_srl_epi16 kx_srl_epi16
#define _mm256_loadu_si256(p) kx_loadu_si256((const kx_m256i*)(p))
#define _mm256_load_si256(p) kx_loadu_si256((const kx_m256i*)(p))
#define _mm256_storeu_si256(p, v) kx_storeu_si256((kx_m256i*)(p), (v))
#define _mm256_loadu_ps kx_loadu_ps
#define _mm256_storeu_ps kx_storeu_ps
#define _mm256_set1_epi8 kx_set1_epi8
#define _mm256_set1_epi16 kx_set1_epi16
#define _mm256_set1_epi32 kx_set1_epi32
#define _mm256_set1_epi64x kx_set1_epi64x
#define _mm256_setzero_si256 kx_setzero_si256
#define _mm256_setzero_ps kx_setzero_ps
#define _mm256_set1_ps kx_set1_ps
#define _mm256_setr_epi32 kx_setr_epi32
#define _mm256_setr_epi64x kx_setr_epi64x
#define _mm256_setr_epi8 kx_setr_epi8
#define _mm256_setr_m128i kx_setr_m128i
#define _mm256_set_m128i kx_set_m128i
#define _mm256_broadcastsi128_si256 kx_broadcastsi128_si256
#define _mm256_castsi256_si128 kx_castsi256_si128
#define _mm256_castsi128_si256 kx_castsi128_si256
#define _mm256_castps256_ps128 kx_castps256_ps128
#define _mm256_extracti128_si256 kx_extracti128_si256
#define _mm256_extractf128_ps kx_extractf128_ps
#define _mm256_insertf128_si256 kx_insertf128_si256
#define _mm256_extract_epi64 kx_extract_epi64
#define _mm256_cvtepu8_epi32 kx_cvtepu8_epi32
#define _mm256_cvtepi8_epi32 kx_cvtepi8_epi32
#define _mm256_cvtepi32_ps kx_cvtepi32_ps
#define _mm256_cvtps_epi32 kx_cvtps_epi32
#define _mm256_mul_ps kx_mul_ps
#define _mm256_add_ps kx_add_ps
#define _mm256_sub_ps kx_sub_ps
#define _mm256_max_ps kx_max_ps
#define _mm256_andnot_ps kx_andnot_ps
#define _mm256_round_ps kx_round_ps
#define _mm256_blend_epi32 kx_blend_epi32
#define _mm256_permute2x128_si256 kx_permute2x128_si256
#define _mm256_permutevar8x32_epi32 kx_permutevar8x32_epi32
#define _mm256_srlv_epi32 kx_srlv_epi32
#define _mm_srlv_epi32 kx_srlv_epi32_128
#define _mm256_i32gather_epi32(b, i, sc) kx_i32gather_epi32((const int*)(b), (i), (sc))
#define _mm256_i32gather_epi64(b, i, sc) kx_i32gather_epi64((const long long*)(b), (i), (sc))
#endif
