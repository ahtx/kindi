/* kcpu.c - Kindi CPU backend (Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only): one token of a Ternary-Bonsai-2 (Qwen3.5 hybrid GDN/attention) model in C.
   The whole forward pass runs inside one OpenMP parallel region (barriers between the stages), so there is no
   Python or thread start-up cost per operation. Arithmetic plan as kindi/engine.py: fp64 norm sums, Hadamard folds
   with the pack's sign vectors, 81-entry fp32 table GEMV for every ternary matrix, fp16 K/V cache. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <stdlib.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#include <cpuid.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

/* Six build tiers: AVX2/FMA/F16C, AVX2/F16C without FMA, AVX2/FMA without F16C, AVX2, AVX-only, and SSE2 (x86-64
   baseline, for CPUs without AVX such as a Nehalem Xeon). kindi/cpu.py builds the tier the host supports and loads that
   library; kc_isa()/kc_isa_name() report which tier was compiled, so a stale cache entry cannot run instructions the CPU
   lacks. A tier sets the compiler flags of the whole engine; the ternary GEMV kernel is picked at run time by CPUID
   (kc_kernel_name(): avx2, sse41, neon or scalar), and a build without F16C uses the software fp16 conversion below. Every
   tier and kernel gives the same tokens. */

#ifdef _WIN32
#define KC_API __declspec(dllexport)      /* the ctypes loader needs the names in the DLL export table */
#else
#define KC_API
#endif

typedef struct { const uint8_t* W; const float* S; int R, C; } Mat;   /* W [R/8][C/128][64] u32 pair codes, S [R/8][C/128][8] */

typedef struct {
  int is_attn;
  const float *attn_norm, *post_norm;
  /* GDN */
  Mat qkv, gate, ssm_out;
  const float *beta_w, *alpha_w, *dt_b, *ssm_a, *conv_w, *ssm_norm;
  float *M, *conv;                       /* state [NV][128][128], conv [3][CONV_CH] */
  /* attention */
  Mat q, k, v, o;
  const float *q_norm, *k_norm;
  uint16_t *Kc, *Vc;                     /* [ctx][NHKV][HD] fp16 */
  /* FFN */
  Mat ffg, ffu, ffd;
} Layer;

typedef struct {
  int D, NL, NFF, NH, NHKV, HD, NK, HK, NV, CONV_CH, HB, rope_half, ctx, vocab;
  Layer* L;
  Mat emb, head;
  const float *out_norm, *sD, *sV, *sA, *sF, *cos_t, *sin_t;
  /* scratch */
  float *h, *xn, *xp, *y, *qkv, *zv, *cs, *qk, *gout, *outn, *m, *qn, *kr, *vv, *qr, *kro, *sc, *att, *ffg, *ffu,
        *T, *logits, *gb, *gg;
  double* red;                           /* per-thread partial sums */
} Model;

/* ------------------------------------------------------------------------------------------- helpers */
/* stage timers (thread 0, between synchronised points): 0 embed 1 norm+fold 2 gemv 3 gdn-other 4 attn-other 5 ffn-other 6 head */
double kc_times[8];
static double t_last; static int t_cur;
#define TS(cat) do { if(omp_get_thread_num() == 0){ const double _t = omp_get_wtime(); kc_times[t_cur] += _t - t_last; t_last = _t; t_cur = (cat); } } while(0)
static inline void span(long long n, int* a, int* b){
  const int nt = omp_get_num_threads(), id = omp_get_thread_num();
  *a = (int)(n * id / nt); *b = (int)(n * (id + 1) / nt);
}
/* fp16 <-> fp32. With F16C (-march=native on a CPU that has it) or on AArch64 the hardware instructions; otherwise our own conversion
   with the same results (IEEE binary16, round to nearest even), so a CPU without F16C builds and gives the same bits. */
#if defined(__F16C__)
static inline float h2f(uint16_t h){ return _cvtsh_ss(h); }
static inline uint16_t f2h(float f){ return _cvtss_sh(f, 0); }
#elif defined(__aarch64__)
/* AArch64 converts in hardware (fcvt), with the same IEEE round-to-nearest-even results as the software path below */
static inline float h2f(uint16_t h){ __fp16 x; memcpy(&x, &h, 2); return (float)x; }
static inline uint16_t f2h(float f){ const __fp16 x = (__fp16)f; uint16_t h; memcpy(&h, &x, 2); return h; }
#else
static inline float h2f(uint16_t h){
  const uint32_t sg = (uint32_t)(h & 0x8000u) << 16; uint32_t e = (h >> 10) & 31u, m = h & 1023u, u;
  if(e == 31u) u = sg | 0x7f800000u | (m << 13);                       /* inf, NaN (payload kept) */
  else if(e) u = sg | ((e + 112u) << 23) | (m << 13);                   /* normal */
  else if(!m) u = sg;                                                   /* zero */
  else { e = 113u; while(!(m & 1024u)){ m <<= 1; e--; } u = sg | (e << 23) | ((m & 1023u) << 13); }   /* subnormal */
  float f; memcpy(&f, &u, 4); return f;
}
static inline uint16_t f2h(float f){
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
#endif
static inline float silu(float x){ return x / (1.0f + expf(-x)); }
static inline float sigm(float x){ return 1.0f / (1.0f + expf(-x)); }

static void fwht_block(float* x, int hb){
  for(int h = 1; h < hb; h <<= 1)
    for(int i = 0; i < hb; i += 2 * h)
      for(int j = i; j < i + h; ++j){ const float a = x[j], b = x[j + h]; x[j] = a + b; x[j + h] = a - b; }
  const float s = 1.0f / sqrtf((float)hb);
  for(int j = 0; j < hb; ++j) x[j] *= s;
}

/* out = fold(v) = FWHT_blocks(sg * v); in parallel over blocks (must be called by all threads; ends in a barrier) */
static void fold(const Model* m, const float* v, const float* sg, float* out, int n){
  #pragma omp for schedule(static)
  for(int b = 0; b < n / m->HB; ++b){
    float* o = out + (size_t)b * m->HB;
    for(int j = 0; j < m->HB; ++j) o[j] = sg[b * m->HB + j] * v[b * m->HB + j];
    fwht_block(o, m->HB);
  }
}

/* ------------------------------------------------------------------------------------------- ternary GEMV */
/* Weights as pair codes, rows in SIMD lanes: per (8-row block, 128-column group) 64 uint32; word p holds the 8 rows'
   4-bit codes for columns 2p, 2p+1 (0..7 = which of the 8 nonzero (w0, w1) pairs, 8 = both zero; 2 bits per weight).
   Per call, a table of the 8 nonzero pair sums for every column pair (m->T, C/2 x 8 floats); then one vpermps per
   8 rows x 2 columns. Per-group sums are scaled (the 8 rows' scales are contiguous) into a vector accumulator, so a
   row's result needs no horizontal sum. Every pair sum is formed once in fp32; no activation quantisation. */
static void kc_pick_kernel(void);
KC_API void kc_init(void){ kc_pick_kernel(); }
static void pair_tables(const float* x, float* T, int p0, int p1){
  for(int p = p0; p < p1; ++p){
    const float x0 = x[2 * p], x1 = x[2 * p + 1];
    float* t = T + (size_t)p * 8;
    t[0] = -x0 - x1; t[1] = -x1; t[2] = x0 - x1; t[3] = -x0;
    t[4] = x0; t[5] = -x0 + x1; t[6] = x1; t[7] = x0 + x1;
  }
}
#if defined(__x86_64__) || defined(__i386__)
#define KC_X86 1
static __attribute__((target("avx2,fma"))) void rows8_avx2(const Mat* A, float* y, const float* T, int b0, int b1){
  const int G = A->C / 128;
  const __m256i sh = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
  const __m256i f = _mm256_set1_epi32(15);
  const uint32_t* P = (const uint32_t*)A->W;
  for(int rb = b0; rb < b1; ++rb){
    __m256 acc = _mm256_setzero_ps();
    for(int g = 0; g < G; ++g){
      const uint32_t* pw = P + ((size_t)rb * G + g) * 64;
      const float* pt = T + (size_t)g * 64 * 8;
      __m256 s0 = _mm256_setzero_ps(), s1 = s0;
      for(int p = 0; p < 64; p += 2){
        const __m256i c0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)pw[p]), sh), f);
        const __m256i c1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)pw[p + 1]), sh), f);
        const __m256 v0 = _mm256_permutevar8x32_ps(_mm256_load_ps(pt + 8 * p), c0);
        const __m256 v1 = _mm256_permutevar8x32_ps(_mm256_load_ps(pt + 8 * p + 8), c1);
        const __m256 z0 = _mm256_castsi256_ps(_mm256_srai_epi32(_mm256_slli_epi32(c0, 28), 31));   /* code 8 */
        const __m256 z1 = _mm256_castsi256_ps(_mm256_srai_epi32(_mm256_slli_epi32(c1, 28), 31));
        s0 = _mm256_add_ps(s0, _mm256_andnot_ps(z0, v0));
        s1 = _mm256_add_ps(s1, _mm256_andnot_ps(z1, v1));
      }
      acc = _mm256_fmadd_ps(_mm256_add_ps(s0, s1), _mm256_loadu_ps(A->S + ((size_t)rb * G + g) * 8), acc);
    }
    _mm256_storeu_ps(y + rb * 8, acc);
  }
}
/* SSE4.1 (128-bit; a Nehalem Xeon has it, not AVX): the same arithmetic as the AVX2 kernel, lane by lane in two halves
   of 4. The table lookup is two pshufb and a blend (the AVX2 kernel's vpermps); the last multiply-add of each group is
   a scalar fmaf, so the fused rounding, and so every token, equals the AVX2 kernel's. */
static __attribute__((target("sse4.1"))) void rows8_sse41(const Mat* A, float* y, const float* T, int b0, int b1){
  const int G = A->C / 128;
  const uint32_t* P = (const uint32_t*)A->W;
  /* the nibble of lane l (l = 0..3, then 4..7) is nibble l of the word: pshufb puts byte l/2 in the lane's low byte,
     lanes with an odd l then take its high nibble */
  const __m128i sel0 = _mm_setr_epi8(0, -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 1, -1, -1, -1);
  const __m128i sel1 = _mm_setr_epi8(2, -1, -1, -1, 2, -1, -1, -1, 3, -1, -1, -1, 3, -1, -1, -1);
  const __m128i m15 = _mm_set1_epi32(15), m3 = _mm_set1_epi32(3);
  const __m128i rep = _mm_setr_epi8(0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12), seq = _mm_set1_epi32(0x03020100);
  for(int rb = b0; rb < b1; ++rb){
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for(int g = 0; g < G; ++g){
      const uint32_t* pw = P + ((size_t)rb * G + g) * 64;
      const float* pt = T + (size_t)g * 64 * 8;
      __m128 s0a = _mm_setzero_ps(), s0b = s0a, s1a = s0a, s1b = s0a;
#define KC_LANES(W, SEL, TL, TH, SA) do {         const __m128i x = _mm_shuffle_epi8(W, SEL);         const __m128i c = _mm_blend_epi16(_mm_and_si128(x, m15), _mm_and_si128(_mm_srli_epi32(x, 4), m15), 0xCC);         const __m128i bi = _mm_add_epi32(_mm_shuffle_epi8(_mm_slli_epi32(_mm_and_si128(c, m3), 2), rep), seq);         const __m128 va = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_castps_si128(TL), bi));         const __m128 vb = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_castps_si128(TH), bi));         const __m128 v = _mm_blendv_ps(va, vb, _mm_castsi128_ps(_mm_slli_epi32(c, 29)));   /* index bit 2 (the sign bit of the blend) */         const __m128 z = _mm_castsi128_ps(_mm_srai_epi32(_mm_slli_epi32(c, 28), 31));       /* code 8: zero */         SA = _mm_add_ps(SA, _mm_andnot_ps(z, v)); } while(0)
      for(int p = 0; p < 64; p += 2){
        const __m128i w0 = _mm_set1_epi32((int)pw[p]), w1 = _mm_set1_epi32((int)pw[p + 1]);
        const float* t0 = pt + 8 * p; const float* t1 = t0 + 8;
        const __m128 a0 = _mm_load_ps(t0), a1 = _mm_load_ps(t0 + 4), b0_ = _mm_load_ps(t1), b1_ = _mm_load_ps(t1 + 4);
        KC_LANES(w0, sel0, a0, a1, s0a); KC_LANES(w0, sel1, a0, a1, s0b);
        KC_LANES(w1, sel0, b0_, b1_, s1a); KC_LANES(w1, sel1, b0_, b1_, s1b);
      }
#undef KC_LANES
      float sum[8]; _mm_storeu_ps(sum, _mm_add_ps(s0a, s1a)); _mm_storeu_ps(sum + 4, _mm_add_ps(s0b, s1b));
      const float* S = A->S + ((size_t)rb * G + g) * 8;
      for(int l = 0; l < 8; ++l) acc[l] = fmaf(sum[l], S[l], acc[l]);
    }
    for(int l = 0; l < 8; ++l) y[rb * 8 + l] = acc[l];
  }
}
#endif
#if defined(__aarch64__)
#define KC_NEON 1
/* NEON (every AArch64 CPU, Apple M1 and later): the same arithmetic as the AVX2 kernel in two halves of 4 lanes. The
   8-float pair table is 32 bytes, so one tbl2 does the lookup: lane code c reads bytes 4c..4c+3, and code 8 reads
   32..35, past the table, which tbl returns as 0 (the zero weight pair). vfmaq_f32 is the fused multiply-add of the
   other kernels, so every token is the same. */
static void rows8_neon(const Mat* A, float* y, const float* T, int b0, int b1){
  const int G = A->C / 128;
  const uint32_t* P = (const uint32_t*)A->W;
  const int32_t shl[4] = {0, -4, -8, -12}, shh[4] = {-16, -20, -24, -28};
  const int32x4_t lo = vld1q_s32(shl), hi = vld1q_s32(shh);
  const uint32x4_t m15 = vdupq_n_u32(15), seq = vdupq_n_u32(0x03020100u);
#define KC_IDX(W, SH) vreinterpretq_u8_u32(vmlaq_n_u32(seq, vandq_u32(vshlq_u32(W, SH), m15), 0x04040404u))
  for(int rb = b0; rb < b1; ++rb){
    float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = acc0;
    for(int g = 0; g < G; ++g){
      const uint32_t* pw = P + ((size_t)rb * G + g) * 64;
      const float* pt = T + (size_t)g * 64 * 8;
      float32x4_t s0a = vdupq_n_f32(0.f), s0b = s0a, s1a = s0a, s1b = s0a;
      for(int p = 0; p < 64; p += 2){
        const uint32x4_t w0 = vdupq_n_u32(pw[p]), w1 = vdupq_n_u32(pw[p + 1]);
        const uint8x16x2_t t0 = vld1q_u8_x2((const uint8_t*)(pt + 8 * p));
        const uint8x16x2_t t1 = vld1q_u8_x2((const uint8_t*)(pt + 8 * p + 8));
        s0a = vaddq_f32(s0a, vreinterpretq_f32_u8(vqtbl2q_u8(t0, KC_IDX(w0, lo))));
        s0b = vaddq_f32(s0b, vreinterpretq_f32_u8(vqtbl2q_u8(t0, KC_IDX(w0, hi))));
        s1a = vaddq_f32(s1a, vreinterpretq_f32_u8(vqtbl2q_u8(t1, KC_IDX(w1, lo))));
        s1b = vaddq_f32(s1b, vreinterpretq_f32_u8(vqtbl2q_u8(t1, KC_IDX(w1, hi))));
      }
      const float* S = A->S + ((size_t)rb * G + g) * 8;
      acc0 = vfmaq_f32(acc0, vaddq_f32(s0a, s1a), vld1q_f32(S));
      acc1 = vfmaq_f32(acc1, vaddq_f32(s0b, s1b), vld1q_f32(S + 4));
    }
    vst1q_f32(y + rb * 8, acc0); vst1q_f32(y + rb * 8 + 4, acc1);
  }
#undef KC_IDX
}
#endif
/* the same arithmetic lane by lane in plain C (8 lanes, two partial sums, one fused multiply-add per group): equals the
   vector kernels bit for bit */
static void rows8_scalar(const Mat* A, float* y, const float* T, int b0, int b1){
  const int G = A->C / 128;
  const uint32_t* P = (const uint32_t*)A->W;
  for(int rb = b0; rb < b1; ++rb){
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for(int g = 0; g < G; ++g){
      const uint32_t* pw = P + ((size_t)rb * G + g) * 64;
      const float* pt = T + (size_t)g * 64 * 8;
      float s0[8] = {0, 0, 0, 0, 0, 0, 0, 0}, s1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for(int p = 0; p < 64; p += 2)
        for(int l = 0; l < 8; ++l){
          const uint32_t c0 = (pw[p] >> (4 * l)) & 15u, c1 = (pw[p + 1] >> (4 * l)) & 15u;
          s0[l] += (c0 & 8u) ? 0.0f : pt[8 * p + (c0 & 7u)];                 /* code 8 is zero */
          s1[l] += (c1 & 8u) ? 0.0f : pt[8 * p + 8 + (c1 & 7u)];
        }
      const float* S = A->S + ((size_t)rb * G + g) * 8;
      for(int l = 0; l < 8; ++l) acc[l] = fmaf(s0[l] + s1[l], S[l], acc[l]);
    }
    for(int l = 0; l < 8; ++l) y[rb * 8 + l] = acc[l];
  }
}

typedef void (*rows8_fn)(const Mat*, float*, const float*, int, int);
static rows8_fn rows8_impl = rows8_scalar;
static const char* kc_kernel = "scalar";
/* The GEMV kernel for this CPU, picked at run time whatever tier was compiled (each kernel carries its own target
   attribute): AVX2 with FMA, else SSE4.1, else plain C. KINDI_CPU_KERNEL=avx2|sse41|neon|scalar picks one, for tests;
   kc_kernel_name() reports it. All three give the same bits (one fused multiply-add per group). */
#ifdef KC_X86
/* CPUID and XGETBV directly (not __builtin_cpu_supports, whose __cpu_model needs compiler-rt under clang for MSVC):
   AVX counts only when the OS saves the YMM state */
static void kc_cpu(int* avx, int* avx2fma, int* sse41){
  unsigned a = 0, b = 0, c = 0, d = 0;
  *avx = *avx2fma = *sse41 = 0;
  if(!__get_cpuid(1, &a, &b, &c, &d)) return;
  *sse41 = (c >> 19) & 1;
  const int fma = (c >> 12) & 1;
  if(((c >> 27) & 1) && ((c >> 28) & 1)){                          /* OSXSAVE and AVX */
    unsigned lo, hi; __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0)); (void)hi;
    *avx = (lo & 6u) == 6u;                                         /* XMM and YMM state enabled */
  }
  if(*avx && __get_cpuid_max(0, 0) >= 7){
    __cpuid_count(7, 0, a, b, c, d);
    *avx2fma = ((b >> 5) & 1) && fma;
  }
}
#endif
static void kc_pick_kernel(void){
  const char* want = getenv("KINDI_CPU_KERNEL");
  if(want && !*want) want = NULL;                                     /* set but empty: as if unset */
#ifdef KC_X86
  int avx, avx2, sse41;
  kc_cpu(&avx, &avx2, &sse41);
  if(avx2 && (!want || !strcmp(want, "avx2"))){ rows8_impl = rows8_avx2; kc_kernel = "avx2"; return; }
  /* SSE4.1 only on a CPU that also has AVX (Sandy Bridge and later): on a Nehalem Xeon W3503 the SSE kernel took 1,129 s
     against 760 s for plain C on the same 3 prompts (pshufb and blendv are slow there), and on an AVX2 Xeon D-1541 (SSE forced) 30.6 s
     against 57 s. KINDI_CPU_KERNEL=sse41 forces it anyway. */
  if(sse41 && (want ? (!strcmp(want, "sse41") || !strcmp(want, "avx2")) : avx)){ rows8_impl = rows8_sse41; kc_kernel = "sse41"; return; }
#endif
#ifdef KC_NEON
  if(!want || !strcmp(want, "neon")){ rows8_impl = rows8_neon; kc_kernel = "neon"; return; }
#endif
  rows8_impl = rows8_scalar; kc_kernel = "scalar";
}
static void rows8(const Mat* A, float* y, const float* T, int b0, int b1){ rows8_impl(A, y, T, b0, b1); }
KC_API const char* kc_kernel_name(void){ return kc_kernel; }

/* inside the parallel region: up to 3 matrices with the same input; the threads build the pair tables, then split
   the concatenated rows in 8-row blocks; ends in a barrier */
static void gemv(Model* m, int n, const Mat* const* A, float* const* y, const float* x){
  const int prev = t_cur; TS(2);
  int a, b;
  span(A[0]->C / 2, &a, &b);
  pair_tables(x, m->T, a, b);
  #pragma omp barrier
  long long Ut = 0;
  for(int i = 0; i < n; ++i) Ut += A[i]->R / 8;
  int a0, a1;
  span(Ut, &a0, &a1);
  int base = 0;
  for(int i = 0; i < n; ++i){
    const int U = A[i]->R / 8;
    const int u0 = a0 > base ? a0 - base : 0, u1 = (a1 - base) < U ? (a1 - base) : U;
    base += U;
    if(u1 > u0) rows8(A[i], y[i], m->T, u0, u1);
  }
  #pragma omp barrier
  TS(prev);
}
static void gemv1(Model* m, const Mat* A, float* y, const float* x){ const Mat* a[1] = {A}; float* yy[1] = {y}; gemv(m, 1, a, yy, x); }

/* ------------------------------------------------------------------------------------------- norms */
/* residual add (if add) + RMS norm + fold of m->h into xn / xp; all threads; ends in a barrier */
static void rmsfold(Model* m, const float* w, int add){
  const int D = m->D;
  const int prev = t_cur; TS(1);
  #pragma omp single
  {
    double acc = 0.0;
    for(int e = 0; e < D; ++e){
      const float xf = add ? m->h[e] + m->y[e] : m->h[e];
      m->h[e] = xf;
      acc += (double)xf * (double)xf;
    }
    const float s = 1.0f / sqrtf((float)(acc / D) + 1e-6f);
    for(int e = 0; e < D; ++e) m->xn[e] = (m->h[e] * s) * w[e];
  }
  fold(m, m->xn, m->sD, m->xp, D);
  TS(prev);
}

static void rms_rows(const float* x, const float* w, float* out, int rows, int n){
  for(int r = 0; r < rows; ++r){
    const float* xr = x + (size_t)r * n;
    double acc = 0.0;
    for(int e = 0; e < n; ++e) acc += (double)xr[e] * (double)xr[e];
    const float sc = 1.0f / sqrtf((float)(acc / n) + 1e-6f);
    for(int e = 0; e < n; ++e) out[(size_t)r * n + e] = (xr[e] * sc) * w[e];
  }
}

/* ------------------------------------------------------------------------------------------- blocks */
static void gdn(Model* m, Layer* L, int add){
  TS(3);
  const int D = m->D, NV = m->NV, NK = m->NK, HK = m->HK, CC = m->CONV_CH;
  rmsfold(m, L->attn_norm, add);
  { const Mat* a[2] = {&L->qkv, &L->gate}; float* yy[2] = {m->qkv, m->zv}; gemv(m, 2, a, yy, m->xp); }
  /* gates (per v head) and the causal conv (per channel) */
  #pragma omp for schedule(static) nowait
  for(int h = 0; h < NV; ++h){
    float ab = 0.f, aa = 0.f;
    for(int i = 0; i < D; ++i){ ab += L->beta_w[(size_t)h * D + i] * m->xn[i]; aa += L->alpha_w[(size_t)h * D + i] * m->xn[i]; }
    m->gb[h] = sigm(ab);
    const float a = aa + L->dt_b[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(fminf(a, 20.0f)));
    m->gg[h] = sp * L->ssm_a[h];
  }
  #pragma omp for schedule(static)
  for(int c = 0; c < CC; ++c){
    float* cv = L->conv;
    const float c0 = cv[c], c1 = cv[CC + c], c2 = cv[2 * CC + c], nw = m->qkv[c];
    const float o = c0 * L->conv_w[4 * c] + c1 * L->conv_w[4 * c + 1] + c2 * L->conv_w[4 * c + 2] + nw * L->conv_w[4 * c + 3];
    cv[c] = c1; cv[CC + c] = c2; cv[2 * CC + c] = nw;
    m->cs[c] = silu(o);
  }
  /* L2 norm of the q and k heads */
  #pragma omp for schedule(static)
  for(int r = 0; r < 2 * NK; ++r){
    const float* xr = m->cs + (size_t)r * HK;
    double acc = 0.0;
    for(int e = 0; e < HK; ++e) acc += (double)xr[e] * (double)xr[e];
    const float sc = 1.0f / fmaxf(sqrtf((float)acc), 1e-6f);
    for(int e = 0; e < HK; ++e) m->qk[(size_t)r * HK + e] = xr[e] * sc;
  }
  /* delta rule per v head, then the per-head RMS norm */
  const float scale = 1.0f / sqrtf((float)HK);
  #pragma omp for schedule(static)
  for(int h = 0; h < NV; ++h){
    const int kh = h % NK;
    const float* ks = m->qk + (size_t)(NK + kh) * HK;
    const float* qs = m->qk + (size_t)kh * HK;
    const float* v = m->cs + 2 * NK * HK + (size_t)h * HK;
    const float e = expf(m->gg[h]);
    float* Mh = L->M + (size_t)h * HK * HK;
    float sk[128], o[128], dd[128];
    for(int j = 0; j < HK; ++j) sk[j] = 0.f;
    for(int i = 0; i < HK; ++i){ const float ki = ks[i]; const float* mr = Mh + i * HK; for(int j = 0; j < HK; ++j) sk[j] += (mr[j] * e) * ki; }
    for(int j = 0; j < HK; ++j){ dd[j] = (v[j] - sk[j]) * m->gb[h]; o[j] = 0.f; }
    for(int i = 0; i < HK; ++i){
      const float ki = ks[i], qi = qs[i];
      float* mr = Mh + i * HK;
      for(int j = 0; j < HK; ++j){ const float mm = mr[j] * e + ki * dd[j]; mr[j] = mm; o[j] += mm * qi; }
    }
    for(int j = 0; j < HK; ++j) m->gout[(size_t)h * HK + j] = o[j] * scale;
    rms_rows(m->gout + (size_t)h * HK, L->ssm_norm, m->outn + (size_t)h * HK, 1, HK);
  }
  /* gated output in the grouped v-head order, then the fold */
  const int rep = NV / NK;
  #pragma omp for schedule(static)
  for(int e = 0; e < NV * HK; ++e){
    int src = e;
    if(rep > 1){ const int hd = e % HK, grp = e / HK; src = hd + HK * (grp / rep + NK * (grp % rep)); }
    m->m[e] = silu(m->zv[src]) * m->outn[src];
  }
  fold(m, m->m, m->sV, m->xp, NV * HK);
  gemv1(m, &L->ssm_out, m->y, m->xp);
}

static void attn(Model* m, Layer* L, int pos, int add){
  TS(4);
  const int NH = m->NH, NKV = m->NHKV, HD = m->HD, rh = m->rope_half, G = NH / NKV, n = pos + 1;
  rmsfold(m, L->attn_norm, add);
  { const Mat* a[3] = {&L->q, &L->k, &L->v}; float* yy[3] = {m->qn, m->kr, m->vv}; gemv(m, 3, a, yy, m->xp); }
  const float* cs = m->cos_t + (size_t)pos * rh;
  const float* sn = m->sin_t + (size_t)pos * rh;
  #pragma omp for schedule(static)
  for(int r = 0; r < NH + NKV; ++r){
    float tmp[512];
    float* dst;
    if(r < NH){ rms_rows(m->qn + (size_t)r * 2 * HD, L->q_norm, tmp, 1, HD); dst = m->qr + (size_t)r * HD; }
    else { rms_rows(m->kr + (size_t)(r - NH) * HD, L->k_norm, tmp, 1, HD); dst = m->kro + (size_t)(r - NH) * HD; }
    for(int j = 0; j < rh; ++j){
      const float a = tmp[j], b = tmp[j + rh];
      dst[j] = a * cs[j] - b * sn[j];
      dst[j + rh] = a * sn[j] + b * cs[j];
    }
    for(int j = 2 * rh; j < HD; ++j) dst[j] = tmp[j];
    if(r >= NH){
      const int kv = r - NH;
      uint16_t* K = L->Kc + ((size_t)pos * NKV + kv) * HD;
      uint16_t* V = L->Vc + ((size_t)pos * NKV + kv) * HD;
      for(int j = 0; j < HD; ++j){ K[j] = f2h(dst[j]); V[j] = f2h(m->vv[(size_t)kv * HD + j]); }
    }
  }
  /* scores sc[head][t] */
#ifdef KC_NEON
  /* the 4 query heads of a group in the NEON lanes: each lane is its own dot product in the scalar order (multiply,
     then add, j = 0..HD-1), so the scores are the scalar ones bit for bit. qT: the queries, 4 heads interleaved per j */
  const int g4 = (G % 4 == 0) ? G : 0;
  float qT[g4 ? NH * HD : 1];
  for(int h = 0; h < (g4 ? NH : 0); ++h)
    for(int j = 0; j < HD; ++j) qT[((h / 4) * HD + j) * 4 + (h & 3)] = m->qr[(size_t)h * HD + j];
#endif
  #pragma omp for schedule(static)
  for(int t = 0; t < n; ++t){
    for(int kv = 0; kv < NKV; ++kv){
      const uint16_t* K = L->Kc + ((size_t)t * NKV + kv) * HD;
      float kf[512];
      for(int j = 0; j < HD; ++j) kf[j] = h2f(K[j]);
      int g0 = 0;
#ifdef KC_NEON
      for(; g0 < g4; g0 += 4){
        const float* qb = qT + (size_t)((kv * G + g0) / 4) * HD * 4;
        float32x4_t a = vdupq_n_f32(0.f);
        for(int j = 0; j < HD; ++j) a = vaddq_f32(a, vmulq_n_f32(vld1q_f32(qb + 4 * j), kf[j]));
        float out[4]; vst1q_f32(out, vmulq_n_f32(a, 0.0625f));
        for(int l = 0; l < 4; ++l) m->sc[(size_t)(kv * G + g0 + l) * m->ctx + t] = out[l];
      }
#endif
      for(int g = g0; g < G; ++g){
        const float* q = m->qr + (size_t)(kv * G + g) * HD;
        float a = 0.f;
        for(int j = 0; j < HD; ++j) a += kf[j] * q[j];
        m->sc[(size_t)(kv * G + g) * m->ctx + t] = a * 0.0625f;
      }
    }
  }
  /* softmax per head */
  #pragma omp for schedule(static)
  for(int hh = 0; hh < NH; ++hh){
    float* s = m->sc + (size_t)hh * m->ctx;
    float mx = -1e30f;
    for(int t = 0; t < n; ++t) mx = fmaxf(mx, s[t]);
    float tot = 0.f;
    for(int t = 0; t < n; ++t){ s[t] = expf(s[t] - mx); tot += s[t]; }
    for(int t = 0; t < n; ++t) s[t] /= tot;
  }
  /* weighted V, gated; parallel over (head, 32-dim slice) */
  #pragma omp for schedule(static)
  for(int u = 0; u < NH * (HD / 32); ++u){
    const int hh = u / (HD / 32), d0 = (u % (HD / 32)) * 32, kv = hh / G;
    const float* p = m->sc + (size_t)hh * m->ctx;
    float acc[32];
    for(int j = 0; j < 32; ++j) acc[j] = 0.f;
    for(int t = 0; t < n; ++t){
      const uint16_t* V = L->Vc + ((size_t)t * NKV + kv) * HD + d0;
      const float pt = p[t];
      for(int j = 0; j < 32; ++j) acc[j] += pt * h2f(V[j]);
    }
    for(int j = 0; j < 32; ++j) m->att[(size_t)hh * HD + d0 + j] = acc[j] * sigm(m->qn[(size_t)hh * 2 * HD + HD + d0 + j]);
  }
  fold(m, m->att, m->sA, m->xp, NH * HD);
  gemv1(m, &L->o, m->y, m->xp);
}

static void ffn_input(Model* m, Layer* L){
  TS(5);
  rmsfold(m, L->post_norm, 1);
  { const Mat* a[2] = {&L->ffg, &L->ffu}; float* yy[2] = {m->ffg, m->ffu}; gemv(m, 2, a, yy, m->xp); }
  #pragma omp for schedule(static)
  for(int e = 0; e < m->NFF; ++e) m->m[e] = silu(m->ffg[e]) * m->ffu[e];
  fold(m, m->m, m->sF, m->xp, m->NFF);
}

static void ffn_down(Model* m, Layer* L){
  gemv1(m, &L->ffd, m->y, m->xp);
}

static void ffn(Model* m, Layer* L){
  ffn_input(m, L);
  ffn_down(m, L);
}

static void layer_body(Model* m, int il, int pos, int add){
  Layer* L = m->L + il;
  if(L->is_attn) attn(m, L, pos, add); else gdn(m, L, add);
  ffn(m, L);
}

static void head_body(Model* m, int add, int* best){
  TS(6);
  rmsfold(m, m->out_norm, add);
  gemv1(m, &m->head, m->logits, m->xp);
  #pragma omp single
  {
    int bi = 0; float bv = m->logits[0];
    for(int i = 1; i < m->head.R; ++i) if(m->logits[i] > bv){ bv = m->logits[i]; bi = i; }
    *best = bi;
  }
}

static void embed(Model* m, int tok){
  const int C = m->emb.C, R = m->emb.R;
  #pragma omp for schedule(static)
  for(int g = 0; g < C / 128; ++g){
    static const signed char W0[9] = {-1, 0, 1, -1, 1, -1, 0, 1, 0}, W1[9] = {-1, -1, -1, 0, 0, 1, 1, 1, 0};
    const uint32_t* pw = (const uint32_t*)m->emb.W + ((size_t)(tok / 8) * (C / 128) + g) * 64;
    const float d = m->emb.S[((size_t)(tok / 8) * (C / 128) + g) * 8 + (tok & 7)];
    for(int p = 0; p < 64; ++p){
      const int code = (pw[p] >> (4 * (tok & 7))) & 15;
      m->m[g * 128 + 2 * p] = (float)W0[code] * d;
      m->m[g * 128 + 2 * p + 1] = (float)W1[code] * d;
    }
  }
  #pragma omp for schedule(static)
  for(int bl = 0; bl < m->D / m->HB; ++bl){
    float* o = m->m + (size_t)bl * m->HB;
    fwht_block(o, m->HB);
    for(int j = 0; j < m->HB; ++j) m->h[bl * m->HB + j] = m->sD[bl * m->HB + j] * o[j];
  }
}

/* one token; head != 0: also the output head (logits in m->logits); returns the greedy token or -1 */
KC_API int kc_step(Model* m, int tok, int pos, int head){
  int best = -1;
  t_last = omp_get_wtime(); t_cur = 0;
  #pragma omp parallel
  {
    embed(m, tok);
    for(int il = 0; il < m->NL; ++il) layer_body(m, il, pos, il > 0);
    if(head) head_body(m, 1, &best);
    else {
      #pragma omp single
      { for(int e = 0; e < m->D; ++e) m->h[e] += m->y[e]; }   /* keep h = the residual after the last block */
    }
  }
  kc_times[t_cur] += omp_get_wtime() - t_last;
  return best;
}

/* Per-layer entry point for a CPU/GPU layer split (tandem).  kc_embed() puts the token vector in
   m->h; each kc_layer() call treats m->h as the complete residual entering il and leaves the
   complete residual leaving il in m->h.  The first block's residual is added to h by ffn(), and
   the FFN output is added explicitly at the end, so m->y is never carried between calls.  The
   whole-model kc_step() above stays a single OpenMP region; these calls open one region per part
   and are for handing a layer to or from another backend. */
KC_API void kc_embed(Model* m, int tok){
  t_last = omp_get_wtime(); t_cur = 0;
  #pragma omp parallel
  { embed(m, tok); }
  kc_times[t_cur] += omp_get_wtime() - t_last;
}

KC_API int kc_layer(Model* m, int il, int pos){
  if(il < 0 || il >= m->NL || pos < 0 || pos >= m->ctx) return -1;
  t_last = omp_get_wtime(); t_cur = 0;
  #pragma omp parallel
  {
    #pragma omp single
    { for(int e = 0; e < m->D; ++e) m->y[e] = 0.0f; }
    #pragma omp barrier
    layer_body(m, il, pos, 0);
    #pragma omp single
    { for(int e = 0; e < m->D; ++e) m->h[e] += m->y[e]; }
  }
  kc_times[t_cur] += omp_get_wtime() - t_last;
  return 0;
}

/* The same layer without its FFN-down GEMV.  m->xp is left holding the folded FFN input;
   m->y is zero so a caller can fill the down rows from one or more backends. */
KC_API int kc_layer_ffn_input(Model* m, int il, int pos){
  if(il < 0 || il >= m->NL || pos < 0 || pos >= m->ctx) return -1;
  t_last = omp_get_wtime(); t_cur = 0;
  #pragma omp parallel
  {
    #pragma omp single
    { for(int e = 0; e < m->D; ++e) m->y[e] = 0.0f; }
    #pragma omp barrier
    Layer* L = m->L + il;
    if(L->is_attn) attn(m, L, pos, 0); else gdn(m, L, 0);
    ffn_input(m, L);
    #pragma omp single
    { for(int e = 0; e < m->D; ++e) m->y[e] = 0.0f; }
  }
  kc_times[t_cur] += omp_get_wtime() - t_last;
  return 0;
}

/* One ternary matrix over an explicit row range, for a CPU/GPU row split.  The caller supplies
   the packed rows and the complete input vector; this entry point does not touch the layer
   schedule or the residual stream. */
KC_API int kc_gemv(Model* m, const Mat* A, const float* x, float* y){
  if(!m || !A || !x || !y) return -1;
  t_last = omp_get_wtime(); t_cur = 0;
  #pragma omp parallel
  { gemv1(m, A, y, x); }
  kc_times[t_cur] += omp_get_wtime() - t_last;
  return 0;
}

KC_API int kc_head(Model* m){
  int best = -1;
  t_last = omp_get_wtime(); t_cur = 0;
  #pragma omp parallel
  { head_body(m, 0, &best); }
  kc_times[t_cur] += omp_get_wtime() - t_last;
  return best;
}

/* The compiled tier: 5 for the first entry of kindi/cpu.py:ISA_ORDER down to 0 for the last; the loader compares
   kc_isa_name() with the tier it selected before the first model call. */
KC_API int kc_isa(void){
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
  return 5;
#elif defined(__AVX2__) && defined(__F16C__)
  return 4;
#elif defined(__AVX2__) && defined(__FMA__)
  return 3;
#elif defined(__AVX2__)
  return 2;
#elif defined(__AVX__)
  return 1;
#else
  return 0;
#endif
}

KC_API const char* kc_isa_name(void){
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
  return "avx2-fma-f16c";
#elif defined(__AVX2__) && defined(__F16C__)
  return "avx2-f16c-no-fma";
#elif defined(__AVX2__) && defined(__FMA__)
  return "avx2-fma";
#elif defined(__AVX2__)
  return "avx2";
#elif defined(__AVX__)
  return "avx-only";
#else
  return "sse2";
#endif
}

KC_API int kc_sizeof_model(void){ return (int)sizeof(Model); }
KC_API int kc_sizeof_layer(void){ return (int)sizeof(Layer); }
