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
#if defined(__aarch64__)
#include <arm_neon.h>
/* AArch64 (Linux on Cortex-A76/A55 and similar): the ternary weights are repacked as 2-bit codes in sdot order
   ("q2", kc_layout() == 1) and each GEMV input is quantised to int8 per 128-column group; see rows8_q2_* below */
#define KC_Q2 1
#endif

/* Six build tiers: AVX2/FMA/F16C, AVX2/F16C without FMA, AVX2/FMA without F16C, AVX2, AVX-only, and SSE2 (x86-64
   baseline, for CPUs without AVX such as a Nehalem Xeon). kindi/cpu.py builds the tier the host supports and loads that
   library; kc_isa()/kc_isa_name() report which tier was compiled, so a stale cache entry cannot run instructions the CPU
   lacks. A tier sets the compiler flags of the whole engine; the ternary GEMV kernel is picked at run time by CPUID
   (kc_kernel_name(): avx512, avx2, avx, sse41, neon or scalar), and a build without F16C uses the software fp16 conversion below. Every
   tier and kernel gives the same tokens, except the opt-in int8 table path (KINDI_CPU_LUT8=1, below), which rounds
   its inputs. */

#ifdef _WIN32
#define KC_API __declspec(dllexport)      /* the ctypes loader needs the names in the DLL export table */
#else
#define KC_API
#endif

typedef struct { const uint8_t* W; const float* S; int R, C; int npu, fmt; } Mat;   /* npu: NPU matrix id + 1 (0: CPU only); fmt 1: q5 (AArch64) */   /* W [R/8][C/128][64] u32 pair codes, S [R/8][C/128][8] */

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
/* Weighted row split for big.LITTLE (kc_set_weights, AArch64 with the little cores on): thread i takes a share of the
   GEMV rows proportional to its weight (the cumulative weights are in kc_cw); other stages keep the even split */
static long long kc_cw[257]; static int kc_wn = 0;
KC_API void kc_set_weights(int n, const int* w){
  if(n <= 0 || n > 256){ kc_wn = 0; return; }
  kc_cw[0] = 0;
  for(int i = 0; i < n; ++i) kc_cw[i + 1] = kc_cw[i] + (w[i] > 0 ? w[i] : 1);
  kc_wn = n;
}
static inline void wspan(long long n, int* a, int* b){
  const int nt = omp_get_num_threads(), id = omp_get_thread_num();
  if(kc_wn != nt){ span(n, a, b); return; }
  *a = (int)(n * kc_cw[id] / kc_cw[nt]); *b = (int)(n * kc_cw[id + 1] / kc_cw[nt]);
}
/* fp16 <-> fp32. With F16C (-march=native on a CPU that has it) or on AArch64 the hardware instructions; otherwise our own conversion
   with the same results (IEEE binary16, round to nearest even), so a CPU without F16C builds and gives the same bits. */
#if defined(__F16C__)
static inline float h2f(uint16_t h){ return _cvtsh_ss(h); }
static inline uint16_t f2h(float f){ return _cvtss_sh(f, 0); }
#elif defined(__aarch64__)
/* AArch64 has IEEE binary16 conversions in every core (fcvt, round to nearest even): the same bits as below */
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
/* AVX-512 (F and DQ: Skylake-SP, Cascade Lake, Ice Lake, Zen 4 and later): the AVX2 kernel with both column pairs of an
   iteration in one 512-bit register. Row l takes lanes 2l and 2l + 1: the even lane sums pair p (the AVX2 kernel's s0),
   the odd lane pair p + 1 (its s1), in the same order, and the two are added before the one fused multiply-add per group,
   so every token is the same. One 64-bit broadcast loads both code words and one load the 16 table floats of the two
   pairs. A variable left shift puts each lane's 4-bit code at bits 28..31, so the zero bit (code 8) is the sign bit,
   which vpmovd2m reads into a mask; that keeps a single shuffle-port uop (vpermps) per 16 lookups, against two for AVX2. */
static __attribute__((target("avx512f,avx512dq,avx2,fma"))) void rows8_avx512(const Mat* A, float* y, const float* T, int b0, int b1){
  const int G = A->C / 128;
  const __m512i sh = _mm512_setr_epi32(28, 28, 24, 24, 20, 20, 16, 16, 12, 12, 8, 8, 4, 4, 0, 0);
  const __m512i odd = _mm512_setr_epi32(0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8);   /* pair p + 1: table floats 8..15 */
  const __m512i unz = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
  const uint32_t* P = (const uint32_t*)A->W;
  for(int rb = b0; rb < b1; ++rb){
    __m256 acc = _mm256_setzero_ps();
    for(int g = 0; g < G; ++g){
      const uint32_t* pw = P + ((size_t)rb * G + g) * 64;
      const float* pt = T + (size_t)g * 64 * 8;
      __m512 s = _mm512_setzero_ps();
      for(int p = 0; p < 64; p += 2){
        uint64_t w2; memcpy(&w2, pw + p, 8);                         /* word p in the even lanes, word p + 1 in the odd */
        const __m512i x = _mm512_sllv_epi32(_mm512_set1_epi64((long long)w2), sh);
        const __mmask16 nz = (__mmask16)~_mm512_movepi32_mask(x);    /* code 8 (both weights zero) adds +0 */
        const __m512i idx = _mm512_xor_si512(_mm512_srli_epi32(x, 28), odd);
        s = _mm512_add_ps(s, _mm512_maskz_permutexvar_ps(nz, idx, _mm512_loadu_ps(pt + 8 * p)));
      }
      const __m512 u = _mm512_permutexvar_ps(unz, s);               /* s0 in the low 8 lanes, s1 in the high 8 */
      const __m256 s0 = _mm512_castps512_ps256(u), s1 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(u), 1));
      acc = _mm256_fmadd_ps(_mm256_add_ps(s0, s1), _mm256_loadu_ps(A->S + ((size_t)rb * G + g) * 8), acc);
    }
    _mm256_storeu_ps(y + rb * 8, acc);
  }
}
/* AVX without AVX2 (Sandy Bridge and Ivy Bridge, such as the Xeon E5-4640): 256-bit float operations, but the integer
   operations are 128-bit and there is no vpermps. vpermilps picks from 4 floats within each 128-bit half. The pair table
   is symmetric: entry c >= 4 is exactly -entry (7 - c) (x0 + x1 = -(-x0 - x1) and so on; round to nearest is symmetric),
   so entries 0..3, broadcast to both halves, and a sign flip cover all 8. The per-lane codes come from kc_avx_lut,
   indexed by one byte of the code word (2 rows): the vpermilps control (the entry in bits 0..1, the sign flip in bit 31)
   and an all-ones mask that zeroes code 8. The two sums of even and odd pairs and the scalar fmaf per group are those of
   the SSE4.1 kernel, so every token is the same. */
static uint32_t kc_avx_lut[256][4] __attribute__((aligned(16)));   /* control lane 2k, 2k + 1; mask lane 2k, 2k + 1 */
static void kc_avx_lut_init(void){
  for(int b = 0; b < 256; ++b)
    for(int j = 0; j < 2; ++j){
      const uint32_t n = ((uint32_t)b >> (4 * j)) & 15u;
      kc_avx_lut[b][j] = (n & 4u) ? ((7u - n) & 3u) | 0x80000000u : (n & 3u);   /* t[c] = -t[7 - c] for c >= 4 */
      kc_avx_lut[b][2 + j] = (n & 8u) ? 0u : 0xffffffffu;
    }
}
static __attribute__((target("avx"))) void rows8_avx(const Mat* A, float* y, const float* T, int b0, int b1){
  const int G = A->C / 128;
  const __m256 sgn = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
  const uint32_t* P = (const uint32_t*)A->W;
  for(int rb = b0; rb < b1; ++rb){
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for(int g = 0; g < G; ++g){
      const uint32_t* pw = P + ((size_t)rb * G + g) * 64;
      const float* pt = T + (size_t)g * 64 * 8;
      __m256 s0 = _mm256_setzero_ps(), s1 = s0;
#define KC_AVX(WP, TP, S) do { \
        const uint8_t* wb_ = (const uint8_t*)(WP); \
        const __m128i l0 = _mm_load_si128((const __m128i*)kc_avx_lut[wb_[0]]); \
        const __m128i l1 = _mm_load_si128((const __m128i*)kc_avx_lut[wb_[1]]); \
        const __m128i l2 = _mm_load_si128((const __m128i*)kc_avx_lut[wb_[2]]); \
        const __m128i l3 = _mm_load_si128((const __m128i*)kc_avx_lut[wb_[3]]); \
        const __m256 c = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_castsi128_ps(_mm_unpacklo_epi64(l0, l1))), \
                                              _mm_castsi128_ps(_mm_unpacklo_epi64(l2, l3)), 1); \
        const __m256 k = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_castsi128_ps(_mm_unpackhi_epi64(l0, l1))), \
                                              _mm_castsi128_ps(_mm_unpackhi_epi64(l2, l3)), 1); \
        const __m256i ci = _mm256_castps_si256(c); \
        const __m256 v = _mm256_xor_ps(_mm256_permutevar_ps(_mm256_broadcast_ps((const __m128*)(TP)), ci), \
                                       _mm256_and_ps(c, sgn)); \
        S = _mm256_add_ps(S, _mm256_and_ps(v, k)); } while(0)
      for(int p = 0; p < 64; p += 2){ KC_AVX(pw + p, pt + 8 * p, s0); KC_AVX(pw + p + 1, pt + 8 * p + 8, s1); }
#undef KC_AVX
      float sum[8]; _mm256_storeu_ps(sum, _mm256_add_ps(s0, s1));
      const float* S = A->S + ((size_t)rb * G + g) * 8;
      for(int l = 0; l < 8; ++l) acc[l] = fmaf(sum[l], S[l], acc[l]);
    }
    for(int l = 0; l < 8; ++l) y[rb * 8 + l] = acc[l];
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

#ifdef KC_Q2
/* ------------------------------------------------------------------------------------------- AArch64 q2 GEMV
   Layout (kindi/cpu.py:q2codes): per (8-row block, 128-column group) 256 bytes = 8 column chunks k of 16 columns, each
   two 16-byte vectors (rows 0-3, rows 4-7). Byte 4i+j of a vector holds, in bits 2s..2s+1, the weight + 1 (0, 1, 2) of
   row i, column 16k + 4s + j: one AND/shift gives the int8 operand of an sdot whose lanes are 4 rows x 4 columns and
   whose activation operand is lane s of the 16 int8 inputs of chunk k. The input is quantised per 128-column group
   (d = max|x| / 127, round to nearest even); the +1 offset is removed with the group's input sum. Per group and row:
   y += (float)(sum_w x_q) * (S * d), one fused multiply-add, the same order in every kernel, so all give the same bits. */
static void q2_quant(const float* x, int8_t* xq, float* dx, int32_t* xs, int g0, int g1){
  for(int g = g0; g < g1; ++g){
    const float* v = x + (size_t)g * 128;
#if defined(__aarch64__)
    /* Four independent maximum chains. Keep the scalar scale calculation and
       nearbyint's active rounding mode, including halfway cases. */
    float32x4_t m0 = vdupq_n_f32(0), m1 = m0, m2 = m0, m3 = m0;
    for(int j = 0; j < 128; j += 16){
      m0 = vmaxnmq_f32(m0, vabsq_f32(vld1q_f32(v + j)));
      m1 = vmaxnmq_f32(m1, vabsq_f32(vld1q_f32(v + j + 4)));
      m2 = vmaxnmq_f32(m2, vabsq_f32(vld1q_f32(v + j + 8)));
      m3 = vmaxnmq_f32(m3, vabsq_f32(vld1q_f32(v + j + 12)));
    }
    const float a = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    const float id = a > 0.0f ? 127.0f / a : 0.0f;
    int16x8_t sums = vdupq_n_s16(0);
    for(int j = 0; j < 128; j += 16){
      int16x4_t half[4];
      for(int k = 0; k < 4; ++k){
        const float32x4_t scaled = vmulq_n_f32(vld1q_f32(v + j + 4*k), id);
        half[k] = vmovn_s32(vcvtq_s32_f32(vrndiq_f32(scaled)));
      }
      const int16x8_t lo = vcombine_s16(half[0], half[1]), hi = vcombine_s16(half[2], half[3]);
      vst1q_s8(xq + (size_t)g * 128 + j, vcombine_s8(vmovn_s16(lo), vmovn_s16(hi)));
      /* A directed rounding mode can give 128. Sum before narrowing, as in C. */
      sums = vaddq_s16(sums, vaddq_s16(lo, hi));
    }
    dx[g] = a / 127.0f;
    xs[g] = vaddlvq_s16(sums);
#else
    float a = 0.0f;
    for(int j = 0; j < 128; ++j){ const float f = fabsf(v[j]); a = f > a ? f : a; }
    const float d = a / 127.0f, id = a > 0.0f ? 127.0f / a : 0.0f;
    int32_t sum = 0;
    for(int j = 0; j < 128; ++j){ const int q = (int)nearbyintf(v[j] * id); xq[(size_t)g * 128 + j] = (int8_t)q; sum += q; }
    dx[g] = d; xs[g] = sum;
#endif
  }
}
static void rows8_q2_c(const Mat* A, float* y, const int8_t* xq, const float* dx, const int32_t* xs, int b0, int b1){
  const int G = A->C / 128;
  for(int rb = b0; rb < b1; ++rb){
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for(int g = 0; g < G; ++g){
      const uint8_t* w = A->W + ((size_t)rb * G + g) * 256;
      const int8_t* x = xq + (size_t)g * 128;
      const float* S = A->S + ((size_t)rb * G + g) * 8;
      for(int l = 0; l < 8; ++l){
        const int h = l >> 2, i = l & 3;
        int32_t sum = 0;
        for(int k = 0; k < 8; ++k)
          for(int s = 0; s < 4; ++s)
            for(int j = 0; j < 4; ++j)
              sum += (int32_t)((w[32 * k + 16 * h + 4 * i + j] >> (2 * s)) & 3) * x[16 * k + 4 * s + j];
        acc[l] = fmaf((float)(sum - xs[g]), S[l] * dx[g], acc[l]);
      }
    }
    for(int l = 0; l < 8; ++l) y[rb * 8 + l] = acc[l];
  }
}
#if defined(__ARM_FEATURE_DOTPROD)
static void rows8_q2_sdot(const Mat* A, float* y, const int8_t* xq, const float* dx, const int32_t* xs, int b0, int b1){
  const int G = A->C / 128;
  const uint8x16_t m3 = vdupq_n_u8(3), m12 = vdupq_n_u8(12), m48 = vdupq_n_u8(48);
#define Q2S(v) vreinterpretq_s8_u8(v)
  for(int rb = b0; rb < b1; ++rb){
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0;
    const uint8_t* w = A->W + (size_t)rb * G * 256;
    const float* S = A->S + (size_t)rb * G * 8;
    for(int g = 0; g < G; ++g, w += 256, S += 8){
      /* one accumulator per (plane, row half): 8 independent sdot chains; planes 1 and 2 are masked in place (4u, 16u)
         and their exact multiples of 4 and 16 shifted out after the group */
      int32x4_t c0 = vdupq_n_s32(0), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0;
      const int8_t* x = xq + (size_t)g * 128;
      __builtin_prefetch(w + 256 * 4);
      /* unrolled by 2 only: gcc 11 fully unrolled this loop, regrouped it by plane (8 dependent sdots per accumulator) and
         spilled; two chunks per iteration keep 8 independent chains (+16% on a Cortex-A76) */
      #pragma GCC unroll 2
      for(int k = 0; k < 8; ++k){
        const int8x16_t xv = vld1q_s8(x + 16 * k);
        const uint8x16_t p0 = vld1q_u8(w + 32 * k), p1 = vld1q_u8(w + 32 * k + 16);
        c0 = vdotq_laneq_s32(c0, Q2S(vandq_u8(p0, m3)), xv, 0);
        c1 = vdotq_laneq_s32(c1, Q2S(vandq_u8(p1, m3)), xv, 0);
        c2 = vdotq_laneq_s32(c2, Q2S(vandq_u8(p0, m12)), xv, 1);
        c3 = vdotq_laneq_s32(c3, Q2S(vandq_u8(p1, m12)), xv, 1);
        c4 = vdotq_laneq_s32(c4, Q2S(vandq_u8(p0, m48)), xv, 2);
        c5 = vdotq_laneq_s32(c5, Q2S(vandq_u8(p1, m48)), xv, 2);
        c6 = vdotq_laneq_s32(c6, Q2S(vshrq_n_u8(p0, 6)), xv, 3);
        c7 = vdotq_laneq_s32(c7, Q2S(vshrq_n_u8(p1, 6)), xv, 3);
      }
      c0 = vaddq_s32(vaddq_s32(c0, c6), vaddq_s32(vshrq_n_s32(c2, 2), vshrq_n_s32(c4, 4)));
      c1 = vaddq_s32(vaddq_s32(c1, c7), vaddq_s32(vshrq_n_s32(c3, 2), vshrq_n_s32(c5, 4)));
      const int32x4_t o = vdupq_n_s32(xs[g]);
      const float32x4_t d = vdupq_n_f32(dx[g]);
      a0 = vfmaq_f32(a0, vcvtq_f32_s32(vsubq_s32(c0, o)), vmulq_f32(vld1q_f32(S), d));
      a1 = vfmaq_f32(a1, vcvtq_f32_s32(vsubq_s32(c1, o)), vmulq_f32(vld1q_f32(S + 4), d));
    }
    vst1q_f32(y + rb * 8, a0);
    vst1q_f32(y + rb * 8 + 4, a1);
  }
#undef Q2S
}
#endif
/* M tokens at once (prompt reading): xq [M][C], dx/xs [M][C/128], Y [M][ldY] (rows of block rb at Y + rb*8).
   The weights of a 16-column chunk are decoded once per 4-token tile (planes to 0..2, one accumulator per row half),
   so a token costs about one sdot per 16 weights against two vector ops in the GEMV. Integer sums are exact and the
   float update per (token, group, row) is the GEMV's, so every token's row equals rows8_q2_* bit for bit. */
#if defined(__ARM_FEATURE_DOTPROD)
static inline __attribute__((always_inline)) void q2_tile_sdot(
    const Mat* A, float* Y, int ldY, const int8_t* xq, const float* dx, const int32_t* xs, int rb, int t0, int nt){
  const int G = A->C / 128, C = A->C;
  const uint8x16_t m3 = vdupq_n_u8(3);
  const uint8_t* w0 = A->W + (size_t)rb * G * 256;
  const float* S0 = A->S + (size_t)rb * G * 8;
  /* Accumulate the 4-token by 8-row tile across groups before writing Y. */
  float32x4_t acc[4][2] = {0};
  for(int g = 0; g < G; ++g){
    const uint8_t* w = w0 + (size_t)g * 256;
    int32x4_t c[4][2];
    for(int i = 0; i < 4; ++i){ c[i][0] = vdupq_n_s32(0); c[i][1] = c[i][0]; }
    for(int k = 0; k < 8; ++k){
      const uint8x16_t p0 = vld1q_u8(w + 32 * k), p1 = vld1q_u8(w + 32 * k + 16);
      const int8x16_t a0 = vreinterpretq_s8_u8(vandq_u8(p0, m3)), a1 = vreinterpretq_s8_u8(vandq_u8(p1, m3));
      const int8x16_t b0v = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p0, 2), m3)), b1v = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p1, 2), m3));
      const int8x16_t e0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p0, 4), m3)), e1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(p1, 4), m3));
      const int8x16_t f0 = vreinterpretq_s8_u8(vshrq_n_u8(p0, 6)), f1 = vreinterpretq_s8_u8(vshrq_n_u8(p1, 6));
      for(int i = 0; i < nt; ++i){
        const int8x16_t xv = vld1q_s8(xq + (size_t)(t0 + i) * C + g * 128 + 16 * k);
        c[i][0] = vdotq_laneq_s32(c[i][0], a0, xv, 0);
        c[i][1] = vdotq_laneq_s32(c[i][1], a1, xv, 0);
        c[i][0] = vdotq_laneq_s32(c[i][0], b0v, xv, 1);
        c[i][1] = vdotq_laneq_s32(c[i][1], b1v, xv, 1);
        c[i][0] = vdotq_laneq_s32(c[i][0], e0, xv, 2);
        c[i][1] = vdotq_laneq_s32(c[i][1], e1, xv, 2);
        c[i][0] = vdotq_laneq_s32(c[i][0], f0, xv, 3);
        c[i][1] = vdotq_laneq_s32(c[i][1], f1, xv, 3);
      }
    }
    const float32x4_t s0 = vld1q_f32(S0 + (size_t)g * 8), s1 = vld1q_f32(S0 + (size_t)g * 8 + 4);
    for(int i = 0; i < nt; ++i){
      const int t = t0 + i;
      const int32x4_t o = vdupq_n_s32(xs[(size_t)t * G + g]);
      const float32x4_t d = vdupq_n_f32(dx[(size_t)t * G + g]);
      acc[i][0] = vfmaq_f32(acc[i][0], vcvtq_f32_s32(vsubq_s32(c[i][0], o)), vmulq_f32(s0, d));
      acc[i][1] = vfmaq_f32(acc[i][1], vcvtq_f32_s32(vsubq_s32(c[i][1], o)), vmulq_f32(s1, d));
    }
  }
  for(int i = 0; i < nt; ++i){
    float* y = Y + (size_t)(t0 + i) * ldY + rb * 8;
    vst1q_f32(y, acc[i][0]);
    vst1q_f32(y + 4, acc[i][1]);
  }
}
static void gemm_q2_sdot(const Mat* A, float* Y, int ldY, const int8_t* xq, const float* dx, const int32_t* xs, int M,
                         int b0, int b1){
  for(int rb = b0; rb < b1; ++rb){
    int t = 0;
    for(; t <= M - 4; t += 4) q2_tile_sdot(A, Y, ldY, xq, dx, xs, rb, t, 4);
    if(t < M) q2_tile_sdot(A, Y, ldY, xq, dx, xs, rb, t, M - t);
  }
}
#endif
/* the plain C batched kernel: rows8_q2_c per token */
static void gemm_q2_c(const Mat* A, float* Y, int ldY, const int8_t* xq, const float* dx, const int32_t* xs, int M,
                      int b0, int b1){
  const int G = A->C / 128;
  for(int t = 0; t < M; ++t){
    float tmp[8];
    for(int rb = b0; rb < b1; ++rb){
      Mat one = *A; one.W = A->W + (size_t)rb * G * 256; one.S = A->S + (size_t)rb * G * 8; one.R = 8;
      rows8_q2_c(&one, tmp, xq + (size_t)t * A->C, dx + (size_t)t * G, xs + (size_t)t * G, 0, 1);
      memcpy(Y + (size_t)t * ldY + rb * 8, tmp, sizeof tmp);
    }
  }
}
/* ------------------------------------------------------------------------------------------- AArch64 q5 (compact)
   The large models (Bonsai 2.5 27B on an 8 GB board) keep 5 weights per byte: per (8-row block, 128-column group)
   13 vectors of 16 bytes (208 B, 1.625 bits a weight, against 256 B in q2). The 64 sdot operands of q2 (o = 8k + 4h + s:
   column chunk k, row half h, lane group s; byte 4i+j = row 4h+i, column 16k+4s+j) are numbered o = 5v + p: vector v,
   plane p. A byte holds b = ceil(256 u / 243), u = sum_p t_p 3^(4-p) (t = weight + 1); plane p is
   floor(3 ((b 3^p) mod 256) / 256) = [q >= 86] + [q >= 171], exact for all 243 values (kindi/cpu.py q5codes). The
   compares give -t, so the integer sum is -(sum t x) and the weights' sum is -that - xs: the same integers as q2 and
   the same float update, so q5 and q2 give the same bits. */
typedef void (*rows8q5_fn)(const Mat*, float*, const int8_t*, const float*, const int32_t*, int, int);
#if defined(__ARM_FEATURE_DOTPROD)
#define Q5_CONST const uint8x16_t M1 = vdupq_n_u8(3), M2 = vdupq_n_u8(9), M3 = vdupq_n_u8(27), M4 = vdupq_n_u8(81), \
                                  T1 = vdupq_n_u8(86), T2 = vdupq_n_u8(171)
static void rows8_q5_sdot(const Mat* A, float* y, const int8_t* xq, const float* dx, const int32_t* xs, int b0, int b1){
  const int G = A->C / 128;
  Q5_CONST;
  for(int rb = b0; rb < b1; ++rb){
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0;
    const uint8_t* w = A->W + (size_t)rb * G * 208;
    const __fp16* S = (const __fp16*)A->S + (size_t)rb * G * 8;     /* q5 scales are fp16 (the pack's own values) */
    for(int g = 0; g < G; ++g, w += 208, S += 8){
      const int8_t* x = xq + (size_t)g * 128;
      const int8x16_t x0 = vld1q_s8(x), x1 = vld1q_s8(x + 16), x2 = vld1q_s8(x + 32), x3 = vld1q_s8(x + 48),
                      x4 = vld1q_s8(x + 64), x5 = vld1q_s8(x + 80), x6 = vld1q_s8(x + 96), x7 = vld1q_s8(x + 112);
      int32x4_t c0 = vdupq_n_s32(0), c1 = c0, c2 = c0, c3 = c0;
      __builtin_prefetch(w + 208 * 4);
      { const uint8x16_t b = vld1q_u8(w + 0);
        { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x0, 0); }
        { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x0, 1); }
        { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x0, 2); }
        { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x0, 3); }
        { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x0, 0); }
      }
      { const uint8x16_t b = vld1q_u8(w + 16);
        { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x0, 1); }
        { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x0, 2); }
        { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x0, 3); }
        { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x1, 0); }
        { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x1, 1); }
      }
      { const uint8x16_t b = vld1q_u8(w + 32);
        { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x1, 2); }
        { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x1, 3); }
        { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x1, 0); }
        { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x1, 1); }
        { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x1, 2); }
      }
      { const uint8x16_t b = vld1q_u8(w + 48);
        { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x1, 3); }
        { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x2, 0); }
        { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x2, 1); }
        { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x2, 2); }
        { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x2, 3); }
      }
      { const uint8x16_t b = vld1q_u8(w + 64);
        { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x2, 0); }
        { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x2, 1); }
        { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x2, 2); }
        { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x2, 3); }
        { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x3, 0); }
      }
      { const uint8x16_t b = vld1q_u8(w + 80);
        { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x3, 1); }
        { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x3, 2); }
        { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x3, 3); }
        { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x3, 0); }
        { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x3, 1); }
      }
      { const uint8x16_t b = vld1q_u8(w + 96);
        { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x3, 2); }
        { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x3, 3); }
        { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x4, 0); }
        { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x4, 1); }
        { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x4, 2); }
      }
      { const uint8x16_t b = vld1q_u8(w + 112);
        { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x4, 3); }
        { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x4, 0); }
        { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x4, 1); }
        { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x4, 2); }
        { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x4, 3); }
      }
      { const uint8x16_t b = vld1q_u8(w + 128);
        { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x5, 0); }
        { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x5, 1); }
        { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x5, 2); }
        { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x5, 3); }
        { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x5, 0); }
      }
      { const uint8x16_t b = vld1q_u8(w + 144);
        { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x5, 1); }
        { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x5, 2); }
        { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x5, 3); }
        { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x6, 0); }
        { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x6, 1); }
      }
      { const uint8x16_t b = vld1q_u8(w + 160);
        { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x6, 2); }
        { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c0 = vdotq_laneq_s32(c0, t, x6, 3); }
        { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x6, 0); }
        { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x6, 1); }
        { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x6, 2); }
      }
      { const uint8x16_t b = vld1q_u8(w + 176);
        { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c2 = vdotq_laneq_s32(c2, t, x6, 3); }
        { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x7, 0); }
        { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x7, 1); }
        { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x7, 2); }
        { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c1 = vdotq_laneq_s32(c1, t, x7, 3); }
      }
      { const uint8x16_t b = vld1q_u8(w + 192);
        { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x7, 0); }
        { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x7, 1); }
        { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x7, 2); }
        { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
          c3 = vdotq_laneq_s32(c3, t, x7, 3); }
      }
      const int32x4_t o = vdupq_n_s32(xs[g]);
      const float32x4_t d = vdupq_n_f32(dx[g]);
      a0 = vfmaq_f32(a0, vcvtq_f32_s32(vsubq_s32(vnegq_s32(vaddq_s32(c0, c1)), o)), vmulq_f32(vcvt_f32_f16(vld1_f16(S)), d));
      a1 = vfmaq_f32(a1, vcvtq_f32_s32(vsubq_s32(vnegq_s32(vaddq_s32(c2, c3)), o)), vmulq_f32(vcvt_f32_f16(vld1_f16(S + 4)), d));
    }
    vst1q_f32(y + rb * 8, a0);
    vst1q_f32(y + rb * 8 + 4, a1);
  }
}
static void gemm_q5_sdot(const Mat* A, float* Y, int ldY, const int8_t* xq, const float* dx, const int32_t* xs, int M,
                         int b0, int b1){
  const int G = A->C / 128, C = A->C;
  Q5_CONST;
  for(int rb = b0; rb < b1; ++rb){
    for(int t = 0; t < M; ++t){ vst1q_f32(Y + (size_t)t * ldY + rb * 8, vdupq_n_f32(0.0f)); vst1q_f32(Y + (size_t)t * ldY + rb * 8 + 4, vdupq_n_f32(0.0f)); }
    const uint8_t* w0 = A->W + (size_t)rb * G * 208;
    const __fp16* S0 = (const __fp16*)A->S + (size_t)rb * G * 8;
    for(int t0 = 0; t0 < M; t0 += 4){
      const int nt = M - t0 < 4 ? M - t0 : 4;
      for(int g = 0; g < G; ++g){
        const uint8_t* w = w0 + (size_t)g * 208;
        int32x4_t c[4][2];
        int8x16_t xv[4][8];
        for(int i = 0; i < 4; ++i){
          c[i][0] = vdupq_n_s32(0); c[i][1] = c[i][0];
          const int8_t* xr = xq + (size_t)(t0 + (i < nt ? i : 0)) * C + g * 128;
          for(int k = 0; k < 8; ++k) xv[i][k] = vld1q_s8(xr + 16 * k);
        }
#define Q5T(t, h, k, s) c[0][h] = vdotq_laneq_s32(c[0][h], t, xv[0][k], s); \
          if(nt > 1) c[1][h] = vdotq_laneq_s32(c[1][h], t, xv[1][k], s); \
          if(nt > 2) c[2][h] = vdotq_laneq_s32(c[2][h], t, xv[2][k], s); \
          if(nt > 3) c[3][h] = vdotq_laneq_s32(c[3][h], t, xv[3][k], s);
        { const uint8x16_t b = vld1q_u8(w + 0);
          { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 0, 0) }
          { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 0, 1) }
          { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 0, 2) }
          { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 0, 3) }
          { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 0, 0) }
        }
        { const uint8x16_t b = vld1q_u8(w + 16);
          { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 0, 1) }
          { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 0, 2) }
          { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 0, 3) }
          { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 1, 0) }
          { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 1, 1) }
        }
        { const uint8x16_t b = vld1q_u8(w + 32);
          { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 1, 2) }
          { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 1, 3) }
          { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 1, 0) }
          { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 1, 1) }
          { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 1, 2) }
        }
        { const uint8x16_t b = vld1q_u8(w + 48);
          { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 1, 3) }
          { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 2, 0) }
          { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 2, 1) }
          { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 2, 2) }
          { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 2, 3) }
        }
        { const uint8x16_t b = vld1q_u8(w + 64);
          { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 2, 0) }
          { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 2, 1) }
          { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 2, 2) }
          { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 2, 3) }
          { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 3, 0) }
        }
        { const uint8x16_t b = vld1q_u8(w + 80);
          { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 3, 1) }
          { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 3, 2) }
          { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 3, 3) }
          { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 3, 0) }
          { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 3, 1) }
        }
        { const uint8x16_t b = vld1q_u8(w + 96);
          { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 3, 2) }
          { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 3, 3) }
          { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 4, 0) }
          { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 4, 1) }
          { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 4, 2) }
        }
        { const uint8x16_t b = vld1q_u8(w + 112);
          { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 4, 3) }
          { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 4, 0) }
          { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 4, 1) }
          { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 4, 2) }
          { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 4, 3) }
        }
        { const uint8x16_t b = vld1q_u8(w + 128);
          { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 5, 0) }
          { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 5, 1) }
          { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 5, 2) }
          { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 5, 3) }
          { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 5, 0) }
        }
        { const uint8x16_t b = vld1q_u8(w + 144);
          { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 5, 1) }
          { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 5, 2) }
          { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 5, 3) }
          { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 6, 0) }
          { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 6, 1) }
        }
        { const uint8x16_t b = vld1q_u8(w + 160);
          { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 6, 2) }
          { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 6, 3) }
          { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 6, 0) }
          { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 6, 1) }
          { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 6, 2) }
        }
        { const uint8x16_t b = vld1q_u8(w + 176);
          { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 6, 3) }
          { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 7, 0) }
          { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 7, 1) }
          { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 7, 2) }
          { const uint8x16_t q = vmulq_u8(b, M4); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 0, 7, 3) }
        }
        { const uint8x16_t b = vld1q_u8(w + 192);
          { const uint8x16_t q = b; const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 7, 0) }
          { const uint8x16_t q = vmulq_u8(b, M1); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 7, 1) }
          { const uint8x16_t q = vmulq_u8(b, M2); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 7, 2) }
          { const uint8x16_t q = vmulq_u8(b, M3); const int8x16_t t = vreinterpretq_s8_u8(vaddq_u8(vcgeq_u8(q, T1), vcgeq_u8(q, T2)));
            Q5T(t, 1, 7, 3) }
        }
#undef Q5T
        const float32x4_t s0 = vcvt_f32_f16(vld1_f16(S0 + (size_t)g * 8)), s1 = vcvt_f32_f16(vld1_f16(S0 + (size_t)g * 8 + 4));
        for(int i = 0; i < nt; ++i){
          const int t = t0 + i;
          const int32x4_t o = vdupq_n_s32(xs[(size_t)t * G + g]);
          const float32x4_t d = vdupq_n_f32(dx[(size_t)t * G + g]);
          float* yy = Y + (size_t)t * ldY + rb * 8;
          vst1q_f32(yy, vfmaq_f32(vld1q_f32(yy), vcvtq_f32_s32(vsubq_s32(vnegq_s32(c[i][0]), o)), vmulq_f32(s0, d)));
          vst1q_f32(yy + 4, vfmaq_f32(vld1q_f32(yy + 4), vcvtq_f32_s32(vsubq_s32(vnegq_s32(c[i][1]), o)), vmulq_f32(s1, d)));
        }
      }
    }
  }
}
#endif
/* plain C q5: the trits per weight, then rows8_q2_c's order (test reference and the no-dotprod path) */
static inline int q5_trit(const uint8_t* w, int o, int lane){
  static const uint8_t P3[5] = {1, 3, 9, 27, 81};
  const uint8_t q = (uint8_t)(w[16 * (o / 5) + lane] * P3[o % 5]);
  return (q >= 86) + (q >= 171);
}
static void rows8_q5_c(const Mat* A, float* y, const int8_t* xq, const float* dx, const int32_t* xs, int b0, int b1){
  const int G = A->C / 128;
  for(int rb = b0; rb < b1; ++rb){
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for(int g = 0; g < G; ++g){
      const uint8_t* w = A->W + ((size_t)rb * G + g) * 208;
      const int8_t* x = xq + (size_t)g * 128;
      const __fp16* S = (const __fp16*)A->S + ((size_t)rb * G + g) * 8;
      for(int l = 0; l < 8; ++l){
        const int h = l >> 2, i = l & 3;
        int32_t sum = 0;
        for(int k = 0; k < 8; ++k)
          for(int s = 0; s < 4; ++s)
            for(int j = 0; j < 4; ++j)
              sum += q5_trit(w, 8 * k + 4 * h + s, 4 * i + j) * x[16 * k + 4 * s + j];
        acc[l] = fmaf((float)(sum - xs[g]), (float)S[l] * dx[g], acc[l]);
      }
    }
    for(int l = 0; l < 8; ++l) y[rb * 8 + l] = acc[l];
  }
}
static void gemm_q5_c(const Mat* A, float* Y, int ldY, const int8_t* xq, const float* dx, const int32_t* xs, int M,
                      int b0, int b1){
  const int G = A->C / 128;
  for(int t = 0; t < M; ++t){
    float tmp[8];
    for(int rb = b0; rb < b1; ++rb){
      Mat one = *A; one.W = A->W + (size_t)rb * G * 208; one.S = (const float*)((const __fp16*)A->S + (size_t)rb * G * 8); one.R = 8;
      rows8_q5_c(&one, tmp, xq + (size_t)t * A->C, dx + (size_t)t * G, xs + (size_t)t * G, 0, 1);
      memcpy(Y + (size_t)t * ldY + rb * 8, tmp, sizeof tmp);
    }
  }
}
typedef void (*gemmq_fn)(const Mat*, float*, int, const int8_t*, const float*, const int32_t*, int, int, int);
static gemmq_fn gemmq_impl = gemm_q2_c;
static rows8q5_fn rows8q5_impl = rows8_q5_c;
static gemmq_fn gemmq5_impl = gemm_q5_c;
typedef void (*rows8q_fn)(const Mat*, float*, const int8_t*, const float*, const int32_t*, int, int);
static rows8q_fn rows8q_impl = rows8_q2_c;
/* KINDI_CPU_KERNEL=sdot|scalar; sdot when the build has dotprod (ARMv8.2+, e.g. Cortex-A55/A76) */
static void q2_pick(const char* want){
#if defined(__ARM_FEATURE_DOTPROD)
  if(!want || !strcmp(want, "sdot")){ rows8q_impl = rows8_q2_sdot; gemmq_impl = gemm_q2_sdot; rows8q5_impl = rows8_q5_sdot;
                                      gemmq5_impl = gemm_q5_sdot; kc_kernel = "sdot"; return; }
#endif
  (void)want;
  rows8q_impl = rows8_q2_c; gemmq_impl = gemm_q2_c; rows8q5_impl = rows8_q5_c; gemmq5_impl = gemm_q5_c;
  kc_kernel = "q2-scalar";
}
#endif
/* The GEMV kernel for this CPU, picked at run time whatever tier was compiled (each kernel carries its own target
   attribute): AVX-512 (F, DQ), else AVX2 with FMA, else AVX, else SSE4.1, else NEON on AArch64, else plain C.
   KINDI_CPU_KERNEL=avx512|avx2|avx|sse41|neon|scalar picks one, for tests; kc_kernel_name() reports it. All of them give the
   same bits (one fused multiply-add per group). */
#ifdef KC_X86
/* CPUID and XGETBV directly (not __builtin_cpu_supports, whose __cpu_model needs compiler-rt under clang for MSVC):
   AVX counts only when the OS saves the YMM state */
static void kc_cpu(int* avx, int* avx2fma, int* sse41, int* avx512){
  unsigned a = 0, b = 0, c = 0, d = 0, xcr0 = 0;
  *avx = *avx2fma = *sse41 = *avx512 = 0;
  if(!__get_cpuid(1, &a, &b, &c, &d)) return;
  *sse41 = (c >> 19) & 1;
  const int fma = (c >> 12) & 1;
  if(((c >> 27) & 1) && ((c >> 28) & 1)){                          /* OSXSAVE and AVX */
    unsigned lo, hi; __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0)); (void)hi;
    *avx = (lo & 6u) == 6u;                                         /* XMM and YMM state enabled */
    xcr0 = lo;
  }
  if(*avx && __get_cpuid_max(0, 0) >= 7){
    __cpuid_count(7, 0, a, b, c, d);
    *avx2fma = ((b >> 5) & 1) && fma;
    /* AVX512F (bit 16) and DQ (bit 17), and the OS saves the opmask and ZMM state (XCR0 bits 5..7) */
    *avx512 = *avx2fma && ((b >> 16) & 1) && ((b >> 17) & 1) && (xcr0 & 0xe0u) == 0xe0u;
  }
}
#endif
static void kc_pick_kernel(void){
  const char* want = getenv("KINDI_CPU_KERNEL");
  if(want && !*want) want = NULL;                                     /* set but empty: as if unset */
#ifdef KC_X86
  int avx, avx2, sse41, avx512;
  kc_cpu(&avx, &avx2, &sse41, &avx512);
  if(avx512 && (!want || !strcmp(want, "avx512"))){ rows8_impl = rows8_avx512; kc_kernel = "avx512"; return; }
  if(avx2 && (!want || !strcmp(want, "avx2") || !strcmp(want, "avx512"))){ rows8_impl = rows8_avx2; kc_kernel = "avx2"; return; }
  if(avx && (!want || !strcmp(want, "avx") || !strcmp(want, "avx2") || !strcmp(want, "avx512"))){ kc_avx_lut_init(); rows8_impl = rows8_avx; kc_kernel = "avx"; return; }
  /* SSE4.1 only on a CPU that also has AVX (Sandy Bridge and later): on a Nehalem Xeon W3503 the SSE kernel took 1,129 s
     against 760 s for plain C on the same 3 prompts (pshufb and blendv are slow there), and on an AVX2 Xeon D-1541 (SSE forced) 30.6 s
     against 57 s. KINDI_CPU_KERNEL=sse41 forces it anyway. */
  if(sse41 && (want ? (!strcmp(want, "sse41") || !strcmp(want, "avx2") || !strcmp(want, "avx512")) : avx)){ rows8_impl = rows8_sse41; kc_kernel = "sse41"; return; }
#endif
#ifdef KC_Q2
  q2_pick(want);
  return;
#endif
#ifdef KC_NEON
  if(!want || !strcmp(want, "neon")){ rows8_impl = rows8_neon; kc_kernel = "neon"; return; }
#endif
  rows8_impl = rows8_scalar; kc_kernel = "scalar";
}
static void rows8(const Mat* A, float* y, const float* T, int b0, int b1){ rows8_impl(A, y, T, b0, b1); }
KC_API const char* kc_kernel_name(void){ return kc_kernel; }
/* the AVX2 kernels (prompt and attention fast paths) also run on a CPU whose GEMV kernel is the AVX-512 one */
static int kc_avx2_class(void){ return !strcmp(kc_kernel, "avx2") || !strcmp(kc_kernel, "avx512"); }

/* ------------------------------------------------------------------------------------------- LUT8 (1.0 R1, default with AVX2)
   A table-lookup GEMV with int8 tables (KINDI_CPU_LUT8=1; AVX2; not the output head, which stays exact). Per group of
   128 columns the input is quantized to int7 (scale = max |x| / 63), so each pair's 9 sums (-x0-x1 .. x0+x1, and 0
   for code 8) fit in int8, and one pshufb looks up the same pair for 32 rows at once (the fp32 kernel: one vpermps
   for 8 rows). The 32 rows are the 4 consecutive 8-row blocks of the packed layout (no repack: the 4 u32 words of a
   pair hold 32 nibbles). Sums over the 64 pairs of a group are int16 (|sum| <= 64 * 126), then one fused
   multiply-add per group in fp32 with the block scale and the group's input scale. The input rounding changes the
   bits, so a reply can take the other token at a near tie; gated with kindi verify (the shipped references). */
static int lut8_on = -1;
static int lut8_enabled(void){
  /* opt-in (KINDI_CPU_LUT8=1): 1.38x / 1.54x write on Bonsai 2B / 4B (Xeon D-1541), but kindi verify is not stable
     with it: with batched prompt reading the 4B misses at a 0.045 gap, with 32-column scales both packs miss (teacher-
     forced top-1 vs the exact kernel: 99.0% on 2B and 4B, every position with an exact gap over 0.1 agrees) */
  if(lut8_on < 0){ const char* e = getenv("KINDI_CPU_LUT8"); lut8_on = (e && !strcmp(e, "1") && kc_avx2_class()) ? 1 : 0; }
  return lut8_on;
}
/* groups [g0, g1): int8 tables (16 bytes a pair) at Tb, the input scale of each group at Sx */
static void lut8_tables(const float* x, int8_t* Tb, float* Sx, int g0, int g1){
  for(int g = g0; g < g1; ++g){
    const float* xg = x + (size_t)g * 128;
    float inv = 1.f;
    for(int p = 0; p < 64; ++p){
      if(!(p & 15)){                              /* a scale per 32 columns (16 pairs); KINDI_CPU_LUT8_G=128: per 128 */
        static int g128 = -1;
        if(g128 < 0){ const char* e = getenv("KINDI_CPU_LUT8_G"); g128 = e && !strcmp(e, "128"); }
        float mx = 0.f;
        const int i0 = g128 ? 0 : 2 * p, i1 = g128 ? 128 : 2 * p + 32;
        for(int i = i0; i < i1; ++i){ const float a = fabsf(xg[i]); if(a > mx) mx = a; }
        const float sc = mx > 0.f ? mx / 63.f : 1.f;
        inv = 1.f / sc;
        Sx[g * 4 + p / 16] = sc;
      }
      const int x0 = (int)lrintf(xg[2 * p] * inv), x1 = (int)lrintf(xg[2 * p + 1] * inv);
      int8_t* t = Tb + ((size_t)g * 64 + p) * 16;
      t[0] = (int8_t)(-x0 - x1); t[1] = (int8_t)(-x1); t[2] = (int8_t)(x0 - x1); t[3] = (int8_t)(-x0);
      t[4] = (int8_t)x0; t[5] = (int8_t)(-x0 + x1); t[6] = (int8_t)x1; t[7] = (int8_t)(x0 + x1);
      for(int k = 8; k < 16; ++k) t[k] = 0;                         /* code 8: zero */
    }
  }
}
#ifdef KC_X86
/* 32-row units [q0, q1) (unit q = 8-row blocks 4q .. 4q+3) */
static __attribute__((target("avx2,fma"))) void rows32_lut8(const Mat* A, float* y, const int8_t* Tb, const float* Sx,
                                                            int q0, int q1){
  const int G = A->C / 128;
  const uint32_t* P = (const uint32_t*)A->W;
  const __m128i m4 = _mm_set1_epi8(15);
  for(int q = q0; q < q1; ++q){
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for(int g = 0; g < G; ++g){
      const uint32_t* w0 = P + ((size_t)(4 * q + 0) * G + g) * 64;
      const uint32_t* w1 = P + ((size_t)(4 * q + 1) * G + g) * 64;
      const uint32_t* w2 = P + ((size_t)(4 * q + 2) * G + g) * 64;
      const uint32_t* w3 = P + ((size_t)(4 * q + 3) * G + g) * 64;
      const int8_t* tg = Tb + (size_t)g * 64 * 16;
      __m256i s_lo = _mm256_setzero_si256(), s_hi = _mm256_setzero_si256();
      __m256 F[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
      const __m256i m4v = _mm256_set1_epi8(15);
      for(int p = 0; p < 64; p += 8){
        /* the 8 pairs' words of the 4 blocks, transposed: u_k lane 0 = pair p+k of blocks 0..3, lane 1 = pair p+4+k */
        const __m256i A0 = _mm256_loadu_si256((const __m256i*)(w0 + p)), A1 = _mm256_loadu_si256((const __m256i*)(w1 + p));
        const __m256i A2 = _mm256_loadu_si256((const __m256i*)(w2 + p)), A3 = _mm256_loadu_si256((const __m256i*)(w3 + p));
        const __m256i t0 = _mm256_unpacklo_epi32(A0, A1), t1 = _mm256_unpackhi_epi32(A0, A1);
        const __m256i t2 = _mm256_unpacklo_epi32(A2, A3), t3 = _mm256_unpackhi_epi32(A2, A3);
        const __m256i u[4] = {_mm256_unpacklo_epi64(t0, t2), _mm256_unpackhi_epi64(t0, t2),
                              _mm256_unpacklo_epi64(t1, t3), _mm256_unpackhi_epi64(t1, t3)};
        for(int k = 0; k < 4; ++k){
          /* the 4 + k table in the high lane, k in the low lane (= _mm256_loadu2_m128i, which gcc before 10 lacks:
             the CUDA image's gcc 7 could not build the CPU engine) */
          const __m256i t = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(tg + (p + k) * 16))),
                                                    _mm_loadu_si128((const __m128i*)(tg + (p + 4 + k) * 16)), 1);
          const __m256i L = _mm256_shuffle_epi8(t, _mm256_and_si256(u[k], m4v));                     /* even rows */
          const __m256i H = _mm256_shuffle_epi8(t, _mm256_and_si256(_mm256_srli_epi16(u[k], 4), m4v)); /* odd rows */
          s_lo = _mm256_add_epi16(s_lo, _mm256_add_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(L)),
                                                         _mm256_cvtepi8_epi16(_mm256_extracti128_si256(L, 1))));
          s_hi = _mm256_add_epi16(s_hi, _mm256_add_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(H)),
                                                         _mm256_cvtepi8_epi16(_mm256_extracti128_si256(H, 1))));
        }
        if((p & 15) == 8){                        /* the end of a 32-column chunk: its input scale */
          const __m256 xs = _mm256_set1_ps(Sx[g * 4 + p / 16]);
          F[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s_lo))), xs, F[0]);
          F[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s_lo, 1))), xs, F[1]);
          F[2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(s_hi))), xs, F[2]);
          F[3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(s_hi, 1))), xs, F[3]);
          s_lo = s_hi = _mm256_setzero_si256();
        }
      }
      /* lo: low nibbles, j = 0..15 -> block j/4, row 2 (j%4); hi: high nibbles -> row 2 (j%4) + 1 */
      float lo[16], hi[16];
      _mm256_storeu_ps(lo, F[0]); _mm256_storeu_ps(lo + 8, F[1]);
      _mm256_storeu_ps(hi, F[2]); _mm256_storeu_ps(hi + 8, F[3]);
      for(int b = 0; b < 4; ++b){
        float r[8];
        for(int j = 0; j < 4; ++j){ r[2 * j] = lo[4 * b + j]; r[2 * j + 1] = hi[4 * b + j]; }
        const __m256 S = _mm256_loadu_ps(A->S + ((size_t)(4 * q + b) * G + g) * 8);
        acc[b] = _mm256_fmadd_ps(_mm256_loadu_ps(r), S, acc[b]);
      }
    }
    for(int b = 0; b < 4; ++b) _mm256_storeu_ps(y + (size_t)(4 * q + b) * 8, acc[b]);
  }
}
#endif

/* inside the parallel region: up to 3 matrices with the same input; the threads build the pair tables, then split
   the concatenated rows in 8-row blocks; ends in a barrier */
static void gemv(Model* m, int n, const Mat* const* A, float* const* y, const float* x){
  const int prev = t_cur; TS(2);
  int a, b;
#ifdef KC_X86
  int lut = lut8_enabled() && A[0] != &m->head;
  for(int i = 0; lut && i < n; ++i) if(A[i]->R % 32 || A[i]->C % 128) lut = 0;
  if(lut){
    int8_t* Tb = (int8_t*)m->T;
    float* Sx = (float*)(Tb + (size_t)A[0]->C * 8);
    span(A[0]->C / 128, &a, &b);
    lut8_tables(x, Tb, Sx, a, b);                 /* (Sx: a scale per 32 columns) */
    #pragma omp barrier
    long long Ut = 0;
    for(int i = 0; i < n; ++i) Ut += A[i]->R / 32;
    int a0, a1;
    span(Ut, &a0, &a1);
    int base = 0;
    for(int i = 0; i < n; ++i){
      const int U = A[i]->R / 32;
      const int u0 = a0 > base ? a0 - base : 0, u1 = (a1 - base) < U ? (a1 - base) : U;
      base += U;
      if(u1 > u0) rows32_lut8(A[i], y[i], Tb, Sx, u0, u1);
    }
    #pragma omp barrier
    TS(prev);
    return;
  }
#endif
#ifdef KC_Q2
  const int C = A[0]->C;
  int8_t* xq = (int8_t*)m->T;                                   /* T holds 4 C floats: C int8, C/128 scales and sums */
  float* dx = m->T + C / 4;
  int32_t* xs = (int32_t*)(dx + C / 128);
  span(C / 128, &a, &b);
  q2_quant(x, xq, dx, xs, a, b);
#else
  span(A[0]->C / 2, &a, &b);
  pair_tables(x, m->T, a, b);
#endif
  #pragma omp barrier
  long long Ut = 0;
  for(int i = 0; i < n; ++i) Ut += A[i]->R / 8;
  int a0, a1;
  wspan(Ut, &a0, &a1);
  int base = 0;
  for(int i = 0; i < n; ++i){
    const int U = A[i]->R / 8;
    const int u0 = a0 > base ? a0 - base : 0, u1 = (a1 - base) < U ? (a1 - base) : U;
    base += U;
#ifdef KC_Q2
    if(u1 > u0) (A[i]->fmt ? rows8q5_impl : rows8q_impl)(A[i], y[i], xq, dx, xs, u0, u1);
#else
    if(u1 > u0) rows8(A[i], y[i], m->T, u0, u1);
#endif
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
/* SiLU over arrays, shared by the token and prompt paths (so they keep the same bits). On AArch64 4 lanes with a
   polynomial exp (2^n e^r, degree-6 Taylor on |r| <= ln2/2, about 2e-7 relative) and a true division: the scalar
   expf per value was about 1 ms a token of a 4B prompt's conv. */
#if defined(__aarch64__)
static inline float32x4_t exp_v(float32x4_t x){
  x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
  const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
  float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
  r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
  float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
  return vmulq_f32(p, vreinterpretq_f32_s32(e));
}
static inline float32x4_t silu_v(float32x4_t x){ return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), exp_v(vnegq_f32(x)))); }
#endif
/* out[i] = silu(g[i]) * u[i] for i in [a, b) */
static inline void silu_mul(float* out, const float* g, const float* u, int a, int b){
  int i = a;
#if defined(__aarch64__)
  for(; i + 4 <= b; i += 4) vst1q_f32(out + i, vmulq_f32(silu_v(vld1q_f32(g + i)), vld1q_f32(u + i)));
  for(; i < b; ++i) out[i] = vgetq_lane_f32(silu_v(vdupq_n_f32(g[i])), 0) * u[i];
#else
  for(; i < b; ++i) out[i] = silu(g[i]) * u[i];
#endif
}
/* the causal conv of channels [a, b) for one token: state cv [3][CC], taps w [CC][4], new input in, SiLU output out */
static inline void conv_silu(float* cv, const float* w, const float* in, float* out, int CC, int a, int b){
  int c = a;
#if defined(__aarch64__)
  for(; c + 4 <= b; c += 4){
    const float32x4_t c0 = vld1q_f32(cv + c), c1 = vld1q_f32(cv + CC + c), c2 = vld1q_f32(cv + 2 * CC + c), nw = vld1q_f32(in + c);
    const float32x4x4_t t = vld4q_f32(w + 4 * c);
    float32x4_t o = vmulq_f32(c0, t.val[0]);
    o = vfmaq_f32(o, c1, t.val[1]); o = vfmaq_f32(o, c2, t.val[2]); o = vfmaq_f32(o, nw, t.val[3]);
    vst1q_f32(cv + c, c1); vst1q_f32(cv + CC + c, c2); vst1q_f32(cv + 2 * CC + c, nw);
    vst1q_f32(out + c, silu_v(o));
  }
  for(; c < b; ++c){
    const float c0 = cv[c], c1 = cv[CC + c], c2 = cv[2 * CC + c], nw = in[c];
    float o = c0 * w[4 * c]; o = fmaf(c1, w[4 * c + 1], o); o = fmaf(c2, w[4 * c + 2], o); o = fmaf(nw, w[4 * c + 3], o);
    cv[c] = c1; cv[CC + c] = c2; cv[2 * CC + c] = nw;
    out[c] = vgetq_lane_f32(silu_v(vdupq_n_f32(o)), 0);
  }
#else
  for(; c < b; ++c){
    const float c0 = cv[c], c1 = cv[CC + c], c2 = cv[2 * CC + c], nw = in[c];
    const float o = c0 * w[4 * c] + c1 * w[4 * c + 1] + c2 * w[4 * c + 2] + nw * w[4 * c + 3];
    cv[c] = c1; cv[CC + c] = c2; cv[2 * CC + c] = nw;
    out[c] = silu(o);
  }
#endif
}
/* One token of the delta rule for one v head (state Mh [HK][HK], HK <= 128): sk = (e Mh)^T k, d = beta (v - sk),
   Mh = e Mh + k d^T, o = Mh^T q. gdn() and pf_gdn_all both call it. On AArch64 it keeps 16 columns in registers and
   walks the rows (the scalar loops kept sk and o in memory: 3.2 ms a token on a 4B prompt); the sums over rows run in
   the same order, each term as an explicit fused multiply-add. */
static inline void delta_rule(float* Mh, const float* ks, const float* qs, const float* v, float e, float beta, int HK,
                              float* o){
#if defined(__aarch64__)
  if(!(HK & 15) && HK <= 128){
    /* Each column has an independent update. Consume its correction while
       the 16-column state stripe is still hot and the dot products are live. */
    for(int j0 = 0; j0 < HK; j0 += 16){
      float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
      for(int i = 0; i < HK; ++i){
        const float* mr = Mh + (size_t)i * HK + j0;
        const float ki = ks[i];
        s0 = vfmaq_n_f32(s0, vmulq_n_f32(vld1q_f32(mr), e), ki); s1 = vfmaq_n_f32(s1, vmulq_n_f32(vld1q_f32(mr + 4), e), ki);
        s2 = vfmaq_n_f32(s2, vmulq_n_f32(vld1q_f32(mr + 8), e), ki); s3 = vfmaq_n_f32(s3, vmulq_n_f32(vld1q_f32(mr + 12), e), ki);
      }
      const float32x4_t d0 = vmulq_n_f32(vsubq_f32(vld1q_f32(v + j0), s0), beta);
      const float32x4_t d1 = vmulq_n_f32(vsubq_f32(vld1q_f32(v + j0 + 4), s1), beta);
      const float32x4_t d2 = vmulq_n_f32(vsubq_f32(vld1q_f32(v + j0 + 8), s2), beta);
      const float32x4_t d3 = vmulq_n_f32(vsubq_f32(vld1q_f32(v + j0 + 12), s3), beta);
      float32x4_t o0 = vdupq_n_f32(0.0f), o1 = o0, o2 = o0, o3 = o0;
      for(int i = 0; i < HK; ++i){
        float* mr = Mh + (size_t)i * HK + j0;
        const float ki = ks[i], qi = qs[i];
        const float32x4_t m0 = vfmaq_n_f32(vmulq_n_f32(vld1q_f32(mr), e), d0, ki), m1 = vfmaq_n_f32(vmulq_n_f32(vld1q_f32(mr + 4), e), d1, ki);
        const float32x4_t m2 = vfmaq_n_f32(vmulq_n_f32(vld1q_f32(mr + 8), e), d2, ki), m3 = vfmaq_n_f32(vmulq_n_f32(vld1q_f32(mr + 12), e), d3, ki);
        vst1q_f32(mr, m0); vst1q_f32(mr + 4, m1); vst1q_f32(mr + 8, m2); vst1q_f32(mr + 12, m3);
        o0 = vfmaq_n_f32(o0, m0, qi); o1 = vfmaq_n_f32(o1, m1, qi); o2 = vfmaq_n_f32(o2, m2, qi); o3 = vfmaq_n_f32(o3, m3, qi);
      }
      vst1q_f32(o + j0, o0); vst1q_f32(o + j0 + 4, o1); vst1q_f32(o + j0 + 8, o2); vst1q_f32(o + j0 + 12, o3);
    }
    return;
  }
#endif
  float sk[128], dd[128];
  for(int j = 0; j < HK; ++j) sk[j] = 0.f;
  for(int i = 0; i < HK; ++i){ const float ki = ks[i]; const float* mr = Mh + i * HK; for(int j = 0; j < HK; ++j) sk[j] += (mr[j] * e) * ki; }
  for(int j = 0; j < HK; ++j){ dd[j] = (v[j] - sk[j]) * beta; o[j] = 0.f; }
  for(int i = 0; i < HK; ++i){
    const float ki = ks[i], qi = qs[i];
    float* mr = Mh + i * HK;
    for(int j = 0; j < HK; ++j){ const float mm = mr[j] * e + ki * dd[j]; mr[j] = mm; o[j] += mm * qi; }
  }
}
/* the two GDN gate dot products of a v head (D-long rows): on AArch64 16 lanes each (the strict-order sum was a
   latency-bound chain: about 2 ms a token on a 4B), elsewhere in order; gdn() and pf_gdn_all both use this */
static inline void gate_dots(const float* bw, const float* aw, const float* x, int D, float* ab, float* aa){
#if defined(__aarch64__)
  if(!(D & 15)){
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = b0, b2 = b0, b3 = b0, a0 = b0, a1 = b0, a2 = b0, a3 = b0;
    for(int i = 0; i < D; i += 16){
      const float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4), x2 = vld1q_f32(x + i + 8), x3 = vld1q_f32(x + i + 12);
      b0 = vfmaq_f32(b0, vld1q_f32(bw + i), x0); b1 = vfmaq_f32(b1, vld1q_f32(bw + i + 4), x1);
      b2 = vfmaq_f32(b2, vld1q_f32(bw + i + 8), x2); b3 = vfmaq_f32(b3, vld1q_f32(bw + i + 12), x3);
      a0 = vfmaq_f32(a0, vld1q_f32(aw + i), x0); a1 = vfmaq_f32(a1, vld1q_f32(aw + i + 4), x1);
      a2 = vfmaq_f32(a2, vld1q_f32(aw + i + 8), x2); a3 = vfmaq_f32(a3, vld1q_f32(aw + i + 12), x3);
    }
    *ab = vaddvq_f32(vaddq_f32(vaddq_f32(b0, b1), vaddq_f32(b2, b3)));
    *aa = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    return;
  }
#endif
  float sb = 0.f, sa = 0.f;
  for(int i = 0; i < D; ++i){ sb += bw[i] * x[i]; sa += aw[i] * x[i]; }
  *ab = sb; *aa = sa;
}
/* Prompt chunks (kc_prefill): the caller has put this token's projections in the scratch (qkv/zv, or qn/kr/vv) and its
   normed input in xn; the mixer skips its input norm and projections and leaves its folded output in xp for the
   batched output projection. */
static int kc_bmode;
static void gdn(Model* m, Layer* L, int add){
  TS(3);
  const int D = m->D, NV = m->NV, NK = m->NK, HK = m->HK, CC = m->CONV_CH;
  if(!kc_bmode){
    rmsfold(m, L->attn_norm, add);
    { const Mat* a[2] = {&L->qkv, &L->gate}; float* yy[2] = {m->qkv, m->zv}; gemv(m, 2, a, yy, m->xp); }
  }
  /* gates (per v head) and the causal conv (per channel) */
  #pragma omp for schedule(static) nowait
  for(int h = 0; h < NV; ++h){
    float ab = 0.f, aa = 0.f;
    gate_dots(L->beta_w + (size_t)h * D, L->alpha_w + (size_t)h * D, m->xn, D, &ab, &aa);
    m->gb[h] = sigm(ab);
    const float a = aa + L->dt_b[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(fminf(a, 20.0f)));
    m->gg[h] = sp * L->ssm_a[h];
  }
  #pragma omp for schedule(static)
  for(int cb = 0; cb < (CC + 63) / 64; ++cb)
    conv_silu(L->conv, L->conv_w, m->qkv, m->cs, CC, cb * 64, cb * 64 + 64 < CC ? cb * 64 + 64 : CC);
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
    float o[128];
    delta_rule(Mh, ks, qs, v, e, m->gb[h], HK, o);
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
  if(!kc_bmode) gemv1(m, &L->ssm_out, m->y, m->xp);
}

/* attention input stage: q/k norms, rotary, this position's K and V into the cache (fp16); q in m->qr */
static inline void attn_pre_head(const Model* m, Layer* L, int pos, int r, const float* qn, const float* kr,
                                 const float* vv, float* qr, float* kro){
  const int NH = m->NH, NKV = m->NHKV, HD = m->HD, rh = m->rope_half;
  const float* cs = m->cos_t + (size_t)pos * rh;
  const float* sn = m->sin_t + (size_t)pos * rh;
  float tmp[512];
  float* dst;
  if(r < NH){ rms_rows(qn + (size_t)r * 2 * HD, L->q_norm, tmp, 1, HD); dst = qr + (size_t)r * HD; }
  else { rms_rows(kr + (size_t)(r - NH) * HD, L->k_norm, tmp, 1, HD); dst = kro ? kro + (size_t)(r - NH) * HD : tmp; }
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
    for(int j = 0; j < HD; ++j){ K[j] = f2h(dst[j]); V[j] = f2h(vv[(size_t)kv * HD + j]); }
  }
}
static void attn_pre(Model* m, Layer* L, int pos){
  #pragma omp for schedule(static)
  for(int r = 0; r < m->NH + m->NHKV; ++r)
    attn_pre_head(m, L, pos, r, m->qn, m->kr, m->vv, m->qr, m->kro);
}
#if defined(__aarch64__)
static float* kc_part; static size_t kc_part_n;     /* per-thread partial attention outputs (AArch64 V pass) */
#endif
static void attn(Model* m, Layer* L, int pos, int add){
  TS(4);
  const int NH = m->NH, NKV = m->NHKV, HD = m->HD, rh = m->rope_half, G = NH / NKV, n = pos + 1;
  if(!kc_bmode){
    rmsfold(m, L->attn_norm, add);
    { const Mat* a[3] = {&L->q, &L->k, &L->v}; float* yy[3] = {m->qn, m->kr, m->vv}; gemv(m, 3, a, yy, m->xp); }
  }
  attn_pre(m, L, pos);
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
#if defined(__aarch64__)
      /* AArch64: 16 lanes of partial sums per head (the strict-order scalar sum was a latency-bound chain: 4K reads
         ran at 9 tok/s against 15 at 256); the fp16 keys are widened 8 at a time */
      if((HD & 15) == 0 && G <= 16){
        float32x4_t s0[16], s1[16];
        for(int g = 0; g < G; ++g){ s0[g] = vdupq_n_f32(0.0f); s1[g] = s0[g]; }
        for(int j = 0; j < HD; j += 8){
          const float16x8_t kh = vld1q_f16((const __fp16*)K + j);
          const float32x4_t k0 = vcvt_f32_f16(vget_low_f16(kh)), k1 = vcvt_high_f32_f16(kh);
          for(int g = 0; g < G; ++g){
            const float* q = m->qr + (size_t)(kv * G + g) * HD + j;
            s0[g] = vfmaq_f32(s0[g], k0, vld1q_f32(q));
            s1[g] = vfmaq_f32(s1[g], k1, vld1q_f32(q + 4));
          }
        }
        for(int g = 0; g < G; ++g)
          m->sc[(size_t)(kv * G + g) * m->ctx + t] = vaddvq_f32(vaddq_f32(s0[g], s1[g])) * 0.0625f;
        continue;
      }
#endif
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
#if defined(__aarch64__)
  /* AArch64: each thread takes a contiguous range of positions and walks its V rows once, in order, adding into a
     per-thread partial output in L1 (kc_part; summed after a barrier). The plain loop below (one head and 32 dims per
     unit, every position) re-read each row 32 times at a 2 KB stride: 29 ms a token at position 2,000 on an RK3588
     (4B), against 6 ms here. */
  if((HD & 15) == 0 && G <= 8){
    const int nt = omp_get_num_threads(), id = omp_get_thread_num(), HH = NH * HD;
    #pragma omp single
    {
      if(kc_part_n < (size_t)nt * HH){ free(kc_part); kc_part = (float*)malloc(sizeof(float) * nt * HH); kc_part_n = (size_t)nt * HH; }
    }
    int t0, t1;
    span(n, &t0, &t1);
    float* part = kc_part + (size_t)id * HH;
    memset(part, 0, sizeof(float) * HH);
    for(int t = t0; t < t1; ++t)                       /* each V row once, in order (as the K pass) */
      for(int kv = 0; kv < NKV; ++kv){
        const __fp16* V = (const __fp16*)L->Vc + ((size_t)t * NKV + kv) * HD;
        float pg[8];
        for(int g = 0; g < G; ++g) pg[g] = m->sc[(size_t)(kv * G + g) * m->ctx + t];
        for(int j = 0; j < HD; j += 8){
          const float16x8_t vh = vld1q_f16(V + j);
          const float32x4_t f0 = vcvt_f32_f16(vget_low_f16(vh)), f1 = vcvt_high_f32_f16(vh);
          for(int g = 0; g < G; ++g){
            float* o = part + (size_t)(kv * G + g) * HD + j;
            vst1q_f32(o, vfmaq_n_f32(vld1q_f32(o), f0, pg[g]));
            vst1q_f32(o + 4, vfmaq_n_f32(vld1q_f32(o + 4), f1, pg[g]));
          }
        }
      }
    #pragma omp barrier
    #pragma omp for schedule(static)
    for(int i = 0; i < HH; ++i){
      float v = 0.0f;
      for(int k = 0; k < nt; ++k) v += kc_part[(size_t)k * HH + i];
      const int hh = i / HD, j = i % HD;
      m->att[i] = v * sigm(m->qn[(size_t)hh * 2 * HD + HD + j]);
    }
    fold(m, m->att, m->sA, m->xp, NH * HD);
    if(!kc_bmode) gemv1(m, &L->o, m->y, m->xp);
    return;
  }
#endif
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
  if(!kc_bmode) gemv1(m, &L->o, m->y, m->xp);
}

static void ffn_b(Model* m){
  #pragma omp for schedule(static)
  for(int eb = 0; eb < (m->NFF + 255) / 256; ++eb)       /* silu_mul: NEON on AArch64 (bed70cc), else the scalar loop */
    silu_mul(m->m, m->ffg, m->ffu, eb * 256, eb * 256 + 256 < m->NFF ? eb * 256 + 256 : m->NFF);
  fold(m, m->m, m->sF, m->xp, m->NFF);
}
static void ffn_input(Model* m, Layer* L){
  TS(5);
  rmsfold(m, L->post_norm, 1);
  { const Mat* a[2] = {&L->ffg, &L->ffu}; float* yy[2] = {m->ffg, m->ffu}; gemv(m, 2, a, yy, m->xp); }
  ffn_b(m);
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
#ifdef KC_Q2
    if(m->emb.fmt){
      const uint8_t* w = m->emb.W + ((size_t)(tok / 8) * (C / 128) + g) * 208;
      const float d = (float)((const __fp16*)m->emb.S)[((size_t)(tok / 8) * (C / 128) + g) * 8 + (tok & 7)];
      const int h = (tok & 7) >> 2, i = tok & 3;
      for(int k = 0; k < 8; ++k)
        for(int s4 = 0; s4 < 4; ++s4)
          for(int j = 0; j < 4; ++j)
            m->m[g * 128 + 16 * k + 4 * s4 + j] = (float)(q5_trit(w, 8 * k + 4 * h + s4, 4 * i + j) - 1) * d;
      continue;
    }
    {
      const uint8_t* w = m->emb.W + ((size_t)(tok / 8) * (C / 128) + g) * 256 + 16 * ((tok & 7) >> 2) + 4 * (tok & 3);
      const float d = m->emb.S[((size_t)(tok / 8) * (C / 128) + g) * 8 + (tok & 7)];
      for(int k = 0; k < 8; ++k)
        for(int s4 = 0; s4 < 4; ++s4)
          for(int j = 0; j < 4; ++j)
            m->m[g * 128 + 16 * k + 4 * s4 + j] = (float)((int)((w[32 * k + j] >> (2 * s4)) & 3) - 1) * d;
      continue;
    }
#endif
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

/* ------------------------------------------------------------------------------------------- prompt GDN
   From f10-r1 (r1-wins, 4b2ce8b): the GDN mixer over a buffer view for a whole prompt chunk. Gates and L2 norms per
   (token, head), the causal conv per channel over the tokens in order, then per head the delta rule over all tokens
   with the head's 64 KB state kept in cache (the token-major gdn() streams all heads' 2 MB per layer and token), then
   the per-head norm, the gate and the fold per token. Same arithmetic as gdn(): the same bits. */
enum { B_H, B_XN, B_XP, B_Y, B_QKV, B_ZV, B_CS, B_QK, B_GOUT, B_OUTN, B_M, B_QN, B_KR, B_VV, B_QR, B_KRO, B_ATT, B_FFG,
       B_FFU, B_GB, B_GG, PF_NBUF };
typedef struct { float* p[PF_NBUF]; size_t ld[PF_NBUF]; } PfView;
#define PFV(v, t, i) ((v)->p[i] + (size_t)(t) * (v)->ld[i])
static float* pfv_mem = NULL; static size_t pfv_cap = 0;
static int pf_view_scratch(const Model* m, int M, PfView* v){
  const size_t VH = (size_t)m->NV * m->HK, AH = (size_t)m->NH * m->HD, KV = (size_t)m->NHKV * m->HD;
  const int f[10] = {B_CS, B_QK, B_GB, B_GG, B_GOUT, B_OUTN, B_M, B_QR, B_KRO, B_ATT};
  size_t W = (size_t)m->NFF > VH ? (size_t)m->NFF : VH; if(AH > W) W = AH; if((size_t)m->D > W) W = m->D;
  const size_t sz[10] = {(size_t)m->CONV_CH, (size_t)2 * m->NK * m->HK, (size_t)m->NV, (size_t)m->NV, VH, VH, W, AH, KV, AH};
  size_t tot = 0;
  for(int i = 0; i < 10; ++i) tot += (size_t)M * sz[i];
  if(pfv_cap < tot){ free(pfv_mem); pfv_mem = (float*)malloc(sizeof(float) * tot); pfv_cap = pfv_mem ? tot : 0; if(!pfv_mem) return -2; }
  size_t o = 0;
  for(int i = 0; i < 10; ++i){ v->p[f[i]] = pfv_mem + o; v->ld[f[i]] = sz[i]; o += (size_t)M * sz[i]; }
  return 0;
}
static void fold1(const Model* m, const float* v, const float* sg, float* out, int n){
  for(int b = 0; b < n / m->HB; ++b){
    float* o = out + (size_t)b * m->HB;
    for(int j = 0; j < m->HB; ++j) o[j] = sg[b * m->HB + j] * v[b * m->HB + j];
    fwht_block(o, m->HB);
  }
}
static void pf_gdn_all(Model* m, Layer* L, int nt, const PfView* v){
  const int D = m->D, NV = m->NV, NK = m->NK, HK = m->HK, CC = m->CONV_CH;
  /* Reuse a head's two weight rows for a short run of consecutive tokens. */
  #pragma omp for schedule(static)
  for(int u = 0; u < ((nt + 7) / 8) * NV; ++u){
    const int t0 = (u / NV) * 8, h = u % NV;
    const float* bw = L->beta_w + (size_t)h * D;
    const float* aw = L->alpha_w + (size_t)h * D;
    for(int t = t0; t < nt && t < t0 + 8; ++t){
      float ab = 0.f, aa = 0.f;
      gate_dots(bw, aw, PFV(v, t, B_XN), D, &ab, &aa);
      PFV(v, t, B_GB)[h] = sigm(ab);
      const float a = aa + L->dt_b[h];
      const float sp = (a > 20.0f) ? a : log1pf(expf(fminf(a, 20.0f)));
      PFV(v, t, B_GG)[h] = sp * L->ssm_a[h];
    }
  }
  /* the causal conv in blocks of 64 channels, tokens inside: each token's 64 channels are one contiguous run (one
     channel at a time over the tokens read a column at the projection's row stride: 1.8x slower on an RK3588) */
  #pragma omp for schedule(static)
  for(int cb = 0; cb < (CC + 63) / 64; ++cb){
    float* cv = L->conv;
    const int c0b = cb * 64, c1b = c0b + 64 < CC ? c0b + 64 : CC;
    for(int t = 0; t < nt; ++t) conv_silu(cv, L->conv_w, PFV(v, t, B_QKV), PFV(v, t, B_CS), CC, c0b, c1b);
  }
  #pragma omp for schedule(static)
  for(int u = 0; u < nt * 2 * NK; ++u){
    const int t = u / (2 * NK), r = u % (2 * NK);
    const float* xr = PFV(v, t, B_CS) + (size_t)r * HK;
    double acc = 0.0;
    for(int e = 0; e < HK; ++e) acc += (double)xr[e] * (double)xr[e];
    const float sc = 1.0f / fmaxf(sqrtf((float)acc), 1e-6f);
    float* q = PFV(v, t, B_QK) + (size_t)r * HK;
    for(int e = 0; e < HK; ++e) q[e] = xr[e] * sc;
  }
  const float scale = 1.0f / sqrtf((float)HK);
  {
  #pragma omp for schedule(static)
  for(int h = 0; h < NV; ++h){
    const int kh = h % NK;
    float* Mh = L->M + (size_t)h * HK * HK;
    for(int t = 0; t < nt; ++t){
      const float* ks = PFV(v, t, B_QK) + (size_t)(NK + kh) * HK;
      const float* qs = PFV(v, t, B_QK) + (size_t)kh * HK;
      const float* vx = PFV(v, t, B_CS) + 2 * NK * HK + (size_t)h * HK;
      const float e = expf(PFV(v, t, B_GG)[h]), gb = PFV(v, t, B_GB)[h];
      float o[128];
      delta_rule(Mh, ks, qs, vx, e, gb, HK, o);
      float* go = PFV(v, t, B_GOUT) + (size_t)h * HK;
      for(int j = 0; j < HK; ++j) go[j] = o[j] * scale;
      rms_rows(go, L->ssm_norm, PFV(v, t, B_OUTN) + (size_t)h * HK, 1, HK);
    }
  }
  }
  const int rep = NV / NK;
  #pragma omp for schedule(static)
  for(int t = 0; t < nt; ++t){
    const float *zv = PFV(v, t, B_ZV), *on = PFV(v, t, B_OUTN);
    float* mm = PFV(v, t, B_M);
    for(int g = 0; g < NV; ++g){
      const int src = HK * (g / rep + NK * (g % rep));
      for(int j = 0; j < HK; ++j) mm[g * HK + j] = silu(zv[src + j]) * on[src + j];
    }
    fold1(m, mm, m->sV, PFV(v, t, B_XP), NV * HK);
  }
}

/* ------------------------------------------------------------------------------------------- batched prompt reading
   (1.0 R1 / prefill P3) kc_prefill_b(m, n, toks, pos): n prompt tokens at pos .. pos + n - 1, no output head (the
   caller reads the last token with kc_step). Every token runs the same code as kc_step between the products; the
   products of all n tokens run together (prefill_gemm), so each weight tile is decoded once for n tokens. The
   recurrent parts (conv, delta rule) and attention go token by token in order, so the states and the K/V cache
   are those of n kc_step calls up to the rounding of the products: the inputs are int8 per 128 columns (scale
   max |x| / 127) and the weights int8 {-1, 0, 1} (stored +1 as {0, 1, 2}, so pmaddubsw takes them unsigned; the sum of
   the inputs is subtracted per group). KINDI_CPU_PREFILL=0 in kindi/cpu.py reads token by token as before. */
#define PF_TMAX 256
typedef struct { float* p[PF_NBUF]; } PfScr;
static float** pf_slot(Model* m, int i){
  float** f[PF_NBUF] = {&m->h, &m->xn, &m->xp, &m->y, &m->qkv, &m->zv, &m->cs, &m->qk, &m->gout, &m->outn, &m->m,
                        &m->qn, &m->kr, &m->vv, &m->qr, &m->kro, &m->att, &m->ffg, &m->ffu, &m->gb, &m->gg};
  return f[i];
}
static float* pf_mem = NULL; static size_t pf_cap = 0;
static int8_t* pf_q = NULL; static float* pf_xs = NULL; static int* pf_xsum = NULL; static size_t pf_qcap = 0;
static PfScr pf_base;
static size_t pf_off[PF_NBUF + 1];             /* each buffer's offset in a token's block (floats); [PF_NBUF]: the block */
static void pf_sizes(const Model* m){
  const size_t D = m->D, NFF = m->NFF, VH = (size_t)m->NV * m->HK, AH = (size_t)m->NH * m->HD, KV = (size_t)m->NHKV * m->HD;
  size_t W = D; if(NFF > W) W = NFF; if(VH > W) W = VH; if(AH > W) W = AH;
  const size_t sz[PF_NBUF] = {D, D, W, D, (size_t)m->CONV_CH, VH, (size_t)m->CONV_CH, (size_t)2 * m->NK * m->HK, VH, VH,
                              W, 2 * AH, KV, KV, AH, KV, AH, NFF, NFF, (size_t)m->NV, (size_t)m->NV};
  size_t o = 0;
  for(int i = 0; i < PF_NBUF; ++i){ pf_off[i] = o; o += (sz[i] + 15) / 16 * 16; }
  pf_off[PF_NBUF] = o;
}
static void pf_use(Model* m, int t){           /* m's scratch = token t's buffers (t < 0: the model's own) */
  for(int i = 0; i < PF_NBUF; ++i) *pf_slot(m, i) = t < 0 ? pf_base.p[i] : pf_mem + (size_t)t * pf_off[PF_NBUF] + pf_off[i];
}

static uint32_t pf_byte[256];                 /* byte (two rows' codes) -> row 2b's (w0', w1') | row 2b+1's << 16 */
static const uint16_t pf_dec[16] = {          /* code -> (w0 + 1) | (w1 + 1) << 8; code 8 (and 9..15): 0, 0 */
  0x0000, 0x0001, 0x0002, 0x0100, 0x0102, 0x0200, 0x0201, 0x0202, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101, 0x0101,
  0x0101, 0x0101};

#ifdef KC_X86
static __attribute__((target("avx2,fma"))) void pf_rows_avx2(const Mat* A, int rb, int nt, const int8_t* xq, const float* xs,
                                                             const int* xsum, int C, float* const* Y, int ycol){
  const int G = A->C / 128;
  const uint32_t* P = (const uint32_t*)A->W;
  uint8_t wt[8][128] __attribute__((aligned(32)));
  __m256 acc[PF_TMAX];
  for(int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
  const __m256i one16 = _mm256_set1_epi16(1);
  for(int g = 0; g < G; ++g){
    const uint8_t* pb = (const uint8_t*)(P + ((size_t)rb * G + g) * 64);
    for(int p = 0; p < 64; ++p)
      for(int b = 0; b < 4; ++b){
        const uint32_t d = pf_byte[pb[4 * p + b]];
        memcpy(&wt[2 * b][2 * p], &d, 2); memcpy(&wt[2 * b + 1][2 * p], (const char*)&d + 2, 2);
      }
    const __m256 S = _mm256_loadu_ps(A->S + ((size_t)rb * G + g) * 8);
    for(int t = 0; t < nt; ++t){
      const int8_t* x = xq + (size_t)t * C + (size_t)g * 128;
      const __m256i x0 = _mm256_loadu_si256((const __m256i*)x), x1 = _mm256_loadu_si256((const __m256i*)(x + 32));
      const __m256i x2 = _mm256_loadu_si256((const __m256i*)(x + 64)), x3 = _mm256_loadu_si256((const __m256i*)(x + 96));
      __m256i r[8];
      for(int l = 0; l < 8; ++l){
        __m256i s16 = _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)wt[l]), x0);
        s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(wt[l] + 32)), x1));
        s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(wt[l] + 64)), x2));
        s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(wt[l] + 96)), x3));
        r[l] = _mm256_madd_epi16(s16, one16);
      }
      const __m256i h01 = _mm256_hadd_epi32(r[0], r[1]), h23 = _mm256_hadd_epi32(r[2], r[3]);
      const __m256i h45 = _mm256_hadd_epi32(r[4], r[5]), h67 = _mm256_hadd_epi32(r[6], r[7]);
      const __m256i a = _mm256_hadd_epi32(h01, h23), b = _mm256_hadd_epi32(h45, h67);
      __m256i sum = _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
      sum = _mm256_sub_epi32(sum, _mm256_set1_epi32(xsum[(size_t)t * (C / 128) + g]));   /* (w + 1) . x - sum x */
      acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_mul_ps(S, _mm256_set1_ps(xs[(size_t)t * (C / 128) + g])), acc[t]);
    }
  }
  for(int t = 0; t < nt; ++t) _mm256_storeu_ps(Y[t] + ycol + (size_t)rb * 8, acc[t]);
}
#endif
static void pf_rows_scalar(const Mat* A, int rb, int nt, const int8_t* xq, const float* xs, const int* xsum, int C,
                           float* const* Y, int ycol){
  const int G = A->C / 128;
  const uint32_t* P = (const uint32_t*)A->W;
  float acc[PF_TMAX][8];
  memset(acc, 0, sizeof(acc));
  for(int g = 0; g < G; ++g){
    const uint32_t* pw = P + ((size_t)rb * G + g) * 64;
    const float* S = A->S + ((size_t)rb * G + g) * 8;
    for(int t = 0; t < nt; ++t){
      const int8_t* x = xq + (size_t)t * C + (size_t)g * 128;
      for(int l = 0; l < 8; ++l){
        int sum = 0;
        for(int p = 0; p < 64; ++p){
          const uint16_t d = pf_dec[(pw[p] >> (4 * l)) & 15];
          sum += (int)(d & 255) * x[2 * p] + (int)(d >> 8) * x[2 * p + 1];
        }
        sum -= xsum[(size_t)t * (C / 128) + g];
        acc[t][l] = fmaf((float)sum, S[l] * xs[(size_t)t * (C / 128) + g], acc[t][l]);
      }
    }
  }
  for(int t = 0; t < nt; ++t) for(int l = 0; l < 8; ++l) Y[t][ycol + (size_t)rb * 8 + l] = acc[t][l];
}

/* int16 inputs (KINDI_CPU_PREFILL_I8=0): x as int16 per 128 columns (scale max |x| / 32767), weights int16 {-1, 0, 1}
   decoded per tile; pmaddwd, 16 products an instruction. Logits after a prompt read this way equal the token path's
   within 0.0015 (int8, the default: within 0.084, mean 0.0068; 24 prompt cuts of Bonsai 2B, tools/r1_cpu_accuracy.py),
   at about 2/3 of the int8 speed. */
static int16_t* pf_q16 = NULL; static size_t pf_q16cap = 0;
static const int16_t pf_w16[16][2] = {{-1, -1}, {0, -1}, {1, -1}, {-1, 0}, {1, 0}, {-1, 1}, {0, 1}, {1, 1},
                                      {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}};
#ifdef KC_X86
static __attribute__((target("avx2,fma"))) void pf_rows16_avx2(const Mat* A, int rb, int nt, const int16_t* xq,
                                                               const float* xs, int C, float* const* Y){
  const int G = A->C / 128;
  const uint32_t* P = (const uint32_t*)A->W;
  int16_t wt[8][128] __attribute__((aligned(32)));
  __m256 acc[PF_TMAX];
  for(int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
  for(int g = 0; g < G; ++g){
    const uint32_t* pw = P + ((size_t)rb * G + g) * 64;
    for(int p = 0; p < 64; ++p){
      const uint32_t w = pw[p];
      for(int l = 0; l < 8; ++l){ const int16_t* d = pf_w16[(w >> (4 * l)) & 15]; wt[l][2 * p] = d[0]; wt[l][2 * p + 1] = d[1]; }
    }
    const __m256 S = _mm256_loadu_ps(A->S + ((size_t)rb * G + g) * 8);
    for(int t = 0; t < nt; ++t){
      const int16_t* x = xq + (size_t)t * C + (size_t)g * 128;
      __m256i xv[8];
      for(int c = 0; c < 8; ++c) xv[c] = _mm256_loadu_si256((const __m256i*)(x + 16 * c));
      __m256i r[8];
      for(int l = 0; l < 8; ++l){
        __m256i s32 = _mm256_madd_epi16(_mm256_load_si256((const __m256i*)wt[l]), xv[0]);
        for(int c = 1; c < 8; ++c) s32 = _mm256_add_epi32(s32, _mm256_madd_epi16(_mm256_load_si256((const __m256i*)(wt[l] + 16 * c)), xv[c]));
        r[l] = s32;
      }
      const __m256i h01 = _mm256_hadd_epi32(r[0], r[1]), h23 = _mm256_hadd_epi32(r[2], r[3]);
      const __m256i h45 = _mm256_hadd_epi32(r[4], r[5]), h67 = _mm256_hadd_epi32(r[6], r[7]);
      const __m256i a = _mm256_hadd_epi32(h01, h23), b = _mm256_hadd_epi32(h45, h67);
      const __m256i sum = _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
      acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_mul_ps(S, _mm256_set1_ps(xs[(size_t)t * (C / 128) + g])), acc[t]);
    }
  }
  for(int t = 0; t < nt; ++t) _mm256_storeu_ps(Y[t] + (size_t)rb * 8, acc[t]);
}
#endif
static void pf_rows16_scalar(const Mat* A, int rb, int nt, const int16_t* xq, const float* xs, int C, float* const* Y){
  const int G = A->C / 128;
  const uint32_t* P = (const uint32_t*)A->W;
  for(int t = 0; t < nt; ++t){
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for(int g = 0; g < G; ++g){
      const uint32_t* pw = P + ((size_t)rb * G + g) * 64;
      const float* S = A->S + ((size_t)rb * G + g) * 8;
      const int16_t* x = xq + (size_t)t * C + (size_t)g * 128;
      for(int l = 0; l < 8; ++l){
        long long sum = 0;
        for(int p = 0; p < 64; ++p){
          const int16_t* d = pf_w16[(pw[p] >> (4 * l)) & 15];
          sum += (long long)d[0] * x[2 * p] + (long long)d[1] * x[2 * p + 1];
        }
        acc[l] = fmaf((float)sum, S[l] * xs[(size_t)t * (C / 128) + g], acc[l]);
      }
    }
    for(int l = 0; l < 8; ++l) Y[t][(size_t)rb * 8 + l] = acc[l];
  }
}
static int pf_i8 = -1;

#ifdef KC_X86
/* int8 inputs, rows in lanes (KINDI_CPU_PREFILL_KERNEL=lanes, the default; "rows": pf_rows_avx2): the weight tile of
   an 8-row block and a 128-column group as [32 column quads][8 rows][4 bytes] (w + 1 in {0, 1, 2}); for each token
   and quad one pmaddubsw with the quad's 4 input bytes broadcast gives int16 sums per (row, column pair); 16 quads are
   added as int16 (|sum| <= 16 * 508), then pmaddwd puts each row's sum in its own int32 lane, so the 8 rows' results
   are one vector (no horizontal sums). Tokens go 4 at a time over each loaded quad. Same integer sums as
   pf_rows_avx2. */
static __attribute__((target("avx2,fma"))) void pf_lanes_avx2(const Mat* A, int rb, int nt, const int8_t* xq, const float* xs,
                                                              const int* xsum, int C, float* const* Y){
  const int G = A->C / 128;
  const uint8_t* PB = A->W;
  uint8_t wt[32][32] __attribute__((aligned(32)));
  __m256 acc[PF_TMAX];
  for(int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
  const __m256i one16 = _mm256_set1_epi16(1);
  for(int g = 0; g < G; ++g){
    const uint8_t* pb = PB + ((size_t)rb * G + g) * 256;
    for(int p = 0; p < 64; ++p){                  /* word p: column pair p, rows 0..7 (two rows a byte) */
      uint8_t* dq = wt[p >> 1] + 2 * (p & 1);       /* quad p/2, bytes 0-1 (even pair) or 2-3 (odd pair) of each row */
      for(int b = 0; b < 4; ++b){
        const uint32_t d = pf_byte[pb[4 * p + b]];
        memcpy(dq + 4 * (2 * b), &d, 2); memcpy(dq + 4 * (2 * b + 1), (const char*)&d + 2, 2);
      }
    }
    const __m256 S = _mm256_loadu_ps(A->S + ((size_t)rb * G + g) * 8);
    int t = 0;
    for(; t + 4 <= nt; t += 4){
      const int8_t* x0 = xq + (size_t)t * C + (size_t)g * 128;
      const int8_t* x1 = x0 + C; const int8_t* x2 = x1 + C; const int8_t* x3 = x2 + C;
      __m256i r0 = _mm256_setzero_si256(), r1 = r0, r2 = r0, r3 = r0;
      for(int h = 0; h < 2; ++h){
        __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
        for(int q = 16 * h; q < 16 * h + 16; ++q){
          const __m256i w = _mm256_load_si256((const __m256i*)wt[q]);
          int v0, v1, v2, v3;
          memcpy(&v0, x0 + 4 * q, 4); memcpy(&v1, x1 + 4 * q, 4); memcpy(&v2, x2 + 4 * q, 4); memcpy(&v3, x3 + 4 * q, 4);
          s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(w, _mm256_set1_epi32(v0)));
          s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(w, _mm256_set1_epi32(v1)));
          s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(w, _mm256_set1_epi32(v2)));
          s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(w, _mm256_set1_epi32(v3)));
        }
        r0 = _mm256_add_epi32(r0, _mm256_madd_epi16(s0, one16)); r1 = _mm256_add_epi32(r1, _mm256_madd_epi16(s1, one16));
        r2 = _mm256_add_epi32(r2, _mm256_madd_epi16(s2, one16)); r3 = _mm256_add_epi32(r3, _mm256_madd_epi16(s3, one16));
      }
      const __m256i rr[4] = {r0, r1, r2, r3};
      for(int k = 0; k < 4; ++k){
        const size_t xi = (size_t)(t + k) * (C / 128) + g;
        const __m256i sum = _mm256_sub_epi32(rr[k], _mm256_set1_epi32(xsum[xi]));
        acc[t + k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_mul_ps(S, _mm256_set1_ps(xs[xi])), acc[t + k]);
      }
    }
    for(; t < nt; ++t){
      const int8_t* x0 = xq + (size_t)t * C + (size_t)g * 128;
      __m256i r0 = _mm256_setzero_si256();
      for(int h = 0; h < 2; ++h){
        __m256i s0 = _mm256_setzero_si256();
        for(int q = 16 * h; q < 16 * h + 16; ++q){
          int v0; memcpy(&v0, x0 + 4 * q, 4);
          s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)wt[q]), _mm256_set1_epi32(v0)));
        }
        r0 = _mm256_add_epi32(r0, _mm256_madd_epi16(s0, one16));
      }
      const size_t xi = (size_t)t * (C / 128) + g;
      const __m256i sum = _mm256_sub_epi32(r0, _mm256_set1_epi32(xsum[xi]));
      acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_mul_ps(S, _mm256_set1_ps(xs[xi])), acc[t]);
    }
  }
  for(int t = 0; t < nt; ++t) _mm256_storeu_ps(Y[t] + (size_t)rb * 8, acc[t]);
}
#endif
static int pf_kern = -1;                          /* 1: rows in lanes (default), 0: pf_rows_avx2 */

/* the products of nt tokens: for each of the n matrices i, Yi[t] = A[i] . X[t] (X[t]: token t's m->xp). All threads;
   ends in a barrier. outs[i][t] is the output vector of matrix i for token t. */
KC_API double kc_pf_gemm_s = 0.0, kc_pf_gdn_s = 0.0, kc_pf_attn_s = 0.0;             /* seconds in the batched products (thread 0), for profiling */
static void prefill_gemm(Model* m, int n, const Mat* const* A, float* const* const* outs, float* const* X, int nt){
  const int C = A[0]->C, G = C / 128;
  const double tg0 = omp_get_thread_num() == 0 ? omp_get_wtime() : 0.0;
  int a, b;
  span((long long)nt * G, &a, &b);
  if(!pf_i8){                                    /* int16 inputs per 128 columns */
    for(int u = a; u < b; ++u){
      const int t = u / G, g = u % G;
      const float* x = X[t] + (size_t)g * 128;
      float mx = 0.f;
      for(int i = 0; i < 128; ++i){ const float v = fabsf(x[i]); if(v > mx) mx = v; }
      const float sc = mx > 0.f ? mx / 32767.f : 1.f, inv = 1.f / sc;
      int16_t* q = pf_q16 + (size_t)t * C + (size_t)g * 128;
      for(int i = 0; i < 128; ++i) q[i] = (int16_t)lrintf(x[i] * inv);
      pf_xs[(size_t)t * G + g] = sc;
    }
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
      for(int rb = u0; rb < u1; ++rb){
#ifdef KC_X86
        if(kc_avx2_class()) pf_rows16_avx2(A[i], rb, nt, pf_q16, pf_xs, C, outs[i]);
        else
#endif
        pf_rows16_scalar(A[i], rb, nt, pf_q16, pf_xs, C, outs[i]);
      }
    }
    #pragma omp barrier
    if(omp_get_thread_num() == 0) kc_pf_gemm_s += omp_get_wtime() - tg0;
    return;
  }
  for(int u = a; u < b; ++u){                  /* quantize the inputs: int8 per 128 columns, and their sums */
    const int t = u / G, g = u % G;
    const float* x = X[t] + (size_t)g * 128;
    float mx = 0.f;
    for(int i = 0; i < 128; ++i){ const float v = fabsf(x[i]); if(v > mx) mx = v; }
    const float sc = mx > 0.f ? mx / 127.f : 1.f, inv = 1.f / sc;
    int8_t* q = pf_q + (size_t)t * C + (size_t)g * 128;
    int sum = 0;
    for(int i = 0; i < 128; ++i){ const int v = (int)lrintf(x[i] * inv); q[i] = (int8_t)v; sum += v; }
    pf_xs[(size_t)t * G + g] = sc; pf_xsum[(size_t)t * G + g] = sum;
  }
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
    for(int rb = u0; rb < u1; ++rb){
#ifdef KC_X86
      if(kc_avx2_class()){
        if(pf_kern) pf_lanes_avx2(A[i], rb, nt, pf_q, pf_xs, pf_xsum, C, outs[i]);
        else pf_rows_avx2(A[i], rb, nt, pf_q, pf_xs, pf_xsum, C, outs[i], 0);
      }
      else
#endif
      pf_rows_scalar(A[i], rb, nt, pf_q, pf_xs, pf_xsum, C, outs[i], 0);
    }
  }
  #pragma omp barrier
  if(omp_get_thread_num() == 0) kc_pf_gemm_s += omp_get_wtime() - tg0;
}

/* the stages between the products for all nt tokens at once, without a barrier per token: each runs the same
   arithmetic as the one-token code (the same order of every sum), parallel over tokens where they are independent
   and over heads / channels where the recurrence runs token by token */

#define PFB(t, i) (pf_mem + (size_t)(t) * pf_off[PF_NBUF] + pf_off[i])
static void pf_embed_all(Model* m, const int* toks, int nt){
  const int C = m->emb.C;
  static const signed char W0[9] = {-1, 0, 1, -1, 1, -1, 0, 1, 0}, W1[9] = {-1, -1, -1, 0, 0, 1, 1, 1, 0};
  #pragma omp for schedule(static)
  for(int t = 0; t < nt; ++t){
    const int tok = toks[t];
    float* mm = PFB(t, B_M);
    float* h = PFB(t, B_H);
    for(int g = 0; g < C / 128; ++g){
      const uint32_t* pw = (const uint32_t*)m->emb.W + ((size_t)(tok / 8) * (C / 128) + g) * 64;
      const float d = m->emb.S[((size_t)(tok / 8) * (C / 128) + g) * 8 + (tok & 7)];
      for(int p = 0; p < 64; ++p){
        const int code = (pw[p] >> (4 * (tok & 7))) & 15;
        mm[g * 128 + 2 * p] = (float)W0[code] * d;
        mm[g * 128 + 2 * p + 1] = (float)W1[code] * d;
      }
    }
    for(int bl = 0; bl < m->D / m->HB; ++bl){
      float* o = mm + (size_t)bl * m->HB;
      fwht_block(o, m->HB);
      for(int j = 0; j < m->HB; ++j) h[bl * m->HB + j] = m->sD[bl * m->HB + j] * o[j];
    }
  }
}
/* One token owns its own scratch row. Keep the scalar reduction order of rmsfold. */
static inline void pf_norm_row(const Model* m, const float* w, int add, float* h, const float* y, float* xn, float* xp){
  const int D = m->D;
  double acc = 0.0;
  for(int e = 0; e < D; ++e){
    const float xf = add ? h[e] + y[e] : h[e];
    h[e] = xf;
    acc += (double)xf * (double)xf;
  }
  const float sc = 1.0f / sqrtf((float)(acc / D) + 1e-6f);
  for(int e = 0; e < D; ++e) xn[e] = (h[e] * sc) * w[e];
  fold1(m, xn, m->sD, xp, D);
}
static void pf_rmsfold_all(Model* m, const float* w, int add, int nt){
  #pragma omp for schedule(static)
  for(int t = 0; t < nt; ++t){
    float *h = PFB(t, B_H), *y = PFB(t, B_Y), *xn = PFB(t, B_XN);
    pf_norm_row(m, w, add, h, y, xn, PFB(t, B_XP));
  }
}
static void pf_ffn_b_all(Model* m, int nt){
  #pragma omp for schedule(static)
  for(int t = 0; t < nt; ++t){
    const float *g = PFB(t, B_FFG), *u = PFB(t, B_FFU);
    float* mm = PFB(t, B_M);
    for(int e = 0; e < m->NFF; ++e) mm[e] = silu(g[e]) * u[e];
    fold1(m, mm, m->sF, PFB(t, B_XP), m->NFF);
  }
}
/* Chunked delta rule (WY form; KINDI_CPU_GDN_CHUNK=64; default 1: the token loop per head, which keeps the head's
   64 KB state in cache over all tokens and gives the bits of gdn(). Bonsai 4B, 2K prompt, Xeon D-1541 8 cores: token
   loop 3.6 s (1.8 ms/token), this WY form 7.3 s: it does the token loop's 3 d^2 per token plus C^2 d terms). For head h over the tokens
   of a chunk (state S0 at its start, k/q L2-normalised, decay e_t = exp(g_t), G_t = g_0 + .. + g_t, beta_t):
     u_t = beta_t (v_t - e^{G_t} S0^T k_t) - sum_{s<t} beta_t e^{G_t - G_s} (k_t . k_s) u_s      (forward substitution)
     o_t = e^{G_t} S0^T q_t + sum_{s<=t} e^{G_t - G_s} (q_t . k_s) u_s
     S   = e^{G_last} S0 + sum_s e^{G_last - G_s} k_s u_s^T
   the same recurrence as the token loop (S_t = e_t S_{t-1} + k_t u_t^T, u_t = beta_t (v_t - e_t S_{t-1}^T k_t)), in
   matrix products over the chunk; the rounding differs from the token loop. */
/* attention for nt query tokens at pos .. pos + nt - 1: per (kv head, block of PF_QB query tokens) one work item;
   each K and V row is read and converted once for the block's tokens and its G query heads */
#define PF_QB 8
#ifdef KC_X86
/* the score dot products of the batched attention: 4 x 8 partial sums (the token path's attn sums in order, so the
   scores differ from it in rounding; KINDI_CPU_PREFILL_ATTN=exact keeps the in-order sums) */
static __attribute__((target("avx2,fma"))) float pf_dot_avx2(const float* a, const float* b, int n){
  __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
  int j = 0;
  for(; j + 32 <= n; j += 32){
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 16), _mm256_loadu_ps(b + j + 16), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 24), _mm256_loadu_ps(b + j + 24), s3);
  }
  __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
  __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
  h = _mm_add_ps(h, _mm_movehl_ps(h, h)); h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
  float r = _mm_cvtss_f32(h);
  for(; j < n; ++j) r += a[j] * b[j];
  return r;
}
#endif
static int pf_attn_fast = -1;
static void pf_attn_all(Model* m, Layer* L, int pos, int nt, const PfView* v){
  const int NH = m->NH, NKV = m->NHKV, HD = m->HD, rh = m->rope_half, G = NH / NKV;
  #pragma omp for schedule(static)
  for(int u = 0; u < nt * (NH + NKV); ++u){
    const int t = u / (NH + NKV), r = u % (NH + NKV), ps = pos + t;
    const float* cs = m->cos_t + (size_t)ps * rh;
    const float* sn = m->sin_t + (size_t)ps * rh;
    float tmp[512];
    float* dst;
    if(r < NH){ rms_rows(PFV(v, t, B_QN) + (size_t)r * 2 * HD, L->q_norm, tmp, 1, HD); dst = PFV(v, t, B_QR) + (size_t)r * HD; }
    else { rms_rows(PFV(v, t, B_KR) + (size_t)(r - NH) * HD, L->k_norm, tmp, 1, HD); dst = PFV(v, t, B_KRO) + (size_t)(r - NH) * HD; }
    for(int j = 0; j < rh; ++j){
      const float a = tmp[j], b = tmp[j + rh];
      dst[j] = a * cs[j] - b * sn[j];
      dst[j + rh] = a * sn[j] + b * cs[j];
    }
    for(int j = 2 * rh; j < HD; ++j) dst[j] = tmp[j];
    if(r >= NH){
      const int kv = r - NH;
      uint16_t* K = L->Kc + ((size_t)ps * NKV + kv) * HD;
      uint16_t* V = L->Vc + ((size_t)ps * NKV + kv) * HD;
      for(int j = 0; j < HD; ++j){ K[j] = f2h(dst[j]); V[j] = f2h(PFV(v, t, B_VV)[(size_t)kv * HD + j]); }
    }
  }
  const int nb = (nt + PF_QB - 1) / PF_QB;
  #pragma omp for schedule(dynamic, 1)
  for(int u = 0; u < NKV * nb; ++u){
    const int kv = u % NKV, b = nb - 1 - u / NKV;              /* the longest blocks first */
    const int t0 = b * PF_QB, t1 = t0 + PF_QB < nt ? t0 + PF_QB : nt, nq = t1 - t0;
    const int n = pos + t1;                                    /* positions 0 .. n - 1 (the block's last token's) */
    float* sc = (float*)malloc(sizeof(float) * ((size_t)PF_QB * G * n + (size_t)PF_QB * G * HD + HD));
    float* acc = sc + (size_t)PF_QB * G * n;
    float* row = acc + (size_t)PF_QB * G * HD;
    for(int p = 0; p < n; ++p){
      const uint16_t* K = L->Kc + ((size_t)p * NKV + kv) * HD;
      for(int j = 0; j < HD; ++j) row[j] = h2f(K[j]);
      for(int q = 0; q < nq; ++q){
        if(p > pos + t0 + q) continue;
        for(int g = 0; g < G; ++g){
          const float* qv = PFV(v, t0 + q, B_QR) + (size_t)(kv * G + g) * HD;
          float a = 0.f;
#ifdef KC_X86
          if(pf_attn_fast) a = pf_dot_avx2(row, qv, HD);
          else
#endif
          for(int j = 0; j < HD; ++j) a += row[j] * qv[j];
          sc[((size_t)q * G + g) * n + p] = a * 0.0625f;
        }
      }
    }
    for(int q = 0; q < nq; ++q){
      const int nq_pos = pos + t0 + q + 1;
      for(int g = 0; g < G; ++g){
        float* s = sc + ((size_t)q * G + g) * n;
        float mx = -1e30f;
        for(int t = 0; t < nq_pos; ++t) mx = fmaxf(mx, s[t]);
        float tot = 0.f;
        for(int t = 0; t < nq_pos; ++t) tot += expf(s[t] - mx);
        for(int t = 0; t < nq_pos; ++t) s[t] = expf(s[t] - mx) / tot;
      }
    }
    memset(acc, 0, sizeof(float) * (size_t)PF_QB * G * HD);
    for(int p = 0; p < n; ++p){
      const uint16_t* V = L->Vc + ((size_t)p * NKV + kv) * HD;
      for(int j = 0; j < HD; ++j) row[j] = h2f(V[j]);
      for(int q = 0; q < nq; ++q){
        if(p > pos + t0 + q) continue;
        for(int g = 0; g < G; ++g){
          const float pt = sc[((size_t)q * G + g) * n + p];
          float* a = acc + ((size_t)q * G + g) * HD;
          for(int j = 0; j < HD; ++j) a[j] += pt * row[j];
        }
      }
    }
    for(int q = 0; q < nq; ++q)
      for(int g = 0; g < G; ++g){
        const int hh = kv * G + g;
        const float* qn = PFV(v, t0 + q, B_QN);
        float* at = PFV(v, t0 + q, B_ATT) + (size_t)hh * HD;
        const float* a = acc + ((size_t)q * G + g) * HD;
        for(int j = 0; j < HD; ++j) at[j] = a[j] * sigm(qn[(size_t)hh * 2 * HD + HD + j]);
      }
    free(sc);
  }
  #pragma omp for schedule(static)
  for(int t = 0; t < nt; ++t) fold1(m, PFV(v, t, B_ATT), m->sA, PFV(v, t, B_XP), NH * HD);
}

KC_API int kc_prefill_b(Model* m, int nt, const int* toks, int pos){
  if(nt < 1 || nt > PF_TMAX || pos < 0 || pos + nt > m->ctx) return -1;
  if(!pf_byte[1]) for(int v = 0; v < 256; ++v) pf_byte[v] = (uint32_t)pf_dec[v & 15] | ((uint32_t)pf_dec[v >> 4] << 16);
  pf_sizes(m);
  if(pf_cap < (size_t)nt * pf_off[PF_NBUF]){
    free(pf_mem); pf_cap = (size_t)nt * pf_off[PF_NBUF];
    pf_mem = (float*)calloc(pf_cap, sizeof(float));
    if(!pf_mem){ pf_cap = 0; return -2; }
  }
  const size_t W = pf_off[3] - pf_off[2];      /* the widest input (xp) */
  if(pf_i8 < 0){ const char* e = getenv("KINDI_CPU_PREFILL_I8"); pf_i8 = !(e && !strcmp(e, "0")); }
  if(pf_attn_fast < 0){ const char* e = getenv("KINDI_CPU_PREFILL_ATTN"); pf_attn_fast = !(e && !strcmp(e, "exact")) && kc_avx2_class(); }
  if(pf_kern < 0){ const char* e = getenv("KINDI_CPU_PREFILL_KERNEL"); pf_kern = !(e && !strcmp(e, "rows")); }
  if(pf_q16cap < (size_t)nt * W){
    free(pf_q16); pf_q16cap = (size_t)nt * W;
    pf_q16 = (int16_t*)malloc(sizeof(int16_t) * pf_q16cap);
    if(!pf_q16){ pf_q16cap = 0; return -2; }
  }
  if(pf_qcap < (size_t)nt * W){
    free(pf_q); free(pf_xs); free(pf_xsum); pf_qcap = (size_t)nt * W;
    pf_q = (int8_t*)malloc(pf_qcap); pf_xs = (float*)malloc(sizeof(float) * (pf_qcap / 128 + 64));
    pf_xsum = (int*)malloc(sizeof(int) * (pf_qcap / 128 + 64));
    if(!pf_q || !pf_xs || !pf_xsum){ pf_qcap = 0; return -2; }
  }
  for(int i = 0; i < PF_NBUF; ++i) pf_base.p[i] = *pf_slot(m, i);
  float *X[PF_TMAX], *o0[PF_TMAX], *o1[PF_TMAX], *o2[PF_TMAX];
  float* const* outs[3] = {o0, o1, o2};
#define PF_BUF(t, i) (pf_mem + (size_t)(t) * pf_off[PF_NBUF] + pf_off[i])
  for(int t = 0; t < nt; ++t) X[t] = PF_BUF(t, 2);                                   /* xp */
  PfView pv;
  for(int i = 0; i < PF_NBUF; ++i){ pv.p[i] = pf_mem + pf_off[i]; pv.ld[i] = pf_off[PF_NBUF]; }
  t_last = omp_get_wtime(); t_cur = 0;
  #pragma omp parallel
  {
    pf_embed_all(m, toks, nt);
    for(int il = 0; il < m->NL; ++il){
      Layer* L = m->L + il;
      pf_rmsfold_all(m, L->attn_norm, il > 0, nt);
      if(L->is_attn){
        const Mat* a3[3] = {&L->q, &L->k, &L->v};
        #pragma omp single
        for(int t = 0; t < nt; ++t){ o0[t] = PF_BUF(t, 11); o1[t] = PF_BUF(t, 12); o2[t] = PF_BUF(t, 13); }
        prefill_gemm(m, 3, a3, outs, X, nt);
        { const double t0 = omp_get_wtime(); pf_attn_all(m, L, pos, nt, &pv); if(omp_get_thread_num() == 0) kc_pf_attn_s += omp_get_wtime() - t0; }
        const Mat* a1[1] = {&L->o};
        #pragma omp single
        for(int t = 0; t < nt; ++t) o0[t] = PF_BUF(t, 3);                             /* y */
        prefill_gemm(m, 1, a1, outs, X, nt);
      } else {
        const Mat* a2[2] = {&L->qkv, &L->gate};
        #pragma omp single
        for(int t = 0; t < nt; ++t){ o0[t] = PF_BUF(t, 4); o1[t] = PF_BUF(t, 5); }
        prefill_gemm(m, 2, a2, outs, X, nt);
        { const double t0 = omp_get_wtime(); pf_gdn_all(m, L, nt, &pv); if(omp_get_thread_num() == 0) kc_pf_gdn_s += omp_get_wtime() - t0; }
        const Mat* a1[1] = {&L->ssm_out};
        #pragma omp single
        for(int t = 0; t < nt; ++t) o0[t] = PF_BUF(t, 3);
        prefill_gemm(m, 1, a1, outs, X, nt);
      }
      pf_rmsfold_all(m, L->post_norm, 1, nt);
      const Mat* f2[2] = {&L->ffg, &L->ffu};
      #pragma omp single
      for(int t = 0; t < nt; ++t){ o0[t] = PF_BUF(t, 17); o1[t] = PF_BUF(t, 18); }
      prefill_gemm(m, 2, f2, outs, X, nt);
      pf_ffn_b_all(m, nt);
      const Mat* f1[1] = {&L->ffd};
      #pragma omp single
      for(int t = 0; t < nt; ++t) o0[t] = PF_BUF(t, 3);
      prefill_gemm(m, 1, f1, outs, X, nt);
    }
  }
#undef PF_BUF
  kc_times[t_cur] += omp_get_wtime() - t_last;
  return 0;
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

/* Optional NPU GEMM (kindi/kcpu_npu.c npu_gemm, set by the loader): 0 when it handled the matrix */
typedef int (*kc_npu_fn)(int id, const float* X, int M, float* Y, int ldY);
static kc_npu_fn kc_npu_gemm;
/* Verification must use the decode arithmetic even after an NPU prefill. */
static int pf_verify;
KC_API void kc_set_npu(void* fn){ kc_npu_gemm = (kc_npu_fn)fn; }
/* Optional NPU attention for prompt chunks (kcpu_npu.c npu_attn): 0 when it filled ATT */
typedef int (*kc_npu_attn_fn)(int layer, int nlayers, const uint16_t* Kc, const uint16_t* Vc, int NKV, int HD, int NH,
                              int ctx, const float* QR, int M, int pos0, float* ATT);
static kc_npu_attn_fn kc_npu_attn;
KC_API void kc_set_npu_attn(void* fn){ kc_npu_attn = (kc_npu_attn_fn)fn; }
#ifdef KC_Q2
/* M tokens through one matrix: X [M][C] fp32 -> Y [M][R]. Quantised per (token, 128 columns) as the GEMV; each token's
   output equals kc_gemv's bit for bit. Scratch: kc_gq (grown on demand). */
static int8_t* kc_gq; static size_t kc_gq_n;
KC_API int kc_gemm(Model* m, const Mat* A, const float* X, int M, float* Y){
  if(!m || !A || !X || !Y || M <= 0) return -1;
  if(!pf_verify && A->npu && kc_npu_gemm && !kc_npu_gemm(A->npu - 1, X, M, Y, A->R)) return 0;
  const int C = A->C, G = C / 128;
  const size_t need = (size_t)M * C + (size_t)M * G * 8 + 64;
  if(kc_gq_n < need){ free(kc_gq); kc_gq = (int8_t*)malloc(need); kc_gq_n = need; if(!kc_gq) return -2; }
  int8_t* xq = kc_gq;
  float* dx = (float*)(((uintptr_t)(kc_gq + (size_t)M * C) + 15) & ~(uintptr_t)15);
  int32_t* xs = (int32_t*)(dx + (size_t)M * G);
  #pragma omp parallel
  {
    #pragma omp for schedule(static)
    for(int i = 0; i < M * G; ++i){
      const int t = i / G, g = i % G;
      q2_quant(X + (size_t)t * C, xq + (size_t)t * C, dx + (size_t)t * G, xs + (size_t)t * G, g, g + 1);
    }
    int a0, a1;
    wspan(A->R / 8, &a0, &a1);
    if(a1 > a0) (A->fmt ? gemmq5_impl : gemmq_impl)(A, Y, A->R, xq, dx, xs, M, a0, a1);
  }
  return 0;
}
#endif

#if defined(KC_Q2)
#include <pthread.h>
/* ---- the NPU queue for overlapped prompt chunks: one driver thread runs queued NPU products in order while the
   OpenMP threads do the CPU work of the other half-chunk; the driver only waits on the NPU workers (kcpu_npu.c) */
typedef struct { const Mat* A; const float* X; int M; float* Y; } PfJob;
static PfJob pfq[32];
static int pfq_n, pfq_done, pfq_err, pfq_started;
static pthread_mutex_t pfq_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pfq_cv = PTHREAD_COND_INITIALIZER;
static void* pfq_driver(void* arg){
  (void)arg;
  for(;;){
    pthread_mutex_lock(&pfq_mu);
    while(pfq_done >= pfq_n) pthread_cond_wait(&pfq_cv, &pfq_mu);
    const PfJob j = pfq[pfq_done % 32];
    pthread_mutex_unlock(&pfq_mu);
    const int rc = kc_npu_gemm(j.A->npu - 1, j.X, j.M, j.Y, j.A->R);
    pthread_mutex_lock(&pfq_mu);
    if(rc) pfq_err = rc;
    pfq_done++;
    pthread_cond_broadcast(&pfq_cv);
    pthread_mutex_unlock(&pfq_mu);
  }
  return NULL;
}
static void pfq_push(const Mat* A, const float* X, int M, float* Y){
  pthread_mutex_lock(&pfq_mu);
  if(!pfq_started){ pthread_t th; pthread_create(&th, NULL, pfq_driver, NULL); pthread_detach(th); pfq_started = 1; }
  pfq[pfq_n % 32] = (PfJob){A, X, M, Y};
  pfq_n++;
  pthread_cond_broadcast(&pfq_cv);
  pthread_mutex_unlock(&pfq_mu);
}
static void pfq_wait(int n){                 /* until the first n queued products are done */
  pthread_mutex_lock(&pfq_mu);
  while(pfq_done < n) pthread_cond_wait(&pfq_cv, &pfq_mu);
  pthread_mutex_unlock(&pfq_mu);
}

/* One GDN layer for M prompt tokens in two halves, overlapped: while the NPU computes one half's products, the CPU
   runs the other half's GDN, norms or SiLU and fold. Every matrix of the layer must be on the NPU. Inputs: XN and
   XP (the input norm, already done); H and Y (residual and the previous block's output, per token). Output: Y
   (this layer's FFN), H updated. The arithmetic per token is the non-overlapped path's. */
static float *pp_mx, *pp_g, *pp_u, *pp_fx; static size_t pp_n;
static int pf_gdn_layer_pipe(Model* m, Layer* L, int M, float* H, float* Y, float* XN, float* XP, float* A1, float* A2){
  const int D = m->D, NFF = m->NFF, VH = m->NV * m->HK, half = (M / 2 + 31) / 32 * 32;
  const int t0[2] = {0, half < M ? half : M}, t1[2] = {half < M ? half : M, M};
  const size_t need = (size_t)M * VH + 3 * (size_t)M * NFF;
  if(pp_n < need){
    free(pp_mx); pp_mx = (float*)malloc(sizeof(float) * need); pp_n = pp_mx ? need : 0; if(!pp_mx) return -3;
    pp_g = pp_mx + (size_t)M * VH; pp_u = pp_g + (size_t)M * NFF; pp_fx = pp_u + (size_t)M * NFF;
  }
  pthread_mutex_lock(&pfq_mu); const int base = pfq_n; pfq_err = 0; pthread_mutex_unlock(&pfq_mu);
  int q = base;                                          /* queue index of the next product */
  int done_in[2], done_o[2], done_gu[2];
  for(int h = 0; h < 2; ++h){                            /* input products of both halves */
    const int a = t0[h], n = t1[h] - a;
    if(n <= 0){ done_in[h] = q; continue; }
    pfq_push(&L->qkv, XP + (size_t)a * D, n, A1 + (size_t)a * L->qkv.R);
    pfq_push(&L->gate, XP + (size_t)a * D, n, A2 + (size_t)a * L->gate.R);
    q += 2; done_in[h] = q;
  }
  for(int h = 0; h < 2; ++h){                            /* GDN per half, then its output product */
    const int a = t0[h], n = t1[h] - a;
    if(n <= 0){ done_o[h] = q; continue; }
    pfq_wait(done_in[h]);
    PfView v;
    if(pf_view_scratch(m, n, &v)) return -3;
    v.p[B_XN] = XN + (size_t)a * D; v.ld[B_XN] = D;
    v.p[B_QKV] = A1 + (size_t)a * L->qkv.R; v.ld[B_QKV] = L->qkv.R;
    v.p[B_ZV] = A2 + (size_t)a * L->gate.R; v.ld[B_ZV] = L->gate.R;
    v.p[B_XP] = pp_mx + (size_t)a * VH; v.ld[B_XP] = VH;
    #pragma omp parallel
    pf_gdn_all(m, L, n, &v);
    pfq_push(&L->ssm_out, pp_mx + (size_t)a * VH, n, Y + (size_t)a * D);
    q += 1; done_o[h] = q;
  }
  for(int h = 0; h < 2; ++h){                            /* FFN norm per half, then gate and up */
    const int a = t0[h], n = t1[h] - a;
    if(n <= 0){ done_gu[h] = q; continue; }
    pfq_wait(done_o[h]);
    #pragma omp parallel
    for(int t = a; t < a + n; ++t){
      #pragma omp single
      { m->h = H + (size_t)t * D; m->y = Y + (size_t)t * D; }
      rmsfold(m, L->post_norm, 1);
      #pragma omp for schedule(static)
      for(int e = 0; e < D; ++e) XP[(size_t)t * D + e] = m->xp[e];
    }
    pfq_push(&L->ffg, XP + (size_t)a * D, n, pp_g + (size_t)a * NFF);
    pfq_push(&L->ffu, XP + (size_t)a * D, n, pp_u + (size_t)a * NFF);
    q += 2; done_gu[h] = q;
  }
  for(int h = 0; h < 2; ++h){                            /* SiLU product and fold per half, then down */
    const int a = t0[h], n = t1[h] - a;
    if(n <= 0) continue;
    pfq_wait(done_gu[h]);
    #pragma omp parallel
    for(int t = a; t < a + n; ++t){
      #pragma omp for schedule(static)
      for(int eb = 0; eb < (NFF + 255) / 256; ++eb)
        silu_mul(m->m, pp_g + (size_t)t * NFF, pp_u + (size_t)t * NFF, eb * 256, eb * 256 + 256 < NFF ? eb * 256 + 256 : NFF);
      fold(m, m->m, m->sF, m->xp, NFF);
      #pragma omp for schedule(static)
      for(int e = 0; e < NFF; ++e) pp_fx[(size_t)t * NFF + e] = m->xp[e];
    }
    pfq_push(&L->ffd, pp_fx + (size_t)a * NFF, n, Y + (size_t)a * D);
    q += 1;
  }
  pfq_wait(q);
  return pfq_err ? -4 : 0;
}
#endif
#ifdef KC_Q2
/* ------------------------------------------------------------------------------------------- prompt chunks
   kc_prefill: M prompt tokens at positions pos0.. layer by layer. Every matrix goes through kc_gemm for all M tokens
   at once (the NPU when it holds the matrix, else the batched NEON GEMM, which equals the GEMV bit for bit); norms,
   the GDN recurrence and attention run token by token in order, with the same code as kc_step. With the NPU off the
   residuals, states, caches and logits are the ones kc_step gives. head != 0: the last token's logits and the greedy
   token are returned. */
static float* pf_buf; static size_t pf_n;
static int pf_mm(Model* m, const Mat* A, const float* X, int M, float* Y){
  static int dbg = -1;
  if(dbg < 0) dbg = getenv("KC_PF_GEMV") != NULL;
  if(!dbg) return kc_gemm(m, A, X, M, Y);
  for(int t = 0; t < M; ++t) kc_gemv(m, A, X + (size_t)t * A->C, Y + (size_t)t * A->R);
  return 0;
}
static void pf_rows(float* dst, const float* src, int n){ memcpy(dst, src, sizeof(float) * n); }
static float* pf_all;          /* kc_prefill_all: logits of every token [M][head.R] */
static int pf_gdn_on = -1, pf_pipe_on = -1;
KC_API int kc_prefill(Model* m, const int* toks, int M, int pos0, int head){
  if(pf_gdn_on < 0){ const char* e = getenv("KINDI_PF_GDN"); pf_gdn_on = !(e && !strcmp(e, "0")); }
  /* KINDI_PF_PIPE=1 only (parked for 1.1): the overlap hard-reset an Orange Pi 5 twice (RK3588, all four A76 cores and
     the three NPU cores at full load at once; no kernel log: a power or thermal limit). Never a default. */
  if(pf_pipe_on < 0){ const char* e = getenv("KINDI_PF_PIPE"); pf_pipe_on = e && !strcmp(e, "1"); }
  if(!m || !toks || M <= 0 || pos0 + M > m->ctx) return -2;
  const int D = m->D, NFF = m->NFF, VH = m->NV * m->HK, AH = m->NH * m->HD;
  int XW = D > NFF ? D : NFF;
  if(VH > XW) XW = VH;
  if(AH > XW) XW = AH;
  const int P1 = 2 * m->NK * m->HK + VH > m->NH * 2 * m->HD ? 2 * m->NK * m->HK + VH : m->NH * 2 * m->HD;   /* qkv or q */
  const int P2 = VH > m->NHKV * m->HD ? VH : m->NHKV * m->HD;                                              /* zv or k */
  const int P3 = m->NHKV * m->HD;                                                                            /* v */
  const size_t need = (size_t)M * (3 * (size_t)D + 2 * (size_t)XW + NFF + P1 + P2 + P3);
  if(pf_n < need){ free(pf_buf); pf_buf = (float*)malloc(sizeof(float) * need); pf_n = need; if(!pf_buf) return -3; }
  float *H = pf_buf, *Y = H + (size_t)M * D, *XN = Y + (size_t)M * D, *XP = XN + (size_t)M * D, *XQ = XP + (size_t)M * XW;
  float *F2 = XQ + (size_t)M * XW, *A1 = F2 + (size_t)M * NFF, *A2 = A1 + (size_t)M * P1, *A3 = A2 + (size_t)M * P2;
  float* const h0 = m->h; float* const y0 = m->y;
  int best = -1;
  t_last = omp_get_wtime(); t_cur = 0;
  #pragma omp parallel
  for(int t = 0; t < M; ++t){
    embed(m, toks[t]);
    #pragma omp for schedule(static)
    for(int e = 0; e < D; ++e) H[(size_t)t * D + e] = m->h[e];
  }
  for(int il = 0; il < m->NL; ++il){
    Layer* L = m->L + il;
    /* input norm per token -> XN, XP (folded); H updated with the previous block's output */
    #pragma omp parallel for schedule(static)
    for(int t = 0; t < M; ++t){
      const size_t off = (size_t)t * D;
      pf_norm_row(m, L->attn_norm, il > 0, H + off, Y + off, XN + off, XP + off);
    }
    TS(2);
    /* GDN layers with every matrix on the NPU: two half-chunks overlapped (opt-in KINDI_PF_PIPE=1, see above) */
    if(!pf_verify && !L->is_attn && pf_pipe_on && kc_npu_gemm && M >= 64 && L->qkv.npu && L->gate.npu && L->ssm_out.npu && L->ffg.npu &&
       L->ffu.npu && L->ffd.npu){
      const int r = pf_gdn_layer_pipe(m, L, M, H, Y, XN, XP, A1, A2);
      if(r){ m->h = h0; m->y = y0; return r; }
      continue;
    }
    int rc = 0;
    if(L->is_attn){
      rc |= pf_mm(m, &L->q, XP, M, A1); rc |= pf_mm(m, &L->k, XP, M, A2); rc |= pf_mm(m, &L->v, XP, M, A3);
    } else {
      rc |= pf_mm(m, &L->qkv, XP, M, A1); rc |= pf_mm(m, &L->gate, XP, M, A2);
    }
    if(rc){ m->h = h0; m->y = y0; return -4; }
    /* attention on the NPU: q/k norms, rotary and the K/V cache per token, then QK^T, softmax and PV for the whole
       chunk (QR in F2, the weighted values in XP), then the output gate and the fold per token */
    if(!pf_verify && L->is_attn && kc_npu_attn && NFF >= AH){
      float *QR = F2, *ATT = XP;
      #pragma omp parallel for schedule(static)
      for(int t = 0; t < M; ++t){
        for(int r = 0; r < m->NH + m->NHKV; ++r)
          attn_pre_head(m, L, pos0 + t, r, A1 + (size_t)t * L->q.R, A2 + (size_t)t * L->k.R,
                        A3 + (size_t)t * L->v.R, QR + (size_t)t * AH, NULL);
      }
      if(!kc_npu_attn(il, m->NL, L->Kc, L->Vc, m->NHKV, m->HD, m->NH, m->ctx, QR, M, pos0, ATT)){
        const int HD = m->HD;
        #pragma omp parallel for schedule(static)
        for(int t = 0; t < M; ++t){
          float* att = ATT + (size_t)t * AH;
          const float* q = A1 + (size_t)t * L->q.R;
          for(int h = 0; h < m->NH; ++h)
            for(int j = 0; j < HD; ++j) att[h * HD + j] *= sigm(q[(2 * h + 1) * HD + j]);
          fold1(m, att, m->sA, XQ + (size_t)t * XW, AH);
        }
        goto mixer_done;
      }
    }
    /* GDN for the whole chunk (KINDI_PF_GDN=0: per token) */
    if(!L->is_attn && pf_gdn_on){
      PfView v;
      if(!pf_view_scratch(m, M, &v)){
        v.p[B_XN] = XN; v.ld[B_XN] = D; v.p[B_QKV] = A1; v.ld[B_QKV] = L->qkv.R; v.p[B_ZV] = A2; v.ld[B_ZV] = L->gate.R;
        v.p[B_XP] = XQ; v.ld[B_XP] = XW;
        TS(3);
        #pragma omp parallel
        pf_gdn_all(m, L, M, &v);
        goto mixer_done;
      }
    }
    /* the mixer per token, in order (recurrent state / K-V cache); its folded output -> XQ */
    kc_bmode = 1;
    #pragma omp parallel
    for(int t = 0; t < M; ++t){
      #pragma omp single
      {
        if(L->is_attn){ pf_rows(m->qn, A1 + (size_t)t * L->q.R, L->q.R); pf_rows(m->kr, A2 + (size_t)t * L->k.R, L->k.R); pf_rows(m->vv, A3 + (size_t)t * L->v.R, L->v.R); }
        else { pf_rows(m->qkv, A1 + (size_t)t * L->qkv.R, L->qkv.R); pf_rows(m->zv, A2 + (size_t)t * L->gate.R, L->gate.R); }
        pf_rows(m->xn, XN + (size_t)t * D, D);
      }
      if(L->is_attn) attn(m, L, pos0 + t, 0); else gdn(m, L, 0);
      const int W = L->is_attn ? AH : VH;
      #pragma omp for schedule(static)
      for(int e = 0; e < W; ++e) XQ[(size_t)t * XW + e] = m->xp[e];
    }
    kc_bmode = 0;
  mixer_done:
    TS(2);
    /* output projection: XQ rows are XW apart, the GEMM wants them packed */
    {
      const Mat* O = L->is_attn ? &L->o : &L->ssm_out;
      if(O->C != XW) for(int t = 1; t < M; ++t) memmove(XQ + (size_t)t * O->C, XQ + (size_t)t * XW, sizeof(float) * O->C);
      if(pf_mm(m, O, XQ, M, Y)){ m->h = h0; m->y = y0; return -4; }
    }
    /* FFN: norm per token, gate and up batched, SiLU product and fold per token, down batched */
    #pragma omp parallel for schedule(static)
    for(int t = 0; t < M; ++t){
      const size_t off = (size_t)t * D;
      pf_norm_row(m, L->post_norm, 1, H + off, Y + off, XN + off, XP + off);
    }
    TS(2);
    if(pf_mm(m, &L->ffg, XP, M, XQ) || pf_mm(m, &L->ffu, XP, M, F2)){ m->h = h0; m->y = y0; return -4; }
    #pragma omp parallel for schedule(static)
    for(int t = 0; t < M; ++t){
      const size_t off = (size_t)t * NFF;
      float* gate = XQ + off;
      silu_mul(gate, gate, F2 + off, 0, NFF);
      fold1(m, gate, m->sF, XP + off, NFF);
    }
    TS(5);
    if(pf_mm(m, &L->ffd, XP, M, Y)){ m->h = h0; m->y = y0; return -4; }
  }
  if(pf_all){                    /* every token's logits (the token gate): out_norm per token, the head batched */
    #pragma omp parallel for schedule(static)
    for(int t = 0; t < M; ++t){
      const size_t off = (size_t)t * D;
      pf_norm_row(m, m->out_norm, 1, H + off, Y + off, XN + off, XP + off);
      memset(Y + off, 0, (size_t)D * sizeof(float));  /* h has y now */
    }
    if(pf_mm(m, &m->head, XP, M, pf_all)){ m->h = h0; m->y = y0; return -4; }
  }
  /* the residual after the last block (as kc_step leaves it) and the last token's head */
  #pragma omp parallel
  {
    #pragma omp single
    { m->h = H + (size_t)(M - 1) * D; m->y = Y + (size_t)(M - 1) * D; }
    if(head) head_body(m, 1, &best);
    else {
      #pragma omp single
      { for(int e = 0; e < D; ++e) m->h[e] += m->y[e]; }
    }
  }
  memcpy(h0, m->h, sizeof(float) * D); memcpy(y0, m->y, sizeof(float) * D);
  m->h = h0; m->y = y0;
  kc_times[t_cur] += omp_get_wtime() - t_last;
  return best;
}
#endif

#ifdef KC_Q2
KC_API int kc_prefill_all(Model* m, const int* toks, int M, int pos0, float* logits){
  pf_all = logits;
  const int r = kc_prefill(m, toks, M, pos0, 1);
  pf_all = NULL;
  return r;
}
/* The batched head already produced every row. Skip the extra final GEMV. */
KC_API int kc_verify(Model* m, const int* toks, int M, int pos0, float* logits){
  pf_verify = 1;
  pf_all = logits;
  const int r = kc_prefill(m, toks, M, pos0, 0);
  pf_all = NULL;
  pf_verify = 0;
  return r;
}

#endif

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
#if defined(__aarch64__)
  return 0;
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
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
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
  return "aarch64-dotprod";
#elif defined(__aarch64__)
  return "aarch64";
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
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

/* weight layout the loader must produce: 0 = perm8 pair codes (x86, plain C), 1 = q2 sdot order (AArch64) */
KC_API int kc_layout(void){
#ifdef KC_Q2
  return 1;
#else
  return 0;
#endif
}

KC_API int kc_sizeof_model(void){ return (int)sizeof(Model); }
KC_API int kc_sizeof_layer(void){ return (int)sizeof(Layer); }
