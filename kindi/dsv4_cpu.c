/* dsv4_cpu.c - CPU matrix-vector kernels for DeepSeek-V4 K160 (GGUF types 0/1/8/10/16/30).
 *
 * The layouts are the ones verified bit-exactly in inkling2_deq.h / qwen4exp_quant.py:
 *   ty 8  Q8_0:   34 B / 32 values (fp16 d + 32 int8)
 *   ty 10 Q2_K:   84 B / 256 (16 scale bytes, 64 2-bit bytes, fp16 d, fp16 dmin)
 *   ty 16 IQ2_XXS:66 B / 256 (fp16 d, 16 uint32 code pairs, grid + 7-bit signs)
 * The q8 activation is the engine's (per-32 amax/127, int8 q, fp32 scale).
 * Each output is acc = fma(scale, integer-dot, acc) in block order, the same
 * factorization as the GPU moe_block_acc, so a CPU tensor is comparable to the
 * GPU/GGX path instead of a different dequantisation.
 *
 * AVX2 path (Zen 3 / this machine): the integer dot stays integer
 * (vpmaddubsw + vpmaddwd), the per-block scale is applied in float lanes and
 * reduced once per row. dsv4_mv_batch runs N tokens against one weight load,
 * which is the MTP verify-pass kernel (the 8.25 GB dense is read once for the
 * whole draft block instead of once per token).
 *
 * Build (static runtime, OpenMP):
 *   gcc -O3 -march=native -fopenmp -shared -static-libgcc -static-libgomp \
 *       -o dsv4_cpu.dll kindi/dsv4_cpu.c -I kindi
 */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include "inkling2_deq.h"

#define DSV4_MAXT 8

static inline uint32_t rd32(const uint8_t* p) {
    uint32_t v; memcpy(&v, p, 4); return v;
}

size_t dsv4_row_bytes(int ty, int cols) {
    if (ty == 0) return (size_t)cols * 4;
    if (ty == 1 || ty == 30) return (size_t)cols * 2;
    if (ty == 8) return (size_t)(cols / 32) * 34;
    if (ty == 10) return (size_t)(cols / 256) * 84;
    if (ty == 16) return (size_t)(cols / 256) * 66;
    return (size_t)(cols / 256) * 84;
}

/* ------------------------------------------------------------ scalar ref --- */

static inline int dot4_i8(int a, int b) {
    int s = 0;
    for (int i = 0; i < 4; i++) s += (int)(int8_t)(a >> (8 * i)) * (int)(int8_t)(b >> (8 * i));
    return s;
}
static inline int dot8_i8(const int8_t* a, const int8_t* b) {
    int s = 0;
    for (int i = 0; i < 8; i++) s += (int)a[i] * (int)b[i];
    return s;
}

static float row_dot(int ty, const uint8_t* r, int cols, const int8_t* xq, const float* xs,
                     const float* xf) {
    const int nb = cols / 32;
    float acc = 0.f;
    if (ty == 0) {
        const float* w = (const float*)r;
        for (int c = 0; c < cols; c++) acc = fmaf(w[c], xf[c], acc);
        return acc;
    }
    if (ty == 1) {
        const uint16_t* w = (const uint16_t*)r;
        for (int c = 0; c < cols; c++) acc = fmaf(ikdeq_h2f(w[c]), xf[c], acc);
        return acc;
    }
    if (ty == 30) {
        for (int c = 0; c < cols; c++) acc = fmaf(ikdeq_bf16(r + 2 * c), xf[c], acc);
        return acc;
    }
    if (ty == 8) {
        for (int b = 0; b < nb; b++) {
            const uint8_t* blk = r + (size_t)b * 34;
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const int32_t* q = (const int32_t*)(blk + 2);
            const int32_t* x = (const int32_t*)(xq + 32 * b);
            int s = 0;
            for (int i = 0; i < 8; i++) s += dot4_i8(q[i], x[i]);
            acc = fmaf(d * xs[b], (float)s, acc);
        }
        return acc;
    }
    if (ty == 16) {
        for (int b = 0; b < nb; b++) {
            const int s = b & 7, sb = b >> 3;
            const uint8_t* blk = r + (size_t)sb * 66;
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const uint8_t* q = blk + 2;
            const uint32_t lo = rd32(q + 8 * s), hi = rd32(q + 8 * s + 4);
            const float db = d * (0.5f + (float)(hi >> 28)) * 0.25f;
            int32_t S = 0;
            for (int g = 0; g < 4; g++) {
                const int gi = (int)((lo >> (8 * g)) & 0xFF);
                const int si = (int)((hi >> (7 * g)) & 0x7F);
                const uint8_t sg = ikdeq_ksigns[si];
                int8_t w8[8];
                for (int j = 0; j < 8; j++)
                    w8[j] = (int8_t)(ik_grid_iq2xxs[gi * 8 + j] * (((sg >> j) & 1) ? -1 : 1));
                S += dot8_i8(w8, xq + 32 * b + g * 8);
            }
            acc = fmaf(xs[b], db * (float)S, acc);
        }
        return acc;
    }
    /* Q2_K (10) and the default K-quant layout */
    for (int b = 0; b < nb; b++) {
        const int j = b & 7, n = j >> 2, g = j & 3;
        const uint8_t* s = r + (size_t)(b >> 3) * 84;
        const uint8_t* w0 = s + 16 + n * 32;
        const uint8_t* w1 = w0 + 16;
        const int32_t* x = (const int32_t*)(xq + 32 * b);
        int S0 = 0, S1 = 0, X0 = 0, X1 = 0;
        for (int k = 0; k < 4; k++) {
            const int q0 = (*(const int32_t*)(w0 + 4 * k) >> (2 * g)) & 0x03030303;
            const int q1 = (*(const int32_t*)(w1 + 4 * k) >> (2 * g)) & 0x03030303;
            S0 += dot4_i8(q0, x[k]);
            S1 += dot4_i8(q1, x[k + 4]);
            X0 += dot4_i8(x[k], 0x01010101);
            X1 += dot4_i8(x[k + 4], 0x01010101);
        }
        const int c0 = s[n * 8 + g * 2], c1 = s[n * 8 + g * 2 + 1];
        const float d = ikdeq_h2f((uint16_t)(s[80] | (s[81] << 8)));
        const float dm = ikdeq_h2f((uint16_t)(s[82] | (s[83] << 8)));
        const float v = (d * (float)(c0 & 15)) * (float)S0 - (dm * (float)(c0 >> 4)) * (float)X0
                      + (d * (float)(c1 & 15)) * (float)S1 - (dm * (float)(c1 >> 4)) * (float)X1;
        acc = fmaf(xs[b], v, acc);
    }
    return acc;
}

/* ---------------------------------------------------------------- AVX2 ---- */

#if defined(__AVX2__)

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
static inline float hsum128_ps(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

#define Q8_BLOCK(bi) \
    const uint8_t* blk = r + (size_t)(bi) * 34; \
    const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8))); \
    const __m256i w = _mm256_loadu_si256((const __m256i*)(blk + 2)); \
    const __m256i aw = _mm256_sign_epi8(w, w)

#define Q8_DOT(bi, k, fv) do { \
    const __m256i x = _mm256_loadu_si256((const __m256i*)(xq + (size_t)(k) * cols + 32 * (bi))); \
    const __m256i sx = _mm256_sign_epi8(x, w); \
    const __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones); \
    fv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), \
                         _mm256_set1_ps(d * xs[(size_t)(k) * nb + (bi)]), fv); \
} while (0)

static void q8_row_batch(const uint8_t* r, int cols, const int8_t* xq, const float* xs,
                         int ntok, float* out) {
    const int nb = cols / 32;
    const __m256i ones = _mm256_set1_epi16(1);
    if (ntok == 1) {
        __m256 f0 = _mm256_setzero_ps(), f1 = f0, f2 = f0, f3 = f0;
        int b = 0;
        for (; b + 4 <= nb; b += 4) {
            { Q8_BLOCK(b + 0); Q8_DOT(b + 0, 0, f0); }
            { Q8_BLOCK(b + 1); Q8_DOT(b + 1, 0, f1); }
            { Q8_BLOCK(b + 2); Q8_DOT(b + 2, 0, f2); }
            { Q8_BLOCK(b + 3); Q8_DOT(b + 3, 0, f3); }
        }
        for (; b < nb; b++) { Q8_BLOCK(b); Q8_DOT(b, 0, f0); }
        out[0] = hsum256_ps(_mm256_add_ps(_mm256_add_ps(f0, f1), _mm256_add_ps(f2, f3)));
        return;
    }
    if (ntok == 6) {
        __m256 f0 = _mm256_setzero_ps(), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0;
        for (int b = 0; b < nb; b++) {
            Q8_BLOCK(b);
            Q8_DOT(b, 0, f0); Q8_DOT(b, 1, f1); Q8_DOT(b, 2, f2);
            Q8_DOT(b, 3, f3); Q8_DOT(b, 4, f4); Q8_DOT(b, 5, f5);
        }
        out[0] = hsum256_ps(f0); out[1] = hsum256_ps(f1); out[2] = hsum256_ps(f2);
        out[3] = hsum256_ps(f3); out[4] = hsum256_ps(f4); out[5] = hsum256_ps(f5);
        return;
    }
    __m256 facc[DSV4_MAXT];
    for (int t = 0; t < ntok; t++) facc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        Q8_BLOCK(b);
        for (int t = 0; t < ntok; t++) Q8_DOT(b, t, facc[t]);
    }
    for (int t = 0; t < ntok; t++) out[t] = hsum256_ps(facc[t]);
}

#define Q2K_BLOCK(bi) \
    const int j = (bi) & 7, n = j >> 2, g = j & 3; \
    const uint8_t* s = r + (size_t)((bi) >> 3) * 84; \
    const uint8_t* w0 = s + 16 + n * 32; \
    const uint8_t* w1 = w0 + 16; \
    __m128i q0 = _mm_loadu_si128((const __m128i*)w0); \
    __m128i q1 = _mm_loadu_si128((const __m128i*)w1); \
    if (g) { q0 = _mm_srli_epi16(q0, 2 * g); q1 = _mm_srli_epi16(q1, 2 * g); } \
    q0 = _mm_and_si128(q0, m0303); \
    q1 = _mm_and_si128(q1, m0303); \
    const int c0 = s[n * 8 + g * 2], c1 = s[n * 8 + g * 2 + 1]; \
    const float dd = ikdeq_h2f((uint16_t)(s[80] | (s[81] << 8))); \
    const float dm = ikdeq_h2f((uint16_t)(s[82] | (s[83] << 8))); \
    const __m128 A0 = _mm_set1_ps(dd * (float)(c0 & 15)); \
    const __m128 B0 = _mm_set1_ps(dm * (float)(c0 >> 4)); \
    const __m128 A1 = _mm_set1_ps(dd * (float)(c1 & 15)); \
    const __m128 B1 = _mm_set1_ps(dm * (float)(c1 >> 4))

#define Q2K_DOT(bi, k, fv) do { \
    const int8_t* xp = xq + (size_t)(k) * cols + 32 * (bi); \
    const __m128i x0 = _mm_loadu_si128((const __m128i*)xp); \
    const __m128i x1 = _mm_loadu_si128((const __m128i*)(xp + 16)); \
    __m128 t0 = _mm_cvtepi32_ps(_mm_madd_epi16(_mm_maddubs_epi16(q0, x0), ones16)); \
    t0 = _mm_fnmadd_ps( \
        _mm_cvtepi32_ps(_mm_madd_epi16(_mm_maddubs_epi16(ones8, x0), ones16)), B0, \
        _mm_mul_ps(t0, A0)); \
    __m128 t1 = _mm_cvtepi32_ps(_mm_madd_epi16(_mm_maddubs_epi16(q1, x1), ones16)); \
    t1 = _mm_fnmadd_ps( \
        _mm_cvtepi32_ps(_mm_madd_epi16(_mm_maddubs_epi16(ones8, x1), ones16)), B1, \
        _mm_mul_ps(t1, A1)); \
    fv = _mm_add_ps(fv, _mm_mul_ps(_mm_add_ps(t0, t1), \
                                   _mm_set1_ps(xs[(size_t)(k) * nb + (bi)]))); \
} while (0)

static void q2k_row_batch(const uint8_t* r, int cols, const int8_t* xq, const float* xs,
                          int ntok, float* out) {
    const int nb = cols / 32;
    const __m128i ones16 = _mm_set1_epi16(1);
    const __m128i ones8 = _mm_set1_epi8(1);
    const __m128i m0303 = _mm_set1_epi16(0x0303);
    if (ntok == 1) {
        __m128 f0 = _mm_setzero_ps(), f1 = f0;
        int b = 0;
        for (; b + 2 <= nb; b += 2) {
            { Q2K_BLOCK(b + 0); Q2K_DOT(b + 0, 0, f0); }
            { Q2K_BLOCK(b + 1); Q2K_DOT(b + 1, 0, f1); }
        }
        for (; b < nb; b++) { Q2K_BLOCK(b); Q2K_DOT(b, 0, f0); }
        out[0] = hsum128_ps(_mm_add_ps(f0, f1));
        return;
    }
    if (ntok == 6) {
        __m128 f0 = _mm_setzero_ps(), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0;
        for (int b = 0; b < nb; b++) {
            Q2K_BLOCK(b);
            Q2K_DOT(b, 0, f0); Q2K_DOT(b, 1, f1); Q2K_DOT(b, 2, f2);
            Q2K_DOT(b, 3, f3); Q2K_DOT(b, 4, f4); Q2K_DOT(b, 5, f5);
        }
        out[0] = hsum128_ps(f0); out[1] = hsum128_ps(f1); out[2] = hsum128_ps(f2);
        out[3] = hsum128_ps(f3); out[4] = hsum128_ps(f4); out[5] = hsum128_ps(f5);
        return;
    }
    __m128 facc[DSV4_MAXT];
    for (int t = 0; t < ntok; t++) facc[t] = _mm_setzero_ps();
    for (int b = 0; b < nb; b++) {
        Q2K_BLOCK(b);
        for (int t = 0; t < ntok; t++) Q2K_DOT(b, t, facc[t]);
    }
    for (int t = 0; t < ntok; t++) out[t] = hsum128_ps(facc[t]);
}

/* IQ2_XXS: the 128 sign patterns are sg = si | parity(si)<<7; expand to a
 * per-byte 0x00/0xFF mask once, then signed8 = (grid ^ mask) - mask per byte. */
static uint8_t iq2_mask[128 * 8];
static int iq2_ready = 0;

static void iq2_init(void) {
    if (iq2_ready) return;
#ifdef _OPENMP
    #pragma omp critical(dsv4_iq2_init)
#endif
    {
        if (!iq2_ready) {
            for (int si = 0; si < 128; si++) {
                const uint8_t sg = ikdeq_ksigns[si];
                for (int j = 0; j < 8; j++)
                    iq2_mask[si * 8 + j] = ((sg >> j) & 1) ? 0xFF : 0x00;
            }
            iq2_ready = 1;
        }
    }
}

static inline __m128i iq2_signed8(int gi, int si) {
    uint64_t a, m;
    memcpy(&a, ik_grid_iq2xxs + (size_t)gi * 8, 8);
    memcpy(&m, iq2_mask + (size_t)si * 8, 8);
    const __m128i va = _mm_cvtsi64_si128((long long)a);
    const __m128i vm = _mm_cvtsi64_si128((long long)m);
    return _mm_sub_epi8(_mm_xor_si128(va, vm), vm);
}

static inline __m128 dot16_ps(__m128i w, __m128i x, __m128i ones16) {
    const __m128i aw = _mm_sign_epi8(w, w);
    const __m128i sx = _mm_sign_epi8(x, w);
    return _mm_cvtepi32_ps(_mm_madd_epi16(_mm_maddubs_epi16(aw, sx), ones16));
}

#define IQ2_BLOCK(bi) \
    const int bi_ = (bi), s_ = bi_ & 7, sb_ = bi_ >> 3; \
    const uint8_t* blk = r + (size_t)sb_ * 66; \
    const float d_ = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8))); \
    const uint8_t* q_ = blk + 2; \
    const uint32_t lo_ = rd32(q_ + 8 * s_), hi_ = rd32(q_ + 8 * s_ + 4); \
    const float db_ = d_ * (0.5f + (float)(hi_ >> 28)) * 0.25f; \
    const __m128i w0 = _mm_unpacklo_epi64( \
        iq2_signed8((int)(lo_ & 0xFF), (int)(hi_ & 0x7F)), \
        iq2_signed8((int)((lo_ >> 8) & 0xFF), (int)((hi_ >> 7) & 0x7F))); \
    const __m128i w1 = _mm_unpacklo_epi64( \
        iq2_signed8((int)((lo_ >> 16) & 0xFF), (int)((hi_ >> 14) & 0x7F)), \
        iq2_signed8((int)((lo_ >> 24) & 0xFF), (int)((hi_ >> 21) & 0x7F)))

#define IQ2_DOT(bi, k, fv) do { \
    const int8_t* xp = xq + (size_t)(k) * cols + 32 * (bi); \
    const __m128i x0 = _mm_loadu_si128((const __m128i*)xp); \
    const __m128i x1 = _mm_loadu_si128((const __m128i*)(xp + 16)); \
    const __m128 f = _mm_add_ps(dot16_ps(w0, x0, ones16), dot16_ps(w1, x1, ones16)); \
    fv = _mm_fmadd_ps(f, _mm_set1_ps(db_ * xs[(size_t)(k) * nb + (bi)]), fv); \
} while (0)

static void iq2_row_batch(const uint8_t* r, int cols, const int8_t* xq, const float* xs,
                          int ntok, float* out) {
    const int nb = cols / 32;
    const __m128i ones16 = _mm_set1_epi16(1);
    if (ntok == 1) {
        __m128 f0 = _mm_setzero_ps(), f1 = f0;
        int b = 0;
        for (; b + 2 <= nb; b += 2) {
            { IQ2_BLOCK(b + 0); IQ2_DOT(b + 0, 0, f0); }
            { IQ2_BLOCK(b + 1); IQ2_DOT(b + 1, 0, f1); }
        }
        for (; b < nb; b++) { IQ2_BLOCK(b); IQ2_DOT(b, 0, f0); }
        out[0] = hsum128_ps(_mm_add_ps(f0, f1));
        return;
    }
    if (ntok == 6) {
        __m128 f0 = _mm_setzero_ps(), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0;
        for (int b = 0; b < nb; b++) {
            IQ2_BLOCK(b);
            IQ2_DOT(b, 0, f0); IQ2_DOT(b, 1, f1); IQ2_DOT(b, 2, f2);
            IQ2_DOT(b, 3, f3); IQ2_DOT(b, 4, f4); IQ2_DOT(b, 5, f5);
        }
        out[0] = hsum128_ps(f0); out[1] = hsum128_ps(f1); out[2] = hsum128_ps(f2);
        out[3] = hsum128_ps(f3); out[4] = hsum128_ps(f4); out[5] = hsum128_ps(f5);
        return;
    }
    __m128 facc[DSV4_MAXT];
    for (int t = 0; t < ntok; t++) facc[t] = _mm_setzero_ps();
    for (int b = 0; b < nb; b++) {
        IQ2_BLOCK(b);
        for (int t = 0; t < ntok; t++) IQ2_DOT(b, t, facc[t]);
    }
    for (int t = 0; t < ntok; t++) out[t] = hsum128_ps(facc[t]);
}

static inline float dot_f16_avx(const uint16_t* w, const float* x, int cols) {
    __m256 acc = _mm256_setzero_ps();
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
        const __m128i h = _mm_loadu_si128((const __m128i*)(w + c));
        acc = _mm256_fmadd_ps(_mm256_cvtph_ps(h), _mm256_loadu_ps(x + c), acc);
    }
    float s = hsum256_ps(acc);
    for (; c < cols; c++) s = fmaf(ikdeq_h2f(w[c]), x[c], s);
    return s;
}

#endif /* __AVX2__ */

/* ------------------------------------------------------------ row dispatch --- */

/* acc[t] for t in [0,ntok); xq/xs for int types, xf for float types. */
static void row_batch(int ty, const uint8_t* r, int cols, const int8_t* xq, const float* xs,
                      const float* xf, int ntok, float* acc) {
#if defined(__AVX2__)
    if (ty == 8) { q8_row_batch(r, cols, xq, xs, ntok, acc); return; }
    if (ty == 10) { q2k_row_batch(r, cols, xq, xs, ntok, acc); return; }
    if (ty == 16) { iq2_row_batch(r, cols, xq, xs, ntok, acc); return; }
    if (ty == 1) {
        const uint16_t* w = (const uint16_t*)r;
        for (int t = 0; t < ntok; t++) acc[t] = dot_f16_avx(w, xf + (size_t)t * cols, cols);
        return;
    }
#endif
    for (int t = 0; t < ntok; t++)
        acc[t] = row_dot(ty, r, cols, xq + (size_t)t * cols, xs + (size_t)t * (cols / 32),
                         xf + (size_t)t * cols);
}

void dsv4_mv_batch(int ty, const uint8_t* W, int rows, int cols, const int8_t* xq,
                   const float* xs, const float* xf, int ntok, float* y) {
    const size_t rb = dsv4_row_bytes(ty, cols);
    const int nb = cols / 32;
    if (ty == 16) iq2_init();
    const int do_omp = rows >= 128 && (size_t)rows * cols * (size_t)ntok >= 524288;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(do_omp)
#endif
    for (int r = 0; r < rows; r++) {
        const uint8_t* row = W + (size_t)r * rb;
        for (int t0 = 0; t0 < ntok; t0 += DSV4_MAXT) {
            const int tc = (ntok - t0 < DSV4_MAXT) ? ntok - t0 : DSV4_MAXT;
            float acc[DSV4_MAXT];
            row_batch(ty, row, cols, xq + (size_t)t0 * cols, xs + (size_t)t0 * nb,
                      xf + (size_t)t0 * cols, tc, acc);
            for (int t = 0; t < tc; t++) y[(size_t)(t0 + t) * rows + r] = acc[t];
        }
    }
}

void dsv4_mv(int ty, const uint8_t* W, int rows, int cols, const int8_t* xq, const float* xs,
             const float* xf, float* y) {
    dsv4_mv_batch(ty, W, rows, cols, xq, xs, xf, 1, y);
}

/* parallel host->host copy (pinned expert staging: 6 threads instead of one memcpy). */
void dsv4_pcopy(void* dst, const void* src, size_t n) {
    const size_t chunk = 1u << 20;
    const size_t nch = (n + chunk - 1) / chunk;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (size_t i = 0; i < nch; i++) {
        const size_t off = i * chunk;
        const size_t len = (off + chunk <= n) ? chunk : n - off;
        memcpy((char*)dst + off, (const char*)src + off, len);
    }
}

/* q8 activation rows: per-32 amax/127, int8 q, fp32 scale (the engine's q8). */
void dsv4_q8_rows(const float* x, int ntok, int cols, int8_t* q, float* s) {
    const int nb = cols / 32;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(ntok * cols >= 65536)
#endif
    for (int t = 0; t < ntok; t++) {
        const float* xr = x + (size_t)t * cols;
        int8_t* qr = q + (size_t)t * cols;
        float* sr = s + (size_t)t * nb;
        for (int b = 0; b < nb; b++) {
            const float* xb = xr + 32 * b;
            float amax = 0.f;
            for (int i = 0; i < 32; i++) {
                const float a = fabsf(xb[i]);
                if (a > amax) amax = a;
            }
            const float d = amax / 127.0f;
            const float inv = (d > 0.f) ? 1.0f / d : 1e30f;
            sr[b] = d;
            for (int i = 0; i < 32; i++) {
                float v = nearbyintf(xb[i] * inv);
                if (v > 127.f) v = 127.f;
                if (v < -127.f) v = -127.f;
                qr[32 * b + i] = (int8_t)v;
            }
        }
    }
}
