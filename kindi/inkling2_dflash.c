/* Inkling-2-Mini dflash/DSpark drafter (new upstream layout: f_rnn + W2 bias).
 *
 * Mirrors llama.cpp src/models/dflash.cpp, variant DSPARK with dspark_f_rnn:
 *   - 3 non-causal layers (d=2304, nh=24, nkv=8, hd=128, ff=9216), SWA on layers {0,2}
 *   - per-layer context K/V = rms(sum_i ctx_mix[i] * target_feature_i, ctx_norm)
 *   - block = [norm(anchor tok_embd), mask_embd rows 0..6]; positions pos0 .. pos0+7
 *   - NEOX rope (base 1e6), per-head Q/K RMSNorm
 *   - f_rnn = rms(sum_i markov_ctx_mix[i] * feature_i(last committed), markov_ctx_norm)
 *   - markov rnn: joint = [state, w1[prev], hidden_i, f_rnn] -> joint_proj
 *     state = cand + gate * (state - cand), markov = tanh(chunk2)
 *     token = argmax(head(hidden_i) + markov_w2 @ markov + w2.bias)
 * Q8_0 attention/FFN weights stay compressed; BF16 markov/joint weights are read directly.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define DF_AVX2 1
#else
#define DF_AVX2 0
#endif

#define DF_MAXL 4
#define DF_D 2304
#define DF_NH 24
#define DF_NKV 8
#define DF_HD 128
#define DF_QD 3072
#define DF_GQA 1024
#define DF_FF 9216
#define DF_R 256
#define DF_B 8
#define DF_RING 1025
#define DF_EPS 1e-6f
#define DF_ROPE_BASE 1000000.0f

#define DF_TG_COUNT 10
#define DF_TL_COUNT 16

enum {
    DF_TG_TOK_NORM = 0, DF_TG_OUT_NORM, DF_TG_JOINT_W, DF_TG_JOINT_B,
    DF_TG_CTX_MIX, DF_TG_CTX_NORM, DF_TG_W1, DF_TG_W2, DF_TG_W2_B, DF_TG_MASK
};

enum {
    DF_TL_ATTN_NORM = 0, DF_TL_Q, DF_TL_Q_NORM, DF_TL_K, DF_TL_K_NORM,
    DF_TL_K_CTX, DF_TL_K_CTX_NORM, DF_TL_V, DF_TL_V_CTX, DF_TL_OUT,
    DF_TL_CTX_MIX, DF_TL_CTX_NORM, DF_TL_FFN_NORM, DF_TL_GATE, DF_TL_UP, DF_TL_DOWN
};

typedef struct {
    const uint8_t *q, *k, *v, *out;         /* Q8_0 [rows][cols/32][34] */
    const uint8_t *k_ctx, *v_ctx;
    const uint8_t *gate, *up, *down;
    float *attn_norm, *q_norm, *k_norm, *k_ctx_norm;
    float *ctx_mix, *ctx_norm, *ffn_norm;
    float *kv_k, *kv_v;                     /* [slots][DF_GQA] */
    int slots;
} DfLayer;

static struct {
    int ready, n_threads, ctx, n_layer;
    int swa;
    int is_swa[DF_MAXL];
    float *tok_norm, *out_norm, *mask;
    float *joint_b, *ctx_mix_g, *ctx_norm_g, *w2_b;
    const uint16_t *joint_w, *w1, *w2;
    DfLayer L[DF_MAXL];
    float ctx_last[DF_D];
    float rope_inv[DF_HD / 2];

    float h[DF_B * DF_D], xn[DF_B * DF_D], hid[DF_B * DF_D];
    float q[DF_B * DF_QD], kb[DF_B * DF_GQA], vb[DF_B * DF_GQA];
    float att[DF_B * DF_QD], fg[DF_B * DF_FF], fu[DF_B * DF_FF], fo[DF_B * DF_D];
    int8_t xq[DF_B * DF_FF];
    float xd[DF_B * (DF_FF / 32)];
    float state[DF_R], joint_in[2 * DF_R + 2 * DF_D], joint_out[3 * DF_R], markov[DF_R];
    float *vbias;
    float *base;
} G;

/* ---------------- scalar helpers ---------------- */
static inline float df_fp16(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out; memcpy(&out, &f, 4); return out;
}

static inline float df_bf16(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float out; memcpy(&out, &u, 4); return out;
}

static inline float df_dot_f32(const float* a, const float* b, int n) {
#if DF_AVX2
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    __m128 h4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    h4 = _mm_hadd_ps(h4, h4); h4 = _mm_hadd_ps(h4, h4);
    float s = _mm_cvtss_f32(h4);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

static float df_dot_bf16(const uint16_t* w, const float* x, int n) {
#if DF_AVX2
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i*)(w + i));
        __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
        acc = _mm256_fmadd_ps(_mm256_castsi256_ps(u), _mm256_loadu_ps(x + i), acc);
    }
    __m128 h4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    h4 = _mm_hadd_ps(h4, h4); h4 = _mm_hadd_ps(h4, h4);
    float s = _mm_cvtss_f32(h4);
    for (; i < n; i++) s += df_bf16(w[i]) * x[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += df_bf16(w[i]) * x[i];
    return s;
#endif
}

static void df_rmsnorm_row(float* y, const float* x, const float* w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + DF_EPS);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
}

static void df_rmsnorm_rows(const float* x, const float* w, int D, int T, float* y) {
    for (int t = 0; t < T; t++) df_rmsnorm_row(y + (size_t)t * D, x + (size_t)t * D, w, D);
}

static void df_rope_neox(float* x, int n_head, int T, int pos0) {
    const int half = DF_HD / 2;
    for (int t = 0; t < T; t++) {
        float pos = (float)(pos0 + t);
        for (int h = 0; h < n_head; h++) {
            float* v = x + ((size_t)t * n_head + h) * DF_HD;
            for (int j = 0; j < half; j++) {
                float ang = pos * G.rope_inv[j];
                float c = cosf(ang), s = sinf(ang);
                float a = v[j], b = v[j + half];
                v[j] = a * c - b * s;
                v[j + half] = a * s + b * c;
            }
        }
    }
}

static void df_silu_mul(float* x, const float* up, int n) {
    for (int i = 0; i < n; i++) {
        float g = x[i];
        x[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

/* ---------------- Q8_0 ---------------- */
static void df_quant_q8(const float* x, int K, int8_t* q, float* d) {
    int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > amax) amax = a; }
        if (amax == 0.0f) { d[b] = 0.0f; memset(q + b * 32, 0, 32); continue; }
        float inv = 127.0f / amax;
        d[b] = amax / 127.0f;
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(xb[i] * inv);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q[b * 32 + i] = (int8_t)v;
        }
    }
}

static inline float df_dot_q8(const uint8_t* row, int nb, const int8_t* xq, const float* xd) {
#if DF_AVX2
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t* blk = row + (size_t)b * 34;
        uint16_t dh; memcpy(&dh, blk, 2);
        float sc = df_fp16(dh) * xd[b];
        __m256i aw = _mm256_loadu_si256((const __m256i*)(blk + 2));
        __m256i ax = _mm256_loadu_si256((const __m256i*)(xq + b * 32));
        __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(aw, aw), _mm256_sign_epi8(ax, aw));
        __m256i p32 = _mm256_madd_epi16(p16, ones);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(sc), acc);
    }
    __m128 h4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    h4 = _mm_hadd_ps(h4, h4); h4 = _mm_hadd_ps(h4, h4);
    return _mm_cvtss_f32(h4);
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t* blk = row + (size_t)b * 34;
        uint16_t dh; memcpy(&dh, blk, 2);
        float sc = df_fp16(dh) * xd[b];
        const int8_t* wq = (const int8_t*)(blk + 2);
        const int8_t* xb = xq + b * 32;
        int isum = 0;
        for (int i = 0; i < 32; i++) isum += (int)wq[i] * (int)xb[i];
        sum += sc * (float)isum;
    }
    return sum;
#endif
}

static void df_q8_mm(const uint8_t* w, int R, int K, const float* x, int T, float* y) {
    int nb = K / 32;
    size_t rb = (size_t)nb * 34;
    for (int t = 0; t < T; t++)
        df_quant_q8(x + (size_t)t * K, K, G.xq + (size_t)t * K, G.xd + (size_t)t * nb);
    int r;
#pragma omp parallel for schedule(static) if (R >= 64)
    for (r = 0; r < R; r++) {
        const uint8_t* wr = w + (size_t)r * rb;
        if (T == 1) y[r] = df_dot_q8(wr, nb, G.xq, G.xd);
        else for (int t = 0; t < T; t++)
            y[(size_t)t * R + r] = df_dot_q8(wr, nb, G.xq + (size_t)t * K, G.xd + (size_t)t * nb);
    }
}

/* ---------------- attention ---------------- */
static void df_attention(int l, int pos0, const float* q, const float* kb, const float* vb, float* out) {
    const DfLayer* L = &G.L[l];
    const float scale = 1.0f / sqrtf((float)DF_HD);
    int start = 0;
    if (G.is_swa[l]) { start = pos0 - 1024; if (start < 0) start = 0; }

    int qi;
#pragma omp parallel for schedule(dynamic) if (DF_B * DF_NH >= 16)
    for (qi = 0; qi < DF_B * DF_NH; qi++) {
        int i = qi / DF_NH, h = qi % DF_NH;
        int kh = h / (DF_NH / DF_NKV);
        const float* qv = q + ((size_t)i * DF_NH + h) * DF_HD;
        float* ov = out + ((size_t)i * DF_NH + h) * DF_HD;
        float m = -INFINITY, d = 0.0f;
        memset(ov, 0, DF_HD * sizeof(float));

        for (int p = start; p < pos0; p++) {
            const int slot = G.is_swa[l] ? (p % L->slots) : p;
            const float* kv = L->kv_k + (size_t)slot * DF_GQA + kh * DF_HD;
            const float* vv = L->kv_v + (size_t)slot * DF_GQA + kh * DF_HD;
            float sc = df_dot_f32(qv, kv, DF_HD) * scale;
            if (sc > m) {
                float e = expf(m - sc);
                d = d * e + 1.0f;
                for (int j = 0; j < DF_HD; j++) ov[j] = ov[j] * e + vv[j];
                m = sc;
            } else {
                float e = expf(sc - m);
                d += e;
                for (int j = 0; j < DF_HD; j++) ov[j] += e * vv[j];
            }
        }
        for (int bk = 0; bk < DF_B; bk++) {
            const float* kv = kb + ((size_t)bk * DF_NKV + kh) * DF_HD;
            const float* vv = vb + ((size_t)bk * DF_NKV + kh) * DF_HD;
            float sc = df_dot_f32(qv, kv, DF_HD) * scale;
            if (sc > m) {
                float e = expf(m - sc);
                d = d * e + 1.0f;
                for (int j = 0; j < DF_HD; j++) ov[j] = ov[j] * e + vv[j];
                m = sc;
            } else {
                float e = expf(sc - m);
                d += e;
                for (int j = 0; j < DF_HD; j++) ov[j] += e * vv[j];
            }
        }
        float inv = 1.0f / d;
        for (int j = 0; j < DF_HD; j++) ov[j] *= inv;
    }
}

/* ---------------- binding ---------------- */
static int df_copy_f32(const uint64_t* addr, const int* ty, int i, int n, float** dst) {
    if (ty[i] != 0 || addr[i] == 0) return -1;
    if (*dst == NULL) *dst = (float*)malloc((size_t)n * sizeof(float));
    if (!*dst) return -2;
    memcpy(*dst, (const void*)(uintptr_t)addr[i], (size_t)n * sizeof(float));
    return 0;
}

/* mask_embd ships as F32 in some exports and BF16 in others; the drafter wants F32 rows */
static int df_copy_f32_or_bf16(const uint64_t* addr, const int* ty, int i, int n, float** dst) {
    if (addr[i] == 0) return -1;
    if (*dst == NULL) *dst = (float*)malloc((size_t)n * sizeof(float));
    if (!*dst) return -2;
    if (ty[i] == 0) {
        memcpy(*dst, (const void*)(uintptr_t)addr[i], (size_t)n * sizeof(float));
    } else if (ty[i] == 30) {
        const uint16_t* s = (const uint16_t*)(uintptr_t)addr[i];
        for (int k = 0; k < n; k++) (*dst)[k] = df_bf16(s[k]);
    } else {
        return -1;
    }
    return 0;
}

int ik_dflash_init(int ctx, int n_threads) {
    memset(&G, 0, sizeof(G));
    if (ctx < DF_B + 8) ctx = DF_B + 8;
    G.ctx = ctx;
    G.n_threads = n_threads > 0 ? n_threads : 1;
    G.n_layer = 3;
    G.swa = 1025;
    G.is_swa[0] = 1; G.is_swa[1] = 0; G.is_swa[2] = 1;
#ifdef _OPENMP
    omp_set_num_threads(G.n_threads);
#endif
    G.vbias = (float*)malloc(200058 * sizeof(float));
    G.base = (float*)malloc((size_t)DF_B * 200058 * sizeof(float));
    for (int j = 0; j < DF_HD / 2; j++)
        G.rope_inv[j] = powf(DF_ROPE_BASE, -2.0f * (float)j / (float)DF_HD);
    for (int l = 0; l < G.n_layer; l++) {
        G.L[l].slots = G.is_swa[l] ? DF_RING : ctx;
        G.L[l].kv_k = (float*)calloc((size_t)G.L[l].slots * DF_GQA, sizeof(float));
        G.L[l].kv_v = (float*)calloc((size_t)G.L[l].slots * DF_GQA, sizeof(float));
        if (!G.L[l].kv_k || !G.L[l].kv_v) return -3;
    }
    G.ready = G.vbias != NULL && G.base != NULL;
    return G.ready ? 0 : -2;
}

int ik_dflash_bind_global(const uint64_t* addr, const int* ty, int n) {
    if (n != DF_TG_COUNT) return -1;
    if (df_copy_f32(addr, ty, DF_TG_TOK_NORM, DF_D, &G.tok_norm)) return -10;
    if (df_copy_f32(addr, ty, DF_TG_OUT_NORM, DF_D, &G.out_norm)) return -11;
    if (df_copy_f32(addr, ty, DF_TG_JOINT_B, 3 * DF_R, &G.joint_b)) return -12;
    if (df_copy_f32(addr, ty, DF_TG_CTX_MIX, 4, &G.ctx_mix_g)) return -13;
    if (df_copy_f32(addr, ty, DF_TG_CTX_NORM, DF_D, &G.ctx_norm_g)) return -14;
    if (df_copy_f32(addr, ty, DF_TG_W2_B, 200058, &G.w2_b)) return -15;
    if (df_copy_f32_or_bf16(addr, ty, DF_TG_MASK, 7 * DF_D, &G.mask)) return -16;
    if (ty[DF_TG_JOINT_W] != 30 || ty[DF_TG_W1] != 30 || ty[DF_TG_W2] != 30) return -17;
    G.joint_w = (const uint16_t*)(uintptr_t)addr[DF_TG_JOINT_W];
    G.w1 = (const uint16_t*)(uintptr_t)addr[DF_TG_W1];
    G.w2 = (const uint16_t*)(uintptr_t)addr[DF_TG_W2];
    return 0;
}

int ik_dflash_bind_layer(int l, const uint64_t* addr, const int* ty, int n) {
    if (l < 0 || l >= DF_MAXL || n != DF_TL_COUNT) return -1;
    DfLayer* L = &G.L[l];
    if (df_copy_f32(addr, ty, DF_TL_ATTN_NORM, DF_D, &L->attn_norm)) return -10;
    if (df_copy_f32(addr, ty, DF_TL_Q_NORM, DF_HD, &L->q_norm)) return -11;
    if (df_copy_f32(addr, ty, DF_TL_K_NORM, DF_HD, &L->k_norm)) return -12;
    if (df_copy_f32(addr, ty, DF_TL_K_CTX_NORM, DF_HD, &L->k_ctx_norm)) return -13;
    if (df_copy_f32(addr, ty, DF_TL_CTX_MIX, 4, &L->ctx_mix)) return -14;
    if (df_copy_f32(addr, ty, DF_TL_CTX_NORM, DF_D, &L->ctx_norm)) return -15;
    if (df_copy_f32(addr, ty, DF_TL_FFN_NORM, DF_D, &L->ffn_norm)) return -16;
    for (int i = DF_TL_Q; i < DF_TL_COUNT; i++) {
        if (i == DF_TL_Q || i == DF_TL_K || i == DF_TL_V || i == DF_TL_K_CTX ||
            i == DF_TL_V_CTX || i == DF_TL_OUT || i == DF_TL_GATE || i == DF_TL_UP || i == DF_TL_DOWN) {
            if (ty[i] != 8 || addr[i] == 0) return -20 - i;
        }
    }
    L->q = (const uint8_t*)(uintptr_t)addr[DF_TL_Q];
    L->k = (const uint8_t*)(uintptr_t)addr[DF_TL_K];
    L->v = (const uint8_t*)(uintptr_t)addr[DF_TL_V];
    L->k_ctx = (const uint8_t*)(uintptr_t)addr[DF_TL_K_CTX];
    L->v_ctx = (const uint8_t*)(uintptr_t)addr[DF_TL_V_CTX];
    L->out = (const uint8_t*)(uintptr_t)addr[DF_TL_OUT];
    L->gate = (const uint8_t*)(uintptr_t)addr[DF_TL_GATE];
    L->up = (const uint8_t*)(uintptr_t)addr[DF_TL_UP];
    L->down = (const uint8_t*)(uintptr_t)addr[DF_TL_DOWN];
    return 0;
}

void ik_dflash_reset(void) {
    memset(G.ctx_last, 0, sizeof(G.ctx_last));
}

void ik_dflash_free(void) {
    for (int l = 0; l < G.n_layer; l++) {
        free(G.L[l].kv_k); free(G.L[l].kv_v);
        free(G.L[l].attn_norm); free(G.L[l].q_norm); free(G.L[l].k_norm);
        free(G.L[l].k_ctx_norm); free(G.L[l].ctx_mix); free(G.L[l].ctx_norm);
        free(G.L[l].ffn_norm);
    }
    free(G.tok_norm); free(G.out_norm); free(G.mask); free(G.joint_b);
    free(G.ctx_mix_g); free(G.ctx_norm_g); free(G.w2_b); free(G.vbias); free(G.base);
    memset(&G, 0, sizeof(G));
}

/* ---------------- context injection ---------------- */
static void df_mix(const float* mix, const float* norm, const float* feats_t, float* out) {
    const int D = DF_D;
    for (int i = 0; i < D; i++)
        out[i] = mix[0] * feats_t[i] + mix[1] * feats_t[D + i]
               + mix[2] * feats_t[2 * D + i] + mix[3] * feats_t[3 * D + i];
    df_rmsnorm_row(out, out, norm, D);
}

int ik_dflash_inject(int pos0, int T, const float* feats) {
    if (!G.ready || T <= 0 || pos0 < 0 || pos0 + T > G.ctx) return -1;
    for (int off = 0; off < T; off += DF_B) {
        int n = T - off < DF_B ? T - off : DF_B;
        int p0 = pos0 + off;
        for (int l = 0; l < G.n_layer; l++) {
            DfLayer* L = &G.L[l];
            for (int t = 0; t < n; t++)
                df_mix(L->ctx_mix, L->ctx_norm, feats + (size_t)(off + t) * 4 * DF_D,
                       G.xn + (size_t)t * DF_D);
            df_q8_mm(L->k_ctx, DF_GQA, DF_D, G.xn, n, G.q);
            df_q8_mm(L->v_ctx, DF_GQA, DF_D, G.xn, n, G.kb);
            df_rmsnorm_rows(G.q, L->k_ctx_norm, DF_HD, n * DF_NKV, G.q);
            df_rope_neox(G.q, DF_NKV, n, p0);
            for (int t = 0; t < n; t++) {
                int slot = G.is_swa[l] ? ((p0 + t) % L->slots) : (p0 + t);
                memcpy(L->kv_k + (size_t)slot * DF_GQA, G.q + (size_t)t * DF_GQA, DF_GQA * sizeof(float));
                memcpy(L->kv_v + (size_t)slot * DF_GQA, G.kb + (size_t)t * DF_GQA, DF_GQA * sizeof(float));
            }
        }
    }
    df_mix(G.ctx_mix_g, G.ctx_norm_g, feats + (size_t)(T - 1) * 4 * DF_D, G.ctx_last);
    return 0;
}

/* ---------------- block forward + markov head ---------------- */
int ik_dflash_draft(int anchor, int pos0, int n_draft, const float* anchor_embd,
                    int (*head)(void*, const float*, int, float*), void* user, int* out_toks) {
    if (!G.ready || n_draft <= 0 || n_draft > DF_B - 1) return -1;
    if (anchor < 0 || anchor >= 200058) return -2;
    if (pos0 < 0 || pos0 + DF_B > G.ctx) return -3;

    df_rmsnorm_row(G.h, anchor_embd, G.tok_norm, DF_D);
    for (int t = 1; t < DF_B; t++)
        memcpy(G.h + (size_t)t * DF_D, G.mask + (size_t)(t - 1) * DF_D, DF_D * sizeof(float));

    for (int l = 0; l < G.n_layer; l++) {
        DfLayer* L = &G.L[l];
        df_rmsnorm_rows(G.h, L->attn_norm, DF_D, DF_B, G.xn);
        df_q8_mm(L->q, DF_QD, DF_D, G.xn, DF_B, G.q);
        df_q8_mm(L->k, DF_GQA, DF_D, G.xn, DF_B, G.kb);
        df_q8_mm(L->v, DF_GQA, DF_D, G.xn, DF_B, G.vb);

        df_rmsnorm_rows(G.q, L->q_norm, DF_HD, DF_B * DF_NH, G.q);
        df_rmsnorm_rows(G.kb, L->k_norm, DF_HD, DF_B * DF_NKV, G.kb);
        df_rope_neox(G.q, DF_NH, DF_B, pos0);
        df_rope_neox(G.kb, DF_NKV, DF_B, pos0);

        df_attention(l, pos0, G.q, G.kb, G.vb, G.att);
        df_q8_mm(L->out, DF_D, DF_QD, G.att, DF_B, G.fo);
        for (int i = 0; i < DF_B * DF_D; i++) G.h[i] += G.fo[i];

        df_rmsnorm_rows(G.h, L->ffn_norm, DF_D, DF_B, G.xn);
        df_q8_mm(L->gate, DF_FF, DF_D, G.xn, DF_B, G.fg);
        df_q8_mm(L->up, DF_FF, DF_D, G.xn, DF_B, G.fu);
        df_silu_mul(G.fg, G.fu, DF_B * DF_FF);
        df_q8_mm(L->down, DF_D, DF_FF, G.fg, DF_B, G.fo);
        for (int i = 0; i < DF_B * DF_D; i++) G.h[i] += G.fo[i];
    }

    df_rmsnorm_rows(G.h, G.out_norm, DF_D, DF_B, G.hid);
    if (head(user, G.hid, DF_B, G.base) != 0) return -5;

    memset(G.state, 0, sizeof(G.state));
    int prev = anchor;
    for (int i = 1; i <= n_draft; i++) {
        const uint16_t* w1r = G.w1 + (size_t)prev * DF_R;
        memcpy(G.joint_in, G.state, DF_R * sizeof(float));
        for (int j = 0; j < DF_R; j++) G.joint_in[DF_R + j] = df_bf16(w1r[j]);
        memcpy(G.joint_in + 2 * DF_R, G.hid + (size_t)i * DF_D, DF_D * sizeof(float));
        memcpy(G.joint_in + 2 * DF_R + DF_D, G.ctx_last, DF_D * sizeof(float));

        int r;
#pragma omp parallel for schedule(static) if (DF_R >= 64)
        for (r = 0; r < 3 * DF_R; r++)
            G.joint_out[r] = df_dot_bf16(G.joint_w + (size_t)r * (2 * DF_R + 2 * DF_D),
                                          G.joint_in, 2 * DF_R + 2 * DF_D) + G.joint_b[r];

        for (int j = 0; j < DF_R; j++) {
            float gate = 1.0f / (1.0f + expf(-G.joint_out[j]));
            float cand = tanhf(G.joint_out[DF_R + j]);
            G.state[j] = cand + gate * (G.state[j] - cand);
            G.markov[j] = tanhf(G.joint_out[2 * DF_R + j]);
        }

        int v;
#pragma omp parallel for schedule(static) if (200058 >= 256)
        for (v = 0; v < 200058; v++)
            G.vbias[v] = G.w2_b[v] + df_dot_bf16(G.w2 + (size_t)v * DF_R, G.markov, DF_R);

        const float* base_i = G.base + (size_t)i * 200058;
        int best = 0;
        float bv = -INFINITY;
#pragma omp parallel
        {
            int lb = 0;
            float lv = -INFINITY;
#pragma omp for nowait schedule(static)
            for (int v2 = 0; v2 < 200058; v2++) {
                float x = base_i[v2] + G.vbias[v2];
                if (x > lv) { lv = x; lb = v2; }
            }
#pragma omp critical
            {
                if (lv > bv || (lv == bv && lb < best)) { bv = lv; best = lb; }
            }
        }
        if (best < 0 || best >= 200058) return -4;
        out_toks[i - 1] = best;
        prev = best;
    }
    return n_draft;
}
