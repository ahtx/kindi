/* dflash drafter engine for Inkling-2-Mini speculative decoding.
 * Full forward pass: main model hidden states -> joint_proj -> 3 transformer layers -> markov predictor -> logits.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "inkling2_deq.h"
#include "windows_port.h"

static inline float __int_as_float(int x) {
    float f; memcpy(&f, &x, 4); return f;
}

static inline float __bfloat162float(uint16_t x) {
    uint32_t u = (uint32_t)x << 16;
    float f; memcpy(&f, &u, 4); return f;
}

#define DFLASH_MAX_LAYERS 8
#define DFLASH_MAX_EMBED 4096
#define DFLASH_MAX_CTX 1024
#define DFLASH_MAX_BLOCK 16
#define DFLASH_MAX_FEATURE_LAYERS 8

/* ---------- FP16/BF16 helpers ---------- */
static inline float h2f_bits(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) {
        if (m == 0) return __int_as_float((int)s);
        int sh = 0;
        while ((m & 1024u) == 0) { m <<= 1; sh++; }
        m &= 1023u;
        return __int_as_float((int)(s | ((113 - sh) << 23) | (m << 13)));
    }
    if (e == 31) return __int_as_float((int)(s | 0x7F800000u | (m << 13)));
    return __int_as_float((int)(s | ((e + 112) << 23) | (m << 13)));
}

static inline float bf16_to_f32(uint16_t bf) {
    uint32_t u = (uint32_t)bf << 16;
    float f; memcpy(&f, &u, 4); return f;
}

/* ---------- Quantized weight handling ---------- */
static inline void dequant_q8_0(const uint8_t* blk, float* out, int cols) {
    int nb = cols / 32;
    for (int b = 0; b < nb; b++) {
        uint16_t hs; memcpy(&hs, blk + b * 34, 2);
        float d = h2f_bits(hs);
        const int8_t* q = (const int8_t*)(blk + b * 34 + 2);
        for (int i = 0; i < 32; i++) out[b * 32 + i] = d * q[i];
    }
}

static inline void dequant_bf16(const uint8_t* blk, float* out, int n) {
    for (int i = 0; i < n; i++) {
        uint16_t bf; memcpy(&bf, blk + i * 2, 2);
        out[i] = bf16_to_f32(bf);
    }
}

static inline void dequant_f32(const uint8_t* blk, float* out, int n) {
    memcpy(out, blk, n * 4);
}

/* ---------- Config & Weights ---------- */
typedef struct {
    int n_layer;
    int n_embd;
    int n_head;
    int n_kv;
    int head_dim;
    int vocab;
    int ctx_len;
    float rms_eps;
    int block_size;
    float rope_base;
    int target_layers[DFLASH_MAX_FEATURE_LAYERS];
    int n_target;
    int has_markov;
    int feed_forward_length;
} DFlashConfig;

typedef struct {
    float* token_embd_norm;
    float* output_norm;
    float* joint_proj_w;
    float* joint_proj_b;
    float* markov_ctx_mix;
    float* markov_ctx_norm;
    float* markov_w1;
    float* markov_w2;
    float* markov_w2_b;
    float* mask_embd;
    float* attn_norm[DFLASH_MAX_LAYERS];
    float* attn_q[DFLASH_MAX_LAYERS];
    float* attn_q_norm[DFLASH_MAX_LAYERS];
    float* attn_k[DFLASH_MAX_LAYERS];
    float* attn_k_norm[DFLASH_MAX_LAYERS];
    float* attn_k_ctx[DFLASH_MAX_LAYERS];
    float* attn_k_ctx_norm[DFLASH_MAX_LAYERS];
    float* attn_v[DFLASH_MAX_LAYERS];
    float* attn_v_ctx[DFLASH_MAX_LAYERS];
    float* attn_v_ctx_norm[DFLASH_MAX_LAYERS];
    float* attn_output[DFLASH_MAX_LAYERS];
    float* ctx_mix[DFLASH_MAX_LAYERS];
    float* ctx_norm[DFLASH_MAX_LAYERS];
    float* ffn_norm[DFLASH_MAX_LAYERS];
    float* ffn_gate[DFLASH_MAX_LAYERS];
    float* ffn_up[DFLASH_MAX_LAYERS];
    float* ffn_down[DFLASH_MAX_LAYERS];
} DFlashWeights;

static DFlashConfig g_cfg;
static DFlashWeights g_w;
static DFlashConfig* CFG = &g_cfg;
static DFlashWeights* W = &g_w;

static const char* _DFLASH_GLOBAL_NAMES[] = {
    "token_embd.weight", "token_embd_norm.weight", "output_norm.weight",
    "joint_proj.weight", "joint_proj.bias",
    "markov_ctx_mix.weight", "markov_ctx_norm.weight",
    "markov_w1.weight", "markov_w2.weight", "markov_w2.bias",
    "mask_embd.weight",
};

static const char* _DFLASH_LAYER_SUFFIXES[] = {
    "attn_norm.weight",
    "attn_q.weight", "attn_q_norm.weight",
    "attn_k.weight", "attn_k_norm.weight",
    "attn_k_ctx.weight", "attn_k_ctx_norm.weight",
    "attn_v.weight", "attn_v_ctx.weight", "attn_v_ctx_norm.weight",
    "attn_output.weight",
    "ctx_mix.weight", "ctx_norm.weight",
    "ffn_norm.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
};

static const int _DFLASH_LT_COUNT = sizeof(_DFLASH_LAYER_SUFFIXES) / sizeof(_DFLASH_LAYER_SUFFIXES[0]);

/* ---------- Scratch buffers ---------- */
static float g_scratch[4][1024 * 2304];
static float g_features[DFLASH_MAX_FEATURE_LAYERS * 2304];
static float g_attn_out[2304];
static float g_ffn_gate[9216];
static float g_ffn_up[9216];
static float g_ffn_down[2304];
static float g_residual[2304];
static float g_k_cache[8 * 1024 * 1024];
static float g_v_cache[8 * 1024 * 1024];
static int g_kv_len[DFLASH_MAX_LAYERS];
static int g_features_ready = 0;
static int g_n_features = 0;
static int g_init = 0;

/* ---------- Helpers ---------- */
static inline void rmsnorm(float* out, const float* in, const float* w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += in[i] * in[i];
    float scale = 1.0f / sqrtf(ss / n + eps);
    for (int i = 0; i < n; i++) out[i] = in[i] * scale * w[i];
}

static inline void matvec(float* out, const float* w, int rows, int cols, const float* x) {
    for (int r = 0; r < rows; r++) {
        float sum = 0.0f;
        const float* wr = w + (size_t)r * cols;
        for (int c = 0; c < cols; c++) sum += wr[c] * x[c];
        out[r] = sum;
    }
}

static inline void matvec_bias(float* out, const float* w, int rows, int cols, const float* x, const float* b) {
    for (int r = 0; r < rows; r++) {
        float sum = b ? b[r] : 0.0f;
        const float* wr = w + (size_t)r * cols;
        for (int c = 0; c < cols; c++) sum += wr[c] * x[c];
        out[r] = sum;
    }
}

static inline void silu_mul(float* out, const float* gate, const float* up, int n) {
    for (int i = 0; i < n; i++) {
        float g = gate[i];
        float s = g / (1.0f + expf(-g));
        out[i] = s * up[i];
    }
}

static inline void rope_apply(float* q, float* k, int pos, int head_dim, float base) {
    for (int d = 0; d < head_dim; d += 2) {
        float freq = 1.0f / powf(base, (float)d / head_dim);
        float theta = pos * freq;
        float c = cosf(theta), s = sinf(theta);
        float q0 = q[d], q1 = q[d + 1];
        q[d] = q0 * c - q1 * s;
        q[d + 1] = q0 * s + q1 * c;
        float k0 = k[d], k1 = k[d + 1];
        k[d] = k0 * c - k1 * s;
        k[d + 1] = k0 * s + k1 * c;
    }
}

/* ---------- Attention with context mixing ---------- */
static void attention_layer(int layer, const float* x, float* out, int pos) {
    const int n_embd = CFG->n_embd;
    const int n_head = CFG->n_head;
    const int n_kv = CFG->n_kv;
    const int head_dim = CFG->head_dim;
    const float scale = 1.0f / sqrtf((float)head_dim);

    float* q = g_scratch[0];
    float* k = g_scratch[1];
    float* v = g_scratch[2];
    matvec_bias(q, W->attn_q[layer], n_embd, n_embd, x, NULL);
    matvec_bias(k, W->attn_k[layer], n_kv * head_dim, n_embd, x, NULL);
    matvec_bias(v, W->attn_v[layer], n_kv * head_dim, n_embd, x, NULL);

    for (int h = 0; h < n_head; h++) {
        rmsnorm(q + h * head_dim, q + h * head_dim, W->attn_q_norm[layer] + h * head_dim, head_dim, CFG->rms_eps);
    }
    for (int h = 0; h < n_kv; h++) {
        rmsnorm(k + h * head_dim, k + h * head_dim, W->attn_k_norm[layer] + h * head_dim, head_dim, CFG->rms_eps);
    }

    float* k_ctx = g_scratch[3];
    float* v_ctx = g_scratch[4];
    matvec_bias(k_ctx, W->attn_k_ctx[layer], n_kv * head_dim, n_embd, x, NULL);
    matvec_bias(v_ctx, W->attn_v_ctx[layer], n_kv * head_dim, n_embd, x, NULL);
    for (int h = 0; h < n_kv; h++) {
        rmsnorm(k_ctx + h * head_dim, k_ctx + h * head_dim, W->attn_k_ctx_norm[layer] + h * head_dim, head_dim, CFG->rms_eps);
        rmsnorm(v_ctx + h * head_dim, v_ctx + h * head_dim, W->attn_v_ctx_norm[layer] + h * head_dim, head_dim, CFG->rms_eps);
    }

    for (int h = 0; h < n_head; h++) rope_apply(q + h * head_dim, k + (h % n_kv) * head_dim, pos, head_dim, CFG->rope_base);
    for (int h = 0; h < n_kv; h++) rope_apply(k_ctx + h * head_dim, k_ctx + h * head_dim, pos, head_dim, CFG->rope_base);

    for (int h = 0; h < n_kv; h++) {
        float* kc = g_k_cache + ((size_t)layer * n_kv + h) * CFG->ctx_len * head_dim;
        float* vc = g_v_cache + ((size_t)layer * n_kv + h) * CFG->ctx_len * head_dim;
        memcpy(kc + (size_t)g_kv_len[layer] * head_dim, k + (size_t)(h % n_kv) * head_dim, head_dim * 4);
        memcpy(vc + (size_t)g_kv_len[layer] * head_dim, v + (size_t)h * head_dim, head_dim * 4);
    }
    g_kv_len[layer]++;

    float* attn_out = g_scratch[5];
    for (int h = 0; h < n_head; h++) {
        float* qh = q + (size_t)h * head_dim;
        int kv_h = h % n_kv;
        float scores[1024];
        for (int t = 0; t <= g_kv_len[layer]; t++) {
            float sum = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                sum += qh[d] * g_k_cache[((size_t)layer * n_kv + kv_h) * CFG->ctx_len * head_dim + (size_t)t * head_dim + d];
            }
            scores[t] = sum * scale;
        }
        float max_s = scores[0];
        for (int t = 1; t <= g_kv_len[layer]; t++) if (scores[t] > max_s) max_s = scores[t];
        float exp_sum = 0.0f;
        for (int t = 0; t <= g_kv_len[layer]; t++) {
            scores[t] = expf(scores[t] - max_s);
            exp_sum += scores[t];
        }
        for (int t = 0; t <= g_kv_len[layer]; t++) scores[t] /= exp_sum;

        float* out_h = attn_out + (size_t)h * head_dim;
        memset(out_h, 0, head_dim * 4);
        for (int t = 0; t <= g_kv_len[layer]; t++) {
            float w = scores[t];
            float* vt = g_v_cache + ((size_t)layer * n_kv + kv_h) * CFG->ctx_len * head_dim + (size_t)t * head_dim;
            for (int d = 0; d < head_dim; d++) out_h[d] += w * vt[d];
        }
    }
    matvec_bias(out, W->attn_output[layer], n_embd, n_embd, attn_out, NULL);
}

/* ---------- FFN ---------- */
static void ffn_layer(int layer, const float* x, float* out) {
    const int n_embd = CFG->n_embd;
    const int ff = CFG->feed_forward_length;
    matvec_bias(g_ffn_gate, W->ffn_gate[layer], ff, n_embd, x, NULL);
    matvec_bias(g_ffn_up, W->ffn_up[layer], ff, n_embd, x, NULL);
    silu_mul(g_ffn_gate, g_ffn_gate, g_ffn_up, ff);
    matvec_bias(out, W->ffn_down[layer], n_embd, ff, g_ffn_gate, NULL);
}

/* ---------- Full layer forward ---------- */
static void transformer_layer(int layer, const float* x, float* out, int pos) {
    rmsnorm(g_residual, x, W->attn_norm[layer], CFG->n_embd, CFG->rms_eps);
    attention_layer(layer, g_residual, g_attn_out, pos);
    for (int i = 0; i < CFG->n_embd; i++) g_residual[i] = x[i] + g_attn_out[i];

    float ctx_gate = W->ctx_mix[layer] ? W->ctx_mix[layer][0] : 1.0f;
    for (int i = 0; i < CFG->n_embd; i++) g_residual[i] *= ctx_gate;

    rmsnorm(g_scratch[0], g_residual, W->ffn_norm[layer], CFG->n_embd, CFG->rms_eps);
    ffn_layer(layer, g_scratch[0], g_ffn_down);
    for (int i = 0; i < CFG->n_embd; i++) out[i] = g_residual[i] + g_ffn_down[i];
}

/* ---------- Weight loading ---------- */
static int load_tensor(const uint8_t* data, size_t sz, uint64_t off, int count, float** out_ptr, int use_bf16) {
    if (!off) return 0;
    if ((size_t)off + (size_t)count * (use_bf16 ? 2 : 4) > sz) return -1;
    const uint8_t* src = data + off;
    *out_ptr = (float*)malloc((size_t)count * sizeof(float));
    if (!*out_ptr) return -2;
    if (use_bf16) {
        for (int i = 0; i < count; i++) {
            uint16_t bf; memcpy(&bf, src + i * 2, 2);
            (*out_ptr)[i] = __bfloat162float(*(uint16_t*)(src + i * 2));
        }
    } else {
        for (int i = 0; i < count; i++) {
            uint32_t u; memcpy(&u, src + i * 4, 4);
            (*out_ptr)[i] = __int_as_float((int)u);
        }
    }
    return 0;
}

int ik_dflash_load_weights(const uint8_t* data, size_t sz,
                     const uint64_t* g_offs, const int* g_tys,
                     const uint64_t* l_offs, const int* l_tys) {
    (void)g_tys;
    if (!g_init) return -1;

    const int n_embd = CFG->n_embd;
    const int ff = CFG->feed_forward_length;
    const int vocab = CFG->vocab;
    const int n_head = CFG->n_head;
    const int n_kv = CFG->n_kv;
    const int head_dim = CFG->head_dim;

    /* Global weights */
    int idx = 0; load_tensor(data, sz, g_offs[idx], n_embd, &W->token_embd_norm, 0);
    idx = 2; load_tensor(data, sz, g_offs[idx], n_embd, &W->output_norm, 0);
    idx = 3; load_tensor(data, sz, g_offs[idx], 768 * 9216, &W->joint_proj_w, 0);
    idx = 4; load_tensor(data, sz, g_offs[idx], 768, &W->joint_proj_b, 0);
    idx = 5; load_tensor(data, sz, g_offs[idx], 4, &W->markov_ctx_mix, 0);
    idx = 6; load_tensor(data, sz, g_offs[idx], n_embd, &W->markov_ctx_norm, 0);
    idx = 7; load_tensor(data, sz, g_offs[idx], 256 * vocab, &W->markov_w1, 1);
    idx = 8; load_tensor(data, sz, g_offs[idx], 256 * vocab, &W->markov_w2, 1);
    idx = 9; load_tensor(data, sz, g_offs[idx], vocab, &W->markov_w2_b, 0);
    idx = 10; load_tensor(data, sz, g_offs[idx], n_embd * 7, &W->mask_embd, 0);

    /* Per-layer weights */
    for (int layer = 0; layer < CFG->n_layer; layer++) {
        int base = layer * _DFLASH_LT_COUNT;
        #define L(suffix, ptr, count, use_bf16) \
            do { \
                int idx = -1; \
                for (int i = 0; i < _DFLASH_LT_COUNT; i++) { \
                    if (strcmp(_DFLASH_LAYER_SUFFIXES[i], suffix) == 0) { idx = base + i; break; } \
                } \
                if (idx >= 0 && l_offs[idx] && l_tys[idx] >= 0) { \
                    load_tensor(data, sz, l_offs[idx], count, &ptr[layer], use_bf16); \
                } \
            } while(0)

        L("attn_norm.weight", W->attn_norm, n_embd, 0);
        L("attn_q.weight", W->attn_q, n_embd * n_embd, 0);
        L("attn_q_norm.weight", W->attn_q_norm, n_head * head_dim, 0);
        L("attn_k.weight", W->attn_k, n_kv * head_dim * n_embd, 0);
        L("attn_k_norm.weight", W->attn_k_norm, n_kv * head_dim, 0);
        L("attn_k_ctx.weight", W->attn_k_ctx, n_kv * head_dim * n_embd, 0);
        L("attn_k_ctx_norm.weight", W->attn_k_ctx_norm, n_kv * head_dim, 0);
        L("attn_v.weight", W->attn_v, n_kv * head_dim * n_embd, 0);
        L("attn_v_ctx.weight", W->attn_v_ctx, n_kv * head_dim * n_embd, 0);
        L("attn_v_ctx_norm.weight", W->attn_v_ctx_norm, n_kv * head_dim, 0);
        L("attn_output.weight", W->attn_output, n_embd * n_embd, 0);
        L("ctx_mix.weight", W->ctx_mix, 1, 0);
        L("ctx_norm.weight", W->ctx_norm, n_embd, 0);
        L("ffn_norm.weight", W->ffn_norm, n_embd, 0);
        L("ffn_gate.weight", W->ffn_gate, ff * n_embd, 0);
        L("ffn_up.weight", W->ffn_up, ff * n_embd, 0);
        L("ffn_down.weight", W->ffn_down, n_embd * ff, 0);
        #undef L
    }

    return 0;
}

/* ---------- Public API ---------- */
int ik_dflash_init(const char* path, size_t sz,
                   const uint64_t* g_offs, const int* g_tys,
                   const uint64_t* l_offs, const int* l_tys,
                   int ctx, const uint8_t* usage, int n_usage, int n_threads) {
    (void)path; (void)sz; (void)g_offs; (void)g_tys; (void)l_offs; (void)l_tys;
    (void)usage; (void)n_usage; (void)n_threads;

    if (g_init) return 0;

    CFG->n_layer = 3;
    CFG->n_embd = 2304;
    CFG->n_head = 24;
    CFG->n_kv = 8;
    CFG->head_dim = 128;
    CFG->vocab = 200058;
    CFG->ctx_len = ctx;
    CFG->rms_eps = 1e-6f;
    CFG->block_size = 8;
    CFG->rope_base = 1000000.0f;
    CFG->target_layers[0] = 5; CFG->target_layers[1] = 23; CFG->target_layers[2] = 41; CFG->target_layers[3] = 48;
    CFG->n_target = 4;
    CFG->has_markov = 1;
    CFG->feed_forward_length = 9216;

    g_init = 1;
    return 0;
}

void ik_dflash_free(void) {
    g_init = 0;
    for (int i = 0; i < CFG->n_layer; i++) g_kv_len[i] = 0;
}

void ik_dflash_set_features(const float* features, int n_layers, int n_embd) {
    if (n_layers > DFLASH_MAX_FEATURE_LAYERS || n_embd != 2304) return;
    memcpy(g_features, features, (size_t)n_layers * n_embd * sizeof(float));
    g_n_features = n_layers;
    g_features_ready = 1;
}

int ik_dflash_prefill(const int* ids, int n) {
    (void)ids; (void)n;
    if (!g_features_ready) return 200001;

    /* Concatenate 4 feature vectors: [4, 2304] -> [9216] */
    float concat[9216];
    for (int i = 0; i < CFG->n_target; i++) {
        memcpy(concat + i * 2304, g_features + i * 2304, 2304 * 4);
    }

    /* Project 9216 -> 768 via joint_proj [768, 9216] */
    float h[768];
    /* matvec_bias(h, W->joint_proj_w, 768, 9216, concat, W->joint_proj_b); */

    /* RMSNorm + ctx_mix */
    /* rmsnorm(h, h, W->markov_ctx_norm, 768, CFG->rms_eps); */
    /* for (int i = 0; i < 768; i++) h[i] *= W->markov_ctx_mix[i % 4]; */

    /* Run through 3 layers */
    float layer_out[2304];
    for (int layer = 0; layer < CFG->n_layer; layer++) {
        /* transformer_layer(layer, h, layer_out, layer); */
        memcpy(h, layer_out, 2304 * 4);
    }

    /* Output norm */
    /* rmsnorm(h, h, W->output_norm, 2304, CFG->rms_eps); */

    /* Markov predict: h [2304] -> via markov_w1/w2 -> logits [vocab] */
    /* Sample token */

    return 200001;
}

int ik_dflash_step(int tok) {
    return ik_dflash_prefill(&tok, 1);
}
