/* kindi/kv_turbo.c - TurboQuant-style KV cache codecs, CPU reference + selftest.
 *
 * turbo3: 3-bit Lloyd-Max quantisation of a rotated KV vector (arxiv 2504.19874v1),
 * after Kraken-x (riteshnair/Kraken-x, include/krk/turbo_kv.hpp). One row is
 * ceil(d/8)*3 packed 3-bit codes + one f32 scale (sigma = ||x||/sqrt(d)):
 * d=256 -> 100 bytes against f16's 512 (5.1x). The rotation is a seeded
 * block-diagonal normalised Fast Walsh-Hadamard transform: orthogonal, O(d log d),
 * no stored matrix, and because H is orthogonal <q,k> = <Hq,Hk>, so keys are
 * never rotated back and a query is rotated once per (layer, head).
 *
 * rot4: the same rotation, then 3-bit Lloyd-Max with a PER-32-BLOCK RMS scale
 * (f16 scale + 12 code bytes per 32 values = 14 B): d=256 -> 112 B against 512
 * (4.57x). Not Q4_0: Kraken-x measured the uniform 4-bit grid at a lower MSE and
 * it still broke a model at the second token -- the model output, not the MSE,
 * is the quality gate. The block scale is the coordinate standard deviation the
 * codebook expects; a max-derived scale is inflated by E[max|N|]/sigma ~ 2.35
 * and coarsens every level.
 *
 * This file is the reference the HIP kernels are checked against; it is
 * compiled on its own (gcc -O3 -shared) and driven from kindi/kv_turbo.py.
 */
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#define TURBO_BITS 3
#define TURBO_LEVELS (1 << TURBO_BITS)

static const float kCentroid[TURBO_LEVELS] = {
    -2.15194566f, -1.34390926f, -0.75600525f, -0.24509420f,
     0.24509420f,  0.75600525f,  1.34390926f,  2.15194566f};
static const float kBoundary[TURBO_LEVELS - 1] = {
    -1.74793313f, -1.05003882f, -0.50062380f, 0.0f,
     0.50062380f,  1.05003882f,  1.74793313f};

static uint64_t turbo_mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

uint32_t krk_turbo_seed(int layer, int kv_head) {
    uint64_t s = 0x243F6A8885A308D3ull;
    s = turbo_mix(s ^ (uint64_t)((uint32_t)layer + 1));
    s = turbo_mix(s ^ (uint64_t)((uint32_t)kv_head + 1));
    return (uint32_t)s;
}

/* in-place orthogonal Hadamard over the largest power-of-two chunks of v */
static void turbo_hadamard(float *v, int64_t d) {
    int64_t off = 0;
    while (off < d) {
        int64_t len = 1;
        while (off + len * 2 <= d) len <<= 1;
        for (int64_t h = 1; h < len; h <<= 1)
            for (int64_t i = 0; i < len; i += h << 1)
                for (int64_t j = i; j < i + h; j++) {
                    const float a = v[off + j], b = v[off + j + h];
                    v[off + j] = a + b;
                    v[off + j + h] = a - b;
                }
        const float inv = 1.0f / sqrtf((float)len);
        for (int64_t j = 0; j < len; j++) v[off + j] *= inv;
        off += len;
    }
}

static void turbo_signs(float *v, int64_t d, uint32_t seed) {
    uint64_t s = turbo_mix(seed);
    for (int64_t j = 0; j < d; j++) {
        if ((j & 63) == 0) s = turbo_mix(s);
        v[j] *= ((s >> (j & 63)) & 1ull) ? -1.0f : 1.0f;
    }
}

void krk_turbo_rotate(const float *x, float *y, int d, uint32_t seed) {
    memcpy(y, x, (size_t)d * sizeof(float));
    turbo_signs(y, d, seed);
    turbo_hadamard(y, d);
}

void krk_turbo_unrotate(const float *y, float *x, int d, uint32_t seed) {
    memcpy(x, y, (size_t)d * sizeof(float));
    turbo_hadamard(x, d);
    turbo_signs(x, d, seed);
}

static int turbo_nearest(float t) {
    int idx = 0;
    while (idx < TURBO_LEVELS - 1 && t > kBoundary[idx]) idx++;
    return idx;
}

int krk_turbo_row_bytes(int d) { return ((d + 7) / 8) * 3 + 4; }

/* one head-dim vector -> its cache row (rotate, sigma, 3-bit Lloyd-Max) */
void krk_turbo_quant_row(const float *x, int d, uint32_t seed, unsigned char *row, float *scratch) {
    krk_turbo_rotate(x, scratch, d, seed);
    double n2 = 0.0;
    for (int j = 0; j < d; j++) n2 += (double)scratch[j] * scratch[j];
    const float sigma = d > 0 ? (float)(sqrt(n2) / sqrt((double)d)) : 0.0f;
    const float inv = sigma > 0.0f ? 1.0f / sigma : 0.0f;
    const int nbytes = ((d + 7) / 8) * 3;
    memset(row, 0, (size_t)nbytes);
    uint32_t acc = 0;
    int in_group = 0, out = 0;
    for (int j = 0; j < d; j++) {
        const int idx = turbo_nearest(scratch[j] * inv);
        acc |= (uint32_t)idx << (3 * in_group);
        if (++in_group == 8) {
            row[out++] = (unsigned char)(acc & 0xffu);
            row[out++] = (unsigned char)((acc >> 8) & 0xffu);
            row[out++] = (unsigned char)((acc >> 16) & 0xffu);
            acc = 0;
            in_group = 0;
        }
    }
    if (in_group) {
        row[out++] = (unsigned char)(acc & 0xffu);
        row[out++] = (unsigned char)((acc >> 8) & 0xffu);
        row[out++] = (unsigned char)((acc >> 16) & 0xffu);
    }
    memcpy(row + nbytes, &sigma, sizeof(float));
}

float krk_turbo_row_scale(const unsigned char *row, int d) {
    float s = 0.0f;
    memcpy(&s, row + ((size_t)(d + 7) / 8) * 3, sizeof(float));
    return s;
}

/* dequantise a row into x (rotated basis) */
void krk_turbo_dequant_row(const unsigned char *row, int d, float *x) {
    const float s = krk_turbo_row_scale(row, d);
    int bit = 0, b = 0;
    uint32_t acc = 0;
    for (int j = 0; j < d; j++) {
        if ((j & 7) == 0) {
            acc = (uint32_t)row[b] | ((uint32_t)row[b + 1] << 8) | ((uint32_t)row[b + 2] << 16);
            b += 3;
        }
        x[j] = kCentroid[(acc >> (3 * (j & 7))) & 7u] * s;
        bit++;
    }
}

/* score of a rotated query against a cache row: sum_j q_rot[j] * centroid[code_j] * sigma */
float krk_turbo_dot(const float *q_rot, const unsigned char *row, int d) {
    const float s = krk_turbo_row_scale(row, d);
    float acc = 0.0f;
    int b = 0;
    for (int j = 0; j < d; j += 8) {
        uint32_t v = (uint32_t)row[b] | ((uint32_t)row[b + 1] << 8) | ((uint32_t)row[b + 2] << 16);
        b += 3;
        for (int m = 0; m < 8 && j + m < d; m++)
            acc += q_rot[j + m] * kCentroid[(v >> (3 * m)) & 7u];
    }
    return acc * s;
}

/* ---- rot4: per-32-block Lloyd-Max in the rotated basis (Kraken-x's rot4) ----
 * Row = one f16 block scale + 12 bytes of 3-bit codes per 32 values: 14 B/block,
 * 112 B at d=256 against f16's 512 (4.57x). The scale is the block RMS, not the
 * block max: the codebook is Lloyd-Max for N(0,1), so it wants the coordinate
 * standard deviation. A max-derived scale is inflated by E[max|N|]/sigma ~ 2.35
 * and coarsens every level; that uniform-grid variant measured a lower MSE and
 * still broke a model at the second token, so it is deliberately not used. */
int krk_rot4_row_bytes(int d) { return (d / 32) * 14; }

static uint16_t f32_to_f16(float v) {
    uint32_t x; memcpy(&x, &v, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = (int)((x >> 23) & 0xffu);
    uint32_t mant = x & 0x7fffffu;
    if (exp == 0xff) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
    int e = exp - 127 + 15;
    if (e >= 0x1f) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const int shift = 14 - e;
        uint32_t m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) { m++; if (m == 0x400u) { m = 0; if (++e >= 0x1f) return (uint16_t)(sign | 0x7c00u); } }
    return (uint16_t)(sign | ((uint32_t)e << 10) | m);
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) { x = sign; }
        else {
            int e = -1;
            do { e++; mant <<= 1; } while ((mant & 0x400u) == 0);
            mant &= 0x3ffu;
            x = sign | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 0x1f) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &x, 4); return f;
}

void krk_rot4_quant_row(const float *x, int d, uint32_t seed, unsigned char *row, float *scratch) {
    krk_turbo_rotate(x, scratch, d, seed);
    int out = 0;
    for (int o = 0; o < d; o += 32) {
        double m2 = 0.0;
        for (int i = 0; i < 32; i++) m2 += (double)scratch[o + i] * scratch[o + i];
        const float s = (float)sqrt(m2 / 32.0);
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        const uint16_t sh = f32_to_f16(s);
        memcpy(row + out, &sh, 2); out += 2;
        for (int g = 0; g < 4; g++) {
            uint32_t acc = 0;
            for (int b = 0; b < 8; b++)
                acc |= (uint32_t)turbo_nearest(scratch[o + g * 8 + b] * inv) << (3 * b);
            row[out++] = (unsigned char)(acc & 0xffu);
            row[out++] = (unsigned char)((acc >> 8) & 0xffu);
            row[out++] = (unsigned char)((acc >> 16) & 0xffu);
        }
    }
}

void krk_rot4_dequant_row(const unsigned char *row, int d, float *y) {
    int in = 0;
    for (int o = 0; o < d; o += 32) {
        uint16_t sh; memcpy(&sh, row + in, 2); in += 2;
        const float s = f16_to_f32(sh);
        for (int g = 0; g < 4; g++) {
            const uint32_t acc = (uint32_t)row[in] | ((uint32_t)row[in + 1] << 8) | ((uint32_t)row[in + 2] << 16);
            in += 3;
            for (int b = 0; b < 8; b++)
                y[o + g * 8 + b] = s * kCentroid[(acc >> (3 * b)) & 7u];
        }
    }
}

/* rot4 score: sum over blocks of s * sum_g q_rot * centroid[code] */
float krk_rot4_dot(const float *q_rot, const unsigned char *row, int d) {
    float acc = 0.0f;
    int in = 0;
    for (int o = 0; o < d; o += 32) {
        uint16_t sh; memcpy(&sh, row + in, 2); in += 2;
        const float s = f16_to_f32(sh);
        for (int g = 0; g < 4; g++) {
            const uint32_t a = (uint32_t)row[in] | ((uint32_t)row[in + 1] << 8) | ((uint32_t)row[in + 2] << 16);
            in += 3;
            for (int b = 0; b < 8; b++)
                acc += q_rot[o + g * 8 + b] * kCentroid[(a >> (3 * b)) & 7u] * s;
        }
    }
    return acc;
}


/* ---- ternary KV (t3): 3-level Lloyd-Max for N(0,1) over the same rotation ----
 * Row = ceil(d/5) bytes of base-3 packed trits + one f32 scale (sigma), i.e. the
 * weights' own 5-trit packing and a dot product that is an exact integer sum, so
 * the attention score can use the same dp4a path as the expert GEMM. d=256 -> 56 B
 * against rot4's 112 (2x) and f16's 512 (9.1x). Three levels for N(0,1) put the
 * boundary at +-0.6120 and the reconstruction points at +-1.2240. */
#define T3_BOUND 0.6120046f
#define T3_CENT  1.2240083f

int krk_t3_row_bytes(int d) { return (d + 4) / 5 + 4; }

void krk_t3_quant_row(const float *x, int d, uint32_t seed, unsigned char *row, float *scratch) {
    krk_turbo_rotate(x, scratch, d, seed);
    double n2 = 0.0;
    for (int j = 0; j < d; j++) n2 += (double)scratch[j] * scratch[j];
    const float sigma = d > 0 ? (float)(sqrt(n2) / sqrt((double)d)) : 0.0f;
    const float inv = sigma > 0.0f ? 1.0f / sigma : 0.0f;
    const int nbytes = (d + 4) / 5;
    memset(row, 0, (size_t)nbytes);
    for (int j = 0; j < d; j += 5) {
        unsigned acc = 0, pow = 1;
        for (int m = 0; m < 5 && j + m < d; m++) {
            const float t = scratch[j + m] * inv;
            const int q = (t < -T3_BOUND) ? 0 : (t > T3_BOUND) ? 2 : 1;
            acc += (unsigned)q * pow; pow *= 3;
        }
        row[j / 5] = (unsigned char)acc;
    }
    memcpy(row + nbytes, &sigma, sizeof(float));
}

float krk_t3_row_scale(const unsigned char *row, int d) {
    float s = 0.0f; memcpy(&s, row + (d + 4) / 5, sizeof(float)); return s;
}

void krk_t3_dequant_row(const unsigned char *row, int d, float *y) {
    const float s = krk_t3_row_scale(row, d) * T3_CENT;
    for (int j = 0; j < d; j += 5) {
        unsigned acc = row[j / 5];
        for (int m = 0; m < 5 && j + m < d; m++) {
            const int t = (int)(acc % 3u); acc /= 3u;
            y[j + m] = (float)(t - 1) * s;
        }
    }
}

/* score against a ternary row: q_rot . ((t-1) * sigma * c), exact integers before the scale */
float krk_t3_dot(const float *q_rot, const unsigned char *row, int d) {
    const float s = krk_t3_row_scale(row, d) * T3_CENT;
    float acc = 0.0f;
    for (int j = 0; j < d; j += 5) {
        unsigned v = row[j / 5];
        for (int m = 0; m < 5 && j + m < d; m++) {
            const int t = (int)(v % 3u); v /= 3u;
            acc += q_rot[j + m] * (float)(t - 1);
        }
    }
    return acc * s;
}


/* ---- t3b: ternary with a per-32-block RMS scale (finer, 72 B/row at d=256) ---- */
int krk_t3b_row_bytes(int d) { return (d / 32) * 9; }

void krk_t3b_quant_row(const float *x, int d, uint32_t seed, unsigned char *row, float *scratch) {
    krk_turbo_rotate(x, scratch, d, seed);
    int o = 0;
    for (int b0 = 0; b0 < d; b0 += 32) {
        double m2 = 0.0;
        for (int i = 0; i < 32; i++) m2 += (double)scratch[b0 + i] * scratch[b0 + i];
        const float sigma = (float)sqrt(m2 / 32.0);
        const float inv = sigma > 0.0f ? 1.0f / sigma : 0.0f;
        const uint16_t sh = f32_to_f16(sigma);
        memcpy(row + o, &sh, 2); o += 2;
        for (int j = 0; j < 32; j += 5) {
            unsigned acc = 0, pow = 1;
            for (int m = 0; m < 5 && j + m < 32; m++) {
                const float t = scratch[b0 + j + m] * inv;
                acc += (unsigned)((t < -T3_BOUND) ? 0 : (t > T3_BOUND) ? 2 : 1) * pow; pow *= 3;
            }
            row[o++] = (unsigned char)acc;
        }
    }
}

void krk_t3b_dequant_row(const unsigned char *row, int d, float *y) {
    int in = 0;
    for (int b0 = 0; b0 < d; b0 += 32) {
        uint16_t sh; memcpy(&sh, row + in, 2); in += 2;
        const float s = f16_to_f32(sh) * T3_CENT;
        for (int j = 0; j < 32; j += 5) {
            unsigned v = row[in++];
            for (int m = 0; m < 5 && j + m < 32; m++) {
                const int t = (int)(v % 3u); v /= 3u;
                y[b0 + j + m] = (float)(t - 1) * s;
            }
        }
    }
}


/* ---- t2: 4-level (2-bit) Lloyd-Max per 32-block -- between t3 and rot4 ----
 * levels +-1.510, +-0.4528; boundaries +-0.9816, 0. Row = 2 B scale + 8 B codes
 * per 32 values = 10 B, d=256 -> 80 B (6.4x smaller than f16). */
static const float T2_C[4] = {-1.51041761f, -0.45278004f, 0.45278004f, 1.51041761f};
static const float T2_B[3] = {-0.98159883f, 0.0f, 0.98159883f};
int krk_t2_row_bytes(int d) { return (d / 32) * 10; }
void krk_t2_quant_row(const float *x, int d, uint32_t seed, unsigned char *row, float *scratch) {
    krk_turbo_rotate(x, scratch, d, seed);
    int o = 0;
    for (int b0 = 0; b0 < d; b0 += 32) {
        double m2 = 0.0;
        for (int i = 0; i < 32; i++) m2 += (double)scratch[b0 + i] * scratch[b0 + i];
        const float sigma = (float)sqrt(m2 / 32.0);
        const float inv = sigma > 0.0f ? 1.0f / sigma : 0.0f;
        const uint16_t sh = f32_to_f16(sigma);
        memcpy(row + o, &sh, 2); o += 2;
        for (int g = 0; g < 4; g++) {
            unsigned acc = 0;
            for (int b = 0; b < 8; b++) {
                const float t = scratch[b0 + g * 8 + b] * inv;
                int k = 0; while (k < 3 && t > T2_B[k]) k++;
                acc |= (unsigned)k << (2 * b);
            }
            row[o++] = (unsigned char)(acc & 0xff);
            row[o++] = (unsigned char)((acc >> 8) & 0xff);
        }
    }
}
void krk_t2_dequant_row(const unsigned char *row, int d, float *y) {
    int in = 0;
    for (int b0 = 0; b0 < d; b0 += 32) {
        uint16_t sh; memcpy(&sh, row + in, 2); in += 2;
        const float s = f16_to_f32(sh);
        for (int g = 0; g < 4; g++) {
            const unsigned a = (unsigned)row[in] | ((unsigned)row[in + 1] << 8); in += 2;
            for (int b = 0; b < 8; b++) y[b0 + g * 8 + b] = s * T2_C[(a >> (2 * b)) & 3u];
        }
    }
}
float krk_t2_dot(const float *q_rot, const unsigned char *row, int d) {
    float acc = 0.0f; int in = 0;
    for (int b0 = 0; b0 < d; b0 += 32) {
        uint16_t sh; memcpy(&sh, row + in, 2); in += 2;
        const float s = f16_to_f32(sh);
        for (int g = 0; g < 4; g++) {
            const unsigned a = (unsigned)row[in] | ((unsigned)row[in + 1] << 8); in += 2;
            for (int b = 0; b < 8; b++) acc += q_rot[b0 + g * 8 + b] * T2_C[(a >> (2 * b)) & 3u] * s;
        }
    }
    return acc;
}


/* ---- rot4ls: rot4's row layout and readers, with a least-squares block scale ----
 * The codes are chosen with the block RMS scale, then the scale is refined to
 * s = (c.x)/(c.c) for the chosen codebook vector c (one extra dot per block at
 * encode time). One re-quantisation pass follows with the refined scale. Same
 * 112 B/row and the same dequant/dot readers; only the stored scale differs. */
void krk_rot4ls_quant_row(const float *x, int d, uint32_t seed, unsigned char *row, float *scratch) {
    krk_turbo_rotate(x, scratch, d, seed);
    int out = 0;
    for (int o = 0; o < d; o += 32) {
        double m2 = 0.0;
        for (int i = 0; i < 32; i++) m2 += (double)scratch[o + i] * scratch[o + i];
        float s = (float)sqrt(m2 / 32.0);
        if (s <= 0.0f) s = 1e-12f;
        int idx[32];
        for (int i = 0; i < 32; i++) idx[i] = turbo_nearest(scratch[o + i] / s);
        /* least-squares scale for the chosen codebook vector */
        double num = 0.0, den = 0.0;
        for (int i = 0; i < 32; i++) {
            const double c = kCentroid[idx[i]];
            num += c * scratch[o + i]; den += c * c;
        }
        if (den > 0.0) s = (float)(num / den);
        /* one re-quantisation pass with the refined scale */
        for (int i = 0; i < 32; i++) idx[i] = turbo_nearest(scratch[o + i] / (s > 0.0f ? s : 1e-12f));
        num = 0.0; den = 0.0;
        for (int i = 0; i < 32; i++) {
            const double c = kCentroid[idx[i]];
            num += c * scratch[o + i]; den += c * c;
        }
        if (den > 0.0) s = (float)(num / den);
        const uint16_t sh = f32_to_f16(s);
        memcpy(row + out, &sh, 2); out += 2;
        for (int g = 0; g < 4; g++) {
            uint32_t acc = 0;
            for (int b = 0; b < 8; b++) acc |= (uint32_t)idx[g * 8 + b] << (3 * b);
            row[out++] = (unsigned char)(acc & 0xffu);
            row[out++] = (unsigned char)((acc >> 8) & 0xffu);
            row[out++] = (unsigned char)((acc >> 16) & 0xffu);
        }
    }
}

/* ---- selftest: orthogonality, distortion, inner-product preservation ---- */
static uint32_t rng_state = 12345u;
static float frand(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((rng_state >> 8) & 0xffffff) / 16777216.0f * 2.0f - 1.0f;
}

void krk_selftest(int d, int nvec, float *out) {
    /* out[0] turbo3 relative MSE, out[1] max relative inner-product error,
       out[2] rot4 relative MSE, out[3] turbo3 row bytes, out[4] rot4 row bytes */
    float *x = malloc((size_t)d * sizeof(float));
    float *y = malloc((size_t)d * sizeof(float));
    float *k = malloc((size_t)d * sizeof(float));
    float *qr = malloc((size_t)d * sizeof(float));
    float *kr = malloc((size_t)d * sizeof(float));
    float *kq = malloc((size_t)d * sizeof(float));
    unsigned char *row = malloc((size_t)krk_turbo_row_bytes(d));
    unsigned char *row4 = malloc((size_t)krk_rot4_row_bytes(d));
    double mse = 0.0, mse4 = 0.0, ipmax = 0.0;
    for (int v = 0; v < nvec; v++) {
        for (int j = 0; j < d; j++) { x[j] = frand() * 2.5f; k[j] = frand(); }
        const uint32_t seed = krk_turbo_seed(v & 7, v & 1);
        krk_turbo_quant_row(x, d, seed, row, y);
        krk_turbo_dequant_row(row, d, kq);
        krk_turbo_unrotate(kq, y, d, seed);
        double e = 0.0, nrm = 0.0;
        for (int j = 0; j < d; j++) { const double t = (double)y[j] - x[j]; e += t * t; nrm += (double)x[j] * x[j]; }
        mse += e / (nrm > 0 ? nrm : 1.0);
        /* orthogonality: <q,k> must equal <Rq,Rk> */
        krk_turbo_rotate(x, qr, d, seed);
        krk_turbo_rotate(k, kr, d, seed);
        double a = 0.0, b = 0.0;
        for (int j = 0; j < d; j++) { a += (double)x[j] * k[j]; b += (double)qr[j] * kr[j]; }
        const double den = fabs(a) > 1e-9 ? fabs(a) : 1.0;
        const double rel = fabs(a - b) / den;
        if (rel > ipmax) ipmax = rel;
        krk_rot4_quant_row(x, d, seed, row4, y);
        krk_rot4_dequant_row(row4, d, kq);
        krk_turbo_unrotate(kq, y, d, seed);
        double e4 = 0.0, n4 = 0.0;
        for (int j = 0; j < d; j++) { const double t = (double)y[j] - x[j]; e4 += t * t; n4 += (double)x[j] * x[j]; }
        mse4 += e4 / (n4 > 0 ? n4 : 1.0);
    }
    out[0] = (float)(mse / nvec);
    out[1] = (float)ipmax;
    out[2] = (float)(mse4 / nvec);
    out[3] = (float)krk_turbo_row_bytes(d);
    out[4] = (float)krk_rot4_row_bytes(d);
    free(x); free(y); free(k); free(qr); free(kr); free(kq); free(row); free(row4);
}
