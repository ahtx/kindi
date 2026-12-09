/* dsv4_cpu.c - CPU matrix-vector kernels for DeepSeek-V4 K160 (GGUF types 0/1/8/10/16).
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
 * Build (static runtime, OpenMP):
 *   gcc -O3 -march=native -fopenmp -shared -static-libgcc -static-libgomp \
 *       -o dsv4_cpu.dll kindi/dsv4_cpu.c -I kindi
 */
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "inkling2_deq.h"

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
static inline int dot16_i8(const int32_t* a, const int32_t* b, int nw) {
    int s = 0;
    for (int i = 0; i < nw; i++) s += dot4_i8(a[i], b[i]);
    return s;
}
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

/* one row of ty with the quantised activation XQ/XS (or float XF for 0/1/30) */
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

void dsv4_mv(int ty, const uint8_t* W, int rows, int cols, const int8_t* xq, const float* xs,
             const float* xf, float* y) {
    const size_t rb = dsv4_row_bytes(ty, cols);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int r = 0; r < rows; r++)
        y[r] = row_dot(ty, W + (size_t)r * rb, cols, xq, xs, xf);
}
