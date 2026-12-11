/* iq1m.h - GGML IQ1_M (type 29) block decoder.
 *
 * One block is 256 values in 56 bytes: 32 bytes of grid-index low bits, 16
 * bytes of high bits/shift flags, 8 bytes of 3-bit scales. The 8-value
 * codebook is iq1s_grid[idx], idx = qs | ((qh << 8) & 0x700). Every group of
 * 32 values has two 3-bit scales; the block scale is a packed f16 assembled
 * from the top nibbles of the scale words, exactly as llama.cpp's
 * dequantize_row_iq1_m.
 *
 * This is the correctness-first decoder for the V4.1 IQ1_M expert path: it
 * expands one block into f32 registers/stack, never a whole tensor.
 */
#ifndef KRK_IQ1M_H
#define KRK_IQ1M_H

#include <stdint.h>
#include <string.h>

#include "iq1s_grid.h"

#define KRK_IQ1M_BLOCK 56

static inline float iq1m_half(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 127 - 15 + 1;
            while (!(m & 0x400u)) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e - 15 + 127) << 23) | (m << 13);
    }
    float r;
    memcpy(&r, &f, sizeof r);
    return r;
}

/* Decode one 56-byte block into y[256]. */
static inline void iq1m_block_to_f32(const uint8_t *b, float *y) {
    const uint16_t *sc = (const uint16_t *)(b + 48);
    const uint16_t su = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) |
                                   ((sc[2] >> 4) & 0x0f00u) |
                                   (sc[3] & 0xf000u));
    const float d = iq1m_half(su);
    const uint8_t *qs = b;
    const uint8_t *qh = b + 32;
    for (int ib = 0; ib < 8; ib++) {
        const int sh = 6 * (ib & 1);
        const float dl1 = d * (float)(2 * ((sc[ib >> 1] >> (sh + 0)) & 7) + 1);
        const float dl2 = d * (float)(2 * ((sc[ib >> 1] >> (sh + 3)) & 7) + 1);
        uint16_t idx[4];
        float delta[4];
        idx[0] = (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700));
        idx[1] = (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700));
        idx[2] = (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700));
        idx[3] = (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700));
        delta[0] = (qh[0] & 0x08) ? -0.125f : 0.125f;
        delta[1] = (qh[0] & 0x80) ? -0.125f : 0.125f;
        delta[2] = (qh[1] & 0x08) ? -0.125f : 0.125f;
        delta[3] = (qh[1] & 0x80) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; l++) {
            const int8_t *grid = (const int8_t *)&iq1s_grid[idx[l]];
            const float dl = l < 2 ? dl1 : dl2;
            for (int j = 0; j < 8; j++)
                y[j] = dl * ((float)grid[j] + delta[l]);
            y += 8;
        }
        qs += 4;
        qh += 2;
    }
}

#endif
