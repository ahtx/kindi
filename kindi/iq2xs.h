/* iq2xs.h - GGML IQ2_XS (type 17) block decoder.
 *
 * 256 values in 74 bytes: one f16 scale, 32 uint16 grid indices (low 9 bits
 * index iq2xs_grid, the high 7 bits index the sign table) and 8 scale bytes
 * (one low/high nibble per 32-value group). The third expert format in the
 * local V4.1 GSQ-RCO release.
 */
#ifndef KRK_IQ2XS_H
#define KRK_IQ2XS_H

#include <stdint.h>

#include "iq1m.h"          /* iq1m_half */
#include "iq2xxs_tables.h"

#define KRK_IQ2XS_BLOCK 74

static inline void iq2xs_block_to_f32(const uint8_t *b, float *y) {
    const float d = iq1m_half((uint16_t)(b[0] | (b[1] << 8)));
    const uint16_t *qs = (const uint16_t *)(b + 2);
    const uint8_t *sc = b + 66;
    for (int ib32 = 0; ib32 < 8; ib32++) {
        const float db[2] = {
            d * (0.5f + (float)(sc[ib32] & 0xF)) * 0.25f,
            d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f,
        };
        for (int l = 0; l < 4; l++) {
            const uint16_t q = qs[4 * ib32 + l];
            const uint8_t *grid = (const uint8_t *)&iq2xs_grid[q & 511];
            const uint8_t signs = ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; j++)
                y[j] = db[l >> 1] * (float)grid[j] *
                       ((signs & (1u << j)) ? -1.0f : 1.0f);
            y += 8;
        }
    }
}

#endif
