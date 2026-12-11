/* iq2xxs.h - GGML IQ2_XXS (type 16) block decoder.
 *
 * 256 values in 66 bytes: one f16 scale, 32 uint16 grid indices (the low byte
 * of each is a grid index, the high bits carry the signs and a 4-bit group
 * scale). This is the second expert format in the local V4.1 GSQ-RCO release;
 * it expands one block, never a tensor.
 */
#ifndef KRK_IQ2XXS_H
#define KRK_IQ2XXS_H

#include <stdint.h>
#include <string.h>

#include "iq1m.h"          /* iq1m_half */
#include "iq2xxs_tables.h"

#define KRK_IQ2XXS_BLOCK 66

static inline void iq2xxs_block_to_f32(const uint8_t *b, float *y) {
    const float d = iq1m_half((uint16_t)(b[0] | (b[1] << 8)));
    for (int ib32 = 0; ib32 < 8; ib32++) {
        uint32_t aux32[2];
        memcpy(aux32, b + 2 + 8 * ib32, sizeof aux32);
        const uint8_t *aux8 = (const uint8_t *)aux32;
        const float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            const uint8_t *grid = (const uint8_t *)&iq2xxs_grid[aux8[l]];
            const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
            for (int j = 0; j < 8; j++)
                y[j] = db * (float)grid[j] *
                       ((signs & (1u << j)) ? -1.0f : 1.0f);
            y += 8;
        }
    }
}

#endif
