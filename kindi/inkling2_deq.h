/* inkling2_deq.h - standalone row dequantisation for the Inkling-2 native engine.
 *
 * The engine's fast paths consume Q4_0 / Q8_0 / Q5_K / NVFP4 / the repacked IQ2 forms directly. Files
 * whose tensors are in other GGML formats (the shipped IQ3_S / Q2_K_XL conversions: Q4_K, Q6_K,
 * IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, Q2_0) are read through
 * ikdeq_row(), which reproduces gguf/quants.py's decode (llama.cpp's dequantize_row_*) value for bit.
 *
 * The codebooks come from inkling2_grids.h, generated from the gguf package by
 * tools/gen_ik_inkling_grids.py. The values are the grids' own integers; the block scale is applied
 * here exactly as the reference does, so a comparison against gguf.quants.dequantize is exact.
 */
#ifndef IKDEQ_H
#define IKDEQ_H

#include <stdint.h>
#include <string.h>
#include <math.h>

#include "inkling2_grids.h"

/* the widest row any caller decodes (the engine's attention output is IK_QDIM = 3072 > IK_D) */
#ifndef IKDEQ_MAX_COLS
#define IKDEQ_MAX_COLS 4096
#endif

/* GGML block geometry, (values per block, bytes per block) */
static int ikdeq_block(int ty, int* per) {
    switch (ty) {
        case 0:  *per = 1;   return 4;      /* F32 */
        case 1:  *per = 1;   return 2;      /* F16 */
        case 2:  *per = 32;  return 18;     /* Q4_0 */
        case 6:  *per = 32;  return 22;     /* Q5_0 */
        case 8:  *per = 32;  return 34;     /* Q8_0 */
        case 12: *per = 256; return 144;    /* Q4_K */
        case 13: *per = 256; return 176;    /* Q5_K */
        case 14: *per = 256; return 210;    /* Q6_K */
        case 16: *per = 256; return 66;     /* IQ2_XXS */
        case 17: *per = 256; return 74;     /* IQ2_XS */
        case 18: *per = 256; return 98;     /* IQ3_XXS */
        case 19: *per = 256; return 50;     /* IQ1_S */
        case 20: *per = 32;  return 18;     /* IQ4_NL */
        case 21: *per = 256; return 110;    /* IQ3_S */
        case 22: *per = 256; return 82;     /* IQ2_S */
        case 23: *per = 256; return 136;    /* IQ4_XS */
        case 30: *per = 1;   return 2;      /* BF16 */
        case 39: *per = 32;  return 17;     /* MXFP4 */
        case 40: *per = 64;  return 36;     /* NVFP4 */
        case 42: *per = 64;  return 18;     /* Q2_0 */
        default: *per = 0;   return 0;
    }
}

/* bytes of one row of `cols` values, 0 for an unknown type */
static size_t ikdeq_row_bytes(int ty, int cols) {
    int per = 0;
    const int b = ikdeq_block(ty, &per);
    if (!b || per <= 0 || cols % per) return 0;
    return (size_t)(cols / per) * (size_t)b;
}

static float ikdeq_h2f(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, u;
    if (e == 0) {
        if (m == 0) { memcpy(&u, &s, 4); float f; memcpy(&f, &u, 4); return f; }
        const float v = ldexpf((float)m, -24);
        return (h & 0x8000u) ? -v : v;
    }
    if (e == 31) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}

static float ikdeq_bf16(const uint8_t* p) {
    const uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8);
    const uint32_t f = u << 16;
    float r; memcpy(&r, &f, 4); return r;
}

/* one sign byte of ksigns_iq2xs -> 8 sign factors (+1 / -1) */
static const float ikdeq_sgn[2] = {1.0f, -1.0f};

/* Q4_K / Q5_K scale-min unpacking, exactly Q4_K.get_scale_min */
static void ikdeq_k_scale_min(const uint8_t* s, int* sc, int* mn) {
    for (int j = 0; j < 4; j++) {
        sc[j] = s[j] & 0x3F;
        mn[j] = s[4 + j] & 0x3F;
        sc[4 + j] = (s[8 + j] & 0x0F) | ((s[j] >> 2) & 0x30);
        mn[4 + j] = (s[8 + j] >> 4) | ((s[4 + j] >> 2) & 0x30);
    }
}

/* decode exactly `cols` values of type ty from src (row start) into y (cols floats) */
static void ikdeq_row(int ty, const uint8_t* src, float* y, int cols) {
    int per = 0;
    ikdeq_block(ty, &per);
    const int nb = per > 0 ? cols / per : 0;

    if (ty == 0) { memcpy(y, src, (size_t)cols * 4); return; }
    if (ty == 1) { for (int i = 0; i < cols; i++) y[i] = ikdeq_h2f(((const uint16_t*)src)[i]); return; }
    if (ty == 30) { for (int i = 0; i < cols; i++) y[i] = ikdeq_bf16(src + 2 * i); return; }

    for (int b = 0; b < nb; b++) {
        const uint8_t* blk = src + (size_t)b * (size_t)(ikdeq_block(ty, &per));
        float* o = y + (size_t)b * 256 > y + cols ? y + cols : y + (size_t)b * 256;   /* unused guard */
        o = y + (size_t)b * per;

        if (ty == 2) {                                  /* Q4_0 */
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const uint8_t* q = blk + 2;
            for (int j = 0; j < 32; j++) {
                const int v = (j < 16) ? (q[j] & 0x0F) : (q[j - 16] >> 4);
                o[j] = d * (float)(v - 8);
            }
        } else if (ty == 6) {                           /* Q5_0 */
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            uint32_t qh; memcpy(&qh, blk + 2, 4);
            const uint8_t* q = blk + 6;
            for (int j = 0; j < 16; j++) {
                const int xh0 = ((qh >> j) << 4) & 0x10;
                const int xh1 = (qh >> (j + 12)) & 0x10;
                o[j] = d * (float)(((q[j] & 0x0F) | xh0) - 16);
                o[j + 16] = d * (float)(((q[j] >> 4) | xh1) - 16);
            }
        } else if (ty == 8) {                           /* Q8_0 */
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const int8_t* q = (const int8_t*)(blk + 2);
            for (int j = 0; j < 32; j++) o[j] = d * (float)q[j];
        } else if (ty == 20) {                          /* IQ4_NL */
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const uint8_t* q = blk + 2;
            for (int j = 0; j < 32; j++) {
                const int v = (j < 16) ? (q[j] & 0x0F) : (q[j - 16] >> 4);
                o[j] = d * (float)ik_kv_iq4nl[v];
            }
        } else if (ty == 40) {                          /* NVFP4: 4 UE4M3 sub-block scales + 32 bytes of nibbles */
            static const signed char e2m1[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
            for (int g = 0; g < 4; g++) {
                const int e = blk[g] >> 3, mn = blk[g] & 7;
                float dg = (e == 0) ? (float)mn * 2.0f / 512.0f : (1.0f + (float)mn / 8.0f) * exp2f((float)e - 7.0f);
                if (blk[g] == 0 || blk[g] == 0x7F) dg = 0.f;
                dg *= 0.5f;                              /* the same 0.5 factor as ggml/gguf */
                for (int j = 0; j < 16; j++) {
                    const int code = (blk[4 + 8 * g + (j >> 1)] >> (4 * (j & 1))) & 15;
                    o[g * 16 + j] = dg * (float)e2m1[code];
                }
            }
        } else if (ty == 39) {                          /* MXFP4: E8M0 scale, 16 bytes of E2M1 nibbles */
            static const signed char e2m1[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
            const float d = exp2f((float)((int)blk[0] - 127));
            for (int j = 0; j < 32; j++) {
                const int code = (blk[1 + (j & 15)] >> (4 * (j >> 4))) & 15;
                o[j] = 0.5f * d * (float)e2m1[code];
            }
        } else if (ty == 42) {                          /* Q2_0: 64 values, d + 16 bytes of 2-bit codes */
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const uint8_t* q = blk + 2;
            for (int j = 0; j < 64; j++) {
                const int v = (q[j / 4] >> (2 * (j % 4))) & 0x03;
                o[j] = d * (float)(v - 1);
            }
        } else if (ty == 12 || ty == 13) {              /* Q4_K / Q5_K */
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const float dmin = ikdeq_h2f((uint16_t)(blk[2] | (blk[3] << 8)));
            int sc[8], mn[8];
            ikdeq_k_scale_min(blk + 4, sc, mn);
            const uint8_t* qs = blk + (ty == 12 ? 16 : 48);
            const uint8_t* qh = (ty == 13) ? (blk + 16) : NULL;
            for (int s = 0; s < 8; s++) {
                const float dd = d * (float)sc[s], dm = dmin * (float)mn[s];
                const uint8_t* qb = qs + 32 * (s >> 1);
                for (int j = 0; j < 32; j++) {
                    int v = (s & 1) ? (qb[j] >> 4) : (qb[j] & 0x0F);
                    if (qh) v |= ((qh[j] >> s) & 0x01) << 4;
                    o[s * 32 + j] = dd * (float)v - dm;
                }
            }
        } else if (ty == 14) {                          /* Q6_K */
            const float d = ikdeq_h2f((uint16_t)(blk[208] | (blk[209] << 8)));
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = (const int8_t*)(blk + 192);
            for (int h2 = 0; h2 < 2; h2++) {
                const int base = h2 * 128;
                for (int l = 0; l < 32; l++) {
                    const int is = l / 16;      /* sc advances by 8 per half */
                    const int8_t q1 = (int8_t)((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int8_t q2 = (int8_t)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    o[base + l + 0]  = d * (float)sc[is + 0] * (float)q1;
                    o[base + l + 32] = d * (float)sc[is + 2] * (float)q2;
                    o[base + l + 64] = d * (float)sc[is + 4] * (float)q3;
                    o[base + l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
                ql += 64; qh += 32; sc += 8;
            }
        } else if (ty == 23) {                          /* IQ4_XS */
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const uint16_t h = (uint16_t)(blk[2] | (blk[3] << 8));
            const uint8_t* sl = blk + 4;
            const uint8_t* qs = blk + 8;
            for (int s = 0; s < 8; s++) {
                const int l = (s & 1) ? (sl[s >> 1] >> 4) : (sl[s >> 1] & 0x0F);
                const int hh = (h >> (2 * s)) & 0x03;
                const float dl = d * (float)((int8_t)((l | (hh << 4)) - 32));
                const uint8_t* qb = qs + 16 * s;
                for (int j = 0; j < 32; j++) {
                    const int v = (j < 16) ? (qb[j] & 0x0F) : (qb[j - 16] >> 4);
                    o[s * 32 + j] = dl * (float)ik_kv_iq4nl[v];
                }
            }
        } else if (ty == 16) {                          /* IQ2_XXS: 16 uint32 pairs per 256 values */
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const uint8_t* q = blk + 2;
            for (int s = 0; s < 8; s++) {               /* 32 values each */
                const uint32_t lo = (uint32_t)q[8 * s] | ((uint32_t)q[8 * s + 1] << 8) |
                                    ((uint32_t)q[8 * s + 2] << 16) | ((uint32_t)q[8 * s + 3] << 24);
                const uint32_t hi = (uint32_t)q[8 * s + 4] | ((uint32_t)q[8 * s + 5] << 8) |
                                    ((uint32_t)q[8 * s + 6] << 16) | ((uint32_t)q[8 * s + 7] << 24);
                const float db = d * (0.5f + (float)(hi >> 28)) * 0.25f;
                for (int g = 0; g < 4; g++) {           /* 8 values each */
                    const int gi = (int)((lo >> (8 * g)) & 0xFF);
                    const int si = (int)((hi >> (7 * g)) & 0x7F);
                    const uint8_t sg = ikdeq_ksigns[si];
                    for (int j = 0; j < 8; j++) {
                        const float v = (float)ik_grid_iq2xxs[gi * 8 + j] * ikdeq_sgn[(sg >> j) & 1];
                        o[s * 32 + g * 8 + j] = db * v;
                    }
                }
            }
        } else if (ty == 17) {                          /* IQ2_XS: 16 uint16 + 8 scale bytes per 256 */
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const uint8_t* q = blk + 2;                 /* 64 bytes = 32 uint16, one per 8 values */
            const uint8_t* sc = blk + 66;               /* 8 bytes = 16 nibbles, one per 16 values */
            for (int s = 0; s < 8; s++) {
                for (int g = 0; g < 4; g++) {
                    const int k = 4 * s + g;
                    const uint16_t qq = (uint16_t)(q[2 * k] | (q[2 * k + 1] << 8));
                    const int sn = ((k >> 1) & 1) ? (sc[k >> 2] >> 4) : (sc[k >> 2] & 0x0F);
                    const float db = d * (0.5f + (float)sn) * 0.25f;
                    const int gi = qq & 511;
                    const int si = qq >> 9;
                    const uint8_t sg = ikdeq_ksigns[si];
                    for (int j = 0; j < 8; j++) {
                        const float v = (float)ik_grid_iq2xs[gi * 8 + j] * ikdeq_sgn[(sg >> j) & 1];
                        o[s * 32 + g * 8 + j] = db * v;
                    }
                }
            }
        } else if (ty == 18) {                          /* IQ3_XXS: 64 qs + 32 scale/sign bytes per 256 */
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const uint8_t* q = blk + 2;                 /* 64 bytes, 4 grid indices per 32 values */
            const uint8_t* sc = blk + 66;               /* 32 bytes, 4 bytes per 32 values */
            for (int s = 0; s < 8; s++) {
                const uint8_t* sb = sc + 4 * s;
                const uint32_t word = (uint32_t)sb[0] | ((uint32_t)sb[1] << 8) |
                                      ((uint32_t)sb[2] << 16) | ((uint32_t)sb[3] << 24);
                const float db = d * (0.5f + (float)(word >> 28)) * 0.5f;
                for (int g = 0; g < 8; g++) {           /* 4 values per grid entry */
                    const uint8_t sg = ikdeq_ksigns[(word >> (7 * (g >> 1))) & 0x7F];
                    const int gi = q[8 * s + g];
                    for (int j = 0; j < 4; j++) {
                        const int vj = 4 * g + j;
                        const float v = (float)ik_grid_iq3xxs[gi * 4 + j] * ikdeq_sgn[(sg >> (vj & 7)) & 1];
                        o[s * 32 + vj] = db * v;
                    }
                }
            }
        } else if (ty == 21) {                          /* IQ3_S: qs 64, qh 8, signs 32, scales 4.
                                                           Follows gguf-py (which the Splash reference uses);
                                                           llama.cpp's dequantize_row_iq3_s reads the qh
                                                           bits differently - see docs/MOE_AMD_FINDINGS.md */
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 66;
            const uint8_t* sg = blk + 74;
            const uint8_t* sc = blk + 106;
            for (int s = 0; s < 8; s++) {
                const int sn = (s & 1) ? (sc[s >> 1] >> 4) : (sc[s >> 1] & 0x0F);
                const float db = d * (float)(1 + 2 * sn);
                for (int g = 0; g < 8; g++) {           /* 4 values per grid entry */
                    const int k = 8 * s + g;
                    const int gi = qs[k] | (((qh[k >> 3] >> (k & 7)) & 1) << 8);
                    const uint8_t sgb = sg[s * 4 + (g >> 1)];
                    for (int j = 0; j < 4; j++) {
                        const int vj = 4 * g + j;
                        const float v = (float)ik_grid_iq3s[gi * 4 + j] *
                                        (((sgb >> (vj & 7)) & 1) ? -1.f : 1.f);
                        o[s * 32 + vj] = db * v;
                    }
                }
            }
        } else if (ty == 22) {                          /* IQ2_S: qs 32, signs 32, qh 8, scales 8 */
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const uint8_t* qs = blk + 2;
            const uint8_t* sg = blk + 34;
            const uint8_t* qh = blk + 66;
            const uint8_t* sc = blk + 74;
            for (int s = 0; s < 8; s++) {
                for (int g = 0; g < 4; g++) {
                    const int k = 4 * s + g;
                    const int sn = ((k >> 1) & 1) ? (sc[k >> 2] >> 4) : (sc[k >> 2] & 0x0F);
                    const float db = d * (0.5f + (float)sn) * 0.25f;
                    const int gi = qs[k] | (((qh[s] >> (2 * g)) & 0x03) << 8);
                    const uint8_t sgb = sg[k];
                    for (int j = 0; j < 8; j++) {
                        const float v = (float)ik_grid_iq2s[gi * 8 + j] * ikdeq_sgn[(sgb >> j) & 1];
                        o[s * 32 + g * 8 + j] = db * v;
                    }
                }
            }
        } else if (ty == 19) {                          /* IQ1_S: qs 32, qh 8 x uint16 */
            const float d = ikdeq_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 34;
            for (int s = 0; s < 8; s++) {
                const uint16_t h = (uint16_t)(qh[2 * s] | (qh[2 * s + 1] << 8));
                const float dl = d * (float)(2 * ((h >> 12) & 7) + 1);
                const float delta = (h & 0x8000) ? -0.125f : 0.125f;
                for (int g = 0; g < 4; g++) {
                    const int gi = qs[4 * s + g] | (((h >> (3 * g)) & 7) << 8);
                    for (int j = 0; j < 8; j++) {
                        o[s * 32 + g * 8 + j] = dl * ((float)ik_grid_iq1s[gi * 8 + j] + delta);
                    }
                }
            }
        } else {
            for (int j = 0; j < per; j++) o[j] = 0.f;
        }
    }
}

#endif /* IKDEQ_H */
