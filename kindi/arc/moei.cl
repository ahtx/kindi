/* Grouped Q4_K prompt products on Intel Xe2.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. */
#include "kq.cl"

kernel void k_moe_gather_i8(global const int* pairs, int repeats,
                            global const char* src, int K, global char* dst) {
    const int i = get_group_id(0);
    global const uint4* x = (global const uint4*)(src + (long)(pairs[i] / repeats) * K);
    global uint4* y = (global uint4*)(dst + (long)i * K);
    for (int k = get_local_id(0); k < K / 16; k += get_local_size(0)) y[k] = x[k];
}

/* The tile list selects one expert and up to 32 activation rows. The
   Q4_K scale and minimum correction are the same as in gemmi_q4k. */
REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_gemmi_q4k(global const uchar* qs, global const uchar* hd, int R, int K,
                          global const int* tiles, global const int* pairs, int repeats,
                          global const char* xg, global const float* xs, global const int* sx,
                          global float* y, int stride) {
    const int tile = get_group_id(0);
    if (tile >= tiles[0]) return;
    const int4 desc = vload4(0, tiles + 4 + 4 * tile);
    const int expert = desc.x, start = desc.y, n = desc.z;
    const int r = 128 * get_group_id(1) + 16 * get_sub_group_id() + get_sub_group_local_id();
    const int nb = K >> 8, groups = (n + 7) >> 3;
    const long row = ((long)expert * R + min(r, R - 1)) * nb;
    int ids[32];
    float accum[32];
    for (int t = 0; t < n; t++) {
        ids[t] = pairs[start + t] / repeats;
        accum[t] = 0.f;
    }
    for (int b = 0; b < nb; b++) {
        const uint4 h = vload4(0, (global const uint*)(hd + (row + b) * 16));
        int scale[8], offset[8];
        for (int j = 0; j < 8; j++) {
            const int k = j & 3, u = j >> 2;
            const int a = (h.s1 >> (8 * k)) & 255, v = (h.s2 >> (8 * k)) & 255, z = (h.s3 >> (8 * k)) & 255;
            scale[j] = ((u ? z : a) & 15) | ((a >> (2 * u)) & 48);
            offset[j] = ((u ? z >> 4 : v) & 15) | ((v >> (2 * u)) & 48);
        }
        int8 dots[4];
        for (int g = 0; g < groups; g++) dots[g] = (int8)0;
        global const uint* packed = (global const uint*)(qs + (row + b) * 128);
        for (int c = 0; c < 4; c++) {
            const uint8 q = vload8(c, packed);
            for (int half_block = 0; half_block < 2; half_block++) {
                const int j = 2 * c + half_block;
                const uint8 codes = (q >> (4 * half_block)) & (uint8)0x0F0F0F0Fu;
                ushort a32[32];
                intel_sub_group_2d_block_read_8b_32r32x1c(
                    (global void*)xg, K, start + n, K, (int2)(256 * b + 32 * j, start), a32);
                for (int g = 0; g < groups; g++) {
                    short8 a;
                    for (int t = 0; t < 8; t++) a[t] = as_short(a32[8 * g + t]);
                    dots[g] += intel_sub_group_i8_u8_matrix_mad_k32(a, codes, (int8)0) * scale[j];
                }
            }
        }
        const float d = h2f((ushort)h.s0), dm = h2f((ushort)(h.s0 >> 16));
        for (int t = 0; t < n; t++) {
            global const int* s = sx + (long)ids[t] * (K >> 5) + 8 * b;
            int bias = 0;
            for (int j = 0; j < 8; j++) bias += s[j] * offset[j];
            const float dx = xs[(long)ids[t] * nb + b];
            accum[t] += (float)dots[t >> 3][t & 7] * (d * dx) - (float)bias * (dm * dx);
        }
    }
    if (r < R)
        for (int t = 0; t < n; t++) y[(long)pairs[start + t] * stride + r] = accum[t];
}
