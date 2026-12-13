/* Pre-split activations for the precise Qwen4 Q8_0 prompt product.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. */
#include "qwen4p.cl"

#ifndef Q4_SPLIT_SUBGROUPS
#define Q4_SPLIT_SUBGROUPS 8
#endif
#define Q4_SPLIT_ROWS (Q4_SPLIT_SUBGROUPS * 16)
#ifndef Q4_Q8_TOKENS
#define Q4_Q8_TOKENS 32
#endif

kernel void k_q80_split(global const float* x, int n, global ushort* hi, global ushort* lo) {
    const int i = get_global_id(0);
    if (i < n) {
#if Q4_Q8_HI_ONLY
        hi[i] = as_ushort(convert_half(f2h2f(x[i])));
#else
        ushort h, l;
        hsplit(x[i], &h, &l);
        hi[i] = h;
        lo[i] = l;
#endif
    }
}

kernel void k_bf16_split(global const float* x, int n, global ushort* hi, global ushort* lo, global ushort* lo2) {
    const int i = get_global_id(0);
    if (i < n) {
        const float v = x[i];
        const ushort h = intel_convert_bfloat16_as_ushort(v);
        const float residual = v - bf2fp(h);
        const ushort l = intel_convert_bfloat16_as_ushort(residual);
        hi[i] = h;
        lo[i] = l;
        lo2[i] = intel_convert_bfloat16_as_ushort(residual - bf2fp(l));
    }
}

REQ __attribute__((reqd_work_group_size(Q4_SPLIT_ROWS, 1, 1)))
kernel void gemmp_bf16_split(global const uint* Wp, int R, int K,
                             global const ushort* hi, global const ushort* lo, global const ushort* lo2, int T,
                             global float* y, int ystride, int acc) {
    const int t0 = get_group_id(0) * 32;
    const int r0 = get_group_id(1) * Q4_SPLIT_ROWS + get_sub_group_id() * 16;
    const int r = r0 + get_sub_group_local_id();
    float8 C[4] = {(float8)0.f, (float8)0.f, (float8)0.f, (float8)0.f};
    for (int k0 = 0; k0 < K; k0 += 16) {
        const int2 coord = (int2)(k0, t0);
        ushort a0[32], a1[32], a2[32];
        int8 B;
        intel_sub_group_2d_block_read_16b_32r16x1c((global void*)hi, 2*K, T, 2*K, coord, a0);
        intel_sub_group_2d_block_read_16b_32r16x1c((global void*)lo, 2*K, T, 2*K, coord, a1);
        intel_sub_group_2d_block_read_16b_32r16x1c((global void*)lo2, 2*K, T, 2*K, coord, a2);
        intel_sub_group_2d_block_read_32b_8r16x1c((global void*)Wp, 4*R, K/2, 4*R, (int2)(r0, k0/2),
                                                  (private uint*)&B);
        __attribute__((opencl_unroll_hint))
        for (int i = 0; i < 4; i++) {
            C[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i, a0)), B, C[i]);
            C[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i, a1)), B, C[i]);
            C[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(i, a2)), B, C[i]);
        }
    }
    if (r < R)
        for (int i = 0; i < 4; i++)
            for (int m = 0; m < 8; m++) {
                const int t = t0 + 8 * i + m;
                if (t < T) {
                    global float* out = y + (long)t * ystride + r;
                    *out = acc ? *out + C[i][m] : C[i][m];
                }
            }
}

REQ __attribute__((reqd_work_group_size(Q4_SPLIT_ROWS, 1, 1)))
kernel void gemmp_q80_split(global const char* QS, global const ushort* D, int R, int K,
                            global const ushort* hi, global const ushort* lo, int T,
                            global float* y, int ystride, int acc, int packed_rows) {
    const int l = get_sub_group_local_id(), rb = get_group_id(1) * Q4_SPLIT_ROWS + get_sub_group_id() * 16;
    const int r = min(rb + l, R - 1), t0 = get_group_id(0) * Q4_Q8_TOKENS;
    float8 C[Q4_Q8_TOKENS / 8];
    __attribute__((opencl_unroll_hint))
    for (int i = 0; i < Q4_Q8_TOKENS / 8; i++) C[i] = (float8)0.f;
    for (int b = 0; b < K / 32; b++) {
        int8 B0, B1;
#if !Q4_Q8_PACK_SCALE || Q4_Q8_PACK_HALF
        if (packed_rows) {
#if Q4_Q8_PACK_HALF
            const int pitch = 4 * packed_rows;
#if Q4_Q8_WIDE_WEIGHT_LOAD
            int16 codes;
            intel_sub_group_2d_block_read_32b_16r16x1c((global void*)QS, pitch, K / 2, pitch,
                                                       (int2)(rb, 16 * b), (private uint*)&codes);
            B0 = codes.lo;
            B1 = codes.hi;
#else
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)QS, pitch, K / 2, pitch,
                                                      (int2)(rb, 16 * b), (private uint*)&B0);
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)QS, pitch, K / 2, pitch,
                                                      (int2)(rb, 16 * b + 8), (private uint*)&B1);
#endif
#else
            uint8 words;
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)QS, 4 * packed_rows, K / 4, 4 * packed_rows,
                                                      (int2)(rb, 8 * b), (private uint*)&words);
            B0 = as_int8(convert_half16(as_char16(words.lo)));
            B1 = as_int8(convert_half16(as_char16(words.hi)));
#endif
        } else
#endif
        {
            global const char* codes = QS + (long)r * K + 32 * b;
            B0 = as_int8(convert_half16(vload16(0, codes)));
            B1 = as_int8(convert_half16(vload16(1, codes)));
        }
        const long scale = (long)r * (K / 32) + b;
#if Q4_Q8_PACK_SCALE
        const ushort scale_bits = packed_rows ? intel_sub_group_block_read_us(D + (long)b * packed_rows + rb)
                                              : D[scale];
#else
        const ushort scale_bits = D[scale];
#endif
        const float d = h2f(scale_bits);
        /* Keep the converted Q8 rows resident while advancing through
           neighboring query tiles. Each tile still accumulates in K order. */
        __attribute__((opencl_unroll_hint))
        for (int tile = 0; tile < Q4_Q8_TOKENS / 32; tile++) {
            const int2 first = (int2)(32 * b, t0 + 32 * tile);
            if (Q4_Q8_TOKENS > 32 && first.y >= T) break;
#if Q4_SPLIT_BLOCK2
            ushort ah[64];
            intel_sub_group_2d_block_read_16b_32r16x2c((global void*)hi, 2 * K, T, 2 * K, first, ah);
            const private ushort* hi0 = ah;
            const private ushort* hi1 = ah + 32;
#if !Q4_Q8_HI_ONLY
            ushort al[64];
            intel_sub_group_2d_block_read_16b_32r16x2c((global void*)lo, 2 * K, T, 2 * K, first, al);
            const private ushort* lo0 = al;
            const private ushort* lo1 = al + 32;
#endif
#else
            ushort hi0[32], hi1[32];
            const int2 second = first + (int2)(16, 0);
            intel_sub_group_2d_block_read_16b_32r16x1c((global void*)hi, 2 * K, T, 2 * K, first, hi0);
            intel_sub_group_2d_block_read_16b_32r16x1c((global void*)hi, 2 * K, T, 2 * K, second, hi1);
#if !Q4_Q8_HI_ONLY
            ushort lo0[32], lo1[32];
            intel_sub_group_2d_block_read_16b_32r16x1c((global void*)lo, 2 * K, T, 2 * K, first, lo0);
            intel_sub_group_2d_block_read_16b_32r16x1c((global void*)lo, 2 * K, T, 2 * K, second, lo1);
#endif
#endif
            __attribute__((opencl_unroll_hint))
            for (int i = 0; i < 4; i++) {
                const short8 a0 = as_short8(vload8(i, hi0)), a2 = as_short8(vload8(i, hi1));
                float8 z = intel_sub_group_f16_f16_matrix_mad_k16(a0, B0, (float8)0.f);
#if !Q4_Q8_HI_ONLY
                z = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(i, lo0)), B0, z);
#endif
                z = intel_sub_group_f16_f16_matrix_mad_k16(a2, B1, z);
#if !Q4_Q8_HI_ONLY
                z = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(i, lo1)), B1, z);
#endif
                C[4 * tile + i] += d * z;
            }
        }
    }
    if (rb + l < R)
        for (int i = 0; i < Q4_Q8_TOKENS / 8; i++)
            for (int m = 0; m < 8; m++) {
                const int t = t0 + 8 * i + m;
                if (t < T) {
                    global float* out = y + (long)t * ystride + rb + l;
                    *out = acc ? *out + C[i][m] : C[i][m];
                }
            }
}
