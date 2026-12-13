/* Shape-specific products for Qwen4's FP16-packed Q8_0 weights.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. */
#include "qwen4p.cl"

inline __attribute__((always_inline)) void q8_tile(
        global const ushort* hi, global const ushort* lo, int K, int T, int b, int t,
        int8 w0, int8 w1, float scale, private float8* sums) {
    if (t >= T) return;
    const int2 coord = (int2)(32 * b, t);
    ushort ah[64], al[64];
    intel_sub_group_2d_block_read_16b_32r16x2c((global void*)hi, 2 * K, T, 2 * K, coord, ah);
    intel_sub_group_2d_block_read_16b_32r16x2c((global void*)lo, 2 * K, T, 2 * K, coord, al);
    __attribute__((opencl_unroll_hint))
    for (int i = 0; i < 4; i++) {
        float8 z = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(i, ah)), w0, (float8)0.f);
        z = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(i, al)), w0, z);
        z = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(i, ah + 32)), w1, z);
        z = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(i, al + 32)), w1, z);
        sums[i] += scale * z;
    }
}

inline __attribute__((always_inline)) void q8_store(
        global float* y, int t0, int T, int row, int stride, int acc, float8 values) {
    __attribute__((opencl_unroll_hint))
    for (int i = 0; i < 8; i++) {
        const int t = t0 + i;
        if (t < T) {
            global float* out = y + (long)t * stride + row;
            *out = acc ? *out + values[i] : values[i];
        }
    }
}

REQ __attribute__((reqd_work_group_size(Q8_TILE_ROWS, 1, 1)))
kernel void gemmp_q80_split(global const char* QS, global const ushort* D, int R, int K,
                            global const ushort* hi, global const ushort* lo, int T,
                            global float* y, int ystride, int acc, int packed_rows) {
    const int rb = get_group_id(1) * Q8_TILE_ROWS + get_sub_group_id() * 16;
    const int row = rb + get_sub_group_local_id();
    const int t0 = get_group_id(0) * Q8_TILE_TOKENS;
    const int pitch = 4 * packed_rows;
    float8 sums[Q8_TILE_TOKENS / 8];
    __attribute__((opencl_unroll_hint))
    for (int i = 0; i < Q8_TILE_TOKENS / 8; i++) sums[i] = (float8)0.f;
    for (int b = 0; b < K / 32; b++) {
        int8 w0, w1;
        intel_sub_group_2d_block_read_32b_8r16x1c((global void*)QS, pitch, K / 2, pitch,
                                                  (int2)(rb, 16 * b), (private uint*)&w0);
        intel_sub_group_2d_block_read_32b_8r16x1c((global void*)QS, pitch, K / 2, pitch,
                                                  (int2)(rb, 16 * b + 8), (private uint*)&w1);
        const float scale = h2f(D[(long)min(row, R - 1) * (K / 32) + b]);
        /* Explicit offsets let the compiler allocate each accumulator in registers. */
        q8_tile(hi, lo, K, T, b, t0, w0, w1, scale, sums);
        q8_tile(hi, lo, K, T, b, t0 + 32, w0, w1, scale, sums + 4);
#if Q8_TILE_TOKENS == 128
        q8_tile(hi, lo, K, T, b, t0 + 64, w0, w1, scale, sums + 8);
        q8_tile(hi, lo, K, T, b, t0 + 96, w0, w1, scale, sums + 12);
#endif
    }
    if (row < R) {
        __attribute__((opencl_unroll_hint))
        for (int i = 0; i < Q8_TILE_TOKENS / 8; i++)
            q8_store(y, t0 + 8 * i, T, row, ystride, acc, sums[i]);
    }
}
