/* Exact four-head Qwen4 index scores. Reuse a block key across adjacent prompt rows.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. */

#define SCORE_LANES 16
#define INDEX_DIM 128
#define INDEX_HEADS 4
#ifndef SCORE_ROWS
#define SCORE_ROWS 1
#endif

__attribute__((intel_reqd_sub_group_size(SCORE_LANES)))
kernel void k_qsa_score_rows(global const float* queries, global const float* keys, int tokens,
                            int ratio, global const int* params, global float* scores,
                            int stride, int first_scored_pos) {
    const int subgroups = get_local_size(0) / SCORE_LANES;
    const int first_block = get_group_id(0) * subgroups + get_sub_group_id();
    const int block_stride = get_num_groups(0) * subgroups;
    const int first_row = get_group_id(1) * SCORE_ROWS;
    const int lane = get_sub_group_local_id();
    int visible[SCORE_ROWS], max_visible = 0;
    float q[SCORE_ROWS][INDEX_HEADS][8];

#pragma unroll
    for (int row = 0; row < SCORE_ROWS; ++row) {
        const int t = first_row + row;
        const int pos = params[0] + t;
        visible[row] = (t < tokens && pos >= first_scored_pos) ? (pos + 1) / ratio : 0;
        max_visible = max(max_visible, visible[row]);
        if (visible[row] > 0) {
#pragma unroll
            for (int head = 0; head < INDEX_HEADS; ++head) {
                const long base = ((long)t * INDEX_HEADS + head) * INDEX_DIM + 8 * lane;
#pragma unroll
                for (int c = 0; c < 8; ++c) q[row][head][c] = queries[base + c];
            }
        }
    }
    const float inverse_scale = rsqrt((float)INDEX_DIM);
    for (int block = first_block; block < max_visible; block += block_stride) {
        float key[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) key[c] = keys[(long)block * INDEX_DIM + 8 * lane + c];

#pragma unroll
        for (int row = 0; row < SCORE_ROWS; ++row) {
            if (block >= visible[row]) continue;
            float score = 0.f;
#pragma unroll
            for (int head = 0; head < INDEX_HEADS; ++head) {
                float partial = 0.f;
#pragma unroll
                for (int c = 0; c < 8; ++c) partial += q[row][head][c] * key[c];
                score += fmax(sub_group_reduce_add(partial), 0.f);
            }
            if (lane == 0) scores[(long)(first_row + row) * stride + block] = score * inverse_scale;
        }
    }
}
