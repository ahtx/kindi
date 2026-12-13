/* Inkling's top-two logit reduction over several Xe2 workgroups.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. */

inline uint4 ik_reduce_top_two(float first, float second, int token) {
    const float best = work_group_reduce_max(first);
    const int winner = work_group_reduce_min(first == best ? token : 0x7fffffff);
    const float next = work_group_reduce_max(token == winner ? second : first);
    return (uint4)(as_uint(best), as_uint(next), (uint)winner, 0u);
}

kernel void ik_head_tiles(global const float* logits, int vocab, int stride, int tile_size,
                          global uint4* partial) {
    const int tile = get_group_id(0), row = get_group_id(1);
    const int end = min(vocab, (tile + 1) * tile_size);
    float first = -INFINITY, second = -INFINITY;
    int token = 0x7fffffff;
    for (int i = tile * tile_size + get_local_id(0); i < end; i += get_local_size(0)) {
        const float value = 30.f * tanh(logits[(long)row * stride + i] / 30.f);
        if (value > first) {
            second = first;
            first = value;
            token = i;
        } else if (value > second) {
            second = value;
        }
    }
    const uint4 best = ik_reduce_top_two(first, second, token);
    if (get_local_id(0) == 0)
        partial[(long)row * get_num_groups(0) + tile] = best;
}

kernel void ik_head_finish(global const uint4* partial, int tiles, global int* top, global float* gap) {
    const int row = get_group_id(0);
    float first = -INFINITY, second = -INFINITY;
    int token = 0x7fffffff;
    for (int i = get_local_id(0); i < tiles; i += get_local_size(0)) {
        const uint4 candidate = partial[(long)row * tiles + i];
        const float value = as_float(candidate.x);
        const int index = (int)candidate.z;
        if (value > first || (value == first && index < token)) {
            second = fmax(first, as_float(candidate.y));
            first = value;
            token = index;
        } else {
            second = fmax(second, value);
        }
    }
    const uint4 best = ik_reduce_top_two(first, second, token);
    if (get_local_id(0) == 0) {
        top[row] = (int)best.z;
        gap[row] = as_float(best.x) - as_float(best.y);
    }
}
