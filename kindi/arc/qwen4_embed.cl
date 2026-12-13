/* Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. */
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

constant char q4_embedding_levels[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

/* Integer levels times a binary16 scale, as in the CPU embedding decoder. */
kernel void k_q4_embedding(global const uchar* raw, int n, int iq4, global float* out) {
    const size_t i = get_global_id(0);
    if (i >= (size_t)n) return;
    const int lane = i & 31;
    global const uchar* b = raw + (i >> 5) * (iq4 ? 18 : 34);
    const ushort bits = (ushort)(b[0] | (b[1] << 8));
    const float scale = vload_half(0, (const half*)&bits);
    int value;
    if (iq4) {
        const uchar code = b[2 + (lane & 15)];
        value = q4_embedding_levels[lane < 16 ? code & 15 : code >> 4];
    } else {
        value = as_char(b[2 + lane]);
    }
    out[i] = scale * (float)value;
}
