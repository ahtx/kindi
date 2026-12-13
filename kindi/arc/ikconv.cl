/* Parallel prompt convolution for Kindi's Arc Inkling engine.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md. */

#define CONV_ROWS 32
#define HEAD_WIDTH 128

/* Capture every tile's three preceding input rows before any tile changes them. */
kernel void ik_conv_seed(global const float* x, int C, global const float* hist, global float* seeds) {
    const int c = get_global_id(0), tile = get_group_id(1);
    if (c >= C) return;
    const long dst = (long)tile * 3 * C + c;
    if (tile == 0) {
        seeds[dst] = hist[c];
        seeds[dst + C] = hist[C + c];
        seeds[dst + 2 * C] = hist[2 * C + c];
    } else {
        const long src = (long)(tile * CONV_ROWS - 3) * C + c;
        seeds[dst] = x[src];
        seeds[dst + C] = x[src + C];
        seeds[dst + 2 * C] = x[src + 2 * C];
    }
}

kernel void ik_conv_tile(global float* x, int C, int T, global const float* W, global float* hist,
                         global const float* dyn, global const float* seeds) {
    const int c = get_global_id(0), tile = get_group_id(1);
    if (c >= C) return;
    const int first = tile * CONV_ROWS, end = min(first + CONV_ROWS, T);
    const long src = (long)tile * 3 * C + c;
    float x0 = seeds[src], x1 = seeds[src + C], x2 = seeds[src + 2 * C];
    const float4 w = vload4(c, W);
    const float sc = dyn ? (1.f / 3.f) : (1.f / sqrt(5.f));
    const int nh = C / HEAD_WIDTH, h = c / HEAD_WIDTH;
    for (int t = first; t < end; t++) {
        const long i = (long)t * C + c;
        const float x3 = x[i];
        float o = x0 * w.x + x1 * w.y + x2 * w.z + x3 * w.w;
        if (dyn) {
            const float4 dt = vload4(t * nh + h, dyn);
            o += x3 * dt.x + x2 * dt.y + x1 * dt.z + x0 * dt.w;
        }
        x[i] = (x3 + o) * sc;
        x0 = x1; x1 = x2; x2 = x3;
    }
    if (end == T) {
        hist[c] = x0;
        hist[C + c] = x1;
        hist[2 * C + c] = x2;
    }
}
