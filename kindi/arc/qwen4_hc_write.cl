/* Vectorized residual write for the Qwen4 prompt path.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. */

kernel void k_hc_write4(global float* S, global const float* y, global const float* wr, int H, int HC) {
    const int channel = 4 * get_global_id(0);
    const int token = get_global_id(1), stream = get_global_id(2);
    if (channel >= H) return;
    const long row = (long)token * HC + stream;
    global float* dst = S + row * H + channel;
    const float4 value = vload4(0, y + (long)token * H + channel);
    vstore4(vload4(0, dst) + value * wr[row], 0, dst);
}
