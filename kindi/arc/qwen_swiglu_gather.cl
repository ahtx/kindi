/* Qwen expert activation gathering for Kindi on Intel Arc.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md. */
#include "qwen35.cl"

/* Write the original BF16 activation directly in the order of the routed expert pairs. */
kernel void k_swiglu_gather_b(global const float* gu, int F, global const int* pairs, global ushort* dst) {
    const int sorted = get_group_id(0);
    global const float* row = gu + (long)pairs[sorted] * 2 * F;
    global ushort* out = dst + (long)sorted * F;
    for (int i = get_local_id(0); i < F / 4; i += get_local_size(0)) {
        const float4 g = vload4(i, row), u = vload4(i, row + F);
        ushort4 v;
        __attribute__((opencl_unroll_hint))
        for (int j = 0; j < 4; j++) v[j] = intel_convert_bfloat16_as_ushort(silu(g[j]) * u[j]);
        vstore4(v, i, out);
    }
}
