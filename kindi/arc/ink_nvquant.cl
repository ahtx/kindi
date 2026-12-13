/* Fused packed NVFP4 gate/up and activation quantization for Kindi Inkling on Xe2.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md. */
#include "ink_nvdecode.cl"

/* One 256-thread group produces a complete 32-value activation block. Each 16-lane subgroup
   keeps two adjacent output rows and shares their quantized input loads. */
REQ kernel void ik_nv_gate_up_quant(global const uchar* SC, global const uchar* QB, int F, int K,
                                    global const int* ids, int XR, global const float* ESC,
                                    global const char* XQ, global const float* XS,
                                    global char* HQ, global float* HS) {
    local float h[32];
    const int pair = get_group_id(1), expert = ids[pair], token = pair / XR;
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), half_block = lane & 1, nb = K >> 6;
    const int block = get_group_id(0), row = 32 * block + 2 * sg;
    const long base = ((long)expert * 2 * F + row) * nb;
    const long up = (long)F * nb;
    global const char* xq = XQ + (long)token * K;
    global const float* xs = XS + (long)token * (K >> 5);
    float2 gate = (float2)0.f, value = (float2)0.f;
    for (int j = lane >> 1; j < nb; j += 8) {
        const int k0 = 64 * j + 32 * half_block;
        const uint8 x = vload8(0, (global const uint*)(xq + k0));
        const float scale = xs[k0 >> 5];
        const long g = base + j, u = g + up;
        const uint4 g0 = vload4(0, (global const uint*)(QB + 32 * g + 16 * half_block));
        const uint4 u0 = vload4(0, (global const uint*)(QB + 32 * u + 16 * half_block));
        const uint4 g1 = vload4(0, (global const uint*)(QB + 32 * (g + nb) + 16 * half_block));
        const uint4 u1 = vload4(0, (global const uint*)(QB + 32 * (u + nb) + 16 * half_block));
        gate.x += ink_fp4_scaled(g0, x, vload2(0, SC + 4 * g + 2 * half_block), scale);
        value.x += ink_fp4_scaled(u0, x, vload2(0, SC + 4 * u + 2 * half_block), scale);
        gate.y += ink_fp4_scaled(g1, x, vload2(0, SC + 4 * (g + nb) + 2 * half_block), scale);
        value.y += ink_fp4_scaled(u1, x, vload2(0, SC + 4 * (u + nb) + 2 * half_block), scale);
    }
    const float gx = sub_group_reduce_add(gate.x), ux = sub_group_reduce_add(value.x);
    const float gy = sub_group_reduce_add(gate.y), uy = sub_group_reduce_add(value.y);
    if (lane == 0) {
        const float factor = ESC ? ESC[expert] : 1.f;
        h[2 * sg] = ik_situ_value(gx * factor, ux * factor);
        h[2 * sg + 1] = ik_situ_value(gy * factor, uy * factor);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0) {
        const float2 v = vload2(lane, h);
        const float am = sub_group_reduce_max(fmax(fabs(v.x), fabs(v.y)));
        const float sc = am / 127.f, inv = sc != 0.f ? 1.f / sc : 0.f;
        const long out = (long)pair * F + 32 * block;
        if (!lane) HS[out / 32] = rnd_f16(sc);
        HQ[out + 2 * lane] = (char)rint(v.x * inv);
        HQ[out + 2 * lane + 1] = (char)rint(v.y * inv);
    }
}
