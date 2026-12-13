/* Packed NVFP4 decode products for Inkling on Intel Xe2.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. */
#include "inkling.cl"

inline uint ink_fp4_unpack(uint code) {
#if IK_NV_PACKED_FP4
    // One E2M1 value per byte. Evaluate the magnitude bits together across all four bytes.
    const uint lanes = 0x01010101u;
    const uint m = code & lanes, e0 = (code >> 1) & lanes, e1 = (code >> 2) & lanes;
    const uint magnitude = (m & ~e1) | (((e0 & ~e1) | (m & e1 & ~e0)) << 1) |
                           ((e1 & (~e0 | m)) << 2) | ((e1 & e0) << 3);
    const uint sign = (code >> 3) & (m | e0 | e1);
    // Mask negative zero so adding one never carries into the next byte.
    return (magnitude ^ (sign * 255u)) + sign;
#else
    const uint4 n = convert_uint4(as_uchar4(code));
    const uint4 magnitude = ((uint4)0xc8643210u >> (4u * (n & 7u))) & 15u;
    const uint4 sign = n >> 3;
    return as_uint(convert_uchar4((magnitude ^ (0u - sign)) + sign));
#endif
}

inline int ink_fp4_dot(uint codes, uint first, uint second) {
    const uint nibbles = 0x0f0f0f0fu;
    return dot_4x8packed_ss_int(ink_fp4_unpack(codes & nibbles), first) +
           dot_4x8packed_ss_int(ink_fp4_unpack((codes >> 4) & nibbles), second);
}

inline float ink_fp4_scaled(uint4 q, uint8 x, uchar2 scales, float scale) {
    const int i0 = ink_fp4_dot(q.s0, x.s0, x.s2) + ink_fp4_dot(q.s1, x.s1, x.s3);
    const int i1 = ink_fp4_dot(q.s2, x.s4, x.s6) + ink_fp4_dot(q.s3, x.s5, x.s7);
    return ((float)i0 * ue4m3(scales.x) + (float)i1 * ue4m3(scales.y)) * scale;
}

REQ kernel void ik_nv_pairs_dot(global const uchar* SC0, global const uchar* QB0, int R, int K, global const int* ids,
                                int XR, global const float* ESC, global const char* XQ0, global const float* XS0,
                                global float* Y0, int ystride) {
    const int pr = get_group_id(1), ex = ids[pr], xr = pr / XR;
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (row >= R) return;
    const int l = get_sub_group_local_id(), hb = l & 1, nb = K >> 6;
    const long rb = (long)ex * R + row;
    global const uchar* sc = SC0 + rb * nb * 4 + 2 * hb;
    global const uchar* qb = QB0 + rb * nb * 32 + 16 * hb;
    global const char* xq = XQ0 + (long)xr * K;
    global const float* xs = XS0 + (long)xr * (K >> 5);
    float a = 0.f;
    for (int j = l >> 1; j < nb; j += 8) {
        const uint4 q = vload4(0, (global const uint*)(qb + 32 * j));
        const int k0 = 64 * j + 32 * hb;
        const uint8 x = vload8(0, (global const uint*)(xq + k0));
        const uchar2 scales = vload2(0, sc + 4 * j);
        a += ink_fp4_scaled(q, x, scales, xs[k0 >> 5]);
    }
    a = sub_group_reduce_add(a);
    if (l == 0) Y0[(long)pr * ystride + row] = a * (ESC ? ESC[ex] : 1.f);
}

/* Gate and up use the same quantized activation. Retain both row sums in
   the subgroup through SiTU, then write only the rows to be quantized. */
REQ kernel void ik_nv_gate_up_dot(global const uchar* SC0, global const uchar* QB0, int F, int K,
                                  global const int* ids, int XR, global const float* ESC,
                                  global const char* XQ0, global const float* XS0, global float* H) {
    const int pr = get_group_id(1), ex = ids[pr], xr = pr / XR;
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (row >= F) return;
    const int l = get_sub_group_local_id(), hb = l & 1, nb = K >> 6;
    const long rb = (long)ex * 2 * F + row, up = (long)F * nb;
    global const uchar* sc = SC0 + rb * nb * 4 + 2 * hb;
    global const uchar* qb = QB0 + rb * nb * 32 + 16 * hb;
    global const char* xq = XQ0 + (long)xr * K;
    global const float* xs = XS0 + (long)xr * (K >> 5);
    float gate = 0.f, val = 0.f;
    for (int j = l >> 1; j < nb; j += 8) {
        const int k0 = 64 * j + 32 * hb;
        const uint8 x = vload8(0, (global const uint*)(xq + k0));
        const float scale = xs[k0 >> 5];
        const uint4 qg = vload4(0, (global const uint*)(qb + 32 * j));
        const uint4 qu = vload4(0, (global const uint*)(qb + 32 * (up + j)));
        gate += ink_fp4_scaled(qg, x, vload2(0, sc + 4 * j), scale);
        val += ink_fp4_scaled(qu, x, vload2(0, sc + 4 * (up + j)), scale);
    }
    const float g = sub_group_reduce_add(gate), u = sub_group_reduce_add(val);
    if (l == 0) {
        const float factor = ESC ? ESC[ex] : 1.f;
        H[(long)pr * F + row] = ik_situ_value(g * factor, u * factor);
    }
}

REQ kernel void ik_nv_pairs_expanded(global const uchar* SC, global const char* W, int R, int K, global const int* ids,
                                     global const float* ESC, global const char* XQ, global const float* XS,
                                     global float* Y, int ystride) {
    const int pr = get_group_id(1), ex = ids[pr];
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (row >= R) return;
    const int l = get_sub_group_local_id(), hb = l & 1, nb = K >> 6;
    const long rb = (long)ex * R + row;
    global const uchar* sc = SC + rb * nb * 4 + 2 * hb;
    global const char* w = W + rb * K;
    global const char* xq = XQ + (long)pr * K;
    global const float* xs = XS + (long)pr * (K >> 5);
    float a = 0.f;
    for (int j = l >> 1; j < nb; j += 8) {
        const int k0 = 64 * j + 32 * hb;
        const uint8 weights = vload8(0, (global const uint*)(w + k0));
        const uint8 x = vload8(0, (global const uint*)(xq + k0));
        const uchar2 scales = vload2(0, sc + 4 * j);
        const int i0 = dot_4x8packed_ss_int(weights.s0, x.s0) + dot_4x8packed_ss_int(weights.s1, x.s1) +
                       dot_4x8packed_ss_int(weights.s2, x.s2) + dot_4x8packed_ss_int(weights.s3, x.s3);
        const int i1 = dot_4x8packed_ss_int(weights.s4, x.s4) + dot_4x8packed_ss_int(weights.s5, x.s5) +
                       dot_4x8packed_ss_int(weights.s6, x.s6) + dot_4x8packed_ss_int(weights.s7, x.s7);
        a += ((float)i0 * ue4m3(scales.x) + (float)i1 * ue4m3(scales.y)) * xs[k0 >> 5];
    }
    a = sub_group_reduce_add(a);
    if (l == 0) Y[(long)pr * ystride + row] = a * (ESC ? ESC[ex] : 1.f);
}
