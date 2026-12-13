/* Vector NVFP4 weight expansion for the Inkling prompt products.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. */
#include "inkling.cl"

#ifndef IK_NV_PROMPT_ROWS
#define IK_NV_PROMPT_ROWS 128
#endif

REQ __attribute__((reqd_work_group_size(IK_NV_PROMPT_ROWS, 1, 1)))
kernel void ik_gemmg_nv_vector(global const uchar* SC0, global const uchar* QB0, int R, int K, global const int* tiles,
                            global const int* plist, global const ushort* xg, global float* Y, int ystride,
                            global const float* ESC) {
    MG_HEAD
    const int nb64 = K >> 6;
    global const uchar* sc = SC0 + ((long)ex * R + rr) * nb64 * 4;
    global const uchar* qb = QB0 + ((long)ex * R + rr) * nb64 * 32;
    for (int b = 0; b < nb64; b++) {
        for (int s = 0; s < 4; s++) {
            const float scale = ue4m3(sc[4 * b + s]);
            const uchar8 packed = vload8(0, qb + 32 * b + 8 * s);
            const uint16 nibble = convert_uint16((uchar16)(packed & (uchar8)15, packed >> 4));
            const uint16 magnitude = ((uint16)0xc8643210u >> (4u * (nibble & 7u))) & 15u;
            const uint16 sign = nibble >> 3;
            const int16 code = as_int16((magnitude ^ (0u - sign)) + sign);
            // An E4M3 scale times an FP4 integer code has at most six
            // significant bits, so BF16 already represents the product exactly.
            const uint16 bits = as_uint16(convert_float16(code) * scale);
            const int8 B = as_int8(convert_ushort16(bits >> 16));
            MG_STEP(B, 64 * b + 16 * s)
        }
    }
    IG_STORE(ESC ? ESC[ex] : 1.f)
}
