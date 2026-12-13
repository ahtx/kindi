/* common.glsl - helpers shared by the Kindi Vulkan shaders. Copyright (c) 2026 Amir Husain.
   SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md. */
float silu(float x) { return x / (1.0 + exp(-x)); }
float ksig(float x) { return 1.0 / (1.0 + exp(-x)); }
const float NEG = -1.0e30;

/* trit n (0 .. 4) of a PTQ1_0 byte b: ((b * 3^n) & 255) * 3 >> 8 */
uint trit(uint b, uint n) {
    const uint pw = n == 0u ? 1u : n == 1u ? 3u : n == 2u ? 9u : n == 3u ? 27u : 81u;
    return (((b * pw) & 255u) * 3u) >> 8;
}

/* f rounded to the nearest fp16 value (ties to even) with integer bit ops, for the non-negative activation scales
   (the hardware pack instructions do not all round the same way); fp16 subnormals down to 2^-24 */
float f2h2f(float f) {
    const uint u = floatBitsToUint(f);
    const int e = int((u >> 23) & 255u) - 127;
    if (e >= 16) return f;
    if (e < -25) return 0.0;
    if (e == -25) return (u & 0x7FFFFFu) != 0u ? uintBitsToFloat(0x33800000u) : 0.0;
    const uint sh = uint(e >= -14 ? 13 : -1 - e);
    const uint mask = (1u << sh) - 1u, half_ = 1u << (sh - 1u), low = u & mask;
    uint m = u & ~mask;
    if (low > half_ || (low == half_ && ((m >> sh) & 1u) != 0u)) m += 1u << sh;
    return uintBitsToFloat(m);
}
