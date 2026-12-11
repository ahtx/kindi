/* f8_e4m3.h - GGML F8_E4M3 (type 43) to f32.
 *
 * One byte per value: sign bit, 4 exponent bits (bias 7), 3 mantissa bits.
 * There is no infinity; exponent 15 with mantissa 7 is NaN. Subnormals are
 * mantissa * 2^-9. The V4.1-Flash schema names one tensor of this type, and
 * dsv41_cpu.c used to refuse it; this header is the single decoder used by
 * the loader and by tools/test_f8_e4m3.c.
 *
 *   python: f8_e4m3_to_f32(0x38) == 1.0, (0x3C) == 1.5, (0x7E) == 448.0,
 *           (0x01) == 2^-9, (0x7F) is NaN.
 */
#ifndef KRK_F8_E4M3_H
#define KRK_F8_E4M3_H

#include <math.h>
#include <stdint.h>

static inline float f8_e4m3_to_f32(uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 0x7;
    if (e == 0xF && m == 0x7) return NAN;
    if (e == 0) {
        const float v = ldexpf((float)m, -9);
        return sign ? -v : v;
    }
    const float v = ldexpf(1.0f + (float)m / 8.0f, e - 7);
    return sign ? -v : v;
}

#endif
