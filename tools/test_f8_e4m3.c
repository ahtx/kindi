/* test_f8_e4m3.c - the GGML F8_E4M3 (type 43) decoder on known bytes.
 *
 * Run: gcc -O2 -std=c99 tools/test_f8_e4m3.c -o build/test_f8_e4m3 -lm
 *      ./build/test_f8_e4m3
 */
#include <math.h>
#include <stdio.h>

#include "../kindi/f8_e4m3.h"

static int check(uint8_t b, float want, const char *what) {
    const float got = f8_e4m3_to_f32(b);
    if (isnan(want) ? !isnan(got) : fabsf(got - want) > 0.0f) {
        printf("FAIL %s 0x%02x got %.9g want %.9g\n", what, b, got, want);
        return 1;
    }
    return 0;
}

int main(void) {
    int bad = 0;
    bad += check(0x00, 0.0f, "zero");
    bad += check(0x38, 1.0f, "one");
    bad += check(0x3C, 1.5f, "one and a half");
    bad += check(0xB8, -1.0f, "minus one");
    bad += check(0x7E, 448.0f, "max");
    bad += check(0x01, ldexpf(1.0f, -9), "min subnormal");
    bad += check(0x08, ldexpf(1.0f, -6), "normal min");
    bad += check(0x7F, NAN, "nan");
    if (bad) return 1;
    printf("ok\n");
    return 0;
}
