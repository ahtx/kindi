/* test_fn_q5.c - the Q5_0 (ggml type 6) block decoder in kindi/fncpu.c.
 *
 * Why this exists: the Qwen4 PLE table is the one Q5_0 tensor in the model.
 * fncpu.c had no type-6 case, so decode_block() returned 0 values and
 * block_bytes() returned 0, and fnmodel's decode_row() spun forever on the
 * first PLE lookup (the CPU Qwen4 hang). This fixture builds a block with
 * known values and checks every decoded weight, so a re-broken case is a
 * failed assertion rather than a hang.
 *
 * Build/run (the engine's own flags plus the pool object fncpu.c references):
 *   gcc -O2 -march=native -pthread -I kindi -c kindi/moe_cpu.c -o moe_cpu.o
 *   gcc -O2 -march=native -pthread -I kindi tools/test_fn_q5.c moe_cpu.o -lm \
 *       -o test_fn_q5.exe
 *   ./test_fn_q5.exe   # prints "ok"
 */
#include <stdio.h>
#include <string.h>
#include <math.h>

#include "../kindi/fncpu.c"

int main(void) {
    /* 22 B per 32 values: fp16 d, 4 qh bytes, 16 nibble bytes. */
    unsigned char b[22];
    memset(b, 0, sizeof b);
    b[0] = 0x00;                 /* fp16 0.5, little-endian */
    b[1] = 0x38;
    unsigned qh = 0;
    for (int j = 0; j < 32; j += 2) qh |= 1u << j;   /* every even value: bit 4 */
    memcpy(b + 2, &qh, 4);
    for (int j = 0; j < 16; j++) b[6 + j] = 0x53;     /* low 3, high 5 */

    if (block_bytes(T_Q5_0) != 22) {
        printf("block_bytes(6) = %d, want 22\n", block_bytes(T_Q5_0));
        return 1;
    }
    blk_t B;
    const int n = decode_block(T_Q5_0, b, &B);
    if (n != 32) {
        printf("decode_block(6) returned %d values, want 32\n", n);
        return 2;
    }
    if (fabsf(B.h[0] - 0.5f) > 1e-6f) {
        printf("d = %g, want 0.5\n", (double)B.h[0]);
        return 3;
    }
    /* code = nib | 5th-bit<<4, value = (code - 16) * d.
       elements 0..15: even -> 19 -> 3 -> 1.5, odd -> 3 -> -13 -> -6.5
       elements 16..31: even -> 21 -> 5 -> 2.5, odd -> 5 -> -11 -> -5.5 */
    for (int j = 0; j < 32; j++) {
        const int want_code = (j & 1) ? (j < 16 ? -13 : -11) : (j < 16 ? 3 : 5);
        if (B.c[j] != want_code) {
            printf("c[%d] = %d, want %d\n", j, (int)B.c[j], want_code);
            return 4;
        }
        const float want = 0.5f * (float)want_code;
        const float got = B.h[0] * (float)B.c[j];
        if (fabsf(got - want) > 1e-6f) {
            printf("w[%d] = %g, want %g\n", j, (double)got, (double)want);
            return 5;
        }
    }
    printf("ok\n");
    return 0;
}
