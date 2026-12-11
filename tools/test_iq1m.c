/* test_iq1m.c - the IQ1_M block decoder against a real block and gguf's
 * dequantize_row_iq1_m.
 *
 * usage: test_iq1m <block.bin> <ref.bin>
 *   block.bin  56 raw bytes from a real IQ1_M tensor
 *   ref.bin    256 f32 values from gguf.quants.dequantize
 * Exits 0 only when every value has the same f32 bits.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../kindi/iq1m.h"

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s block.bin ref.bin\n", argv[0]); return 2; }
    unsigned char blk[KRK_IQ1M_BLOCK];
    float ref[256], got[256];
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(blk, 1, sizeof blk, f) != sizeof blk) { perror(argv[1]); return 2; }
    fclose(f);
    f = fopen(argv[2], "rb");
    if (!f || fread(ref, sizeof(float), 256, f) != 256) { perror(argv[2]); return 2; }
    fclose(f);
    iq1m_block_to_f32(blk, got);
    int bad = 0;
    float maxd = 0.0f;
    for (int i = 0; i < 256; i++) {
        const float d = fabsf(got[i] - ref[i]);
        if (d > maxd) maxd = d;
        if (memcmp(&got[i], &ref[i], sizeof(float)) != 0) bad++;
    }
    printf("iq1m block: %d/256 differ, max|d| %.9g\n", bad, maxd);
    if (bad) {
        for (int i = 0; i < 256 && i < 16; i++)
            printf("  i%d got %.9g ref %.9g\n", i, got[i], ref[i]);
        return 1;
    }
    printf("ok\n");
    return 0;
}
