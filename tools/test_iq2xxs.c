/* test_iq2xxs.c - the IQ2_XXS block decoder against a real block and gguf. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../kindi/iq2xxs.h"

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s block.bin ref.bin\n", argv[0]); return 2; }
    unsigned char blk[KRK_IQ2XXS_BLOCK];
    float ref[256], got[256];
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(blk, 1, sizeof blk, f) != sizeof blk) { perror(argv[1]); return 2; }
    fclose(f);
    f = fopen(argv[2], "rb");
    if (!f || fread(ref, sizeof(float), 256, f) != 256) { perror(argv[2]); return 2; }
    fclose(f);
    iq2xxs_block_to_f32(blk, got);
    int bad = 0;
    float maxd = 0.0f;
    for (int i = 0; i < 256; i++) {
        const float d = fabsf(got[i] - ref[i]);
        if (d > maxd) maxd = d;
        if (memcmp(&got[i], &ref[i], sizeof(float)) != 0) bad++;
    }
    printf("iq2xxs block: %d/256 differ, max|d| %.9g\n", bad, maxd);
    if (bad) return 1;
    printf("ok\n");
    return 0;
}
