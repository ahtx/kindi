/* ik_deq_test.c - decode rows of one GGML type with kindi/inkling2_deq.h and write them as fp32.
 *
 * usage: ik_deq_test <type> <cols> <in.bin> <out.bin>
 *   in.bin  : whole rows of raw tensor bytes (row = ikdeq_row_bytes(type, cols))
 *   out.bin : the same number of fp32 values, row by row
 * Used by hip_moe/test_ik_formats.py to compare the engine's decoder against gguf.quants.dequantize.
 */
#include <stdio.h>
#include <stdlib.h>

#include "../kindi/inkling2_deq.h"

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s type cols in out\n", argv[0]); return 2; }
    const int ty = atoi(argv[1]), cols = atoi(argv[2]);
    const size_t rb = ikdeq_row_bytes(ty, cols);
    if (!rb) { fprintf(stderr, "unknown type %d / cols %d\n", ty, cols); return 2; }
    FILE* f = fopen(argv[3], "rb");
    if (!f) { fprintf(stderr, "open %s failed\n", argv[3]); return 2; }
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz % (long)rb) { fprintf(stderr, "size %ld is not a whole number of %zu-byte rows\n", sz, rb); return 2; }
    const int nrows = (int)(sz / (long)rb);
    unsigned char* buf = (unsigned char*)malloc((size_t)sz);
    float* y = (float*)malloc((size_t)nrows * (size_t)cols * sizeof(float));
    if (!buf || !y || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "read failed\n"); return 2; }
    fclose(f);
    for (int r = 0; r < nrows; r++) ikdeq_row(ty, buf + (size_t)r * rb, y + (size_t)r * cols, cols);
    FILE* g = fopen(argv[4], "wb");
    if (!g || fwrite(y, sizeof(float), (size_t)nrows * (size_t)cols, g) != (size_t)nrows * (size_t)cols) {
        fprintf(stderr, "write failed\n"); return 2;
    }
    fclose(g);
    printf("ty %d cols %d rows %d ok\n", ty, cols, nrows);
    free(buf); free(y);
    return 0;
}
