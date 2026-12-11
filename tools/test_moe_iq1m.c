/* test_moe_iq1m.c - one real IQ1_M expert through moe_cpu.c's pool.
 *
 * usage: test_moe_iq1m gate.bin up.bin down.bin x.bin out.bin
 *   gate.bin   [F][K/256*56]  (expert 0, one row after another)
 *   up.bin     [F][K/256*56]
 *   down.bin   [K][F/256*56]
 *   x.bin      K f32
 *   out.bin    K f32, moe_forward's output
 *
 * The Python driver compares out.bin with the dequantized expert's
 * gate/up/down reference. The point is the block addressing and the dot, not
 * the tokenizer or the rest of the model.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../kindi/moe_cpu.c"

static unsigned char *slurp(const char *path, size_t want) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (want && (size_t)n != want) {
        fprintf(stderr, "%s: %ld bytes, want %zu\n", path, n, want);
        exit(2);
    }
    unsigned char *p = (unsigned char *)malloc((size_t)n);
    if (!p || fread(p, 1, (size_t)n, f) != (size_t)n) { perror(path); exit(2); }
    fclose(f);
    return p;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s gate.bin up.bin down.bin x.bin out.bin\n", argv[0]);
        return 2;
    }
    const int K = 5120, F = 2304;
    const size_t gb = (size_t)F * (K / 256) * 56;
    const size_t db = (size_t)K * (F / 256) * 56;
    unsigned char *gate = slurp(argv[1], gb);
    unsigned char *up = slurp(argv[2], gb);
    unsigned char *down = slurp(argv[3], db);
    float *x = (float *)slurp(argv[4], (size_t)K * sizeof(float));
    int cpus[1] = {0};
    if (moe_pool_init(cpus, 1, 0, 1.0f)) { fprintf(stderr, "pool init failed\n"); return 2; }
    moe_layer *L = moe_layer_direct(K, F, 1, 10.0f, gate, up, down);
    if (!L) { fprintf(stderr, "layer alloc failed\n"); return 2; }
    moe_layer_set_quant(L, 29);
    const int id = 0;
    const float wt = 1.0f;
    float *out = (float *)calloc((size_t)K, sizeof(float));
    const int rc = moe_forward(L, 1, x, 1, &id, &wt, out, 1);
    fprintf(stderr, "moe_forward rc=%d\n", rc);
    FILE *f = fopen(argv[5], "wb");
    if (!f || fwrite(out, sizeof(float), (size_t)K, f) != (size_t)K) { perror(argv[5]); return 2; }
    fclose(f);
    printf("ok first %.6g %.6g %.6g\n", out[0], out[1], out[2]);
    moe_pool_stop();
    return rc == 0 ? 0 : 1;
}
