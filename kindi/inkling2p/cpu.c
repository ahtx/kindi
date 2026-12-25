// Inkling-2 host-tier NVFP4 experts on the CPU (AVX2 + FMA, OpenMP over rows).
//
// Reads the engine's host arena in place: Engine._repack_host stores each expert row as
// 9 planes of nblk 4-byte words — plane 0 = the four UE4M3 sub-block scales of every
// 64-weight block, planes 1..8 = the block's 32 payload bytes, 4 per plane. Payload byte
// j of a block belongs to sub-block s = j >> 3 (r = j & 7): low nibble -> column s*16+r,
// high nibble -> s*16+r+8. E2M1 codes are doubled and scales halved (ggml's convention),
// accumulation is fp32, the SwiGLU activation is rounded to fp16 as the GPU does.
//
// cpu_visit() is the body of a CUDA host-function node: the GPU's cpu_assign kernel has
// written the visit's CPU picks (keys, router weights) and its fp16 input into a mapped
// VisitBuffer; cpu_visit writes sum_i w_i * expert_i(x) into the buffer's y.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define MAXP 16

static float UE[256];
static int ue_ready;

static void ue_init(void) {
    for (int x = 0; x < 256; ++x) {
        int e = (x >> 3) & 0xF, m = x & 7;
        float r = 0.f;
        if (x != 0 && x != 0x7F) r = (e == 0) ? ldexpf((float)m, -9) : ldexpf(1.f + m / 8.f, e - 7);
        UE[x] = r * 0.5f;
    }
    ue_ready = 1;
}

static void gemv_planes(const uint8_t* W, int rows, int cols, float alpha, const float* x, float* y) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const int nb = cols / 64;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const uint32_t* row = (const uint32_t*)(W + (long long)r * nb * 36);
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        for (int k = 0; k < nb; ++k) {
            const float* xb = x + k * 64;
            const uint32_t sc = row[k];
            for (int s = 0; s < 4; ++s) {
                uint64_t q64 = (uint64_t)row[(1 + 2 * s) * nb + k] | ((uint64_t)row[(2 + 2 * s) * nb + k] << 32);
                __m128i q = _mm_cvtsi64_si128((long long)q64);
                __m128i lo = _mm_and_si128(q, m4);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m4);
                __m128i v = _mm_shuffle_epi8(lut, _mm_unpacklo_epi64(lo, hi));
                __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
                __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
                __m256 p = _mm256_mul_ps(f0, _mm256_loadu_ps(xb + s * 16));
                p = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + s * 16 + 8), p);
                __m256 d = _mm256_set1_ps(UE[(sc >> (8 * s)) & 255]);
                if (s & 1) acc1 = _mm256_fmadd_ps(p, d, acc1);
                else acc0 = _mm256_fmadd_ps(p, d, acc0);
            }
        }
        __m256 a = _mm256_add_ps(acc0, acc1);
        __m128 h = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        h = _mm_hadd_ps(h, h);
        h = _mm_hadd_ps(h, h);
        y[r] = _mm_cvtss_f32(h) * alpha;
    }
}

// y += w * dn(swiglu(gu(x))); scratch holds 3*ff + n_embd floats.
void expert_nvfp4(const uint8_t* gu, const uint8_t* dn, float a_gu, float a_dn, int n_embd, int ff,
                  const float* x, float gcap, float ucap, float w, float* y, float* scratch) {
    if (!ue_ready) ue_init();
    float *g = scratch, *act = scratch + 2 * ff, *o = scratch + 3 * ff;
    gemv_planes(gu, 2 * ff, n_embd, a_gu, x, g);
    for (int i = 0; i < ff; ++i) {
        float gv = g[i], uv = g[ff + i];
        float a = gcap * tanhf(gv / gcap) * (1.f / (1.f + expf(-gv))) * ucap * tanhf(uv / ucap);
        act[i] = (float)(_Float16)a;
    }
    gemv_planes(dn, n_embd, ff, a_dn, act, o);
    for (int i = 0; i < n_embd; ++i) y[i] += w * o[i];
}

// ---- host-function node -----------------------------------------------------------
// Layout shared with cpu_assign (inkling2_engine.py) and VisitBuffer (inkling2_cpu.py).
typedef struct {
    int n, pad;
    long long key[MAXP];
    float w[MAXP];
    _Float16 x16[];          // n_embd halves, then (aligned) n_embd floats of y
} visit_buf;

static struct {
    const uint8_t* arena;                 // host arena base (Engine.host_arena)
    const long long *tbl0_gu, *tbl0_dn;   // pristine offset tables, host copies
    const float *alpha_gu, *alpha_dn;
    int n_embd, ff;
    float gcap, ucap;
    float *x, *scratch;
    long long calls, experts;
} G;

void cpu_init(const uint8_t* arena, const long long* t0g, const long long* t0d,
              const float* ag, const float* ad, int n_embd, int ff, float gcap, float ucap,
              float* x, float* scratch) {
    G.arena = arena; G.tbl0_gu = t0g; G.tbl0_dn = t0d; G.alpha_gu = ag; G.alpha_dn = ad;
    G.n_embd = n_embd; G.ff = ff; G.gcap = gcap; G.ucap = ucap; G.x = x; G.scratch = scratch;
    G.calls = G.experts = 0;
}

float* visit_y(visit_buf* b, int n_embd) {
    return (float*)((char*)b + ((sizeof(visit_buf) + 2 * (size_t)n_embd + 15) & ~(size_t)15));
}

void cpu_visit(void* p) {
    visit_buf* b = (visit_buf*)p;
    const int E = G.n_embd;
    float* y = visit_y(b, E);
    memset(y, 0, sizeof(float) * E);
    G.calls++;
    if (b->n <= 0) return;
    for (int i = 0; i < E; ++i) G.x[i] = (float)b->x16[i];
    for (int i = 0; i < b->n && i < MAXP; ++i) {
        long long k = b->key[i];
        expert_nvfp4(G.arena + (-G.tbl0_gu[k] - 1), G.arena + (-G.tbl0_dn[k] - 1),
                     G.alpha_gu[k], G.alpha_dn[k], E, G.ff, G.x, G.gcap, G.ucap, b->w[i], y, G.scratch);
        G.experts++;
    }
}

void cpu_stats(long long* out) { out[0] = G.calls; out[1] = G.experts; }
