/* kindi/kv_turbo_gpu.cu - rot4 KV codec on the card (hipRTC).
 * Bit-exact with kindi/kv_turbo.c: the selftest in kindi/kv_turbo_gpu.py compares
 * the quantised rows and the dequantised vectors against the C oracle (both
 * equal, max |diff| 0.0). One thread per head-dim row; the rotation is the same
 * seeded block-diagonal Hadamard, the codes the same 3-bit Lloyd-Max levels with
 * a per-32-block RMS scale (112 B/row at d=256).
 */

typedef unsigned long long u64;
typedef unsigned int u32;

__device__ __forceinline__ u64 mix(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
__device__ __forceinline__ void signs(float* v, int d, u32 seed) {
    u64 s = mix(seed);
    for (int j = 0; j < d; j++) {
        if ((j & 63) == 0) s = mix(s);
        v[j] *= ((s >> (j & 63)) & 1ull) ? -1.0f : 1.0f;
    }
}
__device__ __forceinline__ void hadamard(float* v, int d) {
    int off = 0;
    while (off < d) {
        int len = 1;
        while (off + len * 2 <= d) len <<= 1;
        for (int h = 1; h < len; h <<= 1)
            for (int i = 0; i < len; i += h << 1)
                for (int j = i; j < i + h; j++) {
                    float a = v[off + j], b = v[off + j + h];
                    v[off + j] = a + b; v[off + j + h] = a - b;
                }
        float inv = 1.0f / sqrtf((float)len);
        for (int j = 0; j < len; j++) v[off + j] *= inv;
        off += len;
    }
}
__device__ __constant__ float CENT[8] = {-2.15194566f,-1.34390926f,-0.75600525f,-0.24509420f,0.24509420f,0.75600525f,1.34390926f,2.15194566f};
__device__ __constant__ float BND[7]  = {-1.74793313f,-1.05003882f,-0.50062380f,0.0f,0.50062380f,1.05003882f,1.74793313f};
__device__ __forceinline__ int nearest(float t) {
    int k = 0;
    while (k < 7 && t > BND[k]) k++;
    return k;
}
extern "C" __global__ void k_rot4_quant(const float* __restrict__ X, int n, int d, const unsigned* __restrict__ seeds,
                                        unsigned char* __restrict__ rows, float* __restrict__ scratch) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    float* v = scratch + (size_t)r * d;
    for (int j = 0; j < d; j++) v[j] = X[(size_t)r * d + j];
    signs(v, d, seeds[r]);
    hadamard(v, d);
    int o = (int)((size_t)r * (d / 32) * 14);
    for (int b0 = 0; b0 < d; b0 += 32) {
        double m2 = 0.0;
        for (int i = 0; i < 32; i++) m2 += (double)v[b0 + i] * v[b0 + i];
        float s = (float)sqrt(m2 / 32.0);
        float inv = s > 0.f ? 1.f / s : 0.f;
        unsigned short sh = __half_as_ushort(__float2half(s));
        rows[o] = (unsigned char)(sh & 0xff); rows[o+1] = (unsigned char)(sh >> 8); o += 2;
        for (int g = 0; g < 4; g++) {
            u32 acc = 0;
            for (int b = 0; b < 8; b++) acc |= (u32)nearest(v[b0 + g*8 + b] * inv) << (3*b);
            rows[o++] = (unsigned char)(acc & 0xff);
            rows[o++] = (unsigned char)((acc >> 8) & 0xff);
            rows[o++] = (unsigned char)((acc >> 16) & 0xff);
        }
    }
}
extern "C" __global__ void k_rot4_dequant(const unsigned char* __restrict__ rows, int n, int d,
                                          const unsigned* __restrict__ seeds, float* __restrict__ Y,
                                          float* __restrict__ scratch) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const unsigned char* row = rows + (size_t)r * (d / 32) * 14;
    float* v = scratch + (size_t)r * d;
    int in = 0;
    for (int o = 0; o < d; o += 32) {
        unsigned short sh = (unsigned short)row[in] | ((unsigned short)row[in+1] << 8); in += 2;
        float s = __half2float(__ushort_as_half(sh));
        for (int g = 0; g < 4; g++) {
            u32 a = (u32)row[in] | ((u32)row[in+1] << 8) | ((u32)row[in+2] << 16); in += 3;
            for (int b = 0; b < 8; b++) v[o + g*8 + b] = s * CENT[(a >> (3*b)) & 7u];
        }
    }
    hadamard(v, d);
    signs(v, d, seeds[r]);
    for (int j = 0; j < d; j++) Y[(size_t)r * d + j] = v[j];
}
