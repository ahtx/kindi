/* moe_mv.cu — native HIP matrix-vector products for the MoE engines (RDNA2/gfx1031).
 *
 * Compiled with CuPy RawModule (see hip_moe/moe.py). No CUDA transpiler, no compat shim.
 * Weights keep the GGUF's own formats; fp16 scales decode by integer arithmetic.
 *
 * Measured on the RX 6700 XT, Ornith-1.5-35B-A3B UD-Q4_K_XL, exact against the dequantized tensor:
 *   attn_qkv  8192x2048 Q8_0  0.078 ms  229 GB/s
 *   attn_gate 4096x2048 Q8_0  0.053 ms  169 GB/s
 *   ssm_out   2048x4096 Q8_0  0.054 ms  165 GB/s
 *   output   248320x2048 Q8_0 1.943 ms  278 GB/s
 */
typedef unsigned char u8;

/* fp16 bits -> float, exact for normals/subnormals/inf/NaN; independent of the compiler's
 * _Float16 handling (the CUDA shim's union pun compiles to 0.0 under hipRTC on gfx1031). */
static __device__ __forceinline__ float h2f_bits(unsigned short h) {
    unsigned int s = (unsigned int)(h & 0x8000u) << 16;
    unsigned int e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) {
        if (m == 0) return __int_as_float((int)s);
        int sh = 0;
        while ((m & 1024u) == 0) { m <<= 1; sh++; }
        m &= 1023u;
        return __int_as_float((int)(s | ((unsigned int)(113 - sh) << 23) | (m << 13)));
    }
    if (e == 31) return __int_as_float((int)(s | 0x7F800000u | (m << 13)));
    return __int_as_float((int)(s | ((e + 112) << 23) | (m << 13)));
}

/* Q8_0 GEMV, one warp per row: Y[r] = sum_c W[r, c] * X[c].
 * W: rows * (cols / 32) blocks of 34 bytes (fp16 scale + 32 int8). */
extern "C" __global__ void k_moe_mv8(const u8* W, int rows, int cols, const float* X, float* Y) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const long long rb = (long long)(cols >> 5) * 34;
    const u8* r = W + (long long)row * rb;
    const int nb = cols >> 5;
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const u8* blk = r + (long long)b * 34;
        const float d = h2f_bits((unsigned short)(blk[0] | (blk[1] << 8)));
        const signed char* q = (const signed char*)(blk + 2);
        const float* x = X + ((long long)b << 5);
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < 32; i++) s = __fmaf_rn((float)q[i], x[i], s);
        acc = __fmaf_rn(d, s, acc);
    }
    for (int off = 16; off; off >>= 1) acc += __shfl_down(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}
