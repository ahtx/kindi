/* moe_mv.cu — native HIP matrix-vector products for the MoE engines (RDNA2/gfx1031).
 *
 * Compiled with CuPy RawModule (see hip_moe/moe.py). No CUDA transpiler, no compat shim.
 * The weights stay in the GGUF's own formats and are consumed by INTEGER dot products:
 * no per-value dequantization. The block decompositions are the ones of
 * kindi/qwen4exp_quant.py / qx_gpu.cu's deq():
 *
 *   Q4_K: w_i = d * sc * q_i - dmin * mn            (q 0..15, per 32-value sub-block)
 *   Q6_K: w_i = d * sc * (q_i - 32)                 (q 0..63, sc int8 per 16 values)
 *
 * So sum(w_i x_i) = d*sc*sum(q_i x_i) - dmin*mn*sum(x_i) for Q4_K, with sum(q_i x_i) from
 * sdot4 on int8 activations and sum(x_i) from the quantizer's per-block sum. One fp32
 * combine per 32-value block.
 *
 * Measured on the RX 6700 XT, Ornith-1.5-35B-A3B UD-Q4_K_XL:
 *   k_moe_mv8  attn_qkv 8192x2048 Q8_0  0.078 ms 229 GB/s   (exact vs the dequantized tensor)
 *   k_moe_mv8  output  248320x2048 Q8_0 1.85-1.94 ms 278-292 GB/s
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

__device__ __forceinline__ int sdot4(int a, int b, int c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
    return __builtin_amdgcn_sdot4(a, b, c, false);          /* q4/q6 are 0..63: signed is exact */
#else
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#endif
}

/* ---- activations: per 32 values, dx = amax/127, q = rint(x/dx), XA = sum(q) (exact int) */
extern "C" __global__ void k_moe_q8(const float* X, int n, signed char* XQ, float* XS, int* XA) {
    const int b = blockIdx.x, lane = threadIdx.x;
    const float x = X[32 * b + lane];
    float amax = fabsf(x);
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
    const float dx = amax / 127.0f;
    const int q = (dx > 0.f) ? (int)rintf(x / dx) : 0;
    XQ[32 * b + lane] = (signed char)q;
    if (lane == 0) XS[b] = dx;
    int s = q;
    for (int o = 16; o; o >>= 1) s += __shfl_xor(s, o);
    if (lane == 0) XA[b] = s;
}

/* Q8_0 GEMV, one warp per row: Y[r] = sum_c W[r, c] * X[c]. Kept as the reference (fp32 path). */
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

/* Q4_K / Q5_K row x int8 activation, integer dot: Y[r] = sum_c W[r, c] X[c].
 * ty: 12 = Q4_K (144-byte superblock, q 0..15), 13 = Q5_K (176 bytes, q 0..31).
 * W: rows * (cols/256) superblocks. X/xs/xa from k_moe_q8. One warp per row. */
extern "C" __global__ void k_moe_mv4k(int ty, const u8* W, int rows, int cols, const signed char* XQ,
                                      const float* XS, const int* XA, float* Y) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const int bb = (ty == 12) ? 144 : 176;
    const int qoff = (ty == 12) ? 16 : 48;
    const long long rb = (long long)(cols >> 8) * bb;
    const u8* r = W + (long long)row * rb;
    const int nb = cols >> 5;
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const u8* sb = r + (long long)(b >> 3) * bb;
        const int j = b & 7, k = j & 3, u = j >> 2;
        const int x = sb[4 + k], y = sb[4 + k + 4], z = sb[4 + k + 8];
        const int sc = ((u ? z : x) & 15) | ((x >> (2 * u)) & 48);
        const int mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
        const u8* qs = sb + qoff + 32 * (j >> 1);
        int S = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const int n = 4 * i;
            int q4;
            if (ty == 12) {
                q4 = (j & 1) ? ((qs[n] >> 4) | ((qs[n + 1] >> 4) << 8) | ((qs[n + 2] >> 4) << 16) | ((qs[n + 3] >> 4) << 24))
                             : ((qs[n] & 15) | ((qs[n + 1] & 15) << 8) | ((qs[n + 2] & 15) << 16) | ((qs[n + 3] & 15) << 24));
            } else {
                const int h0 = (sb[16 + n] >> j) & 1, h1 = (sb[16 + n + 1] >> j) & 1;
                const int h2 = (sb[16 + n + 2] >> j) & 1, h3 = (sb[16 + n + 3] >> j) & 1;
                q4 = (j & 1) ? (((qs[n] >> 4) | (h0 << 4)) | (((qs[n + 1] >> 4) | (h1 << 4)) << 8) |
                                (((qs[n + 2] >> 4) | (h2 << 4)) << 16) | (((qs[n + 3] >> 4) | (h3 << 4)) << 24))
                             : (((qs[n] & 15) | (h0 << 4)) | (((qs[n + 1] & 15) | (h1 << 4)) << 8) |
                                (((qs[n + 2] & 15) | (h2 << 4)) << 16) | (((qs[n + 3] & 15) | (h3 << 4)) << 24));
            }
            const int xq = *(const int*)(XQ + ((long long)b << 5) + n);
            S = sdot4(q4, xq, S);
        }
        const float d = h2f_bits((unsigned short)(sb[0] | (sb[1] << 8)));
        const float dmin = h2f_bits((unsigned short)(sb[2] | (sb[3] << 8)));
        const float v = d * (float)sc * (float)S - dmin * (float)mn * (float)XA[b];
        acc = __fmaf_rn(XS[b], v, acc);
    }
    for (int off = 16; off; off >>= 1) acc += __shfl_down(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}
