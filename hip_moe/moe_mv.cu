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
typedef unsigned int uint32_t;
typedef signed char int8_t;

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

/* One row's dot with the quantized activation XQ/HS/XA, warp-reduced inside. Reused by gate/up/down. */
/* row bytes of one matrix row: Q8_0 34/32, MXFP4 17/32, K-quants 144/176/210 per 256. */
static __device__ __forceinline__ long long moe_rb(int ty, int cols) {
    if (ty == 1 || ty == 30) return (long long)cols * 2;      /* F16 / BF16: no blocks */
    if (ty == 8) return (long long)(cols >> 5) * 34;
    if (ty == 39) return (long long)(cols >> 5) * 17;
    if (ty == 10) return (long long)(cols >> 8) * 84;         /* Q2_K */
    if (ty == 20) return (long long)(cols >> 5) * 18;         /* IQ4_NL */
    if (ty == 6) return (long long)(cols >> 5) * 22;          /* Q5_0: d + qh[4] + qs[16] */
    if (ty == 7) return (long long)(cols >> 5) * 24;          /* Q5_1: d + m + qh[4] + qs[16] */
    if (ty == 11) return (long long)(cols >> 8) * 110;        /* Q3_K */
    if (ty == 16) return (long long)(cols >> 8) * 66;         /* IQ2_XXS */
    if (ty == 17) return (long long)(cols >> 8) * 74;         /* IQ2_XS */
    if (ty == 18) return (long long)(cols >> 8) * 98;         /* IQ3_XXS */
    if (ty == 19) return (long long)(cols >> 8) * 50;         /* IQ1_S */
    if (ty == 21) return (long long)(cols >> 8) * 110;        /* IQ3_S */
    if (ty == 22) return (long long)(cols >> 8) * 82;         /* IQ2_S */
    if (ty == 23) return (long long)(cols >> 8) * 136;        /* IQ4_XS */
    return (long long)(cols >> 8) * ((ty == 12) ? 144 : (ty == 13) ? 176 : 210);
}

/* IQ/Q3 expert blocks: every format's value is scale * small_int with the small_int in int8, so a
   32-value group is eight sdot4 lanes plus the sign fold and one float multiply per sub-block. The
   grid tables are device globals from moe_iq_grids.h (prepended by hip_moe/moe.py). */
static __device__ __forceinline__ int moe_iq_bytes(int ty) {
    return ty == 11 ? 110 : ty == 16 ? 66 : ty == 17 ? 74 : ty == 18 ? 98 :
           ty == 19 ? 50 : ty == 21 ? 110 : ty == 22 ? 82 : ty == 23 ? 136 : 0;
}

/* four sign-magnitude grid bytes -> four two's-complement int8 in one word (grid >= 1) */
static __device__ __forceinline__ int iq_sign4(unsigned g4, unsigned m4) {
    const unsigned b = (m4 & 1u) | ((m4 & 2u) << 7) | ((m4 & 4u) << 14) | ((m4 & 8u) << 21);
    return (int)((g4 ^ (b * 255u)) + b);
}

/* four table bytes as an int, sign preserved */
static __device__ __forceinline__ int iq_w4(const signed char* t) {
    return ((int)(unsigned char)t[0]) | ((int)(unsigned char)t[1] << 8) |
           ((int)(unsigned char)t[2] << 16) | ((int)(unsigned char)t[3] << 24);
}

/* sum(scale * wint * xq) over the 32 values of group b, without the activation scale xs[b] */
static __device__ __forceinline__ float moe_iq_dot32(int ty, const u8* r, int b, const int* xw) {
    const int s = b & 7, sb = b >> 3;
    const u8* blk = r + (long long)sb * moe_iq_bytes(ty);
    int S = 0, S0 = 0, S1 = 0;
    if (ty == 11) {                                   /* Q3_K: 2-bit field + hmask plane, two scales per 32 */
        const float d = h2f_bits((unsigned short)(blk[108] | (blk[109] << 8)));
        uint32_t aux[4];
        memcpy(aux, blk + 96, 12);
        aux[3] = 0;
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
        aux[3] = ((aux[1] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
        aux[0] = (aux[0] & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
        aux[1] = (aux[1] & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
        const int8_t* sc = (const int8_t*)aux;
        const int half = s >> 2, sh = 2 * (s & 3), m = 1 << s;
        const u8* q = blk + 32 + 32 * half;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int c4 = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int j = 4 * i + k;
                const int qv = (q[j] >> sh) & 3;
                const int hb = blk[j] & m;
                c4 |= ((qv - (hb ? 0 : 4)) & 0xFF) << (8 * k);
            }
            if (i < 4) S0 = sdot4(c4, xw[i], S0); else S1 = sdot4(c4, xw[i], S1);
        }
        return d * ((float)(sc[2 * s] - 32) * (float)S0 + (float)(sc[2 * s + 1] - 32) * (float)S1);
    }
    if (ty == 16) {                                   /* IQ2_XXS: one scale per 32, 4 grids x 8 */
        const float d = h2f_bits((unsigned short)(blk[0] | (blk[1] << 8))) * 0.25f;
        const u8* q = blk + 2 + 8 * s;
        const uint32_t lo = (uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
        const uint32_t hi = (uint32_t)q[4] | ((uint32_t)q[5] << 8) | ((uint32_t)q[6] << 16) | ((uint32_t)q[7] << 24);
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const int gi = (lo >> (8 * g)) & 255, si = (hi >> (7 * g)) & 127;
            const signed char* gt = ik_grid_iq2xxs + gi * 8;
            const unsigned m = ikdeq_ksigns[si];
            S = sdot4(iq_sign4((unsigned)iq_w4(gt), m & 15), xw[2 * g], S);
            S = sdot4(iq_sign4((unsigned)iq_w4(gt + 4), m >> 4), xw[2 * g + 1], S);
        }
        return d * (0.5f + (float)(hi >> 28)) * (float)S;
    }
    if (ty == 17) {                                   /* IQ2_XS: two scales per 32 */
        const float d = h2f_bits((unsigned short)(blk[0] | (blk[1] << 8))) * 0.25f;
        const u8* q = blk + 2;
        const u8* sc = blk + 66;
        const int sn0 = sc[s] & 15, sn1 = sc[s] >> 4;
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const int k = 4 * s + g;
            const int qq = q[2 * k] | (q[2 * k + 1] << 8);
            const signed char* gt = ik_grid_iq2xs + (qq & 511) * 8;
            const unsigned m = ikdeq_ksigns[qq >> 9];
            int t = sdot4(iq_sign4((unsigned)iq_w4(gt), m & 15), xw[2 * g], 0);
            t = sdot4(iq_sign4((unsigned)iq_w4(gt + 4), m >> 4), xw[2 * g + 1], t);
            if (g < 2) S0 += t; else S1 += t;
        }
        return d * ((0.5f + (float)sn0) * (float)S0 + (0.5f + (float)sn1) * (float)S1);
    }
    if (ty == 18) {                                   /* IQ3_XXS: one scale per 32, 8 grids x 4 */
        const float d = h2f_bits((unsigned short)(blk[0] | (blk[1] << 8)));
        const u8* q = blk + 2;
        const u8* sc = blk + 66 + 4 * s;
        const uint32_t word = (uint32_t)sc[0] | ((uint32_t)sc[1] << 8) | ((uint32_t)sc[2] << 16) | ((uint32_t)sc[3] << 24);
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            const unsigned sg = ikdeq_ksigns[(word >> (7 * (g >> 1))) & 127];
            const int gi = q[8 * s + g];
            const unsigned m = (g & 1) ? (sg >> 4) : (sg & 15);
            S = sdot4(iq_sign4((unsigned)iq_w4(ik_grid_iq3xxs + gi * 4), m), xw[g], S);
        }
        return d * (0.5f + (float)(word >> 28)) * 0.5f * (float)S;
    }
    if (ty == 19) {                                   /* IQ1_S: value = dl * (grid +- 1/8), scale 8 */
        const float d = h2f_bits((unsigned short)(blk[0] | (blk[1] << 8)));
        const u8* qs = blk + 2;
        const u8* qh = blk + 34;
        const int h = qh[2 * s] | (qh[2 * s + 1] << 8);
        const int dlt = (h & 0x8000) ? -1 : 1;
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const int gi = qs[4 * s + g] | (((h >> (3 * g)) & 7) << 8);
            const signed char* gt = ik_grid_iq1s + gi * 8;
            int c4 = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++) c4 |= ((8 * (int)gt[j] + dlt) & 0xFF) << (8 * j);
            S = sdot4(c4, xw[2 * g], S);
            c4 = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++) c4 |= ((8 * (int)gt[4 + j] + dlt) & 0xFF) << (8 * j);
            S = sdot4(c4, xw[2 * g + 1], S);
        }
        return d * (float)(2 * ((h >> 12) & 7) + 1) * 0.125f * (float)S;
    }
    if (ty == 21) {                                   /* IQ3_S: one scale per 32, 8 grids x 4 */
        const float d = h2f_bits((unsigned short)(blk[0] | (blk[1] << 8)));
        const u8* qs = blk + 2;
        const u8* qh = blk + 66;
        const u8* sg = blk + 74;
        const u8* sc = blk + 106;
        const int sn = (s & 1) ? (sc[s >> 1] >> 4) : (sc[s >> 1] & 15);
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            const int k = 8 * s + g;
            const int gi = qs[k] | (((qh[k >> 3] >> (k & 7)) & 1) << 8);
            const unsigned sgb = sg[s * 4 + (g >> 1)];
            const unsigned m = (g & 1) ? (sgb >> 4) : (sgb & 15);
            S = sdot4(iq_sign4((unsigned)iq_w4(ik_grid_iq3s + gi * 4), m), xw[g], S);
        }
        return d * (float)(1 + 2 * sn) * (float)S;
    }
    if (ty == 22) {                                   /* IQ2_S: two scales per 32 */
        const float d = h2f_bits((unsigned short)(blk[0] | (blk[1] << 8)));
        const u8* qs = blk + 2;
        const u8* sg = blk + 34;
        const u8* qh = blk + 66;
        const u8* sc = blk + 74;
        const int sn0 = sc[s] & 15, sn1 = sc[s] >> 4;
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            const int k = 4 * s + g;
            const int gi = qs[k] | (((qh[s] >> (2 * g)) & 3) << 8);
            const unsigned sgb = sg[k];
            int t = sdot4(iq_sign4((unsigned)iq_w4(ik_grid_iq2s + gi * 8), sgb & 15), xw[2 * g], 0);
            t = sdot4(iq_sign4((unsigned)iq_w4(ik_grid_iq2s + gi * 8 + 4), sgb >> 4), xw[2 * g + 1], t);
            if (g < 2) S0 += t; else S1 += t;
        }
        return d * 0.25f * ((0.5f + (float)sn0) * (float)S0 + (0.5f + (float)sn1) * (float)S1);
    }
    if (ty == 23) {                                   /* IQ4_XS: signed 16-entry table per 32 */
        const float d = h2f_bits((unsigned short)(blk[0] | (blk[1] << 8)));
        const int h = blk[2] | (blk[3] << 8);
        const u8* sl = blk + 4;
        const u8* q = blk + 8 + 16 * s;
        const int ls = (((sl[s >> 1] >> (4 * (s & 1))) & 15) | (((h >> (2 * s)) & 3) << 4));
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int c4 = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int j = 4 * i + k;
                const int code = (j < 16) ? (q[j] & 15) : (q[j - 16] >> 4);
                c4 |= ((int)ik_kv_iq4nl[code] & 0xFF) << (8 * k);
            }
            S = sdot4(c4, xw[i], S);
        }
        return d * (float)((int8_t)(ls - 32)) * (float)S;
    }
    return 0.f;
}

/* MXFP4 (type 39): 2 x the E2M1 code is an integer 0..12, exact in int8 for sdot4. */
__device__ __constant__ signed char E2M1_2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

/* IQ4_NL's 16 non-uniform levels (the same table as kindi/gemma4.cu and qwen4exp_quant). */
__device__ __constant__ signed char MOE_IQ4_LEVELS[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                          1, 13, 25, 38, 53, 69, 89, 113};
/* four 4-bit codes in four bytes -> four int8 levels */
static __device__ __forceinline__ int moe_iq4_map4(unsigned v) {
    return ((int)(unsigned char)MOE_IQ4_LEVELS[v & 15u]) |
           ((int)(unsigned char)MOE_IQ4_LEVELS[(v >> 8) & 15u] << 8) |
           ((int)(unsigned char)MOE_IQ4_LEVELS[(v >> 16) & 15u] << 16) |
           ((int)(unsigned char)MOE_IQ4_LEVELS[(v >> 24) & 15u] << 24);
}

/* One 32-value block of one row accumulated into acc: every type branch ends in the same
 * acc = fma(xs[b], v, acc), so any caller that walks blocks in the same order reproduces the sum
 * exactly. wlim is the row's true byte length (the in-kernel fence). */
static __device__ __forceinline__ float moe_block_acc(int ty, const u8* r, int b, const signed char* xq,
                                                      const float* xs, const int* xa, float acc,
                                                      long long wlim) {
    /* the block's 32 quantized activations: two aligned 16-byte loads instead of eight words */
    const uint4 xv0 = *(const uint4*)(xq + ((long long)b << 5));
    const uint4 xv1 = *(const uint4*)(xq + ((long long)b << 5) + 16);
    const int xw[8] = {(int)xv0.x, (int)xv0.y, (int)xv0.z, (int)xv0.w,
                       (int)xv1.x, (int)xv1.y, (int)xv1.z, (int)xv1.w};
    const int bb = (ty == 12) ? 144 : (ty == 13) ? 176 : 210;
    const int qoff = (ty == 12) ? 16 : 48;
    if (ty == 8) {               /* Q8_0: fp16 scale + 32 int8, exact sdot4 (also the expert down=8 case) */
        if ((long long)b * 34 + 34 > wlim) return acc;
        const u8* qb = r + (long long)b * 34;
        const float d = h2f_bits((unsigned short)(qb[0] | (qb[1] << 8)));
        int S = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            S = sdot4(*(const int*)(qb + 2 + 4 * i), xw[i], S);
        return __fmaf_rn(d * xs[b], (float)S, acc);
    }
    if (ty == 39) {              /* MXFP4: 17 bytes per 32 values, E8M0 scale + 16 E2M1 nibbles */
        if ((long long)b * 17 + 17 > wlim) return acc;
        const u8* mb = r + (long long)b * 17;
        const float d = exp2f((float)((int)mb[0] - 127));
        int S = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            const int v = 4 * g;
            int c4 = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int jj = v + k;
                const int code = (mb[1 + (jj & 15)] >> (4 * (jj >> 4))) & 15;
                c4 |= (((int)E2M1_2[code]) & 0xFF) << (8 * k);
            }
            S = sdot4(c4, xw[g], S);
        }
        return __fmaf_rn(0.5f * d * xs[b], (float)S, acc);
    }
    if (ty == 6 || ty == 7) {    /* Q5_0 (22 B) / Q5_1 (24 B) per 32 values, as qwen4exp_quant's _q5_0/_q5_1:
                                    value j = qs[j] & 15 | high bit j of qh, value j+16 = qs[j] >> 4 | bit j+16;
                                    Q5_0's value is q - 16 (fits int8), Q5_1's q*d + m. */
        const int bs = (ty == 6) ? 22 : 24;
        if ((long long)b * bs + bs > wlim) return acc;
        const u8* qb = r + (long long)b * bs;
        const int qo = (ty == 6) ? 2 : 4;
        const unsigned int qh = (unsigned int)(qb[qo] | (qb[qo + 1] << 8) | (qb[qo + 2] << 16) |
                                               ((unsigned int)qb[qo + 3] << 24));
        const u8* qs = qb + qo + 4;
        int S = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const int hi = i >> 2;                     /* words 0-3: values 0..15, words 4-7: 16..31 */
            int q4 = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int jj = 4 * (i & 3) + k;
                const int by = qs[jj];
                const int q = (hi ? (by >> 4) : (by & 15)) | (int)((qh >> (jj + 16 * hi)) & 1) << 4;
                const int val = (ty == 6) ? (q - 16) : q;
                q4 |= (val & 0xFF) << (8 * k);
            }
            S = sdot4(q4, xw[i], S);
        }
        const float d = h2f_bits((unsigned short)(qb[0] | (qb[1] << 8)));
        if (ty == 6) return __fmaf_rn(d * xs[b], (float)S, acc);
        const float mm = h2f_bits((unsigned short)(qb[2] | (qb[3] << 8)));
        return __fmaf_rn(d * xs[b], (float)S, __fmaf_rn(mm * xs[b], (float)xa[b], acc));
    }
    if (ty == 20) {              /* IQ4_NL: fp16 scale + 16 bytes; low nibbles are values 0..15,
                                    high nibbles 16..31 (qwen4exp_quant._iq4nl) */
        if ((long long)b * 18 + 18 > wlim) return acc;
        const u8* qb = r + (long long)b * 18;
        const float d = h2f_bits((unsigned short)(qb[0] | (qb[1] << 8)));
        const u8* qs = qb + 2;
        int S = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const unsigned w = *(const unsigned*)(qs + 4 * i);
            const int lo = moe_iq4_map4(w & 0x0F0F0F0Fu);
            const int hi = moe_iq4_map4((w >> 4) & 0x0F0F0F0Fu);
            S = sdot4(lo, xw[i], S);
            S = sdot4(hi, xw[i + 4], S);
        }
        return __fmaf_rn(d * xs[b], (float)S, acc);
    }
    if (ty == 10) {              /* Q2_K: 84 B/256 = 16 scale bytes, 64 q2 bytes, fp16 d, fp16 dmin.
                                    A 32-value q8 block is two 16-value runs with their own scale byte. */
        const u8* sb = r + (long long)(b >> 3) * 84;
        if ((long long)(b >> 3) * 84 + 84 > wlim) return acc;
        const int j = b & 7, n = j >> 2, g = j & 3;
        const u8* w0 = sb + 16 + n * 32;
        const u8* w1 = w0 + 16;
        int S0 = 0, S1 = 0, X0 = 0, X1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int q0 = (*(const int*)(w0 + 4 * k) >> (2 * g)) & 0x03030303;
            const int q1 = (*(const int*)(w1 + 4 * k) >> (2 * g)) & 0x03030303;
            S0 = sdot4(q0, xw[k], S0);
            S1 = sdot4(q1, xw[k + 4], S1);
            X0 = sdot4(xw[k], 0x01010101, X0);
            X1 = sdot4(xw[k + 4], 0x01010101, X1);
        }
        const int c0 = sb[n * 8 + g * 2], c1 = sb[n * 8 + g * 2 + 1];
        const float d = h2f_bits((unsigned short)(sb[80] | (sb[81] << 8)));
        const float dm = h2f_bits((unsigned short)(sb[82] | (sb[83] << 8)));
        const float v = (d * (float)(c0 & 15)) * (float)S0 - (dm * (float)(c0 >> 4)) * (float)X0
                      + (d * (float)(c1 & 15)) * (float)S1 - (dm * (float)(c1 >> 4)) * (float)X1;
        return __fmaf_rn(xs[b], v, acc);
    }
    if (ty == 11 || (ty >= 16 && ty <= 23)) {          /* Q3_K / IQ2 / IQ1 / IQ3 / IQ4_XS, inline decode */
        const int ib = moe_iq_bytes(ty);
        if ((long long)(b >> 3) * ib + ib > wlim) return acc;
        return __fmaf_rn(xs[b], moe_iq_dot32(ty, r, b, xw), acc);
    }
    if ((long long)(b >> 3) * bb + bb > wlim) return acc;
    const u8* sb = r + (long long)(b >> 3) * bb;
    if (ty == 14) {              /* Q6_K: w = d * sc * (q - 32), sc an int8 per 16 values.
                                    q - 32 fits signed int8, so the dot needs no correction. */
        const int n = (b & 7) >> 2, p = b & 3;
        const u8* ql = sb + 64 * n;
        const u8* qh = sb + 128 + 32 * n;
        int S0 = 0, S1 = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int q4 = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int v = 4 * i + k;
                const int lo = (p & 1) ? ql[32 + v] : ql[v];
                const int q = ((p & 2) ? (lo >> 4) : (lo & 15)) | (((qh[v] >> (2 * p)) & 3) << 4);
                q4 |= ((q - 32) & 0xFF) << (8 * k);
            }
            const int xq4 = xw[i];
            if (i < 4) S0 = sdot4(q4, xq4, S0); else S1 = sdot4(q4, xq4, S1);
        }
        const float d = h2f_bits((unsigned short)(sb[208] | (sb[209] << 8)));
        const int s0 = (int)(signed char)sb[192 + 8 * n + 2 * p];
        const int s1 = (int)(signed char)sb[192 + 8 * n + 2 * p + 1];
        const float v = d * ((float)s0 * (float)S0 + (float)s1 * (float)S1);
        return __fmaf_rn(xs[b], v, acc);
    }
    const int j = b & 7, k = j & 3, u = j >> 2;
    const int x = sb[4 + k], y = sb[4 + k + 4], z = sb[4 + k + 8];
    const int sc = ((u ? z : x) & 15) | ((x >> (2 * u)) & 48);
    const int mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
    const u8* qs = sb + qoff + 32 * (j >> 1);
    int S = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int n = 4 * i;
        const int wd = *(const int*)(qs + n);            /* four quantization bytes at once */
        const int lo4 = (j & 1) ? ((wd >> 4) & 0x0F0F0F0F) : (wd & 0x0F0F0F0F);
        int q4 = lo4;
        if (ty != 12) {                                   /* Q5_K: the high bit of each value */
            const int hb = *(const int*)(sb + 16 + n);    /* four high-bit bytes at once */
            q4 |= ((hb >> j) & 0x01010101) << 4;
        }
        S = sdot4(q4, xw[i], S);
    }
    const float d = h2f_bits((unsigned short)(sb[0] | (sb[1] << 8)));
    const float dmin = h2f_bits((unsigned short)(sb[2] | (sb[3] << 8)));
    const float v = d * (float)sc * (float)S - dmin * (float)mn * (float)xa[b];
    return __fmaf_rn(xs[b], v, acc);
}

static __device__ __forceinline__ float moe_row_sum(int ty, const u8* r, int nb, const signed char* xq,
                                                    const float* xs, const int* xa, int lane, int step) {
    /* in-kernel fence: the row's true byte length from its type. A block whose offset would pass it is
       skipped (contributes 0) instead of reading out of bounds and taking the device down. */
    const long long wlim = moe_rb(ty, nb << 5);
    float acc = 0.f;
    for (int b = lane; b < nb; b += step) acc = moe_block_acc(ty, r, b, xq, xs, xa, acc, wlim);
    return acc;
}

/* One row's dot, warp-reduced (the reference form used by every per-token kernel). */
static __device__ __forceinline__ float moe_row_dot(int ty, const u8* r, int nb, const signed char* xq,
                                                    const float* xs, const int* xa, int lane) {
    float acc = moe_row_sum(ty, r, nb, xq, xs, xa, lane, 32);
    for (int off = 16; off; off >>= 1) acc += __shfl_down(acc, off, 32);
    return acc;
}

/* Gated DeltaNet for one token (30 of the 40 layers). One block (128 threads = dk = dv) per V head.
 * QKV/Z/B/A are this token's projections; CW (C,kw) the conv weights; PREV ((kw-1),C) the previous
 * rows (zeroed at a fresh state, updated here); S (nv,dk,dv) the recurrent state; O (nv,dv) the
 * gated-norm output (before the ssm_out matrix). V head h reads QK head h % nk (tile order). */
static __device__ __forceinline__ float gdn_conv(const float* prev, const float* cur, const float* cw,
                                                 int kw, int c, int C) {
    float s = 0.f;
    for (int t = 0; t < kw - 1; t++) s = __fmaf_rn(prev[t * C + c], cw[c * kw + t], s);
    s = __fmaf_rn(cur[c], cw[c * kw + kw - 1], s);
    return s / (1.f + __expf(-s));
}

static __device__ __forceinline__ float block_sum(float v, float* red, int j) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o);
    __syncthreads();
    if ((j & 31) == 0) red[j >> 5] = v;
    __syncthreads();
    return red[0] + red[1] + red[2] + red[3];
}

static __device__ __forceinline__ float block_sum8(float v, float* red, int j) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o);
    __syncthreads();
    if ((j & 31) == 0) red[j >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int w = 0; w < 8; w++) t += red[w];
    return t;
}

/* Block reductions that adapt to the actual number of warps: the attention kernels launch hd threads,
 * so hd=128 means four warps and reading red[4..7] would mix in whatever shared memory held. With
 * warps = blockDim.x/32 these are identical to block_sum8/block_max8 for the 256-thread case. */
static __device__ __forceinline__ float block_sum_w(float v, float* red, int j, int warps) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor(v, o);
    __syncthreads();
    if ((j & 31) == 0) red[j >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int w = 0; w < warps; w++) t += red[w];
    return t;
}
static __device__ __forceinline__ float block_max_w(float v, float* red, int j, int warps) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor(v, o));
    __syncthreads();
    if ((j & 31) == 0) red[j >> 5] = v;
    __syncthreads();
    float t = red[0];
    for (int w = 1; w < warps; w++) t = fmaxf(t, red[w]);
    return t;
}

/* Full attention for one token (10 of the 40 layers). QG/KX/VX are the projections (q and its gate
 * interleaved per head, "head" layout); QN/KN the q/k RMS norms; INVF the RoPE frequencies; KC/VC the
 * KV cache ([cap][nkv][hd]); O the gated attention output (nh*hd, before attn_output). One block
 * (hd threads) per q head; KV heads are shared by nh/nkv q heads, and only the first writes the cache. */
extern "C" __global__ void k_moe_attn(const float* QG, const float* KX, const float* VX,
                                      const float* QN, const float* KN, const float* INVF, const int* POS,
                                      float* KC, float* VC, float* O, int nh, int nkv, int hd, int rdim,
                                      float eps, float scale) {
    const int h = blockIdx.x, j = threadIdx.x;
    const int pos = *POS;
    const int rep = nh / nkv, kv = h / rep;
    __shared__ float sq[256], skv[256], sc[4096], s8[8];        /* one score per cached position (CTX) */
    const float gate = QG[(long long)h * 2 * hd + hd + j];
    float q = QG[(long long)h * 2 * hd + j];
    float k = KX[kv * hd + j], v = VX[kv * hd + j];
    q *= rsqrtf(block_sum_w(q * q, s8, j, blockDim.x >> 5) / (float)hd + eps) * QN[j];
    k *= rsqrtf(block_sum_w(k * k, s8, j, blockDim.x >> 5) / (float)hd + eps) * KN[j];
    sq[j] = q; skv[j] = k;
    __syncthreads();
    float nq = q, nk = k;
    if (j < rdim) {
        const int half = rdim >> 1, pj = (j < half) ? j : j - half;
        const float ang = (float)pos * INVF[pj];
        const float c = __cosf(ang), s = __sinf(ang);
        if (j < half) {
            nq = sq[j] * c - sq[j + half] * s;
            nk = skv[j] * c - skv[j + half] * s;
        } else {
            nq = sq[j] * c + sq[j - half] * s;
            nk = skv[j] * c + skv[j - half] * s;
        }
    }
    __syncthreads();
    if (j < rdim) { sq[j] = nq; skv[j] = nk; }
    __syncthreads();
    const long long base = (long long)pos * nkv * hd + (long long)kv * hd;
    if (h % rep == 0) { KC[base + j] = skv[j]; VC[base + j] = v; }
    /* the cached positions strictly before this token; the diagonal is taken from this block's own k/v,
       so no block ever reads a cache row another block is writing (h % rep != 0 never writes it) */
    for (int t = 0; t < pos; t++) {
        const float* kt = KC + (long long)t * nkv * hd + (long long)kv * hd;
        const float s = block_sum_w(sq[j] * kt[j], s8, j, blockDim.x >> 5);
        if (j == 0) sc[t] = s * scale;
    }
    {
        const float s = block_sum_w(sq[j] * skv[j], s8, j, blockDim.x >> 5);
        if (j == 0) sc[pos] = s * scale;
    }
    __syncthreads();
    if (j == 0) {                       /* softmax over 0..pos */
        float mx = sc[0];
        for (int t = 1; t <= pos; t++) mx = fmaxf(mx, sc[t]);
        float sum = 0.f;
        for (int t = 0; t <= pos; t++) { sc[t] = __expf(sc[t] - mx); sum += sc[t]; }
        const float r = 1.f / sum;
        for (int t = 0; t <= pos; t++) sc[t] *= r;
    }
    __syncthreads();
    float acc = 0.f;
    for (int t = 0; t < pos; t++) {
        const float* vt = VC + (long long)t * nkv * hd + (long long)kv * hd;
        acc = __fmaf_rn(sc[t], vt[j], acc);
    }
    acc = __fmaf_rn(sc[pos], v, acc);      /* the diagonal from this block's own v */
    O[h * hd + j] = acc / (1.f + __expf(-gate));
}


/* ---------------- rot4 KV: 3-bit rotated rows (14 B per 32 values) + online softmax ----------------
 * Same codec as kindi/kv_turbo_gpu.cu (seeded block Hadamard, per-32 RMS, 3-bit Lloyd-Max), inlined
 * so the attention kernel can quantize the current row and dequantize cached rows in place. The online
 * form removes the sc[4096] cap: 32K positions cost 448 B/position/layer instead of 4 KB, and no score
 * array is kept. */
static __device__ __forceinline__ unsigned long long r4_mix(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
static __device__ __forceinline__ unsigned r4_seed(int layer, int kv) {
    unsigned long long s = 0x243F6A8885A308D3ull;
    s = r4_mix(s ^ (unsigned long long)((unsigned)layer + 1u));
    s = r4_mix(s ^ (unsigned long long)((unsigned)kv + 1u));
    return (unsigned)s;
}
__device__ __constant__ float R4_CENT[8] = {-2.15194566f,-1.34390926f,-0.75600525f,-0.24509420f,
                                            0.24509420f,0.75600525f,1.34390926f,2.15194566f};
__device__ __constant__ float R4_BND[7] = {-1.74793313f,-1.05003882f,-0.50062380f,0.0f,
                                           0.50062380f,1.05003882f,1.74793313f};
static __device__ __forceinline__ int r4_nearest(float t) {
    int k = 0;
    while (k < 7 && t > R4_BND[k]) k++;
    return k;
}
/* in-place seeded signs and normalized Hadamard over one power-of-two length; block-parallel */
static __device__ __forceinline__ void r4_rot(float* v, int d, unsigned seed, int j, int nthr) {
    unsigned long long s = r4_mix((unsigned long long)seed);
    for (int k = 0; k < (j >> 6); k++) s = r4_mix(s);
    if (j < d) v[j] *= ((s >> (j & 63)) & 1ull) ? -1.f : 1.f;
    __syncthreads();
    for (int h = 1; h < d; h <<= 1) {
        for (int i = j; i < (d >> 1); i += nthr) {
            const int idx = (i / h) * (h << 1) + (i % h);
            const float a = v[idx], b = v[idx + h];
            v[idx] = a + b; v[idx + h] = a - b;
        }
        __syncthreads();
    }
    const float inv = 1.f / sqrtf((float)d);
    for (int i = j; i < d; i += nthr) v[i] *= inv;
    __syncthreads();
}
/* inverse of r4_rot for an orthogonal Hadamard: Hadamard then signs */
static __device__ __forceinline__ void r4_unrot(float* v, int d, unsigned seed, int j, int nthr) {
    for (int h = 1; h < d; h <<= 1) {
        for (int i = j; i < (d >> 1); i += nthr) {
            const int idx = (i / h) * (h << 1) + (i % h);
            const float a = v[idx], b = v[idx + h];
            v[idx] = a + b; v[idx + h] = a - b;
        }
        __syncthreads();
    }
    const float inv = 1.f / sqrtf((float)d);
    for (int i = j; i < d; i += nthr) v[i] *= inv;
    __syncthreads();
    unsigned long long s = r4_mix((unsigned long long)seed);
    for (int k = 0; k < (j >> 6); k++) s = r4_mix(s);
    if (j < d) v[j] *= ((s >> (j & 63)) & 1ull) ? -1.f : 1.f;
    __syncthreads();
}
/* quantize one already-rotated row of d values into (d/32)*14 bytes */
static __device__ __forceinline__ void r4_quant(float* v, int d, unsigned char* row, int j, int nthr) {
    for (int b0 = 0; b0 < d; b0 += 32) {
        if (j == 0) {
            float m2 = 0.f;
            for (int i = 0; i < 32; i++) m2 = __fmaf_rn(v[b0 + i], v[b0 + i], m2);
            const float s = sqrtf(m2 * (1.f / 32.f));
            const float inv = s > 0.f ? 1.f / s : 0.f;
            unsigned short sh = __half_as_ushort(__float2half(s));
            unsigned char* p = row + (b0 >> 5) * 14;
            p[0] = (unsigned char)(sh & 255); p[1] = (unsigned char)(sh >> 8);
            for (int g = 0; g < 4; g++) {
                unsigned acc = 0;
                for (int b = 0; b < 8; b++)
                    acc |= (unsigned)r4_nearest(v[b0 + g * 8 + b] * inv) << (3 * b);
                p[2 + 3 * g] = (unsigned char)(acc & 255);
                p[3 + 3 * g] = (unsigned char)((acc >> 8) & 255);
                p[4 + 3 * g] = (unsigned char)((acc >> 16) & 255);
            }
        }
    }
    __syncthreads();
}
/* one value of a rotated 3-bit row of 256 (or 128) values */
static __device__ __forceinline__ float r4_deq(const unsigned char* row, int j) {
    const unsigned char* p = row + (j >> 5) * 14;
    const float s = h2f_bits((unsigned short)(p[0] | (p[1] << 8)));
    const int g = (j >> 3) & 3, b = j & 7;
    const unsigned a = (unsigned)p[2 + 3 * g] | ((unsigned)p[3 + 3 * g] << 8) |
                       ((unsigned)p[4 + 3 * g] << 16);
    return s * R4_CENT[(a >> (3 * b)) & 7u];
}

/* Full attention with a rot4 cache and an online softmax. One block per q head, hd threads. */
extern "C" __global__ void k_moe_attn_rot4(const float* QG, const float* KX, const float* VX,
        const float* QN, const float* KN, const float* INVF, const int* POS,
        unsigned char* KC, unsigned char* VC, float* O, int nh, int nkv, int hd, int rdim,
        int lay, float eps, float scale) {
    const int h = blockIdx.x, j = threadIdx.x, nthr = blockDim.x;
    const int pos = *POS, rep = nh / nkv, kv = h / rep, rb = (hd >> 5) * 14;
    const unsigned seed = r4_seed(lay, kv);
    __shared__ float sq[256], skv[256], svv[256], s8[8];
    const float gate = QG[(long long)h * 2 * hd + hd + j];
    float q = QG[(long long)h * 2 * hd + j];
    float k = KX[kv * hd + j], v = VX[kv * hd + j];
    q *= rsqrtf(block_sum_w(q * q, s8, j, nthr >> 5) / (float)hd + eps) * QN[j];
    k *= rsqrtf(block_sum_w(k * k, s8, j, nthr >> 5) / (float)hd + eps) * KN[j];
    sq[j] = q; skv[j] = k; svv[j] = v;
    __syncthreads();
    float nq = q, nk = k;
    if (j < rdim) {
        const int half = rdim >> 1, pj = (j < half) ? j : j - half;
        const float ang = (float)pos * INVF[pj];
        const float c = __cosf(ang), s = __sinf(ang);
        if (j < half) { nq = sq[j] * c - sq[j + half] * s; nk = skv[j] * c - skv[j + half] * s; }
        else          { nq = sq[j] * c + sq[j - half] * s; nk = skv[j] * c + skv[j - half] * s; }
    }
    __syncthreads();
    if (j < rdim) { sq[j] = nq; skv[j] = nk; }
    __syncthreads();
    r4_rot(sq, hd, seed, j, nthr);
    r4_rot(skv, hd, seed, j, nthr);
    r4_rot(svv, hd, seed, j, nthr);
    if (h % rep == 0) {
        r4_quant(skv, hd, KC + (long long)pos * nkv * rb + (long long)kv * rb, j, nthr);
        r4_quant(svv, hd, VC + (long long)pos * nkv * rb + (long long)kv * rb, j, nthr);
    }
    float m = -1e30f, l = 0.f, acc = 0.f;
    for (int t = 0; t < pos; t++) {
        const unsigned char* kr = KC + (long long)t * nkv * rb + (long long)kv * rb;
        const unsigned char* vr = VC + (long long)t * nkv * rb + (long long)kv * rb;
        const float s = block_sum_w(sq[j] * r4_deq(kr, j), s8, j, nthr >> 5) * scale;
        const float vj = r4_deq(vr, j);
        const float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
        l = l * eo + en;
        acc = __fmaf_rn(acc, eo, en * vj);
        m = mn;
    }
    {   /* the diagonal from this block's own rotated k/v */
        const float s = block_sum_w(sq[j] * skv[j], s8, j, nthr >> 5) * scale;
        const float vj = svv[j];
        const float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
        l = l * eo + en;
        acc = __fmaf_rn(acc, eo, en * vj);
        m = mn;
    }
    sq[j] = acc / l;
    __syncthreads();
    r4_unrot(sq, hd, seed, j, nthr);
    O[h * hd + j] = sq[j] / (1.f + __expf(-gate));
}


/* Full attention over an explicit row list (QSA selection) with an online softmax. Same q/k/v
 * norm/RoPE/cache write as k_moe_attn; only the keys in ROWS (< pos) are scored. The diagonal is
 * taken from this block's own k/v. */
extern "C" __global__ void k_moe_attn_rows(const float* QG, const float* KX, const float* VX,
        const float* QN, const float* KN, const float* INVF, const int* POS,
        float* KC, float* VC, const int* ROWS, int nrows, float* O, int nh, int nkv, int hd,
        int rdim, float eps, float scale) {
    const int h = blockIdx.x, j = threadIdx.x;
    const int pos = *POS, rep = nh / nkv, kv = h / rep;
    __shared__ float sq[256], skv[256], s8[8];
    const float gate = QG[(long long)h * 2 * hd + hd + j];
    float q = QG[(long long)h * 2 * hd + j];
    float k = KX[kv * hd + j], v = VX[kv * hd + j];
    q *= rsqrtf(block_sum_w(q * q, s8, j, blockDim.x >> 5) / (float)hd + eps) * QN[j];
    k *= rsqrtf(block_sum_w(k * k, s8, j, blockDim.x >> 5) / (float)hd + eps) * KN[j];
    sq[j] = q; skv[j] = k;
    __syncthreads();
    float nq = q, nk = k;
    if (j < rdim) {
        const int half = rdim >> 1, pj = (j < half) ? j : j - half;
        const float ang = (float)pos * INVF[pj];
        const float c = __cosf(ang), s = __sinf(ang);
        if (j < half) { nq = sq[j] * c - sq[j + half] * s; nk = skv[j] * c - skv[j + half] * s; }
        else          { nq = sq[j] * c + sq[j - half] * s; nk = skv[j] * c + skv[j - half] * s; }
    }
    __syncthreads();
    if (j < rdim) { sq[j] = nq; skv[j] = nk; }
    __syncthreads();
    const long long base = (long long)pos * nkv * hd + (long long)kv * hd;
    if (h % rep == 0) { KC[base + j] = skv[j]; VC[base + j] = v; }
    float m = -1e30f, l = 0.f, acc = 0.f;
    for (int r = 0; r < nrows; r++) {
        const int t = ROWS[r];
        if (t < 0 || t >= pos) continue;
        const float* kt = KC + (long long)t * nkv * hd + (long long)kv * hd;
        const float* vt = VC + (long long)t * nkv * hd + (long long)kv * hd;
        const float s = block_sum_w(sq[j] * kt[j], s8, j, blockDim.x >> 5) * scale;
        const float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
        l = l * eo + en;
        acc = __fmaf_rn(acc, eo, en * vt[j]);
        m = mn;
    }
    {
        const float s = block_sum_w(sq[j] * skv[j], s8, j, blockDim.x >> 5) * scale;
        const float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
        l = l * eo + en;
        acc = __fmaf_rn(acc, eo, en * v);
    }
    O[h * hd + j] = (acc / l) / (1.f + __expf(-gate));
}


/* ---------------- split-K GQA rot4 attention (long context) ----------------
 * Grid nkv*splits blocks. Each block has rep=nh/nkv warps, one q head each; the K/V row of the
 * KV head is dequantized by every warp (8 values/lane), the score is warp-reduced (no block sync),
 * and each split writes m/l/acc; the combine merges the splits. The diagonal is added by the last
 * split only. The q is rotated per warp; the K/V for the write/diagonal is rotated block-wide. */
static __device__ __forceinline__ void r4_rot_warp(float* v, int d, unsigned seed, int lane) {
    unsigned long long base = r4_mix((unsigned long long)seed);
    for (int k = 0; k < 8; k++) {
        const int j = lane * 8 + k;
        unsigned long long s = base;
        for (int q = 0; q < (j >> 6); q++) s = r4_mix(s);
        v[j] *= ((s >> (j & 63)) & 1ull) ? -1.f : 1.f;
    }
    __syncwarp();
    for (int h = 1; h < d; h <<= 1) {
        for (int i = lane; i < (d >> 1); i += 32) {
            const int idx = (i / h) * (h << 1) + (i % h);
            const float a = v[idx], b = v[idx + h];
            v[idx] = a + b; v[idx + h] = a - b;
        }
        __syncwarp();
    }
    const float inv = 1.f / sqrtf((float)d);
    for (int k = 0; k < 8; k++) v[lane * 8 + k] *= inv;
    __syncwarp();
}
static __device__ __forceinline__ void r4_quant_serial(const float* v, int d, unsigned char* row) {
    for (int b0 = 0; b0 < d; b0 += 32) {
        float m2 = 0.f;
        for (int i = 0; i < 32; i++) m2 = __fmaf_rn(v[b0 + i], v[b0 + i], m2);
        const float s = sqrtf(m2 * (1.f / 32.f));
        const float inv = s > 0.f ? 1.f / s : 0.f;
        const unsigned short sh = __half_as_ushort(__float2half(s));
        unsigned char* p = row + (b0 >> 5) * 14;
        p[0] = (unsigned char)(sh & 255); p[1] = (unsigned char)(sh >> 8);
        for (int g = 0; g < 4; g++) {
            unsigned acc = 0;
            for (int b = 0; b < 8; b++) acc |= (unsigned)r4_nearest(v[b0 + g * 8 + b] * inv) << (3 * b);
            p[2 + 3 * g] = (unsigned char)(acc & 255);
            p[3 + 3 * g] = (unsigned char)(acc >> 8);
            p[4 + 3 * g] = (unsigned char)(acc >> 16);
        }
    }
}
/* eight consecutive values of a rotated row (lane j0=lane*8, one 32-value block/group) */
static __device__ __forceinline__ void r4_deq8(const unsigned char* row, int j0, float* out) {
    const unsigned char* p = row + (j0 >> 5) * 14;
    const float s = h2f_bits((unsigned short)(p[0] | (p[1] << 8)));
    const int g = (j0 >> 3) & 3;
    const unsigned a = (unsigned)p[2 + 3 * g] | ((unsigned)p[3 + 3 * g] << 8) |
                       ((unsigned)p[4 + 3 * g] << 16);
    for (int k = 0; k < 8; k++) out[k] = s * R4_CENT[(a >> (3 * k)) & 7u];
}

extern "C" __global__ void k_moe_attn_rot4_kg(const float* QG, const float* KX, const float* VX,
        const float* QN, const float* KN, const float* INVF, const int* POS,
        unsigned char* KC, unsigned char* VC, float* PM, float* PL, float* PART,
        int nh, int nkv, int hd, int rdim, int lay, int splits, float eps, float scale) {
    const int blk = blockIdx.x, kv = blk / splits, sp = blk % splits;
    const int rep = nh / nkv, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = kv * rep + w, j0 = lane * 8, pos = *POS;
    const int rb = (hd >> 5) * 14;
    const unsigned seed = r4_seed(lay, kv);
    __shared__ float sq[16][256], sk[256], sv[256], s8[8];
    /* q: raw -> rms -> rope -> per-warp rotation */
    float q[8], v[8], kraw[8];
    for (int i = 0; i < 8; i++) {
        q[i] = QG[(long long)h * 2 * hd + j0 + i];
        v[i] = VX[kv * hd + j0 + i];
        kraw[i] = KX[kv * hd + j0 + i];
    }
    float qs = 0.f, ks = 0.f;
    for (int i = 0; i < 8; i++) { qs = __fmaf_rn(q[i], q[i], qs); ks = __fmaf_rn(kraw[i], kraw[i], ks); }
    for (int o = 16; o; o >>= 1) { qs += __shfl_xor(qs, o); ks += __shfl_xor(ks, o); }
    const float qn = rsqrtf(qs / (float)hd + eps), kn = rsqrtf(ks / (float)hd + eps);
    const int half = rdim >> 1, lane_pair = half >> 3;
    const float ang0 = (float)pos;
    for (int i = 0; i < 8; i++) {
        q[i] *= qn * QN[j0 + i];
        kraw[i] *= kn * KN[j0 + i];
    }
    for (int i = 0; i < 8; i++) {
        const int j = j0 + i;
        if (j < rdim) {
            const int pj = (j < half) ? j : j - half;
            const float ang = ang0 * INVF[pj], c = __cosf(ang), s = __sinf(ang);
            const float qp = __shfl_xor_sync(0xffffffffu, q[i], lane_pair);
            const float kp = __shfl_xor_sync(0xffffffffu, kraw[i], lane_pair);
            q[i] = (j < half) ? q[i] * c - qp * s : q[i] * c + qp * s;
            kraw[i] = (j < half) ? kraw[i] * c - kp * s : kraw[i] * c + kp * s;
        }
        sq[w][j] = q[i];
    }
    __syncwarp();
    r4_rot_warp(sq[w], hd, seed, lane);
    __syncwarp();
    for (int i = 0; i < 8; i++) q[i] = sq[w][j0 + i];
    /* K/V for the write and the diagonal: warp 0 of every split builds it in shared */
    if (w == 0) {
        for (int i = 0; i < 8; i++) { sk[j0 + i] = kraw[i]; sv[j0 + i] = v[i]; }
    }
    __syncthreads();
    r4_rot(sk, hd, seed, threadIdx.x, blockDim.x);
    r4_rot(sv, hd, seed, threadIdx.x, blockDim.x);
    __syncthreads();
    if (sp == 0 && threadIdx.x == 0) {
        r4_quant_serial(sk, hd, KC + (long long)pos * nkv * rb + (long long)kv * rb);
        r4_quant_serial(sv, hd, VC + (long long)pos * nkv * rb + (long long)kv * rb);
    }
    float m = -1e30f, l = 0.f, acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int chunk = (pos + splits - 1) / splits;
    const int t0 = sp * chunk, t1 = min(pos, t0 + chunk);
    for (int t = t0; t < t1; t++) {
        const unsigned char* kr = KC + (long long)t * nkv * rb + (long long)kv * rb;
        const unsigned char* vr = VC + (long long)t * nkv * rb + (long long)kv * rb;
        float kd[8], vd[8];
        r4_deq8(kr, j0, kd); r4_deq8(vr, j0, vd);
        float s = 0.f;
        for (int i = 0; i < 8; i++) s = __fmaf_rn(q[i], kd[i], s);
        for (int o = 16; o; o >>= 1) s += __shfl_xor(s, o);
        s *= scale;
        const float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
        l = l * eo + en;
        for (int i = 0; i < 8; i++) acc[i] = __fmaf_rn(acc[i], eo, en * vd[i]);
        m = mn;
    }
    if (sp == splits - 1) {                     /* the diagonal, once */
        float s = 0.f;
        for (int i = 0; i < 8; i++) s = __fmaf_rn(q[i], sk[j0 + i], s);
        for (int o = 16; o; o >>= 1) s += __shfl_xor(s, o);
        s *= scale;
        const float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
        l = l * eo + en;
        for (int i = 0; i < 8; i++) acc[i] = __fmaf_rn(acc[i], eo, en * sv[j0 + i]);
        m = mn;
    }
    const int pw = blk * rep + w;
    if (lane == 0) { PM[pw] = m; PL[pw] = l; }
    for (int i = 0; i < 8; i++) PART[(long long)pw * hd + j0 + i] = acc[i];
}

extern "C" __global__ void k_moe_attn_rot4_combine(const float* QG, const float* PM, const float* PL,
        const float* PART, float* O, int nh, int nkv, int hd, int splits, int lay) {
    const int h = blockIdx.x, j = threadIdx.x, rep = nh / nkv, kv = h / rep, w = h % rep;
    __shared__ float so[256];
    float m = -1e30f, l = 0.f, acc = 0.f;
    for (int s = 0; s < splits; s++) {
        const int pw = (kv * splits + s) * rep + w;
        const float m2 = PM[pw], l2 = PL[pw], a = PART[(long long)pw * hd + j];
        const float mn = fmaxf(m, m2), eo = __expf(m - mn), en = __expf(m2 - mn);
        acc = __fmaf_rn(acc, eo, a * en);
        l = l * eo + l2 * en;
        m = mn;
    }
    so[j] = acc / l;
    __syncthreads();
    r4_unrot(so, hd, r4_seed(lay, kv), j, blockDim.x);
    const float gate = QG[(long long)h * 2 * hd + hd + j];
    O[h * hd + j] = so[j] / (1.f + __expf(-gate));
}


/* QSA rows attention over a rot4 cache: same selection as k_moe_attn_rows, 3-bit rotated rows. */
extern "C" __global__ void k_moe_attn_rows_rot4(const float* QG, const float* KX, const float* VX,
        const float* QN, const float* KN, const float* INVF, const int* POS,
        unsigned char* KC, unsigned char* VC, const int* ROWS, int nrows, float* O,
        int nh, int nkv, int hd, int rdim, int lay, float eps, float scale) {
    const int h = blockIdx.x, j = threadIdx.x, nthr = blockDim.x;
    const int pos = *POS, rep = nh / nkv, kv = h / rep, rb = (hd >> 5) * 14;
    const unsigned seed = r4_seed(lay, kv);
    __shared__ float sq[256], skv[256], svv[256], s8[8];
    const float gate = QG[(long long)h * 2 * hd + hd + j];
    float q = QG[(long long)h * 2 * hd + j];
    float k = KX[kv * hd + j], v = VX[kv * hd + j];
    q *= rsqrtf(block_sum_w(q * q, s8, j, nthr >> 5) / (float)hd + eps) * QN[j];
    k *= rsqrtf(block_sum_w(k * k, s8, j, nthr >> 5) / (float)hd + eps) * KN[j];
    sq[j] = q; skv[j] = k; svv[j] = v;
    __syncthreads();
    float nq = q, nk = k;
    if (j < rdim) {
        const int half = rdim >> 1, pj = (j < half) ? j : j - half;
        const float ang = (float)pos * INVF[pj];
        const float c = __cosf(ang), s = __sinf(ang);
        if (j < half) { nq = sq[j] * c - sq[j + half] * s; nk = skv[j] * c - skv[j + half] * s; }
        else          { nq = sq[j] * c + sq[j - half] * s; nk = skv[j] * c + skv[j - half] * s; }
    }
    __syncthreads();
    if (j < rdim) { sq[j] = nq; skv[j] = nk; }
    __syncthreads();
    r4_rot(sq, hd, seed, j, nthr);
    r4_rot(skv, hd, seed, j, nthr);
    r4_rot(svv, hd, seed, j, nthr);
    if (h % rep == 0) {
        r4_quant(skv, hd, KC + (long long)pos * nkv * rb + (long long)kv * rb, j, nthr);
        r4_quant(svv, hd, VC + (long long)pos * nkv * rb + (long long)kv * rb, j, nthr);
    }
    float m = -1e30f, l = 0.f, acc = 0.f;
    for (int r = 0; r < nrows; r++) {
        const int t = ROWS[r];
        if (t < 0 || t >= pos) continue;
        const unsigned char* kr = KC + (long long)t * nkv * rb + (long long)kv * rb;
        const unsigned char* vr = VC + (long long)t * nkv * rb + (long long)kv * rb;
        const float s = block_sum_w(sq[j] * r4_deq(kr, j), s8, j, nthr >> 5) * scale;
        const float vj = r4_deq(vr, j);
        const float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
        l = l * eo + en;
        acc = __fmaf_rn(acc, eo, en * vj);
        m = mn;
    }
    {
        const float s = block_sum_w(sq[j] * skv[j], s8, j, nthr >> 5) * scale;
        const float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
        l = l * eo + en;
        acc = __fmaf_rn(acc, eo, en * svv[j]);
    }
    sq[j] = acc / l;
    __syncthreads();
    r4_unrot(sq, hd, seed, j, nthr);
    O[h * hd + j] = sq[j] / (1.f + __expf(-gate));
}


/* ---- batched (T-token) qwen4exp glue: grouped RMS+q8, hyper-connection mixers, PLE ---- */

/* grouped RMS norm of T rows of hc streams, with optional per-32 q8 of the result.
 * One block per (token, stream); the arithmetic is k_moe_rmsq8g's, so Y is bit-equal per row. */
extern "C" __global__ void k_moe_rmsq8gT(const float* X, const float* W, float* Y, int H, int hc, float eps,
                                         signed char* XQ, float* XS, int* XA, int T, int do_q8) {
    __shared__ float s8[8];
    const int i = blockIdx.x;
    if (i >= T * hc) return;
    const int t = i / hc, g = i - t * hc;
    const int j = threadIdx.x, warps = blockDim.x >> 5, lane = j & 31;
    const float* x = X + (long long)t * hc * H + (long long)g * H;
    float* y = Y + (long long)t * hc * H + (long long)g * H;
    float v[8]; float s = 0.f;
    for (int k = 0; k < 8; k++) {
        const int c = j * 8 + k;
        v[k] = (c < H) ? x[c] : 0.f;
        s = __fmaf_rn(v[k], v[k], s);
    }
    for (int c = 2048 + j; c < H; c += blockDim.x) { const float u = x[c]; s = __fmaf_rn(u, u, s); }
    const float r = rsqrtf(block_sum_w(s, s8, j, warps) / (float)H + eps);
    for (int k = 0; k < 8; k++) { const int c = j * 8 + k; if (c < H) y[c] = v[k] * r * W[(long long)g * H + c]; }
    for (int c = 2048 + j; c < H; c += blockDim.x) y[c] = x[c] * r * W[(long long)g * H + c];
    if (!do_q8) return;
    __syncthreads();
    const int nb = H >> 5;
    signed char* xq = XQ + (long long)i * H;
    float* xs = XS + (long long)i * nb;
    int* xa = XA + (long long)i * nb;
    for (int b = j >> 5; b < nb; b += warps) {
        const float vv = y[(long long)b * 32 + lane];
        float amax = fabsf(vv);
        for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
        const float dx = amax / 127.0f;
        const int q = (dx > 0.f) ? (int)rintf(vv / dx) : 0;
        xq[(long long)b * 32 + lane] = (signed char)q;
        int tt = q;
        for (int o = 16; o; o >>= 1) tt += __shfl_xor(tt, o);
        if (lane == 0) { xs[b] = dx; xa[b] = tt; }
    }
}

/* V[i] = silu(V[i] * s) then per-32 q8, one block per row (the mixer's low-rank output). */
extern "C" __global__ void k_moe_silu_q8T(float* V, int n, float s, signed char* XQ, float* XS, int* XA, int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int j = threadIdx.x, warps = blockDim.x >> 5, lane = j & 31;
    float* v = V + (long long)t * n;
    for (int i = j; i < n; i += blockDim.x) { const float x = v[i] * s; v[i] = x / (1.f + __expf(-x)); }
    __syncthreads();
    const int nb = n >> 5;
    signed char* xq = XQ + (long long)t * n;
    float* xs = XS + (long long)t * nb;
    int* xa = XA + (long long)t * nb;
    for (int b = j >> 5; b < nb; b += warps) {
        const float vv = v[(long long)b * 32 + lane];
        float amax = fabsf(vv);
        for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
        const float dx = amax / 127.0f;
        const int q = (dx > 0.f) ? (int)rintf(vv / dx) : 0;
        xq[(long long)b * 32 + lane] = (signed char)q;
        int tt = q;
        for (int o = 16; o; o >>= 1) tt += __shfl_xor(tt, o);
        if (lane == 0) { xs[b] = dx; xa[b] = tt; }
    }
}

/* X[t][h] = (1/hc) sum_g sigmoid(G[t][g*H+h]) * HN[t][g*H+h] */
extern "C" __global__ void k_moe_hc_mixT(const float* G, const float* HN, float* X, int hc, int H, int T) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * H) return;
    const long long t = i / H;
    const int h = (int)(i - t * H);
    const float* g = G + t * hc * H + h;
    const float* hn = HN + t * hc * H + h;
    float s = 0.f;
    for (int k = 0; k < hc; k++)
        s = __fmaf_rn(1.f / (1.f + __expf(-g[(long long)k * H])), hn[(long long)k * H], s);
    X[i] = s / (float)hc;
}

/* WR[t][g] = 2 sigmoid(INJ[t][g] * s) */
extern "C" __global__ void k_moe_hc_wrT(const float* INJ, float* WR, int hc, float s, int T) {
    const int t = blockIdx.x, g = threadIdx.x;
    if (t >= T || g >= hc) return;
    WR[(long long)t * hc + g] = 2.f / (1.f + __expf(-INJ[(long long)t * hc + g] * s));
}

/* HIN[t][g*H+h] += Y[t][h] * WR[t][g] */
extern "C" __global__ void k_moe_hc_writeT(float* HIN, const float* Y, const float* WR, int hc, int H, int T) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * hc * H) return;
    const long long t = i / ((long long)hc * H);
    const int r = (int)(i - t * hc * H), g = r / H, h = r - g * H;
    HIN[i] = __fmaf_rn(Y[t * H + h], WR[t * hc + g], HIN[i]);
}

/* the PLE branch's gate for T tokens: one block per (token, stream) */
extern "C" __global__ void k_moe_ple_gateT(const float* KEY, const float* QRY, float* GATE, int hc, int H, int T) {
    const int i = blockIdx.x;
    if (i >= T * hc) return;
    const int t = i / hc, g = i - t * hc;
    __shared__ float s8[8];
    const float* k = KEY + ((long long)t * hc + g) * H;
    const float* q = QRY + ((long long)t * hc + g) * H;
    float s = 0.f;
    for (int c = threadIdx.x; c < H; c += blockDim.x) s = __fmaf_rn(k[c], q[c], s);
    s = block_sum_w(s, s8, threadIdx.x, blockDim.x >> 5);
    if (threadIdx.x == 0) {
        const float d = s / sqrtf((float)H);
        const float sg = (d > 0.f) ? 1.f : ((d < 0.f) ? -1.f : 0.f);
        GATE[(long long)t * hc + g] = sqrtf(fmaxf(fabsf(d), 1e-6f)) * sg;
    }
}

/* GV[t][g*H+h] = sigmoid(SIG[t][g]) * VAL[t][h] */
extern "C" __global__ void k_moe_sig_bcastT(const float* SIG, const float* VAL, float* GV, int hc, int H, int T) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * hc * H) return;
    const long long t = i / ((long long)hc * H);
    const int r = (int)(i - t * hc * H), g = r / H, h = r - g * H;
    GV[i] = (1.f / (1.f + __expf(-SIG[t * hc + g]))) * VAL[t * H + h];
}

/* T-token dilated causal conv of the PLE branch: the taps are the virtual rows of cat(PREV, CUR). */
extern "C" __global__ void k_moe_ple_convT(const float* PREV, const float* CUR, const float* CW, float* Y,
                                           int C, int kw, int dil, int T) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || t >= T) return;
    const int pad = (kw - 1) * dil;
    float s = 0.f;
    for (int j = 0; j < kw; j++) {
        const int vi = pad + t - (kw - 1 - j) * dil;
        const float xv = (vi < pad) ? PREV[(long long)vi * C + c] : CUR[(long long)(vi - pad) * C + c];
        s = __fmaf_rn(xv, CW[c * kw + j], s);
    }
    Y[(long long)t * C + c] = s / (1.f + __expf(-s));
}

/* DST = the last R virtual rows of cat(PREV, CUR) */
extern "C" __global__ void k_moe_ple_pushT(const float* PREV, const float* CUR, float* DST, int R, int C, int T) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)R * C) return;
    const int r = (int)(i / C), c = (int)(i - (long long)r * C);
    const int vi = T + r;
    DST[i] = (vi < R) ? PREV[(long long)vi * C + c] : CUR[(long long)(vi - R) * C + c];
}

/* ---------------- batched rot4 QSA prefill attention ---------------- */
/* the inverse rotation within one warp: Hadamard, 1/sqrt(d), seeded signs (r4_unrot's order) */
static __device__ __forceinline__ void r4_unrot_warp(float* v, int d, unsigned seed, int lane) {
    for (int h = 1; h < d; h <<= 1) {
        for (int i = lane; i < (d >> 1); i += 32) {
            const int idx = (i / h) * (h << 1) + (i % h);
            const float a = v[idx], b = v[idx + h];
            v[idx] = a + b; v[idx + h] = a - b;
        }
        __syncwarp();
    }
    const float inv = 1.f / sqrtf((float)d);
    for (int k = 0; k < 8; k++) v[lane * 8 + k] *= inv;
    __syncwarp();
    unsigned long long base = r4_mix((unsigned long long)seed);
    for (int k = 0; k < 8; k++) {
        const int j = lane * 8 + k;
        unsigned long long s = base;
        for (int q = 0; q < (j >> 6); q++) s = r4_mix(s);
        v[j] *= ((s >> (j & 63)) & 1ull) ? -1.f : 1.f;
    }
    __syncwarp();
}

/* Write the chunk's own k/v rows (norm + RoPE + rotation + 3-bit quantisation) to the cache. */
extern "C" __global__ void k_moe_attnKV_rot4(const float* KX, const float* VX, const float* KN,
        const float* INVF, const int* POS0, unsigned char* KC, unsigned char* VC,
        int nkv, int hd, int rdim, int lay, float eps, int T, int cap) {
    const int kv = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const int pos = *POS0 + t;
    if (t >= T || pos >= cap || j >= hd) return;
    __shared__ float sk[256], sv[256], s8[8];
    const int rb = (hd >> 5) * 14;
    const unsigned seed = r4_seed(lay, kv);
    float k = KX[((long long)t * nkv + kv) * hd + j];
    const float v = VX[((long long)t * nkv + kv) * hd + j];
    k *= rsqrtf(block_sum_w(k * k, s8, j, blockDim.x >> 5) / (float)hd + eps) * KN[j];
    sk[j] = k; sv[j] = v;
    __syncthreads();
    float nk = k;
    if (j < rdim) {
        const int half = rdim >> 1, pj = (j < half) ? j : j - half;
        const float ang = (float)pos * INVF[pj], c = __cosf(ang), s = __sinf(ang);
        nk = (j < half) ? sk[j] * c - sk[j + half] * s : sk[j] * c + sk[j - half] * s;
    }
    __syncthreads();
    if (j < rdim) sk[j] = nk;
    __syncthreads();
    r4_rot(sk, hd, seed, j, blockDim.x);
    r4_rot(sv, hd, seed, j, blockDim.x);
    r4_quant(sk, hd, KC + (long long)pos * nkv * rb + (long long)kv * rb, j, blockDim.x);
    r4_quant(sv, hd, VC + (long long)pos * nkv * rb + (long long)kv * rb, j, blockDim.x);
}

/* T-token QSA rows attention over the rot4 cache. One block per (token, kv head); the block's
 * rep=nh/nkv warps each own one q head. ROWS/NR select the keys < pos (NR=0: every position < pos);
 * the self token is added from the block's full-precision rotated k/v, exactly as the token kernel
 * does. K/V rows are dequantised once per 8-row tile into shared, so the q heads share the reads. */
#define MOE_ATTN_RT 8
extern "C" __global__ void k_moe_attn_rows_rot4T(const float* QG, const float* KX, const float* VX,
        const float* QN, const float* KN, const float* INVF, const int* POS0,
        const unsigned char* KC, const unsigned char* VC,
        const int* ROWS, const int* NR, float* O, int nh, int nkv, int hd, int rdim,
        int lay, int T, int rmax, float eps, float scale) {
    const int kv = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    if (t >= T) return;
    const int rep = nh / nkv, lane = j & 31, w = j >> 5;
    if (rep > 16 || hd != 256) return;
    const int pos = *POS0 + t, h = kv * rep + w, j0 = lane * 8;
    const int rb = (hd >> 5) * 14;
    const unsigned seed = r4_seed(lay, kv);
    __shared__ float sq[16][256], skc[256], svc[256], sk[MOE_ATTN_RT][256], sv[MOE_ATTN_RT][256], s8[16];
    __shared__ int svalid[MOE_ATTN_RT];
    /* the self token's exact k/v: norm, RoPE, rotation (the diagonal is not taken from the 3-bit cache) */
    float k = 0.f, v = 0.f;
    if (j < hd) {
        k = KX[((long long)t * nkv + kv) * hd + j];
        v = VX[((long long)t * nkv + kv) * hd + j];
    }
    const float ss = block_sum_w(k * k, s8, j, blockDim.x >> 5);
    if (j < hd) {
        k *= rsqrtf(ss / (float)hd + eps) * KN[j];
        skc[j] = k; svc[j] = v;
    }
    __syncthreads();
    float nk = k;
    if (j < rdim) {
        const int half = rdim >> 1, pj = (j < half) ? j : j - half;
        const float ang = (float)pos * INVF[pj], c = __cosf(ang), s = __sinf(ang);
        nk = (j < half) ? skc[j] * c - skc[j + half] * s : skc[j] * c + skc[j - half] * s;
    }
    __syncthreads();
    if (j < rdim) skc[j] = nk;
    __syncthreads();
    r4_rot(skc, hd, seed, j, blockDim.x);
    r4_rot(svc, hd, seed, j, blockDim.x);
    /* q: read, RMS, RoPE, rotation (warp-local: hd=256 is 32 lanes x 8 values) */
    const int active = (w < rep);
    float q[8], gate[8];
    if (active) {
        for (int i = 0; i < 8; i++) {
            q[i] = QG[((long long)t * nh + h) * 2 * hd + j0 + i];
            gate[i] = QG[((long long)t * nh + h) * 2 * hd + hd + j0 + i];
        }
        float qs = 0.f;
        for (int i = 0; i < 8; i++) qs = __fmaf_rn(q[i], q[i], qs);
        for (int o = 16; o; o >>= 1) qs += __shfl_xor(qs, o);
        const float qn = rsqrtf(qs / (float)hd + eps);
        const int half = rdim >> 1, lane_pair = half >> 3;
        for (int i = 0; i < 8; i++) q[i] *= qn * QN[j0 + i];
        for (int i = 0; i < 8; i++) {
            const int jj = j0 + i;
            if (jj < rdim) {
                const int pj = (jj < half) ? jj : jj - half;
                const float ang = (float)pos * INVF[pj], c = __cosf(ang), s = __sinf(ang);
                const float qp = __shfl_xor_sync(0xffffffffu, q[i], lane_pair);
                q[i] = (jj < half) ? q[i] * c - qp * s : q[i] * c + qp * s;
            }
            sq[w][jj] = q[i];
        }
        __syncwarp();
        r4_rot_warp(sq[w], hd, seed, lane);
        __syncwarp();
        for (int i = 0; i < 8; i++) q[i] = sq[w][j0 + i];
    }
    const int nrows = NR[t];
    float m = -1e30f, l = 0.f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (nrows > 0 || pos > 0) {
        for (int base = 0; ; base += MOE_ATTN_RT) {
            const int r = threadIdx.x >> 5, rr = base + r;
            if (r < MOE_ATTN_RT) {
                int src = -1;
                if (nrows > 0) { if (rr < nrows) src = ROWS[(long long)t * rmax + rr]; }
                else if (rr < pos) src = rr;
                float kd[8], vd[8];
                if (src >= pos) src = -1;             /* the self token is the exact diagonal */
                svalid[r] = (src >= 0) ? 1 : 0;
                if (src >= 0) {
                    r4_deq8(KC + (long long)src * nkv * rb + (long long)kv * rb, j0, kd);
                    r4_deq8(VC + (long long)src * nkv * rb + (long long)kv * rb, j0, vd);
                } else {
                    for (int i = 0; i < 8; i++) { kd[i] = 0.f; vd[i] = 0.f; }
                }
                for (int i = 0; i < 8; i++) { sk[r][j0 + i] = kd[i]; sv[r][j0 + i] = vd[i]; }
            }
            __syncthreads();
            if (active) {
                for (int r2 = 0; r2 < MOE_ATTN_RT; r2++) {
                    const int valid = svalid[r2];
                    float s = 0.f;
                    for (int i = 0; i < 8; i++) s = __fmaf_rn(q[i], sk[r2][j0 + i], s);
                    for (int o = 16; o; o >>= 1) s += __shfl_xor(s, o);
                    s = valid ? s * scale : -1e30f;
                    const float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
                    l = l * eo + en;
                    for (int i = 0; i < 8; i++) acc[i] = __fmaf_rn(acc[i], eo, en * sv[r2][j0 + i]);
                    m = mn;
                }
            }
            __syncthreads();
            const int done = (nrows > 0) ? (base + MOE_ATTN_RT >= nrows) : (base + MOE_ATTN_RT >= pos);
            if (done) break;
        }
    }
    if (active) {                              /* the diagonal from the exact rotated k/v */
        float s = 0.f;
        for (int i = 0; i < 8; i++) s = __fmaf_rn(q[i], skc[j0 + i], s);
        for (int o = 16; o; o >>= 1) s += __shfl_xor(s, o);
        s *= scale;
        const float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
        l = l * eo + en;
        for (int i = 0; i < 8; i++) acc[i] = __fmaf_rn(acc[i], eo, en * svc[j0 + i]);
        for (int i = 0; i < 8; i++) sq[w][j0 + i] = acc[i] / l;
        __syncwarp();
        r4_unrot_warp(sq[w], hd, seed, lane);
        for (int i = 0; i < 8; i++)
            O[((long long)t * nh + h) * hd + j0 + i] = sq[w][j0 + i] / (1.f + __expf(-gate[i]));
    }
}

extern "C" __global__ void k_moe_gdn(const float* QKV, const float* Z, const float* B, const float* A,
                                     const float* CW, float* PREV, int kw, const float* SSMA,
                                     const float* DTB, const float* NORM, float* S, float* O,
                                     int nk, int nv, int dk, int dv, int C, float eps) {
    const int h = blockIdx.x, j = threadIdx.x;
    const int gk = h % nk;
    __shared__ float sq[128], sk[128], sv[128], s2[2], s3[4];
    const int cq = gk * dk + j, ck = nk * dk + gk * dk + j, cv = 2 * nk * dk + h * dv + j;
    float q = gdn_conv(PREV, QKV, CW, kw, cq, C);
    float k = gdn_conv(PREV, QKV, CW, kw, ck, C);
    float v = gdn_conv(PREV, QKV, CW, kw, cv, C);
    if (j == 0) {
        const float b = B[h];
        const float x = A[h] + DTB[h];
        const float sp = x > 20.f ? x : log1pf(__expf(x));
        s2[0] = 1.f / (1.f + __expf(-b));           /* beta */
        s2[1] = SSMA[h] * sp;                       /* g = ssm_a * softplus(a + dt_bias) */
    }
    const float qn = block_sum(q * q, s3, j), kn = block_sum(k * k, s3, j);
    q *= rsqrtf(qn + 1e-6f) / sqrtf((float)dk);
    k *= rsqrtf(kn + 1e-6f);
    sq[j] = q; sk[j] = k; sv[j] = v;
    __syncthreads();
    const float beta = s2[0], g = s2[1];
    const float gexp = __expf(g);
    float* Sh = S + (long long)h * dk * dv;
    float mem = 0.f;
    for (int r = 0; r < dk; r++) mem = __fmaf_rn(Sh[r * dv + j] * gexp, sk[r], mem);
    const float dlt = (sv[j] - mem) * beta;
    float out = 0.f;
    for (int r = 0; r < dk; r++) {
        const float s = __fmaf_rn(Sh[r * dv + j], gexp, sk[r] * dlt);
        Sh[r * dv + j] = s;
        out = __fmaf_rn(s, sq[r], out);
    }
    const float on = block_sum(out * out, s3, j);
    const float z = Z[h * dv + j];
    out = out * rsqrtf(on / (float)dv + eps) * NORM[j] * (z / (1.f + __expf(-z)));
    O[h * dv + j] = out;
    /* the previous rows: shift, append this token's channels. q/k channels are shared by two V
       heads, so only the first (h == gk) shifts them; v channels belong to one head. */
    float* p = PREV;
    if (h == gk) {
        for (int t = 0; t < kw - 2; t++) p[t * C + cq] = p[(t + 1) * C + cq];
        if (kw > 1) p[(kw - 2) * C + cq] = QKV[cq];
        for (int t = 0; t < kw - 2; t++) p[t * C + ck] = p[(t + 1) * C + ck];
        if (kw > 1) p[(kw - 2) * C + ck] = QKV[ck];
    }
    for (int t = 0; t < kw - 2; t++) p[t * C + cv] = p[(t + 1) * C + cv];
    if (kw > 1) p[(kw - 2) * C + cv] = QKV[cv];
}

/* Q4_K / Q5_K row x int8 activation by integer dot: Y[r] = sum_c W[r, c] X[c].
 * ty: 12 = Q4_K (144-byte superblock, q 0..15), 13 = Q5_K (176 bytes, q 0..31). */
extern "C" __global__ void k_moe_mv4k(int ty, const u8* W, int rows, int cols, const signed char* XQ,
                                      const float* XS, const int* XA, float* Y) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const long long rb = moe_rb(ty, cols);
    const float a = moe_row_dot(ty, W + (long long)row * rb, cols >> 5, XQ, XS, XA, lane);
    if (lane == 0) Y[row] = a;
}

/* Routed experts' gate and up for one token, all in one launch: H[e*Fd + r] = silu(gate) * up.
 * IDX: the n_used expert indices; gate and up share the type and the column count K. */
extern "C" __global__ void k_moe_gate_up(int ty, const u8* Wg, const u8* Wu, const int* IDX, int nu, int Fd, int K,
                                         const signed char* XQ, const float* XS, const int* XA, float* H) {
    const int bid = blockIdx.x, lane = threadIdx.x;
    const int e = bid / Fd, row = bid % Fd;
    if (e >= nu) return;
    const long long rb = moe_rb(ty, K);
    const long long eb = rb * Fd;
    const u8* rg = Wg + (long long)IDX[e] * eb + (long long)row * rb;
    const u8* ru = Wu + (long long)IDX[e] * eb + (long long)row * rb;
    const float g = moe_row_dot(ty, rg, K >> 5, XQ, XS, XA, lane);
    const float u = moe_row_dot(ty, ru, K >> 5, XQ, XS, XA, lane);
    if (lane == 0) H[bid] = (g / (1.f + expf(-g))) * u;
}

/* Routed experts' down for one token, combined: Y[r] = sum_e TOP[e] * (Wd[IDX[e]] row r) . h_e.
 * HQ/HS/HA: h_e quantized per 32 values (Fd/32 blocks per expert). */
extern "C" __global__ void k_moe_down(int ty, const u8* Wd, const int* IDX, int nu, int K, int Fd,
                                      const signed char* HQ, const float* HS, const int* HA, const float* TOP,
                                      float* Y) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= K) return;
    const long long rb = moe_rb(ty, Fd);
    const long long eb = rb * K;
    const int nb = Fd >> 5;
    float total = 0.f;
    for (int e = 0; e < nu; e++) {
        const u8* r = Wd + (long long)IDX[e] * eb + (long long)row * rb;
        const float a = moe_row_dot(ty, r, nb, HQ + (long long)e * Fd, HS + e * nb, HA + e * nb, lane);
        total = __fmaf_rn(TOP[e], a, total);
    }
    if (lane == 0) Y[row] = total;
}


/* ---- glue: RMS norm, residual add, silu*up, F32 GEMV, softmax+top-k ---- */
extern "C" __global__ void k_moe_rms(const float* X, const float* W, float* Y, int n, float eps) {
    __shared__ float s8[8];
    const int j = threadIdx.x;
    float v[8];
    float s = 0.f;
    for (int i = 0; i < 8; i++) { const int k = j * 8 + i; v[i] = (k < n) ? X[k] : 0.f; s = __fmaf_rn(v[i], v[i], s); }
    for (int k = 2048 + j; k < n; k += blockDim.x) { const float u = X[k]; s = __fmaf_rn(u, u, s); }
    s = block_sum8(s, s8, j);
    const float r = rsqrtf(s / (float)n + eps);
    for (int i = 0; i < 8; i++) { const int k = j * 8 + i; if (k < n) Y[k] = v[i] * r * W[k]; }
    for (int k = 2048 + j; k < n; k += blockDim.x) Y[k] = X[k] * r * W[k];
}

extern "C" __global__ void k_moe_addscale(const float* A, const float* B, float* Y, int n, float s) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) Y[k] = __fmaf_rn(s, B[k], A[k]);
}

extern "C" __global__ void k_moe_silu_mul(const float* G, const float* U, float* Y, int n) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) { const float g = G[k]; Y[k] = g / (1.f + __expf(-g)) * U[k]; }
}

/* DeepSeek SwiGLU clamp: gate <= limit, up in [-limit, limit]; limit <= 0 is the plain form. */
extern "C" __global__ void k_moe_silu_mul_clamp(const float* G, const float* U, float* Y, int n,
                                                float limit) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    float g = G[k], u = U[k];
    if (limit > 0.f) { g = fminf(g, limit); u = fmaxf(fminf(u, limit), -limit); }
    Y[k] = g / (1.f + __expf(-g)) * u;
}

extern "C" __global__ void k_moe_f32mv(const float* W, int rows, int cols, const float* X, float* Y) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const float* r = W + (long long)row * cols;
    float a = 0.f;
    for (int c = lane; c < cols; c += 32) a = __fmaf_rn(r[c], X[c], a);
    for (int o = 16; o; o >>= 1) a += __shfl_down(a, o, 32);
    if (lane == 0) Y[row] = a;
}

/* F16 (type 1) and BF16 (type 30) GEMV, one warp per row: Y[r] = sum_c W[r,c] * X[c] with the weights in
 * half / bfloat16 and the activation in float. Used by files whose ssm_beta/alpha (and the MTP routers)
 * are not quantized. Every conversion is exact, so the result is the fp32 dot of the exact weights. */
extern "C" __global__ void k_moe_f16mv(const u8* W, int rows, int cols, const float* X, float* Y) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const unsigned short* r = (const unsigned short*)(W + (long long)row * ((long long)cols * 2));
    float a = 0.f;
    for (int c = lane; c < cols; c += 32) a = __fmaf_rn(h2f_bits(r[c]), X[c], a);
    for (int o = 16; o; o >>= 1) a += __shfl_down(a, o, 32);
    if (lane == 0) Y[row] = a;
}

extern "C" __global__ void k_moe_bf16mv(const u8* W, int rows, int cols, const float* X, float* Y) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const unsigned short* r = (const unsigned short*)(W + (long long)row * ((long long)cols * 2));
    float a = 0.f;
    for (int c = lane; c < cols; c += 32)
        a = __fmaf_rn(__int_as_float((int)((unsigned int)r[c] << 16)), X[c], a);
    for (int o = 16; o; o >>= 1) a += __shfl_down(a, o, 32);
    if (lane == 0) Y[row] = a;
}

/* Batched F32 row dot: one warp per (row, token), the same lane-strided sum and warp tree as f32mv, so it
 * is bit-identical to calling f32mv once per token - but one launch covers the whole chunk and the cost
 * scales with rows instead of a single warp sweeping every token (the router and the shared-expert gate
 * are exactly this shape: few rows, many columns). */
extern "C" __global__ void k_moe_f32mvT(const float* W, int rows, int cols, const float* X, float* Y,
                                        int T, int ldy) {
    const int r = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    if (r >= rows || t >= T) return;
    const float* w = W + (long long)r * cols;
    const float* x = X + (long long)t * cols;
    float a = 0.f;
    for (int c = lane; c < cols; c += 32) a = __fmaf_rn(w[c], x[c], a);
    for (int o = 16; o; o >>= 1) a += __shfl_down(a, o, 32);
    if (lane == 0) Y[(long long)t * ldy + r] = a;
}

/* softmax over n, then the K largest (by value, lowest index on a tie), renormalized */
extern "C" __global__ void k_moe_topk(const float* L, int n, int K, int* IDX, float* Wt) {
    __shared__ float s[256];
    const int j = threadIdx.x;
    s[j] = L[j];
    __syncthreads();
    if (j != 0) return;
    float mx = s[0];
    for (int i = 1; i < n; i++) mx = fmaxf(mx, s[i]);
    float sum = 0.f;
    for (int i = 0; i < n; i++) { s[i] = __expf(s[i] - mx); sum += s[i]; }
    for (int i = 0; i < n; i++) s[i] /= sum;
    float tot = 0.f;
    for (int t = 0; t < K; t++) {
        int bi = -1; float bv = -1.f;
        for (int i = 0; i < n; i++) if (s[i] > bv) { bv = s[i]; bi = i; }
        IDX[t] = bi; Wt[t] = bv; tot += bv; s[bi] = -1.f;
    }
    for (int t = 0; t < K; t++) Wt[t] /= tot;
}

extern "C" __global__ void k_moe_addgated(const float* A, const float* B, const float* SG, float* Y, int n) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) Y[k] = __fmaf_rn(1.f / (1.f + __expf(-SG[0])), B[k], A[k]);
}

/* The same softmax + top-K as k_moe_topk (which is one thread: 65 us per call on the 6700 XT, 40 calls a
 * token), with every pick a block-wide max. Ties go to the lowest index, as the serial scan's `s[i] > bv`
 * does, and the weights are normalised by the picks' sum, so IDX/Wt are bit-identical to the serial kernel.
 * n <= 256, K <= 32. */
extern "C" __global__ void k_moe_topk_par(const float* L, int n, int K, int* IDX, float* Wt) {
    __shared__ float s[256], red[8], val[32], ssum;
    __shared__ int bi;
    const int j = threadIdx.x, warps = blockDim.x >> 5;
    const float x = (j < n) ? L[j] : -1e30f;
    const float mx = block_max_w(x, red, j, warps);
    s[j] = (j < n) ? __expf(x - mx) : 0.f;
    __syncthreads();
    /* the softmax denominator is summed sequentially in one thread (n <= 256 adds), so the divisions
       are the serial kernel's own and the weights come out bit-identical, not merely equal */
    if (j == 0) {
        float t = 0.f;
        for (int i = 0; i < n; i++) t += s[i];
        ssum = t;
    }
    __syncthreads();
    s[j] = (j < n) ? (s[j] / ssum) : -1.f;
    __syncthreads();
    for (int k = 0; k < K; k++) {
        const float c = s[j];
        const float m = block_max_w(c, red, j, warps);
        if (j == 0) bi = n;
        __syncthreads();
        if (c == m) atomicMin(&bi, j);
        __syncthreads();
        if (j == 0) { IDX[k] = bi; val[k] = m; }
        if (j == bi) s[j] = -1.f;
        __syncthreads();
    }
    if (j == 0) {
        float tk = 0.f;
        for (int k = 0; k < K; k++) tk += val[k];
        for (int k = 0; k < K; k++) Wt[k] = (tk > 0.f) ? (val[k] / tk) : 0.f;
    }
}

/* ---- qwen4exp glue: hyper-connection mixers over hc streams of H, PLE branch, gated GDN ---- */
/* X[h] = (1/hc) sum_g sigmoid(G[g*H + h]) * HN[g*H + h]   (the mixer's branch input) */
extern "C" __global__ void k_moe_hc_mix(const float* G, const float* HN, float* X, int hc, int H) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    float s = 0.f;
    for (int g = 0; g < hc; g++) {
        const float gv = G[(long long)g * H + h];
        s = __fmaf_rn(1.f / (1.f + __expf(-gv)), HN[(long long)g * H + h], s);
    }
    X[h] = s / (float)hc;
}

/* WR[g] = 2 sigmoid(inj[g] * s), s = 1/hc: the residual write gates of a mixer */
extern "C" __global__ void k_moe_hc_wr(const float* INJ, float* WR, int hc, float s) {
    const int g = threadIdx.x;
    if (g < hc) WR[g] = 2.f / (1.f + __expf(-INJ[g] * s));
}

/* HIN[g*H + h] += Y[h] * WR[g]: the gated residual of a mixer (hin is the pre-mixer h) */
extern "C" __global__ void k_moe_hc_write(float* HIN, const float* Y, const float* WR, int hc, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * H) return;
    const int g = i / H, h = i % H;
    HIN[i] = __fmaf_rn(Y[h], WR[g], HIN[i]);
}

/* V[i] = silu(V[i] * s): the mixer's low-rank branch, scaled by 1/hc before the SiLU */
extern "C" __global__ void k_moe_silu_scale(float* V, int n, float s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = V[i] * s;
    V[i] = x / (1.f + __expf(-x));
}

/* hc grouped RMS norms (one block per stream) with the per-32 q8 quantisation of the result fused in:
 * the 5 launches of rms x hc + q8 as one. The arithmetic is k_moe_rms's per stream and k_moe_q8's per
 * block, in the same order, so Y / XQ / XS / XA are the same bits. */
extern "C" __global__ void k_moe_rmsq8g(const float* X, const float* W, float* Y, int H, int hc, float eps,
                                        signed char* XQ, float* XS, int* XA) {
    __shared__ float s8[8];
    const int g = blockIdx.x, j = threadIdx.x, warps = blockDim.x >> 5, lane = j & 31;
    const float* x = X + (long long)g * H;
    float* y = Y + (long long)g * H;
    /* k_moe_rms's own partition and sum order: v[8] holds values 8j..8j+7, the tail strides the block */
    float v[8];
    float s = 0.f;
    for (int i = 0; i < 8; i++) {
        const int k = j * 8 + i;
        v[i] = (k < H) ? x[k] : 0.f;
        s = __fmaf_rn(v[i], v[i], s);
    }
    for (int k = 2048 + j; k < H; k += blockDim.x) { const float u = x[k]; s = __fmaf_rn(u, u, s); }
    const float r = rsqrtf(block_sum_w(s, s8, j, warps) / (float)H + eps);
    for (int i = 0; i < 8; i++) { const int k = j * 8 + i; if (k < H) y[k] = v[i] * r * W[(long long)g * H + k]; }
    for (int k = 2048 + j; k < H; k += blockDim.x) y[k] = x[k] * r * W[(long long)g * H + k];
    __syncthreads();
    const int nb = H >> 5;
    for (int b = j >> 5; b < nb; b += warps) {
        const float v = y[(long long)b * 32 + lane];
        float amax = fabsf(v);
        for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
        const float dx = amax / 127.0f;
        const int q = (dx > 0.f) ? (int)rintf(v / dx) : 0;
        XQ[(long long)g * H + (long long)b * 32 + lane] = (signed char)q;
        int t = q;
        for (int o = 16; o; o >>= 1) t += __shfl_xor(t, o);
        if (lane == 0) { XS[(long long)g * nb + b] = dx; XA[(long long)g * nb + b] = t; }
    }
}

/* V[i] = silu(V[i] * s) followed by the per-32 q8 quantisation (the mixer's low-rank output) */
extern "C" __global__ void k_moe_silu_q8(float* V, int n, float s, signed char* XQ, float* XS, int* XA) {
    const int j = threadIdx.x, warps = blockDim.x >> 5, lane = j & 31;
    for (int i = j; i < n; i += blockDim.x) {
        const float x = V[i] * s;
        V[i] = x / (1.f + __expf(-x));
    }
    __syncthreads();
    const int nb = n >> 5;
    for (int b = j >> 5; b < nb; b += warps) {
        const float v = V[(long long)b * 32 + lane];
        float amax = fabsf(v);
        for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
        const float dx = amax / 127.0f;
        const int q = (dx > 0.f) ? (int)rintf(v / dx) : 0;
        XQ[(long long)b * 32 + lane] = (signed char)q;
        int t = q;
        for (int o = 16; o; o >>= 1) t += __shfl_xor(t, o);
        if (lane == 0) { XS[b] = dx; XA[b] = t; }
    }
}

/* GATE[g] = sqrt(max(|d|, 1e-6)) * sign(d), d = (KEY[g] . QRY[g]) / sqrt(H): the PLE branch's gate */
extern "C" __global__ void k_moe_ple_gate(const float* KEY, const float* QRY, float* GATE, int hc, int H) {
    const int g = blockIdx.x, j = threadIdx.x;
    __shared__ float s8[8];
    const float* k = KEY + (long long)g * H;
    const float* q = QRY + (long long)g * H;
    float s = 0.f;
    for (int i = j; i < H; i += blockDim.x) s = __fmaf_rn(k[i], q[i], s);
    s = block_sum_w(s, s8, j, blockDim.x >> 5);
    if (j == 0) {
        const float d = s / sqrtf((float)H);
        const float sg = (d > 0.f) ? 1.f : ((d < 0.f) ? -1.f : 0.f);
        GATE[g] = sqrtf(fmaxf(fabsf(d), 1e-6f)) * sg;
    }
}

/* GV[g*H + h] = sigmoid(SIG[g]) * VAL[h]: the gated PLE value broadcast over the streams */
extern "C" __global__ void k_moe_sig_bcast(const float* SIG, const float* VAL, float* GV, int hc, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * H) return;
    const int g = i / H;
    GV[i] = (1.f / (1.f + __expf(-SIG[g]))) * VAL[i % H];
}

/* one token's dilated causal conv1d of the PLE branch: Y[c] = silu(sum_j w_j x_j) with the taps at lags
   (kw-1-j)*dil before the token: the old rows j*dil of PREV for j < kw-1 and the current row for j = kw-1.
   The reference's cat([prev, cur]) with dilation kw-1 reads exactly these (its batch form too). */
extern "C" __global__ void k_moe_ple_conv(const float* PREV, const float* CUR, const float* CW, float* Y,
                                          int C, int kw, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s = 0.f;
    for (int j = 0; j < kw; j++) {
        const float xv = (j < kw - 1) ? PREV[(long long)(j * dil) * C + c] : CUR[c];
        s = __fmaf_rn(xv, CW[c * kw + j], s);
    }
    Y[c] = s / (1.f + __expf(-s));
}

/* DST = PREV shifted up one row with CUR appended (two buffers: no in-place race) */
extern "C" __global__ void k_moe_ple_push(const float* PREV, const float* CUR, float* DST, int R, int C) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * C) return;
    const int r = i / C;
    DST[i] = (r + 1 < R) ? PREV[(long long)(r + 1) * C + (i % C)] : CUR[i % C];
}

/* routed expert id -> its slot in the layer's resident set (-1: not resident). A miss gets slot 0
 * (a harmless read) and weight 0, so its contribution vanishes without a branch in the hot kernels. */
/* route + the position of every (token, pick) in the slot-sorted pair list: the slab MoE's
 * combine then walks only a token's own nk pairs instead of scanning all np. */
extern "C" __global__ void k_moe_route_list(const int* IDX, const int* SLOT, const float* WT, int nk, int T,
                                            int* PSLOT, int* PTOK, float* PWT, int ns,
                                            int* SSTART, int* SLEN, int* TLIST) {
    __shared__ int cnt[1024], cur[1024];
    const int tid = threadIdx.x, bd = blockDim.x;
    const int np = nk * T;
    if (ns < 1) ns = 1;
    if (ns > 1024) ns = 1024;
    for (int i = tid; i < ns; i += bd) cnt[i] = 0;
    __syncthreads();
    for (int q = tid; q < np; q += bd) {
        int s = SLOT[IDX[q]];
        s = (s >= 0 && s < ns) ? s : 0;
        atomicAdd(&cnt[s], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < ns; i++) {
            const int c = cnt[i];
            cur[i] = acc; SSTART[i] = acc; SLEN[i] = c;
            acc += c;
        }
        SSTART[ns] = acc;
    }
    __syncthreads();
    for (int q = tid; q < np; q += bd) {
        int s = SLOT[IDX[q]];
        const int ok = (s >= 0 && s < ns);
        if (!ok) s = 0;
        const int pos = atomicAdd(&cur[s], 1);
        PSLOT[pos] = s;
        PTOK[pos] = q / nk;
        PWT[pos] = ok ? WT[q] : 0.f;
        TLIST[q] = pos;
    }
}

/* y[t][r] = sum_j WT[TLIST[t*nk+j]] * PARTS[TLIST[t*nk+j]*K + r]; one block per token.
 * The token's nk picks are summed in ascending slot (= expert id) order, the same order the
 * chunk combine uses, so the slab path is bit-equal to the chunk path. */
/* Big-T GEMM for every type moe_block_acc decodes: one warp per (row, 8-token tile), so the
 * weight row is read once for 8 tokens and eight outputs are reduced per warp. Grid is
 * (ceil(rows/8), ceil(T/8)); the per-token sum order and reduction are mv4k's, so it is
 * bit-equal to the per-token path. */
/* Big-T F16 GEMM: one warp per (row, 8-token tile), same lane-strided fma and reduction as
 * k_moe_f16mv, so it is bit-equal to the per-token path. */
extern "C" __global__ void k_moe_gemmF16B(const u8* W, int rows, int cols, const float* X,
                                          float* Y, int T, int ldy) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t0 = blockIdx.y * 8, lane = threadIdx.x & 31;
    if (r >= rows || t0 >= T) return;
    const int nt = min(8, T - t0);
    const u8* row = W + (long long)r * cols * 2;
    float acc[8];
    for (int i = 0; i < nt; i++) acc[i] = 0.f;
    for (int c = lane; c < cols; c += 32) {
        const float wv = h2f_bits((unsigned short)(row[2 * c] | (row[2 * c + 1] << 8)));
        for (int i = 0; i < nt; i++)
            acc[i] = __fmaf_rn(wv, X[(long long)(t0 + i) * cols + c], acc[i]);
    }
    for (int i = 0; i < nt; i++) {
        float a = acc[i];
        for (int off = 16; off; off >>= 1) a += __shfl_down(a, off, 32);
        if (lane == 0) Y[(long long)(t0 + i) * ldy + r] = a;
    }
}

/* Big-T BF16 GEMM, the same 8-token warp shape as gemmF16B; bit-equal to k_moe_bf16mv. */
extern "C" __global__ void k_moe_gemmBF16B(const u8* W, int rows, int cols, const float* X,
                                           float* Y, int T, int ldy) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t0 = blockIdx.y * 8, lane = threadIdx.x & 31;
    if (r >= rows || t0 >= T) return;
    const int nt = min(8, T - t0);
    const unsigned short* row = (const unsigned short*)(W + (long long)r * cols * 2);
    float acc[8];
    for (int i = 0; i < nt; i++) acc[i] = 0.f;
    for (int c = lane; c < cols; c += 32) {
        const float wv = __int_as_float((int)((unsigned int)row[c] << 16));
        for (int i = 0; i < nt; i++)
            acc[i] = __fmaf_rn(wv, X[(long long)(t0 + i) * cols + c], acc[i]);
    }
    for (int i = 0; i < nt; i++) {
        float a = acc[i];
        for (int off = 16; off; off >>= 1) a += __shfl_down(a, off, 32);
        if (lane == 0) Y[(long long)(t0 + i) * ldy + r] = a;
    }
}

extern "C" __global__ void k_moe_gemmKB(int ty, const u8* W, int rows, int cols,
        const signed char* XQ, const float* XS, const int* XA, float* Y, int T, int ldy) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int t0 = blockIdx.y * 8, lane = threadIdx.x & 31;
    if (r >= rows || t0 >= T) return;
    const int nt = min(8, T - t0);
    const long long rb = moe_rb(ty, cols);
    const u8* row = W + (long long)r * rb;
    const int nb = cols >> 5;
    float acc[8];
    for (int i = 0; i < nt; i++) acc[i] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        for (int i = 0; i < nt; i++) {
            const int t = t0 + i;
            acc[i] = moe_block_acc(ty, row, b, XQ + (long long)t * cols,
                                   XS + (long long)t * nb, XA + (long long)t * nb, acc[i], rb);
        }
    }
    for (int i = 0; i < nt; i++) {
        float a = acc[i];
        for (int off = 16; off; off >>= 1) a += __shfl_down(a, off, 32);
        if (lane == 0) Y[(long long)(t0 + i) * ldy + r] = a;
    }
}

/* Decode one 32-value q8 block of a Q4_K/Q5_K/Q6_K/Q8_0 row into eight int8 words plus the
 * block's scales, once for the whole 32-token tile. kind 0: v = fa*S - corr*xa[b] (Q4_K/Q5_K);
 * kind 1: v = fd*(fa*S0 + fb*S1) (Q6_K); kind 2: acc = fma(fa*xs, S, acc) (Q8_0). */
static __device__ __forceinline__ void moe_kdecode32(int ty, const u8* r, int b, int* q4,
                                                     float& fa, float& fb, float& fd, float& corr,
                                                     int& kind) {
    if (ty == 8) {
        const u8* qb = r + (long long)b * 34;
        fd = h2f_bits((unsigned short)(qb[0] | (qb[1] << 8)));
        for (int i = 0; i < 8; i++) q4[i] = *(const int*)(qb + 2 + 4 * i);
        fa = fd; fb = 0.f; corr = 0.f; kind = 2;
        return;
    }
    if (ty == 14) {
        const u8* sb = r + (long long)(b >> 3) * 210;
        const int n = (b & 7) >> 2, p = b & 3;
        const u8* ql = sb + 64 * n;
        const u8* qh = sb + 128 + 32 * n;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int v4 = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const int v = 4 * i + k;
                const int lo = (p & 1) ? ql[32 + v] : ql[v];
                const int q = ((p & 2) ? (lo >> 4) : (lo & 15)) | (((qh[v] >> (2 * p)) & 3) << 4);
                v4 |= ((q - 32) & 0xFF) << (8 * k);
            }
            q4[i] = v4;
        }
        fd = h2f_bits((unsigned short)(sb[208] | (sb[209] << 8)));
        fa = (float)(int)(signed char)sb[192 + 8 * n + 2 * p];
        fb = (float)(int)(signed char)sb[192 + 8 * n + 2 * p + 1];
        corr = 0.f; kind = 1;
        return;
    }
    const int j = b & 7;
    const u8* sb = r + (long long)(b >> 3) * ((ty == 12) ? 144 : 176);
    const int k = j & 3, u = j >> 2;
    const int x = sb[4 + k], y = sb[4 + k + 4], z = sb[4 + k + 8];
    const int sc = ((u ? z : x) & 15) | ((x >> (2 * u)) & 48);
    const int mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
    const u8* qs = sb + ((ty == 12) ? 16 : 48) + 32 * (j >> 1);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int n4 = 4 * i;
        const int wd = *(const int*)(qs + n4);
        const int lo4 = (j & 1) ? ((wd >> 4) & 0x0F0F0F0F) : (wd & 0x0F0F0F0F);
        int v4 = lo4;
        if (ty != 12) {
            const int hb = *(const int*)(sb + 16 + n4);
            v4 |= ((hb >> j) & 0x01010101) << 4;
        }
        q4[i] = v4;
    }
    fd = h2f_bits((unsigned short)(sb[0] | (sb[1] << 8)));
    fa = fd * (float)sc;
    corr = h2f_bits((unsigned short)(sb[2] | (sb[3] << 8))) * (float)mn;
    fb = 0.f; kind = 0;
}

/* One warp per (row, 32-pair tile); the block is decoded once and applied to 32 tokens. The
 * per-token accumulation is moe_block_acc's, so the output is bit-equal to the per-pair path. */
extern "C" __global__ void k_moe_gemm_k32(int ty, const u8* W, int rows, int cols,
        const signed char* XQ, const float* XS, const int* XA, const int* PTOK,
        const int* SSTART, const int* SLEN, const int* TILE_E, const int* TILE_T0,
        const int* NTILES, int per_pair, float* Y, int ldy) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int tile = blockIdx.y, lane = threadIdx.x & 31;
    if (r >= rows || tile >= *NTILES) return;
    const int e = TILE_E[tile], t0 = TILE_T0[tile];
    const int p0 = SSTART[e] + t0;
    const int nt = min(32, SLEN[e] - t0);
    if (nt <= 0) return;
    const long long rb = moe_rb(ty, cols);
    const u8* row = W + (long long)e * rb * rows + (long long)r * rb;
    const int nb = cols >> 5;
    float acc[32];
    for (int i = 0; i < nt; i++) acc[i] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        int q4[8]; float fa, fb, fd, corr; int kind;
        moe_kdecode32(ty, row, b, q4, fa, fb, fd, corr, kind);
        for (int i = 0; i < nt; i++) {
            const int p = p0 + i;
            const int t = per_pair ? p : PTOK[p];
            const int* xw = (const int*)(XQ + (long long)t * cols + ((long long)b << 5));
            int S0 = 0, S1 = 0;
            #pragma unroll
            for (int k = 0; k < 4; k++) S0 = sdot4(q4[k], xw[k], S0);
            #pragma unroll
            for (int k = 4; k < 8; k++) S1 = sdot4(q4[k], xw[k], S1);
            const float xs = XS[(long long)t * nb + b];
            if (kind == 2) acc[i] = __fmaf_rn(fa * xs, (float)(S0 + S1), acc[i]);
            else if (kind == 1) acc[i] = __fmaf_rn(xs, fd * (fa * (float)S0 + fb * (float)S1), acc[i]);
            else acc[i] = __fmaf_rn(xs, fa * (float)(S0 + S1) - corr * (float)XA[(long long)t * nb + b], acc[i]);
        }
    }
    for (int i = 0; i < nt; i++) {
        float a = acc[i];
        for (int off = 16; off; off >>= 1) a += __shfl_down(a, off, 32);
        if (lane == 0) Y[(long long)(p0 + i) * ldy + r] = a;
    }
}

/* Row-tiled 16-token form: one warp computes R rows x 16 tokens. Each lane decodes its
 * own block b for all R rows once and applies it to the 16 tokens, so an activation word
 * is loaded once for R rows (the plain form reloads it per row). The per-lane block order
 * and the warp reduction are unchanged: the result is bit-equal to the per-pair path. */
template <int R>
static __device__ __forceinline__ void moe_k32r_body(int ty, const u8* W, int rows, int cols,
        const signed char* XQ, const float* XS, const int* XA, const int* PTOK,
        const int* SSTART, const int* SLEN, const int* TILE_E, const int* TILE_T0,
        const int* NTILES, int per_pair, float* Y, int ldy, int r0, int tile) {
    const int lane = threadIdx.x & 31, tid = threadIdx.x;
    if (tile >= *NTILES) return;
    const int e = TILE_E[tile], t0 = TILE_T0[tile];
    const int p0 = SSTART[e] + t0;
    const int nt = min(16, SLEN[e] - t0);
    if (nt <= 0) return;
    const long long rb = moe_rb(ty, cols);
    const u8* base = W + (long long)e * rb * rows;
    const int nb = cols >> 5;
    __shared__ int stok[16];
    if (!per_pair) {
        if (tid < 16) stok[tid] = (t0 + tid < SLEN[e]) ? PTOK[p0 + tid] : 0;
        __syncthreads();
    }
    float acc[R][16];
    #pragma unroll
    for (int r = 0; r < R; r++)
        #pragma unroll
        for (int i = 0; i < 16; i++) acc[r][i] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        int q4[R][8]; float fa[R], fb[R], fd[R], corr[R];
        int kind = 0;
        #pragma unroll
        for (int r = 0; r < R; r++) {
            if (r0 + r < rows)
                moe_kdecode32(ty, base + (long long)(r0 + r) * rb, b, q4[r], fa[r], fb[r],
                              fd[r], corr[r], kind);
            else {
                #pragma unroll
                for (int k = 0; k < 8; k++) q4[r][k] = 0;
                fa[r] = fb[r] = fd[r] = corr[r] = 0.f;
            }
        }
        const bool full = (nt == 16);
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            const int p = p0 + i;
            const int t = (full || i < nt) ? (per_pair ? p : stok[i]) : 0;
            const signed char* xp = XQ + (long long)t * cols + ((long long)b << 5);
            const int4 xv0 = *(const int4*)xp;
            const int4 xv1 = *(const int4*)(xp + 16);
            const float xs = XS[(long long)t * nb + b];
            const int xa = XA[(long long)t * nb + b];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                int S0 = 0, S1 = 0;
                S0 = sdot4(q4[r][0], xv0.x, S0);
                S0 = sdot4(q4[r][1], xv0.y, S0);
                S0 = sdot4(q4[r][2], xv0.z, S0);
                S0 = sdot4(q4[r][3], xv0.w, S0);
                S1 = sdot4(q4[r][4], xv1.x, S1);
                S1 = sdot4(q4[r][5], xv1.y, S1);
                S1 = sdot4(q4[r][6], xv1.z, S1);
                S1 = sdot4(q4[r][7], xv1.w, S1);
                if (kind == 2) acc[r][i] = __fmaf_rn(fa[r] * xs, (float)(S0 + S1), acc[r][i]);
                else if (kind == 1)
                    acc[r][i] = __fmaf_rn(xs, fd[r] * (fa[r] * (float)S0 + fb[r] * (float)S1), acc[r][i]);
                else acc[r][i] = __fmaf_rn(xs, fa[r] * (float)(S0 + S1) - corr[r] * (float)xa, acc[r][i]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            float a = acc[r][i];
            for (int off = 16; off; off >>= 1) a += __shfl_down(a, off, 32);
            if (lane == 0 && i < nt && r0 + r < rows)
                Y[(long long)(p0 + i) * ldy + r0 + r] = a;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
k_moe_gemm_k32r2(int ty, const u8* W, int rows, int cols,
        const signed char* XQ, const float* XS, const int* XA, const int* PTOK,
        const int* SSTART, const int* SLEN, const int* TILE_E, const int* TILE_T0,
        const int* NTILES, int per_pair, float* Y, int ldy) {
    moe_k32r_body<2>(ty, W, rows, cols, XQ, XS, XA, PTOK, SSTART, SLEN, TILE_E, TILE_T0,
                     NTILES, per_pair, Y, ldy, blockIdx.x * 16 + (threadIdx.x >> 5) * 2,
                     blockIdx.y);
}

/* Build the 8-pair tile list on the device: (expert, pair offset) for every expert with pairs.
 * One thread; n_exp <= 1024 and the tiles are a few thousand, so this is microseconds. */
extern "C" __global__ void k_moe_build_tiles(const int* SSTART, const int* SLEN, int n_exp,
        int step, int tmax, int* TILE_E, int* TILE_T0, int* NTILES) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int k = 0;
    for (int e = 0; e < n_exp && k < tmax; e++) {
        for (int t0 = 0; t0 < SLEN[e] && k < tmax; t0 += step) {
            TILE_E[k] = e; TILE_T0[k] = t0; k++;
        }
    }
    NTILES[0] = k;
}

/* Merged-expert pass, 8-token granularity: one warp per (row, 8-token tile). The pair list
 * is slot-sorted; a tile is (expert, pair offset). Eight independent gate and up accumulators
 * give the sdot4 chains ILP without the register spills of the 32-token form. The per-token
 * block order and reduction are moe_row_dot's, so the output is bit-equal to the per-pair path. */
extern "C" __global__ void k_moe_gate_up_multi8(int ty, const u8* Wg, const u8* Wu, int Fd, int K,
        const signed char* XQ, const float* XS, const int* XA, const int* PTOK,
        const int* SSTART, const int* SLEN, const int* TILE_E, const int* TILE_T0,
        const int* NTILES, int STRIDE, float* H, float LIMIT) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int tile = blockIdx.y, lane = threadIdx.x & 31;
    if (r >= Fd || tile >= *NTILES) return;
    const int e = TILE_E[tile], t0 = TILE_T0[tile];
    const int p0 = SSTART[e] + t0;
    const int nt = min(8, SLEN[e] - t0);
    if (nt <= 0) return;
    const long long rb = moe_rb(ty, K), eb = STRIDE ? STRIDE : rb * Fd;
    const u8* rg = Wg + (long long)e * eb + (long long)r * rb;
    const u8* ru = Wu + (long long)e * eb + (long long)r * rb;
    const int nb = K >> 5;
    float ag[8], au[8];
    for (int i = 0; i < nt; i++) { ag[i] = 0.f; au[i] = 0.f; }
    for (int b = lane; b < nb; b += 32) {
        for (int i = 0; i < nt; i++) {
            const int p = p0 + i, t = PTOK[p];
            const signed char* xq = XQ + (long long)t * K;
            const float* xs = XS + (long long)t * nb;
            const int* xa = XA + (long long)t * nb;
            ag[i] = moe_block_acc(ty, rg, b, xq, xs, xa, ag[i], rb);
            au[i] = moe_block_acc(ty, ru, b, xq, xs, xa, au[i], rb);
        }
    }
    for (int i = 0; i < nt; i++) {
        float g = ag[i], u = au[i];
        for (int off = 16; off; off >>= 1) { g += __shfl_down(g, off, 32); u += __shfl_down(u, off, 32); }
        if (LIMIT > 0.f) { g = fminf(g, LIMIT); u = fmaxf(fminf(u, LIMIT), -LIMIT); }
        if (lane == 0) H[(long long)(p0 + i) * Fd + r] = g / (1.f + __expf(-g)) * u;
    }
}

extern "C" __global__ void k_moe_down_multi8(int ty, const u8* Wd, int K, int Fd,
        const signed char* HQ, const float* HS, const int* HA,
        const int* SSTART, const int* SLEN, const int* TILE_E, const int* TILE_T0,
        const int* NTILES, int STRIDE, float* PARTS) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int tile = blockIdx.y, lane = threadIdx.x & 31;
    if (r >= K || tile >= *NTILES) return;
    const int e = TILE_E[tile], t0 = TILE_T0[tile];
    const int p0 = SSTART[e] + t0;
    const int nt = min(8, SLEN[e] - t0);
    if (nt <= 0) return;
    const long long rb = moe_rb(ty, Fd), eb = STRIDE ? STRIDE : rb * K;
    const u8* row = Wd + (long long)e * eb + (long long)r * rb;
    const int nb = Fd >> 5;
    float acc[8];
    for (int i = 0; i < nt; i++) acc[i] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        for (int i = 0; i < nt; i++) {
            const int p = p0 + i;
            acc[i] = moe_block_acc(ty, row, b, HQ + (long long)p * Fd,
                                   HS + (long long)p * nb, HA + (long long)p * nb, acc[i], rb);
        }
    }
    for (int i = 0; i < nt; i++) {
        float a = acc[i];
        for (int off = 16; off; off >>= 1) a += __shfl_down(a, off, 32);
        if (lane == 0) PARTS[(long long)(p0 + i) * K + r] = a;
    }
}

/* MoVA value combine: y[t][r] = sum_j WT[TLIST[t*nk+j]] * silu(PARTS[TLIST[...]*K+r]) */
extern "C" __global__ void k_moe_combineT_list_silu(const float* PARTS, const float* WT,
                                                    const int* TLIST, int nk, int K, int T, float* Y) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int n = (K + (int)blockDim.x - 1) / (int)blockDim.x;
    for (int i = 0; i < n; i++) {
        const int r = threadIdx.x + i * (int)blockDim.x;
        if (r >= K) break;
        float a = 0.f;
        for (int j = 0; j < nk; j++) {
            const int p = TLIST[t * nk + j];
            const float v = PARTS[(long long)p * K + r];
            a = __fmaf_rn(WT[p], v / (1.f + __expf(-v)), a);
        }
        Y[(long long)t * K + r] = a;
    }
}

extern "C" __global__ void k_moe_combineT_list(const float* PARTS, const float* WT, const int* TLIST,
                                               const int* PSLOT, int nk, int K, int T, float* Y) {
    const int t = blockIdx.x;
    if (t >= T) return;
    int pp[16], used[16];
    for (int j = 0; j < nk; j++) { pp[j] = TLIST[t * nk + j]; used[j] = 0; }
    const int n = (K + (int)blockDim.x - 1) / (int)blockDim.x;
    for (int i = 0; i < n; i++) {
        const int r = threadIdx.x + i * (int)blockDim.x;
        if (r >= K) break;
        float a = 0.f;
        for (int j = 0; j < nk; j++) used[j] = 0;
        for (int j = 0; j < nk; j++) {
            int bj = -1, bs = 0x7fffffff;
            for (int u = 0; u < nk; u++) {
                if (used[u]) continue;
                const int s = PSLOT[pp[u]];
                if (s < bs) { bs = s; bj = u; }
            }
            used[bj] = 1;
            const int p = pp[bj];
            a = __fmaf_rn(WT[p], PARTS[(long long)p * K + r], a);
        }
        Y[(long long)t * K + r] = a;
    }
}

extern "C" __global__ void k_moe_lookup(const int* IDX, const int* SLOT, int n, int* OUT,
                                        const float* W, float* WOUT) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int s = SLOT[IDX[i]];
    OUT[i] = (s >= 0) ? s : 0;
    WOUT[i] = (s >= 0) ? W[i] : 0.f;
}

/* top-k -> (slot, token, weight) pairs sorted by slot, entirely on the device: histogram the slots,
 * prefix-sum, scatter. A counting sort gives ascending slot order (the order the host sort produced)
 * and, within a slot, at most one pair per token, so combineT's per-token sum order is unchanged. */
#define MOE_NS_MAX 1024
extern "C" __global__ void k_moe_route(const int* IDX, const int* SLOT, const float* WT, int nk, int T,
                                       int* PSLOT, int* PTOK, float* PWT, int ns,
                                       int* SSTART, int* SLEN) {
    __shared__ int cnt[MOE_NS_MAX], cur[MOE_NS_MAX];
    const int tid = threadIdx.x, bd = blockDim.x;
    const int np = nk * T;
    if (ns < 1) ns = 1;
    if (ns > MOE_NS_MAX) ns = MOE_NS_MAX;
    for (int i = tid; i < ns; i += bd) cnt[i] = 0;
    __syncthreads();
    for (int q = tid; q < np; q += bd) {
        int s = SLOT[IDX[q]];
        s = (s >= 0 && s < ns) ? s : 0;
        atomicAdd(&cnt[s], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < ns; i++) {
            const int c = cnt[i];
            cur[i] = acc; SSTART[i] = acc; SLEN[i] = c;
            acc += c;
        }
        SSTART[ns] = acc;
    }
    __syncthreads();
    for (int q = tid; q < np; q += bd) {
        int s = SLOT[IDX[q]];
        const int ok = (s >= 0 && s < ns);
        if (!ok) s = 0;
        const int pos = atomicAdd(&cur[s], 1);
        PSLOT[pos] = s;
        PTOK[pos] = q / nk;
        PWT[pos] = ok ? WT[q] : 0.f;
    }
}

/* Q8_0 GEMV by integer dot: Y[r] = sum_c W[r,c] X[c], X quantized per 32 values (k_moe_q8).
 * w_i = d * q_i; sum(w x) = d * sum(q . q_x) * dx, the inner sum a single sdot4 chain. */
extern "C" __global__ void k_moe_mv8i(const u8* W, int rows, int cols, const signed char* XQ,
                                      const float* XS, float* Y) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const long long rb = (long long)(cols >> 5) * 34;
    const u8* r = W + (long long)row * rb;
    const int nb = cols >> 5;
    int S = 0;
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const u8* blk = r + (long long)b * 34;
        const int* q = (const int*)(blk + 2);
        const int* xq = (const int*)(XQ + ((long long)b << 5));
        int t = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) t = sdot4(q[i], xq[i], t);
        acc = __fmaf_rn(h2f_bits((unsigned short)(blk[0] | (blk[1] << 8))) * XS[b], (float)t, acc);
    }
    for (int off = 16; off; off >>= 1) acc += __shfl_down(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}

/* Prefill GEMM: Y[t][row] = sum_c W[row,c] * X[t][c] for T tokens (T <= 32). The Q8_0 row is read
 * ONCE per chunk and reused for every token - the weight traffic is amortized over T. */
extern "C" __global__ void k_moe_gemm8i(const u8* W, int rows, int cols, const signed char* XQ,
                                        const float* XS, float* Y, int T, int ldy) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const long long rb = (long long)(cols >> 5) * 34;
    const u8* r = W + (long long)row * rb;
    const int nb = cols >> 5;
    const int ns = cols >> 5;
    float acc[32];
    for (int t = 0; t < T; t++) acc[t] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const u8* blk = r + (long long)b * 34;
        const int* q = (const int*)(blk + 2);
        const float d = h2f_bits((unsigned short)(blk[0] | (blk[1] << 8)));
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const int wi = q[i];
            for (int t = 0; t < T; t++) {
                const int* xq = (const int*)(XQ + (long long)t * cols + ((long long)b << 5));
                const int s = sdot4(wi, xq[i], 0);
                acc[t] = __fmaf_rn(d * XS[(long long)t * ns + b], (float)s, acc[t]);
            }
        }
    }
    for (int t = 0; t < T; t++) {
        float a = acc[t];
        for (int off = 16; off; off >>= 1) a += __shfl_down(a, off, 32);
        if (lane == 0) Y[(long long)t * ldy + row] = a;
    }
}

/* Tiled prefill GEMM: one warp computes an 8-row x 4-token tile; lane = (row, token). The 8 rows share
 * each token's activation read and the 4 tokens share each row's weights (cache broadcast), so the
 * activation traffic drops 8x against the one-row-per-warp form - the L2 bottleneck it had. */
extern "C" __global__ void k_moe_gemm8t(const u8* W, int rows, int cols, const signed char* XQ,
                                        const float* XS, float* Y, int T, int ldy) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + (lane >> 2);
    const int t = blockIdx.y * 4 + (lane & 3);
    if (r >= rows || t >= T) return;
    const int nb = cols >> 5;
    const u8* row = W + (long long)r * ((long long)nb * 34);
    const signed char* xrow = XQ + (long long)t * cols;
    const float* xs = XS + (long long)t * nb;
    float acc = 0.f;
    for (int b = 0; b < nb; b++) {
        const u8* blk = row + (long long)b * 34;
        const int* q = (const int*)(blk + 2);
        const int* xq = (const int*)(xrow + ((long long)b << 5));
        int s = 0;
        #pragma unroll
        for (int i = 0; i < 8; i++) s = sdot4(q[i], xq[i], s);
        acc = __fmaf_rn(h2f_bits((unsigned short)(blk[0] | (blk[1] << 8))) * xs[b], (float)s, acc);
    }
    Y[(long long)t * ldy + r] = acc;
}

/* Tiled prefill GEMM, full chunk: a warp covers 8 rows x 32 tokens; lane = (row, token mod 4) and the
 * eight 4-token groups are looped inside, so a row's weights are read ONCE for all 32 tokens and each
 * token's activations once for all 8 rows (cache broadcast both ways). Eight accumulators per lane. */
extern "C" __global__ void k_moe_gemm8c(const u8* W, int rows, int cols, const signed char* XQ,
                                        const float* XS, float* Y, int T, int ldy) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + (lane >> 2);
    const int t0 = lane & 3;
    if (r >= rows) return;
    const int nb = cols >> 5;
    const u8* row = W + (long long)r * ((long long)nb * 34);
    const int ng = (T + 3) >> 2;                       /* 4-token groups, <= 8 for T <= 32 */
    float acc[8];
    for (int g = 0; g < 8; g++) acc[g] = 0.f;
    for (int b = 0; b < nb; b++) {
        const u8* blk = row + (long long)b * 34;
        const int* q = (const int*)(blk + 2);
        const float d = h2f_bits((unsigned short)(blk[0] | (blk[1] << 8)));
        for (int g = 0; g < ng; g++) {
            const int t = g * 4 + t0;
            if (t >= T) continue;
            const long long off = (long long)t * cols + ((long long)b << 5);
            const uint4 xa = *(const uint4*)(XQ + off);        /* 16 bytes, aligned (32-byte blocks) */
            const uint4 xb = *(const uint4*)(XQ + off + 16);
            int s0 = sdot4(q[0], (int)xa.x, 0);
            int s1 = sdot4(q[4], (int)xb.x, 0);
            s0 = sdot4(q[1], (int)xa.y, s0);
            s1 = sdot4(q[5], (int)xb.y, s1);
            s0 = sdot4(q[2], (int)xa.z, s0);
            s1 = sdot4(q[6], (int)xb.z, s1);
            s0 = sdot4(q[3], (int)xa.w, s0);
            s1 = sdot4(q[7], (int)xb.w, s1);
            acc[g] = __fmaf_rn(d * XS[(long long)t * nb + b], (float)(s0 + s1), acc[g]);
        }
    }
    for (int g = 0; g < ng; g++) {
        const int t = g * 4 + t0;
        if (t < T) Y[(long long)t * ldy + r] = acc[g];
    }
}

/* T-batched routed experts: pairs (token, slot) sorted by slot. One warp per (pair, row).
 * Weights of a slot are read back-to-back for all its pairs, so a heavily used expert is read once. */
extern "C" __global__ void k_moe_gate_upT(int ty, const u8* Wg, const u8* Wu, int Fd, int K,
        const signed char* XQ, const float* XS, const int* XA, const int* PSLOT, const int* PTOK,
        int np, int STRIDE, float* H, float LIMIT) {
    const int nr = (Fd + 7) >> 3;
    const int p = (int)(blockIdx.x / nr), r = (int)(blockIdx.x % nr) * 8 + (int)(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (p >= np || r >= Fd) return;
    const long long rb = moe_rb(ty, K), eb = STRIDE ? STRIDE : rb * Fd;
    const long long base = (long long)PSLOT[p] * eb + (long long)r * rb;
    const int t = PTOK[p], nb = K >> 5;
    const signed char* xq = XQ + (long long)t * K;
    const float* xs = XS + (long long)t * nb;
    const int* xa = XA + (long long)t * nb;
    float g = moe_row_dot(ty, Wg + base, nb, xq, xs, xa, lane);
    float u = moe_row_dot(ty, Wu + base, nb, xq, xs, xa, lane);
    if (LIMIT > 0.f) { g = fminf(g, LIMIT); u = fmaxf(fminf(u, LIMIT), -LIMIT); }
    if (lane == 0) H[(long long)p * Fd + r] = g / (1.f + __expf(-g)) * u;
}

extern "C" __global__ void k_moe_downT(int ty, const u8* Wd, int K, int Fd,
        const signed char* HQ, const float* HS, const int* HA, const int* PSLOT, int np,
        int STRIDE, float* PARTS) {
    const int nr = (K + 7) >> 3;
    const int p = (int)(blockIdx.x / nr), r = (int)(blockIdx.x % nr) * 8 + (int)(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (p >= np || r >= K) return;
    const long long rb = moe_rb(ty, Fd), eb = STRIDE ? STRIDE : rb * K;
    const u8* row = Wd + (long long)PSLOT[p] * eb + (long long)r * rb;
    const float a = moe_row_dot(ty, row, Fd >> 5, HQ + (long long)p * Fd,
                                HS + (long long)p * (Fd >> 5), HA + (long long)p * (Fd >> 5), lane);
    if (lane == 0) PARTS[(long long)p * K + r] = a;
}

/* Two pairs per warp for the 512-wide down matrix (16 blocks = half a warp): lanes 0-15 serve pair
 * 2*g, lanes 16-31 pair 2*g+1, each half doing the identical block chain and a width-16 tree - the
 * same additions in the same order as the full-warp tree (the upper half contributes exact zeros
 * there), so the result is bit-identical. */
extern "C" __global__ void k_moe_downT16(int ty, const u8* Wd, int K, int Fd,
        const signed char* HQ, const float* HS, const int* HA, const int* PSLOT, int np,
        int STRIDE, float* PARTS) {
    const long long bid = blockIdx.x;
    const int g = (int)(bid / K), r = (int)(bid % K);
    const int p = g * 2 + (threadIdx.x >> 4), lane = threadIdx.x & 15;
    if (p >= np) return;
    const long long rb = moe_rb(ty, Fd), eb = STRIDE ? STRIDE : rb * K;
    const u8* row = Wd + (long long)PSLOT[p] * eb + (long long)r * rb;
    float a = moe_row_sum(ty, row, Fd >> 5, HQ + (long long)p * Fd,
                          HS + (long long)p * (Fd >> 5), HA + (long long)p * (Fd >> 5), lane, 16);
    for (int off = 8; off; off >>= 1) a += __shfl_down(a, off, 16);
    if (lane == 0) PARTS[(long long)p * K + r] = a;
}

/* One thread per (token, row) of the chunk: T*K outputs in one launch (the old form ran K threads and
 * looped T, i.e. 8 blocks for the whole GPU). Same p-order fma per element, so bit-identical. */extern "C" __global__ void k_moe_combineT(const float* PARTS, const float* WT, const int* PTOK,
                                          int np, int K, int T, float* Y) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)T * K) return;
    const int t = (int)(i / K), r = (int)(i % K);
    float a = 0.f;
    for (int p = 0; p < np; p++)
        if (PTOK[p] == t) a = __fmaf_rn(WT[p], PARTS[(long long)p * K + r], a);
    Y[(long long)t * K + r] = a;
}

/* T-token Gated DeltaNet: the same recurrence as k_moe_gdn, without the in-place history writes that
 * raced across blocks inside one launch. The conv reads the chunk's own rows (QKV[t-1-u]) and, for the
 * first tokens, the pre-chunk rows (PREV[kw-1+idx]); PREV is updated once after the token loop. */
static __device__ __forceinline__ float gdn_convT(const float* PREV, const float* QKV, int t,
                                                  const float* cw, int kw, int c, int C) {
    float s = 0.f;
    for (int u = 0; u < kw - 1; u++) {
        const int pos = t - (kw - 1 - u);          /* tap u reads the (kw-1-u)-th token back */
        const float x = (pos >= 0) ? QKV[(long long)pos * C + c] : PREV[(long long)(kw - 1 + pos) * C + c];
        s = __fmaf_rn(x, cw[c * kw + u], s);
    }
    s = __fmaf_rn(QKV[(long long)t * C + c], cw[c * kw + kw - 1], s);
    return s / (1.f + __expf(-s));
}

extern "C" __global__ void k_moe_gdnT(const float* QKV, const float* Z, const float* B, const float* A,
                                      const float* CW, float* PREV, int kw, const float* SSMA,
                                      const float* DTB, const float* NORM, float* S, float* O,
                                      int nk, int nv, int dk, int dv, int C, float eps, int T, int gsig) {
    const int h = blockIdx.x, j = threadIdx.x;
    const int gk = h % nk;
    __shared__ float sq[128], sk[128], sv[128], s2[2], s3[4];
    const int cq = gk * dk + j, ck = nk * dk + gk * dk + j, cv = 2 * nk * dk + h * dv + j;
    for (int t = 0; t < T; t++) {
        float q = gdn_convT(PREV, QKV, t, CW, kw, cq, C);
        float k = gdn_convT(PREV, QKV, t, CW, kw, ck, C);
        float v = gdn_convT(PREV, QKV, t, CW, kw, cv, C);
        if (j == 0) {
            const float b = B[(long long)t * nv + h];
            const float x = A[(long long)t * nv + h] + DTB[h];
            const float sp = x > 20.f ? x : log1pf(__expf(x));
            s2[0] = 1.f / (1.f + __expf(-b));
            s2[1] = SSMA[h] * sp;
        }
        const float qn = block_sum(q * q, s3, j), kn = block_sum(k * k, s3, j);
        q *= rsqrtf(qn + 1e-6f) / sqrtf((float)dk);
        k *= rsqrtf(kn + 1e-6f);
        sq[j] = q; sk[j] = k; sv[j] = v;
        __syncthreads();
        const float beta = s2[0], g = s2[1], gexp = __expf(g);
        float* Sh = S + (long long)h * dk * dv;
        float mem = 0.f;
        for (int r = 0; r < dk; r++) mem = __fmaf_rn(Sh[r * dv + j] * gexp, sk[r], mem);
        const float dlt = (sv[j] - mem) * beta;
        float out = 0.f;
        for (int r = 0; r < dk; r++) {
            const float s = __fmaf_rn(Sh[r * dv + j], gexp, sk[r] * dlt);
            Sh[r * dv + j] = s;
            out = __fmaf_rn(s, sq[r], out);
        }
        const float on = block_sum(out * out, s3, j);
        const float z = Z[(long long)t * nv * dv + h * dv + j];
        /* qwen4exp's gated norm uses sigmoid(z); qwen35moe's uses SiLU (z * sigmoid(z)) */
        const float gz = gsig ? (1.f / (1.f + __expf(-z))) : (z / (1.f + __expf(-z)));
        O[(long long)t * nv * dv + h * dv + j] = out * rsqrtf(on / (float)dv + eps) * NORM[j] * gz;
        __syncthreads();
    }
    /* The history for the next chunk: shift in this chunk's rows, oldest slot first. A chunk shorter
       than kw-1 keeps the older PREV rows in the leading slots - a 1- or 2-token verify chunk (MTP,
       speculative decoding) carries the previous tokens' history exactly as the per-token kernel does.
       The read index is T+u >= u, so the in-place shift never reads an element it has overwritten. */
    for (int u = 0; u < kw - 1; u++) {
        const int src = T - (kw - 1) + u;
        const int row = (src >= 0) ? src : -1;
        const int from = (src >= 0) ? 0 : (kw - 1 + src);
        if (h == gk) {
            PREV[u * C + cq] = (row >= 0) ? QKV[(long long)row * C + cq] : PREV[(long long)from * C + cq];
            PREV[u * C + ck] = (row >= 0) ? QKV[(long long)row * C + ck] : PREV[(long long)from * C + ck];
        }
        PREV[u * C + cv] = (row >= 0) ? QKV[(long long)row * C + cv] : PREV[(long long)from * C + cv];
    }
}

/* Batched chunked-causal attention: one block (hd threads) per (head, token). qg/k/v are the chunk's
 * projections [T][...], the cache holds positions 0 .. pos0+T-1; block (h, t) writes its k/v once per
 * KV group and attends over 0 .. pos0+t. Same numerics as k_moe_attn. */
extern "C" __global__ void k_moe_attnT(const float* QG, const float* KX, const float* VX,
                                       const float* QN, const float* KN, const float* INVF, int pos0,
                                       float* KC, float* VC, float* O, int nh, int nkv, int hd, int rdim,
                                       float eps, float scale, int T) {
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    if (t >= T) return;
    const int rep = nh / nkv, kv = h / rep;
    __shared__ float sq[256], skv[256], sc[4096], s8[8];        /* one score per cached position (CTX) */
    const int pos = pos0 + t;
    const float gate = QG[((long long)t * nh + h) * 2 * hd + hd + j];
    float q = QG[((long long)t * nh + h) * 2 * hd + j];
    float k = KX[((long long)t * nkv + kv) * hd + j];
    const float v = VX[((long long)t * nkv + kv) * hd + j];
    q *= rsqrtf(block_sum_w(q * q, s8, j, blockDim.x >> 5) / (float)hd + eps) * QN[j];
    k *= rsqrtf(block_sum_w(k * k, s8, j, blockDim.x >> 5) / (float)hd + eps) * KN[j];
    sq[j] = q; skv[j] = k;
    __syncthreads();
    float nq = q, nk = k;
    if (j < rdim) {
        const int half = rdim >> 1, pj = (j < half) ? j : j - half;
        const float ang = (float)pos * INVF[pj];
        const float c = __cosf(ang), sn = __sinf(ang);
        if (j < half) {
            nq = sq[j] * c - sq[j + half] * sn;
            nk = skv[j] * c - skv[j + half] * sn;
        } else {
            nq = sq[j] * c + sq[j - half] * sn;
            nk = skv[j] * c + skv[j - half] * sn;
        }
    }
    __syncthreads();
    if (j < rdim) { sq[j] = nq; skv[j] = nk; }
    __syncthreads();
    const long long base = (long long)pos * nkv * hd + (long long)kv * hd;
    if (h % rep == 0) { KC[base + j] = skv[j]; VC[base + j] = v; }
    for (int u = 0; u <= pos; u++) {
        const float* kt = KC + (long long)u * nkv * hd + (long long)kv * hd;
        const float s = block_sum_w(sq[j] * kt[j], s8, j, blockDim.x >> 5);
        if (j == 0) sc[u] = s * scale;
    }
    __syncthreads();
    if (j == 0) {
        float mx = sc[0];
        for (int u = 1; u <= pos; u++) mx = fmaxf(mx, sc[u]);
        float sum = 0.f;
        for (int u = 0; u <= pos; u++) { sc[u] = __expf(sc[u] - mx); sum += sc[u]; }
        const float r = 1.f / sum;
        for (int u = 0; u <= pos; u++) sc[u] *= r;
    }
    __syncthreads();
    float acc = 0.f;
    for (int u = 0; u <= pos; u++) {
        const float* vt = VC + (long long)u * nkv * hd + (long long)kv * hd;
        acc = __fmaf_rn(sc[u], vt[j], acc);
    }
    O[((long long)t * nh + h) * hd + j] = acc / (1.f + __expf(-gate));
}

static __device__ __forceinline__ float block_max8(float v, float* red, int j) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor(v, o));
    __syncthreads();
    if ((j & 31) == 0) red[j >> 5] = v;
    __syncthreads();
    float t = red[0];
    for (int w = 1; w < 8; w++) t = fmaxf(t, red[w]);
    return t;
}

/* Full attention for one token, qwen3moe layout: q is nh*hd with no interleaved gate and the output is
 * not gated. Everything else (per-head q/k RMS norms, plain rotary over rdim, causal cache) is identical
 * to k_moe_attn, so a qwen3moe layer runs on the same code with this kernel in place. */
/* K2-Horizon attention: the qwen3moe layout (q = nh*hd, no gate) and no QK RMS norm
 * (the model has no attn_q_norm/attn_k_norm), only NeoX RoPE. fp32 cache, causal. */
/* ---- K2-Horizon rot4 path: hd=128, 4 q heads per kv head, no QK norm ---- */
static __device__ __forceinline__ void r4_rot_warp128(float* v, unsigned seed, int lane) {
    unsigned long long base = r4_mix((unsigned long long)seed);
    for (int k = 0; k < 4; k++) {
        const int j = lane * 4 + k;
        unsigned long long s = base;
        for (int q = 0; q < (j >> 6); q++) s = r4_mix(s);
        v[j] *= ((s >> (j & 63)) & 1ull) ? -1.f : 1.f;
    }
    __syncwarp();
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = lane; i < 64; i += 32) {
            const int idx = (i / h) * (h << 1) + (i % h);
            const float a = v[idx], b = v[idx + h];
            v[idx] = a + b; v[idx + h] = a - b;
        }
        __syncwarp();
    }
    const float inv = 1.f / sqrtf(128.f);
    for (int k = 0; k < 4; k++) v[lane * 4 + k] *= inv;
    __syncwarp();
}
static __device__ __forceinline__ void r4_unrot_warp128(float* v, unsigned seed, int lane) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = lane; i < 64; i += 32) {
            const int idx = (i / h) * (h << 1) + (i % h);
            const float a = v[idx], b = v[idx + h];
            v[idx] = a + b; v[idx + h] = a - b;
        }
        __syncwarp();
    }
    const float inv = 1.f / sqrtf(128.f);
    for (int k = 0; k < 4; k++) v[lane * 4 + k] *= inv;
    __syncwarp();
    unsigned long long base = r4_mix((unsigned long long)seed);
    for (int k = 0; k < 4; k++) {
        const int j = lane * 4 + k;
        unsigned long long s = base;
        for (int q = 0; q < (j >> 6); q++) s = r4_mix(s);
        v[j] *= ((s >> (j & 63)) & 1ull) ? -1.f : 1.f;
    }
    __syncwarp();
}
/* four consecutive values (j0 a multiple of 4) of a rotated 56-byte row */
static __device__ __forceinline__ void r4_deq4(const unsigned char* row, int j0, float* out) {
    const unsigned char* p = row + (j0 >> 5) * 14;
    const float s = h2f_bits((unsigned short)(p[0] | (p[1] << 8)));
    const int g = (j0 >> 3) & 3, b0 = j0 & 7;
    const unsigned a = (unsigned)p[2 + 3 * g] | ((unsigned)p[3 + 3 * g] << 8) |
                       ((unsigned)p[4 + 3 * g] << 16);
    for (int k = 0; k < 4; k++) out[k] = s * R4_CENT[(a >> (3 * (b0 + k))) & 7u];
}

extern "C" __global__ void k_moe_attnKV_rot4_plain(const float* KX, const float* VX,
        const float* INVF, const int* POS0, unsigned char* KC, unsigned char* VC,
        int nkv, int hd, int rdim, int lay, int T, int cap) {
    const int kv = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const int pos = *POS0 + t;
    if (t >= T || pos >= cap || j >= hd) return;
    __shared__ float sk[128], sv[128];
    const int rb = (hd >> 5) * 14;
    const unsigned seed = r4_seed(lay, kv);
    const float k = KX[((long long)t * nkv + kv) * hd + j];
    const float v = VX[((long long)t * nkv + kv) * hd + j];
    sk[j] = k; sv[j] = v;
    __syncthreads();
    float nk = k;
    if (j < rdim) {
        const int half = rdim >> 1, pj = (j < half) ? j : j - half;
        const float ang = (float)pos * INVF[pj], c = __cosf(ang), s = __sinf(ang);
        nk = (j < half) ? sk[j] * c - sk[j + half] * s : sk[j] * c + sk[j - half] * s;
    }
    __syncthreads();
    if (j < rdim) sk[j] = nk;
    __syncthreads();
    r4_rot(sk, hd, seed, j, blockDim.x);
    r4_rot(sv, hd, seed, j, blockDim.x);
    r4_quant(sk, hd, KC + (long long)pos * nkv * rb + (long long)kv * rb, j, blockDim.x);
    r4_quant(sv, hd, VC + (long long)pos * nkv * rb + (long long)kv * rb, j, blockDim.x);
}

#define K2_RT 4
/* Dense causal attention for hd=128 (K2, no QK norm): one block per (kv, token), 4 warps,
 * 4 q heads, 4 values per lane; K/V rows dequantised in shared tiles of 4. The self K/V is
 * full precision (the diagonal is not from the 3-bit cache). */
extern "C" __global__ void k_moe_attn_rows_rot4_plain(const float* QG, const float* KX, const float* VX,
        const float* INVF, const int* POS0, const unsigned char* KC, const unsigned char* VC,
        float* O, int nh, int nkv, int hd, int rdim, int lay, int T, float scale) {
    const int kv = blockIdx.x, t = blockIdx.y;
    if (t >= T) return;
    const int rep = nh / nkv, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (rep > 4 || hd != 128) return;
    const int pos = *POS0 + t, h = kv * rep + w, j0 = lane * 4;
    const int rb = (hd >> 5) * 14;
    const unsigned seed = r4_seed(lay, kv);
    __shared__ float sq[4][128], skc[128], svc[128], sk[K2_RT][128], sv[K2_RT][128];
    __shared__ int svalid[K2_RT];
    const int tid = threadIdx.x;
    float k = (tid < hd) ? KX[((long long)t * nkv + kv) * hd + tid] : 0.f;
    float v = (tid < hd) ? VX[((long long)t * nkv + kv) * hd + tid] : 0.f;
    skc[tid] = k; svc[tid] = v;
    __syncthreads();
    float nk = k;
    if (tid < rdim) {
        const int half = rdim >> 1, pj = (tid < half) ? tid : tid - half;
        const float ang = (float)pos * INVF[pj], c = __cosf(ang), s = __sinf(ang);
        nk = (tid < half) ? skc[tid] * c - skc[tid + half] * s : skc[tid] * c + skc[tid - half] * s;
    }
    __syncthreads();
    if (tid < rdim) skc[tid] = nk;
    __syncthreads();
    r4_rot(skc, hd, seed, tid, blockDim.x);
    r4_rot(svc, hd, seed, tid, blockDim.x);
    const int active = (w < rep);
    float q[4];
    if (active) {
        for (int i = 0; i < 4; i++) q[i] = QG[((long long)t * nh + h) * hd + j0 + i];
        const int half = rdim >> 1, lane_pair = half >> 2;
        for (int i = 0; i < 4; i++) {
            const int j = j0 + i;
            if (j < rdim) {
                const int pj = (j < half) ? j : j - half;
                const float ang = (float)pos * INVF[pj], c = __cosf(ang), s = __sinf(ang);
                const float qp = __shfl_xor_sync(0xffffffffu, q[i], lane_pair);
                q[i] = (j < half) ? q[i] * c - qp * s : q[i] * c + qp * s;
            }
            sq[w][j] = q[i];
        }
        __syncwarp();
        r4_rot_warp128(sq[w], seed, lane);
        __syncwarp();
        for (int i = 0; i < 4; i++) q[i] = sq[w][j0 + i];
    }
    float m = -1e30f, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (pos > 0) {
        for (int base = 0; ; base += K2_RT) {
            const int r = tid >> 5, rr = base + r;
            if (r < K2_RT) {
                int src = (rr < pos) ? rr : -1;
                float kd[4], vd[4];
                svalid[r] = (src >= 0) ? 1 : 0;
                if (src >= 0) {
                    r4_deq4(KC + (long long)src * nkv * rb + (long long)kv * rb, j0, kd);
                    r4_deq4(VC + (long long)src * nkv * rb + (long long)kv * rb, j0, vd);
                } else {
                    for (int i = 0; i < 4; i++) { kd[i] = 0.f; vd[i] = 0.f; }
                }
                for (int i = 0; i < 4; i++) { sk[r][j0 + i] = kd[i]; sv[r][j0 + i] = vd[i]; }
            }
            __syncthreads();
            if (active) {
                for (int r2 = 0; r2 < K2_RT; r2++) {
                    float s = 0.f;
                    for (int i = 0; i < 4; i++) s = __fmaf_rn(q[i], sk[r2][j0 + i], s);
                    for (int o = 16; o; o >>= 1) s += __shfl_xor(s, o);
                    s = svalid[r2] ? s * scale : -1e30f;
                    const float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
                    l = l * eo + en;
                    for (int i = 0; i < 4; i++) acc[i] = __fmaf_rn(acc[i], eo, en * sv[r2][j0 + i]);
                    m = mn;
                }
            }
            __syncthreads();
            if (base + K2_RT >= pos) break;
        }
    }
    if (active) {
        float s = 0.f;
        for (int i = 0; i < 4; i++) s = __fmaf_rn(q[i], skc[j0 + i], s);
        for (int o = 16; o; o >>= 1) s += __shfl_xor(s, o);
        s *= scale;
        const float mn = fmaxf(m, s), eo = __expf(m - mn), en = __expf(s - mn);
        l = l * eo + en;
        for (int i = 0; i < 4; i++) acc[i] = __fmaf_rn(acc[i], eo, en * svc[j0 + i]);
        for (int i = 0; i < 4; i++) sq[w][j0 + i] = acc[i] / l;
        __syncwarp();
        r4_unrot_warp128(sq[w], seed, lane);
        for (int i = 0; i < 4; i++)
            O[((long long)t * nh + h) * hd + j0 + i] = sq[w][j0 + i];
    }
}

extern "C" __global__ void k_moe_attn_plain(const float* QG, const float* KX, const float* VX,
        const float* INVF, const int* POS, float* KC, float* VC, float* O,
        int nh, int nkv, int hd, int rdim, float scale) {
    const int h = blockIdx.x, j = threadIdx.x;
    const int pos = *POS, rep = nh / nkv, kv = h / rep;
    __shared__ float sq[256], skv[256], sc[4096], s8[8];
    float q = QG[(long long)h * hd + j];
    float k = KX[kv * hd + j], v = VX[kv * hd + j];
    sq[j] = q; skv[j] = k;
    __syncthreads();
    float nq = q, nk = k;
    if (j < rdim) {
        const int half = rdim >> 1, pj = (j < half) ? j : j - half;
        const float ang = (float)pos * INVF[pj];
        const float c = __cosf(ang), sn = __sinf(ang);
        nq = (j < half) ? sq[j] * c - sq[j + half] * sn : sq[j] * c + sq[j - half] * sn;
        nk = (j < half) ? skv[j] * c - skv[j + half] * sn : skv[j] * c + skv[j - half] * sn;
    }
    __syncthreads();
    if (j < rdim) { sq[j] = nq; skv[j] = nk; }
    __syncthreads();
    const long long base = (long long)pos * nkv * hd + (long long)kv * hd;
    if (h % rep == 0) { KC[base + j] = skv[j]; VC[base + j] = v; }
    for (int t = 0; t <= pos; t++) {
        const float* kt = KC + (long long)t * nkv * hd + (long long)kv * hd;
        float s = block_sum_w(sq[j] * kt[j], s8, j, blockDim.x >> 5);
        if (j == 0) sc[t] = s * scale;
    }
    __syncthreads();
    if (j == 0) {
        float mx = sc[0];
        for (int t = 1; t <= pos; t++) mx = fmaxf(mx, sc[t]);
        float sum = 0.f;
        for (int t = 0; t <= pos; t++) { sc[t] = __expf(sc[t] - mx); sum += sc[t]; }
        const float r = 1.f / sum;
        for (int t = 0; t <= pos; t++) sc[t] *= r;
    }
    __syncthreads();
    float acc = 0.f;
    for (int t = 0; t <= pos; t++) {
        const float* vt = VC + (long long)t * nkv * hd + (long long)kv * hd;
        acc = __fmaf_rn(sc[t], vt[j], acc);
    }
    O[(long long)h * hd + j] = acc;
}

/* out[i] = a[i] * softplus(gate[i]) */
extern "C" __global__ void k_moe_softplus_mul(const float* A, const float* G, float* Y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    /* K2's gate is softplus with beta=ln2: log2(1 + 2^x) */
    Y[i] = A[i] * (G[i] > 20.f ? G[i] : log2f(1.f + exp2f(G[i])));
}

extern "C" __global__ void k_moe_attn_ng(const float* QG, const float* KX, const float* VX,
                                         const float* QN, const float* KN, const float* INVF, const int* POS,
                                         float* KC, float* VC, float* O, int nh, int nkv, int hd, int rdim,
                                         float eps, float scale) {
    const int h = blockIdx.x, j = threadIdx.x;
    const int pos = *POS;
    const int rep = nh / nkv, kv = h / rep;
    __shared__ float sq[256], skv[256], sc[4096], s8[8];
    float q = QG[(long long)h * hd + j];
    float k = KX[kv * hd + j], v = VX[kv * hd + j];
    q *= rsqrtf(block_sum_w(q * q, s8, j, blockDim.x >> 5) / (float)hd + eps) * QN[j];
    k *= rsqrtf(block_sum_w(k * k, s8, j, blockDim.x >> 5) / (float)hd + eps) * KN[j];
    sq[j] = q; skv[j] = k;
    __syncthreads();
    float nq = q, nk = k;
    if (j < rdim) {
        const int half = rdim >> 1, pj = (j < half) ? j : j - half;
        const float ang = (float)pos * INVF[pj];
        const float c = __cosf(ang), s = __sinf(ang);
        if (j < half) { nq = sq[j] * c - sq[j + half] * s; nk = skv[j] * c - skv[j + half] * s; }
        else { nq = sq[j] * c + sq[j - half] * s; nk = skv[j] * c + skv[j - half] * s; }
    }
    __syncthreads();
    if (j < rdim) { sq[j] = nq; skv[j] = nk; }
    __syncthreads();
    const long long base = (long long)pos * nkv * hd + (long long)kv * hd;
    if (h % rep == 0) { KC[base + j] = skv[j]; VC[base + j] = v; }
    /* the cached positions strictly before this token; the diagonal is taken from this block's own k/v,
       so no block ever reads a cache row another block is writing (h % rep != 0 never writes it) */
    for (int t = 0; t < pos; t++) {
        const float* kt = KC + (long long)t * nkv * hd + (long long)kv * hd;
        const float s = block_sum_w(sq[j] * kt[j], s8, j, blockDim.x >> 5);
        if (j == 0) sc[t] = s * scale;
    }
    {
        const float s = block_sum_w(sq[j] * skv[j], s8, j, blockDim.x >> 5);
        if (j == 0) sc[pos] = s * scale;
    }
    __syncthreads();
    if (j == 0) {
        float mx = sc[0];
        for (int t = 1; t <= pos; t++) mx = fmaxf(mx, sc[t]);
        float sum = 0.f;
        for (int t = 0; t <= pos; t++) { sc[t] = __expf(sc[t] - mx); sum += sc[t]; }
        const float r = 1.f / sum;
        for (int t = 0; t <= pos; t++) sc[t] *= r;
    }
    __syncthreads();
    float acc = 0.f;
    for (int t = 0; t < pos; t++) {
        const float* vt = VC + (long long)t * nkv * hd + (long long)kv * hd;
        acc = __fmaf_rn(sc[t], vt[j], acc);
    }
    acc = __fmaf_rn(sc[pos], v, acc);        /* the diagonal from this block's own v */
    O[h * hd + j] = acc;
}

/* Write the chunk's own k/v rows (norm + RoPE) to the cache. Separate launch so the attention kernel
 * only ever reads rows that are already final - no block reads a row another block is writing. */
extern "C" __global__ void k_moe_attnKV(const float* KX, const float* VX, const float* KN,
                                        const float* INVF, const int* POS0, float* KC, float* VC,
                                        int nkv, int hd, int rdim, float eps, int T, int cap) {
    const int kv = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const int pos = *POS0 + t;
    if (t >= T || pos >= cap) return;
    __shared__ float sk[256], s8[8];
    float k = KX[((long long)t * nkv + kv) * hd + j];
    const float v = VX[((long long)t * nkv + kv) * hd + j];
    k *= rsqrtf(block_sum_w(k * k, s8, j, blockDim.x >> 5) / (float)hd + eps) * KN[j];
    sk[j] = k;
    __syncthreads();
    float nk = k;
    if (j < rdim) {
        const int half = rdim >> 1, pj = (j < half) ? j : j - half;
        const float ang = (float)pos * INVF[pj];
        const float c = __cosf(ang), sn = __sinf(ang);
        nk = (j < half) ? sk[j] * c - sk[j + half] * sn : sk[j] * c + sk[j - half] * sn;
    }
    const long long base = (long long)pos * nkv * hd + (long long)kv * hd;
    KC[base + j] = nk;
    VC[base + j] = v;
}

/* Tiled chunked-causal attention: one block (hd threads) per (head, token). The q.k dot runs one warp
 * per key (each lane holds hd/32 dims), so there is no per-key block reduction; the scores land in
 * shared for a block-wide softmax, and the value pass is one fma per key with coalesced reads. */
#define MOE_CTX_MAX 4096
extern "C" __global__ void k_moe_attnT2(const float* QG, const float* QN, const float* INVF, const int* POS0,
                                        const float* KC, const float* VC, float* O, int nh, int nkv,
                                        int hd, int rdim, float eps, float scale, int T, int cap) {
    const int h = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const int pos = *POS0 + t;
    if (t >= T || pos >= cap || pos >= MOE_CTX_MAX) return;
    const int rep = nh / nkv, kv = h / rep;
    __shared__ float sq[256], ssc[MOE_CTX_MAX], s8[8], s8b[8];
    const float gate = QG[((long long)t * nh + h) * 2 * hd + hd + j];
    float q = QG[((long long)t * nh + h) * 2 * hd + j];
    q *= rsqrtf(block_sum_w(q * q, s8, j, blockDim.x >> 5) / (float)hd + eps) * QN[j];
    sq[j] = q;
    __syncthreads();
    float nq = q;
    if (j < rdim) {
        const int half = rdim >> 1, pj = (j < half) ? j : j - half;
        const float ang = (float)pos * INVF[pj];
        const float c = __cosf(ang), sn = __sinf(ang);
        nq = (j < half) ? sq[j] * c - sq[j + half] * sn : sq[j] * c + sq[j - half] * sn;
    }
    __syncthreads();
    if (j < rdim) sq[j] = nq;
    __syncthreads();
    const int lane = j & 31, w = j >> 5, per = hd >> 5;
    for (int u = w; u <= pos; u += 8) {
        const float* kt = KC + (long long)u * nkv * hd + (long long)kv * hd;
        float s = 0.f;
        for (int i = 0; i < per; i++) s = __fmaf_rn(sq[lane * per + i], kt[lane * per + i], s);
        for (int o = 16; o; o >>= 1) s += __shfl_down(s, o, 32);
        if (lane == 0) ssc[u] = s * scale;
    }
    __syncthreads();
    float mx = -3.4e38f;
    for (int u = j; u <= pos; u += blockDim.x) mx = fmaxf(mx, ssc[u]);
    mx = block_max8(mx, s8, j);
    float sum = 0.f;
    for (int u = j; u <= pos; u += blockDim.x) { const float e = __expf(ssc[u] - mx); ssc[u] = e; sum += e; }
    const float tot = block_sum8(sum, s8b, j);
    const float r = 1.f / tot;
    for (int u = j; u <= pos; u += blockDim.x) ssc[u] *= r;
    __syncthreads();
    float acc = 0.f;
    for (int u = 0; u <= pos; u++) {
        const float* vt = VC + (long long)u * nkv * hd + (long long)kv * hd;
        acc = __fmaf_rn(ssc[u], vt[j], acc);
    }
    O[((long long)t * nh + h) * hd + j] = acc / (1.f + __expf(-gate));
}

/* RMS norm for T rows in one launch: one 256-thread block per token (the prefill chunk's mixer). */
extern "C" __global__ void k_moe_rmsT(const float* X, const float* W, float* Y, int n, float eps, int T) {
    __shared__ float s8[8];
    const int t = blockIdx.x, j = threadIdx.x;
    if (t >= T) return;
    const float* x = X + (long long)t * n;
    float* y = Y + (long long)t * n;
    float v[8]; float s = 0.f;
    for (int i = 0; i < 8; i++) { const int k = j * 8 + i; v[i] = (k < n) ? x[k] : 0.f; s = __fmaf_rn(v[i], v[i], s); }
    for (int k = 2048 + j; k < n; k += blockDim.x) { const float u = x[k]; s = __fmaf_rn(u, u, s); }
    s = block_sum8(s, s8, j);
    const float r = rsqrtf(s / (float)n + eps);
    for (int i = 0; i < 8; i++) { const int k = j * 8 + i; if (k < n) y[k] = v[i] * r * W[k]; }
    for (int k = 2048 + j; k < n; k += blockDim.x) y[k] = x[k] * r * W[k];
}

/* Fused RMS norm + Q8 activation: one block per row computes the norm (the same block_sum8 reduction
 * as k_moe_rms), writes the float row, and quantizes it in the same pass (the same per-32-value amax,
 * rintf and integer sum as k_moe_q8; four lanes own one 32-value block). One launch instead of two and
 * the row is read and written once. */
extern "C" __global__ void k_moe_rmsq8(const float* X, const float* W, float* Y, signed char* XQ,
                                       float* XS, int* XA, int n, float eps) {
    __shared__ float s8[8];
    const int j = threadIdx.x;                     /* 256 threads x 8 values */
    const int base = j * 8;
    float v[8], s = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) { const int k = base + i; v[i] = (k < n) ? X[k] : 0.f; s = __fmaf_rn(v[i], v[i], s); }
    s = block_sum8(s, s8, j);
    const float r = rsqrtf(s / (float)n + eps);
    #pragma unroll
    for (int i = 0; i < 8; i++) { const int k = base + i; if (k < n) { v[i] = v[i] * r * W[k]; Y[k] = v[i]; } }
    /* q8: lanes 4b..4b+3 hold block b */
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 4));
    const float dx = amax / 127.0f;
    int qs = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const int k = base + i;
        if (k < n) {
            const int q = (dx > 0.f) ? (int)rintf(v[i] / dx) : 0;
            XQ[k] = (signed char)q;
            qs += q;
        }
    }
    qs += __shfl_xor(qs, 1, 4);
    qs += __shfl_xor(qs, 2, 4);
    if ((j & 3) == 0 && (j >> 2) < (n >> 5) + 1) { XS[j >> 2] = dx; XA[j >> 2] = qs; }
}

/* q/k/v in one dispatch: one warp per (matrix, row), the same per-row dot as k_moe_mv4k, with the row
 * index selecting the matrix. Three launches per layer become one; the arithmetic per output is
 * unchanged, so the results are bit-identical. */
extern "C" __global__ void k_moe_qkv(int tyq, const u8* Wq, int rq, int tyk, const u8* Wk, int rk,
                                     int tyv, const u8* Wv, int rv, int cols,
                                     const signed char* XQ, const float* XS, const int* XA,
                                     float* QG, float* KK, float* VV) {
    const int row = blockIdx.x, lane = threadIdx.x;
    int ty = tyq, rr = row, rows = rq;
    const u8* W = Wq; float* out = QG;
    if (row >= rq) {
        if (row < rq + rk) { ty = tyk; W = Wk; rr = row - rq; rows = rk; out = KK; }
        else { ty = tyv; W = Wv; rr = row - rq - rk; rows = rv; out = VV; }
    }
    if (rr < 0 || rr >= rows) return;
    const long long rb = moe_rb(ty, cols);
    const float a = moe_row_dot(ty, W + (long long)rr * rb, cols >> 5, XQ, XS, XA, lane);
    if (lane == 0) out[rr] = a;
}

/* y[t][k] = a[t][k] + sigmoid(sg[t]) * b[t][k]: the shared expert's gate for a whole chunk. */
extern "C" __global__ void k_moe_addgatedT(const float* A, const float* B, const float* SG, float* Y, int n, int T) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    for (int t = 0; t < T; t++) {
        const long long o = (long long)t * n + k;
        Y[o] = __fmaf_rn(1.f / (1.f + __expf(-SG[t])), B[o], A[o]);
    }
}

/* Batched Q8_0 GEMM, bit-equal to mv8i: per token the block order (b = lane, lane+32, ...), the 8-deep
 * sdot4 chain and the one fma per block are identical; only the weight block is loaded once for all T. */
extern "C" __global__ void k_moe_gemmT8(const u8* W, int rows, int cols, const signed char* XQ,
                                        const float* XS, float* Y, int T, int ldy) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const long long rb = (long long)(cols >> 5) * 34;
    const u8* r = W + (long long)row * rb;
    const int nb = cols >> 5;
    int S[32]; float acc[32];
    for (int t = 0; t < T; t++) { S[t] = 0; acc[t] = 0.f; }
    for (int b = lane; b < nb; b += 32) {
        const u8* blk = r + (long long)b * 34;
        const int* q = (const int*)(blk + 2);
        const float d = h2f_bits((unsigned short)(blk[0] | (blk[1] << 8)));
        for (int t = 0; t < T; t++) {
            const int* xq = (const int*)(XQ + (long long)t * cols + ((long long)b << 5));
            int s2 = 0;
            #pragma unroll
            for (int i = 0; i < 8; i++) s2 = sdot4(q[i], xq[i], s2);
            acc[t] = __fmaf_rn(d * XS[(long long)t * nb + b], (float)s2, acc[t]);
        }
    }
    for (int t = 0; t < T; t++) {
        float a = acc[t];
        for (int off = 16; off; off >>= 1) a += __shfl_down(a, off, 32);
        if (lane == 0) Y[(long long)t * ldy + row] = a;
    }
}

/* Batched F32 GEMM, bit-equal to f32mv: the same lane-strided accumulate and warp reduce per token. */
extern "C" __global__ void k_moe_gemmT32(const float* W, int rows, int cols, const float* X, float* Y, int T, int ldy) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const float* r = W + (long long)row * cols;
    float acc[32];
    for (int t = 0; t < T; t++) acc[t] = 0.f;
    for (int c = lane; c < cols; c += 32) {
        const float wv = r[c];
        for (int t = 0; t < T; t++) acc[t] = __fmaf_rn(wv, X[(long long)t * cols + c], acc[t]);
    }
    for (int t = 0; t < T; t++) {
        float a = acc[t];
        for (int off = 16; off; off >>= 1) a += __shfl_down(a, off, 32);
        if (lane == 0) Y[(long long)t * ldy + row] = a;
    }
}

/* softmax + top-k for T rows in one launch: one 256-thread block per token (same selection as topk). */
/* Big-T Q8_0 GEMM: one launch for the whole slab. Grid (rows, ceil(T/32)); each block is one
 * weight row for 32 tokens, so the row's blocks are read once per 32 tokens (gemmT8's reuse). */
extern "C" __global__ void k_moe_gemmT8B(const u8* W, int rows, int cols, const signed char* XQ,
                                         const float* XS, float* Y, int T, int ldy) {
    const int row = blockIdx.x, t0 = blockIdx.y * 32, lane = threadIdx.x;
    if (row >= rows || t0 >= T) return;
    const int nt = min(32, T - t0);
    const int nb = cols >> 5;
    const u8* r = W + (long long)row * nb * 34;
    float acc[32];
    for (int i = 0; i < nt; i++) acc[i] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const u8* blk = r + (long long)b * 34;
        const int* q = (const int*)(blk + 2);
        const float d = h2f_bits((unsigned short)(blk[0] | (blk[1] << 8)));
        for (int i = 0; i < nt; i++) {
            const int t = t0 + i;
            const int* xq = (const int*)(XQ + (long long)t * cols + ((long long)b << 5));
            int s2 = 0;
            for (int j = 0; j < 8; j++) s2 = sdot4(q[j], xq[j], s2);
            acc[i] = __fmaf_rn(d * XS[(long long)t * nb + b], (float)s2, acc[i]);
        }
    }
    for (int i = 0; i < nt; i++) {
        float a = acc[i];
        for (int off = 16; off; off >>= 1) a += __shfl_down(a, off, 32);
        if (lane == 0) Y[(long long)(t0 + i) * ldy + row] = a;
    }
}

/* o-projection: one launch over all 8 wo_a groups (rows = 8 * grows). Each group
   of `grows` output rows reads its own `cols`-wide input slice. Same block loop,
   same lane order and same shfl tree as k_moe_gemmT8B at T=1, so the result is
   bit-identical to the eight per-group launches it replaces. */
extern "C" __global__ void k_moe_gemm8o(const u8* W, const signed char* XQ, const float* XS,
                                        float* Y, int rows, int grows, int cols) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const int gi = row / grows;
    const int nb = cols >> 5;
    const u8* r = W + (long long)row * nb * 34;
    const signed char* x = XQ + (long long)gi * cols;
    const float* xs = XS + (long long)gi * nb;
    float acc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const u8* blk = r + (long long)b * 34;
        const int* q = (const int*)(blk + 2);
        const float d = h2f_bits((unsigned short)(blk[0] | (blk[1] << 8)));
        const int* xq = (const int*)(x + ((long long)b << 5));
        int s2 = 0;
        for (int j = 0; j < 8; j++) s2 = sdot4(q[j], xq[j], s2);
        acc = __fmaf_rn(d * xs[b], (float)s2, acc);
    }
    for (int off = 16; off; off >>= 1) acc += __shfl_down(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}

/* Big-T F32 GEMM, the same shape: one weight row read once per 32 tokens. */
extern "C" __global__ void k_moe_gemmT32B(const float* W, int rows, int cols, const float* X,
                                          float* Y, int T, int ldy) {
    const int row = blockIdx.x, t0 = blockIdx.y * 32, lane = threadIdx.x;
    if (row >= rows || t0 >= T) return;
    const int nt = min(32, T - t0);
    const float* r = W + (long long)row * cols;
    float acc[32];
    for (int i = 0; i < nt; i++) acc[i] = 0.f;
    for (int c = lane; c < cols; c += 32) {
        const float wv = r[c];
        for (int i = 0; i < nt; i++)
            acc[i] = __fmaf_rn(wv, X[(long long)(t0 + i) * cols + c], acc[i]);
    }
    for (int i = 0; i < nt; i++) {
        float a = acc[i];
        for (int off = 16; off; off >>= 1) a += __shfl_down(a, off, 32);
        if (lane == 0) Y[(long long)(t0 + i) * ldy + row] = a;
    }
}

extern "C" __global__ void k_moe_topkT(const float* L, int n, int K, int* IDX, float* WT, int T) {
    __shared__ float s[256];
    const int t = blockIdx.x, j = threadIdx.x;
    if (t >= T) return;
    s[j] = L[(long long)t * n + j];
    __syncthreads();
    if (j != 0) return;
    float mx = s[0];
    for (int i = 1; i < n; i++) mx = fmaxf(mx, s[i]);
    float sum = 0.f;
    for (int i = 0; i < n; i++) { s[i] = __expf(s[i] - mx); sum += s[i]; }
    for (int i = 0; i < n; i++) s[i] /= sum;
    float tot = 0.f;
    for (int k = 0; k < K; k++) {
        int bi = -1; float bv = -1.f;
        for (int i = 0; i < n; i++) if (s[i] > bv) { bv = s[i]; bi = i; }
        IDX[(long long)t * K + k] = bi; WT[(long long)t * K + k] = bv; tot += bv; s[bi] = -1.f;
    }
    for (int k = 0; k < K; k++) WT[(long long)t * K + k] /= tot;
}
