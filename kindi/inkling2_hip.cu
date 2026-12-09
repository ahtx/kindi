/* Native HIP MoE kernels for Inkling-2-Mini (gfx1031 / RDNA2).
 *
 * The expert weights stay in the GGUF's own compressed formats. Every value is decoded inside the
 * row dot, exactly as kindi/inkling2_deq.h does on the CPU; the grid and sign tables are passed as
 * device pointers (the header's static tables must never be compiled into a hipRTC kernel).
 *
 *   gate/up: 8 selected experts x 1152 rows x 2304 cols, then SiTU
 *   quant:   the 1152 activations -> q8_0 for the down dot
 *   down:    8 selected experts x 2304 rows x 1152 cols
 */
typedef unsigned char u8;
typedef signed char i8;

static __device__ __forceinline__ float ik_h2f(unsigned short h) {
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

static __device__ __forceinline__ float ik_sgnf(unsigned int sg, int j) {
    return ((sg >> j) & 1u) ? -1.0f : 1.0f;
}

/* one gate/up row (2304 values) dotted with the token's q8 activation row */
static __device__ float ik_dot_gu(const u8* row, int ty, const i8* xq, const float* xd,
                                  const i8* g16, const i8* g17, const i8* g18, const i8* g19,
                                  const i8* g21, const i8* g22, const u8* ks) {
    float acc = 0.0f;
    const int nb = 2304 / 256;
    for (int bk = 0; bk < nb; bk++) {
        const int bs = (ty == 16) ? 66 : (ty == 17) ? 74 : (ty == 18) ? 98 :
                       (ty == 19) ? 50 : (ty == 21) ? 110 : 82;
        const u8* b = row + (long long)bk * bs;
        const float d = ik_h2f((unsigned short)(b[0] | (b[1] << 8)));
        const int qbase = bk * 256;
        const int dbase = bk * 8;

        if (ty == 16) {                              /* IQ2_XXS: 16 u32 pairs (lo indices, hi signs+scale) */
            const u8* q = b + 2;
            for (int s = 0; s < 8; s++) {
                const u8* p = q + 8 * s;
                const unsigned int lo = (unsigned int)p[0] | ((unsigned int)p[1] << 8) |
                                        ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
                const unsigned int hi = (unsigned int)p[4] | ((unsigned int)p[5] << 8) |
                                        ((unsigned int)p[6] << 16) | ((unsigned int)p[7] << 24);
                float part = 0.0f;
                for (int g = 0; g < 4; g++) {
                    const int gi = (int)((lo >> (8 * g)) & 0xFF);
                    const int si = (int)((hi >> (7 * g)) & 0x7F);
                    const unsigned int sg = ks[si];
                    const i8* gr = g16 + (long long)gi * 8;
                    const i8* xr = xq + qbase + s * 32 + g * 8;
                    for (int j = 0; j < 8; j++)
                        part = __fmaf_rn((float)gr[j] * ik_sgnf(sg, j), (float)xr[j], part);
                }
                acc = __fmaf_rn(d * (0.5f + (float)(hi >> 28)) * 0.25f * xd[dbase + s], part, acc);
            }
        } else if (ty == 17) {                       /* IQ2_XS: 16 u16 + 8 scale bytes */
            const u8* q = b + 2;
            const u8* sc = b + 66;
            for (int s = 0; s < 8; s++) {
                for (int g = 0; g < 4; g++) {
                    const int k = 4 * s + g;
                    const unsigned int qq = (unsigned int)q[2 * k] | ((unsigned int)q[2 * k + 1] << 8);
                    const int sn = ((k >> 1) & 1) ? (sc[k >> 2] >> 4) : (sc[k >> 2] & 0x0F);
                    const int gi = (int)(qq & 511u);
                    const int si = (int)(qq >> 9);
                    const unsigned int sg = ks[si];
                    const i8* gr = g17 + (long long)gi * 8;
                    const i8* xr = xq + qbase + s * 32 + g * 8;
                    float part = 0.0f;
                    for (int j = 0; j < 8; j++)
                        part = __fmaf_rn((float)gr[j] * ik_sgnf(sg, j), (float)xr[j], part);
                    acc = __fmaf_rn(d * (0.5f + (float)sn) * 0.25f * xd[dbase + s], part, acc);
                }
            }
        } else if (ty == 18) {                       /* IQ3_XXS: 64 qs + 32 scale/sign bytes */
            const u8* q = b + 2;
            const u8* sc = b + 66;
            for (int s = 0; s < 8; s++) {
                const u8* sb = sc + 4 * s;
                const unsigned int word = (unsigned int)sb[0] | ((unsigned int)sb[1] << 8) |
                                          ((unsigned int)sb[2] << 16) | ((unsigned int)sb[3] << 24);
                float part = 0.0f;
                for (int g = 0; g < 8; g++) {
                    const unsigned int sg = ks[(word >> (7 * (g >> 1))) & 0x7F];
                    const int gi = q[8 * s + g];
                    const i8* gr = g18 + (long long)gi * 4;
                    const i8* xr = xq + qbase + s * 32 + 4 * g;
                    for (int j = 0; j < 4; j++)
                        part = __fmaf_rn((float)gr[j] * ik_sgnf(sg, (4 * g + j) & 7), (float)xr[j], part);
                }
                acc = __fmaf_rn(d * (0.5f + (float)(word >> 28)) * 0.5f * xd[dbase + s], part, acc);
            }
        } else if (ty == 19) {                       /* IQ1_S: 32 qs + 8 u16 */
            const u8* qs = b + 2;
            const u8* qh = b + 34;
            for (int s = 0; s < 8; s++) {
                const unsigned int h = (unsigned int)qh[2 * s] | ((unsigned int)qh[2 * s + 1] << 8);
                const float dl = d * (float)(2 * ((h >> 12) & 7) + 1);
                const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
                float part = 0.0f;
                for (int g = 0; g < 4; g++) {
                    const int gi = qs[4 * s + g] | (int)(((h >> (3 * g)) & 7) << 8);
                    const i8* gr = g19 + (long long)gi * 8;
                    const i8* xr = xq + qbase + s * 32 + g * 8;
                    for (int j = 0; j < 8; j++)
                        part = __fmaf_rn((float)gr[j] + delta, (float)xr[j], part);
                }
                acc = __fmaf_rn(dl * xd[dbase + s], part, acc);
            }
        } else if (ty == 21) {                       /* IQ3_S: qs 64, qh 8, signs 32, scales 4 (gguf variant) */
            const u8* qs = b + 2;
            const u8* qh = b + 66;
            const u8* sg = b + 74;
            const u8* sc = b + 106;
            for (int s = 0; s < 8; s++) {
                const int sn = (s & 1) ? (sc[s >> 1] >> 4) : (sc[s >> 1] & 0x0F);
                float part = 0.0f;
                for (int g = 0; g < 8; g++) {
                    const int k = 8 * s + g;
                    const int gi = qs[k] | (((qh[k >> 3] >> (k & 7)) & 1) << 8);
                    const unsigned int sgb = sg[s * 4 + (g >> 1)];
                    const i8* gr = g21 + (long long)gi * 4;
                    const i8* xr = xq + qbase + s * 32 + 4 * g;
                    for (int j = 0; j < 4; j++)
                        part = __fmaf_rn((float)gr[j] * ik_sgnf(sgb, (4 * g + j) & 7), (float)xr[j], part);
                }
                acc = __fmaf_rn(d * (float)(1 + 2 * sn) * xd[dbase + s], part, acc);
            }
        } else {                                     /* IQ2_S: qs 32, signs 32, qh 8, scales 8 */
            const u8* qs = b + 2;
            const u8* sg = b + 34;
            const u8* qh = b + 66;
            const u8* sc = b + 74;
            for (int s = 0; s < 8; s++) {
                for (int g = 0; g < 4; g++) {
                    const int k = 4 * s + g;
                    const int sn = ((k >> 1) & 1) ? (sc[k >> 2] >> 4) : (sc[k >> 2] & 0x0F);
                    const int gi = qs[k] | (((qh[s] >> (2 * g)) & 3) << 8);
                    const unsigned int sgb = sg[k];
                    const i8* gr = g22 + (long long)gi * 8;
                    const i8* xr = xq + qbase + s * 32 + g * 8;
                    float part = 0.0f;
                    for (int j = 0; j < 8; j++)
                        part = __fmaf_rn((float)gr[j] * ik_sgnf(sgb, j), (float)xr[j], part);
                    acc = __fmaf_rn(d * (0.5f + (float)sn) * 0.25f * xd[dbase + s], part, acc);
                }
            }
        }
    }
    return acc;
}

/* one down row (1152 values) dotted with the slot's q8 activation row: Q2_0 or IQ4_NL */
static __device__ float ik_dot_dn(const u8* row, int ty, const i8* xq, const float* xd,
                                  const i8* iq4nl) {
    float acc = 0.0f;
    if (ty == 42) {                                   /* Q2_0: 18 B / 64 values */
        for (int b = 0; b < 1152 / 64; b++) {
            const u8* blk = row + (long long)b * 18;
            const float d = ik_h2f((unsigned short)(blk[0] | (blk[1] << 8)));
            const u8* q = blk + 2;
            float p0 = 0.0f, p1 = 0.0f;
            for (int j = 0; j < 32; j++)
                p0 = __fmaf_rn((float)(((q[j >> 2] >> (2 * (j & 3))) & 3) - 1), (float)xq[b * 64 + j], p0);
            for (int j = 0; j < 32; j++)
                p1 = __fmaf_rn((float)(((q[(32 + j) >> 2] >> (2 * ((32 + j) & 3))) & 3) - 1),
                               (float)xq[b * 64 + 32 + j], p1);
            acc = __fmaf_rn(d, xd[2 * b] * p0 + xd[2 * b + 1] * p1, acc);
        }
    } else {                                          /* IQ4_NL: 18 B / 32 values */
        for (int b = 0; b < 1152 / 32; b++) {
            const u8* blk = row + (long long)b * 18;
            const float d = ik_h2f((unsigned short)(blk[0] | (blk[1] << 8)));
            const u8* q = blk + 2;
            float part = 0.0f;
            for (int j = 0; j < 32; j++) {
                const int vi = (j < 16) ? (q[j] & 0x0F) : (q[j - 16] >> 4);
                part = __fmaf_rn((float)iq4nl[vi], (float)xq[b * 32 + j], part);
            }
            acc = __fmaf_rn(d * xd[b], part, acc);
        }
    }
    return acc;
}

static __device__ __forceinline__ float ik_situ(float g, float u) {
    const float beta = 4.0f, lbeta = 25.0f;
    const float sig = 1.0f / (1.0f + __expf(-g));
    return (beta * tanhf(g / beta) * sig) * (lbeta * tanhf(u / lbeta));
}

/* gate/up + SiTU: idx = ((t * 8) + slot) * 1152 + row */
extern "C" __global__ void k_ik_gu(const u8* gu, long long gu_stride, long long gu_rb, int ty,
                                   const i8* xq, int xqs, const float* xd, int xds,
                                   const int* sel, float* h,
                                   const i8* g16, const i8* g17, const i8* g18, const i8* g19,
                                   const i8* g21, const i8* g22, const u8* ks, int T) {
    const long long total = (long long)T * 8 * 1152;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = (int)(idx % 1152);
    const long long q = idx / 1152;
    const int slot = (int)(q & 7);
    const int t = (int)(q >> 3);
    const int e = sel[t * 8 + slot];
    const u8* base = gu + (long long)e * gu_stride;
    const i8* xt = xq + (long long)t * xqs;
    const float* dt = xd + (long long)t * xds;
    const float g = ik_dot_gu(base + (long long)r * gu_rb, ty, xt, dt, g16, g17, g18, g19, g21, g22, ks);
    const float u = ik_dot_gu(base + (long long)(1152 + r) * gu_rb, ty, xt, dt, g16, g17, g18, g19, g21, g22, ks);
    h[idx] = ik_situ(g, u);
}

/* q8_0 quantise the 1152 SiTU activations of every (token, slot) */
extern "C" __global__ void k_ik_quant(const float* h, i8* hq, float* hd, int nslots) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int nblk = 1152 / 32;
    if (idx >= nslots * nblk) return;
    const int slot = idx / nblk;
    const int b = idx % nblk;
    const float* x = h + (long long)slot * 1152 + b * 32;
    float amax = 0.0f;
    for (int j = 0; j < 32; j++) { float a = fabsf(x[j]); if (a > amax) amax = a; }
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    i8* q = hq + (long long)slot * 1152 + b * 32;
    for (int j = 0; j < 32; j++) {
        int v = (int)rintf(x[j] * inv);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        q[j] = (i8)v;
    }
    hd[(long long)slot * nblk + b] = d;
}

/* down + store: out[(t * 8 + slot) * 2304 + row] */
extern "C" __global__ void k_ik_dn(const u8* dn, long long dn_stride, long long dn_rb, int ty,
                                   const i8* hq, const float* hd, const int* sel, float* out,
                                   const i8* iq4nl, int T) {
    const long long total = (long long)T * 8 * 2304;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = (int)(idx % 2304);
    const long long q = idx / 2304;
    const int slot = (int)(q & 7);
    const int t = (int)(q >> 3);
    const int e = sel[t * 8 + slot];
    const u8* row = dn + (long long)e * dn_stride + (long long)r * dn_rb;
    const int s = t * 8 + slot;
    out[idx] = ik_dot_dn(row, ty, hq + (long long)s * 1152, hd + (long long)s * 36, iq4nl);
}

/* one-row verification entry (used by hip_moe/test_ik_hip_formats.py) */
extern "C" __global__ void k_ik_rowdot(const u8* row, int ty, int cols,
                                       const i8* xq, const float* xd,
                                       const i8* g16, const i8* g17, const i8* g18, const i8* g19,
                                       const i8* g21, const i8* g22, const i8* iq4nl,
                                       const u8* ks, float* y) {
    if (ty == 42 || ty == 20)
        y[0] = ik_dot_dn(row, ty, xq, xd, iq4nl);
    else
        y[0] = ik_dot_gu(row, ty, xq, xd, g16, g17, g18, g19, g21, g22, ks);
    (void)cols;
}
