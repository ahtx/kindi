/* kq.cl - Kindi on Intel Arc: activation quantization and the matrix-vector products of the K-quant weights
   (Q4_K, Q6_K) for 1 .. 8 activation columns. Copyright (c) 2026 Amir Husain.
   SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.

   The arithmetic is the one of the engine's CUDA kernels (kindi/qx_gpu.cu, row_dot256_kq): activations are int8
   with one scale per 256 values (dx = fp16(amax / 127), q = rint(x * 127 / amax)); per weight block the integer sums
   I = sum_j sc_j * sum(q * x) and N = sum_j mn_j * sum(x) are exact, and A = A + I * (d * dx) - N * (dmin * dx).
   Here every lane keeps its own float partial and the sub-group adds them at the end of the row.

   Weights are repacked at load (kindi/arc/kquant.py) into separate planes so that a sub-group reads whole 16-byte
   pieces (the values and the order inside each block are the file's):
     Q4_K: QS [rows][nb][128] (4-bit codes), HD [rows][nb][16] (d, dmin, the 12 bytes of six-bit scales/mins);
     Q6_K: QL [rows][nb][128], QH [rows][nb][64], SC [rows][nb][16] (int8), D [rows][nb] (fp16).
   One sub-group of 16 lanes computes one row; lanes 0-7 work on even blocks and 8-15 on odd ones, each lane on 16
   bytes of codes (32 values). */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SGS 16
#define REQ __attribute__((intel_reqd_sub_group_size(SGS)))

inline float h2f(ushort h) { return vload_half(0, (const half*)&h); }
/* f rounded to the nearest fp16 value (ties to even) with integer bit ops, for the non-negative activation scales
   (the vstore_half_rte / vload_half pair it replaces was not rounding on this compiler); fp16 subnormals down to 2^-24.
   (a2-arc-moe's rnd_f16 of inkling.cl, verified against numpy's float16 cast on 42,000 values) */
inline float f2h2f(float f) {
    const uint u = as_uint(f);
    const int e = (int)((u >> 23) & 255) - 127;
    if (e >= 16) return f;
    if (e < -25) return 0.f;
    if (e == -25) return (u & 0x7FFFFF) ? 0x1p-24f : 0.f;
    const int sh = e >= -14 ? 13 : -1 - e;
    const uint mask = (1u << sh) - 1, half_ = 1u << (sh - 1), low = u & mask;
    uint m = u & ~mask;
    if (low > half_ || (low == half_ && ((m >> sh) & 1))) m += 1u << sh;
    return as_float(m);
}

/* ---------------------------------------------------------------- activations
   one sub-group per 256-value block; x [ncol][K] fp32 -> xq [ncol][K] int8, xs [ncol][K / 256] */
REQ kernel void k_quant256(global const float* x, int nblk, global char* xq, global float* xs) {
    const int b = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (b >= nblk) return;
    const int l = get_sub_group_local_id();
    global const float* xb = x + 256 * (long)b + 16 * l;
    float v[16];
    float a = 0.f;
    for (int k = 0; k < 16; k++) { v[k] = xb[k]; a = fmax(a, fabs(v[k])); }
    const float amax = sub_group_reduce_max(a);
    if (l == 0) xs[b] = f2h2f(amax / 127.f);
    const float id = amax != 0.f ? 127.f / amax : 0.f;
    char16 q;
    q.s0 = (char)rint(v[0] * id); q.s1 = (char)rint(v[1] * id); q.s2 = (char)rint(v[2] * id);
    q.s3 = (char)rint(v[3] * id); q.s4 = (char)rint(v[4] * id); q.s5 = (char)rint(v[5] * id);
    q.s6 = (char)rint(v[6] * id); q.s7 = (char)rint(v[7] * id); q.s8 = (char)rint(v[8] * id);
    q.s9 = (char)rint(v[9] * id); q.sa = (char)rint(v[10] * id); q.sb = (char)rint(v[11] * id);
    q.sc = (char)rint(v[12] * id); q.sd = (char)rint(v[13] * id); q.se = (char)rint(v[14] * id);
    q.sf = (char)rint(v[15] * id);
    vstore16(q, 0, xq + 256 * (long)b + 16 * l);
}

/* four packed unsigned codes against four signed activations */
#define DOT_US(c, x) dot_4x8packed_us_int((c), (x))
#define DOT_1S(x) dot_4x8packed_ss_int(0x01010101u, (x))
#define DOT4_US(c, x) (DOT_US((c).s0, (x).s0) + DOT_US((c).s1, (x).s1) + DOT_US((c).s2, (x).s2) + DOT_US((c).s3, (x).s3))
#define DOT4_1S(x) (DOT_1S((x).s0) + DOT_1S((x).s1) + DOT_1S((x).s2) + DOT_1S((x).s3))

/* ---------------------------------------------------------------- Q4_K
   y[c * ystride + row] (+)= sum_k W[row][k] * x[c][k] for c < NC; acc = 1 adds to y */
#define Q4K_BODY(NC)                                                                                               \
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();                              \
    if (row >= R) return;                                                                                          \
    const int l = get_sub_group_local_id(), t = l & 7, nb = K >> 8;                                                \
    const int j0 = 2 * (t >> 1), off = 32 * j0 + 16 * (t & 1);                                                     \
    global const uchar* qs = QS + (long)row * nb * 128 + 16 * t;                                                   \
    global const uchar* hd = HD + (long)row * nb * 16;                                                             \
    float A[NC];                                                                                                   \
    for (int c = 0; c < NC; c++) A[c] = 0.f;                                                                       \
    for (int sb = l >> 3; sb < nb; sb += 2) {                                                                      \
        const uint4 w = vload4(0, (global const uint*)(qs + 128 * sb));                                            \
        const uint4 h = vload4(0, (global const uint*)(hd + 16 * sb));                                             \
        const uint4 lo = w & (uint4)0x0F0F0F0Fu, hi = (w >> 4) & (uint4)0x0F0F0F0Fu;                               \
        /* six-bit scale / min of sub-blocks j0 (u = 0 or 1) and j0 + 1 */                                         \
        const uint sb4 = h.s1, sb8 = h.s2, sb12 = h.s3;                                                            \
        const int k0 = j0 & 3, k1 = (j0 + 1) & 3, u = j0 >> 2;                                                     \
        const int x0 = (sb4 >> (8 * k0)) & 255, y0 = (sb8 >> (8 * k0)) & 255, z0 = (sb12 >> (8 * k0)) & 255;      \
        const int x1 = (sb4 >> (8 * k1)) & 255, y1 = (sb8 >> (8 * k1)) & 255, z1 = (sb12 >> (8 * k1)) & 255;      \
        const int sc0 = ((u ? z0 : x0) & 15) | ((x0 >> (2 * u)) & 48);                                             \
        const int mn0 = ((u ? (z0 >> 4) : y0) & 15) | ((y0 >> (2 * u)) & 48);                                     \
        const int sc1 = ((u ? z1 : x1) & 15) | ((x1 >> (2 * u)) & 48);                                             \
        const int mn1 = ((u ? (z1 >> 4) : y1) & 15) | ((y1 >> (2 * u)) & 48);                                     \
        const float d = h2f((ushort)(h.s0 & 0xFFFF)), dm = h2f((ushort)(h.s0 >> 16));                             \
        for (int c = 0; c < NC; c++) {                                                                             \
            global const char* xc = xq + (long)c * K + 256 * sb + off;                                             \
            const int4 xl = vload4(0, (global const int*)xc), xh = vload4(0, (global const int*)(xc + 32));        \
            const int I = DOT4_US(lo, as_uint4(xl)) * sc0 + DOT4_US(hi, as_uint4(xh)) * sc1;                       \
            const int N = DOT4_1S(as_uint4(xl)) * mn0 + DOT4_1S(as_uint4(xh)) * mn1;                               \
            const float dx = xs[c * nb + sb];                                                                      \
            A[c] += (float)I * (d * dx) - (float)N * (dm * dx);                                                    \
        }                                                                                                          \
    }                                                                                                              \
    for (int c = 0; c < NC; c++) {                                                                                 \
        const float s = sub_group_reduce_add(A[c]);                                                                \
        if (l == 0) { global float* o = y + (long)c * ystride + row; *o = acc ? *o + s : s; }                     \
    }

#define Q4K(NC) REQ kernel void gemv_q4k_##NC(global const uchar* QS, global const uchar* HD, int R, int K,        \
    global const char* xq, global const float* xs, global float* y, int ystride, int acc) { Q4K_BODY(NC) }
Q4K(1) Q4K(2) Q4K(3) Q4K(4) Q4K(5) Q4K(6) Q4K(8)

/* ---------------------------------------------------------------- Q6_K
   value v = 128 n + 32 p + i of a block: code = (ql[64 n + 32 (p & 1) + i] >> 4 (p >> 1)) & 15
   | ((qh[32 n + i] >> 2 p) & 3) << 4, w = d * sc[8 n + 2 p + i / 16] * (code - 32).
   Lane t of a block: n = t >> 2, p = (t >> 1) & 1 (low nibbles) and p + 2 (high nibbles), i = 16 (t & 1) .. + 15 */
#define Q6K_BODY(NC)                                                                                               \
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();                              \
    if (row >= R) return;                                                                                          \
    const int l = get_sub_group_local_id(), t = l & 7, nb = K >> 8;                                                \
    const int n = t >> 2, p = (t >> 1) & 1, hh = t & 1;                                                            \
    const int offl = 128 * n + 32 * p + 16 * hh, offh = offl + 64;                                                 \
    global const uchar* ql = QL + (long)row * nb * 128 + 64 * n + 32 * p + 16 * hh;                                \
    global const uchar* qh = QH + (long)row * nb * 64 + 32 * n + 16 * hh;                                          \
    global const char* sc = SC + (long)row * nb * 16 + 8 * n + 2 * p + hh;                                         \
    global const ushort* dd = D + (long)row * nb;                                                                  \
    float A[NC];                                                                                                   \
    for (int c = 0; c < NC; c++) A[c] = 0.f;                                                                       \
    for (int sb = l >> 3; sb < nb; sb += 2) {                                                                      \
        const uint4 a = vload4(0, (global const uint*)(ql + 128 * sb));                                            \
        const uint4 b = vload4(0, (global const uint*)(qh + 64 * sb));                                             \
        const uint4 lo = (a & (uint4)0x0F0F0F0Fu) | (((b >> (2 * p)) & (uint4)0x03030303u) << 4);                  \
        const uint4 hi = ((a >> 4) & (uint4)0x0F0F0F0Fu) | (((b >> (2 * p + 4)) & (uint4)0x03030303u) << 4);      \
        const int s0 = sc[16 * sb], s1 = sc[16 * sb + 4];                                                          \
        const float d = h2f(dd[sb]);                                                                               \
        for (int c = 0; c < NC; c++) {                                                                             \
            global const char* xc = xq + (long)c * K + 256 * sb;                                                   \
            const uint4 xl = as_uint4(vload4(0, (global const int*)(xc + offl)));                                  \
            const uint4 xh = as_uint4(vload4(0, (global const int*)(xc + offh)));                                  \
            const int I = (DOT4_US(lo, xl) - 32 * DOT4_1S(xl)) * s0 + (DOT4_US(hi, xh) - 32 * DOT4_1S(xh)) * s1;   \
            A[c] += (float)I * (d * xs[c * nb + sb]);                                                              \
        }                                                                                                          \
    }                                                                                                              \
    for (int c = 0; c < NC; c++) {                                                                                 \
        const float s = sub_group_reduce_add(A[c]);                                                                \
        if (l == 0) { global float* o = y + (long)c * ystride + row; *o = acc ? *o + s : s; }                     \
    }

#define Q6K(NC) REQ kernel void gemv_q6k_##NC(global const uchar* QL, global const uchar* QH, global const char* SC, \
    global const ushort* D, int R, int K, global const char* xq, global const float* xs, global float* y,           \
    int ystride, int acc) { Q6K_BODY(NC) }
Q6K(1) Q6K(2) Q6K(3) Q6K(4) Q6K(5) Q6K(6) Q6K(8)

/* ---------------------------------------------------------------- probes
   the card's read bandwidth: every work-item sums uint4 pieces strided over the buffer */
REQ kernel void k_readbw(global const uint4* a, long n, global uint* out) {
    uint4 s = (uint4)0;
    for (long i = get_global_id(0); i < n; i += get_global_size(0)) s ^= a[i];
    const uint r = sub_group_reduce_add(s.x ^ s.y ^ s.z ^ s.w);
    if (r == 0x9e3779b9u) out[0] = r;
}

/* ---------------------------------------------------------------- prompt products on the matrix units (DPAS)
   T tokens x R rows: one sub-group computes 16 rows (lane = row) x 32 tokens (4 tiles of 8); the 8 sub-groups of a
   work-group take consecutive token blocks of the same rows (the weights are read once per work-group). Per 32-value
   sub-block j the DPAS gives the exact integer sum over the sub-block for 8 tokens x 16 rows; the block sums are the
   ones of the GEMV kernels (I = sum_j sc_j * sum(q * x), N = sum_j mn_j * sum(x)), so every token gets the GEMV
   integers. T is padded to a multiple of 32 in xq / xs / sx (the padding rows are not written).
   sx [T][K / 32] = the sums of the int8 activations per 32 values (k_sx32). */
REQ kernel void k_sx32(global const char* xq, int n32, global int* sx) {
    const int i = get_global_id(0);
    if (i >= n32) return;
    const uint8 v = vload8(0, (global const uint*)(xq + 32 * (long)i));
    sx[i] = DOT_1S(v.s0) + DOT_1S(v.s1) + DOT_1S(v.s2) + DOT_1S(v.s3) +
            DOT_1S(v.s4) + DOT_1S(v.s5) + DOT_1S(v.s6) + DOT_1S(v.s7);
}

/* the A operand: tokens t0 .. t0 + 7, values k0 .. k0 + 31 (lane i: values 2i, 2i + 1 of each token) */
inline short8 a_tile(global const char* xq, int K, int t0, int k0) {
    short8 a;
    global const char* p = xq + (long)t0 * K + k0;
    a.s0 = as_short(intel_sub_group_block_read_us((global const ushort*)(p)));
    a.s1 = as_short(intel_sub_group_block_read_us((global const ushort*)(p + K)));
    a.s2 = as_short(intel_sub_group_block_read_us((global const ushort*)(p + 2 * K)));
    a.s3 = as_short(intel_sub_group_block_read_us((global const ushort*)(p + 3 * K)));
    a.s4 = as_short(intel_sub_group_block_read_us((global const ushort*)(p + 4 * K)));
    a.s5 = as_short(intel_sub_group_block_read_us((global const ushort*)(p + 5 * K)));
    a.s6 = as_short(intel_sub_group_block_read_us((global const ushort*)(p + 6 * K)));
    a.s7 = as_short(intel_sub_group_block_read_us((global const ushort*)(p + 7 * K)));
    return a;
}

#define GT 32                                              /* tokens per sub-group */
#define GEMM_HEAD                                                                                                  \
    const int l = get_sub_group_local_id(), r = get_group_id(0) * 16 + l;                                          \
    const int t0 = (get_group_id(1) * (get_local_size(0) / SGS) + get_sub_group_id()) * GT;                       \
    if (t0 >= T) return;                                                                                           \
    const int nb = K >> 8, rr = min(r, R - 1);                                                                     \
    float A[GT];                                                                                                   \
    for (int t = 0; t < GT; t++) A[t] = 0.f;
#define GEMM_STORE                                                                                                 \
    if (r < R)                                                                                                     \
        for (int t = 0; t < GT && t0 + t < T; t++) {                                                               \
            global float* o = y + (long)(t0 + t) * ystride + r;                                                    \
            *o = acc ? *o + A[t] : A[t];                                                                           \
        }

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemm_q4k(global const uchar* QS, global const uchar* HD, int R, int K, global const char* xq,
                     global const float* xs, global const int* sx, int T, global float* y, int ystride, int acc) {
    GEMM_HEAD
    for (int sb = 0; sb < nb; sb++) {
        const uint4 h = vload4(0, (global const uint*)(HD + ((long)rr * nb + sb) * 16));
        int sc[8], mn[8];
        for (int j = 0; j < 8; j++) {
            const int k = j & 3, u = j >> 2;
            const int x = (h.s1 >> (8 * k)) & 255, yy = (h.s2 >> (8 * k)) & 255, z = (h.s3 >> (8 * k)) & 255;
            sc[j] = ((u ? z : x) & 15) | ((x >> (2 * u)) & 48);
            mn[j] = ((u ? (z >> 4) : yy) & 15) | ((yy >> (2 * u)) & 48);
        }
        const float d = h2f((ushort)(h.s0 & 0xFFFF)), dm = h2f((ushort)(h.s0 >> 16));
        int I[GT];
        for (int t = 0; t < GT; t++) I[t] = 0;
        global const uint* q = (global const uint*)(QS + ((long)rr * nb + sb) * 128);
        for (int c = 0; c < 4; c++) {
            const uint8 w = vload8(c, q);
            const uint8 lo = w & (uint8)0x0F0F0F0Fu, hi = (w >> 4) & (uint8)0x0F0F0F0Fu;
            const int k0 = 256 * sb + 64 * c;
            for (int tt = 0; tt < GT / 8; tt++) {
                const int8 p0 = intel_sub_group_i8_u8_matrix_mad_k32(a_tile(xq, K, t0 + 8 * tt, k0), lo, (int8)0);
                const int8 p1 = intel_sub_group_i8_u8_matrix_mad_k32(a_tile(xq, K, t0 + 8 * tt, k0 + 32), hi, (int8)0);
                for (int m = 0; m < 8; m++) I[8 * tt + m] += p0[m] * sc[2 * c] + p1[m] * sc[2 * c + 1];
            }
        }
        for (int t = 0; t < GT; t++) {
            global const int* s = sx + (long)(t0 + t) * (K >> 5) + 8 * sb;
            const int4 s0 = vload4(0, s), s1 = vload4(1, s);
            const int N = s0.s0 * mn[0] + s0.s1 * mn[1] + s0.s2 * mn[2] + s0.s3 * mn[3] +
                          s1.s0 * mn[4] + s1.s1 * mn[5] + s1.s2 * mn[6] + s1.s3 * mn[7];
            const float dx = xs[(long)(t0 + t) * nb + sb];
            A[t] += (float)I[t] * (d * dx) - (float)N * (dm * dx);
        }
    }
    GEMM_STORE
}

/* Q6_K: the 32 values 128 n + 32 p .. + 31 of a block are one DPAS K step, their codes as signed bytes (code - 32);
   the two halves (16 values each) have their own scales, so each half is one DPAS with the other half's codes 0 */
inline uint s6(uint v) { v ^= 0x20202020u; return v | ((v & 0x20202020u) * 6u); }
REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemm_q6k(global const uchar* QL, global const uchar* QH, global const char* SC, global const ushort* D,
                     int R, int K, global const char* xq, global const float* xs, global const int* sx, int T,
                     global float* y, int ystride, int acc) {
    GEMM_HEAD
    for (int sb = 0; sb < nb; sb++) {
        const long blk = (long)rr * nb + sb;
        global const uint* ql = (global const uint*)(QL + blk * 128);
        global const uint* qh = (global const uint*)(QH + blk * 64);
        const int16 scv = convert_int16(vload16(0, SC + blk * 16));
        const float d = h2f(D[blk]);
        int I[GT];
        for (int t = 0; t < GT; t++) I[t] = 0;
        for (int n = 0; n < 2; n++) {
            const uint8 hb = vload8(n, qh);
            for (int p = 0; p < 4; p++) {
                const uint8 lb = vload8(2 * n + (p & 1), ql);
                const uint8 code = ((lb >> (uint8)(4 * (p >> 1))) & (uint8)0x0F0F0F0Fu) |
                                   (((hb >> (uint8)(2 * p)) & (uint8)0x03030303u) << (uint8)4);
                int8 c;
                c.s0 = s6(code.s0); c.s1 = s6(code.s1); c.s2 = s6(code.s2); c.s3 = s6(code.s3);
                c.s4 = s6(code.s4); c.s5 = s6(code.s5); c.s6 = s6(code.s6); c.s7 = s6(code.s7);
                const int8 c0 = (int8)(c.s0, c.s1, c.s2, c.s3, 0, 0, 0, 0);
                const int8 c1 = (int8)(0, 0, 0, 0, c.s4, c.s5, c.s6, c.s7);
                const int g = 8 * n + 2 * p;
                const int sa = scv[g], sbb = scv[g + 1];
                const int k0 = 256 * sb + 128 * n + 32 * p;
                for (int tt = 0; tt < GT / 8; tt++) {
                    const short8 a = a_tile(xq, K, t0 + 8 * tt, k0);
                    const int8 p0 = intel_sub_group_i8_i8_matrix_mad_k32(a, c0, (int8)0);
                    const int8 p1 = intel_sub_group_i8_i8_matrix_mad_k32(a, c1, (int8)0);
                    for (int m = 0; m < 8; m++) I[8 * tt + m] += p0[m] * sa + p1[m] * sbb;
                }
            }
        }
        for (int t = 0; t < GT; t++) A[t] += (float)I[t] * (d * xs[(long)(t0 + t) * nb + sb]);
    }
    GEMM_STORE
}

/* ---------------------------------------------------------------- prompt products, bf16 matrix units
   The weights of 16 rows (lane = row) are dequantized to bf16 16 values at a time (w = d sc q - dmin mn; Q6_K:
   d sc (q - 32)) and multiplied with the bf16 activations of BT tokens (8 tiles of 8; two 32-row 2-D block reads per
   step) on the matrix units, fp32 accumulation. xb [Tp][K] bf16 (Tp = the rows of the surface, a multiple of 32);
   the 8 sub-groups of a work-group take 8 row blocks of the same tokens. y[t * ystride + r] (+)=. */
#ifndef BT
#define BT 64                 /* tokens per sub-group in the bf16 prompt products (-DBT=128 / 256: fewer dequantizations) */
#endif
inline uint bfpair(float a, float b) {
    return (uint)intel_convert_bfloat16_as_ushort(a) | ((uint)intel_convert_bfloat16_as_ushort(b) << 16);
}
#define BF_HEAD                                                                                                    \
    const int l = get_sub_group_local_id(), r = (get_group_id(1) * (get_local_size(0) / SGS) + get_sub_group_id()) \
        * 16 + l;                                                                                                  \
    const int t0 = get_group_id(0) * BT, nb = K >> 8, rr = min(r, R - 1);                                          \
    if ((get_group_id(1) * (get_local_size(0) / SGS) + get_sub_group_id()) * 16 >= R) return;                     \
    float8 C[BT / 8];                                                                                              \
    for (int i = 0; i < BT / 8; i++) C[i] = (float8)0.f;
/* one K step: the A tiles of values k0 .. k0 + 15 and the 8 products with B */
#define BF_STEP(B, k0)                                                                                             \
    {                                                                                                              \
        for (int h2 = 0; h2 < BT / 32; h2++) {                                                                     \
            ushort a32[32];                                                                                        \
            intel_sub_group_2d_block_read_16b_32r16x1c((global void*)xb, 2 * K, Tp, 2 * K,                         \
                                                       (int2)((k0), t0 + 32 * h2), a32);                           \
            for (int q4 = 0; q4 < 4; q4++) {                                                                       \
                short8 a;                                                                                          \
                for (int m = 0; m < 8; m++) a[m] = as_short(a32[8 * q4 + m]);                                      \
                C[4 * h2 + q4] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, B, C[4 * h2 + q4]);                  \
            }                                                                                                      \
        }                                                                                                          \
    }
#define BF_STORE                                                                                                   \
    if (r < R)                                                                                                     \
        for (int i = 0; i < BT / 8; i++)                                                                           \
            for (int m = 0; m < 8; m++) {                                                                          \
                const int t = t0 + 8 * i + m;                                                                      \
                if (t < T) { global float* o = y + (long)t * ystride + r; *o = acc ? *o + C[i][m] : C[i][m]; }    \
            }

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemmb_q4k(global const uchar* QS, global const uchar* HD, int R, int K, global const ushort* xb, int Tp,
                      int T, global float* y, int ystride, int acc) {
    BF_HEAD
    for (int sb = 0; sb < nb; sb++) {
        const uint4 h = vload4(0, (global const uint*)(HD + ((long)rr * nb + sb) * 16));
        const float d = h2f((ushort)(h.s0 & 0xFFFF)), dm = h2f((ushort)(h.s0 >> 16));
        global const uint* q = (global const uint*)(QS + ((long)rr * nb + sb) * 128);
        for (int c = 0; c < 4; c++) {
            const uint8 w = vload8(c, q);
            for (int hf = 0; hf < 2; hf++) {
                const int j = 2 * c + hf, k = j & 3, u = j >> 2;
                const int x = (h.s1 >> (8 * k)) & 255, yy = (h.s2 >> (8 * k)) & 255, z = (h.s3 >> (8 * k)) & 255;
                const float a = d * (float)(((u ? z : x) & 15) | ((x >> (2 * u)) & 48));
                const float b = dm * (float)(((u ? (z >> 4) : yy) & 15) | ((yy >> (2 * u)) & 48));
                for (int ks = 0; ks < 2; ks++) {
                    int8 B;
                    for (int i = 0; i < 8; i++) {
                        const uint v = (w[4 * ks + (i >> 1)] >> (16 * (i & 1) + 4 * hf));
                        B[i] = (int)bfpair((float)(v & 15) * a - b, (float)((v >> 8) & 15) * a - b);
                    }
                    BF_STEP(B, 256 * sb + 32 * j + 16 * ks)
                }
            }
        }
    }
    BF_STORE
}

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemmb_q6k(global const uchar* QL, global const uchar* QH, global const char* SC, global const ushort* D,
                      int R, int K, global const ushort* xb, int Tp, int T, global float* y, int ystride, int acc) {
    BF_HEAD
    for (int sb = 0; sb < nb; sb++) {
        const long blk = (long)rr * nb + sb;
        global const uint* ql = (global const uint*)(QL + blk * 128);
        global const uint* qh = (global const uint*)(QH + blk * 64);
        const int16 scv = convert_int16(vload16(0, SC + blk * 16));
        const float d = h2f(D[blk]);
        for (int n = 0; n < 2; n++)
            for (int p = 0; p < 4; p++)
                for (int ks = 0; ks < 2; ks++) {
                    const uint4 L = vload4(0, ql + (64 * n + 32 * (p & 1) + 16 * ks) / 4);
                    const uint4 Hh = vload4(0, qh + (32 * n + 16 * ks) / 4);
                    const float a = d * (float)scv[8 * n + 2 * p + ks];
                    int8 B;
                    for (int i = 0; i < 8; i++) {
                        const int sh = 16 * (i & 1);
                        const uint lv = L[i >> 1] >> (sh + 4 * (p >> 1)), hv = Hh[i >> 1] >> (sh + 2 * p);
                        const int c0 = (int)((lv & 15) | ((hv & 3) << 4)) - 32;
                        const int c1 = (int)(((lv >> 8) & 15) | (((hv >> 8) & 3) << 4)) - 32;
                        B[i] = (int)bfpair((float)c0 * a, (float)c1 * a);
                    }
                    BF_STEP(B, 256 * sb + 128 * n + 32 * p + 16 * ks)
                }
    }
    BF_STORE
}

/* fp32 rows -> bf16 rows (the prompt products' activations): n values */
kernel void k_tobf16(global const float* x, long n, global ushort* xb) {
    const long i = get_global_id(0);
    if (i < n) xb[i] = intel_convert_bfloat16_as_ushort(x[i]);
}

/* ---------------------------------------------------------------- int8 prompt products, 2-D block reads
   gemmi_q4k / gemmi_q6k: the arithmetic of gemm_q4k / gemm_q6k (int8 DPAS, exact integer sums per scale group), with
   the activations read as 2-D blocks of 32 tokens x 32 values (one read per four DPAS A tiles) and GI tokens per
   sub-group (-DGI=32 or 64). A work-group of 256 / GI sub-groups covers 256 tokens: grid ((R + 15) / 16,
   (T + 255) / 256), local 16 * 256 / GI. xq rows are K bytes (surface height Tp >= T, rows past T read as 0). */
#ifndef GI
#define GI 32
#endif
#define GI_HEAD                                                                                                    \
    const int l = get_sub_group_local_id(), r = get_group_id(0) * 16 + l;                                          \
    const int t0 = (get_group_id(1) * (get_local_size(0) / SGS) + get_sub_group_id()) * GI;                       \
    if (t0 >= T) return;                                                                                           \
    const int nb = K >> 8, rr = min(r, R - 1);                                                                     \
    float A[GI];                                                                                                   \
    for (int t = 0; t < GI; t++) A[t] = 0.f;
/* the A tiles of tokens t0 .. t0 + GI - 1, values k0 .. k0 + 31 */
#define GI_LOAD(at, k0)                                                                                            \
    for (int g4 = 0; g4 < GI / 32; g4++) {                                                                         \
        ushort a32[32];                                                                                            \
        intel_sub_group_2d_block_read_8b_32r32x1c((global void*)xq, K, Tp, K, (int2)((k0), t0 + 32 * g4), a32);    \
        for (int q4 = 0; q4 < 4; q4++)                                                                             \
            for (int m = 0; m < 8; m++) at[4 * g4 + q4][m] = as_short(a32[8 * q4 + m]);                           \
    }
#define GI_STORE                                                                                                   \
    if (r < R)                                                                                                     \
        for (int t = 0; t < GI && t0 + t < T; t++) {                                                               \
            global float* o = y + (long)(t0 + t) * ystride + r;                                                    \
            *o = acc ? *o + A[t] : A[t];                                                                           \
        }

REQ kernel void gemmi_q4k(global const uchar* QS, global const uchar* HD, int R, int K, global const char* xq, int Tp,
                          global const float* xs, global const int* sx, int T, global float* y, int ystride, int acc) {
    GI_HEAD
    for (int sb = 0; sb < nb; sb++) {
        const uint4 h = vload4(0, (global const uint*)(HD + ((long)rr * nb + sb) * 16));
        int sc[8], mn[8];
        for (int j = 0; j < 8; j++) {
            const int k = j & 3, u = j >> 2;
            const int x = (h.s1 >> (8 * k)) & 255, yy = (h.s2 >> (8 * k)) & 255, z = (h.s3 >> (8 * k)) & 255;
            sc[j] = ((u ? z : x) & 15) | ((x >> (2 * u)) & 48);
            mn[j] = ((u ? (z >> 4) : yy) & 15) | ((yy >> (2 * u)) & 48);
        }
        const float d = h2f((ushort)(h.s0 & 0xFFFF)), dm = h2f((ushort)(h.s0 >> 16));
        int I[GI];
        for (int t = 0; t < GI; t++) I[t] = 0;
        global const uint* q = (global const uint*)(QS + ((long)rr * nb + sb) * 128);
        for (int c = 0; c < 4; c++) {
            const uint8 w = vload8(c, q);
            const uint8 lo = w & (uint8)0x0F0F0F0Fu, hi = (w >> 4) & (uint8)0x0F0F0F0Fu;
            const int k0 = 256 * sb + 64 * c;
            short8 a0[GI / 8], a1[GI / 8];
            GI_LOAD(a0, k0)
            GI_LOAD(a1, k0 + 32)
            for (int tt = 0; tt < GI / 8; tt++) {
                const int8 p0 = intel_sub_group_i8_u8_matrix_mad_k32(a0[tt], lo, (int8)0);
                const int8 p1 = intel_sub_group_i8_u8_matrix_mad_k32(a1[tt], hi, (int8)0);
                for (int m = 0; m < 8; m++) I[8 * tt + m] += p0[m] * sc[2 * c] + p1[m] * sc[2 * c + 1];
            }
        }
        for (int t = 0; t < GI; t++) {
            const int tc = min(t0 + t, T - 1);
            global const int* s = sx + (long)tc * (K >> 5) + 8 * sb;
            const int4 s0 = vload4(0, s), s1 = vload4(1, s);
            const int N = s0.s0 * mn[0] + s0.s1 * mn[1] + s0.s2 * mn[2] + s0.s3 * mn[3] +
                          s1.s0 * mn[4] + s1.s1 * mn[5] + s1.s2 * mn[6] + s1.s3 * mn[7];
            const float dx = xs[(long)tc * nb + sb];
            A[t] += (float)I[t] * (d * dx) - (float)N * (dm * dx);
        }
    }
    GI_STORE
}

REQ kernel void gemmi_q6k(global const uchar* QL, global const uchar* QH, global const char* SC, global const ushort* D,
                          int R, int K, global const char* xq, int Tp, global const float* xs, global const int* sx,
                          int T, global float* y, int ystride, int acc) {
    GI_HEAD
    for (int sb = 0; sb < nb; sb++) {
        const long blk = (long)rr * nb + sb;
        global const uint* ql = (global const uint*)(QL + blk * 128);
        global const uint* qh = (global const uint*)(QH + blk * 64);
        const int16 scv = convert_int16(vload16(0, SC + blk * 16));
        const float d = h2f(D[blk]);
        int I[GI];
        for (int t = 0; t < GI; t++) I[t] = 0;
        for (int n = 0; n < 2; n++) {
            const uint8 hb = vload8(n, qh);
            for (int p = 0; p < 4; p++) {
                const uint8 lb = vload8(2 * n + (p & 1), ql);
                const uint8 code = ((lb >> (uint8)(4 * (p >> 1))) & (uint8)0x0F0F0F0Fu) |
                                   (((hb >> (uint8)(2 * p)) & (uint8)0x03030303u) << (uint8)4);
                int8 c;
                c.s0 = s6(code.s0); c.s1 = s6(code.s1); c.s2 = s6(code.s2); c.s3 = s6(code.s3);
                c.s4 = s6(code.s4); c.s5 = s6(code.s5); c.s6 = s6(code.s6); c.s7 = s6(code.s7);
                const int8 c0 = (int8)(c.s0, c.s1, c.s2, c.s3, 0, 0, 0, 0);
                const int8 c1 = (int8)(0, 0, 0, 0, c.s4, c.s5, c.s6, c.s7);
                const int g = 8 * n + 2 * p;
                const int sa = scv[g], sbb = scv[g + 1];
                short8 a[GI / 8];
                GI_LOAD(a, 256 * sb + 128 * n + 32 * p)
                for (int tt = 0; tt < GI / 8; tt++) {
                    const int8 p0 = intel_sub_group_i8_i8_matrix_mad_k32(a[tt], c0, (int8)0);
                    const int8 p1 = intel_sub_group_i8_i8_matrix_mad_k32(a[tt], c1, (int8)0);
                    for (int m = 0; m < 8; m++) I[8 * tt + m] += p0[m] * sa + p1[m] * sbb;
                }
            }
        }
        for (int t = 0; t < GI; t++) A[t] += (float)I[t] * (d * xs[(long)min(t0 + t, T - 1) * nb + sb]);
    }
    GI_STORE
}

/* ---------------------------------------------------------------- bf16 prompt products without float dequantization
   gemmc_q4k / gemmc_q6k: the B operand is built by integer ops only: the bf16 bits 0x4300 | q are exactly 128 + q
   (q < 128), so a DPAS step gives sum x (128 + q); the per-row scales and the offsets are applied once per scale
   group: Q4_K  C += d sc (P - 128 S32) - dm m S32   (P over the group's 32 values),
          Q6_K  C += d sc (P - 160 S16)              (P over the group's 16 values; q = code, code - 32 is the weight).
   ST [K / 16][Tp] = the sums of the bf16 activations per 16 values (k_sum16), Tp a multiple of 8 >= T. */
REQ kernel void k_sum16(global const ushort* xb, int T, int K, int Tp, global float* ST) {
    const long i = get_global_id(0), n = (long)T * (K / 16);
    if (i >= n) return;
    const int t = i / (K / 16), g = i % (K / 16);
    const uint8 v = vload8(0, (global const uint*)(xb + (long)t * K + 16 * g));
    float s = 0.f;
    for (int k = 0; k < 8; k++) s += as_float(v[k] << 16) + as_float(v[k] & 0xFFFF0000u);
    ST[(long)g * Tp + t] = s;
}
#define BC_STEP(B, k0, TM)                                                                                         \
    {                                                                                                              \
        for (int h2 = 0; h2 < BT / 32; h2++) {                                                                     \
            ushort a32[32];                                                                                        \
            intel_sub_group_2d_block_read_16b_32r16x1c((global void*)xb, 2 * K, Tp, 2 * K,                         \
                                                       (int2)((k0), t0 + 32 * h2), a32);                           \
            for (int q4 = 0; q4 < 4; q4++) {                                                                       \
                short8 a;                                                                                          \
                for (int m = 0; m < 8; m++) a[m] = as_short(a32[8 * q4 + m]);                                      \
                TM[4 * h2 + q4] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, B, TM[4 * h2 + q4]);                \
            }                                                                                                      \
        }                                                                                                          \
    }
/* the activation sums of tokens t0 + 8 i .. + 7 for the 16-value group g */
#define S16(i, g) vload8(0, ST + (long)(g) * Tp + t0 + 8 * (i))

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemmc_q4k(global const uchar* QS, global const uchar* HD, int R, int K, global const ushort* xb, int Tp,
                      int T, global const float* ST, global float* y, int ystride, int acc) {
    BF_HEAD
    for (int sb = 0; sb < nb; sb++) {
        const uint4 h = vload4(0, (global const uint*)(HD + ((long)rr * nb + sb) * 16));
        const float d = h2f((ushort)(h.s0 & 0xFFFF)), dm = h2f((ushort)(h.s0 >> 16));
        global const uint* q = (global const uint*)(QS + ((long)rr * nb + sb) * 128);
        for (int c = 0; c < 4; c++) {
            const uint8 w = vload8(c, q);
            for (int hf = 0; hf < 2; hf++) {
                const int j = 2 * c + hf, k = j & 3, u = j >> 2;
                const int x = (h.s1 >> (8 * k)) & 255, yy = (h.s2 >> (8 * k)) & 255, z = (h.s3 >> (8 * k)) & 255;
                const float a = d * (float)(((u ? z : x) & 15) | ((x >> (2 * u)) & 48));
                const float b = dm * (float)(((u ? (z >> 4) : yy) & 15) | ((yy >> (2 * u)) & 48));
                float8 TM[BT / 8];
                for (int i = 0; i < BT / 8; i++) TM[i] = (float8)0.f;
                for (int ks = 0; ks < 2; ks++) {
                    int8 B;
                    for (int i = 0; i < 8; i++) {
                        const uint v = (w[4 * ks + (i >> 1)] >> (16 * (i & 1) + 4 * hf));
                        B[i] = (int)(0x43004300u | (v & 15u) | (((v >> 8) & 15u) << 16));
                    }
                    BC_STEP(B, 256 * sb + 32 * j + 16 * ks, TM)
                }
                const int g = (256 * sb + 32 * j) / 16;
                const float off = 128.f * a + b;
                for (int i = 0; i < BT / 8; i++) C[i] += a * TM[i] - off * (S16(i, g) + S16(i, g + 1));
            }
        }
    }
    BF_STORE
}

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemmc_q6k(global const uchar* QL, global const uchar* QH, global const char* SC, global const ushort* D,
                      int R, int K, global const ushort* xb, int Tp, int T, global const float* ST, global float* y,
                      int ystride, int acc) {
    BF_HEAD
    for (int sb = 0; sb < nb; sb++) {
        const long blk = (long)rr * nb + sb;
        global const uint* ql = (global const uint*)(QL + blk * 128);
        global const uint* qh = (global const uint*)(QH + blk * 64);
        const int16 scv = convert_int16(vload16(0, SC + blk * 16));
        const float d = h2f(D[blk]);
        for (int n = 0; n < 2; n++)
            for (int p = 0; p < 4; p++)
                for (int ks = 0; ks < 2; ks++) {
                    const uint4 L = vload4(0, ql + (64 * n + 32 * (p & 1) + 16 * ks) / 4);
                    const uint4 Hh = vload4(0, qh + (32 * n + 16 * ks) / 4);
                    const float a = d * (float)scv[8 * n + 2 * p + ks];
                    int8 B;
                    for (int i = 0; i < 8; i++) {
                        const int sh = 16 * (i & 1);
                        const uint lv = L[i >> 1] >> (sh + 4 * (p >> 1)), hv = Hh[i >> 1] >> (sh + 2 * p);
                        const uint c0 = (lv & 15u) | ((hv & 3u) << 4), c1 = ((lv >> 8) & 15u) | (((hv >> 8) & 3u) << 4);
                        B[i] = (int)(0x43004300u | c0 | (c1 << 16));
                    }
                    float8 TM[BT / 8];
                    for (int i = 0; i < BT / 8; i++) TM[i] = (float8)0.f;
                    const int k0 = 256 * sb + 128 * n + 32 * p + 16 * ks;
                    BC_STEP(B, k0, TM)
                    for (int i = 0; i < BT / 8; i++) C[i] += a * (TM[i] - 160.f * S16(i, k0 / 16));
                }
    }
    BF_STORE
}

/* ---------------------------------------------------------------- gemmd: prompt products with shared dequantization
   gemmb dequantizes each weight tile once per 64-token tile, so a 256-token chunk dequantizes every weight 4 times.
   gemmd: a work-group of 8 sub-groups covers 32 rows x 256 tokens (sub-group sg: row tile sg & 1, token tile sg >> 1);
   per 256-value super-block the sub-groups dequantize the 32 rows' 16 K steps once into local memory (as DPAS B
   operands: sub-group (rt, tt) does K steps 4 tt .. 4 tt + 3 of row tile rt), then each multiplies them with its 64
   tokens. Grid ((T + 255) / 256, (R + 31) / 32), local 128. */
#define GD_HEAD                                                                                                    \
    const int l = get_sub_group_local_id(), sg = get_sub_group_id(), rt = sg & 1, tt = sg >> 1;                   \
    const int r = get_group_id(1) * 32 + 16 * rt + l, rr = min(r, R - 1);                                         \
    const int t0 = get_group_id(0) * 256 + 64 * tt, nb = K >> 8;                                                  \
    local uint Bs[2][16][8][16];                                                                                   \
    float8 C[8];                                                                                                   \
    for (int i = 0; i < 8; i++) C[i] = (float8)0.f;
/* after the B operands of super-block sb are in Bs: the 16 K steps for this sub-group's 64 tokens */
#define GD_MMA(sb)                                                                                                 \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                  \
    for (int s = 0; s < 16; s++) {                                                                                 \
        int8 B;                                                                                                    \
        for (int v = 0; v < 8; v++) B[v] = (int)Bs[rt][s][v][l];                                                   \
        for (int h2 = 0; h2 < 2; h2++) {                                                                           \
            ushort a32[32];                                                                                        \
            intel_sub_group_2d_block_read_16b_32r16x1c((global void*)xb, 2 * K, Tp, 2 * K,                         \
                                                       (int2)(256 * (sb) + 16 * s, t0 + 32 * h2), a32);           \
            for (int q4 = 0; q4 < 4; q4++) {                                                                       \
                short8 a;                                                                                          \
                for (int m = 0; m < 8; m++) a[m] = as_short(a32[8 * q4 + m]);                                      \
                C[4 * h2 + q4] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, B, C[4 * h2 + q4]);                  \
            }                                                                                                      \
        }                                                                                                          \
    }                                                                                                              \
    barrier(CLK_LOCAL_MEM_FENCE);
#define GD_STORE                                                                                                   \
    if (r < R)                                                                                                     \
        for (int i = 0; i < 8; i++)                                                                                \
            for (int m = 0; m < 8; m++) {                                                                          \
                const int t = t0 + 8 * i + m;                                                                      \
                if (t >= T) continue;                                                                              \
                if (part) part[((long)get_group_id(2) * T + t) * R + r] = C[i][m];                                 \
                else { global float* o = y + (long)t * ystride + r; *o = acc ? *o + C[i][m] : C[i][m]; }           \
            }
/* the super-blocks of split get_group_id(2) of get_num_groups(2) (split-K: more work-groups for the few-row
   matrices; the partials go to part [splits][T][R] and k_ksum adds them) */
#define GD_SPLIT                                                                                                   \
    const int nsp = get_num_groups(2), sp = get_group_id(2);                                                       \
    const int sb0 = nb * sp / nsp, sb1 = nb * (sp + 1) / nsp;

/* split-K in one launch (cnt != NULL): every sub-group stores its partial, then counts its tile on cnt (zeroed once,
   reset by the last); the sub-group that arrives last adds the splits' partials in split order 0 .. ns - 1, the
   same order and arithmetic as k_ksum, so the result is bit-identical to gemm + k_ksum without the second launch */
#define KS_FIX(NI)                                                                                                     \
    if (part && cnt) {                                                                                                 \
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);                       \
        sub_group_barrier(CLK_GLOBAL_MEM_FENCE);                                                                       \
        const int ns = get_num_groups(2);                                                                              \
        const int id = (get_group_id(0) * get_num_groups(1) + get_group_id(1)) * (get_local_size(0) / SGS)             \
                       + get_sub_group_id();                                                                           \
        int c = 0;                                                                                                     \
        if (l == 0) {                                                                                                  \
            c = atomic_fetch_add_explicit((volatile global atomic_int*)(cnt + id), 1, memory_order_acq_rel,            \
                                          memory_scope_device);                                                        \
            if (c == ns - 1)                                                                                           \
                atomic_store_explicit((volatile global atomic_int*)(cnt + id), 0, memory_order_relaxed,                \
                                      memory_scope_device);                                                            \
        }                                                                                                              \
        c = sub_group_broadcast(c, 0);                                                                                 \
        if (c == ns - 1) {                                                                                             \
            atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);                   \
            if (r < R)                                                                                                 \
                for (int i = 0; i < (NI); i++)                                                                         \
                    for (int m = 0; m < 8; m++) {                                                                      \
                        const int t = t0 + 8 * i + m;                                                                  \
                        if (t >= T) continue;                                                                          \
                        float v = 0.f;                                                                                 \
                        for (int z = 0; z < ns; z++) v += part[((long)z * T + t) * R + r];                             \
                        global float* o = y + (long)t * ystride + r;                                                   \
                        *o = acc ? *o + v : v;                                                                         \
                    }                                                                                                  \
        }                                                                                                              \
    }

/* y[t * ystride + r] (+)= the sum over the splits of part [splits][T][R] */
kernel void k_ksum(global const float* part, int ns, int T, int R, global float* y, int ystride, int acc) {
    const long i = get_global_id(0);
    if (i >= (long)T * R) return;
    const int t = i / R, r = i % R;
    float v = 0.f;
    for (int z = 0; z < ns; z++) v += part[((long)z * T + t) * R + r];
    global float* o = y + (long)t * ystride + r;
    *o = acc ? *o + v : v;
}

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemmd_q4k(global const uchar* QS, global const uchar* HD, int R, int K, global const ushort* xb, int Tp,
                      int T, global float* y, int ystride, int acc, global float* part,
                      global int* cnt) {
    GD_HEAD
    GD_SPLIT
    for (int sb = sb0; sb < sb1; sb++) {
        const uint4 h = vload4(0, (global const uint*)(HD + ((long)rr * nb + sb) * 16));
        const float d = h2f((ushort)(h.s0 & 0xFFFF)), dm = h2f((ushort)(h.s0 >> 16));
        global const uint* q = (global const uint*)(QS + ((long)rr * nb + sb) * 128);
        for (int s = 4 * tt; s < 4 * tt + 4; s++) {          /* K step s: sub-block j = s / 2, half ks = s % 2 */
            const int j = s >> 1, ks = s & 1, c = j >> 1, hf = j & 1, k = j & 3, u = j >> 2;
            const uint8 w = vload8(c, q);
            const int x = (h.s1 >> (8 * k)) & 255, yy = (h.s2 >> (8 * k)) & 255, z = (h.s3 >> (8 * k)) & 255;
            const float a = d * (float)(((u ? z : x) & 15) | ((x >> (2 * u)) & 48));
            const float b = dm * (float)(((u ? (z >> 4) : yy) & 15) | ((yy >> (2 * u)) & 48));
            for (int i = 0; i < 8; i++) {
                const uint v = (w[4 * ks + (i >> 1)] >> (16 * (i & 1) + 4 * hf));
                Bs[rt][s][i][l] = bfpair((float)(v & 15) * a - b, (float)((v >> 8) & 15) * a - b);
            }
        }
        GD_MMA(sb)
    }
    GD_STORE
    KS_FIX(8)
}

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemmd_q6k(global const uchar* QL, global const uchar* QH, global const char* SC, global const ushort* D,
                      int R, int K, global const ushort* xb, int Tp, int T, global float* y, int ystride, int acc,
                      global float* part,
                      global int* cnt) {
    GD_HEAD
    GD_SPLIT
    for (int sb = sb0; sb < sb1; sb++) {
        const long blk = (long)rr * nb + sb;
        global const uint* ql = (global const uint*)(QL + blk * 128);
        global const uint* qh = (global const uint*)(QH + blk * 64);
        const float d = h2f(D[blk]);
        for (int s = 4 * tt; s < 4 * tt + 4; s++) {          /* K step s = 8 n + 2 p + ks */
            const int n = s >> 3, p = (s >> 1) & 3, ks = s & 1;
            const uint4 L = vload4(0, ql + (64 * n + 32 * (p & 1) + 16 * ks) / 4);
            const uint4 Hh = vload4(0, qh + (32 * n + 16 * ks) / 4);
            const float a = d * (float)SC[blk * 16 + 8 * n + 2 * p + ks];
            for (int i = 0; i < 8; i++) {
                const int sh = 16 * (i & 1);
                const uint lv = L[i >> 1] >> (sh + 4 * (p >> 1)), hv = Hh[i >> 1] >> (sh + 2 * p);
                const int c0 = (int)((lv & 15) | ((hv & 3) << 4)) - 32;
                const int c1 = (int)(((lv >> 8) & 15) | (((hv >> 8) & 3) << 4)) - 32;
                Bs[rt][s][i][l] = bfpair((float)c0 * a, (float)c1 * a);
            }
        }
        GD_MMA(sb)
    }
    GD_STORE
    KS_FIX(8)
}

/* ---------------------------------------------------------------- gemmbk: gemmb with split-K
   the few-row matrices (5,120 rows: 160 work-groups at T 256) get more work-groups: grid dimension 2 = split, each
   split takes its share of the super-blocks and writes partials to part [splits][T][R] (k_ksum adds them) */
#define BK_STORE                                                                                                   \
    if (r < R)                                                                                                     \
        for (int i = 0; i < BT / 8; i++)                                                                           \
            for (int m = 0; m < 8; m++) {                                                                          \
                const int t = t0 + 8 * i + m;                                                                      \
                if (t >= T) continue;                                                                              \
                if (part) part[((long)get_group_id(2) * T + t) * R + r] = C[i][m];                                 \
                else { global float* o = y + (long)t * ystride + r; *o = acc ? *o + C[i][m] : C[i][m]; }           \
            }

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemmbk_q4k(global const uchar* QS, global const uchar* HD, int R, int K, global const ushort* xb, int Tp,
                      int T, global float* y, int ystride, int acc,
                       global float* part,
                      global int* cnt) {
    BF_HEAD
    const int nsp = get_num_groups(2), sp = get_group_id(2);
    for (int sb = nb * sp / nsp; sb < nb * (sp + 1) / nsp; sb++) {
        const uint4 h = vload4(0, (global const uint*)(HD + ((long)rr * nb + sb) * 16));
        const float d = h2f((ushort)(h.s0 & 0xFFFF)), dm = h2f((ushort)(h.s0 >> 16));
        global const uint* q = (global const uint*)(QS + ((long)rr * nb + sb) * 128);
        for (int c = 0; c < 4; c++) {
            const uint8 w = vload8(c, q);
            for (int hf = 0; hf < 2; hf++) {
                const int j = 2 * c + hf, k = j & 3, u = j >> 2;
                const int x = (h.s1 >> (8 * k)) & 255, yy = (h.s2 >> (8 * k)) & 255, z = (h.s3 >> (8 * k)) & 255;
                const float a = d * (float)(((u ? z : x) & 15) | ((x >> (2 * u)) & 48));
                const float b = dm * (float)(((u ? (z >> 4) : yy) & 15) | ((yy >> (2 * u)) & 48));
                for (int ks = 0; ks < 2; ks++) {
                    int8 B;
                    for (int i = 0; i < 8; i++) {
                        const uint v = (w[4 * ks + (i >> 1)] >> (16 * (i & 1) + 4 * hf));
                        B[i] = (int)bfpair((float)(v & 15) * a - b, (float)((v >> 8) & 15) * a - b);
                    }
                    BF_STEP(B, 256 * sb + 32 * j + 16 * ks)
                }
            }
        }
    }
    BK_STORE
    KS_FIX(BT / 8)
}

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemmbk_q6k(global const uchar* QL, global const uchar* QH, global const char* SC, global const ushort* D,
                      int R, int K, global const ushort* xb, int Tp, int T, global float* y, int ystride, int acc,
                       global float* part,
                      global int* cnt) {
    BF_HEAD
    const int nsp = get_num_groups(2), sp = get_group_id(2);
    for (int sb = nb * sp / nsp; sb < nb * (sp + 1) / nsp; sb++) {
        const long blk = (long)rr * nb + sb;
        global const uint* ql = (global const uint*)(QL + blk * 128);
        global const uint* qh = (global const uint*)(QH + blk * 64);
        const int16 scv = convert_int16(vload16(0, SC + blk * 16));
        const float d = h2f(D[blk]);
        for (int n = 0; n < 2; n++)
            for (int p = 0; p < 4; p++)
                for (int ks = 0; ks < 2; ks++) {
                    const uint4 L = vload4(0, ql + (64 * n + 32 * (p & 1) + 16 * ks) / 4);
                    const uint4 Hh = vload4(0, qh + (32 * n + 16 * ks) / 4);
                    const float a = d * (float)scv[8 * n + 2 * p + ks];
                    int8 B;
                    for (int i = 0; i < 8; i++) {
                        const int sh = 16 * (i & 1);
                        const uint lv = L[i >> 1] >> (sh + 4 * (p >> 1)), hv = Hh[i >> 1] >> (sh + 2 * p);
                        const int c0 = (int)((lv & 15) | ((hv & 3) << 4)) - 32;
                        const int c1 = (int)(((lv >> 8) & 15) | (((hv >> 8) & 3) << 4)) - 32;
                        B[i] = (int)bfpair((float)c0 * a, (float)c1 * a);
                    }
                    BF_STEP(B, 256 * sb + 128 * n + 32 * p + 16 * ks)
                }
    }
    BK_STORE
    KS_FIX(BT / 8)
}

/* ---------------------------------------------------------------- bf16 x bf16 prompt products (the dequantize-once path)
   y [T][R] (+)= x [T][K] . W [R][K]^T with W already unpacked to bf16 in the DPAS B layout: Wp [K / 2][R] 32-bit words,
   word (kp, n) = W[n][2 kp] | W[n][2 kp + 1] << 16, so a plain 2-D block read of 8 x 16 words is one B operand (lane =
   row). Sub-group tile: 32 tokens x 64 rows (4 x 4 DPAS tiles; built with the large register file); work-group
   8 sub-groups = 64 tokens x 256 rows: grid ((T + 63) / 64, (R + 255) / 256), local 128. */
REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemm_bf16(global const uint* Wp, int R, int K, global const ushort* xb, int Tp, int T, global float* y,
                      int ystride, int acc) {
    const int l = get_sub_group_local_id(), sg = get_sub_group_id();
    const int t0 = get_group_id(0) * 64 + 32 * (sg & 1), r0 = get_group_id(1) * 256 + 64 * (sg >> 1);
    /* every loop over the register tiles is unrolled: w17's build (rolled loops) kept C, A and B in private memory,
       128 scratch stores + 128 loads per 16 DPAS; the four B reads go to separate registers before the DPAS */
    float8 C[4][4];
    __attribute__((opencl_unroll_hint)) for (int i = 0; i < 4; i++)
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < 4; j++) C[i][j] = (float8)0.f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        short8 a[4];
        intel_sub_group_2d_block_read_16b_32r16x1c((global void*)xb, 2 * K, Tp, 2 * K, (int2)(k0, t0), (private ushort*)a);
        int8 B[4];
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < 4; j++)
            intel_sub_group_2d_block_read_32b_8r16x1c((global void*)Wp, 4 * R, K / 2, 4 * R, (int2)(r0 + 16 * j, k0 / 2),
                                                      (private uint*)&B[j]);
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < 4; j++)
            __attribute__((opencl_unroll_hint)) for (int q = 0; q < 4; q++)
                C[q][j] = intel_sub_group_bf16_bf16_matrix_mad_k16(a[q], B[j], C[q][j]);
    }
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < 4; j++) {
        const int r = r0 + 16 * j + l;
        if (r >= R) continue;
        __attribute__((opencl_unroll_hint)) for (int q = 0; q < 4; q++)
            __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++) {
                const int t = t0 + 8 * q + m;
                if (t < T) { global float* o = y + (long)t * ystride + r; *o = acc ? *o + C[q][j][m] : C[q][j][m]; }
            }
    }
}

/* fill n 32-bit words with pseudo-random bf16 pairs of small values (timing runs) */
kernel void k_fillbf(global uint* w, long n, uint seed) {
    const long i = get_global_id(0);
    if (i >= n) return;
    uint h = (uint)i * 2654435761u ^ seed;
    h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
    w[i] = (h & 0x807F807Fu) | 0x3C003C00u;                 /* sign, a few mantissa bits, exponent near 1/128 */
}
