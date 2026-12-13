/* inkling.cl - Kindi on Intel Arc: the kernels of Inkling 2 Mini (GGUF inkling2_loop) besides attention.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.

   The math is the one of Kindi's CPU engine (kindi/inkling2_cpu.c) and of the numpy reference
   (kindi/arc/inkling_ref.py). Activations of the quantized products are int8 per 32 values with an fp16 scale
   (dx = fp16(amax / 127), q = round(x / dx)), as the CPU engine's q8_quantize; per 32-value block the integer dot
   with the weight codes is exact. Rows are D = 2304 wide; T tokens per call. */

#include "moe.cl"            /* kq.cl (SGS, REQ, h2f, the bf16 tiles) and the MoE prompt kernels (k_moe_tiles,
                                k_moe_gather, the MG_* gathered-tile macros) */
#define IKD 2304
#define IKHD 128

/* f (>= 0) rounded to the nearest fp16 value (ties to even), in bit operations: f2h2f's vstore_half_rte / vload_half
   pair kept the fp32 value on this compiler (moe-w7: every scale differed from numpy's fp16 rounding) */
inline float rnd_f16(float f) {
    const uint u = as_uint(f);
    const int e = (int)((u >> 23) & 255) - 127;
    if (e >= 16) return f;                                   /* (scales never reach the fp16 range end) */
    if (e < -25) return 0.f;
    if (e == -25) return (u & 0x7FFFFF) ? 0x1p-24f : 0.f;   /* [2^-25, 2^-24): 2^-24 above the tie, 0 at it */
    const int sh = e >= -14 ? 13 : -1 - e;                   /* the dropped bits: fp16 ulp 2^(e-10), or 2^-24 */
    const uint mask = (1u << sh) - 1, half_ = 1u << (sh - 1), low = u & mask;
    uint m = u & ~mask;
    if (low > half_ || (low == half_ && ((m >> sh) & 1))) m += 1u << sh;
    return as_float(m);
}

/* ---------------------------------------------------------------- activations
   one sub-group per 32-value block (2 values per lane): x [n] -> xq [n] int8, xs [n / 32] (fp16-rounded scale) */
REQ kernel void ik_quant32(global const float* x, int nblk, global char* xq, global float* xs) {
    const int b = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (b >= nblk) return;
    const int l = get_sub_group_local_id();
    const float2 v = vload2(l, x + 32 * (long)b);
    const float am = sub_group_reduce_max(fmax(fabs(v.x), fabs(v.y)));
    const float sc = am / 127.f, is = sc != 0.f ? 1.f / sc : 0.f;
    if (l == 0) xs[b] = rnd_f16(sc);
    xq[32 * (long)b + 2 * l] = (char)rint(v.x * is);
    xq[32 * (long)b + 2 * l + 1] = (char)rint(v.y * is);
}

/* ---------------------------------------------------------------- Q8_0 x int8/32
   planes QS [R][K] int8, DW [R][K / 32] fp16 (K a multiple of 32); one sub-group per row, lane l takes 16 values of each 256 (block
   l / 2). y[c * ystride + row] (+)= W[row] . x[c] for c < NC */
#define I8_BODY(NC)                                                                                                \
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();                              \
    if (row >= R) return;                                                                                          \
    const int l = get_sub_group_local_id(), nb = (K + 255) >> 8;                                                           \
    global const char* qs = QS + (long)row * K + 16 * l;                                                           \
    global const ushort* dd = DW + (long)row * (K >> 5) + (l >> 1);                                                \
    float A[NC];                                                                                                   \
    for (int c = 0; c < NC; c++) A[c] = 0.f;                                                                       \
    for (int sb = 0; sb < nb; sb++) {                                                                              \
        if (256 * sb + 16 * l >= K) break;          /* K a multiple of 32: 1,152 ends in half a block */            \
        const uint4 w = vload4(0, (global const uint*)(qs + 256 * sb));                                            \
        const float d = h2f(dd[8 * sb]);                                                                           \
        for (int c = 0; c < NC; c++) {                                                                             \
            const uint4 xv = vload4(0, (global const uint*)(xq + (long)c * K + 256 * sb + 16 * l));                \
            const int I = dot_4x8packed_ss_int(w.s0, xv.s0) + dot_4x8packed_ss_int(w.s1, xv.s1) +                  \
                          dot_4x8packed_ss_int(w.s2, xv.s2) + dot_4x8packed_ss_int(w.s3, xv.s3);                   \
            A[c] += (float)I * (d * xs[(long)c * (K >> 5) + 8 * sb + (l >> 1)]);                                   \
        }                                                                                                          \
    }                                                                                                              \
    for (int c = 0; c < NC; c++) {                                                                                 \
        const float s = sub_group_reduce_add(A[c]);                                                                \
        if (l == 0) { global float* o = y + (long)c * ystride + row; *o = acc ? *o + s : s; }                     \
    }
#define I8(NC) REQ kernel void ik_q80_##NC(global const char* QS, global const ushort* DW, int R, int K,            \
    global const char* xq, global const float* xs, global float* y, int ystride, int acc) { I8_BODY(NC) }
I8(1) I8(2) I8(3) I8(4) I8(5) I8(6) I8(8)

/* ---------------------------------------------------------------- NVFP4 x int8/32 (the experts)
   block of 64 values: 4 ue4m3 scales (one per 16) + 32 bytes: sub-block s, byte k: value k (low nibble) and k + 8
   (high nibble). Planes: SC [R][K / 64][4] (uchar), QB [R][K / 64][32]; the value of code c is FP4[c] * ue4m3(s)
   * the expert scale. One sub-group per row; lane l takes sub-block l & 3 of block 4 * j + (l >> 2): 16 values,
   whose activations lie in one 32-block. Pairs as in kindi/arc/moe.cl: dimension 1 = pair pr, expert ids[pr],
   activation row pr / XR; ESC [E]: the expert scales (or 0: none) */
constant char FP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
inline float ue4m3(uint x) {           /* x 0 .. 255 (bit 7 unused); 0x7F: NaN code -> 0; times 0.5 */
    if (x == 0 || x == 0x7F) return 0.f;
    const uint e = (x >> 3) & 15, m = x & 7;
    return e == 0 ? (float)m * 0x1p-10f : as_float(((e + 119u) << 23) | (m << 20));   /* 2^(e-8) (1 + m/8) */
}
REQ kernel void ik_nv_pairs(global const uchar* SC0, global const uchar* QB0, int R, int K, global const int* ids,
                            int XR, global const float* ESC, global const char* XQ0, global const float* XS0,
                            global float* Y0, int ystride) {
    const int pr = get_group_id(1), ex = ids[pr], xr = pr / XR;
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (row >= R) return;
    /* lane l: block l / 2 of every 8, its sub-blocks 2 (l & 1) and 2 (l & 1) + 1 (16 code bytes, 32 values, one
       activation 32-block) */
    const int l = get_sub_group_local_id(), hb = l & 1, nb = K >> 6;
    const long rb = (long)ex * R + row;
    global const uchar* sc = SC0 + rb * nb * 4 + 2 * hb;
    global const uchar* qb = QB0 + rb * nb * 32 + 16 * hb;
    global const char* xq = XQ0 + (long)xr * K;
    global const float* xs = XS0 + (long)xr * (K >> 5);
    float A = 0.f;
    for (int j = l >> 1; j < nb; j += 8) {
        const uint4 q = vload4(0, (global const uint*)(qb + 32 * j));
        const int k0 = 64 * j + 32 * hb;
        const char16 x16 = vload16(0, xq + k0), y16 = vload16(0, xq + k0 + 16);
        const uchar2 s2 = vload2(0, sc + 4 * j);
        int I0 = 0, I1 = 0;
        for (int k = 0; k < 8; k++) {
            const uint b0 = ((k < 4 ? q.x : q.y) >> (8 * (k & 3))) & 255;      /* sub-block 2 hb */
            const uint b1 = ((k < 4 ? q.z : q.w) >> (8 * (k & 3))) & 255;      /* sub-block 2 hb + 1 */
            I0 += (int)FP4[b0 & 15] * (int)x16[k] + (int)FP4[b0 >> 4] * (int)x16[k + 8];
            I1 += (int)FP4[b1 & 15] * (int)y16[k] + (int)FP4[b1 >> 4] * (int)y16[k + 8];
        }
        A += ((float)I0 * ue4m3(s2.x) + (float)I1 * ue4m3(s2.y)) * xs[k0 >> 5];
    }
    A = sub_group_reduce_add(A);
    if (get_sub_group_local_id() == 0) Y0[(long)pr * ystride + row] = A * (ESC ? ESC[ex] : 1.f);
}

/* Q8_0 experts (the down products of the Q5_K layers): per pair, as ik_q80_1 on the expert's planes */
REQ kernel void ik_q80_pairs(global const char* QS0, global const ushort* DW0, int R, int K, global const int* ids,
                             int XR, global const char* XQ0, global const float* XS0, global float* Y0, int ystride) {
    const int pr = get_group_id(1), ex = ids[pr], xr = pr / XR;
    global const char* QS = QS0 + (long)ex * R * K;
    global const ushort* DW = DW0 + (long)ex * R * (K >> 5);
    global const char* xq = XQ0 + (long)xr * K;
    global const float* xs = XS0 + (long)xr * (K >> 5);
    global float* y = Y0 + (long)pr * ystride;
    const int acc = 0;
    I8_BODY(1)
}

/* Q5_K experts (gate | up of 4 layers), raw 176-byte blocks [R][K / 256] per expert: d, dmin (fp16), 12 bytes of
   six-bit scales / mins (the Q4_K packing), qh [32], qs [128]. Value 64 g + 32 h + i of a block (h = 0: low nibble of
   qs[32 g + i], h = 1: high nibble) + 16 * bit (2 g + h) of qh[i]; w = d * sc_j * code - dmin * mn_j, j = 2 g + h.
   Lane l: sub-block j = l / 2 of every block, its values 16 (l & 1) .. + 15; per 32-value sub-block the sums
   I = sum(code * x) and N = sum(x) are exact */
REQ kernel void ik_q5k_pairs(global const uchar* W0, int R, int K, global const int* ids, int XR,
                             global const char* XQ0, global const float* XS0, global float* Y0, int ystride) {
    const int pr = get_group_id(1), ex = ids[pr], xr = pr / XR;
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (row >= R) return;
    const int l = get_sub_group_local_id(), j = l >> 1, hf = l & 1, g = j >> 1, hb = j & 1, nb = K >> 8;
    global const uchar* wr = W0 + ((long)ex * R + row) * nb * 176;
    global const char* xq = XQ0 + (long)xr * K;
    global const float* xs = XS0 + (long)xr * (K >> 5);
    float A = 0.f;
    for (int b = 0; b < nb; b++) {
        global const uchar* B = wr + 176 * b;
        const float d = h2f(*(global const ushort*)B), dm = h2f(*(global const ushort*)(B + 2));
        global const uchar* q = B + 4;
        const int k = j & 3, u = j >> 2;
        const int x = q[k], yy = q[4 + k], z = q[8 + k];
        const int sc = ((u ? z : x) & 15) | ((x >> (2 * u)) & 48);
        const int mn = ((u ? (z >> 4) : yy) & 15) | ((yy >> (2 * u)) & 48);
        global const uchar* qh = B + 16 + 16 * hf;
        global const uchar* qs = B + 48 + 32 * g + 16 * hf;
        global const char* xv = xq + 256 * b + 32 * j + 16 * hf;
        int I = 0, N = 0;
        for (int i = 0; i < 16; i++) {
            const int code = (hb ? (qs[i] >> 4) : (qs[i] & 15)) | (((qh[i] >> (2 * g + hb)) & 1) << 4);
            I += code * (int)xv[i];
            N += (int)xv[i];
        }
        A += xs[8 * b + j] * ((float)I * (d * (float)sc) - (float)N * (dm * (float)mn));
    }
    A = sub_group_reduce_add(A);
    if (l == 0) Y0[(long)pr * ystride + row] = A;
}

/* token rows: h [T][D] = rms(Q8_0 row prm[1 + t] of the table, w); one work-group of 256 lanes per token */
kernel void ik_embed(global const char* QS, global const ushort* DW, global const int* prm, global const float* w,
                     float eps, global float* h) {
    const int t = get_group_id(0), i = get_local_id(0), id = prm[1 + t];
    float v[IKD / 256];
    float ss = 0.f;
    for (int k = 0; k < IKD / 256; k++) {
        const int c = i + 256 * k;
        v[k] = (float)QS[(long)id * IKD + c] * h2f(DW[(long)id * (IKD / 32) + c / 32]);
        ss += v[k] * v[k];
    }
    const float r = 1.f / sqrt(work_group_reduce_add(ss) / (float)IKD + eps);
    for (int k = 0; k < IKD / 256; k++) h[(long)t * IKD + i + 256 * k] = v[k] * r * w[i + 256 * k];
}

/* ---------------------------------------------------------------- norms, mixes, controllers
   rms rows: y = x * rsqrt(mean(x^2) + eps) (* w); one work-group of 256 lanes per row (9 values per lane) */
#define RLANES 256
inline float wg_ss(const float* v) {
    float s = 0.f;
    for (int k = 0; k < IKD / RLANES; k++) s += v[k] * v[k];
    return work_group_reduce_add(s);
}
kernel void ik_rms(global const float* x, int xstride, global const float* w, float eps, global float* y,
                   int ystride) {
    const int t = get_group_id(0), i = get_local_id(0);
    float v[IKD / RLANES];
    for (int k = 0; k < IKD / RLANES; k++) v[k] = x[(long)t * xstride + i + RLANES * k];
    const float r = 1.f / sqrt(wg_ss(v) / (float)IKD + eps);
    for (int k = 0; k < IKD / RLANES; k++)
        y[(long)t * ystride + i + RLANES * k] = w ? v[k] * r * w[i + RLANES * k] : v[k] * r;
}

/* the mix: blocks B [nblk][Tb][D] (rows of this call at row offset 0, stride Tb), the current rows cur [T][D],
   queries Q [nq][D] -> row q * sq + t * st of out = sum_s softmax_s(normed_s . q / sqrt(D)) normed_s. One
   work-group per token */
kernel void ik_mix(global const float* B, int nblk, int Tb, global const float* cur, global const float* Qw, int nq,
                   float eps, global float* out, int sq, int st) {
    const int t = get_group_id(0), i = get_local_id(0);
    float nv[9][IKD / RLANES];
    local float red[16];
    const int ns = nblk + 1;
    for (int s = 0; s < ns; s++) {
        global const float* src = s < nblk ? B + ((long)s * Tb + t) * IKD : cur + (long)t * IKD;
        for (int k = 0; k < IKD / RLANES; k++) nv[s][k] = src[i + RLANES * k];
        const float r = 1.f / sqrt(wg_ss(nv[s]) / (float)IKD + eps);
        for (int k = 0; k < IKD / RLANES; k++) nv[s][k] *= r;
    }
    const float isd = 1.f / sqrt((float)IKD);
    for (int q = 0; q < nq; q++) {
        float sc[9], mx = -INFINITY;
        for (int s = 0; s < ns; s++) {
            float p = 0.f;
            for (int k = 0; k < IKD / RLANES; k++) p += nv[s][k] * Qw[(long)q * IKD + i + RLANES * k];
            sc[s] = work_group_reduce_add(p) * isd;
            mx = fmax(mx, sc[s]);
        }
        float sum = 0.f;
        for (int s = 0; s < ns; s++) { sc[s] = exp(sc[s] - mx); sum += sc[s]; }
        for (int k = 0; k < IKD / RLANES; k++) {
            float o = 0.f;
            for (int s = 0; s < ns; s++) o += (sc[s] / sum) * nv[s][k];
            out[((long)q * sq + (long)t * st) * IKD + i + RLANES * k] = o;
        }
    }
}

/* the controller's input [T][2D] = [rms(x) | rms(msg)] (msg rows at stride mst) */
kernel void ik_ctrl_in(global const float* x, global const float* msg, int mst, float eps, global float* y) {
    const int t = get_group_id(0), i = get_local_id(0);
    float v[IKD / RLANES], m[IKD / RLANES];
    for (int k = 0; k < IKD / RLANES; k++) { v[k] = x[(long)t * IKD + i + RLANES * k]; m[k] = msg[(long)t * mst + i + RLANES * k]; }
    const float rv = 1.f / sqrt(wg_ss(v) / (float)IKD + eps), rm = 1.f / sqrt(wg_ss(m) / (float)IKD + eps);
    for (int k = 0; k < IKD / RLANES; k++) {
        y[(long)t * 2 * IKD + i + RLANES * k] = v[k] * rv;
        y[(long)t * 2 * IKD + IKD + i + RLANES * k] = m[k] * rm;
    }
}

/* x = (1 - tanh(fg)) x + tanh(gn) msg, elementwise over [T][D] (gf [T][2D] = gain | forget rows) */
kernel void ik_ctrl_apply(global float* x, global const float* msg, int mst, global const float* gf, int T) {
    const long gi = get_global_id(0);
    if (gi >= (long)T * IKD) return;
    const long t = gi / IKD, i = gi % IKD;
    x[gi] = (1.f - tanh(gf[t * 2 * IKD + IKD + i])) * x[gi] + tanh(gf[t * 2 * IKD + i]) * msg[t * mst + i];
}

/* fp32 / bf16 weights x fp32 rows: y [T][ystride] = W [R][K] . x [T][xstride] (K a multiple of 4); one sub-group per
   (row, 8 tokens), float4 pieces */
REQ kernel void ik_gemv_f32(global const float* W, int R, int K, global const float* x, int xstride, int T,
                            global float* y, int ystride) {
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (row >= R) return;
    const int l = get_sub_group_local_id(), tb = get_group_id(1) * 8, nt = min(8, T - tb);
    global const float4* w = (global const float4*)(W + (long)row * K);
    float a[8];
    for (int t = 0; t < 8; t++) a[t] = 0.f;
    for (int k = l; k < K / 4; k += SGS) {
        const float4 wv = w[k];
        for (int t = 0; t < 8; t++) {
            if (t >= nt) break;
            const float4 p = wv * vload4(k, x + (long)(tb + t) * xstride);
            a[t] += (p.x + p.y) + (p.z + p.w);
        }
    }
    for (int t = 0; t < 8; t++) {
        if (t >= nt) break;
        const float s = sub_group_reduce_add(a[t]);
        if (l == 0) y[(long)(tb + t) * ystride + row] = s;
    }
}
REQ kernel void ik_gemv_bf16(global const ushort* W, int R, int K, global const float* x, int xstride, int T,
                             global float* y, int ystride) {
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (row >= R) return;
    const int l = get_sub_group_local_id(), tb = get_group_id(1) * 8, nt = min(8, T - tb);
    float a[8];
    for (int t = 0; t < 8; t++) a[t] = 0.f;
    for (int k = l; k < K / 4; k += SGS) {
        const ushort4 wb = vload4(k, W + (long)row * K);
        const float4 wv = (float4)(as_float((uint)wb.x << 16), as_float((uint)wb.y << 16), as_float((uint)wb.z << 16),
                                   as_float((uint)wb.w << 16));
        for (int t = 0; t < 8; t++) {
            if (t >= nt) break;
            const float4 p = wv * vload4(k, x + (long)(tb + t) * xstride);
            a[t] += (p.x + p.y) + (p.z + p.w);
        }
    }
    for (int t = 0; t < 8; t++) {
        if (t >= nt) break;
        const float sum = sub_group_reduce_add(a[t]);
        if (l == 0) y[(long)(tb + t) * ystride + row] = sum;
    }
}

/* ---------------------------------------------------------------- prompt chunks (T > 8): the matrix units
   fp32 rows -> bf16 rows (n values) */
kernel void ik_tobf16(global const float* x, long n, global ushort* xb) {
    const long i = get_global_id(0);
    if (i < n) xb[i] = intel_convert_bfloat16_as_ushort(x[i]);
}

/* gathered expert tiles (moe.cl k_moe_tiles / k_moe_gather; xg = the bf16 rows in tile order) on the matrix units:
   NVFP4 (planes SC [E][R][K / 64][4], QB [E][R][K / 64][32]; the expert scale ESC[e] applied at the store), Q5_K
   (raw 176-byte blocks) and Q8_0 (planes; K a multiple of 32: 1,152 for the down products) */
#define IG_STORE(SCL)                                                                                              \
    if (r < R)                                                                                                     \
        for (int i = 0; i < BTE / 8; i++)                                                                          \
            for (int m = 0; m < 8; m++)                                                                            \
                if (8 * i + m < n) Y[(long)plist[t0 + 8 * i + m] * ystride + r] = C[i][m] * (SCL);

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void ik_gemmg_nv(global const uchar* SC0, global const uchar* QB0, int R, int K, global const int* tiles,
                        global const int* plist, global const ushort* xg, global float* Y, int ystride,
                        global const float* ESC) {
    MG_HEAD
    const int nb64 = K >> 6;
    global const uchar* sc = SC0 + ((long)ex * R + rr) * nb64 * 4;
    global const uchar* qb = QB0 + ((long)ex * R + rr) * nb64 * 32;
    for (int b = 0; b < nb64; b++) {
        for (int s = 0; s < 4; s++) {
            const float d = ue4m3(sc[4 * b + s]);
            const uint2 q = vload2(0, (global const uint*)(qb + 32 * b + 8 * s));
            int8 B;
            for (int i = 0; i < 8; i++) {
                const int bi = 2 * (i & 3);                 /* bytes bi, bi + 1: low nibbles (i < 4) or high */
                const uint b0 = ((bi < 4 ? q.x : q.y) >> (8 * (bi & 3))) & 255;
                const uint b1 = ((bi + 1 < 4 ? q.x : q.y) >> (8 * ((bi + 1) & 3))) & 255;
                const int c0 = i < 4 ? (b0 & 15) : (b0 >> 4), c1 = i < 4 ? (b1 & 15) : (b1 >> 4);
                B[i] = (int)bfpair((float)FP4[c0] * d, (float)FP4[c1] * d);
            }
            MG_STEP(B, 64 * b + 16 * s)
        }
    }
    IG_STORE(ESC ? ESC[ex] : 1.f)
}

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void ik_gemmg_q5k(global const uchar* W0, int R, int K, global const int* tiles, global const int* plist,
                         global const ushort* xg, global float* Y, int ystride) {
    MG_HEAD
    global const uchar* wr = W0 + ((long)ex * R + rr) * nb * 176;
    for (int b = 0; b < nb; b++) {
        global const uchar* Bk = wr + 176 * b;
        const float d = h2f(*(global const ushort*)Bk), dm = h2f(*(global const ushort*)(Bk + 2));
        global const uchar* q = Bk + 4;
        global const uchar* qh = Bk + 16;
        for (int j = 0; j < 8; j++) {
            const int k = j & 3, u = j >> 2, g = j >> 1, hb = j & 1;
            const int x = q[k], yy = q[4 + k], z = q[8 + k];
            const float a = d * (float)(((u ? z : x) & 15) | ((x >> (2 * u)) & 48));
            const float mb = dm * (float)(((u ? (z >> 4) : yy) & 15) | ((yy >> (2 * u)) & 48));
            global const uchar* qs = Bk + 48 + 32 * g;
            for (int ks = 0; ks < 2; ks++) {
                int8 B;
                for (int i = 0; i < 8; i++) {
                    const int i0 = 16 * ks + 2 * i, i1 = i0 + 1;
                    const int c0 = (hb ? (qs[i0] >> 4) : (qs[i0] & 15)) | (((qh[i0] >> (2 * g + hb)) & 1) << 4);
                    const int c1 = (hb ? (qs[i1] >> 4) : (qs[i1] & 15)) | (((qh[i1] >> (2 * g + hb)) & 1) << 4);
                    B[i] = (int)bfpair((float)c0 * a - mb, (float)c1 * a - mb);
                }
                MG_STEP(B, 256 * b + 32 * j + 16 * ks)
            }
        }
    }
    IG_STORE(1.f)
}

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void ik_gemmg_q80(global const char* QS0, global const ushort* D0, int R, int K, global const int* tiles,
                         global const int* plist, global const ushort* xg, global float* Y, int ystride) {
    MG_HEAD
    global const char* QS = QS0 + ((long)ex * R + rr) * K;
    global const ushort* DW = D0 + ((long)ex * R + rr) * (K >> 5);
    for (int j = 0; j < (K >> 5); j++) {
        const float a = h2f(DW[j]);
        for (int ks = 0; ks < 2; ks++) {
            const uint4 w = vload4(0, (global const uint*)(QS + 32 * j + 16 * ks));
            int8 B;
            for (int i = 0; i < 8; i++) {
                const int v = (int)(w[i >> 1] >> (16 * (i & 1)));
                B[i] = (int)bfpair((float)(char)(v & 255) * a, (float)(char)((v >> 8) & 255) * a);
            }
            MG_STEP(B, 32 * j + 16 * ks)
        }
    }
    IG_STORE(1.f)
}

/* ---------------------------------------------------------------- short convolutions
   x [T][C] (in place, row stride xs), 4 taps W [C][4], the kept inputs Hs [3][C] (updated); dyn [T][C / HD][4]
   (input-dependent taps of the full-attention K / V, or null): o = sum_j W[c][j] x_{t-3+j} + sum_j dyn[j] x_{t-j};
   x_t <- (x_t + o) * (dyn ? 1/3 : 1/sqrt(5)). One work-item per channel, the tokens in order */
kernel void ik_conv(global float* x, int xs, int C, int T, global const float* W, global float* Hs,
                    global const float* dyn) {
    const int c = get_global_id(0);
    if (c >= C) return;
    float x0 = Hs[c], x1 = Hs[C + c], x2 = Hs[2 * C + c];
    const float4 w = vload4(c, W);
    const float sc = dyn ? (1.f / 3.f) : (1.f / sqrt(5.f));
    const int nh = C / IKHD, h = c / IKHD;
    for (int t = 0; t < T; t++) {
        const float x3 = x[(long)t * xs + c];
        float o = x0 * w.x + x1 * w.y + x2 * w.z + x3 * w.w;
        if (dyn) {
            const float4 dt = vload4(t * nh + h, dyn);
            o += x3 * dt.x + x2 * dt.y + x1 * dt.z + x0 * dt.w;
        }
        x[(long)t * xs + c] = (x3 + o) * sc;
        x0 = x1; x1 = x2; x2 = x3;
    }
    Hs[c] = x0; Hs[C + c] = x1; Hs[2 * C + c] = x2;
}

/* ---------------------------------------------------------------- router and experts
   probs = sigmoid(logits [T][E]); the NU largest of probs + bias (ties: the lower index); weights = their probs *
   scale / sum. One work-group of E lanes per token */
kernel void ik_route(global const float* lg, global const float* bias, int E, int NU, float scale, global int* ids,
                     global float* wts) {
    const int t = get_group_id(0), i = get_local_id(0);
    const float p = i < E ? 1.f / (1.f + exp(-lg[(long)t * E + i])) : 0.f;
    float cand = i < E ? p + bias[i] : -INFINITY, mine = 0.f, tot = 0.f;
    int slot = -1;
    for (int k = 0; k < NU; k++) {
        const float b = work_group_reduce_max(cand);
        const int w = work_group_reduce_min(cand == b ? i : 0x7fffffff);
        const float pw = work_group_reduce_add(i == w ? p : 0.f);
        if (i == w) { slot = k; mine = p; cand = -INFINITY; }
        tot += pw;
    }
    if (slot >= 0) {
        ids[(long)t * NU + slot] = i;
        wts[(long)t * NU + slot] = mine * (scale / (tot + 1e-20f));
    }
}

/* SiTU of gate | up rows [P][2F] -> h [P][F] (then quantized by ik_quant32) */
inline float ik_situ_value(float g, float u) {
    return 4.f * tanh(g / 4.f) / (1.f + exp(-g)) * (25.f * tanh(u / 25.f));
}

kernel void ik_situ(global const float* gu, int F, int P, global float* h) {
    const long gi = get_global_id(0);
    if (gi >= (long)P * F) return;
    const long p = gi / F, i = gi % F;
    const float g = gu[p * 2 * F + i], u = gu[p * 2 * F + F + i];
    h[gi] = ik_situ_value(g, u);
}

/* Gather in expert-tile order and write BF16 directly to the down-product input. */
kernel void ik_situ_bf16_gather(global const float* gu, int F, global const int* plist, global ushort* xg) {
    const int dst = get_group_id(0);
    global const float* row = gu + (long)plist[dst] * 2 * F;
    for (int i = get_local_id(0); i < F / 4; i += get_local_size(0)) {
        const float4 gate = vload4(i, row), up = vload4(i, row + F);
        ushort4 out;
        __attribute__((opencl_unroll_hint))
        for (int j = 0; j < 4; j++)
            out[j] = intel_convert_bfloat16_as_ushort(ik_situ_value(gate[j], up[j]));
        vstore4(out, i, xg + (long)dst * F);
    }
}

/* y [T][D] = sum_s wts[t][s] Ye [t * NU + s][D] */
kernel void ik_comb(global const float* Ye, global const float* wts, int NU, int T, global float* y) {
    const long gi = get_global_id(0);
    if (gi >= (long)T * IKD) return;
    const long t = gi / IKD, i = gi % IKD;
    float a = 0.f;
    for (int s = 0; s < NU; s++) a += wts[t * NU + s] * Ye[(t * NU + s) * IKD + i];
    y[gi] = a;
}

/* y = a + b, or y = a (b null) over n values */
kernel void ik_add(global float* y, global const float* a, global const float* b, long n) {
    const long i = get_global_id(0);
    if (i < n) y[i] = b ? a[i] + b[i] : a[i];
}

/* logits: 30 tanh(l / 30), and greedy argmax with the top-2 gap per row (one work-group of 1024 per row) */
kernel void ik_head_argmax(global const float* lg, int V, int ld, global int* top, global float* gap) {
    const int t = get_group_id(0), i = get_local_id(0);
    float b1 = -INFINITY, b2 = -INFINITY;
    int bi = 0x7fffffff;
    for (int v = i; v < V; v += get_local_size(0)) {
        const float x = 30.f * tanh(lg[(long)t * ld + v] / 30.f);
        if (x > b1) { b2 = b1; b1 = x; bi = v; } else if (x > b2) b2 = x;
    }
    const float m1 = work_group_reduce_max(b1);
    const int w = work_group_reduce_min(b1 == m1 ? bi : 0x7fffffff);
    const float s2 = work_group_reduce_max(bi == w ? b2 : b1);
    if (i == 0) { top[t] = w; gap[t] = m1 - s2; }
}
