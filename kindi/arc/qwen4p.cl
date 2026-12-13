/* qwen4p.cl - Kindi on Intel Arc: the precise products of the Qwen4 engine (kindi/arc/qwen4.py, the default; the
   lossy kq.cl / moe.cl products with KINDI_ARC_Q4FAST=1). Every product reads fp32 activations:
     decode calls (1 .. 5 columns): fp32 activations against the exact weight values (gemvf_*), as the experts'
       moe_q4kf of qwen4.cl;
     prompt chunks: the matrix units in fp16 with the activations split in two, hi = fp16(x), lo = fp16(x - hi) (two
       DPAS products: about 22 bits of each activation), and the weights exact: Q8_0 and Q4_K codes are small
       integers (exact in fp16), their scales applied in fp32 per 32-value block after the block's DPAS; bf16 weights
       with bf16 activations in three parts (hi, lo, lo2: 24 bits).
   So a prompt read gives the decode calls' values up to the order of the fp32 sums (the decode-vs-prefill check).
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.

   Prompt tiles: a work-group of 8 sub-groups takes 64 tokens x 128 weight rows (lane = row; 8 DPAS tiles of 8
   tokens a sub-group). Per 32-value block the work-group stages the 64 x 32 activations once in local memory as
   hi / lo fp16 in the DPAS A layout (tile (ks, i): element m of lane l at 16 m + l), read back by block reads. */

#include "kq.cl"

inline uint hpair(float a, float b) { return (uint)as_ushort(convert_half(a)) | ((uint)as_ushort(convert_half(b)) << 16); }
inline float bf2fp(uint u16) { return as_float(u16 << 16); }
/* x = hi + lo in fp16: hi rounded with integer bit ops (kq.cl f2h2f; this compiler folds the fp32 -> fp16 -> fp32
   round trip of convert_half into nothing, which left lo = 0: q4-w4's 2e-4 errors), lo = fp16(x - hi) */
inline void hsplit(float x, ushort* h, ushort* lo) {
    const float hf = f2h2f(x);
    *h = as_ushort(convert_half(hf));
    *lo = as_ushort(convert_half(x - hf));
}

/* ---------------------------------------------------------------- decode: fp32 activations
   gemvf_q80_NC: Q8_0 planes QS [R][K] int8, D [R][K / 32] fp16; x [NC][K] fp32. One sub-group per row; lane l takes
   16 values of every 256-value block (Q80_BODY's split). */
#define GVF8(NC) REQ kernel void gemvf_q80_##NC(global const char* QS, global const ushort* D, int R, int K,           \
    global const float* x, global float* y, int ystride, int acc) {                                                 \
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();                              \
    if (row >= R) return;                                                                                          \
    const int l = get_sub_group_local_id(), nb = K >> 8;                                                           \
    float A[NC];                                                                                                   \
    for (int c = 0; c < NC; c++) A[c] = 0.f;                                                                       \
    for (int sb = 0; sb < nb; sb++) {                                                                              \
        const char16 q = vload16(0, QS + (long)row * K + 256 * sb + 16 * l);                                       \
        const float d = h2f(D[(long)row * (K >> 5) + 8 * sb + (l >> 1)]);                                          \
        for (int c = 0; c < NC; c++) {                                                                             \
            const float16 xv = vload16(0, x + (long)c * K + 256 * sb + 16 * l);                                    \
            float s = 0.f;                                                                                         \
            for (int i = 0; i < 16; i++) s += (float)q[i] * xv[i];                                                 \
            A[c] += d * s;                                                                                         \
        }                                                                                                          \
    }                                                                                                              \
    for (int c = 0; c < NC; c++) {                                                                                 \
        const float s = sub_group_reduce_add(A[c]);                                                                \
        if (l == 0) { global float* o = y + (long)c * ystride + row; *o = acc ? *o + s : s; }                     \
    }                                                                                                              \
}
GVF8(1) GVF8(2) GVF8(3) GVF8(4) GVF8(5)

/* The single-token path can reuse the activation fragment for two output rows.
   Each row keeps the same per-lane accumulation and subgroup reduction as GVF8(1). */
REQ kernel void gemvf_q80_dual(global const char* QS, global const ushort* D, int R, int K,
                               global const float* x, global float* y, int ystride, int acc) {
    const int row = 2 * (get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id());
    if (row >= R) return;
    const int l = get_sub_group_local_id(), nb = K >> 8, scales = K >> 5;
    const global char* weights = QS + (long)row * K + 16 * l;
    const global ushort* scales0 = D + (long)row * scales + (l >> 1);
    float a0 = 0.f, a1 = 0.f;
    for (int sb = 0; sb < nb; sb++) {
        const char16 q0 = vload16(0, weights + 256 * sb);
        const char16 q1 = vload16(0, weights + 256 * sb + K);
        const float16 xv = vload16(0, x + 256 * sb + 16 * l);
        const float d0 = h2f(scales0[8 * sb]), d1 = h2f(scales0[8 * sb + scales]);
        float s0 = 0.f, s1 = 0.f;
        for (int i = 0; i < 16; i++) {
            s0 += (float)q0[i] * xv[i];
            s1 += (float)q1[i] * xv[i];
        }
        a0 += d0 * s0;
        a1 += d1 * s1;
    }
    const float s0 = sub_group_reduce_add(a0), s1 = sub_group_reduce_add(a1);
    if (l == 0) {
        y[row] = acc ? y[row] + s0 : s0;
        y[row + 1] = acc ? y[row + 1] + s1 : s1;
    }
}

/* gemvf_bf16p_NC: the bf16 matrix in gemm_bf16's [K / 2][R] word layout, fp32 activations; 16 rows a work-group
   (lane = row), K split over BSGF sub-groups, partial sums met in local memory. Launch (R + 15) / 16, local 128. */
#define BSGF 8
#define GVFB(NC) REQ __attribute__((reqd_work_group_size(16 * BSGF, 1, 1)))                                        \
kernel void gemvf_bf16p_##NC(global const uint* Wp, int R, int K, global const float* x, global float* y,            \
                             int ystride, int acc) {                                                               \
    local float red[BSGF][NC][16];                                                                                 \
    const int r0 = get_group_id(0) * 16, sg = get_sub_group_id();                                                  \
    const int l = get_sub_group_local_id(), r = min(r0 + l, R - 1), nkp = K >> 1;                                  \
    float A[NC];                                                                                                   \
    for (int c = 0; c < NC; c++) A[c] = 0.f;                                                                       \
    for (int kp = 4 * sg; kp < nkp; kp += 4 * BSGF) {                                                              \
        const uint w0 = Wp[(long)kp * R + r], w1 = Wp[(long)(kp + 1) * R + r];                                     \
        const uint w2 = Wp[(long)(kp + 2) * R + r], w3 = Wp[(long)(kp + 3) * R + r];                               \
        for (int c = 0; c < NC; c++) {                                                                             \
            const float8 xv = vload8(0, x + (long)c * K + 2 * kp);                                                 \
            A[c] += bf2fp(w0 & 0xFFFF) * xv.s0 + bf2fp(w0 >> 16) * xv.s1 + bf2fp(w1 & 0xFFFF) * xv.s2 +           \
                    bf2fp(w1 >> 16) * xv.s3 + bf2fp(w2 & 0xFFFF) * xv.s4 + bf2fp(w2 >> 16) * xv.s5 +              \
                    bf2fp(w3 & 0xFFFF) * xv.s6 + bf2fp(w3 >> 16) * xv.s7;                                         \
        }                                                                                                          \
    }                                                                                                              \
    for (int c = 0; c < NC; c++) red[sg][c][l] = A[c];                                                             \
    barrier(CLK_LOCAL_MEM_FENCE);                                                                                  \
    if (sg == 0 && r0 + l < R)                                                                                     \
        for (int c = 0; c < NC; c++) {                                                                             \
            float a = 0.f;                                                                                         \
            for (int j = 0; j < BSGF; j++) a += red[j][c][l];                                                      \
            global float* o = y + (long)c * ystride + r0 + l;                                                      \
            *o = acc ? *o + a : a;                                                                                 \
        }                                                                                                          \
}
GVFB(1) GVFB(2) GVFB(3) GVFB(4) GVFB(5)

/* ---------------------------------------------------------------- prompt chunks: hi + lo activations
   stage_a: the 64 x 32 fp32 activations of tokens t0 .. t0 + 63 (0 past T), values k0 .. k0 + 31, into the local A
   tiles as hi / lo fp16 (bf = 0) or hi / lo / lo2 bf16 (bf = 1): tile (ks, part, i) of 128 values at
   ((3 ks + part) * 8 + i) * 128 (part 0: hi, 1: lo, 2: lo2), element (m, l) at 16 m + l = token 8 i + m, value k0 + 16 ks + l. 128 lanes, 16 values
   each; ends with a barrier. S2 (when given): the exact fp32 sums of each token's two 16-value halves, S2[2 tk + h]. */
inline void stage_a(local ushort* A, global const float* X, long xs, int K, int k0, int t0, int T, int bf,
                    local float* S2) {
    const int lid = get_local_id(0);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int q = 0; q < 16; q++) {
        const int e = lid + 128 * q, tk = e >> 5, c = e & 31;          /* token tk (0 .. 63), value c */
        const int t = t0 + tk;
        const float x = t < T ? X[(long)t * xs + k0 + c] : 0.f;
        ushort h, lo, l2 = 0;
        if (bf) {                                       /* bf16: three parts (8 + 8 + 8 bits) */
            h = intel_convert_bfloat16_as_ushort(x);
            const float r1 = x - bf2fp(h);
            lo = intel_convert_bfloat16_as_ushort(r1);
            l2 = intel_convert_bfloat16_as_ushort(r1 - bf2fp(lo));
        } else {
            hsplit(x, &h, &lo);
        }
        const int ks = c >> 4, l = c & 15, i = tk >> 3, m = tk & 7;
        if (S2) {                                       /* a sub-group holds 16 values of one token: one half */
            const float ps = sub_group_reduce_add(x);
            if (l == 0) S2[2 * tk + ks] = ps;
        }
        A[((3 * ks) * 8 + i) * 128 + 16 * m + l] = h;
        A[((3 * ks + 1) * 8 + i) * 128 + 16 * m + l] = lo;
        if (bf) A[((3 * ks + 2) * 8 + i) * 128 + 16 * m + l] = l2;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
#define AT(ks, hl, i) as_short8(intel_sub_group_block_read_us8(At + ((3 * (ks) + (hl)) * 8 + (i)) * 128))

#define GP_HEAD                                                                                                    \
    local ushort At[6 * 8 * 128];                                                                                  \
    const int l = get_sub_group_local_id(), rb = (get_group_id(1) * 8 + get_sub_group_id()) * 16;                  \
    const int r = min(rb + l, R - 1), t0 = get_group_id(0) * 64;                                                   \
    float8 C[8];                                                                                                   \
    for (int i = 0; i < 8; i++) C[i] = (float8)0.f;
#define GP_STORE                                                                                                   \
    if (rb + l < R)                                                                                                \
        for (int i = 0; i < 8; i++)                                                                                \
            for (int m = 0; m < 8; m++) {                                                                          \
                const int t = t0 + 8 * i + m;                                                                      \
                if (t < T) { global float* o = y + (long)t * ystride + rb + l; *o = acc ? *o + C[i][m] : C[i][m]; }\
            }

/* gemmp_q80: y [T][R] (+)= X [T][K] . W^T, W the Q8_0 planes; per 32-value block: Cb = (hi + lo) . q (fp16 DPAS,
   q exact), C += d Cb. Grid ((T + 63) / 64, (R + 127) / 128), local 128. */
REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemmp_q80(global const char* QS, global const ushort* D, int R, int K, global const float* X, int T,
                      global float* y, int ystride, int acc) {
    GP_HEAD
    for (int b = 0; b < (K >> 5); b++) {
        stage_a(At, X, K, K, 32 * b, t0, T, 0, 0);
        const char16 qa = vload16(0, QS + (long)r * K + 32 * b), qb = vload16(1, QS + (long)r * K + 32 * b);
        int8 B0, B1;
        for (int j = 0; j < 8; j++) {
            B0[j] = (int)hpair((float)qa[2 * j], (float)qa[2 * j + 1]);
            B1[j] = (int)hpair((float)qb[2 * j], (float)qb[2 * j + 1]);
        }
        const float d = h2f(D[(long)r * (K >> 5) + b]);
        for (int i = 0; i < 8; i++) {
            float8 cb = intel_sub_group_f16_f16_matrix_mad_k16(AT(0, 0, i), B0, (float8)0.f);
            cb = intel_sub_group_f16_f16_matrix_mad_k16(AT(0, 1, i), B0, cb);
            cb = intel_sub_group_f16_f16_matrix_mad_k16(AT(1, 0, i), B1, cb);
            cb = intel_sub_group_f16_f16_matrix_mad_k16(AT(1, 1, i), B1, cb);
            C[i] += d * cb;
        }
    }
    GP_STORE
}

/* gemmp_bf16: the bf16 matrix (gemm_bf16's [K / 2][R] words) against bf16 hi + lo + lo2 activations (bf16 DPAS). */
REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemmp_bf16(global const uint* Wp, int R, int K, global const float* X, int T, global float* y,
                       int ystride, int acc) {
    GP_HEAD
    for (int b = 0; b < (K >> 5); b++) {
        stage_a(At, X, K, K, 32 * b, t0, T, 1, 0);
        int8 B0, B1;
        for (int j = 0; j < 8; j++) {
            B0[j] = (int)Wp[(long)(16 * b + j) * R + r];
            B1[j] = (int)Wp[(long)(16 * b + 8 + j) * R + r];
        }
        for (int i = 0; i < 8; i++) {
            C[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(AT(0, 0, i), B0, C[i]);
            C[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(AT(0, 1, i), B0, C[i]);
            C[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(AT(0, 2, i), B0, C[i]);
            C[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(AT(1, 0, i), B1, C[i]);
            C[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(AT(1, 1, i), B1, C[i]);
            C[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(AT(1, 2, i), B1, C[i]);
        }
    }
    GP_STORE
}

/* ---------------------------------------------------------------- prompt chunks: the Q4_K experts
   k_gather_f: XG [P][K] fp32, row i = X row plist[i] / XR (the pairs sorted by expert, k_moe_tiles). */
kernel void k_gather_f(global const int* plist, int P, int XR, global const float* X, int K, global float* XG) {
    const int i = get_group_id(0);
    if (i >= P) return;
    global const float4* s = (global const float4*)(X + (long)(plist[i] / XR) * K);
    global float4* d = (global float4*)(XG + (long)i * K);
    for (int k = get_local_id(0); k < K / 4; k += get_local_size(0)) d[k] = s[k];
}

/* moe_gemmp_q4k: the pairs of tile get_group_id(0) (k_moe_tiles: expert, first sorted row t0, n <= 32 pairs) on
   their gathered fp32 rows XG; Y [pair][ystride] = W_e . x. Per 32-value sub-block j of a Q4_K block: Cb = (hi + lo)
   . q (the 4-bit codes, exact in fp16), C += d sc_j Cb - dmin mn_j S, S = the pair's exact fp32 sum of those 32
   values (staged with the tile). Tile tokens: 64 (two halves of 32 never used: n <= 32, so i < 4). */
REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_gemmp_q4k(global const uchar* QS0, global const uchar* HD0, int R, int K, global const int* tiles,
                          global const int* plist, global const float* XG, global float* Y, int ystride) {
    local ushort At[6 * 8 * 128];
    local float S2[128];
    const int tile = get_group_id(0);
    if (tile >= tiles[0]) return;
    const int4 td = vload4(0, tiles + 4 + 4 * tile);
    const int ex = td.x, t0 = td.y, n = td.z, nm = (n + 7) >> 3;
    const int l = get_sub_group_local_id(), rb = (get_group_id(1) * 8 + get_sub_group_id()) * 16;
    const int r = min(rb + l, R - 1), nb = K >> 8;
    const long nbe = (long)R * nb;
    global const uchar* QS = QS0 + ex * nbe * 128;
    global const uchar* HD = HD0 + ex * nbe * 16;
    float8 C[4];
    for (int i = 0; i < 4; i++) C[i] = (float8)0.f;
    for (int sb = 0; sb < nb; sb++) {
        const uint4 h = vload4(0, (global const uint*)(HD + ((long)r * nb + sb) * 16));
        const float d = h2f((ushort)(h.s0 & 0xFFFF)), dm = h2f((ushort)(h.s0 >> 16));
        global const uint* q = (global const uint*)(QS + ((long)r * nb + sb) * 128);
        for (int j = 0; j < 8; j++) {
            /* the 32 values of sub-block j of the tile's rows: hi / lo tiles and exact sums */
            stage_a(At, XG + (long)t0 * K, K, K, 256 * sb + 32 * j, 0, n, 0, S2);
            const int c4 = j >> 1, hf = j & 1, k = j & 3, u = j >> 2;
            const uint8 w = vload8(c4, q);
            const int x = (h.s1 >> (8 * k)) & 255, yy = (h.s2 >> (8 * k)) & 255, z = (h.s3 >> (8 * k)) & 255;
            const float sa = d * (float)(((u ? z : x) & 15) | ((x >> (2 * u)) & 48));
            const float sm = dm * (float)(((u ? (z >> 4) : yy) & 15) | ((yy >> (2 * u)) & 48));
            int8 B0, B1;
            for (int i = 0; i < 8; i++) {
                const uint v0 = w[i >> 1] >> (16 * (i & 1) + 4 * hf), v1 = w[4 + (i >> 1)] >> (16 * (i & 1) + 4 * hf);
                B0[i] = (int)hpair((float)(v0 & 15), (float)((v0 >> 8) & 15));
                B1[i] = (int)hpair((float)(v1 & 15), (float)((v1 >> 8) & 15));
            }
            for (int i = 0; i < 4; i++) {
                if (i >= nm) break;
                float8 cb = intel_sub_group_f16_f16_matrix_mad_k16(AT(0, 0, i), B0, (float8)0.f);
                cb = intel_sub_group_f16_f16_matrix_mad_k16(AT(0, 1, i), B0, cb);
                cb = intel_sub_group_f16_f16_matrix_mad_k16(AT(1, 0, i), B1, cb);
                cb = intel_sub_group_f16_f16_matrix_mad_k16(AT(1, 1, i), B1, cb);
                float8 sx;
                for (int m = 0; m < 8; m++) sx[m] = S2[2 * (8 * i + m)] + S2[2 * (8 * i + m) + 1];
                C[i] += sa * cb - sm * sx;
            }
        }
    }
    if (rb + l < R)
        for (int i = 0; i < 4; i++)
            for (int m = 0; m < 8; m++)
                if (8 * i + m < n) Y[(long)plist[t0 + 8 * i + m] * ystride + rb + l] = C[i][m];
}

/* ---------------------------------------------------------------- prompt chunks: QSA attention, hi + lo
   k_qsa_attn8p: qwen4.cl k_qsa_attn8 with Q and P split hi + lo (two fp16 DPAS each; K and V are fp16 in the
   cache, exact): the scores and the weighted sums to about fp32 accuracy (the decode calls' k_qsa_attn is fp32).
   Built with the large register file. NH / NKV = 8, HD 256. Writes k_qsa_attn's partials. */
#define PHD 256
kernel void k_qsa_split_q(global const float* qr, int count, float scale, global ushort* hi, global ushort* lo) {
    const int i = get_global_id(0);
    if (i >= count) return;
    const int group = i / (8 * PHD), block = (i / 128) % (PHD / 16);
    const int head = (i / 16) % 8, dim = 16 * block + (i % 16);
    ushort h, l;
    hsplit(qr[((long)group * 8 + head) * PHD + dim] * scale, &h, &l);
    hi[i] = h;
    lo[i] = l;
}

inline void qsa_attn8p(global const float* Qr, global const half* Kc, global const half* Vc,
                       global const int* sel, int NH, int NKV, int T, int RA, int KB, int NS,
                       global const int* prm, float scale, global float* part,
                       local ushort* qh, local ushort* ql, global const ushort* hi, global const ushort* lo,
                       int split_queries) {
    const int s = get_group_id(0), g = get_group_id(1), t = get_group_id(2), l = get_sub_group_local_id();
    if (t >= T) return;
    const int p = prm[0] + t, nvis = (p + 1) / RA;
    if (!split_queries) {
        for (int ks = 0; ks < 16; ks++)
            for (int m = 0; m < 8; m++) {
                const float x = Qr[((long)t * NH + g * 8 + m) * PHD + 16 * ks + l] * scale;
                ushort a, b;
                hsplit(x, &a, &b);
                qh[128 * ks + 16 * m + l] = a;
                ql[128 * ks + 16 * m + l] = b;
            }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const long qbase = ((long)t * NKV + g) * (8 * PHD);
    float8 O[16];
    for (int i = 0; i < 16; i++) O[i] = (float8)0.f;
    float8 mrow = (float8)(-INFINITY), lrow = (float8)0.f;
    const int j0 = s * KB / NS, j1 = (s + 1) * KB / NS;
    const int nsel = (j1 - j0) * RA;
    const int ntail = s == NS - 1 ? p + 1 - RA * nvis : 0;
    const int nslot = nsel + ntail;
    for (int e0 = 0; e0 < nslot; e0 += 16) {
        const int e = e0 + l;
        int pos = -1;
        if (e < nsel) {
            const int b = sel[(long)t * KB + j0 + e / RA];
            if (b >= 0) pos = b * RA + e % RA;
        } else if (e < nslot) {
            pos = RA * nvis + (e - nsel);
        }
        if (!sub_group_any(pos >= 0)) continue;
        global const uint* kr = (global const uint*)(Kc + ((long)max(pos, 0) * NKV + g) * PHD);
        float8 S = (float8)0.f;
        for (int ks = 0; ks < 16; ks++) {
            const int8 kb = as_int8(vload8(0, kr + 8 * ks));
            const ushort8 a = split_queries ? intel_sub_group_block_read_us8(hi + qbase + 128 * ks)
                                             : intel_sub_group_block_read_us8(qh + 128 * ks);
            const ushort8 b = split_queries ? intel_sub_group_block_read_us8(lo + qbase + 128 * ks)
                                             : intel_sub_group_block_read_us8(ql + 128 * ks);
            S = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(a), kb, S);
            S = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(b), kb, S);
        }
        short8 ph, pl;
        float8 c;
        for (int m = 0; m < 8; m++) {
            const float sm = pos >= 0 ? S[m] : -INFINITY;
            const float mx = fmax(mrow[m], sub_group_reduce_max(sm));
            const float pv = pos >= 0 ? exp(sm - mx) : 0.f;
            c[m] = exp(mrow[m] - mx);
            lrow[m] = lrow[m] * c[m] + sub_group_reduce_add(pv);
            mrow[m] = mx;
            ushort a, b;
            hsplit(pv, &a, &b);
            ph[m] = as_short(a);
            pl[m] = as_short(b);
        }
        for (int i = 0; i < 16; i++) O[i] *= c;
        for (int hf = 0; hf < 2; hf++) {
            ushort8 v[16];
            for (int k = 0; k < 16; k++) {
                const int pk = max(sub_group_shuffle(pos, k), 0);
                v[k] = intel_sub_group_block_read_us8((global const ushort*)(Vc + ((long)pk * NKV + g) * PHD + 128 * hf));
            }
            for (int i = 0; i < 8; i++) {
                int8 vb;
                for (int j = 0; j < 8; j++) vb[j] = (int)((uint)v[2 * j][i] | ((uint)v[2 * j + 1][i] << 16));
                O[8 * hf + i] = intel_sub_group_f16_f16_matrix_mad_k16(ph, vb, O[8 * hf + i]);
                O[8 * hf + i] = intel_sub_group_f16_f16_matrix_mad_k16(pl, vb, O[8 * hf + i]);
            }
        }
    }
    for (int m = 0; m < 8; m++) {
        global float* o = part + (((long)t * NH + g * 8 + m) * NS + s) * (PHD + 2);
        for (int i = 0; i < 16; i++) o[16 * i + l] = O[i][m];
        if (l == 0) { o[PHD] = mrow[m]; o[PHD + 1] = lrow[m]; }
    }
}

REQ __attribute__((reqd_work_group_size(16, 1, 1)))
kernel void k_qsa_attn8p(global const float* Qr, global const half* Kc, global const half* Vc,
                         global const int* sel, int NH, int NKV, int T, int RA, int KB, int NS,
                         global const int* prm, float scale, global float* part) {
    local ushort qh[16 * 128], ql[16 * 128];
    qsa_attn8p(Qr, Kc, Vc, sel, NH, NKV, T, RA, KB, NS, prm, scale, part, qh, ql, 0, 0, 0);
}

REQ __attribute__((reqd_work_group_size(16, 1, 1)))
kernel void k_qsa_attn8p_split(global const ushort* hi, global const ushort* lo,
                               global const half* Kc, global const half* Vc, global const int* sel,
                               int NH, int NKV, int T, int RA, int KB, int NS, global const int* prm,
                               global float* part) {
    qsa_attn8p(0, Kc, Vc, sel, NH, NKV, T, RA, KB, NS, prm, 0.f, part, 0, 0, hi, lo, 1);
}
