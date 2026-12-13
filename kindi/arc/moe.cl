/* moe.cl - Kindi on Intel Arc: the mixture-of-experts parts of Qwen3.6-35B-A3B / Ornith-1.5 (GGUF qwen35moe) and
   the Q8_0 matrix products of the A3B file's dense matrices.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.

   The math is the one of the fp32 reference (kindi/qwen4exp_ref.py Model.moe): probs = softmax(x Wr^T) over the E
   experts, the NU largest, renormalized to sum 1; out = sum_s w_s * down_e(silu(gate_e x) * up_e x)
   + sigmoid(x . ws) * shared(x). The router reads the normed rows in fp32; the expert products read int8 activations
   per 256 values (kq.cl). A "pair" is (token t, slot s), number pr = t * NU + s; ids[pr] is its expert.

   Expert weights are the kq.cl planes of each expert, stacked by expert: gate | up as one matrix of 2 F rows per
   expert (rows 0 .. F - 1 gate, F .. 2F - 1 up), down as one of H rows per expert. The expert kernels are the
   kq.cl GEMV bodies on the expert's planes (one matrix per pair). */

#include "kq.cl"

inline float m_silu(float x) { return x / (1.f + exp(-x)); }
inline float m_sig(float x) { return 1.f / (1.f + exp(-x)); }

/* ---------------------------------------------------------------- Q8_0 (block: fp16 d, 32 int8 codes)
   planes QS [R][K] (int8), D [R][K / 32] (fp16). One sub-group per row; lane l takes 16 values of every 256-value
   block (sub-block l / 2): I = sum(q * x) exact, A += I * (d * dx) */
#define Q80_BODY(NC)                                                                                               \
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();                              \
    if (row >= R) return;                                                                                          \
    const int l = get_sub_group_local_id(), nb = K >> 8;                                                           \
    global const char* qs = QS + (long)row * K + 16 * l;                                                           \
    global const ushort* dd = D + (long)row * (K >> 5) + (l >> 1);                                                 \
    float A[NC];                                                                                                   \
    for (int c = 0; c < NC; c++) A[c] = 0.f;                                                                       \
    for (int sb = 0; sb < nb; sb++) {                                                                              \
        const uint4 w = vload4(0, (global const uint*)(qs + 256 * sb));                                            \
        const float d = h2f(dd[8 * sb]);                                                                           \
        for (int c = 0; c < NC; c++) {                                                                             \
            const uint4 xv = vload4(0, (global const uint*)(xq + (long)c * K + 256 * sb + 16 * l));                \
            const int I = dot_4x8packed_ss_int(w.s0, xv.s0) + dot_4x8packed_ss_int(w.s1, xv.s1) +                  \
                          dot_4x8packed_ss_int(w.s2, xv.s2) + dot_4x8packed_ss_int(w.s3, xv.s3);                   \
            A[c] += (float)I * (d * xs[c * nb + sb]);                                                              \
        }                                                                                                          \
    }                                                                                                              \
    for (int c = 0; c < NC; c++) {                                                                                 \
        const float s = sub_group_reduce_add(A[c]);                                                                \
        if (l == 0) { global float* o = y + (long)c * ystride + row; *o = acc ? *o + s : s; }                     \
    }

#define Q80(NC) REQ kernel void gemv_q80_##NC(global const char* QS, global const ushort* D, int R, int K,          \
    global const char* xq, global const float* xs, global float* y, int ystride, int acc) { Q80_BODY(NC) }
Q80(1) Q80(2) Q80(3) Q80(4) Q80(5) Q80(6) Q80(8)

/* Q8_0 prompt product on bf16 activations (the matrix units, the kq.cl gemmb tiles): w = d * q */
REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemmb_q80(global const char* QS, global const ushort* D, int R, int K, global const ushort* xb, int Tp,
                      int T, global float* y, int ystride, int acc) {
    BF_HEAD
    for (int sb = 0; sb < nb; sb++) {
        global const uint* q = (global const uint*)(QS + (long)rr * K + 256 * sb);
        for (int j = 0; j < 8; j++) {
            const float a = h2f(D[(long)rr * (K >> 5) + 8 * sb + j]);
            for (int ks = 0; ks < 2; ks++) {
                const uint4 w = vload4(0, q + 8 * j + 4 * ks);
                int8 B;
                for (int i = 0; i < 8; i++) {
                    const int v = (int)(w[i >> 1] >> (16 * (i & 1)));
                    B[i] = (int)bfpair((float)(char)(v & 255) * a, (float)(char)((v >> 8) & 255) * a);
                }
                BF_STEP(B, 256 * sb + 32 * j + 16 * ks)
            }
        }
    }
    BF_STORE
}

/* ---------------------------------------------------------------- router
   y [T][ystride] = W [R][K] . x [T][K], fp32; one sub-group per row (the router and the shared-expert gate row) */
REQ kernel void k_gemv_f32(global const float* W, int R, int K, global const float* x, int T, global float* y,
                           int ystride) {
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (row >= R) return;
    const int l = get_sub_group_local_id();
    global const float4* w = (global const float4*)(W + (long)row * K);
    for (int t = 0; t < T; t++) {
        global const float4* xv = (global const float4*)(x + (long)t * K);
        float a = 0.f;
        for (int k = l; k < K / 4; k += SGS) {
            const float4 p = w[k] * xv[k];
            a += (p.x + p.y) + (p.z + p.w);
        }
        a = sub_group_reduce_add(a);
        if (l == 0) y[(long)t * ystride + row] = a;
    }
}

/* softmax over the E router logits of token t (lg [T][LS]), the NU largest (ties: the lower index) renormalized:
   ids [T][NU], wts [T][NU]. One work-group of E lanes per token */
kernel void k_topk(global const float* lg, int LS, int E, int NU, global int* ids, global float* wts) {
    const int t = get_group_id(0), i = get_local_id(0);
    const float v = i < E ? lg[(long)t * LS + i] : -INFINITY;
    const float m = work_group_reduce_max(v);
    const float p = i < E ? exp(v - m) : 0.f;
    const float s = work_group_reduce_add(p);
    const float pr = p / s;
    float cand = i < E ? pr : -1.f, tot = 0.f, mine = 0.f;
    int slot = -1;
    for (int k = 0; k < NU; k++) {
        const float b = work_group_reduce_max(cand);
        const int w = work_group_reduce_min(cand == b ? i : 0x7fffffff);
        if (i == w) { slot = k; mine = pr; cand = -2.f; }
        tot += b;
    }
    if (slot >= 0) {
        ids[(long)t * NU + slot] = i;
        wts[(long)t * NU + slot] = mine / tot;
    }
}

/* ---------------------------------------------------------------- experts, T tokens x NU slots
   pair pr (dimension 1): matrix ids[pr] of the stacked planes (R rows per expert), activation row pr / XR
   (XR = NU: the token's row, gate | up; XR = 1: the pair's own row, down): Y0 [pr][ystride] = W_e . x */
#define EXP_HEAD(K)                                                                                                \
    const int pr = get_group_id(1), ex = ids[pr], xr = pr / XR;                                                    \
    const long nbe = (long)R * ((K) >> 8);                                                                         \
    global const char* xq = XQ0 + (long)xr * (K);                                                                  \
    global const float* xs = XS0 + (long)xr * ((K) >> 8);                                                          \
    global float* y = Y0 + (long)pr * ystride;                                                                     \
    const int acc = 0;

REQ kernel void moe_q4k(global const uchar* QS0, global const uchar* HD0, int R, int K, global const int* ids, int XR,
                        global const char* XQ0, global const float* XS0, global float* Y0, int ystride) {
    EXP_HEAD(K)
    global const uchar* QS = QS0 + ex * nbe * 128;
    global const uchar* HD = HD0 + ex * nbe * 16;
    Q4K_BODY(1)
}

REQ kernel void moe_q6k(global const uchar* QL0, global const uchar* QH0, global const char* SC0,
                        global const ushort* D0, int R, int K, global const int* ids, int XR, global const char* XQ0,
                        global const float* XS0, global float* Y0, int ystride) {
    EXP_HEAD(K)
    global const uchar* QL = QL0 + ex * nbe * 128;
    global const uchar* QH = QH0 + ex * nbe * 64;
    global const char* SC = SC0 + ex * nbe * 16;
    global const ushort* D = D0 + ex * nbe;
    Q6K_BODY(1)
}

REQ kernel void moe_q80(global const char* QS0, global const ushort* D0, int R, int K, global const int* ids, int XR,
                        global const char* XQ0, global const float* XS0, global float* Y0, int ystride) {
    EXP_HEAD(K)
    global const char* QS = QS0 + ex * (long)R * K;
    global const ushort* D = D0 + ex * (long)R * (K >> 5);
    Q80_BODY(1)
}

/* h [T][H] += sum_s wts[t][s] * Ye [t * NU + s][H] + sigmoid(lg[t][E]) * Ysh [t][H] (the shared expert; its gate
   logit is router row E) */
kernel void k_moe_comb(global const float* Ye, global const float* wts, int NU, global const float* Ysh,
                       global const float* lg, int LS, int E, int H, int T, global float* h) {
    const long gi = get_global_id(0);
    if (gi >= (long)T * H) return;
    const int t = gi / H, i = gi % H;
    float a = 0.f;
    for (int s = 0; s < NU; s++) a += wts[t * NU + s] * Ye[((long)t * NU + s) * H + i];
    h[gi] += a + m_sig(lg[(long)t * LS + E]) * Ysh[gi];
}

/* ---------------------------------------------------------------- prompt chunks: experts on the matrix units
   k_moe_tiles (one work-group of E lanes, E <= 512): the pairs sorted by expert (plist [P]: pair numbers, expert by
   expert) and cut into tiles of at most BTE pairs of one expert: tiles [0] = their count, tiles [4 + 4 i ..] =
   (expert, first plist index, pairs, 0) of tile i (at most P / BTE + E tiles). The order of the pairs inside an
   expert changes no result: every pair's products are its own. */
#ifndef BTE
#define BTE 32
#endif
kernel void k_moe_tiles(global const int* ids, int P, int E, global int* plist, global int* tiles) {
    local int cnt[512], pos[512];
    const int e = get_local_id(0);
    if (e < E) cnt[e] = 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = e; p < P; p += get_local_size(0)) atomic_inc(&cnt[ids[p]]);
    barrier(CLK_LOCAL_MEM_FENCE);
    const int c = e < E ? cnt[e] : 0, nt = (c + BTE - 1) / BTE;
    const int off = work_group_scan_exclusive_add(c), toff = work_group_scan_exclusive_add(nt);
    const int ntot = work_group_reduce_add(nt);
    if (e < E) pos[e] = off;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int p = e; p < P; p += get_local_size(0)) plist[atomic_inc(&pos[ids[p]])] = p;
    for (int j = 0; j < nt; j++)
        vstore4((int4)(e, off + j * BTE, min(BTE, c - j * BTE), 0), 0, tiles + 4 + 4 * (toff + j));
    if (e == 0) tiles[0] = ntot;
}

/* Y [pair][ystride] = W_e . x_pair for the pairs of tile get_group_id(0); x rows bf16 xb [rows][K], pair pr reads
   row pr / XR. One sub-group: 16 weight rows (lane = row) x the tile's pairs (BTE / 8 DPAS tiles of 8); the A tiles
   are read row by row (8 block reads each), so the pairs need not be adjacent in memory. */
#define ME_HEAD                                                                                                    \
    const int l = get_sub_group_local_id();                                                                        \
    const int tile = get_group_id(0);                                                                              \
    if (tile >= tiles[0]) return;                                                                                  \
    const int4 td = vload4(0, tiles + 4 + 4 * tile);                                                               \
    const int ex = td.x, n = td.z;                                                                                 \
    const int rb = (get_group_id(1) * (get_local_size(0) / SGS) + get_sub_group_id()) * 16;                        \
    if (rb >= R) return;                                                                                           \
    const int r = rb + l, rr = min(r, R - 1), nb = K >> 8;                                                         \
    global const int* pl = plist + td.y;                                                                           \
    float8 C[BTE / 8];                                                                                           \
    for (int i = 0; i < BTE / 8; i++) C[i] = (float8)0.f;
#define ME_STEP(B, k0)                                                                                             \
    for (int i = 0; i < BTE / 8; i++) {                                                                            \
        if (8 * i >= n) break;                                                                                     \
        short8 a;                                                                                                  \
        for (int m = 0; m < 8; m++)                                                                                \
            a[m] = as_short(intel_sub_group_block_read_us((global const ushort*)(                                  \
                xb + (long)(pl[min(8 * i + m, n - 1)] / XR) * K + (k0))));                                         \
        C[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, B, C[i]);                                               \
    }
#define ME_STORE                                                                                                   \
    if (r < R)                                                                                                     \
        for (int i = 0; i < BTE / 8; i++)                                                                          \
            for (int m = 0; m < 8; m++)                                                                            \
                if (8 * i + m < n) Y[(long)pl[8 * i + m] * ystride + r] = C[i][m];

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_gemmb_q4k(global const uchar* QS0, global const uchar* HD0, int R, int K, global const int* tiles,
                          global const int* plist, int XR, global const ushort* xb, global float* Y, int ystride) {
    ME_HEAD
    const long nbe = (long)R * nb;
    global const uchar* QS = QS0 + ex * nbe * 128;
    global const uchar* HD = HD0 + ex * nbe * 16;
    for (int sb = 0; sb < nb; sb++) {
        const uint4 h = vload4(0, (global const uint*)(HD + ((long)rr * nb + sb) * 16));
        const float d = h2f((ushort)(h.s0 & 0xFFFF)), dm = h2f((ushort)(h.s0 >> 16));
        global const uint* q = (global const uint*)(QS + ((long)rr * nb + sb) * 128);
        for (int c = 0; c < 4; c++) {
            const uint8 w = vload8(c, q);
            for (int hf = 0; hf < 2; hf++) {
                const int j = 2 * c + hf, k = j & 3, u = j >> 2;
                const int x = (h.s1 >> (8 * k)) & 255, yy = (h.s2 >> (8 * k)) & 255, z = (h.s3 >> (8 * k)) & 255;
                const float sa = d * (float)(((u ? z : x) & 15) | ((x >> (2 * u)) & 48));
                const float sm = dm * (float)(((u ? (z >> 4) : yy) & 15) | ((yy >> (2 * u)) & 48));
                for (int ks = 0; ks < 2; ks++) {
                    int8 B;
                    for (int i = 0; i < 8; i++) {
                        const uint v = (w[4 * ks + (i >> 1)] >> (16 * (i & 1) + 4 * hf));
                        B[i] = (int)bfpair((float)(v & 15) * sa - sm, (float)((v >> 8) & 15) * sa - sm);
                    }
                    ME_STEP(B, 256 * sb + 32 * j + 16 * ks)
                }
            }
        }
    }
    ME_STORE
}

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_gemmb_q6k(global const uchar* QL0, global const uchar* QH0, global const char* SC0,
                          global const ushort* D0, int R, int K, global const int* tiles, global const int* plist,
                          int XR, global const ushort* xb, global float* Y, int ystride) {
    ME_HEAD
    const long nbe = (long)R * nb;
    global const uchar* QL = QL0 + ex * nbe * 128;
    global const uchar* QH = QH0 + ex * nbe * 64;
    global const char* SC = SC0 + ex * nbe * 16;
    global const ushort* D = D0 + ex * nbe;
    for (int sb = 0; sb < nb; sb++) {
        const long blk = (long)rr * nb + sb;
        global const uint* ql = (global const uint*)(QL + blk * 128);
        global const uint* qh = (global const uint*)(QH + blk * 64);
        const int16 scv = convert_int16(vload16(0, SC + blk * 16));
        const float d = h2f(D[blk]);
        for (int nn = 0; nn < 2; nn++)
            for (int p = 0; p < 4; p++)
                for (int ks = 0; ks < 2; ks++) {
                    const uint4 L = vload4(0, ql + (64 * nn + 32 * (p & 1) + 16 * ks) / 4);
                    const uint4 Hh = vload4(0, qh + (32 * nn + 16 * ks) / 4);
                    const float sa = d * (float)scv[8 * nn + 2 * p + ks];
                    int8 B;
                    for (int i = 0; i < 8; i++) {
                        const int sh = 16 * (i & 1);
                        const uint lv = L[i >> 1] >> (sh + 4 * (p >> 1)), hv = Hh[i >> 1] >> (sh + 2 * p);
                        const int c0 = (int)((lv & 15) | ((hv & 3) << 4)) - 32;
                        const int c1 = (int)(((lv >> 8) & 15) | (((hv >> 8) & 3) << 4)) - 32;
                        B[i] = (int)bfpair((float)c0 * sa, (float)c1 * sa);
                    }
                    ME_STEP(B, 256 * sb + 128 * nn + 32 * p + 16 * ks)
                }
    }
    ME_STORE
}

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_gemmb_q80(global const char* QS0, global const ushort* D0, int R, int K, global const int* tiles,
                          global const int* plist, int XR, global const ushort* xb, global float* Y, int ystride) {
    ME_HEAD
    global const char* QS = QS0 + ex * (long)R * K;
    global const ushort* D = D0 + ex * (long)R * (K >> 5);
    for (int sb = 0; sb < nb; sb++) {
        global const uint* q = (global const uint*)(QS + (long)rr * K + 256 * sb);
        for (int j = 0; j < 8; j++) {
            const float sa = h2f(D[(long)rr * (K >> 5) + 8 * sb + j]);
            for (int ks = 0; ks < 2; ks++) {
                const uint4 w = vload4(0, q + 8 * j + 4 * ks);
                int8 B;
                for (int i = 0; i < 8; i++) {
                    const int v = (int)(w[i >> 1] >> (16 * (i & 1)));
                    B[i] = (int)bfpair((float)(char)(v & 255) * sa, (float)(char)((v >> 8) & 255) * sa);
                }
                ME_STEP(B, 256 * sb + 32 * j + 16 * ks)
            }
        }
    }
    ME_STORE
}

/* ---------------------------------------------------------------- prompt chunks, v2 (P4): gathered tiles
   k_moe_gather: xg [i][K] (bf16) = row plist[i] / XR of xb, for the P sorted pairs (one work-group per pair). The
   expert products then read their A tiles with 2-D block reads of 32 rows (as the dense gemmb), rows start ..
   start + n - 1 of xg (rows past the end of the tile are read as 0). */
kernel void k_moe_gather(global const int* plist, int P, int XR, global const ushort* xb, int K, global ushort* xg) {
    const int i = get_group_id(0);
    if (i >= P) return;
    global const uint2* s = (global const uint2*)(xb + (long)(plist[i] / XR) * K);
    global uint2* d = (global uint2*)(xg + (long)i * K);
    for (int k = get_local_id(0); k < K / 4; k += get_local_size(0)) d[k] = s[k];
}

#define MG_HEAD                                                                                                    \
    const int l = get_sub_group_local_id();                                                                        \
    const int tile = get_group_id(0);                                                                              \
    if (tile >= tiles[0]) return;                                                                                  \
    const int4 td = vload4(0, tiles + 4 + 4 * tile);                                                               \
    const int ex = td.x, t0 = td.y, n = td.z;                                                                      \
    const int rb = (get_group_id(1) * (get_local_size(0) / SGS) + get_sub_group_id()) * 16;                        \
    if (rb >= R) return;                                                                                           \
    const int r = rb + l, rr = min(r, R - 1), nb = K >> 8, nm = (n + 7) >> 3;                                      \
    float8 C[BTE / 8];                                                                                             \
    for (int i = 0; i < BTE / 8; i++) C[i] = (float8)0.f;
/* A 64-pair tile shares the weight fragment across two 32-row activation blocks. */
#if BTE == 64
#define MG_STEP(B, k0)                                                                                             \
    {                                                                                                              \
        for (int block = 0; block < 2; block++) {                                                                    \
            if (32 * block >= n) break;                                                                             \
            ushort a32[32];                                                                                        \
            intel_sub_group_2d_block_read_16b_32r16x1c((global void*)xg, 2 * K, t0 + n, 2 * K,                      \
                (int2)((k0), t0 + 32 * block), a32);                                                                \
            for (int q = 0; q < 4; q++) {                                                                           \
                const int part = 4 * block + q;                                                                    \
                if (part >= nm) break;                                                                             \
                C[part] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(q, a32)), B, C[part]);            \
            }                                                                                                      \
        }                                                                                                          \
    }
#else
/* One K step of 16 values from the tile's up to 32 activation rows. */
#define MG_STEP(B, k0)                                                                                             \
    {                                                                                                              \
        ushort a32[32];                                                                                            \
        intel_sub_group_2d_block_read_16b_32r16x1c((global void*)xg, 2 * K, t0 + n, 2 * K, (int2)((k0), t0), a32); \
        for (int q4 = 0; q4 < BTE / 8; q4++) {                                                                     \
            if (q4 >= nm) break;                                                                                   \
            short8 a;                                                                                              \
            for (int m = 0; m < 8; m++) a[m] = as_short(a32[8 * q4 + m]);                                          \
            C[q4] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, B, C[q4]);                                         \
        }                                                                                                          \
    }
#endif
#define MG_STORE                                                                                                   \
    if (r < R)                                                                                                     \
        for (int i = 0; i < BTE / 8; i++)                                                                          \
            for (int m = 0; m < 8; m++)                                                                            \
                if (8 * i + m < n) Y[(long)plist[t0 + 8 * i + m] * ystride + r] = C[i][m];

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_gemmg_q4k(global const uchar* QS0, global const uchar* HD0, int R, int K, global const int* tiles,
                          global const int* plist, global const ushort* xg, global float* Y, int ystride) {
    MG_HEAD
    const long nbe = (long)R * nb;
    global const uchar* QS = QS0 + ex * nbe * 128;
    global const uchar* HD = HD0 + ex * nbe * 16;
    for (int sb = 0; sb < nb; sb++) {
        const uint4 h = vload4(0, (global const uint*)(HD + ((long)rr * nb + sb) * 16));
        const float d = h2f((ushort)(h.s0 & 0xFFFF)), dm = h2f((ushort)(h.s0 >> 16));
        global const uint* q = (global const uint*)(QS + ((long)rr * nb + sb) * 128);
        for (int c = 0; c < 4; c++) {
            const uint8 w = vload8(c, q);
            for (int hf = 0; hf < 2; hf++) {
                const int j = 2 * c + hf, k = j & 3, u = j >> 2;
                const int x = (h.s1 >> (8 * k)) & 255, yy = (h.s2 >> (8 * k)) & 255, z = (h.s3 >> (8 * k)) & 255;
                const float sa = d * (float)(((u ? z : x) & 15) | ((x >> (2 * u)) & 48));
                const float sm = dm * (float)(((u ? (z >> 4) : yy) & 15) | ((yy >> (2 * u)) & 48));
                for (int ks = 0; ks < 2; ks++) {
                    int8 B;
                    for (int i = 0; i < 8; i++) {
                        const uint v = (w[4 * ks + (i >> 1)] >> (16 * (i & 1) + 4 * hf));
                        B[i] = (int)bfpair((float)(v & 15) * sa - sm, (float)((v >> 8) & 15) * sa - sm);
                    }
                    MG_STEP(B, 256 * sb + 32 * j + 16 * ks)
                }
            }
        }
    }
    MG_STORE
}

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_gemmg_q6k(global const uchar* QL0, global const uchar* QH0, global const char* SC0,
                          global const ushort* D0, int R, int K, global const int* tiles, global const int* plist,
                          global const ushort* xg, global float* Y, int ystride) {
    MG_HEAD
    const long nbe = (long)R * nb;
    global const uchar* QL = QL0 + ex * nbe * 128;
    global const uchar* QH = QH0 + ex * nbe * 64;
    global const char* SC = SC0 + ex * nbe * 16;
    global const ushort* D = D0 + ex * nbe;
    for (int sb = 0; sb < nb; sb++) {
        const long blk = (long)rr * nb + sb;
        global const uint* ql = (global const uint*)(QL + blk * 128);
        global const uint* qh = (global const uint*)(QH + blk * 64);
        const int16 scv = convert_int16(vload16(0, SC + blk * 16));
        const float d = h2f(D[blk]);
        for (int nn = 0; nn < 2; nn++)
            for (int p = 0; p < 4; p++)
                for (int ks = 0; ks < 2; ks++) {
                    const uint4 L = vload4(0, ql + (64 * nn + 32 * (p & 1) + 16 * ks) / 4);
                    const uint4 Hh = vload4(0, qh + (32 * nn + 16 * ks) / 4);
                    const float sa = d * (float)scv[8 * nn + 2 * p + ks];
                    int8 B;
                    for (int i = 0; i < 8; i++) {
                        const int sh = 16 * (i & 1);
                        const uint lv = L[i >> 1] >> (sh + 4 * (p >> 1)), hv = Hh[i >> 1] >> (sh + 2 * p);
                        const int c0 = (int)((lv & 15) | ((hv & 3) << 4)) - 32;
                        const int c1 = (int)(((lv >> 8) & 15) | (((hv >> 8) & 3) << 4)) - 32;
                        B[i] = (int)bfpair((float)c0 * sa, (float)c1 * sa);
                    }
                    MG_STEP(B, 256 * sb + 128 * nn + 32 * p + 16 * ks)
                }
    }
    MG_STORE
}

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void moe_gemmg_q80(global const char* QS0, global const ushort* D0, int R, int K, global const int* tiles,
                          global const int* plist, global const ushort* xg, global float* Y, int ystride) {
    MG_HEAD
    global const char* QS = QS0 + ex * (long)R * K;
    global const ushort* D = D0 + ex * (long)R * (K >> 5);
    for (int sb = 0; sb < nb; sb++) {
        global const uint* q = (global const uint*)(QS + (long)rr * K + 256 * sb);
        for (int j = 0; j < 8; j++) {
            const float sa = h2f(D[(long)rr * (K >> 5) + 8 * sb + j]);
            for (int ks = 0; ks < 2; ks++) {
                const uint4 w = vload4(0, q + 8 * j + 4 * ks);
                int8 B;
                for (int i = 0; i < 8; i++) {
                    const int v = (int)(w[i >> 1] >> (16 * (i & 1)));
                    B[i] = (int)bfpair((float)(char)(v & 255) * sa, (float)(char)((v >> 8) & 255) * sa);
                }
                MG_STEP(B, 256 * sb + 32 * j + 16 * ks)
            }
        }
    }
    MG_STORE
}

/* the router on many tokens: y [T][ystride] = W [R][K] . x [T][K] fp32, one sub-group per (row, 8 tokens); every
   sum is taken in the order of k_gemv_f32 (lane-strided partials, then the sub-group sum), so the logits are the same */
REQ kernel void k_gemv_f32t(global const float* W, int R, int K, global const float* x, int T, global float* y,
                            int ystride) {
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (row >= R) return;
    const int l = get_sub_group_local_id(), tb = get_group_id(1) * 8;
    global const float4* w = (global const float4*)(W + (long)row * K);
    float a[8];
    for (int t = 0; t < 8; t++) a[t] = 0.f;
    for (int k = l; k < K / 4; k += SGS) {
        const float4 wv = w[k];
        for (int t = 0; t < 8; t++) {
            if (tb + t >= T) break;
            const float4 p = wv * ((global const float4*)(x + (long)(tb + t) * K))[k];
            a[t] += (p.x + p.y) + (p.z + p.w);
        }
    }
    for (int t = 0; t < 8; t++) {
        if (tb + t >= T) break;
        const float s = sub_group_reduce_add(a[t]);
        if (l == 0) y[(long)(tb + t) * ystride + row] = s;
    }
}

/* the router on prompt chunks, register-tiled: one sub-group per (8 rows, 8 tokens), so every W and x piece read is
   used 8 times (k_gemv_f32t reads each token row once per router row). Every sum is taken in the order of
   k_gemv_f32 (the same lane-strided partials, then the sub-group sum): the logits are the same bits. */
REQ kernel void k_gemv_f32r(global const float* W, int R, int K, global const float* x, int T, global float* y,
                            int ystride) {
    const int r0 = (get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id()) * 8;
    if (r0 >= R) return;
    const int l = get_sub_group_local_id(), tb = get_group_id(1) * 8;
    const int nr = min(8, R - r0), nt = min(8, T - tb);
    float a[8][8];
    for (int i = 0; i < 8; i++)
        for (int t = 0; t < 8; t++) a[i][t] = 0.f;
    for (int k = l; k < K / 4; k += SGS) {
        float4 xv[8];
        for (int t = 0; t < 8; t++) xv[t] = t < nt ? ((global const float4*)(x + (long)(tb + t) * K))[k] : (float4)0.f;
        for (int i = 0; i < 8; i++) {
            if (i >= nr) break;
            const float4 wv = ((global const float4*)(W + (long)(r0 + i) * K))[k];
            for (int t = 0; t < 8; t++) {
                const float4 p = wv * xv[t];
                a[i][t] += (p.x + p.y) + (p.z + p.w);
            }
        }
    }
    for (int i = 0; i < 8; i++) {
        if (i >= nr) break;
        for (int t = 0; t < 8; t++) {
            if (t >= nt) break;
            const float s = sub_group_reduce_add(a[i][t]);
            if (l == 0) y[(long)(tb + t) * ystride + r0 + i] = s;
        }
    }
}
