/* attn.cl - Kindi on Intel Arc: gated attention over the fp16 K/V cache on the matrix units (fp16 DPAS, fp32
   accumulation, online softmax). Copyright (c) 2026 Amir Husain.
   SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.

   The query rows of one KV head g are the pairs (token t, head g * REP + r), row = t * REP + r; a sub-group takes 8
   rows (one DPAS M tile) and keeps their 256-dim queries (fp16, pre-scaled by 1 / sqrt(HD)) and outputs (fp32) in
   registers (built with the large register file). Keys come in blocks of 64 positions:
     S = q K^T: per 16 positions 16 DPAS over the dims (K rows by 2-D transposed block reads: lane = position);
     masked by causality (row t sees positions <= pos + t), online max / sum per row;
     O += P V: P (lane = position, the A layout of the DPAS) times V (2-D VNNI block reads: lane = dim).
   k_fa_split: one sub-group per (8 rows, KV head, split of SPL positions); writes (m, l, O) per row and split, merged
   by k_fa_merge. k_fa_pf: 8 sub-groups (64 rows) per work-group, all positions up to the last row's, a barrier per
   block so the sub-groups read the same K / V lines; writes O * sigmoid(gate) directly. */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SGS 16
#define REQ __attribute__((intel_reqd_sub_group_size(SGS)))
#define HD 256
#ifndef KB
#define KB 64                  /* keys per block (-DKB=128: half the softmax reductions per key) */
#endif
/* the B operand of S = q K^T for keys kpos .. + 15, dims 16 ks .. + 15: from the position-major cache (transposed
   2-D reads), or with -DKT from the dims-major copy Kt [NKV][HD][ctx] (k_kt) by the same VNNI reads as V */
#ifdef KT
#define K_READ(kb, ks, kpos)                                                                                       \
    intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)Kc, ctx * 2, NKV * HD, ctx * 2,             \
        (int2)((kpos), g * HD + 16 * (ks)), kb)
#else
#define K_READ(kb, ks, kpos)                                                                                       \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)Kc, NKV * HD * 2, ctx, NKV * HD * 2,         \
        (int2)((g * HD + 16 * (ks)) / 2, (kpos)), kb)
#endif

inline float ksig(float x) { return 1.f / (1.f + exp(-x)); }

/* FA_NATIVE: the softmax exponentials by the hardware exp2 (needs -cl-fast-relaxed-math: IGC crashes otherwise); FA_PROBE (timing only, wrong results):
   1 = no softmax (P = S), 2 = no K / V reads (constant B tiles) */
#ifndef NEG_INF
#define NEG_INF (-INFINITY)
#endif
#ifndef FEXP
#ifdef FA_NATIVE
#define FEXP(x) native_exp2((x) * 1.44269504f)
#else
#define FEXP(x) exp(x)
#endif
#endif
#ifndef FA_PROBE
#define FA_PROBE 0
#endif
#ifndef FA_PIPE                 /* 1: software-pipelined K / V tile reads */
#define FA_PIPE 0
#endif
#define V_READ(vb, i, kpos) intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)Vc, NKV * HD * 2, \
    ctx, NKV * HD * 2, (int2)(g * HD + 16 * (i), (kpos)), vb)
#ifndef FA_QSLM                 /* 1: the queries in local memory, not registers (frees 64 registers: the default
                                   build spills ~10.7 KB in k_fa_pf, 164 scratch messages per key block); implies FA_ILP */
#define FA_QSLM 0
#endif
#if FA_QSLM
#undef FA_ILP
#define FA_ILP 1
#endif
#ifndef FA_NSG                  /* sub-groups per work-group (the local query buffer of FA_QSLM) */
#define FA_NSG 8
#endif
#ifndef FA_ILP                  /* 1: the S chains of a key block interleaved (more DPAS in flight per thread) */
#define FA_ILP 0
#endif
/* the state of a sub-group's 8 rows */
#if FA_QSLM
/* query tile ks of the sub-group's 8 rows: element m of lane l at qs[128 ks + 16 m + l] (sub-group block reads) */
#define FA_QA(ks) as_short8(intel_sub_group_block_read_us8(qs + 128 * (ks)))
#define FA_QW(ks, m, v) qs[128 * (ks) + 16 * (m) + get_sub_group_local_id()] = as_ushort(v)
#define FA_VARS                                                                                                        \
    local ushort FA_Q[FA_NSG * HD / 16 * 128];                                                                         \
    local ushort* qs = FA_Q + get_sub_group_id() * (HD / 16 * 128);                                                    \
    float8 O[HD / 16];                                                                                                 \
    float8 mrow = (float8)(NEG_INF), lrow = (float8)(0.f);                                                             \
    int8 qpos;
#else
#define FA_QA(ks) qa[ks]
#define FA_QW(ks, m, v) qa[ks][m] = as_short(v)
#define FA_VARS                                                                                                    \
    short8 qa[HD / 16];                                                                                            \
    float8 O[HD / 16];                                                                                             \
    float8 mrow = (float8)(NEG_INF), lrow = (float8)(0.f);                                                       \
    int8 qpos;
#endif

/* rows r0 .. r0 + 7 of KV head g: queries (scaled, fp16) and their positions; rows past M get position -1 */
#define FA_LOAD(r0)                                                                                                \
    for (int m = 0; m < 8; m++) {                                                                                  \
        const int row = min((r0) + m, M - 1), t = row / REP, h = g * REP + row % REP;                              \
        qpos[m] = (r0) + m < M ? pos0 + t : -1;                                                                    \
        global const float* q = Qr + ((long)t * NH + h) * HD;                                                      \
        for (int ks = 0; ks < HD / 16; ks++) {                                                                     \
            const float v = q[16 * ks + get_sub_group_local_id()] * scale;                                         \
            FA_QW(ks, m, (half)v);                                                                                     \
        }                                                                                                          \
    }                                                                                                              \
    for (int i = 0; i < HD / 16; i++) O[i] = (float8)0.f;                                                              \
    if (FA_QSLM) sub_group_barrier(CLK_LOCAL_MEM_FENCE);

/* keys k0 .. k0 + KB - 1 (positions < kend) */
#define FA_BLOCK(k0)                                                                                               \
    {                                                                                                              \
        float8 S[KB / 16];                                                                                         \
        const int ln = get_sub_group_local_id();                                                                   \
        if (FA_ILP) {             /* the key tiles' DPAS chains interleaved: KB / 16 independent accumulators */   \
            for (int j = 0; j < KB / 16; j++) S[j] = (float8)0.f;                                                  \
            for (int ks = 0; ks < HD / 16; ks++) {                                                                     \
                const short8 qk = FA_QA(ks);                                                                           \
                for (int j = 0; j < KB / 16; j++) {                                                                    \
                    uint kb[8];                                                                                        \
                    K_READ(kb, ks, (k0) + 16 * j);                                                                     \
                    S[j] = intel_sub_group_f16_f16_matrix_mad_k16(qk, as_int8(vload8(0, kb)), S[j]);                   \
                }                                                                                                      \
            }                                                                                                          \
            for (int j = 0; j < KB / 16; j++) {                                                                    \
                const int kp = (k0) + 16 * j + ln;                                                                 \
                for (int m = 0; m < 8; m++) if (kp > qpos[m] || kp >= kend) S[j][m] = NEG_INF;                     \
            }                                                                                                      \
        } else                                                                                                     \
        for (int j = 0; j < KB / 16; j++) {                                                                        \
            float8 s = (float8)0.f;                                                                                \
            if (FA_PIPE) {        /* the next K tile is read while the current one is multiplied */                \
                uint ka[8], kc[8];                                                                                 \
                K_READ(ka, 0, (k0) + 16 * j);                                                                      \
                for (int ks = 0; ks < HD / 16; ks += 2) {                                                          \
                    K_READ(kc, ks + 1, (k0) + 16 * j);                                                             \
                    s = intel_sub_group_f16_f16_matrix_mad_k16(FA_QA(ks), as_int8(vload8(0, ka)), s);                  \
                    if (ks + 2 < HD / 16) K_READ(ka, ks + 2, (k0) + 16 * j);                                       \
                    s = intel_sub_group_f16_f16_matrix_mad_k16(FA_QA(ks + 1), as_int8(vload8(0, kc)), s);              \
                }                                                                                                  \
            } else                                                                                                 \
            for (int ks = 0; ks < HD / 16; ks++) {                                                                 \
                uint kb[8];                                                                                        \
                if (FA_PROBE == 2) { for (int z = 0; z < 8; z++) kb[z] = 0x3c003c00u ^ (uint)z; }                  \
                else K_READ(kb, ks, (k0) + 16 * j);                                                                \
                s = intel_sub_group_f16_f16_matrix_mad_k16(FA_QA(ks), as_int8(vload8(0, kb)), s);                      \
            }                                                                                                      \
            const int kp = (k0) + 16 * j + ln;                                                                     \
            for (int m = 0; m < 8; m++) if (kp > qpos[m] || kp >= kend) s[m] = NEG_INF;                            \
            S[j] = s;                                                                                              \
        }                                                                                                          \
        float8 bm = S[0];                                                                                          \
        for (int j = 1; j < KB / 16; j++) bm = fmax(bm, S[j]);                                                     \
        float8 mn;                                                                                                 \
        for (int m = 0; m < 8; m++) mn[m] = FA_PROBE == 1 ? 0.f : fmax(mrow[m], sub_group_reduce_max(bm[m]));                          \
        float8 al, ls = (float8)0.f;                                                                               \
        for (int m = 0; m < 8; m++) al[m] = mn[m] == NEG_INF ? 1.f : FEXP(mrow[m] - mn[m]);                       \
        for (int j = 0; j < KB / 16; j++)                                                                          \
            for (int m = 0; m < 8; m++) {                                                                          \
                const float e = FA_PROBE == 1 ? S[j][m] : mn[m] == NEG_INF ? 0.f : FEXP(S[j][m] - mn[m]);                                   \
                S[j][m] = e; ls[m] += e;                                                                           \
            }                                                                                                      \
        for (int m = 0; m < 8; m++) lrow[m] = FA_PROBE == 1 ? 1.f : lrow[m] * al[m] + sub_group_reduce_add(ls[m]);                       \
        mrow = mn;                                                                                                 \
        for (int i = 0; i < HD / 16; i++) O[i] *= al;                                                              \
        for (int j = 0; j < KB / 16; j++) {                                                                        \
            short8 pa;                                                                                             \
            for (int m = 0; m < 8; m++) pa[m] = as_short((half)S[j][m]);                                           \
            if (FA_PIPE) {        /* the next V tile is read while the current one is multiplied */                \
                uint va[8], vc[8];                                                                                 \
                V_READ(va, 0, (k0) + 16 * j);                                                                      \
                for (int i = 0; i < HD / 16; i += 2) {                                                             \
                    V_READ(vc, i + 1, (k0) + 16 * j);                                                              \
                    O[i] = intel_sub_group_f16_f16_matrix_mad_k16(pa, as_int8(vload8(0, va)), O[i]);               \
                    if (i + 2 < HD / 16) V_READ(va, i + 2, (k0) + 16 * j);                                         \
                    O[i + 1] = intel_sub_group_f16_f16_matrix_mad_k16(pa, as_int8(vload8(0, vc)), O[i + 1]);       \
                }                                                                                                  \
            } else                                                                                                 \
            for (int i = 0; i < HD / 16; i++) {                                                                    \
                uint vb[8];                                                                                        \
                if (FA_PROBE == 2) { for (int z = 0; z < 8; z++) vb[z] = 0x3c003c00u ^ (uint)z; }                  \
                else intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)Vc, NKV * HD * 2,          \
                    ctx, NKV * HD * 2, (int2)(g * HD + 16 * i, (k0) + 16 * j), vb);                                \
                O[i] = intel_sub_group_f16_f16_matrix_mad_k16(pa, as_int8(vload8(0, vb)), O[i]);                               \
            }                                                                                                      \
        }                                                                                                          \
    }

#undef FA_NSG
#define FA_NSG 1
REQ __attribute__((reqd_work_group_size(16, 1, 1)))
kernel void k_fa_split(global const float* Qr, global const half* Kc, global const half* Vc, int NH, int NKV, int T,
                       int ctx, global const int* prm, float scale, int SPL, global float* Part) {
    const int g = get_group_id(1), s = get_group_id(2), r0 = get_group_id(0) * 8;
    const int REP = NH / NKV, M = T * REP, pos0 = prm[0];
    const int kend = min(pos0 + T, (s + 1) * SPL), kbeg = s * SPL;
    if (kbeg >= pos0 + T) return;
    FA_VARS
    FA_LOAD(r0)
    for (int k0 = kbeg; k0 < kend; k0 += KB) FA_BLOCK(k0)
    /* partial of (row, split): m, l, O[HD] */
    const int ln = get_sub_group_local_id(), nsp = get_num_groups(2);
    for (int m = 0; m < 8; m++) {
        if (r0 + m >= M) break;
        global float* pp = Part + ((long)(r0 + m + g * M) * nsp + s) * (HD + 2);
        if (ln == 0) { pp[0] = mrow[m]; pp[1] = lrow[m]; }
        for (int i = 0; i < HD / 16; i++) pp[2 + 16 * i + ln] = O[i][m];
    }
}
#undef FA_NSG
#define FA_NSG 8

/* one work-group of HD lanes per (KV head g, row): o = sum_s e^(m_s - M) O_s / sum_s e^(m_s - M) l_s, times
   sigmoid(gate) of the row's head -> Out [T][NH * HD] */
kernel void k_fa_merge(global const float* Part, global const float* Q, int QS, int NH, int NKV, int T, int nsp,
                       global const int* prm, int SPL, global float* Out) {
    const int REP = NH / NKV, M = T * REP;
    const int gr = get_group_id(0), g = gr / M, row = gr % M, i = get_local_id(0);
    const int t = row / REP, h = g * REP + row % REP;
    const int ns = min(nsp, (prm[0] + t) / SPL + 1);
    global const float* base = Part + (long)(row + g * M) * nsp * (HD + 2);
    float Mx = NEG_INF;
    for (int s = 0; s < ns; s++) Mx = fmax(Mx, base[s * (HD + 2)]);
    float L = 0.f, o = 0.f;
    for (int s = 0; s < ns; s++) {
        global const float* pp = base + s * (HD + 2);
        const float e = pp[0] == NEG_INF ? 0.f : exp(pp[0] - Mx);
        L += e * pp[1];
        o += e * pp[2 + i];
    }
    Out[(long)t * NH * HD + h * HD + i] = o / L * ksig(Q[(long)t * QS + h * 2 * HD + HD + i]);
}

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void k_fa_pf(global const float* Qr, global const half* Kc, global const half* Vc, int NH, int NKV, int T,
                    int ctx, global const int* prm, float scale, global const float* Q, int QS, global float* Out) {
    const int g = get_group_id(1), REP = NH / NKV, M = T * REP, pos0 = prm[0];
    const int wr0 = get_group_id(0) * 64, r0 = wr0 + 8 * get_sub_group_id();
    const int lastrow = min(wr0 + 63, M - 1);
    const int kend = pos0 + lastrow / REP + 1;                      /* keys the work-group's last row sees */
    FA_VARS
    FA_LOAD(r0)
    for (int k0 = 0; k0 < kend; k0 += KB) {
        FA_BLOCK(k0)
        barrier(CLK_GLOBAL_MEM_FENCE);
    }
    const int ln = get_sub_group_local_id();
    for (int m = 0; m < 8; m++) {
        const int row = r0 + m;
        if (row >= M) break;
        const int t = row / REP, h = g * REP + row % REP;
        for (int i = 0; i < HD / 16; i++) {
            const int d = 16 * i + ln;
            Out[(long)t * NH * HD + h * HD + d] = O[i][m] / lrow[m] * ksig(Q[(long)t * QS + h * 2 * HD + HD + d]);
        }
    }
}

/* k_fa_pfs: the prompt attention of k_fa_pf with the keys split across work-groups (dimension 2, NS splits of
   SL = the keys up to the work-group's last row / NS, rounded up to KB): NS times the work-groups at long positions.
   Writes (m, l, O) per (row, split) like k_fa_split (an empty split writes m = -inf, l = 0); k_fa_pmerge merges. */
REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void k_fa_pfs(global const float* Qr, global const half* Kc, global const half* Vc, int NH, int NKV, int T,
                     int ctx, global const int* prm, float scale, global float* Part) {
    const int g = get_group_id(1), s = get_group_id(2), ns = get_num_groups(2), REP = NH / NKV, M = T * REP;
    const int pos0 = prm[0];
    const int wr0 = get_group_id(0) * 64, r0 = wr0 + 8 * get_sub_group_id();
    const int lastrow = min(wr0 + 63, M - 1);
    const int kall = pos0 + lastrow / REP + 1;
    const int SL = ((kall + ns - 1) / ns + KB - 1) / KB * KB;
    const int kbeg = s * SL, kend = min(kall, kbeg + SL);
    FA_VARS
    FA_LOAD(r0)
    for (int k0 = kbeg; k0 < kend; k0 += KB) {
        FA_BLOCK(k0)
        barrier(CLK_GLOBAL_MEM_FENCE);
    }
    const int ln = get_sub_group_local_id();
    for (int m = 0; m < 8; m++) {
        if (r0 + m >= M) break;
        global float* pp = Part + ((long)(r0 + m + g * M) * ns + s) * (HD + 2);
        if (ln == 0) { pp[0] = mrow[m]; pp[1] = lrow[m]; }
        for (int i = 0; i < HD / 16; i++) pp[2 + 16 * i + ln] = O[i][m];
    }
}

/* one work-group of HD lanes per (KV head g, row): the NS partials of k_fa_pfs -> O * sigmoid(gate) */
kernel void k_fa_pmerge(global const float* Part, global const float* Q, int QS, int NH, int NKV, int T, int ns,
                        global float* Out) {
    const int REP = NH / NKV, M = T * REP;
    const int gr = get_group_id(0), g = gr / M, row = gr % M, i = get_local_id(0);
    const int t = row / REP, h = g * REP + row % REP;
    global const float* base = Part + (long)(row + g * M) * ns * (HD + 2);
    float Mx = NEG_INF;
    for (int s = 0; s < ns; s++) Mx = fmax(Mx, base[s * (HD + 2)]);
    float L = 0.f, o = 0.f;
    for (int s = 0; s < ns; s++) {
        global const float* pp = base + s * (HD + 2);
        const float e = pp[0] == NEG_INF ? 0.f : exp(pp[0] - Mx);
        L += e * pp[1];
        o += e * pp[2 + i];
    }
    Out[(long)t * NH * HD + h * HD + i] = o / L * ksig(Q[(long)t * QS + h * 2 * HD + HD + i]);
}

/* the dims-major copy of the new K rows: Kt [g][d][pos] = Kc [pos][g][d] for pos0 .. pos0 + T - 1 (-DKT kernels) */
kernel void k_kt(global const half* Kc, global half* Kt, int NKV, int T, int ctx, global const int* prm) {
    const long i = get_global_id(0), n = (long)T * NKV * HD;
    if (i >= n) return;
    const int t = i / (NKV * HD), gd = i % (NKV * HD), pos = prm[0] + t;
    Kt[(long)gd * ctx + pos] = Kc[(long)pos * NKV * HD + gd];
}

/* ---------------------------------------------------------------- k_fa_pf2: prompt attention, more reuse per load
   A sub-group pair takes 16 query rows (two DPAS M tiles); sub-group `hf` of the pair owns the output dims
   128 hf .. + 127 and the query dims of the same half. Each K tile read feeds both M tiles (S over its dims half),
   the two halves of S are added through local memory, and each V tile read feeds both M tiles: four times fewer
   K/V reads per row than k_fa_pf. Work-group: 8 sub-groups = 4 pairs = 64 rows (the grid of k_fa_pf); keys in blocks
   of KB2. Writes O * sigmoid(gate). */
#ifndef KB2
#define KB2 32
#endif
REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void k_fa_pf2(global const float* Qr, global const half* Kc, global const half* Vc, int NH, int NKV, int T,
                     int ctx, global const int* prm, float scale, global const float* Q, int QS, global float* Out) {
    const int g = get_group_id(1), REP = NH / NKV, M = T * REP, pos0 = prm[0];
    const int sg = get_sub_group_id(), pr = sg >> 1, hf = sg & 1, ln = get_sub_group_local_id();
    const int wr0 = get_group_id(0) * 64, r0 = wr0 + 16 * pr;
    const int lastrow = min(wr0 + 63, M - 1);
    const int kend = pos0 + lastrow / REP + 1;
    local float xs[8][2][KB2 / 16][8][16];                 /* [sub-group][M tile][key tile][row][lane] */
    short8 qa[2][HD / 32];
    float8 O[2][HD / 32];
    float8 mrow[2], lrow[2];
    int8 qpos[2];
    for (int mt = 0; mt < 2; mt++) {
        mrow[mt] = (float8)(NEG_INF);
        lrow[mt] = (float8)(0.f);
        for (int m = 0; m < 8; m++) {
            const int rw = r0 + 8 * mt + m, row = min(rw, M - 1), t = row / REP, h = g * REP + row % REP;
            qpos[mt][m] = rw < M ? pos0 + t : -1;
            global const float* q = Qr + ((long)t * NH + h) * HD + 128 * hf;
            for (int ks = 0; ks < HD / 32; ks++) qa[mt][ks][m] = as_short((half)(q[16 * ks + ln] * scale));
        }
        for (int i = 0; i < HD / 32; i++) O[mt][i] = (float8)0.f;
    }
    for (int k0 = 0; k0 < kend; k0 += KB2) {
        float8 S[2][KB2 / 16];
        for (int j = 0; j < KB2 / 16; j++) {
            S[0][j] = (float8)0.f;
            S[1][j] = (float8)0.f;
            for (int ks = 0; ks < HD / 32; ks++) {
                uint kb[8];
                K_READ(kb, 8 * hf + ks, k0 + 16 * j);
                const int8 b = as_int8(vload8(0, kb));
                S[0][j] = intel_sub_group_f16_f16_matrix_mad_k16(qa[0][ks], b, S[0][j]);
                S[1][j] = intel_sub_group_f16_f16_matrix_mad_k16(qa[1][ks], b, S[1][j]);
            }
            for (int mt = 0; mt < 2; mt++)
                for (int m = 0; m < 8; m++) xs[sg][mt][j][m][ln] = S[mt][j][m];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int mt = 0; mt < 2; mt++) {
            for (int j = 0; j < KB2 / 16; j++) {
                const int kp = k0 + 16 * j + ln;
                for (int m = 0; m < 8; m++) {
                    float s = S[mt][j][m] + xs[sg ^ 1][mt][j][m][ln];
                    if (kp > qpos[mt][m] || kp >= kend) s = NEG_INF;
                    S[mt][j][m] = s;
                }
            }
            float8 bm = S[mt][0];
            for (int j = 1; j < KB2 / 16; j++) bm = fmax(bm, S[mt][j]);
            float8 mn, al, ls = (float8)0.f;
            for (int m = 0; m < 8; m++) mn[m] = fmax(mrow[mt][m], sub_group_reduce_max(bm[m]));
            for (int m = 0; m < 8; m++) al[m] = mn[m] == NEG_INF ? 1.f : exp(mrow[mt][m] - mn[m]);
            for (int j = 0; j < KB2 / 16; j++)
                for (int m = 0; m < 8; m++) {
                    const float e = mn[m] == NEG_INF ? 0.f : exp(S[mt][j][m] - mn[m]);
                    S[mt][j][m] = e;
                    ls[m] += e;
                }
            for (int m = 0; m < 8; m++) lrow[mt][m] = lrow[mt][m] * al[m] + sub_group_reduce_add(ls[m]);
            mrow[mt] = mn;
            for (int i = 0; i < HD / 32; i++) O[mt][i] *= al;
        }
        for (int j = 0; j < KB2 / 16; j++) {
            short8 pa0, pa1;
            for (int m = 0; m < 8; m++) {
                pa0[m] = as_short((half)S[0][j][m]);
                pa1[m] = as_short((half)S[1][j][m]);
            }
            for (int i = 0; i < HD / 32; i++) {
                uint vb[8];
                intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)Vc, NKV * HD * 2, ctx, NKV * HD * 2,
                    (int2)(g * HD + 128 * hf + 16 * i, k0 + 16 * j), vb);
                const int8 b = as_int8(vload8(0, vb));
                O[0][i] = intel_sub_group_f16_f16_matrix_mad_k16(pa0, b, O[0][i]);
                O[1][i] = intel_sub_group_f16_f16_matrix_mad_k16(pa1, b, O[1][i]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);                       /* xs is rewritten by the next block */
    }
    for (int mt = 0; mt < 2; mt++)
        for (int m = 0; m < 8; m++) {
            const int row = r0 + 8 * mt + m;
            if (row >= M) break;
            const int t = row / REP, h = g * REP + row % REP;
            for (int i = 0; i < HD / 32; i++) {
                const int d = 128 * hf + 16 * i + ln;
                Out[(long)t * NH * HD + h * HD + d] = O[mt][i][m] / lrow[mt][m] *
                                                      ksig(Q[(long)t * QS + h * 2 * HD + HD + d]);
            }
        }
}

/* ---------------------------------------------------------------- k_fa_pf3: prompt attention, keys x queries
   The orientation of Intel's public SDPA design (ideas only): S^T = K Q^T with keys as the DPAS M rows and 16 query
   rows on the lanes, so the softmax statistics of a query are its lane's own values (no shuffles), and every K / V
   element is read once per work-group. Work-group: 4 sub-groups, 16 query rows (one per lane) of KV head g; keys in
   blocks of 64: phase A, sub-group sg scores keys 16 sg .. + 15 against the 16 queries (K tiles by plain 2-D reads,
   Q^T from local memory); the block max / sum are combined through local memory; P goes to local memory as fp16;
   phase B, sub-group sg accumulates O for the 16 queries and the head dims 64 sg .. + 63 (P from local memory, V by
   VNNI reads). Writes O / l * sigmoid(gate). Grid ((M + 15) / 16, NKV), local 64. */
REQ __attribute__((reqd_work_group_size(64, 1, 1)))
kernel void k_fa_pf3(global const float* Qr, global const half* Kc, global const half* Vc, int NH, int NKV, int T,
                     int ctx, global const int* prm, float scale, global const float* Q, int QS, global float* Out) {
    const int g = get_group_id(1), REP = NH / NKV, M = T * REP, pos0 = prm[0];
    const int sg = get_sub_group_id(), ln = get_sub_group_local_id();
    const int q0 = get_group_id(0) * 16, lastrow = min(q0 + 15, M - 1);
    const int kend = pos0 + lastrow / REP + 1;
    local uint qT[HD / 2][16];                              /* Q^T: dims pair x query (fp16 pairs), scaled */
    local half Ps[64][16];                                  /* P of the block: key x query */
    local float pm[4][16], psm[4][16], al[16], lfin[16];
    /* Q^T into local memory: work-item w takes query w % 16, dim pairs w / 16 + 4 j */
    {
        const int i = get_local_id(0), q = i % 16, row = min(q0 + q, M - 1), t = row / REP, h = g * REP + row % REP;
        global const float* qr = Qr + ((long)t * NH + h) * HD;
        for (int pp = i / 16; pp < HD / 2; pp += 4)
            qT[pp][q] = (uint)as_ushort((half)(qr[2 * pp] * scale)) | ((uint)as_ushort((half)(qr[2 * pp + 1] * scale)) << 16);
    }
    const int myrow = q0 + ln;
    const int qpos = myrow < M ? pos0 + myrow / REP : -1;  /* the lane's query position */
    float mrow = -INFINITY, lrow = 0.f;                     /* the lane's query (phase A orientation) */
    float8 O[2][4];                                         /* phase B: [query tile][dims tile of the sub-group] */
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < 4; b++) O[a][b] = (float8)0.f;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k0 = 0; k0 < kend; k0 += 64) {
        /* phase A: keys k0 + 16 sg + 8 mt + m (rows) x queries (lanes) */
        float8 s[2];
        s[0] = (float8)0.f;
        s[1] = (float8)0.f;
        for (int ks = 0; ks < HD / 16; ks++) {
            int8 b;
            for (int v = 0; v < 8; v++) b[v] = (int)qT[8 * ks + v][ln];
            for (int mt = 0; mt < 2; mt++) {
                ushort ka[8];
                intel_sub_group_2d_block_read_16b_8r16x1c((global void*)Kc, NKV * HD * 2, ctx, NKV * HD * 2,
                                                          (int2)(g * HD + 16 * ks, k0 + 16 * sg + 8 * mt), ka);
                short8 a;
                for (int m = 0; m < 8; m++) a[m] = as_short(ka[m]);
                s[mt] = intel_sub_group_f16_f16_matrix_mad_k16(a, b, s[mt]);
            }
        }
        float mx = -INFINITY;
        for (int mt = 0; mt < 2; mt++)
            for (int m = 0; m < 8; m++) {
                const int kp = k0 + 16 * sg + 8 * mt + m;
                if (kp > qpos || kp >= kend) s[mt][m] = -INFINITY;
                mx = fmax(mx, s[mt][m]);
            }
        pm[sg][ln] = mx;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float mn = fmax(fmax(fmax(mrow, pm[0][ln]), fmax(pm[1][ln], pm[2][ln])), pm[3][ln]);
        const float alpha = mn == -INFINITY ? 1.f : exp(mrow - mn);
        float ps = 0.f;
        for (int mt = 0; mt < 2; mt++)
            for (int m = 0; m < 8; m++) {
                const float e = mn == -INFINITY ? 0.f : exp(s[mt][m] - mn);
                ps += e;
                Ps[16 * sg + 8 * mt + m][ln] = (half)e;
            }
        psm[sg][ln] = ps;
        if (sg == 0) al[ln] = alpha;
        mrow = mn;
        barrier(CLK_LOCAL_MEM_FENCE);
        lrow = lrow * alpha + psm[0][ln] + psm[1][ln] + psm[2][ln] + psm[3][ln];
        /* phase B: O [queries 8 qt + m][dims 64 sg + 16 dt + lane] += P V */
        for (int qt = 0; qt < 2; qt++) {
            float8 a8;
            for (int m = 0; m < 8; m++) a8[m] = al[8 * qt + m];
            for (int dt = 0; dt < 4; dt++) O[qt][dt] *= a8;
        }
        for (int kt = 0; kt < 4; kt++) {
            short8 pa[2];
            for (int qt = 0; qt < 2; qt++)
                for (int m = 0; m < 8; m++) pa[qt][m] = as_short(Ps[16 * kt + ln][8 * qt + m]);
            for (int dt = 0; dt < 4; dt++) {
                uint vb[8];
                intel_sub_group_2d_block_read_transform_16b_16r16x1c((global void*)Vc, NKV * HD * 2, ctx, NKV * HD * 2,
                    (int2)(g * HD + 64 * sg + 16 * dt, k0 + 16 * kt), vb);
                const int8 b = as_int8(vload8(0, vb));
                O[0][dt] = intel_sub_group_f16_f16_matrix_mad_k16(pa[0], b, O[0][dt]);
                O[1][dt] = intel_sub_group_f16_f16_matrix_mad_k16(pa[1], b, O[1][dt]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);                       /* Ps / pm / psm / al are rewritten by the next block */
    }
    if (sg == 0) lfin[ln] = lrow;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int qt = 0; qt < 2; qt++)
        for (int m = 0; m < 8; m++) {
            const int row = q0 + 8 * qt + m;
            if (row >= M) break;
            const int t = row / REP, h = g * REP + row % REP;
            const float inv = 1.f / lfin[8 * qt + m];
            for (int dt = 0; dt < 4; dt++) {
                const int d = 64 * sg + 16 * dt + ln;
                Out[(long)t * NH * HD + h * HD + d] = O[qt][dt][m] * inv * ksig(Q[(long)t * QS + h * 2 * HD + HD + d]);
            }
        }
}
