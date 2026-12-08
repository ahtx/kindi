/* ternary.cl - Kindi on Intel Arc: the Ternary-Bonsai kernels (GGUF type 143, PTQ1_0) and the Hadamard rotation of
   the activations. Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and
   COMMERCIAL-LICENSE.md.

   PTQ1_0 block: 128 weights in 28 bytes: qs[24] (5 trits per byte) | qh[2] (4 trits per byte) | fp16 d; weight
   (t - 1) d, t in {0, 1, 2}. Trit n of a byte b is ((b * 3^n) & 255) * 3 >> 8. Element order (digit-major):
     qs[i], i < 16, digit n < 5: element 16 n + i;   qs[16 + i], i < 8, digit n < 5: element 80 + 8 n + i;
     qh[i], i < 2, digit n < 4: element 120 + 2 n + i.
   The prompt products build the DPAS B operand by integer ops: bf16 bits 0x4300 | t = 128 + t exactly; per block
   C += d (P - 129 S) with S the activations' sum over the block's 128 values (k_sum128). */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SGS 16
#define REQ __attribute__((intel_reqd_sub_group_size(SGS)))
#define PB 28

inline uint trit(uint b, uint n) {
    const uint p = n == 0 ? 1u : n == 1 ? 3u : n == 2 ? 9u : n == 3 ? 27u : 81u;
    return (((b * p) & 255u) * 3u) >> 8;
}
inline float h2f(ushort h) { return vload_half(0, (const private half*)&h); }

/* ---------------------------------------------------------------- matrix-vector, nc columns (decode / verify)
   one sub-group per row: lane i takes the elements of qs[i] (and qs[16 + i], qh[i]) of every block; activations int8
   xq [nc][K] with fp32 scales xs [nc][K / 256] (the k_quant format). y[c * ystride + r] (+)= W[r] . x[c] */
REQ kernel void gemv_ptq(global const uchar* W, int R, int K, int nc, global const char* xq, global const float* xs,
                         global float* y, int ystride, int acc) {
    const int r = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id(), i = get_sub_group_local_id();
    if (r >= R) return;
    const int nb = K / 128;
    float a[8];
    for (int c = 0; c < 8; c++) a[c] = 0.f;
    global const uchar* w = W + (long)r * nb * PB;
    for (int b = 0; b < nb; b++, w += PB) {
        const uint q0 = w[i], q1 = i < 8 ? w[16 + i] : 0u, q2 = i < 2 ? w[24 + i] : 0u;
        const float d = h2f(as_ushort((uchar2)(w[26], w[27])));
        for (int c = 0; c < nc; c++) {
            global const char* x = xq + (long)c * K + 128 * b;
            int s = 0;
            for (int n = 0; n < 5; n++) s += ((int)trit(q0, n) - 1) * x[16 * n + i];
            if (i < 8)
                for (int n = 0; n < 5; n++) s += ((int)trit(q1, n) - 1) * x[80 + 8 * n + i];
            if (i < 2)
                for (int n = 0; n < 4; n++) s += ((int)trit(q2, n) - 1) * x[120 + 2 * n + i];
            a[c] += d * xs[(long)c * (K / 256) + b / 2] * (float)s;
        }
    }
    for (int c = 0; c < nc; c++) {
        const float v = sub_group_reduce_add(a[c]);
        if (i == 0) { global float* o = y + (long)c * ystride + r; *o = acc ? *o + v : v; }
    }
}

/* ---------------------------------------------------------------- prompt products (bf16 DPAS)
   work-group 128 = 8 sub-groups x 16 rows (lane = row), BT tokens per sub-group; grid ((T + BT - 1) / BT,
   (R + 127) / 128); xb [T][K] bf16, ST [K / 128][Tp] the block sums (k_sum128) */
#define BT 64
REQ kernel void k_sum128(global const ushort* xb, int T, int K, int Tp, global float* ST) {
    const long i = get_global_id(0), n = (long)T * (K / 128);
    if (i >= n) return;
    const int t = i / (K / 128), g = i % (K / 128);
    global const uint* v = (global const uint*)(xb + (long)t * K + 128 * g);
    float s = 0.f;
    for (int k = 0; k < 64; k++) { const uint u = v[k]; s += as_float(u << 16) + as_float(u & 0xFFFF0000u); }
    ST[(long)g * Tp + t] = s;
}

/* the B operand of K step s (values 16 s .. 16 s + 15 of the block) from the lane's 28 bytes q[] */
inline int8 ptq_b(const uchar* q, int s) {
    int8 B;
    for (int v = 0; v < 8; v++) {
        uint t0, t1;
        if (s < 5) {                                           /* digit s of qs[2v], qs[2v + 1] */
            t0 = trit(q[2 * v], s); t1 = trit(q[2 * v + 1], s);
        } else if (s < 7) {                                    /* digits 2 (s - 5), + 1 of qs[16 .. 23] */
            const int n = 2 * (s - 5) + (v >= 4), j = 2 * (v & 3);
            t0 = trit(q[16 + j], n); t1 = trit(q[17 + j], n);
        } else if (v < 4) {                                    /* digit 4 of qs[16 .. 23] */
            t0 = trit(q[16 + 2 * v], 4); t1 = trit(q[17 + 2 * v], 4);
        } else {                                               /* elements 120 + 2 n + i: digit n of qh[i] */
            const int n = v - 4;
            t0 = trit(q[24], n); t1 = trit(q[25], n);
        }
        B[v] = (int)(0x43004300u | t0 | (t1 << 16));
    }
    return B;
}

REQ __attribute__((reqd_work_group_size(128, 1, 1)))
kernel void gemm_ptq(global const uchar* W, int R, int K, global const ushort* xb, int Tp, int T,
                     global const float* ST, global float* y, int ystride, int acc) {
    const int l = get_sub_group_local_id(), sg = get_group_id(1) * (get_local_size(0) / SGS) + get_sub_group_id();
    const int r = sg * 16 + l, t0 = get_group_id(0) * BT, nb = K / 128, rr = min(r, R - 1);
    if (sg * 16 >= R) return;
    float8 C[BT / 8];
    for (int i = 0; i < BT / 8; i++) C[i] = (float8)0.f;
    global const uchar* w = W + (long)rr * nb * PB;
    for (int b = 0; b < nb; b++, w += PB) {
        uchar q[PB];
        const uint4 u0 = vload4(0, (global const uint*)w);
        const uint2 u1 = vload2(2, (global const uint*)w);
        const uint u2 = ((global const uint*)w)[6];
        uint uu[7] = {u0.s0, u0.s1, u0.s2, u0.s3, u1.s0, u1.s1, u2};
        for (int k = 0; k < PB; k++) q[k] = (uchar)(uu[k >> 2] >> (8 * (k & 3)));
        const float d = h2f((ushort)(q[26] | (q[27] << 8)));
        float8 TM[BT / 8];
        for (int i = 0; i < BT / 8; i++) TM[i] = (float8)0.f;
        for (int s = 0; s < 8; s++) {
            const int8 B = ptq_b(q, s);
            for (int h2 = 0; h2 < BT / 32; h2++) {
                ushort a32[32];
                intel_sub_group_2d_block_read_16b_32r16x1c((global void*)xb, 2 * K, Tp, 2 * K,
                                                           (int2)(128 * b + 16 * s, t0 + 32 * h2), a32);
                for (int q4 = 0; q4 < 4; q4++) {
                    short8 a;
                    for (int m = 0; m < 8; m++) a[m] = as_short(a32[8 * q4 + m]);
                    TM[4 * h2 + q4] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, B, TM[4 * h2 + q4]);
                }
            }
        }
        for (int i = 0; i < BT / 8; i++) C[i] += d * (TM[i] - 129.f * vload8(0, ST + (long)b * Tp + t0 + 8 * i));
    }
    if (r < R)
        for (int i = 0; i < BT / 8; i++)
            for (int m = 0; m < 8; m++) {
                const int t = t0 + 8 * i + m;
                if (t < T) { global float* o = y + (long)t * ystride + r; *o = acc ? *o + C[i][m] : C[i][m]; }
            }
}

/* ---------------------------------------------------------------- the rest of the ternary graph
   k_had: per token and block of HB values (HB a power of 2 <= 4096): y = H (s . x) / sqrt(HB) (post = 0, the
   activations before a folded product) or y = s . (H x) / sqrt(HB) (post = 1, the embedding rows); H the Sylvester
   Hadamard matrix (butterflies h = 1, 2, 4, ...). x [T][n] -> y [T][n] (y may be x). One work-group of 256 lanes per
   (block, token). */
kernel void k_had(global const float* x, global float* y, int n, global const float* sg, int HB, int post) {
    local float v[4096];
    const int blk = get_group_id(0), t = get_group_id(1), i = get_local_id(0), ls = get_local_size(0);
    const long base = (long)t * n + (long)blk * HB;
    global const float* s = sg + (long)blk * HB;
    for (int e = i; e < HB; e += ls) v[e] = post ? x[base + e] : x[base + e] * s[e];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int h = 1; h < HB; h <<= 1) {
        for (int p = i; p < HB / 2; p += ls) {
            const int a = (p / h) * 2 * h + (p % h), b = a + h;
            const float va = v[a], vb = v[b];
            v[a] = va + vb;
            v[b] = va - vb;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float sc = rsqrt((float)HB);
    for (int e = i; e < HB; e += ls) y[base + e] = v[e] * sc * (post ? s[e] : 1.f);
}

/* the embedding rows of the tokens prm[1 ..] from the PTQ1_0 matrix W [V][H] (before k_had post = 1) */
kernel void k_embed_ptq(global const uchar* W, int H, global const int* prm, global float* out) {
    const int t = get_group_id(0), i = get_local_id(0), ls = get_local_size(0);
    const long row = prm[1 + t];
    global const uchar* w = W + row * (H / 128) * PB;
    for (int e = i; e < H; e += ls) {
        global const uchar* b = w + (e / 128) * PB;
        const int k = e % 128;
        uint byte, n;
        if (k < 80) { byte = b[k % 16]; n = k / 16; }
        else if (k < 120) { byte = b[16 + (k - 80) % 8]; n = (k - 80) / 8; }
        else { byte = b[24 + (k - 120) % 2]; n = (k - 120) / 2; }
        const float d = h2f((ushort)(b[26] | (b[27] << 8)));
        out[(long)t * H + e] = ((float)trit(byte, n) - 1.f) * d;
    }
}

/* small fp32 products on fp32 rows: y[t * ystride + r] = W[r] . x[t] (one sub-group per (row, token)); the GDN
   beta / alpha projections, which read the normed rows before the rotation */
REQ kernel void k_mm_f32(global const float* W, int R, int K, global const float* x, int xstride, int T,
                         global float* y, int ystride) {
    const int u = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id(), i = get_sub_group_local_id();
    if (u >= R * T) return;
    const int r = u % R, t = u / R;
    global const float* w = W + (long)r * K;
    global const float* xx = x + (long)t * xstride;
    float s = 0.f;
    for (int k = i; k < K; k += SGS) s += w[k] * xx[k];
    s = sub_group_reduce_add(s);
    if (i == 0) y[(long)t * ystride + r] = s;
}

/* silu(gate) * up as fp32 rows [T][F] from gu [T][2F] (before the rotation of the down projection's input) */
kernel void k_swiglu_f(global const float* gu, int F, int T, global float* out) {
    const long i = get_global_id(0), n = (long)T * F;
    if (i >= n) return;
    const long t = i / F, c = i % F;
    const float g = gu[t * 2 * F + c];
    out[i] = g / (1.f + exp(-g)) * gu[t * 2 * F + F + c];
}

/* ---------------------------------------------------------------- gemv_ptq2: decode products, a lane per block
   one sub-group per row: lane i takes the row's blocks i, i + 16, ...; a block's 128 trits against its 128 int8
   activations with 4-way integer dot products (the trits of 4 consecutive elements packed as signed bytes t - 1) */
inline uint pack4(uint b0, uint b1, uint b2, uint b3, uint n) {
    return ((trit(b0, n) - 1u) & 255u) | (((trit(b1, n) - 1u) & 255u) << 8) | (((trit(b2, n) - 1u) & 255u) << 16) |
           (((trit(b3, n) - 1u) & 255u) << 24);
}
inline int dot4(uint a, uint b) { return dot(as_char4(a), as_char4(b)); }

REQ kernel void gemv_ptq2(global const uchar* W, int R, int K, int nc, global const char* xq, global const float* xs,
                          global float* y, int ystride, int acc) {
    const int r = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id(), i = get_sub_group_local_id();
    if (r >= R) return;
    const int nb = K / 128;
    float a[8];
    for (int c = 0; c < 8; c++) a[c] = 0.f;
    for (int b = i; b < nb; b += SGS) {
        global const uchar* w = W + ((long)r * nb + b) * PB;
        uchar q[PB];
        for (int k = 0; k < PB; k++) q[k] = w[k];
        const float d = h2f((ushort)(q[26] | (q[27] << 8)));
        uint tq[32];                                       /* the block's 128 values t - 1 as packed signed bytes */
        for (int n = 0; n < 5; n++)                        /* elements 16 n .. + 15: digit n of qs[0 .. 15] */
            for (int j = 0; j < 4; j++) tq[4 * n + j] = pack4(q[4 * j], q[4 * j + 1], q[4 * j + 2], q[4 * j + 3], n);
        for (int n = 0; n < 5; n++)                        /* elements 80 + 8 n .. + 7: digit n of qs[16 .. 23] */
            for (int j = 0; j < 2; j++)
                tq[20 + 2 * n + j] = pack4(q[16 + 4 * j], q[17 + 4 * j], q[18 + 4 * j], q[19 + 4 * j], n);
        for (int j = 0; j < 2; j++)                        /* elements 120 + 4 j .. + 3: digits 2 j, 2 j + 1 of qh[0, 1] */
            tq[30 + j] = (((trit(q[24], 2 * j) - 1u) & 255u) | (((trit(q[25], 2 * j) - 1u) & 255u) << 8) |
                          (((trit(q[24], 2 * j + 1) - 1u) & 255u) << 16) | (((trit(q[25], 2 * j + 1) - 1u) & 255u) << 24));
        for (int c = 0; c < nc; c++) {
            global const uint* x = (global const uint*)(xq + (long)c * K + 128 * b);
            int s = 0;
            for (int u = 0; u < 32; u++) s += dot4(tq[u], x[u]);
            a[c] += d * xs[(long)c * (K / 256) + b / 2] * (float)s;
        }
    }
    for (int c = 0; c < nc; c++) {
        const float v = sub_group_reduce_add(a[c]);
        if (i == 0) { global float* o = y + (long)c * ystride + r; *o = acc ? *o + v : v; }
    }
}

/* the GDN output in the grouped v-head order the Bonsai files' ssm_out expects (when NV > NK): position e = head grp,
   dim hd reads head grp / rep + NK * (grp % rep) of the engine's order (rep = NV / NK); rows of n = NV * HK values */
kernel void k_vperm(global const float* x, global float* y, int NV, int NK, int HK, int T) {
    const long i = get_global_id(0), n = (long)NV * HK;
    if (i >= n * T) return;
    const long t = i / n;
    const int e = i % n, rep = NV / NK, hd = e % HK, grp = e / HK;
    y[i] = x[t * n + hd + HK * (grp / rep + NK * (grp % rep))];
}
