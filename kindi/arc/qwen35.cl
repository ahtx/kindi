/* qwen35.cl - Kindi on Intel Arc: the layer kernels of Qwen3.8-27B (GGUF qwen35) besides the matrix products
   (kindi/arc/kq.cl): token rows, norms with the activation quantization, SwiGLU, Gated DeltaNet (conv, step, gated
   norm), gated attention (Q/K norms, rotary, K/V cache, split attention and its merge), greedy argmax.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.

   The math is the one of the fp32 reference (kindi/qwen4exp_ref.py, kindi/qwen35moe_ref.py, kindi/qwen35dense.py).
   T tokens (1 .. 8) go through a call at positions pos .. pos + T - 1; pos is read from the step's parameter block
   prm (int32: prm[0] = pos, prm[1 ..] = the token ids), so a recorded command list is replayed with new values. */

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
inline float silu(float x) { return x / (1.f + exp(-x)); }
inline float ksig(float x) { return 1.f / (1.f + exp(-x)); }

/* quantize the 16 values v of this lane into its 16 bytes of the block (one sub-group = one 256-value block) */
inline void quant_block(const float* v, global char* q, global float* xs, int b) {
    const int l = get_sub_group_local_id();
    float a = 0.f;
    for (int k = 0; k < 16; k++) a = fmax(a, fabs(v[k]));
    const float amax = sub_group_reduce_max(a);
    if (l == 0) xs[b] = f2h2f(amax / 127.f);
    const float id = amax != 0.f ? 127.f / amax : 0.f;
    char16 c;
    c.s0 = (char)rint(v[0] * id); c.s1 = (char)rint(v[1] * id); c.s2 = (char)rint(v[2] * id);
    c.s3 = (char)rint(v[3] * id); c.s4 = (char)rint(v[4] * id); c.s5 = (char)rint(v[5] * id);
    c.s6 = (char)rint(v[6] * id); c.s7 = (char)rint(v[7] * id); c.s8 = (char)rint(v[8] * id);
    c.s9 = (char)rint(v[9] * id); c.sa = (char)rint(v[10] * id); c.sb = (char)rint(v[11] * id);
    c.sc = (char)rint(v[12] * id); c.sd = (char)rint(v[13] * id); c.se = (char)rint(v[14] * id);
    c.sf = (char)rint(v[15] * id);
    vstore16(c, 0, q + 256 * (long)b + 16 * l);
}

/* ---------------------------------------------------------------- token rows (Q4_K table)
   h[t] = row prm[1 + t] of the table; one work-group of 16 * nb lanes per token, 8 lanes per block */
REQ kernel void k_embed_q4k(global const uchar* QS, global const uchar* HD, int K, global const int* prm,
                            global float* h) {
    const int t = get_group_id(0), nb = K >> 8, id = prm[1 + t];
    const int i = get_local_id(0), sb = i >> 3, lt = i & 7;
    if (sb >= nb) return;
    global const uchar* hd = HD + ((long)id * nb + sb) * 16;
    global const uchar* qs = QS + ((long)id * nb + sb) * 128 + 16 * lt;
    const float d = h2f(*(global const ushort*)hd), dm = h2f(*(global const ushort*)(hd + 2));
    const int j0 = 2 * (lt >> 1), u = j0 >> 2;
    global float* o = h + (long)t * K + 256 * sb + 32 * j0 + 16 * (lt & 1);
    for (int jj = 0; jj < 2; jj++) {
        const int j = j0 + jj, k = j & 3;
        const int x = hd[4 + k], y = hd[8 + k], z = hd[12 + k];
        const int sc = ((u ? z : x) & 15) | ((x >> (2 * u)) & 48);
        const int mn = ((u ? (z >> 4) : y) & 15) | ((y >> (2 * u)) & 48);
        for (int e = 0; e < 16; e++) {
            const int c = jj ? (qs[e] >> 4) : (qs[e] & 15);
            o[32 * jj + e] = d * (float)sc * (float)c - dm * (float)mn;
        }
    }
}

/* ---------------------------------------------------------------- rms norm + quantization
   x = h * rsqrt(mean(h^2) + eps) * w -> xq / xs (row stride qst values; and xf, when given); one work-group of
   H / 16 lanes per token */
REQ kernel void k_rmsq(global const float* h, global const float* w, float eps, int H, global char* xq,
                       global float* xs, global float* xf, int qst, global ushort* xb) {
    const int t = get_group_id(0), i = get_local_id(0);
    global const float* r = h + (long)t * H + 16 * i;
    float v[16], ss = 0.f;
    for (int k = 0; k < 16; k++) { v[k] = r[k]; ss += v[k] * v[k]; }
    ss = work_group_reduce_add(ss);
    const float s = rsqrt(ss / (float)H + eps);
    for (int k = 0; k < 16; k++) v[k] = v[k] * s * w[16 * i + k];
    if (xf) for (int k = 0; k < 16; k++) xf[(long)t * H + 16 * i + k] = v[k];
    if (xb) for (int k = 0; k < 16; k++) xb[(long)t * qst + 16 * i + k] = intel_convert_bfloat16_as_ushort(v[k]);
    if (xq) quant_block(v, xq + (long)t * qst, xs + (long)t * (qst >> 8), i >> 4);   /* (no int8 copy: xq NULL) */
}

/* prm[0] += n (the next call's position, inside a recorded list) */
kernel void k_bump(global int* prm, int n) { if (get_global_id(0) == 0) prm[0] += n; }

/* plain quantization of x [n] (n / 256 blocks) */
REQ kernel void k_quant(global const float* x, int nblk, global char* xq, global float* xs) {
    const int b = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (b >= nblk) return;
    global const float* r = x + 256 * (long)b + 16 * get_sub_group_local_id();
    float v[16];
    for (int k = 0; k < 16; k++) v[k] = r[k];
    quant_block(v, xq, xs, b);
}

/* ---------------------------------------------------------------- SwiGLU
   gu [T][2F] = gate | up rows of the fused product -> silu(gate) * up, quantized: [T][F] */
REQ kernel void k_swiglu_q(global const float* gu, int F, int T, global char* xq, global float* xs) {
    const int nbt = F >> 8;
    const int b = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (b >= T * nbt) return;
    const int t = b / nbt, c0 = 256 * (b % nbt) + 16 * get_sub_group_local_id();
    global const float* g = gu + (long)t * 2 * F + c0;
    float v[16];
    for (int k = 0; k < 16; k++) v[k] = silu(g[k]) * g[F + k];
    quant_block(v, xq, xs, b);
}

/* the same values as bf16 rows [T][F] for the prompt products: one work-item per 16 values */
kernel void k_swiglu_b(global const float* gu, int F, int T, global ushort* xb) {
    const long i = get_global_id(0), n = (long)T * F / 16;
    if (i >= n) return;
    const long t = i / (F / 16), c0 = 16 * (i % (F / 16));
    global const float* g = gu + t * 2 * F + c0;
    for (int k = 0; k < 16; k++) xb[t * F + c0 + k] = intel_convert_bfloat16_as_ushort(silu(g[k]) * g[F + k]);
}

/* ---------------------------------------------------------------- Gated DeltaNet
   the projections of a layer arrive in one row block per token: P [T][PS] = qkv (C) | z (NV*DV) | beta (NV) |
   alpha (NV) (the fused product), or qkv alone in P and the rest in P2 [T][PS2] (PS2 = 0: same block).
   k_gdn_conv: causal conv over the C channels with the 3 kept inputs, SiLU; cs [3][C] is the kept window (updated);
   csh [T][3][C], when given, gets the window after each token (the spec rollback). out: [T][C] */
REQ kernel void k_gdn_conv(global const float* P, int PS, int C, int T, global float* cs, global const float* cw,
                           global float* out, global float* csh) {
    const int c = get_global_id(0);
    if (c >= C) return;
    float w0 = cw[4 * c], w1 = cw[4 * c + 1], w2 = cw[4 * c + 2], w3 = cw[4 * c + 3];
    float a = cs[c], b = cs[C + c], d = cs[2 * C + c];
    for (int t = 0; t < T; t++) {
        const float x = P[(long)t * PS + c];
        out[(long)t * C + c] = silu(w0 * a + w1 * b + w2 * d + w3 * x);
        a = b; b = d; d = x;
        if (csh) { csh[(long)t * 3 * C + c] = a; csh[(long)t * 3 * C + C + c] = b; csh[(long)t * 3 * C + 2 * C + c] = d; }
    }
    cs[c] = a; cs[C + c] = b; cs[2 * C + c] = d;
}

/* one work-group of 4 * DV = 512 lanes per V head; lane (qr, j) keeps rows 32 qr .. 32 qr + 31 of column j of the
   head's state S [DK][DV]. Per token: S *= exp(g); mem = S^T k; S += k (beta (v - mem))^T; o = S^T q; then the gated
   norm o * rsqrt(mean(o^2) + eps) * nw * silu(z). Sh [T][NV][DK][DV], when given, gets S after each token. */
#define DK 128
#define DV 128
REQ __attribute__((reqd_work_group_size(512, 1, 1)))
kernel void k_gdn_step(global const float* X, int NK, int NV, int T, global const float* P, int PS, int zoff,
                       int boff, int aoff, global float* S, global const float* ssm_a, global const float* dtb,
                       global const float* nw, float eps, global float* O, global float* Sh) {
    const int hv = get_group_id(0), i = get_local_id(0), j = i & (DV - 1), qr = i >> 7;
    const int hk = hv % NK, C = 2 * NK * DK + NV * DV;
    local float qv[DK], kv[DK], part[4][DV], red[16];
    float s[32];
    global float* Sp = S + (long)hv * DK * DV;
    for (int r = 0; r < 32; r++) s[r] = Sp[(32 * qr + r) * DV + j];
    for (int t = 0; t < T; t++) {
        global const float* x = X + (long)t * C;
        /* q, k of QK head hk, L2-normalized (q also / sqrt(DK)) */
        if (i < 2 * DK) {
            const float v = i < DK ? x[hk * DK + i] : x[NK * DK + hk * DK + (i - DK)];
            float ss = sub_group_reduce_add(v * v);
            if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = ss;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (i < 2 * DK) {
            const int hf = i >= DK;
            float ss = 0.f;
            for (int k = 0; k < 8; k++) ss += red[8 * hf + k];
            const float v = i < DK ? x[hk * DK + i] : x[NK * DK + hk * DK + (i - DK)];
            const float n = v * rsqrt(ss + 1e-6f);
            if (hf) kv[i - DK] = n; else qv[i] = n / sqrt((float)DK);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        global const float* pt = P + (long)t * PS;
        const float beta = ksig(pt[boff + hv]);
        const float ax = pt[aoff + hv] + dtb[hv];
        const float g = ssm_a[hv] * (ax > 20.f ? ax : log1p(exp(ax)));
        const float eg = exp(g);
        const float vj = x[2 * NK * DK + hv * DV + j];
        float m = 0.f;
        for (int r = 0; r < 32; r++) { s[r] *= eg; m += s[r] * kv[32 * qr + r]; }
        part[qr][j] = m;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float mem = (part[0][j] + part[1][j]) + (part[2][j] + part[3][j]);
        const float delta = (vj - mem) * beta;
        barrier(CLK_LOCAL_MEM_FENCE);
        float o = 0.f;
        for (int r = 0; r < 32; r++) { s[r] += kv[32 * qr + r] * delta; o += s[r] * qv[32 * qr + r]; }
        part[qr][j] = o;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (qr == 0) {
            const float ov = (part[0][j] + part[1][j]) + (part[2][j] + part[3][j]);
            const float ss = sub_group_reduce_add(ov * ov);
            if (get_sub_group_local_id() == 0) red[get_sub_group_id()] = ss;
            part[0][j] = ov;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (qr == 0) {
            float ss = 0.f;
            for (int k = 0; k < 8; k++) ss += red[k];
            const float ov = part[0][j];
            const float z = pt[zoff + hv * DV + j];
            O[(long)t * NV * DV + hv * DV + j] = ov * rsqrt(ss / (float)DV + eps) * nw[j] * silu(z);
        }
        if (Sh) {
            global float* sh = Sh + ((long)t * NV + hv) * DK * DV;
            for (int r = 0; r < 32; r++) sh[(32 * qr + r) * DV + j] = s[r];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < 32; r++) Sp[(32 * qr + r) * DV + j] = s[r];
}

/* ---------------------------------------------------------------- gated attention
   Q [T][QS]: per Q head [q (HD) | gate (HD)] at qoff, K and V rows (NKV * HD) at koff / voff.
   k_attn_prep: one sub-group per (token, head) of Q and K: rms norm with qn / kn, rotary on the first RD dims (NeoX
   halves, cos / sin from the table cs [pos][RD / 2][2]); q -> Qr [T][NH][HD] (fp32), k -> Kc[pos + t] (fp16),
   v -> Vc[pos + t] (fp16). The caches are [ctx][NKV][HD]. */
#define HD 256
REQ kernel void k_attn_prep(global const float* Q, int QS, int koff, int voff, int NH, int NKV, int T,
                            global const float* qn, global const float* kn, float eps, int RD,
                            global const float* rope, global const int* prm, global float* Qr, global half* Kc,
                            global half* Vc) {
    const int u = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    const int per = NH + 2 * NKV;
    if (u >= T * per) return;
    const int t = u / per, hh = u % per, l = get_sub_group_local_id();
    const int pos = prm[0] + t;
    global const float* row = Q + (long)t * QS;
    float v[16];
    if (hh >= NH + NKV) {                                          /* V: copied to the cache */
        const int g = hh - NH - NKV;
        for (int k = 0; k < 16; k++) v[k] = row[voff + g * HD + 16 * l + k];
        for (int k = 0; k < 16; k++) vstore_half_rte(v[k], 0, Vc + ((long)pos * NKV + g) * HD + 16 * l + k);
        return;
    }
    const int isk = hh >= NH, g = isk ? hh - NH : hh;
    global const float* src = isk ? row + koff + g * HD : row + g * 2 * HD;
    global const float* nwt = isk ? kn : qn;
    float ss = 0.f;
    for (int k = 0; k < 16; k++) { v[k] = src[16 * l + k]; ss += v[k] * v[k]; }
    ss = sub_group_reduce_add(ss);
    const float sc = rsqrt(ss / (float)HD + eps);
    for (int k = 0; k < 16; k++) v[k] = v[k] * sc * nwt[16 * l + k];
    /* rotary: dims d < RD / 2 pair with d + RD / 2; lanes 0, 1 hold dims 0 .. 31, lanes 2, 3 dims 32 .. 63 */
    const int hr = RD / 2;
    float o[16];
    for (int k = 0; k < 16; k++) {
        const int d = 16 * l + k;
        const float other = sub_group_shuffle_xor(v[k], 2);     /* lane l ^ 2: dim d +- 32 (RD = 64) */
        o[k] = v[k];
        if (d < RD) {
            const int f = d < hr ? d : d - hr;
            const float c = rope[((long)pos * hr + f) * 2], s = rope[((long)pos * hr + f) * 2 + 1];
            o[k] = d < hr ? v[k] * c - other * s : v[k] * c + other * s;
        }
    }
    if (isk) {
        for (int k = 0; k < 16; k++) vstore_half_rte(o[k], 0, Kc + ((long)pos * NKV + g) * HD + 16 * l + k);
    } else {
        for (int k = 0; k < 16; k++) Qr[((long)t * NH + g) * HD + 16 * l + k] = o[k];
    }
}

/* split attention: work-group (chunk c of CH positions, KV head g); its REP = NH / NKV Q heads x T tokens.
   Writes per (c, t, head): m (max score), l (sum of exp), o [HD] (unnormalized) to Part. Positions > pos + t are
   masked; chunks past the last position exit. scale = 1 / sqrt(HD). */
#define CH 128
#ifndef MAXQ
#define MAXQ 30                                                    /* REP * T <= MAXQ */
#endif
REQ __attribute__((reqd_work_group_size(256, 1, 1)))
kernel void k_attn(global const float* Qr, global const half* Kc, global const half* Vc, int NH, int NKV, int T,
                   global const int* prm, float scale, global float* Part, int maxch) {
    const int c = get_group_id(0), g = get_group_id(1), i = get_local_id(0);
    const int pos = prm[0], last = pos + T - 1, p0 = c * CH;
    if (p0 > last) return;
    const int REP = NH / NKV, NQ = REP * T;
    local float qs[MAXQ][HD / 4 + 1][4];
    local float sc[MAXQ][CH + 1];
    local float mx[MAXQ], sm[MAXQ];
    for (int e = i; e < NQ * HD; e += 256) {
        const int q = e / HD, d = e % HD, t = q / REP, r = q % REP;
        qs[q][d >> 2][d & 3] = Qr[((long)t * NH + g * REP + r) * HD + d] * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    /* scores: lane pair (position, half of the queries) */
    {
        const int pl = i & (CH - 1), qh = i >> 7, p = p0 + pl;
        float acc[MAXQ / 2];
        const int q0 = qh * ((NQ + 1) / 2), q1 = min(NQ, q0 + (NQ + 1) / 2);
        for (int q = 0; q < MAXQ / 2; q++) acc[q] = 0.f;
        if (p <= last) {
            global const half* kr = Kc + ((long)p * NKV + g) * HD;
            for (int d4 = 0; d4 < HD / 4; d4++) {
                const float4 k = vload_half4(d4, kr);
                for (int q = q0; q < q1; q++)
                    acc[q - q0] += k.x * qs[q][d4][0] + k.y * qs[q][d4][1] + k.z * qs[q][d4][2] + k.w * qs[q][d4][3];
            }
        }
        for (int q = q0; q < q1; q++) {
            const int t = q / REP;
            sc[q][pl] = (p <= pos + t) ? acc[q - q0] : -INFINITY;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    /* per query: max and exp sum over the chunk (one sub-group per query) */
    for (int q = get_sub_group_id(); q < NQ; q += 16) {
        float m = -INFINITY;
        for (int k = get_sub_group_local_id(); k < CH; k += SGS) m = fmax(m, sc[q][k]);
        m = sub_group_reduce_max(m);
        float s = 0.f;
        for (int k = get_sub_group_local_id(); k < CH; k += SGS) {
            const float e = m == -INFINITY ? 0.f : exp(sc[q][k] - m);
            sc[q][k] = e; s += e;
        }
        s = sub_group_reduce_add(s);
        if (get_sub_group_local_id() == 0) { mx[q] = m; sm[q] = s; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    /* o[q][d] = sum_p e[q][p] V[p][d]: lane = d */
    const int pend = min(CH, last - p0 + 1);
    float o[MAXQ];
    for (int q = 0; q < NQ; q++) o[q] = 0.f;
    for (int pl = 0; pl < pend; pl++) {
        const float v = vload_half(0, Vc + ((long)(p0 + pl) * NKV + g) * HD + i);
        for (int q = 0; q < NQ; q++) o[q] += sc[q][pl] * v;
    }
    for (int q = 0; q < NQ; q++) {
        const int t = q / REP, r = q % REP;
        global float* pp = Part + (((long)c * T + t) * NH + g * REP + r) * (HD + 2);
        pp[2 + i] = o[q];
        if (i == 0) { pp[0] = mx[q]; pp[1] = sm[q]; }
    }
}

/* merge of the chunks: one work-group of HD lanes per (token, head); o = sum_c e^(m_c - M) o_c / sum_c e^(m_c - M) l_c,
   times sigmoid(gate), written to O [T][NH * HD] */
REQ kernel void k_attn_merge(global const float* Part, global const float* Q, int QS, int NH, int T,
                             global const int* prm, global float* O) {
    const int t = get_group_id(0) / NH, h = get_group_id(0) % NH, i = get_local_id(0);
    const int nc = (prm[0] + t) / CH + 1;
    float M = -INFINITY;
    for (int c = 0; c < nc; c++) M = fmax(M, Part[(((long)c * T + t) * NH + h) * (HD + 2)]);
    float L = 0.f, o = 0.f;
    for (int c = 0; c < nc; c++) {
        global const float* pp = Part + (((long)c * T + t) * NH + h) * (HD + 2);
        const float e = pp[0] == -INFINITY ? 0.f : exp(pp[0] - M);
        L += e * pp[1];
        o += e * pp[2 + i];
    }
    const float gate = Q[(long)t * QS + h * 2 * HD + HD + i];
    O[(long)t * NH * HD + h * HD + i] = o / L * ksig(gate);
}

/* prompt attention: work-group (tile of QT tokens, Q head h), keys in chunks of KC with an online softmax; sub-group
   q keeps the running max / sum of token q, lane d the output dim d of all QT tokens. Writes o * sigmoid(gate). */
#define QT 16
#define KC 32
REQ __attribute__((reqd_work_group_size(256, 1, 1)))
kernel void k_attn_pf(global const float* Qr, global const half* Kc, global const half* Vc, global const float* Q,
                      int QS, int NH, int NKV, int T, global const int* prm, float scale, global float* O) {
    const int tq0 = get_group_id(0) * QT, h = get_group_id(1), i = get_local_id(0);
    const int g = h / (NH / NKV), pos0 = prm[0];
    const int sg = get_sub_group_id(), ln = get_sub_group_local_id();
    const int nq = min(QT, T - tq0);
    local float qs[QT][HD];
    local half ks[KC][HD + 2];
    local float pr[QT][KC + 1];
    local float alpha[QT];
    for (int e = i; e < QT * HD; e += 256) {
        const int q = e / HD, d = e % HD;
        qs[q][d] = q < nq ? Qr[((long)(tq0 + q) * NH + h) * HD + d] * scale : 0.f;
    }
    float m = -INFINITY, lsum = 0.f;                       /* of token sg (lane-uniform) */
    float o[QT];
    for (int q = 0; q < QT; q++) o[q] = 0.f;
    const int kend = pos0 + tq0 + nq;                          /* keys 0 .. kend - 1 */
    for (int k0 = 0; k0 < kend; k0 += KC) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int e = i; e < KC * HD; e += 256) {
            const int kk = e / HD, d = e % HD;
            ks[kk][d] = k0 + kk < kend ? Kc[((long)(k0 + kk) * NKV + g) * HD + d] : (half)0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        /* scores: sub-group sg = token sg, lane ln = keys ln and ln + 16 */
        {
            const int qp = pos0 + tq0 + sg;
            float s0 = 0.f, s1 = 0.f;
            for (int d = 0; d < HD; d++) {
                const float qv = qs[sg][d];
                s0 += qv * (float)ks[ln][d];
                s1 += qv * (float)ks[ln + 16][d];
            }
            if (sg >= nq || k0 + ln > qp) s0 = -INFINITY;
            if (sg >= nq || k0 + ln + 16 > qp) s1 = -INFINITY;
            const float mn = fmax(m, sub_group_reduce_max(fmax(s0, s1)));
            const float a = mn == -INFINITY ? 1.f : exp(m - mn);
            const float e0 = mn == -INFINITY ? 0.f : exp(s0 - mn), e1 = mn == -INFINITY ? 0.f : exp(s1 - mn);
            lsum = lsum * a + sub_group_reduce_add(e0 + e1);
            m = mn;
            pr[sg][ln] = e0;
            pr[sg][ln + 16] = e1;
            if (ln == 0) alpha[sg] = a;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int kn = min(KC, kend - k0);
        for (int q = 0; q < QT; q++) o[q] *= alpha[q];
        for (int kk = 0; kk < kn; kk++) {
            const float v = vload_half(0, Vc + ((long)(k0 + kk) * NKV + g) * HD + i);
            for (int q = 0; q < QT; q++) o[q] += pr[q][kk] * v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ln == 0) pr[sg][0] = lsum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int q = 0; q < nq; q++) {
        const int t = tq0 + q;
        const float gate = Q[(long)t * QS + h * 2 * HD + HD + i];
        O[(long)t * NH * HD + h * HD + i] = o[q] / pr[q][0] * ksig(gate);
    }
}

/* ---------------------------------------------------------------- greedy pick
   per token: the argmax of logits [T][V] (lowest index on ties) -> out[t]; one work-group of 1024 per token */
REQ __attribute__((reqd_work_group_size(1024, 1, 1)))
kernel void k_argmax(global const float* lg, int V, global int* out) {
    const int t = get_group_id(0), i = get_local_id(0);
    global const float* r = lg + (long)t * V;
    float b = -INFINITY;
    int bi = 0x7fffffff;
    for (int k = i; k < V; k += 1024) { const float v = r[k]; if (v > b) { b = v; bi = k; } }
    local float bv[1024];
    local int bx[1024];
    bv[i] = b; bx[i] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 512; s > 0; s >>= 1) {
        if (i < s) {
            const float v2 = bv[i + s]; const int x2 = bx[i + s];
            if (v2 > bv[i] || (v2 == bv[i] && x2 < bx[i])) { bv[i] = v2; bx[i] = x2; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i == 0) out[t] = bx[0];
}
