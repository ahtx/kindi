/* gdn.cl - Kindi on Intel Arc: the Gated DeltaNet recurrence of Qwen3.8-27B, without barriers in the token loop.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.

   k_gdn_prep (parallel over tokens and heads): q, k of every QK head L2-normalized (q also / sqrt(DK)),
     beta = sigmoid(b), e^g with g = ssm_a * softplus(alpha + dt_bias);
   k_gdn_scan (one work-group of DV lanes per V head, built with the large register file): lane j keeps column j of
     the head's state S [DK][DV] in registers; per token S *= e^g; mem_j = sum_k S[k][j] k[k];
     S[k][j] += k[k] (v_j - mem_j) beta; o_j = sum_k S[k][j] q[k] - every sum is the lane's own, so the token loop
     has no barrier. V head h reads QK head h % NK (the GGUF tile order). Sh [T][NV][DK][DV], when given, gets S after
     each token (the spec rollback);
   k_gdn_norm (parallel): o * rsqrt(mean(o^2) + eps) * w * silu(z). */

#define SGS 16
#define REQ __attribute__((intel_reqd_sub_group_size(SGS)))
#define DK 128
#define DV 128

inline float silu(float x) { return x / (1.f + exp(-x)); }

inline float gdn_conv_value(global const float* P, int PS, int C, int t, int c,
                            global const float* cs, global const float* cw) {
    float x[4];
    for (int j = 0; j < 4; j++) {
        const int tt = t - 3 + j;
        x[j] = tt >= 0 ? P[(long)tt * PS + c] : cs[(long)(3 + tt) * C + c];
    }
    return silu(cw[4 * c] * x[0] + cw[4 * c + 1] * x[1] + cw[4 * c + 2] * x[2] + cw[4 * c + 3] * x[3]);
}

inline void gdn_prepare_qk(float v[8], int isk, global float* o) {
    float ss = 0.f;
    for (int k = 0; k < 8; k++) ss += v[k] * v[k];
    ss = sub_group_reduce_add(ss);
    const float r = rsqrt(ss + 1e-6f) * (isk ? 1.f : 1.f / sqrt((float)DK));
    for (int k = 0; k < 8; k++) o[k] = v[k] * r;
}

inline void gdn_prepare_gates(global const float* p, int boff, int aoff, global const float* ssm_a,
                              global const float* dtb, int NV, int t, int l, global float* Bt, global float* Eg) {
    for (int h = l; h < NV; h += SGS) {
        Bt[t * NV + h] = 1.f / (1.f + exp(-p[boff + h]));
        const float ax = p[aoff + h] + dtb[h];
        Eg[t * NV + h] = exp(ssm_a[h] * (ax > 20.f ? ax : log1p(exp(ax))));
    }
}

/* one sub-group per (token, QK head, q or k): 8 values per lane; X [T][C] the conv output (q | k | v) */
REQ kernel void k_gdn_prep(global const float* X, int C, global const float* P, int PS, int boff, int aoff,
                           global const float* ssm_a, global const float* dtb, int NK, int NV, int T,
                           global float* Qn, global float* Kn, global float* Bt, global float* Eg) {
    const int u = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    const int l = get_sub_group_local_id();
    if (u < T * 2 * NK) {
        const int t = u / (2 * NK), w = u % (2 * NK), isk = w >= NK, hk = w % NK;
        global const float* x = X + (long)t * C + (isk ? NK * DK : 0) + hk * DK + 8 * l;
        float v[8];
        for (int k = 0; k < 8; k++) v[k] = x[k];
        global float* o = (isk ? Kn : Qn) + ((long)t * NK + hk) * DK + 8 * l;
        gdn_prepare_qk(v, isk, o);
    } else if (u < T * 2 * NK + T) {
        const int t = u - T * 2 * NK;
        gdn_prepare_gates(P + (long)t * PS, boff, aoff, ssm_a, dtb, NV, t, l, Bt, Eg);
    }
}

/* Prompt-only path: normalize the convolved Q/K in registers. The scan reads X only for V. */
REQ kernel void k_gdn_conv_prep(global const float* P, int PS, int C, int T, global const float* cs,
                                 global const float* cw, int boff, int aoff, global const float* ssm_a,
                                 global const float* dtb, int NK, int NV, global float* X, global float* Qn,
                                 global float* Kn, global float* Bt, global float* Eg) {
    const int u = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    const int l = get_sub_group_local_id();
    if (u < T * 2 * NK) {
        const int t = u / (2 * NK), w = u % (2 * NK), isk = w >= NK, hk = w % NK;
        const int c = w * DK + 8 * l;
        float v[8];
        for (int k = 0; k < 8; k++) v[k] = gdn_conv_value(P, PS, C, t, c + k, cs, cw);
        global float* o = (isk ? Kn : Qn) + ((long)t * NK + hk) * DK + 8 * l;
        gdn_prepare_qk(v, isk, o);
    } else if (u < T * (2 * NK + NV)) {
        const int v = u - T * 2 * NK, t = v / NV, hv = v % NV;
        const int c = 2 * NK * DK + hv * DV + l;
        for (int k = 0; k < DV; k += SGS)
            X[(long)t * C + c + k] = gdn_conv_value(P, PS, C, t, c + k, cs, cw);
    } else if (u < T * (2 * NK + NV + 1)) {
        const int t = u - T * (2 * NK + NV);
        gdn_prepare_gates(P + (long)t * PS, boff, aoff, ssm_a, dtb, NV, t, l, Bt, Eg);
    }
}

REQ __attribute__((reqd_work_group_size(DV, 1, 1)))
kernel void k_gdn_scan(global const float* X, int C, global const float* Qn, global const float* Kn,
                       global const float* Bt, global const float* Eg, int NK, int NV, int T, global float* S,
                       global float* O, global float* Sh) {
    const int hv = get_group_id(0), j = get_local_id(0), hk = hv % NK;
    global float* Sp = S + (long)hv * DK * DV + j;
    float s[DK];
    for (int k = 0; k < DK; k++) s[k] = Sp[k * DV];
    for (int t = 0; t < T; t++) {
        const float eg = Eg[t * NV + hv], beta = Bt[t * NV + hv];
        const float vj = X[(long)t * C + 2 * NK * DK + hv * DV + j];
        global const float4* kv = (global const float4*)(Kn + ((long)t * NK + hk) * DK);
        global const float4* qv = (global const float4*)(Qn + ((long)t * NK + hk) * DK);
        float m = 0.f;
        for (int k4 = 0; k4 < DK / 4; k4++) {
            const float4 kk = kv[k4];
            s[4 * k4] *= eg; s[4 * k4 + 1] *= eg; s[4 * k4 + 2] *= eg; s[4 * k4 + 3] *= eg;
            m += s[4 * k4] * kk.x + s[4 * k4 + 1] * kk.y + s[4 * k4 + 2] * kk.z + s[4 * k4 + 3] * kk.w;
        }
        const float delta = (vj - m) * beta;
        float o = 0.f;
        for (int k4 = 0; k4 < DK / 4; k4++) {
            const float4 kk = kv[k4], qq = qv[k4];
            s[4 * k4] += kk.x * delta; s[4 * k4 + 1] += kk.y * delta;
            s[4 * k4 + 2] += kk.z * delta; s[4 * k4 + 3] += kk.w * delta;
            o += s[4 * k4] * qq.x + s[4 * k4 + 1] * qq.y + s[4 * k4 + 2] * qq.z + s[4 * k4 + 3] * qq.w;
        }
        O[((long)t * NV + hv) * DV + j] = o;
        if (Sh) {
            global float* sh = Sh + ((long)t * NV + hv) * DK * DV + j;
            for (int k = 0; k < DK; k++) sh[k * DV] = s[k];
        }
    }
    for (int k = 0; k < DK; k++) Sp[k * DV] = s[k];
}

/* one sub-group per (token, V head): 8 values per lane */
REQ kernel void k_gdn_norm(global const float* Oraw, global const float* P, int PS, int zoff, global const float* nw,
                           float eps, int NV, int T, global float* Out) {
    const int u = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (u >= T * NV) return;
    const int t = u / NV, hv = u % NV, l = get_sub_group_local_id();
    global const float* o = Oraw + (long)u * DV + 8 * l;
    float v[8], ss = 0.f;
    for (int k = 0; k < 8; k++) { v[k] = o[k]; ss += v[k] * v[k]; }
    ss = sub_group_reduce_add(ss);
    const float r = rsqrt(ss / (float)DV + eps);
    global const float* z = P + (long)t * PS + zoff + hv * DV + 8 * l;
    global float* out = Out + (long)t * NV * DV + hv * DV + 8 * l;
    for (int k = 0; k < 8; k++) out[k] = v[k] * r * nw[8 * l + k] * silu(z[k]);
}

/* prompt chunks (T > TMAX, no state history): the causal conv of k_gdn_conv with one work-item per (channel, token)
   instead of a loop over the tokens; inputs before the chunk come from the conv state cs (oldest first). Then
   k_conv_state stores the chunk's last 3 inputs as the new state (a separate launch: the conv reads the old state). */
kernel void k_conv_pf(global const float* P, int PS, int C, int T, global const float* cs, global const float* cw,
                      global float* out) {
    const int c = get_global_id(0), t = get_global_id(1);
    if (c >= C) return;
    out[(long)t * C + c] = gdn_conv_value(P, PS, C, t, c, cs, cw);
}

kernel void k_conv_state(global const float* P, int PS, int C, int T, global float* cs) {
    const int c = get_global_id(0);
    if (c >= C) return;
    for (int j = 0; j < 3; j++) cs[(long)j * C + c] = P[(long)(T - 3 + j) * PS + c];
}
