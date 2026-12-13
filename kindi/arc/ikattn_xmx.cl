/* Inkling prompt score tiles on Intel Xe2. The window, relative bias,
   online softmax and V accumulation follow the existing Arc attention.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. */
#include "ikattn.cl"

REQ kernel void ik_attn_pf_xmx(global const ushort* Qhi, global const ushort* Qlo, global const float* R, global const float* sinks,
                           global const float* relb, global const ushort* Kc, global const ushort* Vc, int cap, int swa,
                           global const int* prm, int T, int SPL, int nsp, global float* Part) {
    const int qb = get_group_id(0) / NH, h = get_group_id(0) % NH, sp = get_group_id(1), kv = h / (NH / NKV);
    const int l = get_sub_group_local_id(), t0 = qb * QB, nq = min(QB, T - t0), p0q = prm[0] + t0;
    const int ks0 = swa ? max(0, p0q - SWA + 1) : 0, pqmax = p0q + nq - 1;
    const int a = ks0 + sp * SPL, b = min(pqmax, a + SPL - 1);
    const float isd = 1.f / sqrt((float)HD);
    float m[QB], sum[QB], sink[QB];
#if IK_XMX_VALUES
    float8 acc[HD / SGS];
    for (int i = 0; i < HD / SGS; ++i) acc[i] = (float8)0.f;
#else
    float acc[QB][8];
#endif
    for (int j = 0; j < QB; j++) {
        m[j] = -INFINITY; sum[j] = 0.f;
#if !IK_XMX_VALUES
        for (int k = 0; k < 8; k++) acc[j][k] = 0.f;
#endif
        sink[j] = j < nq ? sinks[(t0 + j) * NH + h] : 0.f;
    }
    for (int p0 = a; p0 <= b; p0 += SGS) {
        const int pk = p0 + l, ok = pk <= b;
        const int slot = swa ? pk % cap : pk;
        float8 dot = (float8)0.f;
        for (int k = 0; k < HD; k += 16) {
            int8 kb = (int8)0;
            if (ok) {
                global const ushort* row = Kc + ((long)slot * NKV + kv) * HD + k;
                kb = as_int8(vload16(0, row));
            }
            const int pitch = 2 * NH * HD;
            const int2 at = (int2)(h * HD + k, t0);
            short8 hi, lo;
            intel_sub_group_2d_block_read_16b_8r16x1c((global void*)Qhi, pitch, T, pitch, at, (private ushort*)&hi);
            intel_sub_group_2d_block_read_16b_8r16x1c((global void*)Qlo, pitch, T, pitch, at, (private ushort*)&lo);
            dot = intel_sub_group_f16_f16_matrix_mad_k16(hi, kb, dot);
            dot = intel_sub_group_f16_f16_matrix_mad_k16(lo, kb, dot);
        }
        float s[QB];
        for (int j = 0; j < QB; j++) {
            s[j] = -INFINITY;
            const int pq = p0q + j;
            const int ksq = swa ? max(0, pq - SWA + 1) : 0;
            if (j < nq && ok && pk <= pq && pk >= ksq) {
                const int dist = min(pq - pk, RELEXT);
                float rb = 0.f;
                if (dist < RELEXT) {
                    global const float* r = R + ((long)(t0 + j) * NH + h) * NREL;
                    for (int k = 0; k < NREL; k++) rb += relb[dist * NREL + k] * r[k];
                }
                s[j] = dot[j] * isd + rb - sink[j];
            }
        }
#if IK_XMX_VALUES
        float8 fade;
        short8 wh, wl;
#else
        float w[QB];
#endif
        for (int j = 0; j < QB; j++) {
            const float mx = sub_group_reduce_max(s[j]);
            const float mn = fmax(m[j], mx);
            const float f = mn == -INFINITY ? 1.f : exp(m[j] - mn);
            const float probability = s[j] == -INFINITY ? 0.f : exp(s[j] - mn);
            sum[j] = sum[j] * f + sub_group_reduce_add(probability);
#if IK_XMX_VALUES
            const ushort packed = as_ushort(convert_half_rte(probability));
            // Decode the positive half's bits explicitly to keep the rounding in the residual.
            const float rounded = (packed & 0x7c00) ? as_float(((uint)packed << 13) + 0x38000000u)
                                                    : (float)packed * 0x1p-24f;
            fade[j] = f;
            wh[j] = as_short(packed);
            // Scale the residual before converting so FP16 subnormal handling keeps its useful bits.
            wl[j] = as_short(convert_half_rte((probability - rounded) * 1024.f));
#else
            w[j] = probability;
            for (int k = 0; k < 8; k++) acc[j][k] *= f;
#endif
            m[j] = mn;
        }
#if IK_XMX_VALUES
        ushort8 values[SGS];
        for (int i = 0; i < SGS; ++i) {
            const int pos = min(p0 + i, b);
            const int value_slot = swa ? pos % cap : pos;
            values[i] = intel_sub_group_block_read_us8(Vc + ((long)value_slot * NKV + kv) * HD);
        }
        for (int k = 0; k < HD / SGS; ++k) {
            int8 vb;
            for (int i = 0; i < SGS / 2; ++i)
                vb[i] = (int)((uint)values[2 * i][k] | ((uint)values[2 * i + 1][k] << 16));
            const float8 updated = intel_sub_group_f16_f16_matrix_mad_k16(wh, vb, acc[k] * fade);
            const float8 residual = intel_sub_group_f16_f16_matrix_mad_k16(wl, vb, (float8)0.f);
            acc[k] = fma(residual, (float8)(1.f / 1024.f), updated);
        }
#else
        for (int i = 0; i < SGS; i++) {
            const int pk2 = p0 + i;
            if (pk2 > b) break;
            const int slot2 = swa ? pk2 % cap : pk2;
            const float8 vv = ik_value(Vc + ((long)slot2 * NKV + kv) * HD, l);
            for (int j = 0; j < QB; j++) {
                const float wj = sub_group_broadcast(w[j], i);
                acc[j][0] += wj * vv.s0; acc[j][1] += wj * vv.s1; acc[j][2] += wj * vv.s2; acc[j][3] += wj * vv.s3;
                acc[j][4] += wj * vv.s4; acc[j][5] += wj * vv.s5; acc[j][6] += wj * vv.s6; acc[j][7] += wj * vv.s7;
            }
        }
#endif
    }
    for (int j = 0; j < nq; j++) {
        global float* out = Part + (((long)(t0 + j) * NH + h) * nsp + sp) * (HD + 2);
#if IK_XMX_VALUES
#if IK_BLOCK_VALUES
        for (int k = 0; k < HD / SGS; ++k) out[8 * l + k] = acc[k][j];
#else
        for (int k = 0; k < HD / SGS; ++k) out[SGS * k + l] = acc[k][j];
#endif
#else
        for (int k = 0; k < 8; k++) out[8 * l + k] = acc[j][k];
#endif
        if (l == 0) { out[HD] = m[j]; out[HD + 1] = sum[j]; }
    }
}
