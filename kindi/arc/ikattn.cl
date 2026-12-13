/* ikattn.cl - Kindi on Intel Arc: the attention of Inkling 2 Mini (kindi/inkling2_cpu.c run_layer / attn_worker).
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.

   24 Q heads, 8 KV heads of 128; per head and query a relative-position term rel_bias[min(dist, 1024)] . R_h, every
   score minus the head's sink, and an implicit extra logit 0; sliding window 1,024 on 5 of 6 layers (their K / V in
   a ring of cap slots), full attention (cache = the context) on the others. K / V are fp16 in the cache.

   ik_prep (one work-group of 128 lanes per token, sub-groups of 16: an R head per sub-group): Q heads * q_clip, clipped to norm 22.63; K heads clipped; V heads
   rms-normed; R heads (16) * rel_clip, clipped to 8; on full layers Q and R times 1 + 0.1 log(max(1, (p + 1) / 8192));
   K / V written to the cache slot of position p.
   ik_attn (split over key blocks of SPL positions) + ik_attn_merge: online softmax per split, then the merge with
   the sink logit 0. */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define SGS 16
#define REQ __attribute__((intel_reqd_sub_group_size(SGS)))
#define NH 24
#define NKV 8
#define HD 128
#define NREL 16
#define RELEXT 1024
#define SWA 1024
#define QKCLIP 22.627416610717773f
#define RELCLIP 8.0f

inline float h2f(ushort h) { return vload_half(0, (const half*)&h); }

inline float8 ik_value(global const ushort* value, int lane) {
#if IK_BLOCK_VALUES
    return convert_float8(as_half8(intel_sub_group_block_read_us8(value)));
#else
    return vload_half8(0, (global const half*)(value + 8 * lane));
#endif
}

#if IK_BLOCK_KEYS
inline float16 ik_read_key_tile(global const ushort* cache, int cap, int kv, int slot, int dim) {
    const int pitch = 2 * NKV * HD;
    uint8 words;
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void*)cache, pitch, cap, pitch,
        (int2)((kv * HD + dim) / 2, slot), (private uint*)&words);
    return convert_float16(as_half16(words));
}
#endif

REQ kernel void ik_prep(global float* Q, global const float* Kx, int kst, global const float* Vx, int vst,
                        global float* R, global const float* qclip, global const float* rclip, int full,
                        global const int* prm, int cap, global ushort* Kc, global ushort* Vc) {
    /* one work-group of HD lanes per (token, item): items 0 .. NH - 1 a Q head, NH .. NH + NKV - 1 a K and V head,
       NH + NKV the R heads (16 lanes each) */
    const int t = get_group_id(0), it = get_group_id(1), i = get_local_id(0), p = prm[0] + t;
    float tau = 1.f;
    if (full) {
        const float ratio = (float)(p + 1) / 8192.f;
        tau = 1.f + 0.1f * log(ratio > 1.f ? ratio : 1.f);
    }
    if (it < NH) {
        const int h = it;
        global float* q = Q + ((long)t * NH + h) * HD;
        const float v = q[i] * qclip[h * HD + i];
        const float n = sqrt(work_group_reduce_add(v * v)) + 1e-6f;
        const float f = QKCLIP / n;
        q[i] = (f < 1.f ? v * f : v) * tau;
    } else if (it < NH + NKV) {
        const int h = it - NH, slot = full ? p : p % cap;
        const float k = Kx[(long)t * kst + h * HD + i];
        const float nk = sqrt(work_group_reduce_add(k * k)) + 1e-6f;
        const float fk = QKCLIP / nk;
        vstore_half_rte(fk < 1.f ? k * fk : k, 0, (global half*)(Kc + ((long)slot * NKV + h) * HD + i));
        const float v = Vx[(long)t * vst + h * HD + i];
        const float r = 1.f / sqrt(work_group_reduce_add(v * v) / (float)HD + 1e-6f);
#if IK_BLOCK_VALUES
        // Store each lane's eight values in the planes used by the subgroup block read.
        const int vi = (i % 8) * SGS + i / 8;
#else
        const int vi = i;
#endif
        vstore_half_rte(v * r, 0, (global half*)(Vc + ((long)slot * NKV + h) * HD + vi));
    } else {
        const int sg = i / SGS, l = i % SGS;
        for (int h0 = 0; h0 < NH; h0 += HD / SGS) {
            const int h = h0 + sg;
            global float* r = R + ((long)t * NH + (h < NH ? h : 0)) * NREL;
            const float v = h < NH ? r[l] * rclip[h * NREL + l] : 0.f;
            const float n = sqrt(sub_group_reduce_add(v * v)) + 1e-6f;
            const float f = RELCLIP / n;
            if (h < NH) r[l] = (f < 1.f ? v * f : v) * tau;
        }
    }
}

/* one sub-group per (query token t, head h, split sp): the keys of positions ks + sp * SPL .. + SPL - 1 (ks: the
   query's first key) up to the query's own; 16 keys at a time (lane = key for the scores, lane = 8 dims for the
   values). Part [T * NH][nsp][HD + 2] = (acc[HD], m, sum); positions from prm[0] */
REQ kernel void ik_attn(global const float* Q, global const float* R, global const float* sinks,
                        global const float* relb, global const ushort* Kc, global const ushort* Vc, int cap, int swa,
                        global const int* prm, int SPL, int nsp, global float* Part) {
    const int th = get_group_id(0), t = th / NH, h = th % NH, sp = get_group_id(1), kv = h / (NH / NKV);
    const int l = get_sub_group_local_id(), pq = prm[0] + t;
    const int ks = swa ? max(0, pq - SWA + 1) : 0;
    const int a = ks + sp * SPL, b = min(pq, a + SPL - 1);
    global float* out = Part + ((long)th * nsp + sp) * (HD + 2);
    if (a > b) {
        if (l == 0) { out[HD] = -INFINITY; out[HD + 1] = 0.f; }
        return;
    }
    global const float* q = Q + (long)th * HD;
    global const float* r = R + (long)th * NREL;
    const float sink = sinks[th], isd = 1.f / sqrt((float)HD);
    float acc[8];
    for (int k = 0; k < 8; k++) acc[k] = 0.f;
    float m = -INFINITY, sum = 0.f;
    for (int p0 = a; p0 <= b; p0 += SGS) {
        const int pk = p0 + l, ok = pk <= b;
        float s = -INFINITY;
        float8 d8 = (float8)0.f;
#if IK_BLOCK_KEYS
        const int first_slot = swa ? p0 % cap : p0;
        if (p0 + SGS - 1 <= b && first_slot + SGS <= cap) {
            for (int k = 0; k < HD; k += 16) {
                const float16 kv16 = ik_read_key_tile(Kc, cap, kv, first_slot, k);
                d8 += vload8(k / 8, q) * kv16.lo;
                d8 += vload8(k / 8 + 1, q) * kv16.hi;
            }
        } else
#endif
        if (ok) {
            const int slot = swa ? pk % cap : pk;
            global const ushort* kr = Kc + ((long)slot * NKV + kv) * HD;
            for (int k = 0; k < HD / 8; k++) d8 += vload8(k, q) * vload_half8(k, (global const half*)kr);
        }
        if (ok) {
            const float d = ((d8.s0 + d8.s1) + (d8.s2 + d8.s3)) + ((d8.s4 + d8.s5) + (d8.s6 + d8.s7));
            const int dist = min(pq - pk, RELEXT);
            float rb = 0.f;
            if (dist < RELEXT)
                for (int k = 0; k < NREL; k++) rb += relb[dist * NREL + k] * r[k];
            s = d * isd + rb - sink;
        }
        const float mx = sub_group_reduce_max(s);
        const float mn = fmax(m, mx);
        const float f = exp(m - mn);
        const float w = ok ? exp(s - mn) : 0.f;
        sum = sum * f + sub_group_reduce_add(w);
        for (int k = 0; k < 8; k++) acc[k] *= f;
        for (int j = 0; j < SGS; j++) {
            const float wj = sub_group_broadcast(w, j);
            const int pk2 = p0 + j;
            if (pk2 > b) break;
            const int slot = swa ? pk2 % cap : pk2;
            const float8 vv = ik_value(Vc + ((long)slot * NKV + kv) * HD, l);
            acc[0] += wj * vv.s0; acc[1] += wj * vv.s1; acc[2] += wj * vv.s2; acc[3] += wj * vv.s3;
            acc[4] += wj * vv.s4; acc[5] += wj * vv.s5; acc[6] += wj * vv.s6; acc[7] += wj * vv.s7;
        }
        m = mn;
    }
    for (int k = 0; k < 8; k++) out[8 * l + k] = acc[k];
    if (l == 0) { out[HD] = m; out[HD + 1] = sum; }
}

/* prompt chunks: one sub-group per (8 consecutive query tokens, head h, split sp), so every K / V row is read once for
   the 8 queries. The split covers positions a .. b of the union of the queries' ranges (a = the first query's first
   key + sp * SPL); each query masks the keys it does not reach (before its window start, after itself). The partials
   are the ones of ik_attn (per query and split; m = -inf: no key) for ik_attn_merge */
#define QB 8
REQ kernel void ik_attn_pf(global const float* Q, global const float* R, global const float* sinks,
                           global const float* relb, global const ushort* Kc, global const ushort* Vc, int cap, int swa,
                           global const int* prm, int T, int SPL, int nsp, global float* Part) {
    const int qb = get_group_id(0) / NH, h = get_group_id(0) % NH, sp = get_group_id(1), kv = h / (NH / NKV);
    const int l = get_sub_group_local_id(), t0 = qb * QB, nq = min(QB, T - t0), p0q = prm[0] + t0;
    const int ks0 = swa ? max(0, p0q - SWA + 1) : 0, pqmax = p0q + nq - 1;
    const int a = ks0 + sp * SPL, b = min(pqmax, a + SPL - 1);
    const float isd = 1.f / sqrt((float)HD);
    float acc[QB][8], m[QB], sum[QB], sink[QB];
#if IK_PF_REL_VECTOR
    float16 relative[QB];
#endif
    for (int j = 0; j < QB; j++) {
        m[j] = -INFINITY; sum[j] = 0.f;
        for (int k = 0; k < 8; k++) acc[j][k] = 0.f;
        sink[j] = j < nq ? sinks[(t0 + j) * NH + h] : 0.f;
#if IK_PF_REL_VECTOR
        if (j < nq) relative[j] = vload16(0, R + ((long)(t0 + j) * NH + h) * NREL);
#endif
    }
    for (int p0 = a; p0 <= b; p0 += SGS) {
        const int pk = p0 + l, ok = pk <= b;
        const int slot = swa ? pk % cap : pk;
        float8 d8[QB];
        for (int j = 0; j < QB; j++) d8[j] = (float8)0.f;
#if IK_BLOCK_KEYS
        const int first_slot = swa ? p0 % cap : p0;
        if (p0 + SGS - 1 <= b && first_slot + SGS <= cap) {
            for (int k = 0; k < HD; k += 16) {
                const float16 kv16 = ik_read_key_tile(Kc, cap, kv, first_slot, k);
                for (int j = 0; j < QB; j++) {
                    if (j < nq) {
                        global const float* q = Q + ((long)(t0 + j) * NH + h) * HD + k;
                        d8[j] += vload8(0, q) * kv16.lo;
                        d8[j] += vload8(1, q) * kv16.hi;
                    }
                }
            }
        } else
#endif
        if (ok)
            for (int k = 0; k < HD / 8; k++) {                 /* each K piece read once, used by the 8 queries */
                const float8 kk = vload_half8(k, (global const half*)(Kc + ((long)slot * NKV + kv) * HD));
                for (int j = 0; j < QB; j++)
                    if (j < nq) d8[j] += vload8(k, Q + ((long)(t0 + j) * NH + h) * HD) * kk;
            }
        float s[QB];
        for (int j = 0; j < QB; j++) {
            s[j] = -INFINITY;
            const int pq = p0q + j;
            const int ksq = swa ? max(0, pq - SWA + 1) : 0;
            if (j < nq && ok && pk <= pq && pk >= ksq) {
                const float d = ((d8[j].s0 + d8[j].s1) + (d8[j].s2 + d8[j].s3)) +
                                ((d8[j].s4 + d8[j].s5) + (d8[j].s6 + d8[j].s7));
                const int dist = min(pq - pk, RELEXT);
                float rb = 0.f;
                if (dist < RELEXT) {
#if IK_PF_REL_VECTOR
                    const float16 bias = vload16(0, relb + dist * NREL);
                    for (int k = 0; k < NREL; k++) rb += bias[k] * relative[j][k];
#else
                    global const float* r = R + ((long)(t0 + j) * NH + h) * NREL;
                    for (int k = 0; k < NREL; k++) rb += relb[dist * NREL + k] * r[k];
#endif
                }
                s[j] = d * isd + rb - sink[j];
            }
        }
        float w[QB];
        for (int j = 0; j < QB; j++) {
            const float mx = sub_group_reduce_max(s[j]);
            const float mn = fmax(m[j], mx);
            const float f = mn == -INFINITY ? 1.f : exp(m[j] - mn);
            w[j] = s[j] == -INFINITY ? 0.f : exp(s[j] - mn);
            sum[j] = sum[j] * f + sub_group_reduce_add(w[j]);
            for (int k = 0; k < 8; k++) acc[j][k] *= f;
            m[j] = mn;
        }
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
    }
    for (int j = 0; j < nq; j++) {
        global float* out = Part + (((long)(t0 + j) * NH + h) * nsp + sp) * (HD + 2);
        for (int k = 0; k < 8; k++) out[8 * l + k] = acc[j][k];
        if (l == 0) { out[HD] = m[j]; out[HD + 1] = sum[j]; }
    }
}

/* O [T][NH][HD] = sum_sp acc e^(m_sp - M) / (sum_sp sum_sp e^(m_sp - M) + e^(0 - M)), M = max(0, m_sp); then times
   sigmoid(gate) (G [T][NH * HD]). One work-group of HD lanes per (t, h) */
kernel void ik_attn_merge(global const float* Part, int nsp, global const float* G, global float* O) {
    const int th = get_group_id(0), i = get_local_id(0);
    global const float* p = Part + (long)th * nsp * (HD + 2);
    float M = 0.f;
    for (int s = 0; s < nsp; s++) M = fmax(M, p[s * (HD + 2) + HD]);
    float den = exp(-M), num = 0.f;
    for (int s = 0; s < nsp; s++) {
        const float ms = p[s * (HD + 2) + HD];
        if (ms == -INFINITY) continue;
        const float f = exp(ms - M);
        den += p[s * (HD + 2) + HD + 1] * f;
        num += p[s * (HD + 2) + i] * f;
    }
    const float g = G[(long)th * HD + i];
    O[(long)th * HD + i] = num / den / (1.f + exp(-g));
}
