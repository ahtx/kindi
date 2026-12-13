/* qwen4.cl - Kindi on Intel Arc: the parts of Qwen4-35B-A3B (GGUF qwen4exp) that the Qwen3.6 MoE engine does not have:
   the hyper-connection residual (HC streams joined by gated mixers), the per-layer n-gram embeddings (PLE), the
   Qwen Sparse Attention (QSA) block selection and the attention over the selected positions, the sigmoid gated norm
   of Gated DeltaNet, and the matrix-vector products of the file's bf16 matrices.
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.

   The math is the one of the fp32 reference (kindi/qwen4exp_ref.py: Model.mixer / write / ple / gdn / attn,
   qsa_mask). Shapes: H the stream width (2048), HC the stream count (4); the residual S [T][HC * H] fp32.
   Activations of the products are int8 per 256 values (xq / xs, as kq.cl) for decode calls and bf16 rows (xb) for
   prompt chunks. */

#include "kq.cl"

inline float q_sig(float x) { return 1.f / (1.f + exp(-x)); }
inline float q_silu(float x) { return x / (1.f + exp(-x)); }
inline float bf2f(uint u16) { return as_float(u16 << 16); }

/* the 16 values v of this lane -> its 16 bytes of 256-value block b of xq (one sub-group = one block), scale xs[b] */
inline void q_block(const float* v, global char* xq, global float* xs, long b) {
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
    vstore16(c, 0, xq + 256 * b + 16 * l);
}

/* ---------------------------------------------------------------- hyper-connections
   k_hc_embed: S[t][s * H + j] = E[t][j] for every stream s (the token rows, written by the host into E) */
kernel void k_hc_embed(global const float* E, int H, int HC, int T, global float* S) {
    const long g = get_global_id(0);
    if (g >= (long)T * HC * H) return;
    const long t = g / ((long)HC * H);
    const int j = (int)(g % H);
    S[g] = E[t * H + j];
}

/* k_hc_rms: hn = rms(S, w, group = H), the mixer's norm of each stream, as fp32 rows hn [T][HC * H], int8 xq / xs and
   bf16 xb (when given) of the same [T][HC * H] layout. One work-group of H / 16 lanes per (token, stream); groups
   u = t * HC + s, so row u of H values is stream s of token t and its weights are w[s * H ..]. */
REQ kernel void k_hc_rms(global const float* S, global const float* w, float eps, int H, int HC, global float* hn,
                         global char* xq, global float* xs, global ushort* xb) {
    const long u = get_group_id(0);
    const int i = get_local_id(0), s = (int)(u % HC);
    const long base = u * H + 16 * i;
    float v[16], ss = 0.f;
    for (int k = 0; k < 16; k++) { v[k] = S[base + k]; ss += v[k] * v[k]; }
    ss = work_group_reduce_add(ss);
    const float r = rsqrt(ss / (float)H + eps);
    global const float* wr = w + (long)s * H + 16 * i;
    for (int k = 0; k < 16; k++) v[k] = v[k] * r * wr[k];
    for (int k = 0; k < 16; k++) hn[base + k] = v[k];
    if (xb) for (int k = 0; k < 16; k++) xb[base + k] = intel_convert_bfloat16_as_ushort(v[k]);
    if (xq) q_block(v, xq, xs, base >> 8);
}

/* k_hc_mid: the mixer's low-rank middle. D [T][DS] = hn . [down | inject]^T: the first R0 values (R0 a multiple of
   256) -> silu(v / HC) as the next product's activations (xq / xs [T][R0], xb when given); the next HC values (when wr
   is given) -> the write gates wr [T][HC] = 2 sigmoid(v / HC). One sub-group per (token, 256-value block of R0); the
   block-0 sub-group of a token also writes its gates. */
REQ kernel void k_hc_mid(global const float* D, int DS, int R0, int HC, int T, global char* xq, global float* xs,
                         global ushort* xb, global float* wr) {
    const int nbr = R0 >> 8;
    const int u = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (u >= T * nbr) return;
    const int t = u / nbr, b = u % nbr, l = get_sub_group_local_id();
    const float ih = 1.f / (float)HC;
    global const float* d = D + (long)t * DS + 256 * b + 16 * l;
    float v[16];
    for (int k = 0; k < 16; k++) v[k] = q_silu(d[k] * ih);
    if (xb) for (int k = 0; k < 16; k++) xb[(long)t * R0 + 256 * b + 16 * l + k] = intel_convert_bfloat16_as_ushort(v[k]);
    q_block(v, xq, xs, (long)t * nbr + b);
    if (wr && b == 0 && l < HC) wr[(long)t * HC + l] = 2.f * q_sig(D[(long)t * DS + R0 + l] * ih);
}

/* k_hc_midf: k_hc_mid for the precise path: silu(v / HC) as fp32 rows mid [T][R0]; wr as k_hc_mid. One work-item
   per value. */
kernel void k_hc_midf(global const float* D, int DS, int R0, int HC, int T, global float* mid, global float* wr) {
    const long g = get_global_id(0);
    if (g >= (long)T * R0) return;
    const long t = g / R0;
    const int j = (int)(g % R0);
    mid[g] = q_silu(D[t * DS + j] / (float)HC);
    if (wr && j < HC) wr[t * HC + j] = 2.f * q_sig(D[t * DS + R0 + j] / (float)HC);
}

/* k_hc_mix: the branch input x[t][j] = (1 / HC) sum_s sigmoid(U[t][s H + j]) hn[t][s H + j] -> xf [T][H] fp32, xq / xs,
   xb (when given); yz (when given) [T][H] = 0 (the branch's output accumulator). One sub-group per (token, block). */
REQ kernel void k_hc_mix(global const float* U, global const float* hn, int H, int HC, int T, global float* xf,
                         global char* xq, global float* xs, global ushort* xb, global float* yz) {
    const int nb = H >> 8;
    const int u = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (u >= T * nb) return;
    const int t = u / nb, b = u % nb, l = get_sub_group_local_id();
    const long rs = (long)t * HC * H + 256 * b + 16 * l, o = (long)t * H + 256 * b + 16 * l;
    float v[16];
    for (int k = 0; k < 16; k++) v[k] = 0.f;
    for (int s = 0; s < HC; s++)
        for (int k = 0; k < 16; k++) v[k] += q_sig(U[rs + (long)s * H + k]) * hn[rs + (long)s * H + k];
    const float ih = 1.f / (float)HC;
    for (int k = 0; k < 16; k++) v[k] *= ih;
    if (xf) for (int k = 0; k < 16; k++) xf[o + k] = v[k];
    if (xb) for (int k = 0; k < 16; k++) xb[o + k] = intel_convert_bfloat16_as_ushort(v[k]);
    if (yz) for (int k = 0; k < 16; k++) yz[o + k] = 0.f;
    if (xq) q_block(v, xq, xs, (long)t * nb + b);
}

/* k_hc_write: S[t][s H + j] += y[t][j] * wr[t][s] (the residual write of a branch output y [T][H]) */
kernel void k_hc_write(global float* S, global const float* y, global const float* wr, int H, int HC, int T) {
    const long g = get_global_id(0);
    if (g >= (long)T * HC * H) return;
    const long t = g / ((long)HC * H);
    const int s = (int)((g / H) % HC), j = (int)(g % H);
    S[g] += y[t * H + j] * wr[t * HC + s];
}

/* ---------------------------------------------------------------- per-layer n-gram embeddings (PLE)
   k_ple_gate: KV [T][KS] = emb . [ple_key | ple_value]^T (key: HC * H values, value: H values at column HC * H).
   Per (token, stream s): key_s = rms(key_s) * nk_s, qry_s = rms(S_s) * nq_s, g = key_s . qry_s / sqrt(H),
   g = sign(g) sqrt(max(|g|, 1e-6)); gv_s = sigmoid(g) value; gvn_s = rms(gv_s) * nc_s. One work-group of H / 16
   lanes per (token, stream). gv, gvn [T][HC * H]. */
REQ kernel void k_ple_gate(global const float* KV, int KS, global const float* S, global const float* nk,
                           global const float* nq, global const float* nc, float eps, int H, int HC,
                           global float* gv, global float* gvn) {
    const long u = get_group_id(0);
    const int i = get_local_id(0), s = (int)(u % HC);
    const long t = u / HC;
    const long rs = u * H + 16 * i;                               /* stream row: S, gv, gvn */
    global const float* key = KV + t * KS + (long)s * H + 16 * i;
    global const float* val = KV + t * KS + (long)HC * H + 16 * i;
    const int wi = s * H + 16 * i;
    float kk = 0.f, qq = 0.f, kq = 0.f;
    for (int k = 0; k < 16; k++) {
        const float a = key[k], b = S[rs + k];
        kk += a * a; qq += b * b; kq += a * nk[wi + k] * b * nq[wi + k];
    }
    kk = work_group_reduce_add(kk);
    qq = work_group_reduce_add(qq);
    kq = work_group_reduce_add(kq);
    float g = kq * rsqrt(kk / (float)H + eps) * rsqrt(qq / (float)H + eps) / sqrt((float)H);
    const float sg = g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f);
    g = sg * sqrt(fmax(fabs(g), 1e-6f));
    const float a = q_sig(g);
    float v[16], ss = 0.f;
    for (int k = 0; k < 16; k++) { v[k] = a * val[k]; ss += v[k] * v[k]; }
    ss = work_group_reduce_add(ss);
    const float r = rsqrt(ss / (float)H + eps);
    for (int k = 0; k < 16; k++) { gv[rs + k] = v[k]; gvn[rs + k] = v[k] * r * nc[wi + k]; }
}

/* k_ple_conv: the depthwise causal convolution of gvn (kernel KW, dilation DIL) over the C = HC * H channels, with
   the NP = (KW - 1) DIL inputs before the call in st [NP][C] (oldest first): y = silu(sum_k cw[c][k] x(t + k DIL)),
   x(i) = st[i] for i < NP, gvn[i - NP] otherwise; then S[t][c] += gv[t][c] + y. One work-item per (channel, token).
   k_ple_state (a separate launch, after): st = the last NP inputs. */
kernel void k_ple_conv(global const float* gvn, global const float* gv, int T, int C, int KW, int DIL,
                       global const float* st, global const float* cw, global float* S) {
    const int c = get_global_id(0), t = get_global_id(1);
    if (c >= C || t >= T) return;
    const int NP = (KW - 1) * DIL;
    float a = 0.f;
    for (int k = 0; k < KW; k++) {
        const int i = t + k * DIL;
        const float x = i < NP ? st[(long)i * C + c] : gvn[(long)(i - NP) * C + c];
        a += cw[(long)c * KW + k] * x;
    }
    S[(long)t * C + c] += gv[(long)t * C + c] + q_silu(a);
}

kernel void k_ple_state(global const float* gvn, int T, int C, int KW, int DIL, global float* st) {
    const int c = get_global_id(0);
    if (c >= C) return;
    const int NP = (KW - 1) * DIL;
    for (int i = 0; i < NP; i++) {                    /* ascending: a row is read before it is overwritten */
        const int j = T + i;
        st[(long)i * C + c] = j < NP ? st[(long)j * C + c] : gvn[(long)(j - NP) * C + c];
    }
}

/* ---------------------------------------------------------------- Gated DeltaNet: the sigmoid gated norm
   o * rsqrt(mean(o^2) + eps) * w * sigmoid(z) (qwen4exp; the qwen35 engines' k_gdn_norm multiplies by silu(z)). The
   arguments of gdn.cl's k_gdn_norm; DV = 128. */
REQ kernel void k_gdn_norm_sig(global const float* Oraw, global const float* P, int PS, int zoff,
                               global const float* nw, float eps, int NV, int T, global float* Out) {
    const int u = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (u >= T * NV) return;
    const int t = u / NV, hv = u % NV, l = get_sub_group_local_id();
    global const float* o = Oraw + (long)u * 128 + 8 * l;
    float v[8], ss = 0.f;
    for (int k = 0; k < 8; k++) { v[k] = o[k]; ss += v[k] * v[k]; }
    ss = sub_group_reduce_add(ss);
    const float r = rsqrt(ss / 128.f + eps);
    global const float* z = P + (long)t * PS + zoff + hv * 128 + 8 * l;
    global float* out = Out + (long)t * NV * 128 + hv * 128 + 8 * l;
    for (int k = 0; k < 8; k++) out[k] = v[k] * r * nw[8 * l + k] * q_sig(z[k]);
}

/* ---------------------------------------------------------------- bf16 matrices, matrix-vector products
   Wp is the bf16 matrix W [R][K] in the layout of kq.cl gemm_bf16 (the prompt product): [K / 2][R] 32-bit words,
   word (kp, r) = W[r][2 kp] | W[r][2 kp + 1] << 16. A work-group of BSG sub-groups takes 16 rows (lane = row: every
   word read is a coalesced 64-byte piece); sub-group j takes the 256-value blocks j, j + BSG, ... of K, and the
   partial sums meet in local memory. NC activation columns xq [NC][K] int8 with xs [NC][K / 256]: per block the lane
   sums w * q in fp32 and adds it times the block's scale. y[c * ystride + r] (+)=. Launch: groups (R + 15) / 16,
   local 16 * BSG. */
#define BSG 8
#define BFP(NC) REQ __attribute__((reqd_work_group_size(16 * BSG, 1, 1)))                                          kernel void gemv_bf16p_##NC(global const uint* Wp, int R, int K, global const char* xq, global const float* xs,                                  global float* y, int ystride, int acc) {                                                   local float red[BSG][NC][16];                                                                                      const int r0 = get_group_id(0) * 16, sg = get_sub_group_id();                                                      const int l = get_sub_group_local_id(), r = min(r0 + l, R - 1), nb = K >> 8;                                       float A[NC];                                                                                                       for (int c = 0; c < NC; c++) A[c] = 0.f;                                                                           for (int b = sg; b < nb; b += BSG) {                                                                                   float P[NC];                                                                                                       for (int c = 0; c < NC; c++) P[c] = 0.f;                                                                           for (int k4 = 0; k4 < 32; k4++) {                                                                                      const int kp0 = 128 * b + 4 * k4;                                                                                  const uint w0 = Wp[(long)kp0 * R + r], w1 = Wp[(long)(kp0 + 1) * R + r];                                           const uint w2 = Wp[(long)(kp0 + 2) * R + r], w3 = Wp[(long)(kp0 + 3) * R + r];                                     for (int c = 0; c < NC; c++) {                                                                                         const char8 q = vload8(0, xq + (long)c * K + 2 * kp0);                                                             P[c] += bf2f(w0 & 0xFFFF) * q.s0 + bf2f(w0 >> 16) * q.s1 + bf2f(w1 & 0xFFFF) * q.s2 +                                      bf2f(w1 >> 16) * q.s3 + bf2f(w2 & 0xFFFF) * q.s4 + bf2f(w2 >> 16) * q.s5 +                                         bf2f(w3 & 0xFFFF) * q.s6 + bf2f(w3 >> 16) * q.s7;                                                      }                                                                                                              }                                                                                                                  for (int c = 0; c < NC; c++) A[c] += P[c] * xs[c * nb + b];                                                    }                                                                                                                  for (int c = 0; c < NC; c++) red[sg][c][l] = A[c];                                                                 barrier(CLK_LOCAL_MEM_FENCE);                                                                                      if (sg == 0 && r0 + l < R)                                                                                             for (int c = 0; c < NC; c++) {                                                                                         float a = 0.f;                                                                                                     for (int j = 0; j < BSG; j++) a += red[j][c][l];                                                                   global float* o = y + (long)c * ystride + r0 + l;                                                                  *o = acc ? *o + a : a;                                                                                         }                                                                                                          }
BFP(1) BFP(2) BFP(3) BFP(4) BFP(5)

/* ---------------------------------------------------------------- QSA (Qwen Sparse Attention)
   The indexer of an attention layer: NI query heads and one key of DI (128) values per token, from the layer's
   projection rows P [T][PS] (queries at column qoff, the key at koff). Raw keys of every position are kept in
   RK [ctx][DI] (fp32); the key of block b (positions RA b .. RA b + RA - 1) is BK[b] = rope(rms(mean of its raw
   keys) * knw) at position RA b. A query at position p scores the complete blocks b < (p + 1) / RA by
   sum_h relu(qi_h . BK[b]) / sqrt(DI), keeps the best KB of them (all when there are no more) and attends their
   positions plus the tail (RA (p + 1) / RA .. p). The rotary is the attention layers' (NeoX halves on the first RD
   dims, cos / sin from the table rope [pos][RD / 2][2]). */
#define DI 128

/* k_qsa_prep: one sub-group per (token, unit): units 0 .. NI - 1 are the query heads (rms * qnw, rotary at the
   token's position -> QI [T][NI][DI]); unit NI the raw key (-> RK[pos]). 8 values per lane. */
REQ kernel void k_qsa_prep(global const float* P, int PS, int qoff, int koff, int NI, int T, global const float* qnw,
                           float eps, int RD, global const float* rope, global const int* prm, global float* QI,
                           global float* RK, int first_scored_pos) {
    const int u = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (u >= T * (NI + 1)) return;
    const int t = u / (NI + 1), h = u % (NI + 1), l = get_sub_group_local_id();
    const int pos = prm[0] + t;
    global const float* row = P + (long)t * PS;
    float v[8];
    if (h == NI) {
        for (int k = 0; k < 8; k++) RK[(long)pos * DI + 8 * l + k] = row[koff + 8 * l + k];
        return;
    }
    if (pos < first_scored_pos) return;
    float ss = 0.f;
    for (int k = 0; k < 8; k++) { v[k] = row[qoff + h * DI + 8 * l + k]; ss += v[k] * v[k]; }
    ss = sub_group_reduce_add(ss);
    const float sc = rsqrt(ss / (float)DI + eps);
    for (int k = 0; k < 8; k++) v[k] *= sc * qnw[8 * l + k];
    const int hr = RD / 2, xo = hr / 8;              /* dim d pairs with d +- RD / 2: lane l ^ (RD / 16) */
    for (int k = 0; k < 8; k++) {
        const int d = 8 * l + k;
        const float other = sub_group_shuffle_xor(v[k], xo);
        float o = v[k];
        if (d < RD) {
            const int f = d < hr ? d : d - hr;
            const float c = rope[((long)pos * hr + f) * 2], s = rope[((long)pos * hr + f) * 2 + 1];
            o = d < hr ? v[k] * c - other * s : v[k] * c + other * s;
        }
        QI[((long)t * NI + h) * DI + 8 * l + k] = o;
    }
}

/* k_qsa_bkey: the keys of the blocks that hold this call's positions (pos / RA .. (pos + T - 1) / RA): one sub-group
   per block (launch at least (T + RA - 1) / RA + 1 of them). A block that is not complete yet gets a key from stale
   rows; it is rewritten by the call that completes it, before any query can see it. */
REQ kernel void k_qsa_bkey(global const float* RK, global const float* knw, float eps, int RD,
                           global const float* rope, global const int* prm, int T, int RA, global float* BK) {
    const int i = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    const int p0 = prm[0], b = p0 / RA + i;
    if (b > (p0 + T - 1) / RA) return;
    const int l = get_sub_group_local_id();
    float v[8], ss = 0.f;
    for (int k = 0; k < 8; k++) {
        float a = 0.f;
        for (int j = 0; j < RA; j++) a += RK[((long)b * RA + j) * DI + 8 * l + k];
        v[k] = a / (float)RA;
        ss += v[k] * v[k];
    }
    ss = sub_group_reduce_add(ss);
    const float sc = rsqrt(ss / (float)DI + eps);
    for (int k = 0; k < 8; k++) v[k] *= sc * knw[8 * l + k];
    const int hr = RD / 2, xo = hr / 8, pos = b * RA;
    for (int k = 0; k < 8; k++) {
        const int d = 8 * l + k;
        const float other = sub_group_shuffle_xor(v[k], xo);
        float o = v[k];
        if (d < RD) {
            const int f = d < hr ? d : d - hr;
            const float c = rope[((long)pos * hr + f) * 2], s = rope[((long)pos * hr + f) * 2 + 1];
            o = d < hr ? v[k] * c - other * s : v[k] * c + other * s;
        }
        BK[(long)b * DI + 8 * l + k] = o;
    }
}

/* k_qsa_score: sc[t][b] = sum_h relu(QI[t][h] . BK[b]) / sqrt(DI) for the complete blocks b < (p + 1) / RA of the
   token at p = pos + t. Grid (G, T) of sub-groups: sub-group g of token t takes blocks g, g + G, ... (G = the
   launch's x groups times its sub-groups per group). NI <= 8. */
REQ kernel void k_qsa_score(global const float* QI, global const float* BK, int NI, int T, int RA,
                            global const int* prm, global float* sc, int scs, int first_scored_pos) {
    const int nsg = get_local_size(0) / SGS;
    const int g = get_group_id(0) * nsg + get_sub_group_id(), G = get_num_groups(0) * nsg;
    const int t = get_group_id(1), l = get_sub_group_local_id();
    const int pos = prm[0] + t;
    if (t >= T || pos < first_scored_pos) return;
    const int nvis = (pos + 1) / RA;
    float q[8][8];
    for (int h = 0; h < 8; h++)
        for (int k = 0; k < 8; k++) q[h][k] = h < NI ? QI[((long)t * NI + h) * DI + 8 * l + k] : 0.f;
    const float isq = rsqrt((float)DI);
    for (int b = g; b < nvis; b += G) {
        float kb[8];
        for (int k = 0; k < 8; k++) kb[k] = BK[(long)b * DI + 8 * l + k];
        float s = 0.f;
        for (int h = 0; h < NI; h++) {
            float d = 0.f;
            for (int k = 0; k < 8; k++) d += q[h][k] * kb[k];
            d = sub_group_reduce_add(d);
            s += fmax(d, 0.f);
        }
        if (l == 0) sc[(long)t * scs + b] = s * isq;
    }
}

/* k_qsa_topk: per token, the KB best blocks of its nvis complete ones (all of them when nvis <= KB) -> sel [T][KB]
   (block numbers, -1 for an empty slot). One work-group of TK lanes per token. The scores are >= 0, so their bits
   order like unsigned integers: a radix select (4 passes of 8 bits) finds the KB-th largest value v; the blocks above
   v are kept, and of those equal to v the lowest-numbered ones (as many as are missing). The order inside sel is by
   block number within each of the two groups (attention does not depend on the order). */
#define TK 256
inline void qsa_topk(global const float* sc, int scs, int T, int RA, int KB, global const int* prm,
                     global int* sel, local int* hist, local uint* selected, int slices) {
    const int t = get_group_id(0), i = get_local_id(0);
    if (t >= T) return;
    const int nvis = (prm[0] + t + 1) / RA;
    global const uint* key = (global const uint*)(sc + (long)t * scs);
    global int* out = sel + (long)t * KB;
    if (nvis <= KB) {
        for (int j = i; j < KB; j += TK) out[j] = j < nvis ? j : -1;
        return;
    }
    uint prefix = 0, mask = 0, need = KB;
    const int slice = i / (TK / slices);
    for (int sh = 24; sh >= 0; sh -= 8) {
        for (int s = 0; s < slices; s++) hist[s * 256 + i] = 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int b = i; b < nvis; b += TK) {
            const uint k = key[b];
            if ((k & mask) == prefix) atomic_inc(&hist[slice * 256 + ((k >> sh) & 255)]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (slices > 1) {
            // Scan from the highest bucket so each lane knows how many keys outrank its digit.
            const uint digit = 255 - i;
            uint count = 0;
            for (int s = 0; s < slices; s++) count += hist[s * 256 + digit];
            const uint above = work_group_scan_exclusive_add(count);
            if (above < need && above + count >= need) {
                selected[0] = need - above;
                selected[1] = prefix | (digit << sh);
            }
        } else if (i == 0) {
            uint above = 0;
            int d = 255;
            for (; d > 0; d--) {
                if (above + (uint)hist[d] >= need) break;
                above += (uint)hist[d];
            }
            selected[0] = need - above;
            selected[1] = prefix | ((uint)d << sh);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        need = selected[0];
        prefix = selected[1];
        mask |= 255u << sh;
    }
    /* prefix = the KB-th largest key; need = how many keys equal to it are kept. Lane i takes a contiguous run of
       blocks; exclusive scans give each lane its first output slot (in block order). */
    const int chunk = (nvis + TK - 1) / TK, b0 = min(i * chunk, nvis), b1 = min(b0 + chunk, nvis);
    int ngt = 0, neq = 0;
    for (int b = b0; b < b1; b++) { const uint k = key[b]; ngt += k > prefix; neq += k == prefix; }
    const int ogt = work_group_scan_exclusive_add(ngt), oeq = work_group_scan_exclusive_add(neq);
    const int totgt = KB - (int)need;
    int jg = ogt, je = oeq;
    for (int b = b0; b < b1; b++) {
        const uint k = key[b];
        if (k > prefix) out[jg++] = b;
        else if (k == prefix) { if (je < (int)need) out[totgt + je] = b; je++; }
    }
}

__attribute__((reqd_work_group_size(TK, 1, 1)))
kernel void k_qsa_topk(global const float* sc, int scs, int T, int RA, int KB, global const int* prm, global int* sel) {
    local int hist[256];
    local uint selected[2];
    qsa_topk(sc, scs, T, RA, KB, prm, sel, hist, selected, 1);
}

__attribute__((reqd_work_group_size(TK, 1, 1)))
kernel void k_qsa_topk_split(global const float* sc, int scs, int T, int RA, int KB, global const int* prm, global int* sel) {
    local int hist[4 * 256];
    local uint selected[2];
    qsa_topk(sc, scs, T, RA, KB, prm, sel, hist, selected, 4);
}

/* k_qsa_attn: the attention of query head h of token t (position p) over its selected positions: the blocks of
   sel[t] (RA positions each) and the tail RA nvis .. p. Grid (NS, NH, T) of one sub-group: split s takes the slots
   s KB / NS .. (s + 1) KB / NS - 1 of sel (the last split also the tail); online softmax; partials part
   [T][NH][NS][HD + 2] (acc, max, sum). Qr [T][NH][HD] (normed, rotary), the caches Kc / Vc [ctx][NKV][HD] fp16
   (kindi/arc/qwen35.cl k_attn_prep). Head size 256; each lane holds a sixteenth of a head. */
#define QHD 256
REQ kernel void k_qsa_attn(global const float* Qr, global const half* Kc, global const half* Vc,
                           global const int* sel, int NH, int NKV, int T, int RA, int KB, int NS,
                           global const int* prm, float scale, global float* part) {
    const int s = get_group_id(0), h = get_group_id(1), t = get_group_id(2), l = get_sub_group_local_id();
    if (t >= T) return;
    const int p = prm[0] + t, nvis = (p + 1) / RA, g = h / (NH / NKV);
    float q[16], acc[16];
    for (int k = 0; k < 16; k++) { q[k] = Qr[((long)t * NH + h) * QHD + 16 * l + k] * scale; acc[k] = 0.f; }
    float m = -INFINITY, sum = 0.f;
    const int j0 = s * KB / NS, j1 = (s + 1) * KB / NS;
    const int ntail = s == NS - 1 ? p + 1 - RA * nvis : 0;
    const int nslot = (j1 - j0) * RA + ntail;
    for (int e = 0; e < nslot; e++) {
        int pos;
        if (e < (j1 - j0) * RA) {
            const int b = sel[(long)t * KB + j0 + e / RA];
            if (b < 0) { e += RA - 1; continue; }
            pos = b * RA + e % RA;
        } else {
            pos = RA * nvis + (e - (j1 - j0) * RA);
        }
        global const half* kr = Kc + ((long)pos * NKV + g) * QHD + 16 * l;
        float d = 0.f;
        for (int k = 0; k < 16; k++) d += q[k] * vload_half(k, kr);
        d = sub_group_reduce_add(d);
        const float mn = fmax(m, d), c = exp(m - mn), w = exp(d - mn);
        global const half* vr = Vc + ((long)pos * NKV + g) * QHD + 16 * l;
        for (int k = 0; k < 16; k++) acc[k] = acc[k] * c + w * vload_half(k, vr);
        sum = sum * c + w;
        m = mn;
    }
    global float* o = part + (((long)t * NH + h) * NS + s) * (QHD + 2);
    for (int k = 0; k < 16; k++) o[16 * l + k] = acc[k];
    if (l == 0) { o[QHD] = m; o[QHD + 1] = sum; }
}

/* k_qsa_attn8: k_qsa_attn on the matrix units for the 8 query heads of a KV head at once (they share the token's
   selection). One sub-group per work-group, per (split, KV head g, token t); batches of 16 selected positions:
   S [8 heads][16 keys] = Q . K^T by fp16 DPAS (A = the 8 scaled query rows from local memory, lane = dim; B = each
   lane's own key row), the online softmax per head across the lanes, O [8][256] += P . V by fp16 DPAS (B = the
   batch's 16 V rows by sub-group block reads, 8 dim tiles at a time). Built with the large register file (O is 128
   registers a lane). Writes the partials of k_qsa_attn (k_qsa_merge reads them). NH / NKV = 8. */
REQ __attribute__((reqd_work_group_size(16, 1, 1)))
kernel void k_qsa_attn8(global const float* Qr, global const half* Kc, global const half* Vc,
                        global const int* sel, int NH, int NKV, int T, int RA, int KB, int NS,
                        global const int* prm, float scale, global float* part) {
    local ushort qsl[16 * 128];                       /* tile ks: element m of lane l at qsl[128 ks + 16 m + l] */
    const int s = get_group_id(0), g = get_group_id(1), t = get_group_id(2), l = get_sub_group_local_id();
    if (t >= T) return;
    const int p = prm[0] + t, nvis = (p + 1) / RA;
    for (int ks = 0; ks < 16; ks++)
        for (int m = 0; m < 8; m++)
            qsl[128 * ks + 16 * m + l] = as_ushort(convert_half(Qr[((long)t * NH + g * 8 + m) * QHD + 16 * ks + l] * scale));
    barrier(CLK_LOCAL_MEM_FENCE);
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
        global const uint* kr = (global const uint*)(Kc + ((long)max(pos, 0) * NKV + g) * QHD);
        float8 S = (float8)0.f;
        for (int ks = 0; ks < 16; ks++)
            S = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(intel_sub_group_block_read_us8(qsl + 128 * ks)),
                                                       as_int8(vload8(0, kr + 8 * ks)), S);
        short8 pa;
        float8 c;
        for (int m = 0; m < 8; m++) {
            const float sm = pos >= 0 ? S[m] : -INFINITY;
            const float mx = fmax(mrow[m], sub_group_reduce_max(sm));
            const float pv = pos >= 0 ? exp(sm - mx) : 0.f;
            c[m] = exp(mrow[m] - mx);
            lrow[m] = lrow[m] * c[m] + sub_group_reduce_add(pv);
            mrow[m] = mx;
            pa[m] = as_short(convert_half(pv));
        }
        for (int i = 0; i < 16; i++) O[i] *= c;
        /* V: key k's row read by the sub-group (lane l = dim 16 i + l of tile i, 8 tiles per read), in pairs of keys */
        for (int hf = 0; hf < 2; hf++) {
            ushort8 v[16];
            for (int k = 0; k < 16; k++) {
                const int pk = max(sub_group_shuffle(pos, k), 0);
                v[k] = intel_sub_group_block_read_us8((global const ushort*)(Vc + ((long)pk * NKV + g) * QHD + 128 * hf));
            }
            for (int i = 0; i < 8; i++) {
                int8 vb;
                for (int j = 0; j < 8; j++) vb[j] = (int)((uint)v[2 * j][i] | ((uint)v[2 * j + 1][i] << 16));
                O[8 * hf + i] = intel_sub_group_f16_f16_matrix_mad_k16(pa, vb, O[8 * hf + i]);
            }
        }
    }
    for (int m = 0; m < 8; m++) {
        global float* o = part + (((long)t * NH + g * 8 + m) * NS + s) * (QHD + 2);
        for (int i = 0; i < 16; i++) o[16 * i + l] = O[i][m];
        if (l == 0) { o[QHD] = mrow[m]; o[QHD + 1] = lrow[m]; }
    }
}

/* k_qsa_score8: k_qsa_score by fp16 DPAS: a sub-group takes 2 tokens (M = 8 rows: 2 tokens x NI = 4 heads) and
   batches of 16 blocks (lane = block): S = QI . BK^T over DI = 128 (8 DPAS), relu, the sum of each token's 4 rows.
   Grid (G, (T + 1) / 2): sub-group gx takes block batches gx, gx + G, ... NI = 4. */
REQ kernel void k_qsa_score8(global const float* QI, global const float* BK, int NI, int T, int RA,
                             global const int* prm, global float* sc, int scs, int first_scored_pos) {
    const int G = get_num_groups(0), gx = get_group_id(0), t0 = 2 * get_group_id(1), l = get_sub_group_local_id();
    if (t0 >= T) return;
    const int t1 = min(t0 + 1, T - 1);
    const int p0 = prm[0] + t0, p1 = prm[0] + t1;
    if (p1 < first_scored_pos) return;
    const int nv0 = p0 < first_scored_pos ? 0 : (p0 + 1) / RA, nv1 = (p1 + 1) / RA;
    const int nmax = max(nv0, nv1);
    short8 qa[8];                                     /* A: row m = (token m / 4, head m % 4), lane = dim 16 ks + l */
    for (int ks = 0; ks < 8; ks++)
        for (int m = 0; m < 8; m++)
            qa[ks][m] = (m < 4 && !nv0) ? 0 : as_short(convert_half(
                QI[((long)(m < 4 ? t0 : t1) * NI + (m & 3)) * DI + 16 * ks + l]));
    const float isq = rsqrt((float)DI);
    for (int b0 = 16 * gx; b0 < nmax; b0 += 16 * G) {
        const int b = b0 + l;
        global const float* br = BK + (long)min(b, nmax - 1) * DI;
        float8 S = (float8)0.f;
        for (int ks = 0; ks < 8; ks++) {
            const float16 f = vload16(0, br + 16 * ks);
            int8 bb;
            for (int j = 0; j < 8; j++)
                bb[j] = (int)((uint)as_ushort(convert_half(f[2 * j])) | ((uint)as_ushort(convert_half(f[2 * j + 1])) << 16));
            S = intel_sub_group_f16_f16_matrix_mad_k16(qa[ks], bb, S);
        }
        const float a0 = fmax(S[0], 0.f) + fmax(S[1], 0.f) + fmax(S[2], 0.f) + fmax(S[3], 0.f);
        const float a1 = fmax(S[4], 0.f) + fmax(S[5], 0.f) + fmax(S[6], 0.f) + fmax(S[7], 0.f);
        if (b < nv0) sc[(long)t0 * scs + b] = a0 * isq;
        if (t1 != t0 && b < nv1) sc[(long)t1 * scs + b] = a1 * isq;
    }
}

/* k_qsa_merge: o[t][h HD + d] = (the splits' softmax-weighted sum) * sigmoid(gate), the gate at P[t][h 2 HD + HD + d]
   (the attention projection's "head" layout: q | gate per head). One work-group of HD lanes per (token, head). */
kernel void k_qsa_merge(global const float* part, global const float* P, int PS, int NH, int T, int NS,
                        global float* o) {
    const int u = get_group_id(0), d = get_local_id(0);
    if (u >= T * NH) return;
    const int t = u / NH, h = u % NH;
    global const float* pp = part + (long)u * NS * (QHD + 2);
    float M = -INFINITY;
    for (int s = 0; s < NS; s++) M = fmax(M, pp[s * (QHD + 2) + QHD]);
    float L = 0.f, a = 0.f;
    for (int s = 0; s < NS; s++) {
        const float ms = pp[s * (QHD + 2) + QHD];
        if (ms == -INFINITY) continue;
        const float c = exp(ms - M);
        L += c * pp[s * (QHD + 2) + QHD + 1];
        a += c * pp[s * (QHD + 2) + d];
    }
    const float gate = P[(long)t * PS + h * 2 * QHD + QHD + d];
    o[(long)t * NH * QHD + h * QHD + d] = a / L * q_sig(gate);
}

/* ---------------------------------------------------------------- experts on float activations (decode calls)
   moe_q4kf: the Q4_K expert product of moe.cl moe_q4k with fp32 activations XF0 [rows][K] instead of int8 ones
   (pair pr: matrix ids[pr], activation row pr / XR): per lane the 16 codes of sub-block j0 (low nibbles) and j0 + 1
   (high nibbles) of a 256-value block, sum(q x) and sum(x) in fp32, then d sc sum(q x) - dmin mn sum(x). The planes
   and their order are those of kq.cl (one sub-group per row, lanes 0-7 even blocks, 8-15 odd ones). */
REQ kernel void moe_q4kf(global const uchar* QS0, global const uchar* HD0, int R, int K, global const int* ids, int XR,
                         global const float* XF0, global float* Y0, int ystride) {
    const int pr = get_group_id(1), ex = ids[pr], xr = pr / XR;
    const long nbe = (long)R * (K >> 8);
    global const uchar* QS = QS0 + ex * nbe * 128;
    global const uchar* HD = HD0 + ex * nbe * 16;
    global const float* xf = XF0 + (long)xr * K;
    const int row = get_group_id(0) * (get_local_size(0) / SGS) + get_sub_group_id();
    if (row >= R) return;
    const int l = get_sub_group_local_id(), t = l & 7, nb = K >> 8;
    const int j0 = 2 * (t >> 1), off = 32 * j0 + 16 * (t & 1);
    global const uchar* qs = QS + (long)row * nb * 128 + 16 * t;
    global const uchar* hd = HD + (long)row * nb * 16;
    float A = 0.f;
    for (int sb = l >> 3; sb < nb; sb += 2) {
        const uchar16 w = vload16(0, qs + 128 * sb);
        const uint4 h = vload4(0, (global const uint*)(hd + 16 * sb));
        const uint sb4 = h.s1, sb8 = h.s2, sb12 = h.s3;
        const int k0 = j0 & 3, k1 = (j0 + 1) & 3, u = j0 >> 2;
        const int x0 = (sb4 >> (8 * k0)) & 255, y0 = (sb8 >> (8 * k0)) & 255, z0 = (sb12 >> (8 * k0)) & 255;
        const int x1 = (sb4 >> (8 * k1)) & 255, y1 = (sb8 >> (8 * k1)) & 255, z1 = (sb12 >> (8 * k1)) & 255;
        const int sc0 = ((u ? z0 : x0) & 15) | ((x0 >> (2 * u)) & 48);
        const int mn0 = ((u ? (z0 >> 4) : y0) & 15) | ((y0 >> (2 * u)) & 48);
        const int sc1 = ((u ? z1 : x1) & 15) | ((x1 >> (2 * u)) & 48);
        const int mn1 = ((u ? (z1 >> 4) : y1) & 15) | ((y1 >> (2 * u)) & 48);
        const float d = h2f((ushort)(h.s0 & 0xFFFF)), dm = h2f((ushort)(h.s0 >> 16));
        const float16 xl = vload16(0, xf + 256 * sb + off), xh = vload16(0, xf + 256 * sb + off + 32);
        float ql = 0.f, sl = 0.f, qh = 0.f, sh = 0.f;
        for (int i = 0; i < 16; i++) {
            ql += (float)(w[i] & 15) * xl[i]; sl += xl[i];
            qh += (float)(w[i] >> 4) * xh[i]; sh += xh[i];
        }
        A += d * ((float)sc0 * ql + (float)sc1 * qh) - dm * ((float)mn0 * sl + (float)mn1 * sh);
    }
    const float sum = sub_group_reduce_add(A);
    if (l == 0) Y0[(long)pr * ystride + row] = sum;
}

/* k_swiglu_f: out [P][F] = silu(gu[p][j]) * gu[p][F + j] (fp32: the down product's float activations) */
kernel void k_swiglu_f(global const float* gu, int F, int P, global float* out) {
    const long g = get_global_id(0);
    if (g >= (long)P * F) return;
    const long p = g / F;
    const int j = (int)(g % F);
    out[g] = q_silu(gu[p * 2 * F + j]) * gu[p * 2 * F + F + j];
}

