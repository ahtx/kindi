/* Kindi's shared prompt-reading (prefill) kernels, compiled at run time with NVRTC (kindi/pf_core.py).

   k_fa_*: tiled causal attention for a prompt chunk (P1). Written from the published descriptions of tiled
   attention with an online softmax (one pass over key tiles, a running row maximum and sum, the output rescaled
   when the maximum grows), not from any engine's code.

   A block takes one kv head and the query rows of PF_ROWS / G consecutive tokens times the G query heads that share
   that kv head (GQA: each key/value tile is loaded once for all of them). Row r of the block is token
   t0 + r / G, query head hk * G + r % G. Four warps, 16 rows each. Per key tile of BK keys:
     S = Q K^T on tensor cores (fp16 in, fp32 out; Q pre-scaled by scale * log2(e)),
     score adjustments in fp32: optional relative-position bias dot(tab[min(d, nb - 1)], R[t][h]) (d = qpos - kpos),
     the causal / sliding-window mask,
     online softmax in base 2, P (fp16) V on tensor cores into fp32 accumulators.
   At the end an optional sink logit per (token, head) joins the softmax with a zero value vector, the rows are
   divided by their sums and an optional output gate sigmoid(gate) multiplies them.
   Keys: position p lives at slot p % cap (cap > 0: a ring) or p; window > 0 keeps keys with qpos - p < window.
   Key tiles outside every row's window are never loaded. */

typedef unsigned short u16;
typedef unsigned int u32;

#define PF_ROWS 64
#define PF_WARPS 4
#define LOG2E 1.4426950408889634f

/* PF_HIP: AMD (hipRTC). The CUDA text below is unchanged; the AMD attention kernels (the same names and
   arguments, on WMMA) follow it in the PF_HIP branch, and k_moe_sort is shared. */
#if defined(__HIPCC_RTC__) || defined(__HIP__)
#define PF_HIP 1
#else
#define PF_HIP 0
#endif
#if !PF_HIP
static __device__ __forceinline__ u32 pk2(float a, float b) {     /* two floats -> fp16x2 (a in the low half) */
    unsigned short ha, hb;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
    return (u32)ha | ((u32)hb << 16);
}
static __device__ __forceinline__ u16 f2h(float a) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(a));
    return h;
}
static __device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
static __device__ __forceinline__ u32 sa(const void* p) {
    unsigned long long a;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p));
    return (u32)a;
}
#define NEG_INF __int_as_float(0xff800000)
static __device__ __forceinline__ void ldsm4(u32* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sa(p)));
}
static __device__ __forceinline__ void ldsm2(u32* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(sa(p)));
}
static __device__ __forceinline__ void ldsm2t(u32* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(sa(p)));
}
/* c += a (16x16, row) * b (16x8, col), fp16 in, fp32 accumulate; sm_75: two k8 steps */
static __device__ __forceinline__ void mma16816(float* c, const u32* a, const u32* b) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#endif
}

#endif

struct FaArgs {
    const float* q; long long qst, qsh;              /* q[t * qst + h * qsh + d], fp32 */
    const void* k; const void* v; long long kst, ksh; /* k[slot * kst + hk * ksh + d], fp16 or fp32 (KF32) */
    float* o; long long ost, osh;                     /* o[t * ost + h * osh + d], fp32 */
    int T, Hq, Hkv;
    long long pos0;
    int cap, window;
    float scale;
    const float* btab; int bn;                        /* bias table [bn][16] or null */
    const float* br; long long brst, brsh;            /* R[t * brst + h * brsh + j], j < 16 */
    const float* sink; long long sst, ssh;            /* sink logit [t * sst + h * ssh] or null */
    const float* gate; long long gst;                 /* gate[t * gst + h * D + d] or null */
};

#if !PF_HIP

/* BTC (bias on tensor cores, sm_80+): the relative-position bias of a key tile is one band per warp. For a warp's
   16 rows (tokens t_lo ..) and the tile's keys, d = qpos - kpos spans at most 80 values from d0 = pos(t_lo) -
   (last key); the band B[row][d - d0] = R[row] . tab[d] (R and the table rows in fp16, fp32 accumulation) is 10
   mma per tile into shared memory, and each score adds its band entry: no per-score 16-value dot on the CUDA cores.
   The table rows of the block's d range (clamped to 0 .. bn - 1 as the dot path does) are loaded with the K/V tile. */
#define BTC_W 80                                      /* band width per warp: 16 tokens + 64 keys - 1, rounded up */
#define BTC_TR 128                                    /* table rows per tile: the block's d range, at most 64 + 63 */
#define BTC_LD 24                                     /* row stride (halves) of the R and table tiles */
/* 16 bytes global -> shared with cp.async (sm_80+); bytes = 0 fills the 16 bytes with zeros */
static __device__ __forceinline__ void cp16z(u32 dst, const void* src, int bytes) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes));
#endif
}
static __device__ __forceinline__ void cp_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;");
#endif
}
static __device__ __forceinline__ void cp_wait1() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;");
#endif
}
/* ST = 2 (fp16 K/V, sm_80+): the next key tile's K and V arrive by cp.async into the other stage while this tile
   is computed (the same values, so the same results as ST = 1) */
template <int D, int BK, bool KF32, bool BTC, int ST = 1>
static __device__ __forceinline__ void fa_body(const FaArgs& A, u16* sm) {
    constexpr int LD = D + 8;                         /* smem row stride in halves (16-byte rows, fewer conflicts) */
    u16* Qs = sm;
    u16* Ks = Qs + PF_ROWS * LD;
    u16* Vs = Ks + BK * LD;
    u16* const Ks0 = Ks;
    u16* const Ks1 = Vs + BK * LD;                    /* ST = 2: the second stage */
    u16* Rs = Vs + BK * LD * (2 * ST - 1);            /* BTC: [PF_ROWS][BTC_LD] R rows (fp16, times log2 e) */
    u16* Ts = Rs + PF_ROWS * BTC_LD;                  /* BTC: [BTC_TR][BTC_LD] table rows of the tile's d range */
    float* Bw = (float*)(Ts + BTC_TR * BTC_LD);       /* BTC: [PF_WARPS][16][BTC_W] bands */
    const int G = A.Hq / A.Hkv, TPB = PF_ROWS / G, NR = TPB * G;
    const int hk = blockIdx.y, t0 = blockIdx.x * TPB;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const float qs = A.scale * LOG2E;

    /* Q rows (scaled, fp16) */
    for (int i = tid; i < PF_ROWS * (D / 4); i += 32 * PF_WARPS) {
        const int r = i / (D / 4), c = (i % (D / 4)) * 4;
        const int t = t0 + r / G, h = hk * G + r % G;
        float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < NR && t < A.T) x = *(const float4*)(A.q + t * A.qst + h * A.qsh + c);
        u32* dst = (u32*)(Qs + r * LD + c);
        dst[0] = pk2(x.x * qs, x.y * qs);
        dst[1] = pk2(x.z * qs, x.w * qs);
    }

    /* this thread's two rows */
    const int ra = w * 16 + (lane >> 2), rb = ra + 8;
    const int ta = t0 + ra / G, tb = t0 + rb / G;
    const bool va = ra < NR && ta < A.T, vb = rb < NR && tb < A.T;
    const long long pa = A.pos0 + ta, pb = A.pos0 + tb;
    const bool wlive = w * 16 < NR && t0 + (w * 16) / G < A.T;
    float Ra[16], Rb[16];
    if (BTC && A.btab) {
        for (int i = tid; i < PF_ROWS * 16; i += 32 * PF_WARPS) {
            const int r = i >> 4, j = i & 15, t = t0 + r / G, h = hk * G + r % G;
            const float v = r < NR && t < A.T ? A.br[t * A.brst + h * A.brsh + j] * LOG2E : 0.f;
            Rs[r * BTC_LD + j] = f2h(v);
        }
    } else if (A.btab) {
        const int ha = hk * G + ra % G, hb = hk * G + rb % G;
        for (int j = 0; j < 16; j++) {
            Ra[j] = va ? A.br[ta * A.brst + ha * A.brsh + j] * LOG2E : 0.f;
            Rb[j] = vb ? A.br[tb * A.brst + hb * A.brsh + j] * LOG2E : 0.f;
        }
    }
    float O[D / 8][4];
    for (int i = 0; i < D / 8; i++) O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.f;
    float ma = NEG_INF, mb = NEG_INF, la = 0.f, lb = 0.f;

    const int tlast = min(A.T, t0 + TPB) - 1;
    const long long qmin = A.pos0 + t0, qmax = A.pos0 + tlast;
    long long kbeg = A.window > 0 ? qmin - A.window + 1 : 0;
    if (kbeg < 0) kbeg = 0;
    const long long kend = qmax + 1;
    const int fr = lane & 15;                         /* ldmatrix row of this lane */

    /* ST = 2: issue the K / V tile at key kb into stage sk (zero rows past kend) */
    auto issue = [&](long long kbi, u16* Kd) {
        u16* Vd = Kd + BK * LD;
        for (int i = tid; i < BK * (D / 8); i += 32 * PF_WARPS) {
            const int j = i / (D / 8), c = (i % (D / 8)) * 8;
            const long long p = kbi + j;
            const bool live = p < kend;
            const long long sl = live ? (A.cap > 0 ? p % A.cap : p) : 0;
            const long long off = sl * A.kst + hk * A.ksh + c;
            cp16z(sa(Kd + j * LD + c), (const u16*)A.k + off, live ? 16 : 0);
            cp16z(sa(Vd + j * LD + c), (const u16*)A.v + off, live ? 16 : 0);
        }
    };
    if (ST == 2) {
        issue(kbeg, Ks0);
        cp_commit();
    }
    int it = 0;
    for (long long kb = kbeg; kb < kend; kb += BK, it++) {
        __syncthreads();                              /* the previous tile is consumed (and Q is written) */
        if (ST == 2) {
            if (kb + BK < kend) issue(kb + BK, (it & 1) ? Ks0 : Ks1);
            cp_commit();
            Ks = (it & 1) ? Ks1 : Ks0;
            Vs = Ks + BK * LD;
        }
        for (int i = tid; ST == 1 && i < BK * (D / 8); i += 32 * PF_WARPS) {
            const int j = i / (D / 8), c = (i % (D / 8)) * 8;
            const long long p = kb + j;
            uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (p < kend) {
                const long long s = A.cap > 0 ? p % A.cap : p;
                const long long off = s * A.kst + hk * A.ksh + c;
                if (KF32) {
                    const float4* kp = (const float4*)((const float*)A.k + off);
                    const float4* vp = (const float4*)((const float*)A.v + off);
                    float4 k0 = kp[0], k1 = kp[1], v0 = vp[0], v1 = vp[1];
                    kk = make_uint4(pk2(k0.x, k0.y), pk2(k0.z, k0.w), pk2(k1.x, k1.y), pk2(k1.z, k1.w));
                    vv = make_uint4(pk2(v0.x, v0.y), pk2(v0.z, v0.w), pk2(v1.x, v1.y), pk2(v1.z, v1.w));
                } else {
                    kk = *(const uint4*)((const u16*)A.k + off);
                    vv = *(const uint4*)((const u16*)A.v + off);
                }
            }
            *(uint4*)(Ks + j * LD + c) = kk;
            *(uint4*)(Vs + j * LD + c) = vv;
        }
        const long long dblk = qmin - (kb + BK - 1);  /* BTC: the block's smallest d in this tile */
        if (BTC && A.btab) {
            for (int i = tid; i < BTC_TR * 16; i += 32 * PF_WARPS) {
                const int r = i >> 4, j = i & 15;
                long long d = dblk + r;
                d = d < 0 ? 0 : d > A.bn - 1 ? A.bn - 1 : d;
                Ts[r * BTC_LD + j] = f2h(A.btab[d * 16 + j]);
            }
        }
        if (ST == 2) cp_wait1();                      /* this tile's K / V have landed (the next may be in flight) */
        __syncthreads();
        if (!wlive) {                                 /* warp-uniform: every lane of a live warp takes part in the
                                                         ldmatrix / mma / shuffles, valid row or not */
            continue;
        }
        /* S = Q K^T: 16 rows x BK keys per warp */
        float S[BK / 8][4];
        for (int n = 0; n < BK / 8; n++) S[n][0] = S[n][1] = S[n][2] = S[n][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < D / 16; ks++) {
            u32 a[4];
            ldsm4(a, Qs + (w * 16 + fr) * LD + ks * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int n = 0; n < BK / 8; n++) {
                u32 b[2];
                ldsm2(b, Ks + (n * 8 + (fr & 7)) * LD + ks * 16 + (fr >> 3) * 8);
                mma16816(S[n], a, b);
            }
        }
        /* BTC: this warp's band; its first d is dw0 = pos(t_lo) - (last key of the tile) */
        const int wo = (w * 16) / G;                  /* t_lo - t0: the warp's row offset into the table tile */
        const long long dw0 = dblk + wo;
        float* Bm = Bw + w * 16 * BTC_W;
        if (BTC && A.btab) {
            u32 ar[4];
            ldsm4(ar, Rs + (w * 16 + fr) * BTC_LD + (lane >> 4) * 8);
#pragma unroll
            for (int n = 0; n < BTC_W / 8; n++) {
                u32 b[2];
                ldsm2(b, Ts + (wo + n * 8 + (fr & 7)) * BTC_LD + (fr >> 3) * 8);
                float c[4] = {0.f, 0.f, 0.f, 0.f};
                mma16816(c, ar, b);
                const int col = n * 8 + 2 * (lane & 3);
                Bm[(lane >> 2) * BTC_W + col] = c[0];
                Bm[(lane >> 2) * BTC_W + col + 1] = c[1];
                Bm[((lane >> 2) + 8) * BTC_W + col] = c[2];
                Bm[((lane >> 2) + 8) * BTC_W + col + 1] = c[3];
            }
            __syncwarp();
        }
        /* bias, mask, online softmax (base 2) */
        float mxa = NEG_INF, mxb = NEG_INF;
#pragma unroll
        for (int n = 0; n < BK / 8; n++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const bool up = e < 2;
                const long long kp = kb + n * 8 + 2 * (lane & 3) + (e & 1);
                const long long qp = up ? pa : pb;
                const bool ok = (up ? va : vb) && kp < kend && kp <= qp && (A.window <= 0 || qp - kp < A.window);
                float s = S[n][e];
                if (BTC && ok && A.btab) {
                    s += Bm[((lane >> 2) + (up ? 0 : 8)) * BTC_W + (int)(qp - kp - dw0)];
                } else if (ok && A.btab) {
                    long long d = qp - kp;
                    if (d > A.bn - 1) d = A.bn - 1;
                    const float4* tb4 = (const float4*)(A.btab + d * 16);
                    const float* R = up ? Ra : Rb;
                    float acc = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float4 tv = tb4[j];
                        acc += tv.x * R[4 * j] + tv.y * R[4 * j + 1] + tv.z * R[4 * j + 2] + tv.w * R[4 * j + 3];
                    }
                    s += acc;
                }
                s = ok ? s : NEG_INF;
                S[n][e] = s;
                if (up) mxa = fmaxf(mxa, s); else mxb = fmaxf(mxb, s);
            }
        }
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 1));
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 2));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 1));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 2));
        const float na = fmaxf(ma, mxa), nb = fmaxf(mb, mxb);
        /* a row with no visible key yet keeps max -inf: its factors are 1 and its p are 0 */
        const float aa = na == NEG_INF ? 1.f : exp2f(ma - na), ab = nb == NEG_INF ? 1.f : exp2f(mb - nb);
        const float sa_ = na == NEG_INF ? 0.f : na, sb_ = nb == NEG_INF ? 0.f : nb;
        ma = na;
        mb = nb;
        float suma = 0.f, sumb = 0.f;
        u32 P[BK / 8][2];
#pragma unroll
        for (int n = 0; n < BK / 8; n++) {
            const float p0 = exp2f(S[n][0] - sa_), p1 = exp2f(S[n][1] - sa_);
            const float p2 = exp2f(S[n][2] - sb_), p3 = exp2f(S[n][3] - sb_);
            suma += p0 + p1;
            sumb += p2 + p3;
            P[n][0] = pk2(p0, p1);
            P[n][1] = pk2(p2, p3);
        }
        la = la * aa + suma;
        lb = lb * ab + sumb;
#pragma unroll
        for (int i = 0; i < D / 8; i++) {
            O[i][0] *= aa; O[i][1] *= aa; O[i][2] *= ab; O[i][3] *= ab;
        }
        /* O += P V */
#pragma unroll
        for (int kk = 0; kk < BK / 16; kk++) {
            const u32 a[4] = {P[2 * kk][0], P[2 * kk][1], P[2 * kk + 1][0], P[2 * kk + 1][1]};
#pragma unroll
            for (int i = 0; i < D / 8; i++) {
                u32 b[2];
                ldsm2t(b, Vs + (kk * 16 + fr) * LD + i * 8);
                mma16816(O[i], a, b);
            }
        }
    }
    /* row sums over the quad, the sink, normalise, gate, store */
    la += __shfl_xor_sync(0xffffffffu, la, 1);
    la += __shfl_xor_sync(0xffffffffu, la, 2);
    lb += __shfl_xor_sync(0xffffffffu, lb, 1);
    lb += __shfl_xor_sync(0xffffffffu, lb, 2);
#pragma unroll
    for (int half = 0; half < 2; half++) {
        const bool v = half ? vb : va;
        if (!v) continue;
        const int r = half ? rb : ra, t = t0 + r / G, h = hk * G + r % G;
        float m = half ? mb : ma, l = half ? lb : la, f = 1.f;
        if (A.sink) {
            const float s = A.sink[t * A.sst + h * A.ssh] * LOG2E;
            const float mf = fmaxf(m, s);
            f = exp2f(m - mf);
            l = l * f + exp2f(s - mf);
        }
        const float inv = l > 0.f ? f / l : 0.f;
        float* orow = A.o + t * A.ost + h * A.osh;
        const float* g = A.gate ? A.gate + t * A.gst + (long long)h * D : 0;
#pragma unroll
        for (int i = 0; i < D / 8; i++) {
            const int c = i * 8 + 2 * (lane & 3);
            float x0 = O[i][2 * half] * inv, x1 = O[i][2 * half + 1] * inv;
            if (g) {
                x0 *= 1.f / (1.f + __expf(-g[c]));
                x1 *= 1.f / (1.f + __expf(-g[c + 1]));
            }
            *(float2*)(orow + c) = make_float2(x0, x1);
        }
    }
}

#define FA_KERNEL(NAME, D, BK, KF32)                                                                             \
    extern "C" __global__ void __launch_bounds__(128) NAME(FaArgs a) {                                           \
        extern __shared__ __align__(16) u16 pf_sm[];                                                             \
        fa_body<D, BK, KF32, false>(a, pf_sm);                                                                   \
    }
FA_KERNEL(k_fa_h64, 64, 64, false)
FA_KERNEL(k_fa_h128, 128, 64, false)
FA_KERNEL(k_fa_h256, 256, 32, false)
FA_KERNEL(k_fa_f64, 64, 64, true)
FA_KERNEL(k_fa_f128, 128, 64, true)
FA_KERNEL(k_fa_f256, 256, 32, true)
/* the bias-on-tensor-cores variants (sm_80+: with the band tiles they need more than 64 KB of shared memory) */
#define FAB_KERNEL(NAME, D, BK, KF32)                                                                            \
    extern "C" __global__ void __launch_bounds__(128) NAME(FaArgs a) {                                           \
        extern __shared__ __align__(16) u16 pf_sm[];                                                             \
        fa_body<D, BK, KF32, true>(a, pf_sm);                                                                    \
    }
FAB_KERNEL(k_fa_bh64, 64, 64, false)
FAB_KERNEL(k_fa_bh128, 128, 64, false)
FAB_KERNEL(k_fa_bf64, 64, 64, true)
FAB_KERNEL(k_fa_bf128, 128, 64, true)
/* fp16 K/V with the next tile's K / V loaded by cp.async during this tile (sm_80+); with the bias band, 32-key tiles
   so both stages and the band fit in shared memory */
#define FAD_KERNEL(NAME, D, BK, BTC)                                                                             \
    extern "C" __global__ void __launch_bounds__(128) NAME(FaArgs a) {                                           \
        extern __shared__ __align__(16) u16 pf_sm[];                                                             \
        fa_body<D, BK, false, BTC, 2>(a, pf_sm);                                                                 \
    }
FAD_KERNEL(k_fa_dh64, 64, 64, false)
FAD_KERNEL(k_fa_dh128, 128, 64, false)
FAD_KERNEL(k_fa_dbh64, 64, 32, true)
FAD_KERNEL(k_fa_dbh128, 128, 32, true)
#else
/* AMD (hipRTC through kindi/qx_gpu.py's _HipDriver, PF_HIP): the tiled causal prompt
   attention of k_fa_* on RDNA3 / RDNA4 WMMA (v_wmma_f32_16x16x16_f16, wave32). Same arguments, rows, masks, online
   softmax (base 2), sink and gate as the CUDA kernel; the products are taken transposed so that a lane owns one
   query row:
     S^T (16 keys x 16 queries) = K (16 keys x 16 dims) . Q^T,   O^T (16 dims x 16 queries) += V^T . P^T.
   WMMA operands (wave32), lane l, c = l & 15, hi = l >> 4 (from the RDNA3 / RDNA4 ISA descriptions):
   - gfx11: A row c and B column c hold all 16 k values (lanes 16-31 repeat lanes 0-15); result element i is row
     2i + hi, column c.
   - gfx12: A row c and B column c hold k values 8 hi .. 8 hi + 7; result element i is row i + 8 hi, column c.
   So a lane's S^T elements are 8 keys of query c: its row maximum and sum need one exchange with lane l ^ 16. For
   P^T as the B operand, gfx12 already holds the right 8 keys; gfx11 takes the other 8 from lane l ^ 16.
   Shared memory: Q rows [64][D + 8], the key tile [BK][D + 8], the value tile transposed [D][BK + 8] (fp16). AMD
   allows 64 KB a block and 256 registers a lane: BK is 64 for D = 64, 32 for D = 128 and 16 for D = 256 (FA_BK_* below; pf_core.py has the same). */

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||                   \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define PF_WM 11
#define PF_KROW(i, hi) (2 * (i) + (hi))
#elif defined(__gfx1200__) || defined(__gfx1201__)
#define PF_WM 12
#define PF_KROW(i, hi) ((i) + 8 * (hi))
#else
#define PF_WM 0
#define PF_KROW(i, hi) (i)
#endif
#ifndef FA_BK_64
#define FA_BK_64 64
#endif
#ifndef FA_BK_128
#define FA_BK_128 32
#endif
#ifndef FA_BK_256
#define FA_BK_256 16
#endif

typedef _Float16 h16;
typedef _Float16 hv8 __attribute__((ext_vector_type(8)));
typedef _Float16 hv16 __attribute__((ext_vector_type(16)));
typedef float fv8 __attribute__((ext_vector_type(8)));
#define NEG_INF (-__builtin_inff())

#if PF_WM == 11
typedef hv16 wop;                                     /* one WMMA operand: 16 halves (gfx11) or 8 (gfx12) */
static __device__ __forceinline__ wop ldop(const h16* p, int hi) {   /* p: the 16 k values of this lane's row */
    const hv8 a = *(const hv8*)p, b = *(const hv8*)(p + 8);
    return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
static __device__ __forceinline__ fv8 wmma(wop a, wop b, fv8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
#elif PF_WM == 12
typedef hv8 wop;
static __device__ __forceinline__ wop ldop(const h16* p, int hi) { return *(const hv8*)(p + 8 * hi); }
static __device__ __forceinline__ fv8 wmma(wop a, wop b, fv8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
#endif

static __device__ __forceinline__ u32 hbits2(h16 a, h16 b) {
    return (u32)__builtin_bit_cast(u16, a) | ((u32)__builtin_bit_cast(u16, b) << 16);
}

template <int D, int BK, bool KF32>
static __device__ __forceinline__ void fa_body_wm(const FaArgs& A, h16* sm) {
#if PF_WM
    constexpr int LD = D + 8, LV = BK + 8;
    h16* Qs = sm;                                     /* [PF_ROWS][LD] */
    h16* Ks = Qs + PF_ROWS * LD;                      /* [BK][LD] */
    h16* Vt = Ks + BK * LD;                           /* [D][LV]: the value tile transposed */
    const int G = A.Hq / A.Hkv, TPB = PF_ROWS / G, NR = TPB * G;
    const int hk = blockIdx.y, t0 = blockIdx.x * TPB;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, c = lane & 15, hi = lane >> 4;
    const float qs = A.scale * LOG2E;

    for (int i = tid; i < PF_ROWS * (D / 4); i += 32 * PF_WARPS) {
        const int r = i / (D / 4), cc = (i % (D / 4)) * 4;
        const int t = t0 + r / G, h = hk * G + r % G;
        float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < NR && t < A.T) x = *(const float4*)(A.q + t * A.qst + h * A.qsh + cc);
        h16* dst = Qs + r * LD + cc;
        dst[0] = (h16)(x.x * qs); dst[1] = (h16)(x.y * qs); dst[2] = (h16)(x.z * qs); dst[3] = (h16)(x.w * qs);
    }

    /* this lane's query row */
    const int rq = w * 16 + c, tq = t0 + rq / G, hq = hk * G + rq % G;
    const bool vq = rq < NR && tq < A.T;
    const long long pq = A.pos0 + tq;
    const bool wlive = w * 16 < NR && t0 + (w * 16) / G < A.T;
    float Rq[16];
    if (A.btab)
        for (int j = 0; j < 16; j++) Rq[j] = vq ? A.br[tq * A.brst + hq * A.brsh + j] * LOG2E : 0.f;
    fv8 O[D / 16];
    for (int i = 0; i < D / 16; i++) O[i] = (fv8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = NEG_INF, l = 0.f;                       /* m: the row maximum (the same in both lanes of the row);
                                                         l: this lane's part of the row sum */

    const int tlast = min(A.T, t0 + TPB) - 1;
    const long long qmin = A.pos0 + t0, qmax = A.pos0 + tlast;
    long long kbeg = A.window > 0 ? qmin - A.window + 1 : 0;
    if (kbeg < 0) kbeg = 0;
    const long long kend = qmax + 1;

    for (long long kb = kbeg; kb < kend; kb += BK) {
        __syncthreads();
        for (int i = tid; i < BK * (D / 8); i += 32 * PF_WARPS) {
            const int j = i / (D / 8), cc = (i % (D / 8)) * 8;
            const long long p = kb + j;
            hv8 kk = (hv8){0, 0, 0, 0, 0, 0, 0, 0}, vv = kk;
            if (p < kend) {
                const long long s = A.cap > 0 ? p % A.cap : p;
                const long long off = s * A.kst + hk * A.ksh + cc;
                if (KF32) {
                    const float4* kp = (const float4*)((const float*)A.k + off);
                    const float4* vp = (const float4*)((const float*)A.v + off);
                    const float4 k0 = kp[0], k1 = kp[1], v0 = vp[0], v1 = vp[1];
                    kk = (hv8){(h16)k0.x, (h16)k0.y, (h16)k0.z, (h16)k0.w, (h16)k1.x, (h16)k1.y, (h16)k1.z, (h16)k1.w};
                    vv = (hv8){(h16)v0.x, (h16)v0.y, (h16)v0.z, (h16)v0.w, (h16)v1.x, (h16)v1.y, (h16)v1.z, (h16)v1.w};
                } else {
                    kk = *(const hv8*)((const h16*)A.k + off);
                    vv = *(const hv8*)((const h16*)A.v + off);
                }
            }
            *(hv8*)(Ks + j * LD + cc) = kk;
#pragma unroll
            for (int e = 0; e < 8; e++) Vt[(cc + e) * LV + j] = vv[e];
        }
        __syncthreads();
        if (!wlive) continue;                         /* warp-uniform */
        /* S^T: element i of S[n] is key kb + 16 n + PF_KROW(i, hi), query row rq */
        fv8 S[BK / 16];
#pragma unroll
        for (int n = 0; n < BK / 16; n++) S[n] = (fv8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < D / 16; ks++) {
            const wop b = ldop(Qs + rq * LD + ks * 16, hi);
#pragma unroll
            for (int n = 0; n < BK / 16; n++) S[n] = wmma(ldop(Ks + (n * 16 + c) * LD + ks * 16, hi), b, S[n]);
        }
        float mx = NEG_INF;
#pragma unroll
        for (int n = 0; n < BK / 16; n++) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const long long kp = kb + n * 16 + PF_KROW(i, hi);
                const bool ok = vq && kp < kend && kp <= pq && (A.window <= 0 || pq - kp < A.window);
                float s = S[n][i];
                if (ok && A.btab) {
                    long long d = pq - kp;
                    if (d > A.bn - 1) d = A.bn - 1;
                    const float4* tb4 = (const float4*)(A.btab + d * 16);
                    float acc = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const float4 tv = tb4[j];
                        acc += tv.x * Rq[4 * j] + tv.y * Rq[4 * j + 1] + tv.z * Rq[4 * j + 2] + tv.w * Rq[4 * j + 3];
                    }
                    s += acc;
                }
                s = ok ? s : NEG_INF;
                S[n][i] = s;
                mx = fmaxf(mx, s);
            }
        }
        mx = fmaxf(mx, __shfl_xor(mx, 16));
        const float nm = fmaxf(m, mx);
        const float al = nm == NEG_INF ? 1.f : exp2f(m - nm), sub = nm == NEG_INF ? 0.f : nm;
        m = nm;
        float sum = 0.f;
        h16 P[BK / 16][8];
#pragma unroll
        for (int n = 0; n < BK / 16; n++)
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const float p = exp2f(S[n][i] - sub);
                sum += p;
                P[n][i] = (h16)p;
            }
        l = l * al + sum;
#pragma unroll
        for (int i = 0; i < D / 16; i++) O[i] *= al;
        /* O^T += V^T P^T over the tile's keys, 16 at a time */
#pragma unroll
        for (int kk = 0; kk < BK / 16; kk++) {
#if PF_WM == 11
            /* this lane has keys 2i + hi; lane l ^ 16 has keys 2i + 1 - hi */
            u32 mine[4], oth[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                mine[j] = hbits2(P[kk][2 * j], P[kk][2 * j + 1]);
                oth[j] = (u32)__shfl_xor((int)mine[j], 16);
            }
            hv16 b;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const h16 o0 = __builtin_bit_cast(h16, (u16)(oth[j] & 0xffff));
                const h16 o1 = __builtin_bit_cast(h16, (u16)(oth[j] >> 16));
                /* key 2i + hi = mine[i], key 2i + 1 - hi = other[i], i = 2j, 2j + 1 */
                const h16 m0 = P[kk][2 * j], m1 = P[kk][2 * j + 1];
                b[4 * j] = hi ? o0 : m0;
                b[4 * j + 1] = hi ? m0 : o0;
                b[4 * j + 2] = hi ? o1 : m1;
                b[4 * j + 3] = hi ? m1 : o1;
            }
#else
            const hv8 b = (hv8){P[kk][0], P[kk][1], P[kk][2], P[kk][3], P[kk][4], P[kk][5], P[kk][6], P[kk][7]};
#endif
#pragma unroll
            for (int i = 0; i < D / 16; i++) O[i] = wmma(ldop(Vt + (i * 16 + c) * LV + kk * 16, hi), b, O[i]);
        }
    }
    l += __shfl_xor(l, 16);
    if (!vq) return;
    float f = 1.f;
    if (A.sink) {
        const float s = A.sink[tq * A.sst + hq * A.ssh] * LOG2E;
        const float mf = fmaxf(m, s);
        f = exp2f(m - mf);
        l = l * f + exp2f(s - mf);
    }
    const float inv = l > 0.f ? f / l : 0.f;
    float* orow = A.o + tq * A.ost + hq * A.osh;
    const float* g = A.gate ? A.gate + tq * A.gst + (long long)hq * D : 0;
#pragma unroll
    for (int i = 0; i < D / 16; i++)
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int d = i * 16 + PF_KROW(e, hi);
            float x = O[i][e] * inv;
            if (g) x *= 1.f / (1.f + __expf(-g[d]));
            orow[d] = x;
        }
#endif
}

#define FA_KERNEL(NAME, D, BK, KF32)                                                                             \
    extern "C" __global__ void __launch_bounds__(128) NAME(FaArgs a) {                                           \
        extern __shared__ __attribute__((aligned(16))) h16 pf_sm[];                                              \
        fa_body_wm<D, BK, KF32>(a, pf_sm);                                                                       \
    }
FA_KERNEL(k_fa_h64, 64, FA_BK_64, false)
FA_KERNEL(k_fa_h128, 128, FA_BK_128, false)
FA_KERNEL(k_fa_h256, 256, FA_BK_256, false)
FA_KERNEL(k_fa_f64, 64, FA_BK_64, true)
FA_KERNEL(k_fa_f128, 128, FA_BK_128, true)
FA_KERNEL(k_fa_f256, 256, FA_BK_256, true)

/* ---------------------------------------------------------------- the prompt's gated delta rule in chunks (AMD)
   k_gdn_chunk: the same recurrence as qx_gpu.cu's k_gdn (per token: S = e^g S; d = beta (v - S^T k); S += k d^T;
   o = S^T q; V head h reads q/k head h % nk), in the chunked form described in the Gated DeltaNet paper: per chunk of
   GC tokens with cumulative log-decay gamma (gamma_i = g_0 + .. + g_i, decreasing, so every e^(gamma_i - gamma_j),
   j <= i, is at most 1 and nothing above the diagonal is ever exponentiated)
     A[i][j] = beta_i e^(gamma_i - gamma_j) k_i . k_j  (j < i),   rhs_i = beta_i (v_i - e^gamma_i S0^T k_i),
     (I + A) D = rhs  (forward substitution),
     o_i = e^gamma_i S0^T q_i + sum_{j <= i} e^(gamma_i - gamma_j) (q_i . k_j) D_j,
     S = e^gamma_last S0 + sum_j e^(gamma_last - gamma_j) k_j D_j^T.
   All in fp32 on the vector units (no fp16 operands). One launch per layer call: block (h, s) keeps the 128 x 32
   state slice s of V head h in shared memory and walks the chunks in order; 256 threads. dk = dv = 128. */
#define GC 32                                         /* tokens a chunk */
#define GS 32                                         /* state columns a block */
#define GKL 132                                       /* row stride of the K and Q tiles (floats) */
extern "C" __global__ void __launch_bounds__(256) k_gdn_chunk(int T, int nk, int nv, const float* q, const float* k,
        const float* v, const float* g, const float* beta, float* S, float* out) {
    __shared__ float Ks[GC][GKL], Qs[GC][GKL], Ss[128][GS], Am[GC][GC + 1], Pm[GC][GC + 1], Dm[GC][GS + 4];
    __shared__ float gam[GC], bet[GC];
    const int h = blockIdx.x, s0 = blockIdx.y * GS, kh = h % nk, tid = threadIdx.x;
    float* Sh = S + (size_t)h * 128 * 128;
    for (int e = tid; e < 128 * GS; e += 256) Ss[e / GS][e % GS] = Sh[(e / GS) * 128 + s0 + e % GS];
    const int ti = tid >> 3, cg = tid & 7;            /* steps a, d: token row ti, columns / keys of group cg */
    const int sd = tid >> 1, sc = (tid & 1) * 16;     /* state update: row sd, columns sc .. sc + 15 */
    for (int t0 = 0; t0 < T; t0 += GC) {
        const int n = min(GC, T - t0);
        __syncthreads();                              /* the previous chunk's tiles are consumed */
        for (int e = tid; e < GC * 32; e += 256) {
            const int r = e >> 5, c4 = (e & 31) * 4;
            float4 kk = make_float4(0.f, 0.f, 0.f, 0.f), qq = kk;
            if (r < n) {
                const size_t o = ((size_t)(t0 + r) * nk + kh) * 128 + c4;
                kk = *(const float4*)(k + o);
                qq = *(const float4*)(q + o);
            }
            *(float4*)&Ks[r][c4] = kk;
            *(float4*)&Qs[r][c4] = qq;
        }
        if (tid < 32) {                               /* g and beta loaded in parallel (one dependent load a row */
            gam[tid] = tid < n ? g[(size_t)(t0 + tid) * nv + h] : 0.f;          /* from one lane was slow) */
            bet[tid] = tid < n ? beta[(size_t)(t0 + tid) * nv + h] : 0.f;
        }
        __syncthreads();
        if (tid == 0) {                               /* gamma: the in-order prefix sum */
            float a = 0.f;
            for (int r = 0; r < GC; r++) {
                a += gam[r];
                gam[r] = a;
            }
        }
        __syncthreads();
        /* a: A and P rows of token ti (keys cg, cg + 8, ..), and S0^T k, S0^T q for columns 4 cg .. 4 cg + 3 */
        const float gi = gam[ti], bi = bet[ti], egi = expf(gi);
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int j = cg + 8 * m;
            float dk_ = 0.f, dq = 0.f;
            if (j <= ti) {
                for (int d = 0; d < 128; d++) {
                    const float kj = Ks[j][d];
                    dk_ += Ks[ti][d] * kj;
                    dq += Qs[ti][d] * kj;
                }
            }
            const float dec = j <= ti ? expf(gi - gam[j]) : 0.f;
            Am[ti][j] = j < ti ? bi * dec * dk_ : 0.f;
            Pm[ti][j] = dec * dq;
        }
        float ks[4] = {0.f, 0.f, 0.f, 0.f}, qs[4] = {0.f, 0.f, 0.f, 0.f};
        for (int d = 0; d < 128; d++) {
            const float4 sv = *(const float4*)&Ss[d][4 * cg];
            const float kd = Ks[ti][d], qd = Qs[ti][d];
            ks[0] += kd * sv.x; ks[1] += kd * sv.y; ks[2] += kd * sv.z; ks[3] += kd * sv.w;
            qs[0] += qd * sv.x; qs[1] += qd * sv.y; qs[2] += qd * sv.z; qs[3] += qd * sv.w;
        }
#pragma unroll
        for (int c = 0; c < 4; c++) {
            const float vv = ti < n ? v[((size_t)(t0 + ti) * nv + h) * 128 + s0 + 4 * cg + c] : 0.f;
            Dm[ti][4 * cg + c] = bi * (vv - egi * ks[c]);
        }
        __syncthreads();
        /* b: (I + A) D = rhs, one column a lane (wave 0), rows in order */
        if (tid < GS) {
            float x[GC];
#pragma unroll
            for (int i = 0; i < GC; i++) {
                float r = Dm[i][tid];
#pragma unroll
                for (int j = 0; j < i; j++) r -= Am[i][j] * x[j];
                x[i] = r;
                Dm[i][tid] = r;
            }
        }
        __syncthreads();
        /* c: outputs of token ti, columns 4 cg ..; and the state rows sd, columns sc .. (old S read only above) */
        if (ti < n) {
            float o[4] = {egi * qs[0], egi * qs[1], egi * qs[2], egi * qs[3]};
            for (int j = 0; j <= ti; j++) {
                const float p = Pm[ti][j];
                const float4 dj = *(const float4*)&Dm[j][4 * cg];
                o[0] += p * dj.x; o[1] += p * dj.y; o[2] += p * dj.z; o[3] += p * dj.w;
            }
            *(float4*)(out + ((size_t)(t0 + ti) * nv + h) * 128 + s0 + 4 * cg) = make_float4(o[0], o[1], o[2], o[3]);
        }
        {
            const float gl = gam[GC - 1], el = expf(gl);
            float acc[16];
#pragma unroll
            for (int c = 0; c < 16; c++) acc[c] = el * Ss[sd][sc + c];
            for (int j = 0; j < n; j++) {
                const float w = Ks[j][sd] * expf(gl - gam[j]);
#pragma unroll
                for (int c = 0; c < 16; c++) acc[c] += w * Dm[j][sc + c];
            }
#pragma unroll
            for (int c = 0; c < 16; c++) Ss[sd][sc + c] = acc[c];      /* only this thread reads these (here) */
        }
    }
    __syncthreads();
    for (int e = tid; e < 128 * GS; e += 256) Sh[(e / GS) * 128 + s0 + e % GS] = Ss[e / GS][e % GS];
}

/* ---------------------------------------------------------------- the gated delta rule in two passes (AMD, q4-amdpf)
   k_gdn_chunk's chunked recurrence (chunks of GC = 32, fp32), with the work that does not need the carried state
   moved out of the serial walk (the WY form of the Gated DeltaNet paper). Per chunk and V head, independently of the
   state (k_gdn_wy, grid (chunks, nv): every chunk at once):
     (I + A) W = beta e^gamma K,   (I + A) U = beta V   (forward substitution, a thread a column),
     P[i][j] = e^(gamma_i - gamma_j) q_i . k_j (j <= i),  and gamma itself;
   so k_gdn_chunk's rhs solve becomes D = U - W S0 (linear in the rhs). Then the walk over the chunks in order
   (k_gdn_wys, grid (nv, 128 / GS): the state slice in shared memory):
     D = U - W S0,   o_i = e^gamma_i q_i S0 + sum_{j <= i} P[i][j] D_j,   S = e^gamma_last S0 + sum_j e^(gamma_last -
     gamma_j) k_j D_j^T.
   The same sums as k_gdn_chunk up to their order. Scratch per call: W, U [chunks][nv][GC][128], P [chunks][nv][GC][GC],
   gamma [chunks][nv][GC] (fp32). */
#define WG_S 132                                      /* row stride of the 32 x 128 tiles (floats) */
extern "C" __global__ void __launch_bounds__(256) k_gdn_wy(int T, int nk, int nv, const float* q, const float* k,
        const float* v, const float* g, const float* beta, float* Wo, float* Uo, float* Po, float* Go) {
    __shared__ float Ks[GC][WG_S], Qs[GC][WG_S], Am[GC][GC + 1];
    __shared__ float gam[GC], bet[GC], ebe[GC];
    const int c = blockIdx.x, h = blockIdx.y, kh = h % nk, tid = threadIdx.x, t0 = c * GC;
    const int n = min(GC, T - t0);
    for (int e = tid; e < GC * 32; e += 256) {
        const int r = e >> 5, c4 = (e & 31) * 4;
        float4 kk = make_float4(0.f, 0.f, 0.f, 0.f), qq = kk;
        if (r < n) {
            const size_t o = ((size_t)(t0 + r) * nk + kh) * 128 + c4;
            kk = *(const float4*)(k + o);
            qq = *(const float4*)(q + o);
        }
        *(float4*)&Ks[r][c4] = kk;
        *(float4*)&Qs[r][c4] = qq;
    }
    if (tid < GC) {                                   /* g and beta in parallel (one dependent load a row was slow) */
        gam[tid] = tid < n ? g[(size_t)(t0 + tid) * nv + h] : 0.f;
        bet[tid] = tid < n ? beta[(size_t)(t0 + tid) * nv + h] : 0.f;
    }
    __syncthreads();
    if (tid == 0) {                                   /* gamma: the in-order prefix sum of k_gdn_chunk */
        float a = 0.f;
        for (int r = 0; r < GC; r++) {
            a += gam[r];
            gam[r] = a;
        }
    }
    __syncthreads();
    if (tid < GC) ebe[tid] = tid < n ? bet[tid] * expf(gam[tid]) : 0.f;
    const size_t cb = (size_t)c * nv + h;             /* this (chunk, head)'s scratch rows */
    if (tid < GC) Go[cb * GC + tid] = gam[tid];
#ifndef WY_NOAP
    {   /* A and P rows of token ti (keys cg, cg + 8, ..) */
        const int ti = tid >> 3, cg = tid & 7;
        const float gi = gam[ti], bi = bet[ti];
#pragma unroll 1
        for (int m = 0; m < 4; m++) {
            const int j = cg + 8 * m;
            float dk_ = 0.f, dq = 0.f;
            if (j <= ti) {
#pragma unroll 4
                for (int d = 0; d < 128; d++) {
                    const float kj = Ks[j][d];
                    dk_ = fmaf(Ks[ti][d], kj, dk_);
                    dq = fmaf(Qs[ti][d], kj, dq);
                }
            }
            const float dec = j <= ti ? expf(gi - gam[j]) : 0.f;
            Am[ti][j] = j < ti ? bi * dec * dk_ : 0.f;
            Po[(cb * GC + ti) * GC + j] = dec * dq;
        }
    }
#endif
    __syncthreads();
#ifndef WY_NOSOLVE
    {   /* (I + A) X = R, one column a thread: columns 0-127 of W (R = beta e^gamma k), 128-255 of U (R = beta v);
           R first (its loads together), then the substitution in place */
        const int col = tid & 127;
        const bool isw = tid < 128;
        float x[GC];
        if (isw) {
#pragma unroll
            for (int i = 0; i < GC; i++) x[i] = ebe[i] * Ks[i][col];
        } else {
#pragma unroll
            for (int i = 0; i < GC; i++) x[i] = i < n ? bet[i] * v[((size_t)(t0 + i) * nv + h) * 128 + col] : 0.f;
        }
#pragma unroll
        for (int i = 1; i < GC; i++) {
            float r = x[i];
            const float* ar = &Am[i][0];
#pragma unroll
            for (int j = 0; j < i; j++) r = fmaf(-ar[j], x[j], r);
            x[i] = r;
        }
        float* o = (isw ? Wo : Uo) + cb * GC * 128 + col;
#pragma unroll
        for (int i = 0; i < GC; i++) o[(size_t)i * 128] = x[i];
    }
#endif
}
extern "C" __global__ void __launch_bounds__(256) k_gdn_wys(int T, int nk, int nv, const float* q, const float* k,
        const float* Wi, const float* Ui, const float* Pi, const float* Gi, float* S, float* out) {
    __shared__ float B1[GC][WG_S], B2[GC][WG_S], Ss[128][GS], Dm[GC][GS + 4], Pm[GC][GC + 1];
    __shared__ float gam[GC], dcy[GC];
    const int h = blockIdx.x, s0 = blockIdx.y * GS, kh = h % nk, tid = threadIdx.x;
    float* Sh = S + (size_t)h * 128 * 128;
    for (int e = tid; e < 128 * GS; e += 256) Ss[e / GS][e % GS] = Sh[(e / GS) * 128 + s0 + e % GS];
    const int ti = tid >> 3, cg = tid & 7;            /* D, o: token row ti, columns 4 cg .. 4 cg + 3 */
    const int sd = tid >> 1, sc = (tid & 1) * 16;     /* state update: row sd, columns sc .. sc + 15 */
    const int nch = (T + GC - 1) / GC;
    /* the next chunk's tiles in registers (loaded during this chunk's products): W, q, k rows e >> 5 of e = tid +
       256 i, P (4 values a thread), U (this thread's 4), gamma */
    float4 rw[4], rq[4], rk[4], ru;
    float rp[4], rg;
    auto fetch = [&](int c) {
        const int t0 = c * GC, n = min(GC, T - t0);
        const size_t cb = (size_t)c * nv + h;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int e = tid + 256 * i, r = e >> 5, c4 = (e & 31) * 4;
            rw[i] = *(const float4*)(Wi + (cb * GC + r) * 128 + c4);
            const bool ok = r < n;
            rq[i] = ok ? *(const float4*)(q + ((size_t)(t0 + r) * nk + kh) * 128 + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
            rk[i] = ok ? *(const float4*)(k + ((size_t)(t0 + r) * nk + kh) * 128 + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
            rp[i] = Pi[cb * GC * GC + e];
        }
        ru = *(const float4*)(Ui + (cb * GC + ti) * 128 + s0 + 4 * cg);
        rg = tid < GC ? Gi[cb * GC + tid] : 0.f;
    };
    fetch(0);
    for (int c = 0; c < nch; c++) {
        const int t0 = c * GC, n = min(GC, T - t0);
        __syncthreads();                              /* the previous chunk's tiles are consumed */
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int e = tid + 256 * i, r = e >> 5, c4 = (e & 31) * 4;
            *(float4*)&B1[r][c4] = rw[i];
            *(float4*)&B2[r][c4] = rq[i];
            Pm[e >> 5][e & 31] = rp[i];
        }
        const float4 u = ru;
        float4 kreg[4] = {rk[0], rk[1], rk[2], rk[3]};
        if (tid < GC) gam[tid] = rg;
        __syncthreads();
        if (tid < GC) dcy[tid] = expf(gam[GC - 1] - gam[tid]);  /* the state update's decays, once a chunk */
        if (c + 1 < nch) fetch(c + 1);                /* in flight during the products below */
        float ws[4] = {0.f, 0.f, 0.f, 0.f}, qs[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int d = 0; d < 128; d++) {
            const float4 sv = *(const float4*)&Ss[d][4 * cg];
            const float wd = B1[ti][d], qd = B2[ti][d];
            ws[0] = fmaf(wd, sv.x, ws[0]); ws[1] = fmaf(wd, sv.y, ws[1]); ws[2] = fmaf(wd, sv.z, ws[2]); ws[3] = fmaf(wd, sv.w, ws[3]);
            qs[0] = fmaf(qd, sv.x, qs[0]); qs[1] = fmaf(qd, sv.y, qs[1]); qs[2] = fmaf(qd, sv.z, qs[2]); qs[3] = fmaf(qd, sv.w, qs[3]);
        }
        Dm[ti][4 * cg] = u.x - ws[0]; Dm[ti][4 * cg + 1] = u.y - ws[1];
        Dm[ti][4 * cg + 2] = u.z - ws[2]; Dm[ti][4 * cg + 3] = u.w - ws[3];
        __syncthreads();                              /* D complete; W (B1) no longer read */
#pragma unroll
        for (int i = 0; i < 4; i++) {                 /* k into B1 */
            const int e = tid + 256 * i;
            *(float4*)&B1[e >> 5][(e & 31) * 4] = kreg[i];
        }
        if (ti < n) {
            const float egi = expf(gam[ti]);
            float o[4] = {egi * qs[0], egi * qs[1], egi * qs[2], egi * qs[3]};
            for (int j = 0; j <= ti; j++) {
                const float p = Pm[ti][j];
                const float4 dj = *(const float4*)&Dm[j][4 * cg];
                o[0] = fmaf(p, dj.x, o[0]); o[1] = fmaf(p, dj.y, o[1]); o[2] = fmaf(p, dj.z, o[2]); o[3] = fmaf(p, dj.w, o[3]);
            }
            *(float4*)(out + ((size_t)(t0 + ti) * nv + h) * 128 + s0 + 4 * cg) = make_float4(o[0], o[1], o[2], o[3]);
        }
        __syncthreads();                              /* k in B1 */
        {
            const float gl = gam[GC - 1], el = expf(gl);
            float acc[16];
#pragma unroll
            for (int cc = 0; cc < 16; cc++) acc[cc] = el * Ss[sd][sc + cc];
            for (int j = 0; j < n; j++) {
                const float w = B1[j][sd] * dcy[j];
#pragma unroll
                for (int cc = 0; cc < 16; cc++) acc[cc] = fmaf(w, Dm[j][sc + cc], acc[cc]);
            }
#pragma unroll
            for (int cc = 0; cc < 16; cc++) Ss[sd][sc + cc] = acc[cc];
        }
    }
    __syncthreads();
    for (int e = tid; e < 128 * GS; e += 256) Sh[(e / GS) * 128 + s0 + e % GS] = Ss[e / GS][e % GS];
}
#endif

/* ---------------------------------------------------------------- P4: the routed pairs grouped on the card
   k_moe_sort: one block. idx[T * nsel] (expert of token t's slot s at t * nsel + s) -> the pairs grouped by expert:
   pstart[e] .. pstart[e + 1] - 1 are expert e's pairs, ptok / pslot their token and slot; tiles[maxtiles] (expert,
   first pair, end pair, 0) entries of at most bn pairs, experts in order, the rest of the list empty (0, 0, 0, 0:
   the tiled kernels return at once on them), so the tiled GEMM launches with maxtiles blocks and no host round trip.
   A pair's place inside its expert's range is not fixed (atomics), and it does not need to be: every pair's row is
   computed from its own input alone and written to its own (token, slot) row. info[0] = pairs, info[1] = tiles. */
#define MOE_MAXE 1024
extern "C" __global__ void __launch_bounds__(1024) k_moe_sort(const int* idx, int T, int nsel, int n_exp, int bn,
        int maxtiles, int* pstart, int* ptok, int* pslot, int4* tiles, int* info) {
    __shared__ int cnt[MOE_MAXE], st[MOE_MAXE + 1], tst[MOE_MAXE + 1], fill[MOE_MAXE];
    const int tid = threadIdx.x, np = T * nsel;
    for (int e = tid; e < n_exp; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int p = tid; p < np; p += blockDim.x) {
        const int e = idx[p];
        if (e >= 0 && e < n_exp) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {                                     /* n_exp <= 1024: a serial scan is a few microseconds */
        int a = 0, b = 0;
        for (int e = 0; e < n_exp; e++) {
            st[e] = a; tst[e] = b;
            a += cnt[e]; b += (cnt[e] + bn - 1) / bn;
        }
        st[n_exp] = a; tst[n_exp] = b;
        info[0] = a; info[1] = b;
    }
    __syncthreads();
    for (int e = tid; e <= n_exp; e += blockDim.x) pstart[e] = st[e];
    for (int p = tid; p < np; p += blockDim.x) {
        const int e = idx[p];
        if (e < 0 || e >= n_exp) continue;
        const int q = st[e] + atomicAdd(&fill[e], 1);
        ptok[q] = p / nsel;
        pslot[q] = p % nsel;
    }
    for (int e = tid; e < n_exp; e += blockDim.x) {
        for (int j = 0, t = tst[e]; j < cnt[e]; j += bn, t++)
            if (t < maxtiles) tiles[t] = make_int4(e, st[e] + j, st[e] + min(j + bn, cnt[e]), 0);
    }
    for (int t = tst[n_exp] + tid; t < maxtiles; t += blockDim.x) tiles[t] = make_int4(0, 0, 0, 0);
}

/* h[t][i] = silu(y[t][i]) * y[t][F + i] for a [T][2F] gate/up GEMM output (the dense FFN's SwiGLU in one pass) */
extern "C" __global__ void k_swiglu_split(const float* y, int T, int F, float* h) {
    const long long n = (long long)T * F;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const long long t = i / F, c = i % F;
        const float g = y[t * 2 * F + c], u = y[t * 2 * F + F + c];
        h[i] = g / (1.f + expf(-g)) * u;
    }
}
