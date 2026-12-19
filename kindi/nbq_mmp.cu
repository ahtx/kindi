/* nbq_mmp.cu - the prompt GEMM of nbq_mm.cu (Q4_K, repacked Q6_K) with a two-stage pipeline (appended to the nbq
   source by kindi/dense_tc.py; sm_80+ int8 tensor cores only).

   The arithmetic is nbq_gemm's, value for value: the same int8 runs in shared memory, the same m16n8k32 products from
   the magic start, the same fp32 scaling in the same order, so the output is bit-identical. What differs is the
   schedule. nbq_gemm decodes the weights of a K step (global loads, then integer work), waits at a barrier, and then
   runs the products, so a block's loads and its tensor-core work never overlap. Here the shared tiles are doubled:
   while the products of step k read one buffer, the raw weight bytes and the input tile of step k + 1 are already in
   flight to registers; they are decoded into the other buffer after the products, and one barrier a step remains.
   The input sums for the Q4_K mins come from the loaded registers (dp4a, then one shuffle) instead of a second pass
   over shared memory. Shared memory: 92 KB, one block of 256 threads a SM. */
#if NBQ_TC
#ifndef MMP_PF
#define MMP_PF 1                  /* 1: the next step's registers are fetched before the products (0: after them) */
#endif
#ifndef MMP_UNROLL
#define MMP_UNROLL 1
#endif
#define MMP_PRAGMA(x) _Pragma(#x)
#define MMP_PRAGMA2(x) MMP_PRAGMA(unroll x)
#define MMP_SMEM (2 * (2 * 128 * GLD + 128 * 8 * 4 + 3 * 128 * 4 * 4))

struct MmpRaw { uint4 a, b, c, e; u32 x0, x1, x2, x3; };

/* the raw bytes of run `sub` of block blk of the matrix (Q4_K: d/dmin, the 12 scale bytes, the 32 nibble bytes that
   hold this run; Q6_K: its 32 low-nibble bytes, 32 high-bit bytes, two int8 scales and d) */
template <int T>
__device__ __forceinline__ void mmp_ld(const u8* w, const __half* wd, size_t blk, int sub, MmpRaw& r) {
    const u8* b = w + blk * BT<T>::B;
    if (T == T_Q4K) {
        r.x0 = nbq_ld32(b); r.x1 = nbq_ld32(b + 4); r.x2 = nbq_ld32(b + 8); r.x3 = nbq_ld32(b + 12);
        const uint4* q = reinterpret_cast<const uint4*>(b + 16 + 32 * (sub >> 1));
        r.a = q[0]; r.b = q[1];
    } else {
        const int h = sub >> 2, j = sub & 3;
        const uint4* l = reinterpret_cast<const uint4*>(b + 64 * h + 32 * (j & 1));
        const uint4* q = reinterpret_cast<const uint4*>(b + 128 + 32 * h);
        r.a = l[0]; r.b = l[1]; r.c = q[0]; r.e = q[1];
        r.x0 = *reinterpret_cast<const unsigned short*>(b + 192 + 8 * h + 2 * j);
        r.x1 = __half_as_ushort(wd[blk]);
    }
}

__device__ __forceinline__ u32 mmp_w(const uint4& a, const uint4& b, int k) {
    const uint4& s = k < 4 ? a : b;
    const int i = k & 3;
    return i == 0 ? s.x : i == 1 ? s.y : i == 2 ? s.z : s.w;
}

/* nbq_run<T> from the raw registers: the same values, scales and minimum */
template <int T>
__device__ __forceinline__ void mmp_dec(const MmpRaw& r, int sub, int v[8], float& s0, float& s1, float& mn) {
    if (T == T_Q4K) {
        const float d = __half2float(__ushort_as_half((unsigned short)(r.x0 & 0xffffu)));
        const float dm = __half2float(__ushort_as_half((unsigned short)(r.x0 >> 16)));
        const int k = sub & 3, u = sub >> 2, bs = 8 * k;
        const unsigned x = (r.x1 >> bs) & 255u, y = (r.x2 >> bs) & 255u, z = (r.x3 >> bs) & 255u, sh2 = 2 * u;
        const int sc = (int)(((u ? z : x) & 15u) | ((x >> sh2) & 48u));
        const int m = (int)(((u ? z >> 4 : y) & 15u) | ((y >> sh2) & 48u));
        const int sh = 4 * (sub & 1);
#pragma unroll
        for (int q = 0; q < 8; q++) v[q] = (int)((mmp_w(r.a, r.b, q) >> sh) & 0x0f0f0f0fu);
        s0 = s1 = d * (float)sc;
        mn = dm * (float)m;
    } else {
        const float d = __half2float(__ushort_as_half((unsigned short)r.x1));
        const int j = sub & 3, shl = 4 * (j >> 1), shh = 2 * j;
#pragma unroll
        for (int q = 0; q < 8; q++) {
            u32 qq = ((mmp_w(r.a, r.b, q) >> shl) & 0x0f0f0f0fu) | (((mmp_w(r.c, r.e, q) >> shh) & 0x03030303u) << 4);
            v[q] = (int)__vsub4(qq, 0x20202020u);
        }
        s0 = d * (float)(signed char)(r.x0 & 255u);
        s1 = d * (float)(signed char)((r.x0 >> 8) & 255u);
        mn = 0.0f;
    }
}

template <int T>
__device__ __forceinline__ void nbq_gemmp(const u8* w, const __half* wd, const signed char* xq, const float* xs,
                                          float* y, int rows, int cols, int nt, int ldy, int yo, int rblk) {
    const bool HALF = NBQ_HALF(T), MINS = (T == T_Q4K);
    extern __shared__ __align__(16) unsigned char gsm[];
    const int STG = 2 * 128 * GLD + 128 * 8 * 4 + 3 * 128 * 4 * 4;     /* bytes of one stage */
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, t4 = lane & 3;
    const int row0 = rblk * 128, tok0 = blockIdx.y * 128;
    const int wm = (warp & 1) * 64, wn = (warp >> 1) * 32;
    const int nb = cols >> 8, ncol32 = cols >> 5;
    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.0f;

    MmpRaw raw[2];
    uint4 xv[4];
    float xsv[2], xmv[4];
    /* the registers of step k0: two weight runs, four input pieces, two input scales, and the input scales that the
       even piece of each run pair needs for the mins */
    auto fetch = [&](int k0) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int idx = tid + 256 * h, r = idx >> 2, u = idx & 3;
            const int row = min(row0 + r, rows - 1), g = (k0 >> 5) + u;
            mmp_ld<T>(w, wd, (size_t)row * nb + (g >> 3), g & 7, raw[h]);
        }
#pragma unroll
        for (int h = 0; h < 4; h++) {
            const int idx = tid + 256 * h, t = idx >> 3, pc = idx & 7, tok = tok0 + t;
            xv[h] = tok < nt ? *reinterpret_cast<const uint4*>(xq + (size_t)tok * cols + k0 + 16 * pc) : make_uint4(0u, 0u, 0u, 0u);
            if (MINS) xmv[h] = tok < nt ? xs[(size_t)tok * ncol32 + (k0 >> 5) + (pc >> 1)] : 0.0f;
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int idx = tid + 256 * h, t = idx >> 2, u = idx & 3, tok = tok0 + t;
            xsv[h] = tok < nt ? xs[(size_t)tok * ncol32 + (k0 >> 5) + u] : 0.0f;
        }
    };
    auto store = [&](int k0, int s) {
        u8* As = gsm + s * STG;
        u8* Bs = As + 128 * GLD;
        float* Asc = reinterpret_cast<float*>(Bs + 128 * GLD);
        float* Amn = Asc + 128 * 8;
        float* Bsc = Amn + 128 * 4;
        float* Bsm = Bsc + 128 * 4;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int idx = tid + 256 * h, r = idx >> 2, u = idx & 3;
            const int g = (k0 >> 5) + u;
            int v[8]; float s0, s1, mn;
            mmp_dec<T>(raw[h], g & 7, v, s0, s1, mn);
            uint4* dst = reinterpret_cast<uint4*>(As + r * GLD + 32 * u);
            dst[0] = make_uint4(v[0], v[1], v[2], v[3]);
            dst[1] = make_uint4(v[4], v[5], v[6], v[7]);
            if (HALF) { Asc[r * 8 + 2 * u] = s0; Asc[r * 8 + 2 * u + 1] = s1; }
            else Asc[r * 8 + u] = s0;
            if (MINS) Amn[r * 4 + u] = mn;
        }
#pragma unroll
        for (int h = 0; h < 4; h++) {
            const int idx = tid + 256 * h, t = idx >> 3, pc = idx & 7;
            *reinterpret_cast<uint4*>(Bs + t * GLD + 16 * pc) = xv[h];
            if (MINS) {
                int sx = __dp4a((int)xv[h].x, 0x01010101, 0);
                sx = __dp4a((int)xv[h].y, 0x01010101, sx);
                sx = __dp4a((int)xv[h].z, 0x01010101, sx);
                sx = __dp4a((int)xv[h].w, 0x01010101, sx);
                sx += __shfl_xor_sync(0xffffffffu, sx, 1);
                if (!(pc & 1)) Bsm[t * 4 + (pc >> 1)] = xmv[h] * (float)sx;
            }
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int idx = tid + 256 * h;
            Bsc[(idx >> 2) * 4 + (idx & 3)] = xsv[h];
        }
    };

    fetch(0);
    store(0, 0);
    __syncthreads();
    int s = 0;
    for (int k0 = 0; k0 < cols; k0 += GBK, s ^= 1) {
        const bool more = k0 + GBK < cols;
        if (MMP_PF && more) fetch(k0 + GBK);
        const u8* As = gsm + s * STG;
        const u8* Bs = As + 128 * GLD;
        const float* Asc = reinterpret_cast<const float*>(Bs + 128 * GLD);
        const float* Amn = Asc + 128 * 8;
        const float* Bsc = Amn + 128 * 4;
        const float* Bsm = Bsc + 128 * 4;
        MMP_PRAGMA2(MMP_UNROLL)
        for (int u = 0; u < 4; u++) {
            unsigned int a[4][4], b[4][2];
            {
                const int l8 = lane & 7, lq = lane >> 3;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    u32 ad = (u32)__cvta_generic_to_shared(As + (wm + 16 * i + l8 + 8 * (lq & 1)) * GLD + 32 * u + 16 * (lq >> 1));
                    NBQ_ASM("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(a[i][0]), "=r"(a[i][1]), "=r"(a[i][2]), "=r"(a[i][3]) : "r"(ad));
                }
#pragma unroll
                for (int j = 0; j < 4; j += 2) {
                    u32 ad = (u32)__cvta_generic_to_shared(Bs + (wn + 8 * j + l8 + 8 * (lq >> 1)) * GLD + 32 * u + 16 * (lq & 1));
                    NBQ_ASM("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(b[j][0]), "=r"(b[j][1]), "=r"(b[j + 1][0]), "=r"(b[j + 1][1]) : "r"(ad));
                }
            }
            float xa[4], xb[4], ma[4], mb[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int ta = wn + 8 * j + 2 * t4;
                xa[j] = Bsc[ta * 4 + u]; xb[j] = Bsc[(ta + 1) * 4 + u];
                if (MINS) { ma[j] = Bsm[ta * 4 + u]; mb[j] = Bsm[(ta + 1) * 4 + u]; }
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int ra = wm + 16 * i + gid, rb = ra + 8;
                if (HALF) {
                    float wa0 = Asc[ra * 8 + 2 * u], wa1 = Asc[ra * 8 + 2 * u + 1];
                    float wb0 = Asc[rb * 8 + 2 * u], wb1 = Asc[rb * 8 + 2 * u + 1];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int c0[4] = {NBQ_MAGIC, NBQ_MAGIC, NBQ_MAGIC, NBQ_MAGIC}, c1[4] = {NBQ_MAGIC, NBQ_MAGIC, NBQ_MAGIC, NBQ_MAGIC};
                        NBQ_MMA16(c0, a[i][0], a[i][1], b[j][0]);
                        NBQ_MMA16(c1, a[i][2], a[i][3], b[j][1]);
                        acc[i][j][0] += (nbq_dotf(c0[0]) * wa0 + nbq_dotf(c1[0]) * wa1) * xa[j];
                        acc[i][j][1] += (nbq_dotf(c0[1]) * wa0 + nbq_dotf(c1[1]) * wa1) * xb[j];
                        acc[i][j][2] += (nbq_dotf(c0[2]) * wb0 + nbq_dotf(c1[2]) * wb1) * xa[j];
                        acc[i][j][3] += (nbq_dotf(c0[3]) * wb0 + nbq_dotf(c1[3]) * wb1) * xb[j];
                    }
                } else {
                    float wa = Asc[ra * 8 + u], wb = Asc[rb * 8 + u];
                    float na = MINS ? Amn[ra * 4 + u] : 0.0f, nbm = MINS ? Amn[rb * 4 + u] : 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int c[4] = {NBQ_MAGIC, NBQ_MAGIC, NBQ_MAGIC, NBQ_MAGIC};
                        NBQ_MMA32(c, a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
                        acc[i][j][0] += nbq_dotf(c[0]) * wa * xa[j];
                        acc[i][j][1] += nbq_dotf(c[1]) * wa * xb[j];
                        acc[i][j][2] += nbq_dotf(c[2]) * wb * xa[j];
                        acc[i][j][3] += nbq_dotf(c[3]) * wb * xb[j];
                        if (MINS) {
                            acc[i][j][0] -= na * ma[j]; acc[i][j][1] -= na * mb[j];
                            acc[i][j][2] -= nbm * ma[j]; acc[i][j][3] -= nbm * mb[j];
                        }
                    }
                }
            }
        }
        if (!MMP_PF && more) fetch(k0 + GBK);
        if (more) store(k0 + GBK, s ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int ra = row0 + wm + 16 * i + gid, rb = ra + 8, ta = tok0 + wn + 8 * j + 2 * t4;
            if (ra < rows && ta < nt) y[(size_t)ta * ldy + yo + ra] = acc[i][j][0];
            if (ra < rows && ta + 1 < nt) y[(size_t)(ta + 1) * ldy + yo + ra] = acc[i][j][1];
            if (rb < rows && ta < nt) y[(size_t)ta * ldy + yo + rb] = acc[i][j][2];
            if (rb < rows && ta + 1 < nt) y[(size_t)(ta + 1) * ldy + yo + rb] = acc[i][j][3];
        }
}

template <int TA, int TB>
__device__ __forceinline__ void nbq_gemmp3(const u8* w0, const __half* d0, int r0, int y0, const u8* w1, const __half* d1,
        int r1, int y1, const u8* w2, const __half* d2, int r2, int y2, const signed char* xq, const float* xs, float* y,
        int cols, int nt, int ldy) {
    int b = blockIdx.x, n0 = (r0 + 127) >> 7, n1 = (r1 + 127) >> 7;
    if (b < n0) nbq_gemmp<TA>(w0, d0, xq, xs, y, r0, cols, nt, ldy, y0, b);
    else if (b < n0 + n1) nbq_gemmp<TA>(w1, d1, xq, xs, y, r1, cols, nt, ldy, y1, b - n0);
    else nbq_gemmp<TB>(w2, d2, xq, xs, y, r2, cols, nt, ldy, y2, b - n0 - n1);
}
#define NBQ_GEMMP3(TA, TB, NAME) extern "C" __global__ void __launch_bounds__(256, 1) NAME(const u8* w0, const __half* d0, \
    int r0, int y0, const u8* w1, const __half* d1, int r1, int y1, const u8* w2, const __half* d2, int r2, int y2, \
    const signed char* xq, const float* xs, float* y, int cols, int nt, int ldy) { \
    nbq_gemmp3<TA, TB>(w0, d0, r0, y0, w1, d1, r1, y1, w2, d2, r2, y2, xq, xs, y, cols, nt, ldy); }
NBQ_GEMMP3(T_Q4K, T_Q4K, nbq_mmp_q4k)
NBQ_GEMMP3(T_Q6K, T_Q6K, nbq_mmp_q6k)
NBQ_GEMMP3(T_Q4K, T_Q6K, nbq_mmp_q4k_q6k)
#endif
