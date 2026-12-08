/* dsv41 card-expert GEMM for prompt chunks (MXFP4 weights in the 16-row layout x Q8 inputs gathered by row), included
   by dsv41_gpu_fwd.cuh (and tools/dsv41_mx_mma_bench.cu). Needs c_fp4x2 / c_e8m0_half declared before. */

/* doubled int8 weights of 4 codes from 4 bytes: low nibbles (hi = 0) or high nibbles (hi = 1) */
__device__ __forceinline__ int fp4_word(uint32_t v, int hi) {
    if (hi) v >>= 4;
    int r = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) r |= ((int)(uint8_t)c_fp4x2[(v >> (8 * i)) & 15]) << (8 * i);
    return r;
}

/* fp4_word's values without constant-memory reads (a warp's divergent indices serialize there): two byte permutes
   over the magnitude and the negative tables; and the E8M0 scale / 2 = 2^(e - 128) from its bits */
__device__ __forceinline__ int fp4_word_bp(uint32_t v, int hi) {
    if (hi) v >>= 4;
    const uint32_t n = v & 0x0F0F0F0Fu, i = n & 0x07070707u;
    const uint32_t x = (i | (i >> 4)) & 0x00FF00FFu;
    const uint32_t sel = (x & 0xFFu) | ((x >> 8) & 0xFF00u);
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);     /* 0 1 2 3 4 6 8 12 */
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);     /* 0 -1 -2 -3 -4 -6 -8 -12 */
    const uint32_t m = ((n >> 3) & 0x01010101u) * 0xFFu;
    return (int)((pos & ~m) | (neg & m));
}
__device__ __forceinline__ float e8m0_half_bits(int e) {
    return e >= 2 ? __int_as_float((e - 1) << 23) : (e == 1 ? 0x1p-127f : 0x1p-128f);
}

/* Y[p][ycol + row] = sum over blocks of fma(float(int32 block sum), w_scale/2 * x_scale) for the pairs p of one
   expert matrix (16-row MXFP4 layout), tensor cores (m16n8k32: one block per step). X rows by xrow[p] (gather);
   a warp makes 16 rows x 64 pairs, a thread block 64 rows x 64 pairs. */
__global__ void __launch_bounds__(128) k_mx_mma(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, int rows,
        int cols, const int8_t* __restrict__ X, const float* __restrict__ XD, int xs, const int* __restrict__ xrow,
        int np, float* __restrict__ Y, int ys, int ycol) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int g = blockIdx.x * 4 + warp;
    if (g * 16 >= rows) return;
    const int p0 = blockIdx.y * MMA_TOK, nb = cols / QK;
    const uint8_t* wg = W + (size_t)g * nb * 16 * 16;
    const uint8_t* sg = S + (size_t)g * nb * 16;
    int xr[MMA_TOK / 8];
#pragma unroll
    for (int n = 0; n < MMA_TOK / 8; n++) { int p = p0 + n * 8 + gid; xr[n] = p < np ? xrow[p] : -1; }
    float acc[MMA_TOK / 8][4];
#pragma unroll
    for (int n = 0; n < MMA_TOK / 8; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    for (int b = 0; b < nb; b++) {
        const uint8_t* wb = wg + (size_t)b * 16 * 16;
        const uint32_t v0 = *(const uint32_t*)(wb + gid * 16 + tig * 4), v1 = *(const uint32_t*)(wb + (gid + 8) * 16 + tig * 4);
        const int a0 = fp4_word(v0, 0), a2 = fp4_word(v0, 1), a1 = fp4_word(v1, 0), a3 = fp4_word(v1, 1);
        const float w0 = c_e8m0_half[sg[(size_t)b * 16 + gid]], w1 = c_e8m0_half[sg[(size_t)b * 16 + gid + 8]];
#pragma unroll
        for (int n = 0; n < MMA_TOK / 8; n++) {
            int b0 = 0, b1 = 0;
            if (xr[n] >= 0) {
                const int8_t* xp = X + (size_t)xr[n] * xs + (size_t)b * QK;
                b0 = *(const int*)(xp + tig * 4); b1 = *(const int*)(xp + 16 + tig * 4);
            }
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                         "{%0,%1,%2,%3};\n"
                         : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            /* the C columns are pairs p0 + n * 8 + tig * 2 + {0, 1}: their x scales */
            const int pa = p0 + n * 8 + tig * 2, pb = pa + 1;
            const float xa = pa < np ? XD[(size_t)xrow[pa] * (xs / QK) + b] : 0.f;
            const float xb = pb < np ? XD[(size_t)xrow[pb] * (xs / QK) + b] : 0.f;
            acc[n][0] = __fmaf_rn((float)c0, w0 * xa, acc[n][0]);
            acc[n][1] = __fmaf_rn((float)c1, w0 * xb, acc[n][1]);
            acc[n][2] = __fmaf_rn((float)c2, w1 * xa, acc[n][2]);
            acc[n][3] = __fmaf_rn((float)c3, w1 * xb, acc[n][3]);
        }
    }
#pragma unroll
    for (int n = 0; n < MMA_TOK / 8; n++) {
        const int pa = p0 + n * 8 + tig * 2, r0 = g * 16 + gid, r1 = r0 + 8;
        if (pa < np) { if (r0 < rows) Y[(size_t)pa * ys + ycol + r0] = acc[n][0]; if (r1 < rows) Y[(size_t)pa * ys + ycol + r1] = acc[n][2]; }
        if (pa + 1 < np) { if (r0 < rows) Y[(size_t)(pa + 1) * ys + ycol + r0] = acc[n][1]; if (r1 < rows) Y[(size_t)(pa + 1) * ys + ycol + r1] = acc[n][3]; }
    }
}

/* k_mx_mma's values (the same int32 block sums from the same mma, the same fma per block in block order, so the same
   bits) with the inputs staged in shared memory: a thread block of 8 warps makes 128 rows x 64 pairs, the 64 pairs'
   Q8 rows and scales of MX2_KB blocks at a time arrive by cp.async (two stages, gathered by xrow, padded rows: no bank
   conflicts on the B fragment reads) and serve all 8 warps; each warp loads its weight words for the stage up front. */
#define MX2_R 128
#define MX2_P 64
#define MX2_KB 8
#define MX2_THREADS 256
#define MX2_XS (MX2_KB * QK + 16)              /* padded smem row: 272 bytes */
__device__ __forceinline__ void mx2_cp16(void* s, const void* g, int bytes) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(g), "r"(bytes));
}
__device__ __forceinline__ void mx2_cp4(void* s, const void* g, int bytes) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(sa), "l"(g), "r"(bytes));
}
__global__ void __launch_bounds__(MX2_THREADS) k_mx_mma2(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
        int rows, int cols, const int8_t* __restrict__ X, const float* __restrict__ XD, int xs,
        const int* __restrict__ xrow, int np, float* __restrict__ Y, int ys, int ycol) {
    __shared__ __align__(16) int8_t sx[2][MX2_P][MX2_XS];
    __shared__ float sd[2][MX2_P][MX2_KB];
    __shared__ int srow[MX2_P];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int g = blockIdx.x * (MX2_R / 16) + warp, p0 = blockIdx.y * MX2_P, nb = cols / QK, ns = nb / MX2_KB;
    const bool live = g * 16 < rows;
    if (tid < MX2_P) srow[tid] = p0 + tid < np ? xrow[p0 + tid] : -1;
    __syncthreads();
    /* stage s's copies: 64 pairs x MX2_KB blocks of 32 bytes (2 x 16-byte pieces each) + 64 x MX2_KB scales */
    auto load = [&](int s, int buf) {
        for (int q = tid; q < MX2_P * MX2_KB * 2; q += MX2_THREADS) {
            const int p = q / (MX2_KB * 2), c = q % (MX2_KB * 2), r = srow[p];
            const int8_t* src = X + (size_t)(r < 0 ? 0 : r) * xs + (size_t)s * MX2_KB * QK + c * 16;
            mx2_cp16(&sx[buf][p][c * 16], src, r < 0 ? 0 : 16);
        }
        for (int q = tid; q < MX2_P * MX2_KB; q += MX2_THREADS) {
            const int p = q / MX2_KB, k = q % MX2_KB, r = srow[p];
            mx2_cp4(&sd[buf][p][k], XD + (size_t)(r < 0 ? 0 : r) * (xs / QK) + s * MX2_KB + k, r < 0 ? 0 : 4);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const uint8_t* wg = W + (size_t)(live ? g : 0) * nb * 16 * 16;
    const uint8_t* sg = S + (size_t)(live ? g : 0) * nb * 16;
    float acc[MX2_P / 8][4];
#pragma unroll
    for (int n = 0; n < MX2_P / 8; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    load(0, 0);
    for (int s = 0; s < ns; s++) {
        const int buf = s & 1;
        if (s + 1 < ns) { load(s + 1, buf ^ 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        /* this stage's weight words and scales (issued before the barrier: their latency overlaps it) */
        uint32_t v0[MX2_KB], v1[MX2_KB];
        uint8_t e0[MX2_KB], e1[MX2_KB];
#pragma unroll
        for (int k = 0; k < MX2_KB; k++) {
            const int b = s * MX2_KB + k;
            const uint8_t* wb = wg + (size_t)b * 16 * 16;
            v0[k] = __ldg((const uint32_t*)(wb + gid * 16 + tig * 4));
            v1[k] = __ldg((const uint32_t*)(wb + (gid + 8) * 16 + tig * 4));
            e0[k] = __ldg(sg + (size_t)b * 16 + gid); e1[k] = __ldg(sg + (size_t)b * 16 + gid + 8);
        }
        __syncthreads();
        if (live) {
#pragma unroll
            for (int k = 0; k < MX2_KB; k++) {
                const int a0 = fp4_word_bp(v0[k], 0), a2 = fp4_word_bp(v0[k], 1), a1 = fp4_word_bp(v1[k], 0), a3 = fp4_word_bp(v1[k], 1);
                const float w0 = e8m0_half_bits(e0[k]), w1 = e8m0_half_bits(e1[k]);
#pragma unroll
                for (int n = 0; n < MX2_P / 8; n++) {
                    const int8_t* xp = &sx[buf][n * 8 + gid][k * QK];
                    const int b0 = *(const int*)(xp + tig * 4), b1 = *(const int*)(xp + 16 + tig * 4);
                    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                                 "{%0,%1,%2,%3};\n"
                                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    const int la = n * 8 + tig * 2;
                    const float xa = sd[buf][la][k], xb = sd[buf][la + 1][k];
                    acc[n][0] = __fmaf_rn((float)c0, w0 * xa, acc[n][0]);
                    acc[n][1] = __fmaf_rn((float)c1, w0 * xb, acc[n][1]);
                    acc[n][2] = __fmaf_rn((float)c2, w1 * xa, acc[n][2]);
                    acc[n][3] = __fmaf_rn((float)c3, w1 * xb, acc[n][3]);
                }
            }
        }
        __syncthreads();                       /* the buffer is refilled by the next stage's load */
    }
    if (!live) return;
#pragma unroll
    for (int n = 0; n < MX2_P / 8; n++) {
        const int pa = p0 + n * 8 + tig * 2, r0 = g * 16 + gid, r1 = r0 + 8;
        if (pa < np) { if (r0 < rows) Y[(size_t)pa * ys + ycol + r0] = acc[n][0]; if (r1 < rows) Y[(size_t)pa * ys + ycol + r1] = acc[n][2]; }
        if (pa + 1 < np) { if (r0 < rows) Y[(size_t)(pa + 1) * ys + ycol + r0] = acc[n][1]; if (r1 < rows) Y[(size_t)(pa + 1) * ys + ycol + r1] = acc[n][3]; }
    }
}
