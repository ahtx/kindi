/* dsv41 card-expert GEMM for cards without int8 tensor cores (the M4000 expert card, sm_52): k_mx_mma's values
   (dsv41_mx_mma.cuh: per 32-value block one exact int32 sum of doubled-int8 weights x Q8 inputs, then
   acc = fma(float(sum), scale/2 * x scale, acc) in block order) on fp32 FMA. The block sum is exact in fp32
   (|w| <= 12, |x| <= 127, 32 terms: |sum| <= 48,768 < 2^24), so float(sum) is the same number and the rows have
   k_mx_mma's bits. A thread block: 64 rows x 64 pairs, 256 threads of 4 x 4; per block of 32 values the decoded
   weights and the inputs go to shared memory as floats, value-major, XOR-swizzled (no bank conflicts on the
   transposing stores). Needs fp4_lane (or an equal decoder) and e8m0_half defined before.
   W, S: one expert matrix in the 16-row layout (codes of 16 rows of a block contiguous, the scales apart);
   X [*, xs] int8 and XD [*, xs / 32] the inputs, row xrow[p] for pair p; Y[p * ys + ycol + row]. */
#define MXB_R 64
#define MXB_P 64
__global__ void __launch_bounds__(256) k_x_mxb(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S, int rows,
        int cols, const int8_t* __restrict__ X, const float* __restrict__ XD, int xs, const int* __restrict__ xrow,
        int np, float* __restrict__ Y, int ys, int ycol) {
    __shared__ __align__(16) float wf[32][MXB_R];        /* [value][row ^ (v & ~3)] */
    __shared__ __align__(16) float xf[32][MXB_P];        /* [value][pair ^ (v & ~7)] */
    __shared__ float ws[MXB_R], xsd[MXB_P];
    __shared__ int prow[MXB_P];
    const int tid = threadIdx.x, tr = tid >> 4, tp = tid & 15;   /* rows 4 tr .. +3, pairs 4 tp .. +3 */
    const int r0 = blockIdx.x * MXB_R, p0 = blockIdx.y * MXB_P, nb = cols / 32;
    if (tid < MXB_P) prow[tid] = p0 + tid < np ? xrow[p0 + tid] : -1;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) acc[i][k] = 0.f;
    for (int b = 0; b < nb; b++) {
        __syncthreads();                         /* the previous block's tiles are no longer read */
        /* weights: 64 rows x 8 lanes of 4 values (lane l: values 4l .. 4l + 3, as in fp4_lane) */
        for (int q = tid; q < MXB_R * 8; q += 256) {
            const int row = q >> 3, l = q & 7, r = r0 + row;
            int c = 0;
            if (r < rows) {
                const uint8_t* cb = W + (((size_t)(r >> 4) * nb + b) * 16 + (r & 15)) * 16;
                c = fp4_lane(*(const uint32_t*)(cb + (l & 3) * 4), l);
            }
            /* lane l holds values 4l .. 4l + 3 of the 32: l < 4 the low nibbles of bytes 4l .., l >= 4 the high
               nibbles of bytes 4(l - 4) .. (values 16 + 4(l - 4) ..) */
            const int v0 = l < 4 ? 4 * l : 16 + 4 * (l - 4);
#pragma unroll
            for (int k = 0; k < 4; k++) wf[v0 + k][row ^ ((v0 + k) & ~3)] = (float)(int8_t)(c >> (8 * k));
            if (l == 0) ws[row] = r < rows ? e8m0_half(S[((size_t)(r >> 4) * nb + b) * 16 + (r & 15)]) : 0.f;
        }
        /* inputs: 64 pairs x 32 values, 4 threads a pair (8 values each) */
        {
            const int pr = tid >> 2, c = tid & 3, r = prow[pr];
            int2 xw = make_int2(0, 0);
            if (r >= 0) xw = *(const int2*)(X + (size_t)r * xs + (size_t)b * 32 + 8 * c);
            const int w2[2] = {xw.x, xw.y};
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int v = 8 * c + 4 * h + k;
                    xf[v][pr ^ (v & ~7)] = (float)(int8_t)(w2[h] >> (8 * k));
                }
            if (c == 0) xsd[pr] = r >= 0 ? XD[(size_t)r * (xs / 32) + b] : 0.f;
        }
        __syncthreads();
        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int k = 0; k < 4; k++) s[i][k] = 0.f;
#pragma unroll 8
        for (int v = 0; v < 32; v++) {
            const float4 w = *(const float4*)&wf[v][(4 * tr) ^ (v & ~3)];
            const float4 x = *(const float4*)&xf[v][(4 * tp) ^ (v & ~7)];
            const float wv[4] = {w.x, w.y, w.z, w.w}, xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int k = 0; k < 4; k++) s[i][k] = fmaf(wv[i], xv[k], s[i][k]);
        }
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int k = 0; k < 4; k++) acc[i][k] = __fmaf_rn(s[i][k], ws[4 * tr + i] * xsd[4 * tp + k], acc[i][k]);
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int r = r0 + 4 * tr + i, p = p0 + 4 * tp + k;
            if (r < rows && p < np) Y[(size_t)p * ys + ycol + r] = acc[i][k];
        }
}
