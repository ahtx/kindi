"""Quantized-resident matrices for the dense families: the file's own Q8_0, Q4_K and Q6_K blocks stay on the card
(about a quarter to a half of their fp16 size), a single token is one matrix-vector kernel over the blocks, and a
prompt chunk first expands the matrix to fp16 in a scratch buffer and then uses the cuBLAS product (the expansion costs
a few percent of a chunk's card time).

The block layouts are the published GGUF ones; kindi/qwen4exp_quant.py (the host decoders) is the reference the tests
compare these kernels with. Kernels are compiled at run time with NVRTC (CuPy's RawModule) and launched on PyTorch's
current stream, on PyTorch tensors (zero-copy views through DLPack)."""
import numpy as np
import torch

Q8_0, Q4_K, Q5_K, Q6_K = 8, 12, 13, 14
# Q5_K matrices of the layers have no fp32-input kernel here: the decoder takes them through the int8-input products
# (dense_tc.mv_q, nbq_mv_q5k) and the prompt through the int8 tensor-core GEMM (nbq_mm_q5k)
INT8_ONLY = {Q5_K: (176, 256)}
BLOCK_BYTES = {Q8_0: 34, Q4_K: 144, Q6_K: 210}
BLOCK_VALUES = {Q8_0: 32, Q4_K: 256, Q6_K: 256}

SRC = r"""
typedef unsigned char u8;
typedef unsigned short u16;
__device__ __forceinline__ float h2f(const u8* p) { return __half2float(*(const __half*)p); }
__device__ __forceinline__ unsigned int ld32(const u8* p) {                 // a 2-byte aligned 32-bit read
    return (unsigned int)*(const unsigned short*)p | ((unsigned int)*(const unsigned short*)(p + 2) << 16);
}
__device__ __forceinline__ void store_y(float* y, int r, float acc, int add) {
    y[r] = add ? y[r] + acc : acc;
}

// one superblock (or block) of a row: the values a lane owns (NV of them) and their positions inside the block
template <int TY> struct Blk;

template <> struct Blk<8> {                       // Q8_0: 32 values, fp16 scale + 32 int8
    enum { NV = 1, VALS = 32, BYTES = 34 };
    __device__ static void get(const u8* b, int lane, float* v, int* idx) {
        v[0] = h2f(b) * (float)((const signed char*)(b + 2))[lane];
        idx[0] = lane;
    }
};

__device__ __forceinline__ void scale_min(int j, const u8* q, int& sc, int& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

template <> struct Blk<12> {                      // Q4_K: 256 values, d, dmin, 8 x (6-bit scale, 6-bit min), 128 bytes of nibbles
    enum { NV = 8, VALS = 256, BYTES = 144 };
    __device__ static void get(const u8* b, int lane, float* v, int* idx) {
        const float d = h2f(b), dm = h2f(b + 2);
        const u8* q = b + 4;
        const u8* qs = b + 16;
        for (int j = 0; j < 4; j++) {
            int s0, m0, s1, m1;
            scale_min(2 * j, q, s0, m0);                                           // low nibbles: sub-block 2j
            scale_min(2 * j + 1, q, s1, m1);                                       // high nibbles: sub-block 2j + 1
            const u8 byte = qs[32 * j + lane];
            v[2 * j] = d * s0 * (float)(byte & 15) - dm * m0;
            v[2 * j + 1] = d * s1 * (float)(byte >> 4) - dm * m1;
            idx[2 * j] = 64 * j + lane;
            idx[2 * j + 1] = 64 * j + 32 + lane;
        }
    }
};

template <> struct Blk<14> {                      // Q6_K: 256 values, ql[128], qh[64], int8 scales[16], d last
    enum { NV = 8, VALS = 256, BYTES = 210 };
    __device__ static void get(const u8* b, int lane, float* v, int* idx) {
        const float d = h2f(b + 208);
        const u8* ql = b; const u8* qh = b + 128; const signed char* sc = (const signed char*)(b + 192);
        for (int n = 0; n < 2; n++) {
            const u8* l = ql + 64 * n; const u8* h = qh + 32 * n; const signed char* s = sc + 8 * n;
            const int is = lane >> 4;
            const int q0 = ((l[lane] & 15) | (((h[lane] >> 0) & 3) << 4)) - 32;
            const int q1 = ((l[lane + 32] & 15) | (((h[lane] >> 2) & 3) << 4)) - 32;
            const int q2 = ((l[lane] >> 4) | (((h[lane] >> 4) & 3) << 4)) - 32;
            const int q3 = ((l[lane + 32] >> 4) | (((h[lane] >> 6) & 3) << 4)) - 32;
            v[4 * n + 0] = d * s[is] * q0;     idx[4 * n + 0] = 128 * n + lane;
            v[4 * n + 1] = d * s[is + 2] * q1; idx[4 * n + 1] = 128 * n + 32 + lane;
            v[4 * n + 2] = d * s[is + 4] * q2; idx[4 * n + 2] = 128 * n + 64 + lane;
            v[4 * n + 3] = d * s[is + 6] * q3; idx[4 * n + 3] = 128 * n + 96 + lane;
        }
    }
};

// y[r] = sum_c W[r][c] x[c]; one warp a row (the row's blocks are walked by the lanes together)
template <int TY>
__device__ void gemv_t(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    typedef Blk<TY> B;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int nb = cols / B::VALS;
    const u8* row = w + (size_t)r * nb * B::BYTES;
    float acc = 0.f;
    for (int b = 0; b < nb; b++) {
        float v[B::NV]; int idx[B::NV];
        B::get(row + (size_t)b * B::BYTES, lane, v, idx);
        for (int i = 0; i < B::NV; i++) acc += v[i] * x[b * B::VALS + idx[i]];
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[r] = acc;
}

// Q4_K, one token: eight lanes read one superblock (a 16-byte load of the nibbles each), four superblocks at a time
__device__ void gemv_q4k_vec(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int g = lane & 7, j = g >> 1, h = g & 1, sb0 = lane >> 3;
    const int nb = cols >> 8;
    const u8* row = w + (size_t)r * nb * 144;
    float acc = 0.f;
    for (int sb = sb0; sb < nb; sb += 4) {
        const u8* b = row + (size_t)sb * 144;
        const float d = h2f(b), dm = h2f(b + 2);
        int s0, m0, s1, m1;
        scale_min(2 * j, b + 4, s0, m0);
        scale_min(2 * j + 1, b + 4, s1, m1);
        const uint4 qv = *(const uint4*)(b + 16 + 32 * j + 16 * h);
        const float4* xl = (const float4*)(x + sb * 256 + 64 * j + 16 * h);
        const float4* xh = (const float4*)(x + sb * 256 + 64 * j + 32 + 16 * h);
        const unsigned int qw[4] = {qv.x, qv.y, qv.z, qv.w};
        float sl = 0.f, sh = 0.f, sxl = 0.f, sxh = 0.f;
        for (int k = 0; k < 4; k++) {
            const float4 a = xl[k], c = xh[k];
            const unsigned int u = qw[k];
            sl += a.x * (float)(u & 15) + a.y * (float)((u >> 8) & 15) + a.z * (float)((u >> 16) & 15) + a.w * (float)((u >> 24) & 15);
            sh += c.x * (float)((u >> 4) & 15) + c.y * (float)((u >> 12) & 15) + c.z * (float)((u >> 20) & 15) + c.w * (float)(u >> 28);
            sxl += a.x + a.y + a.z + a.w;
            sxh += c.x + c.y + c.z + c.w;
        }
        acc += d * s0 * sl - dm * m0 * sxl + d * s1 * sh - dm * m1 * sxh;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) store_y(y, r, acc, add);
}



// Q6_K, one token: eight lanes take one superblock (each 8 values of four quarters), four superblocks at a time
__device__ void gemv_q6k_vec(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int g = lane & 7, sb0 = lane >> 3, n = g >> 2, l0 = 8 * (g & 3);
    const int nb = cols >> 8;
    const u8* row = w + (size_t)r * nb * 210;
    float acc = 0.f;
    for (int sb = sb0; sb < nb; sb += 4) {
        const u8* b = row + (size_t)sb * 210;
        const float d = h2f(b + 208);
        const u8* ql = b + 64 * n + l0;
        const u8* qh = b + 128 + 32 * n + l0;
        const signed char* sc = (const signed char*)(b + 192) + 8 * n + (l0 >> 4);
        const unsigned int A[2] = {ld32(ql), ld32(ql + 4)}, B[2] = {ld32(ql + 32), ld32(ql + 36)}, H[2] = {ld32(qh), ld32(qh + 4)};
        const float* xb = x + sb * 256 + 128 * n + l0;
        float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const float4 x0 = *(const float4*)(xb + 4 * h), x1 = *(const float4*)(xb + 32 + 4 * h);
            const float4 x2 = *(const float4*)(xb + 64 + 4 * h), x3 = *(const float4*)(xb + 96 + 4 * h);
            const float xa[4] = {x0.x, x0.y, x0.z, x0.w}, xb1[4] = {x1.x, x1.y, x1.z, x1.w};
            const float xc[4] = {x2.x, x2.y, x2.z, x2.w}, xd[4] = {x3.x, x3.y, x3.z, x3.w};
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const int sh = 8 * i;
                const int qa = (A[h] >> sh) & 255, qb = (B[h] >> sh) & 255, qq = (H[h] >> sh) & 255;
                t0 += (float)(((qa & 15) | ((qq & 3) << 4)) - 32) * xa[i];
                t1 += (float)(((qb & 15) | (((qq >> 2) & 3) << 4)) - 32) * xb1[i];
                t2 += (float)(((qa >> 4) | (((qq >> 4) & 3) << 4)) - 32) * xc[i];
                t3 += (float)(((qb >> 4) | (((qq >> 6) & 3) << 4)) - 32) * xd[i];
            }
        }
        acc += d * ((float)sc[0] * t0 + (float)sc[2] * t1 + (float)sc[4] * t2 + (float)sc[6] * t3);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) store_y(y, r, acc, add);
}

// Q8_0, one token: four lanes a block (8 values each), eight blocks at a time
__device__ void gemv_q80_vec(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int t4 = lane & 3, b0 = lane >> 2;
    const int nb = cols >> 5;
    const u8* row = w + (size_t)r * nb * 34;
    float acc = 0.f;
    for (int b = b0; b < nb; b += 8) {
        const u8* p = row + (size_t)b * 34;
        const float d = h2f(p);
        const unsigned int q0 = ld32(p + 2 + 8 * t4), q1 = ld32(p + 6 + 8 * t4);
        const float4 xa = *(const float4*)(x + b * 32 + 8 * t4), xb = *(const float4*)(x + b * 32 + 8 * t4 + 4);
        float s = (float)(signed char)(q0 & 255) * xa.x + (float)(signed char)((q0 >> 8) & 255) * xa.y
                + (float)(signed char)((q0 >> 16) & 255) * xa.z + (float)(signed char)(q0 >> 24) * xa.w
                + (float)(signed char)(q1 & 255) * xb.x + (float)(signed char)((q1 >> 8) & 255) * xb.y
                + (float)(signed char)((q1 >> 16) & 255) * xb.z + (float)(signed char)(q1 >> 24) * xb.w;
        acc += d * s;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) store_y(y, r, acc, add);
}

// fp16 matrix (rows x cols, cols a multiple of 8), one token
__device__ void gemv_f16_vec(const __half* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const uint4* row = (const uint4*)(w + (size_t)r * cols);
    float acc = 0.f;
    for (int c = lane; c < (cols >> 3); c += 32) {
        const uint4 q = row[c];
        const float4 xa = *(const float4*)(x + 8 * c), xb = *(const float4*)(x + 8 * c + 4);
        const __half2* h = (const __half2*)&q;
        const float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]), f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
        acc += f0.x * xa.x + f0.y * xa.y + f1.x * xa.z + f1.y * xa.w + f2.x * xb.x + f2.y * xb.y + f3.x * xb.z + f3.y * xb.w;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) store_y(y, r, acc, add);
}

// one row of a table as fp32 (the token's embedding), times scale; one warp a block
template <int TY>
__device__ void embed_t(const u8* w, const int* tok, float* out, int cols, float scale) {
    typedef Blk<TY> B;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int nb = cols / B::VALS;
    if (b >= nb) return;
    float v[B::NV]; int idx[B::NV];
    B::get(w + ((size_t)tok[blockIdx.y] * nb + b) * B::BYTES, lane, v, idx);
    for (int i = 0; i < B::NV; i++) out[(size_t)blockIdx.y * cols + b * B::VALS + idx[i]] = v[i] * scale;
}

// the same for n tokens at once (n <= 8): the weights are read once
template <int TY>
__device__ void gemv_n(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int n) {
    typedef Blk<TY> B;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int nb = cols / B::VALS;
    const u8* row = w + (size_t)r * nb * B::BYTES;
    float acc[8];
    for (int t = 0; t < 8; t++) acc[t] = 0.f;
    for (int b = 0; b < nb; b++) {
        float v[B::NV]; int idx[B::NV];
        B::get(row + (size_t)b * B::BYTES, lane, v, idx);
        for (int t = 0; t < n; t++)
            for (int i = 0; i < B::NV; i++) acc[t] += v[i] * x[(size_t)t * cols + b * B::VALS + idx[i]];
    }
    for (int t = 0; t < n; t++) {
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) y[(size_t)t * rows + r] = a;
    }
}


// n tokens (n <= 8) at once: Q4_K, four rows a warp (the x values of a token are loaded once for the four rows)
#define RQ 4
__device__ void gemvm_q4k_dev(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add, int n) {
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RQ;
    if (r0 >= rows) return;
    const int g = lane & 7, j = g >> 1, h = g & 1, sb0 = lane >> 3;
    const int nb = cols >> 8;
    const u8* row0 = w + (size_t)r0 * nb * 144;
    float acc[8][RQ];
    for (int t = 0; t < 8; t++) for (int q = 0; q < RQ; q++) acc[t][q] = 0.f;
    for (int sb = sb0; sb < nb; sb += 4) {
        unsigned int qw[RQ][4];
        float a0[RQ], b0[RQ], a1[RQ], b1[RQ];
        #pragma unroll
        for (int q = 0; q < RQ; q++) {
            const u8* b = row0 + ((size_t)q * nb + sb) * 144;
            const float d = h2f(b), dm = h2f(b + 2);
            int s0, m0, s1, m1;
            scale_min(2 * j, b + 4, s0, m0);
            scale_min(2 * j + 1, b + 4, s1, m1);
            a0[q] = d * s0; b0[q] = dm * m0; a1[q] = d * s1; b1[q] = dm * m1;
            const uint4 qv = *(const uint4*)(b + 16 + 32 * j + 16 * h);
            qw[q][0] = qv.x; qw[q][1] = qv.y; qw[q][2] = qv.z; qw[q][3] = qv.w;
        }
        for (int t = 0; t < n; t++) {
            const float4* xl = (const float4*)(x + (size_t)t * cols + sb * 256 + 64 * j + 16 * h);
            const float4* xh = (const float4*)(x + (size_t)t * cols + sb * 256 + 64 * j + 32 + 16 * h);
            float4 al[4], ch[4];
            float sxl = 0.f, sxh = 0.f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                al[k] = xl[k]; ch[k] = xh[k];
                sxl += al[k].x + al[k].y + al[k].z + al[k].w;
                sxh += ch[k].x + ch[k].y + ch[k].z + ch[k].w;
            }
            #pragma unroll
            for (int q = 0; q < RQ; q++) {
                float sl = 0.f, sh = 0.f;
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    const unsigned int u = qw[q][k];
                    sl += al[k].x * (float)(u & 15) + al[k].y * (float)((u >> 8) & 15) + al[k].z * (float)((u >> 16) & 15) + al[k].w * (float)((u >> 24) & 15);
                    sh += ch[k].x * (float)((u >> 4) & 15) + ch[k].y * (float)((u >> 12) & 15) + ch[k].z * (float)((u >> 20) & 15) + ch[k].w * (float)(u >> 28);
                }
                acc[t][q] += a0[q] * sl - b0[q] * sxl + a1[q] * sh - b1[q] * sxh;
            }
        }
    }
    for (int t = 0; t < n; t++) {
        #pragma unroll
        for (int q = 0; q < RQ; q++) {
            float a = acc[t][q];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0 && r0 + q < rows) store_y(y + (size_t)t * rows, r0 + q, a, add);
        }
    }
}

// the same for Q6_K, two rows a warp
#define RS 2
__device__ void gemvm_q6k_dev(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add, int n) {
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RS;
    if (r0 >= rows) return;
    const int g = lane & 7, sb0 = lane >> 3, nn = g >> 2, l0 = 8 * (g & 3);
    const int nb = cols >> 8;
    float acc[8][RS];
    for (int t = 0; t < 8; t++) for (int q = 0; q < RS; q++) acc[t][q] = 0.f;
    for (int sb = sb0; sb < nb; sb += 4) {
        float qa[RS][4][8], cs[RS][4];
        #pragma unroll
        for (int q = 0; q < RS; q++) {
            const u8* b = w + ((size_t)(r0 + q < rows ? r0 + q : r0) * nb + sb) * 210;
            const float d = h2f(b + 208);
            const u8* ql = b + 64 * nn + l0;
            const u8* qh = b + 128 + 32 * nn + l0;
            const signed char* sc = (const signed char*)(b + 192) + 8 * nn + (l0 >> 4);
            const unsigned int A[2] = {ld32(ql), ld32(ql + 4)}, B[2] = {ld32(ql + 32), ld32(ql + 36)}, H[2] = {ld32(qh), ld32(qh + 4)};
            #pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int sh = 8 * i;
                    const int xa = (A[hh] >> sh) & 255, xb = (B[hh] >> sh) & 255, qq = (H[hh] >> sh) & 255;
                    qa[q][0][4 * hh + i] = (float)(((xa & 15) | ((qq & 3) << 4)) - 32);
                    qa[q][1][4 * hh + i] = (float)(((xb & 15) | (((qq >> 2) & 3) << 4)) - 32);
                    qa[q][2][4 * hh + i] = (float)(((xa >> 4) | (((qq >> 4) & 3) << 4)) - 32);
                    qa[q][3][4 * hh + i] = (float)(((xb >> 4) | (((qq >> 6) & 3) << 4)) - 32);
                }
            }
            cs[q][0] = d * (float)sc[0]; cs[q][1] = d * (float)sc[2]; cs[q][2] = d * (float)sc[4]; cs[q][3] = d * (float)sc[6];
        }
        for (int t = 0; t < n; t++) {
            const float* xb = x + (size_t)t * cols + sb * 256 + 128 * nn + l0;
            float4 xv[4][2];
            #pragma unroll
            for (int s = 0; s < 4; s++) { xv[s][0] = *(const float4*)(xb + 32 * s); xv[s][1] = *(const float4*)(xb + 32 * s + 4); }
            #pragma unroll
            for (int q = 0; q < RS; q++) {
                float tot = 0.f;
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    const float p = qa[q][s][0] * xv[s][0].x + qa[q][s][1] * xv[s][0].y + qa[q][s][2] * xv[s][0].z + qa[q][s][3] * xv[s][0].w
                                  + qa[q][s][4] * xv[s][1].x + qa[q][s][5] * xv[s][1].y + qa[q][s][6] * xv[s][1].z + qa[q][s][7] * xv[s][1].w;
                    tot += cs[q][s] * p;
                }
                acc[t][q] += tot;
            }
        }
    }
    for (int t = 0; t < n; t++) {
        #pragma unroll
        for (int q = 0; q < RS; q++) {
            float a = acc[t][q];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0 && r0 + q < rows) store_y(y + (size_t)t * rows, r0 + q, a, add);
        }
    }
}

// the matrix as fp16 (rows x cols), one warp a block
template <int TY>
__device__ void dequant_t(const u8* w, __half* out, long long nblocks, int cols) {
    typedef Blk<TY> B;
    const int lane = threadIdx.x & 31;
    const long long blk = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (blk >= nblocks) return;
    const int nb = cols / B::VALS;
    const long long r = blk / nb; const int b = (int)(blk % nb);
    float v[B::NV]; int idx[B::NV];
    B::get(w + (size_t)blk * B::BYTES, lane, v, idx);
    for (int i = 0; i < B::NV; i++) out[r * cols + (long long)b * B::VALS + idx[i]] = __float2half(v[i]);
}

extern "C" {
__global__ void gemv_q8_0(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add) { gemv_q80_vec(w, x, y, rows, cols, add); }
__global__ void gemv_q4_k(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add) { gemv_q4k_vec(w, x, y, rows, cols, add); }
__global__ void gemv_q6_k(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add) { gemv_q6k_vec(w, x, y, rows, cols, add); }
__global__ void gemv_f16(const __half* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add) { gemv_f16_vec(w, x, y, rows, cols, add); }
__global__ void gemvm_q8_0(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add, int n) {
    for (int t = 0; t < n; t++) gemv_q80_vec(w, x + (size_t)t * cols, y + (size_t)t * rows, rows, cols, add); }
__global__ void gemvm_q4_k(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add, int n) { gemvm_q4k_dev(w, x, y, rows, cols, add, n); }
__global__ void gemvm_q6_k(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add, int n) { gemvm_q6k_dev(w, x, y, rows, cols, add, n); }
__global__ void gemvm_f16(const __half* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int add, int n) {
    for (int t = 0; t < n; t++) gemv_f16_vec(w, x + (size_t)t * cols, y + (size_t)t * rows, rows, cols, add); }
__global__ void embed_q8_0(const u8* w, const int* t, float* o, int cols, float sc) { embed_t<8>(w, t, o, cols, sc); }
__global__ void embed_q4_k(const u8* w, const int* t, float* o, int cols, float sc) { embed_t<12>(w, t, o, cols, sc); }
__global__ void embed_q6_k(const u8* w, const int* t, float* o, int cols, float sc) { embed_t<14>(w, t, o, cols, sc); }
__global__ void embed_f16(const __half* w, const int* t, float* o, int cols, float sc) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols; i += gridDim.x * blockDim.x) o[(size_t)blockIdx.y * cols + i] = __half2float(w[(size_t)t[blockIdx.y] * cols + i]) * sc;
}
__global__ void gemvn_q8_0(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int n) { gemv_n<8>(w, x, y, rows, cols, n); }
__global__ void gemvn_q4_k(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int n) { gemv_n<12>(w, x, y, rows, cols, n); }
__global__ void gemvn_q6_k(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int n) { gemv_n<14>(w, x, y, rows, cols, n); }
__global__ void dequant_q8_0(const u8* w, __half* o, long long nb, int cols) { dequant_t<8>(w, o, nb, cols); }
__global__ void dequant_q4_k(const u8* w, __half* o, long long nb, int cols) { dequant_t<12>(w, o, nb, cols); }
__global__ void dequant_q6_k(const u8* w, __half* o, long long nb, int cols) { dequant_t<14>(w, o, nb, cols); }
}
"""

NAMES = {Q8_0: "q8_0", Q4_K: "q4_k", Q6_K: "q6_k"}
_mod = {}


def _module():
    import cupy as cp
    dev = torch.cuda.current_device()
    m = _mod.get(dev)
    if m is None:
        m = _mod[dev] = cp.RawModule(code="#include <cuda_fp16.h>\n" + SRC, options=("-std=c++14",))
    return m


def _stream():
    import cupy as cp
    return cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)


_VIEWS = {}


def _cu(t):
    """a CuPy view of a torch tensor (DLPack, zero-copy). It takes a stream event, so it must not run during a graph capture:
    see _cuc"""
    import cupy as cp
    return cp.from_dlpack(t)


def _cuc(t):
    """_cu cached by address (the decoder builds all its views in its warm-up step, before the capture); clear_views()
    drops them"""
    key = (t.data_ptr(), tuple(t.shape), str(t.dtype))
    hit = _VIEWS.get(key)
    if hit is None:
        hit = _VIEWS[key] = (t, _cu(t))
    return hit[1]


def clear_views():
    _VIEWS.clear()


def _launch(name, grid, args):
    import cupy as cp
    k = _module().get_function(name)
    with _stream():
        k(grid if isinstance(grid, tuple) else (grid,), (256,), args)


class QMatrix(object):
    """a matrix (rows x cols) in the file's blocks on the card"""

    def __init__(self, raw, ty, rows, cols):
        if ty not in BLOCK_BYTES and ty not in INT8_ONLY:
            raise ValueError("no card kernel for tensor type %d" % ty)
        if cols % (BLOCK_VALUES[ty] if ty in BLOCK_VALUES else INT8_ONLY[ty][1]):
            raise ValueError("columns %d are not a multiple of the block size" % cols)
        self.raw, self.ty, self.rows, self.cols = raw.contiguous(), ty, rows, cols
        self._raw_cu = _cu(self.raw)

    def nbytes(self):
        return self.raw.numel()

    def matvec(self, x):
        """x (n, cols) fp32 -> (n, rows) fp32, n <= 8"""
        n = x.shape[0]
        x = x.contiguous().float()
        y = torch.empty(n, self.rows, device=x.device, dtype=torch.float32)
        grid = (self.rows + 7) // 8
        if n == 1:
            _launch("gemv_" + NAMES[self.ty], grid, (self._raw_cu, _cu(x), _cu(y), np.int32(self.rows), np.int32(self.cols), np.int32(0)))
        else:
            _launch("gemvn_" + NAMES[self.ty], grid, (self._raw_cu, _cu(x), _cu(y), np.int32(self.rows), np.int32(self.cols), np.int32(n)))
        return y

    def launch(self, xc, yc, add=0, n=1):
        """n tokens (the decoder's graph): y = W x, or y += W x; the weights are read once"""
        g = (self.rows + 7) // 8
        if n == 1:
            _launch("gemv_" + NAMES[self.ty], g, (self._raw_cu, xc, yc, np.int32(self.rows), np.int32(self.cols), np.int32(add)))
        else:
            if self.ty == Q4_K:
                g = (self.rows + 31) // 32                      # (four rows a warp)
            elif self.ty == Q6_K:
                g = (self.rows + 15) // 16                      # (two rows a warp)
            _launch("gemvm_" + NAMES[self.ty], g, (self._raw_cu, xc, yc, np.int32(self.rows), np.int32(self.cols), np.int32(add), np.int32(n)))

    def embed(self, tokc, outc, scale=1.0, n=1):
        """the rows of n tokens (device ints) as fp32 into outc"""
        _launch("embed_" + NAMES[self.ty], ((self.cols // BLOCK_VALUES[self.ty] + 7) // 8, n),
                (self._raw_cu, tokc, outc, np.int32(self.cols), np.float32(scale)))

    def dense(self, out=None):
        """the matrix as fp16 (rows x cols)"""
        if out is None:
            out = torch.empty(self.rows, self.cols, device=self.raw.device, dtype=torch.float16)
        nblocks = self.rows * (self.cols // BLOCK_VALUES[self.ty])
        _launch("dequant_" + NAMES[self.ty], (nblocks + 7) // 8, (self._raw_cu, _cu(out), np.int64(nblocks), np.int32(self.cols)))
        return out

    def mm(self, x, scratch=None):
        """x (T, cols) -> (T, rows) fp32"""
        if x.shape[0] <= 8:
            return self.matvec(x)
        from . import dense_tc
        if dense_tc.usable(self.ty, self.cols):
            return dense_tc.mm(self, x)
        w = self.dense(scratch)
        return (x.to(torch.float16) @ w.T).float()


def launch_f16(w, xc, yc, add=0, n=1):
    """y = W x for a dense fp16 torch matrix w (rows, cols), n tokens"""
    rows, cols = w.shape
    if n == 1:
        _launch("gemv_f16", (rows + 7) // 8, (_cuc(w), xc, yc, np.int32(rows), np.int32(cols), np.int32(add)))
    else:
        _launch("gemvm_f16", (rows + 7) // 8, (_cuc(w), xc, yc, np.int32(rows), np.int32(cols), np.int32(add), np.int32(n)))


def embed_f16(w, tokc, outc, scale=1.0, n=1):
    _launch("embed_f16", ((w.shape[1] + 255) // 256, n), (_cuc(w), tokc, outc, np.int32(w.shape[1]), np.float32(scale)))
