"""Inkling-2-Mini engine v0 — speed-first reference in numpy-API form.

Runs on numpy (CPU) or cupy (GPU) unchanged: `xp` is the array module. Every op is an
array op, so the cupy path is already GPU-executed (one launch per op; hand-fused
kernels replace the hot ones later with the profile in hand).

Scope of v0 (from the official transformers files):
  - decode path only (single token per call), full 48-logical-layer loop with messages
  - dense weights dequantized once to fp32 on the device
  - experts: raw NVFP4 bytes stay in HOST memory (numpy), dequantized per use into the
    active experts only (8 of 128 per block per token) and shipped to the device —
    PCIe-bound v0; card-resident LRU expert slots come next
  - fp32 math throughout; shortconv / KV state per LOGICAL layer (core weights shared)

Approximations accepted for speed-first (to revisit in the exactness pass):
  - none intended in the math; fp32 everywhere is *more* precise than the fp16 original
"""
import glob
import math
import operator
import os

import numpy as np

from ..gguf import GGUF
from .loader import Spec, dequant_nvfp4
from .dspark import TARGET_VISITS


def l2clip(x, threshold):
    """Scale head vectors down to threshold; shorter unchanged (Inkling2L2Clip)."""
    n = (x * x).sum(-1, keepdims=True) ** 0.5
    return x * np.minimum(threshold / (n + 1e-6), 1.0)


def log_scale(x, pos, alpha, floor):
    """tau = 1 + alpha*log(max((pos+1)/floor, 1)) (Inkling2LogScale), pos scalar."""
    tau = 1.0 + alpha * math.log(max((pos + 1) / floor, 1.0))
    return x * np.float32(tau)


def rms(x, eps, w=None):
    m = x * ((x * x).mean(-1, keepdims=True) + eps) ** -0.5
    return m if w is None else m * w


# -- NVFP4 dequant kernel (first CUDA kernel of the port) ----------------------
# One thread per 64-element block: 4 UE4M3 sub-scales + 32 packed E2M1 nibbles.
_NVFP4_SRC = r"""
#include <cuda_fp16.h>

extern "C" {
// 4 signed int8 weights (packed in v) against 4 fp16 inputs held as 2 pairs
__device__ __forceinline__ float q8d4(unsigned int v, const __half2* __restrict__ xr2) {
    const float2 a = __half22float2(xr2[0]), b = __half22float2(xr2[1]);
    return (signed char)(v & 255) * a.x + (signed char)((v >> 8) & 255) * a.y
         + (signed char)((v >> 16) & 255) * b.x + (signed char)(v >> 24) * b.y;
}

// Q8_0 matrix-vector for rows packed by q8_repack_rows: per row
// [nblk fp16 scales][nblk*32 int8], so weights stream as 16-byte vectors (the
// GGUF's [scale][32 bytes] blocks forced byte loads: 37 GB/s on the output head).
// x (k, in_n) is staged once per block in shared memory as half2 pairs with a
// padded stride of 9 pairs per 16 weights: a lane reads the 16 inputs of its own
// weight vector, and unpadded all lanes hit two banks (40 ms -> ~8 ms at k=8).
// When the staged rows would not fit in 48 KB (stage == 0) x is read from global.
__global__ void q8_gemv_wv(const unsigned char* __restrict__ w,
                           const __half* __restrict__ x,
                           float* __restrict__ y,                 // (k, out_n)
                           int out_n, int in_n, int k, int stage) {
    extern __shared__ __half xs8[];                   // k * (in_n/16) * 9 half2
    const int groups = in_n >> 4, pairs = groups * 9;
    const __half2* x2 = (const __half2*)x;
    __half2* xs2 = (__half2*)xs8;
    if (stage) {
        for (int c = threadIdx.x; c < k * groups * 8; c += blockDim.x) {
            const int g = c & 7, rest = c >> 3;        // c = token*groups*8 + group*8 + pair
            xs2[(rest / groups) * pairs + (rest % groups) * 9 + g] = x2[c];
        }
        __syncthreads();
    }
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    int nblk = in_n >> 5;
    for (int r = warp; r < out_n; r += nwarps) {
        const unsigned char* row = w + (long long)r * (nblk * 34);
        const __half* sc = (const __half*)row;
        const uint4* qv = (const uint4*)(row + nblk * 2);
        float acc[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.f;
        for (int b4 = lane; b4 < nblk * 2; b4 += 32) {
            const float d = __half2float(sc[b4 >> 1]);
            const uint4 v = qv[b4];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i >= k) break;
                const __half2* xr2 = stage ? (xs2 + i * pairs + b4 * 9)
                                           : (x2 + i * (in_n >> 1) + b4 * 8);
                acc[i] += d * (q8d4(v.x, xr2) + q8d4(v.y, xr2 + 2) + q8d4(v.z, xr2 + 4) + q8d4(v.w, xr2 + 6));
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i >= k) break;
            float a = acc[i];
            #pragma unroll
            for (int o = 16; o; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
            if (lane == 0) y[(long long)i * out_n + r] = a;
        }
    }
}

}  // extern C

// E2M1 code value doubled (ggml's kvalues_mxfp4: 0, 1, 2, 3, 4, 6, 8, 12); every user pairs
// it with the halved UE4M3 scale (UE, ue4m3), as ggml does
__device__ __forceinline__ float e2m1f(unsigned char q) {
    int sg = q >> 3, e = (q >> 1) & 3, m = q & 1;
    float v = (e == 0) ? (m ? 1.f : 0.f) : (2.f + m) * (float)(1 << (e - 1));
    return sg ? -v : v;
}

// E2M1 magnitude x2 ({0,1,2,3,4,6,8,12}), ggml's kvalues_mxfp4, from the low 3 code bits via
// one nibble table; paired with the halved UE4M3 scale (UE), as e2m1f is. The sign bit is
// applied by sprod. No shared-memory table: a 16-entry table indexed at random by 32 lanes
// is a bank conflict on every lookup, and a wider one costs occupancy.
__device__ __forceinline__ float e2m1x2(unsigned q) {
    const unsigned T = 0xC8643210u;
    return (float)((T >> (4 * (q & 7))) & 15);
}

// signed E2M1 x2 as float: magnitude table, sign applied to the float's sign bit
__device__ __forceinline__ float sprod(unsigned q) {
    return __int_as_float(__float_as_int(e2m1x2(q)) ^ ((q & 8) << 28));
}
extern "C" {
// E2M1 codes doubled, for the halved ue4m3() scale
__constant__ float KV[16] = {0.f,1.f,2.f,3.f,4.f,6.f,8.f,12.f,-0.f,-1.f,-2.f,-3.f,-4.f,-6.f,-8.f,-12.f};

__device__ __inline__ float ue4m3(unsigned char x) {
    if (x == 0 || x == 0x7F) return 0.f;
    int e = (x >> 3) & 0xF, m = x & 7;
    float r = (e == 0) ? ldexpf((float)m, -9) : ldexpf(1.f + m / 8.f, e - 7);
    return r * 0.5f;
}

__global__ void nvfp4_dequant(const unsigned char* __restrict__ raw,
                              float alpha,
                              __half* __restrict__ out,
                              long long nblocks) {
    long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const unsigned char* blk = raw + b * 36;
    float d[4];
    for (int s2 = 0; s2 < 4; ++s2) d[s2] = ue4m3(blk[s2]) * alpha;
    __half* o = out + b * 64;
    for (int j = 0; j < 32; ++j) {
        unsigned char q = blk[4 + j];
        int s2 = j >> 3, r = j & 7;
        o[s2 * 16 + r]     = __float2half(KV[q & 0xF] * d[s2]);
        o[s2 * 16 + 8 + r] = __float2half(KV[q >> 4]   * d[s2]);
    }
}
__global__ void w4_gemv_batch(const unsigned char* __restrict__ arena,
                              const long long* __restrict__ offs,
                              const float* __restrict__ alphas,
                              const float* __restrict__ UE,
                              const __half* __restrict__ x,   // (nexp, cols) row per expert
                              float* __restrict__ y,          // (nexp, rows)
                              int cols, int rows, int nblk_row, int nexp) {
    extern __shared__ __half xs[];       // nexp * cols halves
    int n = nexp * cols;
    for (int c = threadIdx.x; c < n; c += blockDim.x) xs[c] = x[c];
    __syncthreads();
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    int per = rows * nexp;
    for (int w = warp; w < per; w += nwarps) {
        int i = w / rows;
        int row = w - i * rows;
        const unsigned int* u = (const unsigned int*)(arena + offs[i] + (long long)row * nblk_row * 36);
        const __half* xr = xs + i * cols;
        float acc = 0.f;
        for (int bl = lane; bl < nblk_row; bl += 32) {
            const unsigned int* ub = u + bl * 9;
            float a = alphas[i];
            float d0 = UE[ub[0] & 255] * a, d1 = UE[(ub[0] >> 8) & 255] * a;
            float d2 = UE[(ub[0] >> 16) & 255] * a, d3 = UE[(ub[0] >> 24) & 255] * a;
            #pragma unroll
            for (int w2 = 1; w2 < 9; ++w2) {
                unsigned int qw = ub[w2];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int j = (w2 - 1) * 4 + c;
                    int s2 = j >> 3, r = j & 7;
                    float d = s2 == 0 ? d0 : (s2 == 1 ? d1 : (s2 == 2 ? d2 : d3));
                    unsigned char q = (qw >> (8 * c)) & 255;
                    int base = bl * 64 + s2 * 16 + r;
                    acc += KV[q & 0xF] * d * __half2float(xr[base])
                         + KV[q >> 4]   * d * __half2float(xr[base + 8]);
                }
            }
        }
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
        if (lane == 0) y[(long long)i * rows + row] = acc;
    }
}

__global__ void w4_gemv_ids(const unsigned char* __restrict__ arena,
                            long long base, long long stride,
                            const float* __restrict__ UE,
                            const float* __restrict__ alpha_row,   // 128 per block
                            const long long* __restrict__ ids,     // (k,) device
                            const __half* __restrict__ x,          // (k, cols)
                            float* __restrict__ y,                 // (k, rows)
                            int cols, int rows, int nblk_row, int k) {
    extern __shared__ __half xs[];
    int n = k * cols;
    for (int c = threadIdx.x; c < n; c += blockDim.x) xs[c] = x[c];
    __syncthreads();
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    int per = rows * k;
    for (int w = warp; w < per; w += nwarps) {
        int i = w / rows;
        int row = w - i * rows;
        int e = (int)ids[i];
        const unsigned int* u = (const unsigned int*)(arena + base + (long long)e * stride
                                                      + (long long)row * nblk_row * 36);
        const __half* xr = xs + i * cols;
        float a = alpha_row[e];
        float acc = 0.f;
        for (int bl = lane; bl < nblk_row; bl += 32) {
            const unsigned int* ub = u + bl * 9;
            float d0 = UE[ub[0] & 255] * a, d1 = UE[(ub[0] >> 8) & 255] * a;
            float d2 = UE[(ub[0] >> 16) & 255] * a, d3 = UE[(ub[0] >> 24) & 255] * a;
            #pragma unroll
            for (int w2 = 1; w2 < 9; ++w2) {
                unsigned int qw = ub[w2];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int j = (w2 - 1) * 4 + c;
                    int s2 = j >> 3, r = j & 7;
                    float d = s2 == 0 ? d0 : (s2 == 1 ? d1 : (s2 == 2 ? d2 : d3));
                    unsigned char q = (qw >> (8 * c)) & 255;
                    int bcol = bl * 64 + s2 * 16 + r;
                    acc += e2m1f(q & 0xF) * d * __half2float(xr[bcol])
                         + e2m1f(q >> 4)   * d * __half2float(xr[bcol + 8]);
                }
            }
        }
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
        if (lane == 0) y[(long long)i * rows + row] = acc;
    }
}

__global__ void q8_gemv_ids(const unsigned char* __restrict__ arena,
                            long long base, long long stride,
                            const long long* __restrict__ ids,
                            const __half* __restrict__ x,          // (k, cols)
                            float* __restrict__ y,                 // (k, rows)
                            int cols, int rows, int k) {
    extern __shared__ __half xs[];
    int n = k * cols;
    for (int c = threadIdx.x; c < n; c += blockDim.x) xs[c] = x[c];
    __syncthreads();
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    int per = rows * k;
    int nblk_row = cols >> 5;                     // 32 elems per Q8_0 block (34 B)
    for (int w = warp; w < per; w += nwarps) {
        int i = w / rows;
        int row = w - i * rows;
        int e = (int)ids[i];
        const unsigned char* rp = arena + base + (long long)e * stride
                                  + (long long)row * nblk_row * 34;
        const __half* xr = xs + i * cols;
        float acc = 0.f;
        for (int bl = lane; bl < nblk_row; bl += 32) {
            const unsigned char* b = rp + bl * 34;
            float d = __half2float(*((const __half*)b));
            const signed char* q = (const signed char*)(b + 2);
            int c0 = bl * 32;
            #pragma unroll
            for (int c = 0; c < 32; c += 4) {
                acc += (q[c] * __half2float(xr[c0 + c])
                      + q[c + 1] * __half2float(xr[c0 + c + 1])
                      + q[c + 2] * __half2float(xr[c0 + c + 2])
                      + q[c + 3] * __half2float(xr[c0 + c + 3])) * d;
            }
        }
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
        if (lane == 0) y[(long long)i * rows + row] = acc;
    }
}

// FP32 matrix-vector product for the router ("routing runs in fp32"); one warp per output
// FP32 matrix-vector product for the router ("routing runs in fp32"); one warp per output row
// of one input row: x (rows, in_n) -> y (rows, gridDim.x), rows = 1 for a single token
__global__ void gemv_f32(const float* __restrict__ w, const float* __restrict__ x,
                         float* __restrict__ y, int in_n) {
    const float* row = w + (long long)blockIdx.x * in_n;
    const float* xr = x + (long long)blockIdx.y * in_n;
    float acc = 0.f;
    for (int c = threadIdx.x; c < in_n; c += 32) acc += row[c] * xr[c];
    #pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (threadIdx.x == 0) y[(long long)blockIdx.y * gridDim.x + blockIdx.x] = acc;
}

__global__ void gemv_h(const __half* __restrict__ w,   // (out, in) fp16
                       const __half* __restrict__ x,   // (in,)
                       float* __restrict__ y,          // (out,)
                       int out_n, int in_n) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int r = warp; r < out_n; r += nwarps) {
        const __half* wr = w + (long long)r * in_n;
        float acc = 0.f;
        for (int c = lane; c < in_n; c += 32)
            acc += __half2float(wr[c]) * __half2float(x[c]);
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
        if (lane == 0) y[r] = acc;
    }
}

__global__ void gemv_hb(const __half* __restrict__ w,  // batched: (k, out, in)
                        const __half* __restrict__ x,  // (k, in)
                        float* __restrict__ y,         // (k, out)
                        int out_n, int in_n, int k) {
    extern __shared__ __half xs[];
    int n = k * in_n;
    for (int c = threadIdx.x; c < n; c += blockDim.x) xs[c] = x[c];
    __syncthreads();
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    int per = out_n * k;
    for (int w2 = warp; w2 < per; w2 += nwarps) {
        int i = w2 / out_n, r = w2 - i * out_n;
        const __half* wr = w + ((long long)i * out_n + r) * in_n;
        const __half* xr = xs + (long long)i * in_n;
        float acc = 0.f;
        for (int c = lane; c < in_n; c += 32)
            acc += __half2float(wr[c]) * __half2float(xr[c]);
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
        if (lane == 0) y[(long long)i * out_n + r] = acc;
    }
}

// ---- quantised KV (INK2_KV=k8v4) ------------------------------------------------------
// One (token, kv head) row of head_dim 128 is self-contained so every reader streams a row:
//   K: 136 bytes = 128 int8 (Q8_0-style, one fp16 scale per 32 elements, x = q * d)
//                   then 4 fp16 scales
//   V:  72 bytes =  64 bytes of nibbles (byte j = elements 2j | 2j+1 << 4, Q4_0-style, x = (q-8) * d)
//                   then 4 fp16 scales
// Scales are fp16 STORAGE only; every dequant is float(q) * float(d) in FP32 (sm_61 fp16 math is
// 1/64 rate, never used). Quantise on store: round with the already-rounded fp16 scale.
#define KQ_ROW 136
#define VQ_ROW 72
__device__ __forceinline__ float kq_at(const unsigned char* __restrict__ r, int c) {
    return (float)(signed char)r[c] * __half2float(((const __half*)(r + 128))[c >> 5]);
}
__device__ __forceinline__ float vq_at(const unsigned char* __restrict__ r, int c) {
    unsigned int b = r[c >> 1];
    b = (c & 1) ? (b >> 4) : (b & 15u);
    return (float)((int)b - 8) * __half2float(((const __half*)(r + 64))[c >> 5]);
}
// warp quantises one 128-wide row: lane holds elements 4*lane..4*lane+3, 8 lanes per 32-block
__device__ __forceinline__ void kq_store_row(const float* __restrict__ src, unsigned char* __restrict__ dst, int lane) {
    const float4 x = *(const float4*)(src + lane * 4);
    float a = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
    #pragma unroll
    for (int o = 4; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const __half dh = __float2half_rn(a / 127.f);
    const float d = __half2float(dh), id = d > 0.f ? 1.f / d : 0.f;
    int q0 = max(-127, min(127, __float2int_rn(x.x * id))), q1 = max(-127, min(127, __float2int_rn(x.y * id)));
    int q2 = max(-127, min(127, __float2int_rn(x.z * id))), q3 = max(-127, min(127, __float2int_rn(x.w * id)));
    *(unsigned int*)(dst + lane * 4) = (unsigned int)(q0 & 255) | ((unsigned int)(q1 & 255) << 8)
                                     | ((unsigned int)(q2 & 255) << 16) | ((unsigned int)(q3 & 255) << 24);
    if ((lane & 7) == 0) ((__half*)(dst + 128))[lane >> 3] = dh;
}
__device__ __forceinline__ void vq_store_row(const float* __restrict__ src, unsigned char* __restrict__ dst, int lane) {
    const float4 x = *(const float4*)(src + lane * 4);
    float m = x.x;
    if (fabsf(x.y) > fabsf(m)) m = x.y;
    if (fabsf(x.z) > fabsf(m)) m = x.z;
    if (fabsf(x.w) > fabsf(m)) m = x.w;
    #pragma unroll
    for (int o = 4; o; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, o);
        if (fabsf(om) > fabsf(m) || (fabsf(om) == fabsf(m) && om > m)) m = om;
    }
    const __half dh = __float2half_rn(m / -8.f);
    const float d = __half2float(dh), id = d != 0.f ? 1.f / d : 0.f;
    int q0 = max(0, min(15, (int)floorf(x.x * id + 8.5f))), q1 = max(0, min(15, (int)floorf(x.y * id + 8.5f)));
    int q2 = max(0, min(15, (int)floorf(x.z * id + 8.5f))), q3 = max(0, min(15, (int)floorf(x.w * id + 8.5f)));
    *(unsigned short*)(dst + lane * 2) = (unsigned short)(q0 | (q1 << 4) | (q2 << 8) | (q3 << 12));
    if ((lane & 7) == 0) ((__half*)(dst + 64))[lane >> 3] = dh;
}
// ring stores. grid: one warp per (row, kv head)
__global__ void store_k_q(unsigned char* __restrict__ dst, const float* __restrict__ src,
                          const int* __restrict__ pos_dev, int nkv, int T) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= nkv) return;
    kq_store_row(src + (long long)w * 128, dst + ((long long)(pos_dev[0] % T) * nkv + w) * KQ_ROW, lane);
}
__global__ void store_v_q(unsigned char* __restrict__ dst, const float* __restrict__ src,
                          const int* __restrict__ pos_dev, int nkv, int T) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w >= nkv) return;
    vq_store_row(src + (long long)w * 128, dst + ((long long)(pos_dev[0] % T) * nkv + w) * VQ_ROW, lane);
}
__global__ void store_k_q_batch(unsigned char* __restrict__ dst, const float* __restrict__ src,
                                const int* __restrict__ pos, int nkv, int T, int B) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31, slot = blockIdx.y;
    if (w >= nkv || slot >= B) return;
    kq_store_row(src + ((long long)slot * nkv + w) * 128,
                 dst + (((long long)slot * T + pos[slot] % T) * nkv + w) * KQ_ROW, lane);
}
__global__ void store_v_q_batch(unsigned char* __restrict__ dst, const float* __restrict__ src,
                                const int* __restrict__ pos, int nkv, int T, int B) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31, slot = blockIdx.y;
    if (w >= nkv || slot >= B) return;
    vq_store_row(src + ((long long)slot * nkv + w) * 128,
                 dst + (((long long)slot * T + pos[slot] % T) * nkv + w) * VQ_ROW, lane);
}
// staging (prefill / verify window): n rows of 128 floats -> n quantised rows
__global__ void quant_rows_k(unsigned char* __restrict__ dst, const float* __restrict__ src, int n) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w < n) kq_store_row(src + (long long)w * 128, dst + (long long)w * KQ_ROW, lane);
}
__global__ void quant_rows_v(unsigned char* __restrict__ dst, const float* __restrict__ src, int n) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (w < n) vq_store_row(src + (long long)w * 128, dst + (long long)w * VQ_ROW, lane);
}
__global__ void zero_bytes(unsigned char* __restrict__ a, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = 0;
}
// score of one (head, token): lane reads 4 consecutive K bytes (one 32-bit load) and one scale
__device__ __forceinline__ float kq_dot(const float* __restrict__ qf, const unsigned char* __restrict__ kr, int lane) {
    const unsigned int w = *(const unsigned int*)(kr + lane * 4);
    const float d = __half2float(((const __half*)(kr + 128))[lane >> 3]);
    float acc = (float)(signed char)(w & 255) * d * qf[0];
    acc += (float)(signed char)((w >> 8) & 255) * d * qf[1];
    acc += (float)(signed char)((w >> 16) & 255) * d * qf[2];
    acc += (float)(signed char)(w >> 24) * d * qf[3];
    return acc;
}
__global__ void attn_scores_q(const __half* __restrict__ q, const unsigned char* __restrict__ K,
                              float* __restrict__ att, int nh, int nkv, int hd, int T, int rep) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    float scale = rsqrtf((float)hd);
    int per = nh * T;
    for (int w2 = warp; w2 < per; w2 += nwarps) {
        int h = w2 / T, t = w2 - h * T, kv = h / rep;
        const __half* qh = q + (long long)h * hd + lane * 4;
        const float qf[4] = {__half2float(qh[0]), __half2float(qh[1]), __half2float(qh[2]), __half2float(qh[3])};
        float acc = kq_dot(qf, K + ((long long)t * nkv + kv) * KQ_ROW, lane);
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
        if (lane == 0) att[(long long)h * T + t] = acc * scale;
    }
}
__global__ void attn_scores_batch_q(const __half* __restrict__ q, const unsigned char* __restrict__ K,
                                    float* __restrict__ att, int nh, int nkv, int hd, int T, int rep, int B) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    int slot = blockIdx.y;
    if (slot >= B) return;
    float scale = rsqrtf((float)hd);
    int per = nh * T;
    for (int w = warp; w < per; w += nwarps) {
        int h = w / T, t = w - h * T, kv = h / rep;
        const __half* qh = q + ((long long)slot * nh + h) * hd + lane * 4;
        const float qf[4] = {__half2float(qh[0]), __half2float(qh[1]), __half2float(qh[2]), __half2float(qh[3])};
        float acc = kq_dot(qf, K + (((long long)slot * T + t) * nkv + kv) * KQ_ROW, lane);
        #pragma unroll
        for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) att[((long long)slot * nh + h) * T + t] = acc * scale;
    }
}
// V stage: one block per (head[, slot]); AOQ_S warps each take every AOQ_S-th key, a lane owns 4 consecutive
// channels (one 16-bit nibble load + one scale per key); partials add in fixed order -> deterministic, and the
// single and slot-batched kernels are the same code (bitwise equal rows)
#define AOQ_S 8
__device__ __forceinline__ void attn_out_q_body(const float* __restrict__ ph, const unsigned char* __restrict__ V,
                                                float* __restrict__ orow, int nkv, int T, int kv) {
    __shared__ float sm[AOQ_S][128];
    const int tid = threadIdx.x, s = tid >> 5, lane = tid & 31;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int t = s; t < T; t += AOQ_S) {
        const unsigned char* vr = V + ((long long)t * nkv + kv) * VQ_ROW;
        const unsigned int pr = *(const unsigned short*)(vr + lane * 2);
        const float dv = __half2float(((const __half*)(vr + 64))[lane >> 3]);
        const float pt = ph[t];
        a0 += pt * ((float)((int)(pr & 15u) - 8) * dv);
        a1 += pt * ((float)((int)((pr >> 4) & 15u) - 8) * dv);
        a2 += pt * ((float)((int)((pr >> 8) & 15u) - 8) * dv);
        a3 += pt * ((float)((int)((pr >> 12) & 15u) - 8) * dv);
    }
    sm[s][lane * 4] = a0; sm[s][lane * 4 + 1] = a1; sm[s][lane * 4 + 2] = a2; sm[s][lane * 4 + 3] = a3;
    __syncthreads();
    if (tid < 128) {
        float acc = sm[0][tid];
        #pragma unroll
        for (int w = 1; w < AOQ_S; ++w) acc += sm[w][tid];
        orow[tid] = acc;
    }
}
// grid (nh), block 32 * AOQ_S
__global__ void attn_out_q(const float* __restrict__ p, const unsigned char* __restrict__ V,
                           float* __restrict__ o, int nh, int nkv, int hd, int T, int rep) {
    const int h = blockIdx.x;
    attn_out_q_body(p + (long long)h * T, V, o + (long long)h * hd, nkv, T, h / rep);
}
// grid (nh, B), block 32 * AOQ_S
__global__ void attn_out_batch_q(const float* __restrict__ p, const unsigned char* __restrict__ V,
                                 float* __restrict__ o, int nh, int nkv, int hd, int T, int rep, int B) {
    const int h = blockIdx.x, slot = blockIdx.y;
    if (slot >= B) return;
    attn_out_q_body(p + ((long long)slot * nh + h) * T, V + (long long)slot * T * nkv * VQ_ROW,
                    o + ((long long)slot * nh + h) * hd, nkv, T, h / rep);
}

__global__ void attn_scores(const __half* __restrict__ q,    // (nh, hd)
                            const __half* __restrict__ K,    // (T, nkv, hd)
                            float* __restrict__ att,         // (nh, T)
                            int nh, int nkv, int hd, int T, int rep) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    float scale = rsqrtf((float)hd);
    int per = nh * T;
    for (int w2 = warp; w2 < per; w2 += nwarps) {
        int h = w2 / T, t = w2 - h * T;
        int kv = h / rep;
        const __half* qh = q + (long long)h * hd;
        const __half* kh = K + ((long long)t * nkv + kv) * hd;
        float acc = 0.f;
        for (int c = lane; c < hd; c += 32)
            acc += __half2float(qh[c]) * __half2float(kh[c]);
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
        if (lane == 0) att[(long long)h * T + t] = acc * scale;
    }
}

__global__ void attn_out(const float* __restrict__ p,       // (nh, T)
                         const __half* __restrict__ V,      // (T, nkv, hd) token-major
                         float* __restrict__ o,             // (nh, hd)
                         int nh, int nkv, int hd, int T, int rep) {
    // one thread per (h, c): streams its V column; 3072 threads
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = nh * hd;
    if (i >= n) return;
    int h = i / hd, c = i - h * hd;
    int kv = h / rep;
    const float* ph = p + (long long)h * T;
    float acc = 0.f;
    for (int t = 0; t < T; ++t)
        acc += ph[t] * __half2float(V[((long long)t * nkv + kv) * hd + c]);
    o[i] = acc;
}

__global__ void store_rows_t(__half* __restrict__ dst,      // (T, nkv, hd) token-major
                             const float* __restrict__ src, // (nkv, hd) f32
                             const int* __restrict__ pos_dev,
                             int nkv, int hd, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = nkv * hd;
    if (i < n) dst[(long long)(pos_dev[0] % T) * n + i] = __float2half(src[i]);
}

__global__ void store_rows_batch(__half* __restrict__ dst, const float* __restrict__ src,
                                 const int* __restrict__ pos, int cols, int T, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int slot = blockIdx.y;
    if (i >= cols || slot >= B) return;
    dst[(((long long)slot * T + pos[slot] % T) * cols) + i] = __float2half(src[(long long)slot * cols + i]);
}

__global__ void store_rows_t_batch(__half* __restrict__ dst, const float* __restrict__ src,
                                   const int* __restrict__ pos, int nkv, int hd, int T, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int slot = blockIdx.y;
    int n = nkv * hd;
    if (i >= n || slot >= B) return;
    dst[((long long)slot * T + pos[slot] % T) * n + i] = __float2half(src[(long long)slot * n + i]);
}

__global__ void embed_row_batch(const unsigned char* __restrict__ q8,
                                const int* __restrict__ tok, float* __restrict__ out,
                                int n_emb, int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int slot = blockIdx.y;
    if (b >= n_emb / 32 || slot >= B) return;
    long long row = (long long)tok[slot] * (n_emb / 32) + b;
    const unsigned char* p = q8 + row * 34;
    float d = __half2float(*((const __half*)p));
    out[(long long)slot * n_emb + b * 32] = d * ((const signed char*)p)[2];
    #pragma unroll
    for (int c = 1; c < 32; ++c)
        out[(long long)slot * n_emb + b * 32 + c] = d * ((const signed char*)p)[2 + c];
}

// w4_gemv_tbl4: decode-path expert GEMV, built for card-resident rows.
// One block serves one expert slot and each warp computes one output row. The
// expert's input row is staged once per block in shared memory as float, with a
// padded stride of 66 per 64-weight block: neighbouring lanes work on different
// blocks at the same offset, and unpadded every x load was a 32-way bank
// conflict (measured 727 -> 341 us for the 23 MB gate/up call). A lane's work
// unit is four plane words of one block, issued together so the loads overlap;
// the block's UE4M3 scale word arrives by a warp-uniform shuffle. Weights decode
// arithmetically (e2m1x2, sign folded into the product), products are exact
// E2M1 x fp16 in fp32: the same arithmetic as the table-based kernels.
// Launch: blockDim multiple of 32, grid k*ceil(rows/(blockDim/32)),
// dynamic shared memory (cols/64)*66*4 bytes.
__global__ void w4_gemv_tbl4(const unsigned char* __restrict__ arena_dev,
                             const unsigned char* __restrict__ arena_host,
                             const long long* __restrict__ off_tbl,
                             const float* __restrict__ alpha_tbl,
                             const float* __restrict__ UE,
                             const long long* __restrict__ ids,     // (k,)
                             const __half* __restrict__ x,          // (k, cols)
                             float* __restrict__ y,                 // (k, rows)
                             int cols, int rows, int nblk_row, int k, int ib) {
    extern __shared__ float xs4[];                    // (cols/64) * 66 floats
    const int tid = threadIdx.x, lane = tid & 31, warps = blockDim.x >> 5;
    const int bpr = (rows + warps - 1) / warps;       // blocks per expert
    const int i = blockIdx.x / bpr;
    if (i >= k) return;
    for (int c = tid; c < cols; c += blockDim.x)
        xs4[(c >> 6) * 66 + (c & 63)] = __half2float(x[(long long)i * cols + c]);
    __syncthreads();
    const int row = (blockIdx.x - i * bpr) * warps + (tid >> 5);
    if (row >= rows) return;
    const int e = (int)ids[i];
    if (e < 0) {                                      // pick served on the CPU (cpu_assign)
        if (lane == 0) y[(long long)i * rows + row] = 0.f;
        return;
    }
    const long long o = off_tbl[(long long)ib * 128 + e];
    const unsigned int* base = (const unsigned int*)((o >= 0 ? arena_dev + o : arena_host + (-o - 1))
                                                      + (long long)row * nblk_row * 36);
    const float a = alpha_tbl[(long long)ib * 128 + e];
    float acc = 0.f;
    // Work unit = four plane words of one 64-weight block (planes 4g+1..4g+4, g in {0,1}),
    // so each lane has all of its loads in flight at once: a warp-serial word loop was
    // latency-bound (one 128-byte load outstanding per warp). Units are dealt
    // round-robin; chunks of <= 48 blocks = 96 units fit three rounds per lane.
    for (int c0 = 0; c0 < nblk_row; c0 += 48) {
        const int nb = min(nblk_row - c0, 48), nu = nb * 2;
        unsigned int qw[3][4];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int u = lane + 32 * r;
            if (u < nu) {
                const int bl = c0 + (u >> 1), g = u & 1;
                #pragma unroll
                for (int j = 0; j < 4; ++j) qw[r][j] = base[(4 * g + 1 + j) * nblk_row + bl];
            }
        }
        unsigned int su0 = 0, su1 = 0;                // this lane's share of the scale plane
        if (lane < nb) su0 = base[c0 + lane];
        if (lane + 32 < nb) su1 = base[c0 + lane + 32];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            // unit u = lane + 32r sits in chunk-block u >> 1 = (lane >> 1) + 16r: rounds
            // 0/1 read the first 32 scale words, round 2 the next 16. Both the source
            // lane and the variable are uniform per round, so the shuffle is warp-wide.
            const int src = ((lane >> 1) + 16 * (r & 1)) & 31;
            const unsigned int su = __shfl_sync(0xffffffffu, r == 2 ? su1 : su0, src);
            const int u = lane + 32 * r;
            if (u >= nu) continue;
            const int bl = c0 + (u >> 1), g = u & 1;
            const float d0 = UE[su & 255] * a, d1 = UE[(su >> 8) & 255] * a;
            const float d2 = UE[(su >> 16) & 255] * a, d3 = UE[(su >> 24) & 255] * a;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int wq = 4 * g + j, s2 = wq >> 1, r0 = (wq & 1) * 4;   // one scale group
                const float* xg = xs4 + bl * 66 + s2 * 16 + r0;
                const float2 xl01 = *(const float2*)xg, xl23 = *(const float2*)(xg + 2);
                const float2 xh01 = *(const float2*)(xg + 8), xh23 = *(const float2*)(xg + 10);
                const unsigned int q = qw[r][j];
                const unsigned int q0 = q & 255, q1 = (q >> 8) & 255, q2 = (q >> 16) & 255, q3 = q >> 24;
                const float m = sprod(q0 >> 4) * xh01.x + sprod(q1 >> 4) * xh01.y
                              + sprod(q2 >> 4) * xh23.x + sprod(q3 >> 4) * xh23.y
                              + sprod(q0 & 15) * xl01.x + sprod(q1 & 15) * xl01.y
                              + sprod(q2 & 15) * xl23.x + sprod(q3 & 15) * xl23.y;
                acc += m * (s2 == 0 ? d0 : (s2 == 1 ? d1 : (s2 == 2 ? d2 : d3)));
            }
        }
    }
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
    if (lane == 0) y[(long long)i * rows + row] = acc;
}


// w4_gemv_tbl4p: w4_gemv_tbl4 with W4P_RPW rows per warp. A block serves one expert and
// W4P_RPW * warps consecutive rows; the expert lookup and the x staging are paid once per
// block, and each warp issues row k+1's weight loads before it computes row k, so DRAM
// stays busy across rows (one row per warp left each warp's life as a chain of three
// dependent memory latencies, the card at ~50% of its read roofline). The per-row
// accumulation order is w4_gemv_tbl4's, so results are bitwise identical. Needs
// nblk_row <= 48 (cols <= 3072: every decode call); the host falls back otherwise.
#define W4P_RPW 2
__device__ __forceinline__ void w4p_load(const unsigned int* __restrict__ base, int nblk_row, int lane,
                                         unsigned int (&qw)[3][4], unsigned int& su0, unsigned int& su1) {
    const int nu = nblk_row * 2;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int u = lane + 32 * r;
        if (u < nu) {
            const int bl = u >> 1, g = u & 1;
            #pragma unroll
            for (int j = 0; j < 4; ++j) qw[r][j] = base[(4 * g + 1 + j) * nblk_row + bl];
        }
    }
    su0 = 0; su1 = 0;
    if (lane < nblk_row) su0 = base[lane];
    if (lane + 32 < nblk_row) su1 = base[lane + 32];
}
__device__ __forceinline__ float w4p_dot(const unsigned int (&qw)[3][4], unsigned int su0, unsigned int su1,
                                         const float* __restrict__ UE, float a, const float* xs4,
                                         int nblk_row, int lane) {
    const int nu = nblk_row * 2;
    float acc = 0.f;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int src = ((lane >> 1) + 16 * (r & 1)) & 31;
        const unsigned int su = __shfl_sync(0xffffffffu, r == 2 ? su1 : su0, src);
        const int u = lane + 32 * r;
        if (u >= nu) continue;
        const int bl = (u >> 1), g = u & 1;
        const float d0 = UE[su & 255] * a, d1 = UE[(su >> 8) & 255] * a;
        const float d2 = UE[(su >> 16) & 255] * a, d3 = UE[(su >> 24) & 255] * a;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int wq = 4 * g + j, s2 = wq >> 1, r0 = (wq & 1) * 4;
            const float* xg = xs4 + bl * 66 + s2 * 16 + r0;
            const float2 xl01 = *(const float2*)xg, xl23 = *(const float2*)(xg + 2);
            const float2 xh01 = *(const float2*)(xg + 8), xh23 = *(const float2*)(xg + 10);
            const unsigned int q = qw[r][j];
            const unsigned int q0 = q & 255, q1 = (q >> 8) & 255, q2 = (q >> 16) & 255, q3 = q >> 24;
            const float m = sprod(q0 >> 4) * xh01.x + sprod(q1 >> 4) * xh01.y
                          + sprod(q2 >> 4) * xh23.x + sprod(q3 >> 4) * xh23.y
                          + sprod(q0 & 15) * xl01.x + sprod(q1 & 15) * xl01.y
                          + sprod(q2 & 15) * xl23.x + sprod(q3 & 15) * xl23.y;
            acc += m * (s2 == 0 ? d0 : (s2 == 1 ? d1 : (s2 == 2 ? d2 : d3)));
        }
    }
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
    return acc;
}
__global__ void w4_gemv_tbl4p(const unsigned char* __restrict__ arena_dev,
                              const unsigned char* __restrict__ arena_host,
                              const long long* __restrict__ off_tbl,
                              const float* __restrict__ alpha_tbl,
                              const float* __restrict__ UE,
                              const long long* __restrict__ ids,
                              const __half* __restrict__ x,
                              float* __restrict__ y,
                              int cols, int rows, int nblk_row, int k, int ib) {
    extern __shared__ float xs4[];
    const int tid = threadIdx.x, lane = tid & 31, warps = blockDim.x >> 5, w = tid >> 5;
    const int rpb = warps * W4P_RPW, bpr = (rows + rpb - 1) / rpb;
    const int i = blockIdx.x / bpr, bi = blockIdx.x - i * bpr;
    if (i >= k) return;
    const int e = (int)ids[i];
    const int row0 = bi * rpb + w;
    if (e < 0) {                                      // pick served on the CPU (cpu_assign)
        if (lane == 0)
            for (int q = 0; q < W4P_RPW; ++q)
                if (row0 + q * warps < rows) y[(long long)i * rows + row0 + q * warps] = 0.f;
        return;
    }
    const long long o = off_tbl[(long long)ib * 128 + e];
    const unsigned char* rb = o >= 0 ? arena_dev + o : arena_host + (-o - 1);
    const float a = alpha_tbl[(long long)ib * 128 + e];
    const long long rstride = (long long)nblk_row * 36;
    unsigned int cur[3][4], nxt[3][4], cs0, cs1, ns0 = 0, ns1 = 0;
    if (row0 < rows) w4p_load((const unsigned int*)(rb + row0 * rstride), nblk_row, lane, cur, cs0, cs1);
    for (int c = tid; c < cols; c += blockDim.x)
        xs4[(c >> 6) * 66 + (c & 63)] = __half2float(x[(long long)i * cols + c]);
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < W4P_RPW; ++q) {
        const int row = row0 + q * warps;
        if (row >= rows) break;
        const bool more = (q + 1 < W4P_RPW) && (row + warps < rows);
        if (more) w4p_load((const unsigned int*)(rb + (row + warps) * rstride), nblk_row, lane, nxt, ns0, ns1);
        const float acc = w4p_dot(cur, cs0, cs1, UE, a, xs4, nblk_row, lane);
        if (lane == 0) y[(long long)i * rows + row] = acc;
        if (more) {
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int j = 0; j < 4; ++j) cur[r][j] = nxt[r][j];
            cs0 = ns0; cs1 = ns1;
        }
    }
}

// ---- dp4a path (INK2_DP4A): int8-quantised activations, weights stay NVFP4/Q8, like ggml's MMVQ ----
// quant_x8: x (rows, cols) fp16 -> xq int8 + one fp32 scale per 32 elements (scale = amax/127,
// q = rint(x * 127/amax)). One warp per 32-block. perm != 0 stores each 16-group in the order
// the NVFP4 dp4a kernel reads it: position 2p = element p, 2p+1 = element p+8 (p = 0..7), so
// the byte-perm expansion of a weight word's nibbles lines up with one int of x.
__global__ void quant_x8(const __half* __restrict__ x, signed char* __restrict__ xq,
                         float* __restrict__ xs, int nblk, int perm,
                         signed char* __restrict__ xq2) {
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (wid >= nblk) return;
    const float v = __half2float(x[(long long)wid * 32 + lane]);
    float am = fabsf(v);
    #pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float inv = am > 0.f ? 127.f / am : 0.f;
    const int q = (int)rintf(v * inv);
    int pos = lane;
    if (perm) { const int e = lane & 15; pos = (lane & 16) + (e < 8 ? 2 * e : 2 * (e - 8) + 1); }
    xq[(long long)wid * 32 + pos] = (signed char)q;
    if (xq2) {                                   // second term: the residual in steps of scale/254
        const float r = v - (float)q * (am * (1.f / 127.f));
        xq2[(long long)wid * 32 + pos] = (signed char)(int)rintf(r * (inv * 254.f));
    }
    if (lane == 0) xs[wid] = am * (1.f / 127.f);
}

// 8 e2m1 codes (x2, signed) of a weight word -> two words of int8: lanes (b0 lo, b0 hi, b1 lo,
// b1 hi) and (b2 lo, b2 hi, b3 lo, b3 hi). Two byte-perms pick |v| and -|v| from 4-word tables,
// a third blends them by the code's sign bit.
__device__ __forceinline__ uint2 nib8(unsigned int q) {
    const unsigned int m = q & 0x77777777u;
    const unsigned int sg = 0x32103210u | ((q & 0x88888888u) >> 1);
    uint2 r;
    r.x = __byte_perm(__byte_perm(0x03020100u, 0x0C080604u, m), __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, m), sg);
    const unsigned int m2 = m >> 16;
    r.y = __byte_perm(__byte_perm(0x03020100u, 0x0C080604u, m2), __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, m2), sg >> 16);
    return r;
}
// per-block smem pitch 18 ints (16 data + 2 pad): lanes of a half-warp read int2 at 18*bl
__device__ __forceinline__ float w4dp_dot(const unsigned int (&qw)[3][4], unsigned int su0, unsigned int su1,
                                          const float* __restrict__ UE, float a, const int* xi,
                                          const float* xsc, int nblk_row, int lane, const int* xi2) {
    const int nu = nblk_row * 2;
    float acc = 0.f;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int src = ((lane >> 1) + 16 * (r & 1)) & 31;
        const unsigned int su = __shfl_sync(0xffffffffu, r == 2 ? su1 : su0, src);
        const int u = lane + 32 * r;
        if (u >= nu) continue;
        const int bl = (u >> 1), g = u & 1;
        const float xsb = xsc[u] * (xi2 ? (1.f / 254.f) : 1.f);   // this 32-element x block (x2: unit = scale/254)
        const float d0 = UE[su & 255] * a * xsb, d1 = UE[(su >> 8) & 255] * a * xsb;
        const float d2 = UE[(su >> 16) & 255] * a * xsb, d3 = UE[(su >> 24) & 255] * a * xsb;
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {                 // one 16-element scale group per jj
            const int s2 = 2 * g + jj;
            int is = 0, is2 = 0;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int2 xv = *(const int2*)(xi + bl * 18 + s2 * 4 + h * 2);
                const uint2 wv = nib8(qw[r][2 * jj + h]);
                is = __dp4a((int)wv.x, xv.x, is);
                is = __dp4a((int)wv.y, xv.y, is);
                if (xi2) {
                    const int2 xw = *(const int2*)(xi2 + bl * 18 + s2 * 4 + h * 2);
                    is2 = __dp4a((int)wv.x, xw.x, is2);
                    is2 = __dp4a((int)wv.y, xw.y, is2);
                }
            }
            if (xi2) is = is * 254 + is2;
            acc += (float)is * (s2 == 0 ? d0 : (s2 == 1 ? d1 : (s2 == 2 ? d2 : d3)));
        }
    }
    #pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
    return acc;
}
// w4_gemv_dp: w4_gemv_tbl4p with the x row read as quantised xq (perm layout) + xs scales.
// smem: (cols/64)*18 ints of xq, then cols/32 floats of scales.
__global__ void w4_gemv_dp(const unsigned char* __restrict__ arena_dev,
                           const unsigned char* __restrict__ arena_host,
                           const long long* __restrict__ off_tbl,
                           const float* __restrict__ alpha_tbl,
                           const float* __restrict__ UE,
                           const long long* __restrict__ ids,
                           const signed char* __restrict__ xq,
                           const float* __restrict__ xs,
                           const signed char* __restrict__ xq2,
                           float* __restrict__ y,
                           int cols, int rows, int nblk_row, int k, int ib) {
    extern __shared__ int xsi[];
    float* xsc = (float*)(xsi + (cols >> 6) * 18);
    int* xsi2 = (int*)(xsc + (cols >> 5));
    const int tid = threadIdx.x, lane = tid & 31, warps = blockDim.x >> 5, w = tid >> 5;
    const int rpb = warps * W4P_RPW, bpr = (rows + rpb - 1) / rpb;
    const int i = blockIdx.x / bpr, bi = blockIdx.x - i * bpr;
    if (i >= k) return;
    const int e = (int)ids[i];
    const int row0 = bi * rpb + w;
    if (e < 0) {
        if (lane == 0)
            for (int q = 0; q < W4P_RPW; ++q)
                if (row0 + q * warps < rows) y[(long long)i * rows + row0 + q * warps] = 0.f;
        return;
    }
    const long long o = off_tbl[(long long)ib * 128 + e];
    const unsigned char* rb = o >= 0 ? arena_dev + o : arena_host + (-o - 1);
    const float a = alpha_tbl[(long long)ib * 128 + e];
    const long long rstride = (long long)nblk_row * 36;
    unsigned int cur[3][4], nxt[3][4], cs0, cs1, ns0 = 0, ns1 = 0;
    if (row0 < rows) w4p_load((const unsigned int*)(rb + row0 * rstride), nblk_row, lane, cur, cs0, cs1);
    const int* xg = (const int*)(xq + (long long)i * cols);
    for (int c = tid; c < (cols >> 2); c += blockDim.x) xsi[(c >> 4) * 18 + (c & 15)] = xg[c];
    for (int c = tid; c < (cols >> 5); c += blockDim.x) xsc[c] = xs[(long long)i * (cols >> 5) + c];
    if (xq2) {
        const int* xg2 = (const int*)(xq2 + (long long)i * cols);
        for (int c = tid; c < (cols >> 2); c += blockDim.x) xsi2[(c >> 4) * 18 + (c & 15)] = xg2[c];
    }
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < W4P_RPW; ++q) {
        const int row = row0 + q * warps;
        if (row >= rows) break;
        const bool more = (q + 1 < W4P_RPW) && (row + warps < rows);
        if (more) w4p_load((const unsigned int*)(rb + (row + warps) * rstride), nblk_row, lane, nxt, ns0, ns1);
        const float acc = w4dp_dot(cur, cs0, cs1, UE, a, xsi, xsc, nblk_row, lane, xq2 ? xsi2 : nullptr);
        if (lane == 0) y[(long long)i * rows + row] = acc;
        if (more) {
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int j = 0; j < 4; ++j) cur[r][j] = nxt[r][j];
            cs0 = ns0; cs1 = ns1;
        }
    }
}

// Q8_0 dp4a GEMVs: weights [fp16 scale][int8] x natural-order xq (quant_x8 perm=0), one dp4a per 4
// products; the block's fp32 factor is w_scale * x_scale, applied to the exact int32 sum.
__device__ __forceinline__ int q8dp16(const uint4 v, const signed char* __restrict__ xb,
                                      const signed char* __restrict__ xb2) {
    const int4 xv = __ldg((const int4*)xb);
    int s = __dp4a((int)v.x, xv.x, 0);
    s = __dp4a((int)v.y, xv.y, s);
    s = __dp4a((int)v.z, xv.z, s);
    s = __dp4a((int)v.w, xv.w, s);
    if (xb2) {                                   // x2: x = s * (q + q2/254)
        const int4 xw = __ldg((const int4*)xb2);
        int t = __dp4a((int)v.x, xw.x, 0);
        t = __dp4a((int)v.y, xw.y, t);
        t = __dp4a((int)v.z, xw.z, t);
        t = __dp4a((int)v.w, xw.w, t);
        return s * 254 + t;
    }
    return s;
}
__global__ void q8_gemv_wv_dp(const unsigned char* __restrict__ w,
                              const signed char* __restrict__ xq, const float* __restrict__ xs,
                              const signed char* __restrict__ xq2,
                              float* __restrict__ y, int out_n, int in_n, int k) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    int nblk = in_n >> 5;
    for (int r = warp; r < out_n; r += nwarps) {
        const unsigned char* row = w + (long long)r * (nblk * 34);
        const __half* sc = (const __half*)row;
        const uint4* qv = (const uint4*)(row + nblk * 2);
        float acc[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.f;
        for (int b4 = lane; b4 < nblk * 2; b4 += 32) {
            const float d = __half2float(sc[b4 >> 1]);
            const uint4 v = qv[b4];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i >= k) break;
                acc[i] += d * (xs[i * nblk + (b4 >> 1)] * (xq2 ? (1.f / 254.f) : 1.f)) * (float)q8dp16(v, xq + (long long)i * in_n + b4 * 16, xq2 ? xq2 + (long long)i * in_n + b4 * 16 : nullptr);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i >= k) break;
            float a = acc[i];
            #pragma unroll
            for (int o = 16; o; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
            if (lane == 0) y[(long long)i * out_n + r] = a;
        }
    }
}
__global__ void q8_gemv_tblx_dp(const unsigned char* __restrict__ arena_dev,
                                const unsigned char* __restrict__ arena_host,
                                const long long* __restrict__ off_tbl,
                                const long long* __restrict__ ids,
                                const signed char* __restrict__ xq, const float* __restrict__ xs,
                                const signed char* __restrict__ xq2,
                                float* __restrict__ y, int cols, int rows, int k, int ib) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nblk = cols >> 5;
    for (int w2 = warp; w2 < rows * k; w2 += nwarps) {
        const int i = w2 / rows, row = w2 - i * rows;
        const int e = (int)ids[i];
        if (e < 0) {
            if (lane == 0) y[(long long)i * rows + row] = 0.f;
            continue;
        }
        const long long o = off_tbl[(long long)ib * 128 + e];
        const int pad = (-nblk * 2) & 15;
        const bool unaligned = (o < 0) || pad;
        const int row_bytes = nblk * 34 + (unaligned ? 0 : pad);
        const unsigned char* base = ((o >= 0) ? (arena_dev + o) : (arena_host + (-o - 1)))
                                     + (long long)row * row_bytes;
        const __half* sc = (const __half*)base;
        const unsigned char* qb = base + nblk * 2 + (unaligned ? 0 : pad);
        float acc = 0.f;
        for (int b4 = lane; b4 < nblk * 2; b4 += 32) {
            const float d = __half2float(sc[b4 >> 1]);
            uint4 v;
            if (unaligned) {
                const unsigned int* qw = (const unsigned int*)(qb + b4 * 16);
                v = make_uint4(qw[0], qw[1], qw[2], qw[3]);
            } else {
                v = *((const uint4*)(qb + b4 * 16));
            }
            acc += d * (xs[(long long)i * nblk + (b4 >> 1)] * (xq2 ? (1.f / 254.f) : 1.f)) * (float)q8dp16(v, xq + (long long)i * cols + b4 * 16, xq2 ? xq2 + (long long)i * cols + b4 * 16 : nullptr);
        }
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
        if (lane == 0) y[(long long)i * rows + row] = acc;
    }
}

// route_top8: the single-token router after the gate GEMV, one block of 128 threads.
// sigmoid score, + bias, the top-8 by biased score (ties: higher expert index first, as the
// stable ascending argsort read backwards ranked them), weights = scores of those picks
// renormalised. Every float op is the one the cupy chain it replaces ran (expf, IEEE
// divide, the 8-term sum as adjacent pairs, which is cupy's reduction order for 8 values),
// so ids and weights are bitwise those of the chain; ~12 launches and a radix sort become one.
__global__ void route_top8(const float* __restrict__ logits, const float* __restrict__ bias,
                           long long* __restrict__ ids, float* __restrict__ wts) {
    __shared__ float bs[128];
    __shared__ float sc[128];
    __shared__ float pw[8];
    const int i = threadIdx.x;
    const float s = 1.0f / (1.0f + expf(-logits[i]));
    const float b = s + bias[i];
    sc[i] = s; bs[i] = b;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < 128; ++j) rank += (bs[j] > b) || (bs[j] == b && j > i);
    if (rank < 8) { ids[rank] = i; pw[rank] = s; }
    __syncthreads();
    if (i < 8) {
        const float t0 = pw[0] + pw[1], t1 = pw[2] + pw[3], t2 = pw[4] + pw[5], t3 = pw[6] + pw[7];
        const float tot = (t0 + t1) + (t2 + t3);
        wts[i] = pw[i] / (tot + 1e-20f);
    }
}

// route_trim (opt-in INK2_ROUTE_EXP): fewer experts per token. Rows are (ids, wts) as the router leaves them: 8 picks in rank
// order, weights renormalised over the 8. cfg[il*4 + {mode, k, p, kmin}]: mode 0 keeps the first k; mode 1 (dynamic) keeps picks
// in rank order until their cumulative weight >= p (at least kmin, at most k). Dropped picks get id -1 (every expert kernel
// zero-fills a masked pick and reads no weights) and weight 0; the kept weights are renormalised. cnt[il*2] += kept, cnt[il*2+1] += 1.
__global__ void route_trim(long long* __restrict__ ids, float* __restrict__ wts, const float* __restrict__ cfg,
                           long long* __restrict__ cnt, int il, int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float mode = cfg[il * 4], kmax = cfg[il * 4 + 1], p = cfg[il * 4 + 2], kmin = cfg[il * 4 + 3];
    int n = (int)kmax;
    if (mode > 0.5f) {
        float c = 0.f;
        n = (int)kmax;
        for (int j = 0; j < 8; ++j) {
            c += wts[r * 8 + j];
            if (j + 1 >= (int)kmin && c >= p) { n = j + 1; break; }
        }
        if (n > (int)kmax) n = (int)kmax;
    }
    if (n > 8) n = 8;
    atomicAdd((unsigned long long*)&cnt[il * 2], (unsigned long long)n);
    atomicAdd((unsigned long long*)&cnt[il * 2 + 1], 1ULL);
    if (n == 8) return;                         // all kept: the router's own weights, untouched (bitwise the untrimmed path)
    float tot = 0.f;
    for (int j = 0; j < n; ++j) tot += wts[r * 8 + j];
    for (int j = 0; j < 8; ++j) {
        if (j < n) wts[r * 8 + j] = wts[r * 8 + j] / (tot + 1e-20f);
        else { wts[r * 8 + j] = 0.f; ids[r * 8 + j] = -1; }
    }
}

// w4_gemv_tbl4_multi: window-shared expert GEMV (verify / chunked prefill). One block
// = one (expert group, chunk of <= MULTI_M member rows, 16-row tile). The expert's
// weights are loaded once per lane/unit and FMA'd into MULTI_M accumulators, one per
// member row; the per-row arithmetic (padded float x stage, lane-strided work units,
// chunk of 48 blocks, shuffle reduction) is identical to w4_gemv_tbl4, so each
// member's output is bitwise equal to what that pick gets there. x rows are staged as fp16 (padded stride 66 halves = 33 words, conflict-free across
// lanes; half->float is exact so products equal the float-staged kernel's); MULTI_M rows cost MULTI_M*(cols/64)*132 bytes.
// uid/members come from Engine._group_index; the launch is sized from k (chunks
// total <= k): chunk t maps to (group g, chunk c) by a running sum over members[].
// ids < 0 (CPU-served) form one group whose rows are zeroed.
#define MULTI_M 4
// multi_plan: one block of k threads turns (uid, members) into the chunk table that
// w4_gemv_tbl4_multi reads: plan[4*t + r] = pick index of member r of chunk t, -1 pad.
// Chunk order: groups ascending, MULTI_M members each (rank = position among equal uid).
// multi_plan: ONE block of k threads (k <= 1024) turns the pick ids straight into the
// chunk table w4_gemv_tbl4_multi reads: plan[MULTI_M*t + r] = pick index of member r of
// chunk t, -1 pad. A pick's rank = number of earlier picks with the same id; ranks
// 0, MULTI_M, 2*MULTI_M... lead a chunk, and chunks are numbered by leader position.
// Deterministic, no sort, no host sync, sized from k (chunks <= k).
__global__ void multi_plan(const long long* __restrict__ ids, int* __restrict__ plan, int k) {
    extern __shared__ int pl_s[];                     // rank[k] | chunk number of leaders[k]
    int* rk = pl_s; int* ch = pl_s + k;
    const int i = threadIdx.x;
    if (i < k) {
        for (int r = 0; r < MULTI_M; ++r) plan[MULTI_M * i + r] = -1;
        int rank = 0;
        for (int j = 0; j < i; ++j) rank += (ids[j] == ids[i]);
        rk[i] = rank;
    }
    __syncthreads();
    if (i < k) {
        int t = 0;
        for (int j = 0; j < i; ++j) t += (rk[j] % MULTI_M == 0);
        ch[i] = t;                                    // meaningful where rk[i] % MULTI_M == 0
    }
    __syncthreads();
    if (i < k) {
        const int lead_rank = rk[i] - rk[i] % MULTI_M;
        int j = i;
        while (!(rk[j] == lead_rank && ids[j] == ids[i])) --j;   // leader: same id, rank lead_rank
        plan[MULTI_M * ch[j] + rk[i] % MULTI_M] = i;
    }
}

__global__ void __launch_bounds__(512, 2) w4_gemv_tbl4_multi(const unsigned char* __restrict__ arena_dev,
                                   const unsigned char* __restrict__ arena_host,
                                   const long long* __restrict__ off_tbl,
                                   const float* __restrict__ alpha_tbl,
                                   const float* __restrict__ UE,
                                   const long long* __restrict__ ids,     // (k,)
                                   const int* __restrict__ plan,          // (4k,) from multi_plan
                                   const __half* __restrict__ x,          // (k, cols)
                                   float* __restrict__ y,                 // (k, rows)
                                   int cols, int rows, int nblk_row, int k, int ib) {
    extern __shared__ __half xsm[];                   // MULTI_M * (cols/64)*66 halves (exact fp16 storage)
    const int tid = threadIdx.x, lane = tid & 31, warps = blockDim.x >> 5;
    const int bpr = (rows + warps - 1) / warps;
    const int t = blockIdx.x / bpr;
    if (t >= k) return;
    int mi[MULTI_M], m = 0;
    #pragma unroll
    for (int r = 0; r < MULTI_M; ++r) { const int v = plan[t * MULTI_M + r]; if (v >= 0) mi[m++] = v; }
    if (m == 0) return;
    const int gx = (cols >> 6) * 66;
    for (int mm = 0; mm < m; ++mm)
        for (int cc = tid; cc < cols; cc += blockDim.x)
            xsm[mm * gx + (cc >> 6) * 66 + (cc & 63)] = x[(long long)mi[mm] * cols + cc];
    __syncthreads();
    const int row = (blockIdx.x - t * bpr) * warps + (tid >> 5);
    if (row >= rows) return;
    const int e = (int)ids[mi[0]];
    if (e < 0) {
        if (lane == 0) for (int mm = 0; mm < m; ++mm) y[(long long)mi[mm] * rows + row] = 0.f;
        return;
    }
    const long long o = off_tbl[(long long)ib * 128 + e];
    const unsigned int* base = (const unsigned int*)((o >= 0 ? arena_dev + o : arena_host + (-o - 1))
                                                      + (long long)row * nblk_row * 36);
    const float a = alpha_tbl[(long long)ib * 128 + e];
    float acc[MULTI_M] = {};
    for (int c0 = 0; c0 < nblk_row; c0 += 48) {
        const int nb = min(nblk_row - c0, 48), nu = nb * 2;
        unsigned int qw[3][4];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int u = lane + 32 * r;
            if (u < nu) {
                const int bl = c0 + (u >> 1), g2 = u & 1;
                #pragma unroll
                for (int j = 0; j < 4; ++j) qw[r][j] = base[(4 * g2 + 1 + j) * nblk_row + bl];
            }
        }
        unsigned int su0 = 0, su1 = 0;
        if (lane < nb) su0 = base[c0 + lane];
        if (lane + 32 < nb) su1 = base[c0 + lane + 32];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int src = ((lane >> 1) + 16 * (r & 1)) & 31;
            const unsigned int su = __shfl_sync(0xffffffffu, r == 2 ? su1 : su0, src);
            const int u = lane + 32 * r;
            if (u >= nu) continue;
            const int bl = c0 + (u >> 1), g2 = u & 1;
            const float d0 = UE[su & 255] * a, d1 = UE[(su >> 8) & 255] * a;
            const float d2 = UE[(su >> 16) & 255] * a, d3 = UE[(su >> 24) & 255] * a;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int wq = 4 * g2 + j, s2 = wq >> 1, r0 = (wq & 1) * 4;
                const unsigned int q = qw[r][j];
                const unsigned int q0 = q & 255, q1 = (q >> 8) & 255, q2 = (q >> 16) & 255, q3 = q >> 24;
                // decode once, reuse for every member row
                const float w0 = sprod(q0 >> 4), w1 = sprod(q1 >> 4), w2 = sprod(q2 >> 4), w3 = sprod(q3 >> 4);
                const float w4 = sprod(q0 & 15), w5 = sprod(q1 & 15), w6 = sprod(q2 & 15), w7 = sprod(q3 & 15);
                #pragma unroll
                for (int mm = 0; mm < MULTI_M; ++mm) {
                    if (mm >= m) break;
                    const __half2* xg = (const __half2*)(xsm + mm * gx + bl * 66 + s2 * 16 + r0);
                    const float2 xl01 = __half22float2(xg[0]), xl23 = __half22float2(xg[1]);
                    const float2 xh01 = __half22float2(xg[4]), xh23 = __half22float2(xg[5]);
                    const float mv = w0 * xh01.x + w1 * xh01.y + w2 * xh23.x + w3 * xh23.y
                                   + w4 * xl01.x + w5 * xl01.y + w6 * xl23.x + w7 * xl23.y;
                    acc[mm] += mv * (s2 == 0 ? d0 : (s2 == 1 ? d1 : (s2 == 2 ? d2 : d3)));
                }
            }
        }
    }
    #pragma unroll
    for (int mm = 0; mm < MULTI_M; ++mm) {
        if (mm >= m) break;
        float a2 = acc[mm];
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) a2 += __shfl_down_sync(0xffffffffu, a2, o2);
        if (lane == 0) y[(long long)mi[mm] * rows + row] = a2;
    }
}


__global__ void rms_fused(const float* __restrict__ x,
                          const float* __restrict__ w,
                          float* __restrict__ y, int d, float eps) {
    extern __shared__ float red[];
    float* sx = red;                 // d floats
    float* ss = red + d;             // 1 float
    int tid = threadIdx.x;
    int row = blockIdx.x;
    const float* xr = x + (long long)row * d;
    float acc = 0.f;
    for (int j = tid; j < d; j += blockDim.x) {
        float v = xr[j];
        sx[j] = v;
        acc += v * v;
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ float wpart[32];                     // fixed-order combine (atomicAdd is not)
    if ((tid & 31) == 0) wpart[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        ss[0] = 0.f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) ss[0] += wpart[w];
    }
    __syncthreads();
    float inv = rsqrtf(ss[0] / d + eps);
    float* yr = y + (long long)row * d;
    for (int j = tid; j < d; j += blockDim.x)
        yr[j] = sx[j] * inv * (w ? w[j] : 1.f);
}

__global__ void l2clip_fused(const float* __restrict__ x,
                             float* __restrict__ y, int d, float thr) {
    extern __shared__ float red[];
    float* sx = red;
    float* ss = red + d;
    int tid = threadIdx.x;
    int row = blockIdx.x;
    const float* xr = x + (long long)row * d;
    float acc = 0.f;
    for (int j = tid; j < d; j += blockDim.x) {
        float v = xr[j];
        sx[j] = v;
        acc += v * v;
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ float wpart[32];                     // fixed-order combine (atomicAdd is not)
    if ((tid & 31) == 0) wpart[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        ss[0] = 0.f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) ss[0] += wpart[w];
    }
    __syncthreads();
    float sc = fminf(thr / (sqrtf(ss[0]) + 1e-6f), 1.f);
    float* yr = y + (long long)row * d;
    for (int j = tid; j < d; j += blockDim.x)
        yr[j] = sx[j] * sc;
}

__global__ void zero_kv(__half* __restrict__ k, __half* __restrict__ v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { k[i] = __float2half(0.f); v[i] = __float2half(0.f); }
}

__global__ void store_rows_dev(__half* __restrict__ dst, const float* __restrict__ src,
                                const int* __restrict__ pos_dev, int cols, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cols) dst[(long long)(pos_dev[0] % T) * cols + i] = __float2half(src[i]);
}

// Captured verify: the window's rows sit at vpos[0..B-1]; the per-row step reads the
// scalar pos_dev[0]. One one-thread copy per (visit, row) inside the captured graph —
// replay cost is negligible and the captured body needs no host position writes.
__global__ void scatter_pos(const int* __restrict__ vpos, int slot, int* __restrict__ pos_dev) {
    pos_dev[0] = vpos[slot];
}

__global__ void embed_row_dev(const unsigned char* __restrict__ q8,
                              const int* __restrict__ tok_dev,
                              float* __restrict__ out, int n_emb) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_emb / 32) return;
    long long tok = tok_dev[0];
    const unsigned char* p = q8 + (tok * (n_emb / 32) + b) * 34;
    float d = __half2float(*((const __half*)p));
    const signed char* q = (const signed char*)(p + 2);
    #pragma unroll
    for (int c = 0; c < 32; ++c) out[b * 32 + c] = q[c] * d;
}

__global__ void w4_gemv_tbl(const unsigned char* __restrict__ arena_dev,
                            const unsigned char* __restrict__ arena_host,
                            const long long* __restrict__ off_tbl,    // (nblk_stored, 128): >=0 dev, <0 host(-o-1)
                            const float* __restrict__ alpha_tbl,
                            const float* __restrict__ UE,
                            const long long* __restrict__ ids,
                            const __half* __restrict__ x,             // (k, cols)
                            float* __restrict__ y,                    // (k, rows)
                            int cols, int rows, int nblk_row, int k, int ib) {
    extern __shared__ __half xs[];
    int n = k * cols;
    for (int c = threadIdx.x; c < n; c += blockDim.x) xs[c] = x[c];
    __syncthreads();
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    int per = rows * k;
    for (int w = warp; w < per; w += nwarps) {
        int i = w / rows;
        int row = w - i * rows;
        int e = (int)ids[i];
        long long o = off_tbl[(long long)ib * 128 + e];
        const unsigned char* base = (o >= 0) ? (arena_dev + o) : (arena_host + (-o - 1));
        float a = alpha_tbl[(long long)ib * 128 + e];
        const unsigned int* u = (const unsigned int*)(base + (long long)row * nblk_row * 36);
        const __half* xr = xs + i * cols;
        float acc = 0.f;
        for (int bl = lane; bl < nblk_row; bl += 32) {
            const unsigned int* ub = u + bl * 9;
            float d0 = UE[ub[0] & 255] * a, d1 = UE[(ub[0] >> 8) & 255] * a;
            float d2 = UE[(ub[0] >> 16) & 255] * a, d3 = UE[(ub[0] >> 24) & 255] * a;
            #pragma unroll
            for (int w2 = 1; w2 < 9; ++w2) {
                unsigned int qw = ub[w2];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int j = (w2 - 1) * 4 + c;
                    int s2 = j >> 3, r = j & 7;
                    float d = s2 == 0 ? d0 : (s2 == 1 ? d1 : (s2 == 2 ? d2 : d3));
                    unsigned char q = (qw >> (8 * c)) & 255;
                    int bcol = bl * 64 + s2 * 16 + r;
                    acc += e2m1f(q & 0xF) * d * __half2float(xr[bcol])
                         + e2m1f(q >> 4)   * d * __half2float(xr[bcol + 8]);
                }
            }
        }
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
        if (lane == 0) y[(long long)i * rows + row] = acc;
    }
}

__global__ void copy_bytes16(const uint4* __restrict__ src,
                             uint4* __restrict__ dst, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}


__global__ void attn_scores_batch(const __half* __restrict__ q,
                                  const __half* __restrict__ K,
                                  float* __restrict__ att,
                                  int nh, int nkv, int hd, int T, int rep, int B) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    int slot = blockIdx.y;
    if (slot >= B) return;
    float scale = rsqrtf((float)hd);
    int per = nh * T;
    for (int w = warp; w < per; w += nwarps) {
        int h = w / T, t = w - h * T, kv = h / rep;
        const __half* qh = q + ((long long)slot * nh + h) * hd;
        const __half* kh = K + (((long long)slot * T + t) * nkv + kv) * hd;
        float acc = 0.f;
        for (int c = lane; c < hd; c += 32) acc += __half2float(qh[c]) * __half2float(kh[c]);
        #pragma unroll
        for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) att[((long long)slot * nh + h) * T + t] = acc * scale;
    }
}

__global__ void attn_bias_softmax_batch(const float* __restrict__ att,
                                        const float* __restrict__ prof,
                                        const int* __restrict__ pos,
                                        const float* __restrict__ sink,
                                        int T, int extent, int window, int nh, int B,
                                        float* __restrict__ p) {
    __shared__ float red[256], sh[2];
    int h = blockIdx.x, slot = blockIdx.y, tid = threadIdx.x;
    if (slot >= B) return;
    const float* a = att + ((long long)slot * nh + h) * T;
    const float* pr = prof + ((long long)slot * nh + h) * extent;
    const int qpos = pos[slot];
    float mx = -1e30f;
    for (int t = tid; t < T; t += blockDim.x) {
        int dist = (qpos - t + T) % T, logical = qpos - dist;
        if (logical >= 0 && dist < window)
            mx = fmaxf(mx, a[t] + (dist < extent ? pr[dist] : 0.f));
    }
    red[tid] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        float m = fmaxf(red[0], sink[(long long)slot * nh + h]);
        sh[0] = m; sh[1] = expf(sink[(long long)slot * nh + h] - m);
    }
    __syncthreads();
    float s = 0.f;
    float* ph = p + ((long long)slot * nh + h) * T;
    for (int t = tid; t < T; t += blockDim.x) {
        int dist = (qpos - t + T) % T, logical = qpos - dist;
        float e = 0.f;
        if (logical >= 0 && dist < window)
            e = expf(a[t] + (dist < extent ? pr[dist] : 0.f) - sh[0]);
        ph[t] = e; s += e;
    }
    red[tid] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = sh[1];
        for (int w = 0; w < blockDim.x; ++w) tot += red[w];
        sh[1] = tot;
    }
    __syncthreads();
    for (int t = tid; t < T; t += blockDim.x) ph[t] /= sh[1];
}

__global__ void attn_out_batch(const float* __restrict__ p,
                               const __half* __restrict__ V,
                               float* __restrict__ o,
                               int nh, int nkv, int hd, int T, int rep, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int slot = blockIdx.y;
    if (i >= nh * hd || slot >= B) return;
    int h = i / hd, c = i - h * hd, kv = h / rep;
    const float* ph = p + ((long long)slot * nh + h) * T;
    float acc = 0.f;
    for (int t = 0; t < T; ++t)
        acc += ph[t] * __half2float(V[(((long long)slot * T + t) * nkv + kv) * hd + c]);
    o[(long long)slot * nh * hd + i] = acc;
}

// Long-context attention without a (k, nh, T) score matrix. Four warps per
// (head, split, query) block run online softmax over disjoint physical slots;
// a second launch combines splits and the sink. FP32 arithmetic, no tensor cores.
__global__ void attn_split_online(const __half* __restrict__ q, // (k, nh, hd)
                                  const __half* __restrict__ K, // (T, nkv, hd)
                                  const __half* __restrict__ V, // (T, nkv, hd)
                                  const float* __restrict__ prof,// (nh, extent)
                                  const int* __restrict__ pos_dev,
                                  int nh, int nkv, int hd, int T, int rep, int k,
                                  int extent, int window, int P, float* __restrict__ part) {
    __shared__ float sm_m[4], sm_s[4];
    __shared__ __align__(16) float sm_o[4][128];
    const int h = blockIdx.x, p = blockIdx.y, qi = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kv = h / rep, qpos = pos_dev[0] + qi;
    const int len = (T + P - 1) / P, t0 = p * len, t1 = min(T, t0 + len);
    const __half* qh = q + (((long long)qi * nh) + h) * hd;
    float q4[4] = {0.f, 0.f, 0.f, 0.f}, o4[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        int c = lane * 4 + d;
        if (c < hd) q4[d] = __half2float(qh[c]);
    }
    float m = -1e30f, s = 0.f;
    const float scale = rsqrtf((float)hd);
    for (int t = t0 + warp; t < t1; t += 4) {
        const int dist = (qpos - t + T) % T;
        const int logical = qpos - dist;
        if (logical < 0 || dist >= window) continue;
        const __half* kh = K + ((long long)t * nkv + kv) * hd;
        float dot = 0.f;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            int c = lane * 4 + d;
            if (c < hd) dot += q4[d] * __half2float(kh[c]);
        }
        #pragma unroll
        for (int o = 16; o; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        const float a = dot * scale + (dist < extent ? prof[(long long)h * extent + dist] : 0.f);
        const float mn = fmaxf(m, a);
        const float alpha = (m == -1e30f) ? 0.f : expf(m - mn);
        const float beta = expf(a - mn);
        const __half* vh = V + ((long long)t * nkv + kv) * hd;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            int c = lane * 4 + d;
            if (c < hd) o4[d] = o4[d] * alpha + __half2float(vh[c]) * beta;
        }
        m = mn;
        s = s * alpha + beta;
    }
    if (lane == 0) { sm_m[warp] = m; sm_s[warp] = s; }
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        int c = lane * 4 + d;
        if (c < hd) sm_o[warp][c] = o4[d];
    }
    __syncthreads();
    const float M = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float den = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_m[w] > -1e30f) den += sm_s[w] * expf(sm_m[w] - M);
    }
    float* pp = part + ((((long long)qi * nh + h) * P + p) * (hd + 2));
    if (tid == 0) { pp[0] = M; pp[1] = den; }
    if (tid < hd) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_m[w] > -1e30f) acc += sm_o[w][tid] * expf(sm_m[w] - M);
        }
        pp[2 + tid] = acc;
    }
}

__global__ void attn_split_online_q(const __half* __restrict__ q, // (k, nh, hd)
                                  const unsigned char* __restrict__ K, // (T, nkv, KQ_ROW)
                                  const unsigned char* __restrict__ V, // (T, nkv, VQ_ROW)
                                  const float* __restrict__ prof,// (nh, extent)
                                  const int* __restrict__ pos_dev,
                                  int nh, int nkv, int hd, int T, int rep, int k,
                                  int extent, int window, int P, float* __restrict__ part) {
    __shared__ float sm_m[4], sm_s[4];
    __shared__ __align__(16) float sm_o[4][128];
    const int h = blockIdx.x, p = blockIdx.y, qi = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kv = h / rep, qpos = pos_dev[0] + qi;
    const int len = (T + P - 1) / P, t0 = p * len, t1 = min(T, t0 + len);
    const __half* qh = q + (((long long)qi * nh) + h) * hd;
    float q4[4] = {0.f, 0.f, 0.f, 0.f}, o4[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        int c = lane * 4 + d;
        if (c < hd) q4[d] = __half2float(qh[c]);
    }
    float m = -1e30f, s = 0.f;
    const float scale = rsqrtf((float)hd);
    for (int t = t0 + warp; t < t1; t += 4) {
        const int dist = (qpos - t + T) % T;
        const int logical = qpos - dist;
        if (logical < 0 || dist >= window) continue;
        const unsigned char* kh = K + ((long long)t * nkv + kv) * KQ_ROW;
        float dot = kq_dot(q4, kh, lane);
        #pragma unroll
        for (int o = 16; o; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        const float a = dot * scale + (dist < extent ? prof[(long long)h * extent + dist] : 0.f);
        const float mn = fmaxf(m, a);
        const float alpha = (m == -1e30f) ? 0.f : expf(m - mn);
        const float beta = expf(a - mn);
        const unsigned char* vh = V + ((long long)t * nkv + kv) * VQ_ROW;
        const unsigned int pr = *(const unsigned short*)(vh + lane * 2);
        const float dv = __half2float(((const __half*)(vh + 64))[lane >> 3]);
        #pragma unroll
        for (int d = 0; d < 4; ++d)
            o4[d] = o4[d] * alpha + ((float)((int)((pr >> (4 * d)) & 15u) - 8) * dv) * beta;
        m = mn;
        s = s * alpha + beta;
    }
    if (lane == 0) { sm_m[warp] = m; sm_s[warp] = s; }
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        int c = lane * 4 + d;
        if (c < hd) sm_o[warp][c] = o4[d];
    }
    __syncthreads();
    const float M = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float den = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_m[w] > -1e30f) den += sm_s[w] * expf(sm_m[w] - M);
    }
    float* pp = part + ((((long long)qi * nh + h) * P + p) * (hd + 2));
    if (tid == 0) { pp[0] = M; pp[1] = den; }
    if (tid < hd) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_m[w] > -1e30f) acc += sm_o[w][tid] * expf(sm_m[w] - M);
        }
        pp[2 + tid] = acc;
    }
}

__global__ void attn_combine_online(const float* __restrict__ sink,
                                    const float* __restrict__ part,
                                    int nh, int hd, int k, int P, float* __restrict__ out) {
    __shared__ float sh[2];
    const int h = blockIdx.x, qi = blockIdx.y, tid = threadIdx.x;
    const float* pp = part + (((long long)qi * nh + h) * P) * (hd + 2);
    if (tid == 0) {
        float M = sink[h];
        for (int p = 0; p < P; ++p) {
            float mp = pp[(long long)p * (hd + 2)];
            if (mp > M) M = mp;
        }
        float den = expf(sink[h] - M);
        for (int p = 0; p < P; ++p) {
            float mp = pp[(long long)p * (hd + 2)];
            if (mp > -1e30f) den += pp[(long long)p * (hd + 2) + 1] * expf(mp - M);
        }
        sh[0] = M; sh[1] = den;
    }
    __syncthreads();
    if (tid < hd) {
        float acc = 0.f;
        for (int p = 0; p < P; ++p) {
            float mp = pp[(long long)p * (hd + 2)];
            if (mp > -1e30f)
                acc += pp[(long long)p * (hd + 2) + 2 + tid] * expf(mp - sh[0]);
        }
        out[((long long)qi * nh + h) * hd + tid] = acc / sh[1];
    }
}

__global__ void gemv_hb_shared(const __half* __restrict__ w,  // (out, in) shared
                               const __half* __restrict__ x,   // (k, in)
                               float* __restrict__ y,          // (k, out)
                               int out_n, int in_n, int k) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    int per = out_n * k;
    for (int w2 = warp; w2 < per; w2 += nwarps) {
        int i = w2 / out_n;
        int r = w2 - i * out_n;
        const __half* wr = w + (long long)r * in_n;      // shared across i (L2 hit)
        const __half* xr = x + (long long)i * in_n;
        float acc = 0.f;
        for (int c = lane; c < in_n; c += 32)
            acc += __half2float(wr[c]) * __half2float(xr[c]);
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
        if (lane == 0) y[(long long)i * out_n + r] = acc;
    }
}

// Inkling2LoopSoftcappedSwiGLU: softcap(gate) * sigmoid(gate) * softcap(up),
// softcap(x) = cap * tanh(x / cap)
__global__ void softcapped_swiglu(const float* __restrict__ gu,  // (k, 2304)
                                  __half* __restrict__ act,        // (k, 1152)
                                  int ff, int k, float gate_cap, float up_cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = k * ff;
    if (i >= n) return;
    int r = i % ff;
    float g = gu[(i / ff) * 2 * ff + r];
    float u = gu[(i / ff) * 2 * ff + ff + r];
    act[i] = __float2half(gate_cap * tanhf(g / gate_cap) * (1.f / (1.f + __expf(-g)))
                          * up_cap * tanhf(u / up_cap));
}

__global__ void q8_gemv_tblp(const unsigned char* __restrict__ arena_dev,
                             const unsigned char* __restrict__ arena_host,
                             const long long* __restrict__ off_tbl,
                             const long long* __restrict__ ids,
                             const __half* __restrict__ x,
                             float* __restrict__ y,
                             int cols, int rows, int k, int ib) {
    // plane-repacked Q8: row layout = [nblk __half scales][32 planes x nblk q-bytes]
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    int per = rows * k;
    int nblk = cols >> 5;
    int row_bytes = nblk * 2 + nblk * 32;
    for (int w2 = warp; w2 < per; w2 += nwarps) {
        int i = w2 / rows;
        int row = w2 - i * rows;
        int e = (int)ids[i];
        long long o = off_tbl[(long long)ib * 128 + e];
        // the row offset applies to both arenas (it used to bind to the host branch only)
        const unsigned char* base = ((o >= 0) ? (arena_dev + o) : (arena_host + (-o - 1)))
                                     + (long long)row * row_bytes;
        const __half* sc = (const __half*)base;
        const unsigned char* planes = base + nblk * 2;
        const __half* xr = x + (long long)i * cols;
        float acc = 0.f;
        // 4 lanes cover one block (8 q-bytes each block): lane group l = lane/8? No:
        // keep block-per-lane-pair: 2 lanes per block (4+4 bytes). Simple: each lane
        // handles blocks bl = lane, lane+32...; reads its block's bytes from the 8
        // planes (coalesced across lanes within each plane), scale from sc[bl].
        for (int bl = lane; bl < nblk; bl += 32) {
            float d = __half2float(sc[bl]);
            int c0 = bl * 32;
            float part = 0.f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                float q = (float)((signed char)planes[j * nblk + bl]);
                part += q * __half2float(xr[c0 + j]);
            }
            acc += part * d;
        }
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
        if (lane == 0) y[(long long)i * rows + row] = acc;
    }
}

__global__ void q8_gemv_tbl(const unsigned char* __restrict__ arena_dev,
                            const unsigned char* __restrict__ arena_host,
                            const long long* __restrict__ off_tbl,
                            const long long* __restrict__ ids,
                            const __half* __restrict__ x,
                            float* __restrict__ y,
                            int cols, int rows, int k, int ib) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    int per = rows * k;
    int nblk_row = cols >> 5;
    for (int w = warp; w < per; w += nwarps) {
        int i = w / rows;
        int row = w - i * rows;
        int e = (int)ids[i];
        long long o = off_tbl[(long long)ib * 128 + e];
        const unsigned char* base = (o >= 0) ? (arena_dev + o) : (arena_host + (-o - 1));
        const unsigned char* rp = base + (long long)row * nblk_row * 34;
        const __half* xr = x + (long long)i * cols;
        float acc = 0.f;
        for (int bl = lane; bl < nblk_row; bl += 32) {
            const unsigned char* b = rp + bl * 34;
            float d = __half2float(*((const __half*)b));
            const signed char* q = (const signed char*)(b + 2);
            int c0 = bl * 32;
            #pragma unroll
            for (int c = 0; c < 32; c += 4) {
                acc += (q[c] * __half2float(xr[c0 + c])
                      + q[c + 1] * __half2float(xr[c0 + c + 1])
                      + q[c + 2] * __half2float(xr[c0 + c + 2])
                      + q[c + 3] * __half2float(xr[c0 + c + 3])) * d;
            }
        }
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
        if (lane == 0) y[(long long)i * rows + row] = acc;
    }
}

// Q8_0 expert GEMV for rows packed as [nblk fp16 scales | nblk*32 int8] (the
// q8_repack_rows layout): 16-byte weight loads, x staged once per block in shared
// as padded half2 pairs. Replaces q8_gemv_tblp's 32 byte loads per block.
__global__ void q8_gemv_tblx(const unsigned char* __restrict__ arena_dev,
                             const unsigned char* __restrict__ arena_host,
                             const long long* __restrict__ off_tbl,
                             const long long* __restrict__ ids,
                             const __half* __restrict__ x,
                             float* __restrict__ y,
                             int cols, int rows, int k, int ib, int stage) {
    extern __shared__ __half xs8[];                   // k * (cols/16) * 9 half2
    const int groups = cols >> 4, pairs = groups * 9;
    const __half2* x2 = (const __half2*)x;
    __half2* xs2 = (__half2*)xs8;
    if (stage) {
        for (int c = threadIdx.x; c < k * groups * 8; c += blockDim.x) {
            const int g = c & 7, rest = c >> 3;
            xs2[(rest / groups) * pairs + (rest % groups) * 9 + g] = x2[c];
        }
        __syncthreads();
    }
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nblk = cols >> 5;
    for (int w2 = warp; w2 < rows * k; w2 += nwarps) {
        const int i = w2 / rows, row = w2 - i * rows;
        const int e = (int)ids[i];
        if (e < 0) {                                  // masked pick (CPU / other overlap pass)
            if (lane == 0) y[(long long)i * rows + row] = 0.f;
            continue;
        }
        const long long o = off_tbl[(long long)ib * 128 + e];
        const int pad = (-nblk * 2) & 15;
        const bool unaligned = (o < 0) || pad;         // host rows and dn rows have no 16 B pad
        const int row_bytes = nblk * 34 + (unaligned ? 0 : pad);
        const unsigned char* base = ((o >= 0) ? (arena_dev + o) : (arena_host + (-o - 1)))
                                     + (long long)row * row_bytes;
        const __half* sc = (const __half*)base;
        const unsigned char* qb = base + nblk * 2 + (unaligned ? 0 : pad);
        float acc = 0.f;
        for (int b4 = lane; b4 < nblk * 2; b4 += 32) {
            const float d = __half2float(sc[b4 >> 1]);
            uint4 v;
            if (unaligned) {
                const unsigned int* qw = (const unsigned int*)(qb + b4 * 16);
                v = make_uint4(qw[0], qw[1], qw[2], qw[3]);
            } else {
                v = *((const uint4*)(qb + b4 * 16));
            }
            const __half2* xr2 = stage ? (xs2 + i * pairs + b4 * 9)
                                       : (x2 + i * (cols >> 1) + b4 * 8);
            acc += d * (q8d4(v.x, xr2) + q8d4(v.y, xr2 + 2) + q8d4(v.z, xr2 + 4) + q8d4(v.w, xr2 + 6));
        }
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o2);
        if (lane == 0) y[(long long)i * rows + row] = acc;
    }
}

__global__ void nvfp4_dequant_batch(const unsigned char* __restrict__ arena,
                                      const long long* __restrict__ offs,
                                      const float* __restrict__ alphas,
                                      const float* __restrict__ UE,
                                      __half* __restrict__ out,
                                      long long nblk, int nexp) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long per = nblk * nexp;
    if (t >= per) return;
    int i = (int)(t / nblk);
    long long b = t % nblk;
    // 36 bytes per block as 9 uint loads (4B-aligned): u0 = the 4 scale bytes
    const unsigned int* u = (const unsigned int*)(arena + offs[i] + b * 36);
    float d0 = UE[u[0] & 255] * alphas[i], d1 = UE[(u[0] >> 8) & 255] * alphas[i];
    float d2 = UE[(u[0] >> 16) & 255] * alphas[i], d3 = UE[(u[0] >> 24) & 255] * alphas[i];
    __half h[64];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {          // u[1..8]: 32 quant bytes
        unsigned int qw = u[w + 1];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int j = w * 4 + c;
            int s2 = j >> 3, r = j & 7;
            float d = s2 == 0 ? d0 : (s2 == 1 ? d1 : (s2 == 2 ? d2 : d3));
            unsigned char q = (qw >> (8 * c)) & 255;
            h[s2 * 16 + r]     = __float2half(KV[q & 0xF] * d);
            h[s2 * 16 + 8 + r] = __float2half(KV[q >> 4]   * d);
        }
    }
    __half2* o = (__half2*)(out + (long long)i * nblk * 64 + b * 64);
    #pragma unroll
    for (int w2 = 0; w2 < 32; ++w2) o[w2] = __halves2half2(h[2 * w2], h[2 * w2 + 1]);
}

// Inkling2BlockAttentionResidual (query 0) in one launch:
//   out = sum_r p_r * rms(row_r),  p = softmax_r(st16_r . q16 / sqrt(d)),
//   rms(x) = x * rsqrt(mean(x^2) + eps),  st16 = fp16(rms(row)), q16 = fp16(q).
// The CuPy composition cost ~22 launches per call (stack copies, norm, gemv,
// softmax, weighted sum) x 96 calls per decode step for a few us of work.
// Up to 9 rows (8 block outputs + the partial residual); warp r takes rows
// r, r+8; the weighted sum runs in fixed row order, so outputs are deterministic.
__global__ void res_attn_q0(const float* r0, const float* r1, const float* r2, const float* r3,
                            const float* r4, const float* r5, const float* r6, const float* r7,
                            const float* r8, int n, const float* q, float eps,
                            float* out, int d) {
    __shared__ float scale[9], score[9], p[9];
    __shared__ __half qh[2304];
    const float* rows[9] = {r0, r1, r2, r3, r4, r5, r6, r7, r8};
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = blockDim.x >> 5;
    q += (long long)blockIdx.x * d;                 // block b = query b of a (nq, d) query block (grid (1,): the single-query launch)
    out += (long long)blockIdx.x * d;
    for (int c = tid; c < d; c += blockDim.x) qh[c] = __float2half(q[c]);
    __syncthreads();
    for (int r = warp; r < n && r < 9; r += nwarp) {
        float ss = 0.f;
        for (int c = lane; c < d; c += 32) {
            const float v = rows[r][c];
            ss += v * v;
        }
        #pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) scale[r] = rsqrtf(ss / d + eps);
    }
    __syncthreads();
    for (int r = warp; r < n && r < 9; r += nwarp) {
        float acc = 0.f;
        for (int c = lane; c < d; c += 32)
            acc += __half2float(__float2half(rows[r][c] * scale[r])) * __half2float(qh[c]);
        #pragma unroll
        for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) score[r] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float m = score[0];
        for (int r = 1; r < n; ++r) m = fmaxf(m, score[r]);
        const float inv = rsqrtf((float)d);
        float s = 0.f;
        for (int r = 0; r < n; ++r) {
            p[r] = expf((score[r] - m) * inv);
            s += p[r];
        }
        for (int r = 0; r < n; ++r) p[r] /= s;
    }
    __syncthreads();
    for (int c = tid; c < d; c += blockDim.x) {
        float acc = 0.f;
        for (int r = 0; r < n; ++r) acc += p[r] * (rows[r][c] * scale[r]);
        out[c] = acc;
    }
}

// res_attn_q0 with the loads batched ahead of the (unchanged, in-order) accumulations: every lane's chain keeps its element order, every
// reduction its shuffle tree, the weighted sum its row order -> bitwise equal to res_attn_q0 (INK2_DECODE_RESV2).
#define RA_U 8
__global__ void res_attn_q0_v2(const float* r0, const float* r1, const float* r2, const float* r3,
                               const float* r4, const float* r5, const float* r6, const float* r7,
                               const float* r8, int n, const float* q, float eps,
                               float* out, int d) {
    __shared__ float scale[9], score[9], p[9];
    __shared__ __half qh[2304];
    const float* rows[9] = {r0, r1, r2, r3, r4, r5, r6, r7, r8};
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = blockDim.x >> 5;
    q += (long long)blockIdx.x * d;
    out += (long long)blockIdx.x * d;
    for (int c = tid; c < d; c += blockDim.x) qh[c] = __float2half(q[c]);
    __syncthreads();
    for (int r = warp; r < n && r < 9; r += nwarp) {
        const float* rr = rows[r];
        float ss = 0.f;
        int c = lane;
        for (; c + 32 * (RA_U - 1) < d; c += 32 * RA_U) {
            float v[RA_U];
            #pragma unroll
            for (int j = 0; j < RA_U; ++j) v[j] = rr[c + 32 * j];
            #pragma unroll
            for (int j = 0; j < RA_U; ++j) ss += v[j] * v[j];
        }
        for (; c < d; c += 32) {
            const float v = rr[c];
            ss += v * v;
        }
        #pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) scale[r] = rsqrtf(ss / d + eps);
    }
    __syncthreads();
    for (int r = warp; r < n && r < 9; r += nwarp) {
        const float* rr = rows[r];
        const float sr = scale[r];
        float acc = 0.f;
        int c = lane;
        for (; c + 32 * (RA_U - 1) < d; c += 32 * RA_U) {
            float v[RA_U];
            #pragma unroll
            for (int j = 0; j < RA_U; ++j) v[j] = rr[c + 32 * j];
            #pragma unroll
            for (int j = 0; j < RA_U; ++j) acc += __half2float(__float2half(v[j] * sr)) * __half2float(qh[c + 32 * j]);
        }
        for (; c < d; c += 32)
            acc += __half2float(__float2half(rr[c] * sr)) * __half2float(qh[c]);
        #pragma unroll
        for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) score[r] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float m = score[0];
        for (int r = 1; r < n; ++r) m = fmaxf(m, score[r]);
        const float inv = rsqrtf((float)d);
        float s = 0.f;
        for (int r = 0; r < n; ++r) {
            p[r] = expf((score[r] - m) * inv);
            s += p[r];
        }
        for (int r = 0; r < n; ++r) p[r] /= s;
    }
    __syncthreads();
    for (int c = tid; c < d; c += blockDim.x) {
        float v[9];
        #pragma unroll
        for (int r = 0; r < 9; ++r) v[r] = r < n ? rows[r][c] : 0.f;      // all row loads in flight before the in-order sum
        float acc = 0.f;
        #pragma unroll
        for (int r = 0; r < 9; ++r)
            if (r < n) acc += p[r] * (v[r] * scale[r]);
        out[c] = acc;
    }
}

// attention epilogue of a decode visit: out16 = half(o * sigmoid(g)) with the cupy chain's exact rounding steps
// (-g, expf, 1 + e, 1 / x, o * gate, half), 7 elementwise launches in one (INK2_DECODE_EPI)
__global__ void attn_epilogue(const float* __restrict__ oh, const float* __restrict__ g, __half* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float e = expf(-g[i]);
    const float gate = 1.0f / __fadd_rn(1.0f, e);
    out[i] = __float2half(__fmul_rn(oh[i], gate));
}

__global__ void norm_wts8(const float* __restrict__ w, float* __restrict__ out, int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* a = w + (long long)b * 8;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = a[i];
    const float s = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[1]), __fadd_rn(v[2], v[3])),
                              __fadd_rn(__fadd_rn(v[4], v[5]), __fadd_rn(v[6], v[7])));
    const float den = __fadd_rn(s, 1e-20f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[(long long)b * 8 + i] = __fdiv_rn(v[i], den);
}

// res_attn_q0 for a whole window: block b = row b; tab[b * 9 + r] is the pointer of row b's r-th block state.
// Same body as res_attn_q0 (bitwise per row); one launch per query for all rows.
__global__ void res_attn_q0_rows(const float* const* __restrict__ tab, int n, const float* __restrict__ q, float eps,
                                 float* __restrict__ out, int d) {
    __shared__ float scale[9], score[9], p[9];
    __shared__ __half qh[2304];
    const float* const* rows = tab + (long long)blockIdx.x * 9;
    out += (long long)blockIdx.x * d;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarp = blockDim.x >> 5;
    for (int c = tid; c < d; c += blockDim.x) qh[c] = __float2half(q[c]);
    __syncthreads();
    for (int r = warp; r < n && r < 9; r += nwarp) {
        float ss = 0.f;
        for (int c = lane; c < d; c += 32) {
            const float v = rows[r][c];
            ss += v * v;
        }
        #pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) scale[r] = rsqrtf(ss / d + eps);
    }
    __syncthreads();
    for (int r = warp; r < n && r < 9; r += nwarp) {
        float acc = 0.f;
        for (int c = lane; c < d; c += 32)
            acc += __half2float(__float2half(rows[r][c] * scale[r])) * __half2float(qh[c]);
        #pragma unroll
        for (int o = 16; o; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) score[r] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float m = score[0];
        for (int r = 1; r < n; ++r) m = fmaxf(m, score[r]);
        const float inv = rsqrtf((float)d);
        float s = 0.f;
        for (int r = 0; r < n; ++r) {
            p[r] = expf((score[r] - m) * inv);
            s += p[r];
        }
        for (int r = 0; r < n; ++r) p[r] /= s;
    }
    __syncthreads();
    for (int c = tid; c < d; c += blockDim.x) {
        float acc = 0.f;
        for (int r = 0; r < n; ++r) acc += p[r] * (rows[r][c] * scale[r]);
        out[c] = acc;
    }
}

// dwconv_fused over B consecutive rows of ONE sequence: thread = channel, rows in order; the fp16 history
// is rounded between rows exactly as B sequential dwconv_fused launches leave it.
__global__ void dwconv_seq(__half* __restrict__ state, const void* __restrict__ w,
                           const float* __restrict__ x, float* __restrict__ out,
                           int C, int w_half, int B) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = __half2float(state[c]), s1 = __half2float(state[C + c]), s2 = __half2float(state[2 * C + c]);
    const long long q = (long long)c * 4;
    float w0, w1, w2, w3;
    if (w_half) {
        const __half* wh = (const __half*)w;
        w0 = __half2float(wh[q]); w1 = __half2float(wh[q + 1]);
        w2 = __half2float(wh[q + 2]); w3 = __half2float(wh[q + 3]);
    } else {
        const float* wf = (const float*)w;
        w0 = wf[q]; w1 = wf[q + 1]; w2 = wf[q + 2]; w3 = wf[q + 3];
    }
    for (int r = 0; r < B; ++r) {
        const float xv = x[(long long)r * C + c];
        out[(long long)r * C + c] = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xv + xv) * 0.4472135955f;
        s0 = s1; s1 = s2; s2 = __half2float(__float2half(xv));
    }
    state[c] = __float2half(s0); state[C + c] = __float2half(s1); state[2 * C + c] = __float2half(s2);
}

__global__ void gate_gh_batch(const float* __restrict__ h, const float* __restrict__ m,
                              const __half* __restrict__ w_down, float eps,
                              __half* __restrict__ gh16, int d, int B) {
    __shared__ float sc[2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int slot = blockIdx.y;
    if (slot >= B) return;
    h += (long long)slot * d; m += (long long)slot * d; gh16 += (long long)slot * 64;
    if (warp < 2) {
        const float* row = warp ? m : h;
        float ss = 0.f;
        for (int c = lane; c < d; c += 32) { float v = row[c]; ss += v * v; }
        #pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sc[warp] = rsqrtf(ss / d + eps);
    }
    __syncthreads();
    const float2* hf = (const float2*)h;
    const float2* mf = (const float2*)m;
    for (int o = blockIdx.x * 8 + warp; o < 64; o += 8 * gridDim.x) {
        const __half2* wr = (const __half2*)(w_down + (long long)o * 2 * d);
        float ah = 0.f, am = 0.f;
        for (int c = lane; c < (d >> 1); c += 32) {
            const float2 v = hf[c];
            const float2 vs = make_float2(__half2float(__float2half(v.x * sc[0])),
                                          __half2float(__float2half(v.y * sc[0])));
            const float2 w2 = __half22float2(wr[c]);
            ah += w2.x * vs.x + w2.y * vs.y;
        }
        wr += d >> 1;
        for (int c = lane; c < (d >> 1); c += 32) {
            const float2 v = mf[c];
            const float2 vs = make_float2(__half2float(__float2half(v.x * sc[1])),
                                          __half2float(__float2half(v.y * sc[1])));
            const float2 w2 = __half22float2(wr[c]);
            am += w2.x * vs.x + w2.y * vs.y;
        }
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) { ah += __shfl_down_sync(0xffffffffu, ah, o2); am += __shfl_down_sync(0xffffffffu, am, o2); }
        if (lane == 0) gh16[o] = __float2half(ah + am);
    }
}

__global__ void gate_apply_batch(const float* __restrict__ h, const float* __restrict__ m,
                                 const __half* __restrict__ gh16,
                                 const __half* __restrict__ w_forget,
                                 const __half* __restrict__ w_gain,
                                 float* __restrict__ out, int d, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int slot = blockIdx.y;
    if (i >= d || slot >= B) return;
    h += (long long)slot * d; m += (long long)slot * d;
    gh16 += (long long)slot * 64; out += (long long)slot * d;
    const __half2* gh2 = (const __half2*)gh16;
    const __half2* fr = (const __half2*)(w_forget + (long long)i * 64);
    const __half2* gr = (const __half2*)(w_gain + (long long)i * 64);
    float f = 0.f, g = 0.f;
    for (int c = 0; c < 32; ++c) {
        const float2 x2 = __half22float2(gh2[c]);
        const float2 wf = __half22float2(fr[c]), wg = __half22float2(gr[c]);
        f += wf.x * x2.x + wf.y * x2.y;
        g += wg.x * x2.x + wg.y * x2.y;
    }
    const float forget = tanhf(f);
    out[i] = (1.0f - forget) * h[i] + tanhf(g) * m[i];
}

// gate_apply_batch for wide prefill windows: a block owns 128 outputs and GA_S slots; the 128 rows of w_forget / w_gain are read
// once into shared memory (row stride 33 half2: no bank conflicts) instead of 128 B per thread per slot straight from global.
// Same per-output expression and order of the 32 half2 steps as gate_apply_batch, so the rows are bitwise equal.
#define GA_S 32
__global__ void __launch_bounds__(128) gate_apply_tile(const float* __restrict__ h, const float* __restrict__ m,
                                 const __half* __restrict__ gh16,
                                 const __half* __restrict__ w_forget,
                                 const __half* __restrict__ w_gain,
                                 float* __restrict__ out, int d, int B) {
    __shared__ __half2 wf[128][33];
    __shared__ __half2 wg[128][33];
    __shared__ __half2 sg[GA_S][32];
    const int tid = threadIdx.x, i0 = blockIdx.x * 128, i = i0 + tid;
    for (int t = tid; t < 128 * 32; t += 128) {
        const int r = t >> 5, c = t & 31;
        const bool ok = i0 + r < d;
        wf[r][c] = ok ? ((const __half2*)w_forget)[(long long)(i0 + r) * 32 + c] : __half2();
        wg[r][c] = ok ? ((const __half2*)w_gain)[(long long)(i0 + r) * 32 + c] : __half2();
    }
    const int s0 = blockIdx.y * GA_S, ns = min(GA_S, B - s0);
    for (int t = tid; t < ns * 32; t += 128) sg[t >> 5][t & 31] = ((const __half2*)gh16)[(long long)s0 * 32 + t];
    __syncthreads();
    if (i >= d) return;
    for (int sl = 0; sl < ns; ++sl) {
        float f = 0.f, g = 0.f;
        for (int c = 0; c < 32; ++c) {
            const float2 x2 = __half22float2(sg[sl][c]);
            const float2 wfv = __half22float2(wf[tid][c]), wgv = __half22float2(wg[tid][c]);
            f += wfv.x * x2.x + wfv.y * x2.y;
            g += wgv.x * x2.x + wgv.y * x2.y;
        }
        const long long o = (long long)(s0 + sl) * d + i;
        const float forget = tanhf(f);
        out[o] = (1.0f - forget) * h[o] + tanhf(g) * m[o];
    }
}

__global__ void dwconv_batch(__half* __restrict__ state, const void* __restrict__ w,
                             const float* __restrict__ x, float* __restrict__ out,
                             int C, int w_half, int B) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int slot = blockIdx.y;
    if (c >= C || slot >= B) return;
    state += ((long long)slot * 3 * C) + c;
    x += (long long)slot * C + c; out += (long long)slot * C + c;
    float s0 = __half2float(state[0]), s1 = __half2float(state[C]), s2 = __half2float(state[2 * C]), xv = x[0];
    const long long q = (long long)c * 4;
    float w0, w1, w2, w3;
    if (w_half) {
        const __half* wh = (const __half*)w;
        w0 = __half2float(wh[q]); w1 = __half2float(wh[q + 1]); w2 = __half2float(wh[q + 2]); w3 = __half2float(wh[q + 3]);
    } else {
        const float* wf = (const float*)w;
        w0 = wf[q]; w1 = wf[q + 1]; w2 = wf[q + 2]; w3 = wf[q + 3];
    }
    // Inkling2LoopShortConvolution: (conv(x) + x) / sqrt(kernel_size + 1); the four taps are
    // the spec's l_cache (shortconv.l_cache = 4), so the scale is 1 / sqrt(5)
    out[0] = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xv + xv) * 0.4472135955f;
    state[0] = __float2half(s1); state[C] = __float2half(s2); state[2 * C] = __float2half(xv);
}

__global__ void rel_bias_prof_batch(const __half* __restrict__ rb,
                                     const __half* __restrict__ rel,
                                     float* __restrict__ prof,
                                     int extent, int nh, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int slot = blockIdx.y;
    if (i >= nh * extent || slot >= B) return;
    rel += (long long)slot * nh * 16;
    prof += ((long long)slot * nh + i / extent) * extent + i % extent;
    const __half2* r2 = (const __half2*)(rb + (long long)(i % extent) * 16);
    const __half2* q2 = (const __half2*)(rel + (i / extent) * 16);
    float acc = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 a = __half22float2(r2[j]), b = __half22float2(q2[j]);
        acc += a.x * b.x + a.y * b.y;
    }
    *prof = acc;
}

// Relative-bias profile: prof[h, e] = rb[e, 0..16) . rel[h, 0..16). nh*extent
// outputs of 16 MACs each; the generic shared-weight GEMV spent a whole warp per
// output (60 us per call, 48 calls per decode step). One thread per output.
__global__ void rel_bias_prof(const __half* __restrict__ rb,     // (extent, 16)
                              const __half* __restrict__ rel,    // (nh, 16)
                              float* __restrict__ prof,          // (nh, extent)
                              int extent, int nh) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nh * extent) return;
    const int h = i / extent, e = i - h * extent;
    const __half2* r2 = (const __half2*)(rb + (long long)e * 16);
    const __half2* q2 = (const __half2*)(rel + h * 16);
    float acc = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 a = __half22float2(r2[j]), b = __half22float2(q2[j]);
        acc += a.x * b.x + a.y * b.y;
    }
    prof[i] = acc;
}

// depthwise causal conv k4 in one launch (was concatenate + multiply + sum +
// in-place state shift = 4 CuPy kernels per call, ~96 calls per decode step).
__global__ void dwconv_fused(__half* __restrict__ state,          // (3, C) fp16 history
                             const void* __restrict__ w,          // (C, 4) fp32 or fp16 taps
                             const float* __restrict__ x,         // (C,) fp32
                             float* __restrict__ out,
                             int C, int w_half) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = __half2float(state[c]), s1 = __half2float(state[C + c]);
    float s2 = __half2float(state[2 * C + c]), xv = x[c];
    const long long q = (long long)c * 4;
    float w0, w1, w2, w3;
    if (w_half) {
        const __half* wh = (const __half*)w;
        w0 = __half2float(wh[q]); w1 = __half2float(wh[q + 1]);
        w2 = __half2float(wh[q + 2]); w3 = __half2float(wh[q + 3]);
    } else {
        const float* wf = (const float*)w;
        w0 = wf[q]; w1 = wf[q + 1]; w2 = wf[q + 2]; w3 = wf[q + 3];
    }
    out[c] = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xv + xv) * 0.4472135955f;   // 1 / sqrt(l_cache + 1)
    state[c] = __float2half(s1);                 // in-place shift: one launch
    state[C + c] = __float2half(s2);
    state[2 * C + c] = __float2half(xv);
}

// 4-stream MessageGate, two launches. The old single-block version did all
// 2304 output rows in 8 warps on one SM: 485 us/call (48 ms/step at 96 calls).
// gate_gh keeps the fixed-order 64-value reduction; gate_apply fans the 2304
// independent output rows across many blocks.
__device__ __forceinline__ void gate_gh_body(const float* __restrict__ h, const float* __restrict__ m,
                        const __half* __restrict__ w_down,     // (64, 2d)
                        float eps, __half* __restrict__ gh16, int d) {
    __shared__ float sc[2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (warp < 2) {
        const float* row = warp ? m : h;
        float ss = 0.f;
        for (int c = lane; c < d; c += 32) {
            const float v = row[c];
            ss += v * v;
        }
        #pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) sc[warp] = rsqrtf(ss / d + eps);
    }
    __syncthreads();
    const float2* hf = (const float2*)h;
    const float2* mf = (const float2*)m;
    for (int o = blockIdx.x * 8 + warp; o < 64; o += 8 * gridDim.x) {
        const __half2* wr = (const __half2*)(w_down + (long long)o * 2 * d);
        float ah = 0.f, am = 0.f;
        for (int c = lane; c < (d >> 1); c += 32) {
            const float2 v = hf[c];
            const float2 vs = make_float2(__half2float(__float2half(v.x * sc[0])),
                                          __half2float(__float2half(v.y * sc[0])));
            const float2 w2 = __half22float2(wr[c]);
            ah += w2.x * vs.x + w2.y * vs.y;
        }
        wr += d >> 1;
        for (int c = lane; c < (d >> 1); c += 32) {
            const float2 v = mf[c];
            const float2 vs = make_float2(__half2float(__float2half(v.x * sc[1])),
                                          __half2float(__float2half(v.y * sc[1])));
            const float2 w2 = __half22float2(wr[c]);
            am += w2.x * vs.x + w2.y * vs.y;
        }
        #pragma unroll
        for (int o2 = 16; o2; o2 >>= 1) {
            ah += __shfl_down_sync(0xffffffffu, ah, o2);
            am += __shfl_down_sync(0xffffffffu, am, o2);
        }
        if (lane == 0) gh16[o] = __float2half(ah + am);
    }
}

__device__ __forceinline__ void gate_apply_body(const float* __restrict__ h, const float* __restrict__ m,
                           const __half* __restrict__ gh16,
                           const __half* __restrict__ w_forget,   // (d, 64)
                           const __half* __restrict__ w_gain,     // (d, 64)
                           float* __restrict__ out, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    const __half2* gh2 = (const __half2*)gh16;
    const __half2* fr = (const __half2*)(w_forget + (long long)i * 64);
    const __half2* gr = (const __half2*)(w_gain + (long long)i * 64);
    float f = 0.f, g = 0.f;
    for (int c = 0; c < 32; ++c) {
        const float2 x2 = __half22float2(gh2[c]);
        const float2 wf = __half22float2(fr[c]), wg = __half22float2(gr[c]);
        f += wf.x * x2.x + wf.y * x2.y;
        g += wg.x * x2.x + wg.y * x2.y;
    }
    const float forget = tanhf(f);
    out[i] = (1.f - forget) * h[i] + tanhf(g) * m[i];
}

__global__ void gate_gh(const float* __restrict__ h, const float* __restrict__ m,
                        const __half* __restrict__ w_down, float eps, __half* __restrict__ gh16, int d) {
    gate_gh_body(h, m, w_down, eps, gh16, d);
}
__global__ void gate_apply(const float* __restrict__ h, const float* __restrict__ m, const __half* __restrict__ gh16,
                           const __half* __restrict__ w_forget, const __half* __restrict__ w_gain,
                           float* __restrict__ out, int d) {
    gate_apply_body(h, m, gh16, w_forget, w_gain, out, d);
}
// The three message gates of a visit (k, v, attn streams) are independent: one launch each for gh / apply, blockIdx.y = stream.
// Same body per block as gate_gh / gate_apply (bitwise).  gh16 holds 3 x 64 halves.
#define GATE3_ARGS(N) const float* __restrict__ h##N, const float* __restrict__ m##N, const __half* __restrict__ wd##N
__global__ void gate_gh3(GATE3_ARGS(0), GATE3_ARGS(1), GATE3_ARGS(2), float eps, __half* __restrict__ gh16, int d) {
    const int s = blockIdx.y;
    gate_gh_body(s == 0 ? h0 : s == 1 ? h1 : h2, s == 0 ? m0 : s == 1 ? m1 : m2, s == 0 ? wd0 : s == 1 ? wd1 : wd2, eps, gh16 + 64 * s, d);
}
#define GATE3A_ARGS(N) const float* __restrict__ h##N, const float* __restrict__ m##N, const __half* __restrict__ wf##N, \
                       const __half* __restrict__ wg##N, float* __restrict__ o##N
__global__ void gate_apply3(GATE3A_ARGS(0), GATE3A_ARGS(1), GATE3A_ARGS(2), const __half* __restrict__ gh16, int d) {
    const int s = blockIdx.y;
    gate_apply_body(s == 0 ? h0 : s == 1 ? h1 : h2, s == 0 ? m0 : s == 1 ? m1 : m2, gh16 + 64 * s,
                    s == 0 ? wf0 : s == 1 ? wf1 : wf2, s == 0 ? wg0 : s == 1 ? wg1 : wg2, s == 0 ? o0 : s == 1 ? o1 : o2, d);
}

// Attention bias, causal/window mask and sink softmax in one launch (was ~22
// CuPy launches per attention call). For head h and position t:
//   dist = pos - t;  valid = 0 <= dist < window (causal + sliding window ONLY; extent never masks);
//   a_t = att[h,t] + (valid ? (dist < extent ? prof[h, dist] : 0) : -1e30)   (reference: bias is zero beyond rel_extent)
//   p[h,t] = exp(a_t - m) / S,  m = max(max_t a_t, sink[h]),  S = sum_t exp(a_t - m) + exp(sink[h] - m)
// One block per head; fixed-order block reductions (run-to-run deterministic).
__global__ void attn_bias_softmax(const float* __restrict__ att,      // (nh, T)
                                  const float* __restrict__ prof,     // (nh, extent)
                                  const int* __restrict__ pos_dev,
                                  const float* __restrict__ sink,     // (nh,)
                                  int T, int extent, int window,
                                  float* __restrict__ p) {            // (nh, T)
    __shared__ float red[256], sh[2];
    const int h = blockIdx.x, tid = threadIdx.x;
    const float* a = att + (long long)h * T;
    const float* pr = prof + (long long)h * extent;
    const int pos = pos_dev[0];
    float mx = -1e30f;
    for (int t = tid; t < T; t += blockDim.x) {
        const int dist = (pos - t + T) % T;          // physical slot -> logical distance
        const int logical = pos - dist;
        if (logical >= 0 && dist < window) {
            const float v = a[t] + (dist < extent ? pr[dist] : 0.f);
            mx = fmaxf(mx, v);
        }
    }
    red[tid] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        const float m = fmaxf(red[0], sink[h]);
        sh[0] = m;
        sh[1] = expf(sink[h] - m);
    }
    __syncthreads();
    const float m = sh[0];
    float s = 0.f;
    float* ph = p + (long long)h * T;
    for (int t = tid; t < T; t += blockDim.x) {
        const int dist = (pos - t + T) % T;
        const int logical = pos - dist;
        float e = 0.f;
        if (logical >= 0 && dist < window)
            e = expf(a[t] + (dist < extent ? pr[dist] : 0.f) - m);
        ph[t] = e;
        s += e;
    }
    red[tid] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = sh[1];
        for (int w = 0; w < blockDim.x; ++w) tot += red[w];
        sh[1] = tot;
    }
    __syncthreads();
    for (int t = tid; t < T; t += blockDim.x) ph[t] /= sh[1];
}

// ---- prefill window attention (INK2_PREFILL_ATTN) --------------------------------
// One launch per layer visit for a whole prefill window. Block = (head, tile of 32 window rows);
// K/V stream through smem in 32-key tiles with an online softmax in FP32 (fp16 is storage only).
// Row r (position p0+r) sees logical keys t with 0 <= p0+r-t < lim (lim = window; extent only bounds the bias, which is 0 beyond it):
// t < p0 from the KV ring (slot t % T, still holding pre-window rows), t >= p0 from the window's
// own staged K/V (Kw/Vw, fp16, what the ring store writes after this kernel).
// Math = attn_scores + attn_bias_softmax + attn_out: a = (q.k)*rsqrt(hd) + prof[min(dist, extent-1)],
// the sink is a logit with value 0 (m starts at sink, l at 1). hd must be 128.
__global__ void __launch_bounds__(256) attn_prefill(
        const __half* __restrict__ q,      // (B, nh, 128) fp16
        const __half* __restrict__ Kc, const __half* __restrict__ Vc,   // ring (T, nkv, 128)
        const __half* __restrict__ Kw, const __half* __restrict__ Vw,   // window (B, nkv, 128)
        const float* __restrict__ prof,    // (B, nh, extent)
        const float* __restrict__ sink,    // (B, nh)
        float* __restrict__ out,           // (B, nh, 128)
        int nh, int nkv, int T, int rep, int B, int p0, int extent, int lim) {
    __shared__ float Ks[32 * 129];
    __shared__ __half Vs[32 * 128];
    __shared__ __half Qs[32 * 128];
    __shared__ float Ps[8][4][32];
    const int h = blockIdx.x, r0 = blockIdx.y * 32, kv = h / rep;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int nrows = min(32, B - r0);
    const float scale = rsqrtf(128.f);
    for (int i = tid; i < nrows * 128; i += 256)
        Qs[i] = q[((long long)(r0 + (i >> 7)) * nh + h) * 128 + (i & 127)];
    float m[4], l[4], acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rr = r0 + w * 4 + j;
        m[j] = rr < B ? sink[(long long)rr * nh + h] : 0.f;
        l[j] = 1.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
    }
    const int tstart = max(0, p0 + r0 - lim + 1);
    const int tend = p0 + r0 + nrows - 1;
    for (int t0 = tstart; t0 <= tend; t0 += 32) {
        __syncthreads();
        for (int e = 0; e < 16; ++e) {
            const int idx = tid + e * 256, key = idx >> 7, d = idx & 127, t = t0 + key;
            float kf = 0.f; __half vh = __float2half(0.f);
            if (t <= tend) {
                const __half* ks; const __half* vs;
                if (t < p0) {
                    const long long o = ((long long)(t % T) * nkv + kv) * 128 + d;
                    ks = Kc + o; vs = Vc + o;
                } else {
                    const long long o = ((long long)(t - p0) * nkv + kv) * 128 + d;
                    ks = Kw + o; vs = Vw + o;
                }
                kf = __half2float(*ks); vh = *vs;
            }
            Ks[key * 129 + d] = kf;
            Vs[key * 128 + d] = vh;
        }
        __syncthreads();
        const int t = t0 + lane;
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll 8
        for (int d = 0; d < 128; ++d) {
            const float kd = Ks[lane * 129 + d];
            #pragma unroll
            for (int j = 0; j < 4; ++j) s[j] += __half2float(Qs[(w * 4 + j) * 128 + d]) * kd;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int rr = r0 + w * 4 + j, dist = p0 + rr - t;
            float a = -1e30f;
            if (rr < B && dist >= 0 && dist < lim)
                a = s[j] * scale + (dist < extent ? prof[((long long)rr * nh + h) * extent + dist] : 0.f);
            float tm = a;
            #pragma unroll
            for (int o2 = 16; o2; o2 >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o2));
            const float mn = fmaxf(m[j], tm), sc = expf(m[j] - mn), p = expf(a - mn);
            float ps = p;
            #pragma unroll
            for (int o2 = 16; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
            l[j] = l[j] * sc + ps;
            m[j] = mn;
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= sc;
            Ps[w][j][lane] = p;
        }
        __syncwarp();
        #pragma unroll 4
        for (int k = 0; k < 32; ++k) {
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = __half2float(Vs[k * 128 + lane + 32 * i]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = Ps[w][j][k];
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[j][i] += p * v[i];
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rr = r0 + w * 4 + j;
        if (rr < B)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                out[((long long)rr * nh + h) * 128 + lane + 32 * i] = acc[j][i] / l[j];
    }
}

__global__ void __launch_bounds__(256) attn_prefill_q(
        const __half* __restrict__ q,      // (B, nh, 128) fp16
        const unsigned char* __restrict__ Kc, const unsigned char* __restrict__ Vc,   // ring (T, nkv, KQ_ROW / VQ_ROW)
        const unsigned char* __restrict__ Kw, const unsigned char* __restrict__ Vw,   // quantised window (B, nkv, KQ_ROW / VQ_ROW)
        const float* __restrict__ prof,    // (B, nh, extent)
        const float* __restrict__ sink,    // (B, nh)
        float* __restrict__ out,           // (B, nh, 128)
        int nh, int nkv, int T, int rep, int B, int p0, int extent, int lim) {
    __shared__ float Ks[32 * 129];
    __shared__ float Vs[32 * 128];
    __shared__ __half Qs[32 * 128];
    __shared__ float Ps[8][4][32];
    const int h = blockIdx.x, r0 = blockIdx.y * 32, kv = h / rep;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int nrows = min(32, B - r0);
    const float scale = rsqrtf(128.f);
    for (int i = tid; i < nrows * 128; i += 256)
        Qs[i] = q[((long long)(r0 + (i >> 7)) * nh + h) * 128 + (i & 127)];
    float m[4], l[4], acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rr = r0 + w * 4 + j;
        m[j] = rr < B ? sink[(long long)rr * nh + h] : 0.f;
        l[j] = 1.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
    }
    const int tstart = max(0, p0 + r0 - lim + 1);
    const int tend = p0 + r0 + nrows - 1;
    for (int t0 = tstart; t0 <= tend; t0 += 32) {
        __syncthreads();
        for (int e = 0; e < 16; ++e) {
            const int idx = tid + e * 256, key = idx >> 7, d = idx & 127, t = t0 + key;
            float kf = 0.f, vf = 0.f;
            if (t <= tend) {
                const unsigned char* kr; const unsigned char* vr;
                if (t < p0) {
                    const long long o = (long long)(t % T) * nkv + kv;
                    kr = Kc + o * KQ_ROW; vr = Vc + o * VQ_ROW;
                } else {
                    const long long o = (long long)(t - p0) * nkv + kv;
                    kr = Kw + o * KQ_ROW; vr = Vw + o * VQ_ROW;
                }
                kf = kq_at(kr, d); vf = vq_at(vr, d);
            }
            Ks[key * 129 + d] = kf;
            Vs[key * 128 + d] = vf;
        }
        __syncthreads();
        const int t = t0 + lane;
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll 8
        for (int d = 0; d < 128; ++d) {
            const float kd = Ks[lane * 129 + d];
            #pragma unroll
            for (int j = 0; j < 4; ++j) s[j] += __half2float(Qs[(w * 4 + j) * 128 + d]) * kd;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int rr = r0 + w * 4 + j, dist = p0 + rr - t;
            float a = -1e30f;
            if (rr < B && dist >= 0 && dist < lim)
                a = s[j] * scale + (dist < extent ? prof[((long long)rr * nh + h) * extent + dist] : 0.f);
            float tm = a;
            #pragma unroll
            for (int o2 = 16; o2; o2 >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o2));
            const float mn = fmaxf(m[j], tm), sc = expf(m[j] - mn), p = expf(a - mn);
            float ps = p;
            #pragma unroll
            for (int o2 = 16; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
            l[j] = l[j] * sc + ps;
            m[j] = mn;
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= sc;
            Ps[w][j][lane] = p;
        }
        __syncwarp();
        #pragma unroll 4
        for (int k = 0; k < 32; ++k) {
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = Vs[k * 128 + lane + 32 * i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float p = Ps[w][j][k];
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[j][i] += p * v[i];
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rr = r0 + w * 4 + j;
        if (rr < B)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                out[((long long)rr * nh + h) * 128 + lane + 32 * i] = acc[j][i] / l[j];
    }
}

// ---- attn_prefill_kv: KV-head-shared register-tiled prefill attention ----
// Block = (kv head, R = 48/rep window rows): 48 (row, head) pairs share one K/V tile (dequantised once per
// tile for all `rep` heads). Warp w owns pairs 6w..6w+5; QK: lane = (3 pairs, 2 keys), PV: lane = 4 head-dim
// columns x 6 pairs. d-sum and key-sum orders match attn_prefill (ascending), only the tile boundaries differ.
#define AP2_PAIRS 48
#define AP2_SPL 0
#define AP2_PM ((float*)0)
#define AP2_PL ((float*)0)
#define AP2_PACC ((float*)0)
#define AP2_TPS 1
#define AP2_PPW 6
#define AP2_BODY(LOADK, LOADV) \
    __shared__ __align__(16) float Qs[AP2_PAIRS * 128]; \
    __shared__ __align__(16) float KV[32 * 132]; \
    __shared__ __align__(16) float Ps[8][AP2_PPW][32]; \
    const int g = blockIdx.x, R = AP2_PAIRS / rep, r0 = blockIdx.y * R; \
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31; \
    const int nrows = min(R, B - r0); \
    const float scale = rsqrtf(128.f); \
    for (int i = tid; i < AP2_PAIRS * 16; i += 256) { \
        const int p = i >> 4, c = (i & 15) * 8, row = r0 + p / rep, h = g * rep + p % rep; \
        float4 o0 = make_float4(0.f, 0.f, 0.f, 0.f), o1 = o0; \
        if (row < B) { \
            const uint4 u = *(const uint4*)(q + ((long long)row * nh + h) * 128 + c); \
            const __half2* hp = (const __half2*)&u; \
            float2 a = __half22float2(hp[0]), b = __half22float2(hp[1]), cc = __half22float2(hp[2]), d = __half22float2(hp[3]); \
            o0 = make_float4(a.x, a.y, b.x, b.y); o1 = make_float4(cc.x, cc.y, d.x, d.y); \
        } \
        *(float4*)(Qs + p * 128 + c) = o0; *(float4*)(Qs + p * 128 + c + 4) = o1; \
    } \
    float m[AP2_PPW], l[AP2_PPW], acc[AP2_PPW][4]; \
    int prow[AP2_PPW], ph[AP2_PPW]; \
    _Pragma("unroll") for (int j = 0; j < AP2_PPW; ++j) { \
        const int p = w * AP2_PPW + j; \
        prow[j] = r0 + p / rep; ph[j] = g * rep + p % rep; \
        m[j] = prow[j] < B ? sink[(long long)prow[j] * nh + ph[j]] : 0.f; \
        l[j] = (AP2_SPL && blockIdx.z > 0) ? 0.f : 1.f; \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) acc[j][i] = 0.f; \
    } \
    const int tstart0 = max(0, p0 + r0 - lim + 1); \
    const int tend = p0 + r0 + nrows - 1; \
    int tstart = tstart0, tstop = tend; \
    if (AP2_SPL) { /* split-K: this block walks tiles [z*per, (z+1)*per) of the row group's key range */ \
        tstart = tstart0 + 32 * AP2_TPS * (int)blockIdx.z; tstop = min(tend, tstart + 32 * AP2_TPS - 1); } \
    const int lk = tid >> 3, lc = (tid & 7) * 16; \
    for (int t0 = tstart; t0 <= tstop; t0 += 32) { \
        __syncthreads(); \
        { \
            const int t = t0 + lk; \
            float4 f0 = make_float4(0.f,0.f,0.f,0.f), f1 = f0, f2 = f0, f3 = f0; \
            if (t <= tend) { LOADK } \
            *(float4*)(KV + lk * 132 + lc) = f0; *(float4*)(KV + lk * 132 + lc + 4) = f1; \
            *(float4*)(KV + lk * 132 + lc + 8) = f2; *(float4*)(KV + lk * 132 + lc + 12) = f3; \
        } \
        __syncthreads(); \
        const int pg = lane >> 4, kl = lane & 15, tA = t0 + kl, tB = t0 + kl + 16; \
        float sA[3], sB[3]; \
        _Pragma("unroll") for (int j = 0; j < 3; ++j) { sA[j] = 0.f; sB[j] = 0.f; } \
        _Pragma("unroll 4") for (int d4 = 0; d4 < 32; ++d4) { \
            const float4 ka = *(const float4*)(KV + kl * 132 + d4 * 4); \
            const float4 kb = *(const float4*)(KV + (kl + 16) * 132 + d4 * 4); \
            _Pragma("unroll") for (int j = 0; j < 3; ++j) { \
                const float4 qv = *(const float4*)(Qs + (w * AP2_PPW + pg * 3 + j) * 128 + d4 * 4); \
                sA[j] += qv.x * ka.x; sA[j] += qv.y * ka.y; sA[j] += qv.z * ka.z; sA[j] += qv.w * ka.w; \
                sB[j] += qv.x * kb.x; sB[j] += qv.y * kb.y; sB[j] += qv.z * kb.z; sB[j] += qv.w * kb.w; \
            } \
        } \
        float mnO[3], scO[3], psO[3]; \
        _Pragma("unroll") for (int j = 0; j < 3; ++j) { \
            const int jj = pg * 3 + j; \
            const int rr = prow[0], dummy = 0; (void)dummy; \
            const int prr = r0 + (w * AP2_PPW + jj) / rep, phh = g * rep + (w * AP2_PPW + jj) % rep; \
            float aA = -1e30f, aB = -1e30f; \
            { const int dist = p0 + prr - tA; \
              if (prr < B && dist >= 0 && dist < lim) aA = sA[j] * scale + (dist < extent ? prof[((long long)prr * nh + phh) * extent + dist] : 0.f); } \
            { const int dist = p0 + prr - tB; \
              if (prr < B && dist >= 0 && dist < lim) aB = sB[j] * scale + (dist < extent ? prof[((long long)prr * nh + phh) * extent + dist] : 0.f); } \
            float tm = fmaxf(aA, aB); \
            _Pragma("unroll") for (int o2 = 8; o2; o2 >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o2)); \
            const float mo = pg ? m[3 + j] : m[j]; \
            const float mn = fmaxf(mo, tm), sc = expf(mo - mn), pA = expf(aA - mn), pB = expf(aB - mn); \
            float ps = pA + pB; \
            _Pragma("unroll") for (int o2 = 8; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2); \
            mnO[j] = mn; scO[j] = sc; psO[j] = ps; \
            Ps[w][jj][kl] = pA; Ps[w][jj][kl + 16] = pB; \
        } \
        _Pragma("unroll") for (int j = 0; j < 3; ++j) { \
            const float mo = __shfl_xor_sync(0xffffffffu, mnO[j], 16), so = __shfl_xor_sync(0xffffffffu, scO[j], 16), po = __shfl_xor_sync(0xffffffffu, psO[j], 16); \
            const float m0 = pg ? mo : mnO[j], s0 = pg ? so : scO[j], p0_ = pg ? po : psO[j]; \
            const float m1 = pg ? mnO[j] : mo, s1 = pg ? scO[j] : so, p1_ = pg ? psO[j] : po; \
            l[j] = l[j] * s0 + p0_; m[j] = m0; \
            l[3 + j] = l[3 + j] * s1 + p1_; m[3 + j] = m1; \
            _Pragma("unroll") for (int i = 0; i < 4; ++i) { acc[j][i] *= s0; acc[3 + j][i] *= s1; } \
        } \
        __syncthreads(); \
        { \
            const int t = t0 + lk; \
            float4 f0 = make_float4(0.f,0.f,0.f,0.f), f1 = f0, f2 = f0, f3 = f0; \
            if (t <= tend) { LOADV } \
            *(float4*)(KV + lk * 128 + lc) = f0; *(float4*)(KV + lk * 128 + lc + 4) = f1; \
            *(float4*)(KV + lk * 128 + lc + 8) = f2; *(float4*)(KV + lk * 128 + lc + 12) = f3; \
        } \
        __syncthreads(); \
        _Pragma("unroll 2") for (int k4 = 0; k4 < 8; ++k4) { \
            float4 vv[4]; \
            _Pragma("unroll") for (int kk = 0; kk < 4; ++kk) vv[kk] = *(const float4*)(KV + (k4 * 4 + kk) * 128 + lane * 4); \
            _Pragma("unroll") for (int j = 0; j < AP2_PPW; ++j) { \
                const float4 pv = *(const float4*)&Ps[w][j][k4 * 4]; \
                const float pk[4] = {pv.x, pv.y, pv.z, pv.w}; \
                _Pragma("unroll") for (int kk = 0; kk < 4; ++kk) { \
                    acc[j][0] += pk[kk] * vv[kk].x; acc[j][1] += pk[kk] * vv[kk].y; \
                    acc[j][2] += pk[kk] * vv[kk].z; acc[j][3] += pk[kk] * vv[kk].w; \
                } \
            } \
        } \
    } \
    _Pragma("unroll") for (int j = 0; j < AP2_PPW; ++j) { \
        if (prow[j] < B) { \
            if (AP2_SPL) { \
                const long long pi_ = ((long long)prow[j] * nh + ph[j]) * (int)gridDim.z + (int)blockIdx.z; \
                if (lane == 0) { AP2_PM[pi_] = m[j]; AP2_PL[pi_] = l[j]; } \
                *(float4*)(AP2_PACC + pi_ * 128 + lane * 4) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]); \
            } else { \
                *(float4*)(out + ((long long)prow[j] * nh + ph[j]) * 128 + lane * 4) = make_float4(acc[j][0] / l[j], acc[j][1] / l[j], acc[j][2] / l[j], acc[j][3] / l[j]); \
            } \
        } \
    }

#define AP2_F16_LD(SRC, OFFBASE) { \
    const __half* src; \
    if (t < p0) src = SRC##c + ((long long)(t % T) * nkv + g) * 128 + lc; \
    else src = SRC##w + ((long long)(t - p0) * nkv + g) * 128 + lc; \
    const uint4 u0 = *(const uint4*)src, u1 = *(const uint4*)(src + 8); \
    const __half2* a = (const __half2*)&u0; const __half2* b = (const __half2*)&u1; \
    float2 x0 = __half22float2(a[0]), x1 = __half22float2(a[1]), x2 = __half22float2(a[2]), x3 = __half22float2(a[3]); \
    float2 y0 = __half22float2(b[0]), y1 = __half22float2(b[1]), y2 = __half22float2(b[2]), y3 = __half22float2(b[3]); \
    f0 = make_float4(x0.x, x0.y, x1.x, x1.y); f1 = make_float4(x2.x, x2.y, x3.x, x3.y); \
    f2 = make_float4(y0.x, y0.y, y1.x, y1.y); f3 = make_float4(y2.x, y2.y, y3.x, y3.y); }

__global__ void __launch_bounds__(256, 2) attn_prefill_kv(
        const __half* __restrict__ q, const __half* __restrict__ Kc, const __half* __restrict__ Vc,
        const __half* __restrict__ Kw, const __half* __restrict__ Vw,
        const float* __restrict__ prof, const float* __restrict__ sink, float* __restrict__ out,
        int nh, int nkv, int T, int rep, int B, int p0, int extent, int lim) {
    AP2_BODY(AP2_F16_LD(K, 0), AP2_F16_LD(V, 0))
}

#define AP2_KQ_LD { \
    const unsigned char* r; \
    if (t < p0) r = Kc + ((long long)(t % T) * nkv + g) * KQ_ROW; else r = Kw + ((long long)(t - p0) * nkv + g) * KQ_ROW; \
    const uint2 u0 = *(const uint2*)(r + lc), u1 = *(const uint2*)(r + lc + 8); \
    const float dd = __half2float(((const __half*)(r + 128))[lc >> 5]); \
    const signed char* c0 = (const signed char*)&u0; const signed char* c1 = (const signed char*)&u1; \
    f0 = make_float4((float)c0[0] * dd, (float)c0[1] * dd, (float)c0[2] * dd, (float)c0[3] * dd); \
    f1 = make_float4((float)c0[4] * dd, (float)c0[5] * dd, (float)c0[6] * dd, (float)c0[7] * dd); \
    f2 = make_float4((float)c1[0] * dd, (float)c1[1] * dd, (float)c1[2] * dd, (float)c1[3] * dd); \
    f3 = make_float4((float)c1[4] * dd, (float)c1[5] * dd, (float)c1[6] * dd, (float)c1[7] * dd); }
#define AP2_VQ_LD { \
    const unsigned char* r; \
    if (t < p0) r = Vc + ((long long)(t % T) * nkv + g) * VQ_ROW; else r = Vw + ((long long)(t - p0) * nkv + g) * VQ_ROW; \
    const uint2 u = *(const uint2*)(r + (lc >> 1)); \
    const float dd = __half2float(((const __half*)(r + 64))[lc >> 5]); \
    const unsigned char* b = (const unsigned char*)&u; \
    float e[16]; \
    _Pragma("unroll") for (int i = 0; i < 8; ++i) { e[2 * i] = (float)((int)(b[i] & 15u) - 8) * dd; e[2 * i + 1] = (float)((int)(b[i] >> 4) - 8) * dd; } \
    f0 = make_float4(e[0], e[1], e[2], e[3]); f1 = make_float4(e[4], e[5], e[6], e[7]); \
    f2 = make_float4(e[8], e[9], e[10], e[11]); f3 = make_float4(e[12], e[13], e[14], e[15]); }

__global__ void __launch_bounds__(256, 2) attn_prefill_kv_q(
        const __half* __restrict__ q, const unsigned char* __restrict__ Kc, const unsigned char* __restrict__ Vc,
        const unsigned char* __restrict__ Kw, const unsigned char* __restrict__ Vw,
        const float* __restrict__ prof, const float* __restrict__ sink, float* __restrict__ out,
        int nh, int nkv, int T, int rep, int B, int p0, int extent, int lim) {
    AP2_BODY(AP2_KQ_LD, AP2_VQ_LD)
}

// split-K variant (INK2_PREFILL_ATTN_SPLIT): grid z = number of key splits; each block writes the fp32 (m, l, acc) partial of its tile
// range (split 0 carries the sink: l starts at 1, the others at 0 with the same m start) and attn_prefill_combine merges them.
__global__ void __launch_bounds__(256, 2) attn_prefill_kv_q_split(
        const __half* __restrict__ q, const unsigned char* __restrict__ Kc, const unsigned char* __restrict__ Vc,
        const unsigned char* __restrict__ Kw, const unsigned char* __restrict__ Vw,
        const float* __restrict__ prof, const float* __restrict__ sink, float* __restrict__ out,
        int nh, int nkv, int T, int rep, int B, int p0, int extent, int lim,
        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc, int tps) {
#undef AP2_SPL
#undef AP2_PM
#undef AP2_PL
#undef AP2_PACC
#undef AP2_TPS
#define AP2_SPL 1
#define AP2_PM pm
#define AP2_TPS tps
#define AP2_PL pl
#define AP2_PACC pacc
    AP2_BODY(AP2_KQ_LD, AP2_VQ_LD)
}
#undef AP2_SPL
#undef AP2_PM
#undef AP2_PL
#undef AP2_PACC
#undef AP2_TPS
#define AP2_SPL 0
#define AP2_PM ((float*)0)
#define AP2_PL ((float*)0)
#define AP2_PACC ((float*)0)
#define AP2_TPS 1

// out[(row*nh+h)*128 + c] = sum_s acc_s[c] e^(m_s - M) / sum_s l_s e^(m_s - M); one block (128 threads) per (row, head)
__global__ void attn_prefill_combine(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                                     float* __restrict__ out, int S) {
    const long long rh = blockIdx.x;
    const int c = threadIdx.x;
    float M = -3.0e38f;
    for (int s = 0; s < S; ++s) M = fmaxf(M, pm[rh * S + s]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < S; ++s) {
        const float w = expf(pm[rh * S + s] - M);
        L += pl[rh * S + s] * w;
        A += pacc[(rh * S + s) * 128 + c] * w;
    }
    out[rh * 128 + c] = A / L;
}

// ---- attn_prefill_dp: int8 dp4a QK, 96 (row, head) pairs per block, split-K (INK2_PREFILL_ATTN_DP4A) -------------------
// Block = (kv head, R = 96/rep window rows, key split z). K stays the int8 + per-32 scale the ring stores; Q is quantised per
// (row, head, 32-d group) to int8 (scale max/127, with 1/sqrt(128) folded in) so a score is 4 group dot products of dp4a ints times
// sq*sk. Softmax and P.V stay fp32 (V is dequantised to fp32 in smem). Warp w owns pairs 12w..12w+11: QK lane = (3 pairs, 4 keys),
// softmax lane<24 = (pair, 16 keys), PV lane = 4 head-dim columns x 12 pairs. 16-byte smem chunks are XOR-swizzled by (row & 7).
#define APD_PAIRS 96
#define APD_PPW 12
__global__ void __launch_bounds__(256, 2) attn_prefill_dp(
        const __half* __restrict__ q, const unsigned char* __restrict__ Kc, const unsigned char* __restrict__ Vc,
        const unsigned char* __restrict__ Kw, const unsigned char* __restrict__ Vw,
        const float* __restrict__ prof, const float* __restrict__ sink, float* __restrict__ out,
        int nh, int nkv, int T, int rep, int B, int p0, int extent, int lim,
        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc, int tps) {
    __shared__ __align__(16) signed char Qi[APD_PAIRS * 128];
    __shared__ __align__(16) float Qsc[APD_PAIRS * 4];
    __shared__ __align__(16) signed char Ki[32 * 128];
    __shared__ __align__(16) float Ksc[32 * 4];
    __shared__ __align__(16) float Vs[32 * 128];
    __shared__ __align__(16) float Ps[APD_PAIRS * 32];
    __shared__ __align__(16) float Scs[APD_PAIRS];
    __shared__ __align__(16) float Fm[APD_PAIRS];
    __shared__ __align__(16) float Fl[APD_PAIRS];
    const int g = blockIdx.x, R = APD_PAIRS / rep, r0 = blockIdx.y * R;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int nrows = min(R, B - r0);
    const int S = (int)gridDim.z, sidx = (int)blockIdx.z;
    // ---- prologue: quantise this block's Q rows (task = pair x 32-d group)
    for (int i = tid; i < APD_PAIRS * 4; i += 256) {
        const int p = i >> 2, gq = i & 3, row = r0 + p / rep, h = g * rep + p % rep;
        float v[32];
        float amax = 0.f;
        if (row < B) {
            const uint4* src = (const uint4*)(q + ((long long)row * nh + h) * 128 + gq * 32);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 u = src[c];
                const __half2* hp = (const __half2*)&u;
                #pragma unroll
                for (int e = 0; e < 4; ++e) { const float2 f = __half22float2(hp[e]); v[c * 8 + e * 2] = f.x; v[c * 8 + e * 2 + 1] = f.y; }
            }
            #pragma unroll
            for (int e = 0; e < 32; ++e) amax = fmaxf(amax, fabsf(v[e]));
        } else {
            #pragma unroll
            for (int e = 0; e < 32; ++e) v[e] = 0.f;
        }
        const float inv = amax > 0.f ? 127.f / amax : 0.f;
        Qsc[p * 4 + gq] = amax * (1.f / 127.f) * rsqrtf(128.f);
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            int wd[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int a0 = __float2int_rn(v[c * 16 + e * 4] * inv), a1 = __float2int_rn(v[c * 16 + e * 4 + 1] * inv);
                int a2 = __float2int_rn(v[c * 16 + e * 4 + 2] * inv), a3 = __float2int_rn(v[c * 16 + e * 4 + 3] * inv);
                wd[e] = (a0 & 255) | ((a1 & 255) << 8) | ((a2 & 255) << 16) | ((a3 & 255) << 24);
            }
            const int chunk = gq * 2 + c;
            *(uint4*)(Qi + p * 128 + ((chunk ^ (p & 7)) << 4)) = make_uint4(wd[0], wd[1], wd[2], wd[3]);
        }
    }
    // per-lane softmax state (lane < 24 owns one pair)
    const int sp = w * APD_PPW + (lane >> 1), shalf = lane & 1;
    const int srow = r0 + sp / rep, sh = g * rep + sp % rep;
    float m_r = 0.f, l_r = (sidx > 0) ? 0.f : 1.f;
    if (lane < 24 && srow < B) m_r = sink[(long long)srow * nh + sh];
    float acc[APD_PPW][4];
    #pragma unroll
    for (int j = 0; j < APD_PPW; ++j) { acc[j][0] = 0.f; acc[j][1] = 0.f; acc[j][2] = 0.f; acc[j][3] = 0.f; }
    const int tstart0 = max(0, p0 + r0 - lim + 1);
    const int tend = p0 + r0 + nrows - 1;
    const int tstart = tstart0 + 32 * tps * sidx, tstop = min(tend, tstart + 32 * tps - 1);
    const int lk = tid >> 3, ln = tid & 7, lc = ln * 16;
    const int pg = lane >> 3, kl = lane & 7;
    for (int t0 = tstart; t0 <= tstop; t0 += 32) {
        __syncthreads();
        {   // K tile (int8 bytes + scales) and V tile (fp32) of key t0 + lk, 16 dims per thread
            const int t = t0 + lk;
            uint4 kw = make_uint4(0u, 0u, 0u, 0u);
            float ksv = 0.f;
            float4 f0 = make_float4(0.f, 0.f, 0.f, 0.f), f1 = f0, f2 = f0, f3 = f0;
            if (t <= tend) {
                const unsigned char* r;
                if (t < p0) r = Kc + ((long long)(t % T) * nkv + g) * KQ_ROW; else r = Kw + ((long long)(t - p0) * nkv + g) * KQ_ROW;
                const uint2 u0 = *(const uint2*)(r + lc), u1 = *(const uint2*)(r + lc + 8);
                kw = make_uint4(u0.x, u0.y, u1.x, u1.y);
                if ((ln & 1) == 0) ksv = __half2float(((const __half*)(r + 128))[lc >> 5]);
                const unsigned char* rv;
                if (t < p0) rv = Vc + ((long long)(t % T) * nkv + g) * VQ_ROW; else rv = Vw + ((long long)(t - p0) * nkv + g) * VQ_ROW;
                const uint2 u = *(const uint2*)(rv + (lc >> 1));
                const float dd = __half2float(((const __half*)(rv + 64))[lc >> 5]);
                const unsigned char* b = (const unsigned char*)&u;
                float e[16];
                #pragma unroll
                for (int i = 0; i < 8; ++i) { e[2 * i] = (float)((int)(b[i] & 15u) - 8) * dd; e[2 * i + 1] = (float)((int)(b[i] >> 4) - 8) * dd; }
                f0 = make_float4(e[0], e[1], e[2], e[3]); f1 = make_float4(e[4], e[5], e[6], e[7]);
                f2 = make_float4(e[8], e[9], e[10], e[11]); f3 = make_float4(e[12], e[13], e[14], e[15]);
            }
            *(uint4*)(Ki + lk * 128 + ((ln ^ (lk & 7)) << 4)) = kw;
            if ((ln & 1) == 0) Ksc[lk * 4 + (ln >> 1)] = ksv;
            *(float4*)(Vs + lk * 128 + lc) = f0; *(float4*)(Vs + lk * 128 + lc + 4) = f1;
            *(float4*)(Vs + lk * 128 + lc + 8) = f2; *(float4*)(Vs + lk * 128 + lc + 12) = f3;
        }
        __syncthreads();
        // ---- QK: lane = pairs {3pg..3pg+2} of the warp x keys {kl, kl+8, kl+16, kl+24}
        float s[3][4];
        #pragma unroll
        for (int j = 0; j < 3; ++j) { s[j][0] = 0.f; s[j][1] = 0.f; s[j][2] = 0.f; s[j][3] = 0.f; }
        const int pb = w * APD_PPW + pg * 3;
        #pragma unroll
        for (int gq = 0; gq < 4; ++gq) {
            int a[3][4];
            #pragma unroll
            for (int j = 0; j < 3; ++j) { a[j][0] = 0; a[j][1] = 0; a[j][2] = 0; a[j][3] = 0; }
            #pragma unroll
            for (int c2 = 0; c2 < 2; ++c2) {
                const int c = gq * 2 + c2;
                uint4 qv[3], kv[4];
                #pragma unroll
                for (int j = 0; j < 3; ++j) qv[j] = *(const uint4*)(Qi + (pb + j) * 128 + ((c ^ ((pb + j) & 7)) << 4));
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) kv[kk] = *(const uint4*)(Ki + (kl + 8 * kk) * 128 + ((c ^ kl) << 4));
                #pragma unroll
                for (int j = 0; j < 3; ++j)
                    #pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        a[j][kk] = __dp4a((int)qv[j].x, (int)kv[kk].x, a[j][kk]);
                        a[j][kk] = __dp4a((int)qv[j].y, (int)kv[kk].y, a[j][kk]);
                        a[j][kk] = __dp4a((int)qv[j].z, (int)kv[kk].z, a[j][kk]);
                        a[j][kk] = __dp4a((int)qv[j].w, (int)kv[kk].w, a[j][kk]);
                    }
            }
            float qs[3], ks[4];
            #pragma unroll
            for (int j = 0; j < 3; ++j) qs[j] = Qsc[(pb + j) * 4 + gq];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) ks[kk] = Ksc[(kl + 8 * kk) * 4 + gq];
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) s[j][kk] += (float)a[j][kk] * (qs[j] * ks[kk]);
        }
        // mask + relative bias, scores to the warp's Ps rows (float4 index swizzled by pair & 7)
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int p = pb + j, row = r0 + p / rep, hh = g * rep + p % rep;
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int key = kl + 8 * kk, dist = p0 + row - (t0 + key);
                float av = -1e30f;
                if (row < B && dist >= 0 && dist < lim) av = s[j][kk] + (dist < extent ? prof[((long long)row * nh + hh) * extent + dist] : 0.f);
                Ps[p * 32 + ((((key >> 2) ^ (p & 7))) << 2) + (key & 3)] = av;
            }
        }
        __syncwarp();
        // ---- online softmax: lane < 24 = (pair sp, key half)
        if (lane < 24) {
            float av[16];
            #pragma unroll
            for (int i4 = 0; i4 < 4; ++i4) {
                const float4 x = *(const float4*)(Ps + sp * 32 + (((shalf * 4 + i4) ^ (sp & 7)) << 2));
                av[i4 * 4] = x.x; av[i4 * 4 + 1] = x.y; av[i4 * 4 + 2] = x.z; av[i4 * 4 + 3] = x.w;
            }
            float tm = av[0];
            #pragma unroll
            for (int i = 1; i < 16; ++i) tm = fmaxf(tm, av[i]);
            tm = fmaxf(tm, __shfl_xor_sync(0x00ffffffu, tm, 1));
            const float mn = fmaxf(m_r, tm), sc = __expf(m_r - mn);
            float ps = 0.f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) { av[i] = __expf(av[i] - mn); ps += av[i]; }
            ps += __shfl_xor_sync(0x00ffffffu, ps, 1);
            l_r = l_r * sc + ps; m_r = mn;
            #pragma unroll
            for (int i4 = 0; i4 < 4; ++i4)
                *(float4*)(Ps + sp * 32 + (((shalf * 4 + i4) ^ (sp & 7)) << 2)) = make_float4(av[i4 * 4], av[i4 * 4 + 1], av[i4 * 4 + 2], av[i4 * 4 + 3]);
            if (shalf == 0) Scs[sp] = sc;
        }
        __syncwarp();
        // ---- PV: lane = columns 4*lane..+3 x the warp's 12 pairs
        #pragma unroll
        for (int j4 = 0; j4 < 3; ++j4) {
            const float4 sv = *(const float4*)(Scs + w * APD_PPW + j4 * 4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float f = (i == 0) ? sv.x : (i == 1) ? sv.y : (i == 2) ? sv.z : sv.w;
                const int j = j4 * 4 + i;
                acc[j][0] *= f; acc[j][1] *= f; acc[j][2] *= f; acc[j][3] *= f;
            }
        }
        #pragma unroll 2
        for (int k4 = 0; k4 < 8; ++k4) {
            float4 vv[4];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) vv[kk] = *(const float4*)(Vs + (k4 * 4 + kk) * 128 + lane * 4);
            #pragma unroll
            for (int j = 0; j < APD_PPW; ++j) {
                const int p = w * APD_PPW + j;
                const float4 pv = *(const float4*)(Ps + p * 32 + ((k4 ^ (p & 7)) << 2));
                const float pk[4] = {pv.x, pv.y, pv.z, pv.w};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    acc[j][0] += pk[kk] * vv[kk].x; acc[j][1] += pk[kk] * vv[kk].y;
                    acc[j][2] += pk[kk] * vv[kk].z; acc[j][3] += pk[kk] * vv[kk].w;
                }
            }
        }
    }
    if (lane < 24 && shalf == 0) { Fm[sp] = m_r; Fl[sp] = l_r; }
    __syncwarp();
    #pragma unroll
    for (int j = 0; j < APD_PPW; ++j) {
        const int p = w * APD_PPW + j, row = r0 + p / rep, hh = g * rep + p % rep;
        if (row < B) {
            const float mm = Fm[p], ll = Fl[p];
            if (S > 1) {
                const long long pi = ((long long)row * nh + hh) * S + sidx;
                if (lane == 0) { pm[pi] = mm; pl[pi] = ll; }
                *(float4*)(pacc + pi * 128 + lane * 4) = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
            } else {
                *(float4*)(out + ((long long)row * nh + hh) * 128 + lane * 4) = make_float4(acc[j][0] / ll, acc[j][1] / ll, acc[j][2] / ll, acc[j][3] / ll);
            }
        }
    }
}

// ring store of quantised window rows (bytes): dst[((p0 + r) % T) * n + i] = src[r * n + i]
__global__ void store_window_rows_q(unsigned char* __restrict__ dst, const unsigned char* __restrict__ src,
                                    int p0, int T, int n, int B) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i < n && r < B) dst[(long long)((p0 + r) % T) * n + i] = src[(long long)r * n + i];
}

// ring store of a prefill window's staged rows: dst[((p0 + r) % T) * n + i] = src[r * n + i]
__global__ void store_window_rows(__half* __restrict__ dst, const __half* __restrict__ src,
                                  int p0, int T, int n, int B) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i < n && r < B) dst[(long long)((p0 + r) % T) * n + i] = src[(long long)r * n + i];
}

// ---- decode slot cache ----------------------------------------
// Host-tier experts that recur across decode steps are staged into device slots at
// the tail of the expert arenas. Every expert gemv resolves off_tbl[ib*128+e] as
// ">= 0: arena_dev + o, < 0: arena_host + (-o-1)", so the cache only rewrites live
// table entries: no gemv signature change, no host sync, graph-capture safe.

// One block. For each routed expert of block ib that is host-tier in the pristine
// tables: a slot already holding it is touched (LRU); otherwise it claims the empty
// slot, else the oldest one, restoring the victim's host offsets in the live tables.
// slot[i] = slot to fill, -1 = nothing to copy. ctl = {enabled, N (<= allocated)}.
// Contribution policy: each expert keeps an EWMA of its router weight; only experts
// whose score reaches `threshold` are promoted into a slot. Strays stay in the host
// arena (the GEMV reads them via UVA) and never evict a hot slot. Eviction picks the
// lowest-score slot, not the oldest.
__device__ __forceinline__ bool picked(const long long* __restrict__ ids, int U, int ib, int key) {
    for (int q = 0; q < U; ++q) if (ids[q] >= 0 && (long long)ib * 128 + ids[q] == key) return true;
    return false;
}

__global__ void slot_lookup(const long long* __restrict__ ids,        // (U,)
                            const float* __restrict__ wts,           // (U,) router weights
                            const int* __restrict__ ctl,
                            const long long* __restrict__ tbl0_gu, const long long* __restrict__ tbl0_dn,
                            long long* __restrict__ tbl_gu, long long* __restrict__ tbl_dn,
                            int* __restrict__ owner, int* __restrict__ age, int* tick,
                            float* __restrict__ slot_score, float* __restrict__ exp_score,
                            long long base_gu, long long per_gu, long long base_dn, long long per_dn,
                            int* __restrict__ slot,                   // (U,) out
                            long long* __restrict__ stat,             // {lookups, hits, evictions, copied}
                            int U, int ib, float decay, float threshold, int use_score,
                            long long no_host) {                      // pristine value of an SSD expert with no host copy (-1), else 1
    const int lane = threadIdx.x, nt = blockDim.x, warp = lane >> 5;
    __shared__ int sh[32][3];
    __shared__ int shv[32];
    __shared__ float shf[32];
    const int N = ctl[1];
    const bool on = ctl[0] != 0 && N > 0;
    for (int i = 0; i < U; ++i) {
        int e = (int)ids[i];
        long long key = (long long)ib * 128 + e;
        if (e >= 0 && no_host == -1 && lane == 0 && tbl0_gu[key] < 0 && tbl_gu[key] < 0) {
            // capped host tier: a pick that is not in a slot reads its pristine (resident / ring) copy, never a stale ring pointer
            tbl_gu[key] = tbl0_gu[key]; tbl_dn[key] = tbl0_dn[key];
        }
        if (e < 0 || !on || tbl0_gu[key] >= 0) {        // uniform over the block (e < 0: masked pick)
            if (lane == 0) slot[i] = -1;
            continue;
        }
        int fnd = N, emp = N, vic = N, vage = 0x7fffffff;
        float vsc = 1e30f;
        // A resident expert is its own index: the live table points into the slot pool, so a hit
        // or a stray needs no scan of the N slots. Only a promotable miss scans (emp/vic).
        long long tv = tbl_gu[key];
        if (tv >= 0 && per_gu > 0) { long long q = (tv - base_gu) / per_gu; if (q >= 0 && q < N) fnd = (int)q; }
        const float sc_all = fminf(1.f, decay * exp_score[key] + wts[i]);
        const bool scan = fnd >= N && sc_all >= threshold;     // uniform over the block
        if (scan) {
        for (int s = lane; s < N; s += nt) {
            int w = owner[s], a = age[s];
            if (w == key) fnd = s;
            else if (w < 0) { if (s < emp) emp = s; }
            else if (slot_score[s] > 1.f) { /* claimed earlier this call: not staged yet */ }
            else if (no_host == -1 && picked(ids, U, ib, w)) { /* capped tier: a pick of this call keeps its slot (no host copy to fall back on) */ }
            else {
                float ss = slot_score[s];
                bool better = use_score ? (ss < vsc || (ss == vsc && a < vage))
                                        : (a < vage || (a == vage && s < vic));
                if (better) { vsc = ss; vage = a; vic = s; }
            }
        }
        #pragma unroll
        for (int o = 16; o; o >>= 1) {
            fnd = min(fnd, __shfl_down_sync(0xffffffffu, fnd, o));
            emp = min(emp, __shfl_down_sync(0xffffffffu, emp, o));
            int ov = __shfl_down_sync(0xffffffffu, vic, o), oa = __shfl_down_sync(0xffffffffu, vage, o);
            float os = __shfl_down_sync(0xffffffffu, vsc, o);
            bool better = use_score ? (os < vsc || (os == vsc && oa < vage))
                                    : (oa < vage || (oa == vage && ov < vic));
            if (better) { vsc = os; vage = oa; vic = ov; }
        }
        if ((lane & 31) == 0) {
            sh[warp][0] = fnd; sh[warp][1] = emp; sh[warp][2] = vic;
            shv[warp] = vage; shf[warp] = vsc;
        }
        __syncthreads();
        }
        if (lane == 0) {
            for (int w = 1; scan && w < nt / 32; ++w) {
                fnd = min(fnd, sh[w][0]); emp = min(emp, sh[w][1]);
                bool better = use_score ? (shf[w] < vsc || (shf[w] == vsc && shv[w] < vage))
                                        : (shv[w] < vage || (shv[w] == vage && sh[w][2] < vic));
                if (better) { vsc = shf[w]; vage = shv[w]; vic = sh[w][2]; }
            }
            float sc = fminf(1.f, decay * exp_score[key] + wts[i]);
            exp_score[key] = sc;
            int s = N, miss = 0, evict = 0;
            if (sc < threshold) {
                // stray (or decayed below threshold): demote if it held a slot (not when it has no host copy to fall back on)
                if (fnd < N && tbl0_gu[key] != no_host) {
                    tbl_gu[key] = tbl0_gu[key]; tbl_dn[key] = tbl0_dn[key];
                    owner[fnd] = -1; slot_score[fnd] = 0.f;
                }
                slot[i] = -1;
            } else if (fnd < N) {
                s = fnd;
                // a repeat of an expert claimed earlier in this call keeps the claim (> 1),
                // so no later miss of the call evicts it before slot_copy stages it
                if (slot_score[s] <= 1.f) slot_score[s] = fminf(1.f, decay * slot_score[s] + wts[i]);
                slot[i] = -1;
            } else {
                miss = 1;
                if (emp < N) s = emp;
                else if (vic < N) {
                    s = vic; evict = 1;
                    long long vk = owner[s];                // victim returns to the host arena
                    tbl_gu[vk] = tbl0_gu[vk]; tbl_dn[vk] = tbl0_dn[vk];
                } else {
                    // every slot was claimed earlier this call and is not staged yet;
                    // leave this pick on the host arena rather than racing slot_copy
                    exp_score[key] = 0.f;
                    slot[i] = -1;
                    stat[0] += 1;
                    continue;
                }
                owner[s] = key;
                slot_score[s] = 2.f;            // claimed this call; slot_copy sets the real score next launch
                tbl_gu[key] = base_gu + (long long)s * per_gu;
                tbl_dn[key] = base_dn + (long long)s * per_dn;
                slot[i] = s;
            }
            if (s < N) age[s] = ++tick[0];
            stat[0] += 1; stat[1] += (miss || sc < threshold) ? 0 : 1;
            stat[2] += evict;
            // Bytes are two different costs, and a threshold separates them: a staged miss is a
            // PCIe write followed by card reads (stat[3]), while a pick served from the host arena
            // is read over PCIe on every occurrence and never staged (stat[4]). Both are host-arena
            // reads; only stat[3] also copies.
            if (miss) stat[3] += per_gu + per_dn;
            else if (sc < threshold) stat[4] += per_gu + per_dn;
        }
        __syncthreads();
    }
}

// Stage this call's misses: one block row per routed expert, 16-byte vectors from
// the registered host arena into the slot (blocks of hits exit at once).
__global__ void slot_copy(const unsigned char* __restrict__ arena_host,
                          unsigned char* __restrict__ arena_gu, unsigned char* __restrict__ arena_dn,
                          const long long* __restrict__ tbl0_gu, const long long* __restrict__ tbl0_dn,
                          long long base_gu, long long per_gu, long long base_dn, long long per_dn,
                          const int* __restrict__ slot, const long long* __restrict__ ids,
                          const float* __restrict__ wts, float* __restrict__ slot_score,
                          int U, int ib, long long nb_gu, long long nb_dn) {   // nb_*: bytes of THIS layer's expert (<= per_*)
    int i = blockIdx.y;
    int s = slot[i];
    if (s < 0) return;
    if (blockIdx.x == 0 && threadIdx.x == 0) slot_score[s] = wts[i];
    long long key = (long long)ib * 128 + ids[i];
    long long stride = (long long)gridDim.x * blockDim.x;
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const uint4* src = (const uint4*)(arena_host + (-tbl0_gu[key] - 1));
    uint4* dst = (uint4*)(arena_gu + base_gu + (long long)s * per_gu);
    for (long long t = j; t < (nb_gu >> 4); t += stride) dst[t] = src[t];
    src = (const uint4*)(arena_host + (-tbl0_dn[key] - 1));
    dst = (uint4*)(arena_dn + base_dn + (long long)s * per_dn);
    for (long long t = j; t < (nb_dn >> 4); t += stride) dst[t] = src[t];
}

// Copy overlap (INK2_COPY_OVERLAP): picks staged by this call's slot_lookup (slot >= 0)
// are computed after slot_copy joins; every other pick runs while the copy is in flight.
__global__ void slot_split(const long long* __restrict__ ids, const int* __restrict__ slot,
                           long long* __restrict__ res, long long* __restrict__ miss, int U) {
    int i = threadIdx.x;
    if (i >= U) return;
    long long e = ids[i];
    bool staged = e >= 0 && slot[i] >= 0;
    res[i] = staged ? -1 : e;
    miss[i] = staged ? e : -1;
}

// CPU dispatch of host-tier picks (kindi/inkling2p/cpu.py). Runs after slot_lookup: a pick
// whose LIVE table entry is still host (< 0) is a stray or was left on the host arena;
// the first `cap` of them (pick order) go to the CPU, every other pick keeps its id.
// buf = mapped visit_buf: {int n, pad; long long key[16]; float w[16]; half x16[n_embd]}.
__global__ void cpu_assign(const long long* __restrict__ ids, const float* __restrict__ wts,
                           const __half* __restrict__ h16, const long long* __restrict__ tbl_gu,
                           long long* __restrict__ ids_gpu, unsigned char* buf,
                           int U, int ib, int n_embd, int cap) {
    __half* x16 = (__half*)(buf + 200);
    for (int c = threadIdx.x; c < n_embd; c += blockDim.x) x16[c] = h16[c];
    if (threadIdx.x == 0) {
        long long* key = (long long*)(buf + 8);
        float* w = (float*)(buf + 136);
        int n = 0;
        for (int i = 0; i < U; ++i) {
            long long k = (long long)ib * 128 + ids[i];
            if (n < cap && n < 16 && tbl_gu[k] < 0) {
                key[n] = k; w[n] = wts[i]; ++n;
                ids_gpu[i] = -1;
            } else {
                ids_gpu[i] = ids[i];
            }
        }
        *(int*)buf = n;
    }
    __threadfence_system();
}

// Grouped verify GEMV, w4 arena: the MoE of a multi-row verify step. Rows of a
// verify window frequently route to the same expert (measured: a 4-row window needs
// ~55% of 4*8 distinct experts), so reading each unique expert's weights once and
// applying them to every member row divides both the PCIe stream and the GEMV time
// by the sharing factor. uid[i] = group index of work slot i (equal expert ids
// share one group), groups U = uid[k-1]+1, members[g] = count. x rows stay distinct
// (each member row has its own hidden vector): a group's warps accumulate all
// members against the one weight row, then scatter per member.
__global__ void w4_gemv_tbl4_grouped(const unsigned char* __restrict__ arena_dev,
                                     const unsigned char* __restrict__ arena_host,
                                     const long long* __restrict__ off_tbl,
                                     const float* __restrict__ alpha_tbl,
                                     const float* __restrict__ UE,
                                     const long long* __restrict__ ids,     // (k,) expert id per work slot
                                     const int* __restrict__ uid,           // (k,) group index
                                     const int* __restrict__ members,       // (U,) count per group
                                     const __half* __restrict__ x,          // (k, cols)
                                     float* __restrict__ y,                 // (k, rows)
                                     int cols, int rows, int nblk_row, int k, int ib) {
    // x stays in global memory: the whole (k, cols) window cannot fit Pascal's
    // 48 KiB shared budget (32 rows x 2304 fp16 = 144 KB), and each member row's
    // 16-value tile is reused only within one warp's unit, so L1 serves it.
    const int tid = threadIdx.x, lane = tid & 31;
    const int gx = (cols >> 6) * 66;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    // Work the no-sharing worst case (k groups, host never knows U); a group id
    // >= k cannot occur (groups <= k), and g == members' slot of its FIRST member
    // is not guaranteed, so each (g, row) item validates g by members[g] > 0.
    // members is sized k and zero beyond the real groups.
    const int per = rows * k;
    for (int w = warp; w < per; w += nwarps) {
        int g = w / rows;
        int row = w - g * rows;
        if (g >= k || members[g] == 0) continue;
        int mi[8], m = 0;
        const int nm = members[g] < 8 ? members[g] : 8;
        for (int i = 0; i < k && m < nm; ++i) if ((int)uid[i] == g) mi[m++] = i;
        const int e = (int)ids[mi[0]];
        const long long o = off_tbl[(long long)ib * 128 + e];
        const unsigned int* base = (const unsigned int*)((o >= 0 ? arena_dev + o : arena_host + (-o - 1))
                                                          + (long long)row * nblk_row * 36);
        const float a = alpha_tbl[(long long)ib * 128 + e];
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int c0 = 0; c0 < nblk_row; c0 += 48) {
            const int nb = min(nblk_row - c0, 48), nu = nb * 2;
            unsigned int qw[3][4];
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int u = lane + 32 * r;
                if (u < nu) {
                    const int bl = c0 + (u >> 1), g2 = u & 1;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) qw[r][j] = base[(4 * g2 + 1 + j) * nblk_row + bl];
                }
            }
            unsigned int su0 = 0, su1 = 0;
            if (lane < nb) su0 = base[c0 + lane];
            if (lane + 32 < nb) su1 = base[c0 + lane + 32];
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int src = ((lane >> 1) + 16 * (r & 1)) & 31;
                const unsigned int su = __shfl_sync(0xffffffffu, r == 2 ? su1 : su0, src);
                const int u = lane + 32 * r;
                if (u >= nu) continue;
                const int bl = c0 + (u >> 1), g2 = u & 1;
                const float d0 = UE[su & 255] * a, d1 = UE[(su >> 8) & 255] * a;
                const float d2 = UE[(su >> 16) & 255] * a, d3 = UE[(su >> 24) & 255] * a;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int wq = 4 * g2 + j, s2 = wq >> 1, r0 = (wq & 1) * 4;
                    const unsigned int q = qw[r][j];
                    const unsigned int q0 = q & 255, q1 = (q >> 8) & 255, q2 = (q >> 16) & 255, q3 = q >> 24;
                    #pragma unroll
                    for (int mm = 0; mm < 8; ++mm) {
                        if (mm >= m) break;
                        const __half* xg = x + (long long)mi[mm] * cols + bl * 64 + s2 * 16 + r0;
                        const float2 xl01 = make_float2(__half2float(xg[0]), __half2float(xg[1]));
                        const float2 xl23 = make_float2(__half2float(xg[2]), __half2float(xg[3]));
                        const float2 xh01 = make_float2(__half2float(xg[8]), __half2float(xg[9]));
                        const float2 xh23 = make_float2(__half2float(xg[10]), __half2float(xg[11]));
                        acc[mm] += (sprod(q0 >> 4) * xh01.x + sprod(q1 >> 4) * xh01.y
                                  + sprod(q2 >> 4) * xh23.x + sprod(q3 >> 4) * xh23.y
                                  + sprod(q0 & 15) * xl01.x + sprod(q1 & 15) * xl01.y
                                  + sprod(q2 & 15) * xl23.x + sprod(q3 & 15) * xl23.y)
                                 * (s2 == 0 ? d0 : (s2 == 1 ? d1 : (s2 == 2 ? d2 : d3)));
                    }
                }
            }
        }
        #pragma unroll
        for (int mm = 0; mm < 8; ++mm) {
            if (mm >= m) break;
            float a2 = acc[mm];
            #pragma unroll
            for (int o2 = 16; o2; o2 >>= 1) a2 += __shfl_down_sync(0xffffffffu, a2, o2);
            if (lane == 0) y[(long long)mi[mm] * rows + row] = a2;
        }
    }
}

// Grouped verify GEMV, Q8 arena (blocks 20-23): the same weight sharing for the Q8
// experts; one weight row read once per group, accumulated against every member row.
__global__ void q8_gemv_grouped(const unsigned char* __restrict__ arena,
                                long long base, long long stride,
                                const long long* __restrict__ ids,
                                const int* __restrict__ uid,
                                const int* __restrict__ members,
                                const __half* __restrict__ x,
                                float* __restrict__ y,
                                int cols, int rows, int k) {
    extern __shared__ __half xs[];
    int n = k * cols;
    for (int c = threadIdx.x; c < n; c += blockDim.x) xs[c] = x[c];
    __syncthreads();
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    // Work the no-sharing worst case (k groups); members is zero beyond the real
    // groups, and those items exit at once.
    const int per = rows * k;
    int nblk_row = cols >> 5;
    for (int w = warp; w < per; w += nwarps) {
        int g = w / rows;
        int row = w - g * rows;
        if (g >= k || members[g] == 0) continue;
        int mi[8], m = 0;
        const int nm = members[g] < 8 ? members[g] : 8;
        for (int i = 0; i < k && m < nm; ++i) if ((int)uid[i] == g) mi[m++] = i;
        const int e = (int)ids[mi[0]];
        const unsigned char* rp = arena + base + (long long)e * stride
                                  + (long long)row * nblk_row * 34;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int bl = lane; bl < nblk_row; bl += 32) {
            const unsigned char* b = rp + bl * 34;
            float d = __half2float(*((const __half*)b));
            const signed char* q = (const signed char*)(b + 2);
            int c0 = bl * 32;
            #pragma unroll
            for (int c = 0; c < 32; c += 4) {
                #pragma unroll
                for (int mm = 0; mm < 8; ++mm) {
                    if (mm >= m) break;
                    const __half* xr = xs + (long long)mi[mm] * cols;
                    acc[mm] += (q[c] * __half2float(xr[c0 + c])
                              + q[c + 1] * __half2float(xr[c0 + c + 1])
                              + q[c + 2] * __half2float(xr[c0 + c + 2])
                              + q[c + 3] * __half2float(xr[c0 + c + 3])) * d;
                }
            }
        }
        #pragma unroll
        for (int mm = 0; mm < 8; ++mm) {
            if (mm >= m) break;
            float a2 = acc[mm];
            #pragma unroll
            for (int o2 = 16; o2; o2 >>= 1) a2 += __shfl_down_sync(0xffffffffu, a2, o2);
            if (lane == 0) y[(long long)mi[mm] * rows + row] = a2;
        }
    }
}
// Grouped verify GEMV, Q8 table arenas (blocks 20-23): the q8_gemv_tblx walk with
// the verify window's weight sharing — a (group, row) work item reads the unique
// expert's weights once and applies them to every member row's hidden vector.
// x is read from global memory (the window cannot fit Pascal's shared budget).
__global__ void q8_gemv_tblx_grouped(const unsigned char* __restrict__ arena_dev,
                                     const unsigned char* __restrict__ arena_host,
                                     const long long* __restrict__ off_tbl,
                                     const long long* __restrict__ ids,     // (k,)
                                     const int* __restrict__ uid,           // (k,)
                                     const int* __restrict__ members,       // (k,)
                                     const __half* __restrict__ x,          // (k, cols)
                                     float* __restrict__ y,                 // (k, rows)
                                     int cols, int rows, int k, int ib) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int nblk = cols >> 5;
    const int pad = (-nblk * 2) & 15;
    for (int w2 = warp; w2 < rows * k; w2 += nwarps) {
        const int g = w2 / rows, row = w2 - g * rows;
        if (g >= k || members[g] == 0) continue;
        // a group may have more than 8 member rows (prefill windows): batches of 8,
        // each row's sum is independent of its batch (bitwise)
        for (int seen = 0, i0 = 0; seen < members[g]; ) {
        int mi[8], m = 0;
        for (int i = i0; i < k && m < 8; ++i) if ((int)uid[i] == g) mi[m++] = i;
        if (m == 0) break;
        i0 = mi[m - 1] + 1; seen += m;
        const int e = (int)ids[mi[0]];
        const long long o = off_tbl[(long long)ib * 128 + e];
        const bool unaligned = (o < 0) || pad;
        const int row_bytes = nblk * 34 + (unaligned ? 0 : pad);
        const unsigned char* base = ((o >= 0) ? (arena_dev + o) : (arena_host + (-o - 1)))
                                     + (long long)row * row_bytes;
        const __half* sc = (const __half*)base;
        const unsigned char* qb = base + nblk * 2 + (unaligned ? 0 : pad);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int b4 = lane; b4 < nblk * 2; b4 += 32) {
            const float d = __half2float(sc[b4 >> 1]);
            uint4 v;
            if (unaligned) {
                const unsigned int* qw = (const unsigned int*)(qb + b4 * 16);
                v = make_uint4(qw[0], qw[1], qw[2], qw[3]);
            } else {
                v = *((const uint4*)(qb + b4 * 16));
            }
            #pragma unroll
            for (int mm = 0; mm < 8; ++mm) {
                if (mm >= m) break;
                const __half2* xr2 = (const __half2*)(x + (long long)mi[mm] * cols) + b4 * 8;
                acc[mm] += d * (q8d4(v.x, xr2) + q8d4(v.y, xr2 + 2) + q8d4(v.z, xr2 + 4) + q8d4(v.w, xr2 + 6));
            }
        }
        #pragma unroll
        for (int mm = 0; mm < 8; ++mm) {
            if (mm >= m) break;
            float a2 = acc[mm];
            #pragma unroll
            for (int o2 = 16; o2; o2 >>= 1) a2 += __shfl_down_sync(0xffffffffu, a2, o2);
            if (lane == 0) y[(long long)mi[mm] * rows + row] = a2;
        }
        }
    }
}
// ---- Prefill-stream grouped GEMM (INK2_PREFILL_GEMM) -------------------------------------
// A block owns (expert group, TR-row output tile). The tile's weights are fetched ONCE (device
// slot or zero-copy host arena; every load issued up front) into shared memory in their compact
// stored form, then applied to ALL member rows of the expert in sub-tiles of GT_MS members.
// Per 64-column chunk the block dequantises the TR x 64 weights to FP32 (sm_61 FP16 is 1/64
// rate, so all math is FP32), stages the sub-tile's x chunk, and every thread FMAs its
// 2 members x TR rows x 4 k in registers. Thread = (member pair mp, k slice ks); the 16 k slices
// are summed through shared memory.
#define GT_MS 32
#define GT_LD 68
// gemm_plan: ONE block of k (<=1024) threads groups picks by expert id, no sort/host sync:
// list[gstart[g] + rank] = pick index; gcnt[g] = members of group g (0 for unused groups).
__global__ void gemm_plan(const long long* __restrict__ ids, int* __restrict__ list,
                          int* __restrict__ gstart, int* __restrict__ gcnt, int k) {
    extern __shared__ int gp_s[];                     // rank | leader | count | start (k each)
    int* rk = gp_s; int* ld = gp_s + k; int* ct = gp_s + 2 * k; int* gs = gp_s + 3 * k;
    const int i = threadIdx.x;
    if (i < k) {
        gcnt[i] = 0; gstart[i] = 0;
        int r = 0, l = i; bool found = false;
        for (int j = 0; j < i; ++j) if (ids[j] == ids[i]) { if (!found) { l = j; found = true; } ++r; }
        rk[i] = r; ld[i] = l;
        int c = 0;
        if (r == 0) for (int j = 0; j < k; ++j) c += (ids[j] == ids[i]);
        ct[i] = c;
    }
    __syncthreads();
    if (i < k && rk[i] == 0) {
        int g = 0, st = 0;
        for (int j = 0; j < i; ++j) if (rk[j] == 0) { ++g; st += ct[j]; }
        gstart[g] = st; gcnt[g] = ct[i]; gs[i] = st;
    }
    __syncthreads();
    if (i < k) list[gs[ld[i]] + rk[i]] = i;
}

extern "C++" {
// Apply the expert tile (TR rows, dequantised chunk by chunk through dq(c, Wc)) to cnt members.
template <int TR, typename Dq>
__device__ __forceinline__ void gt_compute(Dq dq, float* Wc, float* Xs, const int* __restrict__ list,
                                           const __half* __restrict__ x, float* __restrict__ y,
                                           int st, int cnt, int cols, int rows, int row0, int xdiv) {
    const int tid = threadIdx.x, nb = cols >> 6;
    const int mp = tid & 15, ks = tid >> 4;
    const int sm = tid >> 3, sp = tid & 7;
    for (int mb = 0; mb < cnt; mb += GT_MS) {
        const int nm = min(GT_MS, cnt - mb);
        float acc[2][TR];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int r = 0; r < TR; ++r) acc[j][r] = 0.f;
        const __half* xrow = x + (long long)(list[st + mb + (sm < nm ? sm : 0)] / xdiv) * cols + sp * 8;
        uint4 xr = (sm < nm) ? *(const uint4*)xrow : make_uint4(0, 0, 0, 0);
        for (int c = 0; c < nb; ++c) {
            __syncthreads();                          // previous chunk's reads of Wc/Xs are done
            dq(c, Wc);
            {
                const __half2* h = (const __half2*)&xr;
                const float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
                const float2 f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
                float4* d = (float4*)(Xs + sm * GT_LD + sp * 8);
                d[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                d[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
            if (c + 1 < nb) xr = (sm < nm) ? *(const uint4*)(xrow + (c + 1) * 64) : make_uint4(0, 0, 0, 0);
            __syncthreads();
            const float4 x0 = *(const float4*)(Xs + mp * GT_LD + ks * 4);
            const float4 x1 = *(const float4*)(Xs + (mp + 16) * GT_LD + ks * 4);
            #pragma unroll
            for (int r = 0; r < TR; ++r) {
                const float4 w = *(const float4*)(Wc + r * 64 + ks * 4);
                acc[0][r] += w.x * x0.x + w.y * x0.y + w.z * x0.z + w.w * x0.w;
                acc[1][r] += w.x * x1.x + w.y * x1.y + w.z * x1.z + w.w * x1.w;
            }
        }
        for (int q = 0; q < TR / 4; ++q) {            // sum the 16 k slices, 4 rows at a time
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int r = 0; r < 4; ++r) Xs[(ks * 4 + r) * GT_MS + mp + 16 * j] = acc[j][4 * q + r];
            __syncthreads();
            if (tid < 4 * GT_MS) {
                const int m = tid >> 2, r = tid & 3;
                if (m < nm) {
                    float s = 0.f;
                    #pragma unroll
                    for (int kk = 0; kk < 16; ++kk) s += Xs[(kk * 4 + r) * GT_MS + m];
                    y[(long long)list[st + mb + m] * rows + row0 + 4 * q + r] = s;
                }
            }
        }
        __syncthreads();
    }
}
}  // extern "C++"

#define W4_TR 16
#define Q8_TR 8
__global__ void __launch_bounds__(256, 2) w4_gemm_grouped(const unsigned char* __restrict__ arena_dev,
        const unsigned char* __restrict__ arena_host, const long long* __restrict__ off_tbl,
        const float* __restrict__ alpha_tbl, const float* __restrict__ UE,
        const long long* __restrict__ ids, const int* __restrict__ list,
        const int* __restrict__ gstart, const int* __restrict__ gcnt,
        const __half* __restrict__ x, float* __restrict__ y, int cols, int rows, int ib, int xdiv) {
    extern __shared__ float gsm[];                    // Wc[TR*64] | Xs[GT_MS*GT_LD] | Raw[TR*9*nb words]
    const int tid = threadIdx.x, nb = cols >> 6;
    const int g = blockIdx.y, cnt = gcnt[g], row0 = blockIdx.x * W4_TR;
    if (cnt == 0 || row0 >= rows) return;
    const int st = gstart[g];
    const int e = (int)ids[list[st]];
    if (e < 0) {
        for (int u = tid; u < cnt * W4_TR; u += 256)
            y[(long long)list[st + u / W4_TR] * rows + row0 + u % W4_TR] = 0.f;
        return;
    }
    float* Wc = gsm; float* Xs = gsm + W4_TR * 64;
    unsigned* Raw = (unsigned*)(Xs + GT_MS * GT_LD);
    const long long o = off_tbl[(long long)ib * 128 + e];
    const unsigned int* base = (const unsigned int*)(o >= 0 ? arena_dev + o : arena_host + (-o - 1))
                               + (long long)row0 * nb * 9;
    const float a = alpha_tbl[(long long)ib * 128 + e];
    const int nw = W4_TR * 9 * nb;
    #pragma unroll 8
    for (int u = tid; u < nw; u += 256) Raw[u] = base[u];
    auto dq = [&](int c, float* Wd) {
        for (int t = tid; t < W4_TR * 16; t += 256) {
            const int r = t >> 4, slot = t & 15, s2 = slot >> 2, sub = slot & 3;
            const unsigned* rw = Raw + r * 9 * nb;
            const unsigned q = rw[(1 + 2 * s2 + (sub & 1)) * nb + c] >> ((sub >> 1) * 4);
            const float d = UE[(rw[c] >> (8 * s2)) & 255] * a;
            *(float4*)(Wd + r * 64 + slot * 4) = make_float4(sprod(q & 15) * d, sprod((q >> 8) & 15) * d,
                                                             sprod((q >> 16) & 15) * d, sprod((q >> 24) & 15) * d);
        }
    };
    gt_compute<W4_TR>(dq, Wc, Xs, list, x, y, st, cnt, cols, rows, row0, xdiv);
}

__global__ void __launch_bounds__(256, 2) q8_gemm_grouped(const unsigned char* __restrict__ arena_dev,
        const unsigned char* __restrict__ arena_host, const long long* __restrict__ off_tbl,
        const long long* __restrict__ ids, const int* __restrict__ list,
        const int* __restrict__ gstart, const int* __restrict__ gcnt,
        const __half* __restrict__ x, float* __restrict__ y, int cols, int rows, int ib, int xdiv) {
    extern __shared__ float gsm[];                    // Wc[TR*64] | Xs[GT_MS*GT_LD] | Raw[TR rows of row_bytes]
    const int tid = threadIdx.x;
    const int g = blockIdx.y, cnt = gcnt[g], row0 = blockIdx.x * Q8_TR;
    if (cnt == 0 || row0 >= rows) return;
    const int st = gstart[g];
    const int e = (int)ids[list[st]];
    if (e < 0) {
        for (int u = tid; u < cnt * Q8_TR; u += 256)
            y[(long long)list[st + u / Q8_TR] * rows + row0 + u % Q8_TR] = 0.f;
        return;
    }
    float* Wc = gsm; float* Xs = gsm + Q8_TR * 64;
    unsigned* Raw = (unsigned*)(Xs + GT_MS * GT_LD);
    const long long o = off_tbl[(long long)ib * 128 + e];
    const int nblk = cols >> 5, pad = (-nblk * 2) & 15;     // row layout exactly as q8_gemv_tblx
    const bool unaligned = (o < 0) || pad;
    const int row_bytes = nblk * 34 + (unaligned ? 0 : pad);
    const int rbw = row_bytes >> 2, qoff = (nblk * 2 + (unaligned ? 0 : pad)) >> 2;
    const unsigned int* base = (const unsigned int*)((o >= 0) ? (arena_dev + o) : (arena_host + (-o - 1)))
                               + (long long)row0 * rbw;
    const int nw = Q8_TR * rbw;
    #pragma unroll 8
    for (int u = tid; u < nw; u += 256) Raw[u] = base[u];
    auto dq = [&](int c, float* Wd) {
        for (int t = tid; t < Q8_TR * 16; t += 256) {
            const int r = t >> 4, slot = t & 15;
            const unsigned* rw = Raw + r * rbw;
            const unsigned q = rw[qoff + c * 16 + slot];
            const float d = __half2float(((const __half*)rw)[c * 2 + (slot >> 3)]);
            *(float4*)(Wd + r * 64 + slot * 4) = make_float4(d * (float)(signed char)(q & 255),
                d * (float)(signed char)((q >> 8) & 255), d * (float)(signed char)((q >> 16) & 255),
                d * (float)(signed char)(q >> 24));
        }
    };
    gt_compute<Q8_TR>(dq, Wc, Xs, list, x, y, st, cnt, cols, rows, row0, xdiv);
}
}  // extern C
"""


def q8_repack_rows(raw, in_n):
    """Q8_0 rows for q8_gemv_wv: the GGUF stores [fp16 scale][32 int8] per 32-value
    block; q8_gemv_wv wants each row as [all block scales][all int8] so the weights
    load as 16-byte vectors. A pure permutation of each row (same bytes, same size);
    in_n must be a multiple of 256 so the int8 part starts 16-byte aligned."""
    nblk = in_n // 32
    if nblk % 8:
        raise ValueError("q8_gemv_wv needs in_n %% 256 == 0, got %d" % in_n)
    w = np.frombuffer(raw, np.uint8).reshape(-1, nblk, 34)
    return np.ascontiguousarray(np.concatenate(
        [w[:, :, :2].reshape(-1, 2 * nblk), w[:, :, 2:].reshape(-1, 32 * nblk)], axis=1).reshape(-1))


NAT_TY = 100        # HostExperts.ty of a block whose experts stay in the file's own ggml type (inkling2_nat)


def arena_cache_path(cache_dir, budget_mb, flags, model_path):
    from .convcache import _file_sig
    return os.path.join(cache_dir, "arena-cache-%d%s-%s.npz" % (budget_mb, flags, _file_sig(model_path)))


def _arena_offsets(off):
    import json
    return json.dumps(sorted([ib, e, sorted(v.items())] for (ib, e), v in off.items()))


def arena_cache_load(path, off):
    """[g40, d40, g8, d8] of a cache file built for exactly this offset map, or None"""
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["off"]) == _arena_offsets(off):
                return [z[k] for k in ("g40", "d40", "g8", "d8")]
        print("arenas: placement cache stale; rebuilding (%s)" % path)
    except Exception as e:  # noqa: BLE001 - a broken cache file is rebuilt
        print("arenas: cache not readable (%s); rebuilding (%s)" % (e, path))
    return None


def arena_cache_save(path, off, static):
    tmp = "%s.tmp%d.npz" % (path, os.getpid())
    try:
        np.savez(tmp, off=np.array(_arena_offsets(off)), **dict(zip(("g40", "d40", "g8", "d8"), static)))
        os.replace(tmp, path)
    except OSError as e:
        print("arenas: cache not saved: %s" % e)
        if os.path.exists(tmp):
            os.unlink(tmp)


class HostExperts:
    """One stored block's expert stack in host memory.

    Fast path: fp16 cache files (``CACHE``, built by build_expert_cache.py; alphas folded in).
    The cache is used only if it carries ``DECODER``: the marker is written after the last block,
    so a partial build, or one from a decoder that computed other weights, is refused and the
    engine dequantizes on the fly. Slow path: NVFP4 blocks 0-19 (raw bytes + per-expert
    alphas), Q8_0 blocks 20-23.
    """

    CACHE = os.environ.get("INK2_EXPERT_CACHE", "")      # fp16 expert cache dir; empty: none
    DECODER = "nvfp4: E2M1 code x E4M3 scale x alpha (kindi.inkling2p.loader.dequant_nvfp4)"

    def __init__(self, loader, block, n_exp=128):
        gu = loader.where["blk.%d.ffn_gate_up_exps.weight" % block]
        self.ty = gu[2]
        self.n_exp = n_exp
        if "blk.%d.ffn_gate_up_exps.weight" % block in (getattr(loader, "native_experts", None) or ()):
            self.ty = NAT_TY                                 # native ggml experts: no host-side dequant path
            self.cached = False
            self.rows_gu = gu[1][1]
            return
        _ov = getattr(loader, "override", None) or {}
        req4 = ("blk.%d.ffn_gate_up_exps.weight" % block) in _ov
        if not req4 and self._cache_is_current(loader.g.path):
            self.cached = True
            self.c_gu = np.load("%s/blk%d.gu.npy" % (self.CACHE, block), mmap_mode="r")
            self.c_dn = np.load("%s/blk%d.dn.npy" % (self.CACHE, block), mmap_mode="r")
            return
        self.cached = False
        if self.ty == 40:
            self.raw_gu, _, _, n_gu = loader.raw("blk.%d.ffn_gate_up_exps.weight" % block)
            self.raw_dn, _, _, n_dn = loader.raw("blk.%d.ffn_down_exps.weight" % block)
            if req4:
                self.alpha = self.alpha_dn = np.ones(n_exp, np.float32)
            else:
                self.alpha = loader.dequant("blk.%d.ffn_gate_up_exps.scale" % block).flatten().copy()
                self.alpha_dn = loader.dequant("blk.%d.ffn_down_exps.scale" % block).flatten().copy()
            self.per_gu, self.per_dn = n_gu // n_exp, n_dn // n_exp
        else:                                              # Q8_0
            w_gu = loader.dequant("blk.%d.ffn_gate_up_exps.weight" % block)   # (2304,2304,128) logical
            w_dn = loader.dequant("blk.%d.ffn_down_exps.weight" % block)
            self.q8_gu = np.ascontiguousarray(w_gu)
            self.q8_dn = np.ascontiguousarray(w_dn)
            self.per_gu = self.q8_gu.shape[0] * self.q8_gu.shape[1]
            self.per_dn = self.q8_dn.shape[0] * self.q8_dn.shape[1]
        self.rows_gu = gu[1][1]

    @classmethod
    def marker(cls, model_path):
        from .convcache import _file_sig
        return "%s; model %s" % (cls.DECODER, _file_sig(model_path))

    @classmethod
    def _cache_is_current(cls, model_path):
        """The cache directory is complete and was built by the decoder of this engine from this model."""
        if not cls.CACHE:
            return False
        try:
            with open("%s/.decoder" % cls.CACHE) as f:
                built_by = f.read().strip()
        except OSError:
            built_by = None
        if built_by == cls.marker(model_path):
            return True
        if glob.glob("%s/blk*.npy" % cls.CACHE):
            print("expert cache %s is not from this decoder and model (%r); dequantizing on the fly. "
                  "Rebuild: python3 build_expert_cache.py" % (cls.CACHE, built_by))
        return False

    def dequant16(self, e, which):
        if self.cached:
            a = self.c_gu if which == "gu" else self.c_dn
            return np.asarray(a[e])                     # fp16 view copy
        return self.dequant(e, which).astype(np.float16)

    def dequant(self, e, which):
        if self.cached:
            a = self.c_gu if which == "gu" else self.c_dn
            return np.asarray(a[e], np.float32)       # (out, in) fp16 -> fp32
        if self.ty == 40:
            if which == "gu":
                r, per, alpha = self.raw_gu, self.per_gu, self.alpha[e]
            else:
                r, per, alpha = self.raw_dn, self.per_dn, self.alpha_dn[e]
            return dequant_nvfp4(r[e * (per // 64) * 36:(e + 1) * (per // 64) * 36], per, float(alpha))
        stack = self.q8_gu if which == "gu" else self.q8_dn
        return stack[e].flatten()                    # (out, in) row-major per expert


RESIDUAL_BLOCK = 6   # n_layers_per_attn_res_block: visits per residual block


def starts_residual_block(il):
    """An Inkling2Loop decoder layer with ``layer_idx % n_layers_per_attn_res_block == 0`` starts a
    residual block (``modeling_inkling2_loop.py``, every decoder layer): it stores its input as a
    block state and does not add that input back into the residual stream."""
    return il % RESIDUAL_BLOCK == 0


# The widest multi-row step the engine verifies: an anchor and VERIFY_ROWS - 1 draft tokens (the
# drafter's block is that wide, and a draft is at most block_size - 1 tokens).
# -- KV cache formats (INK2_KV): f16 | k8v4 -------------------------------------------------------
# k8v4: per (token, kv head) row of head_dim 128, K = Q8_0-style int8 in 32-blocks (136 B), V = Q4_0-style
# nibbles in 32-blocks (72 B); fp16 block scales are storage only (the CUDA kernels dequantise in FP32).
KV_FORMATS = ("f16", "k8v4")
KV_DEFAULT = "f16"
KV_HD, KQ_ROW, VQ_ROW = 128, 136, 72
KV_AOQ_THREADS = 256                 # attn_out_q block: 8 warps (AOQ_S in the kernel source)


def kv_quant_k(x):
    """(..., 128) float -> (..., 136) uint8: 128 int8 codes then 4 fp16 block scales (host twin of store_k_q)."""
    x = np.asarray(x, np.float32)
    sh = x.shape[:-1]
    b = x.reshape(-1, 4, 32)
    d = (np.abs(b).max(-1) / np.float32(127)).astype(np.float16)
    df = d.astype(np.float32)
    idv = np.where(df > 0, np.float32(1) / np.where(df > 0, df, np.float32(1)), np.float32(0)).astype(np.float32)
    q = np.clip(np.rint(b * idv[..., None]), -127, 127).astype(np.int8)
    out = np.empty((b.shape[0], KQ_ROW), np.uint8)
    out[:, :128] = q.reshape(-1, 128).view(np.uint8)
    out[:, 128:] = np.ascontiguousarray(d).view(np.uint8).reshape(-1, 8)
    return out.reshape(sh + (KQ_ROW,))


def kv_quant_v(x):
    """(..., 128) float -> (..., 72) uint8: 64 nibble bytes then 4 fp16 block scales (twin of store_v_q)."""
    x = np.asarray(x, np.float32)
    sh = x.shape[:-1]
    b = x.reshape(-1, 4, 32)
    hi, lo = b.max(-1), b.min(-1)
    m = np.where(hi >= -lo, hi, lo)                      # signed value of largest magnitude (ties: the larger)
    d = (m / np.float32(-8)).astype(np.float16)
    df = d.astype(np.float32)
    idv = np.where(df != 0, np.float32(1) / np.where(df != 0, df, np.float32(1)), np.float32(0)).astype(np.float32)
    q = np.clip(np.floor(b * idv[..., None] + np.float32(8.5)), 0, 15).astype(np.uint8).reshape(-1, 128)
    out = np.empty((b.shape[0], VQ_ROW), np.uint8)
    out[:, :64] = q[:, 0::2] | (q[:, 1::2] << 4)
    out[:, 64:] = np.ascontiguousarray(d).view(np.uint8).reshape(-1, 8)
    return out.reshape(sh + (VQ_ROW,))


def kv_dequant_k(raw, xp=np):
    """(..., 136) uint8 -> (..., 128) float32, exactly the kernels' float(q) * float(d)."""
    sh = raw.shape[:-1]
    r = raw.reshape(-1, KQ_ROW)
    q = xp.ascontiguousarray(r[:, :128]).view(xp.int8).reshape(-1, 4, 32).astype(xp.float32)
    d = xp.ascontiguousarray(r[:, 128:]).view(xp.float16).astype(xp.float32)
    return (q * d[..., None]).reshape(sh + (128,))


def kv_dequant_v(raw, xp=np):
    sh = raw.shape[:-1]
    r = raw.reshape(-1, VQ_ROW)
    nib = xp.ascontiguousarray(r[:, :64])
    q = xp.stack([nib & 15, nib >> 4], -1).reshape(-1, 4, 32).astype(xp.float32) - 8
    d = xp.ascontiguousarray(r[:, 64:]).view(xp.float16).astype(xp.float32)
    return (q * d[..., None]).reshape(sh + (128,))


# INK2_ROUTE_MODE: decode-only routing trim (route_config kwargs); prefill always routes exactly.
ROUTE_MODES = {"off": {}, "p95": {"p": 0.95}, "loops886": {"loops": [8, 8, 6]}}
ROUTE_MODE_DEFAULT = "off"
VERIFY_ROWS = 8


def decode_flag_on(name, environ=None):
    """a bitwise-equal decode fusion switch (INK2_DECODE_RESV2, INK2_DECODE_EPI): ON unless set to 0"""
    return (os.environ if environ is None else environ).get(name, "1") != "0"


def decode_small_default(environ=None):
    """INK2_DECODE_SMALL: ON unless set to 0 (the per-query / per-stream launches stay selectable as the off switch)."""
    return (os.environ if environ is None else environ).get("INK2_DECODE_SMALL", "1") != "0"


# Rows of one prefill_rows() window (prompt prefill, no rollback state). Sizes the slot
# `slot` arrays (8 picks per row); INK2_PREFILL_ROWS also selects the driver's window.
# INK2_PREFILL_STREAM=1: prefill windows never claim/evict decode's slots; resident experts
# are read from their device copy, the rest zero-copy from the pinned arena (read-only).
PREFILL_STREAM = os.environ.get("INK2_PREFILL_STREAM", "1") != "0"
PREFILL_STREAM_M = int(os.environ.get("INK2_PREFILL_STREAM_M", "8"))
# INK2_PREFILL_GEMM (default 1; 0 = per-8-member GEMV passes): stream windows run the tiled grouped GEMM (weights cross PCIe/VRAM once per
# window, applied to every member row). Reorders fp32 sums (~2e-7 rel); gate is tolerance + top tokens (user, 2026-11-28).
PREFILL_GEMM = os.environ.get("INK2_PREFILL_GEMM", "1") != "0"
# INK2_PREFILL_ATTN (default 1; 0 = per-row attn_scores/softmax/attn_out): one batched causal flash-style kernel per
# layer visit for prefill windows. FP32 math, tile/online-softmax order differs from the per-row kernels (tolerance gate).
PREFILL_ATTN = os.environ.get("INK2_PREFILL_ATTN", "1") != "0"
# INK2_PREFILL_BATCH (default 1; 0 = per-row small kernels): prefill windows run the per-row small ops (block
# attention residual, rms, gates, short convs, clips) as one launch per op per window. Bitwise the per-row path.
PREFILL_BATCH = os.environ.get("INK2_PREFILL_BATCH", "1") != "0"
# INK2_PREFILL_TILED (default 1; 0 = the lane-split natg kernels): native expert GEMVs of prefill windows with >= INK2_TILED_MIN picks run the
# tiled natt_* kernels (a thread owns a weight row, a decoded unit is applied to up to 32 picks of the expert; rows equal natg up to fp32 summation order)
PREFILL_TILED = os.environ.get("INK2_PREFILL_TILED", "1") != "0"
PREFILL_TILED_MIN = int(os.environ.get("INK2_TILED_MIN", "128"))
# INK2_PREFILL_DENSE_GEMM (default 1 = on, =0 off switch): prefill windows with >= INK2_DENSE_GEMM_MIN (2) rows run the Q8_0 and fp16 dense attention
# projections (_gemv_b weights that are not native ggml / NVFP4) as a transient fp32 dequant + one cuBLAS sgemm instead of the
# 8-row-chunk fp16 kernels (measured at 512 rows: q8 160 ms + fp16 134 ms per window). fp32 summation order differs: needs the quality gate.
PREFILL_DENSE_GEMM = os.environ.get("INK2_PREFILL_DENSE_GEMM", "1") != "0"
PREFILL_DENSE_GEMM_MIN = int(os.environ.get("INK2_DENSE_GEMM_MIN", "2"))
PREFILL_DENSE_GEMM_CHUNK = int(os.environ.get("INK2_DENSE_GEMM_CHUNK", "128"))
# INK2_PREFILL_ATTN_SPLIT (default 0 = off): k8v4 prefill window attention splits each row group's key range over grid z blocks (fp32
# (m, l, acc) partials + a combine kernel; same per-key math, other online-softmax order): more blocks in flight at depth.
# INK2_PREFILL_ATTN_DP4A (default 1 = on, =0 off switch; gate passed, 67k window -22%): additionally int8 dp4a QK (Q quantised per row/head/32-d group), 96 pairs per block (implies split).
# INK2_PREFILL_ATTN_TILES (256): key tiles (32 keys) per split; INK2_PREFILL_ATTN_SPLITS=n forces the split count (tests, tuning).
PREFILL_ATTN_SPLIT = os.environ.get("INK2_PREFILL_ATTN_SPLIT", "0") == "1"
PREFILL_ATTN_DP4A = os.environ.get("INK2_PREFILL_ATTN_DP4A", "1") != "0"
PREFILL_ATTN_SPLITS = int(os.environ.get("INK2_PREFILL_ATTN_SPLITS", "0"))
PREFILL_ATTN_TILES = int(os.environ.get("INK2_PREFILL_ATTN_TILES", "256"))
_PFA_FN = {}


def prefill_attn_splits(B, p0, lim, nkv, rows_per_block, S=0):
    """(splits, key tiles per split) of a prefill window attention launch. Default: a split is a fixed INK2_PREFILL_ATTN_TILES (256)
    key tiles = 8192 keys counted from the row group's first key, so a row's summation order does not depend on the window size
    (full-attention layers start at key 0 for every row group; sliding layers have <= 33 tiles and never split).
    S > 0 (INK2_PREFILL_ATTN_SPLITS, tests) forces the count and derives the tiles per split from the window."""
    keys = min(lim + rows_per_block, p0 + B)
    nt = (keys + 31) // 32 + 1
    S = S or PREFILL_ATTN_SPLITS
    if S > 0:
        S = min(S, nt)
        return S, (nt + S - 1) // S
    tps = PREFILL_ATTN_TILES
    return max(1, (nt + tps - 1) // tps), tps


def prefill_attn_split(xp, dp, q16, Kc, Vc, Kw, Vw, prof, sink, out, nh, nkv, T, rep, B, p0, extent, lim, S=0):
    """k8v4 prefill window attention with the key range split over grid z (dp: int8 dp4a QK kernel, 96 pairs per block;
    else the fp32 kernel with 48). out (B, nh, 128) fp32 is written whole. Public so tests and tools drive it directly."""
    key = (id(xp), "fns")
    if key not in _PFA_FN:
        mod = xp.RawModule(code=_NVFP4_SRC)
        _PFA_FN[key] = (mod.get_function("attn_prefill_kv_q"), mod.get_function("attn_prefill_kv_q_split"),
                        mod.get_function("attn_prefill_dp"), mod.get_function("attn_prefill_combine"))
    f_old, f_split, f_dp, f_comb = _PFA_FN[key]
    R = (96 if dp else 48) // rep
    rg = (B + R - 1) // R
    S, tps = prefill_attn_splits(B, p0, lim, nkv, R, S)
    args = (q16, Kc, Vc, Kw, Vw, prof, sink, out, np.int32(nh), np.int32(nkv), np.int32(T), np.int32(rep), np.int32(B),
            np.int32(p0), np.int32(extent), np.int32(lim))
    if S == 1 and not dp:
        f_old((nkv, rg), (256,), args)
        return 1
    if S == 1:
        z = xp.empty((1,), xp.float32)
        f_dp((nkv, rg, 1), (256,), args + (z, z, z, np.int32(tps)))
        return 1
    pm = xp.empty((B * nh * S,), xp.float32)
    pl = xp.empty((B * nh * S,), xp.float32)
    pacc = xp.empty((B * nh * S * 128,), xp.float32)
    (f_dp if dp else f_split)((nkv, rg, S), (256,), args + (pm, pl, pacc, np.int32(tps)))
    f_comb((B * nh,), (128,), (pm, pl, pacc, out, np.int32(S)))
    return S


_Q8_DEQ_SRC = r"""
extern "C" __global__ void q8_dequant_f32(const unsigned char* __restrict__ w, float* __restrict__ out, int out_n, int in_n) {
    const int nblk = in_n >> 5;
    const long long total = (long long)out_n * in_n;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int r = (int)(i / in_n), c = (int)(i - (long long)r * in_n);
        const unsigned char* row = w + (long long)r * (nblk * 34);
        const float d = __half2float(((const __half*)row)[c >> 5]);
        out[i] = d * (float)((const signed char*)(row + nblk * 2))[c];
    }
}
"""
# int8-activation dp4a GEMVs (decode expert + dense Q8 + head). A numerics change (activations are
# quantised to int8 per 32 values): default on (INK2_DP4A=0 = fp32); bitwise fp32 oracles pin it off.
DP4A = os.environ.get("INK2_DP4A", "1") == "1"
DP4A_X2 = os.environ.get("INK2_DP4A_X2", "1") != "0"      # with INK2_DP4A=1: two int8 terms (quality gate); 0 = single term, ~3% faster
PREFILL_ROWS = max(1, int(os.environ.get("INK2_PREFILL_ROWS", "512")))

# The visits whose input the DSpark drafter conditions on: the first three of the drafter's
# target visits (its GGUF's ``target_layers``); the fourth is the target's head input.
DSPARK_TAP_VISITS = {visit: tap for tap, visit in enumerate(TARGET_VISITS[:-1])}


class LoopState:
    """Where the official loop's passes begin and end (``Inkling2LoopTextModel.forward``).

    The prelude is the visits before the core; the core is run ``n_loops`` times. At the core's
    first visit the prelude's final stream and block states are saved. A later pass restarts
    from them, and each of its layers reads its messages from the block states the pass before
    beyond their first (from ``beyond``), plus that pass's final stream.
    """

    def __init__(self, loop):
        core_n = loop.core_end - loop.core_start
        self.first = loop.core_start                            # the first pass's first visit
        self.later = range(self.first + core_n, loop.core_start + loop.n_loops * core_n)
        self.restarts = {self.first + k * core_n for k in range(1, loop.n_loops)}
        self.beyond = sum(1 for il in range(loop.core_start) if starts_residual_block(il)) + 1
        self.prelude = self.stack = None                     # of the forward pass being run

    def begin(self, il, hidden, blocks, copy=list):
        """Start of visit ``il``: ``(hidden, blocks)`` under the official rule. A later pass
        restarts from the prelude's end, saved when the prelude ended; ``self.stack`` is then the
        pass before's block states and its final stream, the messages' source (its block states
        from ``beyond`` on). ``copy`` clones the block states for the pass that starts here."""
        if il == self.first:
            self.prelude = (hidden, copy(blocks))
        if il in self.restarts:
            self.stack = (blocks, hidden)
            hidden, blocks = self.prelude[0], copy(self.prelude[1])
        return hidden, blocks


class VerifyTransaction:
    """One exact speculative verify pass over ``[anchor] + draft``.

    ``logits[i]`` is the target logits after input row ``i``. ``commit(n)`` keeps
    the first ``n`` input rows and selects logits row ``n - 1``; ``n == 0``
    restores the pre-transaction logits. The replacement/bonus logits are never
    fed by the commit itself.
    """

    def __init__(self, engine, p0, anchor, draft, logits, initial_logits,
                 initial_conv, kv_undo):
        self.engine = engine
        self.p0 = int(p0)
        self.anchor = int(anchor)
        self.draft = tuple(draft)
        self.tokens = (self.anchor,) + self.draft
        self.width = len(self.draft)
        self.rows = len(self.tokens)
        self.logits = logits
        self.finished = False
        self._initial_logits = initial_logits
        self._initial_taps = getattr(engine, "dspark_taps", None)
        if self._initial_taps is not None:
            self._initial_taps = self._initial_taps.copy()
        self._tap_checkpoints = [self._initial_taps]
        self._conv_checkpoints = [initial_conv]
        self._kv_undo = kv_undo

    def commit(self, n):
        """Commit the first ``n`` input rows (``accepted + 1`` in greedy verify)."""
        return self.engine.commit_verify(self, n)

    def abort(self):
        """Roll back every input row and all recurrent state."""
        return self.engine._abort_verify(self)


class Engine:
    kvq = False                  # quantised (k8v4) KV; _init_kv sets it from INK2_KV
    kv_format = "f16"
    _kapf_kv = None
    _kqs = ""                    # kernel-name suffix of the quantised readers (attn_scores_q, ...)
    """Whole-model decode state. xp = numpy (CPU) or cupy (GPU)."""

    @staticmethod
    def _pinned_array(xp, shape, dtype, keep):
        """CuPy view over pinned host memory (UVA): kernels can read/write it directly,
        but CuPy memset/memcpy helpers do not accept this pointer, so reset/store use
        RawKernels. `keep` owns the PinnedMemoryPointer for the array's lifetime."""
        n = int(np.prod(shape))
        mem = xp.cuda.alloc_pinned_memory(n * xp.dtype(dtype).itemsize)
        base = xp.cuda.BaseMemory()
        base.ptr, base.size = int(mem.ptr), mem.size()
        keep.append((mem, base))
        return xp.ndarray(shape, dtype=dtype,
                          memptr=xp.cuda.MemoryPointer(base, 0))

    @staticmethod
    def _host_available_bytes():
        """Effective Linux host headroom: MemAvailable, capped by the current cgroup."""
        avail = None
        try:
            with open("/proc/meminfo", "r", encoding="ascii") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        avail = int(line.split()[1]) * 1024
                        break
        except OSError:
            pass
        try:
            with open("/proc/self/cgroup", "r", encoding="ascii") as f:
                cg = f.read().strip().split(":", 2)[-1]
            parts = cg.strip("/").split("/")
            for i in range(len(parts), -1, -1):
                root = "/sys/fs/cgroup" + ("/" + "/".join(parts[:i]) if i else "")
                try:
                    with open(root + "/memory.max", "r", encoding="ascii") as f:
                        limit = f.read().strip()
                    with open(root + "/memory.current", "r", encoding="ascii") as f:
                        current = int(f.read())
                    if limit != "max":
                        room = max(0, int(limit) - current)
                        avail = room if avail is None else min(avail, room)
                        break
                except (OSError, ValueError):
                    continue
        except (OSError, IndexError):
            pass
        return avail

    def _init_kv(self, max_ctx, slots=1):
        """Allocate K/V in VRAM or pinned DRAM according to INK2_KV_TIER.

        Sliding-window layers keep only `swa + VERIFY_ROWS - 1` slots (a ring: the window and
        a multi-row verify step's wraparound); global layers keep max_ctx. `slots` independent
        conversations share the model weights but not cross-token state.
        """
        xp = self.xp
        self.batch_slots = max(1, int(slots))
        self.kv_caps = [min(max_ctx, self.s.swa + VERIFY_ROWS - 1) if self.s.swa_pattern[il] else max_ctx
                        for il in range(self.s.n_logical)]
        import os as _os
        # default f16: k8v4 missed the quality gate (ppl +1.5% / top-1 94.4% vs <=1% / >=97%)
        fmt = _os.environ.get("INK2_KV", KV_DEFAULT).lower()
        if fmt not in KV_FORMATS:
            raise ValueError("INK2_KV must be f16 or k8v4")
        if fmt == "k8v4" and self.hd != KV_HD:
            fmt = "f16"                     # the quantised row layout is for head_dim 128
        self.kv_format, self.kvq = fmt, fmt == "k8v4"
        self._kqs = "_q" if self.kvq else ""
        # one (token, kv head) row: f16 = hd halves; k8v4 = 136 B of K and 72 B of V
        self.kv_kshape = KQ_ROW if self.kvq else self.hd
        self.kv_vshape = VQ_ROW if self.kvq else self.hd
        kdt, vdt = (np.uint8, np.uint8) if self.kvq else (np.float16, np.float16)
        row_bytes = (KQ_ROW + VQ_ROW) if self.kvq else 4 * self.hd
        self.kv_bytes = self.batch_slots * sum(cap * self.nkv * row_bytes for cap in self.kv_caps)
        if xp is np:
            self.kv_tier = "vram"
            self.bk = [np.zeros((self.batch_slots, cap, self.nkv, self.kv_kshape), kdt) for cap in self.kv_caps]
            self.bv = [np.zeros((self.batch_slots, cap, self.nkv, self.kv_vshape), vdt) for cap in self.kv_caps]
            self.k = [a[0] for a in self.bk]
            self.v = [a[0] for a in self.bv]
            return
        tier = _os.environ.get("INK2_KV_TIER", "auto").lower()
        free, total = xp.cuda.runtime.memGetInfo()
        # Keep at least 3.8 GiB for expert arenas + graph/table slack. Below that,
        # host KV is cheaper than losing hundreds of expert slots.
        if tier == "auto":
            tier = "dram" if self.kv_bytes > max(0, free - (3800 << 20)) else "vram"
        if tier not in ("vram", "dram"):
            raise ValueError("INK2_KV_TIER must be auto, vram, or dram")
        self.kv_tier = tier
        self._pinned_kv = []
        if tier == "dram":
            avail = self._host_available_bytes()
            # The private expert arena is rewritten after KV allocation; keep room for
            # its copy-on-write pages plus normal process/allocator headroom.
            model_bytes = max(0, len(self.L.mm) - self.g.data_start)
            reserve = max(4 << 30, model_bytes + (1 << 30))
            if avail is not None and self.kv_bytes + reserve > avail:
                raise MemoryError(
                    "pinned DRAM KV needs %.1f MiB plus %.1f MiB host reserve; "
                    "only %.1f MiB available. Lower --ctx/INK2_MAX_CTX or use a smaller KV format."
                    % (self.kv_bytes >> 20, reserve >> 20, avail >> 20))
            self.bk = [self._pinned_array(xp, (self.batch_slots, cap, self.nkv, self.kv_kshape), kdt,
                                          self._pinned_kv) for cap in self.kv_caps]
            self.bv = [self._pinned_array(xp, (self.batch_slots, cap, self.nkv, self.kv_vshape), vdt,
                                          self._pinned_kv) for cap in self.kv_caps]
            self.k = [a[0] for a in self.bk]
            self.v = [a[0] for a in self.bv]
        else:
            self.bk = [xp.zeros((self.batch_slots, cap, self.nkv, self.kv_kshape), kdt) for cap in self.kv_caps]
            self.bv = [xp.zeros((self.batch_slots, cap, self.nkv, self.kv_vshape), vdt) for cap in self.kv_caps]
            self.k = [a[0] for a in self.bk]
            self.v = [a[0] for a in self.bv]
        print("KV cache: %s %s, %.1f MiB (free %.1f / %.1f MiB)" %
              (self.kv_format, tier, self.kv_bytes >> 20, free >> 20, total >> 20))

    def _kq(self, name):
        """Quantised-KV kernel by name (one module, compiled once)."""
        fns = self.__dict__.setdefault("_kq_fns", {})
        if name not in fns:
            mod = self.__dict__.get("_kq_mod")
            if mod is None:
                mod = self._kq_mod = self.xp.RawModule(code=_NVFP4_SRC)
            fns[name] = mod.get_function(name)
        return fns[name]

    def _store_q(self, il, kbuf, vbuf, kc, vc):
        """ring store of one decode row (device pos) into quantised K/V, capture-safe"""
        xp = self.xp
        T, nkv = self.kv_caps[il], self.nkv
        kf = xp.ascontiguousarray(kc, xp.float32).reshape(-1)
        vf = xp.ascontiguousarray(vc, xp.float32).reshape(-1)
        blocks = (nkv * 32 + 255) // 256
        self._kq("store_k_q")((blocks,), (256,), (kbuf, kf, self.pos_dev, xp.int32(nkv), xp.int32(T)))
        self._kq("store_v_q")((blocks,), (256,), (vbuf, vf, self.pos_dev, xp.int32(nkv), xp.int32(T)))

    def _kv_f32(self, il, slots):
        """(K, V) rows (n, nkv, hd) of ring slots, dequantised to float32 when the cache is k8v4."""
        K, V = self.k[il][slots], self.v[il][slots]
        if self.kvq:
            return kv_dequant_k(K, self.xp), kv_dequant_v(V, self.xp)
        return K, V

    def _zero_kv(self, slot=0):
        """RawKernel zeroing works for device, pinned-UVA, and per-slot KV arrays."""
        xp = self.xp
        if self._kzero is None:
            self._kzero = xp.RawModule(code=_NVFP4_SRC).get_function("zero_kv")
        for il in range(len(self.kv_caps)):
            k = self.bk[il][slot] if hasattr(self, "bk") else self.k[il]
            v = self.bv[il][slot] if hasattr(self, "bv") else self.v[il]
            if self.kvq:
                # all-zero bytes dequantise to exactly 0 (scale 0); pinned-UVA safe like zero_kv
                for a in (k, v):
                    nb = int(a.size)
                    self._kq("zero_bytes")((int((nb + 255) // 256),), (256,), (a, np.int64(nb)))
                continue
            n = self.kv_caps[il] * self.nkv * self.hd
            self._kzero((int((n + 255) // 256),), (256,),
                        (k, v, xp.int32(n)))

    def _store_eager_kv(self, il, kc, vc):
        """capture-safe stores also work for pinned-UVA KV arrays."""
        xp = self.xp
        if xp is np:
            slot = self.pos % self.kv_caps[il]
            if self.kvq:
                self.k[il][slot] = kv_quant_k(np.asarray(kc, np.float32).reshape(self.nkv, self.hd))
                self.v[il][slot] = kv_quant_v(np.asarray(vc, np.float32).reshape(self.nkv, self.hd))
            else:
                self.k[il][slot] = kc
                self.v[il][slot] = vc
            return
        if not hasattr(self, "pos_dev"):
            self.pos_dev = xp.zeros(1, xp.int32)
        self.pos_dev[0] = self.pos
        if self.kvq:
            self._store_q(il, self.k[il], self.v[il], kc, vc)
            return
        if self._kstore is None:
            self._kstore = xp.RawModule(code=_NVFP4_SRC).get_function("store_rows_dev")
        self._store(il, self.k[il], kc, None)
        if self._kstoreT is None:
            self._kstoreT = self.xp.RawModule(code=_NVFP4_SRC).get_function("store_rows_t")
        self._kstoreT((int((self.nkv * self.hd + 255) // 256),), (256,),
                      (self.v[il], vc.reshape(-1), self.pos_dev,
                       self.xp.int32(self.nkv), self.xp.int32(self.hd),
                       self.xp.int32(self.kv_caps[il])))

    def __init__(self, path, xp=np, max_ctx=4096, slots=1, reserve_bytes=0):
        # reserve_bytes: memory kept free of the expert arenas and decode slots for something
        # built after the engine (the DSpark drafter)
        self.cp = xp
        g = GGUF(path)
        self.g, self.s, self.xp = g, Spec(g), xp
        self.loop_state = LoopState(self.s.loop)
        from .loader import Loader
        self.L = Loader(g)
        if xp is not np:
            self.L.xp = xp                  # GSQ-RCO types are transcoded on the GPU (Loader.raw)
        else:
            self.L.disable_native_dense()
        s = self.s
        import os
        self.req4_blocks = []
        if xp is not np and os.environ.get("INK2_REQ4_EXPERTS", "1") == "1":
            from . import req4 as _r4
            self.req4_blocks = [ib for ib in range(s.loop.n_stored)
                                if self.L.where["blk.%d.ffn_gate_up_exps.weight" % ib][2] == 8]
            from .moe import arena_cache_dir
            self.L.install_override(_r4.build_or_load(self.L, self.req4_blocks, xp, arena_cache_dir()))
        self.max_ctx = max_ctx
        on_gpu = xp is not np

        def dev(name, fp16=False):
            """dequantize a dense tensor on the device (fp16 for the big head matrices)"""
            w = self.L.dequant(name)
            if fp16:
                w = w.astype(np.float16)
            return xp.asarray(w)                      # already (out, in): x @ W.T

        self._w4d = {}                  # id(array) -> (rows, cols): dense weights requantized to NVFP4 planes
        self._nd = {}                   # id(array) -> (ggml type, rows, cols): dense weights kept in their ggml bytes

        def dev_nat(name):
            raw, ne, ty, _n = self.L.raw(name)
            a = xp.asarray(np.frombuffer(raw, np.uint8))
            self._nd[id(a)] = (ty, int(ne[1]), int(ne[0]))
            return a
        req4_dense = on_gpu and os.environ.get("INK2_REQ4_DENSE", "0") == "1"
        req4_head = on_gpu and os.environ.get("INK2_REQ4_HEAD", "1" if req4_dense else "0") == "1"

        def req4_w(raw, in_n):
            """Q8_0 rows -> NVFP4 plane-layout rows on the device (inkling2_req4 quantizer)"""
            from . import req4 as _r4
            blocks = _r4.quantize_q8_gpu(raw, xp)                         # (n/64, 36)
            rows = blocks.shape[0] * 64 // in_n
            a = xp.asarray(np.frombuffer(self._repack_row(blocks.tobytes(), in_n // 64, rows), np.uint8))
            self._w4d[id(a)] = (rows, in_n)
            return a

        def dev_q8(name):
            """Q8_0 tensor kept quantized (GPU): rows in q8_gemv_wv order. The fp16
            dequant costs twice the bytes and rounds int8 x scale; this is the
            file's own arithmetic. NumPy stays on the dequantized path."""
            raw, ne, _ty, _n = self.L.raw(name)
            if req4_dense and int(ne[0]) % 64 == 0 and int(ne[0]) // 64 <= 48:
                return req4_w(raw, int(ne[0]))
            return xp.asarray(q8_repack_rows(raw, int(ne[0])))

        # embedding as raw Q8_0 blocks on device; the one row needed per token is
        # decoded on the fly (72 blocks: fp16 scale + 32 int8)
        _eb = np.frombuffer(self.L.raw("token_embd.weight")[0], np.uint8).reshape(-1, 34)
        self._emb_host = None
        if on_gpu and __import__("os").environ.get("INK2_EMB_HOST", "1") != "0":
            # one 2.4 KB row is read per token: keep the 0.49 GB table in pinned host memory
            # (kernels read it through UVA) and give the VRAM to the expert slots. Same bytes,
            # same kernels: bitwise-unchanged numerics.
            _pm = xp.cuda.alloc_pinned_memory(_eb.nbytes)
            self._emb_host = np.frombuffer(_pm, np.uint8, _eb.nbytes).reshape(_eb.shape)
            self._emb_host[...] = _eb
            self._emb_pin = _pm
            self.emb_q8 = xp.ndarray(_eb.shape, xp.uint8, memptr=xp.cuda.MemoryPointer(
                xp.cuda.UnownedMemory(_pm.ptr, _eb.nbytes, _pm), 0))
        else:
            self.emb_q8 = xp.asarray(_eb)                               # (vocab*2304/32, 34)
        self.emb_norm = dev("token_embd_norm.weight")
        self.out_norm = dev("output_norm.weight")
        self.output_res_q = dev("output_res_query.weight")
        _ow, _one, _oty, _on = self.L.raw("output.weight")
        if on_gpu and "output.weight" in (self.L.native_dense or ()):
            self.out_w_q8 = dev_nat("output.weight")                           # verbatim ggml rows (Q5_K)
        elif on_gpu and req4_head:
            self.out_w_q8 = req4_w(_ow, int(_one[0]))                       # NVFP4 planes (INK2_REQ4_HEAD)
        elif on_gpu:
            self.out_w_q8 = xp.asarray(q8_repack_rows(_ow, int(_one[0])))   # (201024, 2304) Q8_0
        else:
            self.out_w_q8 = xp.asarray(np.frombuffer(_ow, np.uint8))    # raw Q8_0 (201024,2304)
        self._out_w_cpu = None          # diagnostics-only NumPy fallback; GPU uses Q8 GEMV
        self.eps = 1e-6

        # per stored block: dense parts on device; experts host-side
        self.W, self.experts = {}, {}
        for ib in range(s.loop.n_stored):
            p = "blk.%d." % ib
            w = {}
            small = ("attn_norm", "ffn_norm", "attn_q_clip", "attn_rel_clip",
                     "attn_k_conv", "attn_v_conv", "attn_post_conv",
                     "attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm")
            for t in small:
                name = p + t + ".weight"
                if name in self.L.where:
                    w[t] = dev(name)
            for t in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_gate",
                      "attn_rel", "attn_sink_proj", "attn_res_query", "attn_rel_bias",
                      "attn_k_conv_proj", "attn_v_conv_proj",
                      "ffn_res_query", "ffn_gate_inp", "ffn_post_conv"):
                name = p + t + ".weight"
                if name in self.L.where:
                    q8 = on_gpu and self.L.where[name][2] == 8      # only tensors the file stores as Q8_0
                    if name in (self.L.native_dense or ()):
                        w[t] = dev_nat(name)
                    else:
                        w[t] = dev_q8(name) if q8 else dev(name, fp16=(t != "ffn_gate_inp"))
            if (p + "exp_probs_b.bias") in self.L.where:
                w["exp_bias"] = dev(p + "exp_probs_b.bias")
            if (p + "attn_res_query.weight") in self.L.where:
                w["attn_res_q"] = dev(p + "attn_res_query.weight")     # (2304,) or (3, 2304)
            if (p + "ffn_res_query.weight") in self.L.where:
                w["ffn_res_q"] = dev(p + "ffn_res_query.weight")       # (2304,)
            self.W[ib] = w
            self.experts[ib] = HostExperts(self.L, ib, s.n_exp)

        # loop-gate weights on device (core blocks only), with the layers' message queries
        self.LOOP = {ib: {} for ib in s.loop.core}
        for ib in s.loop.core:
            e, p = self.LOOP[ib], "blk.%d." % ib
            for g1 in ("attn", "k", "v", "mlp"):
                for g2 in ("down", "forget", "gain"):
                    name = p + "loop_%s_%s.weight" % (g1, g2)
                    if name in self.L.where:
                        e["%s_%s" % (g1, g2)] = dev(name)
        # Inkling2LoopMessageAttentionResidual.query: four rows per loop layer (query, key,
        # value, MLP). This layout keeps two rows of each layer i in the global tables
        # loop_res_query and loop_kv_res_query: Q, K, V, MLP = q[2i], kv[2i], kv[2i+1], q[2i+1]
        # (ninfer/tools/convert/inkling2.py, message_queries).
        per_block_q = all("blk.%d.loop_msg_query.weight" % ib in self.L.where for ib in s.loop.core)
        if per_block_q:                  # GSQ-RCO layout: (4, n_embd) per core block, rows Q, K, V, MLP
            for ib in s.loop.core:
                self.LOOP[ib]["msg_query"] = dev("blk.%d.loop_msg_query.weight" % ib)
        else:
            tables = [self.L.where.get(table + ".weight") for table in ("loop_res_query", "loop_kv_res_query")]
            if None in tables:
                raise KeyError("loop message queries: loop_res_query.weight and loop_kv_res_query.weight "
                               "must both be in the pack")
            q, kv = (dev(table + ".weight") for table in ("loop_res_query", "loop_kv_res_query"))
            if q.shape != (2 * len(s.loop.core), s.n_embd) or kv.shape != q.shape:
                raise ValueError("loop message queries: shapes %s, %s; want (2 * %d, %d)"
                                 % (q.shape, kv.shape, len(s.loop.core), s.n_embd))
            for ib in s.loop.core:
                i = ib - s.loop.core_start
                self.LOOP[ib]["msg_query"] = xp.stack([q[2 * i], kv[2 * i], kv[2 * i + 1], q[2 * i + 1]])
        # fp16 copies for the fused message gate: the values the CuPy path cast on
        # every call, made once instead of 3 x 96 times per decode step
        self.LOOP16 = {b: {k: v.astype(xp.float16) for k, v in d.items() if k != "msg_query"}
                       for b, d in self.LOOP.items()}

        self.alpha_gu, self.alpha_dn = {}, {}
        self.alpha_gu_dev, self.alpha_dn_dev = {}, {}
        for ib in range(s.loop.n_stored):
            p2 = "blk.%d." % ib
            if (p2 + "ffn_gate_up_exps.scale") in self.L.where:
                ag = self.L.dequant(p2 + "ffn_gate_up_exps.scale").flatten()
                ad = self.L.dequant(p2 + "ffn_down_exps.scale").flatten()
                self.alpha_gu[ib], self.alpha_dn[ib] = ag, ad
                self.alpha_gu_dev[ib] = xp.asarray(ag)
                self.alpha_dn_dev[ib] = xp.asarray(ad)
            elif ib in self.req4_blocks:                  # requantized Q8 block: no per-expert alpha
                one = np.ones(128, np.float32)
                self.alpha_gu[ib] = self.alpha_dn[ib] = one
                self.alpha_gu_dev[ib] = xp.asarray(one)
                self.alpha_dn_dev[ib] = xp.asarray(one)
        rgu0, _, _, ngu0 = self.L.raw("blk.0.ffn_gate_up_exps.weight")
        rdn0, _, _, ndn0 = self.L.raw("blk.0.ffn_down_exps.weight")
        self.per_exp_gu_bytes = ngu0 // 128 // 64 * 36
        self.per_exp_dn_bytes = ndn0 // 128 // 64 * 36
        self.nblk_gu = ngu0 // 128 // 64
        self.nblk_dn = ndn0 // 128 // 64
        self.nat, self.arena_nat, self.nat_classes, self._natk = {}, None, [], None
        if self.L.native_experts:
            from . import ggml as _G
            for ib in range(s.loop.n_stored):
                ng, nd = "blk.%d.ffn_gate_up_exps.weight" % ib, "blk.%d.ffn_down_exps.weight" % ib
                if ng not in self.L.native_experts:
                    continue
                tg_, td_ = self.L.where[ng][2], self.L.where[nd][2]
                eg = int(np.prod(self.L.where[ng][1][:2])); ed = int(np.prod(self.L.where[nd][1][:2]))
                self.nat[ib] = dict(tg=tg_, td=td_, per_g=_G.nbytes(tg_, eg), per_d=_G.nbytes(td_, ed))
                assert self.nat[ib]["per_g"] % 16 == 0 and self.nat[ib]["per_d"] % 16 == 0
        # zero-copy host arena: the GPU reads host-tier experts from pinned host memory
        # (cudaHostRegister + UVA). It holds ONLY the expert tensors, back to back in the
        # kernels' layout (_repack_host fills it from the page-cached GGUF); every host offset
        # in the tables is an arena offset (self.expo). Dense weights, head and embedding are
        # uploaded to the card from the GGUF and never read from here.
        import ctypes, mmap as _mm
        self.expo, self._compact, at = {}, {}, 0
        for ib in range(s.loop.n_stored):
            offs = []
            for kind in ("gate_up", "down"):
                name = "blk.%d.ffn_%s_exps.weight" % (ib, kind)
                if name in (self.L.native_experts or ()):
                    from . import ggml as _G
                    raw_size = _G.nbytes(self.L.where[name][2], int(np.prod(self.L.where[name][1])))
                else:
                    raw_size = len(self.L.raw(name)[0])
                self._compact[name] = (self.L.where[name][3], at, raw_size)
                offs.append(at)
                at = (at + raw_size + 4095) & ~4095            # page-aligned tensor starts
            self.expo[ib] = tuple(offs)
        at += 4096                                             # slack past the last tensor
        self.host_arena_bytes = at
        self._ktrim = None
        self.route_cfg = self.route_cnt = None
        self.route_mode = os.environ.get("INK2_ROUTE_MODE", ROUTE_MODE_DEFAULT)   # decode-only routing trim: off | p95 | loops886
        if self.route_mode not in ROUTE_MODES:
            raise ValueError("INK2_ROUTE_MODE=%r (expected one of %s)" % (self.route_mode, sorted(ROUTE_MODES)))
        if (os.environ.get("INK2_ROUTE_EXP", "") == "1" or self.route_mode != "off") and xp is not np:     # route_config
            self.route_cfg = xp.zeros(s.n_logical * 4, xp.float32)
            self.route_cnt = xp.zeros(s.n_logical * 2, xp.int64)
            self.route_config()
            self.route_phase(True)
        self.hostcap = None
        _cap = os.environ.get("INK2_HOST_RAM_MB", "")
        if _cap != "" and xp is not np:
            # capped host tier (kindi/inkling2_hostcap.py): the arena is built after card placement, from what is left on the host
            from .hostcap import HostCap
            self.hostcap = HostCap(self, int(_cap))
            self.host_arena, self.host_registered = None, True
        try:
            if self.hostcap is not None:
                pass
            elif not getattr(self.L, "mm_rw", None):
                import mmap as _mm2
                # Anonymous and pre-populated: registering it takes ~1 s, where pinning a
                # MAP_PRIVATE file mapping took 16 s of serial copy-on-write faults.
                self.L.mm_rw = _mm2.mmap(-1, at,
                                         flags=_mm2.MAP_PRIVATE | _mm2.MAP_ANONYMOUS | _mm2.MAP_POPULATE,
                                         prot=_mm2.PROT_READ | _mm2.PROT_WRITE)
            if self.hostcap is None:
                base = ctypes.addressof(ctypes.c_char.from_buffer(self.L.mm_rw))
                xp.cuda.runtime.hostRegister(base, at, 0)
                xp.cuda.runtime.deviceSynchronize()
                self.host_arena = base                     # device-readable (UVA)
                self.host_registered = True
        except Exception as ex:
            self.host_arena = None
            self.host_registered = False
            print("hostRegister failed (%s); misses use the fp16 LRU path" % ex)
        # device-resident expert LRU (kindi DCACHE pattern): (ib, e, which) -> fp16 rows
        self.dev_ex = {}
        self.dev_ex_bytes = 0
        self.dev_ex_budget = int(__import__("os").environ.get("INK2_EXPERT_VRAM_MB", "2400")) << 20
        self.ex_miss = self.ex_hit = 0
        self.ex_seen = {}
        self.pick_counts = np.zeros((s.loop.n_stored, s.n_exp), np.int64)
        self.pick_weight = np.zeros((s.loop.n_stored, s.n_exp), np.float64)
        self.nh, self.nkv, self.hd = s.n_head[0], s.n_head_kv[0], s.n_head_k
        self.rep = self.nh // self.nkv

        # per LOGICAL layer KV + conv state (48 entries)
        self._init_kv(max_ctx, slots)
        z = lambda *a: xp.zeros(a, xp.float16)
        self.bkconv = [z(slots, 3, self.nkv * self.hd) for _ in range(s.n_logical)]
        self.bvconv = [z(slots, 3, self.nkv * self.hd) for _ in range(s.n_logical)]
        self.bpconv = [z(slots, 3, s.n_embd) for _ in range(s.n_logical)]
        self.bmconv = [z(slots, 3, s.n_embd) for _ in range(s.n_logical)]
        self.kconv = [a[0] for a in self.bkconv]
        self.vconv = [a[0] for a in self.bvconv]
        self.pconv = [a[0] for a in self.bpconv]
        self.mconv = [a[0] for a in self.bmconv]
        self.bpos_dev = xp.zeros(slots, xp.int32)
        self.pos = 0
        self._active_verify = None
        self.profile = False
        self._skip = {}                 # eager decode uses these optional kernel skips too
        self.logits_buf = xp.zeros(201024, xp.float32)
        self.dspark_taps = xp.zeros((len(TARGET_VISITS), s.n_embd), xp.float32)
        self._nv4 = None
        self._nv4b = None
        self._w4 = None
        self._w4i = None
        self._q8g = None
        self._w4t = None
        self._w4tp = None
        self._w4dp = None
        self._kqx = None
        self._q8tdp = None
        self._kq8dp = None
        self._kroute = None
        self._w4g = None
        self._q8g_g = None
        self._w4mk = None
        self._w4mkL = None
        self._krms = None
        self._kl2c = None
        self._kgb = None
        self._q8t = None
        self._kq8w = None
        self._kact = None
        self._kgemvb2 = None
        self._kres = None
        self._kresr = None
        self._knw = None
        self._kgmb = self._kghb = None
        self._kdws = None
        self._kgm = None
        self._kgm3 = None
        self._kgh3_buf = None
        self._kgh_buf = None
        self._kdw = None
        self._krouter = None
        self._kabs = None
        self._graph_pools = []             # one MemoryPool per captured graph, see _capture
        self._kgemv = None
        self._kattn = None
        self._kgbb = None
        self._kapf = None
        self._kattn_online = None
        from .splitkv import default_enabled as _splitkv_default
        self.decode_splitkv = _splitkv_default()        # INK2_DECODE_SPLITKV, default ON (=0: shipped kernel); see inkling2_splitkv.py
        self._splitkv = {}                              # grid order (kvf) -> SplitKV; both stay alive while a captured graph may use them
        self.decode_skvf = os.environ.get("INK2_DECODE_SKVF", "1") != "0"   # split-KV grid order (bitwise equal), =0: chunk-major launch; see inkling2_splitkv.py
        from .swa_decode import default_enabled as _swa_default
        self.decode_swa = _swa_default()                # INK2_DECODE_SWA, default ON (=0: shipped three-kernel chain; bitwise equal); see inkling2_swa_decode.py
        self._swa_dec = None
        from .shareq import default_enabled as _shareq_default
        self.decode_shareq = _shareq_default()          # INK2_DECODE_SHAREQ, default ON (=0 off): one fp16 conversion + int8 quantisation per activation of an attention visit (bitwise equal)
        self._qmemo = None
        self.decode_epi = decode_flag_on("INK2_DECODE_EPI")        # default ON (=0 off): fused attention epilogue (gate sigmoid, product, fp16 cast; bitwise equal)
        self._kepi = None
        self.decode_resv2 = decode_flag_on("INK2_DECODE_RESV2")    # default ON (=0 off): res_attn_q0 with batched loads (bitwise equal)
        self._kres2 = None
        self.decode_small = decode_small_default()      # INK2_DECODE_SMALL, default ON (=0 off): small-op fusion of the decode step (bitwise equal): multi-query res_attn, 3-stream message gates
        self._kstore = None
        self._kstoreT = None
        self._kzero = None
        self.ue_table = None
        self._bs_gu = None
        self._bs_dn = None
        self.pinned = {}                                # (ib, e) -> (raw_gu, raw_dn, a_gu, a_dn, nb_gu, nb_dn)
        self._scr = {}
        # Expert VRAM split. Defaults are measured-best on P4: 1 GiB static profile
        # placement, then all remaining safe VRAM as decode slots. Explicit
        # INK2_PROFILE_BUDGET_MB / INK2_SLOT_MB still pin either side for A/B runs.
        import os
        self.slot_n = (0, 0)
        free, _ = xp.cuda.runtime.memGetInfo() if xp is not np else (0, 0)
        reserve = 640 << 20                        # graphs, tables, allocator/test slack
        reserve_bytes = max(0, int(reserve_bytes))
        self._drafter_reserve = reserve_bytes        # build_graph_verify honors this
        total_mb = max(0, (free - reserve - reserve_bytes)) >> 20 if xp is not np else 0
        static_env = os.environ.get("INK2_PROFILE_BUDGET_MB")
        slot_env = os.environ.get("INK2_SLOT_MB")
        if static_env is not None:
            static_mb = int(static_env)
            self.slot_mb = int(slot_env) if slot_env is not None else max(0, total_mb - static_mb)
        elif slot_env is not None:
            self.slot_mb = int(slot_env)
            static_mb = max(0, total_mb - self.slot_mb)
        else:
            static_mb = min(1000, total_mb)
            self.slot_mb = max(0, total_mb - static_mb)
        if xp is not np:
            self.slot_mb = min(self.slot_mb, max(0, total_mb - static_mb))
            print("VRAM plan: free %d MiB, reserve %d MiB, reserved %d MiB, static %d MiB, slots %d MiB"
                  % (free >> 20, reserve >> 20, reserve_bytes >> 20, static_mb, self.slot_mb))
        self.static_mb = static_mb
        # contribution policy: promote a host expert to a device slot only after its
        # EWMA router weight reaches this threshold. 0 keeps every pick (legacy LRU).
        # 0.3 is measured: three greedy prompts at the server's context (24,576) ran 8.47 tok/s
        # at 0, 8.71 at 0.2, 8.77 at 0.3, and 8.96 at 0.5 - so the optimum is shallow and the
        # default sits on the flat part above it. A staged expert is read from the card rather
        # than the wire, which is why staging pays past the point where it saves bytes; staging
        # every pick also pays for copies that are evicted again.
        # The threshold reaches the slot_lookup kernel as an argument, so it is fixed when the
        # decode graph is captured: changing it or the env var mid-process does not affect a
        # captured graph. A/B it in separate processes.
        self.promote_threshold = float(os.environ.get("INK2_PROMOTE_THRESHOLD", "0.3"))
        self.score_decay = float(os.environ.get("INK2_SCORE_DECAY", "0.95"))
        # score-based eviction is opt-in: measured worse than LRU on this stream
        self.score_evict = int(os.environ.get("INK2_SCORE_EVICT", "0")) != 0
        from .moe import profile_path
        pf = profile_path()                # routing-count profile; "" = no card experts
        if pf and not os.path.exists(pf):
            print("no expert profile at %s: card experts are chosen as if all were used equally" % pf)
        self.pin_off = {}
        self.arena_gu = self.arena_dn = None
        self.arena_q8_gu = self.arena_q8_dn = None
        if pf and self.host_registered:
            try:
                self._build_arenas(pf, self.static_mb << 20)
            except Exception as ex:
                import traceback
                traceback.print_exc()
                print("arena build skipped")
                self.pin_off = {}
                self.arena_gu = self.arena_dn = None
                self.arena_q8_gu = self.arena_q8_dn = None
        else:
            print("no expert arenas: %s"
                  % ("INK2_EXPERT_PROFILE is empty; experts stream from host memory"
                     if self.host_registered else "host memory is not registered"))
        self._repack_host()
        self._init_tables()
        import kindi.inkling2p.loader as _base
        self.ue_table = xp.asarray(_base._UE4M3)
        self._init_slots()

    def _init_slots(self):
        """decode slot cache state: pristine offset tables, one LRU pool per expert
        type (owner / age / tick), runtime control {enabled, N}, per-call scratch and
        telemetry — all on the device, so decode never syncs with the host."""
        xp = self.xp
        self._kslot = None
        self.slot_pools = {}
        self.slot_on = False
        if self.nat:
            if self.arena_nat is None or not any(self.slot_n):
                return
        elif (self.arena_gu is None and self.arena_q8_gu is None) or not any(self.slot_n):
            return
        # slot_copy moves 16-byte vectors: every staged expert must start 16B-aligned
        for ib in range(self.s.loop.n_stored):
            if self.expo[ib][0] % 16 or self.expo[ib][1] % 16 or self.host_arena % 16:
                print("decode slots off: host expert offsets are not 16-byte aligned")
                return
        if self.hostcap is not None and self.hostcap.ok:     # pristine tables the visit hook patches: pinned, device-readable
            self.off_tbl_gu0, self.off_tbl_dn0 = self.hostcap.mapped_tables()
        else:
            self.off_tbl_gu0, self.off_tbl_dn0 = self.off_tbl_gu.copy(), self.off_tbl_dn.copy()
        self.off_tbl_q8_gu0, self.off_tbl_q8_dn0 = self.off_tbl_q8_gu.copy(), self.off_tbl_q8_dn.copy()
        # per-expert EWMA router weight, indexed by (ib*128 + e); shared by both pools
        self.exp_score = xp.zeros((self.s.loop.n_stored, 128), xp.float32)
        n4, n8 = self.slot_n
        q8g, q8d = (2 * 1152 * 2304 // 32) * 34, (2304 * 1152 // 32) * 34
        slots_scratch = max(self.s.n_exp_used, 8 * self.batch_slots, 8 * VERIFY_ROWS, 8 * PREFILL_ROWS)
        for ci, c in enumerate(self.nat_classes):
            self.slot_pools[1000 + ci] = dict(
                n=c["n"], tbl0=(self.off_tbl_gu0, self.off_tbl_dn0), tbl=(self.off_tbl_gu, self.off_tbl_dn),
                arena=(self.arena_nat, self.arena_nat), per=(c["sg"], c["sd"]), base=(c["bg"], c["bd"]),
                owner=xp.full(c["n"], -1, xp.int32), age=xp.zeros(c["n"], xp.int32),
                score=xp.zeros(c["n"], xp.float32), tick=xp.zeros(1, xp.int32),
                slot=xp.zeros(slots_scratch, xp.int32), stat=xp.zeros(5, xp.int64),
                ctl=xp.array([1, c["n"]], xp.int32))
        if self.nat:
            self.slot_on = True
            self.slot_reset()
            self.copy_overlap = False
            self._init_cpu_experts()
            return
        self.slot_pools[40] = dict(
            n=n4, tbl0=(self.off_tbl_gu0, self.off_tbl_dn0), tbl=(self.off_tbl_gu, self.off_tbl_dn),
            arena=(self.arena_gu, self.arena_dn), per=(self.per_exp_gu_bytes, self.per_exp_dn_bytes),
            base=(self.arena_gu.size - n4 * self.per_exp_gu_bytes, self.arena_dn.size - n4 * self.per_exp_dn_bytes),
            owner=xp.full(n4, -1, xp.int32), age=xp.zeros(n4, xp.int32),
            score=xp.zeros(n4, xp.float32),
            tick=xp.zeros(1, xp.int32), slot=xp.zeros(max(self.s.n_exp_used, 8 * self.batch_slots, 8 * VERIFY_ROWS, 8 * PREFILL_ROWS), xp.int32), stat=xp.zeros(5, xp.int64),
            ctl=xp.array([1, n4], xp.int32))
        if self.arena_q8_gu is not None:
          self.slot_pools[8] = dict(
            n=n8, tbl0=(self.off_tbl_q8_gu0, self.off_tbl_q8_dn0), tbl=(self.off_tbl_q8_gu, self.off_tbl_q8_dn),
            arena=(self.arena_q8_gu, self.arena_q8_dn), per=(q8g, q8d),
            base=(self.arena_q8_gu.size - n8 * q8g, self.arena_q8_dn.size - n8 * q8d),
            owner=xp.full(n8, -1, xp.int32), age=xp.zeros(n8, xp.int32),
            score=xp.zeros(n8, xp.float32),
            tick=xp.zeros(1, xp.int32), slot=xp.zeros(max(self.s.n_exp_used, 8 * self.batch_slots, 8 * VERIFY_ROWS, 8 * PREFILL_ROWS), xp.int32), stat=xp.zeros(5, xp.int64),
            ctl=xp.array([1, n8], xp.int32))
        self.slot_on = True
        self.slot_reset()
        self.copy_overlap = os.environ.get("INK2_COPY_OVERLAP", "0") == "1"
        self._init_cpu_experts()

    def _init_cpu_experts(self):
        """INK2_CPU_EXPERTS=N: per visit, up to N host-tier NVFP4 picks run on the CPU in a
        host-function node overlapping the GPU GEMVs (kindi/inkling2p/cpu.py), instead of
        the GPU reading them over PCIe. 0 = off."""
        self.cpu_ex = None
        self._kcpu = None
        cap = int(os.environ.get("INK2_CPU_EXPERTS", "0"))
        if cap <= 0 or not self.host_registered or self.xp is np:
            return
        from .cpu import CpuExperts
        xp, s = self.xp, self.s
        self.cpu_ex = CpuExperts(self.host_arena, xp.asnumpy(self.off_tbl_gu0), xp.asnumpy(self.off_tbl_dn0),
                                 xp.asnumpy(self.alpha_tbl_gu), xp.asnumpy(self.alpha_tbl_dn),
                                 s.n_embd, s.n_ff_exp, s.mlp_gate_softcap, s.mlp_up_softcap, min(cap, 16))
        self._kcpu = xp.RawModule(code=_NVFP4_SRC).get_function("cpu_assign")
        self._cpu_ids = xp.empty(s.n_exp_used, xp.int64)

    def _overlapped_experts(self, ib, ids_dev, wts, experts):
        """slot_copy on a side stream, overlapping the resident picks' gu/SwiGLU/dn; the
        picks staged this call run after the join. Masked rows are exact zeros, so the sum
        equals the serial result bitwise."""
        xp = self.xp
        if getattr(self, "_ksplit", None) is None:
            self._ksplit = xp.RawModule(code=_NVFP4_SRC).get_function("slot_split")
            self._copy_side = xp.cuda.Stream(non_blocking=True)
        p = self.slot_pools[self._pool_key(ib)]
        U = int(ids_dev.shape[0])
        ids_dev = xp.ascontiguousarray(ids_dev, xp.int64)
        res, miss = xp.empty_like(ids_dev), xp.empty_like(ids_dev)
        self._ksplit((1,), (32,), (ids_dev, p["slot"], res, miss, xp.int32(U)))
        main = xp.cuda.get_current_stream()
        e1, e2 = xp.cuda.Event(disable_timing=True), xp.cuda.Event(disable_timing=True)
        e1.record(main)
        self._copy_side.wait_event(e1)
        with self._copy_side:
            self._slot_copy(ib, ids_dev, wts)
            e2.record(self._copy_side)
        y_res = experts(res)
        main.wait_event(e2)
        return y_res + experts(miss)

    def _cpu_dispatch(self, ib, ids_dev, wts, h16):
        """mask this visit's CPU picks out of ids_dev and fork the host function; returns
        (ids for the GPU GEMVs, join event)"""
        xp, ce = self.xp, self.cpu_ex
        U = int(ids_dev.shape[0])
        ids_gpu = self._cpu_ids[:U]
        self._kcpu((1,), (128,), (ids_dev, xp.ascontiguousarray(wts, xp.float32), h16, self.off_tbl_gu,
                                  ids_gpu, ce.buf.dev_ptr, xp.int32(U), xp.int32(ib),
                                  xp.int32(self.s.n_embd), xp.int32(ce.cap)))
        return ids_gpu, ce.launch(xp.cuda.get_current_stream())

    def _pool_key(self, ib):
        """slot pool of block ib: the expert type (40 NVFP4, 8 Q8_0) or 1000 + size class (native ggml experts)"""
        return 1000 + self.nat[ib]["cls"] if ib in self.nat else self.experts[ib].ty

    def slot_configure(self, enabled=True, n4=None, n8=None):
        """runtime control, read by slot_lookup on the device (graph replays see it):
        enable/disable, and shrink a pool below its allocated size (N <= n)."""
        for ty, n in ((40, n4), (8, n8)):
            p = self.slot_pools.get(ty)
            if p is None:
                continue
            if n is not None:
                if not 0 <= int(n) <= p["n"]:
                    raise ValueError("pool %d holds at most %d slots" % (ty, p["n"]))
                p["ctl"][1] = int(n)
            p["ctl"][0] = 1 if enabled else 0

    def slot_reset(self):
        """empty the cache: live tables back to pristine (every host-tier expert reads
        the host arena again), LRU state and telemetry cleared. The control word
        (enabled, pool size) is configuration and stays as configured."""
        xp = self.xp
        if hasattr(self, "exp_score"):
            self.exp_score.fill(0)
        for ty, p in self.slot_pools.items():
            for live, pristine in zip(p["tbl"], p["tbl0"]):
                live[...] = pristine
            p["owner"].fill(-1)
            p["age"].fill(0)
            p["score"].fill(0)
            p["tick"].fill(0)
            p["stat"].fill(0)
        xp.cuda.Device().synchronize()

    def slot_stats(self):
        """{expert type: (lookups, hits, evictions, staged_bytes, direct_bytes)} since the last reset.

        ``hits``: picks served from a device slot. ``evictions``: slots reclaimed.
        ``staged_bytes``: bytes copied host -> card for this call's misses (a PCIe write, then card
        reads). ``direct_bytes``: bytes of picks left on the host arena (below the promotion
        threshold), read over PCIe every time they occur. ``staged_bytes + direct_bytes`` is what a
        step reads from the host arena; ``copied`` alone stopped being that when the threshold
        made some picks stream without being staged."""

        return {ty: tuple(int(v) for v in self.xp.asnumpy(p["stat"])) for ty, p in self.slot_pools.items()}

    def _slot_stage(self, ib, ids_dev, wts=None, copy=True):
        """decode MoE call: touch or claim a slot for each host-tier pick, then stage
        the misses (two launches, both captured in the decode graph)"""
        xp = self.xp
        p = self.slot_pools.get(self._pool_key(ib))
        if p is None or p["n"] == 0:
            return
        if self._kslot is None:
            mod = xp.RawModule(code=_NVFP4_SRC)
            self._kslot = (mod.get_function("slot_lookup"), mod.get_function("slot_copy"))
        U = int(ids_dev.shape[0])
        if wts is None:
            wts = xp.full(U, 1.0 / U, xp.float32)
        wts = xp.ascontiguousarray(wts, xp.float32)
        (t0g, t0d), (tg, td) = p["tbl0"], p["tbl"]
        bg, bd = p["base"]
        pg, pd = p["per"]
        if self.hostcap is not None:                   # SSD-tier picks get their ring copy before the lookup reads the tables
            self.hostcap.enqueue(ib, getattr(self, "_cur_il", None), ids_dev, tg.data.ptr)
        self._kslot[0]((1,), (512,),
                       (ids_dev, wts, p["ctl"], t0g, t0d, tg, td, p["owner"], p["age"], p["tick"],
                        p["score"], self.exp_score,
                        xp.int64(bg), xp.int64(pg), xp.int64(bd), xp.int64(pd), p["slot"], p["stat"],
                        xp.int32(U), xp.int32(ib), xp.float32(self.score_decay),
                        xp.float32(self.promote_threshold), xp.int32(1 if self.score_evict else 0),
                        xp.int64(-1 if self.hostcap is not None else 1)))
        if copy:
            self._slot_copy(ib, ids_dev, wts)

    def _slot_copy(self, ib, ids_dev, wts):
        """stage this call's misses (slot_lookup must have run for the same ids)"""
        xp = self.xp
        p = self.slot_pools[self._pool_key(ib)]
        U = int(ids_dev.shape[0])
        (t0g, t0d), _ = p["tbl0"], p["tbl"]
        bg, bd = p["base"]
        pg, pd = p["per"]
        wts = xp.ascontiguousarray(wts, xp.float32)
        ag, ad = p["arena"]
        self._kslot[1]((64, U), (256,),
                       (self.host_arena, ag, ad, t0g, t0d, xp.int64(bg), xp.int64(pg),
                        xp.int64(bd), xp.int64(pd), p["slot"], ids_dev, wts, p["score"],
                        xp.int32(U), xp.int32(ib),
                        xp.int64(self.nat[ib]["per_g"] if ib in self.nat else pg),
                        xp.int64(self.nat[ib]["per_d"] if ib in self.nat else pd)))

    def w4_gemv(self, arena, offs_np, alphas_np, x16, rows, cols, nblk_row, y=None):
        """fused NVFP4 GEMV: y[i] = arena-expert-i @ x16[i] — never materializes fp16"""
        xp = self.xp
        if self._w4 is None:
            self._w4 = xp.RawModule(code=_NVFP4_SRC).get_function("w4_gemv_batch")
        if self.ue_table is None:
            import kindi.inkling2p.loader as _base
            self.ue_table = xp.asarray(_base._UE4M3)
        k = len(offs_np)
        offs, alphas = xp.asarray(offs_np), xp.asarray(alphas_np)
        if y is None:
            y = xp.empty((k, rows), xp.float32)
        sh = k * cols * 2
        per = rows * k
        blocks = max(1, min(65535, per * 32 // 256 or 1))
        self._w4((blocks,), (256,), (arena, offs, alphas, self.ue_table, x16, y,
                                xp.int32(cols), xp.int32(rows), xp.int32(nblk_row), xp.int32(k)),
                 shared_mem=sh)
        return y

    @staticmethod
    def _repack_q8(raw, rows, cols):
        """expert Q8 bytes (rows, nblk, 34) -> per row [nblk scales | nblk*32 int8].
        The int8 part is contiguous so q8_gemv_tblx loads 16-byte vectors; the old
        byte-plane order forced 32 separate 1-byte loads per 32-value block."""
        nblk = cols >> 5
        u = np.frombuffer(raw, np.uint8).reshape(rows, nblk, 34)
        # per row [nblk scales | nblk*32 int8], no padding: host file regions cannot
        # grow, and the slot cache copies host experts into device slots verbatim.
        # q8_gemv_tblx uses 4-byte loads when nblk*2 is not 16 B aligned.
        return np.concatenate([u[:, :, :2].reshape(rows, -1),
                               u[:, :, 2:].reshape(rows, -1)], 1).tobytes()

    @staticmethod
    def _repack_row(raw, nblk, rows):
        """expert bytes (rows, nblk_row, 36) -> per-row 9 planes: (rows, 9, nblk_row, 4)"""
        u = np.frombuffer(raw, np.uint8).reshape(rows, nblk, 36)
        return u.reshape(rows, nblk, 9, 4).transpose(0, 2, 1, 3).reshape(-1).tobytes()

    def w4_gemv_tbl(self, ids_dev, x16, rows, cols, nblk_row, ib, which):
        """dual-arena gemv (repacked plane layout): the offsets table picks the arena
        (>= 0 device arena, < 0 host arena); one block per expert per 16 rows"""
        xp = self.xp
        if self._w4t is None:
            mod = xp.RawModule(code=_NVFP4_SRC)
            self._w4t = mod.get_function("w4_gemv_tbl4")
            self._w4tp = mod.get_function("w4_gemv_tbl4p")
        if self.ue_table is None:
            import kindi.inkling2p.loader as _base
            self.ue_table = xp.asarray(_base._UE4M3)
        ids_dev = xp.ascontiguousarray(ids_dev, xp.int64)
        k = int(ids_dev.shape[0])
        y = xp.empty((k, rows), xp.float32)
        tbl = self.off_tbl_gu if which == "gu" else self.off_tbl_dn
        atbl = self.alpha_tbl_gu if which == "gu" else self.alpha_tbl_dn
        threads = 512                                  # measured: 325/231 us gu/dn vs 342/230 at 256
        warps = threads // 32
        kern, per = self._w4t, warps
        if nblk_row <= 48:                             # two rows per warp, next row's loads in flight
            kern, per = self._w4tp, warps * 2          # (bitwise equal to w4_gemv_tbl4; W4P_RPW)
        blocks = k * ((rows + per - 1) // per)
        if self.dp4a and "w4" in self.dp4a_parts and nblk_row <= 48:
            if self._w4dp is None:
                self._w4dp = xp.RawModule(code=_NVFP4_SRC).get_function("w4_gemv_dp")
            xq, xs, *x2 = self._quant_x8(x16, k, cols, 1, self.dp4a_x2)
            xq2 = x2[0] if x2 else xp.uint64(0)
            self._w4dp((blocks,), (threads,),
                       (self.arena_gu if which == "gu" else self.arena_dn,
                        self.host_arena, tbl, atbl, self.ue_table,
                        ids_dev, xq, xs, xq2, y, xp.int32(cols), xp.int32(rows),
                        xp.int32(nblk_row), xp.int32(k), xp.int32(ib)),
                       shared_mem=(cols // 64) * 72 * (2 if x2 else 1) + (cols // 32) * 4)
            return y
        kern((blocks,), (threads,),
                  (self.arena_gu if which == "gu" else self.arena_dn,
                   self.host_arena, tbl, atbl, self.ue_table,
                   ids_dev, x16, y, xp.int32(cols), xp.int32(rows),
                   xp.int32(nblk_row), xp.int32(k), xp.int32(ib)),
                  shared_mem=(cols // 64) * 66 * 4)    # padded x row, see w4_gemv_tbl4
        return y

    nat = {}                         # block -> native expert geometry (GSQ file); empty for NVFP4/Q8 files
    arena_nat, nat_classes, _natk = None, [], None
    # decode fusion switches: stand-in engines built without __init__ (tests) keep the shipped paths; __init__ sets the real defaults
    decode_swa = decode_shareq = decode_small = decode_resv2 = decode_epi = decode_skvf = False
    _qmemo = _swa_dec = _kres2 = _kepi = _kgm3 = _kgh3_buf = None
    prefill_stream = PREFILL_STREAM  # tests/benches may flip it per engine
    dp4a = DP4A                      # likewise (INK2_DP4A)
    _w4d = {}                        # id(array) -> (rows, cols) of NVFP4 dense weights (instances own theirs)
    _nd = {}                         # id(array) -> (ggml type, rows, cols) of native dense weights (instances own theirs)
    cpu_ex = None                    # set by _init_cpu_experts; stays None when slots are off (tight VRAM, e.g. with the drafter)
    _kcpu = None
    _dpv = False                     # inside a verify window (not prefill): rows use the k==1 dp4a math, bitwise = decode
    dp4a_x2 = DP4A_X2                # two int8 terms per activation (INK2_DP4A_X2, ~14-bit x)
    dp4a_parts = frozenset(os.environ.get("INK2_DP4A_PARTS", "w4,dense,head,q8x").split(","))

    def _quant_x8(self, x16, rows, cols, perm, x2=False):
        """x16 (rows, cols) fp16 -> (xq int8 (rows, cols), xs fp32 (rows, cols/32)); see quant_x8"""
        xp = self.xp
        if self._kqx is None:
            self._kqx = xp.RawModule(code=_NVFP4_SRC).get_function("quant_x8")
        x16 = xp.ascontiguousarray(x16, xp.float16)
        memo = self._qmemo
        if memo is not None:
            hit = memo.get(x16, rows, cols, perm, x2)
            if hit is not None:
                return hit
        xq = xp.empty((rows, cols), xp.int8)
        xs = xp.empty((rows, cols // 32), xp.float32)
        xq2 = xp.empty((rows, cols), xp.int8) if x2 else None
        nb = rows * (cols // 32)
        self._kqx(((nb + 7) // 8,), (256,), (x16, xq, xs, xp.int32(nb), xp.int32(perm),
                                              xq2 if x2 else xp.uint64(0)))
        res = (xq, xs, xq2) if x2 else (xq, xs)
        if memo is not None:
            memo.put(x16, rows, cols, perm, x2, res)
        return res
    MULTI_M = 4                     # members per block; must equal #define MULTI_M

    def _multi_fns(self, M):
        """(multi_plan, w4_gemv_tbl4_multi) compiled for M members per block (M=4 is the
        default module; larger M is the prefill-stream build: per-member accumulators are
        independent, so every row's sum is bitwise the M=4 sum)"""
        xp = self.xp
        cache = self.__dict__.setdefault("_multi_mods", {})
        if M not in cache:
            src = _NVFP4_SRC if M == self.MULTI_M else _NVFP4_SRC.replace(
                "#define MULTI_M %d" % self.MULTI_M, "#define MULTI_M %d" % M)
            mod = xp.RawModule(code=src)
            cache[M] = (mod.get_function("multi_plan"), mod.get_function("w4_gemv_tbl4_multi"))
        return cache[M]

    def _multi_plan(self, ids_dev, k, M=None):
        """(M*k,) chunk table for w4_gemv_tbl4_multi, built from the ids on device"""
        xp = self.xp
        M = M or self.MULTI_M
        plan = xp.empty(M * k, xp.int32)
        self._multi_fns(M)[0]((1,), (k,), (ids_dev, plan, xp.int32(k)), shared_mem=2 * k * 4)
        return plan

    def w4_gemv_tbl_multi(self, ids_dev, x16, rows, cols, nblk_row, ib, which, M=None):
        """window-shared twin of w4_gemv_tbl: each unique expert's weights are read once
        for up to MULTI_M member rows per block (w4_gemv_tbl4_multi); results bitwise equal
        to w4_gemv_tbl. Capture-safe: one grouping kernel (multi_plan), launch sized from k."""
        xp = self.xp
        M = M or self.MULTI_M
        w4m = self._multi_fns(M)[1]
        if self.ue_table is None:
            import kindi.inkling2p.loader as _base
            self.ue_table = xp.asarray(_base._UE4M3)
        ids_dev = xp.ascontiguousarray(ids_dev, xp.int64)
        k = int(ids_dev.shape[0])
        plan = self._multi_plan(ids_dev, k, M)
        y = xp.empty((k, rows), xp.float32)
        tbl = self.off_tbl_gu if which == "gu" else self.off_tbl_dn
        atbl = self.alpha_tbl_gu if which == "gu" else self.alpha_tbl_dn
        threads = 512
        warps = threads // 32
        smem = M * (cols // 64) * 66 * 2
        assert smem <= 48 * 1024, "w4_gemv_tbl_multi: x staging exceeds 48 KB"
        blocks = k * ((rows + warps - 1) // warps)
        w4m((blocks,), (threads,),
                  (self.arena_gu if which == "gu" else self.arena_dn,
                   self.host_arena, tbl, atbl, self.ue_table,
                   ids_dev, plan, x16, y, xp.int32(cols), xp.int32(rows),
                   xp.int32(nblk_row), xp.int32(k), xp.int32(ib)),
                  shared_mem=smem)
        return y

    prefill_attn = PREFILL_ATTN     # tests/benches may flip it per engine
    prefill_batch = PREFILL_BATCH   # tests/benches may flip it per engine
    _capturing = False              # inside _capture()
    prefill_tiled = PREFILL_TILED   # likewise (INK2_PREFILL_TILED)
    prefill_gemm = PREFILL_GEMM     # tests/benches may flip it per engine

    def _gemm_fns(self):
        xp = self.xp
        if "_gemm_mod" not in self.__dict__:
            mod = xp.RawModule(code=_NVFP4_SRC)
            self._gemm_mod = tuple(mod.get_function(n) for n in ("gemm_plan", "w4_gemm_grouped", "q8_gemm_grouped"))
        return self._gemm_mod

    def expert_gemm(self, ids_dev, x16, rows, cols, ib, which, xdiv=1, q8=None):
        """Tiled grouped expert GEMM (prefill stream): y[(k, rows)] with y[i] = W_{ids[i]} @ x16[i // xdiv].
        One block per (unique expert, 16-row NVFP4 / 8-row Q8 tile): the tile is fetched once into
        shared memory, dequantised to FP32 per 64-column chunk and applied to every member row; ids < 0 give zero rows."""
        xp = self.xp
        if q8 is None:
            q8 = self.host_registered and self.experts[ib].ty == 8
        plan_k, w4k, q8k = self._gemm_fns()
        ids_dev = xp.ascontiguousarray(ids_dev, xp.int64)
        k = int(ids_dev.shape[0])
        if k > 1024 and 1024 % xdiv == 0:     # a window of more than 128 rows (a Q8 block that is not requantised: exact mode): row-independent, so slices of 1024 picks give the same bytes
            return xp.concatenate([self.expert_gemm(ids_dev[a:a + 1024], x16[a // xdiv:(a + 1024 + xdiv - 1) // xdiv], rows, cols, ib, which, xdiv, q8)
                                   for a in range(0, k, 1024)])
        assert 0 < k <= 1024 and cols % 64 == 0
        lst, gst, gct = xp.empty(k, xp.int32), xp.empty(k, xp.int32), xp.empty(k, xp.int32)
        plan_k((1,), (k,), (ids_dev, lst, gst, gct, xp.int32(k)), shared_mem=4 * k * 4)
        y = xp.empty((k, rows), xp.float32)
        x16 = xp.ascontiguousarray(x16, xp.float16)
        tr = 8 if q8 else 16                            # W4_TR / Q8_TR in the kernels
        assert rows % tr == 0
        grid = (rows // tr, min(k, 129))                # <= 128 experts + the -1 group
        nblk = cols // 32
        raw = tr * (nblk * 34 + ((-nblk * 2) & 15)) if q8 else tr * 9 * (cols // 64) * 4
        smem = tr * 64 * 4 + 32 * 68 * 4 + raw
        assert smem <= 48 * 1024, "expert_gemm: tile exceeds 48 KB"
        if q8:
            q8k(grid, (256,), (self.arena_q8_gu if which == "gu" else self.arena_q8_dn, self.host_arena,
                               self.off_tbl_q8_gu if which == "gu" else self.off_tbl_q8_dn,
                               ids_dev, lst, gst, gct, x16, y, xp.int32(cols), xp.int32(rows),
                               xp.int32(ib), xp.int32(xdiv)), shared_mem=smem)
        else:
            if self.ue_table is None:
                import kindi.inkling2p.loader as _base
                self.ue_table = xp.asarray(_base._UE4M3)
            w4k(grid, (256,), (self.arena_gu if which == "gu" else self.arena_dn, self.host_arena,
                               self.off_tbl_gu if which == "gu" else self.off_tbl_dn,
                               self.alpha_tbl_gu if which == "gu" else self.alpha_tbl_dn, self.ue_table,
                               ids_dev, lst, gst, gct, x16, y, xp.int32(cols), xp.int32(rows),
                               xp.int32(ib), xp.int32(xdiv)), shared_mem=smem)
        return y

    def _group_index(self, ids_dev):
        """Group work slots by expert id, entirely on the device (graph-capture safe:
        no D2H sync, fixed shapes). Returns (uid, members) with U = uid[-1]+1 groups;
        the caller sizes its launch from k, never from U."""
        xp = self.xp
        k = int(ids_dev.shape[0])
        sorted_ids = xp.sort(ids_dev)
        flags = xp.empty(k, xp.int32)
        flags[0] = 1
        if k > 1:
            flags[1:] = (sorted_ids[1:] != sorted_ids[:-1]).astype(xp.int32)
        uid_of_sorted = xp.cumsum(flags) - 1
        # scatter: group index of the original slot order
        order = xp.argsort(ids_dev)
        uid = xp.empty(k, xp.int32)
        uid[order] = uid_of_sorted
        members = xp.zeros(k, xp.int32)               # sized k >= U; kernel reads first U
        xp.add.at(members, uid, 1)
        return uid, members

    def w4_gemv_grouped(self, ids_dev, x16, rows, cols, nblk_row, ib, which):
        """verify-window expert GEMV: unique experts read once, applied to every
        member row (see w4_gemv_tbl4_grouped). ids_dev is (k,) work slots; x16 is
        (k, cols) member hidden vectors; y is (k, rows)."""
        xp = self.xp
        if self._w4g is None:
            mod = xp.RawModule(code=_NVFP4_SRC)
            self._w4g = mod.get_function("w4_gemv_tbl4_grouped")
        if self.ue_table is None:
            import kindi.inkling2p.loader as _base
            self.ue_table = xp.asarray(_base._UE4M3)
        ids_dev = xp.ascontiguousarray(ids_dev, xp.int64)
        k = int(ids_dev.shape[0])
        uid, members = self._group_index(ids_dev)
        y = xp.empty((k, rows), xp.float32)
        tbl = self.off_tbl_gu if which == "gu" else self.off_tbl_dn
        atbl = self.alpha_tbl_gu if which == "gu" else self.alpha_tbl_dn
        threads = 512
        warps = threads // 32
        # Launch covers the no-sharing worst case (k groups); unused groups exit at once.
        blocks = k * ((rows + warps - 1) // warps)
        self._w4g((blocks,), (threads,),
                  (self.arena_gu if which == "gu" else self.arena_dn,
                   self.host_arena, tbl, atbl, self.ue_table,
                   ids_dev, uid, members, x16, y,
                   xp.int32(cols), xp.int32(rows), xp.int32(nblk_row), xp.int32(k), xp.int32(ib)))
        return y

    def q8_gemv_grouped(self, ids_dev, x16, rows, cols, ib, which="gu"):
        """Q8 twin of w4_gemv_grouped (blocks 20-23): same dual-arena table lookup,
        unique experts read once, applied to every member row."""
        xp = self.xp
        if self._q8g_g is None:
            self._q8g_g = xp.RawModule(code=_NVFP4_SRC).get_function("q8_gemv_tblx_grouped")
        ids_dev = xp.ascontiguousarray(ids_dev, xp.int64)
        k = int(ids_dev.shape[0])
        uid, members = self._group_index(ids_dev)
        y = xp.empty((k, rows), xp.float32)
        tbl = self.off_tbl_q8_gu if which == "gu" else self.off_tbl_q8_dn
        threads = 512
        warps = threads // 32
        blocks = max(1, k * ((rows + warps - 1) // warps))
        self._q8g_g((blocks,), (threads,),
                    (self.arena_q8_gu if which == "gu" else self.arena_q8_dn,
                     self.host_arena, tbl, ids_dev, uid, members,
                     x16, y, xp.int32(cols), xp.int32(rows), xp.int32(k), xp.int32(ib)))
        return y

    def q8_gemv_tbl(self, ids_dev, x16, rows, cols, ib, which, nblk_row=None):
        """dual-arena Q8 gemv for blocks 20-23 (rows [scales | int8], 16B loads)"""
        xp = self.xp
        if self._q8t is None:
            self._q8t = xp.RawModule(code=_NVFP4_SRC).get_function("q8_gemv_tblx")
        ids_dev = xp.ascontiguousarray(ids_dev, xp.int64)
        k = int(ids_dev.shape[0])
        y = xp.empty((k, rows), xp.float32)
        tbl = self.off_tbl_q8_gu if which == "gu" else self.off_tbl_q8_dn
        per = rows * k
        blocks = max(1, min(65535, per * 32 // 256 or 1))
        if self.dp4a and "q8x" in self.dp4a_parts:
            if self._q8tdp is None:
                self._q8tdp = xp.RawModule(code=_NVFP4_SRC).get_function("q8_gemv_tblx_dp")
            xq, xs, *x2 = self._quant_x8(x16, k, cols, 0, self.dp4a_x2)
            self._q8tdp((blocks,), (256,),
                        (self.arena_q8_gu if which == "gu" else self.arena_q8_dn,
                         self.host_arena, tbl, ids_dev, xq, xs, x2[0] if x2 else xp.uint64(0), y,
                         xp.int32(cols), xp.int32(rows), xp.int32(k), xp.int32(ib)))
            return y
        smem = k * (cols // 16) * 36
        stage = 1 if smem <= 44 * 1024 else 0
        self._q8t((blocks,), (256,),
                  (self.arena_q8_gu if which == "gu" else self.arena_q8_dn,
                   self.host_arena, tbl,
                   ids_dev, x16, y, xp.int32(cols), xp.int32(rows),
                   xp.int32(k), xp.int32(ib), xp.int32(stage)), shared_mem=smem if stage else 0)
        return y

    def nat_gemv_tbl(self, ids_dev, x16, rows, cols, ib, which, nblk_row=None, grouped=False, tbl=None, tib=None):
        """native ggml expert GEMV (kindi/inkling2_nat.py): dp4a over int8 activations, the table picks
        slot / card arena / host arena per pick. Always the int8 path (the only native math); the second
        activation term follows dp4a_x2. Pick math is independent of k, so verify/prefill rows == decode rows."""
        xp = self.xp
        if self._natk is None:
            from .nat import NatKernels
            self._natk = NatKernels(xp)
        ids_dev = xp.ascontiguousarray(ids_dev, xp.int64)
        k = int(ids_dev.shape[0])
        y = xp.empty((k, rows), xp.float32)
        xq, xs, *x2 = self._quant_x8(x16, k, cols, 0, self.dp4a_x2)
        n = self.nat[ib]
        if tbl is None:
            tbl = self.off_tbl_gu if which == "gu" else self.off_tbl_dn
        else:
            ib = tib
        if grouped and k > 8:
            from .nat import group_plan
            order, gstart, gcnt = group_plan(xp, ids_dev)
            fn = self._natk.gemv_tiled if (self.prefill_tiled and k >= PREFILL_TILED_MIN) else self._natk.gemv_grouped
            return fn(n["tg"] if which == "gu" else n["td"],
                                           self.arena_nat if self.arena_nat is not None else xp.uint64(0), self.host_arena,
                                           tbl, ids_dev,
                                           order, gstart, gcnt, xq, xs, x2[0] if x2 else None, y, cols, rows, k, ib)
        return self._natk.gemv(n["tg"] if which == "gu" else n["td"],
                               self.arena_nat if self.arena_nat is not None else xp.uint64(0), self.host_arena,
                               self.off_tbl_gu if which == "gu" else self.off_tbl_dn, ids_dev, xq, xs,
                               x2[0] if x2 else None, y, cols, rows, k, ib)

    def q8_gemv_ids(self, ids_dev, x16, rows, cols, ib, nblk_row=None, which="gu"):
        """Q8_0 blocks (20-23): same device-id pattern over the host arena"""
        xp = self.xp
        if self._q8g is None:
            self._q8g = xp.RawModule(code=_NVFP4_SRC).get_function("q8_gemv_ids")
        ids_dev = xp.ascontiguousarray(ids_dev, xp.int64)   # [::-1] slices are negative-stride!
        k = int(ids_dev.shape[0])
        y = xp.empty((k, rows), xp.float32)
        sh = k * cols * 2
        per = rows * k
        blocks = max(1, min(65535, per * 32 // 256 or 1))
        expo = self.expo[ib]
        if which == "dn":
            base, stride = expo[1], (self.s.n_ff_exp // 32) * 34
        else:
            base, stride = expo[0], (2 * self.s.n_ff_exp // 32) * 34
        self._q8g((blocks,), (256,),
                  (self.host_arena, xp.int64(base), xp.int64(stride), ids_dev, x16, y,
                   xp.int32(cols), xp.int32(rows), xp.int32(k)), shared_mem=sh)
        return y

    def w4_gemv_ids(self, ids_dev, x16, rows, cols, nblk_row, ib, which="gu"):
        """file-arena gemv, expert ids resolved ON DEVICE (no host sync)"""
        xp = self.xp
        if self._w4i is None:
            self._w4i = xp.RawModule(code=_NVFP4_SRC).get_function("w4_gemv_ids")
        if self.ue_table is None:
            import kindi.inkling2p.loader as _base
            self.ue_table = xp.asarray(_base._UE4M3)
        ids_dev = xp.ascontiguousarray(ids_dev, xp.int64)   # [::-1] slices are negative-stride!
        k = int(ids_dev.shape[0])
        y = xp.empty((k, rows), xp.float32)
        sh = k * cols * 2
        per = rows * k
        blocks = max(1, min(65535, per * 32 // 256 or 1))
        expo = self.expo[ib]
        if which == "dn":
            base, stride, arow = expo[1], self.per_exp_dn_bytes, self.alpha_dn_dev[ib]
        else:
            base, stride, arow = expo[0], self.per_exp_gu_bytes, self.alpha_gu_dev[ib]
        self._w4i((blocks,), (256,),
                  (self.host_arena, xp.int64(base), xp.int64(stride), self.ue_table, arow,
                   ids_dev, x16, y, xp.int32(cols), xp.int32(rows),
                   xp.int32(nblk_row), xp.int32(k)), shared_mem=sh)
        return y

    def w4_gemv_host(self, offs_np, alphas_np, x16, rows, cols, nblk_row):
        """w4_gemv over the pinned host arena (zero-copy file reads over PCIe)"""
        xp = self.xp
        if self._w4 is None:
            self._w4 = xp.RawModule(code=_NVFP4_SRC).get_function("w4_gemv_batch")
        if self.ue_table is None:
            import kindi.inkling2p.loader as _base
            self.ue_table = xp.asarray(_base._UE4M3)
        k = len(offs_np)
        offs = xp.asarray(offs_np)
        alphas = xp.asarray(alphas_np)
        y = xp.empty((k, rows), xp.float32)
        sh = k * cols * 2
        per = rows * k
        blocks = max(1, min(65535, per * 32 // 256 or 1))
        self._w4((blocks,), (256,),
                 (self.host_arena, offs, alphas, self.ue_table, x16, y,
                  xp.int32(cols), xp.int32(rows), xp.int32(nblk_row), xp.int32(k)),
                 shared_mem=sh)
        return y

    def _nv4_batch(self, arena, offs_np, alphas_np, out, nblk):
        """one launch: dequant len(offs) experts from the arena into out (k, nblk*64)"""
        xp = self.xp
        if self._nv4b is None:
            self._nv4b = xp.RawModule(code=_NVFP4_SRC).get_function("nvfp4_dequant_batch")
        k = len(offs_np)
        if self.ue_table is None:
            import kindi.inkling2p.loader as _base
            self.ue_table = xp.asarray(_base._UE4M3)
        offs = xp.asarray(offs_np)
        alphas = xp.asarray(alphas_np)
        per = nblk * k
        self._nv4b((int((per + 255) // 256),), (256,),
                   (arena, offs, alphas, out, xp.int64(nblk), xp.int32(k)))
        return out

    def _nv4_dequant(self, raw, alpha, nblocks, out):
        if self._nv4 is None:
            self._nv4 = self.xp.RawModule(code=_NVFP4_SRC).get_function("nvfp4_dequant")
        self._nv4(((nblocks + 255) // 256,), (256,),
                  (raw, self.xp.float32(alpha), out, self.xp.int64(nblocks)))
        return out

    def _build_arenas(self, pf, budget):
        """Device arenas for the hottest experts: NVFP4 (plane-repacked) + Q8 (raw).
        Placement authority: kindi.moe (MoESpec/Usage/plan) via inkling2_moe —
        weighted share-per-byte, min n_used card experts per layer, total
        bytes <= budget. INK2_PLACEMENT=old keeps the legacy 36/64 split for
        A/B benches."""
        if self.nat:
            return self._build_arenas_nat(pf, budget)
        xp = self.xp
        import os as _os
        kindi_plan = _os.environ.get("INK2_PLACEMENT", "kindi") == "kindi"
        if kindi_plan:
            from kindi.inkling2p import moe as km
            mspec = km.spec(self.g)              # adapter accepts GGUF or path
            for _ib in self.req4_blocks:         # requantized Q8 blocks are NVFP4-sized now
                mspec._eb[_ib] = self.per_exp_gu_bytes + self.per_exp_dn_bytes
            usage = km.usage_from_profile(pf, mspec)
            pl = km.place(mspec, usage, budget)
            tier = {t[:2]: t[2] for t in km.placement_tiers(pl)}  # {(ib,e): "card"|"host"}
            self.moe_placement = pl                # engine-visible for health/benches
            self.exec_tier = dict(tier)              # P4 invariant hook
            counts = np.array([usage.counts[ib] for ib in mspec.layers])
        else:
            counts = np.load(pf)["counts"]
        all_pairs = ((int(counts[ib, e]), ib, e)
                     for ib in range(counts.shape[0]) for e in range(counts.shape[1]))
        pairs = sorted(all_pairs if not kindi_plan
                       else (p for p in all_pairs if tier.get((p[1], p[2])) == "card"),
                       reverse=True)
        bufs = {"g40": [], "d40": [], "g8": [], "d8": []}
        q8g = (2 * 1152 * 2304 // 32) * 34   # 144 B scales are already 16 B aligned
        q8d = (2304 * 1152 // 32) * 34
        q8_budget = int(budget * 0.36)
        n4_budget = budget - q8_budget
        pg, pd = self.per_exp_gu_bytes, self.per_exp_dn_bytes

        def walk(repack):
            """card-tier (ib, e) -> arena offsets; repack=True also fills bufs from the
            GGUF mmap. The offset map alone is the cache key, so a cache hit never repacks."""
            off, run, spent = {}, {"g40": 0, "d40": 0, "g8": 0, "d8": 0}, {"40": 0, "8": 0}
            for cnt, ib, e in pairs:
                ex = self.experts[ib]
                if ex.ty == 40:
                    if not kindi_plan and spent["40"] + pg + pd > n4_budget:
                        continue
                    if repack:
                        rgu, _, _, _ = self.L.raw("blk.%d.ffn_gate_up_exps.weight" % ib)
                        rdn, _, _, _ = self.L.raw("blk.%d.ffn_down_exps.weight" % ib)
                        bufs["g40"].append(np.frombuffer(self._repack_row(
                            rgu[e * pg:(e + 1) * pg], pg // 36 // 2304, 2304), np.uint8))
                        bufs["d40"].append(np.frombuffer(self._repack_row(
                            rdn[e * pd:(e + 1) * pd], pd // 36 // 2304, 2304), np.uint8))
                    off[(ib, e)] = {"ty": 40, "g40": run["g40"], "d40": run["d40"]}
                    run["g40"] += pg
                    run["d40"] += pd
                    spent["40"] += pg + pd
                else:
                    if not kindi_plan and spent["8"] + q8g + q8d > q8_budget:
                        continue
                    if repack:
                        qgu, _, _, _ = self.L.raw("blk.%d.ffn_gate_up_exps.weight" % ib)
                        qdn, _, _, _ = self.L.raw("blk.%d.ffn_down_exps.weight" % ib)
                        raw_g, raw_d = (2 * 1152 * 2304 // 32) * 34, (2304 * 1152 // 32) * 34
                        bufs["g8"].append(np.frombuffer(self._repack_q8(qgu[e * raw_g:(e + 1) * raw_g], 2304, 2304), np.uint8))
                        bufs["d8"].append(np.frombuffer(self._repack_q8(qdn[e * raw_d:(e + 1) * raw_d], 2304, 1152), np.uint8))
                    off[(ib, e)] = {"ty": 8, "g8": run["g8"], "d8": run["d8"]}
                    run["g8"] += q8g
                    run["d8"] += q8d
                    spent["8"] += q8g + q8d
            return off

        off = walk(False)
        # INK2_ARENA_CACHE_DIR: where the arena cache lives (every rebuild reads the model, so a
        # fast volume helps); unset: ~/.kindi/arena-cache.
        from .moe import arena_cache_dir
        cache_dir = arena_cache_dir()
        flags = "%s%s%s" % ("-k" if kindi_plan else "", "-r4" if self.req4_blocks else "", "-gsq" if self.L.src_ty else "")
        cache = arena_cache_path(cache_dir, budget >> 20, flags, self.L.g.path)
        static = arena_cache_load(cache, off)
        if static is not None:
            print("arenas: cache load (%s)" % cache)
        else:
            walk(True)
            cat = lambda key: np.concatenate(bufs[key]) if bufs[key] else np.empty(0, np.uint8)  # noqa: E731
            static = (cat("g40"), cat("d40"), cat("g8"), cat("d8"))
            arena_cache_save(cache, off, static)
            n40 = sum(1 for v in off.values() if v["ty"] == 40)
            print("arenas: rebuilt %d nvfp4 + %d q8 experts, %d MiB"
                  % (n40, len(off) - n40, sum(a.nbytes for a in static) >> 20))
        g40, d40, g8, d8 = static
        self.pin_off = off
        # each arena = static experts + decode slot scratch (staged host-tier experts
        # get positive tail offsets, so the gemv kernels read them without change)
        self.slot_n = self._slot_counts(sum(a.nbytes for a in static[:2]), sum(a.nbytes for a in static[2:]))
        n4, n8 = self.slot_n
        self.arena_gu = self._dev_arena(g40, n4 * pg)
        self.arena_dn = self._dev_arena(d40, n4 * pd)
        self.arena_q8_gu = self._dev_arena(g8, n8 * q8g)
        self.arena_q8_dn = self._dev_arena(d8, n8 * q8d)
        print("arenas: %d nvfp4 + %d q8 card experts (%d MiB); decode slots %d nvfp4 + %d q8 (%d MiB)"
              % (sum(1 for v in off.values() if v["ty"] == 40), sum(1 for v in off.values() if v["ty"] == 8),
                 sum(a.nbytes for a in static) >> 20, n4, n8,
                 (n4 * (pg + pd) + n8 * (q8g + q8d)) >> 20))

    def _slot_counts(self, static4, static8):
        """(NVFP4 slots, Q8 slots) for the decode slot cache. KV is already allocated
        before this planner runs, so memGetInfo() already excludes it."""
        import os as _os
        total = self.slot_mb << 20
        if total <= 0:
            return 0, 0
        free, _ = self.xp.cuda.runtime.memGetInfo()
        room = max(0, free - static4 - static8 - (640 << 20))
        total = min(total, room)
        q8g, q8d = (2 * 1152 * 2304 // 32) * 34, (2304 * 1152 // 32) * 34
        has_q8 = any(ex.ty == 8 for ex in self.experts.values())
        n8 = min(total, int(_os.environ.get("INK2_SLOT_Q8_MB", "512")) << 20) // (q8g + q8d) if has_q8 else 0
        n4 = (total - n8 * (q8g + q8d)) // (self.per_exp_gu_bytes + self.per_exp_dn_bytes)
        print("decode slots: free %d MiB, static arenas %d MiB, budget %d MiB"
              % (free >> 20, (static4 + static8) >> 20, total >> 20))
        return n4, n8

    def _nat_classes(self):
        """Slot size classes of the native experts. A class is a pool of fixed-stride slots; layers whose
        expert (gate_up + down bytes) is within NAT_CLASS_RATIO of the class's smallest share it, with the
        class stride = the member maximum (gate_up and down separately), so the gate_up/down tables, slot_lookup
        and slot_copy stay one fixed-stride pool each (slot_copy moves only the layer's own bytes)."""
        ratio = float(os.environ.get("INK2_NAT_CLASS_RATIO", "1.15"))
        order = sorted(self.nat, key=lambda ib: (self.nat[ib]["per_g"] + self.nat[ib]["per_d"], ib))
        classes = []
        for ib in order:
            n = self.nat[ib]
            tot = n["per_g"] + n["per_d"]
            if classes and tot <= ratio * classes[-1]["min"]:
                c = classes[-1]
            else:
                c = dict(min=tot, members=[], sg=0, sd=0)
                classes.append(c)
            c["members"].append(ib)
            c["sg"], c["sd"] = max(c["sg"], n["per_g"]), max(c["sd"], n["per_d"])
        for ci, c in enumerate(classes):
            for ib in c["members"]:
                self.nat[ib]["cls"] = ci
        return classes

    def _build_arenas_nat(self, pf, budget):
        """Native experts: ONE device buffer = static card-tier experts (verbatim ggml bytes, kindi.moe
        placement) + per-size-class decode slot regions. Table offsets >= 0 index this buffer for both
        gate_up and down, so the GEMVs and slot kernels need no per-type arena."""
        xp = self.xp
        from kindi.inkling2p import moe as km
        mspec = km.spec(self.g)
        usage = km.usage_from_profile(pf, mspec)
        pl = km.place(mspec, usage, budget)
        tier = {t[:2]: t[2] for t in km.placement_tiers(pl)}
        self.moe_placement = pl
        self.exec_tier = dict(tier)
        counts = np.array([usage.counts[ib] for ib in mspec.layers])
        pairs = sorted(((int(counts[ib, e]), ib, e) for ib in self.nat for e in range(counts.shape[1])
                        if tier.get((ib, e)) == "card"), reverse=True)
        off, run = {}, 0
        for _, ib, e in pairs:
            n = self.nat[ib]
            off[(ib, e)] = {"ty": NAT_TY, "g": run, "d": run + n["per_g"]}
            run += n["per_g"] + n["per_d"]
        static_bytes = run
        classes = self._nat_classes()
        free, _ = xp.cuda.runtime.memGetInfo()
        total = min(self.slot_mb << 20, max(0, free - static_bytes - (640 << 20)))
        cur = (static_bytes + 255) & ~255
        for c in classes:
            share = int(total * len(c["members"]) / len(self.nat))
            c["n"] = share // (c["sg"] + c["sd"])
            c["bg"] = cur
            cur += c["n"] * c["sg"]
            c["bd"] = cur
            cur += c["n"] * c["sd"]
        self.nat_classes = classes
        buf = xp.empty(max(cur, 16) + 256, xp.uint8)       # + slack for the GEMVs' 16-byte row staging
        mm = np.frombuffer(self.L.mm, np.uint8)
        ds = self.g.data_start
        for _, ib, e in pairs:
            n, v = self.nat[ib], off[(ib, e)]
            for key, nm, per in (("g", "gate_up", n["per_g"]), ("d", "down", n["per_d"])):
                o = ds + self.L.where["blk.%d.ffn_%s_exps.weight" % (ib, nm)][3] + e * per
                buf[v[key]: v[key] + per] = xp.asarray(mm[o: o + per])
        self.pin_off = off
        self.arena_nat = buf
        self.slot_n = (sum(c["n"] for c in classes), 0)
        print("arenas: native %d card experts (%d MiB); decode slots %d in %d size classes (%d MiB); mean expert %.2f MB"
              % (len(off), static_bytes >> 20, self.slot_n[0], len(classes), (cur - static_bytes) >> 20,
                 np.mean([n["per_g"] + n["per_d"] for n in self.nat.values()]) / 1e6))

    def _dev_arena(self, arr, tail):
        """device buffer = host bytes + tail zeroed, filled in 64 MiB chunks so the
        static set is never duplicated in VRAM"""
        xp = self.xp
        if arr.size + tail == 0:
            return None
        buf = xp.empty(arr.size + tail, xp.uint8)
        step = 64 << 20
        for i in range(0, arr.size, step):
            chunk = arr[i:i + step]
            buf[i:i + chunk.size] = xp.asarray(chunk)
        return buf

    def _repack_host(self):
        """write NVFP4 (plane-per-row) and Q8 ([scales|int8]-per-row) expert tensors from the
        GGUF mapping (self.L.mm) into the host arena (self.L.mm_rw), same data-region offsets.
        One job per (tensor, expert) on a thread pool: numpy copies release the GIL, so the
        repack runs at memory bandwidth (serial in-place transposes took 27 s)."""
        from concurrent.futures import ThreadPoolExecutor
        if self.hostcap is not None:                     # the capped tier copies only its residents (_init_tables)
            return
        # Loader tensor offsets are relative to the GGUF data start (Loader.raw reads
        # mm[data_start + off]); index both mappings the same way.
        src = np.frombuffer(self.L.mm, np.uint8)[self.g.data_start:]
        compact = getattr(self, "_compact", None)        # tensor -> (gguf off, arena off, size)
        buf = np.frombuffer(self.L.mm_rw, np.uint8)
        if not compact:                                  # legacy layout: arena = data region
            buf = buf[self.g.data_start:]
        jobs = []
        for ib in range(self.s.loop.n_stored):
            ty = self.experts[ib].ty
            for which in (0, 1):
                name = "blk.%d.ffn_%s_exps.weight" % (ib, "gate_up" if which == 0 else "down")
                _, ne, _, off = self.L.where[name]
                if ty == NAT_TY:                         # verbatim ggml bytes, one job per expert
                    per = self.nat[ib]["per_g" if which == 0 else "per_d"]
                    dst = compact[name][1] if compact else off
                    jobs += [(NAT_TY, off + e * per, dst + e * per, per, 0, src) for e in range(ne[2] if len(ne) > 2 else 128)]
                    continue
                cols, rows, n_exp = ne[0], ne[1], ne[2] if len(ne) > 2 else 128
                nblk = cols // (64 if ty == 40 else 32)
                per = rows * nblk * (36 if ty == 40 else 34)
                dst = compact[name][1] if compact else off
                ov = (getattr(self.L, "override", None) or {}).get(name)
                if ov is not None:                       # requantized: offsets are into the override array
                    jobs += [(ty, e * per, dst + e * per, rows, nblk, ov) for e in range(n_exp)]
                else:
                    jobs += [(ty, off + e * per, dst + e * per, rows, nblk, src) for e in range(n_exp)]

        def run(job):
            ty, o, od, rows, nblk, src = job
            if ty == NAT_TY:      # rows = bytes
                buf[od: od + rows] = src[o: o + rows]
            elif ty == 40:          # (rows, nblk, 9 words) -> (rows, 9 planes, nblk), as uint32
                n = rows * nblk * 36
                a = src[o: o + n].view(np.uint32).reshape(rows, nblk, 9)
                np.copyto(buf[od: od + n].view(np.uint32).reshape(rows, 9, nblk), a.transpose(0, 2, 1))
            else:                 # raw Q8 blocks [f16 scale | 32 int8] -> [nblk scales | nblk*32 int8]
                n = rows * nblk * 34
                a = src[o: o + n].view(np.uint16).reshape(rows, nblk, 17)
                d = buf[od: od + n].view(np.uint16).reshape(rows, nblk * 17)
                np.copyto(d[:, :nblk], a[:, :, 0])
                np.copyto(d[:, nblk:].reshape(rows, nblk, 16), a[:, :, 1:])

        import mmap as _mmd
        with ThreadPoolExecutor(int(os.environ.get("INK2_REPACK_THREADS", "12"))) as ex:
            # a block's tensors at a time, dropping the GGUF pages the copy mapped after each one: the load's peak RSS was
            # arena + the whole 9 GB file (19 GB); now arena + one block
            per_blk = max(1, len(jobs) // max(1, self.s.loop.n_stored))
            for i in range(0, len(jobs), per_blk):
                list(ex.map(run, jobs[i:i + per_blk]))
                try:
                    self.L.mm.madvise(_mmd.MADV_DONTNEED)
                except (AttributeError, OSError, ValueError):
                    pass
        try:                       # drop the read-only GGUF pages from this process's mappings
            import mmap as _mm      # (they stay in the page cache; later reads refault)
            self.L.mm.madvise(_mm.MADV_DONTNEED)
        except (AttributeError, OSError, ValueError):
            pass

    def release_gguf_pages(self):
        """Drop the GGUF's pages from this process's mapping and from the page cache. After load the expert bytes live in the
        host arena (or are read with O_DIRECT under INK2_HOST_RAM_MB) and the dense weights, head and embedding are on the card, so
        the 9 GB of page cache the repack filled is dead weight on a RAM-tight host; a later read just refaults from disk.
        Returns the bytes of the file still resident (mincore), or None if unknown."""
        import mmap as _mm
        try:
            self.L.mm.madvise(_mm.MADV_DONTNEED)
        except (AttributeError, OSError, ValueError):
            pass
        try:
            fd = os.open(self.g.path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except OSError:
            pass

    def _init_tables(self):
        """offset/alpha tables: >=0 device arena offset; <0 host file offset (-o-1)."""
        xp = self.xp
        ns = self.s.loop.n_stored
        tg = np.zeros((ns, 128), np.int64)
        td = np.zeros((ns, 128), np.int64)
        ag = np.ones((ns, 128), np.float32)
        ad = np.ones((ns, 128), np.float32)
        q8g = np.zeros((ns, 128), np.int64)
        q8d = np.zeros((ns, 128), np.int64)
        for ib in range(ns):
            expo = self.expo[ib]
            for e in range(128):
                pg_, pd_ = ((self.nat[ib]["per_g"], self.nat[ib]["per_d"]) if ib in self.nat
                            else (self.per_exp_gu_bytes, self.per_exp_dn_bytes))
                tg[ib, e] = -(expo[0] + e * pg_) - 1
                td[ib, e] = -(expo[1] + e * pd_) - 1
                q8g[ib, e] = -(expo[0] + e * ((2 * 1152 * 2304 // 32) * 34)) - 1
                q8d[ib, e] = -(expo[1] + e * ((2304 * 1152 // 32) * 34)) - 1
            if ib in self.alpha_gu:
                ag[ib] = self.alpha_gu[ib]
                ad[ib] = self.alpha_dn[ib]
        for (ib, e), v in self.pin_off.items():
            if v["ty"] == NAT_TY:
                tg[ib, e] = v["g"]
                td[ib, e] = v["d"]
            elif v["ty"] == 40:
                tg[ib, e] = v["g40"]
                td[ib, e] = v["d40"]
            else:
                q8g[ib, e] = v["g8"]
                q8d[ib, e] = v["d8"]
        if self.hostcap is not None:
            self.hostcap.install(tg, td)
        self.off_tbl_gu = xp.asarray(tg)
        self.off_tbl_dn = xp.asarray(td)
        self.alpha_tbl_gu = xp.asarray(ag)
        self.alpha_tbl_dn = xp.asarray(ad)
        self.off_tbl_q8_gu = xp.asarray(q8g)
        self.off_tbl_q8_dn = xp.asarray(q8d)

    def _load_placement(self, pf, budget):
        """Rank (block, expert) by measured picks; pin the hottest fp16 pairs (gu+dn)
        into the device cache until the budget. Pinned keys are marked unevictable
        (ex_seen huge); streaming misses fill the remaining cache budget."""
        import collections
        d = np.load(pf)
        counts = d["counts"]
        pairs = []
        for ib in range(counts.shape[0]):
            for e in range(counts.shape[1]):
                pairs.append((int(counts[ib, e]), ib, e))
        pairs.sort(reverse=True)
        xp = self.xp
        per_pair = self.experts[0].c_gu[0].nbytes + self.experts[0].c_dn[0].nbytes
        n_pin = budget // per_pair
        if not isinstance(self.dev_ex, collections.OrderedDict):
            self.dev_ex = collections.OrderedDict(self.dev_ex)
        for cnt, ib, e in pairs[:n_pin]:
            for which in ("gu", "dn"):
                k = (ib, e, which)
                arr = xp.asarray(self.experts[ib].dequant16(e, which))
                self.dev_ex[k] = arr
                self.dev_ex_bytes += arr.nbytes
                self.ex_seen[k] = 1 << 30
        cover = float(sum(c for c, _, _ in pairs[:n_pin])) / max(1, sum(c for c, _, _ in pairs))
        print("placement: pinned %d experts (%d MiB), pick coverage %.1f%%"
              % (n_pin, self.dev_ex_bytes >> 20, 100 * cover))

    def reset_slot(self, slot=0):
        """Zero one conversation's cross-token state without touching other slots."""
        xp = self.xp
        if xp is not np:
            self._zero_kv(slot)
        elif hasattr(self, "bk"):
            self.bk[slot].fill(0); self.bv[slot].fill(0)
        else:
            for k, v in zip(self.k, self.v):
                k.fill(0); v.fill(0)
        groups = ((self.bkconv, self.bvconv, self.bpconv, self.bmconv)
                  if hasattr(self, "bkconv") else
                  (self.kconv, self.vconv, self.pconv, self.mconv))
        for arrays in groups:
            for a in arrays:
                a[slot].fill(0) if hasattr(self, "bkconv") else a.fill(0)
        if hasattr(self, "bpos_dev"):
            self.bpos_dev[slot] = 0
        if slot == 0:
            self.pos = 0
            if hasattr(self, "gpos"):
                self.gpos = 0
                self.pos_dev[0] = 0

    def _position(self, slot=0):
        """Host authority for a slot; captured graph slot 0 advances ``gpos``."""
        if slot == 0 and hasattr(self, "gpos"):
            return int(self.gpos)
        if hasattr(self, "bpos_dev"):
            return int(self.bpos_dev[slot])
        return int(getattr(self, "pos", 0))

    def _put(self, dst, src, xp):
        """Copy state without CuPy's pinned-UVA-incompatible ``ndarray.set``."""
        if xp is np:
            np.copyto(dst, src)
            return
        if isinstance(src, np.ndarray):
            src = xp.asarray(src)
        nbytes = int(dst.nbytes)
        if nbytes % 16:
            raise ValueError("state copy destination must be 16-byte aligned")
        if getattr(self, "_kcopy", None) is None:
            self._kcopy = xp.RawModule(code=_NVFP4_SRC).get_function("copy_bytes16")
        self._kcopy((int((nbytes // 16 + 255) // 256),), (256,),
                    (src, dst, xp.int64(nbytes // 16)))

    def _set_position(self, p, slot=0):
        if hasattr(self, "bpos_dev"):
            self.bpos_dev[slot] = p
        if slot == 0:
            self.pos = p
            if hasattr(self, "gpos"):
                self.gpos = p
            if hasattr(self, "pos_dev"):
                self.pos_dev[0] = p

    def _conv_checkpoint(self):
        return tuple(tuple(a.copy() for a in getattr(self, key))
                     for key in ("kconv", "vconv", "pconv", "mconv"))

    def _restore_conv(self, checkpoint):
        for key, states in zip(("kconv", "vconv", "pconv", "mconv"), checkpoint):
            for dst, src in zip(getattr(self, key), states):
                self._put(dst, src, self.xp)

    def _require_verify(self, txn):
        if (not isinstance(txn, VerifyTransaction) or txn.finished or
                self._active_verify is not txn):
            raise RuntimeError("verify transaction is not active")
        return txn

    def copy_slot(self, dst, src):
        """Device/host-to-device copy of one slot's live state (no graph recapture)."""
        xp = self.xp
        p = self._position(src)
        for il, cap in enumerate(self.kv_caps):
            n = min(p + 1, cap)
            self.bk[il][dst, :n] = self.bk[il][src, :n]
            self.bv[il][dst, :n] = self.bv[il][src, :n]
        for arrays in (self.bkconv, self.bvconv, self.bpconv, self.bmconv):
            for a in arrays:
                a[dst] = a[src]
        self.bpos_dev[dst] = p

    def snapshot(self, slot=0):
        """Host copy of the complete cross-token state at the current position.

        KV stores only live rows: global layers need [0, pos], SWA layers need the
        whole physical ring once it has wrapped. Expert caches are model-level and
        deliberately shared, so they are not part of a conversation snapshot.
        """
        xp = self.xp
        p = self._position(slot)

        def host(a):
            return np.array(xp.asnumpy(a) if xp is not np else a, copy=True)

        rows = [min(p + 1, cap) for cap in self.kv_caps]
        ks = [a[slot] for a in self.bk] if hasattr(self, "bk") else self.k
        vs = [a[slot] for a in self.bv] if hasattr(self, "bv") else self.v
        cs = {key: [a[slot] for a in getattr(self, "b" + key)] if hasattr(self, "b" + key)
              else getattr(self, key)
              for key in ("kconv", "vconv", "pconv", "mconv")}
        st = {"pos": p, "slot": slot, "kv_format": self.kv_format,
              "k": [host(a[:n]) for a, n in zip(ks, rows)],
              "v": [host(a[:n]) for a, n in zip(vs, rows)],
              "kconv": [host(a) for a in cs["kconv"]],
              "vconv": [host(a) for a in cs["vconv"]],
              "pconv": [host(a) for a in cs["pconv"]],
              "mconv": [host(a) for a in cs["mconv"]],
              "logits": host(self.logits_buf) if slot == 0 and hasattr(self, "logits_buf") else None}
        st["nbytes"] = sum(a.nbytes for key in ("k", "v", "kconv", "vconv", "pconv", "mconv")
                           for a in st[key]) + (st["logits"].nbytes if st["logits"] is not None else 0)
        return st

    def restore(self, st, slot=None):
        """Restore a snapshot in place; captured graphs keep the same pointers."""
        xp = self.xp
        slot = int(st.get("slot", 0)) if slot is None else int(slot)
        p = int(st["pos"])
        # states saved before the KV format was versioned are f16; never reinterpret bytes across formats
        if st.get("kv_format", "f16") != self.kv_format:
            raise ValueError("snapshot KV format %r does not match the engine's %r (INK2_KV)"
                             % (st.get("kv_format", "f16"), self.kv_format))

        def put(dst, src):
            # self._put, not ndarray.set: pinned-UVA KV views take a broken copy
            # path through .set (the engine's own _put documents this); before this,
            # a restored conversation replayed differently from the state it parked
            self._put(dst, src, xp)

        ks = [a[slot] for a in self.bk] if hasattr(self, "bk") else self.k
        vs = [a[slot] for a in self.bv] if hasattr(self, "bv") else self.v
        for dst, src in zip(ks, st["k"]):
            put(dst[:len(src)], src)
        for dst, src in zip(vs, st["v"]):
            put(dst[:len(src)], src)
        for key in ("kconv", "vconv", "pconv", "mconv"):
            arrays = getattr(self, "b" + key) if hasattr(self, "b" + key) else getattr(self, key)
            for dst, src in zip(arrays, st[key]):
                put(dst[slot] if hasattr(self, "b" + key) else dst, src)
        if hasattr(self, "bpos_dev"):
            self.bpos_dev[slot] = p
        if slot == 0:
            self.pos = p
            if hasattr(self, "gpos"):
                self.gpos = p
            if hasattr(self, "pos_dev"):
                self.pos_dev[0] = p
            if st.get("logits") is not None and hasattr(self, "logits_buf"):
                put(self.logits_buf, st["logits"])

    @property
    def ctx(self):
        return self.max_ctx

    def reset(self):
        """zero slot 0's decode state (KV, convs, pos) — weights and arenas stay"""
        self.reset_slot(0)

    def embed(self, tok):
        xp = self.xp
        n_emb = self.s.n_embd
        row0 = (int(tok) * n_emb) // 32
        if getattr(self, "_emb_host", None) is not None:
            b = np.ascontiguousarray(self._emb_host[row0: row0 + n_emb // 32])
        else:
            row = self.emb_q8[row0: row0 + n_emb // 32]
            b = np.ascontiguousarray(xp.asnumpy(row) if xp is not np else row)
        d = b[:, :2].view(np.float16).reshape(-1).astype(np.float32)     # (72,)
        q = b[:, 2:].view(np.int8).astype(np.float32)                   # (72, 32)
        h = xp.asarray((q * d[:, None]).reshape(1, n_emb))              # (1, 2304)
        return rms(h.astype(np.float32), self.eps, self.emb_norm)

    def conv1d(self, state, w, x):
        """depthwise causal conv k4 on one token: state (3, C) + w (C, 4) -> out (C,)"""
        buf = self.xp.concatenate([state, x[None, :]], 0)               # (4, C)
        out = (buf[None] * w.T).sum(0).sum(0) if w.ndim == 2 else None
        # state update to last 3 rows
        return out, buf[1:]

    def attention(self, il, h, block_in, k_in=None, v_in=None):
        """one logical layer's attention. h: (2304,) mixed input."""
        s, xp = self.s, self.xp
        ib = s.loop.logical_to_stored(il)
        W = self.W[ib]
        full = (il % 6 == 5)                                            # full-attn layers 5,11,17,23(logical)
        nh, nkv, hd = self.nh, self.nkv, self.hd
        xq, xk, xv = self._attn_streams(il, h, k_in, v_in)
        h = xq                                   # rel bias / gate / sink read the query stream
        xq16 = xq.astype(xp.float16)
        q = self._gemv(W["attn_q"], xq16, nh * hd).reshape(nh, hd)
        if "attn_q_clip" in W:                                          # ScaledL2Clip: scale then clip
            q = q * W["attn_q_clip"].reshape(nh, hd)
        q = self._l2c_k(q, s.qk_clip)
        if full:
            # _verify_body parity: the captured graph bakes position 0's log scale
            # (build_graph's documented approximation); a verify row must see the
            # logits the graph path would produce, so the body asks for that
            # convention here.
            pos = 0 if getattr(self, "_graph_logscale", False) else self.pos
            q = log_scale(q, pos, s.log_scale_alpha, s.log_scale_floor)
        kk = self._gemv(W["attn_k"], xk.astype(xp.float16), nkv * hd).reshape(nkv, hd)
        vv = self._gemv(W["attn_v"], xv.astype(xp.float16), nkv * hd).reshape(nkv, hd)
        if full:
            # dynamic conv: static per-channel taps + per-token taps from the normed
            # input (shared within each KV head), then (out + x) / sqrt(2k+1)
            kc, self.kconv[il] = self._dynconv(self.kconv[il], W["attn_k_conv"],
                                               W["attn_k_conv_proj"], xk, kk)
            vc, self.vconv[il] = self._dynconv(self.vconv[il], W["attn_v_conv"],
                                               W["attn_v_conv_proj"], xv, vv)
        else:
            kc, self.kconv[il] = self._dwconv(self.kconv[il], W["attn_k_conv"], kk.flatten())
            vc, self.vconv[il] = self._dwconv(self.vconv[il], W["attn_v_conv"], vv.flatten())
        kc = self._l2c_k(kc.reshape(nkv, hd), s.qk_clip)
        vc = self._rms_k(vc.reshape(nkv, hd))
        self._store_eager_kv(il, kc, vc)
        # K/V are (cap, nkv, hd); slots map logical positions into the ring.
        window = 1024 if not full else self.pos + 1
        lo = max(0, self.pos + 1 - window)
        cap = self.kv_caps[il]
        slots = xp.arange(lo, self.pos + 1) % cap
        K, V = self._kv_f32(il, slots)
        Kx = xp.repeat(K, self.rep, axis=1)                             # (T, nh, hd)
        Vx = xp.repeat(V, self.rep, axis=1)
        att = xp.einsum("hd,thd->th", q, Kx) * (hd ** -0.5)
        # content-dependent relative bias (driven by the query stream)
        rel = self._gemv(W["attn_rel"], h.astype(xp.float16), nh * s.n_relative).reshape(nh, s.n_relative)
        if "attn_rel_clip" in W:
            rel = rel * W["attn_rel_clip"].reshape(nh, s.n_relative)
        rel = self._l2c_k(rel, s.rel_clip)
        if full:
            rel = log_scale(rel, 0 if getattr(self, "_graph_logscale", False) else self.pos,
                            s.log_scale_alpha, s.log_scale_floor)
        extent = 1024 if not full else s.relative_extent
        rb = W["attn_rel_bias"]                                        # (extent, 16) fp16
        rel16 = rel.astype(xp.float16)
        prof32 = xp.empty((nh, extent), xp.float32)
        self._rel_profile(rb, rel16, prof32, extent, nh)               # (nh, extent)
        dist = self.pos - xp.arange(lo, self.pos + 1)
        valid = (dist >= 0) & (dist < (1024 if not full else s.relative_extent))
        d = xp.clip(dist, 0, (1024 if not full else s.relative_extent) - 1)
        prof = prof32
        bias = prof[xp.arange(nh)[:, None], d[None, :]] * valid[None, :]
        att = att.T + bias                                    # (nh, T)
        # sink: one extra zero-value logit per head absorbing probability mass
        sink = self._gemv(W["attn_sink_proj"], h.astype(xp.float16), nh)     # (nh,)
        comb = xp.concatenate([att, sink[:, None]], 1)         # (nh, T+1)
        p = xp.exp(comb - comb.max(1, keepdims=True))
        p = p / p.sum(1, keepdims=True)
        o = xp.einsum("ht,thd->hd", p[:, :-1], Vx)
        gate = 1.0 / (1.0 + xp.exp(-self._gemv(W["attn_gate"], h.astype(xp.float16), nh * hd)))   # sigmoid gate
        o = (o.reshape(-1) * gate)
        out = self._gemv(W["attn_output"], o.astype(xp.float16), self.s.n_embd)
        return out

    def _dynconv(self, state, w_static, w_proj, dyn_in, x):
        """Inkling2DynamicShortConvolution (decode, one token)."""
        xp = self.xp
        nkv, hd = x.shape
        dyn = self._gemv(w_proj, dyn_in.astype(xp.float16), nkv * 4).reshape(nkv, 4)
        # taps (C, 4), oldest first like the window; the per-token tap ``lag`` weights the token
        # ``lag`` steps back, so it enters reversed
        st = w_static.reshape(nkv, hd, 4) + dyn[:, None, ::-1]
        # the history is (3, C): three rows of channels, oldest first
        buf = xp.concatenate([state.T.reshape(nkv, hd, 3), x[..., None]], -1)   # (nkv, hd, 4)
        out = (buf * st).sum(-1)
        out = (out + x) / (2 * self.s.l_cache + 1) ** 0.5
        state.reshape(-1)[...] = buf[..., 1:].transpose(2, 0, 1).reshape(-1)   # in place, see _dwconv
        return out.flatten(), state

    def _dwconv(self, state, w, x):
        """Inkling2LoopShortConvolution, one token: (conv(x) + x) / sqrt(5) over the three
        inputs in ``state`` (3, C) and ``x``; taps ``w`` (C, 4), oldest first. The state buffer is
        updated in place: eager steps and both graphs must share one persistent
        buffer per layer (returning a new array left each graph with its own copy,
        so reset() and the other graph's writes never reached it)."""
        xp = self.xp
        if xp is not np:
            if self._kdw is None:
                self._kdw = xp.RawModule(code=_NVFP4_SRC).get_function("dwconv_fused")
            C = int(x.size)
            out = xp.empty(C, xp.float32)
            self._kdw((int((C + 255) // 256),), (256,),
                      (state, w, x, out, xp.int32(C),
                       xp.int32(1 if w.dtype == xp.float16 else 0)))
            return out, state
        buf = xp.concatenate([state, x[None, :]], 0)               # (4, C)
        out = ((w * buf.T).sum(1) + x) / (self.s.l_cache + 1) ** 0.5   # (C,): (conv + x) / sqrt(k + 1)
        state[...] = buf[1:]                                            # capture-safe D2D
        return out, state

    def _dev_ex_put(self, k, arr):
        import collections
        if not isinstance(self.dev_ex, collections.OrderedDict):
            self.dev_ex = collections.OrderedDict(self.dev_ex)
        sz = arr.nbytes
        while self.dev_ex and self.dev_ex_bytes + sz > self.dev_ex_budget:
            # 2nd-chance: entries already hit once survive one eviction sweep
            ok, victim = None, None
            for kk, vv in self.dev_ex.items():
                if self.ex_seen.get(kk, 0) == 0:
                    victim = kk
                    break
                if ok is None:
                    ok = kk
            kk = victim if victim is not None else ok
            old = self.dev_ex.pop(kk)
            self.dev_ex_bytes -= old.nbytes
            self.ex_seen.pop(kk, None)
        if self.dev_ex_bytes + sz <= self.dev_ex_budget:
            self.dev_ex[k] = arr
            self.dev_ex_bytes += sz

    def _expert(self, ib, e, which):
        """device-resident fp16 expert rows via LRU; only true misses cross PCIe."""
        k = (ib, e, which)
        hit = self.dev_ex.get(k)
        if hit is None:
            hit = self.xp.asarray(self.experts[ib].dequant16(e, which))
            self.ex_miss += 1
            self._dev_ex_put(k, hit)
        else:
            self.ex_hit += 1
            self.ex_seen[k] = self.ex_seen.get(k, 0) + 1
            self.dev_ex.move_to_end(k)
        return hit

    def _rows(self, ib, e, which):
        """fp16 rows for expert e: pinned NVFP4 -> dequant kernel; else LRU/stream."""
        pin = self.pinned.get((ib, e))
        if pin is not None:
            raw_gu, raw_dn, a_gu, a_dn, n_gu, n_dn = pin
            if which == "gu":
                raw, a, n = raw_gu, a_gu, n_gu
            else:
                raw, a, n = raw_dn, a_dn, n_dn
            out = self._scr.get(which)
            if out is None or out.size < n:
                out = self._scr[which] = self.xp.empty(
                    2 * self.s.n_ff_exp * self.s.n_embd, self.xp.float16)
            flat = self._nv4_dequant(raw, a, n // 64, out[:n])
            if which == "gu":
                return flat.reshape(-1, self.s.n_embd)          # (2ff, embd)
            return flat.reshape(self.s.n_embd, -1)              # (embd, ff)
        return self._expert(ib, e, which)

    def moe(self, ib, h):
        """Per-expert resident GEMVs, no stack assembly: hits cost one gemv each."""
        s, xp = self.s, self.xp
        W = self.W[ib]
        top, wts = self._route(ib, h)
        if self.profile:
            for e in xp.asnumpy(top):
                self.pick_counts[ib, int(e)] += 1
        h16 = h.astype(xp.float16)
        fast = self.host_registered
        q8 = fast and self.experts[ib].ty == 8
        nat = fast and ib in self.nat
        ids = None if fast else [int(t) for t in xp.asnumpy(top)]
        # batched pinned dequant: one launch per tensor kind per moe call
        if fast:
            ids_dev = xp.ascontiguousarray(top, xp.int64)
            if wts.dtype != xp.float32:
                wts = wts.astype(xp.float32)
            overlap = self.slot_on and getattr(self, "copy_overlap", False) and not nat and \
                self.slot_pools.get(self._pool_key(ib), {}).get("n", 0) > 0
            if self.slot_on:
                self._slot_stage(ib, ids_dev, wts, copy=not overlap)   # contribution-weighted promotion
            join = None
            if self.cpu_ex is not None and not q8 and not nat:
                ids_dev, join = self._cpu_dispatch(ib, ids_dev, wts, h16)
            x16 = xp.repeat(h16[None, :], s.n_exp_used, 0)
            gemv = self.nat_gemv_tbl if nat else (self.q8_gemv_tbl if q8 else self.w4_gemv_tbl)

            def experts(ids):
                y = gemv(ids, x16, rows=2 * s.n_ff_exp, cols=s.n_embd,
                         nblk_row=None if q8 or nat else s.n_embd // 64, ib=ib, which="gu")
                return gemv(ids, self._swiglu(y, s.n_exp_used), rows=s.n_embd, cols=s.n_ff_exp,
                            nblk_row=None if q8 or nat else s.n_ff_exp // 64, ib=ib, which="dn")
            if overlap:
                yd = self._overlapped_experts(ib, ids_dev, wts, experts)
            else:
                yd = experts(ids_dev)
            out = (yd * wts[:, None]).sum(0)
            if join is not None:
                xp.cuda.get_current_stream().wait_event(join)
                out = out + self.cpu_ex.buf.y_dev
            return out * s.exp_scale
        pj = [j for j, e in enumerate(ids) if (ib, e) in self.pinned]
        pj_pos = {j: i for i, j in enumerate(pj)}
        pin_y_gu = None
        if pj:
            offs = np.array([self.pin_off[(ib, ids[j])] for j in pj], np.int64)
            a_gu = np.array([self.pinned[(ib, ids[j])][0] for j in pj], np.float32)
            a_dn = np.array([self.pinned[(ib, ids[j])][1] for j in pj], np.float32)
            k = len(pj)
            # fused: gu gemv with the shared input, one launch
            x16 = xp.repeat(h16[None, :], k, 0)      # contiguous (k, embd) for the kernel
            pin_y_gu = self.w4_gemv(self.arena_gu, offs, a_gu, x16,
                                    rows=2 * s.n_ff_exp, cols=s.n_embd,
                                    nblk_row=s.n_embd // 64)       # (k, 2ff)
            self._pin_dn_args = (offs // self.per_exp_gu_bytes * self.per_exp_dn_bytes,
                                 a_dn, k)
        wts_h = xp.asnumpy(wts).tolist()                 # one sync
        # fused gu gemv results; misses computed per row on the fp16 path
        need_row = [r for r in range(s.n_exp_used) if r not in pj_pos]
        row_gu = {}
        miss_y = None
        if need_row and self.host_registered:
            hoffs = np.array([self.expo[ib][0] + ids[r] * self.per_exp_gu_bytes
                              for r in need_row], np.int64)
            ha = np.array([self.alpha_gu[ib][ids[r]] for r in need_row], np.float32)
            hx = xp.repeat(h16[None, :], len(need_row), 0)
            miss_y = self.w4_gemv_host(hoffs, ha, hx, rows=2 * s.n_ff_exp,
                                       cols=s.n_embd, nblk_row=s.n_embd // 64)
        for r in need_row:
            if miss_y is not None:
                row_gu[r] = miss_y[need_row.index(r)]
            else:
                gu = self._rows(ib, ids[r], "gu")
                row_gu[r] = (gu @ h16).astype(xp.float32)
        # activations for ALL rows (pinned from the fused result)
        acts = xp.empty((s.n_exp_used, s.n_ff_exp), xp.float32)
        for r in range(s.n_exp_used):
            if r in pj_pos:
                x = pin_y_gu[pj_pos[r]]
            else:
                x = row_gu[r]
            gate, up = x[: s.n_ff_exp], x[s.n_ff_exp:]
            acts[r] = (s.mlp_gate_softcap * xp.tanh(gate / s.mlp_gate_softcap) * (1.0 / (1.0 + xp.exp(-gate)))
                       * s.mlp_up_softcap * xp.tanh(up / s.mlp_up_softcap))
        # dn: fused gemv per expert with its OWN activation (one launch, x = acts)
        outs = xp.zeros((s.n_exp_used, s.n_embd), xp.float32)
        if pj:
            dn_offs, a_dn, k = self._pin_dn_args
            y = self.w4_gemv(self.arena_dn, dn_offs, a_dn,
                             acts[[j for j in pj]].astype(xp.float16),
                             rows=s.n_embd, cols=s.n_ff_exp,
                             nblk_row=s.n_ff_exp // 64)              # (k, embd)
            for i2, j in enumerate(pj):
                outs[j] += y[i2] * wts_h[j]
        if need_row and self.host_registered:
            hoffs_dn = np.array([self.expo[ib][1] + ids[r] * self.per_exp_dn_bytes
                                 for r in need_row], np.int64)
            ha_dn = np.array([self.alpha_dn[ib][ids[r]] for r in need_row], np.float32)
            hy = self.w4_gemv_host(hoffs_dn, ha_dn,
                                   acts[need_row].astype(xp.float16),
                                   rows=s.n_embd, cols=s.n_ff_exp,
                                   nblk_row=s.n_ff_exp // 64)
            for i2, r in enumerate(need_row):
                outs[r] += hy[i2] * wts_h[r]
        else:
            for r in need_row:
                dn = self._rows(ib, ids[r], "dn")
                outs[r] += (dn @ acts[r].astype(xp.float16)).astype(xp.float32) * wts_h[r]
        return outs.sum(0) * s.exp_scale

    def _res_attn(self, stack_list, partial, q):
        """Inkling2BlockAttentionResidual: learned query (or queries) over RMS'd block states.

        Returns one answer row per query: (queries, n_embd). Full-attention layers use three
        queries (separate query, key and value inputs); the output and MLP mixes use one.
        """
        xp = self.xp
        rows = stack_list + [partial]
        if len(rows) > 9:
            raise ValueError("res_attn_q0 holds at most 9 block rows, got %d" % len(rows))
        if xp is not np:                                # res_attn_q0, one launch per query
            if self._kres is None:
                self._kres = xp.RawModule(code=_NVFP4_SRC).get_function("res_attn_q0")
            q = xp.asarray(q, xp.float32)
            if q.ndim == 1:
                q = q[None, :]
            out = xp.empty((q.shape[0], self.s.n_embd), xp.float32)
            ptrs = [int(r.data.ptr) for r in rows] + [0] * (9 - len(rows))
            if self.decode_small and q.flags.c_contiguous:      # one launch, a block per query (same body per block: bitwise)
                kres = self._kres
                if self.decode_resv2:
                    if self._kres2 is None:
                        self._kres2 = xp.RawModule(code=_NVFP4_SRC).get_function("res_attn_q0_v2")
                    kres = self._kres2
                kres((int(q.shape[0]),), (1024,), tuple(ptrs) + (xp.int32(len(rows)), q,
                                                                      xp.float32(self.eps), out,
                                                                      xp.int32(self.s.n_embd)))
                return out
            for i in range(q.shape[0]):
                self._kres((1,), (1024,), tuple(ptrs) + (xp.int32(len(rows)), q[i],
                                                        xp.float32(self.eps), out[i],
                                                        xp.int32(self.s.n_embd)))
            return out
        stack = xp.empty((len(rows), rows[0].shape[0]), rows[0].dtype)
        for _i, _r in enumerate(rows):
            stack[_i] = _r                                             # D2D, capture-safe
        stack = stack * ((stack * stack).mean(-1, keepdims=True) + self.eps) ** -0.5
        st16 = stack.astype(xp.float16)
        q2 = q if q.ndim == 2 else q[None, :]
        cols = []
        for qi in range(q2.shape[0]):                                  # one gemv per query
            cols.append(self._gemv(st16, q2[qi].astype(xp.float16), st16.shape[0]))
        scores = xp.stack(cols, 1)                                     # (rows, nq)
        sc = self.s.n_embd ** -0.5
        p = xp.exp((scores - scores.max(0, keepdims=True)) * sc)
        p = p / p.sum(0, keepdims=True)
        return p.T @ stack                                             # (queries, 2304)

    def _gate_merge(self, h, m, ib, stream):
        """Inkling2LoopMessageGate: (1 - tanh(forget)) * h + tanh(gain) * m.

        The CuPy kernels read the weights, the normed inputs and the rank-64 gate state in
        FP16; the official module keeps them FP32.
        """
        E = self.LOOP.get(ib)
        if E is None or m is None:
            return h
        xp = self.xp
        if xp is not np:                                # gate_gh + parallel gate_apply
            if self._kgm is None:
                mod = xp.RawModule(code=_NVFP4_SRC)
                self._kgm = (mod.get_function("gate_gh"), mod.get_function("gate_apply"))
                self._kgh_buf = xp.empty(64, xp.float16)
            E16 = self.LOOP16[ib]
            out = xp.empty_like(h)
            d = self.s.n_embd
            self._kgm[0]((8,), (256,), (h, m, E16[stream + "_down"],
                                       xp.float32(self.eps), self._kgh_buf, xp.int32(d)))
            self._kgm[1]((int((d + 255) // 256),), (256,),
                         (h, m, self._kgh_buf, E16[stream + "_forget"],
                          E16[stream + "_gain"], out, xp.int32(d)))
            return out
        gh16 = xp.concatenate([self._rms_k(h), self._rms_k(m)], -1).astype(xp.float16)
        gh = self._gemv(E[stream + "_down"].astype(xp.float16), gh16, 64)
        forget = xp.tanh(self._gemv(E[stream + "_forget"].astype(xp.float16), gh.astype(xp.float16), 2304))
        gain = xp.tanh(self._gemv(E[stream + "_gain"].astype(xp.float16), gh.astype(xp.float16), 2304))
        return (1.0 - forget) * h + gain * m

    def _gate_merge3(self, ins, msgs, ib, streams):
        """The visit's three message gates (streams ("k", "v", "attn") of inputs ins, messages msgs) in two launches instead of six; each output
        is bitwise the single-stream _gate_merge output."""
        xp = self.xp
        E = self.LOOP.get(ib)
        if E is None or any(m is None for m in msgs) or xp is np:
            return [self._gate_merge(h, m, ib, st) for h, m, st in zip(ins, msgs, streams)]
        if self._kgm3 is None:
            mod = xp.RawModule(code=_NVFP4_SRC)
            self._kgm3 = (mod.get_function("gate_gh3"), mod.get_function("gate_apply3"))
            self._kgh3_buf = xp.empty(3 * 64, xp.float16)
        E16 = self.LOOP16[ib]
        d = self.s.n_embd
        outs = [xp.empty_like(h) for h in ins]
        a = []
        for h, m, st in zip(ins, msgs, streams):
            a += [h, m, E16[st + "_down"]]
        self._kgm3[0]((8, 3), (256,), tuple(a) + (xp.float32(self.eps), self._kgh3_buf, xp.int32(d)))
        a = []
        for h, m, st, o in zip(ins, msgs, streams, outs):
            a += [h, m, E16[st + "_forget"], E16[st + "_gain"], o]
        self._kgm3[1]((int((d + 255) // 256), 3), (256,), tuple(a) + (self._kgh3_buf, xp.int32(d)))
        return outs

    def _attn_streams(self, il, q_in, k_in=None, v_in=None):
        """The layer's attention inputs, normed (Inkling2LoopDecoderLayer.forward).

        Sliding layers run one ``input_layernorm``, full-attention layers one per stream. A
        ``k_in``/``v_in`` of None shares the query's input: without messages the three streams
        are one, with messages each is its own gated input.
        """
        W = self.W[self.s.loop.logical_to_stored(il)]
        if il % RESIDUAL_BLOCK == RESIDUAL_BLOCK - 1:      # full attention: the block's last visit
            return (self._rms_k(q_in, W.get("attn_q_inp_norm")),
                    self._rms_k(q_in if k_in is None else k_in, W.get("attn_k_inp_norm")),
                    self._rms_k(q_in if v_in is None else v_in, W.get("attn_v_inp_norm")))
        norm = W["attn_norm"]
        xq = self._rms_k(q_in, norm)
        return xq, xq if k_in is None else self._rms_k(k_in, norm), xq if v_in is None else self._rms_k(v_in, norm)

    def _mlp_input(self, ib, mlp_in):
        """The MoE's input: ``post_attention_layernorm(mlp_input)`` (every loop decoder layer)."""
        return self._rms_k(mlp_in, self.W[ib]["ffn_norm"])

    def _messages(self, blocks, hidden, ib):
        """Inkling2LoopMessageAttentionResidual: the layer's four learned queries over the block
        states of the pass before and its final stream: the (query, key, value, MLP) messages."""
        return self._res_attn(blocks, hidden, self.LOOP[ib]["msg_query"])

    def _messages_batch(self, stacks, hidden, ib, B):
        """``_messages`` per slot: ``stacks[slot]``, ``hidden[slot]``; returns (4, B, n_embd)."""
        xp = self.xp
        out = xp.empty((4, B, self.s.n_embd), xp.float32)
        for slot in range(B):
            out[:, slot] = self._messages(stacks[slot], hidden[slot], ib)
        return out

    def _rel_profile(self, rb, rel16, prof32, extent, nh):
        """prof32[h, e] = rb[e, :] . rel16[h, :] (fp16 in, fp32 out), one launch"""
        if self._kgb is None:
            self._kgb = self.xp.RawModule(code=_NVFP4_SRC).get_function("rel_bias_prof")
        self._kgb((int((nh * extent + 255) // 256),), (256,),
                  (rb, rel16, prof32, self.xp.int32(extent), self.xp.int32(nh)))

    def _rms_k(self, x, w=None):
        """fused rms-norm kernel (graph-safe); x (n, d) f32 -> (n, d) f32"""
        if self._krms is None:
            self._krms = self.xp.RawModule(code=_NVFP4_SRC).get_function("rms_fused")
        one_d = (x.ndim == 1)
        if one_d:
            x = x[None, :]
        n, d = x.shape
        y = self.xp.empty((n, d), self.xp.float32)
        self._krms((int(n),), (256,), (x, w if w is not None else self.xp.uint64(0), y,
                    self.xp.int32(d), self.xp.float32(self.eps)), shared_mem=(d + 1) * 4)
        return y[0] if one_d else y

    def _l2c_k(self, x, thr):
        """fused l2clip kernel (graph-safe); x (n, d) f32 -> (n, d) f32"""
        if self._kl2c is None:
            self._kl2c = self.xp.RawModule(code=_NVFP4_SRC).get_function("l2clip_fused")
        one_d = (x.ndim == 1)
        if one_d:
            x = x[None, :]
        n, d = x.shape
        y = self.xp.empty((n, d), self.xp.float32)
        self._kl2c((int(n),), (256,), (x, y, self.xp.int32(d), self.xp.float32(thr)),
                   shared_mem=(d + 1) * 4)
        return y[0] if one_d else y

    def _res_attn_batch(self, rows, slot, q, n):
        """The single-token kernel per slot, so batching is bitwise-equivalent.

        A stack of queries gets one answer row each; a single query its bare row.
        """
        xp = self.xp
        q = q.astype(xp.float32)
        stack = [rows[slot, i] for i in range(n - 1)]
        out = self._res_attn(stack, rows[slot, n - 1], q)
        return out[0] if q.ndim == 1 else out

    def _gate_merge_batch(self, H, M, ib, stream, B):
        xp = self.xp
        E = self.LOOP.get(ib)
        if E is None or M is None:
            return H
        if self._kgmb is None:
            mod = xp.RawModule(code=_NVFP4_SRC)
            self._kgmb = (mod.get_function("gate_gh_batch"), mod.get_function("gate_apply_batch"))
            self._kgat = mod.get_function("gate_apply_tile")
            self._kghb = xp.empty((B, 64), xp.float16)
        elif self._kghb.shape[0] < B:                   # windows of varying width share the buffer
            self._kghb = xp.empty((B, 64), xp.float16)
        E16 = self.LOOP16[ib]
        out = xp.empty_like(H)
        self._kgmb[0]((8, B), (256,),
                      (H, M, E16[stream + "_down"], xp.float32(self.eps),
                       self._kghb, xp.int32(self.s.n_embd), xp.int32(B)))
        if B >= PREFILL_TILED_MIN and self.prefill_tiled:      # wide prefill window: weights through shared memory (bitwise the same rows)
            self._kgat(((self.s.n_embd + 127) // 128, (B + 31) // 32), (128,),
                       (H, M, self._kghb, E16[stream + "_forget"],
                        E16[stream + "_gain"], out, xp.int32(self.s.n_embd), xp.int32(B)))
            return out
        self._kgmb[1]((int((self.s.n_embd + 255) // 256), B), (256,),
                      (H, M, self._kghb, E16[stream + "_forget"],
                       E16[stream + "_gain"], out, xp.int32(self.s.n_embd), xp.int32(B)))
        return out

    def _res_attn_rows(self, blocks, partial, q):
        """``_res_attn`` for every row of a window at once (prefill): ``blocks[r]`` is row r's block-state
        list, ``partial[r]`` its partial residual. One res_attn_q0_rows launch per query (block = row),
        bitwise the per-row kernel. Returns (queries, B, n_embd)."""
        xp = self.xp
        B = len(partial)
        n = len(blocks[0]) + 1
        if n > 9:
            raise ValueError("res_attn_q0 holds at most 9 block rows, got %d" % n)
        if self._kresr is None:
            self._kresr = xp.RawModule(code=_NVFP4_SRC).get_function("res_attn_q0_rows")
        tab = np.zeros((B, 9), np.uint64)
        for r in range(B):
            br = blocks[r]
            for j in range(n - 1):
                tab[r, j] = br[j].data.ptr
            tab[r, n - 1] = partial[r].data.ptr
        tab = xp.asarray(tab)
        q = xp.asarray(q, xp.float32)
        if q.ndim == 1:
            q = q[None, :]
        d = self.s.n_embd
        out = xp.empty((q.shape[0], B, d), xp.float32)
        for i in range(q.shape[0]):
            self._kresr((B,), (1024,), (tab, xp.int32(n), q[i], xp.float32(self.eps), out[i], xp.int32(d)))
        return out

    def _dwconv_seq(self, state, w, X):
        """B consecutive rows (B, C) through ``_dwconv``'s convolution in one launch; the state chains row to row."""
        xp = self.xp
        if self._kdws is None:
            self._kdws = xp.RawModule(code=_NVFP4_SRC).get_function("dwconv_seq")
        X = xp.ascontiguousarray(X, xp.float32)
        B, C = X.shape
        out = xp.empty((B, C), xp.float32)
        self._kdws((int((C + 255) // 256),), (256,),
                   (state, w, X, out, xp.int32(C), xp.int32(1 if w.dtype == xp.float16 else 0), xp.int32(B)))
        return out

    def _dynconv_rows(self, state, w_static, w_proj, dyn_in, X):
        """B consecutive rows through ``_dynconv`` with the history chained row to row: X (B, nkv, hd) fp32,
        dyn_in (B, n_embd) fp32. Row r's window is [hist r, hist r+1, hist r+2, x_r] where hist is the fp16
        state followed by the fp16-rounded inputs (the in-place state store rounds them)."""
        xp = self.xp
        nkv, hd = self.nkv, self.hd
        B = X.shape[0]
        dyn = self._gemv_b(w_proj, dyn_in.astype(xp.float16), nkv * 4).reshape(B, nkv, 4)
        st = w_static.reshape(nkv, hd, 4)[None] + dyn[:, :, None, ::-1]                      # (B, nkv, hd, 4)
        S = xp.concatenate([state, X.reshape(B, nkv * hd).astype(xp.float16)], 0)           # (3 + B, C) fp16
        idx = xp.arange(B)[:, None] + xp.arange(3)[None, :]
        hist = S[idx].reshape(B, 3, nkv, hd).transpose(0, 2, 3, 1)                           # (B, nkv, hd, 3)
        buf = xp.concatenate([hist, X[..., None]], -1)                                       # (B, nkv, hd, 4) fp32
        out = (buf * st).sum(-1)
        out = (out + X) / (2 * self.s.l_cache + 1) ** 0.5
        state[...] = S[B:B + 3]
        return out.reshape(B, nkv * hd)

    def _dwconv_batch(self, state, w, X, B):
        xp = self.xp
        if self._kdwb is None:
            self._kdwb = xp.RawModule(code=_NVFP4_SRC).get_function("dwconv_batch")
        C = int(X.shape[1])
        out = xp.empty((B, C), xp.float32)
        self._kdwb((int((C + 255) // 256), B), (256,),
                   (state, w, X, out, xp.int32(C),
                    xp.int32(1 if w.dtype == xp.float16 else 0), xp.int32(B)))
        return out

    def _dynconv_batch(self, state, w_static, w_proj, dyn_in, X):
        xp = self.xp
        nkv, hd = self.nkv, self.hd
        B = X.shape[0]
        dyn = self._gemv_b(w_proj, dyn_in.astype(xp.float16), nkv * 4).reshape(B, nkv, 4)
        st = w_static.reshape(nkv, hd, 4)[None] + dyn[:, :, None, ::-1]
        buf = xp.concatenate([state.transpose(0, 2, 1).reshape(B, nkv, hd, 3),
                             X.reshape(B, nkv, hd, 1)], -1)
        out = (buf * st).sum(-1)
        out = (out + X.reshape(B, nkv, hd)) / (2 * self.s.l_cache + 1) ** 0.5
        state.reshape(-1)[...] = buf[..., 1:].transpose(0, 3, 1, 2).reshape(-1)
        return out.reshape(B, -1)

    def attention_batch(self, il, H, K_in, V_in, B):
        """Exact independent-slot attention; dense Q/K/V and biases are batched."""
        s, xp = self.s, self.xp
        ib = s.loop.logical_to_stored(il)
        W = self.W[ib]
        full = il % 6 == 5
        nh, nkv, hd, T = self.nh, self.nkv, self.hd, self.kv_caps[il]
        Xq, Xk, Xv = self._attn_streams(il, H, K_in, V_in)
        q = self._gemv_b(W["attn_q"], Xq.astype(xp.float16), nh * hd)
        if "attn_q_clip" in W:
            q = q * xp.broadcast_to(W["attn_q_clip"].reshape(1, nh, hd), (B, nh, hd)).reshape(B, -1)
        q = self._l2c_k(q.reshape(B * nh, hd), s.qk_clip).reshape(B, -1)
        if full:
            # Match attention_fixed's captured-graph convention: constant pos=0.
            q = q * np.float32(1.0 + s.log_scale_alpha * math.log(max(1.0 / s.log_scale_floor, 1.0)))
        q = q.reshape(B, -1)
        kk = self._gemv_b(W["attn_k"], Xk.astype(xp.float16), nkv * hd)
        vv = self._gemv_b(W["attn_v"], Xv.astype(xp.float16), nkv * hd)
        if full:
            kc = self._dynconv_batch(self.bkconv[il], W["attn_k_conv"], W["attn_k_conv_proj"], Xk, kk)
            vc = self._dynconv_batch(self.bvconv[il], W["attn_v_conv"], W["attn_v_conv_proj"], Xv, vv)
        else:
            kc = self._dwconv_batch(self.bkconv[il], W["attn_k_conv"], kk, B)
            vc = self._dwconv_batch(self.bvconv[il], W["attn_v_conv"], vv, B)
        kc = self._l2c_k(kc.reshape(B * nkv, hd), s.qk_clip).reshape(B, -1)
        vc = self._rms_k(vc.reshape(B * nkv, hd)).reshape(B, -1)
        if self.kvq:
            kf, vf = xp.ascontiguousarray(kc, xp.float32), xp.ascontiguousarray(vc, xp.float32)
            self._kq("store_k_q_batch")(((nkv * 32 + 255) // 256, B), (256,),
                (self.bk[il], kf, self.bpos_dev, xp.int32(nkv), xp.int32(T), xp.int32(B)))
            self._kq("store_v_q_batch")(((nkv * 32 + 255) // 256, B), (256,),
                (self.bv[il], vf, self.bpos_dev, xp.int32(nkv), xp.int32(T), xp.int32(B)))
        else:
            if self._kstoreb is None:
                mod = xp.RawModule(code=_NVFP4_SRC)
                self._kstoreb = (mod.get_function("store_rows_batch"), mod.get_function("store_rows_t_batch"))
            self._kstoreb[0]((int((nkv * hd + 255) // 256), B), (256,),
                             (self.bk[il], kc, self.bpos_dev, xp.int32(nkv * hd), xp.int32(T), xp.int32(B)))
            self._kstoreb[1]((int((nkv * hd + 255) // 256), B), (256,),
                             (self.bv[il], vc, self.bpos_dev, xp.int32(nkv), xp.int32(hd), xp.int32(T), xp.int32(B)))
        rel = self._gemv_b(W["attn_rel"], Xq.astype(xp.float16), nh * s.n_relative).reshape(B, nh, s.n_relative)
        if "attn_rel_clip" in W:
            rel = rel * W["attn_rel_clip"].reshape(1, nh, s.n_relative)
        rel = self._l2c_k(rel.reshape(B * nh, s.n_relative), s.rel_clip).reshape(B, -1)
        extent = 1024 if not full else s.relative_extent
        prof = xp.empty((B, nh, extent), xp.float32)
        if self._krelb is None:
            self._krelb = xp.RawModule(code=_NVFP4_SRC).get_function("rel_bias_prof_batch")
        self._krelb((int((nh * extent + 255) // 256), B), (256,),
                    (W["attn_rel_bias"], rel.astype(xp.float16), prof, xp.int32(extent), xp.int32(nh), xp.int32(B)))
        sink = self._gemv_b(W["attn_sink_proj"], Xq.astype(xp.float16), nh)
        if full and T > 8192:
            oh = xp.empty((B, nh, hd), xp.float32)
            P = min(64, max(1, (T + 8191) // 8192))
            part = xp.empty((B, nh, P, hd + 2), xp.float32)
            if self._kattn_online is None:
                mod = xp.RawModule(code=_NVFP4_SRC)
                self._kattn_online = (mod.get_function("attn_split_online" + self._kqs), mod.get_function("attn_combine_online"))
            self._kattn_online[0]((nh, P, B), (128,),
                (q.astype(xp.float16), self.bk[il], self.bv[il], prof, self.bpos_dev,
                 xp.int32(nh), xp.int32(nkv), xp.int32(hd), xp.int32(T), xp.int32(self.rep),
                 xp.int32(B), xp.int32(extent), xp.int32(T), xp.int32(P), part))
            self._kattn_online[1]((nh, B), (128,),
                (sink, part, xp.int32(nh), xp.int32(hd), xp.int32(B), xp.int32(P), oh))
        else:
            if self._kattnb is None:
                mod = xp.RawModule(code=_NVFP4_SRC)
                self._kattnb = (mod.get_function("attn_scores_batch" + self._kqs), mod.get_function("attn_bias_softmax_batch"),
                                mod.get_function("attn_out_batch" + self._kqs))
            att = xp.empty((B, nh, T), xp.float32)
            p = xp.empty((B, nh, T), xp.float32)
            blocks = max(1, min(65535, nh * T * 32 // 256 or 1))
            self._kattnb[0]((blocks, B), (256,),
                            (q.astype(xp.float16), self.bk[il], att, xp.int32(nh), xp.int32(nkv),
                             xp.int32(hd), xp.int32(T), xp.int32(self.rep), xp.int32(B)))
            self._kattnb[1]((nh, B), (256,),
                            (att, prof, self.bpos_dev, sink, xp.int32(T), xp.int32(extent),
                             xp.int32(1024 if not full else T), xp.int32(nh), xp.int32(B), p))
            oh = xp.empty((B, nh, hd), xp.float32)
            self._kattnb[2](((nh, B) if self.kvq else (int((nh * hd + 255) // 256), B)), (KV_AOQ_THREADS if self.kvq else 256,),
                            (p, self.bv[il], oh, xp.int32(nh), xp.int32(nkv), xp.int32(hd),
                             xp.int32(T), xp.int32(self.rep), xp.int32(B)))
        gate = 1.0 / (1.0 + xp.exp(-self._gemv_b(W["attn_gate"], Xq, nh * hd)))
        o = (oh.reshape(B, -1) * gate).astype(xp.float16)
        return self._gemv_b(W["attn_output"], o, s.n_embd)

    def _attention_online(self, il, q, prof, sink, k):
        """split/online-softmax attention for long global layers; no T-wide scores."""
        xp = self.xp
        T = self.kv_caps[il]
        if self.decode_splitkv and k == 1 and self.kvq and self.rep == 3 and self.hd == 128:
            kvf = bool(self.decode_skvf)
            if kvf not in self._splitkv:
                from .splitkv import SplitKV
                self._splitkv[kvf] = SplitKV(xp, self.nh, self.nkv, self.hd, self.rep, T, prof.shape[1], kvf=kvf)
            oh = xp.empty((1, self.nh, self.hd), xp.float32)
            return self._splitkv[kvf](xp.ascontiguousarray(q.reshape(-1), xp.float16), self.k[il], self.v[il], prof,
                                 sink, self.pos_dev, oh)
        if self._kattn_online is None:
            mod = xp.RawModule(code=_NVFP4_SRC)
            self._kattn_online = (mod.get_function("attn_split_online" + self._kqs),
                                  mod.get_function("attn_combine_online"))
        # 24 heads * P * k blocks; P grows only when a split would otherwise be huge.
        P = min(64, max(1, (T + 8191) // 8192))
        part = xp.empty((k, self.nh, P, self.hd + 2), xp.float32)
        oh = xp.empty((k, self.nh, self.hd), xp.float32)
        q16 = xp.ascontiguousarray(q.reshape(k, self.nh * self.hd), xp.float16)
        self._kattn_online[0]((self.nh, P, k), (128,),
            (q16, self.k[il], self.v[il], prof, self.pos_dev,
             xp.int32(self.nh), xp.int32(self.nkv), xp.int32(self.hd), xp.int32(T),
             xp.int32(self.rep), xp.int32(k), xp.int32(prof.shape[1]),
             xp.int32(1024 if il % 6 != 5 else T), xp.int32(P), part))
        self._kattn_online[1]((self.nh, k), (128,),
            (sink, part, xp.int32(self.nh), xp.int32(self.hd), xp.int32(k), xp.int32(P), oh))
        return oh

    def attention_fixed(self, il, h, k_in, v_in):
        """capture-safe attention: full max_ctx window, masks from pos_dev, kv store
        via store_rows_dev. Shapes are FIXED for graph replay."""
        s, xp = self.s, self.xp
        ib = s.loop.logical_to_stored(il)
        W = self.W[ib]
        full = (il % 6 == 5)
        nh, nkv, hd = self.nh, self.nkv, self.hd
        T = self.kv_caps[il]
        xq, xk, xv = self._attn_streams(il, h, k_in, v_in)
        hq = xq
        xq16 = xq.astype(xp.float16)
        from .shareq import QuantMemo
        self._qmemo = QuantMemo() if self.decode_shareq else None       # one int8 quantisation per distinct activation of this visit
        h16s = {id(xq): xq16}

        def h16(x):                                             # fp16 copy of an activation, once per distinct array
            if not self.decode_shareq:
                return x.astype(xp.float16)
            r = h16s.get(id(x))
            if r is None:
                r = h16s[id(x)] = x.astype(xp.float16)
            return r
        q = self._gemv(W["attn_q"], xq16, nh * hd).reshape(nh, hd)
        if "attn_q_clip" in W:
            q = q * W["attn_q_clip"].reshape(nh, hd)
        q = self._l2c_k(q, s.qk_clip)
        if full:
            q = log_scale(q, 0, s.log_scale_alpha, s.log_scale_floor)  # pos handled via mask
        kk = self._gemv(W["attn_k"], h16(xk), nkv * hd).reshape(nkv, hd)
        vv = self._gemv(W["attn_v"], h16(xv), nkv * hd).reshape(nkv, hd)
        if full:
            kc, self.kconv[il] = self._dynconv(self.kconv[il], W["attn_k_conv"],
                                               W["attn_k_conv_proj"], xk, kk)
            vc, self.vconv[il] = self._dynconv(self.vconv[il], W["attn_v_conv"],
                                               W["attn_v_conv_proj"], xv, vv)
        else:
            kc, self.kconv[il] = self._dwconv(self.kconv[il], W["attn_k_conv"], kk.flatten())
            vc, self.vconv[il] = self._dwconv(self.vconv[il], W["attn_v_conv"], vv.flatten())
        kc = self._l2c_k(kc.reshape(nkv, hd), s.qk_clip)
        vc = self._rms_k(vc.reshape(nkv, hd))
        if self.kvq:
            self._store_q(il, self.k[il], self.v[il], kc, vc)
        else:
            self._store(il, self.k[il], kc, None)
            # V is token-major so fused attention can stream K/V without a score matrix.
            vcf = vc.reshape(-1)
            n_v = self.nkv * self.hd
            if self._kstoreT is None:
                self._kstoreT = xp.RawModule(code=_NVFP4_SRC).get_function("store_rows_t")
            self._kstoreT((int((n_v + 255) // 256),), (256,),
                          (self.v[il], vcf, self.pos_dev, xp.int32(self.nkv),
                           xp.int32(self.hd), xp.int32(T)))
        rel = self._gemv(W["attn_rel"], h16(hq), nh * s.n_relative).reshape(nh, s.n_relative)
        if "attn_rel_clip" in W:
            rel = rel * W["attn_rel_clip"].reshape(nh, s.n_relative)
        rel = self._l2c_k(rel, s.rel_clip)
        extent = 1024 if not full else s.relative_extent
        rb = W["attn_rel_bias"]
        rel16 = rel.astype(xp.float16)
        prof32 = xp.empty((nh, extent), xp.float32)
        self._rel_profile(rb, rel16, prof32, extent, nh)
        sink = self._gemv(W["attn_sink_proj"], h16(hq), nh)
        if full and T > 8192:
            oh = self._attention_online(il, q, prof32, sink, 1)
        elif (not full) and self.decode_swa and self.kvq and hd == 128 and self.rep == 3 and not self._skip.get('attn_k'):
            if self._swa_dec is None:
                from .swa_decode import SwaDecode
                self._swa_dec = SwaDecode(xp, nh, nkv, hd, self.rep)
            oh = self._swa_dec(xp.ascontiguousarray(q.reshape(-1), xp.float16), self.k[il], self.v[il], prof32, sink,
                               self.pos_dev, T, xp.empty((nh, hd), xp.float32))
        else:
            if self._kattn is None:
                mod = xp.RawModule(code=_NVFP4_SRC)
                self._kattn = (mod.get_function("attn_scores" + self._kqs), mod.get_function("attn_out" + self._kqs))
            att = xp.empty((nh, T), xp.float32)
            per = nh * T
            if not self._skip.get('attn_k'):
                self._kattn[0]((max(1, min(65535, per * 32 // 256 or 1)),), (256,),
                           (q.astype(xp.float16).reshape(-1), self.k[il], att,
                            xp.int32(nh), xp.int32(nkv), xp.int32(hd), xp.int32(T),
                            xp.int32(self.rep)))
            window = 1024 if not full else T
            p = xp.empty((nh, T), xp.float32)
            if self._kabs is None:
                self._kabs = xp.RawModule(code=_NVFP4_SRC).get_function("attn_bias_softmax")
            self._kabs((nh,), (256,), (att, prof32, self.pos_dev, sink, xp.int32(T), xp.int32(extent),
                                      xp.int32(window), p))
            oh = xp.zeros((nh, hd), xp.float32)
            if not self._skip.get('attn_k'):
                self._kattn[1](((nh,) if self.kvq else (int((nh * hd + 255) // 256),)), (KV_AOQ_THREADS if self.kvq else 256,),
                           (p, self.v[il], oh.reshape(-1),
                            xp.int32(nh), xp.int32(nkv), xp.int32(hd), xp.int32(T),
                            xp.int32(self.rep)))
        if self.decode_epi:
            if self._kepi is None:
                self._kepi = xp.RawModule(code=_NVFP4_SRC).get_function("attn_epilogue")
            g = self._gemv(W["attn_gate"], h16(hq), nh * hd)
            o16 = xp.empty(nh * hd, xp.float16)
            self._kepi((int((nh * hd + 255) // 256),), (256,), (oh.reshape(-1), g, o16, xp.int32(nh * hd)))
            self._qmemo = None
            return self._gemv(W["attn_output"], o16, self.s.n_embd)
        o = oh.reshape(-1).astype(xp.float32)
        gate = 1.0 / (1.0 + xp.exp(-self._gemv(W["attn_gate"], h16(hq), nh * hd)))
        o = o * gate
        self._qmemo = None
        return self._gemv(W["attn_output"], o.astype(xp.float16), self.s.n_embd)

    def _attention_rows_vec(self, il, Q_in, K_in, V_in, B, win_p0):
        """attention_rows for a prefill window with the per-row small ops fused across rows: Q_in (B, n_embd),
        K_in / V_in (B, n_embd) or None. Same kernels and per-row math as the per-row loop (rms, l2clip and the
        gates are row-independent kernels; the short convs chain their history inside one launch), so bitwise."""
        s, xp = self.s, self.xp
        ib = s.loop.logical_to_stored(il)
        W = self.W[ib]
        full = (il % 6 == 5)
        nh, nkv, hd = self.nh, self.nkv, self.hd
        T = self.kv_caps[il]
        Xq, Xk, Xv = self._attn_streams(il, Q_in, K_in, V_in)
        Xq16 = Xq.astype(xp.float16)
        Qr = self._gemv_b(W["attn_q"], Xq16, nh * hd)
        Kr = self._gemv_b(W["attn_k"], Xk.astype(xp.float16), nkv * hd)
        Vr = self._gemv_b(W["attn_v"], Xv.astype(xp.float16), nkv * hd)
        Rr = self._gemv_b(W["attn_rel"], Xq16, nh * s.n_relative)
        Gr = self._gemv_b(W["attn_gate"], Xq16, nh * hd)
        sinks = self._gemv_b(W["attn_sink_proj"], Xq16, nh)     # gemv_hb_shared: the same per-output warp sum as gemv_h
        q = Qr.reshape(B, nh, hd)
        if "attn_q_clip" in W:
            q = q * W["attn_q_clip"].reshape(nh, hd)
        q = self._l2c_k(q.reshape(B * nh, hd), s.qk_clip)
        if full:
            q = log_scale(q, 0, s.log_scale_alpha, s.log_scale_floor)
            kc = self._dynconv_rows(self.kconv[il], W["attn_k_conv"], W["attn_k_conv_proj"], Xk, Kr.reshape(B, nkv, hd))
            vc = self._dynconv_rows(self.vconv[il], W["attn_v_conv"], W["attn_v_conv_proj"], Xv, Vr.reshape(B, nkv, hd))
        else:
            kc = self._dwconv_seq(self.kconv[il], W["attn_k_conv"], Kr)
            vc = self._dwconv_seq(self.vconv[il], W["attn_v_conv"], Vr)
        kc = self._l2c_k(kc.reshape(B * nkv, hd), s.qk_clip)
        vc = self._rms_k(vc.reshape(B * nkv, hd))
        wdt = xp.float32 if self.kvq else xp.float16      # k8v4 quantises the window once, below
        Kw = kc.reshape(B, nkv, hd).astype(wdt)
        Vw = vc.reshape(B, nkv, hd).astype(wdt)
        rel = Rr.reshape(B, nh, s.n_relative)
        if "attn_rel_clip" in W:
            rel = rel * W["attn_rel_clip"].reshape(nh, s.n_relative)
        rel = self._l2c_k(rel.reshape(B * nh, s.n_relative), s.rel_clip)
        q16 = q.astype(xp.float16).reshape(B, nh * hd)
        rel16 = rel.astype(xp.float16)
        return self._attention_window(il, W, full, B, win_p0, q16, rel16, sinks, Kw, Vw, Gr)

    def _attn_window_split(self, dp, q16, Kw, Vw, prof, sinks, oh, il, B, win_p0, extent, lim, T):
        sink = self.xp.ascontiguousarray(sinks if isinstance(sinks, self.xp.ndarray) else self.xp.stack(sinks))
        prefill_attn_split(self.xp, dp, q16, self.k[il], self.v[il], Kw, Vw, prof, sink, oh, self.nh, self.nkv, T, self.rep,
                           B, win_p0, extent, lim)

    def _attention_window(self, il, W, full, B, win_p0, q16, rel16s, sinks, Kw, Vw, Gr):
        """Window attention + ring store + output projection of a prefill window (attn_prefill kernel).
        q16 (B, nh*hd) and rel16s (B, nh, 16) fp16, sinks per-row list, Kw/Vw staged window K/V, Gr (B, nh*hd) gate."""
        s, xp = self.s, self.xp
        nh, nkv, hd = self.nh, self.nkv, self.hd
        T = self.kv_caps[il]
        extent = 1024 if not full else s.relative_extent
        lim = 1024 if not full else T
        prof = xp.empty((B, nh, extent), xp.float32)
        if self._kgbb is None:
            self._kgbb = xp.RawModule(code=_NVFP4_SRC).get_function("rel_bias_prof_batch")
        self._kgbb((int((nh * extent + 255) // 256), B), (256,),
                   (W["attn_rel_bias"], xp.ascontiguousarray(rel16s), prof,
                    xp.int32(extent), xp.int32(nh), xp.int32(B)))
        if self._kapf is None:
            mod = xp.RawModule(code=_NVFP4_SRC)
            self._kapf = (mod.get_function("attn_prefill" + self._kqs),
                          mod.get_function("store_window_rows" + self._kqs))
        if self.kvq:
            Kwf, Vwf = Kw, Vw
            # quantise the window once: the kernel then reads ring and window rows through the SAME
            # dequant, and the ring store below is a byte copy of what was attended
            Kw = xp.empty((B, nkv, KQ_ROW), xp.uint8)
            Vw = xp.empty((B, nkv, VQ_ROW), xp.uint8)
            self._kq("quant_rows_k")(((B * nkv * 32 + 255) // 256,), (256,),
                                     (Kw, xp.ascontiguousarray(Kwf), xp.int32(B * nkv)))
            self._kq("quant_rows_v")(((B * nkv * 32 + 255) // 256,), (256,),
                                     (Vw, xp.ascontiguousarray(Vwf), xp.int32(B * nkv)))
        oh = xp.empty((B, nh, hd), xp.float32)
        if self._kapf_kv is None:
            self._kapf_kv = xp.RawModule(code=_NVFP4_SRC).get_function("attn_prefill_kv" + self._kqs)
        kv_shared = os.environ.get("INK2_PREFILL_ATTN_KV", "1") != "0" and 48 % self.rep == 0
        dp = bool(self.kvq and kv_shared and PREFILL_ATTN_DP4A and 96 % self.rep == 0)
        if dp or (self.kvq and kv_shared and PREFILL_ATTN_SPLIT):
            self._attn_window_split(dp, q16, Kw, Vw, prof, sinks, oh, il, B, win_p0, extent, lim, T)
        else:
          (self._kapf_kv if kv_shared else self._kapf[0])(
                      (nkv, (B + 48 // self.rep - 1) // (48 // self.rep)) if kv_shared else (nh, (B + 31) // 32), (256,),
                      (q16, self.k[il], self.v[il], Kw, Vw, prof, xp.ascontiguousarray(sinks if isinstance(sinks, xp.ndarray) else xp.stack(sinks)),
                       oh, xp.int32(nh), xp.int32(nkv), xp.int32(T), xp.int32(self.rep), xp.int32(B),
                       xp.int32(win_p0), xp.int32(extent), xp.int32(lim)))
        for dst, src, n_kv in ((self.k[il], Kw, nkv * (KQ_ROW if self.kvq else hd)),
                               (self.v[il], Vw, nkv * (VQ_ROW if self.kvq else hd))):
            self._kapf[1]((int((n_kv + 255) // 256), B), (256,),
                          (dst, src, xp.int32(win_p0), xp.int32(T), xp.int32(n_kv), xp.int32(B)))
        gate = 1.0 / (1.0 + xp.exp(-Gr))
        return self._gemv_b(W["attn_output"], (oh.reshape(B, nh * hd) * gate).astype(xp.float16), s.n_embd)

    def attention_rows(self, il, Q_in, K_in, V_in, B, row_begin=None, row_end=None, win_p0=None):
        """B consecutive rows of ONE sequence through attention at visit ``il`` (verify body).

        Bitwise the per-row ``attention_fixed`` path, but the row-independent dense Q8
        projections read their weights once for all rows (``_gemv_b``; k=B is bitwise
        k=1 row for row, proven in tests/test_inkling2_q8_batched_rows.py):
          A) q, k, v, rel, gate projections for all rows (inputs are the row's own
             streams only; sink_proj is an fp16 matrix and stays a per-row gemv);
          B) per row in order: clips, K/V convs (state chains row to row), K/V store,
             attention kernels, gate apply. ``row_begin(r)`` runs before row r (set
             position), ``row_end(r)`` right after row r's k/v conv writes and store
             (the caller snapshots kconv/vconv there);
          C) attn_output for all rows (k=B).
        Returns (B, n_embd) float32 attention outputs. Q_in/K_in/V_in: per-row lists."""
        s, xp = self.s, self.xp
        ib = s.loop.logical_to_stored(il)
        W = self.W[ib]
        full = (il % 6 == 5)
        nh, nkv, hd = self.nh, self.nkv, self.hd
        T = self.kv_caps[il]
        if win_p0 is not None and hd == 128 and self.prefill_batch and isinstance(Q_in, xp.ndarray):
            return self._attention_rows_vec(il, Q_in, K_in, V_in, B, win_p0)
        if K_in is None:
            K_in = [None] * B
        if V_in is None:
            V_in = [None] * B
        streams = [self._attn_streams(il, Q_in[r], K_in[r], V_in[r]) for r in range(B)]
        Xq16 = xp.stack([st[0] for st in streams]).astype(xp.float16)
        Xk16 = xp.stack([st[1] for st in streams]).astype(xp.float16)
        Xv16 = xp.stack([st[2] for st in streams]).astype(xp.float16)
        Qr = self._gemv_b(W["attn_q"], Xq16, nh * hd)
        Kr = self._gemv_b(W["attn_k"], Xk16, nkv * hd)
        Vr = self._gemv_b(W["attn_v"], Xv16, nkv * hd)
        Rr = self._gemv_b(W["attn_rel"], Xq16, nh * s.n_relative)
        Gr = self._gemv_b(W["attn_gate"], Xq16, nh * hd)
        sinks = [self._gemv(W["attn_sink_proj"], Xq16[r], nh) for r in range(B)]
        O16 = []
        batched = win_p0 is not None and hd == 128
        if batched:
            wdt = xp.float32 if self.kvq else xp.float16      # k8v4 quantises the window once, below
            Kw = xp.empty((B, nkv, hd), wdt)
            Vw = xp.empty((B, nkv, hd), wdt)
            q16s, rel16s = [], []
        for r in range(B):
            if row_begin is not None:
                row_begin(r)
            xk, xv = streams[r][1], streams[r][2]
            q = Qr[r].reshape(nh, hd)
            if "attn_q_clip" in W:
                q = q * W["attn_q_clip"].reshape(nh, hd)
            q = self._l2c_k(q, s.qk_clip)
            if full:
                q = log_scale(q, 0, s.log_scale_alpha, s.log_scale_floor)
            kk = Kr[r].reshape(nkv, hd)
            vv = Vr[r].reshape(nkv, hd)
            if full:
                kc, self.kconv[il] = self._dynconv(self.kconv[il], W["attn_k_conv"],
                                                   W["attn_k_conv_proj"], xk, kk)
                vc, self.vconv[il] = self._dynconv(self.vconv[il], W["attn_v_conv"],
                                                   W["attn_v_conv_proj"], xv, vv)
            else:
                kc, self.kconv[il] = self._dwconv(self.kconv[il], W["attn_k_conv"], kk.flatten())
                vc, self.vconv[il] = self._dwconv(self.vconv[il], W["attn_v_conv"], vv.flatten())
            kc = self._l2c_k(kc.reshape(nkv, hd), s.qk_clip)
            vc = self._rms_k(vc.reshape(nkv, hd))
            if batched:
                Kw[r] = kc.astype(Kw.dtype)       # staged; the ring store happens after the window kernel
                Vw[r] = vc.reshape(nkv, hd).astype(Vw.dtype)
            elif self.kvq:
                self._store_q(il, self.k[il], self.v[il], kc, vc)
            else:
                self._store(il, self.k[il], kc, None)
                vcf = vc.reshape(-1)
                n_v = self.nkv * self.hd
                if self._kstoreT is None:
                    self._kstoreT = xp.RawModule(code=_NVFP4_SRC).get_function("store_rows_t")
                self._kstoreT((int((n_v + 255) // 256),), (256,),
                              (self.v[il], vcf, self.pos_dev, xp.int32(self.nkv),
                               xp.int32(self.hd), xp.int32(T)))
            if row_end is not None:
                row_end(r)
            rel = Rr[r].reshape(nh, s.n_relative)
            if "attn_rel_clip" in W:
                rel = rel * W["attn_rel_clip"].reshape(nh, s.n_relative)
            rel = self._l2c_k(rel, s.rel_clip)
            if batched:
                q16s.append(q.astype(xp.float16).reshape(-1))
                rel16s.append(rel.astype(xp.float16))
                continue
            extent = 1024 if not full else s.relative_extent
            rb = W["attn_rel_bias"]
            rel16 = rel.astype(xp.float16)
            prof32 = xp.empty((nh, extent), xp.float32)
            self._rel_profile(rb, rel16, prof32, extent, nh)
            sink = sinks[r]
            if full and T > 8192:
                oh = self._attention_online(il, q, prof32, sink, 1)
            else:
                if self._kattn is None:
                    mod = xp.RawModule(code=_NVFP4_SRC)
                    self._kattn = (mod.get_function("attn_scores" + self._kqs), mod.get_function("attn_out" + self._kqs))
                att = xp.empty((nh, T), xp.float32)
                per = nh * T
                if not self._skip.get('attn_k'):
                    self._kattn[0]((max(1, min(65535, per * 32 // 256 or 1)),), (256,),
                               (q.astype(xp.float16).reshape(-1), self.k[il], att,
                                xp.int32(nh), xp.int32(nkv), xp.int32(hd), xp.int32(T),
                                xp.int32(self.rep)))
                window = 1024 if not full else T
                p = xp.empty((nh, T), xp.float32)
                if self._kabs is None:
                    self._kabs = xp.RawModule(code=_NVFP4_SRC).get_function("attn_bias_softmax")
                self._kabs((nh,), (256,), (att, prof32, self.pos_dev, sink, xp.int32(T), xp.int32(extent),
                                          xp.int32(window), p))
                oh = xp.zeros((nh, hd), xp.float32)
                if not self._skip.get('attn_k'):
                    self._kattn[1](((nh,) if self.kvq else (int((nh * hd + 255) // 256),)), (KV_AOQ_THREADS if self.kvq else 256,),
                               (p, self.v[il], oh.reshape(-1),
                                xp.int32(nh), xp.int32(nkv), xp.int32(hd), xp.int32(T),
                                xp.int32(self.rep)))
            o = oh.reshape(-1).astype(xp.float32)
            gate = 1.0 / (1.0 + xp.exp(-Gr[r]))
            O16.append((o * gate).astype(xp.float16))
        if batched:
            return self._attention_window(il, W, full, B, win_p0, xp.stack(q16s), xp.stack(rel16s), sinks, Kw, Vw, Gr)
        return self._gemv_b(W["attn_output"], xp.stack(O16), s.n_embd)

    def _router_logits(self, ib, x):
        """Inkling2LoopTopKRouter's logits, in FP32 ("routing runs in fp32"): one token
        (n_embd,) -> (128,), or ``k`` tokens (k, n_embd) -> (k, 128)."""
        xp = self.xp
        W = self.W[ib]["ffn_gate_inp"]                    # (128, n_embd) float32
        if xp is np:
            return x @ W.T
        if self._krouter is None:
            self._krouter = xp.RawModule(code=_NVFP4_SRC).get_function("gemv_f32")
        n_in, rows = W.shape[1], 1 if x.ndim == 1 else x.shape[0]
        x = xp.ascontiguousarray(x, xp.float32)
        y = xp.empty((rows, W.shape[0]) if rows > 1 else (W.shape[0],), xp.float32)
        self._krouter((W.shape[0], rows), (32,), (W, x, y, xp.int32(n_in)))
        return y

    def route_config(self, k=None, loops=None, p=None, kmin=4, kmax=8):
        """INK2_ROUTE_EXP runtime config (read by the route_trim kernel on the device, so graphs need no recapture).
        k: fixed top-k for every visit; loops: per-core-pass k (prefix / suffix keep 8); p: dynamic cumulative-weight
        threshold with kmin..kmax picks. No arguments = all 8 (the router's own output, renormalised over itself)."""
        lp, n = self.s.loop, self.s.n_logical
        cfg = np.zeros((n, 4), np.float32)
        cfg[:, 1], cfg[:, 3] = 8, 8
        for il in range(n):
            if p is not None:
                cfg[il] = (1, kmax, p, kmin)
            elif k is not None:
                cfg[il, 1] = cfg[il, 3] = k
            elif loops is not None and lp.core_start <= il < lp.core_start + (lp.core_end - lp.core_start) * lp.n_loops:
                cfg[il, 1] = cfg[il, 3] = loops[(il - lp.core_start) // (lp.core_end - lp.core_start)]
        self.route_cfg[...] = self.xp.asarray(cfg.reshape(-1))
        self.route_cnt.fill(0)

    def route_phase(self, decode):
        """INK2_ROUTE_MODE: prefill runs with exact routing, decode with the mode's trim (device config swap, graphs unchanged)."""
        if self.route_cfg is None or self.route_mode == "off":
            return
        self.route_config(**(ROUTE_MODES[self.route_mode] if decode else {}))

    def route_stats(self):
        """(mean experts kept per token-visit, per-visit means) since the last route_config / reset"""
        c = self.xp.asnumpy(self.route_cnt).reshape(-1, 2).astype(np.float64)
        per = c[:, 0] / np.maximum(c[:, 1], 1)
        return float(c[:, 0].sum() / max(c[:, 1].sum(), 1)), per

    def _route_trim(self, ids, wts, rows):
        """in place: ids (rows*8,) int64, wts (rows*8,) float32 contiguous (see route_trim)"""
        xp = self.xp
        if self._ktrim is None:
            self._ktrim = xp.RawModule(code=_NVFP4_SRC).get_function("route_trim")
        il = getattr(self, "_cur_il", None)
        self._ktrim(((rows + 63) // 64,), (64,), (ids, wts, self.route_cfg, self.route_cnt, xp.int32(0 if il is None else il), xp.int32(rows)))

    def _route(self, ib, x):
        """The token's experts and their weights (Inkling2LoopTopKRouter): the top-k by sigmoid
        score plus bias; weights the scores of those, renormalised."""
        xp = self.xp
        W = self.W[ib]
        logits = self._router_logits(ib, x)
        if xp is not np and self.s.n_exp_used == 8 and logits.shape == (128,):
            if self._kroute is None:
                self._kroute = xp.RawModule(code=_NVFP4_SRC).get_function("route_top8")
                self._route_zero = xp.zeros(128, xp.float32)
            bias = W["exp_bias"] if "exp_bias" in W else self._route_zero
            top = xp.empty(8, xp.int64)
            wts = xp.empty(8, xp.float32)
            self._kroute((1,), (128,), (logits, xp.ascontiguousarray(bias, xp.float32), top, wts))
            if self.route_cfg is not None:
                self._route_trim(top, wts, 1)
            return top, wts
        scores = 1.0 / (1.0 + xp.exp(-logits))
        biased = scores + (W["exp_bias"] if "exp_bias" in W else 0)
        top = xp.argsort(biased)[::-1][: self.s.n_exp_used]
        wts = scores[top]
        wts = wts / (wts.sum() + 1e-20)
        if self.route_cfg is not None and xp is not np and wts.shape == (8,):
            top, wts = xp.ascontiguousarray(top, xp.int64), xp.ascontiguousarray(wts, xp.float32)
            self._route_trim(top, wts, 1)
        return top, wts

    def _swiglu(self, gu, rows):
        """Inkling2LoopSoftcappedSwiGLU on ``rows`` gate/up vectors (rows, 2 * n_ff_exp):
        softcap(gate) * sigmoid(gate) * softcap(up), as FP16 activations (rows, n_ff_exp)."""
        xp, s = self.xp, self.s
        if self._kact is None:
            self._kact = xp.RawModule(code=_NVFP4_SRC).get_function("softcapped_swiglu")
        act = xp.empty((rows, s.n_ff_exp), xp.float16)
        self._kact((int((rows * s.n_ff_exp + 255) // 256),), (256,),
                   (gu, act, xp.int32(s.n_ff_exp), xp.int32(rows),
                    xp.float32(s.mlp_gate_softcap), xp.float32(s.mlp_up_softcap)))
        return act

    def _gemv(self, w, x16, out_n):
        """capture-safe gemv: y = w @ x16 (fp16 rows or q8_repack_rows Q8 rows)"""
        xp = self.xp
        y = xp.empty(out_n, xp.float32)
        x16 = xp.ascontiguousarray(x16, xp.float16)
        if w.dtype == xp.uint8:
            return self._q8_gemv(w, x16, y, out_n, x16.shape[0])
        self._gemv_l(w, x16, y, out_n, x16.shape[0])
        return y

    def _q8_gemv(self, w, x16, y, out_n, in_n, k=1, fp32=False):
        """Q8_0 rows (q8_repack_rows) @ fp16 x (k, in_n) -> y (k, out_n), one launch. With dp4a on, a single row runs the
        int8-activation kernel and k > 1 the fp32 one, so a row's value depends on how many rows share the launch; fp32=True
        takes the fp32 kernel for any k (the drafter's base head: its rows must not depend on the draft width)."""
        xp = self.xp
        if id(w) in self._nd:
            return self._nat_dense(w, x16, y, out_n, in_n, k)
        if id(w) in self._w4d:
            return self._w4_dense(w, x16, y, out_n, in_n, k, fp32)
        if self._kq8w is None:
            self._kq8w = xp.RawModule(code=_NVFP4_SRC).get_function("q8_gemv_wv")
        threads = 256
        blocks = max(1, (out_n * 32 + threads - 1) // threads)
        if self.dp4a and not fp32 and (k == 1 or self._dpv) and ("head" if w is self.out_w_q8 else "dense") in self.dp4a_parts:
            if self._kq8dp is None:
                self._kq8dp = xp.RawModule(code=_NVFP4_SRC).get_function("q8_gemv_wv_dp")
            xq, xs, *x2 = self._quant_x8(x16, k, in_n, 0, self.dp4a_x2)
            self._kq8dp((blocks,), (threads,), (w, xq, xs, x2[0] if x2 else xp.uint64(0), y, xp.int32(out_n), xp.int32(in_n), xp.int32(k)))
            return y
        staged = k * (in_n // 16) * 36 <= 44 * 1024     # padded half2 x rows, see q8_gemv_wv
        self._kq8w((blocks,), (threads,),
                   (w, x16, y, xp.int32(out_n), xp.int32(in_n), xp.int32(k), xp.int32(1 if staged else 0)),
                   shared_mem=k * (in_n // 16) * 36 if staged else 0)
        return y

    def _nat_dense(self, w, x16, y, out_n, in_n, k):
        """dense/head GEMV over verbatim ggml rows (Q4_K/Q5_K/Q6_K/IQ4_XS): dp4a over the int8 activations
        (inkling2_nat natd_*). Always the int8 path, any k: a verify/prefill row is bitwise the decode row."""
        xp = self.xp
        if self._natk is None:
            from .nat import NatKernels
            self._natk = NatKernels(xp)
        xq, xs, *x2 = self._quant_x8(x16, k, in_n, 0, self.dp4a_x2)
        self._natk.dense(self._nd[id(w)][0], w, xq, xs, x2[0] if x2 else None, y.reshape(k, out_n), in_n, out_n, k,
                        tiled=bool(self.prefill_tiled and k >= PREFILL_TILED_MIN and self.xp is not np))
        return y

    def _w4_dense(self, w, x16, y, out_n, in_n, k, fp32=False):
        """dense/head GEMV over NVFP4 plane rows: the expert kernels with one 'expert' at offset 0
        picked k times (row i of x16 against the same weights): dp4a path as for the Q8 dense GEMVs,
        fp32 kernel otherwise (prefill windows)."""
        xp = self.xp
        if self._w4t is None:
            mod = xp.RawModule(code=_NVFP4_SRC)
            self._w4t = mod.get_function("w4_gemv_tbl4")
            self._w4tp = mod.get_function("w4_gemv_tbl4p")
        if self._w4dp is None:
            self._w4dp = xp.RawModule(code=_NVFP4_SRC).get_function("w4_gemv_dp")
        if self.ue_table is None:
            import kindi.inkling2p.loader as _base
            self.ue_table = xp.asarray(_base._UE4M3)
        if getattr(self, "_d_tbl", None) is None:
            self._d_tbl = xp.zeros(128, xp.int64)
            self._d_alpha = xp.ones(128, xp.float32)
            self._d_ids = {}
        ids = self._d_ids.get(k)
        if ids is None:
            ids = self._d_ids[k] = xp.zeros(k, xp.int64)
        threads, nblk = 512, in_n // 64
        per = (threads // 32) * 2
        blocks = k * ((out_n + per - 1) // per)
        if self.dp4a and not fp32 and (k == 1 or self._dpv) and ("head" if w is self.out_w_q8 else "dense") in self.dp4a_parts:
            xq, xs, *x2 = self._quant_x8(x16, k, in_n, 1, self.dp4a_x2)
            self._w4dp((blocks,), (threads,),
                       (w, w, self._d_tbl, self._d_alpha, self.ue_table, ids, xq, xs,
                        x2[0] if x2 else xp.uint64(0), y, xp.int32(in_n), xp.int32(out_n),
                        xp.int32(nblk), xp.int32(k), xp.int32(0)),
                       shared_mem=(in_n // 64) * 72 * (2 if x2 else 1) + (in_n // 32) * 4)
            return y
        x16 = xp.ascontiguousarray(x16, xp.float16)
        self._w4tp((blocks,), (threads,),
                   (w, w, self._d_tbl, self._d_alpha, self.ue_table, ids, x16, y,
                    xp.int32(in_n), xp.int32(out_n), xp.int32(nblk), xp.int32(k), xp.int32(0)),
                   shared_mem=(in_n // 64) * 66 * 4)
        return y

    def _gemv_l(self, w, x16, y, out_n, in_n):
        """gemv into a caller-provided slice y = w @ x16 (launch-only helper, fp16 rows)"""
        xp = self.xp
        if self._kgemv is None:
            self._kgemv = xp.RawModule(code=_NVFP4_SRC).get_function("gemv_h")
        import traceback
        assert w.dtype == xp.float16 and x16.dtype == xp.float16, (
            "dtype %s/%s\n%s" % (w.dtype, x16.dtype, traceback.format_stack()[-3][-200:]))
        assert w.ndim == 2 and w.shape[1] == in_n and w.shape[0] == out_n, (
            "w %s out %d in %d\n%s" % (w.shape, out_n, in_n, traceback.format_stack()[-3][-200:]))
        assert x16.shape[0] == in_n, "x %s in %d" % (x16.shape, in_n)
        warps = (out_n * 32 + 255) // 256
        self._kgemv((max(1, min(65535, warps)),), (256,),
                    (w, x16, y, xp.int32(out_n), xp.int32(in_n)))


    def _dense_gemm_f32(self, w, X16, out_n, in_n):
        """y (k, out) = X16 @ W.T with W dequantised to a transient fp32 (Q8_0 rows or fp16) and one sgemm"""
        xp = self.xp
        if w.dtype == xp.uint8:
            if getattr(self, "_kq8deq", None) is None:
                self._kq8deq = xp.RawModule(code="#include <cuda_fp16.h>\n" + _Q8_DEQ_SRC).get_function("q8_dequant_f32")
            wf = xp.empty((out_n, in_n), xp.float32)
            self._kq8deq((1024,), (256,), (w, wf, xp.int32(out_n), xp.int32(in_n)))
        else:
            wf = w.reshape(out_n, in_n).astype(xp.float32)
        # cuBLAS picks its algorithm by M, so a row's sum would depend on the window size. A call of fixed M gives a row the same
        # bits at any position and next to any rows (tools/sgemm_row_invariance.py), so every window runs in zero-padded calls of
        # exactly PREFILL_DENSE_GEMM_CHUNK rows: fresh and resumed prefills of the same rows take the same math.
        C = PREFILL_DENSE_GEMM_CHUNK
        k = X16.shape[0]
        y = xp.empty((k, out_n), xp.float32)
        for c in range(0, k, C):
            n = min(C, k - c)
            if n == C:
                xf = X16[c:c + n].astype(xp.float32)
            else:
                xf = xp.zeros((C, in_n), xp.float32)
                xf[:n] = X16[c:c + n]
            y[c:c + n] = (xf @ wf.T)[:n]
        return y

    def _gemv_b(self, w, X16, out_n):
        """batched shared-weight gemv: y (k, out) = X16 (k, in) @ w.T"""
        xp = self.xp
        X16 = xp.ascontiguousarray(X16, xp.float16)
        k, in_n = X16.shape
        if (PREFILL_DENSE_GEMM and k >= PREFILL_DENSE_GEMM_MIN and xp is not np and not self._dpv and not self._capturing
                and id(w) not in self._nd and id(w) not in self._w4d):
            return self._dense_gemm_f32(w, X16, out_n, in_n)
        y = xp.empty((k, out_n), xp.float32)
        if w.dtype == xp.uint8:
            if id(w) in self._nd:                      # native dense: one call, the kernel chunks (k >= tiled min: one GEMM)
                return self._nat_dense(w, X16, y, out_n, in_n, k)
            # q8_gemv_wv keeps 8 row accumulators: wider windows go in chunks of 8
            # (each row's sum is independent of its chunk, so bitwise k=1)
            for c in range(0, k, 8):
                self._q8_gemv(w, X16[c:c + 8], y[c:c + 8], out_n, in_n, min(8, k - c))
            return y
        if self._kgemvb2 is None:
            self._kgemvb2 = xp.RawModule(code=_NVFP4_SRC).get_function("gemv_hb_shared")
        per = out_n * k
        blocks = max(1, min(65535, per * 32 // 256 or 1))
        self._kgemvb2((blocks,), (256,),
                      (w, X16, y, xp.int32(out_n), xp.int32(in_n), xp.int32(k)))
        return y

    def _store(self, il, buf, row2d, scratch):
        """buf[pos % cap] = row2d via device pos (capture-safe)."""
        xp = self.xp
        flat = row2d.reshape(-1)
        n = flat.shape[0]
        self._kstore((int((n + 255) // 256),), (256,),
                     (buf, flat, self.pos_dev, xp.int32(n), xp.int32(self.kv_caps[il])))

    def _capture(self, body):
        """warm body() up, then capture it as a CUDA graph on a memory pool of its own.

        The pool must outlive the graph: the graph's nodes keep the addresses of
        every temporary body() allocates. On the shared default pool those blocks go
        back to the free list as soon as capture ends, and the next unrelated
        allocation overwrites them — replays then read whatever landed there
        (measured: a 24 MiB scratch allocation turned the next replay to NaN).
        Nothing outside this capture ever allocates from the dedicated pool."""
        xp = self.xp
        pool = xp.cuda.MemoryPool()
        stream = xp.cuda.Stream(non_blocking=True)
        self._capturing = True               # no cuBLAS call can be captured: rows of a batch graph take the GEMV kernels
        try:
            with xp.cuda.using_allocator(pool.malloc):
                with stream:
                    body()                   # warm-up: compiles kernels, sizes allocations
                stream.synchronize()
                stream.begin_capture()
                with stream:
                    body()
                graph = stream.end_capture()
        finally:
            self._capturing = False
        self._graph_pools.append(pool)
        return graph

    def build_graph(self):
        """capture one full decode step; replay via self.replay(tok)"""
        xp = self.xp
        import kindi.inkling2p.loader as _base
        mod = xp.RawModule(code=_NVFP4_SRC)
        self._kstore = mod.get_function("store_rows_dev")
        self._kembed = mod.get_function("embed_row_dev")
        s = self.s
        self._skip = {}
        self.pos_dev = xp.zeros(1, xp.int32)
        self.tok_dev = xp.zeros(1, xp.int32)
        self.emb_row_buf = xp.zeros(s.n_embd, xp.float32)
        # fix log_scale for full layers inside graph: precomputed constant per layer is
        # wrong under capture; acceptable approximation for throughput phase
        self.graph = self._capture(self._graph_body)
        self.gpos = 0
        print("graph captured")

    def _graph_body(self):
        """one decode step, no host syncs, fixed shapes"""
        s, xp = self.s, self.xp
        self._kembed(((s.n_embd // 32 + 255) // 256,), (256,),
                     (self.emb_q8, self.tok_dev, self.emb_row_buf, xp.int32(s.n_embd)))
        h = self._rms_k(self.emb_row_buf, self.emb_norm)      # the embedding's norm, as embed()
        loop = self.loop_state
        block_states = []
        for il in range(s.n_logical):
            ib = s.loop.logical_to_stored(il)
            self._cur_il = il
            W = self.W[ib]
            h, block_states = loop.begin(il, h, block_states)
            messages = self._messages(loop.stack[0][loop.beyond:], loop.stack[1], ib) if il in loop.later else None
            if il in DSPARK_TAP_VISITS:                 # the drafter's tap: the stream entering the visit
                self.dspark_taps[DSPARK_TAP_VISITS[il]] = h
            if il == 0:
                q_in, k_in, v_in = h, None, None
            else:
                q = W["attn_res_q"]
                r = self._res_attn(block_states, h, q if q.ndim == 2 else q[None, :])
                if q.ndim == 2:                         # full attention: query, key, value mixes
                    q_in, k_in, v_in = r[0], r[1], r[2]
                else:
                    q_in, k_in, v_in = r[0], None, None     # key and value share the query's input
            if messages is not None and self.decode_small:      # the three message gates in two launches
                k_in, v_in, q_in = self._gate_merge3([q_in if k_in is None else k_in, q_in if v_in is None else v_in, q_in],
                                                     [messages[1], messages[2], messages[0]], ib, ("k", "v", "attn"))
            elif messages is not None:                  # message gates, one pair per stream
                k_in = self._gate_merge(q_in if k_in is None else k_in, messages[1], ib, "k")
                v_in = self._gate_merge(q_in if v_in is None else v_in, messages[2], ib, "v")
                q_in = self._gate_merge(q_in, messages[0], ib, "attn")
            entry = h
            a = self.attention_fixed(il, q_in, k_in, v_in)
            pc, self.pconv[il] = self._dwconv(self.pconv[il], W["attn_post_conv"], a)
            if starts_residual_block(il):
                block_states.append(entry)
                resid = pc
            else:
                resid = entry + pc
            fq = W["ffn_res_q"]
            mlp_in = self._res_attn(block_states, resid, fq if fq.ndim == 2 else fq[None, :])[0]
            if messages is not None:
                mlp_in = self._gate_merge(mlp_in, messages[3], ib, "mlp")
            m = xp.zeros(s.n_embd, xp.float32) if self._skip.get('moe') else self.moe(ib, self._mlp_input(ib, mlp_in))
            mc, self.mconv[il] = self._dwconv(self.mconv[il], W["ffn_post_conv"], m)
            h = resid + mc
        out = rms(self._res_attn(block_states, h, self.output_res_q)[0], self.eps, self.out_norm)
        self.dspark_taps[3] = out
        ol = out.astype(xp.float16)
        self._q8_gemv(self.out_w_q8, ol, self.logits_buf, 201024, 2304)
        # in-place softcap over the stable buffer
        self.logits_buf /= 30.0
        xp.tanh(self.logits_buf, out=self.logits_buf)
        self.logits_buf *= 30.0


    def moe_batch(self, ib, H):
        """Exact per-slot routing for B independent tokens; shared expert launches."""
        xp = self.xp
        B = H.shape[0]
        if B == 1:
            return self.moe(ib, H[0])[None, :]
        s = self.s
        W = self.W[ib]
        logits = self._router_logits(ib, H)
        scores = 1.0 / (1.0 + xp.exp(-logits))
        biased = scores + (W["exp_bias"] if "exp_bias" in W else 0)
        top = xp.argsort(biased, axis=1)[:, ::-1][:, :s.n_exp_used]
        wts = xp.take_along_axis(scores, top, axis=1)
        # Match moe()'s one-dimensional reduction per slot. CuPy's axis-1
        # reduction uses a different floating-point order, and the tiny weight
        # delta accumulates in Inkling's recurrent convolution state.
        for slot in range(B):
            wts[slot] = wts[slot] / (wts[slot].sum() + 1e-20)
        if not self.host_registered:
            return xp.stack([self.moe(ib, H[i]) for i in range(B)])
        ids = xp.ascontiguousarray(top.reshape(-1), xp.int64)
        weights = xp.ascontiguousarray(wts.reshape(-1), xp.float32)
        if self.route_cfg is not None:
            self._route_trim(ids, weights, B)
            wts = weights.reshape(B, 8)
        q8 = self.experts[ib].ty == 8
        nat = ib in self.nat
        if not q8 and not nat and B * s.n_exp_used * s.n_embd * 2 > 44 * 1024:
            # w4_gemv_tbl stages all rows in shared memory. Split token groups so
            # each launch stays within Pascal's 48 KiB limit; weights remain shared.
            parts = [self.moe_batch(ib, H[i:i + 1]) for i in range(B)]
            return xp.concatenate(parts, axis=0)
        if self.slot_on:
            self._slot_stage(ib, ids, weights)
        x16 = xp.repeat(H.astype(xp.float16), s.n_exp_used, axis=0)
        gemv = self.nat_gemv_tbl if nat else (self.q8_gemv_tbl if q8 else self.w4_gemv_tbl)
        y = gemv(ids, x16, rows=2 * s.n_ff_exp, cols=s.n_embd,
                 nblk_row=None if q8 or nat else s.n_embd // 64, ib=ib, which="gu")
        acts = self._swiglu(y, B * s.n_exp_used)
        yd = gemv(ids, acts, rows=s.n_embd, cols=s.n_ff_exp,
                  nblk_row=None if q8 or nat else s.n_ff_exp // 64, ib=ib, which="dn")
        yd = yd.reshape(B, s.n_exp_used, s.n_embd)
        return (yd * wts[:, :, None]).sum(1) * s.exp_scale


    def _verify_body(self, H, prefill=False, taps=False):
        """One pass of B verify rows through all 48 logical visits, MoE grouped per visit.

        Exactness contract (the greedy parity gate): every row runs the single-token
        kernels in the same order and the same shapes as replay(); the accumulation
        order inside a row never changes, so logits rows are bitwise those of B
        sequential replays. What differs is scheduling only:

        - The window's rows share one KV ring and one conv state per layer. Within a
          visit a row runs its streams, K/V convs, ring stores, attention, post
          convolution and MLP input in row order (state chains demand it); these are
          exactly replay()'s launches.
        - The visit's B MoE calls become ONE moe_grouped() call: every row's MLP
          input at this visit depends only on ring rows at or before its own and on
          the previous visit's outputs, never on any row's MoE of this visit, so the
          visit's experts are read once for the whole window (the measured ~45-59%
          byte saving).
        - After the grouped MoE each row's post-MLP convolution runs in row order,
          leaving the shared state as B sequential replays would.

        Returns (logits_rows, conv_snaps, tap_snaps). conv_snaps[il][r] is layer il's
        four conv states after row r's writes at that visit — commit n restores
        conv_snaps[il][n-1] for every visit, which is exactly the state B sequential
        replays would have left; tap_snaps[r] is the tap buffer after row r. The
        interleaved pass overwrites row r's shared state with rows r+1..B-1, so the
        snapshots are what makes a partial commit exact (about 8 MB at B=8).
        verify_draft captures KV undo rows and ring positions around this call.
        """
        s, xp = self.s, self.xp
        B = int(H.shape[0])
        p0 = self._position(0)
        # the captured graph bakes position 0's full-attention log scale; a verify
        # window must produce the logits the graph path would, so eager attention
        # runs under the same convention for the duration of the body
        self._graph_logscale = True
        self._dpv = not prefill        # dp4a: verify rows run the decode kernels' math (prefill windows stay fp32)
        try:
            return self._verify_body_inner(H, B, p0, prefill, taps)
        finally:
            self._graph_logscale = False
            self._dpv = False

    def _prefill_visit(self, il, ib, W, Hs, blocks, messages, p0, B, tap_snaps, want_taps):
        """One layer visit of a prefill window with every per-row small op fused across the rows
        (INK2_PREFILL_BATCH): block attention residual (res_attn_q0_rows), message gates (the batch gate
        kernels), rms, short convs (dwconv_seq: history chained inside the launch). Same kernels and
        per-row arithmetic as the per-row loop of _verify_body_inner, so bitwise equal. Returns the next Hs."""
        xp = self.xp
        if il in DSPARK_TAP_VISITS:                    # the drafter's tap, as decode() writes it
            for r in range(B):
                h = Hs[r]
                self.dspark_taps[DSPARK_TAP_VISITS[il]] = h
                if want_taps:
                    if tap_snaps[r] is None:
                        tap_snaps[r] = self.xp.zeros_like(self.dspark_taps)
                    tap_snaps[r][DSPARK_TAP_VISITS[il]] = h
        Hst = xp.stack(Hs)
        if il == 0:
            q_in, k_in, v_in = Hst, None, None
        else:
            q = W["attn_res_q"]
            res = self._res_attn_rows(blocks, Hs, q if q.ndim == 2 else q[None, :])
            if q.ndim == 2:
                q_in, k_in, v_in = res[0], res[1], res[2]
            else:
                q_in, k_in, v_in = res[0], None, None
        if messages is not None:
            k_in = self._gate_merge_batch(q_in if k_in is None else k_in, messages[1], ib, "k", B)
            v_in = self._gate_merge_batch(q_in if v_in is None else v_in, messages[2], ib, "v", B)
            q_in = self._gate_merge_batch(q_in, messages[0], ib, "attn", B)
        self.pos = p0 + B - 1
        self.pos_dev[0] = p0 + B - 1
        def _begin(r):                                  # per-row attention kernels read the row's position
            self.pos = p0 + r
            self.pos_dev[0] = p0 + r
        A = self.attention_rows(il, q_in, k_in, v_in, B, _begin, None,
                                **({"win_p0": p0} if self.prefill_attn else {}))
        pc = self._dwconv_seq(self.pconv[il], W["attn_post_conv"], A)
        if starts_residual_block(il):
            for r in range(B):
                blocks[r].append(Hs[r])
            resid = pc
        else:
            resid = Hst + pc
        resids = [resid[r] for r in range(B)]
        fq = W["ffn_res_q"]
        mlp_in = self._res_attn_rows(blocks, resids, fq if fq.ndim == 2 else fq[None, :])[0]
        if messages is not None:
            mlp_in = self._gate_merge_batch(mlp_in, messages[3], ib, "mlp", B)
        m = self.moe_grouped(ib, self._mlp_input(ib, mlp_in), stream=bool(self.prefill_stream))
        mc = self._dwconv_seq(self.mconv[il], W["ffn_post_conv"], m)
        Hn = resid + mc
        return [Hn[r] for r in range(B)]

    def _verify_body_inner(self, H, B, p0, prefill=False, taps=False):
        """prefill=True (prefill_rows): committed window, no rollback state - no conv or
        undo snapshots; the output head runs for the last row only (taps=True also keeps
        every row's tap snapshot, which needs each row's normed output but not its logits;
        the last row's logits go straight into logits_buf). Returns (None, None, tap_snaps)."""
        s, xp = self.s, self.xp
        Hs = [H[i] for i in range(B)]
        blocks = [[] for _ in range(B)]
        loop = self.loop_state
        logits_rows = None if prefill else xp.empty((B, self.logits_buf.shape[0]), xp.float32)
        want_taps = (not prefill) or taps
        # per (visit, row) conv snapshots: commit n must leave every layer's shared
        # conv state as row n-1's replay would, and the interleaved pass overwrites
        # row r's state with rows r+1..B-1. ~20 KB per layer copy, ~8 MB at B=8.
        conv_keys = ("kconv", "vconv", "pconv", "mconv")
        partial = {}                       # (visit, row) -> k/v/p conv states mid-visit
        conv_snaps = [[None] * B for _ in range(s.n_logical)]
        tap_snaps = [None] * B
        for il in range(s.n_logical):
            ib = s.loop.logical_to_stored(il)
            self._cur_il = il
            W = self.W[ib]
            Hs, blocks = loop.begin(il, Hs, blocks, lambda bs: [list(b) for b in bs])
            if prefill and self._stage_req and ib in self.nat and self._stage_ready():
                self._stage_visit_begin(il)             # host -> card expert copies run under this visit's attention
            messages = None
            if il in loop.later:                        # the layer's four messages, per row
                if prefill and self.prefill_batch and xp is not np:
                    messages = self._res_attn_rows([b[loop.beyond:] for b in loop.stack[0]],
                                                   loop.stack[1], self.LOOP[ib]["msg_query"])
                else:
                    messages = self._messages_batch([b[loop.beyond:] for b in loop.stack[0]],
                                                    loop.stack[1], ib, B)
            if prefill and self.prefill_batch and xp is not np:
                Hs = self._prefill_visit(il, ib, W, Hs, blocks, messages, p0, B, tap_snaps, want_taps)
                continue
            mlp_rows = []
            entries = []
            resids = []
            ins = []
            for r in range(B):
                self.pos = p0 + r
                h = Hs[r]
                if il in DSPARK_TAP_VISITS:            # the drafter's tap, as decode() writes it
                    self.dspark_taps[DSPARK_TAP_VISITS[il]] = h
                    if want_taps:        # row r's own tap; the head tap joins after the head
                        if tap_snaps[r] is None:
                            tap_snaps[r] = self.xp.zeros_like(self.dspark_taps)
                        tap_snaps[r][DSPARK_TAP_VISITS[il]] = h
                if il == 0:
                    q_in, k_in, v_in = h, None, None
                else:
                    q = W["attn_res_q"]
                    res = self._res_attn(blocks[r], h, q if q.ndim == 2 else q[None, :])
                    if q.ndim == 2:
                        q_in, k_in, v_in = res[0], res[1], res[2]
                    else:
                        q_in, k_in, v_in = res[0], None, None
                if messages is not None:
                    k_in = self._gate_merge(q_in if k_in is None else k_in, messages[1][r], ib, "k")
                    v_in = self._gate_merge(q_in if v_in is None else v_in, messages[2][r], ib, "v")
                    q_in = self._gate_merge(q_in, messages[0][r], ib, "attn")
                entries.append(h)
                ins.append((q_in, k_in, v_in))
            # the graph's captured attention kernels: attention() eager uses a
            # CuPy einsum whose accumulation order differs from attn_scores —
            # measured 0.38 logits delta; attention_rows runs the same kernel
            # sequence the graph replays (dense projections batched across rows,
            # bitwise k=B == k=1), so rows are bitwise. It stores K/V via pos_dev,
            # set per row.
            def _begin(r):
                self.pos = p0 + r
                self.pos_dev[0] = p0 + r

            def _end(r):
                # k/v conv state: written by this row's attention (the k/v dynamic
                # or static convolutions) — capture NOW, before row r+1's attention
                # overwrites them. pconv is captured after the post-attention write
                # below; mconv after the post-MLP write in the grouped loop. A
                # snapshot taken only at the end of the visit would hold the LAST
                # row's k/v conv state for every row (measured 7.23 kconv delta on
                # the very first committed window).
                partial[(il, r)] = {
                    "kconv": self.xp.array(self.kconv[il], copy=True),
                    "vconv": self.xp.array(self.vconv[il], copy=True),
                }
            A = self.attention_rows(il, [i[0] for i in ins], [i[1] for i in ins],
                                    [i[2] for i in ins], B, _begin, None if prefill else _end,
                                    **({"win_p0": p0} if prefill and self.prefill_attn else {}))
            for r in range(B):
                self.pos = p0 + r
                pc, self.pconv[il] = self._dwconv(self.pconv[il], W["attn_post_conv"], A[r])
                if not prefill:
                    partial[(il, r)]["pconv"] = self.xp.array(self.pconv[il], copy=True)
                if starts_residual_block(il):
                    blocks[r].append(entries[r])
                    resid = pc
                else:
                    resid = entries[r] + pc
                resids.append(resid)
                fq = W["ffn_res_q"]
                mlp_in = self._res_attn(blocks[r], resid, fq if fq.ndim == 2 else fq[None, :])[0]
                if messages is not None:
                    mlp_in = self._gate_merge(mlp_in, messages[3][r], ib, "mlp")
                mlp_rows.append(self._mlp_input(ib, mlp_in))
            if prefill and self.prefill_stream:
                m = self.moe_grouped(ib, xp.stack(mlp_rows), stream=True)
            else:
                m = self.moe_grouped(ib, xp.stack(mlp_rows))
            Hs = []
            for r in range(B):
                mc, self.mconv[il] = self._dwconv(self.mconv[il], W["ffn_post_conv"], m[r])
                Hs.append(resids[r] + mc)
                # the post-MLP write is the layer's last conv write for this row;
                # merge it with the k/v/partial states captured in the row loop
                if not prefill:
                    part = partial[(il, r)]
                    conv_snaps[il][r] = (part["kconv"], part["vconv"], part["pconv"],
                                         self.xp.array(self.mconv[il], copy=True))
        for r in range(B):
            if prefill and r != B - 1 and not taps:
                continue
            self.pos = p0 + r
            out = rms(self._res_attn(blocks[r], Hs[r], self.output_res_q)[0],
                      self.eps, self.out_norm)
            if prefill:
                if r == B - 1:                          # replay()'s head, into logits_buf itself
                    self._q8_gemv(self.out_w_q8, out.astype(xp.float16), self.logits_buf, 201024, 2304)
                    self.logits_buf /= 30.0
                    xp.tanh(self.logits_buf, out=self.logits_buf)
                    self.logits_buf *= 30.0
            else:
                ol = out.astype(xp.float16)
                row = xp.empty(self.logits_buf.shape[0], xp.float32)
                self._q8_gemv(self.out_w_q8, ol, row, 201024, 2304)
                row /= 30.0
                xp.tanh(row, out=row)
                row *= 30.0
                logits_rows[r] = row
            if hasattr(self, "dspark_taps"):
                self.dspark_taps[3] = out              # the head tap, as decode() leaves it
                snap = tap_snaps[r]
                if not want_taps:
                    pass
                elif snap is not None:
                    snap[3] = out                      # the snapshot owns its own copy
                else:
                    tap_snaps[r] = self.xp.array(self.dspark_taps, copy=True)
        self.pos = p0 + B - 1
        if hasattr(self, "gpos"):
            self.gpos = self.pos
            self.pos_dev[0] = self.pos
        if hasattr(self, "bpos_dev"):
            self.bpos_dev[0] = self.pos
        return logits_rows, conv_snaps, tap_snaps

    _stage_req, _stage_dirty, _stage_cfg = False, False, None
    route_cfg = route_cnt = _ktrim = hostcap = None       # INK2_ROUTE_EXP / INK2_HOST_RAM_MB state (set in __init__ when enabled)

    def prefill_rows(self, toks, taps=False, stage=False):
        """Run ``len(toks) <= PREFILL_ROWS`` consecutive prompt tokens (positions gpos..)
        through all 48 visits as ONE window and commit them all: the state and logits_buf
        are bitwise those of len(toks) replay() calls. The window body is the verify
        body's (every row's kernels in replay()'s order, each visit's experts read once),
        minus everything rollback needs: no KV undo rows, no per-visit conv snapshots (the
        row-sequential convs end as the last row leaves them), and the 201k-row output
        head runs for the last row only. taps=True returns each row's drafter taps (the
        dspark_taps array after that token, as replay() leaves it); otherwise None."""
        toks = [int(t) for t in toks]
        B = len(toks)
        if B < 1 or B > max(PREFILL_ROWS, VERIFY_ROWS):
            raise ValueError("prefill_rows takes 1..%d tokens, got %d" % (PREFILL_ROWS, B))
        if getattr(self, "_active_verify", None) is not None:
            raise RuntimeError("a verify transaction is already active")
        p0 = self._position(0)
        if p0 < 0 or p0 + B > self.max_ctx:
            raise ValueError("prefill rows [%d, %d) exceed context %d" % (p0, p0 + B, self.max_ctx))
        self._stage_req = bool(stage)
        try:
            _, _, tap_rows = self._verify_body(self.embed_rows(toks), prefill=True, taps=taps)
        finally:
            self._stage_req = False
            if getattr(self, "_stg_plans", None):
                self._stg_plans.clear()
        if self._stage_dirty:                  # the window used the decode slot region as staging: the cache is empty again
            self._stage_dirty = False
            self.slot_reset()
        self._set_position(p0 + B)
        return tap_rows if taps else None

    def build_graph_verify(self, bmax=None):
        """Capture the multi-row verify body for widths 2..bmax (one graph each).

        Replays via `self.vgraphs[B].launch()`: write `vtok_dev`/`vpos_dev`, launch,
        then read `vlogits_buf`, the per-(visit, row) conv snapshot buffers
        `vk/vp/vm_snap[il][r]` and `vtaps[r]`. Shapes are fixed per graph; tokens and
        the window base position are device inputs (vpos[r] = p0 + r, written by the
        host before the launch). The eager `_verify_body` remains the fallback and
        the exactness reference. `build_graph` must have run first (shared kernels).
        bmax defaults to the largest draft width the spec path can request
        (INK2_SPEC_K + 1, capped at VERIFY_ROWS-1): each width is a full step's
        capture pool, and widths beyond the drafter's reach are never launched."""
        xp = self.xp
        if bmax is None:
            k = int(os.environ.get("INK2_SPEC_K", "3"))
            bmax = min(VERIFY_ROWS - 1, max(2, k + 1))
        bmax = max(2, min(int(bmax), VERIFY_ROWS - 1))
        mod = xp.RawModule(code=_NVFP4_SRC)
        self._kscatter = mod.get_function("scatter_pos")
        self._kembed_b2 = mod.get_function("embed_row_batch")
        self.vtok_dev = xp.zeros(VERIFY_ROWS, xp.int32)
        self.vpos_dev = xp.zeros(VERIFY_ROWS, xp.int32)
        self.vemb_buf = xp.zeros((VERIFY_ROWS, self.s.n_embd), xp.float32)
        self.vlogits_buf = xp.zeros((VERIFY_ROWS, self.logits_buf.shape[0]), xp.float32)
        self.vgraphs = {}
        self.vsnap_by_b = {}                 # width -> its own fixed snapshot buffers
        self.vtaps_by_b = {}
        self._verify_pools = []              # pools of the captured verify bodies
        self.vgraphs_ready = False
        # The drafter's weights are allocated after this (DSparkDrafterGPU, sized by
        # reserve_bytes) and the arena plan's own 640 MiB slack covers the single
        # graph and tables — so the verify graphs may use only what is left after
        # re-arming the drafter's reservation and a small working margin.
        free_now, _ = xp.cuda.runtime.memGetInfo()
        allowance = max(0, free_now - self._drafter_reserve - (96 << 20))
        # widest first: the common case (spec_k=3) launches width 4; narrower
        # windows are cheaper. Each width's capture pool is retained (the graph's
        # nodes keep its temporaries), so capture until the allowance runs out and
        # keep what fits — the eager body remains the fallback for the rest.
        for B in range(bmax, 1, -1):
            if allowance < (48 << 20):
                print("verify graphs: allowance exhausted (%d MiB left)" % (allowance >> 20))
                break
            self._vcur = B
            # fixed per-(visit, row) conv snapshot buffers, written inside the graph
            self.vk_snap = [[xp.zeros_like(self.kconv[il]) for _ in range(B)]
                            for il in range(self.s.n_logical)]
            self.vv_snap = [[xp.zeros_like(self.vconv[il]) for _ in range(B)]
                            for il in range(self.s.n_logical)]
            self.vp_snap = [[xp.zeros_like(self.pconv[il]) for _ in range(B)]
                            for il in range(self.s.n_logical)]
            self.vm_snap = [[xp.zeros_like(self.mconv[il]) for _ in range(B)]
                            for il in range(self.s.n_logical)]
            self.vtaps = (xp.zeros((B,) + self.dspark_taps.shape, xp.float32)
                          if hasattr(self, "dspark_taps") else None)
            self.vsnap_by_b[B] = (self.vk_snap, self.vv_snap, self.vp_snap, self.vm_snap)
            self.vtaps_by_b[B] = self.vtaps
            try:
                free_before, _ = xp.cuda.runtime.memGetInfo()
                self.vgraphs[B] = self._capture(lambda B=B: self._graph_body_verify(B))
                self._verify_pools.append(self._graph_pools[-1])
                free_after, _ = xp.cuda.runtime.memGetInfo()
                allowance -= max(0, free_before - free_after)
            except Exception as e:
                if "out of memory" not in str(e).lower() and "memoryallocation" not in str(e).lower().replace("_", ""):
                    raise
                print("verify graph width %d: out of VRAM, skipped" % B)
                self.vgraphs.pop(B, None)
                self._graph_pools[-1].free_all_blocks()
                self._graph_pools.pop()
                break
        self.vgraphs_ready = bool(self.vgraphs)
        print("verify graphs captured: widths %s" % (sorted(self.vgraphs, reverse=True) or "none"))

    def release_verify_graphs(self):
        """Free the captured verify graphs and their pools (the eager body remains).
        For paths that need the card slack back — a second drafter, bigger batch
        state. `build_graph_verify` can rebuild them; until then `verify_draft`
        runs the eager body."""
        self.vgraphs_ready = False
        self.vgraphs = {}
        self.vsnap_by_b = {}
        self.vtaps_by_b = {}
        while self._verify_pools:
            self._verify_pools.pop().free_all_blocks()

    def _graph_body_verify(self, B):
        self._dpv = True               # dp4a: same decode-kernel math per row as _verify_body (non-prefill)
        try:
            return self._graph_body_verify_inner(B)
        finally:
            self._dpv = False

    def _graph_body_verify_inner(self, B):
        """Captured `_verify_body` for a fixed B: the same kernel sequence in the
        same order (bitwise parity with replay, as proven for the eager body), but
        positions come from `vpos_dev` through one `scatter_pos` per (row, visit)
        and every output lands in a fixed buffer."""
        s, xp = self.s, self.xp
        # THIS width's snapshot buffers, resolved once: the captured graph records
        # these exact pointers (reading self.vk_snap at replay would pick up whatever
        # width was captured last)
        vk, vv_s, vp, vm = self.vsnap_by_b[B]
        self._kembed_b2((int((s.n_embd // 32 + 255) // 256), B), (256,),
                        (self.emb_q8, self.vtok_dev, self.vemb_buf,
                         xp.int32(s.n_embd), xp.int32(B)))
        Hn = self._rms_k(self.vemb_buf, self.emb_norm)
        Hs = [Hn[i] for i in range(B)]
        blocks = [[] for _ in range(B)]
        loop = self.loop_state
        for il in range(s.n_logical):
            ib = s.loop.logical_to_stored(il)
            self._cur_il = il
            W = self.W[ib]
            Hs, blocks = loop.begin(il, Hs, blocks, lambda bs: [list(b) for b in bs])
            messages = None
            if il in loop.later:
                messages = self._messages_batch([b[loop.beyond:] for b in loop.stack[0]],
                                                loop.stack[1], ib, B)
            mlp_rows = []
            entries = []
            resids = []
            ins = []
            for r in range(B):
                h = Hs[r]
                if self.vtaps is not None and il in DSPARK_TAP_VISITS:   # the drafter's tap, row r
                    self.vtaps[r][DSPARK_TAP_VISITS[il]] = h
                if il == 0:
                    q_in, k_in, v_in = h, None, None
                else:
                    q = W["attn_res_q"]
                    res = self._res_attn(blocks[r], h, q if q.ndim == 2 else q[None, :])
                    if q.ndim == 2:
                        q_in, k_in, v_in = res[0], res[1], res[2]
                    else:
                        q_in, k_in, v_in = res[0], None, None
                if messages is not None:
                    k_in = self._gate_merge(q_in if k_in is None else k_in, messages[1][r], ib, "k")
                    v_in = self._gate_merge(q_in if v_in is None else v_in, messages[2][r], ib, "v")
                    q_in = self._gate_merge(q_in, messages[0][r], ib, "attn")
                entries.append(h)
                ins.append((q_in, k_in, v_in))
            # row r's position for attention's masks and ring stores
            def _begin(r):
                self._kscatter((1,), (1,), (self.vpos_dev, xp.int32(r), self.pos_dev))

            def _end(r):
                # row r's k/v conv state: written by this row's attention — copy NOW,
                # before row r+1's attention overwrites it (the eager body's lesson)
                vk[il][r][...] = self.kconv[il]
                vv_s[il][r][...] = self.vconv[il]
            A = self.attention_rows(il, [i[0] for i in ins], [i[1] for i in ins],
                                    [i[2] for i in ins], B, _begin, _end)
            for r in range(B):
                h = Hs[r]
                pc, self.pconv[il] = self._dwconv(self.pconv[il], W["attn_post_conv"], A[r])
                vp[il][r][...] = self.pconv[il]
                if starts_residual_block(il):
                    blocks[r].append(entries[r])
                    resid = pc
                else:
                    resid = entries[r] + pc
                resids.append(resid)
                fq = W["ffn_res_q"]
                mlp_in = self._res_attn(blocks[r], resid, fq if fq.ndim == 2 else fq[None, :])[0]
                if messages is not None:
                    mlp_in = self._gate_merge(mlp_in, messages[3][r], ib, "mlp")
                mlp_rows.append(self._mlp_input(ib, mlp_in))
            m = self.moe_grouped(ib, xp.stack(mlp_rows))
            Hs = []
            for r in range(B):
                mc, self.mconv[il] = self._dwconv(self.mconv[il], W["ffn_post_conv"], m[r])
                Hs.append(resids[r] + mc)
                vm[il][r][...] = self.mconv[il]
        for r in range(B):
            self._kscatter((1,), (1,), (self.vpos_dev, xp.int32(r), self.pos_dev))
            out = rms(self._res_attn(blocks[r], Hs[r], self.output_res_q)[0],
                      self.eps, self.out_norm)
            ol = out.astype(xp.float16)
            row = self.vlogits_buf[r]
            self._q8_gemv(self.out_w_q8, ol, row, 201024, 2304)
            row /= 30.0
            xp.tanh(row, out=row)
            row *= 30.0
            if self.vtaps is not None:
                self.vtaps[r][3] = out

    def _verify_body_captured(self, B):
        """Replay the captured verify graph for `B` rows; results live in the fixed
        buffers (`vlogits_buf`, `vk/vv/vp/vm_snap`, `vtaps`) until the next launch."""
        self.vgraphs[B].launch()

    def _stage_ready(self):
        """INK2_PREFILL_STAGE: prefill windows copy each visit's expert union host -> card once (DMA, side stream) and run the
        grouped kernels from VRAM, instead of reading the pinned arena from inside the kernels. The staging area is the decode
        slot region (its cache is emptied by slot_reset after the window). False when native slots are off, or when the region
        cannot hold one visit's host-resident experts (a small INK2_SLOT_MB)."""
        if getattr(self, "_stage_cfg", None) is None:
            xp = self.xp
            ok = bool(self.nat and self.slot_on and self.host_registered and self.nat_classes
                      and os.environ.get("INK2_PREFILL_STAGE", "1") == "1")
            if ok:
                self._stage_base = min(c["bg"] for c in self.nat_classes)
                self._tg0 = xp.asnumpy(self.off_tbl_gu0).astype(np.int64)
                self._td0 = xp.asnumpy(self.off_tbl_dn0).astype(np.int64)
                half, _ = self._stage_geometry()
                ok = half <= self.arena_nat.size - 256 - self._stage_base
            if ok:
                self._stg_stream = xp.cuda.Stream(non_blocking=True)
            self._stage_cfg = ok
        return self._stage_cfg

    def _stage_geometry(self):
        """staging buffers inside the decode slot region: every host-resident expert of a block (all of them, not the window's
        union: a 512-row window touches nearly all 128) is copied BEFORE the visit's routing is known, so the copy of visit
        il+1 overlaps visit il's compute. Two buffers (INK2_STAGE_AHEAD=1, default) when two visits' worst case fits the
        region, else one (copy issued at the MoE, nothing overlaps). Returns (buffer bytes, number of buffers)."""
        g = getattr(self, "_stg_geom", None)
        if g is None:
            need = 0
            for ib, n in self.nat.items():
                miss = int((self._tg0[ib] < 0).sum())
                need = max(need, miss * (n["per_g"] + n["per_d"]))
            half = (need + 255) // 256 * 256
            avail = self.arena_nat.size - 256 - self._stage_base
            nbuf = 2 if (os.environ.get("INK2_STAGE_AHEAD", "1") == "1" and 2 * half <= avail) else 1
            g = self._stg_geom = (half, nbuf)
            self._stg_free = [None] * nbuf
            self._stg_plans = {}
        return g

    def _stage_plan(self, il):
        """Issue (once) the host -> card copies of every host-resident expert of logical layer il's block into buffer il % nbuf
        on the staging stream, gu block first then dn, after the buffer's previous user's kernels. Returns the plan: the
        (1, 128) offset tables and the events of the gu / dn copies."""
        plan = self._stg_plans.get(il)
        if plan is not None:
            return plan
        xp, s = self.xp, self.s
        half, nbuf = self._stage_geometry()
        ib = s.loop.logical_to_stored(il)
        n = self.nat[ib]
        tg0, td0 = self._tg0[ib], self._td0[ib]
        miss = [int(e) for e in np.nonzero(tg0 < 0)[0]]
        pg, pd = n["per_g"], n["per_d"]
        buf = il % nbuf
        base = self._stage_base + buf * half
        assert len(miss) * (pg + pd) <= half
        tg = np.array(tg0, np.int64).reshape(1, 128)
        td = np.array(td0, np.int64).reshape(1, 128)
        for i, e in enumerate(miss):
            tg[0, e] = base + i * pg
            td[0, e] = base + len(miss) * pg + i * pd
        cs = self._stg_stream
        if self._stg_free[buf] is not None:
            cs.wait_event(self._stg_free[buf])              # the buffer's previous visit is done with it
        dst, host = self.arena_nat.data.ptr, self.host_arena
        ev1, ev2 = xp.cuda.Event(), xp.cuda.Event()
        if self.hostcap is not None:                       # resident experts from the arena, the rest read from NVMe
            mc = lambda d_, s_, n_: xp.cuda.runtime.memcpyAsync(d_, s_, n_, 1, cs.ptr)      # noqa: E731
            self.hostcap.stage_copy(ib, miss, 0, dst + base, pg, cs.ptr, mc)
            ev1.record(cs)
            self.hostcap.stage_copy(ib, miss, 1, dst + base + len(miss) * pg, pd, cs.ptr, mc)
            ev2.record(cs)
        else:
            for i, e in enumerate(miss):
                xp.cuda.runtime.memcpyAsync(dst + base + i * pg, host + (-int(tg0[e]) - 1), pg, 1, cs.ptr)
            ev1.record(cs)
            for i, e in enumerate(miss):
                xp.cuda.runtime.memcpyAsync(dst + base + len(miss) * pg + i * pd, host + (-int(td0[e]) - 1), pd, 1, cs.ptr)
            ev2.record(cs)
        plan = self._stg_plans[il] = (xp.asarray(tg), xp.asarray(td), ev1, ev2, buf)
        return plan

    def _stage_visit_begin(self, il):
        """prefill window, top of visit il: have visit il's copy in flight and, with two buffers, visit il+1's too"""
        self._stage_il = il
        _, nbuf = self._stage_geometry()
        if il == 0:                                   # the window's first copy waits for everything before it (a replay's slot staging
            e0 = self.xp.cuda.Event()                 # writes this very region from another stream); the copy stream is in order after it
            e0.record(self.xp.cuda.get_current_stream())
            self._stg_stream.wait_event(e0)
        self._stage_plan(il)
        if nbuf > 1 and il + 1 < self.s.n_logical:
            self._stage_plan(il + 1)

    def _moe_native_staged(self, ib, H, ids, wts):
        xp, s = self.xp, self.s
        B = int(H.shape[0])
        il = self._stage_il
        tg_d, td_d, ev1, ev2, buf = self._stage_plan(il)
        del self._stg_plans[il]
        cur = xp.cuda.get_current_stream()
        x16 = xp.repeat(H.astype(xp.float16), s.n_exp_used, axis=0)
        cur.wait_event(ev1)
        y = self.nat_gemv_tbl(ids, x16, rows=2 * s.n_ff_exp, cols=s.n_embd, ib=ib, which="gu", grouped=True, tbl=tg_d, tib=0)
        acts = self._swiglu(y, B * s.n_exp_used)
        cur.wait_event(ev2)
        yd = self.nat_gemv_tbl(ids, acts, rows=s.n_embd, cols=s.n_ff_exp, ib=ib, which="dn", grouped=True, tbl=td_d, tib=0)
        free = xp.cuda.Event()
        free.record(cur)
        self._stg_free[buf] = free                          # the next user of this buffer waits for these kernels
        self._stage_dirty = True
        return (yd.reshape(B, s.n_exp_used, s.n_embd) * wts[:, :, None]).sum(1) * s.exp_scale

    def _norm_wts8(self, wts):
        """wts[b] / (sum(wts[b]) + 1e-20) for every row of (B, 8) fp32 in one launch. The sum is the pairwise
        tree ((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7)) CuPy's one-dimensional 8-element reduction uses (measured), so every row
        is bitwise the per-row ``wts[slot] / (wts[slot].sum() + 1e-20)``."""
        xp = self.xp
        if self._knw is None:
            self._knw = xp.RawModule(code=_NVFP4_SRC).get_function("norm_wts8")
        wts = xp.ascontiguousarray(wts, xp.float32)
        B = int(wts.shape[0])
        out = xp.empty_like(wts)
        self._knw((int((B + 63) // 64),), (64,), (wts, out, xp.int32(B)))
        return out

    def moe_grouped(self, ib, H, stream=False):
        """Verify-window MoE: B rows route once, unique experts read once.

        Same contract as B calls of moe(): row i's output is its top-8 experts'
        softcapped-SwiGLU output, weighted and scaled. The grouped GEMVs read each
        unique expert's weights once and apply them to every member row, so a
        window whose rows share experts costs the union's bytes, not the union's
        sum over rows (measured: ~55% of 4*8 at a 4-row window on real text)."""
        xp = self.xp
        B = int(H.shape[0])
        if B == 1:
            return self.moe(ib, H[0])[None, :]
        s = self.s
        W = self.W[ib]
        logits = self._router_logits(ib, H)
        scores = 1.0 / (1.0 + xp.exp(-logits))
        biased = scores + (W["exp_bias"] if "exp_bias" in W else 0)
        top = xp.argsort(biased, axis=1)[:, ::-1][:, :s.n_exp_used]
        wts = xp.take_along_axis(scores, top, axis=1)
        # moe()'s per-row one-dimensional reduction (CuPy's axis-1 reduction uses a
        # different floating-point order, and the delta accumulates in the
        # recurrent convolution state); the greedy parity gate holds for B>1 too,
        # so the loop stays on the GPU path as moe_batch does.
        if self.prefill_batch and s.n_exp_used == 8 and wts.dtype == xp.float32:
            wts = self._norm_wts8(wts)                              # the same sums in one launch
        else:
            for slot in range(B):
                wts[slot] = wts[slot] / (wts[slot].sum() + 1e-20)
        ids = xp.ascontiguousarray(top.reshape(-1), xp.int64)      # (B*8,)
        if self.route_cfg is not None:
            wts = xp.ascontiguousarray(wts, xp.float32)
            self._route_trim(ids, wts.reshape(-1), B)
        if (not stream) and getattr(self, "slot_on", False) and getattr(self, "host_registered", False):
            # stage the window's host-tier misses into slots first, as moe() does: the grouped
            # GEMVs otherwise read every host-tier expert over PCIe inside the kernel
            # (measured 2.8x the single-token expert time per row)
            self._slot_stage(ib, ids, xp.ascontiguousarray(wts.reshape(-1), xp.float32))
        q8 = self.host_registered and self.experts[ib].ty == 8
        if ib in self.nat and stream and self._stage_req and self._stage_ready():
            return self._moe_native_staged(ib, H, ids, wts)
        if ib in self.nat:
            # native experts: the decode kernel per pick for verify AND prefill windows (row-independent
            # quant + dot, so every row is bitwise a decode row; row-major work order shares L2 across picks)
            x16 = xp.repeat(H.astype(xp.float16), s.n_exp_used, axis=0)
            y = self.nat_gemv_tbl(ids, x16, rows=2 * s.n_ff_exp, cols=s.n_embd, ib=ib, which="gu", grouped=stream)
            yd = self.nat_gemv_tbl(ids, self._swiglu(y, B * s.n_exp_used), rows=s.n_embd, cols=s.n_ff_exp, ib=ib,
                                   which="dn", grouped=stream)
            return (yd.reshape(B, s.n_exp_used, s.n_embd) * wts[:, :, None]).sum(1) * s.exp_scale
        if stream and self.prefill_gemm:
            y = self.expert_gemm(ids, H.astype(xp.float16), 2 * s.n_ff_exp, s.n_embd, ib, "gu", s.n_exp_used, q8)
            acts = self._swiglu(y, B * s.n_exp_used)
            yd = self.expert_gemm(ids, acts, s.n_embd, s.n_ff_exp, ib, "dn", 1, q8)
            yd = yd.reshape(B, s.n_exp_used, s.n_embd)
            return (yd * wts[:, :, None]).sum(1) * s.exp_scale
        Mw = (PREFILL_STREAM_M,) if stream else ()
        x16 = xp.repeat(H.astype(xp.float16), s.n_exp_used, axis=0)  # (B*8, embd)
        if self.dp4a and self._dpv and not stream:
            # dp4a: the decode kernels per pick (row-independent quant + dot), so a verified row is bitwise a decode row
            gemv = self.q8_gemv_tbl if q8 else self.w4_gemv_tbl
            y = gemv(ids, x16, rows=2 * s.n_ff_exp, cols=s.n_embd, nblk_row=None if q8 else s.n_embd // 64, ib=ib, which="gu")
            yd = gemv(ids, self._swiglu(y, B * s.n_exp_used), rows=s.n_embd, cols=s.n_ff_exp,
                      nblk_row=None if q8 else s.n_ff_exp // 64, ib=ib, which="dn")
            yd = yd.reshape(B, s.n_exp_used, s.n_embd)
            return (yd * wts[:, :, None]).sum(1) * s.exp_scale
        if q8:
            y = self.q8_gemv_grouped(ids, x16, 2 * s.n_ff_exp, s.n_embd, ib, "gu")
        else:
            # unique experts read once for up to 4 member rows (bitwise = w4_gemv_tbl per pick)
            y = self.w4_gemv_tbl_multi(ids, x16, 2 * s.n_ff_exp, s.n_embd, s.n_embd // 64, ib, "gu", *Mw)
        acts = self._swiglu(y, B * s.n_exp_used)
        if q8:
            yd = self.q8_gemv_grouped(ids, acts, s.n_embd, s.n_ff_exp, ib, "dn")
        else:
            yd = self.w4_gemv_tbl_multi(ids, acts, s.n_embd, s.n_ff_exp, s.n_ff_exp // 64, ib, "dn", *Mw)
        yd = yd.reshape(B, s.n_exp_used, s.n_embd)
        return (yd * wts[:, :, None]).sum(1) * s.exp_scale

    def build_graph_batch(self, B=None):
        """Capture B independent decode slots in one graph."""
        xp = self.xp
        B = int(B or self.batch_slots)
        self.graph_batch_B = B
        mod = xp.RawModule(code=_NVFP4_SRC)
        self._kembed_b = mod.get_function("embed_row_batch")
        self.btoks_dev = xp.zeros(B, xp.int32)
        self.bemb_buf = xp.zeros((B, self.s.n_embd), xp.float32)
        self.blogits_buf = xp.zeros((B, 201024), xp.float32)
        self._kgmb = self._kdwb = self._krelb = self._kattnb = None
        self._kstoreb = None
        self.graph_batch = self._capture(lambda: self._graph_body_batch(B))
        print("batch graph captured (%d slots)" % B)

    def _graph_body_batch(self, B):
        s, xp = self.s, self.xp
        self._kembed_b((int((s.n_embd // 32 + 255) // 256), B), (256,),
                       (self.emb_q8, self.btoks_dev, self.bemb_buf, xp.int32(s.n_embd), xp.int32(B)))
        H = self._rms_k(self.bemb_buf, self.emb_norm)         # the embedding's norm, as embed()
        loop = self.loop_state
        blocks = [[] for _ in range(B)]
        resrows = xp.empty((B, 9, s.n_embd), xp.float32)
        for il in range(s.n_logical):
            ib = s.loop.logical_to_stored(il)
            self._cur_il = il
            W = self.W[ib]
            H, blocks = loop.begin(il, H, blocks, lambda bs: [list(b) for b in bs])
            messages = None
            if il in loop.later:                        # the layer's four messages, per slot
                messages = self._messages_batch([b[loop.beyond:] for b in loop.stack[0]], loop.stack[1], ib, B)
            if il == 0:
                Q_in, K_in, V_in = H, None, None
            else:
                q = W["attn_res_q"]
                Q_in, K_in, V_in = xp.empty((B, s.n_embd), xp.float32), None, None
                for slot in range(B):
                    rows = blocks[slot] + [H[slot]]
                    for ri, row in enumerate(rows):
                        resrows[slot, ri] = row
                    r = self._res_attn_batch(resrows, slot, q, len(rows))
                    if q.ndim == 2:                     # full attention: query, key, value mixes
                        if K_in is None:
                            K_in = xp.empty_like(Q_in); V_in = xp.empty_like(Q_in)
                        Q_in[slot], K_in[slot], V_in[slot] = r[0], r[1], r[2]
                    else:
                        Q_in[slot] = r                 # key and value share the query's input
            if messages is not None:                    # message gates, one pair per stream
                K_in = self._gate_merge_batch(Q_in if K_in is None else K_in, messages[1], ib, "k", B)
                V_in = self._gate_merge_batch(Q_in if V_in is None else V_in, messages[2], ib, "v", B)
                Q_in = self._gate_merge_batch(Q_in, messages[0], ib, "attn", B)
            entry = H
            A = self.attention_batch(il, Q_in, K_in, V_in, B)
            pc = self._dwconv_batch(self.bpconv[il], W["attn_post_conv"], A, B)
            if starts_residual_block(il):
                for slot in range(B):
                    blocks[slot].append(entry[slot])
                resid = pc
            else:
                resid = entry + pc
            fq = W["ffn_res_q"]
            mlp_in = xp.empty_like(resid)
            for slot in range(B):
                rows = blocks[slot] + [resid[slot]]
                for ri, row in enumerate(rows):
                    resrows[slot, ri] = row
                r = self._res_attn_batch(resrows, slot, fq, len(rows))
                mlp_in[slot] = r
            if messages is not None:
                mlp_in = self._gate_merge_batch(mlp_in, messages[3], ib, "mlp", B)
            m = self.moe_batch(ib, self._mlp_input(ib, mlp_in))
            mc = self._dwconv_batch(self.bmconv[il], W["ffn_post_conv"], m, B)
            H = resid + mc
        final = xp.empty_like(H)                           # the output mix, once per slot
        for slot in range(B):
            final[slot] = self._res_attn(blocks[slot], H[slot], self.output_res_q)[0]
        out = self._rms_k(final, self.out_norm)
        self._q8_gemv(self.out_w_q8, out.astype(xp.float16), self.blogits_buf, 201024, 2304, B)
        self.blogits_buf /= 30.0
        xp.tanh(self.blogits_buf, out=self.blogits_buf)
        self.blogits_buf *= 30.0

    def verify_draft(self, anchor, draft):
        """Verify ``[anchor] + draft`` through one multi-row pass, MoE grouped.

        The returned transaction owns device-resident KV undo rows, one device
        convolution checkpoint per input row, and a copy of every logits row.
        Expert caches are deliberately shared and are not rolled back.

        The rows run through ``_verify_body``: every row's kernels and their order
        are replay()'s, so each logits row and every left-behind state (KV rows at
        p0..p0+B-1, conv histories, dspark taps) are those of B sequential replays;
        the visit's experts are read once for the whole window. The undo rows are
        captured BEFORE the pass: the pass writes every row's ring slot.
        """
        if getattr(self, "_active_verify", None) is not None:
            raise RuntimeError("a verify transaction is already active")
        anchor = int(anchor)
        draft = tuple(int(tok) for tok in draft)
        rows = len(draft) + 1
        if rows > VERIFY_ROWS:
            raise ValueError("draft width %d exceeds verify limit %d" % (len(draft), VERIFY_ROWS - 1))
        if not self.kv_caps or rows > min(self.kv_caps):
            raise ValueError("verify rows %d exceed smallest KV ring %d" %
                             (rows, min(self.kv_caps) if self.kv_caps else 0))
        p0 = self._position(0)
        if p0 < 0 or p0 + rows > self.max_ctx:
            raise ValueError("verify rows [%d, %d) exceed context %d" %
                             (p0, p0 + rows, self.max_ctx))

        xp = self.xp
        logits = xp.empty((rows, self.logits_buf.shape[0]), dtype=self.logits_buf.dtype)
        txn = VerifyTransaction(self, p0, anchor, draft, logits,
                                self.logits_buf.copy(), self._conv_checkpoint(), [])
        self._active_verify = txn
        try:
            # undo rows first: the body writes ring slots p0..p0+rows-1 as it goes
            for i in range(rows):
                p = p0 + i
                txn._kv_undo.append(tuple(
                    (self.k[il][p % cap].copy(), self.v[il][p % cap].copy())
                    for il, cap in enumerate(self.kv_caps)))
            if getattr(self, "vgraphs_ready", False) and rows >= 2 and rows in self.vgraphs:
                # captured path: write the window's tokens and base position, launch
                # the width's graph, then read the fixed result buffers. The graph
                # leaves the engine's conv state as the LAST row's (the next commit
                # fixes it from the snapshots); dspark taps are in vtaps.
                for i, tok in enumerate(txn.tokens):
                    self.vtok_dev[i] = int(tok)
                    self.vpos_dev[i] = p0 + i
                self.vgraphs[rows].launch()
                self.pos = p0 + rows - 1
                self.gpos = self.pos
                self.pos_dev[0] = self.pos
                self.bpos_dev[0] = self.pos
                for i in range(rows):
                    txn.logits[i] = self.vlogits_buf[i]
                    # per-(visit, row) snapshots in the same format as the eager body;
                    # COPIES, not references: the next verify launch overwrites the
                    # fixed buffers, and a commit may happen after that
                    vk, vv_s, vp, vm = self.vsnap_by_b[rows]
                    txn._conv_checkpoints.append(
                        [((self.xp.array(vk[il][i], copy=True),
                           self.xp.array(vv_s[il][i], copy=True),
                           self.xp.array(vp[il][i], copy=True),
                           self.xp.array(vm[il][i], copy=True)), il)
                         for il in range(len(vk))])
                    if hasattr(self, "dspark_taps"):
                        txn._tap_checkpoints.append(self.xp.array(self.vtaps_by_b[rows][i], copy=True))
            else:
                logits, conv_snaps, tap_snaps = self._verify_body(self.embed_rows(txn.tokens))
                for i in range(rows):
                    txn.logits[i] = logits[i]
                    # commit n must leave every layer's convs as row n-1's replay would;
                    # the body's interleaved pass overwrote earlier rows, so the snapshot
                    # per (visit, row) is the state authority. Same shape as the old
                    # per-row checkpoint tuple-of-tuples of arrays per conv key.
                    txn._conv_checkpoints.append(
                        [(conv_snaps[il][i], il) for il in range(len(conv_snaps))]
                        if conv_snaps else None)
                    if hasattr(self, "dspark_taps"):
                        txn._tap_checkpoints.append(tap_snaps[i])
        except Exception:
            self._abort_verify(txn)
            raise
        return txn

    def embed_rows(self, toks):
        """(B, n_embd) normed embeddings of ``toks`` — the body's input rows.

        Through the graph's embed_row_dev kernel, not the eager embed(): the eager
        path dequantizes on the host with different rounding, and the greedy
        parity gate compares against graph replay (measured: 14.98 max embedding
        delta — every downstream logits row diverged)."""
        xp = self.xp
        out = xp.empty((len(toks), self.s.n_embd), xp.float32)
        if getattr(self, "_kembed", None) is None:
            mod = xp.RawModule(code=_NVFP4_SRC)
            self._kembed = mod.get_function("embed_row_dev")
        row = xp.empty(self.s.n_embd, xp.float32)
        for i, tok in enumerate(toks):
            self.tok_dev[0] = int(tok)
            self._kembed(((self.s.n_embd // 32 + 255) // 256,), (256,),
                         (self.emb_q8, self.tok_dev, row, xp.int32(self.s.n_embd)))
            out[i] = self._rms_k(row, self.emb_norm)
        return out

    def _restore_conv_snaps(self, checkpoint):
        """Restore every layer's convs from a verify checkpoint: either the old
        whole-engine tuple (abort, pre-pass) or the body's per-visit snapshots
        ([(conv_snaps_row_tuple, il), ...] — row n-1's state at every visit)."""
        if checkpoint is None or isinstance(checkpoint, tuple):
            self._restore_conv(checkpoint)
            return
        for per_layer, il in checkpoint:
            keys = ("kconv", "vconv", "pconv", "mconv")
            for key, src in zip(keys, per_layer):
                self._put(getattr(self, key)[il], src, self.xp)

    def commit_verify(self, txn, n):
        """Commit the first ``n`` verify input rows and select logits ``n - 1``.

        Greedy acceptance of ``j`` draft tokens commits ``j + 1`` rows: the
        anchor plus the accepted draft prefix. ``n == 0`` commits nothing.
        Rejected KV rows are restored from the device undo log; all four
        convolution histories come from the matching per-row checkpoint.
        """
        txn = self._require_verify(txn)
        n = operator.index(n)
        if n < 0 or n > txn.rows:
            raise ValueError("committed rows must be in [0, %d]" % txn.rows)
        for i in range(n, txn.rows):
            for il, cap in enumerate(self.kv_caps):
                old_k, old_v = txn._kv_undo[i][il]
                slot = (txn.p0 + i) % cap
                self._put(self.k[il][slot], old_k, self.xp)
                self._put(self.v[il][slot], old_v, self.xp)
        self._restore_conv_snaps(txn._conv_checkpoints[n])
        if hasattr(self, "dspark_taps"):
            self.dspark_taps[...] = txn._tap_checkpoints[n]
        selected = txn.logits[n - 1] if n else txn._initial_logits
        self._put(self.logits_buf, selected, self.xp)
        self._set_position(txn.p0 + n)
        txn.finished = True
        self._active_verify = None
        return self.logits_buf

    def _abort_verify(self, txn):
        txn = self._require_verify(txn)
        for i, row_undo in enumerate(txn._kv_undo):
            for il, cap in enumerate(self.kv_caps):
                old_k, old_v = row_undo[il]
                slot = (txn.p0 + i) % cap
                self._put(self.k[il][slot], old_k, self.xp)
                self._put(self.v[il][slot], old_v, self.xp)
        self._restore_conv_snaps(txn._conv_checkpoints[0])
        if hasattr(self, "dspark_taps"):
            self.dspark_taps[...] = txn._initial_taps
        self._put(self.logits_buf, txn._initial_logits, self.xp)
        self._set_position(txn.p0)
        txn.finished = True
        self._active_verify = None

    def replay_batch(self, toks, positions, slots=None):
        """Advance one token in each requested slot; returns active-slot logits."""
        slots = list(range(len(toks))) if slots is None else list(slots)
        self.btoks_dev[slots] = self.xp.asarray(np.asarray(toks, np.int32))
        self.bpos_dev[slots] = self.xp.asarray(np.asarray(positions, np.int32))
        self.graph_batch.launch()
        self.bpos_dev[slots] += 1
        return self.blogits_buf[slots]


    def replay(self, tok):
        """advance one token through the captured graph; returns DEVICE logits.
        Call with the token at position self.gpos; gpos advances after."""
        self.tok_dev[0] = int(tok)
        self.pos_dev[0] = self.gpos
        self.graph.launch()
        self.gpos += 1
        if hasattr(self, "bpos_dev"):
            self.bpos_dev[0] = self.gpos
        return self.logits_buf

    def decode(self, tok):
        """one token through all 48 logical layers with block-attention-residuals
        and 4-stream message gates (spec: Inkling2Loop*DecoderLayer / TextModel)."""
        s, xp = self.s, self.xp
        h = self.embed(int(tok)).flatten()
        loop = self.loop_state
        block_states = []                       # inputs of the visits that start a residual block
        for il in range(s.n_logical):
            ib = s.loop.logical_to_stored(il)
            self._cur_il = il
            W = self.W[ib]
            full = (il % 6 == 5)                # the last visit of a residual block attends over all
            h, block_states = loop.begin(il, h, block_states)
            messages = self._messages(loop.stack[0][loop.beyond:], loop.stack[1], ib) if il in loop.later else None
            if il in DSPARK_TAP_VISITS:                 # the drafter's tap: the stream entering the visit
                self.dspark_taps[DSPARK_TAP_VISITS[il]] = h

            # attention-residual input: layer 0 reads the normed embedding; full layers give 3 streams
            if il == 0:
                q_in, k_in, v_in = h, None, None
            else:
                q = W["attn_res_q"]
                r = self._res_attn(block_states, h, q if q.ndim == 2 else q[None, :])
                if q.ndim == 2:                         # full attention: query, key, value mixes
                    q_in, k_in, v_in = r[0], r[1], r[2]
                else:
                    q_in, k_in, v_in = r[0], None, None     # key and value share the query's input
            # message gates (the later passes over the core), one pair per stream
            if messages is not None:
                k_in = self._gate_merge(q_in if k_in is None else k_in, messages[1], ib, "k")
                v_in = self._gate_merge(q_in if v_in is None else v_in, messages[2], ib, "v")
                q_in = self._gate_merge(q_in, messages[0], ib, "attn")

            entry = h
            a = self.attention(il, q_in, None, k_in=k_in, v_in=v_in)
            pc, self.pconv[il] = self._dwconv(self.pconv[il], W["attn_post_conv"], a)
            if starts_residual_block(il):
                block_states.append(entry)
                resid = pc
            else:
                resid = entry + pc
            fq = W["ffn_res_q"]
            mlp_in = self._res_attn(block_states, resid, fq if fq.ndim == 2 else fq[None, :])[0]
            if messages is not None:
                mlp_in = self._gate_merge(mlp_in, messages[3], ib, "mlp")
            m = xp.zeros(s.n_embd, xp.float32) if self._skip.get('moe') else self.moe(ib, self._mlp_input(ib, mlp_in))
            mc, self.mconv[il] = self._dwconv(self.mconv[il], W["ffn_post_conv"], m)
            h = resid + mc
        out = rms(self._res_attn(block_states, h, self.output_res_q)[0], self.eps, self.out_norm)
        self.dspark_taps[3] = out
        if xp is np:
            # CPU diagnostic backend only; do not materialize this 0.5 GB head on P4.
            if self._out_w_cpu is None:
                self._out_w_cpu = self.L.dequant("output.weight")
            logits = (out.astype(np.float16) @ self._out_w_cpu.T).astype(np.float32)
            logits = np.tanh(logits / 30.0) * 30.0
        else:
            ol = out.astype(xp.float16)
            self._q8_gemv(self.out_w_q8, ol, self.logits_buf, 201024, 2304)
            self.logits_buf /= 30.0
            xp.tanh(self.logits_buf, out=self.logits_buf)
            self.logits_buf *= 30.0
            logits = self.logits_buf
        self.pos += 1
        return self.xp.asnumpy(logits) if hasattr(self.xp, "asnumpy") else logits
