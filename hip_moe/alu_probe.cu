/* ALU microbenchmark: what RDNA2 (gfx1031) gives per instruction on the shapes
 * our kernels run. Equal-MAC comparisons:
 *  - v_dot4c_i32_i8 vs v_dot8_i32_i4 (integer MAC throughput per instruction)
 *  - f16 GEMV: scalar convert+FMA (today's k_moe_f16mv), paired conversion with
 *    the f32 FMA kept (exact), and __hfma2 accumulation (2 MACs/instr, f16 acc)
 * Timed by hip_moe/test_alu_probe.py; no model, no expert streaming.
 */
#include <hip/hip_fp16.h>

typedef unsigned int u32;
typedef unsigned short u16;

extern "C" __global__ void idot4(const u32* A, const u32* B, int n, int* S) {
    int s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s = __builtin_amdgcn_sdot4(A[i], B[i], s, false);
    S[threadIdx.x & 31] = s;
}

extern "C" __global__ void idot8(const u32* A, const u32* B, int n, int* S) {
    int s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s = __builtin_amdgcn_sdot8(A[i], B[i], s, false);
    S[threadIdx.x & 31] = s;
}

/* today's k_moe_f16mv: one convert + one f32 fma per element */
extern "C" __global__ void f16mv_base(const u16* W, int rows, int cols, const float* X, float* Y) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const u16* r = W + (long long)row * cols;
    float a = 0.f;
    for (int c = lane; c < cols; c += 32) a = __fmaf_rn(__half2float(*(const __half*)(r + c)), X[c], a);
    for (int o = 16; o; o >>= 1) a += __shfl_down(a, o, 32);
    if (lane == 0) Y[row] = a;
}

/* paired conversion (v_cvt_pk_f32_f16 style), f32 FMA kept */
extern "C" __global__ void f16mv_cvt2(const u16* W, int rows, int cols, const float* X, float* Y) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const u16* r = W + (long long)row * cols;
    float a = 0.f;
    for (int c = 2 * lane; c < cols; c += 64) {
        const float2 f = __half22float2(*(const __half2*)(r + c));
        a = __fmaf_rn(f.x, X[c], a);
        a = __fmaf_rn(f.y, X[c + 1], a);
    }
    for (int o = 16; o; o >>= 1) a += __shfl_down(a, o, 32);
    if (lane == 0) Y[row] = a;
}

/* 2 MACs per instruction, f16 accumulator (lower precision - speed only) */
extern "C" __global__ void f16mv_h2(const u16* W, int rows, int cols, const __half2* X2, u16* Y) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const __half2* r = (const __half2*)(W + (long long)row * cols);
    const int n2 = cols >> 1;
    __half2 a = __float2half2_rn(0.f);
    for (int c = lane; c < n2; c += 32) a = __hfma2(r[c], X2[c], a);
    float s = __low2float(a) + __high2float(a);
    for (int o = 16; o; o >>= 1) s += __shfl_down(s, o, 32);
    if (lane == 0) Y[row] = __float2half_rn(s);
}
