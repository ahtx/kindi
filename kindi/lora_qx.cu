/* LoRA side path of the qwen4exp / qwen35moe card engine (kindi/lora_qx.py): for one matrix call of up to four
   adapted outputs that read the same input x [T][in] (T <= 8 tokens),
     k_lora_down: t[tok][off_i + j] = sum_c x[tok][c] * A_i[j][c]          (one block per rank row j of every A_i)
     k_lora_up:   y_i[tok][o] += sum_j t[tok][off_i + j] * B_i[o][j]       (one warp per output row o)
   A_i [R_i][in] and B_i [rows_i][R_i] are the adapter's slots (float or half: LT); B carries the scale. Two launches
   per call, whatever the number of outputs. Accumulation in fp32, fixed order: the same bits on every run. */
#ifndef LT
#define LT float
#endif
#define LMAXT 8
#if defined(__HIPCC_RTC__) || defined(__HIP__)
#define __shfl_xor_sync(m, v, o) __shfl_xor((v), (o))   /* AMD (hipRTC): wave32, a warp of 32 lanes as on NVIDIA */
#endif

struct LoraCall {
  const LT* a[4];
  const LT* b[4];
  float* y[4];
  int r[4];          /* rank of each output's slot (0: none) */
  int rows[4];
  int ldy[4];        /* row stride of y_i (its width) */
  int n;             /* number of outputs */
};

__device__ __forceinline__ float lf(float v) { return v; }

extern "C" __global__ void __launch_bounds__(256) k_lora_down(LoraCall c, const float* __restrict__ x, int T, int cols,
                                                              float* __restrict__ t, int rtot) {
  int row = blockIdx.x, i = 0, off = 0;
  while (i < c.n && row >= off + c.r[i]) { off += c.r[i]; i++; }
  if (i >= c.n) return;
  const LT* a = c.a[i] + (size_t)(row - off) * cols;
  float acc[LMAXT];
#pragma unroll
  for (int k = 0; k < LMAXT; k++) acc[k] = 0.f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    float w = lf(a[col]);
#pragma unroll
    for (int k = 0; k < LMAXT; k++)
      if (k < T) acc[k] += w * x[(size_t)k * cols + col];
  }
  __shared__ float red[LMAXT][8];
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < LMAXT; k++) {
    float v = acc[k];
    for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
    if (lane == 0) red[k][wid] = v;
  }
  __syncthreads();
  if (threadIdx.x < T) {
    float v = 0.f;
    for (int w = 0; w < (int)(blockDim.x >> 5); w++) v += red[threadIdx.x][w];
    t[(size_t)threadIdx.x * rtot + row] = v;
  }
}

extern "C" __global__ void __launch_bounds__(256) k_lora_up(LoraCall c, const float* __restrict__ t, int T, int rtot) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  int i = 0, base = 0, off = 0;
  while (i < c.n && warp >= base + c.rows[i]) { base += c.rows[i]; off += c.r[i]; i++; }
  if (i >= c.n) return;
  int o = warp - base, R = c.r[i];
  const LT* b = c.b[i] + (size_t)o * R;
  for (int k = 0; k < T; k++) {
    float v = 0.f;
    for (int j = lane; j < R; j += 32) v += lf(b[j]) * t[(size_t)k * rtot + off + j];
    for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
    if (lane == 0) c.y[i][(size_t)k * c.ldy[i] + o] += v;
  }
}
