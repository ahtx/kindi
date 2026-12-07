/* tc_hip.cu - the tc.cu kernels (names, arguments, launch shapes) for HIP / RDNA3, on a dp4a-friendly layout.

   Weights: on HIP, k_tc_pack turns the 5-trit lane layout into the 5-trit ROW layout (g5_core's: per 128-column
   group and row, 28 bytes: 24 five-trit bytes c = sum_i trit_i 3^i of columns 5p .. 5p+4, two four-trit bytes of
   columns 120 + 4m .., the fp16 scale), the same size. A 243-entry table in shared memory turns a byte into its
   digits (four in one dp4a word, the fifth packed with three other bytes' fifth digits).

   Activations (k_tc_q8): llama.cpp-style q8 per 128-column group, as tc.cu (scale amax / 127, round to nearest even,
   XA = the sum of the group's 128 int8 values), stored in a 5-column order: 32 words per token and group, A[p] =
   x[5p .. 5p+3] (p < 24), B[k] = x[5(4k+j)+4] (j = 0..3, k < 6), C[m] = x[120+4m .. 123+4m] (m < 2).

   Numerics: tc.cu's. A group's 128-term dot product of the digits (0 / 1 / 2) with the int8 activations is an exact
   integer, the group's activation sum is subtracted (sum (d - 1) q = sum d q - sum q), and it is scaled by
   x-scale * w-scale and added in fp32, group after group, in tc.cu's expression. A token's result does not depend
   on how many tokens share the pass (decode = verify) or on the split of a row's bytes between threads.

   Threads: two per row (h = 0: words 0 .. 2 = bytes 0 .. 11; h = 1: words 3 .. 6 = bytes 12 .. 25 and the scale);
   their integer partial sums are added with one shuffle. A block of 32 NW threads covers 16 NW rows, as tc.cu's NW
   warps of one 16-row tile each. */

#define __shfl_xor_sync(m, v, o) __shfl_xor(v, o)
#define __shfl_up_sync(m, v, o) __shfl_up(v, o)
#define __shfl_sync(m, v, l) __shfl(v, l)

__device__ __forceinline__ float tc_h2f(unsigned short h){ return __half2float(*(const __half*)&h); }
/* tcf.cu is concatenated after this file in the module: declare the epilogue it owns */
__device__ __forceinline__ void tcq_chunk(const float* __restrict__ xrow, int c0, int nc, unsigned int* __restrict__ XQ,
                                          float* __restrict__ XS, int* __restrict__ XA, int NG, int n);
template <int E, int NM, int HBE, bool RAW>
__device__ __forceinline__ void ff_rmsfold(const float* __restrict__ x, const float* __restrict__ r, float* __restrict__ xw,
    const float* __restrict__ w, const float* __restrict__ sg, float* __restrict__ xn, float* __restrict__ xo, int C,
    int add, int n, unsigned int* __restrict__ XQ, float* __restrict__ XS, int* __restrict__ XA, int hp, int c0, int rq);

/* unsigned 8-bit lanes: measured on gfx1031 at 2974 G inst/s against v_dot4c_i32_i8's 1947 (1.52x),
   used with activations biased by +128 and a per-group digit-sum correction (exact) */
__device__ __forceinline__ int td_dot4u(unsigned int a, unsigned int b, int c){
  return __builtin_amdgcn_udot4((int)a, (int)b, c, false);
}

__device__ __forceinline__ int td_dot4(unsigned int a, unsigned int b, int c){
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
  return __builtin_amdgcn_sdot4((int)a, (int)b, c, false);   /* RDNA2: the digits are 0 / 1 / 2, so signed x signed is exact */
#else
  return __builtin_amdgcn_sudot4(false, (int)a, true, (int)b, c, false);   /* digits unsigned, activations signed */
#endif
}

__device__ unsigned long long TD_LUT[243] = {
  0x0000000000ULL, 0x10000000001ULL, 0x20000000002ULL, 0x10000000100ULL, 0x20000000101ULL, 0x30000000102ULL,
  0x20000000200ULL, 0x30000000201ULL, 0x40000000202ULL, 0x10000010000ULL, 0x20000010001ULL, 0x30000010002ULL,
  0x20000010100ULL, 0x30000010101ULL, 0x40000010102ULL, 0x30000010200ULL, 0x40000010201ULL, 0x50000010202ULL,
  0x20000020000ULL, 0x30000020001ULL, 0x40000020002ULL, 0x30000020100ULL, 0x40000020101ULL, 0x50000020102ULL,
  0x40000020200ULL, 0x50000020201ULL, 0x60000020202ULL, 0x10001000000ULL, 0x20001000001ULL, 0x30001000002ULL,
  0x20001000100ULL, 0x30001000101ULL, 0x40001000102ULL, 0x30001000200ULL, 0x40001000201ULL, 0x50001000202ULL,
  0x20001010000ULL, 0x30001010001ULL, 0x40001010002ULL, 0x30001010100ULL, 0x40001010101ULL, 0x50001010102ULL,
  0x40001010200ULL, 0x50001010201ULL, 0x60001010202ULL, 0x30001020000ULL, 0x40001020001ULL, 0x50001020002ULL,
  0x40001020100ULL, 0x50001020101ULL, 0x60001020102ULL, 0x50001020200ULL, 0x60001020201ULL, 0x70001020202ULL,
  0x20002000000ULL, 0x30002000001ULL, 0x40002000002ULL, 0x30002000100ULL, 0x40002000101ULL, 0x50002000102ULL,
  0x40002000200ULL, 0x50002000201ULL, 0x60002000202ULL, 0x30002010000ULL, 0x40002010001ULL, 0x50002010002ULL,
  0x40002010100ULL, 0x50002010101ULL, 0x60002010102ULL, 0x50002010200ULL, 0x60002010201ULL, 0x70002010202ULL,
  0x40002020000ULL, 0x50002020001ULL, 0x60002020002ULL, 0x50002020100ULL, 0x60002020101ULL, 0x70002020102ULL,
  0x60002020200ULL, 0x70002020201ULL, 0x80002020202ULL, 0x10100000000ULL, 0x20100000001ULL, 0x30100000002ULL,
  0x20100000100ULL, 0x30100000101ULL, 0x40100000102ULL, 0x30100000200ULL, 0x40100000201ULL, 0x50100000202ULL,
  0x20100010000ULL, 0x30100010001ULL, 0x40100010002ULL, 0x30100010100ULL, 0x40100010101ULL, 0x50100010102ULL,
  0x40100010200ULL, 0x50100010201ULL, 0x60100010202ULL, 0x30100020000ULL, 0x40100020001ULL, 0x50100020002ULL,
  0x40100020100ULL, 0x50100020101ULL, 0x60100020102ULL, 0x50100020200ULL, 0x60100020201ULL, 0x70100020202ULL,
  0x20101000000ULL, 0x30101000001ULL, 0x40101000002ULL, 0x30101000100ULL, 0x40101000101ULL, 0x50101000102ULL,
  0x40101000200ULL, 0x50101000201ULL, 0x60101000202ULL, 0x30101010000ULL, 0x40101010001ULL, 0x50101010002ULL,
  0x40101010100ULL, 0x50101010101ULL, 0x60101010102ULL, 0x50101010200ULL, 0x60101010201ULL, 0x70101010202ULL,
  0x40101020000ULL, 0x50101020001ULL, 0x60101020002ULL, 0x50101020100ULL, 0x60101020101ULL, 0x70101020102ULL,
  0x60101020200ULL, 0x70101020201ULL, 0x80101020202ULL, 0x30102000000ULL, 0x40102000001ULL, 0x50102000002ULL,
  0x40102000100ULL, 0x50102000101ULL, 0x60102000102ULL, 0x50102000200ULL, 0x60102000201ULL, 0x70102000202ULL,
  0x40102010000ULL, 0x50102010001ULL, 0x60102010002ULL, 0x50102010100ULL, 0x60102010101ULL, 0x70102010102ULL,
  0x60102010200ULL, 0x70102010201ULL, 0x80102010202ULL, 0x50102020000ULL, 0x60102020001ULL, 0x70102020002ULL,
  0x60102020100ULL, 0x70102020101ULL, 0x80102020102ULL, 0x70102020200ULL, 0x80102020201ULL, 0x90102020202ULL,
  0x20200000000ULL, 0x30200000001ULL, 0x40200000002ULL, 0x30200000100ULL, 0x40200000101ULL, 0x50200000102ULL,
  0x40200000200ULL, 0x50200000201ULL, 0x60200000202ULL, 0x30200010000ULL, 0x40200010001ULL, 0x50200010002ULL,
  0x40200010100ULL, 0x50200010101ULL, 0x60200010102ULL, 0x50200010200ULL, 0x60200010201ULL, 0x70200010202ULL,
  0x40200020000ULL, 0x50200020001ULL, 0x60200020002ULL, 0x50200020100ULL, 0x60200020101ULL, 0x70200020102ULL,
  0x60200020200ULL, 0x70200020201ULL, 0x80200020202ULL, 0x30201000000ULL, 0x40201000001ULL, 0x50201000002ULL,
  0x40201000100ULL, 0x50201000101ULL, 0x60201000102ULL, 0x50201000200ULL, 0x60201000201ULL, 0x70201000202ULL,
  0x40201010000ULL, 0x50201010001ULL, 0x60201010002ULL, 0x50201010100ULL, 0x60201010101ULL, 0x70201010102ULL,
  0x60201010200ULL, 0x70201010201ULL, 0x80201010202ULL, 0x50201020000ULL, 0x60201020001ULL, 0x70201020002ULL,
  0x60201020100ULL, 0x70201020101ULL, 0x80201020102ULL, 0x70201020200ULL, 0x80201020201ULL, 0x90201020202ULL,
  0x40202000000ULL, 0x50202000001ULL, 0x60202000002ULL, 0x50202000100ULL, 0x60202000101ULL, 0x70202000102ULL,
  0x60202000200ULL, 0x70202000201ULL, 0x80202000202ULL, 0x50202010000ULL, 0x60202010001ULL, 0x70202010002ULL,
  0x60202010100ULL, 0x70202010101ULL, 0x80202010102ULL, 0x70202010200ULL, 0x80202010201ULL, 0x90202010202ULL,
  0x60202020000ULL, 0x70202020001ULL, 0x80202020002ULL, 0x70202020100ULL, 0x80202020101ULL, 0x90202020102ULL,
  0x80202020200ULL, 0x90202020201ULL, 0xa0202020202ULL
};

/* KINDI_TC_I4: quantise activations to 15 levels (the integers a v_dot8 kernel would use) so the
   quality cost can be measured on the real engine before any kernel work. */
__device__ int TD_I4 = 0;
extern "C" __global__ void k_td_seti4(int v){ TD_I4 = v; }

/* ------------------------------------------------------------------ repack: 5-trit lane layout -> row layout */
extern "C" __global__ void k_tc_pack(const unsigned char* __restrict__ S, unsigned char* __restrict__ O, int R, int NG){
  /* one thread per output byte: O[(g R + r) 28 + p] = S[((g NT16 + r / 16) 28 + p) 16 + r % 16] */
  const long long n = (long long)R * NG * 28;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if(idx >= n) return;
  const int p = (int)(idx % 28);
  const long long gr = idx / 28;
  const int r = (int)(gr % R), g = (int)(gr / R), NT16 = R >> 4;
  O[idx] = S[(((long long)g * NT16 + (r >> 4)) * 28 + p) * 16 + (r & 15)];
}

/* ------------------------------------------------------------------ activations */
extern "C" __global__ void k_tc_q8(const float* __restrict__ X, int ldx, unsigned int* __restrict__ XQ,
                                   float* __restrict__ XS, int* __restrict__ XA, int NG, int ntok){
  const int g = blockIdx.x, n = blockIdx.y, e = threadIdx.x, lane = e & 31, w = e >> 5;
  if(n >= ntok) return;
  __shared__ float wm[4];
  __shared__ int ws[4];
  __shared__ unsigned int q[128];
  const float v = X[(long long)n * ldx + g * 128 + e];
  float a = fabsf(v);
  for(int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o));
  if(lane == 0) wm[w] = a;
  __syncthreads();
  const float amax = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
  const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
  const int qi = __float2int_rn(v * id);
  q[e] = (unsigned int)qi & 255u;
  int sum = qi;
  for(int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
  if(lane == 0) ws[w] = sum;
  __syncthreads();
  if(e < 32){
    unsigned int word;
    if(e < 24){ const int c = 5 * e; word = q[c] | (q[c + 1] << 8) | (q[c + 2] << 16) | (q[c + 3] << 24); }
    else if(e < 30){ const int k = 20 * (e - 24); word = q[k + 4] | (q[k + 9] << 8) | (q[k + 14] << 16) | (q[k + 19] << 24); }
    else { const int c = 120 + 4 * (e - 30); word = q[c] | (q[c + 1] << 8) | (q[c + 2] << 16) | (q[c + 3] << 24); }
    XQ[((long long)n * NG + g) * 32 + e] = word;
  }
  if(e == 0){
    XS[(long long)n * NG + g] = amax / 127.0f;
    XA[(long long)n * NG + g] = ws[0] + ws[1] + ws[2] + ws[3];
  }
}

/* 4-bit activations (KINDI_TC_I4): the same packing and the same digits, quantised to 15 levels so the
   integers are exactly what a v_dot8 kernel would produce. Used only to measure the quality cost. */
extern "C" __global__ void k_tc_q8_i4(const float* __restrict__ X, int ldx, unsigned int* __restrict__ XQ,
                                      float* __restrict__ XS, int* __restrict__ XA, int NG, int ntok){
  const int g = blockIdx.x, n = blockIdx.y, e = threadIdx.x, lane = e & 31, w = e >> 5;
  if(n >= ntok) return;
  __shared__ float wm[4];
  __shared__ int ws[4];
  __shared__ unsigned int q[128];
  const float v = X[(long long)n * ldx + g * 128 + e];
  float a = fabsf(v);
  for(int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o));
  if(lane == 0) wm[w] = a;
  __syncthreads();
  const float amax = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
  const float id = amax != 0.0f ? 7.0f / amax : 0.0f;
  const int qi = __float2int_rn(v * id);
  q[e] = (unsigned int)qi & 255u;
  int sum = qi;
  for(int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
  if(lane == 0) ws[w] = sum;
  __syncthreads();
  if(e < 32){
    unsigned int word;
    if(e < 24){ const int c = 5 * e; word = q[c] | (q[c + 1] << 8) | (q[c + 2] << 16) | (q[c + 3] << 24); }
    else if(e < 30){ const int k = 20 * (e - 24); word = q[k + 4] | (q[k + 9] << 8) | (q[k + 14] << 16) | (q[k + 19] << 24); }
    else { const int c = 120 + 4 * (e - 30); word = q[c] | (q[c + 1] << 8) | (q[c + 2] << 16) | (q[c + 3] << 24); }
    XQ[((long long)n * NG + g) * 32 + e] = word;
  }
  if(e == 0){
    XS[(long long)n * NG + g] = amax / 7.0f;
    XA[(long long)n * NG + g] = ws[0] + ws[1] + ws[2] + ws[3];
  }
}

/* ------------------------------------------------------------------ the product */
#define TD_NB 8                              /* tokens staged per pass over a group */

#define TD_UG 8                              /* groups staged per barrier pair (one unit) */

struct TDS {
  uint4 x[TD_UG][TD_NB][8];
  float xs[TD_UG][TD_NB];
  int xa[TD_UG][TD_NB];
};

/* this thread's half row of group g: digit words dl (h = 0: 12 + 3 packed fifth digits; h = 1: 12 + 3 + 2).
   dsum (BIAS only) is the sum of this half's digits, for the +128 activation-bias correction. */
template <bool BIAS>
__device__ __forceinline__ void td_digits(const TDS& S, const unsigned int* __restrict__ b, int h, unsigned int dl[14],
                                          unsigned int d5[3], float& d, int& dsum){
  unsigned int wv[4];
  dsum = 0;
  if(h == 0){ wv[0] = b[0]; wv[1] = b[1]; wv[2] = b[2]; wv[3] = 0u; }
  else { wv[0] = b[3]; wv[1] = b[4]; wv[2] = b[5]; wv[3] = b[6]; }
#pragma unroll
  for(int p = 0; p < 12; ++p){
    const unsigned long long e = TD_LUT[(wv[p >> 2] >> (8 * (p & 3))) & 255u];
    dl[p] = (unsigned int)e;
    const unsigned int f = (unsigned int)((e >> 32) & 255u);   /* byte 4 only: byte 5 is the digit sum now */
    if((p & 3) == 0) d5[p >> 2] = f; else d5[p >> 2] |= f << (8 * (p & 3));
    if(BIAS) dsum += (int)((e >> 40) & 255u);
  }
  if(h == 1){
    const unsigned long long e12 = TD_LUT[wv[3] & 255u];
    const unsigned long long e13 = TD_LUT[(wv[3] >> 8) & 255u];
    dl[12] = (unsigned int)e12;
    dl[13] = (unsigned int)e13;
    const unsigned short hs = (unsigned short)(wv[3] >> 16);
    d = tc_h2f(hs);
    if(BIAS) dsum += (int)((e12 >> 40) & 255u) + (int)((e13 >> 40) & 255u);
  } else {
    dl[12] = dl[13] = 0u;
    d = 0.f;
  }
}

/* the integer sum of the thread's half row with token j's activations (staged, already biased when BIAS),
   both halves added (exact) */
template <bool BIAS>
__device__ __forceinline__ int td_sum(const TDS& S, int G, int j, int h, const unsigned int dl[14], const unsigned int d5[3]){
  const unsigned int* x = (const unsigned int*)S.x[G][j];
  int s = 0;
  const int p0 = 12 * h, k0 = 3 * h;
#pragma unroll
  for(int p = 0; p < 12; ++p) s = BIAS ? td_dot4u(dl[p], x[p0 + p], s) : td_dot4(dl[p], x[p0 + p], s);
#pragma unroll
  for(int k = 0; k < 3; ++k) s = BIAS ? td_dot4u(d5[k], x[24 + k0 + k], s) : td_dot4(d5[k], x[24 + k0 + k], s);
  if(h == 1){
    s = BIAS ? td_dot4u(dl[12], x[30], s) : td_dot4(dl[12], x[30], s);
    s = BIAS ? td_dot4u(dl[13], x[31], s) : td_dot4(dl[13], x[31], s);
  }
  return s + __shfl_xor(s, 1);
}

/* stage tokens n0 .. n0 + TD_NB - 1 of groups g0 .. g0 + TD_UG - 1 */
template <bool BIAS>
__device__ __forceinline__ void td_stage(TDS& S, const unsigned int* __restrict__ XQ, const float* __restrict__ XS,
                                         const int* __restrict__ XA, int NG, int g0, int n0, int T){
  const int tid = threadIdx.x;
  const int ns = (T - n0) < TD_NB ? (T - n0) : TD_NB;   /* only the tokens this pass has */
  for(int i = tid; i < TD_UG * ns * 8; i += blockDim.x){
    const int G = i / (ns * 8), j = (i >> 3) % ns, k = i & 7, n = n0 + j;
    {
      const uint4 v = ((const uint4*)(XQ + ((long long)n * NG + g0 + G) * 32))[k];
      if(BIAS){ S.x[G][j][k] = make_uint4(v.x ^ 0x80808080u, v.y ^ 0x80808080u, v.z ^ 0x80808080u, v.w ^ 0x80808080u); }
      else S.x[G][j][k] = v;
    }
  }
  for(int i = tid; i < TD_UG * ns; i += blockDim.x){
    const int G = i / ns, j = i % ns, n = n0 + j;
    S.xs[G][j] = XS[(long long)n * NG + g0 + G]; S.xa[G][j] = XA[(long long)n * NG + g0 + G];
  }
}

/* rows: this thread's row r of a tensor (valid: r < R), groups [g_lo, g_hi), tokens n0 .. n0 + NT - 1 (NT a multiple
   of TD_NB); acc[j] = token n0 + j. Every thread of the block runs the barriers. */
template <int NT, bool BIAS>
__device__ __forceinline__ void td_rows(TDS& S, const unsigned int* __restrict__ W, int R, bool valid, int r, int h,
                                        int g_lo, int g_hi, const unsigned int* __restrict__ XQ,
                                        const float* __restrict__ XS, const int* __restrict__ XA, int NG, int n0,
                                        int T, float acc[NT]){
  for(int g0 = g_lo; g0 < g_hi; g0 += TD_UG){            /* g_lo, g_hi: multiples of 8 (units) */
#pragma unroll
    for(int jb = 0; jb < NT; jb += TD_NB){
      __syncthreads();
      td_stage<BIAS>(S, XQ, XS, XA, NG, g0, n0 + jb, T);
      __syncthreads();
#pragma unroll 1
      for(int G = 0; G < TD_UG; ++G){
        unsigned int dl[14], d5[3];
        float d = 0.f;
        int dsum = 0;
        if(valid) td_digits<BIAS>(S, W + ((long long)(g0 + G) * R + r) * 7, h, dl, d5, d, dsum);
        d = __shfl(d, (threadIdx.x & 31) | 1);   /* the scale sits in the h = 1 half */
        const int corr = BIAS ? 128 * (dsum + __shfl_xor(dsum, 1)) : 0;   /* digits summed, both halves */
        if(valid){
#pragma unroll
          for(int j = 0; j < TD_NB; ++j){
            if(n0 + jb + j < T){
              const int c = td_sum<BIAS>(S, G, j, h, dl, d5) - corr;
              acc[jb + j] += (float)(c - S.xa[G][j]) * (S.xs[G][j] * d);
            }
          }
        }
      }
    }
  }
}

template <int NW, bool BIAS>
__device__ __forceinline__ void tc_mv(const unsigned int* __restrict__ W, float* __restrict__ y, int R, int NU,
                                      const unsigned int* __restrict__ XQ, const float* __restrict__ XS,
                                      const int* __restrict__ XA, int ntok){
  /* grid (ceil(R / 16 / NW), splits): block y covers units [by NU / splits, (by + 1) NU / splits); token n's part
     at y + (n splits + by) R (as tc.cu) */
  __shared__ TDS S;
  const int tid = threadIdx.x, h = tid & 1, r = blockIdx.x * 16 * NW + (tid >> 1), NG = NU * 8;
  const bool valid = r < R;
  const int g_lo = (int)((long long)blockIdx.y * NU / gridDim.y) * 8, g_hi = (int)((long long)(blockIdx.y + 1) * NU / gridDim.y) * 8;
  float acc[TD_NB];
#pragma unroll
  for(int j = 0; j < TD_NB; ++j) acc[j] = 0.f;
  td_rows<TD_NB, BIAS>(S, W, R, valid, r, h, g_lo, g_hi, XQ, XS, XA, NG, 0, ntok, acc);
  if(valid && !h){
    const int sp = gridDim.y, by = blockIdx.y;
#pragma unroll
    for(int j = 0; j < TD_NB; ++j) if(j < ntok) y[((long long)j * sp + by) * R + r] = acc[j];
  }
}

template <int NW, bool BIAS>
__device__ __forceinline__ void tc_mv3(const unsigned int* __restrict__ W0, float* __restrict__ y0, int R0,
                                       const unsigned int* __restrict__ W1, float* __restrict__ y1, int R1,
                                       const unsigned int* __restrict__ W2, float* __restrict__ y2, int R2, int NU,
                                       const unsigned int* __restrict__ XQ, const float* __restrict__ XS,
                                       const int* __restrict__ XA, int ntok){
  /* the blocks along x cover the 16-row tiles of W0, then W1, then W2 (no splits) */
  __shared__ TDS S;
  const int tid = threadIdx.x, h = tid & 1, NG = NU * 8;
  int r = blockIdx.x * 16 * NW + (tid >> 1);
  const unsigned int* W = W0;
  float* y = y0;
  int R = R0;
  if(r >= R0){
    r -= R0; W = W1; y = y1; R = R1;
    if(r >= R1){ r -= R1; W = W2; y = y2; R = R2; }
  }
  const bool valid = r < R;
  float acc[TD_NB];
#pragma unroll
  for(int j = 0; j < TD_NB; ++j) acc[j] = 0.f;
  td_rows<TD_NB, BIAS>(S, valid ? W : W0, valid ? R : R0, valid, valid ? r : 0, h, 0, NG, XQ, XS, XA, NG, 0, ntok, acc);
  if(!valid || h) return;
#pragma unroll
  for(int j = 0; j < TD_NB; ++j) if(j < ntok) y[(long long)j * R + r] = acc[j];
}

#define TC_MV3_ARGS const unsigned int* __restrict__ W0, float* __restrict__ y0, int R0, const unsigned int* __restrict__ W1, \
  float* __restrict__ y1, int R1, const unsigned int* __restrict__ W2, float* __restrict__ y2, int R2, int NU, \
  const unsigned int* __restrict__ XQ, const float* __restrict__ XS, const int* __restrict__ XA, int ntok
extern "C" __global__ void __launch_bounds__(64) k_tc_mv3_2(TC_MV3_ARGS){ tc_mv3<2, false>(W0, y0, R0, W1, y1, R1, W2, y2, R2, NU, XQ, XS, XA, ntok); }
extern "C" __global__ void __launch_bounds__(128) k_tc_mv3_4(TC_MV3_ARGS){ tc_mv3<4, false>(W0, y0, R0, W1, y1, R1, W2, y2, R2, NU, XQ, XS, XA, ntok); }
extern "C" __global__ void __launch_bounds__(256) k_tc_mv3_8(TC_MV3_ARGS){ tc_mv3<8, false>(W0, y0, R0, W1, y1, R1, W2, y2, R2, NU, XQ, XS, XA, ntok); }

#define TC_MV_ARGS const unsigned int* __restrict__ W, float* __restrict__ y, int R, int NU, \
  const unsigned int* __restrict__ XQ, const float* __restrict__ XS, const int* __restrict__ XA, int ntok
extern "C" __global__ void __launch_bounds__(64) k_tc_mv2(TC_MV_ARGS){ tc_mv<2, false>(W, y, R, NU, XQ, XS, XA, ntok); }
extern "C" __global__ void __launch_bounds__(128) k_tc_mv4(TC_MV_ARGS){ tc_mv<4, false>(W, y, R, NU, XQ, XS, XA, ntok); }
extern "C" __global__ void __launch_bounds__(256) k_tc_mv8(TC_MV_ARGS){ tc_mv<8, false>(W, y, R, NU, XQ, XS, XA, ntok); }
/* 512 threads: the epilogue fusion needs ff_rmsfold's 512-thread, double-reduced block. Measured, not assumed. */
extern "C" __global__ void __launch_bounds__(512) k_tc_mv16(TC_MV_ARGS){ tc_mv<16, false>(W, y, R, NU, XQ, XS, XA, ntok); }

extern "C" __global__ void __launch_bounds__(64) k_tc_mv3_2u(TC_MV3_ARGS){ tc_mv3<2, true>(W0, y0, R0, W1, y1, R1, W2, y2, R2, NU, XQ, XS, XA, ntok); }
extern "C" __global__ void __launch_bounds__(128) k_tc_mv3_4u(TC_MV3_ARGS){ tc_mv3<4, true>(W0, y0, R0, W1, y1, R1, W2, y2, R2, NU, XQ, XS, XA, ntok); }
extern "C" __global__ void __launch_bounds__(256) k_tc_mv3_8u(TC_MV3_ARGS){ tc_mv3<8, true>(W0, y0, R0, W1, y1, R1, W2, y2, R2, NU, XQ, XS, XA, ntok); }
extern "C" __global__ void __launch_bounds__(64) k_tc_mv2u(TC_MV_ARGS){ tc_mv<2, true>(W, y, R, NU, XQ, XS, XA, ntok); }
extern "C" __global__ void __launch_bounds__(128) k_tc_mv4u(TC_MV_ARGS){ tc_mv<4, true>(W, y, R, NU, XQ, XS, XA, ntok); }
extern "C" __global__ void __launch_bounds__(256) k_tc_mv8u(TC_MV_ARGS){ tc_mv<8, true>(W, y, R, NU, XQ, XS, XA, ntok); }

/* ------------------------------------------------------------------ T13 / int4 (KINDI_TC_I4) */

/* in place: the 5-trit row (24 five-trit B + 2 four-trit B + fp16 scale) -> 16 x 13-bit codes + the same
   scale, still 28 B. One thread per (group, row); W and O may be the same buffer. */
extern "C" __global__ void k_tc_pack13(unsigned int* __restrict__ W, long long nrows){
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if(i >= nrows) return;
  unsigned int* b = W + i * 7;
  unsigned int w[7];
#pragma unroll
  for(int z = 0; z < 7; ++z) w[z] = b[z];
  unsigned int d[128];
#pragma unroll
  for(int p = 0; p < 24; ++p){
    unsigned int c = (w[p >> 2] >> (8 * (p & 3))) & 255u;
#pragma unroll
    for(int q = 0; q < 5; ++q){ d[5 * p + q] = c % 3u; c /= 3u; }
  }
#pragma unroll
  for(int m = 0; m < 2; ++m){
    unsigned int c = (w[6] >> (8 * m)) & 255u;
#pragma unroll
    for(int q = 0; q < 4; ++q){ d[120 + 4 * m + q] = c % 3u; c /= 3u; }
  }
  unsigned int o[7];
#pragma unroll
  for(int z = 0; z < 7; ++z) o[z] = 0u;
#pragma unroll
  for(int g = 0; g < 16; ++g){
    unsigned int code = 0, mul = 1u;
#pragma unroll
    for(int q = 0; q < 8; ++q){ code += d[8 * g + q] * mul; mul *= 3u; }
    const int bit = 13 * g, wi = bit >> 5, sh = bit & 31;
    o[wi] |= code << sh;
    if(sh > 19) o[wi + 1] |= code >> (32 - sh);
  }
  o[6] = (o[6] & 0xFFFFu) | (w[6] & 0xFFFF0000u);      /* bytes 26..27: the fp16 scale, unchanged */
#pragma unroll
  for(int z = 0; z < 7; ++z) b[z] = o[z];
}

/* the decoder table: code -> 8 signed int4 values, one per nibble */
extern "C" __global__ void k_td_lut13(unsigned int* __restrict__ lut){
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if(c >= 8192) return;
  int v = c; unsigned int w = 0;
#pragma unroll
  for(int q = 0; q < 8; ++q){ const int dig = v % 3; v /= 3; w |= (unsigned int)dig << (4 * q); }
  lut[c] = w;
}

/* 4-bit activations in the order the 13-bit codes use: word e holds columns 8e .. 8e+7 */
extern "C" __global__ void k_tc_q8_i4n(const float* __restrict__ X, int ldx, unsigned int* __restrict__ XQ,
                                       float* __restrict__ XS, int* __restrict__ XA, int NG, int ntok){
  const int g = blockIdx.x, n = blockIdx.y, e = threadIdx.x, lane = e & 31, w = e >> 5;
  if(n >= ntok) return;
  __shared__ float wm[4];
  __shared__ int ws[4];
  __shared__ unsigned char q[128];
  const float v = X[(long long)n * ldx + g * 128 + e];
  float a = fabsf(v);
  for(int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o));
  if(lane == 0) wm[w] = a;
  __syncthreads();
  const float amax = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
  const float id = amax != 0.0f ? 7.0f / amax : 0.0f;
  const int qi = __float2int_rn(v * id);
  q[e] = (unsigned char)(qi & 15);
  int sum = qi;
  for(int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
  if(lane == 0) ws[w] = sum;
  __syncthreads();
  if(e < 16){
    unsigned int word = 0;
#pragma unroll
    for(int i = 0; i < 8; ++i) word |= (unsigned int)q[8 * e + i] << (4 * i);
    XQ[((long long)n * NG + g) * 16 + e] = word;
  }
  if(e == 0){
    XS[(long long)n * NG + g] = amax / 7.0f;
    XA[(long long)n * NG + g] = ws[0] + ws[1] + ws[2] + ws[3];
  }
}

#define TD4_NB 8
template <int NBD>
struct TDS4 {
  uint4 x[TD_UG][NBD][4];
  float xs[TD_UG][NBD];
  int xa[TD_UG][NBD];
};

template <int NBD>
__device__ __forceinline__ void td4_stage(TDS4<NBD>& S, const unsigned int* __restrict__ XQ,
                                          const float* __restrict__ XS, const int* __restrict__ XA,
                                          int NG, int g0, int n0, int T){
  const int tid = threadIdx.x;
  const int ns = (T - n0) < NBD ? (T - n0) : NBD;
  for(int i = tid; i < TD_UG * ns * 4; i += blockDim.x){
    const int G = i / (ns * 4), j = (i >> 2) % ns, k = i & 3, n = n0 + j;
    S.x[G][j][k] = ((const uint4*)(XQ + ((long long)n * NG + g0 + G) * 16))[k];
  }
  for(int i = tid; i < TD_UG * ns; i += blockDim.x){
    const int G = i / ns, j = i % ns, n = n0 + j;
    S.xs[G][j] = XS[(long long)n * NG + g0 + G];
    S.xa[G][j] = XA[(long long)n * NG + g0 + G];
  }
}

template <int NBD>
__device__ __forceinline__ void td4_digits(const TDS4<NBD>& S, const unsigned int* __restrict__ W, int R, int r,
                                           int h, int g0, int G, const unsigned int* __restrict__ lut,
                                           unsigned int w8[8], float& d){
  const unsigned int* b = W + ((long long)(g0 + G) * R + r) * 7;
  const int bit0 = 13 * 8 * h;                          /* this half's first code */
  for(int i = 0; i < 8; ++i){
    const int bit = bit0 + 13 * i, wi = bit >> 5, sh = bit & 31;
    unsigned int code = b[wi] >> sh;
    if(sh > 19) code |= b[wi + 1] << (32 - sh);
    w8[i] = lut[code & 0x1FFFu];
  }
  d = (h == 1) ? tc_h2f((unsigned short)(b[6] >> 16)) : 0.f;
  (void)S;
}

template <int NBD>
__device__ __forceinline__ int td4_sum(const TDS4<NBD>& S, int G, int j, int h, const unsigned int w8[8]){
  const unsigned int* xw = (const unsigned int*)S.x[G][j];
  int s = 0;
#pragma unroll
  for(int i = 0; i < 8; ++i) s = __builtin_amdgcn_sdot8((int)w8[i], (int)xw[8 * h + i], s, false);
  return s + __shfl_xor(s, 1);
}

template <int NW, int NBD>
__device__ __forceinline__ void tc_mv_i4(const unsigned int* __restrict__ W, float* __restrict__ y, int R, int NU,
                                         const unsigned int* __restrict__ XQ, const float* __restrict__ XS,
                                         const int* __restrict__ XA, int ntok, const unsigned int* __restrict__ lut){
  __shared__ TDS4<NBD> S;
  __shared__ unsigned int ls[8192];
  for(int t = threadIdx.x; t < 8192; t += blockDim.x) ls[t] = lut[t];
  __syncthreads();
  const int tid = threadIdx.x, h = tid & 1, r = blockIdx.x * 16 * NW + (tid >> 1), NG = NU * 8;
  const bool valid = r < R;
  const int g_lo = (int)((long long)blockIdx.y * NU / gridDim.y) * 8;
  const int g_hi = (int)((long long)(blockIdx.y + 1) * NU / gridDim.y) * 8;
  float acc[NBD];
#pragma unroll
  for(int j = 0; j < NBD; ++j) acc[j] = 0.f;
  for(int g0 = g_lo; g0 < g_hi; g0 += TD_UG){
    __syncthreads();
    td4_stage<NBD>(S, XQ, XS, XA, NG, g0, 0, ntok);
    __syncthreads();
#pragma unroll 1
    for(int G = 0; G < TD_UG; ++G){
      unsigned int w8[8];
      float d = 0.f;
      if(valid) td4_digits<NBD>(S, W, R, r, h, g0, G, ls, w8, d);
      d = __shfl(d, (threadIdx.x & 31) | 1);
      if(valid){
#pragma unroll
        for(int j = 0; j < NBD; ++j){
          if(j < ntok){
            const int c = td4_sum<NBD>(S, G, j, h, w8);
            acc[j] += (float)(c - S.xa[G][j]) * (S.xs[G][j] * d);
          }
        }
      }
    }
  }
  if(valid && !h){
    const int sp = gridDim.y, by = blockIdx.y;
#pragma unroll
    for(int j = 0; j < NBD; ++j) if(j < ntok) y[((long long)j * sp + by) * R + r] = acc[j];
  }
}

#define TC_MV_I4_ARGS const unsigned int* __restrict__ W, float* __restrict__ y, int R, int NU, \
  const unsigned int* __restrict__ XQ, const float* __restrict__ XS, const int* __restrict__ XA, int ntok, \
  const unsigned int* __restrict__ lut
extern "C" __global__ void __launch_bounds__(64) k_tc_mv_i4_2(TC_MV_I4_ARGS){ tc_mv_i4<2, TD4_NB>(W, y, R, NU, XQ, XS, XA, ntok, lut); }
extern "C" __global__ void __launch_bounds__(128) k_tc_mv_i4_4(TC_MV_I4_ARGS){ tc_mv_i4<4, TD4_NB>(W, y, R, NU, XQ, XS, XA, ntok, lut); }
extern "C" __global__ void __launch_bounds__(256) k_tc_mv_i4_8(TC_MV_I4_ARGS){ tc_mv_i4<8, TD4_NB>(W, y, R, NU, XQ, XS, XA, ntok, lut); }

/* ------------------------------------------------------------------ resid epilogue (add + norm + fold + q8) */
#define TC_EPI_ARGS const float* __restrict__ ex, const float* __restrict__ er, float* __restrict__ exw, \
  const float* __restrict__ ew, const float* __restrict__ esg, float* __restrict__ exn, float* __restrict__ exo, \
  int EC, int eadd, int* __restrict__ ecnt

/* one chunk of the token's row with tcf.cu's own ff_rmsfold, so the reduction order and the bits are k_rmsfold_qT's */
template <int E, int NM>
__device__ __forceinline__ void tc_epi(TC_EPI_ARGS, unsigned int* __restrict__ XQ, float* __restrict__ XS,
                                       int* __restrict__ XA, int n, int q){
  const long long st = (long long)n * EC;
  const long long sr = (long long)n * (eadd > 1 ? eadd : 1) * EC;
  ff_rmsfold<E, NM>(ex + st, er + sr, exw + st, ew, esg, exn + st, exo + st, EC, eadd, n, XQ, XS, XA, 0, q * 512 * E, 1);
  tcq_chunk(exo + st, q * 512 * E, 512 * E, XQ, XS, XA, EC >> 7, n);   /* k_rmsfold_qT's own quantiser */
}

#define TC_MV_ARGS_NC const unsigned int* __restrict__ W, float* __restrict__ y, int R, int NU, \
  unsigned int* __restrict__ XQ, float* __restrict__ XS, int* __restrict__ XA, int ntok

template <int NW, bool BIAS>
__device__ __forceinline__ void tc_mv_epi(TC_MV_ARGS_NC, TC_EPI_ARGS){
  tc_mv<NW, BIAS>(W, y, R, NU, XQ, XS, XA, ntok);
  __shared__ int sold;
  __threadfence();                                  /* this block's rows are in memory before it counts itself */
  __syncthreads();
  const int total = gridDim.x * gridDim.y;
  const int nch = EC == 5120 ? 5 : (EC == 4096 ? 1 : (EC == 2560 ? 5 : 4));
  const int work = nch * ntok;                      /* one (token, chunk) each, as k_rmsfold_qT's grid */
  const int first = total > work ? total - work : 0; /* the last `work` blocks, or all of them if fewer */
  if(threadIdx.x == 0) sold = atomicAdd(ecnt, 1);
  __syncthreads();
  if(sold < first){ if(sold == total - 1 && threadIdx.x == 0) *ecnt = 0; return; }
  __threadfence();                                  /* every other block's rows are visible now */
  const int nb = total - first;
  for(int idx = sold - first; idx < work; idx += nb){
    const int n = idx / nch, q = idx - n * nch;
    if(EC == 5120) tc_epi<2, 10>(ex, er, exw, ew, esg, exn, exo, EC, eadd, ecnt, XQ, XS, XA, n, q);
    else if(EC == 2048) tc_epi<1, 4>(ex, er, exw, ew, esg, exn, exo, EC, eadd, ecnt, XQ, XS, XA, n, q);
    else if(EC == 2560) tc_epi<1, 5>(ex, er, exw, ew, esg, exn, exo, EC, eadd, ecnt, XQ, XS, XA, n, q);
    else if(EC == 4096) tc_epi<8, 8>(ex, er, exw, ew, esg, exn, exo, EC, eadd, ecnt, XQ, XS, XA, n, q);
  }
  if(sold == total - 1 && threadIdx.x == 0) *ecnt = 0;
}

extern "C" __global__ void __launch_bounds__(512) k_tc_mv16p(TC_MV_ARGS_NC, TC_EPI_ARGS){
  tc_mv_epi<16, false>(W, y, R, NU, XQ, XS, XA, ntok, ex, er, exw, ew, esg, exn, exo, EC, eadd, ecnt);
}
extern "C" __global__ void __launch_bounds__(512) k_tc_mv16up(TC_MV_ARGS_NC, TC_EPI_ARGS){
  tc_mv_epi<16, true>(W, y, R, NU, XQ, XS, XA, ntok, ex, er, exw, ew, esg, exn, exo, EC, eadd, ecnt);
}

/* ------------------------------------------------------------------ prompt chunks: Y[n ldy + r] */
template <int NW, int NT>
__device__ __forceinline__ void tc_mm(const unsigned int* __restrict__ W, int R, int NU, const unsigned int* __restrict__ XQ,
                                      const float* __restrict__ XS, const int* __restrict__ XA, float* __restrict__ Y,
                                      int ldy, int T){
  __shared__ TDS S;
  const int tid = threadIdx.x, h = tid & 1, r = blockIdx.x * 16 * NW + (tid >> 1), NG = NU * 8;
  const int n0 = blockIdx.y * NT;
  if(n0 >= T) return;                          /* the whole block: no barrier is left half-run */
  const bool valid = r < R;
  float acc[NT];
#pragma unroll
  for(int j = 0; j < NT; ++j) acc[j] = 0.f;
  td_rows<NT, false>(S, W, R, valid, valid ? r : 0, h, 0, NG, XQ, XS, XA, NG, n0, T, acc);
  if(!valid || h) return;
#pragma unroll
  for(int j = 0; j < NT; ++j) if(n0 + j < T) Y[(long long)(n0 + j) * ldy + r] = acc[j];
}

#define TC_MM_ARGS const unsigned int* __restrict__ W, int R, int NU, const unsigned int* __restrict__ XQ, \
  const float* __restrict__ XS, const int* __restrict__ XA, float* __restrict__ Y, int ldy, int T
/* tc.cu's launch shapes: k_tc_mm{4,8,16}: grid (ceil(R / 64), ceil(T / (8 NB))), 128 threads; k_tc_mm2: grid
   (ceil(R / 128), ceil(T / 64)), 256 threads */
extern "C" __global__ void __launch_bounds__(128) k_tc_mm4(TC_MM_ARGS){ tc_mm<4, 32>(W, R, NU, XQ, XS, XA, Y, ldy, T); }
extern "C" __global__ void __launch_bounds__(128) k_tc_mm8(TC_MM_ARGS){ tc_mm<4, 64>(W, R, NU, XQ, XS, XA, Y, ldy, T); }
extern "C" __global__ void __launch_bounds__(128) k_tc_mm16(TC_MM_ARGS){ tc_mm<4, 128>(W, R, NU, XQ, XS, XA, Y, ldy, T); }
extern "C" __global__ void __launch_bounds__(256) k_tc_mm2(TC_MM_ARGS){ tc_mm<8, 64>(W, R, NU, XQ, XS, XA, Y, ldy, T); }

extern "C" __global__ void k_tc_sum(const float* __restrict__ P, float* __restrict__ y, int R, int ntok, int sp){
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if(i >= (long long)R * ntok) return;
  const long long n = i / R, r = i - n * R;
  const float* q = P + n * sp * R + r;
  float s = q[0];
  for(int p = 1; p < sp; ++p) s += q[(long long)p * R];
  y[i] = s;
}

/* word e (0 .. 31) of a group's 5-column activation order from its 128 int8 values (k_tc_q8's packing); used by
   the fused quantisers of tcf.cu on HIP */
__device__ __forceinline__ unsigned int tcq_word5(const unsigned char* q, int e){
  if(e < 24){ const int c = 5 * e; return q[c] | (q[c + 1] << 8) | (q[c + 2] << 16) | ((unsigned int)q[c + 3] << 24); }
  if(e < 30){ const int k = 20 * (e - 24); return q[k + 4] | (q[k + 9] << 8) | (q[k + 14] << 16) | ((unsigned int)q[k + 19] << 24); }
  const int c = 120 + 4 * (e - 30);
  return q[c] | (q[c + 1] << 8) | (q[c + 2] << 16) | ((unsigned int)q[c + 3] << 24);
}
