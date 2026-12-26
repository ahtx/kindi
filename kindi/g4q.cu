/* Decode GEMV over the 2-bit k_g4 layout on int8 dot products (1.0 pf-cuda, KINDI_G4Q, sm_61+, opt-in until gated):
   y[r] = sum over 128-column blocks b of d[r][b] * xs[b] * sum_c t[r][c] q[c], with t in {-1, 0, 1} and q the input
   quantized to int8 per 128-column block (xs[b] = max |x| / 127, rounded to nearest).
   k_g4v spends about six integer and float operations per weight (the base-3 digits by multiply and shift, a select,
   an add): the GEMV is bound by instructions near 200 GB/s. Here each packed byte (four trits) becomes four int8
   trits with one shared-memory table lookup, and one dp4a takes the four products: about half an instruction per
   weight. The input is quantized inside each warp (the eight lanes of a 128-column block share its maximum by
   shuffles), so the GEMV needs no extra launch and every warp gets the same values.
   The same layout and work split as k_g4v: a warp takes the 4 rows of a row quad, lane L reads 16 bytes a 512-column
   phase (4 rows x 4 column quads, columns 16 L .. 16 L + 15, all in 128-column block L / 8). Up to three matrices
   with the same input in one launch (blockIdx.y). */
#if __CUDA_ARCH__ >= 610
/* the dp4a instruction itself (as kindi.cu's kdp4a): NVRTC 10.2, the CUDA container image, declares the __dp4a
   intrinsic but does not define it, so k_g4q's PTX had an unresolved extern and the driver refused the module on every
   card (GitHub #124, #123: the decode fell back to k_g4v) */
__device__ __forceinline__ int g4q_dp4a(unsigned int a, unsigned int b, int c){
  int d; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"((int)a), "r"((int)b), "r"(c)); return d;
}
#else
__device__ __forceinline__ int g4q_dp4a(unsigned int a, unsigned int b, int c){
  for(int i = 0; i < 4; ++i) c += (int)(signed char)(a >> (8 * i)) * (int)(signed char)(b >> (8 * i));
  return c;
}
#endif
#ifndef G4Q_AB
#define G4Q_AB 32                       /* columns per input step: 32 (finer: the tokens of the gates), 64 or 128 */
#endif
extern "C" __global__ void __launch_bounds__(256) k_g4q(
    const unsigned char* __restrict__ W0, const unsigned short* __restrict__ S0, float* __restrict__ Y0, int R0,
    const unsigned char* __restrict__ W1, const unsigned short* __restrict__ S1, float* __restrict__ Y1, int R1,
    const unsigned char* __restrict__ W2, const unsigned short* __restrict__ S2, float* __restrict__ Y2, int R2,
    const float* __restrict__ x, int C, int ns){
  /* the 81 used byte values (four base-3 digits, digit 0 the lowest) -> four int8 trits (digit - 1), byte e = digit e */
  __shared__ unsigned int lut[256];
  for(int c = threadIdx.x; c < 256; c += blockDim.x){
    unsigned int v = 0, cc = (unsigned int)c;
    for(int e = 0; e < 4; ++e){
      const unsigned int c3 = cc / 3u, dg = cc - 3u * c3;
      v |= ((unsigned int)((int)dg - 1) & 255u) << (8 * e);
      cc = c3;
    }
    lut[c] = v;
  }
  __syncthreads();
  const int m = blockIdx.y;
  const unsigned char* W = m == 0 ? W0 : (m == 1 ? W1 : W2);
  const unsigned short* S = m == 0 ? S0 : (m == 1 ? S1 : S2);
  float* Y = m == 0 ? Y0 : (m == 1 ? Y1 : Y2);
  const int R = m == 0 ? R0 : (m == 1 ? R1 : R2);
  /* ns warps share a row quad (ns = 1, 2, 4 or 8): warp j of the group takes the phases j, j + ns, ...; the groups'
     partial sums meet in shared memory (more warps in flight for small matrices: 2048 columns are only 4 phases) */
  __shared__ float part[8][4];
  const int lane = threadIdx.x & 31, wb = threadIdx.x >> 5, gw = wb % ns, quad = blockIdx.x * (8 / ns) + wb / ns;
  const bool live = quad * 4 < R;
  const int row0 = quad * 4, g16 = row0 >> 4, rq = (row0 >> 2) & 3, NPH = C >> 9;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for(int ph = gw; live && ph < NPH; ph += ns){
    const long long u = (((long long)g16 * NPH + ph) * 4 + rq) * 32 + lane;
    const uint4 v = KLDG((const uint4*)(W + u * 16));
    const float4* xp = (const float4*)(x + ph * 512 + lane * 16);
    const float4 xa = KLDG(xp), xb = KLDG(xp + 1), xc = KLDG(xp + 2), xd = KLDG(xp + 3);
    const float xs[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w, xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
    /* the input's step: max |x| over G4Q_AB columns (32: a lane pair; 128: the 8 lanes of the weight block) */
    float am = 0.f;
#pragma unroll
    for(int k = 0; k < 16; ++k) am = fmaxf(am, fabsf(xs[k]));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    if(G4Q_AB >= 64) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    if(G4Q_AB >= 128) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    const float step = am / 127.f, inv = am > 0.f ? 127.f / am : 0.f;
    unsigned int xq[4];                                   /* column quad q: columns 4 q .. 4 q + 3, byte e = column e */
#pragma unroll
    for(int q = 0; q < 4; ++q){
      unsigned int w = 0;
#pragma unroll
      for(int e = 0; e < 4; ++e) w |= ((unsigned int)__float2int_rn(xs[q * 4 + e] * inv) & 255u) << (8 * e);
      xq[q] = w;
    }
    const unsigned int words[4] = {v.x, v.y, v.z, v.w};      /* word i: row rq * 4 + i, column quads 0 .. 3 */
    const int cb = ph * 4 + (lane >> 3);
#pragma unroll
    for(int i = 0; i < 4; ++i){
      const unsigned int wd = words[i];
      int s = 0;
#pragma unroll
      for(int q = 0; q < 4; ++q) s = g4q_dp4a(lut[(wd >> (8 * q)) & 255u], xq[q], s);
      const int row = row0 + i, rr = row & 15, bb = rr & ~1;
      const int l = ((bb >> 3) & 1) | (((bb >> 2) & 1) << 1) | (((bb >> 1) & 1) << 2);
      acc[i] += (float)s * (step * h2f(KLDG(S + (((long long)g16 * NPH + (cb >> 2)) * 32 + (cb & 3) * 8 + l) * 2 + (rr & 1))));
    }
  }
#pragma unroll
  for(int i = 0; i < 4; ++i){
    float a = acc[i];
    for(int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    acc[i] = a;
  }
  if(ns == 1){
    if(live && lane == 0)
      for(int i = 0; i < 4; ++i) Y[row0 + i] = acc[i];
    return;
  }
  if(lane == 0)
    for(int i = 0; i < 4; ++i) part[wb][i] = acc[i];
  __syncthreads();
  if(live && gw == 0 && lane < 4){
    float a = 0.f;
    for(int j = 0; j < ns; ++j) a += part[wb + j][lane];
    Y[row0 + lane] = a;
  }
}

/* k_g4t (KINDI_G4Q=2): k_g4v's arithmetic exactly (fp32 inputs; per weight s += -x, 0 or x in the same order), with
   the base-3 digits from a shared-memory table: each packed byte gives four floats in {-1, 0, 1} by one 16-byte load,
   and s = fma(t, x, s) per weight (an fma by +-1 or 0 is the same add as k_g4v's). Same bits as k_g4v. */
extern "C" __global__ void __launch_bounds__(256) k_g4t(
    const unsigned char* __restrict__ W0, const unsigned short* __restrict__ S0, float* __restrict__ Y0, int R0,
    const unsigned char* __restrict__ W1, const unsigned short* __restrict__ S1, float* __restrict__ Y1, int R1,
    const unsigned char* __restrict__ W2, const unsigned short* __restrict__ S2, float* __restrict__ Y2, int R2,
    const float* __restrict__ x, int C){
  __shared__ float4 tf[256];
  for(int c = threadIdx.x; c < 256; c += blockDim.x){
    float t[4];
    unsigned int cc = (unsigned int)c;
    for(int e = 0; e < 4; ++e){
      const unsigned int c3 = cc / 3u, dg = cc - 3u * c3;
      t[e] = dg == 0u ? -1.f : (dg == 2u ? 1.f : 0.f);
      cc = c3;
    }
    tf[c] = make_float4(t[0], t[1], t[2], t[3]);
  }
  __syncthreads();
  const int m = blockIdx.y;
  const unsigned char* W = m == 0 ? W0 : (m == 1 ? W1 : W2);
  const unsigned short* S = m == 0 ? S0 : (m == 1 ? S1 : S2);
  float* Y = m == 0 ? Y0 : (m == 1 ? Y1 : Y2);
  const int R = m == 0 ? R0 : (m == 1 ? R1 : R2);
  const int lane = threadIdx.x & 31, quad = blockIdx.x * 8 + (threadIdx.x >> 5);
  if(quad * 4 >= R) return;
  const int row0 = quad * 4, g16 = row0 >> 4, rq = (row0 >> 2) & 3, NPH = C >> 9;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for(int ph = 0; ph < NPH; ++ph){
    const long long u = (((long long)g16 * NPH + ph) * 4 + rq) * 32 + lane;
    const uint4 v = KLDG((const uint4*)(W + u * 16));
    const float4* xp = (const float4*)(x + ph * 512 + lane * 16);
    const float4 xa = KLDG(xp), xb = KLDG(xp + 1), xc = KLDG(xp + 2), xd = KLDG(xp + 3);
    const float xs[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w, xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
    const unsigned int words[4] = {v.x, v.y, v.z, v.w};
    const int cb = ph * 4 + (lane >> 3);
#pragma unroll
    for(int i = 0; i < 4; ++i){
      unsigned int wd = words[i];
      float s = 0.f;
#pragma unroll
      for(int q = 0; q < 4; ++q){
        const float4 t = tf[wd & 255u];
        wd >>= 8;
        s = __fmaf_rn(t.x, xs[q * 4 + 0], s);
        s = __fmaf_rn(t.y, xs[q * 4 + 1], s);
        s = __fmaf_rn(t.z, xs[q * 4 + 2], s);
        s = __fmaf_rn(t.w, xs[q * 4 + 3], s);
      }
      const int row = row0 + i, rr = row & 15, bb = rr & ~1;
      const int l = ((bb >> 3) & 1) | (((bb >> 2) & 1) << 1) | (((bb >> 1) & 1) << 2);
      acc[i] += s * h2f(KLDG(S + (((long long)g16 * NPH + (cb >> 2)) * 32 + (cb & 3) * 8 + l) * 2 + (rr & 1)));
    }
  }
#pragma unroll
  for(int i = 0; i < 4; ++i){
    float a = acc[i];
    for(int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if(lane == 0) Y[row0 + i] = a;
  }
}
