/* Decode GEMV over the 2-bit k_g4 layout without a per-launch table build (1.0 R1, KINDI_G4V, default on sm_80+):
   y[r] = sum over 128-column blocks b of d[r][b] * sum_c w[r][c] x[c], w in {-1, 0, 1} (base-3 digits, 4 a byte).
   One warp takes the 4 rows of a row quad: per 512-column phase, lane L reads 16 bytes, 4 rows x 4
   column quads (columns 16 L .. 16 L + 15, all in 128-column block L / 8), so a warp reads 512 contiguous bytes a
   phase; the 4 row sums are added across the warp at the end. Up to three matrices with the same input in one launch
   (blockIdx.y), as k_g4. Another summation order than k_g4. (Variants with the input in shared memory, a table of
   trits or 4 phases of loads in flight measured the same or slower on an RTX 3080.) */
extern "C" __global__ void __launch_bounds__(256) k_g4v(
    const unsigned char* __restrict__ W0, const unsigned short* __restrict__ S0, float* __restrict__ Y0, int R0,
    const unsigned char* __restrict__ W1, const unsigned short* __restrict__ S1, float* __restrict__ Y1, int R1,
    const unsigned char* __restrict__ W2, const unsigned short* __restrict__ S2, float* __restrict__ Y2, int R2,
    const float* __restrict__ x, int C){
  const int m = blockIdx.y;
  const unsigned char* W = m == 0 ? W0 : (m == 1 ? W1 : W2);
  const unsigned short* S = m == 0 ? S0 : (m == 1 ? S1 : S2);
  float* Y = m == 0 ? Y0 : (m == 1 ? Y1 : Y2);
  const int R = m == 0 ? R0 : (m == 1 ? R1 : R2);
  const int lane = threadIdx.x & 31, quad = blockIdx.x * 8 + (threadIdx.x >> 5);     /* 8 warps, a row quad each */
  if(quad * 4 >= R) return;
  const int row0 = quad * 4, g16 = row0 >> 4, rq = (row0 >> 2) & 3, NPH = C >> 9;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for(int ph = 0; ph < NPH; ++ph){
    const long long u = (((long long)g16 * NPH + ph) * 4 + rq) * 32 + lane;
    const uint4 v = KLDG((const uint4*)(W + u * 16));
    const float4* xp = (const float4*)(x + ph * 512 + lane * 16);
    const float4 xa = KLDG(xp), xb = KLDG(xp + 1), xc = KLDG(xp + 2), xd = KLDG(xp + 3);
    const float xs[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w, xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
    const unsigned int words[4] = {v.x, v.y, v.z, v.w};      /* word i: row rq * 4 + i, column quads 0 .. 3 */
    const int cb = ph * 4 + (lane >> 3);                      /* this lane's 128-column block */
#pragma unroll
    for(int i = 0; i < 4; ++i){
      unsigned int wd = words[i];
      float s = 0.f;
#pragma unroll
      for(int q = 0; q < 4; ++q){
        unsigned int c = wd & 255u;
        wd >>= 8;
#pragma unroll
        for(int e = 0; e < 4; ++e){
          const unsigned int c3 = (c * 171u) >> 9, dg = c - 3u * c3;
          const float xv = xs[q * 4 + e];
          s += dg == 0u ? -xv : (dg == 2u ? xv : 0.f);
          c = c3;
        }
      }
      /* the row's scale for block cb (k_g4's lane order within the 16-row group) */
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
