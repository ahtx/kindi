/* Prompt GEMM on int8 tensor cores (1.0 R1, sm_80+): Y[t][r] = sum over 128-column groups g of
     d[r][g] * xs[t][g] * sum_c w[r][c] * q[t][c]
   w: the 2-bit k_g4 layout's trits (-1, 0, 1), unpacked per byte (4 trits = 4 columns) by a table into the int8 A
   fragments of mma.sync m16n8k32 s8; q: the activations as int8 per (token, 128-column group), scale xs (k_q8x_T2's
   XQ / XS layout: XQ[(g * 32 + k4) * ldt + t] = 4 int8 of columns 4 k4 ..). Each group's int32 products are scaled
   and added in fp32. Block: 128 rows x 64 tokens, 8 warps (4 x 32 rows by 2 x 32 tokens), each warp 2 x 4 tiles of
   16 x 8. grid (R / 128, ceil(T / 64), splits): block z adds the groups [z NB / splits, ...) into Y + z T ldy. */

#define MMA_RS 36          /* the weight tile's row stride in bytes (32 column quads + 4: no bank conflicts) */
#define MMA_TS 72          /* the activation tile's token stride in words (64 tokens + 8) */

__device__ __forceinline__ void mma_s8(int* c, const unsigned int* a, const unsigned int* b){
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

extern "C" __global__ void __launch_bounds__(256) k_mm_g4_mma(const unsigned char* __restrict__ Wb,
    const unsigned short* __restrict__ Sd, int R, int C, const unsigned int* __restrict__ XQ,
    const float* __restrict__ XS, int ldt, float* __restrict__ Y, int ldy, int T){
  __shared__ unsigned int lut[256];
  __shared__ unsigned char Wt[128 * MMA_RS];
  __shared__ unsigned int Xt[32 * MMA_TS];
  __shared__ float dsc[128], xsc[64];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gid = lane >> 2, t4 = lane & 3;
  const int r0 = blockIdx.x * 128, tk0 = blockIdx.y * 64, NPH = C >> 9, NB = C >> 7;
  const int b_lo = (int)((long long)blockIdx.z * NB / gridDim.z), b_hi = (int)((long long)(blockIdx.z + 1) * NB / gridDim.z);
  {
    /* byte -> 4 int8 trits (base-3 digits, least significant first: 0 -> -1, 1 -> 0, 2 -> 1) */
    unsigned int c = (unsigned int)tid, v = 0u;
    if(tid < 81)
      for(int q = 0; q < 4; ++q){ const unsigned int dg = c % 3u; c /= 3u; v |= ((unsigned int)((int)dg - 1) & 255u) << (8 * q); }
    lut[tid] = v;
  }
  const int wr = (w & 3) * 32, wt = (w >> 2) * 32;      /* the warp's rows and tokens in the block */
  float acc[2][4][4];
#pragma unroll
  for(int i = 0; i < 2; ++i)
#pragma unroll
    for(int j = 0; j < 4; ++j)
#pragma unroll
      for(int k = 0; k < 4; ++k) acc[i][j][k] = 0.f;
  for(int cb = b_lo; cb < b_hi; ++cb){
    __syncthreads();
    {
      /* weights: thread = (16-row group rg, row quad rq, lane-of-8 ln): one uint4 = 4 rows x 4 column quads */
      const int rg = tid >> 5, rq = (tid >> 3) & 3, ln = tid & 7;
      const int row = r0 + rg * 16 + rq * 4, ph = cb >> 2, lanei = (cb & 3) * 8 + ln;
      const long long u = (((long long)(row >> 4) * NPH + ph) * 4 + rq) * 32 + lanei;
      const uint4 v = KLDG((const uint4*)(Wb + u * 16));
      const unsigned int vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for(int i = 0; i < 4; ++i)        /* word i: row rq * 4 + i of the group, column quads ln * 4 .. + 3 */
        *(unsigned int*)(Wt + (rg * 16 + rq * 4 + i) * MMA_RS + ln * 4) = vv[i];
    }
    if(tid < 128){
      const int row = r0 + tid, rr = row & 15, bb = rr & ~1;
      const int l = ((bb >> 3) & 1) | (((bb >> 2) & 1) << 1) | (((bb >> 1) & 1) << 2);
      dsc[tid] = h2f(KLDG(Sd + (((long long)(row >> 4) * NPH + (cb >> 2)) * 32 + (cb & 3) * 8 + l) * 2 + (rr & 1)));
    } else if(tid < 192){
      const int t = tk0 + tid - 128;
      xsc[tid - 128] = t < T ? XS[(long long)cb * ldt + t] : 0.f;
    }
    for(int i = tid; i < 32 * 64; i += 256){
      const int q = i >> 6, tt = i & 63, t = tk0 + tt;
      Xt[q * MMA_TS + tt] = t < T ? XQ[((long long)cb * 32 + q) * ldt + t] : 0u;
    }
    __syncthreads();
    int ci[2][4][4];
#pragma unroll
    for(int i = 0; i < 2; ++i)
#pragma unroll
      for(int j = 0; j < 4; ++j)
#pragma unroll
        for(int k = 0; k < 4; ++k) ci[i][j][k] = 0;
#pragma unroll
    for(int ks = 0; ks < 4; ++ks){
      unsigned int a[2][4], b[4][2];
#pragma unroll
      for(int mt = 0; mt < 2; ++mt){
        const unsigned char* p0 = Wt + (wr + mt * 16 + gid) * MMA_RS + ks * 8 + t4;
        const unsigned char* p8 = p0 + 8 * MMA_RS;
        a[mt][0] = lut[p0[0]]; a[mt][1] = lut[p8[0]]; a[mt][2] = lut[p0[4]]; a[mt][3] = lut[p8[4]];
      }
#pragma unroll
      for(int nt = 0; nt < 4; ++nt){
        const int tt = wt + nt * 8 + gid;
        b[nt][0] = Xt[(ks * 8 + t4) * MMA_TS + tt];
        b[nt][1] = Xt[(ks * 8 + 4 + t4) * MMA_TS + tt];
      }
#pragma unroll
      for(int mt = 0; mt < 2; ++mt)
#pragma unroll
        for(int nt = 0; nt < 4; ++nt) mma_s8(ci[mt][nt], a[mt], b[nt]);
    }
#pragma unroll
    for(int mt = 0; mt < 2; ++mt)
#pragma unroll
      for(int nt = 0; nt < 4; ++nt){
        const int ra = wr + mt * 16 + gid, tb = wt + nt * 8 + t4 * 2;
        const float d0 = dsc[ra], d1 = dsc[ra + 8], x0 = xsc[tb], x1 = xsc[tb + 1];
        acc[mt][nt][0] += (float)ci[mt][nt][0] * (d0 * x0);
        acc[mt][nt][1] += (float)ci[mt][nt][1] * (d0 * x1);
        acc[mt][nt][2] += (float)ci[mt][nt][2] * (d1 * x0);
        acc[mt][nt][3] += (float)ci[mt][nt][3] * (d1 * x1);
      }
  }
  float* Yz = Y + (long long)blockIdx.z * T * ldy;
#pragma unroll
  for(int mt = 0; mt < 2; ++mt)
#pragma unroll
    for(int nt = 0; nt < 4; ++nt){
      const int r = r0 + wr + mt * 16 + gid, t = tk0 + wt + nt * 8 + t4 * 2;
      if(t < T){ Yz[(long long)t * ldy + r] = acc[mt][nt][0]; Yz[(long long)t * ldy + r + 8] = acc[mt][nt][2]; }
      if(t + 1 < T){ Yz[(long long)(t + 1) * ldy + r] = acc[mt][nt][1]; Yz[(long long)(t + 1) * ldy + r + 8] = acc[mt][nt][3]; }
    }
}

/* 32-column activation scales for the int8 prompt GEMM (1.0 R1, KINDI_CHUNK_Q32=1, opt-in until gated): k_q8x32_T2
   quantizes each (token, 32 columns) with its own scale (XS[(g * 4 + s) * ldt + t], s = the 32-column step of group
   g), and k_mm_g4_mma32 scales each k32 step's int32 products by d[r][g] * xs[t][g][s] before the fp32 sum. Four times
   the scale work of k_mm_g4_mma, about a quarter of the activation rounding error at outliers. */
extern "C" __global__ void __launch_bounds__(256) k_q8x32_T2(const float* __restrict__ X, int ldx,
    unsigned int* __restrict__ XQ, float* __restrict__ XS, int ldt, int T){
  /* grid (K / 128, ceil(T / 64)), block 256 (8 warps x 8 tokens); XQ as k_q8x_T2 */
  __shared__ unsigned int Q[32][65];
  const int g = blockIdx.x, t0 = blockIdx.y * 64, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  for(int i = 0; i < 8; ++i){
    const int tt = w * 8 + i, t = t0 + tt;
    if(t < T){
      const float4 v = *(const float4*)(X + (long long)t * ldx + g * 128 + lane * 4);
      float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
      for(int o = 4; o > 0; o >>= 1) a = fmaxf(a, KSHFLX(a, o));     /* the 8 lanes of this 32-column step */
      const float id = a != 0.0f ? 127.0f / a : 0.0f;
      Q[lane][tt] = ((unsigned int)(__float2int_rn(v.x * id) & 255)) | ((unsigned int)(__float2int_rn(v.y * id) & 255) << 8) |
                    ((unsigned int)(__float2int_rn(v.z * id) & 255) << 16) | ((unsigned int)(__float2int_rn(v.w * id) & 255) << 24);
      if((lane & 7) == 0) XS[((long long)g * 4 + (lane >> 3)) * ldt + t] = a / 127.0f;
    }
  }
  __syncthreads();
  for(int i = threadIdx.x; i < 32 * 64; i += 256){
    const int k4 = i >> 6, tt = i & 63, t = t0 + tt;
    if(t < T) XQ[((long long)g * 32 + k4) * ldt + t] = Q[k4][tt];
  }
}

extern "C" __global__ void __launch_bounds__(256) k_mm_g4_mma32(const unsigned char* __restrict__ Wb,
    const unsigned short* __restrict__ Sd, int R, int C, const unsigned int* __restrict__ XQ,
    const float* __restrict__ XS, int ldt, float* __restrict__ Y, int ldy, int T){
  __shared__ unsigned int lut[256];
  __shared__ unsigned char Wt[128 * MMA_RS];
  __shared__ unsigned int Xt[32 * MMA_TS];
  __shared__ float dsc[128], xsc[4][64];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gid = lane >> 2, t4 = lane & 3;
  const int r0 = blockIdx.x * 128, tk0 = blockIdx.y * 64, NPH = C >> 9, NB = C >> 7;
  const int b_lo = (int)((long long)blockIdx.z * NB / gridDim.z), b_hi = (int)((long long)(blockIdx.z + 1) * NB / gridDim.z);
  {
    unsigned int c = (unsigned int)tid, v = 0u;
    if(tid < 81)
      for(int q = 0; q < 4; ++q){ const unsigned int dg = c % 3u; c /= 3u; v |= ((unsigned int)((int)dg - 1) & 255u) << (8 * q); }
    lut[tid] = v;
  }
  const int wr = (w & 3) * 32, wt = (w >> 2) * 32;
  float acc[2][4][4];
#pragma unroll
  for(int i = 0; i < 2; ++i)
#pragma unroll
    for(int j = 0; j < 4; ++j)
#pragma unroll
      for(int k = 0; k < 4; ++k) acc[i][j][k] = 0.f;
  for(int cb = b_lo; cb < b_hi; ++cb){
    __syncthreads();
    {
      const int rg = tid >> 5, rq = (tid >> 3) & 3, ln = tid & 7;
      const int row = r0 + rg * 16 + rq * 4, ph = cb >> 2, lanei = (cb & 3) * 8 + ln;
      const long long u = (((long long)(row >> 4) * NPH + ph) * 4 + rq) * 32 + lanei;
      const uint4 v = KLDG((const uint4*)(Wb + u * 16));
      const unsigned int vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for(int i = 0; i < 4; ++i)
        *(unsigned int*)(Wt + (rg * 16 + rq * 4 + i) * MMA_RS + ln * 4) = vv[i];
    }
    if(tid < 128){
      const int row = r0 + tid, rr = row & 15, bb = rr & ~1;
      const int l = ((bb >> 3) & 1) | (((bb >> 2) & 1) << 1) | (((bb >> 1) & 1) << 2);
      dsc[tid] = h2f(KLDG(Sd + (((long long)(row >> 4) * NPH + (cb >> 2)) * 32 + (cb & 3) * 8 + l) * 2 + (rr & 1)));
    }
    {
      const int s = tid >> 6, tt = tid & 63, t = tk0 + tt;     /* 256 threads: 4 steps x 64 tokens */
      xsc[s][tt] = t < T ? XS[((long long)cb * 4 + s) * ldt + t] : 0.f;
    }
    for(int i = tid; i < 32 * 64; i += 256){
      const int q = i >> 6, tt = i & 63, t = tk0 + tt;
      Xt[q * MMA_TS + tt] = t < T ? XQ[((long long)cb * 32 + q) * ldt + t] : 0u;
    }
    __syncthreads();
#pragma unroll
    for(int ks = 0; ks < 4; ++ks){
      int ci[2][4][4];
#pragma unroll
      for(int i = 0; i < 2; ++i)
#pragma unroll
        for(int j = 0; j < 4; ++j)
#pragma unroll
          for(int k = 0; k < 4; ++k) ci[i][j][k] = 0;
      unsigned int a[2][4], b[4][2];
#pragma unroll
      for(int mt = 0; mt < 2; ++mt){
        const unsigned char* p0 = Wt + (wr + mt * 16 + gid) * MMA_RS + ks * 8 + t4;
        const unsigned char* p8 = p0 + 8 * MMA_RS;
        a[mt][0] = lut[p0[0]]; a[mt][1] = lut[p8[0]]; a[mt][2] = lut[p0[4]]; a[mt][3] = lut[p8[4]];
      }
#pragma unroll
      for(int nt = 0; nt < 4; ++nt){
        const int tt = wt + nt * 8 + gid;
        b[nt][0] = Xt[(ks * 8 + t4) * MMA_TS + tt];
        b[nt][1] = Xt[(ks * 8 + 4 + t4) * MMA_TS + tt];
      }
#pragma unroll
      for(int mt = 0; mt < 2; ++mt)
#pragma unroll
        for(int nt = 0; nt < 4; ++nt) mma_s8(ci[mt][nt], a[mt], b[nt]);
#pragma unroll
      for(int mt = 0; mt < 2; ++mt)
#pragma unroll
        for(int nt = 0; nt < 4; ++nt){
          const int ra = wr + mt * 16 + gid, tb = wt + nt * 8 + t4 * 2;
          const float d0 = dsc[ra], d1 = dsc[ra + 8], x0 = xsc[ks][tb], x1 = xsc[ks][tb + 1];
          acc[mt][nt][0] += (float)ci[mt][nt][0] * (d0 * x0);
          acc[mt][nt][1] += (float)ci[mt][nt][1] * (d0 * x1);
          acc[mt][nt][2] += (float)ci[mt][nt][2] * (d1 * x0);
          acc[mt][nt][3] += (float)ci[mt][nt][3] * (d1 * x1);
        }
    }
  }
  float* Yz = Y + (long long)blockIdx.z * T * ldy;
#pragma unroll
  for(int mt = 0; mt < 2; ++mt)
#pragma unroll
    for(int nt = 0; nt < 4; ++nt){
      const int r = r0 + wr + mt * 16 + gid, t = tk0 + wt + nt * 8 + t4 * 2;
      if(t < T){ Yz[(long long)t * ldy + r] = acc[mt][nt][0]; Yz[(long long)t * ldy + r + 8] = acc[mt][nt][2]; }
      if(t + 1 < T){ Yz[(long long)(t + 1) * ldy + r] = acc[mt][nt][1]; Yz[(long long)(t + 1) * ldy + r + 8] = acc[mt][nt][3]; }
    }
}

/* k_gdn_delta4_T: k_gdn_delta_T with 4 threads a column (1.0 R1, KINDI_CHUNK_GDN4=1, opt-in): thread (j, p) keeps
   rows 32 p .. 32 p + 31 of column j of the head's state in registers; the two sums over the rows (k^T eM and
   q^T M) are four partial sums added across the quad (another rounding than k_gdn_delta's one chain). grid (NV),
   block 512: 4 x the threads of k_gdn_delta_T and a 32-long chain a token instead of 128. */
extern "C" __global__ void __launch_bounds__(512) k_gdn_delta4_T(float* __restrict__ M, const float* __restrict__ q,
    const float* __restrict__ k, int ldqk, const float* __restrict__ v, int ldv, const float* __restrict__ g,
    const float* __restrict__ beta, int ldg, float* __restrict__ out, int ldo, float scale, int n_k_heads, int T){
  const int h = blockIdx.x, tid = threadIdx.x, j = tid >> 2, p = tid & 3, kh = h % n_k_heads;
  __shared__ float ks[128], qs[128];
  float* Mh = M + (long long)h * 128 * 128;
  float m[32];
#pragma unroll
  for(int i = 0; i < 32; ++i) m[i] = Mh[(p * 32 + i) * 128 + j];
  for(int tok = 0; tok < T; ++tok){
    __syncthreads();
    if(tid < 128) ks[tid] = k[(long long)tok * ldqk + kh * 128 + tid];
    else if(tid < 256) qs[tid - 128] = q[(long long)tok * ldqk + kh * 128 + tid - 128];
    __syncthreads();
    const float e = expf(g[(long long)tok * ldg + h]);
    float sk = 0.f;
#pragma unroll
    for(int i = 0; i < 32; ++i) sk += (m[i] * e) * ks[p * 32 + i];
    sk += __shfl_xor_sync(0xffffffffu, sk, 1);
    sk += __shfl_xor_sync(0xffffffffu, sk, 2);
    const float dd = (v[(long long)tok * ldv + h * 128 + j] - sk) * beta[(long long)tok * ldg + h];
    float o = 0.f;
#pragma unroll
    for(int i = 0; i < 32; ++i){
      const float mm = m[i] * e + ks[p * 32 + i] * dd;
      m[i] = mm;
      o += mm * qs[p * 32 + i];
    }
    o += __shfl_xor_sync(0xffffffffu, o, 1);
    o += __shfl_xor_sync(0xffffffffu, o, 2);
    if(p == 0) out[(long long)tok * ldo + h * 128 + j] = o * scale;
  }
#pragma unroll
  for(int i = 0; i < 32; ++i) Mh[(p * 32 + i) * 128 + j] = m[i];
}

/* k_gdn_delta_T with the next token's inputs fetched while this token computes (1.0 R1, default with the mma GEMM;
   KINDI_CHUNK_GDNP=0: k_gdn_delta_T): the same arithmetic, in the same order, as k_gdn_delta_T (bit-identical); the
   per-token chain was waiting on its global loads (k, q, v, g, beta) after each barrier. */
extern "C" __global__ void __launch_bounds__(128) k_gdn_deltap_T(float* __restrict__ M, const float* __restrict__ q,
    const float* __restrict__ k, int ldqk, const float* __restrict__ v, int ldv, const float* __restrict__ g,
    const float* __restrict__ beta, int ldg, float* __restrict__ out, int ldo, float scale, int n_k_heads, int T){
  const int h = blockIdx.x, j = threadIdx.x, kh = h % n_k_heads;
  __shared__ float ks[2][128], qs[2][128];
  float* Mh = M + (long long)h * 128 * 128;
  float m[128];
#pragma unroll
  for(int i = 0; i < 128; ++i) m[i] = Mh[i * 128 + j];
  float nk = 0.f, nq = 0.f, nv = 0.f, ng = 0.f, nb = 0.f;
  if(T > 0){
    nk = k[kh * 128 + j]; nq = q[kh * 128 + j]; nv = v[h * 128 + j]; ng = g[h]; nb = beta[h];
  }
  for(int tok = 0; tok < T; ++tok){
    const int b = tok & 1;
    ks[b][j] = nk; qs[b][j] = nq;
    const float vj = nv, gg = ng, bb = nb;
    if(tok + 1 < T){
      const long long o1 = (long long)(tok + 1) * ldqk + kh * 128 + j;
      nk = k[o1]; nq = q[o1]; nv = v[(long long)(tok + 1) * ldv + h * 128 + j];
      ng = g[(long long)(tok + 1) * ldg + h]; nb = beta[(long long)(tok + 1) * ldg + h];
    }
    __syncthreads();
    const float e = expf(gg);
    float s4[4] = {0.f, 0.f, 0.f, 0.f}, o4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for(int i = 0; i < 128; ++i) s4[i & 3] += (m[i] * e) * ks[b][i];
    const float dd = (vj - ((s4[0] + s4[1]) + (s4[2] + s4[3]))) * bb;
#pragma unroll
    for(int i = 0; i < 128; ++i){
      const float mm = m[i] * e + ks[b][i] * dd;
      m[i] = mm;
      o4[i & 3] += mm * qs[b][i];
    }
    out[(long long)tok * ldo + h * 128 + j] = ((o4[0] + o4[1]) + (o4[2] + o4[3])) * scale;
  }
#pragma unroll
  for(int i = 0; i < 128; ++i) Mh[i * 128 + j] = m[i];
}

/* k_gdn_delta_T with 4 threads a column and no block barriers (1.0 R1, KINDI_CHUNK_GDN4W=1, opt-in until measured and gated):
   a warp takes 8 columns x 4 row quarters of one head; thread (j, p) keeps rows 32 p .. 32 p + 31 of column j in
   registers, reads k and q of its rows straight from global memory (L1) every token, and the quarter sums are added
   across the quad with shuffles: the dependent chain a token is 32 multiply-adds instead of 128, and nothing waits on
   another warp. grid (NV, 4), block 128 (4 warps = 32 columns). Another rounding than k_gdn_delta_T. */
extern "C" __global__ void __launch_bounds__(128) k_gdn_delta4w_T(float* __restrict__ M, const float* __restrict__ q,
    const float* __restrict__ k, int ldqk, const float* __restrict__ v, int ldv, const float* __restrict__ g,
    const float* __restrict__ beta, int ldg, float* __restrict__ out, int ldo, float scale, int n_k_heads, int T){
  const int h = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5, kh = h % n_k_heads;
  const int j = blockIdx.y * 32 + w * 8 + (lane >> 2), p = lane & 3;
  float* Mh = M + (long long)h * 128 * 128;
  float m[32];
#pragma unroll
  for(int i = 0; i < 32; ++i) m[i] = Mh[(p * 32 + i) * 128 + j];
  for(int tok = 0; tok < T; ++tok){
    const float* kr = k + (long long)tok * ldqk + kh * 128 + p * 32;
    const float* qr = q + (long long)tok * ldqk + kh * 128 + p * 32;
    const float e = expf(g[(long long)tok * ldg + h]), bt = beta[(long long)tok * ldg + h];
    const float vj = v[(long long)tok * ldv + h * 128 + j];
    float ks[32], qs[32];
#pragma unroll
    for(int i = 0; i < 32; i += 4){
      const float4 a = *(const float4*)(kr + i), b = *(const float4*)(qr + i);
      ks[i] = a.x; ks[i + 1] = a.y; ks[i + 2] = a.z; ks[i + 3] = a.w;
      qs[i] = b.x; qs[i + 1] = b.y; qs[i + 2] = b.z; qs[i + 3] = b.w;
    }
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for(int i = 0; i < 32; i += 2){ s0 += (m[i] * e) * ks[i]; s1 += (m[i + 1] * e) * ks[i + 1]; }
    float sk = s0 + s1;
    sk += __shfl_xor_sync(0xffffffffu, sk, 1);
    sk += __shfl_xor_sync(0xffffffffu, sk, 2);
    const float dd = (vj - sk) * bt;
    float o0 = 0.f, o1 = 0.f;
#pragma unroll
    for(int i = 0; i < 32; i += 2){
      const float ma = m[i] * e + ks[i] * dd, mb = m[i + 1] * e + ks[i + 1] * dd;
      m[i] = ma; m[i + 1] = mb;
      o0 += ma * qs[i]; o1 += mb * qs[i + 1];
    }
    float o = o0 + o1;
    o += __shfl_xor_sync(0xffffffffu, o, 1);
    o += __shfl_xor_sync(0xffffffffu, o, 2);
    if(p == 0) out[(long long)tok * ldo + h * 128 + j] = o * scale;
  }
#pragma unroll
  for(int i = 0; i < 32; ++i) Mh[(p * 32 + i) * 128 + j] = m[i];
}
