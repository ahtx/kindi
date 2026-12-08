/* Prompt attention on fp16 tensor cores (1.0 R1, sm_80+; KINDI_CHUNK_ATTN_MMA=0: k_att_flash16_T): the same signature,
   grid and split results (PO) as k_att_flash16_T. Block: 64 query rows (row r = token r / G, head kv G + r % G) of kv
   head blockIdx.y over the key tiles of split blockIdx.z, 8 warps: warp w takes rows 16 (w & 3) .. + 15 and output
   features 128 (w >> 2) .. + 127 (both halves compute the same scores). Scores Q K^T and values P V are
   mma.sync m16n8k16 (fp16 in, fp32 sums); scale 1/16, causal mask, online softmax in fp32 (natural exp, as the
   flash kernel). Q is rounded to fp16 (K/V are fp16 in the cache); P is rounded to fp16 for P V. */
#define AT_PT 32            /* key positions a tile */
#define AT_KS 264           /* K tile row stride (halves) */
#define AT_VS 40            /* transposed V tile row stride (halves) */

__device__ __forceinline__ void mma_f16(float* c, const unsigned int* a, const unsigned int* b){
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ unsigned int pack_h2(float lo, float hi){
  unsigned int r;                       /* cvt.rn.f16x2.f32 d, a, b: a in the upper half, b in the lower */
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

extern "C" __global__ void __launch_bounds__(256) k_att_mma_T(const unsigned short* __restrict__ Kc,
    const unsigned short* __restrict__ Vc, const float* __restrict__ qr, int ldq, const float* __restrict__ gatev,
    int ldg, float* __restrict__ att, int lda, int pos, int T, int n_kv, int G, int NH, float* __restrict__ PO){
  __shared__ unsigned short Ks[AT_PT * AT_KS];
  __shared__ unsigned short Vt[256 * AT_VS];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, gid = lane >> 2, t4 = lane & 3;
  const int kv = blockIdx.y, r0 = blockIdx.x * 64, nrow = T * G;
  const int rw = (w & 3) * 16, dh = w >> 2;
  const int rlast = min(r0 + 63, nrow - 1), nblk = pos + rlast / G + 1;
  const int rA = r0 + rw + gid, rB = rA + 8;
  const int lastA = rA < nrow ? pos + rA / G : -1, lastB = rB < nrow ? pos + rB / G : -1;   /* last visible position */
  /* Q fragments for the 16 steps of 16 features */
  unsigned int qa[16][4];
  {
    const float* qA = rA < nrow ? qr + (long long)(rA / G) * ldq + (kv * G + rA % G) * 256 : 0;
    const float* qB = rB < nrow ? qr + (long long)(rB / G) * ldq + (kv * G + rB % G) * 256 : 0;
#pragma unroll
    for(int ks = 0; ks < 16; ++ks){
      const int d0 = ks * 16 + t4 * 2, d8 = d0 + 8;
      float2 a0 = make_float2(0.f, 0.f), b0 = a0, a8 = a0, b8 = a0;
      if(qA){ a0 = *(const float2*)(qA + d0); a8 = *(const float2*)(qA + d8); }
      if(qB){ b0 = *(const float2*)(qB + d0); b8 = *(const float2*)(qB + d8); }
      qa[ks][0] = pack_h2(a0.x, a0.y); qa[ks][1] = pack_h2(b0.x, b0.y);
      qa[ks][2] = pack_h2(a8.x, a8.y); qa[ks][3] = pack_h2(b8.x, b8.y);
    }
  }
  float o[16][4];
#pragma unroll
  for(int i = 0; i < 16; ++i){ o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
  float mA = KNEGINF, mB = KNEGINF, lA = 0.f, lB = 0.f;
  const int ntl = (nblk + AT_PT - 1) / AT_PT, z = blockIdx.z, Z = gridDim.z;
  const int tlo = (int)((long long)z * ntl / Z), thi = (int)((long long)(z + 1) * ntl / Z);
  for(int tl = tlo; tl < thi; ++tl){
    const int p0 = tl * AT_PT;
    __syncthreads();
    /* K tile [32][256] and V tile transposed [256][32], zero past nblk */
    for(int i = tid; i < AT_PT * 32; i += 256){
      const int pp = i >> 5, c8 = (i & 31) * 8, p = p0 + pp;
      uint4 kk = make_uint4(0u, 0u, 0u, 0u), vv = kk;
      if(p < nblk){
        kk = KLDG((const uint4*)(Kc + ((long long)p * n_kv + kv) * 256 + c8));
        vv = KLDG((const uint4*)(Vc + ((long long)p * n_kv + kv) * 256 + c8));
      }
      *(uint4*)(Ks + pp * AT_KS + c8) = kk;
      const unsigned short* vh = (const unsigned short*)&vv;
#pragma unroll
      for(int e = 0; e < 8; ++e) Vt[(c8 + e) * AT_VS + pp] = vh[e];
    }
    __syncthreads();
    /* scores: 16 rows x 32 positions = 4 tiles of 8 */
    float s[4][4];
#pragma unroll
    for(int nt = 0; nt < 4; ++nt){
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
      const unsigned short* kr = Ks + (nt * 8 + gid) * AT_KS + t4 * 2;
#pragma unroll
      for(int ks = 0; ks < 16; ++ks){
        const unsigned int kb[2] = {*(const unsigned int*)(kr + ks * 16), *(const unsigned int*)(kr + ks * 16 + 8)};
        mma_f16(s[nt], qa[ks], kb);
      }
    }
    /* scale, mask, online softmax per row (rows A: s[.][0..1], B: s[.][2..3]; the quad holds a row's 32 positions) */
    float tmA = KNEGINF, tmB = KNEGINF;
#pragma unroll
    for(int nt = 0; nt < 4; ++nt)
#pragma unroll
      for(int e = 0; e < 2; ++e){
        const int p = p0 + nt * 8 + t4 * 2 + e;
        s[nt][e] = p <= lastA ? s[nt][e] * 0.0625f : KNEGINF;
        s[nt][2 + e] = p <= lastB ? s[nt][2 + e] * 0.0625f : KNEGINF;
        tmA = fmaxf(tmA, s[nt][e]); tmB = fmaxf(tmB, s[nt][2 + e]);
      }
    tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 1)); tmA = fmaxf(tmA, __shfl_xor_sync(0xffffffffu, tmA, 2));
    tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 1)); tmB = fmaxf(tmB, __shfl_xor_sync(0xffffffffu, tmB, 2));
    const float nmA = fmaxf(mA, tmA), nmB = fmaxf(mB, tmB);
    const float cA = nmA == KNEGINF ? 1.f : expf(mA - nmA), cB = nmB == KNEGINF ? 1.f : expf(mB - nmB);
    float sumA = 0.f, sumB = 0.f;
#pragma unroll
    for(int nt = 0; nt < 4; ++nt)
#pragma unroll
      for(int e = 0; e < 2; ++e){
        const float pa = nmA == KNEGINF ? 0.f : expf(s[nt][e] - nmA);
        const float pb = nmB == KNEGINF ? 0.f : expf(s[nt][2 + e] - nmB);
        s[nt][e] = pa; s[nt][2 + e] = pb; sumA += pa; sumB += pb;
      }
    sumA += __shfl_xor_sync(0xffffffffu, sumA, 1); sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
    sumB += __shfl_xor_sync(0xffffffffu, sumB, 1); sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
    lA = lA * cA + sumA; lB = lB * cB + sumB; mA = nmA; mB = nmB;
#pragma unroll
    for(int i = 0; i < 16; ++i){ o[i][0] *= cA; o[i][1] *= cA; o[i][2] *= cB; o[i][3] *= cB; }
    /* values: P (16 x 32, two steps of 16 positions) times V (32 x this warp's 128 features) */
#pragma unroll
    for(int kk = 0; kk < 2; ++kk){
      const unsigned int pa[4] = {pack_h2(s[2 * kk][0], s[2 * kk][1]), pack_h2(s[2 * kk][2], s[2 * kk][3]),
                                  pack_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), pack_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
      for(int nd = 0; nd < 16; ++nd){
        const unsigned short* vr = Vt + (dh * 128 + nd * 8 + gid) * AT_VS + kk * 16 + t4 * 2;
        const unsigned int vb[2] = {*(const unsigned int*)vr, *(const unsigned int*)(vr + 8)};
        mma_f16(o[nd], pa, vb);
      }
    }
  }
  /* results */
  const int rows[2] = {rA, rB};
  const float ms[2] = {mA, mB}, ls[2] = {lA, lB};
#pragma unroll
  for(int hrow = 0; hrow < 2; ++hrow){
    const int r = rows[hrow];
    if(r >= nrow) continue;
    if(Z > 1){
      float* po = PO + (((long long)z * n_kv + kv) * nrow + r) * 260;
#pragma unroll
      for(int nd = 0; nd < 16; ++nd){
        const int d = dh * 128 + nd * 8 + t4 * 2;
        po[d] = o[nd][hrow * 2]; po[d + 1] = o[nd][hrow * 2 + 1];
      }
      if(dh == 0 && t4 == 0){ po[256] = ms[hrow]; po[257] = ls[hrow]; }
    } else {
      const int t = r / G, hh = kv * G + r % G;
      const float il = 1.0f / ls[hrow];
#pragma unroll
      for(int nd = 0; nd < 16; ++nd){
        const int d = dh * 128 + nd * 8 + t4 * 2;
        const float g0 = gatev[(long long)t * ldg + hh * 512 + 256 + d], g1 = gatev[(long long)t * ldg + hh * 512 + 256 + d + 1];
        att[(long long)t * lda + hh * 256 + d] = (o[nd][hrow * 2] * il) * (1.0f / (1.0f + expf(-g0)));
        att[(long long)t * lda + hh * 256 + d + 1] = (o[nd][hrow * 2 + 1] * il) * (1.0f / (1.0f + expf(-g1)));
      }
    }
  }
}
