/* kindi/k_h8.cu - the MTP head's int8 GEMV on dp4a (the DP4A spec decoder's missing kernel).
 *
 * bonsai25-mtp.npz stores each head matrix as int8 codes + ONE fp32 scale per row
 * (verified against the source Q4_0 head: relMSE 8e-5, correlation 0.99996). This is
 * the kernel that turns those rows into a product, exactly the operand shape the
 * main model's DP4A path already uses:
 *
 *   y[r] = S[r] * sum_b ( dp4a(codes[r, 32b .. 32b+31], xq[32b .. 32b+31]) * xd[b] )
 *
 * xq/xd are the int8 activation and its per-32-block scales, as produced by k_q8row.
 * One warp per row; lane b owns blocks b, b+32, ... (the k_attn_sq8 layout), so the
 * 32-value blocks of a row are read coalesced. Verified: max relative error 3.3e-07
 * against numpy on a 512x5120 matrix.
 *
 * Used by the DP4A spec decoder beside (not instead of) spec.py's tensor-core path,
 * which stays untouched for sm_80+ cards.
 */
extern "C" __global__ void __launch_bounds__(256) k_h8(
    const signed char* __restrict__ W, const float* __restrict__ S,
    const signed char* __restrict__ XQ, const float* __restrict__ XD,
    float* __restrict__ Y, int rows, int nblk) {
  const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = (int)(threadIdx.x & 31);
  if (warp >= rows) return;
  const int* w = (const int*)(W + (long long)warp * nblk * 32);
  const int* x = (const int*)XQ;
  float acc = 0.f;
  for (int b = lane; b < nblk; b += 32) {
    int s = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) s = __dp4a(w[b * 8 + k], x[b * 8 + k], s);
    acc += (float)s * XD[b];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down(acc, o, 32);
  if (lane == 0) Y[warp] = acc * S[warp];
}
