/* lfm3.cu - the LFM3-specific kernels of the Kindi LFM3 engine (kindi/lfm3.py), appended to the nbq.cu module.

   LFM3 (Liquid AI) layers: gated short convolutions (width 7) and attention with per-head RMSNorm on Q and K, RoPE
   on halves with a frequency table per layer, and a sigmoid gate per head on the attention output; every sublayer
   output is RMS-normed before the residual add (sandwich norm). The matrix products are those of nbq.cu.

   Every kernel takes n token rows (grid y = token), so the one-token step and the n-token check pass are the same
   code. */

/* x[t] += RMSnorm(br[t]) * wpost; then the int8 runs of RMSnorm(x[t]) * wnext. One block of 1024 threads per token. */
extern "C" __global__ void __launch_bounds__(1024) lfm_post_add_rms_q8_rows(float* x, const float* br,
        const float* wpost, const float* wnext, int n, float eps, signed char* xq, float* xs) {
    const size_t o = (size_t)blockIdx.x * n;
    __shared__ float red[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float ss = 0.0f;
    for (int i = tid; i < n; i += 1024) { float v = br[o + i]; ss = __fmaf_rn(v, v, ss); }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) { ss = warp_sum(red[lane]); if (lane == 0) red[0] = ss; }
    __syncthreads();
    const float s1 = rsqrtf(red[0] / (float)n + eps);
    __syncthreads();
    ss = 0.0f;
    for (int i = tid; i < n; i += 1024) {
        float v = x[o + i] + __fmul_rn(__fmul_rn(s1, br[o + i]), wpost[i]);
        x[o + i] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) { ss = warp_sum(red[lane]); if (lane == 0) red[0] = ss; }
    __syncthreads();
    const float s2 = rsqrtf(red[0] / (float)n + eps);
    for (int g = warp; g < n / 32; g += 32) {
        int i = 32 * g + lane;
        nbq_q8_run(__fmul_rn(__fmul_rn(s2, x[o + i]), wnext[i]), g, lane, xq + o, xs + o / 32);
    }
}

/* the final norm of the last token row for the head: int8 runs of RMSnorm(x[row]) * w (one block) */
extern "C" __global__ void __launch_bounds__(1024) lfm_rms_q8_row(const float* x, const float* w, int n, float eps,
        signed char* xq, float* xs) {
    __shared__ float red[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float ss = 0.0f;
    for (int i = tid; i < n; i += 1024) ss = __fmaf_rn(x[i], x[i], ss);
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) { ss = warp_sum(red[lane]); if (lane == 0) red[0] = ss; }
    __syncthreads();
    const float s = rsqrtf(red[0] / (float)n + eps);
    for (int g = warp; g < n / 32; g += 32) {
        int i = 32 * g + lane;
        nbq_q8_run(__fmul_rn(__fmul_rn(s, x[i]), w[i]), g, lane, xq, xs);
    }
}

/* the gated short convolution of nt consecutive tokens. bcx [nt][ldb] holds in_proj's output (B | C | x, E each);
   state [6][E] the last 6 values of y = B * x before the first token (oldest first), updated here. Output
   out[t][d] = C[t][d] * sum_k w[d][k] y[t - 6 + k]. One thread per channel; the tokens go in order. */
extern "C" __global__ void lfm_conv_rows(const float* bcx, int ldb, int nt, const float* w, float* state, int E,
        float* out) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= E) return;
    float win[7], wk[7];
#pragma unroll
    for (int k = 0; k < 7; k++) wk[k] = w[(size_t)d * 7 + k];
#pragma unroll
    for (int k = 0; k < 6; k++) win[k] = state[(size_t)k * E + d];
    for (int t = 0; t < nt; t++) {
        const float* r = bcx + (size_t)t * ldb;
        win[6] = __fmul_rn(r[d], r[2 * E + d]);
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 7; k++) acc = __fmaf_rn(wk[k], win[k], acc);
        out[(size_t)t * E + d] = __fmul_rn(r[E + d], acc);
#pragma unroll
        for (int k = 0; k < 6; k++) win[k] = win[k + 1];
    }
#pragma unroll
    for (int k = 0; k < 6; k++) state[(size_t)k * E + d] = win[k];
}

/* per-head RMSNorm of Q and K, RoPE on halves (dims i and i + 64 with frequency freq[i]; a frequency of 0 leaves
   the pair as it is), and the K / V store at position pos[t]. qkv [nt][ld] = q (nh x 128) | k (nkv x 128) | v; q is
   rotated in place. Grid (nh + nkv, nt), 128 threads (thread = dimension). */
extern "C" __global__ void __launch_bounds__(128) lfm_qk_rope_store_rows(float* qkv, int ld, const int* pos, int nh,
        int nkv, const float* qn, const float* kn, float eps, const float* freq, __half* kc, __half* vc, int ctx) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, lane = d & 31, warp = d >> 5;
    float* row = qkv + (size_t)t * ld;
    float* x = h < nh ? row + h * 128 : row + nh * 128 + (h - nh) * 128;
    __shared__ float red[4], xs[128];
    float v = x[d];
    float ss = warp_sum(v * v);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    const float sc = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps);
    v = __fmul_rn(__fmul_rn(sc, v), h < nh ? qn[d] : kn[d]);
    xs[d] = v;
    __syncthreads();
    const int p = pos[t], i = d & 63;
    const float f = freq[i];
    float y = v;
    if (f != 0.0f) {
        const float th = (float)p * f, c = cosf(th), s = sinf(th);
        const float a = xs[i], b = xs[i + 64];
        y = d < 64 ? __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s)) : __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
    }
    if (h < nh) {
        x[d] = y;
    } else {
        const int hk = h - nh;
        kc[nbq_kofs(hk, ctx, p, d >> 3) + (d & 7)] = __float2half(y);
        vc[((size_t)hk * ctx + p) * 128 + d] = __float2half(row[(nh + nkv) * 128 + hk * 128 + d]);
    }
}

/* merge the attention splits, multiply head h by sigmoid(gate[t][h]), and quantize to int8 runs: grid (nh, nt),
   128 threads */
extern "C" __global__ void lfm_attn_merge_gate_q8_rows(const float* part_o, const float* part_ms, int nsp,
        const float* gate, int ldg, signed char* xq, float* xs) {
    int h = blockIdx.x, d = threadIdx.x, t = blockIdx.y, nh = gridDim.x;
    part_o += (size_t)t * nh * nsp * 128;
    part_ms += (size_t)t * nh * nsp * 2;
    float mx = -1e30f;
    for (int s = 0; s < nsp; s++) mx = fmaxf(mx, part_ms[(h * nsp + s) * 2]);
    float l = 0.0f, o = 0.0f;
    for (int s = 0; s < nsp; s++) {
        float f = expf(part_ms[(h * nsp + s) * 2] - mx);
        l = __fmaf_rn(f, part_ms[(h * nsp + s) * 2 + 1], l);
        o = __fmaf_rn(f, part_o[((size_t)h * nsp + s) * 128 + d], o);
    }
    const float g = 1.0f / (1.0f + expf(-gate[(size_t)t * ldg + h]));
    nbq_q8_run(o / l * g, h * 4 + (d >> 5), d & 31, xq + (size_t)t * nh * 128, xs + (size_t)t * nh * 4);
}

/* x[t] (fp32 rows of E) -> int8 runs; grid (E / 256, nt), 256 threads */
extern "C" __global__ void lfm_q8_rows(const float* x, int E, signed char* xq, float* xs) {
    int g = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    if (g >= E / 32) return;
    nbq_q8_run(x[(size_t)t * E + 32 * g + lane], g, lane, xq + (size_t)t * E, xs + (size_t)t * E / 32);
}
