/* dsv4_layer.cu - DeepSeek-V4 K160 small per-layer math on the GPU (HIP).
 *
 * Repeats deepseek4_ref's arithmetic operation for operation:
 *   hc_pre/hc_post/hc_head  (mHC: mixes = hc_fn @ flat * rsqrt(mean+eps), sigmoid,
 *                            softmax+sinkhorn comb, pre-weighted collapse)
 *   rmsq8                   (weight * x * rsqrt(mean(x^2)+eps), per-32 q8)
 *   head_rms                (per-head RMS on q)
 *   rope                    (complex rotation on the last RD dims, fwd/inverse)
 *   attn                    (window + sink, scale = hd^-0.5)
 *   cache_write, add
 *
 * Loaded as its own RawModule by hip_moe/dsv4_gpu_device.py.
 */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float bsum(float v, float* sh, int n) {
    const int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int s = n >> 1; s > 0; s >>= 1) {
        if (t < s) sh[t] += sh[t + s];
        __syncthreads();
    }
    return sh[0];
}

/* hc_pre: h [hc,H] -> x [H], post [hc], comb [hc*hc] */
extern "C" __global__ void k160_hc_pre(const float* h, const __half* fn, const float* scale,
                                       const float* base, float* xo, float* posto, float* combo,
                                       int H, int hc, int sink, float rms_eps, float hc_eps) {
    __shared__ float red[256];
    __shared__ float sm[32], sp[8], spo[8], sc[64];
    const int t = threadIdx.x, Hc = hc * H, mix = 2 * hc + hc * hc;
    float ss = 0.f;
    for (int i = t; i < Hc; i += 256) { const float v = h[i]; ss += v * v; }
    ss = bsum(ss, red, 256);
    const float rs = rsqrtf(ss / (float)Hc + rms_eps);
    for (int m = 0; m < mix; m++) {
        const __half* f = fn + (long long)m * Hc;
        float a = 0.f;
        for (int i = t; i < Hc; i += 256) a = fmaf(__half2float(f[i]), h[i], a);
        a = bsum(a, red, 256);
        if (t == 0) sm[m] = a * rs;
        __syncthreads();
    }
    if (t < hc) sp[t] = 1.f / (1.f + __expf(-(sm[t] * scale[0] + base[t]))) + hc_eps;
    if (t < hc) spo[t] = 2.f / (1.f + __expf(-(sm[hc + t] * scale[1] + base[hc + t])));
    if (t == 0) {
        float c[64];
        for (int j = 0; j < hc; j++)
            for (int k = 0; k < hc; k++)
                c[j * hc + k] = sm[2 * hc + j * hc + k] * scale[2] + base[2 * hc + j * hc + k];
        for (int j = 0; j < hc; j++) {
            float mx = -1e30f;
            for (int k = 0; k < hc; k++) mx = fmaxf(mx, c[j * hc + k]);
            float s = 0.f;
            for (int k = 0; k < hc; k++) { c[j * hc + k] = __expf(c[j * hc + k] - mx); s += c[j * hc + k]; }
            for (int k = 0; k < hc; k++) c[j * hc + k] = c[j * hc + k] / s + hc_eps;
        }
        for (int k = 0; k < hc; k++) { float s = 0.f; for (int j = 0; j < hc; j++) s += c[j * hc + k];
            for (int j = 0; j < hc; j++) c[j * hc + k] /= s + hc_eps; }
        for (int it = 1; it < sink; it++) {
            for (int j = 0; j < hc; j++) { float s = 0.f; for (int k = 0; k < hc; k++) s += c[j * hc + k];
                for (int k = 0; k < hc; k++) c[j * hc + k] /= s + hc_eps; }
            for (int k = 0; k < hc; k++) { float s = 0.f; for (int j = 0; j < hc; j++) s += c[j * hc + k];
                for (int j = 0; j < hc; j++) c[j * hc + k] /= s + hc_eps; }
        }
        for (int i = 0; i < hc * hc; i++) combo[i] = c[i];
        for (int j = 0; j < hc; j++) posto[j] = spo[j];
    }
    __syncthreads();
    for (int d = t; d < H; d += 256) {
        float s = 0.f;
        for (int j = 0; j < hc; j++) s = fmaf(sp[j], h[j * H + d], s);
        xo[d] = s;
    }
}

/* out[j,d] = post[j]*y[d] + sum_k comb[j,k]*h[k,d] */
extern "C" __global__ void k160_hc_post(const float* y, const float* h, const float* post,
                                        const float* comb, float* out, int H, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * H) return;
    const int j = i / H, d = i - j * H;
    float s = post[j] * y[d];
    for (int k = 0; k < hc; k++) s = fmaf(comb[k * hc + j], h[k * H + d], s);
    out[i] = s;
}

/* y = w * x * rsqrt(mean(x^2)+eps); optional per-32 q8 of y */
extern "C" __global__ void k160_rmsq8(const float* x, const float* w, float* y, signed char* q,
                                      float* s, int* a, int n, float eps, int do_q8) {
    __shared__ float red[256];
    const int t = threadIdx.x;
    float ss = 0.f;
    for (int i = t; i < n; i += 256) { const float v = x[i]; ss += v * v; }
    ss = bsum(ss, red, 256);
    const float r = rsqrtf(ss / (float)n + eps);
    for (int i = t; i < n; i += 256) y[i] = x[i] * r * (w ? w[i] : 1.f);
    if (!do_q8) return;
    __syncthreads();
    const int nb = n >> 5, lane = t & 31, wr = t >> 5;
    for (int b = wr; b < nb; b += 8) {
        const float vv = y[(long long)b * 32 + lane];
        float amax = fabsf(vv);
        for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o));
        const float dx = amax / 127.f;
        const int qq = (dx > 0.f) ? (int)rintf(vv / dx) : 0;
        q[(long long)b * 32 + lane] = (signed char)qq;
        int tt = qq;
        for (int o = 16; o; o >>= 1) tt += __shfl_xor(tt, o);
        if (lane == 0) { s[b] = dx; a[b] = tt; }
    }
}

/* per-head RMS on q [nh,hd] (no weight) */
extern "C" __global__ void k160_head_rms(float* q, int nh, int hd, float eps) {
    __shared__ float red[256];
    const int h = blockIdx.x, t = threadIdx.x;
    float* x = q + (long long)h * hd;
    float ss = 0.f;
    for (int i = t; i < hd; i += blockDim.x) { const float v = x[i]; ss += v * v; }
    ss = bsum(ss, red, blockDim.x);
    const float r = rsqrtf(ss / (float)hd + eps);
    for (int i = t; i < hd; i += blockDim.x) x[i] *= r;
}

/* rope on the last rd dims of nv vectors; cs [seq,rd] = (cos,sin) pairs */
extern "C" __global__ void k160_rope(float* x, int nv, int hd, int rd, const float* cs, int pos, int inv) {
    const int v = blockIdx.x, i = threadIdx.x;
    if (i >= (rd >> 1)) return;
    float* p = x + (long long)v * hd + (hd - rd);
    const float c = cs[(long long)pos * rd + 2 * i];
    const float s = cs[(long long)pos * rd + 2 * i + 1];
    const float a = p[2 * i], b = p[2 * i + 1];
    if (!inv) { p[2 * i] = a * c - b * s; p[2 * i + 1] = a * s + b * c; }
    else      { p[2 * i] = a * c + b * s; p[2 * i + 1] = -a * s + b * c; }
}

/* window + compressed + sink attention (online softmax); cache rows:
 * window (pos-r)%win, compressed win+i; scale = hd^-0.5; kvh=1: the cache is f16 */
extern "C" __global__ void k160_attn(const float* q, const void* cache, const float* sink,
                                     float* o, int nh, int hd, int win, int pos, float scale,
                                     int ncomp, int kvh) {
    __shared__ float red[128];
    const int h = blockIdx.x, t = threadIdx.x;
    const int n = min(pos + 1, win);
    const int ntot = n + ncomp;
    const float* qh = q + (long long)h * hd;
    const int per = hd / blockDim.x;
    float qv[8], acc[8];
    for (int k = 0; k < per; k++) { qv[k] = qh[t + k * blockDim.x]; acc[k] = 0.f; }
    float mx = -1e30f, den = 0.f;
    for (int r = 0; r < ntot; r++) {
        const long long row = (r < n) ? (long long)((pos - r) % win) : (long long)(win + (r - n));
        const long long ro = row * hd;
        float p = 0.f, kr[8];
        for (int k = 0; k < per; k++) {
            const int d = t + k * blockDim.x;
            kr[k] = kvh ? __half2float(((const __half*)cache)[ro + d]) : ((const float*)cache)[ro + d];
            p = fmaf(qv[k], kr[k], p);
        }
        red[t] = p;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
        const float pp = red[0] * scale;
        const float m2 = fmaxf(mx, pp);
        const float e1 = __expf(mx - m2), e2 = __expf(pp - m2);
        den = den * e1 + e2;
        for (int k = 0; k < per; k++) acc[k] = fmaf(e2, kr[k], acc[k] * e1);
        mx = m2;
    }
    const float m2 = fmaxf(mx, sink[h]);
    const float e1 = __expf(mx - m2), e2 = __expf(sink[h] - m2);
    den = den * e1 + e2;
    for (int k = 0; k < per; k++) {
        const int d = t + k * blockDim.x;
        o[(long long)h * hd + d] = acc[k] * e1 / den;
    }
}


/* cache[pos%win] = kv (kvh=1: the cache is f16) */
extern "C" __global__ void k160_cache_write(void* cache, const float* kv, int win, int pos, int hd,
                                            int kvh) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hd) return;
    const long long o = (long long)(pos % win) * hd + i;
    if (kvh) ((__half*)cache)[o] = __float2half(kv[i]);
    else ((float*)cache)[o] = kv[i];
}

/* dst[row] = src (kvh=1: dst is f16) */
extern "C" __global__ void k160_row_write(void* dst, const float* src, int row, int hd, int kvh) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hd) return;
    const long long o = (long long)row * hd + i;
    if (kvh) ((__half*)dst)[o] = __float2half(src[i]);
    else ((float*)dst)[o] = src[i];
}

/* src[t][8][4096] -> dst[8][T][4096]: the batched o-projection reads one contiguous
   4096-wide slab per wo_a group (k160_attn writes one 32768-wide row per token). */
extern "C" __global__ void k160_repack_o(const float* src, float* dst, int T) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long per = (long long)T * 4096;
    if (i >= per * 8) return;
    const long long gi = i / per;
    const long long rem = i - gi * per;
    const long long t = rem / 4096;
    dst[i] = src[t * 32768 + gi * 4096 + (rem & 4095)];
}

/* compressor slot update: score[slot] = cg + ape; kv[slot] = ck */
extern "C" __global__ void k160_comp_write(float* kv, float* score, const float* ck,
                                           const float* cg, const float* ape, int slot, int w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w) return;
    score[(long long)slot * w + i] = cg[i] + ape[i];
    kv[(long long)slot * w + i] = ck[i];
}

/* pooled[j] = softmax-weighted sum over rows; overlap selects the second half [d,2d) for rows >= n/2 */
extern "C" __global__ void k160_comp_pool(const float* kv, const float* score, float* out,
                                          int d, int w, int n, int ov) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    const int r = ov ? (n >> 1) : n;
    float s[128];
    for (int i = 0; i < n; i++) {
        const int col = (ov && i >= r) ? d + j : j;
        s[i] = score[(long long)i * w + col];
    }
    float mx = -1e30f;
    for (int i = 0; i < n; i++) mx = fmaxf(mx, s[i]);
    float den = 0.f;
    for (int i = 0; i < n; i++) { s[i] = __expf(s[i] - mx); den += s[i]; }
    float acc = 0.f;
    for (int i = 0; i < n; i++) {
        const int col = (ov && i >= r) ? d + j : j;
        acc = fmaf(kv[(long long)i * w + col], s[i] / den, acc);
    }
    out[j] = acc;
}

/* overlapping compressor: drop the older half after an emit */
extern "C" __global__ void k160_comp_shift(float* kv, float* score, int rw) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rw) return;
    kv[i] = kv[rw + i];
    score[i] = score[rw + i];
}

/* indexer score[j] = sum_h relu(dot(q[h], k[j])) * w[h] * ws; q [nh,d], k [nk,d] */
extern "C" __global__ void k160_idx_score(const float* q, const float* k, const float* w,
                                          float* score, int nh, int nk, int d, float ws) {
    __shared__ float red[128];
    const int j = blockIdx.x, t = threadIdx.x;
    if (j >= nk) return;
    const float* kj = k + (long long)j * d;
    float s = 0.f;
    for (int h = 0; h < nh; h++) {
        const float* qh = q + (long long)h * d;
        float p = 0.f;
        for (int i = t; i < d; i += blockDim.x) p = fmaf(qh[i], kj[i], p);
        red[t] = p;
        __syncthreads();
        for (int o = 64; o > 0; o >>= 1) { if (t < o) red[t] += red[t + o]; __syncthreads(); }
        s = fmaf(fmaxf(red[0], 0.f), w[h] * ws, s);
        __syncthreads();
    }
    if (t == 0) score[j] = s;
}

/* the same score, warp-parallel: one warp per head (heads round-robin), the dot
 * reduced by shuffles, and one block sync per key instead of eight per head.
 * The summation order differs from k160_idx_score, so the selected set is the gate. */
extern "C" __global__ void k160_idx_score_w(const float* q, const float* k, const float* w,
                                            float* score, int nh, int nk, int d, float ws) {
    const int j = blockIdx.x;
    if (j >= nk) return;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const float* kj = k + (long long)j * d;
    float s = 0.f;
    for (int h = wid; h < nh; h += nw) {
        const float* qh = q + (long long)h * d;
        float p = 0.f;
        for (int i = lane; i < d; i += 32) p = fmaf(qh[i], kj[i], p);
        for (int o = 16; o > 0; o >>= 1) p += __shfl_down(p, o);
        p = __shfl(p, 0);
        s = fmaf(fmaxf(p, 0.f), w[h] * ws, s);
    }
    __shared__ float sw[8];
    sw[wid] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.f;
        for (int i = 0; i < nw; i++) tot += sw[i];
        score[j] = tot;
    }
}

/* indexed attention: window rows (pos-r)%win, then compressed rows cidx[0..nsel); kvh=1: f16 */
extern "C" __global__ void k160_attn_idx(const float* q, const void* cache, const float* sink,
                                         float* o, int nh, int hd, int win, int pos, float scale,
                                         const int* cidx, int nsel, int kvh) {
    __shared__ float red[128];
    const int h = blockIdx.x, t = threadIdx.x;
    const int n = min(pos + 1, win);
    const int ntot = n + nsel;
    const float* qh = q + (long long)h * hd;
    const int per = hd / blockDim.x;
    float qv[8], acc[8];
    for (int k = 0; k < per; k++) { qv[k] = qh[t + k * blockDim.x]; acc[k] = 0.f; }
    float mx = -1e30f, den = 0.f;
    for (int r = 0; r < ntot; r++) {
        const long long row = (r < n) ? (long long)((pos - r) % win) : (long long)(win + cidx[r - n]);
        const long long ro = row * hd;
        float p = 0.f, kr[8];
        for (int k = 0; k < per; k++) {
            const int d = t + k * blockDim.x;
            kr[k] = kvh ? __half2float(((const __half*)cache)[ro + d]) : ((const float*)cache)[ro + d];
            p = fmaf(qv[k], kr[k], p);
        }
        red[t] = p;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
        const float pp = red[0] * scale;
        const float m2 = fmaxf(mx, pp);
        const float e1 = __expf(mx - m2), e2 = __expf(pp - m2);
        den = den * e1 + e2;
        for (int k = 0; k < per; k++) acc[k] = fmaf(e2, kr[k], acc[k] * e1);
        mx = m2;
    }
    const float m2 = fmaxf(mx, sink[h]);
    const float e1 = __expf(mx - m2), e2 = __expf(sink[h] - m2);
    den = den * e1 + e2;
    for (int k = 0; k < per; k++) {
        const int d = t + k * blockDim.x;
        o[(long long)h * hd + d] = acc[k] * e1 / den;
    }
}

/* top-k of score[0..n) into idx[0..k) (order irrelevant for softmax attention);
 * one block, repeated max-selection with masking. k is small (512). */
extern "C" __global__ void k160_topk(float* score, int n, int k, int* idx) {
    __shared__ float red[256];
    __shared__ int ridx[256];
    const int t = threadIdx.x;
    for (int s = 0; s < k; s++) {
        float best = -1e30f;
        int bi = -1;
        for (int i = t; i < n; i += blockDim.x) if (score[i] > best) { best = score[i]; bi = i; }
        red[t] = best; ridx[t] = bi;
        __syncthreads();
        for (int o = 128; o > 0; o >>= 1) {
            if (t < o && red[t + o] > red[t]) { red[t] = red[t + o]; ridx[t] = ridx[t + o]; }
            __syncthreads();
        }
        if (t == 0) { idx[s] = ridx[0]; score[ridx[0]] = -1e30f; }
        __syncthreads();
    }
    /* ascending index order, so the attention sums in the same order as the host path */
    __shared__ int sid[512];
    for (int i = t; i < k; i += blockDim.x) sid[i] = idx[i];
    __syncthreads();
    for (int size = 2; size <= k; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = t; i < k; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool asc = ((i & size) == 0);
                    if ((sid[i] > sid[j]) == asc) { const int tmp = sid[i]; sid[i] = sid[j]; sid[j] = tmp; }
                }
            }
            __syncthreads();
        }
    for (int i = t; i < k; i += blockDim.x) idx[i] = sid[i];
}

/* k-th largest by radix select over monotonic float keys: O(4n) reads instead of
 * the O(k*n) scan above. Fills idx with k indices in ascending order (ties at the
 * k boundary may pick different indices than k160_topk; the selected values match).
 * Requires n >= k. score is not modified. */
extern "C" __global__ void k160_topk_radix(const float* score, int n, int k, int* idx) {
    __shared__ int hist[256];
    __shared__ unsigned pre, premask, thresh;
    __shared__ int nless, ntake, cnt;
    __shared__ int sid[512];
    const int t = threadIdx.x;
    if (t == 0) { pre = 0; premask = 0; nless = 0; }
    __syncthreads();
    const int rank = k - 1;  /* 0-based rank among keys ascending (= scores descending) */
    for (int sh = 24; sh >= 0; sh -= 8) {
        if (t < 256) hist[t] = 0;
        __syncthreads();
        for (int i = t; i < n; i += blockDim.x) {
            const unsigned u = __float_as_uint(score[i]);
            const unsigned m = u ^ ((((int)u) >> 31) | 0x80000000u);  /* ascending in m */
            const unsigned key = ~m;                                 /* ascending in key = descending in score */
            if ((key & premask) == pre) atomicAdd(&hist[(key >> sh) & 0xFF], 1);
        }
        __syncthreads();
        if (t == 0) {
            int cum = nless, bin = 0;
            for (int b = 0; b < 256; b++) {
                if (cum <= rank && rank < cum + hist[b]) { bin = b; break; }
                cum += hist[b];
            }
            nless = cum;
            pre |= (unsigned)bin << sh;
            premask |= 0xFFu << sh;
            if (sh == 0) { thresh = pre; ntake = k - nless; }
        }
        __syncthreads();
    }
    if (t == 0) cnt = 0;
    __syncthreads();
    for (int i = t; i < n; i += blockDim.x) {
        const unsigned u = __float_as_uint(score[i]);
        const unsigned key = ~(u ^ ((((int)u) >> 31) | 0x80000000u));
        if (key < thresh) { const int s = atomicAdd(&cnt, 1); idx[s] = i; }
    }
    __syncthreads();
    for (int i = t; i < n; i += blockDim.x) {
        const unsigned u = __float_as_uint(score[i]);
        const unsigned key = ~(u ^ ((((int)u) >> 31) | 0x80000000u));
        if (key == thresh) { const int s = atomicAdd(&cnt, 1); if (s < k) idx[s] = i; }
    }
    __syncthreads();
    /* ascending index order, same as k160_topk */
    for (int i = t; i < k; i += blockDim.x) sid[i] = idx[i];
    __syncthreads();
    for (int size = 2; size <= k; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = t; i < k; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool asc = ((i & size) == 0);
                    if ((sid[i] > sid[j]) == asc) { const int tmp = sid[i]; sid[i] = sid[j]; sid[j] = tmp; }
                }
            }
            __syncthreads();
        }
    for (int i = t; i < k; i += blockDim.x) idx[i] = sid[i];
}

/* y += x */
extern "C" __global__ void k160_add(float* y, const float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

/* hc_head: x[d] = sum_j pre_j * h[j,d], pre = sigmoid(mixes*scale+base)+eps */
extern "C" __global__ void k160_hc_head(const float* h, const __half* fn, const float* scale,
                                        const float* base, float* xo, int H, int hc,
                                        float rms_eps, float hc_eps) {
    __shared__ float red[256], sm[8], sp[8];
    const int t = threadIdx.x, Hc = hc * H;
    float ss = 0.f;
    for (int i = t; i < Hc; i += 256) { const float v = h[i]; ss += v * v; }
    ss = bsum(ss, red, 256);
    const float rs = rsqrtf(ss / (float)Hc + rms_eps);
    for (int m = 0; m < hc; m++) {
        const __half* f = fn + (long long)m * Hc;
        float a = 0.f;
        for (int i = t; i < Hc; i += 256) a = fmaf(__half2float(f[i]), h[i], a);
        a = bsum(a, red, 256);
        if (t == 0) sm[m] = a * rs;
        __syncthreads();
    }
    if (t < hc) sp[t] = 1.f / (1.f + __expf(-(sm[t] * scale[0] + base[t]))) + hc_eps;
    __syncthreads();
    for (int d = t; d < H; d += 256) {
        float s = 0.f;
        for (int j = 0; j < hc; j++) s = fmaf(sp[j], h[j * H + d], s);
        xo[d] = s;
    }
}
