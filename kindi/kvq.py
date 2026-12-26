"""KVQ: the attention K/V cache in 3 or 4 bits a value (opt-in, fast mode only; KINDI_KVQ=3 | 4 | 0).

Design sources (papers only):
  KIVI (Liu et al., arXiv 2402.02750): keys quantized per channel (a channel's outliers stay in that channel), values per
    token, and the most recent tokens kept in full precision (a residual window). Taken here: K in groups of G = 128
    positions, each channel of a group asymmetric uniform (its own minimum and step, fp16), quantized once the group's
    last row is written; the fp16 window of the R >= G most recent positions.
  TurboQuant (Zandieh et al., arXiv 2504.19874): a random rotation makes every coordinate of a vector follow one known
    distribution, so a fixed scalar codebook (Lloyd-Max for that distribution) quantizes each coordinate near-optimally;
    a norm per vector restores the scale. Taken here for V: the rotation (random signs, then a Walsh-Hadamard transform:
    an orthogonal map of O(d log d) cost) and the per-coordinate Lloyd-Max codebook for the rotated unit-sphere marginal.
Why the split: on the keys of Qwen3 (0.6B, 8B) KIVI's per-channel groups gave a 2-4x smaller attention-score KL than the
rotation at the same bits a value, because a few key channels carry most of the magnitude and the rotation spreads them
over every coordinate; on V the two are equal and the rotation costs half the side data (one fp16 a row).
Not taken: TurboQuant's 1-bit residual inner-product correction; KIVI's per-token value groups.

A V row x (head size d, a power of two) is stored as
  codes  b bits a coordinate of y = H D x / sqrt(d) (D: fixed random signs, H: Walsh-Hadamard), each the index of the
         nearest codebook level of y_i * sqrt(d) / |y|;
  scale  one fp16 s = <y, c> / <c, c> (c: the levels of the codes), the least-squares scale, so y ~ s c.
A K row is stored as b-bit indices j_i, k_i ~ lo_i + j_i * st_i with (lo, st) of its group and channel (fp16, both per
channel per group of G positions): 4.25 or 3.25 bits a key value, 4.125 or 3.125 a value value.
The attention scores read the key codes directly (q in the original space); the value sum is formed from the value codes
in the rotated space and rotated back once per head (no per-key rotation). The fp16 ring keeps K unrotated, V rotated.

Byte layout of one row (d values, K and V alike): bits 3: d/4 bytes of the low two bits (value j: bits 2(j%4) of byte
j/4), then d/8 bytes of the high bit (value j: bit j%8 of byte j/8); bits 4: d/2 bytes, value j in the nibble 4(j%2) of
byte j/2.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only.
"""
import math
import os

import numpy as np


class _Torch:
    """PyTorch on first use: the CuPy installs (the CUDA 10.2 image, the Windows ZIP) have none, and the server imports
    this module for mode() and ignored() on every backend (1.3.0: `import torch` here stopped their server start)."""
    def __getattr__(self, name):
        import torch as t
        globals()["torch"] = t
        return getattr(t, name)


torch = _Torch()

G = 128                    # positions of a key group (KIVI's per-channel quantization): one (min, step) a channel
SEED = 0x4B5651            # the rotation's signs: fixed, so a saved state reads back the same
_LEVELS = {}


def mode():
    """KINDI_KVQ: 0 (default) off; 3 or 4 bits a value. Never in the exact mode (KINDI_FAST=0)."""
    v = os.environ.get("KINDI_KVQ", "0").strip()
    if v not in ("3", "4") or os.environ.get("KINDI_FAST", "1") == "0":
        return 0
    return int(v)


HIP_WHY = "the quantized cache is not validated on AMD in 1.3"       # (DenseRef.kvq_ok is False on HIP)


def auto():
    """the dense engine may choose the 4-bit cache by itself (DenseEngine: when the fp16 cache does not fit the context on
    the card): KINDI_KVQ unset or "auto", fast mode only. KINDI_KVQ=0 turns it off; KINDI_KVQ=4 / 3 sets the cache."""
    return (os.environ.get("KINDI_KVQ", "").strip().lower() in ("", "auto")
            and os.environ.get("KINDI_FAST", "1") != "0")


def ignored(engine, log=print, why=None):
    """KINDI_KVQ set for an engine or model without the quantized cache: one log line, and the cache stays fp16 (as
    other unsupported fast-mode settings are logged and ignored). Returns True when it logged."""
    b = mode()
    if not b:
        return False
    log("KINDI_KVQ=%d ignored: %s; the K/V cache stays as it is (the quantized cache runs on the dense engine only in 1.3)"
        % (b, why or "the %s engine has no quantized K/V cache" % engine))
    return True


def window():
    """KINDI_KVQ_WINDOW: the most recent positions kept in fp16 (default and least G = 128: a key group is quantized
    once complete, before its first row leaves the window)"""
    return max(G, int(os.environ.get("KINDI_KVQ_WINDOW", "128")))


def row_bytes(d, bits):
    return d * bits // 8


def levels(bits, d=128):
    """the Lloyd-Max levels (ascending, 2^bits of them) of one coordinate of a uniform random unit vector in d dimensions,
    scaled by sqrt(d) (density proportional to (1 - x^2/d)^((d-3)/2); near N(0, 1) for d >= 64)"""
    key = (bits, d)
    if key in _LEVELS:
        return _LEVELS[key]
    n = 1 << bits
    lim = math.sqrt(d)
    x = np.linspace(-lim, lim, 400001)[1:-1]
    w = np.exp((d - 3) / 2.0 * np.log1p(-(x * x) / d))
    w /= w.sum()
    c = np.array([-2.0 + 4.0 * (i + 0.5) / n for i in range(n)])          # start: uniform over [-2, 2]
    cw = np.cumsum(w)
    cxw = np.cumsum(w * x)
    for _ in range(500):
        b = (c[1:] + c[:-1]) / 2
        idx = np.searchsorted(x, b)
        lo = np.concatenate([[0], idx])
        hi = np.concatenate([idx, [len(x)]])
        sw = np.array([cw[h - 1] - (cw[l - 1] if l else 0.0) for l, h in zip(lo, hi)])
        sx = np.array([cxw[h - 1] - (cxw[l - 1] if l else 0.0) for l, h in zip(lo, hi)])
        nc = sx / np.maximum(sw, 1e-300)
        if np.max(np.abs(nc - c)) < 1e-10:
            c = nc
            break
        c = nc
    c = (c - c[::-1]) / 2                                                 # exactly symmetric
    _LEVELS[key] = c.astype(np.float32)
    return _LEVELS[key]


def signs(d):
    """the fixed random signs D of head size d"""
    r = np.random.RandomState(SEED + d)
    return (r.randint(0, 2, d) * 2 - 1).astype(np.float32)


def fwht(x):
    """the unnormalized Walsh-Hadamard transform over the last dimension (a power of two)"""
    d = x.shape[-1]
    sh = x.shape
    y = x.reshape(-1, d)
    h = 1
    while h < d:
        y = y.view(-1, d // (2 * h), 2, h)
        a, b = y[:, :, 0], y[:, :, 1]
        y = torch.stack((a + b, a - b), dim=2)
        h *= 2
    return y.reshape(sh)


def rotate(x):
    """y = H D x / sqrt(d) (orthogonal)"""
    d = x.shape[-1]
    s = torch.as_tensor(signs(d), device=x.device, dtype=x.dtype)
    return fwht(x * s) / math.sqrt(d)


def unrotate(y):
    """x = D H y / sqrt(d) (the inverse of rotate)"""
    d = y.shape[-1]
    s = torch.as_tensor(signs(d), device=y.device, dtype=y.dtype)
    return fwht(y) / math.sqrt(d) * s


def quantize_rot(y, bits):
    """rotated rows y (..., d) fp32 -> (indices uint8 (..., d), scale fp32 (...))"""
    d = y.shape[-1]
    lv = torch.as_tensor(levels(bits, d), device=y.device)
    nrm = y.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    u = y * (math.sqrt(d) / nrm)
    b = (lv[1:] + lv[:-1]) / 2
    idx = torch.bucketize(u.contiguous(), b)
    c = lv[idx]
    s = (y * c).sum(-1) / (c * c).sum(-1).clamp_min(1e-30)
    return idx.to(torch.uint8), s


def dequant_rot(idx, s, bits):
    lv = torch.as_tensor(levels(bits, idx.shape[-1]), device=idx.device)
    return lv[idx.long()] * s[..., None]


def pack(idx, bits):
    """indices (..., d) uint8 -> bytes (..., d * bits / 8) in the layout of the module docstring"""
    i = idx.to(torch.int32)
    d = i.shape[-1]
    if bits == 4:
        p = i.view(*i.shape[:-1], d // 2, 2)
        return (p[..., 0] | (p[..., 1] << 4)).to(torch.uint8)
    lo = (i & 3).view(*i.shape[:-1], d // 4, 4)
    a = lo[..., 0] | (lo[..., 1] << 2) | (lo[..., 2] << 4) | (lo[..., 3] << 6)
    hi = ((i >> 2) & 1).view(*i.shape[:-1], d // 8, 8)
    b = sum(hi[..., j] << j for j in range(8))
    return torch.cat((a, b), dim=-1).to(torch.uint8)


def unpack(p, bits, d):
    q = p.to(torch.int32)
    if bits == 4:
        return torch.stack((q & 15, q >> 4), dim=-1).reshape(*q.shape[:-1], d).to(torch.uint8)
    a, b = q[..., :d // 4], q[..., d // 4:]
    lo = torch.stack([(a >> (2 * j)) & 3 for j in range(4)], dim=-1).reshape(*q.shape[:-1], d)
    hi = torch.stack([(b >> j) & 1 for j in range(8)], dim=-1).reshape(*q.shape[:-1], d)
    return (lo | (hi << 2)).to(torch.uint8)


def kq_group(k, bits):
    """KIVI keys: rows k (..., T, d) as one group: per channel minimum and step (fp16-rounded), indices uint8 (..., T, d)"""
    k = k.float()
    lo, hi = k.amin(-2), k.amax(-2)
    lo = lo.half().float()
    st = ((hi - lo) / ((1 << bits) - 1)).half().float()
    j = torch.round((k - lo[..., None, :]) / st.clamp_min(1e-30)[..., None, :]).clamp(0, (1 << bits) - 1)
    return j.to(torch.uint8), lo, st


def kdeq(j, lo, st):
    return lo[..., None, :] + j.float() * st[..., None, :]


def fake(x, bits):
    """quantize and dequantize rows x (..., d) in the original space (the reference the kernels are compared with)"""
    y = rotate(x.float())
    idx, s = quantize_rot(y, bits)
    s = s.half().float()
    return unrotate(dequant_rot(idx, s, bits)).to(x.dtype)


# ---------------------------------------------------------------------------------------------------------------- kernels
# lut (device fp32): [0, 2^B) the levels, [16, 16 + 2^B - 1) the decision boundaries, [32, 32 + HD) the signs D
SRC = r"""
#include <cuda_fp16.h>
typedef unsigned char u8;
typedef unsigned short u16;
#define KVQ_G 128

template <int HD>
__device__ __forceinline__ float blk_sum(float v, float* red) {         // HD threads; red: 8 floats of shared memory
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[w] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < HD / 32; i++) s += red[i];
    return s;
}

// y (HD floats in shared memory, thread i owns y[i]) <- H y / sqrt(HD), in place
template <int HD>
__device__ __forceinline__ void fwht(float* y) {
    const int i = threadIdx.x;
#pragma unroll
    for (int h = 1; h < HD; h <<= 1) {
        const float a = y[i], b = y[i ^ h];
        __syncthreads();
        y[i] = (i & h) ? b - a : a + b;
        __syncthreads();
    }
    y[i] *= rsqrtf((float)HD);
    __syncthreads();
}

// the n new V rows of a pass (positions in[8] .. in[8] + n - 1, written unrotated in fp16 to the ring by k_rope_store):
// rotated in place in the ring, and their codes and scale written at their position. grid (nkv, n), HD threads
template <int HD, int B>
__device__ __forceinline__ void kvq_store(__half* vr, u8* vq, __half* vs, const int* in, int rr, int cap, const float* lut) {
    constexpr int NL = 1 << B, RB = HD * B / 8;
    __shared__ float y[HD], red[8];
    __shared__ u8 ix[HD];
    const int kh = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int pos = in[8] + t;
    __half* row = vr + ((size_t)kh * rr + pos % rr) * HD;
    y[i] = __half2float(row[i]) * lut[32 + i];
    __syncthreads();
    fwht<HD>(y);
    const float v = y[i];
    const float nrm = sqrtf(blk_sum<HD>(v * v, red));
    const float u = nrm > 0.f ? v * sqrtf((float)HD) / nrm : 0.f;
    int k = 0;
#pragma unroll
    for (int j = 0; j < NL - 1; j++) k += u > lut[16 + j];
    const float c = lut[k];
    const float yc = blk_sum<HD>(v * c, red), cc = blk_sum<HD>(c * c, red);
    row[i] = __float2half_rn(v);
    ix[i] = (u8)k;
    __syncthreads();
    u8* q = vq + ((size_t)kh * cap + pos) * RB;
    if (B == 4) {
        if (i < HD / 2) q[i] = ix[2 * i] | (ix[2 * i + 1] << 4);
    } else {
        if (i < HD / 4) q[i] = (ix[4 * i] & 3) | ((ix[4 * i + 1] & 3) << 2) | ((ix[4 * i + 2] & 3) << 4) | ((ix[4 * i + 3] & 3) << 6);
        if (i < HD / 8) {
            int b = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) b |= ((ix[8 * i + j] >> 2) & 1) << j;
            q[HD / 4 + i] = (u8)b;
        }
    }
    if (i == 0) vs[(size_t)kh * cap + pos] = __float2half_rn(cc > 0.f ? yc / cc : 0.f);
}

// the key groups (KG positions each) a pass of n rows at in[8] completes: each channel's minimum and step (fp16, kz:
// (kv head, group, 2, HD)) and the rows' indices, from the unrotated K rows in the ring. grid (nkv, n / KG + 1), HD threads
// (one a channel); a block past the last completed group returns.
template <int HD, int B, int KG>
__device__ __forceinline__ void kvq_kgrp(const __half* kr, u8* kq, __half* kz, const int* in, int n, int rr, int cap) {
    constexpr int NL = 1 << B, RB = HD * B / 8, TB = 16;
    __shared__ u8 ix[TB][HD];
    const int kh = blockIdx.x, i = threadIdx.x, p0 = in[8];
    const int g = (p0 + KG) / KG - 1 + blockIdx.y;          // the first group whose last row is at or past p0
    if ((g + 1) * KG > p0 + n || (g + 1) * KG > cap) return;
    const __half* rb = kr + (size_t)kh * rr * HD + i;
    float lo = 3e38f, hi = -3e38f;
    for (int t = g * KG; t < (g + 1) * KG; t++) {
        const float x = __half2float(rb[(size_t)(t % rr) * HD]);
        lo = fminf(lo, x); hi = fmaxf(hi, x);
    }
    const __half lh = __float2half_rn(lo), sh = __float2half_rn((hi - lo) / (NL - 1));
    __half* z = kz + ((size_t)kh * (cap / KG) + g) * 2 * HD;
    z[i] = lh; z[HD + i] = sh;
    const float l = __half2float(lh), st = __half2float(sh), is = st > 0.f ? 1.f / st : 0.f;
    for (int t0 = g * KG; t0 < (g + 1) * KG; t0 += TB) {
#pragma unroll 4
        for (int r = 0; r < TB; r++) {
            const float x = __half2float(rb[(size_t)((t0 + r) % rr) * HD]);
            ix[r][i] = (u8)min(NL - 1, max(0, __float2int_rn((x - l) * is)));
        }
        __syncthreads();
        for (int w = i; w < TB * RB; w += HD) {
            const int r = w / RB, b = w % RB;
            const u8* x = ix[r];
            u8 o;
            if (B == 4) o = x[2 * b] | (x[2 * b + 1] << 4);
            else if (b < HD / 4) o = (x[4 * b] & 3) | ((x[4 * b + 1] & 3) << 2) | ((x[4 * b + 2] & 3) << 4) | ((x[4 * b + 3] & 3) << 6);
            else {
                const int c = b - HD / 4;
                o = 0;
#pragma unroll
                for (int j = 0; j < 8; j++) o |= ((x[8 * c + j] >> 2) & 1) << j;
            }
            kq[((size_t)kh * cap + t0 + r) * RB + b] = o;
        }
        __syncthreads();
    }
}

// rows of fp32 (q before the attention, its output after it): rotate (inv 0: H D x / sqrt(HD)) or back (inv 1)
template <int HD>
__device__ __forceinline__ void kvq_rot(float* x, int inv, const float* lut) {
    __shared__ float y[HD];
    const int i = threadIdx.x;
    float* r = x + (size_t)blockIdx.x * HD;
    y[i] = inv ? r[i] : r[i] * lut[32 + i];
    __syncthreads();
    fwht<HD>(y);
    r[i] = inv ? y[i] * lut[32 + i] : y[i];
}

// 8 values of a code row (lane gl of HD / 8): their levels (unscaled)
template <int HD, int B>
__device__ __forceinline__ void ld_codes(const u8* row, int gl, const float* lv, float* f) {
    if (B == 4) {
        const unsigned a = *(const unsigned*)(row + 4 * gl);
#pragma unroll
        for (int e = 0; e < 8; e++) f[e] = lv[(a >> (4 * e)) & 15];
    } else {
        const unsigned a = *(const u16*)(row + 2 * gl), b = row[HD / 4 + gl];
#pragma unroll
        for (int e = 0; e < 8; e++) f[e] = lv[((a >> (2 * e)) & 3) | (((b >> e) & 1) << 2)];
    }
}

__device__ __forceinline__ void ld_h8(const __half* p, float* f) {
    const uint4 r = *(const uint4*)p;
    const __half2* h = (const __half2*)&r;
#pragma unroll
    for (int i = 0; i < 4; i++) { const float2 a = __half22float2(h[i]); f[2 * i] = a.x; f[2 * i + 1] = a.y; }
}

// 8 key values of a code row (lane gl of HD / 8): lo + j * st with its group's channel minimum / step (zp: kz of the group)
template <int HD, int B>
__device__ __forceinline__ void ld_kcodes(const u8* row, int gl, const __half* zp, float* f) {
    float lo[8], st[8];
    ld_h8(zp + gl * 8, lo); ld_h8(zp + HD + gl * 8, st);
    if (B == 4) {
        const unsigned a = *(const unsigned*)(row + 4 * gl);
#pragma unroll
        for (int e = 0; e < 8; e++) f[e] = lo[e] + (float)((a >> (4 * e)) & 15) * st[e];
    } else {
        const unsigned a = *(const u16*)(row + 2 * gl), b = row[HD / 4 + gl];
#pragma unroll
        for (int e = 0; e < 8; e++) f[e] = lo[e] + (float)(((a >> (2 * e)) & 3) | (((b >> e) & 1) << 2)) * st[e];
    }
}

// the split decode attention of dense_dec's attn_part (workers, chunks fixed by absolute position, the same partials for
// k_attn_merge) over the quantized cache: a key within win positions of the query (t > pos - win) is read from the fp16
// ring (K unrotated, V rotated), an older one from its codes (K: its group's channel minimum / step; V: its scale).
// q: unrotated queries; the output partials are rotated (V's space). 4 warps, G = HD / 8 lanes a key.
template <int HD, int REP, int B>
__device__ __forceinline__ void kvq_attn(const float* q, const __half* kr, const __half* vr, const u8* kq, const u8* vq,
                                         const __half* kz, const __half* vs, float* part, const int* in, int nh, int rr,
                                         int cap, float scale, int win, int ch, int nch, int nw, const float* lut) {
    constexpr int G = HD / 8, E = 8, KPW = 32 / G, RB = HD * B / 8, NL = 1 << B;
    __shared__ float sm[4][REP], sl[4][REP];
    __shared__ float sacc[4][REP][HD];
    __shared__ float lv[16];
    const int kh = blockIdx.x, t = blockIdx.y, c = blockIdx.z;
    const int pos = in[8] + t;
    if (threadIdx.x < NL) lv[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();
    if (nw == 0 && c * ch > pos) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, sub = lane / G, gl = lane % G;
    const int fp0 = pos - win + 1;                                 // keys at or past fp0: the fp16 ring
    float qr[REP][E], acc[REP][E], m[REP], l[REP];
#pragma unroll
    for (int r = 0; r < REP; r++) {
        const float* qq = q + ((size_t)t * nh + kh * REP + r) * HD + gl * E;
#pragma unroll
        for (int e = 0; e < E; e++) { qr[r][e] = qq[e] * scale; acc[r][e] = 0.f; }
        m[r] = -1e30f; l[r] = 0.f;
    }
    const __half* krb = kr + (size_t)kh * rr * HD + gl * E;
    const __half* vrb = vr + (size_t)kh * rr * HD + gl * E;
    const u8* kqb = kq + (size_t)kh * cap * RB;
    const u8* vqb = vq + (size_t)kh * cap * RB;
    const __half* kzb = kz + (size_t)kh * (cap / KVQ_G) * 2 * HD;
    const __half* vsb = vs + (size_t)kh * cap;
    for (int cc = c; cc * ch <= pos; cc += nw) {
    const int lo = cc * ch, hi = min((cc + 1) * ch, pos + 1);
#pragma unroll 2
    for (int base = lo + warp * KPW; base < hi; base += 4 * KPW) {
        const int tt = base + sub;
        const bool ok = tt < hi;
        float kf[E], vf[E], fv = 1.f;
        if (ok && tt >= fp0) {
            const size_t rw = (size_t)(tt % rr) * HD;
            ld_h8(krb + rw, kf); ld_h8(vrb + rw, vf);
        } else if (ok) {
            ld_kcodes<HD, B>(kqb + (size_t)tt * RB, gl, kzb + (size_t)(tt / KVQ_G) * 2 * HD, kf);
            ld_codes<HD, B>(vqb + (size_t)tt * RB, gl, lv, vf);
            fv = __half2float(vsb[tt]);
        } else {
#pragma unroll
            for (int e = 0; e < E; e++) kf[e] = vf[e] = 0.f;
        }
#pragma unroll
        for (int r = 0; r < REP; r++) {
            float s = 0.f;
#pragma unroll
            for (int e = 0; e < E; e++) s += qr[r][e] * kf[e];
#pragma unroll
            for (int o = G / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (!ok) continue;
            const float mn = fmaxf(m[r], s);
            const float a = __expf(m[r] - mn), p = __expf(s - mn);
            l[r] = l[r] * a + p;
            const float pv = p * fv;
#pragma unroll
            for (int e = 0; e < E; e++) acc[r][e] = acc[r][e] * a + pv * vf[e];
            m[r] = mn;
        }
    }
    if (nw == 0) break;
    }
#pragma unroll
    for (int o = G; o < 32; o <<= 1) {
#pragma unroll
        for (int r = 0; r < REP; r++) {
            const float mo = __shfl_xor_sync(0xffffffffu, m[r], o), lo2 = __shfl_xor_sync(0xffffffffu, l[r], o);
            const float M = fmaxf(m[r], mo), a = __expf(m[r] - M), b = __expf(mo - M);
            l[r] = l[r] * a + lo2 * b;
#pragma unroll
            for (int e = 0; e < E; e++) acc[r][e] = acc[r][e] * a + __shfl_xor_sync(0xffffffffu, acc[r][e], o) * b;
            m[r] = M;
        }
    }
    if (sub == 0) {
#pragma unroll
        for (int r = 0; r < REP; r++) {
#pragma unroll
            for (int e = 0; e < E; e++) sacc[warp][r][gl * E + e] = acc[r][e];
            if (gl == 0) { sm[warp][r] = m[r]; sl[warp][r] = l[r]; }
        }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < REP * HD; idx += blockDim.x) {
        const int r = idx / HD, i = idx % HD;
        float M = -1e30f;
        for (int w = 0; w < 4; w++) M = fmaxf(M, sm[w][r]);
        float L = 0.f, o = 0.f;
        for (int w = 0; w < 4; w++) { const float f = __expf(sm[w][r] - M); L += sl[w][r] * f; o += sacc[w][r][i] * f; }
        float* pp = part + (((size_t)t * nh + kh * REP + r) * nch + c) * (HD + 2);
        if (i == 0) { pp[0] = M; pp[1] = L; }
        pp[2 + i] = o;
    }
}

// the fp16 K (unrotated) and V (rotated) rows [0, in[8] + n) of a layer for a prompt chunk's attention: rows before lo = in[8] - win
// from the codes, the rest from the ring. grid (cap / (2048 / HD), nkv, 2), 256 threads, HD / 8 threads a row
template <int HD, int B>
__device__ __forceinline__ void kvq_deq(const u8* kq, const u8* vq, const __half* kz, const __half* vs, const __half* kr,
                                        const __half* vr, __half* ko, __half* vo, const int* in, int n, int rr, int cap,
                                        int win, const float* lut) {
    constexpr int G = HD / 8, RPB = 256 / G, RB = HD * B / 8, NL = 1 << B;
    __shared__ float lv[16];
    if (threadIdx.x < NL) lv[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();
    const int kh = blockIdx.y, z = blockIdx.z, g = threadIdx.x % G;
    const int t = blockIdx.x * RPB + threadIdx.x / G;
    const int S = in[8] + n, lo = in[8] - win;
    if (t >= S) return;
    __half* o = (z ? vo : ko) + ((size_t)kh * cap + t) * HD + g * 8;
    if (t >= lo) {
        *(uint4*)o = *(const uint4*)((z ? vr : kr) + ((size_t)kh * rr + t % rr) * HD + g * 8);
        return;
    }
    float f[8], s = 1.f;
    if (z) {
        ld_codes<HD, B>(vq + ((size_t)kh * cap + t) * RB, g, lv, f);
        s = __half2float(vs[(size_t)kh * cap + t]);
    } else {
        ld_kcodes<HD, B>(kq + ((size_t)kh * cap + t) * RB, g, kz + ((size_t)kh * (cap / KVQ_G) + t / KVQ_G) * 2 * HD, f);
    }
    __half2 h[4];
#pragma unroll
    for (int i = 0; i < 4; i++) h[i] = __floats2half2_rn(f[2 * i] * s, f[2 * i + 1] * s);
    *(uint4*)o = *(const uint4*)h;
}

// ring rows [lo, hi) from their codes (a rewind: the ring's rows of the new window may hold later positions)
template <int HD, int B>
__device__ __forceinline__ void kvq_fill(const u8* kq, const u8* vq, const __half* kz, const __half* vs, __half* kr,
                                         __half* vr, int lo, int hi, int rr, int cap, const float* lut) {
    constexpr int G = HD / 8, RPB = 256 / G, RB = HD * B / 8, NL = 1 << B;
    __shared__ float lv[16];
    if (threadIdx.x < NL) lv[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();
    const int kh = blockIdx.y, z = blockIdx.z, g = threadIdx.x % G;
    const int t = lo + blockIdx.x * RPB + threadIdx.x / G;
    if (t >= hi) return;
    float f[8], s = 1.f;
    if (z) {
        ld_codes<HD, B>(vq + ((size_t)kh * cap + t) * RB, g, lv, f);
        s = __half2float(vs[(size_t)kh * cap + t]);
    } else {
        ld_kcodes<HD, B>(kq + ((size_t)kh * cap + t) * RB, g, kz + ((size_t)kh * (cap / KVQ_G) + t / KVQ_G) * 2 * HD, f);
    }
    __half2 h[4];
#pragma unroll
    for (int i = 0; i < 4; i++) h[i] = __floats2half2_rn(f[2 * i] * s, f[2 * i + 1] * s);
    *(uint4*)((z ? vr : kr) + ((size_t)kh * rr + t % rr) * HD + g * 8) = *(const uint4*)h;
}

#define KVQ_HB(HD, B) \
extern "C" __global__ void __launch_bounds__(HD) k_kvq_store_##HD##_##B(__half* vr, u8* vq, __half* vs, const int* in, \
    int rr, int cap, const float* lut) { kvq_store<HD, B>(vr, vq, vs, in, rr, cap, lut); } \
extern "C" __global__ void __launch_bounds__(HD) k_kvq_kgrp_##HD##_##B(const __half* kr, u8* kq, __half* kz, const int* in, \
    int n, int rr, int cap) { kvq_kgrp<HD, B, KVQ_G>(kr, kq, kz, in, n, rr, cap); } \
extern "C" __global__ void __launch_bounds__(256) k_kvq_deq_##HD##_##B(const u8* kq, const u8* vq, const __half* kz, \
    const __half* vs, const __half* kr, const __half* vr, __half* ko, __half* vo, const int* in, int n, int rr, int cap, \
    int win, const float* lut) { kvq_deq<HD, B>(kq, vq, kz, vs, kr, vr, ko, vo, in, n, rr, cap, win, lut); } \
extern "C" __global__ void __launch_bounds__(256) k_kvq_fill_##HD##_##B(const u8* kq, const u8* vq, const __half* kz, \
    const __half* vs, __half* kr, __half* vr, int lo, int hi, int rr, int cap, const float* lut) { \
    kvq_fill<HD, B>(kq, vq, kz, vs, kr, vr, lo, hi, rr, cap, lut); }
#define KVQ_ATTN(HD, REP, B) extern "C" __global__ void __launch_bounds__(128) k_kvq_attn_##HD##_##REP##_##B( \
    const float* q, const __half* kr, const __half* vr, const u8* kq, const u8* vq, const __half* kz, const __half* vs, \
    float* part, const int* in, int nh, int rr, int cap, float scale, int win, int ch, int nch, int nw, const float* lut) { \
    kvq_attn<HD, REP, B>(q, kr, vr, kq, vq, kz, vs, part, in, nh, rr, cap, scale, win, ch, nch, nw, lut); }
#define KVQ_ROT(HD) extern "C" __global__ void __launch_bounds__(HD) k_kvq_rot_##HD(float* x, int inv, const float* lut) { \
    kvq_rot<HD>(x, inv, lut); }
KVQ_HB(64, 3) KVQ_HB(64, 4) KVQ_HB(128, 3) KVQ_HB(128, 4) KVQ_HB(256, 3) KVQ_HB(256, 4)
KVQ_ROT(64) KVQ_ROT(128) KVQ_ROT(256)
KVQ_ATTN(64, 1, 3) KVQ_ATTN(64, 2, 3) KVQ_ATTN(64, 4, 3) KVQ_ATTN(64, 8, 3)
KVQ_ATTN(64, 1, 4) KVQ_ATTN(64, 2, 4) KVQ_ATTN(64, 4, 4) KVQ_ATTN(64, 8, 4)
KVQ_ATTN(128, 1, 3) KVQ_ATTN(128, 2, 3) KVQ_ATTN(128, 4, 3) KVQ_ATTN(128, 8, 3)
KVQ_ATTN(128, 1, 4) KVQ_ATTN(128, 2, 4) KVQ_ATTN(128, 4, 4) KVQ_ATTN(128, 8, 4)
KVQ_ATTN(256, 1, 3) KVQ_ATTN(256, 2, 3) KVQ_ATTN(256, 4, 3) KVQ_ATTN(256, 8, 3)
KVQ_ATTN(256, 1, 4) KVQ_ATTN(256, 2, 4) KVQ_ATTN(256, 4, 4) KVQ_ATTN(256, 8, 4)
"""

_mod = {}
_lut = {}


def _run(name, grid, block, args, smem=0):
    import cupy as cp
    dev = torch.cuda.current_device()
    m = _mod.get(dev)
    if m is None:
        m = _mod[dev] = cp.RawModule(code=SRC, options=("-std=c++14", "--use_fast_math"))
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        m.get_function(name)(grid if isinstance(grid, tuple) else (grid,), (block,), args, shared_mem=smem)


def lut(bits, d, dev):
    """the kernels' table: levels at 0, boundaries at 16, signs at 32"""
    key = (bits, d, str(dev))
    t = _lut.get(key)
    if t is None:
        lv = levels(bits, d)
        a = np.zeros(32 + d, np.float32)
        a[:len(lv)] = lv
        a[16:16 + len(lv) - 1] = (lv[1:] + lv[:-1]) / 2
        a[32:] = signs(d)
        t = _lut[key] = torch.from_numpy(a).to(dev)
    return t


def supported(hd, rep):
    return hd in (64, 128, 256) and rep in (1, 2, 4, 8)


class Cache(object):
    """the quantized K/V of one sequence for L layers: codes at every position (capacity cap, a multiple of G), V scales a
    position, K channel minimum / step a group of G positions, and a ring of rr fp16 rows (K unrotated, V rotated) holding
    the most recent positions: the window win (>= G) of a query plus a pass of up to npass tokens"""

    def __init__(self, L, nkv, hd, cap, bits, win, dev, npass=512):
        assert win >= G, "the fp16 window must hold a key group (%d positions)" % G
        self.L, self.nkv, self.hd, self.bits, self.win = L, nkv, hd, int(bits), int(win)
        self.cap = (int(cap) + G - 1) // G * G
        self.ng = self.cap // G
        self.rr = self.win + npass
        self.rb = row_bytes(hd, bits)
        self.dev = dev
        u8, f16 = torch.uint8, torch.float16
        self.kq = [torch.zeros(nkv, self.cap, self.rb, dtype=u8, device=dev) for _ in range(L)]
        self.vq = [torch.zeros(nkv, self.cap, self.rb, dtype=u8, device=dev) for _ in range(L)]
        self.kz = [torch.zeros(nkv, self.ng, 2, hd, dtype=f16, device=dev) for _ in range(L)]     # K (minimum, step)
        self.vs = [torch.zeros(nkv, self.cap, dtype=f16, device=dev) for _ in range(L)]
        self.kr = [torch.zeros(nkv, self.rr, hd, dtype=f16, device=dev) for _ in range(L)]
        self.vr = [torch.zeros(nkv, self.rr, hd, dtype=f16, device=dev) for _ in range(L)]
        self._scr = None
        self.lut = lut(self.bits, hd, dev) if str(dev).startswith("cuda") else None
        self.top = 0                 # positions [0, top) were written (the ring holds the last rr of them)

    def scratch(self):
        """one layer's fp16 K (unrotated) and V (rotated) at full capacity (the prompt chunks' attention input), shared by
        the layers"""
        if self._scr is None:
            self._scr = (torch.zeros(self.nkv, self.cap, self.hd, dtype=torch.float16, device=self.dev),
                         torch.zeros(self.nkv, self.cap, self.hd, dtype=torch.float16, device=self.dev))
        return self._scr

    def nbytes(self):
        per = sum(t.numel() * t.element_size() for t in (self.kq[0], self.vq[0], self.kz[0], self.vs[0], self.kr[0], self.vr[0]))
        return per * self.L

    @staticmethod
    def estimate(L, nkv, hd, cap, bits, win, npass=512):
        """bytes of the cache, plus the scratch of one layer"""
        cap = (cap + G - 1) // G * G
        per = nkv * (2 * cap * row_bytes(hd, bits) + cap * 2 + cap // G * 4 * hd + 2 * (win + npass) * hd * 2)
        return L * per + 2 * nkv * cap * hd * 2

    # ---------------------------------------------------------------- the card kernels (dense_dec)
    def store_dev(self, l, inp, n):
        """after k_rope_store wrote a pass's n rows at in[8] to the ring: V rotated and coded, the completed K groups coded"""
        hd, b = self.hd, self.bits
        _run("k_kvq_store_%d_%d" % (hd, b), (self.nkv, n), hd,
             (_p(self.vr[l]), _p(self.vq[l]), _p(self.vs[l]), inp, np.int32(self.rr), np.int32(self.cap), _p(self.lut)))
        _run("k_kvq_kgrp_%d_%d" % (hd, b), (self.nkv, n // G + 1), hd,
             (_p(self.kr[l]), _p(self.kq[l]), _p(self.kz[l]), inp, np.int32(n), np.int32(self.rr), np.int32(self.cap)))

    def rows_dev(self, l, p0, k, v):
        """the torch prompt path on a card (DenseRef): rows k, v (nkv, T, hd) of positions p0 .. p0 + T - 1 stored by the card
        kernels, then the layer's rows [0, p0 + T) expanded to the fp16 scratch (K unrotated, V rotated, as the card decoder's
        prompt chunks see them). Returns (K, V) views; the attention output must be rotated back (unrotate)."""
        T = k.shape[1]
        pos = torch.arange(p0, p0 + T, device=self.dev) % self.rr
        self.kr[l][:, pos], self.vr[l][:, pos] = k.half(), v.half()
        if getattr(self, "_inp", None) is None:
            self._inp = torch.zeros(64, dtype=torch.int32, device=self.dev)
        self._inp[8] = p0
        self.store_dev(l, _p(self._inp), T)
        ko, vo = self.scratch()
        rpb = 256 // (self.hd // 8)
        S = p0 + T
        _run("k_kvq_deq_%d_%d" % (self.hd, self.bits), ((S + rpb - 1) // rpb, self.nkv, 2), 256,
             (_p(self.kq[l]), _p(self.vq[l]), _p(self.kz[l]), _p(self.vs[l]), _p(self.kr[l]), _p(self.vr[l]), _p(ko), _p(vo),
              _p(self._inp), np.int32(T), np.int32(self.rr), np.int32(self.cap), np.int32(self.win), _p(self.lut)))
        return ko[:, :S], vo[:, :S]

    # ---------------------------------------------------------------- PyTorch forms (the CPU reference, rewinds)
    def store_torch(self, l, p0, k, v):
        """rows k, v (nkv, T, hd) of positions p0 .. p0 + T - 1 (unrotated): the ring, V codes, the completed K groups"""
        T = k.shape[1]
        pos = torch.arange(p0, p0 + T, device=self.dev)
        y = rotate(v.float())
        idx, sc = quantize_rot(y, self.bits)
        self.vq[l][:, p0:p0 + T] = pack(idx, self.bits)
        self.vs[l][:, p0:p0 + T] = sc.half()
        self.vr[l][:, pos % self.rr] = y.half()
        self.kr[l][:, pos % self.rr] = k.half()
        for g in range(p0 // G, (p0 + T) // G):
            rows = self.kr[l][:, torch.arange(g * G, (g + 1) * G, device=self.dev) % self.rr]
            j, lo, st = kq_group(rows, self.bits)
            self.kq[l][:, g * G:(g + 1) * G] = pack(j, self.bits)
            self.kz[l][:, g, 0], self.kz[l][:, g, 1] = lo.half(), st.half()

    def _kdeq(self, l, a, b):
        """K rows [a, b) from their codes (fp32, unrotated)"""
        j = unpack(self.kq[l][:, a:b], self.bits, self.hd).float()
        g = torch.arange(a, b, device=self.dev) // G
        z = self.kz[l][:, g].float()                    # (nkv, b - a, 2, hd)
        return z[:, :, 0] + j * z[:, :, 1]

    def rows_torch(self, l, S, lo):
        """the unrotated K, V rows [0, S) of layer l as the prompt sees them (before lo from the codes, then the ring), fp32"""
        lo_ = max(0, min(lo, S))
        ridx = torch.arange(lo_, S, device=self.dev) % self.rr
        K = torch.cat((self._kdeq(l, 0, lo_), self.kr[l][:, ridx].float()), dim=1)
        a = dequant_rot(unpack(self.vq[l][:, :lo_], self.bits, self.hd), self.vs[l][:, :lo_].float(), self.bits)
        V = unrotate(torch.cat((a, self.vr[l][:, ridx].float()), dim=1))
        return K, V

    def refill(self, lo, hi):
        """ring rows [lo, hi) from the codes (after a rewind to hi)"""
        lo = max(0, lo)
        if hi <= lo:
            return
        for l in range(self.L):
            if self.lut is not None:
                rpb = 256 // (self.hd // 8)
                _run("k_kvq_fill_%d_%d" % (self.hd, self.bits), ((hi - lo + rpb - 1) // rpb, self.nkv, 2), 256,
                     (_p(self.kq[l]), _p(self.vq[l]), _p(self.kz[l]), _p(self.vs[l]), _p(self.kr[l]), _p(self.vr[l]),
                      np.int32(lo), np.int32(hi), np.int32(self.rr), np.int32(self.cap), _p(self.lut)))
            else:
                idx = torch.arange(lo, hi, device=self.dev) % self.rr
                self.kr[l][:, idx] = self._kdeq(l, lo, hi).half()
                self.vr[l][:, idx] = dequant_rot(unpack(self.vq[l][:, lo:hi], self.bits, self.hd),
                                                 self.vs[l][:, lo:hi].float(), self.bits).half()


def _p(t):
    return np.uint64(t.data_ptr())
