"""ggml quantization types used by the Inkling-2-Mini GGUF files (Q4_K_XL and GSQ-RCO Q2_K_XL).

Written from the public GGUF / ggml block layouts (field sizes, bit packing and the dequantization formulas
of each type are format facts) and the codebooks in ``ggml_tables.py``.  See docs/dev/INKLING2P-PROVENANCE.md
for how this file came about and why it is not a formal clean-room rewrite.

Public interface (unchanged): ``TYPES``, ``NATIVE``, ``nbytes``, ``tables``, ``ref_dequant`` (numpy),
``gpu_dequant`` (CUDA), ``q8_encode``, ``to_q8_0``.
"""
import numpy as np

# ggml type id -> (name, elements per block, bytes per block)
TYPES = {
    8: ("Q8_0", 32, 34), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56), 42: ("Q2_0", 64, 18),
}
NATIVE = (0, 1, 8, 30, 40)       # types the engine's Loader reads directly (F32, F16, Q8_0, BF16, NVFP4)


def nbytes(ty, n):
    """bytes occupied by n elements of ggml type ty"""
    _, qk, bb = TYPES[ty]
    return n // qk * bb


_TABLES = {}


def tables():
    """The codebooks as numpy arrays, keyed by their ggml names (see ggml_tables.py)."""
    if not _TABLES:
        from . import ggml_tables
        _TABLES.update(ggml_tables.arrays())
    return _TABLES


# ------------------------------------------------------------------------------------------ numpy side
def _half(b, at):
    """little-endian float16 at byte offset ``at`` of every block row, as float32"""
    return np.ascontiguousarray(b[:, at:at + 2]).view("<f2")[:, 0].astype(np.float32)


def _words(b, lo, hi, dt):
    """bytes [lo, hi) of every block row reinterpreted as little-endian dtype ``dt``"""
    return np.ascontiguousarray(b[:, lo:hi]).view(dt)


def _six_bit_pairs(s):
    """Q4_K/Q5_K: the 12 packed scale bytes -> (scale[8], min[8]), each a 6-bit value per sub-block"""
    s = s.astype(np.int32)
    sc, mn = np.empty((len(s), 8), np.float32), np.empty((len(s), 8), np.float32)
    sc[:, :4], mn[:, :4] = s[:, :4] & 63, s[:, 4:8] & 63
    sc[:, 4:] = (s[:, 8:] & 15) | ((s[:, :4] >> 6) << 4)
    mn[:, 4:] = (s[:, 8:] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return sc, mn


def _sign_rows(table_signs, table_mask, idx):
    """(..., 8) float32 of +-1: bit k of the 8-bit sign pattern table_signs[idx] set -> negative"""
    pat = table_signs[idx][..., None]
    return np.where((pat & table_mask) != 0, np.float32(-1), np.float32(1))


def _q8_0(b, T):
    return _half(b, 0)[:, None] * b[:, 2:34].view(np.int8)


def _q2_0(b, T):
    codes = (b[:, 2:18, None] >> (2 * np.arange(4, dtype=np.uint8))) & 3          # (nb, 16, 4): 4 codes per byte
    return (codes.reshape(len(b), 64).astype(np.float32) - 1) * _half(b, 0)[:, None]


def _iq4_nl(b, T):
    d, qs, kv = _half(b, 0)[:, None], b[:, 2:18], T["kvalues_iq4nl"].astype(np.float32)
    return np.concatenate([d * kv[qs & 15], d * kv[qs >> 4]], axis=1)


def _iq4_xs(b, T):
    nb, kv = len(b), T["kvalues_iq4nl"].astype(np.float32)
    d = _half(b, 0)[:, None]
    hi2 = _words(b, 2, 4, "<u2")[:, 0].astype(np.int32)
    lo4 = b[:, 4:8].astype(np.int32)
    sb = np.arange(8)
    lo = (lo4[:, sb // 2] >> (4 * (sb % 2))) & 15
    ls = lo | (((hi2[:, None] >> (2 * sb)) & 3) << 4)                              # 6-bit scale per sub-block
    dl = d * (ls - 32).astype(np.float32)                                          # (nb, 8)
    q = b[:, 8:136].reshape(nb, 8, 16)
    out = np.concatenate([kv[q & 15], kv[q >> 4]], axis=2)                          # (nb, 8, 32)
    return (dl[:, :, None] * out).reshape(nb, 256)


def _kquant_5bit_or_4bit(b, T, has_high_bit):
    nb = len(b)
    d, dmin = _half(b, 0)[:, None], _half(b, 2)[:, None]
    sc, mn = _six_bit_pairs(b[:, 4:16])
    base = 48 if has_high_bit else 16
    qs = b[:, base:base + 128].reshape(nb, 4, 32)
    q = np.stack([qs & 15, qs >> 4], axis=2).reshape(nb, 8, 32).astype(np.int32)    # sub-block 2j: low, 2j+1: high nibble
    if has_high_bit:
        qh = b[:, 16:48].astype(np.int32)[:, None, :]                              # (nb, 1, 32)
        q = q + (((qh >> np.arange(8)[None, :, None]) & 1) << 4)
    return (d * sc)[:, :, None] * q.astype(np.float32) - (dmin * mn)[:, :, None]


def _q4_k(b, T):
    return _kquant_5bit_or_4bit(b, T, False).reshape(len(b), 256)


def _q5_k(b, T):
    return _kquant_5bit_or_4bit(b, T, True).reshape(len(b), 256)


def _q6_k(b, T):
    nb = len(b)
    ql = b[:, 0:128].astype(np.int32).reshape(nb, 2, 2, 32)                        # half, (elements 0-31 | 32-63), l
    qh = b[:, 128:192].astype(np.int32).reshape(nb, 2, 32)
    sc = b[:, 192:208].view(np.int8).astype(np.float32).reshape(nb, 2, 8)
    d = _half(b, 208)
    quarters = []                                                                  # four 32-wide runs per half
    for k in range(4):
        nib = ql[:, :, k % 2] & 15 if k < 2 else ql[:, :, k % 2] >> 4
        quarters.append(((nib | (((qh >> (2 * k)) & 3) << 4)) - 32).astype(np.float32))
    q = np.stack(quarters, axis=2)                                                 # (nb, 2, 4, 32)
    s = np.repeat(sc.reshape(nb, 2, 4, 2), 16, axis=3)                             # scale changes every 16 elements
    return (d[:, None, None, None] * s * q).reshape(nb, 256)


def _iq2_xxs(b, T):
    nb = len(b)
    d = _half(b, 0)[:, None]
    grp = b[:, 2:66].reshape(nb, 8, 8)
    meta = np.ascontiguousarray(grp[:, :, 4:8]).view("<u4")[:, :, 0].astype(np.int64)
    scale = d * (np.float32(0.5) + (meta >> 28).astype(np.float32)) * np.float32(0.25)           # (nb, 8)
    grid = T["iq2xxs_grid"].view(np.uint8).reshape(-1, 8).astype(np.float32)
    sgn_idx = (meta[:, :, None] >> (7 * np.arange(4))) & 127                                       # (nb, 8, 4)
    sgn = _sign_rows(T["ksigns_iq2xs"], T["kmask_iq2xs"], sgn_idx)
    return (scale[:, :, None, None] * grid[grp[:, :, :4]] * sgn).reshape(nb, 256)


def _nibble_scales(sc8, nb):
    """IQ2_XS / IQ2_S: one scale byte per 32 elements; low nibble for the first 16, high nibble for the last 16"""
    return np.stack([sc8 & 15, sc8 & 15, sc8 >> 4, sc8 >> 4], axis=2).astype(np.float32)          # (nb, 8, 4)


def _iq2_xs(b, T):
    nb = len(b)
    d = _half(b, 0)[:, None, None]
    q = _words(b, 2, 66, "<u2").astype(np.int64).reshape(nb, 8, 4)
    db = d * (np.float32(0.5) + _nibble_scales(b[:, 66:74], nb)) * np.float32(0.25)
    grid = T["iq2xs_grid"].view(np.uint8).reshape(-1, 8).astype(np.float32)
    sgn = _sign_rows(T["ksigns_iq2xs"], T["kmask_iq2xs"], q >> 9)
    return (db[..., None] * grid[q & 511] * sgn).reshape(nb, 256)


def _iq2_s(b, T):
    nb = len(b)
    d = _half(b, 0)[:, None, None]
    lo = b[:, 2:34].reshape(nb, 8, 4).astype(np.int64)
    sgn_bytes = b[:, 34:66].reshape(nb, 8, 4)
    hi = b[:, 66:74].astype(np.int64)[:, :, None]
    idx = lo | ((hi << (8 - 2 * np.arange(4))) & 0x300)
    db = d * (np.float32(0.5) + _nibble_scales(b[:, 74:82], nb)) * np.float32(0.25)
    grid = T["iq2s_grid"].view(np.uint8).reshape(-1, 8).astype(np.float32)
    neg = (sgn_bytes[..., None] & T["kmask_iq2xs"]) != 0
    return (db[..., None] * grid[idx] * np.where(neg, np.float32(-1), np.float32(1))).reshape(nb, 256)


def _iq3_xxs(b, T):
    nb = len(b)
    d = _half(b, 0)[:, None]
    gi = b[:, 2:66].reshape(nb, 8, 4, 2)                                                           # two 4-wide grid entries per 8 elements
    meta = _words(b, 66, 98, "<u4").astype(np.int64)                                               # (nb, 8)
    scale = d * (np.float32(0.5) + (meta >> 28).astype(np.float32)) * np.float32(0.5)
    grid = T["iq3xxs_grid"].view(np.uint8).reshape(-1, 4).astype(np.float32)
    mags = grid[gi].reshape(nb, 8, 4, 8)
    sgn = _sign_rows(T["ksigns_iq2xs"], T["kmask_iq2xs"], (meta[:, :, None] >> (7 * np.arange(4))) & 127)
    return (scale[:, :, None, None] * mags * sgn).reshape(nb, 256)


def _iq1_s(b, T):
    nb = len(b)
    d = _half(b, 0)[:, None, None]
    lo = b[:, 2:34].reshape(nb, 8, 4).astype(np.int64)
    hi = _words(b, 34, 50, "<u2").astype(np.int64)                                                 # (nb, 8)
    dl = d * (2 * ((hi >> 12) & 7) + 1).astype(np.float32)[:, :, None]
    delta = np.where(hi & 0x8000, np.float32(-0.125), np.float32(0.125))[:, :, None, None]
    grid = T["iq1s_grid"].view(np.int8).reshape(-1, 8).astype(np.float32)
    g = grid[lo | (((hi[:, :, None] >> (3 * np.arange(4))) & 7) << 8)]
    return (dl[..., None] * (g + delta)).reshape(nb, 256)


def _iq1_m(b, T):
    nb = len(b)
    lo = b[:, 0:32].reshape(nb, 8, 4).astype(np.int64)
    hi = b[:, 32:48].reshape(nb, 8, 2).astype(np.int64)
    sc = _words(b, 48, 56, "<u2").astype(np.int64)                                                 # (nb, 4)
    # the fp16 super-scale is spread over the top nibble of the four 16-bit scale words
    d16 = (sc[:, 0] >> 12) | ((sc[:, 1] >> 8) & 0xF0) | ((sc[:, 2] >> 4) & 0xF00) | (sc[:, 3] & 0xF000)
    d = d16.astype(np.uint16).view(np.float16).astype(np.float32)[:, None, None]
    sb = np.arange(8)
    word = sc[:, sb // 2]                                                                           # (nb, 8)
    shift = 6 * (sb % 2)
    half_scale = np.stack([(word >> shift) & 7, (word >> (shift + 3)) & 7], axis=2)                # (nb, 8, 2)
    dl = d * (2 * half_scale + 1).astype(np.float32)                                               # per 16 elements
    dl = np.repeat(dl, 2, axis=2)                                                                  # (nb, 8, 4)
    idx = lo | (((hi[:, :, [0, 0, 1, 1]] << np.array([8, 4, 8, 4])) & 0x700))
    neg = (hi[:, :, [0, 0, 1, 1]] & np.array([0x08, 0x80, 0x08, 0x80])) != 0
    grid = T["iq1s_grid"].view(np.int8).reshape(-1, 8).astype(np.float32)
    delta = np.where(neg, np.float32(-0.125), np.float32(0.125))[..., None]
    return (dl[..., None] * (grid[idx] + delta)).reshape(nb, 256)


_DECODERS = {8: _q8_0, 42: _q2_0, 20: _iq4_nl, 23: _iq4_xs, 12: _q4_k, 13: _q5_k, 14: _q6_k,
             16: _iq2_xxs, 17: _iq2_xs, 22: _iq2_s, 18: _iq3_xxs, 19: _iq1_s, 29: _iq1_m}


def ref_dequant(ty, raw, n, tab=None):
    """numpy dequantization: the raw bytes of n elements of ggml type ty -> float32 (n,)"""
    if ty not in _DECODERS:
        raise ValueError("ggml type %d" % ty)
    _, qk, bb = TYPES[ty]
    nb = n // qk
    blocks = np.frombuffer(raw, np.uint8, nb * bb).reshape(nb, bb)
    return np.ascontiguousarray(_DECODERS[ty](blocks, tab or tables()), dtype=np.float32).reshape(-1)


# ------------------------------------------------------------------------------------------ CUDA side
# One thread decodes one quant block.  Each type has its own __device__ function writing qk floats; the
# arithmetic order matches the numpy side (products of exactly representable factors, one rounding).
_SRC = r"""
#include <cuda_fp16.h>
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32; typedef unsigned long long u64;

struct Tab { const u64* iq2xxs; const u64* iq2xs; const u64* iq2s; const u32* iq3xxs; const u64* iq1s;
             const u8* signs; const u8* mask; const signed char* kv4; };

__device__ __forceinline__ float half_at(const u8* p) { return __half2float(__ushort_as_half((u16)(p[0] | (p[1] << 8)))); }
__device__ __forceinline__ u32 u16_at(const u8* p) { return p[0] | (p[1] << 8); }
__device__ __forceinline__ u32 u32_at(const u8* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((u32)p[3] << 24); }
__device__ __forceinline__ float sgn(u8 pattern, u8 bit) { return (pattern & bit) ? -1.f : 1.f; }
__device__ __forceinline__ float mag(u64 g, int j) { return (float)((g >> (8 * j)) & 255); }
__device__ __forceinline__ float smag(u64 g, int j) { return (float)(signed char)((g >> (8 * j)) & 255); }

__device__ void six_bit(int j, const u8* s, u8* sc, u8* mn) {
    if (j < 4) { *sc = s[j] & 63; *mn = s[j + 4] & 63; }
    else { *sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4); *mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}
__device__ void q8_0(const u8* x, float* y, const Tab& t) {
    float d = half_at(x);
    for (int j = 0; j < 32; j++) y[j] = d * (float)(signed char)x[2 + j];
}
__device__ void q2_0(const u8* x, float* y, const Tab& t) {
    float d = half_at(x);
    for (int j = 0; j < 64; j++) y[j] = (float)((int)((x[2 + (j >> 2)] >> ((j & 3) * 2)) & 3) - 1) * d;
}
__device__ void iq4_nl(const u8* x, float* y, const Tab& t) {
    float d = half_at(x);
    for (int j = 0; j < 16; j++) { y[j] = d * t.kv4[x[2 + j] & 15]; y[16 + j] = d * t.kv4[x[2 + j] >> 4]; }
}
__device__ void iq4_xs(const u8* x, float* y, const Tab& t) {
    float d = half_at(x); u32 hi2 = u16_at(x + 2);
    for (int s = 0; s < 8; s++) {
        int ls = ((x[4 + (s >> 1)] >> (4 * (s & 1))) & 15) | (((hi2 >> (2 * s)) & 3) << 4);
        float dl = d * (float)(ls - 32); const u8* q = x + 8 + 16 * s;
        for (int j = 0; j < 16; j++) { y[32 * s + j] = dl * t.kv4[q[j] & 15]; y[32 * s + 16 + j] = dl * t.kv4[q[j] >> 4]; }
    }
}
template <bool FIFTH> __device__ void kquant45(const u8* x, float* y, const Tab& t) {
    float d = half_at(x), dmin = half_at(x + 2);
    const u8* qs = x + (FIFTH ? 48 : 16); const u8* qh = x + 16;
    for (int s = 0; s < 8; s++) {
        u8 sc, mn; six_bit(s, x + 4, &sc, &mn);
        float dl = d * sc, ml = dmin * mn;
        for (int l = 0; l < 32; l++) {
            int q = (s & 1) ? (qs[32 * (s >> 1) + l] >> 4) : (qs[32 * (s >> 1) + l] & 15);
            if (FIFTH && ((qh[l] >> s) & 1)) q += 16;
            y[32 * s + l] = dl * q - ml;
        }
    }
}
__device__ void q4_k(const u8* x, float* y, const Tab& t) { kquant45<false>(x, y, t); }
__device__ void q5_k(const u8* x, float* y, const Tab& t) { kquant45<true>(x, y, t); }
__device__ void q6_k(const u8* x, float* y, const Tab& t) {
    float d = half_at(x + 208);
    for (int h = 0; h < 2; h++) {
        const u8* ql = x + 64 * h; const u8* qh = x + 128 + 32 * h; const signed char* sc = (const signed char*)(x + 192) + 8 * h;
        for (int l = 0; l < 32; l++) {
            int q[4] = { (ql[l] & 15) | (((qh[l] >> 0) & 3) << 4), (ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4),
                         (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4), (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4) };
            for (int k = 0; k < 4; k++) y[128 * h + 32 * k + l] = d * sc[2 * k + (l >> 4)] * (q[k] - 32);
        }
    }
}
__device__ void put_signed8(float* y, u64 g, float db, u8 pattern, const Tab& t) {
    for (int j = 0; j < 8; j++) y[j] = db * mag(g, j) * sgn(pattern, t.mask[j]);
}
__device__ void iq2_xxs(const u8* x, float* y, const Tab& t) {
    float d = half_at(x);
    for (int g = 0; g < 8; g++) {
        const u8* q = x + 2 + 8 * g; u32 meta = u32_at(q + 4); float db = d * (0.5f + (meta >> 28)) * 0.25f;
        for (int l = 0; l < 4; l++) put_signed8(y + 32 * g + 8 * l, t.iq2xxs[q[l]], db, t.signs[(meta >> (7 * l)) & 127], t);
    }
}
__device__ void iq2_xs(const u8* x, float* y, const Tab& t) {
    float d = half_at(x);
    for (int g = 0; g < 8; g++) for (int l = 0; l < 4; l++) {
        u32 q = u16_at(x + 2 + 2 * (4 * g + l));
        float db = d * (0.5f + ((l < 2) ? (x[66 + g] & 15) : (x[66 + g] >> 4))) * 0.25f;
        put_signed8(y + 32 * g + 8 * l, t.iq2xs[q & 511], db, t.signs[q >> 9], t);
    }
}
__device__ void iq2_s(const u8* x, float* y, const Tab& t) {
    float d = half_at(x);
    for (int g = 0; g < 8; g++) for (int l = 0; l < 4; l++) {
        float db = d * (0.5f + ((l < 2) ? (x[74 + g] & 15) : (x[74 + g] >> 4))) * 0.25f;
        u32 idx = x[2 + 4 * g + l] | ((((u32)x[66 + g]) << (8 - 2 * l)) & 0x300);
        put_signed8(y + 32 * g + 8 * l, t.iq2s[idx], db, x[34 + 4 * g + l], t);
    }
}
__device__ void iq3_xxs(const u8* x, float* y, const Tab& t) {
    float d = half_at(x);
    for (int g = 0; g < 8; g++) {
        u32 meta = u32_at(x + 66 + 4 * g); float db = d * (0.5f + (meta >> 28)) * 0.5f;
        for (int l = 0; l < 4; l++) {
            u8 pattern = t.signs[(meta >> (7 * l)) & 127];
            u32 a = t.iq3xxs[x[2 + 8 * g + 2 * l]], b = t.iq3xxs[x[2 + 8 * g + 2 * l + 1]];
            for (int j = 0; j < 4; j++) {
                y[32 * g + 8 * l + j] = db * mag(a, j) * sgn(pattern, t.mask[j]);
                y[32 * g + 8 * l + 4 + j] = db * mag(b, j) * sgn(pattern, t.mask[j + 4]);
            }
        }
    }
}
__device__ void iq1_s(const u8* x, float* y, const Tab& t) {
    float d = half_at(x);
    for (int g = 0; g < 8; g++) {
        u32 hi = u16_at(x + 34 + 2 * g); float dl = d * (2 * ((hi >> 12) & 7) + 1); float dt = (hi & 0x8000) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; l++) {
            u64 e = t.iq1s[x[2 + 4 * g + l] | (((hi >> (3 * l)) & 7) << 8)];
            for (int j = 0; j < 8; j++) y[32 * g + 8 * l + j] = dl * (smag(e, j) + dt);
        }
    }
}
__device__ void iq1_m(const u8* x, float* y, const Tab& t) {
    const u8* sb = x + 48; u32 w[4] = { u16_at(sb), u16_at(sb + 2), u16_at(sb + 4), u16_at(sb + 6) };
    u32 d16 = (w[0] >> 12) | ((w[1] >> 8) & 0xF0) | ((w[2] >> 4) & 0xF00) | (w[3] & 0xF000);
    float d = __half2float(__ushort_as_half((u16)d16));
    for (int g = 0; g < 8; g++) {
        const u8* qs = x + 4 * g; const u8* qh = x + 32 + 2 * g; int sh = 6 * (g & 1);
        float dl[2] = { d * (2 * ((w[g >> 1] >> sh) & 7) + 1), d * (2 * ((w[g >> 1] >> (sh + 3)) & 7) + 1) };
        for (int l = 0; l < 4; l++) {
            u32 h = qh[l >> 1];
            u32 idx = qs[l] | (((l & 1) ? (h << 4) : (h << 8)) & 0x700u);
            float dt = (h & ((l & 1) ? 0x80 : 0x08)) ? -0.125f : 0.125f;
            u64 e = t.iq1s[idx];
            for (int j = 0; j < 8; j++) y[32 * g + 8 * l + j] = dl[l >> 1] * (smag(e, j) + dt);
        }
    }
}
extern "C" __global__ void dq(int ty, const u8* __restrict__ raw, float* __restrict__ out, long long nb,
        const u64* iq2xxs, const u64* iq2xs, const u64* iq2s, const u32* iq3xxs, const u64* iq1s,
        const u8* signs, const u8* mask, const signed char* kv4) {
    Tab t = { iq2xxs, iq2xs, iq2s, iq3xxs, iq1s, signs, mask, kv4 };
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb) return;
    switch (ty) {
    case 8:  q8_0(raw + i * 34, out + i * 32, t); break;
    case 42: q2_0(raw + i * 18, out + i * 64, t); break;
    case 20: iq4_nl(raw + i * 18, out + i * 32, t); break;
    case 23: iq4_xs(raw + i * 136, out + i * 256, t); break;
    case 12: q4_k(raw + i * 144, out + i * 256, t); break;
    case 13: q5_k(raw + i * 176, out + i * 256, t); break;
    case 14: q6_k(raw + i * 210, out + i * 256, t); break;
    case 16: iq2_xxs(raw + i * 66, out + i * 256, t); break;
    case 17: iq2_xs(raw + i * 74, out + i * 256, t); break;
    case 22: iq2_s(raw + i * 82, out + i * 256, t); break;
    case 18: iq3_xxs(raw + i * 98, out + i * 256, t); break;
    case 19: iq1_s(raw + i * 50, out + i * 256, t); break;
    case 29: iq1_m(raw + i * 56, out + i * 256, t); break;
    }
}
"""
_GPU = {}
_GPU_TABLE_ORDER = ("iq2xxs_grid", "iq2xs_grid", "iq2s_grid", "iq3xxs_grid", "iq1s_grid",
                    "ksigns_iq2xs", "kmask_iq2xs", "kvalues_iq4nl")


def gpu_dequant(ty, raw, n, xp, tab_override=None):
    """CUDA dequantization of n elements of ggml type ty (raw: bytes-like) -> float32 device array"""
    _, qk, bb = TYPES[ty]
    nb = n // qk
    if "fn" not in _GPU:
        _GPU["fn"] = xp.RawModule(code=_SRC, options=("--fmad=false",)).get_function("dq")
        _GPU["tabs"] = {k: xp.asarray(v) for k, v in tables().items()}
    tabs = tab_override or _GPU["tabs"]
    src = xp.asarray(np.frombuffer(raw, np.uint8, nb * bb))
    out = xp.empty(nb * qk, xp.float32)
    _GPU["fn"](((nb + 63) // 64,), (64,), (np.int32(ty), src, out, np.int64(nb), *[tabs[k] for k in _GPU_TABLE_ORDER]))
    return out


def q8_encode(x, xp=np):
    """float32 array (n % 32 == 0) -> Q8_0 blocks (n/32, 34) uint8.  Scale d = amax/127 (stored as fp16);
    quants are round(x / d) with the reciprocal taken from the fp32 d, ties to even."""
    x = x.reshape(-1, 32)
    d = xp.abs(x).max(axis=1) / np.float32(127.0)
    inv = xp.where(d != 0, np.float32(1.0) / xp.where(d != 0, d, 1), np.float32(0.0))
    q = xp.rint(x * inv[:, None]).astype(xp.int8)
    out = xp.empty((x.shape[0], 34), xp.uint8)
    out[:, :2] = d.astype(xp.float16).view(xp.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(xp.uint8)
    return out


def to_q8_0(ty, raw, n, xp=None):
    """bytes of an n-element tensor of ggml type ty (or BF16=30) -> Q8_0 bytes (numpy uint8, n/32 x 34)"""
    chunk = 1 << 24                                   # elements per pass
    qk, bb = (TYPES[ty][1:] if ty in TYPES else (1, 2))
    step = max(qk, chunk // qk * qk)
    outs = []
    for a in range(0, n, step):
        m = min(step, n - a)
        part = np.frombuffer(raw, np.uint8, m // qk * bb, a // qk * bb)
        if ty == 30:
            f = (part.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            f = xp.asarray(f) if xp is not None else f
        elif xp is not None:
            f = gpu_dequant(ty, part, m, xp)
        else:
            f = ref_dequant(ty, part, m)
        e = q8_encode(f, xp or np)
        outs.append(xp.asnumpy(e) if xp is not None else e)
    return np.concatenate(outs).reshape(-1)
