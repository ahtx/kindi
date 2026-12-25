"""Requantize Q8_0 tensors to the GGUF NVFP4 block format (type 40), INK2_REQ4_EXPERTS.

Format = exactly what ggml/kindi.inkling2p.loader.dequant_nvfp4 reads: 64 elements per 36-byte block =
4 UE4M3 sub-scales (one per 16 elements) + 32 bytes of E2M1 nibbles (sub-block s: byte 8s+j holds
element 16s+j in the low nibble and 16s+8+j in the high nibble). value = E2M1(code) * E4M3(scale).

Quantizer (``quantize_ref`` is the FP64 reference, the CUDA kernel computes the same in double):
per 16-element sub-block, amax -> target t = amax / 6; c0 = smallest nonzero UE4M3 code whose value
is >= t (clamped to 0x7E); candidates are the codes c0-3 .. c0+2 (clamped to 1..0x7E); each candidate
rounds every element to the nearest E2M1 grid point (ties to the smaller magnitude); the candidate
with the least squared error wins (ties to the smaller code). All-zero sub-block -> scale code 0.
"""
import numpy as np

# full E4M3 value of each unsigned code (what the stored scale means), 0 and 0x7F excluded
UE4M3_FULL = np.zeros(256, np.float64)
for _b in range(256):
    if _b not in (0, 0x7F):
        _e, _m = (_b >> 3) & 0xF, _b & 7
        UE4M3_FULL[_b] = np.ldexp(_m, -9) if _e == 0 else np.ldexp(1.0 + _m / 8.0, _e - 7)
GRID = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float64)
MID = (GRID[1:] + GRID[:-1]) / 2                       # 0.25 .75 1.25 1.75 2.5 3.5 5
NCAND = 6
LO_OFF = 3                                             # candidates c0-3 .. c0+2


def quantize_ref(v):
    """v: float array (n,), n % 64 == 0 -> (nb, 36) uint8 NVFP4 blocks. FP64 reference."""
    v = np.asarray(v, np.float64).reshape(-1, 16)
    ns = v.shape[0]
    codes = np.zeros(ns, np.uint8)
    nibs = np.zeros((ns, 16), np.uint8)
    for i in range(ns):
        x = v[i]
        amax = np.max(np.abs(x))
        if amax == 0:
            continue
        t = amax / 6
        c0 = next((c for c in range(1, 0x7F) if UE4M3_FULL[c] >= t), 0x7E)
        best = None
        for c in range(max(1, c0 - LO_OFF), min(0x7E, c0 + NCAND - 1 - LO_OFF) + 1):
            s = UE4M3_FULL[c]
            a = np.abs(x) / s
            k = (a[:, None] > MID[None, :]).sum(1)
            err = 0.0
            for j in range(16):
                d = abs(x[j]) - GRID[k[j]] * s
                err += d * d
            if best is None or err < best[0]:
                best = (err, c, k)
        _, c, k = best
        codes[i] = c
        nibs[i] = k | np.where((x < 0) & (k > 0), 8, 0)
    return _pack(codes.reshape(-1, 4), nibs.reshape(-1, 4, 16))


def _pack(codes, nibs):
    nb = codes.shape[0]
    out = np.zeros((nb, 36), np.uint8)
    out[:, :4] = codes
    out[:, 4:] = (nibs[:, :, :8] | (nibs[:, :, 8:] << 4)).reshape(nb, 32)
    return out


_SRC = r"""
extern "C" __global__ void req4_q8(const unsigned char* __restrict__ q8, unsigned char* __restrict__ out,
                                   const double* __restrict__ full, long long nblk64) {
    long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk64) return;
    const double GRID[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double MID[7] = {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0};
    unsigned char* o = out + b * 36;
    for (int s = 0; s < 4; s++) {
        double x[16];
        int elem0 = s * 16;                       // within the 64-block
        for (int j = 0; j < 16; j++) {
            int e = elem0 + j;
            const unsigned char* blk = q8 + (b * 2 + (e >> 5)) * 34;
            unsigned short hb = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
            double d = (double)__half2float(__ushort_as_half(hb));
            x[j] = (double)(int)(signed char)blk[2 + (e & 31)] * d;
        }
        double amax = 0.0;
        for (int j = 0; j < 16; j++) { double a = fabs(x[j]); if (a > amax) amax = a; }
        int bestc = 0; unsigned char bk[16];
        for (int j = 0; j < 16; j++) bk[j] = 0;
        if (amax != 0.0) {
            double t = amax / 6.0;
            int c0 = 0x7E;
            for (int c = 1; c < 0x7F; c++) if (full[c] >= t) { c0 = c; break; }
            int lo = c0 - 3 < 1 ? 1 : c0 - 3, hi = c0 + 2 > 0x7E ? 0x7E : c0 + 2;
            double beste = 1e300;
            for (int c = lo; c <= hi; c++) {
                double sc = full[c], err = 0.0; unsigned char k[16];
                for (int j = 0; j < 16; j++) {
                    double a = fabs(x[j]) / sc; int kk = 0;
                    for (int m = 0; m < 7; m++) kk += (a > MID[m]);
                    k[j] = (unsigned char)kk;
                    double dd = fabs(x[j]) - GRID[kk] * sc;
                    err += dd * dd;
                }
                if (err < beste) { beste = err; bestc = c; for (int j = 0; j < 16; j++) bk[j] = k[j]; }
            }
            for (int j = 0; j < 16; j++) if (x[j] < 0.0 && bk[j] > 0) bk[j] |= 8;
        }
        o[s] = (unsigned char)bestc;
        for (int j = 0; j < 8; j++) o[4 + 8 * s + j] = bk[j] | (bk[8 + j] << 4);
    }
}
"""
_k = {}


def quantize_q8_gpu(raw_q8, xp, rows_per_chunk_blocks=1 << 22):
    """raw_q8: bytes/uint8 of Q8_0 blocks (n/32 x 34), n % 64 == 0 -> numpy (n/64, 36) uint8.
    Same math as quantize_ref (double, no FMA contraction)."""
    if "k" not in _k:
        mod = xp.RawModule(code="#include <cuda_fp16.h>\n" + _SRC, options=("--fmad=false",))
        _k["k"] = mod.get_function("req4_q8")
        _k["full"] = xp.asarray(UE4M3_FULL)
    q = np.frombuffer(raw_q8, np.uint8).reshape(-1, 34)
    nb64 = q.shape[0] // 2
    out = np.empty((nb64, 36), np.uint8)
    for a in range(0, nb64, rows_per_chunk_blocks):
        b = min(nb64, a + rows_per_chunk_blocks)
        qd = xp.asarray(np.ascontiguousarray(q[2 * a:2 * b]))
        od = xp.empty((b - a, 36), xp.uint8)
        n = b - a
        _k["k"](((n + 127) // 128,), (128,), (qd, od, _k["full"], np.int64(n)))
        out[a:b] = xp.asnumpy(od)
    return out


def req4_file_plan(L, blocks):
    """(name -> (offset, ne)) for the requantized tensors of ``blocks`` in the cache file."""
    plan, at = {}, 0
    for ib in blocks:
        for kind in ("gate_up", "down"):
            name = "blk.%d.ffn_%s_exps.weight" % (ib, kind)
            ne = L.where[name][1]
            n = 1
            for d in ne:
                n *= d
            plan[name] = (at, tuple(ne), (n // 64) * 36)
            at += (n // 64) * 36
    return plan, at


def build_or_load(L, blocks, xp, cache_dir, log=print):
    """Memory-map the requantized expert stacks of Q8 ``blocks`` (building the cache file once).
    Returns {name: uint8 memmap}."""
    import os
    plan, total = req4_file_plan(L, blocks)
    from .convcache import _file_sig
    path = os.path.join(cache_dir, "req4-experts-v1-%s%s-%s.bin" % ("gsq-" if L.src_ty else "", "_".join(map(str, blocks)), _file_sig(L.g.path)))
    if not os.path.exists(path):
        tmp = path + ".tmp%d" % os.getpid()
        mm = np.memmap(tmp, np.uint8, "w+", shape=(total,))
        for name, (off, ne, size) in plan.items():
            raw = L.raw(name)[0]
            per = len(raw) // ne[2]
            sz4 = size // ne[2]
            for e in range(ne[2]):
                mm[off + e * sz4: off + (e + 1) * sz4] = quantize_q8_gpu(raw[e * per:(e + 1) * per], xp).reshape(-1)
            log("req4: requantized %s" % name)
        mm.flush()
        del mm
        os.replace(tmp, path)
    mm = np.memmap(path, np.uint8, "r")
    return {name: mm[off:off + size] for name, (off, ne, size) in plan.items()}
