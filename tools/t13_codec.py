"""T13 codec on real 27B weights: 8 trits -> 13 bits, same 28-byte row.

row layout (as the engine stores it after k_tc_pack): per (group, row) 28 bytes =
  24 five-trit bytes (columns 5p..5p+4), 2 four-trit bytes (columns 120..127), fp16 scale.

k_pack13 reads that row, decodes 128 digits, and writes 16 x 13-bit codes (26 B) + the scale (2 B) -> 28 B.
k_unpack13 reads the 13-bit codes, decodes each through an 8192-entry LUT held in shared memory, and writes
the 128 digits back as bytes. If the round-trip digits equal the digits decoded from the original row, the
codec is exact and the row size is unchanged.
"""
import os
import sys
import time

sys.path.insert(0, r"C:\Users\rr\Desktop\kindi-AMDx-fresh")
os.add_dll_directory(r"C:\Strawberry\c\bin")
for k in ("KINDI_SPEC", "KINDI_SPEC_K", "KINDI_MTP_HEAD", "KINDI_CHUNK", "KINDI_G5L"):
    os.environ.pop(k, None)
os.environ["KINDI_CTX"] = "1024"
os.environ["KINDI_TC"] = "1"
os.environ["KINDI_TC_DUAL"] = "0"
os.environ["KINDI_TCX"] = "0"
os.environ["KINDI_FD"] = "1"

from kindi_hip import install  # noqa: E402

install()
import cupy as cp  # noqa: E402
import numpy as np  # noqa: E402

from kindi.engine import make_engine  # noqa: E402

PACK = os.path.expanduser(r"~\.kindi\pack_bonsai27mtp")

SRC = r"""
extern "C" __global__ void k_pack13(const unsigned* __restrict__ W, unsigned* __restrict__ O, long long nrows){
  /* one thread per (group, row): 7 uints in, 7 uints out */
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if(i >= nrows) return;
  const unsigned* b = W + i * 7;
  unsigned d[128];
  #pragma unroll
  for(int p = 0; p < 24; ++p){                       /* five trits */
    unsigned c = (b[p >> 2] >> (8 * (p & 3))) & 255u;
    #pragma unroll
    for(int q = 0; q < 5; ++q){ d[5 * p + q] = c % 3u; c /= 3u; }
  }
  #pragma unroll
  for(int m = 0; m < 2; ++m){                        /* four trits */
    unsigned c = (b[6] >> (8 * m)) & 255u;
    #pragma unroll
    for(int q = 0; q < 4; ++q){ d[120 + 4 * m + q] = c % 3u; c /= 3u; }
  }
  unsigned o[7];                                     /* 26 B of codes + the 2-byte scale */
  #pragma unroll
  for(int z = 0; z < 7; ++z) o[z] = 0u;
  #pragma unroll
  for(int gidx = 0; gidx < 16; ++gidx){
    unsigned code = 0, mul = 1;
    #pragma unroll
    for(int q = 0; q < 8; ++q){ code += d[8 * gidx + q] * mul; mul *= 3u; }
    const int bit = 13 * gidx, wi = bit >> 5, sh = bit & 31;
    o[wi] |= code << sh;
    if(sh > 19) o[wi + 1] |= code >> (32 - sh);
  }
  o[6] = (o[6] & 0xFFFFu) | (b[6] & 0xFFFF0000u);    /* bytes 26..27 hold the fp16 scale, unchanged */
  #pragma unroll
  for(int z = 0; z < 7; ++z) O[i * 7 + z] = o[z];
}

extern "C" __global__ void k_unpack13(const unsigned* __restrict__ W, unsigned char* __restrict__ D,
                                      const unsigned* __restrict__ lut, long long nrows){
  __shared__ unsigned ls[8192];
  for(int t = threadIdx.x; t < 8192; t += blockDim.x) ls[t] = lut[t];
  __syncthreads();
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if(i >= nrows) return;
  const unsigned* b = W + i * 7;
  unsigned w[7];
  #pragma unroll
  for(int z = 0; z < 7; ++z) w[z] = b[z];
  unsigned char* out = D + i * 128;
  #pragma unroll
  for(int gidx = 0; gidx < 16; ++gidx){
    const int bit = 13 * gidx, wi = bit >> 5, sh = bit & 31;
    unsigned code = w[wi] >> sh;
    if(sh > 19) code |= w[wi + 1] << (32 - sh);
    const unsigned word = ls[code & 0x1FFFu];        /* 8 nibbles = 8 digits */
    #pragma unroll
    for(int q = 0; q < 8; ++q) out[8 * gidx + q] = (unsigned char)((word >> (4 * q)) & 15u);
  }
}
"""


def main():
    e = make_engine(PACK, ctx=1024)
    s = e.cards[0]
    name = "blk.0.ffn_down.weight"
    R, C = int(s.w[name][2]), int(s.w[name][3])
    NG = C // 128
    Wt = s.w[name][1]                       # row layout after k_tc_pack (28 B per (group,row))
    nrows = R * NG
    print("%s: %d rows x %d groups = %d row-groups, %.1f MB" % (name, R, NG, nrows, nrows * 28 / 1e6))
    O = cp.zeros(nrows * 7, dtype=cp.uint32)
    D = cp.zeros(nrows * 128, dtype=cp.uint8)
    lut = np.zeros(8192, dtype=np.uint32)
    for code in range(8192):
        v, word = code, 0
        for q in range(8):
            v, dig = divmod(v, 3)
            word |= dig << (4 * q)
        lut[code] = word
    lutd = cp.asarray(lut)
    mod = cp.RawModule(code=SRC)
    kp, ku = mod.get_function("k_pack13"), mod.get_function("k_unpack13")
    sync = cp.cuda.Device().synchronize
    blk = 256
    grid = (nrows + blk - 1) // blk
    kp((grid,), (blk,), (Wt, O, np.int64(nrows)))
    ku((grid,), (blk,), (O, D, lutd, np.int64(nrows)))
    sync()
    # decode the same digits from the original rows in numpy and compare
    src = cp.asnumpy(Wt[:nrows * 7]).reshape(nrows, 7)
    mb = np.zeros(28, dtype=np.uint8)
    bad = 0
    for i in range(min(nrows, 20000)):
        mb[:] = np.frombuffer(src[i].tobytes(), dtype=np.uint8)
        exp = np.zeros(128, dtype=np.uint8)
        for p in range(24):
            c = int(mb[p])
            for q in range(5):
                exp[5 * p + q] = c % 3
                c //= 3
        for m in range(2):
            c = int(mb[24 + m])
            for q in range(4):
                exp[120 + 4 * m + q] = c % 3
                c //= 3
        got = cp.asnumpy(D[i * 128:(i + 1) * 128])
        if not np.array_equal(exp, got):
            bad += 1
    print("round-trip over %d row-groups: %s" % (min(nrows, 20000), "EXACT" if bad == 0 else "%d BAD" % bad))
    T = 20
    for _ in range(2):
        kp((grid,), (blk,), (Wt, O, np.int64(nrows)))
    sync(); t0 = time.perf_counter()
    kp((grid,), (blk,), (Wt, O, np.int64(nrows)))
    sync(); dt = time.perf_counter() - t0
    print("pack13 over the whole tensor: %.2f ms (one-time, at load)" % (dt * 1e3))


if __name__ == "__main__":
    main()
