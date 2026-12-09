"""First step of the Inkling GPU backend: the grid tables and a row dot on the 6700 XT (hipRTC).

The CPU path's tables (kindi/inkling2_grids.h) must be usable inside a HIP kernel before any of the
MoE work moves to the card. This compiles a kernel that reads a grid entry from that header and dots
one row with the q8 activation, compares against the same arithmetic on the host, and prints the
device's answer. Everything later (the real expert kernels) builds on this.

Run: python hip_moe/test_ik_gpu.py [gguf]
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kindi_hip import install
install()
import torch
torch.ones(1, device="cuda")
import cupy as cp

HERE = os.path.dirname(os.path.abspath(__file__))
HEAD = os.path.join(ROOT, "kindi")

CU = r"""
#include "inkling2_grids.h"

/* one thread per row: IQ2_XXS row . q8 activation, 256-value superblocks (66 B each) */
extern "C" __global__ void k_ik_iq2xxs_row(const unsigned char* w, int rows, int cols,
                                           const signed char* xq, const float* xd, float* y) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const unsigned char* row = w + (long long)r * (long long)(cols / 256) * 66;
    float acc = 0.f;
    for (int bk = 0; bk < cols / 256; bk++) {
        const unsigned char* b = row + (long long)bk * 66;
        const float d = h2f_bits((unsigned short)(b[0] | (b[1] << 8)));
        for (int s = 0; s < 8; s++) {
            const unsigned char* q8 = b + 2 + 8 * s;
            unsigned int w32;
            __builtin_memcpy(&w32, q8 + 4, 4);
            const float sc = d * (0.5f + (float)((w32 >> 28) & 0xF)) * 0.25f;
            float part = 0.f;
            for (int g = 0; g < 4; g++) {
                const unsigned char sg = ikdeq_ksigns[(w32 >> (7 * g)) & 0x7F];
                const signed char* grid = ik_grid_iq2xxs + (long long)q8[g] * 8;
                for (int j = 0; j < 8; j++) {
                    const int v = grid[j] * (((sg >> j) & 1) ? -1 : 1);
                    part = __fmaf_rn((float)v, (float)xq[(long long)bk * 256 + s * 32 + g * 8 + j], part);
                }
            }
            acc = __fmaf_rn(sc * xd[(long long)bk * 8 + s], part, acc);
        }
    }
    y[r] = acc;
}
"""

# the CPU header defines h2f_bits only in moe_mv.cu; give the kernel its own
PRELUDE = r"""
static __device__ __forceinline__ float h2f_bits(unsigned short h) {
    unsigned int s = (unsigned int)(h & 0x8000u) << 16;
    unsigned int e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) {
        if (m == 0) return __int_as_float((int)s);
        int sh = 0;
        while ((m & 1024u) == 0) { m <<= 1; sh++; }
        m &= 1023u;
        return __int_as_float((int)(s | ((unsigned int)(113 - sh) << 23) | (m << 13)));
    }
    if (e == 31) return __int_as_float((int)(s | 0x7F800000u | (m << 13)));
    return __int_as_float((int)(s | ((e + 112) << 23) | (m << 13)));
}
"""


def main():
    from kindi.gguf import GGUF
    from kindi import qwen4exp_quant as Q
    P = os.environ.get("KINDI_MOE_MODEL", r"E:\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
    g = GGUF(P)
    data = open(P, "rb").read()
    name = "blk.3.ffn_gate_up_exps.weight"
    ne, ty, off = [x for x in g.tensors if x[0] == name][0][1], 16, [x for x in g.tensors if x[0] == name][0][3]
    cols = int(ne[0])
    rows = 4
    row_bytes = cols // 256 * 66
    raw = np.frombuffer(data[g.data_start + off: g.data_start + off + row_bytes * rows], dtype=np.uint8)
    rng = np.random.default_rng(0)
    xq = rng.integers(-127, 128, size=cols, dtype=np.int8)
    xd = np.abs(rng.standard_normal(cols // 32)).astype(np.float32) + 0.01
    mod = cp.RawModule(code=PRELUDE + CU, options=("-std=c++17", "-I" + HEAD))
    fn = mod.get_function("k_ik_iq2xxs_row")
    w_d = cp.asarray(raw)
    xq_d = cp.asarray(xq)
    xd_d = cp.asarray(xd)
    y_d = cp.zeros(rows, cp.float32)
    fn((rows,), (1,), (w_d, np.int32(rows), np.int32(cols), xq_d, xd_d, y_d))
    cp.cuda.runtime.deviceSynchronize()
    y = cp.asnumpy(y_d)
    # host reference: the verified decoder, same arithmetic
    print("device:", np.round(y, 5).tolist())
    # decode the rows on the host and dot them the same way
    ref = []
    for r in range(rows):
        from gguf import quants as GQ
        from gguf import GGMLQuantizationType as GT
        blocks = raw[r * row_bytes:(r + 1) * row_bytes].reshape(-1, 66)
        wv = np.asarray(GQ.dequantize(blocks, GT(16))).reshape(-1)
        acc = 0.0
        for bk in range(cols // 256):
            for s in range(8):
                acc += float(wv[bk * 256 + s * 32: bk * 256 + s * 32 + 32] @ xq[bk * 256 + s * 32: bk * 256 + s * 32 + 32].astype(np.float32)) * float(xd[bk * 8 + s])
        ref.append(acc)
    ref = np.array(ref, np.float32)
    print("host  :", np.round(ref, 5).tolist())
    rel = np.abs(y - ref) / (np.abs(ref) + 1e-9)
    print("max rel %.2e  (device grid tables + q8 dot)" % rel.max())
    return 0 if rel.max() < 1e-4 else 1


if __name__ == "__main__":
    sys.exit(main())

