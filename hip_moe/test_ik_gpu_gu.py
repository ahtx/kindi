"""Inkling MoE gate/up on the 6700 XT: the real kernel, verified against a host matvec.

One lane per row: an IQ3_XXS gate or up row is expanded from the file's own blocks (the grid tables
compiled in from kindi/inkling2_grids.h) and dotted with the token's q8 activation. Eight selected
experts per layer, as the router picks them, so this is the shape the MoE hook needs.

Run: python hip_moe/test_ik_gpu_gu.py
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kindi_hip import install
install()
import torch
torch.ones(1, device="cuda")
import cupy as cp

HEAD = os.path.join(ROOT, "kindi")
P = os.environ.get("KINDI_MOE_MODEL", r"E:\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
NE = 8
COLS = 2304
FD = 1152
RB = COLS // 256 * 98          # one IQ3_XXS row: 9 superblocks of 98 bytes

CU = r"""
static __device__ __forceinline__ float h2f(unsigned short h) {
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

static __device__ float row_dot(const unsigned char* row, int cols, const signed char* xq, const float* xd,
                                const signed char* grid_tab, const unsigned char* sign_tab) {
    float acc = 0.f;
    for (int bk = 0; bk < cols / 256; bk++) {
        const unsigned char* b = row + (long long)bk * 98;
        const float d = h2f((unsigned short)(b[0] | (b[1] << 8)));
        for (int s = 0; s < 8; s++) {
            unsigned int w;
            __builtin_memcpy(&w, b + 66 + 4 * s, 4);
            const float sc = d * (0.5f + (float)((w >> 28) & 0xF)) * 0.5f;
            float part = 0.f;
            for (int g = 0; g < 4; g++) {
                const unsigned char sg = sign_tab[(w >> (7 * g)) & 0x7F];
                for (int hh = 0; hh < 2; hh++) {
                    const int gi = b[2 + 8 * s + 2 * g + hh];
                    const signed char* grid = grid_tab + (long long)gi * 4;
                    for (int j = 0; j < 4; j++) {
                        const int vj = 8 * g + 4 * hh + j;
                        const int v = grid[j] * (((sg >> (vj & 7)) & 1) ? -1 : 1);
                        part = __fmaf_rn((float)v, (float)xq[(long long)bk * 256 + s * 32 + vj], part);
                    }
                }
            }
            acc = __fmaf_rn(sc * xd[(long long)bk * 8 + s], part, acc);
        }
    }
    return acc;
}

/* one lane per (pair, row): gate and up for the 8 selected experts */
extern "C" __global__ void k_ik_gu(const unsigned char* w, int npair, int fd, int cols,
                                   const int* pslot, const signed char* xq, const float* xd,
                                   float* yg, float* yu,
                                   const signed char* grid_tab, const unsigned char* sign_tab) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= npair * fd) return;
    const int p = idx / fd, r = idx % fd;
    const long long erb = (long long)2 * fd * (cols / 256 * 98);
    const unsigned char* base = w + (long long)pslot[p] * erb;
    yg[idx] = row_dot(base + (long long)r * (cols / 256 * 98), cols, xq, xd, grid_tab, sign_tab);
    yu[idx] = row_dot(base + (long long)(fd + r) * (cols / 256 * 98), cols, xq, xd, grid_tab, sign_tab);
}
"""


def build():
    return cp.RawModule(code=CU, options=("-std=c++17", "-O3", "-I" + HEAD))


def main():
    from gguf import quants as GQ
    from gguf import GGMLQuantizationType as GT
    from kindi.gguf import GGUF
    g = GGUF(P)
    data = open(P, "rb").read()
    cand = [t for t in g.tensors if t[0].endswith("ffn_gate_up_exps.weight") and int(t[2]) == 18]
    name, ne, ty, off = cand[0]
    layer = int(name.split(".")[1])
    print("layer %d  %s  cols %d  rows %d  (%.2f MB per expert)" % (
        layer, name, int(ne[0]), int(ne[1]) * 2, int(ne[0]) // 256 * 98 * int(ne[1]) * 2 / 1e6), flush=True)
    rng = np.random.default_rng(0)
    experts = rng.choice(128, NE, replace=False).astype(np.int32)
    xq = rng.integers(-127, 128, size=COLS, dtype=np.int8)
    xd = (np.abs(rng.standard_normal(COLS // 32)) + 0.01).astype(np.float32)
    xf = (xq.astype(np.float32) * np.repeat(xd, 32))          # the q8 activation, dequantized
    # pack the 8 experts' gate_up (2304 rows each) as the plan's resident set would
    packed = np.empty((NE, 2 * FD, RB), np.uint8)
    ref_g = np.empty((NE, FD), np.float32)
    ref_u = np.empty((NE, FD), np.float32)
    t0 = time.perf_counter()
    for i, e in enumerate(experts):
        blob = np.frombuffer(data[g.data_start + off: g.data_start + off + RB * 2 * FD], dtype=np.uint8)
        packed[i] = blob.reshape(2 * FD, RB)
        mat = np.asarray(GQ.dequantize(packed[i].reshape(-1, 98), GT(18)), dtype=np.float32).reshape(2 * FD, COLS)
        ref_g[i] = mat[:FD] @ xf
        ref_u[i] = mat[FD:] @ xf
    t_ref = time.perf_counter() - t0
    from gguf import quants as GQ2
    GQ2.IQ3_XXS.init_grid()
    grid_np = np.asarray(GQ2.IQ3_XXS.grid).reshape(GQ2.IQ3_XXS.grid_shape).astype(np.int8).reshape(-1)
    sign_np = np.frombuffer(GQ2.IQ2_XXS.ksigns, dtype=np.uint8)
    grid_d = cp.asarray(grid_np)
    sign_d = cp.asarray(sign_np)
    mod = build()
    fn = mod.get_function("k_ik_gu")
    w_d = cp.asarray(packed)
    ps_d = cp.asarray(np.arange(NE, dtype=np.int32))   # packed order, not the file expert id
    xq_d = cp.asarray(xq)
    xd_d = cp.asarray(xd)
    yg_d = cp.zeros(NE * FD, cp.float32)
    yu_d = cp.zeros(NE * FD, cp.float32)
    for _ in range(3):
        fn(((NE * FD + 127) // 128,), (128,), (w_d, np.int32(NE), np.int32(FD), np.int32(COLS),
                                              ps_d, xq_d, xd_d, yg_d, yu_d, grid_d, sign_d))
    cp.cuda.runtime.deviceSynchronize()
    t0 = time.perf_counter()
    N = 20
    for _ in range(N):
        fn(((NE * FD + 127) // 128,), (128,), (w_d, np.int32(NE), np.int32(FD), np.int32(COLS),
                                              ps_d, xq_d, xd_d, yg_d, yu_d, grid_d, sign_d))
    cp.cuda.runtime.deviceSynchronize()
    dt = (time.perf_counter() - t0) / N
    yg = cp.asnumpy(yg_d).reshape(NE, FD)
    yu = cp.asnumpy(yu_d).reshape(NE, FD)
    eg = np.abs(yg - ref_g).max() / (np.abs(ref_g).max() + 1e-9)
    eu = np.abs(yu - ref_u).max() / (np.abs(ref_u).max() + 1e-9)
    print("gate max rel %.3e   up max rel %.3e   (host matvec reference)" % (eg, eu), flush=True)
    print("device gu (8 experts, 2304 rows): %.1f us  -> %.1f ms/token over 24 layers" % (dt * 1e6, dt * 24e3), flush=True)
    print("host reference took %.1f s (numpy, once)" % t_ref, flush=True)
    return 0 if max(eg, eu) < 2e-3 else 1


if __name__ == "__main__":
    sys.exit(main())
