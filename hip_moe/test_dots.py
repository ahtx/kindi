"""Which RDNA2 integer dot builtins exist on this toolchain (gfx1031, hipcc 7.16 / clang 23).

Measured: udot4, sdot4 and sudot4 compile and are correct; sudot8 does not compile.
Throughput (ternary work, 8-chain microbenchmarks): udot4 11.9, sdot4 7.8 T MAC/s.
Run: python hip_moe/test_dots.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from kindi_hip import install
install()
import cupy as cp

CASES = {
    "udot4": 'extern "C" __global__ void k(const int* a, const int* b, int* o){ o[0] = __builtin_amdgcn_udot4(a[0], b[0], 0, false); }',
    "sdot4": 'extern "C" __global__ void k(const int* a, const int* b, int* o){ o[0] = __builtin_amdgcn_sdot4(a[0], b[0], 0, false); }',
    "sudot4": 'extern "C" __global__ void k(const int* a, const int* b, int* o){ o[0] = __builtin_amdgcn_sudot4(true, a[0], true, b[0], 0, false); }',
    "sudot8": 'extern "C" __global__ void k(const int* a, const int* b, int* o){ o[0] = __builtin_amdgcn_sudot8(true, a[0], true, b[0], 0, false); }',
}


def main():
    props = cp.cuda.runtime.getDeviceProperties(0)
    print("device:", props["gcnArchName"].decode())
    for name, src in CASES.items():
        try:
            fn = cp.RawModule(code=src, options=("-std=c++17",)).get_function("k")
            a = cp.asarray(np.array([0x04030201], np.int32))       # int8 1,2,3,4
            b = cp.asarray(np.array([0x01010101], np.int32))       # int8 1,1,1,1
            o = cp.zeros(1, np.int32)
            fn((1,), (1,), (a, b, o))
            cp.cuda.runtime.deviceSynchronize()
            print("%-8s compiles  result=%d (expected 10)" % (name, int(o[0])))
        except Exception as ex:  # noqa: BLE001 - the point is which ones fail
            last = (str(ex).strip().splitlines() or [""])[-1]
            print("%-8s FAILS: %s" % (name, last[:140]))


if __name__ == "__main__":
    main()
