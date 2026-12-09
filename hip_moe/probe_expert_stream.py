"""Measure the 122B expert upload: mmap->cp.asarray vs double-buffered pinned staging + async H2D.

Run: python hip_moe/probe_expert_stream.py
"""
import ctypes
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from kindi_hip import install
install()
import cupy as cp

from kindi_hip.rocm import get_runtime, HIP_MEMCPY_HOST_TO_DEVICE
from kindi.qwen35moe_ref import Model
from kindi import qwen4exp_quant as Q

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Ornith-1.5-122B-Q4_K_M-UNCENSORED.gguf")
CH = int(os.environ.get("KINDI_STAGE_MB", "64")) << 20

LAYER = int(os.environ.get("KINDI_LAYER", "40"))
m = Model(P)
mm, base, ne, ty = m.w.t["blk.%d.ffn_gate_exps.weight" % LAYER]
eb = Q.nbytes(ty, int(ne[0])) * int(ne[1])
n = eb * 256
print("expert bytes %d, layer %d gate set %.2f GB" % (eb, LAYER, n / 1e9))

t0 = time.perf_counter()
d = cp.asarray(np.frombuffer(mm, np.uint8, n, base))
cp.cuda.runtime.deviceSynchronize()
dt = time.perf_counter() - t0
print("pageable cp.asarray: %.2f s %.2f GB/s" % (dt, n / 1e9 / dt))
del d
cp.get_default_memory_pool().free_all_blocks()

rt = get_runtime(); hip = rt.hip
dst = cp.zeros(n, np.uint8)
st = cp.cuda.Stream()   # blocking flag only: async H2D is dropped on HIP non-blocking streams
pin = [cp.cuda.alloc_pinned_memory(CH) for _ in range(2)]
ev = [cp.cuda.Event(), cp.cuda.Event()]
dptr = int(dst.data.ptr)
t0 = time.perf_counter()
for i, off in enumerate(range(0, n, CH)):
    k = min(CH, n - off)
    if i >= 2:
        ev[i & 1].synchronize()
    src = np.frombuffer(mm, np.uint8, k, base + off)
    ctypes.memmove(pin[i & 1].ptr, src.ctypes.data, k)
    rt.check(hip.hipMemcpyAsync(ctypes.c_void_p(dptr + off), ctypes.c_void_p(pin[i & 1].ptr),
                                ctypes.c_size_t(k), HIP_MEMCPY_HOST_TO_DEVICE, ctypes.c_void_p(st.ptr)),
             "hipMemcpyAsync")
    ev[i & 1].record(st)
st.synchronize()
dt = time.perf_counter() - t0
print("pinned 2x async:    %.2f s %.2f GB/s" % (dt, n / 1e9 / dt))

# verify the first and last staged chunks byte-for-byte
for off in (0, n - CH):
    k = min(CH, n - off)
    got = cp.asnumpy(dst[off:off + k]).tobytes()
    want = bytes(mm[base + off:base + off + k])
    print("chunk at %d: %s" % (off, "OK" if got == want else "MISMATCH"))
