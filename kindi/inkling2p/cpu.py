"""Host-tier NVFP4 experts on the CPU, overlapped with the decode graph's GPU GEMVs.

cpu.c is built on first use with gcc (-O3 -march=native -fopenmp) into
KINDI_CPU_CACHE (default ~/.cache/kindi), as kindi/cpu.py builds kcpu.c.

Per decode visit, after slot_lookup has staged or kept each pick, the GPU's cpu_assign
kernel moves up to ``cap`` picks that are still host-tier (strays below the promotion
threshold, or picks left on the host arena because every slot was claimed) to the CPU:
it writes their keys/weights and the fp16 input into a mapped VisitBuffer and masks them
(id -1) out of the GPU GEMVs. A host-function node on a side stream (cuLaunchHostFunc,
graph-capturable) runs cpu_visit over that buffer while the main stream computes the
card-resident picks; the main stream then joins and adds the buffer's y.
"""
import ctypes
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAXP = 16
_HDR = 8 + 8 * MAXP + 4 * MAXP          # visit_buf: n, pad, key[16], w[16]
_LIB = None


def lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    src = os.path.join(HERE, "cpu.c")
    cache = os.environ.get("KINDI_CPU_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "kindi")
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, "libinkling2p_cpu.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        if os.system("gcc -O3 -march=native -fopenmp -fno-math-errno -shared -fPIC -o %s %s -lm" % (so, src)):
            raise RuntimeError("kindi: could not build %s (needs gcc with OpenMP and AVX2)" % so)
    L = ctypes.CDLL(so)
    P, f, i = ctypes.c_void_p, ctypes.c_float, ctypes.c_int
    L.expert_nvfp4.argtypes = [P, P, f, f, i, i, P, f, f, f, P, P]
    L.cpu_init.argtypes = [P, P, P, P, P, i, i, f, f, P, P]
    L.cpu_stats.argtypes = [P]
    _LIB = L
    return L


def experts(L, items, wts, x16, n_embd, ff, gcap, ucap):
    """sum_i w_i * expert_i(x) for plane-layout (gu, dn, alpha_gu, alpha_dn) items"""
    x = np.ascontiguousarray(x16, np.float16).astype(np.float32)
    y = np.zeros(n_embd, np.float32)
    scr = np.zeros(3 * ff + n_embd, np.float32)
    for (gu, dn, ag, ad), w in zip(items, wts):
        gu, dn = np.ascontiguousarray(gu, np.uint8), np.ascontiguousarray(dn, np.uint8)
        L.expert_nvfp4(gu.ctypes.data, dn.ctypes.data, float(ag), float(ad), n_embd, ff, x.ctypes.data,
                       float(gcap), float(ucap), float(w), y.ctypes.data, scr.ctypes.data)
    return y


def expert(L, gu, dn, a_gu, a_dn, x16, n_embd, ff, gcap, ucap, w=1.0):
    return experts(L, [(gu, dn, a_gu, a_dn)], [w], x16, n_embd, ff, gcap, ucap)


class VisitBuffer:
    """Mapped host memory for one visit's CPU picks (layout = visit_buf in the C file).

    The GPU writes n/keys/weights/x16 (cpu_assign) and reads y; the host function reads
    and writes it in between. UVA: the device address equals the host address."""

    def __init__(self, n_embd):
        import cupy as cp
        self.n_embd = n_embd
        self.y_off = (_HDR + 2 * n_embd + 15) & ~15
        self.nbytes = self.y_off + 4 * n_embd
        self.mem = cp.cuda.alloc_pinned_memory(self.nbytes)      # cudaHostAllocPortable|Mapped
        self.host = np.frombuffer(self.mem, np.uint8, self.nbytes)
        self.host[:] = 0
        self.ptr = self.host.ctypes.data
        self.dev_ptr = self.ptr
        mem = cp.cuda.UnownedMemory(self.ptr + self.y_off, 4 * n_embd, self)
        self.y_dev = cp.ndarray((n_embd,), cp.float32, cp.cuda.MemoryPointer(mem, 0))

    @property
    def n(self):
        return int(self.host[:4].view(np.int32)[0])

    @property
    def keys(self):
        return self.host[8:8 + 8 * self.n].view(np.int64)

    @property
    def w(self):
        return self.host[8 + 8 * MAXP: 8 + 8 * MAXP + 4 * self.n].view(np.float32)

    @property
    def x16(self):
        return self.host[_HDR:_HDR + 2 * self.n_embd].view(np.float16)

    @property
    def y(self):
        return self.host[self.y_off:self.y_off + 4 * self.n_embd].view(np.float32)


class CpuExperts:
    """Engine-side state: host copies of the pristine tables, the C context, one mapped
    VisitBuffer (stream order serializes visits: the next visit's cpu_assign runs on the
    main stream only after it has joined the previous host function) and a side stream."""

    def __init__(self, host_arena, tbl0_gu, tbl0_dn, alpha_gu, alpha_dn, n_embd, ff, gcap, ucap, cap):
        import cupy as cp
        self.cp, self.cap, self.n_embd = cp, int(cap), n_embd
        self.L = lib()
        self._keep = [np.ascontiguousarray(a) for a in (tbl0_gu, tbl0_dn)]
        self._keep += [np.ascontiguousarray(a, np.float32) for a in (alpha_gu, alpha_dn)]
        self.x = np.zeros(n_embd, np.float32)
        self.scr = np.zeros(3 * ff + n_embd, np.float32)
        t0g, t0d, ag, ad = self._keep
        self.L.cpu_init(host_arena, t0g.ctypes.data, t0d.ctypes.data, ag.ctypes.data, ad.ctypes.data,
                        n_embd, ff, float(gcap), float(ucap), self.x.ctypes.data, self.scr.ctypes.data)
        self.buf = VisitBuffer(n_embd)
        self.side = cp.cuda.Stream(non_blocking=True)
        self._cu = ctypes.CDLL("libcuda.so.1")
        self._fn = ctypes.cast(self.L.cpu_visit, ctypes.c_void_p)

    def launch(self, main):
        """fork the side stream from `main`, enqueue cpu_visit, return the join event"""
        cp = self.cp
        e1 = cp.cuda.Event(disable_timing=True)
        e2 = cp.cuda.Event(disable_timing=True)
        e1.record(main)
        self.side.wait_event(e1)
        rc = self._cu.cuLaunchHostFunc(ctypes.c_void_p(self.side.ptr), self._fn, ctypes.c_void_p(self.buf.ptr))
        if rc != 0:
            raise RuntimeError("cuLaunchHostFunc failed: %d" % rc)
        e2.record(self.side)
        return e2

    def stats(self):
        out = (ctypes.c_longlong * 2)()
        self.L.cpu_stats(out)
        return {"visits": int(out[0]), "cpu_experts": int(out[1])}
