"""Sequential read throughput into pinned memory: buffered ReadFile vs FILE_FLAG_NO_BUFFERING."""
import ctypes
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kindi_hip import install
install()
import cupy as cp
from kindi.qwen35moe_ref import Model

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Ornith-1.5-122B-Q4_K_M-UNCENSORED.gguf")
GB = int(os.environ.get("KINDI_READ_GB", "2"))
CH = 64 << 20
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
k32.CreateFileW.restype = ctypes.c_void_p
k32.SetFilePointerEx.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_uint32]
k32.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                         ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, FILE_BEGIN = 0x80000000, 1, 3, 0
SEQ, NOBUF = 0x08000000, 0x20000000

m = Model(P)
mm, base, ne, ty = m.w.t["blk.40.ffn_gate_exps.weight"]
n = GB * 1_000_000_000
start = base & ~4095
shift = base - start
pin = cp.cuda.alloc_pinned_memory(CH + 8192)


def open_read(flags):
    h = k32.CreateFileW(P, GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, flags, None)
    if not h:
        raise OSError("CreateFileW flags %x failed %d" % (flags, ctypes.get_last_error()))
    return h


def read(h, off, size, ptr):
    k32.SetFilePointerEx(ctypes.c_void_p(h), off, None, FILE_BEGIN)
    got = ctypes.c_uint32(0)
    if not k32.ReadFile(ctypes.c_void_p(h), ctypes.c_void_p(ptr), size, ctypes.byref(got), None):
        raise OSError("ReadFile %d/%d failed %d" % (off, size, ctypes.get_last_error()))
    return got.value


def run(tag, flags, threads=1):
    hs = [open_read(flags) for _ in range(threads)]
    pins = [cp.cuda.alloc_pinned_memory(CH + 8192) for _ in range(threads)]
    per = n // threads
    out = [0] * threads
    err = []

    def work(i):
        try:
            got = 0
            while got < per:
                size = min(CH, per - got)
                # direct I/O: align the offset down and the size up to 4 KiB
                off = start + i * per + got
                aoff = off & ~4095
                delta = off - aoff
                rsize = ((size + delta + 4095) // 4096) * 4096
                read(hs[i], aoff, rsize, pins[i].ptr)
                got += size
            out[i] = got
        except BaseException as e:  # noqa: BLE001
            err.append(e)

    t0 = time.perf_counter()
    ts = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    dt = time.perf_counter() - t0
    if err:
        raise err[0]
    print("%-28s %d thread(s): %.2f GB in %.2f s = %.2f GB/s" % (tag, threads, sum(out) / 1e9, dt,
                                                                 sum(out) / 1e9 / dt))
    for h in hs:
        k32.CloseHandle(ctypes.c_void_p(h))


os.system("")  # flush
run("buffered", SEQ)
run("direct", SEQ | NOBUF)
run("buffered", SEQ, 2)
run("direct", SEQ | NOBUF, 2)
