"""Stress the Windows overlapped pread path the xstore uses.

N threads issue 1 MB reads at random offsets from the model file through
ReadFile + GetOverlappedResult, exactly like xstore's pread shim, and counts
zero-byte / failed completions.
"""
import ctypes
import ctypes.wintypes as wt
import random
import sys
import threading
import time

PATH = sys.argv[1]
NTHREAD = int(sys.argv[2]) if len(sys.argv) > 2 else 8
NREAD = int(sys.argv[3]) if len(sys.argv) > 3 else 400
CHUNK = 1 << 20

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.restype = ctypes.c_void_p
k32.CreateFileW.argtypes = [ctypes.c_wchar_p, wt.DWORD, wt.DWORD, ctypes.c_void_p,
                            wt.DWORD, wt.DWORD, ctypes.c_void_p]
k32.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.DWORD,
                         ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
k32.GetOverlappedResult.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.POINTER(wt.DWORD), wt.BOOL]

GENERIC_READ = 0x80000000
OPEN_EXISTING = 3
FILE_FLAG_OVERLAPPED = 0x40000000
ERROR_IO_PENDING = 997

size = __import__("os").path.getsize(PATH)
h = k32.CreateFileW(PATH, GENERIC_READ, 3, None, OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED, None)
if not h or h == ctypes.c_void_p(-1).value:
    raise SystemExit("CreateFileW failed %d" % ctypes.get_last_error())

buf = ctypes.create_string_buffer(CHUNK)
zero = [0] * NTHREAD
err = [0] * NTHREAD
done = [0] * NTHREAD


class OVERLAPPED(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                ("Offset", wt.DWORD), ("OffsetHigh", wt.DWORD),
                ("hEvent", ctypes.c_void_p)]


def worker(k):
    rnd = random.Random(k)
    for _ in range(NREAD):
        ov = OVERLAPPED()
        off = rnd.randrange(0, size - CHUNK) & ~4095
        ov.Offset = off & 0xFFFFFFFF
        ov.OffsetHigh = off >> 32
        n = wt.DWORD(0)
        if not k32.ReadFile(h, buf, CHUNK, ctypes.byref(n), ctypes.byref(ov)):
            e = ctypes.get_last_error()
            if e != ERROR_IO_PENDING:
                err[k] += 1
                continue
            if not k32.GetOverlappedResult(h, ctypes.byref(ov), ctypes.byref(n), True):
                err[k] += 1
                continue
        if n.value == 0:
            zero[k] += 1
        done[k] += 1


t0 = time.time()
ts = [threading.Thread(target=worker, args=(k,)) for k in range(NTHREAD)]
for t in ts:
    t.start()
for t in ts:
    t.join()
dt = time.time() - t0
tot = sum(done)
print("%d threads x %d reads: %.1f GB in %.1f s = %.2f GB/s"
      % (NTHREAD, NREAD, tot * CHUNK / 1e9, dt, tot * CHUNK / dt / 1e9))
print("zero-byte completions: %d   errors: %d" % (sum(zero), sum(err)))
