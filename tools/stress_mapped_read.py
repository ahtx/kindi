"""Does keeping the model file mapped slow/break concurrent overlapped reads?

Runs N threads of 1 MB ReadFile on an overlapped handle, with the same file
optionally mapped in the process (what the xstore does), and counts zero-byte
completions - the failure mode seen inside the engine.
"""
import ctypes
import ctypes.wintypes as wt
import os
import random
import sys
import threading
import time

PATH, NTH, NR, MAP = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
CH = 1 << 20
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.restype = ctypes.c_void_p
k32.CreateFileW.argtypes = [ctypes.c_wchar_p, wt.DWORD, wt.DWORD, ctypes.c_void_p,
                            wt.DWORD, wt.DWORD, ctypes.c_void_p]
k32.CreateFileMappingW.restype = ctypes.c_void_p
k32.CreateFileMappingW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.DWORD, wt.DWORD,
                                   wt.DWORD, ctypes.c_wchar_p]
k32.MapViewOfFile.restype = ctypes.c_void_p
k32.MapViewOfFile.argtypes = [ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.DWORD, ctypes.c_size_t]
k32.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.DWORD,
                         ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
k32.GetOverlappedResult.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.POINTER(wt.DWORD), wt.BOOL]

size = os.path.getsize(PATH)
hf = k32.CreateFileW(PATH, 0x80000000, 3, None, 3, 0x80, None)
hm = k32.CreateFileMappingW(hf, None, 2, 0, 0, None)
if MAP:
    mv = k32.MapViewOfFile(hm, 4, 0, 0, 0)
    print("mapped %d GB at %#x" % (size >> 30, mv or 0))
h = k32.CreateFileW(PATH, 0x80000000, 3, None, 3, 0x40000000, None)


class OV(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                ("Offset", wt.DWORD), ("OffsetHigh", wt.DWORD), ("hEvent", ctypes.c_void_p)]


bufs = [ctypes.create_string_buffer(CH) for _ in range(NTH)]
zero = [0] * NTH
err = [0] * NTH
done = [0] * NTH


def worker(k):
    rnd = random.Random(k)
    b = bufs[k]
    for _ in range(NR):
        ov = OV()
        off = rnd.randrange(0, size - CH) & ~4095
        ov.Offset = off & 0xFFFFFFFF
        ov.OffsetHigh = off >> 32
        n = wt.DWORD(0)
        if not k32.ReadFile(h, b, CH, ctypes.byref(n), ctypes.byref(ov)):
            e = ctypes.get_last_error()
            if e != 997 or not k32.GetOverlappedResult(h, ctypes.byref(ov), ctypes.byref(n), True):
                err[k] += 1
                continue
        if n.value == 0:
            zero[k] += 1
        done[k] += 1


t0 = time.time()
ts = [threading.Thread(target=worker, args=(k,)) for k in range(NTH)]
for t in ts:
    t.start()
for t in ts:
    t.join()
dt = time.time() - t0
tot = sum(done)
print("map=%d threads=%d: %.2f GB/s, zero=%d err=%d" % (MAP, NTH, tot * CH / dt / 1e9, sum(zero), sum(err)))
