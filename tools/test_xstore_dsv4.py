"""DeepSeek K160 expert streaming test through kindi/xstore.c on Windows.

Builds xstore.dll, registers the 43 expert layers, acquires six experts of layer 0
(and prefetches layer 1), and compares every byte with the GGUF mapping. The RAM
budget is 0.3 GB, so the 48.7 GB expert set is never resident.

Run: python tools/test_xstore_dsv4.py
"""
import ctypes
import mmap
import os
import numpy as np
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kindi import qwen4exp_quant as Q
from kindi.gguf import GGUF

MODEL = os.environ.get("KINDI_DSV4_MODEL",
                       r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf")
DLL = os.environ.get("KINDI_XSTORE_DLL", os.path.join(os.environ.get("TEMP", "."), "xstore.dll"))
BUDGET = float(os.environ.get("KINDI_XS_GB", "0.3"))


def build():
    import subprocess
    gcc = r"C:\Strawberry\c\bin\gcc.exe"
    if os.path.exists(DLL) and os.path.getmtime(DLL) > os.path.getmtime(os.path.join(ROOT, "kindi", "xstore.c")):
        return
    cmd = [gcc, "-O3", "-std=c11", "-shared", "-static", "-static-libgcc",
           "-Wl,--export-all-symbols", "-o", DLL,
           os.path.join(ROOT, "kindi", "xstore.c"), "-I", os.path.join(ROOT, "kindi")]
    subprocess.check_call(cmd)


def main():
    build()
    lib = ctypes.CDLL(DLL)
    lib.xs_add_file.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_char_p]
    lib.xs_add_file.restype = ctypes.c_int
    lib.xs_add_layer.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                 ctypes.c_int64, ctypes.c_int64]
    lib.xs_add_layer.restype = ctypes.c_int
    lib.xs_start.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_long]
    lib.xs_start.restype = ctypes.c_int
    lib.xs_acquire.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                               ctypes.POINTER(ctypes.c_void_p)]
    lib.xs_acquire.restype = ctypes.c_int
    lib.xs_release.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.xs_prefetch.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.xs_stats.argtypes = [ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_double)]
    lib.xs_on.restype = ctypes.c_int
    lib.xs_resident.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.xs_resident.restype = ctypes.c_int

    g = GGUF(MODEL)
    T = {n: (tuple(int(x) for x in ne), int(ty), int(off)) for n, ne, ty, off in g.tensors}
    gate, up, down = T["blk.0.ffn_gate_exps.weight"], T["blk.0.ffn_up_exps.weight"], T["blk.0.ffn_down_exps.weight"]
    n_exp = gate[0][2]
    cols, rows = gate[0][0], gate[0][1]
    gb = Q.nbytes(gate[1], cols) * rows
    db = Q.nbytes(down[1], down[0][0]) * down[0][1]
    print("model %s" % os.path.basename(MODEL))
    print("experts %d  gate/up %d B  down %d B  per expert %.2f MB" % (
        n_exp, gb, db, (2 * gb + db) / 1e6), flush=True)

    size = os.path.getsize(MODEL)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    k32.CreateFileMappingW.restype = ctypes.c_void_p
    k32.CreateFileMappingW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                                       ctypes.c_uint32, ctypes.c_uint32, ctypes.c_wchar_p]
    k32.MapViewOfFile.restype = ctypes.c_void_p
    k32.MapViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                  ctypes.c_uint32, ctypes.c_size_t]
    hf = k32.CreateFileW(MODEL, 0x80000000, 1, None, 3, 0x80, None)
    hm = k32.CreateFileMappingW(hf, None, 2, 0, 0, None)
    base = k32.MapViewOfFile(hm, 4, 0, 0, 0)
    if not base:
        raise OSError("MapViewOfFile failed: %d" % ctypes.get_last_error())
    print("mapped base %#x size %.2f GB (read-only, lazy)" % (base, size / 1e9), flush=True)
    assert lib.xs_add_file(ctypes.c_void_p(base), size, MODEL.encode()) == 0
    for l in range(43):
        p = "blk.%d.ffn_%s_exps.weight"
        a = g.data_start + T[p % (l, "gate")][2]
        b = g.data_start + T[p % (l, "up")][2]
        c = g.data_start + T[p % (l, "down")][2]
        assert lib.xs_add_layer(n_exp, ctypes.c_void_p(base + a), ctypes.c_void_p(base + b),
                                ctypes.c_void_p(base + c), gb, db) == l
    r = lib.xs_start(BUDGET * 1e9, 8, 1 << 20)
    print("xs_start budget %.2f GB -> %d, on=%d" % (BUDGET, r, lib.xs_on()), flush=True)

    ids = (ctypes.c_int * 6)(5, 17, 42, 77, 120, 159)
    ptrs = (ctypes.c_void_p * 18)()
    t0 = time.time()
    miss = lib.xs_acquire(0, 6, ids, ctypes.cast(ptrs, ctypes.POINTER(ctypes.c_void_p)))
    dt = time.time() - t0
    print("acquire layer 0: miss %d, %.3f s, %.1f MB/s" % (
        miss, dt, 6 * (2 * gb + db) / dt / 1e6), flush=True)
    ok = True
    for i in range(6):
        e = ids[i]
        for m, (t, ln) in enumerate(((gate, gb), (up, gb), (down, db))):
            got = ctypes.string_at(ptrs[i * 3 + m], ln)
            want = ctypes.string_at(base + g.data_start + t[2] + e * ln, ln)
            if got != want:
                ok = False
                print("MISMATCH expert %d matrix %d" % (e, m), flush=True)
    print("byte-identical: %s" % ok, flush=True)
    lib.xs_release(0, 6, ids)

    t0 = time.time()
    miss2 = lib.xs_acquire(0, 6, ids, ctypes.cast(ptrs, ctypes.POINTER(ctypes.c_void_p)))
    print("acquire again: miss %d (cache hit), %.4f s" % (miss2, time.time() - t0), flush=True)
    lib.xs_release(0, 6, ids)

    pf = lib.xs_prefetch(1, 6, ids)
    print("prefetch layer 1: %d reads" % pf, flush=True)
    t0 = time.time()
    miss3 = lib.xs_acquire(1, 6, ids, ctypes.cast(ptrs, ctypes.POINTER(ctypes.c_void_p)))
    print("acquire layer 1 after prefetch: miss %d, %.3f s" % (miss3, time.time() - t0), flush=True)
    lib.xs_release(1, 6, ids)

    st = (ctypes.c_longlong * 16)(); sec = (ctypes.c_double * 2)()
    lib.xs_stats(st, sec)
    print("stats: acquires %d hits %d misses %d experts_read %d bytes %.1f MB slots %d resident %d"
          % (st[0], st[1], st[3], st[9], st[11] / 1e6, st[13], st[15]), flush=True)
    print("wait %.3f s read %.3f s" % (sec[0], sec[1]), flush=True)

    if os.environ.get("KINDI_XS_ALL"):
        rng = np.random.default_rng(int(os.environ.get("KINDI_XS_SEED", "7")))
        for p in range(int(os.environ.get("KINDI_XS_PASSES", "2"))):
            t0 = time.time(); miss = 0
            for l in range(43):
                e6 = rng.choice(n_exp, 6, replace=False).astype(np.int32)
                idl = (ctypes.c_int * 6)(*[int(x) for x in e6])
                ptr = (ctypes.c_void_p * 18)()
                miss += lib.xs_acquire(l, 6, idl, ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p)))
                lib.xs_release(l, 6, idl)
            st = (ctypes.c_longlong * 16)(); sec = (ctypes.c_double * 2)()
            lib.xs_stats(st, sec)
            print("pass %d: miss %d in %.3f s, bytes %.1f MB, resident %d slots %d fallbacks %d rfail %d"
                  % (p + 1, miss, time.time() - t0, st[11] / 1e6, st[15], st[13], st[5], st[10]), flush=True)
    k32.UnmapViewOfFile(ctypes.c_void_p(base)); k32.CloseHandle(ctypes.c_void_p(hm)); k32.CloseHandle(ctypes.c_void_p(hf))


if __name__ == "__main__":
    main()
