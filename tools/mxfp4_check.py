"""Validate the MXFP4 (ggml type 39) CPU decode added to kindi/qx_cpu.c.

Three things, in order of strength:

1. Build kindi/qx_cpu.c into a DLL with the pool/store symbols stubbed, so the
   REAL file is what runs (not a transcribed copy).
2. Decode real rows of a real MXFP4 tensor out of the GGUF with qx_dequant()
   and compare, bit for bit, against an independent numpy decode that follows
   llama.cpp's dequantize_row_mxfp4 line for line.
3. Report the value ranges so a mis-scaled exponent cannot pass as "close".

  python tools/mxfp4_check.py
"""
import ctypes
import mmap
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

MODEL = r"E:\Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf"
TMP = os.path.join(os.environ.get("TEMP", "."), "opencode")
os.makedirs(TMP, exist_ok=True)
OBJ = os.path.join(TMP, "qx_mxfp4.o")
DLL = os.path.join(TMP, "qx_mxfp4.dll")
STUB = os.path.join(TMP, "qx_stubs.c")
NM = r"C:\Strawberry\c\bin\nm.exe"


def build():
    subprocess.check_call(["gcc", "-O3", "-march=native", "-c",
                           os.path.join(HERE, "kindi", "qx_cpu.c"), "-o", OBJ])
    out = subprocess.check_output([NM, "-u", OBJ]).decode("utf-8", "replace")
    names = {}
    for line in out.splitlines():
        m = re.match(r"\s+U\s+(\w+)", line)
        if not m:
            continue
        n = m.group(1)
        # anything our own sibling files provide; libc and the MinGW import
        # thunks (__imp_*) are resolved by the runtime
        if n.startswith("__imp_") or n.startswith("_"):
            continue
        if n.split("_")[0] in ("moe", "xs", "fc", "qx", "ma", "mmap", "madvise"):
            names[n] = True
    with open(STUB, "w") as f:
        f.write("/* stubs so qx_dequant links without the pool/store */\n")
        for n in sorted(names):
            f.write("long %s(void) { return 0; }\n" % n)
    subprocess.check_call(["gcc", "-O3", "-march=native", "-static", "-shared", "-o", DLL, OBJ, STUB])
    return len(names)


def numpy_decode(raw, per_block=17, qk=32):
    """llama.cpp dequantize_row_mxfp4, transcribed: d = 2^(e-128), low nibbles are
    values 0..15, high nibbles are 16..31, table carries the sign."""
    import numpy as np
    kv = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.int8)
    nblk = len(raw) // per_block
    out = np.empty(nblk * qk, np.float32)
    for bi in range(nblk):
        b = raw[bi * per_block:(bi + 1) * per_block]
        e = np.uint8(b[0]).astype(np.int32)
        d = np.float32(np.ldexp(np.float32(1.0), int(e) - 128))
        qs = np.frombuffer(b[1:17], np.uint8)
        out[bi * qk + 0:bi * qk + 16] = kv[(qs & 0x0F)].astype(np.float32) * d
        out[bi * qk + 16:bi * qk + 32] = kv[(qs >> 4)].astype(np.float32) * d
    return out


def main():
    nstub = build()
    print("built %s (%d stubbed symbols)" % (DLL, nstub), flush=True)
    lib = ctypes.CDLL(DLL)
    lib.qx_dequant.restype = ctypes.c_int
    lib.qx_dequant.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]

    from kindi.gguf import GGUF
    g = GGUF(MODEL)
    name, ne, ty, off = next(t for t in g.tensors if t[2] == 39)
    print("tensor %s ne=%s type=%d" % (name, ne, ty), flush=True)
    cols = int(ne[0])
    rb = (cols // 32) * 17

    f = open(MODEL, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    base = g.data_start + off

    # rows spread across experts and layers of the same bank
    rows = [0, 1, 7, 12345 % int(ne[1] * (ne[2] if len(ne) > 2 else 1))]
    ok = True
    for r in rows:
        raw = mm[base + r * rb: base + (r + 1) * rb]
        ref = numpy_decode(raw)
        out = (ctypes.c_float * cols)()
        buf = ctypes.create_string_buffer(raw, len(raw))
        rc = lib.qx_dequant(39, ctypes.cast(buf, ctypes.c_void_p), cols, ctypes.cast(out, ctypes.c_void_p))
        got = list(out)
        import numpy as np
        gv = np.array(got, np.float32)
        same = np.array_equal(gv.view(np.uint32), ref.view(np.uint32))
        ok &= bool(same)
        print("row %-9d rc=%d  C==numpy: %s  min %.4f max %.4f"
              % (r, rc, same, float(ref.min()), float(ref.max())), flush=True)
    mm.close()
    f.close()

    # ---- the AVX2 decode path, through the dot kernel the engine calls ----
    # A one-hot int8 activation at position k makes qx_row_dot return 127 * value_k,
    # so all 32 decoded values of a real block are checked, not just the sum.
    import numpy as np
    lib.qx_row_dot.restype = None
    lib.qx_row_dot.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                               ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    f = open(MODEL, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    raw = mm[base:base + rb]
    ref = numpy_decode(raw)
    nblk = cols // 32
    worst = 0.0
    xq = (ctypes.c_int8 * cols)()
    xd = (ctypes.c_float * nblk)()
    for i in range(nblk):
        xd[i] = 1.0
    for k in range(cols):
        for i in range(cols):
            xq[i] = 0
        xq[k] = 127
        out = (ctypes.c_float * 1)()
        lib.qx_row_dot(39, ctypes.create_string_buffer(raw, len(raw)), cols, 1,
                       ctypes.cast(xq, ctypes.c_void_p), ctypes.cast(xd, ctypes.c_void_p),
                       ctypes.cast(out, ctypes.c_void_p))
        want = float(ref[k]) * 127.0
        d = abs(out[0] - want) / max(1e-6, abs(want))
        worst = max(worst, d)
        if d > 2e-6:
            print("  MISMATCH at %d: got %.9g want %.9g" % (k, out[0], want), flush=True)
            ok = False
    print("AVX2 path vs decode: %d values, worst relative %.2e" % (cols, worst), flush=True)
    mm.close()
    f.close()
    print("ALL PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
