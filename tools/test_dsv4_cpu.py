"""CPU int8 kernels for DeepSeek K160 vs the Python decoder (no weight dequantisation).

- dsv4_mv: direct integer dot on the stored IQ2_XXS/Q2_K/Q8_0 blocks, compared with
  qwen4exp_quant.decode @ the q8-dequantised activation (rel/cos) and timed;
- dsv4_mv_batch: 6 rows in one weight pass, each row compared with its own single-token
  result (bit-identical expectation) and timed vs 6 x dsv4_mv;
- dsv4_q8_rows: the C quantiser compared with the numpy q8 (bit-identical).

Run: python tools/test_dsv4_cpu.py
"""
import ctypes
import mmap
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

from kindi import qwen4exp_quant as Q
from kindi.gguf import GGUF

MODEL = os.environ.get("KINDI_DSV4_MODEL",
                       r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf")
DLL = os.environ.get("KINDI_DSV4_CPU_DLL", os.path.join(os.environ.get("TEMP", "."), "opencode", "dsv4_cpu.dll"))
SRC = os.path.join(ROOT, "kindi", "dsv4_cpu.c")
GCC = os.environ.get("KINDI_GCC", r"C:\Strawberry\c\bin\gcc.exe")
if not os.path.exists(DLL) or os.path.getmtime(SRC) > os.path.getmtime(DLL):
    subprocess.check_call([GCC, "-O3", "-march=native", "-fopenmp", "-shared", "-static-libgcc",
                           "-Wl,--export-all-symbols", "-o", DLL, SRC, "-I", os.path.join(ROOT, "kindi")])
os.add_dll_directory(r"C:\Strawberry\c\bin")
lib = ctypes.CDLL(DLL)
lib.dsv4_mv.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.dsv4_mv_batch.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                              ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.c_int, ctypes.c_void_p]
lib.dsv4_q8_rows.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                             ctypes.c_void_p, ctypes.c_void_p]
lib.dsv4_row_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
lib.dsv4_row_bytes.restype = ctypes.c_size_t


def q8(x):
    b = np.asarray(x, np.float32).reshape(-1, 32)
    amax = np.abs(b).max(1)
    dx = (amax / 127.0).astype(np.float32)
    q = np.rint(b / np.maximum(dx, 1e-30)[:, None]).astype(np.int32)
    q = np.clip(q, -127, 127).astype(np.int8)
    return q.reshape(-1), dx


def q8_c(x):
    x = np.ascontiguousarray(x, np.float32)
    ntok = x.shape[0]
    q = np.zeros(x.size, np.int8)
    s = np.zeros(ntok * (x.shape[1] // 32), np.float32)
    lib.dsv4_q8_rows(x.ctypes.data_as(ctypes.c_void_p), ntok, x.shape[1],
                     q.ctypes.data_as(ctypes.c_void_p), s.ctypes.data_as(ctypes.c_void_p))
    return q, s


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


g = GGUF(MODEL)
T = {n: (tuple(int(v) for v in ne), int(ty), int(off)) for n, ne, ty, off in g.tensors}
fh = open(MODEL, "rb")
mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
rng = np.random.default_rng(3)
E = int(os.environ.get("KINDI_DSV4_EXPERT", "136"))


def mat(name, e=0):
    ne, ty, off = T[name]
    rows, cols = int(ne[1]), int(ne[0])
    rb = Q.nbytes(ty, cols)
    b = g.data_start + off + rb * rows * e
    return mm[b:b + rb * rows], ty, rows, cols


def run(ty, raw, rows, cols, x, tag):
    xq, xs = q8(x)
    y = np.zeros(rows, np.float32)
    t0 = time.perf_counter()
    lib.dsv4_mv(ty, ctypes.c_char_p(raw), rows, cols, ptr(xq), ptr(xs), None, ptr(y))
    dt = time.perf_counter() - t0
    t1 = time.perf_counter()
    W = Q.decode(ty, raw, rows * cols).reshape(rows, cols).astype(np.float32)
    xd = (xq.astype(np.float32) * np.repeat(xs, 32))
    ref = W @ xd
    dt_ref = time.perf_counter() - t1
    rel = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
    cos = float(y @ ref / (np.linalg.norm(y) * np.linalg.norm(ref)))
    print("%-18s ty=%2d %4dx%-4d C %.4f s  python %.3f s  rel %.3e cos %.6f  maxabs %.3e"
          % (tag, ty, rows, cols, dt, dt_ref, rel, cos, np.abs(y - ref).max()),
          flush=True)
    return y


def batch(ty, raw, rows, cols, x6, tag):
    x6 = np.ascontiguousarray(x6, np.float32)
    xq, xs = q8(x6.reshape(-1))
    y = np.zeros(6 * rows, np.float32)
    t0 = time.perf_counter()
    lib.dsv4_mv_batch(ty, ctypes.c_char_p(raw), rows, cols, ptr(xq), ptr(xs), None, 6, ptr(y))
    dt = time.perf_counter() - t0
    y6 = y.reshape(6, rows)
    # each batch row vs the single-token call (same activation)
    maxd = 0.0
    t1 = time.perf_counter()
    for t in range(6):
        y1 = np.zeros(rows, np.float32)
        lib.dsv4_mv(ty, ctypes.c_char_p(raw), rows, cols,
                    ptr(xq[t * cols:(t + 1) * cols]), ptr(xs[t * cols // 32:(t + 1) * cols // 32]),
                    None, ptr(y1))
        maxd = max(maxd, float(np.abs(y1 - y6[t]).max()))
    tserial = time.perf_counter() - t1
    print("%-18s ty=%2d batch6 %.4f s  serial6 %.4f s  speedup %.2fx  maxdiff %.3e"
          % (tag, ty, dt, tserial, tserial / dt, maxd), flush=True)


dense = rng.standard_normal(4096).astype(np.float32) * 0.5
raw, ty, rows, cols = mat("blk.0.attn_q_a.weight")
qa = run(ty, raw, rows, cols, dense, "dense q_a")
for t in range(5):
    raw, ty, rows, cols = mat("blk.0.attn_q_a.weight")
    batch(ty, raw, rows, cols, rng.standard_normal((6, cols)).astype(np.float32) * 0.5, "dense q_a")

raw, ty, rows, cols = mat("blk.0.ffn_gate_exps.weight", E)
run(ty, raw, rows, cols, rng.standard_normal(cols).astype(np.float32) * 0.5, "gate expert %d" % E)
batch(ty, raw, rows, cols, rng.standard_normal((6, cols)).astype(np.float32) * 0.5, "gate expert %d" % E)
raw, ty, rows, cols = mat("blk.0.ffn_down_exps.weight", E)
run(ty, raw, rows, cols, rng.standard_normal(cols).astype(np.float32) * 0.5, "down expert %d" % E)
batch(ty, raw, rows, cols, rng.standard_normal((6, cols)).astype(np.float32) * 0.5, "down expert %d" % E)
raw, ty, rows, cols = mat("blk.0.ffn_up_exps.weight", E)
run(ty, raw, rows, cols, rng.standard_normal(cols).astype(np.float32) * 0.5, "up expert %d" % E)
batch(ty, raw, rows, cols, rng.standard_normal((6, cols)).astype(np.float32) * 0.5, "up expert %d" % E)

# q8 quantiser parity
x6 = rng.standard_normal((6, 4096)).astype(np.float32) * 0.5
qc, sc = q8_c(x6)
qn, sn = q8(x6.reshape(-1))
print("q8_rows: q identical %s  scale identical %s  maxdiff %d %.3e"
      % (np.array_equal(qc, qn), np.array_equal(sc, sn),
         int(np.abs(qc.astype(np.int32) - qn).max()), float(np.abs(sc - sn).max())))

mm.close(); fh.close()
