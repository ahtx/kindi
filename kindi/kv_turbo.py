"""KV cache codecs for the ternary/TP engines: turbo3 and rot4.

Reference implementation in `kindi/kv_turbo.c` (compiled on first use, like the
CPU expert library). The HIP kernels for the store and attention paths will be
checked against these functions, so the arithmetic lives in one place.

Formats
-------
f16      : 2 bytes x d                     (reference)
q8_0     : d + d/32*2 bytes                (what the TP engine runs now)
turbo3   : ceil(d/8)*3 + 4 bytes           (5.1x smaller than f16 at d=256)
rot4     : (d/32)*14 bytes                 (4.57x smaller than f16 at d=256)

Both formats are 3-bit Lloyd-Max over the same seeded block-diagonal Hadamard
rotation. turbo3 uses one sigma per head-dim vector; rot4 uses one RMS scale per
32-value block (finer granularity, 12 B/row more). rot4 is NOT Q4_0: Kraken-x
found the uniform 4-bit grid measured a lower MSE and still broke a model at the
second token, so model output -- not MSE -- is the quality gate.

Quality, from Kraken-x`s own logits-KL gate (scripts/kv_quality_gate.sh,
Qwen3.8-4B, KL of the final logits row against f16, where KL 0.01 ~ 1% ppl):

    int8   kl 2e-5 .. 7e-4      (near-exact)
    turbo3 kl 1.5e-3 .. 1.1e-2  (3-bit class)
    rot4   kl 8.8e-4 .. 1.8e-2  (3-bit class)

So 3-bit KV costs about 0.1-1.8% perplexity -- negligible. Judge a KV format by a
logits-KL gate, never by generated text (one flipped argmax rewrites everything)
and never by per-vector cosine: the attention softmax is robust to per-key noise
that looks large in a raw dot product.

Selftest (run `python -m kindi.kv_turbo`):

    d=256: turbo3 relMSE=0.0344 (100 B)  rot4 relMSE=0.0326 (112 B)  f16 512 B
           rotation orthogonality 2.6e-05
"""
import ctypes
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "kindi")
_lib = None


def lib():
    global _lib
    if _lib is not None:
        return _lib
    os.makedirs(_CACHE, exist_ok=True)
    ext = ".dll" if sys.platform == "win32" else ".so"
    so = os.path.join(_CACHE, "kv_turbo" + ext)
    src = os.path.join(HERE, "kv_turbo.c")
    if (not os.path.exists(so)) or os.path.getmtime(src) > os.path.getmtime(so):
        tmp = so + ".tmp"
        subprocess.check_call(["gcc", "-O3", "-shared", "-o", tmp, src, "-lm"])
        os.replace(tmp, so)
    h = ctypes.CDLL(so)
    for name in ("krk_turbo_quant_row", "krk_turbo_dequant_row"):
        f = getattr(h, name)
        f.argtypes = ([ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
                      if name.endswith("_quant_row") else [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p])
    h.krk_turbo_dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    h.krk_turbo_dot.restype = ctypes.c_float
    h.krk_rot4_dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    h.krk_rot4_dot.restype = ctypes.c_float
    h.krk_turbo_row_scale.argtypes = [ctypes.c_void_p, ctypes.c_int]
    h.krk_turbo_row_scale.restype = ctypes.c_float
    h.krk_turbo_rotate.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
    h.krk_turbo_unrotate.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
    h.krk_turbo_row_bytes.argtypes = [ctypes.c_int]; h.krk_turbo_row_bytes.restype = ctypes.c_int
    h.krk_rot4_row_bytes.argtypes = [ctypes.c_int]; h.krk_rot4_row_bytes.restype = ctypes.c_int
    h.krk_rot4ls_quant_row.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    h.krk_rot4_quant_row.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    h.krk_rot4_dequant_row.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    h.krk_t3_quant_row.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    h.krk_t3_dequant_row.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    h.krk_t3_dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    h.krk_t3_dot.restype = ctypes.c_float
    h.krk_t3_row_bytes.argtypes=[ctypes.c_int]; h.krk_t3_row_bytes.restype=ctypes.c_int
    h.krk_t2_quant_row.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_uint32,ctypes.c_void_p,ctypes.c_void_p]
    h.krk_t2_dequant_row.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
    h.krk_t2_dot.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]; h.krk_t2_dot.restype=ctypes.c_float
    h.krk_turbo_seed.argtypes = [ctypes.c_int, ctypes.c_int]; h.krk_turbo_seed.restype = ctypes.c_uint32
    _lib = h
    return h


def row_bytes(kv_format: str, d: int) -> int:
    """Bytes one (head, position) row takes in the given cache format."""
    f = (kv_format or "f16").lower()
    if f in ("f16", "fp16"):
        return 2 * d
    if f in ("q8_0", "int8", "q8"):
        return d + (d // 32) * 2
    if f == "turbo3":
        return ((d + 7) // 8) * 3 + 4
    if f in ("rot4", "rot4ls"):
        return (d // 32) * 14
    if f in ("t3", "ternary"):
        return (d + 4) // 5 + 4
    if f == "t2":
        return (d // 32) * 10
    raise ValueError("unknown KV format %r" % (kv_format,))


def seed(layer: int, kv_head: int) -> int:
    return int(lib().krk_turbo_seed(int(layer), int(kv_head)))


def quant_row(x: np.ndarray, layer: int, kv_head: int, kv_format: str = "turbo3") -> bytes:
    h = lib()
    x = np.ascontiguousarray(x, np.float32)
    d = x.size
    out = np.zeros(row_bytes(kv_format, d), np.uint8)
    scratch = np.empty(d, np.float32)
    s = seed(layer, kv_head)
    if kv_format == "turbo3":
        h.krk_turbo_quant_row(x.ctypes.data, d, s, out.ctypes.data, scratch.ctypes.data)
    elif kv_format == "rot4":
        h.krk_rot4_quant_row(x.ctypes.data, d, s, out.ctypes.data, scratch.ctypes.data)
    elif kv_format == "rot4ls":
        h.krk_rot4ls_quant_row(x.ctypes.data, d, s, out.ctypes.data, scratch.ctypes.data)
    elif kv_format in ("t3", "ternary"):
        h.krk_t3_quant_row(x.ctypes.data, d, s, out.ctypes.data, scratch.ctypes.data)
    elif kv_format == "t2":
        h.krk_t2_quant_row(x.ctypes.data, d, s, out.ctypes.data, scratch.ctypes.data)
    else:
        raise ValueError("quant_row supports turbo3 and rot4")
    return out.tobytes()


def dequant_row(row: bytes, d: int, layer: int, kv_head: int, kv_format: str = "turbo3") -> np.ndarray:
    h = lib()
    buf = np.frombuffer(row, np.uint8).copy()
    out = np.empty(d, np.float32)
    rot = np.empty(d, np.float32)
    if kv_format == "turbo3":
        h.krk_turbo_dequant_row(buf.ctypes.data, d, rot.ctypes.data)
    elif kv_format in ("rot4", "rot4ls"):
        h.krk_rot4_dequant_row(buf.ctypes.data, d, rot.ctypes.data)
    elif kv_format in ("t3", "ternary"):
        h.krk_t3_dequant_row(buf.ctypes.data, d, rot.ctypes.data)
    elif kv_format == "t2":
        h.krk_t2_dequant_row(buf.ctypes.data, d, rot.ctypes.data)
    else:
        raise ValueError("dequant_row supports turbo3, rot4 and t3")
    h.krk_turbo_unrotate(rot.ctypes.data, out.ctypes.data, d, seed(layer, kv_head))
    return out


def dot_row(q: "np.ndarray", row: bytes, d: int, layer: int, kv_head: int, kv_format: str = "turbo3") -> float:
    """Attention score of a query against a cache row, in the rotated basis.
    Rotate the query once per (layer, head), then reuse it for every row."""
    h = lib()
    qr = np.empty(d, np.float32)
    q = np.ascontiguousarray(q, np.float32)
    h.krk_turbo_rotate(q.ctypes.data, qr.ctypes.data, d, seed(layer, kv_head))
    buf = np.frombuffer(row, np.uint8).copy()
    fn = {"turbo3": h.krk_turbo_dot, "rot4": h.krk_rot4_dot, "rot4ls": h.krk_rot4_dot,
          "t2": h.krk_t2_dot}.get(kv_format, h.krk_t3_dot)
    return float(fn(qr.ctypes.data, buf.ctypes.data, d))


def selftest(d: int = 256, nvec: int = 200) -> dict:
    out = (ctypes.c_float * 5)()
    lib().krk_selftest(ctypes.c_int(d), ctypes.c_int(nvec), out)
    return {"d": d, "turbo3_rel_mse": out[0], "max_ip_rel_err": out[1],
            "rot4_rel_mse": out[2], "turbo3_bytes": int(out[3]), "rot4_bytes": int(out[4]),
            "f16_bytes": 2 * d}


if __name__ == "__main__":
    for d in (128, 256, 576):
        r = selftest(d)
        print("d=%(d)d  turbo3 relMSE=%(turbo3_rel_mse).4f  orthogonality=%(max_ip_rel_err).1e  "
              "rot4 relMSE=%(rot4_rel_mse).4f  bytes: turbo3=%(turbo3_bytes)d rot4=%(rot4_bytes)d "
              "f16=%(f16_bytes)d" % r)
