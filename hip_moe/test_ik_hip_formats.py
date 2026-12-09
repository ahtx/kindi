"""Verify the native HIP expert row dots for every format the IQ3_S model uses.

Each case takes a real row from the GGUF, dots it with a random q8 activation on the card, and
compares with gguf.quants' dequantisation on the host. Run: python hip_moe/test_ik_hip_formats.py
"""
import ctypes
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kindi_hip import install
install()
import cupy as cp

from kindi.inkling2 import IK_D, IK_FF, _BLK_PARAMS
from kindi.gguf import GGUF

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
GU_NAMES = {16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 21: "IQ3_S", 22: "IQ2_S"}
DN_NAMES = {20: "IQ4_NL", 42: "Q2_0"}


def main():
    from gguf import quants as GQ
    from gguf import GGMLQuantizationType as GT

    g = GGUF(P)
    tmap = {n: (ne, int(ty), int(off)) for n, ne, ty, off in g.tensors}
    data = open(P, "rb").read()
    base = g.data_start

    tabs = {}
    for k, name in (("g16", "IQ2_XXS"), ("g17", "IQ2_XS"), ("g18", "IQ3_XXS"),
                    ("g19", "IQ1_S"), ("g21", "IQ3_S"), ("g22", "IQ2_S")):
        c = getattr(GQ, name)
        c.init_grid()
        tabs[k] = cp.asarray(np.asarray(c.grid, np.float32).reshape(-1).astype(np.int8))
    tabs["ks"] = cp.asarray(np.frombuffer(GQ.IQ2_XXS.ksigns, np.uint8).copy())
    tabs["iq4nl"] = cp.asarray(np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                                         1, 13, 25, 38, 53, 69, 89, 113], np.int8))

    src = open(os.path.join(ROOT, "kindi", "inkling2_hip.cu"), encoding="utf-8").read()
    mod = cp.RawModule(code=src, options=("-std=c++17", "-O3"))
    rowdot = mod.get_function("k_ik_rowdot")

    rng = np.random.default_rng(0)
    ok = 0
    bad = 0
    for ty in (16, 17, 18, 19, 21, 22, 20, 42):
        is_dn = ty in DN_NAMES
        cols = IK_FF if is_dn else IK_D
        # a real layer whose gate/up or down tensor has this format
        want = "ffn_down_exps.weight" if is_dn else "ffn_gate_up_exps.weight"
        name = None
        for n, (ne, t, off) in tmap.items():
            if n.endswith(want) and t == ty:
                name = n
                break
        if name is None:
            print("type %d: no tensor" % ty)
            continue
        ne, _, off = tmap[name]
        bpe, per = _BLK_PARAMS[ty]
        rb = (cols // per) * bpe
        row = np.frombuffer(data[base + off: base + off + rb], np.uint8).copy()

        xq = rng.integers(-127, 128, size=cols, dtype=np.int8)
        xd = (np.abs(rng.standard_normal(cols // 32)) + 0.01).astype(np.float32)

        row_d = cp.asarray(row)
        xq_d, xd_d = cp.asarray(xq), cp.asarray(xd)
        y_d = cp.zeros(1, cp.float32)
        rowdot((1,), (1,), (row_d, np.int32(ty), np.int32(cols), xq_d, xd_d,
                           tabs["g16"], tabs["g17"], tabs["g18"], tabs["g19"],
                           tabs["g21"], tabs["g22"], tabs["iq4nl"], tabs["ks"], y_d))
        cp.cuda.runtime.deviceSynchronize()
        y = float(y_d.get()[0])

        if ty == 42:
            nb = cols // 64
            blocks = row.reshape(nb, 18)
            dd = blocks[:, :2].copy().view('<f2').astype(np.float32).reshape(nb)
            qq = blocks[:, 2:]
            keep = np.arange(4)
            vals = ((qq[:, :, None] >> (2 * keep)[None, None, :]) & 3).astype(np.int32) - 1
            w = (vals.reshape(nb, 64) * dd[:, None]).reshape(-1)
        else:
            w = np.asarray(GQ.dequantize(row.reshape(-1, bpe), GT(ty))).reshape(-1)
        xf = xq.astype(np.float32) * np.repeat(xd, 32)
        ref = float(w.astype(np.float64) @ xf.astype(np.float64))
        rel = abs(y - ref) / (abs(ref) + 1e-9)
        tag = "dn" if is_dn else "gu"
        print("type %2d %-7s %s %-42s rel %.3e %s" % (
            ty, GU_NAMES.get(ty) or DN_NAMES.get(ty), tag, name, rel, "OK" if rel < 2e-5 else "BAD"))
        if rel < 2e-5:
            ok += 1
        else:
            bad += 1
    print("%d/%d formats exact" % (ok, ok + bad))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
