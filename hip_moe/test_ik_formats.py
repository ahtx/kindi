"""Verify the Inkling engine's C row decoder against gguf.quants.dequantize on real file blocks.

For every GGML type the shipped Inkling GGUFs use, this takes actual rows of actual tensors out of the
file, decodes them with tools/ik_deq_test.c (which includes kindi/inkling2_deq.h) and with the installed
gguf package (llama.cpp's own numpy decoder), and compares value for value. Q2_0 is not implemented by
gguf, so it is checked against the formula of ggml's dequantize_row_q2_0 instead.

Run: python hip_moe/test_ik_formats.py [gguf]
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
from gguf import quants as GQ
from gguf import GGMLQuantizationType as GT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kindi.gguf import GGUF  # noqa: E402

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ.get("TEMP", tempfile.gettempdir()), "ik_deq")
EXE = os.path.join(TMP, "ik_deq_test.exe")

NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 39: "MXFP4", 40: "NVFP4",
         16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
         22: "IQ2_S", 23: "IQ4_XS", 30: "BF16", 42: "Q2_0"}
# (values per block, bytes per block)
BLK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 39: (32, 17), 40: (64, 36),
       16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
       22: (256, 82), 23: (256, 136), 30: (1, 2), 42: (64, 18)}


def build():
    os.makedirs(TMP, exist_ok=True)
    cmd = ["gcc", "-O2", "-std=c99", os.path.join(ROOT, "tools", "ik_deq_test.c"), "-o", EXE, "-lm"]
    subprocess.check_call(cmd)


def q2_0_decode(raw):
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = a[:, 0:2].copy().view(np.float16).astype(np.float32)
    qs = a[:, 2:18]
    q = np.stack([(qs >> (2 * k)) & 3 for k in range(4)], axis=2).reshape(-1, 64).astype(np.float32)
    return (d * (q - 1.0)).reshape(-1)


def main():
    build()
    g = GGUF(P)
    by_ty = {}
    for name, ne, ty, off in g.tensors:
        elems = int(np.prod(ne))
        by_ty.setdefault(int(ty), []).append((name, elems, int(ne[0]), int(off)))
    print("%s: %d tensors, types %s" % (os.path.basename(P), len(g.tensors),
                                        {NAMES.get(t, t): len(v) for t, v in sorted(by_ty.items())}))
    mm = open(P, "rb")
    mmm = np.memmap(P, dtype=np.uint8, mode="r")
    bad_types = []
    for ty in sorted(by_ty):
        if ty not in BLK:
            bad_types.append(ty)
            continue
        per, bpb = BLK[ty]
        name, elems, cols, off = by_ty[ty][0]
        if cols % per:
            print("  %-7s %-40s cols %d not a multiple of %d - skipped" % (NAMES[ty], name, cols, per))
            continue
        rb = cols // per * bpb
        nrows = min(4, elems // cols)
        raw = mmm[g.data_start + off: g.data_start + off + rb * nrows]
        inpf = os.path.join(TMP, "in.bin")
        outpf = os.path.join(TMP, "out.bin")
        with open(inpf, "wb") as f:
            f.write(raw.tobytes())
        r = subprocess.run([EXE, str(ty), str(cols), inpf, outpf], capture_output=True, text=True)
        if r.returncode != 0:
            print("  %-7s C decoder FAILED: %s" % (NAMES.get(ty, ty), (r.stderr or r.stdout).strip()))
            continue
        mine = np.fromfile(outpf, dtype=np.float32)
        if ty == 42:
            ref = q2_0_decode(raw.tobytes())
            src = "ggml q2_0 formula"
        else:
            blocks = np.frombuffer(raw.tobytes(), dtype=np.uint8).reshape(nrows, rb)
            ref = GQ.dequantize(blocks, GT(ty)).reshape(-1)
            src = "gguf.quants"
        n = min(mine.size, ref.size)
        diff = np.abs(mine[:n] - ref[:n])
        denom = np.maximum(np.abs(ref[:n]), 1e-6)
        rel = float((diff / denom).max()) if n else 0.0
        absd = float(diff.max()) if n else 0.0
        scale = float(np.abs(ref[:n]).max()) if n else 0.0
        verdict = "OK" if (absd <= 2e-3 * max(scale, 1e-3) or rel <= 1e-3) else "MISMATCH"
        print("  %-7s %-44s rows %d values %6d  max|d| %.3e  max rel %.2e  |ref|max %.3f  %s  (%s)"
              % (NAMES[ty], name[:44], nrows, n, absd, rel, scale, verdict, src))
    if bad_types:
        print("types with no reference: %s" % [NAMES.get(t, t) for t in bad_types])


if __name__ == "__main__":
    main()
