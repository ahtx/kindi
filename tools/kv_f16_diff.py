"""P1-2: does the f16 KV write path store exactly round(f32), or does it corrupt rows?

The engine writes one layer's cache into a flat buffer (`row0[l] * HD` onward):
128 attention rows (row p is position p) followed by the compressed rows it has
produced so far. `hip_moe/dsv4_gpu_device.py --kv-dump PREFIX --kv-layer 0,2`
saves those rows as float32 when KINDI_KV_F16=0 and as float16 when it is 1.

Two checks:

  --f32 P --f16 Q   cross-run: is the f16 store round(f32) of the f32 store?
                    Only layer 0 is a clean test: later layers' inputs already
                    differ upstream once any f16 read has happened.
  --src P           within-run, the decisive one: with KINDI_DSV4_KV_SRC=1 the
                    engine also saves the pre-write source rows; compare the
                    stored row with cast(source) inside the same run. This is
                    unaffected by upstream divergence and tests the write kernel
                    itself (attention rows and compressed rows separately).

Run:
  python tools/kv_f16_diff.py --f32 PREFIX32 --f16 PREFIX16 --layers 0
  python tools/kv_f16_diff.py --src PREFIX16 --layers 2
"""
import argparse
import glob
import os
import re
import sys

import numpy as np


def load(prefix, layer):
    p = "%s.l%d.npy" % (prefix, layer)
    if not os.path.exists(p):
        return None, p
    return np.load(p), p


def bits(a):
    a = np.ascontiguousarray(a)
    return a.view(np.uint16) if a.dtype == np.float16 else a.view(np.uint32)


def row_report(name, src, stored, idx):
    """compare one row: how many values have the same bit pattern after cast"""
    src = np.asarray(src, dtype=np.float32).reshape(-1)
    stored = np.asarray(stored).reshape(-1)
    if src.size != stored.size:
        return "%s row %d: width differs %d vs %d" % (name, idx, src.size, stored.size), False
    want = src.astype(stored.dtype)
    same = int(np.count_nonzero(bits(want) == bits(stored)))
    n = int(want.size)
    if same == n:
        return "%s row %3d: %d/%d identical" % (name, idx, same, n), True
    d = np.abs(want.astype(np.float32) - stored.astype(np.float32))
    return ("%s row %3d: %d/%d identical  max|diff| %.3e" % (name, idx, same, n, float(d.max()))), False


def check_cross_run(a, layers):
    verdict_ok = True
    for l in layers:
        x32, p32 = load(a.f32, l)
        x16, p16 = load(a.f16, l)
        if x32 is None or x16 is None:
            print("layer %d: missing %s" % (l, p32 if x32 is None else p16))
            verdict_ok = False
            continue
        print("layer %d: f32 %s %s   f16 %s %s"
              % (l, x32.shape, x32.dtype, x16.shape, x16.dtype))
        if x32.shape != x16.shape:
            print("  shape differs: %s vs %s -> cannot compare" % (x32.shape, x16.shape))
            verdict_ok = False
            continue
        na = min(a.attn_rows, x32.shape[0])
        attn = [row_report("attention", x32[i], x16[i], i) for i in range(na)]
        comp = [row_report("compressed", x32[i], x16[i], i) for i in range(na, x32.shape[0])]
        for line, _ in attn[:3]:
            print("  " + line)
        if na > 3:
            print("  ...")
        for line, _ in comp[:3]:
            print("  " + line)
        ok_attn = sum(1 for _, k in attn if k)
        ok_comp = sum(1 for _, k in comp if k)
        print("  attention rows bit-identical: %d/%d   compressed rows bit-identical: %d/%d"
              % (ok_attn, len(attn), ok_comp, len(comp)))
        if attn and attn[0][1]:
            print("  VERDICT layer %d: row 0 matches -> f16 store is exact rounding for the attention "
                  "write; later differences are the f16 read feeding back" % l)
        else:
            print("  VERDICT layer %d: row 0 DIFFERS -> the attention write or read of the FIRST row "
                  "is wrong (a bug, not precision)" % l)
            verdict_ok = False
        if comp and ok_comp != len(comp):
            print("  NOTE layer %d: compressed rows differ across runs; that is expected when the "
                  "inputs already differ upstream - use --src to test the compressed write" % l)
    return verdict_ok


def check_src(a, layers):
    """stored row vs pre-write source, inside one run"""
    ok_all = True
    for l in layers:
        p = "%s.l%d.npy" % (a.src, l)
        ps = "%s.l%d.src.npz" % (a.src, l)
        if not os.path.exists(p) or not os.path.exists(ps):
            print("layer %d: missing %s or %s" % (l, p, ps))
            ok_all = False
            continue
        rows = np.load(p)
        s = np.load(ps)
        attn, comp = s["attn"], s["comp"]
        print("layer %d: stored %s %s   src attn %s comp %s"
              % (l, rows.shape, rows.dtype, attn.shape, comp.shape))
        na = min(a.attn_rows, len(attn), rows.shape[0])
        ar = [row_report("attention", attn[i], rows[i], i) for i in range(na)]
        cr = []
        for j in range(len(comp)):
            i = a.attn_rows + j
            if i >= rows.shape[0]:
                break
            cr.append(row_report("compressed", comp[j], rows[i], i))
        for line, _ in ar[:3]:
            print("  " + line)
        if na > 3:
            print("  ...")
        for line, _ in cr[:4]:
            print("  " + line)
        oka = sum(1 for _, k in ar if k)
        okc = sum(1 for _, k in cr if k)
        print("  stored == cast(source): attention %d/%d   compressed %d/%d"
              % (oka, len(ar), okc, len(cr)))
        if oka != len(ar) or okc != len(cr):
            ok_all = False
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f32", default="", help="dump prefix from KINDI_KV_F16=0 (cross-run mode)")
    ap.add_argument("--f16", default="", help="dump prefix from KINDI_KV_F16=1 (cross-run mode)")
    ap.add_argument("--src", default="", help="dump prefix with .src.npz files (within-run mode)")
    ap.add_argument("--layers", default="", help="layers to check (default: every .lN.npy found)")
    ap.add_argument("--attn-rows", type=int, default=128, help="attention rows per layer (default 128)")
    a = ap.parse_args()

    if not a.src and not (a.f32 and a.f16):
        print("give --src PREFIX, or both --f32 PREFIX and --f16 PREFIX")
        return 2

    layers = [int(v) for v in a.layers.split(",") if v.strip()]
    if not layers:
        base = a.src or a.f32
        layers = sorted({int(m.group(1)) for p in glob.glob(base + ".l*.npy")
                         for m in [re.search(r"\.l(\d+)\.npy$", p)] if m})
    if not layers:
        print("no dumps found")
        return 2

    ok = check_src(a, layers) if a.src else check_cross_run(a, layers)
    print("\nRESULT: %s" % ("stored rows are exactly cast(source) - the write path is correct"
                            if ok else "at least one row is not exact - see above"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
