"""Per-helper check: every SIMD grid expander against the verified row decoder, on real file rows."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from kindi.gguf import GGUF                       # noqa: E402
# (values per block, bytes per block) for the grid formats, independent of the quant module
BLK = {16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18),
       21: (256, 110), 22: (256, 82), 23: (256, 136), 42: (64, 18)}

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
NAMES = {16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
         21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 42: "Q2_0"}
# the formats that go through the 256-value grid expander (the rest have their own kernels and are
# covered by the token chain)
EXPANDED = (16, 17, 18, 19, 21, 22)


def main():
    from kindi.inkling2 import _compile_cpu
    lib = _compile_cpu()
    g = GGUF(P)
    data = open(P, "rb").read()
    rows = {}
    for name, ne, ty, off in g.tensors:
        if int(ty) in EXPANDED and name.endswith("ffn_gate_up_exps.weight"):
            rows.setdefault(int(ty), (name, int(ne[0]), int(off)))
    print("%s: checking %d grid formats" % (os.path.basename(P), len(rows)))
    bad = 0
    for ty in sorted(rows):
        name, cols, off = rows[ty]
        per, bpb = BLK[ty]
        nbytes = cols // per * bpb
        blob = data[g.data_start + off: g.data_start + off + nbytes * 4]
        rc = lib.ik_selftest_row(int(ty), blob, int(cols))
        ok = (rc == 0)
        print("  %-7s %-32s cols %4d  %s" % (NAMES[ty], name[:32], cols,
                                             "OK" if ok else "MISMATCH rc=%d" % rc))
        bad += 0 if ok else 1
    print("%d/%d formats agree with the decoder" % (len(rows) - bad, len(rows)))
    # per-row dot: the verified per-16 form against the lane-accumulating form
    print("row dot (per-16 vs lane accumulation):")
    for ty in sorted(rows):
        name, cols, off = rows[ty]
        per, bpb = BLK[ty]
        nbytes = cols // per * bpb
        blob = data[g.data_start + off: g.data_start + off + nbytes]
        rc = lib.ik_selftest_rowdot(int(ty), blob, int(cols))
        print("  %-7s %s" % (NAMES[ty], "OK" if rc == 0 else ("MISMATCH" if rc == 1 else "n/a")))
    # per-format kernel rate: expand 16 values + dot, on one real row (single-threaded here)
    print("kernel rate (expand 16 + maddubs dot, this thread):")
    for ty in sorted(rows):
        name, cols, off = rows[ty]
        per, bpb = BLK[ty]
        nbytes = cols // per * bpb
        blob = data[g.data_start + off: g.data_start + off + nbytes]
        mv = lib.ik_bench_group(int(ty), blob, int(cols), 2000)
        print("  %-7s %8.1f M values/s" % (NAMES[ty], mv))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
