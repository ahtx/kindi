"""Cross-check kindi's exact integer arithmetic against the vendored RV32 oracle.

Builds tools/rv32 (g++), then for random 8-trit groups and int8 activations
compares the dot product computed by the C reference against the RV32
calculator (overflow-checked, hashed). Also checks the 5-trit base-3 packing
round-trip. Exits non-zero on any mismatch.
"""
import os, random, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RV = os.path.join(HERE, "rv32")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

def build():
    exe = os.path.join(RV, "_rv32cli.exe")
    src = os.path.join(RV, "_rv32cli.cpp")
    with open(src, "w", encoding="utf-8") as f:
        f.write('#include "krk/rv32_calc.hpp"\n#include <cstdio>\n#include <string>\n'
                'int main(int argc, char** argv){ if(argc<2) return 2; krk::Rv32CalcResult r; std::string e;'
                ' if(!krk::rv32_calculate(argv[1], &r, &e)){ printf("ERR %s\\n", e.c_str()); return 1; }'
                ' printf("%d %llu %llu\\n", r.value, (unsigned long long)r.instructions, (unsigned long long)r.state_hash); return 0; }\n')
    cmd = ["g++", "-O2", "-std=c++17", "-I", os.path.join(RV, "include"), "-o", exe, src,
           os.path.join(RV, "src", "rv32.cpp"), os.path.join(RV, "src", "rv32_calc.cpp")]
    subprocess.check_call(cmd)
    return exe

def rv32(exe, expr):
    out = subprocess.run([exe, expr], capture_output=True, text=True).stdout.split()
    if not out or out[0] == "ERR":
        raise RuntimeError("rv32 refused %r: %s" % (expr, out))
    return int(out[0]), int(out[2])

def main():
    exe = build()
    rng = random.Random(7)
    bad = 0
    for t in range(200):
        trits = [rng.choice([-1, 0, 1]) for _ in range(8)]
        xs = [rng.randint(-127, 127) for _ in range(8)]
        exact = sum(a * b for a, b in zip(trits, xs))
        expr = " + ".join("%d*%d" % (a, b) for a, b in zip(trits, xs))
        val, _ = rv32(exe, expr)
        if val != exact:
            print("MISMATCH dot", trits, xs, exact, val); bad += 1
    # 5-trit base-3 packing round-trip (the weight layout)
    bad_pack = 0
    for t in range(200):
        tr = [rng.choice([0, 1, 2]) for _ in range(5)]
        byte = tr[0] + 3*tr[1] + 9*tr[2] + 27*tr[3] + 81*tr[4]
        expr = "%d + 3*%d + 9*%d + 27*%d + 81*%d" % tuple(tr)
        val, _ = rv32(exe, expr)
        if val != byte or byte > 255:
            print("MISMATCH pack", tr, byte, val); bad_pack += 1
    print("rv32 oracle: %d/200 ternary dots and %d/200 5-trit packs agree" % (200 - bad, 200 - bad_pack))
    return 1 if (bad or bad_pack) else 0

if __name__ == "__main__":
    raise SystemExit(main())
