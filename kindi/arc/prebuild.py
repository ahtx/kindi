"""Build the Arc engine's kernel binaries for a device id without the card (any host with ocloc), into the cache
layout that ze.Device.build reads: python -m kindi.arc.prebuild [--device 0xe223] [--maxq 30] [--out DIR].
Copy DIR to the test host and run there with KINDI_ARC_CACHE=DIR KINDI_ARC_NOCOMPILE=1 (--check there first:
it only looks the binaries up).

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import json
import os
import sys
import time

from kindi.arc import ze

HERE = os.path.dirname(os.path.abspath(__file__))
LRF = "-ze-opt-large-register-file"


def modules(maxq):
    """(file, options) of every module the engine, probe and kernel tests build"""
    out = [("kq.cl", ""), ("kq.cl", LRF), ("attn.cl", LRF), ("gdn.cl", LRF), ("ternary.cl", LRF), ("qwen4.cl", ""), ("qwen4.cl", LRF), ("qwen4p.cl", LRF)]
    out += [(name, "") for name in ("qwen4_embed.cl", "qwen_swiglu_gather.cl", "qwen4_hc_write.cl")]
    out += [("qsa_score_rows.cl", "-DSCORE_ROWS=%d" % width) for width in (1, 2)]
    out += [("moe.cl", ""), ("moe.cl", LRF), ("moei.cl", LRF)]
    out.append(("qwen4q8.cl", LRF))
    out.append(("qwen4q8.cl", LRF + " -DQ4_SPLIT_SUBGROUPS=4"))
    out.append(("qwen4q8.cl", LRF + " -DQ4_SPLIT_BLOCK2=1"))
    out.append(("qwen4q8.cl", LRF + " -DQ4_SPLIT_SUBGROUPS=4 -DQ4_SPLIT_BLOCK2=1"))
    out += [("qwen4q8.cl", LRF + options + " -DQ4_Q8_TOKENS=64") for options in ("", " -DQ4_SPLIT_BLOCK2=1")]
    out.append(("qwen4q8.cl", LRF + " -DQ4_SPLIT_BLOCK2=1 -DQ4_Q8_TOKENS=64 -DQ4_Q8_PACK_HALF=1"))
    from kindi.arc.qwen4 import Q8_SHAPE_CL, Q8_SHAPE_OPTIONS
    out += [(os.path.basename(Q8_SHAPE_CL), options) for options in Q8_SHAPE_OPTIONS.values()]
    out += [("inkling.cl", options) for options in ("", "-DBTE=64")]
    out += [(name, "") for name in ("ikhead.cl", "ikconv.cl")]
    out += [("ikattn.cl", LRF + options) for options in ("", " -DIK_BLOCK_KEYS=1",
                                                        " -DIK_BLOCK_KEYS=1 -DIK_BLOCK_VALUES=1")]
    out.append(("ink_nvdecode.cl", ""))
    out.append(("ink_nvdecode.cl", "-DIK_NV_PACKED_FP4=1"))
    out += [("ink_nvprompt.cl", options) for options in ("", "-DBTE=64")]
    out += [("ikattn_xmx.cl", LRF + options) for options in ("", " -DIK_BLOCK_VALUES=1",
                                                            " -DIK_XMX_VALUES=1",
                                                            " -DIK_XMX_VALUES=1 -DIK_BLOCK_VALUES=1")]
    from kindi.arc.qwen35 import attn_options
    out += [("attn.cl", attn_options(False, 128, 32, fx)) for fx in ("FA_ILP=1", "FA_ILP=1+FA_NATIVE", "FA_PIPE=1",
                                                                       "FA_PIPE=1+FA_NATIVE", "FA_NATIVE")]
    out += [("attn.cl", attn_options(False, kb, 32, fx)) for kb, fx in (               # queries in local memory
        (128, "FA_PIPE=1+FA_NATIVE+FA_QSLM=1"), (128, "FA_NATIVE+FA_QSLM=1"), (64, "FA_PIPE=1+FA_NATIVE+FA_QSLM=1"))]
    out += [("attn.cl", LRF + o) for o in (" -DKT", " -DKB=128", " -DKT -DKB=128", " -DKB=128 -DKB2=64",
                                           " -DKB=128 -DKB2=16", " -DKB=128 -DFA_NATIVE -cl-fast-relaxed-math",
                                           " -DKB=128 -DFA_PROBE=1", " -DKB=128 -DFA_PROBE=2")]                    # qwen35.attn_options
    out += [("kq.cl", "-DBT=%d %s" % (bt, LRF)) for bt in (96, 128)]      # the prompt-product tiles (gemmsweep)
    out += [("kq.cl", "-DGI=32"), ("kq.cl", "-DGI=64 " + LRF)]            # the int8 prompt products (gemmi)
    out += [("qwen35.cl", "-DMAXQ=%d" % q) for q in maxq]
    return list(dict.fromkeys(out))                  # each build once (FA_NATIVE at KB 128 is listed twice above)


def ship(out, ips, maxq, check=False):
    """the binaries a release ships: every module for every IP, named by ze.ship_key (--check: only verify them)"""
    bad = 0
    for ip in ips:
        d = os.path.join(out, ip)
        man = {"ip": ip, "ocloc": ze.ocloc_driver_version(), "built": time.strftime("%Y-%m-%d %H:%M:%S"), "modules": []}
        for f, o in modules(maxq):
            path = os.path.join(HERE, f)
            b = os.path.join(d, ze.ship_key(open(path, "rb").read(), o, ip) + ".bin")
            t = time.time()
            if not os.path.exists(b):
                if check:
                    print("MISSING %s %s %r" % (ip, f, o))
                    bad += 1
                    continue
                ze.ocloc_build(path, o, ip, b)
            man["modules"].append({"file": f, "options": o, "bin": os.path.basename(b), "bytes": os.path.getsize(b)})
            print("%-8s %-10s %-30s -> %s (%d B, %.1f s)" % (ip, f, o, os.path.basename(b), os.path.getsize(b),
                                                            time.time() - t))
        if not check:
            json.dump(man, open(os.path.join(d, "manifest.json"), "w"), indent=1)
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="0xe223", help="PCI device id (0xe223: Arc Pro B70, BMG-G31)")
    ap.add_argument("--maxq", default="20,30", help="qwen35.cl MAXQ values (TMAX * NH / NKV: 30 for the 27Bs, 20 for Bonsai 2B / 4B)")
    ap.add_argument("--out", default=ze.cache_dir())
    ap.add_argument("--check", action="store_true", help="compile nothing: fail when a binary is missing (test hosts)")
    ap.add_argument("--ship", default="", help="DIR: the release binaries, DIR / IP / KEY.bin + DIR / IP / manifest.json")
    ap.add_argument("--ip", default="bmg-g31,bmg-g21", help="the IPs of --ship (ocloc -device names)")
    a = ap.parse_args(argv)
    if a.ship:
        # a release ships every engine's qwen35.cl build: MAXQ 20 (Bonsai 2B / 4B), 30 (the 27Bs), 40 (A3B / Ornith)
        return ship(a.ship, a.ip.split(","), sorted({int(x) for x in a.maxq.split(",") if x} | {20, 30, 40}), a.check)
    if a.check:
        os.environ["KINDI_ARC_NOCOMPILE"] = "1"
    dev = int(a.device, 0)
    man = {"device": a.device, "ocloc": ze.ocloc_driver_version(), "built": time.strftime("%Y-%m-%d %H:%M:%S"), "modules": []}
    for f, o in modules([int(x) for x in a.maxq.split(",") if x]):
        t = time.time()
        p = ze.compile_cl(os.path.join(HERE, f), o, dev, a.out)
        man["modules"].append({"file": f, "options": o, "bin": os.path.basename(p), "bytes": os.path.getsize(p)})
        print("%-10s %-30s -> %s (%d B, %.1f s)" % (f, o, os.path.basename(p), os.path.getsize(p), time.time() - t))
    if not a.check:
        json.dump(man, open(os.path.join(a.out, "prebuild.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
