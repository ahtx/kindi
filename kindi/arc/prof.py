"""Per-kernel profile of one recorded call of the Arc qwen35 engine (a prompt chunk or a decode step): every launch of
the call is replayed alone (a graph of `reps` copies), and the times are summed by kernel name, next to the whole call's
time. Shows where a chunk's time goes beyond the large products (norms, conversions, small kernels, launch gaps).

python -m kindi.arc.prof MODEL.gguf [--T 256] [--pos 2048,16384] [--reps 10] [--ctx 40960] [--bonsai]

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import json
import sys
import time
from collections import OrderedDict

import numpy as np

from kindi.arc import ze


def capture(m, T):
    """the launches (kernel, groups, local, args) of the engine's call on T tokens, in order"""
    log = []
    orig = ze.Kernel.append

    def rec(self, cl, groups, local, args):
        log.append((self, tuple(groups) if isinstance(groups, (tuple, list)) else (groups,),
                    tuple(local) if isinstance(local, (tuple, list)) else (local,), list(args)))
        return orig(self, cl, groups, local, args)
    ze.Kernel.append = rec
    try:
        m.graphs.clear()
        g = m.record(T)
    finally:
        ze.Kernel.append = orig
    return g, log


def timed_graph(dev, build, reps):
    g = dev.graph()
    for _ in range(reps):
        build(g.cl)
    g.end()
    g.run()
    dev.sync()
    t = time.perf_counter()
    g.run()
    dev.sync()
    return (time.perf_counter() - t) / reps


def profile(m, T, pos, reps, log=print):
    dev = m.dev
    ids = [1000 + (i % 5000) for i in range(T)]
    m.pos = pos
    dev.upload(m.prm, np.asarray([pos] + ids, np.int32))
    g, launches = capture(m, T)
    g.run()
    dev.sync()
    t = time.perf_counter()
    for _ in range(3):
        g.run()
    dev.sync()
    whole = (time.perf_counter() - t) / 3
    by = OrderedDict()
    for k, gr, lo, args in launches:
        dt = timed_graph(dev, lambda cl: k.append(cl, gr, lo, args), reps)
        e = by.setdefault(k.name, [0, 0.0])
        e[0] += 1
        e[1] += dt
    tot = sum(v[1] for v in by.values())
    rows = sorted(by.items(), key=lambda kv: -kv[1][1])
    log(json.dumps({"call": "T=%d" % T, "pos": pos, "whole_ms": round(whole * 1e3, 2), "sum_ms": round(tot * 1e3, 2),
                    "launches": len(launches)}))
    for name, (n, dt) in rows:
        log(json.dumps({"kernel": name, "pos": pos, "T": T, "calls": n, "ms": round(dt * 1e3, 3),
                        "share": round(dt / whole, 3)}))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--T", default="256", help="call sizes, e.g. 256,1")
    ap.add_argument("--pos", default="2048,16384")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--ctx", type=int, default=40960)
    ap.add_argument("--bonsai", action="store_true")
    a = ap.parse_args(argv)
    if a.bonsai:
        from kindi.arc.bonsai import Model
    else:
        from kindi.arc.qwen35 import Model
    m = Model(a.model, ctx=a.ctx)
    for T in [int(x) for x in a.T.split(",")]:
        for pos in [int(x) for x in a.pos.split(",")]:
            profile(m, T, pos, a.reps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
