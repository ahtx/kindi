"""Where a qwen35moe call's time goes on the Arc: every launch of a recorded call (decode T = 1, a verify T, a prompt
chunk) is replayed alone, R times in one command list, and timed; the table groups the launches by kernel name.
The whole call's replay time is printed beside the sum (the difference is the cost of the launches' gaps and of
the work that overlaps).

python -m kindi.arc.moeprof MODEL.gguf [--T 1,256] [--pos 4096] [--reps 20] [--ctx 8192]

The launches run on the model's real buffers at position --pos (attention reads that many cache rows); outputs of
the repeated launches are garbage, so the model is reset afterwards and nothing else runs in the same process.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import collections
import json
import sys
import time

import numpy as np

from kindi.arc import ze
from kindi.arc import qwen35moe as M


class _Rec(object):
    """a stand-in command list: it keeps the launches appended to it"""

    def __init__(self):
        self.items = []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--T", default="1,256")
    ap.add_argument("--pos", type=int, default=4096)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--fake", action="store_true", help="kindi.arc.fakedev's device (a dry run of this tool)")
    ap.add_argument("--inkling", action="store_true", help="the model is Inkling 2 Mini (kindi/arc/inkling.py)")
    ap.add_argument("--qwen4", action="store_true", help="the model is Qwen4 (kindi/arc/qwen4.py)")
    a = ap.parse_args(argv)
    dev = None
    if a.fake:
        from kindi.arc import fakedev
        dev = fakedev.Device()
    if a.inkling:
        from kindi.arc import inkling as IK
        m = IK.Model(a.model, ctx=a.ctx, dev=dev)
        KC = type(m.k.ik_rms)
    elif a.qwen4:
        from kindi.arc import qwen4
        m = qwen4.Model(a.model, ctx=a.ctx, dev=dev)
        KC = type(m.k.k_rmsq)
    else:
        m = M.Model(a.model, ctx=a.ctx, mtp=False, dev=dev)
        KC = type(m.k.k_rmsq)
    dev = m.dev
    DC = type(dev)                                       # the kernel and device classes in use
    k_append, d_copy, d_graph = KC.append, DC.copy, DC.graph

    def append(self, cl, groups, local, args):
        if isinstance(cl, _Rec):
            cl.items.append(("k", self, groups, local, list(args)))
        else:
            k_append(self, cl, groups, local, args)

    def copy(self, dst, src, nbytes, dst_off=0, src_off=0, cl=None):
        if isinstance(cl, _Rec):
            cl.items.append(("c", "copy", dst, src, nbytes, dst_off, src_off))
        else:
            d_copy(self, dst, src, nbytes, dst_off, src_off, cl)
    KC.append, DC.copy = append, copy

    def replay(items, reps):
        g = d_graph(dev)
        for _ in range(reps):
            for it in items:
                if it[0] == "k":
                    k_append(it[1], g.cl, it[2], it[3], it[4])
                else:
                    d_copy(dev, it[2], it[3], it[4], it[5], it[6], g.cl)
        g.end()
        g.run()
        t = time.perf_counter()
        g.run()
        return (time.perf_counter() - t) / reps * 1e6

    for T in [int(x) for x in a.T.split(",")]:
        # the call's launches (recorded into the stand-in list), and the whole call as the engine records it
        rec = _Rec()

        class G(object):
            cl = rec

            def end(self):
                pass
        DC.graph = lambda self: G()          # noqa: E731
        if a.qwen4:
            m.record(T, sparse=True)
        else:
            m.record(T)
        DC.graph = d_graph
        # Exercise the actual distribution of routed pairs rather than using
        # the same token in every row. Initialize Qwen4's host embedding input.
        ids = [int(x) for x in np.random.default_rng(42).integers(100, 40000, T)]
        if a.qwen4:
            m._upload_rows(ids)
        dev.upload(m.prm, np.asarray([a.pos] + ids, np.int32))
        whole = replay(rec.items, 3)
        by = collections.OrderedDict()
        for it in rec.items:
            name = it[1].name if it[0] == "k" else "copy"
            us = replay([it], a.reps)
            n, s = by.get(name, (0, 0.0))
            by[name] = (n + 1, s + us)
        tot = sum(s for _, s in by.values())
        print(json.dumps({"T": T, "pos": a.pos, "launches": len(rec.items), "whole_us": round(whole),
                          "sum_us": round(tot)}), flush=True)
        for name, (n, s) in sorted(by.items(), key=lambda kv: -kv[1][1]):
            print(json.dumps({"T": T, "kernel": name, "calls": n, "us": round(s), "us_per_call": round(s / n, 1),
                              "share": round(s / tot, 3)}), flush=True)
    m.reset()
    return 0


if __name__ == "__main__":
    sys.exit(main())
