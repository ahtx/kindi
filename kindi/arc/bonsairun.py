"""Kindi on Intel Arc, Ternary-Bonsai: the token gate against the shipped llama.cpp reference of the same file
(kindi/reference*.json: prompt ids, the greedy tokens, and their top-2 gaps where recorded; teacher-forced; a miss
is a near-tie when either engine's gap is within --tie; a file without gaps counts the Kindi gap only), decode
speed, and prompt reading on synthetic ids.

python -m kindi.arc.bonsairun MODEL.gguf --ref kindi/reference-4b.json [--speed 64] [--prefill 2048,8192] [--ctx N]

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import json
import sys
import time

import numpy as np

from kindi.arc import bonsai as B
from kindi.arc import qwen35 as Q
from kindi.arc.run import gap2


def gate(m, ref, tie, log=print):
    R = json.load(open(ref))
    agree = total = ties = 0
    misses = []
    t0 = time.time()
    for n, p in enumerate(R["prompts"]):
        m.reset()
        top, lg = m.prefill(p["ids"], logits_last=True)
        preds, gaps = [int(top[-1])], [gap2(lg[-1])]
        gen = p["expected"]
        for i in range(0, len(gen) - 1, Q.TMAX):
            chunk = gen[i:min(i + Q.TMAX, len(gen) - 1)]
            top, lg = m.forward(chunk, logits=True)
            preds += [int(x) for x in top]
            gaps += [gap2(v) for v in lg]
        rg = p.get("gap") or []
        for i, e in enumerate(gen):
            total += 1
            if preds[i] == e:
                agree += 1
                continue
            r = rg[i] if i < len(rg) else None
            nt = (r is not None and abs(r) <= tie) or abs(gaps[i]) <= tie
            ties += nt
            misses.append({"prompt": n, "pos": i, "ref": e, "kindi": preds[i], "ref_gap": r, "kindi_gap": gaps[i],
                           "near_tie": bool(nt)})
        log("prompt %d (%d ids): %d gen, misses so far %d" % (n, len(p["ids"]), len(gen), len(misses)))
    hard = len(misses) - ties
    log("GATE %s: %d / %d agree, %d near-tie misses, %d hard misses (%.0f s)" % (
        "PASS" if hard == 0 else "FAIL", agree, total, ties, hard, time.time() - t0))
    for x in misses:
        log("  miss %s" % x)
    return hard == 0


def speed(m, n, log=print):
    m.reset()
    m.prefill([1, 2, 3, 4, 5])
    tok = 6
    m.forward([tok])
    m.dev.sync()
    t = time.perf_counter()
    for _ in range(n):
        tok = int(m.forward([tok])[0])
    dt = (time.perf_counter() - t) / n
    log(json.dumps({"decode_ms": round(dt * 1e3, 2), "tok_s": round(1 / dt, 1), "pos": m.pos}))


def prefill(m, n, log=print):
    rng = np.random.default_rng(n)
    ids = [int(x) for x in rng.integers(1000, 100000, n)]
    m.reset()
    t = time.perf_counter()
    m.prefill(ids)
    m.dev.sync()
    dt = time.perf_counter() - t
    log(json.dumps({"prefill": n, "s": round(dt, 2), "tok_s": round(n / dt)}))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kindi arc bonsai")
    ap.add_argument("model")
    ap.add_argument("--ref", default="")
    ap.add_argument("--tie", type=float, default=0.35)
    ap.add_argument("--speed", type=int, default=0)
    ap.add_argument("--prefill", default="")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--taps", default="", help="OUT prefix: residual taps of the --ref file's first prompt (OUT.npy) and "
                    "layer 0's intermediates (OUT_l0.npz), for kindi.arc.bonsaitaps --compare")
    a = ap.parse_args(argv)
    m = B.Model(a.model, ctx=a.ctx)
    if a.taps:
        ids = json.load(open(a.ref))["prompts"][0]["ids"]
        np.save(a.taps + ".npy", m.taps(ids))
        np.savez(a.taps + "_l0.npz", **m.debug0(ids))
        print(json.dumps({"taps": a.taps, "ids": ids}), flush=True)
    ok = gate(m, a.ref, a.tie) if a.ref else True
    if a.speed:
        speed(m, a.speed)
    for n in [int(x) for x in a.prefill.split(",") if x]:
        prefill(m, n)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
