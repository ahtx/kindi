"""Kindi on Vulkan, Ternary-Bonsai: the token gate against the shipped llama.cpp reference of the same file
(kindi/reference*.json: prompt ids, the greedy tokens, and their top-2 gaps; teacher-forced; a miss is a near-tie when
either engine's gap is within --tie), decode speed, and prompt reading on synthetic ids.

python -m kindi.vk.bonsairun MODEL.gguf --ref kindi/reference.json [--device N] [--speed 64] [--prefill 512]

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import json
import sys
import time

import numpy as np

from kindi.vk import bonsai as B
from kindi.vk import vkc


def gap2(v):
    t = np.partition(v, -2)[-2:]
    return float(t[1] - t[0])


def gate(m, ref, tie, log=print, only=None):
    R = json.load(open(ref))
    agree = total = ties = 0
    misses = []
    t0 = time.time()
    for n, p in enumerate(R["prompts"]):
        if only is not None and n not in only:
            continue
        m.reset()
        top, lg = m.prefill(p["ids"], logits_last=True)
        preds, gaps = [int(top[-1])], [gap2(lg[-1])]
        gen = p["expected"]
        top, lg = m.forward(gen[:-1], logits=True)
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
            misses.append({"prompt": n, "pos": i, "ref": e, "vulkan": preds[i], "ref_gap": r, "vulkan_gap": gaps[i],
                           "near_tie": bool(nt)})
        log("prompt %d (%d ids): %d gen, misses so far %d" % (n, len(p["ids"]), len(gen), len(misses)))
    hard = len(misses) - ties
    log("GATE %s: %d / %d agree, %d near-tie misses, %d hard misses (%.0f s)" % (
        "PASS" if hard == 0 else "FAIL", agree, total, ties, hard, time.time() - t0))
    for x in misses:
        log("  miss %s" % x)
    return hard == 0


def speed(m, n, log=print, depth=0):
    """decode tok/s after a prompt of depth random ids (5 ids when 0)"""
    m.reset()
    rng = np.random.default_rng(7)
    m.prefill([int(x) for x in rng.integers(1000, 100000, depth)] if depth > 5 else [1, 2, 3, 4, 5])
    tok = 6
    m.forward([tok])
    t = time.perf_counter()
    for _ in range(n):
        tok = int(m.forward([tok])[0])
    dt = (time.perf_counter() - t) / n
    log(json.dumps({"decode_ms": round(dt * 1e3, 2), "tok_s": round(1 / dt, 1), "pos": m.pos, "mode": "one submission per token"}))
    m.generate(tok, 4)
    t = time.perf_counter()
    m.generate(tok, n)
    dt = (time.perf_counter() - t) / n
    log(json.dumps({"decode_ms": round(dt * 1e3, 2), "tok_s": round(1 / dt, 1), "pos": m.pos, "mode": "chained"}))


def prefill(m, n, log=print):
    rng = np.random.default_rng(n)
    ids = [int(x) for x in rng.integers(1000, 100000, n)]
    m.reset()
    m.prefill(ids[:8])           # first use: records the prompt graph
    m.reset()
    t = time.perf_counter()
    m.prefill(ids)
    dt = time.perf_counter() - t
    log(json.dumps({"prefill": n, "s": round(dt, 2), "tok_s": round(n / dt)}))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kindi vulkan bonsai")
    ap.add_argument("model")
    ap.add_argument("--ref", default="")
    ap.add_argument("--tie", type=float, default=0.35)
    ap.add_argument("--speed", type=int, default=0)
    ap.add_argument("--depth", default="0", help="decode speed after prompts of these lengths, e.g. 512,4096")
    ap.add_argument("--prefill", default="")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--device", default=None, help="Vulkan device: index or part of its name")
    ap.add_argument("--plain", action="store_true", help="no integer dot product (the portable shader)")
    ap.add_argument("--dot", action="store_true", help="the integer dot product shader even where it is not in hardware")
    ap.add_argument("--prompts", default="", help="gate only these prompt numbers, e.g. 0,1")
    a = ap.parse_args(argv)
    dev = int(a.device) if a.device and a.device.isdigit() else a.device
    try:
        m = B.Model(a.model, ctx=a.ctx, device=dev, dot=False if a.plain else True if a.dot else None)
    except (vkc.OutOfMemory, ValueError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    only = {int(x) for x in a.prompts.split(",") if x} or None
    try:
        ok = gate(m, a.ref, a.tie, only=only) if a.ref else True
        if a.speed:
            for dp in [int(x) for x in a.depth.split(",") if x]:
                speed(m, a.speed, depth=dp)
        for n in [int(x) for x in a.prefill.split(",") if x]:
            prefill(m, n)
    except vkc.GpuHang as e:
        print("error: %s" % e, file=sys.stderr)
        return 3
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
