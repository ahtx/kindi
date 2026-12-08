"""Kindi on Intel Arc, Inkling 2 Mini: the token gate against the shipped llama.cpp rows of the same file
(kindi/reference-inkling2-mini.json, teacher-forced, two-sided near-tie rule), decode speed and prompt reading.

python -m kindi.arc.inkrun MODEL.gguf [--gate] [--speed N] [--ctx N] [--taps arc.npy]

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import json
import sys
import time

import numpy as np

from kindi.arc import inkling as I
from kindi.arc.inkling_ref import REF


def gate(m, cases, tie, log=print, pf=True):
    """pf: the prompt read in chunks of TP (the prompt path), else every row through the decode kernels"""
    log("gate: prompt %s" % ("in chunks of %d (bf16 matrix units)" % m.TB if pf else "through the decode kernels"))
    agree = total = ties = 0
    misses = []
    for c in cases:
        ids, exp, gaps = c["ids"], c["expected"], c.get("gap") or []
        seq = list(ids) + list(exp[:-1])
        m.reset()
        tops, kg = [], []
        t0 = time.time()
        P = len(ids)
        if pf:
            top, gap = m.prefill(list(ids))
            tops, kg = [None] * (P - 1) + [int(top[-1])], [0.0] * (P - 1) + [float(gap[-1])]
            rest = seq[P:]
        else:
            rest = seq
        for i in range(0, len(rest), I.TMAX):
            top, gap = m.forward(rest[i:i + I.TMAX])
            tops += [int(x) for x in top]
            kg += [float(x) for x in gap]
        for i, e in enumerate(exp):
            total += 1
            k = tops[P - 1 + i]
            if k == e:
                agree += 1
                continue
            rg = gaps[i] if i < len(gaps) else None
            nt = (rg is not None and abs(rg) <= tie) or kg[P - 1 + i] <= tie
            ties += nt
            misses.append({"case": c["name"], "pos": i, "ref": e, "kindi": k, "ref_gap": rg, "kindi_gap": kg[P - 1 + i],
                           "near_tie": bool(nt)})
        log("case %s (%d ids): %.1f s, misses so far %d" % (c["name"], P, time.time() - t0, len(misses)))
    ok = agree + ties == total
    log("GATE %s: %d / %d agree, %d near-tie misses, %d hard misses" % ("PASS" if ok else "FAIL", agree, total, ties,
                                                                       total - agree - ties))
    for x in misses:
        log("  miss %s" % x)
    return ok


def speed(m, n, log=print, prompt=None):
    """decode speed after a short prompt, or after prompt (ids: decode at its length)"""
    prompt = prompt or [371, 151451, 149879, 151194, 149884]
    m.reset()
    m.prefill(prompt)
    tok = 13
    m.forward([tok])                                    # (records T = 1)
    m.reset()
    m.prefill(prompt)
    t = time.perf_counter()
    for _ in range(n):
        tok = int(m.forward([tok])[0][0])
    dt = time.perf_counter() - t
    log(json.dumps({"decode_T1_ms": round(dt / n * 1e3, 2), "tok_s": round(n / dt, 1), "pos": m.pos}))
    for T in (2, 4, 8):
        m.forward([tok] * T)
        m.pos -= T
        t = time.perf_counter()
        for _ in range(5):
            m.forward([tok] * T)
            m.pos -= T
        log(json.dumps({"step_T": T, "ms": round((time.perf_counter() - t) / 5 * 1e3, 2)}))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--gate-paths", default="pf,dec", help="pf: prompts in chunks of TP; dec: every row through the "
                    "decode kernels (each a gate run)")
    ap.add_argument("--tie", type=float, default=0.35)
    ap.add_argument("--cases", default="", help="case names (comma-separated; default all)")
    ap.add_argument("--speed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--speed-case", default="", help="decode speed after this reference case's prompt (its length)")
    ap.add_argument("--taps", default="", help="save the rows before every visit of the first case (ids + expected) "
                    "here (.npy; compare with inkling_ref --taps)")
    ap.add_argument("--read", default="", help="read speed on the ids of these reference cases (comma-separated)")
    a = ap.parse_args(argv)
    t0 = time.time()
    m = I.Model(a.model, ctx=a.ctx)
    print(json.dumps({"config": {"TMAX": I.TMAX, "SPL": I.SPL, "ctx": a.ctx, "load_s": round(time.time() - t0),
                                 "card_gb": round(m.dev.allocated / 1e9, 2)}}), flush=True)
    ok = True
    if a.taps:
        c = json.load(open(REF))["cases"][0]
        np.save(a.taps, m.taps(list(c["ids"]) + list(c["expected"][:-1])))
        print("taps ->", a.taps, flush=True)
    if a.gate:
        cases = json.load(open(REF))["cases"]
        if a.cases:
            cases = [c for c in cases if c["name"] in a.cases.split(",")]
        for path in a.gate_paths.split(","):
            ok = gate(m, cases, a.tie, pf=path == "pf") and ok
    if a.speed:
        speed(m, a.speed)
        if a.speed_case:
            ids = {c["name"]: c["ids"] for c in json.load(open(REF))["cases"]}[a.speed_case]
            speed(m, a.speed, prompt=ids)
    if a.read:
        cases = {c["name"]: c["ids"] for c in json.load(open(REF))["cases"]}
        for n in a.read.split(","):
            m.reset()
            m.prefill(cases[n][:64])                    # (records the graphs)
            m.reset()
            t = time.perf_counter()
            m.prefill(cases[n])
            dt = time.perf_counter() - t
            print(json.dumps({"name": n, "prompt": len(cases[n]), "prefill_tps": round(len(cases[n]) / dt)}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
