"""Kindi on Intel Arc, Qwen3.8-27B: the token gate against the shipped llama.cpp reference of the same file
(kindi/reference-qwen38-27b.jsonl, teacher-forced, a miss is a near-tie when either engine's top-2 gap is within
--tie) and a greedy decode speed run.

python -m kindi.arc.run MODEL.gguf [--gate] [--speed N] [--ctx N]

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from kindi.arc import qwen35 as Q

REF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reference-qwen38-27b.jsonl")


def gap2(v):
    a = np.partition(np.asarray(v, np.float64), -2)[-2:]
    return float(a[1] - a[0])


def gate(m, tie, log=print, refs=(REF,)):
    agree = total = ties = 0
    misses = []
    t0 = time.time()
    from kindi.verify import near_tie, witness_rows
    rows, wit = [], {}
    for f in refs:                       # the third witness: exact fp32 margins stored beside a reference file
        w = witness_rows(f)
        wit.update({(len(rows) + n, p): e for (n, p), e in w.items()})
        rows += [json.loads(line) for line in open(f) if line.strip()]
    for n, r in enumerate(rows):
        m.reset()
        top, lg = m.prefill(r["ids"], logits_last=True)
        preds, gaps = [int(top[-1])], [gap2(lg[-1])]
        gen = [g["id"] for g in r["gen"]]
        for i in range(0, len(gen) - 1, Q.TMAX):
            chunk = gen[i:min(i + Q.TMAX, len(gen) - 1)]
            top, lg = m.forward(chunk, logits=True)
            preds += [int(x) for x in top]
            gaps += [gap2(v) for v in lg]
        for i, g in enumerate(r["gen"]):
            total += 1
            if preds[i] == g["id"]:
                agree += 1
                continue
            tp = g.get("top") or []
            rg = tp[0][1] - tp[1][1] if len(tp) >= 2 else None
            wt = wit.get((n, i))
            nt = near_tie(rg, gaps[i], tie, inclusive=True, witness=wt, kindi_token=preds[i])
            ties += nt
            misses.append({"prompt": n, "pos": i, "ref": g["id"], "kindi": preds[i], "ref_gap": rg,
                           "kindi_gap": gaps[i], "fp32_margin": wt["margin"] if wt else None, "near_tie": bool(nt)})
        log("prompt %d (%d ids): %d gen, misses so far %d" % (n, len(r["ids"]), len(gen), len(misses)))
    ok = agree + ties == total
    log("GATE %s: %d / %d agree, %d near-tie misses, %d hard misses (%.0f s)" % (
        "PASS" if ok else "FAIL", agree, total, ties, total - agree - ties, time.time() - t0))
    for x in misses:
        log("  miss %s" % x)
    return ok


PROMPT = [760, 6511, 314, 9338, 369]


def speed(m, n, log=print):
    m.reset()
    top = m.prefill(PROMPT)
    tok = int(top[-1])
    out = [tok]
    m.forward([tok])                                    # records the T = 1 graph
    m.reset()
    tok = int(m.prefill(PROMPT)[-1])
    t = time.perf_counter()
    for _ in range(n):
        tok = int(m.forward([tok])[0])
        out.append(tok)
    dt = time.perf_counter() - t
    log("decode T=1: %.2f ms/token, %.1f tok/s (pos %d)" % (dt / n * 1e3, n / dt, m.pos))
    for T in range(2, Q.TMAX + 1):
        ids = [tok] * T
        m.forward(ids)
        t = time.perf_counter()
        for _ in range(10):
            m.forward(ids)
            m.pos -= T
        log("step T=%d: %.2f ms" % (T, (time.perf_counter() - t) / 10 * 1e3))
    return out


def spec(m, n, kd, plain=None, log=print):
    m.reset()
    m.prefill(PROMPT, kd=kd)
    got = [m.tok]
    steps = 0
    for _ in range(3):                                  # records the graphs
        got += m.spec_step(kd)
        steps += 1
    t = time.perf_counter()
    n0 = len(got)
    while len(got) < n:
        got += m.spec_step(kd)
        steps += 1
    dt = time.perf_counter() - t
    log("MTP k=%d: %.1f tok/s, %.2f tokens/step over %d steps (pos %d)" % (
        kd, (len(got) - n0) / dt, (len(got) - 1) / steps, steps, m.pos))
    if plain is not None:
        k = min(len(plain), len(got))
        same = plain[:k] == got[:k]
        log("MTP output == plain greedy on %d tokens: %s" % (k, same))
        if not same:
            j = next(i for i in range(k) if plain[i] != got[i])
            log("  first difference at %d: plain %s mtp %s" % (j, plain[j:j + 5], got[j:j + 5]))
    return got


def bench(m, path, names, kd, gen=256, log=print):
    """the same token-id prompts as kindi-results vbench.py: prefill tok/s, then gen tokens (greedy, MTP kd drafts or
    plain), write tok/s = (gen - 1) / time after the first token"""
    P = json.load(open(path))
    outs = {}
    for n in names:
        ids = P[n]
        m.reset()
        t = time.perf_counter()
        top = m.prefill(ids, kd=kd)
        m.dev.sync()
        tp = time.perf_counter() - t
        out = [int(top[-1])]
        t = time.perf_counter()
        if kd:
            while len(out) < gen:
                out += m.spec_step(kd)
        else:
            tok = out[0]
            while len(out) < gen:
                tok = int(m.forward([tok])[0])
                out.append(tok)
        tw = time.perf_counter() - t
        log(json.dumps({"name": n, "prompt": len(ids), "ttft": round(tp, 2), "prefill_tps": round(len(ids) / tp),
                        "gen": len(out), "write_tps": round((len(out) - 1) / tw, 1), "mtp": kd}))
        outs[n] = out[:gen]
    return outs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kindi arc", description="Kindi on Intel Arc (Xe2): Qwen3.8-27B GGUF, token "
                                 "gate against llama.cpp, decode and MTP speed, prompt bench")
    ap.add_argument("model")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--tie", type=float, default=0.35)
    ap.add_argument("--speed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--spec", type=str, default="", help="draft counts, e.g. 2,3,4")
    ap.add_argument("--taps", default="", help="save the residual rows of the first reference prompt here (.npy)")
    ap.add_argument("--bench", default="", help="prompts.json (token ids by name)")
    ap.add_argument("--names", default="prose2k,code2k,prose16k,code16k")
    ap.add_argument("--bench-k", default="2", help="MTP draft counts for --bench (0 = plain)")
    ap.add_argument("--gen", type=int, default=256, help="tokens written per --bench prompt")
    ap.add_argument("--ref", default=REF, help="gate rows (.jsonl), comma-separated")
    a = ap.parse_args(argv)
    m = Q.Model(a.model, ctx=a.ctx)
    print(json.dumps({"config": {"TP": Q.TP, "BT": Q.GBT, "PFS": Q.PFS, "FA": Q.FA, "GDN_SCAN": Q.GDN_SCAN, "PF": Q.PF, "PB": Q.PB, "PCFG": list(m._pcfg()), "KQLRF": Q.KQLRF, "FAX": m._fax(), "CONVPF": m._convpf(), "PA": Q.PA, "KB2": Q.KB2,
                                 "GI": Q.GI, "KT": Q.KT, "KB": Q.KBK,
                                 "ctx": a.ctx}}), flush=True)
    if a.taps:
        ids = json.loads(open(REF).readline())["ids"]
        np.save(a.taps, m.taps(ids))
    ok = True
    if a.gate:
        ok = gate(m, a.tie, refs=a.ref.split(","))
    plain = speed(m, a.speed) if a.speed else None
    for kd in [int(x) for x in a.spec.split(",") if x]:
        spec(m, max(a.speed, 128), kd, plain)
    if a.bench:
        res = {}
        for kd in [int(x) for x in a.bench_k.split(",")]:
            res[kd] = bench(m, a.bench, a.names.split(","), kd, gen=a.gen)
        if 0 in res:                          # greedy MTP output against the plain one: tokens until the first change
            for kd, o in res.items():
                for n in o if kd else ():
                    same = next((i for i, (x, y) in enumerate(zip(o[n], res[0][n])) if x != y), len(o[n]))
                    print(json.dumps({"name": n, "mtp": kd, "same_as_plain": same, "of": len(o[n])}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
