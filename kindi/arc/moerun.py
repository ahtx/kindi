"""Kindi on Intel Arc, the qwen35moe models (Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B): the token gate against the
shipped llama.cpp reference of the same file (teacher-forced, two-sided near-tie rule), decode / MTP speed and the
prompt bench of kindi/arc/run.py.

python -m kindi.arc.moerun MODEL.gguf [--gate] [--speed N] [--spec 2] [--bench prompts.json] [--ctx N]

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from kindi.arc import qwen35 as Q
from kindi.arc import qwen35moe as M
from kindi.arc import run as R

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def default_ref(path):
    n = os.path.basename(path).lower()
    return os.path.join(HERE, "reference-ornith-1.5-35b-a3b.jsonl" if "ornith" in n else
                        "reference-qwen36-35b-a3b.jsonl")


def probe(m, ref, spec, log=print):
    """Kindi's top-2 (ids, gap) at chosen gate rows, teacher-forced as the gate runs them: spec "PROMPT:POS,..." """
    rows = [json.loads(line) for line in open(ref) if line.strip()]
    want = {}
    for x in spec.split(","):
        n, p = (int(v) for v in x.split(":"))
        want.setdefault(n, []).append(p)
    for n, poss in want.items():
        r = rows[n]
        gen = [g["id"] for g in r["gen"]]
        m.reset()
        _, lg = m.prefill(r["ids"], logits_last=True)
        lgs = [lg[-1]]
        for i in range(0, max(poss), Q.TMAX):
            chunk = gen[i:min(i + Q.TMAX, max(poss))]
            _, lg = m.forward(chunk, logits=True)
            lgs += list(lg)
        for p in poss:
            row = np.asarray(lgs[p], np.float64)
            o = np.argsort(-row)[:2]
            log(json.dumps({"probe": "%d:%d" % (n, p), "ref": gen[p], "ref_top": r["gen"][p].get("top"),
                            "kindi_top2": [int(o[0]), int(o[1])], "kindi_gap": round(float(row[o[0]] - row[o[1]]), 4)}))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kindi.arc.moerun")
    ap.add_argument("model")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--tie", type=float, default=0.35)
    ap.add_argument("--gate-tp", default="", help="run the gate once per prompt chunk size, e.g. 256,5 (at most the "
                    "loaded KINDI_ARC_TP)")
    ap.add_argument("--speed", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--spec", type=str, default="", help="draft counts, e.g. 2,3")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--taps", default="", help="save the residual rows of the first gate prompt here (.npy)")
    ap.add_argument("--bench", default="", help="prompts.json (token ids by name)")
    ap.add_argument("--names", default="code2k,prose4k")
    ap.add_argument("--bench-k", default="0", help="MTP draft counts for --bench (0 = plain)")
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--pf", default="", help="bench once per prompt configuration MOE_PF:TP, e.g. gather:1024,dpas:256 "
                    "(TP at most the loaded KINDI_ARC_TP); the gate runs in the first one")
    ap.add_argument("--probe", default="", help="print Kindi's top-2 and gap at gate rows PROMPT:POS,... ")
    ap.add_argument("--ref", default="", help="gate rows (.jsonl), comma-separated (default: the file's shipped one)")
    a = ap.parse_args(argv)
    t0 = time.time()
    m = M.Model(a.model, ctx=a.ctx, mtp=not a.no_mtp)
    print(json.dumps({"config": {"TP": Q.TP, "TMAX": Q.TMAX, "PFS": Q.PFS, "ctx": a.ctx, "load_s": round(time.time() - t0),
                                 "card_gb": round(m.dev.allocated / 1e9, 2), "mtp": bool(m.mtp)}}), flush=True)
    ref = a.ref or default_ref(a.model)
    if a.taps:
        ids = json.loads(open(ref.split(",")[0]).readline())["ids"]
        np.save(a.taps, m.taps(ids))
        print("taps ->", a.taps, flush=True)
    ok = True
    pfs = [(x.split(":")[0], int(x.split(":")[1])) for x in a.pf.split(",") if x]

    def use(pf, tp):
        assert tp <= tp_load, (tp, tp_load)
        M.MOE_PF, Q.TP = pf, tp
        m.graphs.clear()                  # the recorded lists hold the old prompt path
        m.reset()
        print(json.dumps({"pf": pf, "tp": tp}), flush=True)
    tp_load = Q.TP
    if pfs:
        use(*pfs[0])
    if a.probe:
        probe(m, ref.split(",")[0], a.probe)
    if a.gate:
        tp0 = Q.TP
        for tp in [int(x) for x in a.gate_tp.split(",") if x] or [tp0]:
            assert tp <= tp0, (tp, tp0)
            Q.TP = tp                     # the prompt chunk of prefill(); the buffers are sized for the loaded TP
            m.reset()
            print(json.dumps({"gate_tp": tp}), flush=True)
            ok = R.gate(m, a.tie, refs=ref.split(",")) and ok
        Q.TP = tp0
        m.graphs.clear()
    plain = R.speed(m, a.speed) if a.speed else None
    for kd in [int(x) for x in a.spec.split(",") if x]:
        if m.mtp:
            R.spec(m, max(a.speed, 128), kd, plain)
    for i, (pf, tp) in enumerate(pfs or [(M.MOE_PF, Q.TP)]):
        if not a.bench:
            break
        if pfs:
            use(pf, tp)
        for kd in [int(x) for x in a.bench_k.split(",")]:
            if kd == 0 or m.mtp:
                R.bench(m, a.bench, a.names.split(","), kd, gen=a.gen)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
