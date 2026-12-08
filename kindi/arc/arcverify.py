"""`kindi verify` for an Intel Arc pack (backends kindi_arc and kindi_arc_inkling): the token gate of the pack's
model on the card, teacher-forced against the llama.cpp rows shipped with Kindi, with the two-sided near-tie rule
and the third witness (kindi/verify.py near_tie):

  qwen3.8-27b          kindi/arc/run.py gate, kindi/reference-qwen38-27b.jsonl
  qwen36-35b-a3b       the same gate on kindi/arc/qwen35moe.py, kindi/reference-qwen36-35b-a3b.jsonl
  ornith-1.5-35b-a3b   the same, kindi/reference-ornith-1.5-35b-a3b.jsonl (+ its fp32 witness file)
  qwen4-35b-a3b        the same gate on kindi/arc/qwen4.py, kindi/reference-qwen4-35b-a3b.jsonl
  inkling-2-mini       kindi/arc/inkrun.py gate (prompt path and decode kernels), kindi/reference-inkling2-mini.json

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import json
import os
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIE = 0.35
REFS = {"qwen3.8-27b": "reference-qwen38-27b.jsonl", "qwen36-35b-a3b": "reference-qwen36-35b-a3b.jsonl",
        "ornith-1.5-35b-a3b": "reference-ornith-1.5-35b-a3b.jsonl", "inkling-2-mini": "reference-inkling2-mini.json",
        "qwen4-35b-a3b": "reference-qwen4-35b-a3b.jsonl"}


def run(cfg, man, log=print):
    mid = man.get("model_id")
    if mid not in REFS:
        log("no reference for %r on the Arc engine in this version of Kindi" % mid)
        return 2
    path, ref = man["model_path"], os.path.join(HERE, REFS[mid])
    t0 = time.time()
    if mid == "inkling-2-mini":
        from . import inkling as I
        from .inkrun import gate
        m = I.Model(path, ctx=4096, log=log)
        cases = json.load(open(ref))["cases"]
        ok = gate(m, cases, TIE, log=log, pf=True) and gate(m, cases, TIE, log=log, pf=False)
    else:
        from .run import gate
        if mid == "qwen3.8-27b":
            from .qwen35 import Model
            m = Model(path, ctx=8192, log=log)
        elif mid == "qwen4-35b-a3b":
            from .qwen4 import Model
            m = Model(path, ctx=8192, log=log)
        else:
            from .qwen35moe import Model
            m = Model(path, ctx=8192, mtp=False, log=log)
        ok = gate(m, TIE, log=log, refs=(ref,))
    log("%s: %s on the Intel Arc engine (%.0f s)" % ("PASS" if ok else "FAIL", mid, time.time() - t0))
    return 0 if ok else 1
