"""Subprocess driver for test_inkling2_route_mode: PUBLIC path only (Kindi backend _prepare_prompt = what the server calls for every
prompt, then eng.replay = the captured decode graph).  Env INK2_ROUTE_MODE selects the mode.  argv: out_prefix
Two prompts are prefilled back to back (the trim must be re-armed after each prefill); per prompt it records the prefill logits (must be
the exact-routing logits in every mode), 12 greedy decode logits and the mean experts kept per visit during those 12 decode steps."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kindi.server import Kindi

out = sys.argv[1]
K = Kindi({"inkling_engine": "p4", "pack": os.path.expanduser(os.environ.get("INK2_TEST_PACK", "~/.kindi/pack-gsq")), "ctx": 4096}, log=lambda *a, **kw: None)
b = K.nanbeige
b.cache_on = False
b.blocks = None
b.park_max = 0
e = b.eng
text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "quality_text.txt")).read()
all_ids = [int(t) for t in b.tok.encode(text)]
res, stats = {}, {"mode": getattr(e, "route_mode", None), "has_cfg": e.route_cfg is not None}
for name, ids in (("p1", all_ids[:200]), ("p2", all_ids[300:480])):
    b.active_tokens = []
    lg, _, _, _ = b._prepare_prompt(ids)
    rows = [e.xp.asnumpy(lg).astype(np.float32)]
    res[name + "_prefill"] = rows[0]
    tok = int(rows[0].argmax())
    for _ in range(12):
        l = e.xp.asnumpy(e.replay(tok)).astype(np.float32)
        rows.append(l)
        tok = int(l.argmax())
    res[name + "_decode"] = np.stack(rows[1:])
    if e.route_cfg is not None:
        avg, per = e.route_stats()
        stats[name] = dict(avg=avg, per_visit=[round(float(x), 3) for x in per])
np.savez(out + ".npz", **res)
json.dump(stats, open(out + ".json", "w"))
print(json.dumps(stats))
