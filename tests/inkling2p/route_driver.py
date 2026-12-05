"""Subprocess driver for test_inkling2_route_exp: prefill + greedy replay under several route configs in ONE engine (the route_trim
kernel reads its config on the device, so the captured graphs need no recapture). argv: out_prefix"""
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
ids = [int(t) for t in b.tok.encode(text)][:200]
CFGS = [("base", {})] if e.route_cfg is None else [("base", {}), ("k6", dict(k=6)), ("loops876", dict(loops=(8, 7, 6))), ("p90", dict(p=0.9)), ("p80", dict(p=0.8))]
res, stats = {}, {}
for name, kw in CFGS:
    if e.route_cfg is not None:
        e.route_config(**kw)
    b.active_tokens = []
    lg, _, _, _ = b._prepare_prompt(ids)
    rows = [e.xp.asnumpy(lg).astype(np.float32)]
    tok = int(rows[0].argmax())
    for _ in range(12):
        l = e.xp.asnumpy(e.replay(tok)).astype(np.float32)
        rows.append(l)
        tok = int(l.argmax())
    res[name] = np.stack(rows)
    if e.route_cfg is not None:
        avg, per = e.route_stats()
        stats[name] = dict(avg=avg, per_visit=[round(float(x), 3) for x in per])
np.savez(out + ".npz", **res)
json.dump(stats, open(out + ".json", "w"))
print(json.dumps(stats))
