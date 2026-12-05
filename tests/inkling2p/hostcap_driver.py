"""Subprocess driver for test_inkling2_hostcap: load the engine under the environment given, prefill a fixed text through the
backend's public _prepare_prompt, greedy-decode NSTEP tokens through the captured graph, save every step's logits and a RSS /
hostcap report. argv: out_prefix"""
import json
import os
import re
import sys
import time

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
ids = [int(t) for t in b.tok.encode(text)][:int(os.environ.get("NPROMPT", "600"))]
t0 = time.perf_counter()
lg, _, _, _ = b._prepare_prompt(ids)
rows = [e.xp.asnumpy(lg).astype(np.float32)]
t_prefill = time.perf_counter() - t0
tok = int(rows[0].argmax())
t0 = time.perf_counter()
for _ in range(int(os.environ.get("NSTEP", "24"))):
    l = e.xp.asnumpy(e.replay(tok)).astype(np.float32)
    rows.append(l)
    tok = int(l.argmax())
t_dec = time.perf_counter() - t0
np.save(out + ".npy", np.stack(rows))
rss = {}
for line in open("/proc/self/smaps_rollup"):
    m = re.match(r"(\w+):\s+(\d+) kB", line)
    if m:
        rss[m.group(1)] = int(m.group(2)) // 1024
def gguf_resident_mib():
    """page-cache residency of the GGUF (mincore on a fresh read-only mapping)"""
    import ctypes, mmap
    path = e.g.path
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        n = len(mm)
        addr = ctypes.addressof(ctypes.c_char.from_buffer_copy(b"")) if False else None
        import numpy as _np
        base = _np.frombuffer(mm, _np.uint8).ctypes.data
        pages = (n + 4095) // 4096
        vec = (ctypes.c_ubyte * pages)()
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        assert libc.mincore(ctypes.c_void_p(base), ctypes.c_size_t(n), vec) == 0
        res = sum(v & 1 for v in vec) * 4096 // (1 << 20)
        del _np
    return res


rep = dict(gguf_resident_mib=gguf_resident_mib(), rss_mib=rss.get("Rss"), anon_mib=rss.get("Anonymous"), prefill_s=t_prefill, decode_tok_s=int(os.environ.get("NSTEP", "24")) / t_dec,
           hostcap=(e.hostcap.stats() if getattr(e, "hostcap", None) else None), hostcap_err=(e.hostcap.err if getattr(e, "hostcap", None) else None),
           next_tokens=[int(r.argmax()) for r in rows])
json.dump(rep, open(out + ".json", "w"))
print(json.dumps(rep))
