"""Subprocess driver for test_inkling2_hostcap_reuse: one engine under the environment given, then conversation reuse through the
Kindi backend's public generate() (fresh prompt -> rewind follow-up -> block-cache restore from disk) and short prefill tails
through _prepare_prompt (1- and 2-row windows after a block restore / on a continued state). Every request's last-row
logits, greedy text and prep path go to <out>.npz / <out>.json. argv: out_prefix"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
d = tempfile.mkdtemp(prefix="hostcap_reuse_")
os.environ["INK2_CONV_DIR"] = d
os.environ["INK2_CONV_RAM_MB"] = "1"          # a block is larger than the RAM tier: restores are read from the NVMe files
os.environ["INK2_CONV_DISK_MB"] = "8192"
from kindi.server import Kindi

out = sys.argv[1]
K = Kindi({"inkling_engine": "p4", "pack": os.path.expanduser(os.environ.get("INK2_TEST_PACK", "~/.kindi/pack-gsq")), "ctx": 8192}, log=lambda *a, **kw: None)
b = K.nanbeige
e = b.eng
b.park_max = 0
assert b.blocks is not None, "block cache is off"
doc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "README.md")).read()[:9000]
logits, rep = {}, {"paths": {}, "cached": {}, "text": {}}
real_prep = b._prepare_prompt
cur = [None]


def spy(ids):
    r = real_prep(ids)
    logits[cur[0]] = e.xp.asnumpy(r[0]).astype(np.float32).copy()
    return r


b._prepare_prompt = spy


def ask(name, messages, n=6):
    cur[0] = name
    done = None
    for kind, payload in b.generate(K, {"messages": messages, "temperature": 0, "max_tokens": n}):
        if kind == "done":
            done = payload
    u = done["usage"]
    rep["cached"][name] = u["prompt_tokens_details"]["cached_tokens"]
    rep["paths"][name] = done["timing"]["prep"]["path"]
    rep["text"][name] = done["content"] + done["reasoning"]


def prep(name, ids):
    cur[0] = name
    r = spy(ids)
    b.active_tokens = list(ids)
    rep["cached"][name] = r[1]
    rep["paths"][name] = b.prep_times["path"]
    rep["text"][name] = int(logits[name].argmax())


def drop_active():
    b.blocks.flush()                   # block files are written asynchronously: a restore sees only what is on disk
    b.active_tokens, b.tail_ckpt = [], None
    e.reset()


u1 = [{"role": "user", "content": doc + "\nSummarise in one line."}]
u2 = u1 + [{"role": "assistant", "content": "Done: a short summary that is not what was generated."},
           {"role": "user", "content": "And now the risks? " + "Consider the engine caches and kernels in detail. " * 12}]
ask("fresh", u1)                       # prompt > 2 blocks: block files are written as the prompt is read
ask("rewind", u2)                      # re-rendered reply: ring/conv rewind to the end of the previous prompt
drop_active()
ask("blocks", u2)                      # nothing active: whole blocks restored from the files, the rest is read
rep["block_health"] = b.blocks.health()

ids = [int(t) for t in b.tok.encode(doc)][:2200]
P = 2048
drop_active()
prep("seed", ids[:P])                  # writes blocks 0..1 of this prompt (or restores them)
drop_active()
prep("blk_tail1", ids[:P + 1])         # 2 blocks restored, 1-row tail (single replay)
prep("act_tail1", ids[:P + 2])         # continued state, 1-row tail
prep("act_tail2", ids[:P + 4])         # continued state, 2-row window
prep("act_tail1b", ids[:P + 5])
drop_active()
prep("blk_tail2", ids[:P + 2])         # 2 blocks restored, 2-row tail
np.savez(out + ".npz", **logits)
rep["hostcap"] = e.hostcap.stats() if getattr(e, "hostcap", None) else None
rep["hostcap_err"] = e.hostcap.err if getattr(e, "hostcap", None) else None
json.dump(rep, open(out + ".json", "w"))
shutil.rmtree(d, True)
print(json.dumps(rep))
