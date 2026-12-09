"""Full regression test for the Windows/AMD port.

Runs every verified path and prints a PASS/FAIL table. Each engine step runs in
its own process because the TP engine's VRAM is not fully released between
loads in one process (measured earlier).

    python tools/full_test.py
"""
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
PACK2 = os.path.expanduser(r"~\.kindi\pack_bonsai")
PACK27 = os.path.expanduser(r"~\.kindi\pack_bonsai27")
KRAKEN = os.path.join(os.environ.get("TEMP", ""), "opencode", "kraken-x")

rows = []


def record(name, ok, detail):
    rows.append((name, "PASS" if ok else "FAIL", detail))
    print("%-34s %-4s %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)


def run(args, env=None):
    e = dict(os.environ)
    e["PYTHONPATH"] = ROOT
    e.setdefault("PATH", r"C:\Strawberry\c\bin;" + os.environ.get("PATH", ""))
    if env:
        e.update(env)
    return subprocess.run(args, cwd=ROOT, env=e, capture_output=True, text=True)


def child(name, code, env):
    t0 = time.time()
    p = run([PY, "-c", code], env)
    out = (p.stdout or "") + (p.stderr or "")
    m = re.search(r"RESULT:(.*)", out)
    return m.group(1).strip() if m else ("ERR " + out.strip().splitlines()[-1][:120] if out.strip() else "no output"), time.time() - t0


# ---------------------------------------------------------------- backend
p = run([PY, "-m", "kindi_hip", "probe"])
ok = "gfx1031" in p.stdout and "largeBar=True" in p.stdout
hip = re.search(r"HIP runtime\s*:\s*(\S+)", p.stdout)
record("probe", ok, (hip.group(1) if hip else "") + " largeBar=True" if ok else "see output")

p = run([PY, "-m", "kindi_hip", "smoke"])
passes = len(re.findall(r"\[PASS\]", p.stdout))
record("smoke", passes == 16, "%d/16 checks" % passes)

# ---------------------------------------------------------------- oracles
p = run([PY, os.path.join(HERE, "rv32_check.py")])
m = re.search(r"(\d+)/200 ternary dots and (\d+)/200", p.stdout)
record("rv32 oracle", bool(m) and m.group(1) == "200" and m.group(2) == "200",
       m.group(0) if m else "failed")

from kindi import kv_turbo as KT  # noqa: E402
r128 = KT.selftest(128)
r256 = KT.selftest(256)
r576 = KT.selftest(576)
ok = (abs(r256["max_ip_rel_err"]) < 1e-3 and r256["rot4_bytes"] == 112
      and r576["rot4_bytes"] == 252 and abs(r256["rot4_rel_mse"] - 0.0326) < 0.01)
record("kv codec selftest", ok,
       "d=256 rot4 112B relMSE %.4f | d=576 252B | orth %.1e"
       % (r256["rot4_rel_mse"], r256["max_ip_rel_err"]))

p = run([PY, os.path.join(HERE, "..", "kindi", "kv_turbo.py")]) if False else None
# real-vector + end-to-end checks run against the model below

# ---------------------------------------------------------------- 2B engine
code2b = r'''
import os,sys
os.add_dll_directory(r"C:\Strawberry\c\bin"); sys.path.insert(0, r"%s")
from kindi_hip import install; install()
from kindi.engine import make_engine
import cupy as cp
e=make_engine(r"%s", ctx=4096); sync=cp.cuda.Device().synchronize
toks=[1000+i%%1000 for i in range(512)]
e.reset(); sync(); t0=__import__("time").perf_counter(); e.feed_batch(toks,0); sync(); t1=__import__("time").perf_counter()
for i in range(8): e.step(1000+i,512+i)
sync(); t2=__import__("time").perf_counter()
print("RESULT:prefill %%.0f tok/s decode %%.0f tok/s" %% (512/(t1-t0), 8/(t2-t1)))
''' % (ROOT, PACK2)
d, dt = child("bonsai 2B (dual layout)", code2b, {"KINDI_PACK": PACK2, "KINDI_CTX": "4096"})
m = re.search(r"prefill (\d+) tok/s decode (\d+)", d)
record("bonsai 2B prefill/decode", bool(m) and int(m.group(1)) > 4000 and int(m.group(2)) > 180, d)

p = run([PY, "-m", "kindi_hip", "verify"], {"KINDI_PACK": PACK2, "KINDI_CTX": "4096"})
ok = "ALL PASS" in p.stdout
m = re.search(r"ALL PASS[^\n]*", p.stdout)
record("bonsai 2B verify (llama.cpp)", ok, m.group(0) if m else "not all pass")

# ---------------------------------------------------------------- 27B engine
code27 = r'''
import os,sys
os.add_dll_directory(r"C:\Strawberry\c\bin"); sys.path.insert(0, r"%s")
from kindi_hip import install; install()
from kindi.engine import make_engine
import cupy as cp
e=make_engine(r"%s", ctx=4096); sync=cp.cuda.Device().synchronize
toks=[1000+i%%1000 for i in range(512)]
e.reset(); sync(); t0=__import__("time").perf_counter(); e.feed_batch(toks,0); sync(); t1=__import__("time").perf_counter()
for i in range(8): e.step(1000+i,512+i)
sync(); t2=__import__("time").perf_counter()
print("RESULT:prefill %%.0f tok/s decode %%.0f tok/s" %% (512/(t1-t0), 8/(t2-t1)))
''' % (ROOT, PACK27)
d, dt = child("bonsai 27B (lane layout)", code27, {"KINDI_PACK": PACK27, "KINDI_CTX": "4096", "KINDI_G5L": "1"})
m = re.search(r"prefill (\d+) tok/s decode (\d+)", d)
record("bonsai 27B prefill/decode", bool(m) and int(m.group(1)) > 350 and int(m.group(2)) > 20, d)

# ---------------------------------------------------------------- end-to-end KL
codekl = r'''
import os,sys,numpy as np
os.add_dll_directory(r"C:\Strawberry\c\bin"); sys.path.insert(0, r"%s")
from kindi_hip import install; install()
from kindi.engine import make_engine
import cupy as cp
from kindi import kv_turbo as KT
KT.lib()
pack=r"%s"; PROMPT=[1000+i%%1000 for i in range(256)]; NEXT=1000; POS=256
def logits(e):
    e.step(NEXT, POS); return np.array(cp.asnumpy(e.ylog[:e.ylog_n]), np.float64)
def kl(p,q):
    p=np.exp(p-p.max()); p/=p.sum(); q=np.exp(q-q.max()); q/=q.sum()
    return float(np.sum(p*np.log((p+1e-12)/(q+1e-12))))
def requant(e,fmt):
    s=e.cards[0]; HD=s.HD; NB=HD//32
    for kvi in range(len(s.Kq)):
        for arr,sc in ((s.Kq[kvi],s.Kd[kvi]),(s.Vq[kvi],s.Vd[kvi])):
            q=cp.asnumpy(arr[:POS]).astype(np.float32); d=cp.asnumpy(sc[:POS]).astype(np.float32)
            x=(q.reshape(POS,s.NHKV,NB,32)*d[...,None]).reshape(POS,s.NHKV,HD)
            qi=np.empty((POS,s.NHKV,HD),np.int8); outs=np.empty((POS,s.NHKV,NB),np.float32)
            for p in range(POS):
                for h in range(s.NHKV):
                    kh=KT.dequant_row(KT.quant_row(x[p,h],kvi,h,fmt),HD,kvi,h,fmt)
                    z=kh.reshape(NB,32); am=np.abs(z).max(1); scl=am/127.0
                    qq=np.clip(np.rint(z/np.maximum(scl,1e-9)[:,None]),-127,127)
                    qi[p,h]=qq.reshape(-1).astype(np.int8); outs[p,h]=scl
            arr[:POS]=cp.asarray(qi); sc[:POS]=cp.asarray(outs.astype(np.float16))
    cp.cuda.Device().synchronize()
e=make_engine(pack, ctx=1024); e.feed_batch(PROMPT,0); cp.cuda.Device().synchronize(); la=logits(e)
del e; import gc; gc.collect(); cp.get_default_memory_pool().free_all_blocks(); cp.cuda.Device().synchronize()
e=make_engine(pack, ctx=1024); e.feed_batch(PROMPT,0); cp.cuda.Device().synchronize(); requant(e,"rot4ls"); lb=logits(e)
print("RESULT:KL %%.6f argmax %%s" %% (kl(la,lb), "match" if int(np.argmax(la))==int(np.argmax(lb)) else "DIFF"))
''' % (ROOT, PACK27)
d, dt = child("27B end-to-end KV KL", codekl, {"KINDI_PACK": PACK27, "KINDI_CTX": "1024"})
m = re.search(r"KL ([\d.]+) argmax (\w+)", d)
record("rot4ls end-to-end KL", bool(m) and float(m.group(1)) < 0.01 and m.group(2) == "match", d + " (%.0fs)" % dt)

# ---------------------------------------------------------------- MTP on the dp4a plans (27B)
PACKMTP = os.path.expanduser(r"~\.kindi\pack_bonsai27mtp")
if os.path.isfile(os.path.join(PACKMTP, "bonsai25-mtp.npz")):
    def mtp_run(mode):
        p = run([PY, os.path.join(HERE, "mtp27_check.py"), mode])
        m = re.search(r"hash=(\w+) tok_s=([\d.]+) passes=(\d+) drafted=(\d+) accepted=(\d+)", p.stdout)
        return (m.groups() if m else None), p
    a, pa = mtp_run("plain")
    b, pb = mtp_run("mtp")
    if a and b:
        ok = a[0] == b[0] and int(b[4]) > 0 and int(b[3]) > 0
        acc = 100.0 * int(b[4]) / max(1, int(b[3]))
        record("bonsai 27B MTP (dp4a)", ok,
               "tokens exact, %.0f%% accepted, %.1f tok/s (plain %.1f)" % (acc, float(b[1]), float(a[1])))
    else:
        record("bonsai 27B MTP (dp4a)", False, (pa.stdout + pa.stderr + pb.stdout + pb.stderr)[-160:])

# ---------------------------------------------------------------- report
print()
bad = [r for r in rows if r[1] == "FAIL"]
print("%d/%d checks PASS" % (len(rows) - len(bad), len(rows)))
sys.exit(1 if bad else 0)
