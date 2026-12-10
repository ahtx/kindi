"""Exact speculative decode on the GPU engine: suffix proposals + target verify.

Runs arm A (target-only greedy) and arm B (speculative) from the same prefill,
then compares every generated token id. The spec's gate: zero ID mismatches; a
speed number is only meaningful if parity holds.

  python tools/spec_decode.py --mode both --tokens 32 --k 8
  python tools/spec_decode.py --mode both --prompt "<repetitive code>" --tokens 64 --k 8
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "hip_moe"))

import numpy as np
import torch

from dsv4_gpu_device import DevEngine

CODE = """\
def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mul(a, b):
    return a * b

def div(a, b):
"""


def prefill(e, ids, chunk):
    lgs = None
    for s in range(0, len(ids), chunk):
        e.pos = s
        lgs = e.verify(ids[s:s + chunk])
    last = lgs[-1] if lgs.dim() > 1 else lgs
    return int(torch.argmax(last))


def target_decode(e, ids, n, chunk):
    t = prefill(e, ids, chunk)
    out = []
    t0 = time.perf_counter()
    for i in range(n):
        e.pos = len(ids) + i
        lg = e.forward(t)
        out.append(t)
        t = int(torch.argmax(lg))
    return t, out, time.perf_counter() - t0


def spec_decode(e, ids, n, k, chunk):
    t = prefill(e, ids, chunk)
    hist = list(ids) + [t]          # t is committed at position len(ids)
    t0 = time.perf_counter()
    out, st = e.speculate(hist, max(0, n - 1), k, t, len(ids))
    dt = time.perf_counter() - t0
    return t, out, dt, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--ids", default="", help="prompt token ids, comma separated")
    ap.add_argument("--prompt", default=CODE)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--ks", default="", help="comma list: sweep k (e.g. 2,4,8), one prefill each")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--xs", type=float, default=0.0)
    ap.add_argument("--maxpos", type=int, default=4096)
    ap.add_argument("--mode", choices=("both", "target", "spec"), default="both")
    ap.add_argument("--dump", default="", help="save ids/timings to this .npz")
    a = ap.parse_args()

    ids = [int(v) for v in a.ids.split(",") if v.strip()]
    if not ids:
        from kindi.dsv4_tokenizer import Tokenizer
        ids = Tokenizer(a.model).encode(a.prompt, bos=True)
    print("prompt %d tokens, generate %d, k=%d" % (len(ids), a.tokens, a.k), flush=True)

    e = DevEngine(a.model, xstore_gb=a.xs, maxpos=a.maxpos)
    res = {}
    if a.mode in ("both", "target"):
        t0, tout, tdt = target_decode(e, ids, a.tokens, a.chunk)
        e.reset()
        res["target"] = np.asarray(tout)
        print("target: %d tokens in %.2f s (%.2f tok/s) ids %s"
              % (len(tout), tdt, len(tout) / tdt, tout[:8]), flush=True)
        res["target_s"] = np.asarray([tdt])
    if a.mode in ("both", "spec"):
        ks = [int(v) for v in a.ks.split(",") if v.strip()] or [a.k]
        for ki, kk in enumerate(ks):
            if a.mode == "both" or ki > 0:
                e.reset()
            t0, sout, sdt, st = spec_decode(e, ids, a.tokens, kk, a.chunk)
            res["spec"] = np.asarray(sout)
            res["spec_s"] = np.asarray([sdt])
            print("spec(k=%d): %d tokens in %.2f s (%.2f tok/s) ids %s"
                  % (kk, len(sout), sdt, len(sout) / sdt, sout[:8]), flush=True)
            print("        rounds %d (%d proposed), drafts %d, accepted %d (%.2f/round, "
                  "%.1f%%), replays %d, verify %.2f s, propose %.2f s"
                  % (st["rounds"], st["proposed"], st["drafts"], st["accepted"],
                     st["accepted"] / max(1, st["rounds"]),
                     100.0 * st["accepted"] / max(1, st["drafts"]), st["replays"],
                     st["t_ver"], st["t_prop"]), flush=True)
            if a.mode == "both":
                ok = (len(res["target"]) - 1 == len(sout)
                      and np.array_equal(res["target"][1:], sout))
                n_ok = int((res["target"][1:len(sout) + 1] == sout).sum())
                print("PARITY(k=%d): %s (%d/%d ids, first diff %s)"
                      % (kk, "EXACT" if ok else "MISMATCH", n_ok, len(sout),
                         "none" if ok else int(np.argmax(
                             res["target"][1:len(sout) + 1] != sout))), flush=True)
                res["parity"] = np.asarray([1 if ok else 0])
    if a.dump:
        np.savez(a.dump, ids=np.asarray(ids), **res)
        print("saved %s" % a.dump, flush=True)
    e.close()


if __name__ == "__main__":
    main()
