"""MTP (DSpark) draft acceptance against the GPU target, measured without committing.

Method: prefill the prompt on the device engine, decode N tokens greedily with
forward(T=1), recording every token and the target's pre-head HC state. Then
replay the same positions through the MTP drafter (its own sliding-window KV,
warmed exactly as the TPP path does), draft K tokens at each position, and
compare each draft with the target's real greedy continuation.

Nothing speculative is committed: the MTP cache is snapshotted before each draft
and restored after, so no target KV rollback is needed. Outputs per-draft-index
conditional acceptance, the mean accepted prefix, and a cost model using the
measured MTP step time and the measured verify(T=k+1) time.

Usage:
  python tools/mtp_accept.py --ids 100,101,... --max 32 --k 4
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
from dsv4_mtp import MTPModel


def t32(a):
    return torch.from_numpy(np.ascontiguousarray(np.asarray(a, dtype=np.float32)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--mtp", default=os.environ.get(
        "KINDI_DSV4_MTP",
        r"E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf"))
    ap.add_argument("--ids", default="", help="prompt token ids, comma separated")
    ap.add_argument("--prompt", default="The history of the Roman Empire spans more than a thousand years.")
    ap.add_argument("--max", type=int, default=32, help="greedy tokens to decode")
    ap.add_argument("--k", type=int, default=4, help="drafts per round")
    ap.add_argument("--prompt-chunk", type=int, default=64)
    ap.add_argument("--xs", type=float, default=0.0)
    ap.add_argument("--maxpos", type=int, default=4096)
    a = ap.parse_args()

    prompt = [int(v) for v in a.ids.split(",") if v.strip()]
    if not prompt:
        from kindi.dsv4_tokenizer import Tokenizer
        prompt = Tokenizer(a.model).encode(a.prompt, bos=True)
    P = len(prompt)
    print("prompt %d tokens" % P, flush=True)
    e = DevEngine(a.model, xstore_gb=a.xs, maxpos=a.maxpos)
    mtp = MTPModel(e, a.mtp)
    H, hc = e.c["hidden"], int(e.c.get("hc", 4))

    # ---- prompt: logits and the HC state of every position (serial, matching the
    # TPP path: batched verify states can drift from single-token states)
    lgs, hs = None, []
    t0 = time.perf_counter()
    for i, tok in enumerate(prompt):
        e.pos = i
        lg, h = e.forward(int(tok), want_h=True)
        lgs, hs = lg, hs + [t32(h)]
    print("prefill: %d tokens serial, %.2f s" % (P, time.perf_counter() - t0), flush=True)

    # ---- greedy decode, keeping every token and HC state
    toks, hids = [], []
    last = lgs[-1] if lgs.dim() > 1 else lgs
    t = int(torch.argmax(last))
    t0 = time.perf_counter()
    for i in range(a.max):
        e.pos = P + i
        lg, h = e.forward(t, want_h=True)
        toks.append(t)
        hids.append(t32(h))
        t = int(torch.argmax(lg))
    dt = time.perf_counter() - t0
    print("target decode: %d tokens in %.2f s (%.3f s/token)"
          % (a.max, dt, dt / a.max), flush=True)

    # ---- warm the MTP cache over the prompt, exactly as TPP prefill does
    t0 = time.perf_counter()
    prev = torch.zeros(hc, H)
    for i, tok in enumerate(prompt):
        mtp.forward(int(tok), i, hs[i - 1] if i > 0 else prev)
    mtp_warm = time.perf_counter() - t0

    # ---- draft/replay; nothing committed, MTP cache restored every position
    hit, seen, prefixes = [0] * a.k, [0] * a.k, []
    mtp_s = 0.0
    for j in range(len(toks) - a.k):
        p = P + j
        hp = hids[j - 1] if j > 0 else hs[-1]
        snap = mtp.cache.clone()
        t1 = time.perf_counter()
        h, tok = hp, toks[j]
        drafts = []
        lg0 = None
        for i in range(a.k):
            lg, x = mtp.forward(tok, p + i, h)
            if i == 0:
                lg0 = lg
            tok = int(torch.argmax(lg))
            drafts.append(tok)
            h = x
        mtp_s += time.perf_counter() - t1
        if j < 3:
            print("round %d: p=%d tok=%d |h|=%.2f | target %s | drafts %s | mtp top5 %s"
                  % (j, p, toks[j], float(hp.norm()), toks[j + 1:j + 1 + a.k], drafts,
                     torch.topk(lg0, 5).indices.tolist()), flush=True)
        mtp.cache.copy_(snap)
        mtp.forward(toks[j], p, hp)          # keep only the true step
        a_ok = 0
        for i, d in enumerate(drafts):
            if a_ok != i:
                continue                       # conditional acceptance only
            seen[i] += 1
            if d == toks[j + 1 + i]:
                hit[i] += 1
                a_ok = i + 1
        prefixes.append(a_ok)

    rounds = len(prefixes)
    mtp_step = mtp_s / max(1, rounds * a.k)
    print("mtp: %.2f s warm (%d steps), %.3f s/draft over %d rounds"
          % (mtp_warm, P, mtp_step, rounds), flush=True)
    print("acceptance by draft index (conditional):", flush=True)
    for i in range(a.k):
        print("  draft %d: %d/%d = %.1f%%" % (i, hit[i], seen[i],
                                              100.0 * hit[i] / max(1, seen[i])), flush=True)

    # ---- real verify(T=k+1) cost at one fixed position, same tokens each time.
    # The verify mutates KV/compressor state, so restore the snapshot between the
    # k measurements or each one runs on a growing, inconsistent cache.
    e.pos = P + a.max
    snap = e._spec_snapshot()
    ver_k = {}
    for k in range(1, a.k + 1):
        e._spec_restore(snap)
        e.pos = P + a.max
        t1 = time.perf_counter()
        e.verify([t] + toks[:k], want_h=True)
        ver_k[k] = time.perf_counter() - t1

    plain = dt / a.max
    print("plain: %.3f s/token (%.2f tok/s)" % (plain, 1.0 / plain), flush=True)
    for k in range(1, a.k + 1):
        mp = sum(min(p, k) for p in prefixes) / max(1, len(prefixes))
        spt = (k * mtp_step + ver_k[k]) / (1.0 + mp)
        print("k=%d: mean prefix %.2f, verify %.2f s, projected %.3f s/token "
              "(%.2f tok/s, %.2fx)" % (k, mp, ver_k[k], spt, 1.0 / spt, plain / spt),
              flush=True)
    e.close()
    mtp.close()


if __name__ == "__main__":
    main()
