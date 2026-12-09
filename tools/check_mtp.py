"""Check the MTP drafter's top-1/top-5 agreement with the target over a greedy sequence.

At each position p>=1 the MTP is fed (token[p], target h[p-1]) and must predict the
target's argmax at p (i.e. token[p+1]). This is exactly llama.cpp's process()/draft()
pairing. Also measures the draft step time.

Run: python tools/check_mtp.py --ids 100 --steps 10 --xs 28 [--swap]
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "hip_moe"))

import torch

torch.set_grad_enabled(False)
from test_deepseek4_cpu import CpuModel
from dsv4_mtp import MTPModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="100")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--xs", type=float, default=28.0)
    ap.add_argument("--swap", action="store_true", help="swap e_proj/h_proj (split-order probe)")
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",") if x.strip()]

    m = CpuModel(os.environ.get("KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"),
        xstore_gb=a.xs, verbose=False)
    mtp = MTPModel(m, os.environ.get("KINDI_DSV4_MTP",
        r"E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf"),
        verbose=True)
    if a.swap:
        mtp.T["mtp.0.e_proj.weight"], mtp.T["mtp.0.h_proj.weight"] = \
            mtp.T["mtp.0.h_proj.weight"], mtp.T["mtp.0.e_proj.weight"]

    if a.prompt:
        from kindi.dsv4_tokenizer import Tokenizer
        tokr = Tokenizer(os.environ.get("KINDI_DSV4_MODEL",
            r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
        prompt = tokr.encode(a.prompt, bos=True)
        hprev = torch.zeros(m.hc, m.c["hidden"])
        lg = None
        for i, t in enumerate(prompt):
            m.pos = i
            lg = m.forward([int(t)])
            h = m.last_h.clone()
            mtp.forward(int(t), i, hprev)
            hprev = h
        start = len(prompt)
        tok = int(torch.argmax(lg))
        top1_hits = top5_hits = 0
        t_tgt = t_mtp = 0.0
        for step in range(a.steps):
            m.pos = start + step
            t0 = time.perf_counter()
            lg = m.forward([tok])
            t_tgt += time.perf_counter() - t0
            h = m.last_h.clone()
            top = torch.topk(lg, 5)
            nxt = int(top.indices[0])
            t1 = time.perf_counter()
            lm, _ = mtp.forward(tok, start + step, hprev)
            t_mtp += time.perf_counter() - t1
            tm = torch.topk(lm, 5)
            hit1 = int(tm.indices[0]) == nxt
            hit5 = nxt in tm.indices.tolist()
            top1_hits += hit1
            top5_hits += hit5
            print("pos %2d tok %6d target %6d  mtp %6d  top1 %s top5 %s" % (
                start + step, tok, nxt, int(tm.indices[0]), "Y" if hit1 else ".", "Y" if hit5 else "."), flush=True)
            hprev = h
            tok = nxt
        n = max(a.steps, 1)
        print("top1 %d/%d = %.1f%%   top5 %d/%d = %.1f%%   target %.2f s/step  mtp %.3f s/step"
              % (top1_hits, n, 100.0 * top1_hits / n, top5_hits, n, 100.0 * top5_hits / n,
                 t_tgt / n, t_mtp / n), flush=True)
        if m.xs is not None: m.xs.close()
        mtp.close(); m.W.close()
        return

    tok = ids[0]
    hprev = None
    top1_hits = top5_hits = 0
    t_tgt = t_mtp = 0.0
    for step in range(a.steps):
        m.pos = step
        t0 = time.perf_counter()
        lg = m.forward([tok])
        t_tgt += time.perf_counter() - t0
        h = m.last_h.clone()
        top = torch.topk(lg, 5)
        nxt = int(top.indices[0])
        if hprev is not None:
            t1 = time.perf_counter()
            lm, _ = mtp.forward(tok, step, hprev)
            t_mtp += time.perf_counter() - t1
            tm = torch.topk(lm, 5)
            hit1 = int(tm.indices[0]) == nxt
            hit5 = nxt in tm.indices.tolist()
            top1_hits += hit1
            top5_hits += hit5
            print("pos %2d tok %6d target %6d  mtp %6d  top1 %s top5 %s  mtp_top5 %s" % (
                step, tok, nxt, int(tm.indices[0]), "Y" if hit1 else ".", "Y" if hit5 else ".",
                tm.indices.tolist()), flush=True)
        else:
            print("pos %2d tok %6d target %6d" % (step, tok, nxt), flush=True)
        if step == 0:
            mtp.forward(tok, step, torch.zeros(m.hc, m.c["hidden"]))
        hprev = h
        tok = nxt
    n = max(a.steps - 1, 1)
    print("top1 %d/%d = %.1f%%   top5 %d/%d = %.1f%%   target %.2f s/step  mtp %.3f s/step"
          % (top1_hits, n, 100.0 * top1_hits / n, top5_hits, n, 100.0 * top5_hits / n,
             t_tgt / a.steps, t_mtp / n), flush=True)
    if m.xs is not None:
        m.xs.close()
    mtp.close()
    m.W.close()


if __name__ == "__main__":
    main()
