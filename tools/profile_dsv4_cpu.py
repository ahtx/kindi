"""Phase profile of the DeepSeek-V4 K160 CPU engine (one token).

Wraps the reference scalar math (rmsnorm/rope/hc/swiglu/attention) and the
CpuModel mv/cmv calls in accumulators, then runs one token and prints:

  phase       seconds   share
  mv_q8       ...       dense Q8 matvecs (model mapping)
  mv_expert   ...       IQ2_XXS/Q2_K expert matvecs (xstore slots)
  attn_math   ...       rope/rms/sparse_attn/sink/out-lora math in torch
  hc          ...       mHC pre/post/head
  torch_other ...       everything else (routing, swiglu, copies)

Run: python tools/profile_dsv4_cpu.py --ids 100 --xs 28
"""
import argparse
import collections
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch

from kindi import deepseek4_ref as R

torch.set_grad_enabled(False)

ACC = collections.defaultdict(float)
CNT = collections.Counter()


def wrap(mod, name, tag):
    fn = getattr(mod, name)

    def timed(*a, **kw):
        t = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            dt = time.perf_counter() - t
            ACC[tag] += dt
            CNT[tag] += 1
    timed.__name__ = name
    setattr(mod, name, timed)
    return timed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--ids", default="100")
    ap.add_argument("--xs", type=float, default=28.0)
    a = ap.parse_args()

    for n in ("rmsnorm", "apply_rope", "swiglu", "hc_pre", "hc_post", "hc_head", "sparse_attn", "route"):
        wrap(R, n, "ref_" + n)

    sys.path.insert(0, os.path.join(ROOT, "hip_moe"))
    import test_deepseek4_cpu as E

    mv = E.CpuModel.mv
    cmv = E.CpuModel.cmv

    def mv_t(self, name, x, off=0, rows=None, cols=None):
        t = time.perf_counter()
        try:
            return mv(self, name, x, off, rows, cols)
        finally:
            tag = "mv_expert" if "exps" in name else "mv_q8"
            ACC[tag] += time.perf_counter() - t
            CNT[tag] += 1
    E.CpuModel.mv = mv_t

    def cmv_t(self, ty, ptr, rows, cols, xq, xs):
        t = time.perf_counter()
        try:
            return cmv(self, ty, ptr, rows, cols, xq, xs)
        finally:
            ACC["mv_expert"] += time.perf_counter() - t
            CNT["mv_expert"] += 1
    E.CpuModel.cmv = cmv_t

    m = E.CpuModel(a.model, xstore_gb=a.xs, verbose=False)
    ids = [int(x) for x in a.ids.split(",") if x.strip()]
    t0 = time.perf_counter()
    for step, tok in enumerate(ids):
        m.pos = step
        lg = m.forward([tok])
        top = torch.topk(lg, 5)
        print("pos %d tok %d -> argmax %d top5 %s" % (step, tok, int(top.indices[0]), top.indices.tolist()))
    wall = time.perf_counter() - t0
    print("\nphase          sec      n     ms/call")
    for k in sorted(ACC, key=ACC.get, reverse=True):
        print("  %-12s %8.3f %6d %8.2f" % (k, ACC[k], CNT[k], 1000 * ACC[k] / max(CNT[k], 1)))
    print("  %-12s %8.3f" % ("wall", wall))
    print("  %-12s %8.3f" % ("accounted", sum(ACC.values())))
    if m.xs is not None:
        m.xs.close()
    m.W.close()


if __name__ == "__main__":
    main()
