"""Draft from a chosen target hidden state (CPU dump) to separate drafter quality
from GPU-vs-CPU hidden drift.

Reads h_cpu14.npz produced by tools/check_h_parity.py --mode cpu, warms the MTP
with the CPU hidden states, then drafts from the last one. The target's next
token is taken from the GPU run under test (printed by mtp_accept.py).
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "hip_moe"))

import numpy as np
import torch

from dsv4_mtp import MTPModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="h_cpu14.npz")
    ap.add_argument("--model", default=os.environ.get(
        "KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--mtp", default=os.environ.get(
        "KINDI_DSV4_MTP",
        r"E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf"))
    ap.add_argument("--next", default="", help="target's next tokens, comma separated")
    a = ap.parse_args()

    from test_deepseek4_cpu import CpuModel
    r = np.load(a.ref)
    hs, ids, lg = r["h"], r["ids"], r["logits"]
    P = len(ids)
    t14 = int(lg[P - 1].argmax())          # the token the target sampled at pos P
    print("prompt=%d, target token at pos %d = %d, next=%s"
          % (P, P, t14, a.next), flush=True)

    m = CpuModel(a.model, xstore_gb=28.0)
    mtp = MTPModel(m, a.mtp, verbose=False)
    T = lambda x: torch.from_numpy(np.ascontiguousarray(np.asarray(x, np.float32)))
    prev = torch.zeros(int(m.c.get("hc", 4)), m.c["hidden"])
    for i in range(P):
        mtp.forward(int(ids[i]), i, T(hs[i - 1]) if i > 0 else prev)
    lg0, x = mtp.forward(t14, P, T(hs[P - 1]))
    print("draft from CPU h: top5 %s" % torch.topk(lg0, 5).indices.tolist(), flush=True)
    lg1, _ = mtp.forward(int(torch.argmax(lg0)), P + 1, x)
    print("draft 2: top5 %s" % torch.topk(lg1, 5).indices.tolist(), flush=True)
    mtp.close()


if __name__ == "__main__":
    main()
