"""Gate: batched verify forward vs K+1 serial forwards (same cache state).

If the batch path is correct, every logit row and the final hidden equal the serial
result, and the compressor state after the batch equals the serial state.

Run: python tools/test_forward_batch.py --xs 28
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

torch.set_grad_enabled(False)
from dsv4_tpp import TppModel
from kindi.dsv4_tokenizer import Tokenizer


def snapshot(m):
    s = {}
    for l, (cache, cs, nc) in m.caches.items():
        s[l] = (cache.clone(), None if cs is None else (cs.kv.clone(), cs.score.clone()), nc[0])
    return s


def restore(m, s):
    for l, (cache, csc, n) in s.items():
        cache0, cs, nc = m.caches[l]
        cache0.copy_(cache)
        if cs is not None:
            cs.kv.copy_(csc[0])
            cs.score.copy_(csc[1])
        nc[0] = n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--mtp", default=os.environ.get("KINDI_DSV4_MTP",
        r"E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf"))
    ap.add_argument("--xs", type=float, default=28.0)
    a = ap.parse_args()
    tok = Tokenizer(a.model)
    prompt = tok.encode("The history of the Roman Empire spans more than a thousand years.")
    m = TppModel(a.model, a.mtp, xstore_gb=a.xs)

    lg, hprev = m.prefill(prompt)
    pos0 = len(prompt)
    ids = [int(torch.argmax(lg))]
    m.pos = pos0
    for _ in range(5):
        lg = m.forward([ids[-1]])
        ids.append(int(torch.argmax(lg)))
        m.pos += 1
    m.reset()
    lg, hprev = m.prefill(prompt)
    assert int(torch.argmax(lg)) == ids[0]
    snap = snapshot(m)

    w0 = time.perf_counter()
    logits_b, hs_b = m.forward_batch(ids, pos0)
    t_batch = time.perf_counter() - w0
    snap_after_batch = snapshot(m)

    restore(m, snap)
    w0 = time.perf_counter()
    logits_s = []
    hs_s = []
    for j, t in enumerate(ids):
        m.pos = pos0 + j
        lg = m.forward([t])
        logits_s.append(lg.numpy())
        hs_s.append(m.last_h.clone())
    t_serial = time.perf_counter() - w0
    logits_s = torch.from_numpy(np.stack(logits_s))
    hs_s = torch.stack(hs_s)

    print("batch %.2f s  serial %.2f s  speedup %.2fx" % (t_batch, t_serial, t_serial / t_batch))
    lb = logits_b.numpy()
    ls = logits_s.numpy()
    for j in range(len(ids)):
        tb = int(lb[j].argmax())
        ts = int(ls[j].argmax())
        top5b = lb[j].argsort()[-5:][::-1].tolist()
        top5s = ls[j].argsort()[-5:][::-1].tolist()
        nd = abs(lb[j] - ls[j]).max() / max(abs(ls[j]).max(), 1e-9)
        print("pos %d argmax %d/%d %s  top5 %s overlap %d  relmax %.2e" % (
            j, tb, ts, "Y" if tb == ts else ".", top5s,
            len(set(top5b) & set(top5s)), nd))
    dh = (hs_b - hs_s).abs()
    print("h maxdiff %.3e  rel %.3e" % (float(dh.max()), float(dh.max() / hs_s.abs().max())))

    worst_kv = worst_sc = 0.0
    worst_n = 0
    for l, (cache, cs, nc) in m.caches.items():
        if cs is None:
            continue
        kv_b, sc_b, nc_b = snap_after_batch[l][1][0], snap_after_batch[l][1][1], snap_after_batch[l][2]
        worst_kv = max(worst_kv, float((cs.kv - kv_b).abs().max()))
        worst_sc = max(worst_sc, float((cs.score - sc_b).abs().max()))
        worst_n = max(worst_n, abs(nc[0] - nc_b))
    print("compressor after batch vs serial: kv %.3e score %.3e n_comp %d" % (worst_kv, worst_sc, worst_n))
    if m.xs is not None:
        m.xs.close()
    m.mtp.close()
    m.W.close()


if __name__ == "__main__":
    main()
