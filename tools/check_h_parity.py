"""Compare the CPU and GPU engines' last-layer HC state, logits, output-head mv
and MTP draft logits on a prompt.

The XStore is a process-wide singleton, so the two engines cannot be loaded in
one process. Run the CPU dump first, then the GPU comparison:

  python tools/check_h_parity.py --mode cpu --out h_cpu.npz
  python tools/check_h_parity.py --mode gpu --ref h_cpu.npz

The MTP drafter consumes the target's HC state before the output head, so if the
GPU engine hands it a different tensor than the CPU engine (which drafts at
37.5% on this prompt), drafting fails even though the drafter file is good.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "hip_moe"))

import numpy as np


def prompt_ids(a):
    ids = [int(v) for v in a.ids.split(",") if v.strip()]
    if not ids:
        from kindi.dsv4_tokenizer import Tokenizer
        ids = Tokenizer(a.model).encode(a.prompt, bos=True)
    return ids[:a.n]


def mtp_check(a, main, hs):
    """Warm the MTP over the prompt and return the logits of the last prompt step."""
    import torch
    from dsv4_mtp import MTPModel
    T = lambda x: x if torch.is_tensor(x) else torch.from_numpy(
        np.ascontiguousarray(np.asarray(x, dtype=np.float32)))
    mtp = MTPModel(main, a.mtp, verbose=False)
    prev = torch.zeros(int(main.c.get("hc", 4)), main.c["hidden"])
    for i in range(len(hs)):
        mtp.forward(int(a.ids_list[i]), i, T(hs[i - 1]) if i > 0 else prev)
    lg, _ = mtp.forward(int(a.ids_list[-1]), len(hs) - 1,
                        T(hs[-2]) if len(hs) > 1 else prev)
    out = lg.numpy().copy()
    mtp.close()
    return out


def run_cpu(a, ids, out):
    from test_deepseek4_cpu import CpuModel
    c = CpuModel(a.model, xstore_gb=28.0)
    hs, ls = [], []
    for i, tok in enumerate(ids):
        c.pos = i
        ls.append(c.forward([tok]).numpy().copy())
        hs.append(c.last_h.detach().numpy().copy())
    xm = np.sin(np.arange(4096, dtype=np.float32) * 0.01)
    ym = c.mv("output.weight", xm).numpy().copy()
    a.ids_list = ids
    ml = mtp_check(a, c, hs)
    np.savez(out, h=np.stack(hs), logits=np.stack(ls), ids=np.asarray(ids),
             xm=xm, ym=ym, mtp_lg=ml)
    print("cpu: wrote %s, h %s, mtp argmax %d"
          % (out, np.stack(hs).shape, int(ml.argmax())), flush=True)
    try:
        c.close()
    except Exception:
        pass


def run_gpu(a, ids, ref):
    from dsv4_gpu_device import DevEngine
    r = np.load(ref)
    hc, lc = r["h"], r["logits"]
    xm, ym, ml = r["xm"], r["ym"], r["mtp_lg"]
    g = DevEngine(a.model, xstore_gb=28.0, maxpos=4096)
    yg = g.mv("output.weight", xm).numpy()
    print("mv(output) check: max|d| %.3e  cos %.6f  argmax cpu %d gpu %d"
          % (np.abs(ym - yg).max(),
             float((ym * yg).sum() / (np.linalg.norm(ym) * np.linalg.norm(yg) + 1e-30)),
             int(ym.argmax()), int(yg.argmax())), flush=True)
    hs = []
    for i, tok in enumerate(ids):
        g.pos = i
        lg, h = g.forward(tok, want_h=True)
        hg = np.asarray(h, dtype=np.float32).reshape(-1, hc.shape[-1])
        hs.append(hg.copy())
        d = np.abs(hc[i] - hg)
        cos = float((hc[i] * hg).sum()
                    / (np.linalg.norm(hc[i]) * np.linalg.norm(hg) + 1e-30))
        dl = np.abs(lc[i] - lg.numpy())
        print("pos %d tok %d: h max|d| %.3e mean %.3e cos %.6f | |h| cpu %.2f gpu %.2f "
              "| logits max|d| %.3e argmax %d/%d"
              % (i, tok, d.max(), d.mean(), cos, np.linalg.norm(hc[i]),
                 np.linalg.norm(hg), dl.max(), int(lc[i].argmax()), int(lg.argmax())),
              flush=True)
        if i >= len(ids) - 2:
            for r in range(hc.shape[1]):
                hr, hgr = hc[i][r], hg[r]
                cr = float((hr * hgr).sum()
                           / (np.linalg.norm(hr) * np.linalg.norm(hgr) + 1e-30))
                print("    row %d: cos %.6f max|d| %.3e |cpu| %.2f |gpu| %.2f"
                      % (r, cr, np.abs(hr - hgr).max(), np.linalg.norm(hr),
                         np.linalg.norm(hgr)), flush=True)
    a.ids_list = ids
    gm = np.asarray(mtp_check(a, g, hs))
    print("mtp logits: max|d| %.3e cos %.6f argmax cpu %d gpu %d top5 cpu %s gpu %s"
          % (np.abs(ml - gm).max(),
             float((ml * gm).sum() / (np.linalg.norm(ml) * np.linalg.norm(gm) + 1e-30)),
             int(ml.argmax()), int(gm.argmax()),
             np.argsort(-ml)[:5].tolist(), np.argsort(-gm)[:5].tolist()), flush=True)
    g.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get(
        "KINDI_DSV4_MODEL",
        r"E:\DeepSeek-V4-Flash-0731-K160-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"))
    ap.add_argument("--mtp", default=os.environ.get(
        "KINDI_DSV4_MTP",
        r"E:\DeepSeek-V4-Flash-0731-K160-REAP-MTP-IQ2XXS-w2Q2K-AttnQ8-SExpQ8-ROCm.gguf"))
    ap.add_argument("--ids", default="", help="comma separated; default a real prompt")
    ap.add_argument("--prompt", default="The history of the Roman Empire spans more than a thousand years.")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--mode", choices=("cpu", "gpu"), default="gpu")
    ap.add_argument("--out", default="h_cpu.npz")
    ap.add_argument("--ref", default="h_cpu.npz")
    a = ap.parse_args()
    ids = prompt_ids(a)
    print("prompt %d tokens: %s" % (len(ids), ids), flush=True)
    if a.mode == "cpu":
        run_cpu(a, ids, a.out)
    else:
        run_gpu(a, ids, a.ref)


if __name__ == "__main__":
    main()
