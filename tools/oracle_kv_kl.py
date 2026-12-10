"""KL between two runs' logits, for the CPU oracle's f16-KV check.

`kindi/deepseek4_ref.py --save-logits F` writes an .npz with `ids` and `logits`
(even when F ends in .npy). Run it twice, once with KINDI_REF_KV_F16=0 and once
with =1, then:

  python tools/oracle_kv_kl.py --a oref0.npy --b oref1.npy
"""
import argparse
import numpy as np


def load(p):
    z = np.load(p, allow_pickle=False)
    if hasattr(z, "files"):
        return np.asarray(z["logits"], dtype=np.float64), np.asarray(z["ids"])
    return np.asarray(z, dtype=np.float64), None


def logsm(x):
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="f32 run logits")
    ap.add_argument("--b", required=True, help="f16 run logits")
    a = ap.parse_args()
    la, ia = load(a.a)
    lb, ib = load(a.b)
    n = min(len(la), len(lb))
    la, lb = la[:n], lb[:n]
    pa, pb = np.exp(logsm(la)), np.exp(logsm(lb))
    kl = (pa * (logsm(la) - logsm(lb))).sum(-1)
    ta, tb = la.argmax(-1), lb.argmax(-1)
    print("positions %d, vocab %d" % (n, la.shape[1]))
    if ia is not None:
        print("ids", ia[:n].tolist())
    for i in range(n):
        print("  pos %2d  KL %.3e  argmax %d vs %d %s"
              % (i, kl[i], ta[i], tb[i], "" if ta[i] == tb[i] else "<-- flip"))
    print("mean KL %.3e   max KL %.3e   top-1 agreement %d/%d"
          % (kl.mean(), kl.max(), int((ta == tb).sum()), n))


if __name__ == "__main__":
    main()
