"""Can layer l+1's routing be predicted? (JEPA-style latent prediction test)

Reads route_trace.npz (KINDI_TRACE=1 run) and, for each layer pair, fits a ridge
predictor of layer l+1's router logits from:
  (a) layer l's router logits   (160 features)
  (b) a random projection of layer l's pre-FFN x (128 features)
and compares recall@6 / recall@12 of the true top-6 against two baselines:
  temporal   - layer l+1's top-6 at the previous token
  cross-layer- layer l's top-6 at the same token
"""
import os
import sys

import numpy as np

T = os.path.join(os.environ.get("TEMP", "."), "opencode")
z = np.load(os.path.join(T, "route_trace.npz"))
layers = sorted(int(k[1:].split("_")[0]) for k in z.files if k.endswith("_logits"))

rng = np.random.default_rng(0)
rproj = rng.standard_normal((4096, 128)).astype(np.float32) / np.sqrt(128)


def topk_set(a, k):
    return np.argsort(-a, axis=1)[:, :k]


def ridge(X, Y, alpha):
    Xm, Ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - Xm, Y - Ym
    A = Xc.T @ Xc + alpha * np.eye(X.shape[1], dtype=np.float32)
    W = np.linalg.solve(A, Xc.T @ Yc)
    return W, Xm, Ym


rows = []
for i in range(len(layers) - 1):
    l, l1 = layers[i], layers[i + 1]
    L = z["l%d_logits" % l].astype(np.float32)
    L1 = z["l%d_logits" % l1].astype(np.float32)
    X = z["l%d_x" % l].astype(np.float32)
    n = L.shape[0]
    if n < 16:
        continue
    h = n // 2
    truth = topk_set(L1[h:], 6)
    out = {}
    # (a) from logits
    W, xm, ym = ridge(L[:h], L1[:h], 10.0)
    pred = (L[h:] - xm) @ W + ym
    p6, p12 = topk_set(pred, 6), topk_set(pred, 12)
    out["from_logits"] = (np.mean([len(set(a) & set(b)) / 6 for a, b in zip(p6, truth)]),
                          np.mean([len(set(t) & set(p)) / 6 for t, p in zip(truth, p12)]))
    # (b) from a random projection of x
    Xr = X @ rproj
    W, xm, ym = ridge(Xr[:h], L1[:h], 10.0)
    pred = (Xr[h:] - xm) @ W + ym
    p6, p12 = topk_set(pred, 6), topk_set(pred, 12)
    out["from_x"] = (np.mean([len(set(a) & set(b)) / 6 for a, b in zip(p6, truth)]),
                     np.mean([len(set(t) & set(p)) / 6 for t, p in zip(truth, p12)]))
    # baselines
    prev = topk_set(L1[h - 1:n - 1], 6)
    out["temporal"] = (np.mean([len(set(a) & set(b)) / 6 for a, b in zip(prev, truth)]),
                       np.mean([len(set(t) & set(p)) / 6 for t, p in zip(truth, prev)]))
    cross = topk_set(L[h:], 6)
    out["cross_layer"] = (np.mean([len(set(a) & set(b)) / 6 for a, b in zip(cross, truth)]),
                          np.mean([len(set(t) & set(p)) / 6 for t, p in zip(truth, cross)]))
    rows.append(out)

names = ["from_logits", "from_x", "temporal", "cross_layer"]
print("mean over %d layer pairs (train/test split of the trace)" % len(rows))
for nm in names:
    r6 = np.mean([r[nm][0] for r in rows])
    r12 = np.mean([r[nm][1] for r in rows])
    print("  %-12s recall@6 %.3f   recall@12 (covers true top-6) %.3f" % (nm, r6, r12))
