"""The fp32 CPU reference's residual rows of a qwen35moe file's first gate prompt, layer by layer, and their comparison
with the Arc engine's (python -m kindi.arc.moerun MODEL --taps arc.npy). The reference needs torch and CPU time, so
it is made off the card:

  python -m kindi.arc.moereftaps --make MODEL ref.npy       (any host with torch)
  python -m kindi.arc.moereftaps --cmp ref.npy arc.npy      (numpy only)

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import json
import sys

import numpy as np


def make(path, out):
    from kindi.qwen35moe_ref import Model
    from kindi.arc.moerun import default_ref
    ids = json.loads(open(default_ref(path)).readline())["ids"]
    m = Model(path)
    rows = []

    def tap(l, h):
        rows.append(h.numpy().reshape(len(ids), -1).copy())
        m.w.cache.clear()
    m.tap = tap
    lg = m.logits(ids)
    np.save(out, np.stack(rows))
    print("ref argmax", np.asarray(lg).argmax(-1).tolist()[-5:], "->", out)


def cmp(ref, arc):
    r, a = np.load(ref), np.load(arc)
    for l in range(min(len(r), len(a))):
        e = np.abs(a[l] - r[l]).max() / max(np.abs(r[l]).max(), 1e-30)
        cos = float((a[l] * r[l]).sum() / np.sqrt((a[l] ** 2).sum() * (r[l] ** 2).sum()))
        print("layer %2d: rel max err %.3e  cos %.6f  |ref| %.3g" % (l, e, cos, np.abs(r[l]).max()))


if __name__ == "__main__":
    if sys.argv[1] == "--make":
        make(sys.argv[2], sys.argv[3])
    else:
        cmp(sys.argv[2], sys.argv[3])
