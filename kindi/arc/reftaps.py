"""The fp32 CPU reference's residual rows of the first reference prompt, layer by layer (one layer's weights in
memory at a time), against the Arc engine's (python -m kindi.arc.run MODEL --taps arc.npy).

python -m kindi.arc.reftaps MODEL arc.npy

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import json
import sys

import numpy as np

from kindi.qwen35dense import RefModel
from kindi.arc.run import REF


def main():
    path, arc = sys.argv[1], np.load(sys.argv[2])
    ids = json.loads(open(REF).readline())["ids"]
    m = RefModel(path)

    def tap(l, h):
        a = arc[l]
        r = h.numpy()
        e = np.abs(a - r).max() / max(np.abs(r).max(), 1e-30)
        cos = float((a * r).sum() / np.sqrt((a * a).sum() * (r * r).sum()))
        print("layer %2d: rel max err %.3e  cos %.6f  |ref| %.3g" % (l, e, cos, np.abs(r).max()), flush=True)
        m.w.cache.clear()
    m.tap = tap
    out = m.logits(ids)
    print("ref argmax", out.argmax(-1).tolist())


if __name__ == "__main__":
    main()
