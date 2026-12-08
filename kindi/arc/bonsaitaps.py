"""Residual taps of a Ternary-Bonsai model from Kindi's CPU engine (kindi/cpu.py), for comparison with the Arc engine's
taps (python -m kindi.arc.bonsairun MODEL --taps FILE): the residual row entering every layer and after the last one,
for every token of a reference prompt, and the CPU greedy tokens that follow.

python -m kindi.arc.bonsaitaps PACK REF.json OUT.npy [--prompt 0] [--gen 8]
Then: python -m kindi.arc.bonsaitaps --compare CPU.npy ARC.npy

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import json
import sys

import numpy as np


def cpu_taps(pack, ref, out, prompt=0, gen=8):
    from kindi.cpu import Engine
    e = Engine(pack, ctx=512)
    ids = json.load(open(ref))["prompts"][prompt]["ids"]
    exp = json.load(open(ref))["prompts"][prompt]["expected"]
    e.reset()
    taps = np.zeros((e.NL + 1, len(ids), e.D), np.float32)
    for p, t in enumerate(ids):
        e.begin(t)
        for il in range(e.NL):
            taps[il, p] = e.hidden
            e.layer(il, p)
        taps[e.NL, p] = e.hidden
    toks = [e.head()]
    for i in range(gen - 1):
        toks.append(e.step(toks[-1], len(ids) + i))
    np.save(out, taps)
    print(json.dumps({"ids": ids, "cpu_greedy": toks, "reference": exp[:gen], "same": toks == exp[:gen]}))


def compare(a, b):
    A, B = np.load(a), np.load(b)
    print("shapes", A.shape, B.shape)
    for l in range(min(A.shape[0], B.shape[0])):
        d = np.abs(A[l] - B[l]).max() / (np.abs(A[l]).max() + 1e-30)
        print("layer %3d  rel max diff %.3g  |cpu| %.3g  |arc| %.3g" % (l, d, np.abs(A[l]).max(), np.abs(B[l]).max()))


def main(argv):
    if argv[0] == "--compare":
        compare(argv[1], argv[2])
        return 0
    arg = lambda k, d: int(argv[argv.index(k) + 1]) if k in argv else d       # noqa: E731
    cpu_taps(argv[0], argv[1], argv[2], arg("--prompt", 0), arg("--gen", 8))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
