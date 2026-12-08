"""kindi/arc/prebuild.py with the MoE engine's modules added (moe.cl plain and with the large register file,
qwen35.cl at MAXQ 40 for 16 Q / 2 KV heads):
python -m kindi.arc.moeprebuild [--maxq 30,40] [--out DIR] [--check]

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import sys

from kindi.arc import prebuild

_base = prebuild.modules


def modules(maxq):
    return _base(maxq) + [("moe.cl", ""), ("moe.cl", prebuild.LRF), ("inkling.cl", ""), ("ikattn.cl", prebuild.LRF)]


prebuild.modules = modules

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--maxq" not in argv:
        argv += ["--maxq", "30,40"]
    sys.exit(prebuild.main(argv))
