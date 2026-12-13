"""kindi/arc/prebuild.py with the MoE engine's modules added (moe.cl plain and with the large register file,
qwen35.cl at MAXQ 40 for 16 Q / 2 KV heads):
python -m kindi.arc.moeprebuild [--maxq 30,40] [--out DIR] [--check]

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import sys

from kindi.arc import prebuild

_base = prebuild.modules


def modules(maxq):
    return _base(maxq) + [
        ("moe.cl", ""), ("moe.cl", prebuild.LRF),
        ("moe.cl", "-DBTE=64"), ("moe.cl", prebuild.LRF + " -DBTE=64"),
        ("inkling.cl", ""), ("inkling.cl", "-DBTE=64"), ("ink_nvprompt.cl", "-DBTE=64"),
        ("ikattn.cl", prebuild.LRF), ("ikattn.cl", prebuild.LRF + " -DIK_BLOCK_KEYS=1"),
        ("ikattn.cl", prebuild.LRF + " -DIK_BLOCK_KEYS=1 -DIK_PF_REL_VECTOR=1"),
    ]


prebuild.modules = modules

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--maxq" not in argv:
        argv += ["--maxq", "30,40"]
    sys.exit(prebuild.main(argv))
