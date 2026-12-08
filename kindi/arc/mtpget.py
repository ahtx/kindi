"""`kindi arc mtp MODEL.gguf`: the MTP head of Qwen3.6-35B-A3B for the Arc engine, next to the model
(qwen35moe-mtp-q8.gguf). The head's BF16 tensors are fetched by byte range from Qwen's official release
(Qwen/Qwen3.6-35B-A3B, Apache-2.0; pinned revision, 1.69 GB, tools/qwen4exp_mtp_fetch.py) and converted to Q8_0 by
kindi/arc/mtpq8.py; the result must have the sha256 of the conversion Kindi was gated with, or it is removed.
Ornith-1.5 carries its MTP block in its own file and needs nothing.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import hashlib
import os
import shutil
import subprocess
import sys

REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
REPO = "https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/" + REVISION
NAME = "qwen35moe-mtp-q8.gguf"
SHA256 = "23d453e8818de8c3acc33232545f7aebb5387ddf2d4b511eef594d8157b0aad0"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(argv, log=print):
    if not argv or argv[0].startswith("-"):
        print("usage: kindi arc mtp MODEL.gguf   (writes %s next to the Qwen3.6-35B-A3B GGUF)" % NAME)
        return 2
    from ..gguf import GGUF
    path = os.path.abspath(argv[0])
    kv = GGUF(path).kv
    if kv.get("general.architecture") != "qwen35moe":
        raise SystemExit("kindi arc mtp: %s is not a qwen35moe file" % path)
    if int(kv.get("qwen35moe.nextn_predict_layers") or 0):
        log("kindi arc mtp: %s carries its own MTP block; nothing to do" % os.path.basename(path))
        return 0
    out = os.path.join(os.path.dirname(path), NAME)
    if os.path.exists(out) and sha256(out) == SHA256:
        log("kindi arc mtp: %s is in place (sha256 checked)" % out)
        return 0
    tool = os.path.join(ROOT, "tools", "qwen4exp_mtp_fetch.py")
    if not os.path.exists(tool):
        raise SystemExit("kindi arc mtp: %s is missing (it is part of the Kindi source)" % tool)
    tmp = os.path.join(os.path.dirname(path), ".kindi-mtp-fetch")      # kept until the head is written (resumable)
    os.makedirs(tmp, exist_ok=True)
    log("kindi arc mtp: fetching the MTP tensors of Qwen/Qwen3.6-35B-A3B (Apache-2.0), 1.69 GB")
    rc = subprocess.call([sys.executable, tool, tmp, "--repo", REPO, "--match", r"^mtp\."])
    if rc != 0:
        raise SystemExit("kindi arc mtp: the fetch failed (%d); run it again to resume" % rc)
    from .mtpq8 import convert
    convert(tmp, out + ".tmp", log=log)
    got = sha256(out + ".tmp")
    if got != SHA256:
        os.remove(out + ".tmp")
        raise SystemExit("kindi arc mtp: the converted head has sha256 %s, not %s; removed" % (got, SHA256))
    os.replace(out + ".tmp", out)
    log("kindi arc mtp: %s written (sha256 checked)" % out)
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
