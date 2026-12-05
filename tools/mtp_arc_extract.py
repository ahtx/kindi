# SPDX-License-Identifier: AGPL-3.0-only
"""Copy the Bonsai 2.5 MTP head (blk.64) out of the `-mtp` GGUF into an Arc-usable sidecar.

`kindi convert` leaves blk.64 out of the pack (its Q4_0 matrices have no Arc kernel), so
the head forward reads it from here instead of the GGUF: the eight Q4_0 matrices as raw
blocks plus the seven f32 norms, the output norm and the dims, in one `mtp_blk64.npz`.
The forward dequantizes once at load and runs in host numpy; nothing here is a speed
claim.

    python tools/mtp_arc_extract.py --gguf ~/.kindi/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
        --pack ~/.kindi/packs/bonsai-2.5-27b-mtp

Writes `<pack>/mtp_blk64.npz` plus `<pack>/mtp_blk64.npz.sha256` (refuses to overwrite
without `--force`). The pack itself is untouched, so `packcheck` keeps passing;
`kindi.intel_mtp.check_sidecar` verifies the hash and the array layout on load.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kindi import intel_mtp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="the -mtp GGUF the head is read from, once")
    ap.add_argument("--pack", required=True, help="the converted -mtp pack dir; receives mtp_blk64.npz")
    ap.add_argument("--force", action="store_true", help="overwrite an existing sidecar")
    a = ap.parse_args()
    gguf = os.path.expanduser(a.gguf)
    pack = os.path.expanduser(a.pack)
    if not os.path.isfile(gguf):
        ap.error("no GGUF at %s" % gguf)
    if not os.path.isfile(os.path.join(pack, "kindi_pack.json")):
        ap.error("no pack at %s (run kindi convert first)" % pack)
    out = os.path.join(pack, intel_mtp.SIDECAR)
    if os.path.exists(out) and not a.force:
        ap.error("%s exists (pass --force to rebuild it)" % out)
    intel_mtp.extract_blk64(gguf, out)
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
