"""The 27B MTP head on the dp4a plans (AMD): the same tokens as plain decoding, measured.

    python tools/mtp27_check.py plain     # the reference: TC plans, KINDI_FD=1, no head
    python tools/mtp27_check.py mtp       # TC plans + the NextN head, KINDI_SPEC=mtp K=1

prints RESULT: tokens=... hash=... tok_s=... (mtp: passes/drafted/accepted too). The two runs
must print the same hash (speculative greedy is the plain greedy output token for token).
"""
import hashlib
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.add_dll_directory(r"C:\Strawberry\c\bin")
from kindi_hip import install  # noqa: E402

install()
import cupy as cp  # noqa: E402

from kindi.engine import make_engine  # noqa: E402
from kindi.tokenizer import Tok  # noqa: E402

PACK = os.path.expanduser(r"~\.kindi\pack_bonsai27mtp")
HEAD = os.path.join(PACK, "bonsai25-mtp.npz")
TEXT = ("The history of the Roman Empire spans more than a thousand years, from the founding of the city "
        "to the fall of the western provinces. Its armies built roads that still shape the map of Europe.")
N = 24


def main(mode):
    for k in ("KINDI_SPEC", "KINDI_SPEC_K", "KINDI_MTP_HEAD", "KINDI_MTP_W"):
        os.environ.pop(k, None)
    os.environ["KINDI_CTX"] = "1024"
    os.environ["KINDI_G5L"] = "1"
    os.environ["KINDI_TC"] = "1"
    os.environ["KINDI_TC_DUAL"] = "0"
    os.environ["KINDI_TCX"] = "0"
    os.environ["KINDI_FD"] = "1"
    if mode == "mtp":
        os.environ["KINDI_SPEC"] = "mtp"
        os.environ["KINDI_SPEC_K"] = "1"
        os.environ["KINDI_MTP_HEAD"] = HEAD
    e = make_engine(PACK, ctx=1024)
    tok = Tok(e.vocab, os.path.join(PACK, "merges.txt"))
    ids = tok.encode(TEXT)
    sync = cp.cuda.Device().synchronize
    e.reset()
    e.feed_batch(ids[:-1], 0)
    sync()
    if mode == "mtp":
        e.spec_begin(True)
    out, t, pos = [], ids[-1], len(ids) - 1
    t0 = time.perf_counter()
    for i in range(N):
        t = int(e.step(t, pos + i))
        out.append(t)
    sync()
    dt = time.perf_counter() - t0
    h = hashlib.sha256(",".join(map(str, out)).encode()).hexdigest()[:16]
    st = getattr(e, "spec_stats", None) or {}
    print("RESULT: tokens=%d hash=%s tok_s=%.1f passes=%d drafted=%d accepted=%d"
          % (len(ids), h, N / dt, st.get("passes", 0), st.get("drafted", 0), st.get("accepted", 0)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "plain")
