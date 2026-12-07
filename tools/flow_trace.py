"""Full flow trace of a 27B decode pass: device, idle and host, per component.

    python tools/flow_trace.py            # T=1 and T=3
    python tools/flow_trace.py 1 3 8      # any token counts the plan has

Method. The real pass is timed end to end (host wall, and the GPU span from events around the graph
launch). Then every distinct kernel in the plan is timed by launching one instance of it 200 times
back to back and dividing - no per-node sync, so there is no flaky launch floor - and multiplied by its
call count. The sum is the device time; span - device is idle.

Idle is the dependent-kernel boundary cost: each kernel in the plan waits for the previous one, so the
next cannot be issued until the last wave has drained. It is NOT the launch cost measured by launching
independent kernels back to back (those overlap in the queue and measure ~0.9 us each); it measures
~7.8 us per boundary on this card, which is why 724 nodes cost about 5.6 ms of the 30.4 ms pass.

KINDI_TC=1 and the MTP head are set up here because the tensor-core plans are what the server decodes
with (spec.build). Env: KINDI_PACK / KINDI_CTX override the pack and context.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
if os.path.isdir(r"C:\Strawberry\c\bin"):
    os.add_dll_directory(r"C:\Strawberry\c\bin")

for k in ("KINDI_SPEC", "KINDI_SPEC_K", "KINDI_MTP_W", "KINDI_CHUNK"):
    os.environ.pop(k, None)
os.environ.setdefault("KINDI_CTX", "1024")
os.environ["KINDI_G5L"] = "1"
os.environ["KINDI_TC"] = "1"
os.environ["KINDI_TC_DUAL"] = "0"
os.environ["KINDI_TCX"] = "0"
os.environ["KINDI_FD"] = "1"

from kindi_hip import install  # noqa: E402

install()
import cupy as cp  # noqa: E402

from kindi import tp as _tp  # noqa: E402
from kindi.engine import make_engine  # noqa: E402
from kindi.tokenizer import Tok  # noqa: E402

PACK = os.environ.get("KINDI_PACK") or os.path.expanduser(r"~\.kindi\pack_bonsai27mtp")
TEXT = ("The history of the Roman Empire spans more than a thousand years, from the founding of the city "
        "to the fall of the western provinces. Its armies built roads that still shape the map of Europe.")


def group(name):
    if "k_tc_mv" in name:
        return "gemm (tc_mv)"
    if "sgdn" in name:
        return "gdn state"
    if "attn" in name:
        return "attention"
    if "rms" in name or "smfold" in name or "fold" in name or "rope" in name:
        return "norms/rope/fold"
    if "q8" in name or "argmax" in name or "deq_emb" in name or "fd_" in name:
        return "quant/head/embed"
    return "other"


def main():
    want = [int(x) for x in sys.argv[1:]] or [1, 3]
    e = make_engine(PACK, ctx=int(os.environ["KINDI_CTX"]))
    s = e.cards[0]
    tok = Tok(e.vocab, os.path.join(PACK, "merges.txt"))
    ids = tok.encode(TEXT)
    sync = cp.cuda.Device().synchronize
    e.reset()
    e.feed_batch(ids[:-1], 0)
    sync()
    e.spec_begin(True)
    nm = {}
    for obj, pre in ((s.k, ""), (getattr(s, "sk", None), "sk.")):
        if obj is None:
            continue
        for name, v in vars(obj).items():
            try:
                nm[v.kernel.ptr] = pre + name
            except Exception:
                pass
    L = _tp._drv().hipModuleLaunchKernel
    ev = [cp.cuda.Event() for _ in range(2)]
    for T in want:
        if (T, True) not in s.tc_plans:
            print("no plan for T=%d" % T)
            continue
        P = s.tc_plans[(T, True)]
        nodes = [x for seg in P.plan.segs for x in seg]
        tk = [ids[-1]] + [1000 + i for i in range(T - 1)]
        pos = len(ids) - 1
        for _ in range(3):
            P.launch(tk, pos)
            sync()
        wall, span = 1e9, 1e9
        for _ in range(5):
            sync()
            ev[0].record()
            t0 = time.perf_counter()
            P.launch(tk, pos)
            ev[1].record()
            sync()
            wall = min(wall, time.perf_counter() - t0)
            span = min(span, cp.cuda.get_elapsed_time(ev[0], ev[1]) / 1e3)
        seen = {}
        for n in nodes:
            seen.setdefault(nm.get(n[0].value, "?"), []).append(n)
        comp = {}
        for name, lst in seen.items():
            fn, g, b, arr, _hs = lst[0]
            N = 200
            for _ in range(2):
                for _ in range(N):
                    L(fn, int(g[0]), int(g[1]), int(g[2]), int(b[0]), int(b[1]), int(b[2]), 0, None, arr, None)
                sync()
            ev[0].record()
            for _ in range(N):
                L(fn, int(g[0]), int(g[1]), int(g[2]), int(b[0]), int(b[1]), int(b[2]), 0, None, arr, None)
            ev[1].record()
            sync()
            per = cp.cuda.get_elapsed_time(ev[0], ev[1]) / N / 1e3
            a = comp.setdefault(group(name), [0, 0.0])
            a[0] += len(lst)
            a[1] += per * len(lst)
        dev = sum(v[1] for v in comp.values())
        print("\n=== T=%d pass: %d nodes, GPU span %.2f ms, host wall %.2f ms ===" % (T, len(nodes), span * 1e3, wall * 1e3))
        print("%-20s %5s %8s %10s" % ("component", "ops", "%dev", "dev us"))
        for gname, (ops, d) in sorted(comp.items(), key=lambda kv: -kv[1][1]):
            print("%-20s %5d %7.1f%% %10.0f" % (gname, ops, 100.0 * d / dev, d * 1e6))
        print("%-20s %5s %7s  %10.0f" % ("DEVICE TOTAL", "", "", dev * 1e6))
        print("%-20s %5s %7s  %10.0f" % ("IDLE", "", "", (span - dev) * 1e6))
        print("idle per node boundary: %.2f us" % ((span - dev) / max(1, len(nodes)) * 1e6))


if __name__ == "__main__":
    main()
