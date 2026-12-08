"""Write-speed A/B on one loaded 27B (window w18): the prompt-product configuration of w15 against the w16 defaults,
and the decode attention build with and without FA_PIPE from the same prompt state.

For each round and prompt: prefill under each prompt configuration (timed), save the state after the prompt, then
write gen tokens greedily with MTP k=2 (and a short plain run) under each attention build, restoring the state before
each write so that every write starts from the same cache. Each (prompt config, attention build) keeps its own
graphs; a short untimed write records them first. Prints one JSON line per measurement: write tok/s, verify passes,
tokens per pass (MTP acceptance), and the tokens' agreement with the first write of that prompt.
"""
import argparse
import json
import sys
import time

from kindi.arc import qwen35 as Q

PCFG = {"w15": ("0", "1", "0", "1"),        # gemmb only (w15 kept gemmb), no split-K
        "def": (None, None, None, None)}   # a344108's defaults for this engine: GD q6, GDKS 4, GDLRF 1, BK 4
FAX = {"pipe": "FA_PIPE=1+FA_NATIVE", "native": "FA_NATIVE"}


def set_pcfg(name):
    Q.GDM_ENV, Q.GDKS_ENV, Q.GDLRF_ENV, Q.BK_ENV = PCFG[name]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kindi.arc.wab")
    ap.add_argument("model")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--names", default="code2k,prose16k,prose32k")
    ap.add_argument("--ctx", type=int, default=40960)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--plain", type=int, default=48, help="plain (k=0) tokens written after each MTP write; 0 = none")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--runs", default="w15:pipe,def:pipe,def:native",
                    help="prompt config:attention build pairs; writes for one prompt config share its prefill")
    a = ap.parse_args(argv)
    P = json.load(open(a.prompts))
    runs = [tuple(r.split(":")) for r in a.runs.split(",")]
    set_pcfg("def")
    m = Q.Model(a.model, ctx=a.ctx)
    dev = m.dev
    assert m._fax() == FAX["pipe"], m._fax()
    ka = {f: (m.ka if Q.attn_options(fax=FAX[f]) == Q.attn_options(fax=m._fax()) else
              dev.build(Q.ATTN_CL, Q.attn_options(fax=FAX[f]))) for f in {f for _, f in runs} | {"pipe"}}
    graphs = {}
    print(json.dumps({"config": {"runs": a.runs, "gen": a.gen, "plain": a.plain, "rounds": a.rounds,
                                 "default_fax": m._fax(), "default_pcfg": list(m._pcfg())}}), flush=True)

    def use(pc, f):
        set_pcfg(pc)
        m.ka = ka[f]
        m.graphs = graphs.setdefault((pc, f), {})

    def write(n, kd):
        out = [m.tok] if kd else []
        passes = 0
        dev.sync()
        t = time.perf_counter()
        if kd:
            while len(out) < n:
                out += m.spec_step(kd)
                passes += 1
        else:
            tok = m.tok
            while len(out) < n:
                tok = int(m.forward([tok])[0])
                out.append(tok)
                passes += 1
        dev.sync()
        return out[:n], passes, time.perf_counter() - t

    snap = None
    for rnd in range(a.rounds):
        for name in a.names.split(","):
            ids = P[name]
            first = {}
            order = runs if rnd % 2 == 0 else runs[::-1]       # alternate the order between rounds
            done_pc = None
            for pc, f in sorted(order, key=lambda r: [x[0] for x in order].index(r[0])):
                if pc != done_pc:                               # one prefill per prompt config, default attention
                    use(pc, "pipe")
                    m.reset()
                    dev.sync()
                    t = time.perf_counter()
                    m.prefill(ids, kd=2)
                    dev.sync()
                    tp = time.perf_counter() - t
                    st = (m.pos, m.tok, list(m.dr))
                    snap = m.save_states(snap)
                    done_pc = pc
                    print(json.dumps({"round": rnd, "name": name, "pcfg": pc, "prompt": len(ids),
                                      "prefill_tps": round(len(ids) / tp)}), flush=True)
                use(pc, f)
                for kd, n, timed in ((2, 6, False), (2, a.gen, True), (0, 2, False), (0, a.plain, True)):
                    if n <= 1 or (kd == 0 and not a.plain):
                        continue
                    m.load_states(snap)
                    m.pos, m.tok, m.dr = st[0], st[1], list(st[2])
                    out, passes, tw = write(n, kd)
                    if not timed:
                        continue
                    ref = first.setdefault(kd, out)
                    same = next((i for i, (x, y) in enumerate(zip(out, ref)) if x != y), len(out))
                    print(json.dumps({"round": rnd, "name": name, "pcfg": pc, "fax": f, "mtp": kd, "gen": len(out),
                                      "passes": passes, "tok_per_pass": round(len(out) / passes, 3),
                                      "write_tps": round((len(out) - 1) / tw, 2) if kd else round(len(out) / tw, 2),
                                      "same_as_first": same}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
