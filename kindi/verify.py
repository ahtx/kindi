"""kindi verify: greedy output vs llama.cpp's reference for the same model file (4 prompts, the first 40 tokens
llama.cpp generated from them at temperature 0). Every token must match. reference.json is the 2B; reference-4b.json,
-9b.json and -27b.json the others (the 27B with llama.cpp's q8_0 K/V cache, as Kindi's 27B engine)."""
import json
import os
import re
import time


def find_reference(pack):
    """(reference path or None, why): the llama.cpp reference for the pack's source file. The file is identified by
    the sha256 kindi convert recorded (kindi.catalog_id), never by its file name: a renamed GGUF keeps its reference,
    and a file Kindi has no reference for gets a clear message, not another model's reference."""
    from . import catalog_id
    here = os.path.dirname(os.path.abspath(__file__))
    man = json.load(open(os.path.join(pack, "kindi_pack.json")))
    sha = man.get("source_sha256")
    v = catalog_id.variant_for(man)
    if v is not None:
        if not v.get("reference") or not os.path.exists(os.path.join(here, v["reference"])):
            return None, "no llama.cpp reference for %s in this version of Kindi" % v.get("model_id")
        return os.path.join(here, v["reference"]), "the llama.cpp reference for %s" % v.get("model_id")
    if sha:
        return None, ("no llama.cpp reference for this source file (%s, sha256 %s...): kindi verify compares against "
                      "llama.cpp's output for a release file Kindi knows (kindi models lists them), so a re-quantized "
                      "or edited GGUF has none" % (man.get("source_file") or "?", sha[:12]))
    # a manifest without the source sha256 (not written by any released kindi convert): its names
    if man.get("model_id") == "bonsai25-27b" or man.get("model") == "Ternary-Bonsai-2.5-27B":
        p = os.path.join(here, "reference-bonsai25-27b.json")
        return (p if os.path.exists(p) else None), "no llama.cpp reference for bonsai25-27b in this version of Kindi"
    m = re.search(r"-(\d+)B[-_.]", man.get("source_file", "") + ".") or re.search(r"(\d+)B", man.get("model", ""))
    if not m:
        return None, "no llama.cpp reference: the pack records neither its source file's sha256 nor a model size"
    size = m.group(1) + "b"
    p = os.path.join(here, "reference.json" if size == "2b" else "reference-%s.json" % size)
    return (p if os.path.exists(p) else None), "no llama.cpp reference for a %s model in this version of Kindi" % size


def reference_for(pack):
    """The reference file for the pack's model (find_reference), or None."""
    return find_reference(pack)[0]


GEMMA4_MIN_PREFIX = 12      # Gemma 4: every prompt must agree with llama.cpp on at least this many first tokens


def gemma4_reference(man):
    """the path of the llama.cpp reference shipped for this Gemma 4 / Nemotron model"""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference-%s.json" % man.get("model_id", ""))


def run_gemma4(cfg, man, log=print):
    """Nemotron / Gemma 4: Kindi quantizes activations to int8 and sums in its own order, so it is not token-exact
    with llama.cpp. Each prompt must agree with llama.cpp's greedy output on its first GEMMA4_MIN_PREFIX tokens."""
    import cupy as cp
    rp = gemma4_reference(man)
    if not os.path.exists(rp):
        log("no llama.cpp reference for this model in this version of Kindi")
        return 2
    ref = json.load(open(rp))
    from .gemma4_run import open_engine
    eng = open_engine(man, cfg["pack"], 2048, "verify", log=log, server_url=cfg.get("server_url"))
    if eng is None:                      # #135: a plain message (free/total MiB, the server hint), not a MemoryError
        return 2
    ok_all, tok, dt = True, 0, 0.0
    for i, r in enumerate(ref["prompts"]):
        ids, want = r["ids"], r["expected"]
        cp.cuda.Device().synchronize(); t0 = time.time()
        eng.forward_batch(ids[:-1], 0); t = int(cp.argmax(eng.forward(ids[-1], len(ids) - 1)).item()); got = [t]
        for pos in range(len(ids), len(ids) + len(want) - 1):
            t = int(cp.argmax(eng.forward(t, pos)).item()); got.append(t)
        cp.cuda.Device().synchronize(); dt += time.time() - t0; tok += len(ids) + len(got)
        pre = next((k for k in range(len(want)) if got[k] != want[k]), len(want))
        ok = pre >= GEMMA4_MIN_PREFIX
        ok_all &= ok
        log("prompt %d %-60s %s  the first %d of %d tokens agree" % (i + 1, repr(r["prompt"])[:60], "PASS" if ok else "FAIL",
                                                                     pre, len(want)))
    log("%s - %.1f tokens/s over the run" % (("ALL PASS: each prompt agrees with llama.cpp on its first %d tokens or more"
                                              % GEMMA4_MIN_PREFIX) if ok_all else "FAIL", tok / dt))
    return 0 if ok_all else 1


# a first difference where llama.cpp's own top-2 log-probability gap (reference "gap", tools/bonsai_gaps.py) is under
# TIE_GAP nats, or where Kindi's own top-2 gap there is under TIE_GAP, or where Kindi gives the token of another
# llama.cpp run ("alt"), is a tie, as in nanbeige_cli
TIE_GAP = 0.01


def top2_gap(v):
    """Kindi's own top-2 gap: the difference between the two largest logits of one position (a numpy, cupy or torch
    vector). A logit difference is the log-probability difference, the unit of the reference gaps. None: no vector."""
    import numpy as np
    if v is None:
        return None
    if hasattr(v, "detach"):
        v = v.detach().float().cpu().numpy()
    elif hasattr(v, "get") and not isinstance(v, dict):
        v = v.get()
    v = np.asarray(v, np.float64).ravel()
    v = v[np.isfinite(v) & (v > -1e30)]                # masked slots (a head shortlist) hold -inf or -3e38
    if v.size < 2:
        return None
    a = np.partition(v, -2)[-2:]
    return float(a[1] - a[0])


def near_tie(ref_gap, kindi_gap, limit, inclusive=False, witness=None, kindi_token=None):
    """a miss is a near-tie when EITHER engine's top-2 gap at it is within the family's limit (Amir, 2026-11-29):
    the reference's (llama.cpp's) gap, or Kindi's own gap at the same position. Third witness (lead, 2026-12-03):
    witness = the exact fp32 reference's entry at this position (witness_rows), when one is stored; its top-2 margin
    within the limit makes the miss a near-tie if Kindi's token is one of the fp32 top-2"""
    def within(g):
        return g is not None and (abs(g) <= limit if inclusive else abs(g) < limit)
    if witness is not None and within(witness["margin"]) and (
            kindi_token is None or kindi_token in [t for t, _ in witness["top2"]]):
        return True
    return within(ref_gap) or within(kindi_gap)


def witness_rows(reference_path):
    """{(row, pos): entry} of the exact fp32 reference's margins stored beside a gate reference
    (REFERENCE.fp32-witness.json, e.g. kindi/reference-ornith-1.5-35b-a3b.fp32-witness.json); {} when there is none.
    An entry's "prompt" is the row's index in the reference file (0-based), not its text: the gates look positions
    up as (row index, generated position)"""
    import json
    base = reference_path[:-len(".jsonl")] if reference_path.endswith(".jsonl") else os.path.splitext(reference_path)[0]
    p = base + ".fp32-witness.json"
    if not os.path.exists(p):
        return {}
    return {(r["prompt"], r["pos"]): r for r in json.load(open(p))["rows"]}


def gaps_text(ref_gap, kindi_gap, who="llama.cpp"):
    def f(g):
        return "%.4f" % g if g is not None else "?"
    return "%s top-2 gap %s, Kindi top-2 gap %s" % (who, f(ref_gap), f(kindi_gap))


def gap_after(eng, seq):
    """Kindi's top-2 gap at the token after seq: one more prefill of the prompt and Kindi's tokens before the miss
    (only on a miss). None when the engine does not give its logits."""
    seq = [int(t) for t in seq]
    try:
        if hasattr(eng, "candidates"):                 # Lightning: the tokens within 10 of the best
            eng.reset()
            eng.prefill(seq, 0)
            c = eng.candidates(10.0)
            if c is None:
                return None
            return float(c[1][0] - c[1][1]) if len(c[1]) >= 2 else 10.0
        if hasattr(eng, "prefill_batch") and callable(getattr(eng, "logits", None)):   # Nanbeige, LFM3
            if hasattr(eng, "reset"):
                eng.reset()
            eng.prefill_batch(seq)
            return top2_gap(eng.logits())
        if hasattr(eng, "reset") and hasattr(eng, "prefill") and not callable(getattr(eng, "logits", None)) \
                and hasattr(eng, "m"):                                             # the dense card engine
            eng.prefill(seq, 0)
            return top2_gap(eng.logits)
        eng.generate(seq, 1)                           # the ternary engine leaves the logits in ylog
        if getattr(eng, "ylog", None) is not None:
            return top2_gap(eng.ylog[:eng.ylog_n])
    except Exception:
        return None
    return None


def run(cfg, log=print):
    man0 = json.load(open(os.path.join(cfg["pack"], "kindi_pack.json")))
    if man0.get("backend") in ("kindi_arc", "kindi_arc_inkling"):      # the Intel Arc engine (no CUDA)
        from .arc.arcverify import run as arc_verify
        return arc_verify(cfg, man0, log=log)
    try:
        import cupy as cp
    except ImportError:
        cp = None
    from .engine import make_engine
    import numpy as np
    pack = cfg["pack"]
    man = json.load(open(os.path.join(pack, "kindi_pack.json")))
    if man.get("backend") == "kindi_gemma4":
        return run_gemma4(cfg, man, log=log)
    if man.get("backend") in ("kindi_nanbeige", "kindi_kq"):
        from .nanbeige_cli import verify
        return verify(cfg, man, log=log)
    if man.get("backend") == "kindi_qwen4exp":
        from .qwen4exp_cli import verify
        return verify(cfg, man, log=log)
    if man.get("backend") == "kindi_lightning":
        from .lightning_cli import verify
        return verify(cfg, man, log=log)
    if man.get("backend") == "kindi_dense":          # the dense families (Llama, Qwen, Gemma, Phi, OLMo 3): no Bonsai engine
        from .dense_cli import verify
        return verify(cfg, man, log=log)
    if man.get("backend") == "kindi_inkling2":       # Inkling 2 Mini on CUDA (1.2; before: index.json not found)
        from .inkling2_cli import verify
        return verify(cfg, man, log=log)
    rp, why = find_reference(pack)
    if rp is None:
        log(why)
        return 2
    ref = json.load(open(rp))
    if ref.get("source_sha256") and ref["source_sha256"] != man.get("source_sha256"):
        log("no llama.cpp reference for this source checkpoint")
        return 2
    from .packcheck import check, PackError
    try:                                    # B16: every pack file as kindi convert wrote it (sha256)
        n = check(pack, "full", man)
    except PackError as e:
        log("FAIL: %s" % e)
        return 1
    log("pack files: %s" % ("%d checked (size and sha256)" % n if n else "no record (a pack from before 0.7.0; "
                                                                          "kindi convert --force adds it)"))
    cl = os.path.join(pack, "head_clusters.npz")
    need = max(len(r["ids"]) + len(r["expected"]) for r in ref["prompts"])   # the long-prompt row (1.0) needs > 1024
    eng = make_engine(pack, ctx=max(1024, -(-need // 256) * 256), clusters=dict(np.load(cl)) if os.path.exists(cl) else None, log=log,
                      tandem=cfg.get("tandem", "off"), cpu_layers=cfg.get("tandem_cpu_layers"), gpu=cfg.get("tandem_gpu"))
    ok_all, tok, dt, ties = True, 0, 0.0, 0
    for i, r in enumerate(ref["prompts"]):
        sync = (lambda: cp.cuda.Device().synchronize()) if cp is not None and hasattr(eng, "k") else (lambda: None)
        sync()
        t0 = time.time()
        got = eng.generate(r["ids"], len(r["expected"]))
        sync()
        t = time.time() - t0
        n = sum(1 for a, b in zip(got, r["expected"]) if a == b)
        ok = got == r["expected"]
        state, j, gap, kgap = "PASS" if ok else "FAIL", None, None, None
        if not ok:
            j = next(k for k, (a, b) in enumerate(zip(got, r["expected"])) if a != b)
            gap = r["gap"][j] if r.get("gap") and j < len(r["gap"]) else None
            kgap = gap_after(eng, r["ids"] + got[:j])
            alt = r.get("alt") or []
            if near_tie(gap, kgap, TIE_GAP) or (j < len(alt) and alt[:j + 1] == got[:j + 1]):
                # a dead heat in llama.cpp's or Kindi's own top two, or the token another llama.cpp run of the same
                # file gives there (tools/bonsai_gaps.py "alt"): the Nanbeige backend's rule
                state = "TIE"
                ties += 1
        ok_all &= state != "FAIL"
        tok += len(r["ids"]) + len(got)
        dt += t
        log("prompt %d %-60s %s  %d/%d tokens match  (%.1fs)" % (i + 1, repr(r["prompt"])[:60], state, n, len(r["expected"]), t))
        if not ok:
            log("   first difference at token %d (%s)" % (j, gaps_text(gap, kgap)))
    if ok_all and ties:
        log("PASS: %d of %d prompts token-exact, %d end at a llama.cpp tie, 0 fail - %.1f tokens/s over the run" % (
            len(ref["prompts"]) - ties, len(ref["prompts"]), ties, tok / dt))
    else:
        log("%s - %.1f tokens/s over the run" % ("ALL PASS: token-exact with llama.cpp" if ok_all else "FAIL", tok / dt))
    return 0 if ok_all else 1
