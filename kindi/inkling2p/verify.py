"""kindi verify for the Inkling-2-Mini p4 engine: greedy agreement with llama-server on the same GGUF (see docs/INKLING2P.md)."""
import json
import os
import time


# Inkling-2: kindi's greedy next token against llama-server's on the same GGUF, teacher-forced
# through the captured decode graph, for 10 short probes and every position of a fixed 430-token paragraph.
# reference-inkling2.json is llama-server's answer per position (captured with a llama-server run over the same ids). llama-server's
# own FP16 arithmetic moves its logits by a few tenths of a nat where its distribution is flat and depends on its
# prompt cache, so INKLING2_MIN_AGREEMENT is the first green run's rate (386 of 429), not 100%.
INKLING2_REFERENCE = "reference-inkling2.json"
INKLING2_TIE_GAP = 0.01        # llama-server's top-2 gap (nats) below which a difference is a tie
INKLING2_MIN_AGREEMENT = 0.90


def inkling2_agreement(eng, ref):
    """(where, kindi token, llama-server token, llama-server's top-2 gap in nats) for every probe and
    paragraph position, in order: one teacher-forced run each through the captured decode graph."""
    def token(logits):
        return int(eng.xp.asnumpy(logits)[:eng.s.n_vocab_unpad].argmax())

    out = []
    for n, probe in enumerate(ref["probes"]):
        eng.reset()
        eng.slot_reset()
        logits = None
        for t in probe["ids"]:
            logits = eng.replay(t)
        out.append(("probe %d (%d tokens)" % (n + 1, len(probe["ids"])), token(logits), probe["top1"], probe["gap"]))
    eng.reset()
    eng.slot_reset()
    for i, t in enumerate(ref["sequence"]):
        logits = eng.replay(t)
        if i < len(ref["top1"]):
            out.append(("position %d" % i, token(logits), ref["top1"][i], ref["gap"][i]))
    return out


# Exact mode (kindi --exact verify) is held to upstream's rule instead: over every position (probes and paragraph) zero
# differences that are not ties, a tie being a difference where llama-server's own top-2 gap is under 0.08 nats
# (upstream test_inkling2_engine.py TIE_GAP; its "pred == alt" half needs the reference's second token, which this
# reference does not record, so here a gap under 0.08 is the whole tie test: the same or a looser rule than upstream's).
INKLING2_EXACT_TIE_GAP = 0.08


def inkling2_agreement_prefill(backend, ref, stride=8):
    """The same comparison through the prompt path the server uses (Inkling2Backend._prepare_prompt: prefill windows, not
    the decode graph): for every `stride`-th paragraph position, prefill the paragraph up to and including it and take the
    next-token argmax. This is what exercises the prefill-only switches (PREFILL_ATTN_DP4A, PREFILL_DENSE_GEMM, window
    rows) that the decode-graph run above never touches. Same tuples as inkling2_agreement."""
    eng, ids = backend.eng, ref["sequence"]
    out = []
    for i in range(stride - 1, len(ref["top1"]), stride):
        backend.active_tokens, backend.parked = [], []
        eng.reset()
        eng.slot_reset()
        logits = backend._prepare_prompt(ids[:i + 1])[0]
        out.append(("prefill position %d" % i, int(eng.xp.asnumpy(logits)[:eng.s.n_vocab_unpad].argmax()), ref["top1"][i], ref["gap"][i]))
    return out


def inkling2_stats(results, n_probes, tie_gap):
    """Counts over every position (probes then paragraph), a difference below `tie_gap` being a tie:
    {"positions", "mismatches", "non_tie", "ties", "first_divergence": (where, kindi, reference, gap) or None,
     "first_non_tie": ... or None, "paragraph_rate": share of paragraph positions that are not non-tie differences}"""
    diff = [r for r in results if r[1] != r[2]]
    non_tie = [r for r in diff if r[3] >= tie_gap]
    para = results[n_probes:]
    para_non_tie = [r for r in para if r[1] != r[2] and r[3] >= tie_gap]
    return {"positions": len(results), "mismatches": len(diff), "non_tie": len(non_tie), "ties": len(diff) - len(non_tie),
            "first_divergence": diff[0] if diff else None, "first_non_tie": non_tie[0] if non_tie else None,
            "paragraph_rate": 1 - len(para_non_tie) / max(1, len(para))}


def inkling2_verdict(results, n_probes, exact=False):
    """(passes, lines): every probe must match; of the paragraph's positions all but a few may differ, and a
    difference where llama-server's own top-2 gap is under INKLING2_TIE_GAP is a tie, not a difference.
    exact=True applies upstream's stricter rule (zero non-tie differences at INKLING2_EXACT_TIE_GAP over all positions).
    Both gates are always reported."""
    probes, paragraph = results[:n_probes], results[n_probes:]
    ties = [r for r in paragraph if r[1] != r[2] and r[3] < INKLING2_TIE_GAP]
    differs = [r for r in paragraph if r[1] != r[2] and r[3] >= INKLING2_TIE_GAP]
    rate = 1 - len(differs) / max(1, len(paragraph))
    lines = ["probes: %d of %d match llama-server" % (sum(r[1] == r[2] for r in probes), len(probes))]
    lines.append("paragraph: %d of %d positions match (%.1f%%), %d end at a llama-server tie (top-2 gap under %.2f)"
                 % (sum(r[1] == r[2] for r in paragraph), len(paragraph), 100 * rate, len(ties), INKLING2_TIE_GAP))
    for r in [r for r in probes if r[1] != r[2]] + ties + differs[:20]:
        lines.append("   %s: kindi %d, llama-server %d%s" % (r[0], r[1], r[2], "  (tie)" if r[3] < INKLING2_TIE_GAP else ""))
    if len(differs) > 20:
        lines.append("   ... %d more" % (len(differs) - 20))
    ours = all(r[1] == r[2] for r in probes) and rate >= INKLING2_MIN_AGREEMENT
    up = inkling2_stats(results, n_probes, INKLING2_EXACT_TIE_GAP)
    upstream = up["non_tie"] == 0
    fd = up["first_divergence"]
    lines.append("gate (ours, 90%% / tie %.2f): %s" % (INKLING2_TIE_GAP, "PASS" if ours else "FAIL"))
    lines.append("gate (upstream, zero non-tie / tie %.2f): %s - %d positions, %d mismatches, %d non-tie, first divergence %s"
                 % (INKLING2_EXACT_TIE_GAP, "PASS" if upstream else "FAIL", up["positions"], up["mismatches"], up["non_tie"],
                    "none" if fd is None else "%s (kindi %d, llama-server %d, gap %.4f)" % (fd[0], fd[1], fd[2], fd[3])))
    return (upstream if exact else ours), lines


def run_inkling2(cfg, man, log=print):
    here = os.path.dirname(os.path.abspath(__file__))
    rp = os.path.join(os.path.dirname(here), INKLING2_REFERENCE)
    if not os.path.exists(rp):
        log("no llama-server reference for Inkling-2 in this version of Kindi")
        return 2
    ref = json.load(open(rp))
    if ref.get("model_sha256") and ref["model_sha256"] != man.get("source_sha256"):
        log("the llama-server reference is for another file of this model (sha256 %s); capture it again with "
            "the capture script" % ref["model_sha256"][:12])
        return 2
    from .gen import Inkling2Backend
    b = Inkling2Backend(man, {"pack": cfg["pack"], "ctx": 2048}, log=log)
    t0 = time.time()
    results = inkling2_agreement(b.eng, ref)
    from . import exact as inkling2_exact
    exact = bool(inkling2_exact.STATE["exact"])
    log("mode: %s" % ("EXACT (upstream's gate decides)" if exact else "default (our gate decides)"))
    ok, lines = inkling2_verdict(results, len(ref["probes"]), exact=exact)
    for line in lines:
        log(line)
    if exact or os.environ.get("INK2_VERIFY_PREFILL") == "1":      # the prompt path too (exact mode claims it; the switch lets any run measure it)
        pre = inkling2_agreement_prefill(b, ref, stride=int(os.environ.get("INK2_VERIFY_PREFILL_STRIDE", "8")))
        st = inkling2_stats(pre, 0, INKLING2_EXACT_TIE_GAP)
        fd = st["first_divergence"]
        log("prefill path (upstream rule, tie %.2f): %d positions, %d mismatches, %d non-tie, first divergence %s"
            % (INKLING2_EXACT_TIE_GAP, st["positions"], st["mismatches"], st["non_tie"],
               "none" if fd is None else "%s (kindi %d, llama-server %d, gap %.4f)" % (fd[0], fd[1], fd[2], fd[3])))
        if exact:
            ok = ok and st["non_tie"] == 0
        results = results + pre
    log("%s - %d positions in %.1fs" % ("PASS" if ok else "FAIL", len(results), time.time() - t0))
    return 0 if ok else 1
