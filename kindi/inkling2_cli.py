"""Local text inference for an Inkling 2 Mini GGUF, and kindi convert for it (backend "kindi_inkling2": the pack
holds only kindi_pack.json; the engine reads the weights from the GGUF file itself)."""
import json
import os
import sys

from .inkling2 import Engine
from .inkling2_tokenizer import Inkling2Tokenizer


def run(args):
    def log(message):
        print(message, file=sys.stderr)

    eng = Engine(args.gguf, ctx=args.ctx or 2048, log=log, exact=getattr(args, "exact", None))
    try:
        tok = Inkling2Tokenizer(eng.gguf.kv)
        prompt = args.prompt
        if not args.raw:
            from .inkling2_chat import render
            prompt = render(eng.model_path, [{"role": "user", "content": prompt}], enable_thinking=False)
        ids = tok.encode(prompt, special=not args.raw)
        if not ids or len(ids) > eng.ctx:
            log("inkling: prompt must encode to between 1 and %d tokens" % eng.ctx)
            return 2
        stop = {tok.eos, tok.eot}
        out = eng.generate(ids, args.max_tokens, stop=stop)
        if out and out[-1] in stop:
            out.pop()
        print(tok.decode(out))
        return 0
    finally:
        eng.close()


def is_inkling(g):
    return g.kv.get("general.architecture") in ("inkling2_loop", "inkling2")


def convert(g, gguf_path, out_dir, version, pack_format, sha256, log=print):
    from collections import Counter
    os.makedirs(out_dir, exist_ok=True)
    kv = g.kv
    arch = kv.get("general.architecture", "inkling2_loop")
    man = {
        "kindi_version": version, "pack_format": pack_format, "backend": "kindi_inkling2",
        "model": kv.get("general.name"), "model_id": "inkling-2-mini",
        "source_file": os.path.basename(gguf_path), "model_path": os.path.abspath(gguf_path),
        "source_sha256": sha256(gguf_path), "context_length": kv.get(arch + ".context_length"),
        "tensor_types": dict(Counter(str(t) for _, _, t, _ in g.tensors)),
    }
    with open(os.path.join(out_dir, "kindi_pack.json"), "w") as f:
        json.dump(man, f, indent=2)
    log("recognized %s (Inkling 2, %d tensors): Kindi Inkling engine; the weights stay in the GGUF file"
        % (man["model"], len(g.tensors)))
    return man


INKLING_TIE = 0.35          # the Arc gate's near-tie limit (kindi/arc/arcverify.py TIE)


def verify(cfg, man, log=print):
    """`kindi verify` for an Inkling 2 Mini pack on CUDA (1.2; before, the pack fell through to the ternary path and
    stopped on index.json): the llama.cpp rows shipped with Kindi (reference-inkling2-mini.json, made from the
    UD-Q4_K_M GGUF), teacher-forced through the engine twice, the prompt read in chunks and then every row as a
    decode step, with the Arc gate's near-tie rule (a miss where llama.cpp's or Kindi's top-2 gap is within 0.35)"""
    import time
    from .packcheck import check, PackError
    ref = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference-inkling2-mini.json")))
    if ref["model"] not in man.get("source_file", ""):
        log("no llama.cpp reference for %s in this version of Kindi (the shipped rows are for %s.gguf)"
            % (man.get("source_file"), ref["model"]))
        return 2
    try:
        n = check(cfg["pack"], "full", man)
        log("pack files: %s" % ("%d checked (size and sha256)" % n if n else "no record"))
    except PackError as e:
        log("FAIL: %s" % e)
        return 1
    cases = ref["cases"]
    need = max(len(c["ids"]) + len(c["expected"]) for c in cases)
    t0 = time.time()
    eng = Engine(man["model_path"], ctx=max(2048, -(-need // 256) * 256), log=log)
    ok = all([_ink_gate(eng, cases, True, log), _ink_gate(eng, cases, False, log)])
    log("%s: inkling-2-mini against llama.cpp (%.0f s)" % ("PASS" if ok else "FAIL", time.time() - t0))
    return 0 if ok else 1


def _ink_gate(eng, cases, prompt_path, log):
    """one teacher-forced pass over the cases: prompt_path, the prompt read as a prompt (prefill), else every prompt
    row as a decode step; then each expected token as a decode step. Returns True when every miss is a near-tie"""
    agree = total = ties = 0
    misses = []
    for c in cases:
        ids, exp, gaps, alt = c["ids"], c["expected"], c.get("gap") or [], c.get("alt") or []
        eng.reset()
        if prompt_path:
            top, kg = eng.prefill(list(ids), pos=0, return_gap=True)
        else:
            for t in ids:
                top, kg = eng.step(int(t), return_gap=True)
        for i, e in enumerate(exp):
            total += 1
            if top == e:
                agree += 1
            else:
                rg = gaps[i] if i < len(gaps) else None
                nt = (rg is not None and abs(rg) <= INKLING_TIE) or abs(kg) <= INKLING_TIE
                ties += nt
                misses.append({"case": c["name"], "pos": i, "ref": e, "kindi": top, "ref_gap": rg,
                               "kindi_gap": round(kg, 4), "near_tie": bool(nt), "alt": alt[i] if i < len(alt) else None})
            if i + 1 < len(exp):
                top, kg = eng.step(int(e), return_gap=True)
    ok = agree + ties == total
    log("gate (%s): %s, %d / %d agree, %d near-tie misses, %d hard misses" % (
        "prompt read" if prompt_path else "decode steps", "PASS" if ok else "FAIL", agree, total, ties,
        total - agree - ties))
    for x in misses:
        log("  miss %s" % x)
    return ok


def capture_reference(eng, prompts, n_decode=16):
    """Capture a deterministic fp16-KV teacher-forcing reference for an Inkling 2 Mini Engine.

    prompts: list of {"name": str, "ids": [int, ...]} dicts.
    Returns a list of cases compatible with `_ink_gate` / `verify_cases` (recording greedy
    token IDs and top-2 logit gaps from token-by-token stepping on `eng`)."""
    cases = []
    for p in prompts:
        ids = [int(t) for t in p["ids"]]
        eng.reset()
        top, gap = 0, 0.0
        for t in ids:
            top, gap = eng.step(t, return_gap=True)
        expected, gaps = [int(top)], [round(float(gap), 4)]
        for _ in range(max(0, int(n_decode) - 1)):
            top, gap = eng.step(int(top), return_gap=True)
            expected.append(int(top))
            gaps.append(round(float(gap), 4))
        cases.append({
            "name": p["name"],
            "ids": ids,
            "expected": expected,
            "gap": gaps,
        })
    return cases


def verify_cases(eng, cases, log=print):
    """Run the Inkling exactness gate (both prefill prompt read and step-by-step decode) against `cases`.
    Returns True iff both passes have zero non-tie misses (gap <= INKLING_TIE)."""
    return all([_ink_gate(eng, cases, True, log), _ink_gate(eng, cases, False, log)])
