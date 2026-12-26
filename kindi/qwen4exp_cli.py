"""kindi convert / verify for Qwen3.8-Flash-Next GGUF files (architecture qwen4exp; backend "kindi_qwen4exp"). The
pack holds only kindi_pack.json: the engine (kindi.qwen4exp_gpu) reads the weights from the GGUF shards.

kindi verify is the Flash-Next gate (tools/qwen4exp_gate.py's test, on the card engine): the reference prompts and
the black-box greedy run with its top-2 log-probabilities (kindi/reference-qwen38-flash-next.jsonl, 8 prompts, 174
generated tokens) are read teacher-forced, and Kindi must pick the same top-1 token at every generated position. A
miss counts as a near-tie when the reference's own top-2 log-probabilities, or Kindi's own top-2 logits at that
position, are within 0.35 nats (the gate's --tie). It passes with no miss outside a near-tie; on the release file it gives 173 of 174 with the one miss a
near-tie (gap 0.14)."""
import json
import os
import re
import time

MODEL_ID = "qwen38-flash-next"
# the same engine runs Qwen3.6-35B-A3B (architecture qwen35moe, kindi/qwen35moe_gpu.py)
MODEL_IDS = {"qwen4exp": MODEL_ID, "qwen35moe": "qwen36-35b-a3b", "qwen35": "qwen38-27b"}   # qwen35: kindi/qwen35dense.py
QWEN4_A3B_ID = "qwen4-35b-a3b"
TIE = 0.35
# rows whose prompt is past the indexer's reach (Qwen4: 2,048 selected compressed keys at ratio 4, so past 8,192
# tokens the top-k selection starts to drop keys) are scored on their first LONG_SCORED tokens only, with near-ties
# up to LONG_TIE nats. There the reference does not agree with itself: on the same 32,768 ids llama.cpp's own
# default and 256-token batches pick different tokens from token 5 on (UD-IQ4_XS, 3090, 12-13: gaps 1.82 and 4.56
# in opposite directions), and Kindi's prompt chunk size moves its pick at the same places. One discrete selection
# over thousands of nearly equal index scores amplifies rounding; the first tokens still check the long read.
LONG_PROMPT = 8192
LONG_SCORED = 4
LONG_TIE = 0.6


def model_id(kv):
    """the served model id: by architecture, and for qwen35moe by the release (Ornith-1.5 is a qwen35moe file too)"""
    arch = kv.get("general.architecture")
    name = str(kv.get("general.basename") or kv.get("general.name") or "").strip()
    low = name.lower()
    if arch == "qwen35moe" and low.startswith("ornith-1.5"):
        return "ornith-1.5-35b-a3b"
    # Qwen4-35B-A3B is a qwen4exp file too (Flash-Next's architecture at 256 experts and width 2048)
    if arch == "qwen4exp" and int(kv.get("qwen4exp.expert_count", 512) or 512) != 512:
        if not name or low.startswith("qwen4-35b-a3b"):
            return QWEN4_A3B_ID
        # a file without the n-gram table (gr0010's Qwen4-35B-A3B-TableFree quants are named "Qad v2 3bit Hf")
        if "qwen4exp.ple.layers" not in kv and "qwen4exp.block_count" in kv:
            return QWEN4_A3B_ID + "-tablefree"
        slug = re.sub(r"[^a-z0-9.]+", "-", low).strip("-.")
        return slug or QWEN4_A3B_ID
    # a fine-tune of the family (another general.name) is served under its own name, not the release's id
    release = {"qwen35moe": ("qwen3.6",), "qwen35": ("qwen3.8", "qwen_qwen3.8")}.get(arch)
    if release and name and not low.startswith(release):
        slug = re.sub(r"[^a-z0-9.]+", "-", low).strip("-.")
        if slug:
            return slug
    return MODEL_IDS[arch]


def is_qwen4exp(g):
    arch = g.kv.get("general.architecture")
    if arch == "qwen35":
        # qwen35 is also the architecture of the ternary Bonsai files (PTQ1_0, GGUF type 143), which stay on the
        # ternary engine (kindi/convert.py); only a K-quant qwen35 file (Qwen3.8-27B dense) comes here
        return not any(ty == 143 for _, _, ty, _ in g.tensors)
    return arch in MODEL_IDS


def convert(g, gguf_path, out_dir, version, pack_format, sha256=None, log=print):
    from .packcheck import fast_hash
    from .qwen4exp_ref import shards
    kv = g.kv
    arch = kv.get("general.architecture")
    files = shards(gguf_path)
    os.makedirs(out_dir, exist_ok=True)
    man = {
        "kindi_version": version, "pack_format": pack_format, "backend": "kindi_qwen4exp",
        "model": kv.get("general.name"), "model_id": model_id(kv), "architecture": arch,
        "source_file": os.path.basename(gguf_path), "model_path": os.path.abspath(gguf_path),
        # the shards' sizes and fast hashes (the installer checks their sha256 at download; a full hash of 83 GB here
        # would take minutes): kindi serve and kindi verify check the sizes before they load
        "shards": [{"file": os.path.basename(f), "size": os.path.getsize(f), "fast": fast_hash(f)} for f in files],
        "source_sha256": None,
        "context_length": kv.get("%s.context_length" % arch),
    }
    with open(os.path.join(out_dir, "kindi_pack.json"), "w") as f:
        json.dump(man, f, indent=2)
    log("recognized %s (%s, %d shards): the Kindi Flash-Next engine; the weights stay in the GGUF files"
        % (man["model"], arch, len(files)))
    return man


def check_shards(man):
    """the shards are the ones the pack was made from (size; fast hash): raises SystemExit naming the file"""
    from .packcheck import fast_hash
    d = os.path.dirname(man["model_path"])
    for s in man.get("shards") or []:
        p = os.path.join(d, s["file"])
        if not os.path.exists(p):
            raise SystemExit("kindi: the Flash-Next shard %s is missing" % p)
        if os.path.getsize(p) != s["size"]:
            raise SystemExit("kindi: the Flash-Next shard %s has %d bytes, the pack was made with %d"
                             % (p, os.path.getsize(p), s["size"]))
        if fast_hash(p) != s["fast"]:
            raise SystemExit("kindi: the Flash-Next shard %s is not the file the pack was made from (fast hash)" % p)


def reference(model_id=MODEL_ID):
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "reference-%s.jsonl" % model_id)


def gate(model, rows, log=print, tie=TIE, witness=None):
    """teacher-forced top-1 agreement with the reference rows; returns the summary dict. witness: the exact fp32
    reference's margins stored beside the reference ({(row, pos): entry}, verify.witness_rows; the third witness)"""
    agree = total = ties = 0
    witness = witness or {}
    for ri, r in enumerate(rows):
        ids, gen = r["ids"], r["gen"]
        row_tie, note = tie, ""
        if len(ids) > LONG_PROMPT:
            gen = gen[:LONG_SCORED]
            row_tie, note = max(tie, LONG_TIE), "  (past the indexer's reach: first %d tokens, ties to %.2f)" % (
                LONG_SCORED, LONG_TIE)
        seq = ids + [g["id"] for g in gen]
        t1 = time.time()
        pc = getattr(model, "prompt_chunk", 0) or 8192
        if len(seq) - len(gen) > min(pc, 8192) and hasattr(model, "new_state"):
            # a row longer than one prompt chunk goes through a state, as a served prompt does: the prompt in the
            # engine's chunks (so a later chunk's attention to the earlier chunks' keys is checked: a chunk that saw
            # only its own keys passed the one-call path), then the generated tokens' rows (one call of a long
            # sequence would also hold all its activations at once)
            import torch
            st, n = model.new_state(), len(gen)
            first = model.logits(seq[:-n], last_n=1, state=st)            # the row of gen[0]
            lg = torch.cat([first[-1:], model.logits(seq[-n:-1], last_n=n - 1, state=st)]) if n > 1 else first[-1:]
        else:
            lg = model.logits(seq[:-1], last_n=len(gen))
        mine = lg.argmax(-1).cpu().tolist()
        miss = []
        for i, (g, k) in enumerate(zip(gen, mine)):
            total += 1
            if k == g["id"]:
                agree += 1
                continue
            top = g.get("top") or []
            gap = (top[0][1] - top[1][1]) if len(top) >= 2 and None not in (top[0][1], top[1][1]) else None
            from .verify import gaps_text, near_tie, top2_gap
            kg = top2_gap(lg[i])
            wt = witness.get((ri, i))
            t = near_tie(gap, kg, row_tie, inclusive=True, witness=wt, kindi_token=k)
            ties += t
            miss.append("token %d (%s%s%s)" % (i, gaps_text(gap, kg, "reference"), (", fp32 margin %.4f" % wt["margin"])
                                               if wt else "", ", a near-tie" if t else ""))
        log("prompt %-40r %s  %d/%d tokens  (%.1fs)%s%s" % (r.get("prompt", "")[:40], "PASS" if not miss else (
            "TIE" if all("near-tie" in x for x in miss) else "FAIL"), len(gen) - len(miss), len(gen),
            time.time() - t1, ("  " + "; ".join(miss)) if miss else "", note))
    return {"agree": agree, "total": total, "near_tie_misses": ties, "pass": agree + ties == total}


def verify_ctx(rows, default=8192):
    """the context the card engine is planned for in kindi verify: 0 (the engine's default, 8,192) when every row
    fits it, else the longest row rounded up to 1,024. The expert plan keeps room for the decoder's caches of that
    many positions; planned for 8,192, a 32K row ran the card out of memory (RTX 3090, Q4_K_M with every expert on
    the card, 12-14), while serving the same prompt at --ctx 32768 fit"""
    need = max((len(r["ids"]) + len(r["gen"]) for r in rows), default=0)
    return 0 if need <= default else (need + 1023) // 1024 * 1024


def rows_within(rows, ctx, log=print):
    """the reference rows whose prompt fits a context of ctx positions. The engine's context can be
    smaller than verify_ctx asked for: KINDI_QXG_LMAX in the environment wins (the installer runs the gate with the
    service's settings, 8,192 on a card with less than 11,000 MiB free), and the context fit lowers it on a small
    card. A longer row ran past the caches the expert plan kept room for: a Quadro M4000 8 GB ran out of card memory
    in the 32,768-token row (#138). Such a row is left out with a note; the service never reads a prompt that long."""
    keep = [r for r in rows if len(r["ids"]) <= ctx]
    for r in rows:
        if len(r["ids"]) > ctx:
            log("the %d-token row is left out: the engine's context here is %d positions (KINDI_QXG_LMAX; the server "
                "takes prompts up to that length)" % (len(r["ids"]), ctx))
    return keep


def verify(cfg, man, log=print):
    rp = reference(man.get("model_id") or MODEL_ID)
    check_shards(man)
    try:                                         # the reference is for one file: say so when this is another one
        from .fingerprint import _pack_file, classify
        fp, _ident = _pack_file(man)
        if fp is not None:
            _fam, ref, must, _may = classify(fp)
            # a family variant made from exactly this header (kindi/families.json: e.g. the Ornith-1.5 K1 Q3_K file)
            # brings its own reference
            own = ref and not must and ref.get("reference") and fp["header_sha256"] == ref.get("header_sha256") and                 os.path.join(os.path.dirname(os.path.abspath(__file__)), ref["reference"])
            if own and own.endswith(".jsonl") and os.path.exists(own):
                rp = own
            if not ref or must or ref.get("reference") != os.path.basename(rp) or (
                    fp["header_sha256"] != ref.get("header_sha256")):
                log("note: %s is not the file this reference was made from (%s); a miss can come from the other "
                    "weights or quants, not from Kindi" % (os.path.basename(man["model_path"]),
                                                          ref.get("file") if ref else "?"))
    except Exception:
        pass
    if not os.path.exists(rp):
        log("no reference for this model in this version of Kindi")
        return 2
    log("reference: %s" % os.path.basename(rp))
    rows = [json.loads(l) for l in open(rp) if l.strip()]
    # verify checks the exact path against the reference: fast mode (the default) is off here unless set explicitly
    os.environ.setdefault("KINDI_FAST", "0")
    from .qwen4exp_gen import CPUDecode, Engine
    t0 = time.time()
    if os.environ.get("KINDI_DEVICE", "gpu").lower() == "cpu":
        needed = max(len(row["ids"]) + len(row["gen"]) for row in rows)
        model = CPUDecode(man["model_path"], ctx=max(int(cfg["ctx"]), needed), log=log).model
    else:
        eng = Engine(man["model_path"], ctx=verify_ctx(rows), log=log)
        model = eng.gm
        rows = rows_within(rows, eng.ctx, log=log)
    from .verify import witness_rows
    s = gate(model, rows, log=log, witness=witness_rows(rp))
    log("%s: %d of %d tokens the reference's top-1, %d misses at near-ties (%.0f s)" % (
        "PASS" if s["pass"] else "FAIL", s["agree"], s["total"], s["near_tie_misses"], time.time() - t0))
    return 0 if s["pass"] else 1


def bench(cfg, man, log=print):
    """read speed of 512 / 4K token prompts, then plain write speed and (when the engine drafts) drafted write speed,
    each row with the CPU cores of the expert pool (C1b) and the drafted and accepted token counts of the run (C1c).
    The random prompt is seeded, so two processes read the same tokens."""
    import random
    from .cores import cores_used, spec_text
    cpu = os.environ.get("KINDI_DEVICE", "gpu").lower() == "cpu"
    from .qwen4exp_gen import CPUDecode, Engine
    ctx = int(cfg.get("ctx") or 0)
    eng = (CPUDecode if cpu else Engine)(man["model_path"], ctx=ctx or 8192, log=log)
    cores = cores_used("flashnext")
    sync = (lambda: None) if cpu else eng.torch.cuda.synchronize
    where = "CPU" if cpu else "card(s) %s" % ",".join(str(d) for d in eng.devices)
    log("Flash-Next bench: %s, %d CPU cores for the experts, %d-token context, drafting %s" % (
        where, cores, eng.ctx, "on" if eng.draft_on else "off"))
    random.seed(7)
    n_write = 48
    for n in [x for x in (512, 4096) if x + 2 * n_write + 64 < eng.ctx]:
        ids = [random.randrange(1000, 100000) for _ in range(n)]
        eng.reset()
        sync()
        t0 = time.time()
        tok = eng.prefill(ids, 0) if not cpu else eng.prefill(ids)
        sync()
        read = n / (time.time() - t0)
        for _ in range(8):                                       # warm-up
            tok = eng.step(tok)
        sync()
        t0 = time.time()
        for _ in range(n_write):
            tok = eng.step(tok)
        sync()
        plain = n_write / (time.time() - t0)
        log("context %5d: read %7.1f tok/s, write %6.2f tok/s plain, %d CPU cores, drafted 0, accepted 0" % (
            n, read, plain, cores))
        if eng.draft_on:
            eng.reset()
            # the clock starts after the first token: start_drafted reads the prompt (4,096 tokens at 108 tok/s on a
            # P100 made the drafted row 1.4 tok/s against 35.6 plain); the plain row above times only the steps too
            first = eng.start_drafted(ids, n_write + 1)
            sync()
            t0 = time.time()
            tok, got = first, 0
            while got < n_write:
                nxt = eng.step(tok)
                if nxt == tok and not eng.drafting_now():
                    break
                tok, got = nxt, got + 1
            sync()
            dt = time.time() - t0
            st = dict(eng.dstats)
            eng.end_drafted()
            log("context %5d: write %6.2f tok/s drafted (greedy), %d CPU cores, %s, %d passes" % (
                n, got / dt, cores, spec_text(st), int(st.get("passes", 0))))
    return 0
