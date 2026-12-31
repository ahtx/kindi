"""kindi convert / verify / bench for llama-architecture K-quant and I-quant GGUF files (backend "kindi_nanbeige").
The pack holds only kindi_pack.json: the engine (nanbeige.py) reads the weights from the GGUF file itself."""
import json
import os
import time

SUPPORTED_TYPES = {0, 12, 13, 14, 18, 21, 22}     # F32, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S, IQ2_S
TIE_GAP = 0.01                                     # nats: a dead heat between llama.cpp's top two tokens


def is_llama_iq(g):
    """a GGUF that the nanbeige engine runs: llama architecture (Nanbeige, MiniCPM5) or LFM3, K/I-quants"""
    if g.kv.get("general.architecture") not in ("llama", "lfm3"):
        return False
    if not {t for _, _, t, _ in g.tensors} <= SUPPORTED_TYPES:
        return False
    if g.kv.get("general.architecture") == "llama":              # the engine loads output.weight: a tied head has none
        return any(n == "output.weight" for n, _, _, _ in g.tensors)
    return True


QWEN2_PRE = ("qwen2", "deepseek-r1-qwen")


def is_qwen2_kq(g):
    """a qwen2 GGUF (Qwen2.5, DeepSeek-R1-Distill-Qwen) that this engine runs: K-quant tensors, its own output head,
    128-wide heads with 4, 5, 7 or 8 query heads per K/V head (Qwen2.5 3B, 7B, 14B, 32B and the R1-Distill-Qwen models), Qwen's
    byte-level BPE and a chat template (the server, kq_gen.py, renders the file's own template: ChatML for Qwen2.5,
    the <｜User｜>/<｜Assistant｜> turns of R1-Distill, which has no <|im_start|>). convert.choose_backend sends such a
    file here where the dense engine cannot run it."""
    kv = g.kv
    if kv.get("general.architecture") != "qwen2" or not {t for _, _, t, _ in g.tensors} <= SUPPORTED_TYPES:
        return False
    if kv.get("tokenizer.ggml.model") != "gpt2" or kv.get("tokenizer.ggml.pre") not in QWEN2_PRE \
            or not kv.get("tokenizer.chat_template"):
        return False
    if not any(n == "output.weight" for n, _, _, _ in g.tensors):
        return False
    try:
        e, h, hkv = (int(kv["qwen2." + k]) for k in ("embedding_length", "attention.head_count", "attention.head_count_kv"))
    except (KeyError, TypeError, ValueError):
        return False
    return e == 128 * h and h % hkv == 0 and h // hkv in (4, 5, 7, 8)


OLMO2_PRE = ("dbrx",)


def is_olmo2_kq(g):
    """an olmo2 GGUF (OLMo 3 / OLMo 3.1) that the K-quant engine can run: K-quant tensors, its own output head, 128-wide
    heads with 1, 4, 5, 7 or 8 query heads per K/V head (7B 32/32, 32B 40/8), byte-level BPE with the dbrx pre-tokenizer
    and a chat template. convert.choose_backend sends such a file here where the dense engine cannot run it (Kepler,
    AMD) or the file does not fit its one card (the 32B on two cards)."""
    kv = g.kv
    if kv.get("general.architecture") != "olmo2" or not {t for _, _, t, _ in g.tensors} <= SUPPORTED_TYPES:
        return False
    if kv.get("tokenizer.ggml.model") != "gpt2" or kv.get("tokenizer.ggml.pre") not in OLMO2_PRE \
            or not kv.get("tokenizer.chat_template"):
        return False
    if not any(n == "output.weight" for n, _, _, _ in g.tensors):
        return False
    try:
        e, h, hkv = (int(kv["olmo2." + k]) for k in ("embedding_length", "attention.head_count", "attention.head_count_kv"))
    except (KeyError, TypeError, ValueError):
        return False
    return e == 128 * h and h % hkv == 0 and h // hkv in (1, 4, 5, 7, 8)


def serves(g):
    """the server layer of these engines (kindi/kq_gen.py, kindi/nanbeige_gen.py) writes ChatML turns: a vocabulary
    without <|im_start|> (Llama 3, Mistral) can be loaded and run here but not served"""
    return "<|im_start|>" in (g.kv.get("tokenizer.ggml.tokens") or ())


def backend_of(g):
    """kindi_nanbeige (SentencePiece: Nanbeige) or kindi_kq (byte-level BPE models on the same kernels: MiniCPM5,
    LFM3; their server backend is kindi/kq_gen.py)"""
    if g.kv.get("general.architecture") == "lfm3" or g.kv.get("tokenizer.ggml.model") == "gpt2" or not serves(g):
        return "kindi_kq"
    return "kindi_nanbeige"


def model_id(g):
    """nanbeige-33b (basename Nanbeige4.3: the version is dropped), minicpm5-2.6b (MiniCPM5: no dotted version, kept)"""
    name = (g.kv.get("general.basename") or g.kv.get("general.name") or "llama").lower().replace(" ", "")
    size = (g.kv.get("general.size_label") or "").lower()
    if "." in name:
        short = name.split(".")[0].rstrip("0123456789")
        if short and short[-1] not in "-_":      # a version glued to the name (Nanbeige4.3); Meta-Llama-3.1 keeps it
            name = short
    return "%s-%s" % (name, size) if size and size not in name else name     # ("Olmo-3-7B-Instruct" keeps its id)


def tokenizer(kv):
    """SentencePiece (Nanbeige: GGUF tokenizer model "llama") or byte-level BPE (MiniCPM5, LFM3: "gpt2")"""
    if kv.get("tokenizer.ggml.model") == "gpt2":
        from .bpe_tok import BPETokenizer
        return BPETokenizer(kv)
    from .spm import SPM
    return SPM(kv)


def chat_ids(tok, model_path, messages, tools=None, enable_thinking=True):
    """the prompt ids of a chat as llama.cpp's server makes them: Nanbeige's own renderer (its leading <|im_start|> is
    the BOS), else the GGUF's chat template through jinja2"""
    if tok.__class__.__name__ == "SPM":
        from .nanbeige_chat import render, prompt_ids
        return prompt_ids(tok, render(messages, tools=tools, enable_thinking=enable_thinking))
    from .lightning_chat import render
    return tok.encode(render(model_path, messages, tools=tools, enable_thinking=enable_thinking, special=True))


def convert(g, gguf_path, out_dir, version, pack_format, sha256, log=print):
    from collections import Counter
    os.makedirs(out_dir, exist_ok=True)
    kv = g.kv
    man = {
        "kindi_version": version, "pack_format": pack_format, "backend": backend_of(g),
        "arch": kv.get("general.architecture"),
        "model": kv.get("general.name"), "model_id": model_id(g),
        "source_file": os.path.basename(gguf_path), "model_path": os.path.abspath(gguf_path),
        "source_sha256": sha256(gguf_path),
        "context_length": kv.get("%s.context_length" % kv.get("general.architecture")),
        "tensor_types": dict(Counter(str(t) for _, _, t, _ in g.tensors)),
        "chat_template": kv.get("tokenizer.chat_template", ""),
    }
    with open(os.path.join(out_dir, "kindi_pack.json"), "w") as f:
        json.dump(man, f, indent=2)
    log("recognized %s (%s architecture, %d tensors): Kindi K/I-quant engine; the weights stay in the GGUF file"
        % (man["model"], man["arch"], len(g.tensors)))
    return man


def _engine(cfg, man, ctx, log):
    if man.get("arch") == "lfm3":
        from .lfm3 import LfmEngine
        return LfmEngine(man["model_path"], ctx=ctx, log=log)
    from .nanbeige import Engine
    return Engine(man["model_path"], ctx=ctx, kv=(cfg or {}).get("kv_cache"), log=log)


def _reference(here, man, kv):
    """the llama.cpp reference for this model file and K/V cache type, reference-<model id>-<first 8 digits of the
    file's sha256>-<kv>.json; else the model's first reference, reference-<model id>.json (its f16 K/V file)"""
    mid, sha = man.get("model_id", ""), man.get("source_sha256") or ""
    names = ["reference-%s-%s-%s.json" % (mid, sha[:8], kv)]
    if kv == "f16":                                    # only the f16 cache falls back to the model's first reference
        names.append("reference-%s.json" % mid)
    for n in names:
        if os.path.exists(os.path.join(here, n)):
            return os.path.join(here, n)
    return None


def verify(cfg, man, log=print):
    """greedy output against llama.cpp (CUDA, default batch) on the reference prompts (raw, chat, 512 / 2K / 8K).
    Every token must agree, with one exception: llama.cpp itself gives other tokens with another batch size (-ub 1,
    the "alt" run of the reference) at points where its top two choices are close. A prompt whose first difference
    is such a point (Kindi gives the token of the alt run there, or llama.cpp's or Kindi's top-2 gap is under
    TIE_GAP) is a tie and
    ends there. Any other difference fails. The tokenizer and the chat template are checked on the same prompts."""
    from .gguf import GGUF
    from .verify import gap_after, gaps_text, near_tie
    here = os.path.dirname(os.path.abspath(__file__))
    want_kv = (cfg or {}).get("kv_cache") or os.environ.get("KINDI_KV_CACHE") or ""
    rp = _reference(here, man, want_kv if want_kv in ("f16", "q8_0") else "f16")
    if rp is None:
        log("no llama.cpp reference for this model in this version of Kindi")
        return 2
    ref = json.load(open(rp))
    need = max(len(r["ids"]) + len(r["expected"]) for r in ref["prompts"])
    eng = _engine(cfg, man, need + 64, log)
    if eng.kv != (want_kv or "f16"):                   # kv_cache auto: the reference of the cache the engine chose
        rp = _reference(here, man, eng.kv)
        if eng.kv != "f16" and (rp is None or not os.path.basename(rp).endswith("-%s.json" % eng.kv)):
            log("no llama.cpp reference for kv_cache %s" % eng.kv)
            return 2
        ref = json.load(open(rp))
    log("reference %s: %s" % (os.path.basename(rp), ref["source"].split(";")[0]))
    tok = tokenizer(GGUF(man["model_path"]).kv)
    ok_tok = True
    for r in ref["prompts"]:
        if "messages" in r:
            ids = chat_ids(tok, man["model_path"], r["messages"])
        elif "text" in r:
            ids = tok.encode(r["text"])
        else:
            continue
        if ids != r["ids"]:
            ok_tok = False
            log("tokenizer / template: %s differs from llama.cpp" % r["prompt"][:50])
    log("tokenizer and chat template: %s" % ("the same ids as llama.cpp" if ok_tok else "DIFFERENT ids"))
    if man.get("backend") == "kindi_kq":
        return _verify_forced(eng, ref, ok_tok, log)
    fails = ties = 0
    t0 = time.time()
    for r in ref["prompts"]:
        want = r["expected"]
        got = eng.generate(r["ids"], len(want))
        pre = next((k for k in range(len(want)) if got[k] != want[k]), len(want))
        gap = r["gap"][pre] if pre < len(want) and r.get("gap") else None
        alt = r.get("alt") or []
        kgap = gap_after(eng, r["ids"] + got[:pre]) if pre < len(want) else None
        if pre == len(want):
            state = "PASS"
        elif near_tie(gap, kgap, TIE_GAP) or (pre < len(alt) and alt[:pre + 1] == got[:pre + 1]):
            state = "TIE"                              # a dead heat, or the token llama.cpp itself gives with -ub 1
            ties += 1
        else:
            state = "FAIL"
            fails += 1
        log("%-4s %-44s %2d of %2d tokens agree%s" % (state, repr(r["prompt"])[:44], pre, len(want),
            "" if state == "PASS" else " (%s)" % gaps_text(gap, kgap)))
    n = len(ref["prompts"])
    drift = ref.get("f16_drift")
    if eng.kv != "f16" and drift:
        # a lossy K/V cache: two q8_0 implementations round differently, and llama.cpp's own q8_0 run differs from its
        # -ub 1 run at many points, so token-exact agreement with it is reported but is not the test. The test: the
        # tokens that agree with the f16 reference before the first difference, summed over the prompts, are at least
        # as many as llama.cpp's own q8_0 run keeps (the cache drifts from f16 no more than llama.cpp's q8_0 does)
        log("against llama.cpp q8_0: %d of %d prompts token-exact, %d at a tie, %d differ (information only)"
            % (n - ties - fails, n, ties, fails))
        base = json.load(open(_reference(here, man, "f16")))
        agree = 0
        for r in base["prompts"]:
            want = r["expected"]
            got = eng.generate(r["ids"], len(want))
            agree += next((k for k in range(len(want)) if got[k] != want[k]), len(want))
        ok = agree >= drift["tokens"] and ok_tok
        log("%s: q8_0 drift from f16: Kindi keeps %d of %d tokens, llama.cpp q8_0 keeps %d (%.0f s)" % (
            "PASS" if ok else "FAIL", agree, drift["of"], drift["tokens"], time.time() - t0))
        return 0 if ok else 1
    log("%s: %d of %d prompts token-exact, %d end at a llama.cpp tie, %d fail (%.0f s)" % (
        "PASS" if not fails and ok_tok else "FAIL", n - ties - fails, n, ties, fails, time.time() - t0))
    return 0 if not fails and ok_tok else 1


# nats: a miss where llama.cpp's own top two are closer than this is a near tie. llama.cpp disagrees with itself at
# gaps up to 0.145 on these files: its -ub 1 run leaves its default run at gaps 0.003-0.145 (MiniCPM5, 6 prompts) and
# 0.029-0.107 (LFM3, 5 prompts) of the references
FORCED_GAP = 0.15
FORCED_MISS = 0.02        # at most this share of the tokens may be such misses


def _verify_forced(eng, ref, ok_tok, log):
    """the token gate of the BPE models (kindi_kq: MiniCPM5, LFM3), teacher-forced: each prompt, then llama.cpp's
    own greedy tokens one at a time; at every step Kindi's greedy token must be llama.cpp's, except at a near tie
    (llama.cpp's top-2 gap or Kindi's own top-2 gap at that step under FORCED_GAP), and such misses may be at most FORCED_MISS of the tokens. A free-running
    comparison ends at the first near tie: these small models have many (llama.cpp's own one-token-per-batch run
    leaves its batched run within the first 20 tokens on 4 of 11 prompts for MiniCPM5), so every later token would
    go unchecked."""
    from .verify import near_tie, top2_gap
    t0 = time.time()
    tot = near = far = 0
    for r in ref["prompts"]:
        if hasattr(eng, "reset"):
            eng.reset()
        want, gaps = r["expected"], r.get("gap") or []
        t = eng.prefill_batch(r["ids"])
        pos = len(r["ids"])
        miss = []
        for k in range(len(want)):
            if t != want[k]:
                g = gaps[k] if k < len(gaps) and gaps[k] is not None else 0.0
                kg = top2_gap(eng.logits()) if callable(getattr(eng, "logits", None)) else None
                miss.append((k, g, kg))
            if k + 1 < len(want):
                t = eng.step(want[k], pos)
                pos += 1
        bad = [m for m in miss if not near_tie(m[1], m[2], FORCED_GAP)]
        tot += len(want)
        near += len(miss) - len(bad)
        far += len(bad)
        log("%-4s %-44s %2d of %2d tokens agree%s" % ("FAIL" if bad else "PASS", repr(r["prompt"])[:44],
            len(want) - len(miss), len(want), "" if not miss else " (misses at llama.cpp / Kindi top-2 gaps %s)"
            % ", ".join("%.3f/%s" % (g, "%.3f" % kg if kg is not None else "?") for _, g, kg in miss)))
    ok = not far and near <= FORCED_MISS * tot and ok_tok
    log("%s: teacher-forced %d of %d tokens agree; %d near-tie misses (llama.cpp or Kindi top-2 gap < %.2f), %d other (%.0f s)" % (
        "PASS" if ok else "FAIL", tot - near - far, tot, near, FORCED_GAP, far, time.time() - t0))
    return 0 if ok else 1


def bench(cfg, man, log=print):
    import random
    ctx = int(cfg.get("ctx") or 16640)
    eng = _engine(cfg, man, ctx, log)
    for d in [x for x in (0, 2048, 8192, 16384) if x + 140 < eng.ctx]:
        t = eng.step(1000, d)
        for i in range(4):
            t = eng.step(t, d + 1 + i)
        t0 = time.time()
        for i in range(128):
            t = eng.step(t, d + 5 + i)
        log("writing at position %5d: %6.2f tokens/s" % (d, 128 / (time.time() - t0)))
    for n in [x for x in (512, 2048, 8192, 16384) if x + 8 < eng.ctx]:
        ids = [random.randrange(1000, 100000) for _ in range(n)]
        eng.prefill_batch(ids[:64])
        t0 = time.time()
        eng.prefill_batch(ids)
        log("reading a %5d-token prompt: %7.1f tokens/s" % (n, n / (time.time() - t0)))
    return 0
