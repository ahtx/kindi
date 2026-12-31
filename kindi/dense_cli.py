"""kindi convert for the common dense families (backend "kindi_dense"): Llama 3.x, Qwen2, Qwen3, Gemma 2, Gemma 3, Phi-3 and Mistral (llama architecture, SentencePiece) GGUF files with
Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16 or F32 tensors. The pack holds only kindi_pack.json; the engine (kindi/dense_gen.py)
reads the weights from the GGUF file."""
import json
import os
from collections import Counter

TYPES = {0, 1, 8, 12, 13, 14, 30}               # F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, BF16
ARCHS = ("llama", "qwen2", "qwen3", "gemma2", "gemma3", "phi3", "olmo2")
# olmo2: OLMo 3 / OLMo 3.1 (llama.cpp maps them to arch olmo2); dbrx: its pre-tokenizer (the llama-3/cl100k split)
BPE_PRE = ("llama-bpe", "qwen2", "deepseek-r1-qwen", "dbrx")     # deepseek-r1-qwen: R1-Distill-Qwen (Qwen2.5's split pattern)


TURN_ENDS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<|eom_id|>", "</s>", "<end_of_turn>", "<|end|>")
TURN_STARTS = ("<|im_start|>", "<|start_header_id|>", "<start_of_turn>", "<|assistant|>", "[INST]")


def train_ctx(ctx, ctx_train, log=print):
    """the context a request may use: ctx, capped at the model's training context (as llama.cpp caps a slot) unless
    KINDI_ALLOW_OVER_TRAIN_CTX=1; a cap is logged"""
    ctx = int(ctx)
    if ctx_train and ctx > ctx_train:
        if os.environ.get("KINDI_ALLOW_OVER_TRAIN_CTX") == "1":
            log("dense: context %d is past the model's training context %d (KINDI_ALLOW_OVER_TRAIN_CTX=1: kept)" % (ctx, ctx_train))
        else:
            log("dense: context %d capped at the model's training context %d (KINDI_ALLOW_OVER_TRAIN_CTX=1 keeps %d)"
                % (ctx, ctx_train, ctx))
            return int(ctx_train)
    return ctx


def is_dense(g):
    """a file of a dense family this backend runs (convert.choose_backend asks after every specialized engine has declined
    the file; a catalog model never gets here, it is routed by its sha256)"""
    a = g.kv.get("general.architecture")
    if a not in ARCHS or {t for _, _, t, _ in g.tensors} - TYPES:
        return False
    if a.startswith("gemma") or a == "phi3":                       # SentencePiece vocabulary
        return g.kv.get("tokenizer.ggml.model") == "llama"
    if a == "llama" and g.kv.get("tokenizer.ggml.model") == "llama":     # Mistral
        return True
    return g.kv.get("tokenizer.ggml.model") == "gpt2" and g.kv.get("tokenizer.ggml.pre") in BPE_PRE


def model_id(g):
    name = (g.kv.get("general.basename") or g.kv.get("general.name") or g.kv["general.architecture"]).lower().replace(" ", "-")
    size = (g.kv.get("general.size_label") or "").lower()
    return "%s-%s" % (name, size) if size and size not in name else name


def convert(g, gguf_path, out_dir, version, pack_format, sha256, log=print):
    os.makedirs(out_dir, exist_ok=True)
    kv = g.kv
    a = kv["general.architecture"]
    man = {
        "kindi_version": version, "pack_format": pack_format, "backend": "kindi_dense", "arch": a,
        "model": kv.get("general.name"), "model_id": model_id(g),
        "source_file": os.path.basename(gguf_path), "model_path": os.path.abspath(gguf_path),
        "source_sha256": sha256(gguf_path), "context_length": kv.get("%s.context_length" % a),
        "tensor_types": dict(Counter(str(t) for _, _, t, _ in g.tensors)),
        "chat_template": kv.get("tokenizer.chat_template", ""),
    }
    with open(os.path.join(out_dir, "kindi_pack.json"), "w") as f:
        json.dump(man, f, indent=2)
    log("recognized %s (%s architecture, %d tensors): Kindi dense-family engine; the weights stay in the GGUF file"
        % (man["model"], a, len(g.tensors)))
    return man


NEAR_TIE = 0.35         # Kindi's rule (docs/A3B.md): a token that is not the reference's top token passes when the reference's
                        # top two logits are within 0.35 nats


def classify_divergences(chosen, plain, gaps, tol=NEAR_TIE):
    """chosen[i]: the token a speculative run emitted at position i; plain[i]: the plain decoder's greedy token there (teacher-forced
    on the same prefix); gaps[i]: the plain decoder's top-1 minus top-2 logit. Returns (near_ties, hard_misses): the positions
    where the two differ, split by gap <= tol."""
    near, hard = [], []
    for i, (c, p, g) in enumerate(zip(chosen, plain, gaps)):
        if c != p:
            (near if g <= tol else hard).append((i, c, p, g))
    return near, hard


def _dense_gap_after(eng, ids, got, pre):
    """Kindi's own top-2 gap at the token after the prompt ids plus got[:pre], measured in the same path the greedy
    run took (the dense card engine's prefill + step of its decode graph). A chunked re-prefill (verify.gap_after) can
    differ in the last bits from the decode graph, which matters only where the top two logits are a near tie."""
    from .verify import gap_after, top2_gap
    if hasattr(eng, "prefill") and hasattr(eng, "step") and hasattr(eng, "z"):
        try:
            eng.prefill(list(ids), 0)
            for _ in range(pre):
                eng.step()
            return top2_gap(eng.logits)
        except Exception:                               # noqa: BLE001
            pass
    return gap_after(eng, list(ids) + got[:pre])


def verify(cfg, man, log=print):
    """kindi verify for a kindi_dense pack: greedy output against the llama.cpp reference for the same file (4 prompts,
    the first 40 tokens; kindi/families.json by the source sha256). A first difference where llama.cpp's or Kindi's own
    top-2 gap is within NEAR_TIE nats (0.35, Kindi's near-tie rule from docs/A3B.md: the dense engine runs on the int8
    fast path, whose logits vary by about 0.2-0.3 between its kernels, e.g. OLMo 3 7B prompt 3 diverges at a 0.076-nat
    llama.cpp margin while Kindi's own paths prefer either token), or where Kindi gives the token of another llama.cpp
    run ("alt"), is a tie. The dense card engine (PyTorch on the GPU) runs when one is visible; else the CPU
    reference (DenseRef, fp32)."""
    import time

    from .verify import find_reference, gap_after, gaps_text, near_tie
    rp, why = find_reference(cfg["pack"])
    if rp is None:
        log(why)
        return 2
    ref = json.load(open(rp, encoding="utf-8"))
    if ref.get("source_sha256") and ref["source_sha256"] != man.get("source_sha256"):
        log("no llama.cpp reference for this source checkpoint")
        return 2
    path = man.get("model_path") or ""
    if not path or not os.path.isfile(path):
        path = os.path.join(cfg["pack"], man.get("source_file", ""))
    try:
        import torch
        dev = os.environ.get("KINDI_DENSE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    except ImportError:
        dev = "cpu"
    if dev.startswith("cuda"):
        from .dense_gen import DenseEngine
        need = max(len(r["ids"]) + len(r["expected"]) for r in ref["prompts"])
        eng = DenseEngine(path, max(1024, need + 64), log)
        what = "the dense card engine"
    else:
        from .dense_ref import DenseRef
        eng = DenseRef(path, device="cpu")
        what = "the dense CPU reference (fp32)"
    log("reference %s: %s (%s)" % (os.path.basename(rp), ref.get("source", "llama.cpp"), what))
    t0 = time.time()
    fails = ties = tok = 0
    for i, r in enumerate(ref["prompts"]):
        want = r["expected"]
        got = eng.generate(r["ids"], len(want))
        tok += len(got)
        pre = next((k for k in range(len(want)) if got[k] != want[k]), len(want))
        gap = r["gap"][pre] if pre < len(want) and r.get("gap") else None
        alt = r.get("alt") or []
        kgap = _dense_gap_after(eng, r["ids"], got, pre) if pre < len(want) else None
        if pre == len(want):
            state = "PASS"
        elif near_tie(gap, kgap, NEAR_TIE, inclusive=True) or (pre < len(alt) and alt[:pre + 1] == got[:pre + 1]):
            state = "TIE"
            ties += 1
        else:
            state = "FAIL"
            fails += 1
        log("prompt %d %-56s %s  %d/%d tokens match%s" % (
            i + 1, repr(r["prompt"])[:56], state, pre, len(want),
            "" if state == "PASS" else " (%s)" % gaps_text(gap, kgap)))
    n = len(ref["prompts"])
    dt = max(time.time() - t0, 1e-9)
    log("%s: %d of %d prompts token-exact with llama.cpp (%d ties, %d differ), %d tokens in %.1fs (%.1f tokens/s)" % (
        "ALL PASS" if fails == 0 else "FAIL", n - fails - ties, n, ties, fails, tok, dt, tok / dt))
    return 0 if fails == 0 else 1
