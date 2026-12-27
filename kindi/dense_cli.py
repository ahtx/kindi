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
