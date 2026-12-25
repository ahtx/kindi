"""kindi inkling2p convert/recognize: Inkling-2-Mini (unsloth looped-layout GGUF).

The pack is thin (nanbeige_cli/lightning_cli pattern): the engine mmaps the GGUF
itself; the pack carries only kindi_pack.json plus the tokenizer pieces (vocab +
merges extracted from the GGUF metadata). No weight bytes are copied.

The manifest names backend kindi_inkling2p and carries what config.py/verify.py read (model_id, source_sha256, files).
"""
import json
import os


def is_inkling2(g):
    return g.kv.get("general.architecture") in ("inkling2", "inkling2_loop")


def convert(g, gguf_path, out_dir, version, pack_format, sha256, log=print):
    from collections import Counter
    os.makedirs(out_dir, exist_ok=True)
    kv = g.kv
    vocab = kv.get("tokenizer.ggml.tokens") or []
    merges = kv.get("tokenizer.ggml.merges") or []
    with open(os.path.join(out_dir, "merges.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(merges))
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    man = {
        "kindi_version": version, "pack_format": pack_format, "backend": "kindi_inkling2p",
        "model": kv.get("general.name"), "model_id": "inkling-2-mini",
        "source_file": os.path.basename(gguf_path), "model_path": os.path.abspath(gguf_path),
        "source_sha256": sha256(gguf_path), "context_length": kv.get("inkling2.context_length"),
        "tensor_types": dict(Counter(str(t) for _, _, t, _ in g.tensors)),
        "eos_token_id": int(kv.get("tokenizer.ggml.eos_token_id", 200006)),
        "vocab_size": len(vocab),
    }
    # B16: size/fast-hash/sha256 of every file in the pack (here: vocab.json, merges.txt)
    from ..packcheck import record
    man["files"] = record(out_dir, log=log)
    with open(os.path.join(out_dir, "kindi_pack.json"), "w") as f:
        json.dump(man, f, indent=2)
    log("inkling2 pack at %s (model read in place: %s)" % (out_dir, os.path.abspath(gguf_path)))
    return man
