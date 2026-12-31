"""Generate a kindi verify reference for an OLMo 3 / OLMo 3.1 GGUF from a running llama-server.

    python3 tools/olmo3_reference.py --gguf Olmo-3-7B-Instruct-Q4_K_M.gguf --out kindi/reference-olmo3-7b-instruct.json

The server must run on the same GGUF with the GPU offload and `--no-jinja` (the chat template embedded in the Unsloth
build fails llama.cpp's parser generation: `tools | tojson` with tools Undefined) or with a template that parses:

    llama-server -m FILE.gguf -ngl 99 --port 8099 --no-jinja

For each prompt: /tokenize {content} -> the token ids; /completion {prompt: ids, temperature 0, top_k 1, n_probs 2}
-> the greedy tokens and their top-2 log-probabilities. The reference follows kindi/reference-4b.json:
{"source", "source_sha256", "gap_source", "prompts": [{"prompt", "ids", "expected", "gap"}]}, and is found by
kindi verify through the file's sha256 in kindi/families.json.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request

PROMPTS = [
    "The sky is blue because",
    "The capital of France is",
    "Water boils at a lower temperature on mountains because",
    "def add_two_numbers(",
]


def _post(url, body, timeout=600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="olmo3_reference.py")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--prompts", nargs="*", default=PROMPTS)
    a = ap.parse_args(argv)
    url = a.url.rstrip("/")
    out_prompts = []
    for text in a.prompts:
        ids = _post(url + "/tokenize", {"content": text})["tokens"]
        r = _post(url + "/completion", {"prompt": ids, "n_predict": a.n, "temperature": 0, "top_k": 1, "n_probs": 2,
                                        "cache_prompt": False, "post_sampling_probs": False, "return_tokens": True})
        cps = r.get("completion_probabilities") or []
        toks = [int(p["id"]) for p in cps]
        if not toks:
            toks = [int(t) for t in (r.get("tokens") or [])]
        gaps = []
        for p in cps:
            tops = p.get("top_logprobs") or []
            gaps.append(round(tops[0]["logprob"] - tops[1]["logprob"], 6) if len(tops) >= 2 else None)
        out_prompts.append({"prompt": text, "ids": ids, "expected": toks, "gap": gaps})
        print("%-56s %d ids, %d tokens, %d gaps" % (repr(text)[:56], len(ids), len(toks), len(gaps)))
    ref = {
        "source": "llama.cpp b13735 (CUDA, --no-jinja), temperature 0, top_k 1, n_probs 2 (same GGUF, greedy)",
        "source_sha256": _sha256(a.gguf),
        "gap_source": "llama-server top-2 log-probability gap at each expected token (tools/olmo3_reference.py)",
        "prompts": out_prompts,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(ref, f, indent=1)
    print("written", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
