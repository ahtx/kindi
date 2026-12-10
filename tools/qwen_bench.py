"""Prefill and decode of one GGUF through the card engine, at a chosen context depth.

This is the harness for engine-to-engine comparisons: it fixes the prompt
length in TOKENS (not characters), sets the context, and reports the two
numbers that are directly comparable with another engine on the same file:

    prefill  tokens / (the logits() call that reads the prompt)
    decode   the per-token steps after it

Usage:
    python tools/qwen_bench.py MODEL.gguf --tokens 16384 --gen 16 --ctx 32768

The prompt is a repeated pangram, the same text Kraken's runs used, so both
engines read the same token stream up to tokenizer differences.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, default=8192, help="prompt length in tokens")
    ap.add_argument("--gen", type=int, default=16, help="decode tokens")
    ap.add_argument("--ctx", type=int, default=32768, help="context capacity")
    ap.add_argument("--reserve", type=float, default=2.5,
                    help="GiB of the card kept free for workspaces/KV")
    a = ap.parse_args()

    os.environ["KINDI_QXG_LMAX"] = str(a.ctx)

    # the engine reaches the card through the CUDA driver API, which the shim
    # redirects onto HIP; it has to be installed before the engine is imported.
    from kindi_hip import install
    install()

    from kindi.gguf import GGUF
    from kindi.tokenizer import Tok
    from kindi.qwen35moe_gpu import open_gpu

    t0 = time.time()
    g = GGUF(a.model)
    # kindi.tokenizer.Tok reads its merges from a file, the engine's own format;
    # the GGUF carries them inline, so write them out once.
    merges = os.path.join(ROOT, "tools", "_qwen_bench_merges.txt")
    with open(merges, "w", encoding="utf-8") as f:
        f.write("\n".join(str(m) for m in g.kv["tokenizer.ggml.merges"]))
    tok = Tok(g.kv["tokenizer.ggml.tokens"], merges)
    seed = "The quick brown fox jumps over the lazy dog. "
    text = seed
    n = 0
    while n < a.tokens:
        text += seed
        n = len(tok.encode(text))
    ids = tok.encode(text)[: a.tokens]
    print("prompt %d tokens (built in %.1f s)" % (len(ids), time.time() - t0), flush=True)

    t0 = time.time()
    m = open_gpu(a.model, reserve_gb=a.reserve)
    print("load %.1f s" % (time.time() - t0), flush=True)

    out, t_pre, times = m.generate(ids, a.gen)
    print("prefill %d tok in %.2f s = %.1f tok/s"
          % (len(ids), t_pre, len(ids) / max(t_pre, 1e-9)), flush=True)
    if times:
        print("decode  %d tok in %.2f s = %.1f tok/s (%.1f ms/token)"
              % (len(times), sum(times), len(times) / max(sum(times), 1e-9),
                 1e3 * sum(times) / len(times)), flush=True)
    print("tokens %s" % (out[:8],), flush=True)
    try:
        print("stats %s" % (m.stats(),), flush=True)
    except Exception as e:
        print("stats unavailable: %s" % e, flush=True)
    try:
        t = getattr(m, "times", None)
        if t:
            print("times %s" % ({k: round(float(v), 3) for k, v in t.items()},), flush=True)
    except Exception as e:
        print("times unavailable: %s" % e, flush=True)

    # The engine's shared libraries are torn down by the interpreter's exit
    # path, and on this port that path can fault after the measurement is
    # already on stdout (0xC0000005 in _PyModule_ClearDict). Exit while every
    # page is still mapped: the numbers above are the result.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
