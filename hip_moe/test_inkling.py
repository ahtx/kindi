"""Inkling-2-Mini on the ported native engine: load, time a prefill and a few greedy steps.

The shipped IQ3_S / Q2_K_XL conversions carry their tensors in the GGUF's own formats (Q4_K, Q6_K,
IQ1_S, IQ3_S, IQ4_NL, Q2_0, ...), which kindi/inkling2_deq.h decodes; those formats run through the
generic row-dot path, so this is correctness-first and slow (the NVFP4 / repacked IQ2 files keep the
specialised kernels). KINDI_DEVICE=cpu forces the CPU path.

Run: python hip_moe/test_inkling.py [gguf]
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

P = os.environ.get("KINDI_MOE_MODEL", r"E:\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
PROMPT = os.environ.get("KINDI_IK_PROMPT", "What is the capital of France?")
NGEN = int(os.environ.get("KINDI_IK_TOKENS", "6"))


def main():
    from kindi.inkling2 import Engine
    from kindi.inkling2_tokenizer import Inkling2Tokenizer
    t0 = time.time()
    eng = Engine(P, ctx=int(os.environ.get("KINDI_IK_CTX", "1024")), log=lambda m: print(m, flush=True))
    print("loaded in %.1f s (%s, %d threads)" % (time.time() - t0, eng.mode, eng.n_threads), flush=True)
    tok = Inkling2Tokenizer(eng.gguf.kv)
    if os.environ.get("KINDI_IK_RAW"):
        ids = tok.encode(PROMPT, special=False)
    else:
        from kindi.inkling2_chat import render
        ids = tok.encode(render(eng.model_path, [{"role": "user", "content": PROMPT}],
                                enable_thinking=False), special=True)
    print("prompt %r -> %d ids %s" % (PROMPT, len(ids), ids), flush=True)
    t0 = time.time()
    nxt = eng.prefill(ids)
    dt = time.time() - t0
    print("prefill %d tokens in %.1f s (%.2f s/token), first next token %d" % (
        len(ids), dt, dt / len(ids), nxt), flush=True)
    out = [nxt]
    for i in range(NGEN):
        t0 = time.time()
        nxt = eng.step(nxt)
        out.append(nxt)
        print("  step %d: token %d (%.2f s, %.1f tok/s)" % (i, nxt, time.time() - t0,
                                                            1.0 / max(time.time() - t0, 1e-9)), flush=True)
    print("TEXT %r" % tok.decode(out), flush=True)


if __name__ == "__main__":
    main()
