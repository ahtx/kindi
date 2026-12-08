"""Full-GPU Inkling + new-layout DSpark: 512-token prompt, 128 generated, plain vs speculative.

Run: python hip_moe/bench_ik_dspark.py [model.gguf] [draft.gguf]
Env: KINDI_CTX (2048), KINDI_DRAFT_K (3), KINDI_GEN (128), KINDI_PROMPT (512)
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("KINDI_INKLING2_MODE", "gpu_full")
os.environ.setdefault("KINDI_DEVICE", "gpu")

from kindi_hip import install
install()

from kindi.inkling2 import Engine
from kindi.inkling2_chat import render
from kindi.inkling2_tokenizer import Inkling2Tokenizer

P = (sys.argv[1] if len(sys.argv) > 1 else
     os.environ.get("KINDI_FULL_MODEL", r"E:\AH-Inkling-2-Mini-IQ2_M.gguf"))
D = (sys.argv[2] if len(sys.argv) > 2 else
     os.environ.get("KINDI_DRAFT_MODEL", r"E:\dspark-published\dspark-Inkling-2-Mini-Q8_0.gguf"))
REF = [200001, 200008, 371, 150409, 171960, 149878, 150744, 151231]


def long_prompt(tok, n):
    para = ("The capital of France is Paris. The river Seine runs through the city, past the Louvre and "
            "Notre-Dame, and the Eiffel Tower stands on the left bank. ")
    ids = []
    while len(ids) < n:
        ids.extend(tok.encode(para, special=False))
    return ids[:n]


def main():
    ctx = int(os.environ.get("KINDI_CTX", "2048"))
    k = int(os.environ.get("KINDI_DRAFT_K", "3"))
    gen = int(os.environ.get("KINDI_GEN", "128"))
    nprompt = int(os.environ.get("KINDI_PROMPT", "512"))
    eng = Engine(P, ctx=ctx, log=print)
    tok = Inkling2Tokenizer(eng.gguf.kv)
    ids = long_prompt(tok, nprompt)
    print("prompt ids:", len(ids), ids[:8], "...")

    eng.reset()
    t0 = time.time()
    first = eng.prefill(ids)
    t1 = time.time()
    plain = [first]
    for _ in range(gen - 1):
        plain.append(eng.step(plain[-1]))
    t2 = time.time()
    print("plain: prefill %.2fs %.1f tok/s | decode %.2fs %.2f tok/s" % (
        t1 - t0, len(ids) / (t1 - t0), t2 - t1, (len(plain) - 1) / (t2 - t1)))
    print("plain head:", plain[:12])

    eng.reset()
    eng.attach_dspark_gpu(D)
    t0 = time.time()
    first = eng.ds_prefill(ids, 0)
    t1 = time.time()
    st = {}
    out = eng.ds_decode(first, gen, k=k, stats=st)
    t2 = time.time()
    print("spec k=%d: prefill %.2fs %.1f tok/s | decode %.2fs %.2f tok/s | accept %d/%d = %.1f%%" % (
        k, t1 - t0, len(ids) / (t1 - t0), t2 - t1, (len(out) - 1) / (t2 - t1),
        st["accepted"], st["drafted"], 100.0 * st["accepted"] / max(1, st["drafted"])))
    print("spec pos_rate:", ["%.2f" % (a / d if d else 0) for a, d in zip(st["pos_a"], st["pos_d"])])
    print("exact chain match:", out == plain)
    print("reference chain match:", out[:len(REF)] == REF)
    eng.close()
    return 0 if out == plain else 1


if __name__ == "__main__":
    sys.exit(main())
