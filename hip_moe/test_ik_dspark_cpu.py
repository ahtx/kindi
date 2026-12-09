"""Reference CPU dflash drafter on the AH model: per-position acceptance on the same prompt.

Run: python hip_moe/test_ik_dspark_cpu.py [model.gguf] [draft.gguf]
Env: KINDI_CTX (2048), KINDI_DRAFT_K (3), KINDI_GEN (24)
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["KINDI_DEVICE"] = "cpu"
os.environ["KINDI_INKLING2_MODE"] = "cpu"

from kindi.inkling2 import Engine
from kindi.inkling2_chat import render
from kindi.inkling2_tokenizer import Inkling2Tokenizer

P = (sys.argv[1] if len(sys.argv) > 1 else
     os.environ.get("KINDI_FULL_MODEL", r"E:\AH-Inkling-2-Mini-IQ2_M.gguf"))
D = (sys.argv[2] if len(sys.argv) > 2 else
     os.environ.get("KINDI_DRAFT_MODEL", r"E:\dspark-published\dspark-Inkling-2-Mini-Q8_0.gguf"))
REF = [200001, 200008, 371, 150409, 171960, 149878, 150744, 151231]


def main():
    ctx = int(os.environ.get("KINDI_CTX", "2048"))
    k = int(os.environ.get("KINDI_DRAFT_K", "3"))
    gen = int(os.environ.get("KINDI_GEN", "24"))
    eng = Engine(P, ctx=ctx, log=print)
    tok = Inkling2Tokenizer(eng.gguf.kv)
    ids = tok.encode(render(P, [{"role": "user", "content": "What is the capital of France?"}],
                            enable_thinking=False), special=True)
    eng.load_drafter(D)
    t0 = time.time()
    out, st = eng.generate_speculative(ids, gen, kmax=k)
    dt = time.time() - t0
    plain = [eng.step(out[-1])] if False else None
    print("spec :", out)
    print("decode %.2f tok/s" % ((len(out) - 1) / dt))
    print("stats:", st)
    print("reference chain match:", out[:len(REF)] == REF)
    eng.close()
    return 0 if out[:len(REF)] == REF else 1


if __name__ == "__main__":
    sys.exit(main())
