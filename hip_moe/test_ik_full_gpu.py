"""Full-GPU Inkling-2-Mini on the RX 6700 XT: HIP host + native HSACO, token chain and timings.

Run: python hip_moe/test_ik_full_gpu.py [model.gguf]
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
REF = [200001, 200008, 371, 150409, 171960, 149878, 150744, 151231]


def main():
    ctx = int(os.environ.get("KINDI_CTX", "2048"))
    eng = Engine(P, ctx=ctx, log=print)
    print("mode:", eng.mode, "gpu_ctx:", eng.gpu_ctx is not None)
    tok = Inkling2Tokenizer(eng.gguf.kv)
    ids = tok.encode(render(P, [{"role": "user", "content": "What is the capital of France?"}],
                            enable_thinking=False), special=True)

    # warm-up: one short run so the module/weights are resident
    eng.generate(ids, 4)

    eng.reset()
    t0 = time.time()
    nxt = eng.prefill(ids)
    t1 = time.time()
    out = [nxt]
    for _ in range(23):
        nxt = eng.step(nxt)
        out.append(nxt)
    t2 = time.time()
    print("prefill %d tok %.2fs %.1f tok/s" % (len(ids), t1 - t0, len(ids) / (t1 - t0)))
    print("decode 23 steps %.2fs %.2f tok/s" % (t2 - t1, 23 / (t2 - t1)))
    print("tokens:", out)
    print("reference chain match:", out[:len(REF)] == REF)
    eng.close()
    return 0 if out[:len(REF)] == REF else 1


if __name__ == "__main__":
    sys.exit(main())
