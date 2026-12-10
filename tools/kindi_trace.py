"""Sherlock trace of the card engine's decode: where the 70-80 ms a token goes.

Loads the model exactly as tools/qwen_bench.py does, warms the graphs, then
profiles N decode steps with the PyTorch profiler on both the HIP and the CPU
activity, and prints the two tables that answer the question:

  * kernels by device time      - what the card is actually doing
  * host ops by CPU time        - what Python/launch overhead costs

Usage:
  python tools/kindi_trace.py MODEL.gguf --tokens 256 --gen 8 --ctx 2048 --reserve 2.5
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--gen", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--reserve", type=float, default=2.5)
    a = ap.parse_args()
    os.environ["KINDI_QXG_LMAX"] = str(a.ctx)

    from kindi_hip import install
    install()

    import torch
    from kindi.gguf import GGUF
    from kindi.tokenizer import Tok
    from kindi.qwen35moe_gpu import open_gpu

    g = GGUF(a.model)
    merges = os.path.join(ROOT, "tools", "_qwen_bench_merges.txt")
    with open(merges, "w", encoding="utf-8") as f:
        f.write("\n".join(str(m) for m in g.kv["tokenizer.ggml.merges"]))
    tok = Tok(g.kv["tokenizer.ggml.tokens"], merges)
    seed = "The quick brown fox jumps over the lazy dog. "
    text = seed
    while len(tok.encode(text)) < a.tokens:
        text += seed
    ids = tok.encode(text)[: a.tokens]
    print("prompt %d tokens" % len(ids), flush=True)

    m = open_gpu(a.model, reserve_gb=a.reserve)
    print("loaded", flush=True)

    st = m.new_state()
    from torch.profiler import profile, ProfilerActivity
    act = [ProfilerActivity.CPU]
    try:
        act.append(ProfilerActivity.CUDA)
    except Exception:
        pass

    t0 = __import__("time").perf_counter()
    if os.environ.get("KINDI_TRACE_PREFILL"):
        with profile(activities=act, record_shapes=False) as prof:
            nxt = int(m.logits(ids, last_n=1, state=st)[-1].argmax())
            torch.cuda.synchronize()
    else:
        nxt = int(m.logits(ids, last_n=1, state=st)[-1].argmax())
        torch.cuda.synchronize()
    t_pre = __import__("time").perf_counter() - t0
    print("prefill %d tok in %.2f s = %.1f tok/s" % (len(ids), t_pre, len(ids) / t_pre), flush=True)

    if os.environ.get("KINDI_TRACE_PREFILL"):
        ka = prof.key_averages()
        try:
            print("\n== PREFILL kernels by device time ==", flush=True)
            print(ka.table(sort_by="self_cuda_time_total", row_limit=16), flush=True)
        except Exception as e:
            print("no device table: %s" % e, flush=True)
        print("\n== PREFILL host ops by CPU time ==", flush=True)
        print(ka.table(sort_by="self_cpu_time_total", row_limit=16), flush=True)

    dec = m.decoder()
    dec.load(st)
    for _ in range(3):                      # warm the replay path
        nxt = int(dec.step(nxt).argmax())
    torch.cuda.synchronize()

    steps = a.gen
    from torch.profiler import profile, ProfilerActivity
    act = [ProfilerActivity.CPU]
    try:
        act.append(ProfilerActivity.CUDA)
    except Exception:
        pass
    with profile(activities=act, record_shapes=False) as prof:
        for _ in range(steps):
            nxt = int(dec.step(nxt).argmax())
        torch.cuda.synchronize()

    ka = prof.key_averages()
    try:
        print("\n== kernels by device time ==", flush=True)
        print(ka.table(sort_by="self_cuda_time_total", row_limit=18), flush=True)
    except Exception as e:
        print("no device table: %s" % e, flush=True)
    print("\n== host ops by CPU time ==", flush=True)
    print(ka.table(sort_by="self_cpu_time_total", row_limit=18), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
