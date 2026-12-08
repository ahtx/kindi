"""A smoke test of a running `kindi serve` (any backend), standard library only: a greedy chat reply (twice: the same
text), a tool call, a follow-up turn (prompt reuse), and two streamed replies at the same time.
python -m kindi.arc.servesmoke http://127.0.0.1:PORT [--wait 180] [--max-tokens N] [--long MODEL.gguf PROMPTS.json NAME[,NAME]]
(--max-tokens: every reply's budget, for models that write their thinking first, e.g. Inkling 2 at reasoning effort 0)
(--long: the token-id prompts decoded to text with the GGUF's tokenizer, sent as one user message each, then a
follow-up turn on the same conversation: time to first token and prompt reuse). One JSON line per check; exit 1 on a
failure.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import json
import sys
import threading
import time
import urllib.error
import urllib.request

fails = []
MAXT = [None]                    # --max-tokens: overrides each check's own budget


def post(base, body, timeout=600):
    r = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(r, timeout=timeout) as f:
        data = f.read().decode()
    return data, time.time() - t


def report(name, ok, **kw):
    print(json.dumps(dict(check=name, ok=bool(ok), **kw)), flush=True)
    if not ok:
        fails.append(name)


def chat(base, msgs, **kw):
    body = {"messages": msgs, "temperature": 0, "max_tokens": 96, "chat_template_kwargs": {"enable_thinking": False}}
    body.update(kw)
    if MAXT[0]:
        body["max_tokens"] = MAXT[0]
    data, dt = post(base, body)
    r = json.loads(data)
    return r, dt


def long_prompts(base, gguf, prompts, names):
    from kindi.gguf import GGUF
    from kindi.lightning_tokenizer import LightningTokenizer
    tok = LightningTokenizer(GGUF(gguf).kv, user_defined=True)
    P = json.load(open(prompts))
    for n in names:
        text = tok.decode(P[n])
        for tag in ("<|im_start|>user" + chr(10), "<|im_end|>", "<|im_start|>assistant", "<think>", "</think>"):
            text = text.replace(tag, "")
        msgs = [{"role": "user", "content": text.strip()}]
        body = {"messages": msgs, "temperature": 0, "max_tokens": 64, "stream": True,
                "chat_template_kwargs": {"enable_thinking": False}}
        r = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                   {"Content-Type": "application/json"})
        t = time.time()
        first, out = None, []
        with urllib.request.urlopen(r, timeout=900) as f:
            for ln in f:
                ln = ln.decode().strip()
                if ln.startswith("data:") and '"content"' in ln:
                    if first is None:
                        first = time.time() - t
                    try:
                        d = json.loads(ln[5:])
                        out.append(d["choices"][0]["delta"].get("content") or "")
                    except (ValueError, KeyError, IndexError):
                        pass
        total = time.time() - t
        report("long_" + n, first is not None and len("".join(out)) > 0, prompt_ids=len(P[n]),
               ttft=round(first or -1, 2), s=round(total, 2), text="".join(out)[:120])
        msgs2 = msgs + [{"role": "assistant", "content": "".join(out)}, {"role": "user", "content": "Summarize that in one sentence."}]
        r2, dt2 = chat(base, msgs2, max_tokens=32)
        u = r2.get("usage", {})
        report("long_followup_" + n, bool(r2["choices"][0]["message"].get("content")), s=round(dt2, 2), usage=u)


def main(argv):
    base = argv[0].rstrip("/")
    wait = int(argv[argv.index("--wait") + 1]) if "--wait" in argv else 180
    if "--max-tokens" in argv:
        MAXT[0] = int(argv[argv.index("--max-tokens") + 1])
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(base + "/v1/models", timeout=3).read()
            break
        except (OSError, urllib.error.URLError):
            if time.time() - t0 > wait:
                report("ready", False, waited=round(time.time() - t0))
                return 1
            time.sleep(2)
    report("ready", True, waited=round(time.time() - t0))
    msgs = [{"role": "user", "content": "Write a four-line poem about a river at night."}]
    r1, dt1 = chat(base, msgs)
    c1 = r1["choices"][0]["message"].get("content") or ""
    n1 = r1["usage"]["completion_tokens"]
    report("chat", len(c1) > 20, tokens=n1, s=round(dt1, 2), tps=round(n1 / dt1, 1), text=c1[:200])
    r2, dt2 = chat(base, msgs)
    c2 = r2["choices"][0]["message"].get("content") or ""
    report("chat_repeat_same", c1 == c2, s=round(dt2, 2), cached=r2["usage"].get("prompt_tokens_details"))
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    r3, dt3 = chat(base, [{"role": "user", "content": "What is the weather in Austin right now?"}], tools=tools)
    calls = r3["choices"][0]["message"].get("tool_calls") or []
    ok = bool(calls) and calls[0]["function"]["name"] == "get_weather" and "austin" in \
        calls[0]["function"]["arguments"].lower()
    report("tool_call", ok, s=round(dt3, 2), calls=calls[:1])
    msgs2 = msgs + [{"role": "assistant", "content": c1}, {"role": "user", "content": "Now one more line."}]
    r4, dt4 = chat(base, msgs2, max_tokens=32)
    report("follow_up", bool(r4["choices"][0]["message"].get("content")), s=round(dt4, 2),
           usage=r4["usage"])
    out = {}

    def stream(k):
        body = {"messages": [{"role": "user", "content": "Explain how a refrigerator works, step %d." % k}],
                "temperature": 0, "max_tokens": MAXT[0] or 128, "stream": True,
                "chat_template_kwargs": {"enable_thinking": False}}
        data, dt = post(base, body)
        n = sum(1 for ln in data.splitlines() if ln.startswith("data:") and '"content"' in ln)
        out[k] = (n, dt)
    ths = [threading.Thread(target=stream, args=(k,)) for k in (1, 2)]
    t = time.time()
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    wall = time.time() - t
    report("two_streams", len(out) == 2 and all(n > 10 for n, _ in out.values()), wall=round(wall, 2),
           streams={k: {"chunks": n, "s": round(dt, 2)} for k, (n, dt) in out.items()},
           total_chunks_per_s=round(sum(n for n, _ in out.values()) / wall, 1))
    if "--long" in argv:
        i = argv.index("--long")
        long_prompts(base, argv[i + 1], argv[i + 2], argv[i + 3].split(","))
    print("SERVESMOKE %s (%s)" % ("FAIL" if fails else "PASS", ", ".join(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
