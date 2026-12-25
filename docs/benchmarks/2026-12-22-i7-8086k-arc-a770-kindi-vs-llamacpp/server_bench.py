#!/usr/bin/env python3
"""Measure a running Kindi server on a fixed greedy chat prompt.

The script talks to an already-running `kindi serve` through loopback HTTP,
records each response's usage/timing/content, and writes a JSON summary with
no pack or state paths.  Used by the 2026-12-22 Arc A770 comparison page.
"""
import argparse
import hashlib
import json
import statistics
import time
import urllib.request


def _post(port, path, body, timeout=1800):
    req = urllib.request.Request(
        "http://127.0.0.1:%d%s" % (port, path),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def _get(port, path):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def _fit_prompt(port, body, target):
    """Trim the prompt text until its dry-run prompt_tokens is at most target."""
    lo, hi = 1, len(body["messages"][0]["content"])
    best = None
    base = body["messages"][0]["content"]
    while lo <= hi:
        mid = (lo + hi) // 2
        trial = dict(body, messages=[{"role": "user", "content": base[:mid]}], dry_run=True, max_tokens=1)
        _status, data = _post(port, "/v1/chat/completions", trial)
        n = data["usage"]["prompt_tokens"]
        if n <= target:
            best = (mid, n)
            lo = mid + 1
        else:
            hi = mid - 1
    return base[:best[0]], best[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8118)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target-tokens", type=int, required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=1800)
    a = ap.parse_args(argv)
    models = _get(a.port, "/v1/models")
    model = models["data"][0]["id"]
    text = open(a.prompt_file, encoding="utf-8").read()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "max_tokens": a.max_tokens,
    }
    text, prompt_tokens = _fit_prompt(a.port, body, a.target_tokens)
    body["messages"][0]["content"] = text
    rows = []
    for i in range(a.runs):
        t0 = time.perf_counter()
        status, data = _post(a.port, "/v1/chat/completions", body, timeout=a.timeout)
        wall = time.perf_counter() - t0
        content = data["choices"][0]["message"]["content"]
        rows.append({
            "run": i,
            "status": status,
            "wall_s": round(wall, 3),
            "usage": data.get("usage"),
            "timing": data.get("timing"),
            "content": content,
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        })
    timings = [r["timing"] for r in rows if r.get("timing")]
    vals = [t["gen_tok_s"] for t in timings if t.get("gen_tok_s") is not None]
    warm = [t["prompt_s"] for t in timings[1:]]
    summary = {
        "model": model,
        "target_prompt_tokens": a.target_tokens,
        "prompt_tokens": prompt_tokens,
        "max_tokens": a.max_tokens,
        "runs_requested": a.runs,
        "completion_tokens": [r["usage"]["completion_tokens"] for r in rows],
        "cold_ttft_s": timings[0]["prompt_s"] if timings else None,
        "warm_ttft_s": warm,
        "median_warm_ttft_s": round(statistics.median(warm), 4) if warm else None,
        "decode_tok_s_values": vals,
        "median_decode_tok_s": round(statistics.median(vals), 2) if vals else None,
        "content_sha256": sorted({r["content_sha256"] for r in rows}),
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "runs": rows}, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0 if all(r["status"] == 200 for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
