"""Prompt-cache hit-rate counters for /health (1.0 item R1).

Every engine's "done" usage already reports prompt_tokens and prompt_tokens_details.cached_tokens. This module adds
them up per engine (the server's variant: qwen35, bonsai27, gemma4, nanbeige, kq, lightning, flashnext, ...), so an
operator can see how often the cache is used and how many prompt tokens it saves:

  requests          requests answered
  hits / misses     requests that reused at least one cached token / none
  hit_rate          hits / requests
  prompt_tokens     prompt tokens of those requests
  tokens_reused     prompt tokens taken from the cache (not read again)
  tokens_read       prompt tokens read
  reuse_rate        tokens_reused / prompt_tokens
  text_matched      requests whose cached prefix was found by its text (textmatch.py: the client re-tokenised a
                    reply differently); text_matched_tokens: the cached tokens those requests reused beyond the
                    token-id match
  last              the last request: prompt, reused, text-matched tokens

The counters are process-wide and reset when the server starts. Telemetry only: nothing here changes a reply."""
import threading

_LOCK = threading.Lock()
_BY = {}


def _blank():
    return {"requests": 0, "hits": 0, "misses": 0, "prompt_tokens": 0, "tokens_reused": 0, "text_matched": 0,
            "text_matched_tokens": 0}


def record(engine, prompt_tokens, cached_tokens, text_matched_tokens=0):
    """one finished request"""
    p, c, tm = max(0, int(prompt_tokens or 0)), max(0, int(cached_tokens or 0)), max(0, int(text_matched_tokens or 0))
    with _LOCK:
        e = _BY.setdefault(str(engine or "engine"), _blank())
        e["requests"] += 1
        e["hits" if c > 0 else "misses"] += 1
        e["prompt_tokens"] += p
        e["tokens_reused"] += min(c, p)
        if tm:
            e["text_matched"] += 1
            e["text_matched_tokens"] += tm
        e["last"] = {"prompt_tokens": p, "reused": min(c, p), "text_matched": tm}


def note(K, info):
    """from the server's "done" info of a request (K: the Kindi server object)"""
    u = (info or {}).get("usage") or {}
    cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    src = getattr(K, "nanbeige", None) or K
    tm = int(getattr(src, "text_matched_last", 0) or getattr(K, "text_matched_last", 0) or 0)
    for o in (src, K):
        if hasattr(o, "text_matched_last"):
            o.text_matched_last = 0
    record(getattr(K, "variant", None), u.get("prompt_tokens"), cached, tm)


def snapshot():
    """{engine: counters with the rates} (a copy)"""
    out = {}
    with _LOCK:
        for k, e in _BY.items():
            d = dict(e)
            n, p = d["requests"], d["prompt_tokens"]
            d["tokens_read"] = p - d["tokens_reused"]
            d["hit_rate"] = round(d["hits"] / float(n), 4) if n else 0.0
            d["reuse_rate"] = round(d["tokens_reused"] / float(p), 4) if p else 0.0
            if "last" in d:
                d["last"] = dict(d["last"])
            out[k] = d
    return out


def health():
    """the /health field: the totals over every engine, and each engine's own counters"""
    each = snapshot()
    tot = _blank()
    for e in each.values():
        for k in tot:
            tot[k] += e[k]
    n, p = tot["requests"], tot["prompt_tokens"]
    tot["tokens_read"] = p - tot["tokens_reused"]
    tot["hit_rate"] = round(tot["hits"] / float(n), 4) if n else 0.0
    tot["reuse_rate"] = round(tot["tokens_reused"] / float(p), 4) if p else 0.0
    tot["engines"] = each
    return tot


def reset():
    with _LOCK:
        _BY.clear()
