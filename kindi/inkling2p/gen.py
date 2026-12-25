"""Inkling2 backend for kindi's server (backend "kindi_inkling2").

The engine internals come from kindi.inkling2p.engine (the ported prototype: NVFP4/Q8
kernels, zero-copy host arena, profiled placement). This module gives it kindi's
backend interface: the GGUF tokenizer via kindi.tokenizer.Tok, the inkling2 chat
template rendered by hand (role tokens + thinking-effort preamble), generation with
sampling, and prompt reuse at the token level (full re-read per request until the
engine grows snapshots).

Prefill is the decode loop (one token at a time, through the single-token graph): the
state a prompt leaves is the model's, token by token.
"""
import codecs
import copy
import json
import os
import re
import time
import uuid

import numpy as np

from .engine import Engine
from ..tokenizer import Tok
from .. import chat
from .. import oai

EVAL_CTL_MIN_FREE = 128 << 20      # free card memory needed before the evaluation captures its control decode graph

EFFORT_MAP = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
ROLE = {"user": "<|message_user|>", "assistant": "<|message_model|>",
        "system": "<|message_system|>", "tool": "<|message_tool|>"}


def effort_level(eff):
    """The number text of the template's ``Thinking effort level: N`` for a ``reasoning_effort``, as the
    template computes it (the model's chat_template.jinja, macro emit_thinking_effort): a name
    of its map (none 0, minimal 0.1, low 0.2, medium 0.7, high 0.9, xhigh 0.99, max 0.99; whitespace trimmed) or
    a number in [0.0, 0.99], printed as Python prints a float ("0" for 0.0). Numeric strings are accepted too
    (the template itself rejects them: kindi's extension). Anything else is a ValueError, never a substitute."""
    if isinstance(eff, bool):
        raise ValueError("reasoning_effort must be one of %s or a number in [0.0, 0.99], got %r"
                         % (", ".join(EFFORT_MAP), eff))
    if isinstance(eff, str):
        key = eff.strip()
        if key in EFFORT_MAP:
            num = EFFORT_MAP[key]
        else:
            try:
                num = float(key)
            except ValueError:
                raise ValueError("Unknown reasoning_effort: %r (use one of %s or a number in [0.0, 0.99])"
                                 % (eff, ", ".join(EFFORT_MAP))) from None
    elif isinstance(eff, (int, float)):
        num = float(eff)
    else:
        raise ValueError("reasoning_effort must be one of %s or a number in [0.0, 0.99], got %r"
                         % (", ".join(EFFORT_MAP), eff))
    if not 0.0 <= num <= 0.99:                       # also false for nan
        raise ValueError("reasoning_effort must be in [0.0, 0.99], got %r" % (eff,))
    return "0" if num == 0.0 else str(num)


def _tojson(x, **kw):
    """the template's ``tojson`` as Hugging Face's chat-template environment defines it: json.dumps, not ASCII-only"""
    return json.dumps(x, ensure_ascii=False, **kw)


# The tokenizer turns every "<|name|>" in the prompt into a control token. The template's own must be; one inside a
# message, a tool result or a tool declaration is text, or a web page could close its message and open a system one.
_CONTROL = re.compile(r"<(?=\|[A-Za-z0-9_]+\|>)")
_SPLIT = "\ue0f1\ue0f2\ue0f1"


def _as_text(s):
    """``s`` with a mark inside everything that is spelled like a control token (see ``encode_prompt``)"""
    return _CONTROL.sub("<" + _SPLIT, s)


def encode_prompt(tok, text):
    """token ids of ``render(..., quote=_as_text)``: text is cut at the marks, so no control token spans one"""
    ids = []
    for part in text.split(_SPLIT):
        ids += tok.encode(part)
    return ids


def read_stops(req):
    """the ``stop`` strings of a request, a list (empty: none)"""
    stop = req.get("stop")
    stops = [stop] if isinstance(stop, str) else [] if stop is None else stop
    if not isinstance(stops, list) or len(stops) > 16 or not all(isinstance(x, str) for x in stops):
        raise oai.RequestError("stop must be a string or a list of at most 16 strings", "stop")
    return [x for x in stops if x]


def check_fields(req):
    """-> (tools to show, stop strings). A field this engine cannot honour is an ``oai.RequestError`` (HTTP 400 naming
    it): ignored, the client would get something other than what it asked for and not know."""
    tools, _ = oai.check(req, can_force=False)
    if req.get("logprobs") or req.get("top_logprobs"):
        raise oai.RequestError("logprobs are not supported by this model's engine", "logprobs")
    if req.get("n") not in (None, 1):
        raise oai.RequestError("n must be 1: one reply per request", "n")
    for m in req.get("messages") or []:
        parts = m.get("content") if isinstance(m, dict) else None
        for part in parts if isinstance(parts, list) else ():
            if isinstance(part, dict) and part.get("type") in ("image", "input_image", "image_url"):
                raise oai.RequestError("image input is not supported yet: the model would answer without seeing it", "messages")
    return tools, read_stops(req)


def render(messages, reasoning_effort=None, tools=None, quote=str):
    """The model's chat template (``chat_template.jinja``) by hand, byte for byte, plus the generation prompt
    ``<|message_model|>`` the template leaves to the caller. Order: the ``tool_declare`` message first (when
    there are tools), then the messages, with the ``Thinking effort level: N`` system message right before the
    first non-system message (after any leading system messages), or last when every message is a system one.
    ``reasoning_effort`` ``None`` is kindi's default, the template's ``none`` (level 0, its shortest thinking:
    the model thinks at every effort), not the template's own 0.9; ``Inkling2Backend._effort`` decides what a
    request gets. An assistant message is: its reasoning section, its content section, one section per tool
    call, then ``<|content_model_end_sampling|>``. Arguments given as a JSON string (the OpenAI wire form) are
    parsed first (the template wants them parsed); the role ``developer`` is read as ``system``. What the
    template rejects is a ValueError (HTTP 400). ``quote`` is applied to every piece that comes from the request."""
    messages = [dict(m, role="system") if m.get("role") == "developer" else m for m in messages]
    level = effort_level("none" if reasoning_effort is None else reasoning_effort)
    effort = "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>" % level
    out = []
    if tools:
        specs = []
        for t in tools:
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            specs.append({"description": fn.get("description") or "", "name": fn["name"],
                          "parameters": fn.get("parameters") or {}, "type": t.get("type") or "function"})
        out.append("<|message_system|>tool_declare<|content_xml|>" + quote(_tojson(specs, sort_keys=True, separators=(",", ":")))
                   + "<|end_message|>")
    emitted = False
    for m in messages:
        r = m.get("role")
        if r not in ROLE:
            raise ValueError("Unknown message role: %s" % (r,))
        if not emitted and r != "system":
            out.append(effort)
            emitted = True
        rtok = ROLE[r]
        if r == "tool":
            if m.get("name"):
                rtok += quote(m["name"])
            elif m.get("tool_call_id"):
                for prev in messages:
                    if prev.get("role") == "assistant" and prev.get("tool_calls"):
                        for tc in prev["tool_calls"]:
                            fn = tc.get("function") or {}
                            if tc.get("id") == m["tool_call_id"] and fn.get("name") is not None:
                                rtok += quote(str(fn["name"]))
        elif r == "assistant" and m.get("name"):
            rtok += quote(m["name"])
        c, rc, calls = m.get("content"), m.get("reasoning_content"), m.get("tool_calls")
        if r == "assistant" and rc:
            out.append(rtok + "<|content_thinking|>" + quote(str(rc)) + "<|end_message|>")
        if isinstance(c, str):
            if c or not (r == "assistant" and (calls or rc)):
                out.append(rtok + "<|content_text|>" + quote(c) + "<|end_message|>")
        elif c:
            for part in c:
                if isinstance(part, str):
                    out.append(rtok + "<|content_text|>" + quote(part) + "<|end_message|>")
                    continue
                kind = part.get("type")
                if kind is None or kind in ("text", "input_text"):
                    text = part.get("text")
                    out.append(rtok + "<|content_text|>" + quote(text if isinstance(text, str) else "") + "<|end_message|>")
                elif kind in ("image", "input_image", "image_url"):
                    if r not in ("user", "tool"):
                        raise ValueError("Image content is only supported for user and tool messages")
                    out.append(rtok + "<|content_image|><|unused_200054|><|end_message|>")
                elif kind in ("audio", "input_audio", "audio_url"):
                    raise ValueError("Inkling 2 does not accept audio input")
                else:
                    raise ValueError("Unsupported content part type: %s" % (kind,))
        if r == "assistant" and calls:
            for tc in calls:
                fn = tc.get("function") or {}
                name = fn.get("name")
                if not isinstance(name, str):
                    raise ValueError("tool call function name must be a string")
                if m.get("name") and m["name"] != name:
                    raise ValueError("assistant name %s does not match its tool call %s" % (m["name"], name))
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        raise ValueError("tool call arguments of %s are not valid JSON" % name) from None
                if not isinstance(args, dict):
                    raise ValueError("tool call arguments must be an object")
                out.append("<|message_model|>" + quote(name) + "<|content_invoke_tool_json|>"
                           + quote('{"name":' + _tojson(name, sort_keys=True, separators=(",", ":")) + ',"args":{'
                           + ",".join(_tojson(k) + ":" + _tojson(args[k], separators=(",", ":")) for k in sorted(args))
                                   + "}}") + "<|end_message|>")
        if r == "assistant":
            out.append("<|content_model_end_sampling|>")
    if not emitted:
        out.append(effort)
    out.append("<|message_model|>")
    return "".join(out)


def engine_health(eng, model_path, state, now=None, min_interval=2.0):
    """Inkling engine numbers for /health (read by tools/dashboard). Cheap: the slot counters are read at most
    once per ``min_interval`` seconds (one small device->host copy per pool, never in the decode path); between
    reads the cached values are served. ``state`` is the backend's dict that keeps that cache and the recent window."""
    now = time.time() if now is None else now
    if now - state.get("t", -1e9) >= min_interval:
        pools = getattr(eng, "slot_pools", None) or {}
        stats = eng.slot_stats() if pools else {}
        look = sum(v[0] for v in stats.values())
        hits = sum(v[1] for v in stats.values())
        staged = sum(v[3] for v in stats.values())
        direct = sum(v[4] for v in stats.values())
        used = {k: int((eng.xp.asnumpy(p["owner"]) >= 0).sum()) for k, p in pools.items()}
        hist = state.setdefault("hist", [])
        hist.append((now, look, hits))
        while len(hist) > 2 and now - hist[1][0] > 30:       # a ~30 s recent window
            hist.pop(0)
        t0, l0, h0 = hist[0]
        dl, dh = look - l0, hits - h0
        if dl < 0:                                            # slot_reset zeroed the counters
            hist[:] = [(now, look, hits)]
            dl, dh = look, hits
        if dl > 0:
            state["recent"] = round(dh / dl, 4)      # held while idle: the last window that saw traffic
        state["t"] = now
        state["snap"] = {
            "slot_hit_rate": round(hits / look, 4) if look else None,
            "slot_hit_rate_recent": state.get("recent") if dl <= 0 else round(dh / dl, 4),
            "slot_lookups": look, "slot_hits": hits,
            "miss_bytes": staged + direct, "miss_bytes_staged": staged, "miss_bytes_direct": direct,
            "slots_in_use": sum(used.values()),
            "slot_pools": [{"key": k, "slots": int(p["n"]), "in_use": used[k]} for k, p in pools.items()]}
    fmt = getattr(eng, "kv_format", None)
    return dict(state.get("snap") or {}, **{
        "model_file": os.path.basename(model_path or ""),
        "card_static_experts": len(getattr(eng, "pin_off", None) or ()),
        "slots_total": sum(int(p["n"]) for p in (getattr(eng, "slot_pools", None) or {}).values()),
        "kv_format": str(fmt) if fmt is not None else os.environ.get("INK2_KV"),
        "kv_mib": round(int(getattr(eng, "kv_bytes", 0)) / 1048576.0),
        "ctx_capacity": int(eng.max_ctx), "ctx_used": int(getattr(eng, "pos", 0)),
        "native_experts": bool(getattr(eng, "nat", None)),
        "native_dense": bool(getattr(getattr(eng, "L", None), "native_dense", None))})


def _call_id():
    return "call_" + uuid.uuid4().hex[:24]


class _Turn:
    """One reply's sections as its tokens arrive, by the tokens that frame them
    (``Inkling2Backend._init_turn_tokens``): ``<|content_thinking|>`` opens the reasoning,
    ``<|content_text|>`` the content, ``<|content_invoke_tool_json|>`` a tool call, and
    ``<|end_message|>`` closes the section. The reply ends where the first content or tool-call
    section ends: the model would go on to a new message. Text before any marker is content.
    Without markers (a test double) every token is text, as before."""

    CLOSE = b"</tool_call>"

    def __init__(self, backend, xml_calls=False):
        self.tok = backend.tok
        self.xml_calls = xml_calls           # the request has tools: Qwen-style <tool_call> text may be a call
        self.tail, self.closed = b"", False  # last bytes of content; a </tool_call> was just completed
        t = backend.turn_tokens
        self.markers = (t["thinking"], t["text"], t["end"]) if t else None
        self.invoke = t["invoke"] if t else None
        self.first_special = backend.first_special if t else None
        self.stops = backend.tok.stop_ids
        self.thinking_tokens, self.content_tokens = [], []
        self.tool_tokens = []                # [tokens of one call section], one list per call
        self.headers = []                    # the callee-name word written before each call section
        self._hdr_from = 0                   # content tokens before this index belong to an earlier header
        self.section = None                  # "reasoning", "text" or "tools" between the markers
        self.cut = None                      # the content up to a stop string, once one was written

    def note(self, token):
        """One generated token into its section. True where the reply ends: the sampling end
        token, or the end of the content or tool-call section."""
        if token in self.stops:
            return True
        if self.markers is not None:
            thinking, text, end = self.markers
            if token == thinking:
                self.section = "reasoning"
                return False
            if token == text:
                self.section = "text"
                return False
            if token == end:
                ended = self.section in ("text", "tools")
                self.section = None
                return ended
            if self.invoke is not None and token == self.invoke:
                self.section = "tools"
                self.tool_tokens.append([])
                words = self._text(self.tok, self.content_tokens[self._hdr_from:]).split() if self.tok is not None else []
                self.headers.append(words[-1] if words else "")
                self._hdr_from = len(self.content_tokens)
                return False
            if token >= self.first_special and self.section != "tools":
                return False                     # another structural token: the role token between sections
        if self.xml_calls and self.section != "reasoning" and self.section != "tools":
            piece = self.decode(token)
            if self.closed and piece.strip():
                # text after a finished XML call: another call goes on, anything else ends the reply
                if not piece.lstrip().startswith(b"<"):
                    return True
                self.closed = False
            self.tail = (self.tail + piece)[-64:]
            if self.tail.rstrip().endswith(self.CLOSE):
                self.closed = True
        target = (self.thinking_tokens if self.section == "reasoning"
                  else self.tool_tokens[-1] if self.section == "tools"
                  else self.content_tokens)
        target.append(token)
        return False

    def decode(self, token):
        return self.tok.decode_bytes(token) if self.tok is not None else b""

    def end_in(self, tokens):
        """The index of the first of ``tokens`` that would end the reply, given the sections so
        far; ``None`` if none of them would. What ``note`` would say for each, in order, without
        noting any."""
        probe = copy.copy(self)
        probe.thinking_tokens, probe.content_tokens = [], []
        probe.headers, probe._hdr_from = list(probe.headers), 0
        for i, token in enumerate(tokens):
            if probe.note(token):
                return i
        return None

    def reasoning(self, tok):
        return self._text(tok, self.thinking_tokens)

    def content(self, tok):
        return self._text(tok, self.content_tokens) if self.cut is None else self.cut

    def tool_calls(self, tok, tools=None):
        """OpenAI-shaped calls parsed from the tool sections, [] without one (see ``resolve_calls``)."""
        return self.resolve_calls(tok, tools)[0]

    def resolve_calls(self, tok, tools=None):
        """(calls, raw): OpenAI-shaped calls from the tool sections and the raw text of those that name no tool.
        The section is ``<|content_invoke_tool_json|>`` + JSON; the section's ``<|end_message|>`` is not part of
        the tokens. The model writes the callee's name as the message header before the marker, and its JSON is
        not always ``{"name": N, "args": {...}}``: also seen are ``{"name": {args}}`` and bare ``{args}``. Name:
        the body's ``name`` when a non-empty string, else the header word, matched case-insensitively to the
        declared tools (their spelling). Arguments: ``args`` when an object (or a string holding one), else ``name``
        when an object, else the body without ``name``/``args``; always a JSON-object string. The raw text is
        returned, for the caller to show as content, when no name is usable or the body is not a complete JSON
        object with object arguments (cut off by the token limit, malformed): a client executes what it is
        given, so a call is never completed with invented or empty arguments."""
        calls, raw = [], []
        declared = {}
        for t in tools or []:
            nm = (t.get("function") or t).get("name")
            if isinstance(nm, str):
                declared.setdefault(nm.lower(), nm)
        for i, tokens in enumerate(self.tool_tokens):
            text = b"".join(tok.decode_bytes(t) for t in tokens).decode("utf-8", "replace")
            header = self.headers[i] if i < len(self.headers) else ""
            try:
                d = json.loads(text)
            except ValueError:
                d = None
            if not isinstance(d, dict):
                raw.append(text)
                continue
            name = d.get("name")
            if not (isinstance(name, str) and name.strip()):
                name = header
            name = name.strip()
            if declared:
                name = declared.get(name.lower(), name)
            args = d.get("args")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            if args is not None and not isinstance(args, dict):
                raw.append(text)
                continue
            if args is None:
                args = d["name"] if isinstance(d.get("name"), dict) else {k: v for k, v in d.items() if k not in ("name", "args")}
            if not name:
                raw.append(text)
                continue
            calls.append({"id": _call_id(), "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args, separators=(",", ":"))}})
        return calls, raw

    def reply_and_calls(self, tok, tools):
        """(content, OpenAI calls): the native tool sections, then any Qwen-style ``<tool_call>``
        XML the model wrote in its text section (declared ``tools`` only; reasoning is never
        parsed). The content is what precedes the first XML call; a native call that names no tool
        or whose JSON is broken comes back as content instead: the text before it, then its raw text."""
        reply = self.content(tok)
        calls, raw = self.resolve_calls(tok, tools)
        if calls:
            reply = ""      # before a native call the model writes only the callee's name (the message header)
        elif raw:
            reply = "\n".join(r.strip() for r in [reply] + raw if r.strip())
        if tools and "<tool_call" in reply:
            reply, xml = chat.parse_tool_calls(reply, tools)
            calls = calls + xml
        return reply, calls

    @staticmethod
    def _text(tok, tokens):
        return b"".join(tok.decode_bytes(t) for t in tokens).decode("utf-8", "replace").strip()


class _Stream:
    """Incremental ``("reasoning"|"text", delta)`` events for a ``_Turn`` as its tokens arrive.

    Per token it decodes only the new tokens (an incremental UTF-8 decoder keeps a character split
    across tokens whole) and emits the part of each section that can no longer change:
    surrounding whitespace is held (the final strings are stripped), and in the content section
    anything from a possible ``<tool_call`` start (declared tools only) and a lone word that may
    be the callee-name header of a native call are held back. ``finish`` flushes whatever the
    final, parsed reply still has beyond what went out, so the deltas always concatenate to it."""

    TAG = "<tool_call"

    def __init__(self, turn, tools, calls=False, stops=()):
        self.turn = turn
        self.stops, self.searched = list(stops), 0              # stop strings; the content was searched up to here
        self.calls = _CallStream(turn, tools) if calls and tools else None      # "tool_call" events: only for who asks
        self.names = [str((t.get("function", t)).get("name", "")).lower() for t in tools or []]
        self.tools = bool(tools)
        self.ch = {"reasoning": ["", 0, 0, False, codecs.getincrementaldecoder("utf-8")("replace")],
                   "text": ["", 0, 0, False, codecs.getincrementaldecoder("utf-8")("replace")]}
        self.fed = {"reasoning": 0, "text": 0}                  # tokens decoded so far
        self.tag_at, self.scanned = -1, 0                       # where "<tool_call" starts in the text

    def _feed(self, kind, tokens):
        c = self.ch[kind]
        i = self.fed[kind]
        if i >= len(tokens):
            return
        dec, piece = self.turn.decode, []
        for t in tokens[i:]:
            piece.append(c[4].decode(dec(t)))
        self.fed[kind] = len(tokens)
        add = "".join(piece)
        if not c[3]:
            add = add.lstrip()
            c[3] = bool(add)
        c[0] += add

    def _safe(self, kind):
        text = self.ch[kind][0]
        n = len(text.rstrip())
        if kind == "reasoning":
            return n
        if self.turn.tool_tokens:                     # a native call: the reply is the call alone
            return 0
        if self.turn.cut is not None:
            return len(self.turn.cut)
        for stop in self.stops:                       # the end of the text may be the start of a stop string
            k = next((k for k in range(min(len(text), len(stop) - 1), 0, -1) if stop.startswith(text[-k:])), 0)
            n = min(n, len(text[:len(text) - k].rstrip()))
        if self.tools:
            i = self.tag_at
            if i < 0:                                # scan only the text added since the last look
                i = text.find(self.TAG, max(0, self.scanned - len(self.TAG)))
                self.scanned = len(text)
                self.tag_at = i
            if i >= 0:
                return min(n, len(text[:i].rstrip()))
            for k in range(min(len(text), len(self.TAG) - 1), 0, -1):
                if self.TAG.startswith(text[-k:]):
                    n = min(n, len(text[:len(text) - k].rstrip()))
                    break
        word = text.strip() if len(text) <= 64 else ""
        if word and not any(ch.isspace() for ch in word):
            # maybe the callee-name header of a native call: held while it can still be one
            if not self.tools or any(nm.startswith(word.lower()) for nm in self.names):
                return 0
        return n

    def drain(self):
        out = []
        t = self.turn
        for kind, tokens in (("reasoning", t.thinking_tokens), ("text", t.content_tokens)):
            self._feed(kind, tokens)
            c = self.ch[kind]
            if kind == "text" and self.stops and t.cut is None and not t.tool_tokens and len(c[0]) > self.searched:
                hits = [c[0].find(x, max(0, self.searched - len(x))) for x in self.stops]
                self.searched = len(c[0])
                if max(hits) >= 0:                    # the reply ends before the first one: the caller stops on turn.cut
                    t.cut = c[0][:min(h for h in hits if h >= 0)].rstrip()
            n = self._safe(kind)
            if n > c[1]:
                out.append((kind, c[0][c[1]:n]))
                c[1] = n
        if self.calls is not None:
            out += self.calls.drain()
        return out

    def settle(self, calls):
        """see ``_CallStream.settle``"""
        return self.calls.settle(calls) if self.calls is not None else (calls, 0, False)

    def finish(self, reasoning, reply):
        out = []
        for kind, final in (("reasoning", reasoning), ("text", reply)):
            c = self.ch[kind]
            sent = c[0][:c[1]]
            if final.startswith(sent) and len(final) > len(sent):
                out.append((kind, final[len(sent):]))
        return out


class _CallStream:
    """OpenAI ``tool_calls`` deltas of a native call while the model writes it: the callee first, then its arguments
    as the model spells them. Nothing goes out before the callee (a declared tool) and the start of an arguments
    object are known; the accepted shapes are those of ``_Turn.resolve_calls``, which has the last word (``settle``)."""

    NAMED = re.compile(r'\s*\{\s*"name"\s*:\s*"([^"\\]+)"\s*,\s*"args"\s*:\s*(?=\{)')
    HEADED = (re.compile(r'\s*\{\s*"(?:name|args)"\s*:\s*(?=\{)'),              # {"name": {args}} and {"args": {args}}
              re.compile(r'\s*(?=\{\s*"(?!(?:name|args)")[^"\\]+"\s*:)'))       # {args}

    def __init__(self, turn, tools):
        self.turn = turn
        self.declared = {}
        for t in tools or []:
            nm = (t.get("function") or t).get("name")
            if isinstance(nm, str):
                self.declared.setdefault(nm.lower(), nm)
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.text, self.fed = "", 0
        self.id = self.name = None
        self.start = self.at = 0                                # the arguments begin / were scanned up to here
        self.depth, self.string, self.escape, self.closed = 0, False, False, False

    def _open(self):
        m = self.NAMED.match(self.text)
        name = m.group(1) if m else self.turn.headers[0]
        m = m or next((m for m in (p.match(self.text) for p in self.HEADED) if m), None)
        name = self.declared.get(name.strip().lower())
        if m is None or name is None:
            return False
        self.id, self.name, self.start = _call_id(), name, m.end()
        self.at = self.start
        return True

    def drain(self):
        if not self.turn.tool_tokens or self.closed:
            return []
        tokens = self.turn.tool_tokens[0]
        if self.fed == len(tokens):
            return []
        self.text += "".join(self.dec.decode(self.turn.decode(t)) for t in tokens[self.fed:])
        self.fed = len(tokens)
        out = []
        if self.id is None:
            if not self._open():
                return []
            out.append(("tool_call", {"index": 0, "id": self.id, "type": "function",
                                 "function": {"name": self.name, "arguments": ""}}))
        i = self.at
        while i < len(self.text) and not self.closed:           # up to the brace that closes the arguments
            c = self.text[i]
            i += 1
            if self.string:
                if self.escape:
                    self.escape = False
                elif c == "\\":
                    self.escape = True
                elif c == '"':
                    self.string = False
            elif c == '"':
                self.string = True
            elif c in "{[":
                self.depth += 1
            elif c in "}]":
                self.depth -= 1
                self.closed = self.depth <= 0
        if i > self.at:
            out.append(("tool_call", {"index": 0, "function": {"arguments": self.text[self.at:i]}}))
            self.at = i
        return out

    def settle(self, calls):
        """(the reply's calls, how many of them went out, whether the one that went out is unusable): the parsed
        calls, the first as it was streamed. A streamed call that is not the parsed one (cut off, malformed)
        cannot be taken back: the caller ends the reply with "length", on which a client does not run it."""
        if self.id is None:
            return calls, 0, False
        args = self.text[self.start:self.at]
        try:
            same = (bool(calls) and calls[0]["function"]["name"] == self.name and
                    json.loads(args) == json.loads(calls[0]["function"]["arguments"]))
        except ValueError:
            same = False
        if not same:
            return [], 1, True
        return [{"id": self.id, "type": "function", "function": {"name": self.name, "arguments": args}}] + calls[1:], 1, False


LOOP_SPAN, LOOP_PERIOD, LOOP_EVERY = 1024, 1024, 64


def looping(tokens):
    """The reply ends in one block of up to LOOP_PERIOD tokens written over and over: at least 4 times and for at least
    LOOP_SPAN tokens (about a minute of decoding; tables and runs of equal lines in a file stay below that)."""
    a = np.asarray(tokens[-4 * LOOP_PERIOD:], np.int64)
    if a.size < LOOP_SPAN:
        return False
    for p in np.flatnonzero(a[-2:-2 - LOOP_PERIOD:-1] == a[-1]) + 1:         # distances at which the last token recurs
        n = max(LOOP_SPAN, 4 * int(p))
        if n <= a.size and np.array_equal(a[a.size - n + p:], a[a.size - n:a.size - p]):
            return True
    return False


PARK_LEAVE_FREE = 4 << 30           # host memory that stays available when a conversation is parked


def _rng(req):
    seed = req.get("seed")
    try:
        return np.random.RandomState(int(time.time() * 1000) % 2 ** 31 if seed is None else seed)
    except (TypeError, ValueError):
        raise ValueError("seed must be a whole number from 0 to 4294967295") from None


def _max_new(req, cfg):
    v = req.get("max_tokens") or req.get("max_completion_tokens") or cfg.get("max_tokens", 512)
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("max_tokens must be a whole number") from None


class PromptCancelled(Exception):
    """the request was cancelled while its prompt was read; ``rows`` of it are in the engine"""

    def __init__(self, rows):
        Exception.__init__(self, "cancelled after %d prompt rows" % rows)
        self.rows = rows


class Inkling2Target:
    """Target-model operations required by the fused DSpark drafter."""

    hidden_size = 2304
    vocab_size = 201024
    unpadded_vocab_size = 200058
    rms_norm_eps = 1e-6

    def __init__(self, eng):
        self.eng = eng

    @property
    def embedding_norm(self):
        return self.eng.emb_norm

    def embedding(self, token):
        xp = self.eng.xp
        out = xp.empty(self.hidden_size, xp.float32)
        self.eng._kembed((int((self.hidden_size // 32 + 255) // 256),), (256,),
                         (self.eng.emb_q8, xp.asarray([int(token)], xp.int32), out,
                          xp.int32(self.hidden_size)))
        return out

    def project(self, hidden):
        xp = self.eng.xp
        h = xp.asarray(hidden, xp.float32)
        one = h.ndim == 1
        if one:
            h = h[None, :]
        y = xp.empty((h.shape[0], self.vocab_size), xp.float32)
        # A 2-D input is the drafter's base rows (k of them, whatever the draft width): the fp32 kernel for any k, since
        # the int8 one runs only when k == 1 and a width-1 draft would see other logits than the first row of a wider
        # one (1e-4 relative on the confidence). A vector (the per-row correction) is one row at every width.
        self.eng._q8_gemv(self.eng.out_w_q8, h.astype(xp.float16), y,
                          self.vocab_size, self.hidden_size, h.shape[0], fp32=not one)
        y = y[:, :self.unpadded_vocab_size]
        return y[0] if one else y


# Qwen3's thinking-mode recommendation: what a request gets when it, and the config, set nothing. The values
# the GGUF header recommends (read_sampling_defaults) are only reported in /health.
QWEN_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
NEUTRAL_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}
_SAMPLING_KEYS = (("temperature", "general.sampling.temp", float), ("top_p", "general.sampling.top_p", float),
                  ("top_k", "general.sampling.top_k", int), ("min_p", "general.sampling.min_p", float))


def read_sampling_defaults(path):
    """The sampling defaults a model file recommends (``general.sampling.*`` in the GGUF's key/value
    header; tensor data is not read). A missing file, key or value gives the neutral default
    (temperature 1, top_p 1, top_k 0, min_p 0: nothing filtered)."""
    out = dict(NEUTRAL_SAMPLING)
    try:
        from ..gguf import GGUF
        kv = GGUF(path).kv
    except Exception:  # noqa: BLE001 - no readable header: neutral
        return out
    for name, key, cast in _SAMPLING_KEYS:
        try:
            if kv.get(key) is not None:
                out[name] = cast(kv[key])
        except (TypeError, ValueError):
            pass
    return out


def effective_sampling(cfg):
    """the server's sampling defaults: the config's ``temperature`` / ``top_p`` / ``top_k`` / ``min_p`` where the user
    set them (file, KINDI_<KEY>, flag), else Qwen3's thinking-mode values. A request's own values win over both."""
    out = dict(QWEN_SAMPLING)
    explicit = getattr(cfg, "explicit", None) or ()
    for name, _, cast in _SAMPLING_KEYS:
        if name in explicit and cfg.get(name) is not None:
            out[name] = cast(cfg[name])
    return out


class Inkling2Backend(object):
    blocks = None                      # the conversation block cache, once _init_block_cache made one

    def __init__(self, man, cfg, log=print):
        self.man, self.cfg, self.log = man, cfg, log
        self._init_sampling(cfg)
        self.log("reasoning effort when a request names none: %(effort)s (level %(effort_level)s, from %(effort_source)s); "
                 "a request's reasoning_effort / reasoning.effort / chat_template_kwargs.reasoning_effort wins, "
                 "bad values are HTTP 400" % self._effort_report({}, cfg))
        self._health_state = {}
        import cupy as cp
        self.cp = cp
        pack = cfg["pack"]
        with open(os.path.join(pack, "vocab.json"), encoding="utf-8") as f:
            self.vocab = json.load(f)
        # The special tokens are the vocabulary's trailing run of <|...|> entries (this model's
        # 60, ids 199,998..200,057): without the start given, the tokenizer looked from Qwen3.5's
        # first special id, past the end of this vocabulary, and spelled the template out as text.
        from ..tokenizer import special_tail_start
        first_special = special_tail_start(self.vocab)
        if first_special is None:
            raise ValueError("%s: the vocabulary has no trailing run of special tokens" % pack)
        self.first_special = first_special
        self.tok = Tok(self.vocab, os.path.join(pack, "merges.txt"), first_special=first_special,
                       pre="inkling2")
        self.eos = man.get("eos_token_id", 200006)
        self.tok.stop_ids = {self.eos}
        self._init_turn_tokens()
        self.batch_slots = max(1, min(8, int(os.environ.get("INK2_BATCH_SLOTS", "1"))))
        max_ctx = int(os.environ.get("INK2_MAX_CTX", "262144"))
        ctx = min(cfg["ctx"], max_ctx)
        self.spec_mode = os.environ.get("INK2_SPEC", "off").lower()
        self.spec_k = max(1, min(7, int(os.environ.get("INK2_SPEC_K", "3"))))
        self.drafter = None
        self.last_spec = {"passes": 0, "drafted": 0, "accepted": 0}
        drafter_path, drafter_bytes = None, 0
        if self.spec_mode in ("dspark", "dflash"):
            if self.batch_slots != 1:
                raise ValueError("INK2_SPEC=dspark requires INK2_BATCH_SLOTS=1")
            from .dspark_gpu import DSparkDrafterGPU
            drafter_path = os.environ.get("INK2_DSPARK") or os.path.join(
                os.path.dirname(os.path.abspath(man["model_path"])), "dspark-Inkling-2-Mini-Q8_0.gguf")   # beside the model unless INK2_DSPARK names it
            # The drafter is built after the engine: its bytes must be kept out of the engine's
            # expert arenas and decode slots, or under the default plan it runs out of memory.
            drafter_bytes = DSparkDrafterGPU.plan_bytes(drafter_path, ctx)["total_bytes"]
        self.eng = Engine(man["model_path"], cp, max_ctx=ctx, slots=self.batch_slots,
                          reserve_bytes=drafter_bytes)
        self.eng.profile = os.environ.get("INK2_PROFILE_STEPS", "0") == "1"      # per-step timing (syncs with the host)
        self.eng.build_graph()                  # captured single-token graph: prompts and generation
        if self.batch_slots > 1:
            self.eng.build_graph_batch(self.batch_slots)
        self.eng.build_graph_verify()           # captured multi-row verify bodies (widths 2..VERIFY_ROWS-1)
        if os.environ.get("INK2_RELEASE_GGUF", "1") != "0":
            self.eng.release_gguf_pages()       # the load filled the page cache with the 9 GB GGUF; nothing here reads it again
        self.active_tokens = []
        self.tail_ckpt = None      # ring/conv copy at the end of the last prompt: see _prepare_prompt
        self.prep_times = {}
        self.parked = []
        self.cache_on = os.environ.get("INK2_CONV_CACHE", "1") != "0"
        try:
            from ..cache import _ram_bytes
            ram = _ram_bytes()
        except Exception:
            ram = 8 << 30
        self.cache_budget = (int(os.environ.get("INK2_CONV_CACHE_MB", "0")) or int(cfg.get("checkpoint_budget_mb") or 0)) << 20 or ram // 5
        self.park_max = max(0, int(cfg.get("park_max", 3)))
        self.prefix_min = max(1, int(cfg.get("prefix_min", 64)))
        self.cache_hits = self.cache_parks = 0
        self.blocks = None
        self.store_route_mode = getattr(self.eng, "route_mode", "off")   # the mode the block-cache fingerprint was made under
        self.foreign_from = None   # first row of the engine state that was decode-written under another route mode (see _block_saved)
        self._init_block_cache(cfg)
        if drafter_path is not None:
            self.drafter = DSparkDrafterGPU(drafter_path, Inkling2Target(self.eng), xp=cp,
                                            max_context=self.eng.max_ctx)

    def route_status(self):
        """{"mode": the decode routing trim now applied, "live_capable": it can be switched without a restart}"""
        eng = self.eng
        return {"mode": getattr(eng, "route_mode", "off"), "exact": self.exact,
                "live_capable": not self.exact and getattr(eng, "route_cfg", None) is not None and self.batch_slots == 1}

    @property
    def exact(self):
        """exact mode (kindi.inkling2p.exact) is on and the process environment still holds the exact set"""
        from . import exact as inkling2_exact
        return bool(inkling2_exact.STATE["exact"]) and inkling2_exact.effective()

    def set_route_mode(self, mode):
        """Switch the decode-only routing trim (off | p95 | loops886). Run it on the engine thread between requests (the
        server queues it behind the running generation): the device config swap is not safe mid-decode. Prefill stays exact.
        Block-cache correctness: the cache dir is fixed at start (its fingerprint holds the start-up mode). Decode-written
        rows made under any other mode are tracked in foreign_from and never captured into a block (see _block_saved)."""
        from .engine import ROUTE_MODES
        if mode not in ROUTE_MODES:
            raise ValueError("route mode %r (expected one of %s)" % (mode, sorted(ROUTE_MODES)))
        if self.exact and mode != "off":
            raise RuntimeError("exact mode: the decode routing trim cannot be switched on (restart without --exact)")
        if not self.route_status()["live_capable"]:
            raise RuntimeError("the engine was started without the routing trim: restart with a route mode other than off")
        self._apply_route(mode)
        self.log("decode routing trim now %s" % mode)

    def _apply_route(self, mode):
        from .engine import ROUTE_MODES
        self.eng.route_mode = mode
        self.eng.route_config(**ROUTE_MODES[mode])       # all 8 experts for off; the resting state is the decode config

    # -- evaluation host (kindi/inkling2_eval.py): A/B runs on the engine thread between requests --------------------------
    # eval_begin parks the conversation the engine holds (a host copy of its state and the bookkeeping around it) and leaves
    # the engine empty for the job; eval_end puts it all back and restores the route mode of production. Nothing in between
    # touches the block cache: no block is captured, and foreign_from is not set (it describes the PARKED conversation).

    def eval_begin(self):
        if getattr(self, "_eval", None) is not None:
            raise RuntimeError("an evaluation is already running on this engine")
        if not self.route_status()["live_capable"] or self.drafter is not None:
            raise RuntimeError("this engine cannot switch its routing trim live (or drafts): no evaluation")
        keep = {"prod": self.eng.route_mode, "tokens": list(self.active_tokens), "tail": self.tail_ckpt,
                "foreign": self.foreign_from, "session": getattr(self, "session", None), "state": None,
                "graph": getattr(self.eng, "graph", None)}
        if self.active_tokens:
            keep["state"] = self.eng.snapshot()
        self._eval = keep
        self.active_tokens, self.tail_ckpt, self.foreign_from = [], None, None

    def eval_end(self):
        keep, self._eval = getattr(self, "_eval", None), None
        if keep is None:
            return
        try:
            if keep["state"] is not None:
                self.eng.restore(keep["state"])
            self.active_tokens, self.tail_ckpt = keep["tokens"], keep["tail"]
            self.foreign_from, self.session = keep["foreign"], keep["session"]
        finally:
            if hasattr(self.eng, "graph"):
                self.eng.graph = keep["graph"]    # the production decode graph (a control run swaps it)
            self._apply_route(keep["prod"])      # the production mode, whatever happened above

    def eval_mode(self, mode, control=False):
        """Apply a route mode for the next decode steps; control=True also decodes with the control graph (eval_control_ready)."""
        from .engine import ROUTE_MODES
        if mode not in ROUTE_MODES:
            raise ValueError("route mode %r" % (mode,))
        self._apply_route(mode)
        keep = getattr(self, "_eval", None)
        if keep is not None and hasattr(self.eng, "graph"):
            self.eng.graph = self._eval_ctl_graph if control else keep["graph"]

    def eval_control_ready(self):
        """True when the decode-path control is available: a decode graph whose full-attention layers run the shipped online
        attention kernel at P=16 splits, a pure summation reorder of the production attention (tools/route_trim_eval.py
        capture_p16; this model amplifies such 1e-6 reorders into the same KL/ppl/top-1 movement as a small numerics change,
        so it is the noise floor to read an A/B against). Captured once, on first use, on a pool of its own. False (and the
        caller uses prefill windows shifted instead) when the engine cannot or the card lacks the headroom."""
        if getattr(self, "_eval_ctl_graph", None) is not None:
            return True
        if getattr(self, "_eval_ctl_failed", None):
            return False
        eng = self.eng
        try:
            cp = getattr(eng, "cp", None)
            if cp is not None and hasattr(getattr(cp, "cuda", None), "runtime"):
                free = cp.cuda.runtime.memGetInfo()[0]
                if free < EVAL_CTL_MIN_FREE:
                    raise RuntimeError("only %d MiB of the card are free (need %d)" % (free >> 20, EVAL_CTL_MIN_FREE >> 20))
            eng.reset()
            self._eval_ctl_graph = self._build_control_graph()
            return True
        except Exception as e:  # noqa: BLE001 - the evaluation falls back to the prefill-window control
            self._eval_ctl_failed = str(e)
            self.log("evaluation control graph unavailable: %s" % e)
            return False

    def _build_control_graph(self):
        eng = self.eng
        xp = eng.xp
        import kindi.inkling2p.engine as EM
        P = 16
        orig = eng._attention_online

        def variant(il, q, prof, sink, k):
            if k != 1:
                return orig(il, q, prof, sink, k)
            T = eng.kv_caps[il]
            if eng._kattn_online is None:
                mod = xp.RawModule(code=EM._NVFP4_SRC)
                eng._kattn_online = (mod.get_function("attn_split_online" + eng._kqs), mod.get_function("attn_combine_online"))
            part = xp.empty((k, eng.nh, P, eng.hd + 2), xp.float32)
            oh = xp.empty((k, eng.nh, eng.hd), xp.float32)
            q16 = xp.ascontiguousarray(q.reshape(k, eng.nh * eng.hd), xp.float16)
            eng._kattn_online[0]((eng.nh, P, k), (128,), (q16, eng.k[il], eng.v[il], prof, eng.pos_dev, xp.int32(eng.nh),
                                 xp.int32(eng.nkv), xp.int32(eng.hd), xp.int32(T), xp.int32(eng.rep), xp.int32(k),
                                 xp.int32(prof.shape[1]), xp.int32(1024 if il % 6 != 5 else T), xp.int32(P), part))
            eng._kattn_online[1]((eng.nh, k), (128,), (sink, part, xp.int32(eng.nh), xp.int32(eng.hd), xp.int32(k), xp.int32(P), oh))
            return oh
        eng._attention_online = variant
        try:
            return eng._capture(eng._graph_body)       # on a memory pool of its own: the graph keeps its temporaries
        finally:
            eng.__dict__.pop("_attention_online", None)

    def eval_prefill(self, ids, first=None):
        """Reset the engine and read ids with exact routing, in 64-row windows (the first one `first` rows when given);
        returns the host logits of the last row."""
        eng = self.eng
        eng.reset()
        phase = getattr(eng, "route_phase", None)
        if phase is not None:
            phase(False)
        try:
            i, sizes = 0, ([int(first)] if first and 2 <= int(first) < len(ids) else [])
            while i < len(ids):
                w = min(sizes.pop(0) if sizes else 64, len(ids) - i)
                if w >= 2:
                    eng.prefill_rows([int(t) for t in ids[i:i + w]], taps=False)
                else:
                    eng.replay(int(ids[i]))
                i += w
        finally:
            if phase is not None:
                phase(True)
        return self._eval_logits()

    def eval_step(self, tok):
        """One decode step (the captured graph, under the route mode now applied); the host logits."""
        self.eng.replay(int(tok))
        return self._eval_logits()

    def _eval_logits(self):
        return np.asarray(self.eng.cp.asnumpy(self.eng.logits_buf), dtype=np.float32)[:len(self.vocab)]

    def eval_encode(self, text):
        return self.tok.encode(text)

    def eval_chat_ids(self, prompt):
        return self.tok.encode(render([{"role": "user", "content": prompt}], reasoning_effort="none"))

    def eval_token_text(self, token):
        return self.decode_ids([int(token)])

    def eval_decode(self, tokens):
        return self.decode_ids(tokens)

    def eval_new_turn(self):
        return _Turn(self, False)

    def decode_ids(self, ids):
        dec = getattr(self.tok, "decode", None)
        if dec is not None:
            return dec([int(i) for i in ids])
        return b"".join(self.tok.decode_bytes(int(i)) for i in ids).decode("utf-8", "replace")

    def mark_decode_mode(self, n_rows):
        """Decode is about to write rows from n_rows on. Under a route mode other than the one the block cache was made
        for (fingerprint at start), those rows must never reach a stored block: remember where they begin."""
        if getattr(self.eng, "route_mode", "off") != self.store_route_mode and self.foreign_from is None:
            self.foreign_from = int(n_rows)

    def _dspark_ingest(self, taps):
        if self.drafter is None:
            return
        if self.drafter.position == 0:
            self.drafter.ingest(taps)
            return
        checkpoint = self.drafter.snapshot()
        try:
            self.drafter.ingest(taps)
        except Exception:
            self.drafter.restore(checkpoint)
            raise

    def _init_block_cache(self, cfg):
        """Tiered block prefix cache (kindi/inkling2_convcache.py): RAM + NVMe, any earlier conversation's prefix."""
        env = os.environ.get
        B = int(env("INK2_CONV_BLOCK") or cfg.get("conv_block") or 1024)
        root = env("INK2_CONV_DIR") or cfg.get("conv_dir") or os.path.join(
            os.path.expanduser(cfg.get("state_dir") or "~/.kindi/state"), "inkling2-blocks")
        from .convcache import resolve_limits
        lim = resolve_limits(root, env("INK2_CONV_RAM_MB"), cfg.get("conv_ram_mb"),
                             env("INK2_CONV_DISK_MB"), cfg.get("conv_disk_mb"))
        ram, disk = lim["ram"]["mb"] << 20, lim["disk"]["mb"] << 20
        # B must be a multiple of the 64-row prefill window; the drafter's rows are not stored per block
        if not self.cache_on or B <= 0 or disk <= 0 or self.drafter is not None or B % 8:
            return
        try:
            from .convcache import BlockStore, fingerprint
            fp = fingerprint(self.eng, self.man.get("model_path"), B)
            self.blocks = BlockStore(root, fp, B, ram, disk, log=self.log, sizing=lim)
            self.log("conversation block cache: B=%d ram %d MiB (%s) disk %d MiB (%s) at %s" % (
                B, ram >> 20, lim["ram"]["source"], disk >> 20, lim["disk"]["source"], self.blocks.dir))
        except Exception as e:  # noqa: BLE001
            self.log("conversation block cache off: %s" % e)

    def _init_sampling(self, cfg):
        """effective defaults (config, else Qwen3's); the GGUF header's values are kept to report only"""
        self._sampling_gguf = read_sampling_defaults(self.man.get("model_path") or "")
        self._sampling = effective_sampling(cfg)
        f = lambda d: "temperature %g, top_p %g, top_k %d, min_p %g" % (  # noqa: E731
            d["temperature"], d["top_p"], d["top_k"], d["min_p"])
        self.log("sampling defaults: %s (request > config > built-in Qwen3 thinking; GGUF header says %s, reported only)"
                 % (f(self._sampling), f(self._sampling_gguf)))

    @property
    def sampling_defaults(self):
        return getattr(self, "_sampling", None) or NEUTRAL_SAMPLING

    def _sampling_for(self, req):
        """the effective sampling values of a request: its own, else the server's sampling defaults"""
        d = self.sampling_defaults
        g = lambda k: d[k] if req.get(k) is None else req.get(k)  # noqa: E731
        out = {}
        for k in ("temperature", "top_p", "top_k", "min_p"):
            try:                                    # JSON as Python reads it has NaN and Infinity
                v = float(g(k))
            except (TypeError, ValueError, OverflowError):
                v = float("nan")
            if not np.isfinite(v):
                raise ValueError("%s must be a finite number" % k)
            out[k] = int(v) if k == "top_k" else v
        return out

    def health_extra(self):
        """the engine's resident-expert, slot, KV and context numbers (``engine_health``)"""
        h = engine_health(self.eng, self.man.get("model_path"), self._health_state)
        h["sampling_defaults"] = dict(self.sampling_defaults)
        h["sampling_gguf"] = dict(getattr(self, "_sampling_gguf", None) or NEUTRAL_SAMPLING)
        h["effort_default"] = self._effort_report({}, getattr(self, "cfg", None) or {})
        if getattr(self, "blocks", None) is not None:
            h["block_cache"] = self.blocks.health()
        from . import exact as inkling2_exact
        h["exact_forced"], h["exact_kept"] = sorted(inkling2_exact.STATE["forced"]), list(inkling2_exact.STATE["kept"])
        return {"inkling": h, "exact": self.exact}

    def drafting(self):
        on = self.drafter is not None
        return {"enabled": on, "method": "dspark" if on else None,
                "drafter": "dspark-Inkling-2-Mini-Q8_0" if on else None}

    @staticmethod
    def _lcp(a, b):
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def _init_turn_tokens(self):
        """The tokens that frame a reply, as the chat template writes a model turn:
        ``<|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>
        ...<|end_message|>``. ``None`` where the vocabulary has none of them (the test doubles):
        then a reply is text, as before."""
        first = getattr(self, "first_special", 0) or 0
        ids = {s: i for i, s in enumerate(self.vocab) if isinstance(s, str) and i >= first}
        try:
            self.turn_tokens = {"thinking": ids["<|content_thinking|>"], "text": ids["<|content_text|>"],
                                "end": ids["<|end_message|>"], "invoke": ids["<|content_invoke_tool_json|>"]}
        except KeyError:
            self.turn_tokens = None

    def _cache_held(self):
        """Host bytes the parked conversations hold: each engine state and, with it, the
        drafter's rows."""
        return sum(p["state"]["nbytes"] + (p["drafter"].nbytes if p["drafter"] is not None else 0)
                   for p in self.parked)

    def _cache_free(self, need):
        """drop parked conversations, the one used longest ago first, until ``need`` more bytes leave the host enough"""
        from .convcache import mem_available_mb
        while self.parked:
            self.parked.pop()
            if (mem_available_mb() << 20) - need >= PARK_LEAVE_FREE:
                return True
        return False

    def _cache_trim(self):
        # ``parked`` is newest first (see _park_active): the last entry is the one used longest ago.
        while self.parked and self._cache_held() > self.cache_budget:
            self.parked.pop()

    def _park_active(self):
        if (not self.cache_on or self.park_max <= 0 or
                len(self.active_tokens) < self.prefix_min):
            return
        st = self.eng.snapshot()
        drafter = None
        if self.drafter is not None and self.drafter.position == len(self.active_tokens):
            # The drafter stands where the engine does: its rows go with the conversation, so a
            # later request that resumes this turn speculates from them (the reference parks both).
            drafter = self.drafter.park()
        held = st["nbytes"] + (drafter.nbytes if drafter is not None else 0)
        from .convcache import mem_available_mb
        if (mem_available_mb() << 20) - st["nbytes"] < PARK_LEAVE_FREE and not self._cache_free(held):
            self.log("conversation cache: the host is short of memory; not parked")
            return
        if held > self.cache_budget:
            self.log("conversation cache: state %.1f MiB exceeds budget %.1f MiB; not parked"
                     % (held >> 20, self.cache_budget >> 20))
            return
        self.parked = [p for p in self.parked
                       if self._lcp(p["tokens"], self.active_tokens) < len(p["tokens"])]
        self.parked.append({"tokens": list(self.active_tokens), "state": st, "drafter": drafter,
                            "used": time.time(), "session": getattr(self, "session", None),
                            "foreign_from": self.foreign_from})
        self.parked.sort(key=lambda p: p["used"], reverse=True)
        del self.parked[self.park_max:]
        self._cache_trim()
        self.cache_parks += 1

    def _restore_blocks(self, ids):
        """Install the longest stored block chain that is a prefix of ids (never all of ids: the last
        token's logits must come from a forward pass). Returns the tokens now in the engine."""
        if self.blocks is None:
            return 0
        from .convcache import restore_blocks
        chain = self.blocks.longest(ids, len(ids) - 1)
        if not chain:
            return 0
        return restore_blocks(self.eng, chain, self.blocks.B)

    def _block_keys(self, ids):
        if self.blocks is None:
            return []
        from .convcache import chain_keys
        return chain_keys(ids, self.blocks.B)

    def _window_to_boundary(self, i, w, keys):
        """Rows of the next prefill window starting at row i (w wanted). A window ends on the next block boundary when that block must
        be captured there (the ring/conv state at the boundary only exists between windows); when the block is already stored the
        window runs on unsplit (INK2_BLOCK_UNSPLIT, default ON, =0 always splits). Not bitwise equal to the split schedule (the
        output depends on where windows start; tools/tail_window_eval.py: unsplit is closer to the replay reference than split in
        5 of 6 misaligned tails, tie in 1). A misaligned tail (800 -> 2075) is 3 windows (512, 512, 251) instead of 4 (224, 512, 512, 27)."""
        B = self.blocks.B
        to_edge = B - i % B
        if w <= to_edge:
            return w
        b = i // B
        if os.environ.get("INK2_BLOCK_UNSPLIT", "1") != "0" and b < len(keys) and self.blocks.has(keys[b]):
            return w
        return to_edge

    def _block_saved(self, keys, ids, i):
        """Called after a prefill window: if the engine stands on a block boundary that is not stored, capture it."""
        B = self.blocks.B
        if i % B or i // B > len(keys):
            return
        if self.foreign_from is not None and i > self.foreign_from:
            return      # the block holds rows decoded under another route mode than the cache's fingerprint: never stored
        b = i // B - 1
        if b < 0 or self.blocks.has(keys[b]):
            return
        from .convcache import capture_block
        self.blocks.put(keys[b], capture_block(self.eng, b, B), parent=keys[b - 1] if b else None)

    def _block_decoded(self, tokens):
        """Called after a decode step: a block that ends here is stored like one that a prompt window ends on. Without it
        a reply longer than a block leaves a hole, and nothing the conversation adds later can be restored."""
        if self.blocks is None or len(tokens) % self.blocks.B:
            return
        keys = self._block_keys(tokens)
        if len(keys) == 1 or self.blocks.has(keys[-2]):
            self._block_saved(keys, tokens, len(tokens))

    def _check_reads(self):
        """RAM-capped experts are read from disk inside the graph, where an error cannot be raised: it is kept, and the
        step computed with whatever the buffer held. Fail the request, and leave nothing of that expert behind."""
        hc = getattr(self.eng, "hostcap", None)
        err = getattr(hc, "err", None)
        if err:
            hc.recover()
            self.eng.slot_reset()                   # the card may hold a copy of it
            raise RuntimeError("an expert could not be read from disk: %s" % err.strip().splitlines()[-1])

    def _prepare_prompt(self, ids):
        """Prefill under exact routing; the decode-only routing trim (INK2_ROUTE_MODE) is switched on again afterwards."""
        phase = getattr(self.eng, "route_phase", None)
        if phase is not None:
            phase(False)
        try:
            return self._prepare_prompt_exact(ids)
        finally:
            if phase is not None:
                phase(True)

    def _prepare_prompt_exact(self, ids):
        """Resume the longest exact parked prefix, or continue the active state.

        Returns (device logits for ids[-1], number of reused prompt tokens, the
        drafter's taps of every token replayed here (None without a drafter),
        and whether the state at the reused count is in place without a reset:
        the active state continued, or a parked state was restored with the
        drafter's rows). Branching inside a state resets: this cache parks
        whole turns, not every token checkpoint. That keeps host memory
        bounded at long context.
        """
        ids = list(ids)
        start, chosen = 0, None
        path = "fresh"
        t_in = time.perf_counter()
        if self.cache_on:
            if len(self.active_tokens) <= len(ids) and ids[:len(self.active_tokens)] == self.active_tokens:
                start = len(self.active_tokens)
            for i, p in enumerate(self.parked):
                n = len(p["tokens"])
                if n > start and n <= len(ids) and ids[:n] == p["tokens"]:
                    start, chosen = n, i
        # The active state continues only when nothing longer was parked and nothing resets it.
        resumed = chosen is None and start > 0 and start == len(self.active_tokens)
        if resumed:
            path = "active"
        elif chosen is not None:
            path = "parked"
        if chosen is not None:
            p = self.parked.pop(chosen)
            self.foreign_from = p.get("foreign_from")
            # From the next line on the old active token list no longer describes the engine. If
            # the drafter's rows fail to come back, no conversation may be left named as active:
            # a later request continuing it would reuse a prefix the engine does not hold.
            self.active_tokens = []
            self.eng.restore(p["state"])
            self.cache_hits += 1
            self.session = p.get("session")
            # The drafter's rows of the conversation come back with the engine's state. Without
            # them (a turn parked while the drafter did not stand with it) the caller resets it.
            if self.drafter is not None and p["drafter"] is not None:
                self.drafter.restore(p["drafter"])
                resumed = True
        elif start == 0 or start < len(self.active_tokens):
            ck = getattr(self, "tail_ckpt", None)
            if (ck is not None and self.drafter is None and ck["pos"] < len(ids) and ck["pos"] > start
                    and len(self.active_tokens) >= ck["pos"]
                    and self.active_tokens[:ck["pos"]] == ck["tokens"] and ids[:ck["pos"]] == ck["tokens"]):
                # The request continues the previous PROMPT (the reply was re-rendered, so it differs from what
                # was generated): the global rows [0, P) in the card are still that prompt's. Put the rings and
                # convs back to P and read only what follows: token-granular, no block restore.
                from .convcache import rewind_tail
                start = rewind_tail(self.eng, ck)
                self.active_tokens = list(ck["tokens"])
                if self.foreign_from is not None and self.foreign_from >= ck["pos"]:
                    self.foreign_from = None          # the decode-written rows lie beyond the rewind point
                self.cache_hits += 1
                resumed = True
                path = "rewind"
            else:
                self._park_active()
                self.active_tokens = []
                self.eng.reset()
                self.foreign_from = None
                start = self._restore_blocks(ids)
                path = "blocks"
        taps = [] if self.drafter is not None else None
        keys = self._block_keys(ids)
        t_rest = time.perf_counter()
        self.prep_times = {"path": path, "restore_s": round(t_rest - t_in, 3), "compute_s": 0.0}
        if start == len(ids):
            return self.eng.logits_buf, start, taps, resumed
        # INK2_PREFILL_CHUNK=w (2..8): the prompt goes through w-row windows of the verify
        # body (verify_draft + commit of every row: the same per-row kernels as replay, each
        # visit's experts read once per window). 1 = one single-token graph replay per token.
        chunk = max(1, min(8, int(os.environ.get("INK2_PREFILL_CHUNK", "1"))))
        # INK2_PREFILL_ROWS=n (> 1): the prompt goes through n-row prefill_rows windows (no
        # rollback state, output head for the last row only); takes precedence over CHUNK.
        # A 1-token tail replays.
        # Default 64 (bitwise = replay, taps included: test_inkling2_verify_taps).
        # Adaptive window (INK2_PREFILL_ROWS unset): prompts with >= INK2_STAGE_MIN rows left run the engine's big windows
        # (PREFILL_ROWS, default 512: the tiled expert kernels reuse every weight read for ~32 picks per expert, 35 -> 88 tok/s at 1k);
        # shorter / follow-up prompts keep 64-row windows (they read the pinned arena and keep the slot cache; lower latency per window).
        from .engine import PREFILL_ROWS as _PR_CAP
        _pr_env = os.environ.get("INK2_PREFILL_ROWS")
        big = (len(ids) - start) >= int(os.environ.get("INK2_STAGE_MIN", "1" if getattr(self.eng, "hostcap", None) is not None else "48"))
        prows = max(1, int(_pr_env)) if _pr_env else (_PR_CAP if big else min(_PR_CAP, 64))
        logits = None
        i = start
        # INK2_STAGE_MIN rows or more left to read: windows stage each visit's expert union host -> card (the decode slot cache
        # is emptied); shorter / follow-up prompts keep the slot cache and read the pinned arena in the kernels.
        stage = big and prows > 1
        note = getattr(self, "_on_rows", None)    # progress hook: rows read so far (host-side count, no GPU sync)
        cancel = getattr(self, "_cancel", None)
        while i < len(ids):
            if i > start and cancel is not None and cancel.is_set():
                raise PromptCancelled(i)          # between windows: the engine holds exactly ids[:i]
            if prows > 1:
                w = min(prows, len(ids) - i)
                if self.blocks is not None:
                    w = self._window_to_boundary(i, w, keys)          # windows end on block boundaries that must be captured
                if w >= 2:
                    rows = self.eng.prefill_rows([int(t) for t in ids[i:i + w]], taps=taps is not None,
                                                 **({"stage": True} if stage else {}))
                    logits = self.eng.logits_buf
                    if taps is not None:
                        taps.extend(self.eng.xp.asnumpy(r) for r in rows)
                else:
                    logits = self.eng.replay(int(ids[i]))
                    if taps is not None:
                        taps.append(self.eng.xp.asnumpy(self.eng.dspark_taps).copy())
                i += w
                if keys:
                    self._block_saved(keys, ids, i)
                if note is not None:
                    note(i - start)
                continue
            w = min(chunk, len(ids) - i)
            if self.blocks is not None:
                w = min(w, self.blocks.B - i % self.blocks.B)
            if w >= 2:
                txn = self.eng.verify_draft(int(ids[i]), [int(t) for t in ids[i + 1:i + w]])
                logits = self.eng.commit_verify(txn, w)
                if taps is not None:          # tap checkpoint j = state after row j-1
                    taps.extend(self.eng.xp.asnumpy(txn._tap_checkpoints[j]) for j in range(1, w + 1))
            else:
                logits = self.eng.replay(int(ids[i]))
                if taps is not None:
                    taps.append(self.eng.xp.asnumpy(self.eng.dspark_taps).copy())
            i += w
            if keys:
                self._block_saved(keys, ids, i)
            if note is not None:
                note(i - start)
        if getattr(self.eng, "cp", None) is not None:
            self.eng.cp.cuda.runtime.deviceSynchronize()
        self.prep_times["compute_s"] = round(time.perf_counter() - t_rest, 3)
        return logits, start, taps, resumed

    def _remember_turn(self, tokens):
        self.active_tokens = list(tokens)
        self.session = getattr(self, "session", None)

    def _forget_turn(self, K):
        """A turn failed, or its consumer went away, after the engine started on it: the rows in the engine are no
        longer the ones ``active_tokens`` / ``tail_ckpt`` name, and a request continuing them would be answered from
        the wrong state without an error. No conversation is active now: the next request resets the engine."""
        self.active_tokens, self.tail_ckpt, self.foreign_from = [], None, None
        K.busy.update(active=False, phase="")

    def generate_batch(self, K, reqs, cancels=None):
        """``_generate_batch`` (see there), forgetting the engine's conversation if it does not finish."""
        started = []
        try:
            yield from self._generate_batch(K, reqs, cancels, started)
        except BaseException:                       # GeneratorExit too: a consumer that drops the generator
            if started:
                self._forget_turn(K)
            raise

    def _generate_batch(self, K, reqs, cancels, started):
        """Generate up to batch_slots independent requests in lockstep.

        Prompt prefill remains serial through the single-token graph;
        decode uses one captured graph with per-slot KV, convolution state,
        positions, and exact per-token expert routing.
        """
        cancels = cancels or [None] * len(reqs)
        jobs = []
        for req, cancel in zip(reqs, cancels):
            ids, tools, stops = self._read_request(req, K.cfg)
            if len(ids) >= self.eng.max_ctx:
                from ..server import ContextOverflow
                raise ContextOverflow(len(ids), self.eng.max_ctx)
            maximum = max(1, min(_max_new(req, K.cfg), self.eng.max_ctx - len(ids) - 1))
            rng = _rng(req)
            jobs.append({"req": req, "cancel": cancel, "ids": ids, "max": maximum,
                         "sampling": self._sampling_for(req),
                         "rng": rng, "turn": _Turn(self, bool(tools)), "tools": tools, "stops": stops, "n": 0, "stop": False, "done": False,
                         "processed": list(ids), "started": time.time()})
        for j in jobs:
            j["stream"] = _Stream(j["turn"], j["tools"], j["req"].get("_stream_tool_deltas"), j["stops"])
        B = len(jobs)
        if B == 0:
            return
        if B == 1:
            yield from self.generate(K, jobs[0]["req"], jobs[0]["cancel"])
            return
        total_started = time.perf_counter()
        started.append(True)
        K.stats["requests"] += B
        K.stats["prompt_tokens"] += sum(len(j["ids"]) for j in jobs)
        K.busy.update(active=True, phase="prompt", prompt_tokens=sum(len(j["ids"]) for j in jobs),
                      cached=0, read=0, generated=0, started=time.time())
        # Serial prefill into slot 0, then copy each complete state to its final slot.
        # Reverse order matters: slot 0 is the prefill workspace, so earlier jobs
        # must be copied out before it is reset for the next prompt.
        cached_total = 0
        done_rows = 0
        for slot in range(B - 1, -1, -1):
            j = jobs[slot]
            base = done_rows
            self._on_rows = lambda n, base=base: K.busy.update(read=base + n)
            try:
                logits, cached, _taps, _resumed = self._prepare_prompt(j["ids"])
            finally:
                self._on_rows = None
            done_rows += len(j["ids"]) - cached
            j["cached"] = cached
            j["logits"] = np.asarray(self.eng.cp.asnumpy(logits)).copy()
            cached_total += cached
            self.active_tokens = list(j["ids"])     # what slot 0 holds now: the next prompt is matched against it
            if slot:
                self.eng.bpos_dev[0] = self.eng.gpos
                self.eng.copy_slot(slot, 0)
            j["pos"] = len(j["ids"])
        self.active_tokens = []
        K.stats["cached_tokens"] += cached_total
        prompt_s = time.perf_counter() - total_started
        generation_started = time.perf_counter()
        K.busy.update(phase="generate", cached=cached_total,
                      read=sum(len(j["ids"]) - j["cached"] for j in jobs))
        active = list(range(B))
        while active:
            toks, positions = [], []
            for slot in active:
                j = jobs[slot]
                if j["cancel"] is not None and j["cancel"].is_set():
                    j["done"] = True
                    continue
                tok = self._pick(j["logits"], j["sampling"]["temperature"], j["sampling"]["top_p"],
                                 j["sampling"]["top_k"], j["rng"], j["sampling"]["min_p"])
                if j["turn"].note(tok):
                    j["stop"] = True; j["done"] = True
                    continue
                j["n"] += 1
                for kind, piece in j["stream"].drain():
                    yield j["req"], kind, piece
                if j["turn"].cut is not None:
                    j["stop"] = True; j["done"] = True
                    continue
                if j["n"] >= j["max"]:
                    j["done"] = True
                    continue
                toks.append(tok); positions.append(j["pos"])
                j["processed"].append(tok)
            K.busy.update(generated=sum(j["n"] for j in jobs))
            if toks:
                active_slots = [slot for slot in active if not jobs[slot]["done"]]
                logits = self.eng.replay_batch(toks, positions, active_slots)
                vals = self.eng.cp.asnumpy(logits[:len(toks)])
                for slot, row in zip(active_slots, vals):
                    jobs[slot]["logits"] = row.copy()
                    jobs[slot]["pos"] += 1
            active = [slot for slot in active if not jobs[slot]["done"]]
        generation_s = time.perf_counter() - generation_started
        for j in jobs:
            reasoning = j["turn"].reasoning(self.tok)
            reply, calls = j["turn"].reply_and_calls(self.tok, j["tools"])
            calls, n_streamed, broken = j["stream"].settle(calls)
            j["reasoning"], j["reply"] = reasoning, "" if broken else reply
            j["info"] = {"content": "" if calls else reply, "tool_calls": calls, "reasoning": reasoning,
                         "finish": "tool_calls" if calls else "stop" if j["stop"] and not broken else "length",
                         "logprobs": None, "streamed_calls": n_streamed,
                         "usage": {"prompt_tokens": len(j["ids"]), "completion_tokens": j["n"],
                                   "total_tokens": len(j["ids"]) + j["n"],
                                   "prompt_tokens_details": {"cached_tokens": j["cached"]}},
                         "sampling": j["sampling"], **self._effort_report(j["req"], K.cfg),
                         "timing": {"prompt_s": round(prompt_s, 4), "gen_s": round(generation_s, 4),
                                    "gen_tok_s": round(j["n"] / generation_s, 2) if generation_s else 0.0,
                                    "prompt_new_tokens": len(j["ids"]) - j["cached"],
                                    "total_s": round(time.perf_counter() - total_started, 4)}}
        K.stats["completion_tokens"] += sum(j["n"] for j in jobs)
        K.busy.update(active=False, phase="", generated=sum(j["n"] for j in jobs),
                      elapsed=time.perf_counter() - total_started, prompt_s=prompt_s,
                      gen_s=generation_s, gen_tok_s=sum(j["n"] for j in jobs) / generation_s)
        for j in jobs:
            for kind, piece in j["stream"].finish(j["reasoning"], j["reply"]):
                yield j["req"], kind, piece
            yield j["req"], "done", j["info"]

    # -- sampling ----------------------------------------------------------
    # Order: greedy if temperature <= 0.01; else logits / temperature, then top_k, top_p, min_p
    # (each applied to the survivors of the one before; 0 / 1.0 / 0 = off), then one inverse-CDF draw.
    def _pick(self, logits, temperature, top_p, top_k, rng, min_p=0.0):
        # the head is padded past the tokenizer's vocabulary (201,024 rows vs 200,058
        # tokens): those ids have no token and must never be selected
        if logits.shape[0] > len(self.vocab):
            logits = logits[: len(self.vocab)]
        if temperature <= 0.01:
            return int(np.argmax(logits))
        # Same tokens as masking the full vocabulary and calling rng.choice over it: masked
        # ids have probability exactly 0, so an inverse-CDF draw over the survivors in
        # ascending id order consumes the same one uniform and lands on the same id. Only
        # the survivors are sorted: top-p sorts a bounded argpartition candidate set and
        # falls back to the full sort only when that set holds less than top_p of the mass
        # (the full-vocabulary argsort cost 13.8 ms per sampled token).
        x = logits.astype(np.float64) / temperature
        idx = None                                          # surviving ids, ascending
        if top_k and 0 < top_k < x.shape[0]:
            thr = np.partition(x, -top_k)[-top_k]
            idx = np.flatnonzero(x >= thr)
        if 0.0 < top_p < 1.0:
            pool = x if idx is None else x[idx]
            vmax = pool.max()
            buf = np.subtract(pool, vmax)                   # exp in place: no second 1.6 MB temporary
            total = np.exp(buf, out=buf).sum()
            keep = None
            for m in (1024, 4096, 16384):
                if m >= pool.shape[0]:
                    break
                cand = np.argpartition(pool, -m)[-m:]
                cand = cand[np.argsort(pool[cand])[::-1]]
                c = np.cumsum(np.exp(pool[cand] - vmax) / total)
                k = int(np.searchsorted(c, top_p))
                if k < m:
                    keep = cand[:k + 1]
                    break
            if keep is None:
                order = np.argsort(pool)[::-1]
                c = np.cumsum(np.exp(pool[order] - vmax) / total)
                keep = order[:int(np.searchsorted(c, top_p)) + 1]
            keep = np.sort(keep)
            idx = keep if idx is None else idx[keep]
        if 0.0 < min_p < 1.0:
            # min-p last (order: top_k -> top_p -> min_p): keep p >= min_p * p_max, i.e. x >= x_max + ln(min_p)
            pool = x if idx is None else x[idx]
            sel = np.flatnonzero(pool >= pool.max() + np.log(min_p))
            idx = sel if idx is None else idx[sel]
        v = x if idx is None else x[idx]
        cdf = np.exp(v - v.max()).cumsum()
        cdf /= cdf[-1]
        j = int(cdf.searchsorted(rng.random(), side="right"))
        return int(j if idx is None else idx[j])

    # -- generation (nanbeige_gen interface: a generator yielding text) -----
    @staticmethod
    def _effort_pick(req, cfg):
        """(value, source) of the thinking effort of a request. Sources in order: ``reasoning_effort``,
        ``reasoning.effort`` (OpenAI Responses style), ``chat_template_kwargs.reasoning_effort``, the config's
        ``reasoning_effort``; none given: ``enable_thinking`` (true: the template's default 0.9, false or
        unset: ``none``, kindi's default). A value of 0 counts as given; an empty string or null does not."""
        kw = req.get("chat_template_kwargs") or {}
        reasoning = req.get("reasoning")
        for src, val in (("request.reasoning_effort", req.get("reasoning_effort")),
                         ("request.reasoning.effort", reasoning.get("effort") if isinstance(reasoning, dict) else None),
                         ("chat_template_kwargs.reasoning_effort", kw.get("reasoning_effort")),
                         ("config.reasoning_effort", (cfg or {}).get("reasoning_effort"))):
            if val is not None and not (isinstance(val, str) and not val.strip()):
                return val, src
        if kw.get("enable_thinking", req.get("enable_thinking", False)):
            return "0.9", "enable_thinking"
        return "none", "default"

    @staticmethod
    def _effort(req, cfg):
        """The template's thinking effort for a request (see ``_effort_pick``), validated: an unknown name or
        a number outside [0.0, 0.99] is a ValueError (HTTP 400), never a silent substitute. The model thinks at
        every effort; ``none`` is the shortest, and its reasoning is still reported as ``reasoning``."""
        value, _ = Inkling2Backend._effort_pick(req, cfg)
        effort_level(value)
        return value

    @staticmethod
    def _effort_source(req, cfg):
        return Inkling2Backend._effort_pick(req, cfg)[1]

    def _effort_report(self, req, cfg):
        """what a finished request reports: the effort as requested, the level the template printed, its source"""
        value, src = self._effort_pick(req, cfg)
        return {"effort": str(value).strip(), "effort_level": effort_level(value), "effort_source": src}

    def _read_request(self, req, cfg):
        """(prompt token ids, tools, stop strings) of a request; ValueError (HTTP 400) for one that is not valid"""
        tools, stops = check_fields(req)
        text = render(req.get("messages") or [], reasoning_effort=self._effort(req, cfg), tools=tools, quote=_as_text)
        return encode_prompt(self.tok, text), tools, stops

    def generate(self, K, req, cancel=None):
        """One request: ("reasoning" | "text", piece) events, then ("done", info); no "done" when it is cancelled before
        its prompt is read. ``_stream_tool_deltas``: also ("tool_call", OpenAI tool_calls delta) events while a native call
        is written; info["streamed_calls"] of info["tool_calls"] have then gone out. ``turn_started`` is this call's own:
        the server counts other requests' prompts (``_kindi_check``) from other threads while one is generating."""
        turn_started = []
        try:
            return (yield from self._generate(K, req, cancel, turn_started))
        except BaseException:                       # GeneratorExit too: a consumer that drops the generator
            if turn_started:
                self._forget_turn(K)
            raise

    def _generate(self, K, req, cancel, turn_started):
        cfg = K.cfg
        ids, tools, stops = self._read_request(req, cfg)
        rng, max_new = _rng(req), _max_new(req, cfg)
        if len(ids) >= self.eng.max_ctx:
            from ..server import ContextOverflow
            raise ContextOverflow(len(ids), self.eng.max_ctx)
        sampling = self._sampling_for(req)          # before the check returns: a bad value is an HTTP 400 at once
        if req.get("_kindi_check"):
            return ids
        temperature, top_p, top_k, min_p = (sampling[k] for k in ("temperature", "top_p", "top_k", "min_p"))
        max_new = max(1, min(max_new, self.eng.max_ctx - len(ids) - 1))
        if cancel is not None and cancel.is_set():
            return                                  # the client left while the request waited for the engine
        started = time.time()
        total_started = time.perf_counter()
        # Reuse the active turn or the longest exact host-parked prefix. The engine
        # state is authoritative; active_tokens lists only tokens already replayed.
        requested_session = req.get("_kindi_session") or req.get("kindi_session") or req.get("user")
        prompt_started = total_started
        turn_started.append(True)
        K.busy.update(active=True, phase="prompt", prompt_tokens=len(ids), cached=0,
                      read=0, generated=0, started=started)
        K.stats["requests"] += 1
        K.stats["prompt_tokens"] += len(ids)
        self._on_rows = lambda n: K.busy.update(read=n)
        self._cancel = cancel
        try:
            logits, cached, taps, resumed = self._prepare_prompt(ids)
        except PromptCancelled as e:
            # the rows read so far are a conversation of their own: the same prompt, sent again, goes on from them
            self._forget_turn(K)
            self.active_tokens = ids[:e.rows]
            return
        finally:
            self._on_rows = self._cancel = None
        # The drafter conditions on every committed position, and after a request it stands
        # where the engine does. A follow-up that continues that state, or one that restored a
        # parked turn with its drafter rows, already holds the reused prefix and takes only the
        # new rows. Anything else resets it: a fresh prompt is ingested whole, and a prompt whose
        # reused prefix came without drafter rows gives it none, so that request generates token
        # by token.
        held = 0
        if taps is not None:
            if resumed and self.drafter.position == cached:
                held = cached
            else:
                self.drafter.reset()
        tracked = taps is not None and held + len(taps) == len(ids)
        if tracked and taps:
            self._dspark_ingest(np.stack(taps))
        self.mark_decode_mode(len(ids))
        prep = dict(getattr(self, "prep_times", None) or {})
        self.tail_ckpt = None
        if (getattr(self, "cache_on", False) and getattr(self, "drafter", None) is None
                and hasattr(self, "prefix_min") and len(ids) >= self.prefix_min):
            from .convcache import capture_tail
            t_ck = time.perf_counter()
            self.tail_ckpt = dict(capture_tail(self.eng), tokens=list(ids))
            prep["ckpt_s"] = round(time.perf_counter() - t_ck, 3)
        self.session = requested_session
        self.last_spec = {"passes": 0, "drafted": 0, "accepted": 0}
        if taps is not None and not tracked:
            self.last_spec["skipped_reason"] = "reused prefix"
        processed = list(ids)
        K.busy.update(cached=cached, read=len(ids) - cached)
        K.stats["cached_tokens"] += cached
        prompt_s = time.perf_counter() - prompt_started
        generation_started = time.perf_counter()
        turn, n_gen, stop_hit = _Turn(self, bool(tools)), 0, False
        stream = _Stream(turn, tools, req.get("_stream_tool_deltas"), stops)
        K.busy.update(phase="generate", active=True)
        lg = self.eng.cp.asnumpy(logits)
        self._check_reads()
        pending, loop_at = None, LOOP_SPAN
        explicit = getattr(cfg, "explicit", None) or ()
        guard = "repeat_stop" not in explicit or str(cfg.get("repeat_stop")).lower() in ("1", "true")
        while n_gen < max_new:
            if cancel and cancel.is_set():
                break
            if pending is None:
                tok_id = self._pick(lg, temperature, top_p, top_k, rng, min_p)
            else:
                tok_id = pending
                pending = None
            if turn.note(tok_id):
                stop_hit = True
                break
            n_gen += 1
            K.busy.update(generated=n_gen)
            for ev in stream.drain():
                yield ev
            if turn.cut is not None:
                stop_hit = True
                break
            if n_gen >= max_new:
                break
            if guard and n_gen >= loop_at:
                loop_at = n_gen + LOOP_EVERY
                if looping(processed[len(ids):]):
                    self.log("the reply repeats a block of tokens; stopped after %d (repeat_stop = 0 turns this off)" % n_gen)
                    break
            # A block is block_size rows at the drafter's position, which is len(processed):
            # where they do not fit before its max_context, keep one token at a time. A request
            # the drafter does not track never touches it.
            if (not tracked or temperature > 0.01 or
                    max_new - n_gen < 2 or
                    len(processed) + self.drafter.config.block_size > self.drafter.max_context):
                logits = self.eng.replay(tok_id)
                processed.append(tok_id)
                if tracked:
                    self._dspark_ingest(self.eng.dspark_taps[None, :, :])
                lg = self.eng.cp.asnumpy(logits)
                self._check_reads()
                self._block_decoded(processed)
                continue
            checkpoint = self.drafter.snapshot()
            try:
                proposal = self.drafter.propose(tok_id, min(self.spec_k, max_new - n_gen - 1))
            except Exception:
                self.drafter.restore(checkpoint)
                raise
            draft = [int(t) for t in proposal.tokens]
            txn = self.eng.verify_draft(tok_id, draft)
            verified = txn.logits[:, :len(self.vocab)].argmax(axis=1)
            accepted = 0
            for want, got in zip(draft, verified):
                if int(want) != int(got):
                    break
                accepted += 1
            # What the target agreed to, the anchor first. The reply may end inside it (the end of
            # the content section, the sampling end token): only the rows before that token are
            # committed and recorded, exactly as generation one token at a time leaves them, or a
            # follow-up would not begin with the turn's tokens.
            rows = [tok_id] + draft[:accepted]
            end = turn.end_in(rows)
            if end is not None:
                rows, accepted = rows[:end], end - 1
            self.eng.commit_verify(txn, len(rows))
            processed.extend(rows)
            self.drafter.restore(checkpoint)
            committed_taps = self.eng.xp.stack(
                [txn._tap_checkpoints[i] for i in range(1, len(rows) + 1)])
            self._dspark_ingest(committed_taps)
            self.last_spec["passes"] += 1
            self.last_spec["drafted"] += len(draft)
            self.last_spec["accepted"] += accepted
            K.last_spec = dict(self.last_spec)
            for token in rows[1:]:                   # none of them ends the reply
                turn.note(token)
                n_gen += 1
                K.busy.update(generated=n_gen)
            for ev in stream.drain():
                yield ev
            if end is not None or turn.cut is not None:
                stop_hit = True
                break
            if n_gen >= max_new:
                break
            pending = int(verified[accepted])
            lg = self.eng.cp.asnumpy(self.eng.logits_buf)
        self._remember_turn(processed)
        K.last_spec = dict(self.last_spec)
        generation_s = time.perf_counter() - generation_started
        gen_tok_s = n_gen / generation_s if generation_s > 0 else 0.0
        total_s = time.perf_counter() - total_started
        K.stats["completion_tokens"] += n_gen
        K.busy.update(active=False, phase="", generated=n_gen, elapsed=total_s,
                      prompt_s=prompt_s, gen_s=generation_s, gen_tok_s=gen_tok_s)
        turn_started.clear()                        # the turn is recorded: what the consumer does now cannot spoil it
        reasoning = turn.reasoning(self.tok)
        reply, tool_calls = turn.reply_and_calls(self.tok, tools)
        tool_calls, n_streamed, broken = stream.settle(tool_calls)
        for ev in stream.finish(reasoning, "" if broken else reply):
            yield ev
        if tool_calls:
            # a tool call is the whole reply: the client answers with role "tool" and the
            # conversation continues from there
            yield "done", {"content": reply, "tool_calls": tool_calls, "reasoning": reasoning,
                           "finish": "tool_calls", "logprobs": None, "streamed_calls": n_streamed,
                           "sampling": sampling, **self._effort_report(req, cfg),
                           "usage": {"prompt_tokens": len(ids), "completion_tokens": n_gen,
                                     "total_tokens": len(ids) + n_gen,
                                     "prompt_tokens_details": {"cached_tokens": cached}},
                           "timing": {"prep": prep, "prompt_s": round(prompt_s, 2),
                                      "prompt_new_tokens": len(ids) - cached,
                                      "gen_s": round(generation_s, 4),
                                      "gen_tok_s": round(n_gen / generation_s, 2) if generation_s > 0 else 0.0,
                                      "total_s": round(total_s, 2)}}
        else:
            yield "done", {"content": reply, "tool_calls": [], "reasoning": reasoning,
                           "finish": "stop" if stop_hit and not broken else "length", "logprobs": None,
                           "sampling": sampling, **self._effort_report(req, cfg),
                           "usage": {"prompt_tokens": len(ids), "completion_tokens": n_gen,
                                     "total_tokens": len(ids) + n_gen,
                                     "prompt_tokens_details": {"cached_tokens": cached}},
                           # gen_s carries 4 decimals: gen_tok_s is n_gen / gen_s, and 10 ms
                           # rounding breaks that identity above ~10 decode tok/s
                           "timing": {"prep": prep, "prompt_s": round(prompt_s, 2), "gen_s": round(generation_s, 4),
                                      "gen_tok_s": round(gen_tok_s, 2), "prompt_new_tokens": len(ids) - cached,
                                      "total_s": round(total_s, 2)}}
