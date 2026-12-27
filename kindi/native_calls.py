"""Tool calls in the native format of each dense/kq family, driven by the GGUF's chat template.

The server's call parser reads <tool_call>{"name": ..., "arguments": {...}}</tool_call> (the Qwen form: JSON or XML inside the
tags). The other families write their own syntax; NativeCalls turns it into that form, piece by piece, before the sorter:

  llama3   {"name": f, "parameters": {...}} (after an optional <|python_tag|>), the template of Llama 3.1 / 3.2 renders the tools
  mistral  [TOOL_CALLS] [{"name": f, "arguments": {...}, "id": "abcdefghi"}]  (Mistral v0.3 vocabulary; its GGUF template has no
           tools, so Kindi renders the official [AVAILABLE_TOOLS] / [TOOL_RESULTS] prompt)
  generic  a template that never reads `tools` (Gemma, Phi-3): the tools are described in the first user message and the model
           answers a call as one JSON object {"name": f, "arguments": {...}}
  native   Qwen (<tool_call> in the template): nothing to translate

A reply that does not start as a call stays text. A JSON object is a call only when its name is one of the request's tools."""
import hashlib
import json
import re

from . import olmo_chat

PYTHON_TAG = "<|python_tag|>"
MISTRAL_TAG = "[TOOL_CALLS]"
OLMO_OPEN = "<function_calls>"       # OLMo 3: <function_calls>name(k=v, ...)\n...</function_calls> (olmo_chat.extract_calls)
OLMO_CLOSE = "</function_calls>"


def detect(template, vocab):
    """the call format of a model from its chat template source and its token list (None: no tool calls)"""
    t = template or ""
    if "<function_calls>" in t:
        return "olmo3"
    if "<tool_call>" in t:
        return "native"
    if "tools" in t and (PYTHON_TAG in t or '"parameters"' in t):
        return "llama3"
    if MISTRAL_TAG in t or ("tools" not in t and MISTRAL_TAG in (vocab or ()) and "[AVAILABLE_TOOLS]" in (vocab or ())):
        return "mistral"
    if "tools" not in t:
        return "generic"
    return None


# the Mistral v0.3 tool template (the Hugging Face template of Mistral-7B-Instruct-v0.3), used when a request has tools and the
# GGUF's own template has none
MISTRAL_TOOLS_TEMPLATE = (
    "{{- bos_token }}"
    "{%- set ns = namespace(last=0) %}"
    "{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.last = loop.index0 %}{%- endif %}{%- endfor %}"
    "{%- for message in messages %}"
    "{%- if message['role'] == 'user' %}"
    "{%- if tools and loop.index0 == ns.last %}"
    "{{- '[AVAILABLE_TOOLS] [' }}"
    "{%- for tool in tools %}{%- set tool = tool.function %}"
    "{{- '{\"type\": \"function\", \"function\": {' }}"
    "{%- for key, val in tool.items() if key != 'return' %}"
    "{%- if val is string %}{{- '\"' + key + '\": \"' + val + '\"' }}{%- else %}{{- '\"' + key + '\": ' + val|tojson }}{%- endif %}"
    "{%- if not loop.last %}{{- ', ' }}{%- endif %}{%- endfor %}"
    "{{- '}}' }}{%- if not loop.last %}{{- ', ' }}{%- else %}{{- ']' }}{%- endif %}{%- endfor %}"
    "{{- '[/AVAILABLE_TOOLS]' }}{%- endif %}"
    "{{- '[INST] ' + message['content'] + '[/INST]' }}"
    "{%- elif message.tool_calls is defined and message.tool_calls %}"
    "{{- '[TOOL_CALLS] [' }}"
    "{%- for tool_call in message.tool_calls %}"
    "{{- '{\"name\": ' + tool_call.function.name|tojson + ', \"arguments\": ' + tool_call.function.arguments|tojson + ', \"id\": \"' + tool_call.id + '\"}' }}"
    "{%- if not loop.last %}{{- ', ' }}{%- endif %}{%- endfor %}"
    "{{- ']' + eos_token }}"
    "{%- elif message['role'] == 'assistant' %}{{- ' ' + message['content'] + eos_token }}"
    "{%- elif message['role'] == 'tool' %}"
    "{{- '[TOOL_RESULTS] {\"content\": ' + message['content']|tojson + ', \"call_id\": \"' + message.tool_call_id + '\"}[/TOOL_RESULTS]' }}"
    "{%- endif %}{%- endfor %}")


def flat_content(c):
    """message content as text: None is empty, a list of parts is the text of its text parts"""
    if c is None:
        return ""
    if isinstance(c, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c if not isinstance(p, dict) or p.get("type", "text") == "text")
    return c


def short_id(i):
    """Mistral's tool-call ids are 9 alphanumeric characters"""
    if isinstance(i, str) and len(i) == 9 and i.isalnum():
        return i
    return hashlib.sha1(str(i).encode()).hexdigest()[:9]


def generic_prompt(tools):
    specs = [(t.get("function") or t) for t in tools]
    return ("You can call these functions:\n\n%s\n\nTo call a function, reply with only one JSON object of the form "
            '{"name": <function name>, "arguments": <object of argument names and values>} and nothing else. '
            "When no function is needed, answer in plain text. After a function result arrives, use it to answer.\n\n"
            % "\n".join(json.dumps(s, ensure_ascii=False) for s in specs))


def prepare_messages(fmt, messages, tools):
    """the messages as the template of the format expects them"""
    msgs = [dict(m) for m in messages]
    if fmt == "mistral":
        system = "\n\n".join(m.get("content") or "" for m in msgs if m.get("role") == "system")
        msgs = [m for m in msgs if m.get("role") != "system"]
        if system:                                  # the system text leads the last user message (as the official template does)
            for m in reversed(msgs):
                if m.get("role") == "user":
                    m["content"] = system + "\n\n" + (m.get("content") or "")
                    break
        for m in msgs:
            for c in m.get("tool_calls") or []:
                c["id"] = short_id(c.get("id"))
            if m.get("tool_call_id"):
                m["tool_call_id"] = short_id(m["tool_call_id"])
            if m.get("role") == "assistant" and m.get("content") is None:
                m["content"] = ""
        return msgs
    if fmt == "generic":
        out, names = [], {}
        for m in msgs:
            role = m.get("role")
            if role == "assistant" and m.get("tool_calls"):
                calls = []
                for c in m["tool_calls"]:
                    f = c.get("function") or {}
                    names[c.get("id")] = f.get("name")
                    a = f.get("arguments")
                    try:
                        a = json.loads(a) if isinstance(a, str) else (a or {})
                    except ValueError:
                        a = {}
                    calls.append(json.dumps({"name": f.get("name"), "arguments": a}, ensure_ascii=False))
                out.append({"role": "assistant", "content": "\n".join(calls)})
            elif role == "tool":
                out.append({"role": "user", "content": "Result of %s: %s" % (names.get(m.get("tool_call_id")) or "the function",
                                                                          m.get("content"))})
            elif role == "system":
                out.append({"role": "system", "content": m.get("content") or ""})
            else:
                out.append({"role": role, "content": m.get("content") or ""})
        # a template that cannot take a system message (Gemma): the system text and the tools go into the first user message
        head = generic_prompt(tools)
        system = [m["content"] for m in out if m["role"] == "system"]
        out = [m for m in out if m["role"] != "system"]
        for m in out:
            if m["role"] == "user":
                m["content"] = head + ("\n\n".join(system) + "\n\n" if system else "") + m["content"]
                break
        merged = []                     # (a template that needs alternating roles: neighbours of one role join)
        for m in out:
            if merged and merged[-1]["role"] == m["role"]:
                merged[-1]["content"] += "\n\n" + m["content"]
            else:
                merged.append(m)
        return merged
    return msgs


def _balanced(s, start, open_c, close_c):
    """index of the bracket that closes the one at s[start], or -1 (JSON strings are skipped)"""
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return i
    return -1


_ESCAPE = re.compile(r"\\(.)", re.S)


def _fix_escapes(t):
    """\\' -> ' and an escape JSON does not have (\\$) -> the backslash kept as a character; \\\\ and the others stay"""
    return _ESCAPE.sub(lambda m: "'" if m.group(1) == "'" else m.group(0) if m.group(1) in '"\\/bfnrtu'
                       else "\\\\" + m.group(1), t)


def loads_lenient(text):
    """json.loads, forgiving the slips of a small model: \\' (an escaped single quote), other escapes that JSON does not
    have (\\$, \\|, \\. in a shell command: the backslash is kept as written), raw control characters in strings, and
    closing brackets left out at the end of the object or written in the wrong order, and double quotes left unescaped
    inside a string (code in an edit: a quote that is not followed by , : } ] or the end is kept as a character).
    A string cut off before its closing quote is not completed."""
    try:
        return json.loads(text)
    except ValueError:
        pass
    t = _fix_escapes(text)
    q = _quote_fix(t)
    for cand in (t, _close_open(t), q, q and _close_open(q)):
        if cand is None:
            continue
        try:
            return json.loads(cand, strict=False)
        except ValueError:
            pass
    return None


def _close_open(s):
    """s with the brackets the model left out put back: a closer missing before another one, and the brackets still
    open at the end; None when nothing was missing or the end is inside a string"""
    stack, in_str, esc, out, fixed = [], False, False, [], False
    for c in s:
        if in_str:
            out.append(c)
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "{[":
            stack.append("}" if c == "{" else "]")
        elif c in "}]":
            if c not in stack:                # a closer with nothing of its kind open: left out
                fixed = True
                continue
            while stack[-1] != c:             # a closer the model left out before this one ("}]}" written as "}}")
                out.append(stack.pop())
                fixed = True
            stack.pop()
        out.append(c)
    if in_str or not (stack or fixed):
        return None
    return "".join(out).rstrip() + "".join(reversed(stack))


_VALUE_START = set('"{[-0123456789tfn')


def _quote_fix(s):
    """s with the double quotes inside strings that do not end them escaped: a quote ends a string when the next
    non-space character is : } ] or the end, or a comma followed by the start of a value or key; None when unchanged"""
    out, in_str, esc, n, fixed = [], False, False, len(s), False
    i = 0
    while i < n:
        c = s[i]
        if not in_str:
            in_str = c == '"'
            out.append(c)
        elif esc:
            esc = False
            out.append(c)
        elif c == "\\":
            esc = True
            out.append(c)
        elif c == '"':
            j = i + 1
            while j < n and s[j] in " \t\r\n":
                j += 1
            end = j >= n or s[j] in ":}]"
            if not end and s[j] == ",":
                k = j + 1
                while k < n and s[k] in " \t\r\n":
                    k += 1
                end = k >= n or s[k] in _VALUE_START
            if end:
                in_str = False
                out.append(c)
            else:
                out.append('\\"')
                fixed = True
        else:
            out.append(c)
        i += 1
    return "".join(out) if fixed else None


def _xml(call):
    args = call.get("arguments", call.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    return "<tool_call>\n%s\n</tool_call>" % json.dumps({"name": call["name"], "arguments": args or {}}, ensure_ascii=False)


class NativeCalls(object):
    """the translate hook of a backend: begin(fmt, tools) for each request, then called with (token, piece)"""

    def __init__(self, vocab=None):
        self.fmt = None
        self.names = set()
        self.state, self.buf = "pass", ""
        self.fence = False
        # control tokens whose piece decodes to nothing: the token id stands for the tag
        self.tag_of = {i: t for i, t in enumerate(vocab or ()) if t in (PYTHON_TAG, MISTRAL_TAG)}

    def begin(self, fmt, tools):
        self.fmt = fmt if tools and fmt in ("llama3", "mistral", "generic", "olmo3") else None
        self.names = {(t.get("function") or t).get("name") for t in tools or []}
        self.state = "pass" if self.fmt in ("mistral", "olmo3") else "start"
        self.buf = ""
        self.fence = False

    def _valid(self, obj):
        return isinstance(obj, dict) and obj.get("name") in self.names

    def __call__(self, token, piece):
        if self.fmt is None:
            return piece
        piece = self.tag_of.get(token, piece)
        self.buf += piece
        out = ""
        while True:
            if self.state == "pass":
                if self.fmt == "mistral" and MISTRAL_TAG in self.buf:
                    i = self.buf.index(MISTRAL_TAG)
                    out += self.buf[:i]
                    self.buf, self.state = self.buf[i + len(MISTRAL_TAG):], "array"
                    continue
                if self.fmt == "mistral":
                    keep = max((k for k in range(1, len(MISTRAL_TAG)) if self.buf.endswith(MISTRAL_TAG[:k])), default=0)
                    out += self.buf[:len(self.buf) - keep]
                    self.buf = self.buf[len(self.buf) - keep:]
                    return out
                if self.fmt == "olmo3":
                    if OLMO_OPEN in self.buf:
                        i = self.buf.index(OLMO_OPEN)
                        out += self.buf[:i]
                        self.buf, self.state = self.buf[i:], "olmo"
                        continue
                    keep = max((k for k in range(1, len(OLMO_OPEN)) if self.buf.endswith(OLMO_OPEN[:k])), default=0)
                    out += self.buf[:len(self.buf) - keep]
                    self.buf = self.buf[len(self.buf) - keep:]
                    return out
                out += self.buf
                self.buf = ""
                return out
            if self.state == "start":
                s = self.buf.lstrip()
                if not s:
                    return out
                if PYTHON_TAG.startswith(s) and s != PYTHON_TAG and len(s) < len(PYTHON_TAG):
                    return out                                  # (maybe the start of <|python_tag|>)
                if s.startswith(PYTHON_TAG):
                    s = s[len(PYTHON_TAG):].lstrip()
                    self.buf = s
                    if not s:
                        return out
                if len(s) < 3 and "```".startswith(s):
                    return out
                if s.startswith("```"):                         # a model that fences its JSON
                    j = s.find("\n")
                    if j < 0:
                        return out
                    self.fence, s = True, s[j + 1:].lstrip()
                    self.buf = s
                    if not s:
                        return out
                if s.startswith("{"):
                    self.buf, self.state = s, "json"
                    continue
                self.state = "pass"
                continue
            if self.state == "json":
                end = _balanced(self.buf, 0, "{", "}")
                if end < 0:
                    return out
                text, rest = self.buf[:end + 1], self.buf[end + 1:]
                obj = loads_lenient(text)
                out += _xml(obj) if self._valid(obj) else text
                self.buf, self.state = rest, "fence" if self.fence and self._valid(obj) else "pass"
                continue
            if self.state == "fence":                           # the closing ``` of a fenced call
                s = self.buf.lstrip()
                if not s or "```".startswith(s):
                    return out
                self.buf = s[3:] if s.startswith("```") else s
                self.state = "pass"
                continue
            if self.state == "olmo":                           # OLMo 3: the <function_calls> block, translated as it ends
                j = self.buf.find(OLMO_CLOSE)
                if j < 0:
                    return out
                block, rest = self.buf[:j + len(OLMO_CLOSE)], self.buf[j + len(OLMO_CLOSE):]
                calls = [c for c in olmo_chat.extract_calls(block) if c["name"] in self.names]
                if calls:
                    out += "\n".join(_xml({"name": c["name"], "arguments": c["arguments"]}) for c in calls)
                else:                                           # not a call of an offered tool: the text stays as written
                    out += block
                self.buf, self.state = rest, "pass"
                continue
            if self.state == "array":
                s = self.buf.lstrip()
                if not s:
                    return out
                if not s.startswith("["):
                    self.state = "pass"
                    out += s
                    self.buf = ""
                    return out
                end = _balanced(s, 0, "[", "]")
                if end < 0:
                    return out
                arr = loads_lenient(s[:end + 1]) or []
                out += "\n".join(_xml(c) for c in arr if self._valid(c))
                self.buf, self.state = s[end + 1:], "pass"
                continue
            return out + self.buf


class Tools(object):
    """per backend: the call format of the model, and the per-request set-up (messages, template, translator)"""

    def __init__(self, backend, kv):
        src = kv.get("tokenizer.chat_template") or ""
        self.fmt = detect(src, kv.get("tokenizer.ggml.tokens"))
        self.own_tools = "tools" in src            # the GGUF's template renders tools itself
        self.calls = NativeCalls(kv.get("tokenizer.ggml.tokens"))
        backend.translate = self.calls if backend.translate is None else backend.translate
        self.base_kw = dict(backend.render_kw)

    def request(self, backend, req):
        """the request as the template of this model wants it (a copy when it changes); sets the translator for the reply"""
        from .oai import check
        tools, _ = check(req, can_force=False)
        fmt = self.fmt if tools else None
        self.calls.begin(fmt, tools)
        backend.render_kw = dict(self.base_kw)
        if any(m.get("content") is None or isinstance(m.get("content"), list) for m in req.get("messages") or []):
            # clients send "content": null on an assistant message that only has tool calls, and a list of parts
            # ([{"type": "text", "text": ...}], pi does); templates concatenate and test the text
            req = dict(req)
            req["messages"] = [dict(m, content=flat_content(m.get("content"))) if m.get("content") is None or
                               isinstance(m.get("content"), list) else m for m in req["messages"]]
        if not fmt or fmt == "native":
            return req
        req = dict(req)
        req["messages"] = prepare_messages(fmt, req.get("messages") or [], tools)
        if fmt == "mistral" and not self.own_tools:
            backend.render_kw["source"] = MISTRAL_TOOLS_TEMPLATE
        if fmt == "generic":
            req["tools"] = tools            # (the call parser needs them; the template never reads them)
        return req
