# SPDX-License-Identifier: AGPL-3.0-only
"""Translate the OpenAI Responses API onto Kindi's chat path.

This is deliberately a stateless adapter. It maps ``POST /v1/responses`` input,
tools and generation fields to a chat-completions request, which the server runs
through its chat endpoint (so the slots, queue, prompt cache, tool calls and
thinking are shared), then maps the chat stream back to Responses events or to a
Responses object. It does not store responses, so ``previous_response_id`` and ``store`` are refused
instead of being silently ignored.

The module has no FastAPI or engine import, so the translation is testable on a
CPU-only host and on Python 3.6.
"""
import json
import time
import uuid

_REJECTED = {
    "previous_response_id": "stateless: send the previous turns in input",
    "store": "stateless: Kindi does not persist responses",
    "background": "background responses are not implemented",
    "truncation": "truncation is not implemented; keep input within the context",
    "include": "include is not implemented",
    "max_tool_calls": "max_tool_calls is not implemented",
    "conversation": "conversations are not implemented; send input",
    "prompt": "prompt templates are not implemented; send input",
}


def _text(value, where):
    """Extract text from a Responses content string or input_text block list."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        out = []
        for part in value:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict):
                kind = part.get("type")
                if kind in ("input_text", "output_text", "text"):
                    if not isinstance(part.get("text"), str):
                        raise ValueError("%s has a text block without a string text" % where)
                    out.append(part["text"])
                elif kind in ("input_image", "image_url"):
                    url = part.get("image_url")
                    if isinstance(url, dict):
                        url = url.get("url")
                    if not isinstance(url, str) or not url:
                        raise ValueError("%s: an image block needs image_url (file_id images are not supported)" % where)
                    out.append({"type": "image_url", "image_url": {"url": url, "detail": part.get("detail") or "auto"}})
                else:
                    raise ValueError("%s: unsupported content block %r" % (where, kind))
            else:
                raise ValueError("%s has a content block that is not an object" % where)
        if any(isinstance(o, dict) for o in out):        # images: chat content parts, text and images in order
            return [o if isinstance(o, dict) else {"type": "text", "text": o} for o in out]
        return "".join(out)
    raise ValueError("%s must be a string or a list of text blocks" % where)


def messages(body):
    """Responses ``instructions`` + ``input`` as OpenAI chat messages."""
    raw = body.get("input")
    out = []
    if isinstance(raw, str):
        out.append({"role": "user", "content": raw})
    elif isinstance(raw, list):
        for i, item in enumerate(raw):
            where = "input[%d]" % i
            if isinstance(item, str):
                out.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                raise ValueError("%s must be an object or a string" % where)
            kind = item.get("type")
            if kind == "function_call_output":
                call_id = item.get("call_id")
                if not isinstance(call_id, str) or not call_id:
                    raise ValueError("%s needs a function_call_output call_id" % where)
                out.append({"role": "tool", "tool_call_id": call_id,
                            "content": _text(item.get("output"), where + ".output")})
                continue
            if kind == "function_call":
                call_id = item.get("call_id") or item.get("id")
                name = item.get("name")
                arguments = item.get("arguments", "{}")
                if not isinstance(call_id, str) or not call_id:
                    raise ValueError("%s needs a function_call call_id" % where)
                if not isinstance(name, str) or not name:
                    raise ValueError("%s needs a function_call name" % where)
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments)
                out.append({"role": "assistant", "content": "",
                            "tool_calls": [{"id": call_id, "type": "function",
                                            "function": {"name": name, "arguments": arguments}}]})
                continue
            if kind not in (None, "message"):
                raise ValueError("%s: unsupported input item %r" % (where, kind))
            role = item.get("role") or "user"
            if role == "developer":
                role = "system"
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError("%s has unsupported role %r" % (where, role))
            if role == "tool":
                call_id = item.get("call_id") or item.get("tool_call_id")
                if not isinstance(call_id, str) or not call_id:
                    raise ValueError("%s: a tool message needs call_id" % where)
                out.append({"role": "tool", "tool_call_id": call_id,
                            "content": _text(item.get("content"), where + ".content")})
            else:
                msg = {"role": role, "content": _text(item.get("content"), where + ".content")}
                if role == "assistant" and item.get("tool_calls"):
                    calls = []
                    for j, tc in enumerate(item["tool_calls"]):
                        fn = tc.get("function") if isinstance(tc, dict) else None
                        if not isinstance(fn, dict) or not fn.get("name"):
                            raise ValueError("%s.tool_calls[%d] needs a function name" % (where, j))
                        calls.append({"id": tc.get("id") or "call_%d" % j, "type": "function",
                                      "function": {"name": fn["name"],
                                                   "arguments": fn.get("arguments") or "{}"}})
                    msg["tool_calls"] = calls
                out.append(msg)
    else:
        raise ValueError("input must be a string or a list of message items")

    instructions = body.get("instructions")
    if instructions is not None and instructions != "":
        text = instructions if isinstance(instructions, str) else _text(instructions, "instructions")
        out.insert(0, {"role": "system", "content": text})
    if not out:
        raise ValueError("input must contain at least one message")
    return one_system(out)


def one_system(msgs):
    """The chat templates take one system message, first. Responses clients send several: instructions plus
    developer items (Codex CLI sends two before the first user turn, and more later), and Claude Code sends a system
    turn in its messages. The leading ones become one system message; a later one goes in as a user turn, in its
    place."""
    head = []
    while msgs and msgs[0]["role"] == "system":
        head.append(msgs.pop(0)["content"])
    rest = [dict(m, role="user") if m["role"] == "system" else m for m in msgs]
    return ([{"role": "system", "content": "\n\n".join(h for h in head if h)}] if head else []) + rest


def tools(value):
    """Responses function tools are flatter than chat-completions tools."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("tools must be a list")
    out = []
    for i, tool in enumerate(value):
        if not isinstance(tool, dict):
            raise ValueError("tools[%d] must be an object" % i)
        if tool.get("type") != "function":
            raise ValueError("tools[%d]: only function tools are supported" % i)
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("tools[%d] needs a name" % i)
        row = {"name": name}
        if fn.get("description") is not None:
            row["description"] = fn["description"]
        if fn.get("parameters") is not None:
            row["parameters"] = fn["parameters"]
        out.append({"type": "function", "function": row})
    return out


def tool_choice(value):
    if value is None or value in ("auto", "none", "required"):
        return value
    if isinstance(value, dict):
        if value.get("type") == "function" and isinstance(value.get("name"), str):
            return {"type": "function", "function": {"name": value["name"]}}
        if isinstance(value.get("function"), dict) and value["function"].get("name"):
            return value
    raise ValueError("tool_choice must be auto, none, required or a named function")


def to_chat(body):
    """Translate a Responses request body into a chat-completions body.

    Unknown generation controls are refused by their Responses name, so a client
    cannot believe it changed behaviour that is silently ignored.
    """
    if not isinstance(body, dict):
        raise ValueError("the body must be a JSON object")
    include = body.get("include")
    if isinstance(include, list) and include and all(v == "reasoning.encrypted_content" for v in include):
        body = dict(body, include=None)          # Kindi returns no reasoning items, so there is nothing to include
    for key, why in _REJECTED.items():
        if body.get(key) not in (None, False, [], {}):
            raise ValueError("%s is not supported: %s" % (key, why))

    req = {"messages": messages(body), "stream": bool(body.get("stream"))}
    reasoning = body.get("reasoning")
    if reasoning is not None:
        # Codex CLI sends {"summary": "auto"} on every turn. A summary is optional in the API (Kindi returns none);
        # the effort goes to the chat path's reasoning_effort, which applies when thinking is on
        if not isinstance(reasoning, dict) or set(reasoning) - {"effort", "summary", "generate_summary"}:
            raise ValueError("reasoning is not supported beyond effort and summary")
        if reasoning.get("effort") is not None:
            req["reasoning_effort"] = reasoning["effort"]
    max_out = body.get("max_output_tokens")
    if max_out is not None:
        if not isinstance(max_out, int) or isinstance(max_out, bool) or max_out < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        req["max_tokens"] = max_out
    for src, dst in (("temperature", "temperature"), ("top_p", "top_p"),
                     ("top_k", "top_k"), ("seed", "seed")):
        if body.get(src) is not None:
            req[dst] = body[src]
    if body.get("parallel_tool_calls") is not None:
        req["parallel_tool_calls"] = bool(body["parallel_tool_calls"])
    chat_tools = tools(body.get("tools"))
    if chat_tools:
        req["tools"] = chat_tools
        choice = tool_choice(body.get("tool_choice"))
        if choice is not None:
            req["tool_choice"] = choice
    text = body.get("text")
    if text is not None:
        if not isinstance(text, dict):
            raise ValueError("text must be an object")
        fmt = text.get("format")
        if fmt is not None and not (isinstance(fmt, dict) and fmt.get("type") == "text"):
            raise ValueError("text.format is not supported by this PR; use plain text")
    return req


def new_id(prefix):
    """A fresh response or item id."""
    return prefix + uuid.uuid4().hex[:24]


def event(name, data):
    """One Responses SSE event."""
    return "event: %s\ndata: %s\n\n" % (name, json.dumps(dict(data, type=name), ensure_ascii=False))


class Stream(object):
    """Chat stream lines in, Responses events out; it also keeps the whole answer for a non-streamed reply."""

    def __init__(self, model, request=None, rid=None, created=None):
        self.model, self.request = model, request or {}
        self.id, self.created = rid or new_id("resp_"), int(created if created is not None else time.time())
        self.items = []                  # output items so far; the last one is open while self.kind is set
        self.kind = None                 # "message" or "function_call"
        self.calls = {}                  # chat tool index -> item number
        self.finish = "stop"
        self.usage = None
        self.failed = None               # (status, error body)

    def _base(self, status):
        r = self.request
        return {"id": self.id, "object": "response", "created_at": self.created, "status": status, "error": None,
                "incomplete_details": None, "model": self.model,
                "parallel_tool_calls": bool(r.get("parallel_tool_calls", True)),
                "tool_choice": r.get("tool_choice", "auto"), "tools": r.get("tools") or [],
                "metadata": r.get("metadata") or {}}

    def start(self):
        o = dict(self._base("in_progress"), output=[], usage=None)
        return [event("response.created", {"response": o}), event("response.in_progress", {"response": o})]

    @staticmethod
    def _json(it):
        return {k: v for k, v in it.items() if not k.startswith("_")}

    def _close(self):
        if self.kind is None:
            return []
        i, it = len(self.items) - 1, self.items[-1]
        self.kind = None
        it["status"] = "completed"
        if it["type"] == "message":
            text = it["content"][0]["text"]
            part = {"type": "output_text", "text": text, "annotations": []}
            return [event("response.output_text.done", {"item_id": it["id"], "output_index": i,
                                                        "content_index": 0, "text": text}),
                    event("response.content_part.done", {"item_id": it["id"], "output_index": i,
                                                         "content_index": 0, "part": part}),
                    event("response.output_item.done", {"output_index": i, "item": self._json(it)})]
        return [event("response.function_call_arguments.done", {"item_id": it["id"], "output_index": i,
                                                                "arguments": it["arguments"]}),
                event("response.output_item.done", {"output_index": i, "item": self._json(it)})]

    def _text(self, text):
        out = []
        if self.kind != "message":
            out += self._close()
            it = {"id": new_id("msg_"), "type": "message", "role": "assistant", "status": "in_progress",
                  "content": [{"type": "output_text", "text": "", "annotations": []}]}
            self.items.append(it)
            self.kind = "message"
            i = len(self.items) - 1
            out += [event("response.output_item.added", {"output_index": i, "item": self._json(it)}),
                    event("response.content_part.added", {
                        "item_id": it["id"], "output_index": i, "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []}})]
        it = self.items[-1]
        it["content"][0]["text"] += text
        out.append(event("response.output_text.delta", {"item_id": it["id"], "output_index": len(self.items) - 1,
                                                        "content_index": 0, "delta": text}))
        return out

    def _call(self, tc):
        out = []
        n = tc.get("index", 0)
        f = tc.get("function") or {}
        if n not in self.calls:
            out += self._close()
            it = {"id": new_id("fc_"), "type": "function_call", "status": "in_progress",
                  "call_id": tc.get("id") or new_id("call_"), "name": f.get("name") or "", "arguments": ""}
            self.items.append(it)
            self.kind = "function_call"
            self.calls[n] = len(self.items) - 1
            out.append(event("response.output_item.added", {"output_index": self.calls[n],
                                                            "item": self._json(it)}))
        if f.get("arguments"):
            it = self.items[self.calls[n]]
            it["arguments"] += f["arguments"]
            out.append(event("response.function_call_arguments.delta", {
                "item_id": it["id"], "output_index": self.calls[n], "delta": f["arguments"]}))
        return out

    def line(self, ln):
        """the events for one line of the chat stream"""
        ln = ln.strip()
        if not ln.startswith("data:"):
            return []
        d = ln[5:].strip()
        if d == "[DONE]":
            return []
        try:
            o = json.loads(d)
        except ValueError:
            return []
        if "error" in o:
            e = o["error"]
            self.failed = (400 if e.get("type") == "invalid_request_error" else 500, o)
            err = {"code": e.get("code") or "server_error", "message": e.get("message") or "error"}
            return self._close() + [event("response.failed", {"response": dict(
                self._base("failed"), error=err, output=[self._json(i) for i in self.items], usage=None)})]
        out = []
        if o.get("usage"):
            self.usage = o["usage"]
        for ch in o.get("choices") or []:
            dl = ch.get("delta") or {}
            if dl.get("content"):
                out += self._text(dl["content"])
            for tc in dl.get("tool_calls") or []:
                out += self._call(tc)
            if ch.get("finish_reason"):
                self.finish = ch["finish_reason"]
        return out

    def end(self):
        out = self._close()
        if self.failed:
            return out
        return out + [event("response.completed", {"response": self.object()})]

    def object(self):
        """the whole Responses object as it stands"""
        u = self.usage or {}
        incomplete = self.finish == "length"
        items = [self._json(i) for i in self.items]
        if not items:
            items = [{"id": new_id("msg_"), "type": "message", "role": "assistant", "status": "completed",
                      "content": [{"type": "output_text", "text": "", "annotations": []}]}]
        for it in items:
            it["status"] = "completed"
        o = self._base("incomplete" if incomplete else "completed")
        o["incomplete_details"] = {"reason": "max_output_tokens"} if incomplete else None
        o["output"] = items
        o["usage"] = {
            "input_tokens": int(u.get("prompt_tokens") or 0),
            "output_tokens": int(u.get("completion_tokens") or 0),
            "total_tokens": int(u.get("total_tokens") or 0),
            "input_tokens_details": {"cached_tokens": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)},
            "output_tokens_details": {"reasoning_tokens": 0}}
        return o
