"""OLMo 3 tool calls and thinking.

The chat template (allenai/Olmo-3-7B-Instruct chat_template.jinja) offers tools as a JSON list inside
<functions>...</functions> and writes an assistant's calls as

    <function_calls>name(key=value, key2=value2)
    other_name(arg=value)</function_calls>

(one call per line, values JSON as written by the template's tojson). extract_calls reads the model's reply into
[{"name": str, "arguments": dict}].

Thinking (Olmo-3-*-Think): the generation prompt ends with the open tag ``; the reply is the reasoning, then
``, then the answer. split_think returns (reasoning, answer)."""

OPEN = "<function_calls>"
CLOSE = "</function_calls>"
THINK_CLOSE = chr(60) + "/think" + chr(62)   # the closing tag the Think model emits


def split_think(text):
    """(reasoning, answer). The template opened the thinking block, so everything before the closing tag is
    reasoning; with no closing tag yet (a reply cut by max_tokens or still streaming) everything is reasoning."""
    i = text.find(THINK_CLOSE)
    if i < 0:
        return text, ""
    return text[:i], text[i + len(THINK_CLOSE):].lstrip("\n")


def _split_args(s):
    """top-level comma-separated items: commas inside quotes or brackets do not split"""
    out, depth, q, start = [], 0, None, 0
    i = 0
    while i < len(s):
        c = s[i]
        if q:
            if c == "\\":
                i += 2
                continue
            if c == q:
                q = None
        elif c in "\"'":
            q = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
        elif c == "," and depth == 0:
            out.append(s[start:i].strip())
            start = i + 1
        i += 1
    tail = s[start:].strip()
    if tail:
        out.append(tail)
    return out


def _parse_value(v):
    import json
    v = v.strip()
    if not v:
        return ""
    try:
        return json.loads(v)
    except ValueError:
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            return v[1:-1]
        return v


def _parse_call(body):
    """one call: name(key=value, ...) -> (name, {key: value}) or None"""
    body = body.strip()
    i = body.find("(")
    if i <= 0 or not body.endswith(")"):
        return None
    name = body[:i].strip()
    if not name or not all(ch.isalnum() or ch in "_-. " for ch in name):
        return None
    args = {}
    for item in _split_args(body[i + 1:-1]):
        k, eq, v = item.partition("=")
        if not eq:
            continue
        key = k.strip().strip("\"'")
        if key:
            args[key] = _parse_value(v)
    return {"name": name, "arguments": args}


def extract_calls(text):
    """the calls in the reply's <function_calls> blocks, in order; malformed lines are skipped"""
    calls = []
    pos = 0
    while True:
        a = text.find(OPEN, pos)
        if a < 0:
            break
        b = text.find(CLOSE, a + len(OPEN))
        if b < 0:
            break                                         # an unclosed block (a reply cut mid-call): no calls
        body = text[a + len(OPEN):b]
        pos = b + len(CLOSE)
        # calls may span lines; split where a new call starts (a name at the start of a line or after a newline)
        for chunk in _call_chunks(body):
            c = _parse_call(chunk)
            if c is not None:
                calls.append(c)
    return calls


def _call_chunks(body):
    """each call in the block: a name directly followed by '(' and its balanced parentheses (quotes respected);
    prose between calls is skipped"""
    chunks = []
    i, n = 0, len(body)
    while i < n:
        c = body[i]
        if c.isalpha() or c == "_":
            j = i
            while j < n and (body[j].isalnum() or body[j] in "_-."):
                j += 1
            k = j
            while k < n and body[k] == " ":
                k += 1
            if k < n and body[k] == "(":
                depth, q, p = 0, None, k
                while p < n:
                    ch = body[p]
                    if q:
                        if ch == "\\":
                            p += 2
                            continue
                        if ch == q:
                            q = None
                    elif ch in "\"'":
                        q = ch
                    elif ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            chunks.append(body[i:p + 1])
                            p += 1
                            break
                    p += 1
                i = p
                continue
            i = j
        else:
            i += 1
    return chunks
