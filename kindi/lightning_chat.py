"""The chat template of a Nemotron-H MoE GGUF (from the file), rendered with jinja2 as llama.cpp and Hugging Face
render it: system / user / assistant / tool messages, the thinking block (<think>), and tool calls in the XML form
(<tool_call><function=name><parameter=key>value</parameter></function></tool_call>)."""
import json
import time

from jinja2 import ChainableUndefined, Environment, nodes
from jinja2.ext import Extension

from .gguf import GGUF
from .msgparts import text_messages

_compiled = {}


def _raise(message):
    raise ValueError(str(message))


def _items(value):
    """the |items filter of Jinja2 3.1 (the template iterates tool parameters with it); the image has Jinja2 3.0"""
    return list(value.items()) if hasattr(value, "items") else []


class _Generation(Extension):
    """{% generation %} ... {% endgeneration %} (Hugging Face's mark of the assistant's own tokens, used by the
    Qwen3.6 template): the body is rendered as it is"""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body).set_lineno(lineno)


def _tojson(v, indent=None, separators=None, sort_keys=False, **kw):
    """the tojson of Hugging Face's template runner: the Llama 3.1 template writes each tool with tojson(indent=4)"""
    return json.dumps(v, ensure_ascii=False, indent=indent, separators=tuple(separators) if separators else None,
                      sort_keys=bool(sort_keys))


def environment():
    env = Environment(undefined=ChainableUndefined, autoescape=False, trim_blocks=True, lstrip_blocks=True,
                      extensions=[_Generation])
    env.filters["tojson"] = _tojson
    env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
    env.filters["items"] = _items
    env.globals["raise_exception"] = _raise
    return env


_special = {}
_thinks = {}


def source_thinks(src):
    """a chat template that has a thinking mode (it writes or reads <think> blocks or takes enable_thinking)"""
    return "think" in (src or "").lower() or "<thought>" in (src or "")


def template_thinks(model_path):
    """True when the GGUF's chat template has a thinking mode. A template without one (Llama 3, Mistral, Gemma, Phi, Qwen2.5)
    never opens a thinking block, so the model's output is the answer: reading it as thinking would return it as
    reasoning_content with an empty message whenever the reply is cut at max_tokens."""
    if model_path not in _thinks:
        _thinks[model_path] = source_thinks(GGUF(model_path).kv.get("tokenizer.chat_template"))
    return _thinks[model_path]


def _template(model_path):
    if model_path not in _compiled:
        kv = GGUF(model_path).kv
        src = kv.get("tokenizer.chat_template")
        if not src:
            raise ValueError("kindi: the GGUF has no chat template")
        _compiled[model_path] = environment().from_string(src)
        toks = kv.get("tokenizer.ggml.tokens") or []
        sp = {}
        for name in ("bos", "eos"):                   # {{ bos_token }} / {{ eos_token }} (MiniCPM5's template)
            i = kv.get("tokenizer.ggml.%s_token_id" % name)
            if i is not None and 0 <= int(i) < len(toks):
                sp[name + "_token"] = toks[int(i)]
        _special[model_path] = sp
    return _compiled[model_path]


def _args(messages):
    """tool-call arguments as a mapping (the template iterates them); clients send a JSON string. A list of content
    parts is its text (#147: the templates take a string; kindi/msgparts.py)"""
    out = []
    for m in text_messages(messages):
        calls = m.get("tool_calls")
        if calls:
            m = dict(m)
            fixed = []
            for c in calls:
                c = dict(c)
                f = dict(c.get("function") or {})
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"] or "{}")
                    except ValueError:
                        f["arguments"] = {}
                c["function"] = f
                fixed.append(c)
            m["tool_calls"] = fixed
        out.append(m)
    return out


_source = {}


def _compiled_source(model_path, source):
    """a template given as text (not the GGUF's own), compiled once"""
    if (model_path, source) not in _source:
        _template(model_path)                      # (the bos / eos tokens of the file)
        _source[(model_path, source)] = environment().from_string(source)
    return _source[(model_path, source)]


def render(model_path, messages, tools=None, enable_thinking=True, add_generation_prompt=True, special=False, source=None):
    """special: bos_token / eos_token from the GGUF for the template (MiniCPM5, LFM3; not Lightning's files)"""
    values = {"messages": _args(messages), "add_generation_prompt": bool(add_generation_prompt),
              "enable_thinking": bool(enable_thinking)}
    # always defined, None without tools: HF and llama.cpp pass tools=None, and templates test `tools is none`
    # (OLMo 3) as well as `if tools`; an undefined tools took the wrong branch and failed on `tools | tojson`
    values["tools"] = tools if tools else None
    values["date_string"] = time.strftime("%d %b %Y")       # (Llama 3.1: today's date in the system header, as llama.cpp)
    try:
        tpl = _compiled_source(model_path, source) if source else _template(model_path)
        for k, v in (_special.get(model_path, {}) if special else {}).items():
            values.setdefault(k, v)
        return tpl.render(**values)
    except Exception as e:  # noqa: BLE001
        raise ValueError("kindi: the Lightning chat template failed: %s" % e)
