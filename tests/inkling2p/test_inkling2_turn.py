"""The Inkling-2 backend speaks kindi's thinking contract.

kindi's other models mark thinking in the text they generate (``<think>`` ... ``</think>``) and the
generic path in ``server.py`` splits on it. Inkling-2-Mini marks the sections of a reply with
single tokens, as its chat template does:

    <|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>...<|end_message|>

The backend's own ``generate`` renders the template itself, so it does the splitting by token,
and follows the generic path's contract: ``("reasoning", piece)`` then ``("text", piece)``, the
``done`` info carrying ``reasoning`` (a string, empty without thinking) beside a stripped
``content``, the reply ending where the content section ends, and ``enable_thinking`` off by
default.

These run on a scripted engine: the real ``generate`` of the real backend, the tokens it is
given. The card's behaviour is held by ``GenerateBehavioral``.
"""
"""Tests for the Inkling-2 backend's turn protocol (CPU, a scripted engine through the real
``generate``)."""
import json
import unittest
from types import MethodType, SimpleNamespace

import numpy as np

from kindi.inkling2p.gen import Inkling2Backend, render

THINK, TEXT, END, MODEL, EOS = 5, 6, 7, 8, 9
INVOKE = 10
JSON_TOKENS = {11: b'{"name":', 12: b'"get_weather"', 13: b',"args":', 14: b'{"city":',
               15: b'"Paris"', 16: b"}"}
INVOKE = 10
NAMES = {THINK: "<|content_thinking|>", TEXT: "<|content_text|>", END: "<|end_message|>",
         MODEL: "<|message_model|>", INVOKE: "<|content_invoke_tool_json|>"}


class Busy:
    def __init__(self):
        self.values = {}

    def update(self, **values):
        self.values.update(values)


class Tok:
    stop_ids = {EOS}
    # the tool section's JSON is generated token by token; the harness holds the real bytes the
    # model would emit, so the backend's parser can reassemble valid JSON from them
    json_bytes = {11: b'{"name":', 12: b'"get_weather"', 13: b',"args":', 14: b'{"city":',
                  15: b'"Paris"', 16: b"}", 17: b"}"}

    def encode(self, text):
        return [1, 2]

    def decode_bytes(self, token):
        if token in self.json_bytes:
            return self.json_bytes[token]
        if token in NAMES:
            return NAMES[token].encode()
        return ("w%d " % token).encode()


def scripted(tokens):
    """An engine whose next token is whatever the script says, whatever it is fed."""
    class Engine:
        cp = SimpleNamespace(asnumpy=np.asarray)
        xp = np
        max_ctx = 64

        def __init__(self):
            self.i, self.fed = 0, []

        def logits(self):
            nxt = tokens[self.i] if self.i < len(tokens) else EOS
            self.i += 1
            out = np.full(24, -1.0, np.float32)
            out[nxt] = 1.0
            return out

        def replay(self, token):
            self.fed.append(token)
            return self.logits()
    return Engine()


class K:
    cfg = {"max_tokens": 64}
    busy = Busy()
    stats = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}


def backend(tokens):
    b = object.__new__(Inkling2Backend)
    b.cfg, b.tok, b.cp = K.cfg, Tok(), SimpleNamespace(asnumpy=np.asarray)
    b.vocab = ["<|unused|>"] * 24
    for i, name in NAMES.items():
        b.vocab[i] = name
    b.vocab[INVOKE] = "<|content_invoke_tool_json|>"
    b.first_special = 5
    b._init_turn_tokens()
    b.eng = scripted(tokens)
    b.drafter = None
    b.spec_k = 3
    b.cache_on, b.park_max, b.prefix_min, b.cache_budget = False, 0, 1, 0
    b.active_tokens, b.parked = [], []
    b.cache_hits = b.cache_parks = 0
    b.store_route_mode, b.foreign_from = "off", None     # what __init__ sets: the routing mode the block cache was made under
    b.last_spec = {"passes": 0, "drafted": 0, "accepted": 0}
    b._prepare_prompt = MethodType(lambda self, ids: (self.eng.logits(), 0, None, False), b)
    return b


def run(b, **req):
    body = {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.0, "max_tokens": 64, "seed": 1}
    body.update(req)
    return list(b.generate(K, body))


def split(events):
    """(kinds, reasoning, text, info): what a client would have seen. Pieces are text, as in
    kindi's generic path."""
    kinds = []                                    # the sections in order; a section streams as several pieces
    for k, _ in events:
        if k != "done" and (not kinds or kinds[-1] != k):
            kinds.append(k)
    reasoning = "".join(v for k, v in events if k == "reasoning")
    text = "".join(v for k, v in events if k == "text")
    return kinds, reasoning, text, next(v for k, v in events if k == "done")


class TurnProtocol(unittest.TestCase):
    def test_a_thinking_reply_is_split_and_ends_where_the_content_ends(self):
        """The model thinks, ends the thinking, answers, ends the message, and would go on
        (the script holds a further user turn): the reply ends at the content's end."""
        b = backend([THINK, 1, 2, END, MODEL, TEXT, 3, 4, END, 1, 2, 3, 4, 1])
        kinds, reasoning, text, info = split(run(b))
        self.assertEqual(kinds, ["reasoning", "text"])
        self.assertEqual(reasoning, "w1 w2")
        self.assertEqual(text, "w3 w4")
        self.assertEqual(info["reasoning"], "w1 w2")
        self.assertEqual(info["content"], "w3 w4")
        self.assertEqual(info["finish"], "stop", "the reply ran past the end of the message")
        self.assertEqual(info["usage"]["completion_tokens"], 8, "the token that ends a reply is not counted, as the sampling end token never was")
        self.assertEqual(b.active_tokens[-8:], [THINK, 1, 2, END, MODEL, TEXT, 3, 4],
                         "the engine must keep every token it was fed, sections included")

    def test_without_thinking_the_reply_is_text_only_and_reasoning_is_empty(self):
        b = backend([TEXT, 1, 2, END, 3])
        kinds, reasoning, text, info = split(run(b))
        self.assertEqual(kinds, ["text"])
        self.assertEqual(text, "w1 w2")
        self.assertEqual(info["reasoning"], "", "kindi's contract is a string, empty without thinking")
        self.assertNotIn("<|", info["content"])
        self.assertEqual(info["finish"], "stop")

    def test_text_before_any_section_marker_is_content(self):
        """A reply that starts without a marker (effort none may answer directly) is text."""
        b = backend([1, 2, 3])
        kinds, reasoning, text, info = split(run(b, max_tokens=3))
        self.assertEqual((kinds, reasoning, text), (["text"], "", "w1 w2 w3"))
        self.assertEqual(info["finish"], "length")

    def test_thinking_that_never_ends_returns_its_reasoning_and_no_content(self):
        b = backend([THINK, 1, 2, 3])
        kinds, reasoning, text, info = split(run(b, max_tokens=4))
        self.assertEqual(kinds, ["reasoning"])
        self.assertEqual((info["reasoning"], info["content"], info["finish"]), ("w1 w2 w3", "", "length"))

    def test_a_thinking_section_that_ends_and_then_the_budget_ends(self):
        b = backend([THINK, 1, END, MODEL, TEXT, 2])
        kinds, reasoning, text, info = split(run(b, max_tokens=3))
        self.assertEqual((kinds, reasoning, text), (["reasoning"], "w1", ""))
        self.assertEqual(info["finish"], "length")

    def test_the_sampling_end_token_still_ends_the_reply(self):
        b = backend([TEXT, 1, EOS, 2])
        kinds, reasoning, text, info = split(run(b))
        self.assertEqual((kinds, text, info["finish"]), (["text"], "w1", "stop"))

    def test_a_tool_call_section_is_parsed_into_openai_calls_and_ends_the_reply(self):
        """A reply that wants a tool is the invoke marker, the JSON call, its end: the reply ends
        there (the model would go on to a next message) and the client gets OpenAI-shaped calls.
        The JSON's text arrives as tool-call arguments, not as content."""
        b = backend([INVOKE, 11, 12, 13, 14, 15, 16, 17, END, MODEL, TEXT, 2, END])
        kinds, reasoning, text, info = split(run(b))
        self.assertEqual(kinds, [])
        self.assertEqual((reasoning, text), ("", ""))
        self.assertEqual(info["finish"], "tool_calls")
        self.assertEqual(len(info["tool_calls"]), 1)
        self.assertEqual(info["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertTrue(info["tool_calls"][0]["id"].startswith("call_"), "OpenAI clients need a call id")
        self.assertEqual(json.loads(info["tool_calls"][0]["function"]["arguments"]), {"city": "Paris"})
        self.assertEqual(b.active_tokens, [1, 2, 10, 11, 12, 13, 14, 15, 16, 17],
                         "the turn ends with the tool call's end; the role token and the answer are not fed")

    def test_the_callee_name_before_a_native_call_is_not_content(self):
        """The model writes the callee's name as the message header before the invoke marker."""
        b = backend([TEXT, 1, INVOKE, 11, 12, 13, 14, 15, 16, 17, END])
        _, _, _, info = split(run(b))
        self.assertEqual((info["content"], info["finish"]), ("", "tool_calls"))

    def test_a_tool_call_after_thinking_carries_the_reasoning(self):
        """Thinking then a tool call: the reasoning is returned with the calls, and the content
        section stays empty."""
        b = backend([THINK, 1, END, MODEL, INVOKE, 11, 12, 13, 14, 15, 16, 17, END])
        kinds, reasoning, text, info = split(run(b, max_tokens=14))
        self.assertEqual(kinds, ["reasoning"])
        self.assertEqual((text, info["content"]), ("", ""))
        self.assertEqual(info["reasoning"], "w1")
        self.assertEqual(len(info["tool_calls"]), 1)

    def test_a_tool_call_whose_json_never_completes_and_names_no_tool_comes_back_as_content(self):
        """A call whose JSON does not close before the token budget and has no callee header: no
        callee can be named, so no (broken, empty-name) call is emitted; the section's raw text is
        the content (changed from a call with the partial text as arguments: clients crashed on
        calls without a name)."""
        b = backend([THINK, 1, END, MODEL, INVOKE, 3, 4, 5])
        kinds, reasoning, text, info = split(run(b, max_tokens=7))
        self.assertEqual(kinds, ["reasoning", "text"])
        self.assertEqual(info["tool_calls"], [])
        self.assertTrue(info["content"].startswith("w3 w4"), info["content"])
        self.assertEqual(info["finish"], "length")

    def test_the_markers_are_read_from_the_vocabulary(self):
        b = object.__new__(Inkling2Backend)
        b.vocab = ["a", "<|content_text|>", "b", "<|end_message|>", "<|content_thinking|>",
                   "<|content_invoke_tool_json|>"]
        b.first_special = 0
        b._init_turn_tokens()
        self.assertEqual(b.turn_tokens, {"thinking": 4, "text": 1, "end": 3, "invoke": 5})


class ThinkingSwitch(unittest.TestCase):
    def test_the_default_effort_is_the_template_s_none_and_a_given_effort_is_passed_through(self):
        """kindi's default: ``enable_thinking`` False. For this model that is the template's
        effort ``none`` (``Thinking effort level: 0``), its shortest thinking; on, the template's
        own default, 0.9. (The model thinks at every effort; which is why ``none`` is a level
        and not an absence.)"""
        self.assertIn("Thinking effort level: 0<|end_message|>", render([{"role": "user", "content": "x"}]))
        self.assertIn("Thinking effort level: 0.9<|end_message|>",
                      render([{"role": "user", "content": "x"}], reasoning_effort="0.9"))
        self.assertIn("Thinking effort level: 0.5<|end_message|>",
                      render([{"role": "user", "content": "x"}], reasoning_effort="0.5"))

    def test_an_assistant_turn_with_its_reasoning_is_rendered_as_the_template_renders_it(self):
        """The model's own template: the thinking and the content are two sections, each opened
        by the role token. That is the sequence the model generated, so a follow-up that sends
        the reasoning back continues the engine's state token for token."""
        text = render([{"role": "user", "content": "Q"},
                       {"role": "assistant", "reasoning_content": "R", "content": "A"},
                       {"role": "user", "content": "B"}])
        want = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                "<|message_user|><|content_text|>Q<|end_message|>"
                "<|message_model|><|content_thinking|>R<|end_message|>"
                "<|message_model|><|content_text|>A<|end_message|><|content_model_end_sampling|>"
                "<|message_user|><|content_text|>B<|end_message|>"
                "<|message_model|>")
        self.assertEqual(text, want)

    def test_an_assistant_turn_without_reasoning_is_rendered_as_before(self):
        text = render([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}])
        # the template closes every assistant message with <|content_model_end_sampling|>
        self.assertIn("<|message_model|><|content_text|>A<|end_message|><|content_model_end_sampling|><|message_model|>", text)
        self.assertNotIn("<|content_thinking|>", text)

    def test_a_request_turns_thinking_on_with_enable_thinking_or_an_effort(self):
        """What ``generate`` renders follows the request: off by default, on with
        ``enable_thinking``, at the given effort with ``reasoning_effort`` (which wins)."""
        seen = []

        def record(messages, reasoning_effort=None, tools=None, **kw):
            seen.append(reasoning_effort)
            return "<|message_user|><|content_text|>hi<|end_message|><|message_model|>"
        import kindi.inkling2p.gen as G
        real = G.render
        G.render = record
        try:
            run(backend([TEXT, 10, END]))
            run(backend([TEXT, 10, END]), enable_thinking=True)
            run(backend([TEXT, 10, END]), chat_template_kwargs={"enable_thinking": True})
            run(backend([TEXT, 10, END]), reasoning_effort="low")
            run(backend([TEXT, 10, END]), enable_thinking=False, reasoning_effort="low")
            run(backend([TEXT, 10, END]), reasoning_effort="none", enable_thinking=True)
        finally:
            G.render = real
        self.assertEqual(seen, ["none", "0.9", "0.9", "low", "low", "none"])


if __name__ == "__main__":
    unittest.main()
