"""OLMo 3 tool calls (<function_calls>name(key=value)</function_calls>) and thinking split (scn-7, scn-8).

Run: python -m unittest tests.test_ai2_tools
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from kindi import olmo_chat  # noqa: E402
from test_ai2_chat_template import VOCAB, make_template_gguf  # noqa: E402

TC = chr(60) + "/think" + chr(62)      # the closing tag of the Think reply


def fc(body):
    return "<function_calls>" + body + "</function_calls>"


class TestOLMoCalls(unittest.TestCase):

    def test_single_call(self):
        calls = olmo_chat.extract_calls(fc('get_weather(city="Paris")'))
        self.assertEqual(calls, [{"name": "get_weather", "arguments": {"city": "Paris"}}])

    def test_two_calls_on_lines(self):
        calls = olmo_chat.extract_calls(fc('get_weather(city="Paris", units="c")\nsearch(query="olmo 3")'))
        self.assertEqual([c["name"] for c in calls], ["get_weather", "search"])
        self.assertEqual(calls[0]["arguments"], {"city": "Paris", "units": "c"})
        self.assertEqual(calls[1]["arguments"], {"query": "olmo 3"})

    def test_values_with_commas_parens_and_types(self):
        calls = olmo_chat.extract_calls(fc('search(query="a (b), c", limit=3, flag=true)'))
        self.assertEqual(calls[0]["arguments"], {"query": "a (b), c", "limit": 3, "flag": True})

    def test_nested_object_value(self):
        calls = olmo_chat.extract_calls(fc('filters(x={"a": 1, "b": [2, 3]})'))
        self.assertEqual(calls[0]["arguments"], {"x": {"a": 1, "b": [2, 3]}})

    def test_text_before_and_after_is_ignored(self):
        text = "Let me check." + fc('ping(host="x")') + "Then I will answer."
        self.assertEqual(olmo_chat.extract_calls(text), [{"name": "ping", "arguments": {"host": "x"}}])

    def test_unclosed_block_gives_no_calls(self):
        self.assertEqual(olmo_chat.extract_calls("text <function_calls>get_weather(city=\"Par"), [])

    def test_malformed_call_skipped(self):
        calls = olmo_chat.extract_calls(fc("not a call\nget_weather(city=\"Paris\")"))
        self.assertEqual([c["name"] for c in calls], ["get_weather"])

    def test_no_calls(self):
        self.assertEqual(olmo_chat.extract_calls("just an answer"), [])

    def test_split_think(self):
        r, a = olmo_chat.split_think("reasoning here" + TC + "\nThe answer.")
        self.assertEqual(r, "reasoning here")
        self.assertEqual(a, "The answer.")

    def test_split_think_not_closed(self):
        r, a = olmo_chat.split_think("still thinking")
        self.assertEqual((r, a), ("still thinking", ""))

    def test_rendered_template_call_round_trips(self):
        from test_ai2_chat_template import CASES, make_template_gguf
        from kindi.lightning_chat import render
        import tempfile
        tmp = tempfile.mkdtemp()
        p = make_template_gguf(tmp, "instruct")
        msgs, tools = CASES["tool_round"]
        out = render(p, msgs, tools=tools, enable_thinking=False, add_generation_prompt=True, special=True)
        # the assistant turn rendered from the tool call: what the model is trained to write back
        a = out.rindex("<function_calls>")          # the last block: the assistant turn (the system prompt has an example)
        frag = out[a:out.index("</function_calls>", a) + len("</function_calls>")]
        self.assertEqual(olmo_chat.extract_calls(frag),
                         [{"name": "get_weather", "arguments": {"city": "Paris"}}])


class TestOLMoNativeCalls(unittest.TestCase):
    """scn-7: the olmo3 native_calls translator turns <function_calls>... into the <tool_call>{json}</tool_call> form"""

    def _tools(self):
        from kindi import native_calls
        return [{"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {}}}},
                {"type": "function", "function": {"name": "search", "description": "s", "parameters": {"type": "object", "properties": {}}}}]

    def _feed(self, nc, text, step=3):
        out = ""
        for i in range(0, len(text), step):
            for j in range(i, min(i + step, len(text))):
                pass
            out += nc(-1, text[i:i + step]) if False else ""
        return out

    def test_detect_olmo3(self):
        from kindi import native_calls
        tmp = tempfile.mkdtemp()
        for name, want in (("instruct", "olmo3"), ("think", "olmo3")):
            p = make_template_gguf(tmp, name)
            from kindi.gguf import GGUF
            self.assertEqual(native_calls.detect(GGUF(p).kv.get("tokenizer.chat_template"), VOCAB), want)

    def test_translate_single_call(self):
        from kindi import native_calls, olmo_chat, nanbeige_gen
        nc = native_calls.NativeCalls()
        nc.begin("olmo3", self._tools())
        text = "Let me check." + fc('get_weather(city="Paris")') + " done."
        out = "".join(nc(t, ch) for t, ch in enumerate([text[i:i + 2] for i in range(0, len(text), 2)]))
        self.assertIn("Let me check.", out)
        self.assertIn(" done.", out)
        self.assertEqual(out.count("<tool_call>"), 1)
        tail = out[out.index("<tool_call>"):out.index("</tool_call>") + len("</tool_call>")]
        calls = nanbeige_gen.parse_calls(tail.lstrip("\n"), self._tools())
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris"})

    def test_translate_two_calls_in_one_block(self):
        from kindi import native_calls
        nc = native_calls.NativeCalls()
        nc.begin("olmo3", self._tools())
        text = fc('get_weather(city="Paris")\nsearch(query="olmo 3")')
        out = "".join(nc(t, ch) for t, ch in enumerate([text[i:i + 3] for i in range(0, len(text), 3)]))
        self.assertEqual(out.count("<tool_call>"), 2)
        self.assertIn('"name": "search"', out)

    def test_unknown_tool_stays_text(self):
        from kindi import native_calls
        nc = native_calls.NativeCalls()
        nc.begin("olmo3", self._tools())
        text = fc('not_offered(x=1)')
        out = "".join(nc(t, ch) for t, ch in enumerate(text))
        self.assertNotIn("<tool_call>", out)
        self.assertIn("not_offered(x=1)", out)

    def test_unclosed_block_is_buffered(self):
        from kindi import native_calls
        nc = native_calls.NativeCalls()
        nc.begin("olmo3", self._tools())
        out = "".join(nc(t, ch) for t, ch in enumerate(["answer ", "<function_calls>get_weather(ci"]))
        self.assertEqual(out, "answer ")          # the call text is not echoed as visible text


    def test_think_prompt_opens_thinking(self):
        from kindi.lightning_chat import render
        from kindi.lightning_gen import THINK_OPEN
        tmp = tempfile.mkdtemp()
        msgs = [{"role": "user", "content": "Say hello."}]
        think = render(make_template_gguf(tmp, "think"), msgs, tools=None, enable_thinking=False,
                       add_generation_prompt=True, special=True)
        instruct = render(make_template_gguf(tmp, "instruct"), msgs, tools=None, enable_thinking=False,
                          add_generation_prompt=True, special=True)
        from kindi.lightning_gen import prompt_thinks
        self.assertTrue(prompt_thinks(think))
        self.assertFalse(prompt_thinks(instruct))


if __name__ == "__main__":
    unittest.main()
