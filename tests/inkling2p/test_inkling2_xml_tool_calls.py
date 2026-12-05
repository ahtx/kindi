"""The Inkling-2 backend returns Qwen-style ``<tool_call>`` XML written in the text section as OpenAI
tool_calls (CPU, scripted engine through the real ``generate``; the server's SSE shaping is run on the
events it yields)."""
import json
import unittest

import numpy as np

from tests.inkling2p import test_inkling2_turn as T
from tests.inkling2p.test_inkling2_turn import TEXT, END, THINK, MODEL, EOS, backend, run, split

SKILL = {"type": "function", "function": {"name": "Skill", "parameters": {"type": "object", "properties": {
    "name": {"type": "string"}, "count": {"type": "integer"}, "opts": {"type": "object"}}}}}
TOOLS = [SKILL]


class Words(T.Tok):
    """tokens 30.. are fixed byte strings"""
    PIECES = {30: b"Let me check. ", 31: b"<tool_call>\n<function=skill>\n", 32: b"<parameter=name>\nauthentik\n</parameter>\n",
              33: b"</function>\n</tool_call>", 34: b" trailing words", 35: b"<", 36: b"tool", 37: b"_call>\n",
              38: b"<parameter=count>\n3\n</parameter>\n<parameter=opts>\n{\"a\": true}\n</parameter>\n",
              39: b"a < b", 40: b"\n", 41: b"<tool_call>\n<function=Skill>\n"}

    def decode_bytes(self, token):
        return self.PIECES.get(token) or super().decode_bytes(token)


def be(tokens):
    b = backend(tokens)
    b.tok = Words()
    b.first_special = 50                          # the role token (MODEL) is not scripted here
    b.vocab = b.vocab + ["<|unused|>"] * 40
    eng = b.eng

    def logits():                                 # the scripted engine's head is 24 wide: widen it for these ids
        nxt = tokens[eng.i] if eng.i < len(tokens) else EOS
        eng.i += 1
        out = np.full(64, -1.0, np.float32)
        out[nxt] = 1.0
        return out
    eng.logits = logits
    return b


class XmlToolCalls(unittest.TestCase):
    def call(self, tokens, tools=TOOLS, **kw):
        return split(run(be(tokens), tools=tools, **kw))

    def test_xml_call_becomes_tool_call_with_declared_name_and_text_before(self):
        kinds, _, text, info = self.call([TEXT, 30, 31, 32, 33, END])
        self.assertEqual(info["finish"], "tool_calls")
        self.assertEqual(info["content"], "Let me check.")
        (tc,) = info["tool_calls"]
        self.assertEqual(tc["function"]["name"], "Skill")        # model wrote `skill`
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"name": "authentik"})
        self.assertTrue(tc["id"].startswith("call_"))
        self.assertNotIn("<tool_call", text)

    def test_json_params_decoded_strings_kept(self):
        _, _, _, info = self.call([TEXT, 41, 38, 33, END])
        self.assertEqual(json.loads(info["tool_calls"][0]["function"]["arguments"]),
                         {"count": 3, "opts": {"a": True}})

    def test_multiple_calls_and_native_together(self):
        _, _, _, info = self.call([TEXT, 31, 32, 33, 40, 41, 38, 33, END])
        self.assertEqual([c["function"]["name"] for c in info["tool_calls"]], ["Skill", "Skill"])
        b = be([TEXT, 31, 32, 33, END, T.INVOKE, 11, 12, 13, 14, 15, 16, 17, END])
        # reply ends at the first END; the native section after it is a later message and is not read
        self.assertEqual(len(split(run(b, tools=TOOLS))[3]["tool_calls"]), 1)

    def test_generation_stops_after_the_call(self):
        b = be([TEXT, 31, 32, 33, 34, 34, 34, END])
        _, _, _, info = split(run(b, tools=TOOLS))
        self.assertEqual(info["usage"]["completion_tokens"], 4)   # TEXT marker + the three call pieces; the trailing words are not generated
        self.assertEqual(len(info["tool_calls"]), 1)

    def test_split_tag_tokens_and_non_tool_lt_text(self):
        _, _, _, info = self.call([TEXT, 30, 35, 36, 37, 32, 33, END])      # "<" "tool" "_call>" across tokens
        self.assertEqual(len(info["tool_calls"]), 0)                        # no <function=...> inside: not a call
        _, _, text, info = self.call([TEXT, 39, END])
        self.assertEqual((text, info["tool_calls"], info["finish"]), ("a < b", [], "stop"))

    def test_without_declared_tools_text_is_untouched(self):
        _, _, text, info = self.call([TEXT, 31, 32, 33, END], tools=None)
        self.assertIn("<tool_call>", text)
        self.assertEqual(info["tool_calls"], [])

    def test_call_inside_reasoning_is_left_alone(self):
        _, reasoning, text, info = self.call([THINK, 31, 32, 33, END, TEXT, 30, END])
        self.assertIn("<tool_call>", reasoning)
        self.assertEqual(info["tool_calls"], [])
        self.assertEqual(text, "Let me check.")


if __name__ == "__main__":
    unittest.main()
