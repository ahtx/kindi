"""A native tool call's JSON is not always {"name": N, "args": {...}}: the model also writes {"name": {args}} and a
bare {args}, and then the callee is only the header word written before the invoke marker. CPU, scripted engine."""
import json
import unittest

from tests.inkling2p import test_inkling2_turn as T
from tests.inkling2p.test_inkling2_turn import TEXT, END, INVOKE, backend, run, split
from tests.inkling2p.test_inkling2_xml_tool_calls import be, Words

BASH = {"type": "function", "function": {"name": "Bash", "parameters": {"type": "object"}}}


class Shapes(Words):
    PIECES = {**Words.PIECES,
        41: b"bash", 42: b'{"name": {"command": "ls", "i": "x"}}', 43: b'{"command": "cat", "i": "y"}',
        44: b'{"name":"BASH","args":{"command":"pwd"}}', 45: b'{"name":"zzz","args":{"a":1}}',
        46: b'{"name":"","args":{"a":2}}', 47: b'not json', 48: b'{"name":"Bash","args":[1]}', 49: b'{"x": 1, "name": 5}'}


def call(tokens, tools=(BASH,)):
    b = be(tokens)
    b.tok = Shapes()
    return split(run(b, tools=list(tools)))


class NativeCallShapes(unittest.TestCase):
    def one(self, info):
        (tc,) = info["tool_calls"]
        self.assertIsInstance(tc["function"]["name"], str)
        args = json.loads(tc["function"]["arguments"])
        self.assertIsInstance(args, dict)
        return tc["function"]["name"], args

    def test_a_name_that_is_the_arguments_object(self):
        _, _, text, info = call([TEXT, 41, INVOKE, 42, END])
        self.assertEqual(self.one(info), ("Bash", {"command": "ls", "i": "x"}))
        self.assertEqual((info["finish"], info["content"]), ("tool_calls", ""))

    def test_arguments_only_body_takes_the_header_word_as_the_name(self):
        _, _, _, info = call([TEXT, 41, INVOKE, 43, END])
        self.assertEqual(self.one(info), ("Bash", {"command": "cat", "i": "y"}))

    def test_the_normal_form_is_unchanged_and_matches_the_declared_spelling(self):
        _, _, _, info = call([TEXT, 41, INVOKE, 44, END])
        self.assertEqual(self.one(info), ("Bash", {"command": "pwd"}))

    def test_header_only_fallback_for_an_empty_name(self):
        _, _, _, info = call([TEXT, 41, INVOKE, 46, END])
        self.assertEqual(self.one(info), ("Bash", {"a": 2}))

    def test_an_undeclared_name_is_kept_as_written(self):
        _, _, _, info = call([TEXT, 41, INVOKE, 45, END])
        self.assertEqual(self.one(info), ("zzz", {"a": 1}))

    def test_no_usable_name_gives_the_raw_text_as_content_not_a_broken_call(self):
        for body, want in ((47, "not json"), (43, None)):
            _, _, text, info = call([INVOKE, body, END])      # no header word
            self.assertEqual(info["tool_calls"], [])
            self.assertEqual(info["finish"], "stop")
            self.assertEqual(info["content"], text)
            self.assertIn(want or "command", info["content"])

    def test_arguments_are_always_an_object(self):
        _, _, _, info = call([TEXT, 41, INVOKE, 48, END])      # args is a list: text, not a call with its arguments dropped
        self.assertEqual(info["tool_calls"], [])
        self.assertIn('"args":[1]', info["content"])
        _, _, _, info = call([TEXT, 41, INVOKE, 49, END])      # name is a number
        self.assertEqual(self.one(info), ("Bash", {"x": 1}))


if __name__ == "__main__":
    unittest.main()
