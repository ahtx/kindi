"""A native tool call whose JSON is cut off or malformed is text, never a call with invented arguments (CPU, scripted
engine through the real ``generate``)."""
import json
import unittest

from tests.inkling2p import test_inkling2_xml_tool_calls as X
from tests.inkling2p.test_inkling2_turn import TEXT, END, INVOKE, run, split

TOOLS = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object"}}}]


def reply(body, end=True, before=b"write_file", max_tokens=None):
    b = X.be([TEXT, 42, INVOKE, 43] + ([END] if end else []))
    pieces = dict(X.Words.PIECES)
    pieces.update({42: before, 43: body})
    b.tok = type("W", (X.Words,), {"PIECES": pieces})()
    return split(run(b, tools=TOOLS, max_tokens=max_tokens or (16 if end else 4)))


class BrokenNativeCalls(unittest.TestCase):
    CUT = b'{"name":"write_file","args":{"path":"/a","content":"hel'

    def test_a_call_cut_by_the_token_limit_is_text_with_finish_length(self):
        _, _, text, info = reply(self.CUT, end=False)
        self.assertEqual(info["tool_calls"], [])
        self.assertEqual(info["finish"], "length")
        self.assertIn(self.CUT.decode(), info["content"])
        self.assertEqual(text, info["content"], "the streamed text differs from the final content")

    def test_malformed_bodies_are_text(self):
        for body in (self.CUT, b'{"path": /a}', b'[1, 2]', b'"write_file"', b'{"name":"write_file","args":"/a"}',
                     b'{"name":"write_file","args":[1]}'):
            with self.subTest(body):
                _, _, text, info = reply(body)
                self.assertEqual((info["tool_calls"], info["finish"]), ([], "stop"))
                self.assertIn(body.decode(), info["content"])
                self.assertEqual(text, info["content"])

    def test_text_streamed_before_a_broken_call_is_kept(self):
        _, _, text, info = reply(self.CUT, before=b"I will save it now. write_file")
        self.assertTrue(info["content"].startswith("I will save it now."), info["content"])
        self.assertIn(self.CUT.decode(), text)
        self.assertEqual(text, info["content"])

    def test_complete_calls_still_work(self):
        for body, want in ((b'{"name":"write_file","args":{"path":"/a"}}', {"path": "/a"}), (b'{"path":"/a"}', {"path": "/a"}),
                           (b'{"name":{"path":"/a"}}', {"path": "/a"}), (b'{}', {}), (b'{"name":"write_file"}', {}),
                           (b'{"name":"write_file","args":{}}', {}), (b'{"name":"write_file","args":null}', {}),
                           (b'{"name":"write_file","args":"{\\"path\\": \\"/a\\"}"}', {"path": "/a"})):
            with self.subTest(body):
                _, _, text, info = reply(body)
                self.assertEqual((info["finish"], info["content"], text), ("tool_calls", "", ""))
                (call,) = info["tool_calls"]
                self.assertEqual(call["function"]["name"], "write_file")
                self.assertEqual(json.loads(call["function"]["arguments"]), want)


if __name__ == "__main__":
    unittest.main()
