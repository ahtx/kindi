"""The Inkling-2 backend streams: reasoning and text deltas arrive from the real ``generate`` (and
``generate_batch``) while tokens are decoded, before ``done`` (CPU, scripted engine)."""
import json
import unittest
from types import MethodType

import numpy as np

from tests.inkling2p import test_inkling2_turn as T
from tests.inkling2p.test_inkling2_turn import TEXT, END, THINK, EOS, INVOKE, K, run, split
from tests.inkling2p.test_inkling2_xml_tool_calls import be, Words, TOOLS


class U(Words):
    """multi-byte characters split across tokens, and plain words"""
    PIECES = dict(Words.PIECES)
    PIECES.update({20: b"Hello ", 21: b"world", 22: b"caf", 23: b"\xc3", 24: b"\xa9 ok", 25: b"\xe2\x82",
                   26: b"\xac!", 27: b" and more ", 28: b"get_", 29: b"weather"})


def ub(tokens):
    b = be(tokens)
    b.tok = U()
    return b


def events(tokens, **kw):
    return run(ub(tokens), **kw)


def deltas(ev, kind):
    return [v for k, v in ev if k == kind]


class Streaming(unittest.TestCase):
    def test_text_arrives_in_several_deltas_before_done(self):
        ev = events([TEXT, 20, 27, 21, 27, 21, END])
        self.assertEqual(ev[-1][0], "done")
        d = deltas(ev, "text")
        self.assertGreater(len(d), 1, d)
        _, _, text, info = split(ev)
        self.assertEqual(text, info["content"])
        self.assertEqual(text, "Hello  and more world and more world")

    def test_reasoning_streams_separately_and_before_the_text(self):
        ev = events([THINK, 20, 27, 21, END, TEXT, 20, 27, 21, END])
        kinds = [k for k, _ in ev]
        self.assertEqual(kinds[-1], "done")
        self.assertGreater(len(deltas(ev, "reasoning")), 1)
        self.assertGreater(len(deltas(ev, "text")), 1)
        self.assertLess(max(i for i, k in enumerate(kinds) if k == "reasoning"),
                        min(i for i, k in enumerate(kinds) if k == "text"))
        _, r, t, info = split(ev)
        self.assertEqual((r, t), (info["reasoning"], info["content"]))

    def test_multibyte_characters_split_across_tokens_stay_whole(self):
        ev = events([TEXT, 22, 23, 24, 27, 25, 26, 27, 21, END])
        for d in deltas(ev, "text"):
            self.assertNotIn("�", d)
        _, _, text, info = split(ev)
        self.assertEqual(text, "café ok and more €! and more world")
        self.assertEqual(text, info["content"])

    def test_xml_call_markup_never_streams_and_text_before_it_does(self):
        for tokens in ([TEXT, 20, 27, 21, 30, 31, 32, 33, END],
                       [TEXT, 20, 27, 21, 35, 36, 37, 41, 32, 33, END]):      # "<" "tool" "_call>" split
            ev = events(tokens, tools=TOOLS)
            _, _, text, info = split(ev)
            self.assertNotIn("<", text)
            self.assertNotIn("tool", text)
            self.assertTrue(info["tool_calls"])
            self.assertEqual(text, info["content"])
            self.assertGreater(len(deltas(ev, "text")), 1)

    def test_a_held_partial_tag_is_flushed_when_it_is_not_a_call(self):
        ev = events([TEXT, 20, 39, 27, 35, 36, END], tools=TOOLS)
        _, _, text, info = split(ev)
        self.assertEqual(text, info["content"])
        self.assertEqual(text, "Hello a < b and more <tool")
        self.assertGreater(len(deltas(ev, "text")), 1)

    def test_the_native_header_and_json_never_stream(self):
        ev = events([TEXT, 28, 29, INVOKE, 11, 12, 13, 14, 15, 16, 17, END], tools=[
            {"type": "function", "function": {"name": "get_weather", "parameters": {}}}])
        _, _, text, info = split(ev)
        self.assertEqual((text, info["content"], info["finish"]), ("", "", "tool_calls"))
        self.assertEqual(deltas(ev, "reasoning"), [])

    def test_text_before_a_native_call_name_that_is_not_a_header_still_streams(self):
        ev = events([TEXT, 20, 27, 21, END], tools=[
            {"type": "function", "function": {"name": "get_weather", "parameters": {}}}])
        self.assertGreater(len(deltas(ev, "text")), 1)

    def test_done_info_is_unchanged(self):
        _, _, _, info = split(events([TEXT, 20, 27, 21, END]))
        self.assertEqual(info["usage"]["completion_tokens"], 4)
        self.assertEqual(info["finish"], "stop")
        self.assertEqual(info["content"], "Hello  and more world")

    def test_speculative_rows_stream_as_they_are_accepted(self):
        b = ub([TEXT, 20, 27, 21, 27, 21, END])
        b.spec_k = 3

        class Drafter:
            position = 0
            class config:
                block_size = 4
            max_context = 100
            def snapshot(self): return 0
            def restore(self, c): pass
            def reset(self): pass
            def propose(self, tok, k):
                class P: tokens = [20, 27, 21][:k]
                return P
        b.drafter = Drafter()
        # scripted verify: the three drafted tokens are what the script says comes next
        script = [TEXT, 20, 27, 21, 27, 21, END]
        eng = b.eng
        eng.dspark_taps = np.zeros((1, 2))
        eng.logits_buf = np.zeros(64, np.float32)

        class Txn:
            def __init__(self, anchor, draft):
                i = script.index(anchor, 0) if anchor == TEXT else eng.pos
                self.logits = np.full((len(draft) + 1, 60), -1.0, np.float32)
                for r in range(len(draft) + 1):
                    nxt = script[eng.pos + 1 + r] if eng.pos + 1 + r < len(script) else EOS
                    self.logits[r, nxt] = 1.0
                self._tap_checkpoints = {i: np.zeros((1, 2)) for i in range(0, 10)}
        eng.pos = 0

        def verify_draft(anchor, draft):
            return Txn(anchor, draft)

        def commit_verify(txn, n):
            eng.pos += n
            eng.logits_buf = np.full(64, -1.0, np.float32)
            nxt = script[eng.pos] if eng.pos < len(script) else EOS
            eng.logits_buf[nxt] = 1.0
        eng.verify_draft, eng.commit_verify = verify_draft, commit_verify
        eng.xp = np
        b._dspark_ingest = lambda taps: None
        b._prepare_prompt = MethodType(lambda self, ids: (np.eye(64, dtype=np.float32)[TEXT], 0, [np.zeros((1, 2))] * 2, True), b)
        b.drafter.position = 0
        calls = []
        eng.verify_draft = lambda a, d: calls.append(1) or verify_draft(a, d)
        ev = run(b)
        self.assertTrue(calls, "the speculative path was not taken")
        _, _, text, info = split(ev)
        self.assertEqual(text, info["content"])
        self.assertEqual(text, "Hello  and more world and more world")
        self.assertGreater(len(deltas(ev, "text")), 1)

    def test_batch_streams_each_request_before_its_done(self):
        scripts = {0: [20, 27, 21, 27, 21], 1: [22, 23, 24, 27, 21]}
        b = ub([])
        eng = b.eng
        b.batch_slots = 2
        eng.bpos_dev, eng.gpos = {}, 0
        eng.copy_slot = lambda dst, src: None
        step = {"i": 0}
        b._prepare_prompt = MethodType(lambda self, ids: (np.zeros(64, np.float32), 0, None, False), b)

        def logits_for(i):
            out = np.full((2, 64), -1.0, np.float32)
            for slot in (0, 1):
                s = [TEXT] + scripts[slot] + [END]
                out[slot, s[i] if i < len(s) else EOS] = 1.0
            return out
        first = logits_for(0)
        b._prepare_prompt = MethodType(lambda self, ids: (first[len(ids) % 2 if False else 0], 0, None, False), b)
        order = []

        def replay_batch(toks, positions, slots):
            step["i"] += 1
            return logits_for(step["i"])
        eng.replay_batch = replay_batch
        reqs = [{"messages": [{"role": "user", "content": "a"}], "temperature": 0.0, "max_tokens": 32},
                {"messages": [{"role": "user", "content": "bb"}], "temperature": 0.0, "max_tokens": 32}]
        ev = list(b.generate_batch(K, reqs))
        for req in reqs:
            mine = [(k, v) for r, k, v in ev if r is req]
            self.assertEqual(mine[-1][0], "done")
            self.assertGreater(len([1 for k, _ in mine if k == "text"]), 1, mine)
            text = "".join(v for k, v in mine if k == "text")
            self.assertEqual(text, mine[-1][1]["content"])
        self.assertNotEqual([v for r, k, v in ev if r is reqs[1] and k == "text"][0], "")


if __name__ == "__main__":
    unittest.main()
