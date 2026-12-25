"""A native tool call streams while the model writes it (CPU, scripted engine through ``generate`` and the server's SSE).

A client that times a silent stream out (omp: 5 minutes; empty deltas and SSE comments do not count) used to abandon
every call that takes longer than that to write, and to ask for it again, forever."""
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from starlette.testclient import TestClient

from kindi import server
from tests.inkling2p import test_inkling2_xml_tool_calls as X
from tests.inkling2p.test_inkling2_turn import TEXT, END, INVOKE, K, run
from tests.inkling2p.test_inkling2_error_recovery import backend as eng_backend, kindi

TOOLS = [{"type": "function", "function": {"name": "Write_File", "parameters": {"type": "object"}}}]


def be(pieces, end=True, header=b"write_file"):
    ids = list(range(42, 42 + len(pieces)))
    b = X.be([TEXT, 41, INVOKE] + ids + ([END] if end else []))
    table = {**X.Words.PIECES, 41: header, **dict(zip(ids, pieces))}
    b.tok = type("W", (X.Words,), {"PIECES": table})()
    return b


def cut(body, n=4):
    return [body[i:i + n] for i in range(0, len(body), n)] if len(body) <= 21 * n else cut(body, n + 1)


def stream(body, end=True, tools=TOOLS, header=b"write_file"):
    pieces = cut(body)
    b = be(pieces, end, header)
    ev = run(b, tools=tools, _stream_tool_deltas=True, max_tokens=64 if end else len(pieces) + 3)
    return [v for k, v in ev if k == "tool_call"], "".join(v for k, v in ev if k == "text"), ev[-1][1]


def joined(deltas):
    return "".join(d["function"].get("arguments", "") for d in deltas)


NESTED = '{"path":"/a","content":"b } \\" { \\\\","n":{"x":[1,{"y":2}]},"é":"€"}'.encode()


class ToolDeltas(unittest.TestCase):
    def check(self, body, args, name="Write_File"):
        deltas, text, info = stream(body)
        self.assertGreater(len(deltas), 3, "the arguments did not stream")
        self.assertEqual((deltas[0]["index"], deltas[0]["type"], deltas[0]["function"]["name"]), (0, "function", name))
        self.assertTrue(all("id" not in d and "name" not in d["function"] for d in deltas[1:]))
        self.assertEqual(json.loads(joined(deltas)), args)
        (call,) = info["tool_calls"]
        self.assertEqual((call["id"], call["function"]["name"]), (deltas[0]["id"], name))
        self.assertEqual(call["function"]["arguments"], joined(deltas))
        self.assertEqual((info["finish"], info["streamed_calls"], text), ("tool_calls", 1, ""))

    def test_every_shape_the_model_writes_streams_its_arguments(self):
        want = json.loads(NESTED)
        for body in (b'{"name":"write_file","args":' + NESTED + b'}', b' { "name" : "WRITE_FILE" , "args" : ' + NESTED + b' } ',
                     b'{"name":' + NESTED + b'}', b'{"args":' + NESTED + b'}', NESTED):
            with self.subTest(body[:30]):
                self.check(body, want)

    def test_same_call_as_without_streaming(self):
        body = b'{"name":"write_file","args":' + NESTED + b'}'
        ev = run(be(cut(body)), tools=TOOLS)
        self.assertEqual({k for k, _ in ev}, {"done"}, "tool deltas went out although nobody asked for them")
        (plain,), (streamed,) = ev[-1][1]["tool_calls"], stream(body)[2]["tool_calls"]
        self.assertEqual(plain["function"]["name"], streamed["function"]["name"])
        self.assertEqual(json.loads(plain["function"]["arguments"]), json.loads(streamed["function"]["arguments"]))

    def test_a_streamed_call_that_breaks_ends_with_length(self):
        """finish_reason "tool_calls" or "stop" would make a client run the half it has"""
        for body, end in ((b'{"name":"write_file","args":{"path":"/a","content":"hel', False),
                          (b'{"name":"write_file","args":{"path":"/a","content":"hel', True),
                          (b'{"name":"write_file","args":{"path": /a }}', True),
                          (b'{"name":"write_file","args":{"path":"/a"},"args":{"path":"/b"}}', True),
                          (b'{"path":"/a","name":"other_tool"}', True)):
            with self.subTest(body=body, end=end):
                deltas, text, info = stream(body, end)
                self.assertTrue(deltas)
                self.assertEqual((info["finish"], info["tool_calls"], text), ("length", [], ""))

    def test_nothing_streams_until_the_callee_is_known(self):
        for body, header in ((b'{"name":"mystery","args":{"a":1}}', b"write_file"), (b'{"a":1,"b":2}', b"mystery"),
                             (b'{"name":"write_file","args":[1,2,3]}', b"write_file"), (b"not json at all", b"write_file")):
            with self.subTest(body):
                deltas, _, info = stream(body, header=header)
                self.assertEqual((deltas, info.get("streamed_calls", 0)), ([], 0))

    def test_batched_requests_stream_their_calls(self):
        body = b'{"name":"write_file","args":{"path":"/a"}}'
        pieces = cut(body)
        script = [TEXT, 41, INVOKE] + list(range(42, 42 + len(pieces))) + [END]
        b = eng_backend(2)
        table = {**X.Words.PIECES, 41: b"write_file", **dict(zip(range(42, 90), pieces))}
        src = X.be(script)
        b.tok = type("W", (X.Words,), {"PIECES": table})()
        b.vocab, b.turn_tokens, b.first_special = src.vocab, src.turn_tokens, src.first_special
        b.cache_on, b.at = False, {}

        def pick(logits, t, p, k, rng, m):                # each request walks the script on its own
            i = b.at[id(rng)] = b.at.get(id(rng), -1) + 1
            return script[i]
        b._pick = pick
        req = {"messages": [], "temperature": 0, "max_tokens": 64, "tools": TOOLS, "_stream_tool_deltas": True}
        reqs = [dict(req), dict(req)]
        ev = list(b.generate_batch(kindi(), reqs))
        for r in reqs:
            mine = [(k, v) for q, k, v in ev if q is r]
            self.assertEqual(json.loads(joined([v for k, v in mine if k == "tool_call"])), {"path": "/a"})
            self.assertEqual(mine[-1][1]["finish"], "tool_calls")


class Stub:
    """the server's engine object, generating with the real Inkling backend"""
    variant, ctx, cp, tok, turn, slot, slot_views = "inkling2", 8192, None, None, None, None, None
    yields, runner, last_spec = 0, None, {}
    eng = SimpleNamespace(ctx=8192, lora_hash=None)

    def __init__(self, cfg, log=print):
        self.cfg, self.lock, self.busy, self.stats = cfg, threading.Lock(), {"active": False}, dict(K.stats)
        self.nanbeige = self.backend

    def log(self, *a, **k): pass
    def acquire(self, req): return self
    def release(self, view): pass
    def after_turn(self, locked=False): pass
    def progress(self): return {}
    def check_prompt(self, req): return [1]
    def generate(self, req, cancel=None): return self.nanbeige.generate(self, req, cancel)


def http(b, **req):
    b.batch_slots = 1
    cfg = {"model_name": "m", "api_key": "", "host": "127.0.0.1", "port": 0, "ctx": 8192, "max_tokens": 64}
    with patch.object(server, "_make_engine", type("S", (Stub,), {"backend": b})):
        r = TestClient(server.create_app(cfg, log=lambda *a, **k: None)).post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "x"}], "temperature": 0, "tools": TOOLS, **req})
    if not req.get("stream"):
        return r.json()
    return [json.loads(x[6:])["choices"][0] for x in r.text.splitlines() if x.startswith("data: {")]


class OverHTTP(unittest.TestCase):
    BODY = b'{"name":"write_file","args":' + NESTED + b'}'

    def test_a_client_assembles_one_call(self):
        ch = http(be(cut(self.BODY)), stream=True)
        deltas = [d for c in ch for d in c["delta"].get("tool_calls", [])]
        self.assertGreater(len([c for c in ch if c["delta"].get("tool_calls")]), 3)
        self.assertEqual({d["index"] for d in deltas}, {0})
        self.assertEqual(json.loads(joined(deltas)), json.loads(NESTED))
        self.assertEqual([c["finish_reason"] for c in ch if c["finish_reason"]], ["tool_calls"])
        self.assertEqual("".join(c["delta"].get("content") or "" for c in ch), "")

    def test_a_cut_call_ends_with_length_and_is_not_repeated_as_text(self):
        pieces = cut(self.BODY)[:-3]
        ch = http(be(pieces, end=False), stream=True, max_tokens=len(pieces) + 3)
        self.assertEqual([c["finish_reason"] for c in ch if c["finish_reason"]], ["length"])
        self.assertEqual("".join(c["delta"].get("content") or "" for c in ch), "")

    def test_an_undeclared_call_arrives_whole_at_the_end(self):
        ch = http(be(cut(b'{"name":"mystery","args":{"a":1}}')), stream=True)
        (d,) = [d for c in ch for d in c["delta"].get("tool_calls", [])]
        self.assertEqual((d["index"], d["function"]), (0, {"name": "mystery", "arguments": '{"a":1}'}))

    def test_without_stream_nothing_changes(self):
        for extra in ({}, {"_stream_tool_deltas": True}):
            c = http(be(cut(self.BODY)), **extra)["choices"][0]
            self.assertEqual(c["finish_reason"], "tool_calls")
            self.assertEqual(json.loads(c["message"]["tool_calls"][0]["function"]["arguments"]), json.loads(NESTED))


if __name__ == "__main__":
    unittest.main()
