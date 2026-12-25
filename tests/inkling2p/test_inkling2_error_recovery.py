"""A request that fails or is dropped after the engine started on it must not poison the next one (CPU).

The engine double's logits are a function of exactly the rows it was fed since its last reset, so a reply equals a
fresh engine's reply only when the prefix the backend believes it holds is the prefix the engine holds."""
import hashlib
import threading
import unittest
from types import SimpleNamespace as NS

import numpy as np

from kindi.inkling2p import gen as G

V = 50


class Tok:
    stop_ids = {V + 1}

    def __init__(self):
        self.next = []

    def encode(self, text):
        return list(self.next)

    def decode_bytes(self, token):
        return b"%d " % token


class Engine:
    max_ctx = 4096

    def __init__(self):
        self.xp, self.rows, self.batch, self.bpos_dev, self.fail = np, [], {}, [0], None
        self.cp = NS(asnumpy=np.asarray, cuda=NS(runtime=NS(deviceSynchronize=lambda: None)))
        self.logits_buf = self._logits([])

    @property
    def gpos(self):
        return len(self.rows)

    @staticmethod
    def _logits(rows):
        seed = int.from_bytes(hashlib.sha1(np.asarray(rows, np.int32).tobytes()).digest()[:4], "little")
        return np.random.RandomState(seed).rand(V).astype(np.float32)

    def _step(self, kind):
        self.logits_buf = self._logits(self.rows)
        if self.fail == kind:
            self.fail = None
            raise MemoryError("Out of memory allocating")
        return self.logits_buf

    def reset(self):
        self.rows = []

    def replay(self, token):
        self.rows.append(token)
        return self._step("decode")

    def prefill_rows(self, tokens, taps=False, **kw):
        self.rows += tokens
        self._step("prefill")
        return []

    def snapshot(self):
        return {"rows": list(self.rows), "nbytes": 1}

    def restore(self, state):
        self.rows = list(state["rows"])

    def copy_slot(self, dst, src):
        self.batch[dst] = list(self.rows)

    def replay_batch(self, tokens, positions, slots):
        if self.fail == "decode":
            self.fail = None
            raise MemoryError("Out of memory allocating")
        out = []
        for t, s in zip(tokens, slots):
            rows = self.rows if s == 0 else self.batch[s]
            rows.append(t)
            out.append(self._logits(rows))
        return np.stack(out)


def backend(slots=1):
    b = object.__new__(G.Inkling2Backend)
    b.cfg, b.tok, b.vocab, b.turn_tokens, b.eng = {}, Tok(), [None] * V, None, Engine()
    b.cp, b.drafter, b.spec_k, b.batch_slots = b.eng.cp, None, 0, slots
    b.cache_on, b.park_max, b.prefix_min, b.cache_budget = True, 0, 10 ** 9, 1 << 30
    b.active_tokens, b.parked, b.cache_hits, b.cache_parks = [], [], 0, 0
    b.blocks = b.tail_ckpt = b.foreign_from = None
    b.store_route_mode, b.log = "off", lambda *a: None
    b._sampling = dict(G.QWEN_SAMPLING)               # what the server uses when a request names none
    return b


def kindi():
    return NS(cfg={"max_tokens": 8}, busy={"active": False}, last_spec=None,
              stats=dict(requests=0, prompt_tokens=0, cached_tokens=0, completion_tokens=0))


def ask(b, K, ids, **req):
    b.tok.next = ids
    req = dict({"messages": [{"role": "user", "content": "x"}], "temperature": 0, "max_tokens": 4, "seed": 1}, **req)
    return [v for k, v in b.generate(K, req) if k == "done"][0]


PROMPT = list(range(1, 41))
MORE = [i % 40 + 1 for i in range(1200)]             # three prefill windows


class ErrorRecovery(unittest.TestCase):
    def setUp(self):
        self.b, self.K = backend(), kindi()
        ask(self.b, self.K, PROMPT)
        self.p = list(self.b.active_tokens) + MORE    # continues the active conversation

    def assert_recovers(self):
        busy = self.K.busy["active"]
        got = ask(self.b, self.K, self.p)
        self.assertEqual(self.b.eng.rows, self.b.active_tokens, "the engine holds other rows than the backend believes")
        self.assertEqual(got["content"], ask(backend(), kindi(), self.p)["content"])
        self.assertFalse(busy, "/health would report a dead request as busy")

    def test_control_a_follow_up_reuses_the_conversation(self):
        got = ask(self.b, self.K, self.p)
        self.assertEqual(got["usage"]["prompt_tokens_details"]["cached_tokens"], len(self.p) - len(MORE))
        self.assertEqual(got["content"], ask(backend(), kindi(), self.p)["content"])

    def test_an_error_in_a_prefill_window(self):
        self.b.eng.fail = "prefill"
        with self.assertRaises(MemoryError):
            ask(self.b, self.K, self.p)
        self.assert_recovers()

    def test_an_error_in_a_decode_step(self):
        self.b.eng.fail = "decode"
        with self.assertRaises(MemoryError):
            ask(self.b, self.K, self.p)
        self.assert_recovers()

    def test_an_error_while_sampling(self):
        def boom(*a, **kw):
            raise ValueError("no token left")
        self.b._pick = boom
        with self.assertRaises(ValueError):
            ask(self.b, self.K, self.p)
        del self.b._pick
        self.assert_recovers()

    def test_a_consumer_that_drops_the_generator(self):
        self.b.tok.next = self.p
        g = self.b.generate(self.K, {"messages": [{"role": "user", "content": "x"}], "temperature": 0, "max_tokens": 6})
        next(g)
        g.close()
        self.assert_recovers()

    def test_a_consumer_that_drops_the_generator_at_the_end_keeps_the_conversation(self):
        self.b.tok.next = self.p
        g = self.b.generate(self.K, {"messages": [{"role": "user", "content": "x"}], "temperature": 0, "max_tokens": 4})
        for kind, _ in g:
            if kind == "done":
                break
        g.close()
        self.assertEqual(self.b.active_tokens, self.b.eng.rows)
        self.assertGreater(len(self.b.active_tokens), len(self.p))

    def test_an_error_after_a_rewind_leaves_no_stale_tail_checkpoint(self):
        self.b.tail_ckpt = {"pos": 1, "tokens": [1]}
        self.b.eng.fail = "prefill"
        with self.assertRaises(MemoryError):
            ask(self.b, self.K, self.p)
        self.assertIsNone(self.b.tail_ckpt)
        self.assertEqual(self.b.active_tokens, [])

    def test_a_refused_request_keeps_the_conversation(self):
        held = list(self.b.active_tokens)
        for bad in ({"temperature": float("nan")}, {"temperature": float("inf")}, {"top_p": float("nan")},
                    {"min_p": float("nan")}, {"top_k": float("inf")}, {"temperature": [1]}, {"seed": -1}):
            with self.subTest(bad), self.assertRaises(ValueError):    # an OverflowError would be answered as "context too long"
                ask(self.b, self.K, self.p, **bad)
        self.assertEqual((self.b.active_tokens, self.b.eng.rows), (held, held), "a refused request touched the engine")
        self.assert_recovers()

    def test_bad_sampling_is_refused_by_the_prompt_check(self):
        """the server's check before the request waits for the engine: an HTTP 400, also for a stream"""
        self.b.tok.next = self.p
        with self.assertRaises(ValueError):
            for _ in self.b.generate(self.K, {"messages": [], "temperature": float("nan"), "_kindi_check": True}):
                pass

    def test_the_prompt_check_never_touches_a_running_request(self):
        self.b.tok.next = self.p
        g = self.b.generate(self.K, {"messages": [], "temperature": 0, "max_tokens": 6})
        next(g)
        with self.assertRaises(ValueError):
            for _ in self.b.generate(self.K, {"messages": [], "temperature": float("nan"), "_kindi_check": True}):
                pass
        self.assertTrue(self.K.busy["active"])
        for _ in g:
            pass
        self.assertEqual(self.b.eng.rows, self.b.active_tokens)
        self.assertTrue(self.b.active_tokens)

    def test_a_batch_that_fails(self):
        for kind in ("prefill", "decode"):
            with self.subTest(kind):
                self.b, self.K = backend(2), kindi()
                ask(self.b, self.K, PROMPT)
                self.p = list(self.b.active_tokens) + MORE
                self.b.tok.next, self.b.eng.fail = self.p, kind
                req = {"messages": [], "temperature": 0, "max_tokens": 4}
                with self.assertRaises(MemoryError):
                    list(self.b.generate_batch(self.K, [dict(req), dict(req)]))
                self.assert_recovers()


class Cancel(unittest.TestCase):
    """a client that goes away while its prompt is read must not hold the engine for the rest of the prompt"""
    LONG = [i % 40 + 1 for i in range(3000)]              # six windows

    def cancelled(self, b, K, ids, after):
        ev, windows, real = threading.Event(), [], b.eng.prefill_rows

        def prefill(tokens, **kw):
            windows.append(len(tokens))
            if len(windows) == after:
                ev.set()
            return real(tokens, **kw)
        b.eng.prefill_rows, b.tok.next = prefill, ids
        out = list(b.generate(K, {"messages": [], "temperature": 0, "max_tokens": 4}, ev))
        b.eng.prefill_rows = real
        return out, windows

    def test_the_read_stops_at_the_next_window_and_its_rows_are_reused(self):
        b, K = backend(), kindi()
        out, windows = self.cancelled(b, K, self.LONG, 2)
        self.assertEqual((out, len(windows)), ([], 2))
        self.assertFalse(K.busy["active"])
        self.assertEqual(b.active_tokens, b.eng.rows)
        got = ask(b, K, self.LONG)
        self.assertEqual(got["usage"]["prompt_tokens_details"]["cached_tokens"], sum(windows))
        self.assertEqual(got["content"], ask(backend(), kindi(), self.LONG)["content"])

    def test_after_a_cancel_on_a_continued_conversation_another_one_is_right(self):
        b, K = backend(), kindi()
        ask(b, K, PROMPT)
        self.cancelled(b, K, list(b.active_tokens) + self.LONG, 1)
        for ids in (PROMPT, PROMPT + MORE):
            self.assertEqual(ask(b, K, ids)["content"], ask(backend(), kindi(), ids)["content"])

    def test_a_request_cancelled_while_it_waited_does_not_touch_the_engine(self):
        b, K = backend(), kindi()
        ask(b, K, PROMPT)
        held, ev = list(b.eng.rows), threading.Event()
        ev.set()
        b.tok.next = self.LONG
        self.assertEqual(list(b.generate(K, {"messages": [], "temperature": 0}, ev)), [])
        self.assertEqual((b.eng.rows, b.active_tokens), (held, held))
        self.assertEqual(K.stats["requests"], 1)

    def test_a_cancel_while_the_last_window_runs_or_in_decode_still_ends_normally(self):
        b, K = backend(), kindi()
        out, _ = self.cancelled(b, K, self.LONG[:600], 2)
        self.assertEqual([k for k, _ in out], ["done"])
        self.assertEqual(b.active_tokens, b.eng.rows)


class Batch(unittest.TestCase):
    def test_requests_that_extend_the_same_conversation_do_not_share_a_stale_prefix(self):
        b, K = backend(2), kindi()
        ask(b, K, PROMPT)
        base = list(b.active_tokens)
        prompts = [base + MORE[:700], base + MORE[5:900]]
        it = iter(prompts)
        b.tok.encode = lambda text: list(next(it))
        reqs = [{"messages": [], "temperature": 0, "max_tokens": 4} for _ in prompts]
        got = {id(r): v["content"] for r, k, v in b.generate_batch(K, reqs) if k == "done"}
        for r, ids in zip(reqs, prompts):
            self.assertEqual(got[id(r)], ask(backend(), kindi(), ids)["content"])


if __name__ == "__main__":
    unittest.main()
