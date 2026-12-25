"""CPU regression for speculative emission and committed drafter history."""
import unittest
from types import MethodType, SimpleNamespace

import numpy as np

from kindi.inkling2p.gen import Inkling2Backend


class Busy:
    def __init__(self):
        self.values = {}

    def update(self, **values):
        self.values.update(values)


class Tok:
    stop_ids = {99}

    def __init__(self):
        self.ids = [11, 22, 33, 44, 55]

    def encode(self, text):
        return [1, 2]

    def decode_bytes(self, token):
        return str(token).encode()


class Engine:
    def __init__(self):
        self.cp = SimpleNamespace(asnumpy=np.asarray)
        self.xp = np
        self.max_ctx = 64
        self.logits_buf = np.zeros(5, np.float32)
        self.dspark_taps = np.zeros((4, 2), np.float32)
        self.position = 2
        self.rows = []

    def replay(self, token):
        self.position += 1
        self.rows.append(token)
        self.logits_buf[:] = -1
        self.logits_buf[self._next(token)] = 1
        return self.logits_buf

    def _next(self, token):
        return min(token + 1, 4)

    def verify_draft(self, anchor, draft):
        rows = []
        for token in (anchor,) + tuple(draft):
            rows.append(self._next(token))
        logits = np.full((len(rows), 5), -1, np.float32)
        for i, token in enumerate(rows):
            logits[i, token] = 1
        return SimpleNamespace(logits=logits,
                               _tap_checkpoints=[np.full((4, 2), self.position + i, np.float32)
                                                for i in range(len(rows) + 1)])

    def commit_verify(self, txn, n):
        self.position += n
        self.logits_buf[:] = txn.logits[n - 1]


class Drafter:
    path = "synthetic"
    max_context = 64
    config = SimpleNamespace(block_size=4)

    def __init__(self):
        self.position = 0
        self.ingested = []
        self.proposed = []

    def reset(self):
        self.position = 0
        self.ingested = []
        self.proposed = []

    def ingest(self, taps):
        self.ingested.append(np.asarray(taps).copy())
        self.position += len(taps)

    def snapshot(self):
        return self.position, list(self.ingested), list(self.proposed)

    def restore(self, snapshot):
        self.position, self.ingested, self.proposed = snapshot[0], list(snapshot[1]), list(snapshot[2])

    def propose(self, anchor, k):
        self.proposed.append((anchor, k))
        self.position += k + 1
        return SimpleNamespace(tokens=np.arange(anchor + 1, anchor + k + 1, dtype=np.int32))


def prepare_prompt(self, ids):
    """The real one's contract for a fresh prompt: one drafter tap row per prompt token."""
    taps = [] if self.drafter is not None else None
    if taps is not None:
        taps.extend(np.full((4, 2), i, np.float32) for i in range(len(ids)))
    return self.eng.logits_buf, 0, taps, False


def follow_up(resumed):
    """A stand-in for a request that reuses one of the two prompt tokens and replays the other."""
    def prepare(self, ids):
        taps = [] if self.drafter is not None else None
        if taps is not None:
            taps.append(np.full((4, 2), 1, np.float32))
        return self.eng.logits_buf, 1, taps, resumed
    return prepare


def run(b, max_tokens):
    return list(b.generate(SpeculativeGenerationTests.kindi(), {"messages": [], "temperature": 0.0,
                                                                 "max_tokens": max_tokens, "seed": 1}))


class SpeculativeGenerationTests(unittest.TestCase):
    def make_backend(self):
        b = object.__new__(Inkling2Backend)
        b.cfg = {"max_tokens": 32}
        b.tok = Tok()
        b.vocab = [None] * 5
        b.turn_tokens = None                  # no section markers: a reply is text
        b.eng = Engine()
        b.cp = SimpleNamespace(asnumpy=np.asarray)
        b.drafter = Drafter()
        b.spec_k = 3
        b.cache_on = False
        b.park_max = 0
        b.prefix_min = 1
        b.cache_budget = 0
        b.active_tokens = []
        b.parked = []
        b.cache_hits = b.cache_parks = 0
        b.store_route_mode, b.foreign_from = "off", None     # what __init__ sets: the routing mode the block cache was made under
        b.last_spec = {"passes": 0, "drafted": 0, "accepted": 0}
        b._prepare_prompt = MethodType(prepare_prompt, b)
        b._dspark_ingest = MethodType(Inkling2Backend._dspark_ingest, b)
        b._remember_turn = MethodType(Inkling2Backend._remember_turn, b)
        return b

    @staticmethod
    def kindi():
        return SimpleNamespace(cfg={"max_tokens": 32}, busy=Busy(),
                               stats={"requests": 0, "prompt_tokens": 0,
                                      "cached_tokens": 0, "completion_tokens": 0},
                               last_spec=None)

    def test_full_acceptance_emits_each_verified_token_once(self):
        b = self.make_backend()
        K = self.kindi()
        pieces = list(b.generate(K, {"messages": [], "temperature": 0.0,
                                     "max_tokens": 5, "seed": 1}))
        done = next(v for kind, v in pieces if kind == "done")
        self.assertEqual(done["content"], "01234")
        self.assertEqual(done["usage"]["completion_tokens"], 5)
        self.assertGreater(b.last_spec["drafted"], 0)

    def test_a_reply_that_ends_inside_an_accepted_block_commits_only_up_to_its_end(self):
        """The drafter's block is accepted whole and the reply ends inside it: the token that
        ends the reply is followed by tokens the model would go on to. The engine must be fed,
        and the turn must record, only the rows before that token, exactly as generation one
        token at a time leaves them. Before, the whole block was committed and recorded, so a
        follow-up, which renders a new message where the model had gone on, did not match the
        turn. Found with the chat template read correctly: the model ends its message with
        ``<|end_message|>`` and the drafter, accepting 43 of 51, proposed the
        ``<|content_model_end_sampling|>`` the model emits after it."""
        b = self.make_backend()
        b.vocab = [None] * 100                   # the stop token, 99, must be inside the vocabulary
        fed = []

        class Agreeing(Engine):
            def verify_draft(self, anchor, draft):
                rows = (anchor,) + tuple(draft)
                logits = np.full((len(rows), 100), -1, np.float32)
                for i in range(len(rows) - 1):
                    logits[i, rows[i + 1]] = 1        # the target's next token is the drafted one: all accepted
                logits[len(rows) - 1, rows[-1]] = 1
                return SimpleNamespace(logits=logits, _tap_checkpoints=[np.full((4, 2), i, np.float32)
                                                                        for i in range(len(rows) + 1)])

            def commit_verify(self, txn, n):
                fed.append(n)
                self.position += n

        class EndsInside(Drafter):
            def propose(self, anchor, k):
                self.proposed.append((anchor, k))
                return SimpleNamespace(tokens=np.array([1, 99, 3], dtype=np.int32))   # the end, then more

        b.eng, b.drafter = Agreeing(), EndsInside()
        pieces = list(b.generate(self.kindi(), {"messages": [], "temperature": 0.0,
                                                "max_tokens": 8, "seed": 1}))
        done = next(v for kind, v in pieces if kind == "done")
        self.assertEqual((done["content"], done["finish"], done["usage"]["completion_tokens"]),
                         ("01", "stop", 2))
        self.assertEqual(fed, [2], "the engine was fed rows past the end of the reply")
        self.assertEqual(b.active_tokens, [1, 2, 0, 1], "the turn recorded tokens past the end of the reply")

    def test_final_token_uses_plain_replay_without_duplicate_bonus(self):
        b = self.make_backend()
        b.spec_k = 1
        K = self.kindi()
        pieces = list(b.generate(K, {"messages": [], "temperature": 0.0,
                                     "max_tokens": 3, "seed": 1}))
        done = next(v for kind, v in pieces if kind == "done")
        self.assertEqual(done["content"], "012")
        self.assertEqual(done["usage"]["completion_tokens"], 3)
        self.assertEqual(b.last_spec, {"passes": 1, "drafted": 1, "accepted": 1})

    def test_multi_accept_ingests_every_committed_target_row(self):
        b = self.make_backend()
        b.eng = Engine()
        b.eng.position = 2
        b.drafter = Drafter()
        K = self.kindi()
        # Force one full acceptance: target next(anchor)=1 and draft=[1,2].
        original_verify = b.eng.verify_draft

        def verify(anchor, draft):
            txn = original_verify(anchor, draft)
            txn.logits[:, :] = -1
            for i, token in enumerate((1, 2, 3)):
                txn.logits[i, token] = 1
            return txn

        b.eng.verify_draft = verify
        pieces = list(b.generate(K, {"messages": [], "temperature": 0.0,
                                     "max_tokens": 4, "seed": 1}))
        done = next(v for kind, v in pieces if kind == "done")
        self.assertEqual(done["content"], "0123")
        self.assertEqual(b.last_spec, {"passes": 1, "drafted": 2, "accepted": 2})
        # The drafter holds the two prompt rows, then the anchor row and the two accepted rows:
        # its position is the engine's.
        self.assertEqual(b.drafter.position, b.eng.position)
        self.assertEqual([len(taps) for taps in b.drafter.ingested], [2, 3])
        np.testing.assert_array_equal(
            b.drafter.ingested[1],
            np.stack([np.full((4, 2), v, np.float32) for v in (3, 4, 5)]))

    def test_follow_up_on_the_active_state_keeps_the_drafter_and_speculates(self):
        """After a request the drafter stands at the engine's position. A follow-up that continues
        the active state finds it there: the reused prefix is already held, only the new row is
        ingested, and the request speculates."""
        b = self.make_backend()
        b._prepare_prompt = MethodType(follow_up(True), b)
        b.drafter.position = 1
        run(b, 5)
        self.assertEqual([len(taps) for taps in b.drafter.ingested[:1]], [1],
                         "only the new row: the reused prefix is already held")
        self.assertGreater(b.last_spec["passes"], 0)
        self.assertEqual(b.drafter.position, b.eng.position)
        self.assertNotIn("skipped_reason", b.last_spec)

    def test_reused_prefix_without_drafter_rows_resets_the_drafter_and_never_touches_it(self):
        """A reused prefix that came without drafter rows (a turn parked while the drafter did
        not stand with it) gives the drafter none, whatever its position: it is reset, not
        ingested, not asked for a block."""
        b = self.make_backend()
        b._prepare_prompt = MethodType(follow_up(False), b)
        b.drafter.position = 1                 # another conversation's rows
        run(b, 4)
        self.assertEqual(b.last_spec, {"passes": 0, "drafted": 0, "accepted": 0,
                                       "skipped_reason": "reused prefix"})
        self.assertEqual((b.drafter.position, b.drafter.ingested, b.drafter.proposed), (0, [], []))

    def test_follow_up_where_the_drafter_is_not_at_the_reuse_point_does_not_speculate(self):
        """The active state continued, but the drafter does not stand at the reuse point (the
        previous request did not track it): no history for the prefix."""
        b = self.make_backend()
        b._prepare_prompt = MethodType(follow_up(True), b)
        b.drafter.position = 0
        run(b, 4)
        self.assertEqual(b.last_spec, {"passes": 0, "drafted": 0, "accepted": 0,
                                       "skipped_reason": "reused prefix"})
        self.assertEqual((b.drafter.position, b.drafter.ingested, b.drafter.proposed), (0, [], []))


if __name__ == "__main__":
    unittest.main()
