"""Chunked prompt prefill (INK2_PREFILL_CHUNK): the prompt goes through multi-row
windows (verify_draft + commit_verify of every row) instead of one replay per token.
Red before the change: _prepare_prompt replayed every prompt token. CPU-only (fake engine).
"""
import os
import types
import unittest

from kindi.inkling2p.gen import Inkling2Backend


class _Eng:
    def __init__(self):
        self.log, self.pos, self.xp = [], 0, types.SimpleNamespace(asnumpy=lambda a: a)
        self.logits_buf = "L0"
        self.dspark_taps = None

    def reset(self):
        self.log.append("reset"); self.pos = 0

    def replay(self, t):
        self.log.append(("replay", t, self.pos)); self.pos += 1
        return "L%d" % self.pos

    def verify_draft(self, anchor, draft):
        rows = [anchor] + list(draft)
        self.log.append(("window", rows, self.pos))
        return types.SimpleNamespace(rows=len(rows), p0=self.pos,
                                     _tap_checkpoints=["tap%d" % (self.pos + j) for j in range(len(rows) + 1)])

    def prefill_rows(self, toks, taps=False, stage=False):
        self.log.append(("prefill", list(toks), self.pos)); self.pos += len(toks)
        self.logits_buf = "L%d" % self.pos
        return ["ptap%d" % (self.pos - len(toks) + j + 1) for j in range(len(toks))] if taps else None

    def commit_verify(self, txn, n):
        self.log.append(("commit", n)); self.pos = txn.p0 + n
        return "L%d" % self.pos


def _backend(eng):
    b = object.__new__(Inkling2Backend)
    b.eng, b.cache_on, b.active_tokens, b.parked, b.drafter = eng, False, [], [], None
    b.blocks = None
    b._park_active = lambda: None
    return b


class PrefillChunks(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("INK2_PREFILL_CHUNK", None)
        os.environ.pop("INK2_PREFILL_ROWS", None)

    def test_prompt_runs_in_windows_and_returns_last_logits(self):
        os.environ["INK2_PREFILL_ROWS"] = "1"
        os.environ["INK2_PREFILL_CHUNK"] = "4"
        e = _Eng()
        logits, start, taps, _ = _backend(e)._prepare_prompt(list(range(10, 20)))
        windows = [x for x in e.log if x[0] == "window"]
        self.assertEqual([w[1] for w in windows], [[10, 11, 12, 13], [14, 15, 16, 17], [18, 19]])
        self.assertEqual([w[2] for w in windows], [0, 4, 8], "windows start where the last one ended")
        self.assertEqual([x for x in e.log if x[0] == "commit"], [("commit", 4), ("commit", 4), ("commit", 2)])
        self.assertEqual((logits, start, e.pos), ("L10", 0, 10))
        self.assertEqual([x for x in e.log if x[0] == "replay"], [])

    def test_single_trailing_token_replays_and_chunk_1_is_the_old_path(self):
        os.environ["INK2_PREFILL_ROWS"] = "1"
        os.environ["INK2_PREFILL_CHUNK"] = "4"
        e = _Eng()
        _backend(e)._prepare_prompt(list(range(5)))
        self.assertEqual([x[0] for x in e.log if x != "reset"], ["window", "commit", "replay"])
        os.environ["INK2_PREFILL_CHUNK"] = "1"
        e = _Eng()
        _backend(e)._prepare_prompt(list(range(3)))
        self.assertEqual([x[0] for x in e.log if x != "reset"], ["replay"] * 3)

    def test_prefill_rows_windows_replace_chunk_path(self):
        os.environ["INK2_PREFILL_ROWS"] = "4"
        os.environ["INK2_PREFILL_CHUNK"] = "8"           # ignored: ROWS wins
        e = _Eng()
        logits, start, taps, _ = _backend(e)._prepare_prompt(list(range(10, 19)))
        wins = [x for x in e.log if x[0] == "prefill"]
        self.assertEqual([w[1] for w in wins], [[10, 11, 12, 13], [14, 15, 16, 17]])
        self.assertEqual([w[2] for w in wins], [0, 4])
        self.assertEqual([x[:2] for x in e.log if x[0] == "replay"], [("replay", 18)], "1-token tail replays")
        self.assertEqual([x for x in e.log if x[0] in ("window", "commit")], [])
        self.assertEqual((logits, start, e.pos), ("L9", 0, 9))

    def test_drafter_prompt_uses_windows(self):
        """Verify/prefill bodies write per-row taps (f73b2b3), so a drafter-tracked prompt
        takes the same 64-row window path as any other and still yields one tap per token."""
        import numpy as np
        os.environ.update({"INK2_PREFILL_ROWS": "64"})
        e = _Eng()
        e.dspark_taps = np.zeros(1)
        b = _backend(e)
        b.drafter = object()
        _, _, taps, _ = b._prepare_prompt(list(range(6)))
        self.assertEqual([x[0] for x in e.log if x != "reset"][:1], ["prefill"])
        self.assertEqual(len(taps), 6)

    def test_default_is_64_row_windows(self):
        e = _Eng()
        _backend(e)._prepare_prompt(list(range(70)))
        self.assertEqual([x[0] for x in e.log if x != "reset"][:1], ["prefill"])

class PrefillProgress(unittest.TestCase):
    """/health busy.prompt_read: rows read is reported after every window, on every path."""
    def tearDown(self):
        os.environ.pop("INK2_PREFILL_CHUNK", None)
        os.environ.pop("INK2_PREFILL_ROWS", None)

    def _run(self, rows, chunk, n, drafter=False, start_cache=0):
        import numpy as np
        os.environ["INK2_PREFILL_ROWS"], os.environ["INK2_PREFILL_CHUNK"] = rows, chunk
        e = _Eng()
        e.dspark_taps = np.zeros(1)
        b = _backend(e)
        b.drafter = object() if drafter else None
        seen = []
        b._on_rows = lambda k: seen.append((k, len([x for x in e.log if x[0] in ("prefill", "commit", "replay")])))
        b._prepare_prompt(list(range(n)))
        return seen

    def test_windowed_reports_each_window(self):
        self.assertEqual([k for k, _ in self._run("4", "1", 10)], [4, 8, 10])

    def test_report_follows_the_window_not_the_end(self):
        seen = self._run("4", "1", 10)
        self.assertEqual([c for _, c in seen], [1, 2, 3], "reported as each window completes")

    def test_tracked_chunked_and_replay_paths(self):
        self.assertEqual([k for k, _ in self._run("4", "1", 9, drafter=True)], [4, 8, 9])
        self.assertEqual([k for k, _ in self._run("1", "4", 10)], [4, 8, 10])
        self.assertEqual([k for k, _ in self._run("1", "1", 3)], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
