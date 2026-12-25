"""The conversation cache keeps the most recently used conversations.

``parked`` is newest first (``_park_active`` sorts it by last use). The byte-budget trim took
``pop(0)``, the most recently used entry, and kept the oldest: under the budget the cache evicted
exactly the conversation a follow-up was most likely to continue.
"""
import unittest

from kindi.inkling2p.gen import Inkling2Backend

MB = 1 << 20


def parked(tokens, mib, used):
    """A parked conversation as the trim reads it: its bytes and when it was last used."""
    return {"tokens": tokens, "used": used, "session": None,
            "state": {"nbytes": mib * MB // 2}, "drafter": SimpleBytes(mib * MB // 2)}


class SimpleBytes:
    def __init__(self, nbytes):
        self.nbytes = nbytes


def backend(parked_turns, budget_bytes):
    b = object.__new__(Inkling2Backend)
    b.parked = list(parked_turns)
    b.cache_budget = budget_bytes
    return b


class ConversationCacheTrim(unittest.TestCase):
    def test_under_the_budget_the_oldest_conversation_goes_first(self):
        oldest, newer, newest = parked([1], 1, used=10), parked([2], 1, used=20), parked([3], 1, used=30)
        b = backend([newest, newer, oldest], budget_bytes=2 * MB)        # two of the three fit
        b._cache_trim()
        self.assertEqual([p["tokens"] for p in b.parked], [[3], [2]],
                         "the most recently used conversation was evicted before an older one")

    def test_everything_is_kept_while_it_fits(self):
        turns = [parked([3], 1, used=30), parked([2], 1, used=20), parked([1], 1, used=10)]
        b = backend(turns, budget_bytes=3 * MB)
        b._cache_trim()
        self.assertEqual([p["tokens"] for p in b.parked], [[3], [2], [1]])

    def test_one_entry_too_large_for_the_whole_budget_is_dropped(self):
        b = backend([parked([7], 4, used=1)], budget_bytes=2 * MB)
        b._cache_trim()
        self.assertEqual(b.parked, [])
        self.assertEqual(b._cache_held(), 0)


if __name__ == "__main__":
    unittest.main()
