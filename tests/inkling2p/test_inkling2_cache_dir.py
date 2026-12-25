"""Where the arena and requantized-expert caches (gigabytes) go: INK2_ARENA_CACHE_DIR, else ~/.kindi/arena-cache; never the
home directory itself."""
import os
import tempfile
import unittest
from unittest import mock

from kindi.inkling2p import moe


class ArenaCacheDir(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.home = t.name

    def _dir(self, **env):
        with mock.patch.dict(os.environ, dict(env, HOME=self.home)):
            if "INK2_ARENA_CACHE_DIR" not in env:
                os.environ.pop("INK2_ARENA_CACHE_DIR", None)
            return moe.arena_cache_dir()

    def test_unset_is_a_folder_under_dot_kindi(self):
        want = os.path.join(self.home, ".kindi", "arena-cache")
        self.assertEqual(self._dir(), want)
        self.assertTrue(os.path.isdir(want))
        self.assertEqual(os.listdir(self.home), [".kindi"])

    def test_the_setting_wins_and_is_created(self):
        want = os.path.join(self.home, "fast", "arena")
        self.assertEqual(self._dir(INK2_ARENA_CACHE_DIR=want), want)
        self.assertTrue(os.path.isdir(want))
        self.assertFalse(os.path.exists(os.path.join(self.home, ".kindi")))


if __name__ == "__main__":
    unittest.main()
