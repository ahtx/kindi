"""After load the 9 GB GGUF must not sit in the page cache (INK2_RELEASE_GGUF, default on), and releasing it changes nothing
about the output. GPU class: INK2_GPU_TESTS=1, pack ~/.kindi/pack-gsq; one subprocess (one engine) at a time."""
import os
import shutil
import tempfile
import unittest

import numpy as np

try:
    from test_inkling2_hostcap import GPU, run       # python3 -m unittest discover -s tests
except ImportError:
    from tests.inkling2p.test_inkling2_hostcap import GPU, run  # python3 -m unittest tests.test_inkling2_gguf_release


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class GgufRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.keep, cls.keep_rep = run("keep", {"INK2_RELEASE_GGUF": "0"}, cls.d)
        cls.rel, cls.rel_rep = run("rel", {}, cls.d)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, True)

    def test_page_cache_released(self):
        self.assertGreater(self.keep_rep["gguf_resident_mib"], 5000, "control: without the release the load leaves the file cached")
        self.assertLess(self.rel_rep["gguf_resident_mib"], 500, self.rel_rep["gguf_resident_mib"])

    def test_output_unchanged(self):
        self.assertTrue(np.array_equal(self.keep, self.rel))
        print("decode tok/s keep %.2f release %.2f" % (self.keep_rep["decode_tok_s"], self.rel_rep["decode_tok_s"]))


if __name__ == "__main__":
    unittest.main()
