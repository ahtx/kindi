"""The token-embedding table lives in pinned host memory (INK2_EMB_HOST, default on), read through UVA.

GPU-gated (INK2_GPU_TESTS=1, Tesla P4, pack ~/.kindi/pack, ctx 256); ONE class per process.
Freed VRAM (0.49 GB) goes to the expert slots; the embedding rows must be bitwise what a device copy gives.
"""
import os
import unittest

PACK = os.environ.get("INK2_TEST_PACK", os.environ.get("INK2_PACK", os.path.expanduser("~/.kindi/pack")))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class EmbHost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from kindi.server import Kindi
        cls.K = Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 256}, log=lambda *a, **kw: None)

    @classmethod
    def tearDownClass(cls):
        import gc
        cls.K = None
        gc.collect()

    def test_table_is_host_memory_and_rows_equal_device_copy(self):
        import cupy as cp
        eng = self.K.nanbeige.eng
        attr = cp.cuda.runtime.pointerGetAttributes(eng.emb_q8.data.ptr)
        self.assertEqual(attr.type, 1, "embedding table must be host (pinned) memory, not device")
        toks = [1, 2, 977, 4242, 19999]  # a device copy of the whole table would not fit: slots own the VRAM
        host = cp.asnumpy(eng.embed_rows(toks)).copy()
        dev = cp.asarray(eng._emb_host[:20000 * 72])               # a real device copy of the same bytes
        self.assertEqual(cp.cuda.runtime.pointerGetAttributes(dev.data.ptr).type, 2)
        keep, eng.emb_q8 = eng.emb_q8, dev
        try:
            ref = cp.asnumpy(eng.embed_rows(toks)).copy()
        finally:
            eng.emb_q8 = keep
        self.assertTrue((host == ref).all())
        self.assertTrue((host != 0).any())


if __name__ == "__main__":
    unittest.main()
