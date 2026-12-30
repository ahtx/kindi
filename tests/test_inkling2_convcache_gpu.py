"""Live GPU exactness test for Inkling-2 tiered conversation block prefix cache on upstream kindi/inkling2.py.

Verifies on a real CUDA card (e.g. Tesla P4, gpu_pinned mode) that capturing blocks during prefill,
resetting the engine, and restoring from RAM or disk (.npz after restart) yields BITWISE IDENTICAL
logits and greedy tokens to a fresh no-cache prefill, across shared prefixes and mid-block divergence.
"""
import os
import shutil
import tempfile
import unittest

import numpy as np

MODEL = os.environ.get("KINDI_INKLING_MODEL", "/mnt/nvme-inking/ab-upstream/AH-Inkling-2-Mini-IQ2_M.gguf")


def _cuda_ready():
    if not os.path.isfile(MODEL):
        return False
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@unittest.skipUnless(_cuda_ready(), "requires CUDA GPU and Inkling-2-Mini GGUF (KINDI_INKLING_MODEL)")
class ConvCacheGpuExactness(unittest.TestCase):
    B = 256  # multiple of gpu_pinned maxb (128), so block boundaries preserve exact chunking

    @classmethod
    def setUpClass(cls):
        from kindi.inkling2 import Engine
        from kindi.inkling2_gen import InklingBackend
        from kindi.inkling2_tokenizer import Inkling2Tokenizer

        cls.d = tempfile.mkdtemp(prefix="kindi-convcache-gpu-")
        cls.eng = Engine(MODEL, ctx=4096, log=lambda *a: None)
        assert cls.eng.can_park(), "expected whole-GPU mode, got %s" % cls.eng.mode
        cls.tok = Inkling2Tokenizer(cls.eng.gguf.kv)

        # Build a lightweight InklingBackend wrapper around cls.eng (avoiding selfcheck overhead)
        cls.b = object.__new__(InklingBackend)
        cls.b.eng = cls.eng
        cls.b.tok = cls.tok
        cls.b.path = MODEL
        cls.b.log = lambda *a: None
        cls.b.cached, cls.b.snap, cls.b.snap_state = [], [], None
        cls.b.earlier_snap, cls.b.earlier_state = [], None
        cls.b.parked, cls.b.park_max, cls.b.park_mb, cls.b.park_min = [], 0, 0, 1024
        cls.b.repeat_logits, cls.b.repeat_prompt = False, None
        cls.b.spec, cls.b.blocks = False, None

        shared = "You are a careful systems engineer auditing a prefix cache implementation. " * 60
        cls.S = [int(t) for t in cls.tok.encode(shared)][:2 * cls.B + 60]
        cls.A = cls.S + [int(t) for t in cls.tok.encode(" Task A: summarize the memory layout in two sentences.")]
        cls.Bq = cls.S + [int(t) for t in cls.tok.encode(" Task B: list three invariants of tiered caching.")]

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "eng", None) is not None:
            cls.eng.close()
        shutil.rmtree(cls.d, True)

    def _mkstore(self, fp=None):
        from kindi.inkling2_convcache import BlockStore, fingerprint
        fp = fp or fingerprint(self.eng, MODEL, self.B)
        return BlockStore(self.d, fp, self.B, 1 << 30, 1 << 30, log=lambda *a: None, min_free=0)

    def _run_prompt(self, ids, n_gen=12):
        b = self.b
        b.cached, b.snap, b.snap_state = [], [], None
        greedy, row, start = b._read(ids, want_logits=True)
        logits = row.copy()
        out = [greedy]
        while len(out) < n_gen:
            out.append(self.eng.step(out[-1]))
        return logits, start, out

    def test_ram_disk_and_divergence_are_bitwise_exact(self):
        b = self.b

        # 1. Reference fresh prefill of Bq with no block cache
        b.blocks = None
        ref_logits, ref_start, ref_toks = self._run_prompt(self.Bq)
        self.assertEqual(ref_start, 0)

        # 2. Populate block cache by running conversation A (shares 2 full blocks + 60 tokens with Bq)
        b.blocks = self._mkstore()
        self._run_prompt(self.A)
        b.blocks.flush()
        self.assertEqual(b.blocks.health()["blocks_saved"], 2)

        # 3. Conversation Bq restores 2 blocks (512 tokens) from RAM
        ram_logits, ram_start, ram_toks = self._run_prompt(self.Bq)
        self.assertEqual(ram_start, 2 * self.B)
        self.assertEqual(ram_toks, ref_toks)
        self.assertTrue(np.array_equal(ram_logits, ref_logits),
                        "RAM restore max|dlogit|=%g" % float(np.abs(ram_logits - ref_logits).max()))

        # 4. Simulated restart (new BlockStore, empty RAM): restores 2 blocks from disk .npz
        b.blocks = self._mkstore()
        dsk_logits, dsk_start, dsk_toks = self._run_prompt(self.Bq)
        self.assertEqual(dsk_start, 2 * self.B)
        self.assertEqual(b.blocks.health()["blocks_restored_disk"], 2)
        self.assertEqual(dsk_toks, ref_toks)
        self.assertTrue(np.array_equal(dsk_logits, ref_logits),
                        "disk restore max|dlogit|=%g" % float(np.abs(dsk_logits - ref_logits).max()))

        # 5. Divergence inside block 2: restores only block 1 (256 tokens) and matches fresh prefill
        div = self.S[:self.B + 40] + [int(t) for t in self.tok.encode(" completely different suffix here.")]
        b.blocks = None
        div_ref_logits, _, div_ref_toks = self._run_prompt(div)
        b.blocks = self._mkstore()
        div_logits, div_start, div_toks = self._run_prompt(div)
        self.assertEqual(div_start, self.B)
        self.assertEqual(div_toks, div_ref_toks)
        self.assertTrue(np.array_equal(div_logits, div_ref_logits),
                        "divergent restore max|dlogit|=%g" % float(np.abs(div_logits - div_ref_logits).max()))

        # 6. Different fingerprint: 0 tokens reused
        b.blocks = self._mkstore(fp="deadbeefdeadbeef")
        _, miss_start, _ = self._run_prompt(self.Bq)
        self.assertEqual(miss_start, 0)


if __name__ == "__main__":
    unittest.main()
