"""Tiered block prefix cache (kindi/inkling2_convcache.py): store semantics on the CPU, resume exactness on the P4.

GPU class: INK2_GPU_TESTS=1, pack ~/.kindi/pack-gsq (INK2_TEST_PACK), ctx 8192; one GPU class per process.
"""
import os
import shutil
import tempfile
import unittest

from tests.inkling2p import long_text

import numpy as np

from kindi.inkling2p.convcache import BlockStore, chain_keys

PACK = os.environ.get("INK2_TEST_PACK", os.path.expanduser("~/.kindi/pack-gsq"))
GPU = os.environ.get("INK2_GPU_TESTS", "") == "1"
MB = 1 << 20


def block(seed, mb=1):
    return {"gk0": np.full((mb * MB // 2,), seed, np.uint8), "rk1": np.full((mb * MB // 2,), seed, np.uint8)}


class StoreSemantics(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self.T = list(range(1, 5 * 8 + 1))        # B = 8: five blocks

    def store(self, fp="a" * 16, ram=64, disk=64):
        return BlockStore(self.d, fp, 8, ram * MB, disk * MB, log=lambda *a: None, min_free=0)

    def fill(self, s, tokens, n=None):
        s.longest(tokens, len(tokens))                  # the server opens the conversation (longest) before it put()s its blocks
        for i, k in enumerate(chain_keys(tokens, 8)[:n]):
            s.put(k, block(i))
        s.flush()

    def test_longest_prefix_of_another_conversation(self):
        s = self.store()
        self.fill(s, self.T)
        other = self.T[:20] + [999] * 30               # shares 2 full blocks, diverges mid-block 3
        self.assertEqual(len(s.longest(other, len(other))), 2)
        self.assertEqual(len(s.longest([7] * 40, 40)), 0)
        self.assertEqual(len(s.longest(self.T, 24)), 3, "max_tokens bounds the chain")

    def test_survives_restart_and_reads_from_disk(self):
        s = self.store()
        self.fill(s, self.T)
        s2 = self.store()                               # a new process: empty RAM
        got = s2.longest(self.T, 40)
        self.assertEqual(len(got), 5)
        self.assertEqual(int(got[3]["gk0"][0]), 3)
        self.assertEqual(s2.health()["blocks_restored_disk"], 5)

    def test_other_fingerprint_is_never_read(self):
        self.fill(self.store("a" * 16), self.T)
        s = self.store("b" * 16)
        self.assertEqual(s.longest(self.T, 40), [])
        self.assertEqual(s.health()["blocks_disk"], 0)

    def test_stale_file_under_the_right_name_is_rejected(self):
        s = self.store("a" * 16)
        self.fill(s, self.T)
        os.makedirs(os.path.join(self.d, "c" * 16), exist_ok=True)
        for n in os.listdir(s.dir):                    # copy a's files into c's directory: header fp says "a"
            shutil.copy(os.path.join(s.dir, n), os.path.join(self.d, "c" * 16, n))
        c = self.store("c" * 16)
        self.assertEqual(c.longest(self.T, 40), [])
        self.assertGreater(c.health()["rejected"], 0)

    def test_disk_lru_evicts_the_oldest_conversation(self):
        s = self.store(ram=1, disk=4)                   # RAM 1 MB, disk 4 MB: three 1 MB blocks fit, six do not
        old, new = self.T, [500 + t for t in self.T]
        self.fill(s, old, 3)
        self.fill(s, new, 3)
        self.assertEqual(len(s.longest(new, 40)), 3)
        self.assertEqual(len(self.store(ram=1, disk=4).longest(old, 40)), 0, "the oldest blocks are evicted from disk")
        self.assertLessEqual(s.health()["disk_mb"], 4.01)

    def test_ram_lru_keeps_recent_and_falls_back_to_disk(self):
        s = self.store(ram=2, disk=64)
        self.fill(s, self.T)
        h = s.health()
        self.assertLessEqual(h["ram_mb"], 2.01)
        self.assertEqual(h["blocks_disk"], 5)
        self.assertEqual(len(s.longest(self.T, 40)), 5)
        self.assertGreater(s.health()["blocks_restored_disk"], 0)


_KINDI = []


def shared_kindi():
    """one engine for every GPU class of this file: a second engine in the same process does not fit the card / the host
    headroom (the first class's graphs and pinned memory outlive its tearDownClass), so ResumeExactness / ResumeBigWindows share it"""
    if not _KINDI:
        from kindi.server import Kindi
        _KINDI.append(Kindi({"inkling_engine": "p4", "pack": PACK, "ctx": 8192}, log=lambda *a, **kw: None))
    return _KINDI[0]


def tearDownModule():
    import gc
    _KINDI.clear()
    gc.collect()


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class ResumeExactness(unittest.TestCase):
    B = 256

    @classmethod
    def setUpClass(cls):
        cls.K = shared_kindi()
        cls.b = cls.K.nanbeige
        cls.d = tempfile.mkdtemp()
        tok = cls.b.tok
        shared = "You are a careful coding agent. Follow AGENTS.md. " * 60
        cls.S = [int(t) for t in tok.encode(shared)][:2 * cls.B + 100]        # 2 full blocks + 100 tokens
        cls.A = cls.S + [int(t) for t in tok.encode(" Task A: summarise the repo layout in one line.")]
        cls.Bq = cls.S + [int(t) for t in tok.encode(" Task B: list the three biggest risks of caching.")]

    @classmethod
    def tearDownClass(cls):
        import gc
        shutil.rmtree(cls.d, True)
        cls.K = cls.b = None
        gc.collect()

    def mkstore(self, **kw):
        from kindi.inkling2p.convcache import BlockStore, fingerprint
        fp = kw.pop("fp", None) or fingerprint(self.b.eng, self.b.man.get("model_path"), self.B)
        return BlockStore(self.d, fp, self.B, 1 << 30, 1 << 30, log=lambda *a: None, min_free=0)

    def run_prompt(self, ids, n=6):
        """prefill via the backend's own _prepare_prompt, then n greedy tokens: (logits, start, tokens)"""
        import cupy as cp
        b = self.b
        b.park_max = 0
        b.active_tokens = []
        logits, start, _, _ = b._prepare_prompt(ids)
        first = cp.asnumpy(logits).astype(np.float32).copy()
        out, lg = [], first
        for _ in range(n):
            t = int(np.argmax(lg))
            out.append(t)
            lg = cp.asnumpy(b.eng.replay(t)).astype(np.float32).copy()
        b.active_tokens = []
        return first, start, out

    def assertSame(self, ref, got):
        r, g = ref[0], got[0]
        self.assertEqual(int(np.argmax(r)), int(np.argmax(g)))
        self.assertEqual(set(np.argsort(r)[-5:]), set(np.argsort(g)[-5:]))
        self.assertLess(float(np.abs(r - g).max()), 5e-3 * float(np.abs(r).max()))
        self.assertEqual(ref[2], got[2], "greedy text differs")
        self.__class__.bitwise = bool((r == g).all())

    def test_resume_ram_disk_and_fallbacks(self):
        b = self.b
        b.blocks = None
        ref = self.run_prompt(self.Bq)                           # fresh full prefill, no cache
        self.assertEqual(ref[1], 0)
        b.blocks = self.mkstore()
        self.run_prompt(self.A)                                  # conversation A fills the store
        b.blocks.flush()
        self.assertEqual(b.blocks.health()["blocks_saved"], 2)   # 2 full blocks of A
        ram = self.run_prompt(self.Bq)                           # a DIFFERENT conversation, RAM hit
        self.assertEqual(ram[1], 2 * self.B, "restored the shared prefix (mid-block divergence -> last full block)")
        self.assertSame(ref, ram)
        # a new process: empty RAM, blocks come from the NVMe tier
        b.blocks = self.mkstore()
        dsk = self.run_prompt(self.Bq)
        self.assertEqual(dsk[1], 2 * self.B)
        self.assertGreater(b.blocks.health()["blocks_restored_disk"], 0)
        self.assertSame(ref, dsk)
        # another fingerprint (say KV format changed): nothing is loaded
        b.blocks = self.mkstore(fp="deadbeefdeadbeef")
        self.assertEqual(self.run_prompt(self.Bq)[1], 0)
        # divergence inside block 2: only block 1 is reused
        b.blocks = self.mkstore()
        div = self.S[:self.B + 40] + [int(t) for t in b.tok.encode(" divergent")] + self.S[self.B + 50:]
        self.assertEqual(self.run_prompt(div)[1], self.B)


@unittest.skipUnless(GPU, "GPU-gated: set INK2_GPU_TESTS=1 on the P4 target")
class ResumeBigWindows(unittest.TestCase):
    """B = 1024 blocks captured while the prompt runs through the adaptive 512-row (staged, tiled natt_*) windows, restored on a second
    prompt that shares the first 2048 tokens. Both prompts see the same window schedule (512-row windows from 0 and again after the
    restored prefix, >= 512 rows left), so the next-token logits must be BITWISE equal to the no-cache path."""
    B = 1024

    @classmethod
    def setUpClass(cls):
        cls.K = shared_kindi()
        cls.b = cls.K.nanbeige
        cls.d = tempfile.mkdtemp()
        text = long_text()
        ids = [int(t) for t in cls.b.tok.encode(text)]
        assert len(ids) > 5200, len(ids)
        cls.S = ids[:2048 + 100]                              # 2 full blocks + 100 shared tokens
        cls.A = cls.S + ids[3000:3000 + 600]
        cls.Bq = cls.S + ids[4200:4200 + 600]                 # diverges inside block 3; 700 rows left after the restore: 512 + 188

    @classmethod
    def tearDownClass(cls):
        import gc
        shutil.rmtree(cls.d, True)
        cls.K = cls.b = None
        gc.collect()

    def run_prompt(self, ids):
        import cupy as cp
        b, e = self.b, self.b.eng
        b.park_max = 0
        b.active_tokens = []
        sizes = []
        orig = e.prefill_rows
        e.prefill_rows = lambda toks, **kw: (sizes.append(len(toks)), orig(toks, **kw))[1]
        try:
            nk = e._natk
            c0 = nk.tiled_calls
            logits, start, _, _ = b._prepare_prompt(ids)
            out = cp.asnumpy(logits).astype(np.float32).copy()
            tiled = nk.tiled_calls - c0
        finally:
            del e.prefill_rows
        b.active_tokens = []
        return out, start, sizes, tiled

    def test_restore_after_512_row_windows_is_bitwise_the_no_cache_path(self):
        from kindi.inkling2p.convcache import BlockStore, fingerprint
        b = self.b
        b.blocks = None
        ref = self.run_prompt(self.Bq)                                   # no cache: 512-row windows all the way
        self.assertEqual(ref[1], 0)
        self.assertEqual(ref[2][:4], [512] * 4)
        self.assertGreater(ref[3], 0, "the tiled kernels must run")
        fp = fingerprint(b.eng, b.man.get("model_path"), self.B)
        b.blocks = BlockStore(self.d, fp, self.B, 1 << 30, 1 << 30, log=lambda *a: None, min_free=0)
        a = self.run_prompt(self.A)                                      # fills the store while prefilling
        b.blocks.flush()
        self.assertEqual(a[2][:4], [512] * 4)
        self.assertEqual(b.blocks.health()["blocks_saved"], 2)
        got = self.run_prompt(self.Bq)                                   # restore 2048, prefill the rest
        self.assertEqual(got[1], 2 * self.B)
        self.assertEqual(got[2], [512, 188], "only the divergent tail (700 rows) is prefilled: a 512-row window, then 188")
        self.assertEqual(ref[2][4:], [512, 188], "the no-cache path has the same window schedule over the tail")
        self.assertTrue((ref[0] == got[0]).all(), "max|dlogit| %g" % float(np.abs(ref[0] - got[0]).max()))
        b.blocks = None


if __name__ == "__main__":
    unittest.main()
