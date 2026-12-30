"""CPU unit tests for kindi/inkling2_convcache.py: BlockStore policy, stale-dir cleanup,
sizing, fingerprinting, and InklingBackend block-cache integration (no GPU required)."""
import os
import shutil
import tempfile
import unittest

import numpy as np

from kindi.inkling2_convcache import (
    BlockStore,
    capture_block,
    chain_keys,
    fingerprint,
    resolve_limits,
    restore_blocks,
    suggest_disk_mb,
    suggest_ram_mb,
)

MB = 1 << 20
B = 8
FP = "a" * 16


def block(seed, mb=1):
    return {
        "kv": np.full((mb * MB // 2,), seed % 251, np.uint8),
        "rings": np.full((mb * MB // 2,), (seed + 7) % 251, np.uint8),
    }


def toks(conv, n, prefix=()):
    return list(prefix) + [conv * 100000 + i for i in range(n * B - len(prefix))]


class Clock(object):
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        self.t += 1.0
        return self.t


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="kindi-convcache-")
        self.addCleanup(shutil.rmtree, self.d, True)
        self.clock = Clock()
        self.logs = []

    def store(self, ram=25, disk=1024, fp=FP, **kw):
        s = BlockStore(self.d, fp, B, ram * MB, disk * MB, log=lambda m: self.logs.append(m),
                       min_free=0, clock=self.clock, **kw)
        self.addCleanup(lambda: s.flush())
        return s

    def make(self, s, tokens):
        have = len(s.longest(tokens, len(tokens)))
        keys = chain_keys(tokens, B)
        for i, k in enumerate(keys):
            if i >= have:
                s.put(k, block(i), parent=keys[i - 1] if i else None)
        s.flush()

    def hit(self, s, tokens, times=1):
        n = 0
        for _ in range(times):
            n = len(s.longest(tokens, len(tokens)))
        return n

    def delta(self, s, tokens):
        h0 = s.health()
        n = len(s.longest(tokens, len(tokens)))
        h = s.health()
        return n, h["blocks_restored_ram"] - h0["blocks_restored_ram"], h["blocks_restored_disk"] - h0["blocks_restored_disk"]


class StoreSemantics(Base):
    def test_longest_prefix_and_prefix_len(self):
        s = self.store()
        T = toks(1, 5)
        self.make(s, T)
        other = T[:20] + [999] * 30
        self.assertEqual(s.prefix_len(other, len(other)), 2 * B)
        self.assertEqual(len(s.longest(other, len(other))), 2)
        self.assertEqual(s.prefix_len([7] * 40, 40), 0)
        self.assertEqual(len(s.longest(T, 24)), 3)

    def test_survives_restart_and_reads_from_disk(self):
        s = self.store()
        T = toks(1, 5)
        self.make(s, T)
        s2 = self.store()
        got = s2.longest(T, len(T))
        self.assertEqual(len(got), 5)
        self.assertEqual(int(got[3]["kv"][0]), 3)
        self.assertEqual(s2.health()["blocks_restored_disk"], 5)

    def test_other_fingerprint_and_tampered_file_rejected(self):
        s = self.store(fp="a" * 16)
        T = toks(1, 4)
        self.make(s, T)
        self.assertEqual(self.store(fp="b" * 16).longest(T, len(T)), [])
        # Copy a's blocks into c's directory: header fp mismatch must reject
        cdir = os.path.join(self.d, "c" * 16)
        os.makedirs(cdir, exist_ok=True)
        for n in os.listdir(s.dir):
            shutil.copy(os.path.join(s.dir, n), os.path.join(cdir, n))
        c = self.store(fp="c" * 16)
        self.assertEqual(c.longest(T, len(T)), [])
        self.assertGreater(c.health()["rejected"], 0)

    def test_corrupted_middle_block_truncates_chain_cleanly(self):
        s = self.store()
        T = toks(1, 4)
        self.make(s, T)
        keys = chain_keys(T, B)
        with open(os.path.join(s.dir, keys[2] + ".npz"), "wb") as f:
            f.write(b"corrupted")
        s2 = self.store()
        got = s2.longest(T, len(T))
        self.assertEqual(len(got), 2)
        self.assertEqual(s2.health()["rejected"], 1)


class ScanResistanceAndValue(Base):
    def test_long_chain_does_not_flush_small_resident_conversation(self):
        s = self.store(ram=25)
        small, big = toks(1, 2), toks(2, 40)
        self.make(s, small)
        self.hit(s, small, 2)
        self.make(s, big)
        self.assertEqual(self.delta(s, small), (2, 2, 0))
        self.hit(s, big, 3)
        h = s.health()
        self.assertGreaterEqual(h["read_through"], 3)
        self.assertEqual(self.delta(s, small), (2, 2, 0))
        self.assertLessEqual(h["ram_mb"], 25.01)

    def test_chain_that_fits_is_promoted_whole(self):
        s = self.store(ram=25)
        mid = toks(3, 10)
        self.make(s, mid)
        s2 = self.store(ram=25)
        self.assertEqual(self.delta(s2, mid), (10, 0, 10))
        self.assertEqual(self.delta(s2, mid), (10, 10, 0))
        self.assertEqual(s2.health()["read_through"], 0)

    def test_lowest_value_conversation_spills_to_disk(self):
        s = self.store(ram=4)
        A, Bc, C = toks(1, 2), toks(2, 2), toks(3, 2)
        self.make(s, A)
        self.make(s, Bc)
        self.hit(s, A, 5)
        self.hit(s, Bc, 2)
        self.make(s, C)
        self.assertEqual(s.health()["conversations_ram"], 2)
        self.hit(s, C, 3)
        self.assertEqual(self.delta(s, A), (2, 2, 0))
        self.assertEqual(self.delta(s, C), (2, 2, 0))
        self.assertEqual(self.delta(s, Bc), (2, 0, 2))
        self.assertGreaterEqual(s.health()["ram_evictions"], 1)

    def test_shared_prefix_survives_victim_eviction(self):
        s = self.store(ram=8)
        X = toks(1, 5)
        Y = toks(2, 5, prefix=X[:3 * B])
        self.make(s, X)
        self.make(s, Y)
        self.hit(s, Y, 4)
        self.hit(s, X, 1)
        Z = toks(3, 3)
        self.make(s, Z)
        self.hit(s, Z, 3)
        self.assertEqual(self.delta(s, Z), (3, 3, 0))
        self.assertEqual(self.delta(s, Y), (5, 5, 0))
        self.assertEqual(self.delta(s, X), (5, 3, 2))


class DiskEvictionAndParentKey(Base):
    def holes(self, s, convs):
        for t in convs:
            present = [s.has(k) for k in chain_keys(t, B)]
            self.assertEqual(present, sorted(present, reverse=True))

    def test_whole_cold_conversation_evicted_without_holes(self):
        s = self.store(ram=0, disk=7)
        P = toks(1, 2)
        A, Bc, C = toks(2, 4, prefix=P), toks(3, 4, prefix=P), toks(4, 2)
        self.make(s, A)
        self.make(s, Bc)
        self.hit(s, A)
        self.make(s, C)
        self.holes(s, [A, Bc, C])
        self.assertEqual(self.delta(s, A)[0], 4)
        self.assertEqual(self.delta(s, C)[0], 2)
        self.assertEqual(self.delta(s, Bc)[0], 2)
        self.assertLessEqual(s.health()["disk_mb"], 7.0)

    def test_parent_key_extends_older_conversation_and_forks(self):
        s = self.store(ram=0, disk=10)
        X, Y, W = toks(1, 5), toks(2, 4), toks(3, 3)
        self.make(s, X[:4 * B])
        self.make(s, Y)
        xk = chain_keys(X, B)
        s.put(xk[4], block(4), parent=xk[3])
        s.flush()
        self.assertEqual(s.health()["blocks_disk"], 9)
        self.hit(s, Y)
        self.make(s, W)
        self.assertFalse(s.has(xk[4]))
        self.assertEqual(self.delta(s, Y)[0], 4)

    def test_stale_fingerprint_dirs_reclaimed_when_needed(self):
        old_dir = os.path.join(self.d, "1" * 16)
        os.makedirs(old_dir, exist_ok=True)
        with open(os.path.join(old_dir, "0" * 24 + ".npz"), "wb") as f:
            f.write(b"x" * (3 * MB))
        keep_dir = os.path.join(self.d, "not-a-hex-dir")
        os.makedirs(keep_dir, exist_ok=True)
        with open(os.path.join(keep_dir, "keep.txt"), "wb") as f:
            f.write(b"keep")
        s = self.store(ram=0, disk=4)
        self.assertEqual(s.health()["stale_dirs"], 1)
        self.make(s, toks(1, 2))
        self.assertFalse(os.path.exists(old_dir))
        self.assertTrue(os.path.exists(keep_dir))
        self.assertGreater(s.health()["stale_reclaimed_mb"], 0)


class SizingAndFingerprint(Base):
    def test_sizing_precedence(self):
        self.assertEqual(suggest_ram_mb(40000), 4096)
        self.assertEqual(suggest_ram_mb(800), 0)
        self.assertEqual(suggest_disk_mb(500000), 65536)
        mi = os.path.join(self.d, "meminfo")
        with open(mi, "w") as f:
            f.write("MemAvailable: %d kB\n" % (8000 * 1024))
        usage = lambda p: type("U", (), {"free": 100000 << 20})()
        r = resolve_limits(self.d, None, None, None, None, meminfo=mi, usage=usage)
        self.assertEqual((r["ram"]["mb"], r["ram"]["source"], r["disk"]["mb"]), (2000, "default", 50000))
        r = resolve_limits(self.d, "0", "512", "100", None, meminfo=mi, usage=usage)
        self.assertEqual((r["ram"]["mb"], r["ram"]["source"], r["disk"]["mb"], r["disk"]["source"]),
                         (0, "env", 100, "env"))

    def test_fingerprint_tracks_layout_and_numerics(self):
        m = os.path.join(self.d, "model.gguf")
        with open(m, "wb") as f:
            f.write(b"GGUF" + b"\x00" * 1024)
        class FakeEng(object):
            mode = "gpu_pinned"
            maxb = 128
            def can_park(self): return True
            def park_bytes(self, pos, rings_only=False): return 4096
            def kv_range_bytes(self, lo, hi): return (hi - lo) * 32
        e1 = FakeEng()
        fp1 = fingerprint(e1, m, 1024)
        self.assertEqual(len(fp1), 16)
        self.assertEqual(fp1, fingerprint(e1, m, 1024))
        e1.maxb = 256
        self.assertNotEqual(fp1, fingerprint(e1, m, 1024))
        e1.maxb = 128
        self.assertNotEqual(fp1, fingerprint(e1, m, 512))


class MockEngineCaptureRestore(Base):
    """Tests capture_block / restore_blocks and InklingBackend._read wiring without a GPU."""

    def test_capture_and_restore_roundtrip_via_backend(self):
        class MockEngine(object):
            mode = "gpu_pinned"
            maxb = 4
            ctx = 256
            def __init__(self):
                self.pos = 0
                self.kv = np.zeros((256, 8), dtype=np.uint8)
                self.ring = np.zeros(16, dtype=np.uint8)
                self.prefill_calls = []
            def can_park(self): return True
            def park_bytes(self, pos, rings_only=False): return 16
            def kv_range_bytes(self, lo, hi): return (hi - lo) * 8
            def reset(self):
                self.pos = 0
                self.kv.fill(0)
                self.ring.fill(0)
            def prefill(self, ids, pos=None, progress=None, _prefix_only=False):
                if pos is not None:
                    self.pos = pos
                self.prefill_calls.append((self.pos, list(ids)))
                for t in ids:
                    self.kv[self.pos] = (t + self.pos) % 251
                    self.ring[:] = (self.ring + t) % 251
                    self.pos += 1
                if progress:
                    progress(len(ids))
                return int(self.ring[0])
            def step(self, tok):
                self.kv[self.pos] = (tok + self.pos) % 251
                self.ring[:] = (self.ring + tok) % 251
                self.pos += 1
                return int((int(self.kv[:self.pos].sum()) + int(self.ring.sum())) % 1000)
            def snapshot(self):
                return self.ring.copy(), self.pos
            def restore(self, snap):
                self.ring[:] = snap[0]
                self.pos = snap[1]
            def park(self, pos=None, rings_only=False):
                return self.ring.copy()
            def unpark(self, buf, pos, rings_only=False):
                self.ring[:] = buf
                self.pos = pos
            def capture_kv_range(self, lo, hi):
                return self.kv[lo:hi].reshape(-1).copy()
            def restore_kv_range(self, buf, lo, hi):
                self.kv[lo:hi] = buf.reshape(hi - lo, 8)

        from kindi.inkling2_gen import InklingBackend
        eng = MockEngine()
        # Construct InklingBackend without loading a real GGUF/tokenizer
        b = object.__new__(InklingBackend)
        b.eng = eng
        b.log = lambda m: self.logs.append(m)
        b.cached, b.snap, b.snap_state = [], [], None
        b.earlier_snap, b.earlier_state = [], None
        b.parked, b.park_max, b.park_mb, b.park_min = [], 0, 0, 1024
        b.repeat_logits, b.repeat_prompt = False, None
        b.blocks = BlockStore(self.d, FP, 8, 64 * MB, 64 * MB, log=b.log, min_free=0)
        self.addCleanup(lambda: b.blocks.flush())

        shared = list(range(10, 30))            # 20 tokens: 2 full blocks (16) + 4
        conv_a = shared + [100, 101, 102, 103]
        conv_b = shared + [200, 201, 202, 203]

        # Reference no-cache run on conv_b
        b_nocache = b.blocks
        b.blocks = None
        ref_tok, _, ref_start = b._read(conv_b, want_logits=False)
        self.assertEqual(ref_start, 0)
        b.cached, b.snap, b.snap_state = [], [], None

        # Enable block cache, run conv_a -> saves 2 blocks
        b.blocks = b_nocache
        b._read(conv_a, want_logits=False)
        b.blocks.flush()
        self.assertEqual(b.blocks.health()["blocks_saved"], 2)
        self.assertIn("conv_cache", b.health_extra())

        # Switch to conv_b (clear active/snap so block cache must supply the shared prefix)
        b.cached, b.snap, b.snap_state = [], [], None
        eng.prefill_calls.clear()
        got_tok, _, got_start = b._read(conv_b, want_logits=False)
        self.assertEqual(got_start, 16)
        self.assertEqual(got_tok, ref_tok)
        self.assertEqual(sum(len(ids) for _, ids in eng.prefill_calls), len(conv_b) - 16 - 1)


if __name__ == "__main__":
    unittest.main()
