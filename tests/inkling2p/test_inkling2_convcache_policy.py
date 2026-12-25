"""Conversation-aware RAM/disk policy of kindi/inkling2_convcache.BlockStore. Host-only (no GPU): fake arrays,
public interfaces (longest / put / health / resolve_limits), real files under a temporary directory (INK2_TEST_TMP)."""
import os
import shutil
import tempfile
import unittest

import numpy as np

from kindi.inkling2p.convcache import (FORMAT_VERSION, BlockStore, chain_keys, resolve_limits, suggest_disk_mb,
                                      suggest_ram_mb)

MB = 1 << 20
B = 8
TMP_ROOT = os.environ.get("INK2_TEST_TMP") or tempfile.gettempdir()
FP = "a" * 16


def block(seed, mb=1):
    return {"gk0": np.full((mb * MB // 2,), seed % 251, np.uint8), "rk1": np.full((mb * MB // 2,), seed % 251, np.uint8)}


def toks(conv, n, prefix=()):
    """token ids of conversation `conv`: n blocks, optionally after a shared prefix of token ids"""
    return list(prefix) + [conv * 100000 + i for i in range(n * B - len(prefix))]


class Clock(object):
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        self.t += 1.0
        return self.t


class Base(unittest.TestCase):
    def setUp(self):
        os.makedirs(TMP_ROOT, exist_ok=True)
        self.d = tempfile.mkdtemp(dir=TMP_ROOT)
        self.addCleanup(shutil.rmtree, self.d, True)
        self.clock = Clock()
        self.logs = []

    def store(self, ram=25, disk=1024, fp=FP, **kw):
        s = BlockStore(self.d, fp, B, ram * MB, disk * MB, log=lambda m: self.logs.append(m), min_free=0,
                       clock=self.clock, **kw)
        self.addCleanup(lambda: s.flush())
        return s

    def make(self, s, tokens):
        """what the server does for a request: longest() opens the conversation, put() adds the new blocks"""
        have = len(s.longest(tokens, len(tokens)))
        for i, k in enumerate(chain_keys(tokens, B)):
            if i >= have:
                s.put(k, block(i))
        s.flush()

    def hit(self, s, tokens, times=1):
        for _ in range(times):
            n = len(s.longest(tokens, len(tokens)))
        return n

    def delta(self, s, tokens):
        h0 = s.health()
        n = len(s.longest(tokens, len(tokens)))
        h = s.health()
        return n, h["blocks_restored_ram"] - h0["blocks_restored_ram"], h["blocks_restored_disk"] - h0["blocks_restored_disk"]


class ScanResistance(Base):
    def test_long_chain_does_not_flush_small_resident_conversation(self):
        s = self.store(ram=25)
        small, big = toks(1, 2), toks(2, 54)
        self.make(s, small)
        self.hit(s, small, 2)
        self.make(s, big)                          # 54 puts through a 25-block tier
        self.assertEqual(self.delta(s, small), (2, 2, 0), "the small conversation is still served from RAM")
        self.hit(s, big, 3)                        # restore the 54-block chain: read-through from disk
        h = s.health()
        self.assertGreaterEqual(h["read_through"], 3)
        self.assertEqual(self.delta(s, small), (2, 2, 0), "small conversation survived the long-chain scans")
        self.assertEqual(self.delta(s, big)[0], 54)
        self.assertLessEqual(h["ram_mb"], 25.01)
        self.assertEqual(h["conversations_ram"], 1)

    def test_chain_that_fits_is_promoted_whole_and_hits_ram(self):
        s = self.store(ram=25)
        mid = toks(3, 10)
        self.make(s, mid)
        s2 = self.store(ram=25)                    # restart: empty RAM
        self.assertEqual(self.delta(s2, mid), (10, 0, 10))
        self.assertEqual(self.delta(s2, mid), (10, 10, 0), "promoted whole by the first restore")
        self.assertEqual(s2.health()["read_through"], 0)


class ValueSpill(Base):
    def test_lowest_value_conversation_spills_to_disk(self):
        s = self.store(ram=4)
        A, Bc, C = toks(1, 2), toks(2, 2), toks(3, 2)
        self.make(s, A)
        self.make(s, Bc)
        self.hit(s, A, 5)
        self.hit(s, Bc, 2)
        self.make(s, C)                            # new, never hit: cannot displace anything worth more
        self.assertEqual(s.health()["conversations_ram"], 2)
        self.hit(s, C, 3)                          # now worth more than B, less than A
        self.assertEqual(self.delta(s, A), (2, 2, 0))
        self.assertEqual(self.delta(s, C), (2, 2, 0))
        self.assertEqual(self.delta(s, Bc), (2, 0, 2), "B (lowest value) was spilled: disk-only")
        self.assertGreaterEqual(s.health()["ram_evictions"], 1)


class SharedPrefix(Base):
    def test_shared_prefix_blocks_stay_while_any_resident_conversation_needs_them(self):
        s = self.store(ram=8)
        X = toks(1, 5)
        Y = toks(2, 5, prefix=X[:3 * B])           # shares 3 blocks with X
        self.make(s, X)
        self.make(s, Y)
        self.hit(s, Y, 4)
        self.hit(s, X, 1)
        Z = toks(3, 3)
        self.make(s, Z)
        self.hit(s, Z, 3)                          # needs 3 blocks of the 1 free: X (lowest value) must go
        self.assertEqual(self.delta(s, Z), (3, 3, 0))
        self.assertEqual(self.delta(s, Y), (5, 5, 0), "Y's shared prefix survived X's eviction")
        self.assertEqual(self.delta(s, X)[0], 5)
        self.assertEqual(self.delta(s, X)[2], 2, "only X's private tail was spilled")


class DiskEviction(Base):
    def holes(self, s, convs):
        for t in convs:
            present = [s.has(k) for k in chain_keys(t, B)]
            self.assertEqual(present, sorted(present, reverse=True), "hole in a chain: %s" % present)

    def test_whole_cold_conversation_is_evicted_and_no_chain_has_a_hole(self):
        s = self.store(ram=0, disk=7)              # 6 one-MB blocks fit
        P = toks(1, 2)
        A, Bc, C = toks(2, 4, prefix=P), toks(3, 4, prefix=P), toks(4, 2)
        self.make(s, A)
        self.make(s, Bc)                           # 6 blocks on disk: A and B share 2
        self.hit(s, A)                             # A is warmer than B
        self.make(s, C)                            # 8 blocks wanted: a whole conversation must go
        self.holes(s, [A, Bc, C])
        self.assertEqual(self.delta(s, A)[0], 4)
        self.assertEqual(self.delta(s, C)[0], 2)
        self.assertEqual(self.delta(s, Bc)[0], 2, "B lost only its private tail; the shared prefix stays for A")
        self.assertGreaterEqual(s.health()["disk_evictions"], 1)
        self.assertLessEqual(s.health()["disk_mb"], 7.0)


class ParentKey(Base):
    """put(key, arr, parent=): the chain is the caller's, not inferred from the order of longest()/put() calls. A request that
    continues a parked or active engine state never calls longest(), so the store's active conversation may be another one."""

    def blocks_of(self, tokens, a, b=None):
        return chain_keys(tokens, B)[a:b]

    def extend(self, s, tokens, i, parent=True):
        keys = chain_keys(tokens, B)
        if parent:
            s.put(keys[i], block(i), parent=keys[i - 1] if i else None)
        else:
            s.put(keys[i], block(i))
        s.flush()

    def test_continuing_an_older_conversation_extends_that_chain_not_the_last_active_one(self):
        s = self.store(ram=0, disk=10)             # 9 one-MB blocks fit
        X, Y, W = toks(1, 5), toks(2, 4), toks(3, 3)
        self.make(s, X[:4 * B])                    # X0..X3
        self.make(s, Y)                            # Y0..Y3: Y is now the store's active conversation
        self.extend(s, X, 4)                       # X continues from a parked state: X4 follows X3
        self.assertEqual(s.health()["blocks_disk"], 9)
        self.hit(s, Y)                             # Y is the warmer conversation
        self.make(s, W)                            # 12 blocks wanted: the coldest whole conversation (X) must go
        h = s.health()
        self.assertFalse(s.has(chain_keys(X, B)[4]), "X4 belongs to X and goes with it")
        self.assertEqual(h["blocks_disk"], 7)      # Y 4 + W 3
        self.assertEqual(self.delta(s, Y)[0], 4)

    def test_without_a_parent_the_old_inference_still_applies(self):
        s = self.store(ram=0, disk=10)
        X, Y, W = toks(1, 5), toks(2, 4), toks(3, 3)
        self.make(s, X[:4 * B])
        self.make(s, Y)
        self.extend(s, X, 4, parent=False)         # legacy call: lands in Y's chain
        self.hit(s, Y)
        self.make(s, W)
        self.assertTrue(s.has(chain_keys(X, B)[4]), "the inferred chain put X4 into Y's conversation")

    def test_a_block_with_a_parent_inside_a_longer_chain_forks_it(self):
        s = self.store(ram=0, disk=8)              # 7 blocks fit
        A, F, W = toks(1, 4), toks(1, 2) + toks(9, 4)[2 * B:], toks(3, 3)
        self.make(s, A)
        self.assertEqual(chain_keys(A, B)[:2], chain_keys(F, B)[:2])
        for i in (2, 3):
            self.extend(s, F, i)                   # F2, F3 follow A1
        self.assertEqual(s.health()["conversations"], 2, "the fork is a conversation of its own")
        self.hit(s, A)                             # A is warmer than the fork
        self.make(s, W)                            # 9 blocks wanted
        fk = chain_keys(F, B)
        self.assertFalse(s.has(fk[2]) or s.has(fk[3]), "the fork's own blocks went first")
        self.assertEqual(self.delta(s, A)[0], 4, "the shared prefix stays with A")

    def test_block_zero_starts_a_new_conversation(self):
        s = self.store(ram=0, disk=7)              # 6 blocks fit
        X, Z, W = toks(1, 3), toks(2, 2), toks(3, 3)
        self.make(s, X)
        self.hit(s, X)                             # X is active and warm
        self.extend(s, Z, 0)                       # Z0: not part of X
        self.extend(s, Z, 1)
        self.assertEqual(s.health()["conversations"], 2, "Z is not appended to X")
        self.hit(s, X)                             # X warmer than the Z conversation
        self.make(s, W)                            # 8 blocks wanted: Z (coldest) must go whole
        self.assertFalse(s.has(chain_keys(Z, B)[0]) or s.has(chain_keys(Z, B)[1]))
        self.assertEqual(self.delta(s, X)[0], 3)


class ConfigDefaults(unittest.TestCase):
    """The shipped defaults of conv_ram_mb / conv_disk_mb are empty (= suggested at start): the config loader must accept them
    (kindi serve with no config file crashed with int('') before)."""

    def test_default_config_loads_and_empty_means_suggested(self):
        from kindi import config as C
        cfg = C.load(None, {})
        self.assertEqual((cfg["conv_ram_mb"], cfg["conv_disk_mb"]), ("", ""))
        lim = resolve_limits("/nonexistent/x", None, cfg["conv_ram_mb"], None, cfg["conv_disk_mb"])
        self.assertEqual((lim["ram"]["source"], lim["disk"]["source"]), ("default", "default"))
        cfg = C.load(None, {"conv_ram_mb": 512, "conv_disk_mb": 4096})
        lim = resolve_limits("/nonexistent/x", None, cfg["conv_ram_mb"], None, cfg["conv_disk_mb"])
        self.assertEqual((lim["ram"]["mb"], lim["ram"]["source"], lim["disk"]["mb"]), (512, "config", 4096))

    def test_other_integer_keys_still_reject_an_empty_value(self):
        from kindi import config as C
        with self.assertRaises(ValueError):
            C.load(None, {"port": ""})


class Sizes(Base):
    def meminfo(self, kb):
        p = os.path.join(self.d, "meminfo")
        with open(p, "w") as f:
            f.write("MemTotal: 65000000 kB\nMemAvailable: %d kB\n" % kb)
        return p

    class U(object):
        def __init__(self, free_mb):
            self.free = free_mb << 20

        def __call__(self, p):
            return self

    def test_suggestions(self):
        self.assertEqual(suggest_ram_mb(40000), 4096)
        self.assertEqual(suggest_ram_mb(7600), 1900)
        self.assertEqual(suggest_ram_mb(800), 0, "low MemAvailable: RAM tier off")
        self.assertEqual(suggest_disk_mb(500000), 65536)
        self.assertEqual(suggest_disk_mb(100000), 50000)

    def test_precedence_env_over_config_over_default(self):
        mi, us = self.meminfo(8000 * 1024), self.U(100000)
        r = resolve_limits(self.d, None, None, None, None, meminfo=mi, usage=us)
        self.assertEqual((r["ram"]["mb"], r["ram"]["source"], r["disk"]["mb"], r["disk"]["source"]),
                         (2000, "default", 50000, "default"))
        r = resolve_limits(self.d, None, "512", "", "1000", meminfo=mi, usage=us)
        self.assertEqual((r["ram"]["mb"], r["ram"]["source"], r["disk"]["mb"], r["disk"]["source"]),
                         (512, "config", 1000, "config"))
        r = resolve_limits(self.d, "2048", "512", "65536", "1000", meminfo=mi, usage=us)
        self.assertEqual((r["ram"]["mb"], r["ram"]["source"], r["disk"]["mb"], r["disk"]["source"]),
                         (2048, "env", 65536, "env"))
        self.assertEqual(r["ram"]["suggested_mb"], 2000, "the suggestion is reported next to the explicit value")
        r = resolve_limits(self.d, "0", "512", None, None, meminfo=mi, usage=us)
        self.assertEqual((r["ram"]["mb"], r["ram"]["source"]), (0, "env"), "an explicit 0 wins over the suggestion")

    def test_health_reports_suggested_effective_and_source(self):
        lim = resolve_limits(self.d, "6", None, None, "20", meminfo=self.meminfo(8000 * 1024), usage=self.U(100000))
        s = self.store(ram=lim["ram"]["mb"], disk=lim["disk"]["mb"], sizing=lim)
        h = s.health()
        self.assertEqual((h["ram_suggested_mb"], h["ram_effective_mb"], h["ram_source"]), (2000, 6, "env"))
        self.assertEqual((h["disk_suggested_mb"], h["disk_source"]), (50000, "config"))
        self.assertEqual(h["disk_effective_mb"], 20)
        for k in ("ram_limit_mb", "disk_limit_mb", "ram_hits", "disk_hits", "blocks_restored", "blocks_restored_disk",
                  "blocks_restored_ram", "conversations", "conversations_ram", "conversations_disk", "read_through",
                  "ram_evictions", "disk_evictions", "stale_dirs_mb", "restore_s_saved_est", "hits", "fingerprint"):
            self.assertIn(k, h)


class StaleDirs(Base):
    def raw_dir(self, name, files=3, age=0):
        p = os.path.join(self.d, name)
        os.makedirs(p, exist_ok=True)
        for i in range(files):
            with open(os.path.join(p, "%024d.npz" % i), "wb") as f:
                f.write(b"x" * MB)
        t = 1_600_000_000 + age
        os.utime(p, (t, t))
        return p

    def test_reclaims_oldest_stale_first_only_when_needed_and_nothing_else(self):
        old = self.raw_dir("b" * 16, age=1)
        new = self.raw_dir("c" * 16, age=2)
        notes = self.raw_dir("notes", age=0)                    # not a fingerprint dir name: never a candidate
        mixed = self.raw_dir("d" * 16, age=0)                   # fingerprint-shaped but holds a foreign file
        with open(os.path.join(mixed, "keep.txt"), "w") as f:
            f.write("mine")
        outside = tempfile.mkdtemp(dir=TMP_ROOT)
        self.addCleanup(shutil.rmtree, outside, True)
        with open(os.path.join(outside, "precious.npz"), "wb") as f:
            f.write(b"y" * MB)
        os.symlink(outside, os.path.join(self.d, "e" * 16))      # fingerprint-shaped symlink out of the root
        s = self.store(ram=0, disk=10)
        self.assertTrue(os.path.isdir(old) and os.path.isdir(new), "nothing is deleted at startup")
        h = s.health()
        self.assertEqual((h["stale_dirs"], h["stale_dirs_mb"]), (2, 6.0))
        self.make(s, toks(1, 3))                                 # 6 stale + 3 = 9 MB of 10: still fits
        self.assertTrue(os.path.isdir(old) and os.path.isdir(new))
        self.make(s, toks(2, 2))                                 # the 4th block does not fit: reclaim
        self.assertFalse(os.path.exists(old), "oldest stale dir reclaimed first")
        self.assertTrue(os.path.isdir(new), "only as much as needed")
        self.assertTrue(os.path.isdir(notes) and os.path.exists(os.path.join(mixed, "keep.txt")))
        self.assertTrue(os.path.exists(os.path.join(outside, "precious.npz")), "nothing outside the root is touched")
        self.assertEqual(self.delta(s, toks(1, 3))[0], 3)
        self.assertEqual(self.delta(s, toks(2, 2))[0], 2)
        self.assertEqual(len(os.listdir(s.dir)), 5, "the current fingerprint dir is intact")
        h = s.health()
        self.assertEqual(h["stale_reclaimed_mb"], 3.0)
        self.assertTrue(any(("b" * 16) in m and "3.0 MiB" in m for m in self.logs), "each deletion is logged with its size")


class Exactness(Base):
    def test_restore_is_byte_identical_from_ram_disk_and_read_through(self):
        rng = np.random.RandomState(7)
        blocks = [{"gk0": rng.randn(3000).astype(np.float32), "gv0": rng.randint(-128, 127, 5000).astype(np.int8),
                   "kconv0": rng.randn(129).astype(np.float16)} for _ in range(4)]
        t = toks(1, 4)
        s = self.store(ram=64)
        s.longest(t, len(t))
        for k, b in zip(chain_keys(t, B), blocks):
            s.put(k, {n: a.copy() for n, a in b.items()})
        s.flush()
        for name, store in (("ram", s), ("disk", self.store(ram=64)), ("read-through", self.store(ram=0))):
            got = store.longest(t, len(t))
            self.assertEqual(len(got), 4, name)
            for g, b in zip(got, blocks):
                self.assertEqual(sorted(g), sorted(b))
                for n in b:
                    self.assertEqual((g[n].dtype, g[n].shape), (b[n].dtype, b[n].shape), name)
                    self.assertEqual(g[n].tobytes(), b[n].tobytes(), name)
        self.assertEqual(s.health()["blocks_restored_disk"], 0)


class ExistingFiles(Base):
    def write_old(self, key, seed, age):
        import json
        d = os.path.join(self.d, FP)
        os.makedirs(d, exist_ok=True)
        hdr = np.frombuffer(json.dumps({"fp": FP, "format": FORMAT_VERSION, "key": key, "B": B}).encode(), np.uint8)
        p = os.path.join(d, key + ".npz")
        with open(p, "wb") as f:
            np.savez(f, __hdr=hdr, **block(seed))
        os.utime(p, (1_600_000_000 + age, 1_600_000_000 + age))

    def test_blocks_written_by_the_previous_version_load_and_regroup(self):
        t = toks(1, 4)
        for i, k in enumerate(chain_keys(t, B)):
            self.write_old(k, i, i)
        s = self.store(ram=25)
        h = s.health()
        self.assertEqual((h["blocks_disk"], h["conversations_legacy"]), (4, 4))
        got = s.longest(t, len(t))
        self.assertEqual([int(g["gk0"][0]) for g in got], [0, 1, 2, 3])
        h = s.health()
        self.assertEqual((h["conversations"], h["conversations_legacy"]), (1, 0), "regrouped into its chain")
        self.assertEqual(self.delta(s, t), (4, 4, 0))

    def test_unregrouped_legacy_blocks_are_evicted_oldest_first_when_space_is_needed(self):
        for i in range(4):
            self.write_old("%024d" % i, i, i)
        s = self.store(ram=0, disk=5)
        self.make(s, toks(9, 2))                                 # 6 blocks wanted in 5 MB: the oldest legacy go
        self.assertFalse(os.path.exists(os.path.join(s.dir, "%024d.npz" % 0)))
        self.assertTrue(os.path.exists(os.path.join(s.dir, "%024d.npz" % 3)))
        self.assertEqual(self.delta(s, toks(9, 2))[0], 2)


if __name__ == "__main__":
    unittest.main()
