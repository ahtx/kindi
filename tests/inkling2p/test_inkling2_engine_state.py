"""Phase 6 unit regressions for CUDA-graph generation state (CPU-only).

Run: python3 -m unittest tests.test_inkling2_engine_state -v
"""
from types import SimpleNamespace
import os
import unittest

from tests.inkling2p import have_cuda

import numpy as np

from kindi.inkling2p.engine import Engine


class GraphResetTests(unittest.TestCase):
    def make_engine(self, graph=False):
        e = object.__new__(Engine)
        e.xp = np
        e.s = SimpleNamespace(n_logical=1)
        e.k = [np.ones((2, 3), np.float16)]
        e.v = [np.ones((2, 3, 4), np.float16)]
        e.kconv = [np.ones((3, 2), np.float16)]
        e.vconv = [np.ones((3, 2), np.float16)]
        e.pconv = [np.ones((3, 2), np.float16)]
        e.mconv = [np.ones((3, 2), np.float16)]
        e.pos = 4
        if graph:
            e.gpos = 4
            e.pos_dev = np.array([4], np.int32)
        return e

    def test_reset_clears_graph_and_kv_positions(self):
        e = self.make_engine(graph=True)
        e.reset()
        self.assertEqual(e.pos, 0)
        self.assertEqual(e.gpos, 0)
        self.assertEqual(int(e.pos_dev[0]), 0)
        for state in (e.k[0], e.v[0], e.kconv[0], e.vconv[0], e.pconv[0], e.mconv[0]):
            self.assertFalse(np.any(state))

    def test_snapshot_restore_round_trips_cross_token_state(self):
        e = self.make_engine(graph=True)
        e.kv_caps = [2]
        e.logits_buf = np.arange(6, dtype=np.float32)
        st = e.snapshot()
        e.k[0].fill(9); e.v[0].fill(9)
        e.kconv[0].fill(9); e.vconv[0].fill(9)
        e.pconv[0].fill(9); e.mconv[0].fill(9)
        e.logits_buf.fill(9)
        e.restore(st)
        self.assertEqual(e.gpos, 4)
        self.assertTrue(np.array_equal(e.k[0], np.ones((2, 3), np.float16)))
        self.assertTrue(np.array_equal(e.v[0], np.ones((2, 3, 4), np.float16)))
        for state in (e.kconv[0], e.vconv[0], e.pconv[0], e.mconv[0], e.logits_buf):
            self.assertFalse(np.any(state == 9))

    def test_reset_without_graph_remains_supported(self):
        e = self.make_engine(graph=False)
        e.reset()
        self.assertEqual(e.pos, 0)
        self.assertFalse(hasattr(e, "gpos"))


@unittest.skipUnless(have_cuda(), "needs a CUDA device")
class HostKVGuardTests(unittest.TestCase):
    def test_pinned_allocation_rejects_insufficient_host_ram(self):
        import cupy as cp
        e = object.__new__(Engine)
        e.xp = cp
        e.s = SimpleNamespace(swa=4, swa_pattern=[False], n_logical=1)
        e.nkv, e.hd = 1, 2
        e.L = SimpleNamespace(mm=bytearray(1024))
        e.g = SimpleNamespace(data_start=0)
        e._host_available_bytes = staticmethod(lambda: 4096)
        os.environ["INK2_KV_TIER"] = "dram"
        with self.assertRaisesRegex(MemoryError, "pinned DRAM KV needs"):
            e._init_kv(1048576, slots=1)


if __name__ == "__main__":
    unittest.main()
