"""CPU regressions for exact Inkling verify/commit transactions."""
from types import MethodType, SimpleNamespace
import unittest

import numpy as np

from kindi.inkling2p.engine import VERIFY_ROWS, Engine


class RecordingGraph:
    def __init__(self):
        self.positions = []

    def launch(self):
        self.positions.append(0)


class GraphPositionAuthorityTests(unittest.TestCase):
    def make_engine(self, slots=1):
        e = object.__new__(Engine)
        e.xp = np
        e.s = SimpleNamespace(n_logical=1)
        e.max_ctx = 16
        e.kv_caps = [8]
        e.bk = [np.arange(slots * 8, dtype=np.float16).reshape(slots, 8, 1, 1)]
        e.bv = [e.bk[0] + 100]
        e.k = [a[0] for a in e.bk]
        e.v = [a[0] for a in e.bv]
        e.bkconv = [np.zeros((slots, 3, 1), np.float16)]
        e.bvconv = [np.zeros((slots, 3, 1), np.float16)]
        e.bpconv = [np.zeros((slots, 3, 1), np.float16)]
        e.bmconv = [np.zeros((slots, 3, 1), np.float16)]
        for key in ("kconv", "vconv", "pconv", "mconv"):
            setattr(e, key, [getattr(e, "b" + key)[0]])
        e.bpos_dev = np.zeros(slots, np.int32)
        e.pos = e.gpos = 4
        e.pos_dev = np.array([4], np.int32)
        e.bpos_dev[0] = 1
        e.logits_buf = np.arange(3, dtype=np.float32)
        e.dspark_taps = np.arange(12, dtype=np.float32).reshape(4, 3)
        e.tok_dev = np.zeros(1, np.int32)
        e.graph = RecordingGraph()
        return e

    def test_replay_mirrors_graph_position_into_batch_position(self):
        e = self.make_engine()
        seen = []
        e.graph.launch = lambda: seen.append(int(e.pos_dev[0]))
        e.replay(11)
        self.assertEqual(seen, [4])
        self.assertEqual(e.gpos, 5)
        self.assertEqual(int(e.bpos_dev[0]), 5)


    def test_snapshot_uses_graph_position_for_slot_zero(self):
        e = self.make_engine()
        st = e.snapshot()
        self.assertEqual(st["pos"], 4)
        self.assertEqual(st["k"][0].shape[0], 5)

    def test_copy_slot_uses_graph_position_for_source_zero(self):
        e = self.make_engine(slots=2)
        e.bk[0][1].fill(9)
        e.bv[0][1].fill(9)
        e.copy_slot(1, 0)
        self.assertTrue(np.array_equal(e.bk[0][1, :5], e.bk[0][0, :5]))
        self.assertTrue(np.array_equal(e.bv[0][1, :5], e.bv[0][0, :5]))
        self.assertEqual(int(e.bpos_dev[1]), 4)

    def test_restore_keeps_all_position_fields_consistent(self):
        e = self.make_engine()
        st = e.snapshot()
        st["pos"] = 6
        e.gpos = e.pos = 2
        e.pos_dev[0] = e.bpos_dev[0] = 2
        e.restore(st)
        self.assertEqual((e.pos, e.gpos), (6, 6))
        self.assertEqual((int(e.pos_dev[0]), int(e.bpos_dev[0])), (6, 6))


class VerifyTransactionTests(unittest.TestCase):
    def make_engine(self, p0=2):
        e = object.__new__(Engine)
        e.xp = np
        e.s = SimpleNamespace(n_logical=2)
        e.max_ctx = 16
        e.kv_caps = [4, 6]
        e.bk = [np.arange(cap, dtype=np.float16).reshape(1, cap, 1, 1) + 1000 * il
                for il, cap in enumerate(e.kv_caps)]
        e.bv = [a + 100 for a in e.bk]
        e.k = [a[0] for a in e.bk]
        e.v = [a[0] for a in e.bv]
        for key, base in (("kconv", 1), ("vconv", 10),
                          ("pconv", 100), ("mconv", 1000)):
            batched = [np.full((1, 3, 2), base + il, np.float16)
                       for il in range(e.s.n_logical)]
            setattr(e, "b" + key, batched)
            setattr(e, key, [a[0] for a in batched])
        e.bpos_dev = np.array([0], np.int32)
        e.pos = e.gpos = p0
        e.pos_dev = np.array([p0], np.int32)
        e.logits_buf = np.arange(128, dtype=np.float32)
        e.dspark_taps = np.arange(12, dtype=np.float32).reshape(4, 3)
        e._active_verify = None
        e.replayed = []
        e.dev_ex = {("sentinel",): np.array([7], np.float16)}
        e.ex_hit = 0

        def replay(self, tok):
            p = int(e.gpos)
            e.replayed.append(int(tok))
            e.pos_dev[0] = p
            for il, cap in enumerate(e.kv_caps):
                e.k[il][p % cap] = 100 * il + p + 1
                e.v[il][p % cap] = -(100 * il + p + 1)
            for key, base in (("kconv", 1), ("vconv", 10),
                              ("pconv", 100), ("mconv", 1000)):
                for il in range(e.s.n_logical):
                    getattr(e, key)[il].fill(base + 10 * il + p)
            chosen = {1: 10, 10: 20, 20: 77}.get(int(tok), 1)
            e.logits_buf.fill(-100)
            e.logits_buf[chosen] = 10
            e.logits_buf[127] = p / 1000.0
            e.dspark_taps.fill(p)
            e.gpos += 1
            e.bpos_dev[0] = e.gpos
            e.ex_hit += 1
            e.dev_ex[("row", p)] = np.array([p], np.float16)
            return e.logits_buf

        e.replay = MethodType(replay, e)

        # The transaction tests pin the transaction semantics (undo rows, conv
        # checkpoints, logits selection) against this scripted replay; the body
        # runs the same replay per row, so what they assert about the states a
        # verify leaves is exactly what sequential replay leaves.
        def scripted_body(self, H):
            import numpy as _np
            rows = H.shape[0]
            out = _np.empty((rows, self.logits_buf.shape[0]), _np.float32)
            conv_snaps = [[None] * rows for _ in range(self.s.n_logical)]
            tap_snaps = []
            for i in range(rows):
                out[i] = self.replay(int(self._body_tokens[i]))
                for il in range(self.s.n_logical):
                    conv_snaps[il][i] = tuple(_np.array(getattr(self, key)[il], copy=True)
                                              for key in ("kconv", "vconv", "pconv", "mconv"))
                tap_snaps.append(self.dspark_taps.copy())
            return out, conv_snaps, tap_snaps

        e._verify_body = MethodType(scripted_body, e)
        e.embed_rows = MethodType(lambda self, toks: (
            setattr(self, "_body_tokens", list(toks)) or np.zeros((len(toks), 2), np.float32)), e)
        return e

    def test_verify_commit_uses_accepted_prefix_plus_anchor(self):
        e = self.make_engine()
        old_k = [a.copy() for a in e.k]
        old_v = [a.copy() for a in e.v]
        txn = e.verify_draft(1, [10, 20, 30])
        self.assertEqual(txn.logits.shape, (4, 128))
        verified = txn.logits.argmax(axis=1)
        np.testing.assert_array_equal(verified, [10, 20, 77, 1])

        accepted = 0
        for draft, actual in zip((10, 20, 30), verified):
            if draft != actual:
                break
            accepted += 1
        self.assertEqual(accepted, 2)
        selected = txn.logits[accepted].copy()
        e.commit_verify(txn, accepted + 1)

        np.testing.assert_array_equal(e.logits_buf, selected)
        self.assertEqual(int(e.logits_buf.argmax()), 77)
        np.testing.assert_array_equal(e.dspark_taps, np.full((4, 3), 4, np.float32))
        self.assertEqual((e.gpos, e.pos, int(e.pos_dev[0]), int(e.bpos_dev[0])), (5, 5, 5, 5))
        for il, cap in enumerate(e.kv_caps):
            for row in range(3):
                p = 2 + row
                self.assertEqual(float(e.k[il][p % cap, 0, 0]), 100 * il + p + 1)
                self.assertEqual(float(e.v[il][p % cap, 0, 0]), -(100 * il + p + 1))
            rejected_slot = (2 + 3) % cap
            self.assertEqual(float(e.k[il][rejected_slot, 0, 0]), float(old_k[il][rejected_slot, 0, 0]))
            self.assertEqual(float(e.v[il][rejected_slot, 0, 0]), float(old_v[il][rejected_slot, 0, 0]))
        for key, base in (("kconv", 1), ("vconv", 10),
                          ("pconv", 100), ("mconv", 1000)):
            for il in range(e.s.n_logical):
                np.testing.assert_array_equal(getattr(e, key)[il],
                                              np.full((3, 2), base + 10 * il + 4, np.float16))

    def test_abort_restores_kv_all_convs_logits_and_position(self):
        e = self.make_engine()
        old_k = [a.copy() for a in e.k]
        old_v = [a.copy() for a in e.v]
        old_conv = {key: [a.copy() for a in getattr(e, key)]
                    for key in ("kconv", "vconv", "pconv", "mconv")}
        old_logits = e.logits_buf.copy()
        old_taps = e.dspark_taps.copy()
        txn = e.verify_draft(1, [10, 20, 30])
        txn.abort()
        self.assertTrue(txn.finished)
        self.assertIsNone(e._active_verify)
        self.assertEqual((e.gpos, e.pos, int(e.pos_dev[0]), int(e.bpos_dev[0])), (2, 2, 2, 2))
        for il in range(len(e.k)):
            np.testing.assert_array_equal(e.k[il], old_k[il])
            np.testing.assert_array_equal(e.v[il], old_v[il])
        for key in old_conv:
            for got, want in zip(getattr(e, key), old_conv[key]):
                np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(e.logits_buf, old_logits)
        np.testing.assert_array_equal(e.dspark_taps, old_taps)
        self.assertIn(("sentinel",), e.dev_ex)
        self.assertEqual(e.ex_hit, 4)
        self.assertEqual(len(e.dev_ex), 5)
        with self.assertRaises(RuntimeError):
            txn.abort()

    def test_zero_row_commit_selects_initial_logits_and_state(self):
        e = self.make_engine()
        old_logits = e.logits_buf.copy()
        old_conv = {key: [a.copy() for a in getattr(e, key)]
                    for key in ("kconv", "vconv", "pconv", "mconv")}
        txn = e.verify_draft(1, [10, 20])
        result = txn.commit(0)
        self.assertIs(result, e.logits_buf)
        np.testing.assert_array_equal(result, old_logits)
        self.assertEqual((e.gpos, e.pos, int(e.pos_dev[0]), int(e.bpos_dev[0])), (2, 2, 2, 2))
        for key in old_conv:
            for got, want in zip(getattr(e, key), old_conv[key]):
                np.testing.assert_array_equal(got, want)

    def test_full_commit_keeps_bonus_logits_unfed_and_avoids_host_snapshot(self):
        e = self.make_engine()
        e.snapshot = lambda: self.fail("hot verify must not take a host snapshot")
        txn = e.verify_draft(1, [10, 20, 30])
        txn.commit(txn.rows)
        self.assertEqual(e.replayed, [1, 10, 20, 30])
        np.testing.assert_array_equal(e.logits_buf, txn.logits[-1])
        self.assertEqual(int(e.logits_buf.argmax()), 1)
        self.assertEqual((e.gpos, e.pos, int(e.pos_dev[0]), int(e.bpos_dev[0])), (6, 6, 6, 6))
        for key, base in (("kconv", 1), ("vconv", 10),
                          ("pconv", 100), ("mconv", 1000)):
            for il in range(e.s.n_logical):
                np.testing.assert_array_equal(getattr(e, key)[il],
                                              np.full((3, 2), base + 10 * il + 5, np.float16))

    def test_verify_enforces_one_active_transaction(self):
        e = self.make_engine()
        first = e.verify_draft(1, [])
        with self.assertRaisesRegex(RuntimeError, "already active"):
            e.verify_draft(1, [])
        first.abort()
        second = e.verify_draft(1, [])
        second.abort()

    def test_verify_enforces_width_ring_and_context_bounds(self):
        e = self.make_engine()
        with self.assertRaisesRegex(ValueError, "draft width"):
            e.verify_draft(1, list(range(VERIFY_ROWS)))        # one more than the anchor leaves room for
        self.assertIsNone(e._active_verify)

        e = self.make_engine()
        e.kv_caps = [2, 6]
        with self.assertRaisesRegex(ValueError, "KV ring"):
            e.verify_draft(1, [10, 20])
        self.assertIsNone(e._active_verify)

        e = self.make_engine(p0=14)
        with self.assertRaisesRegex(ValueError, "context"):
            e.verify_draft(1, [10, 20])
        self.assertIsNone(e._active_verify)

    def test_replay_failure_aborts_partial_transaction(self):
        e = self.make_engine()
        old_k = [a.copy() for a in e.k]
        old_v = [a.copy() for a in e.v]
        old_logits = e.logits_buf.copy()
        replay = e.replay

        def failing_replay(self, tok):
            if int(tok) == 20:
                for k, v, cap in zip(self.k, self.v, self.kv_caps):
                    k[int(self.gpos) % cap].fill(999)
                    v[int(self.gpos) % cap].fill(999)
                self.logits_buf.fill(999)
                raise RuntimeError("replay failed")
            return replay(tok)

        e.replay = MethodType(failing_replay, e)
        with self.assertRaisesRegex(RuntimeError, "replay failed"):
            e.verify_draft(1, [10, 20, 30])
        self.assertIsNone(e._active_verify)
        self.assertEqual((e.gpos, e.pos, int(e.pos_dev[0]), int(e.bpos_dev[0])), (2, 2, 2, 2))
        for il in range(len(e.k)):
            np.testing.assert_array_equal(e.k[il], old_k[il])
            np.testing.assert_array_equal(e.v[il], old_v[il])
        np.testing.assert_array_equal(e.logits_buf, old_logits)

    def test_commit_rejects_out_of_range_counts_without_finishing(self):
        e = self.make_engine()
        txn = e.verify_draft(1, [10])
        with self.assertRaises(ValueError):
            e.commit_verify(txn, -1)
        with self.assertRaises(ValueError):
            e.commit_verify(txn, 3)
        with self.assertRaises(TypeError):
            e.commit_verify(txn, 1.5)
        self.assertFalse(txn.finished)
        txn.abort()


if __name__ == "__main__":
    unittest.main()
