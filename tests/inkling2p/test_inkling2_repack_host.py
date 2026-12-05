"""Phase 8 (blocking for AC8.3): the in-place host repack must rewrite the expert tensors.

Engine._repack_host rewrites NVFP4 and Q8 expert tensors inside the loader's private
RW mmap so the zero-copy host arena matches the kernels' plane layout. Loader tensor
offsets are relative to the GGUF data start (Loader.raw reads mm[data_start + off]);
the repack once indexed the whole-file buffer with that relative offset, rewriting
the wrong region and leaving every host-tier expert in raw GGUF layout (garbage for
NVFP4 rows, NaN for Q8 rows: the whole model then emitted NaN logits).

CPU-only: a synthetic loader-like object with a nonzero data start.
"""

import unittest

import numpy as np

from kindi.inkling2p.engine import Engine


class _Spec:
    class loop:
        n_stored = 2
        core = []


class _FakeEngine:
    """just enough of Engine for _repack_host: L (loader view), s, experts"""

    hostcap = None      # INK2_HOST_RAM_MB is off

    def __init__(self, data_start, nvfp4_block=0, q8_block=1):
        self.s = _Spec()
        self.experts = {nvfp4_block: type("E", (), {"ty": 40})(), q8_block: type("E", (), {"ty": 8})()}
        self.g = type("G", (), {"data_start": data_start})()
        n_emb, n_ff, n_exp = 2304, 1152, 128
        self.geom = {}
        self.L = type("L", (), {})()
        self.L.where = {}
        off = 0
        for ib, ty in ((nvfp4_block, 40), (q8_block, 8)):
            for which, cols in ((0, n_emb), (1, n_ff)):
                rows = 2 * n_ff if which == 0 else n_emb
                nblk = cols // (64 if ty == 40 else 32)
                size = n_exp * rows * nblk * (36 if ty == 40 else 34)
                name = "blk.%d.ffn_%s_exps.weight" % (ib, "gate_up" if which == 0 else "down")
                self.L.where[name] = (None, [cols, rows, n_exp], ty, off)
                self.geom[name] = (ty, n_exp, rows, nblk)
                off += size
        self.total = off


def _pattern(ty, n_exp, rows, nblk):
    """bytes that identify (expert, row, block, word/byte-slot) uniquely"""
    if ty == 40:                                    # 36 bytes per block: 9 words x 4
        return np.arange(n_exp * rows * nblk * 36, dtype=np.uint8).reshape(n_exp, rows, nblk, 9, 4)
    return np.arange(n_exp * rows * nblk * 34, dtype=np.uint8).reshape(n_exp, rows, nblk, 34)


class RepackHost(unittest.TestCase):
    def build(self, data_start):
        fe = _FakeEngine(data_start)
        mm = np.zeros(data_start + fe.total + 4096, np.uint8)
        mm[:data_start] = 0xEE                           # header / earlier tensors: must stay untouched
        for name, (ty, n_exp, rows, nblk) in fe.geom.items():
            off = fe.L.where[name][3]
            pat = _pattern(ty, n_exp, rows, nblk)
            mm[data_start + off: data_start + off + pat.size] = pat.reshape(-1)
        fe.L.mm_rw = bytearray(mm.tobytes())           # writable, like the private COW mmap
        fe.L.mm = mm.tobytes()                         # read-only original GGUF mapping
        return fe, mm

    def test_rewrites_expert_tensors_at_data_start_and_nothing_else(self):
        for data_start in (0, 1, 777, 1 << 20):
            fe, before = self.build(data_start)
            Engine._repack_host(fe)
            after = np.frombuffer(fe.L.mm_rw, np.uint8)
            self.assertEqual(after.size, before.size)
            # every byte outside the expert tensors is untouched (the bug wrote there)
            untouched = np.ones(after.size, bool)
            for name, (ty, n_exp, rows, nblk) in fe.geom.items():
                off = fe.L.where[name][3]
                size = n_exp * rows * nblk * (36 if ty == 40 else 34)
                untouched[data_start + off: data_start + off + size] = False
            self.assertTrue((after[untouched] == before[untouched]).all(),
                            "bytes outside the expert tensors changed at data_start=%d" % data_start)
            # each tensor now holds the plane layout of its own bytes
            for name, (ty, n_exp, rows, nblk) in fe.geom.items():
                off = fe.L.where[name][3]
                size = n_exp * rows * nblk * (36 if ty == 40 else 34)
                region = after[data_start + off: data_start + off + size]
                if ty == 40:   # row = 9 planes x nblk words
                    got = region.reshape(n_exp, rows, 9, nblk, 4)
                    want = _pattern(ty, n_exp, rows, nblk).transpose(0, 1, 3, 2, 4)
                else:          # row = [nblk scales | 32 planes x nblk bytes]
                    p = _pattern(ty, n_exp, rows, nblk)
                    want = np.concatenate([p[:, :, :, :2].reshape(n_exp, rows, -1),
                                           p[:, :, :, 2:].reshape(n_exp, rows, -1)], 2)
                    got = region.reshape(n_exp, rows, 34 * nblk)
                self.assertTrue(np.array_equal(got, want), "%s not in plane layout at data_start=%d" % (name, data_start))


    def test_compact_arena_holds_only_expert_tensors_at_their_arena_offsets(self):
        """Engine._compact maps each expert tensor to (gguf offset, arena offset, size):
        the pinned host arena holds only the experts, back to back."""
        data_start = 777
        fe, mm = self.build(data_start)
        fe._compact, at = {}, 0
        for name, (ty, n_exp, rows, nblk) in fe.geom.items():
            size = n_exp * rows * nblk * (36 if ty == 40 else 34)
            fe._compact[name] = (fe.L.where[name][3], at, size)
            at = (at + size + 4095) & ~4095
        fe.L.mm_rw = bytearray(at)
        Engine._repack_host(fe)
        arena = np.frombuffer(fe.L.mm_rw, np.uint8)
        for name, (ty, n_exp, rows, nblk) in fe.geom.items():
            _, dst, size = fe._compact[name]
            region = arena[dst: dst + size]
            p = _pattern(ty, n_exp, rows, nblk)
            if ty == 40:
                got, want = region.reshape(n_exp, rows, 9, nblk, 4), p.transpose(0, 1, 3, 2, 4)
            else:
                got = region.reshape(n_exp, rows, 34 * nblk)
                want = np.concatenate([p[:, :, :, :2].reshape(n_exp, rows, -1),
                                       p[:, :, :, 2:].reshape(n_exp, rows, -1)], 2)
            self.assertTrue(np.array_equal(got, want), name)

if __name__ == "__main__":
    unittest.main()
